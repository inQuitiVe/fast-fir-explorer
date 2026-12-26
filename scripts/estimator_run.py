#!/usr/bin/env python3
"""Runs of the layered estimator over many structures (docs/method.md).

Run:  uv run --with numpy python scripts/estimator_run.py calibrate   -> docs/generated/estimator-calibration.md
      uv run --with numpy python scripts/estimator_run.py predict     -> docs/generated/estimator-lock.json
      uv run --with numpy python scripts/estimator_run.py gates       -> docs/generated/estimator-gates.md

calibrate  E0 of every structure and E1 of 24 designs at (32, 32) and (16, 64): constants and margin
predict    E1 of the eight blind designs, written to the lock file together with the calibration;
           commit the lock file before any other work on the blind points
gates      gate A (E1 against the P4 flow in build/p4/blind) and gate B (designs E0 dropped against E1's
           Pareto front) at the blind points; refuses to run unless the lock is committed and untouched

Rows are kept in build/estimator/rows.jsonl, so an interrupted run continues where it stopped."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple

for _v in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(_v, "1")  # one BLAS thread per worker process, which reads this when it loads numpy

import numpy as np

import estimator
from estimator import (UnsupportedStructure, conditions, e0_energy, fit_constants, leaf_keys, make_graph, margin,
                       select)
from flow_const import PLANS, ROOT, WORK
from leaf_lib import LeafLib, current_stamp

LEVELS = {2: ("F2", "P2", "F2h", "T2"), 3: ("F3", "P3", "F3h", "T3"), 4: ("T4",)}
MODEL_FILES = ("adaptive_model", "cost_model", "emit_verilog", "envelope", "estimator", "ffa_model", "flow_const",
               "leaf_lib", "liberty", "netlist_eval")


# ------------------------------------------------------------------ structures

@lru_cache(maxsize=None)
def _plans(L: int) -> tuple[tuple[str, ...], ...]:
    if L == 1:
        return ((),)
    return tuple((t, *rest) for k, types in LEVELS.items() if L % k == 0 for t in types for rest in _plans(L // k))


def enumerate_plans(L: int) -> list[tuple[str, ...]]:
    """Every order of level types whose sizes multiply to L, outer level first."""
    return sorted(_plans(L))


def distinct(rows: list[dict]) -> tuple[list[int], dict[int, list[int]]]:
    """Different plans can be the same circuit: (first index of each circuit, {that index: its other indices}).
    Same circuit = same area (1e-3 um^2) and same toggles in every condition (1e-6)."""
    first, alias = {}, {}
    for i, r in enumerate(rows):
        k = (round(r["area"], 3), *(round(t, 6) for tog in r["tog"].values() for t in tog.values()))
        if k in first:
            alias.setdefault(first[k], []).append(i)
        else:
            first[k] = i
    return list(first.values()), alias


# ------------------------------------------------------------------ resumable runs

@lru_cache(maxsize=None)
def model_stamp() -> str:
    """Leaf cache stamp plus the source of every file that shapes a row: old rows never survive a model change."""
    h = hashlib.sha256(current_stamp().encode())
    for f in MODEL_FILES:
        h.update((ROOT / "scripts" / f"{f}.py").read_bytes())
    return h.hexdigest()[:16]


class Job(NamedTuple):
    layer: str  # "e0" | "e1"
    N: int
    L: int
    plan: tuple[str, ...]  # () = direct
    conds: tuple[str, ...]

    def key(self, stamp: str | None = None) -> str:
        return "|".join([self.layer, f"N{self.N}", f"L{self.L}", "o".join(self.plan) or "direct",
                         ",".join(self.conds), stamp or model_stamp()])


class Store:
    """Append-only JSON lines {"key", "row"}; a line cut off by a crash is ignored."""

    def __init__(self, path: Path):
        self.path, self.rows = Path(path), {}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        text = self.path.read_text() if self.path.exists() else ""
        if text and not text.endswith("\n"):
            with open(self.path, "a") as f:
                f.write("\n")
        for line in text.splitlines():
            try:
                d = json.loads(line)
            except json.JSONDecodeError:
                continue
            self.rows[d["key"]] = d["row"]

    def get(self, key: str) -> dict | None:
        return self.rows.get(key)

    def put(self, key: str, row: dict) -> None:
        with open(self.path, "a") as f:
            f.write(json.dumps({"key": key, "row": row}) + "\n")
        self.rows[key] = row


@lru_cache(maxsize=None)
def _leaves() -> LeafLib:
    return LeafLib()


def estimate(job: Job) -> dict:
    """One row of either layer, with its run time (inputs and leaf library already in memory);
    runs in a worker process."""
    conds, leaves = conditions(job.N, job.L, job.conds), _leaves()
    t0 = time.perf_counter()
    row = getattr(estimator, job.layer)(job.plan, job.N, job.L, conds, leaves)
    return {**row, "sec": time.perf_counter() - t0}


def _keys(job: Job) -> set:
    try:
        return set(leaf_keys(*make_graph(job.plan, job.N, job.L, conditions(job.N, job.L, job.conds[:1])[0].h)))
    except UnsupportedStructure:
        return set()


def _guarded(fn, job: Job) -> dict:
    try:
        return fn(job)
    except UnsupportedStructure as e:
        return {"unsupported": str(e)}


def run_many(fn, jobs: list[Job], store: Store, workers: int | ProcessPoolExecutor = 8) -> list[dict]:
    """Rows of all jobs in order, computing only those not in the store.  workers: how many, or a running pool,
    which saves its start-up time when there are many small calls."""
    todo = [j for j in dict.fromkeys(jobs) if store.get(j.key()) is None]
    if todo:
        with ProcessPoolExecutor(workers) if isinstance(workers, int) else nullcontext(workers) as ex:
            shapes = list({(j.N, j.L, j.plan): j for j in todo}.values())
            LeafLib().ensure(set().union(*ex.map(_keys, shapes, chunksize=8)))  # synthesize all leaves once, in this process
            chunk = max(1, min(8, len(todo) // 32))
            for n, (j, row) in enumerate(zip(todo, ex.map(_guarded, [fn] * len(todo), todo, chunksize=chunk)), 1):
                store.put(j.key(), row)
                if n % 200 == 0:
                    print(f"  {n}/{len(todo)}", flush=True)
    return [store.get(j.key()) for j in jobs]


# ------------------------------------------------------------------ calibration and lock

GEN = ROOT / "docs" / "generated"
LOCK = GEN / "estimator-lock.json"
CONDS = ("sparse7", "dense1")
CAL_POINTS = ((32, 32), (16, 64))
TRIAL = {"mul": 10.8, "add": 20.3, "reg": 12.9}  # fJ, P4a group constants; only used to draw the sample
LIMIT = 300
MAX_MARGIN = 0.25
GATES = {"energy_err": 0.05, "ratio_err": 0.03, "tie": 0.03, "area_err": 0.001, "dropped_on_front": 0}
BLIND = [(N, L, p) for N, L in ((48, 64), (24, 48)) for p in [(), *map(tuple, PLANS[L])]]


class NotLockable(Exception):
    pass


def label(plan: tuple[str, ...]) -> str:
    return "∘".join(plan) or "direct"


def design(N: int, L: int, plan: tuple[str, ...]) -> str:
    """Name used by p4_run for the same design."""
    return f"N{N}_L{L}_{'o'.join(plan) or 'direct'}"


class Survey(NamedTuple):
    plans: list[tuple[str, ...]]  # one per distinct circuit
    rows: list[dict]  # e0 rows
    index: dict[tuple[str, ...], int]  # any plan -> its circuit
    unsupported: int

    def area(self) -> np.ndarray:
        return np.array([r["area"] for r in self.rows])

    def energies(self, const: dict[str, float]) -> dict[str, np.ndarray]:
        E = [e0_energy(r, const) for r in self.rows]
        return {c: np.array([e[c] for e in E]) for c in E[0]}


def survey(N: int, L: int, store: Store, conds: tuple[str, ...] = CONDS,
           workers: int | ProcessPoolExecutor = 8) -> Survey:
    """E0 of every structure of one point (direct form is not part of it)."""
    plans = enumerate_plans(L)
    rows = run_many(estimate, [Job("e0", N, L, p, conds) for p in plans], store, workers)
    ok = [i for i, r in enumerate(rows) if "unsupported" not in r]
    first, alias = distinct([rows[i] for i in ok])
    index = {plans[ok[j]]: n for n, i in enumerate(first) for j in [i, *alias.get(i, [])]}
    return Survey([plans[ok[i]] for i in first], [rows[ok[i]] for i in first], index, len(rows) - len(ok))


def sample_designs(n: int, fixed: list[int], near: list[int], rng: np.random.Generator) -> list[int]:
    """Ten of all n designs and ten of `near`, none twice and none of `fixed`."""
    out = []
    for pool in (range(n), near):
        out += rng.choice([i for i in pool if i not in fixed and i not in out], 10, replace=False).tolist()
    return out


def assert_lockable(const: dict[str, float], m: float) -> None:
    if not all(v > 0 for v in const.values()):
        raise NotLockable(f"constants must be positive: {const}")
    if not m <= MAX_MARGIN:
        raise NotLockable(f"margin {m:.3f} > {MAX_MARGIN}: E0 cannot screen at this accuracy")


def calibrate(store: Store) -> dict:
    points = []
    for N, L in CAL_POINTS:
        sv = survey(N, L, store)
        fixed = [sv.index[tuple(p)] for p in PLANS[L]]
        near, _ = select(sv.area(), sv.energies(TRIAL), np.inf, 100)
        idx = fixed + sample_designs(len(sv.plans), fixed, near, np.random.default_rng(0))
        plans = [(), *(sv.plans[i] for i in idx)]
        e1 = run_many(estimate, [Job("e1", N, L, p, CONDS) for p in plans], store)
        e0 = run_many(estimate, [Job("e0", N, L, p, CONDS) for p in plans], store)
        points.append({"N": N, "L": L, "survey": sv, "plans": plans, "pairs": list(zip(e0, e1))})
    fast = [pt["pairs"][1:] for pt in points]  # direct form left out: E0 never judges it
    const = fit_constants(sum(fast, []))
    return {"points": points, "const": const, "margin": margin(fast, const)}


def regression(store: Store) -> list[dict]:
    """E1 against the twelve P4a designs (OpenSTA), all seen before: shows only that the code still works."""
    f = WORK / "hier" / "results.json"
    e2 = json.loads(f.read_text()) if f.exists() else {}
    out = []
    for N, L in ((32, 64), *CAL_POINTS):
        plans = [p for p in [(), *map(tuple, PLANS[L])] if design(N, L, p) in e2]
        for p, r in zip(plans, run_many(estimate, [Job("e1", N, L, p, CONDS) for p in plans], store)):
            q = e2[design(N, L, p)]
            out.append({"N": N, "L": L, "plan": p, "e1": r["E"]["sparse7"]["total"],
                        "e2": (q["p_internal_W"] + q["p_switching_W"]) * 1e3,
                        "area": r["area"]["total"] / q["area_um2"] - 1})
    for r in out:
        d = next(q for q in out if (q["N"], q["L"], q["plan"]) == (r["N"], r["L"], ()))
        r["dratio"] = r["e1"] / d["e1"] - r["e2"] / d["e2"]
    return out


SCOPE = ("All energies are dynamic (internal + switching, pJ/block, blocks 100–599): zero-delay (no glitches), no wire capacitance, "
         "no buffers on high-fanout nets, no leakage. Nangate45 typical, (w_x, w_h) = (7, 9).")


def calibration_report(cal: dict, reg: list[dict]) -> str:
    k, m = cal["const"], cal["margin"]
    out = ["# Estimator calibration (generated)", "",
           "Generated by `scripts/estimator_run.py calibrate`; method in `docs/method.md`.",
           "", SCOPE, "",
           f"- E0 group constants (geometric mean of E1 group energy ÷ E0 toggle count, direct excluded): multipliers {k['mul']:.3f}, adders {k['add']:.3f}, "
           f"registers {k['reg']:.3f} fJ/toggle-eq",
           f"- Screening margin m = {m:.4f} (stop limit {MAX_MARGIN})", "",
           "## Structure counts and screening results", "",
           "| (N, L) | structures | distinct circuits | unsupported | kept after screening | cut by the limit | E0 s per design: mean (max) | E1 s per design: mean (max) |",
           "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for pt in cal["points"]:
        sv = pt["survey"]
        kept, cut = select(sv.area(), sv.energies(k), m, LIMIT)
        sec = [np.array([r["sec"] for r in rows]) for rows in (sv.rows, [b for _, b in pt["pairs"]])]
        out.append(f"| ({pt['N']}, {pt['L']}) | {len(sv.index) + sv.unsupported} | {len(sv.plans)} | {sv.unsupported} "
                   f"| {len(kept)} | {cut} | " + " | ".join(f"{s.mean():.2f} ({s.max():.2f})" for s in sec) + " |")
    out += ["", "Times are per design with 8 processes running at once, both coefficient sets together; they exclude the first synthesis of the leaf modules and the generation of the input data.", "",
            "## Designs used for the calibration", "",
            "direct is listed for comparison only and takes no part in the fit or in m. The first three FFAs are the P4a designs; after them, 10 were drawn from all distinct circuits and 10 from the 100 closest to the front.",
            "When several plans are the same circuit, only the first one in sorted order is listed (for example, at (16, 64) T4 and T2∘T2 are the same). E1/E0 is the ratio of the total energies.", "",
            "| (N, L) | structure | area µm² | E1 sparse | E1/E0 sparse | E1 dense | E1/E0 dense |", "|---|---|---:|---:|---:|---:|---:|"]
    for pt in cal["points"]:
        for p, (a, b) in zip(pt["plans"], pt["pairs"]):
            est = e0_energy(a, k)
            cells = " | ".join(f"{b['E'][c]['total']:.1f} | {b['E'][c]['total'] / est[c]:.3f}" for c in CONDS)
            out.append(f"| ({pt['N']}, {pt['L']}) | {label(p)} | {b['area']['total']:,.0f} | {cells} |")
    out += ["", "## Regression: E1 against the existing E2", "",
            "For these 12 designs the E2 results were seen before the estimator was written: they **only show that the code is not broken and are no evidence of accuracy**.", "",
            "| (N, L) | structure | E1 pJ | E2 pJ | difference | difference of the energy ratio (against direct) | area difference |", "|---|---|---:|---:|---:|---:|---:|"]
    for r in reg:
        out.append(f"| ({r['N']}, {r['L']}) | {label(r['plan'])} | {r['e1']:.1f} | {r['e2']:.1f} "
                   f"| {r['e1'] / r['e2'] - 1:+.2%} | {r['dratio']:+.3f} | {r['area']:+.1e} |")
    return "\n".join(out) + "\n"


def predict(cal: dict, store: Store) -> dict:
    assert_lockable(cal["const"], cal["margin"])
    rows = run_many(estimate, [Job("e1", *b, ("sparse7",)) for b in BLIND], store)
    return {"const": cal["const"], "margin": cal["margin"], "limit": LIMIT, "leaf_stamp": current_stamp(),
            "gates": GATES, "blind_e1": {design(*b): {"area": r["area"], "E": r["E"]["sparse7"]}
                                         for b, r in zip(BLIND, rows)}}


def assert_locked(lock: Path, files: list[Path], root: Path = ROOT) -> None:
    """The lock file is committed and unchanged, and `files` are as they were in its last commit."""
    def git(*a) -> str:
        r = subprocess.run(["git", *a], cwd=root, capture_output=True, text=True)
        if r.returncode:
            raise NotLockable(f"git {a[0]} failed: {r.stderr.strip()}")
        return r.stdout
    commit = git("log", "-1", "--format=%H", "--", str(lock)).strip()
    if not commit:
        raise NotLockable(f"{lock.name} is not committed")
    changed = git("diff", "--name-only", commit, "--", str(lock), *map(str, files)).split()
    if changed:
        raise NotLockable(f"changed since the lock commit {commit[:7]}: {', '.join(changed)}")


# ------------------------------------------------------------------ blind gates

BLIND_POINTS = tuple(dict.fromkeys((N, L) for N, L, _ in BLIND))
N_DROPPED = 100


def gate_a(pred: dict, e2: dict) -> dict:
    """E1 predictions {design: {"area": {"total"}, "E": {"total"}}} against measurements {design: {"area", "E"}}."""
    out = []
    for d, p in pred.items():
        m, base = e2[d], d[: d.rindex("_") + 1] + "direct"
        r1, r2 = p["E"]["total"] / pred[base]["E"]["total"], m["E"] / e2[base]["E"]
        q = {"design": d, "e1": p["E"]["total"], "e2": m["E"], "err": p["E"]["total"] / m["E"] - 1,
             "ratio_e1": r1, "ratio_e2": r2, "area_err": p["area"]["total"] / m["area"] - 1,
             "tie": abs(r2 - 1) <= GATES["tie"]}
        q["pass"] = (abs(q["err"]) <= GATES["energy_err"] and abs(r1 - r2) <= GATES["ratio_err"]
                     and abs(q["area_err"]) <= GATES["area_err"] and (q["tie"] or (r1 < 1) == (r2 < 1)))
        out.append(q)
    return {"pass": bool(out) and all(q["pass"] for q in out), "designs": out}


def gate_b(area: np.ndarray, e1_sel: dict[int, dict], e1_sample: dict[int, dict]) -> dict:
    """e1_*: {index into area: {condition: pJ}}.  A dropped design is on the front unless a kept one is
    no larger and needs no more energy."""
    on = [(i, c) for i, e in e1_sample.items() for c in e
          if not any(area[j] <= area[i] * (1 + 1e-9) and s[c] <= e[c] for j, s in e1_sel.items())]
    return {"pass": len(on) <= GATES["dropped_on_front"], "on_front": on, "sampled": len(e1_sample)}


def front(area: np.ndarray, energy: dict[int, float]) -> list[int]:
    out, best = [], np.inf
    for i in sorted(energy, key=lambda i: (area[i], energy[i])):
        if energy[i] < best:
            out.append(i)
            best = energy[i]
    return out


def blind_point(N: int, L: int, lock: dict, e2: dict, store: Store) -> dict:
    sv = survey(N, L, store)
    e0 = (sv.area(), sv.energies(lock["const"]), lock["margin"])
    kept, cut = select(*e0, lock["limit"])
    capped = [i for i in select(*e0, len(sv.plans))[0] if i not in set(kept)]  # cut by the limit, not by the margin
    dropped = sorted(set(range(len(sv.plans))) - set(kept))
    sample = np.random.default_rng(1).choice(dropped, min(N_DROPPED, len(dropped)), replace=False).tolist()
    idx = [*kept, *sample, *(i for i in capped if i not in set(sample))]
    rows = run_many(estimate, [Job("e1", N, L, p, CONDS) for p in [(), *(sv.plans[i] for i in idx)]], store)
    direct = len(sv.plans)  # direct form always goes to E1
    area_ = np.append(sv.area(), rows[0]["area"]["total"])
    E = {i: {c: r["E"][c]["total"] for c in CONDS} for i, r in zip([direct, *idx], rows)}
    g = gate_b(area_, {i: E[i] for i in [direct, *kept]}, {i: E[i] for i in sample})
    g["area_err"] = {p: sv.rows[sv.index[p]]["area"] / e2[design(N, L, p)]["area"] - 1
                     for n, l, p in BLIND if (n, l) == (N, L) and p}
    g["pass"] = g["pass"] and all(abs(v) <= GATES["area_err"] for v in g["area_err"].values())
    names = [label(p) for p in sv.plans] + ["direct"]
    g["on_front"] = [(names[i], c) for i, c in g["on_front"]]
    sel = {i: E[i] for i in [direct, *kept]}
    cap = gate_b(area_, sel, {i: E[i] for i in capped})
    cap["gains"] = [(names[i], c, 1 - E[i][c] / min(  # energy saved against the best kept one no larger
        (e[c] for j, e in sel.items() if area_[j] <= area_[i] * (1 + 1e-9)), default=np.inf)) for i, c in cap["on_front"]]
    cap["on_front"] = [(names[i], c) for i, c in cap["on_front"]]
    # what m would have been at this point, and how far from the kept designs the sampled ones dropped by m are
    spread = margin([[(sv.rows[i], r) for i, r in zip(idx, rows[1:])]], lock["const"])
    nearest = min((E[i][c] / min((e[c] for j, e in sel.items() if area_[j] <= area_[i] * (1 + 1e-9)), default=np.inf) - 1
                   for i in set(sample) - set(capped) for c in CONDS), default=np.inf)
    return {**g, "capped": cap, "spread": spread, "nearest": nearest, "N": N, "L": L,
            "plans": len(sv.index) + sv.unsupported, "distinct": len(sv.plans),
            "unsupported": sv.unsupported, "kept": len(kept), "cut": cut,
            "front": {c: [(names[i], area_[i] / area_[direct], E[i][c] / E[direct][c], E[i][c], i in sel)
                          for i in front(area_, {i: e[c] for i, e in E.items()})] for c in CONDS},
            "sec_e0": [r["sec"] for r in sv.rows], "sec_e1": [r["sec"] for r in rows[: 1 + len(kept) + len(sample)]]}


def gates_report(lock: dict, a: dict, points: list[dict]) -> str:
    ok = lambda v: "pass" if v else "**fail**"
    out = ["# Blind-test gates of the estimator (generated)", "",
           "Generated by `scripts/estimator_run.py gates`. The constants, the screening margin and the E1 predictions were locked and committed before E2 was run "
           "(`docs/generated/estimator-lock.json`); the gate values are in `docs/method.md`.", "", SCOPE, "",
           f"**Gate A: {ok(a['pass'])}; gate B: {ok(all(p['pass'] for p in points))}**", "",
           "## Gate A: E1 (predictions locked in advance) against E2 (Verilator + OpenSTA), sparse coefficients", "",
           f"Conditions: total energy error ≤ {GATES['energy_err']:.0%}; energy ratio |Δ| ≤ {GATES['ratio_err']}; the same answer on whether it beats direct "
           f"(an E2 ratio within 1 ± {GATES['tie']} is a tie and does not count); relative area difference ≤ {GATES['area_err']:.1%}.", "",
           "| design | E1 pJ | E2 pJ | error | energy ratio E1 | energy ratio E2 | Δ | area difference | result |",
           "|---|---:|---:|---:|---:|---:|---:|---:|---|"]
    for q in a["designs"]:
        N, L, p = q["design"].split("_")
        out.append(f"| ({N[1:]}, {L[1:]}) {p.replace('o', '∘')} | {q['e1']:.1f} | {q['e2']:.1f} | {q['err']:+.2%} "
                   f"| {q['ratio_e1']:.3f} | {q['ratio_e2']:.3f} | {q['ratio_e1'] - q['ratio_e2']:+.3f} "
                   f"| {q['area_err']:+.1e} | {ok(q['pass'])}{' (tie)' if q['tie'] and not p == 'direct' else ''} |")
    out += ["", "## Gate B: is a candidate dropped by E0 on the front of E1?", "",
            f"E0 constants (fJ/toggle-eq): multipliers {lock['const']['mul']:.3f}, adders {lock['const']['add']:.3f}, "
            f"registers {lock['const']['reg']:.3f}; screening margin m = {lock['margin']:.4f}; at most {lock['limit']} designs per point.",
            "Only a sample is checked: a pass means that no design in the sample was dropped wrongly and does not prove this for the whole space.", "",
            "| (N, L) | structures | distinct circuits | unsupported | kept | cut by the limit | dropped designs sampled | on the front | largest area difference of E0 from E2 | result |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
    for p in points:
        out.append(f"| ({p['N']}, {p['L']}) | {p['plans']} | {p['distinct']} | {p['unsupported']} | {p['kept']} | {p['cut']} "
                   f"| {p['sampled']} | {len(p['on_front'])} | {max(map(abs, p['area_err'].values())):.1e} | {ok(p['pass'])} |")
    out.append("")  # ends the table
    for p in points:
        out += [f"- ({p['N']}, {p['L']}) wrongly dropped: {name} ({c})" for name, c in p["on_front"]]
    out += ["", "### Supplement: designs cut by the limit", "",
            "Added after the result of gate B was seen, so not part of the locked gates: every design that is within the error range of E0 but did not reach E1 because of the limit was evaluated with E1 afterwards. "
            "*Better* means that no kept design has both no more area and no more energy.", "",
            "| (N, L) | cut designs evaluated | better than the kept ones (sparse) | better than the kept ones (dense) | largest energy saving |", "|---|---:|---:|---:|---:|"]
    for p in points:
        n = [sum(c == k for _, c, _ in p["capped"]["gains"]) for k in CONDS]
        top = max((g for *_, g in p["capped"]["gains"]), default=0.0)
        out.append(f"| ({p['N']}, {p['L']}) | {p['capped']['sampled']} | {n[0]} | {n[1]} | {top:.2%} |")
    out += ["", "### Supplement: is the screening margin wide enough?", "",
            "Also added after the results were seen. m is (largest ÷ smallest ratio E1/E0 at the calibration points) − 1; the *same quantity at the blind point* is computed from all FFA structures evaluated with E1 at that point. "
            "Where it is larger than m, m is not an upper bound on the ordering error of E0. The last column covers only the sampled designs that the margin dropped: "
            "by how much, at least, their E1 energy exceeds that of a kept design with no more area.", "",
            "| (N, L) | m (locked) | same quantity at the blind point | dropped sample nearest to the front |", "|---|---:|---:|---:|"]
    for p in points:
        out.append(f"| ({p['N']}, {p['L']}) | {lock['margin']:.4f} | {p['spread']:.3f} | {p['nearest']:+.1%} |")
    out += ["", "## Speed", "", "Times are per design with 8 processes running at once, both coefficient sets together; they exclude the first synthesis of the leaf modules and the generation of the input data.", "",
            "| (N, L) | E0 s per design: mean (max) | E1 s per design: mean (max) |", "|---|---:|---:|"]
    for p in points:
        out.append(f"| ({p['N']}, {p['L']}) | " + " | ".join(f"{np.mean(s):.2f} ({max(s):.2f})" for s in (p["sec_e0"], p["sec_e1"])) + " |")
    out += ["", "## E1 fronts of the two blind points (kept, sampled and supplementary designs together with direct)", "",
            "All ratios are against direct. This is the output of the estimator; apart from the designs of gate A it has no E2 verification. "
            "A design with *no* in the last column would not reach E1 in the locked procedure; it comes from the supplement or from the sample.", "",
            "| (N, L) | coefficients | structure | area ratio | energy ratio | pJ/block | kept after screening |", "|---|---|---|---:|---:|---:|---|"]
    for p in points:
        for c, name in zip(CONDS, ("sparse", "dense")):
            out += [f"| ({p['N']}, {p['L']}) | {name} | {s} | {ra:.3f} | {re_:.3f} | {pj:.1f} | {'yes' if k else 'no'} |"
                    for s, ra, re_, pj, k in p["front"][c]]
    return "\n".join(out) + "\n"


def gates(store: Store) -> str:
    assert_locked(LOCK, [ROOT / "scripts" / f"{f}.py" for f in MODEL_FILES])
    lock = json.loads(LOCK.read_text())
    assert lock["gates"] == GATES and lock["leaf_stamp"] == current_stamp(), "gates, library or Yosys differ from the lock"
    raw = json.loads((WORK / "blind" / "results.json").read_text())
    e2 = {d: {"area": r["area_um2"], "E": (r["p_internal_W"] + r["p_switching_W"]) * 1e3} for d, r in raw.items()}
    return gates_report(lock, gate_a(lock["blind_e1"], e2), [blind_point(N, L, lock, e2, store) for N, L in BLIND_POINTS])


# ------------------------------------------------------------------ driver

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=("calibrate", "predict", "gates"))
    a = ap.parse_args()
    store = Store(ROOT / "build" / "estimator" / "rows.jsonl")
    if a.command == "gates":
        (GEN / "estimator-gates.md").write_text(gates(store))
        return
    cal = calibrate(store)
    print("constants", cal["const"], "margin", cal["margin"], flush=True)
    if a.command == "calibrate":
        (GEN / "estimator-calibration.md").write_text(calibration_report(cal, regression(store)))
    else:
        LOCK.write_text(json.dumps(predict(cal, store), indent=1) + "\n")


if __name__ == "__main__":
    main()
