#!/usr/bin/env python3
"""Search for the best filter structure at each (taps N, parallelism L); method in docs/method.md.

Run:  uv run --with numpy python scripts/search_run.py accept                    -> docs/generated/search-screening.md
      uv run --with numpy python scripts/search_run.py search [--points 32x64]   -> docs/generated/search-fronts.json
      uv run --with numpy python scripts/search_run.py lock                      -> docs/generated/search-lock.json
      uv run --with numpy python scripts/search_run.py verify                    -> docs/generated/search-verify.json
      uv run --with numpy python scripts/search_run.py report                    -> docs/generated/search.md

accept   compare the screening rule with every structure evaluated by E1 at (32, 32) and (16, 64)
search   find the area-energy front of every point (or the given ones), adding each point to the JSON file
lock     E1 predictions of the designs to be verified; to be committed before their P4 runs, which it prints
verify   compare the committed predictions with the P4 results
report   write the tables from the JSON files alone

Screening: E0 (cheap) of every structure, then E1 (accurate) in batches.  Before each batch the three E0
constants are fitted again to the structures already measured, separately for every coefficient condition;
the batch is the structures closest to the area-energy front in units of the fit's own error.  The fitted
constants decide only what to measure next and when to stop; every reported energy is E1's.

Rows are kept in build/estimator/search/N<N>_L<L>.jsonl, so an interrupted run continues where it stopped."""
from __future__ import annotations

import argparse
import json
import time
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from itertools import groupby
from pathlib import Path

import estimator_run  # first: limits the BLAS threads before numpy is loaded
import numpy as np

from adaptive_model import Kernel, classify, kernel
from estimator import SIX, area, conditions, make_graph, slack
from estimator_run import (GATES, GEN, LOCK, MODEL_FILES, SCOPE, Job, Store, Survey, assert_locked, design, estimate, front,
                           gate_a, model_stamp, run_many, survey)
from flow_const import ROOT, WORK
from leaf_lib import LeafLib, current_stamp

FOLDER = ROOT / "build" / "estimator" / "search"
CLASSES = ("mul", "add", "reg")
FIRST, BATCH, CALM = 60, 40, 3  # random designs measured first; designs per round; rounds without a change before stopping
FAR = 3.0  # stop only when every open design is predicted this many sigma above the front
SIGMA_MIN = 0.005
ACCEPT_LOSS = 0.005
CLOSE = 0.01  # designs this near the least energy count as equally good
FRONTS = GEN / "search-fronts.json"
GRID = [(N, L) for L in (16, 24, 32, 48, 64) for N in (8, 16, 24, 32, 48, 64)]
ORDER = [(32, 64), (48, 64), *(p for p in GRID if p not in ((32, 64), (48, 64))), (48, 128)]


# ------------------------------------------------------------------ screening rule

def fit(tog: np.ndarray, energy: np.ndarray) -> np.ndarray:
    """pJ per toggle of (mul, add, reg), least squares on the relative error; the locked constants, scaled to
    the same designs, when the fit gives one that is not positive."""
    X = tog / energy[:, None]
    k = np.linalg.lstsq(X, np.ones(len(X)), rcond=None)[0]
    if not (k > 0).all():
        lock = json.loads(LOCK.read_text())["const"]
        k = np.array([lock[g] for g in CLASSES])
        r = X @ k
        k = k * r.sum() / (r @ r)
    return k


def next_batch(area_: np.ndarray, tog: np.ndarray, done: dict[int, np.ndarray], batch: int) -> tuple[list[int], float]:
    """tog: (structure, condition, 3); done: {structure: E1 pJ per condition}.  The structures to measure next and
    the lowest score left: predicted energy above the front, in sigma, the smallest over all conditions."""
    idx = np.array(sorted(done))
    E = np.array([done[i] for i in idx])
    score = np.full(len(area_), np.inf)
    for c in range(tog.shape[1]):
        est = tog[:, c] @ fit(tog[idx, c], E[:, c])
        sigma = max(float(np.std(E[:, c] / est[idx])), SIGMA_MIN)
        est[idx] = E[:, c]
        score = np.minimum(score, slack(area_, est) / sigma)
    score[idx] = np.inf
    order = np.argsort(score, kind="stable")[: len(area_) - len(idx)]
    return order[:batch].tolist(), float(score[order[0]]) if len(order) else np.inf


def fronts(area_: np.ndarray, done: dict[int, np.ndarray]) -> list[frozenset[int]]:
    idx = np.array(sorted(done))
    E = np.array([done[i] for i in idx])
    return [frozenset(idx[slack(area_[idx], E[:, c]) <= 1e-12].tolist()) for c in range(E.shape[1])]


def refine(area_: np.ndarray, tog: np.ndarray, measure: Callable[[list[int]], dict[int, np.ndarray]],
           seed: int = 0) -> tuple[dict[int, np.ndarray], list[dict]]:
    """Measured energies and one log entry per round."""
    todo = np.random.default_rng(seed).choice(len(area_), min(FIRST, len(area_)), replace=False).tolist()
    done, log, old, calm = {}, [], None, 0
    while True:
        done.update(measure(todo))
        new = fronts(area_, done)
        calm = calm + 1 if new == old else 0
        todo, score = next_batch(area_, tog, done, BATCH)
        log.append({"measured": len(done), "changed": new != old, "score": score if todo else None})
        old = new
        if not todo or (calm >= CALM and score >= FAR):
            return done, log


# ------------------------------------------------------------------ one specification point

def toggles(sv: Survey) -> np.ndarray:
    return np.array([[[r["tog"][c][g] for g in CLASSES] for c in SIX] for r in sv.rows])


def e1_rows(N: int, L: int, plans: list[tuple[str, ...]], store: Store,
            workers: int | ProcessPoolExecutor = 8) -> list[dict]:
    return run_many(estimate, [Job("e1", N, L, p, SIX) for p in plans], store, workers)


def totals(row: dict) -> np.ndarray:
    return np.array([row["E"][c]["total"] for c in SIX])


def search_point(N: int, L: int, folder: Path = FOLDER, workers: int = 8) -> dict:
    """E0 of every structure and E1 of those the rule asks for; rows: {index into survey.plans: E1 row}."""
    store, rows = Store(folder / f"N{N}_L{L}.jsonl"), {}
    with ProcessPoolExecutor(workers) as pool:
        sv = survey(N, L, store, SIX, pool)

        def measure(idx: list[int]) -> dict[int, np.ndarray]:
            new = dict(zip(idx, e1_rows(N, L, [sv.plans[i] for i in idx], store, pool)))
            rows.update(new)
            return {i: totals(r) for i, r in new.items()}
        _, log = refine(sv.area(), toggles(sv), measure)
        direct = e1_rows(N, L, [()], store, pool)[0]
    return {"N": N, "L": L, "survey": sv, "rows": rows, "direct": direct, "log": log}


# ------------------------------------------------------------------ acceptance of the rule

def loss(area_: np.ndarray, E: np.ndarray, kept: set[int]) -> tuple[int, float]:
    """(front designs not in `kept`, the most energy one of them would have saved), over all conditions."""
    k, missed, worst = np.array(sorted(kept)), 0, 0.0
    for c in range(E.shape[1]):
        for i in np.flatnonzero(slack(area_, E[:, c]) <= 1e-12):
            if i not in kept:
                missed += 1
                worst = max(worst, min(E[k[area_[k] <= area_[i] * (1 + 1e-9)], c], default=np.inf) / E[i, c] - 1)
    return missed, float(worst)


def accept(points=((32, 32), (16, 64)), seeds: int = 16) -> tuple[bool, str]:
    out = ["# Acceptance of the screening rule (generated)", "",
           "Generated by `scripts/search_run.py accept`; rule and threshold in `docs/method.md`.",
           "At both points E1 was computed for every distinct circuit with all six coefficient sets, so the true front is known. "
           f"The screening rule is then simulated from {seeds} random starts to see what it misses. (32, 32) was used while the rule was made; (16, 64) was computed only after the rule was fixed.", "", SCOPE, "",
           f"Threshold: at every point, for every coefficient set and every start, the extra energy caused by a miss is ≤ {ACCEPT_LOSS:.1%}.", "",
           "| (N, L) | distinct circuits | E1 evaluations used by the rule | starts with a miss | front structures missed (total) | largest extra energy | result |",
           "|---|---:|---:|---:|---:|---:|---|"]
    detail = ["", "## How large is the error of E0?", "",
              "Range = (largest ÷ smallest value of E1/E0) − 1. Standard deviation = that of the relative error after refitting the three constants to all structures.", "",
              "| (N, L) | coefficients | range, locked constants | range, refitted | standard deviation, refitted | structures on the front |", "|---|---|---:|---:|---:|---:|"]
    lock = json.loads(LOCK.read_text())["const"]
    ok = True
    for N, L in points:
        store = Store(FOLDER / f"N{N}_L{L}.jsonl")
        sv = survey(N, L, store, SIX)
        um2, tog = sv.area(), toggles(sv)
        E = np.array([totals(r) for r in e1_rows(N, L, sv.plans, store)])
        sizes, losses = [], []
        for seed in range(seeds):
            done, _ = refine(um2, tog, lambda idx: {i: E[i] for i in idx}, seed)
            sizes.append(len(done))
            losses.append(loss(um2, E, set(done)))
        worst = max(w for _, w in losses)
        ok &= worst <= ACCEPT_LOSS
        out.append(f"| ({N}, {L}) | {len(um2)} | {min(sizes)}–{max(sizes)} | {sum(m > 0 for m, _ in losses)} / {seeds} "
                   f"| {sum(m for m, _ in losses)} | {worst:.2%} | {'pass' if worst <= ACCEPT_LOSS else '**fail**'} |")
        for c, name in enumerate(SIX):
            r = [E[:, c] / (tog[:, c] @ k) for k in (np.array([lock[g] for g in CLASSES]) / 1e3, fit(tog[:, c], E[:, c]))]
            detail.append(f"| ({N}, {L}) | {name} | {np.ptp(r[0]) / r[0].min():.3f} | {np.ptp(r[1]) / r[1].min():.3f} "
                          f"| {np.std(r[1]):.1%} | {int((slack(um2, E[:, c]) <= 1e-12).sum())} |")
    out += ["", f"**{'pass' if ok else 'fail'}**"]
    return ok, "\n".join(out + detail) + "\n"


# ------------------------------------------------------------------ one point -> what the report needs

def verdict(ratio: float) -> str:
    """Against direct form, from the energy ratio."""
    return "saves" if ratio < 1 - GATES["tie"] else "costs more" if ratio > 1 + GATES["tie"] else "tie"


def regret(E: np.ndarray, pick: int) -> np.ndarray:
    """E: (design, condition).  Extra energy of design `pick` over the best design of each condition."""
    return E[pick] / E.min(0) - 1


def robust(s: dict) -> tuple[str, float]:
    """The fast design of a summary whose worst extra energy over the six conditions is smallest, and that extra energy."""
    E = {d: np.array([v["E"][c]["total"] for c in SIX]) for d, v in s["designs"].items()}
    low = np.min(list(E.values()), axis=0)
    return min(((d, float((e / low).max() - 1)) for d, e in E.items() if d != "direct"), key=lambda q: q[1])


def unpruned(plan: tuple[str, ...], N: int, L: int, leaves: LeafLib) -> float:
    """Area in um^2 when the taps added to reach a multiple of L keep their hardware."""
    b, act = make_graph(plan, N, L, conditions(N, L, SIX[:1])[0].h)
    return area(b, np.ones_like(act), leaves)["total"]


def stale(plan: tuple[str, ...], N: int, L: int) -> float:
    """Share of the (output phase, tap) pairs whose product uses a coefficient at least one block old."""
    k = kernel(make_graph(plan, N, L, conditions(N, L, SIX[:1])[0].h)[0])
    real = {a: tuple(v[t[1] < N] for v in t) for a, t in k.terms.items() if (t[1] < N).any()}
    return classify(Kernel(L, N, real))["stale_frac"]


def summary(pt: dict) -> dict:
    """JSON-ready digest of a search_point result; every design named here is on a front or the best fast one."""
    N, L, sv = pt["N"], pt["L"], pt["survey"]
    idx = sorted(pt["rows"])
    name = {i: "o".join(sv.plans[i]) for i in idx} | {-1: "direct"}
    rows = {**{i: pt["rows"][i] for i in idx}, -1: pt["direct"]}
    um2 = {i: r["area"]["total"] for i, r in rows.items()}
    E = {i: dict(zip(SIX, totals(r).tolist())) for i, r in rows.items()}
    on = {c: front(um2, {i: E[i][c] for i in rows}) for c in SIX}
    fast = {c: min(idx, key=lambda i: (E[i][c], um2[i])) for c in SIX}
    order = list(rows)
    reg = regret(np.array([list(E[i].values()) for i in order]), order.index(on["sparse7"][-1]))
    leaves, designs = LeafLib(), {}
    for i in sorted({-1, *fast.values(), *sum(on.values(), [])}):
        plan = sv.plans[i] if i >= 0 else ()
        designs[name[i]] = {"area": rows[i]["area"], "E": rows[i]["E"], "stale": stale(plan, N, L),
                            "unpruned": unpruned(plan, N, L, leaves) if i >= 0 else um2[i]}
    return {"N": N, "L": L, "stamp": model_stamp(), "structures": len(sv.index) + sv.unsupported, "distinct": len(sv.plans),
            "unsupported": sv.unsupported, "evaluated": len(idx), "rounds": len(pt["log"]),
            "sec": {"e0": sum(r["sec"] for r in sv.rows), "e1": sum(r["sec"] for r in rows.values())},
            "front": {c: [name[i] for i in f] for c, f in on.items()}, "best": {c: name[f[-1]] for c, f in on.items()},
            "best_fast": {c: name[i] for c, i in fast.items()},
            "close": {c: sum(e[c] <= E[on[c][-1]][c] * (1 + CLOSE) for e in E.values()) for c in SIX},
            "regret": dict(zip(SIX, reg.tolist())), "designs": designs}


def search(points: list[tuple[int, int]]) -> None:
    for N, L in points:
        t0 = time.time()
        s = summary(search_point(N, L))
        done = json.loads(FRONTS.read_text()) if FRONTS.exists() else {}
        done[f"N{N}_L{L}"] = s
        FRONTS.write_text(json.dumps(done, indent=1, sort_keys=True) + "\n")
        print(f"({N}, {L}) {s['evaluated']} of {s['distinct']} in {time.time() - t0:.0f} s; best {s['best']['sparse7']} "
              f"/ {s['best']['dense1']}", flush=True)


# ------------------------------------------------------------------ check against the P4 flow

PREDICTED = GEN / "search-lock.json"
VERIFIED = GEN / "search-verify.json"
CHECKED = ("sparse7", "dense1")
FIXED = [(24, 48, "direct"), (24, 48, "F2hoF2hoF2hoP3oT2")]
KNOWN = "P2oP2oP2oP2oT4"  # (48, 64), verified in the blind test
BASES = {"N32_L64_direct": "hier", "N48_L64_direct": "blind"}  # direct forms measured earlier, sparse7 only


def _plan(name: str) -> tuple[str, ...]:
    return () if name == "direct" else tuple(name.split("o"))


def chosen(points: dict[str, dict]) -> list[tuple[int, int, str]]:
    """(N, L, structure) of the designs to verify, from the sparse7 fronts (smallest area first)."""
    a, b = (points[k]["front"]["sparse7"] for k in ("N32_L64", "N48_L64"))
    return FIXED + [(32, 64, d) for d in dict.fromkeys((a[0], a[-1]))] + [(48, 64, b[0] if b[-1] == KNOWN else b[-1])]


def lock() -> dict:
    todo = chosen(json.loads(FRONTS.read_text()))
    jobs = [Job("e1", N, L, _plan(d), CHECKED) for N, L, d in [*todo, (32, 64, "direct"), (48, 64, "direct")]]
    rows = run_many(estimate, jobs, Store(FOLDER / "lock.jsonl"))
    for N, L, d in todo:
        print(f"p4_run.py --work search --conds {','.join(CHECKED)} --points {N}x{L} --only _{d}" + (f" --plans {d}" if d != "direct" else ""))
    return {"model_stamp": model_stamp(), "leaf_stamp": current_stamp(), "gates": GATES, "verify": [design(N, L, _plan(d)) for N, L, d in todo],
            "e1": {design(j.N, j.L, j.plan): {"area": r["area"], "E": r["E"]} for j, r in zip(jobs, rows)}}


def judge(pred: dict, e2: dict, designs: list[str]) -> list[dict]:
    """estimator_run.gate_a per design; without a measured direct form the energy ratio is left out."""
    out = []
    for d in designs:
        base = d[: d.rindex("_") + 1] + "direct"
        known = base in e2
        p, m = {base: pred[base if known else d], d: pred[d]}, {base: e2[base if known else d], d: e2[d]}
        q = gate_a(p, m)["designs"][-1]
        out.append(q if known else {**q, "ratio_e1": None, "ratio_e2": None, "tie": None})
    return out


def verify() -> list[dict]:
    assert_locked(PREDICTED, [ROOT / "scripts" / f"{f}.py" for f in MODEL_FILES])
    lk = json.loads(PREDICTED.read_text())
    assert lk["gates"] == GATES and lk["leaf_stamp"] == current_stamp(), "gates, library or Yosys differ from the lock"
    digest = lambda area, r: {"area": area, "E": (r["p_internal_W"] + r["p_switching_W"]) * 1e3}
    read = lambda folder: json.loads((WORK / folder / "results.json").read_text())
    new, out = read("search"), []
    for c in CHECKED:
        e2 = {d: digest(new[d]["area_um2"], new[d]["conds"][c]) for d in lk["verify"]}
        if c == "sparse7":
            e2 |= {d: digest(r["area_um2"], r) for d, w in BASES.items() for r in [read(w)[d]]}
        pred = {d: {"area": p["area"], "E": p["E"][c]} for d, p in lk["e1"].items()}
        out += [{"condition": c, **q} for q in judge(pred, e2, lk["verify"])]
    return out


def verify_section(rows: list[dict]) -> str:
    bad = sum(not r["pass"] for r in rows)
    out = ["", "## 6. E2 verification", "",
           "The predictions were locked and committed first (`search-lock.json`); only then was E2 run (simulation and power analysis of the synthesized netlists). "
           f"Each item requires an energy error ≤ {GATES['energy_err']:.0%} and a relative area difference ≤ {GATES['area_err']:.1%}. Where direct was measured too, "
           f"the energy ratio against direct must also differ by ≤ {GATES['ratio_err']}, with the same verdict on whether it saves. *Not measured* means that direct has no E2 run with this coefficient set, "
           "so only the energy and area of the design itself are judged.", "",
           f"{len(rows)} items" + (": all pass." if not bad else f": {bad} fail."), "",
           "| (N, L) | structure | coefficients | E1 pJ/block | E2 pJ/block | energy error | energy ratio E1 | energy ratio E2 | relative area difference | result |",
           "|---|---|---|---:|---:|---:|---:|---:|---:|---|"]
    r3 = lambda x: "not measured" if x is None else f"{x:.3f}"
    for r in rows:
        n, l, d = r["design"].split("_")
        out.append(f"| ({n[1:]}, {l[1:]}) | {short(d)} | {NAMES[r['condition']]} | {r['e1']:.1f} | {r['e2']:.1f} | {r['err']:+.1%} "
                   f"| {r3(r['ratio_e1'])} | {r3(r['ratio_e2'])} | {r['area_err']:.1e} | {'pass' if r['pass'] else '**fail**'} |")
    return "\n".join(out) + "\n"


# ------------------------------------------------------------------ report

NAMES = {"sparse7": "sparse", "sparse11": "sparse 11", "sparse12": "sparse 12", "dense1": "dense", "dense2": "dense 2", "long": "long channel"}
PARTS = ("mul", "pre", "post", "top")
PART_NAMES = {"mul": "multipliers", "pre": "pre-adders", "post": "post-adders", "top": "registers"}


def short(plan) -> str:
    """F2hoF2hoP3 -> F2h²∘P3."""
    plan = tuple(p for p in plan.split("o") if p != "direct") if isinstance(plan, str) else plan
    sup = str.maketrans("0123456789", "⁰¹²³⁴⁵⁶⁷⁸⁹")
    runs = [(t, len(list(g))) for t, g in groupby(plan)]
    return "∘".join(t + (str(n).translate(sup) if n > 1 else "") for t, n in runs) or "direct"


def _parts(d: dict, c: str | None) -> np.ndarray:
    """um^2 (c None) or pJ of PARTS."""
    if c is None:
        return np.array([d["area"][p] for p in PARTS])
    e = d["E"][c]
    return np.array([sum(e["split"][p] if p in e["split"] else e[p]) for p in PARTS])


def report(points: dict[str, dict], checks: list[dict] | None = None) -> str:
    pts = sorted(points.values(), key=lambda s: (s["L"], s["N"]))
    assert len({s["stamp"] for s in pts}) == 1, "points computed with different versions of the model"
    at = lambda s: f"({s['N']}, {s['L']})"
    um2 = lambda s, d: s["designs"][d]["area"]["total"] / s["designs"]["direct"]["area"]["total"]
    ratio = lambda s, d, c: s["designs"][d]["E"][c]["total"] / s["designs"]["direct"]["E"][c]["total"]
    best = lambda s, c: ratio(s, s["best"][c], c)
    count = lambda c: ", ".join(f"{v} at {n} points" for v in ("saves", "tie", "costs more")
                               if (n := sum(verdict(ratio(s, s["best_fast"][c], c)) == v for s in pts)))
    out = ["# Structure search results (generated)", "",
           "Generated by `scripts/search_run.py report` from `docs/generated/search-fronts.json`; method in "
           "`docs/method.md`.", "", SCOPE, "",
           "Areas are exact after synthesis; energies are E1 estimates. Every ratio is against direct form at the same (N, L). "
           f"An energy ratio within 1 ± {GATES['tie']} counts as a tie, and no conclusion is drawn from it. *Sparse* is `sparse7`, *dense* is `dense1`. "
           "A structure is written from the outer to the inner level; a superscript is the number of consecutive levels of the same kind.", "",
           f"{len(pts)} specification points. Verdicts for the FFA of least energy against direct: sparse coefficients, {count('sparse7')}; dense coefficients, {count('dense1')}.", "",
           "## 1. What to choose at each point", "",
           "For each coefficient set: the structure of least energy (direct competes too), and how many of the structures evaluated with E1 are within 1% of it. A large count means that the point does not depend on one particular structure.", "",
           "| (N, L) | sparse: structure | area ratio | energy ratio | verdict | within 1% | dense: structure | area ratio | energy ratio | verdict | within 1% |",
           "|---|---|---:|---:|---|---:|---|---:|---:|---|---:|"]
    for s in pts:
        cells = []
        for c in ("sparse7", "dense1"):
            d = s["best"][c]
            more = f" (best FFA {ratio(s, s['best_fast'][c], c):.3f})" if d == "direct" else ""
            cells.append(f"{short(d)}{more} | {um2(s, d):.3f} | {best(s, c):.3f} | {verdict(best(s, c))} | {s['close'][c]}")
        out.append(f"| {at(s)} | " + " | ".join(cells) + " |")
    out += ["", "## 2. Does another coefficient set change the conclusion?", "",
            "Each of the six coefficient sets picks its own structure of least energy; the table compares their energy ratios against direct. *Fixed structure*: one structure is chosen with the sparse coefficients alone and then kept; "
            "the value is the most energy it uses beyond the best structure of any of the other five sets. *Compromise*: among the FFA structures listed in the appendix, "
            "the one whose largest excess over the six sets is smallest; a structure that is not in the appendix may be better.", "",
            "| (N, L) | lowest energy ratio (set) | highest energy ratio (set) | verdicts of the six sets | agree | fixed structure: largest excess | compromise structure | largest excess |",
            "|---|---:|---:|---|---|---:|---|---:|"]
    for s in pts:
        r = {c: best(s, c) for c in SIX}
        lo, hi = min(r, key=r.get), max(r, key=r.get)
        v = [verdict(x) for x in r.values()]
        out.append(f"| {at(s)} | {r[lo]:.3f} ({NAMES[lo]}) | {r[hi]:.3f} ({NAMES[hi]}) "
                   f"| {', '.join(f'{k} {v.count(k)}' for k in ('saves', 'tie', 'costs more') if k in v)} "
                   f"| {'yes' if len(set(v)) == 1 else '**no**'} | {max(s['regret'].values()):.1%} "
                   f"| {short(robust(s)[0])} | {robust(s)[1]:.1%} |")
    out += ["", "## 3. Where the cost goes", "",
            "The total of direct is 100; each cell shows direct → the FFA of least energy. Pre-adders come before the multipliers, post-adders after them; registers include the clock. "
            "The other three cost items (coefficient storage, gradient, maintenance of the combined coefficients) belong to the update path and are not counted here.", "",
            "| (N, L) | coefficients | FFA | " + " | ".join(f"area: {PART_NAMES[p]}" for p in PARTS) + " | "
            + " | ".join(f"energy: {PART_NAMES[p]}" for p in PARTS) + " | largest energy change |", "|---|---|---|" + "---:|" * 8 + "---|"]
    for s in pts:
        for c in ("sparse7", "dense1"):
            a, b = s["designs"]["direct"], s["designs"][s["best_fast"][c]]
            cells = []
            for q in (None, c):
                u, v = (_parts(d, q) / _parts(a, q).sum() * 100 for d in (a, b))
                cells += [f"{x:.0f} → {y:.0f}" for x, y in zip(u, v)]
            i = int(np.argmax(abs(v - u)))
            out.append(f"| {at(s)} | {NAMES[c]} | {short(s['best_fast'][c])} | " + " | ".join(cells)
                       + f" | {PART_NAMES[PARTS[i]]} {v[i] - u[i]:+.0f} |")
    out += ["", "## 4. What pruning the zero-padded hardware saves when N is not a multiple of L", "",
            "An FFA first pads the taps with zeros to a multiple of L. Before pruning = the padded taps keep their hardware. After pruning = every multiplier, adder and register that only handles zeros is removed "
            "(as in all other tables). The structure is the FFA of least energy with sparse coefficients.", "",
            "| (N, L) | padded to | structure | area ratio before pruning | area ratio after pruning | saved |", "|---|---:|---|---:|---:|---:|"]
    for s in pts:
        if s["N"] % s["L"]:
            d = s["best_fast"]["sparse7"]
            full = s["designs"][d]["unpruned"] / s["designs"]["direct"]["area"]["total"]
            out.append(f"| {at(s)} | {-(-s['N'] // s['L']) * s['L']} | {short(d)} | {full:.3f} | {um2(s, d):.3f} | {1 - um2(s, d) / full:.1%} |")
    out += ["", "## 5. Screening", "",
            "Unsupported = plans in which pruning leaves a 0 − x, for which no leaf module exists; they are not part of the comparison. Times are compute time summed over all processes.", "",
            "| (N, L) | plans | unsupported | distinct circuits | evaluated with E1 | rounds | E0 (min) | E1 (min) |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for s in pts:
        out.append(f"| {at(s)} | {s['structures']} | {s['unsupported']} | {s['distinct']} | {s['evaluated']} | {s['rounds']} "
                   f"| {s['sec']['e0'] / 60:.0f} | {s['sec']['e1'] / 60:.0f} |")
    out += verify_section(checks).splitlines() if checks else []
    out += ["", "## Appendix: complete fronts", "",
            "Every structure on the front of at least one coefficient set, ordered by area. Bold means that it is on the front of that set. Old coefficients = the share of "
            "(output phase, tap) pairs that use a coefficient from at least one block earlier while the coefficients are updated; with fixed coefficients this has no effect.", "",
            "| (N, L) | structure | area ratio | " + " | ".join(NAMES[c] for c in SIX) + " | old coefficients |", "|---|---|---:|" + "---:|" * 7]
    for s in pts:
        on = {d for f in s["front"].values() for d in f}
        for d in sorted(on, key=lambda d: um2(s, d)):
            cells = [f"**{ratio(s, d, c):.3f}**" if d in s["front"][c] else f"{ratio(s, d, c):.3f}" for c in SIX]
            out.append(f"| {at(s)} | {short(d)} | {um2(s, d):.3f} | " + " | ".join(cells) + f" | {s['designs'][d]['stale']:.0%} |")
    return "\n".join(out) + "\n"


# ------------------------------------------------------------------ driver

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=("accept", "search", "lock", "verify", "report"))
    ap.add_argument("--points", default="", help="e.g. 32x64,48x64; default: the whole grid")
    a = ap.parse_args()
    if a.command == "search":
        search([tuple(map(int, p.split("x"))) for p in a.points.split(",")] if a.points else ORDER)
        return 0
    if a.command == "lock":
        PREDICTED.write_text(json.dumps(lock(), indent=1) + "\n")
        return 0
    if a.command == "verify":
        rows = verify()
        VERIFIED.write_text(json.dumps(rows, indent=1) + "\n")
        return 0 if all(r["pass"] for r in rows) else 1
    if a.command == "report":
        checks = json.loads(VERIFIED.read_text()) if VERIFIED.exists() else None
        (GEN / "search.md").write_text(report(json.loads(FRONTS.read_text()), checks))
        return 0
    ok, text = accept()
    (GEN / "search-screening.md").write_text(text)
    print("accepted" if ok else "NOT accepted")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
