#!/usr/bin/env python3
"""Runs of the adaptive equaliser (docs/method.md).

adapt_run.py grid     every row of the grid that is missing in build/estimator/adapt.jsonl
adapt_run.py lock     predictions for the four designs of E2; commit the file before going on
adapt_run.py e2       synthesis, gate-level simulation and power of those designs; can be stopped and run again
adapt_run.py verify   the verdict, docs/generated/adapt-verify.json
adapt_run.py report   docs/generated/adapt.md and adapt-points.json from the rows, with the verdict if there is one"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache, partial
from pathlib import Path

for _v in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np

import p4_run
from adapt_circuit import ITEMS, Circuit, Ports, adaptive, buses, emit, simulate
from adapt_e1 import FILTER, Job, UpdateLeaves, area, depths, energy, row, stamp
from adapt_model import Setting, guard, run, structure_kernel
from adaptive_model import Kernel, classify
from envelope import BH
from estimator_run import GATES, GEN, MODEL_FILES, SCOPE, NotLockable, Store, assert_locked
from flow_const import NB, ROOT, WARM, WORK
from liberty import load_lib
from netlist_eval import clock_energy
from search_run import CLOSE, FOLDER, FRONTS, ORDER, judge, short, verdict

TB = ROOT / "rtl" / "tb_adapt.sv"
ROWS = ROOT / "build" / "estimator" / "adapt.jsonl"


# ------------------------------------------------------------------ grid

SETTINGS = (("lms", 0, 1), ("lms", 4, 1), ("ss", 0, 1), ("ss", 4, 16))  # rule, phases (0 = all), update interval
WIDE = ((32, 32), (32, 64), (48, 64))  # also D = 8, dense taps and the choices for old coefficients
SMALLER = (1, 2)  # powers of two below the step of the rule, to see how much the ratios depend on it


@lru_cache(maxsize=None)
def exact_with(plan: tuple[str, ...], N: int, L: int) -> bool | None:
    """Every product uses present taps: False = as it is, True = with free pre-issue, None = with neither."""
    for ahead in (False, True):
        k = structure_kernel(plan, N, L, ahead)
        real = {a: tuple(v[t[1] < N] for v in t) for a, t in k.terms.items() if (t[1] < N).any()}  # not the padded taps
        if classify(Kernel(L, N, real))["kind"] == "exact":
            return ahead
    return None


@lru_cache(maxsize=None)
def structures(N: int, L: int) -> dict[str, tuple[str, ...]]:
    """Direct form, the fast structures of least energy for sparse and for dense taps, and the one of least energy
    (sparse taps) that is exact, with free pre-issue if it needs it.  Each structure once."""
    best = json.loads(FRONTS.read_text())[f"N{N}_L{L}"]["best_fast"]
    out = {"direct": ()} | {c: tuple(best[c].split("o")) for c in ("sparse7", "dense1")}
    rows = [(r["E"]["sparse7"]["total"], tuple(k.split("|")[3].split("o"))) for k, r in
            Store(FOLDER / f"N{N}_L{L}.jsonl").rows.items() if k.startswith("e1|") and "E" in r and "|direct|" not in k]
    # a level of kind F always leaves multipliers whose products serve two block ages
    out["exact"] = next(p for _, p in sorted(rows) if all(t[0] != "F" for t in p) and exact_with(p, N, L) is not None)
    seen = {}
    return {n: seen.setdefault(p, p) for n, p in out.items() if p not in seen}


def jobs(points) -> list[Job]:
    out = []
    for N, L in points:
        wide = (N, L) in WIDE
        for plan in structures(N, L).values():
            conds = ("sparse7", "dense1") if wide else ("sparse7",)
            out += [Job("fixed", N, L, plan, cond=c) for c in conds]
            pre = exact_with(plan, N, L) is True
            for ahead in {pre, False} if wide else {pre}:
                for D in (2, 8) if wide else (2,):
                    out += [Job("loop", N, L, plan, alg, P or L, K, D, ahead, c) for alg, P, K in SETTINGS for c in conds]
                    if wide:
                        out.append(Job("stable", N, L, plan, D=D, ahead=ahead))
    return list(dict.fromkeys(out))


def run_jobs(todo: list[Job], store: Store, workers: int = 8, fn=row) -> list[dict]:
    """Rows of all jobs in order, computing only those not in the store; each is stored when it is done."""
    missing = [j for j in dict.fromkeys(todo) if store.get(j.key()) is None]
    if missing:
        t0 = time.time()
        with ProcessPoolExecutor(workers) as ex:
            waiting = {ex.submit(fn, j): j for j in missing}
            try:
                for n, f in enumerate(as_completed(waiting), 1):
                    store.put(waiting[f].key(), f.result())
                    if n % 20 == 0:
                        print(f"  {n}/{len(missing)} {time.time() - t0:.0f} s", flush=True)
            except BaseException:
                ex.shutdown(cancel_futures=True)  # waits for the running ones
                for f, j in waiting.items():
                    if not f.cancelled() and not f.exception() and store.get(j.key()) is None:
                        store.put(j.key(), f.result())
                raise
    return [store.get(j.key()) for j in todo]


def step_row(j: Job) -> dict:
    """The part of a loop row that depends on the step, at the step given in the kind ("step-14") instead of the one
    that the rule picks."""
    s, leaves = Setting(j.alg, j.P, j.K, j.D, int(j.kind.removeprefix("step")), j.ahead), UpdateLeaves()
    tr = run(j.plan, j.N, j.L, s, j.cond)
    out = {"step": s.step, "mse": tr.mse_db, "k": {}}
    for k in depths(j.N, j.L, j.alg, j.P):
        c, p = adaptive(j.plan, j.N, j.L, s, k)
        out["k"][str(k)] = {"area": area(c, leaves), "E": energy(c, simulate(c, p, tr), leaves)}
    return out


def step_jobs(points, get) -> list[Job]:
    """Direct form and the fast structure of least energy (sparse taps, D = 2), SMALLER steps below their own."""
    return [_loop_job(N, L, plan, q)._replace(kind=f"step{r['step'] - less}") for N, L in points for q in range(len(SETTINGS))
            for plan, r in (((), _loop(get, N, L, (), q)), _cheapest(get, N, L, q)) if "diverged" not in r for less in SMALLER]


# ------------------------------------------------------------------ report

def total(r: dict, k: str, what: str) -> float:
    v = r["k"][k][what].values()
    return sum(v) if what == "area" else sum(map(sum, v))


def best_depth(r: dict) -> str:
    """Gradient depth of least energy; among depths within 1 % of it, the one of least area."""
    least = min(total(r, k, "E") for k in r["k"])
    return min((k for k in r["k"] if total(r, k, "E") <= least * (1 + CLOSE)), key=lambda k: total(r, k, "area"))


def compare(r: dict, base: dict, k: str | None = None) -> str:
    """Cell "area ratio / energy ratio verdict" against direct form, each at its own best depth, or both at depth k."""
    if "diverged" in r or "diverged" in base:
        return "diverged" if "diverged" in r else "direct diverged"
    a, b = k or best_depth(r), k or best_depth(base)
    ratio = [total(r, a, w) / total(base, b, w) for w in ("area", "E")]
    mark = f" (step {r['step'] - base['step']:+d})" if r["step"] != base["step"] else ""
    return f"{ratio[0]:.3f} / {ratio[1]:.3f} {verdict(ratio[1])}{mark}"


def age_choice(tolerate: dict, exact: dict) -> str:
    """The stale structure with duplicated multipliers (a bound from below) against the exact one."""
    if "diverged" in tolerate or "diverged" in exact:
        return "diverged"
    if not tolerate["dup"]["muls"]:
        return "no duplicates needed"
    (a, e), (xa, xe) = [[total(r, best_depth(r), w) for w in ("area", "E")] for r in (tolerate, exact)]
    a, e = a + tolerate["dup"]["area"], e + tolerate["dup"]["E"]
    text = f"{a / xa:.3f} / {e / xe:.3f}"
    return text + (" lower bound is lower: needs a circuit to decide" if a < xa and e < xe else "")


# ------------------------------------------------------------------ the P4 flow (E2)

def _lanes(c: Circuit, values, nodes: list[int]) -> list[int]:
    """The word of these nodes in every block, first node lowest."""
    out, lo = [0] * NB, 0
    for n in nodes:
        mask = (1 << c.w[n]) - 1
        out = [word | (int(v) & mask) << lo for word, v in zip(out, values[n])]
        lo += c.w[n]
    return out


def start_values(netlist: str, cells: str, ones: set[str]) -> tuple[str, str, int]:
    """(netlist for simulation, extra cell model, flip-flops changed): flip-flops whose output net is in `ones`
    start at 1.  Synthesis and power use the netlist without this."""
    count = 0

    def swap(m):
        nonlocal count
        net = re.search(r"\.Q\s*\(([^()]*)\)", m[0])
        if not net or re.sub(r"[\\\s]", "", net[1]) not in ones:
            return m[0]
        count += 1
        return m[0].replace("DFF_X1 ", "DFF_X1_SET ", 1)

    text = re.sub(r"\n\s*DFF_X1 \S+ \(.*?\);", swap, netlist, flags=re.S)
    model = re.search(r"module DFF_X1 \(.*?endmodule\n", cells, re.S)[0]
    assert model.count("= 1'b0") == 1
    return text, model.replace("module DFF_X1 ", "module DFF_X1_SET ").replace("= 1'b0", "= 1'b1"), count


def check_activity(saif: str, c: Circuit, alias: dict[str, tuple[int, int]], values) -> int:
    """Every bit of every register and leaf output must switch exactly as often as in the integer model, where a
    net settles once per block; see p4_run.activity_check for the count at the start of the window.  alias: output
    port bits, whose nets lose their own name.  Returns the number of nets compared."""
    want = {}
    for n, o in enumerate(c.op):
        if o not in ("in", "view"):
            b = c.bits(values, n)
            t = (b[:, WARM:] != b[:, WARM - 1:-1]).sum(1) + b[:, WARM - 1]
            want |= {(n, i): int(t[i]) for i in range(c.w[n])}
    seen, bad = set(), []
    for m in re.finditer(r"\n\s*\((n\d+|ybus)(?:\\?\[(\d+)\\?\])? \(T0 .*?\(TC (\d+)\)", saif[saif.index("(INSTANCE dut"):]):
        net = alias[f"ybus[{m[2]}]"] if m[1] == "ybus" else (int(m[1][1:]), int(m[2] or 0))
        if net in want:
            seen.add(net)
            if want[net] != int(m[3]):
                bad.append((net, int(m[3]), want[net]))
    missing = sorted(set(want) - seen)
    if bad or missing:
        raise AssertionError(f"activity differs from the model on {len(bad)} nets (net, SAIF, model) {bad[:5]}; "
                             f"{len(missing)} nets not found {missing[:5]}")
    return len(seen)


def flow(dd: Path, c: Circuit, p: Ports, values, resume: bool = False) -> dict:
    """Synthesis, gate-level simulation and power of one circuit in folder dd (inside build/p4).  Raises unless the
    outputs, the accumulators and the activity of every net equal the integer model.  resume: skip the stages that
    were finished with the same inputs."""
    p4_run.ensure_lib()
    dd.mkdir(parents=True, exist_ok=True)
    bus = buses(c, p)
    size = {b: sum(c.w[n] for n in ns) for b, ns in bus.items()}
    meta = {"top": "dut", "L": len(p.x), "cw": size["cbus"], "yw": size["ybus"]}
    text = {"rtl.v": emit(c, p, "dut")}
    for name, b in (("x.hex", "xbus"), ("c.hex", "cbus")):
        text[name] = "\n".join(format(v, "x") for v in _lanes(c, values, bus[b])) + "\n"
    # the start values of the accumulators are part of the simulation's input
    h = hashlib.sha256("".join([*text.values(), TB.read_text(), *(str(int(values[n][0])) for n in p.acc)]).encode()).hexdigest()
    file = dd / "stages.json"
    done = json.loads(file.read_text()) if resume and file.exists() else {}
    if done.get("inputs") != h:
        done = {"inputs": h}
        for name, t in text.items():
            (dd / name).write_text(t)

    def stage(name: str, f) -> None:
        if name not in done:
            t0 = time.time()
            done[name] = {**f(), f"sec_{name}": round(time.time() - t0)}
            file.write_text(json.dumps(done))

    digest = lambda: hashlib.sha256((dd / "gate.saif").read_bytes()).hexdigest()
    if "gate" in done and not ((dd / "gate.saif").exists() and digest() == done["gate"]["saif"]):
        del done["gate"]
        done.pop("power", None)
    stage("syn", lambda: p4_run.stage_syn(dd, meta))
    stage("gate", lambda: {**_gate(dd, c, p, values, meta), "saif": digest()})
    stage("power", lambda: p4_run.stage_power(dd, meta))
    r = done["syn"] | done["gate"] | done["power"]
    return {**r, "E": (r["p_internal_W"] + r["p_switching_W"]) * 1e3}  # W x 1 ns -> pJ/block


def _gate(dd: Path, c: Circuit, p: Ports, values, meta: dict) -> dict:
    """Gate-level simulation; writes gate.saif and checks it."""
    out = buses(c, p)["ybus"]
    alias = {f"ybus[{i}]": bit for i, bit in enumerate((n, i) for n in out for i in range(c.w[n]))}
    ones = {(n, i) for n in p.acc for i in range(c.w[n]) if int(values[n][0]) >> i & 1}
    names = {f"n{n}[{i}]" for n, i in ones} | {q for q, bit in alias.items() if bit in ones}
    sim, model, count = start_values((dd / "netlist.v").read_text(), p4_run.CELLS.read_text(), names)
    if count != len(ones):
        raise AssertionError(f"{dd.name}: {len(ones)} accumulator bits start at 1, {count} flip-flops found")
    (dd / "netlist_sim.v").write_text(sim)
    (dd / "set_cell.v").write_text(model)
    exe = p4_run.compile_tb(dd, [p4_run.CELLS, dd / "set_cell.v", dd / "netlist_sim.v"], "dut", meta, "gate.saif", "gate", TB)
    p4_run.run_tb(exe, dd, "gate")
    shutil.rmtree(exe.parent)
    p4_run.fix_saif(dd / "gate.saif")
    got = [int(v, 16) for v in (dd / "y_gate.hex").read_text().split()]
    want = _lanes(c, values, out)
    if got != want:
        k = next(k for k, (a, b) in enumerate(zip(got, want)) if a != b) if len(got) == len(want) else -1
        raise AssertionError(f"{dd.name}: gate-level output or accumulator differs from the model from block {k}")
    return {"set_flip_flops": count, "nets_checked": check_activity((dd / "gate.saif").read_text(), c, alias, values)}


# ------------------------------------------------------------------ lock, E2 and verdict

PREDICTED = GEN / "adapt-lock.json"
VERIFIED = GEN / "adapt-verify.json"
E2_FOLDER = WORK / "adapt"
LOCKED = [ROOT / "scripts" / f"{f}.py" for f in (*MODEL_FILES, "adapt_model", "adapt_circuit", "adapt_e1", "p4_run")] + [TB]
E2_POINT, E2_FAST, E2_SETTINGS = (32, 32), ("F2h", "F2h", "F2h", "P2", "P2"), (0, 3)  # LMS all phases; sign-sign 4, K = 16


def lock(get) -> dict:
    """E1 of the designs that E2 will measure, each at its own gradient depth of least energy."""
    N, L = E2_POINT
    e1 = {}
    for q in E2_SETTINGS:
        alg, P, K = SETTINGS[q]
        for plan in ((), E2_FAST):
            j = Job("loop", N, L, plan, alg, P or L, K, 2, False, "sparse7")
            r = get(j)
            k = best_depth(r)
            e1[f"N{N}_L{L}_{alg}_{'o'.join(plan) or 'direct'}"] = {
                "job": j._asdict(), "step": r["step"], "k": int(k), "area": {**r["k"][k]["area"], "total": total(r, k, "area")},
                "E": {**r["k"][k]["E"], "total": total(r, k, "E")}}
    return {"stamp": stamp(), "leaf_stamp": UpdateLeaves().stamp, "gates": GATES, "e1": e1}


def _measure(name: str, spec: dict) -> None:
    j = Job(**{**spec["job"], "plan": tuple(spec["job"]["plan"])})
    s = Setting(j.alg, j.P, j.K, j.D, spec["step"], j.ahead)
    c, p = adaptive(j.plan, j.N, j.L, s, spec["k"])
    v = simulate(c, p, run(j.plan, j.N, j.L, s, j.cond))
    r = flow(E2_FOLDER / name, c, p, v, resume=True)
    print(f"{name}: {r['E']:.1f} pJ, {r['area_um2']:.0f} um2, {r['nets_checked']} nets; "
          f"seconds: {[r[f'sec_{t}'] for t in ('syn', 'gate', 'power')]}", flush=True)
    file = E2_FOLDER / "results.json"
    done = json.loads(file.read_text()) if file.exists() else {}
    file.write_text(json.dumps({**done, name: {"stamp": stamp(), **r}}, indent=1) + "\n")


def e2(lock_file: Path = PREDICTED, files=tuple(LOCKED), root: Path = ROOT, measure=_measure) -> None:
    """Measure the locked designs one after the other; finished stages are skipped."""
    assert_locked(lock_file, list(files), root)
    for name, spec in json.loads(lock_file.read_text())["e1"].items():
        measure(name, spec)


def verify() -> dict:
    assert_locked(PREDICTED, LOCKED)
    lk, got = json.loads(PREDICTED.read_text()), json.loads((E2_FOLDER / "results.json").read_text())
    if lk["gates"] != GATES or lk["stamp"] != stamp() or lk["leaf_stamp"] != UpdateLeaves().stamp:
        raise NotLockable("gates, model, library or Yosys differ from the lock")
    if any(got[d]["stamp"] != lk["stamp"] for d in lk["e1"]):
        raise NotLockable("a design was measured with another model")
    rows = judge(lk["e1"], {d: {"area": got[d]["area_um2"], "E": got[d]["E"]} for d in lk["e1"]}, list(lk["e1"]))
    keep = ("nets_checked", "set_flip_flops", "worst_slack_ns", "p_internal_W", "p_switching_W", "p_leakage_W", "p_port_switching_W")
    return {"stamp": lk["stamp"], "rows": [{**r, **{k: got[r["design"]][k] for k in keep}} for r in rows]}


# ------------------------------------------------------------------ text

NAMES = {"mul": "multipliers", "pre": "pre-adders", "post": "post-adders", "reg": "filter registers", "store": "tap accumulators",
         "grad": "gradient", "tree": "combined-tap adder tree"}
CONDS = {"sparse7": "sparse", "dense1": "dense"}


def setting_name(alg: str, P: int, K: int) -> str:
    return f"{'LMS' if alg == 'lms' else 'sign-sign'} {f'{P} ' if P else 'all '}phases" + (f" K={K}" if K > 1 else "")


def table(head: list[str], rows: list[list]) -> list[str]:
    side = lambda cells: "| " + " | ".join(map(str, cells)) + " |"
    return [side(head), "|" + "|".join("---" if i == 0 or h.startswith("structure") else "---:" for i, h in enumerate(head)) + "|",
            *map(side, rows), ""]


def _loop_job(N, L, plan, q, D=2, cond="sparse7", ahead=None) -> Job:
    alg, P, K = SETTINGS[q]
    return Job("loop", N, L, plan, alg, P or L, K, D, exact_with(plan, N, L) is True if ahead is None else ahead, cond)


def _loop(get, *a, **kw) -> dict:
    return get(_loop_job(*a, **kw))


def _cheapest(get, N, L, q, D=2, cond="sparse7") -> tuple[tuple[str, ...], dict]:
    """The fast structure of least energy, with its row."""
    rows = [(p, _loop(get, N, L, p, q, D, cond)) for p in structures(N, L).values() if p]
    return min((x for x in rows if "diverged" not in x[1]), key=lambda x: total(x[1], best_depth(x[1]), "E"), default=rows[0])


def digest(points, get) -> dict:
    """Area and energy by item of direct form and of the fast structure of least energy (sparse taps, D = 2).  The
    rows themselves are only in build/; the figure of the study is drawn from this."""
    out = {}
    for N, L in points:
        out[f"N{N}_L{L}"] = here = {}
        for q, setting in enumerate(SETTINGS):
            here[setting_name(*setting)] = {
                n: {"structure": "o".join(plan) or "direct", "k": int(best_depth(r)), "area": r["k"][best_depth(r)]["area"],
                    "E": {i: sum(v) for i, v in r["k"][best_depth(r)]["E"].items()}}
                for n, (plan, r) in (("direct", ((), _loop(get, N, L, (), q))), ("best", _cheapest(get, N, L, q)))}
    return {"stamp": stamp(), "points": out}


def report(points, get) -> str:
    """Markdown of the grid; get(Job) -> row."""
    loop, cheapest = partial(_loop, get), partial(_cheapest, get)

    def name(N, L, plan, ahead=None):
        return short(plan) + (" (pre-issue)" if (exact_with(plan, N, L) is True if ahead is None else ahead) else "")

    heads = [setting_name(*q) for q in SETTINGS]
    out = ["# Comparison with the coefficient update circuit included (generated)", "",
           "Generated by `scripts/adapt_run.py report` from the rows of the grid; method in `docs/method.md`.", "",
           SCOPE, "",
           "Whole circuit = filter, tap accumulators, the adder tree that forms the combined coefficients (combined-tap adder tree) and the "
           "gradient. Area is the sum of the synthesized leaf modules; energy is the E1 estimate. Every ratio is against direct form at the "
           "same (N, L) with the same update scheme, written as area / energy; an energy ratio within 1 ± 0.03 counts as a tie. D is the "
           "delay: the gradient of block k enters the coefficients of block k + D. The taps are updated for 4800 blocks before the "
           "measurement, so that they are in steady state. Among the steps whose MSE is within 1 dB of its own best, each design takes the "
           "largest power of 2; where it differs from the step of direct, the difference of the exponents is given. *Sparse* is `sparse7`, "
           "*dense* is `dense1`. *Pre-issue* means that some multipliers already use the coefficients of the next block, so that every "
           "product uses the coefficients of its own time; with D = 2, gradient, accumulation, adder tree and filter then have to finish "
           "within one block, which makes the critical path longer.", ""]

    # 1
    out += ["## 1. Does an FFA still pay off with the update circuit included?", ""]
    tally = []
    for q, h in enumerate(heads):
        v = [compare(cheapest(N, L, q)[1], loop(N, L, (), q)) for N, L in points]
        words = [next((w for w in ("diverged", "costs more", "tie", "saves") if w in c), "") for c in v]
        tally.append(f"{h}: " + ", ".join(f"{w} at {words.count(w)} points" for w in ("saves", "tie", "costs more", "diverged") if w in words))
    out += [f"{len(points)} specification points, sparse coefficients, D = 2. Verdicts for the FFA of least energy at each point: " + "; ".join(tally) + ".", "",
            "LMS all phases has two columns: each side with its own best fast gradient, and both sides with the plain gradient (k = 0).", ""]
    rows = []
    for N, L in points:
        base = [loop(N, L, (), q) for q in range(4)]
        for plan in list(structures(N, L).values())[1:]:
            r = [loop(N, L, plan, q) for q in range(4)]
            rows.append([f"({N}, {L})", name(N, L, plan), compare(r[0], base[0]), compare(r[0], base[0], "0"),
                         *(compare(a, b) for a, b in zip(r[1:], base[1:]))])
    out += table(["(N, L)", "structure", heads[0], "same, plain gradient", *heads[1:]], rows)
    wide = [p for p in points if p in WIDE]
    if wide:
        out += ["Extended conditions (the other coefficient set, a longer delay):", ""]
        rows = []
        for N, L in wide:
            for plan in list(structures(N, L).values())[1:]:
                for D in (2, 8):
                    for c in CONDS:
                        rows.append([f"({N}, {L})", name(N, L, plan), D, CONDS[c],
                                     *(compare(loop(N, L, plan, q, D, c), loop(N, L, (), q, D, c)) for q in range(4))])
        out += table(["(N, L)", "structure", "D", "coefficients", *heads], rows)

    # 2
    out += ["## 2. What the fast gradient saves (LMS all phases, sparse, D = 2)", "",
            "k is the number of fast-algorithm levels in the gradient; its maximum is set by the largest power of 2 that divides both N and L. "
            "Savings are relative to the whole circuit at k = 0.", ""]
    rows = []
    for N, L in points:
        cells = [f"({N}, {L})", len(loop(N, L, (), 0).get("k", {})) - 1]
        for r in (loop(N, L, (), 0), cheapest(N, L, 0)[1]):
            if "diverged" in r:
                cells += ["diverged", "", ""]
                continue
            k = best_depth(r)
            cells += [k, *(f"{1 - total(r, k, w) / total(r, '0', w):.1%}" for w in ("area", "E"))]
        rows.append(cells)
    out += table(["(N, L)", "max k", "direct k", "area saved", "energy saved", "FFA k", "area saved", "energy saved"], rows)

    # 3
    out += ["## 3. Where the cost goes (sparse, D = 2)", "", "Each cell is area µm² / energy pJ. The FFA is the structure of least energy for that setting.", ""]
    for N, L in wide:
        for q in (0, 3):
            plan, r = cheapest(N, L, q)
            b = loop(N, L, (), q)
            if "diverged" in r or "diverged" in b:
                continue
            part = lambda r, i: (r["k"][best_depth(r)]["area"][i], sum(r["k"][best_depth(r)]["E"][i]))
            rows = [[NAMES[i], *("{:,.0f} / {:.1f}".format(*part(x, i)) for x in (b, r)),
                     "{:+,.0f} / {:+.1f}".format(*np.subtract(part(r, i), part(b, i)))] for i in ITEMS]
            rows.append(["total", *("{:,.0f} / {:.1f}".format(*(total(x, best_depth(x), w) for w in ("area", "E"))) for x in (b, r)),
                         "{:+,.0f} / {:+.1f}".format(*(total(r, best_depth(r), w) - total(b, best_depth(b), w) for w in ("area", "E")))])
            top = lambda f: NAMES[max(ITEMS, key=f)]
            out += [f"**({N}, {L}), {heads[q]}, {name(N, L, plan)} against direct**: largest energy item: {top(lambda i: part(b, i)[1])} in direct, "
                    f"{top(lambda i: part(r, i)[1])} in the FFA; largest difference: {top(lambda i: abs(part(r, i)[1] - part(b, i)[1]))}.", "",
                    *table(["item", "direct", "FFA", "difference"], rows)]

    # 4
    out += ["## 4. How the combined coefficients are maintained", "",
            "(a) is the method used here: only the accumulators of the N taps are stored, and a shared adder tree recomputes the combined "
            "coefficients. (b) keeps one accumulator per combined coefficient; only its area and the clock energy of its registers are counted, "
            "so its energy is a lower bound. Both include the accumulators, of the taps or of the combined coefficients. LMS all phases, sparse, "
            "D = 2. The last column is the area ratio of the whole circuit against direct when (a) is replaced by (b), with the plain gradient "
            "(k = 0) on both sides.", ""]
    rows = []
    for N, L in wide:
        for plan in list(structures(N, L).values())[1:]:
            r = loop(N, L, plan, 0, ahead=False)
            if "diverged" in r:
                continue
            c, base = r["k"][best_depth(r)], loop(N, L, (), 0)
            if "diverged" in base:
                continue
            A, own = total(r, "0", "area"), r["k"]["0"]["area"]
            swap = [x / total(base, "0", "area") for x in (A, A - own["store"] - own["tree"] + r["b"]["area"])]
            rows.append([f"({N}, {L})", short(plan), f"{c['area']['store'] + c['area']['tree']:,.0f}", f"{r['b']['area']:,.0f}",
                         f"{sum(c['E']['store']) + sum(c['E']['tree']):.1f}", f"≥ {r['b']['clock_pj']:.1f}", f"{swap[0]:.3f} → {swap[1]:.3f}"])
    out += table(["(N, L)", "structure", "(a) µm²", "(b) µm²", "(a) pJ", "(b) pJ", "area ratio of the whole circuit"], rows)

    # 5
    out += ["## 5. What to do when some products use old coefficients", "",
            "There are three choices: tolerate it, pre-issue at no cost (which makes some structures exact), or duplicate multipliers so that each "
            "coefficient age has its own. A structure in which every multiplier serves a single age needs no duplicates; pre-issue is enough. "
            "Only the extra multipliers are counted for the duplicates, so this is a lower bound. The last two columns compare it with the exact "
            "structure of least energy at the same point; where both area and energy are lower, only a real circuit can decide. Sparse. The "
            "largest stable step is log₂µ of LMS all phases at which none of 3 seeds diverges, to a resolution of 1/4.", ""]
    rows = []
    for N, L in wide:
        for D in (2, 8):
            mu = lambda p, ahead: f"{get(Job('stable', N, L, p, D=D, ahead=ahead))['log2mu']:.2f}"
            rows.append([f"({N}, {L})", D, "direct", "already exact", mu((), False), *["—"] * 5])
            ex = structures(N, L).get("exact") or next(p for p in structures(N, L).values() if p and exact_with(p, N, L) is not None)
            for plan in list(structures(N, L).values())[1:]:
                for ahead in sorted({False, exact_with(plan, N, L) is True}):
                    rs = [loop(N, L, plan, q, D, ahead=ahead) for q in (0, 3)]
                    cells = [compare(r, loop(N, L, (), q, D)) for r, q in zip(rs, (0, 3))]
                    if ahead or exact_with(plan, N, L) is False:
                        extra = ["—"] * 3
                    else:
                        d = rs[0].get("dup")
                        extra = [d["muls"] if d else "—", *(age_choice(r, loop(N, L, ex, q, D)) for r, q in zip(rs, (0, 3)))]
                    rows.append([f"({N}, {L})", D, short(plan), "pre-issue" if ahead else "tolerate" if exact_with(plan, N, L) is not False else
                                 "already exact", mu(plan, ahead), *cells, *extra])
    out += table(["(N, L)", "D", "structure", "handling", "largest stable log₂µ", heads[0], heads[3], "multipliers duplicated", f"duplicates (lower bound) / exact ({heads[0]})",
                  f"duplicates (lower bound) / exact ({heads[3]})"], rows)

    # 6
    out += ["## 6. The most that time multiplexing and clock gating can save (sign-sign 4 phases K = 16, sparse, D = 2)", "",
            "The update circuit is needed only once every 16 blocks, but here it has full width and could update in every block. Time "
            "multiplexing saves at most the whole area of the gradient and of the accumulator adders; clock gating saves at most 15/16 of the "
            "clock energy of the accumulators.", ""]
    rows = []
    for N, L in wide:
        for plan, r in (((), loop(N, L, (), 3)), cheapest(N, L, 3)):
            if "diverged" in r:
                continue
            A, E = total(r, "0", "area"), total(r, "0", "E")
            c = r["k"]["0"]
            bits = N * (BH + guard(Setting("ss", 4, 16, 2, r["step"])))
            ff = load_lib()["DFF_X1"]
            share = (c["area"]["grad"] + c["area"]["store"] - bits * ff.area) / A
            clock = bits * 2 * clock_energy(ff) / 1e3 * 15 / 16
            rows.append([f"({N}, {L})", name(N, L, plan), f"{share:.1%}", f"{clock:.1f}", f"{clock / E:.1%}"])
    out += table(["(N, L)", "structure", "multiplexing: largest area saving", "gating: largest saving pJ", "share of the whole circuit"], rows)

    # 7
    out += ["## 7. How much more the filter costs when the coefficients move (D = 2)", "",
            "Multipliers and adders of the filter only, in pJ/block. *Fixed* is the converged target coefficients, scaled to 7/8 of full scale; "
            "*frozen* holds the adapting coefficients at their values in the last block; *adapting* is actual operation. From fixed to frozen, "
            "the coefficient values differ (taps close to 0 are no longer 0); from frozen to adapting, the coefficients also change in every "
            "block. Frozen samples a single moment, so a difference of a few percentage points between the two should not be interpreted.", ""]
    rows = []
    for N, L in wide:
        for c in CONDS:
            for q in (0, 3):
                for plan, r in (((), loop(N, L, (), q, 2, c)), cheapest(N, L, q, 2, c)):
                    if "diverged" in r:
                        continue
                    f = get(Job("fixed", N, L, plan, cond=c))
                    e = sum(sum(r["k"][best_depth(r)]["E"][i]) for i in FILTER)
                    rows.append([f"({N}, {L})", CONDS[c], heads[q], name(N, L, plan), f"{f['E']:.1f}", f"{r['frozen']:.1f}", f"{e:.1f}",
                                 f"{r['frozen'] / f['E'] - 1:+.0%}", f"{(e - r['frozen']) / f['E']:+.0%}", f"{f['zero']:.0%} → {r['zero']:.0%}"])
    out += table(["(N, L)", "coefficients", "update scheme", "structure", "fixed", "frozen", "adapting", "other values", "ongoing changes", "taps equal to 0"], rows)

    # 8
    out += ["## 8. Step and MSE of every design (sparse, D = 2)", "",
            "Each cell is log₂ of the step (the number of LSBs by which 1 LSB of the gradient changes a coefficient) and the MSE (dB, relative to "
            "the target signal). *Fixed* is the MSE of the fixed target coefficients.", ""]
    rows = []
    for N, L in points:
        for plan in structures(N, L).values():
            r = [loop(N, L, plan, q) for q in range(4)]
            fixed = next((f"{x['mse_fixed']:.2f}" for x in r if "diverged" not in x), "—")
            rows.append([f"({N}, {L})", name(N, L, plan), fixed,
                         *("diverged" if "diverged" in x else f"{x['step']}: {x['mse']:.2f}" for x in r)])
    out += table(["(N, L)", "structure", "fixed", *heads], rows)

    # 9
    out += ["## 9. With smaller steps (sparse, D = 2)", "",
            "The step rule takes the largest usable step. Here every design runs one and two levels below the step it picked (one level is a factor "
            "of 2), with the same structure.", ""]
    rows, near = [], []
    for q, h in enumerate(heads):
        for less in (0, *SMALLER):
            pairs = []
            for N, L in points:
                (plan, r), b = cheapest(N, L, q), loop(N, L, (), q)
                if "diverged" in r or "diverged" in b:
                    continue
                if less:
                    r, b = (get(_loop_job(N, L, x, q)._replace(kind=f"step{y['step'] - less}")) for x, y in ((plan, r), ((), b)))
                pairs.append([total(r, best_depth(r), w) / total(b, best_depth(b), w) for w in ("area", "E")])
                if (N, L) in WIDE:
                    fixed = [get(Job("fixed", N, L, x, cond="sparse7"))["E"] for x in ((), plan)]
                    moving = [sum(sum(x["k"][best_depth(x)]["E"][i]) for i in FILTER) for x in (b, r)]
                    near.append([f"({N}, {L})", h, name(N, L, plan), b["step"], f"{b['mse']:.2f}", compare(r, b),
                                 *(f"{m / f - 1:+.0%}" for m, f in zip(moving, fixed)), f"{moving[1] / moving[0]:.3f}"])
            words = [verdict(e) for _, e in pairs]
            rows.append([h, -less, *(f"{min(v):.2f}–{max(v):.2f}" if pairs else "diverged" for v in (zip(*pairs) if pairs else ((), ()))),
                         *(words.count(w) for w in ("saves", "tie", "costs more"))])
    out += [f"Ranges and counts over {len(points)} specification points (level 0 is the step that the rule picked):", "",
            *table(["update scheme", "step level", "area ratio", "energy ratio", "saves", "tie", "costs more"], rows)]
    if near:
        out += ["Three representative points. *Filter energy* covers only the multipliers and adders, relative to the fixed target coefficients:", "",
                *table(["(N, L)", "update scheme", "structure", "direct step", "direct MSE", "whole circuit", "direct filter energy", "FFA filter energy", "filter energy ratio"],
                       sorted(near, key=lambda x: (x[0], heads.index(x[1]), -x[3])))]
    return "\n".join(out)


def verify_section(v: dict) -> str:
    rows, bad = v["rows"], sum(not r["pass"] for r in v["rows"])
    out = ["", "## 10. E2 verification", "",
           "The predictions were locked and committed first (`adapt-lock.json`); only then was E2 run: synthesis of the whole design, gate-level "
           "simulation and OpenSTA power analysis. In simulation the outputs, all tap accumulators and the toggle count of every net must equal "
           f"the integer model. Each item requires an energy error ≤ {GATES['energy_err']:.0%}, a relative area difference ≤ {GATES['area_err']:.1%}, an energy ratio "
           f"against direct that differs by ≤ {GATES['ratio_err']}, and the same verdict on whether it saves. (32, 32), sparse, D = 2.", "",
           f"{len(rows)} items" + (": all pass." if not bad else f": {bad} fail."), ""]
    cells = []
    pj = lambda r: r["p_port_switching_W"] * 1e3  # W x 1 ns
    for r in rows:
        *point, alg, plan = r["design"].split("_")
        base = next(b for b in rows if b["design"] == "_".join([*point, alg, "direct"]))
        cells.append([setting_name(*SETTINGS[E2_SETTINGS[alg == "ss"]]), short(plan), f"{r['e1']:.1f}", f"{r['e2']:.1f}", f"{r['err']:+.1%}",
                      f"{r['ratio_e1']:.3f}", f"{r['ratio_e2']:.3f}", f"{r['area_err']:.1e}", f"{r['nets_checked']:,}",
                      f"{pj(r):.1f}", f"{(r['e2'] + pj(r)) / (base['e2'] + pj(base)):.3f}", f"{p4_run.PERIOD_NS - r['worst_slack_ns']:.2f}", "pass" if r["pass"] else "**fail**"])
    out += table(["update scheme", "structure", "E1 pJ", "E2 pJ", "energy error", "energy ratio E1", "energy ratio E2", "relative area difference", "nets checked", "input ports pJ", "energy ratio with input ports",
                  "critical path ns", "result"], cells)
    out.append("The switching energy of the input ports is not part of the E1 and E2 totals and is listed separately. The critical path is an OpenSTA result without pipelining or wires, for reference only.")
    return "\n".join(out) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=("grid", "report", "lock", "e2", "verify"))
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    if a.what == "grid":
        todo, store = jobs(ORDER), Store(ROWS)
        t0 = time.time()
        # wide filters first: they take longest
        run_jobs(sorted(todo, key=lambda j: -j.N * j.L), store, a.workers)
        more = step_jobs(ORDER, lambda j: store.get(j.key()))
        run_jobs(sorted(more, key=lambda j: -j.N * j.L), store, a.workers, step_row)
        print(f"{len(todo)} + {len(more)} rows in {ROWS} after {time.time() - t0:.0f} s")
    if a.what in ("report", "lock"):
        store = Store(ROWS)

        def get(j: Job) -> dict:
            r = store.get(j.key())
            if r is None:
                raise SystemExit(f"missing row {j}: run the grid first")
            return r
        if a.what == "lock":
            PREDICTED.write_text(json.dumps(lock(get), indent=1) + "\n")
            return 0
        points = sorted(ORDER, key=lambda p: p[::-1])
        text = report(points, get)
        (GEN / "adapt-points.json").write_text(json.dumps(digest(points, get), indent=1) + "\n")
        if VERIFIED.exists():
            v = json.loads(VERIFIED.read_text())
            if v["stamp"] != stamp():
                raise SystemExit(f"{VERIFIED.name} belongs to another model")
            text += verify_section(v)
        (GEN / "adapt.md").write_text(text)
    if a.what == "e2":
        e2()
    if a.what == "verify":
        v = verify()
        VERIFIED.write_text(json.dumps(v, indent=1) + "\n")
        print(verify_section(v))
        return 0 if all(r["pass"] for r in v["rows"]) else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
