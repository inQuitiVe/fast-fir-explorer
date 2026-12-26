#!/usr/bin/env python3
"""Checks of the adaptive circuit (docs/method.md).

Run:  uv run --with numpy python scripts/check_adapt.py [--flow] [--only NAME]
      --flow adds the checks that synthesize whole designs and run OpenSTA (Docker)."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import traceback
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for _v in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np

import adapt_circuit as ac
import adapt_e1 as ae
import adapt_model as am
import adapt_run as ar
import estimator
import p4_run
from adapt_model import Setting
from estimator import make_graph
from estimator_run import NotLockable, Store
from flow_const import NB, WARM, WORK
from leaf_lib import LeafLib

HYB, HYB48 = ("F2h",) * 3 + ("P2",) * 2, ("F2h",) * 3 + ("P2",) * 3
TINY = [(6, 8, ()), (8, 8, ("P2", "P2", "P2")), (6, 8, ("F2h", "F2h", "P2")), (12, 8, ("P2", "P2", "T2")),
        (24, 8, ("F2", "P2", "T2")), (12, 12, ("F3h", "F2h", "P2")),
        (4, 8, ("P2", "P2", "T2"))]  # its old coefficients are all padded taps


def raises(exc, f, *a):
    try:
        f(*a)
    except exc:
        return
    raise AssertionError(f"no {exc.__name__}")


# ------------------------------------------------------------------ task 1: model and circuit

def t_tree(plan, N, L, adders):
    """One adder per combined coefficient, and the additions give R @ q."""
    b, act = make_graph(plan, N, L, np.ones(N, np.int64))
    rows = {tuple(int(v) for v in r[:N]) for r in b.g.mul_row.values() if np.any(r[:N])}
    steps = ac.shared_tree(rows)
    assert len(steps) == adders, len(steps)
    q = np.random.default_rng(0).integers(-256, 256, N)
    val = {tuple(int(i == j) for j in range(N)): int(q[i]) for i in range(N)}
    for row, a, c, sign in steps:
        assert row not in val
        val[row] = val[a] + sign * val[c]
    assert rows <= set(val) and all(val[r] == int(np.dot(r, q)) for r in rows)


def t_gradient(N, L, k):
    """X^T e, on random data and at the most negative inputs; 3^k N L / 4^k multipliers."""
    rng, nb = np.random.default_rng(1), 200
    x, e = rng.integers(-64, 64, (N - 1 + L, nb)), rng.integers(-128, 128, (L, nb))
    x[:, 0], e[:, 0], x[:, 1], e[:, 1] = -64, -128, -64, 127
    c = ac.Circuit("grad")
    X = {o: c.input(7, -64, 63) for o in range(-(N - 1), L)}
    E = [c.input(8, -128, 127) for _ in range(L)]
    g = ac.fast_gradient(c, X, E, N, k, ac.width(-8128 * L, 8192 * L))
    v = c.values({X[o]: x[o + N - 1] for o in X} | {n: e[j] for j, n in enumerate(E)})
    for i in range(N):
        want = sum(x[m - i + N - 1] * e[m] for m in range(L))
        assert np.array_equal(v[g[i]], want), i
    assert c.op.count("mul") == 3 ** k * (N >> k) * (L >> k)


def t_depth():
    assert [ac.max_depth(*p) for p in ((32, 64), (48, 64), (24, 48), (48, 128), (7, 8))] == [5, 4, 3, 4, 0]
    c = ac.Circuit("grad")
    X = {o: c.input(7, -64, 63) for o in range(-23, 48)}
    raises(ValueError, ac.fast_gradient, c, X, [c.input(8, -128, 127) for _ in range(48)], 24, 4, 20)


def settings(L, D, ahead):
    q = {2: 0, 8: -2}[D]  # the stable step shrinks with the delay
    return [Setting("lms", L, 1, D, q - 12, ahead), Setting("lms", 4, 1, D, q - 12, ahead),
            Setting("ss", L, 1, D, q - 5, ahead), Setting("ss", 4, 16, D, q - 3, ahead)]


def same(plan, N, L, s, depths=(0,), cond="sparse7"):
    """The circuit's outputs and accumulators against the loop model, which shares no arithmetic with it."""
    tr = am.run(plan, N, L, s, cond)
    assert tr.y.shape == (NB, L) and tr.acc.shape == (NB, N)
    for k in depths:
        c, p = ac.adaptive(plan, N, L, s, k)
        v = ac.simulate(c, p, tr)
        for j, n in enumerate(p.y):
            assert np.array_equal(v[n], tr.y[:, j]), (s, k, "output", j)
        for i, n in enumerate(p.acc):  # what the accumulator will hold next
            assert np.array_equal(v[c.args[n][0]][:-1], tr.acc[1:, i]), (s, k, "tap", i)
    return tr


def t_bits(plan, N, L):
    for D in (2, 8):
        for ahead in (False, True):
            for s in settings(L, D, ahead):
                tr = same(plan, N, L, s, range((ac.max_depth(N, L) if s[:2] == ("lms", L) else 0) + 1))
                assert np.any(tr.acc[-1] >> am.guard(s) != tr.acc[0] >> am.guard(s)), s  # the taps do adapt
    same(plan, N, L, settings(L, 2, False)[0]._replace(step=-14), cond="dense1")


def t_ss_start(D):
    """Before the first error arrives every sign product is +1: + P/2 per block (the constant 1 bit is not kept)."""
    for P, L in ((8, 8), (4, 8)):
        tr = same((), 6, L, Setting("ss", P, 1, D, -5, False))
        assert np.array_equal(tr.acc[1:D] - tr.acc[: D - 1], np.full((D - 1, 6), P // 2))
    tr = same((), 6, 8, Setting("ss", 4, 16, D, -3, False))  # enable low until the first error
    assert np.array_equal(tr.acc[: D], np.broadcast_to(tr.acc[0], (D, 6)))
    assert set(np.nonzero(np.any(np.diff(tr.acc, axis=0), 1))[0] % 16) == {(D - 1) % 16}


def t_wide_signs(N, L):
    same((), N, L, Setting("ss", L, 1, 2, -6, False))


def t_ahead():
    s = settings(8, 2, True)[0]
    want = am.run((), 6, 8, s, "sparse7")
    got = same(("P2", "P2", "T2"), 6, 8, s)
    old = same(("P2", "P2", "T2"), 6, 8, s._replace(ahead=False))
    assert np.array_equal(got.y, want.y) and np.array_equal(got.acc, want.acc)
    assert not np.array_equal(old.y, want.y)
    raises(ValueError, am.run, ("P2", "P2", "T2"), 6, 8, s._replace(D=1), "sparse7")


def t_overflow():
    raises(OverflowError, am.run, (), 32, 32, Setting("lms", 32, 1, 2, -9, False), "sparse7")
    raises(ValueError, am.run, (), 32, 32, Setting("lms", 32, 1, 2, -7, False), "sparse7")  # no right shift left


def t_pick_step(alg, P, K, step):
    got = am.pick_step((), 32, 32, alg, P, K, 2, False, "sparse7")
    assert got == step, got


def t_error_shift():
    assert am.error_shift(32, 32, "sparse7") == 4 and am.error_shift(32, 32, "dense1") == 6
    for cond in ("sparse7", "dense1"):
        x, want, h = am.signal(32, 32, cond)
        e = (want - np.convolve(x, h)[: len(want)]) / 2 ** am.error_shift(32, 32, cond)
        assert np.mean(np.abs(e) > 127.5) < 1e-3, cond
        assert np.abs(h).max() <= 224


def t_frozen(plan, N, L):
    """No error: the taps stay, and the output is the convolution with them."""
    s = Setting("lms", L, 1, 2, -12, False)
    tr = am.run(plan, N, L, s, "sparse7", errors=np.zeros((NB, L), np.int64))
    assert np.all(tr.acc == tr.acc[0])
    q = tr.acc[0] >> am.guard(s)
    assert np.array_equal(tr.y.ravel(), np.convolve(tr.x, q)[: NB * L])
    assert np.array_equal(q, am.signal(N, L, "sparse7")[2])  # rounding constant does not move the taps


def t_max_stable():
    """Same method as the step-size sweep in docs/method.md: the reference at L = 16, N = 32, D = 8 is stable up to 5.25 x 4e-4."""
    m = 2 ** am.max_stable((), 32, 16, 8, False) / 4e-4
    assert 5.25 / 2 ** 0.25 <= m <= 6, m


# ------------------------------------------------------------------ task 2: area, energy, flow

def t_filter_area(plan, N, L):
    """The filter inside the adaptive circuit is the filter the search measured."""
    want = estimator.e1(plan, N, L, estimator.conditions(N, L, ("sparse7",)), LeafLib())["area"]
    c, _ = ac.adaptive(plan, N, L, Setting("ss", 4, 16, 2, -3), 0)
    got = ae.area(c, ae.UpdateLeaves())
    for item, key in (("mul", "mul"), ("pre", "pre"), ("post", "post"), ("reg", "top")):
        assert abs(got[item] - want[key]) <= 1e-9 * want["total"], (item, got[item], want[key])
    if not plan:
        assert got["pre"] == got["tree"] == 0
    return {k: round(v) for k, v in got.items()}


def t_items(plan, N, L):
    """Seven items, and they add up to the circuit computed without them."""
    s, leaves = Setting("lms", L, 1, 2, -12), ae.UpdateLeaves()
    tr = am.run(plan, N, L, s, "sparse7")
    c, p = ac.adaptive(plan, N, L, s, 1)
    v = ac.simulate(c, p, tr)
    a, e = ae.area(c, leaves), ae.energy(c, v, leaves)
    assert tuple(a) == tuple(e) == ac.ITEMS and all(len(q) == 2 for q in e.values())
    cells = sum(leaves[ae.leaf_key(c, n)].area for n in range(len(c.op)) if ae.leaf_key(c, n))
    regs = sum(w for w, o in zip(c.w, c.op) if o == "reg") * leaves.lib[estimator.DFF].area
    assert abs(sum(a.values()) / (cells + regs) - 1) < 1e-12
    c.items = ["mul"] * len(c.items)
    one = ae.energy(c, v, leaves)
    assert np.allclose(one["mul"], np.sum(list(e.values()), 0), rtol=1e-12)
    assert not any(sum(one[i]) for i in ac.ITEMS[1:])
    assert (e["pre"] == [0, 0]) == (not plan) and e["store"][0] > 0 and e["grad"][1] > 0


def t_leaf(kind, wa, wc, extra):
    """energy() compares every output bit of the mapped netlist with the integer model."""
    rng, c = np.random.default_rng(2), ac.Circuit("grad")
    a, b = c.input(wa), c.input(wc)
    draw = lambda w: rng.integers(-(1 << w - 1), 1 << w - 1, NB) if w <= ac.WORD else rng.integers(0, 2, (w, NB))
    n = c.add(a, b, extra or 1) if kind in ("add", "shift_add") else c.mul(a, b) if kind == "mul" else c._new(
        kind, (a, b), ac.clog2(wa) + 1 if kind == "signs" else wa)
    if kind == "shift_add":
        c.drop_low(n, 5)
    v = c.values({a: draw(wa), b: draw(wc)})
    if kind == "signs":  # against the products of signs
        sa, sb = (1 - 2 * c.bits(v, q) for q in (a, b))
        assert np.array_equal(2 * v[n], (sa * sb).sum(0))
    assert sum(ae.energy(c, v, ae.UpdateLeaves())["grad"]) > 0


def t_maintenance():
    """Keeping every combined coefficient in an accumulator, (32, 32), LMS: near the value measured beforehand."""
    b = ae.maintenance_b(HYB, 32, 32, Setting("lms", 32, 1, 2, -13), ae.UpdateLeaves())
    assert abs(b["area"] / 63964 - 1) < 0.02 and b["clock_pj"] > 0, b
    d = ae.maintenance_b((), 32, 32, Setting("lms", 32, 1, 2, -13), ae.UpdateLeaves())
    c, _ = ac.adaptive((), 32, 32, Setting("lms", 32, 1, 2, -13), 0)
    assert abs(d["area"] / ae.area(c, ae.UpdateLeaves())["store"] - 1) < 1e-9  # no combined ones: just the taps
    return {k: round(v, 1) for k, v in b.items()}


FLOWS = {"fast_lms": (("F2h", "P2", "P2"), Setting("lms", 8, 1, 2, -12), 1), "fast_ss": (("F2h", "P2", "P2"), Setting("ss", 4, 16, 2, -3), 0),
         "direct_lms": ((), Setting("lms", 8, 1, 2, -12), 0), "direct_ss": ((), Setting("ss", 8, 1, 2, -5), 0),
         "early": (("P2", "P2", "T2"), Setting("lms", 4, 1, 2, -12, True), 0)}


def t_synth_area(plan, N, L, s, k):
    """Whole design through Yosys against the sum of its leaves."""
    c, p = ac.adaptive(plan, N, L, s, k)
    dd = WORK / "adapt_check" / f"area_{'o'.join(plan) or 'direct'}_{N}_{L}_{s.alg}{s.P}"
    dd.mkdir(parents=True, exist_ok=True)
    (dd / "rtl.v").write_text(ac.emit(c, p, "dut"))
    got, want = p4_run.stage_syn(dd, {"top": "dut"})["area_um2"], sum(ae.area(c, ae.UpdateLeaves()).values())
    assert abs(got / want - 1) < 1e-4, (got, want)


def t_flow(name):
    """Synthesis, gate-level simulation and OpenSTA of a (6, 8) design."""
    plan, s, k = FLOWS[name]
    tr, leaves = am.run(plan, 6, 8, s, "sparse7"), ae.UpdateLeaves()
    c, p = ac.adaptive(plan, 6, 8, s, k)
    v = ac.simulate(c, p, tr)
    r = ar.flow(WORK / "adapt_check" / name, c, p, v)  # raises unless outputs, accumulators and activity agree
    ones = sum(int(np.binary_repr(int(a) & (1 << c.w[p.acc[0]]) - 1).count("1")) for a in tr.acc[0])
    assert r["set_flip_flops"] == ones > 0, r
    hard = [n for n in range(len(c.op)) if c.op[n] not in ("in", "view")]
    assert r["nets_checked"] >= sum(c.w[n] for n in hard), r
    wrong, n = list(v), next(n for n in hard if c.items[n] == "grad")
    b = c.bits(v, n)[0]
    k = max(k for k in range(WARM + 1, NB - 1) if b[k - 1] == b[k] == b[k + 1])  # elsewhere a flip keeps the count
    wrong[n] = wrong[n] ^ (np.arange(NB) == k)  # one extra pulse on one bit must be noticed
    try:
        ar.check_activity((WORK / "adapt_check" / name / "gate.saif").read_text(), c,
                          {f"ybus[{i}]": bit for i, bit in enumerate((q, i) for q in p.y + p.acc for i in range(c.w[q]))}, wrong)
        raise ValueError("a wrong activity passes")
    except AssertionError as e:
        assert "on 1 nets" in str(e), e
    e1 = sum(map(sum, ae.energy(c, v, leaves).values()))
    assert abs(r["area_um2"] / sum(ae.area(c, leaves).values()) - 1) < 1e-4
    assert abs(e1 / r["E"] - 1) < 0.02, (e1, r["E"])
    return f"E1 {e1:.2f} E2 {r['E']:.2f} pJ ({e1 / r['E'] - 1:+.2%}), {r['nets_checked']} nets"


# ------------------------------------------------------------------ task 3: grid and report

def t_structures():
    s = ar.structures(32, 32)
    assert s == {"direct": (), "sparse7": HYB, "exact": ("P2",) * 4 + ("T2",)}, s
    assert ar.exact_with(HYB, 32, 32) is None  # not even with free pre-issue
    assert ar.exact_with(("P2",) * 4 + ("T2",), 32, 32) is True and ar.exact_with(("P2",) * 5, 32, 32) is False
    for N, L in ((24, 48), (48, 128)):  # every name was measured by the search
        fronts = json.loads(ar.FRONTS.read_text())[f"N{N}_L{L}"]
        for name, plan in ar.structures(N, L).items():
            assert name == "exact" or "o".join(plan) in fronts["designs"] or not plan, (name, plan)


def t_row(plan, k_max):
    """One row holds every depth; the parts agree with a direct evaluation."""
    j = ae.Job("loop", 6, 8, plan, "lms", 8, 1, 2, False, "sparse7")
    r, leaves = ae.row(j), ae.UpdateLeaves()
    assert list(r["k"]) == [str(k) for k in range(k_max + 1)]
    s = Setting("lms", 8, 1, 2, r["step"])
    c, p = ac.adaptive(plan, 6, 8, s, k_max)
    tr = am.run(plan, 6, 8, s, "sparse7")
    e = ae.energy(c, ac.simulate(c, p, tr), leaves)
    assert r["k"][str(k_max)] == {"area": ae.area(c, leaves), "E": e} and r["mse"] == tr.mse_db
    assert 0 <= r["zero"] <= 1 and 0 < r["frozen"] < sum(map(sum, (e[i] for i in ("mul", "pre", "post"))))
    if plan:  # F2h∘P2²: some multipliers feed outputs of two ages
        assert r["dup"]["muls"] > 0 and r["dup"]["area"] > 0 and r["b"]["area"] > r["k"]["0"]["area"]["store"]
    else:
        assert r["dup"]["muls"] == 0
    fixed = ae.row(ae.Job("fixed", 6, 8, plan, cond="sparse7"))
    assert 0 < fixed["E"] < 3 * r["frozen"]
    return {"step": r["step"], "frozen": round(r["frozen"], 1), "fixed": round(fixed["E"], 1), "dup": r["dup"]}


def _flaky(j):
    if j.D == 8:
        raise RuntimeError("worker died")
    return _logged(j)


def _logged(j):
    with open(j.cond, "a") as f:  # one line per computed row
        f.write(f"{j.D}\n")
    return {"D": j.D}


def t_grid_resume():
    """A run that dies keeps its finished rows; the next one computes only the rest."""
    with tempfile.TemporaryDirectory() as t:
        log, store = str(Path(t) / "log"), Path(t) / "rows.jsonl"
        jobs = [ae.Job("loop", 6, 8, (), "lms", 8, 1, D, False, log) for D in (1, 2, 3, 8, 4)]
        try:
            ar.run_jobs(jobs, Store(store), 1, _flaky)
            raise AssertionError("no error")
        except RuntimeError:
            pass
        before = Path(log).read_text().split()
        assert before[:3] == ["1", "2", "3"] and "8" not in before
        got = ar.run_jobs(jobs, Store(store), 2, _logged)
        assert got == [{"D": j.D} for j in jobs]
        assert sorted(Path(log).read_text().split()) == ["1", "2", "3", "4", "8"]  # nothing twice


def t_grid_jobs():
    """Limited gradient depths, and the grid as it was fixed in advance (docs/method.md)."""
    jobs = ar.jobs([(24, 48), (32, 32)])
    assert len(jobs) == len(set(jobs))
    small = [j for j in jobs if (j.N, j.L) == (24, 48) and j.kind == "loop"]
    assert {(j.alg, j.P, j.K, j.D, j.cond) for j in small} == {
        ("lms", 48, 1, 2, "sparse7"), ("lms", 4, 1, 2, "sparse7"), ("ss", 48, 1, 2, "sparse7"), ("ss", 4, 16, 2, "sparse7")}
    wide = {(j.plan, j.ahead, j.D, j.cond) for j in jobs if (j.N, j.L) == (32, 32) and j.kind == "loop"}
    ex = ("P2",) * 4 + ("T2",)
    for D in (2, 8):
        for cond in ("sparse7", "dense1"):
            assert {(ex, True, D, cond), (ex, False, D, cond), (HYB, False, D, cond), ((), False, D, cond)} <= wide
    assert not any(j.ahead and j.plan != ex for j in jobs if j.L == 32)
    assert {(j.plan, j.ahead, j.D) for j in jobs if j.kind == "stable"} >= {(HYB, False, 2), (HYB, False, 8), (ex, True, 8), ((), False, 2)}
    assert ae.depths(24, 48, "lms", 48) == [0, 1, 2, 3] and ae.depths(33, 32, "lms", 32) == [0]
    assert ae.depths(32, 32, "lms", 4) == ae.depths(32, 32, "ss", 32) == [0]


def t_step_row():
    """A row at a given step: at the step the rule picks it is the grid's row; other steps really change the loop."""
    j = ae.Job("loop", 6, 8, ("F2h", "P2", "P2"), "lms", 8, 1, 2, False, "sparse7")
    r = ae.row(j)
    at = lambda q: ar.step_row(j._replace(kind=f"step{q}"))
    assert at(r["step"]) == {k: r[k] for k in ("step", "mse", "k")}
    low = at(r["step"] - 2)
    assert low["step"] == r["step"] - 2 and low["mse"] != r["mse"] and low["k"].keys() == r["k"].keys()
    assert low["k"]["0"]["E"]["mul"] != r["k"]["0"]["E"]["mul"]


def t_step_jobs():
    """Direct form and the cheapest structure, one and two steps below the step that each of them picked."""
    other = ("P2",) * 4 + ("T2",)
    get = lambda j: _row(100.0 if not j.plan else 60.0 if j.plan == HYB else 80.0, step=-13 if j.plan != HYB else -14)
    todo = ar.step_jobs([(32, 32)], get)
    assert {(j.plan, j.kind) for j in todo} == {((), "step-14"), ((), "step-15"), (HYB, "step-15"), (HYB, "step-16")}
    assert len(todo) == len(set(todo)) == 16 and not any(j.plan == other for j in todo)
    assert {(j.alg, j.P, j.K) for j in todo} == {("lms", 32, 1), ("lms", 4, 1), ("ss", 32, 1), ("ss", 4, 16)}


def _row(E, A=1000.0, step=-13, **more):
    """Synthetic grid row; E, A: numbers, or {depth: number}."""
    E, A = ({"0": v} if not isinstance(v, dict) else v for v in (E, A))
    part = lambda v: {i: v / 7 for i in ac.ITEMS}
    return {"step": step, "mse": -20.5, "mse_fixed": -20.9, "zero": 0.3, "frozen": 1.0, "b": {"area": 9.0, "clock_pj": 1.0},
            "dup": {"muls": 0, "area": 0.0, "E": 0.0},
            "k": {q: {"area": part(A[q] if q in A else A["0"]), "E": {i: [v / 14, v / 14] for i in ac.ITEMS}} for q, v in E.items()}, **more}


def t_best_depth():
    assert ar.best_depth(_row({"0": 100.0, "1": 80.0, "2": 90.0})) == "1"
    assert ar.best_depth(_row({"0": 100.0, "1": 80.0, "2": 80.5}, {"0": 9.0, "1": 8.0, "2": 7.0})) == "2"  # tie: smaller area
    assert ar.best_depth(_row({"0": 100.0, "1": 80.0, "2": 82.0}, {"0": 9.0, "1": 8.0, "2": 7.0})) == "1"


def t_report():
    base, win, tie = _row(100.0), _row(95.0, 900.0, step=-14), _row(98.0)
    assert "tie" in ar.compare(tie, base) and "saves" not in ar.compare(tie, base)
    assert "0.950" in ar.compare(win, base) and "0.900" in ar.compare(win, base) and "saves" in ar.compare(win, base)
    assert "step" in ar.compare(win, base) and "step" not in ar.compare(tie, base)  # another step than direct is marked
    assert "diverged" in ar.compare({"diverged": "all steps"}, base) and "diverged" in ar.compare(win, {"diverged": "all steps"})

    def get(j, dead=()):
        if j.kind.startswith("step"):  # one step below: 100 against 70; two: 100 against 99
            return _row(100.0 if not j.plan else 70.0 if j.kind == "step-14" else 99.0, step=int(j.kind[4:]))
        if j.kind != "loop":
            return {"log2mu": -8.0} if j.kind == "stable" else {"E": 1.0, "zero": 0.5}
        return {"diverged": "all steps"} if j.plan in dead else _row(100.0 if not j.plan else 60.0)
    text = ar.report([(32, 32)], get)
    assert "LMS all phases: saves at 1" in text and all(f"## {i}." in text for i in range(1, 10))
    steps = text[text.index("## 9."):]
    assert "| LMS all phases | 0 | 1.00–1.00 | 0.60–0.60 | 1 | 0 | 0 |" in steps
    assert "| LMS all phases | -1 | 1.00–1.00 | 0.70–0.70 | 1 | 0 | 0 |" in steps
    assert "| LMS all phases | -2 | 1.00–1.00 | 0.99–0.99 | 0 | 1 | 0 |" in steps  # a tie is not counted as a saving
    assert "1.000 / 0.700 saves" in steps and "1.000 / 0.990 tie" in steps
    # (b) instead of (a), plain gradient: 1000 - 2 of 7 parts + 9
    assert f"{1.0:.3f} → {(1000 - 2000 / 7 + 9) / 1000:.3f}" in text[text.index("## 4."):text.index("## 5.")]
    prose = text.count("diverged")
    for dead in ({HYB}, {HYB, ("P2",) * 4 + ("T2",)}, {()}):  # listed, not dropped
        text = ar.report([(32, 32)], lambda j: get(j, dead))
        assert text.count("diverged") >= prose + 4, dead
        assert HYB in dead or "F2h³∘P2²" in text


def t_digest():
    """Committed copy of the rows that the figure draws: direct form and the fast structure of least energy."""
    def get(j):
        r = _row(100.0 if not j.plan else 60.0 if j.plan == HYB else 80.0)
        return r
    d = ar.digest([(32, 32)], get)
    p = d["points"]["N32_L32"]
    assert set(p) == {"LMS all phases", "LMS 4 phases", "sign-sign all phases", "sign-sign 4 phases K=16"} and d["stamp"]
    for v in p.values():
        assert v["direct"]["structure"] == "direct" and v["best"]["structure"] == "o".join(HYB)
        for x, e in ((v["direct"], 100.0), (v["best"], 60.0)):
            assert set(x["E"]) == set(x["area"]) == set(ac.ITEMS) and abs(sum(x["E"].values()) - e) < 1e-9


def t_dup_stops():
    tolerate = _row(100.0, 1000.0, dup={"muls": 5, "area": 50.0, "E": 5.0})
    assert "needs a circuit" in ar.age_choice(tolerate, _row(110.0, 1100.0))
    assert "needs a circuit" not in ar.age_choice(tolerate, _row(104.0, 1100.0))
    assert "needs a circuit" not in ar.age_choice(tolerate, _row(110.0, 1040.0))
    assert "diverged" in ar.age_choice({"diverged": "all steps"}, _row(1.0))
    assert ar.age_choice(_row(100.0, 1000.0), _row(110.0, 1100.0)) == "no duplicates needed"  # every multiplier has one age


# ------------------------------------------------------------------ task 4: lock, E2 stages, verdict

def t_lock_refuses():
    """e2 starts only from a committed lock and with the files it was made from."""
    with tempfile.TemporaryDirectory() as t:
        root, ran = Path(t), []
        git = lambda *a: subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *a], cwd=root, check=True,
                                        capture_output=True)
        git("init", "-q")
        lock, model = root / "lock.json", root / "model.py"
        lock.write_text(json.dumps({"e1": {"a": {}, "b": {}}}))
        model.write_text("1")
        go = lambda: ar.e2(lock, [model], root, lambda d, spec: ran.append(d))
        git("add", "model.py")
        git("commit", "-qm", "model")
        raises(NotLockable, go)
        git("add", "lock.json")
        git("commit", "-qm", "lock")
        go()
        assert ran == ["a", "b"]
        model.write_text("2")
        raises(NotLockable, go)
        git("commit", "-qam", "changed")
        raises(NotLockable, go)
        assert ran == ["a", "b"]


def t_judge():
    names = ("N32_L32_ss_direct", "N32_L32_ss_X")
    pred = {n: {"area": {"total": a}, "E": {"total": e}} for n, a, e in zip(names, (1000.0, 500.0), (100.0, 50.0))}
    e2 = lambda e=50.0, a=500.0, base=100.0: {names[0]: {"area": 1000.0, "E": base}, names[1]: {"area": a, "E": e}}
    ok = lambda m: [r["pass"] for r in ar.judge(pred, m, list(names))]
    assert ok(e2()) == [True, True]
    assert ok(e2(e=50 / 0.952, base=100 / 0.952)) == [True, True]
    assert ok(e2(e=50 / 0.949, base=100 / 0.949)) == [False, False]  # 5.1 % too low, equal ratio
    assert ok(e2(e=52.0, base=98.2))[1] is True and ok(e2(e=52.4, base=98.6))[1] is False  # ratio off by 0.0295 and 0.0314
    assert ok(e2(a=500 / 1.0011)) == [True, False] and ok(e2(a=500 / 1.0009)) == [True, True]


def t_verify_text():
    """The verdict's table; the energy at the input ports is not in it but is stated."""
    row = lambda plan, e, port: {"design": f"N32_L32_lms_{plan}", "e1": e, "e2": e, "err": 0.0, "ratio_e1": e / 100, "ratio_e2": e / 100,
                                 "area_err": 0.0, "pass": True, "nets_checked": 5, "worst_slack_ns": -3.0, "p_port_switching_W": port}
    text = ar.verify_section({"rows": [row("direct", 100.0, 0.025), row("o".join(HYB), 70.0, 0.005)]})
    assert "2 items: all pass" in text and "| 25.0 | 1.000 | 4.00 | pass |" in text
    assert f"| 5.0 | {75 / 125:.3f} | 4.00 | pass |" in text


def t_e2_resume():
    """Finished stages are skipped; other inputs or another activity file start over."""
    c, p = ac.adaptive((), 6, 8, Setting("ss", 4, 16, 2, -3), 0)
    v = ac.simulate(c, p, am.run((), 6, 8, Setting("ss", 4, 16, 2, -3), "sparse7"))
    calls = []

    def syn(dd, meta):
        calls.append("syn")
        return {"area_um2": 1.0}

    def gate(dd, *_):
        calls.append("gate")
        (dd / "gate.saif").write_text("activity")
        return {"nets_checked": 1}

    def power(dd, meta):
        calls.append("power")
        if len(calls) == 3:
            raise RuntimeError("Docker is not running")
        return {"p_internal_W": 0.001, "p_switching_W": 0.002}
    old = p4_run.ensure_lib, p4_run.stage_syn, ar._gate, p4_run.stage_power
    p4_run.ensure_lib, p4_run.stage_syn, ar._gate, p4_run.stage_power = lambda: None, syn, gate, power
    try:
        with tempfile.TemporaryDirectory() as t:
            dd, go = Path(t) / "d", lambda values=v: ar.flow(Path(t) / "d", c, p, values, resume=True)
            raises(RuntimeError, go)
            r = go()
            assert calls == ["syn", "gate", "power", "power"] and abs(r["E"] - 3) < 1e-12 and r["area_um2"] == 1.0
            assert go() == r and len(calls) == 4  # all done
            (dd / "gate.saif").write_text("another run")
            go()
            assert calls[4:] == ["gate", "power"], calls
            other = list(v)
            other[p.x[0]] = -1 - v[p.x[0]]  # another stimulus
            go(other)
            assert calls[6:] == ["syn", "gate", "power"], calls
            ar.flow(dd, c, p, other)  # without resume: everything
            assert calls[9:] == ["syn", "gate", "power"]
    finally:
        p4_run.ensure_lib, p4_run.stage_syn, ar._gate, p4_run.stage_power = old


CHECKS = [(t_tree, a) for a in ((HYB, 32, 32, 211), (("P2",) * 5, 32, 32, 211), (("P2",) * 4 + ("T4",), 32, 64, 130),
                                (HYB48, 48, 64, 438))]
CHECKS += [(t_gradient, a) for a in (*((32, 32, k) for k in range(6)), (32, 64, 5), (48, 64, 4), (24, 48, 3))]
CHECKS += [(t_depth, ())] + [(t_bits, (p, N, L)) for N, L, p in TINY] + [(t_ss_start, (2,)), (t_ss_start, (8,))]
CHECKS += [(t_wide_signs, a) for a in ((32, 64), (48, 128))] + [(t_ahead, ()), (t_overflow, ())]
CHECKS += [(t_pick_step, a) for a in (("lms", 32, 1, -13), ("ss", 4, 16, -3))] + [(t_error_shift, ())]
CHECKS += [(t_frozen, a) for a in (((), 32, 32), (HYB, 32, 32))] + [(t_max_stable, ())]
CHECKS += [(t_filter_area, a) for a in ((HYB, 32, 32), ((), 32, 32), (("P2",) * 4 + ("T2", "T2"), 32, 64))]
CHECKS += [(t_items, a) for a in ((("F2h", "P2", "P2"), 6, 8), ((), 6, 8))] + [(t_maintenance, ())]
CHECKS += [(t_leaf, a) for a in (("signs", 4, 4, 0), ("signs", 32, 32, 0), ("signs", 128, 128, 0), ("shift_add", 19, 19, 1),
                                 ("shift_add", 12, 19, -1), ("and", 4, 1, 0), ("add", 9, 11, -1), ("mul", 9, 10, 0))]
CHECKS += [(t_structures, ()), (t_row, (("F2h", "P2", "P2"), 1)), (t_row, ((), 1)), (t_grid_resume, ()), (t_grid_jobs, ()),
           (t_step_row, ()), (t_step_jobs, ()),
           (t_best_depth, ()), (t_report, ()), (t_digest, ()), (t_dup_stops, ()), (t_lock_refuses, ()), (t_judge, ()), (t_verify_text, ()), (t_e2_resume, ())]
FLOW = [(t_synth_area, a) for a in ((HYB, 32, 32, Setting("ss", 4, 16, 2, -3), 0), ((), 6, 8, Setting("lms", 4, 1, 2, -12), 0),
                                    (("P2", "P2", "T2"), 12, 8, Setting("lms", 8, 1, 8, -14, True), 2))]
FLOW += [(t_flow, (n,)) for n in FLOWS]


def call(job):
    f, args = job
    try:
        return f(*args), None
    except Exception:
        return None, traceback.format_exc(limit=-3)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    ap.add_argument("--flow", action="store_true")
    a = ap.parse_args()
    name = lambda j: " ".join([j[0].__name__[2:], *(str(x) if not isinstance(x, tuple) else "o".join(map(str, x)) or "direct"
                                                    for x in j[1])])
    jobs = [j for j in CHECKS + (FLOW if a.flow else []) if a.only in name(j)]
    fails = 0
    with ProcessPoolExecutor(6) as ex:
        for j, (r, err) in zip(jobs, ex.map(call, jobs)):
            fails += err is not None
            print("FAIL" if err else "ok  ", name(j), "" if r is None else r, flush=True)
            if err:
                print(err)
    print(f"RESULT: {'PASS' if jobs and not fails else 'FAIL'} ({len(jobs) - fails} ok, {fails} failed)")
    return 0 if jobs and not fails else 1


if __name__ == "__main__":
    sys.exit(main())
