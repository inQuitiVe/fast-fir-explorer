#!/usr/bin/env python3
"""Checks of the layered estimator (docs/method.md).  Exit code 1 on any failure.

Run:  uv run --with numpy python scripts/check_estimator.py [--only NAME] [--regress]
--only     substring filter on check names
--regress  also compare with the designs already in build/p4/hier (SKIP, not pass, when absent)
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import tempfile
import time
import traceback
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from pathlib import Path

import numpy as np

import p4_run
from cost_model import build_direct, circuit_energy, make_data, model_toggles
from emit_verilog import emit
from estimator import (Cond, UnsupportedStructure, area, conditions, e0, e0_energy, e1, fit_constants, leaf_keys,
                       make_graph, margin, select, slack)
import estimator_run as er
from estimator_run import (Job, NotLockable, Store, assert_locked, assert_lockable, distinct, enumerate_plans, gate_a,
                           gate_b, run_many, sample_designs)
from ffa_model import Built, Graph, build
from leaf_lib import LeafLib
from liberty import load_lib, lookup, lookup1
from netlist_eval import Netlist, clock_energy

NB, WARM = p4_run.NB, p4_run.WARM
TINY = [(6, 8, ()), (8, 8, ("P2", "P2", "P2")), (6, 8, ("F2h", "F2h", "P2")),
        (12, 8, ("P2", "P2", "T2")), (24, 8, ("F2", "P2", "T2")), (12, 12, ("F3h", "F2h", "P2"))]  # () = direct


def tiny_graph(N, L, plan, h):
    """Graph, active taps and padded coefficients, built here independently of estimator.make_graph."""
    if not plan:
        return build_direct(h, L), np.ones(N, bool), h
    Np = -(-N // L) * L
    hp = np.concatenate((h, np.zeros(Np - N, np.int64)))
    return build(list(plan), Np, h=hp), np.arange(Np) < N, hp


def synth_tiny(dd: Path, N, L, plan):
    """Run one design through the P4 emitter and synthesis; returns (netlist, graph, active, x, h, meta)."""
    xq, _, h, *_ = make_data(N, L)
    b, act, hp = tiny_graph(N, L, plan, h)
    text, meta = emit(b, act, hp, "dut_tiny", hier=True)
    meta["top"] = "dut_tiny"
    (dd / "rtl.v").write_text(text)
    meta["area"] = p4_run.stage_syn(dd, meta)["area_group_um2"]
    nl = Netlist(dd / "netlist.v", load_lib())
    nl.run(xq, [(v >> i) & 1 for _, w, v in meta["coefs"] for i in range(w)])
    return nl, b, act, xq, h, meta


# ------------------------------------------------------------------ task 1

def t_lookup():
    tab = ((0.0, 1.0), (0.0, 10.0), (0.0, 10.0, 100.0, 110.0))
    assert lookup([tab], 0.5, 5.0) == 55.0
    assert lookup([tab], -1.0, 20.0) == 20.0  # slew clamped, load extrapolated
    assert lookup([tab, tab], np.array([0.5, 1.0]), np.array([5.0, 0.0])).tolist() == [55.0, 100.0]
    real = load_lib()["XOR2_X1"].slew["Z"][0][2]
    for s, c in ((0.0, 0.0), (0.0123, 7.7), (0.2, 61.8), (0.9, 90.0)):  # last one is outside the table
        assert abs(lookup1([real], s, c) / lookup([real], s, c) - 1) < 1e-12


def t_xor_arcs():
    pins = [rp for rp, edge, _ in load_lib()["XOR2_X1"].slew["Z"] if edge == "rise"]
    assert pins.count("A") > 1  # several arcs per pin must survive parsing


def t_cell_values():
    lib = load_lib()
    assert lib["DFF_X1"].seq and not lib["XOR2_X1"].seq
    areas = p4_run.lib_areas()  # a separate parser
    assert {c: lib[c].area for c in areas} == areas and len(lib) > 100
    assert set(lib["DFF_X1"].cap) == {"D", "CK"} and set(lib["DFF_X1"].fn) == {"Q", "QN"}


def t_clock_energy():
    """DFF_X1 clock pin, by hand from the liberty text at the smallest slew: four `when` groups, two of
    them with rise_power(scalar) = 0.  A scalar table is a value, not a missing table."""
    groups = [(4.497803, 2.441622), (7.580013, 0.0), (7.539890, 0.0), (4.265302, 2.627385)]
    want = sum(f + r for f, r in groups) / 8
    assert abs(clock_energy(load_lib()["DFF_X1"]) - want) < 1e-9, (clock_energy(load_lib()["DFF_X1"]), want)


def t_netlist(N, L, plan):
    with tempfile.TemporaryDirectory() as td:
        nl, b, act, xq, h, meta = synth_tiny(Path(td), N, L, plan)
    y = nl.output(meta["ywid"])
    assert np.array_equal(y, np.convolve(xq, h)[: NB * L].reshape(NB, L)), "output != convolution"
    tog, _ = model_toggles(b, act, xq, WARM, NB)
    got, n_cmp = nl.toggles(), 0
    for net, t in got.items():
        m = re.fullmatch(r"n(\d+)\[(\d+)\]", net)
        if m:
            assert t == tog[int(m[1])][int(m[2])], (net, t, tog[int(m[1])][int(m[2])])
            n_cmp += 1
    assert n_cmp > 0
    E = nl.energy()
    assert set(E) == {"mul", "add", "top"} and all(v > 0 for g in E.values() for v in g), E


def t_regress_netlist(N, L, structure, pJ):
    path = p4_run.WORK / "hier" / f"N{N}_L{L}_{structure}" / "netlist.v"
    if not path.exists():
        return "SKIP"
    meta = json.loads((path.parent / "meta.json").read_text())
    nl = Netlist(path, load_lib())
    nl.run(make_data(N, L)[0], [(v >> i) & 1 for _, w, v in meta["coefs"] for i in range(w)])
    got = sum(map(sum, nl.energy().values()))
    assert abs(got - pJ) < 0.05, got
    return f"{got:.2f} pJ"


# ------------------------------------------------------------------ task 2

@contextmanager
def raises(exc):
    try:
        yield
    except exc:
        return
    raise RuntimeError(f"{exc.__name__} not raised")


def t_compose(N, L, plan):
    """The leaf estimator equals the netlist evaluator: cells, area and every energy term."""
    with tempfile.TemporaryDirectory() as td:
        nl, b, act, xq, h, meta = synth_tiny(Path(td), N, L, plan)
        leaves = LeafLib(Path(td) / "leaves.json")
        conds = conditions(N, L)
        r = e1(plan, N, L, conds, leaves)
    for g, um2 in meta["area"].items():
        assert abs(r["area"][g] - um2) <= 1e-6 * max(um2, 1), (g, r["area"][g], um2)
    assert abs(r["area"]["total"] / sum(meta["area"].values()) - 1) < 1e-6
    b2, act2 = make_graph(plan, N, L, h)
    assert b2.g.op == b.g.op and np.array_equal(act2, act)
    keys, cells = Counter(), {}
    for c, name, _ in nl.cells:
        m = re.match(r"u_(?:mul|add)_n(\d+)_", name)
        if m:
            cells.setdefault(int(m[1]), Counter())[c] += 1
    for k, n in leaf_keys(b2, act2).items():
        keys[tuple(sorted(Counter(c for c, _ in leaves[k].cells).items()))] += n
    assert keys == Counter(tuple(sorted(c.items())) for c in cells.values()), "leaf cells != netlist cells"
    assert [c.name for c in conds] == ["sparse7", "dense1"]
    for c in conds:
        hp = np.concatenate((c.h, np.zeros(b.N - N, np.int64)))
        nl.run(c.xq, [(int(b.g.mul_row[n] @ hp) >> i) & 1 for n, w, _ in meta["coefs"] for i in range(w)])
        ref, got = nl.energy(), r["E"][c.name]
        for g in ref:
            for i in (0, 1):
                assert abs(got[g][i] - ref[g][i]) <= 1e-6 * ref[g][i], (c.name, g, i, got[g], ref[g])
        assert abs(got["total"] - sum(map(sum, ref.values()))) < 1e-9 * got["total"]


def t_negation():
    g = Graph()
    x = g.input()
    E = np.eye(2, dtype=np.int64)
    live, dead = g.mul(x, 3, 1, E[0]), g.mul(x, 5, 1, E[1])
    b, act = Built(g, [x], [g.add(dead, live, -1)], 1, 2), np.array([True, False])  # y = 0 - 3x
    with raises(UnsupportedStructure):
        leaf_keys(b, act)


def t_one_tap():
    N, L, plan = 8, 8, ("P2", "P2", "P2")
    xq, h = make_data(N, L)[0], np.array([100, 0, 0, 0, 0, 0, 0, 0])
    with tempfile.TemporaryDirectory() as td:
        leaves = LeafLib(Path(td) / "leaves.json")
        r = e1(plan, N, L, [Cond("one", xq, h), Cond("still", 0 * xq, h)], leaves)
    assert np.isfinite(r["E"]["one"]["total"]) and r["E"]["one"]["total"] > 0
    assert r["E"]["still"]["mul"] == [0.0, 0.0] and r["E"]["still"]["add"] == [0.0, 0.0]
    assert r["E"]["still"]["top"][0] > 0  # clock pins only


def t_wrong_leaf():
    """A leaf that computes something else must stop the estimate."""
    N, L, plan = 8, 8, ("P2", "P2", "P2")
    with tempfile.TemporaryDirectory() as td:
        leaves = LeafLib(Path(td) / "leaves.json")
        conds = conditions(N, L, ("sparse7",))
        b, act = make_graph(plan, N, L, conds[0].h)
        leaves.ensure(leaf_keys(b, act))
        cells = leaves[max(k for k in leaf_keys(b, act) if k[0] == "mul")].cells
        i = next(i for i, (c, _) in enumerate(cells) if c == "NAND2_X1")
        cells[i] = ("NOR2_X1", cells[i][1])
        with raises(AssertionError):
            e1(plan, N, L, conds, leaves)


def t_stale_cache():
    with tempfile.TemporaryDirectory() as td:
        p, k = Path(td) / "leaves.json", ("add", 7, 7, 8, 1)
        LeafLib(p).ensure([k])
        assert LeafLib(p)[k].area > 0  # kept on disk
        d = json.loads(p.read_text())
        assert d["stamp"] == LeafLib(p).stamp
        d["stamp"] = "old"
        p.write_text(json.dumps(d))
        with raises(KeyError):
            LeafLib(p)[k]


def t_conditions():
    names = ("sparse7", "sparse11", "sparse12", "dense1", "dense2", "long")
    c = {q.name: q for q in conditions(6, 8, names)}
    assert tuple(c) == names
    for s in (7, 11, 12):
        xq, _, h, *_ = make_data(6, 8, s)
        assert np.array_equal(c[f"sparse{s}"].xq, xq) and np.array_equal(c[f"sparse{s}"].h, h)
    for k in (1, 2):
        assert np.array_equal(c[f"dense{k}"].h, np.random.default_rng(k).integers(-256, 256, 6))
        assert np.array_equal(c[f"dense{k}"].xq, c["sparse7"].xq)
    assert not np.array_equal(c["long"].xq, c["sparse7"].xq)


E1_PJ = {(32, 32): {"direct": 422.5, "P2oP2oP2oP2oP2": 286.4, "P2oP2oP2oT4": 311.7, "F2hoF2hoP2oP2oP2": 273.9},
         (16, 64): {"direct": 476.7, "P2oP2oP2oP2oP2oP2": 517.2, "P2oP2oP2oP2oT4": 386.2,
                    "F2hoF2hoF2hoP2oP2oP2": 492.0},
         (32, 64): {"direct": 711.3, "P2oP2oP2oP2oP2oP2": 610.6, "P2oP2oP2oP2oT4": 508.0,
                    "F2hoF2hoF2hoP2oP2oP2": 573.1}}


def t_regress_e1(N, L, structure, pJ):
    """Same RTL text as the P4a run, same energy as measured on 2026-12-22, same area as Yosys."""
    dd = p4_run.WORK / "hier" / f"N{N}_L{L}_{structure}"
    if not dd.exists():
        return "SKIP"
    plan = () if structure == "direct" else tuple(structure.split("o"))
    c = conditions(N, L, ("sparse7",))
    b, act = make_graph(plan, N, L, c[0].h)
    hp = np.concatenate((c[0].h, np.zeros(b.N - N, np.int64)))
    assert emit(b, act, hp, f"dut_{dd.name}", hier=True)[0] == (dd / "rtl.v").read_text(), "RTL text changed"
    leaves = LeafLib()
    t0 = time.time()
    r = e1(plan, N, L, c, leaves)
    dt = time.time() - t0
    um2 = json.loads((dd.parent / "results.json").read_text())[dd.name]["area_um2"]
    assert abs(area(b, act, leaves)["total"] / um2 - 1) < 1e-6 and r["area"]["total"] == area(b, act, leaves)["total"]
    assert abs(r["E"]["sparse7"]["total"] - pJ) < 0.1, r["E"]["sparse7"]["total"]
    return f"{r['E']['sparse7']['total']:.2f} pJ in {dt:.1f} s"


# ------------------------------------------------------------------ task 3

def t_select():
    A, E = np.array([1., 1., 2., 2.]), np.array([10., 10.5, 9.9, 8.])
    assert np.allclose(slack(A, E), [0, .05, .2375, 0])
    assert np.allclose(slack(A[::-1], E[::-1]), [0, .2375, .05, 0])  # any order
    assert select(A, {"s": E}, 0.10) == ([0, 1, 3], 0)
    assert select(A, {"s": E, "d": np.array([10., 10., 8., 9.])}, 0.10) == ([0, 1, 2, 3], 0)
    assert select(A, {"s": E}, 0.10, limit=2) == ([0, 3], 1)
    assert select(A, {"s": E}, 0.0) == ([0, 3], 0)  # the front itself always stays


def t_fit():
    rng = np.random.default_rng(3)
    k = {"mul": 10.0, "add": 20.0, "reg": 13.0}
    pairs = []
    for _ in range(6):
        tog = {c: dict(zip(k, rng.uniform(1e3, 1e4, 3))) for c in ("sparse7", "dense1")}
        E = {c: {g: [0.7 * t[q] * k[q] / 1e3, 0.3 * t[q] * k[q] / 1e3] for g, q in
                 (("mul", "mul"), ("add", "add"), ("top", "reg"))} for c, t in tog.items()}
        for v in E.values():
            v["total"] = sum(map(sum, v.values()))
        pairs.append(({"area": 1.0, "tog": tog}, {"E": E}))
    got = fit_constants(pairs)
    assert set(got) == set(k) and all(abs(got[q] / k[q] - 1) < 1e-9 for q in k), got
    assert abs(e0_energy(pairs[0][0], got)["dense1"] / pairs[0][1]["E"]["dense1"]["total"] - 1) < 1e-9
    assert abs(margin([pairs[:3], pairs[3:]], got)) < 1e-9
    pairs[4][1]["E"]["dense1"]["total"] *= 1.2  # one design 20 % off at the second point only
    assert abs(margin([pairs[:3], pairs[3:]], got) - 0.2) < 1e-9
    assert abs(margin([pairs[:3]], got)) < 1e-9


def t_e0(N, L, plan):
    with tempfile.TemporaryDirectory() as td:
        leaves, conds = LeafLib(Path(td) / "leaves.json"), conditions(N, L)
        a, b = e0(plan, N, L, conds, leaves), e1(plan, N, L, conds, leaves)
    assert abs(a["area"] / b["area"]["total"] - 1) < 1e-9
    for c in conds:  # toggles are those of the P3 model
        g, act = make_graph(plan, N, L, c.h)
        E = circuit_energy(g, act, c.xq)[1]
        assert a["tog"][c.name] == E and set(E) == {"mul", "add", "reg"}, (c.name, a["tog"][c.name], E)


# ------------------------------------------------------------------ task 4

def t_enumerate():
    assert [len(enumerate_plans(L)) for L in (16, 24, 32, 48, 64)] == [305, 1120, 1292, 5900, 5473]
    assert len(set(enumerate_plans(24))) == 1120 and enumerate_plans(24) == sorted(enumerate_plans(24))
    assert set(enumerate_plans(4)) == {("T4",)} | {(a, b) for a in ("F2", "P2", "F2h", "T2")
                                                  for b in ("F2", "P2", "F2h", "T2")}


def t_distinct():
    row = lambda a, *t: {"area": a, "tog": {"s": {"mul": t[0], "add": t[1], "reg": 1.0}}}
    rows = [row(10.0, 1, 2), row(10.0001, 1, 2), row(10.0, 1, 3), row(11.0, 1, 2), row(10.0, 1, 2)]
    assert distinct(rows) == ([0, 2, 3], {0: [1, 4]})


def fake_estimate(job):
    return {"made": "o".join(job.plan)}


def refuse(job):
    if job.plan == ("P2", "P2", "T2"):
        raise UnsupportedStructure("no such leaf")
    raise RuntimeError(f"{job} should have come from the store")


def t_resume():
    jobs = [Job("e0", 6, 8, p, ("sparse7",)) for p in (("P2", "P2", "P2"), ("T2", "P2", "P2"), ("P2", "P2", "T2"))]
    assert len({j.key("s") for j in jobs} | {jobs[0].key("other"), jobs[0]._replace(layer="e1").key("s"),
                                             jobs[0]._replace(conds=("dense1",)).key("s")}) == 6
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "sub" / "rows.jsonl"
        s = Store(p)
        s.put("a", {"v": 1})
        s.put("b", {"v": 2})
        with open(p, "a") as f:
            f.write('{"key": "x", "ro')  # killed while writing
        s = Store(p)
        assert s.get("a") == {"v": 1} and s.get("b") == {"v": 2} and s.get("x") is None
        s.put("c", {"v": 3})
        s = Store(p)
        assert [s.get(k) for k in "abc"] == [{"v": 1}, {"v": 2}, {"v": 3}] and s.get("x") is None
        s.put(jobs[1].key(), {"made": "earlier"})
        assert run_many(fake_estimate, jobs[:2], s, workers=2) == [{"made": "P2oP2oP2"}, {"made": "earlier"}]
        # a structure without leaves is recorded, anything already stored is not run again
        want = [{"made": "P2oP2oP2"}, {"made": "earlier"}, {"unsupported": "no such leaf"}]
        assert run_many(refuse, jobs, Store(p), workers=2) == want == run_many(refuse, jobs, Store(p), workers=2)
        with raises(RuntimeError):  # other errors stop the run
            run_many(refuse, [jobs[0]._replace(conds=("dense1",))], Store(p), workers=1)


# ------------------------------------------------------------------ task 5

def t_sample():
    near = list(range(100, 200))
    got = sample_designs(1000, [3, 150, 999], near, np.random.default_rng(0))
    assert got == sample_designs(1000, [3, 150, 999], near, np.random.default_rng(0))
    assert len(got) == 20 == len(set(got)) and not set(got) & {3, 150, 999} and max(got) < 1000
    assert sum(100 <= i < 200 for i in got) >= 10  # half come from near the front


def t_lockable():
    k = {"mul": 10.0, "add": 20.0, "reg": 13.0}
    assert_lockable(k, 0.25)
    for const, m in ((k, 0.2501), ({**k, "reg": 0.0}, 0.1), ({**k, "add": float("nan")}, 0.1), (k, float("nan"))):
        with raises(NotLockable):
            assert_lockable(const, m)


def t_assert_locked():
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        git = lambda *a: subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *a], cwd=root, check=True,
                                        capture_output=True)
        git("init", "-q")
        lock, model = root / "lock.json", root / "model.py"
        model.write_text("a = 1\n")
        git("add", "model.py")
        git("commit", "-qm", "model")
        lock.write_text("{}")
        with raises(NotLockable):  # not committed
            assert_locked(lock, [model], root)
        git("add", "lock.json")
        with raises(NotLockable):  # only staged
            assert_locked(lock, [model], root)
        git("commit", "-qm", "lock")
        assert_locked(lock, [model], root)
        with raises(NotLockable):  # git cannot compare it: not a pass
            assert_locked(lock, [Path(td).parent / "outside.py"], root)
        lock.write_text('{"margin": 1}')
        with raises(NotLockable):  # edited afterwards
            assert_locked(lock, [model], root)
        lock.write_text("{}")
        model.write_text("a = 2\n")
        git("commit", "-qam", "model changed after the lock")
        with raises(NotLockable):
            assert_locked(lock, [model], root)


# ------------------------------------------------------------------ task 6

def t_gate_a():
    def verdict(e1_ffa, e2_ffa, e1_direct=100.0, area=1.0):
        pred = {"N8_L8_direct": {"area": {"total": 500.0}, "E": {"total": e1_direct}},
                "N8_L8_P2oP2oP2": {"area": {"total": 300.0 * area}, "E": {"total": e1_ffa}}}
        e2 = {"N8_L8_direct": {"area": 500.0, "E": 100.0}, "N8_L8_P2oP2oP2": {"area": 300.0, "E": e2_ffa}}
        r = gate_a(pred, e2)
        assert r["pass"] == all(q["pass"] for q in r["designs"]) and len(r["designs"]) == 2
        return r["pass"]
    assert verdict(80, 80)
    assert not verdict(84.5, 80)  # energy error 5.6 %
    assert not verdict(75.2, 80, e1_direct=94)  # 6 % too low everywhere, so the ratio is right
    assert not verdict(83.5, 80)  # ratio +0.035
    assert verdict(99, 101)  # tie zone: the verdict is not counted
    assert not verdict(101, 96)  # verdict and ratio
    assert verdict(98.5, 96.5)  # both better than direct, ratio +0.02
    assert not verdict(80, 80, e1_direct=106)  # direct itself is off
    assert verdict(80, 80, area=1.0009) and not verdict(80, 80, area=1.002)
    with raises(KeyError):  # a predicted design without a measurement is not a pass
        gate_a({"N8_L8_direct": {"area": {"total": 1.0}, "E": {"total": 1.0}}}, {})


def t_gate_b():
    area_ = np.array([100., 80., 60., 50.])  # 0, 1 selected; 2, 3 dropped by E0 and sampled
    sel = {0: {"s": 10., "d": 10.}, 1: {"s": 12., "d": 12.}}
    bad = gate_b(area_, sel, {2: {"s": 9., "d": 20.}})  # smaller than everything kept: on both fronts
    assert not bad["pass"] and bad["on_front"] == [(2, "s"), (2, "d")]
    small = {**sel, 4: {"s": 8., "d": 8.}}
    ok = gate_b(np.append(area_, 40.), small, {2: {"s": 9., "d": 20.}, 3: {"s": 8.5, "d": 9.}})
    assert ok["pass"] and ok["on_front"] == [] and ok["sampled"] == 2


def t_blind_point():
    """The whole gate command on (6, 8), with E1 itself standing in for the measurements."""
    N, L, plans = 6, 8, [(), ("P2", "P2", "P2"), ("F2h", "F2h", "P2")]
    lock = {"const": {"mul": 12.0, "add": 20.0, "reg": 14.5}, "margin": 0.3, "limit": 5}
    old, er.BLIND = er.BLIND, [(N, L, p) for p in plans]
    try:
        with tempfile.TemporaryDirectory() as d:
            store = Store(Path(d) / "rows.jsonl")
            rows = run_many(er.estimate, [Job("e1", N, L, p, er.CONDS) for p in plans], store)
            lock["blind_e1"] = {er.design(N, L, p): {"area": q["area"], "E": q["E"]["sparse7"]} for p, q in zip(plans, rows)}
            e2 = {k: {"area": v["area"]["total"], "E": v["E"]["total"]} for k, v in lock["blind_e1"].items()}
            pt = er.blind_point(N, L, lock, e2, store)
            text = er.gates_report(lock, gate_a(lock["blind_e1"], e2), [pt])
            sv = er.survey(N, L, store)
            e1 = run_many(er.estimate, [Job("e1", N, L, p, er.CONDS) for p in sv.plans], store)
            want_spread = margin([list(zip(sv.rows, e1))], lock["const"])
            energy = [{c: q["E"][c]["total"] for c in er.CONDS} for q in e1]
            screen = (sv.area(), sv.energies(lock["const"]), lock["margin"])
            inside = set(select(*screen, 5)[0])
            kept = [(sv.area()[i], energy[i]) for i in inside] + [(rows[0]["area"]["total"], {c: rows[0]["E"][c]["total"] for c in er.CONDS})]
            far = [(sv.area()[i], energy[i]) for i in set(range(len(sv.plans))) - set(select(*screen, len(sv.plans))[0])]
    finally:
        er.BLIND = old
    assert pt["kept"] + pt["sampled"] == pt["distinct"] <= pt["plans"], pt  # fewer than 100 dropped: all sampled
    assert max(map(abs, pt["area_err"].values())) < 1e-9 and len(pt["area_err"]) == 2
    assert pt["kept"] == 5 and pt["cut"] == pt["capped"]["sampled"] > 0  # every design the cap cut goes to E1
    assert all(0 < gain < 1 for *_, gain in pt["capped"]["gains"])
    assert {(d, c) for d, c, _ in pt["capped"]["gains"]} == set(pt["capped"]["on_front"])
    assert "Supplement" in text
    for c in er.CONDS:
        areas, energies = zip(*[(a, e) for _, a, e, *_ in pt["front"][c]])
        assert list(areas) == sorted(areas) and list(energies) == sorted(energies, reverse=True)
    assert "Gate A: pass" in text and text.count("| (6, 8) |") >= 3
    assert pt["spread"] == want_spread > 0  # every design is kept or sampled, so all of them count
    assert pt["nearest"] == min((min(max(e[c] / k[c] for a, k in kept if a <= area) for c in er.CONDS) - 1
                                 for area, e in far), default=np.inf), (pt["nearest"], len(far))
    assert far and pt["nearest"] > 0  # the test point has designs that the margin itself drops
    assert f"{want_spread:.3f}" in text and "0.3000" in text  # next to the margin it should be compared with
    on = {**pt, "front": {c: [("inside", 0.5, 0.6, 1.0, True), ("outside", 0.6, 0.5, 0.9, False)] for c in er.CONDS}}
    lines = er.gates_report(lock, gate_a(lock["blind_e1"], e2), [on]).splitlines()
    assert all("| yes |" in q for q in lines if "| inside |" in q) and all("| no |" in q for q in lines if "| outside |" in q)
    assert sum("| inside |" in q or "| outside |" in q for q in lines) == 4


# ------------------------------------------------------------------ driver

CHECKS = [(t_lookup, ()), (t_xor_arcs, ()), (t_cell_values, ()), (t_clock_energy, ())] + [(t_netlist, t) for t in TINY] + [(t_compose, t) for t in TINY] + [
    (t_negation, ()), (t_one_tap, ()), (t_wrong_leaf, ()), (t_stale_cache, ()), (t_conditions, ()),
    (t_select, ()), (t_fit, ())] + [(t_e0, t) for t in TINY] + [(t_enumerate, ()), (t_distinct, ()), (t_resume, ()),
                                           (t_sample, ()), (t_lockable, ()), (t_assert_locked, ()),
                                           (t_gate_a, ()), (t_gate_b, ()), (t_blind_point, ())]
REGRESS = [(t_regress_netlist, t) for t in ((32, 32, "F2hoF2hoP2oP2oP2", 273.94), (32, 32, "P2oP2oP2oT4", 311.69))]
REGRESS += [(t_regress_e1, (*pt, s, e)) for pt, d in E1_PJ.items() for s, e in d.items()]


def call(job):
    f, args = job
    try:
        return f(*args), None
    except Exception:
        return None, traceback.format_exc(limit=-3)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    ap.add_argument("--regress", action="store_true")
    a = ap.parse_args()
    p4_run.ensure_lib()
    name = lambda j: " ".join([j[0].__name__[2:], *(str(x) if not isinstance(x, tuple) else "o".join(x) or "direct"
                                                    for x in j[1])])
    jobs = [j for j in CHECKS + (REGRESS if a.regress else []) if a.only in name(j)]
    fails = skips = 0
    with ProcessPoolExecutor(4) as ex:
        for j, (r, err) in zip(jobs, ex.map(call, jobs)):
            skips += r == "SKIP"
            fails += err is not None
            print("FAIL" if err else "SKIP" if r == "SKIP" else "ok  ", name(j), "" if r in (None, "SKIP") else r, flush=True)
            if err:
                print(err)
    print(f"RESULT: {'PASS' if jobs and not fails else 'FAIL'} ({len(jobs) - fails - skips} ok, {fails} failed, {skips} skipped)")
    return 0 if jobs and not fails else 1


if __name__ == "__main__":
    sys.exit(main())
