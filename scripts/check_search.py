#!/usr/bin/env python3
"""Checks of the structure search, the E2 predictions and the adder experiment
(docs/method.md).  Exit code 1 on any failure.

Run:  uv run --with numpy python scripts/check_search.py [--only NAME] [--regress]
--only     substring filter on check names
--regress  also reproduce the locked E1 predictions of the blind designs and run the P4 flow on a tiny design
"""
from __future__ import annotations

import argparse
import itertools
import json
import shutil
import subprocess
import sys
import tempfile
import traceback
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import adder_search as ads
import estimator_run
import p4_run
import search_run as sr
from check_estimator import TINY, raises
from estimator import SIX, conditions, e1, slack
from estimator_run import Store
from leaf_lib import LeafLib


# ------------------------------------------------------------------ task 1

def t_split(N, L, plan):
    """Adders before and after the multipliers add up to the adder group."""
    r = e1(plan, N, L, conditions(N, L), LeafLib())
    assert abs(r["area"]["pre"] + r["area"]["post"] - r["area"]["add"]) <= 1e-9 * r["area"]["add"]
    assert abs(sum(r["area"][g] for g in ("mul", "add", "top")) / r["area"]["total"] - 1) < 1e-12
    for e in r["E"].values():
        assert np.allclose(np.add(e["split"]["pre"], e["split"]["post"]), e["add"], rtol=1e-12, atol=0), e
        assert abs(sum(map(sum, (e[g] for g in ("mul", "add", "top")))) / e["total"] - 1) < 1e-12


def t_split_sides():
    """Direct form adds only after its multipliers; a fast structure on both sides, more of it after."""
    d = e1((), 6, 8, conditions(6, 8), LeafLib())
    assert d["area"]["pre"] == 0 and d["area"]["post"] > 0 and d["E"]["dense1"]["split"]["pre"] == [0.0, 0.0]
    f = e1(("P2", "P2", "P2"), 8, 8, conditions(8, 8), LeafLib())
    assert 0 < f["area"]["pre"] < f["area"]["post"]


def t_six():
    assert SIX == ("sparse7", "sparse11", "sparse12", "dense1", "dense2", "long")
    assert [c.name for c in conditions(6, 8, SIX)] == list(SIX)


def t_model_files():
    """Editing the P4 driver must not invalidate stored estimator rows."""
    assert "p4_run" not in estimator_run.MODEL_FILES and "flow_const" in estimator_run.MODEL_FILES
    for f in estimator_run.MODEL_FILES:
        text = (p4_run.ROOT / "scripts" / f"{f}.py").read_text()
        assert "import p4_run" not in text and "from p4_run" not in text, f


def t_locked_e1(design):
    want = json.loads(estimator_run.LOCK.read_text())["blind_e1"][design]
    N, L, name = design.split("_")
    plan = () if name == "direct" else tuple(name.split("o"))
    r = e1(plan, int(N[1:]), int(L[1:]), conditions(int(N[1:]), int(L[1:]), ("sparse7",)), LeafLib())
    close = lambda a, b: abs(a - b) <= 1e-9 * abs(b)
    assert all(close(r["area"][g], v) for g, v in want["area"].items()), (r["area"], want["area"])
    got = r["E"]["sparse7"]
    assert close(got["total"], want["E"]["total"]), (got["total"], want["E"]["total"])
    assert all(close(a, b) for g in ("mul", "add", "top") for a, b in zip(got[g], want["E"][g])), (got, want["E"])
    return f"{got['total']:.2f} pJ"


# ------------------------------------------------------------------ task 2

TRUE_K = np.array([8.0, 24.0, 13.0]) / 1e3  # pJ per toggle; not the locked constants


def population(seed, n=2000, noise=0.03):
    """Areas, toggles (design, condition, group) and energies of made-up structures: larger ones toggle more."""
    rng = np.random.default_rng(seed)
    area = rng.uniform(1e5, 4e5, n)
    size = area / 1e5 * rng.uniform(1.0, 2.0, n) ** 1.5 + 2e5 / area
    tog = size[:, None, None] * np.array([6e3, 4e3, 1e3]) * rng.uniform(0.7, 1.3, (n, 1, 3)) * rng.uniform(0.95, 1.05, (n, 6, 3))
    return area, tog, (tog @ TRUE_K) * (1 + noise * rng.standard_normal((n, 1)))


def true_front(area, E):
    return set(np.flatnonzero(np.min([slack(area, E[:, c]) for c in range(E.shape[1])], 0) <= 0).tolist())


def t_refine():
    sizes = []
    for seed in range(5):
        area, tog, E = population(seed)
        got, log = sr.refine(area, tog, lambda idx: {i: E[i] for i in idx}, seed)
        assert true_front(area, E) <= set(got), (seed, true_front(area, E) - set(got))
        assert all(np.array_equal(got[i], E[i]) for i in got) and log[-1]["measured"] == len(got) < 600
        assert log[-1]["score"] >= 3 and not any(r["changed"] for r in log[-3:])
        sizes.append(len(got))
    return f"measured {sizes} of 2000"


def t_refine_pays():
    """A front design whose prediction is 6 % too high (2 sigma) is still found."""
    area, tog, E = population(9)
    i = next(i for i in sorted(true_front(area, E), key=lambda i: -area[i]))
    tog[i] *= 1.06 * E[i].mean() / (tog[i] @ TRUE_K).mean()
    first = set(np.random.default_rng(9).choice(2000, 60, replace=False).tolist())
    assert i not in first
    got, _ = sr.refine(area, tog, lambda idx: {j: E[j] for j in idx}, 9)
    assert i in got


def t_refine_stops():
    area, tog, E = population(1, noise=0.0)
    got, log = sr.refine(area, tog, lambda idx: {i: E[i] for i in idx})
    assert all(np.isfinite(r["score"]) for r in log) and true_front(area, E) <= set(got) and len(got) < 400
    area, tog, E = population(2, n=50)
    got, log = sr.refine(area, tog, lambda idx: {i: E[i] for i in idx})
    assert len(got) == 50 and log == [{"measured": 50, "changed": True, "score": None}]


def t_refit_fallback():
    """A group that never toggles leaves nothing to fit: locked constants, scaled to the measured designs."""
    area, tog, E = population(3, n=300)
    tog[..., 2] = 0
    batch, score = sr.next_batch(area, tog, {i: E[i] for i in range(60)}, 40)
    assert len(batch) == 40 == len(set(batch)) and min(batch) >= 60 and np.isfinite(score)
    k = sr.fit(tog[:60, 0], E[:60, 0])
    lock = json.loads(estimator_run.LOCK.read_text())["const"]
    assert np.allclose(k / k[0], np.array([lock[g] for g in ("mul", "add", "reg")]) / lock["mul"])
    assert abs(np.mean(tog[:60, 0] @ k / E[:60, 0]) - 1) < 0.05


def t_search_resume():
    """A run that was killed continues to the result of an uninterrupted one, measuring nothing twice."""
    N, L = 2, 4  # 12 circuits; small rounds, so that several happen
    old, (sr.FIRST, sr.BATCH) = (sr.FIRST, sr.BATCH), (5, 3)
    plain = lambda pt: ([(p, r["area"], r["tog"]) for p, r in zip(pt["survey"].plans, pt["survey"].rows)], pt["log"],
                        {i: (r["area"], r["E"]) for i, r in pt["rows"].items()}, pt["direct"]["E"])
    try:
        with tempfile.TemporaryDirectory() as td:
            full = sr.search_point(N, L, Path(td) / "a", workers=2)
            lines = (Path(td) / "a" / "N2_L4.jsonl").read_text().splitlines(keepends=True)
            keys = [json.loads(q)["key"] for q in lines]
            assert len(set(keys)) == len(keys) and all(r["E"].keys() == set(SIX) for r in full["rows"].values())
            cut = next(i for i, k in enumerate(keys) if k.startswith("e1")) + 6  # inside the second round
            (Path(td) / "b").mkdir()
            (Path(td) / "b" / "N2_L4.jsonl").write_text("".join(lines[:cut]) + lines[cut][:50])
            again = sr.search_point(N, L, Path(td) / "b", workers=2)
            after = [json.loads(q)["key"] for q in (Path(td) / "b" / "N2_L4.jsonl").read_text().splitlines()
                     if q.endswith("}") and q.startswith('{"key"') and '"row"' in q]
    finally:
        sr.FIRST, sr.BATCH = old
    assert len(full["log"]) >= 3 and plain(again) == plain(full)
    assert sorted(after) == sorted(keys)


def t_refine_error():
    """An error while measuring stops the search instead of ending it early."""
    area, tog, E = population(4)
    calls = []

    def measure(idx):
        calls.append(len(idx))
        if len(calls) == 3:
            raise RuntimeError("worker died")
        return {i: E[i] for i in idx}
    with raises(AssertionError):  # `raises` itself reports a missing exception as RuntimeError
        try:
            sr.refine(area, tog, measure)
        except RuntimeError as e:
            raise AssertionError(str(e))
    assert calls == [60, 40, 40]


def t_loss():
    """Acceptance measure: energy paid for a missed front design, against the best measured one no larger."""
    area, E = np.array([1.0, 2.0, 3.0]), np.array([[10.0], [8.0], [7.0]])
    assert sr.loss(area, E, {0, 1, 2}) == (0, 0.0)
    missed, worst = sr.loss(area, E, {0, 2})
    assert missed == 1 and abs(worst - 0.25) < 1e-12
    assert sr.loss(area, E, {1, 2}) == (1, np.inf)  # nothing as small was measured


# ------------------------------------------------------------------ task 3

def t_verdict():
    assert [sr.verdict(r) for r in (0.96, 0.98, 1.0, 1.02, 1.04)] == ["saves", "tie", "tie", "tie", "costs more"]


def t_regret():
    assert np.allclose(sr.regret(np.array([[10.0, 10.0], [11.0, 5.0]]), 0), [0, 1.0])


def t_robust():
    e = lambda *v: {"E": {c: {"total": x} for c, x in zip(sr.SIX, v)}}
    s = {"designs": {"direct": e(100, 100, 100, 100, 100, 100), "P2": e(10, 10, 10, 20, 20, 10),  # best for sparse, 100 % extra when dense
                     "F2h": e(11, 11, 11, 10, 10, 10.5), "F2": e(9.9, 12, 12, 12, 12, 12)}}
    d, x = sr.robust(s)
    assert d == "F2h" and abs(x - (11 / 9.9 - 1)) < 1e-12


def t_short():
    assert sr.short(("F2h", "F2h", "F2h", "P3", "T2")) == "F2h³∘P3∘T2" and sr.short(()) == "direct"
    assert sr.short(("P2",) * 12) == "P2¹²" and sr.short("P2oP2oT4") == "P2²∘T4"


def t_unpruned():
    """Padded taps kept cost more area when N is not a multiple of L, nothing when it is."""
    leaves, plan = LeafLib(), ("P2", "P2", "P2")
    for N, L in ((6, 8), (8, 8)):
        kept = e1(plan, N, L, conditions(N, L), leaves)["area"]["total"]
        full = sr.unpruned(plan, N, L, leaves)
        assert full > 1.02 * kept if N == 6 else abs(full / kept - 1) < 1e-9, (N, full, kept)


def t_stale():
    """Share of (output phase, tap) pairs that see an old coefficient; only the real taps count."""
    from adaptive_model import classify, kernel
    from estimator import make_graph
    assert sr.stale((), 6, 8) == 0
    plan = ("F2", "F2", "F2")  # registers after the multipliers; P2 at one tap per lane has none
    b, _ = make_graph(plan, 8, 8, conditions(8, 8)[0].h)
    assert sr.stale(plan, 8, 8) == classify(kernel(b))["stale_frac"] > 0
    k = kernel(b)  # by hand for 6 of the 8 taps
    old = {(j, i) for a, (js, is_, ss, _) in k.terms.items() if a > 0 for j, i, s in zip(js, is_, ss) if s == i and i < 6}
    assert abs(sr.stale(plan, 6, 8) - len(old) / 48) < 1e-12


def fake_point(N, L, plans, area, scale, direct=(1000.0, 100.0), unsupported=0, index=None):
    """A search_point result with made-up numbers; scale: energy of each design, the same in every condition."""
    def row(a, e):
        return {"area": {"mul": .5 * a, "add": .4 * a, "pre": .1 * a, "post": .3 * a, "top": .1 * a, "total": a}, "sec": 2.0,
                "E": {c: {"mul": [.3 * e, .3 * e], "add": [.15 * e, .15 * e], "top": [.1 * e, 0.0], "total": e,
                          "split": {"pre": [.05 * e, .05 * e], "post": [.1 * e, .1 * e]}} for c in SIX}}
    sv = estimator_run.Survey(plans, [{"area": a, "sec": 1.0} for a in area], index or {p: i for i, p in enumerate(plans)},
                              unsupported)
    return {"N": N, "L": L, "survey": sv, "rows": {i: row(a, e) for i, (a, e) in enumerate(zip(area, scale))},
            "direct": row(*direct), "log": [{"measured": len(plans), "changed": True, "score": None}]}


def section(text, title):
    return next(s for s in text.split("\n## ") if s.startswith(title))


def t_report():
    P = estimator_run.enumerate_plans(8)
    many = [900.0 + i for i in range(12)], [80.0 + 0.05 * i for i in range(12)]
    pts = [fake_point(6, 8, P[:1], [1200.0], [130.0], unsupported=7),  # direct form is smaller and better
           fake_point(8, 8, P[:12], *many),
           fake_point(16, 8, P[:2], [700.0, 600.0], [98.0, 120.0])]
    js = {f"N{p['N']}_L{p['L']}": sr.summary(p) for p in pts}
    text = sr.report(js)
    assert text == sr.report(json.loads(json.dumps(js))) == sr.report(dict(reversed(js.items())))
    pick = section(text, "1.").splitlines()
    r1, r2, r3 = (next(q for q in pick if q.startswith(f"| ({n}, 8) |")) for n in (6, 8, 16))
    assert "direct" in r1 and "1.000" in r1 and "tie" in r1 and "1.300" in r1  # and how far the best fast one is behind
    assert f"| {sr.short(P[0])} | 0.900 | 0.800 | saves | 12 |" in r2  # 12 designs within 1 % of it
    assert f"| {sr.short(P[0])} | 0.700 | 0.980 | tie | 1 |" in r3 and "0.600" not in r3
    assert js["N16_L8"]["front"]["sparse7"] == ["o".join(P[1]), "o".join(P[0])]  # smallest first; direct is on neither end
    assert js["N6_L8"]["front"]["dense1"] == ["direct"]
    assert "| 7 |" in next(q for q in section(text, "5.").splitlines() if q.startswith("| (6, 8) |"))
    cost = next(q for q in section(text, "3.").splitlines() if q.startswith("| (8, 8) | sparse"))
    assert "60 → 48" in cost and "50 → 45" in cost  # percent of direct's total
    assert "(6, 8)" in section(text, "4.") and "(8, 8)" not in section(text, "4.")
    with raises(AssertionError):  # points from different model versions do not go into one report
        sr.report({k: {**v, "stamp": k} for k, v in js.items()})


def t_summary_real():
    """A real point: every circuit is listed once, under its first name, in every condition."""
    with tempfile.TemporaryDirectory() as td:
        pt = sr.search_point(2, 4, Path(td), workers=2)
    s = json.loads(json.dumps(sr.summary(pt)))
    names = {}
    for p, i in pt["survey"].index.items():
        names.setdefault(i, []).append("o".join(p))
    assert any(len(v) > 1 for v in names.values())  # the point has circuits with several names
    first = {min(v) for v in names.values()} | {"direct"}
    assert set(s["front"]) == set(SIX) and all(len(set(f)) == len(f) and set(f) <= first for f in s["front"].values())
    d = s["designs"]
    for c, f in s["front"].items():
        a, e = [d[n]["area"]["total"] for n in f], [d[n]["E"][c]["total"] for n in f]
        assert a == sorted(a) and e == sorted(e, reverse=True) and len(set(a)) == len(a)
        assert min(q["E"][c]["total"] for q in d.values()) == e[-1] and s["best"][c] == f[-1]
        assert s["best_fast"][c] != "direct"
    assert s["structures"] == len(estimator_run.enumerate_plans(4)) == len(pt["survey"].index) + s["unsupported"]
    assert s["evaluated"] == len(pt["rows"]) <= s["distinct"] == len(names)
    assert "(2, 4)" in sr.report({"N2_L4": s})


# ------------------------------------------------------------------ task 5

def t_coefs():
    """Coefficient inputs of another condition: recomputed from the taps, refused when they do not fit the port."""
    from emit_verilog import emit
    from estimator import _set_taps, make_graph
    a, d = conditions(6, 8)
    b, act = make_graph(("F2h", "F2h", "P2"), 6, 8, a.h)
    pad = lambda h: np.concatenate((h, np.zeros(2, np.int64)))
    _, meta = emit(b, act, pad(a.h), "dut", hier=True)
    assert p4_run.coefficients(b, meta["coefs"]) == [tuple(c) for c in meta["coefs"]]
    _set_taps(b, d.h)
    got = p4_run.coefficients(b, meta["coefs"])
    assert got != [tuple(c) for c in meta["coefs"]] and [v for *_, v in got] == [int(b.g.mul_row[n] @ pad(d.h)) for n, *_ in got]
    _set_taps(b, 4 * d.h)
    with raises(AssertionError):
        p4_run.coefficients(b, meta["coefs"])


def t_conds():
    """Several coefficient sets on one compiled netlist give what separate runs give (needs Docker and Verilator)."""
    out = {}
    for tag, extra in (("plain", []), ("conds", ["--conds", "sparse7,dense1,long"])):
        base = p4_run.WORK / "check" / f"conds-{tag}"
        shutil.rmtree(base, ignore_errors=True)
        r = subprocess.run([sys.executable, str(p4_run.ROOT / "scripts" / "p4_run.py"), "--points", "6x8", "--plans", "F2hoF2hoP2",
                            "--only", "F2h", "--work", f"check/conds-{tag}", *extra], capture_output=True, text=True)
        assert r.returncode == 0, r.stderr[-1500:]
        out[tag] = json.loads((base / "results.json").read_text())["N6_L8_F2hoF2hoP2"]
        assert len(list(base.rglob("verilate_gate.log"))) == 1 and not list(base.rglob("obj_*"))
    plain, c = out["plain"], out["conds"]["conds"]
    assert set(c) == {"sparse7", "dense1", "long"} and out["conds"]["area_um2"] == plain["area_um2"]
    for k in ("p_internal_W", "p_switching_W", "p_group_W", "activity_nets_checked"):
        assert c["sparse7"][k] == plain[k], (k, c["sparse7"][k], plain[k])
    est = e1(("F2h", "F2h", "P2"), 6, 8, conditions(6, 8, ("sparse7", "dense1", "long")), LeafLib())["E"]
    err = {n: est[n]["total"] / ((q["p_internal_W"] + q["p_switching_W"]) * 1e3) - 1 for n, q in c.items()}
    assert all(abs(v) < 0.05 for v in err.values()), err
    assert len({round(q["p_internal_W"], 9) for q in c.values()}) == 3  # the stimulus really changed
    return " ".join(f"{n} {v:+.2%}" for n, v in err.items())


def t_chosen():
    """What is verified: fixed designs at (24, 48), both ends of the (32, 64) front, one design at (48, 64)."""
    pt = lambda *f: {"front": {"sparse7": list(f)}}
    pts = {"N32_L64": pt("A", "B", "C"), "N48_L64": pt("D", "E", "P2oP2oP2oP2oT4")}
    fixed = [(24, 48, "direct"), (24, 48, "F2hoF2hoF2hoP3oT2")]
    assert sr.chosen(pts) == [*fixed, (32, 64, "A"), (32, 64, "C"), (48, 64, "D")]
    assert sr.chosen({**pts, "N48_L64": pt("D", "E")})[-1] == (48, 64, "E")  # least energy not verified before: that one
    assert sr.chosen({**pts, "N32_L64": pt("A")}) == [*fixed, (32, 64, "A"), (48, 64, "D")]


def t_judge():
    """Without a measured direct form a design is judged on energy and area only, and says so."""
    one = lambda a, e: {"area": {"total": a}, "E": {"total": e}}
    m = lambda a, e: {"area": a, "E": e}
    pred = {"N8_L8_direct": one(100, 100), "N8_L8_X": one(50, 60), "N8_L4_Y": one(50, 60)}
    e2 = {"N8_L8_direct": m(100, 101), "N8_L8_X": m(50, 61), "N8_L4_Y": m(50, 61)}
    q = {r["design"]: r for r in sr.judge(pred, e2, ["N8_L8_X", "N8_L4_Y"])}
    assert set(q) == {"N8_L8_X", "N8_L4_Y"} and all(r["pass"] for r in q.values())
    assert abs(q["N8_L8_X"]["ratio_e2"] - 61 / 101) < 1e-12 and q["N8_L4_Y"]["ratio_e1"] is q["N8_L4_Y"]["ratio_e2"] is None
    bad = lambda **k: [r["pass"] for r in sr.judge(pred, {**e2, **k}, ["N8_L8_X", "N8_L4_Y"])]
    assert bad(N8_L4_Y=m(50, 64)) == [True, False] and bad(N8_L8_X=m(50.1, 61)) == [False, True]
    assert bad(N8_L8_direct=m(100, 110)) == [False, True]  # the ratio is wrong by more than 0.03
    with raises(KeyError):
        sr.judge(pred, {"N8_L8_direct": m(100, 101)}, ["N8_L8_X"])
    rows = [{**r, "condition": "sparse7"} for r in q.values()]
    text = sr.verify_section(rows)
    assert "| (8, 8) | X | sparse | 60.0 | 61.0 | -1.6% | 0.600 | 0.604 |" in text and "| (8, 4) | Y | sparse | 60.0 | 61.0 | -1.6% | not measured | not measured |" in text
    assert "2 items: all pass" in text and "1 fail" in sr.verify_section([rows[0], {**rows[1], "pass": False}])


# ------------------------------------------------------------------ task 6

BOUNDS = {("F2h", "P2"): (9, 19, 19), ("P2", "P2"): (9, 20, 18), ("F2", "F2"): (9, 20, 18),  # multipliers, adders, bound
          ("F2h", "F2h", "P2"): (27, 71, 67), ("F2h", "P2", "P2"): (27, 71, 67), ("P2", "P2", "P2"): (27, 76, 64),
          ("F2h", "F2h", "F2h"): (27, 76, 64)}
SMALL = [p for n in (2, 3) for p in itertools.product(("F2", "P2", "F2h"), repeat=n)]


def t_rows():
    for row in (((0, 0, 1), (3, 1, -1)), ((1, 0, -1), (2, 0, 3), (0, 2, 1))):
        assert ads.decode(ads.encode(row, 4), 4) == row and ads.decode(-ads.encode(row, 4), 4) == tuple((i, d, -c) for i, d, c in row)
        v = ads.encode(row, 4)
        assert ads.normal(v << 32, 4) == ads.normal(-v, 4) == ads.normal(v, 4)


def t_bound():
    for plan, (m, a, low) in BOUNDS.items():
        b = ads.build(list(plan), 2 ** len(plan))
        assert (b.counts()["mul"], b.counts()["add"], sum(ads.bound(plan))) == (m, a, low), plan
    for plan in SMALL:
        b = ads.build(list(plan), 2 ** len(plan))
        pre = sum(b.g.op[n] == "add" and not b.g.post[n] for n in b.g.live(b.Y))
        assert ads.bound(plan)[0] <= pre and ads.bound(plan)[1] <= b.counts()["add"] - pre, plan


def t_cancel():
    """a+b, a+b+c, a+b+c+d, b+c+d: four additions, because the last is the third minus a."""
    row = lambda q: ads.encode(tuple(("abcd".index(c), 0, 1) for c in q), 4)
    T = {row(q) for q in ("ab", "abc", "abcd", "bcd")}
    assert ads.prove(T, 4, 0, 10) == [] and len(ads.additions(T, [], 4)) == 4
    T = {row("ab"), row("bcd")}  # b+c+d needs a helper
    assert ads.prove(T, 4, 0, 10) is None and len(ads.prove(T, 4, 1, 10)) == 1 == len(ads.search(T, 4, 0.5, 0, 9))
    late = ads.encode(((0, 1, 1), (1, 1, 1), (2, 0, 1)), 4)  # (a+b) one block later, plus c
    assert ads.prove({row("ab"), late}, 4, 0, 10) == []


def t_exact():
    """The exhaustive search agrees with trying every ordered pair of helpers without any pruning."""
    pre, post = ads.bilinear(("P2", "P2"))
    T = ads.wanted(pre, 4)
    have, todo = ads._start(T, 4)
    assert todo and ads.prove(T, 4, 0, 10) is None

    def brute(have, todo, k):
        for h in ads._sums(have, 4):
            a, b = set(have), set(todo)
            ads._join(h, a, b, 4)
            if not b or (k > 1 and brute(a, b, k - 1)):
                return True
        return False
    one = ads.prove(T, 4, 1, 60)
    assert (one is not None) == brute(have, todo, 1)
    if one is None:
        assert (ads.prove(T, 4, 2, 60) is not None) == brute(have, todo, 2)
    else:
        assert len(ads.additions(T, one, 4)) == len(T) + 1
    parts = [ads.prove(T, 4, 2, 60, (i, 3)) for i in range(3)]
    assert any(p is not None for p in parts) == (ads.prove(T, 4, 2, 60) is not None)


def t_rebuild(*plan):
    """The structure's own additions, taken apart and put back: same function, adders and critical path."""
    L, h = 2 ** len(plan), np.random.default_rng(1).integers(-256, 256, 2 ** len(plan))
    old = ads.build(list(plan), L, h=h)
    new = ads.rebuild(plan, *ads.steps_of(old), h)
    assert ads.convolves(new, h) and not ads.convolves(new, h + 1)
    a, b = old.counts(), new.counts()
    assert b["mul"] == a["mul"] and b["add"] <= a["add"] and b["crit"] <= a["crit"] and b["reg"] <= a["reg"] and not b["neg"], (a, b)
    assert plan not in BOUNDS or b["add"] == a["add"]
    return f"{b['add']} adders, {b['reg']} registers, path {b['crit']} (was {a['add']}, {a['reg']}, {a['crit']})"


def t_rebuild_helpers():
    """Additions found by the search give a working filter with the promised number of adders."""
    for plan in (("P2", "P2"), ("F2", "F2")):
        steps, extra = [], 0
        for rows in ads.bilinear(plan):
            T = ads.wanted(rows, 4)
            k = next(k for k in range(4) if ads.prove(T, 4, k, 60) is not None)
            steps.append(ads.additions(T, ads.prove(T, 4, k, 60), 4))
            extra += k
        b = ads.rebuild(plan, *steps, np.array([3, -5, 7, 11]))
        assert ads.convolves(b, np.array([3, -5, 7, 11]))
        assert b.counts()["add"] == sum(ads.bound(plan)) + extra, (b.counts(), ads.bound(plan), extra)


def t_adder_verdict():
    """A circuit counts as better only when all four conditions fixed in advance hold."""
    ok = {"add": 70, "reg": 8, "mul": 27, "crit": (1, 6)}
    assert ads.better(8, ok) and ads.better(4, {"add": 18, "reg": 3, "mul": 9, "crit": (1, 4)})
    for worse in ({"add": 71}, {"reg": 9}, {"crit": (1, 7)}, {"mul": 28}):
        assert not ads.better(8, {**ok, **worse}), worse
    assert not ads.better(4, {"add": 19, "reg": 2, "mul": 9, "crit": (1, 4)})


def t_adder_run():
    """L = 4 is settled completely: the run is resumable, and its report states the proven minimum."""
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / "r.json"
        ads.run_all(f, sizes=(2,), seconds=60, workers=2, greedy=1.0, seeds=1)
        res = json.loads(f.read_text())
        stamp = f.stat().st_mtime_ns
        ads.run_all(f, sizes=(2,), seconds=60, workers=2, greedy=1.0, seeds=1)
        assert f.stat().st_mtime_ns == stamp and res
    r = ads.outcome(("P2", "P2"), res)
    assert (r["bound"], r["low"], r["add"]) == (18, 20, 20) and not r["better"]
    r = ads.outcome(("F2h", "P2"), res)
    assert (r["bound"], r["low"], r["add"], r["reg"]) == (19, 19, 19, 3)
    text = ads.report(res, sizes=(2,))
    assert "| P2² | 9 | 18 | 20 | 20 |" in text and "no circuit with fewer adders was found" in text, text


def t_adder_causal():
    """Of several equally short addition lists, one that needs a signal before it arrives must not hide a working one."""
    plan, L = ("F2", "P2", "P2"), 8
    late = [72056498821267455, 1224960479961546735, 1224979098644770560, 72057594037927680]
    works = [268431360, 16776960, 72057594037927680, 1152921504606842880]
    name = ads._name(ads.wanted(ads.bilinear(plan)[0], L), L)
    row = lambda *lists: {f"{name}|greedy|{i}": {"helpers": h, "sec": 0} for i, h in enumerate(lists)}
    for lists in ((late, works), (works, late)):
        r = ads.outcome(plan, row(*lists))
        assert (r["add"], r["late"]) == (71, None), r
    r = ads.outcome(plan, row(late))
    assert (r["add"], r["late"], r["better"]) == (76, 71, False), r


# ------------------------------------------------------------------ driver

CHECKS = [(t_split, t) for t in TINY] + [(t_split_sides, ()), (t_six, ()), (t_model_files, ())] + [
    (f, ()) for f in (t_refine, t_refine_pays, t_refine_stops, t_refit_fallback, t_refine_error, t_search_resume, t_loss,
                          t_verdict, t_regret, t_robust, t_short, t_unpruned, t_stale, t_report, t_summary_real,
                          t_coefs, t_chosen, t_judge, t_rows, t_bound, t_cancel, t_exact, t_rebuild_helpers, t_adder_verdict, t_adder_causal, t_adder_run)] + [(t_rebuild, p) for p in SMALL]
REGRESS = [(t_locked_e1, (d,)) for d in json.loads(estimator_run.LOCK.read_text())["blind_e1"]] + [(t_conds, ())]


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
    name = lambda j: " ".join([j[0].__name__[2:], *(str(x) if not isinstance(x, tuple) else "o".join(map(str, x)) or "direct"
                                                    for x in j[1])])
    jobs = [j for j in CHECKS + (REGRESS if a.regress else []) if a.only in name(j)]
    fails = 0
    with ProcessPoolExecutor(4) as ex:
        for j, (r, err) in zip(jobs, ex.map(call, jobs)):
            fails += err is not None
            print("FAIL" if err else "ok  ", name(j), "" if r is None else r, flush=True)
            if err:
                print(err)
    print(f"RESULT: {'PASS' if jobs and not fails else 'FAIL'} ({len(jobs) - fails} ok, {fails} failed)")
    return 0 if jobs and not fails else 1


if __name__ == "__main__":
    sys.exit(main())
