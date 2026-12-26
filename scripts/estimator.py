#!/usr/bin/env python3
"""Layered energy and area estimator for the filter datapath (docs/method.md).

E1 (e1): a design is composed from synthesized leaf modules (leaf_lib).  The integer model gives every
operand bit in every block; each leaf's nets are then evaluated for all its instances and coefficient
sets at once: toggles, load, slew, and liberty energy.  Nothing is fitted.  It equals the netlist
evaluator (netlist_eval), which check_estimator.py verifies.

E0 (e0): the same exact area, but energy is only three toggle counts of the P3 integer model times three
fitted constants (fit_constants).  It ranks fast structures against each other so that few need E1; it is
biased against direct form and never decides whether a structure beats it.

Dynamic energy = internal + switching, pJ per block, blocks WARM..NB-1.  Zero delay (no glitches), no wire
capacitance, no buffers on high-fanout nets, no leakage."""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from cost_model import build_direct, circuit_energy, make_data
from envelope import BH, node_widths
from ffa_model import Built, build
from flow_const import NB, WARM
from leaf_lib import LeafKey, LeafLib
from liberty import _axis, load_lib
from netlist_eval import VDD, clock_energy, compile_fn

LONG_CH = np.array([.04, -.1, .25, 1., .62, .45, .33, .25, .19, .15, .12, .09, .07, .05])  # synthetic
GROUPS = ("mul", "add", "top")
SIX = ("sparse7", "sparse11", "sparse12", "dense1", "dense2", "long")  # every coefficient condition of the search
DFF = "DFF_X1"


class UnsupportedStructure(Exception):
    """The structure needs hardware that has no leaf module."""


# ------------------------------------------------------------------ inputs

@dataclass(frozen=True)
class Cond:
    name: str
    xq: np.ndarray
    h: np.ndarray


@lru_cache(maxsize=None)
def _data(N: int, L: int, seed: int, long: bool = False):
    xq, _, h, *_ = make_data(N, L, seed, LONG_CH) if long else make_data(N, L, seed)
    return xq, h


def conditions(N: int, L: int, names=("sparse7", "dense1")) -> list[Cond]:
    out = []
    for name in names:
        if name == "long":
            out.append(Cond(name, *_data(N, L, 7, True)))
        elif name.startswith("sparse"):
            out.append(Cond(name, *_data(N, L, int(name[6:]))))
        else:  # dense<k>: every tap active, uniform; not an equaliser
            h = np.random.default_rng(int(name.removeprefix("dense"))).integers(-(1 << (BH - 1)), 1 << (BH - 1), N)
            out.append(Cond(name, _data(N, L, 7)[0], h))
    return out


def make_graph(plan: tuple[str, ...], N: int, L: int, h: np.ndarray) -> tuple[Built, np.ndarray]:
    """Graph and active-tap mask; () = direct form, other plans are padded to a multiple of L."""
    if not plan:
        return build_direct(h, L), np.ones(N, bool)
    n = -(-N // L) * L
    b = build(list(plan), n, h=np.concatenate((h, np.zeros(n - N, np.int64))))
    assert b.L == L, (plan, L)
    return b, np.arange(n) < N


# ------------------------------------------------------------------ structure -> leaves

@dataclass
class Layout:
    width: dict[int, int]
    root: dict[int, int]  # node -> node that drives its wire (an adder with a zero operand is a wire)
    regs: list[int]
    leaves: dict[tuple[int, LeafKey], list[tuple[int, int, int]]]  # (level, leaf) -> (node, a, c or -1)

    def count(self) -> Counter:
        out = Counter()
        for (_, k), inst in self.leaves.items():
            out[k] += len(inst)
        return out


def layout(b: Built, act: np.ndarray) -> Layout:
    g = b.g
    zero, live, width, mulw = node_widths(b, act)
    root, level, regs, leaves = {}, {}, [], defaultdict(list)
    for n, o in enumerate(g.op):  # arguments always precede their node
        if not live[n]:
            continue
        root[n], arg = n, g.args[n]
        if o == "in":
            level[n] = 0
        elif o == "reg":
            assert width[n] == width[arg[0]]
            level[n] = 0
            regs.append(n)
        elif o == "mul":
            a, (wx, wh, _) = root[arg[0]], mulw[n]
            assert wx == width[a]
            level[n] = level[a] + 1
            leaves[level[n], ("mul", wx, wh, width[n], 1)].append((n, a, -1))
        elif o == "add" and (zero[arg[0]] or zero[arg[1]]):
            if zero[arg[0]] and g.sign[n] < 0:
                raise UnsupportedStructure(f"node {n} is 0 - x")
            root[n] = root[arg[1] if zero[arg[0]] else arg[0]]
            assert width[n] == width[root[n]]
        elif o == "add":
            a, c = root[arg[0]], root[arg[1]]
            level[n] = max(level[a], level[c]) + 1
            leaves[level[n], ("add", width[a], width[c], width[n], g.sign[n])].append((n, a, c))
        else:
            raise UnsupportedStructure(f"node {n} is a {o}")
    return Layout(width, root, regs, dict(leaves))


def leaf_keys(b: Built, act: np.ndarray) -> Counter:
    return layout(b, act).count()


def _area(lay: Layout, leaves: LeafLib) -> dict[str, float]:
    out = {"mul": 0.0, "add": 0.0, "top": sum(lay.width[n] for n in lay.regs) * leaves.lib[DFF].area}
    for k, n in lay.count().items():
        out[k[0]] += n * leaves[k].area
    return {**out, "total": sum(out.values())}


def area(b: Built, act: np.ndarray, leaves: LeafLib) -> dict[str, float]:
    """Cell area in um^2, equal to synthesizing the whole design."""
    lay = layout(b, act)
    leaves.ensure(lay.count())
    return _area(lay, leaves)


# ------------------------------------------------------------------ bits: 64 blocks per word, bit k = block k

WORDS = -(-NB // 64)


def _pack(bits: np.ndarray) -> np.ndarray:
    """(..., NB) of 0/1 -> (..., WORDS) uint64."""
    pad = [(0, 0)] * (bits.ndim - 1) + [(0, WORDS * 64 - NB)]
    return np.packbits(np.pad(bits.astype(np.uint8), pad), axis=-1, bitorder="little").view(np.uint64)


ALL = _pack(np.ones(NB))
WINDOW = _pack(np.arange(NB) >= WARM)


def _toggles(x: np.ndarray) -> np.ndarray:
    """Transitions into blocks WARM..NB-1."""
    prev = x << np.uint64(1)
    prev[..., 1:] |= x[..., :-1] >> np.uint64(63)
    return np.bitwise_count((x ^ prev) & WINDOW).sum(-1, dtype=np.int64)


def _set_taps(b: Built, h: np.ndarray) -> None:
    hz = np.concatenate((h, np.zeros(b.N - len(h), np.int64)))
    for n, row in b.g.mul_row.items():
        b.g.coef[n] = float(row @ hz)


def _is_convolution(y: np.ndarray, cond: Cond) -> bool:
    return np.array_equal(y, np.convolve(cond.xq[: len(y)], cond.h)[: len(y)])


def _simulate(b: Built, lay: Layout, cond: Cond):
    """Bits of every driven node and of every coefficient in the integer model; checks the output
    against the integer convolution and every value against its width."""
    g, L = b.g, b.L
    _set_taps(b, cond.h)
    val = g.simulate([cond.xq[j::L][:NB].astype(float) for j in range(L)])
    if not _is_convolution(np.stack([val[n] for n in b.Y], 1).ravel(), cond):
        raise AssertionError(f"{cond.name}: output != integer convolution")
    bits = {}
    for n, w in lay.width.items():
        if lay.root[n] == n:
            v = np.rint(val[n]).astype(np.int64)
            assert -(1 << (w - 1)) <= v.min() and v.max() < (1 << (w - 1)), (cond.name, n, "width overflow")
            bits[n] = _pack((v >> np.arange(w)[:, None]) & 1)
    coef = {}
    for (_, k), inst in lay.leaves.items():
        for n, *_ in inst if k[0] == "mul" else ():
            v, w = int(g.coef[n]), k[2]
            assert -(1 << (w - 1)) <= v < (1 << (w - 1)), (cond.name, n, "coefficient overflow")
            coef[n] = np.where((v >> np.arange(w)[:, None]) & 1, ALL, np.uint64(0))
    return bits, coef


# ------------------------------------------------------------------ cells

@lru_cache(maxsize=None)
def _driver(cell: str, out: str):
    """Tables of one output pin, stacked so one interpolation serves them all.  Per related pin:
    (pin, [rise arcs, fall arcs, summed power groups] as rows, number of rise arcs, number of power groups).
    Interpolation is linear in the table values, so groups can be summed beforehand."""
    c = load_lib()[cell]
    axes = {t[:2] for _, _, t in c.slew[out]} | {t[:2] for _, ts in c.power[out] for t in ts}
    assert len(axes) == 1, (cell, out, "tables with different axes")
    i1, i2 = map(np.array, axes.pop())
    pins = []
    for rp in dict.fromkeys([a[0] for a in c.slew[out]] + [p for p, ts in c.power[out] if ts]):
        rise = [t[2] for p, e, t in c.slew[out] if p == rp and e == "rise"]
        fall = [t[2] for p, e, t in c.slew[out] if p == rp and e == "fall"]
        power = [np.mean([t[2] for t in ts], 0) for p, ts in c.power[out] if p == rp and ts]
        assert rise and fall and power, (cell, out, rp)
        pins.append((rp, np.array(rise + fall + [np.sum(power, 0)]), len(rise), len(power)))
    return i1, i2, pins


@lru_cache(maxsize=None)
def _function(cell: str, out: str):
    c = load_lib()[cell]
    return compile_fn(c.fn[out], list(c.cap))


def _drive(cell: str, out: str, slew_in: dict, load: np.ndarray):
    """(output slew, [(related pin, summed group energy, groups)]) for arrays of input slews and loads."""
    i1, i2, pins = _driver(cell, out)
    j, g = _axis(i2, load)
    rise = fall = 0.0
    energy = []
    for rp, tab, nr, npow in pins:
        i, f = _axis(i1, slew_in[rp])
        k = i * len(i2) + j
        v = ((tab[:, k] * (1 - f) + tab[:, k + len(i2)] * f) * (1 - g)
             + (tab[:, k + 1] * (1 - f) + tab[:, k + 1 + len(i2)] * f) * g)
        rise, fall = np.maximum(rise, v[:nr].max(0)), np.maximum(fall, v[nr:-1].max(0))
        energy.append((rp, v[-1], npow))
    return (rise + fall) / 2, energy


# ------------------------------------------------------------------ E1

def e1(plan: tuple[str, ...], N: int, L: int, conds: list[Cond], leaves: LeafLib) -> dict:
    """{"area": {mul, add, top, total, pre, post}, "E": {condition: {group: [internal, switching],
    "split": {pre, post: [internal, switching]}, "total": pJ/block}}}.  pre: adders that feed a multiplier;
    post: adders downstream of one; add = pre + post."""
    b, act = make_graph(plan, N, L, conds[0].h)
    lay = layout(b, act)
    leaves.ensure(lay.count())
    lib, nc = leaves.lib, len(conds)
    sims = [_simulate(b, lay, c) for c in conds]
    acc = {g: np.zeros((nc, 2)) for g in (*GROUPS, "pre", "post")}  # fJ over the window
    um2 = {**_area(lay, leaves), "pre": 0.0, "post": 0.0}

    load = {n: np.zeros(w) for n, w in lay.width.items() if lay.root[n] == n}
    for n in lay.regs:
        load[lay.root[b.g.args[n][0]]] += lib[DFF].cap["D"]
    for (_, k), inst in lay.leaves.items():
        la, lc = ([leaves[k].load.get(q, 0.0) for q in port] for port in (leaves[k].a, leaves[k].c))
        for _, a, c in inst:
            load[a] += la
            if c >= 0:
                load[c] += lc

    slew = {n: np.zeros(lay.width[n]) for n, o in enumerate(b.g.op) if o == "in" and n in load}  # ideal inputs
    if lay.regs:
        cut = np.cumsum([lay.width[n] for n in lay.regs])[:-1]
        ld = np.concatenate([load[n] for n in lay.regs])
        s, [(rp, e, ngroup)] = _drive(DFF, "Q", {"CK": np.zeros_like(ld)}, ld)
        assert rp == "CK"
        slew.update(zip(lay.regs, np.split(s, cut)))
        for q, (bits, _) in enumerate(sims):
            t = np.concatenate([_toggles(bits[n]) for n in lay.regs])
            acc["top"][q] += (e / ngroup @ t + 2 * (NB - WARM) * clock_energy(lib[DFF]) * ld.size,
                              0.5 * VDD ** 2 * (ld @ t))

    for (_, k), inst in sorted(lay.leaves.items()):  # level by level: a leaf needs its drivers' slews
        fj = _leaf_energy(k, inst, leaves[k], sims, load, slew)
        acc[k[0]] += fj.sum(1)
        if k[0] == "add":
            after = np.array([b.g.post[n] for n, *_ in inst])
            for side, sel in (("pre", ~after), ("post", after)):
                acc[side] += fj[:, sel].sum(1)
                um2[side] += int(sel.sum()) * leaves[k].area

    E = {}
    pj = lambda g, q: (acc[g][q] / (NB - WARM) / 1e3).tolist()
    for q, c in enumerate(conds):
        E[c.name] = {g: pj(g, q) for g in GROUPS}
        E[c.name]["total"] = sum(map(sum, E[c.name].values()))
        E[c.name]["split"] = {side: pj(side, q) for side in ("pre", "post")}
    return {"area": um2, "E": E}


def _leaf_energy(key, inst, leaf, sims, load, slew) -> np.ndarray:
    """Energy (condition, instance, [internal, switching]) of all instances of one leaf; sets their output slews."""
    lib, nc, ni = load_lib(), len(sims), len(inst)
    nodes, a_, c_ = zip(*inst)
    A = np.stack([[bits[a] for a in a_] for bits, _ in sims])  # condition, instance, bit, word
    C = np.stack([[bits[c] if c >= 0 else coef[n] for n, _, c in inst] for bits, coef in sims])
    x = {q: A[:, :, i] for i, q in enumerate(leaf.a)} | {q: C[:, :, i] for i, q in enumerate(leaf.c)}
    s = {q: np.array([slew[a][i] for a in a_]) for i, q in enumerate(leaf.a)}
    s |= {q: np.array([slew[c][i] if c >= 0 else 0.0 for c in c_]) for i, q in enumerate(leaf.c)}
    t = {q: _toggles(v) for q, v in x.items()}
    out = np.zeros((nc, ni, 2))
    outside = {}
    for i, q in enumerate(leaf.y):
        outside[q] = outside.get(q, 0.0) + np.array([load[n][i] for n in nodes])
    for cell, pins in leaf.cells:
        for o in lib[cell].fn:
            net = pins.get(o)
            if not net:
                continue
            v = _function(cell, o)(*[x[pins[p]] for p in lib[cell].cap])
            x[net] = v & ALL if lib[cell].cap else np.broadcast_to(ALL if v else 0 * ALL, (nc, ni, WORDS))
            t[net] = _toggles(x[net])
            ld = np.broadcast_to(leaf.load.get(net, 0.0) + outside.get(net, 0.0), ni)
            if not lib[cell].cap:  # tie cell: never switches
                s[net] = np.zeros(ni)
                continue
            s[net], energy = _drive(cell, o, {p: s[pins[p]] for p in lib[cell].cap}, ld)
            num = sum(e * t[pins[p]] for p, e, _ in energy)
            den = sum(n * t[pins[p]] for p, _, n in energy)
            out[..., 0] += num / np.maximum(den, 1) * t[net]
            out[..., 1] += 0.5 * VDD ** 2 * ld * t[net]
    want = np.stack([[bits[n] for n in nodes] for bits, _ in sims])
    for i, q in enumerate(leaf.y):
        if not np.array_equal(x[q], want[:, :, i]):
            raise AssertionError(f"leaf {key}: bit {i} differs from the integer model")
    for r, n in enumerate(nodes):
        slew[n] = np.array([s[q][r] for q in leaf.y])
    return out


# ------------------------------------------------------------------ E0 and screening

TOGGLE_GROUP = {"mul": "mul", "add": "add", "top": "reg"}  # E1 energy group -> toggle class of the P3 model


def e0(plan: tuple[str, ...], N: int, L: int, conds: list[Cond], leaves: LeafLib) -> dict:
    """{"area": um^2, "tog": {condition: {mul, add, reg}}}, toggle-equivalents per block."""
    b, act = make_graph(plan, N, L, conds[0].h)
    tog = {}
    for c in conds:
        _set_taps(b, c.h)
        y, tog[c.name], _, _, fit = circuit_energy(b, act, c.xq)
        if not fit or not _is_convolution(y, c):
            raise AssertionError(f"{plan} {c.name}: width overflow or output != integer convolution")
    return {"area": area(b, act, leaves)["total"], "tog": tog}


def fit_constants(pairs: list[tuple[dict, dict]]) -> dict[str, float]:
    """fJ per toggle-equivalent: geometric mean of E1 group energy over E0 toggles, all conditions.
    pairs: (e0 row, e1 row) of the same fast structures; leave direct form out."""
    logs = defaultdict(list)
    for a, b in pairs:
        for c, tog in a["tog"].items():
            for g, q in TOGGLE_GROUP.items():
                logs[q].append(np.log(sum(b["E"][c][g]) * 1e3 / tog[q]))
    return {q: float(np.exp(np.mean(v))) for q, v in logs.items()}


def e0_energy(row: dict, const: dict[str, float]) -> dict[str, float]:
    return {c: sum(const[q] * t for q, t in tog.items()) / 1e3 for c, tog in row["tog"].items()}


def margin(points: list[list[tuple[dict, dict]]], const: dict[str, float]) -> float:
    """How far E0 can misorder two fast structures: max(E1/E0) / min(E1/E0) - 1 within one calibration
    point and condition, the worst over all of them."""
    worst = 0.0
    for pairs in points:
        for c in pairs[0][0]["tog"]:
            r = [b["E"][c]["total"] / e0_energy(a, const)[c] for a, b in pairs]
            worst = max(worst, max(r) / min(r) - 1)
    return worst


def slack(area_: np.ndarray, energy: np.ndarray) -> np.ndarray:
    """Energy above the best design that is no larger: E_i / min(E_j : A_j <= A_i) - 1; 0 on the front."""
    order = np.argsort(area_)
    best = np.minimum.accumulate(energy[order])
    last = np.searchsorted(area_[order], area_ * (1 + 1e-9), side="right") - 1  # equal areas: both count
    return energy / best[last] - 1


def select(area_: np.ndarray, energies: dict[str, np.ndarray], m: float, limit: int = 300) -> tuple[list[int], int]:
    """Designs within the margin m of the front under any condition (the closest `limit` of them), and how
    many the limit cut off."""
    s = np.min([slack(area_, e) for e in energies.values()], 0)
    keep = np.flatnonzero((s < m) | (s <= 0))
    kept = keep[np.argsort(s[keep], kind="stable")][:limit]
    return sorted(kept.tolist()), len(keep) - len(kept)
