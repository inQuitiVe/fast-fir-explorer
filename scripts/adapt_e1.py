#!/usr/bin/env python3
"""Area and energy of an adaptive circuit from synthesized leaf modules (docs/method.md).

The estimator's method (E1) with two differences: coefficients are driven nets that switch, and registers may sit
in a loop, so the values of every node come from adapt_circuit.simulate.  Nothing is fitted.  Energy is dynamic
(internal + switching), zero-delay, without wire capacitance, buffers on high-fanout nets or leakage."""
from __future__ import annotations

import hashlib
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple

import numpy as np

import leaf_lib
from adapt_circuit import ITEMS, Circuit, adaptive, gradient_width, max_depth, shared_tree, simulate
from adapt_model import Diverged, Setting, fixed_mse, guard, max_stable, pick_step, run, signal
from adaptive_model import mul_ages
from envelope import BH, clog2, node_widths
from estimator import DFF, _drive, _leaf_energy, _pack, _toggles, make_graph
from estimator_run import model_stamp
from flow_const import NB, ROOT, WARM
from leaf_lib import LeafKey, LeafLib, module_name
from netlist_eval import VDD, clock_energy

BLOCKS = NB - WARM
_plain_text = leaf_lib.leaf_text


def leaf_text(key: LeafKey) -> str:
    kind, wa, wc, wy, sign = key
    if kind in ("add", "mul"):
        return _plain_text(key)
    head = (f"module {module_name(key)} (input wire signed [{wa - 1}:0] a, input wire signed [{wc - 1}:0] c,\n"
            f"  output wire signed [{wy - 1}:0] y);\n")
    if kind == "and":
        body = f"  assign y = a & {{{wa}{{c}}}};\n"
    elif kind == "signs":
        ones = " + ".join(f"{{{wy - 1}'b0, ~(a[{i}] ^ c[{i}])}}" for i in range(wa))
        body = f"  wire [{wy - 1}:0] n = {ones};\n  assign y = n - {wy}'d{wa // 2};\n"
    else:
        shift = int(kind.removeprefix("shift"))
        body = (f"  wire signed [{wy + shift - 1}:0] t = a {'+' if sign > 0 else '-'} c;\n"
                f"  assign y = t[{wy + shift - 1}:{shift}];\n")
    return head + body + "endmodule\n"


class UpdateLeaves(LeafLib):
    """Leaf library that also knows the update path's modules; its own cache file."""

    def __init__(self, path: Path = ROOT / "build" / "estimator" / "leaves_update.json"):
        super().__init__(path)
        text = "".join(map(leaf_text, (("signs", 4, 4, 3, 1), ("and", 4, 1, 4, 1), ("shift5", 9, 8, 6, 1),
                                       ("shift5", 9, 8, 6, -1))))
        self.stamp = hashlib.sha256((self.stamp + text).encode()).hexdigest()
        self._read()

    def ensure(self, keys) -> None:
        leaf_lib.leaf_text = leaf_text  # the synthesis run takes its Verilog from there
        try:
            super().ensure(keys)
        finally:
            leaf_lib.leaf_text = _plain_text


def leaf_key(c: Circuit, n: int) -> LeafKey | None:
    """None for inputs, registers and views."""
    o, a = c.op[n], c.args[n]
    if o in ("in", "reg", "view"):
        return None
    kind = f"shift{a[3]}" if o == "shift_add" else o
    return kind, c.w[a[0]], c.w[a[1]], c.w[n], a[2] if o in ("add", "shift_add") else 1


def area(c: Circuit, leaves: LeafLib) -> dict[str, float]:
    """um^2 per cost item."""
    keys = [leaf_key(c, n) for n in range(len(c.op))]
    leaves.ensure({k for k in keys if k})
    out = dict.fromkeys(ITEMS, 0.0)
    for k, o, w, item in zip(keys, c.op, c.w, c.items):
        out[item] += leaves[k].area if k else w * leaves.lib[DFF].area if o == "reg" else 0.0
    return out


class _Nets:
    """Array over all driven bits, read and written by node; a view reads the bits it names."""

    def __init__(self, index: list[np.ndarray], total: int):
        self.index, self.v = index, np.zeros(total)

    def __getitem__(self, n):
        return self.v[self.index[n]]

    def __setitem__(self, n, value):
        self.v[self.index[n]] = value


def energy(c: Circuit, values: list[np.ndarray], leaves: LeafLib) -> dict[str, list[float]]:
    """pJ/block per cost item: [internal, switching]."""
    return by_item(c, node_energy(c, values, leaves))


def by_item(c: Circuit, each: np.ndarray) -> dict[str, list[float]]:
    items = np.array(c.items)
    return {item: each[items == item].sum(0).tolist() for item in ITEMS}


def node_energy(c: Circuit, values: list[np.ndarray], leaves: LeafLib) -> np.ndarray:
    """(node, 2): pJ/block, internal and switching.  Checks every leaf output against `values`."""
    keys = [leaf_key(c, n) for n in range(len(c.op))]
    leaves.ensure({k for k in keys if k})
    order, lib = c.order(), leaves.lib
    index, total = [None] * len(c.op), 0
    for n in order:
        if c.op[n] == "view":
            index[n] = np.array([index[r][i] for r, i in c.args[n]])
        else:
            index[n] = np.arange(total, total + c.w[n])
            total += c.w[n]
    load, slew = _Nets(index, total), _Nets(index, total)
    bits = {n: _pack(c.bits(values, n)) for n in order}

    level, inst, regs = [0] * len(c.op), defaultdict(list), [n for n in order if c.op[n] == "reg"]
    for n in order:
        if c.op[n] not in ("in", "reg"):
            level[n] = max(level[r] for r in c.reads(n))
        if keys[n]:
            a, b = c.args[n][:2]
            level[n] += 1
            inst[level[n], keys[n]].append((n, a, b))
            for node, port in ((a, leaves[keys[n]].a), (b, leaves[keys[n]].c)):
                np.add.at(load.v, index[node], [leaves[keys[n]].load.get(q, 0.0) for q in port])
    for n in regs:
        np.add.at(load.v, index[c.args[n][0]], lib[DFF].cap["D"])

    out = np.zeros((len(c.op), 2))  # fJ over the window
    if regs:
        q = np.concatenate([index[n] for n in regs])
        ld = load.v[q]
        slew.v[q], [(pin, internal, groups)] = _drive(DFF, "Q", {"CK": np.zeros_like(ld)}, ld)
        assert pin == "CK"
        t = np.concatenate([_toggles(bits[n]) for n in regs])
        each = np.stack([internal / groups * t + 2 * BLOCKS * clock_energy(lib[DFF]), 0.5 * VDD ** 2 * ld * t], 1)
        for n, part in zip(regs, np.split(each, np.cumsum([c.w[n] for n in regs])[:-1])):
            out[n] = part.sum(0)
    for (_, k), group in sorted(inst.items()):  # level by level: a leaf needs its drivers' slews
        fj = _leaf_energy(k, group, leaves[k], [(bits, {})], load, slew)[0]
        out[[n for n, *_ in group]] = fj
    return out / BLOCKS / 1e3


def maintenance_b(plan: tuple[str, ...], N: int, L: int, s: Setting, leaves: LeafLib) -> dict[str, float]:
    """The alternative that is not built: one accumulator per distinct combined coefficient, which adds the same
    combination of the N tap increments.  Area, and the clock energy of its registers (a lower bound of its
    energy), to compare with items store + tree."""
    b, act = make_graph(plan, N, L, np.ones(N, np.int64))
    *_, mulw = node_widths(b, act)
    rows = {tuple(int(v) for v in b.g.mul_row[m][:N]) for m in mulw}
    inc = clog2(s.P) + 1 if s.alg == "ss" else gradient_width(s.P) + s.step + 8
    acc = BH + guard(s)
    wide = lambda base, r: base + clog2(sum(map(abs, r)))
    keys = [("add", wide(acc, r), wide(inc, r), wide(acc, r), 1) for r in rows]
    keys += [("add", wide(inc, a), wide(inc, d), wide(inc, r), sign) for r, a, d, sign in shared_tree(rows)]
    leaves.ensure(set(keys))
    bits = sum(wide(acc, r) for r in rows)
    return {"area": sum(leaves[k].area for k in keys) + bits * leaves.lib[DFF].area,
            "clock_pj": bits * 2 * clock_energy(leaves.lib[DFF]) / 1e3}


# ------------------------------------------------------------------ one row of the grid

class Job(NamedTuple):
    """kind: "loop" = the whole circuit at every gradient depth; "fixed" = the filter with constant converged taps;
    "stable" = largest stable step."""
    kind: str
    N: int
    L: int
    plan: tuple[str, ...]
    alg: str = "lms"
    P: int = 0
    K: int = 1
    D: int = 2
    ahead: bool = False
    cond: str = ""

    def key(self) -> str:
        return "|".join([self.kind, f"N{self.N}", f"L{self.L}", "o".join(self.plan) or "direct",
                         *map(str, self[4:9]), self.cond, stamp()])


@lru_cache(maxsize=None)
def stamp() -> str:
    """Changes with every file a row depends on."""
    h = hashlib.sha256(model_stamp().encode())
    for f in ("adapt_model", "adapt_circuit", "adapt_e1"):
        h.update((ROOT / "scripts" / f"{f}.py").read_bytes())
    return h.hexdigest()[:16]


def depths(N: int, L: int, alg: str, P: int) -> list[int]:
    """Gradient depths that exist for a setting."""
    return list(range(max_depth(N, L) + 1)) if alg == "lms" and P == L else [0]


@lru_cache(maxsize=None)
def _leaves() -> UpdateLeaves:
    return UpdateLeaves()


FILTER = ("mul", "pre", "post")


def filter_energy(plan: tuple[str, ...], N: int, L: int, taps: np.ndarray, cond: str, ahead: bool = False) -> float:
    """pJ/block of the filter's multipliers and adders while the taps stand still (sampled in a circuit whose
    update enable is off)."""
    s = Setting("ss", 4, 16, 2, -1, ahead)  # no guard bits: an accumulator is a tap
    c, p = adaptive(plan, N, L, s, 0)
    x, *_ = signal(N, L, cond)
    zero = np.zeros(NB, np.int64)
    v = c.values({n: x[j::L][:NB] for j, n in enumerate(p.x)} | {n: zero for n in (*p.e, p.en)}
                 | {n: np.full(NB, t) for n, t in zip(p.acc, taps)})
    if not np.array_equal(np.stack([v[n] for n in p.y], 1).ravel(), np.convolve(x, taps)[:NB * L]):
        raise AssertionError("output != convolution with constant taps")
    e = energy(c, v, _leaves())
    return sum(sum(e[i]) for i in FILTER)


def row(j: Job) -> dict:
    """Grid row, JSON-ready.  A loop that diverges or overflows at every step gives {"diverged": why}."""
    if j.kind == "stable":
        return {"log2mu": max_stable(j.plan, j.N, j.L, j.D, j.ahead)}
    if j.kind == "fixed":
        h = signal(j.N, j.L, j.cond)[2]
        return {"E": filter_energy(j.plan, j.N, j.L, h, j.cond), "zero": float(np.mean(h == 0))}
    assert j.kind == "loop"
    leaves = _leaves()
    try:
        step = pick_step(j.plan, j.N, j.L, j.alg, j.P, j.K, j.D, j.ahead, j.cond)
    except Diverged as e:
        return {"diverged": str(e)}
    s = Setting(j.alg, j.P, j.K, j.D, step, j.ahead)
    tr = run(j.plan, j.N, j.L, s, j.cond)
    taps = tr.acc[WARM:] >> guard(s)
    out = {"step": step, "mse": tr.mse_db, "mse_fixed": fixed_mse(j.N, j.L, j.cond), "zero": float(np.mean(taps == 0)),
           "frozen": filter_energy(j.plan, j.N, j.L, taps[-1], j.cond, j.ahead), "k": {}}
    if not j.ahead:
        out["b"] = maintenance_b(j.plan, j.N, j.L, s, leaves)
    for k in depths(j.N, j.L, j.alg, j.P):
        c, p = adaptive(j.plan, j.N, j.L, s, k)
        v = simulate(c, p, tr)
        each = node_energy(c, v, leaves)
        out["k"][str(k)] = {"area": area(c, leaves), "E": by_item(c, each)}
        if k == 0:  # copies that would let every product use taps of its own age; nothing else they need is counted
            ages = mul_ages(make_graph(j.plan, j.N, j.L, np.ones(j.N, np.int64))[0])
            copies = {n: len(ages[m]) - 1 for m, n in p.mul.items()}
            out["dup"] = {"muls": sum(copies.values()), "area": sum(q * leaves[leaf_key(c, n)].area for n, q in copies.items()),
                          "E": float(sum(q * each[n].sum() for n, q in copies.items()))}
    return out
