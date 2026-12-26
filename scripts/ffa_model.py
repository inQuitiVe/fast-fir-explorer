#!/usr/bin/env python3
"""Signal-flow-graph models of FIR and Fast-FIR (FFA) structures.

Every structure is *built* as an explicit graph of constant multipliers, two-input
adders/subtractors and registers.  The same graph is

1. simulated (floating point) on random input and compared with direct convolution, and
2. counted: multipliers, adders, registers, critical path.

`closed_form()` gives the derived formulas; `check_ffa.py` checks them against the
graph counts, so the numbers in docs/ are derived and checked, not asserted.

Conventions (see docs/method.md):
- N taps, L-parallel: L input and L output samples per block clock; N % L == 0.
- Coefficients are constants: coefficient sums such as H0+H1 are computed offline and
  cost no hardware adder.  A coefficient multiplier is counted as one multiplier.
- "adder" = any two-input adder or subtractor.  "register" = one D element at the
  block clock, of whatever word width the signal has.
- Leaf sub-filters are direct form (slides p.48) unless leaf="transposed".
- Two users of the same signal delayed by the same amount share one register chain
  (Graph.reg is memoised).  This is how one input delay line serves several sub-filters.
- Hybrid levels (F2h, F3h; Parhi, ISCAS 2026) build the leaf inputs of a composite branch
  (input X0+X1, ...) as sums of the other branches' leaf inputs.  The composite stream is
  still built, but nothing uses it, so Built.counts() counts only nodes that reach an output.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from math import prod
from typing import Callable

import numpy as np

# --------------------------------------------------------------------------- graph


class Graph:
    """Feed-forward signal-flow graph at the block clock."""

    def __init__(self) -> None:
        self.op: list[str] = []
        self.args: list[tuple] = []
        self.coef: list[float] = []
        self.sign: list[int] = []
        self.tm: list[int] = []  # multipliers on the longest combinational path ending here
        self.ta: list[int] = []  # adders on that path
        self.post: list[bool] = []  # downstream of a multiplier?
        self.gain: list[int] = []  # L1 gain from input samples (meaningful while not post)
        self.inputs: list[int] = []
        self._reg_memo: dict[int, int] = {}
        self.mul_node_meta: dict[int, tuple[int, int]] = {}
        self.mul_row: dict[int, np.ndarray] = {}  # weight row over the original taps (adaptive model)

    def _push(self, op, args, coef, sign, tm, ta, post, gain) -> int:
        self.op.append(op)
        self.args.append(args)
        self.coef.append(coef)
        self.sign.append(sign)
        self.tm.append(tm)
        self.ta.append(ta)
        self.post.append(post)
        self.gain.append(gain)
        return len(self.op) - 1

    def input(self) -> int:
        i = self._push("in", (), 0.0, 1, 0, 0, False, 1)
        self.inputs.append(i)
        return i

    def mul(self, a: int, value: float, terms: int = 1, row: np.ndarray | None = None) -> int:
        i = self._push("mul", (a,), float(value), 1, self.tm[a] + 1, self.ta[a], True, self.gain[a])
        self.mul_node_meta[i] = (self.gain[a], terms)
        if row is not None:
            self.mul_row[i] = np.asarray(row)
        return i

    def add(self, a: int, b: int, s: int = 1) -> int:
        """a + s*b, s in {+1, -1}."""
        tm, ta = max((self.tm[a], self.ta[a]), (self.tm[b], self.ta[b]))
        return self._push("add", (a, b), 0.0, s, tm, ta + 1,
                          self.post[a] or self.post[b], self.gain[a] + self.gain[b])

    def neg(self, a: int) -> int:
        return self._push("neg", (a,), 0.0, -1, self.tm[a], self.ta[a], self.post[a], self.gain[a])

    def reg(self, a: int) -> int:
        """One block-clock delay of signal a (memoised: one register per signal)."""
        if a not in self._reg_memo:
            self._reg_memo[a] = self._push("reg", (a,), 0.0, 1, 0, 0, self.post[a], self.gain[a])
        return self._reg_memo[a]

    def delayed(self, a: int, d: int) -> int:
        for _ in range(d):
            a = self.reg(a)
        return a

    # ---- counting
    def live(self, roots: list[int]) -> list[int]:
        """Nodes that some root depends on (dead nodes are not hardware)."""
        seen = [False] * len(self.op)
        stack = list(roots)
        while stack:
            i = stack.pop()
            if not seen[i]:
                seen[i] = True
                stack.extend(self.args[i])
        return [i for i, s in enumerate(seen) if s]

    def counts(self, roots: list[int] | None = None) -> dict:
        """Count every node, or (roots given) only the nodes that reach a root."""
        nodes = range(len(self.op)) if roots is None else self.live(roots)
        c = Counter(self.op[i] for i in nodes)
        regs = [i for i in nodes if self.op[i] == "reg"]
        crit = max((self.tm[i], self.ta[i]) for i in nodes) if len(nodes) else (0, 0)
        meta = [m for i, m in self.mul_node_meta.items() if roots is None or i in set(nodes)]
        max_gain = max((g for g, _ in meta), default=1)
        max_terms = max((t for _, t in meta), default=1)
        return {
            "mul": c["mul"],
            "add": c["add"],
            "neg": c["neg"],
            "reg": c["reg"],
            "reg_pre": sum(1 for i in regs if not self.post[i]),
            "reg_post": sum(1 for i in regs if self.post[i]),
            "crit": crit,  # (multipliers, adders) on the longest combinational path
            "x_bits": int(np.ceil(np.log2(max_gain))),  # extra bits at a multiplier input
            "h_bits": int(np.ceil(np.log2(max_terms))),  # extra bits of a coefficient sum
        }

    # ---- simulation (vectorised over time; valid because the graph is feed-forward)
    def simulate(self, in_series: list[np.ndarray]) -> list[np.ndarray]:
        K = len(in_series[0])
        val: list[np.ndarray | None] = [None] * len(self.op)
        feed = dict(zip(self.inputs, in_series))
        for i, o in enumerate(self.op):
            if o == "in":
                val[i] = feed[i]
            elif o == "mul":
                val[i] = self.coef[i] * val[self.args[i][0]]
            elif o == "add":
                a, b = self.args[i]
                val[i] = val[a] + self.sign[i] * val[b]
            elif o == "neg":
                val[i] = -val[self.args[i][0]]
            elif o == "reg":
                v = val[self.args[i][0]]
                val[i] = np.concatenate(([0.0], v[: K - 1]))
        return val

    def simulate_tv(self, in_series: list[np.ndarray], Hseq: np.ndarray) -> list[np.ndarray]:
        """Like simulate(), but with time-varying taps: Hseq[k] is the tap vector at block k.

        A multiplier with weight row r uses the coefficient r . Hseq[k] at block k, so a
        register after a multiplier carries a product formed with the previous block's
        coefficients, exactly as in hardware.
        """
        K = len(in_series[0])
        val: list[np.ndarray | None] = [None] * len(self.op)
        feed = dict(zip(self.inputs, in_series))
        for i, o in enumerate(self.op):
            if o == "mul":
                val[i] = (Hseq[:K] @ self.mul_row[i]) * val[self.args[i][0]]
            elif o == "in":
                val[i] = feed[i]
            elif o == "add":
                a, b = self.args[i]
                val[i] = val[a] + self.sign[i] * val[b]
            elif o == "neg":
                val[i] = -val[self.args[i][0]]
            elif o == "reg":
                v = val[self.args[i][0]]
                val[i] = np.concatenate(([0.0], v[: K - 1]))
        return val


def sum_terms(g: Graph, terms: list[tuple[int, int]]) -> int:
    """Balanced adder tree over signed terms [(sign, node)]."""
    items = sorted(terms, key=lambda t: -t[0])  # positive terms first
    while len(items) > 1:
        nxt = []
        for i in range(0, len(items) - 1, 2):
            (s1, n1), (s2, n2) = items[i], items[i + 1]
            if s1 == s2:
                nxt.append((s1, g.add(n1, n2, +1)))
            elif s1 > 0:
                nxt.append((1, g.add(n1, n2, -1)))
            else:
                nxt.append((1, g.add(n2, n1, -1)))
        if len(items) % 2:
            nxt.append(items[-1])
        items = nxt
    s, n = items[0]
    return n if s > 0 else g.neg(n)


# ---- operations on W-parallel streams (a stream is a list of W phase signals)

def vadd(g, u, v, s=1):
    return [g.add(a, b, s) for a, b in zip(u, v)]


def vsum(g, terms):
    W = len(terms[0][1])
    return [sum_terms(g, [(s, vec[b]) for s, vec in terms]) for b in range(W)]


def vdelay(g, u):
    """Delay a W-parallel stream by ONE sample: one register plus re-wiring."""
    return [g.reg(u[-1])] + list(u[:-1])


# --------------------------------------------------------------------------- leaf


def leaf_fir(g: Graph, hw: np.ndarray, h: np.ndarray, x: int, form: str) -> int:
    """Single-rate FIR on signal x. hw: integer weight rows over the original taps."""
    vals = hw @ h
    terms = np.abs(hw).sum(axis=1)
    n = hw.shape[0]
    if form == "direct":  # slides p.5 / p.48 top
        acc = None
        for k in range(n):
            p = g.mul(g.delayed(x, k), vals[k], int(terms[k]), hw[k])
            acc = p if acc is None else g.add(acc, p)
        return acc
    if form == "transposed":  # slides p.48 bottom
        v = g.mul(x, vals[n - 1], int(terms[n - 1]), hw[n - 1])
        for k in range(n - 2, -1, -1):
            v = g.add(g.mul(x, vals[k], int(terms[k]), hw[k]), g.reg(v))
        return v
    raise ValueError(form)


# --------------------------------------------------------------------------- levels


@dataclass
class Level:
    name: str
    L: int
    fn: Callable  # fn(g, hp, S, sub) -> list of L output streams
    M: int | None = None  # sub-filters per instance   (closed form, FFA levels only)
    A: int | None = None  # pre+post adders per instance (per stream lane)
    D: int | None = None  # registers per instance (one-sample stream delays)


def trad(L1: int) -> Level:
    """Traditional L-parallel (slides p.9, p.30-31): L^2 sub-filters."""

    def fn(g, hp, S, sub):
        P = {(a, j): sub(hp[j], S[a]) for a in range(L1) for j in range(L1)}
        Y = []
        for c in range(L1):
            direct = [(1, P[a, j]) for a in range(L1) for j in range(L1) if a + j == c]
            wrap = [(1, P[a, j]) for a in range(L1) for j in range(L1) if a + j == c + L1]
            y = vsum(g, direct)
            if wrap:
                y = vadd(g, y, vdelay(g, vsum(g, wrap)))
            Y.append(y)
        return Y

    return Level(f"T{L1}", L1, fn, M=L1 * L1, A=L1 * (L1 - 1), D=L1 - 1)


class Tape:
    """Records the leaf inputs of one branch, in build order; optionally replaces them.

    Hybrid levels use it to give a composite branch (input u + v) the leaf inputs
    leaf(u) + leaf(v): the input side of any plan is linear and time-invariant, so this
    equals what the composite branch would compute from u + v itself.
    """

    def __init__(self, override: Callable[[int], int] | None = None):
        self.rec: list[int] = []
        self.override = override

    def __call__(self, x: int) -> int:
        if self.override is not None:
            x = self.override(len(self.rec))
        self.rec.append(x)
        return x


def sum_tape(g, t1: Tape, t2: Tape) -> Tape:
    return Tape(lambda k: g.add(t1.rec[k], t2.rec[k]))


def fast2(reconstruct: bool = False, hybrid: bool = False) -> Level:
    """Parker-Parhi 2-parallel FFA (slides p.32-34).

    hybrid=True (Parhi, ISCAS 2026, with a transposed = P inner plan): the middle branch,
    whose input is X0+X1, takes its leaf inputs as sums of the two outer branches' leaf inputs.
    """

    def fn(g, hp, S, sub):
        h0, h1 = hp
        x0, x1 = S
        if hybrid:
            ta, tb = Tape(), Tape()
            p0 = sub(h0, x0, ta)
            p2 = sub(h1, x1, tb)
            tm = sum_tape(g, ta, tb)
            p1 = sub(h0 + h1, vadd(g, x0, x1), tm)
            assert len(tm.rec) == len(ta.rec)
        else:
            p0 = sub(h0, x0)
            p1 = sub(h0 + h1, vadd(g, x0, x1))
            p2 = sub(h1, x1)
        y0 = vadd(g, p0, vdelay(g, p2))
        if reconstruct:  # p.34: H0X0 + H1X1 formed in parallel with the long branch
            y1 = vadd(g, p1, vadd(g, p0, p2), -1)
        else:  # p.33: ((H0+H1)(X0+X1) - H1X1) - H0X0
            y1 = vadd(g, vadd(g, p1, p2, -1), p0, -1)
        return [y0, y1]

    if hybrid:  # A, D depend on the inner plan: no per-level closed form
        return Level("F2h", 2, fn, M=3)
    return Level("F2r" if reconstruct else "F2", 2, fn, M=3, A=4, D=1)


def fast3(hybrid: bool = False) -> Level:
    """Parker-Parhi 3-parallel FFA (slides p.35-38), adder sharing as drawn on p.38.

    hybrid=True: the three composite branches (inputs X0+X1, X1+X2, X0+X1+X2) take their
    leaf inputs as sums of other branches' leaf inputs (X0+X1+X2 = (X0+X1) + X2).
    """

    def fn(g, hp, S, sub):
        h0, h1, h2 = hp
        x0, x1, x2 = S
        s01 = vadd(g, x0, x1)
        s12 = vadd(g, x1, x2)
        s012 = vadd(g, s01, x2)
        if hybrid:
            t0, t1, t2 = Tape(), Tape(), Tape()
            p0, p1, p2 = sub(h0, x0, t0), sub(h1, x1, t1), sub(h2, x2, t2)
            t01 = sum_tape(g, t0, t1)
            p3 = sub(h0 + h1, s01, t01)
            t12 = sum_tape(g, t1, t2)
            p4 = sub(h1 + h2, s12, t12)
            t012 = sum_tape(g, t01, t2)
            p5 = sub(h0 + h1 + h2, s012, t012)
        else:
            p0, p1, p2 = sub(h0, x0), sub(h1, x1), sub(h2, x2)
            p3 = sub(h0 + h1, s01)
            p4 = sub(h1 + h2, s12)
            p5 = sub(h0 + h1 + h2, s012)
        t1 = vadd(g, p0, vdelay(g, p2), -1)  # H0X0 - z^-3 H2X2
        t2 = vadd(g, p3, p1, -1)  # (H0+H1)(X0+X1) - H1X1
        t3 = vadd(g, p4, p1, -1)  # (H1+H2)(X1+X2) - H1X1
        y0 = vadd(g, t1, vdelay(g, t3))
        y1 = vadd(g, t2, t1, -1)
        y2 = vadd(g, vadd(g, p5, t2, -1), t3, -1)
        return [y0, y1, y2]

    if hybrid:
        return Level("F3h", 3, fn, M=6)
    return Level("F3", 3, fn, M=6, A=10, D=2)


# ---- "proposed" matrix form (slides p.49-50, 53): Y = ((A X)^T . (B H)^T) C


@dataclass
class Mat:
    """Matrix-form FFA. A: rows x offsets (offs = -(L-1)..L-1), B: rows x L, C: rows x L."""

    A: np.ndarray
    B: np.ndarray
    C: np.ndarray

    @property
    def L(self) -> int:
        return self.B.shape[1]

    @property
    def offs(self) -> list[int]:
        return list(range(-(self.L - 1), self.L))


def mat_from_slide(A, B, C) -> Mat:
    return Mat(np.array(A, dtype=np.int64), np.array(B, dtype=np.int64), np.array(C, dtype=np.int64))


# Slide p.49, columns [X1m, X0, X1] with Xjm = x(Lk - j)
P2_SLIDE = mat_from_slide(
    [[0, -1, 1], [1, -1, 0], [0, 1, 0]],
    [[1, 0], [0, 1], [1, 1]],
    [[0, 1], [1, 0], [1, 1]],
)
# Slide p.50, columns [X2m, X1m, X0, X1, X2]
P3_SLIDE = mat_from_slide(
    [[0, 0, -1, -1, 1], [0, -1, 1, -1, 0], [1, -1, -1, 0, 0],
     [0, 0, 0, 1, 0], [0, 0, 1, 0, 0], [0, 1, 0, 0, 0]],
    [[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0], [1, 0, 1], [0, 1, 1]],
    [[0, 0, 1], [0, 1, 0], [1, 0, 0], [0, 1, 1], [1, 0, 1], [1, 1, 0]],
)
# Slide p.53 "Cascaded Fast-4", columns [X3m, X2m, X1m, X0, X1, X2, X3]
P4_SLIDE = mat_from_slide(
    [[0, 0, 0, 1, -1, -1, 1], [0, 0, -1, 1, 1, -1, 0], [0, -1, 1, 1, -1, 0, 0],
     [1, -1, -1, 1, 0, 0, 0], [0, 0, 0, -1, 0, 1, 0], [0, 0, 0, -1, 1, 0, 0],
     [0, 0, 1, -1, 0, 0, 0], [0, 1, 0, -1, 0, 0, 0], [0, 0, 0, 1, 0, 0, 0]],
    [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1], [1, 1, 0, 0],
     [1, 0, 1, 0], [0, 1, 0, 1], [0, 0, 1, 1], [1, 1, 1, 1]],
    [[0, 0, 0, 1], [0, 0, 1, 0], [0, 1, 0, 0], [1, 0, 0, 0], [0, 0, 1, 1],
     [0, 1, 0, 1], [1, 0, 1, 0], [1, 1, 0, 0], [1, 1, 1, 1]],
)


def kron_mat(outer: Mat, inner: Mat) -> Mat:
    """Flatten a two-level cascade into one matrix-form FFA of length L = L1*L2.

    Derivation (docs/method.md): combined input offset o = L1*o2 + o1, combined tap index
    j = L1*j2 + j1, combined output index c = L1*c2 + c1, row = (r1, r2).
    """
    L1, L2 = outer.L, inner.L
    L = L1 * L2
    R1, R2 = outer.A.shape[0], inner.A.shape[0]
    offs = list(range(-(L - 1), L))
    A = np.zeros((R1 * R2, 2 * L - 1), dtype=np.int64)
    B = np.zeros((R1 * R2, L), dtype=np.int64)
    C = np.zeros((R1 * R2, L), dtype=np.int64)
    for r1 in range(R1):
        for r2 in range(R2):
            r = r1 * R2 + r2
            for k1, o1 in enumerate(outer.offs):
                for k2, o2 in enumerate(inner.offs):
                    A[r, offs.index(L1 * o2 + o1)] += outer.A[r1, k1] * inner.A[r2, k2]
            for j1 in range(L1):
                for j2 in range(L2):
                    B[r, L1 * j2 + j1] = outer.B[r1, j1] * inner.B[r2, j2]
                    C[r, L1 * j2 + j1] = outer.C[r1, j1] * inner.C[r2, j2]
    return Mat(A, B, C)


def greedy_share(g: Graph, rows: list[dict], cols: dict) -> int:
    """Greedy common-subexpression sharing (slides p.56-59, extended to +/-1 entries).

    rows: list of {col_key: +/-1}; cols: col_key -> stream. Repeatedly picks the column
    pair (with sign ratio) that occurs in the most rows, builds it once, substitutes it.
    Returns the number of shared columns created (each costs one adder per lane).
    """
    made = 0
    while True:
        cnt: Counter = Counter()
        for row in rows:
            keys = sorted(row, key=repr)
            for i in range(len(keys)):
                for j in range(i + 1, len(keys)):
                    cnt[(keys[i], keys[j], row[keys[i]] * row[keys[j]])] += 1
        best, n = None, 1
        for key, c in cnt.items():
            if c > n:
                best, n = key, c
        if best is None:
            return made
        ki, kj, r = best
        new = ("t", made)
        cols[new] = vadd(g, cols[ki], cols[kj], r)  # x_i + r*x_j
        for row in rows:
            if ki in row and kj in row and row[ki] * row[kj] == r:
                s = row.pop(ki)
                row.pop(kj)
                row[new] = s
        made += 1


def matrix_level(m: Mat, name: str, share: bool = False) -> Level:
    L1 = m.L
    offs = m.offs
    assert np.all(np.abs(m.A) <= 1) and np.all(np.abs(m.C) <= 1), "only +/-1 entries supported"

    def fn(g, hp, S, sub):
        def xs(o):  # x(L1*n + o); o < 0 is the previous block's sample, i.e. one delay
            return S[o] if o >= 0 else vdelay(g, S[L1 + o])

        rows = [{offs[k]: int(m.A[r, k]) for k in range(len(offs)) if m.A[r, k]} for r in range(m.A.shape[0])]
        used = sorted({o for row in rows for o in row})
        cols = {o: xs(o) for o in used}
        if share:
            greedy_share(g, rows, cols)
        P = []
        for r, row in enumerate(rows):
            hh = sum(int(m.B[r, j]) * hp[j] for j in range(L1) if m.B[r, j])
            if all(s < 0 for s in row.values()):  # fold the sign into the constant taps: free
                row = {k: -s for k, s in row.items()}
                hh = -hh
            P.append(sub(hh, vsum(g, [(s, cols[k]) for k, s in row.items()])))
        outs = [{r: int(m.C[r, c]) for r in range(len(rows)) if m.C[r, c]} for c in range(L1)]
        pcols = {r: P[r] for r in range(len(rows))}
        if share:
            greedy_share(g, outs, pcols)
        return [vsum(g, [(s, pcols[k]) for k, s in row.items()]) for row in outs]

    nnz_pre = sum(max(int(np.count_nonzero(m.A[r])) - 1, 0) for r in range(m.A.shape[0]))
    nnz_post = sum(int(np.count_nonzero(m.C[:, c])) - 1 for c in range(L1))
    n_neg_offs = int(np.count_nonzero(m.A[:, : L1 - 1].any(axis=0)))
    return Level(name, L1, fn, M=m.A.shape[0],
                 A=None if share else nnz_pre + nnz_post, D=n_neg_offs)


LEVELS: dict[str, Callable[[], Level]] = {
    "F2": lambda: fast2(False),
    "F2r": lambda: fast2(True),
    "F3": fast3,
    "F2h": lambda: fast2(True, hybrid=True),
    "F3h": lambda: fast3(hybrid=True),
    "P2": lambda: matrix_level(P2_SLIDE, "P2"),
    "P3": lambda: matrix_level(P3_SLIDE, "P3"),
    "P4slide": lambda: matrix_level(P4_SLIDE, "P4slide"),
    "P4slide+share": lambda: matrix_level(P4_SLIDE, "P4slide+share", share=True),
}


def level(name: str) -> Level:
    if name in LEVELS:
        return LEVELS[name]()
    if name.startswith("T"):
        return trad(int(name[1:]))
    if name.startswith("Pflat") or name.startswith("Pshare"):
        # e.g. Pflat2x2x3: flattened cascade of P2,P2,P3 (outer first)
        parts = [int(p) for p in name.split("t", 1)[1].split("x")] if name.startswith("Pflat") else \
            [int(p) for p in name[len("Pshare"):].split("x")]
        mats = {2: P2_SLIDE, 3: P3_SLIDE}
        m = mats[parts[0]]
        for p in parts[1:]:
            m = kron_mat(m, mats[p])
        return matrix_level(m, name, share=name.startswith("Pshare"))
    raise KeyError(name)


# --------------------------------------------------------------------------- build


def filt(g, hw, h, X, plan: list[Level], leaf: str, tapes: tuple = ()):
    """L-parallel filter of the taps hw (rows over original taps) on input phases X.

    tapes: Tape objects of enclosing hybrid levels, outermost first.  Each leaf input passes
    through them innermost first, so an outer override wins and every tape records the
    leaf input actually used.
    """
    if not plan:
        assert len(X) == 1
        x = X[0]
        for t in reversed(tapes):
            x = t(x)
        return [leaf_fir(g, hw, h, x, leaf)]
    lv = plan[0]
    L1 = lv.L
    W = len(X) // L1
    assert hw.shape[0] % L1 == 0, "N must be divisible by every level's L"
    streams = [[X[L1 * b + a] for b in range(W)] for a in range(L1)]
    hp = [hw[a::L1] for a in range(L1)]

    def sub(hh, u, tape: Tape | None = None):
        return filt(g, hh, h, u, plan[1:], leaf, tapes + ((tape,) if tape is not None else ()))

    ys = lv.fn(g, hp, streams, sub)
    Y = [None] * len(X)
    for c in range(L1):
        for b in range(W):
            Y[L1 * b + c] = ys[c][b]
    return Y


@dataclass
class Built:
    g: Graph
    X: list[int]
    Y: list[int]
    L: int
    N: int

    def counts(self) -> dict:
        """Counts of the hardware that reaches an output (dead nodes excluded)."""
        return self.g.counts(self.Y)


def build(plan_names: list[str], N: int, h: np.ndarray | None = None, leaf: str = "direct") -> Built:
    plan = [level(n) for n in plan_names]
    L = prod(lv.L for lv in plan) if plan else 1
    if h is None:
        h = np.ones(N)
    g = Graph()
    X = [g.input() for _ in range(L)]
    Y = filt(g, np.eye(N, dtype=np.int64), np.asarray(h, dtype=float), X, plan, leaf)
    return Built(g, X, Y, L, N)


def run(b: Built, x: np.ndarray) -> np.ndarray:
    L = b.L
    K = len(x) // L
    val = b.g.simulate([x[j::L][:K] for j in range(L)])
    y = np.empty(K * L)
    for j in range(L):
        y[j::L] = val[b.Y[j]]
    return y


# --------------------------------------------------------------------------- closed forms


def run_tv(b: Built, x: np.ndarray, Hseq: np.ndarray) -> np.ndarray:
    """run() with time-varying taps Hseq[k] (one row per block)."""
    L = b.L
    K = len(x) // L
    val = b.g.simulate_tv([x[j::L][:K] for j in range(L)], Hseq)
    y = np.empty(K * L)
    for j in range(L):
        y[j::L] = val[b.Y[j]]
    return y


def closed_form(plan_names: list[str], N: int, leaf: str = "direct") -> dict | None:
    """Derived formulas (docs/method.md). None where no closed form is claimed.

    Returns {"mul", "add", "reg", "reg_is_bound"}.  reg_is_bound=True means the register
    formula ignores incidental register sharing, so the graph may use fewer (never more).
    """
    if not plan_names:  # direct or transposed single-rate FIR
        return {"mul": N, "add": N - 1, "reg": N - 1, "reg_is_bound": False}
    plan = [level(n) for n in plan_names]
    if len(plan) == 1 and plan[0].name.startswith("T"):
        L = plan[0].L
        n = N // L
        # direct leaves share one input delay line per phase; transposed leaves cannot
        reg = N - 1 if leaf == "direct" else L * L * (n - 1) + (L - 1)
        return {"mul": L * N, "add": L * (N - 1), "reg": reg, "reg_is_bound": False}
    if any(lv.name.startswith("T") or lv.A is None for lv in plan):
        return None
    Ls = [lv.L for lv in plan]
    Ms = [lv.M for lv in plan]
    L = prod(Ls)
    n = N // L
    Mtot = prod(Ms)
    mul = n * Mtot
    add = sum(lv.A * prod(Ms[:i]) * prod(Ls[i + 1:]) for i, lv in enumerate(plan)) + Mtot * (n - 1)
    reg = sum(lv.D * prod(Ms[:i]) for i, lv in enumerate(plan)) + Mtot * (n - 1)
    bound = False
    if any(lv.name.startswith("P") and lv.L % 3 == 0 for lv in plan):
        if len(plan) == 1 and plan[0].name == "P3":
            # X2m = x(3k-2) is reg(X1), which is also tap 1 of the sub-filter on X1:
            # with direct-form leaves of >= 2 taps that register is shared.
            if leaf == "direct" and n >= 2:
                reg -= 1
        else:
            bound = True
    return {"mul": mul, "add": add, "reg": reg, "reg_is_bound": bound}
