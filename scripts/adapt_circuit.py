#!/usr/bin/env python3
"""Word-level circuit of the adaptive equaliser: filter, combined coefficients, gradient and accumulators
(docs/method.md).

A circuit is a list of nodes; an argument may have a higher number than its reader, because the accumulators sit
in a loop.  Node kinds:
  in, reg (args: next value)
  view       bits of other nodes, args ((node, bit), ...), lowest first; no hardware
  add        a + sign c             shift_add  (a + sign c) >> shift, the dropped bits never leave the adder
  mul        a c
  signs      number of equal bits of a and c, minus half their width: half the sum of the sign products
  and        a gated by the 1-bit c
Every node belongs to one of the seven cost items of the study.

How the update path is built:
- taps: the top 9 bits of N accumulators.  Each combined coefficient of a fast structure is one addition of two
  coefficients that exist already (shared_tree), so nothing but the N accumulators is stored.
- gradient: g_i = sum over m of x[m-i] e[m] is X^T e while the filter is y = X h, so a fast FIR algorithm,
  transposed, computes it with the same number of multipliers (fast_gradient)."""
from __future__ import annotations

from functools import lru_cache
from typing import NamedTuple

import numpy as np

from adapt_model import Setting, Trace, guard, phases
from adaptive_model import mul_ages
from envelope import BH, BX, clog2, node_widths
from estimator import make_graph

ITEMS = ("mul", "pre", "post", "reg", "store", "grad", "tree")
WORD = 62  # wider bundles of bits do not fit an int64 and stay a bit matrix


def width(lo: int, hi: int) -> int:
    """Two's-complement bits of the range lo..hi."""
    return max((-lo - 1 if lo < 0 else 0).bit_length(), max(hi, 0).bit_length()) + 1


def wrap(v: np.ndarray, w: int) -> np.ndarray:
    half = 1 << w - 1
    return (v + half & (1 << w) - 1) - half


class Circuit:
    def __init__(self, item: str):
        self.item = item  # cost item of the nodes added next
        self.op: list[str] = []
        self.args: list[list] = []
        self.w: list[int] = []
        self.items: list[str] = []
        self.range: list[tuple[int, int]] = []  # of the exact value; the node holds it modulo 2^w

    def _new(self, op: str, args, w: int, rng=None) -> int:
        self.op.append(op)
        self.args.append(list(args))
        self.w.append(w)
        self.items.append(self.item)
        self.range.append(rng or (-(1 << w - 1), (1 << w - 1) - 1))
        return len(self.op) - 1

    def input(self, w: int, lo: int | None = None, hi: int | None = None) -> int:
        return self._new("in", (), w, None if lo is None else (lo, hi))

    def reg(self, w: int, d: int | None = None) -> int:
        return self._new("reg", (d,), w, None if d is None else self.range[d])

    def view(self, bits) -> int:
        bits = list(bits)
        return self._new("view", bits, len(bits), (0, 0) if len(bits) > WORD else None)

    def add(self, a: int, c: int, sign: int = 1, cap: int = WORD, w: int | None = None) -> int:
        (la, ha), (lc, hc) = self.range[a], self.range[c]
        r = (la + lc, ha + hc) if sign > 0 else (la - hc, ha - lc)
        return self._new("add", (a, c, sign), w or min(cap, width(*r)), r)

    def mul(self, a: int, c: int, cap: int = WORD, w: int | None = None) -> int:
        p = [x * y for x in self.range[a] for y in self.range[c]]
        return self._new("mul", (a, c), w or min(cap, width(min(p), max(p))), (min(p), max(p)))

    def total(self, terms: list[int], cap: int = WORD) -> int:
        """Balanced sum."""
        while len(terms) > 1:
            terms = [self.add(*terms[i:i + 2], cap=cap) if i + 1 < len(terms) else terms[i] for i in range(0, len(terms), 2)]
        return terms[0]

    def drop_low(self, n: int, shift: int) -> None:
        """Turn the final adder n into a shift_add."""
        assert self.op[n] == "add"
        self.op[n], self.args[n] = "shift_add", [*self.args[n], shift]
        self.w[n] -= shift
        self.range[n] = tuple(v >> shift for v in self.range[n])

    # ---- structure

    def reads(self, n: int) -> list[int]:
        """Nodes whose value of the same block n needs."""
        o, a = self.op[n], self.args[n]
        return [] if o in ("in", "reg") else [r for r, _ in a] if o == "view" else a[:2]

    def order(self) -> list[int]:
        """Inputs and registers, then every node after the ones it reads; a combinational loop is an error."""
        out, state = [], [0] * len(self.op)
        for root in [n for n, o in enumerate(self.op) if o in ("in", "reg")] + list(range(len(self.op))):
            stack = [root]
            while stack:
                n = stack[-1]
                if state[n] == 2:
                    stack.pop()
                    continue
                todo = [r for r in self.reads(n) if state[r] != 2]
                if todo:
                    assert state[n] == 0, f"combinational loop through node {n}"
                    state[n] = 1
                    stack += todo
                else:
                    state[n] = 2
                    out.append(n)
                    stack.pop()
        return out

    # ---- simulation

    def bits(self, v: list[np.ndarray], n: int) -> np.ndarray:
        """(bit, block) matrix of node n."""
        return v[n] if v[n].ndim == 2 else v[n] >> np.arange(self.w[n])[:, None] & 1

    def values(self, fixed: dict[int, np.ndarray]) -> list[np.ndarray]:
        """Value of every node in every block.  fixed: the inputs, and the registers that sit in a loop; the other
        registers hold their argument's value of the block before, 0 at first."""
        v: list = [None] * len(self.op)
        for root in range(len(self.op)):
            stack = [root]
            while stack:
                n = stack[-1]
                if v[n] is None:
                    if n in fixed:
                        v[n] = np.asarray(fixed[n], np.int64)
                    else:
                        reads = [self.args[n][0]] if self.op[n] == "reg" else self.reads(n)
                        todo = [r for r in reads if v[r] is None]
                        if todo:
                            assert len(stack) <= len(self.op), "a register in a loop needs a given value"
                            stack += todo
                            continue
                        v[n] = self._eval(n, v)
                stack.pop()
        return v

    def _eval(self, n: int, v: list) -> np.ndarray:
        o, a, w = self.op[n], self.args[n], self.w[n]
        assert o != "in", f"input {n} has no value"
        if o == "reg":
            return np.concatenate(([0], v[a[0]][:-1]))
        if o == "view":
            m = np.stack([v[r][i] if v[r].ndim == 2 else v[r] >> i & 1 for r, i in a])
            return m if w > WORD else wrap((m << np.arange(w)[:, None]).sum(0), w)
        if o == "add":
            return wrap(v[a[0]] + a[2] * v[a[1]], w)
        if o == "shift_add":
            return wrap(v[a[0]] + a[2] * v[a[1]], w + a[3]) >> a[3]
        if o == "mul":
            return wrap(v[a[0]] * v[a[1]], w)
        if o == "signs":
            return (self.bits(v, a[0]) == self.bits(v, a[1])).sum(0) - self.w[a[0]] // 2
        assert o == "and"
        return np.where(v[a[1]] != 0, v[a[0]], 0)


# ------------------------------------------------------------------ combined coefficients

def shared_tree(rows) -> list[tuple]:
    return _shared_tree(frozenset(rows))


@lru_cache(maxsize=64)
def _shared_tree(rows: frozenset) -> list[tuple]:
    """(row, a, c, sign) with row = a + sign c, in an order where a and c are unit rows or earlier rows; one
    adder per row.  Among the possible pairs, the one whose larger operand has the fewest taps."""
    N = len(next(iter(rows)))
    size = lambda r: sum(map(abs, r))
    known = {tuple(int(i == j) for j in range(N)) for i in range(N)}
    out = []
    for r in sorted(rows - known, key=lambda r: (size(r), r)):
        pairs = []
        for a in known:
            for sign in (1, -1):
                c = tuple(sign * (p - q) for p, q in zip(r, a))
                if c in known:
                    pairs.append((max(size(a), size(c)), sign < 0, a, c, sign))
        if not pairs:
            raise ValueError(f"combined coefficient {r} is not one addition of earlier ones")
        *_, a, c, sign = min(pairs)
        out.append((r, a, c, sign))
        known.add(r)
    return out


# ------------------------------------------------------------------ gradient

def gradient_width(P: int) -> int:
    """Bits of a sum of P products of a 7-bit sample and an 8-bit error."""
    return width(-64 * 127 * P, 64 * 128 * P)


def max_depth(N: int, L: int) -> int:
    """Fast radix-2 levels a gradient of N taps and L phases allows."""
    k = 0
    while (N | L) >> k & 1 == 0:
        k += 1
    return k


def fast_gradient(c: Circuit, X: dict[int, int], e: list[int], N: int, k: int, cap: int) -> list[int]:
    """g_i = sum over m of X[m-i] e[m], i < N, with k fast levels; X: {sample offset: node}.  Each level replaces
    four half-size products by three.  Sums are kept modulo 2^cap, cap = width of the result."""
    L = len(e)
    if k > max_depth(N, L):
        raise ValueError(f"{k} fast levels need N = {N} and P = {L} divisible by {1 << k}")
    if k == 0:
        return [c.total([c.mul(X[m - i], e[m], cap) for m in range(L)], cap) for i in range(N)]
    n, half = N // 2, range(-(N // 2 - 1), L // 2)
    even = {o: X[2 * o] for o in half}
    p0 = fast_gradient(c, even, [c.add(a, b) for a, b in zip(e[0::2], e[1::2])], n, k - 1, cap)
    p1 = fast_gradient(c, {o: c.add(X[2 * o + 1], even[o], -1) for o in half}, e[1::2], n, k - 1, cap)
    p2 = fast_gradient(c, {o: c.add(X[2 * o - 1], even[o], -1) for o in half}, e[0::2], n, k - 1, cap)
    return [c.add(p0[i // 2], (p2 if i % 2 else p1)[i // 2], cap=cap) for i in range(N)]


# ------------------------------------------------------------------ the whole equaliser

class Ports(NamedTuple):
    x: list[int]
    e: list[int]
    en: int | None  # update enable, only when K > 1
    acc: list[int]
    y: list[int]
    mul: dict[int, int]  # the filter's multipliers: {graph node: circuit node}


class DelayLine:
    """Input samples by their time relative to the first sample of the present block; each is stored once."""

    def __init__(self, c: Circuit, L: int):
        self.c, self.L, self.x = c, L, [c.input(BX) for _ in range(L)]
        self.node = dict(enumerate(self.x))
        self.sign_bit: dict[int, tuple[int, int]] = {}

    def at(self, t: int) -> int:
        if t not in self.node:
            self.node[t] = self.c.reg(BX, self.at(t + self.L))
        return self.node[t]

    def sign(self, t: int) -> tuple[int, int]:
        """(node, bit) with the sign of sample t; beyond the samples stored so far only that bit is delayed."""
        if t in self.node:
            return self.node[t], BX - 1
        if t not in self.sign_bit:
            n, i = self.sign(t + self.L)
            self.sign_bit[t] = self.c.reg(1, n if self.c.w[n] == 1 else self.c.view([(n, i)])), 0
        return self.sign_bit[t]


def adaptive(plan: tuple[str, ...], N: int, L: int, s: Setting, k: int) -> tuple[Circuit, Ports]:
    """The error of block t arrives in block t + D - 1; the samples it needs are delayed inside."""
    if k and (s.alg != "lms" or s.P != L):
        raise ValueError("a fast gradient needs LMS with all phases")
    c = Circuit("reg")
    line = DelayLine(c, L)
    b, act = make_graph(plan, N, L, np.ones(N, np.int64))
    g = b.g
    zero, live, wid, mulw = node_widths(b, act)
    when = {n: t for t, n in enumerate(b.X)}  # graph nodes that are plain input samples
    for n, o in enumerate(g.op):
        if o == "reg" and live[n] and g.args[n][0] in when:
            when[n] = when[g.args[n][0]] - L
            line.at(when[n])

    q9 = lambda node: c.view((node, c.w[node] - BH + i) for i in range(BH))
    c.item = "store"
    acc = [c.reg(BH + guard(s)) for _ in range(N)]
    e, en, grad = _gradient(c, line, N, L, s, k)
    c.item = "store"
    for r, d in zip(acc, grad):
        c.args[r][0] = c.add(r, d, w=c.w[r])

    ages = mul_ages(b)
    early = {m for m in mulw if s.ahead and ages[m] == {1}}  # these use the taps of the next block
    assert not s.ahead or all(len(ages[m]) > 1 or ages[m] <= {0, 1} for m in mulw), "taps two blocks early"
    rows = {m: tuple(int(v) for v in g.mul_row[m][:N]) for m in mulw}
    unit = [tuple(int(i == j) for j in range(N)) for i in range(N)]
    coef = {}
    for now, src in ((True, acc), (False, [c.args[r][0] for r in acc])):
        want = {rows[m] for m in mulw if (m not in early) == now}
        if want:
            c.item = "tree"
            have = {u: q9(n) for u, n in zip(unit, src)}
            for r, a, d, sign in shared_tree(want):
                have[r] = c.add(have[a], have[d], sign)
            coef |= {(r, now): have[r] for r in want}

    node = {}
    for n, o in enumerate(g.op):
        if not live[n]:
            continue
        a = g.args[n]
        c.item = "reg" if o == "reg" else "mul" if o == "mul" else "post" if g.post[n] else "pre"
        if n in when:
            node[n] = line.at(when[n])
        elif o == "reg":
            node[n] = c.reg(wid[n], node[a[0]])
        elif o == "mul":
            h = coef[rows[n], n not in early]
            assert (c.w[node[a[0]]], c.w[h]) == mulw[n][:2], (plan, n)
            node[n] = c.mul(node[a[0]], h, w=wid[n])
        elif o == "add" and (zero[a[0]] or zero[a[1]]):
            if zero[a[0]] and g.sign[n] < 0:
                raise NotImplementedError(f"node {n} is 0 - x")
            node[n] = node[a[1] if zero[a[0]] else a[0]]
        else:
            assert o == "add", o
            node[n] = c.add(node[a[0]], node[a[1]], g.sign[n], w=wid[n])
    return c, Ports(line.x, e, en, acc, [node[n] for n in b.Y], {m: node[m] for m in mulw})


def _gradient(c: Circuit, line: DelayLine, N: int, L: int, s: Setting, k: int):
    """(error inputs, enable input, the N accumulator increments)."""
    c.item = "grad"
    ph, back = [int(p) for p in phases(L, s.P)], (s.D - 1) * L
    if s.alg == "lms":
        e = [c.input(8) for _ in ph]
        cap, shift = gradient_width(s.P), -s.step - 8
        if s.P == L:
            inc = fast_gradient(c, {o: line.at(o - back) for o in range(-(N - 1), L)}, e, N, k, cap)
        else:
            inc = [c.total([c.mul(line.at(p - i - back), n, cap) for p, n in zip(ph, e)], cap) for i in range(N)]
        for n in inc:
            c.drop_low(n, shift)
        return e, None, inc
    e = [c.input(1) for _ in ph]
    en = c.input(1) if s.K > 1 else None
    err = c.view((n, 0) for n in e)
    inc = []
    for i in range(N):
        a = c.view(line.sign(p - i - back) for p in ph)
        n = c._new("signs", (err, a), clog2(s.P) + 1)
        inc.append(n if en is None else c._new("and", (n, en), c.w[n]))
    return e, en, inc


def simulate(c: Circuit, p: Ports, tr: Trace) -> list[np.ndarray]:
    """Value of every node in every block.  The accumulators are given the loop model's values; that each one's
    next value is what the circuit computes is then checked, which replaces stepping through the loop.  The outputs
    are checked too."""
    s, blocks = tr.setting, len(tr.y)
    late = np.concatenate((np.zeros((s.D - 1, s.P), np.int64), tr.e))[:blocks]
    fixed = {n: tr.x[j::len(p.x)] for j, n in enumerate(p.x)} | {n: late[:, j] for j, n in enumerate(p.e)}
    fixed |= {n: tr.acc[:, i] for i, n in enumerate(p.acc)}
    if p.en is not None:
        t = np.arange(blocks) - (s.D - 1)
        fixed[p.en] = np.where((t >= 0) & (t % s.K == 0), -1, 0)
    v = c.values(fixed)
    for i, r in enumerate(p.acc):
        if not np.array_equal(v[c.args[r][0]][:-1], tr.acc[1:, i]):
            raise AssertionError(f"accumulator {i}: the circuit's next value differs from the model")
    for j, n in enumerate(p.y):
        if not np.array_equal(v[n], tr.y[:, j]):
            raise AssertionError(f"output {j}: the circuit differs from the model")
    return v


# ------------------------------------------------------------------ Verilog

def buses(c: Circuit, p: Ports) -> dict[str, list[int]]:
    """Nodes on each port of the module, lowest bits first."""
    return {"xbus": p.x, "cbus": p.e + ([] if p.en is None else [p.en]), "ybus": p.y + p.acc}


def emit(c: Circuit, p: Ports, top: str) -> str:
    """One leaf module per arithmetic node, instance prefix u_mul_ or u_add_ (flow_const.group_of); node k is net
    n<k>.  The accumulators start at 0; a load path is not part of the design."""
    from adapt_e1 import leaf_key, leaf_text, module_name  # adapt_e1 imports this file

    def read(n: int) -> str:
        if c.op[n] != "view":
            return f"n{n}"
        return "{" + ", ".join(f"n{r}[{i}]" for r, i in reversed(c.args[n])) + "}"

    order = [n for n in c.order() if c.op[n] != "view"]
    kind = "reg", "wire"
    decl = [f"  {kind[c.op[n] != 'reg']} signed [{c.w[n] - 1}:0] n{n};" for n in order]
    text, body = {}, []
    for bus in ("xbus", "cbus"):
        lo = 0
        for n in buses(c, p)[bus]:
            body.append(f"  assign n{n} = {bus}[{lo + c.w[n] - 1}:{lo}];")
            lo += c.w[n]
    for n in order:
        if key := leaf_key(c, n):
            name = module_name(key)
            text[name] = leaf_text(key)
            pre = "u_mul_" if c.op[n] == "mul" else "u_add_"
            body.append(f"  {name} {pre}n{n} (.a({read(c.args[n][0])}), .c({read(c.args[n][1])}), .y(n{n}));")
    out = buses(c, p)["ybus"]
    size = {b: sum(c.w[n] for n in ns) for b, ns in buses(c, p).items()}
    return "\n".join([
        *text.values(), f"module {top} (input wire clk, input wire [{size['xbus'] - 1}:0] xbus,",
        f"  input wire [{size['cbus'] - 1}:0] cbus, output wire [{size['ybus'] - 1}:0] ybus);", *decl, *body,
        "  assign ybus = {" + ", ".join(f"n{n}" for n in reversed(out)) + "};", "  always @(posedge clk) begin",
        *(f"    n{n} <= {read(c.args[n][0])};" for n in order if c.op[n] == "reg"), "  end", "endmodule", ""])
