#!/usr/bin/env python3
"""How few adders can the pre- and post-networks of a small fast FIR structure use?  (n = 1 tap per sub-filter)

A structure fixes which combination of the L inputs enters each multiplier and which combination of the
products forms each output.  Computing these combinations with as few two-input adders as possible is a
common-subexpression problem in which cancellation is allowed (a + b + c = (a + b + c + d) - d).  The
post-network is handled transposed: there the outputs are the sources and each multiplier needs one
combination of them; transposing back adds (multipliers - L) adders.

bound   every distinct combination of two or more terms needs at least one adder of its own
helpers sums that are no multiplier's combination themselves; the bound is reached only without them
prove   exhaustive over the number of helpers, so the smallest count it reports is a proven lower bound
search  randomized greedy choice of helpers, for the cases that are too large to exhaust
rebuild turns the two lists of additions back into a graph, which is then checked against convolution

Two combinations count as equal up to sign and a common delay: the sign goes into the coefficient and the
delay costs a register, not an adder.  Operands of one addition may differ by at most SHIFT block delays."""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import product
from pathlib import Path

import numpy as np

from ffa_model import Built, Graph, build, run
from flow_const import ROOT

Row = tuple[tuple[int, int, int], ...]  # (source, block delay, coefficient), sorted by (delay, source)
Step = tuple[Row, Row, int]  # x + s * y; x and y are earlier rows, possibly delayed or negated
SHIFT = 1
BITS = 4  # a row is one integer: digit (delay * L + source), balanced base 2^BITS


class NonCausal(Exception):
    """The additions need a signal before it exists."""


# ------------------------------------------------------------------ rows as integers

def encode(row: Row, L: int) -> int:
    return sum(c << BITS * (d * L + i) for i, d, c in row)


def decode(v: int, L: int) -> Row:
    out, k, half = [], 0, 1 << (BITS - 1)
    while v:
        c = ((v + half) & (2 * half - 1)) - half
        if c:
            out.append((k % L, k // L, c))
        v, k = (v - c) >> BITS, k + 1
    return tuple(out)


def normal(v: int, L: int) -> int:
    """Without common delay, highest digit positive."""
    low = (1 << BITS * L) - 1
    while not v & low:
        v >>= BITS * L
    return abs(v)


# ------------------------------------------------------------------ what a structure asks for

def _values(b: Built) -> tuple[dict[int, int], dict[int, int]]:
    """Integer row of every live node: before the multipliers over the inputs, after them (transposed) over the outputs."""
    g, L = b.g, b.L
    live = g.live(b.Y)
    pre, post, lane = {}, defaultdict(int), BITS * L
    for n in live:
        a = g.args[n]
        if g.op[n] == "in":
            pre[n] = 1 << BITS * b.X.index(n)
        elif g.op[n] != "mul" and not g.post[n]:
            pre[n] = pre[a[0]] << lane if g.op[n] == "reg" else pre[a[0]] + g.sign[n] * pre[a[1]]
    for j, y in enumerate(b.Y):
        post[y] += 1 << BITS * j
    for n in reversed(live):
        if g.op[n] == "reg" and g.post[n]:
            post[g.args[n][0]] += post[n] << lane
        elif g.op[n] == "add" and g.post[n]:
            post[g.args[n][0]] += post[n]
            post[g.args[n][1]] += g.sign[n] * post[n]
    return pre, dict(post)


def _built(plan: tuple[str, ...]) -> Built:
    L = int(np.prod([int(t[1]) for t in plan]))
    return build(list(plan), L, h=np.arange(1, L + 1))


def bilinear(plan: tuple[str, ...]) -> tuple[list[Row], list[Row]]:
    """Per multiplier: the combination of inputs it needs and, transposed, the combination of outputs it feeds."""
    b = _built(plan)
    pre, post = _values(b)
    mul = [n for n in b.g.live(b.Y) if b.g.op[n] == "mul"]
    return [decode(pre[b.g.args[n][0]], b.L) for n in mul], [decode(post[n], b.L) for n in mul]


def wanted(rows: list[Row], L: int) -> set[int]:
    """Distinct combinations of two or more terms."""
    return {normal(encode(r, L), L) for r in rows if len(r) > 1}


def bound(plan: tuple[str, ...]) -> tuple[int, int]:
    """Lower bound on (pre, post) adders of this choice of multiplications."""
    pre, post = bilinear(plan)
    L = _built(plan).L
    return len(wanted(pre, L)), len(wanted(post, L)) + len(post) - L


# ------------------------------------------------------------------ search

def _shifts(L: int) -> list[tuple[int, int]]:
    k = BITS * L
    return [(0, 0)] + [p for i in range(1, SHIFT + 1) for p in ((i * k, 0), (0, i * k))]


def _join(e: int, have: set[int], todo: set[int], L: int, steps: list[tuple[int, int, int]] | None = None) -> int:
    """Adds e to `have`, then every wanted row that is one addition away from it, and so on; how many were added."""
    sh, queue, count = _shifts(L), [e], 0
    while queue:
        e = queue.pop()
        have.add(e)
        count += 1
        for t in list(todo):
            for i, j in sh:
                a, b = t << i, e << j
                x, s = a - b, 1
                if not x or normal(x, L) not in have:
                    x, s = a + b, -1
                    if not x or normal(x, L) not in have:
                        continue
                if steps is not None:
                    steps.append((x, b, s))
                todo.discard(t)
                queue.append(t)
                break
    return count


def _start(targets: set[int], L: int, steps: list | None = None) -> tuple[set[int], set[int]]:
    have, todo = set(), set(targets)
    for i in range(L):
        _join(1 << BITS * i, have, todo, L, steps)
    return have, todo


def _sums(have: set[int], L: int) -> set[int]:
    """Every row one addition away from `have`."""
    out, e = set(), sorted(have)
    for i, j in _shifts(L):
        for n, x in enumerate(e):
            for y in e[n:] if i == j else e:
                for v in ((x << i) + (y << j), (x << i) - (y << j)):
                    if v:
                        out.add(normal(v, L))
    return out - have


def _useful(have: set[int], todo: set[int], sums: set[int], L: int) -> list[int]:
    """The members of `sums` that bring a wanted row within one addition."""
    need, sh = set(), _shifts(L)
    for t in todo:
        for e in have:
            for i, j in sh:
                need.add(normal((t << i) + (e << j), L))
                if v := (t << i) - (e << j):
                    need.add(normal(v, L))
    out = need & sums
    for i, j in sh[1:]:  # a helper and its own delayed copy
        for h in sums:
            if normal((h << i) + (h << j), L) in todo or normal((h << i) - (h << j), L) in todo:
                out.add(h)
    return sorted(out)


def _exact(have: set[int], todo: set[int], k: int, L: int, deadline: float, before=frozenset(), last: int = 0) -> list[int] | None:
    """k helpers that complete `todo`, or None when no k helpers do.  Two helpers that could be added in either
    order are tried in increasing order only."""
    if time.time() > deadline:
        raise TimeoutError
    sums = _sums(have, L)
    for h in _useful(have, todo, sums, L) if k == 1 else sorted(sums):
        if h < last and h in before:
            continue
        have2, todo2 = set(have), set(todo)
        _join(h, have2, todo2, L)
        if not todo2:
            return [h]
        if k > 1 and (rest := _exact(have2, todo2, k - 1, L, deadline, sums, h)) is not None:
            return [h, *rest]
    return None


def additions(targets: set[int], helpers: list[int], L: int) -> list[Step]:
    """The additions, in order, that compute every target with the given helpers."""
    raw: list[tuple[int, int, int]] = []
    have, todo = _start(targets, L, raw)
    for h in helpers:
        raw.append(next((x, y, s) for i, j in _shifts(L) for e in have for f in have for s in (1, -1)
                        if (x := e << i) + s * (y := f << j) and normal(x + s * y, L) == h))
        _join(h, have, todo, L, raw)
    assert not todo and len(raw) == len(targets) + len(helpers)
    return [(decode(x, L), decode(y, L), s) for x, y, s in raw]


def prove(targets: set[int], L: int, k: int, seconds: float, part: tuple[int, int] = (0, 1)) -> list[int] | None:
    """Exhaustive: k helpers that suffice, or None = proven impossible (operands at most SHIFT blocks apart).
    part (i, n): only every n-th first helper, so that n processes can share the work.  TimeoutError if unfinished."""
    have, todo = _start(targets, L)
    if not todo or k == 0:
        return [] if not todo else None
    deadline = time.time() + seconds
    if k == 1:
        return _exact(have, todo, 1, L, deadline) if part[0] == 0 else None
    sums = _sums(have, L)
    for h in sorted(sums)[part[0]::part[1]]:
        have2, todo2 = set(have), set(todo)
        _join(h, have2, todo2, L)
        rest = _exact(have2, todo2, k - 1, L, deadline, sums, h) if todo2 else []
        if rest is not None:
            return [h, *rest]
    return None


def search(targets: set[int], L: int, seconds: float, seed: int, limit: int) -> list[int] | None:
    """Fewest helpers found by repeated greedy runs, None if never below `limit`.  Each step takes one of the
    helpers that complete the most wanted rows at once; ties and an occasional second-best choice are random."""
    rng, end, best = np.random.default_rng(seed), time.time() + seconds, None
    base = _start(targets, L)
    while time.time() < end and limit > 0:
        have, todo, helpers = set(base[0]), set(base[1]), []
        while todo and len(helpers) < limit - 1:
            sums = _sums(have, L)
            cand = _useful(have, todo, sums, L) or sorted(sums)
            gain = np.array([_join(h, set(have), set(todo), L) for h in cand]) + rng.gumbel(0, 0.4, len(cand))
            helpers.append(cand[int(np.argmax(gain))])
            _join(helpers[-1], have, todo, L)
        if not todo:
            best, limit = helpers, len(helpers)
    return best


# ------------------------------------------------------------------ additions of an existing graph, and back

def steps_of(b: Built) -> tuple[list[Step], list[Step]]:
    """The (pre, transposed post) additions a graph performs."""
    g, L = b.g, b.L
    pre, _ = _values(b)
    one = [(decode(pre[g.args[n][0]], L), decode(pre[g.args[n][1]], L), g.sign[n])
           for n in g.live(b.Y) if g.op[n] == "add" and not g.post[n]]
    into, post = defaultdict(list), []  # node -> rows of the places that use it
    for j, y in enumerate(b.Y):
        into[y].append(1 << BITS * j)
    for n in reversed(g.live(b.Y)):
        if not g.post[n]:
            continue
        v = into[n][0]
        for w in into[n][1:]:
            post.append((decode(v, L), decode(w, L), 1))
            v += w
        if g.op[n] == "reg":
            into[g.args[n][0]].append(v << BITS * L)
        elif g.op[n] == "add":
            into[g.args[n][0]].append(v)
            into[g.args[n][1]].append(g.sign[n] * v)
    return one, post


def _sum(g: Graph, terms: list[tuple[int, int]]) -> tuple[int, int]:
    """Adds signed nodes [(sign, node)], the earliest first; returns (sign, node)."""
    terms = list(terms)
    late = lambda t: (g.tm[t[1]], g.ta[t[1]], -t[0])
    while len(terms) > 1:
        terms.sort(key=late)
        (s, x), (t, y) = terms[:2]
        terms[:2] = [(s, g.add(x, y)) if s == t else (1, g.add(x, y, -1)) if s > 0 else (1, g.add(y, x, -1))]
    return terms[0]


def _delayed_sum(g: Graph, terms: list[tuple[int, int, int]]) -> tuple[int, int, int]:
    """terms: (delay, sign, node), delays may be negative.  Returns the sum in the same form; terms with the same
    delay are added first and then share their registers."""
    by = defaultdict(list)
    for d, s, n in terms:
        by[d].append((s, n))
    low, acc = min(by), None
    for d in range(max(by), low - 1, -1):
        if acc is not None:
            acc = (acc[0], g.reg(acc[1]))
        if d in by:
            acc = _sum(g, by[d] + ([acc] if acc else []))
    return low, *acc


def rebuild(plan: tuple[str, ...], pre_steps: list[Step], post_steps: list[Step], h: np.ndarray | None = None) -> Built:
    """The structure's multiplications with other pre- and post-networks (h: L taps)."""
    old = _built(plan)
    L = old.L
    h = np.arange(1, L + 1) if h is None else h
    pre, post = _values(old)
    muls = [n for n in old.g.live(old.Y) if old.g.op[n] == "mul"]
    lane = BITS * L

    def split(v: int) -> tuple[int, int, int]:
        """(row, delay, sign) with v = sign * row delayed."""
        e, d = normal(v, L), 0
        while abs(v) != e << d * lane:
            d += 1
        return e, d, 1 if v > 0 else -1

    g = Graph()
    X = [g.input() for _ in range(L)]
    sig = {1 << BITS * i: (0, 1, x) for i, x in enumerate(X)}  # row -> (extra delay, sign, node)
    for x, y, s in pre_steps:
        x, y = encode(x, L), s * encode(y, L)
        terms = []
        for e, d, c in map(split, (x, y)):
            off, sg, n = sig[e]
            terms.append((d - off, c * sg, n))
        # both operands on the later one's time; a delay goes on the operand, before the adder
        low = min(d for d, *_ in terms)
        sg, n = _sum(g, [(c, g.delayed(n, d - low)) for d, c, n in terms])
        e, d, c = split(x + y)
        if e not in sig:
            sig[e] = (d - low, c * sg, n)
    into = defaultdict(list)  # transposed row -> (delay, sign, node) of everything added there
    for m in muls:
        e, d, c = split(pre[old.g.args[m][0]])
        off, sg, n = sig[e]
        if off > d:
            raise NonCausal(f"multiplier {m}")
        row = c * sg * old.g.mul_row[m]
        p = g.mul(g.delayed(n, d - off), float(row @ h), old.g.mul_node_meta[m][1], row)
        e, d, c = split(post[m])
        into[e].append((d, c, p))
    first = {}
    for k, (x, y, s) in enumerate(post_steps):
        first.setdefault(split(encode(x, L) + s * encode(y, L))[0], k)
    for k in range(len(post_steps) - 1, -1, -1):
        x, y, s = post_steps[k]
        x, y = encode(x, L), s * encode(y, L)
        r, dr, cr = split(x + y)
        if first[r] != k or not into[r]:
            continue
        d, c, n = _delayed_sum(g, into[r])
        for e, de, ce in map(split, (x, y)):
            into[e].append((d + de - dr, c * cr * ce, n))
    Y = []
    for j in range(L):
        d, c, n = _delayed_sum(g, into[1 << BITS * j])
        if d < 0:
            raise NonCausal(f"output {j}")
        Y.append(g.delayed(n if c > 0 else g.neg(n), d))
    return Built(g, X, Y, L, L)


# ------------------------------------------------------------------ the experiment

RESULTS = ROOT / "build" / "adder" / "results.json"
REPORT = ROOT / "docs" / "generated" / "adder-search.md"
LEVELS = ("F2", "P2", "F2h")
LIMITS = {4: (18, 22, 4), 8: (70, 79, 6)}  # better = adders <=, adders + registers <, adders on the longest path <=
DEPTH = 3  # most helpers excluded by exhaustion
PARTS = 64  # a three-helper proof is split into this many tasks


def convolves(b: Built, h: np.ndarray) -> bool:
    x = np.random.default_rng(0).integers(-64, 64, 40 * b.L)
    return np.array_equal(run(b, x.astype(float)), np.convolve(x, h)[:len(x)])


def better(L: int, c: dict) -> bool:
    add, total, path = LIMITS[L]
    return c["add"] <= add and c["add"] + c["reg"] < total and c["crit"] <= (1, path) and c["mul"] == 3 ** (L.bit_length() - 1)


def plans(n: int) -> list[tuple[str, ...]]:
    return list(product(LEVELS, repeat=n))


def _name(targets: set[int], L: int) -> str:
    return f"L{L}-" + hashlib.sha256(json.dumps(sorted(targets)).encode()).hexdigest()[:12]


def open_sets(n: int) -> dict[str, set[int]]:
    """The distinct combination sets of all structures with n levels that cannot be reached without helpers."""
    out = {}
    for p in plans(n):
        for rows in bilinear(p):
            T = wanted(rows, 2 ** n)
            if _start(T, 2 ** n)[1]:
                out.setdefault(_name(T, 2 ** n), T)
    return out


def _task(kind: str, T: set[int], L: int, *a):
    t = time.time()
    try:
        r = prove(T, L, a[0], a[2], (a[1], PARTS if a[0] >= DEPTH else 1)) if kind == "prove" else search(T, L, a[1], a[0], 99)
    except TimeoutError:
        r = "timeout"
    return r, time.time() - t


def run_all(file: Path = RESULTS, sizes=(2, 3), seconds: float = 7200, workers: int = 8, greedy: float = 120, seeds: int = 8):
    """Exhaustive proofs up to DEPTH helpers and greedy searches; results already in the file are kept."""
    end = time.time() + seconds
    res = json.loads(file.read_text()) if file.exists() else {}
    jobs = []
    for n in sizes:
        L = 2 ** n
        for name, T in open_sets(n).items():
            jobs += [(k, f"{name}|prove|{k}|{i}", ("prove", T, L, k, i, seconds))
                     for k in range(1, DEPTH + 1) for i in range(PARTS if k == DEPTH else 1)]
            jobs += [(2.5, f"{name}|greedy|{s}", ("greedy", T, L, s, greedy)) for s in range(seeds)]
    jobs = [j for j in sorted(jobs, key=lambda j: j[:2]) if j[1] not in res]
    if not jobs:
        return
    file.parent.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(workers) as ex:
        fut = {ex.submit(_task, *a): key for _, key, a in jobs}
        try:
            for n, f in enumerate(as_completed(fut, timeout=max(1.0, end - time.time())), 1):
                r, sec = f.result()
                if r != "timeout":
                    res[fut[f]] = {"helpers": r, "sec": round(sec, 1)}
                    file.write_text(json.dumps(res, indent=0))
                if n % 32 == 0:
                    print(f"  {n}/{len(jobs)}", flush=True)
        except TimeoutError:
            print("time limit reached", flush=True)
            ex.shutdown(wait=False, cancel_futures=True)
            for p in list(ex._processes.values()):
                p.terminate()


def _side(targets: set[int], L: int, own: int, res: dict) -> tuple[int, list[list[int]]]:
    """(fewest helpers not excluded, the different helper lists found that are no longer than the structure's own)."""
    if not _start(targets, L)[1]:
        return 0, [[]]
    name = _name(targets, L)
    found = {tuple(r["helpers"]) for k, r in res.items() if k.startswith(name) and r["helpers"] is not None}
    low = 1
    while low <= DEPTH and all(f"{name}|prove|{low}|{i}" in res and res[f"{name}|prove|{low}|{i}"]["helpers"] is None
                              for i in range(PARTS if low == DEPTH else 1)):
        low += 1
    return low, [list(h) for h in sorted(found) if len(h) <= own]


def outcome(plan: tuple[str, ...], res: dict) -> dict:
    """Bounds, fewest adders known and the circuit built from them.  Every stored list of additions is tried: one that
    needs a signal before it arrives says nothing about another of the same length.  "late" is the adder count of the
    shortest list that beats the result but cannot be built without more latency, None if there is none."""
    L, h = 2 ** len(plan), np.random.default_rng(1).integers(-256, 256, 2 ** len(plan))
    old = build(list(plan), L, h=h)
    lows, sides = [], []
    for rows, own in zip(bilinear(plan), steps_of(old)):
        T = wanted(rows, L)
        low, lists = _side(T, L, len(own) - len(T), res)
        lows.append(low)
        sides.append([own] + [additions(T, helpers, L) for helpers in lists])
    o, late, best = old.counts(), [], None
    for steps in product(*sides):
        try:
            new = rebuild(plan, *steps, h)
        except NonCausal:
            late.append(sum(map(len, steps)) + o["mul"] - L)
            continue
        assert convolves(new, h), plan
        c = new.counts()
        key = (not better(L, c), c["add"], c["reg"], c["crit"])
        if best is None or key < best[0]:
            best = key, c
    c = best[1]
    late = min((n for n in late if n < c["add"]), default=None)
    return {"bound": sum(bound(plan)), "low": sum(bound(plan)) + sum(lows), "own": o, "late": late,
            "add": c["add"], "reg": c["reg"], "crit": c["crit"], "better": better(L, c)}


def _short(plan: tuple[str, ...]) -> str:
    from search_run import short
    return short(plan)


def three_places(plan: tuple[str, ...]) -> dict:
    """Adders before, after and in the coefficients (every distinct sum of taps once), registers, path; n = 1."""
    b = _built(plan)
    g, c = b.g, b.counts()
    live = g.live(b.Y)
    pre = sum(g.op[n] == "add" and not g.post[n] for n in live)
    coef = {tuple(g.mul_row[n]) for n in live if g.op[n] == "mul"}
    return {"pre": pre, "post": c["add"] - pre, "coef": sum(np.count_nonzero(r) > 1 for r in coef), **c}


def report(res: dict, sizes=(2, 3), sums=(2, 3, 4, 5)) -> str:
    out = ["# Lower bounds and search for the pre- and post-adders", "", "<!-- generated by scripts/adder_search.py report; do not edit by hand -->", "",
           "Every sub-filter has only 1 tap (n = 1), so all adders belong to the pre- and post-networks of the FFA. A structure fixes which combination of the inputs enters each "
           "multiplier and which products form each output. The question is how few two-input adders can compute these combinations when cancellation is allowed (for example, first a+b+c+d, then minus d).", "",
           "- **Bound**: every distinct combination of more than one term needs at least one adder. The post-network is counted in the same way after transposition, plus (multipliers − L) [derived].",
           "- **Bound after exhaustion**: the bound raised by the numbers of helper sums that an exhaustive search has excluded. The search covers circuits in which the two operands of an addition differ by at most "
           f"{SHIFT} block. Where it equals the fewest known, that is the minimum within this range. "
           "It covers neither circuits that multiply a signal by 2 before an addition nor circuits in which the first two delay positions both cancel exactly after an addition.",
           "- **Fewest known**: the fewest among the implementations that need no extra output delay. They come from the additions of the structure itself, the exhaustive search and a randomized greedy search. That the greedy search finds nothing does not mean that nothing exists. "
           "A note in parentheses marks another order of additions that needs fewer adders but more delay, because one of its additions uses a signal that has not arrived yet.", ""]
    found = []
    for n in sizes:
        L = 2 ** n
        add, total, path = LIMITS[L]
        rows = [(p, outcome(p, res)) for p in plans(n)]
        found += [(p, r) for p, r in rows if r["better"]]
        out += [f"## L = {L}", "", f"Criteria (fixed before the run): adders ≤ {add}, adders plus registers < {total}, longest path no more than 1 multiplier plus {path} adders, "
                "and an output equal to the integer convolution.", "",
                "| structure | multipliers | bound | bound after exhaustion | fewest known | original adders | registers (rebuilt / original) | adders on the path (rebuilt / original) |",
                "|---|---:|---:|---:|---:|---:|---:|---:|"]
        for p, r in sorted(rows, key=lambda t: (t[1]["add"], t[1]["reg"], t[0])):
            o = r["own"]
            note = f" (an order with {r['late']} adders needs more delay)" if r["late"] else ""
            out.append(f"| {_short(p)}{note} | {o['mul']} | {r['bound']} | {r['low']} | {r['add']} | {o['add']} | {r['reg']} / {o['reg']} | {r['crit'][1]} / {o['crit'][1]} |")
        out.append("")
    out += ["## Conclusion", "", "Structures that meet the criteria: " + ", ".join(f"{_short(p)} ({r['add']} adders, {r['reg']} registers)" for p, r in found) + "."
            if found else "By these criteria, no circuit with fewer adders was found.", "",
            "## Adders in the three places", "", "Coefficients = combinations that have to be computed when the coefficients are programmable, one adder for each distinct one (not needed with fixed coefficients).",
            "*Fewest* is the structure with the fewest adders among those made of F2, P2 and F2h only (at equal counts, the one with fewer registers).", "",
            "| L | structure | multipliers | pre | post | pre + post | coefficients | registers | adders on the path |", "|---:|---|---:|---:|---:|---:|---:|---:|---:|"]
    for n in sums:
        every = {p: three_places(p) for p in plans(n)}
        least = min(every, key=lambda p: (every[p]["add"], every[p]["reg"], every[p]["crit"], p))
        hybrid = ("F2h",) * (n - 1) + ("P2",)
        assert every[("F2",) * n]["add"] == 4 * (3 ** n - 2 ** n) and 6 * every[hybrid]["add"] == 22 * 3 ** n - 21 * 2 ** n
        for name, p in (("iterated FFA (Parker–Parhi)", ("F2",) * n), ("transposed iterated FFA", ("P2",) * n),
                        ("hybrid (Parhi ISCAS 2026)", hybrid), ("fewest", least)):
            c = every[p]
            out.append(f"| {2 ** n} | {name}: {_short(p)} | {c['mul']} | {c['pre']} | {c['post']} | {c['add']} | {c['coef']} | {c['reg']} | {c['crit'][1]} |")
        out.append(f"| {2 ** n} | iterated fast convolution (formula of Parhi SPM 2026) | {3 ** n} | | | {5 * 3 ** n - 6 * 2 ** n + 1} | | {2 ** n - 1} | |")
    c = build(["F2h", "F2h", "P2", "P2"], 144).counts()
    out += ["", "Iterated short convolution (Cheng & Parhi, TCAS-I 2004) arranges the multiplications differently and needs fewer multipliers. Its Table I lists only totals that include the sub-filters, "
            f"so the comparison uses the same specification: L = 16 with 144 taps takes 576 multipliers, 926 adders and 591 delays; F2h²∘P2² takes {c['mul']} multipliers, "
            f"{c['add']} adders and {c['reg']} delays."]
    sec = sum(r["sec"] for r in res.values())
    out += ["", f"The search and the exhaustion took {sec / 3600:.1f} hours of compute time (summed over all processes)."]
    return "\n".join(out) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=("run", "report"))
    ap.add_argument("--seconds", type=float, default=7200)
    a = ap.parse_args()
    if a.command == "run":
        run_all(seconds=a.seconds)
    else:
        REPORT.write_text(report(json.loads(RESULTS.read_text())))


if __name__ == "__main__":
    main()
