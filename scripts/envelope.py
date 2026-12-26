#!/usr/bin/env python3
"""Back-of-envelope area at the SerDes spec point, adaptive filter included (docs/method.md).

Run:  uv run --with numpy python scripts/envelope.py      -> docs/generated/envelope.md

This is a FIRST-ORDER count, not a synthesis result.  It exists to test the stop
criterion of the study before P3: does any FFA structure beat the direct L-parallel filter at N <= L once
word lengths, the gradient path and coefficient storage are counted?

Model (every assumption is listed in the generated file):
- Filter: a structure from ffa_model, zero-padded to N' = L (or a multiple of L), with the
  padded taps forced to 0.  Multipliers whose combined coefficient is structurally 0 are removed,
  an adder with one removed input becomes a wire, and nodes that then reach no output are removed.
- Widths: input bx bits, coefficient bh bits.  A pre-adder output carrying a sum of g inputs is
  bx + ceil(log2 g) bits; a multiplier is (bx + x_bits) x (bh + h_bits) with its own x_bits,
  h_bits (sum of t taps -> ceil(log2 t)); a post-adder is as wide as the worst case of the
  products it sums (exact linear combination over (multiplier, age), no cancellation assumed).
- Cost units: FA-equivalents.  Multiplier = wx*wh, adder = its width, register = its width in
  flip-flops (FF) reported separately; "total" uses FF = r * FA with r in {1, 2}.
- Direct baseline: L dot products of N taps on one shared input delay line (N-1 registers);
  each dot product an adder tree.
- Adaptation (the same for every filter structure, because the gradient is over the N taps):
  gradient over P output phases; LMS = N*P multipliers be x bx plus N adder trees; sign-sign =
  N popcount trees of P bits (~P FA each).  Decimated update every K blocks: update arithmetic
  time-multiplexed, cost / K (storage is not divided).
- Coefficient storage and maintenance:
  direct: N tap accumulators of bacc bits.
  FFA (b): M_live combined-coefficient accumulators of bacc + h_bits bits (the N base taps are
  not needed: the gradient does not use h) plus the combined update R.dh: sum(nnz-1) adders of
  bacc bits (no sharing; upper bound), at the update rate (/K).
  FFA (a): N base accumulators + M_live coefficient registers (bh + h_bits) + an always-on
  adder tree sum(nnz-1) of bh + h_bits bits.
"""
from __future__ import annotations

from collections import defaultdict
from math import ceil, log2
from pathlib import Path

import os

import numpy as np

from ffa_model import build

ROOT = Path(__file__).resolve().parent.parent

BX = 7  # input (ADC) bits, spec representative point
BH = int(os.environ.get("FFE_BH", "9"))  # coefficient bits; 9 = spec point, override for sensitivity
BE = 8  # error word [assumption]
BACC = BH + 8  # tap accumulator with 8 guard bits for small step sizes [assumption]


def clog2(v: float) -> int:
    return int(ceil(log2(v))) if v > 1 else 0


def prune(b, active: np.ndarray):
    """Removed-zero structure: returns dict of live nodes and roles."""
    g = b.g
    zero = [False] * len(g.op)
    for n, o in enumerate(g.op):
        if o == "mul":
            zero[n] = not np.any(g.mul_row[n][active])
        elif o == "reg" or o == "neg":
            zero[n] = zero[g.args[n][0]]
        elif o == "add":
            a, c = g.args[n]
            zero[n] = zero[a] and zero[c]
    live = [False] * len(g.op)
    stack = [y for y in b.Y if not zero[y]]
    while stack:
        n = stack.pop()
        if live[n]:
            continue
        live[n] = True
        for a in g.args[n]:
            if not zero[a]:
                stack.append(a)
    return zero, live


def node_widths(b, active: np.ndarray):
    """Worst-case two's-complement width of every live node, after zero pruning.

    Returns (zero, live, width, mulw) with mulw[m] = (x bits, h bits, worst |product| in units
    of one full-scale bx x bh product)."""
    g = b.g
    zero, live = prune(b, active)
    post: list[dict | None] = [None] * len(g.op)
    mulw = {}
    for n, o in enumerate(g.op):
        if not live[n] and o != "mul":
            continue
        if o == "mul" and live[n]:
            row = g.mul_row[n]
            t = int(np.abs(row[active]).sum())
            gain = g.gain[g.args[n][0]]
            mulw[n] = (BX + clog2(gain), BH + clog2(t), gain * t)
            post[n] = {(n, 0): 1.0}
        elif o == "reg" and g.post[n]:
            post[n] = {(m, a + 1): c for (m, a), c in post[g.args[n][0]].items()}
        elif o in ("add", "neg") and g.post[n]:
            acc = defaultdict(float)
            sg = [1.0, float(g.sign[n])] if o == "add" else [-1.0]
            for s_, a in zip(sg, g.args[n]):
                if post[a] is not None and not zero[a]:
                    for k, c in post[a].items():
                        acc[k] += s_ * c
            post[n] = dict(acc)
    width = {}
    for n, o in enumerate(g.op):
        if not live[n]:
            continue
        if g.post[n]:
            bound = sum(abs(c) * mulw[m][2] for (m, _), c in post[n].items() if abs(c) > 1e-12)
            width[n] = BX + BH - 1 + clog2(bound)
        else:
            width[n] = BX + clog2(g.gain[n])
    return zero, live, width, mulw


def structure_cost(plan: list[str], N: int, L: int) -> dict:
    Np = int(ceil(N / L)) * L
    b = build(plan, Np)
    g = b.g
    active = np.zeros(Np, bool)
    active[:N] = True
    zero, live, width, mulw = node_widths(b, active)

    def post_width(n):
        return width[n]

    fa_mul = fa_add = ff = 0
    n_mul = n_add = n_reg = 0
    for n, o in enumerate(g.op):
        if not live[n]:
            continue
        if o == "mul":
            wx, wh, _ = mulw[n]
            fa_mul += wx * wh
            n_mul += 1
        elif o == "add":
            a, c = g.args[n]
            if zero[a] or zero[c]:
                continue  # wire
            n_add += 1
            fa_add += post_width(n) if g.post[n] else BX + clog2(g.gain[n])
        elif o == "reg":
            n_reg += 1
            ff += post_width(n) if g.post[n] else BX + clog2(g.gain[n])
    # coefficient side
    rows = [g.mul_row[m][active] for m in mulw]
    hb = [clog2(np.abs(r).sum()) for r in rows]
    nnz_adders = sum(int(np.count_nonzero(r)) - 1 for r in rows)
    return {"plan": "∘".join(plan), "Np": Np, "mul": n_mul, "add": n_add, "reg": n_reg,
            "fa_mul": fa_mul, "fa_add": fa_add, "ff": ff, "M": len(rows),
            "store_b": sum(BACC + h for h in hb), "comb_adders": nnz_adders,
            "store_a_ff": N * BACC + sum(BH + h for h in hb),
            "tree_a_fa": nnz_adders * (BH + max(hb, default=0))}


def direct_cost(N: int, L: int) -> dict:
    w0 = BX + BH - 1
    fa_add = 0
    k, lvl = N, 0
    while k > 1:  # balanced adder tree of N products per output
        lvl += 1
        fa_add += (k // 2) * (w0 + lvl)
        k = k - k // 2
    return {"plan": "direct (L dot products)", "Np": N, "mul": L * N, "add": L * (N - 1),
            "reg": N - 1, "fa_mul": L * N * BX * BH, "fa_add": L * fa_add, "ff": (N - 1) * BX,
            "M": N, "store_b": N * BACC, "comb_adders": 0, "store_a_ff": N * BACC, "tree_a_fa": 0}


def update_cost(N: int, L: int, alg: str, P: int, K: int) -> float:
    """Gradient + tap-update arithmetic in FA-equivalents per block, time-multiplexed over K."""
    if alg == "lms":
        tree = 0
        k, lvl = P, 0
        while k > 1:
            lvl += 1
            tree += (k // 2) * (BE + BX - 1 + lvl)
            k = k - k // 2
        fa = N * (P * BE * BX + tree)
    else:  # sign-sign: popcount of P bits ~ P full adders
        fa = N * P
    fa += N * BACC  # tap accumulator adders
    return fa / K


UPDATES = [("LMS, all L phases, every block", "lms", None, 1),
           ("LMS, 4 phases, every block", "lms", 4, 1),
           ("sign-sign, all L phases, every block", "ss", None, 1),
           ("sign-sign, 4 phases, every 16th block", "ss", 4, 16)]


def table(N: int, L: int, plans: list[list[str]]) -> list[str]:
    rows = [direct_cost(N, L)] + [structure_cost(p, N, L) for p in plans]
    out = [f"### N = {N}, L = {L}", "",
           "Filter only (FA-equivalents; FF = flip-flop bits):", "",
           "| structure | mul | add | reg | FA mul | FA add | FF |", "|---|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        out.append(f"| {r['plan']} | {r['mul']} | {r['add']} | {r['reg']} | {r['fa_mul']} "
                   f"| {r['fa_add']} | {r['ff']} |")
    out += ["", "Total = filter + coefficient storage/maintenance (option b for FFA) + update "
            "arithmetic; FA + r*FF.  Ratio = structure / direct.", "",
            "| update | r | " + " | ".join(r["plan"] for r in rows) + " | best FFA / direct |",
            "|---|---:|" + "---:|" * (len(rows) + 1)]
    for lab, alg, P, K in UPDATES:
        Pp = L if P is None else P
        upd = update_cost(N, L, alg, Pp, K)
        for rr in (1, 2):
            tots = []
            for r in rows:
                comb = r["comb_adders"] * BACC / K
                fa = r["fa_mul"] + r["fa_add"] + upd + comb
                ffb = r["ff"] + r["store_b"]
                tots.append(fa + rr * ffb)
            best = min(tots[1:])
            out.append(f"| {lab} | {rr} | " + " | ".join(f"{t:,.0f}" for t in tots)
                       + f" | **{best / tots[0]:.2f}** |")
    out.append("")
    return out


def main() -> None:
    plans64 = [["P2"] * 6, ["P2"] * 5 + ["T2"], ["P2"] * 4 + ["T4"], ["P2"] * 3 + ["T8"],
               ["F2h"] * 3 + ["P2"] * 3]
    plans32 = [["P2"] * 5, ["P2"] * 4 + ["T2"], ["P2"] * 3 + ["T4"], ["F2h"] * 2 + ["P2"] * 3]
    md = ["# Back-of-envelope area at the SerDes spec point (generated)", "",
          "Generated by `scripts/envelope.py`; do not edit by hand.  First-order count, NOT synthesis.",
          "", "## Assumptions", "",
          f"- input bx = {BX} bits, coefficient bh = {BH} bits (spec representative point);",
          f"  error be = {BE} bits and tap accumulator bacc = {BACC} bits are assumptions [UNVERIFIED].",
          "- Area proxy: multiplier = product of operand widths in FA; adder = width in FA; register",
          "  = width in FF; total = FA + r*FF for r = 1, 2.  The proxy itself is [UNVERIFIED]; P4",
          "  synthesis is the calibration.",
          "- Padded taps (index >= N) are zero; multipliers with structurally zero coefficients",
          "  and adders fed by them are removed.",
          "- Word growth: worst case per node, no saturation, no per-node trimming.",
          "- No pipeline registers anywhere (same for every structure).",
          "- Update arithmetic over P phases is the same for every structure (gradient over the N",
          "  taps); decimation K divides arithmetic only.  FFA uses option (b): M combined",
          "  accumulators (bacc + h_bits) and sum(nnz-1) combined-update adders (no sharing).",
          "- Option (a) is never cheaper here: it keeps the N base accumulators AND M coefficient",
          "  registers AND an always-on adder tree of the same size.", ""]
    for N, L, plans in ((16, 64, plans64), (32, 64, plans64), (48, 64, plans64),
                        (32, 32, plans32)):
        md += table(N, L, plans)
    (ROOT / "docs/generated/envelope.md").write_text("\n".join(md) + "\n")
    print("wrote docs/generated/envelope.md")


if __name__ == "__main__":
    main()
