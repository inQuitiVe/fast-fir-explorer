#!/usr/bin/env python3
"""Check the FIR / Fast-FIR structure models and the derived count formulas.

Run from the repo root:   uv run --with numpy python scripts/check_ffa.py

A. every structure == direct convolution on random input (float64),
B. graph counts == closed-form formulas (docs/method.md) over a grid of N,
C. cross-check against the numbers printed on the FIR architecture slides (NTU; not in this repository),
D. write the comparison table used in the study to docs/generated/count-table.md,
E. coefficient-symmetry property,
F. hybrid levels (F2h, F3h; Parhi, ISCAS 2026): equivalence, no dead hardware in the other
   plans, reproduction of the paper's Table I, and docs/generated/hybrid-table.md.

Exits non-zero if A, B, E or F fails.  C reports agreement / disagreement and never fails.
"""
from __future__ import annotations

import itertools
import sys
from math import prod
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ffa_model import (P2_SLIDE, P4_SLIDE, Graph, build, closed_form, greedy_share,  # noqa: E402
                       kron_mat, level, run)

ROOT = Path(__file__).resolve().parent.parent

PLANS = [
    [], ["T2"], ["T3"], ["T4"],
    ["F2"], ["F2r"], ["F3"], ["P2"], ["P3"],
    ["F2", "F2"], ["P2", "P2"], ["P4slide"], ["P4slide+share"], ["Pflat2x2"], ["Pshare2x2"],
    ["F2", "F3"], ["F3", "F2"], ["P2", "P3"], ["P3", "P2"],
    ["F2", "F2", "F3"], ["P2", "P2", "P3"], ["Pflat2x2x3"],
    ["F2", "F2", "F2"], ["F2", "T2"], ["T2", "F2"],
]


def L_of(plan):
    return prod(level(n).L for n in plan) if plan else 1


def name_of(plan, leaf="direct"):
    if not plan:
        return "direct form" if leaf == "direct" else "transposed form"
    return "∘".join(plan)


def check_equivalence(rng) -> int:
    fails = 0
    n_cases = 0
    for leaf in ("direct", "transposed"):
        for plan in PLANS:
            L = L_of(plan)
            for N in (L, 2 * L, 3 * L, 4 * L):
                for _ in range(3):
                    h = rng.standard_normal(N)
                    x = rng.standard_normal(L * 40)
                    y = run(build(plan, N, h, leaf), x)
                    ref = np.convolve(x, h)[: len(y)]
                    err = np.max(np.abs(y - ref)) / max(1.0, np.max(np.abs(ref)))
                    n_cases += 1
                    if err > 1e-12:
                        fails += 1
                        print(f"  FAIL equivalence {name_of(plan, leaf)} N={N} leaf={leaf} rel.err={err:.2e}")
    print(f"A. equivalence with np.convolve: {n_cases - fails}/{n_cases} cases pass")
    return fails


def check_formulas() -> int:
    fails = 0
    n_cases = 0
    n_bound = 0
    for leaf in ("direct", "transposed"):
        for plan in PLANS:
            L = L_of(plan)
            for N in [L * k for k in range(1, 9)]:
                cf = closed_form(plan, N, leaf)
                if cf is None:
                    continue
                c = build(plan, N, leaf=leaf).g.counts()
                n_cases += 1
                ok = c["mul"] == cf["mul"] and c["add"] == cf["add"] and c["neg"] == 0
                if cf["reg_is_bound"]:
                    ok = ok and c["reg"] <= cf["reg"]
                    n_bound += 1
                else:
                    ok = ok and c["reg"] == cf["reg"]
                if not ok:
                    fails += 1
                    print(f"  FAIL formula {name_of(plan, leaf)} N={N}: graph={c} formula={cf}")
    print(f"B. closed-form counts == graph counts: {n_cases - fails}/{n_cases} cases pass "
          f"({n_bound} with the register formula as an upper bound)")
    return fails


def slide_crosscheck() -> None:
    print("C. cross-check against the slides (N = L, 1-tap sub-filters, as on the slides)")
    rows = [
        # page, structure, plan, slide M, slide A, slide critical path (mul, add)
        ("p.31", "original 2-parallel", ["T2"], 4, 2, (1, 1)),
        ("p.33", "Fast-2", ["F2"], 3, 5, (1, 3)),
        ("p.34", "Fast-2-reconstruct", ["F2r"], 3, 5, (1, 2)),
        ("p.38", "original 3-parallel", ["T3"], 9, 6, (1, 2)),
        ("p.38", "Fast-3", ["F3"], 6, 13, (1, 4)),
        ("p.39", "original 4-parallel", ["T4"], 16, 12, (1, 3)),
        ("p.39", "Fast-4 (Fast-2 cascaded)", ["F2", "F2"], 9, 23, (1, 6)),
    ]
    print("   | page | structure | slide M / A / path | model M / A / path | agree |")
    for page, what, plan, sm, sa, sp in rows:
        c = build(plan, L_of(plan)).g.counts()
        agree = "yes" if (c["mul"], c["add"], c["crit"]) == (sm, sa, sp) else \
            ("M,path yes; A no" if (c["mul"], c["crit"]) == (sm, sp) else "NO")
        print(f"   | {page} | {what} | {sm} / {sa} / {sp} | {c['mul']} / {c['add']} / {c['crit']} | {agree} |")

    print("   p.42: 2^x 3^y-parallel, 2^x 3^y-tap: typical 4^x 9^y, FFA 3^x 6^y multipliers")
    for x, y in [(1, 0), (2, 0), (3, 0), (0, 1), (1, 1), (2, 1), (0, 2)]:
        plan_ffa = ["F2"] * x + ["F3"] * y
        L = 2 ** x * 3 ** y
        m_ffa = build(plan_ffa, L).g.counts()["mul"]
        m_trad = build([f"T{L}"], L).g.counts()["mul"]
        ok = m_ffa == 3 ** x * 6 ** y and m_trad == 4 ** x * 9 ** y
        print(f"     x={x} y={y}: model FFA {m_ffa}, typical {m_trad} -> {'agree' if ok else 'DISAGREE'}")

    k = kron_mat(P2_SLIDE, P2_SLIDE)
    as_set = lambda m: sorted(map(tuple, np.hstack([m.A, m.B, m.C]).tolist()))  # noqa: E731
    print(f"   p.53: slide 'Cascaded Fast-4' matrices == kron_mat(P2, P2) up to row order: "
          f"{as_set(k) == as_set(P4_SLIDE)}")

    H59 = [[1, 0, 0, 0], [0, 1, 0, 0], [1, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1],
           [0, 0, 1, 1], [1, 0, 1, 0], [0, 1, 0, 1], [1, 1, 1, 1]]
    g = Graph()
    cols = {j: [g.input()] for j in range(4)}
    rows = [{j: v for j, v in enumerate(r) if v} for r in H59]
    before = sum(len(r) - 1 for r in rows)
    made = greedy_share(g, rows, cols)
    after = made + sum(len(r) - 1 for r in rows)
    print(f"   p.59: greedy sharing on the Fast-4 H matrix: {before} -> {after} adders (slide: 7 -> 5)")

    print("   p.55: 128-parallel 128-tap (slide: original 16384/16256, Fast-2 12288/28608, "
          "Fast-4 9216/39904, Fast-16 5184/62392)")
    for label, plan in [("original", ["T128"]), ("Fast-2 = F2∘T64", ["F2", "T64"]),
                        ("Fast-4 = F2∘F2∘T32", ["F2", "F2", "T32"]),
                        ("Fast-4 flat (p.53) ∘T32", ["Pflat2x2", "T32"]),
                        ("Fast-16 = F2^4∘T8", ["F2"] * 4 + ["T8"]),
                        ("Fast-16 flat ∘T8", ["Pflat2x2x2x2", "T8"]),
                        ("Fast-16 flat+greedy ∘T8", ["Pshare2x2x2x2", "T8"])]:
        c = build(plan, 128).g.counts()
        print(f"     model {label}: {c['mul']} multipliers / {c['add']} adders")


def check_symmetry(rng) -> int:
    """docs/method.md: for symmetric h with even N, Fast-2's H1 is H0 reversed and
    H0+H1 is itself symmetric."""
    fails = 0
    for N in (4, 6, 8, 16, 34):
        half = rng.standard_normal(N // 2)
        h = np.concatenate([half, half[::-1]])
        h0, h1 = h[0::2], h[1::2]
        ok = np.allclose(h1, h0[::-1]) and np.allclose(h0 + h1, (h0 + h1)[::-1])
        fails += not ok
    print(f"E. symmetric h, even N: H1 = reverse(H0) and H0+H1 symmetric: {'pass' if not fails else 'FAIL'}")
    return fails


# ---- F. hybrid levels

HYBRID_PLANS = [
    ["F2h", "P2"], ["F2h", "F2h", "P2"], ["F2h", "P2", "P2"], ["F2h", "F2h", "P2", "P2"],
    ["F3h", "P2"], ["F2h", "P3"], ["F3h", "P3"], ["F2h", "F3h", "P2"], ["F3h", "F3h", "P2"],
    ["F2h", "F3h", "P3"], ["F2h", "F2"], ["F3h", "F3"], ["F2h", "T2"],
]

# Parhi, "An Iterated Hybrid Fast Parallel FIR Filter", ISCAS 2026 (arXiv:2601.15582), Table I
# and text: 2^n-parallel, n -> (iterated FFA A, D), (hybrid A, D).  Counts at 1-tap sub-filters.
PAPER = {2: ((20, 4), (19, 3)), 3: ((76, 13), (71, 8)), 4: ((260, 40), (241, 21)),
         6: ((2660, 364), (2449, 153)), 8: ((25220, 3280), (23161, 1221))}


def factor23(L):
    f = []
    for p in (2, 3):
        while L % p == 0:
            f.append(p)
            L //= p
    return f if L == 1 else None


def all_plans(L):
    """Every order of the 2/3 factors; each level F, P or (not innermost) hybrid F."""
    out = set()
    for perm in set(itertools.permutations(factor23(L))):
        choices = [[f"F{p}", f"P{p}"] + ([f"F{p}h"] if i < len(perm) - 1 else []) for i, p in enumerate(perm)]
        out.update(itertools.product(*choices))
    return sorted(out)


def check_hybrid(rng) -> tuple[int, str]:
    fails = 0
    n_cases = 0
    for leaf in ("direct", "transposed"):
        for plan in HYBRID_PLANS:
            L = L_of(plan)
            for N in (L, 2 * L, 3 * L):
                h = rng.standard_normal(N)
                x = rng.standard_normal(L * 40)
                y = run(build(plan, N, h, leaf), x)
                ref = np.convolve(x, h)[: len(y)]
                n_cases += 1
                if np.max(np.abs(y - ref)) / max(1.0, np.max(np.abs(ref))) > 1e-12:
                    fails += 1
                    print(f"  FAIL hybrid equivalence {name_of(plan)} N={N} leaf={leaf}")
    dead = 0
    for leaf in ("direct", "transposed"):
        for plan in PLANS:
            L = L_of(plan)
            for N in (L, 3 * L):
                b = build(plan, N, leaf=leaf)
                dead += b.g.counts() != b.counts()
    fails += dead
    print(f"F. hybrid levels: equivalence {n_cases - fails + dead}/{n_cases} cases pass; "
          f"plans of A with unused (dead) nodes: {dead}")

    lines = ["<!-- generated by scripts/check_ffa.py; do not edit by hand -->", "",
             "## Reproducing Parhi (ISCAS 2026), Table I", "",
             "1-tap sub-filters (n = 1), so A and D are pre/post adders and delays only, as in the paper.", "",
             "| L | iterated FFA F2ⁿ (model) | paper | hybrid F2h^(n−1)∘P2 (model) | paper | best plan found by exhaustive search (model, L ≤ 64) |",
             "|---|---|---|---|---|---|"]
    for n, (p_it, p_hy) in PAPER.items():
        L = 2 ** n
        it = build(["F2"] * n, L).counts()
        hy = build(["F2h"] * (n - 1) + ["P2"], L).counts()
        ok = (it["add"], it["reg"]) == p_it and (hy["add"], hy["reg"]) == p_hy
        fails += not ok
        best = ""
        if n <= 6:  # exhaustive over all_plans(L): fewest adders, then fewest registers
            cs = min((lambda c: (c["add"], c["reg"], pl))(build(list(pl), L).counts()) for pl in all_plans(L))
            best = f"{name_of(list(cs[2]))}: {cs[0]} A / {cs[1]} D"
        lines.append(f"| {L} | {it['add']} A / {it['reg']} D | {p_it[0]} / {p_it[1]} | "
                     f"{hy['add']} A / {hy['reg']} D | {p_hy[0]} / {p_hy[1]} | {best} |")
        if not ok:
            print(f"  FAIL paper reproduction at L={L}")
    print(f"F. Parhi ISCAS 2026 Table I reproduced (A and D, iterated and hybrid): "
          f"{'pass' if fails == 0 else 'FAIL'}")

    for N_of, title in ((lambda L: L, "n = 1 (N = L)"), (lambda L: 144, "N = 144")):
        lines += ["", f"## All plans per L, {title}: best of each family and the (A, D) Pareto front", "",
                  "| L | M | best F (A/D, path) | best P (A/D, path) | best with hybrid (A/D, path) | Pareto front (A/D) |",
                  "|---|---|---|---|---|---|"]
        for L in (4, 6, 8, 9, 12, 16, 18, 32):
            N = N_of(L)
            if N % L:
                continue
            rows = []
            for plan in all_plans(L):
                c = build(list(plan), N).counts()
                rows.append((c["add"], c["reg"], plan, c["crit"], c["mul"]))
            rows.sort()

            def fmt(r):
                return f"{name_of(list(r[2]))} {r[0]}/{r[1]}, 1M+{r[3][1]}A"
            fam_f = min(r for r in rows if all(p[0] == "F" and not p.endswith("h") for p in r[2]))
            fam_p = min(r for r in rows if all(p[0] == "P" for p in r[2]))
            fam_h = min(r for r in rows if any(p.endswith("h") for p in r[2]))
            front = []
            for r in rows:
                if not front or r[1] < front[-1][1]:
                    front.append(r)
            lines.append(f"| {L} | {rows[0][4]} | {fmt(fam_f)} | {fmt(fam_p)} | {fmt(fam_h)} | "
                         + "; ".join(f"{name_of(list(r[2]))} {r[0]}/{r[1]}" for r in front) + " |")
    return fails, "\n".join(lines) + "\n"


def write_table(N: int) -> str:
    structures = [
        ([], "direct"), ([], "transposed"),
        (["T2"], "direct"), (["T3"], "direct"), (["T4"], "direct"),
        (["F2"], "direct"), (["F2r"], "direct"), (["P2"], "direct"),
        (["F3"], "direct"), (["P3"], "direct"),
        (["F2", "F2"], "direct"), (["P2", "P2"], "direct"),
        (["P4slide"], "direct"), (["P4slide+share"], "direct"),
        (["F2", "F3"], "direct"), (["P2", "P3"], "direct"),
        (["F2", "F2", "F2"], "direct"),
        (["F2", "F2", "F3"], "direct"), (["P2", "P2", "P3"], "direct"),
        (["F2", "F2", "F2", "F2"], "direct"),
    ]
    out = [f"<!-- generated by scripts/check_ffa.py; do not edit by hand -->",
           f"",
           f"N = {N} taps. M = multipliers, A = two-input adders, D = registers "
           f"(pre = before the multipliers, input word width; post = after, product/accumulator width). "
           f"Path = (multipliers, adders) on the longest un-pipelined combinational path. "
           f"+x bits = worst-case growth of a multiplier's data input from pre-additions; "
           f"+h bits = growth of a pre-summed coefficient. Leaf sub-filters are direct form.",
           f"",
           f"| structure | L | M | A | D (pre+post) | M / sample | A / sample | path | +x bits | +h bits |",
           f"|---|---|---|---|---|---|---|---|---|---|"]
    for plan, leaf in structures:
        L = L_of(plan)
        c = build(plan, N, leaf=leaf).g.counts()
        assert c["neg"] == 0
        out.append(f"| {name_of(plan, leaf)} | {L} | {c['mul']} | {c['add']} | {c['reg']} "
                   f"({c['reg_pre']}+{c['reg_post']}) | {c['mul'] / L:.2f} | {c['add'] / L:.2f} | "
                   f"{c['crit'][0]}M+{c['crit'][1]}A | {c['x_bits']} | {c['h_bits']} |")
    return "\n".join(out) + "\n"


def main() -> int:
    rng = np.random.default_rng(20261217)
    fails = check_equivalence(rng)
    fails += check_formulas()
    slide_crosscheck()
    fails += check_symmetry(rng)
    f_fails, hybrid_text = check_hybrid(rng)
    fails += f_fails
    gen = ROOT / "docs" / "generated"
    gen.mkdir(parents=True, exist_ok=True)
    text = "\n".join(write_table(N) for N in (48, 96))
    (gen / "count-table.md").write_text("# Generated count tables\n\n" + text)
    print(f"D. wrote {(gen / 'count-table.md').relative_to(ROOT)}")
    (gen / "hybrid-table.md").write_text("# Generated hybrid tables\n\n" + hybrid_text)
    print(f"F. wrote {(gen / 'hybrid-table.md').relative_to(ROOT)}")
    print("RESULT:", "PASS" if fails == 0 else f"FAIL ({fails})")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
