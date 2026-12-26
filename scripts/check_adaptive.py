#!/usr/bin/env python3
"""Checks for the adaptive behavioural model (research plan P2).

Run:  uv run --with numpy python scripts/check_adaptive.py
      (add --with matplotlib and --figures to also write docs/figures/fig9-*.svg)

Pass criteria were fixed before the first run (F revised 2026-12-17 after review: the first
version tested an idealised "look-ahead" that one multiplier cannot implement).
Substantive checks (could fail if the model were wrong):
  A. kernel (*) vs graph simulation with time-varying taps: max abs diff < 1e-9,
     every structure of check_ffa.PLANS and HYBRID_PLANS, both leaf forms.
  B. constant taps: the kernel summed over ages is the identity, same structures.
  F. coefficient pre-issue, implementable form (one shift per multiplier):
     - "free" (pre-issue only single-age multipliers) makes every traditional T structure exact,
       and does NOT make an FFA structure with mixed-age multipliers exact (its closed-loop
       output differs from the reference by > 1e-6 relative);
     - "dup" (one multiplier copy per age) is exact in closed loop (< 1e-9 relative) and adds
       exactly the number of extra ages over mixed-age multipliers;
     - simulate() refuses D <= max shift (non-causal).
Consistency checks (hold by construction once A and B pass; kept as regression tests):
  C. no structure has "residual" terms (a structural fact: every FFA cancellation happens
     in one level's post-adders before any post-register).
  D. adaptive loop: every "exact" structure gives the reference output to < 1e-9 relative
     (LMS and sign-sign, D in {1, 3}, K in {1, 4}, all phases and a phase subset).
  E. RQ2: option (b) equals option (a) (a telescoping linear identity): exactly 0 for integer
     sign-sign updates, < 1e-9 relative for floating-point LMS.
Section G (step-size sweep to divergence, figure 9) is descriptive only: no pass/fail.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

from adaptive_model import (SYNTH_CH, AdaptCfg, apply_kernel, classify, combined_rows,
                            identity_kernel, kernel, maintained, mul_ages, serdes_like, simulate,
                            structure_kernel)
from check_ffa import HYBRID_PLANS, PLANS, L_of
from ffa_model import build, run_tv

ROOT = Path(__file__).resolve().parent.parent
TOL = 1e-9


def n_for(plan):
    L = L_of(plan)
    return 2 * L if L > 1 else 6


def name(plan, leaf):
    return ("∘".join(plan) or "single-rate") + ("" if leaf == "direct" else " (transposed leaf)")


def sec_ABC(rng):
    fails = 0
    rows = []
    for leaf in ("direct", "transposed"):
        for plan in PLANS + HYBRID_PLANS:
            N = n_for(plan)
            b = build(plan, N, leaf=leaf)
            k = kernel(b)
            B = 30
            x = rng.normal(size=B * b.L)
            H = rng.normal(size=(B + 1, N))
            y1 = run_tv(b, x, H)
            y2 = np.concatenate([apply_kernel(k, x, H, i) for i in range(B)])
            err = float(np.abs(y1 - y2).max())
            c = classify(k)
            if err > TOL:
                fails += 1
                print(f"  FAIL A kernel vs graph {name(plan, leaf)}: {err:.2e}")
            if not c["const_ok"]:
                fails += 1
                print(f"  FAIL B constant taps {name(plan, leaf)}")
            if c["kind"] == "residual":
                fails += 1
                print(f"  FAIL C residual terms {name(plan, leaf)}: {c}")
            rows.append((plan, leaf, b.L, N, c))
    return fails, rows


def sec_D(rng, rows):
    fails = 0
    runs = 0
    exact = [(p, lf) for p, lf, L, N, c in rows if c["kind"] == "exact" and L > 1]
    for plan, leaf in exact:
        N = n_for(plan)
        b, k = structure_kernel(plan, N, leaf)
        L = b.L
        ref = identity_kernel(L, N)
        x, d = serdes_like(L * 120, SYNTH_CH, 25.0, cursor=min(3, N - 1), seed=int(rng.integers(1e9)))
        for alg, mu in (("lms", 2e-3), ("ss", 2.0 ** -10)):
            for D in (1, 3):
                for K in (1, 4):
                    for phases in (None, tuple(range(0, L, 2)) if L > 1 else None):
                        cfg = AdaptCfg(mu=mu, alg=alg, D=D, K=K, phases=phases)
                        y, _, _ = simulate(k, x, d, cfg)
                        yr, _, _ = simulate(ref, x, d, cfg)
                        rel = float(np.abs(y - yr).max() / max(1e-12, np.abs(yr).max()))
                        runs += 1
                        if rel > TOL:
                            fails += 1
                            print(f"  FAIL D {name(plan, leaf)} {alg} D={D} K={K} phases={phases}: {rel:.2e}")
    return fails, runs, len(exact)


def sec_E(rng):
    fails = 0
    out = []
    for plan in (["F2", "F2"], ["P2", "P2"], ["F2h", "F2h", "P2"], ["F3h", "P2"], ["F2", "F3"]):
        N = n_for(plan)
        b, k = structure_kernel(plan, N)
        R = combined_rows(b)
        x, d = serdes_like(b.L * 300, SYNTH_CH, 25.0, cursor=3, seed=int(rng.integers(1e9)))
        # integer sign-sign: taps in LSB units, step 1 LSB per sign product
        _, _, H = simulate(k, x, d * 256, AdaptCfg(mu=1.0, alg="ss", D=2))
        assert np.all(H == np.round(H))
        m_int = maintained(R, H)
        # floating-point LMS
        _, _, Hf = simulate(k, x, d, AdaptCfg(mu=2e-3, alg="lms", D=2))
        m_f = maintained(R, Hf)
        rel_f = m_f["max_diff"] / max(1e-12, m_f["max_abs_G"])
        if m_int["max_diff"] != 0.0 or rel_f > TOL:
            fails += 1
            print(f"  FAIL E {name(plan, 'direct')}: int diff {m_int['max_diff']}, float rel {rel_f:.2e}")
        grow = np.log2(m_int["max_abs_G"] / m_int["max_abs_h"])
        out.append((plan, b.L, N, m_int["M"], b.counts()["h_bits"], grow))
    return fails, out


def sec_F(rng):
    fails = 0
    # traditional: "free" pre-issue is enough
    for plan in (["T2"], ["T3"], ["T4"], ["T2", "T2"]):
        c = classify(structure_kernel(plan, n_for(plan), preissue="free")[1])
        if c["kind"] != "exact":
            fails += 1
            print(f"  FAIL F free pre-issue of {name(plan, 'direct')} is {c['kind']}")
    for plan in (["F2"], ["F3"], ["F2", "F2"], ["F2h", "F2h", "P2"], ["F3h", "P2"]):
        N = n_for(plan)
        b, k0 = structure_kernel(plan, N)
        mixed = sum(len(v) - 1 for v in mul_ages(b).values())
        L = b.L
        ref = identity_kernel(L, N)
        x, d = serdes_like(L * 120, SYNTH_CH, 25.0, cursor=3, seed=int(rng.integers(1e9)))
        out = {}
        for mode in ("free", "dup"):
            k = kernel(b, preissue=mode)
            D = k.max_shift + 1
            y, _, _ = simulate(k, x, d, AdaptCfg(mu=2e-3, alg="lms", D=D))
            yr, _, _ = simulate(ref, x, d, AdaptCfg(mu=2e-3, alg="lms", D=D))
            out[mode] = (float(np.abs(y - yr).max() / np.abs(yr).max()), k)
        ok = (mixed > 0 and out["free"][0] > 1e-6 and out["dup"][0] < TOL
              and out["dup"][1].extra_muls == mixed)
        try:
            kd = out["dup"][1]
            simulate(kd, x, d, AdaptCfg(mu=2e-3, alg="lms", D=kd.max_shift), blocks=2)
            ok = False
        except ValueError:
            pass
        if not ok:
            fails += 1
            print(f"  FAIL F {name(plan, 'direct')}: mixed={mixed} free rel={out['free'][0]:.2e} "
                  f"dup rel={out['dup'][0]:.2e} extra={out['dup'][1].extra_muls}")
    return fails


def age_table(rows) -> str:
    out = ["# Coefficient age of L-parallel structures under adaptation (generated)", "",
           "Generated by `scripts/check_adaptive.py`; do not edit by hand. N = 2L (6 for single-rate).",
           "kind: exact = every product reaches the output in the block it is formed; stale = some",
           "(output phase, tap) pairs use taps `age` blocks old; residual = terms that cancel only",
           "for constant taps (none found).  stale % = share of (output phase, tap) pairs with age > 0.",
           "", "| structure | L | N | kind | max age | stale % |", "|---|---:|---:|---|---:|---:|"]
    for plan, leaf, L, N, c in rows:
        out.append(f"| {name(plan, leaf)} | {L} | {N} | {c['kind']} | {c['max_age']} "
                   f"| {100 * c['stale_frac']:.0f} |")
    return "\n".join(out) + "\n"


def big_table() -> str:
    """L = 16 and 64 structures at N = L (not the SerDes spec point, where N < L)."""
    out = ["", "## L = 16 and 64 at N = L", "",
           "Not the SerDes spec point (N = 32, L = 64 has N < L; see docs/generated/envelope.md).",
           "mixed-age mul: multipliers whose product reaches outputs at more than one age; making",
           "the structure exact by coefficient pre-issue duplicates them (extra multipliers).", "",
           "| structure | L | N | kind | max age | stale % | mul | mixed-age mul |",
           "|---|---:|---:|---|---:|---:|---:|---:|"]
    plans = [["T4", "T4"], ["F2"] * 4, ["P2"] * 4, ["F2h", "F2h", "P2", "P2"], ["F2h", "F2h", "F2h", "P2"],
             ["F2"] * 6, ["P2"] * 6, ["F2h"] * 3 + ["P2"] * 3]
    for plan in plans:
        L = L_of(plan)
        b, k = structure_kernel(plan, L)
        c = classify(k)
        mixed = sum(len(v) - 1 for v in mul_ages(b).values())
        out.append(f"| {name(plan, 'direct')} | {L} | {L} | {c['kind']} | {c['max_age']} "
                   f"| {100 * c['stale_frac']:.0f} | {b.counts()['mul']} | {mixed} |")
    return "\n".join(out) + "\n"


# --------------------------------------------------------------------------- G: figures

MU0 = 4e-4
# D = 8 grid refined after the first run showed a jump from x4 (stable) to x6 (diverged).
MU_GRIDS = {2: (1, 2, 4, 6, 8, 10, 11, 12, 13, 14, 15, 16),
            8: (1, 2, 3, 4, 4.5, 5, 5.25, 5.5, 5.75, 6)}


def sweep(seeds=4, L=16, N=32, nblk=3000):
    """Step-size sweep to divergence (descriptive).  Criteria fixed before the run:
    steady-state MSE = mean of the last 500 blocks, averaged over seeds; a run is diverged if
    that MSE is not finite or > 0 dB; max stable mu = largest grid value with no diverged seed;
    'settled' = blocks 2000-2500 and 2500-3000 differ by < 0.3 dB; 'usable' mu = largest grid
    value whose MSE is within 1 dB of that structure's best."""
    structs = [("reference (direct dot products; = P2⁴)", None), ("F2⁴", ["F2"] * 4),
               ("F2h³∘P2", ["F2h"] * 3 + ["P2"]), ("T4∘T4 (slide form)", ["T4", "T4"])]
    kers = {lab: identity_kernel(L, N) if plan is None else structure_kernel(plan, N)[1]
            for lab, plan in structs}
    res = {}
    with np.errstate(all="ignore"):
        for D in (2, 8):
            for lab, _ in structs:
                for mm in MU_GRIDS[D]:
                    fin, mid, div = [], [], 0
                    for s in range(seeds):
                        x, d = serdes_like(L * nblk, SYNTH_CH, 25.0, cursor=6, seed=1000 + s)
                        _, e, _ = simulate(kers[lab], x, d, AdaptCfg(mu=MU0 * mm, alg="lms", D=D))
                        m = (e.reshape(nblk, L) ** 2).mean(axis=1)
                        f = 10 * np.log10(m[-500:].mean())
                        if not np.isfinite(f) or f > 0:
                            div += 1
                        fin.append(f)
                        mid.append(10 * np.log10(m[-1000:-500].mean()))
                    res[D, lab, mm] = (float(np.mean(fin)), div,
                                       bool(np.all(np.abs(np.array(fin) - np.array(mid)) < 0.3)))
    return structs, res, L, N


def write_figures(path_svg: str, path_md: str):
    import matplotlib
    matplotlib.use("svg")
    import matplotlib.pyplot as plt

    structs, res, L, N = sweep()
    colors = ["#257de0", "#f47230", "#00b894", "#f2a600"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    md = ["# Figure 9 data: LMS step-size sweep to divergence (generated)", "",
          f"L = {L}, N = {N}, synthetic PAM-4 channel `SYNTH_CH` (not measured), SNR 25 dB, training",
          f"mode, 4 seeds, 3000 blocks.  The D = 8 grid was refined after a first run (see code).  mu = {MU0:g} x multiple.  Steady-state MSE = last 500 blocks.",
          "diverged = MSE not finite or > 0 dB.  settled = last two 500-block windows within 0.3 dB.", "",
          "| D | structure | max stable mu multiple | usable mu (within 1 dB of best) | best MSE (dB) "
          "| at mu multiple | settled at best |",
          "|---:|---|---:|---:|---:|---:|---|"]
    for ax, D in zip(axes, (2, 8)):
        for col, (lab, _) in zip(colors, structs):
            grid = MU_GRIDS[D]
            ys = [min(res[D, lab, mm][0], 10.0) if np.isfinite(res[D, lab, mm][0]) else 10.0
                  for mm in grid]
            ax.plot(grid, ys, color=col, lw=2, marker="o", ms=4, label=lab)
            stable = [mm for mm in grid if res[D, lab, mm][1] == 0]
            ok = [(res[D, lab, mm][0], mm) for mm in stable]
            best, at = min(ok) if ok else (float("nan"), 0)
            usable = max((mm for mm in stable if res[D, lab, mm][0] <= best + 1), default="-")
            md.append(f"| {D} | {lab} | {max(stable) if stable else '-'} | {usable} | {best:.2f} | {at} "
                      f"| {res[D, lab, at][2] if ok else '-'} |")
        ax.set_title(f"LMS, adaptation delay D = {D} blocks", fontsize=10)
        ax.set_xlabel(f"step size (x {MU0:g})")
        ax.grid(True, color="#e6e6e6", lw=0.8)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axes[0].set_ylabel("steady-state MSE (dB), clipped at +10")
    axes[0].legend(frameon=False, fontsize=8, title="F2⁴ and T4∘T4 overlap (both 47% stale)",
                   title_fontsize=8)
    fig.tight_layout()
    fig.savefig(path_svg)
    with open(path_md, "w") as f:
        f.write("\n".join(md) + "\n")


def main() -> int:
    rng = np.random.default_rng(20261217)
    t0 = time.time()
    fails = 0
    f, rows = sec_ABC(rng)
    fails += f
    print(f"A/B/C. kernel vs graph, constant-tap identity, no residual terms: "
          f"{len(rows)} structures, {'pass' if f == 0 else 'FAIL'}")
    f, runs, nex = sec_D(rng, rows)
    fails += f
    print(f"D. exact structures reproduce the reference adaptive output: {nex} structures, {runs} runs, "
          f"{'pass' if f == 0 else 'FAIL'}")
    f, out = sec_E(rng)
    fails += f
    print(f"E. RQ2 (b) maintained combined taps == (a) recomputed: {'pass' if f == 0 else 'FAIL'}")
    for plan, L, N, M, hb, grow in out:
        print(f"     {'∘'.join(plan):14s} L={L:2d} N={N:2d} M={M:3d} combined taps; h_bits bound {hb}, "
              f"observed growth {grow:.2f} bits")
    f = sec_F(rng)
    fails += f
    print(f"F. pre-issue: free fixes T, not FFA; dup fixes FFA at +1 multiplier per extra age: "
          f"{'pass' if f == 0 else 'FAIL'}")
    with open(ROOT / "docs/generated/adaptive-age-table.md", "w") as fh:
        fh.write(age_table(rows) + big_table())
    print("C. wrote docs/generated/adaptive-age-table.md")
    if "--figures" in sys.argv:
        write_figures(str(ROOT / "docs/figures/fig9-step-size-sweep.svg"),
                      str(ROOT / "docs/figures/fig9-step-size-sweep.md"))
        print("G. wrote docs/figures/fig9-step-size-sweep.svg and .md")
    print(f"RESULT: {'PASS' if fails == 0 else f'FAIL ({fails})'}  ({time.time() - t0:.0f} s)")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
