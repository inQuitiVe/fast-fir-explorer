#!/usr/bin/env python3
"""P3: area and energy proxies for the adaptive L-parallel FFE (design locked
before any result was seen; see docs/method.md).

Run:  uv run --with numpy python scripts/cost_model.py     -> docs/generated/cost-model.md
      FFE_BH=8 uv run --with numpy python scripts/cost_model.py  -> docs/generated/cost-model-bh8.md

Area: the first-order model of envelope.py (unchanged).
Energy: every structure is simulated as an integer circuit on realistic data (PAM-4 through
the synthetic channel, 7-bit ADC, 9-bit quantised Wiener taps); each node is a two's-complement
word of its worst-case width and its toggles are popcount(v[k] ^ v[k-1]).  Weights per node
(toggle-equivalents, [UNVERIFIED] modelling assumption; P4 converts to pJ):
  adder        toggles(out)
  register     toggles(out) + CLK * width            (every block)
  multiplier   toggles(x) * w_h + toggles(h) * w_x + toggles(out)
No glitches (this favours the deeper FFA adder trees; P4 must correct it).

Checks that must pass before any number is reported (the script stops otherwise):
  - every structure's integer output equals the integer direct convolution exactly;
  - every node value fits its worst-case width.
"""
from __future__ import annotations

from math import ceil, log2
from pathlib import Path

import numpy as np

from adaptive_model import SYNTH_CH, serdes_like
from envelope import (BACC, BE, BH, BX, UPDATES, clog2, direct_cost, node_widths,
                      structure_cost, update_cost)
from fd_model import FD, GUARD as FGUARD, fd_areas
from ffa_model import Built, Graph, build, sum_terms

ROOT = Path(__file__).resolve().parent.parent
CLK = 0.25  # clock energy per flip-flop bit per active cycle, in toggle-equivalents [assumption]
GUARD = BACC - BH  # accumulator guard bits below the coefficient LSB
NBLK = 600  # blocks simulated for activity
MU_LMS = 4e-4  # step sizes from the P2 sweep (fig 9: best MSE at x1)
MU_SS = 2.0 ** -11


# ----------------------------------------------------------------------------- data and taps

def make_data(N: int, L: int, seed: int = 7, ch: np.ndarray = SYNTH_CH):
    """Quantised input and the N-tap Wiener equaliser at its best decision delay."""
    nsym = L * NBLK
    best = None
    for cur in range(N):
        x, d = serdes_like(nsym, ch, 25.0, cursor=cur, seed=seed)
        A = np.stack([np.concatenate((np.zeros(i), x[: nsym - i])) for i in range(N)], 1)
        h, *_ = np.linalg.lstsq(A, d, rcond=None)
        mse = np.mean((d - A @ h) ** 2)
        if best is None or mse < best[0]:
            best = (mse, cur, x, d, h)
    mse, cur, x, d, h = best
    sx = 63 / np.percentile(np.abs(x), 99.9)
    xq = np.clip(np.rint(x * sx), -64, 63).astype(np.int64)
    hmax = (1 << (BH - 1)) - 1
    sh = hmax / np.max(np.abs(h))
    hq = np.clip(np.rint(h * sh), -hmax - 1, hmax).astype(np.int64)
    return xq, d, hq, sx, sh, cur, 10 * np.log10(mse)


# ----------------------------------------------------------------------------- circuits

def build_direct(h: np.ndarray, L: int) -> Built:
    """L dot products of N taps on one shared input delay line."""
    N = len(h)
    g = Graph()
    X = [g.input() for _ in range(L)]
    E = np.eye(N, dtype=np.int64)
    Y = []
    for j in range(L):
        terms = []
        for i in range(N):
            idx = j - i
            src = g.delayed(X[idx % L], -(idx // L))
            terms.append((1, g.mul(src, float(h[i]), 1, E[i])))
        Y.append(sum_terms(g, terms))
    return Built(g, X, Y, L, N)


def toggles(v: np.ndarray, w: int) -> np.ndarray:
    m = np.int64((1 << w) - 1)
    u = v & m
    return np.bitwise_count(u[1:] ^ u[:-1])


def model_toggles(b: Built, active: np.ndarray, x: np.ndarray, first: int, last: int):
    """Integer model of every live node, bit by bit: ({node: transitions of each bit into blocks
    first..last-1}, {node: value of each bit in block first-1})."""
    g, L = b.g, b.L
    width = node_widths(b, active)[2]
    val = g.simulate([x[j::L][:last].astype(float) for j in range(L)])
    tog, start = {}, {}
    for n, w in width.items():
        bits = (np.rint(val[n]).astype(np.int64)[first - 1:, None] >> np.arange(w)) & 1
        tog[n], start[n] = (bits[1:] ^ bits[:-1]).sum(0), bits[0]
    return tog, start


def circuit_energy(b: Built, active: np.ndarray, x: np.ndarray):
    """Integer simulation; returns (y, energy per block by class, per-mul info, max |v| check)."""
    g = b.g
    zero, live, width, mulw = node_widths(b, active)
    L = b.L
    K = len(x) // L
    val = g.simulate([x[j::L][:K].astype(float) for j in range(L)])
    E = {"mul": 0.0, "add": 0.0, "reg": 0.0}
    fit = True
    vi = {}
    for n, o in enumerate(g.op):
        if not live[n] or o == "in":
            if live[n]:
                vi[n] = np.rint(val[n]).astype(np.int64)
            continue
        v = np.rint(val[n]).astype(np.int64)
        assert np.array_equal(v, val[n]), "non-integer node value"
        vi[n] = v
        w = width[n]
        if v.min() < -(1 << (w - 1)) or v.max() >= (1 << (w - 1)):
            fit = False
        t = toggles(v, w).mean()
        if o == "add":
            a, c = g.args[n]
            if not (zero[a] or zero[c]):
                E["add"] += t
        elif o == "reg":
            E["reg"] += t + CLK * w
        elif o == "mul":
            wx, wh, _ = mulw[n]
            a = g.args[n][0]
            tx = toggles(vi[a], width[a]).mean() if a in vi else 0.0
            E["mul"] += tx * wh + t
    y = np.empty(K * L, dtype=np.int64)
    for j in range(L):
        y[j::L] = np.rint(val[b.Y[j]]).astype(np.int64)
    rows = {m: g.mul_row[m][active] for m in mulw}
    return y, E, rows, mulw, fit


# ----------------------------------------------------------------------------- update path

def update_energy(xq, d, hq, sx, sh, L, alg, P, K, rows_by_struct):
    """Integer steady-state adaptation (direct filter computes e; all structures see the same
    tap sequence).  Returns gradient energy, and per structure: accumulator + combine energy and
    the coefficient-operand toggles of every filter multiplier (all per block)."""
    N = len(hq)
    nb = len(xq) // L
    phases = [k * L // P for k in range(P)]
    acc = hq.astype(np.int64) << GUARD
    acc0 = acc.copy()
    xs = np.concatenate((np.zeros(N, np.int64), xq))
    sy = sx * sh
    g_hist, acc_hist = [], []
    e_hist, x_hist = [], []
    for blk in range(nb):
        hv = acc >> GUARD
        idx = blk * L + np.array(phases)
        X = np.stack([xs[N + idx - i] for i in range(N)])  # N x P
        y = hv @ X
        ef = d[idx] * sy - y
        if blk % K:
            continue
        if alg == "ss":
            s = np.sign(ef).astype(np.int64)[None, :] * np.sign(X)
            gsum = s.sum(1)
            step = MU_SS * K * sh * (1 << GUARD)
            dacc = np.rint(step * gsum).astype(np.int64)
            e_hist.append(np.sign(ef).astype(np.int64))
            x_hist.append(np.sign(X))
        else:
            if blk == 0:
                e_scale = np.percentile(np.abs(ef), 99.9) + 1e-9  # fixed error scaling [assumption]
            e8 = np.clip(np.rint(ef / e_scale * 127), -128, 127)
            e8 = e8.astype(np.int64)
            prod = e8[None, :] * X
            gsum = prod.sum(1)
            step = MU_LMS * K * (e_scale / 127) / sy * sh * (1 << GUARD)
            dacc = np.rint(step * gsum).astype(np.int64)
            e_hist.append(e8)
            x_hist.append(X)
        acc = np.clip(acc + dacc, -(1 << (BACC - 1)), (1 << (BACC - 1)) - 1)  # saturating
        g_hist.append(gsum)
        acc_hist.append(acc.copy())
    nupd = len(acc_hist)
    A = np.stack(acc_hist)  # updates x N
    eh, xh = np.stack(e_hist), np.stack(x_hist)  # updates x P, updates x N x P
    # gradient energy per update
    if alg == "ss":
        sp = eh[:, None, :] * xh  # sign products (+-1, 0)
        Egrad = sum(toggles(sp[:, i, p], 2).mean() for i in range(N) for p in range(P))
        Egrad += sum(toggles(np.stack(g_hist)[:, i], clog2(P) + 2).mean() for i in range(N))
    else:
        Egrad = 0.0
        for i in range(N):
            for p in range(P):
                pr = eh[:, p] * xh[:, i, p]
                Egrad += toggles(eh[:, p], BE).mean() * BX + toggles(xh[:, i, p], BX).mean() * BE \
                    + toggles(pr, BE + BX - 1).mean()
            terms = [eh[:, p] * xh[:, i, p] for p in range(P)]
            lvl = 0
            while len(terms) > 1:
                lvl += 1
                nxt = [terms[k] + terms[k + 1] for k in range(0, len(terms) - 1, 2)]
                if len(terms) % 2:
                    nxt.append(terms[-1])
                Egrad += sum(toggles(t, BE + BX - 1 + lvl).mean() for t in nxt[: len(terms) // 2])
                terms = nxt
    out = {}
    for name, (rows, is_direct) in rows_by_struct.items():
        Eacc = Ecomb = 0.0
        th = {}
        if is_direct:  # N tap accumulators; multiplier m reads tap argmax(row)
            Eacc = sum(toggles(A[:, i], BACC).mean() + CLK * BACC for i in range(N))
            tt = [toggles(A[:, i] >> GUARD, BH).mean() for i in range(N)]
            th = {m: tt[int(np.argmax(np.abs(r)))] for m, r in rows.items()}
        else:  # option (b): M combined accumulators G = R.acc, updated by R.dacc
            for m, r in rows.items():
                hb = clog2(np.abs(r).sum())
                G = A @ r
                Eacc += toggles(G, BACC + hb).mean() + CLK * (BACC + hb)
                nnz = int(np.count_nonzero(r))
                if nnz > 1:
                    Ecomb += (nnz - 1) * toggles(np.diff(G, prepend=G[:1]), BACC + hb).mean()
                th[m] = toggles(G >> GUARD, BH + hb).mean()
        # th is per update; filter multipliers see a change at most once per update
        out[name] = (Eacc * nupd / nb, Ecomb * nupd / nb, {m: v * nupd / nb for m, v in th.items()})
    dA = np.diff(np.vstack((acc0[None, :], A)), axis=0)
    return Egrad * nupd / nb, out, dA, nupd / nb


# ----------------------------------------------------------------------------- FD (area only)

# ----------------------------------------------------------------------------- driver

def run_point(N: int, L: int, plans: list[list[str]], seed: int = 7, dense: bool = False):
    xq, d, hq, sx, sh, cur, mse_db = make_data(N, L, seed)
    if dense:  # sensitivity: every tap active, uniform 9-bit (not an equaliser)
        hq = np.random.default_rng(seed).integers(-(1 << (BH - 1)) + 1, 1 << (BH - 1), N).astype(np.int64)
    Np = int(ceil(N / L)) * L
    ref = build_direct(hq, L)
    yref, Eref, rows_ref, mulw_ref, fit = circuit_energy(ref, np.ones(N, bool), xq)
    conv = np.convolve(xq, hq)[: len(yref)]
    assert np.array_equal(yref, conv), "direct circuit != convolution"
    assert fit, "direct: node outside its width"
    res = [("direct (L dot products)", Eref, rows_ref, mulw_ref, direct_cost(N, L))]
    hpad = np.zeros(Np, np.int64)
    hpad[:N] = hq
    act = np.zeros(Np, bool)
    act[:N] = True
    for plan in plans:
        b = build(plan, Np, h=hpad)
        y, E, rows, mulw, fit = circuit_energy(b, act, xq)
        name = "∘".join(plan)
        assert np.array_equal(y, yref), f"{name}: output != direct"
        assert fit, f"{name}: node outside its width"
        res.append((name, E, rows, mulw, structure_cost(plan, N, L)))
    return res, (xq, d, hq, sx, sh, cur, mse_db)


def tune_fd(xq, d, hq, sx, sh, L, tol_db=0.1):
    """Smallest (gf, bw, wy), in that order, with output MSE at most tol_db worse than the integer
    direct filter (locked criterion).  Also returns the exactness check of the FD model."""
    nb = len(xq) // L
    yref = np.convolve(xq, hq)[: nb * L].astype(float)
    dsy = d[: nb * L] * sx * sh
    m0 = np.mean((dsy[L:] - yref[L:]) ** 2)
    fdw = FD(xq, hq, L, False, 6)
    yw, _ = fdw.filt(16, 99)
    rel = np.linalg.norm(yw - yref) / np.linalg.norm(yref)

    def deg(gf, bw, wy):
        y, _ = FD(xq, hq, L, False, gf).filt(bw, wy)
        return 10 * np.log10(np.mean((dsy[L:] - y[L:]) ** 2) / m0)

    gf = next(g for g in range(0, 7) if deg(g, 16, 99) <= tol_db)
    bw = next(b for b in range(6, 24) if deg(gf, b, 99) <= tol_db)
    wy = next(w for w in range(6, 60) if deg(gf, bw, w) <= tol_db)
    return gf, bw, wy, rel, deg(gf, bw, wy), dsy


def fmt(v):
    return f"{v:,.0f}"


def main() -> None:
    plans64 = [["P2"] * 6, ["P2"] * 5 + ["T2"], ["P2"] * 4 + ["T4"], ["F2h"] * 3 + ["P2"] * 3]
    plans32 = [["P2"] * 5, ["P2"] * 4 + ["T2"], ["P2"] * 3 + ["T4"], ["F2h"] * 2 + ["P2"] * 3]
    md = ["# P3 area and energy proxies (generated)", "",
          "Generated by `scripts/cost_model.py`; design locked before any result was seen, see "
          "`docs/method.md`.  Proxies, NOT synthesis or power analysis.", "",
          f"- bx = {BX}, bh = {BH}, be = {BE}, bacc = {BACC}; CLK = {CLK} toggle-eq per FF bit per "
          "active cycle [UNVERIFIED].",
          "- Energy unit: toggle-equivalents; per bit = per block / (2L) (PAM-4).  No glitches.",
          "- Data: PAM-4, synthetic channel `SYNTH_CH`, SNR 25 dB, 7-bit ADC (99.9th pct = full",
          f"  scale), {NBLK} blocks; taps = 9-bit quantised N-tap Wiener solution at the best delay.",
          f"- Steps: LMS {MU_LMS:g}, sign-sign {MU_SS:g} (x K when decimated); update path is "
          "the same for every structure, FFA keeps M combined accumulators (option b).",
          "- Checks passed for every row: integer output == direct convolution; every node fits "
          "its worst-case width.  FD rows: see the FD word-width table at the end.",
          "- FD rows: frozen W for the error; W accumulators bw + 8 bits; real-data FFTs = half a "
          "complex FFT [assumption]; `const twiddles` = 3 adders per real twiddle product.", ""]
    summary, fd_summary, fd_info = [], [], []
    for N, L, plans in ((16, 64, plans64), (32, 64, plans64), (48, 64, plans64),
                        (32, 32, plans32)):
        res, (xq, d, hq, sx, sh, cur, mse_db) = run_point(N, L, plans)
        md += [f"## N = {N}, L = {L}", "",
               f"Wiener MSE {mse_db:.1f} dB (float, before quantisation), decision delay {cur}.", "",
               "Filter datapath energy per block (coefficients frozen):", "",
               "| structure | E mul | E add | E reg | E filter | / direct |",
               "|---|---:|---:|---:|---:|---:|"]
        e0 = sum(res[0][1].values())
        for name, E, *_ in res:
            tot = sum(E.values())
            md.append(f"| {name} | {fmt(E['mul'])} | {fmt(E['add'])} | {fmt(E['reg'])} | "
                      f"{fmt(tot)} | {tot / e0:.2f} |")
        md += ["", "Total with the update path (filter + coefficient-operand toggles + gradient "
               "+ accumulators + combine).  Area = FA + FF (r = 1).  Ratios are structure / direct.",
               "", "| update | structure | area | energy / bit | area ratio | energy ratio |",
               "|---|---|---:|---:|---:|---:|"]
        gf, bw, wy, rel, dg, dsy = tune_fd(xq, d, hq, sx, sh, L)
        assert rel < 1e-3, f"FD model exactness check failed: rel {rel:.1e}"
        fds = {c: FD(xq, hq, L, c, gf) for c in (False, True)}
        fdE = {}
        for c, fd in fds.items():
            _, Ef = fd.filt(bw, wy, energy=True)
            assert Ef["ok"], "FD node outside its width"
            fdE[c] = sum(v for k, v in Ef.items() if k in ("fft_in", "freq_mul", "ifft", "overlap_reg"))
        fd_info.append((N, L, gf, bw, wy, rel, dg))
        rows_by = {name: (rows, k == 0) for k, (name, _, rows, _, _) in enumerate(res)}
        for lab, alg, P, K in UPDATES:
            Pp = L if P is None else P
            Eg, per, dA, frac = update_energy(xq, d, hq, sx, sh, L, alg, Pp, K, rows_by)
            upd_area = update_cost(N, L, alg, Pp, K)
            base = None
            for name, E, rows, mulw, cost in res:
                Eacc, Ecomb, th = per[name]
                Eh = sum(th[m] * mulw[m][0] for m in mulw)
                Etot = sum(E.values()) + Eh + Eg + Eacc + Ecomb
                comb = cost["comb_adders"] * BACC / K
                area = cost["fa_mul"] + cost["fa_add"] + upd_area + comb + cost["ff"] + cost["store_b"]
                if base is None:
                    base = (area, Etot)
                md.append(f"| {lab} | {name} | {fmt(area)} | {Etot / (2 * L):,.1f} | "
                          f"{area / base[0]:.2f} | {Etot / base[1]:.2f} |")
                if name != res[0][0]:
                    summary.append((N, L, lab, name, area / base[0], Etot / base[1]))
            # FD variants: (label, energy, area) for both twiddle implementations
            for c, fd in fds.items():
                tw = "const twiddles" if c else "general twiddles"
                wd = None
                Eu, Ea, th, ok, wd = fd.td_update(dA, bw, frac)
                assert ok, f"FD TD-update node outside its width at N={N} L={L} {lab} {tw}"
                ar = fd_areas(N, L, bw, wy, c, gf, wd)
                acc_ff = ar["acc"]
                td_area = ar["filter"] + acc_ff + upd_area - N * BACC / K + ar["td_fft"] / K + acc_ff / K
                variants = [(f"FD + time-domain gradient, {tw}", fdE[c] + Eg + Eu + Ea + th, td_area)]
                if alg == "lms" and P is None and K == 1:
                    for con in (False, True):
                        Egn, Ean, thn, okn = fd.native_update(dsy, bw, wy, con, dA, frac)
                        assert okn, "FD native-update node outside its width"
                        area_n = ar["filter"] + 2 * acc_ff + ar["native_con" if con else "native_unc"]
                        variants.append((f"FD {'constrained' if con else 'unconstrained'}, {tw}",
                                         fdE[c] + Egn + Ean + thn, area_n))
                for vname, Ev, Av in variants:
                    md.append(f"| {lab} | {vname} | {fmt(Av)} | {Ev / (2 * L):,.1f} | "
                              f"{Av / base[0]:.2f} | {Ev / base[1]:.2f} |")
                    fd_summary.append((N, L, lab, vname, Av / base[0], Ev / base[1]))
        md.append("")
    md += ["## Sensitivity of the filter-datapath energy ratio (added after the first run)", "",
           "The first run showed that the Wiener taps on the short synthetic channel are sparse "
           "(N = 32: 20 of 32 taps quantise to 0), which lowers direct-form activity.  This table "
           "brackets that: two more data seeds, and dense taps (all N taps uniform 9-bit; not an "
           "equaliser, so only the frozen filter is meaningful).", "",
           "| N | L | structure | Wiener seed 7 | Wiener seed 8 | Wiener seed 9 | dense taps |",
           "|---:|---:|---|---:|---:|---:|---:|"]
    for N, L, plans in ((32, 64, plans64), (48, 64, plans64)):
        cols = []
        for seed, dense in ((7, False), (8, False), (9, False), (7, True)):
            res, _ = run_point(N, L, plans, seed, dense)
            e0 = sum(res[0][1].values())
            cols.append([sum(E.values()) / e0 for _, E, *_ in res])
        for k, (name, *_) in enumerate(res):
            if k:
                md.append(f"| {N} | {L} | {name} | " + " | ".join(f"{c[k]:.2f}" for c in cols) + " |")
        md.append(f"| {N} | {L} | zero taps in the Wiener solution (seed 7) | "
                  f"{int((make_data(N, L, 7)[2] == 0).sum())} of {N} | | | |")
    md.append("")
    md += ["## Summary: best FFA structure per point", "",
           "| N | L | update | best by energy | area ratio | energy ratio |", "|---:|---:|---|---|---:|---:|"]
    seen = {}
    for N, L, lab, name, ar, er in summary:
        k = (N, L, lab)
        if k not in seen or er < seen[k][2]:
            seen[k] = (name, ar, er)
    for (N, L, lab), (name, ar, er) in seen.items():
        md.append(f"| {N} | {L} | {lab} | {name} | {ar:.2f} | {er:.2f} |")
    md += ["", "## FD word widths (locked criterion: smallest gf, bw, wy with output MSE within "
           "0.1 dB of the integer direct filter)", "",
           "| N | L | input-FFT fraction bits gf | W bits bw | Y bits wy | MSE loss (dB) | "
           "model check: rel. error at wide widths |", "|---:|---:|---:|---:|---:|---:|---:|"]
    for N, L, gf, bw, wy, rel, dg in fd_info:
        md.append(f"| {N} | {L} | {gf} | {bw} | {wy} | {dg:.3f} | {rel:.1e} |")
    md += ["", "## FFA vs FD per point (locked rule: a side wins only if BOTH its area and energy "
           "ratios are lower; otherwise trade-off)", "",
           "| N | L | update | best FFA (area, energy) | best FD by energy (area, energy) | verdict |",
           "|---:|---:|---|---|---|---|"]
    best_fd = {}
    for N, L, lab, name, ar, er in fd_summary:
        k = (N, L, lab)
        if k not in best_fd or er < best_fd[k][2]:
            best_fd[k] = (name, ar, er)
    for k, (fn, fa, fe) in best_fd.items():
        tn, ta, te = seen[k]
        v = "FD" if (fa < ta and fe < te) else "FFA" if (ta < fa and te < fe) else "trade-off"
        md.append(f"| {k[0]} | {k[1]} | {k[2]} | {tn} ({ta:.2f}, {te:.2f}) | {fn} ({fa:.2f}, "
                  f"{fe:.2f}) | {v} |")
    out = "docs/generated/cost-model.md" if BH == 9 else f"docs/generated/cost-model-bh{BH}.md"
    if BH != 9:
        md.insert(2, f"**Sensitivity run: time-domain tap width bh = {BH} (spec point is 9).**\n")
    (ROOT / out).write_text("\n".join(md) + "\n")
    print("wrote", out)


if __name__ == "__main__":
    main()
