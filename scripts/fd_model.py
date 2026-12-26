#!/usr/bin/env python3
"""Bit-level FD block LMS (overlap-save) for the P3 energy proxy.

Design locked before any FD energy number was seen; see docs/method.md.  Used by cost_model.py; not
run on its own.

Block L, FFT size F = 2L, radix-2 DIT on integers.  Every FFT stage adds one bit (two's
complement, no scaling); twiddles are TW-bit constants; a twiddle product is rounded back
to the stage width.  Only non-trivial twiddles (not 1, -j) are multipliers.  FFTs of real
data are counted as half of the complex F-point FFT (area and energy) [assumption].
"""
from __future__ import annotations

from math import log2

import numpy as np

from envelope import BACC, BE, BH, BX, clog2

TW = 11  # twiddle bits (fixed; independent of the tap width)
TWS = 1 << (TW - 1)  # twiddle scale
WG = 16  # gradient word in the FD-native update path [assumption]
CLK = 0.25
GUARD = BACC - BH


def tog(v: np.ndarray, w: int) -> float:
    """Sum over elements of the mean toggles per block (axis 0 = block)."""
    u = v & np.int64((1 << w) - 1)
    return float(np.bitwise_count(u[1:] ^ u[:-1]).mean(axis=0).sum())


def fits(v: np.ndarray, w: int) -> bool:
    return bool(v.min() >= -(1 << (w - 1)) and v.max() < (1 << (w - 1)))


def bitrev(F: int) -> np.ndarray:
    st = int(log2(F))
    return np.array([int(format(i, f"0{st}b")[::-1], 2) for i in range(F)])


def fft_int(re, im, w_in: int, cplx: bool, const_tw: bool):
    """Forward radix-2 DIT FFT on int64 arrays (blocks x F).
    Returns (re, im, energy per block, output width, fit flag)."""
    B, F = re.shape
    st = int(log2(F))
    r = bitrev(F)
    re, im = re[:, r].copy(), im[:, r].copy()
    c = 1 if cplx else 0
    E, ok = 0.0, True
    for s in range(st):
        m, h = 1 << (s + 1), 1 << s
        wp, wo = w_in + s + c, w_in + s + c + 1
        R, I = re.reshape(B, F // m, m), im.reshape(B, F // m, m)
        ar, ai, br, bi = R[..., :h], I[..., :h], R[..., h:], I[..., h:]
        k = np.arange(h)
        tr, ti = br.copy(), bi.copy()
        if h >= 2:  # k = m/4: multiply by -j
            q = h // 2
            tr[..., q], ti[..., q] = bi[..., q], -br[..., q]
        nt = (k != 0) & ((k != h // 2) if h >= 2 else True)
        if nt.any():
            ang = -2 * np.pi * k[nt] / m
            wr = np.clip(np.rint(np.cos(ang) * TWS), -TWS, TWS - 1).astype(np.int64)
            wi = np.clip(np.rint(np.sin(ang) * TWS), -TWS, TWS - 1).astype(np.int64)
            xr, xi = br[..., nt], bi[..., nt]
            prods = (xr * wr, xi * wi, xr * wi, xi * wr)
            for p, x in zip(prods, (xr, xi, xr, xi)):
                pf = p.reshape(B, -1)
                if const_tw:
                    E += 3 * tog(pf, wp + TW - 1)
                else:
                    E += tog(x.reshape(B, -1), wp) * TW + tog(pf, wp + TW - 1)
            sr, si = prods[0] - prods[1], prods[2] + prods[3]
            E += tog(sr.reshape(B, -1), wp + TW) + tog(si.reshape(B, -1), wp + TW)
            tr[..., nt] = np.rint(sr / TWS).astype(np.int64)
            ti[..., nt] = np.rint(si / TWS).astype(np.int64)
        outs = (ar + tr, ai + ti, ar - tr, ai - ti)
        for o in outs:
            E += tog(o.reshape(B, -1), wo)
            ok &= fits(o, wo)
        re = np.concatenate((outs[0], outs[2]), axis=-1).reshape(B, F)
        im = np.concatenate((outs[1], outs[3]), axis=-1).reshape(B, F)
    return re, im, E, w_in + st + c, ok


def fft_area(F: int, w_in: int, cplx: bool, const_tw: bool) -> float:
    """FA-equivalents, halved for real data."""
    st = int(log2(F))
    c = 1 if cplx else 0
    fa = 0.0
    for s in range(st):
        m, h = 1 << (s + 1), 1 << s
        wp = w_in + s + c
        ntw = h - 1 - (1 if h >= 2 else 0)
        fa += (F // m) * h * 4 * (wp + 1)  # butterfly adders
        cm = 4 * 3 * (wp + TW - 1) if const_tw else 4 * wp * TW
        fa += (F // m) * ntw * (cm + 2 * (wp + TW))
    return fa / 2


def cmul(ar, ai, br, bi):
    return ar * br - ai * bi, ar * bi + ai * br


class FD:
    """FD filter with frozen W (taps h), plus FD-native and TD-gradient update paths."""

    def __init__(self, xq, h, L, const_tw, gf=0):
        """gf: fraction bits appended to the input before the FFT (found by the exactness check)."""
        self.L, self.F, self.const, self.gf = L, 2 * L, const_tw, gf
        self.st = int(log2(self.F))
        nb = len(xq) // L
        blocks = xq[: nb * L].reshape(nb, L)
        prev = np.vstack((np.zeros((1, L), np.int64), blocks[:-1]))
        self.frames = np.hstack((prev, blocks))
        fr = self.frames << gf
        self.Xr, self.Xi, self.EX, self.wX, ok = fft_int(fr, np.zeros_like(fr), BX + gf, False,
                                                         const_tw)
        assert ok, "FD input FFT overflow"
        hp = np.zeros(self.F)
        hp[: len(h)] = h
        self.Wf = np.fft.fft(hp)
        self.nb = nb

    def quant_w(self, bw):
        mx = max(np.abs(self.Wf.real).max(), np.abs(self.Wf.imag).max())
        sW = int(np.ceil(np.log2(mx / ((1 << (bw - 1)) - 1))))
        Wr = np.rint(self.Wf.real / 2.0 ** sW).astype(np.int64)
        Wi = np.rint(self.Wf.imag / 2.0 ** sW).astype(np.int64)
        return Wr, Wi, sW

    def filt(self, bw, wy, energy=False):
        Wr, Wi, sW = self.quant_w(bw)
        Pr, Pi = cmul(self.Xr, self.Xi, Wr[None, :], Wi[None, :])
        wP = self.wX + bw + 1
        sY = max(wP - wy, 0)
        Yr = np.rint(Pr / 2.0 ** sY).astype(np.int64)
        Yi = np.rint(Pi / 2.0 ** sY).astype(np.int64)
        # IFFT(Y) = conj(FFT(conj(Y))) / F; real part only
        yr, _, Ei, wyo, ok = fft_int(Yr, -Yi, min(wy, wP), True, self.const)
        y = yr[:, self.L:] * 2.0 ** (sW + sY - self.gf) / self.F
        if not energy:
            return y.reshape(-1), None
        half = slice(0, self.F // 2)
        Em = 0.0
        for x, w in ((self.Xr, Wr), (self.Xi, Wr), (self.Xr, Wi), (self.Xi, Wi)):
            p = x[:, half] * w[None, half]
            Em += tog(x[:, half], self.wX) * bw + tog(p, self.wX + bw - 1)
        Em += tog(Pr[:, half], wP) + tog(Pi[:, half], wP)
        E = {"fft_in": self.EX / 2, "freq_mul": Em, "ifft": Ei / 2,
             "overlap_reg": tog(self.frames[:, self.L:], BX) + CLK * BX * self.L}
        return y.reshape(-1), dict(E, ok=ok, sW=sW, sY=sY, wyo=wyo)

    # ---- update paths (energy per block); W accumulators bw + GUARD bits
    def _acc_energy(self, dWr, dWi, W0r, W0i, bw, frac):
        """dW: updates x F/2 (accumulator units). frac = updates per block."""
        lo, hi = -(1 << (bw + GUARD - 1)), (1 << (bw + GUARD - 1)) - 1  # saturating accumulators

        def run(w0, dw):
            a = w0[: self.F // 2] << GUARD
            out = np.empty_like(dw)
            for u in range(len(dw)):
                a = np.clip(a + dw[u], lo, hi)
                out[u] = a
            return out

        Ar, Ai = run(W0r, dWr), run(W0i, dWi)
        wa = bw + GUARD
        E = (tog(Ar, wa) + tog(Ai, wa) + 2 * CLK * wa * (self.F // 2)) * frac
        th = 2 * (tog(Ar >> GUARD, bw) + tog(Ai >> GUARD, bw)) * self.wX * frac
        ok = fits(Ar >> GUARD, bw) and fits(Ai >> GUARD, bw)
        return E, th, ok

    def native_update(self, d_sy, bw, wy, constrained, dA, frac):
        """FD-native LMS gradient every block (e from the frozen filter)."""
        y, _ = self.filt(bw, wy)
        e = d_sy[: len(y)] - y
        es = np.percentile(np.abs(e), 99.9) + 1e-9
        e8 = np.clip(np.rint(e / es * 127), -128, 127).astype(np.int64).reshape(self.nb, self.L)
        ef = np.hstack((np.zeros_like(e8), e8))
        Er, Ei, EE, wE, ok = fft_int(ef << self.gf, np.zeros_like(ef), BE + self.gf, False,
                                     self.const)
        half = slice(0, self.F // 2)
        Pr, Pi = cmul(self.Xr, -self.Xi, Er, Ei)  # conj(X) E
        wP = self.wX + wE + 1
        Eg = EE / 2
        for x, w in ((self.Xr, Er), (self.Xi, Ei), (self.Xr, Ei), (self.Xi, Er)):
            Eg += tog(x[:, half], self.wX) * wE + tog(w[:, half], wE) * self.wX \
                + tog(x[:, half] * w[:, half], self.wX + wE - 1)
        Eg += tog(Pr[:, half], wP) + tog(Pi[:, half], wP)
        sG = max(wP - WG, 0)
        Gr = np.rint(Pr / 2.0 ** sG).astype(np.int64)
        Gi = np.rint(Pi / 2.0 ** sG).astype(np.int64)
        if constrained:
            gr, _, E1, w1, ok1 = fft_int(Gr, -Gi, WG, True, self.const)  # IFFT (x F)
            gr = np.rint(gr / 2.0 ** (w1 - WG)).astype(np.int64)
            gr[:, self.L:] = 0
            _, _, E2, _, ok2 = fft_int(gr, np.zeros_like(gr), WG, False, self.const)
            Eg += E1 / 2 + E2 / 2
            ok = ok and ok1 and ok2
        # Accumulator increments: an open-loop integration of the frozen-filter gradient drifts
        # (no feedback), so W follows the closed-loop time-domain full-rate LMS tap sequence dA,
        # which constrained FD LMS reproduces up to quantisation (docs/method.md).
        nu, N = dA.shape
        dh = np.zeros((nu, self.F))
        dh[:, :N] = dA
        _, _, sW = self.quant_w(bw)
        dW = np.fft.fft(dh, axis=1) / 2.0 ** sW
        Wr, Wi, _ = self.quant_w(bw)
        dWr = np.rint(dW.real[:, : self.F // 2]).astype(np.int64)
        dWi = np.rint(dW.imag[:, : self.F // 2]).astype(np.int64)
        Ea, th, oka = self._acc_energy(dWr, dWi, Wr, Wi, bw, frac)
        return Eg, Ea, th, ok and oka

    def td_update(self, dA, bw, frac):
        """W updated by FFT(delta h) from the time-domain gradient (dA: updates x N, acc units)."""
        nu, N = dA.shape
        dh = np.zeros((nu, self.F), np.int64)
        dh[:, :N] = dA
        wd = clog2(np.abs(dA).max() + 1) + 1 + self.gf
        Dr, Di, Ef, _, ok = fft_int(dh << self.gf, np.zeros_like(dh), wd, False, self.const)
        _, _, sW = self.quant_w(bw)
        Wr, Wi, _ = self.quant_w(bw)
        dWr = np.rint(Dr[:, : self.F // 2] / 2.0 ** (sW + self.gf)).astype(np.int64)
        dWi = np.rint(Di[:, : self.F // 2] / 2.0 ** (sW + self.gf)).astype(np.int64)
        Ea, th, oka = self._acc_energy(dWr, dWi, Wr, Wi, bw, frac)
        Eupd = Ef / 2 * frac
        return Eupd, Ea, th, ok and oka, wd


def fd_areas(N, L, bw, wy, const_tw, gf, wd_td=None):
    """First-order FA+FF of the FD filter and of each update path."""
    F, st = 2 * L, int(log2(2 * L))
    wX = BX + gf + st
    wP = wX + bw + 1
    filt = fft_area(F, BX + gf, False, const_tw) + (F // 2) * (4 * wX * bw + 2 * wP) \
        + fft_area(F, min(wy, wP), True, const_tw) + L * BX  # overlap register
    acc = F * (bw + GUARD)  # W accumulator registers (FF) and adders (FA)
    wE = BE + gf + st
    native = fft_area(F, BE + gf, False, const_tw) + (F // 2) * (4 * wX * wE + 2 * (wX + wE + 1))
    constr = native + fft_area(F, WG, True, const_tw) + fft_area(F, WG, False, const_tw)
    td = (fft_area(F, wd_td, False, const_tw) if wd_td else 0.0)
    return {"filter": filt, "acc": acc, "native_unc": native, "native_con": constr, "td_fft": td}
