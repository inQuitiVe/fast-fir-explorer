#!/usr/bin/env python3
"""Closed-loop integer model of the adaptive equaliser (docs/method.md).

It produces the taps, errors and outputs that the circuit of adapt_circuit.py must reproduce bit for bit, so the
two files share no arithmetic: the output comes from the coefficient-age kernel of adaptive_model, the gradient
from its definition.

Arithmetic.  Each of the N accumulators holds a tap with guard(s) more bits; its reset value carries half a tap
LSB, so the tap, its top 9 bits, is a rounded value at no cost.  The gradient of block k changes the taps of
block k + D.  `step` = log2(tap LSB per gradient LSB).
  LMS        g_i = sum over P phases of x[m-i] e[m], e an 8-bit error; the accumulator adds g_i >> (-step - 8).
  sign-sign  the P sign products (sign = sign bit, 0 counts as +) sum to 2 count - P, always even; the
             accumulator adds count - P/2 and has -step - 1 guard bits.
Training mode: the target signal is known, there is no slicer.  Each run first adapts for SETTLE blocks of other
data from the same channel, so the recorded blocks show the taps wandering as they do in steady state.  With one
update every 16 blocks that takes thousands of blocks."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import NamedTuple

import numpy as np

import adaptive_model
from adaptive_model import SYNTH_CH, AdaptCfg, identity_kernel, serdes_like
from cost_model import make_data
from envelope import BH
from estimator import make_graph
from flow_const import NB, WARM

HEADROOM = 7 / 8  # largest target tap / full scale; keeps the accumulators from overflowing without saturation
SETTLE = 4800  # blocks adapted before the recorded ones
FLOOR_DB = -20.9  # error floor of the dense condition, that of sparse7
STEPS = {"lms": range(-18, -8), "ss": range(-9, 0)}


class Setting(NamedTuple):
    alg: str  # "lms" | "ss"
    P: int  # output phases in the gradient
    K: int  # one update every K blocks
    D: int  # adaptation delay, blocks
    step: int
    ahead: bool = False  # multipliers with a single coefficient age get their taps that many blocks early


@dataclass(frozen=True)
class Trace:
    setting: Setting
    x: np.ndarray  # input samples
    acc: np.ndarray  # (block, tap) accumulator in force
    e: np.ndarray  # (block, phase) error of that block as sent to the circuit
    y: np.ndarray  # (block, output phase)
    mse_db: float  # relative to the target's power, over all blocks after the first NB


class Diverged(Exception):
    """No step size gives a usable loop."""


def guard(s: Setting) -> int:
    return 8 if s.alg == "lms" else -s.step - 1


def phases(L: int, P: int) -> np.ndarray:
    assert L % P == 0, (L, P)
    return np.arange(P) * (L // P)


# ------------------------------------------------------------------ signals

@lru_cache(maxsize=8)
def _signal(N: int, L: int, cond: str):
    """(input, target) of the recorded blocks and of the settling blocks, converged taps, target scale."""
    sparse = cond.startswith("sparse")
    seed = int(cond.removeprefix("sparse" if sparse else "dense"))
    x, d, hq, sx, sh, cursor, _ = make_data(N, L, seed if sparse else 7)
    x2, d2 = serdes_like(L * SETTLE, SYNTH_CH, 25.0, cursor=cursor, seed=5000 + seed)
    x2 = np.clip(np.rint(x2 * sx), -64, 63).astype(np.int64)
    if sparse:
        scale = sx * sh * HEADROOM
        h, want, want2 = np.rint(hq * HEADROOM), d * scale, d2 * scale
    else:  # the taps of estimator.conditions, found by system identification
        full, rng = 1 << (BH - 1), np.random.default_rng(1000 + seed)
        h = np.rint(np.random.default_rng(seed).integers(-full, full, N) * HEADROOM)
        want, want2 = (np.convolve(v, h)[: len(v)] for v in (x, x2))
        scale = float(want.std())
        want, want2 = (v + rng.normal(0, scale * 10 ** (FLOOR_DB / 20), len(v)) for v in (want, want2))
    whole = lambda v: np.rint(v).astype(np.int64)
    return (x, whole(want)), (x2, whole(want2)), whole(h), scale


def signal(N: int, L: int, cond: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Input samples, target signal in output LSBs, and the converged taps."""
    (x, want), _, h, _ = _signal(N, L, cond)
    return x, want, h


@lru_cache(maxsize=None)
def error_shift(N: int, L: int, cond: str) -> int:
    """Bits dropped from the error: four times its rms with the converged taps fits 8 bits."""
    x, want, h = signal(N, L, cond)
    rms = np.std((want - np.convolve(x, h)[: len(x)])[WARM * L:])
    return max(0, int(np.ceil(np.log2(4 * rms / 128))))


def fixed_mse(N: int, L: int, cond: str) -> float:
    x, want, h = signal(N, L, cond)
    scale = _signal(N, L, cond)[3]
    return float(10 * np.log10(np.mean(((want - np.convolve(x, h)[: len(x)])[WARM * L:] / scale) ** 2)))


# ------------------------------------------------------------------ the loop

@lru_cache(maxsize=32)
def structure_kernel(plan: tuple[str, ...], N: int, L: int, ahead: bool) -> adaptive_model.Kernel:
    if not plan:
        return identity_kernel(L, N)
    b, _ = make_graph(plan, N, L, np.ones(N, np.int64))
    return adaptive_model.kernel(b, preissue="free" if ahead else "none")


def run(plan: tuple[str, ...], N: int, L: int, s: Setting, cond: str, errors: np.ndarray | None = None) -> Trace:
    """errors: skip the settling and send these (block, phase) instead of the measured ones."""
    ker = structure_kernel(plan, N, L, s.ahead)
    if s.D <= ker.max_shift:
        raise ValueError(f"taps {ker.max_shift} blocks early need D > {ker.max_shift}")
    if guard(s) < 0 or s.alg == "lms" and -s.step - 8 < 1:
        raise ValueError(f"step {s.step} leaves no fraction bits")
    (x, want), (x2, want2), h, scale = _signal(N, L, cond)
    terms = []  # age, output phase, tap, sample offset in the block, weight
    for age, (j, i, d, c) in ker.terms.items():
        use = i < N  # the padded taps are 0
        w = np.rint(c[use]).astype(np.int64)
        assert np.array_equal(w, c[use]), "kernel weights are not integers"
        if use.any():
            terms.append((age, j[use], i[use], j[use] - d[use], w))
    cut = error_shift(N, L, cond)
    acc, miss = (h << guard(s)) + (1 << guard(s) >> 1), []
    if errors is None:
        *_, y, acc = _loop(terms, N, L, s, cut, x2, want2, acc)
        miss.append(want2 - y.ravel())
    A, E, y, _ = _loop(terms, N, L, s, cut, x, want, acc, errors)
    miss = np.concatenate((*miss, want - y.ravel()))
    mse = np.mean((miss[NB * L if errors is None else 0:] / scale) ** 2)
    return Trace(s, x, A, E, y, float(10 * np.log10(mse)) if mse else -np.inf)


def _loop(terms, N: int, L: int, s: Setting, cut: int, x, want, acc, errors=None):
    """Accumulators, errors and outputs of every block, and the accumulators after the last one.  Starts like the
    circuit after reset: input history, delayed errors and their updates are zero."""
    blocks, g, shift, limit = len(x) // L, guard(s), -s.step - 8, 1 << (BH + guard(s) - 1)
    front = max(int(-o.min()) for *_, o, _ in terms) + N
    xs = np.concatenate((np.zeros(front, np.int64), x))
    ph = phases(L, s.P)
    lag = front + ph[None, :] - np.arange(N)[:, None]  # (tap, phase) -> sample x[m - i] of block 0
    A, E, Y = np.zeros((blocks, N), np.int64), np.zeros((blocks, s.P), np.int64), np.zeros((blocks, L), np.int64)
    add = {k: s.P // 2 for k in range(1, s.D)} if s.alg == "ss" and s.K == 1 else {}  # all inputs 0: P equal signs
    for k in range(blocks):
        A[k] = acc
        for age, j, i, o, w in terms:
            if k >= age:
                Y[k] += np.bincount(j, w * (A[k - age, i] >> g) * xs[front + k * L + o], L).astype(np.int64)
        err = want[k * L + ph] - Y[k, ph]
        if errors is not None:
            E[k] = errors[k]
        elif s.alg == "lms":
            E[k] = np.clip((err + (1 << cut >> 1)) >> cut, -128, 127)
        else:
            E[k] = np.where(err < 0, -1, 0)
        if k % s.K == 0:
            X = xs[lag + k * L]
            add[k + s.D] = (X @ E[k]) >> shift if s.alg == "lms" else ((X < 0) == (E[k] < 0)).sum(1) - s.P // 2
        acc = acc + add.pop(k + 1, 0)
        if acc.min() < -limit or acc.max() >= limit:
            raise OverflowError(f"tap accumulator overflows in block {k + 1}")
    return A, E, Y, acc


def step_scan(plan, N: int, L: int, alg: str, P: int, K: int, D: int, ahead: bool, cond: str) -> dict[int, float]:
    """MSE of every step size, smallest first, up to the first overflow."""
    out = {}
    for step in STEPS[alg]:
        try:
            out[step] = run(plan, N, L, Setting(alg, P, K, D, step, ahead), cond).mse_db
        except OverflowError:
            break
    return out


def pick_step(plan, N: int, L: int, alg: str, P: int, K: int, D: int, ahead: bool, cond: str) -> int:
    """Largest step whose MSE is within 1 dB of the design's best (the usable step of docs/method.md)."""
    mse = step_scan(plan, N, L, alg, P, K, D, ahead, cond)
    if not mse or min(mse.values()) > 0:
        raise Diverged(f"{plan} ({N}, {L}) {alg} P={P} K={K} D={D}")
    return max(q for q, m in mse.items() if m <= min(mse.values()) + 1)


def max_stable(plan, N: int, L: int, D: int, ahead: bool, seeds: int = 3, blocks: int = 3000) -> float:
    """log2 of the largest stable LMS step, all phases, to 1/4 octave; the step-size sweep's simulation and criterion
    (real-valued taps from zero; diverged = MSE of the last 500 blocks not finite or > 0 dB for any seed).
    Bisection, so it assumes that every step below a stable one is stable."""
    ker = structure_kernel(plan, N, L, ahead)
    data = [serdes_like(L * blocks, SYNTH_CH, 25.0, cursor=6, seed=1000 + i) for i in range(seeds)]
    active = np.arange(ker.N) < N

    def stable(q: int) -> bool:
        for x, d in data:
            with np.errstate(all="ignore"):
                _, e, _ = adaptive_model.simulate(ker, x, d, AdaptCfg(mu=2 ** (q / 4), D=D, active=active))
                m = np.mean(e[-500 * L:] ** 2)
            if not m <= 1:  # also catches nan
                return False
        return True

    lo, hi = -80, -20
    assert stable(lo) and not stable(hi)
    while hi - lo > 1:
        mid = (lo + hi) // 2
        lo, hi = (mid, hi) if stable(mid) else (lo, mid)
    return lo / 4
