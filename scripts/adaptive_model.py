#!/usr/bin/env python3
"""Behavioural model of L-parallel ADAPTIVE FIR structures (research plan P2).

Builds on ffa_model.py.  A structure's graph is linear in (coefficient x input) products, so
its block-k output can be written exactly as

    y(kL+j) = sum_a sum_{i,s} w[a][j,i,s] * h_{k-a}[i] * x(kL+j-s)            (*)

where h_k is the tap vector in force at block k and a is the *coefficient age*: how many
block clocks a product travelled through registers after its multiplier.  kernel() derives
w from the graph.  For constant taps every structure reduces to y(n) = sum_i h[i] x(n-i); with
adapting taps they differ:

- exact    : every product reaches the output in the block it is formed (w only at a=0,
             s=i).  Output equals the reference time-varying direct-form FIR.
- stale    : some (output phase, tap) pairs use taps one or more blocks old, but each pair
             still sees exactly one coefficient.  The age depends on the output phase as
             well as the tap, so the filter is periodically time-varying, not simply a
             per-tap extra adaptation delay.
- residual : terms with s != i that cancel only when the taps are constant.  While the taps
             adapt, these leave an error proportional to the tap change.

simulate() runs the adaptive loop in training mode with (*) for any structure, and with the
identity kernel for the reference.  Two instruments are cross-checked in check_adaptive.py:
(*) against ffa_model.run_tv (graph simulation with time-varying coefficients).

Coefficient maintenance, research question RQ2:
- (a) recompute the M combined coefficients R.h from the N taps every update,
- (b) keep the M combined coefficients in registers and add R.(delta h),
are the same numbers in exact arithmetic; maintained() checks (b) against (a), exactly in
integer arithmetic (sign-sign LMS in LSB units) and to rounding in floating point.  Option (c),
the gradient computed with a fast algorithm (FELMS), is not modelled here.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from ffa_model import Built, build

# --------------------------------------------------------------------------- kernel


@dataclass
class Kernel:
    L: int
    N: int
    # per coefficient age: arrays j, i, s, c  (output phase, tap, sample delay, weight)
    terms: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]
    max_shift: int = 0  # largest coefficient pre-issue (needs adaptation delay D > max_shift)
    extra_muls: int = 0  # multipliers added by pre-issue mode "dup"

    @property
    def max_age(self) -> int:
        return max(self.terms)

    def smax(self) -> int:
        return max(int(t[2].max()) for t in self.terms.values())


def mul_ages(b: Built) -> dict[int, set[int]]:
    """For each live multiplier, the register counts (ages) on its paths to the outputs."""
    g = b.g
    post: list[set | None] = [None] * len(g.op)
    for n, o in enumerate(g.op):
        if o == "mul":
            post[n] = {(n, 0)}
        elif o == "reg" and g.post[g.args[n][0]]:
            post[n] = {(m, a + 1) for m, a in post[g.args[n][0]]}
        elif o in ("add", "neg") and g.post[n]:
            post[n] = set().union(*(post[a] for a in g.args[n]))
    ages: dict[int, set[int]] = defaultdict(set)
    for y in b.Y:
        for m, a in post[y]:
            ages[m].add(a)
    return dict(ages)


def kernel(b: Built, tol: float = 1e-9, preissue: str = "none") -> Kernel:
    """Derive w of (*) from the graph by linear propagation.

    preissue: coefficient pre-issue, i.e. a multiplier whose product spends `a` blocks in
    registers is given the taps h_{k+a} at block k, so the product reaches the output with
    current taps.  One multiplier holds one coefficient, so it can be pre-issued by only one
    shift.  (This is not Parhi/Shanbhag "look-ahead", which is a pipelining transform.)
      "none": no pre-issue.
      "free": pre-issue only multipliers whose paths all have the same age (no extra hardware).
      "dup" : a multiplier with paths of several ages is duplicated, one copy per age
              (extra_muls counts the copies; extra adders on shared path segments not counted).
    The returned kernel is keyed by EFFECTIVE age = path age - shift.
    """
    g = b.g
    L, N = b.L, b.N
    phase = {node: p for p, node in enumerate(b.X)}
    pre: list[dict | None] = [None] * len(g.op)  # {(input phase, block delay): coef}
    post: list[dict | None] = [None] * len(g.op)  # {(mul node, age): coef}
    for n, o in enumerate(g.op):
        if o == "in":
            pre[n] = {(phase[n], 0): 1.0}
        elif o == "mul":
            post[n] = {(n, 0): 1.0}
        elif o == "reg":
            a = g.args[n][0]
            if g.post[a]:
                post[n] = {(m, age + 1): c for (m, age), c in post[a].items()}
            else:
                pre[n] = {(p, d + 1): c for (p, d), c in pre[a].items()}
        elif o in ("add", "neg"):
            src = list(g.args[n])
            signs = [1.0, float(g.sign[n])] if o == "add" else [-1.0]
            is_post = g.post[n]
            acc: dict = defaultdict(float)
            for s_, a in zip(signs, src):
                d = post[a] if is_post else pre[a]
                if d is None:  # pre-multiplier signal added to a post one cannot happen
                    raise ValueError("mixed pre/post add")
                for k, c in d.items():
                    acc[k] += s_ * c
            if is_post:
                post[n] = dict(acc)
            else:
                pre[n] = dict(acc)
    ages = mul_ages(b)
    if preissue == "none":
        shift = lambda m, a: 0
    elif preissue == "free":
        shift = lambda m, a: a if len(ages[m]) == 1 else 0
    elif preissue == "dup":
        shift = lambda m, a: a
    else:
        raise ValueError(preissue)
    extra = sum(len(v) - 1 for v in ages.values()) if preissue == "dup" else 0
    max_shift = 0
    w: dict = defaultdict(float)  # (effective age, j, i, s) -> weight
    for j, y in enumerate(b.Y):
        for (m, age), c in post[y].items():
            row = g.mul_row[m]
            taps = np.nonzero(row)[0]
            sh = shift(m, age)
            max_shift = max(max_shift, sh)
            for (p, d), e in pre[g.args[m][0]].items():
                s = j - p + (age + d) * L
                for i in taps:
                    w[(age - sh, j, int(i), s)] += c * e * row[i]
    by_age: dict = defaultdict(list)
    for (age, j, i, s), c in w.items():
        if abs(c) > tol:
            by_age[age].append((j, i, s, c))
    terms = {}
    for age, lst in sorted(by_age.items()):
        arr = np.array(lst, dtype=float)
        terms[age] = (arr[:, 0].astype(int), arr[:, 1].astype(int), arr[:, 2].astype(int), arr[:, 3])
    return Kernel(L, N, terms, max_shift, extra)


def classify(k: Kernel) -> dict:
    """exact / stale / residual, plus the coefficient-age profile of the taps."""
    L, N = k.L, k.N
    total = np.zeros((L, N))
    ghosts = 0
    age_of = np.full((L, N), -1)
    multi_age = 0
    for age, (j, i, s, c) in k.terms.items():
        diag = s == i
        ghosts += int((~diag).sum())
        for jj, ii, cc in zip(j[diag], i[diag], c[diag]):
            total[jj, ii] += cc
            if age_of[jj, ii] == -1:
                age_of[jj, ii] = age
            elif age_of[jj, ii] != age:
                multi_age += 1
    # constant-coefficient check: the ghost terms must cancel over ages
    const_ok = constant_tap_ok(k)
    stale = float((age_of > 0).mean())
    if ghosts == 0 and multi_age == 0 and k.max_age == 0:
        kind = "exact"
    elif ghosts == 0 and multi_age == 0:
        kind = "stale"
    else:
        kind = "residual"
    return {"kind": kind, "max_age": k.max_age, "stale_frac": stale, "ghost_terms": ghosts,
            "multi_age": multi_age, "const_ok": const_ok}


def constant_tap_ok(k: Kernel, tol: float = 1e-9) -> bool:
    """Summed over ages, w must be the identity (y = h * x when taps are constant)."""
    acc: dict = defaultdict(float)
    for j, i, s, c in k.terms.values():
        for t in zip(j, i, s, c):
            acc[t[:3]] += t[3]
    for (j, i, s), c in acc.items():
        want = 1.0 if s == i else 0.0
        if abs(c - want) > tol:
            return False
    return len([1 for (j, i, s), c in acc.items() if s == i and abs(c - 1) < tol]) == k.L * k.N


def identity_kernel(L: int, N: int) -> Kernel:
    j, i = np.meshgrid(np.arange(L), np.arange(N), indexing="ij")
    j, i = j.ravel(), i.ravel()
    return Kernel(L, N, {0: (j, i, i.copy(), np.ones(L * N))})


# --------------------------------------------------------------------------- simulation


def apply_kernel(k: Kernel, x: np.ndarray, Hseq: np.ndarray, blk: int) -> np.ndarray:
    """Output block blk of (*), with Hseq[b] the taps in force at block b (zeros before 0)."""
    L = k.L
    y = np.zeros(L)
    base = blk * L
    for age, (j, i, s, c) in k.terms.items():
        b = blk - age
        if b < 0:
            continue
        idx = base + j - s
        ok = idx >= 0
        np.add.at(y, j[ok], c[ok] * Hseq[b, i[ok]] * x[idx[ok]])
    return y


@dataclass
class AdaptCfg:
    mu: float = 2e-3  # LMS step per sample term
    alg: str = "lms"  # "lms" or "ss" (sign-sign)
    D: int = 1  # adaptation delay in blocks (gradient of block k applied after block k+D-1)
    K: int = 1  # update every K blocks (decimated update; other blocks' gradients unused)
    phases: tuple | None = None  # output phases used in the gradient (None: all L)
    active: np.ndarray | None = None  # mask of taps allowed to adapt (zero-padded taps stay 0)
    h0: np.ndarray | None = None


def simulate(k: Kernel, x: np.ndarray, d: np.ndarray, cfg: AdaptCfg, blocks: int | None = None):
    """Training-mode adaptive filter with structure kernel k.  Returns (y, e, Hseq)."""
    L, N = k.L, k.N
    if not cfg.D > k.max_shift:
        raise ValueError(f"pre-issue needs D > max shift ({cfg.D} <= {k.max_shift}): "
                         "the pre-issued taps would not exist yet")
    B = blocks if blocks is not None else len(x) // L
    H = np.zeros((B + 1, N))
    if cfg.h0 is not None:
        H[0] = cfg.h0
    active = np.ones(N, bool) if cfg.active is None else cfg.active
    ph = np.arange(L) if cfg.phases is None else np.asarray(cfg.phases)
    y = np.zeros(B * L)
    grads: dict[int, np.ndarray] = {}
    for blk in range(B):
        yb = apply_kernel(k, x, H, blk)
        y[blk * L:(blk + 1) * L] = yb
        if blk % cfg.K == 0:
            n = blk * L + ph
            e = d[n] - yb[ph]
            idx = n[:, None] - np.arange(N)[None, :]
            X = np.where(idx >= 0, x[np.clip(idx, 0, None)], 0.0)
            if cfg.alg == "lms":
                gk = cfg.mu * (e[:, None] * X).sum(axis=0)
            elif cfg.alg == "ss":
                gk = cfg.mu * (np.sign(e)[:, None] * np.sign(X)).sum(axis=0)
            else:
                raise ValueError(cfg.alg)
            grads[blk] = np.where(active, gk, 0.0)
        H[blk + 1] = H[blk] + grads.pop(blk + 1 - cfg.D, 0.0)
    return y, d[: B * L] - y, H


# --------------------------------------------------------------------------- RQ2: (a) vs (b)


def combined_rows(b: Built) -> np.ndarray:
    """R: one row per live multiplier, over the original taps (combined coefficient = R.h)."""
    live = set(b.g.live(b.Y))
    ms = sorted(m for m in b.g.mul_row if m in live)
    return np.array([b.g.mul_row[m] for m in ms])


def maintained(R: np.ndarray, H: np.ndarray) -> dict:
    """Option (b): G_{k+1} = G_k + R (h_{k+1} - h_k), against option (a): G_k = R h_k."""
    G = np.empty((H.shape[0], R.shape[0]), dtype=H.dtype)
    G[0] = R @ H[0]
    for k in range(1, H.shape[0]):
        G[k] = G[k - 1] + R @ (H[k] - H[k - 1])
    A = H @ R.T
    return {"max_diff": float(np.abs(G - A).max()), "max_abs_G": float(np.abs(G).max()),
            "max_abs_h": float(np.abs(H).max()), "M": R.shape[0]}


# --------------------------------------------------------------------------- test signal


def serdes_like(nsym: int, ch: np.ndarray, snr_db: float, cursor: int, seed: int):
    """PAM-4 through a SYNTHETIC ISI channel plus white noise (not a measured channel).

    Returns (x, d): received samples (1 sample/symbol) and the training symbol delayed by
    `cursor` (the tap where the equaliser's main cursor sits).
    """
    rng = np.random.default_rng(seed)
    sym = rng.choice(np.array([-3.0, -1.0, 1.0, 3.0]) / np.sqrt(5.0), nsym)
    r = np.convolve(sym, ch)[:nsym]
    p = np.mean(r ** 2)
    r = r + rng.normal(0, np.sqrt(p / 10 ** (snr_db / 10)), nsym)
    d = np.concatenate((np.zeros(cursor), sym[: nsym - cursor]))
    return r, d


SYNTH_CH = np.array([0.05, 0.15, 1.0, 0.55, 0.3, 0.18, 0.1, 0.06, 0.03])  # synthetic, illustrative


def structure_kernel(plan: list[str], N: int, leaf: str = "direct",
                     preissue: str = "none") -> tuple[Built, Kernel]:
    b = build(plan, N, leaf=leaf)
    return b, kernel(b, preissue=preissue)
