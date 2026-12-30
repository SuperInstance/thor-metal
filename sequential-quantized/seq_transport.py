"""Sequential e-value transport through the NVFP4 transport codec's quantiser.

This module isolates the *quantisation* stage of the nvfp4-transport harness
(E2M1 grid, per-16 E4M3 block scale, per-payload power-of-two global scale) so
that it can sit inside a live sequential (anytime-valid) e-process, and adds
the rounding policies down / nearest / up that the experiment compares.

The grids, E4M3 table and global-exponent rule are taken directly from
nvfp4_transport.py (single source of truth); nothing about the grid is
reimplemented from scratch.  With rounding policy "down" and the affine guard
enabled, the exact reference here reproduces nvfp4_transport.transport(...)
bit-for-bit (enforced in test_seq_transport.py).

Two implementations are provided:
  * exact block quantiser using fractions.Fraction (reference),
  * vectorised float64 implementation (used for the N = 1e6..1e7 sweep),
    verified bit-identical to the exact reference on random/adversarial blocks.

The transport payload for the live test is one block of 16 consecutive
e-values (global exponent per payload), which is what a streaming sender can
emit without knowing future e-values.  Blocks are quantised independently.
"""
from __future__ import annotations

import math
import sys
from fractions import Fraction

import numpy as np

sys.path.insert(0, "/home/caseydigennaro/fleet-handoff/data/nvfp4-transport")
import nvfp4_transport as nt  # noqa: E402  (codec: single source of truth)

BLOCK_SIZE = nt.BLOCK_SIZE  # 16
E2M1 = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=np.float64)
E4M3_MAX = 448.0
E4M3_MIN_POS = float(Fraction(1, 512))

# Sorted finite non-negative E4M3 values (bytes 0x00..0x7E) from the codec.
_E4M3_VALUES = np.array([float(v) for v, _b in nt._E4M3_TABLE], dtype=np.float64)
_E4M3_BYTES = np.array([b for _v, b in nt._E4M3_TABLE], dtype=np.int64)
assert np.all(np.diff(_E4M3_VALUES) > 0)

POLICIES = ("down", "nearest", "up")


# ---------------------------------------------------------------------------
# Exact reference implementation (Fraction) -- mirrors nvfp4_transport.
# ---------------------------------------------------------------------------

def _e4m3_policy_exact(target, policy):
    """Round non-negative rational target to the E4M3 grid under policy."""
    target = Fraction(target)
    if target >= nt.E4M3_MAX_VALUE:
        # E4M3 saturation at 448 (largest finite value), as in rounding-budget
        return nt.E4M3_MAX_VALUE, 0x7E
    best_v = None
    best_b = None
    best_d = None
    for v, b in nt._E4M3_TABLE:  # ascending
        if policy == "down":
            if v <= target:
                best_v, best_b = v, b
            else:
                break
        elif policy == "up":
            if v >= target:
                return v, b
        elif policy == "nearest":
            d = abs(v - target)
            if best_d is None or d < best_d or (d == best_d and v < best_v):
                best_v, best_b, best_d = v, b, d
        else:
            raise ValueError(policy)
    if best_v is None:
        raise ValueError("target above E4M3 range: %r" % (target,))
    return best_v, best_b


def _e2m1_policy_exact(y, scale, policy):
    """Round non-negative rational y onto scale * E2M1 under policy."""
    y = Fraction(y)
    scale = Fraction(scale)
    best_v = None
    best_d = None
    for mag in nt.E2M1_POSITIVE_VALUES:  # ascending
        v = scale * mag
        if policy == "down":
            if v <= y:
                best_v = v
        elif policy == "up":
            if v >= y:
                return v
        elif policy == "nearest":
            d = abs(v - y)
            if best_d is None or d < best_d or (d == best_d and v < best_v):
                best_v, best_d = v, d
        else:
            raise ValueError(policy)
    if best_v is None:
        raise ValueError("no E2M1 grid point for %r at scale %r" % (y, scale))
    return best_v


def quantize_nvfp4_exact(values, policy="down", guard_eps=None, clamp=None,
                         block_size=BLOCK_SIZE):
    """Exact per-block NVFP4 quantisation of a stream (reference)."""
    if policy not in POLICIES:
        raise ValueError(policy)
    vals = [float(x) for x in values]
    if guard_eps is not None:
        vals = [nt.affine_guard_down(x, guard_eps) for x in vals]
    out = []
    for start in range(0, len(vals), block_size):
        chunk = vals[start:start + block_size]
        amax = max(chunk) if chunk else 0.0
        if amax <= 0.0:
            out.extend([0.0] * len(chunk))
            continue
        e = nt._global_exponent(amax)
        two_exp = Fraction(2) ** e
        target = Fraction(amax) / (6 * two_exp)
        sv, _sb = _e4m3_policy_exact(target, policy)
        if sv == 0:
            sv = Fraction(1, 512)  # anti-degeneracy, as in the codec
        scale = sv * two_exp
        for x in chunk:
            out.append(float(_e2m1_policy_exact(x, scale, policy)))
    arr = np.asarray(out, dtype=np.float64)
    if clamp is not None:
        arr = np.maximum(clamp, arr)
    return arr


def quantize_e4m3_exact(values, policy="down"):
    """Exact per-element E4M3 quantisation (8-bit contrast format)."""
    vals = [float(x) for x in values]
    out = []
    for x in vals:
        v, _b = _e4m3_policy_exact(x, policy)
        out.append(float(v))
    return np.asarray(out, dtype=np.float64)


# ---------------------------------------------------------------------------
# Vectorised float64 implementation.
# ---------------------------------------------------------------------------

def _e4m3_vec(target, policy):
    target = np.asarray(target, dtype=np.float64)
    n = _E4M3_VALUES.shape[0]
    left = np.clip(np.searchsorted(_E4M3_VALUES, target, side="right") - 1, 0, n - 1)
    right = np.clip(np.searchsorted(_E4M3_VALUES, target, side="left"), 0, n - 1)
    if policy == "down":
        return _E4M3_VALUES[left].copy()
    if policy == "up":
        return _E4M3_VALUES[right].copy()
    if policy == "nearest":
        vl = _E4M3_VALUES[left]
        vr = _E4M3_VALUES[right]
        choose_left = (target - vl) <= (vr - target)  # ties -> smaller
        return np.where(choose_left, vl, vr)
    raise ValueError(policy)


def _e2m1_vec(z, policy):
    z = np.asarray(z, dtype=np.float64)
    n = E2M1.shape[0]
    left = np.clip(np.searchsorted(E2M1, z, side="right") - 1, 0, n - 1)
    right = np.clip(np.searchsorted(E2M1, z, side="left"), 0, n - 1)
    if policy == "down":
        return left
    if policy == "up":
        return right
    if policy == "nearest":
        dl = z - E2M1[left]
        dr = E2M1[right] - z
        return np.where(dl <= dr, left, right)  # ties -> smaller magnitude
    raise ValueError(policy)


def _global_exp_vec(amax):
    """Smallest integer e with amax <= 448*6*2^e (matches _global_exponent)."""
    amax = np.asarray(amax, dtype=np.float64)
    e = np.zeros(amax.shape, dtype=np.int64)
    pos = amax > 0.0
    if not pos.any():
        return e
    ap = amax[pos]
    with np.errstate(divide="ignore", invalid="ignore"):
        e0 = np.floor(np.log2(ap / (E4M3_MAX * 6.0))).astype(np.int64)
    apl = ap.astype(np.longdouble)
    for _ in range(12):
        lo = E4M3_MAX * 6.0 * np.ldexp(np.ones_like(apl), e0.astype(np.int32))
        too_small = lo < apl
        if not too_small.any():
            break
        e0 = e0 + too_small.astype(np.int64)
    for _ in range(12):
        hi = E4M3_MAX * 6.0 * np.ldexp(np.ones_like(apl), (e0 - 1).astype(np.int32))
        too_big = (e0 > -400) & (hi >= apl)
        if not too_big.any():
            break
        e0 = e0 - too_big.astype(np.int64)
    e[pos] = e0
    return e


def quantize_nvfp4_vec(values, policy="down", block_size=BLOCK_SIZE,
                       chunk_blocks=16384):
    """Vectorised per-block NVFP4 quantisation (no affine guard)."""
    if policy not in POLICIES:
        raise ValueError(policy)
    y = np.asarray(values, dtype=np.float64)
    N = y.shape[0]
    if N == 0:
        return y.copy()
    out = np.empty(N, dtype=np.float64)
    stride = chunk_blocks * block_size
    for start in range(0, N, stride):
        end = min(N, start + stride)
        seg = y[start:end]
        n = seg.shape[0]
        pad = (-n) % block_size
        if pad:
            segp = np.concatenate([seg, np.zeros(pad, dtype=np.float64)])
        else:
            segp = seg
        nb = segp.shape[0] // block_size
        blocks = segp.reshape(nb, block_size)
        amax = blocks.max(axis=1)
        e = _global_exp_vec(amax)
        two_exp = np.ldexp(np.ones(nb, dtype=np.float64), e.astype(np.int32))
        with np.errstate(divide="ignore", invalid="ignore"):
            target = amax / (6.0 * two_exp)
        s_val = _e4m3_vec(target, policy)
        zero_scale = (amax > 0.0) & (s_val <= 0.0)
        if zero_scale.any():
            s_val = s_val.copy()
            s_val[zero_scale] = E4M3_MIN_POS
        scale = s_val * two_exp
        with np.errstate(divide="ignore", invalid="ignore"):
            z = blocks / scale[:, None]
        gidx = _e2m1_vec(z, policy)
        decoded = E2M1[gidx] * scale[:, None]
        out[start:start + n] = decoded.reshape(-1)[:n]
    return out


def quantize_e4m3_vec(values, policy="down"):
    """Vectorised per-element E4M3 quantisation."""
    return _e4m3_vec(np.asarray(values, dtype=np.float64), policy)


QUANTIZERS = {
    "nvfp4-down": lambda y: quantize_nvfp4_vec(y, "down"),
    "nvfp4-nearest": lambda y: quantize_nvfp4_vec(y, "nearest"),
    "nvfp4-up": lambda y: quantize_nvfp4_vec(y, "up"),
    "e4m3-down": lambda y: quantize_e4m3_vec(y, "down"),
    "e4m3-nearest": lambda y: quantize_e4m3_vec(y, "nearest"),
    "e4m3-up": lambda y: quantize_e4m3_vec(y, "up"),
}

# payload bits per element: NVFP4 block = 1 B E4M3 scale + 8 B/16 codes = 4.5 bits;
# E4M3 = 8 bits.  (Wire-format header amortises to 0 at large N; noted in report.)
BITS_PER_ELEMENT = {
    "nvfp4-down": 4.5,
    "nvfp4-nearest": 4.5,
    "nvfp4-up": 4.5,
    "e4m3-down": 8.0,
    "e4m3-nearest": 8.0,
    "e4m3-up": 8.0,
}


# ---------------------------------------------------------------------------
# Null / alternative e-value streams.
# ---------------------------------------------------------------------------

def generate_evalues(process, param, n, rng, f=0.5):
    """Generate n per-step e-values with E[e]=1 under the null.

    process:
      'bernoulli'        param = p (null p=0.5): Y=+1 w.p. p else -1, e=1+f*Y.
      'bounded_uniform'  param = mu (null mu=0): Y=mu+(1-|mu|)*(2U-1), e=1+f*Y.
                         Bounded continuous e-value in [0.5, 1.5], E[e]=1+f*mu.
      'pcal'             param = theta (null theta=0): Z~N(theta,1),
                         p=Phi(-Z), e=kappa*p^(kappa-1) with kappa=0.5
                         (seqe_guard.kappa_calibrator(0.5)); range [0.5, inf).
    """
    if process == "bernoulli":
        p = float(param)
        u = rng.random(n)
        y = np.where(u < p, 1.0, -1.0)
        return 1.0 + f * y
    if process == "bounded_uniform":
        mu = float(param)
        u = rng.random(n)
        y = mu + (1.0 - abs(mu)) * (2.0 * u - 1.0)
        return 1.0 + f * y
    if process == "pcal":
        from scipy.special import ndtr
        theta = float(param)
        z = rng.standard_normal(n) + theta
        p = ndtr(-z)
        p = np.maximum(p, 1e-300)
        return 0.5 / np.sqrt(p)
    raise ValueError(process)
