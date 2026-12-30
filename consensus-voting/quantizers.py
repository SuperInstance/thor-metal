#!/usr/bin/env python3
"""Exact quantization grids for the cross-precision consensus assay.

Grids match the source experiments:
  - fp32: IEEE binary32 (numpy float32)
  - fp8_e4m3: OCP FP8 E4M3FN, 254 finite codes (identity-death / rounding-budget)
  - fp6_e2m3 / fp6_e3m2: 64 codes, exactly as fp6-via-fp8/fp6_common.h
  - nvfp4: E2M1 {0,.5,1,1.5,2,3,4,6} with per-block-16 E4M3 block scale and a
    power-of-two global scale (identity-death / rounding-budget quantizer)
All grids are decoded back to f64 so a vote is "operate with these values".
"""
import numpy as np

# ---- E4M3FN positive table (codes 0x00..0x7e; 0x7f is NaN) ----
def _e4m3_pos():
    vals = []
    for b in range(0x00, 0x7f):
        e = (b >> 3) & 0xF
        m = b & 0x7
        if e == 0:
            v = m / 512.0
        else:
            v = (8 + m) * (2.0 ** (e - 7)) / 8.0
        vals.append(v)
    return np.array(sorted(set(vals)), dtype=np.float64)

E4M3_POS = _e4m3_pos()          # 0 .. 448, includes 0

# ---- FP6 tables (match fp6_common.h: decode of codes 0..31) ----
def _fp6_pos(ebits, mbits, bias):
    vals = []
    for c in range(32):
        expf = (c >> mbits) & ((1 << ebits) - 1)
        mant = c & ((1 << mbits) - 1)
        if expf == 0:
            v = (mant / float(1 << mbits)) * (2.0 ** (1 - bias))
        else:
            v = (1.0 + mant / float(1 << mbits)) * (2.0 ** (expf - bias))
        vals.append(v)
    return np.array(sorted(set(vals)), dtype=np.float64)

FP6_E2M3_POS = _fp6_pos(2, 3, 1)   # maxnorm 7.5
FP6_E3M2_POS = _fp6_pos(3, 2, 3)   # maxnorm 28
E2M1_POS = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=np.float64)

MAXNORM = {
    "fp8_e4m3": float(E4M3_POS[-1]),      # 448
    "fp6_e2m3": float(FP6_E2M3_POS[-1]),  # 7.5
    "fp6_e3m2": float(FP6_E3M2_POS[-1]),  # 28
    "nvfp4": 6.0,
}
SIG_BITS = {"fp64": 53, "fp32": 24, "fp8_e4m3": 4, "fp6_e2m3": 4, "fp6_e3m2": 3, "nvfp4": 2}

def _midpoints(g):
    return (g[:-1] + g[1:]) * 0.5

_E4M3_MID = _midpoints(E4M3_POS)
_E2M3_MID = _midpoints(FP6_E2M3_POS)
_E3M2_MID = _midpoints(FP6_E3M2_POS)
_E2M1_MID = _midpoints(E2M1_POS)

def _quant_array_grid(a, g, mid, policy="nearest"):
    """a: nonnegative f64 ndarray -> nearest/down/up onto table g (saturating)."""
    a = np.asarray(a, dtype=np.float64)
    if policy == "nearest":
        idx = np.searchsorted(mid, a, side="left")
        idx = np.clip(idx, 0, len(g) - 1)
        return g[idx]
    if policy == "down":
        idx = np.searchsorted(g, a, side="left") - 1
        idx = np.clip(idx, 0, len(g) - 1)
        return g[idx]
    if policy == "up":
        idx = np.searchsorted(g, a, side="left")
        # exact grid hits stay; non-hits round up; overflow clamps to max
        idx = np.clip(idx, 0, len(g) - 1)
        return g[idx]
    raise ValueError(policy)

def quant_array(x, grid, policy="nearest"):
    """Quantize an f64 ndarray to a grid, returning decoded f64 values."""
    x = np.asarray(x, dtype=np.float64)
    if grid == "fp64":
        return x.copy()
    if grid == "fp32":
        return x.astype(np.float32).astype(np.float64)
    if grid == "fp8_e4m3":
        g, mid = E4M3_POS, _E4M3_MID
    elif grid == "fp6_e2m3":
        g, mid = FP6_E2M3_POS, _E2M3_MID
    elif grid == "fp6_e3m2":
        g, mid = FP6_E3M2_POS, _E3M2_MID
    elif grid == "nvfp4":
        g, mid = E2M1_POS, _E2M1_MID
    else:
        raise ValueError(grid)
    neg = x < 0
    a = np.abs(x)
    q = _quant_array_grid(a, g, mid, policy)
    return np.where(neg, -q, q)

def _quant_scalar_nonneg(a, g, policy="nearest", tie_even=True):
    a = float(a)
    if a <= g[0]:
        return float(g[0])
    if a >= g[-1]:
        return float(g[-1])
    # binary search for lo
    lo, hi = 0, len(g) - 1
    while lo + 1 < hi:
        m = (lo + hi) // 2
        if g[m] <= a:
            lo = m
        else:
            hi = m
    if g[lo] == a:
        return float(g[lo])
    if policy == "down":
        return float(g[lo])
    if policy == "up":
        return float(g[hi])
    dl = a - g[lo]
    dh = g[hi] - a
    if dl < dh:
        return float(g[lo])
    if dh < dl:
        return float(g[hi])
    if tie_even:
        return float(g[lo] if (lo % 2 == 0) else g[hi])
    return float(g[lo])

def quant_scalar(x, grid, policy="nearest"):
    """Scalar quantize (exact tie handling, matches Rust table quantizers)."""
    x = float(x)
    if grid == "fp64":
        return x
    if grid == "fp32":
        return float(np.float32(x))
    neg = x < 0.0
    if grid == "fp8_e4m3":
        g = E4M3_POS
    elif grid == "fp6_e2m3":
        g = FP6_E2M3_POS
    elif grid == "fp6_e3m2":
        g = FP6_E3M2_POS
    elif grid == "nvfp4":
        g = E2M1_POS
    else:
        raise ValueError(grid)
    q = _quant_scalar_nonneg(abs(x), g, policy)
    return -q if neg else q

def quantize_scaled(x, grid, policy="nearest"):
    """Per-tensor absmax scaling then quantize. Returns (decoded, scale)."""
    x = np.asarray(x, dtype=np.float64)
    amax = float(np.max(np.abs(x))) if x.size else 0.0
    if grid == "fp64":
        return x.copy(), 1.0
    if grid == "fp32":
        return x.astype(np.float32).astype(np.float64), 1.0
    maxnorm = MAXNORM[grid]
    if amax == 0.0:
        return np.zeros_like(x), 1.0
    s = maxnorm / amax
    q = quant_array(x * s, grid, policy)
    return q / s, s

def nvfp4_global_exponent(amax):
    """Smallest integer e with amax <= 448 * 6 * 2^e (matches rounding-budget)."""
    if amax <= 0.0 or not np.isfinite(amax):
        return 0
    e = int(np.floor(np.log2(amax / (448.0 * 6.0))))
    while 448.0 * 6.0 * (2.0 ** e) < amax:
        e += 1
    while e > -1000 and 448.0 * 6.0 * (2.0 ** (e - 1)) >= amax:
        e -= 1
    return e

def nvfp4_quantize_block(vals, policy="nearest"):
    """Quantize a 1-D set of values as ONE NVFP4 block (shared E4M3 scale +
    power-of-two global scale), mirroring rounding-budget/nvfp4_quantize_block."""
    vals = np.asarray(vals, dtype=np.float64)
    amax = float(np.max(np.abs(vals))) if vals.size else 0.0
    if amax == 0.0:
        return np.zeros_like(vals)
    e = nvfp4_global_exponent(amax)
    two_e = 2.0 ** e
    target = amax / (6.0 * two_e)
    s_block = quant_scalar(target, "fp8_e4m3", policy)
    if s_block <= 0.0:
        s_block = 1.0 / 512.0
    scale = s_block * two_e
    out = np.empty_like(vals)
    for i, x in enumerate(vals):
        # policy on the sign as in rounding-budget: Down/Up flip sign dependence
        p = policy
        if x < 0 and policy == "down":
            p = "up"
        elif x < 0 and policy == "up":
            p = "down"
        q = quant_scalar(abs(float(x)) / scale, "nvfp4", p) * scale
        out[i] = -q if x < 0 else q
    return out

def nvfp4_quantize_blocks16(x, policy="nearest", axis=-1):
    """Per-block-16 NVFP4 quantization with E4M3 block scale (dory2 activation
    convention). x is f64 ndarray; last axis length must be a multiple of 16."""
    x = np.asarray(x, dtype=np.float64)
    if x.shape[axis] % 16 != 0:
        raise ValueError("last axis must be a multiple of 16")
    moved = np.moveaxis(x, axis, -1)
    shape = moved.shape
    blocks = moved.reshape(-1, 16)
    out = np.empty_like(blocks)
    for i in range(blocks.shape[0]):
        b = blocks[i]
        amax = float(np.max(np.abs(b)))
        if amax == 0.0:
            out[i] = 0.0
            continue
        target = amax / 6.0
        # power-of-two global scale if target exceeds E4M3 max (not hit for O(1) acts)
        if target > 448.0:
            e = int(np.floor(np.log2(target / 448.0))) + 1
            two_e = 2.0 ** e
            sb = quant_scalar(target / two_e, "fp8_e4m3", policy) * two_e
        else:
            sb = quant_scalar(target, "fp8_e4m3", policy)
        if sb <= 0.0:
            sb = 1.0 / 512.0
        q = quant_array(b / sb, "nvfp4", policy) * sb
        out[i] = q
    return np.moveaxis(out.reshape(shape), -1, axis)

GRIDS = ["fp64", "fp32", "fp8_e4m3", "fp6_e2m3", "fp6_e3m2", "nvfp4"]
REDUCED = ["fp32", "fp8_e4m3", "fp6_e2m3", "fp6_e3m2", "nvfp4"]

if __name__ == "__main__":
    # self-test
    assert MAXNORM["fp8_e4m3"] == 448.0
    assert MAXNORM["fp6_e2m3"] == 7.5
    assert MAXNORM["fp6_e3m2"] == 28.0
    print("E4M3 codes:", len(E4M3_POS), "E2M3:", len(FP6_E2M3_POS), "E3M2:", len(FP6_E3M2_POS))
    print("quant 0.5849625007211562:", {g: quant_scalar(0.5849625007211562, g) for g in ["fp8_e4m3","fp6_e2m3","fp6_e3m2"]})
    print("nvfp4 block [0.5849625,-1]:", nvfp4_quantize_block([0.5849625007211562, -1.0], "nearest"),
          "up:", nvfp4_quantize_block([0.5849625007211562, -1.0], "up"),
          "down:", nvfp4_quantize_block([0.5849625007211562, -1.0], "down"))
