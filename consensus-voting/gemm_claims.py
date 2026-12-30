#!/usr/bin/env python3
"""GEMM sign / order / argmax claims on real Dory2.0-4B-NVFP4 q_proj_L0 weights.

The anchor W is the exact dequantization of the checkpoint's native NVFP4
weights (packed E2M1 nibbles x E4M3 block scales x global_scale), so the FP64
anchor is the true value of the real weights and the NVFP4 path uses those
exact native weights with only the activation quantized.  The other formats
quantize W and x to their grid:
  - fp32      : IEEE binary32 operands, binary32 matvec
  - fp8_e4m3  : per-row absmax-scaled W, per-vector absmax-scaled x, E4M3 grid
  - fp6_e2m3  : same, E2M3 grid (maxnorm 7.5)
  - fp6_e3m2  : same, E3M2 grid (maxnorm 28)
  - nvfp4     : native NVFP4 W (exact), x quantized per block-16 (E4M3 block
                scale + E2M1 grid), binary32 accumulation
Narrow-format matvecs accumulate in binary32 (matching tensor-core FP32
accumulation); the FP64 anchor accumulates in binary64.
"""
import json, os
import numpy as np
from quantizers import (quant_array, quantize_scaled, nvfp4_quantize_blocks16,
                        GRIDS)

WEIGHT_DIR = "/home/caseydigennaro/fleet-handoff/data/nvfp4-gemm-dory2/weights/q_proj_L0"
E2M1 = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=np.float64)

def load_q_proj(weight_dir=WEIGHT_DIR):
    meta = json.load(open(os.path.join(weight_dir, "meta.json")))
    N, K = int(meta["N"]), int(meta["K"])
    g = float(meta["global_scale"])
    packed = np.fromfile(os.path.join(weight_dir, "packed.u8"), dtype=np.uint8)
    scales = np.fromfile(os.path.join(weight_dir, "scale_plain.f32"), dtype=np.float32).astype(np.float64)
    codes = np.empty((N, K), dtype=np.uint8)
    lo = packed & 0xF
    hi = (packed >> 4) & 0xF
    codes[:, 0::2] = lo.reshape(N, K // 2)
    codes[:, 1::2] = hi.reshape(N, K // 2)
    sign = np.where(codes >= 8, -1.0, 1.0)
    val = E2M1[codes & 7] * sign
    W = val * scales.reshape(N, K // 16).repeat(16, axis=1) * g
    return W, N, K, g

def quantize_rows_scaled(W, grid, policy="nearest"):
    """Per-row absmax scaling then grid quantization."""
    amax = np.max(np.abs(W), axis=1)
    maxnorm = {"fp8_e4m3": 448.0, "fp6_e2m3": 7.5, "fp6_e3m2": 28.0}[grid]
    s = np.where(amax > 0, maxnorm / np.where(amax > 0, amax, 1.0), 1.0)
    q = quant_array(W * s[:, None], grid, policy)
    return q / s[:, None]

def evaluate_precisions(W, x, policy="nearest"):
    """Return dict grid -> y vector (f64 ndarray)."""
    out = {}
    # anchor
    out["fp64"] = W @ x
    # fp32 (binary32 operands, binary32 matvec)
    W32 = W.astype(np.float32); x32 = x.astype(np.float32)
    out["fp32"] = (W32 @ x32).astype(np.float64)
    # fp8 / fp6 per-row scaled W, per-tensor scaled x, binary32 accumulation
    for grid in ("fp8_e4m3", "fp6_e2m3", "fp6_e3m2"):
        Wq = quantize_rows_scaled(W, grid)
        xq, _ = quantize_scaled(x, grid)
        y = (Wq.astype(np.float32) @ xq.astype(np.float32)).astype(np.float64)
        out[grid] = y
    # nvfp4: native W (exact), block-16 quantized x, binary32 accumulation
    xq = nvfp4_quantize_blocks16(x, policy)
    y = (W.astype(np.float32) @ xq.astype(np.float32)).astype(np.float64)
    out["nvfp4"] = y
    return out

def build_gemm_claims(n_seeds=4, weight_dir=WEIGHT_DIR):
    """Return list of per-claim dicts with votes and margins (pre-detector form)."""
    W, N, K, g = load_q_proj(weight_dir)
    claims = []
    for seed in range(n_seeds):
        rng = np.random.default_rng(1000 + seed)
        x = rng.standard_normal(K).astype(np.float64)
        ys = evaluate_precisions(W, x)
        y_anchor = ys["fp64"]
        argmax_anchor = int(np.argmax(y_anchor))
        # sign claims: output[i] > 0
        for i in range(N):
            vals = {p: float(ys[p][i]) for p in GRIDS}
            claims.append(_claim("gemm_sign", f"gemm:q_proj:s{seed}:sign:{i}",
                                 f"y[{i}] > 0 (x seed {seed})", vals, y_anchor[i]))
        # order claims: adjacent rows y[i] > y[i+1]
        for i in range(N - 1):
            vals = {p: float(ys[p][i] - ys[p][i + 1]) for p in GRIDS}
            claims.append(_claim("gemm_order", f"gemm:q_proj:s{seed}:order:{i}:{i+1}",
                                 f"y[{i}] > y[{i+1}] (x seed {seed})", vals,
                                 y_anchor[i] - y_anchor[i + 1]))
        # argmax claim: row argmax_anchor beats all others
        for p in GRIDS:
            v = ys[p]
            other = np.delete(v, argmax_anchor)
            vals = {p2: None for p2 in GRIDS}
        vals = {}
        for p in GRIDS:
            v = ys[p]
            vals[p] = float(v[argmax_anchor] - np.max(np.delete(v, argmax_anchor)))
        claims.append(_claim("gemm_argmax", f"gemm:q_proj:s{seed}:argmax",
                             f"argmax(y) == {argmax_anchor} (x seed {seed})",
                             vals, float(y_anchor.max() - np.partition(y_anchor, -2)[-2]),
                             argmax_row=argmax_anchor, seed=seed))
    return claims, {"N": N, "K": K, "global_scale": g, "n_seeds": n_seeds}

def _claim(cls, cid, statement, vals, anchor_val, **extra):
    """Build a raw claim: decision value per precision (verdict = val > 0)."""
    votes = {p: bool(vals[p] > 0.0) for p in GRIDS}
    anchor = bool(anchor_val > 0.0)
    dev = max(abs(vals[p] - vals["fp64"]) for p in GRIDS)
    margin = abs(float(anchor_val))
    min_margin = min(vals[p] if vals[p] > 0 else -1e9 for p in GRIDS)
    return {
        "claim_id": cid, "claim_class": cls, "statement": statement,
        "anchor_precision": "fp64", "anchor_verdict": anchor,
        "votes": votes,
        "values": vals,
        "decision_value_anchor": float(vals["fp64"]),
        "margin": margin, "margin_kind": "abs_decision_margin",
        "margin_signed": float(anchor_val) if anchor else -abs(float(anchor_val)),
        "perturbation": float(dev),
        "margin_ratio": (margin / dev) if dev > 0 else None,
        "min_precision_margin": float(min(vals.values())) if False else None,
        "extra": extra,
    }

if __name__ == "__main__":
    claims, meta = build_gemm_claims(n_seeds=4)
    print("meta", meta, "claims", len(claims))
    from collections import Counter
    print(Counter(c["claim_class"] for c in claims))
    # fragility stats under full vote
    fragile = [c for c in claims if any(c["votes"][p] != c["votes"]["fp64"] for p in GRIDS)]
    print("fragile", len(fragile), "/", len(claims), "=", len(fragile) / len(claims))
    for p in GRIDS:
        diss = sum(1 for c in claims if c["votes"][p] != c["votes"]["fp64"])
        print("dissent vs anchor", p, diss)
    # distribution of margins for sign claims
    import numpy as np
    ms = np.array([c["margin"] for c in claims if c["claim_class"] == "gemm_sign"])
    print("sign margin quantiles", np.percentile(ms, [0, 10, 50, 90, 100]))
    fr = [c for c in fragile if c["claim_class"] == "gemm_sign"]
    ro = [c for c in claims if c["claim_class"] == "gemm_sign" and not any(c["votes"][p] != c["votes"]["fp64"] for p in GRIDS)]
    print("fragile sign margin median", np.median([c["margin"] for c in fr]) if fr else None,
          "robust sign margin median", np.median([c["margin"] for c in ro]) if ro else None)
