#!/usr/bin/env python3
"""Validate the NVFP4 vote path against the real cuBLASLt FP4 tensor-core GEMV.

Writes the same 4 activation vectors used in gemm_claims.py, runs the compiled
sm_110a binary (native packed Dory2 q_proj_L0 weights), and compares the GPU
NVFP4 decisions (FP16 output) with the CPU emulation's NVFP4 votes and the FP64
anchor.  Reports decision agreement on sign / order / argmax claims.
"""
import json, os, subprocess
import numpy as np
from gemm_claims import load_q_proj, evaluate_precisions

HERE = os.path.dirname(os.path.abspath(__file__))
WEIGHT_DIR = "/home/caseydigennaro/fleet-handoff/data/nvfp4-gemm-dory2/weights/q_proj_L0"
BIN = os.path.join(HERE, "gpu_nvfp4_validate")
N_SEEDS = 4

def main():
    W, N, K, g = load_q_proj(WEIGHT_DIR)
    xs = []
    for seed in range(N_SEEDS):
        rng = np.random.default_rng(1000 + seed)
        xs.append(rng.standard_normal(K).astype(np.float32))
    X = np.stack(xs, axis=0).astype(np.float32)  # (M, K)
    # cuBLASLt FP4 heuristic for this shape needs M >= 8; pad with repeated rows
    M_RUN = 8
    Xp = np.vstack([X, X[:M_RUN - N_SEEDS]]).astype(np.float32)
    xpath = os.path.join(HERE, "gpu_x.f32")
    ypath = os.path.join(HERE, "gpu_y.f32")
    Xp.tofile(xpath)
    r = subprocess.run([BIN, WEIGHT_DIR, xpath, str(M_RUN), ypath],
                       capture_output=True, text=True, timeout=600)
    print(r.stdout)
    if r.returncode != 0:
        print(r.stderr)
        raise SystemExit("gpu binary failed")
    y_gpu = np.fromfile(ypath, dtype=np.float32).reshape(M_RUN, N)[:N_SEEDS].astype(np.float64)
    res = {"gpu_stdout": r.stdout.strip(), "n_seeds": N_SEEDS,
           "sign": {"n": 0, "cpu_flip_vs_anchor": 0, "gpu_flip_vs_anchor": 0,
                    "cpu_gpu_agree": 0},
           "order": {"n": 0, "cpu_flip_vs_anchor": 0, "gpu_flip_vs_anchor": 0,
                     "cpu_gpu_agree": 0},
           "argmax": [], "max_abs_y_diff_cpu_gpu": 0.0,
           "max_abs_y_diff_gpu_anchor": 0.0}
    for s in range(N_SEEDS):
        x = X[s].astype(np.float64)
        ys = evaluate_precisions(W, x)
        y_anchor = ys["fp64"]
        y_cpu = ys["nvfp4"]
        y_g = y_gpu[s]
        res["max_abs_y_diff_cpu_gpu"] = max(res["max_abs_y_diff_cpu_gpu"],
                                            float(np.max(np.abs(y_g - y_cpu))))
        res["max_abs_y_diff_gpu_anchor"] = max(res["max_abs_y_diff_gpu_anchor"],
                                               float(np.max(np.abs(y_g - y_anchor))))
        # sign
        va = y_anchor > 0; vc = y_cpu > 0; vg = y_g > 0
        res["sign"]["n"] += N
        res["sign"]["cpu_flip_vs_anchor"] += int(np.sum(vc != va))
        res["sign"]["gpu_flip_vs_anchor"] += int(np.sum(vg != va))
        res["sign"]["cpu_gpu_agree"] += int(np.sum(vc == vg))
        # order (adjacent)
        da = y_anchor[:-1] > y_anchor[1:]; dc = y_cpu[:-1] > y_cpu[1:]; dg = y_g[:-1] > y_g[1:]
        res["order"]["n"] += N - 1
        res["order"]["cpu_flip_vs_anchor"] += int(np.sum(dc != da))
        res["order"]["gpu_flip_vs_anchor"] += int(np.sum(dg != da))
        res["order"]["cpu_gpu_agree"] += int(np.sum(dc == dg))
        res["argmax"].append({
            "seed": s, "anchor": int(np.argmax(y_anchor)),
            "cpu_nvfp4": int(np.argmax(y_cpu)), "gpu_nvfp4": int(np.argmax(y_g)),
            "cpu_correct": bool(np.argmax(y_cpu) == np.argmax(y_anchor)),
            "gpu_correct": bool(np.argmax(y_g) == np.argmax(y_anchor)),
        })
    res["sign"]["cpu_gpu_agreement_rate"] = res["sign"]["cpu_gpu_agree"] / res["sign"]["n"]
    res["order"]["cpu_gpu_agreement_rate"] = res["order"]["cpu_gpu_agree"] / res["order"]["n"]
    with open(os.path.join(HERE, "gpu_validation.json"), "w") as f:
        json.dump(res, f, indent=2)
    print(json.dumps(res, indent=2))

if __name__ == "__main__":
    main()
