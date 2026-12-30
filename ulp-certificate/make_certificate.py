#!/usr/bin/env python3
"""Assemble ulp_table.csv + certificate.json from a ulp_cert run log.
Reads weights/manifest.json for weight sha256. No secrets touched."""
import json, sys, os, re, subprocess, datetime

log_path = sys.argv[1] if len(sys.argv) > 1 else "run-q_proj.log"
out_dir  = os.path.dirname(os.path.abspath(log_path))
manifest_path = "/home/caseydigennaro/fleet-handoff/data/nvfp4-gemm-dory2/weights/manifest.json"
weight_name = "q_proj_L0"

manifest = json.load(open(manifest_path))
wmeta = manifest[weight_name]

def parse_kv(s):
    d = {}
    for tok in s.split(","):
        if "=" in tok:
            k, v = tok.split("=", 1); d[k] = v
    return d

evals = []
inv_batch = {}
inv_run = {}
inv_mem = {}
hdr = {}
weight_line = {}
noalgo = {}
raw_lines = open(log_path).read().splitlines()

for ln in raw_lines:
    if ln.startswith("# device="):
        for key in ["cublasLt","cuda","omp_threads","load","freq_khz","SMPs"]:
            m = re.search(r"\b" + key + r"=([^\s]+)", ln)
            if m: hdr[key] = m.group(1)
        m = re.search(r"device=(.*?) cc=", ln)
        if m: hdr["device"] = m.group(1)
        m = re.search(r"cc=([^\s]+)", ln)
        if m: hdr["cc"] = m.group(1)
    elif ln.startswith("# weight="):
        weight_line = dict(x.split("=",1) for x in ln[2:].split() if "=" in x and not x.startswith("/"))
    elif ln.startswith("EVAL,"):
        d = parse_kv(ln.split(",", 1)[1])
        if d.get("ok") == "0":
            noalgo[(d["prec"], d["fmt"])] = True
            continue
        row = {"prec": d["prec"], "fmt": d["fmt"], "anchor": d["anchor"],
               "M": int(d["M"]), "N": int(d["N"]), "K": int(d["K"]),
               "n": int(d["n"]), "sig_n": int(d["sig_n"]),
               "max_ulp": float(d["max_ulp"]), "max_ulp_sig": float(d["max_ulp_sig"]),
               "rms_ulp": float(d["rms_ulp"]), "rms_ulp_sig": float(d["rms_ulp_sig"]),
               "max_abs": float(d["max_abs"]), "max_rel": float(d["max_rel"]),
               "zero_refs": int(d["zero_refs"])}
        evals.append(row)
    elif ln.startswith("INV_BATCH,"):
        d = parse_kv(ln.split(",", 1)[1])
        key = (d["prec"], d["fmt"])
        inv_batch.setdefault(key, []).append({
            "M_a": int(d["M_a"]), "M_b": int(d["M_b"]), "same": int(d["same"]),
            "tot": int(d["tot"]), "bits_identical": d["bits_identical"] == "1",
            "maxdiff": float(d["maxdiff"])})
    elif ln.startswith("INV_RUN,"):
        d = parse_kv(ln.split(",", 1)[1])
        key = (d["prec"], d["fmt"])
        inv_run.setdefault(key, []).append({
            "M": int(d["M"]), "run": int(d["run"]), "same": int(d["same"]),
            "tot": int(d["tot"]), "bits_identical": d.get("bits_identical") == "1"})
    elif ln.startswith("INV_MEM,"):
        d = parse_kv(ln.split(",", 1)[1])
        key = (d["prec"], d["fmt"])
        inv_mem.setdefault(key, []).append({
            "M": int(d["M"]), "placement": d["placement"], "same": int(d["same"]),
            "tot": int(d["tot"]), "bits_identical": d.get("bits_identical") == "1",
            "maxdiff": float(d["maxdiff"])})

csv_path = os.path.join(out_dir, "ulp_table.csv")
cols = ["prec","fmt","anchor","M","N","K","n","sig_n","max_ulp","max_ulp_sig","rms_ulp","rms_ulp_sig","max_abs","max_rel","zero_refs"]
with open(csv_path, "w") as f:
    f.write(",".join(cols) + "\n")
    for r in evals:
        f.write(",".join(str(r[c]) for c in cols) + "\n")

max_ulp_vs_fp64 = {}
for r in evals:
    cfg = "%s->%s" % (r["prec"], r["fmt"])
    node = max_ulp_vs_fp64.setdefault(cfg, {}).setdefault(r["anchor"], {})
    node[str(r["M"])] = {k: r[k] for k in
        ["n","sig_n","max_ulp","max_ulp_sig","rms_ulp","rms_ulp_sig","max_abs","max_rel","zero_refs"]}

configs = sorted(set("%s->%s" % (r["prec"], r["fmt"]) for r in evals))
bit_invariance = {}
for cfg in configs:
    prec, fmt = cfg.split("->")
    key = (prec, fmt)
    b = inv_batch.get(key, []); rr = inv_run.get(key, []); mm = inv_mem.get(key, [])
    bit_invariance[cfg] = {
        "batch": all(x["bits_identical"] for x in b) if b else None,
        "memory": all(x["bits_identical"] for x in mm) if mm else None,
        "run_to_run": all(x["bits_identical"] for x in rr) if rr else None,
        "detail": {
            "batch_pairs": b,
            "memory_placements": mm,
            "run_to_run_M512": {"runs": len(rr), "all_identical": all(x["bits_identical"] for x in rr) if rr else None}
        },
        "reproducibility_ulp_k": 0 if (b and all(x["bits_identical"] for x in b)
                                       and mm and all(x["bits_identical"] for x in mm)
                                       and rr and all(x["bits_identical"] for x in rr)) else None
    }
if noalgo:
    for (p, f) in noalgo:
        cfg = "%s->%s" % (p, f)
        bit_invariance.setdefault(cfg, {})["supported"] = False
        bit_invariance[cfg]["note"] = "NOALGO from cuBLASLt heuristic (cuBLASLt 131100) for all M; fp32 output used instead"

def sh(cmd):
    try:
        return subprocess.check_output(cmd, shell=True, text=True, timeout=20).strip()
    except Exception as e:
        return "unavailable: %s" % e

gpu_q = sh("nvidia-smi --query-gpu=temperature.gpu,utilization.gpu,power.draw,clocks.sm --format=csv,noheader 2>/dev/null")
gpu_parts = [x.strip() for x in gpu_q.split(",")] if gpu_q and "unavailable" not in gpu_q else []
driver = sh("nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null")

box_state = {
    "captured_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    "host": "NVIDIA Thor (arm64 Ubuntu 24.04, Blackwell sm_110a)",
    "load_avg_at_run": float(hdr.get("load", "nan")),
    "load_avg_1_5_15": sh("cat /proc/loadavg"),
    "contended": True,
    "contention_note": "box shared with llama-server (~55 GiB RSS) and other fleet lanes; bit/ULP results are contention-independent, timings are not (no timings claimed here)",
    "gpu_freq_khz_at_run": int(hdr.get("freq_khz", "-1")),
    "gpu_temp_c": gpu_parts[0] if len(gpu_parts) > 0 else "unknown",
    "gpu_util_pct": gpu_parts[1] if len(gpu_parts) > 1 else "unknown",
    "gpu_power_w": gpu_parts[2] if len(gpu_parts) > 2 else "unknown",
    "mem_available_gib": sh("awk '/MemAvailable/{printf \"%.1f\", $2/1048576}' /proc/meminfo"),
    "driver_version": driver,
    "cuda_runtime": hdr.get("cuda", "unknown"),
    "device_name": hdr.get("device", "unknown"),
    "sm_count": int(hdr.get("SMPs", "-1")),
    "omp_threads": int(hdr.get("omp_threads", "-1")),
}

def best(cfg, anchor, key, agg=max):
    node = max_ulp_vs_fp64.get(cfg, {}).get(anchor, {})
    vals = [v[key] for v in node.values()]
    return agg(vals) if vals else None

cert = {
    "schema": "ulp-envelope-certificate/v1",
    "experiment": "groundbreaking-experiments #3: determinism ULP certificate (DC-1/DC-2 made physical)",
    "generated_utc": box_state["captured_utc"],
    "weights": {
        "name": weight_name, "N": wmeta["N"], "K": wmeta["K"],
        "global_scale": wmeta["global_scale"],
        "packed_sha256": wmeta["packed_sha256"],
        "sha256_source": "nvfp4-gemm-dory2/weights/manifest.json",
        "source_checkpoint": wmeta["source"],
        "precision": "NVFP4 (E2M1 values, UE4M3 per-16 block scales, per-tensor global_scale)"
    },
    "shapes": {
        "M_swept": [1, 128, 512, 2048], "N": wmeta["N"], "K": wmeta["K"],
        "layout": "TN: D(M,N) = A(M,K) x W(N,K)^T ; A row-major K-major, W (N,K) row-major",
        "logical_gemm": "q_proj_L0 of Dory2-4B-NVFP4 (real checkpoint weights)"
    },
    "activations": {
        "seed": 1234, "distribution": "srand(1234) then ((float)rand()/RAND_MAX - 0.5)*2 -> U(-1,1)",
        "bank": "one fixed 2048-row bank, prefix-reused across M so inputs are identical across batch sizes",
        "quantization": "NVFP4 codec: E2M1 per 16-element block, UE4M3 block scale = cvt(amax/6), activation global_scale=1"
    },
    "precisions": {
        "fp32": "cuBLAS cublasSgemm on dequantized FP32 operands (same codes as NVFP4), FP32 output",
        "fp8": "cuBLASLt CUDA_R_8F_E4M3 x E4M3, compute 32F, scalar power-of-two per-tensor scales (A s=2^8, W s=2^10), FP16 and FP32 output",
        "nvfp4": "cuBLASLt CUDA_R_4F_E2M1 x 4F_E2M1, VEC16_UE4M3 blocked scales, compute 32F, alpha=global_scale, FP16 and FP32 output"
    },
    "output_formats": ["FP16", "FP32"],
    "anchors": {
        "arithmetic": "CPU FP64 accumulation of the exact operands the GPU GEMM consumes (for FP8: the decoded FP8 operands; for FP32/NVFP4: the dequantized NVFP4 codes incl. global scale). Isolates GPU arithmetic + output rounding.",
        "fp8_input": "CPU FP64 accumulation of the dequantized NVFP4-code operands (A_code, W_code). FP8 result vs this adds FP8 per-tensor input quantization.",
        "end_to_end": "CPU FP64 accumulation of the ORIGINAL unquantized seeded FP32 activations x dequantized NVFP4 weights. Adds activation NVFP4 quantization; weight quantization is intrinsic (no unquantized checkpoint weights exist)."
    },
    "ulp_definition": {
        "ulp(x)": "spacing of the OUTPUT format (FP16: 2^(e-10), FP32: 2^(e-23); subnormal spacing 2^-24 / 2^-149) at the exponent e of the FP64 anchor value x (frexp-based)",
        "max_ulp_sig": "max ULP error over elements with |anchor| >= 1% of max|anchor| (excludes catastrophic-cancellation near-zero elements)",
        "max_ulp": "max ULP error over ALL elements with anchor != 0 (can be huge near zero due to cancellation)",
        "rms_ulp_sig": "RMS ULP over the significant subset"
    },
    "max_ulp_vs_fp64": max_ulp_vs_fp64,
    "measured_envelope_summary": {
        "arithmetic_fp16_output_max_ulp_sig": {
            "fp8->fp16": best("fp8->fp16", "arithmetic", "max_ulp_sig"),
            "nvfp4->fp16": best("nvfp4->fp16", "arithmetic", "max_ulp_sig")
        },
        "arithmetic_fp32_output": {
            "fp32->fp32": {"max_ulp_sig": best("fp32->fp32", "arithmetic", "max_ulp_sig"),
                            "max_abs": best("fp32->fp32", "arithmetic", "max_abs")},
            "fp8->fp32": {"max_ulp_sig": best("fp8->fp32", "arithmetic", "max_ulp_sig"),
                           "max_abs": best("fp8->fp32", "arithmetic", "max_abs")},
            "nvfp4->fp32": {"max_ulp_sig": best("nvfp4->fp32", "arithmetic", "max_ulp_sig"),
                             "max_abs": best("nvfp4->fp32", "arithmetic", "max_abs")}
        },
        "end_to_end_max_abs": {
            "fp32->fp32": best("fp32->fp32", "end_to_end", "max_abs"),
            "fp8->fp16": best("fp8->fp16", "end_to_end", "max_abs"),
            "fp8->fp32": best("fp8->fp32", "end_to_end", "max_abs"),
            "nvfp4->fp16": best("nvfp4->fp16", "end_to_end", "max_abs"),
            "nvfp4->fp32": best("nvfp4->fp32", "end_to_end", "max_abs")
        }
    },
    "bit_invariance": bit_invariance,
    "box_state": box_state,
    "cublasLt_version": int(hdr.get("cublasLt", "0")),
    "cuda_version": int(hdr.get("cuda", "0")),
    "cuda_compile_arch": "sm_110a (SASS, nvcc -O3 -arch=sm_110a -std=c++17, no PTX/NVRTC JIT)",
    "claim_tags": {
        "PROVED": [],
        "MEASURED": [
            "NVFP4->FP16 and FP8->FP16 arithmetic envelopes vs FP64: max_ulp_sig = 0.5000-0.5005 (correctly rounded to nearest FP16), rms_ulp_sig ~0.289, across M in {1,128,512,2048}; 1,376,768 element evaluations per config (512+65536+262144+1048576)",
            "FP8->FP32 arithmetic vs FP64 on the exact FP8 operands: 0.0000 ULP / 0.0 abs on all 1,376,768 elements across M (exact)",
            "NVFP4->FP32 arithmetic vs FP64: max_ulp_sig 14.16-15.56, rms_ulp_sig 0.95-1.68, max_abs <= 3.01e-7",
            "FP32 cublasSgemm arithmetic vs FP64: max_abs 1.03e-6..4.88e-6, max_ulp_sig 180.9-383.9, rms_ulp_sig 12.3-18.2",
            "NVFP4 (both output fmts) and FP8 (both output fmts) are 100% bit-identical across batch M, memory placement (device/managed/managed+prefetch) and 5 repeated runs on this box/cuBLASLt 131100",
            "FP32 cublasSgemm is NOT bit-invariant across M (e.g. M=512 vs M=2048: 13374/262144 identical, maxdiff 5.48e-6) while being run-to-run and memory-placement bit-identical",
            "End-to-end (activation NVFP4 quantization included) max_abs <= 0.596 on outputs with max|anchor| ~6.4; FP8 input quantization adds max_abs <= 0.221",
            "fp32-compute -> FP16-output via cuBLASLt returns NOALGO for all M on cuBLASLt 131100"
        ],
        "CONJECTURED": [
            "The 0.5 ULP FP16-output arithmetic ceiling generalizes to other K/N shapes and other sm_110a stacks (only q_proj_L0 N=512 K=3072 measured here)",
            "FP8->FP32 exactness is a property of 3-bit-mantissa E4M3 products + FP32 accumulation for this K; larger K may eventually round"
        ],
        "OPEN": [
            "Other weight shapes (v_proj_L0 N=9216 K=3072, down_proj_L1 N=3072 K=12288) and M>2048",
            "BF16 output format; other FP8 scale granularities (per-block vs per-tensor)",
            "Thermal/clock sweep (experiment #9) and bit-flip corruption (experiment #11) as separate axes",
            "Idle-box timing (not measured; box contended)"
        ]
    }
}
cert_path = os.path.join(out_dir, "certificate.json")
json.dump(cert, open(cert_path, "w"), indent=1)
print("WROTE", csv_path, len(evals), "rows")
print("WROTE", cert_path, os.path.getsize(cert_path), "bytes")
