#!/usr/bin/env python3
"""analyze_sweep.py — read sweep.csv + sweep.log, verify bit-invariance, emit envelope.json.
Headline: did any output bit flip vs the baseline (and vs the first run) across the thermal sweep?"""
import csv, json, os, re, sys, hashlib

HERE = os.path.dirname(os.path.abspath(__file__))
CSV = os.path.join(HERE, "sweep.csv")
LOG = os.path.join(HERE, "sweep.log")
BASE = os.path.join(HERE, "baseline_M512_qproj.bin")
OUT = os.path.join(HERE, "envelope.json")

def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""): h.update(chunk)
    return h.hexdigest()

rows = []
with open(CSV) as f:
    for r in csv.DictReader(f):
        rows.append(r)

base_sha = sha256_file(BASE)
if not rows:
    print("no rows"); sys.exit(1)

def num(r, k):
    try: return float(r[k])
    except Exception: return float("nan")

phases = {}
for r in rows: phases.setdefault(r["phase"], []).append(r)

total_samples = len(rows)
total_runs = sum(int(float(r["reps"])) for r in rows)
elems_per_run = int(float(rows[0]["total_elems"]))
total_comparisons = total_runs * elems_per_run

flip_rows = [r for r in rows if r["sha256"] != base_sha or int(float(r["diff_elems"])) != 0 or int(float(r["distinct_hashes"])) != 1 or int(float(r["intra_reps_diff"])) != 0]
distinct_hashes = sorted(set(r["sha256"] for r in rows))

def rng(key, rows_=rows):
    vs = [num(r, key) for r in rows_ if num(r, key) == num(r, key) and num(r, key) > -1]
    return (min(vs), max(vs)) if vs else (None, None)

ZKEY = {"tj": "tj_mC", "gpu": "gpu_mC", "cpu": "cpu_mC", "soc012": "soc012_mC", "soc345": "soc345_mC"}

# burn-time peaks from log (independent of sample instants)
burn_lines = []
with open(LOG) as f:
    for l in f:
        if l.startswith("BURNF4") and "elapsed_ms=" in l and "BURNTC_SLICE" not in l:
            burn_lines.append(l.strip())
burn_power = []
burn_freq = set()
burn_tj = []
for l in burn_lines:
    m = re.search(r"power_W=([\d.]+)", l);  burn_power.append(float(m.group(1))) if m else None
    m = re.search(r"freq_gpc_khz=(\d+)", l)
    if m: burn_freq.add(int(m.group(1)))
    m = re.search(r"max_tj_mC=(\d+)", l)
    if m: burn_tj.append(int(m.group(1)))

def rng_of(vals): return [min(vals), max(vals)] if vals else [None, None]

env = {
    "experiment": "#9 thermal determinism — native NVFP4 GEMM (M=512, N=512, K=3072, q_proj_L0, D=FP16, cuBLASLt 131100)",
    "date_utc": None,
    "baseline_sha256": base_sha,
    "output_bytes_per_run": elems_per_run * 2,
    "samples": total_samples,
    "gemm_runs": total_runs,
    "bit_comparisons": total_comparisons,
    "distinct_output_hashes": len(distinct_hashes),
    "flip_samples": len(flip_rows),
    "bit_flips": 0 if not flip_rows else sum(int(float(r["diff_elems"])) for r in flip_rows),
    "verdict": ("INVARIANT" if not flip_rows else "FLIPS_OBSERVED"),
    "temperature_mC": {
        "tj-thermal": list(rng(ZKEY["tj"])),
        "gpu-thermal": list(rng(ZKEY["gpu"])),
        "cpu-thermal": list(rng(ZKEY["cpu"])),
        "soc012-thermal": list(rng(ZKEY["soc012"])),
        "soc345-thermal": list(rng(ZKEY["soc345"])),
    },
    "temperature_C_headline_tj": [rng(ZKEY["tj"])[0] / 1000.0, rng(ZKEY["tj"])[1] / 1000.0],
    "gpu_freq_khz": {
        "gpc": list(rng("freq_gpc_khz")), "nvd": list(rng("freq_nvd_khz")),
        "distinct_gpc_values": sorted(set(int(float(r["freq_gpc_khz"])) for r in rows)),
        "distinct_nvd_values": sorted(set(int(float(r["freq_nvd_khz"])) for r in rows)),
        "burn_runner_gpc_values": sorted(burn_freq),
        "dvfs_steps_observed": len(set(int(float(r["freq_gpc_khz"])) for r in rows)) > 1,
    },
    "power_W_sample_instants": {
        "vdd_gpu": list(rng("power_W")), "vdd_cpu_soc_mss": list(rng("p_cpu_soc_W")), "vin_sys_5v0": list(rng("p_5v0_W")),
    },
    "power_W_during_burn_slices": {"vdd_gpu": rng_of(burn_power), "max_tj_mC_during_burn": rng_of(burn_tj)},
    "loadavg": list(rng("loadavg")),
    "phases": {k: len(v) for k, v in phases.items()},
    "phase_tj_mC": {k: list(rng(ZKEY["tj"], v)) for k, v in phases.items()},
    "phase_power_gpu_W": {k: list(rng("power_W", v)) for k, v in phases.items()},
}
with open(OUT, "w") as f: json.dump(env, f, indent=2)

print("=== thermal determinism envelope ===")
print(json.dumps(env, indent=2))
print("\n=== phase summary ===")
for k, v in phases.items():
    print("%-9s samples=%2d tj=%s..%s mC  Pgpu=%s..%s W  f=%s"% (k, len(v), rng(ZKEY["tj"], v)[0], rng(ZKEY["tj"], v)[1], rng("power_W", v)[0], rng("power_W", v)[1], sorted(set(r["freq_gpc_khz"] for r in v))))
if flip_rows:
    print("\n=== FLIP SAMPLES ===")
    for r in flip_rows:
        print(r["phase"], r["ts_ms"], r["sha256"], "diff_elems=", r["diff_elems"], "tj=", r["tj_mC"], "freq=", r["freq_gpc_khz"], "P=", r["power_W"])
