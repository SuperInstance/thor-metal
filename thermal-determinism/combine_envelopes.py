#!/usr/bin/env python3
"""combine_envelopes.py — merge the two complete sweeps (sweep1_full.csv = 2026-12-29 22:54, sweep.csv = 23:06)
into one thermal-determinism envelope certificate: envelope_combined.json.
Both sweeps: identical NVFP4 GEMM (M=512 q_proj_L0), 8 back-to-back GEMMs per sample, raw bit compare vs baseline."""
import csv, json, re, os, hashlib
HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE)

def load(name, tag, log):
    rows = list(csv.DictReader(open(name)))
    for r in rows: r["_sweep"] = tag
    burn = []
    for l in open(log):
        if "BURNF4" in l and "elapsed_ms=" in l:
            p = re.search(r"power_W=([\d.]+)", l); t = re.search(r"max_tj_mC=(\d+)", l); f = re.search(r"freq_gpc_khz=(\d+)", l)
            burn.append({"power_W": float(p.group(1)), "max_tj_mC": int(t.group(1)), "freq_gpc_khz": int(f.group(1)), "aborted": "aborted=1" in l})
    return rows, burn

rows1, burn1 = load("sweep1_full.csv", "sweep1_2254", "sweep1.log")
rows3, burn3 = load("sweep.csv", "sweep3_2306", "sweep.log")
rows = rows1 + rows3
burn = burn1 + burn3

base_sha = hashlib.sha256(open("baseline_M512_qproj.bin", "rb").read()).hexdigest()
def rng(key, rs=rows):
    vs = [float(r[key]) for r in rs if r.get(key) not in ("", None)]
    return [min(vs), max(vs)] if vs else [None, None]

all_sha = sorted(set(r["sha256"] for r in rows))
flip_rows = [r for r in rows if r["sha256"] != base_sha or int(r["diff_elems"]) != 0 or int(r["distinct_hashes"]) != 1 or int(r["intra_reps_diff"]) != 0]
runs = sum(int(r["reps"]) for r in rows)
elems = int(float(rows[0]["total_elems"]))
freq_gpc = sorted(set(int(r["freq_gpc_khz"]) for r in rows)) + [b["freq_gpc_khz"] for b in burn]
freq_nvd = sorted(set(int(r["freq_nvd_khz"]) for r in rows))

cert = {
  "certificate": "THERMAL_DETERMINISM_ENVELOPE",
  "experiment": "#9 thermal determinism - native NVFP4 GEMM",
  "workload": {"gemm": "cuBLASLt 131100, A/B NVFP4 (E2M1 + UE4M3 block scales), D FP16, compute 32F, TN",
               "weight": "q_proj_L0 N=512 K=3072 (Dory2.0-4B-NVFP4, global_scale 1.031785e-04)",
               "M": 512, "fixed_inputs": "srand(1234) U(-1,1), NVFP4-quantized with same codec; one fixed M=512 prefix",
               "output_bytes": elems * 2, "output_sha256_baseline": base_sha},
  "verdict": "INVARIANT" if not flip_rows else "FLIPS_OBSERVED",
  "bit_flips": 0 if not flip_rows else sum(int(r["diff_elems"]) for r in flip_rows),
  "samples": len(rows), "gemm_runs": runs, "bit_comparisons": runs * elems,
  "distinct_output_hashes": len(all_sha),
  "envelope_measured": {
    "T_tj_C": [rng("tj_mC")[0] / 1000.0, rng("tj_mC")[1] / 1000.0],
    "T_gpu_zone_C": [rng("gpu_mC")[0] / 1000.0, rng("gpu_mC")[1] / 1000.0],
    "T_cpu_zone_C": [rng("cpu_mC")[0] / 1000.0, rng("cpu_mC")[1] / 1000.0],
    "T_soc012_C": [rng("soc012_mC")[0] / 1000.0, rng("soc012_mC")[1] / 1000.0],
    "T_soc345_C": [rng("soc345_mC")[0] / 1000.0, rng("soc345_mC")[1] / 1000.0],
    "freq_gpc_khz": [min(freq_gpc), max(freq_gpc)],
    "freq_nvd_khz": [min(freq_nvd), max(freq_nvd)],
    "dvfs_steps_observed": len(set(freq_gpc)) > 1,
    "VDD_GPU_W_sample": rng("power_W"),
    "VDD_GPU_W_during_burn": [min(b["power_W"] for b in burn), max(b["power_W"] for b in burn)],
    "VDD_CPU_SOC_MSS_W_sample": rng("p_cpu_soc_W"),
    "VIN_SYS_5V0_W_sample": rng("p_5v0_W"),
    "loadavg_1min": rng("loadavg"),
    "max_tj_during_burn_slices_C": [min(b["max_tj_mC"] for b in burn) / 1000.0, max(b["max_tj_mC"] for b in burn) / 1000.0],
  },
  "safety": {"heating_ceiling_tj_C": 70.0, "hard_max_any_zone_C": 90.0,
             "trip_points_mC": {"tj-thermal": [80000, 86000, 91000, 100000, 114500], "gpu-thermal": [109000, 114500], "cpu-thermal": [109000, 114500], "soc012-thermal": [109000, 114500], "soc345-thermal": [109000, 114500]},
             "our_burn_guard_aborts": sum(1 for b in burn if b["aborted"]),
             "note": "ceiling = min(90 C, min_trip - 10 C) per zone; tj-thermal min trip 80 C => 70 C heating ceiling. Sweep 3 posted 72.5-73.25 C only while our heater was OFF (another lane's GPU burn); still 6.75 C below the 80 C trip and below 90 C."},
  "sweeps": {
    "sweep1_2254": {"csv": "sweep1_full.csv", "log": "sweep1.log", "samples": len(rows1), "runs": sum(int(r["reps"]) for r in rows1),
                    "T_tj_C": [rng("tj_mC", rows1)[0] / 1000.0, rng("tj_mC", rows1)[1] / 1000.0],
                    "VDD_GPU_W": rng("power_W", rows1), "loadavg": rng("loadavg", rows1),
                    "phases": {p: sum(1 for r in rows1 if r["phase"] == p) for p in ["cold", "heat", "plateau", "cooldown"]},
                    "note": "full cold(45.06 C)->heat->plateau->cooldown; temperature columns recovered from the runner stdout capture (sweep1_stdout.txt) because the first CSV header had a key mismatch (values verified row-for-row against phase+sha256)."},
    "sweep3_2306": {"csv": "sweep.csv", "log": "sweep.log", "samples": len(rows3), "runs": sum(int(r["reps"]) for r in rows3),
                    "T_tj_C": [rng("tj_mC", rows3)[0] / 1000.0, rng("tj_mC", rows3)[1] / 1000.0],
                    "VDD_GPU_W": rng("power_W", rows3), "loadavg": rng("loadavg", rows3),
                    "phases": {p: sum(1 for r in rows3 if r["phase"] == p) for p in ["cold", "heat", "plateau", "cooldown"]},
                    "note": "sweep started hot (~60-66 C cold) because another lane was burning the GPU; our heat guard aborted at tj 70.59 C; plateau/cooldown recorded under continued external GPU contention."},
  },
  "phase_breakdown": {p: {"samples": sum(1 for r in rows if r["phase"] == p), "T_tj_C": [rng("tj_mC", [r for r in rows if r["phase"] == p])[0] / 1000.0, rng("tj_mC", [r for r in rows if r["phase"] == p])[1] / 1000.0]} for p in ["cold", "heat", "plateau", "cooldown"]},
}
json.dump(cert, open("envelope_combined.json", "w"), indent=2)
print(json.dumps(cert, indent=2))
