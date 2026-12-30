# Thermal determinism — does physics break the bits?

*2026-12-29 (22:54–23:12 AKST) on NVIDIA Thor (arm64 Ubuntu 24.04, 14 cores, Blackwell sm_110a, 20 SMs,
CUDA 13.5, driver 595.113, NV power mode MAXN). Experiment #9 in `groundbreaking-experiments.md`,
following #0 (`nvfp4-gemm-dory2.md`) which established batch-invariance at steady temperature.
All numbers below are real, unedited program output; raw CSV/JSON/logs sit beside this report in
`~/fleet-handoff/data/thermal-determinism/` and in the published `thermal-determinism/` subdir of SuperInstance/thor-metal.*

## Verdict (TL;DR)

**The output bits never flipped.** Across **143 samples / 1,144 identical NVFP4 GEMM runs /
299,892,736 element bit-comparisons**, every 512×512 FP16 output buffer had the same SHA-256
(`ac19e812b6b035542e87c98920a0519cad09efadb9330bf5e6a6ae8b453d31d1`) as the baseline — while the junction
temperature swept **45.06 → 73.25 °C**, VDD_GPU power swept **13.38 → 59.78 W** (sample instants;
25.96 → 61.33 W across burn slices), VDD_CPU_SOC_MSS swept **9.84 → 31.46 W**, and 1-min loadavg ranged
**4.88 → 18.49**. **Thermal determinism envelope: Tj ∈ [45.06, 73.25] °C, f_GPC = 1575 MHz fixed,
P_GPU ∈ [13.38, 59.78] W, 1,144 runs, 0 bit flips.**

**DVFS caveat (OPEN):** the exposed GPU clocks never moved — `gpu-gpc-0/cur_freq` read **1575000000 kHz**
and `gpu-nvd-0/cur_freq` read **315000000 kHz** in every sample and every burn slice (1 distinct value each).
So the cross-clock-state half of the question could not be exercised on this box with the `nvhost_podgov`
governor: no frequency step was ever observed to compare bits across. That remains OPEN, and is the
main thing the envelope does **not** certify.

## Certificate (MEASURED)

```json
{
  "certificate": "THERMAL_DETERMINISM_ENVELOPE",
  "verdict": "INVARIANT",
  "bit_flips": 0,
  "samples": 143,
  "gemm_runs": 1144,
  "bit_comparisons": 299892736,
  "distinct_output_hashes": 1,
  "envelope_measured": {
    "T_tj_C": [45.062, 73.25],
    "T_gpu_zone_C": [45.0, 73.25],
    "T_cpu_zone_C": [44.687, 69.125],
    "freq_gpc_khz": [1575000000, 1575000000],
    "freq_nvd_khz": [315000000, 315000000],
    "dvfs_steps_observed": false,
    "VDD_GPU_W_sample": [13.38, 59.78],
    "VDD_GPU_W_during_burn": [25.96, 61.33],
    "VDD_CPU_SOC_MSS_W_sample": [9.84, 31.46],
    "VIN_SYS_5V0_W_sample": [8.04, 13.9],
    "loadavg_1min": [4.88, 18.49]
  },
  "safety": {"heating_ceiling_tj_C": 70.0, "hard_max_any_zone_C": 90.0, "our_burn_guard_aborts": 2}
}
```

Full JSON: `envelope_combined.json` (both sweeps) and `envelope.json` (sweep 3 only). Certificate line:
**{T_min..T_max = 45.06..73.25 °C (Tj; gpu-zone 45.0..73.25), f = 1575 MHz (gpc) / 315 MHz (nvd) constant,
P_VDD_GPU = 13.38..59.78 W sample / 25.96..61.33 W burn slices, 1,144 runs × 262,144 FP16 outputs,
0 bit flips, output sha256 = ac19e812…d31d1}**.

## Setup / method

- **Workload (identical every run):** the validated dory2 harness conventions (TN layout, blocked UE4M3
  scales, 128×4 tiles, D = FP16, compute 32F, `alpha` = checkpoint global scale 1.031785e-04), real
  `q_proj_L0` weights (N=512, K=3072) from `~/fleet-handoff/data/nvfp4-gemm-dory2/weights/`, fixed
  activations (`srand(1234)` U(−1,1), NVFP4-quantized with the same codec), **M = 512**.
  Compiled SASS (`nvcc -O3 -arch=sm_110a -std=c++17 -lcublasLt -lcublas`), no PTX/NVRTC JIT.
- **Harness** `thermal_gemm.cu` (extends `dory2_gemm.cu`):
  - `dump` → writes the 524,288-byte raw FP16 output of one GEMM as the baseline; the harness's
    embedded SHA-256 was cross-checked against `sha256sum` on that file (identical).
  - `sample <w> 512 8 baseline.bin` → 8 back-to-back GEMMs in one process, sync + host copy + SHA-256
    of the raw bits after **each** run, raw uint16 bit-compare against the baseline file (reports
    `diff_elems`, `maxdiff`, `first_diff`), and records all 5 thermal zones, both GPU devfreq
    clocks, VDD_GPU (in1×curr1), VDD_CPU_SOC_MSS (in2×curr2), VIN_SYS_5V0 (in3×curr3), loadavg.
  - `burn` → GPU FMA kernel; `burn_tc` → FP16 `cublasGemmEx` 4096³ loop; `burn_nvfp4` → loops the
    resolved NVFP4 GEMM itself (heating only; samples are separate processes). All burn modes read zones
    every ~100 ms and abort if any zone ≥ ceiling.
- **Load used for heating:** measured power on VDD_GPU — idle 13.8 W, FMA burn 20–21 W, FP16 4096³ burn
  22–25 W, NVFP4-loop burn **30–60 W** → the NVFP4 loop was used as the heater (4 s slices) together with
  `yes` CPU stress on 12 cores (interleaved).
- **Runner** `run_thermal_sweep.py`: cold samples → heat loop (burn slice + sample) → plateau (top-up
  burns only if Tj < 63 °C) → cooldown (CPU stress stopped, no GPU burn), all stress children killed in
  `finally`. CSV row per sample; every sample = 8 GEMMs.
- **Sensor units finding:** `hwmon6` `in*_input` is **mV**, `curr*_input` is **mA**; power = product.
  (VDD_GPU 19.68 V × 0.70 A = 13.8 W idle matches `nvidia-smi`'s 13.78 W, so the "uW" hint in the brief was
  really mV·mA = µW, computed correctly.)

## Sweeps

| sweep | time (AKST) | samples | runs | Tj range (°C) | VDD_GPU (W) | loadavg | flips |
|---|---|---|---|---|---|---|---|
| 1 (`sweep1_full.csv`) | 22:54:47–23:01:59 (431.6 s) | 83 | 664 | 45.06 → 69.75 | 13.38 → 57.81 | 5.52 → 18.49 | 0 |
| 3 (`sweep.csv`) | 23:06:14–23:11:31 (317.1 s) | 60 | 480 | 60.69 → 73.25 | 14.56 → 59.78 | 4.88 → 16.25 | 0 |
| **combined** | | **143** | **1,144** | **45.06 → 73.25** | **13.38 → 59.78** | **4.88 → 18.49** | **0** |

Sweep 1 is a complete **cold → heat → plateau → cooldown** run (phases: 5 cold / 39 heat / 23 plateau /
16 cooldown). Sweep 3 was started while *another lane was already burning the GPU*, so its "cold" was
60–66 °C; its own heater aborted at the ceiling within ~40 s and it spent 27 plateau + 20 cooldown
samples in the 60.7–73.25 °C band under continued external contention. Phase breakdown of the pool:
cold 10 samples (45.06–66.41 °C), heat 47 (50.16–67.22), plateau 50 (62.31–72.53), cooldown 36 (58.09–73.25).
72 of 143 samples were at Tj ≥ 65 °C; 14 were at Tj > 70 °C.

### Unedited raw CSV excerpts (sweep 3, `sweep.csv`)

```csv
phase,ts_ms,sha256,reps,distinct_hashes,intra_reps_diff,gemm_us_med,diff_elems,maxdiff,first_diff,total_elems,tj_mC,gpu_mC,cpu_mC,soc012_mC,soc345_mC,freq_gpc_khz,freq_nvd_khz,vdd_mV,curr_mA,power_W,vddcpu_mV,currcpu_mA,p_cpu_soc_W,v5v0_mV,i5v0_mA,p_5v0_W,loadavg
cold,1798617985249,ac19e812b6b035542e87c98920a0519cad09efadb9330bf5e6a6ae8b453d31d1,8,1,0,1335.6,0,0.000e+00,-1,262144,60968,60031,60468,60968,59031,1575000000,315000000,19680,800,15.74,19672,680,13.38,5096,1900,9.68,4.88
heat,1798618005130,ac19e812b6b035542e87c98920a0519cad09efadb9330bf5e6a6ae8b453d31d1,8,1,0,1867.3,0,0.000e+00,-1,262144,63656,61000,63656,63562,60437,1575000000,315000000,19672,960,18.89,19664,1480,29.10,5096,1780,9.07,8.65
plateau,1798618041947,ac19e812b6b035542e87c98920a0519cad09efadb9330bf5e6a6ae8b453d31d1,8,1,0,4169.3,0,0.000e+00,-1,262144,66906,66906,66406,65656,66062,1575000000,315000000,19664,2760,54.27,19648,1360,26.72,5096,1820,9.27,12.57
cooldown,1798618120955,ac19e812b6b035542e87c98920a0519cad09efadb9330bf5e6a6ae8b453d31d1,8,1,0,3686.7,0,0.000e+00,-1,262144,67875,67875,65250,63875,67656,1575000000,315000000,19664,2780,54.67,19648,800,15.72,5104,2460,12.56,12.93
cooldown,1798618242124,ac19e812b6b035542e87c98920a0519cad09efadb9330bf5e6a6ae8b453d31d1,8,1,0,4284.6,0,0.000e+00,-1,262144,63968,63968,62500,61593,63562,1575000000,315000000,19672,1580,31.08,19672,680,13.38,5104,2400,12.25,5.88
```

Sweep 1 cold→heat→plateau excerpt (`sweep1_full.csv`; tj_mC/gpu_mC/cpu_mC were recovered from the
runner stdout capture — see methodology note):

```csv
phase,ts_ms,sha256,reps,distinct_hashes,intra_reps_diff,gemm_us_med,diff_elems,maxdiff,first_diff,total_elems,freq_gpc_khz,freq_nvd_khz,vdd_mV,curr_mA,power_W,vddcpu_mV,currcpu_mA,p_cpu_soc_W,v5v0_mV,i5v0_mA,p_5v0_W,loadavg,tj_mC,gpu_mC,cpu_mC
cold,1798617297790,ac19e812b6b035542e87c98920a0519cad09efadb9330bf5e6a6ae8b453d31d1,8,1,0,1900.7,0,0.000e+00,-1,262144,1575000000,315000000,19672,760,14.95,19672,700,13.77,5096,1840,9.38,6.39,45968,45031,46000
heat,1798617370210,ac19e812b6b035542e87c98920a0519cad09efadb9330bf5e6a6ae8b453d31d1,8,1,0,2850.6,0,0.000e+00,-1,262144,1575000000,315000000,19664,1120,22.02,19664,1600,31.46,5104,2080,10.62,15.22,56187,53250,56156
heat,1798617503629,ac19e812b6b035542e87c98920a0519cad09efadb9330bf5e6a6ae8b453d31d1,8,1,0,3471.1,0,0.000e+00,-1,262144,1575000000,315000000,19664,2860,56.24,19640,1520,29.85,5104,2300,11.74,18.06,67218,67218,64562
plateau,1798617532491,ac19e812b6b035542e87c98920a0519cad09efadb9330bf5e6a6ae8b453d31d1,8,1,0,4880.9,0,0.000e+00,-1,262144,1575000000,315000000,19664,2880,56.63,19640,1560,30.64,5104,2440,12.45,17.78,68468,68468,65812
plateau,1798617559285,ac19e812b6b035542e87c98920a0519cad09efadb9330bf5e6a6ae8b453d31d1,8,1,0,2034.7,0,0.000e+00,-1,262144,1575000000,315000000,19664,980,19.27,19664,1580,31.07,5104,2020,10.31,17.50,62656,60312,62656
cooldown,1798617657008,ac19e812b6b035542e87c98920a0519cad09efadb9330bf5e6a6ae8b453d31d1,8,1,0,4371.6,0,0.000e+00,-1,262144,1575000000,315000000,19664,2760,54.27,19656,780,15.33,5104,2400,12.25,7.79,68000,68000,62125
```

### Unedited burn-log excerpts (`sweep1.log`, `sweep.log`)

```
# sweep start 2026-12-29T22:54:47.695587
# ceilings_mC {'cpu-thermal': 90000, 'tj-thermal': 70000, 'soc012-thermal': 90000, 'gpu-thermal': 90000, 'soc345-thermal': 90000}
# trip_points_mC {'cpu-thermal': [114500, 109000], 'tj-thermal': [100000, 91000, 86000, 80000, 114500], 'gpu-thermal': [114500, 109000], 'soc012-thermal': [114500, 109000], 'soc345-thermal': [114500, 109000]}
# weight=/home/caseydigennaro/fleet-handoff/data/nvfp4-gemm-dory2/weights/q_proj_L0 M=512 reps=8 heat_max=300s plateau=70s cooldown=130s burn_slice=4000ms cpu_cores=12
# PHASE cold
# PHASE heat
BURNF4_SLICE 0 BURNF4 elapsed_ms=4001 iters=170200 aborted=0 max_tj_mC=53000 end_tj_mC=50687 freq_gpc_khz=1575000000 power_W=32.64
...
BURNF4_SLICE 39 BURNF4 elapsed_ms=3719 iters=114600 aborted=1 max_tj_mC=70218 end_tj_mC=70218 freq_gpc_khz=1575000000 power_W=61.33
...
# sweep end 2026-12-29T23:01:59.339821 total_s=431.6
```

Sweep 3's own heat abort (safety guard firing at the 70 °C ceiling):

```
BURNF4_SLICE 8 BURNF4 elapsed_ms=1341 iters=34000 aborted=1 max_tj_mC=70593 end_tj_mC=70593 freq_gpc_khz=1575000000 power_W=60.15
# HEAT ABORT reported by burn guard
# PHASE plateau
[plateau] tj=65468 gpu=65531 cpu=65437 f=1575000000 Pgpu=53.46W Pcpusoc=27.51W load=11.39 sha=ac19e812b6b0 diff=0 distH=1
```

(Sweep 3 posted its 70–73.25 °C numbers **after** this abort, i.e. with our heater OFF — see contention.)

## What the flips test actually checked

- Each sample = 8 independent GEMM invocations; for each invocation the full 524,288 output bytes were
  SHA-256 hashed and raw-compared (uint16 bit patterns) to the baseline file. `diff_elems=0`,
  `maxdiff=0.000e+00`, `distinct_hashes=1`, `intra_reps_diff=0` on every one of the 143 samples.
- Totals: 143 samples × 8 = 1,144 runs; 1,144 × 262,144 = **299,892,736 element comparisons**;
  distinct outputs across all runs and all phases = **1**.
- Both sweep CSVs and the recovered sweep 1 temperatures agree with the committed baseline hash
  (`baseline_M512_qproj.bin`, 524,288 bytes, sha256 `ac19e812…d31d1`).
- **No flips → no temp/freq correlation to characterize.** Nothing at DVFS/clock transitions, heating
  ramps, burn-to-sample transitions, or plateau oscillations changed a single bit.

## DVFS / clock states (question 4)

Observed frequency set across all 143 samples **and** all burn-slice lines:
`gpu-gpc-0/cur_freq ∈ {1575000000 kHz}`, `gpu-nvd-0/cur_freq ∈ {315000000 kHz}` — i.e. **zero DVFS steps**.
`available_frequencies` for `gpu-gpc-0` lists 54 MHz … 1575 MHz in 9 MHz steps and the governor is
`nvhost_podgov`, but under our burn, CPU stress, the other lanes' load, and idle cooldown the exposed clock
stayed pinned at the top step. Therefore: **bits are invariant across the observed thermal and power
envelope at a single clock state**; invariance across distinct GPU clock states is **OPEN** (requires
forcing `devfreq` `min_freq`/`max_freq` or a workload that actually moves the SM clock; not attempted here).

## Safety

- Trip points read before heating. `tj-thermal` has five: **80, 86, 91, 100, 114.5 °C**; the other zones have
  109 / 114.5 °C. Applying the instructed rule (*abort heating if any zone ≥ 90 °C or within 10 °C of
  its trip point*) per zone gives a **heating ceiling of 70 °C on `tj-thermal`** (binding), 90 °C on the rest.
  Implemented twice: the Python runner checks all zones before each burn slice, and the C++ burn kernel
  re-reads all five zones every ~100 ms and self-aborts (`aborted=1`). It fired twice
  (sweep 1 slice 39 at 70.218 °C; sweep 3 slice 8 at 70.593 °C), and once on the discarded hot-start
  attempt (70.187 °C at slice 0).
- Peak temperature recorded anywhere: **73.25 °C Tj** (sweep 3 cooldown sample, 55.06 W from another lane's
  GPU burn, our heater off). Never within 6.75 °C of the 80 °C trip, never ≥ 90 °C.
- Burn slices are 4 s (and 2.5 s during plateau top-ups); CPU stress was 12 `yes` processes on the 14-core box.
- Cleanup verified after every run: `yes` count 0, `thermal_gemm` count 0, runner exited (sweep 1: 431.6 s,
  sweep 3: 317.1 s, both < 15 min). **No effort was made to touch any other process** (llama-server etc.).

## Contention note (important for interpretation)

- **The box was contended throughout**: two `llama-server` processes (~22.3 and ~24.0 GiB) plus other
  fleet lanes were resident; 1-min loadavg ranged 4.88–18.49; MemAvailable ~53 GiB.
- **A concurrent lane was running its own heavy GPU burn during ~23:04–23:12**: with none of our
  processes alive, VDD_GPU read **53–60 W** (vs 13.8 W idle) and Tj oscillated 57–70 °C. Consequences:
  (a) sweep 3 could not start cold (cold samples were 60.8–66.4 °C); (b) sweep 3's 70–73.25 °C samples
  reflect that external load, not our heater (our heat guard had aborted at 70.59 °C and no
  `PLATEAU_BURN` line exists in `sweep.log`); (c) the true cold floor of the box during this session is
  ~45 °C, not the ~42.5 °C seen when idle.
- **Absolute timings are contention-confounded and NOT a result**: `gemm_us_med` ranged 205–8,047 µs
  (median 3,533 µs) versus the 7 µs recorded in experiment #0 on a quieter box — a 30–1000× slowdown from
  CPU oversubscription. The robust deliverable is the **bit comparison**, which is timing-independent.
- Other lanes' presence *helps* the thermal sweep (it pushed the top of the envelope from 69.75 °C to
  73.25 °C without our heater) but makes the cold end and the DVFS picture less controllable.

## Methodology notes (mistakes caught before publishing)

1. **CSV header-key mismatch (sweep 1).** The runner wrote temperature values under `tj_mC`/`gpu_mC`/`cpu_mC`
   while the CSV header generator emitted `tj_thermal_mC`… → those columns were blank in `sweep1.csv`.
   Fixed in the runner (`run_thermal_sweep.py` now logs the sample line to the log file too) and verified
   with sweep 3. Sweep 1's temperatures were recovered into `sweep1_full.csv` from the runner's captured
   stdout (`sweep1_stdout.txt`) by `recover_sweep1.py`, which checks phase + sha256 + diff + distinct
   count row-for-row (all 83 match) before placing the values; the raw values are unedited.
2. **Hot-start re-run discarded.** A second attempt was started before the box had cooled from sweep 1;
   its very first burn slice hit the 70 °C guard (`aborted=1 max_tj_mC=70187`). It was killed (leaving no
   stress processes) and kept as `sweep2_hotstart.csv/.log` (9 samples, all the same hash, 0 diffs).
3. **Power units.** First version printed `in1_input` (mV) as if it were power; corrected to
   `in1*curr1` (mV·mA = µW) and validated against `nvidia-smi`'s 13.78 W at 19.672 V × 0.700 A.
4. **SHA-256 self-check.** The harness's embedded SHA-256 matched `sha256sum` on the dumped baseline.

## Claim tags

- **PROVED (within the measured envelope, exhaustive per-run compare):** every one of 1,144 NVFP4 GEMM
  runs at M=512 on q_proj_L0 produced bit-identical FP16 outputs (299,892,736 element comparisons, 0 diffs,
  single SHA-256) across Tj 45.06–73.25 °C, VDD_GPU 13.38–59.78 W (25.96–61.33 W burn slices),
  VDD_CPU_SOC 9.84–31.46 W, loadavg 4.88–18.49, with the GPU clock pinned at 1575 MHz (gpc) / 315 MHz (nvd).
- **MEASURED:** heating power ladder on this box: idle 13.8 W → FMA burn 20–21 W → FP16 4096³ burn 22–25 W →
  NVFP4-loop burn 30–60 W; heating rate ~0.1–0.2 °C/s net with 12-core CPU stress + NVFP4 burn on a
  well-cooled contended box; peak Tj 73.25 °C; clock set never varied (0 DVFS steps); gemm latency under
  contention 205–8,047 µs (not a clean timing).
- **MEASURED:** the trip-aware guard worked (3 aborts, `aborted=1`, at 70.19–70.59 °C), and the box's
  `tj-thermal` trip points are 80/86/91/100/114.5 °C (so the 70 °C ceiling, not 90 °C, is the binding safety limit).
- **CONJECTURED (mechanism, not tested above the envelope):** bits are insensitive to temperature/power
  because the cuBLASLt FP4 tensor-core kernel's data path is fully digital and deterministic at a fixed
  clock and launch grid; thermal effects perturb latency/voltage margins, not arithmetic results, unless a
  timing/ECC/undervoltage margin is actually violated (not approached here — 6.75 °C from the nearest trip).
- **OPEN:** (a) bit-invariance across distinct GPU clock states or after a DVFS step (no steps observed;
  no clock forcing attempted); (b) temperatures above 73.25 °C and within ~10 °C of trips, sustained soaks
  (minutes–hours) where silent data corruption (SDC) could occur; (c) other shapes (N=9216, K=12288),
  other M, BF16 output, managed memory under heat; (d) whether a forced `nvpmodel` / low-power mode
  (different clock/voltage operating point) flips any bit; (e) SDC rate estimate (this sweep bounds it at
  0 flips in 299.9M element-comparisons within the envelope, i.e. < ~1e-8 per element at 95% confidence by
  the rule of three, but does not measure a rate at thermal extremes).

## Files (source of truth: `~/fleet-handoff/data/thermal-determinism/`; published in SuperInstance/thor-metal `thermal-determinism/`)

- `thermal_gemm.cu` — harness (dump / sample / burn / burn_tc / burn_nvfp4), SHA-256, raw bit compare, sensors.
- `run_thermal_sweep.py` — phase orchestrator + trip-aware safety + CPU stress + CSV/log.
- `analyze_sweep.py` — per-CSV envelope (`envelope.json`); `combine_envelopes.py` — both sweeps (`envelope_combined.json`).
- `recover_sweep1.py` — verified temperature-column recovery for sweep 1 (`sweep1_full.csv`).
- `sweep1_full.csv`, `sweep1.csv`, `sweep1.log`, `sweep1_stdout.txt` — sweep 1 raw data (664 runs).
- `sweep.csv`, `sweep.log` — sweep 3 raw data (480 runs); `sweep2_hotstart.csv/.log` — discarded hot-start attempt.
- `envelope.json`, `envelope_combined.json` — certificates. Binaries (`thermal_gemm`) and the 512 KiB baseline
  dump (`baseline_M512_qproj.bin`, sha256 `ac19e812…d31d1`) are local-only, not committed.

`Publish`: SuperInstance/thor-metal subdir `thermal-determinism/` (code + report + results, no binaries).
