# Native NVFP4 GEMM on Thor — real Dory2-4B weights, correctness, and batch-invariance

*2026-12-29, run directly by the orchestrator (the cheap-model lanes died on a MiniMax Token Plan limit).
Zero-download: weights come from the on-disk `~/models/Dory2.0-4B-NVFP4` checkpoint (3.3 GB, mixed
NVFP4/MXFP8/BF16, ModelOpt-style `weight_scale_2` global scales). Experiment #0 in
`groundbreaking-experiments.md`. All numbers below are real unedited program output; logs are committed
alongside this report.*

## Setup

- NVIDIA Thor, cc 11.0 (sm_110a), 20 SMs, CUDA 13.5, cuBLASLt **131100**, driver 595.113. Compiled SASS
  (`nvcc -O3 -arch=sm_110a`), no PTX JIT.
- Harness `dory2_gemm.cu` builds on the **validated** October lab conventions (`~/lm-wt/lab-fp4`):
  TN layout D(M,N)=A(M,K)×B(K,N); UE4M3 block scales in the empirically recovered 128×4-tile layout
  `idx=(a*(S/4)+d)*512+16*c+4*b+e` (rows padded to 128), cross-checked vs CUTLASS `SfKMajorAtom`;
  D=FP16, compute 32F; the checkpoint global scale enters via `alpha`.
- Three real weight matrices extracted (`extract_weights.py`, sha256 in `weights/manifest.json`):
  - `q_proj_L0`: N=512, K=3072, global_scale=1.031785e-04, packed sha256 `36f24e35266896d9…`
  - `v_proj_L0`: N=9216, K=3072, global_scale=1.293364e-04, packed sha256 `09e09f3ecac6386c…`
  - `down_proj_L1`: N=3072, K=12288, global_scale=2.717518e-04, packed sha256 `13d955432ac3f1e9…`
- Activations: seeded synthetic (srand 1234, U(−1,1)), NVFP4-quantized with the same codec; one fixed
  2048-row bank, prefix-reused across batch sizes so inputs are **identical** across M.
- Reference: dequantize the *same codes* to FP32 on device + `cublasSgemm` — isolates tensor-core
  arithmetic from quantization error.

## Results

### 1. Correctness (MEASURED)

```
RESULT correctness M=1   N=512 K=3072  errRMS=1.632e-04 errMax=9.031e-04
RESULT correctness M=8   N=512 K=3072  errRMS=1.630e-04 errMax=9.522e-04
RESULT correctness M=128 N=512 K=3072  errRMS=1.650e-04 errMax=1.913e-03
RESULT correctness M=512 N=512 K=3072  errRMS=1.649e-04 errMax=1.914e-03
RESULT correctness M=2048 N=512 K=3072 errRMS=1.657e-04 errMax=1.946e-03
RESULT correctness M=128 N=9216 K=3072 errRMS=1.500e-04 errMax=1.929e-03
RESULT correctness M=128 N=3072 K=12288 errRMS=3.054e-04 errMax=3.832e-03
```

FP16 output rounding dominates; the FP4 tensor-core path is faithful to the dequantized checkpoint.

### 2. Batch-invariance — the headline (MEASURED)

For all three matrices, M ∈ {1, 8, 64, 128, 512, 2048}, flags UNSET and DISABLED:
**100.0000% bit-identical, maxdiff=0, rmsdiff=0** on every prefix comparison (~44.5M element
comparisons total). UNSET vs DISABLED at M=2048: also 100% bit-identical (run-to-run determinism).

```
RESULT invariance flag=UNSET M=1 vs M=2048 bit_identical=512/512 (100.0000%) maxdiff=0.000e+00 rmsdiff=0.000e+00
RESULT invariance flag=UNSET M=512 vs M=2048 bit_identical=4718592/4718592 (100.0000%) maxdiff=0.000e+00 rmsdiff=0.000e+00   # v_proj
RESULT crossflag flag=DISABLED vs UNSET M=2048 bit_identical=18874368/18874368 (100.0000%) maxdiff=0.000e+00
```

**Native NVFP4 cuBLASLt GEMM on sm_110a is batch-invariant by default** — the same weights and the same
activation rows give bit-identical outputs regardless of batch shape. This is exactly the property a
replay/determinism certificate needs, measured on real model weights, not promised.

**The knob has no FP4 algorithms behind it (MEASURED):** `ALIGN_16B` and `AUTO`
(`CUBLASLT_MATMUL_DESC_BATCH_INVARIANCE_FLAGS`) return **NOALGO** from the heuristic for FP4 on this
stack — irrelevant in practice since the default is already invariant, but a concrete gap worth knowing.

### 3. Throughput (MEASURED, contended box load 8.0–8.5)

```
RESULT bench M=512  N=512  K=3072  ms=0.0070 tflops=230.9
RESULT bench M=2048 N=512  K=3072  ms=0.0143 tflops=449.7
RESULT bench M=512  N=9216 K=3072  ms=0.0593 tflops=488.7
RESULT bench M=2048 N=9216 K=3072  ms=0.6546 tflops=177.2
RESULT bench M=512  N=3072 K=12288 ms=0.0637 tflops=606.6
RESULT bench M=2048 N=3072 K=12288 ms=0.6895 tflops=224.2
```

Up to **606.6 TFLOPS** NVFP4 on real layer shapes. (October idle synthetic sweep: 387.9 TFLOPS at
8192³; today's numbers are under load ~8 from concurrent fleet lanes.)

### 4. Managed vs device memory (MEASURED)

Weights in `cudaMallocManaged` (CPU first-touch) vs `cudaMalloc`+copy, M=512:
**bit-identical outputs in every case** — q_proj 262144/262144, down_proj 1572864/1572864, with and
without `cudaMemPrefetchAsync`. Zero-copy coherence does not change the arithmetic.

Timing (label honestly): first managed run at load 8.5 was 2.014 ms vs 0.007 ms device (~286×
first-touch penalty). Later steady-state managed runs landed at load 20–23 (DeepSeek lanes hammering
the box): q_proj 30.1 ms noprefetch / 93.6 ms prefetch, down_proj 7.2 / 6.4 ms vs 0.064 ms device.
**These steady-state timings are contention-confounded and NOT a clean managed-vs-device comparison** —
the bit-identity result is the solid one; idle-box timing is OPEN.

## The false headline we caught (methodology note)

The first invariance pass reported **0.2% bit-identical, rmsdiff≈1.2** — apparently a massive
determinism failure. The per-M correctness cross-check showed *every* batch size individually matched
the FP32 reference to 1.6e-4, which is mathematically incompatible with a 1.2 RMS cross-M difference.
That contradiction localized a harness bug: one output buffer per flag was overwritten by each
successive M before comparison. Fixed (one buffer per (flag,M)); the true result is 100% invariance.
The verification loop earned its keep: **a spectacular false finding was killed by a consistency check
before publication.**

## Claim tags

- MEASURED: batch-invariance (default) across M=1..2048 on 3 real NVFP4 weight shapes, ~44.5M comparisons, 0 diffs.
- MEASURED: correctness errRMS ≤ 3.1e-4 vs FP32-from-same-codes; up to 606.6 TFLOPS (load 8.4).
- MEASURED: managed==device bit-identity; ALIGN_16B/AUTO → NOALGO for FP4 (cuBLASLt 131100).
- OPEN: invariance at other shapes/K, BF16 output, M>2048; idle-box managed timing; whether the
  CUTLASS path agrees bit-for-bit (October harness cross-checks to output rounding, not bits).

## Files

`dory2_gemm.cu` (harness), `extract_weights.py` (checkpoint → raw tensors), `weights/manifest.json`
(shapes, global scales, sha256; binaries not committed — re-extract from the checkpoint),
logs: `run-2026-12-29.log`, `correctness-sweep.log`, `invariance-fixed.log`, `managed-vproj.log`.
Source of truth: `~/fleet-handoff/data/nvfp4-gemm-dory2/`. Published: SuperInstance/thor-metal.
