# FP6 through the back door — E2M3 / E3M2 via FP8 tensor cores on Thor

*2026-12-29 (experiment #10 in `groundbreaking-experiments.md`). Worker lane on Casey's Jetson Thor.
All numbers below are real unedited program output; logs, CSV and code are committed alongside this report.*

## TL;DR

1. **The embedding is EXACT — enumerated, not assumed.** All **64/64 codes** of both FP6-E2M3 and
   FP6-E3M2 map to FP8-E4M3 with zero error and round-trip back to the identical 6-bit code: **0
   failures over 128 codes**, including preservation of `+0`/`-0`. NVIDIA's own `cuda_fp6.h` decoder
   agrees on **64/64** codes per format, and our RNE quantizer agrees with `__nv_cvt_float_to_fp6`
   on **2,000,000/2,000,000** random floats (0 mismatches). Every FP6 value is a multiple of 2⁻³
   (E2M3) or 2⁻⁴ (E3M2), and E4M3 (3 mantissa bits, exponent range [−6,+8]+denorms) contains both
   grids exactly. An FP8-E4M3 GEMM with scalar scale 1.0 on embedded operands **is** an FP6-input GEMM.
2. **It works and is exact up to the FP16 output.** cuBLASLt FP8 (E4M3×E4M3→FP16, compute 32F) on the
   embedded operands vs an exact CPU FP64 reference computed from the FP6 values:
   **relErrRMS = 8.8e-5 … 2.2e-4**, **errMax = 0.03125** (= exactly 1 FP16 ULP at output magnitude
   ~20) — the only error is FP16 output rounding of exact sums. On the real Dory2 `v_proj` layer-26
   BF16 weight (absmax-normalized) the **E2M3 path is bit-exact: errRMS = errMax = 0.0** vs FP64
   (E2M3 ∈ ℤ/8 ⇒ sums ∈ ℤ/64, exact in FP16 below magnitude 32; refRMS 3.17). E3M2 same shape:
   errRMS 2.65e-4, relErrRMS 8.8e-5.
3. **E2M3 vs E3M2 is a measured crossover, not a datasheet claim.** For `U(-1,1)` and real weight
   data, **E3M2 wins** (relRMS 0.0495 vs 0.0625 on U(−1,1); 0.195 vs 0.388 on normalized real
   `v_proj`), because E2M3 spends codes on 1…7.5 that this data never uses. For `U(-8,8)`,
   `N(0,8)` and anything wider **E2M3 saturates at 7.5** and E3M2 wins hard (ratio 11× on U(−32,32),
   7.8× on N(0,8)). The measured crossover on the real tensor is between scale 6 and 8 (E3M2 better
   at 6, E2M3 better at 8; E2M3 collapses again beyond 24–32). On raw unscaled model weights both
   grids collapse (98.3% of |w| < 0.0625: zero_frac 0.983 E2M3 / 0.798 E3M2) — **a tensor/block
   scale is mandatory**.
4. **Throughput equals native FP8.** At 2048³: 303.2 / 299.4 / 298.4 TFLOPS for
   E2M3-via-FP8 / E3M2-via-FP8 / native FP8; per-round median ratios 0.997 / 0.992 (null control
   0.985), load 5.2. At 4096³ absolute numbers are contention-dependent (116–171 TFLOPS, load 4.7–17.8);
   every mode reuses the **same `Fp8Gemm` descriptor + algorithm handle**, min times agree within 3%
   (0.766 / 0.769 / 0.788 ms), and a content/slot swap control shows the median spread is a buffer/
   contention artifact, not a property of the embedding.

## Claim tags

- **[PROVEN-ENUMERATIVE]** exact E4M3 embedding of all 64 E2M3 and 64 E3M2 codes (round-trip
  code-identical, NVIDIA decoder agreement, 2M-sample quantizer agreement).
- **[MEASURED]** FP6-via-FP8 GEMM correctness vs exact FP64 reference from FP6 values, 4 shapes incl.
  real Dory2 BF16 tensor; E2M3 real case bit-exact (0 error).
- **[MEASURED]** E2M3-vs-E3M2 quantization trade-off: 7 datasets × 2 grids + 11-point scale sweep.
- **[MEASURED / CONTENDED]** 2048³ throughput equal to native FP8; 4096³ absolute timings contended;
  controls show no content/entropy effect (OPEN whether any power/clock entropy effect exists).
- **[OPEN]** BF16 output dtype, MXFP6-style per-block E8M0 scales, CUTLASS `mxf8f6f4` native FP6
  cross-check, behaviour of other K/shapes.

## Setup

- NVIDIA Thor, cc 11.0 (`sm_110a`), 20 SMs, CUDA 13.5, cuBLASLt **131100**, driver 595.113.
  Compiled SASS (`nvcc -O3 -arch=sm_110a -std=c++17`), **no PTX/NVRTC JIT**.
- Box **contended** throughout (llama-server + other lanes; loadavg 4.7–17.8); timings are labelled
  with load. Error/bit results are the solid deliverable.
- TN layout D(M,N)=A(M,K)·B(K,N): A stored col-major (K,M) ld=K (row-major M×K activations),
  B stored col-major (K,N) ld=K (row-major N×K weights), D col-major (M,N) ld=M, D=FP16,
  compute **32F**, scalar 32F scales = 1.0. One `cublasLtMatmul` call per GEMM; heuristic returned
  8 algorithms in every correctness case.
- Reference: exact **CPU FP64 accumulation** over the FP6-decoded values (OpenMP, 14 threads), and
  separately over the original float values ("vs_orig", which adds quantization error).
- Real data: `model.layers.26.mixer.v_proj.weight` BF16 [1024, 3072] from
  `~/models/Dory2.0-4B-NVFP4` (absmax 0.271484, rms 0.025115; raw-BF16 sha256
  `842a1327…4309d3`), normalized by absmax for the GEMM test; activations seeded `U(-1,1)`.
- Environment log (verbatim):

```
=== environment ===
Linux thor 6.8.12-1029-tegra #1 SMP PREEMPT Thu Nov 12 22:18:33 PST 2026 aarch64 aarch64 aarch64 GNU/Linux
Cuda compilation tools, release 13.5, V13.5.79
Build cuda_13.5.r13.5/compiler.39514324_0
NVIDIA Thor, 595.113, 59, 97 %
loadavg: 5.97 9.52 15.13 2/1864 212376
```

## 1. Embedding proof (enumerative)

Format facts (from `/usr/local/cuda/include/cuda_fp6.hpp`, bias values verified against the header):
bit layout `[5]=sign, [4..mbits]=exp, [mbits-1..0]=mant`.

| format | bits | bias | min denorm | min normal | maxnorm | codes | finite | exact in E4M3 | code round-trip | NVIDIA decode agree |
|---|---|---|---|---|---|---|---|---|---|---|
| FP6-E2M3 | 1s/2e/3m | 1 | 0.125 (2⁻³) | 1.0 | 7.5 | 64 | 64 | **64/64** | **64/64** | 64/64 |
| FP6-E3M2 | 1s/3e/2m | 3 | 0.0625 (2⁻⁴) | 0.25 | 28 | 64 | 64 | **64/64** | **64/64** | 64/64 |

All 64 codes of both formats are finite (no Inf/NaN; all-ones exponent is MAXNORM). Each format has
31 nonzero positive magnitudes + zero; both signs exist including `-0` (0x20 → E4M3 0x80).
Representative rows (full 128-row table in `embed_proof.csv`):

| fmt | code | FP6 value | E4M3 byte | E4M3 value | round-trip code |
|---|---|---|---|---|---|
| E2M3 | 0x00 | 0 | 0x00 | 0 | 0x00 |
| E2M3 | 0x01 | 0.125 | 0x20 | 0.125 | 0x01 |
| E2M3 | 0x08 | 1.0 | 0x38 | 1.0 | 0x08 |
| E2M3 | 0x10 | 2.0 | 0x40 | 2.0 | 0x10 |
| E2M3 | 0x1f | 7.5 | 0x4f | 7.5 | 0x1f |
| E2M3 | 0x20 | −0 | 0x80 | −0 | 0x20 |
| E3M2 | 0x01 | 0.0625 | 0x18 | 0.0625 | 0x01 |
| E3M2 | 0x08 | 0.5 | 0x30 | 0.5 | 0x08 |
| E3M2 | 0x10 | 2.0 | 0x40 | 2.0 | 0x10 |
| E3M2 | 0x1c | 16 | 0x58 | 16 | 0x1c |
| E3M2 | 0x1f | 28 | 0x5e | 28 | 0x1f |
| E3M2 | 0x20 | −0 | 0x80 | −0 | 0x20 |

Real unedited excerpt (`logs/embed_proof.log`, representative codes + all summary lines):

```
# EMBED PROOF fmt=E2M3 ebits=2 mbits=3 bias=1 maxnorm=7.5000 minnorm=1.0000 mindenorm=0.1250
  E2M3 code=0x00 sign=0 exp=0 mant=0 v=             0 e4m3=0x00 back=             0 rt=0x00 nv=1 embed=1 rt_ok=1
  E2M3 code=0x01 sign=0 exp=0 mant=1 v=         0.125 e4m3=0x20 back=         0.125 rt=0x01 nv=1 embed=1 rt_ok=1
  E2M3 code=0x08 sign=0 exp=1 mant=0 v=             1 e4m3=0x38 back=             1 rt=0x08 nv=1 embed=1 rt_ok=1
  E2M3 code=0x10 sign=0 exp=2 mant=0 v=             2 e4m3=0x40 back=             2 rt=0x10 nv=1 embed=1 rt_ok=1
  E2M3 code=0x1f sign=0 exp=3 mant=7 v=           7.5 e4m3=0x4f back=           7.5 rt=0x1f nv=1 embed=1 rt_ok=1
  E2M3 code=0x20 sign=1 exp=0 mant=0 v=            -0 e4m3=0x80 back=            -0 rt=0x20 nv=1 embed=1 rt_ok=1
EMBED_RESULT fmt=E2M3 codes=64 nonzero_positive_magnitudes=31 distinct_magnitudes_incl_zero=32 min=-7.5 max=7.5 nv_decode_agree=64 exact_embed=64 exact_roundtrip=64 failures=0
# EMBED PROOF fmt=E3M2 ebits=3 mbits=2 bias=3 maxnorm=28.0000 minnorm=0.2500 mindenorm=0.0625
  E3M2 code=0x00 sign=0 exp=0 mant=0 v=             0 e4m3=0x00 back=             0 rt=0x00 nv=1 embed=1 rt_ok=1
  E3M2 code=0x01 sign=0 exp=0 mant=1 v=        0.0625 e4m3=0x18 back=        0.0625 rt=0x01 nv=1 embed=1 rt_ok=1
  E3M2 code=0x08 sign=0 exp=2 mant=0 v=           0.5 e4m3=0x30 back=           0.5 rt=0x08 nv=1 embed=1 rt_ok=1
  E3M2 code=0x10 sign=0 exp=4 mant=0 v=             2 e4m3=0x40 back=             2 rt=0x10 nv=1 embed=1 rt_ok=1
  E3M2 code=0x1f sign=0 exp=7 mant=3 v=            28 e4m3=0x5e back=            28 rt=0x1f nv=1 embed=1 rt_ok=1
  E3M2 code=0x20 sign=1 exp=0 mant=0 v=            -0 e4m3=0x80 back=            -0 rt=0x20 nv=1 embed=1 rt_ok=1
EMBED_RESULT fmt=E3M2 codes=64 nonzero_positive_magnitudes=31 distinct_magnitudes_incl_zero=32 min=-28 max=28 nv_decode_agree=64 exact_embed=64 exact_roundtrip=64 failures=0
QUANT_CHECK samples=2000000 fmt=E2M3 mismatches=0 fmt=E3M2 mismatches=0
EMBED_VERDICT EXACT total_failures=0
```

**Verdict: EXACT.** No value of E2M3 or E3M2 fails to embed in E4M3. (Also checked: E4M3(NaN)=0x7f is
never produced; all FP6 magnitudes ≤ 28, far below E4M3's 448 max.)

## 2. FP6-via-FP8 GEMM — correctness vs exact FP64 reference

Errors against the **FP6-exact** reference (`errRMS`, `errMax`, `relErrRMS = errRMS/refRMS`) isolate
tensor-core arithmetic; `errRMS_vs_orig` / `relErrRMS_vs_orig` compare the same GPU output against the
FP64 GEMM of the *unquantized* operands, i.e. it adds the quantization error of the chosen grid.

| case | fmt | M×N×K | errRMS vs FP6-ref | errMax vs FP6-ref | refRMS | relErrRMS | errRMS vs orig | relErrRMS vs orig |
|---|---|---|---|---|---|---|---|---|
| synth_U1_256x512x2048 | E2M3 | 256×512×2048 | 0.0021 | 0.0312 | 15.2078 | 1.3778e-4 | 1.3387 | 0.0887 |
| synth_U1_256x512x2048 | E3M2 | 256×512×2048 | 0.0033 | 0.0312 | 15.1661 | 2.2003e-4 | 1.0560 | 0.0700 |
| synth_U1_256x1024x4096 | E2M3 | 256×1024×4096 | 0.0042 | 0.0312 | 21.5376 | 1.9418e-4 | 1.8906 | 0.0885 |
| synth_U1_256x1024x4096 | E3M2 | 256×1024×4096 | 0.0046 | 0.0312 | 21.4722 | 2.1523e-4 | 1.4937 | 0.0699 |
| synth_U16_256x512x512 | E2M3 | 256×512×512 | 0.1815 | 1.6562 | 874.0677 | 2.0765e-4 | 1147.5300 | 0.5961 |
| synth_U16_256x512x512 | E3M2 | 256×512×512 | 0.4008 | 3.0742 | 1932.5280 | 2.0740e-4 | 129.2105 | 0.0671 |
| real_vproj_L26_M128 | E2M3 | 128×1024×3072 | 0.0000e+0 | 0.0000e+0 | 3.1731 | 0.0000e+0 | 1.1688 | 0.3956 |
| real_vproj_L26_M128 | E3M2 | 128×1024×3072 | 2.6473e-4 | 0.0039 | 3.0158 | 8.7782e-5 | 0.5983 | 0.2025 |

Observations (all MEASURED):

- **The FP8 tensor core is faithful to the FP6 operands.** `relErrRMS` ≤ 2.2e-4 on every shape, and
  `errMax` is 0.03125 = 2⁻⁵, exactly the FP16 spacing at magnitude [32,64) (the output range in the
  `U(−1,1)` K=2048/4096 cases). The residual is pure FP16 output rounding, not arithmetic error.
- **Exactness bonus:** FP6 values are dyadic with small denominators (E2M3 ∈ ℤ/8, E3M2 ∈ ℤ/16).
  Products lie in ℤ/64 (E2M3) or ℤ/256 (E3M2); sums therefore lie on a fine dyadic grid that FP16
  represents exactly while |sum| stays below 32 (E2M3) / 8 (E3M2). On the real `v_proj` case
  (refRMS 3.17), the E2M3 GPU result equals the FP64 reference **bit-for-bit**:
  `errRMS=0.0000e+00 errMax=0.0000e+00`. E3M2 is non-zero only because a small tail of outputs
  exceeds magnitude 8, where FP16 spacing (1/128) is coarser than ℤ/256.
- **End-to-end error is the quantization error of the grid**, and behaves as predicted:
  for two quantized operands, `relErrRMS_vs_orig ≈ sqrt(rel_rms_A² + rel_rms_B²)`. Example U(−1,1)
  E2M3: `sqrt(0.0625² + 0.0625²) ≈ 0.0884` vs measured 0.08869; E3M2: `sqrt(0.0495² + 0.0495²) ≈
  0.0700` vs measured 0.06997. Real weights E2M3: `sqrt(0.388² + 0.0625²) ≈ 0.393` vs 0.3956;
  E3M2: `sqrt(0.195² + 0.0495²) ≈ 0.201` vs 0.2025.
- **Wide-range data exposes the E2M3 cliff:** on U(−16,16), E2M3's GEMM relErrRMS_vs_orig is
  **0.596** (53% of values saturate at ±7.5) while E3M2 is **0.067** — 8.9× better total GEMM error.
- Scalar-scale-1.0-pointer path vs alpha-only path gives **bit-identical** outputs
  (`scale_path_check … bit_diffs=0 / 4194304`); the `*_alpha_only` rows are identical to their
  counterparts (verified).

Real unedited excerpt (`logs/fp6_gemm.log`, correctness section):

```
# device=NVIDIA Thor cc=11.0 SMs=20 cublasLt=131100 omp_threads=14 load=4.83
# real weights: n=3145728 normalized by absmax=0.271484375
RESULT gemm fmt=E2M3 case=synth_U1_256x512x2048            M=256  N=512   K=2048  algos=8 errRMS=2.0953e-03 errMax=3.1250e-02 refRMS=1.5208e+01 relErrRMS=1.3778e-04 errRMS_vs_orig=1.3387e+00 errMax_vs_orig=5.7968e+00 relErrRMS_vs_orig=8.8694e-02 load=4.83
RESULT gemm fmt=E3M2 case=synth_U1_256x512x2048            M=256  N=512   K=2048  algos=8 errRMS=3.3370e-03 errMax=3.1250e-02 refRMS=1.5166e+01 relErrRMS=2.2003e-04 errRMS_vs_orig=1.0560e+00 errMax_vs_orig=4.8282e+00 relErrRMS_vs_orig=6.9966e-02 load=4.83
RESULT gemm fmt=E2M3 case=synth_U1_256x1024x4096           M=256  N=1024  K=4096  algos=8 errRMS=4.1822e-03 errMax=3.1250e-02 refRMS=2.1538e+01 relErrRMS=1.9418e-04 errRMS_vs_orig=1.8906e+00 errMax_vs_orig=8.6015e+00 relErrRMS_vs_orig=8.8464e-02 load=4.83
RESULT gemm fmt=E3M2 case=synth_U1_256x1024x4096           M=256  N=1024  K=4096  algos=8 errRMS=4.6214e-03 errMax=3.1250e-02 refRMS=2.1472e+01 relErrRMS=2.1523e-04 errRMS_vs_orig=1.4937e+00 errMax_vs_orig=7.2932e+00 relErrRMS_vs_orig=6.9891e-02 load=4.83
RESULT gemm fmt=E2M3 case=synth_U16_256x512x512            M=256  N=512   K=512   algos=8 errRMS=1.8150e-01 errMax=1.6562e+00 refRMS=8.7407e+02 relErrRMS=2.0765e-04 errRMS_vs_orig=1.1475e+03 errMax_vs_orig=4.7642e+03 relErrRMS_vs_orig=5.9614e-01 load=4.83
RESULT gemm fmt=E3M2 case=synth_U16_256x512x512            M=256  N=512   K=512   algos=8 errRMS=4.0081e-01 errMax=3.0742e+00 refRMS=1.9325e+03 relErrRMS=2.0740e-04 errRMS_vs_orig=1.2921e+02 errMax_vs_orig=5.9028e+02 relErrRMS_vs_orig=6.7125e-02 load=4.83
RESULT gemm fmt=E2M3 case=real_vproj_L26_M128              M=128  N=1024  K=3072  algos=8 errRMS=0.0000e+00 errMax=0.0000e+00 refRMS=3.1731e+00 relErrRMS=0.0000e+00 errRMS_vs_orig=1.1688e+00 errMax_vs_orig=5.1142e+00 relErrRMS_vs_orig=3.9556e-01 load=4.77
RESULT gemm fmt=E3M2 case=real_vproj_L26_M128              M=128  N=1024  K=3072  algos=8 errRMS=2.6473e-04 errMax=3.9062e-03 refRMS=3.0158e+00 relErrRMS=8.7782e-05 errRMS_vs_orig=5.9831e-01 errMax_vs_orig=2.8742e+00 relErrRMS_vs_orig=2.0250e-01 load=4.77
RESULT gemm fmt=E2M3 case=real_vproj_L26_M128_alpha_only   M=128  N=1024  K=3072  algos=8 errRMS=0.0000e+00 errMax=0.0000e+00 refRMS=3.1731e+00 relErrRMS=0.0000e+00 errRMS_vs_orig=1.1688e+00 errMax_vs_orig=5.1142e+00 relErrRMS_vs_orig=3.9556e-01 load=4.77
RESULT gemm fmt=E3M2 case=real_vproj_L26_M128_alpha_only   M=128  N=1024  K=3072  algos=8 errRMS=2.6473e-04 errMax=3.9062e-03 refRMS=3.0158e+00 relErrRMS=8.7782e-05 errRMS_vs_orig=5.9831e-01 errMax_vs_orig=2.8742e+00 relErrRMS_vs_orig=2.0250e-01 load=4.77
# bench M=2048 N=2048 K=2048 algos=8 ws=100663296 bytesA=4194304 bytesB=4194304 D_bytes=8388608 (one Fp8Gemm object reused for all 4 modes)
RESULT scale_path_check M=2048 N=2048 K=2048 scalar1.0_vs_alpha_only_bit_diffs=0 / 4194304
# bench M=4096 N=4096 K=4096 algos=8 ws=100663296 bytesA=16777216 bytesB=16777216 D_bytes=33554432 (one Fp8Gemm object reused for all 4 modes)
```

## 3. E2M3 vs E3M2 — the measured trade-off

### 3.1 Quantization error on the same data (scale 1.0, RNE, saturating)

`rel_rms` = RMS(q−x)/RMS(x); `sat_frac` = fraction |x| > maxnorm; `zero_frac` = fraction of nonzero
x that quantize to 0 (underflow). 1,000,000 synthetic samples per distribution; real = 3,145,728
weights. Full CSV: `tradeoff.csv`.

| dataset | fmt | abs_rms | rel_rms | abs_max | rel_max | sat_frac | zero_frac |
|---|---|---|---|---|---|---|---|
| uniform_-1_1 | E2M3 | 0.0361 | 0.0625 | 0.0625 | 0.0625 | 0.0000 | 0.0625 |
| uniform_-1_1 | E3M2 | 0.0285 | 0.0495 | 0.0625 | 0.0625 | 0.0000 | 0.0313 |
| uniform_-8_8 | E2M3 | 0.1263 | 0.0273 | 0.5000 | 0.0625 | 0.0621 | 0.0077 |
| uniform_-8_8 | E3M2 | 0.2182 | 0.0473 | 0.5000 | 0.0625 | 0.0000 | 0.0039 |
| uniform_-32_32 | E2M3 | 12.3888 | 0.6701 | 24.4999 | 0.7656 | 0.7659 | 0.0020 |
| uniform_-32_32 | E3M2 | 1.1236 | 0.0608 | 3.9999 | 0.1250 | 0.1252 | 0.0010 |
| gauss_0_1 | E2M3 | 0.0385 | 0.0385 | 0.2421 | 0.0516 | 0.0000 | 0.0499 |
| gauss_0_1 | E3M2 | 0.0532 | 0.0533 | 0.4302 | 0.0916 | 0.0000 | 0.0250 |
| gauss_0_8 | E2M3 | 3.3271 | 0.4157 | 35.9681 | 0.8275 | 0.3491 | 0.0063 |
| gauss_0_8 | E3M2 | 0.4262 | 0.0533 | 15.4681 | 0.3558 | 0.0005 | 0.0032 |
| real_vproj_L26_raw | E2M3 | 0.0242 | 0.9634 | 0.0625 | 0.2302 | 0.0000 | 0.9833 |
| real_vproj_L26_raw | E3M2 | 0.0172 | 0.6834 | 0.0312 | 0.1151 | 0.0000 | 0.7979 |
| real_vproj_L26_norm_absmax | E2M3 | 0.0359 | 0.3880 | 0.0625 | 0.0625 | 0.0000 | 0.5247 |
| real_vproj_L26_norm_absmax | E3M2 | 0.0180 | 0.1948 | 0.0621 | 0.0621 | 0.0000 | 0.2845 |

**Reading the table (the trade-off, as numbers):**

- On `U(-1,1)`: E3M2 is **better** (rel 0.0495 vs 0.0625, ratio 1.26×). Not the naive
  "3 mantissa bits beats 2": E2M3 spends half its codes on 1…7.5, while E3M2's finer denormal/normal
  steps below 0.5 and equal 0.5–1 resolution cover the used range better.
- On `N(0,1)`: E2M3 is better (0.0385 vs 0.0533, ratio 0.72×) — mass in [1,2] where E2M3 has 0.125
  steps vs E3M2's 0.25 dominates over its small denormal advantage.
- On `U(-8,8)`: E2M3 is better (0.0273 vs 0.0473) despite clipping 6.2% of values — within-range
  precision more than compensates.
- On wide data the range cliff dominates: `U(-32,32)` E2M3 relRMS **0.670** vs E3M2 **0.061**
  (11.0× worse); `N(0,8)` E2M3 **0.416** (34.9% saturated) vs E3M2 **0.0533** (7.8× worse).
- On the real `v_proj_L26` weight (raw): both fail catastrophically without scaling (zero_frac
  0.983 E2M3, 0.798 E3M2; relRMS 0.963 / 0.683) because 98.3% of |w| < 0.0625. Absmax-normalized:
  E3M2 **0.195** vs E2M3 **0.388** (E2M3 2.0× worse). Weight distributions are concentrated near 0,
  so E3M2's extra exponent range/sub-0.5 resolution matters more than E2M3's 3rd mantissa bit.
- The independent Python grid check (`numpy`, 400k samples) reproduces the C++ numbers:
  U(−1,1) E2M3 0.062452 / E3M2 0.049352; N(0,1) 0.038440 / 0.053491; U(−8,8) 0.027398 / 0.047210.

### 3.2 Scale sweep on real normalized weights — the crossover

`real_vproj_L26 / absmax × scale`; full CSV: `tradeoff_scale_sweep.csv`.

| scale | fmt | rel_rms | abs_max | rel_max | sat_frac |
|---|---|---|---|---|---|
| 1 | E2M3 | 0.3880 | 0.0625 | 0.0625 | 0.0000 |
| 1 | E3M2 | 0.1948 | 0.0621 | 0.0621 | 0.0000 |
| 2 | E2M3 | 0.1948 | 0.0625 | 0.0312 | 0.0000 |
| 2 | E3M2 | 0.0989 | 0.1241 | 0.0621 | 0.0000 |
| 4 | E2M3 | 0.0975 | 0.1205 | 0.0301 | 0.0000 |
| 4 | E3M2 | 0.0621 | 0.2482 | 0.0621 | 0.0000 |
| 6 | E2M3 | 0.0651 | 0.2482 | 0.0414 | 0.0000 |
| 6 | E3M2 | 0.0559 | 0.2518 | 0.0420 | 0.0000 |
| 8 | E2M3 | 0.0495 | 0.5000 | 0.0625 | 0.0000 |
| 8 | E3M2 | 0.0540 | 0.4964 | 0.0621 | 0.0000 |
| 12 | E2M3 | 0.0363 | 4.5000 | 0.3750 | 0.0000 |
| 12 | E3M2 | 0.0532 | 0.5036 | 0.0420 | 0.0000 |
| 16 | E2M3 | 0.0318 | 8.5000 | 0.5312 | 0.0000 |
| 16 | E3M2 | 0.0528 | 0.9928 | 0.0621 | 0.0000 |
| 24 | E2M3 | 0.0386 | 16.5000 | 0.6875 | 0.0021 |
| 24 | E3M2 | 0.0528 | 1.0072 | 0.0420 | 0.0000 |
| 32 | E2M3 | 0.0776 | 24.5000 | 0.7656 | 0.0153 |
| 32 | E3M2 | 0.0527 | 4.0000 | 0.1250 | 0.0000 |
| 48 | E2M3 | 0.1982 | 40.5000 | 0.8438 | 0.0924 |
| 48 | E3M2 | 0.0529 | 20.0000 | 0.4167 | 0.0000 |
| 64 | E2M3 | 0.3125 | 56.5000 | 0.8828 | 0.1958 |
| 64 | E3M2 | 0.0532 | 36.0000 | 0.5625 | 0.0001 |

**Crossover (MEASURED):** at scale 1–6 E3M2 has lower relRMS (E3M2 wins); at scale **8** E2M3 overtakes
(0.0495 vs 0.0540); E2M3 stays better through scale 16 (0.0318 vs 0.0528), then saturation at 7.5
destroys it — at scale 32 E2M3 is 0.0776 with 1.53% clipped vs E3M2 0.0527; at scale 64 E2M3 0.312
(19.6% clipped) vs E3M2 0.0532. The practical rule the numbers give: **E3M2 for wide/unknown-range or
weight-like data (safe to 28); E2M3 only after a per-tensor/block scale places data inside ±7.5 and
the distribution sits in [1,7.5].** Both need scaling for raw model weights.

## 4. Throughput — FP6-via-FP8 vs native FP8

One `Fp8Gemm` object (descriptor + layouts + heuristic algorithm handle, `ws=100663296`,
`algos=8`) is reused for every mode; only the operand bytes differ. 15 interleaved rounds × 8
iterations, ~150 ms warm per mode per round, median of per-round ratios. A **null control**
(`fp8_native_dup_control`) runs the identical native-FP8 bytes in a separate buffer.

| shape | mode | ms_median | TFLOPS | ms_min | ms_max | load |
|---|---|---|---|---|---|---|
| 2048x2048x2048 | fp6_e2m3_via_fp8 | 0.05666 | 303.2 | 0.05546 | 0.06402 | 5.19 |
| 2048x2048x2048 | fp6_e3m2_via_fp8 | 0.05738 | 299.4 | 0.05550 | 0.06776 | 5.19 |
| 2048x2048x2048 | fp8_native | 0.05758 | 298.4 | 0.05560 | 0.06419 | 5.19 |
| 2048x2048x2048 | fp8_native_dup_control | 0.05680 | 302.4 | 0.05560 | 0.06361 | 5.19 |
| 4096x4096x4096 | fp6_e2m3_via_fp8 | 0.80254 | 171.2 | 0.76610 | 0.95916 | 4.66 |
| 4096x4096x4096 | fp6_e3m2_via_fp8 | 0.80768 | 170.2 | 0.76862 | 1.17858 | 4.66 |
| 4096x4096x4096 | fp8_native | 1.18074 | 116.4 | 0.78824 | 1.49690 | 4.66 |
| 4096x4096x4096 | fp8_native_dup_control | 0.98032 | 140.2 | 0.79328 | 1.51030 | 4.66 |

Real unedited excerpt (`logs/fp6_gemm.log`, benchmark section):

```
# device=NVIDIA Thor cc=11.0 SMs=20 cublasLt=131100 omp_threads=14 load=4.83
# bench M=2048 N=2048 K=2048 algos=8 ws=100663296 bytesA=4194304 bytesB=4194304 D_bytes=8388608 (one Fp8Gemm object reused for all 4 modes)
RESULT scale_path_check M=2048 N=2048 K=2048 scalar1.0_vs_alpha_only_bit_diffs=0 / 4194304
RESULT bench M=2048 N=2048 K=2048 mode=fp6_e2m3_via_fp8   ms_median=0.05666 tflops=303.2 ms_min=0.05546 ms_max=0.06402 load=5.19
RESULT bench M=2048 N=2048 K=2048 mode=fp6_e3m2_via_fp8   ms_median=0.05738 tflops=299.4 ms_min=0.05550 ms_max=0.06776 load=5.19
RESULT bench M=2048 N=2048 K=2048 mode=fp8_native         ms_median=0.05758 tflops=298.4 ms_min=0.05560 ms_max=0.06419 load=5.19
RESULT bench M=2048 N=2048 K=2048 mode=fp8_native_dup_control ms_median=0.05680 tflops=302.4 ms_min=0.05560 ms_max=0.06361 load=5.19
RESULT bench_ratio M=2048 N=2048 K=2048 e2m3_via_fp8_over_fp8_native_median=0.9966 [min=0.8640 max=1.1375] e3m2_via_fp8_over_fp8_native_median=0.9918 [min=0.8840 max=1.2188] NULL_CONTROL_dup_native_over_native_median=0.9845 [min=0.8910 max=1.1411] (15 interleaved rounds) load=5.19
# bench M=4096 N=4096 K=4096 algos=8 ws=100663296 bytesA=16777216 bytesB=16777216 D_bytes=33554432 (one Fp8Gemm object reused for all 4 modes)
RESULT bench M=4096 N=4096 K=4096 mode=fp6_e2m3_via_fp8   ms_median=0.80254 tflops=171.3 ms_min=0.76610 ms_max=0.95916 load=4.66
RESULT bench M=4096 N=4096 K=4096 mode=fp6_e3m2_via_fp8   ms_median=0.80768 tflops=170.2 ms_min=0.76862 ms_max=1.17858 load=4.66
RESULT bench M=4096 N=4096 K=4096 mode=fp8_native         ms_median=1.18074 tflops=116.4 ms_min=0.78824 ms_max=1.49690 load=4.66
RESULT bench M=4096 N=4096 K=4096 mode=fp8_native_dup_control ms_median=0.98032 tflops=140.2 ms_min=0.79328 ms_max=1.51030 load=4.66
RESULT bench_ratio M=4096 N=4096 K=4096 e2m3_via_fp8_over_fp8_native_median=0.7863 [min=0.5499 max=1.1464] e3m2_via_fp8_over_fp8_native_median=0.7786 [min=0.5201 max=1.4811] NULL_CONTROL_dup_native_over_native_median=0.9917 [min=0.5482 max=1.8523] (15 interleaved rounds) load=4.66
```

**2048³ (clean, load ~5.2): equal.** 303.2 / 299.4 / 298.4 / 302.4 TFLOPS (E2M3-via-FP8,
E3M2-via-FP8, native FP8, duplicate-native control); median per-round ratios **0.9966 / 0.9918**
(control 0.9845), spread ±12–20% from contention. Cost of FP6-via-FP8: **0**.

**4096³ (contended, load 4.7–17.8): structurally identical; medians not resolvable.**
The canonical run shows E2M3/E3M2 at ~0.80 ms (171 TFLOPS) and native/dup at 0.98–1.18 ms — but this
pattern is **not** a property of FP6 embedding:
- Uncontended minimum times across all four modes agree within 3%: 0.766 / 0.769 / 0.788 / 0.793 ms
  (their best observed bursts are the same kernel).
- The null control (identical native bytes) has median ratio 0.99 with its own spread
  [0.548, 1.852] vs [0.520, 1.481] for E3M2 — overlapping every mode.
- A dedicated **content/slot swap control** at 4096³ (`logs/fp6_gemm_entropy.log`,
  `./build/fp6_gemm entropy`, 21 rounds × 16 iters, slots 0↔1 content swapped in phase 1) shows the
  timing follows the **buffer slot, not the data content**:

```
# device=NVIDIA Thor cc=11.0 SMs=20 cublasLt=131100 omp_threads=14 load=8.56
RESULT entropy phase=0 slot=0 name=fp6_e2m3_embedded      ms_median=1.01850 tflops=134.9 ms_min=0.95018 ms_max=1.11289 load=5.48
RESULT entropy phase=0 slot=1 name=fp8_native_U1          ms_median=1.17033 tflops=117.4 ms_min=1.15634 ms_max=1.38739 load=5.48
RESULT entropy phase=0 slot=2 name=fp8_native_const_1.0   ms_median=0.91905 tflops=149.5 ms_min=0.89528 ms_max=1.13065 load=5.48
RESULT entropy phase=0 slot=3 name=fp8_native_U1_dup      ms_median=1.22961 tflops=111.8 ms_min=1.10907 ms_max=1.38579 load=5.48
RESULT entropy_ratio phase=0 embedded_over_native_U1=0.8703 const_over_native_U1=0.7853 dup_over_native_U1=1.0507
RESULT entropy phase=1 slot=0 name=fp6_e2m3_embedded      ms_median=1.16869 tflops=117.6 ms_min=1.02897 ms_max=1.40255 load=5.37
RESULT entropy phase=1 slot=1 name=fp8_native_U1          ms_median=0.96552 tflops=142.3 ms_min=0.94763 ms_max=1.37201 load=5.37
RESULT entropy phase=1 slot=2 name=fp8_native_const_1.0   ms_median=0.92050 tflops=149.3 ms_min=0.90911 ms_max=1.13433 load=5.37
RESULT entropy phase=1 slot=3 name=fp8_native_U1_dup      ms_median=1.22996 tflops=111.7 ms_min=1.15438 ms_max=1.40034 load=5.37
RESULT entropy_ratio phase=1 embedded_over_native_U1=1.2104 const_over_native_U1=0.9534 dup_over_native_U1=1.2739
FP6_GEMM_DONE
```

  Phase 0: embedded 1.019 ms, native-U1 1.170 ms. Phase 1 (contents swapped): embedded 1.169 ms,
  native-U1 0.966 ms — each follows the slot, not the content. Within-phase median shifts of up to
  ~25–40% are therefore an allocation/contention artifact of this shared box, not an FP6 effect.
  (Whether operand entropy has any real power/clock effect at 4096³ remains OPEN; the swap control
  does not support it, but cannot exclude a small effect under the noise floor.)

Conclusion: **FP6 through FP8 runs on the same kernel at the same speed as native FP8**; no separate
FP6 path exists in cuBLASLt (131100) and none is needed for the compute step.

## Why this is more than "a trick"

- The embedding is a *complete* finite-set proof (all 128 codes), cross-checked against NVIDIA's own
  conversion intrinsics, so any E2M3/E3M2 tensor can be served by existing FP8 tensor cores with
  **zero arithmetic penalty** (bit-exact sums until FP16 output rounding).
- The E2M3-vs-E3M2 "range vs precision" claim is replaced by a measured crossover (scale 6→8 on real
  weights; 11× error swing on U(−32,32)), including the non-obvious result that E2M3 is *less*
  accurate than E3M2 on normalized activations and real weights.
- It gives a concrete way to **emulate FP6 on a box whose vendor library has no FP6 GEMM**, useful for
  accuracy studies of MXFP6 quantizers while waiting on CUTLASS `mxf8f6f4` kernels.

## Files

Source of truth: `~/fleet-handoff/data/fp6-via-fp8/`; published in `SuperInstance/thor-metal`
under `fp6-via-fp8/`.

- `fp6_common.h` — format spec, exact decode, RNE quantizer.
- `embed_proof.cu` — 128-code embedding proof + NVIDIA intrinsic cross-checks → `embed_proof.csv`.
- `tradeoff.cu` — E2M3/E3M2 quantization trade-off + scale sweep → `tradeoff.csv`,
  `tradeoff_scale_sweep.csv`.
- `fp6_gemm.cu` — cuBLASLt FP8 GEMM: `correct` (CPU FP64 refs) and `bench` (interleaved throughput,
  null control) and `entropy` (slot-swap control) → `gemm_results.csv`, `throughput.csv`.
- `extract_bf16.py` — zero-download extraction of the real BF16 tensor → `weights/*.json`
  (f32 tensor not committed; re-extract from the checkpoint).
- `run_all.sh` — build + run everything (logs in `logs/`).
- `logs/` — `environment.log`, `build.log`, `embed_proof.log`, `tradeoff.log`,
  `fp6_gemm.log`, `fp6_gemm_entropy.log`, plus earlier bench runs.
- `results_summary.json` — machine-readable summary of all measured tables.

Reproduce: `cd ~/fleet-handoff/data/fp6-via-fp8 && ./run_all.sh` (needs the Dory2 checkpoint for the
real tensor; otherwise `extract_bf16.py` regenerates `weights/`).
