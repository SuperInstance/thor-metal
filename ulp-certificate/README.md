# The determinism ULP certificate — DC-1/DC-2 made physical

*2026-12-29, fleet experiment #3. Measured on NVIDIA Thor (sm_110a, CUDA 13.5, cuBLASLt 131100, driver 595.113, 20 SMs) using real Dory2-4B-NVFP4 `q_proj_L0` weights (N=512 K=3072, packed sha256 `36f24e35…f31c1`) and fixed seeded activations (seed 1234, U(−1,1), one 2048-row bank prefix-reused across M so inputs are identical across batch). Box contended (load ~10–15, llama-server + other lanes); bit/ULP numbers are contention-independent, no timings are claimed. All numbers below are real unedited program output; source, CSV, JSON and log are committed.*

## What was measured

For the **same logical GEMM** D(M,N)=A(M,K)×W(N,K)ᵀ at M ∈ {1, 128, 512, 2048}:

- **CPU FP64 truth anchors** (OpenMP over rows, ascending-k summation; ~0.36 s for all three anchors at M=2048):
  - `arithmetic` — FP64 accumulation of the **exact operands the GPU consumes** (dequantized NVFP4 codes including checkpoint `global_scale`; for FP8 the decoded FP8 operands). Isolates GPU arithmetic + output rounding.
  - `fp8_input` — FP64 accumulation of the dequantized NVFP4-code operands; FP8-vs-this adds FP8 per-tensor input quantization.
  - `end_to_end` — FP64 accumulation of the **original unquantized FP32 activations** × dequantized weights; adds activation NVFP4 quantization (weight quantization is intrinsic — no unquantized checkpoint weights exist).
- **GPU precisions**: `fp32` (`cublasSgemm` on dequantized operands, FP32 out), `fp8` (cuBLASLt CUDA_R_8F_E4M3×E4M3, compute 32F, scalar power-of-two per-tensor scales sA=2⁸, sB=2¹⁰, FP16 and FP32 out), `nvfp4` (cuBLASLt 4F_E2M1×4F_E2M1 VEC16_UE4M3 blocked scales, compute 32F, alpha=global_scale, FP16 and FP32 out).
- **ULP** is spacing of the **output format** at the FP64 anchor's exponent (frexp: FP16 2^(e−10), FP32 2^(e−23); subnormal spacing 2⁻²⁴ / 2⁻¹⁴⁹). `max_ulp_sig` restricts to |anchor| ≥ 1% of max|anchor| (near-zero catastrophic cancellations otherwise dominate); `max_ulp` is over every nonzero anchor. `rms_ulp_sig` is RMS over the significant subset.
- **Bit-invariance axes**: batch (prefix rows across all M pairs), run-to-run (5 extra runs at M=512), memory placement at M=512 (device vs `cudaMallocManaged` CPU-first-touch vs managed+`cudaMemPrefetchAsync`).

## Headline result: the measured envelope

**For every tensor-core path with FP16 output, the arithmetic envelope is exactly half an ULP: the result is correctly rounded to nearest FP16.** Across 1,376,768 element evaluations each (M=1..2048):

| config | arithmetic vs FP64, max_ulp_sig (all M) | rms_ulp_sig | max_abs |
|---|---|---|---|
| fp8→fp16 | **0.5000** | 0.285–0.289 | 8.64e-4 … 1.94e-3 |
| nvfp4→fp16 | **0.4999–0.5005** | 0.286–0.289 | 9.04e-4 … 1.95e-3 |
| fp8→fp32 | **0.0000 (bit-exact)** | 0.0 | 0.0 |
| nvfp4→fp32 | 14.16–15.56 | 0.95–1.68 | ≤ 3.01e-7 |
| fp32→fp32 (`cublasSgemm`) | 180.9–383.9 | 12.3–18.2 | 1.03e-6 … 4.88e-6 |

Notable: **FP8→FP32 is bit-exact against the FP64 accumulation of the same FP8 operands** (0.0 ULP / 0.0 abs on all 1,376,768 elements) — the E4M3 products are exact in FP32 and the accumulation does not round for this K=3072 instance. NVFP4→FP32 differs from FP64 only by accumulation order (RMS ~1 ULP of FP32). Plain `cublasSgemm` is the *least* accurate arithmetic path here (RMS 12–18 ULP, max ~384 ULP of FP32 on significant entries, max abs 4.9e-6) because of FP32 summation order — yet still tiny in absolute terms.

### ULP table — arithmetic envelope (GPU vs FP64 on identical operands)

| config | M | max_ulp | max_ulp_sig | rms_ulp_sig | max_abs |
|---|---|---|---|---|---|
| fp32→fp32 | 1 | 1357.1133 | 180.8516 | 18.2102 | 1.0289e-06 |
| fp32→fp32 | 128 | 1214320.0 | 299.5566 | 12.2985 | 1.4593e-06 |
| fp32→fp32 | 512 | 360081408.0 | 284.6543 | 12.6789 | 2.3239e-06 |
| fp32→fp32 | 2048 | 151623680.0 | 383.8667 | 17.8347 | 4.8768e-06 |
| fp8→fp16 | 1 | 0.5000 | 0.5000 | 0.2851 | 8.6403e-04 |
| fp8→fp16 | 128 | 0.5000 | 0.5000 | 0.2888 | 1.9150e-03 |
| fp8→fp16 | 512 | 0.5000 | 0.5000 | 0.2890 | 1.9150e-03 |
| fp8→fp16 | 2048 | 0.5000 | 0.5000 | 0.2888 | 1.9436e-03 |
| fp8→fp32 | 1 | 0.0000 | 0.0000 | 0.0000 | 0.0000e+00 |
| fp8→fp32 | 128 | 0.0000 | 0.0000 | 0.0000 | 0.0000e+00 |
| fp8→fp32 | 512 | 0.0000 | 0.0000 | 0.0000 | 0.0000e+00 |
| fp8→fp32 | 2048 | 0.0000 | 0.0000 | 0.0000 | 0.0000e+00 |
| nvfp4→fp16 | 1 | 0.4999 | 0.4999 | 0.2859 | 9.0367e-04 |
| nvfp4→fp16 | 128 | 0.9427 | 0.5003 | 0.2881 | 1.9126e-03 |
| nvfp4→fp16 | 512 | 1.0529 | 0.5003 | 0.2886 | 1.9126e-03 |
| nvfp4→fp16 | 2048 | 1.0529 | 0.5005 | 0.2888 | 1.9466e-03 |
| nvfp4→fp32 | 1 | 494.4062 | 14.1641 | 1.6833 | 1.1249e-07 |
| nvfp4→fp32 | 128 | 157942.0 | 14.7185 | 1.1097 | 2.1673e-07 |
| nvfp4→fp32 | 512 | 16148480.0 | 15.5601 | 0.9543 | 3.0118e-07 |
| nvfp4→fp32 | 2048 | 16148480.0 | 15.5601 | 0.9521 | 3.0118e-07 |

(`max_ulp` over all nonzero anchors is large near zero by construction — the FP64 anchor value can be a cancellation residue with a tiny ULP spacing; `max_ulp_sig` is the meaningful envelope. `fp32→fp16` via cuBLASLt returns NOALGO for all M on cuBLASLt 131100.)

### ULP table — input-quantization / end-to-end envelopes (max_abs is the meaningful column)

| config | anchor | M=1 max_abs | M=128 | M=512 | M=2048 | max_ulp_sig @2048 |
|---|---|---|---|---|---|---|
| fp32→fp32 | end_to_end | 0.21865 | 0.43938 | 0.55808 | 0.59622 | 6.378e7 |
| fp8→fp16 | fp8_input | 0.11352 | 0.16044 | 0.18139 | 0.22087 | 2976.06 |
| fp8→fp16 | end_to_end | 0.21258 | 0.50239 | 0.56299 | 0.62598 | 7892.16 |
| fp8→fp32 | fp8_input | 0.11380 | 0.16046 | 0.18137 | 0.22088 | 2.438e7 |
| fp8→fp32 | end_to_end | 0.21250 | 0.50228 | 0.56300 | 0.62559 | 6.467e7 |
| nvfp4→fp16 | end_to_end | 0.21868 | 0.43989 | 0.55811 | 0.59633 | 7785.38 |
| nvfp4→fp32 | end_to_end | 0.21865 | 0.43938 | 0.55808 | 0.59622 | 6.378e7 |

Output magnitudes reach max|anchor| ≈ 6.4 (M=512/2048); end-to-end absolute error ≤ 0.626 (~10% of max). The end-to-end error is dominated by **activation NVFP4 quantization** (the FP32 GPU path over the identical dequantized weights has the same ~0.596 max abs); FP8 per-tensor input quantization adds ≤ 0.221 max abs. ULP figures on these anchors are enormous only because near-zero cancellation residues have tiny spacing; `max_abs` / `rms_ulp_sig` are the honest descriptors.

## Bit-invariance axes (MEASURED)

| config | batch (M pairs) | run-to-run (5× M=512) | memory (device / managed / managed+prefetch) | reproducibility k (ULP) |
|---|---|---|---|---|
| nvfp4→fp16 | **true** (6/6 pairs, 0 diffs) | true | true | **0** |
| nvfp4→fp32 | **true** (6/6 pairs, 0 diffs) | true | true | **0** |
| fp8→fp16 | **true** (6/6 pairs, 0 diffs) | true | true | **0** |
| fp8→fp32 | **true** (6/6 pairs, 0 diffs) | true | true | **0** |
| fp32→fp32 (`cublasSgemm`) | **false** (0/6 pairs; e.g. M=512 vs 2048: 13374/262144 identical, maxdiff 5.48e-6) | true | true | n/a |
| fp32→fp16 | NOALGO (unsupported) | — | — | — |

**The certificate that a `determinism-cert` crate can carry:** for this GEMM on this stack, the FP8 and NVFP4 cuBLASLt paths are **reproducible to k = 0 ULP** across batch shapes M=1..2048, memory placements and repeated runs; the FP32 `cublasSgemm` path is run-to-run and placement-invariant but **not batch-invariant** (≤ 5.5e-6 abs drift across M, ~10–15 FP32 ULP).

## Real unedited excerpts (`run-q_proj.log`, `certificate.json`)

```
# device=NVIDIA Thor cc=11.0 SMPs=20 cublasLt=131100 cuda=13050 omp_threads=14 load=10.35 freq_khz=1575000000
# weight=/home/caseydigennaro/fleet-handoff/data/nvfp4-gemm-dory2/weights/q_proj_L0 N=512 K=3072 global_scale=1.031785e-04
# fp8_scales invA=3.906250e-03 (sA=2.560000e+02) invB=9.765625e-04 (sB=1.024000e+03)
# anchor M=1 cpu_fp64_3anchors_s=0.00 maxabs_codes=2.3585e+00 maxabs_e2e=2.3169e+00 load=10.35
# anchor M=128 cpu_fp64_3anchors_s=0.03 maxabs_codes=5.0704e+00 maxabs_e2e=5.0265e+00 load=10.35
# anchor M=512 cpu_fp64_3anchors_s=0.09 maxabs_codes=6.7147e+00 maxabs_e2e=6.4365e+00 load=10.35
# anchor M=2048 cpu_fp64_3anchors_s=0.36 maxabs_codes=6.7147e+00 maxabs_e2e=6.4365e+00 load=10.35
```

```
EVAL,prec=fp32,fmt=fp32,anchor=arithmetic,M=512,N=512,K=3072,n=262144,sig_n=244305,max_ulp=360081408.0000,max_ulp_sig=284.6543,rms_ulp=703285.7007,rms_ulp_sig=12.6789,max_abs=2.3239e-06,max_rel=2.2298e+01,zero_refs=0,ok=1
EVAL,prec=fp32,fmt=fp32,anchor=arithmetic,M=2048,N=512,K=3072,n=1048576,sig_n=976460,max_ulp=151623680.0000,max_ulp_sig=383.8667,rms_ulp=148280.7193,rms_ulp_sig=17.8347,max_abs=4.8768e-06,max_rel=9.3893e+00,zero_refs=0,ok=1
EVAL,prec=fp8,fmt=fp16,anchor=arithmetic,M=512,N=512,K=3072,n=262144,sig_n=244334,max_ulp=0.5000,max_ulp_sig=0.5000,rms_ulp=0.2889,rms_ulp_sig=0.2890,max_abs=1.9150e-03,max_rel=4.8804e-04,zero_refs=1,ok=1
EVAL,prec=fp8,fmt=fp16,anchor=fp8_input,M=512,N=512,K=3072,n=262144,sig_n=244305,max_ulp=851486.7232,max_ulp_sig=2971.8133,rms_ulp=4450.3147,rms_ulp_sig=139.5630,max_abs=1.8139e-01,max_rel=3.5932e+05,zero_refs=0,ok=1
EVAL,prec=fp8,fmt=fp16,anchor=arithmetic,M=2048,N=512,K=3072,n=1048576,sig_n=976687,max_ulp=0.5000,max_ulp_sig=0.5000,rms_ulp=0.2887,rms_ulp_sig=0.2888,max_abs=1.9436e-03,max_rel=4.8804e-04,zero_refs=1,ok=1
EVAL,prec=fp8,fmt=fp16,anchor=fp8_input,M=2048,N=512,K=3072,n=1048576,sig_n=976460,max_ulp=1154291.3811,max_ulp_sig=2976.0604,rms_ulp=5322.0419,rms_ulp_sig=138.8380,max_abs=2.2087e-01,max_rel=3.5932e+05,zero_refs=0,ok=1
EVAL,prec=nvfp4,fmt=fp16,anchor=arithmetic,M=512,N=512,K=3072,n=262144,sig_n=244305,max_ulp=1.0529,max_ulp_sig=0.5003,rms_ulp=0.2886,rms_ulp_sig=0.2886,max_abs=1.9126e-03,max_rel=1.0000e+00,zero_refs=0,ok=1
EVAL,prec=nvfp4,fmt=fp16,anchor=arithmetic,M=2048,N=512,K=3072,n=1048576,sig_n=976460,max_ulp=1.0529,max_ulp_sig=0.5005,rms_ulp=0.2888,rms_ulp_sig=0.2888,max_abs=1.9466e-03,max_rel=1.0000e+00,zero_refs=0,ok=1
```

```
INV_BATCH,prec=fp32,fmt=fp32,M_a=512,M_b=2048,same=13374,tot=262144,bits_identical=0,maxdiff=5.4836e-06
INV_BATCH,prec=nvfp4,fmt=fp16,M_a=512,M_b=2048,same=262144,tot=262144,bits_identical=1,maxdiff=0.0000e+00
INV_RUN,prec=nvfp4,fmt=fp16,M=512,run=0,same=262144,tot=262144,bits_identical=1
INV_MEM,prec=nvfp4,fmt=fp16,M=512,placement=managed,same=262144,tot=262144,bits_identical=1,maxdiff=0.0000e+00
INV_MEM,prec=nvfp4,fmt=fp16,M=512,placement=managed_prefetch,same=262144,tot=262144,bits_identical=1,maxdiff=0.0000e+00
```

`certificate.json` head:

```json
{
 "schema": "ulp-envelope-certificate/v1",
 "experiment": "groundbreaking-experiments #3: determinism ULP certificate (DC-1/DC-2 made physical)",
 "generated_utc": "2026-12-30T07:56:01.323566+00:00",
 "weights": {
  "name": "q_proj_L0",
  "N": 512,
  "K": 3072,
  "global_scale": 0.00010317847773,
  "packed_sha256": "36f24e35266896d9dd3a91435e421b2befc65b60653ec2782d025531100f31c1",
  "sha256_source": "nvfp4-gemm-dory2/weights/manifest.json",
  "source_checkpoint": "Dory2.0-4B-NVFP4 model-00001-of-00002.safetensors",
  "precision": "NVFP4 (E2M1 values, UE4M3 per-16 block scales, per-tensor global_scale)"
 },
 "shapes": {
  "M_swept": [1, 128, 512, 2048],
  "N": 512,
  "K": 3072,
  "layout": "TN: D(M,N) = A(M,K) x W(N,K)^T ; A row-major K-major, W (N,K) row-major",
  "logical_gemm": "q_proj_L0 of Dory2-4B-NVFP4 (real checkpoint weights)"
 },
 ...
```

Full `certificate.json` (25.7 KB) has `max_ulp_vs_fp64` per config/anchor/M, `bit_invariance` per config with pair-level detail, `box_state` (load 10.35 at run, 57 °C captured at assembly, driver 595.113, 20 SMs, 14 OMP threads), `cublasLt_version` 131100, `cuda_version` 13050, `claim_tags`.

## Claim tags

- **PROVED:** none (everything below is measured on one box/stack/shape; no theorem claimed).
- **MEASURED:**
  - NVFP4→FP16 and FP8→FP16 arithmetic envelopes vs FP64: max_ulp_sig 0.5000–0.5005 (correctly rounded to FP16), rms_ulp_sig ≈ 0.289, across M ∈ {1,128,512,2048}; 1,376,768 element evaluations per config.
  - FP8→FP32 arithmetic vs FP64 on the exact FP8 operands: 0.0 ULP / 0.0 abs on all 1,376,768 elements.
  - NVFP4→FP32 arithmetic vs FP64: max_ulp_sig 14.16–15.56, rms_ulp_sig 0.95–1.68, max_abs ≤ 3.01e-7.
  - FP32 `cublasSgemm` arithmetic vs FP64: max_abs 1.03e-6..4.88e-6, max_ulp_sig 180.9–383.9, rms_ulp_sig 12.3–18.2.
  - NVFP4 and FP8 (both output formats) are 100% bit-identical across batch M, memory placement (device/managed/managed+prefetch), and 5 repeated runs → reproducibility k = 0 ULP.
  - FP32 `cublasSgemm` is NOT bit-invariant across M (0/6 prefix pairs; maxdiff ≤ 5.48e-6) but is run-to-run and placement bit-identical.
  - End-to-end max_abs ≤ 0.626 on outputs with max|anchor| ≈ 6.4; dominated by activation NVFP4 quantization; FP8 input quantization adds ≤ 0.221 max_abs.
  - `fp32→fp16` via cuBLASLt is NOALGO for all M on cuBLASLt 131100.
- **CONJECTURED:** the 0.5 ULP FP16 arithmetic ceiling generalizes to other K/N and sm_110a stacks; FP8→FP32 exactness is a property of 3-bit-mantissa products + FP32 accumulation at this K.
- **OPEN:** other weight shapes (v_proj_L0 N=9216, down_proj_L1 N=3072×12288) and M>2048; BF16 output and per-block FP8 scales; thermal/clock sweep (#9) and bit-flip corruption (#11) as separate axes; idle-box timing.

## Honest caveats

- The FP64 anchor itself has ~1e-13 relative summation error; ULP figures at extreme cancellation residues (near-zero anchor values) are therefore not meaningful — hence `max_ulp_sig` (|anchor| ≥ 1% max) alongside full `max_ulp`, and `max_abs`.
- End-to-end cannot include weight-quantization error because the checkpoint stores only NVFP4 weights; it captures activation quantization only.
- All runs were on a contended box (load ~10–15). ULP/bit results are contention-independent; no throughput/timing claims are made.
- FP32 output for NVFP4 (`CUDA_R_32F` D) worked on this stack and gave the tight ~15 ULP envelope; it is not the checkpoint's native output format (native is FP16).

## Files

Under `~/fleet-handoff/data/ulp-certificate/` (published to `SuperInstance/thor-metal` under `ulp-certificate/`):
`ulp_cert.cu` (harness), `ulp_cert` (built binary), `make_certificate.py`, `run.sh` (reproduce), `run-q_proj.log` / `.err`, `ulp_table.csv` (48 rows), `certificate.json` (the consumable artifact). Built with `nvcc -O3 -arch=sm_110a -std=c++17 -Xcompiler -fopenmp -o ulp_cert ulp_cert.cu -lcublasLt -lcublas -lgomp` (SASS, no PTX/NVRTC JIT).
