# thor-metal

On-metal experiments on the Jetson Thor (Blackwell sm_110a, 122 GiB unified memory, CUDA 13.5).
The fleet's trust pipeline meets the silicon: every claim here is a measurement with its raw log.

## nvfp4-gemm-dory2/ — native NVFP4 GEMM with real Dory2-4B weights (2026-12-29)

Zero-download: weights extracted from the on-disk Dory2.0-4B-NVFP4 checkpoint. cuBLASLt FP4 tensor
cores, validated 128x4-tile UE4M3 scale layout, FP32 reference from the same quantized codes.

Headlines (all MEASURED, logs included):
- **Batch-invariance by default**: bit-identical outputs across batch M=1..2048 on three real weight
  shapes (~44.5M element comparisons, zero diffs). The determinism property replay needs, measured.
- Correctness errRMS <= 3.1e-4 vs FP32-from-same-codes (FP16 output rounding dominates).
- Up to **606.6 TFLOPS** NVFP4 on real layer shapes (contended box, load ~8).
- Managed memory == device memory, bit-identical (zero-copy coherence preserves arithmetic).
- `BATCH_INVARIANCE_FLAGS` ALIGN_16B/AUTO return no FP4 algorithm on cuBLASLt 131100 (the default is
  already invariant).
- Methodology note: a first-pass "0.2% identical" false headline was killed by a per-M correctness
  cross-check that exposed a harness buffer-overwrite bug. The report tells the story.

Files: `dory2_gemm.cu`, `extract_weights.py`, `weights/manifest.json` (shapes + sha256; re-extract
binaries from the checkpoint), `REPORT.md`, raw logs.

## unified-mem/ — first-touch locality probe

`unified_mem_probe.cu`: GPU write 74.1 GB/s vs GPU read of CPU-first-touched pages 2.9 GB/s on the
coherent 122 GiB pool; zero-copy coherence correct. First-touch locality dominates.

## Build

```
nvcc -O3 -arch=sm_110a -std=c++17 -o dory2_gemm dory2_gemm.cu -lcublasLt -lcublas
```

SASS only — the 595.113 driver cannot JIT CUDA 13.5 PTX. See REPORT.md for usage modes.

## corruption-probe/ — silent-corruption probe (exp #11, 2026-12-29)

Does the coherent unified pool notice a flipped bit? CPU flips injected between GPU write and GPU
read across managed (GPU-resident, prefetch-host, prefetch-roundtrip), device control, plain-malloc
zero-copy and registered host buffers, single/multi-bit, 64 MiB–1 GiB.

Headlines (all MEASURED, logs included):
- **Application checksum/compare catches 23/23** flips with exact word counts; CUDA errors 0/23;
  dmesg/Xid/NVRM/UVM 0 new lines; nvidia-smi ECC unchanged.
- **Thor reports no ECC**: cudaDevAttrEccEnabled=0, nvidia-smi ECC all N/A, no EDAC MC instance.
- Prefetch/migration changes nothing. Below the application, coherent bit flips are silent forever:
  use application-level checksums for any "it ran, so it's fine" claim on this box.
  (Oversubscription faults stay LOUD: Xid 109/31 + illegal memory access — see memory-phase.)

Files: corruption_probe.cu, run_probe.py, REPORT.md, results/ (csv/json/detection_matrix/raw), logs/.
