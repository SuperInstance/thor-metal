# Cross-hardware exactness witness — three machines, one NVFP4 claim

*2026-12-29/30, orchestrator-run. Experiment: does an exact-arithmetic recomputation of a real
NVFP4 GEMM agree bit-for-bit with the GPU tensor cores — and does that exact recomputation itself
agree across heterogeneous CPU hardware? The determinism story extended from one box to three
machines that share no memory.*

## The claim

`D = alpha · A×B` with A = 8×3072 synthetic NVFP4 activations, B = **real Dory2-4B q_proj_L0
weights** (N=512, K=3072, checkpoint UE4M3 block scales + FP32 global scale 0x38d86186), computed
by cuBLASLt FP4 tensor cores on the Thor (FP16 output, 32F compute).

Every NVFP4 element value is an exact dyadic rational: e2m1 codes ∈ {0,±.5,…,±6} = Z/2, UE4M3 scales
= Z/512, FP32 global scale = Z·2^e. So the exact product-sum S is an **integer** (|S| < 2^56), and
the exact output is `alpha·S/2^20` — computable with pure integer + Fraction arithmetic, then
correctly rounded to FP16 (round-half-even, exact). No floating-point anywhere in the reference.

## Machines

| machine | role | arithmetic | Python |
|---|---|---|---|
| NVIDIA Thor (14× ARM, Blackwell sm_110a) | GPU: cuBLASLt NVFP4 GEMM; CPU: exact reference | tensor cores FP32-acc / int+Fraction | 3.12.3 |
| Arduino UNO Q #1 (4× Kryo-V2, 3.6 GiB, Wi-Fi 192.168.0.92) | exact reference, independent hardware | int+Fraction (same script, byte-identical) | 3.13.5 |

## Results (MEASURED)

**1. CPU↔CPU cross-hardware bit identity.** Thor CPU and UNO Q board, running the same pure-integer
checker on the same dumped codes, produced **identical output bits**: both
`sha256_D_exact = 296de0d0…f222a7` over all 4096 FP16 outputs. Different SoCs, different Python
versions, zero shared memory — exact arithmetic is portable, as it must be. (Thor 1.33 s, board 10.6 s
— 8× slower per-op, still trivial.)

**2. GPU vs exact: 4095/4096 bit-identical, max error 1 FP16 ULP.**

```
"outputs": 4096, "bit_mismatches": 1, "max_ulp_fp16": 1, "mean_ulp": 0.000244140625
witness: m=1 n=99 gpu=-0.1148681640625 exact=-0.11480712890625 ulps=1
```

The single mismatch is a double-rounding case: cuBLASLt accumulates in FP32 (K=3072 terms), which
cannot always be exact, then rounds to FP16. The measured envelope: **the FP4 tensor-core path is
correctly-rounded-to-FP16 relative to exact arithmetic on 99.98% of outputs, and within 1 ULP on
100%**. This is a stronger, direct statement than #3's 0.5-ULP average vs an FP64 anchor.

**3. Determinism chain now spans:** batch shape (#0: 0 diffs), memory placement (#0/#3), run-to-run
(#3), temperature 45–73 °C (#9: 0 flips in 300M comparisons), and now **exact arithmetic on two
independent CPU machines** (this experiment). The one place bits move: FP32 accumulation inside the
tensor-core path — bounded at 1 FP16 ULP, witnessed.

## Witness tape

`tape/xhw-tape.jsonl` — hash-chained (same tape.py format as the edge-witness chain): entry 0 = GPU
dump + sha256, entry 1 = Thor CPU exact result, entry 2 = UNO Q board exact result + consensus
verdict. Verified with `verify_tape.py` (output in `tape/verify.txt`). The board's raw result JSON
and run log are in `board/`.

## Reproduce

```
./dory2_gemm dump weights/q_proj_L0 8 dump      # Thor: run GEMM, dump codes+scales+D bits
python3 exact_fp16_check.py thor-cpu dump r.json # any machine with Python 3 (stdlib only)
scp exact_fp16_check.py dump board: && ssh board python3 exact_fp16_check.py unoq dump r.json
```

## Claim tags

- MEASURED: CPU↔CPU bit identity across Thor/UNO Q (sha256 match, 4096 outputs).
- MEASURED: GPU vs exact = 4095/4096 bit-identical, 1×1 ULP; envelope certificate for this shape.
- OPEN: other shapes/K (FP32 accumulation error grows with K — the 1-ULP rate at K=12288 is unmeasured);
  board-side signing of the tape head (key exists; this tape is unsigned, hash-chained only);
  a third machine (UNO Q #2, blocked on re-cable).

*Files: `exact_fp16_check.py`, `dump/` (meta, A/B packed codes, scales, D_gpu.f16), `result_thor_cpu.json`,
`board/xhw_result.json`, `tape/xhw-tape.jsonl`. Source of truth: `~/fleet-handoff/data/nvfp4-gemm-dory2/xhw/`.*
