# consensus-voting — cross-precision consensus voting as a fragility detector

Experiment #7 of `~/fleet-handoff/reports/groundbreaking-experiments.md`.
Report: `../../reports/consensus-voting.md`.

The assay runs the same numerical claim at six precisions — **FP64 (anchor),
FP32, FP8-E4M3, FP6-E2M3, FP6-E3M2, NVFP4** — quantizing the inputs per grid,
computing, and deciding.  Where the precisions disagree the claim is flagged
**numerically fragile**.  Every claim gets a machine-readable
`fragility-certificate/v1` record.

## Claim battery (5,063 claims)

| class | source | claims |
|---|---|---|
| `ph_identity` | identity-death #6 phase.csv (17 seeds x 7 scales, exact-over-Q truth Ph) | 119 |
| `gemm_sign` | real Dory2.0-4B-NVFP4 `q_proj_L0` weights (N=512, K=3072), 4 fixed activation vectors, `y[i] > 0` | 2048 |
| `gemm_order` | same, adjacent-row order `y[i] > y[i+1]` | 2044 |
| `gemm_argmax` | same, `argmax(y) == anchor row` | 4 |
| `evalue_*` | rounding-budget #2 log2-wealth e-process (null p=1/2 nearest/down/up; power p=3/4 nearest/down) | 848 |

Controls: PH known-fragile = #6 clean flip witnesses (91); PH known-robust =
all-six-votes-Ph cells (14); e-value known-fragile = #2 upward-rounding false
rejections; e-value known-robust = down-policy nulls with no anchor crossing;
GEMM margin-guaranteed-robust = `margin_ratio > 1` (3761).

## Files

- `quantizers.py` — exact E4M3 / FP6-E2M3 / FP6-E3M2 / E2M1 tables + NVFP4
  block-16 quantizer (matches fp6_common.h and rounding-budget).
- `ph_claims.py`, `gemm_claims.py`, `evalue_claims.py` — claim builders.
- `assay.py` — builds all claims, normalizes votes, emits certificates.
- `detector_eval.py` — controls, leave-one-precision-out (LOPO), dissent
  ranking, margin analysis, aggregates.
- `gpu_nvfp4_validate.cu` + `gpu_check.py` — real cuBLASLt FP4 tensor-core GEMV
  check of the NVFP4 vote path (built `-arch=sm_110a`; 2048/2048 sign and
  2044/2044 order decisions identical to the CPU NVFP4 vote).
- Outputs: `certificates.json` (full certificates), `certificates.csv` (wide),
  `votes_long.csv` (per claim x precision), `detector_eval.json`,
  `detector_summary.csv`, `lopo.csv`, `dissent_ranking.csv`,
  `claim_class_fragility.csv`, `gpu_validation.json`, `run_meta.json`, `logs/`.

## Reproduce

```bash
./run_all.sh
# GPU validation binary (already built; rebuild if needed):
head -n 170 ../nvfp4-gemm-dory2/dory2_gemm.cu > gpu_nvfp4_validate.cu
# append the gemv main from the checked-in file's tail (lines 171+), then:
/usr/local/cuda/bin/nvcc -O3 -arch=sm_110a -std=c++17 -o gpu_nvfp4_validate gpu_nvfp4_validate.cu -lcublasLt -lcublas
```

## Certificate fields

`claim_id, claim_class, statement, anchor_precision, anchor_verdict, votes{6},
consensus, consensus_agrees_with_anchor, fragile, disagreeing_precisions,
margin, margin_kind, perturbation, margin_ratio, tag`.

	exttt{margin_kind}: `abs_decision_margin` (GEMM decision functional),
`sig_bits_headroom` (PH: min over formats of P_bits - need_sig_bits),
`log2_distance_to_threshold` (e-value: log2(20) - max_log2_wealth).
`fragile = any vote differs from the anchor verdict`.
