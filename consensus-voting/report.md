# Experiment #7 — cross-precision consensus voting: a fragility detector

*2026-12-29 · NVIDIA Thor (sm_110a, CUDA 13.5, driver 595.113, 14 cores) · contended: llama-server + other lanes, load ~12–13 · decisions are contention-independent; GPU validation run under the same load.*

**Question.** Can a cheap cross-precision vote predict which numerical claims will flip under quantization — an automatic precision-sensitivity assay emitting a fragility certificate per claim?

**Short answer.** Yes as a *conservative assay*: the six-way vote flags every known-flip witness in two independent control batteries (PH #6: **91/91 = 100.0%** detection, **0/14 = 0.0%** false alarms on known-robust controls; e-value #2: **76/80 = 95.0%** detection on upward-rounding false rejections, **0/124 = 0.0%** false alarms on down-rounding controls) and on real Dory2 weights the margin test flags all 223 flips with 0 false alarms among 3,761 provably robust claims. The non-circular leave-one-precision-out test qualifies it: the vote predicts coarse-target flips well when the target is in the panel, but **NVFP4's block-4-bit flips are only ~40% predictable from FP8/FP6/FP32 dissent alone** — the panel must include the format whose flip you want to predict. Majority consensus is *not* truth: on the PH battery the majority verdict is wrong on **104/119 (87.4%)** of claims.

---

## 1. Method: the assay and the certificate

For each claim (fixed inputs, fixed binary decision) we evaluate at six precision paths — **FP64** (anchor, or exact-over-ℚ for PH), **FP32**, **FP8-E4M3**, **FP6-E2M3**, **FP6-E3M2**, **NVFP4** — quantizing the inputs to each grid, computing, and deciding:

- **FP32**: binary32 operands, binary32 matvec/accumulator.
- **FP8-E4M3 / FP6-E2M3 / FP6-E3M2**: per-row absmax-scaled weights (GEMM) or fixed grid (PH, as in #6); activation per-vector absmax; codes from the exact tables of #6/#10 (`quantizers.py`); binary32 accumulation.
- **NVFP4**: exact decode of the checkpoint's native packed E2M1 codes + E4M3 block scales × global scale; activations quantized per block-16 (E4M3 block scale, E2M1 grid); binary32 accumulation. `gpu_check.py` validates this vote against the real cuBLASLt FP4 tensor-core GEMV.
- **e-values**: the log2-wealth accumulator family of #2 (win +log2 1.5, loss −1, reject at log2(wealth) ≥ log2 20); increments rounded to the format, f32 accumulator for FP32, f64 sum of rounded increments for narrow formats. Our simulator reproduces #2's `null_runs.csv` first-cross on **255/255** checked (config, seed) pairs.

Certificate (`fragility-certificate/v1`, `certificates.json`):

```
{ claim_id, claim_class, statement, anchor_precision, anchor_verdict,
  votes: {fp64, fp32, fp8_e4m3, fp6_e2m3, fp6_e3m2, nvfp4},
  consensus, consensus_agrees_with_anchor,
  fragile: bool,            # any vote differs from anchor_verdict
  disagreeing_precisions: [...],
  margin, margin_kind,      # abs_decision_margin | sig_bits_headroom |
                            # log2_distance_to_threshold
  perturbation,             # max |value_p - value_anchor| across formats
  margin_ratio,             # margin / perturbation (where measurable)
  tag }                     # known_fragile | known_robust | ... (controls)
```

**Claim battery — 5,063 claims in 9 classes.**
| claim class | n | fragile | fragile rate | majority wrong | majority-wrong rate | ties |
|---|---|---|---|---|---|---|
| `evalue_null_down` | 128 | 4 | 3.1% | 4 | 3.1% | 0 |
| `evalue_null_nearest` | 160 | 5 | 3.1% | 0 | 0.0% | 0 |
| `evalue_null_up` | 160 | 76 | 47.5% | 1 | 0.6% | 0 |
| `evalue_power_down` | 150 | 42 | 28.0% | 37 | 24.7% | 17 |
| `evalue_power_nearest` | 250 | 67 | 26.8% | 0 | 0.0% | 0 |
| `gemm_argmax` | 4 | 1 | 25.0% | 0 | 0.0% | 0 |
| `gemm_order` | 2044 | 108 | 5.3% | 6 | 0.3% | 6 |
| `gemm_sign` | 2048 | 114 | 5.6% | 8 | 0.4% | 7 |
| `ph_identity` | 119 | 105 | 88.2% | 104 | 87.4% | 16 |
| **TOTAL** | 5063 | 522 | 10.3% | 160 | 3.2% |  |

Sources: PH = identity-death #6 phase.csv (17 seeds × 7 scales, exact-over-ℚ truth always Ph); GEMM = real Dory2.0-4B-NVFP4 `q_proj_L0` (N=512, K=3072), 4 fixed activation vectors; e-value = rounding-budget #2 log-accumulator configs (null p=1/2 nearest/down/up with N=10…10000; power p=3/4 nearest/down with N=14…30).

## 2. Which precisions dissent, and which claim classes are fragile

| rank | precision | all dissents | rate | PH (119) | GEMM (4096) | e-value (848) |
|---|---|---|---|---|---|---|
| 1 | `nvfp4` | 415 | 8.2% | 105 | 129 | 181 |
| 2 | `fp6_e3m2` | 236 | 4.7% | 98 | 83 | 55 |
| 3 | `fp8_e4m3` | 200 | 4.0% | 99 | 47 | 54 |
| 4 | `fp6_e2m3` | 197 | 3.9% | 96 | 46 | 55 |
| 5 | `fp64` | 19 | 0.4% | 19 | 0 | 0 |
| 6 | `fp32` | 18 | 0.4% | 18 | 0 | 0 |

Dissent ranking is dominated by **NVFP4 (415 / 5063 = 8.2% of all votes)** — it is the coarsest grid (2 significand bits, block-16 scale). Then FP6-E3M2 (236, 4.7%), FP8-E4M3 (200, 4.0%), FP6-E2M3 (197, 3.9%). FP64 (19) and FP32 (18) dissents occur **only in the PH class**, where the anchor is exact-over-ℚ and FP64 itself flips on high-significand seeds (the #6 boundary); FP64 is never outvoted as the GEMM/e-value anchor, and FP32 never disagrees with it there. Fragility rate by class: `ph_identity` **88.2%**, `evalue_null_up` **47.5%**, `evalue_power_down` 28.0%, `evalue_power_nearest` 26.8%, GEMM sign/order **5.6% / 5.3%**, GEMM argmax 1/4.

## 3. Per-claim certificate excerpts (verbatim from `certificates.json`)

PH known-fragile (wa_x5, 10¹ — FP6/NVFP4 flip, FP64/FP32/FP8 stay Ph; consensus tie):

```json
  {
   "claim_id": "ph:wa_x5:e1",
   "claim_class": "ph_identity",
   "statement": "PH seed wa_x5 scaled by 10^1: ||r'||^2 is a perfect square (Ph)",
   "anchor_precision": "exact_Q",
   "anchor_verdict": "Ph",
   "votes": {
    "fp64": "Ph",
    "fp32": "Ph",
    "fp8_e4m3": "Ph",
    "fp6_e2m3": "NotPh",
    "fp6_e3m2": "NotPh",
    "nvfp4": "NotPh"
   },
   "consensus": "tie",
   "consensus_agrees_with_anchor": false,
   "fragile": true,
   "disagreeing_precisions": [
    "fp6_e2m3",
    "fp6_e3m2",
    "nvfp4"
   ],
   "margin": -2.0,
   "margin_kind": "sig_bits_headroom",
   "perturbation": 0.8125,
   "margin_ratio": null,
   "min_precision_margin": null,
   "tag": "known_fragile",
   "extra": {
    "seed": "wa_x5",
    "scale_exp": 1,
    "dyadic": true,
    "need_sig_bits": 4,
    "max_coeff_bits": 6,
    "changed_coords": {
     "fp64": 0,
     "fp32": 0,
     "fp8_e4m3": 0,
     "fp6_e2m3": 7,
     "fp6_e3m2": 3,
     "nvfp4_e2m1": 7
    },
    "overflow_grids": [
     "fp6_e2m3",
     "fp6_e3m2"
    ],
    "in_clean_flips": true
   },
   "values": null
  },
```

PH known-robust control (b1_x5, 10⁰ — all six vote Ph):

```json
  {
   "claim_id": "ph:b1_x5:e0",
   "claim_class": "ph_identity",
   "statement": "PH seed b1_x5 scaled by 10^0: ||r'||^2 is a perfect square (Ph)",
   "anchor_precision": "exact_Q",
   "anchor_verdict": "Ph",
   "votes": {
    "fp64": "Ph",
    "fp32": "Ph",
    "fp8_e4m3": "Ph",
    "fp6_e2m3": "Ph",
    "fp6_e3m2": "Ph",
    "nvfp4": "Ph"
   },
   "consensus": "Ph",
   "consensus_agrees_with_anchor": true,
   "fragile": false,
   "disagreeing_precisions": [],
   "margin": 1.0,
   "margin_kind": "sig_bits_headroom",
   "perturbation": 0.03125,
   "margin_ratio": null,
   "min_precision_margin": null,
   "tag": "known_robust",
   "extra": {
    "seed": "b1_x5",
    "scale_exp": 0,
    "dyadic": true,
    "need_sig_bits": 1,
    "max_coeff_bits": 1,
    "changed_coords": {
     "fp64": 0,
     "fp32": 0,
     "fp8_e4m3": 0,
     "fp6_e2m3": 0,
     "fp6_e3m2": 0,
     "nvfp4_e2m1": 5
    },
    "overflow_grids": [],
    "in_clean_flips": false
   },
   "values": null
  },
```

PH full-dissent flip (wa_x85, 10⁰ — majority is NotPh although exact truth is Ph):

```json
  {
   "claim_id": "ph:wa_x85:e0",
   "claim_class": "ph_identity",
   "statement": "PH seed wa_x85 scaled by 10^0: ||r'||^2 is a perfect square (Ph)",
   "anchor_precision": "exact_Q",
   "anchor_verdict": "Ph",
   "votes": {
    "fp64": "Ph",
    "fp32": "Ph",
    "fp8_e4m3": "NotPh",
    "fp6_e2m3": "NotPh",
    "fp6_e3m2": "NotPh",
    "nvfp4": "NotPh"
   },
   "consensus": "NotPh",
   "consensus_agrees_with_anchor": false,
   "fragile": true,
   "disagreeing_precisions": [
    "fp8_e4m3",
    "fp6_e2m3",
    "fp6_e3m2",
    "nvfp4"
   ],
   "margin": -4.0,
   "margin_kind": "sig_bits_headroom",
   "perturbation": 0.8897059,
   "margin_ratio": null,
   "min_precision_margin": null,
   "tag": "known_fragile",
   "extra": {
    "seed": "wa_x85",
    "scale_exp": 0,
    "dyadic": true,
    "need_sig_bits": 6,
    "max_coeff_bits": 7,
    "changed_coords": {
     "fp64": 0,
     "fp32": 0,
     "fp8_e4m3": 7,
     "fp6_e2m3": 7,
     "fp6_e3m2": 7,
     "nvfp4_e2m1": 7
    },
    "overflow_grids": [
     "fp6_e2m3",
     "fp6_e3m2"
    ],
    "in_clean_flips": true
   },
   "values": null
  },
```

GEMM fragile sign claim (fp6_e3m2 dissents; margin 0.0158 vs perturbation 0.275):

```json
  {
   "claim_id": "gemm:q_proj:s0:sign:0",
   "claim_class": "gemm_sign",
   "statement": "y[0] > 0 (x seed 0)",
   "anchor_precision": "fp64",
   "anchor_verdict": true,
   "votes": {
    "fp64": true,
    "fp32": true,
    "fp8_e4m3": true,
    "fp6_e2m3": true,
    "fp6_e3m2": false,
    "nvfp4": true
   },
   "consensus": true,
   "consensus_agrees_with_anchor": true,
   "fragile": true,
   "disagreeing_precisions": [
    "fp6_e3m2"
   ],
   "margin": 0.01583288202597306,
   "margin_kind": "abs_decision_margin",
   "perturbation": 0.2754587422816594,
   "margin_ratio": 0.05747823392653037,
   "min_precision_margin": -0.09331254661083221,
   "tag": "margin_at_risk",
   "extra": {},
   "values": {
    "fp64": 0.01583288202597306,
    "fp32": 0.015833064913749695,
    "fp8_e4m3": 0.04469679668545723,
    "fp6_e2m3": 0.09850217401981354,
    "fp6_e3m2": -0.09331254661083221,
    "nvfp4": 0.29129162430763245
   }
  },
```

GEMM fragile sign claim with tiny margin (0.00155; fp6_e2m3 dissents):

```json
  {
   "claim_id": "gemm:q_proj:s3:sign:77",
   "claim_class": "gemm_sign",
   "statement": "y[77] > 0 (x seed 3)",
   "anchor_precision": "fp64",
   "anchor_verdict": true,
   "votes": {
    "fp64": true,
    "fp32": true,
    "fp8_e4m3": true,
    "fp6_e2m3": false,
    "fp6_e3m2": true,
    "nvfp4": true
   },
   "consensus": true,
   "consensus_agrees_with_anchor": true,
   "fragile": true,
   "disagreeing_precisions": [
    "fp6_e2m3"
   ],
   "margin": 0.0015479821353242135,
   "margin_kind": "abs_decision_margin",
   "perturbation": 0.07431187745043781,
   "margin_ratio": 0.02083088448891145,
   "min_precision_margin": -0.0438271202147007,
   "tag": "margin_at_risk",
   "extra": {},
   "values": {
    "fp64": 0.0015479821353242135,
    "fp32": 0.0015477666165679693,
    "fp8_e4m3": 0.0072799669578671455,
    "fp6_e2m3": -0.0438271202147007,
    "fp6_e3m2": 0.07585985958576202,
    "nvfp4": 0.05537515878677368
   }
  },
```

GEMM fragile argmax claim:

```json
  {
   "claim_id": "gemm:q_proj:s2:argmax",
   "claim_class": "gemm_argmax",
   "statement": "argmax(y) == 175 (x seed 2)",
   "anchor_precision": "fp64",
   "anchor_verdict": true,
   "votes": {
    "fp64": true,
    "fp32": true,
    "fp8_e4m3": true,
    "fp6_e2m3": true,
    "fp6_e3m2": false,
    "nvfp4": true
   },
   "consensus": true,
   "consensus_agrees_with_anchor": true,
   "fragile": true,
   "disagreeing_precisions": [
    "fp6_e3m2"
   ],
   "margin": 0.28024944228162063,
   "margin_kind": "abs_decision_margin",
   "perturbation": 0.4263013942814897,
   "margin_ratio": 0.6573974329921379,
   "min_precision_margin": -0.12079858779907227,
   "tag": "margin_at_risk",
   "extra": {
    "argmax_row": 175,
    "seed": 2
   },
   "values": {
    "fp64": 0.28024944228162063,
    "fp32": 0.28024721145629883,
    "fp8_e4m3": 0.31100964546203613,
    "fp6_e2m3": 0.23775339126586914,
    "fp6_e3m2": -0.12079858779907227,
    "nvfp4": 0.7065508365631104
   }
  },
```

e-value known-fragile (upward rounding, NVFP4 crosses wealth 20 by N=1000; exact null should not reject):

```json
  {
   "claim_id": "ev:evalue_null_up:s1:N1000",
   "claim_class": "evalue_null_up",
   "statement": "e-process (p=1/2, policy=up, seed 1): wealth >= 20 (reject) within 1000 steps",
   "anchor_precision": "fp64",
   "anchor_verdict": false,
   "votes": {
    "fp64": false,
    "fp32": false,
    "fp8_e4m3": false,
    "fp6_e2m3": false,
    "fp6_e3m2": false,
    "nvfp4": true
   },
   "consensus": false,
   "consensus_agrees_with_anchor": true,
   "fragile": true,
   "disagreeing_precisions": [
    "nvfp4"
   ],
   "margin": 2.1324530847911753,
   "margin_kind": "log2_distance_to_threshold",
   "perturbation": 50.06052498990381,
   "margin_ratio": 0.04259749743378136,
   "min_precision_margin": null,
   "tag": "known_fragile",
   "extra": {
    "family": "evalue_null_up",
    "policy": "up",
    "p_win": [
     1,
     2
    ],
    "seed": 1,
    "N": 1000,
    "first_cross_step": {
     "fp64": 0,
     "fp32": 0,
     "fp8_e4m3": 0,
     "fp6_e2m3": 0,
     "fp6_e3m2": 0,
     "nvfp4": 17
    },
    "tag_note": "#2: upward rounding is lethal to the null e-process (log-nvfp4-up type-I -> 1.0, N_critical=13; prod-e4m3-up N_critical=37)"
   },
   "values": {
    "fp64": 2.1894750100961864,
    "fp32": 2.1894748210906982,
    "fp8_e4m3": 2.75,
    "fp6_e2m3": 2.75,
    "fp6_e3m2": 2.75,
    "nvfp4": 52.25
   }
  },
```

e-value known-robust (downward rounding, all six agree no rejection):

```json
  {
   "claim_id": "ev:evalue_null_down:s0:N1000",
   "claim_class": "evalue_null_down",
   "statement": "e-process (p=1/2, policy=down, seed 0): wealth >= 20 (reject) within 1000 steps",
   "anchor_precision": "fp64",
   "anchor_verdict": false,
   "votes": {
    "fp64": false,
    "fp32": false,
    "fp8_e4m3": false,
    "fp6_e2m3": false,
    "fp6_e3m2": false,
    "nvfp4": false
   },
   "consensus": false,
   "consensus_agrees_with_anchor": true,
   "fragile": false,
   "disagreeing_precisions": [],
   "margin": 3.7369655941662057,
   "margin_kind": "log2_distance_to_threshold",
   "perturbation": 0.11621250072115619,
   "margin_ratio": 32.15631339981913,
   "min_precision_margin": null,
   "tag": "known_robust",
   "extra": {
    "family": "evalue_null_down",
    "policy": "down",
    "p_win": [
     1,
     2
    ],
    "seed": 0,
    "N": 1000,
    "first_cross_step": {
     "fp64": 0,
     "fp32": 0,
     "fp8_e4m3": 0,
     "fp6_e2m3": 0,
     "fp6_e3m2": 0,
     "nvfp4": 0
    },
    "tag_note": ""
   },
   "values": {
    "fp64": 0.5849625007211562,
    "fp32": 0.5849624872207642,
    "fp8_e4m3": 0.5625,
    "fp6_e2m3": 0.5,
    "fp6_e3m2": 0.5,
    "nvfp4": 0.46875
   }
  },
```

e-value precision-sensitive rejection (nearest policy, seed 5, N=13: FP64/FP32/FP6 reject, FP8/NVFP4 do not):

```json
  {
   "claim_id": "ev:evalue_null_nearest:s5:N13",
   "claim_class": "evalue_null_nearest",
   "statement": "e-process (p=1/2, policy=nearest, seed 5): wealth >= 20 (reject) within 13 steps",
   "anchor_precision": "fp64",
   "anchor_verdict": true,
   "votes": {
    "fp64": true,
    "fp32": true,
    "fp8_e4m3": false,
    "fp6_e2m3": true,
    "fp6_e3m2": true,
    "nvfp4": false
   },
   "consensus": true,
   "consensus_agrees_with_anchor": true,
   "fragile": true,
   "disagreeing_precisions": [
    "fp8_e4m3",
    "nvfp4"
   ],
   "margin": -0.11265941304535598,
   "margin_kind": "log2_distance_to_threshold",
   "perturbation": 0.8252125079327177,
   "margin_ratio": 0.13652169830482194,
   "min_precision_margin": null,
   "tag": "control",
   "extra": {
    "family": "evalue_null_nearest",
    "policy": "nearest",
    "p_win": [
     1,
     2
    ],
    "seed": 5,
    "N": 13,
    "first_cross_step": {
     "fp64": 13,
     "fp32": 13,
     "fp8_e4m3": 0,
     "fp6_e2m3": 10,
     "fp6_e3m2": 10,
     "nvfp4": 0
    },
    "tag_note": ""
   },
   "values": {
    "fp64": 4.434587507932718,
    "fp32": 4.434586524963379,
    "fp8_e4m3": 4.1875,
    "fp6_e2m3": 4.875,
    "fp6_e3m2": 4.875,
    "nvfp4": 3.609375
   }
  },
```

Raw wide-CSV rows (unedited `certificates.csv`):

```csv
claim_id,claim_class,statement,anchor_precision,anchor_verdict,vote_fp64,vote_fp32,vote_fp8_e4m3,vote_fp6_e2m3,vote_fp6_e3m2,vote_nvfp4,consensus,consensus_agrees_with_anchor,fragile,n_dissent,disagreeing_precisions,margin,margin_kind,perturbation,margin_ratio,tag
ph:wa_x5:e1,ph_identity,PH seed wa_x5 scaled by 10^1: ||r'||^2 is a perfect square (Ph),exact_Q,Ph,Ph,Ph,Ph,NotPh,NotPh,NotPh,tie,False,True,3,fp6_e2m3|fp6_e3m2|nvfp4,-2.0,sig_bits_headroom,0.8125,,known_fragile
ph:b1_x5:e0,ph_identity,PH seed b1_x5 scaled by 10^0: ||r'||^2 is a perfect square (Ph),exact_Q,Ph,Ph,Ph,Ph,Ph,Ph,Ph,Ph,True,False,0,,1.0,sig_bits_headroom,0.03125,,known_robust
gemm:q_proj:s0:sign:0,gemm_sign,y[0] > 0 (x seed 0),fp64,True,True,True,True,True,False,True,True,True,True,1,fp6_e3m2,0.01583288202597306,abs_decision_margin,0.2754587422816594,0.05747823392653037,margin_at_risk
ev:evalue_null_up:s1:N1000,evalue_null_up,"e-process (p=1/2, policy=up, seed 1): wealth >= 20 (reject) within 1000 steps",fp64,False,False,False,False,False,False,True,False,True,True,1,nvfp4,2.1324530847911753,log2_distance_to_threshold,50.06052498990381,0.04259749743378136,known_fragile
```

## 4. Detector performance

### 4.1 Controls with independent labels

| control battery | n | detected / false alarms | detection | false-alarm rate |
|---|---|---|---|---|
| PH #6 clean-flip witnesses (known fragile) | 91 | 91 | 100.0% | — |
| PH all-six-votes-Ph (known robust) | 14 | 0 | — | 0.0% |
| PH overflow/degenerate flips (unwitnessed) | 14 | 14 | 100.0% | — |
| e-value #2 upward-rounding crossings (known fragile) | 80 | 76 | 95.0% | — |
| e-value #2 down-rounding null, no anchor cross (known robust) | 124 | 0 | — | 0.0% |
| GEMM margin_ratio>1 (provably robust) | 3761 | 0 | — | 0.0% |

Notes: PH controls are #6's own labels. The known-fragile set is the 91 unique (seed, scale) cells carrying a #6 clean-flip witness; the 14 known-robust controls are the `b1` symmetric cells where all six formats answer Ph; the remaining 14 fragile claims are overflow/degenerate flips #6 did not list as clean. e-value detected 76/80: the 4 missed are claims where the FP64 anchor also crosses (a statistical excursion, so all six agree and no rounding dissents); among the 76 claims where the anchor did **not** cross, detection is **76/76 = 100%**. The nearest-policy null family is not a clean control (1/156 anchor-not-crossed claims is a genuine precision-induced crossing).

**GEMM margin is an orthogonal, non-vote fragility signal.** For 4,096 GEMM claims, `margin_ratio = |anchor decision value| / max_p |value_p − value_anchor|`:

| metric | fragile claims (223) | robust claims (3873) |
|---|---|---|
| median margin | 0.078 | 1.102 |
| median margin_ratio | 0.439 | 7.341 |

Predictor `margin_ratio < 1` against the full-vote fragility label: TP=223, FP=112, FN=0, TN=3761 → detection **100.0%**, false-alarm rate **2.89%**, precision 0.666, accuracy 97.3%; AUC of `−margin_ratio` = **0.9901**. Zero of the 3,761 claims with margin_ratio > 1 are flagged. The 112 margin_ratio<1 non-flips are genuinely at risk but were not flipped by these six particular grids.

### 4.2 Non-circular held-out test: leave-one-precision-out (LOPO)

The full six-way vote includes the precision whose flip is being asked about, so control agreement is a consistency check. The predictive question is: *does dissent in the other five formats predict that a claim flips at target precision T?* (Predictor: any vote in the panel excluding T differs from the anchor.)

**PH (119 claims):**

| held-out precision T | positives (T flips) | negatives | TP | detection | FP | false-alarm rate | precision |
|---|---|---|---|---|---|---|---|
| `fp64` | 19 | 100 | 19/19 | 100.0% | 86/100 | 86.0% | 0.181 |
| `fp32` | 18 | 101 | 18/18 | 100.0% | 87/101 | 86.1% | 0.171 |
| `fp8_e4m3` | 99 | 20 | 99/99 | 100.0% | 6/20 | 30.0% | 0.943 |
| `fp6_e2m3` | 96 | 23 | 96/96 | 100.0% | 9/23 | 39.1% | 0.914 |
| `fp6_e3m2` | 98 | 21 | 98/98 | 100.0% | 7/21 | 33.3% | 0.933 |
| `nvfp4` | 105 | 14 | 104/105 | 99.0% | 0/14 | 0.0% | 1.000 |

**GEMM (4,096 claims, all classes):**

| held-out precision T | positives (T flips) | negatives | TP | detection | FP | false-alarm rate | precision |
|---|---|---|---|---|---|---|---|
| `fp32` | 0 | 4096 | 0/0 | n/a | 223/4096 | 5.4% | 0.000 |
| `fp8_e4m3` | 47 | 4049 | 25/47 | 53.2% | 176/4049 | 4.3% | 0.124 |
| `fp6_e2m3` | 46 | 4050 | 36/46 | 78.3% | 177/4050 | 4.4% | 0.169 |
| `fp6_e3m2` | 83 | 4013 | 37/83 | 44.6% | 140/4013 | 3.5% | 0.209 |
| `nvfp4` | 129 | 3967 | 51/129 | 39.5% | 94/3967 | 2.4% | 0.352 |

**GEMM by sub-class (detection / false-alarm rate at NVFP4 and FP6-E2M3):**

| class | held-out T | positives | detection | false-alarm rate | precision |
|---|---|---|---|---|---|
| gemm_sign | `fp8_e4m3` | 22 | 54.5% | 4.5% | 0.115 |
| gemm_sign | `fp6_e2m3` | 28 | 78.6% | 4.3% | 0.204 |
| gemm_sign | `nvfp4` | 65 | 41.5% | 2.5% | 0.355 |
| gemm_order | `fp8_e4m3` | 25 | 52.0% | 4.1% | 0.135 |
| gemm_order | `fp6_e2m3` | 18 | 77.8% | 4.4% | 0.135 |
| gemm_order | `nvfp4` | 64 | 37.5% | 2.2% | 0.353 |

**e-value (848 claims, all classes):**

| held-out precision T | positives (T flips) | negatives | TP | detection | FP | false-alarm rate | precision |
|---|---|---|---|---|---|---|---|
| `fp64` | 0 | 848 | 0/0 | n/a | 194/848 | 22.9% | 0.000 |
| `fp32` | 0 | 848 | 0/0 | n/a | 194/848 | 22.9% | 0.000 |
| `fp8_e4m3` | 54 | 794 | 54/54 | 100.0% | 140/794 | 17.6% | 0.278 |
| `fp6_e2m3` | 55 | 793 | 55/55 | 100.0% | 139/793 | 17.5% | 0.284 |
| `fp6_e3m2` | 55 | 793 | 55/55 | 100.0% | 139/793 | 17.5% | 0.284 |
| `nvfp4` | 181 | 667 | 71/181 | 39.2% | 13/667 | 1.9% | 0.845 |

**Reading LOPO:**

- **PH, target NVFP4:** other-format dissent catches **104/105 = 99.0%** of NVFP4 flips with **0/14** false alarms — the coarse format is the most extreme, so finer formats' dissent is a near-perfect proxy. Target FP8/FP6: 100% detection but 30–39% false alarms (the vote over-predicts a finer target's flips); target FP64: 100% detection but 86.0% false alarms (coarse formats dissenting says nothing about FP64's own 19 flips).
- **GEMM, target NVFP4 (the deployment format):** only **51/129 = 39.5%** of NVFP4 flips are predicted by dissent in {FP32, FP8, FP6-E2M3, FP6-E3M2} (false-alarm rate 94/3967 = 2.37%, precision 0.352). NVFP4's block-4-bit errors flip 78 sign/order/argmax claims where no other format disagrees. Target FP6-E2M3: 78.3% detection / 4.4% FA; FP8: 53.2% / 4.3%; FP6-E3M2: 44.6% / 3.5%.
- **e-value, target NVFP4:** 71/181 = 39.2% detection, 1.95% FA, precision 0.845 (NVFP4 is again the outlier format). Target FP8/FP6: 100% detection with ~17.5% FA. Overall all-precision LOPO: 48.9% GEMM, 68.1% e-value.

### 4.3 The PH within-precision caveat

Identity-death defined 'within-precision' cells (significand fits the format, verdict Ph). Those are **not** robust under a cross-precision vote:

| source grid | within-precision cells | cross-precision flagged | flag rate |
|---|---|---|---|
| `fp64` | 94 | 80 | 85.1% |
| `fp32` | 64 | 50 | 78.1% |
| `fp8_e4m3` | 6 | 2 | 33.3% |
| `fp6_e2m3` | 5 | 1 | 20.0% |
| `fp6_e3m2` | 4 | 1 | 25.0% |
| `nvfp4_e2m1` | 2 | 0 | 0.0% |

A claim that is exact in FP32 (24 significand bits) is still destroyed by an NVFP4/FP6 path; 50/64 (78.1%) of the FP32-within cells are flagged because at least one of the six formats answers NotPh. Only the 14 `b1` cells are exact in every format and unflagged. That is the assay working as intended — precision-robustness is a property of the whole pipeline, not of one grid.

## 5. Real-GPU validation of the NVFP4 vote

The NVFP4 vote path was reproduced with the real cuBLASLt FP4 tensor-core GEMV on Thor (native packed `q_proj_L0` weights, the same four activation vectors, FP16 output):

| decision family | n | GPU vs anchor flips | CPU vs anchor flips | CPU/GPU agreement |
|---|---|---|---|---|
| sign (y[i] > 0) | 2048 | 65 | 65 | 2048/2048 = 100.00% |
| order (y[i] > y[i+1]) | 2044 | 64 | 64 | 2044/2044 = 100.00% |

Argmax: 4/4 GPU votes equal the CPU NVFP4 vote (all four pick the anchor row). Max |y_CPU − y_GPU| = 1.822e-03 (FP16 output rounding only). The raw GPU log:

```
# device=NVIDIA Thor cc=11.0 SMPs=20 cublasLt=131100 load=13.1
# weight=/home/caseydigennaro/fleet-handoff/data/nvfp4-gemm-dory2/weights/q_proj_L0 N=512 K=3072 global_scale=1.031785e-04 M=8
RESULT gemv M=8 N=512 K=3072 out=/home/caseydigennaro/fleet-handoff/data/consensus-voting/gpu_y.f32 load=13.1
```

## 6. Headline answer with numbers

- **Detection rate on known-flip cells:** PH #6 clean flips **91/91 = 100.0%**; e-value #2 upward-rounding false rejections **76/80 = 95.0%** (100% when the FP64 anchor itself does not cross); GEMM full-vote flips **223/223** (and the margin rule flags them with AUC 0.990).
- **False-alarm rate on robust cells:** PH all-six-votes-Ph **0/14 = 0.0%**; e-value down-policy nulls **0/124 = 0.0%**; GEMM margin-guaranteed-robust **0/3,761 = 0.0%**; GEMM margin predictor 112/3,873 = **2.89%** false alarms (precision 0.666).
- **Held-out prediction (non-circular):** including the target in the panel is necessary. For PH→NVFP4 the other formats predict NVFP4 flips at **99.0%** detection / 0.0% FA; for GEMM→NVFP4 only **39.5%** detection / 2.37% FA; for e-value→NVFP4 **39.2%** / 1.95% FA. A cross-precision vote is a high-recall *fragility assay*, not a universal predictor of one held-out format.
- **Majority voting is not truth:** on PH the majority verdict is wrong on 104/119 (87.4%) claims (the true answer is always Ph; narrow formats outvote it). The detector's useful output is the **disagreement flag + margin**, not the consensus value.
- **Most fragile claim classes:** PH perfect-square decisions (88.2%), upward-rounded e-value nulls (47.5%), e-value power-decision timing (27–28%), then real-weight GEMM sign/order (5.3–5.6%). NVFP4 dissents most (8.2% of all votes), then FP6-E3M2 (4.7%), FP8-E4M3 (4.0%), FP6-E2M3 (3.9%); FP64/FP32 dissent only in PH.

## 7. Caveats / limitations

- **PH votes are #6's stored verdicts** from `identity-death/results/phase.csv` (same harness grids), not recomputed here; the assay's PH numbers are a validation against #6's flip witnesses, not independent of the grid tables.
- **GEMM and e-value votes are exact CPU emulations** of the operand grids + accumulator arithmetic (the #3/#10 reference convention). The NVFP4 GEMM vote was validated on the real tensor cores (100% decision agreement); the FP8/FP6 GEMM paths were not run on tensor cores in this lane. Native NVFP4 weights are the checkpoint's own packed codes; FP8/FP6 weights are per-row absmax re-quantizations of those decoded values (a strong, not strawman, scaling).
- **e-value fragility confounds format with rounding policy**: the up-policy battery is fragile because upward rounding moves the increments (as in #2); the nearest/down batteries are mostly robust. This is a real property of the e-process, not an artifact of the vote.
- **Contention:** load ~12–13 from llama-server/other lanes during the run; decisions are deterministic functions of inputs and grids (GPU run repeated the same decisions). No timing claims are made.
- **`margin_ratio` uses the observed six-format deviation**, not a worst-case error bound; margin_ratio > 1 therefore guarantees robustness *for these six paths* but a different/unseen quantization could exceed it.

## 8. Files and reproduction

All code/data live in `~/fleet-handoff/data/consensus-voting/` and are published under `consensus-voting/` in SuperInstance/thor-metal:

- `quantizers.py`, `ph_claims.py`, `gemm_claims.py`, `evalue_claims.py`, `assay.py`, `detector_eval.py`, `gpu_check.py`, `make_report.py`
- `gpu_nvfp4_validate.cu` (sm_110a build; no PTX/NVRTC JIT)
- `certificates.json` (5,063 fragility certificates), `certificates.csv`, `votes_long.csv` (30,378 claim×precision rows)
- `detector_eval.json`, `detector_summary.csv`, `lopo.csv`, `dissent_ranking.csv`, `claim_class_fragility.csv`, `gpu_validation.json`, `run_meta.json`, `logs/`
- `run_all.sh` — end-to-end rerun (≈5 s CPU + GPU check)

Report also at `~/fleet-handoff/reports/consensus-voting.md`. Published commit: **0a827f1** (`SuperInstance/thor-metal`, `consensus-voting/`).
