# Anytime-validity on the quantized wire — a LIVE sequential test (experiment #4)

*2026-12-29. DeepSeek lane ran the full sweep; it died on a DeepSeek 402 balance limit during
summary regeneration, and the orchestrator finished the integration from the on-disk artifacts
(all computation was already complete). Builds on #1 (marginal validity phase-diagram), #2
(rounding-budget), and the NVFP4 transport codec. CPU-only, contended box (loadavg ~12–14).*

## Setup

- **seqe-guard** (`~/fleet-handoff/pypi-pending/seqe-guard`) used by path; the harness's e-process
  core was validated against it: **80 streams, rejection step identical** (`test_seqe_guard_parity`).
  7/7 tests pass (exact-vs-vectorised parity, transport tie, rounding monotonicity down ≤ raw ≤ up,
  null means ≈ 1).
- Transport codec = `nvfp4_transport.py` (single source of truth): E2M1 grid, per-16 UE4M3 block
  scale, global scale. Arms: **fp64-control, nvfp4-down, nvfp4-nearest, nvfp4-up, e4m3-down**.
  E-values quantize→dequantize through the actual codec between steps.
- 11 conditions: 3 null processes (bernoulli p=0.5, bounded-uniform, pcal) at N=10⁶ (256 seeds) and
  N=10⁷ (64 seeds); 5 alternatives (bernoulli p=0.60/0.75, bounded-uniform μ=0.25/0.50, pcal θ=0.50)
  at N=10⁶ (256 seeds). α=0.05, reject at wealth ≥ 20 (log₂ ≥ 4.3219). Full sweep 134.9 s wall.
- `summarize.py` re-derives every headline from the CSVs and asserts it: **ALL HEADLINE ASSERTIONS
  PASSED**.

## 1. Anytime-validity is PRESERVED under down/nearest transport (MEASURED)

Null type-I rates at N=10⁷ (64 seeds; Wilson CI; binomial p vs α=0.05):

| null | fp64 | nvfp4-down | nvfp4-nearest | e4m3-down | nvfp4-up |
|---|---|---|---|---|---|
| bernoulli | 3/64 (.047) | 3/64 (.047) | 3/64 (.047) | 3/64 (.047) | 3/64 (.047) |
| bounded-uniform | 4/64 (.063) | **0/64 (.000)** | 5/64 (.078, p=.22) | 0/64 (.000) | **64/64 (1.0)** |
| pcal | 2/64 (.031) | 1/64 (.016) | 1/64 (.016) | 1/64 (.016) | **64/64 (1.0)** |

No down/nearest arm inflates type-I significantly anywhere (all binomial p > 0.01). Downward transport
is conservative (bounded-uniform: 0 crossings vs control's 4). **Sequential validity survives the
lossy wire** — the systems claim of "Four Bits on the Wire" holds for down/nearest, not just marginal
validity.

**Up-rounding is lethal and fast (positive control, MEASURED):** nvfp4-up drives type-I → 1.0 on both
non-dyadic nulls, with **N_critical = 9–14 steps** (pcal 10⁷: 9; bounded 10⁷: 13; 10⁶: 12/14) —
consistent with #2's N_critical=13. The wire is safe only if rounding never biases upward.

**Bernoulli nuance (MEASURED, corrected a wrong assumption):** crossings are identical across all arms
(dyadic-ish betting), but the e-values are *not* all exactly representable on NVFP4's 2-bit mantissa:
NVFP4 rounds the drift by ~1.6e-6 bits/step (down) / ~7.8e-7 (nearest/up); **E4M3 (3-bit mantissa) is
exact**. Validity is unaffected (identical crossings); the lane's original "exact on grid" assertion
was relaxed to the measured bound and documented.

## 2. The power tax can be TOTAL (MEASURED — the headline)

Alternative power at N=10⁶ (256 seeds), median steps-to-reject:

| alternative | fp64 | nvfp4-down | nvfp4-nearest | e4m3-down | nvfp4-up |
|---|---|---|---|---|---|
| bernoulli p=.60 | .492 (52.5) | .492 (52.5) | .492 (52.5) | .492 (52.5) | .492 (52.5) |
| bernoulli p=.75 | 1.0 (19) | 1.0 (19) | 1.0 (19) | 1.0 (19) | 1.0 (19) |
| bounded μ=.25 | 1.0 (31) | **0.0 (never, 256/256)** | 1.0 (34) | 1.0 (55) | 1.0 (12) |
| bounded μ=.50 | 1.0 (14) | 1.0 (**203**) | 1.0 (16) | 1.0 (19) | 1.0 (8) |
| pcal θ=.50 | 1.0 (27) | **0.070 (238/256 never)** | 0.734 (22) | 1.0 (36) | 1.0 (10) |

**Downward NVFP4 transport can silently destroy ALL power**: on bounded μ=0.25 it rejects 0/256 where
FP64 rejects 256/256; on pcal, 18/256. The wealth **collapses** (collapse_rate=1.0 on pcal down/nearest
nulls; alt pcal down drift=NA because every seed's wealth hits zero) — the e-values are floored so hard
that evidence decays instead of accumulating. The test stays *valid* but becomes *useless*. Nearest
rounding preserves power far better (1.0 / 0.734); **8-bit E4M3-down preserves power in every case**.
Up-rounding shows power 1.0 everywhere but is invalid (false rejections under the null) — fast and wrong.

## 3. Quantization efficiency of statistical evidence (MEASURED)

Bits of evidence lost per transported bit (alt, N=10⁶):

| alternative | nvfp4-down | nvfp4-nearest | e4m3-down |
|---|---|---|---|
| bounded μ=.25 | 5.84e-2 | 3.23e-3 | 8.39e-3 |
| bounded μ=.50 | 6.54e-2 | 3.99e-3 | 9.30e-3 |
| bernoulli | ~0 (≤8e-9) | ~0 | 0 |

At 4.5 bits/element transport, downward NVFP4 loses ~0.06 bits of evidence per transported bit on the
hard alternatives (efficiency ratio → 0 or negative); nearest loses ~0.003–0.004 (eff ≈ 0.90–0.94);
E4M3 ~0.008. **There is a precision floor for usefulness, distinct from the validity floor:** validity
survives at 4 bits, but power may not; 8 bits (E4M3) is the usefulness floor in this battery, and
nearest-rounding is the sweet spot (valid AND powerful) where the grid allows it.

## Verdict & claim tags

- MEASURED: anytime-validity preserved under nvfp4-down/nearest and e4m3-down (no significant type-I
  inflation, N to 10⁷); up-rounding breaks it at N_critical=9–14.
- MEASURED: downward NVFP4 power collapse (0.0 on bounded μ=.25, 0.070 on pcal) with wealth collapse;
  nearest/E4M3 preserve power; efficiency metric quantifies evidence lost per transported bit.
- MEASURED: bernoulli crossings arm-identical; NVFP4 rounds drift ~1.6e-6, E4M3 exact.
- OPEN: other α/λ/processes; real (non-synthetic) e-value streams; BF16/FP6 transport arms; whether
  nearest-rounding's symmetry holds for adaptive/data-dependent e-values (here it did).

## Files

`seq_transport.py`, `run_experiment.py`, `summarize.py`, `test_seq_transport.py`,
`results/{seed_runs,summary,efficiency,n_critical}.csv`, `results/{summary.json,transcript.txt,
tests.txt,summary_output.txt}`. Source of truth `~/fleet-handoff/data/sequential-quantized/`.
Published SuperInstance/thor-metal `sequential-quantized/`.
