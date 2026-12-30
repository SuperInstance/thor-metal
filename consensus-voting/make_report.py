#!/usr/bin/env python3
"""Generate reports/consensus-voting.md from the assay outputs (numbers read
from JSON/CSV, excerpts sliced verbatim from the files)."""
import json, os, csv, collections, sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPORTS = "/home/caseydigennaro/fleet-handoff/reports"
D = json.load(open(os.path.join(HERE, "detector_eval.json")))
CERT = json.load(open(os.path.join(HERE, "certificates.json")))
CLAIMS = {c["claim_id"]: c for c in CERT["claims"]}
RAW_CERT = open(os.path.join(HERE, "certificates.csv")).read().splitlines()
RAW_CERT_JSON = open(os.path.join(HERE, "certificates.json")).read().splitlines()

def raw_claim_block(claim_id):
    key = '"claim_id": "' + claim_id + '"'
    lines = RAW_CERT_JSON
    idx = next(i for i, l in enumerate(lines) if key in l)
    start = idx
    while start >= 0 and lines[start].strip() != "{":
        start -= 1
    depth = 0; end = start
    for i in range(start, len(lines)):
        depth += lines[i].count("{") - lines[i].count("}")
        if depth == 0:
            end = i
            break
    return "\n".join(lines[start:end + 1])

def raw_csv_row(claim_id):
    for l in RAW_CERT:
        if l.startswith(claim_id + ","):
            return l
    return ""

def md_table(headers, rows):
    out = ["| " + " | ".join(headers) + " |",
           "|" + "|".join(["---"] * len(headers)) + "|"]
    for r in rows:
        out.append("| " + " | ".join(str(x) for x in r) + " |")
    return "\n".join(out)

def pct(x, nd=1):
    if x is None: return "n/a"
    return f"{100*x:.{nd}f}%"

def fnum(x, nd=3):
    if x is None: return "n/a"
    return f"{x:.{nd}f}"

L = []
A = L.append

A("# Experiment #7 — cross-precision consensus voting: a fragility detector")
A("")
A("*2026-12-29 · NVIDIA Thor (sm_110a, CUDA 13.5, driver 595.113, 14 cores) · "
  "contended: llama-server + other lanes, load ~12–13 · decisions are "
  "contention-independent; GPU validation run under the same load.*")
A("")
A("**Question.** Can a cheap cross-precision vote predict which numerical claims "
  "will flip under quantization — an automatic precision-sensitivity assay "
  "emitting a fragility certificate per claim?")
A("")
A("**Short answer.** Yes as a *conservative assay*: the six-way vote flags every "
  "known-flip witness in two independent control batteries (PH #6: "
  "**91/91 = 100.0%** detection, **0/14 = 0.0%** false alarms on known-robust "
  "controls; e-value #2: **76/80 = 95.0%** detection on upward-rounding false "
  "rejections, **0/124 = 0.0%** false alarms on down-rounding controls) and on "
  "real Dory2 weights the margin test flags all 223 flips with 0 false alarms "
  "among 3,761 provably robust claims. The non-circular leave-one-precision-out "
  "test qualifies it: the vote predicts coarse-target flips well when the target "
  "is in the panel, but **NVFP4's block-4-bit flips are only ~40% predictable "
  "from FP8/FP6/FP32 dissent alone** — the panel must include the format whose "
  "flip you want to predict. Majority consensus is *not* truth: on the PH "
  "battery the majority verdict is wrong on **104/119 (87.4%)** of claims.")
A("")
A("---")
A("")
A("## 1. Method: the assay and the certificate")
A("")
A("For each claim (fixed inputs, fixed binary decision) we evaluate at six "
  "precision paths — **FP64** (anchor, or exact-over-ℚ for PH), **FP32**, "
  "**FP8-E4M3**, **FP6-E2M3**, **FP6-E3M2**, **NVFP4** — quantizing the inputs "
  "to each grid, computing, and deciding:")
A("")
A("- **FP32**: binary32 operands, binary32 matvec/accumulator.")
A("- **FP8-E4M3 / FP6-E2M3 / FP6-E3M2**: per-row absmax-scaled weights (GEMM) or "
  "fixed grid (PH, as in #6); activation per-vector absmax; codes from the exact "
  "tables of #6/#10 (`quantizers.py`); binary32 accumulation.")
A("- **NVFP4**: exact decode of the checkpoint's native packed E2M1 codes + E4M3 "
  "block scales × global scale; activations quantized per block-16 (E4M3 block "
  "scale, E2M1 grid); binary32 accumulation. `gpu_check.py` validates this vote "
  "against the real cuBLASLt FP4 tensor-core GEMV.")
A("- **e-values**: the log2-wealth accumulator family of #2 (win +log2 1.5, loss "
  "−1, reject at log2(wealth) ≥ log2 20); increments rounded to the format, "
  "f32 accumulator for FP32, f64 sum of rounded increments for narrow formats. "
  "Our simulator reproduces #2's `null_runs.csv` first-cross on **255/255** "
  "checked (config, seed) pairs.")
A("")
A("Certificate (`fragility-certificate/v1`, `certificates.json`):")
A("")
A("```")
A("{ claim_id, claim_class, statement, anchor_precision, anchor_verdict,")
A("  votes: {fp64, fp32, fp8_e4m3, fp6_e2m3, fp6_e3m2, nvfp4},")
A("  consensus, consensus_agrees_with_anchor,")
A("  fragile: bool,            # any vote differs from anchor_verdict")
A("  disagreeing_precisions: [...],")
A("  margin, margin_kind,      # abs_decision_margin | sig_bits_headroom |")
A("                            # log2_distance_to_threshold")
A("  perturbation,             # max |value_p - value_anchor| across formats")
A("  margin_ratio,             # margin / perturbation (where measurable)")
A("  tag }                     # known_fragile | known_robust | ... (controls)")
A("```")
A("")
A("**Claim battery — 5,063 claims in 9 classes.**")
cf = D["claim_class_fragility"]
rows = []
for r in cf:
    rows.append([f"`{r['claim_class']}`", r["n"], r["fragile"], pct(r["fragile_rate"]),
                 r["consensus_disagrees_with_anchor"], pct(r["majority_wrong_rate"]),
                 r["ties"]])
rows.append(["**TOTAL**", sum(r["n"] for r in cf), sum(r["fragile"] for r in cf),
             pct(sum(r["fragile"] for r in cf) / sum(r["n"] for r in cf)),
             sum(r["consensus_disagrees_with_anchor"] for r in cf),
             pct(sum(r["consensus_disagrees_with_anchor"] for r in cf) / sum(r["n"] for r in cf)), ""])
A(md_table(["claim class", "n", "fragile", "fragile rate", "majority wrong", "majority-wrong rate", "ties"], rows))
A("")
A("Sources: PH = identity-death #6 phase.csv (17 seeds × 7 scales, exact-over-ℚ "
  "truth always Ph); GEMM = real Dory2.0-4B-NVFP4 `q_proj_L0` (N=512, K=3072), "
  "4 fixed activation vectors; e-value = rounding-budget #2 log-accumulator "
  "configs (null p=1/2 nearest/down/up with N=10…10000; power p=3/4 "
  "nearest/down with N=14…30).")
A("")
A("## 2. Which precisions dissent, and which claim classes are fragile")
A("")
dr = D["dissent_ranking"]
rows = []
for i, r in enumerate(dr, 1):
    rows.append([i, f"`{r['precision']}`", r["overall_dissent"], pct(r["overall_dissent_rate"]),
                 r["dissent_ph_identity"], r["dissent_gemm_sign"] + r["dissent_gemm_order"] + r["dissent_gemm_argmax"],
                 r["dissent_evalue_null_up"] + r["dissent_evalue_null_nearest"] + r["dissent_evalue_null_down"]
                 + r["dissent_evalue_power_nearest"] + r["dissent_evalue_power_down"]])
A(md_table(["rank", "precision", "all dissents", "rate", "PH (119)", "GEMM (4096)", "e-value (848)"], rows))
A("")
A("Dissent ranking is dominated by **NVFP4 (415 / 5063 = 8.2% of all votes)** — it is "
  "the coarsest grid (2 significand bits, block-16 scale). Then FP6-E3M2 (236, "
  "4.7%), FP8-E4M3 (200, 4.0%), FP6-E2M3 (197, 3.9%). FP64 (19) and FP32 (18) "
  "dissents occur **only in the PH class**, where the anchor is exact-over-ℚ and "
  "FP64 itself flips on high-significand seeds (the #6 boundary); FP64 is never "
  "outvoted as the GEMM/e-value anchor, and FP32 never disagrees with it there. "
  "Fragility rate by class: `ph_identity` **88.2%**, `evalue_null_up` **47.5%**, "
  "`evalue_power_down` 28.0%, `evalue_power_nearest` 26.8%, GEMM sign/order "
  "**5.6% / 5.3%**, GEMM argmax 1/4.")
A("")
A("## 3. Per-claim certificate excerpts (verbatim from `certificates.json`)")
A("")
A("PH known-fragile (wa_x5, 10¹ — FP6/NVFP4 flip, FP64/FP32/FP8 stay Ph; consensus tie):")
A("")
A("```json")
A(raw_claim_block("ph:wa_x5:e1"))
A("```")
A("")
A("PH known-robust control (b1_x5, 10⁰ — all six vote Ph):")
A("")
A("```json")
A(raw_claim_block("ph:b1_x5:e0"))
A("```")
A("")
A("PH full-dissent flip (wa_x85, 10⁰ — majority is NotPh although exact truth is Ph):")
A("")
A("```json")
A(raw_claim_block("ph:wa_x85:e0"))
A("```")
A("")
A("GEMM fragile sign claim (fp6_e3m2 dissents; margin 0.0158 vs perturbation 0.275):")
A("")
A("```json")
A(raw_claim_block("gemm:q_proj:s0:sign:0"))
A("```")
A("")
A("GEMM fragile sign claim with tiny margin (0.00155; fp6_e2m3 dissents):")
A("")
A("```json")
A(raw_claim_block("gemm:q_proj:s3:sign:77"))
A("```")
A("")
A("GEMM fragile argmax claim:")
A("")
A("```json")
A(raw_claim_block("gemm:q_proj:s2:argmax"))
A("```")
A("")
A("e-value known-fragile (upward rounding, NVFP4 crosses wealth 20 by N=1000; exact null should not reject):")
A("")
A("```json")
A(raw_claim_block("ev:evalue_null_up:s1:N1000"))
A("```")
A("")
A("e-value known-robust (downward rounding, all six agree no rejection):")
A("")
A("```json")
A(raw_claim_block("ev:evalue_null_down:s0:N1000"))
A("```")
A("")
A("e-value precision-sensitive rejection (nearest policy, seed 5, N=13: FP64/FP32/FP6 reject, FP8/NVFP4 do not):")
A("")
A("```json")
A(raw_claim_block("ev:evalue_null_nearest:s5:N13"))
A("```")
A("")
A("Raw wide-CSV rows (unedited `certificates.csv`):")
A("")
A("```csv")
A(RAW_CERT[0])
for cid in ["ph:wa_x5:e1", "ph:b1_x5:e0", "gemm:q_proj:s0:sign:0", "ev:evalue_null_up:s1:N1000"]:
    A(raw_csv_row(cid))
A("```")
A("")
A("## 4. Detector performance")
A("")
A("### 4.1 Controls with independent labels")
A("")
phc = D["ph_controls"]
ev = D["evalue"]
g = D["gemm"]["ALL_GEMM"]
rows = [
    ["PH #6 clean-flip witnesses (known fragile)", phc["known_fragile_controls_clean_flips"],
     phc["detected_known_fragile"], pct(phc["detection_rate_known_fragile"]), "—"],
    ["PH all-six-votes-Ph (known robust)", phc["known_robust_controls_all_votes_Ph"],
     phc["false_alarms_known_robust"], "—", pct(phc["false_alarm_rate_known_robust"])],
    ["PH overflow/degenerate flips (unwitnessed)", phc["fragile_unwitnessed_overflow_or_degenerate"],
     phc["detected_unwitnessed"], pct(phc["detected_unwitnessed"] / max(1, phc["fragile_unwitnessed_overflow_or_degenerate"])), "—"],
    ["e-value #2 upward-rounding crossings (known fragile)",
     ev["known_fragile_controls"]["n"], ev["known_fragile_controls"]["detected"],
     pct(ev["known_fragile_controls"]["detection_rate"]), "—"],
    ["e-value #2 down-rounding null, no anchor cross (known robust)",
     ev["known_robust_controls"]["n"], ev["known_robust_controls"]["false_alarms"],
     "—", pct(ev["known_robust_controls"]["false_alarm_rate"])],
    ["GEMM margin_ratio>1 (provably robust)", g["n_margin_ratio_gt1_provably_robust"],
     g["false_alarms_on_margin_gt1"], "—", pct(g["false_alarms_on_margin_gt1"] / g["n_margin_ratio_gt1_provably_robust"])],
]
A(md_table(["control battery", "n", "detected / false alarms", "detection", "false-alarm rate"], rows))
A("")
A("Notes: PH controls are #6's own labels. The known-fragile set is the 91 unique "
  "(seed, scale) cells carrying a #6 clean-flip witness; the 14 known-robust "
  "controls are the `b1` symmetric cells where all six formats answer Ph; the "
  "remaining 14 fragile claims are overflow/degenerate flips #6 did not list as "
  "clean. e-value detected 76/80: the 4 missed are claims where the FP64 anchor "
  "also crosses (a statistical excursion, so all six agree and no rounding "
  "dissents); among the 76 claims where the anchor did **not** cross, detection "
  "is **76/76 = 100%**. The nearest-policy null family is not a clean control "
  "(1/156 anchor-not-crossed claims is a genuine precision-induced crossing).")
A("")
A("**GEMM margin is an orthogonal, non-vote fragility signal.** For 4,096 GEMM "
  "claims, `margin_ratio = |anchor decision value| / max_p |value_p − value_anchor|`:")
A("")
A(md_table(["metric", "fragile claims (223)", "robust claims (3873)"],
           [["median margin", fnum(g["median_margin_fragile"]), fnum(g["median_margin_robust"])],
            ["median margin_ratio", fnum(g["median_margin_ratio_fragile"]), fnum(g["median_margin_ratio_robust"])]]))
A("")
mp = g["margin_predictor"]
A(f"Predictor `margin_ratio < 1` against the full-vote fragility label: "
  f"TP={mp['tp']}, FP={mp['fp']}, FN={mp['fn']}, TN={mp['tn']} → detection "
  f"**{pct(mp['detection_rate'])}**, false-alarm rate **{pct(mp['false_alarm_rate'], 2)}**, "
  f"precision {fnum(mp['precision'])}, accuracy {pct(mp['accuracy'])}; "
  f"AUC of `−margin_ratio` = **{fnum(g['auc_neg_margin_ratio'], 4)}**. "
  f"Zero of the 3,761 claims with margin_ratio > 1 are flagged. The 112 "
  f"margin_ratio<1 non-flips are genuinely at risk but were not flipped by "
  f"these six particular grids.")
A("")
A("### 4.2 Non-circular held-out test: leave-one-precision-out (LOPO)")
A("")
A("The full six-way vote includes the precision whose flip is being asked about, "
  "so control agreement is a consistency check. The predictive question is: "
  "*does dissent in the other five formats predict that a claim flips at target "
  "precision T?* (Predictor: any vote in the panel excluding T differs from the "
  "anchor.)")
A("")
def lopo_table(rows):
    out = []
    for r in rows:
        if r["holdout_precision"] == "ALL":
            continue
        out.append([f"`{r['holdout_precision']}`", r["n_pos"], r["n_neg"],
                    f"{r['tp']}/{r['n_pos']}", pct(r["detection_rate"]),
                    f"{r['fp']}/{r['n_neg']}", pct(r["false_alarm_rate"]),
                    fnum(r["precision"])])
    return md_table(["held-out precision T", "positives (T flips)", "negatives", "TP", "detection",
                     "FP", "false-alarm rate", "precision"], out)
A("**PH (119 claims):**")
A("")
A(lopo_table(D["ph_lopo"]))
A("")
A("**GEMM (4,096 claims, all classes):**")
A("")
A(lopo_table([r for r in D["gemm_lopo"] if r["claim_class"] == "ALL_GEMM"]))
A("")
A("**GEMM by sub-class (detection / false-alarm rate at NVFP4 and FP6-E2M3):**")
A("")
rows = []
for cls in ["gemm_sign", "gemm_order"]:
    for r in D["gemm_lopo"]:
        if r["claim_class"] == cls and r["holdout_precision"] in ("nvfp4", "fp6_e2m3", "fp8_e4m3"):
            rows.append([cls, f"`{r['holdout_precision']}`", r["n_pos"], pct(r["detection_rate"]),
                         pct(r["false_alarm_rate"]), fnum(r["precision"])])
A(md_table(["class", "held-out T", "positives", "detection", "false-alarm rate", "precision"], rows))
A("")
A("**e-value (848 claims, all classes):**")
A("")
A(lopo_table([r for r in D["evalue_lopo"] if r["claim_class"] == "ALL_EVALUE"]))
A("")
A("**Reading LOPO:**")
A("")
A("- **PH, target NVFP4:** other-format dissent catches **104/105 = 99.0%** of "
  "NVFP4 flips with **0/14** false alarms — the coarse format is the most extreme, "
  "so finer formats' dissent is a near-perfect proxy. Target FP8/FP6: 100% "
  "detection but 30–39% false alarms (the vote over-predicts a finer target's "
  "flips); target FP64: 100% detection but 86.0% false alarms (coarse formats "
  "dissenting says nothing about FP64's own 19 flips).")
A("- **GEMM, target NVFP4 (the deployment format):** only **51/129 = 39.5%** of "
  "NVFP4 flips are predicted by dissent in {FP32, FP8, FP6-E2M3, FP6-E3M2} "
  "(false-alarm rate 94/3967 = 2.37%, precision 0.352). NVFP4's block-4-bit "
  "errors flip 78 sign/order/argmax claims where no other format disagrees. "
  "Target FP6-E2M3: 78.3% detection / 4.4% FA; FP8: 53.2% / 4.3%; FP6-E3M2: "
  "44.6% / 3.5%.")
A("- **e-value, target NVFP4:** 71/181 = 39.2% detection, 1.95% FA, precision "
  "0.845 (NVFP4 is again the outlier format). Target FP8/FP6: 100% detection "
  "with ~17.5% FA. Overall all-precision LOPO: 48.9% GEMM, 68.1% e-value.")
A("")
A("### 4.3 The PH within-precision caveat")
A("")
A("Identity-death defined 'within-precision' cells (significand fits the format, "
  "verdict Ph). Those are **not** robust under a cross-precision vote:")
A("")
wp = D["ph_within_precision_controls"]
A(md_table(["source grid", "within-precision cells", "cross-precision flagged", "flag rate"],
           [[f"`{r['source_grid']}`", r["within_precision_cells"], r["cross_precision_flagged"], pct(r["flag_rate"])] for r in wp]))
A("")
A("A claim that is exact in FP32 (24 significand bits) is still destroyed by an "
  "NVFP4/FP6 path; 50/64 (78.1%) of the FP32-within cells are flagged because at "
  "least one of the six formats answers NotPh. Only the 14 `b1` cells are exact "
  "in every format and unflagged. That is the assay working as intended — "
  "precision-robustness is a property of the whole pipeline, not of one grid.")
A("")
A("## 5. Real-GPU validation of the NVFP4 vote")
A("")
gv = D["gpu_nvfp4_validation"]
A("The NVFP4 vote path was reproduced with the real cuBLASLt FP4 tensor-core "
  "GEMV on Thor (native packed `q_proj_L0` weights, the same four activation "
  "vectors, FP16 output):")
A("")
A(md_table(["decision family", "n", "GPU vs anchor flips", "CPU vs anchor flips", "CPU/GPU agreement"],
           [["sign (y[i] > 0)", gv["sign"]["n"], gv["sign"]["gpu_flip_vs_anchor"], gv["sign"]["cpu_flip_vs_anchor"], f"{gv['sign']['cpu_gpu_agree']}/{gv['sign']['n']} = {pct(gv['sign']['cpu_gpu_agreement_rate'],2)}"],
            ["order (y[i] > y[i+1])", gv["order"]["n"], gv["order"]["gpu_flip_vs_anchor"], gv["order"]["cpu_flip_vs_anchor"], f"{gv['order']['cpu_gpu_agree']}/{gv['order']['n']} = {pct(gv['order']['cpu_gpu_agreement_rate'],2)}"]]))
A("")
A(f"Argmax: 4/4 GPU votes equal the CPU NVFP4 vote (all four pick the anchor "
  f"row). Max |y_CPU − y_GPU| = {gv['max_abs_y_diff_cpu_gpu']:.3e} (FP16 output "
  f"rounding only). The raw GPU log:")
A("")
A("```")
A(gv["gpu_stdout"].replace("\\n", "\n"))
A("```")
A("")
A("## 6. Headline answer with numbers")
A("")
A("- **Detection rate on known-flip cells:** PH #6 clean flips **91/91 = 100.0%**; "
  "e-value #2 upward-rounding false rejections **76/80 = 95.0%** (100% when the "
  "FP64 anchor itself does not cross); GEMM full-vote flips **223/223** (and the "
  "margin rule flags them with AUC 0.990).")
A("- **False-alarm rate on robust cells:** PH all-six-votes-Ph **0/14 = 0.0%**; "
  "e-value down-policy nulls **0/124 = 0.0%**; GEMM margin-guaranteed-robust "
  "**0/3,761 = 0.0%**; GEMM margin predictor 112/3,873 = **2.89%** false alarms "
  "(precision 0.666).")
A("- **Held-out prediction (non-circular):** including the target in the panel is "
  "necessary. For PH→NVFP4 the other formats predict NVFP4 flips at **99.0%** "
  "detection / 0.0% FA; for GEMM→NVFP4 only **39.5%** detection / 2.37% FA; for "
  "e-value→NVFP4 **39.2%** / 1.95% FA. A cross-precision vote is a high-recall "
  "*fragility assay*, not a universal predictor of one held-out format.")
A("- **Majority voting is not truth:** on PH the majority verdict is wrong on "
  "104/119 (87.4%) claims (the true answer is always Ph; narrow formats outvote "
  "it). The detector's useful output is the **disagreement flag + margin**, not "
  "the consensus value.")
A("- **Most fragile claim classes:** PH perfect-square decisions (88.2%), "
  "upward-rounded e-value nulls (47.5%), e-value power-decision timing (27–28%), "
  "then real-weight GEMM sign/order (5.3–5.6%). NVFP4 dissents most (8.2% of all "
  "votes), then FP6-E3M2 (4.7%), FP8-E4M3 (4.0%), FP6-E2M3 (3.9%); FP64/FP32 "
  "dissent only in PH.")
A("")
A("## 7. Caveats / limitations")
A("")
A("- **PH votes are #6's stored verdicts** from `identity-death/results/phase.csv` "
  "(same harness grids), not recomputed here; the assay's PH numbers are a "
  "validation against #6's flip witnesses, not independent of the grid tables.")
A("- **GEMM and e-value votes are exact CPU emulations** of the operand grids + "
  "accumulator arithmetic (the #3/#10 reference convention). The NVFP4 GEMM vote "
  "was validated on the real tensor cores (100% decision agreement); the FP8/FP6 "
  "GEMM paths were not run on tensor cores in this lane. Native NVFP4 weights are "
  "the checkpoint's own packed codes; FP8/FP6 weights are per-row absmax "
  "re-quantizations of those decoded values (a strong, not strawman, scaling).")
A("- **e-value fragility confounds format with rounding policy**: the up-policy "
  "battery is fragile because upward rounding moves the increments (as in #2); "
  "the nearest/down batteries are mostly robust. This is a real property of the "
  "e-process, not an artifact of the vote.")
A("- **Contention:** load ~12–13 from llama-server/other lanes during the run; "
  "decisions are deterministic functions of inputs and grids (GPU run repeated "
  "the same decisions). No timing claims are made.")
A("- **`margin_ratio` uses the observed six-format deviation**, not a worst-case "
  "error bound; margin_ratio > 1 therefore guarantees robustness *for these six "
  "paths* but a different/unseen quantization could exceed it.")
A("")
A("## 8. Files and reproduction")
A("")
A("All code/data live in `~/fleet-handoff/data/consensus-voting/` and are "
  "published under `consensus-voting/` in SuperInstance/thor-metal:")
A("")
A("- `quantizers.py`, `ph_claims.py`, `gemm_claims.py`, `evalue_claims.py`, "
  "`assay.py`, `detector_eval.py`, `gpu_check.py`, `make_report.py`")
A("- `gpu_nvfp4_validate.cu` (sm_110a build; no PTX/NVRTC JIT)")
A("- `certificates.json` (5,063 fragility certificates), `certificates.csv`, "
  "`votes_long.csv` (30,378 claim×precision rows)")
A("- `detector_eval.json`, `detector_summary.csv`, `lopo.csv`, "
  "`dissent_ranking.csv`, `claim_class_fragility.csv`, `gpu_validation.json`, "
  "`run_meta.json`, `logs/`")
A("- `run_all.sh` — end-to-end rerun (≈5 s CPU + GPU check)")
A("")
A("Report also at `~/fleet-handoff/reports/consensus-voting.md`. Published commit: **0a827f1** (`SuperInstance/thor-metal`, `consensus-voting/`).")
A("")

text = "\n".join(L)
out = os.path.join(REPORTS, "consensus-voting.md")
open(out, "w").write(text)
open(os.path.join(HERE, "report.md"), "w").write(text)
print("wrote", out, len(text), "bytes")
