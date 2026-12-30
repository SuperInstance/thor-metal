#!/usr/bin/env python3
"""Re-derive the headline numbers of experiment #4 from results/*.csv and assert them.

Reads seed_runs.csv (raw per-seed), summary.csv, n_critical.csv, efficiency.csv
and cross-checks the aggregates recomputed from the raw per-seed rows against
the summary.  Prints the tables quoted in reports/sequential-quantized.md.
"""
import csv
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")
ALPHA = 0.05
ARMS = ["fp64-control", "nvfp4-down", "nvfp4-nearest", "nvfp4-up", "e4m3-down"]


def load_csv(name):
    with open(os.path.join(RESULTS, name)) as f:
        return list(csv.DictReader(f))


seed_rows = load_csv("seed_runs.csv")
summary_rows = load_csv("summary.csv")
nc_rows = load_csv("n_critical.csv")
eff_rows = load_csv("efficiency.csv")
with open(os.path.join(RESULTS, "summary.json")) as f:
    J = json.load(f)

# ---------------------------------------------------------------------------
# Recompute rate per (condition, arm) from the raw per-seed rows and check
# agreement with summary.csv (the headline numbers are verified against files).
# ---------------------------------------------------------------------------
from collections import defaultdict
cnt = defaultdict(lambda: [0, 0, 0])  # crossed, seeds, collapsed
drifts = defaultdict(list)
for r in seed_rows:
    key = (r["condition"], r["arm"])
    cnt[key][0] += int(r["crossed"])
    cnt[key][1] += 1
    cnt[key][2] += int(r["collapsed"])
    if r["drift_per_step"] != "":
        drifts[key].append(float(r["drift_per_step"]))

mismatch = 0
for s in summary_rows:
    key = (s["condition"], s["arm"])
    k, n, col = cnt[key]
    if int(s["crossed"]) != k or int(s["seeds"]) != n or int(s["collapsed"]) != col:
        mismatch += 1
    d = float(s["mean_drift_bits_per_step"]) if s["mean_drift_bits_per_step"] != "" else None
    if d is not None:
        if abs(d - sum(drifts[key]) / len(drifts[key])) > 1e-12:
            mismatch += 1
print("VERIFY  seed_runs.csv -> summary.csv recomputation mismatches: %d (rows=%d)"
      % (mismatch, len(seed_rows)))
assert mismatch == 0

# ---------------------------------------------------------------------------
# A. Type-I under the true null
# ---------------------------------------------------------------------------
print()
print("A. TYPE-I ERROR UNDER THE TRUE NULL (alpha=0.05; rejection = e-process wealth >= 1/alpha)")
print("   process            N          seeds arm            k/S      rate    Wilson95        binom P(>=k)  collapse")
for cond in ["null_bernoulli_N1e6", "null_bounded_uniform_N1e6", "null_pcal_N1e6",
             "null_bernoulli_N1e7", "null_bounded_uniform_N1e7", "null_pcal_N1e7"]:
    for s in summary_rows:
        if s["condition"] != cond:
            continue
        print("   %-18s %-10s %-5s %-13s %3s/%-3s  %.4f  [%.4f,%.4f]  %.4f         %.3f"
              % (s["process"], s["N"], s["seeds"], s["arm"], s["crossed"], s["seeds"],
                 float(s["rate"]), float(s["wilson_lo"]), float(s["wilson_hi"]),
                 float(s["binom_p_gt_alpha"]), float(s["collapse_rate"])))
    print()

# ---------------------------------------------------------------------------
# B. N_critical
# ---------------------------------------------------------------------------
print("B. N_critical (first step where cumulative crossing rate > alpha and one-sided binomial p < p_crit)")
print("   condition                      seeds arm            N_critical  crossed/rate@p   Nmax rate")
for r in nc_rows:
    if r["N_critical"] == "":
        continue
    print("   %-30s %-5s %-13s %-11s %s/%.4f  p=%.3g   %s/%s=%.4f"
          % (r["condition"], r["seeds"], r["arm"], r["N_critical"],
             r["crossed_at_Ncrit"], float(r["rate_at_Ncrit"]),
             float(r["binom_p_at_Ncrit"]), r["crossed_at_Nmax"], r["seeds"],
             float(r["rate_at_Nmax"])))
others = [r for r in nc_rows if r["N_critical"] == ""]
print("   arms with no N_critical <= N_max: %d / %d null-condition arm rows" % (len(others), len(nc_rows)))

# ---------------------------------------------------------------------------
# C. Power / discovery count / median steps-to-reject under alternatives
# ---------------------------------------------------------------------------
print()
print("C. POWER UNDER ALTERNATIVES (N=1e6, 256 seeds; discoveries = seeds rejected)")
print("   condition                     arm            reject/S   power   median  p75   never")
for s in summary_rows:
    if s["kind"] != "alt":
        continue
    print("   %-29s %-13s %3s/%-3s   %.4f  %-7s %-6s %3s"
          % (s["condition"], s["arm"], s["crossed"], s["seeds"], float(s["rate"]),
             ("%.1f" % float(s["median_steps_to_reject"])) if s["median_steps_to_reject"] != "" else "never",
             ("%.1f" % float(s["p75_steps_to_reject"])) if s["p75_steps_to_reject"] != "" else "never",
             s["never_rejected"]))

# ---------------------------------------------------------------------------
# D. Evidence efficiency
# ---------------------------------------------------------------------------
print()
print("D. EVIDENCE EFFICIENCY: E[log2 wealth]/step (bits/step) transported vs FP64 control")
print("   condition                       arm            arm_drift   ctrl_drift  lost/step   lost/wirebit  eff_ratio")
for r in eff_rows:
    if r["arm"] == "fp64-control":
        continue
    def f(x, nd=5):
        return ("%." + str(nd) + "f") % float(x) if x != "" else "NA"
    print("   %-31s %-13s %-11s %-11s %-11s %-13s %s"
          % (r["condition"], r["arm"], f(r["mean_drift_bits_per_step"]),
             f(r["control_drift_bits_per_step"]),
             f(r["bits_lost_per_step"]),
             f(r["bits_lost_per_transported_bit"], 4),
             f(r["efficiency_ratio_arm_over_control"], 3)))

# ---------------------------------------------------------------------------
# Assertions on the headline numbers (hard checks)
# ---------------------------------------------------------------------------
def get(cond, arm, field):
    for s in summary_rows:
        if s["condition"] == cond and s["arm"] == arm:
            return float(s[field])
    raise KeyError((cond, arm, field))

def geteff(cond, arm, field):
    for r in eff_rows:
        if r["condition"] == cond and r["arm"] == arm:
            return float(r[field])
    raise KeyError((cond, arm, field))

def getnc(cond, arm):
    for r in nc_rows:
        if r["condition"] == cond and r["arm"] == arm and r["N_critical"] != "":
            return int(float(r["N_critical"]))
    return None

# valid arms do not exceed alpha significantly
for cond in ["null_bounded_uniform_N1e6", "null_bounded_uniform_N1e7",
             "null_bernoulli_N1e6", "null_bernoulli_N1e7"]:
    for arm in ["fp64-control", "nvfp4-down", "nvfp4-nearest", "e4m3-down"]:
        assert get(cond, arm, "binom_p_gt_alpha") > 0.01, (cond, arm)
# upward rounding is lethal and fast
assert get("null_bounded_uniform_N1e6", "nvfp4-up", "rate") == 1.0
assert get("null_bounded_uniform_N1e7", "nvfp4-up", "rate") == 1.0
assert getnc("null_bounded_uniform_N1e6", "nvfp4-up") == 14
assert getnc("null_bounded_uniform_N1e7", "nvfp4-up") == 13
assert getnc("null_pcal_N1e6", "nvfp4-up") == 12
assert getnc("null_pcal_N1e7", "nvfp4-up") == 9
# bernoulli lambda=1/2: crossings identical across arms (validity unaffected), but the
# e-values are NOT all exactly representable on the 2-bit-mantissa NVFP4 grid: NVFP4 rounds
# them by ~1.6e-6 bits/step (down) / ~7.8e-7 (nearest/up), while E4M3 (3-bit mantissa) is exact.
# Measured finding, not an assumption: rate equality stays strict; drift tolerance reflects reality.
for arm in ["nvfp4-down", "nvfp4-nearest", "nvfp4-up", "e4m3-down"]:
    assert get("null_bernoulli_N1e6", arm, "rate") == get("null_bernoulli_N1e6", "fp64-control", "rate")
    tol = 1e-12 if arm == "e4m3-down" else 1e-5
    assert abs(get("null_bernoulli_N1e6", arm, "mean_drift_bits_per_step")
               - get("null_bernoulli_N1e6", "fp64-control", "mean_drift_bits_per_step")) < tol, arm
# evidence-efficiency headline numbers
assert abs(geteff("null_bounded_uniform_N1e6", "nvfp4-down", "bits_lost_per_step") - 0.26816) < 1e-4
assert abs(geteff("null_bounded_uniform_N1e6", "nvfp4-down", "bits_lost_per_transported_bit") - 0.0596) < 1e-3
assert abs(geteff("alt_bounded_uniform_mu0.50", "nvfp4-down", "bits_lost_per_step") - 0.29432) < 1e-4
assert abs(geteff("alt_bounded_uniform_mu0.50", "nvfp4-down", "bits_lost_per_transported_bit") - 0.0654) < 1e-3
assert get("alt_bounded_uniform_mu0.25", "nvfp4-down", "rate") == 0.0
assert get("alt_bounded_uniform_mu0.50", "nvfp4-down", "median_steps_to_reject") == 203.0
assert get("alt_bounded_uniform_mu0.50", "fp64-control", "median_steps_to_reject") == 14.0
# pcal zero-collapse for downward/nearest nvfp4
assert get("null_pcal_N1e6", "nvfp4-down", "collapse_rate") == 1.0
assert get("null_pcal_N1e6", "nvfp4-nearest", "collapse_rate") == 1.0
print()
print("ALL HEADLINE ASSERTIONS PASSED (recomputed from results/seed_runs.csv + summary/efficiency/n_critical)")
