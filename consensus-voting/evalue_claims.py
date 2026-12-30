#!/usr/bin/env python3
"""e-value threshold-crossing claims (class c), from the rounding-budget setup.

Implements the log2-wealth accumulator family of experiment #2:
  wealth starts at 1; each win adds log2(1.5), each loss adds log2(0.5) = -1;
  reject when log2(wealth) >= T_LOG2 = log2(20) = 4.321928094887362.
Precision paths (all at a common rounding policy):
  fp64  : exact f64 increments + f64 accumulator (control)
  fp32  : f32 increments + f32 accumulator
  fp8_e4m3 : increments quantized to E4M3 (policy), summed in f64
  fp6_e2m3 : increments quantized to E2M3 (policy), summed in f64
  fp6_e3m2 : increments quantized to E3M2 (policy), summed in f64
  nvfp4 : both increments quantized as ONE NVFP4 block (policy), summed in f64
The deterministic outcome stream is rounding-budget's SplitMix64-seeded
xorshift64*; the same stream is consumed by every precision path at a seed.
"""
import numpy as np
from quantizers import quant_scalar, nvfp4_quantize_block

WIN_LOG2 = 0.5849625007211562
LOSS_LOG2 = -1.0
T_LOG2 = 4.321928094887362
MASK64 = (1 << 64) - 1

class Rng:
    def __init__(self, seed):
        z = (int(seed) + 0x9E3779B97F4A7C15) & MASK64
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK64
        z ^= z >> 31
        self.s = z if z != 0 else 0x9E3779B97F4A7C15

    def next(self):
        x = self.s
        x ^= x >> 12
        x ^= (x << 25) & MASK64
        x ^= x >> 27
        self.s = x & MASK64
        return (self.s * 0x2545F4914F6CDD1D) & MASK64

    def win(self, pn, pd):
        r = (self.next() * pd) >> 64
        return r < pn

def _increments(grid, policy):
    if grid == "fp64":
        return WIN_LOG2, LOSS_LOG2
    if grid == "fp32":
        return float(np.float32(WIN_LOG2)), float(np.float32(LOSS_LOG2))
    if grid in ("fp8_e4m3", "fp6_e2m3", "fp6_e3m2"):
        return quant_scalar(WIN_LOG2, grid, policy), quant_scalar(LOSS_LOG2, grid, policy)
    if grid == "nvfp4":
        q = nvfp4_quantize_block([WIN_LOG2, LOSS_LOG2], policy)
        return float(q[0]), float(q[1])
    raise ValueError(grid)

def run_path(grid, policy, seed, n_max, pn, pd):
    """Run one precision path. Returns (first_cross or 0, max_log2, final_log2)."""
    rng = Rng(seed)
    if grid == "fp32":
        w_inc, l_inc = _increments(grid, policy)
        wi = np.float32(w_inc); li = np.float32(l_inc)
        l = np.float32(0.0)
        first = 0; maxl = -np.inf
        for step in range(1, n_max + 1):
            won = rng.win(pn, pd)
            l = np.float32(l + (wi if won else li))
            lg = float(l)
            if lg > maxl: maxl = lg
            if first == 0 and lg >= T_LOG2:
                first = step
        return first, maxl, float(l)
    w_inc, l_inc = _increments(grid, policy)
    l = 0.0
    first = 0; maxl = -np.inf
    for step in range(1, n_max + 1):
        won = rng.win(pn, pd)
        l += w_inc if won else l_inc
        if l > maxl: maxl = l
        if first == 0 and l >= T_LOG2:
            first = step
    return first, maxl, l

PRECISIONS = ["fp64", "fp32", "fp8_e4m3", "fp6_e2m3", "fp6_e3m2", "nvfp4"]

def validate_against_experiment2(null_csv, n_max=20000, seeds=32):
    """Cross-check our simulator's first_cross against #2's null_runs.csv."""
    import csv, collections
    rows = list(csv.DictReader(open(null_csv)))
    bycfg = collections.defaultdict(dict)
    for r in rows:
        if r["proportion_win_num"] == "1" and r["proportion_win_den"] == "2":
            bycfg[r["config"]][int(r["seed"])] = r["first_cross"]
    checks = [
        ("log-f64", "fp64", "nearest"),
        ("log-f32", "fp32", "nearest"),
        ("log-e4m3-down", "fp8_e4m3", "down"),
        ("log-e4m3-nearest", "fp8_e4m3", "nearest"),
        ("log-e4m3-up", "fp8_e4m3", "up"),
        ("log-nvfp4-down", "nvfp4", "down"),
        ("log-nvfp4-nearest", "nvfp4", "nearest"),
        ("log-nvfp4-up", "nvfp4", "up"),
    ]
    out = []
    for cfg, grid, policy in checks:
        exp = bycfg[cfg]
        matched = 0; compared = 0; mismatches = []
        for s in range(seeds):
            e = exp.get(s)
            if e is None: continue
            # only validate exact first_cross <= n_max (for 'never' we can't prove at 1e9)
            first, _, _ = run_path(grid, policy, s, n_max, 1, 2)
            if e != "never" and int(e) <= n_max:
                compared += 1
                if first == int(e):
                    matched += 1
                else:
                    mismatches.append((s, int(e), first))
            elif e == "never":
                compared += 1
                if first == 0:
                    matched += 1
                else:
                    mismatches.append((s, "never", first))
        out.append({"config": cfg, "grid": grid, "policy": policy,
                    "compared": compared, "matched": matched,
                    "mismatches": mismatches[:5]})
    return out



# ---------------------------------------------------------------------------
# Claim battery
# ---------------------------------------------------------------------------

def run_path_checkpoints(grid, policy, seed, ns, pn, pd):
    """Run one path once to max(ns); return {N: (crossed_by_N, max_log2_to_N)}."""
    ns_sorted = sorted(ns)
    n_max = ns_sorted[-1]
    rng = Rng(seed)
    first = 0
    maxl = -np.inf
    out = {}
    idx = 0
    if grid == "fp32":
        w_inc, l_inc = _increments(grid, policy)
        wi = np.float32(w_inc); li = np.float32(l_inc)
        l = np.float32(0.0)
        for step in range(1, n_max + 1):
            won = rng.win(pn, pd)
            l = np.float32(l + (wi if won else li))
            lg = float(l)
            if lg > maxl: maxl = lg
            if first == 0 and lg >= T_LOG2:
                first = step
            if idx < len(ns_sorted) and step == ns_sorted[idx]:
                out[step] = (first != 0 and first <= step, maxl, first)
                idx += 1
        return out
    w_inc, l_inc = _increments(grid, policy)
    l = 0.0
    for step in range(1, n_max + 1):
        won = rng.win(pn, pd)
        l += w_inc if won else l_inc
        if l > maxl: maxl = l
        if first == 0 and l >= T_LOG2:
            first = step
        if idx < len(ns_sorted) and step == ns_sorted[idx]:
            out[step] = (first != 0 and first <= step, maxl, first)
            idx += 1
    return out

NULL_UP_TAG_NOTE = ("#2: upward rounding is lethal to the null e-process "
                    "(log-nvfp4-up type-I -> 1.0, N_critical=13; prod-e4m3-up N_critical=37)")

def build_evalue_claims():
    claims = []
    families = [
        # name, policy, pn, pd, seeds, Ns, tag
        ("evalue_null_nearest", "nearest", 1, 2, range(32), [10, 13, 20, 50, 1000], "control"),
        ("evalue_null_down", "down", 1, 2, range(32), [13, 20, 50, 1000], "known_robust"),
        ("evalue_null_up", "up", 1, 2, range(32), [10, 20, 50, 1000, 10000], "known_fragile"),
        ("evalue_power_nearest", "nearest", 3, 4, range(50), [14, 16, 19, 24, 30], "control"),
        ("evalue_power_down", "down", 3, 4, range(50), [16, 19, 24], "known_robust"),
    ]
    for fam, policy, pn, pd, seeds, Ns, tag in families:
        for seed in seeds:
            paths = {g: run_path_checkpoints(g, policy, seed, Ns, pn, pd) for g in PRECISIONS}
            for N in Ns:
                votes = {}
                values = {}
                firsts = {}
                for g in PRECISIONS:
                    crossed, maxl, first = paths[g][N]
                    votes[g] = bool(crossed)
                    values[g] = float(maxl)
                    firsts[g] = int(first)
                anchor_v = votes["fp64"]
                frag = any(votes[g] != anchor_v for g in PRECISIONS)
                disagreeing = [g for g in PRECISIONS if votes[g] != anchor_v]
                margin = T_LOG2 - values["fp64"]
                dev = max(abs(values[g] - values["fp64"]) for g in PRECISIONS)
                claims.append({
                    "claim_id": f"ev:{fam}:s{seed}:N{N}",
                    "claim_class": fam,
                    "statement": (f"e-process (p={pn}/{pd}, policy={policy}, seed {seed}): "
                                  f"wealth >= 20 (reject) within {N} steps"),
                    "anchor_precision": "fp64",
                    "anchor_verdict": anchor_v,
                    "votes": votes,
                    "values": values,
                    "first_cross": firsts,
                    "fragile": frag,
                    "disagreeing_precisions": disagreeing,
                    "consensus": _majority_bool(votes),
                    "margin": float(margin),
                    "margin_kind": "log2_distance_to_threshold",
                    "perturbation": float(dev),
                    "margin_ratio": (abs(margin) / dev) if dev > 0 else None,
                    "tag": tag,
                    "extra": {"family": fam, "policy": policy, "p_win": [pn, pd],
                              "seed": seed, "N": N,
                              "first_cross_step": firsts,
                              "tag_note": NULL_UP_TAG_NOTE if tag == "known_fragile" else ""},
                })
    return claims

def _majority_bool(votes):
    t = sum(1 for v in votes.values() if v)
    f = len(votes) - t
    if t > f:
        return True
    if f > t:
        return False
    return "tie"

if __name__ == "__main__":
    import os, json, sys
    exp = "/home/caseydigennaro/fleet-handoff/data/rounding-budget/results/null_runs.csv"
    res = validate_against_experiment2(exp)
    print(json.dumps(res, indent=2))
    tot = sum(r["compared"] for r in res)
    ok = sum(r["matched"] for r in res)
    print(f"VALIDATION matched {ok}/{tot}")
