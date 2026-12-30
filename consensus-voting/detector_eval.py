#!/usr/bin/env python3
"""Detector evaluation for the cross-precision fragility assay.

Outputs:
  detector_eval.json       - all aggregate numbers
  detector_summary.csv     - per claim class detector/control stats
  lopo.csv                 - leave-one-precision-out held-out prediction table
  dissent_ranking.csv      - which precisions dissent most (overall + per class)
  claim_class_fragility.csv- fragility rate by claim class
"""
import csv, json, os, collections, math
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PRECISIONS = ["fp64", "fp32", "fp8_e4m3", "fp6_e2m3", "fp6_e3m2", "nvfp4"]
REDUCED = ["fp32", "fp8_e4m3", "fp6_e2m3", "fp6_e3m2", "nvfp4"]

def load_cert():
    return json.load(open(os.path.join(HERE, "certificates.json")))

def auc_rank(scores, labels):
    """Rank-based AUC (higher score -> positive). Handles ties by average rank."""
    pairs = [(s, 1 if l else 0) for s, l in zip(scores, labels) if s is not None and not (isinstance(s, float) and math.isnan(s))]
    if not pairs: return None
    n = len(pairs)
    npos = sum(l for _, l in pairs)
    nneg = n - npos
    if npos == 0 or nneg == 0: return None
    order = sorted(range(n), key=lambda i: pairs[i][0])
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and pairs[order[j + 1]][0] == pairs[order[i]][0]:
            j += 1
        avg = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg
        i = j + 1
    sum_pos = sum(ranks[i] for i in range(n) if pairs[i][1] == 1)
    u = sum_pos - npos * (npos + 1) / 2.0
    return u / (npos * nneg)

def confusion(y_true, y_pred):
    tp = sum(1 for a, b in zip(y_true, y_pred) if a and b)
    fp = sum(1 for a, b in zip(y_true, y_pred) if (not a) and b)
    fn = sum(1 for a, b in zip(y_true, y_pred) if a and (not b))
    tn = sum(1 for a, b in zip(y_true, y_pred) if (not a) and (not b))
    det = tp / (tp + fn) if (tp + fn) else None
    far = fp / (fp + tn) if (fp + tn) else None
    prec = tp / (tp + fp) if (tp + fp) else None
    acc = (tp + tn) / max(1, tp + tn + fp + fn)
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "detection_rate": det, "false_alarm_rate": far,
            "precision": prec, "accuracy": acc,
            "n_pos": tp + fn, "n_neg": fp + tn}

def lopo_rows(claims, targets, cls):
    rows = []
    for T in targets:
        y_true = [c["votes"][T] != c["anchor_verdict"] for c in claims]
        y_pred = [any(c["votes"][p] != c["anchor_verdict"] for p in PRECISIONS if p != T)
                  for c in claims]
        r = confusion(y_true, y_pred)
        r.update({"claim_class": cls, "holdout_precision": T,
                  "predictor": "any_dissent_in_remaining_panel"})
        rows.append(r)
    # micro-overall
    yt = []; yp = []
    for T in targets:
        yt += [c["votes"][T] != c["anchor_verdict"] for c in claims]
        yp += [any(c["votes"][p] != c["anchor_verdict"] for p in PRECISIONS if p != T) for c in claims]
    r = confusion(yt, yp)
    r.update({"claim_class": cls, "holdout_precision": "ALL", "predictor": "any_dissent_in_remaining_panel"})
    rows.append(r)
    return rows

def main():
    cert = load_cert()
    claims = cert["claims"]
    by_class = collections.defaultdict(list)
    for c in claims:
        by_class[c["claim_class"]].append(c)

    out = {
        "certificate_version": cert["certificate_version"],
        "n_claims": len(claims),
        "precisions": PRECISIONS,
        "evalue_simulator_validation": {
            "matched": sum(r["matched"] for r in cert["evalue_simulator_validation"]),
            "compared": sum(r["compared"] for r in cert["evalue_simulator_validation"]),
            "details": cert["evalue_simulator_validation"],
        },
    }

    # ---- 1. fragility by claim class ----
    class_rows = []
    for cls in sorted(by_class):
        cs = by_class[cls]
        n = len(cs)
        nf = sum(1 for c in cs if c["fragile"])
        n_cons_wrong = sum(1 for c in cs if not c["consensus_agrees_with_anchor"])
        n_tie = sum(1 for c in cs if c["consensus"] == "tie")
        class_rows.append({"claim_class": cls, "n": n, "fragile": nf,
                           "fragile_rate": nf / n if n else None,
                           "consensus_disagrees_with_anchor": n_cons_wrong,
                           "majority_wrong_rate": n_cons_wrong / n if n else None,
                           "ties": n_tie,
                           "n_tag_known_fragile": sum(1 for c in cs if c["tag"] == "known_fragile"),
                           "n_tag_known_robust": sum(1 for c in cs if c["tag"] == "known_robust")})
    out["claim_class_fragility"] = class_rows
    with open(os.path.join(HERE, "claim_class_fragility.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(class_rows[0].keys()))
        w.writeheader(); w.writerows(class_rows)

    # ---- 2. dissent ranking by precision ----
    dissent_rows = []
    for p in PRECISIONS:
        overall_d = sum(1 for c in claims if c["votes"][p] != c["anchor_verdict"])
        row = {"precision": p, "overall_claims": len(claims),
               "overall_dissent": overall_d,
               "overall_dissent_rate": overall_d / len(claims)}
        for cls in sorted(by_class):
            cs = by_class[cls]
            d = sum(1 for c in cs if c["votes"][p] != c["anchor_verdict"])
            row[f"dissent_{cls}"] = d
            row[f"dissent_rate_{cls}"] = d / len(cs) if cs else None
        dissent_rows.append(row)
    dissent_rows.sort(key=lambda r: -r["overall_dissent"])
    out["dissent_ranking"] = dissent_rows
    # write tidy long CSV
    with open(os.path.join(HERE, "dissent_ranking.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["rank", "precision", "claim_class", "n", "dissent", "dissent_rate"])
        for rank, r in enumerate(dissent_rows, 1):
            for cls in sorted(by_class):
                n = len(by_class[cls])
                d = r[f"dissent_{cls}"]
                w.writerow([rank, r["precision"], cls, n, d, d / n if n else ""])

    # ---- 3. PH control evaluation ----
    ph = by_class["ph_identity"]
    y_true = [c["fragile"] for c in ph]
    # detector flags == fragile (by definition); control labels from #6:
    det_flags = [c["fragile"] for c in ph]
    kf = [c for c in ph if c["tag"] == "known_fragile"]
    kr = [c for c in ph if c["tag"] == "known_robust"]
    fu = [c for c in ph if c["tag"] == "fragile_unwitnessed"]
    ph_eval = {
        "n_claims": len(ph),
        "fragile": sum(y_true),
        "known_fragile_controls_clean_flips": len(kf),
        "detected_known_fragile": sum(1 for c in kf if c["fragile"]),
        "known_robust_controls_all_votes_Ph": len(kr),
        "false_alarms_known_robust": sum(1 for c in kr if c["fragile"]),
        "fragile_unwitnessed_overflow_or_degenerate": len(fu),
        "detected_unwitnessed": sum(1 for c in fu if c["fragile"]),
        "all_precisions_agree_claims": sum(1 for c in ph if not c["fragile"]),
        "consensus_ph_correct": sum(1 for c in ph if c["consensus"] == "Ph"),
        "consensus_ph_wrong": sum(1 for c in ph if c["consensus"] != "Ph"),
    }
    ph_eval["detection_rate_known_fragile"] = (ph_eval["detected_known_fragile"] / len(kf)) if kf else None
    ph_eval["false_alarm_rate_known_robust"] = (ph_eval["false_alarms_known_robust"] / len(kr)) if kr else None
    out["ph_controls"] = ph_eval
    out["ph_lopo"] = lopo_rows(ph, PRECISIONS, "ph_identity")
    # per-format within-precision cells (identity-death's own robust class):
    # how often does the cross-precision vote still flag them?
    import csv as _csv
    phase_rows = list(_csv.DictReader(open(
        "/home/caseydigennaro/fleet-handoff/data/identity-death/results/phase.csv")))
    Pbits = {"fp64": 53, "fp32": 24, "fp8_e4m3": 4, "fp6_e2m3": 4,
             "fp6_e3m2": 3, "nvfp4_e2m1": 2}
    ph_map = {(c["extra"]["seed"], c["extra"]["scale_exp"]): c for c in ph}
    within = []
    for g, p in Pbits.items():
        keys = set((r["seed"], int(r["scale_exp"])) for r in phase_rows
                   if r["grid"] == g and r["verdict"] == "Ph"
                   and int(r["need_sig_bits"]) >= 0 and int(r["need_sig_bits"]) <= p)
        sub = [ph_map[k] for k in keys if k in ph_map]
        flagged = sum(1 for c in sub if c["fragile"])
        within.append({"source_grid": g, "within_precision_cells": len(sub),
                       "cross_precision_flagged": flagged,
                       "flag_rate": flagged / len(sub) if sub else None})
    out["ph_within_precision_controls"] = within

    # ---- 4. GEMM evaluation ----
    gemm = by_class["gemm_sign"] + by_class["gemm_order"] + by_class["gemm_argmax"]
    gemm_eval = {}
    for sub in ("gemm_sign", "gemm_order", "gemm_argmax", "ALL_GEMM"):
        cs = gemm if sub == "ALL_GEMM" else by_class[sub]
        fr = [c for c in cs if c["fragile"]]
        ro = [c for c in cs if not c["fragile"]]
        def med(vals):
            vals = [v for v in vals if v is not None]
            return float(np.median(vals)) if vals else None
        gemm_eval[sub] = {
            "n": len(cs), "fragile": len(fr), "fragile_rate": len(fr) / len(cs) if cs else None,
            "median_margin_fragile": med([c["margin"] for c in fr]),
            "median_margin_robust": med([c["margin"] for c in ro]),
            "median_margin_ratio_fragile": med([c["margin_ratio"] for c in fr]),
            "median_margin_ratio_robust": med([c["margin_ratio"] for c in ro]),
            "n_margin_ratio_lt1": sum(1 for c in cs if c["margin_ratio"] is not None and c["margin_ratio"] < 1.0),
            "n_margin_ratio_gt1_provably_robust": sum(1 for c in cs if c["margin_ratio"] is not None and c["margin_ratio"] > 1.0),
            "false_alarms_on_margin_gt1": sum(1 for c in cs if c["margin_ratio"] is not None and c["margin_ratio"] > 1.0 and c["fragile"]),
        }
        # margin-only predictor of full-vote fragility: margin_ratio < 1 predicts fragile
        yt = [c["fragile"] for c in cs if c["margin_ratio"] is not None]
        yp = [c["margin_ratio"] < 1.0 for c in cs if c["margin_ratio"] is not None]
        r = confusion(yt, yp)
        r["predictor"] = "margin_ratio<1"
        gemm_eval[sub]["margin_predictor"] = r
        # AUC of margin_ratio (lower = more fragile -> negate)
        sc = [-(c["margin_ratio"]) for c in cs if c["margin_ratio"] is not None]
        gemm_eval[sub]["auc_neg_margin_ratio"] = auc_rank(sc, yt)
    out["gemm"] = gemm_eval
    gemm_lopo = []
    for sub in ("gemm_sign", "gemm_order", "gemm_argmax", "ALL_GEMM"):
        cs = gemm if sub == "ALL_GEMM" else by_class[sub]
        gemm_lopo += lopo_rows(cs, REDUCED, sub)
    out["gemm_lopo"] = gemm_lopo

    # ---- 5. e-value evaluation ----
    ev_all = [c for cls in by_class if cls.startswith("evalue_") for c in by_class[cls]]
    # record classes
    # External control validation against #2:
    #  (a) known-fragile: null-up claims where the #2 lethal config (log-nvfp4-up)
    #      actually crosses by N.  first_cross_step comes from our simulator which
    #      matched #2's null_runs.csv exactly.
    up = by_class["evalue_null_up"]
    kf_up = []
    for c in up:
        ns = c["extra"]["first_cross_step"]["nvfp4"]
        N = c["extra"]["N"]
        if ns and ns > 0 and ns <= N:
            kf_up.append(c)
    ev_kf_det = sum(1 for c in kf_up if c["fragile"])
    # split by whether anchor also crossed
    kf_up_anchor_cross = [c for c in kf_up if c["anchor_verdict"]]
    kf_up_anchor_no = [c for c in kf_up if not c["anchor_verdict"]]
    #  (b) known-robust: null-down claims with anchor NOT crossing (downward rounding
    #      never inflated type-I in #2).  Detector should not flag these.
    down = by_class["evalue_null_down"]
    kr_down = [c for c in down if not c["anchor_verdict"]]
    nearest = by_class["evalue_null_nearest"]
    kr_nearest = [c for c in nearest if not c["anchor_verdict"]]
    ev_eval = {
        "n_claims": len(ev_all),
        "fragile": sum(1 for c in ev_all if c["fragile"]),
        "simulator_validation": out["evalue_simulator_validation"]["matched"] / out["evalue_simulator_validation"]["compared"],
        "known_fragile_controls": {
            "definition": "null claims (policy=up) where #2 lethal config log-nvfp4-up crosses by N",
            "n": len(kf_up),
            "detected": ev_kf_det,
            "detection_rate": ev_kf_det / len(kf_up) if kf_up else None,
            "anchor_also_crossed_n": len(kf_up_anchor_cross),
            "anchor_not_crossed_n": len(kf_up_anchor_no),
            "detected_when_anchor_not_crossed": sum(1 for c in kf_up_anchor_no if c["fragile"]),
        },
        "known_robust_controls": {
            "definition": "null claims (policy=down), anchor FP64 does not cross by N (#2: downward rounding never inflated type-I)",
            "n": len(kr_down),
            "false_alarms": sum(1 for c in kr_down if c["fragile"]),
            "false_alarm_rate": sum(1 for c in kr_down if c["fragile"]) / len(kr_down) if kr_down else None,
        },
        "nearest_null_anchor_not_crossed": {
            "n": len(kr_nearest),
            "flagged": sum(1 for c in kr_nearest if c["fragile"]),
            "rate": sum(1 for c in kr_nearest if c["fragile"]) / len(kr_nearest) if kr_nearest else None,
        },
    }
    out["evalue"] = ev_eval
    ev_lopo = lopo_rows(ev_all, PRECISIONS, "ALL_EVALUE")
    for cls in sorted(by_class):
        if cls.startswith("evalue_"):
            ev_lopo += lopo_rows(by_class[cls], PRECISIONS, cls)
    out["evalue_lopo"] = ev_lopo

    # ---- 6. write lopo.csv and summary.csv ----
    lopo_all = out["ph_lopo"] + out["gemm_lopo"] + out["evalue_lopo"]
    lopo_fields = ["claim_class", "holdout_precision", "predictor", "tp", "fp", "fn", "tn",
                   "n_pos", "n_neg", "detection_rate", "false_alarm_rate", "precision", "accuracy"]
    with open(os.path.join(HERE, "lopo.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=lopo_fields)
        w.writeheader()
        for r in lopo_all:
            w.writerow({k: r.get(k) for k in lopo_fields})

    summary_rows = []
    for cls in sorted(by_class):
        cs = by_class[cls]
        fr = [c for c in cs if c["fragile"]]
        summary_rows.append({
            "claim_class": cls, "n": len(cs), "fragile": len(fr),
            "fragile_rate": len(fr) / len(cs) if cs else None,
            "consensus_wrong": sum(1 for c in cs if not c["consensus_agrees_with_anchor"]),
            "majority_wrong_rate": sum(1 for c in cs if not c["consensus_agrees_with_anchor"]) / len(cs) if cs else None,
            "top_dissenter": max(PRECISIONS, key=lambda p: sum(1 for c in cs if c["votes"][p] != c["anchor_verdict"])),
        })
    with open(os.path.join(HERE, "detector_summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader(); w.writerows(summary_rows)

    # GPU validation (real cuBLASLt FP4 GEMM vs CPU NVFP4 vote)
    gpupath = os.path.join(HERE, "gpu_validation.json")
    if os.path.exists(gpupath):
        out["gpu_nvfp4_validation"] = json.load(open(gpupath))
    with open(os.path.join(HERE, "detector_eval.json"), "w") as f:
        json.dump(out, f, indent=1, default=str)

    # ---- print key results ----
    print("=== claim class fragility ===")
    for r in class_rows:
        print(f"{r['claim_class']:22s} n={r['n']:5d} fragile={r['fragile']:4d} ({100*r['fragile_rate']:5.1f}%) majority_wrong={r['consensus_disagrees_with_anchor']:4d}")
    print("\n=== dissent ranking (overall) ===")
    for r in dissent_rows:
        print(f"{r['precision']:10s} dissent={r['overall_dissent']:5d} ({100*r['overall_dissent_rate']:5.1f}%)")
    print("\n=== PH controls ===")
    print(json.dumps(ph_eval, indent=1))
    print("\n=== PH LOPO ===")
    for r in out["ph_lopo"]:
        print(f"{r['holdout_precision']:10s} det={r['detection_rate']} far={r['false_alarm_rate']} tp={r['tp']} fp={r['fp']} fn={r['fn']} tn={r['tn']}")
    print("\n=== GEMM (ALL) ===")
    print(json.dumps(gemm_eval["ALL_GEMM"], indent=1))
    print("\n=== GEMM LOPO (ALL_GEMM) ===")
    for r in out["gemm_lopo"]:
        if r["claim_class"] == "ALL_GEMM":
            print(f"{r['holdout_precision']:10s} det={r['detection_rate']} far={r['false_alarm_rate']} prec={r['precision']} tp={r['tp']} fp={r['fp']} fn={r['fn']} tn={r['tn']}")
    print("\n=== e-value ===")
    print(json.dumps(ev_eval, indent=1))
    print("\n=== e-value LOPO (ALL_EVALUE) ===")
    for r in out["evalue_lopo"]:
        if r["claim_class"] == "ALL_EVALUE":
            print(f"{r['holdout_precision']:10s} det={r['detection_rate']} far={r['false_alarm_rate']} prec={r['precision']} tp={r['tp']} fp={r['fp']} fn={r['fn']} tn={r['tn']}")

if __name__ == "__main__":
    main()
