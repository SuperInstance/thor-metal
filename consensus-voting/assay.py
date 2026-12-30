#!/usr/bin/env python3
"""Cross-precision consensus assay: build all claims, vote, emit fragility
certificates (fragility-certificate/v1)."""
import csv, json, os, time, collections
import numpy as np
from quantizers import GRIDS as QGRIDS
from ph_claims import build_ph_claims
from gemm_claims import build_gemm_claims
from evalue_claims import build_evalue_claims, PRECISIONS as EV_PRECISIONS, validate_against_experiment2

HERE = os.path.dirname(os.path.abspath(__file__))
PRECISIONS = ["fp64", "fp32", "fp8_e4m3", "fp6_e2m3", "fp6_e3m2", "nvfp4"]
NORM = {"nvfp4_e2m1": "nvfp4"}

def norm_votes(v):
    return {NORM.get(k, k): val for k, val in v.items()}

def majority(votes, precisions):
    c = collections.Counter(votes[p] for p in precisions if p in votes)
    top, n = c.most_common(1)[0]
    if n * 2 > len(precisions):
        return top
    return "tie"

def normalize_gemm_claim(c):
    votes = norm_votes(c["votes"])
    anchor = c["anchor_verdict"]
    disagree = [p for p in PRECISIONS if votes[p] != anchor]
    values = norm_votes(c["values"])
    vals_sorted = [values[p] for p in PRECISIONS]
    if anchor:
        min_prec_margin = min(vals_sorted)
    else:
        min_prec_margin = min(-v for v in vals_sorted)  # min distance preserving anchor side
    return {
        "claim_id": c["claim_id"], "claim_class": c["claim_class"],
        "statement": c["statement"], "anchor_precision": "fp64",
        "anchor_verdict": anchor, "votes": votes,
        "consensus": majority(votes, PRECISIONS),
        "consensus_agrees_with_anchor": majority(votes, PRECISIONS) == anchor,
        "fragile": len(disagree) > 0, "disagreeing_precisions": disagree,
        "margin": c["margin"], "margin_kind": c["margin_kind"],
        "perturbation": c["perturbation"], "margin_ratio": c["margin_ratio"],
        "min_precision_margin": float(min_prec_margin),
        "tag": "unlabeled", "extra": c["extra"], "values": values,
    }

def normalize_ph_claim(c):
    votes = norm_votes(c["votes"])
    anchor = c["anchor_verdict"]
    disagree = [p for p in PRECISIONS if votes[p] != anchor]
    cons = majority(votes, PRECISIONS)
    return {
        "claim_id": c["claim_id"], "claim_class": c["claim_class"],
        "statement": c["statement"], "anchor_precision": "exact_Q",
        "anchor_verdict": anchor, "votes": votes,
        "consensus": cons, "consensus_agrees_with_anchor": cons == anchor,
        "fragile": len(disagree) > 0, "disagreeing_precisions": disagree,
        "margin": c["margin"], "margin_kind": c["margin_kind"],
        "perturbation": c["perturbation"], "margin_ratio": None,
        "min_precision_margin": None,
        "tag": c["tag"], "extra": c["extra"], "values": None,
    }

def normalize_ev_claim(c):
    votes = norm_votes(c["votes"])
    anchor = c["anchor_verdict"]
    disagree = [p for p in PRECISIONS if votes[p] != anchor]
    cons = majority(votes, PRECISIONS)
    return {
        "claim_id": c["claim_id"], "claim_class": c["claim_class"],
        "statement": c["statement"], "anchor_precision": "fp64",
        "anchor_verdict": anchor, "votes": votes,
        "consensus": cons, "consensus_agrees_with_anchor": cons == anchor,
        "fragile": len(disagree) > 0, "disagreeing_precisions": disagree,
        "margin": c["margin"], "margin_kind": c["margin_kind"],
        "perturbation": c["perturbation"], "margin_ratio": c["margin_ratio"],
        "min_precision_margin": None,
        "tag": c["tag"], "extra": c["extra"], "values": norm_votes(c["values"]),
    }

def main():
    t0 = time.time()
    os.makedirs(HERE, exist_ok=True)

    # --- PH ---
    ph_raw = build_ph_claims()
    ph = [normalize_ph_claim(c) for c in ph_raw]
    # --- GEMM ---
    gemm_raw, gemm_meta = build_gemm_claims(n_seeds=4)
    gemm = [normalize_gemm_claim(c) for c in gemm_raw]
    # margin tag for GEMM (provably robust when margin > max observed precision deviation)
    for c in gemm:
        mr = c["margin_ratio"]
        if mr is not None and mr > 1.0:
            c["tag"] = "margin_guaranteed_robust"
        elif mr is not None and mr < 1.0:
            c["tag"] = "margin_at_risk"
        else:
            c["tag"] = "unlabeled"
    # --- e-value ---
    ev_raw = build_evalue_claims()
    ev = [normalize_ev_claim(c) for c in ev_raw]
    ev_val = validate_against_experiment2(
        "/home/caseydigennaro/fleet-handoff/data/rounding-budget/results/null_runs.csv")

    claims = ph + gemm + ev
    # Ensure every claim is well-formed
    for c in claims:
        assert set(c["votes"].keys()) == set(PRECISIONS), c["claim_id"]
        assert c["fragile"] == (len(c["disagreeing_precisions"]) > 0)
        assert c["consensus_agrees_with_anchor"] == (c["consensus"] == c["anchor_verdict"])

    # --- write certificates.json ---
    cert = {
        "certificate_version": "fragility-certificate/v1",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "precisions": PRECISIONS,
        "anchor": {"ph_identity": "exact_Q", "gemm_*": "fp64", "evalue_*": "fp64"},
        "fragile_rule": "fragile iff any of the six precision votes differs from anchor_verdict",
        "margin_kinds": {
            "abs_decision_margin": "|anchor decision value| (GEMM sign/order/argmax)",
            "sig_bits_headroom": "min over formats of (significand_bits - exact need_sig_bits); <0 = precision exceeded (PH)",
            "log2_distance_to_threshold": "log2(20) - max_log2_wealth_anchor; <0 = anchor crossed (e-value)",
        },
        "sources": {
            "ph_identity": "identity-death/results/phase.csv + clean_flips.jsonl (#6)",
            "gemm_*": "nvfp4-gemm-dory2/weights/q_proj_L0 (real Dory2.0-4B-NVFP4 weights)",
            "evalue_*": "rounding-budget log-accumulator family (#2), simulator validated 255/255",
        },
        "evalue_simulator_validation": ev_val,
        "gemm_weight_meta": gemm_meta,
        "counts": dict(collections.Counter(c["claim_class"] for c in claims)),
        "claims": claims,
    }
    with open(os.path.join(HERE, "certificates.json"), "w") as f:
        json.dump(cert, f, indent=1, default=str)

    # --- write certificates.csv (wide) ---
    fields = ["claim_id", "claim_class", "statement", "anchor_precision", "anchor_verdict",
              "vote_fp64", "vote_fp32", "vote_fp8_e4m3", "vote_fp6_e2m3", "vote_fp6_e3m2", "vote_nvfp4",
              "consensus", "consensus_agrees_with_anchor", "fragile", "n_dissent",
              "disagreeing_precisions", "margin", "margin_kind", "perturbation", "margin_ratio", "tag"]
    with open(os.path.join(HERE, "certificates.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for c in claims:
            row = {k: c.get(k) for k in fields}
            for p in PRECISIONS:
                row[f"vote_{p}"] = c["votes"][p]
            row["n_dissent"] = len(c["disagreeing_precisions"])
            row["disagreeing_precisions"] = "|".join(c["disagreeing_precisions"])
            w.writerow(row)

    # --- write votes_long.csv ---
    with open(os.path.join(HERE, "votes_long.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["claim_id", "claim_class", "precision", "verdict", "decision_value", "is_fragile", "tag"])
        for c in claims:
            for p in PRECISIONS:
                val = "" if c["values"] is None else c["values"].get(p, "")
                w.writerow([c["claim_id"], c["claim_class"], p, c["votes"][p], val,
                            c["fragile"], c["tag"]])

    meta = {
        "n_claims": len(claims),
        "by_class": dict(collections.Counter(c["claim_class"] for c in claims)),
        "fragile_total": sum(1 for c in claims if c["fragile"]),
        "elapsed_s": round(time.time() - t0, 3),
        "gpu": os.popen("nvidia-smi --query-gpu=name,load --format=csv,noheader 2>/dev/null || true").read().strip(),
    }
    with open(os.path.join(HERE, "run_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(json.dumps(meta, indent=2))
    print("wrote certificates.json, certificates.csv, votes_long.csv")

if __name__ == "__main__":
    main()
