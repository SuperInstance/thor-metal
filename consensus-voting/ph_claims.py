#!/usr/bin/env python3
"""PH perfect-square claims (class b), built from identity-death (#6) phase.csv.

Each claim is one exact rational PH control polygon: seed at scale 10^exp.  The
exact verifier over Q says every seed is Ph at every scale (exact_baseline_non_ph
== 0 in identity-death).  The six format votes are identity-death's own verdicts
after quantizing the 12 control coordinates to each grid and lifting back to
exact rationals.  The anchor is the exact-over-Q verdict ("Ph"); FP64 is one of
the six votes (it can dissent on high-significand seeds).
"""
import csv, json, os, collections
SIG_BITS_G = {"fp64": 53, "fp32": 24, "fp8_e4m3": 4, "fp6_e2m3": 4, "fp6_e3m2": 3, "nvfp4_e2m1": 2}

HERE = os.path.dirname(os.path.abspath(__file__))
PH_DIR = "/home/caseydigennaro/fleet-handoff/data/identity-death/results"
GRID_ORDER = ["fp64", "fp32", "fp8_e4m3", "fp6_e2m3", "fp6_e3m2", "nvfp4_e2m1"]
GRID_TO_KEY = {"fp64": "fp64", "fp32": "fp32", "fp8_e4m3": "fp8_e4m3",
               "fp6_e2m3": "fp6_e2m3", "fp6_e3m2": "fp6_e3m2",
               "nvfp4_e2m1": "nvfp4"}
KEY_TO_GRID = {v: k for k, v in GRID_TO_KEY.items()}

def build_ph_claims(phase_csv=None, clean_flips_jsonl=None):
    phase_csv = phase_csv or os.path.join(PH_DIR, "phase.csv")
    clean_flips_jsonl = clean_flips_jsonl or os.path.join(PH_DIR, "clean_flips.jsonl")
    rows = list(csv.DictReader(open(phase_csv)))
    piv = collections.defaultdict(dict)
    for r in rows:
        piv[(r["seed"], int(r["scale_exp"]))][r["grid"]] = r
    clean = set()
    for line in open(clean_flips_jsonl):
        r = json.loads(line)
        clean.add((r["seed"], int(r["scale_exp"])))
    claims = []
    for (seed, exp) in sorted(piv):
        v = piv[(seed, exp)]
        votes = {}
        changed = {}
        max_rel_err = 0.0
        overflow_grids = []
        for g in GRID_ORDER:
            row = v[g]
            verdict = row["verdict"]
            # normalize Err/other as their own verdict token
            votes[g] = verdict if verdict in ("Ph", "NotPh") else verdict
            changed[g] = int(row["changed_coords"])
            try:
                max_rel_err = max(max_rel_err, float(row["max_rel_err"] or 0.0))
            except ValueError:
                pass
            if row["class"] == "flip_overflow":
                overflow_grids.append(g)
        need_sig = int(v["fp64"]["need_sig_bits"])
        dyadic = int(v["fp64"]["dyadic"])
        # bit headroom over the reduced formats (negative = exceeded)
        head = []
        for g in GRID_ORDER:
            P = SIG_BITS_G[g]
            if dyadic == 0:
                head.append(-99)
            else:
                head.append(P - need_sig)
        margin = float(min(head))
        fragile = any(votes[g] != "Ph" for g in GRID_ORDER)
        disagreeing = [g for g in GRID_ORDER if votes[g] != "Ph"]
        # tag from #6 controls
        in_clean = (seed, exp) in clean
        all_ph = all(votes[g] == "Ph" for g in GRID_ORDER)
        if all_ph:
            tag = "known_robust"
        elif in_clean:
            tag = "known_fragile"
        else:
            tag = "fragile_unwitnessed"
        claims.append({
            "claim_id": f"ph:{seed}:e{exp}",
            "claim_class": "ph_identity",
            "statement": f"PH seed {seed} scaled by 10^{exp}: ||r'||^2 is a perfect square (Ph)",
            "anchor_precision": "exact_Q",
            "anchor_verdict": "Ph",
            "votes": votes,
            "fragile": fragile,
            "disagreeing_precisions": disagreeing,
            "consensus": _majority(votes),
            "margin": margin,
            "margin_kind": "sig_bits_headroom",
            "perturbation": max_rel_err,
            "tag": tag,
            "extra": {
                "seed": seed, "scale_exp": exp, "dyadic": bool(dyadic),
                "need_sig_bits": need_sig,
                "max_coeff_bits": int(v["fp64"]["max_coeff_bits"]),
                "changed_coords": changed,
                "overflow_grids": overflow_grids,
                "in_clean_flips": in_clean,
            },
        })
    return claims

def _majority(votes):
    c = collections.Counter(votes.values())
    top, n = c.most_common(1)[0]
    if n * 2 > len(votes):
        return top
    return "tie"

if __name__ == "__main__":
    cs = build_ph_claims()
    print("PH claims", len(cs))
    print(collections.Counter(c["tag"] for c in cs))
    print(collections.Counter(tuple(c["disagreeing_precisions"]) for c in cs).most_common(6))
    print("fragile", sum(c["fragile"] for c in cs))
    print("example", json.dumps(cs[0], indent=2)[:600])
