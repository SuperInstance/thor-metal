#!/usr/bin/env python3
"""Experiment #4: anytime-validity on the quantized wire (a LIVE sequential test).

Sweeps a live e-process W_t = prod_i E_t^{(i)} (reject when W_t >= 1/alpha,
equivalently seqe_guard.SeqEGuard.observe_e returns bound 1) under a true null
and under alternatives, with each step's e-value transported through the
nvfp4-transport quantiser (E2M1 grid, per-16 E4M3 block scale, per-payload
power-of-two global scale) under rounding policies down / nearest / up, and an
E4M3-down contrast, against an FP64 control.

Outputs (results/):
  seed_runs.csv     one row per (condition, seed, arm)
  summary.csv       per (condition, arm) aggregates
  summary.json      structured results + provenance + meta
  n_critical.csv    N_critical for null conditions by arm
  transcript.txt    unedited run stdout
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import platform
import socket
import sys
import time
import multiprocessing as mp

import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import seq_transport as st  # noqa: E402

RESULTS = os.path.join(HERE, "results")
os.makedirs(RESULTS, exist_ok=True)

BASE_SEED = 20261229
ALPHA = 0.05
LOG2_THR = -math.log2(ALPHA)          # 4.321928094887362 (log2(1/alpha))
CHUNK = 262144                        # multiple of block size 16
ARMS = ["fp64-control", "nvfp4-down", "nvfp4-nearest", "nvfp4-up", "e4m3-down"]
QUANT_ARMS = [a for a in ARMS if a != "fp64-control"]

# condition code, label, process, param, N, seeds, kind
CONDITIONS = [
    (1, "null_bernoulli_N1e6",          "bernoulli",       0.5,  1_000_000, 256, "null"),
    (2, "null_bounded_uniform_N1e6",    "bounded_uniform", 0.0,  1_000_000, 256, "null"),
    (3, "null_pcal_N1e6",               "pcal",            0.0,  1_000_000, 256, "null"),
    (4, "null_bernoulli_N1e7",          "bernoulli",       0.5, 10_000_000,  64, "null"),
    (5, "null_bounded_uniform_N1e7",    "bounded_uniform", 0.0, 10_000_000,  64, "null"),
    (6, "null_pcal_N1e7",               "pcal",            0.0, 10_000_000,  64, "null"),
    (7, "alt_bernoulli_p0.60",          "bernoulli",       0.60, 1_000_000, 256, "alt"),
    (8, "alt_bernoulli_p0.75",          "bernoulli",       0.75, 1_000_000, 256, "alt"),
    (9, "alt_bounded_uniform_mu0.25",   "bounded_uniform", 0.25, 1_000_000, 256, "alt"),
    (10, "alt_bounded_uniform_mu0.50",  "bounded_uniform", 0.50, 1_000_000, 256, "alt"),
    (11, "alt_pcal_theta0.50",          "pcal",            0.50, 1_000_000, 256, "alt"),
]


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def new_state():
    return {
        "first_cross": None,
        "crossed": False,
        "running_log2": 0.0,
        "max_log2": -math.inf,
        "collapsed": False,
    }


def consume_chunk(state, decoded, start, N):
    """Update a log2-wealth state with decoded e-values for steps start+1..start+n."""
    with np.errstate(divide="ignore", invalid="ignore"):
        logc = np.log2(decoded)
    if np.any(decoded <= 0.0):
        state["collapsed"] = True
    cum = state["running_log2"] + np.cumsum(logc)
    if cum.size:
        m = float(np.max(cum))
        if m > state["max_log2"]:
            state["max_log2"] = m
        if not state["crossed"]:
            hit = cum >= LOG2_THR
            if hit.any():
                idx = int(np.argmax(hit))
                state["first_cross"] = start + idx + 1  # 1-based step
                state["crossed"] = True
        last = float(cum[-1])
        state["running_log2"] = last
    return state


def run_seed(job):
    """Run one seed through one condition for all arms; returns seed rows."""
    cond_code, label, process, param, N, seed, kind = job
    rng = np.random.default_rng(np.random.SeedSequence([BASE_SEED, cond_code, seed]))
    states = {arm: new_state() for arm in ARMS}
    for start in range(0, N, CHUNK):
        n = min(CHUNK, N - start)
        e = st.generate_evalues(process, param, n, rng)
        consume_chunk(states["fp64-control"], e, start, N)
        for arm in QUANT_ARMS:
            d = st.QUANTIZERS[arm](e)
            consume_chunk(states[arm], d, start, N)
    rows = []
    for arm in ARMS:
        s = states[arm]
        fl = s["running_log2"]
        finite = math.isfinite(fl)
        rows.append({
            "condition": label,
            "kind": kind,
            "process": process,
            "param": param,
            "N": N,
            "seed": seed,
            "arm": arm,
            "first_cross": s["first_cross"] if s["first_cross"] is not None else "",
            "crossed": int(s["crossed"]),
            "collapsed": int(s["collapsed"]),
            "final_log2": fl if finite else "",
            "drift_per_step": (fl / N) if finite else "",
            "max_log2": s["max_log2"] if math.isfinite(s["max_log2"]) else "",
        })
    return rows


def wilson_ci(k, n, z=1.959963984540054):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    den = 1.0 + z * z / n
    c = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, c - half), min(1.0, c + half))


def clopper_pearson(k, n, conf=0.95):
    a = 1.0 - conf
    lo = 0.0 if k == 0 else stats.beta.ppf(a / 2, k, n - k + 1)
    hi = 1.0 if k == n else stats.beta.ppf(1 - a / 2, k + 1, n - k)
    return (float(lo), float(hi))


def n_critical(cross_times, n_seeds, p_crit=0.01):
    """Smallest step at which cumulative crossing rate > alpha with binom p < p_crit."""
    times = sorted(t for t in cross_times if t is not None)
    best = None
    for t in sorted(set(times)):
        k = sum(1 for x in times if x <= t)
        rate = k / n_seeds
        p = float(stats.binom.sf(k - 1, n_seeds, ALPHA)) if k > 0 else 1.0
        if rate > ALPHA and p < p_crit:
            best = (t, k, rate, p)
            break
    return best


def aggregate(rows):
    """Aggregate per (condition, arm)."""
    out = {}
    by = {}
    for r in rows:
        by.setdefault((r["condition"], r["arm"]), []).append(r)
    for (cond, arm), rs in by.items():
        n_seeds = len(rs)
        kind = rs[0]["kind"]
        N = rs[0]["N"]
        crossed = [r for r in rs if r["crossed"]]
        k = len(crossed)
        rate = k / n_seeds
        wlo, whi = wilson_ci(k, n_seeds)
        cp_lo, cp_hi = clopper_pearson(k, n_seeds)
        p_gt = float(stats.binom.sf(k - 1, n_seeds, ALPHA)) if k > 0 else 1.0
        times = [r["first_cross"] for r in crossed]
        med = float(np.median(times)) if times else None
        p75 = float(np.percentile(times, 75)) if times else None
        mx = int(max(times)) if times else None
        collapsed = sum(r["collapsed"] for r in rs)
        noncol = [r for r in rs if not r["collapsed"]]
        drifts = [r["drift_per_step"] for r in noncol if r["drift_per_step"] != ""]
        mean_drift = float(np.mean(drifts)) if drifts else None
        sd_drift = float(np.std(drifts, ddof=1)) if len(drifts) > 1 else None
        mean_final = float(np.mean([r["final_log2"] for r in noncol
                                    if r["final_log2"] != ""])) if noncol else None
        # E[log2 W_N]: finite for non-collapsed seeds; -inf for collapsed
        out.setdefault(cond, {})[arm] = {
            "condition": cond,
            "arm": arm,
            "kind": kind,
            "process": rs[0]["process"],
            "param": rs[0]["param"],
            "N": N,
            "seeds": n_seeds,
            "crossed": k,
            "rate": rate,
            "power": rate if kind == "alt" else None,
            "type_I": rate if kind == "null" else None,
            "wilson_lo": wlo,
            "wilson_hi": whi,
            "cp_lo": cp_lo,
            "cp_hi": cp_hi,
            "binom_p_gt_alpha": p_gt,
            "median_steps_to_reject": med,
            "p75_steps_to_reject": p75,
            "max_steps_to_reject": mx,
            "never_rejected": n_seeds - k,
            "collapsed": collapsed,
            "collapse_rate": collapsed / n_seeds,
            "mean_drift_bits_per_step": mean_drift,
            "sd_drift": sd_drift,
            "mean_final_log2": mean_final,
            "first_cross_times": times,
        }
    return out


def main():
    workers = int(os.environ.get("SEQ_WORKERS", "8"))
    t0 = time.time()
    la0 = os.getloadavg()
    print("=" * 78)
    print("Experiment #4: anytime-validity on the quantized wire (live sequential test)")
    print("=" * 78)
    print("python %s | numpy %s | scipy %s | host %s | cpus %d | workers %d"
          % (platform.python_version(), np.__version__, stats.__version__ if hasattr(stats, '__version__') else '?',
             socket.gethostname(), os.cpu_count(), workers))
    print("base seed %d | alpha %.3f | threshold log2(1/alpha) = %.9f | chunk %d"
          % (BASE_SEED, ALPHA, LOG2_THR, CHUNK))
    print("arms: %s" % ", ".join(ARMS))
    print("loadavg at start: %.2f %.2f %.2f" % la0)
    print("code hashes: seq_transport.py %s | nvfp4_transport.py %s"
          % (sha256_file(os.path.join(HERE, "seq_transport.py"))[:16],
             sha256_file("/home/caseydigennaro/fleet-handoff/data/nvfp4-transport/nvfp4_transport.py")[:16]))
    print()

    all_rows = []
    cond_times = {}
    seed_fields = ["condition", "kind", "process", "param", "N", "seed", "arm",
                   "first_cross", "crossed", "collapsed", "final_log2",
                   "drift_per_step", "max_log2"]
    seed_csv = os.path.join(RESULTS, "seed_runs.csv")
    with open(seed_csv, "w", newline="") as fseed:
        writer = csv.DictWriter(fseed, fieldnames=seed_fields)
        writer.writeheader()
        ctx = mp.get_context("fork")
        with ctx.Pool(processes=workers) as pool:
            for (code, label, process, param, N, seeds, kind) in CONDITIONS:
                tc = time.time()
                jobs = [(code, label, process, param, N, s, kind) for s in range(seeds)]
                cond_rows = []
                for rows in pool.imap_unordered(run_seed, jobs, chunksize=1):
                    cond_rows.extend(rows)
                cond_rows.sort(key=lambda r: (r["arm"], r["seed"]))
                writer.writerows(cond_rows)
                fseed.flush()
                all_rows.extend(cond_rows)
                agg = aggregate(cond_rows)
                cond_times[label] = time.time() - tc
                # print compact per-condition table
                print("condition %-30s process=%-16s param=%s N=%d seeds=%d kind=%s (%.2fs)"
                      % (label, process, param, N, seeds, kind, time.time() - tc))
                for arm in ARMS:
                    a = agg[label][arm]
                    if kind == "null":
                        print("   %-13s typeI=%3d/%3d=%.4f [Wilson %.4f,%.4f] binomP=%.4f "
                              "drift=%s bits/step collapsed=%d"
                              % (arm, a["crossed"], a["seeds"], a["rate"], a["wilson_lo"],
                                 a["wilson_hi"], a["binom_p_gt_alpha"],
                                 ("%.5f" % a["mean_drift_bits_per_step"]) if a["mean_drift_bits_per_step"] is not None else "NA",
                                 a["collapsed"]))
                    else:
                        med = ("%.1f" % a["median_steps_to_reject"]) if a["median_steps_to_reject"] is not None else "never"
                        print("   %-13s reject=%3d/%3d=%.4f median_steps=%-8s p75=%-8s never=%3d "
                              "drift=%s collapsed=%d"
                              % (arm, a["crossed"], a["seeds"], a["rate"], med,
                                 ("%.1f" % a["p75_steps_to_reject"]) if a["p75_steps_to_reject"] is not None else "never",
                                 a["never_rejected"],
                                 ("%.5f" % a["mean_drift_bits_per_step"]) if a["mean_drift_bits_per_step"] is not None else "NA",
                                 a["collapsed"]))
                print()

    agg = aggregate(all_rows)

    # ---- summary.csv + summary.json (drop per-seed lists into json separately? keep them) ----
    sum_rows = []
    for cond in agg:
        for arm in ARMS:
            a = dict(agg[cond][arm])
            a.pop("first_cross_times", None)
            sum_rows.append(a)
    sum_fields = list(sum_rows[0].keys())
    with open(os.path.join(RESULTS, "summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=sum_fields)
        w.writeheader()
        w.writerows(sum_rows)

    # ---- N_critical table from null conditions ----
    nc_rows = []
    print("=" * 78)
    print("N_critical (first step with cumulative crossing rate > alpha and binomial p < p_crit)")
    print("=" * 78)
    for (code, label, process, param, N, seeds, kind) in CONDITIONS:
        if kind != "null":
            continue
        pcrit = 0.01 if seeds >= 128 else 0.05
        for arm in ARMS:
            times = agg[label][arm]["first_cross_times"]
            res = n_critical(times, seeds, p_crit=pcrit)
            row = {
                "condition": label,
                "process": process,
                "param": param,
                "N": N,
                "seeds": seeds,
                "arm": arm,
                "p_crit": pcrit,
                "N_critical": res[0] if res else "",
                "crossed_at_Ncrit": res[1] if res else "",
                "rate_at_Ncrit": res[2] if res else "",
                "binom_p_at_Ncrit": res[3] if res else "",
                "crossed_at_Nmax": agg[label][arm]["crossed"],
                "rate_at_Nmax": agg[label][arm]["rate"],
                "wilson_lo": agg[label][arm]["wilson_lo"],
                "wilson_hi": agg[label][arm]["wilson_hi"],
                "collapse_rate": agg[label][arm]["collapse_rate"],
            }
            nc_rows.append(row)
            print("  %-30s %-13s N_critical=%-8s crossed=%3d/%3d rate=%.4f"
                  % (label, arm, row["N_critical"] if row["N_critical"] != "" else "none<=N",
                     row["crossed_at_Nmax"], seeds, row["rate_at_Nmax"]))
    with open(os.path.join(RESULTS, "n_critical.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(nc_rows[0].keys()))
        w.writeheader()
        w.writerows(nc_rows)

    # ---- evidence efficiency (bits of evidence lost per step and per transported bit) ----
    eff_rows = []
    print()
    print("=" * 78)
    print("Evidence efficiency: E[log2 wealth] per step, arm vs FP64 control")
    print("=" * 78)
    for (code, label, process, param, N, seeds, kind) in CONDITIONS:
        ctrl = agg[label]["fp64-control"]["mean_drift_bits_per_step"]
        for arm in ARMS:
            a = agg[label][arm]
            drift = a["mean_drift_bits_per_step"]
            if arm == "fp64-control" or drift is None or ctrl is None:
                lost = None
                per_bit = None
                ratio = None
            else:
                lost = ctrl - drift
                bpe = st.BITS_PER_ELEMENT[arm]
                per_bit = lost / bpe
                ratio = (drift / ctrl) if ctrl != 0 else None
            eff_rows.append({
                "condition": label, "kind": kind, "process": process, "param": param,
                "N": N, "arm": arm,
                "mean_drift_bits_per_step": drift,
                "control_drift_bits_per_step": ctrl,
                "mean_final_log2_wealth": a["mean_final_log2"],
                "bits_lost_per_step": lost,
                "bits_per_transported_element": st.BITS_PER_ELEMENT.get(arm, 0.0),
                "bits_lost_per_transported_bit": per_bit,
                "efficiency_ratio_arm_over_control": ratio,
                "collapse_rate": a["collapse_rate"],
            })
            if arm != "fp64-control":
                print("  %-30s %-13s drift=%-10s ctrl=%-10s lost/step=%-9s lost/wirebit=%s collapse=%.3f"
                      % (label, arm,
                         ("%.5f" % drift) if drift is not None else "NA",
                         ("%.5f" % ctrl) if ctrl is not None else "NA",
                         ("%.5f" % lost) if lost is not None else "NA",
                         ("%.4f" % per_bit) if per_bit is not None else "NA",
                         a["collapse_rate"]))
    with open(os.path.join(RESULTS, "efficiency.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(eff_rows[0].keys()))
        w.writeheader()
        w.writerows(eff_rows)

    t_total = time.time() - t0
    la1 = os.getloadavg()
    meta = {
        "experiment": "sequential-quantized",
        "base_seed": BASE_SEED,
        "alpha": ALPHA,
        "threshold_log2": LOG2_THR,
        "chunk": CHUNK,
        "arms": ARMS,
        "conditions": [
            {"code": c, "label": l, "process": p, "param": q, "N": n, "seeds": s, "kind": k}
            for (c, l, p, q, n, s, k) in CONDITIONS
        ],
        "workers": workers,
        "wall_seconds": t_total,
        "condition_wall_seconds": cond_times,
        "loadavg_start": la0,
        "loadavg_end": la1,
        "host": socket.gethostname(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "nproc": os.cpu_count(),
        "seq_transport_sha256": sha256_file(os.path.join(HERE, "seq_transport.py")),
        "nvfp4_transport_sha256": sha256_file("/home/caseydigennaro/fleet-handoff/data/nvfp4-transport/nvfp4_transport.py"),
        "test_seq_transport_sha256": sha256_file(os.path.join(HERE, "test_seq_transport.py")),
        "seqe_guard_wheel": "/home/caseydigennaro/fleet-handoff/pypi-pending/seqe-guard/dist/seqe_guard-0.1.0-py3-none-any.whl",
    }
    with open(os.path.join(RESULTS, "summary.json"), "w") as f:
        json.dump({"meta": meta, "aggregates": agg, "n_critical": nc_rows,
                   "efficiency": eff_rows}, f, indent=2, default=str)
    print()
    print("wall %.1fs | loadavg end %.2f %.2f %.2f | wrote results to %s"
          % (t_total, la1[0], la1[1], la1[2], RESULTS))


if __name__ == "__main__":
    main()
