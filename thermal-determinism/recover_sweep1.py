#!/usr/bin/env python3
"""recover_sweep1.py — sweep 1 (sweep1.csv) had a CSV header-key mismatch: the five temperature columns
were blank, while the runner's stdout capture (task log) contains every sample line with those values.
This merges the runner stdout sample lines (in row order) back into sweep1_full.csv, checking that the
sha256 and phase of every row match. Raw values are unedited; only the column placement is repaired."""
import csv, re, sys
LOGSTDOUT = sys.argv[1] if len(sys.argv) > 1 else "sweep1_stdout.txt"
rows = list(csv.DictReader(open("sweep1.csv")))
lines = [l for l in open(LOGSTDOUT) if re.match(r"\[(cold|heat|plateau|cooldown)\] tj=", l)]
pat = re.compile(r"\[(\w+)\] tj=(\d+) gpu=(\d+) cpu=(\d+) f=(\d+) Pgpu=([\d.]+)W Pcpusoc=([\d.]+)W load=([\d.]+) sha=(\w+) diff=(\d+) distH=(\d+)")
assert len(lines) == len(rows), (len(lines), len(rows))
out = []
for r, l in zip(rows, lines):
    m = pat.match(l)
    ph, tj, gpu, cpu, f, pg, pc, ld, sha, df, ds = m.groups()
    assert ph == r["phase"], (ph, r["phase"])
    assert r["sha256"].startswith(sha), (r["sha256"], sha)
    assert r["diff_elems"] == df and r["distinct_hashes"] == ds, (r["diff_elems"], df)
    r["tj_mC"] = tj; r["gpu_mC"] = gpu; r["cpu_mC"] = cpu
    out.append(r)
with open("sweep1_full.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(out)
print("merged", len(out), "rows -> sweep1_full.csv; sha set", set(r["sha256"] for r in out), "diff sum", sum(int(r["diff_elems"]) for r in out))
print("tj range", min(int(r["tj_mC"]) for r in out), max(int(r["tj_mC"]) for r in out))
print("gpu range", min(int(r["gpu_mC"]) for r in out), max(int(r["gpu_mC"]) for r in out))
print("cpu range", min(int(r["cpu_mC"]) for r in out), max(int(r["cpu_mC"]) for r in out))
print("freq set", set(r["freq_gpc_khz"] for r in out), set(r["freq_nvd_khz"] for r in out))
print("Pgpu range", min(float(r["power_W"]) for r in out), max(float(r["power_W"]) for r in out))
print("Pcpusoc range", min(float(r["p_cpu_soc_W"]) for r in out), max(float(r["p_cpu_soc_W"]) for r in out))
print("load range", min(float(r["loadavg"]) for r in out), max(float(r["loadavg"]) for r in out))
print("phases", {p: sum(1 for r in out if r["phase"] == p) for p in ["cold","heat","plateau","cooldown"]})
