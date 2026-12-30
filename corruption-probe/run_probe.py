#!/usr/bin/env python3
"""Runner for experiment #11 — silent-corruption probe on the Thor unified pool.

Drives ./corruption_probe across allocation modes and bit-flip scenarios, and for EACH
scenario snapshots the machine-level logs the program cannot see directly:
  - kernel log (sudo -n dmesg, falling back to journalctl -k)
  - nvidia-smi -q ECC section
  - /sys/devices/system/edac counters
Writes results/results.json, results/results.csv, results/detection_matrix.md, logs/*.

Usage: python3 run_probe.py
"""
import csv
import glob
import json
import os
import re
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
BIN = os.path.join(HERE, "corruption_probe")
SRC = os.path.join(HERE, "corruption_probe.cu")
LOG_DIR = os.path.join(HERE, "logs")
RES_DIR = os.path.join(HERE, "results")
RAW_DIR = os.path.join(RES_DIR, "raw")
for d in (LOG_DIR, RES_DIR, RAW_DIR):
    os.makedirs(d, exist_ok=True)

SEED = 12345
MIB = 1 << 20


def run(cmd, timeout=120):
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return p.returncode, p.stdout, p.stderr
    except Exception as e:
        return -1, "", str(e)


def mem_available_kb():
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1])
    return -1


def compile_probe():
    if os.path.exists(BIN) and os.path.getmtime(BIN) > os.path.getmtime(SRC):
        return
    rc, out, err = run(["/usr/local/cuda/bin/nvcc", "-O3", "-arch=sm_110a", "-std=c++17",
                        "-o", BIN, SRC], timeout=300)
    if rc != 0:
        raise RuntimeError("compile failed:\n" + out + err)


_dmesg_source = None


def dmesg_lines():
    global _dmesg_source
    for src, cmd in (("sudo -n dmesg", ["sudo", "-n", "dmesg"]),
                     ("journalctl -k", ["journalctl", "--no-pager", "-k"]),
                     ("dmesg", ["dmesg"])):
        rc, out, err = run(cmd, timeout=30)
        if rc == 0 and out.strip():
            _dmesg_source = src
            return out.splitlines()
    _dmesg_source = "unavailable"
    return []


def smi_ecc_text():
    rc, out, err = run(["nvidia-smi", "-q"], timeout=30)
    if rc != 0:
        return "nvidia-smi -q failed: rc=%d %s" % (rc, err.strip())
    lines = out.splitlines()
    # ECC-related sections: from "ECC Mode" to "Remapped Rows" if present, else grep ECC lines
    start = None
    end = None
    for i, l in enumerate(lines):
        if "ECC Mode" in l and start is None:
            start = i
        if "Remapped Rows" in l and start is not None and i > start:
            end = i
            break
    if start is not None:
        seg = lines[start:end] if end else lines[start:start + 40]
        return "\n".join(seg)
    return "\n".join(l for l in lines if "ECC" in l or "Correctable" in l or "Uncorrectable" in l)


def edac_snapshot():
    paths = sorted(glob.glob("/sys/devices/system/edac/mc/mc*/*_count"))
    if not paths:
        return "no /sys/devices/system/edac/mc/mc*/ *_count files"
    out = []
    for p in paths:
        try:
            with open(p) as f:
                out.append("%s=%s" % (p, f.read().strip()))
        except Exception as e:
            out.append("%s=<%s>" % (p, e))
    return "; ".join(out)


def flips_for(size, kinds):
    """Return list of (byte_offset, bit) for symbolic position kinds."""
    mid = ((size // 2) // 4) * 4
    if kinds == "none":
        return []
    if kinds == "head":
        return [(8, 0)]
    if kinds == "mid":
        return [(mid, 7)]
    if kinds == "tail":
        return [(size - 8, 7)]
    if kinds == "sameword4":
        return [(mid + 0, 0), (mid + 1, 1), (mid + 2, 2), (mid + 3, 3)]
    if kinds == "spread8":
        out = []
        for i in range(8):
            off = (((i + 1) * size) // 9) & ~3
            out.append((off, i % 8))
        return out
    if kinds == "mixed":
        return [(8, 0), (mid, 7), (size - 8, 7)]
    raise ValueError(kinds)


def build_scenarios():
    s = []
    def add(sid, mode, size_mib, kinds, note):
        s.append({"id": sid, "mode": mode, "size_bytes": size_mib * MIB,
                  "flips": flips_for(size_mib * MIB, kinds), "note": note})
    # no-flip controls
    add("control_managed_nofault", "managed", 64, "none", "no flip: baseline managed GPU fill + verify")
    add("control_device_nofault", "device", 64, "none", "no flip: baseline device control")
    add("control_host_malloc_nofault", "host_malloc", 64, "none", "no flip: baseline plain-malloc kernel source")
    # managed page, GPU-resident (no prefetch); CPU flips through the coherent pointer
    add("mgr_single_head", "managed", 64, "head", "1 bit @ byte 8 (first cacheline / pointer-ish region)")
    add("mgr_single_mid", "managed", 64, "mid", "1 bit @ mid buffer (data region)")
    add("mgr_single_tail", "managed", 64, "tail", "1 bit @ last 8 bytes (tail region)")
    add("mgr_multibit_sameword", "managed", 64, "sameword4", "4 bits across the 4 bytes of one 32-bit word")
    add("mgr_multibit_spread8", "managed", 64, "spread8", "8 bits spread across 8 distinct words")
    add("mgr_multibit_mixed", "managed", 64, "mixed", "3 bits: head + mid + tail")
    # managed, prefetch to host before flip
    add("pf_host_single_mid", "managed_prefetch_host", 64, "mid", "prefetch->host, flip 1 bit mid, verify")
    add("pf_host_multibit_spread8", "managed_prefetch_host", 64, "spread8", "prefetch->host, flip 8 bits spread, verify")
    # managed, prefetch host then back to device around the flip
    add("pf_roundtrip_single_mid", "managed_prefetch_roundtrip", 64, "mid", "prefetch->host, flip 1 bit mid, prefetch->device, verify")
    add("pf_roundtrip_multibit_spread8", "managed_prefetch_roundtrip", 64, "spread8", "prefetch->host, flip 8 bits, prefetch->device, verify")
    # device memory control (D2H, flip host copy, H2D)
    add("dev_control_single_mid", "device", 64, "mid", "cudaMalloc control: D2H, flip 1 bit, H2D")
    add("dev_control_multibit_spread8", "device", 64, "spread8", "cudaMalloc control: D2H, flip 8 bits, H2D")
    # plain malloc host memory read directly by GPU (zero-copy source)
    add("host_malloc_single_mid", "host_malloc", 64, "mid", "plain malloc buffer read by kernel; flip 1 bit")
    add("host_malloc_multibit_spread8", "host_malloc", 64, "spread8", "plain malloc buffer read by kernel; flip 8 bits")
    # registered mapped host memory (comparison)
    add("host_reg_single_mid", "host_registered", 64, "mid", "cudaHostAlloc(mapped); flip 1 bit")
    add("host_reg_multibit_spread8", "host_registered", 64, "spread8", "cudaHostAlloc(mapped); flip 8 bits")
    # larger sizes
    add("mgr_1g_single_mid", "managed", 1024, "mid", "1 GiB managed; flip 1 bit mid")
    add("mgr_1g_multibit_spread8", "managed", 1024, "spread8", "1 GiB managed; flip 8 bits spread")
    add("pf_roundtrip_1g_single_mid", "managed_prefetch_roundtrip", 1024, "mid", "1 GiB managed; prefetch host->flip->device")
    add("dev_256m_control_single_mid", "device", 256, "mid", "256 MiB device control; flip 1 bit")
    return s


def xid_of_line(l):
    m = re.search(r"Xid \(PCI:[^)]*\): (\d+)", l)
    return m.group(1) if m else None


def new_lines(after, before):
    """Lines in after not in before, preserving order (dmesg ring-buffer diff by set)."""
    bs = set(before)
    return [l for l in after if l not in bs]


def main():
    compile_probe()
    start_avail = mem_available_kb()
    print("MemAvailable at start: %.2f GiB" % (start_avail / 1048576.0), flush=True)
    if start_avail < 6 * 1048576:
        print("ABORT: less than 6 GiB available; refusing to allocate.", flush=True)
        return 1

    # unedited machine evidence before any scenario
    dmesg_before_all = dmesg_lines()
    with open(os.path.join(LOG_DIR, "dmesg_before_all.log"), "w") as f:
        f.write("\n".join(dmesg_before_all) + "\n")
    rc, smi_full, err = run(["nvidia-smi", "-q"], timeout=30)
    with open(os.path.join(LOG_DIR, "nvidia-smi-q.txt"), "w") as f:
        f.write(smi_full)
    ecc_smi_before = smi_ecc_text()
    with open(os.path.join(LOG_DIR, "ecc_before.txt"), "w") as f:
        f.write(ecc_smi_before + "\n")
    edac_before = edac_snapshot()
    with open(os.path.join(LOG_DIR, "edac.txt"), "w") as f:
        f.write("before:\n" + edac_before + "\n")

    prev_dmesg = dmesg_before_all
    all_new_dmesg = []
    scenarios = build_scenarios()
    results = []
    runner_log = []

    def log(msg):
        print(msg, flush=True)
        runner_log.append(msg)

    log("dmesg source: %s (%d baseline lines)" % (_dmesg_source, len(dmesg_before_all)))
    log("ECC snapshot before:\n" + ecc_smi_before)
    log("EDAC snapshot: " + edac_before)

    for sc in scenarios:
        sid = sc["id"]
        size = sc["size_bytes"]
        flip_arg = ",".join("%d:%d" % (o, b) for o, b in sc["flips"])
        out_json = os.path.join(RAW_DIR, sid + ".json")
        # pre-run snapshots
        ecc_before = smi_ecc_text()
        edac_b = edac_snapshot()
        dmesg_b = dmesg_lines()
        t0 = time.time()
        cmd = [BIN, "--mode", sc["mode"], "--bytes", str(size), "--seed", str(SEED),
               "--flip", flip_arg, "--out", out_json]
        rc, out, err = run(cmd, timeout=300)
        wall = time.time() - t0
        dmesg_a = dmesg_lines()
        ecc_after = smi_ecc_text()
        edac_a = edac_snapshot()
        delta = new_lines(dmesg_a, dmesg_b)
        delta_from_start = new_lines(dmesg_a, prev_dmesg)
        prev_dmesg = dmesg_a
        all_new_dmesg.extend(delta_from_start)

        parsed = {}
        if os.path.exists(out_json):
            with open(out_json) as f:
                parsed = json.load(f)
        rec = {
            "scenario": sid,
            "note": sc["note"],
            "mode": sc["mode"],
            "bytes": size,
            "size_mib": size // MIB,
            "flip_count": len(sc["flips"]),
            "flip_spec": flip_arg,
            "rc": rc,
            "wall_s": round(wall, 3),
            "stderr": err.strip()[-500:],
            "new_dmesg_count": len(delta),
            "new_dmesg": delta,
            "new_dmesg_from_start": delta_from_start,
            "new_dmesg_xids": [xid_of_line(l) for l in delta if xid_of_line(l) is not None],
            "new_dmesg_nvrm": sum(1 for l in delta if "NVRM" in l),
            "new_dmesg_uvm": sum(1 for l in delta if "UVM" in l or "nvidia-uvm" in l),
            "new_dmesg_ecc_edac": sum(1 for l in delta if re.search(r"ECC|EDAC|corrected|uncorrectable", l, re.I)),
            "smi_ecc_before_sha": str(hash(ecc_before)),
            "smi_ecc_changed": ecc_before != ecc_after,
            "smi_ecc_after": ecc_after if ecc_after != ecc_before else "",
            "edac_before": edac_b,
            "edac_after": edac_a,
            "edac_changed": edac_a != edac_b,
            "program": parsed,
        }
        results.append(rec)
        log("[%s] rc=%d wall=%.2fs flips=%d exp_words=%s gpu_mis=%s cpu_mis=%s err=%s dmesg_new=%d xid=%s" % (
            sid, rc, wall, len(sc["flips"]),
            parsed.get("expected_mismatch_words"),
            parsed.get("after_flip", {}).get("gpu_mismatches"),
            parsed.get("after_flip", {}).get("cpu_mismatches"),
            parsed.get("after_flip", {}).get("sync_err"),
            len(delta), rec["new_dmesg_xids"]))

    # final snapshots
    dmesg_after_all = dmesg_lines()
    with open(os.path.join(LOG_DIR, "dmesg_after_all.log"), "w") as f:
        f.write("\n".join(dmesg_after_all) + "\n")
    with open(os.path.join(LOG_DIR, "dmesg_new_events.log"), "w") as f:
        f.write("\n".join(all_new_dmesg) + "\n")
    with open(os.path.join(LOG_DIR, "edac.txt"), "a") as f:
        f.write("after:\n" + edac_snapshot() + "\n")
    with open(os.path.join(LOG_DIR, "runner.log"), "w") as f:
        f.write("\n".join(runner_log) + "\n")

    # leftover processes check
    rc, pg, _ = run(["pgrep", "-fa", "corruption_probe"], timeout=10)
    if rc == 0 and pg.strip():
        log("WARNING leftover corruption_probe processes:\n" + pg)
        run(["pkill", "-f", "corruption_probe"], timeout=10)
    else:
        log("no lingering corruption_probe processes")

    # best-effort: is the flip visible at the GPU? mismatches == expected words
    program_device = results[0]["program"].get("device", {}) if results else {}
    meta = {
        "experiment": "groundbreaking-experiments #11 — silent-corruption probe",
        "date": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
        "machine": "Jetson Thor (Blackwell sm_110a, CUDA 13.5, driver 595.113)",
        "seed": SEED,
        "dmesg_source": _dmesg_source,
        "mem_available_gib_at_start": round(start_avail / 1048576.0, 2),
        "mem_available_gib_at_end": round(mem_available_kb() / 1048576.0, 2),
        "device": program_device,
        "ecc_nvidia_smi_before": ecc_smi_before,
        "edac_before": edac_before,
        "edac_after": edac_snapshot(),
        "scenarios": results,
    }
    with open(os.path.join(RES_DIR, "results.json"), "w") as f:
        json.dump(meta, f, indent=2)

    # CSV
    cols = ["scenario", "mode", "size_mib", "flip_count", "flip_spec", "expected_mismatch_words",
            "gpu_mismatch_words", "gpu_first_bad_word", "gpu_checksum_xor_before", "gpu_checksum_xor_after",
            "checksum_changed", "cpu_mismatch_words", "cpu_memcmp_bytes_diff",
            "cuda_err_fill", "cuda_err_after_flip", "cuda_err_verify", "cuda_err_sync",
            "prefetch_host_err", "prefetch_device_err", "gpu_verify_ms",
            "new_dmesg_count", "new_dmesg_xids", "new_dmesg_nvrm", "new_dmesg_uvm",
            "new_dmesg_ecc_edac", "smi_ecc_changed", "edac_changed", "wall_s"]
    with open(os.path.join(RES_DIR, "results.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for r in results:
            p = r["program"]
            af = p.get("after_flip", {})
            bl = p.get("baseline", {})
            pf = p.get("prefetch", {})
            fill = p.get("fill", {})
            row = {
                "scenario": r["scenario"], "mode": r["mode"], "size_mib": r["size_mib"],
                "flip_count": r["flip_count"], "flip_spec": r["flip_spec"],
                "expected_mismatch_words": p.get("expected_mismatch_words", ""),
                "gpu_mismatch_words": af.get("gpu_mismatches", ""),
                "gpu_first_bad_word": af.get("gpu_first_bad", ""),
                "gpu_checksum_xor_before": bl.get("gpu_checksum_xor", ""),
                "gpu_checksum_xor_after": af.get("gpu_checksum_xor", ""),
                "checksum_changed": bl.get("gpu_checksum_xor") != af.get("gpu_checksum_xor"),
                "cpu_mismatch_words": af.get("cpu_mismatches", ""),
                "cpu_memcmp_bytes_diff": af.get("cpu_memcmp_bytes_diff", ""),
                "cuda_err_fill": fill.get("err", ""),
                "cuda_err_after_flip": p.get("flip", {}).get("getlast_after_flip", ""),
                "cuda_err_verify": af.get("verify_err", ""),
                "cuda_err_sync": af.get("sync_err", ""),
                "prefetch_host_err": pf.get("to_host_err", ""),
                "prefetch_device_err": pf.get("to_device_err", ""),
                "gpu_verify_ms": af.get("gpu_verify_ms", ""),
                "new_dmesg_count": r["new_dmesg_count"],
                "new_dmesg_xids": ";".join(r["new_dmesg_xids"]),
                "new_dmesg_nvrm": r["new_dmesg_nvrm"],
                "new_dmesg_uvm": r["new_dmesg_uvm"],
                "new_dmesg_ecc_edac": r["new_dmesg_ecc_edac"],
                "smi_ecc_changed": r["smi_ecc_changed"],
                "edac_changed": r["edac_changed"],
                "wall_s": r["wall_s"],
            }
            w.writerow([row[c] for c in cols])

    # detection matrix markdown
    lines = []
    lines.append("# Detection matrix — silent-corruption probe (auto-generated from results.csv)\n")
    lines.append("| scenario | mode | size | flips | detected by GPU verify | CPU memcmp/compare | CUDA error | dmesg new | Xid | nvidia-smi ECC changed | EDAC changed |")
    lines.append("|---|---|---:|---:|---|---|---|---:|---|---|---|")
    for r in results:
        p = r["program"]
        af = p.get("after_flip", {})
        bl = p.get("baseline", {})
        gmis = af.get("gpu_mismatches")
        expw = p.get("expected_mismatch_words")
        det_gpu = "yes (%s/%s words, first_bad word %s)" % (gmis, expw, af.get("gpu_first_bad"))
        if expw == 0:
            det_gpu = "n/a (no flip) — 0 mismatches" if gmis == 0 else "UNEXPECTED %s mismatches" % gmis
        cm = af.get("cpu_mismatches")
        mm = af.get("cpu_memcmp_bytes_diff")
        det_cpu = "words=%s, memcmp=%s" % (cm, mm)
        cerr = af.get("sync_err", "none")
        if cerr == "none" and p.get("flip", {}).get("getlast_after_flip", "none") != "none":
            cerr = p["flip"]["getlast_after_flip"]
        lines.append("| %s | %s | %d MiB | %d | %s | %s | %s | %d | %s | %s | %s |" % (
            r["scenario"], r["mode"], r["size_mib"], r["flip_count"], det_gpu, det_cpu, cerr,
            r["new_dmesg_count"], ";".join(r["new_dmesg_xids"]) or "none",
            r["smi_ecc_changed"], r["edac_changed"]))
    with open(os.path.join(RES_DIR, "detection_matrix.md"), "w") as f:
        f.write("\n".join(lines) + "\n")

    log("wrote results/results.json, results/results.csv, results/detection_matrix.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
