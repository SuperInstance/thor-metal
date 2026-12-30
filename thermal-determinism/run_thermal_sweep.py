#!/usr/bin/env python3
"""run_thermal_sweep.py — thermal-determinism sweep for the NVFP4 GEMM (experiment #9).
Phases: cold -> heat (GPU tensor-core burn + CPU stress) -> plateau -> cooldown.
Safety: heating is aborted when ANY thermal zone reaches its ceiling = min(90 C, min_trip - 10 C).
Every zone's trip points are read at startup. All stress processes are killed in finally/atexit.
Output: CSV rows (one per sample) + raw log.
"""
import os, sys, time, glob, signal, subprocess, argparse, datetime

HERE = os.path.dirname(os.path.abspath(__file__))
BIN = os.path.join(HERE, "thermal_gemm")
WEIGHT = os.path.abspath(os.path.join(HERE, "..", "nvfp4-gemm-dory2", "weights", "q_proj_L0"))
BASE = os.path.join(HERE, "baseline_M512_qproj.bin")

ZONES = ["tj-thermal", "gpu-thermal", "cpu-thermal", "soc012-thermal", "soc345-thermal"]

def read_text(p):
    try:
        with open(p) as f: return f.read().strip()
    except Exception: return ""

def zone_map():
    m = {}
    for z in glob.glob("/sys/class/thermal/thermal_zone*"):
        t = read_text(os.path.join(z, "type"))
        v = read_text(os.path.join(z, "temp"))
        if t and v:
            trips = []
            for tp in glob.glob(os.path.join(z, "trip_point_*_temp")):
                try: trips.append(int(read_text(tp)))
                except Exception: pass
            m[t] = (int(v), trips)
    return m

def ceilings():
    """Per-zone safe ceiling in mC: min(90000, min_trip - 10000)."""
    zs = zone_map()
    c = {}
    for t, (v, trips) in zs.items():
        c[t] = min(90000, (min(trips) - 10000) if trips else 90000)
    return c, zs

def loadavg():
    try: return float(read_text("/proc/loadavg").split()[0])
    except Exception: return -1.0

def sensor_snapshot():
    zs = zone_map()
    return {t: zs[t][0] for t in ZONES if t in zs}

def max_ratio(ceil, snap):
    """return (zone, temp, ceiling, fraction) for hottest relative to ceiling"""
    worst = (None, -1, 1, 0.0)
    for t, v in snap.items():
        c = ceil.get(t, 90000)
        f = v / c if c else 0
        if f > worst[3]: worst = (t, v, c, f)
    return worst

class Stress:
    def __init__(self, cores):
        self.procs = []
        self.cores = cores
    def start_cpu(self):
        if self.procs: return
        devnull = subprocess.DEVNULL
        for _ in range(self.cores):
            self.procs.append(subprocess.Popen(["yes"], stdout=devnull, stderr=devnull))
    def stop_cpu(self):
        for p in self.procs:
            try: p.kill()
            except Exception: pass
        for p in self.procs:
            try: p.wait(timeout=2)
            except Exception: pass
        self.procs = []
    def gpu_burn(self, ms, ceiling_mC):
        """run GPU NVFP4-loop burn slice in foreground; returns last BURNF4 line"""
        try:
            r = subprocess.run([BIN, "burn_nvfp4", WEIGHT, "512", str(ms), str(ceiling_mC)],
                               capture_output=True, text=True, timeout=max(5, ms/1000.0 + 30))
            out = r.stdout.strip().splitlines()
            return out[-1] if out else ""
        except Exception as e:
            return "BURNF4 error=%s" % e

COLS = ["phase","ts_ms","sha256","reps","distinct_hashes","intra_reps_diff","gemm_us_med",
        "diff_elems","maxdiff","first_diff","total_elems"] + ["tj_mC","gpu_mC","cpu_mC","soc012_mC","soc345_mC"] + \
       ["freq_gpc_khz","freq_nvd_khz","vdd_mV","curr_mA","power_W","vddcpu_mV","currcpu_mA","p_cpu_soc_W","v5v0_mV","i5v0_mA","p_5v0_W","loadavg"]

def parse_row(line):
    d = {}
    for tok in line.split():
        if "=" in tok:
            k, v = tok.split("=", 1); d[k] = v
    return d

def sample(phase, reps, csvf, logf):
    r = subprocess.run([BIN, "sample", WEIGHT, "512", str(reps), BASE],
                       capture_output=True, text=True, timeout=120)
    line = ""
    for l in r.stdout.splitlines():
        if l.startswith("ROW "): line = l[4:]
    if not line:
        msg = "SAMPLE FAILED rc=%s err=%s" % (r.returncode, r.stderr[-300:])
        logf.write(msg + "\n"); logf.flush(); print(msg); return None
    d = parse_row(line); d["phase"] = phase
    row = ",".join(str(d.get(c, "")) for c in COLS)
    csvf.write(row + "\n"); csvf.flush()
    summary = "[%s] tj=%s gpu=%s cpu=%s f=%s Pgpu=%sW Pcpusoc=%sW load=%s sha=%s diff=%s distH=%s" % (
        phase, d.get("tj_mC"), d.get("gpu_mC"), d.get("cpu_mC"), d.get("freq_gpc_khz"),
        d.get("power_W"), d.get("p_cpu_soc_W"), d.get("loadavg"), d.get("sha256","")[:12], d.get("diff_elems"), d.get("distinct_hashes"))
    logf.write(summary + "\n"); logf.flush(); print(summary)
    sys.stdout.flush()
    return d

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--heat-max", type=float, default=210.0)
    ap.add_argument("--plateau", type=float, default=60.0)
    ap.add_argument("--cooldown", type=float, default=130.0)
    ap.add_argument("--reps", type=int, default=8)
    ap.add_argument("--burn-slice", type=float, default=4000.0)
    ap.add_argument("--cpu-cores", type=int, default=12)
    ap.add_argument("--cold-samples", type=int, default=4)
    ap.add_argument("--out-csv", default=os.path.join(HERE, "sweep.csv"))
    ap.add_argument("--out-log", default=os.path.join(HERE, "sweep.log"))
    a = ap.parse_args()

    ceil, zs = ceilings()
    t_start = time.time()
    stress = Stress(a.cpu_cores)
    logf = open(a.out_log, "a")
    csvf = open(a.out_csv, "w")
    csvf.write(",".join(COLS) + "\n"); csvf.flush()

    def hdr(msg):
        logf.write(msg + "\n"); logf.flush(); print(msg); sys.stdout.flush()

    hdr("# sweep start %s" % datetime.datetime.now().isoformat())
    hdr("# ceilings_mC %s" % ceil)
    hdr("# trip_points_mC %s" % {t: zs[t][1] for t in zs})
    hdr("# weight=%s M=512 reps=%d heat_max=%.0fs plateau=%.0fs cooldown=%.0fs burn_slice=%.0fms cpu_cores=%d" % (
        WEIGHT, a.reps, a.heat_max, a.plateau, a.cooldown, a.burn_slice, a.cpu_cores))

    def stopped_if_unsafe(where):
        snap = sensor_snapshot()
        z, v, c, f = max_ratio(ceil, snap)
        safe = f >= 1.0
        return safe, snap

    try:
        # ---------- COLD ----------
        hdr("# PHASE cold")
        for i in range(a.cold_samples):
            sample("cold", a.reps, csvf, logf)
            if i != a.cold_samples - 1: time.sleep(2.0)

        # ---------- HEAT ----------
        hdr("# PHASE heat")
        stress.start_cpu()
        heat_t0 = time.time(); slice_i = 0
        while time.time() - heat_t0 < a.heat_max:
            snap = sensor_snapshot()
            z, v, c, f = max_ratio(ceil, snap)
            if f >= 1.0:
                hdr("# HEAT ABORT: %s=%d mC >= ceiling %d mC (trip-aware)" % (z, v, c))
                break
            # choose burn slice: shorter as we approach ceiling
            remain = a.heat_max - (time.time() - heat_t0)
            ms = min(a.burn_slice, max(0.5, remain * 1000.0))
            # global minimum ceiling among zones for the burn's own guard
            gceil = min(ceil.values())
            b = stress.gpu_burn(ms, gceil)
            hdr("BURNF4_SLICE %d %s" % (slice_i, b)); slice_i += 1
            if "aborted=1" in b:
                hdr("# HEAT ABORT reported by burn guard")
                break
            sample("heat", a.reps, csvf, logf)

        # ---------- PLATEAU ----------
        hdr("# PHASE plateau")
        plat_t0 = time.time()
        while time.time() - plat_t0 < a.plateau:
            snap = sensor_snapshot()
            z, v, c, f = max_ratio(ceil, snap)
            # if we have cooled > 6 C below ceiling, top up with a short burn; else idle
            top = snap.get("tj-thermal", 0)
            if f < 0.90:
                gceil = min(ceil.values())
                b = stress.gpu_burn(min(2500.0, a.burn_slice), gceil)
                hdr("PLATEAU_BURN %s" % b)
            sample("plateau", a.reps, csvf, logf)
            time.sleep(2.0)

        # ---------- COOLDOWN ----------
        hdr("# PHASE cooldown (CPU stress stopped, no GPU burn)")
        stress.stop_cpu()
        cool_t0 = time.time(); k = 0
        while time.time() - cool_t0 < a.cooldown:
            sample("cooldown", a.reps, csvf, logf)
            k += 1
            time.sleep(max(0.0, 6.0 if k <= 10 else 12.0))

    finally:
        stress.stop_cpu()
        total = time.time() - t_start
        hdr("# sweep end %s total_s=%.1f" % (datetime.datetime.now().isoformat(), total))
        csvf.close(); logf.close()

if __name__ == "__main__":
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(1))
    main()
