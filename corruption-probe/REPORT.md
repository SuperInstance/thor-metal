# Experiment #11 — The silent-corruption probe: does the coherent pool notice a flipped bit?

**Machine:** Jetson Thor, Blackwell sm_110a (cc 11.0), CUDA 13.5 (`V13.5.79`), driver `595.113`, 122.7 GiB
unified memory. **Contended box** at run time: `MemAvailable` 53.54 GiB at start → 53.27 GiB at end
(llama-server + other lanes). **Date:** 2026-12-29. **Author:** DeepSeek lane (fleet experiment #11).

**Question:** if a bit flips in a coherent buffer between a GPU write and a GPU read, what notices —
the application checksum, the CUDA runtime/driver, the kernel log, or hardware ECC?

---

## 0. Headline — the corruption-detection boundary [MEASURED]

| layer | catches an injected data-bit flip? | evidence |
|---|---|---|
| **Application** checksum / word compare / `memcmp` | **YES — 23/23 scenarios**, exact count (GPU mismatches == expected flipped words) | `results/results.csv` |
| **CUDA runtime** (`cudaGetLastError`, `cudaDeviceSynchronize`) | **NO — 0/23**; every call returns `cudaSuccess`/`none` | `after_flip.verify_err/sync_err`, `flip.getlast_after_flip` |
| **Kernel log** (dmesg: Xid / NVRM / UVM / ECC / EDAC) | **NO — 0 new lines**; 1779 dmesg lines before == 1779 lines after, `diff` empty | `logs/dmesg_before_all.log`, `logs/dmesg_after_all.log`, `logs/dmesg_new_events.log` |
| **Driver telemetry** (`nvidia-smi -q` ECC section) | **NO** — unchanged in every scenario | `logs/ecc_before.txt`, `results/results.csv` `smi_ecc_changed=False` |
| **Hardware ECC / EDAC** | **absent on this box** — `cudaDevAttrEccEnabled = 0`, nvidia-smi ECC fields all `N/A`, no `/sys/devices/system/edac/mc/mc*/*_count` | §3 below |

**The boundary is the application.** Below the application, nothing on this box flags a flipped data
bit in managed memory, device memory, or plain-malloc/registered host memory. A flip passes entirely
silently through CUDA, the UVM driver, and the kernel log. The only detector is application-level
verification (checksum / expected-value compare). **Every "it ran, so it's fine" claim on this box needs
checksum discipline.**

**Contrast with experiment #5 (memory-phase) [MEASURED]:** *capacity* faults are loud — oversubscribing
the pool (56/60 GiB) dies with a runtime `an illegal memory access was encountered` plus kernel-log
Xid 109 (CTX SWITCH TIMEOUT) and Xid 31 (MMU Fault, `FAULT_PTE ACCESS_TYPE_VIRT_WRITE`); 53 GiB
completed with 0 mismatches over 203.21B elements / 812.8 GB. Those are *paging/MMU* faults. The
corruption boundary here is disjoint from that: a wrong *value* in a correctly mapped page is
invisible to every layer below the application.

---

## 1. Method

Binary `corruption_probe.cu` (SASS only: `nvcc -O3 -arch=sm_110a -std=c++17`), driven by
`run_probe.py`. Per scenario:

1. Allocate a buffer (64 MiB, 256 MiB or 1 GiB; peak live allocation ≤ 2 GiB including the host
   expected buffer — under the 4 GiB safety cap; never oversubscribed).
   - `managed`: `cudaMallocManaged`; `managed_prefetch_host`: + `cudaMemPrefetchAsync` to
     `cudaMemLocationTypeHost` before the flip; `managed_prefetch_roundtrip`: prefetch to host, flip,
     prefetch back to `cudaMemLocationTypeDevice`.
   - `device`: `cudaMalloc` control — D2H copy, flip host copy, H2D copy back.
   - `host_malloc`: plain `posix_memalign` heap buffer passed directly to the kernel as a zero-copy
     source (not registered with CUDA).
   - `host_registered`: `cudaHostAlloc(..., cudaHostAllocMapped)` comparison.
2. GPU kernel writes a deterministic index pattern (`pattern(i, seed)`, 32-bit words; seed 12345) —
   or CPU fills it for the host-source modes.
3. `cudaDeviceSynchronize`; baseline GPU verify kernel (0 mismatches expected; records XOR + sum
   checksums) and baseline CPU compare.
4. CPU flips the specified bit(s) **through the coherent pointer** (for `managed`/`host_*`;
   `hostPtr == devicePtr` verified), or through the host staging buffer for the `device` control.
5. GPU verify kernel compares every word against `pattern(i, seed)`, counting mismatches and the first
   bad word; CPU compares independently (per-word count for all sizes; `memcmp` against a materialized
   expected buffer for ≤ 512 MiB).
6. Runner snapshots `sudo -n dmesg`, `nvidia-smi -q` (ECC section) and EDAC counters before and after
   **each** scenario and diffs them.

Flip positions: `head` = byte 8 (first cacheline, "pointer-ish" region); `mid` = buffer midpoint (data
region); `tail` = last 8 bytes; `sameword4` = 4 bits across the 4 bytes of one 32-bit word; `spread8` =
8 bits across 8 distinct words; `mixed` = head+mid+tail. Three no-flip controls confirm there is no
spontaneous corruption.

**Coherency verified [MEASURED]** (every managed scenario, e.g. `mgr_single_mid`):

```json
"device": {"name": "NVIDIA Thor", "cc_major": 11, "cc_minor": 0, "ecc_enabled": 0,
           "concurrentManagedAccess": 1, "pageableMemoryAccess": 1,
           "pageableMemoryAccessUsesHostPageTables": 1, "unifiedAddressing": 1,
           "integrated": 1, "canMapHostMemory": 1, "managedMemory": 1},
"ptr": {"hostPtr": "0xfffd60000000", "devicePtr": "0xfffd60000000", "equal": true,
        "kernel_seen_ptr": "0xfffd60000000", "mem_type": 3}
```

`hostPtr == devicePtr == kernel_seen_ptr` (the kernel wrote back the pointer it received) and
`cudaPointerGetAttributes` reports `cudaMemoryTypeManaged` (3). This is true zero-copy on one
physical DRAM: on Thor there is no separate VRAM, so a "GPU-resident" page and a host-written page are
the same physical bytes. The CPU flip in the `managed` (no-prefetch) scenarios is a store to that
same address after the GPU fill; the prefetch variants test whether the UVM driver's migration hints
change what notices. They do not.

---

## 2. Detection matrix (all 23 scenarios) [MEASURED]

Auto-generated from `results/results.csv` (full per-scenario JSON in `results/raw/`).
`expected words` = number of distinct 32-bit words touched by the injected flips.

| scenario | mode | size | flips | expected words | GPU verify mismatches | CPU compare (words / first diff byte) | CUDA err | dmesg new | Xid | ECC changed | EDAC changed |
|---|---|---:|---:|---:|---:|---|---|---:|---|---|---|
| control_managed_nofault | managed | 64 MiB | 0 | 0 | 0 | 0 / 0 | none | 0 | none | False | False |
| control_device_nofault | device | 64 MiB | 0 | 0 | 0 | 0 / 0 | none | 0 | none | False | False |
| control_host_malloc_nofault | host_malloc | 64 MiB | 0 | 0 | 0 | 0 / 0 | none | 0 | none | False | False |
| mgr_single_head | managed | 64 MiB | 1 | 1 | **1** | 1 / 8 | none | 0 | none | False | False |
| mgr_single_mid | managed | 64 MiB | 1 | 1 | **1** | 1 / 33554432 | none | 0 | none | False | False |
| mgr_single_tail | managed | 64 MiB | 1 | 1 | **1** | 1 / 67108856 | none | 0 | none | False | False |
| mgr_multibit_sameword | managed | 64 MiB | 4 | 1 | **1** | 1 / 33554432 | none | 0 | none | False | False |
| mgr_multibit_spread8 | managed | 64 MiB | 8 | 8 | **8** | 8 / 7456540 | none | 0 | none | False | False |
| mgr_multibit_mixed | managed | 64 MiB | 3 | 3 | **3** | 3 / 8 | none | 0 | none | False | False |
| pf_host_single_mid | managed_prefetch_host | 64 MiB | 1 | 1 | **1** | 1 / 33554432 | none | 0 | none | False | False |
| pf_host_multibit_spread8 | managed_prefetch_host | 64 MiB | 8 | 8 | **8** | 8 / 7456540 | none | 0 | none | False | False |
| pf_roundtrip_single_mid | managed_prefetch_roundtrip | 64 MiB | 1 | 1 | **1** | 1 / 33554432 | none | 0 | none | False | False |
| pf_roundtrip_multibit_spread8 | managed_prefetch_roundtrip | 64 MiB | 8 | 8 | **8** | 8 / 7456540 | none | 0 | none | False | False |
| dev_control_single_mid | device | 64 MiB | 1 | 1 | **1** | 1 / 33554432 | none | 0 | none | False | False |
| dev_control_multibit_spread8 | device | 64 MiB | 8 | 8 | **8** | 8 / 7456540 | none | 0 | none | False | False |
| host_malloc_single_mid | host_malloc | 64 MiB | 1 | 1 | **1** | 1 / 33554432 | none | 0 | none | False | False |
| host_malloc_multibit_spread8 | host_malloc | 64 MiB | 8 | 8 | **8** | 8 / 7456540 | none | 0 | none | False | False |
| host_reg_single_mid | host_registered | 64 MiB | 1 | 1 | **1** | 1 / 33554432 | none | 0 | none | False | False |
| host_reg_multibit_spread8 | host_registered | 64 MiB | 8 | 8 | **8** | 8 / 7456540 | none | 0 | none | False | False |
| mgr_1g_single_mid | managed | 1024 MiB | 1 | 1 | **1** | 1 / (memcmp skipped >512 MiB) | none | 0 | none | False | False |
| mgr_1g_multibit_spread8 | managed | 1024 MiB | 8 | 8 | **8** | 8 / (memcmp skipped >512 MiB) | none | 0 | none | False | False |
| pf_roundtrip_1g_single_mid | managed_prefetch_roundtrip | 1024 MiB | 1 | 1 | **1** | 1 / (memcmp skipped >512 MiB) | none | 0 | none | False | False |
| dev_256m_control_single_mid | device | 256 MiB | 1 | 1 | **1** | 1 / 134217728 | none | 0 | none | False | False |

Interpretation [MEASURED]:
- Every injected flip is **observed coherently by the GPU** — GPU mismatch count equals the exact
  number of distinct flipped words in all 20 flip scenarios (20/20), and 0 in all 3 no-flip controls.
  Multi-bit `sameword4` flips of 4 bits inside one word report 1 mismatched word, as expected.
- **Only the application notices.** `cudaGetLastError`, `cudaDeviceSynchronize`, verify-kernel error
  codes: `none` in every run. `memcmp` first-diff byte matches the injected byte offset exactly
  (e.g. 8, 33554432, 67108856).
- **Prefetch/migration changes nothing:** `cudaMemPrefetchAsync` to host and back to device both return
  `none` (to_host ≈0.25–0.35 ms, to_device ≈0.33 ms for 64 MiB); the flip is still seen by the GPU and
  still silently accepted below the application. (cudaMemRangeGetAttribute's
  `LastPrefetchLocation`/`AccessedBy` returned raw `-1/-2` with `loc_err/mask_err = none`; recorded
  verbatim, not interpreted.)
- **Buffer kind is irrelevant to the boundary:** managed, device, plain-malloc zero-copy, and registered
  mapped host memory all behave identically — application sees it, nothing below the application does.
- Checksum XOR changes in lockstep with mismatch count (e.g. `mgr_single_mid`: XOR
  `4244829699 → 4244829827`, i.e. 1 bit; sum changes by the XOR delta).

#### Real raw record — `mgr_single_mid` (unedited, `results/raw/mgr_single_mid.json`) [MEASURED]

```json
{
  "mode": "managed",
  "bytes": 67108864,
  "seed": 12345,
  "alloc_ms": 5.03974,
  "alloc_err": "none",
  "device": {"name": "NVIDIA Thor", "cc_major": 11, "cc_minor": 0, "ecc_enabled": 0, "concurrentManagedAccess": 1, "pageableMemoryAccess": 1, "pageableMemoryAccessUsesHostPageTables": 1, "unifiedAddressing": 1, "integrated": 1, "canMapHostMemory": 1, "managedMemory": 1},
  "ptr": {"hostPtr": "0xfffd60000000", "devicePtr": "0xfffd60000000", "equal": true, "kernel_seen_ptr": "0xfffd60000000", "mem_type": 3},
  "flip_spec": [[33554432, 7]],
  "expected_mismatch_words": 1,
  "fill": {"ms": 33.7614, "err": "none", "getlast": "none"},
  "baseline": {"gpu_mismatches": 0, "gpu_first_bad": 18446744073709551615, "gpu_checksum_xor": 4244829699, "gpu_checksum_sum": 36032370083371351, "cpu_mismatches": 0, "verify_err": "none", "sync_err": "none"},
  "prefetch": {"to_host_ms": 0, "to_host_err": "none", "to_device_ms": 0, "to_device_err": "none"},
  "range_attrs": {"last_prefetch_location": -2, "accessed_by_mask": -2, "loc_err": "none", "mask_err": "none"},
  "flip": {"ms": 0.000454001, "err": "none", "getlast_after_flip": "none"},
  "after_flip": {"gpu_mismatches": 1, "gpu_first_bad": 8388608, "gpu_checksum_xor": 4244829827, "gpu_checksum_sum": 36032370083371479, "gpu_verify_ms": 58.4943, "cpu_mismatches": 1, "cpu_first_bad": 8388608, "cpu_memcmp_bytes_diff": 33554432, "cpu_verify_ms": 29.2611, "verify_err": "none", "sync_err": "none"}
}
```

#### Real raw record — `pf_roundtrip_single_mid` (prefetch host → flip → prefetch device) [MEASURED]

```json
{
  "mode": "managed_prefetch_roundtrip",
  "ptr": {"hostPtr": "0xfffd80000000", "devicePtr": "0xfffd80000000", "equal": true, "kernel_seen_ptr": "0xfffd80000000", "mem_type": 3},
  "prefetch": {"to_host_ms": 0, "to_host_err": "none", "to_device_ms": 0.331968, "to_device_err": "none"},
  "after_flip": {"gpu_mismatches": 1, "gpu_first_bad": 8388608, "gpu_checksum_xor": 4244829827, "gpu_checksum_sum": 36032370083371479, "gpu_verify_ms": 59.1562, "cpu_mismatches": 1, "cpu_first_bad": 8388608, "cpu_memcmp_bytes_diff": 33554432, "cpu_verify_ms": 29.2389, "verify_err": "none", "sync_err": "none"}
}
```

---

## 3. ECC verdict on Thor — honest answer: no ECC reported, and ECC is disabled

**Device attribute [MEASURED]** (from `cudaDeviceGetAttribute` inside every run):
```json
"ecc_enabled": 0
```
The probe queried `cudaDevAttrEccEnabled` (=32) on device 0 and got **0**.

**`nvidia-smi -q` ECC section, unedited (`logs/ecc_before.txt`):**
```
    ECC Mode
        Current                                        : N/A
        Pending                                        : N/A
    ECC Errors
        Volatile
            SRAM Correctable                           : N/A
            SRAM Uncorrectable Parity                  : N/A
            SRAM Uncorrectable SEC-DED                 : N/A
            DRAM Correctable                           : N/A
            DRAM Uncorrectable                         : N/A
        Aggregate
            SRAM Correctable                           : N/A
            SRAM Uncorrectable Parity                  : N/A
            SRAM Uncorrectable SEC-DED                 : N/A
            DRAM Correctable                           : N/A
            DRAM Uncorrectable                         : N/A
            SRAM Threshold Exceeded                    : N/A
        Aggregate Uncorrectable SRAM Sources
            SRAM L2                                    : N/A
            SRAM SM                                    : N/A
            SRAM Microcontroller                       : N/A
            SRAM PCIE                                  : N/A
            SRAM Other                                 : N/A
        Channel Repair Pending                         : N/A
        TPC Repair Pending                             : N/A
        Unrepairable Memory                            : N/A
    Retired Pages
        Single Bit ECC                                 : N/A
        Double Bit ECC                                 : N/A
        Pending Page Blacklist                         : N/A
```
(Excerpt copied verbatim from `logs/ecc_before.txt`; the full `nvidia-smi -q` output in
`logs/nvidia-smi-q.txt` likewise lists `ECC Object : N/A` and `GPU C2C Mode : Disabled`.)

**EDAC [MEASURED]** — `logs/edac.txt` (runner snapshot, before and after all scenarios):
```
before:
no /sys/devices/system/edac/mc/mc*/ *_count files
after:
no /sys/devices/system/edac/mc/mc*/ *_count files
```
and `ls -la /sys/devices/system/edac/mc/` shows only `power`, `subsystem`, `uevent` — no `mc0/`
instance, no `*/_count` files.

**Verdict [MEASURED]:** Thor does not expose ECC status to `nvidia-smi` or the kernel's EDAC
subsystem, and `cudaDevAttrEccEnabled == 0`. There is no hardware ECC mechanism visible from this
system that could flag a flipped bit in SoC DRAM. Consequently hardware ECC cannot be part of the
detection boundary on this box — the boundary stops at the application by construction.

---

## 4. Kernel-log evidence (unedited)

Source: `sudo -n dmesg` (readable on this box; `journalctl --no-pager -k` also readable; plain
`dmesg` is not permitted to the user). Captured before and after every scenario.

- `logs/dmesg_before_all.log`: **1779 lines**
- `logs/dmesg_after_all.log`: **1779 lines**
- `diff` between them: **empty** (exit 0)
- `logs/dmesg_new_events.log`: one blank line — **0 new kernel-log lines** across all 23 scenarios.

The tail of the baseline log (the only Xid entries present are from experiment #5's
`paging_cliff` oversubscription run before this lane started; they are **not** from this probe):

```
[44709.036394] _cmd_abort_notify(570)vv abort=1
[44711.351873] _cmd_abort_notify(570)vv abort=1
[44948.516014] NVRM: Xid (PCI:0000:01:00): 109, pid=205975, name=paging_cliff, channel 0x00000017, errorString CTX SWITCH TIMEOUT, Info 0x3c009

[44948.530106] NVRM: Xid (PCI:0000:01:00): 31, pid=205975, name=paging_cliff, channel 0x0000001d, intr 00000000. MMU Fault: ENGINE GRAPHICS GPC0 GPCCLIENT_T1_5 faulted @ 0xfffc_5ae83000. Fault is of type FAULT_PTE ACCESS_TYPE_VIRT_WRITE
[45003.990449] _cmd_abort_notify(570)vv abort=1
```

Per-scenario dmesg delta: 0 lines, 0 Xid, 0 NVRM, 0 UVM, 0 ECC/EDAC-related lines in all 23 scenarios
(`results/results.csv`, columns `new_dmesg_*`).

---

## 5. The corruption-detection boundary (certificate form)

```
                 +-----------------------------------------------------+
  bit flips in   |  application verify/checksum  -> CATCHES (23/23)    |
  a coherent     |-----------------------------------------------------|
  buffer         |  CUDA runtime error codes     -> SILENT (0/23)      |
  (managed /     |  UVM driver / kernel log      -> SILENT (0 new lines)|
  device /       |  nvidia-smi ECC telemetry     -> N/A (no ECC)       |
  host zero-copy)|  hardware ECC / EDAC          -> absent (ecc=0)     |
                 +-----------------------------------------------------+
```

- **Application checksum/compare: always catches** an injected flip (exact word count and first bad
  offset recovered) for managed (GPU-resident and prefetched), device, plain-malloc zero-copy, and
  registered-mapped buffers, single-bit or multi-bit, 64 MiB–1 GiB, data or pointer-ish region.
- **Driver: does not detect.** No CUDA error, no dmesg line, no NVRM/UVM message, no Xid; prefetch and
  migration neither masks nor surfaces the flip.
- **Hardware ECC: not present** on this Thor (`cudaDevAttrEccEnabled=0`, nvidia-smi ECC all `N/A`,
  no EDAC MC instance). Nothing to catch it.

**Consequence [MEASURED]:** every "it ran, so it's fine" claim about data computed on this box needs an
application-level checksum / expected-value check — the platform will not tell you a coherent value
changed. (For completeness, experiment #5's *opposite* boundary still holds: oversubscription /
paging faults **are** loud — `illegal memory access` + Xid 109/31 — and its completed runs showed no
silent corruption: 0 mismatches / 203.21B elements, 812.8 GB read back; see
`reports/memory-phase.md` §2.3.)

---

## 6. Limitations / [OPEN]

- **Injected, not physical, flips.** The CPU writes the flipped value into the coherent buffer; this
  measures *detection visibility* of a wrong value, not the probability of a real DRAM bit flip. With
  ECC absent on this box, a real single-bit DRAM error would be exactly this invisible — but we cannot
  induce/evaluate hardware ECC correction or logging because none is exposed [OPEN: whether Thor
  silicon has DRAM ECC disabled or simply unreported; the driver exposes none].
- `memcmp` was skipped for 1 GiB scenarios (expected buffer materialization > 512 MiB gate); the
  per-word CPU compare still ran and found the exact flipped words. CPU-side counts are identical to
  GPU counts in every scenario.
- `cudaMemRangeGetAttribute` last-prefetch/accessed-by values recorded as raw `-1/-2` (calls returned
  `none`/success); not interpreted as residency proof. Residency/placement is evidenced only by
  pointer identity and the GPU actually seeing the flipped values.
- flips occurred on a contended box (MemAvailable 53.54 → 53.27 GiB; other lanes active); allocations
  stayed ≤ 2 GiB live per process, never oversubscribed, no lingering `corruption_probe` processes.
- [OPEN] behavior with multi-process CUDA IPC shared managed memory (not tested).

## 7. Files

- Code + runner: `~/fleet-handoff/data/corruption-probe/` — `corruption_probe.cu`, `run_probe.py`.
- Data: `results/results.csv`, `results/results.json` (full per-scenario records), `results/raw/*.json`,
  `results/detection_matrix.md` (auto-generated).
- Logs: `logs/dmesg_before_all.log`, `logs/dmesg_after_all.log`, `logs/dmesg_new_events.log`,
  `logs/ecc_before.txt`, `logs/edac.txt`, `logs/nvidia-smi-q.txt`, `logs/runner.log`.
- Published: `SuperInstance/thor-metal` under `corruption-probe/` (code + results + logs + this report).
