# corruption-probe — silent-corruption boundary of the Thor unified pool (exp #11)

Does the coherent pool notice a flipped bit? 23 scenarios: CPU-side bit flips injected between a GPU
fill and a GPU read in cudaMallocManaged (GPU-resident and prefetch-host/roundtrip), cudaMalloc
(device control), plain-malloc zero-copy and registered-mapped host buffers; single and multi-bit at
head/mid/tail/spread positions; 64 MiB–1 GiB.

**Headline [MEASURED]:** the application checksum/compare catches every flip (23/23, exact word
counts); CUDA runtime errors (0/23), dmesg/Xid/NVRM/UVM (0 new lines) and nvidia-smi ECC (unchanged)
catch nothing. **Thor reports no ECC:** cudaDevAttrEccEnabled=0, nvidia-smi ECC all N/A, no EDAC MC
instance. Prefetch/migration changes nothing. Every "it ran, so it's fine" claim on this box needs
application-level checksum discipline. (Contrast: oversubscription/paging faults ARE loud — Xid 109/31
+ illegal memory access; see memory-phase.)

Files: corruption_probe.cu, run_probe.py, REPORT.md, results/ (csv/json/detection_matrix/raw),
logs/ (dmesg before/after, ecc, edac, nvidia-smi -q).

Build: nvcc -O3 -arch=sm_110a -std=c++17 -o corruption_probe corruption_probe.cu
Run:   python3 run_probe.py
