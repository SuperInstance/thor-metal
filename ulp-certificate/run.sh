#!/usr/bin/env bash
# Reproduce the ULP envelope certificate for Dory2-4B-NVFP4 q_proj_L0.
# Requires: NVIDIA Thor sm_110a, CUDA 13.5, cuBLASLt; weights from nvfp4-gemm-dory2/weights/q_proj_L0.
set -euo pipefail
cd "$(dirname "$0")"
WEIGHTDIR="${1:-/home/caseydigennaro/fleet-handoff/data/nvfp4-gemm-dory2/weights/q_proj_L0}"
nvcc -O3 -arch=sm_110a -std=c++17 -Xcompiler -fopenmp -o ulp_cert ulp_cert.cu -lcublasLt -lcublas -lgomp
./ulp_cert "$WEIGHTDIR" > run-q_proj.log 2> run-q_proj.err
python3 make_certificate.py run-q_proj.log
echo "OK: ulp_table.csv + certificate.json"
