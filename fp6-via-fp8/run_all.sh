#!/usr/bin/env bash
# Build + run experiment #10: FP6 (E2M3/E3M2) through FP8 tensor cores.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p build logs
NVCC="nvcc -O3 -arch=sm_110a -std=c++17 -I."

echo "=== environment ===" | tee logs/environment.log
{
  uname -a
  nvcc --version | tail -2
  nvidia-smi --query-gpu=name,driver_version,temperature.gpu,utilization.gpu --format=csv,noheader || true
  echo "loadavg: $(cat /proc/loadavg)"
} | tee -a logs/environment.log

echo "=== build ===" | tee logs/build.log
$NVCC embed_proof.cu -o build/embed_proof 2>&1 | tee -a logs/build.log
$NVCC tradeoff.cu -Xcompiler -fopenmp -o build/tradeoff 2>&1 | tee -a logs/build.log
$NVCC fp6_gemm.cu -Xcompiler -fopenmp -o build/fp6_gemm -lcublasLt -lcublas 2>&1 | tee -a logs/build.log

echo "=== embed proof ==="
./build/embed_proof embed_proof.csv 2>&1 | tee logs/embed_proof.log

echo "=== tradeoff ==="
if [ ! -f weights/dory2_l26_v_proj_bf16.f32 ]; then
  python3 extract_bf16.py
fi
./build/tradeoff weights/dory2_l26_v_proj_bf16.f32 2>&1 | tee logs/tradeoff.log

echo "=== fp6 gemm ==="
./build/fp6_gemm all weights/dory2_l26_v_proj_bf16.f32 2>&1 | tee logs/fp6_gemm.log

echo "=== done: loadavg $(cat /proc/loadavg) ==="
