#!/usr/bin/env bash
# Re-run the cross-precision consensus fragility assay end to end.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
cd "$HERE"
mkdir -p logs
python3 quantizers.py > logs/quantizers_selftest.log
python3 evalue_claims.py > logs/evalue_simulator_validation.log
python3 assay.py > logs/assay.log
if [ -x ./gpu_nvfp4_validate ]; then
  python3 gpu_check.py > logs/gpu_check.log
else
  echo "gpu_nvfp4_validate not built; rebuild with:" > logs/gpu_check.log
  echo "  head -n 170 ../nvfp4-gemm-dory2/dory2_gemm.cu > gpu_nvfp4_validate.cu  # + gemv tail, see file" >> logs/gpu_check.log
  echo "  /usr/local/cuda/bin/nvcc -O3 -arch=sm_110a -std=c++17 -o gpu_nvfp4_validate gpu_nvfp4_validate.cu -lcublasLt -lcublas" >> logs/gpu_check.log
fi
python3 detector_eval.py > logs/detector_eval.log
echo "done. outputs: certificates.{json,csv}, votes_long.csv, detector_eval.json, *.csv, logs/"
