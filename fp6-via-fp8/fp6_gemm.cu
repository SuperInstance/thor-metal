// FP6 through the back door: E2M3 / E3M2 operands embedded bit-exactly in
// FP8-E4M3, multiplied by cuBLASLt FP8 tensor cores (sm_110a SASS).
//   - correctness vs exact CPU FP64 reference from the FP6 values
//   - throughput FP6-via-FP8 vs native FP8 (same kernel/descriptor)
// TN layout: D(M,N) = op(A)(M,K) * B(K,N), A stored col-major (K,M) ld=K
//            (row-major M,K activations), B stored col-major (K,N) ld=K
//            (row-major N,K weights). D col-major (M,N) ld=M.
#include "fp6_common.h"
#include <cublasLt.h>
#include <cublas_v2.h>
#include <cuda_fp8.h>
#include <cuda_fp16.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <chrono>
#include <string>
#include <vector>
#include <algorithm>
#include <fstream>
#include <random>
#include <omp.h>

#define CHECK_LT(x) do { cublasStatus_t s_ = (x); if (s_ != CUBLAS_STATUS_SUCCESS) { \
  std::fprintf(stderr, "cuBLASLt error %d at %s:%d\n", (int)s_, __FILE__, __LINE__); std::exit(1); } } while (0)

#define CHECK_CUDA(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
  std::fprintf(stderr, "CUDA error %d (%s) at %s:%d\n", (int)e_, cudaGetErrorString(e_), __FILE__, __LINE__); std::exit(1); } } while (0)

static double read_loadavg() {
  double a = 0, b = 0, c = 0;
  FILE* f = std::fopen("/proc/loadavg", "r");
  if (f) { if (std::fscanf(f, "%lf %lf %lf", &a, &b, &c) != 3) a = 0; std::fclose(f); }
  return a;
}

struct LtCtx {
  cublasLtHandle_t lt = nullptr;
  void* workspace = nullptr;
  size_t ws_size = 0;
  explicit LtCtx(size_t ws = 96ull << 20) : ws_size(ws) {
    CHECK_LT(cublasLtCreate(&lt));
    CHECK_CUDA(cudaMalloc(&workspace, ws_size));
    CHECK_CUDA(cudaMemset(workspace, 0, 4096));
  }
  ~LtCtx() { if (lt) cublasLtDestroy(lt); if (workspace) cudaFree(workspace); }
};

struct Fp8Gemm {
  cublasLtMatmulDesc_t op = nullptr;
  cublasLtMatrixLayout_t la = nullptr, lb = nullptr, lc = nullptr;
  cublasLtMatmulAlgo_t algo{};
  float* d_one = nullptr;
  int found = 0;
  const LtCtx* ctx = nullptr;
  int64_t M = 0, N = 0, K = 0;
  bool ok = false;

  bool init(LtCtx& c, int64_t M_, int64_t N_, int64_t K_, bool use_scale_ptr) {
    ctx = &c; M = M_; N = N_; K = K_;
    CHECK_LT(cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F));
    cublasOperation_t tA = CUBLAS_OP_T, tN = CUBLAS_OP_N;
    CHECK_LT(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSA, &tA, sizeof(tA)));
    CHECK_LT(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSB, &tN, sizeof(tN)));
    if (use_scale_ptr) {
      int32_t mode = (int32_t)CUBLASLT_MATMUL_MATRIX_SCALE_SCALAR_32F;
      float one = 1.0f;
      CHECK_CUDA(cudaMalloc(&d_one, 4));
      CHECK_CUDA(cudaMemcpy(d_one, &one, 4, cudaMemcpyHostToDevice));
      CHECK_LT(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &mode, sizeof(mode)));
      CHECK_LT(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &mode, sizeof(mode)));
      const void* p = d_one;
      CHECK_LT(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &p, sizeof(p)));
      CHECK_LT(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &p, sizeof(p)));
    }
    CHECK_LT(cublasLtMatrixLayoutCreate(&la, CUDA_R_8F_E4M3, (uint64_t)K, (uint64_t)M, (int64_t)K));
    CHECK_LT(cublasLtMatrixLayoutCreate(&lb, CUDA_R_8F_E4M3, (uint64_t)K, (uint64_t)N, (int64_t)K));
    CHECK_LT(cublasLtMatrixLayoutCreate(&lc, CUDA_R_16F, (uint64_t)M, (uint64_t)N, (int64_t)M));
    cublasLtMatmulPreference_t pref;
    CHECK_LT(cublasLtMatmulPreferenceCreate(&pref));
    size_t ws = c.ws_size;
    CHECK_LT(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof(ws)));
    cublasLtMatmulHeuristicResult_t res[8];
    int f = 0;
    cublasStatus_t st = cublasLtMatmulAlgoGetHeuristic(c.lt, op, la, lb, lc, lc, pref, 8, res, &f);
    cublasLtMatmulPreferenceDestroy(pref);
    if (st != CUBLAS_STATUS_SUCCESS || f == 0) {
      std::fprintf(stderr, "heuristic failed: status=%d found=%d\n", (int)st, f);
      return false;
    }
    found = f;
    algo = res[0].algo;
    ok = true;
    return true;
  }

  void exec(const void* A, const void* B, void* D) const {
    float alpha = 1.0f, beta = 0.0f;
    cublasStatus_t st = cublasLtMatmul(ctx->lt, op, &alpha, A, la, B, lb, &beta, D, lc, D, lc,
                                       &algo, ctx->workspace, ctx->ws_size, 0);
    if (st != CUBLAS_STATUS_SUCCESS) {
      std::fprintf(stderr, "cublasLtMatmul failed status=%d\n", (int)st);
      std::exit(1);
    }
  }

  ~Fp8Gemm() {
    if (op) cublasLtMatmulDescDestroy(op);
    if (la) cublasLtMatrixLayoutDestroy(la);
    if (lb) cublasLtMatrixLayoutDestroy(lb);
    if (lc) cublasLtMatrixLayoutDestroy(lc);
    if (d_one) cudaFree(d_one);
  }
};

static inline double halfraw_to_double(__half_raw h) {
  __half hh;
  std::memcpy(&hh, &h, sizeof(hh));
  return (double)__half2float(hh);
}

// Quantize floats onto the FP6 grid and embed each FP6 value into an E4M3 byte.
// Returns the exact FP6 values (float, exact because dyadic) in qv; asserts the
// E4M3 embedding is bit-exact for every element (max_embed_err must be 0).
static void quantize_embed(const std::vector<float>& x, int fmt,
                           std::vector<uint8_t>& e4, std::vector<float>& qv,
                           double* max_embed_err) {
  size_t n = x.size();
  e4.resize(n);
  qv.resize(n);
  double merr = 0.0;
  for (size_t i = 0; i < n; ++i) {
    int code = fp6::quantize_rne((double)x[i], fmt);
    double v = fp6::decode(code, fmt);
    qv[i] = (float)v;
    uint8_t b = (uint8_t)__nv_cvt_float_to_fp8((float)v, __NV_SATFINITE, __NV_E4M3);
    __half_raw hr = __nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t)b, __NV_E4M3);
    double back = halfraw_to_double(hr);
    double e = std::fabs(back - v);
    if (e > merr) merr = e;
    e4[i] = b;
  }
  if (max_embed_err) *max_embed_err = merr;
}

static void quantize_e4m3_native(const std::vector<float>& x, std::vector<uint8_t>& e4) {
  e4.resize(x.size());
  for (size_t i = 0; i < x.size(); ++i)
    e4[i] = (uint8_t)__nv_cvt_float_to_fp8(x[i], __NV_SATFINITE, __NV_E4M3);
}

// C(m,n) = sum_k A(m,k) * B(n,k); A is MxK row-major, B is NxK row-major.
static void cpu_gemm_fp64(const std::vector<float>& A, const std::vector<float>& B,
                          int64_t M, int64_t N, int64_t K, std::vector<double>& C) {
  C.assign((size_t)M * (size_t)N, 0.0);
  #pragma omp parallel for schedule(static)
  for (int64_t m = 0; m < M; ++m) {
    const float* a = &A[(size_t)m * (size_t)K];
    double* crow = &C[(size_t)m * (size_t)N];
    for (int64_t n = 0; n < N; ++n) {
      const float* b = &B[(size_t)n * (size_t)K];
      double s = 0.0;
      for (int64_t k = 0; k < K; ++k) s += (double)a[k] * (double)b[k];
      crow[n] = s;
    }
  }
}

struct ErrStats { double errRMS, errMax, refRMS, relRMS; };

static ErrStats compare_vs_ref(const std::vector<__half>& Dcol, int64_t M, int64_t N,
                               const std::vector<double>& ref) {
  long double se = 0.0, sr = 0.0;
  double emax = 0.0;
  long long cnt = (long long)M * (long long)N;
  for (int64_t m = 0; m < M; ++m) {
    for (int64_t n = 0; n < N; ++n) {
      double g = (double)__half2float(Dcol[(size_t)n * (size_t)M + (size_t)m]);
      double rr = ref[(size_t)m * (size_t)N + (size_t)n];
      double e = g - rr;
      se += (long double)e * e;
      sr += (long double)rr * rr;
      if (std::fabs(e) > emax) emax = std::fabs(e);
    }
  }
  ErrStats s;
  s.errRMS = (double)std::sqrt(se / (long double)cnt);
  s.errMax = emax;
  s.refRMS = (double)std::sqrt(sr / (long double)cnt);
  s.relRMS = s.refRMS > 0 ? s.errRMS / s.refRMS : 0.0;
  return s;
}

static void gen_uniform(std::vector<float>& v, size_t n, double lo, double hi, uint64_t seed) {
  std::mt19937_64 rng(seed);
  std::uniform_real_distribution<double> d(lo, hi);
  v.resize(n);
  for (size_t i = 0; i < n; ++i) v[i] = (float)d(rng);
}

static std::vector<float> load_f32(const char* path) {
  std::vector<float> v;
  FILE* f = std::fopen(path, "rb");
  if (!f) return v;
  std::fseek(f, 0, SEEK_END);
  long sz = std::ftell(f);
  std::fseek(f, 0, SEEK_SET);
  v.resize((size_t)sz / 4);
  size_t got = std::fread(v.data(), 4, v.size(), f);
  std::fclose(f);
  v.resize(got);
  return v;
}

struct CorrCase {
  const char* name;
  int64_t M, N, K;
  int data_id;   // 0 = U(-1,1), 1 = U(-16,16), 2 = real normalized weights
  bool scale_ptr;
};

static double median(std::vector<double> v) {
  if (v.empty()) return 0.0;
  std::sort(v.begin(), v.end());
  size_t n = v.size();
  return (n & 1) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

int main(int argc, char** argv) {
  std::string cmd = argc > 1 ? argv[1] : "all";
  int dev = 0;
  cudaDeviceProp prop;
  CHECK_CUDA(cudaGetDevice(&dev));
  CHECK_CUDA(cudaGetDeviceProperties(&prop, dev));
  size_t ltver = cublasLtGetVersion();
  printf("# device=%s cc=%d.%d SMs=%d cublasLt=%zu omp_threads=%d load=%.2f\n",
         prop.name, prop.major, prop.minor, prop.multiProcessorCount, ltver,
         omp_get_max_threads(), read_loadavg());

  LtCtx ctx;

  if (cmd == "all" || cmd == "correct") {
    std::vector<float> real;
    if (argc > 2) real = load_f32(argv[2]);
    else real = load_f32("weights/dory2_l26_v_proj_bf16.f32");
    double real_absmax = 0.0;
    if (!real.empty()) {
      for (float v : real) real_absmax = std::max(real_absmax, (double)std::fabs((double)v));
      for (float& v : real) v = (float)((double)v / real_absmax);
      printf("# real weights: n=%zu normalized by absmax=%.9g\n", real.size(), real_absmax);
    }

    FILE* csv = std::fopen("gemm_results.csv", "w");
    if (csv) std::fprintf(csv, "case,fmt,M,N,K,errRMS,errMax,refRMS,relErrRMS,errRMS_vs_orig,errMax_vs_orig,refRMS_orig,relErrRMS_vs_orig,load\n");

    std::vector<CorrCase> cases = {
      {"synth_U1_256x512x2048", 256, 512, 2048, 0, true},
      {"synth_U1_256x1024x4096", 256, 1024, 4096, 0, true},
      {"synth_U16_256x512x512", 256, 512, 512, 1, true},
      {"real_vproj_L26_M128", 128, 1024, 3072, 2, true},
      {"real_vproj_L26_M128_alpha_only", 128, 1024, 3072, 2, false},
    };

    for (const auto& cc : cases) {
      if (cc.data_id == 2 && real.empty()) { printf("# skip %s (no real tensor)\n", cc.name); continue; }
      int64_t M = cc.M, N = cc.N, K = cc.K;
      std::vector<float> Aorig, Borig;
      if (cc.data_id == 2) {
        if ((int64_t)real.size() != N * K) { printf("# skip %s (real tensor size %zu != %ld)\n", cc.name, real.size(), (long)(N*K)); continue; }
        Borig = real;
        gen_uniform(Aorig, (size_t)M * (size_t)K, -1.0, 1.0, 0xA11CEULL + (uint64_t)M);
      } else {
        double lo = cc.data_id == 0 ? -1.0 : -16.0;
        gen_uniform(Aorig, (size_t)M * (size_t)K, lo, -lo, 0x1234ULL + (uint64_t)M + (uint64_t)K);
        gen_uniform(Borig, (size_t)N * (size_t)K, lo, -lo, 0x5678ULL + (uint64_t)N + (uint64_t)K);
      }
      std::vector<double> ref_orig;
      cpu_gemm_fp64(Aorig, Borig, M, N, K, ref_orig);

      for (int fmt = 0; fmt < 2; ++fmt) {
        std::vector<uint8_t> eA, eB;
        std::vector<float> qA, qB;
        double merrA = 0, merrB = 0;
        quantize_embed(Aorig, fmt, eA, qA, &merrA);
        quantize_embed(Borig, fmt, eB, qB, &merrB);
        if (merrA != 0.0 || merrB != 0.0) {
          printf("RESULT gemm fmt=%s case=%s EMBED_NOT_EXACT merrA=%.3g merrB=%.3g\n",
                 fp6::spec(fmt).name, cc.name, merrA, merrB);
          continue;
        }
        uint8_t *dA, *dB;
        __half* dD;
        CHECK_CUDA(cudaMalloc(&dA, eA.size()));
        CHECK_CUDA(cudaMalloc(&dB, eB.size()));
        CHECK_CUDA(cudaMalloc(&dD, (size_t)M * (size_t)N * sizeof(__half)));
        CHECK_CUDA(cudaMemcpy(dA, eA.data(), eA.size(), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dB, eB.data(), eB.size(), cudaMemcpyHostToDevice));
        Fp8Gemm g;
        if (!g.init(ctx, M, N, K, cc.scale_ptr)) {
          printf("RESULT gemm fmt=%s case=%s NO_ALGO\n", fp6::spec(fmt).name, cc.name);
          cudaFree(dA); cudaFree(dB); cudaFree(dD);
          continue;
        }
        g.exec(dA, dB, dD);
        CHECK_CUDA(cudaDeviceSynchronize());
        std::vector<__half> hD((size_t)M * (size_t)N);
        CHECK_CUDA(cudaMemcpy(hD.data(), dD, hD.size() * sizeof(__half), cudaMemcpyDeviceToHost));

        std::vector<double> ref_q;
        cpu_gemm_fp64(qA, qB, M, N, K, ref_q);
        ErrStats eq = compare_vs_ref(hD, M, N, ref_q);
        ErrStats eo = compare_vs_ref(hD, M, N, ref_orig);
        double load = read_loadavg();
        printf("RESULT gemm fmt=%-4s case=%-32s M=%-4ld N=%-5ld K=%-5ld algos=%d "
               "errRMS=%.4e errMax=%.4e refRMS=%.4e relErrRMS=%.4e "
               "errRMS_vs_orig=%.4e errMax_vs_orig=%.4e relErrRMS_vs_orig=%.4e load=%.2f\n",
               fp6::spec(fmt).name, cc.name, (long)M, (long)N, (long)K, g.found,
               eq.errRMS, eq.errMax, eq.refRMS, eq.relRMS,
               eo.errRMS, eo.errMax, eo.relRMS, load);
        if (csv) {
          std::fprintf(csv, "%s,%s,%ld,%ld,%ld,%.6e,%.6e,%.6e,%.6e,%.6e,%.6e,%.6e,%.6e,%.2f\n",
                       cc.name, fp6::spec(fmt).name, (long)M, (long)N, (long)K,
                       eq.errRMS, eq.errMax, eq.refRMS, eq.relRMS,
                       eo.errRMS, eo.errMax, eo.refRMS, eo.relRMS, load);
        }
        cudaFree(dA); cudaFree(dB); cudaFree(dD);
      }
    }
    if (csv) std::fclose(csv);
  }

  if (cmd == "all" || cmd == "bench") {
    struct Shape { int64_t M, N, K; };
    std::vector<Shape> shapes = {{2048, 2048, 2048}, {4096, 4096, 4096}};
    FILE* bcsv = std::fopen("throughput.csv", "w");
    if (bcsv) std::fprintf(bcsv, "shape,mode,ms_median,tflops,ms_min,ms_max,load\n");
    const char* modes[4] = {"fp6_e2m3_via_fp8", "fp6_e3m2_via_fp8", "fp8_native", "fp8_native_dup_control"};
    for (const auto& sh : shapes) {
      int64_t M = sh.M, N = sh.N, K = sh.K;
      // one deterministic dataset; three different byte encodings of it
      std::vector<float> Aorig, Borig;
      gen_uniform(Aorig, (size_t)M * (size_t)K, -1.0, 1.0, 0xBEEFULL + K);
      gen_uniform(Borig, (size_t)N * (size_t)K, -1.0, 1.0, 0xCAFEULL + K);
      std::vector<uint8_t> bytesA[4], bytesB[4];
      std::vector<float> qv;
      double me = 0;
      quantize_embed(Aorig, 0, bytesA[0], qv, &me); quantize_embed(Borig, 0, bytesB[0], qv, &me);
      quantize_embed(Aorig, 1, bytesA[1], qv, &me); quantize_embed(Borig, 1, bytesB[1], qv, &me);
      quantize_e4m3_native(Aorig, bytesA[2]); quantize_e4m3_native(Borig, bytesB[2]);
      bytesA[3] = bytesA[2]; bytesB[3] = bytesB[2]; // null control: identical native FP8 bytes

      uint8_t *dA[4], *dB[4];
      __half* dD;
      for (int m = 0; m < 4; ++m) {
        CHECK_CUDA(cudaMalloc(&dA[m], bytesA[m].size()));
        CHECK_CUDA(cudaMalloc(&dB[m], bytesB[m].size()));
        CHECK_CUDA(cudaMemcpy(dA[m], bytesA[m].data(), bytesA[m].size(), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dB[m], bytesB[m].data(), bytesB[m].size(), cudaMemcpyHostToDevice));
      }
      CHECK_CUDA(cudaMalloc(&dD, (size_t)M * (size_t)N * sizeof(__half)));

      Fp8Gemm g;
      if (!g.init(ctx, M, N, K, true)) {
        printf("RESULT bench M=%ld N=%ld K=%ld NO_ALGO\n", (long)M, (long)N, (long)K);
        for (int m = 0; m < 4; ++m) { cudaFree(dA[m]); cudaFree(dB[m]); }
        cudaFree(dD);
        continue;
      }
      printf("# bench M=%ld N=%ld K=%ld algos=%d ws=%zu bytesA=%zu bytesB=%zu D_bytes=%zu (one Fp8Gemm object reused for all 4 modes)\n",
             (long)M, (long)N, (long)K, g.found, ctx.ws_size, bytesA[0].size(), bytesB[0].size(),
             (size_t)M * (size_t)N * sizeof(__half));

      // confirm the two scale paths (alpha-only vs scalar-1.0 pointer) agree bit-for-bit
      if (M == 2048) {
        Fp8Gemm g2;
        g2.init(ctx, M, N, K, false);
        std::vector<__half> h1((size_t)M * (size_t)N), h2((size_t)M * (size_t)N);
        g.exec(dA[1], dB[1], dD); CHECK_CUDA(cudaDeviceSynchronize());
        CHECK_CUDA(cudaMemcpy(h1.data(), dD, h1.size() * sizeof(__half), cudaMemcpyDeviceToHost));
        g2.exec(dA[1], dB[1], dD); CHECK_CUDA(cudaDeviceSynchronize());
        CHECK_CUDA(cudaMemcpy(h2.data(), dD, h2.size() * sizeof(__half), cudaMemcpyDeviceToHost));
        size_t diffs = 0;
        for (size_t i = 0; i < h1.size(); ++i) {
          uint16_t a, b;
          std::memcpy(&a, &h1[i], 2); std::memcpy(&b, &h2[i], 2);
          if (a != b) diffs++;
        }
        printf("RESULT scale_path_check M=%ld N=%ld K=%ld scalar1.0_vs_alpha_only_bit_diffs=%zu / %zu\n",
               (long)M, (long)N, (long)K, diffs, h1.size());
      }

      const int ROUNDS = 15, ITERS = 8;
      std::vector<double> ms[4];
      std::vector<double> ratio_e2, ratio_e3, ratio_ctl;
      for (int r = 0; r < ROUNDS; ++r) {
        int order[4] = {0, 1, 2, 3};
        int shift = r % 4;
        int sz[4] = {order[(0 + shift) % 4], order[(1 + shift) % 4], order[(2 + shift) % 4], order[(3 + shift) % 4]};
        double round_ms[4] = {0, 0, 0, 0};
        for (int oi = 0; oi < 4; ++oi) {
          int m = sz[oi];
          // short warm burst (~150 ms) of the exact same call
          auto wt = std::chrono::steady_clock::now() + std::chrono::milliseconds(150);
          while (std::chrono::steady_clock::now() < wt) g.exec(dA[m], dB[m], dD);
          CHECK_CUDA(cudaDeviceSynchronize());
          cudaEvent_t e0, e1;
          cudaEventCreate(&e0); cudaEventCreate(&e1);
          cudaEventRecord(e0);
          for (int i = 0; i < ITERS; ++i) g.exec(dA[m], dB[m], dD);
          cudaEventRecord(e1);
          CHECK_CUDA(cudaEventSynchronize(e1));
          float el = 0;
          cudaEventElapsedTime(&el, e0, e1);
          cudaEventDestroy(e0); cudaEventDestroy(e1);
          round_ms[m] = (double)el / (double)ITERS;
          ms[m].push_back(round_ms[m]);
        }
        ratio_e2.push_back(round_ms[0] / round_ms[2]);
        ratio_e3.push_back(round_ms[1] / round_ms[2]);
        ratio_ctl.push_back(round_ms[3] / round_ms[2]);
      }
      double flops = 2.0 * (double)M * (double)N * (double)K;
      double load = read_loadavg();
      for (int m = 0; m < 4; ++m) {
        double med = median(ms[m]);
        double mn = *std::min_element(ms[m].begin(), ms[m].end());
        double mx = *std::max_element(ms[m].begin(), ms[m].end());
        double tf = flops / (med * 1e-3) / 1e12;
        printf("RESULT bench M=%ld N=%ld K=%ld mode=%-18s ms_median=%.5f tflops=%.1f ms_min=%.5f ms_max=%.5f load=%.2f\n",
               (long)M, (long)N, (long)K, modes[m], med, tf, mn, mx, load);
        if (bcsv) std::fprintf(bcsv, "%ldx%ldx%ld,%s,%.6f,%.2f,%.6f,%.6f,%.2f\n",
                               (long)M, (long)N, (long)K, modes[m], med, tf, mn, mx, load);
      }
      {
        double e2min = *std::min_element(ratio_e2.begin(), ratio_e2.end());
        double e2max = *std::max_element(ratio_e2.begin(), ratio_e2.end());
        double e3min = *std::min_element(ratio_e3.begin(), ratio_e3.end());
        double e3max = *std::max_element(ratio_e3.begin(), ratio_e3.end());
        double cmin = *std::min_element(ratio_ctl.begin(), ratio_ctl.end());
        double cmax = *std::max_element(ratio_ctl.begin(), ratio_ctl.end());
        printf("RESULT bench_ratio M=%ld N=%ld K=%ld e2m3_via_fp8_over_fp8_native_median=%.4f [min=%.4f max=%.4f] e3m2_via_fp8_over_fp8_native_median=%.4f [min=%.4f max=%.4f] NULL_CONTROL_dup_native_over_native_median=%.4f [min=%.4f max=%.4f] (15 interleaved rounds) load=%.2f\n",
               (long)M, (long)N, (long)K, median(ratio_e2), e2min, e2max, median(ratio_e3), e3min, e3max,
               median(ratio_ctl), cmin, cmax, load);
      }
      for (int m = 0; m < 4; ++m) { cudaFree(dA[m]); cudaFree(dB[m]); }
      cudaFree(dD);
    }
    if (bcsv) std::fclose(bcsv);
  }


  if (cmd == "entropy") {
    // Control experiment at 4096^3: is the embedded-vs-native timing gap a
    // data-content (entropy/power) effect or a buffer-slot artifact?
    int64_t M = 4096, N = 4096, K = 4096;
    std::vector<float> Aorig, Borig;
    gen_uniform(Aorig, (size_t)M * (size_t)K, -1.0, 1.0, 0xBEEFULL + K);
    gen_uniform(Borig, (size_t)N * (size_t)K, -1.0, 1.0, 0xCAFEULL + K);
    std::vector<uint8_t> embA, embB, natA, natB, conA, conB;
    std::vector<float> qv; double me = 0;
    quantize_embed(Aorig, 0, embA, qv, &me); quantize_embed(Borig, 0, embB, qv, &me);
    quantize_e4m3_native(Aorig, natA); quantize_e4m3_native(Borig, natB);
    conA.assign(Aorig.size(), 0x38); conB.assign(Borig.size(), 0x38); // E4M3 0x38 = 1.0
    const char* names[4] = {"fp6_e2m3_embedded", "fp8_native_U1", "fp8_native_const_1.0", "fp8_native_U1_dup"};
    // two content-to-slot assignments; slots 0 and 1 swap their content in phase 1
    std::vector<uint8_t>* contentA[2][4] = {{&embA, &natA, &conA, &natA}, {&natA, &embA, &conA, &natA}};
    std::vector<uint8_t>* contentB[2][4] = {{&embB, &natB, &conB, &natB}, {&natB, &embB, &conB, &natB}};
    uint8_t *dA[4], *dB[4]; __half* dD;
    for (int m = 0; m < 4; ++m) {
      CHECK_CUDA(cudaMalloc(&dA[m], embA.size()));
      CHECK_CUDA(cudaMalloc(&dB[m], embB.size()));
    }
    CHECK_CUDA(cudaMalloc(&dD, (size_t)M * (size_t)N * sizeof(__half)));
    Fp8Gemm g;
    g.init(ctx, M, N, K, true);
    for (int phase = 0; phase < 2; ++phase) {
      for (int m = 0; m < 4; ++m) {
        CHECK_CUDA(cudaMemcpy(dA[m], contentA[phase][m]->data(), embA.size(), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dB[m], contentB[phase][m]->data(), embB.size(), cudaMemcpyHostToDevice));
      }
      const int ROUNDS = 21, ITERS = 16;
      double ms[4][ROUNDS];
      for (int r = 0; r < ROUNDS; ++r) {
        int shift = r % 4;
        for (int oi = 0; oi < 4; ++oi) {
          int m = (oi + shift) % 4;
          auto wt = std::chrono::steady_clock::now() + std::chrono::milliseconds(100);
          while (std::chrono::steady_clock::now() < wt) g.exec(dA[m], dB[m], dD);
          CHECK_CUDA(cudaDeviceSynchronize());
          cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
          cudaEventRecord(e0);
          for (int i = 0; i < ITERS; ++i) g.exec(dA[m], dB[m], dD);
          cudaEventRecord(e1); CHECK_CUDA(cudaEventSynchronize(e1));
          float el = 0; cudaEventElapsedTime(&el, e0, e1);
          cudaEventDestroy(e0); cudaEventDestroy(e1);
          ms[m][r] = (double)el / (double)ITERS;
        }
      }
      double flops = 2.0 * (double)M * (double)N * (double)K;
      double load = read_loadavg();
      double med[4];
      for (int m = 0; m < 4; ++m) {
        std::vector<double> v(ms[m], ms[m] + ROUNDS);
        med[m] = median(v);
        double mn = *std::min_element(v.begin(), v.end());
        double mx = *std::max_element(v.begin(), v.end());
        printf("RESULT entropy phase=%d slot=%d name=%-22s ms_median=%.5f tflops=%.1f ms_min=%.5f ms_max=%.5f load=%.2f\n",
               phase, m, names[m], med[m], flops / (med[m] * 1e-3) / 1e12, mn, mx, load);
      }
      printf("RESULT entropy_ratio phase=%d embedded_over_native_U1=%.4f const_over_native_U1=%.4f dup_over_native_U1=%.4f\n",
             phase, med[0] / med[1], med[2] / med[1], med[3] / med[1]);
    }
    for (int m = 0; m < 4; ++m) { cudaFree(dA[m]); cudaFree(dB[m]); }
    cudaFree(dD);
  }

  printf("FP6_GEMM_DONE\n");
  return 0;
}
