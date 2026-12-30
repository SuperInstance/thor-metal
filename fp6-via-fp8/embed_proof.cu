// Embedding proof: every finite FP6-E2M3 / FP6-E3M2 value is EXACTLY
// representable in FP8-E4M3, and the E4M3->FP6 round-trip is code-identical.
// Also cross-checks our derived decoder against NVIDIA's cuda_fp6.h intrinsics,
// and our RNE quantizer against __nv_cvt_float_to_fp6 on random inputs.
#include "fp6_common.h"
#include <cuda_fp6.h>
#include <cuda_fp8.h>
#include <cuda_fp16.h>
#include <cstdio>
#include <cstring>
#include <cmath>
#include <vector>
#include <string>
#include <random>

static inline double halfraw_to_double(__half_raw h) {
  __half hh;
  std::memcpy(&hh, &h, sizeof(hh));
  return (double)__half2float(hh);
}
static inline double fp8_decode_d(uint8_t b) {
  __half_raw h = __nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t)b, __NV_E4M3);
  return halfraw_to_double(h);
}
static inline uint8_t fp8_encode_d(double v) {
  return (uint8_t)__nv_cvt_float_to_fp8((float)v, __NV_SATFINITE, __NV_E4M3);
}
static inline double fp6_nv_decode(int code, __nv_fp6_interpretation_t interp) {
  __half_raw h = __nv_cvt_fp6_to_halfraw((__nv_fp6_storage_t)(code & 0x3F), interp);
  return halfraw_to_double(h);
}

int main(int argc, char** argv) {
  const char* csv_path = argc > 1 ? argv[1] : "embed_proof.csv";
  FILE* csv = std::fopen(csv_path, "w");
  if (!csv) { std::fprintf(stderr, "cannot open %s\n", csv_path); return 1; }
  std::fprintf(csv, "fmt,code,hex,sign,exp,mant,value_fp6,e4m3_hex,e4m3_value,roundtrip_code,nv_decode_agree,exact_embed,exact_roundtrip,exact_finite\n");

  int total_fail = 0;
  int summary_exact[2] = {0, 0}, summary_nv[2] = {0, 0}, summary_rt[2] = {0, 0};
  double summary_min[2] = {1e9, 1e9}, summary_max[2] = {-1e9, -1e9};
  int summary_distinct[2] = {0, 0};

  for (int fmt = 0; fmt < 2; ++fmt) {
    fp6::Spec s = fp6::spec(fmt);
    __nv_fp6_interpretation_t interp = (fmt == 0) ? __NV_E2M3 : __NV_E3M2;
    bool seen[64] = {false};
    double prev_mag = -1.0;
    int distinct_pos = 0;
    printf("# EMBED PROOF fmt=%s ebits=%d mbits=%d bias=%d maxnorm=%.4f minnorm=%.4f mindenorm=%.4f\n",
           s.name, s.ebits, s.mbits, s.bias, s.maxnorm, s.minnorm, s.mindenorm);
    for (int code = 0; code < 64; ++code) {
      double v_ours = fp6::decode(code, fmt);
      double v_nv = fp6_nv_decode(code, interp);
      bool nv_agree = (v_ours == v_nv) && (std::signbit(v_ours) == std::signbit(v_nv));

      uint8_t e4 = fp8_encode_d(v_ours);
      double v_back = fp8_decode_d(e4);
      bool exact_embed = (v_back == v_ours) && (std::signbit(v_back) == std::signbit(v_ours));

      int rt_code = (int)__nv_cvt_float_to_fp6((float)v_back, interp, cudaRoundNearest) & 0x3F;
      int rt_ours = fp6::encode_exact(v_back, fmt);
      bool exact_rt = (rt_code == code) && (rt_ours == code);

      int sign = (code >> 5) & 1;
      int expf = (code >> s.mbits) & ((1 << s.ebits) - 1);
      int mant = code & ((1 << s.mbits) - 1);
      bool finite = std::isfinite(v_ours);

      if (!nv_agree) total_fail++;
      if (!exact_embed) total_fail++;
      if (!exact_rt) total_fail++;
      if (!finite) total_fail++;

      if (nv_agree) summary_nv[fmt]++;
      if (exact_embed) summary_exact[fmt]++;
      if (exact_rt) summary_rt[fmt]++;
      if (v_ours < summary_min[fmt]) summary_min[fmt] = v_ours;
      if (v_ours > summary_max[fmt]) summary_max[fmt] = v_ours;
      double av = std::fabs(v_ours);
      if (av > 0 && code < 32 && av != prev_mag) { distinct_pos++; prev_mag = av; }

      std::fprintf(csv, "%s,%d,0x%02x,%d,%d,%d,%.9g,0x%02x,%.9g,%d,%d,%d,%d,%d\n",
                   s.name, code, code, sign, expf, mant, v_ours, e4, v_back,
                   rt_code, (int)nv_agree, (int)exact_embed, (int)exact_rt, (int)finite);
      if (code < 32 || (code & 31) == 0 || !exact_embed || !nv_agree || !exact_rt) {
        printf("  %s code=0x%02x sign=%d exp=%d mant=%d v=%14.8g e4m3=0x%02x back=%14.8g rt=0x%02x nv=%d embed=%d rt_ok=%d\n",
               s.name, code, sign, expf, mant, v_ours, e4, v_back, rt_code,
               (int)nv_agree, (int)exact_embed, (int)exact_rt);
      }
    }
    summary_distinct[fmt] = distinct_pos;
    printf("EMBED_RESULT fmt=%s codes=64 nonzero_positive_magnitudes=%d distinct_magnitudes_incl_zero=%d min=%.6g max=%.6g nv_decode_agree=%d exact_embed=%d exact_roundtrip=%d failures=%d\n",
           s.name, distinct_pos, distinct_pos + 1, summary_min[fmt], summary_max[fmt],
           summary_nv[fmt], summary_exact[fmt], summary_rt[fmt],
           64 - summary_nv[fmt] + 64 - summary_exact[fmt] + 64 - summary_rt[fmt]);
  }
  std::fclose(csv);

  // Cross-check our RNE quantizer against NVIDIA's __nv_cvt_float_to_fp6.
  std::mt19937_64 rng(20261229ull);
  std::uniform_real_distribution<double> ulin(-40.0, 40.0);
  int q_mismatch[2] = {0, 0}, q_tested = 0;
  for (int i = 0; i < 2000000; ++i) {
    float xf;
    if (i % 3 == 0) {
      xf = (float)ulin(rng);
    } else if (i % 3 == 1) {
      // log-uniform magnitude across the denormal/normal/overflow range
      double e = -6.0 + 12.0 * ((double)(rng() % 1000000) / 1000000.0);
      double m = std::pow(10.0, e);
      xf = (float)((rng() & 1) ? m : -m);
    } else {
      xf = (float)((double)((long long)(rng() % 2000001) - 1000000) / 65536.0);
    }
    for (int fmt = 0; fmt < 2; ++fmt) {
      __nv_fp6_interpretation_t interp = (fmt == 0) ? __NV_E2M3 : __NV_E3M2;
      int c_nv = (int)__nv_cvt_float_to_fp6(xf, interp, cudaRoundNearest) & 0x3F;
      int c_ours = fp6::quantize_rne((double)xf, fmt);
      if (c_nv != c_ours) {
        if (q_mismatch[fmt] < 5)
          printf("  Q_MISMATCH fmt=%s x=%.9g nv=0x%02x ours=0x%02x\n", fp6::spec(fmt).name, xf, c_nv, c_ours);
        q_mismatch[fmt]++;
      }
    }
    q_tested++;
  }
  printf("QUANT_CHECK samples=%d fmt=E2M3 mismatches=%d fmt=E3M2 mismatches=%d\n",
         q_tested, q_mismatch[0], q_mismatch[1]);

  int all_ok = (total_fail == 0 && q_mismatch[0] == 0 && q_mismatch[1] == 0);
  printf("EMBED_VERDICT %s total_failures=%d\n", all_ok ? "EXACT" : "FAILED", total_fail);
  return all_ok ? 0 : 2;
}
