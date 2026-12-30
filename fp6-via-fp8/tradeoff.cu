// E2M3 vs E3M2 quantization trade-off: range vs precision, measured on the
// same data. No GPU needed (host code, compiled with nvcc for consistency).
// Inputs: synthetic distributions + an optional real BF16 tensor dumped as f32.
#include "fp6_common.h"
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <string>
#include <random>
#include <algorithm>

struct Stats {
  double abs_rms, rms_x, rel_rms;
  double abs_max, max_x, rel_max;
  double sat_frac, zero_frac;
  double min_x, max_x_val;
  long long n;
};

static Stats quant_stats(const std::vector<float>& x, int fmt) {
  fp6::Spec s = fp6::spec(fmt);
  long double se = 0, sx = 0, mx = 0, mxe = 0;
  long long sat = 0, zeroed = 0, nonzero = 0;
  double minv = 1e30, maxv = -1e30;
  for (float xf : x) {
    double v = (double)xf;
    double q = fp6::quantize_value(v, fmt);
    double e = q - v;
    se += (long double)e * e;
    sx += (long double)v * v;
    if (std::fabs(e) > mx) mx = std::fabs(e);
    if (std::fabs(v) > mxe) mxe = std::fabs(v);
    if (std::fabs(v) > s.maxnorm) sat++;
    if (v != 0.0) { nonzero++; if (q == 0.0) zeroed++; }
    if (v < minv) minv = v;
    if (v > maxv) maxv = v;
  }
  Stats r;
  long long n = (long long)x.size();
  r.n = n;
  r.abs_rms = (double)std::sqrt(se / (long double)n);
  r.rms_x = (double)std::sqrt(sx / (long double)n);
  r.rel_rms = r.rms_x > 0 ? r.abs_rms / r.rms_x : 0.0;
  r.abs_max = (double)mx;
  r.max_x = (double)mxe;
  r.rel_max = mxe > 0 ? (double)mx / (double)mxe : 0.0;
  r.sat_frac = (double)sat / (double)n;
  r.zero_frac = nonzero > 0 ? (double)zeroed / (double)nonzero : 0.0;
  r.min_x = minv;
  r.max_x_val = maxv;
  return r;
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

int main(int argc, char** argv) {
  const char* real_path = argc > 1 ? argv[1] : "weights/dory2_l26_v_proj_bf16.f32";
  FILE* csv = std::fopen("tradeoff.csv", "w");
  if (!csv) { std::fprintf(stderr, "cannot open tradeoff.csv\n"); return 1; }
  std::fprintf(csv, "dataset,fmt,n,abs_rms,rel_rms,abs_max,rel_max,sat_frac,zero_frac,data_rms,data_absmax\n");

  std::vector<std::pair<std::string, std::vector<float>>> sets;
  {
    std::mt19937_64 rng(1234u);
    const size_t N = 1000000;
    std::uniform_real_distribution<double> u1(-1.0, 1.0);
    std::normal_distribution<double> g1(0.0, 1.0);
    auto gen = [&](const char* name, auto dist, double scale) {
      std::vector<float> v(N);
      for (size_t i = 0; i < N; ++i) v[i] = (float)(dist(rng) * scale);
      sets.emplace_back(name, std::move(v));
    };
    gen("uniform_-1_1", u1, 1.0);
    gen("uniform_-8_8", u1, 8.0);
    gen("uniform_-32_32", u1, 32.0);
    gen("gauss_0_1", g1, 1.0);
    gen("gauss_0_8", g1, 8.0);
  }
  std::vector<float> real = load_f32(real_path);
  if (real.empty()) {
    std::fprintf(stderr, "WARN: could not read real tensor %s\n", real_path);
  } else {
    double amax = 0, rms = 0;
    for (float v : real) { amax = std::max(amax, (double)std::fabs((double)v)); rms += (double)v * (double)v; }
    rms = std::sqrt(rms / (double)real.size());
    printf("# real tensor %s n=%zu absmax=%.9g rms=%.9g\n", real_path, real.size(), amax, rms);
    sets.emplace_back("real_vproj_L26_raw", real);
    std::vector<float> norm(real.size());
    for (size_t i = 0; i < real.size(); ++i) norm[i] = (float)((double)real[i] / amax);
    sets.emplace_back("real_vproj_L26_norm_absmax", std::move(norm));
  }

  printf("# E2M3 vs E3M2 quantization error (same data, scale 1.0 grid domain; RNE, saturating)\n");
  printf("%-28s %-5s %12s %10s %12s %10s %9s %9s\n",
         "dataset", "fmt", "abs_rms", "rel_rms", "abs_max", "rel_max", "sat_frac", "zero_frac");
  double rel_rms_tab[64][2];
  int nsets = 0;
  for (auto& kv : sets) {
    for (int fmt = 0; fmt < 2; ++fmt) {
      Stats s = quant_stats(kv.second, fmt);
      rel_rms_tab[nsets][fmt] = s.rel_rms;
      std::fprintf(csv, "%s,%s,%lld,%.9g,%.9g,%.9g,%.9g,%.9g,%.9g,%.9g,%.9g\n",
                   kv.first.c_str(), fp6::spec(fmt).name, s.n, s.abs_rms, s.rel_rms,
                   s.abs_max, s.rel_max, s.sat_frac, s.zero_frac, s.rms_x, s.max_x);
      printf("%-28s %-5s %12.5g %10.6f %12.5g %10.6f %9.6f %9.6f\n",
             kv.first.c_str(), fp6::spec(fmt).name, s.abs_rms, s.rel_rms,
             s.abs_max, s.rel_max, s.sat_frac, s.zero_frac);
    }
    printf("  -> E2M3/E3M2 rel_rms ratio = %.4f (E2M3 more precise when < 1)\n",
           rel_rms_tab[nsets][0] / rel_rms_tab[nsets][1]);
    nsets++;
  }
  std::fclose(csv);

  // Scale sweep on the normalized real tensor: push the same data out of E2M3's
  // range (7.5) toward E3M2's (28) to locate the range/precision crossover.
  if (!real.empty()) {
    double amax = 0;
    for (float v : real) amax = std::max(amax, (double)std::fabs((double)v));
    FILE* sw = std::fopen("tradeoff_scale_sweep.csv", "w");
    if (sw) {
      std::fprintf(sw, "scale,fmt,rel_rms,abs_max,rel_max,sat_frac\n");
      printf("# SCALE SWEEP on real_vproj_L26 normalized by absmax=%.9g, multiplied by scale\n", amax);
      printf("%-8s %-5s %10s %12s %9s %9s\n", "scale", "fmt", "rel_rms", "abs_max", "rel_max", "sat_frac");
      double factors[] = {1, 2, 4, 6, 8, 12, 16, 24, 32, 48, 64};
      for (double f : factors) {
        std::vector<float> scaled(real.size());
        for (size_t i = 0; i < real.size(); ++i) scaled[i] = (float)((double)real[i] / amax * f);
        for (int fmt = 0; fmt < 2; ++fmt) {
          Stats s = quant_stats(scaled, fmt);
          std::fprintf(sw, "%.0f,%s,%.9g,%.9g,%.9g,%.9g\n", f, fp6::spec(fmt).name, s.rel_rms, s.abs_max, s.rel_max, s.sat_frac);
          printf("%-8.0f %-5s %10.6f %12.6g %9.6f %9.6f\n", f, fp6::spec(fmt).name, s.rel_rms, s.abs_max, s.rel_max, s.sat_frac);
        }
      }
      std::fclose(sw);
    }
  }
  printf("TRADEOFF_DONE\n");
  return 0;
}
