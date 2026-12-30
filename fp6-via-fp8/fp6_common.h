#pragma once
// FP6 (E2M3 / E3M2) format definition and exact grid helpers.
// Bit layout per CUDA 13.5 cuda_fp6.h / cuda_fp6.hpp:
//   bits: [5] sign, [4 .. mbits] exponent, [mbits-1 .. 0] mantissa
//   E2M3: ebits=2 mbits=3 bias=1, maxnorm=7.5, min normal 1.0, min denorm 0.125
//   E3M2: ebits=3 mbits=2 bias=3, maxnorm=28,  min normal 0.25, min denorm 0.0625
// All 64 codes of both formats are finite (no Inf / NaN).
#include <cstdint>
#include <cmath>
#include <cstdio>

namespace fp6 {

struct Spec {
  const char* name;
  int ebits, mbits, bias, exp_max;
  double maxnorm;
  double minnorm;
  double mindenorm;
};

inline Spec spec(int fmt) {
  if (fmt == 0) return {"E2M3", 2, 3, 1, 3, 7.5, 1.0, 0.125};
  return {"E3M2", 3, 2, 3, 7, 28.0, 0.25, 0.0625};
}

// Decode a 6-bit FP6 code to a double, exactly (all format values are dyadic).
inline double decode(int code, int fmt) {
  Spec s = spec(fmt);
  int sign = (code >> 5) & 1;
  int expf = (code >> s.mbits) & ((1 << s.ebits) - 1);
  int mant = code & ((1 << s.mbits) - 1);
  double v;
  if (expf == 0) {
    v = (double)mant / (double)(1 << s.mbits) * std::ldexp(1.0, 1 - s.bias);
  } else {
    v = (1.0 + (double)mant / (double)(1 << s.mbits)) * std::ldexp(1.0, expf - s.bias);
  }
  return sign ? -v : v;
}

// Round-to-nearest-even quantization onto the FP6 grid, saturating at maxnorm.
// Brute-force over the 32 non-negative codes; ties prefer the even code (RNE).
inline int quantize_rne(double x, int fmt) {
  bool neg = std::signbit(x);
  double ax = std::fabs(x);
  int best = 0;
  double bd = std::fabs(ax - decode(0, fmt));
  for (int c = 1; c < 32; ++c) {
    double d = std::fabs(ax - decode(c, fmt));
    if (d < bd || (d == bd && (c & 1) == 0 && (best & 1) == 1)) {
      best = c;
      bd = d;
    }
  }
  int code = best | (neg ? 32 : 0);
  return code & 0x3F;
}

// Return the FP6-decoded value of x (quantize then decode).
inline double quantize_value(double x, int fmt) {
  return decode(quantize_rne(x, fmt), fmt);
}

// Encode a value already known to lie on the grid (used by the proof).
// Returns -1 if not exactly representable.
inline int encode_exact(double v, int fmt) {
  bool neg = std::signbit(v);
  double av = std::fabs(v);
  for (int c = 0; c < 64; ++c) {
    double d = decode(c, fmt);
    if (d == v && std::signbit(d) == neg) return c;
  }
  return -1;
}

} // namespace fp6
