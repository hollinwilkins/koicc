/* Every SIMD-accelerated vec.h operation over many inputs, results appended
 * to a buffer. Compiled twice into one program (main.c): with SIMD, as
 * simd_ops, and with KOI_NO_SIMD, as scalar_ops. */
#include <koi.h>
#include <math.h>
#include <stdint.h>
#include <string.h>
#include "ops.h"

static unsigned char *out_;
static size_t len_;
static koi__simd_mark *marks_;
static unsigned nmarks_;

static void put(const void *p, size_t n) {
  memcpy(out_ + len_, p, n);
  len_ += n;
}
static void putf(float f) { /* NaN payloads may differ (wasm allows it); compare NaN as NaN */
  if (isnan(f)) f = NAN;
  put(&f, 4);
}
static void puti(int i) { put(&i, 4); }
static void mark(const char *name) {
  marks_[nmarks_].name = name;
  marks_[nmarks_++].off = len_;
}

static uint32_t rng = 12345;
static uint32_t next(void) {
  rng ^= rng << 13, rng ^= rng >> 17, rng ^= rng << 5;
  return rng;
}
static float rf(void) { /* mostly ordinary values, some special ones */
  static const float sp[] = {0.0f, -0.0f, 1.0f, -1.0f, INFINITY, -INFINITY, NAN, 1e-40f, -1e-40f, 3.4e38f, 1e-7f};
  uint32_t r = next();
  if (r % 8 == 0) return sp[(r >> 3) % (sizeof sp / sizeof *sp)];
  return ((float)(int)(next() % 20001) - 10000.0f) / (float)(1 + next() % 1000);
}
static int ri(void) {
  static const int sp[] = {0, 1, -1, INT32_MAX, INT32_MIN, 2, -2};
  uint32_t r = next();
  if (r % 8 == 0) return sp[(r >> 3) % (sizeof sp / sizeof *sp)];
  return (int)next() >> (next() % 24);
}

#ifdef KOI_HAVE_FLOAT16
static koi_f16 rh(void) { /* mostly ordinary f16 values, some special ones */
  static const float sp[] = {0.0f, -0.0f, 1.0f, -1.0f, INFINITY, -INFINITY, NAN, 6e-8f, -6e-8f, 65504.0f, 1e-3f};
  uint32_t r = next();
  if (r % 8 == 0) return (koi_f16)sp[(r >> 3) % (sizeof sp / sizeof *sp)];
  return (koi_f16)(((float)(int)(next() % 2001) - 1000.0f) / (float)(1 + next() % 100));
}
static void puth(koi_f16 h) { putf((float)h); }
#define H2(a) puth(a.x), puth(a.y)
#define H3(a) puth(a.x), puth(a.y), puth(a.z)
#define H4(a) puth(a.x), puth(a.y), puth(a.z), puth(a.w)
#define RH2() koi_f16_2_make(rh(), rh())
#define RH3() koi_f16_3_make(rh(), rh(), rh())
#define RH4() koi_f16_4_make(rh(), rh(), rh(), rh())
#endif

#define F2(a) putf(a.x), putf(a.y)
#define F3(a) putf(a.x), putf(a.y), putf(a.z)
#define F4(a) putf(a.x), putf(a.y), putf(a.z), putf(a.w)
#define I2(a) puti((int)a.x), puti((int)a.y)
#define I3(a) puti((int)a.x), puti((int)a.y), puti((int)a.z)
#define I4(a) puti((int)a.x), puti((int)a.y), puti((int)a.z), puti((int)a.w)

#define RF2() koi_f32_2_make(rf(), rf())
#define RF3() koi_f32_3_make(rf(), rf(), rf())
#define RF4() koi_f32_4_make(rf(), rf(), rf(), rf())
#define RI2() koi_i32_2_make(ri(), ri())
#define RI3() koi_i32_3_make(ri(), ri(), ri())
#define RI4() koi_i32_4_make(ri(), ri(), ri(), ri())
#define RU2() koi_u32_2_make((unsigned)ri(), (unsigned)ri())
#define RU3() koi_u32_3_make((unsigned)ri(), (unsigned)ri(), (unsigned)ri())
#define RU4() koi_u32_4_make((unsigned)ri(), (unsigned)ri(), (unsigned)ri(), (unsigned)ri())

enum { N = 400 };

/* Operations shared by all vector types. */
#define COMMON(T, R, P, PS, S, RS)                                                          \
  mark(#T " add"); for (int i = 0; i < N; ++i) { T a = R(), b = R(); P(T##_add(a, b)); }   \
  mark(#T " sub"); for (int i = 0; i < N; ++i) { T a = R(), b = R(); P(T##_sub(a, b)); }   \
  mark(#T " mul"); for (int i = 0; i < N; ++i) { T a = R(), b = R(); P(T##_mul(a, b)); }   \
  mark(#T " scale"); for (int i = 0; i < N; ++i) { T a = R(); S k = RS; P(T##_scale(a, k)); } \
  mark(#T " dot"); for (int i = 0; i < N; ++i) { T a = R(), b = R(); PS(T##_dot(a, b)); }  \
  mark(#T " min"); for (int i = 0; i < N; ++i) { T a = R(), b = R(); P(T##_min(a, b)); }   \
  mark(#T " max"); for (int i = 0; i < N; ++i) { T a = R(), b = R(); P(T##_max(a, b)); }   \
  mark(#T " clamp"); for (int i = 0; i < N; ++i) { T a = R(), b = R(), c = R(); P(T##_clamp(a, b, c)); }

#define FLOATS(T, R, P) FLOATLIKE(T, R, P, putf, float, rf)
#define HALVES(T, R, P) FLOATLIKE(T, R, P, puth, koi_f16, rh)
#define FLOATLIKE(T, R, P, PS, S, RS)                                                        \
  COMMON(T, R, P, PS, S, RS())                                                                \
  mark(#T " div"); for (int i = 0; i < N; ++i) { T a = R(), b = R(); P(T##_div(a, b)); }    \
  mark(#T " neg"); for (int i = 0; i < N; ++i) { T a = R(); P(T##_neg(a)); }                \
  mark(#T " abs"); for (int i = 0; i < N; ++i) { T a = R(); P(T##_abs(a)); }                \
  mark(#T " length"); for (int i = 0; i < N; ++i) { T a = R(); PS(T##_length(a)); }       \
  mark(#T " normalize"); for (int i = 0; i < N; ++i) { T a = R(); P(T##_normalize(a)); }    \
  mark(#T " lerp"); for (int i = 0; i < N; ++i) { T a = R(), b = R(); P(T##_lerp(a, b, RS())); }

#define INTS(T, R, P)                                                                        \
  COMMON(T, R, P, puti, int, ri())                                                            \
  mark(#T " neg"); for (int i = 0; i < N; ++i) { T a = R(); P(T##_neg(a)); }                \
  mark(#T " abs"); for (int i = 0; i < N; ++i) { T a = R(); P(T##_abs(a)); }

#define UINTS(T, R, P) COMMON(T, R, P, puti, unsigned, (unsigned)ri())

#define MATS(n, RV, P)                                                                                   \
  mark("koi_f32_" #n "x" #n " mul_f32_" #n);                                                           \
  for (int i = 0; i < N; ++i) { koi_f32_##n##x##n m; for (int k = 0; k < n; ++k) m.c[k] = RV();        \
    P(koi_f32_##n##x##n##_mul_f32_##n(m, RV())); }                                                     \
  mark("koi_f32_" #n "x" #n " mul");                                                                    \
  for (int i = 0; i < N; ++i) { koi_f32_##n##x##n a, b; for (int k = 0; k < n; ++k) a.c[k] = RV(), b.c[k] = RV(); \
    koi_f32_##n##x##n r = koi_f32_##n##x##n##_mul(a, b); for (int k = 0; k < n; ++k) P(r.c[k]); }      \
  mark("koi_f32_" #n "x" #n " transpose");                                                              \
  for (int i = 0; i < N; ++i) { koi_f32_##n##x##n a; for (int k = 0; k < n; ++k) a.c[k] = RV();        \
    koi_f32_##n##x##n r = koi_f32_##n##x##n##_transpose(a); for (int k = 0; k < n; ++k) P(r.c[k]); }

const char *OPS(unsigned char *out, size_t *len, koi__simd_mark *marks, unsigned *nmarks) {
  out_ = out, len_ = 0, marks_ = marks, nmarks_ = 0, rng = 12345;
  FLOATS(koi_f32_2, RF2, F2) FLOATS(koi_f32_3, RF3, F3) FLOATS(koi_f32_4, RF4, F4)
  mark("koi_f32_3 cross"); for (int i = 0; i < N; ++i) { koi_f32_3 a = RF3(), b = RF3(); F3(koi_f32_3_cross(a, b)); }
  INTS(koi_i32_2, RI2, I2) INTS(koi_i32_3, RI3, I3) INTS(koi_i32_4, RI4, I4)
  UINTS(koi_u32_2, RU2, I2) UINTS(koi_u32_3, RU3, I3) UINTS(koi_u32_4, RU4, I4)
  MATS(2, RF2, F2) MATS(3, RF3, F3) MATS(4, RF4, F4)
#ifdef KOI_HAVE_FLOAT16
  HALVES(koi_f16_2, RH2, H2) HALVES(koi_f16_3, RH3, H3) HALVES(koi_f16_4, RH4, H4)
  mark("koi_f16_3 cross"); for (int i = 0; i < N; ++i) { koi_f16_3 a = RH3(), b = RH3(); H3(koi_f16_3_cross(a, b)); }
#endif
  mark("end");
  *len = len_;
  *nmarks = nmarks_;
#if defined(KOI_SIMD_HALF)
  return KOI_SIMD "+" KOI_SIMD_HALF;
#elif defined(KOI_SIMD)
  return KOI_SIMD;
#else
  return "none";
#endif
}
