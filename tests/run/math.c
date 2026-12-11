/* <math.h> in device code against double-precision libm references on
 * ordinary inputs. Device math runs with the accuracy of the device (koi.h,
 * "math"), so the WGSL built-ins and koi.h's formulas only have to be
 * roughly right: within a relative 1e-3 (absolute near zero). The exact
 * functions must match the host's libm bit for bit. Prints the worst errors.
 * Also checks the classification macros on special values. */
#define _GNU_SOURCE /* sincosf */
#include "koitest.h"
#include <koi.h>
#include <math.h>
#include <string.h>

enum {
  /* exact */
  F_ROUND, F_FMOD, F_REMAINDER, F_NEXTAFTER, F_FDIM, F_FLOOR, F_RINT, F_COPYSIGN, F_FREXP, F_MODF, F_LDEXP,
  F_EXACT_END,
  /* WGSL built-ins and formulas */
  F_SQRT = F_EXACT_END, F_SIN, F_COS, F_TAN, F_SINCOS_S, F_SINCOS_C, F_ASIN, F_ACOS, F_ATAN, F_ATAN2, F_SINH,
  F_COSH, F_TANH, F_ASINH, F_ACOSH, F_ATANH, F_EXP, F_EXP2, F_LOG, F_LOG2, F_POW, F_EXPM1, F_LOG10, F_LOG1P,
  F_CBRT, F_HYPOT, F_COUNT
};

__host__ __device__ static float eval(int fn, float x, float y) {
  float s, c, ip;
  int e;
  switch (fn) {
  case F_ROUND: return roundf(x);
  case F_FMOD: return fmodf(x, y);
  case F_REMAINDER: return remainderf(x, y);
  case F_NEXTAFTER: return nextafterf(x, y);
  case F_FDIM: return fdimf(x, y);
  case F_FLOOR: return floorf(x);
  case F_RINT: return rintf(x);
  case F_COPYSIGN: return copysignf(x, y);
  case F_FREXP: s = frexpf(x, &e); return s + (float)e * 4.0f;
  case F_MODF: s = modff(x, &ip); return s + ip * 4.0f;
  case F_LDEXP: return ldexpf(x, (int)y);
  case F_SQRT: return sqrtf(x);
  case F_SIN: return sinf(x);
  case F_COS: return cosf(x);
  case F_TAN: return tanf(x);
  case F_SINCOS_S: sincosf(x, &s, &c); return s;
  case F_SINCOS_C: sincosf(x, &s, &c); return c;
  case F_ASIN: return asinf(x);
  case F_ACOS: return acosf(x);
  case F_ATAN: return atanf(x);
  case F_ATAN2: return atan2f(x, y);
  case F_SINH: return sinhf(x);
  case F_COSH: return coshf(x);
  case F_TANH: return tanhf(x);
  case F_ASINH: return asinhf(x);
  case F_ACOSH: return acoshf(x);
  case F_ATANH: return atanhf(x);
  case F_EXP: return expf(x);
  case F_EXP2: return exp2f(x);
  case F_LOG: return logf(x);
  case F_LOG2: return log2f(x);
  case F_POW: return powf(x, y);
  case F_EXPM1: return expm1f(x);
  case F_LOG10: return log10f(x);
  case F_LOG1P: return log1pf(x);
  case F_CBRT: return cbrtf(x);
  case F_HYPOT: return hypotf(x, y);
  default: return 0.0f;
  }
}

__compute__ koi_workgroup_size(64, 1, 1)
void k_math(const float *x, const float *y, float *out, int fn, unsigned n) {
  unsigned i = koi_global_id.x;
  if (i < n) out[i] = eval(fn, x[i], y[i]);
}

/* Classification macros as bit flags. */
__host__ __device__ static int classify(float x) {
  return (isnan(x) != 0) | (isinf(x) != 0) << 1 | (isfinite(x) != 0) << 2 | (isnormal(x) != 0) << 3 |
         (signbit(x) != 0) << 4;
}

__compute__ koi_workgroup_size(16, 1, 1)
void k_classify(const float *x, int *out, unsigned n) {
  unsigned i = koi_global_id.x;
  if (i < n) out[i] = classify(x[i]);
}

/* ---- host side */
static double ref(int fn, double x, double y) {
  int e;
  float ipf, m;
  switch (fn) {
  case F_ROUND: return roundf((float)x);
  case F_FMOD: return fmodf((float)x, (float)y);
  case F_REMAINDER: return remainderf((float)x, (float)y);
  case F_NEXTAFTER: return nextafterf((float)x, (float)y);
  case F_FDIM: return fdimf((float)x, (float)y);
  case F_FLOOR: return floorf((float)x);
  case F_RINT: return rintf((float)x);
  case F_COPYSIGN: return copysignf((float)x, (float)y);
  case F_FREXP: m = frexpf((float)x, &e); return m + (float)e * 4.0f;
  case F_MODF: m = modff((float)x, &ipf); return m + ipf * 4.0f;
  case F_LDEXP: return ldexpf((float)x, (int)y);
  case F_SQRT: return sqrt(x);
  case F_SIN: case F_SINCOS_S: return sin(x);
  case F_COS: case F_SINCOS_C: return cos(x);
  case F_TAN: return tan(x);
  case F_ASIN: return asin(x);
  case F_ACOS: return acos(x);
  case F_ATAN: return atan(x);
  case F_ATAN2: return atan2(x, y);
  case F_SINH: return sinh(x);
  case F_COSH: return cosh(x);
  case F_TANH: return tanh(x);
  case F_ASINH: return asinh(x);
  case F_ACOSH: return acosh(x);
  case F_ATANH: return atanh(x);
  case F_EXP: return exp(x);
  case F_EXP2: return exp2(x);
  case F_LOG: return log(x);
  case F_LOG2: return log2(x);
  case F_POW: return pow(x, y);
  case F_EXPM1: return expm1(x);
  case F_LOG10: return log10(x);
  case F_LOG1P: return log1p(x);
  case F_CBRT: return cbrt(x);
  case F_HYPOT: return hypot(x, y);
  default: return 0.0;
  }
}

static unsigned long long rng = 0x9e3779b97f4a7c15ull;
static double urand(void) { /* [0, 1) */
  rng ^= rng << 13;
  rng ^= rng >> 7;
  rng ^= rng << 17;
  return (double)(rng >> 11) * (1.0 / 9007199254740992.0);
}
static float uni(double lo, double hi) { return (float)(lo + (hi - lo) * urand()); }
static float logu(double lo, double hi) { return (float)exp(log(lo) + (log(hi) - log(lo)) * urand()); }
static float slogu(double lo, double hi) { return urand() < 0.5 ? -logu(lo, hi) : logu(lo, hi); }

/* One input pair for function fn: ordinary values. */
static void gen(int fn, float *x, float *y) {
  *y = 1.0f;
  switch (fn) {
  case F_ROUND: case F_FLOOR: case F_RINT: *x = urand() < 0.5 ? uni(-100, 100) : slogu(1e-10, 1e10); break;
  case F_FMOD: case F_REMAINDER: *x = slogu(1e-10, 1e30); *y = slogu(1e-10, 1e10); break;
  case F_NEXTAFTER: case F_FDIM: case F_COPYSIGN: *x = slogu(1e-30, 1e30); *y = slogu(1e-30, 1e30); break;
  case F_FREXP: case F_MODF: *x = slogu(1e-30, 1e30); break;
  case F_LDEXP: *x = slogu(1e-5, 1e5); *y = (float)(int)uni(-100, 100); break;
  case F_SQRT: *x = logu(1e-6, 1e6); break;
  case F_SIN: case F_COS: case F_SINCOS_S: case F_SINCOS_C: *x = uni(-3.14159, 3.14159); break;
  case F_TAN: *x = uni(-1.4, 1.4); break; /* away from the poles */
  case F_ASIN: case F_ACOS: *x = uni(-0.99, 0.99); break;
  case F_ATAN: *x = slogu(1e-3, 1e3); break;
  case F_ATAN2: *x = slogu(1e-3, 1e3); *y = slogu(1e-3, 1e3); break;
  case F_SINH: case F_COSH: case F_TANH: *x = uni(-5, 5); break;
  case F_ASINH: *x = uni(-10, 10); break;
  case F_ACOSH: *x = uni(1.01, 100); break;
  case F_ATANH: *x = uni(-0.9, 0.9); break;
  case F_EXP: case F_EXP2: *x = uni(-20, 20); break;
  case F_LOG: case F_LOG2: case F_LOG10: *x = logu(1e-3, 1e3); break;
  case F_POW: *x = logu(0.5, 2); *y = uni(-8, 8); break;
  case F_EXPM1: *x = slogu(0.01, 5); break;
  case F_LOG1P: *x = urand() < 0.5 ? uni(0.01, 3) : uni(-0.5, -0.01); break;
  case F_CBRT: *x = slogu(1e-3, 1e3); break;
  case F_HYPOT: *x = slogu(1e-2, 1e3); *y = slogu(1e-2, 1e3); break;
  }
}

/* Error of got against r, relative to max(|r|, 1). */
static double err(double got, double r) { return fabs(got - r) / (fabs(r) > 1.0 ? fabs(r) : 1.0); }

static const char *const names[F_COUNT] = {
  "roundf", "fmodf", "remainderf", "nextafterf", "fdimf", "floorf", "rintf", "copysignf", "frexpf", "modff",
  "ldexpf", "sqrtf", "sinf", "cosf", "tanf", "sincosf (sin)", "sincosf (cos)", "asinf", "acosf", "atanf",
  "atan2f", "sinhf", "coshf", "tanhf", "asinhf", "acoshf", "atanhf", "expf", "exp2f", "logf", "log2f", "powf",
  "expm1f", "log10f", "log1pf", "cbrtf", "hypotf",
};

void test_math(void) {
  enum { N = 1 << 12 };
  static float x[N], y[N], gpu[N];
  koi_dptr(float) dx, dy, dout;
  OK(koi_malloc(&dx, sizeof x));
  OK(koi_malloc(&dy, sizeof y));
  OK(koi_malloc(&dout, sizeof gpu));
  int failed = 0;
  printf("%-16s %10s %10s\n", "function", "worst", "bound");
  for (int fn = 0; fn < F_COUNT; ++fn) {
    for (unsigned i = 0; i < N; ++i) gen(fn, &x[i], &y[i]);
    OK(koi_memcpy(dx, x, sizeof x));
    OK(koi_memcpy(dy, y, sizeof y));
    OK(koi_launch(k_math, koi_dim3_make(N / 64, 1, 1), dx, dy, dout, fn, (unsigned)N));
    OK(koi_memcpy(gpu, dout, sizeof gpu));
    double worst = 0, bound = fn < F_EXACT_END ? 0 : 1e-3;
    unsigned wi = 0;
    for (unsigned i = 0; i < N; ++i) {
      double r = ref(fn, x[i], y[i]);
      double e = fn < F_EXACT_END ? (gpu[i] == (float)r ? 0 : 1) : err(gpu[i], r);
      if (!(e <= worst)) worst = e, wi = i; /* NaN counts as worst */
    }
    printf("%-16s %10.3g %10.3g", names[fn], worst, bound);
    if (!(worst <= bound)) {
      printf("   FAIL at x=%.9g y=%.9g: got %.9g ref %.9g", x[wi], y[wi], gpu[wi], ref(fn, x[wi], y[wi]));
      failed = 1;
    }
    printf("\n");
  }

  enum { NC = 16 };
  static const unsigned bits[NC] = {0x00000000u, 0x80000000u, 0x3f800000u, 0xbf800000u, 0x00800000u, 0x80800000u,
                                    0x00000001u, 0x807fffffu, 0x7f7fffffu, 0xff7fffffu, 0x7f800000u, 0xff800000u,
                                    0x7fc00000u, 0xffc00000u, 0x7f800001u, 0x40490fdbu};
  float cx[NC];
  int cg[NC];
  memcpy(cx, bits, sizeof cx);
  koi_dptr(float) dcx;
  koi_dptr(int) dcg;
  OK(koi_malloc(&dcx, sizeof cx));
  OK(koi_malloc(&dcg, sizeof cg));
  OK(koi_memcpy(dcx, cx, sizeof cx));
  OK(koi_launch(k_classify, koi_dim3_make(1, 1, 1), dcx, dcg, (unsigned)NC));
  OK(koi_memcpy(cg, dcg, sizeof cg));
  for (int i = 0; i < NC; ++i)
    if (cg[i] != classify(cx[i])) {
      printf("classify(0x%08x): gpu %#x cpu %#x\n", bits[i], cg[i], classify(cx[i]));
      failed = 1;
    }
  TEST_ASSERT_FALSE_MESSAGE(failed, "a result is off (see above), or a classification differs");
}
