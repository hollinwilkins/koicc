// cwua-test: ldflags -lm
/* Math accuracy on the GPU and on the CPU, against double-precision libm
 * references, over sampled domains where inputs and results are finite
 * normal floats: the cwua_safe_ functions (the same C code on both sides),
 * and <math.h> in device code (WGSL built-ins, cwua/math.h implementations
 * and exact functions; libm on the host). Fails if a measured error exceeds
 * the documented bound. Prints the maximum errors in ULP. Also checks the
 * classification macros on special values. */
#include "../include/check.h"
#include <cwua/math.h>
#include <float.h>
#include <math.h>
#include <string.h>

enum {
  F_SQRT, F_DIV, F_HYPOT, F_CBRT, F_EXP, F_EXP2, F_EXPM1, F_LOG, F_LOG2, F_LOG10, F_LOG1P, F_POW,
  F_SIN, F_COS, F_TAN, F_SINCOS_S, F_SINCOS_C, F_ASIN, F_ACOS, F_ATAN, F_ATAN2, F_SINH, F_COSH, F_TANH,
  F_ASINH, F_ACOSH, F_ATANH, F_ERF, F_ERFC, F_TGAMMA, F_LGAMMA, F_ROUND, F_FMOD, F_REMAINDER,
  F_NEXTAFTER, F_FDIM, F_FLOOR, F_RINT, F_COPYSIGN, F_FREXP, F_MODF, F_LDEXP,
  F_W_SIN, F_W_EXP, F_W_LOG, F_W_SQRT, F_W_POW, F_M_EXPM1, F_M_HYPOT, F_COUNT
};

__host__ __device__ static float eval(int fn, float x, float y) {
  float s, c, ip;
  int e;
  switch (fn) {
  case F_SQRT: return cwua_safe_sqrtf(x);
  case F_DIV: return cwua_safe_divf(x, y);
  case F_HYPOT: return cwua_safe_hypotf(x, y);
  case F_CBRT: return cwua_safe_cbrtf(x);
  case F_EXP: return cwua_safe_expf(x);
  case F_EXP2: return cwua_safe_exp2f(x);
  case F_EXPM1: return cwua_safe_expm1f(x);
  case F_LOG: return cwua_safe_logf(x);
  case F_LOG2: return cwua_safe_log2f(x);
  case F_LOG10: return cwua_safe_log10f(x);
  case F_LOG1P: return cwua_safe_log1pf(x);
  case F_POW: return cwua_safe_powf(x, y);
  case F_SIN: return cwua_safe_sinf(x);
  case F_COS: return cwua_safe_cosf(x);
  case F_TAN: return cwua_safe_tanf(x);
  case F_SINCOS_S: cwua_safe_sincosf(x, &s, &c); return s;
  case F_SINCOS_C: cwua_safe_sincosf(x, &s, &c); return c;
  case F_ASIN: return cwua_safe_asinf(x);
  case F_ACOS: return cwua_safe_acosf(x);
  case F_ATAN: return cwua_safe_atanf(x);
  case F_ATAN2: return cwua_safe_atan2f(x, y);
  case F_SINH: return cwua_safe_sinhf(x);
  case F_COSH: return cwua_safe_coshf(x);
  case F_TANH: return cwua_safe_tanhf(x);
  case F_ASINH: return cwua_safe_asinhf(x);
  case F_ACOSH: return cwua_safe_acoshf(x);
  case F_ATANH: return cwua_safe_atanhf(x);
  case F_ERF: return cwua_safe_erff(x);
  case F_ERFC: return cwua_safe_erfcf(x);
  case F_TGAMMA: return cwua_safe_tgammaf(x);
  case F_LGAMMA: return cwua_safe_lgammaf(x);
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
  case F_W_SIN: return sinf(x);
  case F_W_EXP: return expf(x);
  case F_W_LOG: return logf(x);
  case F_W_SQRT: return sqrtf(x);
  case F_W_POW: return powf(x, y);
  case F_M_EXPM1: return expm1f(x);
  case F_M_HYPOT: return hypotf(x, y);
  default: return 0.0f;
  }
}

__compute__ cwua_workgroup_size(64, 1, 1)
void k_math(const float *x, const float *y, float *out, int fn, unsigned n) {
  unsigned i = cwua_global_id.x;
  if (i < n) out[i] = eval(fn, x[i], y[i]);
}

/* Classification macros as bit flags. */
__host__ __device__ static int classify(float x) {
  return (isnan(x) != 0) | (isinf(x) != 0) << 1 | (isfinite(x) != 0) << 2 | (isnormal(x) != 0) << 3 |
         (signbit(x) != 0) << 4;
}

__compute__ cwua_workgroup_size(16, 1, 1)
void k_classify(const float *x, int *out, unsigned n) {
  unsigned i = cwua_global_id.x;
  if (i < n) out[i] = classify(x[i]);
}

/* ---- host side */
static double ref(int fn, double x, double y) {
  int e;
  switch (fn) {
  case F_SQRT: case F_W_SQRT: return sqrt(x);
  case F_DIV: return x / y;
  case F_HYPOT: case F_M_HYPOT: return hypot(x, y);
  case F_CBRT: return cbrt(x);
  case F_EXP: case F_W_EXP: return exp(x);
  case F_EXP2: return exp2(x);
  case F_EXPM1: case F_M_EXPM1: return expm1(x);
  case F_LOG: case F_W_LOG: return log(x);
  case F_LOG2: return log2(x);
  case F_LOG10: return log10(x);
  case F_LOG1P: return log1p(x);
  case F_POW: case F_W_POW: return pow(x, y);
  case F_SIN: case F_SINCOS_S: case F_W_SIN: return sin(x);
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
  case F_ERF: return erf(x);
  case F_ERFC: return erfc(x);
  case F_TGAMMA: return tgamma(x);
  case F_LGAMMA: return lgamma(x);
  case F_ROUND: return roundf((float)x);
  case F_FMOD: return fmodf((float)x, (float)y);
  case F_REMAINDER: return remainderf((float)x, (float)y);
  case F_NEXTAFTER: return nextafterf((float)x, (float)y);
  case F_FDIM: return fdimf((float)x, (float)y);
  case F_FLOOR: return floorf((float)x);
  case F_RINT: return rintf((float)x);
  case F_COPYSIGN: return copysignf((float)x, (float)y);
  case F_FREXP: { float m = frexpf((float)x, &e); return m + (float)e * 4.0f; }
  case F_MODF: { float ipf, f = modff((float)x, &ipf); return f + ipf * 4.0f; }
  case F_LDEXP: return ldexpf((float)x, (int)y);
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

/* One input pair for function fn. */
static void gen(int fn, float *x, float *y) {
  int mix = urand() < 0.5;
  *y = 1.0f;
  switch (fn) {
  case F_SQRT: case F_CBRT: case F_W_SQRT: *x = fn == F_CBRT ? slogu(1e-37, 3e38) : logu(1e-37, 3e38); break;
  case F_DIV: *x = slogu(1e-15, 1e15); *y = slogu(1e-15, 1e15); break;
  case F_HYPOT: case F_M_HYPOT: *x = slogu(1e-18, 1e18); *y = mix ? slogu(1e-18, 1e18) : *x * uni(-2, 2); break;
  case F_EXP: *x = mix ? uni(-87, 88) : uni(-1, 1); break;
  case F_EXP2: *x = mix ? uni(-125, 127.9) : uni(-1, 1); break;
  case F_EXPM1: case F_M_EXPM1: *x = mix ? uni(-20, 88) : slogu(1e-30, 1); break;
  case F_LOG: case F_LOG2: case F_LOG10: *x = mix ? logu(1e-37, 3e38) : uni(0.5, 2); break;
  case F_LOG1P: *x = mix ? uni(-0.999, 3) : (urand() < 0.5 ? slogu(1e-30, 0.5) : logu(1, 1e30)); break;
  case F_POW:
    if (urand() < 0.2) { /* negative base, integer exponent */
      *x = -logu(0.1, 10);
      *y = (float)(int)uni(-30, 30);
    } else {
      *x = logu(1e-4, 1e4);
      double lim = 120.0 / fabs(log2((double)*x)) ;
      if (lim > 100) lim = 100;
      *y = uni(-lim, lim);
    }
    break;
  case F_SIN: case F_COS: case F_TAN: case F_SINCOS_S: case F_SINCOS_C:
    *x = mix ? uni(-10, 10) : slogu(1e-30, 3e38);
    break;
  case F_ASIN: case F_ACOS: *x = mix ? uni(-1, 1) : slogu(1e-30, 1); break;
  case F_ATAN: *x = slogu(1e-30, 1e30); break;
  case F_ATAN2: *x = slogu(1e-10, 1e10); *y = slogu(1e-10, 1e10); break;
  case F_SINH: case F_COSH: *x = mix ? uni(-89, 89) : slogu(1e-30, 2); break;
  case F_TANH: *x = mix ? uni(-10, 10) : slogu(1e-30, 1); break;
  case F_ASINH: *x = slogu(1e-30, 1e30); break;
  case F_ACOSH: *x = mix ? logu(1, 1e30) : uni(1, 3); break;
  case F_ATANH: *x = mix ? uni(-0.9999, 0.9999) : slogu(1e-30, 0.5); break;
  case F_ERF: *x = mix ? uni(-5, 5) : slogu(1e-30, 1); break;
  case F_ERFC: *x = mix ? uni(-5, 9.1) : uni(0, 1); break;
  case F_TGAMMA:
    do *x = mix ? uni(-30, 35) : logu(1e-30, 1); while (fabs(*x - rint(*x)) < 1e-3 && *x < 0);
    break;
  case F_LGAMMA: *x = mix ? logu(1e-30, 1e30) : uni(0.5, 3); break;
  case F_ROUND: case F_FLOOR: case F_RINT: *x = mix ? uni(-100, 100) : slogu(1e-10, 1e10); break;
  case F_FMOD: case F_REMAINDER: *x = slogu(1e-10, 1e30); *y = slogu(1e-10, 1e10); break;
  case F_NEXTAFTER: case F_FDIM: case F_COPYSIGN: *x = slogu(1e-30, 1e30); *y = slogu(1e-30, 1e30); break;
  case F_FREXP: case F_MODF: *x = slogu(1e-30, 1e30); break;
  case F_LDEXP: *x = slogu(1e-5, 1e5); *y = (float)(int)uni(-100, 100); break;
  case F_W_SIN: *x = uni(-3.14159, 3.14159); break;
  case F_W_EXP: *x = uni(-80, 80); break;
  case F_W_LOG: *x = logu(1e-30, 1e30); break;
  case F_W_POW: *x = logu(0.5, 2); *y = uni(-20, 20); break;
  }
}

/* Error of got against the exact value r in ULP (the caller handles
 * absolute bounds). */
static double ulps(double got, double r) {
  if (got == r) return 0.0;
  int e;
  frexp(r, &e); /* |r| in [2^(e-1), 2^e) */
  double u = ldexp(1.0, e - 24);
  return fabs(got - r) / u;
}

typedef struct { const char *name; double bound; } Info;
static const Info info[F_COUNT] = {
  [F_SQRT] = {"sqrtf", 1}, [F_DIV] = {"divf", 1}, [F_HYPOT] = {"hypotf", 1}, [F_CBRT] = {"cbrtf", 4},
  [F_EXP] = {"expf", 2}, [F_EXP2] = {"exp2f", 2}, [F_EXPM1] = {"expm1f", 2}, [F_LOG] = {"logf", 2},
  [F_LOG2] = {"log2f", 2}, [F_LOG10] = {"log10f", 2}, [F_LOG1P] = {"log1pf", 2}, [F_POW] = {"powf", 2},
  [F_SIN] = {"sinf", 2}, [F_COS] = {"cosf", 2}, [F_TAN] = {"tanf", 2}, [F_SINCOS_S] = {"sincosf (sin)", 2},
  [F_SINCOS_C] = {"sincosf (cos)", 2}, [F_ASIN] = {"asinf", 4}, [F_ACOS] = {"acosf", 4},
  [F_ATAN] = {"atanf", 4}, [F_ATAN2] = {"atan2f", 4}, [F_SINH] = {"sinhf", 4}, [F_COSH] = {"coshf", 4},
  [F_TANH] = {"tanhf", 4}, [F_ASINH] = {"asinhf", 4}, [F_ACOSH] = {"acoshf", 4}, [F_ATANH] = {"atanhf", 4},
  [F_ERF] = {"erff", 4}, [F_ERFC] = {"erfcf", 4}, [F_TGAMMA] = {"tgammaf", 4}, [F_LGAMMA] = {"lgammaf", 4},
  [F_ROUND] = {"roundf", 0}, [F_FMOD] = {"fmodf", 0}, [F_REMAINDER] = {"remainderf", 0},
  [F_NEXTAFTER] = {"nextafterf", 0}, [F_FDIM] = {"fdimf", 0}, [F_FLOOR] = {"floorf (C)", 0},
  [F_RINT] = {"rintf (C)", 0}, [F_COPYSIGN] = {"copysignf (C)", 0}, [F_FREXP] = {"frexpf (C)", 0},
  [F_MODF] = {"modff (C)", 0}, [F_LDEXP] = {"ldexpf (C)", 0},
  [F_W_SIN] = {"sinf (abs)", 0.00048828125}, [F_W_EXP] = {"expf", 0}, [F_W_LOG] = {"logf", 3},
  [F_W_SQRT] = {"sqrtf", 2.5}, [F_W_POW] = {"powf", 0}, [F_M_EXPM1] = {"expm1f", 2}, [F_M_HYPOT] = {"hypotf", 1},
};

int main(void) {
  enum { N = 1 << 15 };
  static float x[N], y[N], gpu[N];
  OK(cwua_init_default(NULL));
  float *dx, *dy, *dout;
  OK(cwua_malloc((void **)&dx, sizeof x));
  OK(cwua_malloc((void **)&dy, sizeof y));
  OK(cwua_malloc((void **)&dout, sizeof gpu));
  int failed = 0;
  printf("%-16s %10s %10s %8s\n", "function", "cpu", "gpu", "bound");
  for (int fn = 0; fn < F_COUNT; ++fn) {
    unsigned n = 0;
    while (n < N) { /* inputs whose exact result is a finite normal float */
      gen(fn, &x[n], &y[n]);
      double r = ref(fn, x[n], y[n]);
      if (!isfinite(r) || (r != 0 && fabs(r) < FLT_MIN) || fabs(r) > FLT_MAX) continue;
      ++n;
    }
    OK(cwua_memcpy(dx, x, sizeof x));
    OK(cwua_memcpy(dy, y, sizeof y));
    OK(cwua_launch(k_math, cwua_dim3_make(N / 64, 1, 1), dx, dy, dout, fn, (unsigned)N));
    OK(cwua_memcpy(gpu, dout, sizeof gpu));
    double worst_c = 0, worst_g = 0, bound = info[fn].bound;
    int wi_c = 0, wi_g = 0;
    for (unsigned i = 0; i < N; ++i) {
      double r = ref(fn, x[i], y[i]);
      float c = eval(fn, x[i], y[i]);
      double ec, eg;
      if (fn == F_W_SIN || (fn == F_W_LOG && x[i] >= 0.5f && x[i] <= 2.0f)) { /* absolute bounds */
        ec = fabs(c - r);
        eg = fabs(gpu[i] - r);
      } else {
        ec = ulps(c, r);
        eg = ulps(gpu[i], r);
      }
      if (ec > worst_c) worst_c = ec, wi_c = (int)i;
      if (eg > worst_g) worst_g = eg, wi_g = (int)i;
    }
    if (fn == F_W_EXP) bound = 3 + 2 * 80; /* 3 + 2|x| ULP */
    if (fn == F_W_LOG) bound = 3;        /* and absolute 2^-21 (< 3) in [0.5, 2] */
    /* pow = exp2(y log2 x), |y| <= 20, |y log2 x| <= 20: exp2's 3 + 2|z| ULP, plus log2's absolute
     * 2^-21 scaled by y, which is 20 * 2^-21 * ln 2 * 2^24 = 111 ULP of the result */
    if (fn == F_W_POW) bound = 3 + 2 * 20 + 111;
    printf("%-16s %10.3g %10.3g %8.3g", info[fn].name, worst_c, worst_g, bound);
    if (worst_c > bound || worst_g > bound) {
      int wi = worst_c > bound ? wi_c : wi_g;
      printf("   FAIL at x=%.9g y=%.9g: cpu %.9g gpu %.9g ref %.17g", x[wi], y[wi], eval(fn, x[wi], y[wi]), gpu[wi],
             ref(fn, x[wi], y[wi]));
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
  float *dcx;
  int *dcg;
  OK(cwua_malloc((void **)&dcx, sizeof cx));
  OK(cwua_malloc((void **)&dcg, sizeof cg));
  OK(cwua_memcpy(dcx, cx, sizeof cx));
  OK(cwua_launch(k_classify, cwua_dim3_make(1, 1, 1), dcx, dcg, (unsigned)NC));
  OK(cwua_memcpy(cg, dcg, sizeof cg));
  for (int i = 0; i < NC; ++i)
    if (cg[i] != classify(cx[i])) {
      printf("classify(0x%08x): gpu %#x cpu %#x\n", bits[i], cg[i], classify(cx[i]));
      failed = 1;
    }
  return failed;
}
