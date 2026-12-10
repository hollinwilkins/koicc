/*
 * cwua/math.h - accurate math functions, cw_safe_<name>f, with the same
 * documented accuracy in host and device code.
 *
 * <math.h> itself works in device code and is fast: its float functions map
 * to WGSL built-ins with WGSL's accuracy (below), and the host uses libm as
 * usual. Use the cw_safe_ functions where that accuracy is not enough.
 *
 * <math.h> in device code (float versions only; the double ones are errors):
 *   exact     fabsf floorf ceilf truncf rintf nearbyintf fminf fmaxf ldexpf
 *             frexpf modff copysignf abs, roundf fmodf remainderf nextafterf
 *             fdimf, and isnan isinf isfinite isnormal signbit (bit tests:
 *             reliable for values loaded from memory)
 *   WGSL built-ins, with WGSL's bounds for f32:
 *     sqrtf                       2.5 ULP
 *     sinf, cosf                  absolute 2^-11 for x in [-pi, pi], no bound
 *                                 outside (reduce large arguments yourself)
 *     tanf                        from sin(x) / cos(x)
 *     asinf, acosf                absolute 6.8e-5 or the inherited bound
 *     atanf, atan2f               4096 ULP
 *     expf, exp2f                 3 + 2|x| ULP
 *     logf, log2f                 absolute 2^-21 in [0.5, 2], else 3 ULP
 *     powf                        from exp2(y * log2(x)); x > 0 only
 *     sinhf coshf tanhf asinhf acoshf atanhf   from their exp/log formulas
 *   no WGSL built-in: expm1f log10f log1pf cbrtf hypotf erff erfcf tgammaf
 *     lgammaf use the cw_safe_ functions below.
 *   fmaf is an error: WebGPU has no guaranteed fused multiply-add.
 * C's '/' in device code is WGSL's division, accurate to 2.5 ULP.
 *
 * The cw_safe_ functions are __host__ __device__: one algorithm, written in
 * C using only operations that are exact or correctly rounded on both sides,
 * so the bound below holds on the CPU and on the GPU. They need no libm.
 *
 * Contract (both sides), following WebGPU's floating-point rules:
 *   - inputs are finite, normal floats, and so is the result; outside this
 *     domain (NaN, infinity, overflow, subnormal results) the result is
 *     unspecified, on the host too;
 *   - subnormal values may be flushed to zero;
 *   - errors are in ULP (units in the last place of the exact result):
 *       <= 1 ULP  cw_safe_sqrtf divf hypotf
 *       <= 2 ULP  cw_safe_expf exp2f expm1f logf log2f log10f log1pf powf
 *                 sinf cosf tanf sincosf (any finite argument)
 *       <= 4 ULP  all others (lgammaf: for x > 0)
 *
 * In device code they are a few times slower than the built-ins: they keep
 * the GPU compiler from reordering the operations whose rounding errors they
 * correct. Host code compiled with -ffast-math (or anything else that lets
 * the compiler reorder floating-point operations) loses these bounds.
 *
 * <cwua.h> includes this header.
 */
#ifndef CW_MATH_H
#define CW_MATH_H

#include <cwua.h>

#define CW__UNUSED __attribute__((unused))
#include <cwua/math_tables.h>

/* Device code: the classification macros as Clang built-ins, which the
 * device pass translates to bit tests (some C libraries define them with
 * double or long double arithmetic). */
#ifdef __CW_DEVICE__
#include <math.h>
#undef isnan
#undef isinf
#undef isfinite
#undef isnormal
#undef signbit
#define isnan(x) __builtin_isnan(x)
#define isinf(x) __builtin_isinf(x)
#define isfinite(x) __builtin_isfinite(x)
#define isnormal(x) __builtin_isnormal(x)
#define signbit(x) __builtin_signbit(x)
#endif

#define CW__F static inline __host__ __device__
#define CW__O(x) cw__opaque(x)

/* ------------------------------------------------------------- exact helpers */
/* WGSL built-ins in device code; exact bit-level C on the host. */
#ifdef __CW_DEVICE__
CW__INTRINSIC("abs($0)") float cw__fabsf(float x);
CW__INTRINSIC("trunc($0)") float cw__truncf(float x);
CW__INTRINSIC("floor($0)") float cw__floorf(float x);
CW__INTRINSIC("round($0)") float cw__rintf(float x);
CW__INTRINSIC("ldexp($0, $1)") float cw__ldexpf(float x, int n);
CW__INTRINSIC("frexp($0).fract") float cw__frexp_m(float x);
CW__INTRINSIC("frexp($0).exp") int cw__frexp_e(float x);
CW__INTRINSIC("sqrt($0)") float cw__sqrt_approx(float x);
/* x, in a form the GPU compiler cannot see through. GPU drivers simplify
 * floating-point algebra ((a + b) - a becomes b), which WebGPU allows; the
 * float-float arithmetic below depends on exact rounding errors, so values
 * whose rounding matters pass through this. num_workgroups.x is below 2^31
 * (WebGPU allows at most 65535), so the OR adds nothing, but the compiler
 * cannot know that. */
CW__INTRINSIC("bitcast<f32>(bitcast<u32>($0) | (cw_num_workgroups.x >> 31u))") float cw__opaque(float x);
#else
static inline float cw__opaque(float x) { return x; } /* C compilers keep the order (without -ffast-math) */
static inline float cw__fabsf(float x) { return cw_uint_as_float(cw_float_as_uint(x) & 0x7fffffffu); }
static inline float cw__truncf(float x) {
  unsigned u = cw_float_as_uint(x);
  int e = (int)((u >> 23) & 0xffu) - 127;
  if (e >= 23) return x;
  if (e < 0) return cw_uint_as_float(u & 0x80000000u);
  return cw_uint_as_float(u & ~(0x7fffffu >> e));
}
static inline float cw__floorf(float x) {
  float t = cw__truncf(x);
  return t > x ? t - 1.0f : t;
}
static inline float cw__rintf(float x) { /* ties to even, like WGSL round */
  if (!(cw__fabsf(x) < 8388608.0f)) return x;
  float c = x < 0.0f ? -8388608.0f : 8388608.0f;
  float r = (x + c) - c;
  return r == 0.0f ? x * 0.0f : r;
}
static inline float cw__ldexpf(float x, int n) {
  if (n > 127) { x *= 1.7014118e+38f; n -= 127; if (n > 127) { x *= 1.7014118e+38f; n -= 127; } }
  if (n < -126) { x *= 1.1754944e-38f; n += 126; if (n < -126) { x *= 1.1754944e-38f; n += 126; } }
  if (n > 127) n = 127;
  if (n < -126) n = -126;
  return x * cw_uint_as_float((unsigned)(n + 127) << 23);
}
static inline int cw__frexp_e(float x) {
  unsigned u = cw_float_as_uint(x);
  int e = (int)((u >> 23) & 0xffu);
  if (e == 0) {
    if ((u & 0x7fffffffu) == 0) return 0;
    return cw__frexp_e(x * 33554432.0f) - 25; /* subnormal */
  }
  return e - 126;
}
static inline float cw__frexp_m(float x) {
  if (x == 0.0f) return x;
  return cw__ldexpf(x, -cw__frexp_e(x));
}
static inline float cw__sqrt_approx(float x) { /* within a few ULP; refined by the caller */
  if (!(x > 0.0f)) return x == 0.0f ? x : (x - x) / (x - x);
  float y = cw_uint_as_float(0x1fbd1df5u + (cw_float_as_uint(x) >> 1));
  for (int i = 0; i < 4; ++i) y = 0.5f * (y + x / y);
  return y;
}
#endif

/* ------------------------------------------------------------- float-float */
/* A value hi + lo with |lo| <= ulp(hi) / 2: about 48 bits. The splits use bit
 * masks rather than Veltkamp's multiply, so a compiler fusing a multiply and
 * an add (which WGSL allows) cannot break them. */
typedef struct cw__ff { float hi, lo; } cw__ff;

CW__F cw__ff cw__ff_make(float hi, float lo) {
  cw__ff r;
  r.hi = hi;
  r.lo = lo;
  return r;
}
CW__F float cw__split(float a) { return cw_uint_as_float(cw_float_as_uint(a) & 0xfffff000u); }
/* a * b exactly. */
CW__F cw__ff cw__two_prod(float a, float b) {
  float p = cw__opaque(a * b);
  float ah = cw__split(a), al = a - ah, bh = cw__split(b), bl = b - bh;
  float e = CW__O(CW__O(CW__O(ah * bh - p) + ah * bl) + al * bh) + al * bl;
  return cw__ff_make(p, e);
}
/* a + b exactly. */
CW__F cw__ff cw__two_sum(float a, float b) {
  float s = cw__opaque(a + b);
  float bb = cw__opaque(s - a);
  return cw__ff_make(s, CW__O(a - CW__O(s - bb)) + (b - bb));
}
/* a + b exactly, given |a| >= |b|. */
CW__F cw__ff cw__fast_two_sum(float a, float b) {
  float s = cw__opaque(a + b);
  return cw__ff_make(s, b - CW__O(s - a));
}
CW__F cw__ff cw__ff_add(cw__ff a, cw__ff b) {
  cw__ff s = cw__two_sum(a.hi, b.hi);
  return cw__fast_two_sum(s.hi, s.lo + (a.lo + b.lo));
}
CW__F cw__ff cw__ff_mul(cw__ff a, cw__ff b) {
  cw__ff p = cw__two_prod(a.hi, b.hi);
  return cw__fast_two_sum(p.hi, p.lo + (a.hi * b.lo + a.lo * b.hi));
}
CW__F cw__ff cw__ff_mulf(cw__ff a, float b) {
  cw__ff p = cw__two_prod(a.hi, b);
  return cw__fast_two_sum(p.hi, p.lo + a.lo * b);
}
/* (a.hi + a.lo) / (b.hi + b.lo), rounded to float. */
CW__F float cw__ff_div(cw__ff a, cw__ff b) {
  float q = cw__opaque(a.hi / b.hi);
  cw__ff p = cw__two_prod(q, b.hi);
  float r = CW__O(CW__O(CW__O(a.hi - p.hi) - p.lo) + a.lo) - q * b.lo;
  return q + r / b.hi;
}
CW__F float cw__horner(const float *c, int n, float x) { /* c[0] x^(n-1) + ... + c[n-1] */
  float p = c[0];
  for (int i = 1; i < n; ++i) p = p * x + c[i];
  return p;
}

/* ------------------------------------------------------------- classification */
/* Bit tests: reliable for values loaded from memory; for computed values
 * WebGPU's finite-math rules apply. */
CW__F int cw__isnanf(float x) { return (cw_float_as_uint(x) & 0x7fffffffu) > 0x7f800000u; }
CW__F int cw__isinff(float x) { return (cw_float_as_uint(x) & 0x7fffffffu) == 0x7f800000u; }
CW__F int cw__isfinitef(float x) { return (cw_float_as_uint(x) & 0x7fffffffu) < 0x7f800000u; }
CW__F int cw__signbitf(float x) { return (int)(cw_float_as_uint(x) >> 31); }

/* ------------------------------------------------------------- exact functions */
/* Rounds half-way cases away from zero, as C's roundf. */
CW__F float cw__roundf(float x) {
  float t = cw__truncf(x);
  if (cw__fabsf(x - t) >= 0.5f) t += x < 0.0f ? -1.0f : 1.0f;
  return t;
}
CW__F float cw__fdimf(float x, float y) { return x > y ? x - y : 0.0f; }
CW__F float cw__nextafterf(float x, float y) {
  if (x == y) return y;
  if (x == 0.0f) return cw_uint_as_float((cw_float_as_uint(y) & 0x80000000u) | 1u);
  unsigned u = cw_float_as_uint(x);
  u = ((x < y) == (x > 0.0f)) ? u + 1u : u - 1u;
  return cw_uint_as_float(u);
}
/* x - n * y with n = trunc(x / y), computed exactly. */
CW__F float cw__fmodf(float x, float y) {
  float ax = cw__fabsf(x), ay = cw__fabsf(y);
  if (ay == 0.0f || !cw__isfinitef(x)) return x * 0.0f;
  int ey = cw__frexp_e(ay);
  for (int i = 0; i < 300 && ax >= ay; ++i) {
    float t = cw__ldexpf(ay, cw__frexp_e(ax) - ey);
    if (t > ax) t *= 0.5f;
    ax -= t; /* exact: t <= ax < 2t */
  }
  return x < 0.0f ? -ax : ax;
}
/* x - n * y with n = x / y rounded to nearest, ties to even; exact. */
CW__F float cw__remainderf(float x, float y) {
  float ay = cw__fabsf(y);
  float r = cw__fmodf(cw__fabsf(x), ay + ay);
  int odd = 0;
  if (r >= ay) {
    r -= ay;
    odd = 1;
  }
  if (r + r > ay || (r + r == ay && odd)) r -= ay;
  return x < 0.0f ? -r : r;
}

/* ------------------------------------------------------------- sqrt, div, hypot */
CW__F float cw_safe_divf(float a, float b) {
  float q = cw__opaque(a / b);
  cw__ff p = cw__two_prod(q, b);
  return q + CW__O(CW__O(a - p.hi) - p.lo) / b;
}
CW__F float cw_safe_sqrtf(float x) {
  if (!(x > 0.0f)) return cw__sqrt_approx(x);
  float scale = 1.0f;
  if (x > 8.507059e+37f) { x *= 0.25f; scale = 2.0f; }
  else if (x < 7.888609e-31f) { x *= 1.6777216e+07f; scale = 2.4414062e-04f; }
  float s = cw__opaque(cw__sqrt_approx(x));
  cw__ff p = cw__two_prod(s, s);
  return (s + CW__O(CW__O(x - p.hi) - p.lo) * (0.5f / s)) * scale;
}
CW__F float cw_safe_hypotf(float x, float y) {
  float a = cw__fabsf(x), b = cw__fabsf(y);
  if (a < b) { float t = a; a = b; b = t; }
  if (b == 0.0f || !cw__isfinitef(a)) return a;
  int e = cw__frexp_e(a);
  a = cw__ldexpf(a, -e);
  b = cw__ldexpf(b, -e);
  cw__ff s = cw__ff_add(cw__two_prod(a, a), cw__two_prod(b, b));
  float r = cw__opaque(cw__sqrt_approx(s.hi));
  cw__ff p = cw__two_prod(r, r);
  r += CW__O(CW__O(CW__O(s.hi - p.hi) - p.lo) + s.lo) * (0.5f / r);
  return cw__ldexpf(r, e);
}
CW__F float cw_safe_cbrtf(float x) {
  float ax = cw__fabsf(x);
  if (ax == 0.0f || !cw__isfinitef(x)) return x;
  float m = cw__frexp_m(ax);
  int e = cw__frexp_e(ax);
  int q = (e >= 0 ? e : e - 2) / 3, r = e - 3 * q;
  m = cw__ldexpf(m, r); /* m in [0.5, 4) */
  float y = 0.7f + 0.24f * m;
  for (int i = 0; i < 4; ++i) y = (y + y + m / (y * y)) * (1.0f / 3.0f);
  y = cw__opaque(y);
  cw__ff y2 = cw__two_prod(y, y);
  cw__ff y3 = cw__two_prod(y2.hi, y);
  y3.lo += y2.lo * y;
  y += CW__O(CW__O(m - y3.hi) - y3.lo) / (3.0f * y * y);
  y = cw__ldexpf(y, q);
  return x < 0.0f ? -y : y;
}

/* ------------------------------------------------------------- exp */
/* exp(r) - 1 - r for |r| <= 0.35 (Taylor to r^9). */
CW__F float cw__expm1_tail(float r) {
  float z = r * r;
  return z * (0.5f + r * (1.6666667e-01f + r * (4.1666668e-02f + r * (8.333334e-03f + r * (1.3888889e-03f +
              r * (1.984127e-04f + r * (2.4801588e-05f + r * 2.7557319e-06f)))))));
}
/* 2^k * exp(rh + rl), |rh| <= 0.35, as float-float. */
CW__F cw__ff cw__exp_core(float rh, float rl, int k) {
  float p = rh + cw__expm1_tail(rh);
  cw__ff y = cw__fast_two_sum(1.0f, p + rl * (1.0f + p));
  return cw__ff_make(cw__ldexpf(y.hi, k), cw__ldexpf(y.lo, k));
}
/* exp(xh + xl). */
CW__F cw__ff cw__exp_ff(float xh, float xl, int kadj) {
  if (xh < -104.0f) return cw__ff_make(0.0f, 0.0f);
  if (xh > 89.0f) xh = 89.0f; /* overflows: unspecified */
  float k = cw__rintf(xh * CW__INVLN2_H);
  float hi = xh - k * CW__LN2_EXP_H; /* exact */
  float lo = k * CW__LN2_EXP_L - xl;
  float rh = cw__opaque(hi - lo);
  return cw__exp_core(rh, CW__O(hi - rh) - lo, (int)k + kadj);
}
/* 2^(zh + zl). */
CW__F float cw__exp2_ff(float zh, float zl) {
  if (zh < -151.0f) return 0.0f;
  if (zh > 129.0f) zh = 129.0f;
  float k = cw__rintf(zh);
  cw__ff f = cw__fast_two_sum(zh - k, zl);
  cw__ff t = cw__two_prod(f.hi, CW__LN2_H);
  t = cw__fast_two_sum(t.hi, t.lo + (f.hi * CW__LN2_L + f.lo * CW__LN2_H));
  cw__ff y = cw__exp_core(t.hi, t.lo, (int)k);
  return y.hi + y.lo;
}
CW__F float cw_safe_expf(float x) {
  cw__ff y = cw__exp_ff(x, 0.0f, 0);
  return y.hi + y.lo;
}
CW__F float cw_safe_exp2f(float x) { return cw__exp2_ff(x, 0.0f); }
CW__F float cw_safe_expm1f(float x) {
  float ax = cw__fabsf(x);
  if (ax < 0.3465736f) return x + cw__expm1_tail(x);
  if (x < -17.4f) return -1.0f;
  if (x > 88.8f) x = 88.8f;
  float k = cw__rintf(x * CW__INVLN2_H);
  float hi = x - k * CW__LN2_EXP_H, lo = k * CW__LN2_EXP_L;
  float rh = cw__opaque(hi - lo), rl = CW__O(hi - rh) - lo;
  float p = rh + cw__expm1_tail(rh);
  float em = p + rl * (1.0f + p); /* exp(r) - 1 */
  int n = (int)k;
  float t = cw__ldexpf(1.0f, n);
  if (n > 24) return t * (1.0f + em) - 1.0f;
  return (t - 1.0f) + t * em; /* t - 1 and t * em are exact */
}

/* ------------------------------------------------------------- log */
/* log(x) for finite x > 0, as float-float accurate to about 2^-40. */
CW__F cw__ff cw__log_ff(float x) {
  float m = cw__frexp_m(x);
  int e = cw__frexp_e(x);
  if (m < 0.70710677f) {
    m += m;
    e -= 1;
  }
  float f = m - 1.0f; /* exact; log(x) = e log 2 + log1p(f) */
  /* s = f / (2 + f) as float-float; log1p(f) = 2s + 2s^3/3 + 2s^5/5 + ... */
  float dh = cw__opaque(2.0f + f), dl = CW__O(2.0f - dh) + f;
  float sh = cw__opaque(f / dh);
  cw__ff p = cw__two_prod(sh, dh);
  float sl = CW__O(CW__O(CW__O(f - p.hi) - p.lo) - sh * dl) / dh;
  cw__ff s2 = cw__two_prod(sh, sh);
  s2.lo += 2.0f * sh * sl;
  float z = s2.hi;
  cw__ff s3 = cw__two_prod(s2.hi, sh);
  s3.lo += s2.hi * sl + s2.lo * sh;
  cw__ff t = cw__ff_mul(s3, cw__ff_make(CW__TWO_THIRDS_H, CW__TWO_THIRDS_L)); /* 2s^3/3 */
  float tail = s3.hi * z * (0.4f + z * (2.857143e-01f + z * (2.2222222e-01f + z * (1.8181819e-01f +
               z * (1.5384616e-01f + z * 1.3333334e-01f)))));
  cw__ff h = cw__two_sum(sh + sh, t.hi);
  h = cw__fast_two_sum(h.hi, h.lo + ((sl + sl) + t.lo + tail));
  float fe = (float)e;
  cw__ff r = cw__two_sum(fe * CW__LN2_EXP_H, h.hi);
  return cw__fast_two_sum(r.hi, r.lo + (h.lo + fe * CW__LN2_EXP_L));
}
CW__F float cw_safe_logf(float x) {
  cw__ff l = cw__log_ff(x);
  return l.hi + l.lo;
}
CW__F float cw_safe_log2f(float x) {
  cw__ff l = cw__ff_mul(cw__log_ff(x), cw__ff_make(CW__INVLN2_H, CW__INVLN2_L));
  return l.hi + l.lo;
}
CW__F float cw_safe_log10f(float x) {
  cw__ff l = cw__ff_mul(cw__log_ff(x), cw__ff_make(CW__INVLN10_H, CW__INVLN10_L));
  return l.hi + l.lo;
}
CW__F float cw_safe_log1pf(float x) {
  float u = cw__opaque(1.0f + x);
  if (u == 1.0f) return x;
  float c = u > 2.0f ? 1.0f - CW__O(u - x) : x - CW__O(u - 1.0f); /* 1 + x = u + c exactly */
  cw__ff l = cw__log_ff(u);
  return l.hi + (l.lo + c / u);
}
/* x^y. For x < 0, y must be an integer. */
CW__F float cw_safe_powf(float x, float y) {
  if (y == 0.0f || x == 1.0f) return 1.0f;
  float ax = cw__fabsf(x);
  int neg = x < 0.0f && cw__fabsf(y) < 16777216.0f && ((int)y & 1);
  if (ax == 0.0f) return y > 0.0f ? (neg ? x : 0.0f) : 1.0f / ax;
  cw__ff l = cw__ff_mul(cw__log_ff(ax), cw__ff_make(CW__INVLN2_H, CW__INVLN2_L));
  cw__ff z = cw__ff_mulf(l, y);
  float r = cw__exp2_ff(z.hi, z.lo);
  return neg ? -r : r;
}

/* ------------------------------------------------------------- trig */
typedef struct cw__red { float hi, lo; int q; } cw__red;

/* x = (4n + q) pi/2 + r with |r| <= pi/4 (plus rounding): r as float-float.
 * Exact for every finite x: x is multiplied by 2/pi in 24-bit pieces, each
 * product exact as float-float, removing whole quadrants as they appear. */
CW__F cw__red cw__rem_pio2(float x) {
  cw__red R;
  float ax = cw__fabsf(x);
  if (ax <= 0.7853982f) {
    R.hi = x;
    R.lo = 0.0f;
    R.q = 0;
    return R;
  }
  int E = cw__frexp_e(ax) - 24; /* ax = M 2^E, M a 24-bit integer */
  int j0 = E <= 1 ? 0 : (E - 1 + 23) / 24 - 1;
  float sh = 0.0f, sl = 0.0f, q = 0.0f;
  for (int j = j0; j < j0 + 5; ++j) {
    cw__ff p = cw__two_prod(cw__ldexpf(ax, -24 * (j + 1)), cw__two_over_pi[j]);
    float ih = cw__rintf(p.hi), il = cw__rintf(p.lo);
    p.hi -= ih;
    p.lo -= il;
    q += (ih - 4.0f * cw__floorf(ih * 0.25f)) + (il - 4.0f * cw__floorf(il * 0.25f));
    cw__ff s = cw__two_sum(sh, p.hi);
    s = cw__fast_two_sum(s.hi, s.lo + (sl + p.lo));
    float is = cw__rintf(s.hi);
    q += is;
    s = cw__fast_two_sum(s.hi - is, s.lo);
    sh = s.hi;
    sl = s.lo;
  }
  cw__ff r = cw__ff_mul(cw__ff_make(sh, sl), cw__ff_make(CW__PIO2_H, CW__PIO2_L));
  int qi = (int)(q - 4.0f * cw__floorf(q * 0.25f));
  if (x < 0.0f) {
    R.hi = -r.hi;
    R.lo = -r.lo;
    R.q = (4 - qi) & 3;
  } else {
    R.hi = r.hi;
    R.lo = r.lo;
    R.q = qi & 3;
  }
  return R;
}
/* sin(rh + rl) and cos(rh + rl) for |rh| <= pi/4, as float-float. */
CW__F cw__ff cw__sin_k(float rh, float rl) {
  float z = rh * rh;
  float p = z * rh * (-1.6666667e-01f + z * (8.333334e-03f + z * (-1.984127e-04f + z * (2.7557319e-06f +
            z * (-2.5052108e-08f + z * 1.6059044e-10f)))));
  return cw__fast_two_sum(rh, p + rl * (1.0f - 0.5f * z));
}
CW__F cw__ff cw__cos_k(float rh, float rl) {
  cw__ff z = cw__two_prod(rh, rh);
  float hh = 0.5f * z.hi, hl = 0.5f * z.lo;
  float w = cw__opaque(1.0f - hh);
  float zz = z.hi;
  float q = zz * zz * (4.1666668e-02f + zz * (-1.3888889e-03f + zz * (2.4801588e-05f + zz * (-2.7557319e-07f +
            zz * 2.0876756e-09f))));
  return cw__fast_two_sum(w, CW__O(CW__O(CW__O(1.0f - w) - hh) - hl) + (q - rh * rl));
}
CW__F float cw_safe_sinf(float x) {
  cw__red r = cw__rem_pio2(x);
  cw__ff v = (r.q & 1) ? cw__cos_k(r.hi, r.lo) : cw__sin_k(r.hi, r.lo);
  float s = v.hi + v.lo;
  return (r.q & 2) ? -s : s;
}
CW__F float cw_safe_cosf(float x) {
  cw__red r = cw__rem_pio2(x);
  cw__ff v = (r.q & 1) ? cw__sin_k(r.hi, r.lo) : cw__cos_k(r.hi, r.lo);
  float c = v.hi + v.lo;
  return ((r.q + 1) & 2) ? -c : c;
}
CW__F void cw_safe_sincosf(float x, float *s, float *c) {
  cw__red r = cw__rem_pio2(x);
  cw__ff sv = cw__sin_k(r.hi, r.lo), cv = cw__cos_k(r.hi, r.lo);
  float sn = sv.hi + sv.lo, cs = cv.hi + cv.lo;
  float S = (r.q & 1) ? cs : sn, C = (r.q & 1) ? sn : cs;
  *s = (r.q & 2) ? -S : S;
  *c = ((r.q + 1) & 2) ? -C : C;
}
CW__F float cw_safe_tanf(float x) {
  cw__red r = cw__rem_pio2(x);
  cw__ff sv = cw__sin_k(r.hi, r.lo), cv = cw__cos_k(r.hi, r.lo);
  if (r.q & 1) return -cw__ff_div(cv, sv);
  return cw__ff_div(sv, cv);
}
/* sin(pi x), cos(pi x): exact reduction, as x - n/2 is exact. */
CW__F float cw__sinpi(float x) {
  float k = cw__rintf(x + x);
  float f = x - 0.5f * k; /* |f| <= 1/4 */
  cw__ff a = cw__ff_mulf(cw__ff_make(CW__PI_H, CW__PI_L), f);
  int q = (int)(k - 4.0f * cw__floorf(k * 0.25f));
  cw__ff v = (q & 1) ? cw__cos_k(a.hi, a.lo) : cw__sin_k(a.hi, a.lo);
  float s = v.hi + v.lo;
  return (q & 2) ? -s : s;
}

/* ------------------------------------------------------------- inverse trig */
/* atan(t) for 0 <= t <= 1, as float-float. */
CW__F cw__ff cw__atan01(float t) {
  float base_h = 0.0f, base_l = 0.0f, u = t;
  if (t > 0.41421357f) { /* atan(t) = pi/4 + atan((t - 1) / (t + 1)) */
    u = cw_safe_divf(t - 1.0f, t + 1.0f);
    base_h = 0.5f * CW__PIO2_H;
    base_l = 0.5f * CW__PIO2_L;
  }
  float z = u * u;
  float p = u * z * (-3.3333334e-01f + z * (0.2f + z * (-1.4285715e-01f + z * (1.1111111e-01f + z * (-9.090909e-02f +
            z * (7.692308e-02f + z * (-6.6666670e-02f + z * (5.882353e-02f + z * (-5.263158e-02f +
            z * (4.7619049e-02f + z * -4.347826e-02f))))))))));
  cw__ff a = cw__fast_two_sum(u, p);
  if (base_h == 0.0f) return a;
  cw__ff s = cw__two_sum(base_h, a.hi);
  return cw__fast_two_sum(s.hi, s.lo + (a.lo + base_l));
}
CW__F float cw_safe_atanf(float x) {
  float ax = cw__fabsf(x);
  cw__ff a;
  if (ax > 1.0f) {
    cw__ff b = cw__atan01(cw_safe_divf(1.0f, ax));
    cw__ff s = cw__two_sum(CW__PIO2_H, -b.hi);
    a = cw__fast_two_sum(s.hi, s.lo + (CW__PIO2_L - b.lo));
  } else {
    a = cw__atan01(ax);
  }
  float r = a.hi + a.lo;
  return x < 0.0f ? -r : r;
}
CW__F float cw_safe_atan2f(float y, float x) {
  float ax = cw__fabsf(x), ay = cw__fabsf(y);
  cw__ff a;
  if (ay == 0.0f && ax == 0.0f) {
    a = cw__ff_make(0.0f, 0.0f);
  } else if (ay <= ax) {
    a = cw__atan01(cw_safe_divf(ay, ax));
  } else {
    cw__ff b = cw__atan01(cw_safe_divf(ax, ay));
    cw__ff s = cw__two_sum(CW__PIO2_H, -b.hi);
    a = cw__fast_two_sum(s.hi, s.lo + (CW__PIO2_L - b.lo));
  }
  if (x < 0.0f) {
    cw__ff s = cw__two_sum(CW__PI_H, -a.hi);
    a = cw__fast_two_sum(s.hi, s.lo + (CW__PI_L - a.lo));
  }
  float r = a.hi + a.lo;
  return y < 0.0f ? -r : r;
}
/* asin(s) - s for |s| <= 0.5, given z = s * s. */
CW__F float cw__asin_tail(float s, float z) {
  return s * z * cw__horner(cw__asin_series, 13, z);
}
/* 2 asin(sqrt(z)) for 0 <= z <= 0.25, as float-float. */
CW__F cw__ff cw__two_asin_sqrt(float z) {
  float sh = cw_safe_sqrtf(z);
  cw__ff p = cw__two_prod(sh, sh);
  float sl = CW__O(CW__O(z - p.hi) - p.lo) * (0.5f / sh);
  cw__ff a = cw__fast_two_sum(sh, sl + cw__asin_tail(sh, z));
  return cw__ff_make(2.0f * a.hi, 2.0f * a.lo);
}
CW__F float cw_safe_asinf(float x) {
  float ax = cw__fabsf(x), r;
  if (ax <= 0.5f) {
    r = ax + cw__asin_tail(ax, ax * ax);
  } else { /* asin(x) = pi/2 - 2 asin(sqrt((1 - x) / 2)) */
    cw__ff b = cw__two_asin_sqrt((1.0f - ax) * 0.5f);
    cw__ff s = cw__two_sum(CW__PIO2_H, -b.hi);
    r = s.hi + (s.lo + (CW__PIO2_L - b.lo));
  }
  return x < 0.0f ? -r : r;
}
CW__F float cw_safe_acosf(float x) {
  float ax = cw__fabsf(x);
  if (ax <= 0.5f) { /* pi/2 - asin(x) */
    float a = x + cw__asin_tail(x, x * x);
    cw__ff s = cw__two_sum(CW__PIO2_H, -a);
    return s.hi + (s.lo + CW__PIO2_L);
  }
  cw__ff b = cw__two_asin_sqrt((1.0f - ax) * 0.5f);
  if (x > 0.0f) return b.hi + b.lo;
  cw__ff s = cw__two_sum(CW__PI_H, -b.hi); /* pi - 2 asin(sqrt((1 + x) / 2)) */
  return s.hi + (s.lo + (CW__PI_L - b.lo));
}

/* ------------------------------------------------------------- hyperbolic */
CW__F float cw_safe_sinhf(float x) {
  float ax = cw__fabsf(x), r;
  if (ax < 1.0f) {
    float z = ax * ax;
    r = ax + ax * z * (1.6666667e-01f + z * (8.333334e-03f + z * (1.984127e-04f + z * (2.7557319e-06f +
                       z * (2.5052108e-08f + z * (1.6059044e-10f + z * 7.6471636e-13f))))));
  } else if (ax < 9.0f) {
    cw__ff e = cw__exp_ff(ax, 0.0f, -1); /* e^x / 2 */
    float inv = 0.25f / (e.hi + e.lo);        /* e^-x / 2 */
    r = e.hi + (e.lo - inv);
  } else {
    cw__ff e = cw__exp_ff(ax, 0.0f, -1);
    r = e.hi + e.lo;
  }
  return x < 0.0f ? -r : r;
}
CW__F float cw_safe_coshf(float x) {
  float ax = cw__fabsf(x);
  cw__ff e = cw__exp_ff(ax, 0.0f, -1); /* e^x / 2 */
  if (ax >= 9.0f) return e.hi + e.lo;
  float inv = cw_safe_divf(0.25f, e.hi + e.lo);
  cw__ff s = cw__fast_two_sum(e.hi, inv);
  return s.hi + (s.lo + e.lo);
}
CW__F float cw_safe_tanhf(float x) {
  float ax = cw__fabsf(x), r;
  if (ax < 0.55f) {
    r = ax * cw__horner(cw__tanh_series, 13, ax * ax);
  } else if (ax < 9.1f) { /* 1 - 2 / (e^2x + 1) */
    cw__ff e = cw__exp_ff(ax + ax, 0.0f, 0);
    cw__ff d = cw__two_sum(e.hi, 1.0f);
    d = cw__fast_two_sum(d.hi, d.lo + e.lo);
    float t = cw__ff_div(cw__ff_make(2.0f, 0.0f), d);
    r = 1.0f - t;
  } else {
    r = 1.0f;
  }
  return x < 0.0f ? -r : r;
}
CW__F float cw_safe_asinhf(float x) {
  float ax = cw__fabsf(x), r;
  if (ax < 2.4414062e-04f) {
    r = ax;
  } else if (ax < 2.0f) { /* log1p(x + x^2 / (1 + sqrt(1 + x^2))) */
    float z = ax * ax;
    r = cw_safe_log1pf(ax + cw_safe_divf(z, 1.0f + cw_safe_sqrtf(1.0f + z)));
  } else if (ax < 4096.0f) {
    r = cw_safe_logf(ax + cw_safe_sqrtf(ax * ax + 1.0f));
  } else {
    cw__ff l = cw__log_ff(ax);
    r = l.hi + (l.lo + CW__LN2_H);
  }
  return x < 0.0f ? -r : r;
}
CW__F float cw_safe_acoshf(float x) {
  if (x < 2.0f) { /* log1p(t + sqrt(2t + t^2)), t = x - 1 */
    float t = x - 1.0f;
    return cw_safe_log1pf(t + cw_safe_sqrtf(t + t + t * t));
  }
  if (x < 4096.0f) return cw_safe_logf(x + cw_safe_sqrtf(x * x - 1.0f));
  cw__ff l = cw__log_ff(x);
  return l.hi + (l.lo + CW__LN2_H);
}
CW__F float cw_safe_atanhf(float x) {
  float ax = cw__fabsf(x), r;
  if (ax < 0.5f) r = 0.5f * cw_safe_log1pf(ax + ax + cw_safe_divf(2.0f * ax * ax, 1.0f - ax));
  else r = 0.5f * cw_safe_log1pf(cw_safe_divf(ax + ax, 1.0f - ax));
  return x < 0.0f ? -r : r;
}

/* ------------------------------------------------------------- erf, erfc */
/* erfc(x) for x >= 0: exp(-x^2) * g(x), g tabulated. */
CW__F float cw__erfc_pos(float x) {
  if (x >= 10.0f) return 0.0f;
  int i = (int)(x * (1.0f / CW__ERFC_W));
  float t = x - (CW__ERFC_LO + CW__ERFC_W * ((float)i + 0.5f));
  float g = cw__horner(&cw__erfc_g[i * (CW__ERFC_DEG + 1)], CW__ERFC_DEG + 1, t);
  cw__ff x2 = cw__two_prod(x, x);
  cw__ff e = cw__exp_ff(-x2.hi, -x2.lo, 0);
  return (e.hi + e.lo) * g;
}
CW__F float cw_safe_erff(float x) {
  float ax = cw__fabsf(x), r;
  if (ax < 1.0f) { /* 2/sqrt(pi) * sum (-1)^n x^(2n+1) / (n! (2n+1)) */
    float z = ax * ax;
    float p = z * (-3.3333334e-01f + z * (1.0e-01f + z * (-2.3809524e-02f + z * (4.6296297e-03f +
              z * (-7.5757578e-04f + z * (1.0683761e-04f + z * (-1.3227513e-05f + z * (1.4589169e-06f +
              z * (-1.4503853e-07f + z * (1.3122532e-08f + z * -1.0892725e-09f))))))))));
    cw__ff k = cw__ff_mulf(cw__ff_make(CW__INVSQRTPI2_H, CW__INVSQRTPI2_L), ax);
    r = k.hi + (k.lo + k.hi * p);
  } else {
    r = 1.0f - cw__erfc_pos(ax);
  }
  return x < 0.0f ? -r : r;
}
CW__F float cw_safe_erfcf(float x) {
  if (x >= 0.0f) return cw__erfc_pos(x);
  return 2.0f - cw__erfc_pos(-x);
}

/* ------------------------------------------------------------- gamma */
/* lgamma(x) = (x - 1)(x - 2) r(x) for 0.5 <= x <= 3. */
CW__F float cw__lgamma_05_3(float x) {
  float r;
  if (x < 1.0f) r = cw__horner(cw__lgr_05_1, 13, x - 0.75f);
  else if (x < 2.0f) r = cw__horner(cw__lgr_1_2, 13, x - 1.5f);
  else r = cw__horner(cw__lgr_2_3, 11, x - 2.5f);
  return ((x - 1.0f) * (x - 2.0f)) * r;
}
/* (x - 0.5) log x - x + log sqrt(2 pi) + 1/(12x) - ..., for x >= 8. */
CW__F cw__ff cw__stirling(float x) {
  cw__ff l = cw__log_ff(x);
  cw__ff a = cw__ff_mulf(l, x - 0.5f);
  a = cw__ff_add(a, cw__ff_make(-x, 0.0f));
  a = cw__ff_add(a, cw__ff_make(CW__LN_SQRT_2PI_H, CW__LN_SQRT_2PI_L));
  float w = 1.0f / x, w2 = w * w;
  float s = w * (8.3333336e-02f + w2 * (-2.7777778e-03f + w2 * (7.936508e-04f + w2 * -5.952381e-04f)));
  return cw__fast_two_sum(a.hi, a.lo + s);
}
CW__F float cw__lgamma_pos(float x) {
  if (x >= 8.0f) {
    cw__ff s = cw__stirling(x);
    return s.hi + s.lo;
  }
  if (x >= 3.0f) { /* lgamma(t) + log((t)(t+1)...(x-1)), t in [2, 3) */
    float t = x;
    cw__ff p = cw__ff_make(1.0f, 0.0f);
    while (t >= 3.0f) {
      t -= 1.0f;
      p = cw__ff_mulf(p, t);
    }
    cw__ff l = cw__log_ff(p.hi);
    return cw__lgamma_05_3(t) + (l.hi + (l.lo + p.lo / p.hi));
  }
  if (x >= 0.5f) return cw__lgamma_05_3(x);
  /* lgamma(x + 1) - log(x) */
  float r = cw__horner(cw__lgr_1_2, 13, x - 0.5f);
  cw__ff l = cw__log_ff(x);
  return (x * (x - 1.0f)) * r - l.hi - l.lo;
}
CW__F float cw_safe_lgammaf(float x) {
  if (x > 0.0f) return cw__lgamma_pos(x);
  /* reflection: log(pi / |sin(pi x)|) - lgamma(1 - x), with
   * lgamma(1 - x) = log(-x) + lgamma(-x) for x <= -0.5 */
  float s = cw__fabsf(cw__sinpi(x));
  cw__ff l = cw__log_ff(s);
  float g;
  if (x > -0.5f) {
    g = cw__lgamma_pos(1.0f - x);
  } else {
    cw__ff lx = cw__log_ff(-x);
    g = cw__lgamma_pos(-x) + (lx.hi + lx.lo);
  }
  return (CW__LNPI_H - l.hi) + (CW__LNPI_L - l.lo) - g;
}
/* Gamma(x) for x >= 0.5. */
CW__F float cw__tgamma_pos(float x) {
  if (x >= 10.0f) {
    if (x > 35.5f) x = 35.5f; /* overflows: unspecified */
    cw__ff s = cw__stirling(x);
    cw__ff e = cw__exp_ff(s.hi, s.lo, 0);
    return e.hi + e.lo;
  }
  if (x < 1.0f) return cw_safe_divf(cw__horner(cw__tgamma_1_2, 13, x - 0.5f), x);
  float t = x;
  cw__ff p = cw__ff_make(1.0f, 0.0f);
  while (t >= 2.0f) {
    t -= 1.0f;
    p = cw__ff_mulf(p, t);
  }
  float g = cw__horner(cw__tgamma_1_2, 13, t - 1.5f);
  cw__ff r = cw__ff_mulf(p, g);
  return r.hi + r.lo;
}
CW__F float cw_safe_tgammaf(float x) {
  if (x >= 0.5f) return cw__tgamma_pos(x);
  if (x > 0.0f) return cw_safe_divf(cw__horner(cw__tgamma_1_2, 13, x - 0.5f), x); /* Gamma(x + 1) / x */
  /* reflection: pi / (sin(pi x) Gamma(1 - x)), with Gamma(1 - x) = -x Gamma(-x)
   * for x <= -0.5, as 1 - x is not exact */
  cw__ff d;
  if (x > -0.5f) d = cw__ff_make(cw__tgamma_pos(1.0f - x), 0.0f);
  else d = cw__ff_mulf(cw__two_prod(-x, cw__tgamma_pos(-x)), 1.0f);
  d = cw__ff_mulf(d, cw__sinpi(x));
  return cw__ff_div(cw__ff_make(CW__PI_H, CW__PI_L), d);
}

#endif /* CW_MATH_H */
