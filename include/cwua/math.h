/*
 * cwua/math.h - math functions with the same documented accuracy in host and
 * device code.
 *
 * Every function here is __host__ __device__: one algorithm, written in C
 * using only operations that are exact or correctly rounded on both sides,
 * so the bound below holds on the CPU and on the GPU.
 *
 * Contract (both sides), following WebGPU's floating-point rules:
 *   - inputs are finite, normal floats, and so is the result; outside this
 *     domain (NaN, infinity, overflow, subnormal results) the result is
 *     unspecified, on the host too;
 *   - subnormal values may be flushed to zero;
 *   - errors are in ULP (units in the last place of the exact result):
 *       <= 1 ULP  cwua_sqrtf cwua_divf cwua_hypotf
 *       <= 2 ULP  cwua_expf exp2f expm1f logf log2f log10f log1pf powf
 *                 sinf cosf tanf sincosf (any finite argument)
 *       <= 4 ULP  all others (lgammaf: for x > 0)
 *     exact     cwua_roundf fmodf remainderf nextafterf fdimf, and the
 *               classification functions.
 *
 * <math.h> in device code: fabsf, floorf, ceilf, truncf, rintf, nearbyintf,
 * ldexpf, frexpf, modff, copysignf, fminf and fmaxf keep their C names (they
 * are exact on both sides for finite values). Any other <math.h> function is
 * a compile error in device code naming the cwua_ replacement.
 *
 * Note that C's '/' in device code is WGSL's division, accurate to 2.5 ULP,
 * while the host's is correctly rounded; use cwua_divf for matching results.
 *
 * Fast variants, cwua_fast_<name>f, are WGSL's built-in functions in device
 * code, with WGSL's bounds (for f32):
 *   sqrtf, rsqrtf (1/sqrt), divf      2.5 ULP (rsqrt: 2 ULP)
 *   sinf, cosf                        absolute 2^-11 for x in [-pi, pi], no
 *                                     bound outside
 *   tanf                              from sin(x) / cos(x)
 *   asinf, acosf                      absolute 6.8e-5 or the inherited bound
 *   atanf, atan2f                     4096 ULP
 *   expf, exp2f                       3 + 2|x| ULP
 *   logf, log2f                       absolute 2^-21 in [0.5, 2], else 3 ULP
 *   powf                              from exp2(y * log2(x)); x > 0 only
 *   sinhf coshf tanhf asinhf acoshf atanhf   from their exp/log formulas
 * On the host they are the accurate functions, which meet those bounds.
 *
 * Nothing here needs libm on the host. Host code compiled with -ffast-math
 * (or anything else that lets the compiler reorder floating-point
 * operations) loses these bounds.
 */
#ifndef CWUA_MATH_H
#define CWUA_MATH_H

#include <cwua.h>

#define CWUA__UNUSED __attribute__((unused))
#include <cwua/math_tables.h>

#define CWUA__F static inline __host__ __device__
#define CWUA__O(x) cwua__opaque(x)

/* ------------------------------------------------------------- exact helpers */
/* WGSL built-ins in device code; exact bit-level C on the host. */
#ifdef __CWUA_DEVICE__
CWUA__INTRINSIC("abs($0)") float cwua__fabsf(float x);
CWUA__INTRINSIC("trunc($0)") float cwua__truncf(float x);
CWUA__INTRINSIC("floor($0)") float cwua__floorf(float x);
CWUA__INTRINSIC("round($0)") float cwua__rintf(float x);
CWUA__INTRINSIC("ldexp($0, $1)") float cwua__ldexpf(float x, int n);
CWUA__INTRINSIC("frexp($0).fract") float cwua__frexp_m(float x);
CWUA__INTRINSIC("frexp($0).exp") int cwua__frexp_e(float x);
CWUA__INTRINSIC("sqrt($0)") float cwua__sqrt_approx(float x);
/* x, in a form the GPU compiler cannot see through. GPU drivers simplify
 * floating-point algebra ((a + b) - a becomes b), which WebGPU allows; the
 * float-float arithmetic below depends on exact rounding errors, so values
 * whose rounding matters pass through this. num_workgroups.x is below 2^31
 * (WebGPU allows at most 65535), so the OR adds nothing, but the compiler
 * cannot know that. */
CWUA__INTRINSIC("bitcast<f32>(bitcast<u32>($0) | (cw_num_workgroups.x >> 31u))") float cwua__opaque(float x);
#else
static inline float cwua__opaque(float x) { return x; } /* C compilers keep the order (without -ffast-math) */
static inline float cwua__fabsf(float x) { return cwua_uint_as_float(cwua_float_as_uint(x) & 0x7fffffffu); }
static inline float cwua__truncf(float x) {
  unsigned u = cwua_float_as_uint(x);
  int e = (int)((u >> 23) & 0xffu) - 127;
  if (e >= 23) return x;
  if (e < 0) return cwua_uint_as_float(u & 0x80000000u);
  return cwua_uint_as_float(u & ~(0x7fffffu >> e));
}
static inline float cwua__floorf(float x) {
  float t = cwua__truncf(x);
  return t > x ? t - 1.0f : t;
}
static inline float cwua__rintf(float x) { /* ties to even, like WGSL round */
  if (!(cwua__fabsf(x) < 8388608.0f)) return x;
  float c = x < 0.0f ? -8388608.0f : 8388608.0f;
  float r = (x + c) - c;
  return r == 0.0f ? x * 0.0f : r;
}
static inline float cwua__ldexpf(float x, int n) {
  if (n > 127) { x *= 1.7014118e+38f; n -= 127; if (n > 127) { x *= 1.7014118e+38f; n -= 127; } }
  if (n < -126) { x *= 1.1754944e-38f; n += 126; if (n < -126) { x *= 1.1754944e-38f; n += 126; } }
  if (n > 127) n = 127;
  if (n < -126) n = -126;
  return x * cwua_uint_as_float((unsigned)(n + 127) << 23);
}
static inline int cwua__frexp_e(float x) {
  unsigned u = cwua_float_as_uint(x);
  int e = (int)((u >> 23) & 0xffu);
  if (e == 0) {
    if ((u & 0x7fffffffu) == 0) return 0;
    return cwua__frexp_e(x * 33554432.0f) - 25; /* subnormal */
  }
  return e - 126;
}
static inline float cwua__frexp_m(float x) {
  if (x == 0.0f) return x;
  return cwua__ldexpf(x, -cwua__frexp_e(x));
}
static inline float cwua__sqrt_approx(float x) { /* within a few ULP; refined by the caller */
  if (!(x > 0.0f)) return x == 0.0f ? x : (x - x) / (x - x);
  float y = cwua_uint_as_float(0x1fbd1df5u + (cwua_float_as_uint(x) >> 1));
  for (int i = 0; i < 4; ++i) y = 0.5f * (y + x / y);
  return y;
}
#endif

/* ------------------------------------------------------------- float-float */
/* A value hi + lo with |lo| <= ulp(hi) / 2: about 48 bits. The splits use bit
 * masks rather than Veltkamp's multiply, so a compiler fusing a multiply and
 * an add (which WGSL allows) cannot break them. */
typedef struct cwua__ff { float hi, lo; } cwua__ff;

CWUA__F cwua__ff cwua__ff_make(float hi, float lo) {
  cwua__ff r;
  r.hi = hi;
  r.lo = lo;
  return r;
}
CWUA__F float cwua__split(float a) { return cwua_uint_as_float(cwua_float_as_uint(a) & 0xfffff000u); }
/* a * b exactly. */
CWUA__F cwua__ff cwua__two_prod(float a, float b) {
  float p = cwua__opaque(a * b);
  float ah = cwua__split(a), al = a - ah, bh = cwua__split(b), bl = b - bh;
  float e = CWUA__O(CWUA__O(CWUA__O(ah * bh - p) + ah * bl) + al * bh) + al * bl;
  return cwua__ff_make(p, e);
}
/* a + b exactly. */
CWUA__F cwua__ff cwua__two_sum(float a, float b) {
  float s = cwua__opaque(a + b);
  float bb = cwua__opaque(s - a);
  return cwua__ff_make(s, CWUA__O(a - CWUA__O(s - bb)) + (b - bb));
}
/* a + b exactly, given |a| >= |b|. */
CWUA__F cwua__ff cwua__fast_two_sum(float a, float b) {
  float s = cwua__opaque(a + b);
  return cwua__ff_make(s, b - CWUA__O(s - a));
}
CWUA__F cwua__ff cwua__ff_add(cwua__ff a, cwua__ff b) {
  cwua__ff s = cwua__two_sum(a.hi, b.hi);
  return cwua__fast_two_sum(s.hi, s.lo + (a.lo + b.lo));
}
CWUA__F cwua__ff cwua__ff_mul(cwua__ff a, cwua__ff b) {
  cwua__ff p = cwua__two_prod(a.hi, b.hi);
  return cwua__fast_two_sum(p.hi, p.lo + (a.hi * b.lo + a.lo * b.hi));
}
CWUA__F cwua__ff cwua__ff_mulf(cwua__ff a, float b) {
  cwua__ff p = cwua__two_prod(a.hi, b);
  return cwua__fast_two_sum(p.hi, p.lo + a.lo * b);
}
/* (a.hi + a.lo) / (b.hi + b.lo), rounded to float. */
CWUA__F float cwua__ff_div(cwua__ff a, cwua__ff b) {
  float q = cwua__opaque(a.hi / b.hi);
  cwua__ff p = cwua__two_prod(q, b.hi);
  float r = CWUA__O(CWUA__O(CWUA__O(a.hi - p.hi) - p.lo) + a.lo) - q * b.lo;
  return q + r / b.hi;
}
CWUA__F float cwua__horner(const float *c, int n, float x) { /* c[0] x^(n-1) + ... + c[n-1] */
  float p = c[0];
  for (int i = 1; i < n; ++i) p = p * x + c[i];
  return p;
}

/* ------------------------------------------------------------- classification */
/* Bit tests: reliable for values loaded from memory; for computed values
 * WebGPU's finite-math rules apply. */
CWUA__F int cwua_isnanf(float x) { return (cwua_float_as_uint(x) & 0x7fffffffu) > 0x7f800000u; }
CWUA__F int cwua_isinff(float x) { return (cwua_float_as_uint(x) & 0x7fffffffu) == 0x7f800000u; }
CWUA__F int cwua_isfinitef(float x) { return (cwua_float_as_uint(x) & 0x7fffffffu) < 0x7f800000u; }
CWUA__F int cwua_signbitf(float x) { return (int)(cwua_float_as_uint(x) >> 31); }

/* ------------------------------------------------------------- exact functions */
/* Rounds half-way cases away from zero, as C's roundf. */
CWUA__F float cwua_roundf(float x) {
  float t = cwua__truncf(x);
  if (cwua__fabsf(x - t) >= 0.5f) t += x < 0.0f ? -1.0f : 1.0f;
  return t;
}
CWUA__F float cwua_fdimf(float x, float y) { return x > y ? x - y : 0.0f; }
CWUA__F float cwua_nextafterf(float x, float y) {
  if (x == y) return y;
  if (x == 0.0f) return cwua_uint_as_float((cwua_float_as_uint(y) & 0x80000000u) | 1u);
  unsigned u = cwua_float_as_uint(x);
  u = ((x < y) == (x > 0.0f)) ? u + 1u : u - 1u;
  return cwua_uint_as_float(u);
}
/* x - n * y with n = trunc(x / y), computed exactly. */
CWUA__F float cwua_fmodf(float x, float y) {
  float ax = cwua__fabsf(x), ay = cwua__fabsf(y);
  if (ay == 0.0f || !cwua_isfinitef(x)) return x * 0.0f;
  int ey = cwua__frexp_e(ay);
  for (int i = 0; i < 300 && ax >= ay; ++i) {
    float t = cwua__ldexpf(ay, cwua__frexp_e(ax) - ey);
    if (t > ax) t *= 0.5f;
    ax -= t; /* exact: t <= ax < 2t */
  }
  return x < 0.0f ? -ax : ax;
}
/* x - n * y with n = x / y rounded to nearest, ties to even; exact. */
CWUA__F float cwua_remainderf(float x, float y) {
  float ay = cwua__fabsf(y);
  float r = cwua_fmodf(cwua__fabsf(x), ay + ay);
  int odd = 0;
  if (r >= ay) {
    r -= ay;
    odd = 1;
  }
  if (r + r > ay || (r + r == ay && odd)) r -= ay;
  return x < 0.0f ? -r : r;
}

/* ------------------------------------------------------------- sqrt, div, hypot */
CWUA__F float cwua_divf(float a, float b) {
  float q = cwua__opaque(a / b);
  cwua__ff p = cwua__two_prod(q, b);
  return q + CWUA__O(CWUA__O(a - p.hi) - p.lo) / b;
}
CWUA__F float cwua_sqrtf(float x) {
  if (!(x > 0.0f)) return cwua__sqrt_approx(x);
  float scale = 1.0f;
  if (x > 8.507059e+37f) { x *= 0.25f; scale = 2.0f; }
  else if (x < 7.888609e-31f) { x *= 1.6777216e+07f; scale = 2.4414062e-04f; }
  float s = cwua__opaque(cwua__sqrt_approx(x));
  cwua__ff p = cwua__two_prod(s, s);
  return (s + CWUA__O(CWUA__O(x - p.hi) - p.lo) * (0.5f / s)) * scale;
}
CWUA__F float cwua_hypotf(float x, float y) {
  float a = cwua__fabsf(x), b = cwua__fabsf(y);
  if (a < b) { float t = a; a = b; b = t; }
  if (b == 0.0f || !cwua_isfinitef(a)) return a;
  int e = cwua__frexp_e(a);
  a = cwua__ldexpf(a, -e);
  b = cwua__ldexpf(b, -e);
  cwua__ff s = cwua__ff_add(cwua__two_prod(a, a), cwua__two_prod(b, b));
  float r = cwua__opaque(cwua__sqrt_approx(s.hi));
  cwua__ff p = cwua__two_prod(r, r);
  r += CWUA__O(CWUA__O(CWUA__O(s.hi - p.hi) - p.lo) + s.lo) * (0.5f / r);
  return cwua__ldexpf(r, e);
}
CWUA__F float cwua_cbrtf(float x) {
  float ax = cwua__fabsf(x);
  if (ax == 0.0f || !cwua_isfinitef(x)) return x;
  float m = cwua__frexp_m(ax);
  int e = cwua__frexp_e(ax);
  int q = (e >= 0 ? e : e - 2) / 3, r = e - 3 * q;
  m = cwua__ldexpf(m, r); /* m in [0.5, 4) */
  float y = 0.7f + 0.24f * m;
  for (int i = 0; i < 4; ++i) y = (y + y + m / (y * y)) * (1.0f / 3.0f);
  y = cwua__opaque(y);
  cwua__ff y2 = cwua__two_prod(y, y);
  cwua__ff y3 = cwua__two_prod(y2.hi, y);
  y3.lo += y2.lo * y;
  y += CWUA__O(CWUA__O(m - y3.hi) - y3.lo) / (3.0f * y * y);
  y = cwua__ldexpf(y, q);
  return x < 0.0f ? -y : y;
}

/* ------------------------------------------------------------- exp */
/* exp(r) - 1 - r for |r| <= 0.35 (Taylor to r^9). */
CWUA__F float cwua__expm1_tail(float r) {
  float z = r * r;
  return z * (0.5f + r * (1.6666667e-01f + r * (4.1666668e-02f + r * (8.333334e-03f + r * (1.3888889e-03f +
              r * (1.984127e-04f + r * (2.4801588e-05f + r * 2.7557319e-06f)))))));
}
/* 2^k * exp(rh + rl), |rh| <= 0.35, as float-float. */
CWUA__F cwua__ff cwua__exp_core(float rh, float rl, int k) {
  float p = rh + cwua__expm1_tail(rh);
  cwua__ff y = cwua__fast_two_sum(1.0f, p + rl * (1.0f + p));
  return cwua__ff_make(cwua__ldexpf(y.hi, k), cwua__ldexpf(y.lo, k));
}
/* exp(xh + xl). */
CWUA__F cwua__ff cwua__exp_ff(float xh, float xl, int kadj) {
  if (xh < -104.0f) return cwua__ff_make(0.0f, 0.0f);
  if (xh > 89.0f) xh = 89.0f; /* overflows: unspecified */
  float k = cwua__rintf(xh * CWUA__INVLN2_H);
  float hi = xh - k * CWUA__LN2_EXP_H; /* exact */
  float lo = k * CWUA__LN2_EXP_L - xl;
  float rh = cwua__opaque(hi - lo);
  return cwua__exp_core(rh, CWUA__O(hi - rh) - lo, (int)k + kadj);
}
/* 2^(zh + zl). */
CWUA__F float cwua__exp2_ff(float zh, float zl) {
  if (zh < -151.0f) return 0.0f;
  if (zh > 129.0f) zh = 129.0f;
  float k = cwua__rintf(zh);
  cwua__ff f = cwua__fast_two_sum(zh - k, zl);
  cwua__ff t = cwua__two_prod(f.hi, CWUA__LN2_H);
  t = cwua__fast_two_sum(t.hi, t.lo + (f.hi * CWUA__LN2_L + f.lo * CWUA__LN2_H));
  cwua__ff y = cwua__exp_core(t.hi, t.lo, (int)k);
  return y.hi + y.lo;
}
CWUA__F float cwua_expf(float x) {
  cwua__ff y = cwua__exp_ff(x, 0.0f, 0);
  return y.hi + y.lo;
}
CWUA__F float cwua_exp2f(float x) { return cwua__exp2_ff(x, 0.0f); }
CWUA__F float cwua_expm1f(float x) {
  float ax = cwua__fabsf(x);
  if (ax < 0.3465736f) return x + cwua__expm1_tail(x);
  if (x < -17.4f) return -1.0f;
  if (x > 88.8f) x = 88.8f;
  float k = cwua__rintf(x * CWUA__INVLN2_H);
  float hi = x - k * CWUA__LN2_EXP_H, lo = k * CWUA__LN2_EXP_L;
  float rh = cwua__opaque(hi - lo), rl = CWUA__O(hi - rh) - lo;
  float p = rh + cwua__expm1_tail(rh);
  float em = p + rl * (1.0f + p); /* exp(r) - 1 */
  int n = (int)k;
  float t = cwua__ldexpf(1.0f, n);
  if (n > 24) return t * (1.0f + em) - 1.0f;
  return (t - 1.0f) + t * em; /* t - 1 and t * em are exact */
}

/* ------------------------------------------------------------- log */
/* log(x) for finite x > 0, as float-float accurate to about 2^-40. */
CWUA__F cwua__ff cwua__log_ff(float x) {
  float m = cwua__frexp_m(x);
  int e = cwua__frexp_e(x);
  if (m < 0.70710677f) {
    m += m;
    e -= 1;
  }
  float f = m - 1.0f; /* exact; log(x) = e log 2 + log1p(f) */
  /* s = f / (2 + f) as float-float; log1p(f) = 2s + 2s^3/3 + 2s^5/5 + ... */
  float dh = cwua__opaque(2.0f + f), dl = CWUA__O(2.0f - dh) + f;
  float sh = cwua__opaque(f / dh);
  cwua__ff p = cwua__two_prod(sh, dh);
  float sl = CWUA__O(CWUA__O(CWUA__O(f - p.hi) - p.lo) - sh * dl) / dh;
  cwua__ff s2 = cwua__two_prod(sh, sh);
  s2.lo += 2.0f * sh * sl;
  float z = s2.hi;
  cwua__ff s3 = cwua__two_prod(s2.hi, sh);
  s3.lo += s2.hi * sl + s2.lo * sh;
  cwua__ff t = cwua__ff_mul(s3, cwua__ff_make(CWUA__TWO_THIRDS_H, CWUA__TWO_THIRDS_L)); /* 2s^3/3 */
  float tail = s3.hi * z * (0.4f + z * (2.857143e-01f + z * (2.2222222e-01f + z * (1.8181819e-01f +
               z * (1.5384616e-01f + z * 1.3333334e-01f)))));
  cwua__ff h = cwua__two_sum(sh + sh, t.hi);
  h = cwua__fast_two_sum(h.hi, h.lo + ((sl + sl) + t.lo + tail));
  float fe = (float)e;
  cwua__ff r = cwua__two_sum(fe * CWUA__LN2_EXP_H, h.hi);
  return cwua__fast_two_sum(r.hi, r.lo + (h.lo + fe * CWUA__LN2_EXP_L));
}
CWUA__F float cwua_logf(float x) {
  cwua__ff l = cwua__log_ff(x);
  return l.hi + l.lo;
}
CWUA__F float cwua_log2f(float x) {
  cwua__ff l = cwua__ff_mul(cwua__log_ff(x), cwua__ff_make(CWUA__INVLN2_H, CWUA__INVLN2_L));
  return l.hi + l.lo;
}
CWUA__F float cwua_log10f(float x) {
  cwua__ff l = cwua__ff_mul(cwua__log_ff(x), cwua__ff_make(CWUA__INVLN10_H, CWUA__INVLN10_L));
  return l.hi + l.lo;
}
CWUA__F float cwua_log1pf(float x) {
  float u = cwua__opaque(1.0f + x);
  if (u == 1.0f) return x;
  float c = u > 2.0f ? 1.0f - CWUA__O(u - x) : x - CWUA__O(u - 1.0f); /* 1 + x = u + c exactly */
  cwua__ff l = cwua__log_ff(u);
  return l.hi + (l.lo + c / u);
}
/* x^y. For x < 0, y must be an integer. */
CWUA__F float cwua_powf(float x, float y) {
  if (y == 0.0f || x == 1.0f) return 1.0f;
  float ax = cwua__fabsf(x);
  int neg = x < 0.0f && cwua__fabsf(y) < 16777216.0f && ((int)y & 1);
  if (ax == 0.0f) return y > 0.0f ? (neg ? x : 0.0f) : 1.0f / ax;
  cwua__ff l = cwua__ff_mul(cwua__log_ff(ax), cwua__ff_make(CWUA__INVLN2_H, CWUA__INVLN2_L));
  cwua__ff z = cwua__ff_mulf(l, y);
  float r = cwua__exp2_ff(z.hi, z.lo);
  return neg ? -r : r;
}

/* ------------------------------------------------------------- trig */
typedef struct cwua__red { float hi, lo; int q; } cwua__red;

/* x = (4n + q) pi/2 + r with |r| <= pi/4 (plus rounding): r as float-float.
 * Exact for every finite x: x is multiplied by 2/pi in 24-bit pieces, each
 * product exact as float-float, removing whole quadrants as they appear. */
CWUA__F cwua__red cwua__rem_pio2(float x) {
  cwua__red R;
  float ax = cwua__fabsf(x);
  if (ax <= 0.7853982f) {
    R.hi = x;
    R.lo = 0.0f;
    R.q = 0;
    return R;
  }
  int E = cwua__frexp_e(ax) - 24; /* ax = M 2^E, M a 24-bit integer */
  int j0 = E <= 1 ? 0 : (E - 1 + 23) / 24 - 1;
  float sh = 0.0f, sl = 0.0f, q = 0.0f;
  for (int j = j0; j < j0 + 5; ++j) {
    cwua__ff p = cwua__two_prod(cwua__ldexpf(ax, -24 * (j + 1)), cwua__two_over_pi[j]);
    float ih = cwua__rintf(p.hi), il = cwua__rintf(p.lo);
    p.hi -= ih;
    p.lo -= il;
    q += (ih - 4.0f * cwua__floorf(ih * 0.25f)) + (il - 4.0f * cwua__floorf(il * 0.25f));
    cwua__ff s = cwua__two_sum(sh, p.hi);
    s = cwua__fast_two_sum(s.hi, s.lo + (sl + p.lo));
    float is = cwua__rintf(s.hi);
    q += is;
    s = cwua__fast_two_sum(s.hi - is, s.lo);
    sh = s.hi;
    sl = s.lo;
  }
  cwua__ff r = cwua__ff_mul(cwua__ff_make(sh, sl), cwua__ff_make(CWUA__PIO2_H, CWUA__PIO2_L));
  int qi = (int)(q - 4.0f * cwua__floorf(q * 0.25f));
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
CWUA__F cwua__ff cwua__sin_k(float rh, float rl) {
  float z = rh * rh;
  float p = z * rh * (-1.6666667e-01f + z * (8.333334e-03f + z * (-1.984127e-04f + z * (2.7557319e-06f +
            z * (-2.5052108e-08f + z * 1.6059044e-10f)))));
  return cwua__fast_two_sum(rh, p + rl * (1.0f - 0.5f * z));
}
CWUA__F cwua__ff cwua__cos_k(float rh, float rl) {
  cwua__ff z = cwua__two_prod(rh, rh);
  float hh = 0.5f * z.hi, hl = 0.5f * z.lo;
  float w = cwua__opaque(1.0f - hh);
  float zz = z.hi;
  float q = zz * zz * (4.1666668e-02f + zz * (-1.3888889e-03f + zz * (2.4801588e-05f + zz * (-2.7557319e-07f +
            zz * 2.0876756e-09f))));
  return cwua__fast_two_sum(w, CWUA__O(CWUA__O(CWUA__O(1.0f - w) - hh) - hl) + (q - rh * rl));
}
CWUA__F float cwua_sinf(float x) {
  cwua__red r = cwua__rem_pio2(x);
  cwua__ff v = (r.q & 1) ? cwua__cos_k(r.hi, r.lo) : cwua__sin_k(r.hi, r.lo);
  float s = v.hi + v.lo;
  return (r.q & 2) ? -s : s;
}
CWUA__F float cwua_cosf(float x) {
  cwua__red r = cwua__rem_pio2(x);
  cwua__ff v = (r.q & 1) ? cwua__sin_k(r.hi, r.lo) : cwua__cos_k(r.hi, r.lo);
  float c = v.hi + v.lo;
  return ((r.q + 1) & 2) ? -c : c;
}
CWUA__F void cwua_sincosf(float x, float *s, float *c) {
  cwua__red r = cwua__rem_pio2(x);
  cwua__ff sv = cwua__sin_k(r.hi, r.lo), cv = cwua__cos_k(r.hi, r.lo);
  float sn = sv.hi + sv.lo, cs = cv.hi + cv.lo;
  float S = (r.q & 1) ? cs : sn, C = (r.q & 1) ? sn : cs;
  *s = (r.q & 2) ? -S : S;
  *c = ((r.q + 1) & 2) ? -C : C;
}
CWUA__F float cwua_tanf(float x) {
  cwua__red r = cwua__rem_pio2(x);
  cwua__ff sv = cwua__sin_k(r.hi, r.lo), cv = cwua__cos_k(r.hi, r.lo);
  if (r.q & 1) return -cwua__ff_div(cv, sv);
  return cwua__ff_div(sv, cv);
}
/* sin(pi x), cos(pi x): exact reduction, as x - n/2 is exact. */
CWUA__F float cwua__sinpi(float x) {
  float k = cwua__rintf(x + x);
  float f = x - 0.5f * k; /* |f| <= 1/4 */
  cwua__ff a = cwua__ff_mulf(cwua__ff_make(CWUA__PI_H, CWUA__PI_L), f);
  int q = (int)(k - 4.0f * cwua__floorf(k * 0.25f));
  cwua__ff v = (q & 1) ? cwua__cos_k(a.hi, a.lo) : cwua__sin_k(a.hi, a.lo);
  float s = v.hi + v.lo;
  return (q & 2) ? -s : s;
}

/* ------------------------------------------------------------- inverse trig */
/* atan(t) for 0 <= t <= 1, as float-float. */
CWUA__F cwua__ff cwua__atan01(float t) {
  float base_h = 0.0f, base_l = 0.0f, u = t;
  if (t > 0.41421357f) { /* atan(t) = pi/4 + atan((t - 1) / (t + 1)) */
    u = cwua_divf(t - 1.0f, t + 1.0f);
    base_h = 0.5f * CWUA__PIO2_H;
    base_l = 0.5f * CWUA__PIO2_L;
  }
  float z = u * u;
  float p = u * z * (-3.3333334e-01f + z * (0.2f + z * (-1.4285715e-01f + z * (1.1111111e-01f + z * (-9.090909e-02f +
            z * (7.692308e-02f + z * (-6.6666670e-02f + z * (5.882353e-02f + z * (-5.263158e-02f +
            z * (4.7619049e-02f + z * -4.347826e-02f))))))))));
  cwua__ff a = cwua__fast_two_sum(u, p);
  if (base_h == 0.0f) return a;
  cwua__ff s = cwua__two_sum(base_h, a.hi);
  return cwua__fast_two_sum(s.hi, s.lo + (a.lo + base_l));
}
CWUA__F float cwua_atanf(float x) {
  float ax = cwua__fabsf(x);
  cwua__ff a;
  if (ax > 1.0f) {
    cwua__ff b = cwua__atan01(cwua_divf(1.0f, ax));
    cwua__ff s = cwua__two_sum(CWUA__PIO2_H, -b.hi);
    a = cwua__fast_two_sum(s.hi, s.lo + (CWUA__PIO2_L - b.lo));
  } else {
    a = cwua__atan01(ax);
  }
  float r = a.hi + a.lo;
  return x < 0.0f ? -r : r;
}
CWUA__F float cwua_atan2f(float y, float x) {
  float ax = cwua__fabsf(x), ay = cwua__fabsf(y);
  cwua__ff a;
  if (ay == 0.0f && ax == 0.0f) {
    a = cwua__ff_make(0.0f, 0.0f);
  } else if (ay <= ax) {
    a = cwua__atan01(cwua_divf(ay, ax));
  } else {
    cwua__ff b = cwua__atan01(cwua_divf(ax, ay));
    cwua__ff s = cwua__two_sum(CWUA__PIO2_H, -b.hi);
    a = cwua__fast_two_sum(s.hi, s.lo + (CWUA__PIO2_L - b.lo));
  }
  if (x < 0.0f) {
    cwua__ff s = cwua__two_sum(CWUA__PI_H, -a.hi);
    a = cwua__fast_two_sum(s.hi, s.lo + (CWUA__PI_L - a.lo));
  }
  float r = a.hi + a.lo;
  return y < 0.0f ? -r : r;
}
/* asin(s) - s for |s| <= 0.5, given z = s * s. */
CWUA__F float cwua__asin_tail(float s, float z) {
  return s * z * cwua__horner(cwua__asin_series, 13, z);
}
/* 2 asin(sqrt(z)) for 0 <= z <= 0.25, as float-float. */
CWUA__F cwua__ff cwua__two_asin_sqrt(float z) {
  float sh = cwua_sqrtf(z);
  cwua__ff p = cwua__two_prod(sh, sh);
  float sl = CWUA__O(CWUA__O(z - p.hi) - p.lo) * (0.5f / sh);
  cwua__ff a = cwua__fast_two_sum(sh, sl + cwua__asin_tail(sh, z));
  return cwua__ff_make(2.0f * a.hi, 2.0f * a.lo);
}
CWUA__F float cwua_asinf(float x) {
  float ax = cwua__fabsf(x), r;
  if (ax <= 0.5f) {
    r = ax + cwua__asin_tail(ax, ax * ax);
  } else { /* asin(x) = pi/2 - 2 asin(sqrt((1 - x) / 2)) */
    cwua__ff b = cwua__two_asin_sqrt((1.0f - ax) * 0.5f);
    cwua__ff s = cwua__two_sum(CWUA__PIO2_H, -b.hi);
    r = s.hi + (s.lo + (CWUA__PIO2_L - b.lo));
  }
  return x < 0.0f ? -r : r;
}
CWUA__F float cwua_acosf(float x) {
  float ax = cwua__fabsf(x);
  if (ax <= 0.5f) { /* pi/2 - asin(x) */
    float a = x + cwua__asin_tail(x, x * x);
    cwua__ff s = cwua__two_sum(CWUA__PIO2_H, -a);
    return s.hi + (s.lo + CWUA__PIO2_L);
  }
  cwua__ff b = cwua__two_asin_sqrt((1.0f - ax) * 0.5f);
  if (x > 0.0f) return b.hi + b.lo;
  cwua__ff s = cwua__two_sum(CWUA__PI_H, -b.hi); /* pi - 2 asin(sqrt((1 + x) / 2)) */
  return s.hi + (s.lo + (CWUA__PI_L - b.lo));
}

/* ------------------------------------------------------------- hyperbolic */
CWUA__F float cwua_sinhf(float x) {
  float ax = cwua__fabsf(x), r;
  if (ax < 1.0f) {
    float z = ax * ax;
    r = ax + ax * z * (1.6666667e-01f + z * (8.333334e-03f + z * (1.984127e-04f + z * (2.7557319e-06f +
                       z * (2.5052108e-08f + z * (1.6059044e-10f + z * 7.6471636e-13f))))));
  } else if (ax < 9.0f) {
    cwua__ff e = cwua__exp_ff(ax, 0.0f, -1); /* e^x / 2 */
    float inv = 0.25f / (e.hi + e.lo);        /* e^-x / 2 */
    r = e.hi + (e.lo - inv);
  } else {
    cwua__ff e = cwua__exp_ff(ax, 0.0f, -1);
    r = e.hi + e.lo;
  }
  return x < 0.0f ? -r : r;
}
CWUA__F float cwua_coshf(float x) {
  float ax = cwua__fabsf(x);
  cwua__ff e = cwua__exp_ff(ax, 0.0f, -1); /* e^x / 2 */
  if (ax >= 9.0f) return e.hi + e.lo;
  float inv = cwua_divf(0.25f, e.hi + e.lo);
  cwua__ff s = cwua__fast_two_sum(e.hi, inv);
  return s.hi + (s.lo + e.lo);
}
CWUA__F float cwua_tanhf(float x) {
  float ax = cwua__fabsf(x), r;
  if (ax < 0.55f) {
    r = ax * cwua__horner(cwua__tanh_series, 13, ax * ax);
  } else if (ax < 9.1f) { /* 1 - 2 / (e^2x + 1) */
    cwua__ff e = cwua__exp_ff(ax + ax, 0.0f, 0);
    cwua__ff d = cwua__two_sum(e.hi, 1.0f);
    d = cwua__fast_two_sum(d.hi, d.lo + e.lo);
    float t = cwua__ff_div(cwua__ff_make(2.0f, 0.0f), d);
    r = 1.0f - t;
  } else {
    r = 1.0f;
  }
  return x < 0.0f ? -r : r;
}
CWUA__F float cwua_asinhf(float x) {
  float ax = cwua__fabsf(x), r;
  if (ax < 2.4414062e-04f) {
    r = ax;
  } else if (ax < 2.0f) { /* log1p(x + x^2 / (1 + sqrt(1 + x^2))) */
    float z = ax * ax;
    r = cwua_log1pf(ax + cwua_divf(z, 1.0f + cwua_sqrtf(1.0f + z)));
  } else if (ax < 4096.0f) {
    r = cwua_logf(ax + cwua_sqrtf(ax * ax + 1.0f));
  } else {
    cwua__ff l = cwua__log_ff(ax);
    r = l.hi + (l.lo + CWUA__LN2_H);
  }
  return x < 0.0f ? -r : r;
}
CWUA__F float cwua_acoshf(float x) {
  if (x < 2.0f) { /* log1p(t + sqrt(2t + t^2)), t = x - 1 */
    float t = x - 1.0f;
    return cwua_log1pf(t + cwua_sqrtf(t + t + t * t));
  }
  if (x < 4096.0f) return cwua_logf(x + cwua_sqrtf(x * x - 1.0f));
  cwua__ff l = cwua__log_ff(x);
  return l.hi + (l.lo + CWUA__LN2_H);
}
CWUA__F float cwua_atanhf(float x) {
  float ax = cwua__fabsf(x), r;
  if (ax < 0.5f) r = 0.5f * cwua_log1pf(ax + ax + cwua_divf(2.0f * ax * ax, 1.0f - ax));
  else r = 0.5f * cwua_log1pf(cwua_divf(ax + ax, 1.0f - ax));
  return x < 0.0f ? -r : r;
}

/* ------------------------------------------------------------- erf, erfc */
/* erfc(x) for x >= 0: exp(-x^2) * g(x), g tabulated. */
CWUA__F float cwua__erfc_pos(float x) {
  if (x >= 10.0f) return 0.0f;
  int i = (int)(x * (1.0f / CWUA__ERFC_W));
  float t = x - (CWUA__ERFC_LO + CWUA__ERFC_W * ((float)i + 0.5f));
  float g = cwua__horner(&cwua__erfc_g[i * (CWUA__ERFC_DEG + 1)], CWUA__ERFC_DEG + 1, t);
  cwua__ff x2 = cwua__two_prod(x, x);
  cwua__ff e = cwua__exp_ff(-x2.hi, -x2.lo, 0);
  return (e.hi + e.lo) * g;
}
CWUA__F float cwua_erff(float x) {
  float ax = cwua__fabsf(x), r;
  if (ax < 1.0f) { /* 2/sqrt(pi) * sum (-1)^n x^(2n+1) / (n! (2n+1)) */
    float z = ax * ax;
    float p = z * (-3.3333334e-01f + z * (1.0e-01f + z * (-2.3809524e-02f + z * (4.6296297e-03f +
              z * (-7.5757578e-04f + z * (1.0683761e-04f + z * (-1.3227513e-05f + z * (1.4589169e-06f +
              z * (-1.4503853e-07f + z * (1.3122532e-08f + z * -1.0892725e-09f))))))))));
    cwua__ff k = cwua__ff_mulf(cwua__ff_make(CWUA__INVSQRTPI2_H, CWUA__INVSQRTPI2_L), ax);
    r = k.hi + (k.lo + k.hi * p);
  } else {
    r = 1.0f - cwua__erfc_pos(ax);
  }
  return x < 0.0f ? -r : r;
}
CWUA__F float cwua_erfcf(float x) {
  if (x >= 0.0f) return cwua__erfc_pos(x);
  return 2.0f - cwua__erfc_pos(-x);
}

/* ------------------------------------------------------------- gamma */
/* lgamma(x) = (x - 1)(x - 2) r(x) for 0.5 <= x <= 3. */
CWUA__F float cwua__lgamma_05_3(float x) {
  float r;
  if (x < 1.0f) r = cwua__horner(cwua__lgr_05_1, 13, x - 0.75f);
  else if (x < 2.0f) r = cwua__horner(cwua__lgr_1_2, 13, x - 1.5f);
  else r = cwua__horner(cwua__lgr_2_3, 11, x - 2.5f);
  return ((x - 1.0f) * (x - 2.0f)) * r;
}
/* (x - 0.5) log x - x + log sqrt(2 pi) + 1/(12x) - ..., for x >= 8. */
CWUA__F cwua__ff cwua__stirling(float x) {
  cwua__ff l = cwua__log_ff(x);
  cwua__ff a = cwua__ff_mulf(l, x - 0.5f);
  a = cwua__ff_add(a, cwua__ff_make(-x, 0.0f));
  a = cwua__ff_add(a, cwua__ff_make(CWUA__LN_SQRT_2PI_H, CWUA__LN_SQRT_2PI_L));
  float w = 1.0f / x, w2 = w * w;
  float s = w * (8.3333336e-02f + w2 * (-2.7777778e-03f + w2 * (7.936508e-04f + w2 * -5.952381e-04f)));
  return cwua__fast_two_sum(a.hi, a.lo + s);
}
CWUA__F float cwua__lgamma_pos(float x) {
  if (x >= 8.0f) {
    cwua__ff s = cwua__stirling(x);
    return s.hi + s.lo;
  }
  if (x >= 3.0f) { /* lgamma(t) + log((t)(t+1)...(x-1)), t in [2, 3) */
    float t = x;
    cwua__ff p = cwua__ff_make(1.0f, 0.0f);
    while (t >= 3.0f) {
      t -= 1.0f;
      p = cwua__ff_mulf(p, t);
    }
    cwua__ff l = cwua__log_ff(p.hi);
    return cwua__lgamma_05_3(t) + (l.hi + (l.lo + p.lo / p.hi));
  }
  if (x >= 0.5f) return cwua__lgamma_05_3(x);
  /* lgamma(x + 1) - log(x) */
  float r = cwua__horner(cwua__lgr_1_2, 13, x - 0.5f);
  cwua__ff l = cwua__log_ff(x);
  return (x * (x - 1.0f)) * r - l.hi - l.lo;
}
CWUA__F float cwua_lgammaf(float x) {
  if (x > 0.0f) return cwua__lgamma_pos(x);
  /* reflection: log(pi / |sin(pi x)|) - lgamma(1 - x), with
   * lgamma(1 - x) = log(-x) + lgamma(-x) for x <= -0.5 */
  float s = cwua__fabsf(cwua__sinpi(x));
  cwua__ff l = cwua__log_ff(s);
  float g;
  if (x > -0.5f) {
    g = cwua__lgamma_pos(1.0f - x);
  } else {
    cwua__ff lx = cwua__log_ff(-x);
    g = cwua__lgamma_pos(-x) + (lx.hi + lx.lo);
  }
  return (CWUA__LNPI_H - l.hi) + (CWUA__LNPI_L - l.lo) - g;
}
/* Gamma(x) for x >= 0.5. */
CWUA__F float cwua__tgamma_pos(float x) {
  if (x >= 10.0f) {
    if (x > 35.5f) x = 35.5f; /* overflows: unspecified */
    cwua__ff s = cwua__stirling(x);
    cwua__ff e = cwua__exp_ff(s.hi, s.lo, 0);
    return e.hi + e.lo;
  }
  if (x < 1.0f) return cwua_divf(cwua__horner(cwua__tgamma_1_2, 13, x - 0.5f), x);
  float t = x;
  cwua__ff p = cwua__ff_make(1.0f, 0.0f);
  while (t >= 2.0f) {
    t -= 1.0f;
    p = cwua__ff_mulf(p, t);
  }
  float g = cwua__horner(cwua__tgamma_1_2, 13, t - 1.5f);
  cwua__ff r = cwua__ff_mulf(p, g);
  return r.hi + r.lo;
}
CWUA__F float cwua_tgammaf(float x) {
  if (x >= 0.5f) return cwua__tgamma_pos(x);
  if (x > 0.0f) return cwua_divf(cwua__horner(cwua__tgamma_1_2, 13, x - 0.5f), x); /* Gamma(x + 1) / x */
  /* reflection: pi / (sin(pi x) Gamma(1 - x)), with Gamma(1 - x) = -x Gamma(-x)
   * for x <= -0.5, as 1 - x is not exact */
  cwua__ff d;
  if (x > -0.5f) d = cwua__ff_make(cwua__tgamma_pos(1.0f - x), 0.0f);
  else d = cwua__ff_mulf(cwua__two_prod(-x, cwua__tgamma_pos(-x)), 1.0f);
  d = cwua__ff_mulf(d, cwua__sinpi(x));
  return cwua__ff_div(cwua__ff_make(CWUA__PI_H, CWUA__PI_L), d);
}

/* ------------------------------------------------------------- fast variants */
#ifdef __CWUA_DEVICE__
CWUA__INTRINSIC("sqrt($0)") float cwua_fast_sqrtf(float x);
CWUA__INTRINSIC("inverseSqrt($0)") float cwua_fast_rsqrtf(float x);
CWUA__INTRINSIC("($0 / $1)") float cwua_fast_divf(float a, float b);
CWUA__INTRINSIC("sin($0)") float cwua_fast_sinf(float x);
CWUA__INTRINSIC("cos($0)") float cwua_fast_cosf(float x);
CWUA__INTRINSIC("tan($0)") float cwua_fast_tanf(float x);
CWUA__INTRINSIC("asin($0)") float cwua_fast_asinf(float x);
CWUA__INTRINSIC("acos($0)") float cwua_fast_acosf(float x);
CWUA__INTRINSIC("atan($0)") float cwua_fast_atanf(float x);
CWUA__INTRINSIC("atan2($0, $1)") float cwua_fast_atan2f(float y, float x);
CWUA__INTRINSIC("exp($0)") float cwua_fast_expf(float x);
CWUA__INTRINSIC("exp2($0)") float cwua_fast_exp2f(float x);
CWUA__INTRINSIC("log($0)") float cwua_fast_logf(float x);
CWUA__INTRINSIC("log2($0)") float cwua_fast_log2f(float x);
CWUA__INTRINSIC("pow($0, $1)") float cwua_fast_powf(float x, float y);
CWUA__INTRINSIC("sinh($0)") float cwua_fast_sinhf(float x);
CWUA__INTRINSIC("cosh($0)") float cwua_fast_coshf(float x);
CWUA__INTRINSIC("tanh($0)") float cwua_fast_tanhf(float x);
CWUA__INTRINSIC("asinh($0)") float cwua_fast_asinhf(float x);
CWUA__INTRINSIC("acosh($0)") float cwua_fast_acoshf(float x);
CWUA__INTRINSIC("atanh($0)") float cwua_fast_atanhf(float x);
#else
static inline float cwua_fast_sqrtf(float x) { return cwua_sqrtf(x); }
static inline float cwua_fast_rsqrtf(float x) { return cwua_divf(1.0f, cwua_sqrtf(x)); }
static inline float cwua_fast_divf(float a, float b) { return a / b; }
static inline float cwua_fast_sinf(float x) { return cwua_sinf(x); }
static inline float cwua_fast_cosf(float x) { return cwua_cosf(x); }
static inline float cwua_fast_tanf(float x) { return cwua_tanf(x); }
static inline float cwua_fast_asinf(float x) { return cwua_asinf(x); }
static inline float cwua_fast_acosf(float x) { return cwua_acosf(x); }
static inline float cwua_fast_atanf(float x) { return cwua_atanf(x); }
static inline float cwua_fast_atan2f(float y, float x) { return cwua_atan2f(y, x); }
static inline float cwua_fast_expf(float x) { return cwua_expf(x); }
static inline float cwua_fast_exp2f(float x) { return cwua_exp2f(x); }
static inline float cwua_fast_logf(float x) { return cwua_logf(x); }
static inline float cwua_fast_log2f(float x) { return cwua_log2f(x); }
static inline float cwua_fast_powf(float x, float y) { return cwua_powf(x, y); }
static inline float cwua_fast_sinhf(float x) { return cwua_sinhf(x); }
static inline float cwua_fast_coshf(float x) { return cwua_coshf(x); }
static inline float cwua_fast_tanhf(float x) { return cwua_tanhf(x); }
static inline float cwua_fast_asinhf(float x) { return cwua_asinhf(x); }
static inline float cwua_fast_acoshf(float x) { return cwua_acoshf(x); }
static inline float cwua_fast_atanhf(float x) { return cwua_atanhf(x); }
#endif

#endif /* CWUA_MATH_H */
