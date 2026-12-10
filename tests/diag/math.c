// <math.h> in device code: float functions map to WGSL built-ins or to
// cwua/math.h; double versions and fmaf are errors.
#define _GNU_SOURCE /* sincosf */
#include <cwua.h>
#include <math.h>
#include <stdlib.h>

__device__ float ok(float x, float y) {
  int e;
  float ip, s, c;
  sincosf(x, &s, &c);
  return fabsf(x) + floorf(x) + ceilf(x) + truncf(x) + rintf(x) + nearbyintf(x) + fminf(x, y) + fmaxf(x, y) +
         copysignf(x, y) + ldexpf(x, 3) + frexpf(x, &e) + modff(y, &ip) + (float)e + ip + (float)abs((int)x) +
         sqrtf(x) + sinf(x) + cosf(x) + tanf(x) + asinf(x) + acosf(x) + atanf(x) + atan2f(x, y) + sinhf(x) +
         coshf(x) + tanhf(x) + asinhf(x) + acoshf(x) + atanhf(x) + expf(x) + exp2f(x) + logf(x) + log2f(x) +
         powf(x, y) + expm1f(x) + log10f(x) + log1pf(x) + cbrtf(x) + hypotf(x, y) + erff(x) + erfcf(x) +
         tgammaf(x) + lgammaf(x) + roundf(x) + fmodf(x, y) + remainderf(x, y) + nextafterf(x, y) + fdimf(x, y) +
         s + c + cwua_safe_sinf(x) + cwua_safe_divf(x, y);
}
__device__ int classify(float x) {
  return isnan(x) + isinf(x) + isfinite(x) + isnormal(x) + (signbit(x) != 0);
}
__device__ float bad(float x, float y) {
  float r = fmaf(x, y, x);           // expected-error {{no guaranteed fused multiply-add}}
  r += (float)floor(x);              // expected-error {{'floor' operates on double}}
  r += (float)sin(x);                // expected-error {{'sin' operates on double}}
  r += (float)expm1(x);              // expected-error {{'expm1' operates on double}}
  return r;
}
