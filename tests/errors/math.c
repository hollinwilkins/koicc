// <math.h> in device code: float functions map to WGSL built-ins or to
// koi.h; double versions, fmaf, erff, erfcf, tgammaf and lgammaf are errors.
#define _GNU_SOURCE /* sincosf */
#include <koi.h>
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
         powf(x, y) + expm1f(x) + log10f(x) + log1pf(x) + cbrtf(x) + hypotf(x, y) + roundf(x) + fmodf(x, y) +
         remainderf(x, y) + nextafterf(x, y) + fdimf(x, y) + s + c;
}
__device__ int classify(float x) {
  return isnan(x) + isinf(x) + isfinite(x) + isnormal(x) + (signbit(x) != 0);
}
__device__ float bad(float x, float y) {
  float r = fmaf(x, y, x);           // expected-error {{no guaranteed fused multiply-add}}
  r += (float)floor(x);              // expected-error {{'floor' operates on double}}
  r += (float)sin(x);                // expected-error {{'sin' operates on double}}
  r += (float)expm1(x);              // expected-error {{'expm1' operates on double}}
  r += erff(x);                      // expected-error {{'erff' is not supported in device code}}
  r += erfcf(x);                     // expected-error {{'erfcf' is not supported in device code}}
  r += tgammaf(x);                   // expected-error {{'tgammaf' is not supported in device code}}
  r += lgammaf(x);                   // expected-error {{'lgammaf' is not supported in device code}}
  r += (float)tgamma(x);             // expected-error {{'tgamma' operates on double}}
  return r;
}
