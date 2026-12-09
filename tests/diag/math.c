// <math.h> in device code: exact functions map to WGSL; others are errors.
#include <cwua.h>
#include <math.h>
#include <stdlib.h>

__device__ float ok(float x, float y) {
  int e;
  float ip;
  return fabsf(x) + floorf(x) + ceilf(x) + truncf(x) + rintf(x) + nearbyintf(x) + fminf(x, y) + fmaxf(x, y) +
         copysignf(x, y) + ldexpf(x, 3) + frexpf(x, &e) + modff(y, &ip) + (float)e + ip + (float)abs((int)x);
}
__device__ float bad(float x, float y) {
  float r = sinf(x);                 // expected-error {{'sinf' has different accuracy on the GPU; use 'cwua_sinf'}}
  r += sqrtf(x);                     // expected-error {{use 'cwua_sqrtf'}}
  r += powf(x, y);                   // expected-error {{use 'cwua_powf'}}
  r += roundf(x);                    // expected-error {{use 'cwua_roundf'}}
  r += fmaf(x, y, r);                // expected-error {{no guaranteed fused multiply-add}}
  r += (float)isnan(x);              // expected-error {{use 'cwua_isnanf'}}
  r += (float)floor(x);              // expected-error {{'floor' operates on double}}
  return r;
}
