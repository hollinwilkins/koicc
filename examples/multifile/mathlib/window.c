#include "mathlib.h"

/* A function taking a pointer: in device code it is instantiated for each
 * buffer or array it is called with, including from other files. */
__host__ __device__ float window_sum(const float *in, int n, int i, int r) {
  float sum = 0.0f;
  for (int k = -r; k <= r; ++k) sum += in[clampi(i + k, 0, n - 1)];
  return sum;
}
