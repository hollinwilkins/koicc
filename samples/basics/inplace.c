/* In-place updates with aliased arguments: pointers into the same
 * allocation, at different offsets, are fine to pass together. */
#include "common.h"

/* out[i] = (in[i - 1] + in[i] + in[i + 1]) / 3 for interior points. */
__compute__ cwua_workgroup_size(64, 1, 1)
void smooth(float *out, const float *left, const float *mid, const float *right, int n) {
  int i = cwua_global_id.x;
  if (i < n) out[i] = (left[i] + mid[i] + right[i]) / 3.0f;
}

__compute__ cwua_workgroup_size(64, 1, 1)
void axpy(float *y, const float *x, float a, int n) {
  int i = cwua_global_id.x;
  if (i < n) y[i] = a * x[i] + y[i];
}

int main(void) {
  enum { N = 1000 };
  static float h[2 * N], out[2 * N];
  for (int i = 0; i < N; ++i) h[i] = (float)(i % 10);

  CHECK(cwua_init_default(NULL));
  float *d;
  CHECK(cwua_malloc((void **)&d, sizeof h));
  CHECK(cwua_memcpy(d, h, sizeof h));
  /* first half -> interior of the second half, all through one allocation */
  CHECK(cwua_launch(smooth, cwua_dim3_make((N + 63) / 64, 1, 1), d + N + 1, d, d + 1, d + 2, N - 2));
  /* y = 2y + y, in place */
  CHECK(cwua_launch(axpy, cwua_dim3_make((N + 63) / 64, 1, 1), d, d, 2.0f, N));
  CHECK(cwua_memcpy(out, d, sizeof out));

  for (int i = 0; i < N; ++i)
    if (out[i] != 3.0f * (float)(i % 10)) { printf("inplace: axpy wrong at %d\n", i); return 1; }
  for (int i = 0; i < N - 2; ++i) {
    float e = ((float)(i % 10) + (float)((i + 1) % 10) + (float)((i + 2) % 10)) / 3.0f;
    float diff = out[N + 1 + i] - e; /* GPU division need not be exactly rounded */
    if (diff > 1e-5f || diff < -1e-5f) { printf("inplace: smooth wrong at %d\n", i); return 1; }
  }
  printf("inplace: ok\n");
  return 0;
}
