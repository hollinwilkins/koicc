/* Basic kernel: device function calls, scalar and pointer parameters. */
#include "koitest.h"

static __device__ float twice(float x) { return x + x; }

__compute__ koi_workgroup_size(64, 1, 1)
void saxpy(float *y, const float *x, float a, int n) {
  int i = koi_global_id.x;
  if (i >= n) return;
  y[i] = a * twice(x[i]) + y[i];
}

void test_saxpy(void) {
  enum { N = 1000 };
  static float hx[N], hy[N];
  for (int i = 0; i < N; ++i) { hx[i] = (float)i; hy[i] = 1.0f; }
  float *dx, *dy;
  OK(koi_malloc((void **)&dx, sizeof hx));
  OK(koi_malloc((void **)&dy, sizeof hy));
  OK(koi_memcpy(dx, hx, sizeof hx));
  OK(koi_memcpy(dy, hy, sizeof hy));
  OK(koi_launch(saxpy, koi_dim3_make((N + 63) / 64, 1, 1), dy, dx, 3, N)); /* int 3 -> float */
  OK(koi_memcpy(hy, dy, sizeof hy));
  for (int i = 0; i < N; ++i) CHECK(hy[i] == 6.0f * i + 1.0f);
  OK(koi_free(dx));
  OK(koi_free(dy));
}
