/* Basic kernel: device function calls, scalar and pointer parameters. */
#include "../include/check.h"

static __device__ float twice(float x) { return x + x; }

__compute__ cw_workgroup_size(64, 1, 1)
void saxpy(float *y, const float *x, float a, int n) {
  int i = cw_global_id.x;
  if (i >= n) return;
  y[i] = a * twice(x[i]) + y[i];
}

int main(void) {
  enum { N = 1000 };
  static float hx[N], hy[N];
  for (int i = 0; i < N; ++i) { hx[i] = (float)i; hy[i] = 1.0f; }
  OK(cw_init_default(NULL));
  float *dx, *dy;
  OK(cw_malloc((void **)&dx, sizeof hx));
  OK(cw_malloc((void **)&dy, sizeof hy));
  OK(cw_memcpy(dx, hx, sizeof hx));
  OK(cw_memcpy(dy, hy, sizeof hy));
  OK(cw_launch(saxpy, cw_dim3_make((N + 63) / 64, 1, 1), dy, dx, 3, N)); /* int 3 -> float */
  OK(cw_memcpy(hy, dy, sizeof hy));
  for (int i = 0; i < N; ++i) CHECK(hy[i] == 6.0f * i + 1.0f);
  OK(cw_free(dx));
  OK(cw_free(dy));
  cw_context_destroy(cw_get_context());
  return 0;
}
