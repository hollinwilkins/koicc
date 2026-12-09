/* Pointer arguments into the same allocation share one binding; offsets
 * into an allocation are passed as element offsets. */
#include "../include/check.h"

__compute__ cwua_workgroup_size(64, 1, 1)
void add(float *dst, const float *a, const float *b, int n) {
  int i = cwua_global_id.x;
  if (i < n) dst[i] = a[i] + b[i];
}

int main(void) {
  enum { N = 256 };
  static float h[3 * N], out[3 * N];
  for (int i = 0; i < 3 * N; ++i) h[i] = (float)i;
  OK(cwua_init_default(NULL));
  float *d, *e;
  OK(cwua_malloc((void **)&d, sizeof h));
  OK(cwua_malloc((void **)&e, sizeof h));
  OK(cwua_memcpy(d, h, sizeof h));

  /* in place, all three arguments in one buffer: d[2N+i] = d[i] + d[N+i] */
  OK(cwua_launch(add, cwua_dim3_make(N / 64, 1, 1), d + 2 * N, d, d + N, N));
  /* fully aliased: e[i] = d[i] + d[i]; then d[i] = d[i] + d[i] in place */
  OK(cwua_launch(add, cwua_dim3_make(N / 64, 1, 1), e, d, d, N));
  OK(cwua_launch(add, cwua_dim3_make(N / 64, 1, 1), d, d, d, N));
  OK(cwua_memcpy(out, d, sizeof out));
  for (int i = 0; i < N; ++i) {
    CHECK(out[i] == 2.0f * i);
    CHECK(out[N + i] == (float)(N + i));
    CHECK(out[2 * N + i] == (float)i + (float)(N + i));
  }
  OK(cwua_memcpy(out, e, N * sizeof(float)));
  for (int i = 0; i < N; ++i) CHECK(out[i] == 2.0f * i);

  /* device to device copy, at offsets */
  OK(cwua_memcpy(e + 10, d + 2 * N, 16 * sizeof(float)));
  OK(cwua_memcpy(out, e + 10, 16 * sizeof(float)));
  for (int i = 0; i < 16; ++i) CHECK(out[i] == (float)i + (float)(N + i));
  return 0;
}
