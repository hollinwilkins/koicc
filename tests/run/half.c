/* Half precision: cw_f16 values, arithmetic, conversions, half vectors,
 * half buffers and parameters. Skipped (with a message) on devices without
 * shader-f16. */
#include "cwtest.h"

__host__ __device__ static cw_f16 poly(cw_f16 x, cw_f16 k) {
  cw_f16 r = (cw_f16)0.25f; /* constant conversions fold to f16 literals */
  r = r * x + k;
  r += x / (cw_f16)4.0f;
  if (r > (cw_f16)8.0f) r -= (cw_f16)1.0f;
  return -r;
}

__host__ __device__ static float vecs(cw_f16 x) {
  cw_f16_2 a = cw_f16_2_make(x, (cw_f16)1.5f);
  cw_f16_4 b = cw_f16_4_splat(x);
  a = cw_add(a, cw_scale(a, (cw_f16)0.5f));
  b = cw_mul(b, cw_f16_4_make(a.x, a.y, (cw_f16)2.0f, (cw_f16)-1.0f));
  return cw_f16_to_f32(cw_dot(b, b)) + (float)a.y;
}

__compute__ cw_workgroup_size(32, 1, 1)
void k_half(cw_f16 *xs, cw_f16 *ys, float *fs, cw_f16 k, int n) {
  int i = cw_global_id.x;
  if (i >= n) return;
  ys[i] = poly(xs[i], k);
  fs[i] = vecs(xs[i]) + (float)xs[i] * 2.0f;
}

static int close(float a, float b) {
  float d = a - b, m = (b < 0 ? -b : b) * 4e-3f + 1e-3f;
  return d <= m && -d <= m;
}

void test_half(void) {
  CHECK(sizeof(cw_f16) == 2 && sizeof(cw_f16_2) == 4 && sizeof(cw_f16_4) == 8);
  enum { N = 64 };
  static cw_f16 xs[N], ys[N];
  static float fs[N];
  for (int i = 0; i < N; ++i) xs[i] = cw_f16_from_f32((float)(i - N / 2) * 0.125f);
  cw_f16 *dx, *dy;
  float *df;
  OK(cw_malloc((void **)&dx, sizeof xs));
  OK(cw_malloc((void **)&dy, sizeof ys));
  OK(cw_malloc((void **)&df, sizeof fs));
  OK(cw_memcpy(dx, xs, sizeof xs));
  cw_f16 k = cw_f16_from_f32(0.75f);
  cw_result r = cw_launch(k_half, cw_dim3_make((N + 31) / 32, 1, 1), dx, dy, df, k, N);
  if (r == CW_ERROR_UNSUPPORTED) {
    TEST_IGNORE_MESSAGE(cw_get_error_string());
  }
  OK(r);
  OK(cw_memcpy(ys, dy, sizeof ys));
  OK(cw_memcpy(fs, df, sizeof fs));
  for (int i = 0; i < N; ++i) {
    CHECK(close(cw_f16_to_f32(ys[i]), cw_f16_to_f32(poly(xs[i], k))));
    CHECK(close(fs[i], vecs(xs[i]) + cw_f16_to_f32(xs[i]) * 2.0f));
  }
}
