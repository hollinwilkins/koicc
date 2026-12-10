/* Half precision: cw_half values, arithmetic, conversions, half vectors,
 * half buffers and parameters. Skipped (with a message) on devices without
 * shader-f16. */
#include "../include/check.h"

__host__ __device__ static cw_half poly(cw_half x, cw_half k) {
  cw_half r = (cw_half)0.25f; /* constant conversions fold to f16 literals */
  r = r * x + k;
  r += x / (cw_half)4.0f;
  if (r > (cw_half)8.0f) r -= (cw_half)1.0f;
  return -r;
}

__host__ __device__ static float vecs(cw_half x) {
  cw_half2 a = cw_half2_make(x, (cw_half)1.5f);
  cw_half4 b = cw_half4_splat(x);
  a = cw_add(a, cw_scale(a, (cw_half)0.5f));
  b = cw_mul(b, cw_half4_make(a.x, a.y, (cw_half)2.0f, (cw_half)-1.0f));
  return cw_half_to_float(cw_dot(b, b)) + (float)a.y;
}

__compute__ cw_workgroup_size(32, 1, 1)
void k_half(cw_half *xs, cw_half *ys, float *fs, cw_half k, int n) {
  int i = cw_global_id.x;
  if (i >= n) return;
  ys[i] = poly(xs[i], k);
  fs[i] = vecs(xs[i]) + (float)xs[i] * 2.0f;
}

static int close(float a, float b) {
  float d = a - b, m = (b < 0 ? -b : b) * 4e-3f + 1e-3f;
  return d <= m && -d <= m;
}

int main(void) {
  CHECK(sizeof(cw_half) == 2 && sizeof(cw_half2) == 4 && sizeof(cw_half4) == 8);
  enum { N = 64 };
  static cw_half xs[N], ys[N];
  static float fs[N];
  for (int i = 0; i < N; ++i) xs[i] = cw_half_from_float((float)(i - N / 2) * 0.125f);
  OK(cw_init_default(NULL));
  cw_half *dx, *dy;
  float *df;
  OK(cw_malloc((void **)&dx, sizeof xs));
  OK(cw_malloc((void **)&dy, sizeof ys));
  OK(cw_malloc((void **)&df, sizeof fs));
  OK(cw_memcpy(dx, xs, sizeof xs));
  cw_half k = cw_half_from_float(0.75f);
  cw_result r = cw_launch(k_half, cw_dim3_make((N + 31) / 32, 1, 1), dx, dy, df, k, N);
  if (r == CW_ERROR_UNSUPPORTED) {
    printf("skipped: %s\n", cw_get_error_string());
    return 0;
  }
  OK(r);
  OK(cw_memcpy(ys, dy, sizeof ys));
  OK(cw_memcpy(fs, df, sizeof fs));
  for (int i = 0; i < N; ++i) {
    CHECK(close(cw_half_to_float(ys[i]), cw_half_to_float(poly(xs[i], k))));
    CHECK(close(fs[i], vecs(xs[i]) + cw_half_to_float(xs[i]) * 2.0f));
  }
  return 0;
}
