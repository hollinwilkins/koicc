/* Half precision: cwua_half values, arithmetic, conversions, half vectors,
 * half buffers and parameters. Skipped (with a message) on devices without
 * shader-f16. */
#include "../include/check.h"

__host__ __device__ static cwua_half poly(cwua_half x, cwua_half k) {
  cwua_half r = (cwua_half)0.25f; /* constant conversions fold to f16 literals */
  r = r * x + k;
  r += x / (cwua_half)4.0f;
  if (r > (cwua_half)8.0f) r -= (cwua_half)1.0f;
  return -r;
}

__host__ __device__ static float vecs(cwua_half x) {
  cwua_half2 a = cwua_make_half2(x, (cwua_half)1.5f);
  cwua_half4 b = cwua_splat_half4(x);
  a = cwua_add(a, cwua_scale(a, (cwua_half)0.5f));
  b = cwua_mul(b, cwua_make_half4(a.x, a.y, (cwua_half)2.0f, (cwua_half)-1.0f));
  return cwua_half_to_float(cwua_dot(b, b)) + (float)a.y;
}

__compute__ cwua_workgroup_size(32, 1, 1)
void k_half(cwua_half *xs, cwua_half *ys, float *fs, cwua_half k, int n) {
  int i = cwua_global_id.x;
  if (i >= n) return;
  ys[i] = poly(xs[i], k);
  fs[i] = vecs(xs[i]) + (float)xs[i] * 2.0f;
}

static int close(float a, float b) {
  float d = a - b, m = (b < 0 ? -b : b) * 4e-3f + 1e-3f;
  return d <= m && -d <= m;
}

int main(void) {
  CHECK(sizeof(cwua_half) == 2 && sizeof(cwua_half2) == 4 && sizeof(cwua_half4) == 8);
  enum { N = 64 };
  static cwua_half xs[N], ys[N];
  static float fs[N];
  for (int i = 0; i < N; ++i) xs[i] = cwua_half_from_float((float)(i - N / 2) * 0.125f);
  OK(cwua_init_default(NULL));
  cwua_half *dx, *dy;
  float *df;
  OK(cwua_malloc((void **)&dx, sizeof xs));
  OK(cwua_malloc((void **)&dy, sizeof ys));
  OK(cwua_malloc((void **)&df, sizeof fs));
  OK(cwua_memcpy(dx, xs, sizeof xs));
  cwua_half k = cwua_half_from_float(0.75f);
  cwua_result r = cwua_launch(k_half, cwua_dim3_make((N + 31) / 32, 1, 1), dx, dy, df, k, N);
  if (r == CWUA_ERROR_UNSUPPORTED) {
    printf("skipped: %s\n", cwua_get_error_string());
    return 0;
  }
  OK(r);
  OK(cwua_memcpy(ys, dy, sizeof ys));
  OK(cwua_memcpy(fs, df, sizeof fs));
  for (int i = 0; i < N; ++i) {
    CHECK(close(cwua_half_to_float(ys[i]), cwua_half_to_float(poly(xs[i], k))));
    CHECK(close(fs[i], vecs(xs[i]) + cwua_half_to_float(xs[i]) * 2.0f));
  }
  return 0;
}
