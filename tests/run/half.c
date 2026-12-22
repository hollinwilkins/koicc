/* Half precision: koi_f16 values, arithmetic, conversions, half vectors,
 * half buffers and parameters. Skipped (with a message) on devices without
 * shader-f16. */
#include "koitest.h"

__host__ __device__ static koi_f16 poly(koi_f16 x, koi_f16 k) {
  koi_f16 r = (koi_f16)0.25f; /* constant conversions fold to f16 literals */
  r = r * x + k;
  r += x / (koi_f16)4.0f;
  if (r > (koi_f16)8.0f) r -= (koi_f16)1.0f;
  return -r;
}

__host__ __device__ static float vecs(koi_f16 x) {
  koi_f16_2 a = koi_f16_2_make(x, (koi_f16)1.5f);
  koi_f16_4 b = koi_f16_4_splat(x);
  a = koi_add(a, koi_scale(a, (koi_f16)0.5f));
  b = koi_mul(b, koi_f16_4_make(a.x, a.y, (koi_f16)2.0f, (koi_f16)-1.0f));
  b = koi_with_wy(b, koi_yx(koi_xy(b))); /* swizzles of half vectors (M29) */
  return koi_f16_to_f32(koi_dot(b, b)) + (float)a.y;
}

__compute__ koi_workgroup_size(32, 1, 1)
void k_half(koi_f16 *xs, koi_f16 *ys, float *fs, koi_f16 k, int n) {
  int i = koi_global_id.x;
  if (i >= n) return;
  ys[i] = poly(xs[i], k);
  fs[i] = vecs(xs[i]) + (float)xs[i] * 2.0f;
}

static int close(float a, float b) {
  float d = a - b, m = (b < 0 ? -b : b) * 4e-3f + 1e-3f;
  return d <= m && -d <= m;
}

void test_half(void) {
  CHECK(sizeof(koi_f16) == 2 && sizeof(koi_f16_2) == 4 && sizeof(koi_f16_4) == 8);
  enum { N = 64 };
  static koi_f16 xs[N], ys[N];
  static float fs[N];
  for (int i = 0; i < N; ++i) xs[i] = koi_f16_from_f32((float)(i - N / 2) * 0.125f);
  koi_dptr(koi_f16) dx, dy;
  koi_dptr(float) df;
  OK(koi_malloc(&dx, sizeof xs));
  OK(koi_malloc(&dy, sizeof ys));
  OK(koi_malloc(&df, sizeof fs));
  OK(koi_memcpy(dx, xs, sizeof xs));
  koi_f16 k = koi_f16_from_f32(0.75f);
  koi_result r = koi_launch(k_half, koi_dim3_make((N + 31) / 32, 1, 1), dx, dy, df, k, N);
  if (r == KOI_ERROR_UNSUPPORTED) {
    TEST_IGNORE_MESSAGE(koi_get_error_string());
  }
  OK(r);
  OK(koi_memcpy(ys, dy, sizeof ys));
  OK(koi_memcpy(fs, df, sizeof fs));
  for (int i = 0; i < N; ++i) {
    CHECK(close(koi_f16_to_f32(ys[i]), koi_f16_to_f32(poly(xs[i], k))));
    CHECK(close(fs[i], vecs(xs[i]) + koi_f16_to_f32(xs[i]) * 2.0f));
  }
}
