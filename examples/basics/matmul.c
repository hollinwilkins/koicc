/* Matrix multiplication, one output element per invocation, on a 2D grid. */
#include "common.h"
#include <math.h>

__compute__ koi_workgroup_size(16, 16, 1)
void matmul(float *c, const float *a, const float *b, int m, int n, int k) {
  int row = koi_global_id.y, col = koi_global_id.x;
  if (row >= m || col >= n) return;
  float acc = 0.0f;
  for (int i = 0; i < k; ++i) acc += a[row * k + i] * b[i * n + col];
  c[row * n + col] = acc;
}

int main(void) {
  const int m = 200, n = 130, k = 170;
  float *a = malloc(sizeof(float) * m * k), *b = malloc(sizeof(float) * k * n);
  float *c = malloc(sizeof(float) * m * n);
  for (int i = 0; i < m * k; ++i) a[i] = (float)((i * 7) % 13) - 6.0f;
  for (int i = 0; i < k * n; ++i) b[i] = (float)((i * 5) % 11) * 0.25f;

  CHECK(koi_init_default(NULL));
  float *da, *db, *dc;
  CHECK(koi_malloc((void **)&da, sizeof(float) * m * k));
  CHECK(koi_malloc((void **)&db, sizeof(float) * k * n));
  CHECK(koi_malloc((void **)&dc, sizeof(float) * m * n));
  CHECK(koi_memcpy(da, a, sizeof(float) * m * k));
  CHECK(koi_memcpy(db, b, sizeof(float) * k * n));
  CHECK(koi_launch(matmul, koi_dim3_make((n + 15) / 16, (m + 15) / 16, 1), dc, da, db, m, n, k));
  CHECK(koi_memcpy(c, dc, sizeof(float) * m * n));

  /* The inputs are small multiples of 1/4, so every product and partial sum
   * is exact in float, on any GPU. */
  for (int r = 0; r < m; ++r)
    for (int col = 0; col < n; ++col) {
      float acc = 0.0f;
      for (int i = 0; i < k; ++i) acc += a[r * k + i] * b[i * n + col];
      if (c[r * n + col] != acc) { printf("matmul: wrong at (%d, %d)\n", r, col); return 1; }
    }
  printf("matmul: ok\n");
  return 0;
}
