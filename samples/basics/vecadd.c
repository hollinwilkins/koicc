/* Vector addition: the "hello world" of GPU programming. */
#include "common.h"

__compute__ cwua_workgroup_size(256, 1, 1)
void vecadd(float *c, const float *a, const float *b, int n) {
  int i = cwua_global_id.x;
  if (i < n) c[i] = a[i] + b[i];
}

int main(void) {
  const int n = 1 << 20;
  size_t bytes = n * sizeof(float);
  float *a = malloc(bytes), *b = malloc(bytes), *c = malloc(bytes);
  for (int i = 0; i < n; ++i) { a[i] = (float)i; b[i] = 2.0f * i; }

  CHECK(cwua_init_default(NULL));
  float *da, *db, *dc;
  CHECK(cwua_malloc((void **)&da, bytes));
  CHECK(cwua_malloc((void **)&db, bytes));
  CHECK(cwua_malloc((void **)&dc, bytes));
  CHECK(cwua_memcpy(da, a, bytes));
  CHECK(cwua_memcpy(db, b, bytes));
  CHECK(cwua_launch(vecadd, cwua_dim3_make((n + 255) / 256, 1, 1), dc, da, db, n));
  CHECK(cwua_memcpy(c, dc, bytes));

  for (int i = 0; i < n; ++i)
    if (c[i] != 3.0f * i) { printf("vecadd: wrong at %d\n", i); return 1; }
  printf("vecadd: ok\n");
  CHECK(cwua_free(da));
  CHECK(cwua_free(db));
  CHECK(cwua_free(dc));
  return 0;
}
