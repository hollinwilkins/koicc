/* Sum reduction by repeated pairwise passes. Each launch halves the array,
 * so the work stays on the GPU until one value is left. (A version using
 * workgroup memory comes with the device language milestone.) */
#include "common.h"

__compute__ cwua_workgroup_size(256, 1, 1)
void pairwise_sum(unsigned *data, unsigned half, unsigned n) {
  unsigned i = cwua_global_id.x;
  if (i < half && i + half < n) data[i] += data[i + half];
}

int main(void) {
  const unsigned n = 1000003; /* deliberately not a power of two */
  unsigned *h = malloc(n * sizeof *h);
  unsigned long long expect = 0;
  for (unsigned i = 0; i < n; ++i) { h[i] = i % 1000; expect += h[i]; }

  CHECK(cwua_init_default(NULL));
  unsigned *d;
  CHECK(cwua_malloc((void **)&d, n * sizeof *d));
  CHECK(cwua_memcpy(d, h, n * sizeof *d));
  for (unsigned len = n; len > 1;) {
    unsigned half = (len + 1) / 2;
    CHECK(cwua_launch(pairwise_sum, cwua_dim3_make((half + 255) / 256, 1, 1), d, half, len));
    len = half;
  }
  unsigned sum;
  CHECK(cwua_memcpy(&sum, d, sizeof sum));
  printf("reduce: sum %u, expected %llu: %s\n", sum, expect, sum == (unsigned)expect ? "ok" : "WRONG");
  return sum != (unsigned)expect;
}
