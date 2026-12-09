/* Sum reduction in workgroup memory. Each workgroup of 256 invocations sums
 * 512 elements into one value with a tree reduction in a __workgroup__
 * array; launches repeat on the partial sums until one value is left. */
#include "common.h"

#define WG 256

__compute__ cwua_workgroup_size(WG, 1, 1)
void block_sum(const unsigned *in, unsigned *out, unsigned n) {
  __workgroup__ unsigned tile[WG];
  unsigned l = cwua_local_index, i = cwua_workgroup_id.x * (2 * WG) + l;
  unsigned v = 0;
  if (i < n) v = in[i];
  if (i + WG < n) v += in[i + WG];
  tile[l] = v;
  cwua_workgroup_barrier();
  for (unsigned s = WG / 2; s > 0; s >>= 1) {
    if (l < s) tile[l] += tile[l + s];
    cwua_workgroup_barrier();
  }
  if (l == 0) out[cwua_workgroup_id.x] = tile[0];
}

int main(void) {
  const unsigned n = 1000003; /* deliberately not a power of two */
  unsigned *h = malloc(n * sizeof *h);
  unsigned long long expect = 0;
  for (unsigned i = 0; i < n; ++i) { h[i] = i % 1000; expect += h[i]; }

  CHECK(cwua_init_default(NULL));
  unsigned *a, *b;
  CHECK(cwua_malloc((void **)&a, n * sizeof *a));
  CHECK(cwua_malloc((void **)&b, n * sizeof *b));
  CHECK(cwua_memcpy(a, h, n * sizeof *a));
  for (unsigned len = n; len > 1;) {
    unsigned groups = (len + 2 * WG - 1) / (2 * WG);
    CHECK(cwua_launch(block_sum, cwua_dim3_make(groups, 1, 1), a, b, len));
    unsigned *t = a; a = b; b = t;
    len = groups;
  }
  unsigned sum;
  CHECK(cwua_memcpy(&sum, a, sizeof sum));
  printf("reduce: sum %u, expected %llu: %s\n", sum, expect, sum == (unsigned)expect ? "ok" : "WRONG");
  return sum != (unsigned)expect;
}
