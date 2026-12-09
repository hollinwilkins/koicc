/* Workgroup memory and barriers: a tree reduction in a function-scope
 * __workgroup__ array, a file-scope __workgroup__ counter, and a struct in
 * workgroup memory. */
#include "../include/check.h"

#define WG 64
__workgroup__ int wg_total;
typedef struct { int lo, hi; } Range;

__device__ static int reduce(int v) {
  __workgroup__ int tile[WG];
  __workgroup__ Range range;
  unsigned l = cwua_local_index;
  tile[l] = v;
  if (l == 0) {
    range.lo = 100;
    range.hi = 40;
    wg_total = 0;
  }
  cwua_workgroup_barrier();
  for (unsigned s = WG / 2; s > 0; s >>= 1) {
    if (l < s) tile[l] += tile[l + s];
    cwua_workgroup_barrier();
  }
  if (l == 0) wg_total = tile[0];
  cwua_workgroup_barrier();
  return wg_total + range.lo - range.hi - 60;
}

__compute__ cwua_workgroup_size(WG, 1, 1)
void k_workgroup(const int *in, int *sums, int *each) {
  unsigned g = cwua_global_id.x;
  int total = reduce(in[g]);
  each[g] = total;
  if (cwua_local_index == 0) sums[cwua_workgroup_id.x] = total;
  cwua_storage_barrier();
}

int main(void) {
  enum { G = 5, N = G * WG };
  static int in[N], sums[G], each[N];
  for (int i = 0; i < N; ++i) in[i] = (i * 37) % 101 - 50;
  OK(cwua_init_default(NULL));
  int *din, *ds, *de;
  OK(cwua_malloc((void **)&din, sizeof in));
  OK(cwua_malloc((void **)&ds, sizeof sums));
  OK(cwua_malloc((void **)&de, sizeof each));
  OK(cwua_memcpy(din, in, sizeof in));
  OK(cwua_launch(k_workgroup, cwua_dim3_make(G, 1, 1), din, ds, de));
  OK(cwua_memcpy(sums, ds, sizeof sums));
  OK(cwua_memcpy(each, de, sizeof each));
  for (int g = 0; g < G; ++g) {
    int s = 0;
    for (int i = 0; i < WG; ++i) s += in[g * WG + i];
    CHECK(sums[g] == s);
    for (int i = 0; i < WG; ++i) CHECK(each[g * WG + i] == s);
  }
  return 0;
}
