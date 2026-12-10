/* Atomics (relaxed): fetch-add histogram in a buffer and in workgroup
 * memory, exchange, min/max, compare-exchange loops (weak and strong), and
 * atomics through pointers passed to device functions. */
#include "../include/check.h"
#include <stdatomic.h>
#include <string.h>

#define WG 64
__workgroup__ _Atomic unsigned wg_count;

__device__ static void bump(_Atomic unsigned *h, unsigned bin) {
  atomic_fetch_add_explicit(&h[bin], 1u, memory_order_relaxed);
}
/* Atomic float add through a compare-exchange loop on the bits. */
__device__ static void add_float(_Atomic unsigned *p, float v) {
  unsigned old = atomic_load_explicit(p, memory_order_relaxed);
  while (!atomic_compare_exchange_weak_explicit(p, &old, cw_float_as_uint(cw_uint_as_float(old) + v),
                                                memory_order_relaxed, memory_order_relaxed)) {
  }
}

__compute__ cw_workgroup_size(WG, 1, 1)
void k_atomics(const unsigned *in, _Atomic unsigned *hist, _Atomic int *minmax, _Atomic unsigned *fsum,
               _Atomic unsigned *last, unsigned *wg_out, _Atomic int *strong) {
  __workgroup__ _Atomic unsigned tile_hist[4];
  unsigned g = cw_global_id.x, v = in[g];
  bump(hist, v % 16);
  atomic_fetch_add_explicit(&tile_hist[v & 3], 1u, memory_order_relaxed);
  atomic_fetch_add_explicit(&wg_count, 1u, memory_order_relaxed);
  cw_atomic_fetch_min_explicit(&minmax[0], (int)v - 500, memory_order_relaxed);
  cw_atomic_fetch_max_explicit(&minmax[1], (int)v - 500, memory_order_relaxed);
  add_float(fsum, 0.5f);
  (void)atomic_exchange_explicit(last, g + 1, memory_order_relaxed);
  int expect = atomic_load_explicit(strong, memory_order_relaxed);
  while (!atomic_compare_exchange_strong_explicit(strong, &expect, expect + 3, memory_order_relaxed,
                                                  memory_order_relaxed)) {
  }
  cw_workgroup_barrier();
  if (cw_local_index == 0) {
    unsigned w = cw_workgroup_id.x;
    wg_out[w * 5] = atomic_load_explicit(&wg_count, memory_order_relaxed);
    for (int i = 0; i < 4; ++i) wg_out[w * 5 + 1 + i] = atomic_load_explicit(&tile_hist[i], memory_order_relaxed);
  }
}

int main(void) {
  enum { G = 4, N = G * WG };
  static unsigned in[N], hist[16], fsum, last, wg_out[G * 5];
  static int minmax[2] = {1 << 30, -(1 << 30)}, strong;
  for (int i = 0; i < N; ++i) in[i] = (unsigned)(i * 7919 % 1000);
  OK(cw_init_default(NULL));
  void *din, *dh, *dm, *df, *dl, *dw, *ds;
  OK(cw_malloc(&din, sizeof in));
  OK(cw_malloc(&dh, sizeof hist));
  OK(cw_malloc(&dm, sizeof minmax));
  OK(cw_malloc(&df, sizeof fsum));
  OK(cw_malloc(&dl, sizeof last));
  OK(cw_malloc(&dw, sizeof wg_out));
  OK(cw_malloc(&ds, sizeof strong));
  OK(cw_memcpy(din, in, sizeof in));
  OK(cw_memcpy(dh, hist, sizeof hist));
  OK(cw_memcpy(dm, minmax, sizeof minmax));
  OK(cw_memcpy(df, &fsum, sizeof fsum));
  OK(cw_memcpy(ds, &strong, sizeof strong));
  OK(cw_launch(k_atomics, cw_dim3_make(G, 1, 1), din, dh, dm, df, dl, dw, ds));
  OK(cw_memcpy(hist, dh, sizeof hist));
  OK(cw_memcpy(minmax, dm, sizeof minmax));
  OK(cw_memcpy(&fsum, df, sizeof fsum));
  OK(cw_memcpy(&last, dl, sizeof last));
  OK(cw_memcpy(wg_out, dw, sizeof wg_out));
  OK(cw_memcpy(&strong, ds, sizeof strong));
  unsigned eh[16] = {0};
  int mn = 1 << 30, mx = -(1 << 30);
  for (int i = 0; i < N; ++i) {
    eh[in[i] % 16]++;
    if ((int)in[i] - 500 < mn) mn = (int)in[i] - 500;
    if ((int)in[i] - 500 > mx) mx = (int)in[i] - 500;
  }
  for (int i = 0; i < 16; ++i) CHECK(hist[i] == eh[i]);
  CHECK(minmax[0] == mn && minmax[1] == mx);
  float f;
  memcpy(&f, &fsum, sizeof f);
  CHECK(f == 0.5f * N);
  CHECK(last >= 1 && last <= N);
  CHECK(strong == 3 * N);
  for (int w = 0; w < G; ++w) {
    CHECK(wg_out[w * 5] == WG);
    unsigned th[4] = {0};
    for (int i = 0; i < WG; ++i) th[in[w * WG + i] & 3]++;
    for (int i = 0; i < 4; ++i) CHECK(wg_out[w * 5 + 1 + i] == th[i]);
  }
  return 0;
}
