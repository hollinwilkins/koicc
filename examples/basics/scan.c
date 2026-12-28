/* Exclusive prefix sum of unsigned ints: out[i] = in[0] + ... + in[i - 1].
 * This is the u32 case of the scan in koi_algo.h (dependencies/hw), which is
 * generic over the element and monoid types. Three launches: each workgroup
 * sums its inputs, one workgroup turns those sums into prefixes, and each
 * workgroup scans its inputs on top of its prefix.
 *
 * It uses the generic API, so it runs on whichever backend koi_init starts.
 * On OpenGL ES (2.0 and 3.0), which have no compute shaders, the kernels run
 * on the CPU. */
#include "common.h"

#define WG 256

/* Inclusive scan of one value per invocation (Hillis-Steele); afterwards
 * sh[WG - 1] holds the workgroup's total. */
__device__ static unsigned workgroup_scan(unsigned *sh, unsigned v) {
  unsigned l = koi_local_index;
  sh[l] = v;
  for (unsigned off = 1; off < WG; off <<= 1) {
    koi_workgroup_barrier();
    if (l >= off) v += sh[l - off];
    koi_workgroup_barrier();
    sh[l] = v;
  }
  koi_workgroup_barrier();
  return v;
}

/* sums[g] = the total of workgroup g's inputs */
__compute__ koi_workgroup_size(WG, 1, 1)
void scan_reduce(const unsigned *in, unsigned *sums, unsigned n) {
  __workgroup__ unsigned sh[WG];
  unsigned i = koi_global_id.x;
  unsigned total = workgroup_scan(sh, i < n ? in[i] : 0);
  if (koi_local_index == WG - 1) sums[koi_workgroup_id.x] = total;
}

/* sums[g] = the total of workgroups [0, g), by one workgroup in chunks */
__compute__ koi_workgroup_size(WG, 1, 1)
void scan_sums(unsigned *sums, unsigned groups) {
  __workgroup__ unsigned sh[WG];
  unsigned carry = 0;
  for (unsigned base = 0; base < groups; base += WG) {
    unsigned i = base + koi_local_index, v = i < groups ? sums[i] : 0;
    unsigned incl = workgroup_scan(sh, v);
    if (i < groups) sums[i] = carry + incl - v;
    carry += sh[WG - 1];
    koi_workgroup_barrier(); /* everyone read sh before the next chunk */
  }
}

/* out[i] = the workgroup's prefix plus the inputs before i in the workgroup */
__compute__ koi_workgroup_size(WG, 1, 1)
void scan_apply(const unsigned *in, const unsigned *sums, unsigned *out, unsigned n) {
  __workgroup__ unsigned sh[WG];
  unsigned i = koi_global_id.x, v = i < n ? in[i] : 0;
  unsigned incl = workgroup_scan(sh, v);
  if (i < n) out[i] = sums[koi_workgroup_id.x] + incl - v;
}

int main(void) {
  const unsigned n = 1000003, groups = (n + WG - 1) / WG;
  unsigned *h = malloc(n * sizeof *h), *r = malloc(n * sizeof *r);
  for (unsigned i = 0; i < n; ++i) h[i] = i % 7;

  CHECK(koi_init(NULL, NULL));
  koi_dptr(unsigned) in, sums, out;
  CHECK(koi_malloc(&in, n * sizeof *h));
  CHECK(koi_malloc(&sums, groups * sizeof *h));
  CHECK(koi_malloc(&out, n * sizeof *h));
  CHECK(koi_memcpy(in, h, n * sizeof *h));

  CHECK(koi_launch(scan_reduce, koi_dim3_make(groups, 1, 1), in, sums, n));
  CHECK(koi_launch(scan_sums, koi_dim3_make(1, 1, 1), sums, groups));
  CHECK(koi_launch(scan_apply, koi_dim3_make(groups, 1, 1), in, sums, out, n));
  CHECK(koi_memcpy(r, out, n * sizeof *r)); /* waits for the kernels */

  unsigned expect = 0, bad = 0;
  for (unsigned i = 0; i < n; expect += h[i++]) bad += r[i] != expect;
  printf("scan: %s (%s)\n", bad ? "WRONG" : "ok", koi_backend_name(koi_context_get_backend(NULL)));
  CHECK(koi_free(in));
  CHECK(koi_free(sums));
  CHECK(koi_free(out));
  free(h);
  free(r);
  return bad != 0;
}
