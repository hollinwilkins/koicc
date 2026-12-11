/* Subgroups: built-ins, reductions, scans, shuffles and votes, checked
 * against each invocation's koi_subgroup_size and koi_subgroup_invocation_id,
 * so the test holds for any subgroup size (1 on CPU contexts). Where the
 * device lacks subgroups, the kernel must be reported unsupported. */
#include "koitest.h"

enum { NOUT = 16 };

__compute__ koi_workgroup_size(64, 1, 1)
void subgroups(unsigned *out) {
  unsigned i = koi_global_id.x, id = koi_subgroup_invocation_id;
  unsigned *o = out + i * NOUT;
  o[0] = koi_subgroup_size;
  o[1] = id;
  o[2] = koi_subgroup_add(1u);
  o[3] = (unsigned)koi_subgroup_add(1.0f);
  o[4] = koi_subgroup_inclusive_add(1u);
  o[5] = koi_subgroup_exclusive_add(1u);
  o[6] = koi_subgroup_max(id);
  o[7] = (unsigned)koi_subgroup_min((int)id);
  o[8] = koi_subgroup_broadcast_first(id + 100u);
  o[9] = koi_subgroup_shuffle_xor(id, 1u);
  o[10] = koi_subgroup_shuffle(id, 0u);
  koi_u32_4 b = koi_subgroup_ballot(1);
  o[11] = b.x;
  o[12] = koi_subgroup_all(id < koi_subgroup_size) ? 1u : 0u;
  o[13] = koi_subgroup_any(id == 0u) ? 1u : 0u;
  o[14] = koi_subgroup_elect() ? 1u : 0u;
  o[15] = koi_subgroup_or(1u << (id & 31u));
}

void test_subgroups(void) {
  enum { N = 256 };
  koi_dptr(unsigned) d;
  OK(koi_malloc(&d, N * NOUT * sizeof(unsigned)));
  if (!koi_device_has(KOI_FEATURE_SUBGROUPS)) {
    EXPECT(KOI_ERROR_UNSUPPORTED, koi_kernel_supported(subgroups));
    EXPECT(KOI_ERROR_UNSUPPORTED, koi_launch(subgroups, koi_dim3_make(N / 64, 1, 1), d));
    OK(koi_free(d));
    return;
  }
  OK(koi_kernel_supported(subgroups));
  OK(koi_launch(subgroups, koi_dim3_make(N / 64, 1, 1), d));
  static unsigned h[N * NOUT];
  OK(koi_memcpy(h, d, sizeof h));
  for (unsigned i = 0; i < N; ++i) {
    const unsigned *o = h + i * NOUT, size = o[0], id = o[1];
    CHECK(size >= 1 && size <= 128 && (size & (size - 1)) == 0);
    CHECK(id < size);
    CHECK(o[2] == size);
    CHECK(o[3] == size);
    CHECK(o[4] == id + 1);
    CHECK(o[5] == id);
    CHECK(o[6] == size - 1);
    CHECK(o[7] == 0);
    CHECK(o[8] == 100);
    if (size > 1) CHECK(o[9] == (id ^ 1u));
    CHECK(o[10] == 0);
    CHECK(o[11] == (size >= 32 ? 0xffffffffu : (1u << size) - 1u));
    CHECK(o[12] == 1);
    CHECK(o[13] == 1);
    CHECK(o[14] == (id == 0));
    CHECK(o[15] == (size >= 32 ? 0xffffffffu : (1u << size) - 1u));
  }
  OK(koi_free(d));
}
