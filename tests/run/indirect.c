/* Indirect launches: koi_launch_indirect with workgroup counts a kernel
 * wrote, zero counts, the backend's own koiw_/koiv_/koim_/koid12_launch_indirect,
 * the program's own command recording, and errors. On the CPU runtime and
 * OpenGL ES 2.0 the counts are read on the host at the call. */
#include "koitest.h"
#include <string.h>

/* Writes the grid for n elements, 64 to a workgroup, as x by 2. */
__compute__ koi_workgroup_size(1, 1, 1)
void ind_grid(koi_dispatch_indirect_args *args, unsigned n) {
  args->x = (n + 127u) / 128u;
  args->y = 2u;
  args->z = 1u;
}

/* Marks its elements, and records the grid it was launched with. */
__compute__ koi_workgroup_size(64, 1, 1)
void ind_mark(unsigned *out, unsigned n, unsigned *grid) {
  unsigned i = koi_global_id.x + koi_global_id.y * koi_num_workgroups.x * 64u;
  if (i < n) out[i] = i + 1u;
  if (i == 0) {
    grid[0] = koi_num_workgroups.x;
    grid[1] = koi_num_workgroups.y;
    grid[2] = koi_num_workgroups.z;
  }
}

void test_indirect_launch(void) {
  enum { N = 1000 };
  koi_dptr(koi_dispatch_indirect_args) args;
  koi_dptr(unsigned) out, grid;
  OK(koi_malloc(&args, 2 * sizeof(koi_dispatch_indirect_args)));
  OK(koi_malloc(&out, N * sizeof(unsigned)));
  OK(koi_malloc(&grid, 3 * sizeof(unsigned)));
  OK(koi_memset(out, 0, N * sizeof(unsigned)));
  OK(koi_memset(grid, 0, 3 * sizeof(unsigned)));
  /* the counts, written on the device, then used without the host reading them */
  OK(koi_launch(ind_grid, koi_dim3_make(1, 1, 1), args, (unsigned)N));
  OK(koi_launch_indirect(ind_mark, args, out, (unsigned)N, grid));
  static unsigned h[N];
  unsigned g[3];
  OK(koi_memcpy(h, out, sizeof h));
  OK(koi_memcpy(g, grid, sizeof g));
  for (unsigned i = 0; i < N; ++i) TEST_ASSERT_EQUAL_UINT(i + 1, h[i]);
  TEST_ASSERT_EQUAL_UINT(8, g[0]);
  TEST_ASSERT_EQUAL_UINT(2, g[1]);
  TEST_ASSERT_EQUAL_UINT(1, g[2]);

  /* a second record (an offset into the allocation) with a zero count: nothing runs */
  koi_dispatch_indirect_args none = {0, 1, 1};
  OK(koi_memcpy(args + 1, &none, sizeof none));
  OK(koi_memset(out, 0, N * sizeof(unsigned)));
  OK(koi_launch_indirect(ind_mark, args + 1, out, (unsigned)N, grid));
  OK(koi_memcpy(h, out, sizeof h));
  TEST_ASSERT_EQUAL_UINT(0, h[0]);
  TEST_ASSERT_EQUAL_UINT(0, h[N - 1]);

  /* errors */
  koi_dptr(koi_dispatch_indirect_args) null = NULL;
  EXPECT(KOI_ERROR_INVALID_VALUE, koi_launch_indirect(ind_mark, null, out, (unsigned)N, grid));
  EXPECT(KOI_ERROR_INVALID_VALUE,
         koi_launch_indirect(ind_mark, (koi_dptr(koi_dispatch_indirect_args))((koi_dptr(char))args + 2), out,
                             (unsigned)N, grid)); /* not 4-byte aligned */
  EXPECT(KOI_ERROR_INVALID_VALUE,
         koi_launch_indirect(ind_mark, (koi_dptr(koi_dispatch_indirect_args))((koi_dptr(char))args + 16), out,
                             (unsigned)N, grid)); /* 12 bytes past the end */
  OK(koi_free(args));
  OK(koi_free(out));
  OK(koi_free(grid));
}

/* The backend's own indirect launch, and another backend's. */
void test_indirect_backend_api(void) {
  koi_dptr(koi_dispatch_indirect_args) args;
  koi_dptr(unsigned) out, grid;
  OK(koi_malloc(&args, sizeof(koi_dispatch_indirect_args)));
  OK(koi_malloc(&out, 128 * sizeof(unsigned)));
  OK(koi_malloc(&grid, 3 * sizeof(unsigned)));
  koi_dispatch_indirect_args a = {1, 1, 1};
  OK(koi_memcpy(args, &a, sizeof a));
  koi_result w = koiw_launch_indirect(ind_mark, args, out, 64u, grid);
  TEST_ASSERT_EQUAL_INT(koitest_webgpu() ? KOI_SUCCESS : KOI_ERROR_INVALID_VALUE, w);
  if (w != KOI_SUCCESS) koi_get_last_error();
#ifdef KOI_VULKAN
  koi_result v = koiv_launch_indirect(ind_mark, args, out, 64u, grid);
  TEST_ASSERT_EQUAL_INT(koitest_vulkan() ? KOI_SUCCESS : KOI_ERROR_INVALID_VALUE, v);
  if (v != KOI_SUCCESS) koi_get_last_error();
#endif
#ifdef KOI_METAL
  koi_result m = koim_launch_indirect(ind_mark, args, out, 64u, grid);
  TEST_ASSERT_EQUAL_INT(koitest_metal() ? KOI_SUCCESS : KOI_ERROR_INVALID_VALUE, m);
  if (m != KOI_SUCCESS) koi_get_last_error();
#endif
#ifdef KOI_D3D12
  koi_result d = koid12_launch_indirect(ind_mark, args, out, 64u, grid);
  TEST_ASSERT_EQUAL_INT(koitest_d3d12() ? KOI_SUCCESS : KOI_ERROR_INVALID_VALUE, d);
  if (d != KOI_SUCCESS) koi_get_last_error();
#endif
#ifdef KOI_D3D11
  koi_result d11 = koid11_launch_indirect(ind_mark, args, out, 64u, grid);
  TEST_ASSERT_EQUAL_INT(koitest_d3d11() ? KOI_SUCCESS : KOI_ERROR_INVALID_VALUE, d11);
  if (d11 != KOI_SUCCESS) koi_get_last_error();
#endif
  unsigned h[64];
  OK(koi_memcpy(h, out, sizeof h));
  if (!koitest_cpu()) TEST_ASSERT_EQUAL_UINT(64, h[63]);
  OK(koi_free(args));
  OK(koi_free(out));
  OK(koi_free(grid));
}
