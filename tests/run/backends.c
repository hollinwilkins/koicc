/* Backends (M23): code chosen per backend with __KOI_BACKEND_<NAME>__, 64-bit
 * integers and doubles where the backend has them, and a kernel a default
 * backend can't translate, which that backend reports as unsupported. */
#include "koitest.h"
#include <string.h>

__compute__ koi_workgroup_size(1, 1, 1)
void k_which(int *out) {
#if defined(__KOI_BACKEND_WEBGPU__)
  out[0] = 1;
#elif defined(__KOI_BACKEND_VULKAN__)
  out[0] = 2;
#elif defined(__KOI_BACKEND_CPU__)
  out[0] = 4;
#else
  out[0] = -1;
#endif
}

void test_backends_ifdef(void) {
  int h = 0;
  koi_dptr(int) d;
  OK(koi_malloc(&d, sizeof h));
  OK(koi_launch(k_which, koi_dim3_make(1, 1, 1), d));
  OK(koi_memcpy(&h, d, sizeof h));
  OK(koi_free(d));
  TEST_ASSERT_EQUAL_INT(koitest_webgpu() ? 1 : koitest_vulkan() ? 2 : 4, h);
}

/* WGSL has no 64-bit types; Vulkan and the CPU do. */
#if defined(__KOI_BACKEND_VULKAN__) || defined(__KOI_BACKEND_CPU__)
#define WIDE 1
#endif

__host__ __device__ static void wide(int *out, int a) {
#ifdef WIDE
  long long x = (long long)a * 1000000007LL;
  double d = (double)x / 3.0;
  out[0] = (int)(x % 1000003LL);
  out[1] = (int)(d / 1e6);
  out[2] = 1;
#else
  (void)a;
  out[0] = out[1] = out[2] = 0;
#endif
}

__compute__ koi_workgroup_size(1, 1, 1)
void k_wide(int *out, int a) { wide(out, a); }

void test_backends_wide(void) {
  if (koitest_webgpu()) TEST_IGNORE_MESSAGE("64-bit types need Vulkan or the CPU");
  int h[3] = {0}, want[3];
  koi_dptr(int) d;
  OK(koi_malloc(&d, sizeof h));
  OK(koi_launch(k_wide, koi_dim3_make(1, 1, 1), d, 123457));
  OK(koi_memcpy(h, d, sizeof h));
  OK(koi_free(d));
  wide(want, 123457);
  TEST_ASSERT_EQUAL_INT(1, h[2]);
  TEST_ASSERT_EQUAL_INT_ARRAY(want, h, 3);
}

/* Inline WGSL without a guard for the WebGPU backend: Vulkan, a default
 * backend, leaves the kernel out and says why. */
__compute__ koi_workgroup_size(1, 1, 1)
void k_wgsl_only(unsigned *out) {
#ifdef __KOI_DEVICE__
  koiw_wgsl("$out[0] = 7u;");
#else
  out[0] = 7u;
#endif
}

void test_backends_unsupported(void) {
  unsigned h = 0;
  koi_dptr(unsigned) d;
  OK(koi_malloc(&d, sizeof h));
  if (koitest_vulkan()) {
    EXPECT(KOI_ERROR_UNSUPPORTED, koi_kernel_supported(k_wgsl_only));
    CHECK(strstr(koi_get_error_string(), "koiw_wgsl is WebGPU-only") != NULL);
    CHECK(strstr(koi_get_error_string(), "backends.c:") != NULL);
    EXPECT(KOI_ERROR_UNSUPPORTED, koi_launch(k_wgsl_only, koi_dim3_make(1, 1, 1), d));
  } else {
    OK(koi_kernel_supported(k_wgsl_only));
    OK(koi_launch(k_wgsl_only, koi_dim3_make(1, 1, 1), d));
    OK(koi_memcpy(&h, d, sizeof h));
    TEST_ASSERT_EQUAL_UINT(7u, h);
  }
  OK(koi_free(d));
}
