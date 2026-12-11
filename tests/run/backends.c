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

/* Real pointers (Vulkan, CPU): a list the host builds in device memory with
 * plain pointers, walked without arena declarations; NULL checks, pointer
 * comparison and subtraction, stored pointers and byte stores. */
struct bnode {
  int value;
  struct bnode *next;
};

__compute__ koi_workgroup_size(1, 1, 1)
void k_list(const struct bnode *head, struct bnode *nodes, unsigned char *bytes, int *out) {
#ifndef __KOI_BACKEND_WEBGPU__
  long long sum = 0;
  int len = 0;
  for (const struct bnode *n = head; n; n = n->next) {
    sum += n->value;
    ++len;
  }
  out[0] = (int)sum;
  out[1] = len;
  /* Reverse the list in place: stored pointers. */
  struct bnode *prev = NULL, *cur = nodes;
  while (cur != NULL) {
    struct bnode *next = cur->next;
    cur->next = prev;
    prev = cur;
    cur = next;
  }
  out[2] = (int)(prev - nodes); /* the old tail's index */
  for (int i = 0; i < 5; ++i) bytes[i] = (unsigned char)(250 + i);
#else
  (void)head, (void)nodes, (void)bytes, (void)out;
#endif
}

void test_backends_pointers(void) {
  if (koitest_webgpu()) TEST_IGNORE_MESSAGE("plain pointers in device memory need Vulkan or the CPU");
  enum { N = 6 };
  struct bnode host[N];
  koi_dptr(struct bnode) d;
  koi_dptr(unsigned char) b;
  koi_dptr(int) o;
  OK(koi_malloc(&d, sizeof host));
  OK(koi_malloc(&b, 8));
  OK(koi_malloc(&o, 3 * sizeof(int)));
  OK(koi_memset(b, 0, 8));
  for (int i = 0; i < N; ++i) {
    host[i].value = i * 10 + 1;
    host[i].next = i + 1 < N ? (struct bnode *)d + i + 1 : NULL;
  }
  OK(koi_memcpy(d, host, sizeof host));
  OK(koi_launch(k_list, koi_dim3_make(1, 1, 1), d, d, b, o));
  int out[3];
  unsigned char bytes[8];
  struct bnode after[N];
  OK(koi_memcpy(out, o, sizeof out));
  OK(koi_memcpy(bytes, b, sizeof bytes));
  OK(koi_memcpy(after, d, sizeof after));
  TEST_ASSERT_EQUAL_INT(1 + 11 + 21 + 31 + 41 + 51, out[0]);
  TEST_ASSERT_EQUAL_INT(N, out[1]);
  TEST_ASSERT_EQUAL_INT(N - 1, out[2]);
  for (int i = 0; i < 5; ++i) TEST_ASSERT_EQUAL_UINT8(250 + i, bytes[i]);
  TEST_ASSERT_EQUAL_UINT8(0, bytes[5]);
  CHECK(after[0].next == NULL);
  for (int i = 1; i < N; ++i) CHECK(after[i].next == (struct bnode *)d + i - 1);
  OK(koi_free(d));
  OK(koi_free(b));
  OK(koi_free(o));
}
