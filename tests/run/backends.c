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
#elif defined(__KOI_BACKEND_METAL__)
  out[0] = 8;
#elif defined(__KOI_BACKEND_D3D12__)
  out[0] = 64;
#elif defined(__KOI_BACKEND_D3D11__)
  out[0] = 128;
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
  TEST_ASSERT_EQUAL_INT(koitest_webgpu() ? 1 : koitest_vulkan() ? 2 : koitest_metal() ? 8 : koitest_d3d12() ? 64 : koitest_d3d11() ? 128 : 4, h);
}

/* WGSL has no 64-bit types; Vulkan, Direct3D 12 and the CPU do. */
#if defined(__KOI_BACKEND_VULKAN__) || defined(__KOI_BACKEND_D3D12__) || defined(__KOI_BACKEND_CPU__)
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
  if (koitest_webgpu() || koitest_metal() || koitest_d3d11())
    TEST_IGNORE_MESSAGE("64-bit types need Vulkan, Direct3D 12 or the CPU (Metal has no doubles, shader model 5.0 neither)");
  int h[3] = {0}, want[3];
  koi_dptr(int) d;
  OK(koi_malloc(&d, sizeof h));
  koi_result r = koi_launch(k_wide, koi_dim3_make(1, 1, 1), d, 123457);
  if (r == KOI_ERROR_UNSUPPORTED && koitest_vulkan() && strstr(koi_get_error_string(), "uses doubles")) {
    OK(koi_free(d)); /* (MoltenVK: no shaderFloat64) */
    TEST_IGNORE_MESSAGE("the Vulkan device has no doubles (shaderFloat64)");
  }
  if (r == KOI_ERROR_UNSUPPORTED && koitest_d3d12() && strstr(koi_get_error_string(), "uses doubles")) {
    OK(koi_free(d)); /* (vkd3d-proton on lavapipe) */
    TEST_IGNORE_MESSAGE("the Direct3D 12 device has no doubles (DoublePrecisionFloatShaderOps)");
  }
  OK(r);
  OK(koi_memcpy(h, d, sizeof h));
  OK(koi_free(d));
  wide(want, 123457);
  TEST_ASSERT_EQUAL_INT(1, h[2]);
  TEST_ASSERT_EQUAL_INT_ARRAY(want, h, 3);
}

/* Inline WGSL without a guard for the WebGPU backend: Vulkan or Metal, a default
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
  if (koitest_vulkan() || koitest_metal() || koitest_d3d12() || koitest_d3d11()) {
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

/* Real pointers (Vulkan, Metal, CPU): a list the host builds in device memory with
 * plain pointers, walked without arena declarations; NULL checks, pointer
 * comparison and subtraction, stored pointers and byte stores. */
struct bnode {
  int value;
  struct bnode *next;
};

__compute__ koi_workgroup_size(1, 1, 1)
void k_list(const struct bnode *head, struct bnode *nodes, unsigned char *bytes, int *out) {
#ifndef __KOI_BACKEND_WEBGPU__
#ifdef __KOI_BACKEND_D3D11__
  int sum = 0; /* (shader model 5.0 has no 64-bit integers) */
#else
  long long sum = 0;
#endif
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

/* Arguments beyond Vulkan's push constants (an argument block there): a
 * 192-byte struct and ten pointers. */
typedef struct { koi_f32_4x4 a, b, c; } BigArgs;
__compute__ koi_workgroup_size(4, 1, 1)
void k_big_args(BigArgs m, float *o0, float *o1, float *o2, float *o3, float *o4, float *o5, float *o6, float *o7,
                float *o8, unsigned *count, float tail) {
  unsigned i = koi_global_id.x;
  float v = m.a.c[0].x + m.b.c[1].y + m.c.c[3].w + tail;
  o0[i] = v, o1[i] = v + 1, o2[i] = v + 2, o3[i] = v + 3, o4[i] = v + 4;
  o5[i] = v + 5, o6[i] = v + 6, o7[i] = v + 7, o8[i] = v + 8;
  if (i == 0) count[0] = 4u;
}

void test_backends_big_args(void) {
  BigArgs m;
  memset(&m, 0, sizeof m);
  m.a.c[0].x = 1.0f, m.b.c[1].y = 10.0f, m.c.c[3].w = 100.0f;
  koi_dptr(float) d[9];
  for (int j = 0; j < 9; ++j) OK(koi_malloc(&d[j], 4 * sizeof(float)));
  koi_dptr(unsigned) dc;
  OK(koi_malloc(&dc, sizeof(unsigned)));
  for (int rep = 0; rep < 3; ++rep) /* several blocks in one submission */
    OK(koi_launch(k_big_args, koi_dim3_make(1, 1, 1), m, d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7], d[8], dc,
                  (float)(1000 * rep)));
  OK(koi_device_synchronize());
  for (int j = 0; j < 9; ++j) {
    float h[4];
    OK(koi_memcpy(h, d[j], sizeof h));
    for (int i = 0; i < 4; ++i) TEST_ASSERT_EQUAL_FLOAT(2111.0f + (float)j, h[i]);
    OK(koi_free(d[j]));
  }
  unsigned c = 0;
  OK(koi_memcpy(&c, dc, sizeof c));
  TEST_ASSERT_EQUAL_UINT(4, c);
  OK(koi_free(dc));
}
