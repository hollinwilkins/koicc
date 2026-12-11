/* The backend APIs (M23): kernels and device functions in one backend's
 * namespace (__koiw_compute__, __koiv_compute__, __koiv_device__), kernels
 * for several backends, and the per-backend launch and memory calls, which
 * check the context's backend and the kernel's. */
#include "koitest.h"
#include <stdatomic.h>
#include <string.h>

/* WebGPU only: inline WGSL needs no #ifdef here. */
__koiw_compute__ koi_workgroup_size(1, 1, 1)
void kw_wgsl(int *p) { koiw_wgsl("$p[0] = 7;"); }

/* WebGPU's own texture types. */
__koiw_compute__ koi_workgroup_size(1, 1, 1)
void kw_texture(koiw_texture2d t, float *out) { out[0] = koi_texture2d_load(t, koi_i32_2_make(1, 0), 0).y; }

#ifdef KOI_VULKAN
/* Vulkan only: 64-bit integers in a Vulkan device function. */
__koiv_device__ static long long kv_triple(long long x) { return x * 3; }
__koiv_compute__ koi_workgroup_size(1, 1, 1)
void kv_wide(long long *p) { p[0] = kv_triple(p[0]); }

/* Inline GLSL: values, pointers (of a struct), built-ins, a constant, a type
 * and a device function. */
typedef struct { unsigned a, b; } GPair;
const unsigned g_bias = 100u;
__koiv_device__ unsigned g_twice(unsigned x) { return 2u * x; }
__koiv_compute__ koi_workgroup_size(4, 1, 1)
void kv_glsl(unsigned *out, GPair *pairs, unsigned k) {
  unsigned i = koi_global_id.x, r = 0;
  koiv_glsl("$r = uint(bitCount($k)) + $g_twice($i);\n"
            "$out[$i] = $r + $g_bias;\n"
            "$GPair q = $GPair($koi_global_id.x, 10u);\n"
            "$pairs[$i].m_b = q.m_a + q.m_b;");
  (void)i, (void)r, (void)k;
}

/* Memory orders beyond relaxed (Vulkan's memory model): invocation 0
 * publishes data with a release store, the others read it after an acquire
 * load that sees the flag (a bounded wait: no result is fine, stale data
 * isn't). Plus seq_cst read-modify-writes and a fence. */
__koiv_compute__ koi_workgroup_size(64, 1, 1)
void kv_orders(int *data, _Atomic int *flag, int *seen, _Atomic int *count) {
  unsigned i = koi_global_id.x;
  if (i == 0) {
    data[0] = 41;
    data[1] = 42;
    atomic_store_explicit(flag, 1, memory_order_release);
  } else {
    int ok = 0;
    for (int n = 0; n < 100000 && !ok; ++n) ok = atomic_load_explicit(flag, memory_order_acquire);
    seen[i] = ok ? data[0] + data[1] : -1;
  }
  atomic_thread_fence(memory_order_seq_cst);
  atomic_fetch_add_explicit(count, 1, memory_order_seq_cst);
  int e = 0;
  atomic_compare_exchange_strong_explicit(count, &e, 0, memory_order_acq_rel, memory_order_acquire);
}
#endif
/* Generic code keeps inline GLSL to Vulkan's translation. */
__compute__ koi_workgroup_size(1, 1, 1)
void k_glsl_ifdef(int *p) {
#ifdef __KOI_BACKEND_VULKAN__
  koiv_glsl("$p[0] = 21;");
#else
  p[0] = 12;
#endif
}

/* Both GPU backends, no CPU version. */
__koiw_compute__ __koiv_compute__ koi_workgroup_size(1, 1, 1)
void kwv_both(int *p) { p[0] = 5; }

/* Generic: every backend. */
__compute__ koi_workgroup_size(1, 1, 1)
void k_generic(int *p) { p[0] = 9; }

static int run1(koi_result *rr, int which) {
  int h = 0;
  koi_dptr(int) d;
  OK(koi_malloc(&d, sizeof h));
  OK(koi_memset(d, 0, sizeof h));
  koi_result r = KOI_SUCCESS;
  switch (which) {
  case 0: r = koi_launch(kw_wgsl, koi_dim3_make(1, 1, 1), d); break;
  case 1: r = koiw_launch(kw_wgsl, koi_dim3_make(1, 1, 1), d); break;
  case 2: r = koi_launch(kwv_both, koi_dim3_make(1, 1, 1), d); break;
  case 3: r = koiw_launch(kwv_both, koi_dim3_make(1, 1, 1), d); break;
  case 4: r = koiv_launch(kwv_both, koi_dim3_make(1, 1, 1), d); break;
  case 5: r = koiw_launch(k_generic, koi_dim3_make(1, 1, 1), d); break;
  case 6: r = koiv_launch(k_generic, koi_dim3_make(1, 1, 1), d); break;
  case 7: r = koiv_launch(kw_wgsl, koi_dim3_make(1, 1, 1), d); break;
  }
  koi_get_last_error(); /* (a failed launch is also the sticky error) */
  if (r == KOI_SUCCESS) OK(koi_memcpy(&h, d, sizeof h));
  OK(koi_free(d));
  *rr = r;
  return h;
}

void test_backendapis_launch(void) {
  koi_result r;
  int w = koitest_webgpu(), v = koitest_vulkan();
  int h = run1(&r, 0); /* WebGPU-only kernel through the generic call */
  TEST_ASSERT_EQUAL_INT(w ? KOI_SUCCESS : KOI_ERROR_UNSUPPORTED, r);
  if (w) TEST_ASSERT_EQUAL_INT(7, h);
  h = run1(&r, 1);
  TEST_ASSERT_EQUAL_INT(w ? KOI_SUCCESS : KOI_ERROR_INVALID_VALUE, r);
  if (w) TEST_ASSERT_EQUAL_INT(7, h);
  h = run1(&r, 2); /* both GPU backends; not the CPU */
  TEST_ASSERT_EQUAL_INT(w || v ? KOI_SUCCESS : KOI_ERROR_UNSUPPORTED, r);
  if (w || v) TEST_ASSERT_EQUAL_INT(5, h);
  h = run1(&r, 3);
  TEST_ASSERT_EQUAL_INT(w ? KOI_SUCCESS : KOI_ERROR_INVALID_VALUE, r);
  h = run1(&r, 4);
  TEST_ASSERT_EQUAL_INT(v ? KOI_SUCCESS : KOI_ERROR_INVALID_VALUE, r);
  if (v) TEST_ASSERT_EQUAL_INT(5, h);
  h = run1(&r, 5); /* generic kernels through the backend calls */
  TEST_ASSERT_EQUAL_INT(w ? KOI_SUCCESS : KOI_ERROR_INVALID_VALUE, r);
  if (w) TEST_ASSERT_EQUAL_INT(9, h);
  h = run1(&r, 6);
  TEST_ASSERT_EQUAL_INT(v ? KOI_SUCCESS : KOI_ERROR_INVALID_VALUE, r);
  if (v) TEST_ASSERT_EQUAL_INT(9, h);
  h = run1(&r, 7); /* a WebGPU kernel through koiv_launch */
  TEST_ASSERT_EQUAL_INT(v ? KOI_ERROR_UNSUPPORTED : KOI_ERROR_INVALID_VALUE, r);
}

void test_backendapis_vulkan_only(void) {
#ifdef KOI_VULKAN
  long long h = 1234567890123LL;
  koi_dptr(long long) d;
  OK(koi_malloc(&d, sizeof h));
  OK(koi_memcpy(d, &h, sizeof h));
  koi_result r = koi_launch(kv_wide, koi_dim3_make(1, 1, 1), d);
  koi_get_last_error();
  TEST_ASSERT_EQUAL_INT(koitest_vulkan() ? KOI_SUCCESS : KOI_ERROR_UNSUPPORTED, r);
  if (koitest_vulkan()) {
    OK(koi_memcpy(&h, d, sizeof h));
    TEST_ASSERT_TRUE(h == 3703703670369LL);
  }
  OK(koi_free(d));
#else
  TEST_IGNORE_MESSAGE("no Vulkan on this target");
#endif
}

void test_backendapis_inline_glsl(void) {
#ifdef KOI_VULKAN
  if (!koitest_vulkan()) TEST_IGNORE_MESSAGE("koiv_glsl needs Vulkan");
  unsigned out[4];
  GPair pairs[4] = {{0}};
  koi_dptr(unsigned) d;
  koi_dptr(GPair) dp;
  OK(koi_malloc(&d, sizeof out));
  OK(koi_malloc(&dp, sizeof pairs));
  OK(koi_memcpy(dp, pairs, sizeof pairs));
  OK(koiv_launch(kv_glsl, koi_dim3_make(1, 1, 1), d, dp, 7u));
  OK(koi_memcpy(out, d, sizeof out));
  OK(koi_memcpy(pairs, dp, sizeof pairs));
  for (unsigned i = 0; i < 4; ++i) {
    TEST_ASSERT_EQUAL_UINT(103 + 2 * i, out[i]);
    TEST_ASSERT_EQUAL_UINT(10 + i, pairs[i].b);
  }
  OK(koi_free(d));
  OK(koi_free(dp));
  int h = 0;
  koi_dptr(int) di;
  OK(koi_malloc(&di, sizeof h));
  OK(koi_launch(k_glsl_ifdef, koi_dim3_make(1, 1, 1), di));
  OK(koi_memcpy(&h, di, sizeof h));
  TEST_ASSERT_EQUAL_INT(21, h);
  OK(koi_free(di));
#else
  TEST_IGNORE_MESSAGE("no Vulkan on this target");
#endif
}

void test_backendapis_memory_orders(void) {
#ifdef KOI_VULKAN
  if (!koitest_vulkan()) TEST_IGNORE_MESSAGE("needs Vulkan");
  int data[2] = {0, 0}, flag = 0, seen[64], count = 0;
  koi_dptr(void) dd, ds;
  koi_dptr(void) df, dc;
  OK(koi_malloc(&dd, sizeof data));
  OK(koi_malloc(&df, sizeof flag));
  OK(koi_malloc(&ds, sizeof seen));
  OK(koi_malloc(&dc, sizeof count));
  OK(koi_memcpy(dd, data, sizeof data));
  OK(koi_memcpy(df, &flag, sizeof flag));
  OK(koi_memcpy(dc, &count, sizeof count));
  koi_result r = koiv_launch(kv_orders, koi_dim3_make(1, 1, 1), dd, df, ds, dc);
  if (r == KOI_ERROR_UNSUPPORTED) {
    koi_get_last_error();
    TEST_IGNORE_MESSAGE("no vulkanMemoryModel");
  }
  OK(r);
  OK(koi_memcpy(seen, ds, sizeof seen));
  OK(koi_memcpy(&count, dc, sizeof count));
  int published = 0;
  for (int i = 1; i < 64; ++i) {
    TEST_ASSERT_TRUE_MESSAGE(seen[i] == 83 || seen[i] == -1, "stale data after an acquire load");
    published += seen[i] == 83;
  }
  TEST_ASSERT_EQUAL_INT(64, count);
  (void)published;
  OK(koi_free(dd));
  OK(koi_free(df));
  OK(koi_free(ds));
  OK(koi_free(dc));
#else
  TEST_IGNORE_MESSAGE("no Vulkan on this target");
#endif
}

void test_backendapis_memory(void) {
  int w = koitest_webgpu(), v = koitest_vulkan();
  int x = 42, y = 0;
  koi_dptr(int) d = NULL;
  koi_result r = koiw_malloc(&d, sizeof x);
  koi_get_last_error();
  TEST_ASSERT_EQUAL_INT(w ? KOI_SUCCESS : KOI_ERROR_INVALID_VALUE, r);
  if (w) {
    OK(koiw_memcpy(d, &x, sizeof x));
    OK(koiw_memcpy(&y, d, sizeof y));
    TEST_ASSERT_EQUAL_INT(42, y);
    OK(koiw_memset(d, 0, sizeof x));
    OK(koiw_free(d));
  }
  r = koiv_malloc(&d, sizeof x);
  koi_get_last_error();
  TEST_ASSERT_EQUAL_INT(v ? KOI_SUCCESS : KOI_ERROR_INVALID_VALUE, r);
  if (v) {
    OK(koiv_memcpy(d, &x, sizeof x));
    y = 0;
    OK(koiv_memcpy(&y, d, sizeof y));
    TEST_ASSERT_EQUAL_INT(42, y);
    OK(koiv_free(d));
  }
}

void test_backendapis_webgpu_texture(void) {
  KOITEST_WEBGPU_ONLY("koiw_ textures");
  koiw_texture t;
  OK(koiw_texture_create(&(koiw_texture_desc){.width = 2, .height = 1, .format = WGPUTextureFormat_RGBA32Float}, &t));
  float texels[64] = {0, 0, 0, 0, 0, 0.75f, 0, 0}; /* one row, padded to 256 bytes */
  koi_dptr(float) up, out;
  OK(koi_malloc(&up, sizeof texels));
  OK(koi_memcpy(up, texels, sizeof texels));
  OK(koiw_texture_write(t, NULL, up, 256, 0));
  OK(koi_malloc(&out, sizeof(float)));
  OK(koiw_launch(kw_texture, koi_dim3_make(1, 1, 1), t.view, out));
  float h = 0;
  OK(koi_memcpy(&h, out, sizeof h));
  TEST_ASSERT_EQUAL_FLOAT(0.75f, h);
  OK(koi_free(up));
  OK(koi_free(out));
  OK(koiw_texture_destroy(t));
}
