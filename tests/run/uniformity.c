/* What WGSL's uniformity analysis needs (Tint, in Chrome and Dawn, rejects
 * barriers in control flow it can't prove uniform): loads through const
 * pointers (read-only storage) and the workgroup built-ins are uniform, so
 * a barrier may follow a branch on them. Const atomics bind read-only too,
 * as their plain type. __uniform__ pointer parameters bind as uniform
 * buffers (koi_malloc2's .uniform), and KOI_MAX_STORAGE_BUFFERS caps a
 * context's storage buffers. Every backend runs the kernels; the WebGPU
 * binding rules are checked on WebGPU. */
#define _POSIX_C_SOURCE 200809L /* setenv */
#include "koitest.h"
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>

#define UWG 64u

/* A barrier in a loop bounded by a value loaded through a const pointer. */
__compute__ koi_workgroup_size(UWG, 1, 1)
void k_uni_loop(const unsigned *meta, unsigned *out) {
  __workgroup__ unsigned w[UWG];
  const unsigned n = meta[0], l = koi_local_index;
  for (unsigned first = 0; first < n; first += UWG) {
    w[l] = first + l;
    koi_workgroup_barrier();
    out[first + l] = w[UWG - 1 - l];
    koi_workgroup_barrier();
  }
}

/* An early return on the workgroup built-ins and a const load, then a
 * barrier. */
__compute__ koi_workgroup_size(UWG, 1, 1)
void k_uni_early(const unsigned *meta, unsigned *out) {
  __workgroup__ unsigned w[UWG];
  const unsigned t = koi_workgroup_id.x + koi_workgroup_id.y * koi_num_workgroups.x;
  if (t * UWG >= meta[0]) return;
  const unsigned l = koi_local_index;
  w[l] = t * 1000u + l;
  koi_workgroup_barrier();
  out[t * UWG + l] = w[UWG - 1 - l];
}

/* Const atomics: loads, in the kernel and in a device function. */
__device__ static unsigned uni_load(const _Atomic unsigned *a, unsigned i) {
  return atomic_load_explicit(&a[i], memory_order_relaxed);
}
__compute__ koi_workgroup_size(UWG, 1, 1)
void k_uni_catomic(const _Atomic unsigned *a, unsigned *out, unsigned n) {
  unsigned i = koi_global_id.x;
  if (i < n) out[i] = atomic_load_explicit(&a[i], memory_order_relaxed) * 2u + uni_load(a, n - 1u - i);
}

/* __uniform__: a struct meeting WGSL's uniform rules (32 bytes), read in a
 * kernel, a device function and a fragment shader. */
typedef struct {
  koi_f32_4 color;
  unsigned n, scale, bias, pad;
} UniInfo;
__device__ static unsigned uni_bias(const UniInfo *q) { return q[0].bias + q->pad; }
__compute__ koi_workgroup_size(UWG, 1, 1)
void k_uni_info(__uniform__ const UniInfo *info, unsigned *out) {
  unsigned i = koi_global_id.x;
  if (i < info->n) out[i] = i * info->scale + uni_bias(info);
}
/* Breaks the rules without uniform_buffer_standard_layout: 24 bytes. */
typedef struct {
  unsigned a, b, c, d, e, f;
} UniOdd;
__compute__ koi_workgroup_size(1, 1, 1)
void k_uni_odd(__uniform__ const UniOdd *o, unsigned *out) { out[0] = o->a + o->f; }

typedef struct {
  koi_f32_4 pos __position__;
} UniVaryings;
__vertex__ UniVaryings uni_vs_full(void) {
  int i = (int)koi_vertex_index;
  float x = i == 1 ? 2.0f : 0.0f, y = i == 2 ? 2.0f : 0.0f;
  UniVaryings o;
  o.pos = koi_f32_4_make(x * 2.0f - 1.0f, 1.0f - y * 2.0f, 0.5f, 1.0f);
  return o;
}
__fragment__ koi_f32_4 uni_fs(UniVaryings in, __uniform__ const UniInfo *info) { return info->color; }

/* Nine distinct buffers, for KOI_MAX_STORAGE_BUFFERS=8. */
__compute__ koi_workgroup_size(1, 1, 1)
void k_uni_nine(unsigned *a, unsigned *b, unsigned *c, unsigned *d, unsigned *e, unsigned *f, unsigned *g, unsigned *h,
                unsigned *i) {
  a[0] = b[0] + c[0] + d[0] + e[0] + f[0] + g[0] + h[0] + i[0];
}

static int uni_webgpu(void) {
#ifdef KOI_WEBGPU
  return koitest_webgpu();
#else
  return 0;
#endif
}

void test_uniformity_const_loop(void) {
  enum { N = 5 * UWG };
  unsigned meta[1] = {N}, out[N];
  koi_dptr(unsigned) dm, dout;
  OK(koi_malloc(&dm, sizeof meta));
  OK(koi_malloc(&dout, sizeof out));
  OK(koi_memcpy(dm, meta, sizeof meta));
  OK(koi_launch(k_uni_loop, koi_dim3_make(1, 1, 1), dm, dout));
  OK(koi_memcpy(out, dout, sizeof out));
  for (unsigned i = 0; i < N; ++i) TEST_ASSERT_EQUAL_UINT(i / UWG * UWG + UWG - 1 - i % UWG, out[i]);
  OK(koi_free(dm));
  OK(koi_free(dout));
}

void test_uniformity_early_return(void) {
  enum { GX = 4, GY = 2, T = 5 }; /* 8 workgroups, 5 of them working */
  unsigned meta[1] = {T * UWG}, out[GX * GY * UWG];
  koi_dptr(unsigned) dm, dout;
  OK(koi_malloc(&dm, sizeof meta));
  OK(koi_malloc(&dout, sizeof out));
  OK(koi_memcpy(dm, meta, sizeof meta));
  OK(koi_memset(dout, 0xff, sizeof out));
  OK(koi_launch(k_uni_early, koi_dim3_make(GX, GY, 1), dm, dout));
  OK(koi_memcpy(out, dout, sizeof out));
  for (unsigned i = 0; i < GX * GY * UWG; ++i)
    TEST_ASSERT_EQUAL_UINT(i < T * UWG ? i / UWG * 1000u + UWG - 1 - i % UWG : 0xffffffffu, out[i]);
  OK(koi_free(dm));
  OK(koi_free(dout));
}

void test_uniformity_const_atomics(void) {
  enum { N = 100 };
  unsigned a[N], out[N];
  for (unsigned i = 0; i < N; ++i) a[i] = i * 7u + 1u;
  koi_dptr(void) da; /* (as the atomics tests pass them) */
  koi_dptr(unsigned) dout;
  OK(koi_malloc(&da, sizeof a));
  OK(koi_malloc(&dout, sizeof out));
  OK(koi_memcpy(da, a, sizeof a));
  OK(koi_launch(k_uni_catomic, koi_dim3_make((N + UWG - 1) / UWG, 1, 1), da, dout, (unsigned)N));
  OK(koi_memcpy(out, dout, sizeof out));
  for (unsigned i = 0; i < N; ++i) TEST_ASSERT_EQUAL_UINT(a[i] * 2u + a[N - 1 - i], out[i]);
  OK(koi_free(da));
  OK(koi_free(dout));
}

void test_uniformity_uniform_kernel(void) {
  enum { N = 70 };
  UniInfo info = {{0.25f, 0.5f, 0.75f, 1.0f}, N, 3, 10, 5};
  unsigned out[N];
  koi_dptr(UniInfo) di;
  koi_dptr(unsigned) dout;
  OK(koi_malloc2(&di, sizeof info, &(koi_malloc_options){.uniform = 1}));
  OK(koi_malloc(&dout, sizeof out));
  OK(koi_memcpy(di, &info, sizeof info));
  OK(koi_launch(k_uni_info, koi_dim3_make((N + UWG - 1) / UWG, 1, 1), di, dout));
  OK(koi_memcpy(out, dout, sizeof out));
  for (unsigned i = 0; i < N; ++i) TEST_ASSERT_EQUAL_UINT(i * 3u + 15u, out[i]);

  if (uni_webgpu()) {
    /* Its rules: an allocation made with .uniform, at a multiple of the
     * offset alignment, not written through another argument. */
    koi_dptr(UniInfo) plain, big;
    OK(koi_malloc(&plain, sizeof info));
    koi_result r = koi_launch(k_uni_info, koi_dim3_make(1, 1, 1), plain, dout);
    TEST_ASSERT_EQUAL_INT(KOI_ERROR_INVALID_VALUE, r);
    TEST_ASSERT_NOT_NULL(strstr(koi_get_error_string(), "wasn't made with koi_malloc2's .uniform option"));
    OK(koi_malloc2(&big, 1024, &(koi_malloc_options){.uniform = 1}));
    WGPULimits lim = WGPU_LIMITS_INIT;
    wgpuDeviceGetLimits(koiw_context_get_device(koi_get_context()), &lim);
    if (lim.minUniformBufferOffsetAlignment > sizeof info) { /* one struct in: not aligned */
      r = koi_launch(k_uni_info, koi_dim3_make(1, 1, 1), big + 1, dout);
      TEST_ASSERT_EQUAL_INT(KOI_ERROR_INVALID_VALUE, r);
      TEST_ASSERT_NOT_NULL(strstr(koi_get_error_string(), "uniform bindings start at multiples of"));
    }
    r = koi_launch(k_uni_info, koi_dim3_make(1, 1, 1), big, (koi_dptr(unsigned))(big + 8)); /* writes it too */
    TEST_ASSERT_EQUAL_INT(KOI_ERROR_INVALID_VALUE, r);
    TEST_ASSERT_NOT_NULL(strstr(koi_get_error_string(), "points into an allocation another argument writes"));
    OK(koi_free(plain));
    OK(koi_free(big));
  }
  OK(koi_free(di));
  OK(koi_free(dout));
}

/* A type breaking the uniform rules runs where the device has
 * uniform_buffer_standard_layout (and off WebGPU), and fails clearly
 * without it (KOI_NO_STD_UNIFORM=1, run.storage-args; Firefox). */
void test_uniformity_uniform_layout(void) {
  UniOdd o = {1, 2, 3, 4, 5, 6};
  unsigned out = 0;
  koi_dptr(UniOdd) d;
  koi_dptr(unsigned) dout;
  OK(koi_malloc2(&d, sizeof o, &(koi_malloc_options){.uniform = 1}));
  OK(koi_malloc(&dout, sizeof out));
  OK(koi_memcpy(d, &o, sizeof o));
  koi_result r = koi_launch(k_uni_odd, koi_dim3_make(1, 1, 1), d, dout);
  if (r == KOI_ERROR_UNSUPPORTED) {
    CHECK(uni_webgpu());
    TEST_ASSERT_NOT_NULL_MESSAGE(strstr(koi_get_error_string(), "__uniform__ parameter 'o': its type is 24 bytes, not a "
                                                                "multiple of 16, which needs uniform_buffer_standard_layout"),
                                 koi_get_error_string());
  } else {
    OK(r);
    CHECK(!getenv("KOI_NO_STD_UNIFORM") || !uni_webgpu());
    OK(koi_memcpy(&out, dout, sizeof out));
    TEST_ASSERT_EQUAL_UINT(7u, out);
  }
  OK(koi_free(d));
  OK(koi_free(dout));
}

void test_uniformity_uniform_fragment(void) {
  if (koi_context_get_backend(NULL) == KOI_BACKEND_CPU) TEST_IGNORE_MESSAGE("no draws on the CPU runtime");
  enum { S = 8 };
  UniInfo info = {{1.0f, 0.0f, 1.0f, 1.0f}, 0, 0, 0, 0};
  koi_dptr(UniInfo) di;
  OK(koi_malloc2(&di, sizeof info, &(koi_malloc_options){.uniform = 1}));
  OK(koi_memcpy(di, &info, sizeof info));
  koi_texture *rt;
  OK(koi_texture_create(koi_texture_desc(.width = S, .height = S), &rt));
  OK(koi_draw(uni_vs_full, uni_fs, koi_draw_config(.color = {{rt, .clear = 1, .clear_color = {0, 0, 0, 1}}}, .vertex_count = 3),
              (), (di)));
  unsigned char img[S * S * 4];
  OK(koi_texture_read(rt, 0, 0, img, 0));
  for (int i = 0; i < S * S; ++i) {
    TEST_ASSERT_EQUAL_UINT8(255, img[i * 4 + 0]);
    TEST_ASSERT_EQUAL_UINT8(0, img[i * 4 + 1]);
    TEST_ASSERT_EQUAL_UINT8(255, img[i * 4 + 2]);
  }
  koi_texture_destroy(rt);
  OK(koi_free(di));
}

/* KOI_MAX_STORAGE_BUFFERS=8 (read as a context is made): nine buffers fail. */
void test_uniformity_max_storage_buffers(void) {
#ifdef __EMSCRIPTEN__
  TEST_IGNORE_MESSAGE("natively only (it makes a context of its own)");
#else
  if (!uni_webgpu()) TEST_IGNORE_MESSAGE("WebGPU's limit");
  koi_context *shared = koi_get_context(), *c;
  char *old = getenv("KOI_MAX_STORAGE_BUFFERS") ? strdup(getenv("KOI_MAX_STORAGE_BUFFERS")) : NULL;
  setenv("KOI_MAX_STORAGE_BUFFERS", "8", 1);
  koi_result ir = koi_init((const koi_backend[]){KOI_BACKEND_WEBGPU, KOI_BACKEND_NONE}, &c);
  if (old) setenv("KOI_MAX_STORAGE_BUFFERS", old, 1);
  else unsetenv("KOI_MAX_STORAGE_BUFFERS");
  free(old);
  OK(ir);
  koi_set_context(c);
  koi_dptr(unsigned) d[9];
  for (int i = 0; i < 9; ++i) OK(koi_malloc(&d[i], 16));
  koi_result r = koi_launch(k_uni_nine, koi_dim3_make(1, 1, 1), d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7], d[8]);
  TEST_ASSERT_EQUAL_INT(KOI_ERROR_LIMIT_EXCEEDED, r);
  TEST_ASSERT_NOT_NULL_MESSAGE(strstr(koi_get_error_string(), "uses 9 distinct buffers; the device allows 8"),
                               koi_get_error_string());
  for (int i = 0; i < 9; ++i) OK(koi_free(d[i]));
  koi_set_context(shared);
  koi_context_destroy(c);
#endif
}

/* koi_workgroup_uniform_load: one invocation stores, all read it uniformly,
 * an early return on it, barriers after (koivg's kvg__coarse). */
typedef struct {
  unsigned base, step;
} UniPair;
__compute__ koi_workgroup_size(UWG, 1, 1)
void k_uni_wload(const unsigned *flags, unsigned *out) {
  __workgroup__ unsigned sh_failed;
  __workgroup__ unsigned sh_arr[4];
  __workgroup__ UniPair sh_pair;
  __workgroup__ unsigned w[UWG];
  const unsigned l = koi_local_index, t = koi_workgroup_id.x;
  if (l == 0u) {
    sh_failed = flags[t] & 1u;
    sh_arr[2] = t * 10u;
    sh_pair.base = t * 100u;
    sh_pair.step = 3u;
  }
  koi_workgroup_barrier();
  const unsigned failed = koi_workgroup_uniform_load(&sh_failed);
  if (failed != 0u) {
    if (l == 0u) out[t * UWG] = 0xdeadu;
    return;
  }
  const unsigned a = koi_workgroup_uniform_load(&sh_arr[2]);
  const UniPair p = koi_workgroup_uniform_load(&sh_pair);
  w[l] = a + p.base + l * p.step;
  koi_workgroup_barrier();
  out[t * UWG + l] = w[UWG - 1u - l];
}

void test_uniformity_workgroup_uniform_load(void) {
  enum { G = 4 };
  unsigned flags[G] = {0, 1, 0, 1}, out[G * UWG];
  koi_dptr(unsigned) df, dout;
  OK(koi_malloc(&df, sizeof flags));
  OK(koi_malloc(&dout, sizeof out));
  OK(koi_memcpy(df, flags, sizeof flags));
  OK(koi_memset(dout, 0, sizeof out));
  OK(koi_launch(k_uni_wload, koi_dim3_make(G, 1, 1), df, dout));
  OK(koi_memcpy(out, dout, sizeof out));
  for (unsigned t = 0; t < G; ++t)
    for (unsigned l = 0; l < UWG; ++l) {
      unsigned want = flags[t] ? (l == 0 ? 0xdeadu : 0u) : t * 10u + t * 100u + (UWG - 1u - l) * 3u;
      TEST_ASSERT_EQUAL_UINT(want, out[t * UWG + l]);
    }
  OK(koi_free(df));
  OK(koi_free(dout));
}
