/* Inline WGSL (M14): koiw_wgsl statements in kernels, device functions and
 * shaders, pointers indexed from inline WGSL, and .wgsl file bodies
 * (tests/run/wgsl/) with parameters bound by koiw_binding. On a CPU context the
 * C alternatives run, and kernels whose body is only WGSL report
 * KOI_ERROR_UNSUPPORTED. */
#include "koitest.h"
#include <string.h>

typedef struct {
  float a;
  unsigned b;
} Pair;

/* A device function with an inline statement and a C alternative. */
__device__ static unsigned bits(unsigned x) {
  unsigned r = 0;
#ifdef __KOI_DEVICE__
  koiw_wgsl("$r = countOneBits($x); // $$ is a literal dollar");
#else
  r = (unsigned)__builtin_popcount(x);
#endif
  return r;
}

__device__ static float twice(float v) { return 2.0f * v; }

/* Locals, a type, a device function and a built-in from WGSL. */
__compute__ koi_workgroup_size(64, 1, 1)
void k_inline(unsigned *out, Pair *pairs, unsigned n) {
  unsigned i = koi_global_id.x;
  if (i >= n) return;
  Pair p = {0.0f, 0u};
#ifdef __KOI_DEVICE__
  koiw_wgsl("let q = $Pair($twice(f32($i)),\n"
          "               $koi_global_id.x * 3u);\n"
          "$p = q;");
#else
  p.a = twice((float)i);
  p.b = i * 3u;
#endif
  pairs[i] = p;
  out[i] = bits(i);
}

/* No C alternative: fails on a CPU context. */
__compute__ koi_workgroup_size(1, 1, 1)
void k_device_only(int *out) {
  int v = 0;
  koiw_wgsl("$v = 41 + 1;");
  out[0] = v;
}

/* Pointer parameters read and written from inline WGSL, at an offset. */
__compute__ koi_workgroup_size(64, 1, 1)
void k_ptr(const float *in, float *out, float scale, const Pair *pp, unsigned n) {
  unsigned i = koi_global_id.x;
  if (i >= n) return;
#ifdef __KOI_DEVICE__
  koiw_wgsl("$out[$i] = $in[$i] * $scale + $pp[1].a + f32($pp[1].b); // C field names");
#else
  out[i] = in[i] * scale + pp[1].a + (float)pp[1].b;
#endif
}

/* .wgsl file bodies: without a C body, and with one for CPU contexts. */
koiw_wgsl_file("wgsl/saxpy.wgsl") __compute__ koi_workgroup_size(64, 1, 1)
void k_file(koiw_binding(0, 0) const float *x, koiw_binding(0, 1) float *y, koiw_binding(0, 2) float a,
            koiw_binding(0, 3) unsigned n);

koiw_wgsl_file("wgsl/fill.wgsl") __compute__ koi_workgroup_size(64, 1, 1)
void k_fill(koiw_binding(1, 0) int *out, koiw_binding(1, 1) int v) {
  out[koi_global_id.x] = v; /* CPU contexts */
}

/* A storage texture written from inline WGSL. */
__compute__ koi_workgroup_size(8, 8, 1)
void k_tex(float v, __texture_format__(rgba8unorm) koiw_storage_texture2d out) {
  koi_u32_3 g = koi_global_id;
  (void)g, (void)v; /* used only in WGSL */
  koiw_wgsl("textureStore($out, vec2<i32>($g.xy), vec4<f32>($v, f32($g.x) / 7.0, 0.0, 1.0));");
}

/* Shaders: a vertex shader from a file, bound in group 0, and a C fragment
 * shader with an inline statement, which the runtime binds (groups 2-3). */
typedef struct {
  koi_f32_4 pos __position__;
  koi_f32_2 uv;
} VsOut;

koiw_wgsl_file("wgsl/quad.wgsl") __vertex__ VsOut vs_file(koiw_binding(0, 0) const koi_f32_2 *corners);

__fragment__ koi_f32_4 fs_inline(VsOut in, koi_f32_4 tint, const float *gain) {
  koi_f32_4 c = tint;
  (void)gain;
  koiw_wgsl("$c = vec4<f32>($c.xyz * $gain[0], $c.w);");
  (void)in;
  return c;
}

/* The same file bound in group 2, which a runtime-bound fragment shader also
 * uses. */
koiw_wgsl_file("wgsl/quad.wgsl") __vertex__ VsOut vs_g2(koiw_binding(2, 0) const koi_f32_2 *corners);
__fragment__ koi_f32_4 fs_plain(VsOut in) {
  (void)in;
  return koi_f32_4_make(0, 1, 0, 1);
}
__fragment__ koi_f32_4 fs_auto(VsOut in, const float *g) {
  (void)in;
  return koi_f32_4_make(g[0], 0, 0, 1);
}

static int on_host(void) { return koitest_cpu(); }

void test_wgsl_inline(void) {
  if (koitest_vulkan() || koitest_metal() || koitest_d3d12() || koitest_d3d11()) TEST_IGNORE_MESSAGE("koiw_wgsl is WebGPU-only (tests/vulkan checks the error)");
  enum { N = 100 };
  unsigned out[N]; koi_dptr(unsigned) dout;
  Pair p[N]; koi_dptr(Pair) dp;
  OK(koi_malloc(&dout, sizeof out));
  OK(koi_malloc(&dp, sizeof p));
  OK(koi_launch(k_inline, koi_dim3_make(2, 1, 1), dout, dp, (unsigned)N));
  OK(koi_memcpy(out, dout, sizeof out));
  OK(koi_memcpy(p, dp, sizeof p));
  for (unsigned i = 0; i < N; ++i) {
    TEST_ASSERT_EQUAL_UINT((unsigned)__builtin_popcount(i), out[i]);
    TEST_ASSERT_EQUAL_FLOAT(2.0f * (float)i, p[i].a);
    TEST_ASSERT_EQUAL_UINT(3 * i, p[i].b);
  }
  OK(koi_free(dout));
  OK(koi_free(dp));
}

void test_wgsl_device_only(void) {
  if (koitest_vulkan() || koitest_metal() || koitest_d3d12() || koitest_d3d11()) TEST_IGNORE_MESSAGE("koiw_wgsl is WebGPU-only (tests/vulkan checks the error)");
  int r = 0; koi_dptr(int) d;
  OK(koi_malloc(&d, sizeof r));
  if (on_host()) {
    EXPECT(KOI_ERROR_UNSUPPORTED, koi_launch(k_device_only, koi_dim3_make(1, 1, 1), d));
    CHECK(strstr(koi_get_error_string(), "koiw_wgsl or koiv_glsl at") && strstr(koi_get_error_string(), "wgsl.c:"));
  } else {
    OK(koi_launch(k_device_only, koi_dim3_make(1, 1, 1), d));
    OK(koi_memcpy(&r, d, sizeof r));
    TEST_ASSERT_EQUAL_INT(42, r);
  }
  OK(koi_free(d));
}

void test_wgsl_pointers(void) {
  if (koitest_vulkan() || koitest_metal() || koitest_d3d12() || koitest_d3d11()) TEST_IGNORE_MESSAGE("koiw_wgsl is WebGPU-only (tests/vulkan checks the error)");
  enum { N = 70, OFF = 64 }; /* out starts at element 64 */
  float in[N], out[N];
  Pair pp[2] = {{0.0f, 0u}, {0.5f, 2u}};
  koi_dptr(float) din, dout;
  koi_dptr(Pair) dpp;
  for (int i = 0; i < N; ++i) in[i] = (float)i;
  OK(koi_malloc(&din, sizeof in));
  OK(koi_malloc(&dout, (OFF + N) * sizeof(float)));
  OK(koi_malloc(&dpp, sizeof pp));
  OK(koi_memcpy(din, in, sizeof in));
  OK(koi_memcpy(dpp, pp, sizeof pp));
  OK(koi_launch(k_ptr, koi_dim3_make(2, 1, 1), din, dout + OFF, 3.0f, dpp, (unsigned)N));
  OK(koi_memcpy(out, dout + OFF, sizeof out));
  for (int i = 0; i < N; ++i) TEST_ASSERT_EQUAL_FLOAT(3.0f * (float)i + 2.5f, out[i]);
  OK(koi_free(din));
  OK(koi_free(dout));
  OK(koi_free(dpp));
}

void test_wgsl_file(void) {
  if (koitest_vulkan() || koitest_metal() || koitest_d3d12() || koitest_d3d11()) TEST_IGNORE_MESSAGE("koiw_wgsl is WebGPU-only (tests/vulkan checks the error)");
  enum { N = 100 };
  float x[N], y[N];
  int f[64];
  koi_dptr(float) dx, dy;
  koi_dptr(int) df;
  for (int i = 0; i < N; ++i) x[i] = (float)i, y[i] = 1.0f;
  OK(koi_malloc(&dx, sizeof x));
  OK(koi_malloc(&dy, sizeof y));
  OK(koi_malloc(&df, sizeof f));
  OK(koi_memcpy(dx, x, sizeof x));
  OK(koi_memcpy(dy, y, sizeof y));
  if (on_host()) {
    EXPECT(KOI_ERROR_UNSUPPORTED, koi_launch(k_file, koi_dim3_make(2, 1, 1), dx, dy, 2.0f, (unsigned)N));
    CHECK(strstr(koi_get_error_string(), "no C body"));
  } else {
    OK(koi_launch(k_file, koi_dim3_make(2, 1, 1), dx, dy, 2.0f, (unsigned)N));
    OK(koi_memcpy(y, dy, sizeof y));
    /* A bound pointer must be aligned to minStorageBufferOffsetAlignment. */
    EXPECT(KOI_ERROR_INVALID_VALUE, koi_launch(k_file, koi_dim3_make(1, 1, 1), dx + 1, dy, 1.0f, 1u));
    CHECK(strstr(koi_get_error_string(), "'x' has koiw_binding"));
    for (int i = 0; i < N; ++i) TEST_ASSERT_EQUAL_FLOAT(2.0f * (float)i + 1.0f, y[i]);
  }
  OK(koi_launch(k_fill, koi_dim3_make(1, 1, 1), df, 21));
  OK(koi_memcpy(f, df, sizeof f));
  for (int i = 0; i < 64; ++i) TEST_ASSERT_EQUAL_INT(on_host() ? 21 : 42, f[i]);
  OK(koi_free(dx));
  OK(koi_free(dy));
  OK(koi_free(df));
}

void test_wgsl_texture(void) {
  if (koitest_vulkan() || koitest_metal() || koitest_d3d12() || koitest_d3d11()) TEST_IGNORE_MESSAGE("koiw_wgsl is WebGPU-only (tests/vulkan checks the error)");
  if (on_host()) TEST_IGNORE_MESSAGE("no textures on a CPU context");
  koiw_texture t;
  unsigned char img[8 * 8 * 4];
  OK(koiw_texture_create(&(koiw_texture_desc){.width = 8, .height = 8, .format = WGPUTextureFormat_RGBA8Unorm}, &t));
  OK(koi_launch(k_tex, koi_dim3_make(1, 1, 1), 1.0f, t.view));
  OK(koiw_texture_read(img, t, NULL, 0, 0));
  TEST_ASSERT_EQUAL_UINT8(255, img[0]);
  TEST_ASSERT_EQUAL_UINT8(0, img[1]);
  TEST_ASSERT_EQUAL_UINT8(255, img[(7 * 8 + 7) * 4 + 1]);
  OK(koiw_texture_destroy(t));
}

void test_wgsl_shaders(void) {
  if (koitest_vulkan() || koitest_metal() || koitest_d3d12() || koitest_d3d11()) TEST_IGNORE_MESSAGE("koiw_wgsl is WebGPU-only (tests/vulkan checks the error)");
  if (on_host()) TEST_IGNORE_MESSAGE("no graphics on a CPU context");
  koi_f32_2 tri[3] = {{-1, -1}, {3, -1}, {-1, 3}};
  float gain = 0.5f;
  koi_dptr(koi_f32_2) dtri;
  koi_dptr(float) dgain;
  OK(koi_malloc(&dtri, sizeof tri));
  OK(koi_malloc(&dgain, sizeof gain));
  OK(koi_memcpy(dtri, tri, sizeof tri));
  OK(koi_memcpy(dgain, &gain, sizeof gain));
  koiw_texture rt;
  unsigned char img[8 * 8 * 4];
  OK(koiw_texture_create(&(koiw_texture_desc){.width = 8, .height = 8, .format = WGPUTextureFormat_RGBA8Unorm}, &rt));
  OK(koiw_texture_clear(rt.view, (WGPUColor){0, 0, 0, 0}));
  OK(koiw_draw(vs_file, fs_inline, koiw_draw_config(.color = {{.view = rt.view}}, .vertex_count = 3), (dtri),
             (koi_f32_4_make(1.0f, 0.5f, 0.25f, 1.0f), dgain)));
  OK(koiw_texture_read(img, rt, NULL, 0, 0));
  TEST_ASSERT_UINT8_WITHIN(1, 128, img[0]);
  TEST_ASSERT_UINT8_WITHIN(1, 64, img[1]);
  TEST_ASSERT_UINT8_WITHIN(1, 32, img[2]);
  TEST_ASSERT_EQUAL_UINT8(255, img[3]);

  /* A shader bound in group 2: fine with a fragment shader binding nothing,
   * rejected with one whose buffers the runtime binds in group 2. */
  OK(koiw_texture_clear(rt.view, (WGPUColor){0, 0, 0, 0}));
  OK(koiw_draw(vs_g2, fs_plain, koiw_draw_config(.color = {{.view = rt.view}}, .vertex_count = 3), (dtri), ()));
  EXPECT(KOI_ERROR_INVALID_VALUE, koiw_draw(vs_g2, fs_auto, koiw_draw_config(.color = {{.view = rt.view}}, .vertex_count = 3), (dtri), (dgain)));
  CHECK(strstr(koi_get_error_string(), "both use bind group 2"));
  OK(koiw_texture_read(img, rt, NULL, 0, 0));
  TEST_ASSERT_EQUAL_UINT8(0, img[0]);
  TEST_ASSERT_EQUAL_UINT8(255, img[1]);
  OK(koiw_texture_destroy(rt));
  OK(koi_free(dtri));
  OK(koi_free(dgain));
}
