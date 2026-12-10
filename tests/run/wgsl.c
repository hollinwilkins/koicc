/* Inline WGSL (M14): cw_wgsl statements in kernels, device functions and
 * shaders, .wgsl file bodies (tests/run/wgsl/), and parameters bound with
 * cw_binding, alone and mixed with runtime-bound ones. On a CPU context the
 * C alternatives run, and kernels whose body is only WGSL report
 * CW_ERROR_UNSUPPORTED. */
#include "cwtest.h"
#include <string.h>

typedef struct {
  float a;
  unsigned b;
} Pair;

/* A device function with an inline statement and a C alternative. */
__device__ static unsigned bits(unsigned x) {
  unsigned r = 0;
#ifdef __CW_DEVICE__
  cw_wgsl("$r = countOneBits($x); // $$ is a literal dollar");
#else
  r = (unsigned)__builtin_popcount(x);
#endif
  return r;
}

__device__ static float twice(float v) { return 2.0f * v; }

/* Locals, a type, a device function and a built-in from WGSL. */
__compute__ cw_workgroup_size(64, 1, 1)
void k_inline(unsigned *out, Pair *pairs, unsigned n) {
  unsigned i = cw_global_id.x;
  if (i >= n) return;
  Pair p = {0.0f, 0u};
#ifdef __CW_DEVICE__
  cw_wgsl("let q = $Pair($twice(f32($i)),\n"
          "               $cw_global_id.x * 3u);\n"
          "$p = q;");
#else
  p.a = twice((float)i);
  p.b = i * 3u;
#endif
  pairs[i] = p;
  out[i] = bits(i);
}

/* No C alternative: fails on a CPU context. */
__compute__ cw_workgroup_size(1, 1, 1)
void k_device_only(int *out) {
  int v = 0;
  cw_wgsl("$v = 41 + 1;");
  out[0] = v;
}

/* Bound and runtime-bound parameters together (groups 2 and 3 are free). */
__compute__ cw_workgroup_size(64, 1, 1)
void k_bound(const float *in, cw_binding(2, 0) float *out, cw_binding(2, 1) float scale,
             cw_binding(3, 5) const Pair *pp, unsigned n) {
  unsigned i = cw_global_id.x;
  if (i >= n) return;
  out[i] = in[i] * scale + pp[1].a;
#ifdef __CW_DEVICE__
  cw_wgsl("$out[$i] += f32($pp[1].m_b); // struct fields are m_<name>");
#else
  out[i] += (float)pp[1].b;
#endif
}

/* .wgsl file bodies: without a C body, and with one for CPU contexts. */
cw_wgsl_file("wgsl/saxpy.wgsl") __compute__ cw_workgroup_size(64, 1, 1)
void k_file(cw_binding(0, 0) const float *x, cw_binding(0, 1) float *y, cw_binding(0, 2) float a,
            cw_binding(0, 3) unsigned n);

cw_wgsl_file("wgsl/fill.wgsl") __compute__ cw_workgroup_size(64, 1, 1)
void k_fill(cw_binding(1, 0) int *out, cw_binding(1, 1) int v) {
  out[cw_global_id.x] = v; /* CPU contexts */
}

/* A bound storage texture written from WGSL, next to a runtime-bound value. */
__compute__ cw_workgroup_size(8, 8, 1)
void k_tex(float v, cw_binding(1, 0) __texture_format__(rgba8unorm) cw_storage_texture2d out) {
  cw_uint3 g = cw_global_id;
  (void)g, (void)v; /* used only in WGSL */
  cw_wgsl("textureStore($out, vec2<i32>($g.xy), vec4<f32>($v, f32($g.x) / 7.0, 0.0, 1.0));");
}

/* Shaders: a vertex shader from a file and a fragment shader with an inline
 * statement, each binding all its parameters, in groups 0 and 1. */
typedef struct {
  cw_float4 pos __position__;
  cw_float2 uv;
} VsOut;

cw_wgsl_file("wgsl/quad.wgsl") __vertex__ VsOut vs_file(cw_binding(0, 0) const cw_float2 *corners);

__fragment__ cw_float4 fs_bound(VsOut in, cw_binding(1, 0) cw_float4 tint, cw_binding(1, 1) const float *gain) {
  cw_float4 c = tint;
  float g = gain[0];
  (void)g;
  cw_wgsl("$c = vec4<f32>($c.xyz * $g, $c.w);");
  (void)in;
  return c;
}

/* A C vertex shader bound in group 2, which a runtime-bound fragment shader
 * also uses. */
__vertex__ VsOut vs_g2(cw_binding(2, 0) const cw_float2 *corners) {
  cw_float2 c = corners[cw_vertex_index];
  VsOut o;
  o.pos = cw_float4_make(c.x, c.y, 0.0f, 1.0f);
  o.uv = c;
  return o;
}
__fragment__ cw_float4 fs_plain(VsOut in) {
  (void)in;
  return cw_float4_make(0, 1, 0, 1);
}
__fragment__ cw_float4 fs_auto(VsOut in, const float *g) {
  (void)in;
  return cw_float4_make(g[0], 0, 0, 1);
}

static int on_host(void) { return cw_context_get_device(cw_get_context()) == NULL; }

void test_wgsl_inline(void) {
  enum { N = 100 };
  unsigned *dout, out[N];
  Pair *dp, p[N];
  OK(cw_malloc((void **)&dout, sizeof out));
  OK(cw_malloc((void **)&dp, sizeof p));
  OK(cw_launch(k_inline, cw_dim3_make(2, 1, 1), dout, dp, (unsigned)N));
  OK(cw_memcpy(out, dout, sizeof out));
  OK(cw_memcpy(p, dp, sizeof p));
  for (unsigned i = 0; i < N; ++i) {
    TEST_ASSERT_EQUAL_UINT((unsigned)__builtin_popcount(i), out[i]);
    TEST_ASSERT_EQUAL_FLOAT(2.0f * (float)i, p[i].a);
    TEST_ASSERT_EQUAL_UINT(3 * i, p[i].b);
  }
  OK(cw_free(dout));
  OK(cw_free(dp));
}

void test_wgsl_device_only(void) {
  int *d, r = 0;
  OK(cw_malloc((void **)&d, sizeof r));
  if (on_host()) {
    EXPECT(CW_ERROR_UNSUPPORTED, cw_launch(k_device_only, cw_dim3_make(1, 1, 1), d));
    CHECK(strstr(cw_get_error_string(), "cw_wgsl at") && strstr(cw_get_error_string(), "wgsl.c:"));
  } else {
    OK(cw_launch(k_device_only, cw_dim3_make(1, 1, 1), d));
    OK(cw_memcpy(&r, d, sizeof r));
    TEST_ASSERT_EQUAL_INT(42, r);
  }
  OK(cw_free(d));
}

void test_wgsl_bound(void) {
  enum { N = 70, OFF = 64 }; /* out is bound from element 64: byte 256 */
  float in[N], out[N];
  Pair pp[2] = {{0.0f, 0u}, {0.5f, 2u}};
  float *din, *dout;
  Pair *dpp;
  for (int i = 0; i < N; ++i) in[i] = (float)i;
  OK(cw_malloc((void **)&din, sizeof in));
  OK(cw_malloc((void **)&dout, (OFF + N) * sizeof(float)));
  OK(cw_malloc((void **)&dpp, sizeof pp));
  OK(cw_memcpy(din, in, sizeof in));
  OK(cw_memcpy(dpp, pp, sizeof pp));
  OK(cw_launch(k_bound, cw_dim3_make(2, 1, 1), din, dout + OFF, 3.0f, dpp, (unsigned)N));
  OK(cw_memcpy(out, dout + OFF, sizeof out));
  for (int i = 0; i < N; ++i) TEST_ASSERT_EQUAL_FLOAT(3.0f * (float)i + 2.5f, out[i]);
  /* A bound pointer must be aligned to minStorageBufferOffsetAlignment. */
  EXPECT(CW_ERROR_INVALID_VALUE, cw_launch(k_bound, cw_dim3_make(1, 1, 1), din, dout + 1, 1.0f, dpp, 1u));
  CHECK(strstr(cw_get_error_string(), "'out' has cw_binding"));
  OK(cw_free(din));
  OK(cw_free(dout));
  OK(cw_free(dpp));
}

void test_wgsl_file(void) {
  enum { N = 100 };
  float x[N], y[N];
  int f[64];
  float *dx, *dy;
  int *df;
  for (int i = 0; i < N; ++i) x[i] = (float)i, y[i] = 1.0f;
  OK(cw_malloc((void **)&dx, sizeof x));
  OK(cw_malloc((void **)&dy, sizeof y));
  OK(cw_malloc((void **)&df, sizeof f));
  OK(cw_memcpy(dx, x, sizeof x));
  OK(cw_memcpy(dy, y, sizeof y));
  if (on_host()) {
    EXPECT(CW_ERROR_UNSUPPORTED, cw_launch(k_file, cw_dim3_make(2, 1, 1), dx, dy, 2.0f, (unsigned)N));
    CHECK(strstr(cw_get_error_string(), "no C body"));
  } else {
    OK(cw_launch(k_file, cw_dim3_make(2, 1, 1), dx, dy, 2.0f, (unsigned)N));
    OK(cw_memcpy(y, dy, sizeof y));
    for (int i = 0; i < N; ++i) TEST_ASSERT_EQUAL_FLOAT(2.0f * (float)i + 1.0f, y[i]);
  }
  OK(cw_launch(k_fill, cw_dim3_make(1, 1, 1), df, 21));
  OK(cw_memcpy(f, df, sizeof f));
  for (int i = 0; i < 64; ++i) TEST_ASSERT_EQUAL_INT(on_host() ? 21 : 42, f[i]);
  OK(cw_free(dx));
  OK(cw_free(dy));
  OK(cw_free(df));
}

void test_wgsl_texture(void) {
  if (on_host()) TEST_IGNORE_MESSAGE("no textures on a CPU context");
  cw_texture t;
  unsigned char img[8 * 8 * 4];
  OK(cw_texture_create(&(cw_texture_desc){.width = 8, .height = 8, .format = WGPUTextureFormat_RGBA8Unorm}, &t));
  OK(cw_launch(k_tex, cw_dim3_make(1, 1, 1), 1.0f, t));
  OK(cw_memcpy_from_texture(img, t, NULL, 0, 0));
  TEST_ASSERT_EQUAL_UINT8(255, img[0]);
  TEST_ASSERT_EQUAL_UINT8(0, img[1]);
  TEST_ASSERT_EQUAL_UINT8(255, img[(7 * 8 + 7) * 4 + 1]);
  OK(cw_texture_destroy(t));
}

void test_wgsl_shaders(void) {
  if (on_host()) TEST_IGNORE_MESSAGE("no graphics on a CPU context");
  cw_float2 tri[3] = {{-1, -1}, {3, -1}, {-1, 3}};
  float gain = 0.5f;
  cw_float2 *dtri;
  float *dgain;
  OK(cw_malloc((void **)&dtri, sizeof tri));
  OK(cw_malloc((void **)&dgain, sizeof gain));
  OK(cw_memcpy(dtri, tri, sizeof tri));
  OK(cw_memcpy(dgain, &gain, sizeof gain));
  cw_texture rt;
  unsigned char img[8 * 8 * 4];
  OK(cw_texture_create(&(cw_texture_desc){.width = 8, .height = 8, .format = WGPUTextureFormat_RGBA8Unorm}, &rt));
  cw_render_pass *pass;
  OK(cw_render_pass_begin(&(cw_render_pass_desc){.color = {{.texture = rt}}}, &pass));
  OK(cw_draw(pass, vs_file, fs_bound, cw_draw_config(.vertex_count = 3), (dtri),
             (cw_float4_make(1.0f, 0.5f, 0.25f, 1.0f), dgain)));
  OK(cw_render_pass_end(pass));
  OK(cw_memcpy_from_texture(img, rt, NULL, 0, 0));
  TEST_ASSERT_UINT8_WITHIN(1, 128, img[0]);
  TEST_ASSERT_UINT8_WITHIN(1, 64, img[1]);
  TEST_ASSERT_UINT8_WITHIN(1, 32, img[2]);
  TEST_ASSERT_EQUAL_UINT8(255, img[3]);

  /* A C shader bound in group 2: fine with a fragment shader binding nothing,
   * rejected with one whose buffers the runtime binds in group 2. */
  OK(cw_render_pass_begin(&(cw_render_pass_desc){.color = {{.texture = rt}}}, &pass));
  OK(cw_draw(pass, vs_g2, fs_plain, cw_draw_config(.vertex_count = 3), (dtri), ()));
  EXPECT(CW_ERROR_INVALID_VALUE, cw_draw(pass, vs_g2, fs_auto, cw_draw_config(.vertex_count = 3), (dtri), (dgain)));
  CHECK(strstr(cw_get_error_string(), "both use bind group 2"));
  OK(cw_render_pass_end(pass));
  OK(cw_memcpy_from_texture(img, rt, NULL, 0, 0));
  TEST_ASSERT_EQUAL_UINT8(0, img[0]);
  TEST_ASSERT_EQUAL_UINT8(255, img[1]);
  OK(cw_texture_destroy(rt));
  OK(cw_free(dtri));
  OK(cw_free(dgain));
}
