/* The generic API's draws (M26): koi_draw with Koi's own state into
 * koi_texture targets, on whatever backend the context is (WebGPU, Vulkan,
 * Metal, OpenGL ES 2.0). The shaders keep to what GLSL ES 1.00 allows (no
 * bitwise operators, float varyings), so every backend runs every test. On
 * the CPU runtime draws are unsupported. */
#include "koitest.h"
#include <stdint.h>
#include <string.h>

#define W 16
#define H 16

/* ------------------------------------------------------------- shaders */
typedef struct {
  koi_f32_4 pos __position__;
  koi_f32_2 uv;
} GdVaryings;

/* A triangle covering the whole target, at depth z; uv (0, 0) at the top left. */
__vertex__ GdVaryings gdvs_full(float z) {
  int i = (int)koi_vertex_index;
  float x = i == 1 ? 2.0f : 0.0f, y = i == 2 ? 2.0f : 0.0f;
  GdVaryings o;
  o.pos = koi_f32_4_make(x * 2.0f - 1.0f, 1.0f - y * 2.0f, z, 1.0f);
  o.uv = koi_f32_2_make(x, y);
  return o;
}
__fragment__ koi_f32_4 gdfs_color(GdVaryings in, koi_f32_4 color) { return color; }
__fragment__ koi_f32_4 gdfs_tex(GdVaryings in, koi_texture2d t, koi_sampler s) { return koi_texture2d_sample(t, s, in.uv); }

/* Hardware attributes. */
typedef struct {
  koi_f32_2 pos;
} GdVertex;
__vertex__ koi_f32_4 gdvs_attr(__vertex__ const GdVertex *v) { return koi_f32_4_make(v->pos.x, v->pos.y, 0.0f, 1.0f); }
/* (A constant color: on lavapipe's Vulkan a fragment shader's by-value
 * arguments read as zero after some vertex shaders, this one included; see
 * the execution report, M26.) */
__fragment__ koi_f32_4 gdfs_yellow(koi_f32_4 pos) { return koi_f32_4_make(1.0f, 1.0f, 0.0f, 1.0f); }

/* ------------------------------------------------------------- helpers */
#define GD_ONLY()                                                                                     \
  do {                                                                                                \
    if (koi_context_get_backend(NULL) == KOI_BACKEND_CPU) TEST_IGNORE_MESSAGE("no draws on the CPU runtime"); \
  } while (0)

static int gd_near(int a, int b) { return a - b <= 3 && b - a <= 3; }
static void gd_expect(const unsigned char *img, int x, int y, int r, int g, int b, int a, int line) {
  const unsigned char *p = img + (y * W + x) * 4;
  if (!gd_near(p[0], r) || !gd_near(p[1], g) || !gd_near(p[2], b) || !gd_near(p[3], a)) {
    char m[160];
    snprintf(m, sizeof m, "pixel (%d, %d) is (%d, %d, %d, %d), expected (%d, %d, %d, %d)", x, y, p[0], p[1], p[2], p[3],
             r, g, b, a);
    UNITY_TEST_FAIL(line, m);
  }
}
#define GPX(img, x, y, r, g, b, a) gd_expect(img, x, y, r, g, b, a, __LINE__)

static koi_texture *gd_target(void) {
  koi_texture *t;
  OK(koi_texture_create(koi_texture_desc(.width = W, .height = H), &t));
  return t;
}
static void gd_read(koi_texture *t, unsigned char *img) { OK(koi_texture_read(t, 0, 0, img, 0)); }

/* ------------------------------------------------------------- tests */
/* A clear as the draw begins, and a full-screen triangle. */
void test_gdraw_basic(void) {
  if (koi_context_get_backend(NULL) == KOI_BACKEND_CPU) {
    EXPECT(KOI_ERROR_UNSUPPORTED, koi_draw(gdvs_full, gdfs_color, koi_draw_config(.vertex_count = 3), (0.5f),
                                           (koi_f32_4_make(1, 0, 0, 1))));
    TEST_IGNORE_MESSAGE("no draws on the CPU runtime");
  }
  koi_texture *rt = gd_target();
  unsigned char img[W * H * 4];
  OK(koi_draw(gdvs_full, gdfs_color,
              koi_draw_config(.color = {{rt, .clear = 1, .clear_color = {0, 0, 1, 1}}}, .vertex_count = 3), (0.5f),
              (koi_f32_4_make(1.0f, 0.5f, 0.0f, 1.0f))));
  gd_read(rt, img);
  GPX(img, 0, 0, 255, 128, 0, 255);
  GPX(img, 15, 15, 255, 128, 0, 255);
  /* a clear without a draw over all of it: a scissored draw */
  OK(koi_draw(gdvs_full, gdfs_color,
              koi_draw_config(.color = {{rt, .clear = 1, .clear_color = {0, 0, 1, 1}}}, .vertex_count = 3,
                              .scissor = {0, 0, 8, 16}),
              (0.5f), (koi_f32_4_make(0.0f, 1.0f, 0.0f, 1.0f))));
  gd_read(rt, img);
  GPX(img, 2, 5, 0, 255, 0, 255);
  GPX(img, 12, 5, 0, 0, 255, 255);
  /* a viewport: the right half */
  OK(koi_texture_clear(rt, NULL));
  OK(koi_draw(gdvs_full, gdfs_color, koi_draw_config(.color = {{rt}}, .vertex_count = 3, .viewport = {8, 0, 8, 16}),
              (0.5f), (koi_f32_4_make(1.0f, 1.0f, 1.0f, 1.0f))));
  gd_read(rt, img);
  GPX(img, 3, 3, 0, 0, 0, 0);
  GPX(img, 12, 3, 255, 255, 255, 255);
  /* a bad enum */
  EXPECT(KOI_ERROR_INVALID_VALUE, koi_draw(gdvs_full, gdfs_color,
                                           koi_draw_config(.color = {{rt}}, .vertex_count = 3, .primitive = 99),
                                           (0.5f), (koi_f32_4_make(1, 1, 1, 1))));
  koi_texture_destroy(rt);
}

/* Sampling a generic texture with generic samplers. */
void test_gdraw_sampling(void) {
  GD_ONLY();
  koi_texture *rt = gd_target(), *chk;
  unsigned char img[W * H * 4];
  OK(koi_texture_create(koi_texture_desc(.width = 2, .height = 2), &chk));
  unsigned char px[16] = {255, 0, 0, 255, 0, 255, 0, 255, 0, 0, 255, 255, 255, 255, 255, 255};
  OK(koi_texture_write(chk, 0, 0, px, 0));
  koi_sampler nearest, linear;
  OK(koi_sampler_create(NULL, &nearest));
  OK(koi_sampler_create(koi_sampler_desc(.min_filter = KOI_FILTER_LINEAR, .mag_filter = KOI_FILTER_LINEAR), &linear));
  OK(koi_draw(gdvs_full, gdfs_tex, koi_draw_config(.color = {{rt}}, .vertex_count = 3), (0.5f), (chk, nearest)));
  gd_read(rt, img);
  GPX(img, 1, 1, 255, 0, 0, 255);
  GPX(img, 14, 1, 0, 255, 0, 255);
  GPX(img, 1, 14, 0, 0, 255, 255);
  GPX(img, 14, 14, 255, 255, 255, 255);
  OK(koi_draw(gdvs_full, gdfs_tex, koi_draw_config(.color = {{rt}}, .vertex_count = 3), (0.5f), (chk, linear)));
  gd_read(rt, img);
  const unsigned char *c = img + ((H / 2) * W + W / 2) * 4; /* near the middle: a mix of all four */
  CHECK(c[0] > 60 && c[0] < 200 && c[1] > 60 && c[1] < 200 && c[2] > 60 && c[2] < 200);
  /* rendering into a texture, then sampling it */
  koi_texture *mid = gd_target();
  OK(koi_draw(gdvs_full, gdfs_color, koi_draw_config(.color = {{mid, .clear = 1}}, .vertex_count = 3), (0.5f),
              (koi_f32_4_make(0.0f, 0.0f, 1.0f, 1.0f))));
  OK(koi_draw(gdvs_full, gdfs_tex, koi_draw_config(.color = {{rt}}, .vertex_count = 3), (0.5f), (mid, nearest)));
  gd_read(rt, img);
  GPX(img, 7, 7, 0, 0, 255, 255);
  koi_sampler_destroy(nearest);
  koi_sampler_destroy(linear);
  koi_texture_destroy(mid);
  koi_texture_destroy(chk);
  koi_texture_destroy(rt);
}

/* The depth test (less by default) and read-only depth. */
void test_gdraw_depth(void) {
  GD_ONLY();
  koi_texture *rt = gd_target(), *ds;
  unsigned char img[W * H * 4];
  OK(koi_texture_create(koi_texture_desc(.format = KOI_FORMAT_DEPTH16_UNORM, .width = W, .height = H), &ds));
  OK(koi_draw(gdvs_full, gdfs_color,
              koi_draw_config(.color = {{rt, .clear = 1}}, .depth = {ds, .clear = 1, .clear_depth = 1.0},
                              .vertex_count = 3),
              (0.25f), (koi_f32_4_make(1, 0, 0, 1))));
  OK(koi_draw(gdvs_full, gdfs_color, koi_draw_config(.color = {{rt}}, .depth = {ds}, .vertex_count = 3), (0.75f),
              (koi_f32_4_make(0, 1, 0, 1))));
  gd_read(rt, img);
  GPX(img, 5, 5, 255, 0, 0, 255); /* the far triangle failed the test */
  OK(koi_draw(gdvs_full, gdfs_color,
              koi_draw_config(.color = {{rt}}, .depth = {ds}, .depth_compare = KOI_COMPARE_GREATER, .vertex_count = 3),
              (0.75f), (koi_f32_4_make(0, 1, 0, 1))));
  gd_read(rt, img);
  GPX(img, 5, 5, 0, 255, 0, 255);
  /* read-only: a nearer draw passes but leaves depth at 0.75 */
  OK(koi_draw(gdvs_full, gdfs_color, koi_draw_config(.color = {{rt}}, .depth = {ds, .read_only = 1}, .vertex_count = 3),
              (0.5f), (koi_f32_4_make(0, 0, 1, 1))));
  OK(koi_draw(gdvs_full, gdfs_color, koi_draw_config(.color = {{rt}}, .depth = {ds}, .vertex_count = 3), (0.6f),
              (koi_f32_4_make(1, 1, 1, 1))));
  gd_read(rt, img);
  GPX(img, 5, 5, 255, 255, 255, 255);
  /* depth only: writes depth 0.1, then nothing farther passes */
  OK(koi_draw_depth_only(gdvs_full, koi_draw_config(.depth = {ds}, .vertex_count = 3), (0.1f)));
  OK(koi_draw(gdvs_full, gdfs_color, koi_draw_config(.color = {{rt}}, .depth = {ds}, .vertex_count = 3), (0.2f),
              (koi_f32_4_make(0, 0, 0, 1))));
  gd_read(rt, img);
  GPX(img, 5, 5, 255, 255, 255, 255);
  koi_texture_destroy(ds);
  koi_texture_destroy(rt);
}

/* Blending and write masks. */
void test_gdraw_blend(void) {
  GD_ONLY();
  koi_texture *rt = gd_target();
  unsigned char img[W * H * 4];
  OK(koi_draw(gdvs_full, gdfs_color,
              koi_draw_config(.color = {{rt, .clear = 1, .clear_color = {0, 0, 1, 1}, .blend = &koi_blend_alpha}},
                              .vertex_count = 3),
              (0.5f), (koi_f32_4_make(1.0f, 0.0f, 0.0f, 0.5f))));
  gd_read(rt, img);
  GPX(img, 4, 4, 128, 0, 128, 255);
  /* the config's blend: additive */
  OK(koi_draw(gdvs_full, gdfs_color, koi_draw_config(.color = {{rt}}, .blend = &koi_blend_additive, .vertex_count = 3),
              (0.5f), (koi_f32_4_make(0.0f, 0.25f, 0.0f, 0.0f))));
  gd_read(rt, img);
  GPX(img, 4, 4, 128, 64, 128, 255);
  /* a custom blend: subtract */
  koi_blend sub = {{KOI_BLEND_OP_REVERSE_SUBTRACT, KOI_BLEND_ONE, KOI_BLEND_ONE}, {KOI_BLEND_OP_ADD, KOI_BLEND_ZERO, KOI_BLEND_ONE}};
  OK(koi_draw(gdvs_full, gdfs_color, koi_draw_config(.color = {{rt, .blend = &sub}}, .vertex_count = 3), (0.5f),
              (koi_f32_4_make(0.25f, 0.0f, 0.0f, 0.0f))));
  gd_read(rt, img);
  GPX(img, 4, 4, 64, 64, 128, 255);
  /* green only */
  OK(koi_draw(gdvs_full, gdfs_color, koi_draw_config(.color = {{rt, .write_mask = KOI_COLOR_WRITE_GREEN}}, .vertex_count = 3),
              (0.5f), (koi_f32_4_make(1.0f, 1.0f, 1.0f, 1.0f))));
  gd_read(rt, img);
  GPX(img, 4, 4, 64, 255, 128, 255);
  koi_texture_destroy(rt);
}

/* Indexed draws from hardware attributes, a triangle strip, culling. */
void test_gdraw_indexed(void) {
  GD_ONLY();
  koi_texture *rt = gd_target();
  unsigned char img[W * H * 4];
  /* a quad over the left half, as two triangles */
  GdVertex v[4] = {{{-1.0f, 1.0f}}, {{0.0f, 1.0f}}, {{-1.0f, -1.0f}}, {{0.0f, -1.0f}}};
  uint16_t ix[6] = {0, 2, 1, 1, 2, 3};
  koi_dptr(GdVertex) dv;
  koi_dptr(uint16_t) di;
  OK(koi_malloc(&dv, sizeof v));
  OK(koi_malloc(&di, sizeof ix));
  OK(koi_memcpy(dv, v, sizeof v));
  OK(koi_memcpy(di, ix, sizeof ix));
  OK(koi_draw(gdvs_attr, gdfs_yellow,
              koi_draw_config(.color = {{rt, .clear = 1}}, .indices = di, .index_format = KOI_INDEX_UINT16,
                              .index_count = 6),
              (dv), ()));
  gd_read(rt, img);
  GPX(img, 3, 8, 255, 255, 0, 255);
  GPX(img, 12, 8, 0, 0, 0, 0);
  /* the same quad as a strip, culled: its triangles are clockwise, so they are back faces (counter-clockwise is
   * front, as on WebGPU) and culling front faces keeps them */
  OK(koi_draw(gdvs_attr, gdfs_yellow,
              koi_draw_config(.color = {{rt, .clear = 1}}, .vertex_count = 4, .primitive = KOI_PRIMITIVE_TRIANGLE_STRIP,
                              .cull_mode = KOI_CULL_FRONT),
              (dv), ()));
  gd_read(rt, img);
  int culled_front = img[(8 * W + 3) * 4 + 1] == 0;
  OK(koi_draw(gdvs_attr, gdfs_yellow,
              koi_draw_config(.color = {{rt, .clear = 1}}, .vertex_count = 4, .primitive = KOI_PRIMITIVE_TRIANGLE_STRIP,
                              .cull_mode = KOI_CULL_BACK),
              (dv), ()));
  gd_read(rt, img);
  int culled_back = img[(8 * W + 3) * 4 + 1] == 0;
  CHECK(!culled_front && culled_back);
  OK(koi_free(dv));
  OK(koi_free(di));
  koi_texture_destroy(rt);
}

/* Indirect draws: packed records from device memory, one draw per record,
 * indexed and not; records with a zero count draw nothing. */
void test_gdraw_indirect(void) {
  GD_ONLY();
  koi_texture *rt = gd_target();
  unsigned char img[W * H * 4];
  /* two quads, the left and the right half, as triangle lists */
  GdVertex v[12] = {{{-1, 1}}, {{-1, -1}}, {{0, 1}}, {{0, 1}}, {{-1, -1}}, {{0, -1}},
                    {{0, 1}},  {{0, -1}},  {{1, 1}}, {{1, 1}}, {{0, -1}},  {{1, -1}}};
  uint16_t ix[12] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11};
  /* {vertex_count, instance_count, first_vertex, first_instance} */
  uint32_t dr[3][4] = {{6, 1, 0, 0}, {6, 0, 6, 0}, {6, 1, 6, 0}};
  /* {index_count, instance_count, first_index, base_vertex, first_instance} */
  uint32_t ir[3][5] = {{0, 1, 0, 0, 0}, {6, 1, 6, 0, 0}, {6, 1, 0, 0, 0}};
  koi_dptr(GdVertex) dv;
  koi_dptr(uint16_t) di;
  koi_dptr(uint32_t) dd, dx;
  OK(koi_malloc(&dv, sizeof v));
  OK(koi_malloc(&di, sizeof ix));
  OK(koi_malloc(&dd, sizeof dr));
  OK(koi_malloc(&dx, sizeof ir));
  OK(koi_memcpy(dv, v, sizeof v));
  OK(koi_memcpy(di, ix, sizeof ix));
  OK(koi_memcpy(dd, dr, sizeof dr));
  OK(koi_memcpy(dx, ir, sizeof ir));
  /* one record: the left half */
  OK(koi_draw(gdvs_attr, gdfs_yellow, koi_draw_config(.color = {{rt, .clear = 1}}, .indirect = dd), (dv), ()));
  gd_read(rt, img);
  GPX(img, 3, 8, 255, 255, 0, 255);
  GPX(img, 12, 8, 0, 0, 0, 0);
  /* the second record draws no instances, the third the right half */
  OK(koi_draw(gdvs_attr, gdfs_yellow, koi_draw_config(.color = {{rt, .clear = 1}}, .indirect = dd + 4, .draw_count = 2),
              (dv), ()));
  gd_read(rt, img);
  GPX(img, 3, 8, 0, 0, 0, 0);
  GPX(img, 12, 8, 255, 255, 0, 255);
  /* indexed: no indices, then both halves */
  OK(koi_draw(gdvs_attr, gdfs_yellow,
              koi_draw_config(.color = {{rt, .clear = 1}}, .indices = di, .index_format = KOI_INDEX_UINT16,
                              .indirect = dx, .draw_count = 3),
              (dv), ()));
  gd_read(rt, img);
  GPX(img, 3, 8, 255, 255, 0, 255);
  GPX(img, 12, 8, 255, 255, 0, 255);
  /* too few records */
  EXPECT(KOI_ERROR_INVALID_VALUE, koi_draw(gdvs_attr, gdfs_yellow,
                                           koi_draw_config(.color = {{rt}}, .indirect = dd + 4, .draw_count = 3),
                                           (dv), ()));
  if (koitest_gles20()) { /* no base_vertex on OpenGL ES 2.0 */
    uint32_t bv[5] = {6, 1, 0, 1, 0};
    OK(koi_memcpy(dx, bv, sizeof bv));
    EXPECT(KOI_ERROR_UNSUPPORTED, koi_draw(gdvs_attr, gdfs_yellow,
                                           koi_draw_config(.color = {{rt}}, .indices = di,
                                                           .index_format = KOI_INDEX_UINT16, .indirect = dx),
                                           (dv), ()));
  }
  OK(koi_free(dv));
  OK(koi_free(di));
  OK(koi_free(dd));
  OK(koi_free(dx));
  koi_texture_destroy(rt);
}

/* The stencil test, where the backend has a stencil format. */
void test_gdraw_stencil(void) {
  GD_ONLY();
  if (koi_format_supported(KOI_FORMAT_DEPTH24_PLUS_STENCIL8) != KOI_SUCCESS) TEST_IGNORE_MESSAGE("no depth24plus-stencil8");
  koi_texture *rt = gd_target(), *ds;
  unsigned char img[W * H * 4];
  OK(koi_texture_create(koi_texture_desc(.format = KOI_FORMAT_DEPTH24_PLUS_STENCIL8, .width = W, .height = H), &ds));
  /* stencil 1 in the left half */
  koi_stencil_face rep = {KOI_COMPARE_ALWAYS, KOI_STENCIL_KEEP, KOI_STENCIL_KEEP, KOI_STENCIL_REPLACE};
  OK(koi_draw(gdvs_full, gdfs_color,
              koi_draw_config(.color = {{rt, .clear = 1}}, .depth = {ds, .clear = 1, .clear_depth = 1.0, .clear_stencil = 0},
                              .depth_compare = KOI_COMPARE_ALWAYS, .stencil_test = 1, .stencil_front = rep,
                              .stencil_back = rep, .stencil_reference = 1, .scissor = {0, 0, 8, 16}, .vertex_count = 3),
              (0.5f), (koi_f32_4_make(0, 0, 1, 1))));
  /* then a full draw where it equals 1 */
  koi_stencil_face eq = {KOI_COMPARE_EQUAL, KOI_STENCIL_KEEP, KOI_STENCIL_KEEP, KOI_STENCIL_KEEP};
  OK(koi_draw(gdvs_full, gdfs_color,
              koi_draw_config(.color = {{rt}}, .depth = {ds}, .depth_compare = KOI_COMPARE_ALWAYS, .stencil_test = 1,
                              .stencil_front = eq, .stencil_back = eq, .stencil_reference = 1, .vertex_count = 3),
              (0.5f), (koi_f32_4_make(1, 0, 0, 1))));
  gd_read(rt, img);
  GPX(img, 3, 3, 255, 0, 0, 255);
  GPX(img, 12, 3, 0, 0, 0, 0);
  koi_texture_destroy(ds);
  koi_texture_destroy(rt);
}

/* Several targets (on OpenGL ES 2.0 with EXT_draw_buffers). */
typedef struct {
  koi_f32_4 a, b;
} GdTwo;
__fragment__ GdTwo gdfs_two(GdVaryings in, koi_f32_4 a) {
  GdTwo o;
  o.a = a;
  o.b = koi_f32_4_make(1.0f - a.x, 1.0f - a.y, 1.0f - a.z, 1.0f);
  return o;
}
void test_gdraw_targets(void) {
  GD_ONLY();
  koi_texture *t0 = gd_target(), *t1 = gd_target();
  unsigned char img[W * H * 4];
  koi_result r = koi_draw(gdvs_full, gdfs_two, koi_draw_config(.color = {{t0}, {t1}}, .vertex_count = 3), (0.5f),
                          (koi_f32_4_make(1.0f, 0.0f, 0.0f, 1.0f)));
  if (r == KOI_ERROR_UNSUPPORTED && koitest_gles20()) {
    koi_texture_destroy(t0);
    koi_texture_destroy(t1);
    TEST_IGNORE_MESSAGE("no EXT_draw_buffers");
  }
  OK(r);
  gd_read(t0, img);
  GPX(img, 4, 4, 255, 0, 0, 255);
  gd_read(t1, img);
  GPX(img, 4, 4, 0, 255, 255, 255);
  koi_texture_destroy(t0);
  koi_texture_destroy(t1);
}

/* Into textures the program made with WebGPU and wrapped with
 * koi_texture_from_koiw: their views are not koiw's, so the draw gives
 * their formats itself. */
void test_gdraw_wrapped(void) {
#ifdef KOI_WEBGPU
  if (koi_context_get_backend(NULL) != KOI_BACKEND_WEBGPU) TEST_IGNORE_MESSAGE("WebGPU only");
  WGPUDevice dev = koiw_context_get_device(koi_get_context());
  WGPUTextureDescriptor td = WGPU_TEXTURE_DESCRIPTOR_INIT;
  td.size = (WGPUExtent3D){W, H, 1};
  td.format = WGPUTextureFormat_RGBA8Unorm;
  td.usage = WGPUTextureUsage_RenderAttachment | WGPUTextureUsage_CopySrc | WGPUTextureUsage_CopyDst |
             WGPUTextureUsage_TextureBinding;
  WGPUTexture ct = wgpuDeviceCreateTexture(dev, &td);
  td.format = WGPUTextureFormat_Depth16Unorm;
  td.usage = WGPUTextureUsage_RenderAttachment;
  WGPUTexture dt = wgpuDeviceCreateTexture(dev, &td);
  koiw_texture cw = {ct, wgpuTextureCreateView(ct, NULL)}, dw = {dt, wgpuTextureCreateView(dt, NULL)};
  koi_texture *rt, *ds;
  OK(koi_texture_from_koiw(cw, &rt));
  OK(koi_texture_from_koiw(dw, &ds));
  unsigned char img[W * H * 4];
  OK(koi_draw(gdvs_full, gdfs_color,
              koi_draw_config(.color = {{rt, .clear = 1, .clear_color = {0, 0, 1, 1}}},
                              .depth = {ds, .clear = 1, .clear_depth = 1.0}, .vertex_count = 3, .scissor = {0, 0, 8, 16}),
              (0.25f), (koi_f32_4_make(1.0f, 0.5f, 0.0f, 1.0f))));
  /* farther: fails the depth test where the first draw was */
  OK(koi_draw(gdvs_full, gdfs_color, koi_draw_config(.color = {{rt}}, .depth = {ds}, .vertex_count = 3), (0.75f),
              (koi_f32_4_make(0.0f, 1.0f, 0.0f, 1.0f))));
  gd_read(rt, img);
  GPX(img, 2, 5, 255, 128, 0, 255);
  GPX(img, 12, 5, 0, 255, 0, 255);
  /* writes, and a depth clear by koi_texture_clear */
  memset(img, 7, sizeof img);
  OK(koi_texture_write(rt, 0, 0, img, 0));
  OK(koi_texture_clear(ds, &(koi_clear_value){.depth = 0.5}));
  OK(koi_draw(gdvs_full, gdfs_color, koi_draw_config(.color = {{rt}}, .depth = {ds}, .vertex_count = 3,
                                                     .scissor = {0, 0, 8, 16}),
              (0.75f), (koi_f32_4_make(1.0f, 1.0f, 1.0f, 1.0f))));
  gd_read(rt, img);
  GPX(img, 2, 5, 7, 7, 7, 7);
  /* a layer of an array texture: a view of it made for the draw */
  td.size = (WGPUExtent3D){W, H, 2};
  td.format = WGPUTextureFormat_RGBA8Unorm;
  td.usage = WGPUTextureUsage_RenderAttachment | WGPUTextureUsage_CopySrc | WGPUTextureUsage_CopyDst;
  WGPUTexture at = wgpuDeviceCreateTexture(dev, &td);
  WGPUTextureViewDescriptor avd = WGPU_TEXTURE_VIEW_DESCRIPTOR_INIT;
  avd.dimension = WGPUTextureViewDimension_2DArray;
  koiw_texture aw = {at, wgpuTextureCreateView(at, &avd)};
  koi_texture *arr;
  OK(koi_texture_from_koiw(aw, &arr));
  OK(koi_texture_clear(arr, NULL));
  OK(koi_draw(gdvs_full, gdfs_color, koi_draw_config(.color = {{arr, .layer = 1}}, .vertex_count = 3), (0.5f),
              (koi_f32_4_make(0.0f, 0.0f, 1.0f, 1.0f))));
  OK(koi_texture_read(arr, 0, 0, img, 0));
  GPX(img, 4, 4, 0, 0, 0, 0);
  OK(koi_texture_read(arr, 0, 1, img, 0));
  GPX(img, 4, 4, 0, 0, 255, 255);
  koi_texture_destroy(arr);
  koi_texture_destroy(ds);
  koi_texture_destroy(rt);
  wgpuTextureViewRelease(aw.view);
  wgpuTextureViewRelease(cw.view);
  wgpuTextureViewRelease(dw.view);
  wgpuTextureRelease(at);
  wgpuTextureRelease(ct);
  wgpuTextureRelease(dt);
#else
  TEST_IGNORE_MESSAGE("WebGPU only");
#endif
}

/* Swizzle functions in a fragment shader (M29): OpenGL ES 2.0's GLSL has
 * no vector select, so koi_with_* there goes through a helper. */
__fragment__ koi_f32_4 gdfs_swizzle(GdVaryings in, koi_f32_4 color) {
  koi_f32_4 c = koi_wzyx(color);                     /* (1, 0, 0.5, 1) */
  return koi_with_xz(c, koi_yx(koi_xy(color)));      /* (0.5, 0, 1, 1) */
}

void test_gdraw_swizzle(void) {
  if (koi_context_get_backend(NULL) == KOI_BACKEND_CPU) TEST_IGNORE_MESSAGE("no draws on the CPU runtime");
  koi_texture *rt = gd_target();
  unsigned char img[W * H * 4];
  OK(koi_draw(gdvs_full, gdfs_swizzle, koi_draw_config(.color = {{rt, .clear = 1}}, .vertex_count = 3), (0.5f),
              (koi_f32_4_make(1.0f, 0.5f, 0.0f, 1.0f))));
  gd_read(rt, img);
  GPX(img, 4, 4, 128, 0, 255, 255);
  koi_texture_destroy(rt);
}
