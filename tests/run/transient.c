/* Transient textures (KOI_TEXTURE_USAGE_TRANSIENT): render targets that
 * hold values only between the draws of one render pass, read back with
 * koi_color_attachment_read; every other use fails cleanly. */
#include "koitest.h"
#include <string.h>

#define W 16
#define H 16

/* ------------------------------------------------------------- shaders */
typedef struct {
  koi_f32_4 pos __position__;
} TrVaryings;

/* The rectangle from (x0, y0) to (x1, y1), in pixels from the top left. */
__vertex__ TrVaryings trvs_rect(float x0, float y0, float x1, float y1) {
  int i = (int)koi_vertex_index;
  int c = i == 0 ? 0 : i == 1 || i == 4 ? 1 : i == 2 || i == 3 ? 2 : 3;
  float x = c == 1 || c == 3 ? x1 : x0, y = c >= 2 ? y1 : y0;
  TrVaryings o;
  o.pos = koi_f32_4_make(x / (float)W * 2.0f - 1.0f, 1.0f - y / (float)H * 2.0f, 0.0f, 1.0f);
  return o;
}

/* Target 0 is kept, target 1 is transient. */
typedef struct {
  koi_f32_4 color, scratch;
} TrOut;
/* Adds (k, 1, 0, 0) to the scratch value, keeping the color. */
__fragment__ TrOut trfs_push(TrVaryings in, float k) {
  koi_f32_4 s = koi_color_attachment_read(1);
  TrOut o;
  o.color = koi_color_attachment_read(0);
  o.scratch = koi_f32_4_make(s.x + k, s.y + 1.0f, s.z, s.w);
  return o;
}
/* Writes the scratch value to the color target. */
__fragment__ TrOut trfs_resolve(TrVaryings in) {
  TrOut o;
  o.scratch = koi_color_attachment_read(1);
  o.color = o.scratch;
  return o;
}
/* Samples a texture (to pass a transient one). */
__fragment__ koi_f32_4 trfs_sample(TrVaryings in, koi_texture2d t) { return koi_texture2d_load(t, koi_i32_2_make(0, 0), 0); }
__compute__ koi_workgroup_size(1, 1, 1) void tr_load(koi_texture2d t, float *out) {
  out[0] = koi_texture2d_load(t, koi_i32_2_make(0, 0), 0).x;
}

/* ------------------------------------------------------------- tests */
static koi_texture *tr_make(void) {
  koi_texture *t;
  OK(koi_texture_create(koi_texture_desc(.format = KOI_FORMAT_RGBA32_FLOAT, .width = W, .height = H,
                                         .usage = KOI_TEXTURE_USAGE_RENDER_TARGET | KOI_TEXTURE_USAGE_TRANSIENT),
                        &t));
  return t;
}

/* Memoryless only where tile memory holds it: Metal on Apple GPUs, Vulkan
 * with lazily allocated memory. */
void test_transient_limits(void) {
  koi_limits l;
  OK(koi_context_get_limits(NULL, &l));
  koi_backend b = koi_context_get_backend(NULL);
  if (b == KOI_BACKEND_WEBGPU || b == KOI_BACKEND_GLES20 || b == KOI_BACKEND_GLES30 || b == KOI_BACKEND_CPU) CHECK(!l.transient_textures);
  if (b == KOI_BACKEND_METAL) CHECK(l.transient_textures == l.color_attachment_read);
}

/* Three draws push values into the transient target (cleared by the first),
 * and a fourth writes it to the kept target: all in one pass. */
void test_transient_scratch(void) {
  koi_limits l;
  OK(koi_context_get_limits(NULL, &l));
  if (!l.color_attachment_read) TEST_IGNORE_MESSAGE("no color attachment reads on this context");
  koi_texture *rt, *tr = tr_make();
  OK(koi_texture_create(koi_texture_desc(.format = KOI_FORMAT_RGBA32_FLOAT, .width = W, .height = H), &rt));
  static const float rects[3][4] = {{0, 0, W, H}, {0, 0, W / 2, H}, {4, 4, 12, 12}};
  for (int d = 0; d < 3; ++d)
    OK(koi_draw(trvs_rect, trfs_push,
                koi_draw_config(.color = {{rt, .clear = d == 0, .clear_color = {9, 9, 9, 9}},
                                          {tr, .clear = d == 0, .clear_color = {0, 0, 0.5, 1}}},
                                .vertex_count = 6),
                (rects[d][0], rects[d][1], rects[d][2], rects[d][3]), ((float)(1 << d))));
  OK(koi_draw(trvs_rect, trfs_resolve, koi_draw_config(.color = {{rt}, {tr}}, .vertex_count = 6),
              (0.0f, 0.0f, (float)W, (float)H), ()));
  static float img[W * H * 4];
  OK(koi_texture_read(rt, 0, 0, img, 0));
  int bad = 0;
  for (int y = 0; y < H; ++y)
    for (int x = 0; x < W; ++x) {
      const float *p = img + (y * W + x) * 4;
      int in1 = x < W / 2, in2 = x >= 4 && x < 12 && y >= 4 && y < 12;
      float k = 1.0f + (in1 ? 2.0f : 0.0f) + (in2 ? 4.0f : 0.0f), n = 1.0f + in1 + in2;
      if ((p[0] != k || p[1] != n || p[2] != 0.5f || p[3] != 1.0f) && !bad++)
        printf("pixel (%d, %d) is (%g, %g, %g, %g), expected (%g, %g, 0.5, 1)\n", x, y, p[0], p[1], p[2], p[3], k, n);
    }
  TEST_ASSERT_EQUAL_INT(0, bad);
  koi_texture_destroy(tr);
  koi_texture_destroy(rt);
}

/* Everything but drawing fails: bad usages at creation, copies, clears,
 * kernel and shader parameters, resolves. */
void test_transient_forbidden(void) {
  koi_texture *t = NULL;
  static const unsigned bad_usage[] = {
      KOI_TEXTURE_USAGE_TRANSIENT,
      KOI_TEXTURE_USAGE_TRANSIENT | KOI_TEXTURE_USAGE_RENDER_TARGET | KOI_TEXTURE_USAGE_SAMPLED,
      KOI_TEXTURE_USAGE_TRANSIENT | KOI_TEXTURE_USAGE_RENDER_TARGET | KOI_TEXTURE_USAGE_STORAGE};
  for (unsigned i = 0; i < sizeof bad_usage / sizeof *bad_usage; ++i) {
    EXPECT(KOI_ERROR_INVALID_VALUE,
           koi_texture_create(koi_texture_desc(.format = KOI_FORMAT_RGBA8_UNORM, .width = 4, .height = 4,
                                               .usage = bad_usage[i]),
                              &t));
    CHECK(t == NULL);
  }
  EXPECT(KOI_ERROR_INVALID_VALUE,
         koi_texture_create(koi_texture_desc(.format = KOI_FORMAT_RGBA8_UNORM, .width = 4, .height = 4, .mip_levels = 2,
                                             .usage = KOI_TEXTURE_USAGE_TRANSIENT | KOI_TEXTURE_USAGE_RENDER_TARGET),
                            &t));
  t = tr_make();
  static float px[W * H * 4];
  EXPECT(KOI_ERROR_INVALID_VALUE, koi_texture_read(t, 0, 0, px, 0));
  EXPECT(KOI_ERROR_INVALID_VALUE, koi_texture_write(t, 0, 0, px, 0));
  EXPECT(KOI_ERROR_INVALID_VALUE, koi_texture_clear(t, NULL));
  koi_dptr(float) out;
  OK(koi_malloc(&out, 16));
  EXPECT(KOI_ERROR_INVALID_VALUE, koi_launch(tr_load, koi_dim3_make(1, 1, 1), t, out));
  koi_backend b = koi_context_get_backend(NULL);
  if (b != KOI_BACKEND_CPU) {
    koi_texture *rt;
    OK(koi_texture_create(koi_texture_desc(.format = KOI_FORMAT_RGBA8_UNORM, .width = W, .height = H), &rt));
    EXPECT(KOI_ERROR_INVALID_VALUE, koi_draw(trvs_rect, trfs_sample, koi_draw_config(.color = {{rt}}, .vertex_count = 6),
                                             (0.0f, 0.0f, (float)W, (float)H), (t)));
    koi_texture_destroy(rt);
  }
  koi_free(out);
  koi_texture_destroy(t);
}
