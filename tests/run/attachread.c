/* Color attachment reads (koi_color_attachment_read): fragment shaders that
 * read their target at their pixel and write f(old), over several
 * overlapping draws (no draw covers a pixel twice). Metal on Apple GPUs and
 * Vulkan with VK_KHR_dynamic_rendering_local_read; elsewhere (WebGPU,
 * OpenGL ES 2.0, Vulkan without the extension) koi_limits.color_attachment_read
 * is 0 and such draws fail as unsupported. */
#include "koitest.h"
#include <string.h>

#define W 16
#define H 16

/* ------------------------------------------------------------- shaders */
typedef struct {
  koi_f32_4 pos __position__;
} ArVaryings;

/* The rectangle from (x0, y0) to (x1, y1), in pixels from the top left, as
 * two triangles (corners 0 1 2, 2 1 3). */
__vertex__ ArVaryings arvs_rect(float x0, float y0, float x1, float y1) {
  int i = (int)koi_vertex_index;
  int c = i == 0 ? 0 : i == 1 || i == 4 ? 1 : i == 2 || i == 3 ? 2 : 3;
  float x = c == 1 || c == 3 ? x1 : x0, y = c >= 2 ? y1 : y0;
  ArVaryings o;
  o.pos = koi_f32_4_make(x / (float)W * 2.0f - 1.0f, 1.0f - y / (float)H * 2.0f, 0.0f, 1.0f);
  return o;
}

/* (x, y, z, w) -> (2x + 1, y + 1, z, 1): after k draws from (0, 0, z, 0),
 * (2^k - 1, k, z, 1). The read is in a device function, as koivg's would
 * be. */
__device__ static koi_f32_4 ar_old(void) { return koi_color_attachment_read(0); }
__fragment__ koi_f32_4 arfs_step(ArVaryings in) {
  koi_f32_4 c = ar_old();
  return koi_f32_4_make(c.x * 2.0f + 1.0f, c.y + 1.0f, c.z, 1.0f);
}
/* An integer target: n -> 3n + 1. */
typedef struct {
  unsigned n;
} ArCount;
__fragment__ ArCount arfs_count(ArVaryings in) {
  ArCount o = {koi_color_attachment_read_u(0).x * 3u + 1u};
  return o;
}

/* ------------------------------------------------------------- helpers */
static int ar_supported(void) {
  koi_limits l;
  OK(koi_context_get_limits(NULL, &l));
  return l.color_attachment_read != 0;
}

/* The draws: the whole target, its left half, its top half, its middle;
 * pixel (x, y) is drawn ar_count(x, y) times. */
static const float ar_rects[4][4] = {{0, 0, W, H}, {0, 0, W / 2, H}, {0, 0, W, H / 2}, {4, 4, 12, 12}};
static int ar_count(int x, int y) { return 1 + (x < W / 2) + (y < H / 2) + (x >= 4 && x < 12 && y >= 4 && y < 12); }

/* ------------------------------------------------------------- tests */
/* The capability: never on WebGPU, OpenGL ES 2.0 or the CPU runtime; where
 * it's missing, a draw with such a shader is unsupported. */
void test_attachread_limits(void) {
  koi_backend b = koi_context_get_backend(NULL);
  int yes = ar_supported();
  koi_limits l;
  OK(koi_context_get_limits(NULL, &l));
  if (b == KOI_BACKEND_WEBGPU || b == KOI_BACKEND_GLES20 || b == KOI_BACKEND_GLES30 || b == KOI_BACKEND_CPU) CHECK(!yes);
  if (b == KOI_BACKEND_WEBGPU) CHECK(!l.color_attachment_read_ordered);
  if (l.color_attachment_read_ordered) CHECK(yes);
  if (yes) return;
  koi_texture *rt;
  OK(koi_texture_create(koi_texture_desc(.format = KOI_FORMAT_RGBA32_FLOAT, .width = W, .height = H), &rt));
  EXPECT(KOI_ERROR_UNSUPPORTED, koi_draw(arvs_rect, arfs_step, koi_draw_config(.color = {{rt}}, .vertex_count = 6),
                                         (0.0f, 0.0f, (float)W, (float)H), ()));
  koi_texture_destroy(rt);
}

/* Four overlapping draws, each reading what the earlier ones wrote; between
 * the second and third, a buffer command (which ends a render pass). */
void test_attachread_float(void) {
  if (!ar_supported()) TEST_IGNORE_MESSAGE("no color attachment reads on this context");
  koi_texture *rt;
  OK(koi_texture_create(koi_texture_desc(.format = KOI_FORMAT_RGBA32_FLOAT, .width = W, .height = H), &rt));
  koi_dptr(unsigned) buf;
  OK(koi_malloc(&buf, 64));
  for (int d = 0; d < 4; ++d) {
    if (d == 2) OK(koi_memset(buf, 0, 64));
    OK(koi_draw(arvs_rect, arfs_step,
                koi_draw_config(.color = {{rt, .clear = d == 0, .clear_color = {0, 0, 0.5, 0}}}, .vertex_count = 6),
                (ar_rects[d][0], ar_rects[d][1], ar_rects[d][2], ar_rects[d][3]), ()));
  }
  static float img[W * H * 4];
  OK(koi_texture_read(rt, 0, 0, img, 0));
  int bad = 0;
  for (int y = 0; y < H; ++y)
    for (int x = 0; x < W; ++x) {
      const float *p = img + (y * W + x) * 4;
      int k = ar_count(x, y);
      if (p[0] != (float)((1 << k) - 1) || p[1] != (float)k || p[2] != 0.5f || p[3] != 1.0f) {
        if (!bad++)
          printf("pixel (%d, %d) is (%g, %g, %g, %g), expected (%d, %d, 0.5, 1)\n", x, y, p[0], p[1], p[2], p[3],
                 (1 << k) - 1, k);
      }
    }
  TEST_ASSERT_EQUAL_INT(0, bad);
  koi_free(buf);
  koi_texture_destroy(rt);
}

/* The same on an integer target, without anything between the draws: on
 * Metal and Vulkan they share one render pass. */
void test_attachread_uint(void) {
  if (!ar_supported()) TEST_IGNORE_MESSAGE("no color attachment reads on this context");
  koi_texture *rt;
  OK(koi_texture_create(koi_texture_desc(.format = KOI_FORMAT_R32_UINT, .width = W, .height = H), &rt));
  for (int d = 0; d < 4; ++d)
    OK(koi_draw(arvs_rect, arfs_count, koi_draw_config(.color = {{rt, .clear = d == 0}}, .vertex_count = 6),
                (ar_rects[d][0], ar_rects[d][1], ar_rects[d][2], ar_rects[d][3]), ()));
  static unsigned img[W * H];
  OK(koi_texture_read(rt, 0, 0, img, 0));
  int bad = 0;
  for (int y = 0; y < H; ++y)
    for (int x = 0; x < W; ++x) {
      unsigned want = 0;
      for (int k = ar_count(x, y); k > 0; --k) want = want * 3u + 1u;
      if (img[y * W + x] != want && !bad++)
        printf("pixel (%d, %d) is %u, expected %u\n", x, y, img[y * W + x], want);
    }
  TEST_ASSERT_EQUAL_INT(0, bad);
  koi_texture_destroy(rt);
}
