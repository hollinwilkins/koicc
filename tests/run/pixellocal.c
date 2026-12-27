/* Pixel-local storage (__pixel_local__): a per-pixel struct fragment
 * shaders read and write, kept across the draws of one render pass. Metal
 * on Apple GPUs and Vulkan with VK_KHR_dynamic_rendering_local_read;
 * elsewhere koi_limits.pixel_local is 0 and such draws fail as
 * unsupported. */
#include "koitest.h"
#include <string.h>

#define W 16
#define H 16

/* ------------------------------------------------------------- shaders */
typedef struct {
  koi_f32_4 pos __position__;
} PlVaryings;

/* The rectangle from (x0, y0) to (x1, y1), in pixels from the top left. */
__vertex__ PlVaryings plvs_rect(float x0, float y0, float x1, float y1) {
  int i = (int)koi_vertex_index;
  int c = i == 0 ? 0 : i == 1 || i == 4 ? 1 : i == 2 || i == 3 ? 2 : 3;
  float x = c == 1 || c == 3 ? x1 : x0, y = c >= 2 ? y1 : y0;
  PlVaryings o;
  o.pos = koi_f32_4_make(x / (float)W * 2.0f - 1.0f, 1.0f - y / (float)H * 2.0f, 0.0f, 1.0f);
  return o;
}

/* A stack of packed halves, its depth and a running sum: 56 bytes. */
#define PL_MAX 6
typedef struct {
  koi_float16x4 stack[PL_MAX];
  unsigned depth;
  float sum;
} PlState;

__fragment__ void plfs_init(PlVaryings in, __pixel_local__ PlState *s) {
  s->depth = 0;
  s->sum = 0.0f;
}
/* (in a device function, as koivg's would be) */
__device__ static void pl_push(PlState *s, float v) {
  if (s->depth < PL_MAX) s->stack[s->depth] = koi_float16x4_pack(koi_f32_4_make(v, v * 2.0f, v + 0.5f, (float)s->depth));
  s->depth++;
  s->sum += v;
}
/* A hook point with a buffer slot, reached (not bound): its words aren't
 * written, so its draws stay in the pass, the storage with them. */
__hook__ koi_hook_buffers(params) float pl_hook(float v, int i) { return v; }
__fragment__ void plfs_push(PlVaryings in, __pixel_local__ PlState *s, float v) { pl_push(s, v > 100.0f ? pl_hook(v, 0) : v); }
/* (depth, sum + the target's x, sum of (i + 1) * v_i, sum of the stored
 * indices), popping the stack. */
__fragment__ koi_f32_4 plfs_resolve(PlVaryings in, __pixel_local__ PlState *s) {
  float z = 0.0f, w = 0.0f;
  unsigned n = s->depth;
  while (s->depth > 0) {
    s->depth--;
    koi_f32_4 e = koi_float16x4_unpack(s->stack[s->depth]);
    z += e.x * (float)(s->depth + 1);
    w += e.w;
  }
  return koi_f32_4_make((float)n, s->sum + koi_color_attachment_read(0).x, z, w);
}
/* A plain fill (no pixel-local storage). */
__fragment__ koi_f32_4 plfs_fill(PlVaryings in, float v) { return koi_f32_4_make(v, v, v, v); }

/* Too large for any device: 128 bytes. */
typedef struct {
  koi_f32_4 v[8];
} PlBig;
__fragment__ void plfs_big(PlVaryings in, __pixel_local__ PlBig *s) { s->v[0] = koi_f32_4_make(1, 1, 1, 1); }

/* ------------------------------------------------------------- helpers */
static int pl_supported(void) {
  koi_limits l;
  OK(koi_context_get_limits(NULL, &l));
  return l.pixel_local != 0;
}
static const float pl_rects[3][4] = {{0, 0, W, H}, {0, 0, W / 2, H}, {4, 4, 12, 12}};
static int pl_in(int d, int x, int y) {
  return x >= pl_rects[d][0] && x < pl_rects[d][2] && y >= pl_rects[d][1] && y < pl_rects[d][3];
}
#define PL_RECT(d) (pl_rects[d][0], pl_rects[d][1], pl_rects[d][2], pl_rects[d][3])
#define PL_ALL (0.0f, 0.0f, (float)W, (float)H)

/* Init over everything, pushes of 1, 2, 3 over the three rectangles, then
 * a resolve into rt (cleared to x = 100 by the init draw). */
static void pl_sequence(koi_texture *rt, float base) {
  OK(koi_draw(plvs_rect, plfs_init,
              koi_draw_config(.color = {{rt, .clear = 1, .clear_color = {100, 0, 0, 0}}}, .vertex_count = 6), PL_ALL,
              (KOI_PIXEL_LOCAL)));
  for (int d = 0; d < 3; ++d)
    OK(koi_draw(plvs_rect, plfs_push, koi_draw_config(.color = {{rt}}, .vertex_count = 6), PL_RECT(d),
                (KOI_PIXEL_LOCAL, base + (float)d)));
}
static int pl_check(koi_texture *rt, float base) {
  static koi_f16 half[W * H * 4];
  static float img[W * H * 4];
  OK(koi_texture_read(rt, 0, 0, half, 0)); /* (rgba16float: room in Metal's tile memory) */
  for (int i = 0; i < W * H * 4; ++i) img[i] = koi_f16_to_f32(half[i]);
  int bad = 0;
  for (int y = 0; y < H; ++y)
    for (int x = 0; x < W; ++x) {
      float n = 0, sum = 100, z = 0, w = 0;
      for (int d = 0; d < 3; ++d)
        if (pl_in(d, x, y)) {
          float v = base + (float)d;
          z += v * (n + 1);
          w += n;
          sum += v;
          n += 1;
        }
      const float *p = img + (y * W + x) * 4;
      if ((p[0] != n || p[1] != sum || p[2] != z || p[3] != w) && !bad++)
        printf("pixel (%d, %d) is (%g, %g, %g, %g), expected (%g, %g, %g, %g)\n", x, y, p[0], p[1], p[2], p[3], n, sum,
               z, w);
    }
  return bad;
}

/* ------------------------------------------------------------- tests */
/* The capability: never on WebGPU, OpenGL ES 2.0 or the CPU runtime; where
 * missing, drawing such a shader is unsupported. */
void test_pixellocal_limits(void) {
  koi_backend b = koi_context_get_backend(NULL);
  koi_limits l;
  OK(koi_context_get_limits(NULL, &l));
  if (b == KOI_BACKEND_WEBGPU || b == KOI_BACKEND_GLES20 || b == KOI_BACKEND_GLES30 || b == KOI_BACKEND_CPU) {
    CHECK(!l.pixel_local);
    CHECK(!l.max_pixel_local_bytes);
  }
  if (l.pixel_local) CHECK(l.max_pixel_local_bytes >= sizeof(PlState) && l.color_attachment_read);
  if (b == KOI_BACKEND_CPU) return;
  koi_texture *rt;
  OK(koi_texture_create(koi_texture_desc(.format = KOI_FORMAT_RGBA16_FLOAT, .width = W, .height = H), &rt));
  if (!l.pixel_local)
    EXPECT(KOI_ERROR_UNSUPPORTED, koi_draw(plvs_rect, plfs_init, koi_draw_config(.color = {{rt}}, .vertex_count = 6),
                                           PL_ALL, (KOI_PIXEL_LOCAL)));
  /* Metal: the struct and the targets share 64 bytes of tile memory per
   * sample (56 + 16 doesn't fit) */
  if (b == KOI_BACKEND_METAL && l.pixel_local) {
    koi_texture *wide;
    OK(koi_texture_create(koi_texture_desc(.format = KOI_FORMAT_RGBA32_FLOAT, .width = W, .height = H), &wide));
    EXPECT(KOI_ERROR_UNSUPPORTED, koi_draw(plvs_rect, plfs_init, koi_draw_config(.color = {{wide}}, .vertex_count = 6),
                                           PL_ALL, (KOI_PIXEL_LOCAL)));
    koi_texture_destroy(wide);
  }
  /* larger than any device allows */
  EXPECT(KOI_ERROR_UNSUPPORTED, koi_draw(plvs_rect, plfs_big, koi_draw_config(.color = {{rt}}, .vertex_count = 6),
                                         PL_ALL, (KOI_PIXEL_LOCAL)));
  koi_texture_destroy(rt);
}

/* Draws pushing values (dynamic indexing into packed halves, through a
 * device function), then one resolving the stack into the target, reading
 * the target too: one pass. */
void test_pixellocal_stack(void) {
  if (!pl_supported()) TEST_IGNORE_MESSAGE("no pixel-local storage on this context");
  koi_texture *rt;
  OK(koi_texture_create(koi_texture_desc(.format = KOI_FORMAT_RGBA16_FLOAT, .width = W, .height = H), &rt));
  pl_sequence(rt, 1.0f);
  OK(koi_draw(plvs_rect, plfs_resolve, koi_draw_config(.color = {{rt}}, .vertex_count = 6), PL_ALL, (KOI_PIXEL_LOCAL)));
  TEST_ASSERT_EQUAL_INT(0, pl_check(rt, 1.0f));
  koi_texture_destroy(rt);
}

/* A change of targets, or a draw without pixel-local storage, ends the
 * pass: the storage is undefined after it, so each sequence starts over
 * with its init draw; sequences on two targets interleave. */
void test_pixellocal_passes(void) {
  if (!pl_supported()) TEST_IGNORE_MESSAGE("no pixel-local storage on this context");
  koi_texture *a, *b, *c;
  OK(koi_texture_create(koi_texture_desc(.format = KOI_FORMAT_RGBA16_FLOAT, .width = W, .height = H), &a));
  OK(koi_texture_create(koi_texture_desc(.format = KOI_FORMAT_RGBA16_FLOAT, .width = W * 2, .height = H * 2), &b));
  OK(koi_texture_create(koi_texture_desc(.format = KOI_FORMAT_RGBA16_FLOAT, .width = W, .height = H), &c));
  pl_sequence(a, 1.0f);
  /* other targets (larger: the Vulkan attachments grow) */
  OK(koi_draw(plvs_rect, plfs_fill, koi_draw_config(.color = {{b}}, .vertex_count = 6), PL_ALL, (7.0f)));
  pl_sequence(b, 5.0f);
  OK(koi_draw(plvs_rect, plfs_resolve, koi_draw_config(.color = {{b}}, .vertex_count = 6), PL_ALL, (KOI_PIXEL_LOCAL)));
  pl_sequence(a, 2.0f);
  OK(koi_draw(plvs_rect, plfs_resolve, koi_draw_config(.color = {{a}}, .vertex_count = 6), PL_ALL, (KOI_PIXEL_LOCAL)));
  /* a draw without pixel-local storage to the same target ends the pass too */
  pl_sequence(c, 4.0f);
  OK(koi_draw(plvs_rect, plfs_fill, koi_draw_config(.color = {{c}}, .vertex_count = 6), (15.0f, 15.0f, 16.0f, 16.0f),
              (9.0f)));
  pl_sequence(c, 3.0f);
  OK(koi_draw(plvs_rect, plfs_resolve, koi_draw_config(.color = {{c}}, .vertex_count = 6), PL_ALL, (KOI_PIXEL_LOCAL)));
  TEST_ASSERT_EQUAL_INT(0, pl_check(a, 2.0f));
  TEST_ASSERT_EQUAL_INT(0, pl_check(c, 3.0f));
  koi_texture_destroy(a);
  koi_texture_destroy(b);
  koi_texture_destroy(c);
}
