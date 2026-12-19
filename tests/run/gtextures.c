/* The generic API's textures and samplers (M26): koi_texture and
 * koi_sampler objects on whatever backend the context is, written, read,
 * cleared, and passed to generic kernels as koi_texture2d and friends.
 * Kernels with textures need a GPU backend (WebGPU, Vulkan, Metal); on
 * OpenGL ES 2.0 kernels run on the CPU, so only the objects are checked
 * (glesgraphics.c samples them in draws), and on the CPU runtime textures
 * are unsupported. */
#include "koitest.h"
#include <stdint.h>
#include <string.h>

#define W 16
#define H 16

/* ------------------------------------------------------------- kernels */
__compute__ koi_workgroup_size(8, 8, 1) void gt_fill(__texture_format__(rgba8unorm) koi_storage_texture2d t) {
  koi_u32_3 g = koi_global_id;
  koi_storage_texture2d_store(t, koi_i32_2_make((int)g.x, (int)g.y),
                              koi_f32_4_make((float)g.x / 15.0f, (float)g.y / 15.0f, 0.0f, 1.0f));
}
__compute__ koi_workgroup_size(1, 1, 1) void gt_load(koi_texture2d t, int x, int y, float *out) {
  koi_f32_4 v = koi_texture2d_load(t, koi_i32_2_make(x, y), 0);
  out[0] = v.x, out[1] = v.y, out[2] = v.z, out[3] = v.w;
}
__compute__ koi_workgroup_size(1, 1, 1) void gt_load_u(koi_utexture2d t, unsigned *out) {
  out[0] = koi_utexture2d_load(t, koi_i32_2_make(3, 2), 0).x;
}
__compute__ koi_workgroup_size(1, 1, 1) void gt_sample(koi_texture2d t, koi_sampler s, float *out) {
  out[0] = koi_texture2d_sample_level(t, s, koi_f32_2_make(0.5f, 0.5f), 0.0f).x;
}

__compute__ koi_workgroup_size(1, 1, 1) void gt_load_array(koi_texture2d_array t, int x, int y, int layer, float *out) {
  koi_f32_4 v = koi_texture2d_array_load(t, koi_i32_2_make(x, y), layer, 0);
  out[0] = v.x, out[1] = v.y, out[2] = v.z, out[3] = v.w;
}
/* A full-target triangle whose fragments copy one layer of an array
 * (constant layers: on lavapipe a fragment shader's by-value arguments
 * can read as zero, see gdraw.c). */
typedef struct {
  koi_f32_4 pos __position__;
} GtVaryings;
__vertex__ GtVaryings gtvs_full(void) {
  int i = (int)koi_vertex_index;
  float x = i == 1 ? 2.0f : 0.0f, y = i == 2 ? 2.0f : 0.0f;
  GtVaryings o;
  o.pos = koi_f32_4_make(x * 2.0f - 1.0f, 1.0f - y * 2.0f, 0.5f, 1.0f);
  return o;
}
__fragment__ koi_f32_4 gtfs_layer0(GtVaryings in, koi_texture2d_array t) {
  return koi_texture2d_array_load(t, koi_i32_2_make((int)koi_frag_coord.x, (int)koi_frag_coord.y), 0, 0);
}
__fragment__ koi_f32_4 gtfs_layer1(GtVaryings in, koi_texture2d_array t) {
  return koi_texture2d_array_load(t, koi_i32_2_make((int)koi_frag_coord.x, (int)koi_frag_coord.y), 1, 0);
}

/* ------------------------------------------------------------- helpers */
static int gt_kernels(void) { return koitest_webgpu() || koitest_vulkan() || koitest_metal(); }
static int gt_none(void) { return koi_context_get_backend(NULL) == KOI_BACKEND_CPU; }
#define GT_ONLY()                                                                         \
  do {                                                                                    \
    if (gt_none()) {                                                                      \
      koi_texture *t_ = NULL;                                                             \
      EXPECT(KOI_ERROR_UNSUPPORTED, koi_texture_create(koi_texture_desc(.width = 4), &t_)); \
      TEST_IGNORE_MESSAGE("no textures on the CPU runtime");                              \
    }                                                                                     \
  } while (0)

/* Reads one texel of an rgba8unorm texture through a kernel. */
static void gt_texel(koi_texture *t, int x, int y, float out[4]) {
  koi_dptr(float) d;
  OK(koi_malloc(&d, 4 * sizeof(float)));
  OK(koi_launch(gt_load, koi_dim3_make(1, 1, 1), t, x, y, d));
  OK(koi_memcpy(out, d, 4 * sizeof(float)));
  OK(koi_free(d));
}

/* ------------------------------------------------------------- tests */
void test_gtextures_formats(void) {
  TEST_ASSERT_EQUAL_STRING("rgba8unorm", koi_format_name(KOI_FORMAT_RGBA8_UNORM));
  TEST_ASSERT_EQUAL_STRING("depth24plus-stencil8", koi_format_name(KOI_FORMAT_DEPTH24_PLUS_STENCIL8));
  CHECK(koi_format_name(KOI_FORMAT_COUNT) == NULL);
  TEST_ASSERT_EQUAL_UINT(4, koi_format_size(KOI_FORMAT_RGBA8_UNORM));
  TEST_ASSERT_EQUAL_UINT(16, koi_format_size(KOI_FORMAT_RGBA32_FLOAT));
  TEST_ASSERT_EQUAL_UINT(2, koi_format_size(KOI_FORMAT_R16_FLOAT));
  for (int f = 0; f < KOI_FORMAT_COUNT; ++f) CHECK(koi_format_name((koi_format)f) != NULL);
  GT_ONLY();
  OK(koi_format_supported(KOI_FORMAT_RGBA8_UNORM));
  EXPECT(KOI_ERROR_INVALID_VALUE, koi_format_supported((koi_format)999));
}

/* Host writes and reads, with mip levels and padded rows. */
void test_gtextures_roundtrip(void) {
  GT_ONLY();
  int gles = koitest_gles20();
  koi_texture *t;
  OK(koi_texture_create(koi_texture_desc(.width = W, .height = H, .mip_levels = gles ? 1 : 2), &t));
  koi_texture_desc d = koi_texture_get_desc(t);
  TEST_ASSERT_EQUAL_UINT(W, d.width);
  TEST_ASSERT_EQUAL_UINT(1, d.depth_or_layers);
  TEST_ASSERT_EQUAL_UINT(1, d.sample_count);
  unsigned char up[W * H * 4], back[W * H * 4];
  for (int i = 0; i < W * H * 4; ++i) up[i] = (unsigned char)(i * 7 + 3);
  OK(koi_texture_write(t, 0, 0, up, 0));
  memset(back, 0, sizeof back);
  OK(koi_texture_read(t, 0, 0, back, 0));
  TEST_ASSERT_EQUAL_MEMORY(up, back, sizeof up);
  /* rows 80 bytes apart */
  unsigned char padded[H * 80], pback[H * 80];
  memset(padded, 0xee, sizeof padded);
  for (int y = 0; y < H; ++y)
    for (int x = 0; x < W * 4; ++x) padded[y * 80 + x] = (unsigned char)(x + y);
  OK(koi_texture_write(t, 0, 0, padded, 80));
  memset(pback, 0xee, sizeof pback);
  OK(koi_texture_read(t, 0, 0, pback, 80));
  TEST_ASSERT_EQUAL_MEMORY(padded, pback, sizeof padded);
  if (!gles) { /* level 1 */
    unsigned char l1[8 * 8 * 4], l1b[8 * 8 * 4];
    for (int i = 0; i < 8 * 8 * 4; ++i) l1[i] = (unsigned char)(255 - i);
    OK(koi_texture_write(t, 1, 0, l1, 0));
    OK(koi_texture_read(t, 1, 0, l1b, 0));
    TEST_ASSERT_EQUAL_MEMORY(l1, l1b, sizeof l1);
  }
  EXPECT(KOI_ERROR_INVALID_VALUE, koi_texture_write(t, 5, 0, up, 0));
  EXPECT(KOI_ERROR_INVALID_VALUE, koi_texture_write(t, 0, 1, up, 0));
  koi_texture_destroy(t);
  EXPECT(KOI_ERROR_INVALID_VALUE, koi_texture_write(t, 0, 0, up, 0)); /* destroyed */
}

/* Part of a level: koi_texture_write_extent and koi_texture_read_extent. */
void test_gtextures_extent(void) {
  GT_ONLY();
  int gles = koitest_gles20();
  koi_texture *t;
  OK(koi_texture_create(koi_texture_desc(.width = W, .height = H, .mip_levels = gles ? 1 : 2), &t));
  unsigned char img[W * H * 4], back[W * H * 4];
  for (int i = 0; i < W * H * 4; ++i) img[i] = (unsigned char)(i * 5 + 1);
  OK(koi_texture_write(t, 0, 0, img, 0));
  /* a 5x3 tile at (4, 6), tightly packed */
  unsigned char tile[3 * 5 * 4];
  for (int i = 0; i < (int)sizeof tile; ++i) tile[i] = (unsigned char)(200 + i);
  OK(koi_texture_write_extent(t, 0, 0, koi_texture_extent(.x = 4, .y = 6, .width = 5, .height = 3), tile, 0));
  for (int y = 0; y < 3; ++y) memcpy(img + ((6 + y) * W + 4) * 4, tile + y * 5 * 4, 5 * 4);
  OK(koi_texture_read(t, 0, 0, back, 0));
  TEST_ASSERT_EQUAL_MEMORY(img, back, sizeof img);
  /* read it back with rows 32 bytes apart */
  unsigned char padded[3 * 32];
  memset(padded, 0xee, sizeof padded);
  OK(koi_texture_read_extent(t, 0, 0, koi_texture_extent(.x = 4, .y = 6, .width = 5, .height = 3), padded, 32));
  for (int y = 0; y < 3; ++y) {
    TEST_ASSERT_EQUAL_MEMORY(tile + y * 5 * 4, padded + y * 32, 5 * 4);
    TEST_ASSERT_EQUAL_UINT8(0xee, padded[y * 32 + 20]);
  }
  /* zero width and height reach the edge: the last row's last 4 texels */
  unsigned char edge[4 * 4];
  for (int i = 0; i < (int)sizeof edge; ++i) edge[i] = (unsigned char)(17 * i);
  OK(koi_texture_write_extent(t, 0, 0, koi_texture_extent(.x = W - 4, .y = H - 1), edge, 0));
  memcpy(img + ((H - 1) * W + W - 4) * 4, edge, sizeof edge);
  memset(back, 0, sizeof back);
  OK(koi_texture_read_extent(t, 0, 0, NULL, back, 0)); /* NULL: the whole level */
  TEST_ASSERT_EQUAL_MEMORY(img, back, sizeof img);
  if (!gles) { /* level 1 (8x8) */
    unsigned char l1[2 * 2 * 4], l1b[2 * 2 * 4];
    for (int i = 0; i < (int)sizeof l1; ++i) l1[i] = (unsigned char)(90 + i);
    OK(koi_texture_write_extent(t, 1, 0, koi_texture_extent(.x = 6, .y = 6, .width = 2, .height = 2), l1, 0));
    OK(koi_texture_read_extent(t, 1, 0, koi_texture_extent(.x = 6, .y = 6, .width = 2, .height = 2), l1b, 0));
    TEST_ASSERT_EQUAL_MEMORY(l1, l1b, sizeof l1);
    EXPECT(KOI_ERROR_INVALID_VALUE,
           koi_texture_write_extent(t, 1, 0, koi_texture_extent(.x = 7, .width = 2, .height = 1), l1, 0));
  }
  EXPECT(KOI_ERROR_INVALID_VALUE, koi_texture_write_extent(t, 0, 0, koi_texture_extent(.x = W), tile, 0));
  EXPECT(KOI_ERROR_INVALID_VALUE, koi_texture_write_extent(t, 0, 0, koi_texture_extent(.width = W + 1), tile, 0));
  EXPECT(KOI_ERROR_INVALID_VALUE, koi_texture_write_extent(t, 0, 0, koi_texture_extent(.z = 1), tile, 0)); /* 2D */
  koi_texture_destroy(t);

  /* slices of a 3D texture (WebGPU's) */
  if (koitest_webgpu()) {
    koi_texture *v;
    OK(koi_texture_create(koi_texture_desc(.dimension = KOI_TEXTURE_3D, .width = 4, .height = 4, .depth_or_layers = 4),
                          &v));
    unsigned char box[2 * 2 * 2 * 4], boxb[2 * 2 * 2 * 4];
    for (int i = 0; i < (int)sizeof box; ++i) box[i] = (unsigned char)(3 * i + 9);
    const koi_texture_extent *e = koi_texture_extent(.x = 1, .y = 2, .z = 1, .width = 2, .height = 2, .depth = 2);
    OK(koi_texture_write_extent(v, 0, 0, e, box, 0));
    memset(boxb, 0, sizeof boxb);
    OK(koi_texture_read_extent(v, 0, 0, e, boxb, 0));
    TEST_ASSERT_EQUAL_MEMORY(box, boxb, sizeof box);
    koi_texture_destroy(v);
  }
}

/* Kernels write storage textures and load sampled ones. */
void test_gtextures_kernels(void) {
  GT_ONLY();
  if (!gt_kernels()) TEST_IGNORE_MESSAGE("kernels run on the CPU here");
  koi_texture *t;
  OK(koi_texture_create(koi_texture_desc(.width = W, .height = H), &t));
  OK(koi_launch(gt_fill, koi_dim3_make(2, 2, 1), t));
  float px[4];
  gt_texel(t, 15, 3, px);
  TEST_ASSERT_FLOAT_WITHIN(1e-2f, 1.0f, px[0]);
  TEST_ASSERT_FLOAT_WITHIN(1e-2f, 0.2f, px[1]);
  TEST_ASSERT_FLOAT_WITHIN(1e-2f, 1.0f, px[3]);
  unsigned char img[W * H * 4];
  OK(koi_texture_read(t, 0, 0, img, 0));
  TEST_ASSERT_UINT8_WITHIN(1, 255, img[(3 * W + 15) * 4]);
  TEST_ASSERT_UINT8_WITHIN(1, 51, img[(3 * W + 15) * 4 + 1]);
  koi_texture_destroy(t);

  /* an integer format, written from the host */
  koi_texture *u;
  OK(koi_texture_create(koi_texture_desc(.format = KOI_FORMAT_R32_UINT, .width = 4, .height = 4,
                                         .usage = KOI_TEXTURE_USAGE_SAMPLED), &u));
  uint32_t v[16];
  for (int i = 0; i < 16; ++i) v[i] = 1000u + (uint32_t)i;
  OK(koi_texture_write(u, 0, 0, v, 0));
  koi_dptr(unsigned) d;
  OK(koi_malloc(&d, sizeof(unsigned)));
  OK(koi_launch(gt_load_u, koi_dim3_make(1, 1, 1), u, d));
  unsigned got = 0;
  OK(koi_memcpy(&got, d, sizeof got));
  TEST_ASSERT_EQUAL_UINT(1000u + 2 * 4 + 3, got);
  OK(koi_free(d));
  koi_texture_destroy(u);
}

/* Distinct texels for layer l: (x * 16, y * 16, x + y + 64 l, 255). */
static void gt_pattern(unsigned char *p, int l) {
  for (int y = 0; y < H; ++y)
    for (int x = 0; x < W; ++x) {
      unsigned char *q = p + (y * W + x) * 4;
      q[0] = (unsigned char)(x * 16), q[1] = (unsigned char)(y * 16), q[2] = (unsigned char)(x + y + 64 * l), q[3] = 255;
    }
}
static void gt_expect_texel(const float *got, const unsigned char *want, int x, int y) {
  const unsigned char *w = want + (y * W + x) * 4;
  for (int i = 0; i < 4; ++i) TEST_ASSERT_FLOAT_WITHIN(1e-3f, (float)w[i] / 255.0f, got[i]);
}

/* A texture is bound as the kind its parameter is: one layer through a
 * koi_texture2d_array (Vulkan and Metal give it a 2D view of its own), and
 * layer 0 of an array through a koi_texture2d; in kernels and draws. */
void test_gtextures_array_params(void) {
  GT_ONLY();
  if (!gt_kernels()) TEST_IGNORE_MESSAGE("no texture arrays here (OpenGL ES 2.0)");
  static unsigned char want[2][W * H * 4], img[W * H * 4];
  gt_pattern(want[0], 0);
  gt_pattern(want[1], 1);
  koi_dptr(float) d;
  OK(koi_malloc(&d, 4 * sizeof(float)));
  static const int at[][2] = {{0, 0}, {1, 0}, {0, 1}, {5, 9}, {15, 15}, {15, 0}, {7, 12}};
  for (int layers = 1; layers <= 2; ++layers) {
    koi_texture *t;
    OK(koi_texture_create(koi_texture_desc(.width = W, .height = H, .depth_or_layers = (uint32_t)layers), &t));
    for (int l = 0; l < layers; ++l) OK(koi_texture_write(t, 0, (uint32_t)l, want[l], 0));
    int l = layers - 1;
    for (size_t i = 0; i < sizeof at / sizeof *at; ++i) {
      float px[4];
      OK(koi_launch(gt_load_array, koi_dim3_make(1, 1, 1), t, at[i][0], at[i][1], l, d));
      OK(koi_memcpy(px, d, sizeof px));
      gt_expect_texel(px, want[l], at[i][0], at[i][1]);
      gt_texel(t, at[i][0], at[i][1], px); /* a koi_texture2d parameter: layer 0 */
      gt_expect_texel(px, want[0], at[i][0], at[i][1]);
    }
    koi_texture *rt;
    OK(koi_texture_create(koi_texture_desc(.width = W, .height = H), &rt));
    if (layers == 1) OK(koi_draw(gtvs_full, gtfs_layer0, koi_draw_config(.color = {{rt}}, .vertex_count = 3), (), (t)));
    else OK(koi_draw(gtvs_full, gtfs_layer1, koi_draw_config(.color = {{rt}}, .vertex_count = 3), (), (t)));
    OK(koi_texture_read(rt, 0, 0, img, 0));
    TEST_ASSERT_EQUAL_MEMORY(want[l], img, sizeof img);
    koi_texture_destroy(rt);
    koi_texture_destroy(t);
  }
  OK(koi_free(d));
}

void test_gtextures_clear(void) {
  GT_ONLY();
  int gles = koitest_gles20();
  koi_texture *t;
  OK(koi_texture_create(koi_texture_desc(.width = W, .height = H), &t));
  OK(koi_texture_clear(t, &(koi_clear_value){{0.0, 1.0, 0.0, 1.0}, 0, 0}));
  unsigned char img[W * H * 4];
  OK(koi_texture_read(t, 0, 0, img, 0));
  TEST_ASSERT_EQUAL_UINT8(0, img[0]);
  TEST_ASSERT_EQUAL_UINT8(255, img[1]);
  TEST_ASSERT_EQUAL_UINT8(255, img[(W * H - 1) * 4 + 1]);
  OK(koi_texture_clear(t, NULL));
  OK(koi_texture_read(t, 0, 0, img, 0));
  TEST_ASSERT_EQUAL_UINT8(0, img[1]);
  TEST_ASSERT_EQUAL_UINT8(0, img[3]);
  koi_texture_destroy(t);
  if (gles) return;
  /* every level and layer of an array */
  koi_texture *a;
  OK(koi_texture_create(koi_texture_desc(.width = 4, .height = 4, .depth_or_layers = 2, .mip_levels = 2), &a));
  OK(koi_texture_clear(a, &(koi_clear_value){{1.0, 0.0, 1.0, 1.0}, 0, 0}));
  unsigned char l[2 * 2 * 4];
  OK(koi_texture_read(a, 1, 1, l, 0));
  TEST_ASSERT_EQUAL_UINT8(255, l[0]);
  TEST_ASSERT_EQUAL_UINT8(0, l[1]);
  TEST_ASSERT_EQUAL_UINT8(255, l[2]);
  koi_texture_destroy(a);
  /* a float format */
  koi_texture *f;
  OK(koi_texture_create(koi_texture_desc(.format = KOI_FORMAT_R32_FLOAT, .width = 4, .height = 4), &f));
  OK(koi_texture_clear(f, &(koi_clear_value){{2.5, 0, 0, 0}, 0, 0}));
  float fv[16];
  OK(koi_texture_read(f, 0, 0, fv, 0));
  TEST_ASSERT_EQUAL_FLOAT(2.5f, fv[5]);
  koi_texture_destroy(f);
}

/* Depth textures, where the backend has the format. */
void test_gtextures_depth(void) {
  GT_ONLY();
  koi_format f = koi_format_supported(KOI_FORMAT_DEPTH32_FLOAT) == KOI_SUCCESS ? KOI_FORMAT_DEPTH32_FLOAT
                                                                              : KOI_FORMAT_DEPTH16_UNORM;
  koi_texture *d;
  OK(koi_texture_create(koi_texture_desc(.format = f, .width = W, .height = H), &d));
  OK(koi_texture_clear(d, &(koi_clear_value){{0}, 0.5, 0}));
  if (f == KOI_FORMAT_DEPTH32_FLOAT) {
    float z[W * H];
    OK(koi_texture_read(d, 0, 0, z, 0));
    TEST_ASSERT_EQUAL_FLOAT(0.5f, z[17]);
  }
  koi_texture_destroy(d);
}

void test_gtextures_samplers(void) {
  GT_ONLY();
  koi_sampler s, lin;
  OK(koi_sampler_create(NULL, &s));
  OK(koi_sampler_create(koi_sampler_desc(.min_filter = KOI_FILTER_LINEAR, .mag_filter = KOI_FILTER_LINEAR,
                                         .address_u = KOI_ADDRESS_REPEAT, .address_v = KOI_ADDRESS_MIRROR_REPEAT),
                        &lin));
  koi_sampler bad;
  EXPECT(KOI_ERROR_INVALID_VALUE, koi_sampler_create(koi_sampler_desc(.compare = (koi_compare)99), &bad));
  CHECK(bad == NULL);
  if (koitest_gles20()) {
    koi_sampler c;
    EXPECT(KOI_ERROR_UNSUPPORTED, koi_sampler_create(koi_sampler_desc(.compare = KOI_COMPARE_LESS), &c));
  } else {
    koi_sampler c;
    OK(koi_sampler_create(koi_sampler_desc(.compare = KOI_COMPARE_LESS), &c));
    koi_sampler_destroy(c);
  }
  if (gt_kernels()) { /* a 2x1 texture, black and white: linear sampling in the middle is grey */
    koi_texture *t;
    OK(koi_texture_create(koi_texture_desc(.width = 2, .height = 1), &t));
    unsigned char px[8] = {0, 0, 0, 255, 255, 255, 255, 255};
    OK(koi_texture_write(t, 0, 0, px, 0));
    koi_dptr(float) d;
    OK(koi_malloc(&d, sizeof(float)));
    float v = -1;
    OK(koi_launch(gt_sample, koi_dim3_make(1, 1, 1), t, lin, d));
    OK(koi_memcpy(&v, d, sizeof v));
    TEST_ASSERT_FLOAT_WITHIN(0.05f, 0.5f, v);
    OK(koi_launch(gt_sample, koi_dim3_make(1, 1, 1), t, s, d));
    OK(koi_memcpy(&v, d, sizeof v));
    CHECK(v == 0.0f || v == 1.0f);
    OK(koi_free(d));
    koi_texture_destroy(t);
  }
  koi_sampler_destroy(s);
  koi_sampler_destroy(lin);
}

/* Native handles both ways, and descriptor errors. */
void test_gtextures_native(void) {
  GT_ONLY();
  koi_texture *t;
  OK(koi_texture_create(koi_texture_desc(.width = 4, .height = 4), &t));
  koi_backend b = koi_context_get_backend(NULL);
  koiw_texture w = koi_texture_get_koiw(t);
  CHECK((w.view != NULL) == (b == KOI_BACKEND_WEBGPU));
#ifdef KOI_VULKAN
  CHECK((koi_texture_get_koiv(t).view != VK_NULL_HANDLE) == (b == KOI_BACKEND_VULKAN));
#endif
#ifdef KOI_GLES20
  CHECK((koi_texture_get_koigles20(t).texture != 0) == (b == KOI_BACKEND_GLES20));
#endif
  if (b == KOI_BACKEND_WEBGPU) {
    koi_texture *again;
    OK(koi_texture_from_koiw(w, &again));
    koi_texture_desc d = koi_texture_get_desc(again);
    TEST_ASSERT_EQUAL_INT(KOI_FORMAT_RGBA8_UNORM, d.format);
    TEST_ASSERT_EQUAL_UINT(4, d.height);
    koi_texture_destroy(again); /* the wrapper only: t still works */
    unsigned char px[64] = {1, 2, 3};
    OK(koi_texture_write(t, 0, 0, px, 0));
  } else {
    koi_texture *x;
    koiw_texture fake = {(WGPUTexture)(void *)t, (WGPUTextureView)(void *)t};
    EXPECT(KOI_ERROR_INVALID_VALUE, koi_texture_from_koiw(fake, &x));
  }
  koi_texture_destroy(t);
  koi_texture *x;
  EXPECT(KOI_ERROR_INVALID_VALUE, koi_texture_create(koi_texture_desc(.width = 0), &x));
  EXPECT(KOI_ERROR_INVALID_VALUE, koi_texture_create(koi_texture_desc(.width = 4, .format = (koi_format)999), &x));
  EXPECT(KOI_ERROR_INVALID_VALUE,
         koi_texture_create(koi_texture_desc(.dimension = KOI_TEXTURE_CUBE, .width = 4, .height = 2), &x));
  if (b == KOI_BACKEND_GLES20)
    EXPECT(KOI_ERROR_UNSUPPORTED, koi_texture_create(koi_texture_desc(.format = KOI_FORMAT_RG8_UNORM, .width = 4), &x));
}

/* ------------------------------------------------------------- limits */
/* koi_context_get_limits: at least WebGPU's guaranteed limits (the CPU
 * runtime reports them exactly), and a texture of the largest size. */
void test_gtextures_limits(void) {
  koi_limits l;
  OK(koi_context_get_limits(NULL, &l));
  EXPECT(KOI_ERROR_INVALID_VALUE, koi_context_get_limits(NULL, NULL));
  koi_backend b = koi_context_get_backend(NULL);
  printf("limits (%s): 2D %u, workgroup %u x %u x %u, %u invocations, %u bytes, subgroups %u..%u, buffers %llu\n",
         koi_backend_name(b), l.max_texture_2d, l.max_workgroup_size[0], l.max_workgroup_size[1],
         l.max_workgroup_size[2], l.max_workgroup_invocations, l.max_workgroup_memory, l.min_subgroup_size,
         l.max_subgroup_size, (unsigned long long)l.max_buffer_size);
  TEST_ASSERT_TRUE(l.max_workgroup_size[0] >= 256 && l.max_workgroup_size[1] >= 256 && l.max_workgroup_size[2] >= 64);
  TEST_ASSERT_TRUE(l.max_workgroup_invocations >= 128); /* WebGL-era GPUs and lavapipe may have less than 256 */
  TEST_ASSERT_TRUE(l.max_workgroup_memory >= 16384);
  TEST_ASSERT_TRUE(l.min_subgroup_size <= l.max_subgroup_size);
  TEST_ASSERT_TRUE(l.max_buffer_size >= (128u << 20));
  if (b == KOI_BACKEND_CPU || b == KOI_BACKEND_GLES20) TEST_ASSERT_EQUAL_UINT(1, l.max_subgroup_size);
  if (b == KOI_BACKEND_CPU) {
    TEST_ASSERT_EQUAL_UINT(0, l.max_texture_2d);
    return;
  }
  TEST_ASSERT_TRUE(l.max_texture_2d >= 2048);
  koi_texture *t;
  OK(koi_texture_create(koi_texture_desc(.width = l.max_texture_2d, .height = 1, .usage = KOI_TEXTURE_USAGE_SAMPLED), &t));
  koi_texture_destroy(t);
}
