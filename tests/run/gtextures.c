/* The generic API's textures and samplers (M26): koi_texture and
 * koi_sampler objects on whatever backend the context is, written, read,
 * cleared, and passed to generic kernels as koi_texture2d and friends. On
 * the CPU runtime and OpenGL ES 2.0 kernels run on the host, where the
 * texture functions read and write the textures' texels in host memory
 * (OpenGL ES 2.0 keeps a copy of a GL texture a kernel uses, and textures
 * GL lacks only there); glesgraphics.c also samples them in draws. */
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

/* koivg's strip stage: 4 32-bit words per location in an rgba32uint
 * storage texture (the grid is larger than the texture). */
__compute__ koi_workgroup_size(8, 8, 1) void gt_words(__texture_format__(rgba32uint) koi_ustorage_texture2d t, unsigned seed) {
  koi_u32_3 g = koi_global_id;
  koi_u32_2 size = koi_ustorage_texture2d_dimensions(t);
  if (g.x >= size.x || g.y >= size.y) return;
  unsigned b = seed + g.y * 1000u + g.x;
  koi_ustorage_texture2d_store(t, koi_i32_2_make((int)g.x, (int)g.y),
                               koi_u32_4_make(b, ~b, b * 2654435761u, 0x80000000u | g.x));
}
__compute__ koi_workgroup_size(1, 1, 1) void gt_load_words(koi_utexture2d t, int x, int y, unsigned *out) {
  koi_u32_4 v = koi_utexture2d_load(t, koi_i32_2_make(x, y), 0);
  out[0] = v.x, out[1] = v.y, out[2] = v.z, out[3] = v.w;
}
/* Out of range: stores dropped, loads 0 (checked where kernels run on the
 * host; GPUs may clamp instead). */
__compute__ koi_workgroup_size(1, 1, 1) void gt_oob_store(__texture_format__(rgba32uint) koi_ustorage_texture2d t) {
  koi_u32_2 n = koi_ustorage_texture2d_dimensions(t);
  koi_u32_4 v = koi_u32_4_make(7u, 7u, 7u, 7u);
  koi_ustorage_texture2d_store(t, koi_i32_2_make(-1, 0), v);
  koi_ustorage_texture2d_store(t, koi_i32_2_make(0, -1), v);
  koi_ustorage_texture2d_store(t, koi_i32_2_make((int)n.x, 0), v);
  koi_ustorage_texture2d_store(t, koi_i32_2_make(0, (int)n.y), v);
  koi_ustorage_texture2d_store(t, koi_i32_2_make(1 << 30, 1 << 30), v);
}
__compute__ koi_workgroup_size(1, 1, 1) void gt_oob_load(koi_utexture2d t, koi_texture2d_array a, unsigned *out) {
  koi_u32_2 n = koi_utexture2d_dimensions(t);
  koi_u32_4 s = koi_utexture2d_load(t, koi_i32_2_make(-1, 0), 0);
  koi_u32_4 b = koi_utexture2d_load(t, koi_i32_2_make((int)n.x, 0), 0);
  koi_u32_4 c = koi_utexture2d_load(t, koi_i32_2_make(0, 0), 1); /* no level 1 */
  koi_f32_4 d = koi_texture2d_array_load(a, koi_i32_2_make(0, 0), 2, 0); /* no layer 2 */
  out[0] = s.x | s.y | s.z | s.w, out[1] = b.x | b.y | b.z | b.w, out[2] = c.x | c.y | c.z | c.w;
  out[3] = d.x != 0.0f || d.y != 0.0f || d.z != 0.0f || d.w != 0.0f ? 1u : 0u;
  out[4] = koi_texture2d_array_num_layers(a);
}

/* One store into texel (1, 0) of each WebGPU core storage format. */
#define GT_STORE(name, fmt, kind, make, ...)                                                                  \
  __compute__ koi_workgroup_size(1, 1, 1) void name(__texture_format__(fmt) koi_##kind##storage_texture2d t) { \
    koi_##kind##storage_texture2d_store(t, koi_i32_2_make(1, 0), make(__VA_ARGS__));                         \
  }
#define GT_F 1.5f, -2.25f, 0.125f, 1024.0f
#define GT_N 1.0f, 0.2f, -1.0f, 0.0f
GT_STORE(gt_st_rgba8unorm, rgba8unorm, , koi_f32_4_make, GT_N)
GT_STORE(gt_st_rgba8snorm, rgba8snorm, , koi_f32_4_make, GT_N)
GT_STORE(gt_st_rgba8uint, rgba8uint, u, koi_u32_4_make, 7u, 200u, 3u, 255u)
GT_STORE(gt_st_rgba8sint, rgba8sint, i, koi_i32_4_make, -7, 100, -128, 127)
GT_STORE(gt_st_rgba16uint, rgba16uint, u, koi_u32_4_make, 7u, 60000u, 3u, 65535u)
GT_STORE(gt_st_rgba16sint, rgba16sint, i, koi_i32_4_make, -7, 30000, -32768, 1)
GT_STORE(gt_st_rgba16float, rgba16float, , koi_f32_4_make, GT_F)
GT_STORE(gt_st_r32uint, r32uint, u, koi_u32_4_make, 0xfffffffeu, 0u, 0u, 0u)
GT_STORE(gt_st_r32sint, r32sint, i, koi_i32_4_make, -70000, 0, 0, 0)
GT_STORE(gt_st_r32float, r32float, , koi_f32_4_make, GT_F)
GT_STORE(gt_st_rg32uint, rg32uint, u, koi_u32_4_make, 7u, 0x80000000u, 0u, 0u)
GT_STORE(gt_st_rg32sint, rg32sint, i, koi_i32_4_make, -7, 70000, 0, 0)
GT_STORE(gt_st_rg32float, rg32float, , koi_f32_4_make, GT_F)
GT_STORE(gt_st_rgba32uint, rgba32uint, u, koi_u32_4_make, 7u, 70000u, 0xfffffffeu, 0x80000000u)
GT_STORE(gt_st_rgba32sint, rgba32sint, i, koi_i32_4_make, -7, 70000, -2147483647 - 1, 2)
GT_STORE(gt_st_rgba32float, rgba32float, , koi_f32_4_make, GT_F)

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
/* Copies a W x H texture, sampled (OpenGL ES 2.0 has no loads in shaders). */
__fragment__ koi_f32_4 gtfs_copy(GtVaryings in, koi_texture2d t, koi_sampler s) {
  return koi_texture2d_sample(t, s, koi_f32_2_make(koi_frag_coord.x / (float)W, koi_frag_coord.y / (float)H));
}
/* Row y of a storage texture, red. */
__compute__ koi_workgroup_size(16, 1, 1) void gt_red_row(__texture_format__(rgba8unorm) koi_storage_texture2d t, int y) {
  koi_storage_texture2d_store(t, koi_i32_2_make((int)koi_global_id.x, y), koi_f32_4_make(1.0f, 0.0f, 0.0f, 1.0f));
}

/* ------------------------------------------------------------- helpers */
/* GPU backends: kernels on the device (and draws that take texture arrays). */
static int gt_gpu(void) { return koitest_webgpu() || koitest_vulkan() || koitest_metal() || koitest_d3d12() || koitest_d3d11(); }
/* Kernels run on the host: the CPU runtime and OpenGL ES 2.0. */
static int gt_host(void) { return !gt_gpu(); }
static int gt_cpu(void) { return koi_context_get_backend(NULL) == KOI_BACKEND_CPU; }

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
  OK(koi_format_supported(KOI_FORMAT_RGBA8_UNORM));
  EXPECT(KOI_ERROR_INVALID_VALUE, koi_format_supported((koi_format)999));
}

/* Host writes and reads, with mip levels and padded rows. */
void test_gtextures_roundtrip(void) {
  int gles = koitest_gles20() && !koitest_gles30(); /* (OpenGL ES 3.0 has these) */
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
  int gles = koitest_gles20() && !koitest_gles30(); /* (OpenGL ES 3.0 has these) */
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
    if (!gt_gpu()) { /* (no draws on the CPU runtime, no arrays in OpenGL ES 2.0's) */
      koi_texture_destroy(t);
      continue;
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
  int gles = koitest_gles20() && !koitest_gles30(); /* (OpenGL ES 3.0 has these) */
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
  koi_format f = koi_format_supported(KOI_FORMAT_DEPTH32_FLOAT) == KOI_SUCCESS ? KOI_FORMAT_DEPTH32_FLOAT
                                                                              : KOI_FORMAT_DEPTH16_UNORM;
  koi_texture *d;
  OK(koi_texture_create(koi_texture_desc(.format = f, .width = W, .height = H), &d));
  OK(koi_texture_clear(d, &(koi_clear_value){{0}, 0.5, 0}));
  if (f == KOI_FORMAT_DEPTH32_FLOAT && !koitest_gles20()) { /* (GL's depth formats are renderbuffers) */
    float z[W * H];
    OK(koi_texture_read(d, 0, 0, z, 0));
    TEST_ASSERT_EQUAL_FLOAT(0.5f, z[17]);
  }
  koi_texture_destroy(d);
}

void test_gtextures_samplers(void) {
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
  { /* a 2x1 texture, black and white: linear sampling in the middle is grey */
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
  koi_texture *t;
  OK(koi_texture_create(koi_texture_desc(.width = 4, .height = 4), &t));
  koi_backend b = koi_context_get_backend(NULL);
  koiw_texture w = koi_texture_get_koiw(t);
  CHECK((w.view != NULL) == (b == KOI_BACKEND_WEBGPU));
#ifdef KOI_VULKAN
  CHECK((koi_texture_get_koiv(t).view != VK_NULL_HANDLE) == (b == KOI_BACKEND_VULKAN));
#endif
#ifdef KOI_GLES20
  CHECK((koi_texture_get_koigles20(t).texture != 0) == (b == KOI_BACKEND_GLES20 || b == KOI_BACKEND_GLES30 || b == KOI_BACKEND_GLES30));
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
  /* depth32float-stencil8 has no texels of its own size: not on the host */
  if (b == KOI_BACKEND_CPU)
    EXPECT(KOI_ERROR_UNSUPPORTED,
           koi_texture_create(koi_texture_desc(.format = KOI_FORMAT_DEPTH32_FLOAT_STENCIL8, .width = 4), &x));
}

/* koivg's strip stage: a kernel stores 4 words per texel into an
 * rgba32uint storage texture, read back with koi_texture_read and by a
 * kernel's loads, which also see host writes. Where kernels run on the
 * host, out-of-range stores are dropped and loads give 0. */
void test_gtextures_words(void) {
  enum { TW = 20, TH = 12 };
  koi_texture *t;
  OK(koi_texture_create(koi_texture_desc(.format = KOI_FORMAT_RGBA32_UINT, .width = TW, .height = TH), &t));
  OK(koi_launch(gt_words, koi_dim3_make(3, 2, 1), t, 5u));
  static uint32_t img[TH][TW][4], again[TH][TW][4];
  OK(koi_texture_read(t, 0, 0, img, 0));
  for (unsigned y = 0; y < TH; ++y)
    for (unsigned x = 0; x < TW; ++x) {
      uint32_t b = 5u + y * 1000u + x;
      TEST_ASSERT_EQUAL_HEX32(b, img[y][x][0]);
      TEST_ASSERT_EQUAL_HEX32(~b, img[y][x][1]);
      TEST_ASSERT_EQUAL_HEX32(b * 2654435761u, img[y][x][2]);
      TEST_ASSERT_EQUAL_HEX32(0x80000000u | x, img[y][x][3]);
    }
  koi_dptr(unsigned) d;
  OK(koi_malloc(&d, 5 * sizeof(unsigned)));
  unsigned got[5];
  OK(koi_launch(gt_load_words, koi_dim3_make(1, 1, 1), t, TW - 1, TH - 1, d));
  OK(koi_memcpy(got, d, 4 * sizeof(unsigned)));
  TEST_ASSERT_EQUAL_MEMORY(img[TH - 1][TW - 1], got, 4 * sizeof(unsigned));
  const uint32_t tile[4] = {1, 2, 3, 0xfffffffeu};
  OK(koi_texture_write_extent(t, 0, 0, koi_texture_extent(.x = 2, .y = 3, .width = 1, .height = 1), tile, 0));
  OK(koi_launch(gt_load_words, koi_dim3_make(1, 1, 1), t, 2, 3, d));
  OK(koi_memcpy(got, d, 4 * sizeof(unsigned)));
  TEST_ASSERT_EQUAL_MEMORY(tile, got, sizeof tile);
  memcpy(img[3][2], tile, sizeof tile);
  if (gt_host()) {
    koi_texture *a;
    OK(koi_texture_create(koi_texture_desc(.width = 4, .height = 4, .depth_or_layers = 2), &a));
    OK(koi_texture_clear(a, &(koi_clear_value){{1, 1, 1, 1}, 0, 0}));
    OK(koi_launch(gt_oob_store, koi_dim3_make(1, 1, 1), t));
    OK(koi_texture_read(t, 0, 0, again, 0));
    TEST_ASSERT_EQUAL_MEMORY(img, again, sizeof img);
    OK(koi_launch(gt_oob_load, koi_dim3_make(1, 1, 1), t, a, d));
    OK(koi_memcpy(got, d, 5 * sizeof(unsigned)));
    TEST_ASSERT_EQUAL_UINT(0, got[0]);
    TEST_ASSERT_EQUAL_UINT(0, got[1]);
    TEST_ASSERT_EQUAL_UINT(0, got[2]);
    TEST_ASSERT_EQUAL_UINT(0, got[3]);
    TEST_ASSERT_EQUAL_UINT(2, got[4]);
    koi_texture_destroy(a);
    /* a storage parameter takes its format, as on a GPU */
    koi_texture *wrong;
    OK(koi_texture_create(koi_texture_desc(.format = KOI_FORMAT_RGBA32_SINT, .width = 4, .height = 4), &wrong));
    EXPECT(KOI_ERROR_INVALID_VALUE, koi_launch(gt_words, koi_dim3_make(1, 1, 1), wrong, 0u));
    koi_texture_destroy(wrong);
    /* and kernels on the host take koi_textures */
    EXPECT(KOI_ERROR_INVALID_VALUE, koi_launch(gt_words, koi_dim3_make(1, 1, 1), (koi_texture *)(void *)d, 0u));
  }
  OK(koi_free(d));
  koi_texture_destroy(t);
}

/* Every WebGPU core storage format: the bytes one store leaves, the same
 * on the host as on GPUs. */
void test_gtextures_storage_formats(void) {
  /* the values above, encoded (little-endian) */
  static const unsigned char n8[] = {255, 51, 0, 0}, s8[] = {127, 25, 0x81, 0}, u8[] = {7, 200, 3, 255},
                             i8[] = {0xf9, 100, 0x80, 127};
  static const unsigned char u16[] = {7, 0, 0x60, 0xea, 3, 0, 0xff, 0xff}, i16[] = {0xf9, 0xff, 0x30, 0x75, 0, 0x80, 1, 0};
  static const unsigned char h16[] = {0, 0x3e, 0x80, 0xc0, 0, 0x30, 0, 0x64};
  static const unsigned char f32[] = {0, 0, 0xc0, 0x3f, 0, 0, 0x10, 0xc0, 0, 0, 0, 0x3e, 0, 0, 0x80, 0x44};
  static const unsigned char u32[] = {7, 0, 0, 0, 0x70, 0x11, 1, 0, 0xfe, 0xff, 0xff, 0xff, 0, 0, 0, 0x80};
  static const unsigned char i32[] = {0xf9, 0xff, 0xff, 0xff, 0x70, 0x11, 1, 0, 0, 0, 0, 0x80, 2, 0, 0, 0};
  static const unsigned char r32u[] = {0xfe, 0xff, 0xff, 0xff}, r32i[] = {0x90, 0xee, 0xfe, 0xff};
  static const unsigned char rg32u[] = {7, 0, 0, 0, 0, 0, 0, 0x80};
  struct {
    koi_format f;
    const unsigned char *want;
    int n;
  } c[] = {
      {KOI_FORMAT_RGBA8_UNORM, n8, 4},    {KOI_FORMAT_RGBA8_SNORM, s8, 4},  {KOI_FORMAT_RGBA8_UINT, u8, 4},
      {KOI_FORMAT_RGBA8_SINT, i8, 4},     {KOI_FORMAT_RGBA16_UINT, u16, 8}, {KOI_FORMAT_RGBA16_SINT, i16, 8},
      {KOI_FORMAT_RGBA16_FLOAT, h16, 8},  {KOI_FORMAT_R32_UINT, r32u, 4},   {KOI_FORMAT_R32_SINT, r32i, 4},
      {KOI_FORMAT_R32_FLOAT, f32, 4},     {KOI_FORMAT_RG32_UINT, rg32u, 8}, {KOI_FORMAT_RG32_SINT, i32, 8},
      {KOI_FORMAT_RG32_FLOAT, f32, 8},    {KOI_FORMAT_RGBA32_UINT, u32, 16}, {KOI_FORMAT_RGBA32_SINT, i32, 16},
      {KOI_FORMAT_RGBA32_FLOAT, f32, 16},
  };
  for (size_t i = 0; i < sizeof c / sizeof *c; ++i) {
    koi_texture *t;
    OK(koi_texture_create(koi_texture_desc(.format = c[i].f, .width = 2, .height = 1,
                                           .usage = KOI_TEXTURE_USAGE_STORAGE | KOI_TEXTURE_USAGE_SAMPLED), &t));
    static const unsigned char zeros[32];
    OK(koi_texture_write(t, 0, 0, zeros, 0));
    switch (c[i].f) {
    case KOI_FORMAT_RGBA8_UNORM: OK(koi_launch(gt_st_rgba8unorm, koi_dim3_make(1, 1, 1), t)); break;
    case KOI_FORMAT_RGBA8_SNORM: OK(koi_launch(gt_st_rgba8snorm, koi_dim3_make(1, 1, 1), t)); break;
    case KOI_FORMAT_RGBA8_UINT: OK(koi_launch(gt_st_rgba8uint, koi_dim3_make(1, 1, 1), t)); break;
    case KOI_FORMAT_RGBA8_SINT: OK(koi_launch(gt_st_rgba8sint, koi_dim3_make(1, 1, 1), t)); break;
    case KOI_FORMAT_RGBA16_UINT: OK(koi_launch(gt_st_rgba16uint, koi_dim3_make(1, 1, 1), t)); break;
    case KOI_FORMAT_RGBA16_SINT: OK(koi_launch(gt_st_rgba16sint, koi_dim3_make(1, 1, 1), t)); break;
    case KOI_FORMAT_RGBA16_FLOAT: OK(koi_launch(gt_st_rgba16float, koi_dim3_make(1, 1, 1), t)); break;
    case KOI_FORMAT_R32_UINT: OK(koi_launch(gt_st_r32uint, koi_dim3_make(1, 1, 1), t)); break;
    case KOI_FORMAT_R32_SINT: OK(koi_launch(gt_st_r32sint, koi_dim3_make(1, 1, 1), t)); break;
    case KOI_FORMAT_R32_FLOAT: OK(koi_launch(gt_st_r32float, koi_dim3_make(1, 1, 1), t)); break;
    case KOI_FORMAT_RG32_UINT: OK(koi_launch(gt_st_rg32uint, koi_dim3_make(1, 1, 1), t)); break;
    case KOI_FORMAT_RG32_SINT: OK(koi_launch(gt_st_rg32sint, koi_dim3_make(1, 1, 1), t)); break;
    case KOI_FORMAT_RG32_FLOAT: OK(koi_launch(gt_st_rg32float, koi_dim3_make(1, 1, 1), t)); break;
    case KOI_FORMAT_RGBA32_UINT: OK(koi_launch(gt_st_rgba32uint, koi_dim3_make(1, 1, 1), t)); break;
    case KOI_FORMAT_RGBA32_SINT: OK(koi_launch(gt_st_rgba32sint, koi_dim3_make(1, 1, 1), t)); break;
    default: OK(koi_launch(gt_st_rgba32float, koi_dim3_make(1, 1, 1), t)); break;
    }
    unsigned char got[32], zero[16] = {0};
    memset(got, 0xee, sizeof got);
    OK(koi_texture_read(t, 0, 0, got, 0));
    TEST_ASSERT_EQUAL_MEMORY_MESSAGE(zero, got, (size_t)c[i].n, koi_format_name(c[i].f));
    TEST_ASSERT_EQUAL_MEMORY_MESSAGE(c[i].want, got + c[i].n, (size_t)c[i].n, koi_format_name(c[i].f));
    koi_texture_destroy(t);
  }
}

static void gt_fill_want(unsigned char *want) {
  for (int y = 0; y < H; ++y)
    for (int x = 0; x < W; ++x) {
      unsigned char *q = want + (y * W + x) * 4;
      q[0] = (unsigned char)(x * 17), q[1] = (unsigned char)(y * 17), q[2] = 0, q[3] = 255;
    }
}
static void gt_red(unsigned char *want, int y) {
  for (int x = 0; x < W; ++x) {
    unsigned char *q = want + (y * W + x) * 4;
    q[0] = 255, q[1] = 0, q[2] = 0, q[3] = 255;
  }
}
static void gt_expect_image(const unsigned char *want, koi_texture *t) {
  static unsigned char img[W * H * 4];
  OK(koi_texture_read(t, 0, 0, img, 0));
  for (int i = 0; i < W * H * 4; ++i) TEST_ASSERT_UINT8_WITHIN(1, want[i], img[i]);
}

/* What kernels store, draws sample, and what draws make, kernels load (on
 * OpenGL ES 2.0: the host copy uploaded before GL uses the texture, and
 * read back after a draw into it); host writes before a kernel's loads. */
void test_gtextures_kernel_draw(void) {
  if (gt_cpu()) TEST_IGNORE_MESSAGE("no draws on the CPU runtime");
  static unsigned char want[W * H * 4];
  koi_texture *t, *rt;
  koi_sampler s;
  OK(koi_texture_create(koi_texture_desc(.width = W, .height = H), &t));
  OK(koi_texture_create(koi_texture_desc(.width = W, .height = H), &rt));
  OK(koi_sampler_create(NULL, &s));
  /* written from the host before any kernel uses it */
  gt_pattern(want, 0);
  OK(koi_texture_write(t, 0, 0, want, 0));
  float px[4];
  gt_texel(t, 5, 9, px);
  gt_expect_texel(px, want, 5, 9);
  /* a kernel's stores, sampled by a draw */
  OK(koi_launch(gt_fill, koi_dim3_make(2, 2, 1), t));
  gt_fill_want(want);
  OK(koi_draw(gtvs_full, gtfs_copy, koi_draw_config(.color = {{rt}}, .vertex_count = 3), (), (t, s)));
  gt_expect_image(want, rt);
  /* one row changed by a kernel, then drawn again */
  OK(koi_launch(gt_red_row, koi_dim3_make(1, 1, 1), t, 6));
  gt_red(want, 6);
  OK(koi_draw(gtvs_full, gtfs_copy, koi_draw_config(.color = {{rt}}, .vertex_count = 3), (), (t, s)));
  gt_expect_image(want, rt);
  gt_expect_image(want, t);
  /* a kernel loads what the draw made, and stores into its target */
  gt_texel(rt, 3, 6, px);
  gt_expect_texel(px, want, 3, 6);
  gt_texel(rt, 4, 9, px);
  gt_expect_texel(px, want, 4, 9);
  OK(koi_launch(gt_red_row, koi_dim3_make(1, 1, 1), rt, 2));
  gt_red(want, 2);
  gt_expect_image(want, rt);
  OK(koi_draw(gtvs_full, gtfs_copy, koi_draw_config(.color = {{t}}, .vertex_count = 3), (), (rt, s)));
  gt_expect_image(want, t);
  koi_texture_destroy(t);
  koi_texture_destroy(rt);
  koi_sampler_destroy(s);
  if (koitest_gles20()) {
    /* GL can't read r32float textures back: one written from the host
     * before a kernel used it can't be, unless made for storage */
    float v[16];
    for (int i = 0; i < 16; ++i) v[i] = 0.25f * (float)i;
    koi_texture *f, *g;
    OK(koi_texture_create(koi_texture_desc(.format = KOI_FORMAT_R32_FLOAT, .width = 4, .height = 4), &f));
    OK(koi_texture_create(koi_texture_desc(.format = KOI_FORMAT_R32_FLOAT, .width = 4, .height = 4,
                                           .usage = KOI_TEXTURE_USAGE_SAMPLED | KOI_TEXTURE_USAGE_STORAGE), &g));
    OK(koi_texture_write(f, 0, 0, v, 0));
    OK(koi_texture_write(g, 0, 0, v, 0));
    koi_dptr(float) d;
    OK(koi_malloc(&d, 4 * sizeof(float)));
    if (koi_texture_get_koigles20(f).texture && !koitest_gles30()) /* (without OES_texture_float it is in host
                                                                       memory; OpenGL ES 3.0 reads it back) */
      EXPECT(KOI_ERROR_UNSUPPORTED, koi_launch(gt_load, koi_dim3_make(1, 1, 1), f, 1, 2, d));
    OK(koi_launch(gt_load, koi_dim3_make(1, 1, 1), g, 1, 2, d));
    OK(koi_memcpy(px, d, sizeof px));
    TEST_ASSERT_EQUAL_FLOAT(0.25f * 9, px[0]);
    /* cleared through the host copy (GL can't render to float textures) */
    OK(koi_texture_clear(g, &(koi_clear_value){{2.5, 0, 0, 0}, 0, 0}));
    OK(koi_launch(gt_load, koi_dim3_make(1, 1, 1), g, 3, 3, d));
    OK(koi_memcpy(px, d, sizeof px));
    TEST_ASSERT_EQUAL_FLOAT(2.5f, px[0]);
    OK(koi_texture_read(g, 0, 0, v, 0));
    TEST_ASSERT_EQUAL_FLOAT(2.5f, v[7]);
    OK(koi_free(d));
    koi_texture_destroy(f);
    koi_texture_destroy(g);
    /* textures GL lacks are for kernels only (OpenGL ES 3.0 has rgba32uint) */
    if (koitest_gles30()) return;
    koi_texture *u;
    OK(koi_texture_create(koi_texture_desc(.format = KOI_FORMAT_RGBA32_UINT, .width = W, .height = H), &u));
    OK(koi_sampler_create(NULL, &s));
    EXPECT(KOI_ERROR_INVALID_VALUE,
           koi_draw(gtvs_full, gtfs_copy, koi_draw_config(.color = {{u}}, .vertex_count = 3), (), (u, s)));
    koi_sampler_destroy(s);
    koi_texture_destroy(u);
  }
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
  if (b == KOI_BACKEND_CPU || b == KOI_BACKEND_GLES20 || b == KOI_BACKEND_GLES30) TEST_ASSERT_EQUAL_UINT(1, l.max_subgroup_size);
  TEST_ASSERT_TRUE(l.max_texture_2d >= 2048);
  koi_texture *t;
  OK(koi_texture_create(koi_texture_desc(.width = l.max_texture_2d, .height = 1, .usage = KOI_TEXTURE_USAGE_SAMPLED), &t));
  koi_texture_destroy(t);
}
