/* Generic draws beyond GLSL ES 1.00 (OpenGL ES 3.0 and up): integers, bit
 * operations, flat varyings, packed formats, pointers that shaders index
 * and pass to device functions, and 2D arrays of one layer. They run on
 * WebGPU, Vulkan, Metal and OpenGL ES 3.0, against the same values on the
 * host; OpenGL ES 2.0 and the CPU runtime skip them. */
#include "koitest.h"
#include <stdint.h>
#include <string.h>

#define G3_ONLY()                                                                                          \
  do {                                                                                                     \
    koi_backend b_ = koi_context_get_backend(NULL);                                                        \
    if (b_ == KOI_BACKEND_CPU) TEST_IGNORE_MESSAGE("no draws on the CPU runtime");                          \
    if (b_ == KOI_BACKEND_GLES20) TEST_IGNORE_MESSAGE("needs more than GLSL ES 1.00");                      \
  } while (0)

/* ------------------------------------------------------------- strips */
/* koivg's strip draw, reduced: instanced triangle strips whose positions
 * come from structs read at instance-dependent indices (a data texture on
 * OpenGL ES 3.0), a first index read through a second pointer, colors from
 * an RGBA32UI texture in the vertex stage. Mode bits:
 *   1: paints written by the host instead of a kernel
 *   2: a direct draw instead of an indirect one
 *   4: no blending
 *   8: the fragment shader ignores the color (opaque red)
 *  16: an RGBA8 target (else RGBA16F)
 *  32: positions from the instance index, not the strips
 *  64: no firsts read (first 0)
 * Every mode lights 480 pixels: 8 strips 16 wide and 4 tall, the last
 * running off the 64-pixel edge. */
typedef struct G3Strip {
  unsigned xy, widths, alpha, index;
} G3Strip;
typedef struct G3StripOut {
  koi_f32_4 position __position__;
  unsigned color __flat__;
} G3StripOut;

__compute__ koi_workgroup_size(8, 1, 1) void g3_fill_paints(__texture_format__(rgba32uint) koi_ustorage_texture2d paints,
                                                            const unsigned n) {
  const unsigned i = koi_global_id.x;
  if (i >= n) return;
  koi_ustorage_texture2d_store(paints, koi_i32_2_make((int)i, 0), koi_u32_4_make(0xff0000ffu + (i << 8), 0u, 0u, 0u));
}
__compute__ koi_workgroup_size(1, 1, 1) void g3_fill_args(unsigned *const args, const unsigned n) {
  args[0] = 4u, args[1] = n, args[2] = 0u, args[3] = 0u;
}
__vertex__ G3StripOut g3_strip_vs(const G3Strip *const strips, const unsigned *const firsts, const unsigned which,
                                  koi_utexture2d paints, const unsigned w, const unsigned h, const unsigned mode) {
  const unsigned first = (mode & 64u) != 0u ? 0u : firsts[which];
  G3Strip s = strips[first + koi_instance_index];
  if ((mode & 32u) != 0u) {
    s.xy = koi_instance_index * 8u | ((koi_instance_index * 8u) << 16u);
    s.widths = 16u;
    s.index = koi_instance_index;
  }
  const koi_u32_4 t = koi_utexture2d_load(paints, koi_i32_2_make((int)s.index, 0), 0);
  const float x = (float)(s.xy & 0xffffu) + ((koi_vertex_index & 1u) != 0u ? (float)(s.widths & 0xffffu) : 0.0f);
  const float y = (float)(s.xy >> 16u) + (koi_vertex_index >= 2u ? 4.0f : 0.0f);
  G3StripOut o;
  o.position = koi_f32_4_make(x / (float)w * 2.0f - 1.0f, 1.0f - y / (float)h * 2.0f, 0.0f, 1.0f);
  o.color = t.x;
  return o;
}
__fragment__ koi_f32_4 g3_strip_fs(const G3StripOut in, const unsigned solid) {
  const unsigned c = solid != 0u ? 0xff0000ffu : in.color;
  return koi_f32_4_make((float)(c & 0xffu) / 255.0f, (float)((c >> 8u) & 0xffu) / 255.0f,
                        (float)((c >> 16u) & 0xffu) / 255.0f, (float)(c >> 24u) / 255.0f);
}

void test_gdraw3_strips(void) {
  G3_ONLY();
  enum { SW = 64, SH = 64, N = 8 };
  G3Strip host[N];
  for (unsigned i = 0; i < N; i++) host[i] = (G3Strip){(i * 8u) | ((i * 8u) << 16u), 16u, 0u, i};
  unsigned firsts_host[2] = {0u, 0u}, texels[N * 4] = {0};
  for (unsigned i = 0; i < N; i++) texels[i * 4] = 0xff0000ffu + (i << 8);
  koi_dptr(G3Strip) strips;
  koi_dptr(unsigned) firsts, args;
  OK(koi_malloc(&strips, sizeof host));
  OK(koi_memcpy(strips, host, sizeof host));
  OK(koi_malloc(&firsts, sizeof firsts_host));
  OK(koi_memcpy(firsts, firsts_host, sizeof firsts_host));
  OK(koi_malloc(&args, 4 * sizeof(unsigned)));
  static unsigned short px[SW * SH * 4];
#ifdef __EMSCRIPTEN__
  /* A readback per mode, 100 ms each in Firefox: 32 modes, the high five
   * bits in every combination and the low two bits varying with them. */
  for (unsigned k = 0; k < 32; ++k) {
    const unsigned mode = k * 4u + (k & 3u);
#else
  for (unsigned mode = 0; mode < 128; ++mode) {
#endif
    koi_texture *paints, *target;
    OK(koi_texture_create(koi_texture_desc(.format = KOI_FORMAT_RGBA32_UINT, .width = N, .height = 1,
                                           .usage = KOI_TEXTURE_USAGE_SAMPLED | KOI_TEXTURE_USAGE_STORAGE),
                          &paints));
    if (mode & 1u) OK(koi_texture_write(paints, 0, 0, texels, 0));
    else OK(koi_launch(g3_fill_paints, koi_dim3_make(1, 1, 1), paints, (unsigned)N));
    OK(koi_launch(g3_fill_args, koi_dim3_make(1, 1, 1), args, (unsigned)N));
    OK(koi_texture_create(koi_texture_desc(.format = (mode & 16u) ? KOI_FORMAT_RGBA8_UNORM : KOI_FORMAT_RGBA16_FLOAT,
                                           .width = SW, .height = SH),
                          &target));
    koi_color_target color = {target, .clear = 1, .blend = (mode & 4u) ? NULL : &koi_blend_premultiplied};
    if (mode & 2u)
      OK(koi_draw(g3_strip_vs, g3_strip_fs,
                  koi_draw_config(.color = {color}, .vertex_count = 4, .instance_count = N,
                                  .primitive = KOI_PRIMITIVE_TRIANGLE_STRIP),
                  (strips, firsts, 0u, paints, (unsigned)SW, (unsigned)SH, mode), ((mode & 8u) ? 1u : 0u)));
    else
      OK(koi_draw(g3_strip_vs, g3_strip_fs,
                  koi_draw_config(.color = {color}, .indirect = args, .primitive = KOI_PRIMITIVE_TRIANGLE_STRIP),
                  (strips, firsts, 0u, paints, (unsigned)SW, (unsigned)SH, mode), ((mode & 8u) ? 1u : 0u)));
    OK(koi_texture_read(target, 0, 0, px, 0));
    unsigned lit = 0;
    for (unsigned i = 0; i < SW * SH; i++)
      lit += (mode & 16u) ? ((unsigned char *)px)[i * 4 + 3] != 0 : px[i * 4 + 3] != 0;
    char m[64];
    snprintf(m, sizeof m, "mode %u", mode);
    TEST_ASSERT_EQUAL_UINT_MESSAGE(480, lit, m);
    koi_texture_destroy(target);
    koi_texture_destroy(paints);
  }
  OK(koi_free(strips));
  OK(koi_free(firsts));
  OK(koi_free(args));
}

/* ------------------------------------------------------------- pointers */
/* What vertex shaders read through pointers: a struct with packed formats
 * at an index read through another pointer, &p[i] in a device function,
 * device functions that index the shader's pointers (each call a copy for
 * them on OpenGL ES), and words and word pairs (packed four and two to a
 * texel there). value() is the same code on the host, with host arrays. */
typedef struct G3Item {
  koi_float16x4 col;
  koi_unorm8x4 tint;
  unsigned id;
} G3Item;
typedef struct G3Out {
  koi_f32_4 position __position__;
  unsigned v __flat__;
} G3Out;
typedef struct G3Target {
  unsigned v;
} G3Target;

__host__ __device__ static koi_f32_4 g3_pick(const unsigned *idx, const koi_f32_4 *rects, unsigned draw, unsigned end) {
  return rects[idx[draw] * 2u + end];
}
__host__ __device__ static unsigned g3_item_bits(const G3Item *items, unsigned i) {
  const G3Item *q = &items[i];
  koi_f32_4 c = koi_float16x4_unpack(q->col), t = koi_unorm8x4_unpack(q->tint);
  unsigned a = (unsigned)(c.x * 4.0f + 0.5f) | (unsigned)(c.w * 4.0f + 0.5f) << 8;
  unsigned b = (unsigned)(t.y * 255.0f + 0.5f) | (unsigned)(t.z * 255.0f + 0.5f) << 8;
  return (a << 16 | b) ^ q->id;
}
__host__ __device__ static unsigned g3_value(const G3Item *items, const unsigned *firsts, unsigned which,
                                            const unsigned *idx, const koi_f32_4 *rects, const unsigned *words,
                                            const koi_u32_2 *pairs, unsigned inst) {
  unsigned first = firsts[which];
  G3Item it = items[first + inst];
  koi_f32_4 r = g3_pick(idx, rects, inst, 1u);
  unsigned v = g3_item_bits(items, first + inst) * 31u;
  v += (unsigned)(r.z + 0.5f) * 7u + words[inst * 3u + 1u] + pairs[inst + 1u].y * 3u + it.id;
  /* packs: koi_unorm8x4_pack and koi_float16x2_pack */
  v ^= koi_unorm8x4_pack(koi_unorm8x4_unpack(it.tint)).bits;
  v += koi_float16x2_pack(koi_f32_2_make(koi_float16x4_unpack(it.col).y, 0.5f)).bits;
  return v;
}
__vertex__ G3Out g3_ptr_vs(const G3Item *items, const unsigned *firsts, unsigned which, const unsigned *idx,
                           const koi_f32_4 *rects, const unsigned *words, const koi_u32_2 *pairs) {
  unsigned i = koi_instance_index;
  G3Out o;
  float x0 = -1.0f + 0.5f * (float)i;
  o.position = koi_f32_4_make((koi_vertex_index & 1u) != 0u ? x0 + 0.5f : x0, koi_vertex_index >= 2u ? 1.0f : -1.0f,
                              0.0f, 1.0f);
  o.v = g3_value(items, firsts, which, idx, rects, words, pairs, i);
  return o;
}
__fragment__ G3Target g3_ptr_fs(G3Out in) {
  G3Target t;
  t.v = in.v;
  return t;
}

void test_gdraw3_pointers(void) {
  G3_ONLY();
  enum { N = 4, TW = 16 };
  G3Item items[6];
  for (unsigned i = 0; i < 6; ++i) {
    items[i].col = koi_float16x4_pack(koi_f32_4_make(0.25f * (float)i, 1.5f, -2.0f, 2.0f + (float)i));
    items[i].tint = koi_unorm8x4_pack(koi_f32_4_make(1.0f, (float)(10 * i) / 255.0f, (float)(200 - i) / 255.0f, 0.5f));
    items[i].id = 1000u + i;
  }
  unsigned firsts[3] = {9, 2, 9}, idx[N] = {3, 0, 2, 1}, words[3 * N + 1], expect[N];
  koi_f32_4 rects[8];
  koi_u32_2 pairs[N + 1];
  for (unsigned i = 0; i < 8; ++i) rects[i] = koi_f32_4_make(0, 0, (float)(i * 11 + 5), 0);
  for (unsigned i = 0; i < 3 * N + 1; ++i) words[i] = 0x1000u * i + 7u;
  for (unsigned i = 0; i < N + 1; ++i) pairs[i] = koi_u32_2_make(i, 50u + i * i);
  for (unsigned i = 0; i < N; ++i) expect[i] = g3_value(items, firsts, 1, idx, rects, words, pairs, i);
  koi_dptr(G3Item) d_items;
  koi_dptr(unsigned) d_firsts, d_idx, d_words;
  koi_dptr(koi_f32_4) d_rects;
  koi_dptr(koi_u32_2) d_pairs;
  OK(koi_malloc(&d_items, sizeof items));
  OK(koi_memcpy(d_items, items, sizeof items));
  OK(koi_malloc(&d_firsts, sizeof firsts));
  OK(koi_memcpy(d_firsts, firsts, sizeof firsts));
  OK(koi_malloc(&d_idx, sizeof idx));
  OK(koi_memcpy(d_idx, idx, sizeof idx));
  OK(koi_malloc(&d_words, sizeof words));
  OK(koi_memcpy(d_words, words, sizeof words));
  OK(koi_malloc(&d_rects, sizeof rects));
  OK(koi_memcpy(d_rects, rects, sizeof rects));
  OK(koi_malloc(&d_pairs, sizeof pairs));
  OK(koi_memcpy(d_pairs, pairs, sizeof pairs));
  koi_texture *t;
  OK(koi_texture_create(koi_texture_desc(.format = KOI_FORMAT_R32_UINT, .width = TW, .height = 2), &t));
  OK(koi_draw(g3_ptr_vs, g3_ptr_fs,
              koi_draw_config(.color = {{t, .clear = 1}}, .vertex_count = 4, .instance_count = N,
                              .primitive = KOI_PRIMITIVE_TRIANGLE_STRIP),
              (d_items, d_firsts, 1u, d_idx, d_rects, d_words, d_pairs), ()));
  unsigned px[TW * 2];
  OK(koi_texture_read(t, 0, 0, px, 0));
  for (unsigned i = 0; i < N; ++i) {
    char m[32];
    snprintf(m, sizeof m, "instance %u", i);
    TEST_ASSERT_EQUAL_HEX32_MESSAGE(expect[i], px[i * (TW / N) + 1], m);
    TEST_ASSERT_EQUAL_HEX32_MESSAGE(expect[i], px[TW + i * (TW / N) + 2], m);
  }
  koi_texture_destroy(t);
  OK(koi_free(d_items));
  OK(koi_free(d_firsts));
  OK(koi_free(d_idx));
  OK(koi_free(d_words));
  OK(koi_free(d_rects));
  OK(koi_free(d_pairs));
}

/* ------------------------------------------------------------- one-layer arrays */
/* A 2D texture given to a 2D array parameter, a KOI_TEXTURE_2D_ARRAY of one
 * layer given to it and to a 2D parameter (OpenGL ES 3.0 copies a texture
 * of the other kind; the others bind a view). */
__vertex__ koi_f32_4 g3_full_vs(void) {
  unsigned i = koi_vertex_index;
  return koi_f32_4_make(i == 1u ? 3.0f : -1.0f, i == 2u ? 3.0f : -1.0f, 0.0f, 1.0f);
}
__fragment__ G3Target g3_array_fs(koi_f32_4 pos, koi_utexture2d_array a, koi_utexture2d b) {
  G3Target t;
  koi_i32_2 p = koi_i32_2_make((int)pos.x, (int)pos.y);
  t.v = koi_utexture2d_array_load(a, p, 0, 0).x * 1000u + koi_utexture2d_load(b, p, 0).x;
  return t;
}

void test_gdraw3_array1(void) {
  G3_ONLY();
  enum { AW = 4, AH = 2 };
  koi_texture *plain, *arr, *t;
  OK(koi_texture_create(koi_texture_desc(.format = KOI_FORMAT_R32_UINT, .width = AW, .height = AH), &plain));
  OK(koi_texture_create(koi_texture_desc(.dimension = KOI_TEXTURE_2D_ARRAY, .format = KOI_FORMAT_R32_UINT, .width = AW,
                                         .height = AH),
                        &arr));
  koi_texture_desc d = koi_texture_get_desc(arr);
  TEST_ASSERT_EQUAL_INT(KOI_TEXTURE_2D_ARRAY, d.dimension);
  TEST_ASSERT_EQUAL_UINT(1, d.depth_or_layers);
  unsigned a[AW * AH], b[AW * AH], px[AW * AH];
  for (unsigned i = 0; i < AW * AH; ++i) a[i] = i + 1, b[i] = 10 * i + 3;
  OK(koi_texture_write(plain, 0, 0, a, 0));
  OK(koi_texture_write(arr, 0, 0, b, 0));
  OK(koi_texture_create(koi_texture_desc(.format = KOI_FORMAT_R32_UINT, .width = AW, .height = AH), &t));
  /* the plain texture as the array, the array as the plain one */
  OK(koi_draw(g3_full_vs, g3_array_fs, koi_draw_config(.color = {{t}}, .vertex_count = 3), (), (plain, arr)));
  OK(koi_texture_read(t, 0, 0, px, 0));
  for (unsigned i = 0; i < AW * AH; ++i) TEST_ASSERT_EQUAL_UINT(a[i] * 1000u + b[i], px[i]);
  /* and the other way: each as its own kind; then written again (the copy is made again) */
  for (unsigned i = 0; i < AW * AH; ++i) a[i] += 100;
  OK(koi_texture_write(plain, 0, 0, a, 0));
  OK(koi_draw(g3_full_vs, g3_array_fs, koi_draw_config(.color = {{t}}, .vertex_count = 3), (), (arr, plain)));
  OK(koi_texture_read(t, 0, 0, px, 0));
  for (unsigned i = 0; i < AW * AH; ++i) TEST_ASSERT_EQUAL_UINT(b[i] * 1000u + a[i], px[i]);
  OK(koi_draw(g3_full_vs, g3_array_fs, koi_draw_config(.color = {{t}}, .vertex_count = 3), (), (plain, plain)));
  OK(koi_texture_read(t, 0, 0, px, 0));
  for (unsigned i = 0; i < AW * AH; ++i) TEST_ASSERT_EQUAL_UINT(a[i] * 1000u + a[i], px[i]);
  koi_texture_destroy(t);
  koi_texture_destroy(arr);
  koi_texture_destroy(plain);
}

/* A clear of a 2D array clears every layer, as draws see them: after
 * writes and a draw into layer 2, with a host copy (storage usage: OpenGL ES uploads it
 * again) and without. */
__fragment__ G3Target g3_const_fs(koi_f32_4 pos, unsigned v) {
  G3Target t;
  t.v = v;
  return t;
}
__fragment__ G3Target g3_layer_fs(koi_f32_4 pos, koi_utexture2d_array a, unsigned layer) {
  G3Target t;
  t.v = koi_utexture2d_array_load(a, koi_i32_2_make((int)pos.x, (int)pos.y), layer, 0).x;
  return t;
}

void test_gdraw3_array_clear(void) {
  G3_ONLY();
  enum { L = 3, AW = 4, AH = 2 };
  for (int storage = 0; storage < 2; ++storage) {
    koi_texture *a, *t;
    OK(koi_texture_create(koi_texture_desc(.format = KOI_FORMAT_R32_UINT, .width = AW, .height = AH,
                                           .depth_or_layers = L,
                                           .usage = KOI_TEXTURE_USAGE_SAMPLED | KOI_TEXTURE_USAGE_RENDER_TARGET |
                                                    (storage ? KOI_TEXTURE_USAGE_STORAGE : 0)),
                          &a));
    OK(koi_texture_create(koi_texture_desc(.format = KOI_FORMAT_R32_UINT, .width = AW, .height = AH), &t));
    unsigned fill[AW * AH];
    for (uint32_t l = 0; l < L; ++l) {
      for (int i = 0; i < AW * AH; ++i) fill[i] = 40u + l;
      OK(koi_texture_write(a, 0, l, fill, 0));
    }
    OK(koi_draw(g3_full_vs, g3_const_fs, koi_draw_config(.color = {{a, .layer = 2}}, .vertex_count = 3), (), (55u)));
    koi_clear_value v = {{7, 0, 0, 0}, 0, 0};
    OK(koi_texture_clear(a, &v));
    unsigned px[AW * AH];
    for (uint32_t l = 0; l < L; ++l) {
      OK(koi_draw(g3_full_vs, g3_layer_fs, koi_draw_config(.color = {{t}}, .vertex_count = 3), (), (a, l)));
      OK(koi_texture_read(t, 0, 0, px, 0));
      char m[48];
      snprintf(m, sizeof m, "layer %u, %s", l, storage ? "storage" : "sampled");
      for (int i = 0; i < AW * AH; ++i) TEST_ASSERT_EQUAL_UINT32_MESSAGE(7u, px[i], m);
    }
    koi_texture_destroy(t);
    koi_texture_destroy(a);
  }
}

/* Draws to each layer of a 2D array and to each level of a mipmapped
 * texture (Vulkan: a view of that level and layer), each read back alone. */
void test_gdraw3_layers_and_levels(void) {
  G3_ONLY();
  enum { L = 3, AW = 8, AH = 4, LV = 3 };
  koi_texture *a, *m;
  OK(koi_texture_create(koi_texture_desc(.format = KOI_FORMAT_R32_UINT, .width = AW, .height = AH,
                                         .depth_or_layers = L,
                                         .usage = KOI_TEXTURE_USAGE_SAMPLED | KOI_TEXTURE_USAGE_RENDER_TARGET),
                        &a));
  OK(koi_texture_create(koi_texture_desc(.format = KOI_FORMAT_R32_UINT, .width = AW, .height = AH, .mip_levels = LV,
                                         .usage = KOI_TEXTURE_USAGE_SAMPLED | KOI_TEXTURE_USAGE_RENDER_TARGET),
                        &m));
  for (uint32_t l = 0; l < L; ++l)
    OK(koi_draw(g3_full_vs, g3_const_fs, koi_draw_config(.color = {{a, .layer = l}}, .vertex_count = 3), (),
                (10u + l)));
  for (uint32_t l = 0; l < LV; ++l)
    OK(koi_draw(g3_full_vs, g3_const_fs, koi_draw_config(.color = {{m, .level = l}}, .vertex_count = 3), (),
                (20u + l)));
  unsigned px[AW * AH];
  char msg[32];
  for (uint32_t l = 0; l < L; ++l) {
    memset(px, 0, sizeof px);
    OK(koi_texture_read(a, 0, l, px, 0));
    snprintf(msg, sizeof msg, "layer %u", l);
    for (int i = 0; i < AW * AH; ++i) TEST_ASSERT_EQUAL_UINT32_MESSAGE(10u + l, px[i], msg);
  }
  for (uint32_t l = 0; l < LV; ++l) {
    memset(px, 0, sizeof px);
    OK(koi_texture_read(m, l, 0, px, 0));
    snprintf(msg, sizeof msg, "level %u", l);
    for (int i = 0; i < (AW >> l) * (AH >> l); ++i) TEST_ASSERT_EQUAL_UINT32_MESSAGE(20u + l, px[i], msg);
  }
  koi_texture_destroy(m);
  koi_texture_destroy(a);
}
