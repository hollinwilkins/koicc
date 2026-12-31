/* Compressed textures: BC, ETC2 and EAC, and ASTC blocks written with
 * koi_texture_write, sampled in draws into an rgba8unorm target (and loaded
 * by kernels where kernels run on the GPU), read back, and wrapped from the
 * backend's own texture (koi_texture_from_*). The blocks are made here in
 * modes whose decoded colors are exact: BC1 to BC5 endpoints, BC7 mode 6
 * endpoints, ETC2 individual mode with one modifier, EAC with multiplier 0
 * and ASTC void-extent (constant color) blocks. Each format runs where
 * koi_format_supported says the device has it; the CPU runtime has none. */
#include "koitest.h"
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* ------------------------------------------------------------- shaders */
typedef struct {
  koi_f32_4 pos __position__;
} CxVaryings;

__vertex__ CxVaryings cx_vs(void) {
  int i = (int)koi_vertex_index;
  float x = i == 1 ? 2.0f : 0.0f, y = i == 2 ? 2.0f : 0.0f;
  CxVaryings o;
  o.pos = koi_f32_4_make(x * 2.0f - 1.0f, 1.0f - y * 2.0f, 0.5f, 1.0f);
  return o;
}
/* Each pixel samples its texel's center (nearest). */
__fragment__ koi_f32_4 cx_fs(CxVaryings in, koi_texture2d t, koi_sampler s, float w, float h) {
  return koi_texture2d_sample(t, s, koi_f32_2_make(in.pos.x / w, in.pos.y / h));
}
/* ... through a 2D array parameter (a 2D texture's layer 0) */
__fragment__ koi_f32_4 cx_afs(CxVaryings in, koi_texture2d_array t, koi_sampler s, float w, float h) {
  return koi_texture2d_array_sample(t, s, koi_f32_2_make(in.pos.x / w, in.pos.y / h), 0);
}
__compute__ koi_workgroup_size(8, 8, 1) void cx_load(koi_texture2d t, float *out, int w, int h, int level) {
  int x = (int)koi_global_id.x, y = (int)koi_global_id.y;
  if (x >= w || y >= h) return;
  koi_f32_4 v = koi_texture2d_load(t, koi_i32_2_make(x, y), level);
  int i = (y * w + x) * 4;
  out[i] = v.x, out[i + 1] = v.y, out[i + 2] = v.z, out[i + 3] = v.w;
}
__compute__ koi_workgroup_size(1, 1, 1) void cx_store(__texture_format__(rgba8unorm) koi_storage_texture2d t) {
  koi_storage_texture2d_store(t, koi_i32_2_make(0, 0), koi_f32_4_make(1.0f, 0.0f, 0.0f, 1.0f));
}

/* ------------------------------------------------------------- blocks */
/* Bits written least significant first, as BC7 and ASTC lay them out. */
static void cx_bits(unsigned char *b, unsigned *pos, unsigned n, unsigned v) {
  for (unsigned i = 0; i < n; ++i, ++*pos)
    if (v >> i & 1) b[*pos / 8] |= (unsigned char)(1u << (*pos % 8));
}
/* A texel of a 2-color checker in a block: 0 or 1. */
static int cx_checker(int x, int y) { return (x + y) & 1; }
static void cx_rgb565(unsigned c, unsigned char *o) {
  unsigned r = c >> 11 & 31, g = c >> 5 & 63, b = c & 31;
  o[0] = (unsigned char)(r << 3 | r >> 2), o[1] = (unsigned char)(g << 2 | g >> 4), o[2] = (unsigned char)(b << 3 | b >> 2);
}
/* BC1's color block (4-color mode: c0 > c1): the checker of c0 and c1. */
static void cx_bc1(unsigned char *b, unsigned c0, unsigned c1) {
  b[0] = (unsigned char)c0, b[1] = (unsigned char)(c0 >> 8), b[2] = (unsigned char)c1, b[3] = (unsigned char)(c1 >> 8);
  for (int y = 0; y < 4; ++y) {
    unsigned row = 0;
    for (int x = 0; x < 4; ++x) row |= (unsigned)cx_checker(x, y) << (2 * x);
    b[4 + y] = (unsigned char)row;
  }
}
/* BC4's block (also BC3's alpha and BC5's channels): the checker of r0 and r1. */
static void cx_bc4(unsigned char *b, unsigned r0, unsigned r1) {
  memset(b, 0, 8);
  b[0] = (unsigned char)r0, b[1] = (unsigned char)r1;
  unsigned pos = 16;
  for (int y = 0; y < 4; ++y)
    for (int x = 0; x < 4; ++x) cx_bits(b, &pos, 3, (unsigned)cx_checker(x, y));
}
/* BC7 mode 6: 7-bit endpoint channels with p-bits of 1 (so (c << 1) | 1),
 * indices 0 (the first endpoint) and 15 (the second) in the checker. */
static void cx_bc7(unsigned char *b, const unsigned e0[4], const unsigned e1[4]) {
  memset(b, 0, 16);
  unsigned pos = 0;
  cx_bits(b, &pos, 7, 1u << 6); /* mode 6 */
  for (int ch = 0; ch < 4; ++ch) {
    cx_bits(b, &pos, 7, e0[ch]);
    cx_bits(b, &pos, 7, e1[ch]);
  }
  cx_bits(b, &pos, 1, 1);
  cx_bits(b, &pos, 1, 1);
  for (int i = 0; i < 16; ++i) cx_bits(b, &pos, i ? 4 : 3, cx_checker(i % 4, i / 4) ? 15u : 0u);
}
/* ETC2's (ETC1's) individual mode: one 4-bit color for the block, modifier
 * table 0, every pixel's index 2 (-2): each channel c * 17 - 2, clamped. */
static void cx_etc2(unsigned char *b, unsigned r, unsigned g, unsigned bl) {
  b[0] = (unsigned char)(r << 4 | r), b[1] = (unsigned char)(g << 4 | g), b[2] = (unsigned char)(bl << 4 | bl);
  b[3] = 0;                 /* tables 0 and 0, individual, no flip */
  b[4] = b[5] = 0xFF;       /* indices' high bits */
  b[6] = b[7] = 0;          /* and low bits */
}
static unsigned cx_etc2_ch(unsigned c) { return c * 17 >= 2 ? c * 17 - 2 : 0; }
/* EAC (R11 and ETC2's alpha) with multiplier 0: the base everywhere. */
static void cx_eac(unsigned char *b, unsigned base) {
  memset(b, 0, 8);
  b[0] = (unsigned char)base;
}
/* R11's value for base (multiplier 0): (base * 8 + 4) / 2047, in 8 bits. */
static unsigned cx_r11(unsigned base) { return (unsigned)(((base * 8 + 4) * 255.0 / 2047.0) + 0.5); }
/* ASTC's void-extent block: one RGBA (each n * 257, exactly n / 255). */
static void cx_astc(unsigned char *b, const unsigned char c[4]) {
  static const unsigned char head[8] = {0xFC, 0xFD, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF};
  memcpy(b, head, 8);
  for (int i = 0; i < 4; ++i) b[8 + 2 * i] = b[9 + 2 * i] = c[i]; /* n * 257 = (n << 8) | n */
}

/* ------------------------------------------------------------- cases */
/* A texture of 2x2 blocks and the colors it decodes to. */
typedef struct {
  koi_format format;
  uint32_t w, h;
  unsigned char *blocks;
  size_t size;
  unsigned char *expect; /* w * h * 4 */
} CxCase;

static void cx_px(CxCase *k, uint32_t x, uint32_t y, unsigned r, unsigned g, unsigned b, unsigned a) {
  unsigned char *p = k->expect + (y * k->w + x) * 4;
  p[0] = (unsigned char)r, p[1] = (unsigned char)g, p[2] = (unsigned char)b, p[3] = (unsigned char)a;
}
static CxCase cx_case(koi_format f) {
  CxCase k = {f, 0, 0, NULL, 0, NULL};
  uint32_t bw, bh;
  unsigned bytes = koi_format_block(f, &bw, &bh);
  k.w = 2 * bw, k.h = 2 * bh, k.size = 4 * bytes;
  k.blocks = calloc(1, k.size);
  k.expect = calloc(4, (size_t)k.w * k.h);
  static const unsigned c565[4][2] = {{0xF800, 0x001F}, {0x07E0, 0x001F}, {0xFFFF, 0x0000}, {0xF81F, 0x07E0}};
  for (int blk = 0; blk < 4; ++blk) {
    unsigned char *b = k.blocks + blk * bytes;
    uint32_t ox = (blk % 2) * bw, oy = (blk / 2) * bh;
    unsigned r0 = 40u + 60u * blk, r1 = 250u - 50u * blk; /* BC4 and BC5's endpoints */
    for (uint32_t y = 0; y < bh; ++y)
      for (uint32_t x = 0; x < bw; ++x) {
        int c = cx_checker((int)x, (int)y);
        unsigned char rgb[3];
        switch (f) {
        case KOI_FORMAT_BC1_RGBA_UNORM:
          cx_rgb565(c565[blk][c], rgb);
          cx_px(&k, ox + x, oy + y, rgb[0], rgb[1], rgb[2], 255);
          break;
        case KOI_FORMAT_BC2_RGBA_UNORM: /* explicit alpha: texel i's nibble i % 16 */
          cx_rgb565(c565[blk][c], rgb);
          cx_px(&k, ox + x, oy + y, rgb[0], rgb[1], rgb[2], ((y * 4 + x + blk) % 16) * 17);
          break;
        case KOI_FORMAT_BC3_RGBA_UNORM:
          cx_rgb565(c565[blk][c], rgb);
          cx_px(&k, ox + x, oy + y, rgb[0], rgb[1], rgb[2], c ? r1 : r0);
          break;
        case KOI_FORMAT_BC4_R_UNORM: cx_px(&k, ox + x, oy + y, c ? r1 : r0, 0, 0, 255); break;
        case KOI_FORMAT_BC5_RG_UNORM: cx_px(&k, ox + x, oy + y, c ? r1 : r0, c ? r0 : r1, 0, 255); break;
        case KOI_FORMAT_BC7_RGBA_UNORM: {
          unsigned v0 = 127u - 30u * blk, v1 = 10u + 20u * blk;
          unsigned e[2][4] = {{v0, v1, 64, 127}, {v1, 64, v0, 100}};
          const unsigned *ep = e[c];
          cx_px(&k, ox + x, oy + y, ep[0] << 1 | 1, ep[1] << 1 | 1, ep[2] << 1 | 1, ep[3] << 1 | 1);
          break;
        }
        case KOI_FORMAT_ETC2_RGB8_UNORM:
          cx_px(&k, ox + x, oy + y, cx_etc2_ch(15u - 4u * blk), cx_etc2_ch(3u * blk + 1), cx_etc2_ch(9), 255);
          break;
        case KOI_FORMAT_ETC2_RGBA8_UNORM:
          cx_px(&k, ox + x, oy + y, cx_etc2_ch(15u - 4u * blk), cx_etc2_ch(3u * blk + 1), cx_etc2_ch(9), 64u * blk + 30);
          break;
        case KOI_FORMAT_EAC_R11_UNORM: cx_px(&k, ox + x, oy + y, cx_r11(70u * blk + 20), 0, 0, 255); break;
        case KOI_FORMAT_EAC_RG11_UNORM:
          cx_px(&k, ox + x, oy + y, cx_r11(70u * blk + 20), cx_r11(230u - 60u * blk), 0, 255);
          break;
        default: { /* ASTC */
          unsigned char col[4] = {(unsigned char)(255 - 60 * blk), (unsigned char)(30 + 70 * blk), 128,
                                  (unsigned char)(200 + 10 * blk)};
          cx_px(&k, ox + x, oy + y, col[0], col[1], col[2], col[3]);
        }
        }
      }
    switch (f) {
    case KOI_FORMAT_BC1_RGBA_UNORM: cx_bc1(b, c565[blk][0], c565[blk][1]); break;
    case KOI_FORMAT_BC2_RGBA_UNORM:
      for (int i = 0; i < 16; i += 2)
        b[i / 2] = (unsigned char)(((i + blk) % 16) | ((i + 1 + blk) % 16) << 4);
      cx_bc1(b + 8, c565[blk][0], c565[blk][1]);
      break;
    case KOI_FORMAT_BC3_RGBA_UNORM:
      cx_bc4(b, r0, r1);
      cx_bc1(b + 8, c565[blk][0], c565[blk][1]);
      break;
    case KOI_FORMAT_BC4_R_UNORM: cx_bc4(b, r0, r1); break;
    case KOI_FORMAT_BC5_RG_UNORM:
      cx_bc4(b, r0, r1);
      cx_bc4(b + 8, r1, r0);
      break;
    case KOI_FORMAT_BC7_RGBA_UNORM: {
      unsigned v0 = 127u - 30u * blk, v1 = 10u + 20u * blk;
      unsigned e0[4] = {v0, v1, 64, 127}, e1[4] = {v1, 64, v0, 100};
      cx_bc7(b, e0, e1);
      break;
    }
    case KOI_FORMAT_ETC2_RGB8_UNORM: cx_etc2(b, 15u - 4u * blk, 3u * blk + 1, 9); break;
    case KOI_FORMAT_ETC2_RGBA8_UNORM:
      cx_eac(b, 64u * blk + 30);
      cx_etc2(b + 8, 15u - 4u * blk, 3u * blk + 1, 9);
      break;
    case KOI_FORMAT_EAC_R11_UNORM: cx_eac(b, 70u * blk + 20); break;
    case KOI_FORMAT_EAC_RG11_UNORM:
      cx_eac(b, 70u * blk + 20);
      cx_eac(b + 8, 230u - 60u * blk);
      break;
    default: {
      unsigned char col[4] = {(unsigned char)(255 - 60 * blk), (unsigned char)(30 + 70 * blk), 128,
                              (unsigned char)(200 + 10 * blk)};
      cx_astc(b, col);
    }
    }
  }
  return k;
}
static void cx_free(CxCase *k) {
  free(k->blocks);
  free(k->expect);
}

static const koi_format cx_formats[] = {
    KOI_FORMAT_BC1_RGBA_UNORM,  KOI_FORMAT_BC2_RGBA_UNORM,   KOI_FORMAT_BC3_RGBA_UNORM, KOI_FORMAT_BC4_R_UNORM,
    KOI_FORMAT_BC5_RG_UNORM,    KOI_FORMAT_BC7_RGBA_UNORM,   KOI_FORMAT_ETC2_RGB8_UNORM, KOI_FORMAT_ETC2_RGBA8_UNORM,
    KOI_FORMAT_EAC_R11_UNORM,   KOI_FORMAT_EAC_RG11_UNORM,   KOI_FORMAT_ASTC_4X4_UNORM, KOI_FORMAT_ASTC_5X4_UNORM,
    KOI_FORMAT_ASTC_8X8_UNORM,  KOI_FORMAT_ASTC_10X6_UNORM,  KOI_FORMAT_ASTC_12X12_UNORM,
};
#define CX_NFORMATS (sizeof cx_formats / sizeof *cx_formats)

static int cx_gl(void) {
  koi_backend b = koi_context_get_backend(NULL);
  return b == KOI_BACKEND_GLES20 || b == KOI_BACKEND_GLES30;
}

/* The backend's own texture of t, wrapped (koi_texture_from_*). */
static koi_result cx_wrap(koi_texture *t, koi_texture **out) {
  switch (koi_context_get_backend(NULL)) {
#ifdef KOI_WEBGPU
  case KOI_BACKEND_WEBGPU: return koi_texture_from_koiw(koi_texture_get_koiw(t), out);
#endif
#ifdef KOI_VULKAN
  case KOI_BACKEND_VULKAN: {
    koiv_texture v = koi_texture_get_koiv(t);
    return koi_texture_from_koiv(&v, out);
  }
#endif
#ifdef KOI_METAL
  case KOI_BACKEND_METAL: {
    koim_texture m = koi_texture_get_koim(t);
    return koi_texture_from_koim(&m, out);
  }
#endif
#ifdef KOI_D3D12
  case KOI_BACKEND_D3D12: {
    koid12_texture d = koi_texture_get_koid12(t);
    return koi_texture_from_koid12(&d, out);
  }
#endif
#ifdef KOI_D3D11
  case KOI_BACKEND_D3D11: return koi_texture_from_koid11(koi_texture_get_koid11(t).resource, koi_texture_get_desc(t).format, out);
#endif
#ifdef KOI__GL
  case KOI_BACKEND_GLES20: case KOI_BACKEND_GLES30: {
    koigles20_texture g = koi_texture_get_koigles20(t);
    return koi_texture_from_koigles20(&g, out);
  }
#endif
  default: return KOI_ERROR_UNSUPPORTED;
  }
}

/* Draws t into an rgba8unorm target and compares it with k's colors (to 1);
 * array: through a 2D array parameter. */
static void cx_draw_check2(const CxCase *k, koi_texture *t, koi_sampler s, const char *what, int array) {
  koi_texture *rt;
  OK(koi_texture_create(koi_texture_desc(.width = k->w, .height = k->h), &rt));
  if (array)
    OK(koi_draw(cx_vs, cx_afs, koi_draw_config(.color = {{rt}}, .vertex_count = 3), (),
                (t, s, (float)k->w, (float)k->h)));
  else
    OK(koi_draw(cx_vs, cx_fs, koi_draw_config(.color = {{rt}}, .vertex_count = 3), (),
                (t, s, (float)k->w, (float)k->h)));
  unsigned char *img = malloc((size_t)k->w * k->h * 4);
  OK(koi_texture_read(rt, 0, 0, img, 0));
  for (uint32_t i = 0; i < k->w * k->h * 4; ++i)
    if (abs((int)img[i] - (int)k->expect[i]) > 1) {
      char m[200];
      uint32_t p = i / 4;
      snprintf(m, sizeof m, "%s %s: pixel (%u, %u) channel %u is %d, expected %d", koi_format_name(k->format), what,
               p % k->w, p / k->w, i % 4, img[i], k->expect[i]);
      free(img);
      koi_texture_destroy(rt);
      TEST_FAIL_MESSAGE(m);
    }
  free(img);
  koi_texture_destroy(rt);
}
static void cx_draw_check(const CxCase *k, koi_texture *t, koi_sampler s, const char *what) {
  cx_draw_check2(k, t, s, what, 0);
}

/* ------------------------------------------------------------- tests */
void test_compressed_formats(void) {
  uint32_t bw = 0, bh = 0;
  CHECK(koi_format_block(KOI_FORMAT_BC7_RGBA_UNORM, &bw, &bh) == 16 && bw == 4 && bh == 4);
  CHECK(koi_format_block(KOI_FORMAT_ASTC_10X6_UNORM_SRGB, &bw, &bh) == 16 && bw == 10 && bh == 6);
  CHECK(koi_format_block(KOI_FORMAT_EAC_R11_SNORM, &bw, NULL) == 8 && bw == 4);
  CHECK(koi_format_block(KOI_FORMAT_RGBA8_UNORM, &bw, &bh) == 0 && bw == 1 && bh == 1);
  CHECK(koi_format_size(KOI_FORMAT_BC1_RGBA_UNORM) == 8 && koi_format_size(KOI_FORMAT_ASTC_12X12_UNORM) == 16);
  TEST_ASSERT_EQUAL_STRING("bc6h-rgb-ufloat", koi_format_name(KOI_FORMAT_BC6H_RGB_UFLOAT));
  TEST_ASSERT_EQUAL_STRING("etc2-rgb8a1unorm-srgb", koi_format_name(KOI_FORMAT_ETC2_RGB8A1_UNORM_SRGB));
  TEST_ASSERT_EQUAL_STRING("astc-12x12-unorm-srgb", koi_format_name(KOI_FORMAT_ASTC_12X12_UNORM_SRGB));
  koi_backend be = koi_context_get_backend(NULL);
  if (be == KOI_BACKEND_CPU) {
    koi_texture *t = NULL;
    EXPECT(KOI_ERROR_UNSUPPORTED, koi_format_supported(KOI_FORMAT_BC1_RGBA_UNORM));
    EXPECT(KOI_ERROR_UNSUPPORTED, koi_texture_create(koi_texture_desc(.width = 4, .height = 4,
                                                                      .format = KOI_FORMAT_ASTC_4X4_UNORM), &t));
  }
  if (be == KOI_BACKEND_D3D12 || be == KOI_BACKEND_D3D11) /* (no DXGI formats for these) */
    EXPECT(KOI_ERROR_UNSUPPORTED, koi_format_supported(KOI_FORMAT_ETC2_RGB8_UNORM));
  /* Every format answers. */
  for (int f = KOI_FORMAT_BC1_RGBA_UNORM; f < KOI_FORMAT_COUNT; ++f) {
    koi_result r = koi_format_supported((koi_format)f);
    CHECK(r == KOI_SUCCESS || r == KOI_ERROR_UNSUPPORTED);
  }
}

/* Each supported format: written, drawn, loaded by kernels, read back and
 * wrapped. */
void test_compressed_sample(void) {
  if (koi_context_get_backend(NULL) == KOI_BACKEND_CPU) TEST_IGNORE_MESSAGE("no compressed textures on the CPU runtime");
  koi_sampler s;
  OK(koi_sampler_create(NULL, &s));
  int ran = 0;
  char none[512] = "";
  for (unsigned i = 0; i < CX_NFORMATS; ++i) {
    koi_format f = cx_formats[i];
    if (koi_format_supported(f) != KOI_SUCCESS) {
      size_t n = strlen(none);
      snprintf(none + n, sizeof none - n, "%s%s", n ? ", " : "", koi_format_name(f));
      continue;
    }
    ++ran;
    CxCase k = cx_case(f);
    koi_texture *t;
    OK(koi_texture_create(koi_texture_desc(.width = k.w, .height = k.h, .format = f), &t));
    koi_texture_desc d = koi_texture_get_desc(t);
    CHECK(d.usage == KOI_TEXTURE_USAGE_SAMPLED);
    OK(koi_texture_write(t, 0, 0, k.blocks, 0));
    cx_draw_check(&k, t, s, "drawn");
    /* Read back: the blocks as written (OpenGL ES can't read them). */
    unsigned char *back = calloc(1, k.size);
    koi_result r = koi_texture_read(t, 0, 0, back, 0);
    if (cx_gl()) CHECK(r == KOI_ERROR_UNSUPPORTED);
    else {
      OK(r);
      CHECK(memcmp(back, k.blocks, k.size) == 0);
    }
    free(back);
    /* Kernels: on the GPU they load the decoded texels; OpenGL ES's run on
     * the host, which can't. */
    koi_dptr(float) out;
    OK(koi_malloc(&out, (size_t)k.w * k.h * 4 * sizeof(float)));
    if (cx_gl())
      EXPECT(KOI_ERROR_UNSUPPORTED, koi_launch(cx_load, koi_dim3_make((k.w + 7) / 8, (k.h + 7) / 8, 1), t, out,
                                               (int)k.w, (int)k.h, 0));
    else {
      OK(koi_launch(cx_load, koi_dim3_make((k.w + 7) / 8, (k.h + 7) / 8, 1), t, out, (int)k.w, (int)k.h, 0));
      float *v = malloc((size_t)k.w * k.h * 4 * sizeof(float));
      OK(koi_memcpy(v, out, (size_t)k.w * k.h * 4 * sizeof(float)));
      for (uint32_t j = 0; j < k.w * k.h * 4; ++j)
        if (v[j] * 255.0f < k.expect[j] - 1.0f || v[j] * 255.0f > k.expect[j] + 1.0f) {
          char m[160];
          snprintf(m, sizeof m, "%s loaded: texel %u channel %u is %g, expected %d / 255", koi_format_name(f), j / 4,
                   j % 4, v[j], k.expect[j]);
          TEST_FAIL_MESSAGE(m);
        }
      free(v);
    }
    OK(koi_free(out));
    /* The backend's texture, wrapped: the same format, sampled the same. */
    koi_texture *w;
    OK(cx_wrap(t, &w));
    CHECK(koi_texture_get_desc(w).format == f);
    cx_draw_check(&k, w, s, "wrapped");
    /* Through a 2D array parameter: the texture's copy or view of the other
     * kind (OpenGL ES: copied block for block, which WebGL 2 can't) */
    int arrays = koi_context_get_backend(NULL) != KOI_BACKEND_GLES20; /* (OpenGL ES 2.0 has none) */
#ifdef __EMSCRIPTEN__
    arrays = arrays && !cx_gl();
#endif
    if (arrays) {
      cx_draw_check2(&k, t, s, "through a 2D array parameter", 1);
      cx_draw_check2(&k, w, s, "wrapped, through a 2D array parameter", 1);
    }
    koi_texture_destroy(w);
    koi_texture_destroy(t);
    cx_free(&k);
  }
  koi_sampler_destroy(s);
  if (!ran) TEST_IGNORE_MESSAGE("the device has none of the compressed formats tested");
  if (none[0]) printf("compressed: not on this device: %s\n", none);
}

/* Mip levels smaller than a block, and an extent of whole blocks. */
void test_compressed_levels(void) {
  if (koi_context_get_backend(NULL) == KOI_BACKEND_CPU) TEST_IGNORE_MESSAGE("no compressed textures on the CPU runtime");
  koi_format f = KOI_FORMAT_COUNT;
  for (unsigned i = 0; i < CX_NFORMATS && f == KOI_FORMAT_COUNT; ++i)
    if (cx_formats[i] == KOI_FORMAT_BC1_RGBA_UNORM || cx_formats[i] == KOI_FORMAT_ETC2_RGB8_UNORM ||
        cx_formats[i] == KOI_FORMAT_ASTC_4X4_UNORM)
      if (koi_format_supported(cx_formats[i]) == KOI_SUCCESS) f = cx_formats[i];
  if (f == KOI_FORMAT_COUNT) TEST_IGNORE_MESSAGE("no 4x4 compressed format here");
  CxCase k = cx_case(f); /* 8x8: 2x2 blocks */
  koi_texture *t;
  OK(koi_texture_create(koi_texture_desc(.width = 8, .height = 8, .mip_levels = 4, .format = f), &t));
  unsigned bytes = koi_format_size(f);
  /* Level 0 a block at a time (the extent), levels 1 (4x4), 2 (2x2) and 3
   * (1x1) one block each. */
  for (int b = 0; b < 4; ++b)
    OK(koi_texture_write_extent(t, 0, 0, koi_texture_extent(.x = (b % 2) * 4, .y = (b / 2) * 4, .width = 4, .height = 4),
                                k.blocks + b * bytes, 0));
  for (uint32_t l = 1; l < 4; ++l) OK(koi_texture_write(t, l, 0, k.blocks + (l % 4) * bytes, 0));
  koi_sampler s;
  OK(koi_sampler_create(NULL, &s));
  cx_draw_check(&k, t, s, "by blocks");
  koi_sampler_destroy(s);
  if (!cx_gl()) {
    unsigned char back[16];
    OK(koi_texture_read(t, 2, 0, back, 0));
    CHECK(memcmp(back, k.blocks + 2 * bytes, bytes) == 0);
    /* Level 3's texel (its block's first) through a kernel. */
    koi_dptr(float) out;
    OK(koi_malloc(&out, 4 * sizeof(float)));
    OK(koi_launch(cx_load, koi_dim3_make(1, 1, 1), t, out, 1, 1, 3));
    float v[4];
    OK(koi_memcpy(v, out, sizeof v));
    const unsigned char *e = k.expect + (4 * k.w + 4) * 4; /* block 3's texel (0, 0) */
    for (int c = 0; c < 4; ++c) CHECK(v[c] * 255.0f >= e[c] - 1.0f && v[c] * 255.0f <= e[c] + 1.0f);
    OK(koi_free(out));
  }
  /* Not on a block's corner, or not whole blocks inside the level. */
  EXPECT(KOI_ERROR_INVALID_VALUE,
         koi_texture_write_extent(t, 0, 0, koi_texture_extent(.x = 2, .width = 4, .height = 4), k.blocks, 0));
  EXPECT(KOI_ERROR_INVALID_VALUE,
         koi_texture_write_extent(t, 0, 0, koi_texture_extent(.width = 3, .height = 4), k.blocks, 0));
  koi_texture_destroy(t);
  cx_free(&k);
}

/* Compressed textures are sampled only. */
void test_compressed_errors(void) {
  if (koi_context_get_backend(NULL) == KOI_BACKEND_CPU) TEST_IGNORE_MESSAGE("no compressed textures on the CPU runtime");
  koi_format f = KOI_FORMAT_COUNT;
  for (unsigned i = 0; i < CX_NFORMATS && f == KOI_FORMAT_COUNT; ++i)
    if (koi_format_supported(cx_formats[i]) == KOI_SUCCESS) f = cx_formats[i];
  if (f == KOI_FORMAT_COUNT) TEST_IGNORE_MESSAGE("the device has none of the compressed formats tested");
  uint32_t bw, bh;
  koi_format_block(f, &bw, &bh);
  koi_texture *t = NULL;
  EXPECT(KOI_ERROR_INVALID_VALUE, koi_texture_create(koi_texture_desc(.width = bw, .height = bh, .format = f,
                                                                      .usage = KOI_TEXTURE_USAGE_RENDER_TARGET), &t));
  EXPECT(KOI_ERROR_INVALID_VALUE, koi_texture_create(koi_texture_desc(.width = bw, .height = bh, .format = f,
                                                                      .usage = KOI_TEXTURE_USAGE_SAMPLED |
                                                                               KOI_TEXTURE_USAGE_STORAGE), &t));
  EXPECT(KOI_ERROR_UNSUPPORTED, koi_texture_create(koi_texture_desc(.dimension = KOI_TEXTURE_3D, .width = bw,
                                                                    .height = bh, .depth_or_layers = 2, .format = f), &t));
  OK(koi_texture_create(koi_texture_desc(.width = bw, .height = bh, .format = f), &t));
  EXPECT(KOI_ERROR_INVALID_VALUE, koi_texture_clear(t, NULL));
  koi_texture *src;
  koi_sampler s;
  OK(koi_texture_create(koi_texture_desc(.width = bw, .height = bh, .format = f), &src));
  OK(koi_sampler_create(NULL, &s));
  EXPECT(KOI_ERROR_INVALID_VALUE,
         koi_draw(cx_vs, cx_fs, koi_draw_config(.color = {{t}}, .vertex_count = 3), (), (src, s, 1.0f, 1.0f)));
  koi_sampler_destroy(s);
  koi_texture_destroy(src);
  if (!cx_gl()) EXPECT(KOI_ERROR_INVALID_VALUE, koi_launch(cx_store, koi_dim3_make(1, 1, 1), t));
  koi_texture_destroy(t);
}
