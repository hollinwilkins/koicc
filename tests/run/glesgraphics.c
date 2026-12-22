/* The OpenGL ES 2.0 API's graphics (M25): koigles20_draw into textures
 * (koigles20_texture ones and raw GL texture names), read back and checked.
 * Covers generic shaders and __koigles20_ shaders, uniforms (by-value
 * parameters and pointers read at constant indices), vertex pulling (data
 * textures), hardware attributes with instancing and indices, vertex data
 * written by kernels (which run on the CPU), sampled 2D and cube textures,
 * depth, depth-only draws, blending, stencil, several targets, viewports
 * and scissors, culling, built-ins, and shaders OpenGL ES 2.0 can't run.
 * Ignored unless the context is an OpenGL ES 2.0 one. */
#include "koitest.h"
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define W 16
#define H 16

/* OpenGL ES's enum values (Koi's header doesn't include GL's). */
enum {
  GL_FRONT = 0x0404, GL_BACK = 0x0405, GL_EQUAL = 0x0202, GL_GREATER = 0x0204, GL_REPLACE = 0x1E01,
  GL_LINEAR = 0x2601, GL_REPEAT = 0x2901, GL_DEPTH_COMPONENT16 = 0x81A5, GL_STENCIL_INDEX8 = 0x8D48,
  GL_DEPTH24_STENCIL8_OES = 0x88F0, GL_UNSIGNED_INT = 0x1405
};

/* ------------------------------------------------------------- shaders */
typedef struct {
  koi_f32_4 pos __position__;
  koi_f32_2 uv;
} GgVaryings;

/* A triangle covering the whole target, at depth z; uv (0, 0) at the top
 * left. (OpenGL ES 2.0 has no bitwise operators: no (i << 1) & 2.) */
__vertex__ GgVaryings ggvs_full(float z) {
  int i = (int)koi_vertex_index;
  float x = i == 1 ? 2.0f : 0.0f, y = i == 2 ? 2.0f : 0.0f;
  GgVaryings o;
  o.pos = koi_f32_4_make(x * 2.0f - 1.0f, 1.0f - y * 2.0f, z, 1.0f);
  o.uv = koi_f32_2_make(x, y);
  return o;
}
__fragment__ koi_f32_4 ggfs_color(GgVaryings in, koi_f32_4 color) { return color; }
__fragment__ koi_f32_4 ggfs_uv(GgVaryings in) { return koi_f32_4_make(in.uv.x, in.uv.y, 0.0f, 1.0f); }

/* Vertex pulling: elements of 24 bytes (two texels each). */
typedef struct {
  koi_f32_2 pos;
  koi_f32_4 color;
} GgPoint;
typedef struct {
  koi_f32_4 pos __position__;
  koi_f32_4 color;
} GgColored;
__vertex__ GgColored ggvs_pull(const GgPoint *pts, koi_f32_2 offset) {
  GgPoint p = pts[koi_vertex_index];
  GgColored o;
  o.pos = koi_f32_4_make(p.pos.x + offset.x, p.pos.y + offset.y, 0.0f, 1.0f);
  o.color = p.color;
  return o;
}
__fragment__ koi_f32_4 ggfs_colored(GgColored in) { return in.color; }

/* Uniforms: a struct with a matrix by value, and a pointer read at
 * constant indices (a uniform array). */
typedef struct {
  koi_f32_4x4 m;
  koi_f32_4 tint;
  int flags;
} GgParams;
__vertex__ GgVaryings ggvs_xform(GgParams p, const koi_f32_4 *scale) {
  int i = (int)koi_vertex_index;
  float x = i == 1 ? 2.0f : 0.0f, y = i == 2 ? 2.0f : 0.0f;
  GgVaryings o;
  koi_f32_4 v = koi_f32_4_make(x * 2.0f - 1.0f, 1.0f - y * 2.0f, 0.0f, 1.0f);
  o.pos = koi_f32_4x4_mul_f32_4(p.m, v);
  o.pos.x = o.pos.x * scale[1].x;
  o.uv = koi_f32_2_make(x, y);
  return o;
}
__fragment__ koi_f32_4 ggfs_params(GgVaryings in, GgParams p, const float *k) {
  float g = p.flags == 3 ? 1.0f : 0.0f;
  return koi_f32_4_make(p.tint.x * k[0], g, p.tint.z + k[2], 1.0f);
}

/* Hardware attributes, per vertex and per instance. */
typedef struct {
  koi_f32_2 pos;
  koi_vertex_field(unorm8x4) color;
} GgVertex;
typedef struct {
  koi_f32_2 offset;
} GgInstance;
__vertex__ GgColored ggvs_attrs(__vertex__ const GgVertex *v, __instance__ const GgInstance *inst) {
  GgColored o;
  o.pos = koi_f32_4_make(v->pos.x + inst->offset.x, v->pos.y + inst->offset.y, 0.0f, 1.0f);
  o.color = koi_vertex_unpack(v->color);
  o.color.z = (float)koi_instance_index;
  return o;
}

/* A kernel (on the CPU) writing a vertex buffer for ggvs_pull. */
__compute__ koi_workgroup_size(4, 1, 1) void gg_make_points(GgPoint *pts, float x0, float g) {
  unsigned i = koi_global_id.x;
  if (i >= 3u) return;
  pts[i].pos = koi_f32_2_make(i == 1u ? x0 + 1.0f : x0, i == 2u ? 0.0f : 1.0f);
  pts[i].color = koi_f32_4_make(0.0f, g, 0.0f, 1.0f);
}

/* Sampling, through a helper function, and cube textures. */
__device__ koi_f32_4 gg_sample(koi_texture2d t, koi_f32_2 uv, koi_sampler s) { return koi_texture2d_sample(t, s, uv); }
__fragment__ koi_f32_4 ggfs_tex(GgVaryings in, koi_texture2d t, koi_sampler s) { return gg_sample(t, in.uv, s); }
__fragment__ koi_f32_4 ggfs_cube(GgVaryings in, koi_texture_cube t, koi_sampler s, koi_f32_3 dir) {
  return koi_texture_cube_sample(t, s, dir);
}

/* Built-ins: front facing, the fragment's position. */
__fragment__ koi_f32_4 ggfs_builtins(GgVaryings in) {
  float f = koi_front_facing ? 1.0f : 0.0f;
  return koi_f32_4_make(f, koi_frag_coord.x / (float)W, koi_frag_coord.y / (float)H, 1.0f);
}

/* Several targets and a depth output. */
typedef struct {
  koi_f32_4 a;
  koi_f32_4 b;
} GgMrt;
__fragment__ GgMrt ggfs_mrt(GgVaryings in) {
  GgMrt o;
  o.a = koi_f32_4_make(1.0f, 0.0f, 0.0f, 1.0f);
  o.b = koi_f32_4_make(0.0f, in.uv.x < 0.5f ? 1.0f : 0.0f, 0.0f, 1.0f);
  return o;
}
typedef struct {
  koi_f32_4 c;
  float depth __frag_depth__;
} GgDepthOut;
__fragment__ GgDepthOut ggfs_depth(GgVaryings in, float depth) {
  GgDepthOut o;
  o.c = koi_f32_4_make(0.0f, 0.0f, 1.0f, 1.0f);
  o.depth = depth;
  return o;
}

/* Loops (OpenGL ES 2.0's: constant bounds), integer remainders, discard,
 * and a device function with an out parameter. */
__device__ void gg_accumulate(float *acc, int n) {
  for (int i = 0; i < 4; ++i)
    if (i < n) *acc += 0.25f;
}
__fragment__ koi_f32_4 ggfs_loops(GgVaryings in, int n) {
  float acc = 0.0f;
  gg_accumulate(&acc, n);
  int x = (int)koi_frag_coord.x;
  if (x % 4 == 3) koi_discard();
  return koi_f32_4_make(acc, 0.0f, 0.0f, 1.0f);
}

/* A shader with an OpenGL ES 2.0 version of its own. */
__fragment__ koi_f32_4 ggfs_ifdef(GgVaryings in, unsigned m) {
#ifdef __KOI_BACKEND_GLES20__
  float r = (float)(m % 2u);
#else
  float r = (float)(m & 1u);
#endif
  return koi_f32_4_make(r, 0.0f, 0.0f, 1.0f);
}

/* __koigles20_ shaders, with the OpenGL ES 2.0 API's own texture type
 * (and __koigles30_ ones for OpenGL ES 3.0 contexts, which run only code
 * compiled for them). */
#ifdef KOI_GLES20
__koigles20_fragment__ koi_f32_4 ggfs_raw(GgVaryings in, koigles20_texture2d t, koi_sampler s) {
  return koi_texture2d_sample(t, s, in.uv);
}
#endif
#ifdef KOI_GLES30
__koigles30_fragment__ koi_f32_4 ggfs_raw3(GgVaryings in, koigles30_texture2d t, koi_sampler s) {
  return koi_texture2d_sample(t, s, in.uv);
}
#endif

/* Shaders OpenGL ES 2.0 can't run: bitwise operators, while loops. */
__fragment__ koi_f32_4 ggfs_bits(GgVaryings in, unsigned m) {
  return koi_f32_4_make((float)(m & 1u), 0.0f, 0.0f, 1.0f);
}
__fragment__ koi_f32_4 ggfs_while(GgVaryings in, int n) {
  float a = 0.0f;
  while (n > 0) {
    a += 0.1f;
    --n;
  }
  return koi_f32_4_make(a, 0.0f, 0.0f, 1.0f);
}

/* OpenGL ES 3.0's own: integer attributes, flat integer varyings, data
 * textures of integers read at vertex-dependent indices, unsigned
 * arithmetic and bit operations, integer targets beside a float one, and a
 * 2D array texture loaded at a layer. */
typedef struct {
  koi_f32_2 pos;
  koi_vertex_field(uint32) id;
  koi_vertex_field(sint16x2) s;
} Gg3Vertex;
typedef struct {
  koi_f32_4 pos __position__;
  __flat__ unsigned id;
  __flat__ int s;
} Gg3Out;
typedef struct {
  unsigned a, b;
  int c;
  float d;
} Gg3Item;
__vertex__ Gg3Out gg3_vs(__vertex__ const Gg3Vertex *v, const Gg3Item *items, unsigned n) {
  Gg3Out o;
  unsigned id = koi_vertex_unpack(v->id);
  Gg3Item it = items[id % n];
  koi_i32_2 s = koi_vertex_unpack(v->s);
  o.pos = koi_f32_4_make(v->pos.x, v->pos.y, it.d, 1.0f);
  o.id = (it.a << 4) | (it.b & 15u);
  o.s = s.x * it.c + s.y;
  return o;
}
typedef struct {
  unsigned u;
  int i;
  koi_f32_4 c;
} Gg3Targets;
__fragment__ Gg3Targets gg3_fs(Gg3Out in, koi_utexture2d_array lut) {
  Gg3Targets o;
  koi_u32_4 l = koi_utexture2d_array_load(lut, koi_i32_2_make(1, 0), 1, 0);
  unsigned k = 0;
  switch (in.id >> 4) {
  case 2: k = 1; break;
  default: k = 9;
  }
  o.u = in.id + l.x * 1000u + k * 100000u;
  o.i = in.s;
  o.c = koi_f32_4_make(0.0f, 1.0f, 0.0f, 1.0f);
  return o;
}

/* ------------------------------------------------------------- helpers */
#ifdef KOI_GLES20
#define GG_ONLY()                                                                \
  do {                                                                           \
    if (!koitest_gles20()) TEST_IGNORE_MESSAGE("koigles20_draw needs OpenGL ES"); \
  } while (0)

static int gnear(int a, int b) { return a - b <= 3 && b - a <= 3; }
static void gexpect_px(const unsigned char *img, int x, int y, int r, int g, int b, int a, int line) {
  const unsigned char *p = img + (y * W + x) * 4;
  if (!gnear(p[0], r) || !gnear(p[1], g) || !gnear(p[2], b) || !gnear(p[3], a)) {
    char m[160];
    snprintf(m, sizeof m, "pixel (%d, %d) is (%d, %d, %d, %d), expected (%d, %d, %d, %d)", x, y, p[0], p[1], p[2], p[3],
             r, g, b, a);
    UNITY_TEST_FAIL(line, m);
  }
}
#define GPX(img, x, y, r, g, b, a) gexpect_px(img, x, y, r, g, b, a, __LINE__)

static koigles20_texture gtarget(void) {
  koigles20_texture t;
  OK(koigles20_texture_create(koigles20_texture_desc(.width = W, .height = H), &t));
  return t;
}
static void gread(const koigles20_texture *t, unsigned char *img) { OK(koigles20_texture_read(t, 0, img)); }
#define GCOLOR(t, ...) {.texture = (t).texture, __VA_ARGS__}
#endif

/* ------------------------------------------------------------- tests */
/* A clear and a full-screen triangle; uv's origin at the top left. */
void test_glesgraphics_basic(void) {
#ifdef KOI_GLES20
  GG_ONLY();
  koigles20_texture rt = gtarget();
  unsigned char img[W * H * 4];
  OK(koigles20_draw(ggvs_full, ggfs_color,
                    koigles20_draw_config(.color = {GCOLOR(rt, .clear = 1, .clear_color = {0, 0, 1, 1})},
                                          .vertex_count = 3),
                    (0.5f), (koi_f32_4_make(1.0f, 0.5f, 0.0f, 1.0f))));
  gread(&rt, img);
  GPX(img, 0, 0, 255, 128, 0, 255);
  GPX(img, 15, 15, 255, 128, 0, 255);
  OK(koigles20_draw(ggvs_full, ggfs_uv, koigles20_draw_config(.color = {GCOLOR(rt)}, .vertex_count = 3), (0.5f), ()));
  gread(&rt, img);
  GPX(img, 0, 0, 8, 8, 0, 255);      /* top left: uv (1/32, 1/32) */
  GPX(img, 15, 0, 247, 8, 0, 255);   /* top right */
  GPX(img, 0, 15, 8, 247, 0, 255);   /* bottom left */
  /* a clear only (no vertices), to another color */
  OK(koigles20_draw(ggvs_full, ggfs_uv,
                    koigles20_draw_config(.color = {GCOLOR(rt, .clear = 1, .clear_color = {0, 1, 0, 1})}), (0.5f), ()));
  gread(&rt, img);
  GPX(img, 7, 7, 0, 255, 0, 255);
  OK(koigles20_draw_prepare(ggvs_full, ggfs_uv, koigles20_draw_config(), (0.5f), ()));
  koigles20_texture_destroy(&rt);
#endif
}

/* Viewports and scissors, from the top left. */
void test_glesgraphics_viewport_scissor(void) {
#ifdef KOI_GLES20
  GG_ONLY();
  koigles20_texture rt = gtarget();
  unsigned char img[W * H * 4];
  OK(koigles20_draw(ggvs_full, ggfs_color,
                    koigles20_draw_config(.color = {GCOLOR(rt, .clear = 1)}, .vertex_count = 3,
                                          .viewport = {0, 0, 8, 4, 0, 1}),
                    (0.5f), (koi_f32_4_make(1, 0, 0, 1))));
  OK(koigles20_draw(ggvs_full, ggfs_color,
                    koigles20_draw_config(.color = {GCOLOR(rt)}, .vertex_count = 3, .scissor = {12, 12, 4, 4}), (0.5f),
                    (koi_f32_4_make(0, 1, 0, 1))));
  gread(&rt, img);
  GPX(img, 0, 0, 255, 0, 0, 255);
  GPX(img, 7, 3, 255, 0, 0, 255);
  GPX(img, 8, 0, 0, 0, 0, 0);
  GPX(img, 0, 4, 0, 0, 0, 0);
  GPX(img, 12, 12, 0, 255, 0, 255);
  GPX(img, 11, 12, 0, 0, 0, 0);
  koigles20_texture_destroy(&rt);
#endif
}

/* Vertex pulling from device memory (a data texture), and vertex data a
 * kernel writes: each draw sees the memory's latest contents. */
void test_glesgraphics_pull(void) {
#ifdef KOI_GLES20
  GG_ONLY();
  koigles20_texture rt = gtarget();
  unsigned char img[W * H * 4];
  GgPoint hp[3] = {{{-1, 1}, {1, 0, 0, 1}}, {{0, 1}, {1, 0, 0, 1}}, {{-1, 0}, {1, 0, 0, 1}}};
  koi_dptr(GgPoint) pts;
  OK(koi_malloc(&pts, sizeof hp));
  OK(koi_memcpy(pts, hp, sizeof hp));
  OK(koigles20_draw(ggvs_pull, ggfs_colored, koigles20_draw_config(.color = {GCOLOR(rt, .clear = 1)}, .vertex_count = 3),
                    (pts, koi_f32_2_make(0, 0)), ()));
  gread(&rt, img);
  GPX(img, 0, 0, 255, 0, 0, 255);
  GPX(img, 6, 0, 255, 0, 0, 255);
  GPX(img, 9, 0, 0, 0, 0, 0);
  GPX(img, 0, 9, 0, 0, 0, 0);
  /* the same memory, rewritten by a kernel: the right half, green */
  OK(koi_launch(gg_make_points, koi_dim3_make(1, 1, 1), pts, 0.0f, 1.0f));
  OK(koigles20_draw(ggvs_pull, ggfs_colored, koigles20_draw_config(.color = {GCOLOR(rt, .clear = 1)}, .vertex_count = 3),
                    (pts, koi_f32_2_make(0, 0)), ()));
  gread(&rt, img);
  GPX(img, 0, 0, 0, 0, 0, 0);
  GPX(img, 8, 0, 0, 255, 0, 255);
  /* and by the host, through an offset */
  hp[0].color = hp[1].color = hp[2].color = (koi_f32_4){0, 0, 1, 1};
  OK(koi_memcpy(pts, hp, sizeof hp));
  OK(koigles20_draw(ggvs_pull, ggfs_colored, koigles20_draw_config(.color = {GCOLOR(rt, .clear = 1)}, .vertex_count = 3),
                    (pts, koi_f32_2_make(1, -1)), ()));
  gread(&rt, img);
  GPX(img, 8, 8, 0, 0, 255, 255);
  GPX(img, 0, 0, 0, 0, 0, 0);
  OK(koi_free(pts));
  koigles20_texture_destroy(&rt);
#endif
}

/* By-value structs with a matrix, and pointers read at constant indices. */
void test_glesgraphics_uniforms(void) {
#ifdef KOI_GLES20
  GG_ONLY();
  koigles20_texture rt = gtarget();
  unsigned char img[W * H * 4];
  GgParams p;
  memset(&p, 0, sizeof p);
  p.m.c[0].x = p.m.c[1].y = p.m.c[2].z = p.m.c[3].w = 1.0f;
  p.m.c[3].x = 1.0f; /* translate x by 1: the right half */
  p.tint = (koi_f32_4){1.0f, 0, 0.25f, 1};
  p.flags = 3;
  koi_f32_4 hs[2] = {{1, 1, 1, 1}, {1, 1, 1, 1}};
  float hk[3] = {0.5f, 0, 0.25f};
  koi_dptr(koi_f32_4) scale;
  koi_dptr(float) k;
  OK(koi_malloc(&scale, sizeof hs));
  OK(koi_malloc(&k, sizeof hk));
  OK(koi_memcpy(scale, hs, sizeof hs));
  OK(koi_memcpy(k, hk, sizeof hk));
  OK(koigles20_draw(ggvs_xform, ggfs_params,
                    koigles20_draw_config(.color = {GCOLOR(rt, .clear = 1)}, .vertex_count = 3), (p, scale), (p, k)));
  gread(&rt, img);
  GPX(img, 4, 4, 0, 0, 0, 0);
  GPX(img, 12, 4, 128, 255, 128, 255);
  koigles20_texture_destroy(&rt);
  OK(koi_free(scale));
  OK(koi_free(k));
#endif
}

/* Hardware attributes, instancing and indices. */
void test_glesgraphics_attributes(void) {
#ifdef KOI_GLES20
  GG_ONLY();
  koigles20_texture rt = gtarget();
  unsigned char img[W * H * 4];
  GgVertex hq[4] = {{{-1.0f, 1.0f}, {{255, 0, 0, 255}}},
                    {{-0.5f, 1.0f}, {{255, 0, 0, 255}}},
                    {{-1.0f, 0.5f}, {{0, 255, 0, 255}}},
                    {{-0.5f, 0.5f}, {{0, 255, 0, 255}}}};
  GgInstance hi[2] = {{{0, 0}}, {{1.0f, -1.0f}}};
  uint16_t hx[6] = {0, 1, 2, 2, 1, 3};
  koi_dptr(GgVertex) dq;
  koi_dptr(GgInstance) di;
  koi_dptr(uint16_t) dx;
  OK(koi_malloc(&dq, sizeof hq));
  OK(koi_malloc(&di, sizeof hi));
  OK(koi_malloc(&dx, sizeof hx));
  OK(koi_memcpy(dq, hq, sizeof hq));
  OK(koi_memcpy(di, hi, sizeof hi));
  OK(koi_memcpy(dx, hx, sizeof hx));
  OK(koigles20_draw(ggvs_attrs, ggfs_colored,
                    koigles20_draw_config(.color = {GCOLOR(rt, .clear = 1)}, .indices = dx, .index_count = 6,
                                          .instance_count = 2),
                    (dq, di), ()));
  gread(&rt, img);
  GPX(img, 0, 0, 223, 32, 0, 255); /* instance 0: the top left quarter (red to green, top to bottom) */
  GPX(img, 3, 3, 32, 223, 0, 255);
  GPX(img, 8, 8, 223, 32, 255, 255); /* instance 1, at (8, 8) */
  GPX(img, 12, 4, 0, 0, 0, 0);
  /* non-indexed, one instance: the first triangle */
  OK(koigles20_draw(ggvs_attrs, ggfs_colored, koigles20_draw_config(.color = {GCOLOR(rt, .clear = 1)}, .vertex_count = 3),
                    (dq, di), ()));
  gread(&rt, img);
  GPX(img, 0, 0, 223, 32, 0, 255);
  GPX(img, 3, 3, 0, 0, 0, 0);
  /* 32-bit indices, where there are */
  if (koigles20_has_extension("GL_OES_element_index_uint")) {
    uint32_t hx32[3] = {1, 3, 2};
    koi_dptr(uint32_t) dx32;
    OK(koi_malloc(&dx32, sizeof hx32));
    OK(koi_memcpy(dx32, hx32, sizeof hx32));
    OK(koigles20_draw(ggvs_attrs, ggfs_colored,
                      koigles20_draw_config(.color = {GCOLOR(rt, .clear = 1)}, .indices = dx32, .index_count = 3,
                                            .index_type = GL_UNSIGNED_INT),
                      (dq, di), ()));
    gread(&rt, img);
    GPX(img, 3, 3, 32, 223, 0, 255);
    GPX(img, 0, 0, 0, 0, 0, 0);
    OK(koi_free(dx32));
  }
  OK(koi_free(dq));
  OK(koi_free(di));
  OK(koi_free(dx));
  koigles20_texture_destroy(&rt);
#endif
}

/* Sampled textures: 2D with the sampler's state, raw GL names through
 * __koigles20_ shaders, and cube textures. */
void test_glesgraphics_textures(void) {
#ifdef KOI_GLES20
  GG_ONLY();
  koigles20_texture rt = gtarget();
  unsigned char img[W * H * 4];
  koi_texture *src; /* the generic API's objects */
  OK(koi_texture_create(koi_texture_desc(.width = 2, .height = 2), &src));
  unsigned char px[16] = {255, 0, 0, 255, 0, 255, 0, 255, 0, 0, 255, 255, 255, 255, 255, 255};
  OK(koi_texture_write(src, 0, 0, px, 0));
  koi_sampler nearest, linear;
  OK(koi_sampler_create(NULL, &nearest));
  OK(koi_sampler_create(koi_sampler_desc(.min_filter = KOI_FILTER_LINEAR, .mag_filter = KOI_FILTER_LINEAR), &linear));
  OK(koigles20_draw(ggvs_full, ggfs_tex, koigles20_draw_config(.color = {GCOLOR(rt)}, .vertex_count = 3), (0.5f),
                    (src, nearest)));
  gread(&rt, img);
  GPX(img, 0, 0, 255, 0, 0, 255);
  GPX(img, 15, 0, 0, 255, 0, 255);
  GPX(img, 0, 15, 0, 0, 255, 255);
  GPX(img, 15, 15, 255, 255, 255, 255);
  OK(koigles20_draw(ggvs_full, ggfs_tex, koigles20_draw_config(.color = {GCOLOR(rt)}, .vertex_count = 3), (0.5f),
                    (src, linear)));
  gread(&rt, img);
  GPX(img, 0, 0, 255, 0, 0, 255);  /* (clamped at the edges) */
  GPX(img, 7, 0, 143, 112, 0, 255); /* between red and green */
  if (koitest_gles30()) {
#ifdef KOI_GLES30
    OK(koigles30_draw(ggvs_full, ggfs_raw3, koigles30_draw_config(.color = {GCOLOR(rt)}, .vertex_count = 3), (0.5f),
                      (koigles30_texture_name(koi_texture_get_koigles30(src).texture), nearest)));
#endif
  } else
    OK(koigles20_draw(ggvs_full, ggfs_raw, koigles20_draw_config(.color = {GCOLOR(rt)}, .vertex_count = 3), (0.5f),
                      (koigles20_texture_name(koi_texture_get_koigles20(src).texture), nearest)));
  gread(&rt, img);
  GPX(img, 15, 15, 255, 255, 255, 255);
  /* a cube texture: face i is (i * 40, 255 - i * 40, 0) */
  koi_texture *cube;
  OK(koi_texture_create(koi_texture_desc(.dimension = KOI_TEXTURE_CUBE, .width = 2, .height = 2), &cube));
  for (int f = 0; f < 6; ++f) {
    unsigned char c[16];
    for (int i = 0; i < 4; ++i) c[4 * i] = (unsigned char)(f * 40), c[4 * i + 1] = (unsigned char)(255 - f * 40),
                                c[4 * i + 2] = 0, c[4 * i + 3] = 255;
    OK(koi_texture_write(cube, 0, (uint32_t)f, c, 0));
  }
  koi_f32_3 dirs[6] = {{1, 0, 0}, {-1, 0, 0}, {0, 1, 0}, {0, -1, 0}, {0, 0, 1}, {0, 0, -1}};
  for (int f = 0; f < 6; ++f) {
    OK(koigles20_draw(ggvs_full, ggfs_cube, koigles20_draw_config(.color = {GCOLOR(rt)}, .vertex_count = 3), (0.5f),
                      (cube, nearest, dirs[f])));
    gread(&rt, img);
    GPX(img, 5, 5, f * 40, 255 - f * 40, 0, 255);
  }
  /* rendering into a texture of the OpenGL ES 2.0 API, then sampling it wrapped */
  koigles20_texture mid = gtarget();
  koi_texture *gmid;
  OK(koi_texture_from_koigles20(&mid, &gmid));
  TEST_ASSERT_EQUAL_INT(KOI_FORMAT_RGBA8_UNORM, koi_texture_get_desc(gmid).format);
  OK(koigles20_draw(ggvs_full, ggfs_uv, koigles20_draw_config(.color = {GCOLOR(mid)}, .vertex_count = 3), (0.5f), ()));
  OK(koigles20_draw(ggvs_full, ggfs_tex, koigles20_draw_config(.color = {GCOLOR(rt)}, .vertex_count = 3), (0.5f),
                    (gmid, nearest)));
  gread(&rt, img);
  GPX(img, 15, 0, 247, 8, 0, 255);
  /* generic reads and clears */
  koi_texture *grt;
  OK(koi_texture_from_koigles20(&rt, &grt));
  OK(koi_texture_clear(grt, &(koi_clear_value){{0, 1, 0, 1}, 0, 0}));
  OK(koi_texture_read(grt, 0, 0, img, 0));
  GPX(img, 3, 3, 0, 255, 0, 255);
  /* formats GL lacks are kept in host memory, for kernels (gtextures.c), unless their texels have no size */
  OK(koi_format_supported(KOI_FORMAT_RG8_UNORM));
  CHECK(koi_format_supported(KOI_FORMAT_DEPTH32_FLOAT_STENCIL8) ==
        (koitest_gles30() ? KOI_SUCCESS : KOI_ERROR_UNSUPPORTED)); /* (OpenGL ES 3.0 has it) */
  koi_texture_destroy(grt); /* the wrappers only */
  koi_texture_destroy(gmid);
  koigles20_texture_destroy(&mid);
  koi_texture_destroy(cube);
  koi_sampler_destroy(nearest);
  koi_sampler_destroy(linear);
  koi_texture_destroy(src);
  koigles20_texture_destroy(&rt);
#endif
}

/* Depth (a renderbuffer), depth-only draws, a shader's depth output. */
void test_glesgraphics_depth(void) {
#ifdef KOI_GLES20
  GG_ONLY();
  koigles20_texture rt = gtarget(), ds;
  unsigned char img[W * H * 4];
  OK(koigles20_texture_create(koigles20_texture_desc(.format = GL_DEPTH_COMPONENT16, .width = W, .height = H), &ds));
  CHECK(ds.renderbuffer != 0 && ds.texture == 0);
  /* near (0.25) red, then far (0.75) green: red stays */
  OK(koigles20_draw(ggvs_full, ggfs_color,
                    koigles20_draw_config(.color = {GCOLOR(rt, .clear = 1)},
                                          .depth = {.renderbuffer = ds.renderbuffer, .clear = 1, .clear_depth = 1.0},
                                          .vertex_count = 3),
                    (0.25f), (koi_f32_4_make(1, 0, 0, 1))));
  OK(koigles20_draw(ggvs_full, ggfs_color,
                    koigles20_draw_config(.color = {GCOLOR(rt)}, .depth = {.renderbuffer = ds.renderbuffer},
                                          .vertex_count = 3),
                    (0.75f), (koi_f32_4_make(0, 1, 0, 1))));
  gread(&rt, img);
  GPX(img, 4, 4, 255, 0, 0, 255);
  /* depth only at 0.1, then 0.2 with GL_LESS: nothing */
  OK(koigles20_draw_depth_only(ggvs_full,
                               koigles20_draw_config(.color = {GCOLOR(rt)}, .depth = {.renderbuffer = ds.renderbuffer},
                                                     .vertex_count = 3),
                               (0.1f)));
  OK(koigles20_draw(ggvs_full, ggfs_color,
                    koigles20_draw_config(.color = {GCOLOR(rt)}, .depth = {.renderbuffer = ds.renderbuffer},
                                          .vertex_count = 3),
                    (0.2f), (koi_f32_4_make(0, 0, 1, 1))));
  gread(&rt, img);
  GPX(img, 4, 4, 255, 0, 0, 255);
  /* a fragment depth of 0.05 passes */
  if (koigles20_has_extension("GL_EXT_frag_depth")) {
    OK(koigles20_draw(ggvs_full, ggfs_depth,
                      koigles20_draw_config(.color = {GCOLOR(rt)}, .depth = {.renderbuffer = ds.renderbuffer},
                                            .vertex_count = 3),
                      (0.9f), (0.05f)));
    gread(&rt, img);
    GPX(img, 4, 4, 0, 0, 255, 255);
  }
  /* GL_GREATER, read only, against a clear to 0.5 */
  OK(koigles20_texture_clear(&ds, NULL, 0.5, 0));
  OK(koigles20_draw(ggvs_full, ggfs_color,
                    koigles20_draw_config(.color = {GCOLOR(rt, .clear = 1)},
                                          .depth = {.renderbuffer = ds.renderbuffer, .compare = GL_GREATER,
                                                    .read_only = 1},
                                          .vertex_count = 3),
                    (0.75f), (koi_f32_4_make(1, 1, 0, 1))));
  gread(&rt, img);
  GPX(img, 4, 4, 255, 255, 0, 255);
  koigles20_texture_destroy(&ds);
  koigles20_texture_destroy(&rt);
#endif
}

/* Blending and write masks. */
void test_glesgraphics_blend(void) {
#ifdef KOI_GLES20
  GG_ONLY();
  koigles20_texture rt = gtarget();
  unsigned char img[W * H * 4];
  OK(koigles20_draw(ggvs_full, ggfs_color,
                    koigles20_draw_config(.color = {GCOLOR(rt, .clear = 1, .clear_color = {0, 0, 1, 1})},
                                          .vertex_count = 3, .blend = koigles20_blend_alpha),
                    (0.5f), (koi_f32_4_make(1, 0, 0, 0.5f))));
  gread(&rt, img);
  GPX(img, 4, 4, 128, 0, 128, 255); /* (alpha: 0.5 + 1 * 0.5) */
  OK(koigles20_draw(ggvs_full, ggfs_color,
                    koigles20_draw_config(.color = {GCOLOR(rt, .clear = 1, .clear_color = {0.25, 0, 0, 1})},
                                          .vertex_count = 3, .blend = koigles20_blend_additive),
                    (0.5f), (koi_f32_4_make(0.25f, 0.5f, 0, 0))));
  gread(&rt, img);
  GPX(img, 4, 4, 128, 128, 0, 255);
  koigles20_blend green_only = {.write_mask = 2};
  OK(koigles20_draw(ggvs_full, ggfs_color,
                    koigles20_draw_config(.color = {GCOLOR(rt, .clear = 1)}, .vertex_count = 3, .blend = &green_only),
                    (0.5f), (koi_f32_4_make(1, 1, 1, 1))));
  gread(&rt, img);
  GPX(img, 4, 4, 0, 255, 0, 0);
  koigles20_texture_destroy(&rt);
#endif
}

/* The stencil test: mark the left half, then draw where it is marked. */
void test_glesgraphics_stencil(void) {
#ifdef KOI_GLES20
  GG_ONLY();
  koigles20_texture rt = gtarget(), ds;
  unsigned char img[W * H * 4];
  int packed = koigles20_has_extension("GL_OES_packed_depth_stencil");
  OK(koigles20_texture_create(koigles20_texture_desc(.format = packed ? GL_DEPTH24_STENCIL8_OES : GL_STENCIL_INDEX8,
                                                     .width = W, .height = H),
                              &ds));
  koigles20_stencil mark = {.pass = GL_REPLACE}, test = {.compare = GL_EQUAL};
  OK(koigles20_draw(ggvs_full, ggfs_color,
                    koigles20_draw_config(.color = {GCOLOR(rt, .clear = 1)},
                                          .depth = {.renderbuffer = ds.renderbuffer, .has_stencil = 1, .clear = 1,
                                                    .clear_depth = 1.0, .compare = 0x0207 /* GL_ALWAYS */},
                                          .vertex_count = 3, .viewport = {0, 0, 8, 16, 0, 1}, .stencil_test = 1,
                                          .stencil_front = mark, .stencil_back = mark, .stencil_reference = 7),
                    (0.5f), (koi_f32_4_make(0, 0, 0, 1))));
  OK(koigles20_draw(ggvs_full, ggfs_color,
                    koigles20_draw_config(.color = {GCOLOR(rt)},
                                          .depth = {.renderbuffer = ds.renderbuffer, .has_stencil = 1,
                                                    .compare = 0x0207},
                                          .vertex_count = 3, .stencil_test = 1, .stencil_front = test,
                                          .stencil_back = test, .stencil_reference = 7),
                    (0.5f), (koi_f32_4_make(0, 1, 0, 1))));
  gread(&rt, img);
  GPX(img, 2, 8, 0, 255, 0, 255);
  GPX(img, 12, 8, 0, 0, 0, 0);
  koigles20_texture_destroy(&ds);
  koigles20_texture_destroy(&rt);
#endif
}

/* Several targets (EXT_draw_buffers), each cleared on its own. */
void test_glesgraphics_targets(void) {
#ifdef KOI_GLES20
  GG_ONLY();
  if (!koitest_gles30() && !koigles20_has_extension("GL_EXT_draw_buffers") &&
      !koigles20_has_extension("GL_WEBGL_draw_buffers"))
    TEST_IGNORE_MESSAGE("needs EXT_draw_buffers");
  koigles20_texture a = gtarget(), b = gtarget();
  unsigned char img[W * H * 4];
  OK(koigles20_draw(ggvs_full, ggfs_mrt,
                    koigles20_draw_config(.color = {GCOLOR(a, .clear = 1), GCOLOR(b, .clear = 1)}, .vertex_count = 3),
                    (0.5f), ()));
  gread(&a, img);
  GPX(img, 12, 3, 255, 0, 0, 255);
  gread(&b, img);
  GPX(img, 3, 3, 0, 255, 0, 255);
  GPX(img, 12, 3, 0, 0, 0, 255);
  koigles20_texture_destroy(&a);
  koigles20_texture_destroy(&b);
#endif
}

/* Front faces (the winding as WebGPU's, though targets are flipped),
 * culling, and koi_frag_coord from the top left. */
void test_glesgraphics_builtins(void) {
#ifdef KOI_GLES20
  GG_ONLY();
  koigles20_texture rt = gtarget();
  unsigned char img[W * H * 4];
  /* ggvs_full's triangle is clockwise on screen ((-1, 1), (3, 1), (-1, -3)) */
  OK(koigles20_draw(ggvs_full, ggfs_builtins, koigles20_draw_config(.color = {GCOLOR(rt)}, .vertex_count = 3), (0.5f),
                    ()));
  gread(&rt, img);
  GPX(img, 0, 0, 0, 8, 8, 255); /* (back facing: counter-clockwise is front) */
  GPX(img, 15, 3, 0, 247, 56, 255);
  OK(koigles20_draw(ggvs_full, ggfs_builtins,
                    koigles20_draw_config(.color = {GCOLOR(rt)}, .vertex_count = 3, .front_clockwise = 1), (0.5f), ()));
  gread(&rt, img);
  GPX(img, 0, 0, 255, 8, 8, 255);
  OK(koigles20_draw(ggvs_full, ggfs_builtins,
                    koigles20_draw_config(.color = {GCOLOR(rt, .clear = 1)}, .vertex_count = 3, .cull_mode = GL_BACK),
                    (0.5f), ()));
  gread(&rt, img);
  GPX(img, 4, 4, 0, 0, 0, 0);
  OK(koigles20_draw(ggvs_full, ggfs_builtins,
                    koigles20_draw_config(.color = {GCOLOR(rt, .clear = 1)}, .vertex_count = 3, .cull_mode = GL_FRONT),
                    (0.5f), ()));
  gread(&rt, img);
  GPX(img, 4, 4, 0, 72, 72, 255);
  koigles20_texture_destroy(&rt);
#endif
}

/* Loops, remainders, discard, and device functions with out parameters. */
void test_glesgraphics_control(void) {
#ifdef KOI_GLES20
  GG_ONLY();
  koigles20_texture rt = gtarget();
  unsigned char img[W * H * 4];
  OK(koigles20_draw(ggvs_full, ggfs_loops,
                    koigles20_draw_config(.color = {GCOLOR(rt, .clear = 1, .clear_color = {0, 0, 1, 1})},
                                          .vertex_count = 3),
                    (0.5f), (2)));
  gread(&rt, img);
  GPX(img, 0, 0, 128, 0, 0, 255);
  GPX(img, 3, 0, 0, 0, 255, 255); /* discarded */
  GPX(img, 4, 5, 128, 0, 0, 255);
  OK(koigles20_draw(ggvs_full, ggfs_ifdef, koigles20_draw_config(.color = {GCOLOR(rt)}, .vertex_count = 3), (0.5f),
                    (3u)));
  gread(&rt, img);
  GPX(img, 3, 0, 255, 0, 0, 255);
  koigles20_texture_destroy(&rt);
#endif
}

/* Shaders OpenGL ES 2.0 can't run fail the draw with the reason (OpenGL ES
 * 3.0 runs them); the rest still draw. */
void test_glesgraphics_unsupported(void) {
#ifdef KOI_GLES20
  GG_ONLY();
  koigles20_texture rt = gtarget();
  if (koitest_gles30()) { /* (OpenGL ES 3.0 runs them) */
    unsigned char img[W * H * 4];
    OK(koigles20_draw(ggvs_full, ggfs_bits, koigles20_draw_config(.color = {GCOLOR(rt)}, .vertex_count = 3), (0.5f),
                      (1u)));
    gread(&rt, img);
    GPX(img, 3, 3, 255, 0, 0, 255);
    OK(koigles20_draw(ggvs_full, ggfs_while, koigles20_draw_config(.color = {GCOLOR(rt)}, .vertex_count = 3), (0.5f),
                      (2)));
    gread(&rt, img);
    GPX(img, 3, 3, 51, 0, 0, 255);
  } else {
    EXPECT(KOI_ERROR_UNSUPPORTED,
           koigles20_draw(ggvs_full, ggfs_bits, koigles20_draw_config(.color = {GCOLOR(rt)}, .vertex_count = 3), (0.5f),
                          (1u)));
    CHECK(strstr(koi_get_error_string(), "ggfs_bits") != NULL);
    EXPECT(KOI_ERROR_UNSUPPORTED,
           koigles20_draw(ggvs_full, ggfs_while, koigles20_draw_config(.color = {GCOLOR(rt)}, .vertex_count = 3), (0.5f),
                          (1)));
    CHECK(strstr(koi_get_error_string(), "while") != NULL);
  }
  EXPECT(KOI_ERROR_INVALID_VALUE,
         koigles20_draw(ggvs_full, ggfs_color, koigles20_draw_config(.color = {{.texture = 12345}}, .vertex_count = 3),
                        (0.5f), (koi_f32_4_make(1, 1, 1, 1))));
  OK(koigles20_draw(ggvs_full, ggfs_color, koigles20_draw_config(.color = {GCOLOR(rt)}, .vertex_count = 3), (0.5f),
                    (koi_f32_4_make(1, 1, 1, 1))));
  koigles20_texture_destroy(&rt);
#endif
}

/* OpenGL ES 3.0: integers throughout (gg3_vs, gg3_fs). */
void test_glesgraphics_es3(void) {
#ifdef KOI_GLES20
  GG_ONLY();
  if (!koitest_gles30()) TEST_IGNORE_MESSAGE("needs OpenGL ES 3.0");
  enum { GL_R32UI = 0x8236, GL_R32I = 0x8235 };
  koigles20_texture tu, ti, tc = gtarget(), lut;
  OK(koigles20_texture_create(koigles20_texture_desc(.format = GL_R32UI, .width = W, .height = H), &tu));
  OK(koigles20_texture_create(koigles20_texture_desc(.format = GL_R32I, .width = W, .height = H), &ti));
  OK(koigles20_texture_create(koigles20_texture_desc(.format = GL_R32UI, .width = 2, .height = 1, .layers = 2), &lut));
  CHECK(lut.layers == 2);
  uint32_t layer1[2] = {3, 7};
  OK(koigles20_texture_write(&lut, 0, 1, layer1));
  koi_texture *glut; /* (generic shaders take koi_textures: the raw one wrapped) */
  OK(koi_texture_from_koigles20(&lut, &glut));
  koi_texture_desc gd = koi_texture_get_desc(glut);
  TEST_ASSERT_EQUAL_INT(KOI_FORMAT_R32_UINT, gd.format);
  TEST_ASSERT_EQUAL_UINT(2, gd.depth_or_layers);
  /* a quad over the top half (ids 1, 1, 1, 1: items[1]) */
  Gg3Vertex hv[4] = {{{-1, 1}, {1}, {{3, -4}}}, {{1, 1}, {1}, {{3, -4}}}, {{-1, 0}, {1}, {{3, -4}}}, {{1, 0}, {1}, {{3, -4}}}};
  Gg3Item hit[2] = {{1, 1, 1, 0.9f}, {2, 0x35, -2, 0.25f}};
  uint32_t hx[6] = {0, 1, 2, 2, 1, 3};
  koi_dptr(Gg3Vertex) dv;
  koi_dptr(Gg3Item) dit;
  koi_dptr(uint32_t) dx;
  OK(koi_malloc(&dv, sizeof hv));
  OK(koi_malloc(&dit, sizeof hit));
  OK(koi_malloc(&dx, sizeof hx));
  OK(koi_memcpy(dv, hv, sizeof hv));
  OK(koi_memcpy(dit, hit, sizeof hit));
  OK(koi_memcpy(dx, hx, sizeof hx));
  OK(koigles20_draw(gg3_vs, gg3_fs,
                    koigles20_draw_config(.color = {GCOLOR(tu, .clear = 1, .clear_color = {5, 0, 0, 0}),
                                                    GCOLOR(ti, .clear = 1, .clear_color = {-6, 0, 0, 0}),
                                                    GCOLOR(tc, .clear = 1)},
                                          .indices = dx, .index_count = 6, .index_type = GL_UNSIGNED_INT),
                    (dv, dit, 2u), (glut)));
  uint32_t u[W * H];
  int32_t i[W * H];
  unsigned char img[W * H * 4];
  OK(koigles20_texture_read(&tu, 0, u));
  OK(koigles20_texture_read(&ti, 0, i));
  gread(&tc, img);
  /* id (2 << 4) | 5 = 37, + 7 * 1000 + 1 * 100000; s 3 * -2 + -4 */
  TEST_ASSERT_EQUAL_UINT32(107037u, u[2 * W + 3]);
  TEST_ASSERT_EQUAL_INT32(-10, i[2 * W + 3]);
  GPX(img, 3, 2, 0, 255, 0, 255);
  TEST_ASSERT_EQUAL_UINT32(5u, u[12 * W + 3]); /* the bottom half: cleared */
  TEST_ASSERT_EQUAL_INT32(-6, i[12 * W + 3]);
  GPX(img, 3, 12, 0, 0, 0, 0);
  /* A GL error a draw leaves (here a 2D texture's raw name given to a 2D
   * array parameter: Koi can't tell) isn't a later read's: without
   * KOI_DEBUG the draw doesn't check, and the read clears it first. */
  koi_result dr = koigles20_draw(gg3_vs, gg3_fs,
                                 koigles20_draw_config(.color = {GCOLOR(tu), GCOLOR(ti), GCOLOR(tc)}, .indices = dx,
                                                       .index_count = 6, .index_type = GL_UNSIGNED_INT),
                                 (dv, dit, 2u), ((void *)(uintptr_t)tu.texture));
  TEST_ASSERT_EQUAL_INT(getenv("KOI_DEBUG") ? KOI_ERROR_INTERNAL : KOI_SUCCESS, dr);
  OK(koigles20_texture_read(&ti, 0, i));
  OK(koi_free(dv));
  OK(koi_free(dit));
  OK(koi_free(dx));
  koigles20_texture_destroy(&tu);
  koigles20_texture_destroy(&ti);
  koigles20_texture_destroy(&tc);
  koi_texture_destroy(glut);
  koigles20_texture_destroy(&lut);
#endif
}

/* Kernels run on the CPU: a launch and the memory API on the context. */
void test_glesgraphics_kernels(void) {
#ifdef KOI_GLES20
  GG_ONLY();
  koi_dptr(GgPoint) pts;
  OK(koi_malloc(&pts, 4 * sizeof(GgPoint)));
  OK(koi_launch(gg_make_points, koi_dim3_make(1, 1, 1), pts, 2.0f, 0.5f));
  GgPoint hp[4];
  OK(koi_memcpy(hp, pts, sizeof hp));
  CHECK(hp[1].pos.x == 3.0f && hp[2].pos.y == 0.0f && hp[0].color.y == 0.5f);
  OK(koi_free(pts));
#endif
}
