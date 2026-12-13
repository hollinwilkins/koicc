/* Graphics: draws into offscreen textures, read back and checked. Covers
 * vertex pulling and hardware vertex attributes (koi_vertex_field, packed
 * wrappers, instancing, indices), depth, stencil, multisampling, blending,
 * multiple render targets with frag_depth, the program's render passes,
 * indirect draws, and compute and render passes in one command encoder. */
#include "koitest.h"
#include <math.h>
#include <stdint.h>
#include <string.h>

#define W 16
#define H 16

static int near(int a, int b) { return a - b <= 2 && b - a <= 2; }
static void expect_px(const unsigned char *img, int x, int y, int r, int g, int b, int a, int line) {
  const unsigned char *p = img + (y * W + x) * 4;
  if (!near(p[0], r) || !near(p[1], g) || !near(p[2], b) || !near(p[3], a)) {
    char m[160];
    snprintf(m, sizeof m, "pixel (%d, %d) is (%d, %d, %d, %d), expected (%d, %d, %d, %d)", x, y, p[0], p[1], p[2], p[3],
             r, g, b, a);
    UNITY_TEST_FAIL(line, m);
  }
}
#define PX(img, x, y, r, g, b, a) expect_px(img, x, y, r, g, b, a, __LINE__)

/* ------------------------------------------------------------- shaders */
typedef struct {
  koi_f32_4 pos __position__;
  koi_f32_2 uv;
} Varyings;

/* A triangle covering the whole target, at depth z. */
__vertex__ Varyings vs_full(float z) {
  unsigned i = koi_vertex_index;
  koi_f32_2 p = koi_f32_2_make((float)((i << 1) & 2u), (float)(i & 2u));
  Varyings o;
  o.pos = koi_f32_4_make(p.x * 2.0f - 1.0f, 1.0f - p.y * 2.0f, z, 1.0f);
  o.uv = p;
  return o;
}
__fragment__ koi_f32_4 fs_color(Varyings in, koi_f32_4 color) { return color; }

/* Vertex pulling from a storage buffer. */
__vertex__ koi_f32_4 vs_pull(const koi_f32_2 *pos) {
  koi_f32_2 p = pos[koi_vertex_index];
  return koi_f32_4_make(p.x, p.y, 0.0f, 1.0f);
}
__fragment__ koi_f32_4 fs_solid(koi_f32_4 pos, koi_f32_4 color) { return color; }

/* Hardware vertex attributes. */
typedef struct {
  koi_f32_2 pos;
  koi_vertex_field(unorm8x4) color;
} Vertex;
typedef struct {
  koi_f32_2 offset;
  koi_unorm8x4 tint; /* packed: read as a u32, unpacked in the shader */
} Instance;
typedef struct {
  koi_f32_4 pos __position__;
  koi_f32_4 color;
  unsigned id __flat__;
} Colored;

__vertex__ Colored vs_attrs(__vertex__ const Vertex *v, __instance__ const Instance *inst) {
  Colored o;
  o.pos = koi_f32_4_make(v->pos.x + inst->offset.x, v->pos.y + inst->offset.y, 0.0f, 1.0f);
  koi_f32_4 t = koi_unorm8x4_unpack(inst->tint), c = koi_vertex_unpack(v->color);
  o.color = koi_f32_4_make(c.x * t.x, c.y * t.y, c.z * t.z, c.w * t.w);
  o.id = koi_instance_index;
  return o;
}
__fragment__ koi_f32_4 fs_colored(Colored in) { return in.color; }
__fragment__ koi_u32_4 fs_id(Colored in) { return koi_u32_4_make(in.id + 1u, 0u, 0u, 1u); }

/* Several targets and depth. */
typedef struct {
  koi_f32_4 a;
  koi_f32_4 b;
  float depth __frag_depth__;
} Mrt;
__fragment__ Mrt fs_mrt(Varyings in, float depth) {
  Mrt o;
  o.a = koi_f32_4_make(1.0f, 0.0f, 0.0f, 1.0f);
  o.b = koi_f32_4_make(0.0f, in.uv.x < 0.5f ? 1.0f : 0.0f, 0.0f, 1.0f);
  o.depth = depth;
  return o;
}

/* Fragment shader writing a buffer (one word per pixel). */
__fragment__ void fs_count(Varyings in, unsigned *hits) {
  unsigned x = (unsigned)in.pos.x, y = (unsigned)in.pos.y;
  hits[y * W + x] += 1u;
}

/* Sampling a texture. */
__fragment__ koi_f32_4 fs_tex(Varyings in, koiw_texture2d t, koiw_sampler s) {
  return koi_texture2d_sample(t, s, in.uv);
}
/* The same with raw WebGPU types. */
__fragment__ koi_f32_4 fs_tex_raw(Varyings in, koi_texture_type(2d, f32) WGPUTextureView t, WGPUSampler s) {
  return koi_texture2d_sample(t, s, in.uv);
}
/* Front-facing and fragment coordinate built-ins. */
__fragment__ koi_f32_4 fs_builtins(Varyings in) {
  float f = koi_front_facing ? 1.0f : 0.0f;
  return koi_f32_4_make(f, koi_frag_coord.x / (float)W, 0.0f, 1.0f);
}

/* Compute passes around a render pass: one writes the vertices, one reads
 * the rendered texture. */
__compute__ koi_workgroup_size(1, 1, 1) void make_tri(koi_f32_2 *pos) {
  pos[0] = koi_f32_2_make(-1, 1);
  pos[1] = koi_f32_2_make(1, 1);
  pos[2] = koi_f32_2_make(-1, -1);
}
__compute__ koi_workgroup_size(1, 1, 1) void read_px(koiw_texture2d t, float *out) {
  out[0] = koi_texture2d_load(t, koi_i32_2_make(2, 2), 0).x;
  out[1] = koi_texture2d_load(t, koi_i32_2_make(13, 13), 0).x;
}

/* ------------------------------------------------------------- helpers */
static koiw_texture make_target(WGPUTextureFormat f, uint32_t samples) {
  koiw_texture t;
  OK(koiw_texture_create(&(koiw_texture_desc){.width = W, .height = H, .format = f, .sample_count = samples}, &t));
  return t;
}
static void read_rgba8(koiw_texture t, unsigned char *img) { OK(koiw_texture_read(img, t, NULL, 0, 0)); }
static koi_dptr(koi_f32_2) upload_tri(void) { /* the top-left half triangle, for vertex pulling */
  koi_f32_2 tri[3] = {{-1, 1}, {1, 1}, {-1, -1}};
  koi_dptr(koi_f32_2) d;
  OK(koi_malloc(&d, sizeof tri));
  OK(koi_memcpy(d, tri, sizeof tri));
  return d;
}
/* An indexed quad and two instances with offsets and tints. */
static void upload_quad(koi_dptr(Vertex) *dquad, koi_dptr(Instance) *dinst, koi_dptr(uint16_t) *didx) {
  Vertex quad[4] = {{{-0.5f, 0.5f}, {{255, 255, 255, 255}}},
                    {{0.0f, 0.5f}, {{255, 255, 255, 255}}},
                    {{-0.5f, 0.0f}, {{255, 255, 255, 255}}},
                    {{0.0f, 0.0f}, {{255, 255, 255, 255}}}};
  Instance inst[2] = {{{-0.5f, 0.5f}, koi_unorm8x4_pack(koi_f32_4_make(1, 0, 0, 1))},
                      {{1.0f, -1.0f}, koi_unorm8x4_pack(koi_f32_4_make(0, 1, 0, 1))}};
  uint16_t idx[6] = {0, 1, 2, 2, 1, 3};
  CHECK(sizeof(Vertex) == 16); /* koi_f32_2 is 8-byte aligned */
  OK(koi_malloc(dquad, sizeof quad));
  OK(koi_malloc(dinst, sizeof inst));
  OK(koi_malloc(didx, sizeof idx));
  OK(koi_memcpy(*dquad, quad, sizeof quad));
  OK(koi_memcpy(*dinst, inst, sizeof inst));
  OK(koi_memcpy(*didx, idx, sizeof idx));
}
static void free_quad(koi_dptr(Vertex) dquad, koi_dptr(Instance) dinst, koi_dptr(uint16_t) didx) {
  OK(koi_free(dquad));
  OK(koi_free(dinst));
  OK(koi_free(didx));
}
static const WGPUDepthStencilState less = {.depthWriteEnabled = WGPUOptionalBool_True,
                                           .depthCompare = WGPUCompareFunction_Less};

/* A full-screen triangle, cleared and drawn. */
void test_graphics_clear_and_draw(void) {
  unsigned char img[W * H * 4];
  koiw_texture rt = make_target(WGPUTextureFormat_RGBA8Unorm, 1);
  OK(koiw_texture_clear(rt.view, (WGPUColor){0, 0, 0, 0}));
  OK(koiw_draw(vs_full, fs_color, koiw_draw_config(.color = {{.view = rt.view}}, .vertex_count = 3), (0.0f), (koi_f32_4_make(1, 0.5f, 0, 1))));
  read_rgba8(rt, img);
  PX(img, 0, 0, 255, 128, 0, 255);
  PX(img, W - 1, H - 1, 255, 128, 0, 255);
  OK(koiw_texture_destroy(rt));
}

/* Load op: keep the previous contents; a triangle over the left-top half
 * from pulled vertices. */
void test_graphics_load_op(void) {
  unsigned char img[W * H * 4];
  koiw_texture rt = make_target(WGPUTextureFormat_RGBA8Unorm, 1);
  OK(koiw_texture_clear(rt.view, (WGPUColor){0, 0, 0, 0}));
  OK(koiw_draw(vs_full, fs_color, koiw_draw_config(.color = {{.view = rt.view}}, .vertex_count = 3), (0.0f), (koi_f32_4_make(1, 0.5f, 0, 1))));

  koi_dptr(koi_f32_2) dtri = upload_tri();
  OK(koiw_draw(vs_pull, fs_solid, koiw_draw_config(.color = {{.view = rt.view}}, .vertex_count = 3), (dtri), (koi_f32_4_make(0, 0, 1, 1))));
  read_rgba8(rt, img);
  PX(img, 0, 0, 0, 0, 255, 255);
  PX(img, W - 1, H - 1, 255, 128, 0, 255);
  OK(koi_free(dtri));
  OK(koiw_texture_destroy(rt));
}

/* Hardware attributes: an indexed quad, instanced twice with offsets and
 * tints; the clear color shows between. */
void test_graphics_attributes(void) {
  unsigned char img[W * H * 4];
  koiw_texture rt = make_target(WGPUTextureFormat_RGBA8Unorm, 1);
  koi_dptr(Vertex) dquad;
  koi_dptr(Instance) dinst;
  koi_dptr(uint16_t) didx;
  upload_quad(&dquad, &dinst, &didx);
  OK(koiw_texture_clear(rt.view, (WGPUColor){0, 0, 0.2, 1}));
  OK(koiw_draw(vs_attrs, fs_colored,
               koiw_draw_config(.color = {{.view = rt.view}}, .indices = didx, .index_format = WGPUIndexFormat_Uint16, .index_count = 6,
                                .instance_count = 2),
               (dquad, dinst), ()));
  read_rgba8(rt, img);
  PX(img, 0, 0, 255, 0, 0, 255);          /* instance 0: x in [-1, -0.5], y in [0.5, 1] */
  PX(img, 3, 3, 255, 0, 0, 255);
  PX(img, 13, 13, 0, 255, 0, 255);        /* instance 1: x in [0.5, 1], y in [-1, -0.5] */
  PX(img, 8, 8, 0, 0, 51, 255);
  PX(img, 13, 3, 0, 0, 51, 255);
  free_quad(dquad, dinst, didx);
  OK(koiw_texture_destroy(rt));
}

/* Integer target and flat instance ids. */
void test_graphics_integer_target(void) {
  unsigned char img[W * H * 4];
  koi_dptr(Vertex) dquad;
  koi_dptr(Instance) dinst;
  koi_dptr(uint16_t) didx;
  upload_quad(&dquad, &dinst, &didx);

  koiw_texture ut = make_target(WGPUTextureFormat_RGBA8Uint, 1);
  OK(koiw_texture_clear(ut.view, (WGPUColor){0, 0, 0, 0}));
  OK(koiw_draw(vs_attrs, fs_id,
               koiw_draw_config(.color = {{.view = ut.view}}, .indices = didx, .index_format = WGPUIndexFormat_Uint16, .index_count = 6,
                                .instance_count = 2),
               (dquad, dinst), ()));
  read_rgba8(ut, img);
  PX(img, 0, 0, 1, 0, 0, 1);
  PX(img, 13, 13, 2, 0, 0, 1);
  PX(img, 8, 8, 0, 0, 0, 0);
  free_quad(dquad, dinst, didx);
  OK(koiw_texture_destroy(ut));
}

/* Depth: a far red triangle, then a near green one, then a farther blue
 * one that fails the test. */
void test_graphics_depth(void) {
  unsigned char img[W * H * 4];
  koiw_texture rt = make_target(WGPUTextureFormat_RGBA8Unorm, 1);
  koiw_texture depth = make_target(WGPUTextureFormat_Depth32Float, 1);
  koiw_depth_stencil_attachment dsa = {.view = depth.view};
  float dv[W * H];

  OK(koiw_texture_clear(rt.view, (WGPUColor){0, 0, 0, 0}));
  OK(koiw_clear_depth(depth.view, 0, 1.0f, 0));
  OK(koiw_draw(vs_full, fs_color, koiw_draw_config(.color = {{.view = rt.view}}, .depth = dsa, .vertex_count = 3, .depth_stencil = less), (0.75f),
               (koi_f32_4_make(1, 0, 0, 1))));
  OK(koiw_draw(vs_full, fs_color, koiw_draw_config(.color = {{.view = rt.view}}, .depth = dsa, .vertex_count = 3, .depth_stencil = less), (0.25f),
               (koi_f32_4_make(0, 1, 0, 1))));
  OK(koiw_draw(vs_full, fs_color, koiw_draw_config(.color = {{.view = rt.view}}, .depth = dsa, .vertex_count = 3, .depth_stencil = less), (0.5f),
               (koi_f32_4_make(0, 0, 1, 1))));
  read_rgba8(rt, img);
  PX(img, 5, 5, 0, 255, 0, 255);
  OK(koiw_texture_read(dv, depth, &(koiw_texture_region){.aspect = WGPUTextureAspect_DepthOnly}, 0, 0));
  CHECK(fabsf(dv[0] - 0.25f) < 1e-6f);
  OK(koiw_texture_destroy(depth));
  OK(koiw_texture_destroy(rt));
}

/* Stencil: mark the left half (scissor) with reference 1, then draw only
 * where the stencil equals 1. */
void test_graphics_stencil(void) {
  unsigned char img[W * H * 4];
  koiw_texture rt = make_target(WGPUTextureFormat_RGBA8Unorm, 1);
  koiw_texture ds = make_target(WGPUTextureFormat_Depth24PlusStencil8, 1);
  koiw_depth_stencil_attachment dsa2 = {.view = ds.view};
  WGPUDepthStencilState mark = {.stencilFront = {.compare = WGPUCompareFunction_Always, .passOp = WGPUStencilOperation_Replace},
                                .stencilBack = {.compare = WGPUCompareFunction_Always, .passOp = WGPUStencilOperation_Replace}};
  WGPUDepthStencilState test = {.stencilFront = {.compare = WGPUCompareFunction_Equal},
                                .stencilBack = {.compare = WGPUCompareFunction_Equal}};
  OK(koiw_texture_clear(rt.view, (WGPUColor){0, 0, 0, 0}));
  OK(koiw_clear_depth(ds.view, 0, 1.0f, 0));
  OK(koiw_draw(vs_full, fs_color,
               koiw_draw_config(.color = {{.view = rt.view, .write_mask = KOIW_COLOR_WRITE_NONE}}, .depth = dsa2,
                              .vertex_count = 3, .depth_stencil = mark, .stencil_reference = 1,
                              .scissor = {0, 0, W / 2, H}),
               (0.0f), (koi_f32_4_make(1, 1, 1, 1))));
  /* The whole target again: a new pass, which loads what the first stored. */
  OK(koiw_draw(vs_full, fs_color,
               koiw_draw_config(.color = {{.view = rt.view}}, .depth = dsa2, .vertex_count = 3, .depth_stencil = test,
                              .stencil_reference = 1),
               (0.0f), (koi_f32_4_make(1, 0, 1, 1))));
  read_rgba8(rt, img);
  PX(img, 2, 8, 255, 0, 255, 255);
  PX(img, 12, 8, 0, 0, 0, 0);
  unsigned char sv[W * H];
  OK(koiw_texture_read(sv, ds, &(koiw_texture_region){.aspect = WGPUTextureAspect_StencilOnly}, 0, 0));
  CHECK(sv[8 * W + 2] == 1 && sv[8 * W + 12] == 0);
  OK(koiw_texture_destroy(ds));
  OK(koiw_texture_destroy(rt));
}

/* Multisampling, resolved: a triangle edge gets intermediate coverage. */
void test_graphics_multisample(void) {
  unsigned char img[W * H * 4];
  koiw_texture rt = make_target(WGPUTextureFormat_RGBA8Unorm, 1);
  koi_dptr(koi_f32_2) dtri = upload_tri();

  koiw_texture ms = make_target(WGPUTextureFormat_RGBA8Unorm, 4);
  OK(koiw_texture_clear(ms.view, (WGPUColor){0, 0, 0, 0}));
  OK(koiw_draw(vs_pull, fs_solid, koiw_draw_config(.color = {{.view = ms.view, .resolve_view = rt.view, .discard = 1}}, .vertex_count = 3), (dtri), (koi_f32_4_make(1, 1, 1, 1))));
  read_rgba8(rt, img);
  PX(img, 0, 0, 255, 255, 255, 255);
  PX(img, W - 1, H - 1, 0, 0, 0, 0);
  {
    int partial = 0;
    for (int i = 0; i < W; ++i) {
      int v = img[(i * W + (W - 1 - i)) * 4];
      partial |= v > 0 && v < 255;
    }
    CHECK(partial);
  }
  OK(koiw_texture_destroy(ms));
  OK(koi_free(dtri));
  OK(koiw_texture_destroy(rt));
}

/* Blending over the clear color. */
void test_graphics_blend(void) {
  unsigned char img[W * H * 4];
  koiw_texture rt = make_target(WGPUTextureFormat_RGBA8Unorm, 1);
  OK(koiw_texture_clear(rt.view, (WGPUColor){0, 0, 1, 1}));
  OK(koiw_draw(vs_full, fs_color, koiw_draw_config(.color = {{.view = rt.view}}, .vertex_count = 3, .blend = &koiw_blend_alpha), (0.0f),
               (koi_f32_4_make(1, 0, 0, 0.5f))));
  read_rgba8(rt, img);
  PX(img, 4, 4, 128, 0, 128, 255);
  /* Blend constant, per-target blend state. */
  WGPUBlendState cblend = {.color = {WGPUBlendOperation_Add, WGPUBlendFactor_Constant, WGPUBlendFactor_Zero},
                           .alpha = {WGPUBlendOperation_Add, WGPUBlendFactor_One, WGPUBlendFactor_Zero}};
  OK(koiw_texture_clear(rt.view, (WGPUColor){0, 0, 0, 0}));
  OK(koiw_draw(vs_full, fs_color,
             koiw_draw_config(.color = {{.view = rt.view, .blend = &cblend}}, .vertex_count = 3,
                            .blend_constant = {0.25, 0.5, 1, 1}),
             (0.0f),
               (koi_f32_4_make(1, 1, 1, 1))));
  read_rgba8(rt, img);
  PX(img, 4, 4, 64, 128, 255, 255);
  OK(koiw_texture_destroy(rt));
}

/* Two targets and frag_depth; a view's format given explicitly. */
void test_graphics_targets_and_frag_depth(void) {
  unsigned char img[W * H * 4];
  koiw_texture rt = make_target(WGPUTextureFormat_RGBA8Unorm, 1);
  koiw_texture depth = make_target(WGPUTextureFormat_Depth32Float, 1);
  koiw_depth_stencil_attachment dsa = {.view = depth.view};
  float dv[W * H];

  koiw_texture rt2 = make_target(WGPUTextureFormat_RGBA8Unorm, 1);
  WGPUTextureView v2 = wgpuTextureCreateView(rt2.texture, NULL);
  OK(koiw_texture_clear(rt.view, (WGPUColor){0, 0, 0, 0}));
  OK(koiw_texture_clear(v2, (WGPUColor){0, 0, 0, 0}));
  OK(koiw_clear_depth(depth.view, 0, 1.0f, 0));
  OK(koiw_draw(vs_full, fs_mrt,
               koiw_draw_config(.color = {{.view = rt.view}, {.view = v2, .format = WGPUTextureFormat_RGBA8Unorm}}, .depth = dsa, .vertex_count = 3,
                                .depth_stencil = {.depthWriteEnabled = WGPUOptionalBool_True,
                                                  .depthCompare = WGPUCompareFunction_Always}),
               (0.0f), (0.625f)));
  wgpuTextureViewRelease(v2);
  read_rgba8(rt, img);
  PX(img, 4, 4, 255, 0, 0, 255);
  read_rgba8(rt2, img);
  PX(img, 2, 4, 0, 255, 0, 255);
  PX(img, 13, 4, 0, 0, 0, 255);
  OK(koiw_texture_read(dv, depth, &(koiw_texture_region){.aspect = WGPUTextureAspect_DepthOnly}, 0, 0));
  CHECK(fabsf(dv[5 * W + 5] - 0.625f) < 1e-6f);
  OK(koiw_texture_destroy(depth));
  OK(koiw_texture_destroy(rt2));
  OK(koiw_texture_destroy(rt));
}

/* A fragment shader writing device memory: one hit per pixel. */
void test_graphics_fragment_writes_memory(void) {
  koiw_texture rt = make_target(WGPUTextureFormat_RGBA8Unorm, 1);
  unsigned h[W * H]; koi_dptr(unsigned) hits;
  OK(koi_malloc(&hits, sizeof h));
  OK(koi_memset(hits, 0, sizeof h));
  OK(koiw_texture_clear(rt.view, (WGPUColor){0, 0, 0, 0}));
  OK(koiw_draw(vs_full, fs_count, koiw_draw_config(.color = {{.view = rt.view, .write_mask = KOIW_COLOR_WRITE_NONE}}, .vertex_count = 3),
               (0.0f), (hits)));
  OK(koi_memcpy(h, hits, sizeof h));
  for (int i = 0; i < W * H; ++i) CHECK(h[i] == 1);
  OK(koi_free(hits));
  OK(koiw_texture_destroy(rt));
}

/* Sampling a texture uploaded from the host: a 2x2 checker, nearest and
 * linear. */
void test_graphics_sampling(void) {
  unsigned char img[W * H * 4];
  koiw_texture rt = make_target(WGPUTextureFormat_RGBA8Unorm, 1);
  koiw_texture chk;
  OK(koiw_texture_create(&(koiw_texture_desc){.width = 2, .height = 2, .format = WGPUTextureFormat_RGBA8Unorm}, &chk));
  unsigned char checker[16] = {255, 0, 0, 255, 0, 255, 0, 255, 0, 0, 255, 255, 255, 255, 255, 255};
  OK(koiw_texture_write(chk, NULL, checker, 0, 0));
  koiw_sampler nearest, linear;
  OK(koiw_sampler_create(NULL, &nearest));
  OK(koiw_sampler_create(&(WGPUSamplerDescriptor){.magFilter = WGPUFilterMode_Linear, .minFilter = WGPUFilterMode_Linear},
                         &linear));
  OK(koiw_texture_clear(rt.view, (WGPUColor){0, 0, 0, 0}));
  OK(koiw_draw(vs_full, fs_tex, koiw_draw_config(.color = {{.view = rt.view}}, .vertex_count = 3), (0.0f), (chk.view, nearest)));
  read_rgba8(rt, img);
  PX(img, 1, 1, 255, 0, 0, 255);
  PX(img, 14, 1, 0, 255, 0, 255);
  PX(img, 1, 14, 0, 0, 255, 255);
  PX(img, 14, 14, 255, 255, 255, 255);
  OK(koiw_texture_clear(rt.view, (WGPUColor){0, 0, 0, 0}));
  OK(koiw_draw(vs_full, fs_tex, koiw_draw_config(.color = {{.view = rt.view}}, .vertex_count = 3), (0.0f), (chk.view, linear)));
  read_rgba8(rt, img);
  {
    const unsigned char *c = img + ((H / 2) * W + W / 2) * 4; /* near the middle: a mix of all four */
    CHECK(c[0] > 60 && c[0] < 200 && c[1] > 60 && c[1] < 200 && c[2] > 60 && c[2] < 200);
  }
  wgpuSamplerRelease(nearest);
  wgpuSamplerRelease(linear);
  OK(koiw_texture_destroy(chk));
  OK(koiw_texture_destroy(rt));
}

/* Drawing with WebGPU objects only: a raw target, texture and sampler. */
void test_graphics_raw(void) {
  WGPUDevice dev = koiw_context_get_device(koi_get_context());
  WGPUTextureDescriptor td = WGPU_TEXTURE_DESCRIPTOR_INIT;
  td.size = (WGPUExtent3D){W, H, 1};
  td.format = WGPUTextureFormat_RGBA8Unorm;
  td.usage = WGPUTextureUsage_RenderAttachment | WGPUTextureUsage_CopySrc;
  WGPUTexture target = wgpuDeviceCreateTexture(dev, &td);
  WGPUTextureView tview = wgpuTextureCreateView(target, NULL);
  td.size = (WGPUExtent3D){2, 2, 1};
  td.usage = WGPUTextureUsage_TextureBinding | WGPUTextureUsage_CopyDst;
  WGPUTexture chk = wgpuDeviceCreateTexture(dev, &td);
  WGPUTextureView cview = wgpuTextureCreateView(chk, NULL);
  unsigned char checker[16] = {255, 0, 0, 255, 0, 255, 0, 255, 0, 0, 255, 255, 255, 255, 255, 255};
  OK(koiw_memcpy_to_texture(&(WGPUTexelCopyTextureInfo){.texture = chk}, NULL, checker, 0, 0));
  WGPUSamplerDescriptor sd = WGPU_SAMPLER_DESCRIPTOR_INIT;
  WGPUSampler s = wgpuDeviceCreateSampler(dev, &sd);
  /* A raw view needs its format. */
  EXPECT(KOI_ERROR_INVALID_VALUE,
         koiw_draw(vs_full, fs_tex_raw, koiw_draw_config(.color = {{.view = tview}}, .vertex_count = 3), (0.0f), (cview, s)));
  CHECK(strstr(koi_get_error_string(), "needs its format"));
  OK(koiw_texture_clear(tview, (WGPUColor){0, 0, 0, 0}));
  OK(koiw_draw(vs_full, fs_tex_raw, koiw_draw_config(.color = {{.view = tview, .format = WGPUTextureFormat_RGBA8Unorm}}, .vertex_count = 3), (0.0f), (cview, s)));
  unsigned char img[W * H * 4];
  OK(koiw_memcpy_from_texture(img, &(WGPUTexelCopyTextureInfo){.texture = target}, NULL, 0, 0));
  PX(img, 1, 1, 255, 0, 0, 255);
  PX(img, 14, 14, 255, 255, 255, 255);
  wgpuSamplerRelease(s);
  wgpuTextureViewRelease(cview);
  wgpuTextureRelease(chk);
  wgpuTextureViewRelease(tview);
  wgpuTextureRelease(target);
}

/* Built-ins: front facing (counter-clockwise in clip space is front) and
 * the fragment coordinate. vs_full winds clockwise: a back face. */
void test_graphics_builtins(void) {
  unsigned char img[W * H * 4];
  koiw_texture rt = make_target(WGPUTextureFormat_RGBA8Unorm, 1);
  OK(koiw_texture_clear(rt.view, (WGPUColor){0, 0, 0, 0}));
  OK(koiw_draw(vs_full, fs_builtins, koiw_draw_config(.color = {{.view = rt.view}}, .vertex_count = 3, .primitive = {.cullMode = WGPUCullMode_Back}),
               (0.0f), ()));
  read_rgba8(rt, img);
  PX(img, 0, 0, 0, 0, 0, 0);
  OK(koiw_texture_clear(rt.view, (WGPUColor){0, 0, 0, 0}));
  OK(koiw_draw(vs_full, fs_builtins, koiw_draw_config(.color = {{.view = rt.view}}, .vertex_count = 3, .primitive = {.cullMode = WGPUCullMode_Front}),
               (0.0f), ()));
  read_rgba8(rt, img);
  PX(img, 0, 0, 0, 8, 0, 255);
  PX(img, 8, 0, 0, 136, 0, 255);
  OK(koiw_texture_destroy(rt));
}

/* Indirect draws. */
void test_graphics_indirect(void) {
  unsigned char img[W * H * 4];
  koiw_texture rt = make_target(WGPUTextureFormat_RGBA8Unorm, 1);
  uint32_t args[4] = {3, 1, 0, 0};
  koi_dptr(uint32_t) dargs;
  OK(koi_malloc(&dargs, sizeof args));
  OK(koi_memcpy(dargs, args, sizeof args));
  OK(koiw_texture_clear(rt.view, (WGPUColor){0, 0, 0, 0}));
  OK(koiw_draw(vs_full, fs_color, koiw_draw_config(.color = {{.view = rt.view}}, .indirect = dargs), (0.0f), (koi_f32_4_make(0, 1, 1, 1))));
  read_rgba8(rt, img);
  PX(img, 9, 9, 0, 255, 255, 255);
  OK(koi_free(dargs));
  OK(koiw_texture_destroy(rt));
}

/* Depth only, and koiw_draw_prepare (pipeline only). */
void test_graphics_depth_only_and_prepare(void) {
  koiw_texture rt = make_target(WGPUTextureFormat_RGBA8Unorm, 1);
  koiw_texture depth = make_target(WGPUTextureFormat_Depth32Float, 1);
  koiw_depth_stencil_attachment dsa = {.view = depth.view};
  float dv[W * H];

  OK(koiw_clear_depth(depth.view, 0, 1.0f, 0));
  OK(koiw_draw_depth_only(vs_full, koiw_draw_config(.depth = dsa, .vertex_count = 3, .depth_stencil = less), (0.125f)));
  OK(koiw_texture_read(dv, depth, &(koiw_texture_region){.aspect = WGPUTextureAspect_DepthOnly}, 0, 0));
  CHECK(fabsf(dv[3] - 0.125f) < 1e-6f);
  OK(koiw_texture_clear(rt.view, (WGPUColor){0, 0, 0, 0}));
  OK(koiw_draw_prepare(vs_full, fs_color, koiw_draw_config(.color = {{.view = rt.view}}, .vertex_count = 3), (0.0f), (koi_f32_4_make(0, 0, 0, 1))));
  OK(koiw_texture_destroy(depth));
  OK(koiw_texture_destroy(rt));
}

/* A render pass the program began on its own encoder. */
void test_graphics_program_pass(void) {
  unsigned char img[W * H * 4];
  koiw_texture rt = make_target(WGPUTextureFormat_RGBA8Unorm, 1);
  WGPUDevice dev = koiw_context_get_device(koi_get_context());
  WGPUCommandEncoder enc = wgpuDeviceCreateCommandEncoder(dev, NULL);
  WGPURenderPassColorAttachment ca = WGPU_RENDER_PASS_COLOR_ATTACHMENT_INIT;
  WGPUTextureView view = wgpuTextureCreateView(rt.texture, NULL);
  ca.view = view;
  ca.loadOp = WGPULoadOp_Clear;
  ca.storeOp = WGPUStoreOp_Store;
  WGPURenderPassDescriptor rpd = WGPU_RENDER_PASS_DESCRIPTOR_INIT;
  rpd.colorAttachmentCount = 1;
  rpd.colorAttachments = &ca;
  WGPURenderPassEncoder rpe = wgpuCommandEncoderBeginRenderPass(enc, &rpd);
  OK(koiw_set_render_pass(rpe, &(koiw_render_targets){.color = {WGPUTextureFormat_RGBA8Unorm}}));
  CHECK(koiw_get_render_pass() == rpe);
  /* Draws without targets go into it; nothing else can be recorded. */
  OK(koiw_draw(vs_full, fs_color, koiw_draw_config(.vertex_count = 3), (0.0f), (koi_f32_4_make(1, 1, 0, 1))));
  EXPECT(KOI_ERROR_INVALID_VALUE, koiw_draw(vs_full, fs_color, koiw_draw_config(.color = {{.view = rt.view}}, .vertex_count = 3),
                                         (0.0f), (koi_f32_4_make(1, 1, 0, 1))));
  EXPECT(KOI_ERROR_INVALID_VALUE, koiw_texture_clear(rt.view, (WGPUColor){0, 0, 0, 0}));
  EXPECT(KOI_ERROR_INVALID_VALUE, koi_submit());
  EXPECT(KOI_ERROR_INVALID_VALUE, koi_device_synchronize());
  EXPECT(KOI_ERROR_INVALID_VALUE, koi_wait_frame());
  OK(koiw_set_render_pass(NULL, NULL));
  CHECK(koiw_get_render_pass() == NULL);
  wgpuRenderPassEncoderEnd(rpe);
  WGPUCommandBuffer cb = wgpuCommandEncoderFinish(enc, NULL);
  wgpuQueueSubmit(wgpuDeviceGetQueue(dev), 1, &cb);
  wgpuCommandBufferRelease(cb);
  wgpuRenderPassEncoderRelease(rpe);
  wgpuCommandEncoderRelease(enc);
  wgpuTextureViewRelease(view);
  read_rgba8(rt, img);
  PX(img, 7, 7, 255, 255, 0, 255);

  OK(koi_wait_frame());
  OK(koiw_texture_destroy(rt));
}

/* Compute, render and compute recorded into one encoder and submitted
 * once: Koi's pending encoder and the program's. */
static void compute_render_compute(int program) {
  koiw_texture rt = make_target(WGPUTextureFormat_RGBA8Unorm, 1);
  koi_dptr(koi_f32_2) tri;
  float h[2] = {0, 0};
  koi_dptr(float) out;
  OK(koi_malloc(&tri, 3 * sizeof *tri));
  OK(koi_malloc(&out, sizeof h));
  OK(koi_memset(tri, 0, 3 * sizeof *tri));
  WGPUDevice dev = koiw_context_get_device(koi_get_context());
  WGPUCommandEncoder enc = NULL;
  if (program) {
    enc = wgpuDeviceCreateCommandEncoder(dev, NULL);
    OK(koiw_set_command_encoder(enc));
  } else {
    OK(koi_submit()); /* the memset: the rest goes into one new encoder */
  }
  OK(koi_launch(make_tri, koi_dim3_make(1, 1, 1), tri));
  OK(koiw_texture_clear(rt.view, (WGPUColor){0, 0, 0, 1}));
  OK(koiw_draw(vs_pull, fs_solid, koiw_draw_config(.color = {{.view = rt.view}}, .vertex_count = 3), (tri), (koi_f32_4_make(1, 0, 0, 1))));
  CHECK(koiw_get_render_pass() != NULL);
  OK(koi_launch(read_px, koi_dim3_make(1, 1, 1), rt.view, out)); /* ends the render pass */
  CHECK(koiw_get_render_pass() == NULL);
  CHECK(program || koiw_get_command_encoder() != NULL); /* still pending */
  if (program) {
    OK(koiw_set_command_encoder(NULL));
    WGPUCommandBuffer cb = wgpuCommandEncoderFinish(enc, NULL);
    wgpuQueueSubmit(wgpuDeviceGetQueue(dev), 1, &cb);
    wgpuCommandBufferRelease(cb);
    wgpuCommandEncoderRelease(enc);
  }
  OK(koi_memcpy(h, out, sizeof h)); /* submits Koi's encoder */
  TEST_ASSERT_EQUAL_FLOAT(1.0f, h[0]); /* inside the triangle */
  TEST_ASSERT_EQUAL_FLOAT(0.0f, h[1]); /* outside */
  OK(koi_free(tri));
  OK(koi_free(out));
  OK(koiw_texture_destroy(rt));
}
void test_graphics_one_encoder(void) { compute_render_compute(0); }
void test_graphics_one_encoder_program(void) { compute_render_compute(1); }

/* Implicit render passes: consecutive draws to the same targets share one,
 * which anything else recorded ends; a clear between draws starts a new
 * pass that clears; draws need targets or the program's pass. */
void test_graphics_implicit_passes(void) {
  unsigned char img[W * H * 4];
  koiw_texture rt = make_target(WGPUTextureFormat_RGBA8Unorm, 1), rt2 = make_target(WGPUTextureFormat_RGBA8Unorm, 1);
  CHECK(koiw_get_render_pass() == NULL);
  EXPECT(KOI_ERROR_INVALID_VALUE, koiw_draw(vs_full, fs_color, koiw_draw_config(.vertex_count = 3), (0.0f),
                                         (koi_f32_4_make(1, 1, 1, 1))));
  CHECK(strstr(koi_get_error_string(), "no targets"));
  OK(koiw_texture_clear(rt.view, (WGPUColor){0, 0, 1, 1}));
  CHECK(koiw_get_render_pass() == NULL); /* a pending clear */
  OK(koiw_draw(vs_full, fs_color, koiw_draw_config(.color = {{.view = rt.view}}, .vertex_count = 3,
                                               .scissor = {0, 0, W / 2, H}),
             (0.0f), (koi_f32_4_make(1, 0, 0, 1))));
  WGPURenderPassEncoder p = koiw_get_render_pass();
  CHECK(p != NULL);
  OK(koiw_draw(vs_full, fs_color, koiw_draw_config(.color = {{.view = rt.view}}, .vertex_count = 3,
                                               .scissor = {0, 0, W / 4, H}),
             (0.0f), (koi_f32_4_make(0, 1, 0, 1))));
  CHECK(koiw_get_render_pass() == p); /* the same pass */
  read_rgba8(rt, img);
  CHECK(koiw_get_render_pass() == NULL);
  PX(img, 1, 1, 0, 255, 0, 255);
  PX(img, W / 2 - 1, 1, 255, 0, 0, 255);
  PX(img, W - 1, 1, 0, 0, 255, 255);
  /* A clear between draws to the same target. */
  OK(koiw_draw(vs_full, fs_color, koiw_draw_config(.color = {{.view = rt.view}}, .vertex_count = 3), (0.0f),
             (koi_f32_4_make(1, 1, 1, 1))));
  OK(koiw_texture_clear(rt.view, (WGPUColor){0, 0, 0, 1}));
  OK(koiw_texture_clear(rt2.view, (WGPUColor){1, 0, 1, 1})); /* not drawn to: a clear of its own */
  OK(koiw_draw(vs_full, fs_color, koiw_draw_config(.color = {{.view = rt.view}}, .vertex_count = 3,
                                               .scissor = {0, 0, 1, 1}),
             (0.0f), (koi_f32_4_make(1, 1, 0, 1))));
  read_rgba8(rt, img);
  PX(img, 0, 0, 255, 255, 0, 255);
  PX(img, 5, 5, 0, 0, 0, 255);
  read_rgba8(rt2, img);
  PX(img, 5, 5, 255, 0, 255, 255);
  /* A depth format check. */
  EXPECT(KOI_ERROR_INVALID_VALUE, koiw_clear_depth(rt.view, 0, 1.0f, 0));
  OK(koiw_texture_destroy(rt));
  OK(koiw_texture_destroy(rt2));
}
