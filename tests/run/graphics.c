/* Graphics: draws into offscreen textures, read back and checked. Covers
 * vertex pulling and hardware vertex attributes (cw_vertex_field, packed
 * wrappers, instancing, indices), depth, stencil, multisampling, blending,
 * multiple render targets with frag_depth, wrapped encoders and indirect
 * draws. */
#include "cwtest.h"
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
  cw_f32_4 pos __position__;
  cw_f32_2 uv;
} Varyings;

/* A triangle covering the whole target, at depth z. */
__vertex__ Varyings vs_full(float z) {
  unsigned i = cw_vertex_index;
  cw_f32_2 p = cw_f32_2_make((float)((i << 1) & 2u), (float)(i & 2u));
  Varyings o;
  o.pos = cw_f32_4_make(p.x * 2.0f - 1.0f, 1.0f - p.y * 2.0f, z, 1.0f);
  o.uv = p;
  return o;
}
__fragment__ cw_f32_4 fs_color(Varyings in, cw_f32_4 color) { return color; }

/* Vertex pulling from a storage buffer. */
__vertex__ cw_f32_4 vs_pull(const cw_f32_2 *pos) {
  cw_f32_2 p = pos[cw_vertex_index];
  return cw_f32_4_make(p.x, p.y, 0.0f, 1.0f);
}
__fragment__ cw_f32_4 fs_solid(cw_f32_4 pos, cw_f32_4 color) { return color; }

/* Hardware vertex attributes. */
typedef struct {
  cw_f32_2 pos;
  cw_vertex_field(unorm8x4) color;
} Vertex;
typedef struct {
  cw_f32_2 offset;
  cw_unorm8x4 tint; /* packed: read as a u32, unpacked in the shader */
} Instance;
typedef struct {
  cw_f32_4 pos __position__;
  cw_f32_4 color;
  unsigned id __flat__;
} Colored;

__vertex__ Colored vs_attrs(__vertex__ const Vertex *v, __instance__ const Instance *inst) {
  Colored o;
  o.pos = cw_f32_4_make(v->pos.x + inst->offset.x, v->pos.y + inst->offset.y, 0.0f, 1.0f);
  cw_f32_4 t = cw_unorm8x4_unpack(inst->tint), c = cw_vertex_unpack(v->color);
  o.color = cw_f32_4_make(c.x * t.x, c.y * t.y, c.z * t.z, c.w * t.w);
  o.id = cw_instance_index;
  return o;
}
__fragment__ cw_f32_4 fs_colored(Colored in) { return in.color; }
__fragment__ cw_u32_4 fs_id(Colored in) { return cw_u32_4_make(in.id + 1u, 0u, 0u, 1u); }

/* Several targets and depth. */
typedef struct {
  cw_f32_4 a;
  cw_f32_4 b;
  float depth __frag_depth__;
} Mrt;
__fragment__ Mrt fs_mrt(Varyings in, float depth) {
  Mrt o;
  o.a = cw_f32_4_make(1.0f, 0.0f, 0.0f, 1.0f);
  o.b = cw_f32_4_make(0.0f, in.uv.x < 0.5f ? 1.0f : 0.0f, 0.0f, 1.0f);
  o.depth = depth;
  return o;
}

/* Fragment shader writing a buffer (one word per pixel). */
__fragment__ void fs_count(Varyings in, unsigned *hits) {
  unsigned x = (unsigned)in.pos.x, y = (unsigned)in.pos.y;
  hits[y * W + x] += 1u;
}

/* Sampling a texture. */
__fragment__ cw_f32_4 fs_tex(Varyings in, cw_texture2d t, cw_sampler s) {
  return cw_texture2d_sample(t, s, in.uv);
}
/* The same with raw WebGPU types. */
__fragment__ cw_f32_4 fs_tex_raw(Varyings in, cw_texture_type(2d, f32) WGPUTextureView t, WGPUSampler s) {
  return cw_texture2d_sample(t, s, in.uv);
}
/* Front-facing and fragment coordinate built-ins. */
__fragment__ cw_f32_4 fs_builtins(Varyings in) {
  float f = cw_front_facing ? 1.0f : 0.0f;
  return cw_f32_4_make(f, cw_frag_coord.x / (float)W, 0.0f, 1.0f);
}

/* ------------------------------------------------------------- helpers */
static cw_texture make_target(WGPUTextureFormat f, uint32_t samples) {
  cw_texture t;
  OK(cw_texture_create(&(cw_texture_desc){.width = W, .height = H, .format = f, .sample_count = samples}, &t));
  return t;
}
static void read_rgba8(cw_texture t, unsigned char *img) { OK(cw_texture_read(img, t, NULL, 0, 0)); }
static cw_f32_2 *upload_tri(void) { /* the top-left half triangle, for vertex pulling */
  cw_f32_2 tri[3] = {{-1, 1}, {1, 1}, {-1, -1}};
  cw_f32_2 *d;
  OK(cw_malloc((void **)&d, sizeof tri));
  OK(cw_memcpy(d, tri, sizeof tri));
  return d;
}
/* An indexed quad and two instances with offsets and tints. */
static void upload_quad(Vertex **dquad, Instance **dinst, uint16_t **didx) {
  Vertex quad[4] = {{{-0.5f, 0.5f}, {{255, 255, 255, 255}}},
                    {{0.0f, 0.5f}, {{255, 255, 255, 255}}},
                    {{-0.5f, 0.0f}, {{255, 255, 255, 255}}},
                    {{0.0f, 0.0f}, {{255, 255, 255, 255}}}};
  Instance inst[2] = {{{-0.5f, 0.5f}, cw_unorm8x4_pack(cw_f32_4_make(1, 0, 0, 1))},
                      {{1.0f, -1.0f}, cw_unorm8x4_pack(cw_f32_4_make(0, 1, 0, 1))}};
  uint16_t idx[6] = {0, 1, 2, 2, 1, 3};
  CHECK(sizeof(Vertex) == 16); /* cw_f32_2 is 8-byte aligned */
  OK(cw_malloc((void **)dquad, sizeof quad));
  OK(cw_malloc((void **)dinst, sizeof inst));
  OK(cw_malloc((void **)didx, sizeof idx));
  OK(cw_memcpy(*dquad, quad, sizeof quad));
  OK(cw_memcpy(*dinst, inst, sizeof inst));
  OK(cw_memcpy(*didx, idx, sizeof idx));
}
static void free_quad(Vertex *dquad, Instance *dinst, uint16_t *didx) {
  OK(cw_free(dquad));
  OK(cw_free(dinst));
  OK(cw_free(didx));
}
static const WGPUDepthStencilState less = {.depthWriteEnabled = WGPUOptionalBool_True,
                                           .depthCompare = WGPUCompareFunction_Less};

/* A full-screen triangle, cleared and drawn. */
void test_graphics_clear_and_draw(void) {
  unsigned char img[W * H * 4];
  cw_render_pass *pass;
  cw_texture rt = make_target(WGPUTextureFormat_RGBA8Unorm, 1);
  OK(cw_render_pass_begin(&(cw_render_pass_desc){.color = {{.view = rt.view}}}, &pass));
  OK(cw_draw(pass, vs_full, fs_color, cw_draw_config(.vertex_count = 3), (0.0f), (cw_f32_4_make(1, 0.5f, 0, 1))));
  OK(cw_render_pass_end(pass));
  read_rgba8(rt, img);
  PX(img, 0, 0, 255, 128, 0, 255);
  PX(img, W - 1, H - 1, 255, 128, 0, 255);
  OK(cw_texture_destroy(rt));
}

/* Load op: keep the previous contents; a triangle over the left-top half
 * from pulled vertices. */
void test_graphics_load_op(void) {
  unsigned char img[W * H * 4];
  cw_render_pass *pass;
  cw_texture rt = make_target(WGPUTextureFormat_RGBA8Unorm, 1);
  OK(cw_render_pass_begin(&(cw_render_pass_desc){.color = {{.view = rt.view}}}, &pass));
  OK(cw_draw(pass, vs_full, fs_color, cw_draw_config(.vertex_count = 3), (0.0f), (cw_f32_4_make(1, 0.5f, 0, 1))));
  OK(cw_render_pass_end(pass));

  cw_f32_2 *dtri = upload_tri();
  OK(cw_render_pass_begin(&(cw_render_pass_desc){.color = {{.view = rt.view, .load_op = WGPULoadOp_Load}}}, &pass));
  OK(cw_draw(pass, vs_pull, fs_solid, cw_draw_config(.vertex_count = 3), (dtri), (cw_f32_4_make(0, 0, 1, 1))));
  OK(cw_render_pass_end(pass));
  read_rgba8(rt, img);
  PX(img, 0, 0, 0, 0, 255, 255);
  PX(img, W - 1, H - 1, 255, 128, 0, 255);
  OK(cw_free(dtri));
  OK(cw_texture_destroy(rt));
}

/* Hardware attributes: an indexed quad, instanced twice with offsets and
 * tints; the clear color shows between. */
void test_graphics_attributes(void) {
  unsigned char img[W * H * 4];
  cw_render_pass *pass;
  cw_texture rt = make_target(WGPUTextureFormat_RGBA8Unorm, 1);
  Vertex *dquad;
  Instance *dinst;
  uint16_t *didx;
  upload_quad(&dquad, &dinst, &didx);
  OK(cw_render_pass_begin(
      &(cw_render_pass_desc){.color = {{.view = rt.view, .clear_value = {0, 0, 0.2, 1}}}}, &pass));
  OK(cw_draw(pass, vs_attrs, fs_colored,
               cw_draw_config(.indices = didx, .index_format = WGPUIndexFormat_Uint16, .index_count = 6,
                                .instance_count = 2),
               (dquad, dinst), ()));
  OK(cw_render_pass_end(pass));
  read_rgba8(rt, img);
  PX(img, 0, 0, 255, 0, 0, 255);          /* instance 0: x in [-1, -0.5], y in [0.5, 1] */
  PX(img, 3, 3, 255, 0, 0, 255);
  PX(img, 13, 13, 0, 255, 0, 255);        /* instance 1: x in [0.5, 1], y in [-1, -0.5] */
  PX(img, 8, 8, 0, 0, 51, 255);
  PX(img, 13, 3, 0, 0, 51, 255);
  free_quad(dquad, dinst, didx);
  OK(cw_texture_destroy(rt));
}

/* Integer target and flat instance ids. */
void test_graphics_integer_target(void) {
  unsigned char img[W * H * 4];
  cw_render_pass *pass;
  Vertex *dquad;
  Instance *dinst;
  uint16_t *didx;
  upload_quad(&dquad, &dinst, &didx);

  cw_texture ut = make_target(WGPUTextureFormat_RGBA8Uint, 1);
  OK(cw_render_pass_begin(&(cw_render_pass_desc){.color = {{.view = ut.view}}}, &pass));
  OK(cw_draw(pass, vs_attrs, fs_id,
               cw_draw_config(.indices = didx, .index_format = WGPUIndexFormat_Uint16, .index_count = 6,
                                .instance_count = 2),
               (dquad, dinst), ()));
  OK(cw_render_pass_end(pass));
  read_rgba8(ut, img);
  PX(img, 0, 0, 1, 0, 0, 1);
  PX(img, 13, 13, 2, 0, 0, 1);
  PX(img, 8, 8, 0, 0, 0, 0);
  free_quad(dquad, dinst, didx);
  OK(cw_texture_destroy(ut));
}

/* Depth: a far red triangle, then a near green one, then a farther blue
 * one that fails the test. */
void test_graphics_depth(void) {
  unsigned char img[W * H * 4];
  cw_render_pass *pass;
  cw_texture rt = make_target(WGPUTextureFormat_RGBA8Unorm, 1);
  cw_texture depth = make_target(WGPUTextureFormat_Depth32Float, 1);
  cw_depth_stencil_attachment dsa = {.view = depth.view, .depth_clear_value = 1.0f};
  float dv[W * H];

  OK(cw_render_pass_begin(&(cw_render_pass_desc){.color = {{.view = rt.view}}, .depth_stencil = &dsa}, &pass));
  OK(cw_draw(pass, vs_full, fs_color, cw_draw_config(.vertex_count = 3, .depth_stencil = less), (0.75f),
               (cw_f32_4_make(1, 0, 0, 1))));
  OK(cw_draw(pass, vs_full, fs_color, cw_draw_config(.vertex_count = 3, .depth_stencil = less), (0.25f),
               (cw_f32_4_make(0, 1, 0, 1))));
  OK(cw_draw(pass, vs_full, fs_color, cw_draw_config(.vertex_count = 3, .depth_stencil = less), (0.5f),
               (cw_f32_4_make(0, 0, 1, 1))));
  OK(cw_render_pass_end(pass));
  read_rgba8(rt, img);
  PX(img, 5, 5, 0, 255, 0, 255);
  OK(cw_texture_read(dv, depth, &(cw_texture_region){.aspect = WGPUTextureAspect_DepthOnly}, 0, 0));
  CHECK(fabsf(dv[0] - 0.25f) < 1e-6f);
  OK(cw_texture_destroy(depth));
  OK(cw_texture_destroy(rt));
}

/* Stencil: mark the left half (scissor) with reference 1, then draw only
 * where the stencil equals 1. */
void test_graphics_stencil(void) {
  unsigned char img[W * H * 4];
  cw_render_pass *pass;
  cw_texture rt = make_target(WGPUTextureFormat_RGBA8Unorm, 1);
  cw_texture ds = make_target(WGPUTextureFormat_Depth24PlusStencil8, 1);
  cw_depth_stencil_attachment dsa2 = {.view = ds.view, .depth_clear_value = 1.0f};
  WGPUDepthStencilState mark = {.stencilFront = {.compare = WGPUCompareFunction_Always, .passOp = WGPUStencilOperation_Replace},
                                .stencilBack = {.compare = WGPUCompareFunction_Always, .passOp = WGPUStencilOperation_Replace}};
  WGPUDepthStencilState test = {.stencilFront = {.compare = WGPUCompareFunction_Equal},
                                .stencilBack = {.compare = WGPUCompareFunction_Equal}};
  OK(cw_render_pass_begin(&(cw_render_pass_desc){.color = {{.view = rt.view}}, .depth_stencil = &dsa2}, &pass));
  cw_render_pass_set_stencil_reference(pass, 1);
  cw_render_pass_set_scissor(pass, 0, 0, W / 2, H);
  OK(cw_draw(pass, vs_full, fs_color,
               cw_draw_config(.vertex_count = 3, .depth_stencil = mark,
                                .targets = {{.write_mask = CW_COLOR_WRITE_NONE}}),
               (0.0f), (cw_f32_4_make(1, 1, 1, 1))));
  cw_render_pass_set_scissor(pass, 0, 0, W, H);
  OK(cw_draw(pass, vs_full, fs_color, cw_draw_config(.vertex_count = 3, .depth_stencil = test), (0.0f),
               (cw_f32_4_make(1, 0, 1, 1))));
  OK(cw_render_pass_end(pass));
  read_rgba8(rt, img);
  PX(img, 2, 8, 255, 0, 255, 255);
  PX(img, 12, 8, 0, 0, 0, 0);
  unsigned char sv[W * H];
  OK(cw_texture_read(sv, ds, &(cw_texture_region){.aspect = WGPUTextureAspect_StencilOnly}, 0, 0));
  CHECK(sv[8 * W + 2] == 1 && sv[8 * W + 12] == 0);
  OK(cw_texture_destroy(ds));
  OK(cw_texture_destroy(rt));
}

/* Multisampling, resolved: a triangle edge gets intermediate coverage. */
void test_graphics_multisample(void) {
  unsigned char img[W * H * 4];
  cw_render_pass *pass;
  cw_texture rt = make_target(WGPUTextureFormat_RGBA8Unorm, 1);
  cw_f32_2 *dtri = upload_tri();

  cw_texture ms = make_target(WGPUTextureFormat_RGBA8Unorm, 4);
  OK(cw_render_pass_begin(&(cw_render_pass_desc){.color = {{.view = ms.view, .resolve_view = rt.view,
                                                                .store_op = WGPUStoreOp_Discard}}},
                            &pass));
  OK(cw_draw(pass, vs_pull, fs_solid, cw_draw_config(.vertex_count = 3), (dtri), (cw_f32_4_make(1, 1, 1, 1))));
  OK(cw_render_pass_end(pass));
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
  OK(cw_texture_destroy(ms));
  OK(cw_free(dtri));
  OK(cw_texture_destroy(rt));
}

/* Blending over the clear color. */
void test_graphics_blend(void) {
  unsigned char img[W * H * 4];
  cw_render_pass *pass;
  cw_texture rt = make_target(WGPUTextureFormat_RGBA8Unorm, 1);
  OK(cw_render_pass_begin(&(cw_render_pass_desc){.color = {{.view = rt.view, .clear_value = {0, 0, 1, 1}}}}, &pass));
  OK(cw_draw(pass, vs_full, fs_color, cw_draw_config(.vertex_count = 3, .blend = &cw_blend_alpha), (0.0f),
               (cw_f32_4_make(1, 0, 0, 0.5f))));
  OK(cw_render_pass_end(pass));
  read_rgba8(rt, img);
  PX(img, 4, 4, 128, 0, 128, 255);
  /* Blend constant, per-target blend state. */
  WGPUBlendState cblend = {.color = {WGPUBlendOperation_Add, WGPUBlendFactor_Constant, WGPUBlendFactor_Zero},
                           .alpha = {WGPUBlendOperation_Add, WGPUBlendFactor_One, WGPUBlendFactor_Zero}};
  OK(cw_render_pass_begin(&(cw_render_pass_desc){.color = {{.view = rt.view}}}, &pass));
  cw_render_pass_set_blend_constant(pass, (WGPUColor){0.25, 0.5, 1, 1});
  OK(cw_draw(pass, vs_full, fs_color, cw_draw_config(.vertex_count = 3, .targets = {{.blend = &cblend}}), (0.0f),
               (cw_f32_4_make(1, 1, 1, 1))));
  OK(cw_render_pass_end(pass));
  read_rgba8(rt, img);
  PX(img, 4, 4, 64, 128, 255, 255);
  OK(cw_texture_destroy(rt));
}

/* Two targets and frag_depth; a view's format given explicitly. */
void test_graphics_targets_and_frag_depth(void) {
  unsigned char img[W * H * 4];
  cw_render_pass *pass;
  cw_texture rt = make_target(WGPUTextureFormat_RGBA8Unorm, 1);
  cw_texture depth = make_target(WGPUTextureFormat_Depth32Float, 1);
  cw_depth_stencil_attachment dsa = {.view = depth.view, .depth_clear_value = 1.0f};
  float dv[W * H];

  cw_texture rt2 = make_target(WGPUTextureFormat_RGBA8Unorm, 1);
  WGPUTextureView v2 = wgpuTextureCreateView(rt2.texture, NULL);
  OK(cw_render_pass_begin(&(cw_render_pass_desc){.color = {{.view = rt.view},
                                                               {.view = v2, .format = WGPUTextureFormat_RGBA8Unorm}},
                                                     .depth_stencil = &dsa},
                            &pass));
  OK(cw_draw(pass, vs_full, fs_mrt,
               cw_draw_config(.vertex_count = 3,
                                .depth_stencil = {.depthWriteEnabled = WGPUOptionalBool_True,
                                                  .depthCompare = WGPUCompareFunction_Always}),
               (0.0f), (0.625f)));
  OK(cw_render_pass_end(pass));
  wgpuTextureViewRelease(v2);
  read_rgba8(rt, img);
  PX(img, 4, 4, 255, 0, 0, 255);
  read_rgba8(rt2, img);
  PX(img, 2, 4, 0, 255, 0, 255);
  PX(img, 13, 4, 0, 0, 0, 255);
  OK(cw_texture_read(dv, depth, &(cw_texture_region){.aspect = WGPUTextureAspect_DepthOnly}, 0, 0));
  CHECK(fabsf(dv[5 * W + 5] - 0.625f) < 1e-6f);
  OK(cw_texture_destroy(depth));
  OK(cw_texture_destroy(rt2));
  OK(cw_texture_destroy(rt));
}

/* A fragment shader writing device memory: one hit per pixel. */
void test_graphics_fragment_writes_memory(void) {
  cw_render_pass *pass;
  cw_texture rt = make_target(WGPUTextureFormat_RGBA8Unorm, 1);
  unsigned *hits, h[W * H];
  OK(cw_malloc((void **)&hits, sizeof h));
  OK(cw_memset(hits, 0, sizeof h));
  OK(cw_render_pass_begin(&(cw_render_pass_desc){.color = {{.view = rt.view}}}, &pass));
  OK(cw_draw(pass, vs_full, fs_count, cw_draw_config(.vertex_count = 3, .targets = {{.write_mask = CW_COLOR_WRITE_NONE}}),
               (0.0f), (hits)));
  OK(cw_render_pass_end(pass));
  OK(cw_memcpy(h, hits, sizeof h));
  for (int i = 0; i < W * H; ++i) CHECK(h[i] == 1);
  OK(cw_free(hits));
  OK(cw_texture_destroy(rt));
}

/* Sampling a texture uploaded from the host: a 2x2 checker, nearest and
 * linear. */
void test_graphics_sampling(void) {
  unsigned char img[W * H * 4];
  cw_render_pass *pass;
  cw_texture rt = make_target(WGPUTextureFormat_RGBA8Unorm, 1);
  cw_texture chk;
  OK(cw_texture_create(&(cw_texture_desc){.width = 2, .height = 2, .format = WGPUTextureFormat_RGBA8Unorm}, &chk));
  unsigned char checker[16] = {255, 0, 0, 255, 0, 255, 0, 255, 0, 0, 255, 255, 255, 255, 255, 255};
  OK(cw_texture_write(chk, NULL, checker, 0, 0));
  cw_sampler nearest, linear;
  OK(cw_sampler_create(NULL, &nearest));
  OK(cw_sampler_create(&(WGPUSamplerDescriptor){.magFilter = WGPUFilterMode_Linear, .minFilter = WGPUFilterMode_Linear},
                         &linear));
  OK(cw_render_pass_begin(&(cw_render_pass_desc){.color = {{.view = rt.view}}}, &pass));
  OK(cw_draw(pass, vs_full, fs_tex, cw_draw_config(.vertex_count = 3), (0.0f), (chk.view, nearest)));
  OK(cw_render_pass_end(pass));
  read_rgba8(rt, img);
  PX(img, 1, 1, 255, 0, 0, 255);
  PX(img, 14, 1, 0, 255, 0, 255);
  PX(img, 1, 14, 0, 0, 255, 255);
  PX(img, 14, 14, 255, 255, 255, 255);
  OK(cw_render_pass_begin(&(cw_render_pass_desc){.color = {{.view = rt.view}}}, &pass));
  OK(cw_draw(pass, vs_full, fs_tex, cw_draw_config(.vertex_count = 3), (0.0f), (chk.view, linear)));
  OK(cw_render_pass_end(pass));
  read_rgba8(rt, img);
  {
    const unsigned char *c = img + ((H / 2) * W + W / 2) * 4; /* near the middle: a mix of all four */
    CHECK(c[0] > 60 && c[0] < 200 && c[1] > 60 && c[1] < 200 && c[2] > 60 && c[2] < 200);
  }
  wgpuSamplerRelease(nearest);
  wgpuSamplerRelease(linear);
  OK(cw_texture_destroy(chk));
  OK(cw_texture_destroy(rt));
}

/* Drawing with WebGPU objects only: a raw target, texture and sampler. */
void test_graphics_raw(void) {
  WGPUDevice dev = cw_context_get_device(cw_get_context());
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
  OK(cw_memcpy_to_texture(&(WGPUTexelCopyTextureInfo){.texture = chk}, NULL, checker, 0, 0));
  WGPUSamplerDescriptor sd = WGPU_SAMPLER_DESCRIPTOR_INIT;
  WGPUSampler s = wgpuDeviceCreateSampler(dev, &sd);
  cw_render_pass *pass;
  /* A raw view needs its format. */
  EXPECT(CW_ERROR_INVALID_VALUE, cw_render_pass_begin(&(cw_render_pass_desc){.color = {{.view = tview}}}, &pass));
  CHECK(strstr(cw_get_error_string(), "needs its format"));
  OK(cw_render_pass_begin(&(cw_render_pass_desc){.color = {{.view = tview, .format = WGPUTextureFormat_RGBA8Unorm}}},
                          &pass));
  OK(cw_draw(pass, vs_full, fs_tex_raw, cw_draw_config(.vertex_count = 3), (0.0f), (cview, s)));
  OK(cw_render_pass_end(pass));
  unsigned char img[W * H * 4];
  OK(cw_memcpy_from_texture(img, &(WGPUTexelCopyTextureInfo){.texture = target}, NULL, 0, 0));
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
  cw_render_pass *pass;
  cw_texture rt = make_target(WGPUTextureFormat_RGBA8Unorm, 1);
  OK(cw_render_pass_begin(&(cw_render_pass_desc){.color = {{.view = rt.view}}}, &pass));
  OK(cw_draw(pass, vs_full, fs_builtins, cw_draw_config(.vertex_count = 3, .primitive = {.cullMode = WGPUCullMode_Back}),
               (0.0f), ()));
  OK(cw_render_pass_end(pass));
  read_rgba8(rt, img);
  PX(img, 0, 0, 0, 0, 0, 0);
  OK(cw_render_pass_begin(&(cw_render_pass_desc){.color = {{.view = rt.view}}}, &pass));
  OK(cw_draw(pass, vs_full, fs_builtins, cw_draw_config(.vertex_count = 3, .primitive = {.cullMode = WGPUCullMode_Front}),
               (0.0f), ()));
  OK(cw_render_pass_end(pass));
  read_rgba8(rt, img);
  PX(img, 0, 0, 0, 8, 0, 255);
  PX(img, 8, 0, 0, 136, 0, 255);
  OK(cw_texture_destroy(rt));
}

/* Indirect draws. */
void test_graphics_indirect(void) {
  unsigned char img[W * H * 4];
  cw_render_pass *pass;
  cw_texture rt = make_target(WGPUTextureFormat_RGBA8Unorm, 1);
  uint32_t args[4] = {3, 1, 0, 0};
  uint32_t *dargs;
  OK(cw_malloc((void **)&dargs, sizeof args));
  OK(cw_memcpy(dargs, args, sizeof args));
  OK(cw_render_pass_begin(&(cw_render_pass_desc){.color = {{.view = rt.view}}}, &pass));
  OK(cw_draw(pass, vs_full, fs_color, cw_draw_config(.indirect = dargs), (0.0f), (cw_f32_4_make(0, 1, 1, 1))));
  OK(cw_render_pass_end(pass));
  read_rgba8(rt, img);
  PX(img, 9, 9, 0, 255, 255, 255);
  OK(cw_free(dargs));
  OK(cw_texture_destroy(rt));
}

/* Depth only, and cw_draw_prepare (pipeline only). */
void test_graphics_depth_only_and_prepare(void) {
  cw_render_pass *pass;
  cw_texture rt = make_target(WGPUTextureFormat_RGBA8Unorm, 1);
  cw_texture depth = make_target(WGPUTextureFormat_Depth32Float, 1);
  cw_depth_stencil_attachment dsa = {.view = depth.view, .depth_clear_value = 1.0f};
  float dv[W * H];

  OK(cw_render_pass_begin(&(cw_render_pass_desc){.depth_stencil = &dsa}, &pass));
  OK(cw_draw_depth_only(pass, vs_full, cw_draw_config(.vertex_count = 3, .depth_stencil = less), (0.125f)));
  OK(cw_render_pass_end(pass));
  OK(cw_texture_read(dv, depth, &(cw_texture_region){.aspect = WGPUTextureAspect_DepthOnly}, 0, 0));
  CHECK(fabsf(dv[3] - 0.125f) < 1e-6f);
  OK(cw_render_pass_begin(&(cw_render_pass_desc){.color = {{.view = rt.view}}}, &pass));
  OK(cw_draw_prepare(pass, vs_full, fs_color, cw_draw_config(.vertex_count = 3), (0.0f), (cw_f32_4_make(0, 0, 0, 1))));
  OK(cw_render_pass_end(pass));
  OK(cw_texture_destroy(depth));
  OK(cw_texture_destroy(rt));
}

/* A render pass the program began on its own encoder. */
void test_graphics_wrapped_pass(void) {
  unsigned char img[W * H * 4];
  cw_render_pass *pass;
  cw_texture rt = make_target(WGPUTextureFormat_RGBA8Unorm, 1);
  WGPUDevice dev = cw_context_get_device(cw_get_context());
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
  OK(cw_render_pass_wrap(rpe, &(cw_render_pass_desc){.color = {{.view = view, .format = WGPUTextureFormat_RGBA8Unorm}}},
                           &pass));
  OK(cw_draw(pass, vs_full, fs_color, cw_draw_config(.vertex_count = 3), (0.0f), (cw_f32_4_make(1, 1, 0, 1))));
  OK(cw_render_pass_end(pass));
  wgpuRenderPassEncoderEnd(rpe);
  WGPUCommandBuffer cb = wgpuCommandEncoderFinish(enc, NULL);
  wgpuQueueSubmit(wgpuDeviceGetQueue(dev), 1, &cb);
  wgpuCommandBufferRelease(cb);
  wgpuRenderPassEncoderRelease(rpe);
  wgpuCommandEncoderRelease(enc);
  wgpuTextureViewRelease(view);
  read_rgba8(rt, img);
  PX(img, 7, 7, 255, 255, 0, 255);

  OK(cw_wait_frame());
  OK(cw_texture_destroy(rt));
}
