/* Graphics: draws into offscreen textures, read back and checked. Covers
 * vertex pulling and hardware vertex attributes (cwua_vertex_field, packed
 * wrappers, instancing, indices), depth, stencil, multisampling, blending,
 * multiple render targets with frag_depth, wrapped encoders and indirect
 * draws. */
#include "../include/check.h"
#include <math.h>
#include <stdint.h>
#include <string.h>

#define W 16
#define H 16

static int near(int a, int b) { return a - b <= 2 && b - a <= 2; }
static void expect_px(const unsigned char *img, int x, int y, int r, int g, int b, int a, int line) {
  const unsigned char *p = img + (y * W + x) * 4;
  if (!near(p[0], r) || !near(p[1], g) || !near(p[2], b) || !near(p[3], a)) {
    fprintf(stderr, "graphics.c:%d: pixel (%d, %d) is (%d, %d, %d, %d), expected (%d, %d, %d, %d)\n", line, x, y, p[0],
            p[1], p[2], p[3], r, g, b, a);
    exit(1);
  }
}
#define PX(img, x, y, r, g, b, a) expect_px(img, x, y, r, g, b, a, __LINE__)

/* ------------------------------------------------------------- shaders */
typedef struct {
  cwua_float4 pos __position__;
  cwua_float2 uv;
} Varyings;

/* A triangle covering the whole target, at depth z. */
__vertex__ Varyings vs_full(float z) {
  unsigned i = cwua_vertex_index;
  cwua_float2 p = cwua_float2_make((float)((i << 1) & 2u), (float)(i & 2u));
  Varyings o;
  o.pos = cwua_float4_make(p.x * 2.0f - 1.0f, 1.0f - p.y * 2.0f, z, 1.0f);
  o.uv = p;
  return o;
}
__fragment__ cwua_float4 fs_color(Varyings in, cwua_float4 color) { return color; }

/* Vertex pulling from a storage buffer. */
__vertex__ cwua_float4 vs_pull(const cwua_float2 *pos) {
  cwua_float2 p = pos[cwua_vertex_index];
  return cwua_float4_make(p.x, p.y, 0.0f, 1.0f);
}
__fragment__ cwua_float4 fs_solid(cwua_float4 pos, cwua_float4 color) { return color; }

/* Hardware vertex attributes. */
typedef struct {
  cwua_float2 pos;
  cwua_vertex_field(unorm8x4) color;
} Vertex;
typedef struct {
  cwua_float2 offset;
  cwua_unorm8x4 tint; /* packed: read as a u32, unpacked in the shader */
} Instance;
typedef struct {
  cwua_float4 pos __position__;
  cwua_float4 color;
  unsigned id __flat__;
} Colored;

__vertex__ Colored vs_attrs(__vertex__ const Vertex *v, __instance__ const Instance *inst) {
  Colored o;
  o.pos = cwua_float4_make(v->pos.x + inst->offset.x, v->pos.y + inst->offset.y, 0.0f, 1.0f);
  cwua_float4 t = cwua_unorm8x4_unpack(inst->tint), c = cwua_vertex_unpack(v->color);
  o.color = cwua_float4_make(c.x * t.x, c.y * t.y, c.z * t.z, c.w * t.w);
  o.id = cwua_instance_index;
  return o;
}
__fragment__ cwua_float4 fs_colored(Colored in) { return in.color; }
__fragment__ cwua_uint4 fs_id(Colored in) { return cwua_uint4_make(in.id + 1u, 0u, 0u, 1u); }

/* Several targets and depth. */
typedef struct {
  cwua_float4 a;
  cwua_float4 b;
  float depth __frag_depth__;
} Mrt;
__fragment__ Mrt fs_mrt(Varyings in, float depth) {
  Mrt o;
  o.a = cwua_float4_make(1.0f, 0.0f, 0.0f, 1.0f);
  o.b = cwua_float4_make(0.0f, in.uv.x < 0.5f ? 1.0f : 0.0f, 0.0f, 1.0f);
  o.depth = depth;
  return o;
}

/* Fragment shader writing a buffer (one word per pixel). */
__fragment__ void fs_count(Varyings in, unsigned *hits) {
  unsigned x = (unsigned)in.pos.x, y = (unsigned)in.pos.y;
  hits[y * W + x] += 1u;
}

/* Sampling a texture. */
__fragment__ cwua_float4 fs_tex(Varyings in, cwua_texture2d t, cwua_sampler s) {
  return cwua_texture2d_sample(t, s, in.uv);
}
/* Front-facing and fragment coordinate built-ins. */
__fragment__ cwua_float4 fs_builtins(Varyings in) {
  float f = cwua_front_facing ? 1.0f : 0.0f;
  return cwua_float4_make(f, cwua_frag_coord.x / (float)W, 0.0f, 1.0f);
}

/* ------------------------------------------------------------- helpers */
static cwua_texture make_target(WGPUTextureFormat f, uint32_t samples) {
  cwua_texture t;
  OK(cwua_texture_create(&(cwua_texture_desc){.width = W, .height = H, .format = f, .sample_count = samples}, &t));
  return t;
}
static void read_rgba8(cwua_texture t, unsigned char *img) { OK(cwua_memcpy_from_texture(img, t, NULL, 0, 0)); }

int main(void) {
  OK(cwua_init_default(NULL));
  unsigned char img[W * H * 4];
  cwua_render_pass *pass;

  /* A full-screen triangle, cleared and drawn. */
  cwua_texture rt = make_target(WGPUTextureFormat_RGBA8Unorm, 1);
  OK(cwua_render_pass_begin(&(cwua_render_pass_desc){.color = {{.texture = rt}}}, &pass));
  OK(cwua_draw(pass, vs_full, fs_color, cwua_draw_config(.vertex_count = 3), (0.0f), (cwua_float4_make(1, 0.5f, 0, 1))));
  OK(cwua_render_pass_end(pass));
  read_rgba8(rt, img);
  PX(img, 0, 0, 255, 128, 0, 255);
  PX(img, W - 1, H - 1, 255, 128, 0, 255);

  /* Load op: keep the previous contents; a triangle over the left-top half
   * from pulled vertices. */
  cwua_float2 tri[3] = {{-1, 1}, {1, 1}, {-1, -1}};
  cwua_float2 *dtri;
  OK(cwua_malloc((void **)&dtri, sizeof tri));
  OK(cwua_memcpy(dtri, tri, sizeof tri));
  OK(cwua_render_pass_begin(&(cwua_render_pass_desc){.color = {{.texture = rt, .load_op = WGPULoadOp_Load}}}, &pass));
  OK(cwua_draw(pass, vs_pull, fs_solid, cwua_draw_config(.vertex_count = 3), (dtri), (cwua_float4_make(0, 0, 1, 1))));
  OK(cwua_render_pass_end(pass));
  read_rgba8(rt, img);
  PX(img, 0, 0, 0, 0, 255, 255);
  PX(img, W - 1, H - 1, 255, 128, 0, 255);

  /* Hardware attributes: an indexed quad, instanced twice with offsets and
   * tints; the clear color shows between. */
  Vertex quad[4] = {{{-0.5f, 0.5f}, {{255, 255, 255, 255}}},
                    {{0.0f, 0.5f}, {{255, 255, 255, 255}}},
                    {{-0.5f, 0.0f}, {{255, 255, 255, 255}}},
                    {{0.0f, 0.0f}, {{255, 255, 255, 255}}}};
  Instance inst[2] = {{{-0.5f, 0.5f}, cwua_unorm8x4_pack(cwua_float4_make(1, 0, 0, 1))},
                      {{1.0f, -1.0f}, cwua_unorm8x4_pack(cwua_float4_make(0, 1, 0, 1))}};
  uint16_t idx[6] = {0, 1, 2, 2, 1, 3};
  Vertex *dquad;
  Instance *dinst;
  uint16_t *didx;
  OK(cwua_malloc((void **)&dquad, sizeof quad));
  OK(cwua_malloc((void **)&dinst, sizeof inst));
  OK(cwua_malloc((void **)&didx, sizeof idx));
  OK(cwua_memcpy(dquad, quad, sizeof quad));
  OK(cwua_memcpy(dinst, inst, sizeof inst));
  OK(cwua_memcpy(didx, idx, sizeof idx));
  CHECK(sizeof(Vertex) == 16); /* cwua_float2 is 8-byte aligned */
  OK(cwua_render_pass_begin(
      &(cwua_render_pass_desc){.color = {{.texture = rt, .clear_value = {0, 0, 0.2, 1}}}}, &pass));
  OK(cwua_draw(pass, vs_attrs, fs_colored,
               cwua_draw_config(.indices = didx, .index_format = WGPUIndexFormat_Uint16, .index_count = 6,
                                .instance_count = 2),
               (dquad, dinst), ()));
  OK(cwua_render_pass_end(pass));
  read_rgba8(rt, img);
  PX(img, 0, 0, 255, 0, 0, 255);          /* instance 0: x in [-1, -0.5], y in [0.5, 1] */
  PX(img, 3, 3, 255, 0, 0, 255);
  PX(img, 13, 13, 0, 255, 0, 255);        /* instance 1: x in [0.5, 1], y in [-1, -0.5] */
  PX(img, 8, 8, 0, 0, 51, 255);
  PX(img, 13, 3, 0, 0, 51, 255);

  /* Integer target and flat instance ids. */
  cwua_texture ut = make_target(WGPUTextureFormat_RGBA8Uint, 1);
  OK(cwua_render_pass_begin(&(cwua_render_pass_desc){.color = {{.texture = ut}}}, &pass));
  OK(cwua_draw(pass, vs_attrs, fs_id,
               cwua_draw_config(.indices = didx, .index_format = WGPUIndexFormat_Uint16, .index_count = 6,
                                .instance_count = 2),
               (dquad, dinst), ()));
  OK(cwua_render_pass_end(pass));
  read_rgba8(ut, img);
  PX(img, 0, 0, 1, 0, 0, 1);
  PX(img, 13, 13, 2, 0, 0, 1);
  PX(img, 8, 8, 0, 0, 0, 0);

  /* Depth: a far red triangle, then a near green one, then a farther blue
   * one that fails the test. */
  cwua_texture depth = make_target(WGPUTextureFormat_Depth32Float, 1);
  cwua_depth_stencil_attachment dsa = {.texture = depth, .depth_clear_value = 1.0f};
  WGPUDepthStencilState less = {.depthWriteEnabled = WGPUOptionalBool_True, .depthCompare = WGPUCompareFunction_Less};
  OK(cwua_render_pass_begin(&(cwua_render_pass_desc){.color = {{.texture = rt}}, .depth_stencil = &dsa}, &pass));
  OK(cwua_draw(pass, vs_full, fs_color, cwua_draw_config(.vertex_count = 3, .depth_stencil = less), (0.75f),
               (cwua_float4_make(1, 0, 0, 1))));
  OK(cwua_draw(pass, vs_full, fs_color, cwua_draw_config(.vertex_count = 3, .depth_stencil = less), (0.25f),
               (cwua_float4_make(0, 1, 0, 1))));
  OK(cwua_draw(pass, vs_full, fs_color, cwua_draw_config(.vertex_count = 3, .depth_stencil = less), (0.5f),
               (cwua_float4_make(0, 0, 1, 1))));
  OK(cwua_render_pass_end(pass));
  read_rgba8(rt, img);
  PX(img, 5, 5, 0, 255, 0, 255);
  float dv[W * H];
  OK(cwua_memcpy_from_texture(dv, depth, &(cwua_texture_region){.aspect = WGPUTextureAspect_DepthOnly}, 0, 0));
  CHECK(fabsf(dv[0] - 0.25f) < 1e-6f);

  /* Stencil: mark the left half (scissor) with reference 1, then draw only
   * where the stencil equals 1. */
  cwua_texture ds = make_target(WGPUTextureFormat_Depth24PlusStencil8, 1);
  cwua_depth_stencil_attachment dsa2 = {.texture = ds, .depth_clear_value = 1.0f};
  WGPUDepthStencilState mark = {.stencilFront = {.compare = WGPUCompareFunction_Always, .passOp = WGPUStencilOperation_Replace},
                                .stencilBack = {.compare = WGPUCompareFunction_Always, .passOp = WGPUStencilOperation_Replace}};
  WGPUDepthStencilState test = {.stencilFront = {.compare = WGPUCompareFunction_Equal},
                                .stencilBack = {.compare = WGPUCompareFunction_Equal}};
  OK(cwua_render_pass_begin(&(cwua_render_pass_desc){.color = {{.texture = rt}}, .depth_stencil = &dsa2}, &pass));
  cwua_render_pass_set_stencil_reference(pass, 1);
  cwua_render_pass_set_scissor(pass, 0, 0, W / 2, H);
  OK(cwua_draw(pass, vs_full, fs_color,
               cwua_draw_config(.vertex_count = 3, .depth_stencil = mark,
                                .targets = {{.write_mask = CWUA_COLOR_WRITE_NONE}}),
               (0.0f), (cwua_float4_make(1, 1, 1, 1))));
  cwua_render_pass_set_scissor(pass, 0, 0, W, H);
  OK(cwua_draw(pass, vs_full, fs_color, cwua_draw_config(.vertex_count = 3, .depth_stencil = test), (0.0f),
               (cwua_float4_make(1, 0, 1, 1))));
  OK(cwua_render_pass_end(pass));
  read_rgba8(rt, img);
  PX(img, 2, 8, 255, 0, 255, 255);
  PX(img, 12, 8, 0, 0, 0, 0);
  unsigned char sv[W * H];
  OK(cwua_memcpy_from_texture(sv, ds, &(cwua_texture_region){.aspect = WGPUTextureAspect_StencilOnly}, 0, 0));
  CHECK(sv[8 * W + 2] == 1 && sv[8 * W + 12] == 0);

  /* Multisampling, resolved: a triangle edge gets intermediate coverage. */
  cwua_texture ms = make_target(WGPUTextureFormat_RGBA8Unorm, 4);
  OK(cwua_render_pass_begin(&(cwua_render_pass_desc){.color = {{.texture = ms, .resolve_texture = rt,
                                                                .store_op = WGPUStoreOp_Discard}}},
                            &pass));
  OK(cwua_draw(pass, vs_pull, fs_solid, cwua_draw_config(.vertex_count = 3), (dtri), (cwua_float4_make(1, 1, 1, 1))));
  OK(cwua_render_pass_end(pass));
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

  /* Blending over the clear color. */
  OK(cwua_render_pass_begin(&(cwua_render_pass_desc){.color = {{.texture = rt, .clear_value = {0, 0, 1, 1}}}}, &pass));
  OK(cwua_draw(pass, vs_full, fs_color, cwua_draw_config(.vertex_count = 3, .blend = &cwua_blend_alpha), (0.0f),
               (cwua_float4_make(1, 0, 0, 0.5f))));
  OK(cwua_render_pass_end(pass));
  read_rgba8(rt, img);
  PX(img, 4, 4, 128, 0, 128, 255);
  /* Blend constant, per-target blend state. */
  WGPUBlendState cblend = {.color = {WGPUBlendOperation_Add, WGPUBlendFactor_Constant, WGPUBlendFactor_Zero},
                           .alpha = {WGPUBlendOperation_Add, WGPUBlendFactor_One, WGPUBlendFactor_Zero}};
  OK(cwua_render_pass_begin(&(cwua_render_pass_desc){.color = {{.texture = rt}}}, &pass));
  cwua_render_pass_set_blend_constant(pass, (WGPUColor){0.25, 0.5, 1, 1});
  OK(cwua_draw(pass, vs_full, fs_color, cwua_draw_config(.vertex_count = 3, .targets = {{.blend = &cblend}}), (0.0f),
               (cwua_float4_make(1, 1, 1, 1))));
  OK(cwua_render_pass_end(pass));
  read_rgba8(rt, img);
  PX(img, 4, 4, 64, 128, 255, 255);

  /* Two targets and frag_depth; a view's format given explicitly. */
  cwua_texture rt2 = make_target(WGPUTextureFormat_RGBA8Unorm, 1);
  WGPUTextureView v2 = wgpuTextureCreateView(cwua_texture_get_texture(rt2), NULL);
  OK(cwua_render_pass_begin(&(cwua_render_pass_desc){.color = {{.texture = rt},
                                                               {.view = v2, .format = WGPUTextureFormat_RGBA8Unorm}},
                                                     .depth_stencil = &dsa},
                            &pass));
  OK(cwua_draw(pass, vs_full, fs_mrt,
               cwua_draw_config(.vertex_count = 3,
                                .depth_stencil = {.depthWriteEnabled = WGPUOptionalBool_True,
                                                  .depthCompare = WGPUCompareFunction_Always}),
               (0.0f), (0.625f)));
  OK(cwua_render_pass_end(pass));
  wgpuTextureViewRelease(v2);
  read_rgba8(rt, img);
  PX(img, 4, 4, 255, 0, 0, 255);
  read_rgba8(rt2, img);
  PX(img, 2, 4, 0, 255, 0, 255);
  PX(img, 13, 4, 0, 0, 0, 255);
  OK(cwua_memcpy_from_texture(dv, depth, &(cwua_texture_region){.aspect = WGPUTextureAspect_DepthOnly}, 0, 0));
  CHECK(fabsf(dv[5 * W + 5] - 0.625f) < 1e-6f);

  /* A fragment shader writing device memory: one hit per pixel. */
  unsigned *hits, h[W * H];
  OK(cwua_malloc((void **)&hits, sizeof h));
  OK(cwua_memset(hits, 0, sizeof h));
  OK(cwua_render_pass_begin(&(cwua_render_pass_desc){.color = {{.texture = rt}}}, &pass));
  OK(cwua_draw(pass, vs_full, fs_count, cwua_draw_config(.vertex_count = 3, .targets = {{.write_mask = CWUA_COLOR_WRITE_NONE}}),
               (0.0f), (hits)));
  OK(cwua_render_pass_end(pass));
  OK(cwua_memcpy(h, hits, sizeof h));
  for (int i = 0; i < W * H; ++i) CHECK(h[i] == 1);

  /* Sampling a texture uploaded from the host: a 2x2 checker, nearest and
   * linear. */
  cwua_texture chk;
  OK(cwua_texture_create(&(cwua_texture_desc){.width = 2, .height = 2, .format = WGPUTextureFormat_RGBA8Unorm}, &chk));
  unsigned char checker[16] = {255, 0, 0, 255, 0, 255, 0, 255, 0, 0, 255, 255, 255, 255, 255, 255};
  OK(cwua_memcpy_to_texture(chk, NULL, checker, 0, 0));
  cwua_sampler nearest, linear;
  OK(cwua_sampler_create(NULL, &nearest));
  OK(cwua_sampler_create(&(WGPUSamplerDescriptor){.magFilter = WGPUFilterMode_Linear, .minFilter = WGPUFilterMode_Linear},
                         &linear));
  OK(cwua_render_pass_begin(&(cwua_render_pass_desc){.color = {{.texture = rt}}}, &pass));
  OK(cwua_draw(pass, vs_full, fs_tex, cwua_draw_config(.vertex_count = 3), (0.0f), (chk, nearest)));
  OK(cwua_render_pass_end(pass));
  read_rgba8(rt, img);
  PX(img, 1, 1, 255, 0, 0, 255);
  PX(img, 14, 1, 0, 255, 0, 255);
  PX(img, 1, 14, 0, 0, 255, 255);
  PX(img, 14, 14, 255, 255, 255, 255);
  OK(cwua_render_pass_begin(&(cwua_render_pass_desc){.color = {{.texture = rt}}}, &pass));
  OK(cwua_draw(pass, vs_full, fs_tex, cwua_draw_config(.vertex_count = 3), (0.0f), (chk, linear)));
  OK(cwua_render_pass_end(pass));
  read_rgba8(rt, img);
  {
    const unsigned char *c = img + ((H / 2) * W + W / 2) * 4; /* near the middle: a mix of all four */
    CHECK(c[0] > 60 && c[0] < 200 && c[1] > 60 && c[1] < 200 && c[2] > 60 && c[2] < 200);
  }

  /* Built-ins: front facing (counter-clockwise in clip space is front) and
   * the fragment coordinate. vs_full winds clockwise: a back face. */
  OK(cwua_render_pass_begin(&(cwua_render_pass_desc){.color = {{.texture = rt}}}, &pass));
  OK(cwua_draw(pass, vs_full, fs_builtins, cwua_draw_config(.vertex_count = 3, .primitive = {.cullMode = WGPUCullMode_Back}),
               (0.0f), ()));
  OK(cwua_render_pass_end(pass));
  read_rgba8(rt, img);
  PX(img, 0, 0, 0, 0, 0, 0);
  OK(cwua_render_pass_begin(&(cwua_render_pass_desc){.color = {{.texture = rt}}}, &pass));
  OK(cwua_draw(pass, vs_full, fs_builtins, cwua_draw_config(.vertex_count = 3, .primitive = {.cullMode = WGPUCullMode_Front}),
               (0.0f), ()));
  OK(cwua_render_pass_end(pass));
  read_rgba8(rt, img);
  PX(img, 0, 0, 0, 8, 0, 255);
  PX(img, 8, 0, 0, 136, 0, 255);

  /* Indirect draws. */
  uint32_t args[4] = {3, 1, 0, 0};
  uint32_t *dargs;
  OK(cwua_malloc((void **)&dargs, sizeof args));
  OK(cwua_memcpy(dargs, args, sizeof args));
  OK(cwua_render_pass_begin(&(cwua_render_pass_desc){.color = {{.texture = rt}}}, &pass));
  OK(cwua_draw(pass, vs_full, fs_color, cwua_draw_config(.indirect = dargs), (0.0f), (cwua_float4_make(0, 1, 1, 1))));
  OK(cwua_render_pass_end(pass));
  read_rgba8(rt, img);
  PX(img, 9, 9, 0, 255, 255, 255);

  /* Depth only, and cwua_draw_prepare (pipeline only). */
  OK(cwua_render_pass_begin(&(cwua_render_pass_desc){.depth_stencil = &dsa}, &pass));
  OK(cwua_draw_depth_only(pass, vs_full, cwua_draw_config(.vertex_count = 3, .depth_stencil = less), (0.125f)));
  OK(cwua_render_pass_end(pass));
  OK(cwua_memcpy_from_texture(dv, depth, &(cwua_texture_region){.aspect = WGPUTextureAspect_DepthOnly}, 0, 0));
  CHECK(fabsf(dv[3] - 0.125f) < 1e-6f);
  OK(cwua_render_pass_begin(&(cwua_render_pass_desc){.color = {{.texture = rt}}}, &pass));
  OK(cwua_draw_prepare(pass, vs_full, fs_color, cwua_draw_config(.vertex_count = 3), (0.0f), (cwua_float4_make(0, 0, 0, 1))));
  OK(cwua_render_pass_end(pass));

  /* A render pass the program began on its own encoder. */
  WGPUDevice dev = cwua_context_get_device(cwua_get_context());
  WGPUCommandEncoder enc = wgpuDeviceCreateCommandEncoder(dev, NULL);
  WGPURenderPassColorAttachment ca = WGPU_RENDER_PASS_COLOR_ATTACHMENT_INIT;
  WGPUTextureView view = wgpuTextureCreateView(cwua_texture_get_texture(rt), NULL);
  ca.view = view;
  ca.loadOp = WGPULoadOp_Clear;
  ca.storeOp = WGPUStoreOp_Store;
  WGPURenderPassDescriptor rpd = WGPU_RENDER_PASS_DESCRIPTOR_INIT;
  rpd.colorAttachmentCount = 1;
  rpd.colorAttachments = &ca;
  WGPURenderPassEncoder rpe = wgpuCommandEncoderBeginRenderPass(enc, &rpd);
  OK(cwua_render_pass_wrap(rpe, &(cwua_render_pass_desc){.color = {{.view = view, .format = WGPUTextureFormat_RGBA8Unorm}}},
                           &pass));
  OK(cwua_draw(pass, vs_full, fs_color, cwua_draw_config(.vertex_count = 3), (0.0f), (cwua_float4_make(1, 1, 0, 1))));
  OK(cwua_render_pass_end(pass));
  wgpuRenderPassEncoderEnd(rpe);
  WGPUCommandBuffer cb = wgpuCommandEncoderFinish(enc, NULL);
  wgpuQueueSubmit(wgpuDeviceGetQueue(dev), 1, &cb);
  wgpuCommandBufferRelease(cb);
  wgpuRenderPassEncoderRelease(rpe);
  wgpuCommandEncoderRelease(enc);
  wgpuTextureViewRelease(view);
  read_rgba8(rt, img);
  PX(img, 7, 7, 255, 255, 0, 255);

  OK(cwua_wait_frame());
  OK(cwua_device_synchronize());
  OK(cwua_sampler_destroy(nearest));
  OK(cwua_sampler_destroy(linear));
  OK(cwua_texture_destroy(chk));
  OK(cwua_texture_destroy(rt2));
  OK(cwua_texture_destroy(rt));
  cwua_context_destroy(cwua_get_context());
  printf("graphics ok\n");
  return 0;
}
