/* Direct3D 12 graphics (M31's third pull request), both layers: koid12_draw
 * into render target views (koid12_textures', which need no format or
 * extent, and the program's own resources), read back and checked. Covers
 * generic shaders and __koid12_ shaders with koid12_ resource types, vertex
 * pulling and hardware attributes (instancing, indices), the first vertex
 * and instance, sampled and storage textures shared with kernels, depth,
 * blending, several targets, integer targets, stencil, indirect draws,
 * multisampling, printf and argument blocks in shaders, and the program's
 * own command list and render targets. */
#define _GNU_SOURCE
#include "koitest.h"
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifndef __KOI_DEVICE__
#ifndef NOMINMAX
#define NOMINMAX 1
#endif
#include <vkd3d_windows.h>
#include <vkd3d_d3d12.h>
#undef interface
#endif

#define W 16
#define H 16

/* ------------------------------------------------------------- shaders */
typedef struct {
  koi_f32_4 pos __position__;
  koi_f32_2 uv;
} D12Varyings;

/* A triangle covering the whole target, at depth z; uv (0, 0) at the top
 * left. */
__vertex__ D12Varyings d12vs_full(float z) {
  unsigned i = koi_vertex_index;
  koi_f32_2 p = koi_f32_2_make((float)((i << 1) & 2u), (float)(i & 2u));
  D12Varyings o;
  o.pos = koi_f32_4_make(p.x * 2.0f - 1.0f, 1.0f - p.y * 2.0f, z, 1.0f);
  o.uv = p;
  return o;
}
__fragment__ koi_f32_4 d12fs_color(D12Varyings in, koi_f32_4 color) { return color; }

/* Vertex pulling from a buffer. */
__vertex__ koi_f32_4 d12vs_pull(const koi_f32_2 *pos) {
  koi_f32_2 p = pos[koi_vertex_index];
  return koi_f32_4_make(p.x, p.y, 0.0f, 1.0f);
}
__fragment__ koi_f32_4 d12fs_solid(koi_f32_4 pos, koi_f32_4 color) { return color; }

/* Hardware vertex attributes. */
typedef struct {
  koi_f32_2 pos;
  koi_vertex_field(unorm8x4) color;
} D12Vertex;
typedef struct {
  koi_f32_2 offset;
  koi_unorm8x4 tint; /* packed: read as a u32, unpacked in the shader */
} D12Instance;
typedef struct {
  koi_f32_4 pos __position__;
  koi_f32_4 color;
  unsigned id __flat__;
} D12Colored;

__vertex__ D12Colored d12vs_attrs(__vertex__ const D12Vertex *v, __instance__ const D12Instance *inst) {
  D12Colored o;
  o.pos = koi_f32_4_make(v->pos.x + inst->offset.x, v->pos.y + inst->offset.y, 0.0f, 1.0f);
  koi_f32_4 t = koi_unorm8x4_unpack(inst->tint), c = koi_vertex_unpack(v->color);
  o.color = koi_f32_4_make(c.x * t.x, c.y * t.y, c.z * t.z, c.w * t.w);
  o.id = koi_instance_index;
  return o;
}
__fragment__ koi_f32_4 d12fs_colored(D12Colored in) { return in.color; }
__fragment__ koi_u32_4 d12fs_id(D12Colored in) { return koi_u32_4_make(in.id + 1u, 0u, 0u, 1u); }

/* Points at pixel (vertex index, instance index), which they write. */
typedef struct {
  koi_f32_4 pos __position__;
  unsigned v __flat__;
  unsigned i __flat__;
} D12Ids;
__vertex__ D12Ids d12vs_ids(void) {
  D12Ids o;
  o.pos = koi_f32_4_make(((float)koi_vertex_index + 0.5f) / (float)W * 2.0f - 1.0f,
                         1.0f - ((float)koi_instance_index + 0.5f) / (float)H * 2.0f, 0.0f, 1.0f);
  o.v = koi_vertex_index;
  o.i = koi_instance_index;
  return o;
}
__fragment__ koi_u32_4 d12fs_ids(D12Ids in) { return koi_u32_4_make(in.v + 100u, in.i + 100u, 0u, 1u); }

/* Several targets and depth. */
typedef struct {
  koi_f32_4 a;
  koi_f32_4 b;
  float depth __frag_depth__;
} D12Mrt;
__fragment__ D12Mrt d12fs_mrt(D12Varyings in, float depth) {
  D12Mrt o;
  o.a = koi_f32_4_make(1.0f, 0.0f, 0.0f, 1.0f);
  o.b = koi_f32_4_make(0.0f, in.uv.x < 0.5f ? 1.0f : 0.0f, 0.0f, 1.0f);
  o.depth = depth;
  return o;
}

/* A fragment shader writing a buffer (one word per pixel) and printing. */
__fragment__ void d12fs_count(D12Varyings in, unsigned *hits) {
  unsigned x = (unsigned)in.pos.x, y = (unsigned)in.pos.y;
  hits[y * W + x] += 1u;
  if (x == 3u && y == 5u) printf("fragment %u %u\n", x, y);
}

/* Built-ins. */
__fragment__ koi_f32_4 d12fs_builtins(D12Varyings in) {
  float f = koi_front_facing ? 1.0f : 0.0f;
  return koi_f32_4_make(f, koi_frag_coord.x / (float)W, 0.0f, 1.0f);
}

/* Arguments beyond each stage's root constants (argument blocks). */
typedef struct { koi_f32_4x4 a, b, c; } D12Big;
__vertex__ D12Varyings d12vs_big(D12Big m, float z) {
  unsigned i = koi_vertex_index;
  koi_f32_2 p = koi_f32_2_make((float)((i << 1) & 2u), (float)(i & 2u));
  D12Varyings o;
  o.pos = koi_f32_4_make(p.x * 2.0f - 1.0f + m.a.c[0].x, 1.0f - p.y * 2.0f, z, 1.0f); /* m.a.c[0].x is 0 */
  o.uv = p;
  return o;
}
__fragment__ koi_f32_4 d12fs_big(D12Varyings in, D12Big m, koi_f32_4 color) {
  if (koi_frag_coord.x < 1.0f && koi_frag_coord.y < 1.0f) printf("big %d\n", (int)m.c.c[3].w);
  return koi_f32_4_make(color.x, m.b.c[1].y, color.z, 1.0f);
}

/* Textures through the Direct3D 12 API's types: a kernel fills a storage
 * texture, a fragment shader samples it, a kernel loads texels. */
__koid12_compute__ koi_workgroup_size(8, 8, 1) void d12_fill(__texture_format__(rgba8unorm) koid12_storage_texture2d t) {
  unsigned x = koi_global_id.x, y = koi_global_id.y;
  koi_storage_texture2d_store(t, koi_i32_2_make((int)x, (int)y), koi_f32_4_make(x < 8u ? 1.0f : 0.0f, 0.0f,
                                                                                 y < 8u ? 1.0f : 0.0f, 1.0f));
}
__koid12_fragment__ koi_f32_4 d12fs_tex(D12Varyings in, koid12_texture2d t, koid12_sampler s) {
  return koi_texture2d_sample(t, s, in.uv);
}
__koid12_compute__ koi_workgroup_size(1, 1, 1) void d12_read_px(koid12_texture2d t, float *out) {
  out[0] = koi_texture2d_load(t, koi_i32_2_make(2, 2), 0).x;
  out[1] = koi_texture2d_load(t, koi_i32_2_make(13, 13), 0).x;
  koi_u32_2 s = koi_texture2d_dimensions(t);
  out[2] = (float)s.x;
}
/* A depth texture, sampled with a comparison. */
__koid12_compute__ koi_workgroup_size(1, 1, 1)
void d12_depth_cmp(koid12_depth_texture2d t, koid12_sampler_comparison s, float *out) {
  out[0] = koi_depth_texture2d_sample_compare_level(t, s, koi_f32_2_make(0.5f, 0.5f), 0.5f);
  out[1] = koi_depth_texture2d_sample_compare_level(t, s, koi_f32_2_make(0.5f, 0.5f), 0.05f);
}

/* ------------------------------------------------------------- helpers */
#ifndef __KOI_DEVICE__
#define D12_ONLY()                                                                 \
  do {                                                                             \
    if (!koitest_d3d12()) TEST_IGNORE_MESSAGE("koid12_draw needs Direct3D 12");    \
  } while (0)

static int dnear(int a, int b) { return a - b <= 2 && b - a <= 2; }
static void dexpect_px(const unsigned char *img, int x, int y, int r, int g, int b, int a, int line) {
  const unsigned char *p = img + (y * W + x) * 4;
  if (!dnear(p[0], r) || !dnear(p[1], g) || !dnear(p[2], b) || !dnear(p[3], a)) {
    char m[160];
    snprintf(m, sizeof m, "pixel (%d, %d) is (%d, %d, %d, %d), expected (%d, %d, %d, %d)", x, y, p[0], p[1], p[2], p[3],
             r, g, b, a);
    UNITY_TEST_FAIL(line, m);
  }
}
#define DPX(img, x, y, r, g, b, a) dexpect_px(img, x, y, r, g, b, a, __LINE__)

static koid12_texture dtarget(DXGI_FORMAT f) {
  koid12_texture t;
  OK(koid12_texture_create(koid12_texture_desc(.format = f, .width = W, .height = H), &t));
  return t;
}
static void dclear(const koid12_texture *t, float r, float g, float b, float a) {
  float c[4] = {r, g, b, a};
  OK(koid12_texture_clear(t, c, 0, 0));
}

static void dupload_quad(koi_dptr(D12Vertex) *dq, koi_dptr(D12Instance) *di, koi_dptr(uint16_t) *dx) {
  D12Vertex q[4] = {{{-0.5f, 0.5f}, {{255, 255, 255, 255}}},
                    {{0.0f, 0.5f}, {{255, 255, 255, 255}}},
                    {{-0.5f, 0.0f}, {{255, 255, 255, 255}}},
                    {{0.0f, 0.0f}, {{255, 255, 255, 255}}}};
  D12Instance in[2] = {{{-0.5f, 0.5f}, koi_unorm8x4_pack(koi_f32_4_make(1, 0, 0, 1))},
                       {{1.0f, -1.0f}, koi_unorm8x4_pack(koi_f32_4_make(0, 1, 0, 1))}};
  uint16_t idx[6] = {0, 1, 2, 2, 1, 3};
  OK(koi_malloc(dq, sizeof q));
  OK(koi_malloc(di, sizeof in));
  OK(koi_malloc(dx, sizeof idx));
  OK(koi_memcpy(*dq, q, sizeof q));
  OK(koi_memcpy(*di, in, sizeof in));
  OK(koi_memcpy(*dx, idx, sizeof idx));
}

static char *dout_buf;
static size_t dout_len;
static FILE *dout_f;
static void dcapture(void) {
  dout_f = open_memstream(&dout_buf, &dout_len);
  koi__set_print_streams(dout_f, NULL);
}
static char *dcapture_end(void) {
  koi__set_print_streams(NULL, NULL);
  fclose(dout_f);
  return dout_buf;
}

/* --------------------------------------------------------------- tests */
void test_d3d12_graphics_clear_and_draw(void) {
  D12_ONLY();
  unsigned char img[W * H * 4];
  koid12_texture rt = dtarget(DXGI_FORMAT_R8G8B8A8_UNORM);
  dclear(&rt, 0, 0, 0, 0);
  OK(koid12_texture_read(&rt, 0, 0, img, 0));
  DPX(img, 0, 0, 0, 0, 0, 0);
  OK(koid12_draw(d12vs_full, d12fs_color, koid12_draw_config(.color = {{rt.rtv}}, .vertex_count = 3), (0.0f),
                 (koi_f32_4_make(1, 0.5f, 0, 1))));
  OK(koid12_texture_read(&rt, 0, 0, img, 0));
  DPX(img, 0, 0, 255, 128, 0, 255);
  DPX(img, W - 1, H - 1, 255, 128, 0, 255);
  /* A clear in the draw. */
  OK(koid12_draw(d12vs_full, d12fs_color,
                 koid12_draw_config(.color = {{rt.rtv, .clear = 1, .clear_color = {0, 0, 1, 1}}}, .vertex_count = 0),
                 (0.0f), (koi_f32_4_make(1, 1, 1, 1))));
  OK(koid12_texture_read(&rt, 0, 0, img, 0));
  DPX(img, 5, 5, 0, 0, 255, 255);
  koid12_texture_destroy(&rt);
}

/* A triangle over the top-left half from pulled vertices: y is up, as on
 * WebGPU. */
void test_d3d12_graphics_pull(void) {
  D12_ONLY();
  unsigned char img[W * H * 4];
  koid12_texture rt = dtarget(DXGI_FORMAT_R8G8B8A8_UNORM);
  dclear(&rt, 0, 0, 0, 1);
  koi_f32_2 tri[3] = {{-1, 1}, {1, 1}, {-1, -1}};
  koi_dptr(koi_f32_2) d;
  OK(koi_malloc(&d, sizeof tri));
  OK(koi_memcpy(d, tri, sizeof tri));
  OK(koid12_draw(d12vs_pull, d12fs_solid, koid12_draw_config(.color = {{rt.rtv}}, .vertex_count = 3), (d),
                 (koi_f32_4_make(0, 0, 1, 1))));
  OK(koid12_texture_read(&rt, 0, 0, img, 0));
  DPX(img, 0, 0, 0, 0, 255, 255);
  DPX(img, W - 1, H - 1, 0, 0, 0, 255);
  OK(koi_free(d));
  koid12_texture_destroy(&rt);
}

/* Hardware attributes: an indexed quad, instanced twice with offsets and
 * tints; then the instance ids into an integer target. */
void test_d3d12_graphics_attributes(void) {
  D12_ONLY();
  unsigned char img[W * H * 4];
  koi_dptr(D12Vertex) dq;
  koi_dptr(D12Instance) di;
  koi_dptr(uint16_t) dx;
  dupload_quad(&dq, &di, &dx);
  koid12_texture rt = dtarget(DXGI_FORMAT_R8G8B8A8_UNORM);
  dclear(&rt, 0, 0, 0, 1);
  OK(koid12_draw(d12vs_attrs, d12fs_colored,
                 koid12_draw_config(.color = {{rt.rtv}}, .indices = dx, .index_count = 6, .instance_count = 2),
                 (dq, di), ()));
  OK(koid12_texture_read(&rt, 0, 0, img, 0));
  /* instance 0: the quad at (-1, 1) to (-0.5, 0.5): pixels 0..3 */
  DPX(img, 1, 1, 255, 0, 0, 255);
  /* instance 1: at (0.5, -0.5) to (1, -1): pixels 12..15 */
  DPX(img, 14, 14, 0, 255, 0, 255);
  DPX(img, 8, 8, 0, 0, 0, 255);
  koid12_texture ids = dtarget(DXGI_FORMAT_R8G8B8A8_UINT);
  dclear(&ids, 0, 0, 0, 0);
  OK(koid12_draw(d12vs_attrs, d12fs_id,
                 koid12_draw_config(.color = {{ids.rtv}}, .indices = dx, .index_count = 6, .instance_count = 2),
                 (dq, di), ()));
  OK(koid12_texture_read(&ids, 0, 0, img, 0));
  TEST_ASSERT_EQUAL_UINT8(1, img[(1 * W + 1) * 4]);
  TEST_ASSERT_EQUAL_UINT8(2, img[(14 * W + 14) * 4]);
  TEST_ASSERT_EQUAL_UINT8(0, img[(8 * W + 8) * 4]);
  koid12_texture_destroy(&rt);
  koid12_texture_destroy(&ids);
  OK(koi_free(dq));
  OK(koi_free(di));
  OK(koi_free(dx));
}

/* koi_vertex_index and koi_instance_index count from the draw's first
 * vertex (an indexed draw's base vertex) and first instance, as on the
 * other backends. */
void test_d3d12_graphics_first_vertex(void) {
  D12_ONLY();
  uint32_t img[W * H * 4];
  koid12_texture rt = dtarget(DXGI_FORMAT_R32G32B32A32_UINT);
  dclear(&rt, 0, 0, 0, 0);
  OK(koid12_draw(d12vs_ids, d12fs_ids,
                 koid12_draw_config(.color = {{rt.rtv}}, .topology = D3D_PRIMITIVE_TOPOLOGY_POINTLIST,
                                    .vertex_count = 3, .first_vertex = 2, .instance_count = 2, .first_instance = 1),
                 (), ()));
  OK(koid12_texture_read(&rt, 0, 0, img, 0));
  for (unsigned y = 0; y < 4; ++y)
    for (unsigned x = 0; x < 6; ++x) {
      uint32_t *p = img + (y * W + x) * 4;
      int in = x >= 2 && x < 5 && y >= 1 && y < 3;
      TEST_ASSERT_EQUAL_UINT32_MESSAGE(in ? x + 100 : 0, p[0], "vertex index");
      TEST_ASSERT_EQUAL_UINT32_MESSAGE(in ? y + 100 : 0, p[1], "instance index");
    }
  /* Indexed, with a base vertex. */
  uint32_t idx[3] = {0, 1, 2};
  koi_dptr(uint32_t) dx;
  OK(koi_malloc(&dx, sizeof idx));
  OK(koi_memcpy(dx, idx, sizeof idx));
  dclear(&rt, 0, 0, 0, 0);
  OK(koid12_draw(d12vs_ids, d12fs_ids,
                 koid12_draw_config(.color = {{rt.rtv}}, .topology = D3D_PRIMITIVE_TOPOLOGY_POINTLIST, .indices = dx,
                                    .index_format = DXGI_FORMAT_R32_UINT, .index_count = 3, .base_vertex = 5,
                                    .first_instance = 3),
                 (), ()));
  OK(koid12_texture_read(&rt, 0, 0, img, 0));
  for (unsigned x = 0; x < 10; ++x) {
    uint32_t *p = img + (3 * W + x) * 4;
    int in = x >= 5 && x < 8;
    TEST_ASSERT_EQUAL_UINT32_MESSAGE(in ? x + 100 : 0, p[0], "indexed: vertex index");
    TEST_ASSERT_EQUAL_UINT32_MESSAGE(in ? 103 : 0, p[1], "indexed: instance index");
  }
  OK(koi_free(dx));
  koid12_texture_destroy(&rt);
}

/* Depth: a far triangle, then a nearer one in front and a farther one
 * behind; two targets and a written depth. */
void test_d3d12_graphics_depth_mrt(void) {
  D12_ONLY();
  unsigned char a[W * H * 4], b[W * H * 4];
  float dep[W * H];
  koid12_texture ca = dtarget(DXGI_FORMAT_R8G8B8A8_UNORM), cb = dtarget(DXGI_FORMAT_R8G8B8A8_UNORM);
  koid12_texture ds = dtarget(DXGI_FORMAT_D32_FLOAT);
  OK(koid12_texture_clear(&ds, NULL, 1.0f, 0));
  dclear(&ca, 0, 0, 0, 1);
  OK(koid12_draw(d12vs_full, d12fs_color, koid12_draw_config(.color = {{ca.rtv}}, .depth = {ds.dsv}, .vertex_count = 3),
                 (0.5f), (koi_f32_4_make(0, 0, 1, 1))));
  OK(koid12_draw(d12vs_full, d12fs_color, koid12_draw_config(.color = {{ca.rtv}}, .depth = {ds.dsv}, .vertex_count = 3),
                 (0.7f), (koi_f32_4_make(1, 1, 1, 1)))); /* behind: hidden */
  OK(koid12_texture_read(&ca, 0, 0, a, 0));
  DPX(a, 4, 4, 0, 0, 255, 255);
  OK(koid12_texture_read(&ds, 0, 0, dep, 0));
  TEST_ASSERT_FLOAT_WITHIN(1e-4f, 0.5f, dep[4 * W + 4]);
  /* Two targets, depth from the fragment shader. */
  OK(koid12_draw(d12vs_full, d12fs_mrt,
                 koid12_draw_config(.color = {{ca.rtv}, {cb.rtv}}, .depth = {ds.dsv, .clear = 1, .clear_depth = 1.0f},
                                    .vertex_count = 3),
                 (0.9f), (0.25f)));
  OK(koid12_texture_read(&ca, 0, 0, a, 0));
  OK(koid12_texture_read(&cb, 0, 0, b, 0));
  OK(koid12_texture_read(&ds, 0, 0, dep, 0));
  DPX(a, 4, 4, 255, 0, 0, 255);
  DPX(b, 2, 4, 0, 255, 0, 255);
  DPX(b, 12, 4, 0, 0, 0, 255);
  TEST_ASSERT_FLOAT_WITHIN(1e-4f, 0.25f, dep[4 * W + 4]);
  /* Depth only: the depth test still culls. */
  OK(koid12_draw_depth_only(d12vs_full, koid12_draw_config(.depth = {ds.dsv}, .vertex_count = 3), (0.1f)));
  OK(koid12_texture_read(&ds, 0, 0, dep, 0));
  TEST_ASSERT_FLOAT_WITHIN(1e-4f, 0.1f, dep[8 * W + 8]);
  /* Sampled with a comparison. */
  D3D12_SAMPLER_DESC sd;
  memset(&sd, 0, sizeof sd);
  sd.Filter = D3D12_FILTER_COMPARISON_MIN_MAG_MIP_POINT;
  sd.AddressU = sd.AddressV = sd.AddressW = D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
  sd.ComparisonFunc = D3D12_COMPARISON_FUNC_LESS;
  sd.MaxLOD = 1000.0f;
  koid12_sampler cmp;
  OK(koid12_sampler_create(&sd, &cmp));
  koi_dptr(float) d;
  OK(koi_malloc(&d, 2 * sizeof(float)));
  OK(koi_launch(d12_depth_cmp, koi_dim3_make(1, 1, 1), ds.srv, cmp, d));
  float got[2];
  OK(koi_memcpy(got, d, sizeof got));
  TEST_ASSERT_EQUAL_FLOAT(0.0f, got[0]); /* 0.5 < 0.1: fails */
  TEST_ASSERT_EQUAL_FLOAT(1.0f, got[1]); /* 0.05 < 0.1 */
  OK(koi_free(d));
  koid12_sampler_destroy(cmp);
  koid12_texture_destroy(&ca);
  koid12_texture_destroy(&cb);
  koid12_texture_destroy(&ds);
}

/* Blending over a cleared target, and a blend constant. */
void test_d3d12_graphics_blend(void) {
  D12_ONLY();
  unsigned char img[W * H * 4];
  koid12_texture rt = dtarget(DXGI_FORMAT_R8G8B8A8_UNORM);
  dclear(&rt, 0, 0, 1, 1);
  OK(koid12_draw(d12vs_full, d12fs_color,
                 koid12_draw_config(.color = {{rt.rtv, .blend = koid12_blend_alpha}}, .vertex_count = 3), (0.0f),
                 (koi_f32_4_make(1, 0, 0, 0.5f))));
  OK(koid12_texture_read(&rt, 0, 0, img, 0));
  DPX(img, 3, 3, 128, 0, 128, 255);
  koid12_blend k = {D3D12_BLEND_BLEND_FACTOR, D3D12_BLEND_ZERO, 0, D3D12_BLEND_ONE, D3D12_BLEND_ZERO, 0, 0};
  OK(koid12_draw(d12vs_full, d12fs_color,
                 koid12_draw_config(.color = {{rt.rtv, .blend = &k}}, .vertex_count = 3,
                                    .blend_constant = {0.5f, 0.25f, 1.0f, 1.0f}),
                 (0.0f), (koi_f32_4_make(1, 1, 1, 1))));
  OK(koid12_texture_read(&rt, 0, 0, img, 0));
  DPX(img, 3, 3, 128, 64, 255, 255);
  koid12_texture_destroy(&rt);
}

/* Textures shared by kernels and shaders: a kernel fills a storage texture
 * (its unordered access view), a fragment shader samples it (its shader
 * resource view), a kernel loads texels; and the texture's contents
 * written and read from the host. */
void test_d3d12_graphics_textures(void) {
  D12_ONLY();
  unsigned char img[W * H * 4];
  koid12_texture src = dtarget(DXGI_FORMAT_R8G8B8A8_UNORM), rt = dtarget(DXGI_FORMAT_R8G8B8A8_UNORM);
  TEST_ASSERT_TRUE(src.uav && src.srv && src.rtv);
  koid12_sampler s;
  OK(koid12_sampler_create(NULL, &s));
  OK(koi_launch(d12_fill, koi_dim3_make(2, 2, 1), src.uav));
  OK(koid12_draw(d12vs_full, d12fs_tex, koid12_draw_config(.color = {{rt.rtv}}, .vertex_count = 3), (0.0f),
                 (src.srv, s)));
  OK(koid12_texture_read(&rt, 0, 0, img, 0));
  DPX(img, 1, 1, 255, 0, 255, 255);
  DPX(img, 14, 1, 0, 0, 255, 255);
  DPX(img, 1, 14, 255, 0, 0, 255);
  DPX(img, 14, 14, 0, 0, 0, 255);
  koi_dptr(float) d;
  OK(koi_malloc(&d, 3 * sizeof(float)));
  OK(koi_launch(d12_read_px, koi_dim3_make(1, 1, 1), src.srv, d));
  float got[3];
  OK(koi_memcpy(got, d, sizeof got));
  TEST_ASSERT_EQUAL_FLOAT(1.0f, got[0]);
  TEST_ASSERT_EQUAL_FLOAT(0.0f, got[1]);
  TEST_ASSERT_EQUAL_FLOAT((float)W, got[2]);
  /* From the host, rows padded. */
  unsigned char up[H][W * 4 + 8];
  for (int y = 0; y < H; ++y)
    for (int x = 0; x < W; ++x) up[y][x * 4] = (unsigned char)(x * 16), up[y][x * 4 + 1] = (unsigned char)(y * 16),
                                up[y][x * 4 + 2] = 7, up[y][x * 4 + 3] = 255;
  OK(koid12_texture_write(&src, 0, 0, up, sizeof up[0]));
  OK(koid12_texture_read(&src, 0, 0, img, 0));
  DPX(img, 3, 5, 48, 80, 7, 255);
  OK(koi_launch(d12_read_px, koi_dim3_make(1, 1, 1), src.srv, d));
  OK(koi_memcpy(got, d, sizeof got));
  TEST_ASSERT_FLOAT_WITHIN(1e-3f, 32.0f / 255.0f, got[0]);
  OK(koi_free(d));
  koid12_sampler_destroy(s);
  koid12_texture_destroy(&src);
  koid12_texture_destroy(&rt);
}

/* A fragment shader writing a buffer and printing; built-ins; argument
 * blocks for both stages. */
void test_d3d12_graphics_builtins_print(void) {
  D12_ONLY();
  unsigned char img[W * H * 4];
  koid12_texture rt = dtarget(DXGI_FORMAT_R8G8B8A8_UNORM);
  koi_dptr(unsigned) hits;
  OK(koi_malloc(&hits, W * H * 4));
  OK(koi_memset(hits, 0, W * H * 4));
  dcapture();
  OK(koid12_draw(d12vs_full, d12fs_count, koid12_draw_config(.color = {{rt.rtv}}, .vertex_count = 3), (0.0f), (hits)));
  OK(koi_device_synchronize());
  char *out = dcapture_end();
  TEST_ASSERT_NOT_NULL(strstr(out, "fragment 3 5\n"));
  free(out);
  unsigned h[W * H];
  OK(koi_memcpy(h, hits, sizeof h));
  for (int i = 0; i < W * H; ++i) TEST_ASSERT_EQUAL_UINT(1, h[i]);
  OK(koid12_draw(d12vs_full, d12fs_builtins, koid12_draw_config(.color = {{rt.rtv}}, .vertex_count = 3), (0.0f), ()));
  OK(koid12_texture_read(&rt, 0, 0, img, 0));
  /* d12vs_full winds clockwise: a back face, as on the other backends */
  DPX(img, 0, 0, 0, 8, 0, 255);
  DPX(img, 8, 3, 0, 136, 0, 255);
  D12Big m;
  memset(&m, 0, sizeof m);
  m.b.c[1].y = 0.5f;
  m.c.c[3].w = 42.0f;
  dcapture();
  OK(koid12_draw(d12vs_big, d12fs_big, koid12_draw_config(.color = {{rt.rtv}}, .vertex_count = 3), (m, 0.0f),
                 (m, koi_f32_4_make(1, 0, 1, 1))));
  OK(koid12_texture_read(&rt, 0, 0, img, 0));
  out = dcapture_end();
  TEST_ASSERT_NOT_NULL(strstr(out, "big 42\n"));
  free(out);
  DPX(img, 5, 5, 255, 128, 255, 255);
  OK(koi_free(hits));
  koid12_texture_destroy(&rt);
}

/* Stencil: a draw marks the stencil, the next draws only where it is set. */
void test_d3d12_graphics_stencil(void) {
  D12_ONLY();
  unsigned char img[W * H * 4];
  koid12_texture rt = dtarget(DXGI_FORMAT_R8G8B8A8_UNORM), ds = dtarget(DXGI_FORMAT_D24_UNORM_S8_UINT);
  dclear(&rt, 0, 0, 0, 1);
  OK(koid12_texture_clear(&ds, NULL, 1.0f, 0));
  koi_f32_2 tri[3] = {{-1, 1}, {1, 1}, {-1, -1}};
  koi_dptr(koi_f32_2) d;
  OK(koi_malloc(&d, sizeof tri));
  OK(koi_memcpy(d, tri, sizeof tri));
  koid12_stencil mark = {D3D12_COMPARISON_FUNC_ALWAYS, 0, 0, D3D12_STENCIL_OP_REPLACE};
  OK(koid12_draw(d12vs_pull, d12fs_solid,
                 koid12_draw_config(.color = {{rt.rtv}}, .depth = {ds.dsv, .compare = D3D12_COMPARISON_FUNC_ALWAYS},
                                    .vertex_count = 3, .stencil_test = 1, .stencil_front = mark, .stencil_back = mark,
                                    .stencil_reference = 1),
                 (d), (koi_f32_4_make(0, 0, 1, 1))));
  koid12_stencil eq = {D3D12_COMPARISON_FUNC_EQUAL, 0, 0, 0};
  OK(koid12_draw(d12vs_full, d12fs_color,
                 koid12_draw_config(.color = {{rt.rtv}}, .depth = {ds.dsv, .compare = D3D12_COMPARISON_FUNC_ALWAYS},
                                    .vertex_count = 3, .stencil_test = 1, .stencil_front = eq, .stencil_back = eq,
                                    .stencil_reference = 1),
                 (0.0f), (koi_f32_4_make(0, 1, 0, 1))));
  OK(koid12_texture_read(&rt, 0, 0, img, 0));
  DPX(img, 0, 0, 0, 255, 0, 255);
  DPX(img, W - 1, H - 1, 0, 0, 0, 255);
  OK(koi_free(d));
  koid12_texture_destroy(&rt);
  koid12_texture_destroy(&ds);
}

/* Indirect draws: the counts from device memory, plain and indexed. */
void test_d3d12_graphics_indirect(void) {
  D12_ONLY();
  unsigned char img[W * H * 4];
  koid12_texture rt = dtarget(DXGI_FORMAT_R8G8B8A8_UNORM);
  dclear(&rt, 0, 0, 0, 1);
  D3D12_DRAW_ARGUMENTS da = {3, 1, 0, 0};
  koi_dptr(D3D12_DRAW_ARGUMENTS) dind;
  OK(koi_malloc(&dind, sizeof da));
  OK(koi_memcpy(dind, &da, sizeof da));
  OK(koid12_draw(d12vs_full, d12fs_color, koid12_draw_config(.color = {{rt.rtv}}, .indirect = dind), (0.0f),
                 (koi_f32_4_make(0, 1, 0, 1))));
  OK(koid12_texture_read(&rt, 0, 0, img, 0));
  DPX(img, 7, 7, 0, 255, 0, 255);
  koi_dptr(D12Vertex) dq;
  koi_dptr(D12Instance) di;
  koi_dptr(uint16_t) dx;
  dupload_quad(&dq, &di, &dx);
  dclear(&rt, 0, 0, 0, 1);
  D3D12_DRAW_INDEXED_ARGUMENTS ia[2] = {{6, 1, 0, 0, 0}, {6, 1, 0, 0, 1}};
  koi_dptr(D3D12_DRAW_INDEXED_ARGUMENTS) dia;
  OK(koi_malloc(&dia, sizeof ia));
  OK(koi_memcpy(dia, ia, sizeof ia));
  OK(koid12_draw(d12vs_attrs, d12fs_colored,
                 koid12_draw_config(.color = {{rt.rtv}}, .indices = dx, .indirect = dia, .draw_count = 2), (dq, di),
                 ()));
  OK(koid12_texture_read(&rt, 0, 0, img, 0));
  DPX(img, 1, 1, 255, 0, 0, 255);
  DPX(img, 14, 14, 0, 255, 0, 255);
  OK(koi_free(dind));
  OK(koi_free(dia));
  OK(koi_free(dq));
  OK(koi_free(di));
  OK(koi_free(dx));
  koid12_texture_destroy(&rt);
}

/* Multisampling, resolved into a single-sampled texture. */
void test_d3d12_graphics_resolve(void) {
  D12_ONLY();
  unsigned char img[W * H * 4];
  koid12_texture ms;
  OK(koid12_texture_create(koid12_texture_desc(.format = DXGI_FORMAT_R8G8B8A8_UNORM, .width = W, .height = H,
                                               .samples = 4), &ms));
  TEST_ASSERT_EQUAL_UINT(0, ms.uav);
  koid12_texture rt = dtarget(DXGI_FORMAT_R8G8B8A8_UNORM);
  koi_f32_2 tri[3] = {{-1, 1}, {1, 1}, {-1, -1}};
  koi_dptr(koi_f32_2) d;
  OK(koi_malloc(&d, sizeof tri));
  OK(koi_memcpy(d, tri, sizeof tri));
  OK(koid12_draw(d12vs_pull, d12fs_solid,
                 koid12_draw_config(.color = {{ms.rtv, .clear = 1, .clear_color = {0, 0, 0, 1}, .resolve = rt.resource}},
                                    .vertex_count = 3),
                 (d), (koi_f32_4_make(1, 1, 1, 1))));
  OK(koid12_texture_read(&rt, 0, 0, img, 0));
  DPX(img, 0, 0, 255, 255, 255, 255);
  DPX(img, W - 1, H - 1, 0, 0, 0, 255);
  /* On the diagonal: some samples in, some out. */
  int partial = 0;
  for (int x = 0; x < W; ++x) {
    int v = img[((W - 1 - x) * W + x) * 4];
    if (v > 10 && v < 245) partial = 1;
  }
  TEST_ASSERT_TRUE_MESSAGE(partial, "no partly covered pixel on the edge");
  OK(koi_free(d));
  koid12_texture_destroy(&ms);
  koid12_texture_destroy(&rt);
}

/* Errors: a kernel drawn, a shader launched, a missing format, a stencil
 * test without stencil. */
void test_d3d12_graphics_errors(void) {
  D12_ONLY();
  koid12_texture rt = dtarget(DXGI_FORMAT_R8G8B8A8_UNORM);
  TEST_ASSERT_EQUAL_INT(KOI_ERROR_INVALID_VALUE,
                        koid12_draw(d12vs_full, d12fs_color, koid12_draw_config(.color = {{(koid12_descriptor)((uintptr_t)rt.rtv + 1)}}, .vertex_count = 3),
                                    (0.0f), (koi_f32_4_make(1, 1, 1, 1))));
  TEST_ASSERT_EQUAL_INT(KOI_ERROR_INVALID_VALUE,
                        koid12_draw(d12vs_full, d12fs_color,
                                    koid12_draw_config(.color = {{rt.rtv}}, .vertex_count = 3, .stencil_test = 1),
                                    (0.0f), (koi_f32_4_make(1, 1, 1, 1))));
  TEST_ASSERT_EQUAL_INT(KOI_ERROR_INVALID_VALUE,
                        koid12_draw(d12vs_full, d12fs_color, koid12_draw_config(.vertex_count = 3), (0.0f),
                                    (koi_f32_4_make(1, 1, 1, 1))));
  TEST_ASSERT_NOT_NULL(strstr(koi_get_error_string(), "koid12_set_render_targets"));
  TEST_ASSERT_EQUAL_INT(KOI_SUCCESS, koi_kernel_supported(d12fs_color)); /* (koi_draw draws it too) */
  koid12_texture_destroy(&rt);
}

/* The program's command list: Koi's draws recorded into it, into a
 * koid12_texture, then into the program's render targets. */
void test_d3d12_graphics_program_list(void) {
  D12_ONLY();
  unsigned char img[W * H * 4];
  koid12_texture rt = dtarget(DXGI_FORMAT_R8G8B8A8_UNORM);
  dclear(&rt, 0, 0, 0, 1);
  koi_f32_2 tri[3] = {{-1, 1}, {1, 1}, {-1, -1}};
  koi_dptr(koi_f32_2) d;
  OK(koi_malloc(&d, sizeof tri));
  OK(koi_memcpy(d, tri, sizeof tri));
  OK(koi_device_synchronize());
  ID3D12Device *dev = koid12_context_get_device(koi_get_context());
  ID3D12CommandQueue *q = koid12_context_get_queue(koi_get_context());
  TEST_ASSERT_NOT_NULL(dev);
  TEST_ASSERT_NOT_NULL(q);
  static const GUID iid_alloc = {0x6102dee4, 0xaf59, 0x4b09, {0xb9, 0x99, 0xb4, 0x4d, 0x73, 0xf0, 0x9b, 0x24}};
  static const GUID iid_list = {0x5b160d0f, 0xac1b, 0x4185, {0x8b, 0xa8, 0xb3, 0xae, 0x42, 0xa5, 0xa4, 0x55}};
  static const GUID iid_fence = {0x0a753dcf, 0xc4d8, 0x4b91, {0xad, 0xf6, 0xbe, 0x5a, 0x60, 0xd9, 0x5a, 0x76}};
  ID3D12CommandAllocator *a = NULL;
  ID3D12GraphicsCommandList *l = NULL;
  ID3D12Fence *f = NULL;
  TEST_ASSERT_TRUE(SUCCEEDED(dev->lpVtbl->CreateCommandAllocator(dev, D3D12_COMMAND_LIST_TYPE_DIRECT, &iid_alloc,
                                                                 (void **)&a)));
  TEST_ASSERT_TRUE(SUCCEEDED(dev->lpVtbl->CreateCommandList(dev, 0, D3D12_COMMAND_LIST_TYPE_DIRECT, a, NULL, &iid_list,
                                                            (void **)&l)));
  TEST_ASSERT_TRUE(SUCCEEDED(dev->lpVtbl->CreateFence(dev, 0, D3D12_FENCE_FLAG_NONE, &iid_fence, (void **)&f)));
  OK(koid12_set_command_list(l));
  OK(koid12_draw(d12vs_full, d12fs_color, koid12_draw_config(.color = {{rt.rtv}}, .vertex_count = 3), (0.0f),
                 (koi_f32_4_make(0, 1, 0, 1))));
  TEST_ASSERT_EQUAL_INT(KOI_ERROR_INVALID_VALUE, koid12_texture_read(&rt, 0, 0, img, 0));
  /* The program's render targets (rt stays a render target, as the draw left it). */
  D3D12_CPU_DESCRIPTOR_HANDLE h = {(SIZE_T)rt.rtv};
  l->lpVtbl->OMSetRenderTargets(l, 1, &h, FALSE, NULL);
  OK(koid12_set_render_targets(&(koid12_render_targets){.color = {DXGI_FORMAT_R8G8B8A8_UNORM}, .width = W, .height = H}));
  OK(koid12_draw(d12vs_pull, d12fs_solid, koid12_draw_config(.vertex_count = 3), (d), (koi_f32_4_make(1, 0, 0, 1))));
  OK(koid12_set_command_list(NULL));
  TEST_ASSERT_TRUE(SUCCEEDED(l->lpVtbl->Close(l)));
  ID3D12CommandList *ls[1] = {(ID3D12CommandList *)l};
  q->lpVtbl->ExecuteCommandLists(q, 1, ls);
  q->lpVtbl->Signal(q, f, 1);
  f->lpVtbl->SetEventOnCompletion(f, 1, NULL);
  OK(koid12_texture_read(&rt, 0, 0, img, 0));
  DPX(img, 0, 0, 255, 0, 0, 255);
  DPX(img, W - 1, H - 1, 0, 255, 0, 255);
  OK(koi_free(d));
  f->lpVtbl->Release(f);
  l->lpVtbl->Release(l);
  a->lpVtbl->Release(a);
  koid12_texture_destroy(&rt);
}
#endif
