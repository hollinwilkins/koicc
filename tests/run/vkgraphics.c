/* The Vulkan API's graphics (M23), both layers: koiv_draw into image views
 * (raw attachments, and koiv_texture views that need no format or extent),
 * read back and checked. Covers generic shaders and __koiv_ shaders with
 * koiv_ resource types, vertex pulling and hardware attributes (instancing,
 * indices), sampled and storage textures shared with kernels, depth,
 * blending, several targets, integer targets, load and clear ops, printf
 * from shaders, and the program's own command buffer and rendering.
 * Ignored unless the context is a Vulkan one. */
#define _GNU_SOURCE
#include "koitest.h"
#include <stdlib.h>
#ifdef KOI_VULKAN
#include <dlfcn.h>
#endif
#include <stdint.h>
#include <string.h>

#define W 16
#define H 16

#ifdef KOI_VULKAN
static int vnear(int a, int b) { return a - b <= 2 && b - a <= 2; }
static void vexpect_px(const unsigned char *img, int x, int y, int r, int g, int b, int a, int line) {
  const unsigned char *p = img + (y * W + x) * 4;
  if (!vnear(p[0], r) || !vnear(p[1], g) || !vnear(p[2], b) || !vnear(p[3], a)) {
    char m[160];
    snprintf(m, sizeof m, "pixel (%d, %d) is (%d, %d, %d, %d), expected (%d, %d, %d, %d)", x, y, p[0], p[1], p[2], p[3],
             r, g, b, a);
    UNITY_TEST_FAIL(line, m);
  }
}
#define VPX(img, x, y, r, g, b, a) vexpect_px(img, x, y, r, g, b, a, __LINE__)
#endif

/* ------------------------------------------------------------- shaders */
typedef struct {
  koi_f32_4 pos __position__;
  koi_f32_2 uv;
} VgVaryings;

/* A triangle covering the whole target, at depth z; uv (0, 0) at the top
 * left. */
__vertex__ VgVaryings vkvs_full(float z) {
  unsigned i = koi_vertex_index;
  koi_f32_2 p = koi_f32_2_make((float)((i << 1) & 2u), (float)(i & 2u));
  VgVaryings o;
  o.pos = koi_f32_4_make(p.x * 2.0f - 1.0f, 1.0f - p.y * 2.0f, z, 1.0f);
  o.uv = p;
  return o;
}
__fragment__ koi_f32_4 vkfs_color(VgVaryings in, koi_f32_4 color) { return color; }

/* Vertex pulling from a buffer. */
__vertex__ koi_f32_4 vkvs_pull(const koi_f32_2 *pos) {
  koi_f32_2 p = pos[koi_vertex_index];
  return koi_f32_4_make(p.x, p.y, 0.0f, 1.0f);
}
__fragment__ koi_f32_4 vkfs_solid(koi_f32_4 pos, koi_f32_4 color) { return color; }

/* Hardware vertex attributes. */
typedef struct {
  koi_f32_2 pos;
  koi_vertex_field(unorm8x4) color;
} VgVertex;
typedef struct {
  koi_f32_2 offset;
  koi_unorm8x4 tint; /* packed: read as a u32, unpacked in the shader */
} VgInstance;
typedef struct {
  koi_f32_4 pos __position__;
  koi_f32_4 color;
  unsigned id __flat__;
} VgColored;

__vertex__ VgColored vkvs_attrs(__vertex__ const VgVertex *v, __instance__ const VgInstance *inst) {
  VgColored o;
  o.pos = koi_f32_4_make(v->pos.x + inst->offset.x, v->pos.y + inst->offset.y, 0.0f, 1.0f);
  koi_f32_4 t = koi_unorm8x4_unpack(inst->tint), c = koi_vertex_unpack(v->color);
  o.color = koi_f32_4_make(c.x * t.x, c.y * t.y, c.z * t.z, c.w * t.w);
  o.id = koi_instance_index;
  return o;
}
__fragment__ koi_f32_4 vkfs_colored(VgColored in) { return in.color; }
__fragment__ koi_u32_4 vkfs_id(VgColored in) { return koi_u32_4_make(in.id + 1u, 0u, 0u, 1u); }

/* Several targets and depth. */
typedef struct {
  koi_f32_4 a;
  koi_f32_4 b;
  float depth __frag_depth__;
} VgMrt;
__fragment__ VgMrt vkfs_mrt(VgVaryings in, float depth) {
  VgMrt o;
  o.a = koi_f32_4_make(1.0f, 0.0f, 0.0f, 1.0f);
  o.b = koi_f32_4_make(0.0f, in.uv.x < 0.5f ? 1.0f : 0.0f, 0.0f, 1.0f);
  o.depth = depth;
  return o;
}

/* A fragment shader writing a buffer (one word per pixel) and printing. */
__fragment__ void vkfs_count(VgVaryings in, unsigned *hits) {
  unsigned x = (unsigned)in.pos.x, y = (unsigned)in.pos.y;
  hits[y * W + x] += 1u;
  if (x == 3u && y == 5u) printf("fragment %u %u\n", x, y);
}

/* Sampling. */
__fragment__ koi_f32_4 vkfs_tex(VgVaryings in, koi_texture2d t, koi_sampler s) {
  return koi_texture2d_sample(t, s, in.uv);
}
/* Built-ins. */
__fragment__ koi_f32_4 vkfs_builtins(VgVaryings in) {
  float f = koi_front_facing ? 1.0f : 0.0f;
  return koi_f32_4_make(f, koi_frag_coord.x / (float)W, 0.0f, 1.0f);
}

/* Kernels on the same textures. */
__compute__ koi_workgroup_size(8, 8, 1) void vk_fill(__texture_format__(rgba8unorm) koi_storage_texture2d t) {
  unsigned x = koi_global_id.x, y = koi_global_id.y;
  koi_storage_texture2d_store(t, koi_i32_2_make((int)x, (int)y), koi_f32_4_make(x < 8u ? 1.0f : 0.0f, 0.0f,
                                                                                 y < 8u ? 1.0f : 0.0f, 1.0f));
}
__compute__ koi_workgroup_size(1, 1, 1) void vk_read_px(koi_texture2d t, float *out) {
  out[0] = koi_texture2d_load(t, koi_i32_2_make(2, 2), 0).x;
  out[1] = koi_texture2d_load(t, koi_i32_2_make(13, 13), 0).x;
  koi_u32_2 s = koi_texture2d_dimensions(t);
  out[2] = (float)s.x;
}

/* Arguments beyond each stage's push constants (argument blocks). */
typedef struct { koi_f32_4x4 a, b, c; } VgBig;
__vertex__ VgVaryings vkvs_big(VgBig m, float z) {
  unsigned i = koi_vertex_index;
  koi_f32_2 p = koi_f32_2_make((float)((i << 1) & 2u), (float)(i & 2u));
  VgVaryings o;
  o.pos = koi_f32_4_make(p.x * 2.0f - 1.0f + m.a.c[0].x, 1.0f - p.y * 2.0f, z, 1.0f); /* m.a.c[0].x is 0 */
  o.uv = p;
  return o;
}
__fragment__ koi_f32_4 vkfs_big(VgVaryings in, VgBig m, koi_f32_4 color) {
  if (koi_frag_coord.x < 1.0f && koi_frag_coord.y < 1.0f) printf("big %d\n", (int)m.c.c[3].w);
  return koi_f32_4_make(color.x, m.b.c[1].y, color.z, 1.0f);
}

#ifdef KOI_VULKAN
/* The same through the Vulkan API's own types. */
__koiv_fragment__ koi_f32_4 vkfs_tex_raw(VgVaryings in, koiv_texture2d t, koiv_sampler s) {
  return koi_texture2d_sample(t, s, in.uv);
}
__koiv_compute__ koi_workgroup_size(8, 8, 1) void vk_fill_raw(__texture_format__(rgba8unorm) koiv_storage_texture2d t) {
  unsigned x = koi_global_id.x, y = koi_global_id.y;
  koi_storage_texture2d_store(t, koi_i32_2_make((int)x, (int)y), koi_f32_4_make(0.0f, 1.0f, 0.0f, 1.0f));
}
__koiv_compute__ koi_workgroup_size(1, 1, 1) void vk_mark(unsigned *p) { p[0] = 77u; }

/* Geometry: each point becomes a square of half-size *half, colored per
 * primitive. Arguments (a pointer and a value) come from a storage buffer. */
typedef struct { koi_f32_4 pos __position__; } VgPt;
typedef struct {
  koi_f32_4 pos __position__;
  koi_f32_4 color;
  unsigned prim __flat__;
} VgGs;
__koiv_vertex__ VgPt vkvs_pt(const koi_f32_2 *pos) {
  VgPt o;
  koi_f32_2 p = pos[koi_vertex_index];
  o.pos = koi_f32_4_make(p.x, p.y, 0.0f, 1.0f);
  return o;
}
__koiv_geometry__ koiv_geometry_output(triangle_strip, 4) void vkgs_square(const VgPt in[1], const float *half,
                                                                           koi_f32_4 tint) {
  float h = *half;
  for (int i = 0; i < 4; ++i) {
    VgGs o;
    o.pos = koi_f32_4_make(in[0].pos.x + ((i & 1) ? h : -h), in[0].pos.y + ((i & 2) ? h : -h), 0.0f, 1.0f);
    o.color = koiv_primitive_id == 0u ? tint : koi_f32_4_make(0.0f, 1.0f, 0.0f, 1.0f);
    o.prim = koiv_primitive_id;
    koiv_emit_vertex(o);
  }
  koiv_end_primitive();
}
/* The same with a hook point in the geometry shader, whose buffer slot
 * scales the squares; its hooks read the slot but don't store there. */
__hook__ koi_hook_buffers(scale) float vk_hook_half(float h) { return h; }
__koiv_geometry__ koiv_geometry_output(triangle_strip, 4) void vkgs_hooked(const VgPt in[1], const float *half,
                                                                           koi_f32_4 tint) {
  float h = vk_hook_half(*half);
  for (int i = 0; i < 4; ++i) {
    VgGs o;
    o.pos = koi_f32_4_make(in[0].pos.x + ((i & 1) ? h : -h), in[0].pos.y + ((i & 2) ? h : -h), 0.0f, 1.0f);
    o.color = koiv_primitive_id == 0u ? tint : koi_f32_4_make(0.0f, 1.0f, 0.0f, 1.0f);
    o.prim = koiv_primitive_id;
    koiv_emit_vertex(o);
  }
  koiv_end_primitive();
}
__koiv_fragment__ koi_f32_4 vkfs_gs(VgGs in) {
  return koi_f32_4_make(in.color.x, in.color.y, in.color.z, in.prim < 2u ? 1.0f : 0.0f);
}

/* Tessellation: one triangle patch, subdivided; the evaluation shader
 * places each vertex from its barycentric coordinates. */
__koiv_tess_control__ VgVaryings vktcs(const VgVaryings in[3], float level) {
  if (koiv_invocation_id == 0u)
    koiv_set_tess_levels(koi_f32_4_make(level, level, level, 1.0f), koi_f32_2_make(level, 1.0f));
  return in[koiv_invocation_id];
}
__koiv_tess_eval__ koiv_tess_layout(triangles, equal_spacing, ccw) VgVaryings vktes(const VgVaryings in[3], float z) {
  koi_f32_3 t = koiv_tess_coord;
  VgVaryings o;
  o.pos = koi_f32_4_make(in[0].pos.x * t.x + in[1].pos.x * t.y + in[2].pos.x * t.z,
                         in[0].pos.y * t.x + in[1].pos.y * t.y + in[2].pos.y * t.z, z, 1.0f);
  o.uv = koi_f32_2_make(in[0].uv.x * t.x + in[1].uv.x * t.y + in[2].uv.x * t.z,
                        in[0].uv.y * t.x + in[1].uv.y * t.y + in[2].uv.y * t.z);
  return o;
}
__koiv_fragment__ koi_f32_4 vkfs_uv(VgVaryings in) {
  return koi_f32_4_make(in.uv.x * 0.5f, in.uv.y * 0.5f, 0.0f, 1.0f);
}
/* Mesh shading: each mesh workgroup writes a quad (4 vertices, 2
 * triangles), one vertex per invocation, colored from a buffer; with task
 * shaders, each task workgroup fills a payload for one mesh workgroup. */
typedef struct {
  koi_f32_4 pos __position__;
  koi_f32_4 color;
} VgMesh;
typedef struct {
  koi_f32_4 color;
  float x0;
} VgPayload;
__koiv_mesh__ koi_workgroup_size(4, 1, 1) koiv_mesh_output(4, 2) void vkms_quad(VgMesh *verts, koi_u32_3 *tris,
                                                                               const koi_f32_4 *colors) {
  unsigned i = koi_local_index, g = koi_workgroup_id.x;
  koiv_set_mesh_outputs(4u, 2u);
  float x0 = g == 0u ? -1.0f : 0.0f;
  verts[i].pos = koi_f32_4_make(x0 + (float)(i & 1u), (i & 2u) ? 0.0f : 1.0f, 0.0f, 1.0f);
  verts[i].color = colors[g];
  if (i < 2u) tris[i] = i == 0u ? koi_u32_3_make(0u, 1u, 2u) : koi_u32_3_make(2u, 1u, 3u);
}
__koiv_task__ koi_workgroup_size(1, 1, 1) void vkts(VgPayload *pl, float shade) {
  unsigned g = koi_workgroup_id.x;
  pl->color = koi_f32_4_make(g == 0u ? shade : 0.0f, g == 1u ? shade : 0.0f, 0.0f, 1.0f);
  pl->x0 = g == 0u ? -1.0f : 0.0f;
  koiv_emit_mesh_tasks(1u, 1u, 1u);
}
__koiv_mesh__ koi_workgroup_size(4, 1, 1) koiv_mesh_output(4, 2) void vkms_payload(__koiv_payload__ const VgPayload *pl,
                                                                                  VgMesh *verts, koi_u32_3 *tris) {
  unsigned i = koi_local_index;
  koiv_set_mesh_outputs(4u, 2u);
  verts[i].pos = koi_f32_4_make(pl->x0 + (float)(i & 1u), (i & 2u) ? -1.0f : 0.0f, 0.0f, 1.0f);
  verts[i].color = pl->color;
  if (i < 2u) tris[i] = i == 0u ? koi_u32_3_make(0u, 1u, 2u) : koi_u32_3_make(2u, 1u, 3u);
}
__koiv_fragment__ koi_f32_4 vkfs_mesh(VgMesh in) { return in.color; }

/* A geometry shader passing triangles through, after tessellation. */
__koiv_geometry__ koiv_geometry_output(triangle_strip, 3) void vkgs_pass(const VgVaryings in[3]) {
  for (int i = 0; i < 3; ++i) koiv_emit_vertex(in[i]);
}
#endif

/* ------------------------------------------------------------- helpers */
#ifdef KOI_VULKAN
#define VK_ONLY()                                                         \
  do {                                                                    \
    if (!koitest_vulkan()) TEST_IGNORE_MESSAGE("koiv_draw needs Vulkan"); \
  } while (0)

static koiv_texture vtarget(VkFormat f) {
  koiv_texture t;
  OK(koiv_texture_create(koiv_texture_desc(.format = f, .width = W, .height = H), &t));
  return t;
}
static void vclear(const koiv_texture *t, float r, float g, float b, float a) {
  VkClearValue v;
  memset(&v, 0, sizeof v);
  v.color.float32[0] = r, v.color.float32[1] = g, v.color.float32[2] = b, v.color.float32[3] = a;
  OK(koiv_texture_clear(t, &v));
}

static void vupload_quad(koi_dptr(VgVertex) *dq, koi_dptr(VgInstance) *di, koi_dptr(uint16_t) *dx) {
  VgVertex q[4] = {{{-0.5f, 0.5f}, {{255, 255, 255, 255}}},
                   {{0.0f, 0.5f}, {{255, 255, 255, 255}}},
                   {{-0.5f, 0.0f}, {{255, 255, 255, 255}}},
                   {{0.0f, 0.0f}, {{255, 255, 255, 255}}}};
  VgInstance in[2] = {{{-0.5f, 0.5f}, koi_unorm8x4_pack(koi_f32_4_make(1, 0, 0, 1))},
                      {{1.0f, -1.0f}, koi_unorm8x4_pack(koi_f32_4_make(0, 1, 0, 1))}};
  uint16_t idx[6] = {0, 1, 2, 2, 1, 3};
  OK(koi_malloc(dq, sizeof q));
  OK(koi_malloc(di, sizeof in));
  OK(koi_malloc(dx, sizeof idx));
  OK(koi_memcpy(*dq, q, sizeof q));
  OK(koi_memcpy(*di, in, sizeof in));
  OK(koi_memcpy(*dx, idx, sizeof idx));
}

static char *vout_buf;
static size_t vout_len;
static FILE *vout_f;
static void vcapture(void) {
  vout_f = open_memstream(&vout_buf, &vout_len);
  koi__set_print_streams(vout_f, NULL);
}
static char *vcapture_end(void) {
  koi__set_print_streams(NULL, NULL);
  fclose(vout_f);
  return vout_buf;
}
#endif

/* --------------------------------------------------------------- tests */
void test_vkgraphics_clear_and_draw(void) {
#ifdef KOI_VULKAN
  VK_ONLY();
  unsigned char img[W * H * 4];
  koiv_texture rt = vtarget(VK_FORMAT_R8G8B8A8_UNORM);
  vclear(&rt, 0, 0, 0, 0);
  OK(koiv_draw(vkvs_full, vkfs_color, koiv_draw_config(.color = {{rt.view}}, .vertex_count = 3), (0.0f),
               (koi_f32_4_make(1, 0.5f, 0, 1))));
  OK(koiv_texture_read(&rt, 0, 0, img, 0));
  VPX(img, 0, 0, 255, 128, 0, 255);
  VPX(img, W - 1, H - 1, 255, 128, 0, 255);
  koiv_texture_destroy(&rt);
#endif
}

/* A triangle over the top-left half from pulled vertices: y is up, as on
 * WebGPU. */
void test_vkgraphics_pull(void) {
#ifdef KOI_VULKAN
  VK_ONLY();
  unsigned char img[W * H * 4];
  koiv_texture rt = vtarget(VK_FORMAT_R8G8B8A8_UNORM);
  vclear(&rt, 0, 0, 0, 1);
  koi_f32_2 tri[3] = {{-1, 1}, {1, 1}, {-1, -1}};
  koi_dptr(koi_f32_2) d;
  OK(koi_malloc(&d, sizeof tri));
  OK(koi_memcpy(d, tri, sizeof tri));
  OK(koiv_draw(vkvs_pull, vkfs_solid, koiv_draw_config(.color = {{rt.view}}, .vertex_count = 3), (d),
               (koi_f32_4_make(0, 0, 1, 1))));
  OK(koiv_texture_read(&rt, 0, 0, img, 0));
  VPX(img, 0, 0, 0, 0, 255, 255);
  VPX(img, W - 1, H - 1, 0, 0, 0, 255);
  OK(koi_free(d));
  koiv_texture_destroy(&rt);
#endif
}

/* Hardware attributes: an indexed quad, instanced twice with offsets and
 * tints; then the instance ids into an integer target. */
void test_vkgraphics_attributes(void) {
#ifdef KOI_VULKAN
  VK_ONLY();
  unsigned char img[W * H * 4];
  koi_dptr(VgVertex) dq;
  koi_dptr(VgInstance) di;
  koi_dptr(uint16_t) dx;
  vupload_quad(&dq, &di, &dx);
  koiv_texture rt = vtarget(VK_FORMAT_R8G8B8A8_UNORM);
  vclear(&rt, 0, 0, 0.2f, 1);
  OK(koiv_draw(vkvs_attrs, vkfs_colored,
               koiv_draw_config(.color = {{rt.view}}, .indices = dx, .index_type = VK_INDEX_TYPE_UINT16, .index_count = 6,
                                .instance_count = 2),
               (dq, di), ()));
  OK(koiv_texture_read(&rt, 0, 0, img, 0));
  VPX(img, 0, 0, 255, 0, 0, 255);
  VPX(img, 3, 3, 255, 0, 0, 255);
  VPX(img, 13, 13, 0, 255, 0, 255);
  VPX(img, 8, 8, 0, 0, 51, 255);
  VPX(img, 13, 3, 0, 0, 51, 255);
  koiv_texture_destroy(&rt);

  koiv_texture ut = vtarget(VK_FORMAT_R8G8B8A8_UINT);
  vclear(&ut, 0, 0, 0, 0);
  OK(koiv_draw(vkvs_attrs, vkfs_id,
               koiv_draw_config(.color = {{ut.view}}, .indices = dx, .index_type = VK_INDEX_TYPE_UINT16, .index_count = 6,
                                .instance_count = 2),
               (dq, di), ()));
  OK(koiv_texture_read(&ut, 0, 0, img, 0));
  VPX(img, 0, 0, 1, 0, 0, 1);
  VPX(img, 13, 13, 2, 0, 0, 1);
  VPX(img, 8, 8, 0, 0, 0, 0);
  koiv_texture_destroy(&ut);
  OK(koi_free(dq));
  OK(koi_free(di));
  OK(koi_free(dx));
#endif
}

/* Depth: far red, near green, then a farther blue that fails the test;
 * then two targets with frag_depth. */
void test_vkgraphics_depth_mrt(void) {
#ifdef KOI_VULKAN
  VK_ONLY();
  unsigned char img[W * H * 4];
  koiv_texture rt = vtarget(VK_FORMAT_R8G8B8A8_UNORM), rt2 = vtarget(VK_FORMAT_R8G8B8A8_UNORM),
               dt = vtarget(VK_FORMAT_D32_SFLOAT);
  VkClearValue one;
  memset(&one, 0, sizeof one);
  one.depthStencil.depth = 1.0f;
  vclear(&rt, 0, 0, 0, 1);
  OK(koiv_texture_clear(&dt, &one));
  OK(koiv_draw(vkvs_full, vkfs_color, koiv_draw_config(.color = {{rt.view}}, .depth = {dt.view}, .vertex_count = 3), (0.8f),
               (koi_f32_4_make(1, 0, 0, 1))));
  OK(koiv_draw(vkvs_full, vkfs_color, koiv_draw_config(.color = {{rt.view}}, .depth = {dt.view}, .vertex_count = 3), (0.2f),
               (koi_f32_4_make(0, 1, 0, 1))));
  OK(koiv_draw(vkvs_full, vkfs_color, koiv_draw_config(.color = {{rt.view}}, .depth = {dt.view}, .vertex_count = 3), (0.5f),
               (koi_f32_4_make(0, 0, 1, 1))));
  OK(koiv_texture_read(&rt, 0, 0, img, 0));
  VPX(img, 5, 5, 0, 255, 0, 255);

  float depth[W * H];
  OK(koiv_texture_clear(&dt, &one));
  OK(koiv_draw(vkvs_full, vkfs_mrt, koiv_draw_config(.color = {{rt.view}, {rt2.view}}, .depth = {dt.view}, .vertex_count = 3),
               (0.9f), (0.25f)));
  OK(koiv_texture_read(&rt, 0, 0, img, 0));
  VPX(img, 5, 5, 255, 0, 0, 255);
  OK(koiv_texture_read(&rt2, 0, 0, img, 0));
  VPX(img, 2, 5, 0, 255, 0, 255);
  VPX(img, 13, 5, 0, 0, 0, 255);
  OK(koiv_texture_read(&dt, 0, 0, depth, 0));
  TEST_ASSERT_FLOAT_WITHIN(1e-4f, 0.25f, depth[5 * W + 5]);

  /* depth only: a near depth, then a color draw behind it fails */
  vclear(&rt, 0, 0, 0, 1);
  OK(koiv_texture_clear(&dt, &one));
  OK(koiv_draw_depth_only(vkvs_full, koiv_draw_config(.depth = {dt.view}, .vertex_count = 3), (0.1f)));
  OK(koiv_draw(vkvs_full, vkfs_color, koiv_draw_config(.color = {{rt.view}}, .depth = {dt.view}, .vertex_count = 3), (0.15f),
               (koi_f32_4_make(1, 1, 1, 1))));
  OK(koiv_texture_read(&rt, 0, 0, img, 0));
  VPX(img, 5, 5, 0, 0, 0, 255);
  OK(koiv_texture_read(&dt, 0, 0, depth, 0));
  TEST_ASSERT_FLOAT_WITHIN(1e-4f, 0.1f, depth[5 * W + 5]);
  koiv_texture_destroy(&rt);
  koiv_texture_destroy(&rt2);
  koiv_texture_destroy(&dt);
#endif
}

/* Blending: half-transparent white over red. */
void test_vkgraphics_blend(void) {
#ifdef KOI_VULKAN
  VK_ONLY();
  unsigned char img[W * H * 4];
  koiv_texture rt = vtarget(VK_FORMAT_R8G8B8A8_UNORM);
  vclear(&rt, 1, 0, 0, 1);
  OK(koiv_draw(vkvs_full, vkfs_color, koiv_draw_config(.color = {{rt.view, .blend = koiv_blend_alpha}}, .vertex_count = 3), (0.0f),
               (koi_f32_4_make(1, 1, 1, 0.5f))));
  OK(koiv_texture_read(&rt, 0, 0, img, 0));
  VPX(img, 4, 4, 255, 128, 128, 255);
  vclear(&rt, 0.25f, 0, 0, 0);
  OK(koiv_draw(vkvs_full, vkfs_color, koiv_draw_config(.color = {{rt.view, .blend = koiv_blend_additive}}, .vertex_count = 3),
               (0.0f), (koi_f32_4_make(0.25f, 0.5f, 0, 1))));
  OK(koiv_texture_read(&rt, 0, 0, img, 0));
  VPX(img, 4, 4, 128, 128, 0, 255);
  koiv_texture_destroy(&rt);
#endif
}

/* A kernel fills a storage texture; a draw samples it into a target; a
 * kernel reads the target back. */
void test_vkgraphics_textures(void) {
#ifdef KOI_VULKAN
  VK_ONLY();
  unsigned char img[W * H * 4];
  koiv_texture src = vtarget(VK_FORMAT_R8G8B8A8_UNORM), rt = vtarget(VK_FORMAT_R8G8B8A8_UNORM);
  koiv_sampler s;
  OK(koiv_sampler_create(NULL, &s));
  koi_texture *gsrc, *grt; /* generic kernel and shader: the Vulkan objects wrapped */
  koi_sampler gs;
  OK(koi_texture_from_koiv(&src, &gsrc));
  OK(koi_texture_from_koiv(&rt, &grt));
  OK(koi_sampler_from_koiv(s, &gs));
  TEST_ASSERT_EQUAL_PTR(src.view, koi_texture_get_koiv(gsrc).view);
  TEST_ASSERT_EQUAL_PTR(s, koi_sampler_get_koiv(gs));
  TEST_ASSERT_EQUAL_INT(KOI_FORMAT_RGBA8_UNORM, koi_texture_get_desc(gsrc).format);
  OK(koi_launch(vk_fill, koi_dim3_make(2, 2, 1), gsrc));
  OK(koiv_draw(vkvs_full, vkfs_tex, koiv_draw_config(.color = {{rt.view}}, .vertex_count = 3), (0.0f), (gsrc, gs)));
  OK(koiv_texture_read(&rt, 0, 0, img, 0));
  VPX(img, 2, 2, 255, 0, 255, 255);
  VPX(img, 13, 2, 0, 0, 255, 255);
  VPX(img, 2, 13, 255, 0, 0, 255);
  VPX(img, 13, 13, 0, 0, 0, 255);

  /* host writes, a kernel loads */
  unsigned char up[W * H * 4];
  for (int i = 0; i < W * H; ++i) up[i * 4] = (unsigned char)(i % W < 8 ? 255 : 0), up[i * 4 + 1] = 0,
                                  up[i * 4 + 2] = 0, up[i * 4 + 3] = 255;
  OK(koiv_texture_write(&rt, 0, 0, up, 0));
  float out[3];
  koi_dptr(float) d;
  OK(koi_malloc(&d, sizeof out));
  OK(koi_launch(vk_read_px, koi_dim3_make(1, 1, 1), grt, d));
  OK(koi_memcpy(out, d, sizeof out));
  TEST_ASSERT_FLOAT_WITHIN(1e-3f, 1.0f, out[0]);
  TEST_ASSERT_FLOAT_WITHIN(1e-3f, 0.0f, out[1]);
  TEST_ASSERT_FLOAT_WITHIN(1e-3f, 16.0f, out[2]);
  OK(koi_free(d));

  /* the Vulkan API's own types: a VkImageView and a VkSampler */
  OK(koiv_launch(vk_fill_raw, koi_dim3_make(2, 2, 1), src.view));
  OK(koiv_draw(vkvs_full, vkfs_tex_raw, koiv_draw_config(.color = {{rt.view}}, .vertex_count = 3), (0.0f),
               (src.view, s)));
  OK(koiv_texture_read(&rt, 0, 0, img, 0));
  VPX(img, 2, 2, 0, 255, 0, 255);
  VPX(img, 13, 13, 0, 255, 0, 255);
  koi_texture_destroy(gsrc); /* the wrappers only */
  koi_texture_destroy(grt);
  koi_sampler_destroy(gs);
  koiv_sampler_destroy(s);
  koiv_texture_destroy(&src);
  koiv_texture_destroy(&rt);
#endif
}

/* Built-ins, a fragment shader writing a buffer, printf from a shader. */
void test_vkgraphics_builtins_print(void) {
#ifdef KOI_VULKAN
  VK_ONLY();
  unsigned char img[W * H * 4];
  koiv_texture rt = vtarget(VK_FORMAT_R8G8B8A8_UNORM);
  vclear(&rt, 0, 0, 0, 0);
  OK(koiv_draw(vkvs_full, vkfs_builtins, koiv_draw_config(.color = {{rt.view}}, .vertex_count = 3), (0.0f), ()));
  OK(koiv_texture_read(&rt, 0, 0, img, 0));
  VPX(img, 0, 3, 0, 8, 0, 255); /* back-facing, as on WebGPU */
  VPX(img, 15, 3, 0, 248, 0, 255);

  static unsigned hits[W * H];
  koi_dptr(unsigned) d;
  OK(koi_malloc(&d, sizeof hits));
  OK(koi_memset(d, 0, sizeof hits));
  vcapture();
  OK(koiv_draw(vkvs_full, vkfs_count, koiv_draw_config(.color = {{rt.view}}, .vertex_count = 3), (0.0f), (d)));
  OK(koi_memcpy(hits, d, sizeof hits));
  OK(koi_device_synchronize());
  char *out = vcapture_end();
  for (int i = 0; i < W * H; ++i) TEST_ASSERT_EQUAL_UINT(1, hits[i]);
  TEST_ASSERT_EQUAL_STRING("fragment 3 5\n", out);
  free(out);
  OK(koi_free(d));
  koiv_texture_destroy(&rt);
#endif
}

/* Shader arguments beyond push constants. */
void test_vkgraphics_big_args(void) {
#ifdef KOI_VULKAN
  VK_ONLY();
  unsigned char img[W * H * 4];
  koiv_texture rt = vtarget(VK_FORMAT_R8G8B8A8_UNORM);
  VgBig m;
  memset(&m, 0, sizeof m);
  m.b.c[1].y = 1.0f, m.c.c[3].w = 42.0f;
  vcapture();
  OK(koiv_draw(vkvs_big, vkfs_big, koiv_draw_config(.color = {{rt.view}}, .vertex_count = 3), (m, 0.0f),
               (m, koi_f32_4_make(1, 0, 0, 1))));
  OK(koiv_texture_read(&rt, 0, 0, img, 0));
  OK(koi_device_synchronize());
  char *out = vcapture_end();
  VPX(img, 5, 5, 255, 255, 0, 255);
  TEST_ASSERT_EQUAL_STRING("big 42\n", out);
  free(out);
  koiv_texture_destroy(&rt);
#endif
}

/* Stencil: one draw marks the left half, the next draws only where marked;
 * a blend constant scales the color. */
void test_vkgraphics_stencil_blend_constant(void) {
#ifdef KOI_VULKAN
  VK_ONLY();
  unsigned char img[W * H * 4];
  koiv_texture rt = vtarget(VK_FORMAT_R8G8B8A8_UNORM), st;
  koi_result cr = koiv_texture_create(koiv_texture_desc(.format = VK_FORMAT_D32_SFLOAT_S8_UINT, .width = W, .height = H),
                                      &st);
  koi_get_last_error();
  if (cr != KOI_SUCCESS) {
    koiv_texture_destroy(&rt);
    TEST_IGNORE_MESSAGE("no D32_SFLOAT_S8_UINT");
  }
  vclear(&rt, 0, 0, 0, 1);
  VkClearValue zero;
  memset(&zero, 0, sizeof zero);
  zero.depthStencil.depth = 1.0f;
  VkStencilOpState mark = {VK_STENCIL_OP_KEEP, VK_STENCIL_OP_REPLACE, VK_STENCIL_OP_KEEP, VK_COMPARE_OP_ALWAYS, 0xff,
                           0xff, 0};
  VkStencilOpState test = {VK_STENCIL_OP_KEEP, VK_STENCIL_OP_KEEP, VK_STENCIL_OP_KEEP, VK_COMPARE_OP_EQUAL, 0xff, 0, 0};
  VkRect2D left = {{0, 0}, {W / 2, H}};
  OK(koiv_draw(vkvs_full, vkfs_color,
               koiv_draw_config(.color = {{rt.view}},
                                .depth = {st.view, .load_op = VK_ATTACHMENT_LOAD_OP_CLEAR, .clear_value = zero,
                                          .stencil_load_op = VK_ATTACHMENT_LOAD_OP_CLEAR},
                                .stencil_test = 1, .stencil_front = mark, .stencil_back = mark, .stencil_reference = 1,
                                .scissor = left, .vertex_count = 3),
               (0.5f), (koi_f32_4_make(0, 0, 1, 1))));
  VkPipelineColorBlendAttachmentState scale = {VK_TRUE, VK_BLEND_FACTOR_CONSTANT_COLOR, VK_BLEND_FACTOR_ZERO,
                                               VK_BLEND_OP_ADD, VK_BLEND_FACTOR_ONE, VK_BLEND_FACTOR_ZERO,
                                               VK_BLEND_OP_ADD, 0xf};
  OK(koiv_draw(vkvs_full, vkfs_color,
               koiv_draw_config(.color = {{rt.view, .blend = &scale}}, .depth = {st.view, .compare = VK_COMPARE_OP_ALWAYS},
                                .stencil_test = 1, .stencil_front = test, .stencil_back = test, .stencil_reference = 1,
                                .blend_constant = {0.5f, 0.25f, 1.0f, 1.0f}, .vertex_count = 3),
               (0.5f), (koi_f32_4_make(1, 1, 1, 1))));
  OK(koiv_texture_read(&rt, 0, 0, img, 0));
  VPX(img, 3, 8, 128, 64, 255, 255);
  VPX(img, 12, 8, 0, 0, 0, 255);
  /* stencil needs a stencil aspect */
  koiv_texture dt;
  OK(koiv_texture_create(koiv_texture_desc(.format = VK_FORMAT_D32_SFLOAT, .width = W, .height = H), &dt));
  TEST_ASSERT_EQUAL_INT(KOI_ERROR_INVALID_VALUE,
                        koiv_draw(vkvs_full, vkfs_color,
                                  koiv_draw_config(.color = {{rt.view}}, .depth = {dt.view}, .stencil_test = 1,
                                                   .vertex_count = 3),
                                  (0.5f), (koi_f32_4_make(1, 1, 1, 1))));
  koi_get_last_error();
  koiv_texture_destroy(&dt);
  koiv_texture_destroy(&st);
  koiv_texture_destroy(&rt);
#endif
}

/* Indirect draws, plain and indexed. */
void test_vkgraphics_indirect(void) {
#ifdef KOI_VULKAN
  VK_ONLY();
  unsigned char img[W * H * 4];
  koiv_texture rt = vtarget(VK_FORMAT_R8G8B8A8_UNORM);
  VkDrawIndirectCommand cmd = {3, 1, 0, 0};
  VkDrawIndexedIndirectCommand icmd = {3, 1, 0, 0, 0};
  uint16_t idx[3] = {0, 1, 2};
  koi_dptr(VkDrawIndirectCommand) dc;
  koi_dptr(VkDrawIndexedIndirectCommand) dic;
  koi_dptr(uint16_t) dx;
  OK(koi_malloc(&dc, sizeof cmd));
  OK(koi_malloc(&dic, sizeof icmd));
  OK(koi_malloc(&dx, sizeof idx));
  OK(koi_memcpy(dc, &cmd, sizeof cmd));
  OK(koi_memcpy(dic, &icmd, sizeof icmd));
  OK(koi_memcpy(dx, idx, sizeof idx));
  vclear(&rt, 0, 0, 0, 1);
  VkRect2D left = {{0, 0}, {W / 2, H}}, right = {{W / 2, 0}, {W / 2, H}};
  OK(koiv_draw(vkvs_full, vkfs_color, koiv_draw_config(.color = {{rt.view}}, .scissor = left, .indirect = dc), (0.0f),
               (koi_f32_4_make(0, 1, 0, 1))));
  OK(koiv_draw(vkvs_full, vkfs_color,
               koiv_draw_config(.color = {{rt.view}}, .scissor = right, .indices = dx, .indirect = dic), (0.0f),
               (koi_f32_4_make(1, 0, 0, 1))));
  OK(koiv_texture_read(&rt, 0, 0, img, 0));
  VPX(img, 3, 8, 0, 255, 0, 255);
  VPX(img, 12, 8, 255, 0, 0, 255);
  /* records past the allocation */
  TEST_ASSERT_EQUAL_INT(KOI_ERROR_INVALID_VALUE,
                        koiv_draw(vkvs_full, vkfs_color, koiv_draw_config(.color = {{rt.view}}, .indirect = dc,
                                                                          .draw_count = 2),
                                  (0.0f), (koi_f32_4_make(0, 1, 0, 1))));
  koi_get_last_error();
  OK(koi_free(dc));
  OK(koi_free(dic));
  OK(koi_free(dx));
  koiv_texture_destroy(&rt);
#endif
}

/* Raw attachments: a clear load op, explicit format and extent, and a view
 * Koi doesn't know, which needs them. */
void test_vkgraphics_attachments(void) {
#ifdef KOI_VULKAN
  VK_ONLY();
  unsigned char img[W * H * 4];
  koiv_texture rt = vtarget(VK_FORMAT_R8G8B8A8_UNORM);
  VkClearValue blue;
  memset(&blue, 0, sizeof blue);
  blue.color.float32[2] = blue.color.float32[3] = 1.0f;
  /* clear to blue, then draw the left half */
  VkRect2D left = {{0, 0}, {W / 2, H}};
  OK(koiv_draw(vkvs_full, vkfs_color,
               koiv_draw_config(.color = {{rt.view, VK_FORMAT_R8G8B8A8_UNORM, VK_SAMPLE_COUNT_1_BIT,
                                           VK_IMAGE_LAYOUT_GENERAL, VK_ATTACHMENT_LOAD_OP_CLEAR,
                                           VK_ATTACHMENT_STORE_OP_STORE, blue}},
                                .extent = {W, H}, .scissor = left, .vertex_count = 3),
               (0.0f), (koi_f32_4_make(1, 1, 0, 1))));
  OK(koiv_texture_read(&rt, 0, 0, img, 0));
  VPX(img, 2, 5, 255, 255, 0, 255);
  VPX(img, 13, 5, 0, 0, 255, 255);
  /* a view Koi doesn't know needs its format */
  koi_result r = koiv_draw(vkvs_full, vkfs_color,
                           koiv_draw_config(.color = {{(VkImageView)(uintptr_t)0x1234}}, .vertex_count = 3), (0.0f),
                           (koi_f32_4_make(1, 1, 0, 1)));
  TEST_ASSERT_EQUAL_INT(KOI_ERROR_INVALID_VALUE, r);
  koi_get_last_error();
  koiv_texture_destroy(&rt);
#endif
}

/* The program's command buffer: Koi records a clear, a launch and a draw
 * into the program's own rendering, which the program submits. */
void test_vkgraphics_command_buffer(void) {
#ifdef KOI_VULKAN
  VK_ONLY();
  void *lib = koitest_vulkan_loader();
  TEST_ASSERT_NOT_NULL(lib);
#define VKF(name)                                    \
  PFN_##name name = (PFN_##name)dlsym(lib, #name); \
  TEST_ASSERT_NOT_NULL(name)
  VKF(vkCreateCommandPool);
  VKF(vkDestroyCommandPool);
  VKF(vkAllocateCommandBuffers);
  VKF(vkBeginCommandBuffer);
  VKF(vkEndCommandBuffer);
  VKF(vkCmdBeginRendering);
  VKF(vkCmdEndRendering);
  VKF(vkCmdPipelineBarrier);
  VKF(vkCreateFence);
  VKF(vkWaitForFences);
  VKF(vkDestroyFence);
#undef VKF
  VkDevice dev = koiv_context_get_device(koi_get_context());
  uint32_t family;
  OK(koiv_context_get_queue(koi_get_context(), NULL, &family));
  VkCommandPoolCreateInfo pi = {VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, NULL, 0, family};
  VkCommandPool pool;
  TEST_ASSERT_EQUAL_INT(VK_SUCCESS, vkCreateCommandPool(dev, &pi, NULL, &pool));
  VkCommandBufferAllocateInfo ai = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, NULL, pool,
                                    VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
  VkCommandBuffer cb;
  TEST_ASSERT_EQUAL_INT(VK_SUCCESS, vkAllocateCommandBuffers(dev, &ai, &cb));
  VkCommandBufferBeginInfo bi = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
  TEST_ASSERT_EQUAL_INT(VK_SUCCESS, vkBeginCommandBuffer(cb, &bi));

  koiv_texture rt = vtarget(VK_FORMAT_R8G8B8A8_UNORM);
  unsigned mark = 0;
  koi_dptr(unsigned) d;
  OK(koi_malloc(&d, sizeof mark));
  OK(koiv_set_command_buffer(cb));
  vclear(&rt, 0, 0, 0, 1);
  OK(koiv_launch(vk_mark, koi_dim3_make(1, 1, 1), d));
  /* calls that wait for finished work are refused while it is current */
  TEST_ASSERT_EQUAL_INT(KOI_ERROR_INVALID_VALUE, koi_memcpy(&mark, d, sizeof mark));
  koi_get_last_error();
  /* the program's rendering; Koi draws the right half into it */
  VkMemoryBarrier mb = {VK_STRUCTURE_TYPE_MEMORY_BARRIER, NULL, VK_ACCESS_MEMORY_WRITE_BIT,
                        VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT};
  vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 1, &mb, 0, NULL, 0,
                       NULL);
  VkRenderingAttachmentInfo ca = {VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
  ca.imageView = rt.view;
  ca.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
  ca.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
  ca.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
  VkRenderingInfo ri = {VK_STRUCTURE_TYPE_RENDERING_INFO};
  ri.renderArea.extent.width = W;
  ri.renderArea.extent.height = H;
  ri.layerCount = 1;
  ri.colorAttachmentCount = 1;
  ri.pColorAttachments = &ca;
  vkCmdBeginRendering(cb, &ri);
  OK(koiv_set_rendering(&(koiv_render_targets){.color = {VK_FORMAT_R8G8B8A8_UNORM}, .extent = {W, H}}));
  VkRect2D right = {{W / 2, 0}, {W / 2, H}};
  OK(koiv_draw(vkvs_full, vkfs_color, koiv_draw_config(.scissor = right, .vertex_count = 3), (0.0f),
               (koi_f32_4_make(1, 0, 1, 1))));
  OK(koiv_set_rendering(NULL));
  vkCmdEndRendering(cb);
  OK(koiv_set_command_buffer(NULL));
  TEST_ASSERT_EQUAL_INT(VK_SUCCESS, vkEndCommandBuffer(cb));

  VkFenceCreateInfo fi = {VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
  VkFence fence;
  TEST_ASSERT_EQUAL_INT(VK_SUCCESS, vkCreateFence(dev, &fi, NULL, &fence));
  VkSubmitInfo si = {VK_STRUCTURE_TYPE_SUBMIT_INFO, NULL, 0, NULL, NULL, 1, &cb, 0, NULL};
  OK(koiv_queue_submit(1, &si, fence));
  TEST_ASSERT_EQUAL_INT(VK_SUCCESS, vkWaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX));
  vkDestroyFence(dev, fence, NULL);

  unsigned char img[W * H * 4];
  OK(koiv_texture_read(&rt, 0, 0, img, 0));
  VPX(img, 2, 5, 0, 0, 0, 255);
  VPX(img, 13, 5, 255, 0, 255, 255);
  OK(koi_memcpy(&mark, d, sizeof mark));
  TEST_ASSERT_EQUAL_UINT(77, mark);
  OK(koi_free(d));
  koiv_texture_destroy(&rt);
  vkDestroyCommandPool(dev, pool, NULL);
  dlclose(lib);
#endif
}

/* A geometry shader turning points into squares. */
void test_vkgraphics_geometry(void) {
#ifdef KOI_VULKAN
  VK_ONLY();
  unsigned char img[W * H * 4];
  koiv_texture rt = vtarget(VK_FORMAT_R8G8B8A8_UNORM);
  vclear(&rt, 0, 0, 0, 1);
  koi_f32_2 pts[2] = {{-0.5f, 0.5f}, {0.5f, -0.5f}};
  float half = 0.25f;
  koi_dptr(koi_f32_2) d;
  koi_dptr(float) dh;
  OK(koi_malloc(&d, sizeof pts));
  OK(koi_malloc(&dh, sizeof half));
  OK(koi_memcpy(d, pts, sizeof pts));
  OK(koi_memcpy(dh, &half, sizeof half));
  koi_result r = koiv_draw_geometry(vkvs_pt, vkgs_square, VgGs, vkfs_gs,
                                    koiv_draw_config(.color = {{rt.view}}, .vertex_count = 2,
                                                     .topology = KOIV_TOPOLOGY_POINT_LIST),
                                    (d), (dh, koi_f32_4_make(1, 0, 0, 1)), ());
  if (r == KOI_ERROR_UNSUPPORTED && strstr(koi_get_error_string(), "no geometryShader")) { /* (MoltenVK: none in Metal) */
    OK(koi_free(d));
    OK(koi_free(dh));
    koiv_texture_destroy(&rt);
    TEST_IGNORE_MESSAGE("the Vulkan device has no geometryShader feature");
  }
  OK(r);
  OK(koiv_texture_read(&rt, 0, 0, img, 0));
  VPX(img, 4, 4, 255, 0, 0, 255);   /* the first point's square, top left */
  VPX(img, 12, 12, 0, 255, 0, 255); /* the second's, bottom right */
  VPX(img, 8, 8, 0, 0, 0, 255);
  VPX(img, 0, 0, 0, 0, 0, 255);
  OK(koi_free(d));
  OK(koi_free(dh));
  koiv_texture_destroy(&rt);
#endif
}

/* A hook in a geometry shader reads its buffer slot; storing there is
 * KOI_ERROR_UNSUPPORTED (Vulkan's vertexPipelineStoresAndAtomics). */
void test_vkgraphics_geometry_hook(void) {
#ifdef KOI_VULKAN
  VK_ONLY();
  unsigned char img[W * H * 4];
  koiv_texture rt = vtarget(VK_FORMAT_R8G8B8A8_UNORM);
  vclear(&rt, 0, 0, 0, 1);
  koi_f32_2 pts[2] = {{-0.5f, 0.5f}, {0.5f, -0.5f}};
  float half = 0.25f, scale = 2.0f;
  koi_dptr(koi_f32_2) d;
  koi_dptr(float) dh, ds;
  OK(koi_malloc(&d, sizeof pts));
  OK(koi_malloc(&dh, sizeof half));
  OK(koi_malloc(&ds, sizeof scale));
  OK(koi_memcpy(d, pts, sizeof pts));
  OK(koi_memcpy(dh, &half, sizeof half));
  OK(koi_memcpy(ds, &scale, sizeof scale));
  koi_hook *h, *st;
  OK(koi_hook_create(vk_hook_half, "float vk_hook_half(float h) { return h * koi_hook_load(scale, 0); }", &h, NULL));
  OK(koi_hook_create(vk_hook_half, "float vk_hook_half(float h) { koi_hook_store(scale, 0, h); return h; }", &st, NULL));
  OK(koi_hook_set_buffer(h, "scale", ds, sizeof scale));
  OK(koi_hook_set_buffer(st, "scale", ds, sizeof scale));
  OK(koi_hook_bind(vk_hook_half, h));
  koi_result r = koiv_draw_geometry(vkvs_pt, vkgs_hooked, VgGs, vkfs_gs,
                                    koiv_draw_config(.color = {{rt.view}}, .vertex_count = 2,
                                                     .topology = KOIV_TOPOLOGY_POINT_LIST),
                                    (d), (dh, koi_f32_4_make(1, 0, 0, 1)), ());
  if (r == KOI_ERROR_UNSUPPORTED && strstr(koi_get_error_string(), "no geometryShader")) { /* (MoltenVK) */
    OK(koi_hook_bind(vk_hook_half, NULL));
    koi_hook_destroy(h);
    koi_hook_destroy(st);
    OK(koi_free(d));
    OK(koi_free(dh));
    OK(koi_free(ds));
    koiv_texture_destroy(&rt);
    TEST_IGNORE_MESSAGE("the Vulkan device has no geometryShader feature");
  }
  OK(r);
  OK(koiv_texture_read(&rt, 0, 0, img, 0));
  VPX(img, 1, 1, 255, 0, 0, 255);   /* (half 0.5: the first square reaches the corner) */
  VPX(img, 14, 14, 0, 255, 0, 255);
  OK(koi_hook_bind(vk_hook_half, st));
  r = koiv_draw_geometry(vkvs_pt, vkgs_hooked, VgGs, vkfs_gs,
                         koiv_draw_config(.color = {{rt.view}}, .vertex_count = 2, .topology = KOIV_TOPOLOGY_POINT_LIST),
                         (d), (dh, koi_f32_4_make(1, 0, 0, 1)), ());
  EXPECT(KOI_ERROR_UNSUPPORTED, r);
  CHECK(strstr(koi_get_error_string(), "geometry shader") != NULL);
  OK(koi_hook_bind(vk_hook_half, NULL));
  koi_hook_destroy(h);
  koi_hook_destroy(st);
  OK(koi_free(d));
  OK(koi_free(dh));
  OK(koi_free(ds));
  koiv_texture_destroy(&rt);
#endif
}

/* Tessellation of a full-screen triangle; then with a geometry shader
 * after it. */
void test_vkgraphics_tessellation(void) {
#ifdef KOI_VULKAN
  VK_ONLY();
  unsigned char img[W * H * 4];
  koiv_texture rt = vtarget(VK_FORMAT_R8G8B8A8_UNORM);
  vclear(&rt, 0, 0, 1, 1);
  OK(koiv_draw_tess(vkvs_full, vktcs, vktes, vkfs_uv, koiv_draw_config(.color = {{rt.view}}, .vertex_count = 3),
                    (0.0f), (4.0f), (0.0f), ()));
  OK(koiv_texture_read(&rt, 0, 0, img, 0));
  /* uv runs 0 to 1 across the target; the color is half of it */
  VPX(img, 12, 2, (int)(12.5f / W * 0.5f * 255 + 0.5f), (int)(2.5f / H * 0.5f * 255 + 0.5f), 0, 255);
  VPX(img, 2, 12, (int)(2.5f / W * 0.5f * 255 + 0.5f), (int)(12.5f / H * 0.5f * 255 + 0.5f), 0, 255);
  /* a tessellation level of 0 culls the patch */
  vclear(&rt, 0, 0, 1, 1);
  OK(koiv_draw_tess(vkvs_full, vktcs, vktes, vkfs_uv, koiv_draw_config(.color = {{rt.view}}, .vertex_count = 3),
                    (0.0f), (0.0f), (0.0f), ()));
  OK(koiv_texture_read(&rt, 0, 0, img, 0));
  VPX(img, 8, 8, 0, 0, 255, 255);
  vclear(&rt, 0, 0, 0, 1);
  koi_result r = koiv_draw_tess_geometry(vkvs_full, vktcs, vktes, vkgs_pass, VgVaryings, vkfs_color,
                                         koiv_draw_config(.color = {{rt.view}}, .vertex_count = 3), (0.0f), (3.0f),
                                         (0.0f), (), (koi_f32_4_make(1, 1, 0, 1)));
  if (r == KOI_ERROR_UNSUPPORTED && strstr(koi_get_error_string(), "no geometryShader")) { /* (MoltenVK) */
    koiv_texture_destroy(&rt);
    return;
  }
  OK(r);
  OK(koiv_texture_read(&rt, 0, 0, img, 0));
  VPX(img, 3, 3, 255, 255, 0, 255);
  VPX(img, 12, 12, 255, 255, 0, 255);
  koiv_texture_destroy(&rt);
#endif
}

/* Mesh shading: two mesh workgroups draw the top half; two task workgroups,
 * each launching one mesh workgroup with its payload, the bottom half. */
void test_vkgraphics_mesh(void) {
#ifdef KOI_VULKAN
  VK_ONLY();
  unsigned char img[W * H * 4];
  koiv_texture rt = vtarget(VK_FORMAT_R8G8B8A8_UNORM);
  vclear(&rt, 0, 0, 0, 1);
  koi_f32_4 colors[2] = {{1, 0, 1, 1}, {0, 1, 1, 1}};
  koi_dptr(koi_f32_4) dc;
  OK(koi_malloc(&dc, sizeof colors));
  OK(koi_memcpy(dc, colors, sizeof colors));
  koi_result r = koiv_draw_mesh(vkms_quad, VgMesh, vkfs_mesh, ((koi_dim3){2, 1, 1}),
                                koiv_draw_config(.color = {{rt.view}}), (dc), ());
  if (r == KOI_ERROR_UNSUPPORTED) {
    koi_get_last_error();
    OK(koi_free(dc));
    koiv_texture_destroy(&rt);
    TEST_IGNORE_MESSAGE("no mesh shaders");
  }
  OK(r);
  OK(koiv_draw_mesh_tasks(vkts, vkms_payload, VgMesh, vkfs_mesh, ((koi_dim3){2, 1, 1}),
                          koiv_draw_config(.color = {{rt.view, .load_op = VK_ATTACHMENT_LOAD_OP_LOAD}}), (0.5f), (),
                          ()));
  OK(koiv_texture_read(&rt, 0, 0, img, 0));
  VPX(img, 4, 4, 255, 0, 255, 255);
  VPX(img, 12, 4, 0, 255, 255, 255);
  VPX(img, 4, 12, 128, 0, 0, 255);
  VPX(img, 12, 12, 0, 128, 0, 255);
  /* indirect: the grids come from device memory, one draw per record */
  uint32_t recs[3][3] = {{2, 1, 1}, {0, 1, 1}, {1, 1, 1}};
  koi_dptr(uint32_t) dr;
  OK(koi_malloc(&dr, sizeof recs));
  OK(koi_memcpy(dr, recs, sizeof recs));
  vclear(&rt, 0, 0, 0, 1);
  OK(koiv_draw_mesh(vkms_quad, VgMesh, vkfs_mesh, ((koi_dim3){0, 0, 0}),
                    koiv_draw_config(.color = {{rt.view}}, .indirect = dr, .draw_count = 2), (dc), ()));
  OK(koiv_draw_mesh_tasks(vkts, vkms_payload, VgMesh, vkfs_mesh, ((koi_dim3){0, 0, 0}),
                          koiv_draw_config(.color = {{rt.view, .load_op = VK_ATTACHMENT_LOAD_OP_LOAD}},
                                           .indirect = dr + 6),
                          (0.5f), (), ()));
  OK(koiv_texture_read(&rt, 0, 0, img, 0));
  VPX(img, 4, 4, 255, 0, 255, 255);
  VPX(img, 12, 4, 0, 255, 255, 255);
  VPX(img, 4, 12, 128, 0, 0, 255);
  VPX(img, 12, 12, 0, 0, 0, 255);
  TEST_ASSERT_EQUAL(KOI_ERROR_INVALID_VALUE,
                    koiv_draw_mesh(vkms_quad, VgMesh, vkfs_mesh, ((koi_dim3){0, 0, 0}),
                                   koiv_draw_config(.color = {{rt.view}}, .indirect = dr + 6, .draw_count = 2), (dc),
                                   ()));
  koi_get_last_error();
  OK(koi_free(dr));
  OK(koi_free(dc));
  koiv_texture_destroy(&rt);
#endif
}
