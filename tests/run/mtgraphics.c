/* The Metal API's graphics (M24), both layers: koim_draw into textures
 * (raw id<MTLTexture> attachments, and koim_texture ones), read back and
 * checked. Covers generic shaders and __koim_ shaders with koim_ resource
 * types, vertex pulling and hardware attributes (instancing, indices),
 * sampled and storage textures shared with kernels, depth, blending,
 * stencil, several targets, integer targets, load and clear actions,
 * indirect draws, printf from shaders, inline MSL, and the program's own
 * command buffer and render encoder. Ignored unless the context is a Metal
 * one. */
#include "koitest.h"
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#if defined(KOI_METAL) && defined(__APPLE__)
#define MT_OBJC 1
#include <objc/message.h>
#include <objc/runtime.h>
#endif

#define W 16
#define H 16

/* Metal's enum values (C code can't include Metal's headers). */
enum {
  MT_RGBA8_UNORM = 70, MT_RGBA8_UINT = 73, MT_DEPTH32_FLOAT = 252, MT_DEPTH32_FLOAT_S8 = 260,
  MT_LOAD_CLEAR = 2, MT_COMPARE_EQUAL = 3, MT_COMPARE_ALWAYS = 7, MT_STENCIL_REPLACE = 3,
  MT_BLEND_ZERO = 0, MT_BLEND_ONE = 1, MT_BLEND_COLOR = 11
};

#ifdef KOI_METAL
static int mnear(int a, int b) { return a - b <= 2 && b - a <= 2; }
static void mexpect_px(const unsigned char *img, int x, int y, int r, int g, int b, int a, int line) {
  const unsigned char *p = img + (y * W + x) * 4;
  if (!mnear(p[0], r) || !mnear(p[1], g) || !mnear(p[2], b) || !mnear(p[3], a)) {
    char m[160];
    snprintf(m, sizeof m, "pixel (%d, %d) is (%d, %d, %d, %d), expected (%d, %d, %d, %d)", x, y, p[0], p[1], p[2], p[3],
             r, g, b, a);
    UNITY_TEST_FAIL(line, m);
  }
}
#define MPX(img, x, y, r, g, b, a) mexpect_px(img, x, y, r, g, b, a, __LINE__)
#endif

/* ------------------------------------------------------------- shaders */
typedef struct {
  koi_f32_4 pos __position__;
  koi_f32_2 uv;
} MgVaryings;

/* A triangle covering the whole target, at depth z; uv (0, 0) at the top
 * left. */
__vertex__ MgVaryings mtvs_full(float z) {
  unsigned i = koi_vertex_index;
  koi_f32_2 p = koi_f32_2_make((float)((i << 1) & 2u), (float)(i & 2u));
  MgVaryings o;
  o.pos = koi_f32_4_make(p.x * 2.0f - 1.0f, 1.0f - p.y * 2.0f, z, 1.0f);
  o.uv = p;
  return o;
}
__fragment__ koi_f32_4 mtfs_color(MgVaryings in, koi_f32_4 color) { return color; }

/* Vertex pulling from a buffer. */
__vertex__ koi_f32_4 mtvs_pull(const koi_f32_2 *pos) {
  koi_f32_2 p = pos[koi_vertex_index];
  return koi_f32_4_make(p.x, p.y, 0.0f, 1.0f);
}
__fragment__ koi_f32_4 mtfs_solid(koi_f32_4 pos, koi_f32_4 color) { return color; }

/* Hardware vertex attributes. */
typedef struct {
  koi_f32_2 pos;
  koi_vertex_field(unorm8x4) color;
} MgVertex;
typedef struct {
  koi_f32_2 offset;
  koi_unorm8x4 tint; /* packed: read as a u32, unpacked in the shader */
} MgInstance;
typedef struct {
  koi_f32_4 pos __position__;
  koi_f32_4 color;
  unsigned id __flat__;
} MgColored;

__vertex__ MgColored mtvs_attrs(__vertex__ const MgVertex *v, __instance__ const MgInstance *inst) {
  MgColored o;
  o.pos = koi_f32_4_make(v->pos.x + inst->offset.x, v->pos.y + inst->offset.y, 0.0f, 1.0f);
  koi_f32_4 t = koi_unorm8x4_unpack(inst->tint), c = koi_vertex_unpack(v->color);
  o.color = koi_f32_4_make(c.x * t.x, c.y * t.y, c.z * t.z, c.w * t.w);
  o.id = koi_instance_index;
  return o;
}
__fragment__ koi_f32_4 mtfs_colored(MgColored in) { return in.color; }
__fragment__ koi_u32_4 mtfs_id(MgColored in) { return koi_u32_4_make(in.id + 1u, 0u, 0u, 1u); }

/* Several targets and depth. */
typedef struct {
  koi_f32_4 a;
  koi_f32_4 b;
  float depth __frag_depth__;
} MgMrt;
__fragment__ MgMrt mtfs_mrt(MgVaryings in, float depth) {
  MgMrt o;
  o.a = koi_f32_4_make(1.0f, 0.0f, 0.0f, 1.0f);
  o.b = koi_f32_4_make(0.0f, in.uv.x < 0.5f ? 1.0f : 0.0f, 0.0f, 1.0f);
  o.depth = depth;
  return o;
}

/* A fragment shader writing a buffer (one word per pixel) and printing. */
__fragment__ void mtfs_count(MgVaryings in, unsigned *hits) {
  unsigned x = (unsigned)in.pos.x, y = (unsigned)in.pos.y;
  hits[y * W + x] += 1u;
  if (x == 3u && y == 5u) printf("fragment %u %u\n", x, y);
}

/* Sampling, through a helper function. */
__device__ koi_f32_4 mt_sample(koi_texture2d t, koi_sampler s, koi_f32_2 uv) { return koi_texture2d_sample(t, s, uv); }
__fragment__ koi_f32_4 mtfs_tex(MgVaryings in, koi_texture2d t, koi_sampler s) { return mt_sample(t, s, in.uv); }
/* Built-ins. */
__fragment__ koi_f32_4 mtfs_builtins(MgVaryings in) {
  float f = koi_front_facing ? 1.0f : 0.0f;
  return koi_f32_4_make(f, koi_frag_coord.x / (float)W, 0.0f, 1.0f);
}

/* Kernels on the same textures. */
__compute__ koi_workgroup_size(8, 8, 1) void mt_fill(__texture_format__(rgba8unorm) koi_storage_texture2d t) {
  unsigned x = koi_global_id.x, y = koi_global_id.y;
  koi_storage_texture2d_store(t, koi_i32_2_make((int)x, (int)y), koi_f32_4_make(x < 8u ? 1.0f : 0.0f, 0.0f,
                                                                                 y < 8u ? 1.0f : 0.0f, 1.0f));
}
__compute__ koi_workgroup_size(1, 1, 1) void mt_read_px(koi_texture2d t, koi_sampler s, float *out) {
  out[0] = koi_texture2d_load(t, koi_i32_2_make(2, 2), 0).x;
  out[1] = koi_texture2d_load(t, koi_i32_2_make(13, 13), 0).x;
  koi_u32_2 d = koi_texture2d_dimensions(t);
  out[2] = (float)d.x;
  out[3] = koi_texture2d_sample_level(t, s, koi_f32_2_make(0.1f, 0.5f), 0.0f).x;
  out[4] = koi_texture2d_gather(t, s, koi_f32_2_make(0.5f, 0.5f), 0).x;
  out[5] = (float)koi_texture2d_num_levels(t);
}

/* Arguments beyond 4 KiB go in a buffer; these are 192 bytes. */
typedef struct { koi_f32_4x4 a, b, c; } MgBig;
__vertex__ MgVaryings mtvs_big(MgBig m, float z) {
  unsigned i = koi_vertex_index;
  koi_f32_2 p = koi_f32_2_make((float)((i << 1) & 2u), (float)(i & 2u));
  MgVaryings o;
  o.pos = koi_f32_4_make(p.x * 2.0f - 1.0f + m.a.c[0].x, 1.0f - p.y * 2.0f, z, 1.0f); /* m.a.c[0].x is 0 */
  o.uv = p;
  return o;
}
__fragment__ koi_f32_4 mtfs_big(MgVaryings in, MgBig m, koi_f32_4 color) {
  if (koi_frag_coord.x < 1.0f && koi_frag_coord.y < 1.0f) printf("big %d\n", (int)m.c.c[3].w);
  return koi_f32_4_make(color.x, m.b.c[1].y, color.z, 1.0f);
}

#ifdef KOI_METAL
/* The same through the Metal API's own types, and inline MSL. */
__koim_fragment__ koi_f32_4 mtfs_tex_raw(MgVaryings in, koim_texture2d t, koim_sampler s) {
  return koi_texture2d_sample(t, s, in.uv);
}
__koim_compute__ koi_workgroup_size(8, 8, 1) void mt_fill_raw(__texture_format__(rgba8unorm) koim_storage_texture2d t) {
  unsigned x = koi_global_id.x, y = koi_global_id.y;
  koi_storage_texture2d_store(t, koi_i32_2_make((int)x, (int)y), koi_f32_4_make(0.0f, 1.0f, 0.0f, 1.0f));
}
__koim_compute__ koi_workgroup_size(1, 1, 1) void mt_mark(unsigned *p) { p[0] = 77u; }
__koim_device__ unsigned mt_twice(unsigned x) { return 2u * x; }
__koim_compute__ koi_workgroup_size(32, 1, 1) void mt_msl(unsigned *p, unsigned add) {
  unsigned i = koi_global_id.x, r = 0u;
  koim_msl("$r = popcount($i) + $mt_twice($add);\n"
           "$p[$i] = $r + simd_sum(1u) * 1000u;");
  (void)i, (void)r;
}
#endif

/* Mesh shading (feature set 2): each mesh workgroup writes a quad (4
 * vertices, 2 triangles), one vertex per thread, colored from a buffer;
 * with object shaders, each object workgroup fills a payload for one mesh
 * workgroup. A third mesh shader draws points. */
#ifdef KOI_METAL
typedef struct {
  koi_f32_4 pos __position__;
  koi_f32_4 color;
} MgMesh;
typedef struct {
  koi_f32_4 color;
  float x0;
} MgPayload;
__koim_mesh__ koi_workgroup_size(4, 1, 1) koim_mesh_output(4, 2) void mtms_quad(MgMesh *verts, koi_u32_3 *tris,
                                                                               const koi_f32_4 *colors) {
  unsigned i = koi_local_index, g = koi_workgroup_id.x;
  koim_set_mesh_outputs(4u, 2u);
  float x0 = g == 0u ? -1.0f : 0.0f;
  verts[i].pos = koi_f32_4_make(x0 + (float)(i & 1u), (i & 2u) ? 0.0f : 1.0f, 0.0f, 1.0f);
  verts[i].color = colors[g];
  if (i < 2u) tris[i] = i == 0u ? koi_u32_3_make(0u, 1u, 2u) : koi_u32_3_make(2u, 1u, 3u);
}
__koim_object__ koi_workgroup_size(1, 1, 1) void mtos(MgPayload *pl, float shade) {
  unsigned g = koi_workgroup_id.x;
  pl->color = koi_f32_4_make(g == 0u ? shade : 0.0f, g == 1u ? shade : 0.0f, 0.0f, 1.0f);
  pl->x0 = g == 0u ? -1.0f : 0.0f;
  koim_emit_mesh_tasks(1u, 1u, 1u);
}
__koim_mesh__ koi_workgroup_size(4, 1, 1) koim_mesh_output(4, 2) void mtms_payload(__koim_payload__ const MgPayload *pl,
                                                                                  MgMesh *verts, koi_u32_3 *tris) {
  unsigned i = koi_local_index;
  koim_set_mesh_outputs(4u, 2u);
  verts[i].pos = koi_f32_4_make(pl->x0 + (float)(i & 1u), (i & 2u) ? -1.0f : 0.0f, 0.0f, 1.0f);
  verts[i].color = pl->color;
  if (i < 2u) tris[i] = i == 0u ? koi_u32_3_make(0u, 1u, 2u) : koi_u32_3_make(2u, 1u, 3u);
}
/* One point per thread, at pixel centers (x, 1) for x in 0..3. */
__koim_mesh__ koi_workgroup_size(4, 1, 1) koim_mesh_output(4, 4) void mtms_points(MgMesh *verts, unsigned *pts) {
  unsigned i = koi_local_index;
  koim_set_mesh_outputs(4u, 4u);
  verts[i].pos = koi_f32_4_make(((float)i + 0.5f) / 8.0f - 1.0f, 1.0f - 1.5f / 8.0f, 0.0f, 1.0f);
  verts[i].color = koi_f32_4_make(1.0f, 1.0f, 0.0f, 1.0f);
  pts[i] = i;
}
__koim_fragment__ koi_f32_4 mtfs_mesh(MgMesh in) { return in.color; }

/* Tile memory: a fragment shader blending by reading its target, and a
 * tile shader over 16x16 tiles that reads the target, writes it back and
 * counts its tile's threads in workgroup memory. */
__koim_fragment__ koi_f32_4 mtfs_double(MgVaryings in) {
  koi_f32_4 c = koim_color_attachment_read(0);
  return koi_f32_4_make(c.x * 2.0f, c.y * 2.0f, c.z * 2.0f, 1.0f);
}
__koim_tile__ koi_workgroup_size(16, 16, 1) void mttile(float step) {
  __workgroup__ unsigned seen[256];
  seen[koi_local_index] = 1u;
  koi_workgroup_barrier();
  unsigned n = 0;
  for (unsigned i = 0; i < 256u; ++i) n += seen[i];
  koi_f32_4 c = koim_color_attachment_read(0);
  koim_color_attachment_write(0, koi_f32_4_make((float)koi_local_id.x * step, c.y, n == 256u ? 1.0f : 0.0f, 1.0f));
}
#endif

/* ------------------------------------------------------------- helpers */
#ifdef KOI_METAL
#define MT_ONLY()                                                         \
  do {                                                                    \
    if (!koitest_metal()) TEST_IGNORE_MESSAGE("koim_draw needs Metal");   \
  } while (0)

static koim_texture mtarget(unsigned long f) {
  koim_texture t;
  OK(koim_texture_create(koim_texture_desc(.format = f, .width = W, .height = H), &t));
  return t;
}
static void mclear(const koim_texture *t, double r, double g, double b, double a) {
  double c[4] = {r, g, b, a};
  OK(koim_texture_clear(t, c, 0.0, 0));
}

static void mupload_quad(koi_dptr(MgVertex) *dq, koi_dptr(MgInstance) *di, koi_dptr(uint16_t) *dx) {
  MgVertex q[4] = {{{-0.5f, 0.5f}, {{255, 255, 255, 255}}},
                   {{0.0f, 0.5f}, {{255, 255, 255, 255}}},
                   {{-0.5f, 0.0f}, {{255, 255, 255, 255}}},
                   {{0.0f, 0.0f}, {{255, 255, 255, 255}}}};
  MgInstance in[2] = {{{-0.5f, 0.5f}, koi_unorm8x4_pack(koi_f32_4_make(1, 0, 0, 1))},
                      {{1.0f, -1.0f}, koi_unorm8x4_pack(koi_f32_4_make(0, 1, 0, 1))}};
  uint16_t idx[6] = {0, 1, 2, 2, 1, 3};
  OK(koi_malloc(dq, sizeof q));
  OK(koi_malloc(di, sizeof in));
  OK(koi_malloc(dx, sizeof idx));
  OK(koi_memcpy(*dq, q, sizeof q));
  OK(koi_memcpy(*di, in, sizeof in));
  OK(koi_memcpy(*dx, idx, sizeof idx));
}

static char *mout_buf;
static size_t mout_len;
static FILE *mout_f;
static void mcapture(void) {
  mout_f = open_memstream(&mout_buf, &mout_len);
  koi__set_print_streams(mout_f, NULL);
}
static char *mcapture_end(void) {
  koi__set_print_streams(NULL, NULL);
  fclose(mout_f);
  return mout_buf;
}
#endif

/* --------------------------------------------------------------- tests */
void test_mtgraphics_clear_and_draw(void) {
#ifdef KOI_METAL
  MT_ONLY();
  unsigned char img[W * H * 4];
  koim_texture rt = mtarget(MT_RGBA8_UNORM);
  mclear(&rt, 0, 0, 0, 0);
  OK(koim_draw(mtvs_full, mtfs_color, koim_draw_config(.color = {{rt.texture}}, .vertex_count = 3), (0.0f),
               (koi_f32_4_make(1, 0.5f, 0, 1))));
  OK(koim_texture_read(&rt, 0, 0, img, 0));
  MPX(img, 0, 0, 255, 128, 0, 255);
  MPX(img, W - 1, H - 1, 255, 128, 0, 255);
  koim_texture_destroy(&rt);
#endif
}

/* A triangle over the top-left half from pulled vertices: y is up, as on
 * WebGPU. */
void test_mtgraphics_pull(void) {
#ifdef KOI_METAL
  MT_ONLY();
  unsigned char img[W * H * 4];
  koim_texture rt = mtarget(MT_RGBA8_UNORM);
  mclear(&rt, 0, 0, 0, 1);
  koi_f32_2 tri[3] = {{-1, 1}, {1, 1}, {-1, -1}};
  koi_dptr(koi_f32_2) d;
  OK(koi_malloc(&d, sizeof tri));
  OK(koi_memcpy(d, tri, sizeof tri));
  OK(koim_draw(mtvs_pull, mtfs_solid, koim_draw_config(.color = {{rt.texture}}, .vertex_count = 3), (d),
               (koi_f32_4_make(0, 0, 1, 1))));
  OK(koim_texture_read(&rt, 0, 0, img, 0));
  MPX(img, 0, 0, 0, 0, 255, 255);
  MPX(img, W - 1, H - 1, 0, 0, 0, 255);
  OK(koi_free(d));
  koim_texture_destroy(&rt);
#endif
}

/* Hardware attributes: an indexed quad, instanced twice with offsets and
 * tints; then the instance ids into an integer target. */
void test_mtgraphics_attributes(void) {
#ifdef KOI_METAL
  MT_ONLY();
  unsigned char img[W * H * 4];
  koi_dptr(MgVertex) dq;
  koi_dptr(MgInstance) di;
  koi_dptr(uint16_t) dx;
  mupload_quad(&dq, &di, &dx);
  koim_texture rt = mtarget(MT_RGBA8_UNORM);
  mclear(&rt, 0, 0, 0.2, 1);
  OK(koim_draw(mtvs_attrs, mtfs_colored,
               koim_draw_config(.color = {{rt.texture}}, .indices = dx, .index_count = 6, .instance_count = 2),
               (dq, di), ()));
  OK(koim_texture_read(&rt, 0, 0, img, 0));
  MPX(img, 0, 0, 255, 0, 0, 255);
  MPX(img, 3, 3, 255, 0, 0, 255);
  MPX(img, 13, 13, 0, 255, 0, 255);
  MPX(img, 8, 8, 0, 0, 51, 255);
  MPX(img, 13, 3, 0, 0, 51, 255);
  koim_texture_destroy(&rt);

  koim_texture ut = mtarget(MT_RGBA8_UINT);
  mclear(&ut, 0, 0, 0, 0);
  OK(koim_draw(mtvs_attrs, mtfs_id,
               koim_draw_config(.color = {{ut.texture}}, .indices = dx, .index_count = 6, .instance_count = 2),
               (dq, di), ()));
  OK(koim_texture_read(&ut, 0, 0, img, 0));
  MPX(img, 0, 0, 1, 0, 0, 1);
  MPX(img, 13, 13, 2, 0, 0, 1);
  MPX(img, 8, 8, 0, 0, 0, 0);
  koim_texture_destroy(&ut);
  OK(koi_free(dq));
  OK(koi_free(di));
  OK(koi_free(dx));
#endif
}

/* Depth: far red, near green, then a farther blue that fails the test;
 * then two targets with frag_depth; then a depth-only draw. */
void test_mtgraphics_depth_mrt(void) {
#ifdef KOI_METAL
  MT_ONLY();
  unsigned char img[W * H * 4];
  koim_texture rt = mtarget(MT_RGBA8_UNORM), rt2 = mtarget(MT_RGBA8_UNORM), dt = mtarget(MT_DEPTH32_FLOAT);
  mclear(&rt, 0, 0, 0, 1);
  OK(koim_texture_clear(&dt, NULL, 1.0, 0));
  OK(koim_draw(mtvs_full, mtfs_color, koim_draw_config(.color = {{rt.texture}}, .depth = {dt.texture}, .vertex_count = 3),
               (0.8f), (koi_f32_4_make(1, 0, 0, 1))));
  OK(koim_draw(mtvs_full, mtfs_color, koim_draw_config(.color = {{rt.texture}}, .depth = {dt.texture}, .vertex_count = 3),
               (0.2f), (koi_f32_4_make(0, 1, 0, 1))));
  OK(koim_draw(mtvs_full, mtfs_color, koim_draw_config(.color = {{rt.texture}}, .depth = {dt.texture}, .vertex_count = 3),
               (0.5f), (koi_f32_4_make(0, 0, 1, 1))));
  OK(koim_texture_read(&rt, 0, 0, img, 0));
  MPX(img, 5, 5, 0, 255, 0, 255);

  float depth[W * H];
  OK(koim_texture_clear(&dt, NULL, 1.0, 0));
  OK(koim_draw(mtvs_full, mtfs_mrt,
               koim_draw_config(.color = {{rt.texture}, {rt2.texture}}, .depth = {dt.texture}, .vertex_count = 3), (0.9f),
               (0.25f)));
  OK(koim_texture_read(&rt, 0, 0, img, 0));
  MPX(img, 5, 5, 255, 0, 0, 255);
  OK(koim_texture_read(&rt2, 0, 0, img, 0));
  MPX(img, 2, 5, 0, 255, 0, 255);
  MPX(img, 13, 5, 0, 0, 0, 255);
  OK(koim_texture_read(&dt, 0, 0, depth, 0));
  TEST_ASSERT_FLOAT_WITHIN(1e-4f, 0.25f, depth[5 * W + 5]);

  mclear(&rt, 0, 0, 0, 1);
  OK(koim_texture_clear(&dt, NULL, 1.0, 0));
  OK(koim_draw_depth_only(mtvs_full, koim_draw_config(.depth = {dt.texture}, .vertex_count = 3), (0.1f)));
  OK(koim_draw(mtvs_full, mtfs_color, koim_draw_config(.color = {{rt.texture}}, .depth = {dt.texture}, .vertex_count = 3),
               (0.15f), (koi_f32_4_make(1, 1, 1, 1))));
  OK(koim_texture_read(&rt, 0, 0, img, 0));
  MPX(img, 5, 5, 0, 0, 0, 255);
  OK(koim_texture_read(&dt, 0, 0, depth, 0));
  TEST_ASSERT_FLOAT_WITHIN(1e-4f, 0.1f, depth[5 * W + 5]);
  koim_texture_destroy(&rt);
  koim_texture_destroy(&rt2);
  koim_texture_destroy(&dt);
#endif
}

/* Blending: half-transparent white over red; additive. */
void test_mtgraphics_blend(void) {
#ifdef KOI_METAL
  MT_ONLY();
  unsigned char img[W * H * 4];
  koim_texture rt = mtarget(MT_RGBA8_UNORM);
  mclear(&rt, 1, 0, 0, 1);
  OK(koim_draw(mtvs_full, mtfs_color, koim_draw_config(.color = {{rt.texture, .blend = koim_blend_alpha}}, .vertex_count = 3),
               (0.0f), (koi_f32_4_make(1, 1, 1, 0.5f))));
  OK(koim_texture_read(&rt, 0, 0, img, 0));
  MPX(img, 4, 4, 255, 128, 128, 255);
  mclear(&rt, 0.25, 0, 0, 0);
  OK(koim_draw(mtvs_full, mtfs_color,
               koim_draw_config(.color = {{rt.texture, .blend = koim_blend_additive}}, .vertex_count = 3), (0.0f),
               (koi_f32_4_make(0.25f, 0.5f, 0, 1))));
  OK(koim_texture_read(&rt, 0, 0, img, 0));
  MPX(img, 4, 4, 128, 128, 0, 255);
  koim_texture_destroy(&rt);
#endif
}

/* A kernel fills a storage texture; a draw samples it into a target; a
 * kernel reads the target back. */
void test_mtgraphics_textures(void) {
#ifdef KOI_METAL
  MT_ONLY();
  unsigned char img[W * H * 4];
  koim_texture src = mtarget(MT_RGBA8_UNORM), rt = mtarget(MT_RGBA8_UNORM);
  koim_sampler s;
  OK(koim_sampler_create(NULL, &s));
  koi_texture *gsrc, *grt; /* generic kernel and shader: the Metal objects wrapped */
  koi_sampler gs;
  OK(koi_texture_from_koim(&src, &gsrc));
  OK(koi_texture_from_koim(&rt, &grt));
  OK(koi_sampler_from_koim(s, &gs));
  TEST_ASSERT_EQUAL_PTR(src.texture, koi_texture_get_koim(gsrc).texture);
  TEST_ASSERT_EQUAL_PTR(s, koi_sampler_get_koim(gs));
  TEST_ASSERT_EQUAL_INT(KOI_FORMAT_RGBA8_UNORM, koi_texture_get_desc(gsrc).format);
  OK(koi_launch(mt_fill, koi_dim3_make(2, 2, 1), gsrc));
  OK(koim_draw(mtvs_full, mtfs_tex, koim_draw_config(.color = {{rt.texture}}, .vertex_count = 3), (0.0f), (gsrc, gs)));
  OK(koim_texture_read(&rt, 0, 0, img, 0));
  MPX(img, 2, 2, 255, 0, 255, 255);
  MPX(img, 13, 2, 0, 0, 255, 255);
  MPX(img, 2, 13, 255, 0, 0, 255);
  MPX(img, 13, 13, 0, 0, 0, 255);

  /* host writes, a kernel loads and samples */
  unsigned char up[W * H * 4];
  for (int i = 0; i < W * H; ++i) up[i * 4] = (unsigned char)(i % W < 8 ? 255 : 0), up[i * 4 + 1] = 0,
                                  up[i * 4 + 2] = 0, up[i * 4 + 3] = 255;
  OK(koim_texture_write(&rt, 0, 0, up, 0));
  float out[6];
  koi_dptr(float) d;
  OK(koi_malloc(&d, sizeof out));
  OK(koi_launch(mt_read_px, koi_dim3_make(1, 1, 1), grt, gs, d));
  OK(koi_memcpy(out, d, sizeof out));
  TEST_ASSERT_FLOAT_WITHIN(1e-3f, 1.0f, out[0]);
  TEST_ASSERT_FLOAT_WITHIN(1e-3f, 0.0f, out[1]);
  TEST_ASSERT_FLOAT_WITHIN(1e-3f, 16.0f, out[2]);
  TEST_ASSERT_FLOAT_WITHIN(1e-3f, 1.0f, out[3]);
  TEST_ASSERT_FLOAT_WITHIN(1e-3f, 1.0f, out[4]);
  TEST_ASSERT_FLOAT_WITHIN(1e-3f, 1.0f, out[5]);
  OK(koi_free(d));

  /* the Metal API's own types: an id<MTLTexture> and an id<MTLSamplerState> */
  OK(koim_launch(mt_fill_raw, koi_dim3_make(2, 2, 1), src.texture));
  OK(koim_draw(mtvs_full, mtfs_tex_raw, koim_draw_config(.color = {{rt.texture}}, .vertex_count = 3), (0.0f),
               (src.texture, s)));
  OK(koim_texture_read(&rt, 0, 0, img, 0));
  MPX(img, 2, 2, 0, 255, 0, 255);
  MPX(img, 13, 13, 0, 255, 0, 255);
  koi_texture_destroy(gsrc); /* the wrappers only */
  koi_texture_destroy(grt);
  koi_sampler_destroy(gs);
  koim_sampler_destroy(s);
  koim_texture_destroy(&src);
  koim_texture_destroy(&rt);
#endif
}

/* Built-ins, a fragment shader writing a buffer, printf from a shader. */
void test_mtgraphics_builtins_print(void) {
#ifdef KOI_METAL
  MT_ONLY();
  unsigned char img[W * H * 4];
  koim_texture rt = mtarget(MT_RGBA8_UNORM);
  mclear(&rt, 0, 0, 0, 0);
  OK(koim_draw(mtvs_full, mtfs_builtins, koim_draw_config(.color = {{rt.texture}}, .vertex_count = 3), (0.0f), ()));
  OK(koim_texture_read(&rt, 0, 0, img, 0));
  MPX(img, 0, 3, 0, 8, 0, 255); /* back-facing, as on WebGPU */
  MPX(img, 15, 3, 0, 248, 0, 255);

  static unsigned hits[W * H];
  koi_dptr(unsigned) d;
  OK(koi_malloc(&d, sizeof hits));
  OK(koi_memset(d, 0, sizeof hits));
  mcapture();
  OK(koim_draw(mtvs_full, mtfs_count, koim_draw_config(.color = {{rt.texture}}, .vertex_count = 3), (0.0f), (d)));
  OK(koi_memcpy(hits, d, sizeof hits));
  OK(koi_device_synchronize());
  char *out = mcapture_end();
  for (int i = 0; i < W * H; ++i) TEST_ASSERT_EQUAL_UINT(1, hits[i]);
  TEST_ASSERT_EQUAL_STRING("fragment 3 5\n", out);
  free(out);
  OK(koi_free(d));
  koim_texture_destroy(&rt);
#endif
}

/* Struct arguments in both stages. */
void test_mtgraphics_big_args(void) {
#ifdef KOI_METAL
  MT_ONLY();
  unsigned char img[W * H * 4];
  koim_texture rt = mtarget(MT_RGBA8_UNORM);
  MgBig m;
  memset(&m, 0, sizeof m);
  m.b.c[1].y = 1.0f, m.c.c[3].w = 42.0f;
  mcapture();
  OK(koim_draw(mtvs_big, mtfs_big, koim_draw_config(.color = {{rt.texture}}, .vertex_count = 3), (m, 0.0f),
               (m, koi_f32_4_make(1, 0, 0, 1))));
  OK(koim_texture_read(&rt, 0, 0, img, 0));
  OK(koi_device_synchronize());
  char *out = mcapture_end();
  MPX(img, 5, 5, 255, 255, 0, 255);
  TEST_ASSERT_EQUAL_STRING("big 42\n", out);
  free(out);
  koim_texture_destroy(&rt);
#endif
}

/* Stencil: one draw marks the left half, the next draws only where marked;
 * a blend constant scales the color. */
void test_mtgraphics_stencil_blend_constant(void) {
#ifdef KOI_METAL
  MT_ONLY();
  unsigned char img[W * H * 4];
  koim_texture rt = mtarget(MT_RGBA8_UNORM), st = mtarget(MT_DEPTH32_FLOAT_S8);
  mclear(&rt, 0, 0, 0, 1);
  koim_stencil mark = {MT_COMPARE_ALWAYS, 0, 0, MT_STENCIL_REPLACE, 0, 0};
  koim_stencil test = {MT_COMPARE_EQUAL, 0, 0, 0, 0, 0};
  koim_scissor left = {0, 0, W / 2, H};
  OK(koim_draw(mtvs_full, mtfs_color,
               koim_draw_config(.color = {{rt.texture}},
                                .depth = {st.texture, .load_action = MT_LOAD_CLEAR, .clear_depth = 1.0,
                                          .stencil_load_action = MT_LOAD_CLEAR},
                                .stencil_test = 1, .stencil_front = mark, .stencil_back = mark, .stencil_reference = 1,
                                .scissor = left, .vertex_count = 3),
               (0.5f), (koi_f32_4_make(0, 0, 1, 1))));
  koim_blend scale = {1, 0, 0, MT_BLEND_COLOR, MT_BLEND_ZERO, MT_BLEND_ONE, MT_BLEND_ZERO, 0};
  OK(koim_draw(mtvs_full, mtfs_color,
               koim_draw_config(.color = {{rt.texture, .blend = &scale}}, .depth = {st.texture, .compare = MT_COMPARE_ALWAYS},
                                .stencil_test = 1, .stencil_front = test, .stencil_back = test, .stencil_reference = 1,
                                .blend_constant = {0.5f, 0.25f, 1.0f, 1.0f}, .vertex_count = 3),
               (0.5f), (koi_f32_4_make(1, 1, 1, 1))));
  OK(koim_texture_read(&rt, 0, 0, img, 0));
  MPX(img, 3, 8, 128, 64, 255, 255);
  MPX(img, 12, 8, 0, 0, 0, 255);
  /* stencil needs a stencil aspect */
  koim_texture dt = mtarget(MT_DEPTH32_FLOAT);
  TEST_ASSERT_EQUAL_INT(KOI_ERROR_INVALID_VALUE,
                        koim_draw(mtvs_full, mtfs_color,
                                  koim_draw_config(.color = {{rt.texture}}, .depth = {dt.texture}, .stencil_test = 1,
                                                   .vertex_count = 3),
                                  (0.5f), (koi_f32_4_make(1, 1, 1, 1))));
  koi_get_last_error();
  koim_texture_destroy(&dt);
  koim_texture_destroy(&st);
  koim_texture_destroy(&rt);
#endif
}

/* Indirect draws, plain and indexed. */
void test_mtgraphics_indirect(void) {
#ifdef KOI_METAL
  MT_ONLY();
  unsigned char img[W * H * 4];
  koim_texture rt = mtarget(MT_RGBA8_UNORM);
  uint32_t cmd[4] = {3, 1, 0, 0}, icmd[5] = {3, 1, 0, 0, 0};
  uint16_t idx[3] = {0, 1, 2};
  koi_dptr(uint32_t) dc, dic;
  koi_dptr(uint16_t) dx;
  OK(koi_malloc(&dc, sizeof cmd));
  OK(koi_malloc(&dic, sizeof icmd));
  OK(koi_malloc(&dx, sizeof idx));
  OK(koi_memcpy(dc, cmd, sizeof cmd));
  OK(koi_memcpy(dic, icmd, sizeof icmd));
  OK(koi_memcpy(dx, idx, sizeof idx));
  mclear(&rt, 0, 0, 0, 1);
  koim_scissor left = {0, 0, W / 2, H}, right = {W / 2, 0, W / 2, H};
  OK(koim_draw(mtvs_full, mtfs_color, koim_draw_config(.color = {{rt.texture}}, .scissor = left, .indirect = dc), (0.0f),
               (koi_f32_4_make(0, 1, 0, 1))));
  OK(koim_draw(mtvs_full, mtfs_color,
               koim_draw_config(.color = {{rt.texture}}, .scissor = right, .indices = dx, .indirect = dic), (0.0f),
               (koi_f32_4_make(1, 0, 0, 1))));
  OK(koim_texture_read(&rt, 0, 0, img, 0));
  MPX(img, 3, 8, 0, 255, 0, 255);
  MPX(img, 12, 8, 255, 0, 0, 255);
  /* records past the allocation */
  TEST_ASSERT_EQUAL_INT(KOI_ERROR_INVALID_VALUE,
                        koim_draw(mtvs_full, mtfs_color, koim_draw_config(.color = {{rt.texture}}, .indirect = dc,
                                                                          .draw_count = 2),
                                  (0.0f), (koi_f32_4_make(0, 1, 0, 1))));
  koi_get_last_error();
  OK(koi_free(dc));
  OK(koi_free(dic));
  OK(koi_free(dx));
  koim_texture_destroy(&rt);
#endif
}

/* A clear load action, and a viewport. */
void test_mtgraphics_attachments(void) {
#ifdef KOI_METAL
  MT_ONLY();
  unsigned char img[W * H * 4];
  koim_texture rt = mtarget(MT_RGBA8_UNORM);
  koim_viewport left = {0, 0, W / 2, H, 0, 0};
  OK(koim_draw(mtvs_full, mtfs_color,
               koim_draw_config(.color = {{rt.texture, .load_action = MT_LOAD_CLEAR, .clear_color = {0, 0, 1, 1}}},
                                .viewport = left, .vertex_count = 3),
               (0.0f), (koi_f32_4_make(1, 1, 0, 1))));
  OK(koim_texture_read(&rt, 0, 0, img, 0));
  MPX(img, 2, 5, 255, 255, 0, 255);
  MPX(img, 13, 5, 0, 0, 255, 255);
  /* no targets and no render encoder of the program */
  TEST_ASSERT_EQUAL_INT(KOI_ERROR_INVALID_VALUE, koim_draw(mtvs_full, mtfs_color, koim_draw_config(.vertex_count = 3),
                                                           (0.0f), (koi_f32_4_make(1, 1, 0, 1))));
  koi_get_last_error();
  koim_texture_destroy(&rt);
#endif
}

/* Inline MSL in a kernel: Metal built-ins, a device function and memory. */
void test_mtgraphics_inline_msl(void) {
#ifdef KOI_METAL
  MT_ONLY();
  unsigned out[32];
  koi_dptr(unsigned) d;
  OK(koi_malloc(&d, sizeof out));
  OK(koim_launch(mt_msl, koi_dim3_make(1, 1, 1), d, 5u));
  OK(koi_memcpy(out, d, sizeof out));
  for (unsigned i = 0; i < 32; ++i) TEST_ASSERT_EQUAL_UINT((unsigned)__builtin_popcount(i) + 10u + 32000u, out[i]);
  OK(koi_free(d));
#endif
}

#ifdef MT_OBJC
/* Objective-C messages from C. */
typedef void *mt_id;
#define MSG(T, ...) ((T(*)(mt_id, SEL, ##__VA_ARGS__))objc_msgSend)
static mt_id mt_send(mt_id o, const char *sel) { return MSG(mt_id)(o, sel_registerName(sel)); }
static mt_id mt_at(mt_id o, const char *sel, unsigned long i) {
  return MSG(mt_id, unsigned long)(o, sel_registerName(sel), i);
}
#endif

/* The program's command buffer: Koi records a clear, a launch and a draw
 * into the program's own render encoder, which the program commits. */
void test_mtgraphics_command_buffer(void) {
#ifdef MT_OBJC
  MT_ONLY();
  mt_id queue = koim_context_get_queue(koi_get_context());
  mt_id cb = mt_send(queue, "commandBuffer");
  TEST_ASSERT_NOT_NULL(cb);
  koim_texture rt = mtarget(MT_RGBA8_UNORM);
  unsigned mark = 0;
  koi_dptr(unsigned) d;
  OK(koi_malloc(&d, sizeof mark));
  OK(koim_set_command_buffer(cb));
  mclear(&rt, 0, 0, 0, 1);
  OK(koim_launch(mt_mark, koi_dim3_make(1, 1, 1), d));
  /* calls that wait for finished work are refused while it is current */
  TEST_ASSERT_EQUAL_INT(KOI_ERROR_INVALID_VALUE, koi_memcpy(&mark, d, sizeof mark));
  koi_get_last_error();
  /* the program's render pass; Koi draws the right half into it */
  mt_id rpd = mt_send((mt_id)objc_getClass("MTLRenderPassDescriptor"), "renderPassDescriptor");
  mt_id ca = mt_at(mt_send(rpd, "colorAttachments"), "objectAtIndexedSubscript:", 0);
  MSG(void, mt_id)(ca, sel_registerName("setTexture:"), rt.texture);
  MSG(void, unsigned long)(ca, sel_registerName("setLoadAction:"), 1 /* load */);
  MSG(void, unsigned long)(ca, sel_registerName("setStoreAction:"), 1 /* store */);
  mt_id enc = MSG(mt_id, mt_id)(cb, sel_registerName("renderCommandEncoderWithDescriptor:"), rpd);
  TEST_ASSERT_NOT_NULL(enc);
  OK(koim_set_render_encoder(enc, &(koim_render_targets){.color = {MT_RGBA8_UNORM}}));
  koim_scissor right = {W / 2, 0, W / 2, H};
  OK(koim_draw(mtvs_full, mtfs_color, koim_draw_config(.scissor = right, .vertex_count = 3), (0.0f),
               (koi_f32_4_make(1, 0, 1, 1))));
  OK(koim_set_render_encoder(NULL, NULL));
  mt_send(enc, "endEncoding");
  OK(koim_set_command_buffer(NULL));
  mt_send(cb, "commit");
  mt_send(cb, "waitUntilCompleted");

  unsigned char img[W * H * 4];
  OK(koim_texture_read(&rt, 0, 0, img, 0));
  MPX(img, 2, 5, 0, 0, 0, 255);
  MPX(img, 13, 5, 255, 0, 255, 255);
  OK(koi_memcpy(&mark, d, sizeof mark));
  TEST_ASSERT_EQUAL_UINT(77, mark);
  OK(koi_free(d));
  koim_texture_destroy(&rt);
#endif
}

/* Mesh shading: two mesh workgroups draw the top half; two object
 * workgroups, each launching one mesh workgroup with its payload, the
 * bottom half; then four points on row 1. */
void test_mtgraphics_mesh(void) {
#ifdef KOI_METAL
  MT_ONLY();
  unsigned char img[W * H * 4];
  koim_texture rt = mtarget(MT_RGBA8_UNORM);
  mclear(&rt, 0, 0, 0, 1);
  koi_f32_4 colors[2] = {{1, 0, 1, 1}, {0, 1, 1, 1}};
  koi_dptr(koi_f32_4) dc;
  OK(koi_malloc(&dc, sizeof colors));
  OK(koi_memcpy(dc, colors, sizeof colors));
  OK(koim_draw_mesh(mtms_quad, MgMesh, mtfs_mesh, ((koi_dim3){2, 1, 1}), koim_draw_config(.color = {{rt.texture}}),
                    (dc), ()));
  OK(koim_draw_mesh_objects(mtos, mtms_payload, MgMesh, mtfs_mesh, ((koi_dim3){2, 1, 1}),
                            koim_draw_config(.color = {{rt.texture}}), (0.5f), (), ()));
  OK(koim_texture_read(&rt, 0, 0, img, 0));
  MPX(img, 4, 4, 255, 0, 255, 255);
  MPX(img, 12, 4, 0, 255, 255, 255);
  MPX(img, 4, 12, 128, 0, 0, 255);
  MPX(img, 12, 12, 0, 128, 0, 255);
  /* indirect: the grids come from device memory, one draw per record */
  uint32_t recs[3][3] = {{2, 1, 1}, {0, 1, 1}, {1, 1, 1}};
  koi_dptr(uint32_t) dr;
  OK(koi_malloc(&dr, sizeof recs));
  OK(koi_memcpy(dr, recs, sizeof recs));
  mclear(&rt, 0, 0, 0, 1);
  OK(koim_draw_mesh(mtms_quad, MgMesh, mtfs_mesh, ((koi_dim3){0, 0, 0}),
                    koim_draw_config(.color = {{rt.texture}}, .indirect = dr, .draw_count = 2), (dc), ()));
  OK(koim_draw_mesh_objects(mtos, mtms_payload, MgMesh, mtfs_mesh, ((koi_dim3){0, 0, 0}),
                            koim_draw_config(.color = {{rt.texture}}, .indirect = dr + 6), (0.5f), (), ()));
  OK(koim_texture_read(&rt, 0, 0, img, 0));
  MPX(img, 4, 4, 255, 0, 255, 255);
  MPX(img, 12, 4, 0, 255, 255, 255);
  MPX(img, 4, 12, 128, 0, 0, 255);
  MPX(img, 12, 12, 0, 0, 0, 255);
  TEST_ASSERT_EQUAL(KOI_ERROR_INVALID_VALUE,
                    koim_draw_mesh(mtms_quad, MgMesh, mtfs_mesh, ((koi_dim3){0, 0, 0}),
                                   koim_draw_config(.color = {{rt.texture}}, .indirect = dr + 6, .draw_count = 2),
                                   (dc), ()));
  koi_get_last_error();
  OK(koi_free(dr));
  mclear(&rt, 0, 0, 0, 1);
  OK(koim_draw_mesh(mtms_points, MgMesh, mtfs_mesh, ((koi_dim3){1, 1, 1}), koim_draw_config(.color = {{rt.texture}}),
                    (), ()));
  OK(koim_texture_read(&rt, 0, 0, img, 0));
  for (int x = 0; x < 4; ++x) MPX(img, x, 1, 255, 255, 0, 255);
  MPX(img, 4, 1, 0, 0, 0, 255);
  MPX(img, 0, 0, 0, 0, 0, 255);
  MPX(img, 0, 2, 0, 0, 0, 255);
  OK(koi_free(dc));
  koim_texture_destroy(&rt);
#endif
}

void test_mtgraphics_tile_memory(void) {
#ifdef KOI_METAL
  MT_ONLY();
  unsigned char img[W * H * 4];
  koim_texture rt = mtarget(MT_RGBA8_UNORM);
  mclear(&rt, 64.0 / 255, 32.0 / 255, 0, 1);
  OK(koim_draw(mtvs_full, mtfs_double, koim_draw_config(.color = {{rt.texture}}, .vertex_count = 3), (0.0f), ()));
  OK(koim_texture_read(&rt, 0, 0, img, 0));
  MPX(img, 3, 3, 128, 64, 0, 255);
  OK(koim_dispatch_tile(mttile, koim_draw_config(.color = {{rt.texture}}), (16.0f / 255.0f)));
  OK(koim_texture_read(&rt, 0, 0, img, 0));
  for (int y = 0; y < H; y += 5)
    for (int x = 0; x < W; ++x) MPX(img, x, y, x * 16, 64, 255, 255);
  koim_texture_destroy(&rt);
#endif
}

/* Tile memory in the program's render pass: a blending draw and a tile
 * shader, without the target leaving tile memory between them. */
void test_mtgraphics_tile_memory_program_pass(void) {
#ifdef MT_OBJC
  MT_ONLY();
  mt_id queue = koim_context_get_queue(koi_get_context());
  mt_id cb = mt_send(queue, "commandBuffer");
  koim_texture rt = mtarget(MT_RGBA8_UNORM);
  mclear(&rt, 64.0 / 255, 32.0 / 255, 0, 1);
  OK(koim_set_command_buffer(cb));
  mt_id rpd = mt_send((mt_id)objc_getClass("MTLRenderPassDescriptor"), "renderPassDescriptor");
  mt_id ca = mt_at(mt_send(rpd, "colorAttachments"), "objectAtIndexedSubscript:", 0);
  MSG(void, mt_id)(ca, sel_registerName("setTexture:"), rt.texture);
  MSG(void, unsigned long)(ca, sel_registerName("setLoadAction:"), 1 /* load */);
  MSG(void, unsigned long)(ca, sel_registerName("setStoreAction:"), 1 /* store */);
  MSG(void, unsigned long)(rpd, sel_registerName("setTileWidth:"), 16);
  MSG(void, unsigned long)(rpd, sel_registerName("setTileHeight:"), 16);
  MSG(void, unsigned long)(rpd, sel_registerName("setThreadgroupMemoryLength:"), 2048);
  mt_id enc = MSG(mt_id, mt_id)(cb, sel_registerName("renderCommandEncoderWithDescriptor:"), rpd);
  TEST_ASSERT_NOT_NULL(enc);
  OK(koim_set_render_encoder(enc, &(koim_render_targets){.color = {MT_RGBA8_UNORM}}));
  OK(koim_draw(mtvs_full, mtfs_double, koim_draw_config(.vertex_count = 3), (0.0f), ()));
  OK(koim_dispatch_tile(mttile, koim_draw_config(), (16.0f / 255.0f)));
  OK(koim_set_render_encoder(NULL, NULL));
  mt_send(enc, "endEncoding");
  OK(koim_set_command_buffer(NULL));
  mt_send(cb, "commit");
  mt_send(cb, "waitUntilCompleted");
  unsigned char img[W * H * 4];
  OK(koim_texture_read(&rt, 0, 0, img, 0));
  for (int y = 0; y < H; y += 5)
    for (int x = 0; x < W; ++x) MPX(img, x, y, x * 16, 64, 255, 255);
  koim_texture_destroy(&rt);
#endif
}
