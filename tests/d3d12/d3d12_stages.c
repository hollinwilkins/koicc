/* Direct3D 12's other shader stages (M31's fifth pull request): geometry
 * shaders (points into squares, with a pointer, a scalar and a texture in
 * their argument block, the primitive index and printf), hull and domain
 * shaders (a triangle patch, tessellation levels from a pointer, a level of 0
 * culling the patch, a quad patch, the winding against culling), and both
 * together; mesh shaders, with amplification shaders and their payload, and
 * indirect. Drawn into koid12_textures, read back and checked. */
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
} D12sVaryings;

/* A triangle covering the whole target; uv (0, 0) at the top left. */
__koid12_vertex__ D12sVaryings d12s_vs_full(float z) {
  unsigned i = koi_vertex_index;
  koi_f32_2 p = koi_f32_2_make((float)((i << 1) & 2u), (float)(i & 2u));
  D12sVaryings o;
  o.pos = koi_f32_4_make(p.x * 2.0f - 1.0f, 1.0f - p.y * 2.0f, z, 1.0f);
  o.uv = p;
  return o;
}
__koid12_fragment__ koi_f32_4 d12s_fs_color(D12sVaryings in, koi_f32_4 color) { return color; }
__koid12_fragment__ koi_f32_4 d12s_fs_uv(D12sVaryings in) {
  return koi_f32_4_make(in.uv.x * 0.5f, in.uv.y * 0.5f, 0.0f, 1.0f);
}

/* A geometry shader turning points into squares, tinted from a texture's
 * texel for the first point. */
typedef struct {
  koi_f32_4 pos __position__;
} D12sPt;
typedef struct {
  koi_f32_4 pos __position__;
  koi_f32_4 color;
  unsigned prim __flat__;
} D12sGs;
__koid12_vertex__ D12sPt d12s_vs_pt(const koi_f32_2 *pos) {
  D12sPt o;
  koi_f32_2 p = pos[koi_vertex_index];
  o.pos = koi_f32_4_make(p.x, p.y, 0.0f, 1.0f);
  return o;
}
__koid12_geometry__ koid12_geometry_output(triangle_strip, 4) void d12s_gs_square(const D12sPt in[1], const float *half,
                                                                                  koid12_texture2d tint, float a) {
  float h = *half;
  if (koid12_primitive_id == 1u) printf("gs %u %g\n", koid12_primitive_id, (double)a);
  for (int i = 0; i < 4; ++i) {
    D12sGs o;
    o.pos = koi_f32_4_make(in[0].pos.x + ((i & 1) ? h : -h), in[0].pos.y + ((i & 2) ? h : -h), 0.0f, 1.0f);
    o.color = koid12_primitive_id == 0u ? koi_texture2d_load(tint, koi_i32_2_make(0, 0), 0)
                                        : koi_f32_4_make(0.0f, 1.0f, 0.0f, a);
    o.prim = koid12_primitive_id;
    koid12_emit_vertex(o);
  }
  koid12_end_primitive();
}
/* The same, plainer, with a hook point whose buffer slot scales the squares
 * (a geometry shader's arguments are in its block: koid12__mid_args). */
__hook__ koi_hook_buffers(scale) float d12s_hook_half(float h) { return h; }
__koid12_geometry__ koid12_geometry_output(triangle_strip, 4) void d12s_gs_hooked(const D12sPt in[1], const float *half) {
  float h = d12s_hook_half(*half);
  for (int i = 0; i < 4; ++i) {
    D12sGs o;
    o.pos = koi_f32_4_make(in[0].pos.x + ((i & 1) ? h : -h), in[0].pos.y + ((i & 2) ? h : -h), 0.0f, 1.0f);
    o.color = koi_f32_4_make(koid12_primitive_id == 0u ? 1.0f : 0.0f, koid12_primitive_id == 0u ? 0.0f : 1.0f, 0.0f, 1.0f);
    o.prim = koid12_primitive_id;
    koid12_emit_vertex(o);
  }
  koid12_end_primitive();
}
__koid12_fragment__ koi_f32_4 d12s_fs_gs(D12sGs in) {
  return koi_f32_4_make(in.color.x, in.color.y, in.color.z, in.prim < 2u ? in.color.w : 0.0f);
}

/* Tessellation: one triangle patch, subdivided; the domain shader places
 * each vertex from its barycentric coordinates. */
__koid12_hull__ D12sVaryings d12s_hs(const D12sVaryings in[3], const float *level) {
  float l = *level;
  if (koid12_invocation_id == 0u) koid12_set_tess_levels(koi_f32_4_make(l, l, l, 1.0f), koi_f32_2_make(l, 1.0f));
  return in[koid12_invocation_id];
}
__koid12_domain__ D12sVaryings d12s_ds(const D12sVaryings in[3], float z) {
  koi_f32_3 t = koid12_tess_coord;
  D12sVaryings o;
  o.pos = koi_f32_4_make(in[0].pos.x * t.x + in[1].pos.x * t.y + in[2].pos.x * t.z,
                         in[0].pos.y * t.x + in[1].pos.y * t.y + in[2].pos.y * t.z, z, 1.0f);
  o.uv = koi_f32_2_make(in[0].uv.x * t.x + in[1].uv.x * t.y + in[2].uv.x * t.z,
                        in[0].uv.y * t.x + in[1].uv.y * t.y + in[2].uv.y * t.z);
  return o;
}
/* A quad patch of four control points (top left, top right, bottom left,
 * bottom right); uv is the domain coordinate. */
__koid12_vertex__ D12sVaryings d12s_vs_corner(const koi_f32_2 *pos) {
  D12sVaryings o;
  koi_f32_2 p = pos[koi_vertex_index];
  o.pos = koi_f32_4_make(p.x, p.y, 0.0f, 1.0f);
  o.uv = koi_f32_2_make(0.0f, 0.0f);
  return o;
}
__koid12_hull__ koid12_tess_layout(quads, fractional_odd_spacing, ccw) D12sVaryings d12s_hs_quad(const D12sVaryings in[4]) {
  koid12_set_tess_levels(koi_f32_4_make(3.0f, 3.0f, 3.0f, 3.0f), koi_f32_2_make(3.0f, 3.0f));
  return in[koid12_invocation_id];
}
__koid12_domain__ koid12_tess_layout(quads, fractional_odd_spacing, ccw) D12sVaryings d12s_ds_quad(const D12sVaryings in[4]) {
  koi_f32_3 t = koid12_tess_coord;
  koi_f32_4 a = koi_f32_4_lerp(in[0].pos, in[1].pos, t.x), b = koi_f32_4_lerp(in[2].pos, in[3].pos, t.x);
  D12sVaryings o;
  o.pos = koi_f32_4_lerp(a, b, t.y);
  o.uv = koi_f32_2_make(t.x * 2.0f, t.y * 2.0f + t.z); /* (t.z is 0 for quads) */
  return o;
}
/* A geometry shader passing triangles through, after tessellation. */
__koid12_geometry__ koid12_geometry_output(triangle_strip, 3) void d12s_gs_pass(const D12sVaryings in[3]) {
  for (int i = 0; i < 3; ++i) koid12_emit_vertex(in[i]);
}

/* Mesh shading: each mesh workgroup writes a quad (4 vertices, 2
 * triangles), one vertex per invocation, colored from a buffer; with
 * amplification shaders, each amplification workgroup fills a payload for
 * one mesh workgroup. */
typedef struct {
  koi_f32_4 pos __position__;
  koi_f32_4 color;
} D12sMesh;
typedef struct {
  koi_f32_4 color;
  float x0;
} D12sPayload;
__koid12_mesh__ koi_workgroup_size(4, 1, 1) koid12_mesh_output(4, 2) void d12s_ms_quad(D12sMesh *verts, koi_u32_3 *tris,
                                                                                       const koi_f32_4 *colors) {
  unsigned i = koi_local_index, g = koi_workgroup_id.x;
  koid12_set_mesh_outputs(4u, 2u);
  float x0 = g == 0u ? -1.0f : 0.0f;
  verts[i].pos = koi_f32_4_make(x0 + (float)(i & 1u), (i & 2u) ? 0.0f : 1.0f, 0.0f, 1.0f);
  verts[i].color = colors[g];
  if (i < 2u) tris[i] = i == 0u ? koi_u32_3_make(0u, 1u, 2u) : koi_u32_3_make(2u, 1u, 3u);
}
__koid12_amplification__ koi_workgroup_size(1, 1, 1) void d12s_as(D12sPayload *pl, float shade) {
  unsigned g = koi_workgroup_id.x;
  pl->color = koi_f32_4_make(g == 0u ? shade : 0.0f, g == 1u ? shade : 0.0f, 0.0f, 1.0f);
  pl->x0 = g == 0u ? -1.0f : 0.0f;
  if (g == 1u && koi_num_workgroups.x == 2u) printf("as %u of %u\n", g, koi_num_workgroups.x);
  koid12_dispatch_mesh(1u, 1u, 1u);
}
__koid12_mesh__ koi_workgroup_size(4, 1, 1) koid12_mesh_output(4, 2) void d12s_ms_payload(__koid12_payload__ const D12sPayload *pl,
                                                                                          D12sMesh *verts, koi_u32_3 *tris) {
  unsigned i = koi_local_index;
  koid12_set_mesh_outputs(4u, 2u);
  verts[i].pos = koi_f32_4_make(pl->x0 + (float)(i & 1u), (i & 2u) ? -1.0f : 0.0f, 0.0f, 1.0f);
  verts[i].color = pl->color;
  if (i < 2u) tris[i] = i == 0u ? koi_u32_3_make(0u, 1u, 2u) : koi_u32_3_make(2u, 1u, 3u);
}
__koid12_fragment__ koi_f32_4 d12s_fs_mesh(D12sMesh in) { return in.color; }

/* ------------------------------------------------------------- helpers */
#ifndef __KOI_DEVICE__
#define D12_ONLY()                                                                 \
  do {                                                                             \
    if (!koitest_d3d12()) TEST_IGNORE_MESSAGE("koid12_draw needs Direct3D 12");    \
  } while (0)

static int snear(int a, int b) { return a - b <= 2 && b - a <= 2; }
static void sexpect_px(const unsigned char *img, int x, int y, int r, int g, int b, int a, int line) {
  const unsigned char *p = img + (y * W + x) * 4;
  if (!snear(p[0], r) || !snear(p[1], g) || !snear(p[2], b) || !snear(p[3], a)) {
    char m[160];
    snprintf(m, sizeof m, "pixel (%d, %d) is (%d, %d, %d, %d), expected (%d, %d, %d, %d)", x, y, p[0], p[1], p[2], p[3],
             r, g, b, a);
    UNITY_TEST_FAIL(line, m);
  }
}
#define SPX(img, x, y, r, g, b, a) sexpect_px(img, x, y, r, g, b, a, __LINE__)
static int suv(int x, int n) { return (int)((x + 0.5f) / n * 0.5f * 255 + 0.5f); }

static koid12_texture starget(void) {
  koid12_texture t;
  OK(koid12_texture_create(koid12_texture_desc(.format = DXGI_FORMAT_R8G8B8A8_UNORM, .width = W, .height = H), &t));
  return t;
}
static void sclear(const koid12_texture *t, float r, float g, float b, float a) {
  float c[4] = {r, g, b, a};
  OK(koid12_texture_clear(t, c, 0, 0));
}

/* --------------------------------------------------------------- tests */
void test_d3d12_stages_geometry(void) {
  D12_ONLY();
  unsigned char img[W * H * 4];
  koid12_texture rt = starget(), tint;
  OK(koid12_texture_create(koid12_texture_desc(.format = DXGI_FORMAT_R8G8B8A8_UNORM, .width = 1, .height = 1), &tint));
  unsigned char red[4] = {255, 0, 0, 255};
  OK(koid12_texture_write(&tint, 0, 0, red, 0));
  sclear(&rt, 0, 0, 0, 1);
  koi_f32_2 pts[2] = {{-0.5f, 0.5f}, {0.5f, -0.5f}};
  float half = 0.25f;
  koi_dptr(koi_f32_2) d;
  koi_dptr(float) dh;
  OK(koi_malloc(&d, sizeof pts));
  OK(koi_malloc(&dh, sizeof half));
  OK(koi_memcpy(d, pts, sizeof pts));
  OK(koi_memcpy(dh, &half, sizeof half));
  char *out = NULL;
  size_t len = 0;
  FILE *f = open_memstream(&out, &len);
  koi__set_print_streams(f, NULL);
  OK(koid12_draw_geometry(d12s_vs_pt, d12s_gs_square, D12sGs, d12s_fs_gs,
                          koid12_draw_config(.color = {{rt.rtv}}, .vertex_count = 2,
                                             .topology = D3D_PRIMITIVE_TOPOLOGY_POINTLIST),
                          (d), (dh, tint.srv, 1.0f), ()));
  OK(koid12_texture_read(&rt, 0, 0, img, 0));
  koi__set_print_streams(NULL, NULL);
  fclose(f);
  TEST_ASSERT_NOT_NULL(strstr(out, "gs 1 1\n"));
  free(out);
  SPX(img, 4, 4, 255, 0, 0, 255);   /* the first point's square, top left, tinted from the texture */
  SPX(img, 12, 12, 0, 255, 0, 255); /* the second's, bottom right */
  SPX(img, 8, 8, 0, 0, 0, 255);
  SPX(img, 0, 0, 0, 0, 0, 255);
  OK(koi_free(d));
  OK(koi_free(dh));
  koid12_texture_destroy(&tint);
  koid12_texture_destroy(&rt);
}

/* A hook in a geometry shader reads its buffer slot; storing there is
 * KOI_ERROR_UNSUPPORTED (as on Vulkan: koi__stage_no_stores). */
void test_d3d12_stages_geometry_hook(void) {
  D12_ONLY();
  unsigned char img[W * H * 4];
  koid12_texture rt = starget();
  sclear(&rt, 0, 0, 0, 1);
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
  OK(koi_hook_create(d12s_hook_half, "float d12s_hook_half(float h) { return h * koi_hook_load(scale, 0); }", &h, NULL));
  OK(koi_hook_create(d12s_hook_half, "float d12s_hook_half(float h) { koi_hook_store(scale, 0, h); return h; }", &st,
                     NULL));
  OK(koi_hook_set_buffer(h, "scale", ds, sizeof scale));
  OK(koi_hook_set_buffer(st, "scale", ds, sizeof scale));
  OK(koi_hook_bind(d12s_hook_half, h));
  OK(koid12_draw_geometry(d12s_vs_pt, d12s_gs_hooked, D12sGs, d12s_fs_gs,
                          koid12_draw_config(.color = {{rt.rtv}}, .vertex_count = 2,
                                             .topology = D3D_PRIMITIVE_TOPOLOGY_POINTLIST),
                          (d), (dh), ()));
  OK(koid12_texture_read(&rt, 0, 0, img, 0));
  SPX(img, 1, 1, 255, 0, 0, 255); /* (half 0.5: the first square reaches the corner) */
  SPX(img, 14, 14, 0, 255, 0, 255);
  OK(koi_hook_bind(d12s_hook_half, st));
  EXPECT(KOI_ERROR_UNSUPPORTED, koid12_draw_geometry(d12s_vs_pt, d12s_gs_hooked, D12sGs, d12s_fs_gs,
                                                     koid12_draw_config(.color = {{rt.rtv}}, .vertex_count = 2,
                                                                        .topology = D3D_PRIMITIVE_TOPOLOGY_POINTLIST),
                                                     (d), (dh), ()));
  CHECK(strstr(koi_get_error_string(), "geometry shader") != NULL);
  OK(koi_hook_bind(d12s_hook_half, NULL));
  koi_hook_destroy(h);
  koi_hook_destroy(st);
  OK(koi_free(d));
  OK(koi_free(dh));
  OK(koi_free(ds));
  koid12_texture_destroy(&rt);
}

/* Tessellation of a full-screen triangle; a level of 0; culling (the patch
 * faces as the triangle does without tessellation); then with a geometry
 * shader after it. */
void test_d3d12_stages_tessellation(void) {
  D12_ONLY();
  unsigned char img[W * H * 4];
  koid12_texture rt = starget();
  koi_dptr(float) lv;
  float four = 4.0f, zero = 0.0f, three = 3.0f;
  OK(koi_malloc(&lv, sizeof(float)));
  OK(koi_memcpy(lv, &four, sizeof four));
  sclear(&rt, 0, 0, 1, 1);
  OK(koid12_draw_tess(d12s_vs_full, d12s_hs, d12s_ds, d12s_fs_uv,
                      koid12_draw_config(.color = {{rt.rtv}}, .vertex_count = 3), (0.0f), (lv), (0.0f), ()));
  OK(koid12_texture_read(&rt, 0, 0, img, 0));
  /* uv runs 0 to 1 across the target; the color is half of it */
  SPX(img, 12, 2, suv(12, W), suv(2, H), 0, 255);
  SPX(img, 2, 12, suv(2, W), suv(12, H), 0, 255);
  /* a tessellation level of 0 culls the patch */
  sclear(&rt, 0, 0, 1, 1);
  OK(koi_memcpy(lv, &zero, sizeof zero));
  OK(koid12_draw_tess(d12s_vs_full, d12s_hs, d12s_ds, d12s_fs_uv,
                      koid12_draw_config(.color = {{rt.rtv}}, .vertex_count = 3), (0.0f), (lv), (0.0f), ()));
  OK(koid12_texture_read(&rt, 0, 0, img, 0));
  SPX(img, 8, 8, 0, 0, 255, 255);
  /* the winding, as on the other backends: d12s_vs_full's triangle is
   * clockwise, a back face, so culling back faces drops it and culling
   * front faces keeps it; the counter-clockwise layout keeps it a back face
   * when it is tessellated */
  sclear(&rt, 0, 0, 1, 1);
  OK(koi_memcpy(lv, &three, sizeof three));
  OK(koid12_draw(d12s_vs_full, d12s_fs_color,
                 koid12_draw_config(.color = {{rt.rtv}}, .vertex_count = 3, .cull_mode = D3D12_CULL_MODE_BACK), (0.0f),
                 (koi_f32_4_make(1, 0, 0, 1))));
  OK(koid12_texture_read(&rt, 0, 0, img, 0));
  SPX(img, 8, 8, 0, 0, 255, 255);
  OK(koid12_draw(d12s_vs_full, d12s_fs_color,
                 koid12_draw_config(.color = {{rt.rtv}}, .vertex_count = 3, .cull_mode = D3D12_CULL_MODE_FRONT), (0.0f),
                 (koi_f32_4_make(1, 0, 0, 1))));
  OK(koid12_texture_read(&rt, 0, 0, img, 0));
  SPX(img, 8, 8, 255, 0, 0, 255);
  sclear(&rt, 0, 0, 1, 1);
  OK(koid12_draw_tess(d12s_vs_full, d12s_hs, d12s_ds, d12s_fs_uv,
                      koid12_draw_config(.color = {{rt.rtv}}, .vertex_count = 3, .cull_mode = D3D12_CULL_MODE_BACK),
                      (0.0f), (lv), (0.0f), ()));
  OK(koid12_texture_read(&rt, 0, 0, img, 0));
  SPX(img, 8, 8, 0, 0, 255, 255);
  OK(koid12_draw_tess(d12s_vs_full, d12s_hs, d12s_ds, d12s_fs_uv,
                      koid12_draw_config(.color = {{rt.rtv}}, .vertex_count = 3, .cull_mode = D3D12_CULL_MODE_FRONT),
                      (0.0f), (lv), (0.0f), ()));
  OK(koid12_texture_read(&rt, 0, 0, img, 0));
  SPX(img, 8, 8, suv(8, W), suv(8, H), 0, 255);
  /* with a geometry shader */
  sclear(&rt, 0, 0, 0, 1);
  OK(koid12_draw_tess_geometry(d12s_vs_full, d12s_hs, d12s_ds, d12s_gs_pass, D12sVaryings, d12s_fs_color,
                               koid12_draw_config(.color = {{rt.rtv}}, .vertex_count = 3), (0.0f), (lv), (0.0f), (),
                               (koi_f32_4_make(1, 1, 0, 1))));
  OK(koid12_texture_read(&rt, 0, 0, img, 0));
  SPX(img, 3, 3, 255, 255, 0, 255);
  SPX(img, 12, 12, 255, 255, 0, 255);
  OK(koi_free(lv));
  koid12_texture_destroy(&rt);
}

/* A quad patch covering the target: the domain coordinate runs 0 to 1 left
 * to right and top to bottom. */
void test_d3d12_stages_quads(void) {
  D12_ONLY();
  unsigned char img[W * H * 4];
  koid12_texture rt = starget();
  koi_f32_2 c[4] = {{-1, 1}, {1, 1}, {-1, -1}, {1, -1}};
  koi_dptr(koi_f32_2) d;
  OK(koi_malloc(&d, sizeof c));
  OK(koi_memcpy(d, c, sizeof c));
  sclear(&rt, 0, 0, 1, 1);
  OK(koid12_draw_tess(d12s_vs_corner, d12s_hs_quad, d12s_ds_quad, d12s_fs_uv,
                      koid12_draw_config(.color = {{rt.rtv}}, .vertex_count = 4), (d), (), (), ()));
  OK(koid12_texture_read(&rt, 0, 0, img, 0));
  /* (uv is twice the coordinate; the color half of uv) */
  SPX(img, 1, 1, (int)(1.5f / W * 255 + 0.5f), (int)(1.5f / H * 255 + 0.5f), 0, 255);
  SPX(img, 13, 6, (int)(13.5f / W * 255 + 0.5f), (int)(6.5f / H * 255 + 0.5f), 0, 255);
  SPX(img, 4, 14, (int)(4.5f / W * 255 + 0.5f), (int)(14.5f / H * 255 + 0.5f), 0, 255);
  OK(koi_free(d));
  koid12_texture_destroy(&rt);
}

/* The stages' kernels describe themselves: they aren't launched. */
void test_d3d12_stages_errors(void) {
  D12_ONLY();
  TEST_ASSERT_EQUAL_INT(KOI_SUCCESS, koi_kernel_supported(d12s_gs_square));
  TEST_ASSERT_EQUAL_INT(KOI_SUCCESS, koi_kernel_supported(d12s_hs));
  TEST_ASSERT_EQUAL_INT(KOI_SUCCESS, koi_kernel_supported(d12s_ds));
}
/* Mesh shading: two mesh workgroups draw the top half; two amplification
 * workgroups, each dispatching one mesh workgroup with its payload, the
 * bottom half; then indirect. */
void test_d3d12_stages_mesh(void) {
  D12_ONLY();
  unsigned char img[W * H * 4];
  koid12_texture rt = starget();
  sclear(&rt, 0, 0, 0, 1);
  koi_f32_4 colors[2] = {{1, 0, 1, 1}, {0, 1, 1, 1}};
  koi_dptr(koi_f32_4) dc;
  OK(koi_malloc(&dc, sizeof colors));
  OK(koi_memcpy(dc, colors, sizeof colors));
  koi_result r = koid12_draw_mesh(d12s_ms_quad, D12sMesh, d12s_fs_mesh, ((koi_dim3){2, 1, 1}),
                                  koid12_draw_config(.color = {{rt.rtv}}), (dc), ());
  if (r == KOI_ERROR_UNSUPPORTED && strstr(koi_get_error_string(), "no mesh shaders")) {
    koi_get_last_error();
    OK(koi_free(dc));
    koid12_texture_destroy(&rt);
    TEST_IGNORE_MESSAGE("no mesh shaders");
  }
  OK(r);
  char *out = NULL;
  size_t len = 0;
  FILE *f = open_memstream(&out, &len);
  koi__set_print_streams(f, NULL);
  OK(koid12_draw_mesh_amplified(d12s_as, d12s_ms_payload, D12sMesh, d12s_fs_mesh, ((koi_dim3){2, 1, 1}),
                                koid12_draw_config(.color = {{rt.rtv}}), (0.5f), (), ()));
  OK(koid12_texture_read(&rt, 0, 0, img, 0));
  koi__set_print_streams(NULL, NULL);
  fclose(f);
  TEST_ASSERT_NOT_NULL(strstr(out, "as 1 of 2\n"));
  free(out);
  SPX(img, 4, 4, 255, 0, 255, 255);
  SPX(img, 12, 4, 0, 255, 255, 255);
  SPX(img, 4, 12, 128, 0, 0, 255);
  SPX(img, 12, 12, 0, 128, 0, 255);
  /* indirect: the grids come from device memory, one draw per record */
  uint32_t recs[3][3] = {{2, 1, 1}, {0, 1, 1}, {1, 1, 1}};
  koi_dptr(uint32_t) dr;
  OK(koi_malloc(&dr, sizeof recs));
  OK(koi_memcpy(dr, recs, sizeof recs));
  sclear(&rt, 0, 0, 0, 1);
  OK(koid12_draw_mesh(d12s_ms_quad, D12sMesh, d12s_fs_mesh, ((koi_dim3){0, 0, 0}),
                      koid12_draw_config(.color = {{rt.rtv}}, .indirect = dr, .draw_count = 2), (dc), ()));
  OK(koid12_draw_mesh_amplified(d12s_as, d12s_ms_payload, D12sMesh, d12s_fs_mesh, ((koi_dim3){0, 0, 0}),
                                koid12_draw_config(.color = {{rt.rtv}}, .indirect = dr + 6), (0.5f), (), ()));
  OK(koid12_texture_read(&rt, 0, 0, img, 0));
  SPX(img, 4, 4, 255, 0, 255, 255);
  SPX(img, 12, 4, 0, 255, 255, 255);
  SPX(img, 4, 12, 128, 0, 0, 255);
  SPX(img, 12, 12, 0, 0, 0, 255);
  TEST_ASSERT_EQUAL(KOI_ERROR_INVALID_VALUE,
                    koid12_draw_mesh(d12s_ms_quad, D12sMesh, d12s_fs_mesh, ((koi_dim3){0, 0, 0}),
                                     koid12_draw_config(.color = {{rt.rtv}}, .indirect = dr + 6, .draw_count = 2), (dc),
                                     ()));
  koi_get_last_error();
  OK(koi_free(dr));
  OK(koi_free(dc));
  koid12_texture_destroy(&rt);
}
#endif
