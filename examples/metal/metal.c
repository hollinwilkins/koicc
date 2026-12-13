/* The Metal API (koim_): what Metal has beyond the generic API.
 *
 *  1. A SIMD-group matrix multiplies an 8x8 tile on the GPU's matrix units.
 *  2. A mesh shader draws quads without vertex buffers or a vertex shader,
 *     into a koim_texture.
 *  3. Tile memory (Apple GPUs): a fragment shader reads its own target to
 *     brighten it, and a tile shader shades each 16x16 tile in tile memory.
 *     The result is written as image.ppm if a file name is given.
 *
 * macOS only:  make CC=koicc && make run */
#include <koi.h>
#include <stdio.h>
#include <stdlib.h>

#define CHECK(call)                                                                                              \
  do {                                                                                                           \
    koi_result r_ = (call);                                                                                      \
    if (r_ != KOI_SUCCESS) {                                                                                     \
      fprintf(stderr, "%s:%d: %s: %s\n", __FILE__, __LINE__, koi_result_name(r_), koi_get_error_string());       \
      exit(1);                                                                                                   \
    }                                                                                                            \
  } while (0)

/* Metal's pixel format (C code can't include Metal's headers). */
enum { RGBA8_UNORM = 70 };

/* ---- 1. an 8x8 tile: C = A * B */
__koim_compute__ koi_workgroup_size(32, 1, 1)
void tile(const koi_f16 *a, const koi_f16 *b, float *c) {
  koim_simdgroup_matrix_f16_8x8 ma, mb;
  koim_simdgroup_matrix_f32_8x8 mc;
  koim_simdgroup_matrix_load(ma, a, 8u, KOIM_SIMDGROUP_MATRIX_ROW_MAJOR);
  koim_simdgroup_matrix_load(mb, b, 8u, KOIM_SIMDGROUP_MATRIX_ROW_MAJOR);
  koim_simdgroup_matrix_fill(mc, 0.0f);
  koim_simdgroup_matrix_mul_add(mc, ma, mb, mc);
  koim_simdgroup_matrix_store(mc, c, 8u, KOIM_SIMDGROUP_MATRIX_ROW_MAJOR);
}

/* ---- 2. one quad per mesh workgroup, a vertex per thread */
typedef struct {
  koi_f32_4 pos __position__;
  koi_f32_4 color;
} Vertex;

__koim_mesh__ koi_workgroup_size(4, 1, 1) koim_mesh_output(4, 2)
void quads(Vertex *verts, koi_u32_3 *tris, const koi_f32_4 *colors) {
  unsigned i = koi_local_index, q = koi_workgroup_id.x;
  koim_set_mesh_outputs(4u, 2u);
  float x0 = -0.9f + 0.6f * (float)q;
  verts[i].pos = koi_f32_4_make(x0 + ((i & 1u) ? 0.5f : 0.0f), (i & 2u) ? -0.5f : 0.5f, 0.0f, 1.0f);
  verts[i].color = colors[q];
  if (i < 2u) tris[i] = i == 0u ? koi_u32_3_make(0u, 1u, 2u) : koi_u32_3_make(2u, 1u, 3u);
}

/* Reads the pixel already in the target (tile memory) and adds to it. */
__koim_fragment__ koi_f32_4 brighten(Vertex in) {
  koi_f32_4 under = koim_color_attachment_read(0);
  return koi_f32_4_make(under.x + in.color.x, under.y + in.color.y, under.z + in.color.z, 1.0f);
}

/* ---- 3. once per pixel of each 16x16 tile, inside the render pass */
__koim_tile__ koi_workgroup_size(16, 16, 1)
void vignette(float strength) {
  koi_f32_4 c = koim_color_attachment_read(0);
  float dx = (float)koi_local_id.x - 7.5f, dy = (float)koi_local_id.y - 7.5f;
  float k = 1.0f - strength * (dx * dx + dy * dy) / 112.5f;
  koim_color_attachment_write(0, koi_f32_4_make(c.x * k, c.y * k, c.z * k, c.w));
}

int main(int argc, char **argv) {
  koi_context *ctx;
  CHECK(koim_init(&ctx));

  /* 1. */
  koi_f16 a[64], b[64];
  float c[64];
  for (int i = 0; i < 64; ++i) a[i] = (koi_f16)(float)(i % 3), b[i] = (koi_f16)(float)(i % 5 == 0);
  koi_dptr(koi_f16) da, db;
  koi_dptr(float) dc;
  CHECK(koi_malloc(&da, sizeof a));
  CHECK(koi_malloc(&db, sizeof b));
  CHECK(koi_malloc(&dc, sizeof c));
  CHECK(koi_memcpy(da, a, sizeof a));
  CHECK(koi_memcpy(db, b, sizeof b));
  CHECK(koim_launch(tile, koi_dim3_make(1, 1, 1), da, db, dc));
  CHECK(koi_memcpy(c, dc, sizeof c));
  for (int i = 0; i < 8; ++i)
    for (int j = 0; j < 8; ++j) {
      float e = 0.0f;
      for (int k = 0; k < 8; ++k) e += (float)a[i * 8 + k] * (float)b[k * 8 + j];
      if (c[i * 8 + j] != e) {
        printf("metal: tile[%d][%d] is %g, expected %g\n", i, j, c[i * 8 + j], e);
        return 1;
      }
    }
  printf("metal: the 8x8 SIMD-group matrix tile is right\n");

  /* 2. Three quads over a gray background. */
  enum { W = 128, H = 128 };
  koim_texture rt;
  CHECK(koim_texture_create(koim_texture_desc(.format = RGBA8_UNORM, .width = W, .height = H), &rt));
  CHECK(koim_texture_clear(&rt, (double[4]){0.25, 0.25, 0.25, 1}, 0.0, 0));
  koi_f32_4 colors[3] = {{0.75f, 0, 0, 1}, {0, 0.75f, 0, 1}, {0, 0, 0.75f, 1}};
  koi_dptr(koi_f32_4) dcolors;
  CHECK(koi_malloc(&dcolors, sizeof colors));
  CHECK(koi_memcpy(dcolors, colors, sizeof colors));
  CHECK(koim_draw_mesh(quads, Vertex, brighten, ((koi_dim3){3, 1, 1}), koim_draw_config(.color = {{rt.texture}}),
                       (dcolors), ()));

  /* 3. */
  CHECK(koim_dispatch_tile(vignette, koim_draw_config(.color = {{rt.texture}}), (0.5f)));

  static unsigned char img[W * H * 4];
  CHECK(koim_texture_read(&rt, 0, 0, img, 0));
  /* (24, 56): inside the red quad, at the center of a tile, so the
   * vignette barely darkens it; (0, 0): a tile's corner, darkened to half. */
  const unsigned char *red = img + (56 * W + 24) * 4, *corner = img;
  if (red[0] < 245 || red[1] < 60 || red[1] > 70 || corner[0] < 28 || corner[0] > 36) {
    printf("metal: unexpected pixels (%d %d %d), (%d)\n", red[0], red[1], red[2], corner[0]);
    return 1;
  }
  if (argc > 1) {
    FILE *f = fopen(argv[1], "wb");
    if (!f) { perror(argv[1]); return 1; }
    fprintf(f, "P6\n%d %d\n255\n", W, H);
    for (int i = 0; i < W * H; ++i) fwrite(img + 4 * i, 1, 3, f);
    fclose(f);
  }
  printf("metal: a mesh shader drew 3 quads, blended in tile memory, then a tile shader shaded them\n");

  printf("metal: ok\n");
  koim_texture_destroy(&rt);
  CHECK(koi_free(da));
  CHECK(koi_free(db));
  CHECK(koi_free(dc));
  CHECK(koi_free(dcolors));
  koi_context_destroy(ctx);
  return 0;
}
