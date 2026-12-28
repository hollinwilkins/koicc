/* A rotating cube: indexed vertices, a depth buffer, back-face culling and
 * a light, drawn into an offscreen texture for each frame of one full turn.
 * With a file name pattern (cube frame%02d.ppm), every frame is written as
 * a PPM image. examples/example shows the same cube turning in a window.
 *
 * This uses the generic API, so it runs on whichever backend koi_init
 * starts (KOI_BACKEND=vulkan, webgpu, metal, gles30 or gles20 picks one).
 * The matrices are computed on the host, with koi.h's vector types. */
#include "common.h"
#include <math.h>

#define W 256
#define H 256
#define FRAMES 60

typedef struct {
  koi_f32_4 pos;    /* w = 1 */
  koi_f32_4 normal; /* w = 0 */
  koi_vertex_field(unorm8x4) color;
} Vertex;

typedef struct {
  koi_f32_4 pos __position__;
  koi_f32_4 normal; /* in world space */
  koi_f32_4 color;
} Varyings;

__vertex__ Varyings cube_vs(__vertex__ const Vertex *v, koi_f32_4x4 mvp, koi_f32_4x4 model) {
  Varyings o;
  o.pos = koi_mul(mvp, v->pos);
  o.normal = koi_mul(model, v->normal);
  o.color = koi_vertex_unpack(v->color);
  return o;
}

__fragment__ koi_f32_4 cube_fs(Varyings in) {
  /* a light from above, toward the viewer: (0.2, 0.6, 0.8), normalized */
  float d = in.normal.x * 0.196f + in.normal.y * 0.588f + in.normal.z * 0.784f;
  float k = 0.5f + 0.5f * d;
  return koi_f32_4_make(in.color.x * k, in.color.y * k, in.color.z * k, 1.0f);
}

/* Column-major 4x4 matrices: m.c[i] is column i. */
static koi_f32_4x4 rotate_x(float a) {
  float c = cosf(a), s = sinf(a);
  return koi_f32_4x4_make(koi_f32_4_make(1, 0, 0, 0), koi_f32_4_make(0, c, s, 0), koi_f32_4_make(0, -s, c, 0),
                          koi_f32_4_make(0, 0, 0, 1));
}
static koi_f32_4x4 rotate_y(float a) {
  float c = cosf(a), s = sinf(a);
  return koi_f32_4x4_make(koi_f32_4_make(c, 0, -s, 0), koi_f32_4_make(0, 1, 0, 0), koi_f32_4_make(s, 0, c, 0),
                          koi_f32_4_make(0, 0, 0, 1));
}
/* A perspective projection looking down -z, with depth from 0 (near) to 1
 * (far) and the camera moved back by `back`. */
static koi_f32_4x4 camera(float fovy, float aspect, float near, float far, float back) {
  float f = 1.0f / tanf(fovy / 2), a = far / (near - far);
  return koi_f32_4x4_make(koi_f32_4_make(f / aspect, 0, 0, 0), koi_f32_4_make(0, f, 0, 0),
                          koi_f32_4_make(0, 0, a, -1), koi_f32_4_make(0, 0, a * near - a * back, back));
}

int main(int argc, char **argv) {
  CHECK(koi_init(NULL, NULL));

  /* Six faces of four vertices each. A face's corners go counter-clockwise
   * seen from outside, around its normal n = u x v. */
  static const float faces[6][3][3] = {
      {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}},  {{-1, 0, 0}, {0, 0, 1}, {0, 1, 0}},
      {{0, 1, 0}, {0, 0, 1}, {1, 0, 0}},  {{0, -1, 0}, {1, 0, 0}, {0, 0, 1}},
      {{0, 0, 1}, {1, 0, 0}, {0, 1, 0}},  {{0, 0, -1}, {0, 1, 0}, {1, 0, 0}},
  };
  static const unsigned char colors[6][4] = {
      {235, 87, 87, 255}, {242, 153, 74, 255}, {242, 201, 76, 255},
      {111, 207, 151, 255}, {86, 204, 242, 255}, {155, 81, 224, 255},
  };
  static const float corners[4][2] = {{-1, -1}, {1, -1}, {1, 1}, {-1, 1}};
  Vertex verts[24];
  uint16_t indices[36];
  for (int f = 0; f < 6; ++f) {
    const float *n = faces[f][0], *u = faces[f][1], *v = faces[f][2];
    for (int c = 0; c < 4; ++c) {
      float a = corners[c][0], b = corners[c][1];
      Vertex *o = &verts[f * 4 + c];
      o->pos = koi_f32_4_make(0.5f * (n[0] + a * u[0] + b * v[0]), 0.5f * (n[1] + a * u[1] + b * v[1]),
                              0.5f * (n[2] + a * u[2] + b * v[2]), 1.0f);
      o->normal = koi_f32_4_make(n[0], n[1], n[2], 0.0f);
      for (int k = 0; k < 4; ++k) o->color.v[k] = colors[f][k];
    }
    static const uint16_t quad[6] = {0, 1, 2, 0, 2, 3};
    for (int i = 0; i < 6; ++i) indices[f * 6 + i] = (uint16_t)(f * 4 + quad[i]);
  }
  koi_dptr(Vertex) dverts;
  koi_dptr(uint16_t) dindices;
  CHECK(koi_malloc(&dverts, sizeof verts));
  CHECK(koi_malloc(&dindices, sizeof indices));
  CHECK(koi_memcpy(dverts, verts, sizeof verts));
  CHECK(koi_memcpy(dindices, indices, sizeof indices));

  koi_texture *target, *depth;
  CHECK(koi_texture_create(koi_texture_desc(.width = W, .height = H), &target));
  CHECK(koi_texture_create(koi_texture_desc(.format = KOI_FORMAT_DEPTH16_UNORM, .width = W, .height = H,
                                            .usage = KOI_TEXTURE_USAGE_RENDER_TARGET),
                           &depth));

  koi_f32_4x4 view_proj = camera(0.8f, (float)W / H, 0.1f, 10.0f, 3.2f);
  static unsigned char img[W * H * 4];
  for (int frame = 0; frame < FRAMES; ++frame) {
    float t = 6.2831853f * frame / FRAMES;
    koi_f32_4x4 model = koi_mul(rotate_x(0.5f), rotate_y(t));
    CHECK(koi_draw(cube_vs, cube_fs,
                   koi_draw_config(.color = {{target, .clear = 1, .clear_color = {0.1, 0.1, 0.15, 1}}},
                                   .depth = {depth, .clear = 1, .clear_depth = 1},
                                   .indices = dindices, .index_format = KOI_INDEX_UINT16, .index_count = 36,
                                   .cull_mode = KOI_CULL_BACK),
                   (dverts, koi_mul(view_proj, model), model), ()));
    CHECK(koi_texture_read(target, 0, 0, img, 0));
    if (argc > 1) {
      char name[256];
      snprintf(name, sizeof name, argv[1], frame);
      FILE *f = fopen(name, "wb");
      if (!f) { perror(name); return 1; }
      fprintf(f, "P6\n%d %d\n255\n", W, H);
      for (int i = 0; i < W * H; ++i) fwrite(img + 4 * i, 1, 3, f);
      fclose(f);
    }
  }

  /* The last frame: the background in the corner, a lit face in the middle. */
  const unsigned char *corner = img, *center = img + ((H / 2) * W + W / 2) * 4;
  if (corner[0] < 25 || corner[0] > 26 || center[0] + center[1] + center[2] < 150) {
    printf("cube: unexpected pixels\n");
    return 1;
  }
  printf("cube: ok (%s)\n", koi_backend_name(koi_context_get_backend(NULL)));
  koi_texture_destroy(target);
  koi_texture_destroy(depth);
  CHECK(koi_free(dverts));
  CHECK(koi_free(dindices));
  return 0;
}
