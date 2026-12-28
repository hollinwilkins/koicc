/* The example's scenes (scenes.h): a textured triangle and a rotating cube,
 * as examples/basics/triangle.c and cube.c draw them, at any size. */
#include "scenes.h"

#include <math.h>
#include <string.h>

#define RETURN_IF(call)                                                                                         \
  do {                                                                                                          \
    koi_result r_ = (call);                                                                                     \
    if (r_ != KOI_SUCCESS) return r_;                                                                           \
  } while (0)

/* The background both scenes clear to. */
#define BACKGROUND {0.1, 0.1, 0.15, 1}

/* ---- triangle: a kernel fills a checkerboard texture, a draw samples it */

typedef struct {
  koi_f32_2 pos, uv;
  koi_vertex_field(unorm8x4) color; /* 4 bytes, converted by the GPU */
} TriangleVertex;

typedef struct {
  koi_f32_4 pos __position__;
  koi_f32_2 uv;
  koi_f32_4 color;
} TriangleVaryings;

__compute__ koi_workgroup_size(8, 8, 1)
void triangle_checker(__texture_format__(rgba8unorm) koi_storage_texture2d tex) {
  koi_u32_3 g = koi_global_id;
  float c = ((g.x / 8 + g.y / 8) & 1) ? 1.0f : 0.25f;
  koi_storage_texture2d_store(tex, koi_i32_2_make((int)g.x, (int)g.y), koi_f32_4_make(c, c, c, 1.0f));
}

/* scale: the triangle's size in x and y, so it keeps its shape in any window */
__vertex__ TriangleVaryings triangle_vs(__vertex__ const TriangleVertex *v, koi_f32_2 scale, float angle) {
  float c = cosf(angle), s = sinf(angle);
  TriangleVaryings o;
  o.pos = koi_f32_4_make((v->pos.x * c - v->pos.y * s) * scale.x, (v->pos.x * s + v->pos.y * c) * scale.y, 0.0f, 1.0f);
  o.uv = v->uv;
  o.color = koi_vertex_unpack(v->color);
  return o;
}

__fragment__ koi_f32_4 triangle_fs(TriangleVaryings in, koi_texture2d tex, koi_sampler s) {
  koi_f32_4 t = koi_texture2d_sample(tex, s, in.uv);
  return koi_f32_4_make(t.x * in.color.x, t.y * in.color.y, t.z * in.color.z, 1.0f);
}

static struct {
  koi_texture *checker;
  koi_sampler sampler;
  koi_dptr(TriangleVertex) vertices;
} triangle;

static koi_result triangle_init(void) {
  RETURN_IF(koi_texture_create(koi_texture_desc(.width = 64, .height = 64), &triangle.checker));
  if (koi_kernel_supported(triangle_checker) == KOI_SUCCESS) {
    RETURN_IF(koi_launch(triangle_checker, koi_dim3_make(8, 8, 1), triangle.checker));
  } else { /* (where kernels can't store to textures: the host writes it) */
    static unsigned char px[64 * 64 * 4];
    for (int y = 0; y < 64; ++y)
      for (int x = 0; x < 64; ++x) {
        unsigned char c = ((x / 8 + y / 8) & 1) ? 255 : 64;
        memcpy(px + (y * 64 + x) * 4, (unsigned char[4]){c, c, c, 255}, 4);
      }
    RETURN_IF(koi_texture_write(triangle.checker, 0, 0, px, 0));
  }
  RETURN_IF(koi_sampler_create(koi_sampler_desc(.mag_filter = KOI_FILTER_LINEAR, .min_filter = KOI_FILTER_LINEAR),
                               &triangle.sampler));
  /* centered on (0, 0), so it turns about its middle */
  const TriangleVertex verts[3] = {
      {{0.0f, 1.0f}, {0.5f, 0.0f}, {{255, 64, 64, 255}}},
      {{-0.866f, -0.5f}, {0.0f, 1.0f}, {{64, 255, 64, 255}}},
      {{0.866f, -0.5f}, {1.0f, 1.0f}, {{64, 64, 255, 255}}},
  };
  RETURN_IF(koi_malloc(&triangle.vertices, sizeof verts));
  return koi_memcpy(triangle.vertices, verts, sizeof verts);
}

static koi_result triangle_draw(koi_texture *target, int width, int height, float t) {
  float m = (float)(width < height ? width : height);
  koi_f32_2 scale = koi_f32_2_make(0.9f * m / (float)width, 0.9f * m / (float)height);
  return koi_draw(triangle_vs, triangle_fs,
                  koi_draw_config(.color = {{target, .clear = 1, .clear_color = BACKGROUND}}, .vertex_count = 3),
                  (triangle.vertices, scale, 0.5f * t), (triangle.checker, triangle.sampler));
}

static void triangle_release(void) {
  koi_free(triangle.vertices);
  koi_sampler_destroy(triangle.sampler);
  koi_texture_destroy(triangle.checker);
  memset(&triangle, 0, sizeof triangle);
}

/* ---- cube: indexed vertices, a depth buffer, back faces culled, a light */

typedef struct {
  koi_f32_4 pos;    /* w = 1 */
  koi_f32_4 normal; /* w = 0 */
  koi_vertex_field(unorm8x4) color;
} CubeVertex;

typedef struct {
  koi_f32_4 pos __position__;
  koi_f32_4 normal; /* in world space */
  koi_f32_4 color;
} CubeVaryings;

/* The matrices, in a buffer: by value they would take more than Vulkan's
 * 128 bytes of push constants, which a draw into the program's own command
 * buffer (present.c) can't go past. */
typedef struct {
  koi_f32_4x4 mvp, model;
} CubeMatrices;

__vertex__ CubeVaryings cube_vs(__vertex__ const CubeVertex *v, const CubeMatrices *m) {
  CubeVaryings o;
  o.pos = koi_mul(m->mvp, v->pos);
  o.normal = koi_mul(m->model, v->normal);
  o.color = koi_vertex_unpack(v->color);
  return o;
}

__fragment__ koi_f32_4 cube_fs(CubeVaryings in) {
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
 * (far), and the camera moved back by `back`. */
static koi_f32_4x4 camera(float fovy, float aspect, float near, float far, float back) {
  float f = 1.0f / tanf(fovy / 2), a = far / (near - far);
  return koi_f32_4x4_make(koi_f32_4_make(f / aspect, 0, 0, 0), koi_f32_4_make(0, f, 0, 0),
                          koi_f32_4_make(0, 0, a, -1), koi_f32_4_make(0, 0, a * near - a * back, back));
}

static struct {
  koi_dptr(CubeVertex) vertices;
  koi_dptr(uint16_t) indices;
  koi_dptr(CubeMatrices) matrices;
  koi_texture *depth;
  int width, height;
} cube;

static koi_result cube_init(void) {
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
  CubeVertex verts[24];
  uint16_t indices[36];
  for (int f = 0; f < 6; ++f) {
    const float *n = faces[f][0], *u = faces[f][1], *v = faces[f][2];
    for (int c = 0; c < 4; ++c) {
      float a = corners[c][0], b = corners[c][1];
      CubeVertex *o = &verts[f * 4 + c];
      o->pos = koi_f32_4_make(0.5f * (n[0] + a * u[0] + b * v[0]), 0.5f * (n[1] + a * u[1] + b * v[1]),
                              0.5f * (n[2] + a * u[2] + b * v[2]), 1.0f);
      o->normal = koi_f32_4_make(n[0], n[1], n[2], 0.0f);
      for (int k = 0; k < 4; ++k) o->color.v[k] = colors[f][k];
    }
    static const uint16_t quad[6] = {0, 1, 2, 0, 2, 3};
    for (int i = 0; i < 6; ++i) indices[f * 6 + i] = (uint16_t)(f * 4 + quad[i]);
  }
  RETURN_IF(koi_malloc(&cube.vertices, sizeof verts));
  RETURN_IF(koi_malloc(&cube.indices, sizeof indices));
  RETURN_IF(koi_malloc(&cube.matrices, sizeof(CubeMatrices)));
  RETURN_IF(koi_memcpy(cube.vertices, verts, sizeof verts));
  return koi_memcpy(cube.indices, indices, sizeof indices);
}

/* the depth buffer, made again at the target's size */
static koi_result cube_prepare(int width, int height) {
  if (cube.depth && cube.width == width && cube.height == height) return KOI_SUCCESS;
  if (cube.depth) koi_texture_destroy(cube.depth);
  cube.depth = NULL;
  RETURN_IF(koi_texture_create(koi_texture_desc(.format = KOI_FORMAT_DEPTH16_UNORM, .width = (uint32_t)width,
                                                .height = (uint32_t)height, .usage = KOI_TEXTURE_USAGE_RENDER_TARGET),
                               &cube.depth));
  cube.width = width, cube.height = height;
  return KOI_SUCCESS;
}

static koi_result cube_draw(koi_texture *target, int width, int height, float t) {
  koi_f32_4x4 model = koi_mul(rotate_x(0.5f), rotate_y(t * 1.0471976f)); /* a turn every 6 s */
  CubeMatrices m = {koi_mul(camera(0.8f, (float)width / (float)height, 0.1f, 10.0f, 3.2f), model), model};
  RETURN_IF(koi_memcpy(cube.matrices, &m, sizeof m));
  return koi_draw(cube_vs, cube_fs,
                  koi_draw_config(.color = {{target, .clear = 1, .clear_color = BACKGROUND}},
                                  .depth = {cube.depth, .clear = 1, .clear_depth = 1},
                                  .indices = cube.indices, .index_format = KOI_INDEX_UINT16, .index_count = 36,
                                  .cull_mode = KOI_CULL_BACK),
                  (cube.vertices, cube.matrices), ());
}

static void cube_release(void) {
  koi_free(cube.vertices);
  koi_free(cube.indices);
  koi_free(cube.matrices);
  if (cube.depth) koi_texture_destroy(cube.depth);
  memset(&cube, 0, sizeof cube);
}

/* ---- the list */

const example_scene example_scenes[] = {
    {"triangle", "a textured triangle, turning", triangle_init, NULL, triangle_draw, triangle_release},
    {"cube", "a rotating cube: indices, depth, culling and a light", cube_init, cube_prepare, cube_draw, cube_release},
};
const int example_scenes_n = (int)(sizeof example_scenes / sizeof example_scenes[0]);

const example_scene *example_find_scene(const char *name) {
  for (int i = 0; i < example_scenes_n; ++i)
    if (strcmp(example_scenes[i].name, name) == 0) return &example_scenes[i];
  return NULL;
}
