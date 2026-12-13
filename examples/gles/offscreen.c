/* The OpenGL ES 2.0 API (koigles20_), offscreen: a context of Koi's own
 * (headless EGL; ANGLE on macOS; WebGL 1 on the web), whose kernels run on
 * the CPU while draws run on GLES.
 *
 * A kernel (on the CPU) lays out a ribbon of vertices; __koigles20_ shaders
 * draw it as a triangle strip of hardware attributes, sampling a repeating
 * checkerboard through a GL texture name, alpha-blended over a cleared
 * koigles20_texture. The result is written as image.ppm if a file name is
 * given. window.c draws into a window of the program's own instead.
 *   make CC=koicc && ./offscreen      (macOS: KOI_ANGLE_DIR=<ANGLE's dylibs>) */
#include <koi.h>
#include <math.h>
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

/* GL's values (koi.h doesn't include GLES headers). */
enum { GL_TRIANGLE_STRIP = 0x0005, GL_LINEAR = 0x2601, GL_REPEAT = 0x2901 };

enum { SEGMENTS = 32, VERTS = 2 * (SEGMENTS + 1) };

typedef struct {
  koi_f32_2 pos;
  koi_f32_2 uv;
} Vertex;

typedef struct {
  koi_f32_4 pos __position__;
  koi_f32_2 uv;
} Varyings;

/* A wavy ribbon across the target: vertex 2i on top, 2i + 1 below. */
__compute__ koi_workgroup_size(64, 1, 1)
void ribbon(Vertex *v, float phase) {
  unsigned i = koi_global_id.x;
  if (i >= VERTS) return;
  float t = (float)(i / 2) / (float)SEGMENTS;
  float y = 0.3f * sinf(6.2831853f * t + phase) + ((i % 2) ? -0.25f : 0.25f);
  v[i].pos = koi_f32_2_make(-0.9f + 1.8f * t, y);
  v[i].uv = koi_f32_2_make(4.0f * t, (i % 2) ? 1.0f : 0.0f);
}

__koigles20_vertex__ Varyings vs(__vertex__ const Vertex *v) {
  Varyings o;
  o.pos = koi_f32_4_make(v->pos.x, v->pos.y, 0.0f, 1.0f);
  o.uv = v->uv;
  return o;
}

__koigles20_fragment__ koi_f32_4 fs(Varyings in, koigles20_texture2d t, koi_sampler s) {
  koi_f32_4 c = koi_texture2d_sample(t, s, in.uv);
  return koi_f32_4_make(c.x, c.y, c.z, 0.75f);
}

int main(int argc, char **argv) {
  koi_context *ctx;
  CHECK(koigles20_init(&ctx));
  printf("offscreen: %s\n", koi_backend_name(koi_context_get_backend(ctx)));

  /* A checkerboard (a power of two on a side, so it can repeat). */
  enum { T = 8 };
  static unsigned char px[T * T * 4];
  for (int y = 0; y < T; ++y)
    for (int x = 0; x < T; ++x) {
      unsigned char *p = px + (y * T + x) * 4, on = ((x / 4 + y / 4) & 1) != 0;
      p[0] = on ? 255 : 40, p[1] = on ? 200 : 40, p[2] = on ? 0 : 160, p[3] = 255;
    }
  koigles20_texture checker, rt;
  CHECK(koigles20_texture_create(koigles20_texture_desc(.width = T, .height = T), &checker)); /* GL_RGBA */
  CHECK(koigles20_texture_write(&checker, 0, 0, px));
  koigles20_sampler repeat;
  CHECK(koigles20_sampler_create(koigles20_sampler_desc(.min_filter = GL_LINEAR, .mag_filter = GL_LINEAR,
                                                        .wrap_s = GL_REPEAT, .wrap_t = GL_REPEAT),
                                 &repeat));

  enum { W = 128, H = 128 };
  CHECK(koigles20_texture_create(koigles20_texture_desc(.width = W, .height = H), &rt));

  koi_dptr(Vertex) verts;
  CHECK(koi_malloc(&verts, VERTS * sizeof(Vertex)));
  CHECK(koi_launch(ribbon, koi_dim3_make((VERTS + 63) / 64, 1, 1), verts, 0.5f)); /* on the CPU */
  CHECK(koigles20_draw(vs, fs,
                       koigles20_draw_config(.color = {{rt.texture, .clear = 1, .clear_color = {0.1f, 0.1f, 0.1f, 1}}},
                                             .vertex_count = VERTS, .primitive = GL_TRIANGLE_STRIP,
                                             .blend = koigles20_blend_alpha),
                       (verts), (koigles20_texture_name(checker.texture), (koi_sampler)repeat)));

  static unsigned char img[W * H * 4];
  CHECK(koigles20_texture_read(&rt, 0, img));
  int covered = 0; /* pixels other than the background, the corner's 0.1 (25 or 26) */
  for (int i = 0; i < W * H; ++i) covered += img[i * 4] != img[0] || img[i * 4 + 2] != img[2];
  if (argc > 1) {
    FILE *f = fopen(argv[1], "wb");
    if (!f) { perror(argv[1]); return 1; }
    fprintf(f, "P6\n%d %d\n255\n", W, H);
    for (int i = 0; i < W * H; ++i) fwrite(img + 4 * i, 1, 3, f);
    fclose(f);
  }
  const unsigned char *corner = img;
  if (corner[0] < 25 || corner[0] > 26 || covered < W * H / 5 || covered > W * H * 3 / 4) {
    printf("offscreen: unexpected pixels (%d covered)\n", covered);
    return 1;
  }
  printf("offscreen: ok, the ribbon covers %d%% of the target\n", covered * 100 / (W * H));
  CHECK(koi_free(verts));
  koigles20_sampler_destroy(repeat);
  koigles20_texture_destroy(&checker);
  koigles20_texture_destroy(&rt);
  koi_context_destroy(ctx);
  return 0;
}
