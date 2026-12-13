/* A textured triangle: a kernel fills a texture, then a vertex and fragment
 * shader draw a triangle with it into an offscreen texture, which is read
 * back (and saved as a PPM image if a file name is given).
 *
 * This uses the generic API, so it runs on whichever backend koi_init
 * starts (KOI_BACKEND=vulkan, webgpu, metal or gles20 picks one). On OpenGL
 * ES 2.0, whose kernels run on the CPU without textures, the host writes
 * the checkerboard instead. triangle_raw.c draws the same image with
 * WebGPU's own objects. */
#include "common.h"
#include <string.h>

#define W 256
#define H 256

typedef struct {
  koi_f32_2 pos;
  koi_f32_2 uv;
  koi_vertex_field(unorm8x4) color; /* 4 bytes, converted by the GPU */
} Vertex;

typedef struct {
  koi_f32_4 pos __position__; /* clip-space position */
  koi_f32_2 uv;               /* interpolated */
  koi_f32_4 color;
} Varyings;

/* A checkerboard, written by a kernel. */
__compute__ koi_workgroup_size(8, 8, 1)
void checker(__texture_format__(rgba8unorm) koi_storage_texture2d tex) {
  koi_u32_3 g = koi_global_id;
  float c = ((g.x / 8 + g.y / 8) & 1) ? 1.0f : 0.25f;
  koi_storage_texture2d_store(tex, koi_i32_2_make((int)g.x, (int)g.y), koi_f32_4_make(c, c, c, 1.0f));
}

__vertex__ Varyings vs(__vertex__ const Vertex *v, float scale) {
  Varyings o;
  o.pos = koi_f32_4_make(v->pos.x * scale, v->pos.y * scale, 0.0f, 1.0f);
  o.uv = v->uv;
  o.color = koi_vertex_unpack(v->color);
  return o;
}

__fragment__ koi_f32_4 fs(Varyings in, koi_texture2d tex, koi_sampler s) {
  koi_f32_4 t = koi_texture2d_sample(tex, s, in.uv);
  return koi_f32_4_make(t.x * in.color.x, t.y * in.color.y, t.z * in.color.z, 1.0f);
}

int main(int argc, char **argv) {
  CHECK(koi_init(NULL, NULL));

  koi_texture *tex, *target;
  CHECK(koi_texture_create(koi_texture_desc(.width = 64, .height = 64), &tex)); /* rgba8unorm */
  if (koi_kernel_supported(checker) == KOI_SUCCESS) {
    CHECK(koi_launch(checker, koi_dim3_make(8, 8, 1), tex));
  } else {
    static unsigned char px[64 * 64 * 4];
    for (int y = 0; y < 64; ++y)
      for (int x = 0; x < 64; ++x) {
        unsigned char c = ((x / 8 + y / 8) & 1) ? 255 : 64;
        memcpy(px + (y * 64 + x) * 4, (unsigned char[4]){c, c, c, 255}, 4);
      }
    CHECK(koi_texture_write(tex, 0, 0, px, 0));
  }
  CHECK(koi_texture_create(koi_texture_desc(.width = W, .height = H), &target));
  koi_sampler s;
  CHECK(koi_sampler_create(koi_sampler_desc(.mag_filter = KOI_FILTER_LINEAR, .min_filter = KOI_FILTER_LINEAR), &s));

  Vertex verts[3] = {
      {{0.0f, 1.0f}, {0.5f, 0.0f}, {{255, 64, 64, 255}}},
      {{-1.0f, -1.0f}, {0.0f, 1.0f}, {{64, 255, 64, 255}}},
      {{1.0f, -1.0f}, {1.0f, 1.0f}, {{64, 64, 255, 255}}},
  };
  koi_dptr(Vertex) dverts;
  CHECK(koi_malloc(&dverts, sizeof verts));
  CHECK(koi_memcpy(dverts, verts, sizeof verts));

  CHECK(koi_draw(vs, fs, koi_draw_config(.color = {{target, .clear = 1, .clear_color = {0.1, 0.1, 0.15, 1}}}, .vertex_count = 3),
                 (dverts, 0.9f), (tex, s)));

  static unsigned char img[W * H * 4];
  CHECK(koi_texture_read(target, 0, 0, img, 0));
  if (argc > 1) {
    FILE *f = fopen(argv[1], "wb");
    if (!f) { perror(argv[1]); return 1; }
    fprintf(f, "P6\n%d %d\n255\n", W, H);
    for (int i = 0; i < W * H; ++i) fwrite(img + 4 * i, 1, 3, f);
    fclose(f);
  }
  const unsigned char *corner = img, *center = img + ((H / 2) * W + W / 2) * 4;
  if (corner[0] < 25 || corner[0] > 26 || center[0] < 30 || center[1] < 30 || center[2] < 30) {
    printf("triangle: unexpected pixels\n");
    return 1;
  }
  printf("triangle: ok (%s)\n", koi_backend_name(koi_context_get_backend(NULL)));
  koi_sampler_destroy(s);
  koi_texture_destroy(tex);
  koi_texture_destroy(target);
  CHECK(koi_free(dverts));
  return 0;
}
