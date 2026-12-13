/* A textured triangle: a kernel fills a texture, then a vertex and fragment
 * shader draw a triangle with it into an offscreen texture, which is read
 * back (and saved as a PPM image if a file name is given).
 *
 * This uses koiw_texture, Koi's convenience layer over WebGPU textures:
 * kernels and shaders take the texture's .view. triangle_raw.c draws the
 * same image with WebGPU's own objects. */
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
void checker(__texture_format__(rgba8unorm) koiw_storage_texture2d tex) {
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

__fragment__ koi_f32_4 fs(Varyings in, koiw_texture2d tex, koiw_sampler s) {
  koi_f32_4 t = koi_texture2d_sample(tex, s, in.uv);
  return koi_f32_4_make(t.x * in.color.x, t.y * in.color.y, t.z * in.color.z, 1.0f);
}

int main(int argc, char **argv) {
  CHECK(koiw_init(NULL)); /* a WebGPU context: this example uses its koiw_ textures */

  koiw_texture tex, target;
  CHECK(koiw_texture_create(&(koiw_texture_desc){.width = 64, .height = 64, .format = WGPUTextureFormat_RGBA8Unorm}, &tex));
  CHECK(koi_launch(checker, koi_dim3_make(8, 8, 1), tex.view));
  CHECK(koiw_texture_create(&(koiw_texture_desc){.width = W, .height = H, .format = WGPUTextureFormat_RGBA8Unorm}, &target));
  koiw_sampler s;
  CHECK(koiw_sampler_create(&(WGPUSamplerDescriptor){.magFilter = WGPUFilterMode_Linear, .minFilter = WGPUFilterMode_Linear},
                            &s));

  Vertex verts[3] = {
      {{0.0f, 1.0f}, {0.5f, 0.0f}, {{255, 64, 64, 255}}},
      {{-1.0f, -1.0f}, {0.0f, 1.0f}, {{64, 255, 64, 255}}},
      {{1.0f, -1.0f}, {1.0f, 1.0f}, {{64, 64, 255, 255}}},
  };
  koi_dptr(Vertex) dverts;
  CHECK(koi_malloc(&dverts, sizeof verts));
  CHECK(koi_memcpy(dverts, verts, sizeof verts));

  CHECK(koiw_texture_clear(target.view, (WGPUColor){0.1, 0.1, 0.15, 1}));
  CHECK(koiw_draw(vs, fs, koiw_draw_config(.color = {{.view = target.view}}, .vertex_count = 3), (dverts, 0.9f), (tex.view, s)));

  static unsigned char img[W * H * 4];
  CHECK(koiw_texture_read(img, target, NULL, 0, 0));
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
  printf("triangle: ok\n");
  wgpuSamplerRelease(s);
  CHECK(koiw_texture_destroy(tex));
  CHECK(koiw_texture_destroy(target));
  CHECK(koi_free(dverts));
  return 0;
}
