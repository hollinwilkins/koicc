/* A textured triangle: a kernel fills a texture, then a vertex and fragment
 * shader draw a triangle with it into an offscreen texture, which is read
 * back (and saved as a PPM image if a file name is given).
 *
 * This uses cw_texture, CWUA's convenience layer over WebGPU textures:
 * kernels and shaders take the texture's .view. triangle_raw.c draws the
 * same image with WebGPU's own objects. */
#include "common.h"
#include <string.h>

#define W 256
#define H 256

typedef struct {
  cw_f32_2 pos;
  cw_f32_2 uv;
  cw_vertex_field(unorm8x4) color; /* 4 bytes, converted by the GPU */
} Vertex;

typedef struct {
  cw_f32_4 pos __position__; /* clip-space position */
  cw_f32_2 uv;               /* interpolated */
  cw_f32_4 color;
} Varyings;

/* A checkerboard, written by a kernel. */
__compute__ cw_workgroup_size(8, 8, 1)
void checker(__texture_format__(rgba8unorm) cw_storage_texture2d tex) {
  cw_u32_3 g = cw_global_id;
  float c = ((g.x / 8 + g.y / 8) & 1) ? 1.0f : 0.25f;
  cw_storage_texture2d_store(tex, cw_i32_2_make((int)g.x, (int)g.y), cw_f32_4_make(c, c, c, 1.0f));
}

__vertex__ Varyings vs(__vertex__ const Vertex *v, float scale) {
  Varyings o;
  o.pos = cw_f32_4_make(v->pos.x * scale, v->pos.y * scale, 0.0f, 1.0f);
  o.uv = v->uv;
  o.color = cw_vertex_unpack(v->color);
  return o;
}

__fragment__ cw_f32_4 fs(Varyings in, cw_texture2d tex, cw_sampler s) {
  cw_f32_4 t = cw_texture2d_sample(tex, s, in.uv);
  return cw_f32_4_make(t.x * in.color.x, t.y * in.color.y, t.z * in.color.z, 1.0f);
}

int main(int argc, char **argv) {
  CHECK(cw_init_default(NULL));

  cw_texture tex, target;
  CHECK(cw_texture_create(&(cw_texture_desc){.width = 64, .height = 64, .format = WGPUTextureFormat_RGBA8Unorm}, &tex));
  CHECK(cw_launch(checker, cw_dim3_make(8, 8, 1), tex.view));
  CHECK(cw_texture_create(&(cw_texture_desc){.width = W, .height = H, .format = WGPUTextureFormat_RGBA8Unorm}, &target));
  cw_sampler s;
  CHECK(cw_sampler_create(&(WGPUSamplerDescriptor){.magFilter = WGPUFilterMode_Linear, .minFilter = WGPUFilterMode_Linear},
                            &s));

  Vertex verts[3] = {
      {{0.0f, 1.0f}, {0.5f, 0.0f}, {{255, 64, 64, 255}}},
      {{-1.0f, -1.0f}, {0.0f, 1.0f}, {{64, 255, 64, 255}}},
      {{1.0f, -1.0f}, {1.0f, 1.0f}, {{64, 64, 255, 255}}},
  };
  Vertex *dverts;
  CHECK(cw_malloc((void **)&dverts, sizeof verts));
  CHECK(cw_memcpy(dverts, verts, sizeof verts));

  cw_render_pass *pass;
  CHECK(cw_render_pass_begin(&(cw_render_pass_desc){.color = {{.view = target.view, .clear_value = {0.1, 0.1, 0.15, 1}}}},
                               &pass));
  CHECK(cw_draw(pass, vs, fs, cw_draw_config(.vertex_count = 3), (dverts, 0.9f), (tex.view, s)));
  CHECK(cw_render_pass_end(pass));

  static unsigned char img[W * H * 4];
  CHECK(cw_texture_read(img, target, NULL, 0, 0));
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
  CHECK(cw_texture_destroy(tex));
  CHECK(cw_texture_destroy(target));
  CHECK(cw_free(dverts));
  return 0;
}
