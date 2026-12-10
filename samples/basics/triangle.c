/* A textured triangle: a kernel fills a texture, then a vertex and fragment
 * shader draw a triangle with it into an offscreen texture, which is read
 * back (and saved as a PPM image if a file name is given). */
#include "common.h"
#include <string.h>

#define W 256
#define H 256

typedef struct {
  cwua_float2 pos;
  cwua_float2 uv;
  cwua_vertex_field(unorm8x4) color; /* 4 bytes, converted by the GPU */
} Vertex;

typedef struct {
  cwua_float4 pos __position__; /* clip-space position */
  cwua_float2 uv;               /* interpolated */
  cwua_float4 color;
} Varyings;

/* A checkerboard, written by a kernel. */
__compute__ cwua_workgroup_size(8, 8, 1)
void checker(__texture_format__(rgba8unorm) cwua_storage_texture2d tex) {
  cwua_uint3 g = cwua_global_id;
  float c = ((g.x / 8 + g.y / 8) & 1) ? 1.0f : 0.25f;
  cwua_storage_texture2d_store(tex, cwua_int2_make((int)g.x, (int)g.y), cwua_float4_make(c, c, c, 1.0f));
}

__vertex__ Varyings vs(__vertex__ const Vertex *v, float scale) {
  Varyings o;
  o.pos = cwua_float4_make(v->pos.x * scale, v->pos.y * scale, 0.0f, 1.0f);
  o.uv = v->uv;
  o.color = cwua_vertex_unpack(v->color);
  return o;
}

__fragment__ cwua_float4 fs(Varyings in, cwua_texture2d tex, cwua_sampler s) {
  cwua_float4 t = cwua_texture2d_sample(tex, s, in.uv);
  return cwua_float4_make(t.x * in.color.x, t.y * in.color.y, t.z * in.color.z, 1.0f);
}

int main(int argc, char **argv) {
  CHECK(cwua_init_default(NULL));

  cwua_texture tex, target;
  CHECK(cwua_texture_create(&(cwua_texture_desc){.width = 64, .height = 64, .format = WGPUTextureFormat_RGBA8Unorm}, &tex));
  CHECK(cwua_launch(checker, cwua_dim3_make(8, 8, 1), tex));
  CHECK(cwua_texture_create(&(cwua_texture_desc){.width = W, .height = H, .format = WGPUTextureFormat_RGBA8Unorm}, &target));
  cwua_sampler s;
  CHECK(cwua_sampler_create(&(WGPUSamplerDescriptor){.magFilter = WGPUFilterMode_Linear, .minFilter = WGPUFilterMode_Linear},
                            &s));

  Vertex verts[3] = {
      {{0.0f, 1.0f}, {0.5f, 0.0f}, {{255, 64, 64, 255}}},
      {{-1.0f, -1.0f}, {0.0f, 1.0f}, {{64, 255, 64, 255}}},
      {{1.0f, -1.0f}, {1.0f, 1.0f}, {{64, 64, 255, 255}}},
  };
  Vertex *dverts;
  CHECK(cwua_malloc((void **)&dverts, sizeof verts));
  CHECK(cwua_memcpy(dverts, verts, sizeof verts));

  cwua_render_pass *pass;
  CHECK(cwua_render_pass_begin(&(cwua_render_pass_desc){.color = {{.texture = target, .clear_value = {0.1, 0.1, 0.15, 1}}}},
                               &pass));
  CHECK(cwua_draw(pass, vs, fs, cwua_draw_config(.vertex_count = 3), (dverts, 0.9f), (tex, s)));
  CHECK(cwua_render_pass_end(pass));

  static unsigned char img[W * H * 4];
  CHECK(cwua_memcpy_from_texture(img, target, NULL, 0, 0));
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
  CHECK(cwua_sampler_destroy(s));
  CHECK(cwua_texture_destroy(tex));
  CHECK(cwua_texture_destroy(target));
  CHECK(cwua_free(dverts));
  return 0;
}
