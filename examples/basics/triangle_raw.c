/* triangle.c with WebGPU's own objects: the program creates, views and
 * releases its textures and sampler with WebGPU, and Koi only launches,
 * draws and copies. Shader parameters are raw WebGPU types with an
 * attribute giving their WGSL type (koiw_texture2d and friends are shorthands
 * for the same thing). */
#include "common.h"
#include <string.h>

#define W 256
#define H 256

typedef struct {
  koi_f32_2 pos;
  koi_f32_2 uv;
  koi_vertex_field(unorm8x4) color;
} Vertex;

typedef struct {
  koi_f32_4 pos __position__;
  koi_f32_2 uv;
  koi_f32_4 color;
} Varyings;

__compute__ koi_workgroup_size(8, 8, 1)
void raw_checker(koi_storage_texture_type(2d, rgba8unorm) WGPUTextureView tex) {
  koi_u32_3 g = koi_global_id;
  float c = ((g.x / 8 + g.y / 8) & 1) ? 1.0f : 0.25f;
  koi_storage_texture2d_store(tex, koi_i32_2_make((int)g.x, (int)g.y), koi_f32_4_make(c, c, c, 1.0f));
}

__vertex__ Varyings raw_vs(__vertex__ const Vertex *v, float scale) {
  Varyings o;
  o.pos = koi_f32_4_make(v->pos.x * scale, v->pos.y * scale, 0.0f, 1.0f);
  o.uv = v->uv;
  o.color = koi_vertex_unpack(v->color);
  return o;
}

__fragment__ koi_f32_4 raw_fs(Varyings in, koi_texture_type(2d, f32) WGPUTextureView tex, WGPUSampler s) {
  koi_f32_4 t = koi_texture2d_sample(tex, s, in.uv);
  return koi_f32_4_make(t.x * in.color.x, t.y * in.color.y, t.z * in.color.z, 1.0f);
}

int main(int argc, char **argv) {
  CHECK(koiw_init(NULL)); /* a WebGPU context: this example uses its koiw_ textures */
  WGPUDevice dev = koiw_context_get_device(koi_get_context());

  WGPUTextureDescriptor td = WGPU_TEXTURE_DESCRIPTOR_INIT;
  td.size = (WGPUExtent3D){64, 64, 1};
  td.format = WGPUTextureFormat_RGBA8Unorm;
  td.usage = WGPUTextureUsage_StorageBinding | WGPUTextureUsage_TextureBinding;
  WGPUTexture tex = wgpuDeviceCreateTexture(dev, &td);
  WGPUTextureView tex_view = wgpuTextureCreateView(tex, NULL);
  td.size = (WGPUExtent3D){W, H, 1};
  td.usage = WGPUTextureUsage_RenderAttachment | WGPUTextureUsage_CopySrc;
  WGPUTexture target = wgpuDeviceCreateTexture(dev, &td);
  WGPUTextureView target_view = wgpuTextureCreateView(target, NULL);
  WGPUSamplerDescriptor sd = WGPU_SAMPLER_DESCRIPTOR_INIT;
  sd.magFilter = WGPUFilterMode_Linear;
  sd.minFilter = WGPUFilterMode_Linear;
  WGPUSampler s = wgpuDeviceCreateSampler(dev, &sd);

  CHECK(koi_launch(raw_checker, koi_dim3_make(8, 8, 1), tex_view));

  Vertex verts[3] = {
      {{0.0f, 1.0f}, {0.5f, 0.0f}, {{255, 64, 64, 255}}},
      {{-1.0f, -1.0f}, {0.0f, 1.0f}, {{64, 255, 64, 255}}},
      {{1.0f, -1.0f}, {1.0f, 1.0f}, {{64, 64, 255, 255}}},
  };
  koi_dptr(Vertex) dverts;
  CHECK(koi_malloc(&dverts, sizeof verts));
  CHECK(koi_memcpy(dverts, verts, sizeof verts));

  /* A raw view needs its format (and sample count, if not 1). */
  CHECK(koiw_texture_clear(target_view, (WGPUColor){0.1, 0.1, 0.15, 1}));
  CHECK(koiw_draw(raw_vs, raw_fs, koiw_draw_config(.color = {{.view = target_view, .format = WGPUTextureFormat_RGBA8Unorm}}, .vertex_count = 3), (dverts, 0.9f), (tex_view, s)));

  static unsigned char img[W * H * 4];
  CHECK(koiw_memcpy_from_texture(img, &(WGPUTexelCopyTextureInfo){.texture = target}, NULL, 0, 0));
  if (argc > 1) {
    FILE *f = fopen(argv[1], "wb");
    if (!f) { perror(argv[1]); return 1; }
    fprintf(f, "P6\n%d %d\n255\n", W, H);
    for (int i = 0; i < W * H; ++i) fwrite(img + 4 * i, 1, 3, f);
    fclose(f);
  }
  const unsigned char *corner = img, *center = img + ((H / 2) * W + W / 2) * 4;
  if (corner[0] < 25 || corner[0] > 26 || center[0] < 30 || center[1] < 30 || center[2] < 30) {
    printf("triangle_raw: unexpected pixels\n");
    return 1;
  }
  printf("triangle_raw: ok\n");
  wgpuSamplerRelease(s);
  wgpuTextureViewRelease(target_view);
  wgpuTextureRelease(target);
  wgpuTextureViewRelease(tex_view);
  wgpuTextureRelease(tex);
  CHECK(koi_free(dverts));
  return 0;
}
