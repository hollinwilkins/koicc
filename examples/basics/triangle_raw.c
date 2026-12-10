/* triangle.c with WebGPU's own objects: the program creates, views and
 * releases its textures and sampler with WebGPU, and CWUA only launches,
 * draws and copies. Shader parameters are raw WebGPU types with an
 * attribute giving their WGSL type (cw_texture2d and friends are shorthands
 * for the same thing). */
#include "common.h"
#include <string.h>

#define W 256
#define H 256

typedef struct {
  cw_f32_2 pos;
  cw_f32_2 uv;
  cw_vertex_field(unorm8x4) color;
} Vertex;

typedef struct {
  cw_f32_4 pos __position__;
  cw_f32_2 uv;
  cw_f32_4 color;
} Varyings;

__compute__ cw_workgroup_size(8, 8, 1)
void raw_checker(cw_storage_texture_type(2d, rgba8unorm) WGPUTextureView tex) {
  cw_u32_3 g = cw_global_id;
  float c = ((g.x / 8 + g.y / 8) & 1) ? 1.0f : 0.25f;
  cw_storage_texture2d_store(tex, cw_i32_2_make((int)g.x, (int)g.y), cw_f32_4_make(c, c, c, 1.0f));
}

__vertex__ Varyings raw_vs(__vertex__ const Vertex *v, float scale) {
  Varyings o;
  o.pos = cw_f32_4_make(v->pos.x * scale, v->pos.y * scale, 0.0f, 1.0f);
  o.uv = v->uv;
  o.color = cw_vertex_unpack(v->color);
  return o;
}

__fragment__ cw_f32_4 raw_fs(Varyings in, cw_texture_type(2d, f32) WGPUTextureView tex, WGPUSampler s) {
  cw_f32_4 t = cw_texture2d_sample(tex, s, in.uv);
  return cw_f32_4_make(t.x * in.color.x, t.y * in.color.y, t.z * in.color.z, 1.0f);
}

int main(int argc, char **argv) {
  CHECK(cw_init_default(NULL));
  WGPUDevice dev = cw_context_get_device(cw_get_context());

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

  CHECK(cw_launch(raw_checker, cw_dim3_make(8, 8, 1), tex_view));

  Vertex verts[3] = {
      {{0.0f, 1.0f}, {0.5f, 0.0f}, {{255, 64, 64, 255}}},
      {{-1.0f, -1.0f}, {0.0f, 1.0f}, {{64, 255, 64, 255}}},
      {{1.0f, -1.0f}, {1.0f, 1.0f}, {{64, 64, 255, 255}}},
  };
  Vertex *dverts;
  CHECK(cw_malloc((void **)&dverts, sizeof verts));
  CHECK(cw_memcpy(dverts, verts, sizeof verts));

  /* A raw view needs its format (and sample count, if not 1). */
  cw_render_pass *pass;
  CHECK(cw_render_pass_begin(&(cw_render_pass_desc){.color = {{.view = target_view,
                                                                .format = WGPUTextureFormat_RGBA8Unorm,
                                                                .clear_value = {0.1, 0.1, 0.15, 1}}}},
                             &pass));
  CHECK(cw_draw(pass, raw_vs, raw_fs, cw_draw_config(.vertex_count = 3), (dverts, 0.9f), (tex_view, s)));
  CHECK(cw_render_pass_end(pass));

  static unsigned char img[W * H * 4];
  CHECK(cw_memcpy_from_texture(img, &(WGPUTexelCopyTextureInfo){.texture = target}, NULL, 0, 0));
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
  CHECK(cw_free(dverts));
  return 0;
}
