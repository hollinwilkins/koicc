/* Textures in kernels: storage texture writes and reads, loads, sampling
 * with explicit levels, integer and depth textures, arrays, views of mip
 * levels and layers, copies with padded rows and through device memory,
 * and the errors for textures that do not fit their parameter. */
#include "../include/check.h"
#include <math.h>
#include <stdint.h>
#include <string.h>

#define N 8

/* Writes a gradient into a storage texture. */
__compute__ cwua_workgroup_size(8, 8, 1) void fill(__texture_format__(rgba8unorm) cwua_storage_texture2d out) {
  cwua_uint3 g = cwua_global_id;
  cwua_float4 c = cwua_float4_make((float)g.x / 7.0f, (float)g.y / 7.0f, 0.0f, 1.0f);
  cwua_storage_texture2d_store(out, cwua_int2_make((int)g.x, (int)g.y), c);
}

/* Read-write storage texture: doubles each texel. */
__compute__ cwua_workgroup_size(8, 8, 1) void twice(__texture_format__(r32float) cwua_storage_texture2d t) {
  cwua_int2 p = cwua_int2_make((int)cwua_global_id.x, (int)cwua_global_id.y);
  cwua_float4 v = cwua_storage_texture2d_load(t, p);
  cwua_storage_texture2d_store(t, p, cwua_float4_make(v.x * 2.0f, 0.0f, 0.0f, 1.0f));
}

/* Loads and samples into a buffer; textures passed on to a device function. */
__device__ cwua_float4 at(cwua_texture2d t, int x, int y) { return cwua_texture2d_load(t, cwua_int2_make(x, y), 0); }
__compute__ cwua_workgroup_size(1, 1, 1) void probe(cwua_texture2d t, cwua_sampler s, float *out) {
  cwua_float4 a = at(t, 7, 0);
  cwua_float4 b = cwua_texture2d_sample_level(t, s, cwua_float2_make(0.5f / 8.0f, 7.5f / 8.0f), 0.0f);
  cwua_uint2 d = cwua_texture2d_dimensions(t);
  out[0] = a.x;
  out[1] = b.y;
  out[2] = (float)d.x;
  out[3] = (float)cwua_texture2d_num_levels(t);
}

__compute__ cwua_workgroup_size(1, 1, 1) void probe_int(cwua_utexture2d u, cwua_itexture2d_array a, int *out) {
  out[0] = (int)cwua_utexture2d_load(u, cwua_int2_make(1, 0), 0).x;
  out[1] = cwua_itexture2d_array_load(a, cwua_int2_make(0, 0), 1, 0).x;
  out[2] = (int)cwua_itexture2d_array_num_layers(a);
}

__compute__ cwua_workgroup_size(1, 1, 1) void probe_depth(cwua_depth_texture2d d, cwua_sampler_comparison s, float *out) {
  out[0] = cwua_depth_texture2d_load(d, cwua_int2_make(0, 0), 0);
  out[1] = cwua_depth_texture2d_sample_compare_level(d, s, cwua_float2_make(0.5f, 0.5f), 0.75f);
  out[2] = cwua_depth_texture2d_sample_compare_level(d, s, cwua_float2_make(0.5f, 0.5f), 0.25f);
}

int main(void) {
  OK(cwua_init_default(NULL));

  /* Storage write, then readback with padded rows. */
  cwua_texture t;
  OK(cwua_texture_create(&(cwua_texture_desc){.width = N, .height = N, .format = WGPUTextureFormat_RGBA8Unorm,
                                              .mip_levels = 2},
                         &t));
  cwua_texture level0, level1;
  OK(cwua_texture_view(t, &(cwua_texture_view_desc){.mip_level_count = 1}, &level0));
  OK(cwua_texture_view(t, &(cwua_texture_view_desc){.base_mip_level = 1}, &level1));
  OK(cwua_launch(fill, cwua_dim3_make(1, 1, 1), level0));
  unsigned char img[N * 40];
  memset(img, 0xee, sizeof img);
  OK(cwua_memcpy_from_texture(img, t, NULL, 40, 0)); /* rows 40 bytes apart */
  CHECK(img[0] == 0 && img[1] == 0 && img[3] == 255);
  CHECK(img[7 * 4] == 255 && img[7 * 4 + 1] == 0);
  CHECK(img[7 * 40 + 1] == 255);
  CHECK(img[32] == 0xee); /* padding untouched */

  /* Sub-region copies into the second mip level (4x4) and back. */
  unsigned char lvl[4 * 4 * 4];
  for (int i = 0; i < 64; ++i) lvl[i] = (unsigned char)i;
  OK(cwua_memcpy_to_texture(t, &(cwua_texture_region){.mip_level = 1}, lvl, 0, 0));
  unsigned char part[2 * 2 * 4];
  OK(cwua_memcpy_from_texture(part, level1, &(cwua_texture_region){.x = 1, .y = 2, .width = 2, .height = 2}, 0, 0));
  CHECK(part[0] == (2 * 4 + 1) * 4 && part[8] == (3 * 4 + 1) * 4 && part[15] == (3 * 4 + 2) * 4 + 3);

  /* Through device memory: texture -> buffer (256-byte rows) -> texture. */
  unsigned char *dev;
  OK(cwua_malloc((void **)&dev, 256 * N));
  OK(cwua_memcpy_from_texture(dev, level0, NULL, 256, 0));
  unsigned char row[256 * 2];
  OK(cwua_memcpy(row, dev, sizeof row));
  CHECK(row[7 * 4] == 255 && row[256 + 1] >= 36 && row[256 + 1] <= 37); /* y = 1: 1/7 * 255 = 36.4 */
  cwua_texture t2;
  OK(cwua_texture_create(&(cwua_texture_desc){.width = N, .height = N, .format = WGPUTextureFormat_RGBA8Unorm}, &t2));
  OK(cwua_memcpy_to_texture(t2, NULL, dev, 256, 0));
  EXPECT(CWUA_ERROR_INVALID_VALUE, cwua_memcpy_to_texture(t2, NULL, dev, 32, 0));

  /* Loads, sampling at level 0 and queries. */
  cwua_sampler s;
  OK(cwua_sampler_create(NULL, &s));
  float *out, o[4];
  OK(cwua_malloc((void **)&out, 64));
  OK(cwua_launch(probe, cwua_dim3_make(1, 1, 1), t2, s, out));
  OK(cwua_memcpy(o, out, sizeof o));
  CHECK(o[0] == 1.0f && o[1] == 1.0f && o[2] == 8.0f && o[3] == 1.0f);

  /* Read-write storage texture. */
  cwua_texture f;
  OK(cwua_texture_create(&(cwua_texture_desc){.width = N, .height = N, .format = WGPUTextureFormat_R32Float}, &f));
  float fv[N * N];
  for (int i = 0; i < N * N; ++i) fv[i] = (float)i;
  OK(cwua_memcpy_to_texture(f, NULL, fv, 0, 0));
  cwua_result rw = cwua_launch(twice, cwua_dim3_make(1, 1, 1), f);
  if (rw == CWUA_SUCCESS) {
    OK(cwua_memcpy_from_texture(fv, f, NULL, 0, 0));
    for (int i = 0; i < N * N; ++i) CHECK(fv[i] == 2.0f * (float)i);
  } else {
    /* read-write storage textures need the readonly_and_readwrite_storage_textures WGSL feature */
    printf("read-write storage textures unavailable: %s\n", cwua_get_error_string());
  }

  /* Integer textures, and a layer of an array. */
  cwua_texture u, a;
  OK(cwua_texture_create(&(cwua_texture_desc){.width = 2, .height = 1, .format = WGPUTextureFormat_R32Uint}, &u));
  OK(cwua_texture_create(&(cwua_texture_desc){.width = 1, .height = 1, .depth_or_layers = 3, .format = WGPUTextureFormat_R32Sint},
                         &a));
  unsigned uv[2] = {5, 7};
  int av[3] = {-1, -2, -3};
  OK(cwua_memcpy_to_texture(u, NULL, uv, 0, 0));
  OK(cwua_memcpy_to_texture(a, NULL, av, 0, 0));
  int *iout, io[3];
  OK(cwua_malloc((void **)&iout, 16));
  OK(cwua_launch(probe_int, cwua_dim3_make(1, 1, 1), u, a, iout));
  OK(cwua_memcpy(io, iout, sizeof io));
  CHECK(io[0] == 7 && io[1] == -2 && io[2] == 3);
  /* A view of layers 1-2 of the array. */
  cwua_texture a12;
  OK(cwua_texture_view(a, &(cwua_texture_view_desc){.base_array_layer = 1}, &a12));
  OK(cwua_launch(probe_int, cwua_dim3_make(1, 1, 1), u, a12, iout));
  OK(cwua_memcpy(io, iout, sizeof io));
  CHECK(io[1] == -3 && io[2] == 2);
  EXPECT(CWUA_ERROR_INVALID_VALUE, cwua_texture_destroy(a)); /* still has a view */
  OK(cwua_texture_destroy(a12));

  /* Depth texture with a comparison sampler. */
  cwua_texture d;
  OK(cwua_texture_create(&(cwua_texture_desc){.width = 4, .height = 4, .format = WGPUTextureFormat_Depth32Float}, &d));
  /* Depth32Float cannot be written by copies: clear it in a render pass. */
  cwua_render_pass *pass;
  OK(cwua_render_pass_begin(
      &(cwua_render_pass_desc){.depth_stencil = &(cwua_depth_stencil_attachment){.texture = d, .depth_clear_value = 0.5f}},
      &pass));
  OK(cwua_render_pass_end(pass));
  cwua_sampler cmp;
  OK(cwua_sampler_create(&(WGPUSamplerDescriptor){.compare = WGPUCompareFunction_Less}, &cmp));
  OK(cwua_launch(probe_depth, cwua_dim3_make(1, 1, 1), d, cmp, out));
  OK(cwua_memcpy(o, out, 3 * sizeof(float)));
  CHECK(o[0] == 0.5f && o[1] == 0.0f && o[2] == 1.0f); /* passes when ref < texel */

  /* Textures and samplers that do not fit the parameter. */
  EXPECT(CWUA_ERROR_INVALID_VALUE, cwua_launch(probe, cwua_dim3_make(1, 1, 1), u, s, out));   /* uint as float */
  EXPECT(CWUA_ERROR_INVALID_VALUE, cwua_launch(probe, cwua_dim3_make(1, 1, 1), t2, cmp, out)); /* comparison */
  EXPECT(CWUA_ERROR_INVALID_VALUE, cwua_launch(probe_depth, cwua_dim3_make(1, 1, 1), t2, cmp, out));
  EXPECT(CWUA_ERROR_INVALID_VALUE, cwua_launch(fill, cwua_dim3_make(1, 1, 1), f)); /* format */
  EXPECT(CWUA_ERROR_INVALID_VALUE, cwua_launch(probe, cwua_dim3_make(1, 1, 1), NULL, s, out));
  CHECK(strstr(cwua_get_error_string(), "NULL"));

  /* Formats that need a feature fail cleanly without it. */
  cwua_texture bc;
  cwua_result r = cwua_texture_create(&(cwua_texture_desc){.width = 4, .height = 4, .format = WGPUTextureFormat_BC1RGBAUnorm}, &bc);
  CHECK(r == CWUA_SUCCESS || r == CWUA_ERROR_UNSUPPORTED);
  if (r == CWUA_SUCCESS) {
    unsigned char block[8] = {0};
    OK(cwua_memcpy_to_texture(bc, NULL, block, 0, 0));
    OK(cwua_texture_destroy(bc));
  }

  /* Wrapping a texture the program created. */
  WGPUTextureDescriptor td = WGPU_TEXTURE_DESCRIPTOR_INIT;
  td.size = (WGPUExtent3D){4, 4, 1};
  td.format = WGPUTextureFormat_RGBA8Unorm;
  td.usage = WGPUTextureUsage_CopyDst | WGPUTextureUsage_CopySrc | WGPUTextureUsage_TextureBinding;
  WGPUTexture raw = wgpuDeviceCreateTexture(cwua_context_get_device(cwua_get_context()), &td);
  cwua_texture w;
  OK(cwua_texture_wrap(raw, &w));
  CHECK(cwua_texture_get_texture(w) == raw && cwua_texture_get_format(w) == WGPUTextureFormat_RGBA8Unorm);
  unsigned px[16] = {0x11223344};
  OK(cwua_memcpy_to_texture(w, NULL, px, 0, 0));
  unsigned back[16];
  OK(cwua_memcpy_from_texture(back, w, NULL, 0, 0));
  CHECK(back[0] == 0x11223344);
  OK(cwua_texture_destroy(w));
  wgpuTextureRelease(raw);

  OK(cwua_device_synchronize());
  OK(cwua_texture_destroy(level0));
  OK(cwua_texture_destroy(level1));
  OK(cwua_texture_destroy(t));
  cwua_context_destroy(cwua_get_context());
  printf("textures ok\n");
  return 0;
}
