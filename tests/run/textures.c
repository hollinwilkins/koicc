/* Textures in kernels: storage texture writes and reads, loads, sampling
 * with explicit levels, integer and depth textures, arrays, views of mip
 * levels and layers, copies with padded rows and through device memory,
 * and the errors for textures that do not fit their parameter. */
#include "cwtest.h"
#include <math.h>
#include <stdint.h>
#include <string.h>

#define N 8

/* Writes a gradient into a storage texture. */
__compute__ cw_workgroup_size(8, 8, 1) void fill_texture(__texture_format__(rgba8unorm) cw_storage_texture2d out) {
  cw_uint3 g = cw_global_id;
  cw_float4 c = cw_float4_make((float)g.x / 7.0f, (float)g.y / 7.0f, 0.0f, 1.0f);
  cw_storage_texture2d_store(out, cw_int2_make((int)g.x, (int)g.y), c);
}

/* Read-write storage texture: doubles each texel. */
__compute__ cw_workgroup_size(8, 8, 1) void twice(__texture_format__(r32float) cw_storage_texture2d t) {
  cw_int2 p = cw_int2_make((int)cw_global_id.x, (int)cw_global_id.y);
  cw_float4 v = cw_storage_texture2d_load(t, p);
  cw_storage_texture2d_store(t, p, cw_float4_make(v.x * 2.0f, 0.0f, 0.0f, 1.0f));
}

/* Loads and samples into a buffer; textures passed on to a device function. */
__device__ cw_float4 at(cw_texture2d t, int x, int y) { return cw_texture2d_load(t, cw_int2_make(x, y), 0); }
__compute__ cw_workgroup_size(1, 1, 1) void probe(cw_texture2d t, cw_sampler s, float *out) {
  cw_float4 a = at(t, 7, 0);
  cw_float4 b = cw_texture2d_sample_level(t, s, cw_float2_make(0.5f / 8.0f, 7.5f / 8.0f), 0.0f);
  cw_uint2 d = cw_texture2d_dimensions(t);
  out[0] = a.x;
  out[1] = b.y;
  out[2] = (float)d.x;
  out[3] = (float)cw_texture2d_num_levels(t);
}

__compute__ cw_workgroup_size(1, 1, 1) void probe_int(cw_utexture2d u, cw_itexture2d_array a, int *out) {
  out[0] = (int)cw_utexture2d_load(u, cw_int2_make(1, 0), 0).x;
  out[1] = cw_itexture2d_array_load(a, cw_int2_make(0, 0), 1, 0).x;
  out[2] = (int)cw_itexture2d_array_num_layers(a);
}

__compute__ cw_workgroup_size(1, 1, 1) void probe_depth(cw_depth_texture2d d, cw_sampler_comparison s, float *out) {
  out[0] = cw_depth_texture2d_load(d, cw_int2_make(0, 0), 0);
  out[1] = cw_depth_texture2d_sample_compare_level(d, s, cw_float2_make(0.5f, 0.5f), 0.75f);
  out[2] = cw_depth_texture2d_sample_compare_level(d, s, cw_float2_make(0.5f, 0.5f), 0.25f);
}

/* An NxN RGBA8 texture filled by fill_texture. */
static cw_texture make_filled(void) {
  cw_texture t;
  OK(cw_texture_create(&(cw_texture_desc){.width = N, .height = N, .format = WGPUTextureFormat_RGBA8Unorm}, &t));
  OK(cw_launch(fill_texture, cw_dim3_make(1, 1, 1), t));
  return t;
}

/* Storage write, readback with padded rows, sub-region copies into the
 * second mip level, and copies through device memory. */
void test_textures_copies(void) {
  cw_texture t;
  OK(cw_texture_create(&(cw_texture_desc){.width = N, .height = N, .format = WGPUTextureFormat_RGBA8Unorm,
                                              .mip_levels = 2},
                         &t));
  cw_texture level0, level1;
  OK(cw_texture_view(t, &(cw_texture_view_desc){.mip_level_count = 1}, &level0));
  OK(cw_texture_view(t, &(cw_texture_view_desc){.base_mip_level = 1}, &level1));
  OK(cw_launch(fill_texture, cw_dim3_make(1, 1, 1), level0));
  unsigned char img[N * 40];
  memset(img, 0xee, sizeof img);
  OK(cw_memcpy_from_texture(img, t, NULL, 40, 0)); /* rows 40 bytes apart */
  CHECK(img[0] == 0 && img[1] == 0 && img[3] == 255);
  CHECK(img[7 * 4] == 255 && img[7 * 4 + 1] == 0);
  CHECK(img[7 * 40 + 1] == 255);
  CHECK(img[32] == 0xee); /* padding untouched */

  /* Sub-region copies into the second mip level (4x4) and back. */
  unsigned char lvl[4 * 4 * 4];
  for (int i = 0; i < 64; ++i) lvl[i] = (unsigned char)i;
  OK(cw_memcpy_to_texture(t, &(cw_texture_region){.mip_level = 1}, lvl, 0, 0));
  unsigned char part[2 * 2 * 4];
  OK(cw_memcpy_from_texture(part, level1, &(cw_texture_region){.x = 1, .y = 2, .width = 2, .height = 2}, 0, 0));
  CHECK(part[0] == (2 * 4 + 1) * 4 && part[8] == (3 * 4 + 1) * 4 && part[15] == (3 * 4 + 2) * 4 + 3);

  /* Through device memory: texture -> buffer (256-byte rows) -> texture. */
  unsigned char *dev;
  OK(cw_malloc((void **)&dev, 256 * N));
  OK(cw_memcpy_from_texture(dev, level0, NULL, 256, 0));
  unsigned char row[256 * 2];
  OK(cw_memcpy(row, dev, sizeof row));
  CHECK(row[7 * 4] == 255 && row[256 + 1] >= 36 && row[256 + 1] <= 37); /* y = 1: 1/7 * 255 = 36.4 */
  cw_texture t2;
  OK(cw_texture_create(&(cw_texture_desc){.width = N, .height = N, .format = WGPUTextureFormat_RGBA8Unorm}, &t2));
  OK(cw_memcpy_to_texture(t2, NULL, dev, 256, 0));
  EXPECT(CW_ERROR_INVALID_VALUE, cw_memcpy_to_texture(t2, NULL, dev, 32, 0));
  unsigned char back[N * N * 4];
  OK(cw_memcpy_from_texture(back, t2, NULL, 0, 0));
  CHECK(back[7 * 4] == 255 && back[7 * N * 4 + 1] == 255);

  OK(cw_free(dev));
  OK(cw_texture_destroy(t2));
  OK(cw_texture_destroy(level0));
  OK(cw_texture_destroy(level1));
  OK(cw_texture_destroy(t));
}

/* Loads, sampling at level 0 and queries. */
void test_textures_sampling(void) {
  cw_texture t = make_filled();
  cw_sampler s;
  OK(cw_sampler_create(NULL, &s));
  float *out, o[4];
  OK(cw_malloc((void **)&out, 64));
  OK(cw_launch(probe, cw_dim3_make(1, 1, 1), t, s, out));
  OK(cw_memcpy(o, out, sizeof o));
  CHECK(o[0] == 1.0f && o[1] == 1.0f && o[2] == 8.0f && o[3] == 1.0f);
  OK(cw_free(out));
  OK(cw_sampler_destroy(s));
  OK(cw_texture_destroy(t));
}

/* Read-write storage texture. */
void test_textures_read_write(void) {
  cw_texture f;
  OK(cw_texture_create(&(cw_texture_desc){.width = N, .height = N, .format = WGPUTextureFormat_R32Float}, &f));
  float fv[N * N];
  for (int i = 0; i < N * N; ++i) fv[i] = (float)i;
  OK(cw_memcpy_to_texture(f, NULL, fv, 0, 0));
  cw_result rw = cw_launch(twice, cw_dim3_make(1, 1, 1), f);
  OK(cw_texture_destroy(f));
  if (rw != CW_SUCCESS) /* they need the readonly_and_readwrite_storage_textures WGSL feature */
    TEST_IGNORE_MESSAGE(cw_get_error_string());
  OK(cw_texture_create(&(cw_texture_desc){.width = N, .height = N, .format = WGPUTextureFormat_R32Float}, &f));
  OK(cw_memcpy_to_texture(f, NULL, fv, 0, 0));
  OK(cw_launch(twice, cw_dim3_make(1, 1, 1), f));
  OK(cw_memcpy_from_texture(fv, f, NULL, 0, 0));
  for (int i = 0; i < N * N; ++i) CHECK(fv[i] == 2.0f * (float)i);
  OK(cw_texture_destroy(f));
}

/* Integer textures, a layer of an array, and a view of its layers 1-2. */
void test_textures_integer_and_arrays(void) {
  cw_texture u, a;
  OK(cw_texture_create(&(cw_texture_desc){.width = 2, .height = 1, .format = WGPUTextureFormat_R32Uint}, &u));
  OK(cw_texture_create(&(cw_texture_desc){.width = 1, .height = 1, .depth_or_layers = 3, .format = WGPUTextureFormat_R32Sint},
                         &a));
  unsigned uv[2] = {5, 7};
  int av[3] = {-1, -2, -3};
  OK(cw_memcpy_to_texture(u, NULL, uv, 0, 0));
  OK(cw_memcpy_to_texture(a, NULL, av, 0, 0));
  int *iout, io[3];
  OK(cw_malloc((void **)&iout, 16));
  OK(cw_launch(probe_int, cw_dim3_make(1, 1, 1), u, a, iout));
  OK(cw_memcpy(io, iout, sizeof io));
  CHECK(io[0] == 7 && io[1] == -2 && io[2] == 3);
  cw_texture a12;
  OK(cw_texture_view(a, &(cw_texture_view_desc){.base_array_layer = 1}, &a12));
  OK(cw_launch(probe_int, cw_dim3_make(1, 1, 1), u, a12, iout));
  OK(cw_memcpy(io, iout, sizeof io));
  CHECK(io[1] == -3 && io[2] == 2);
  EXPECT(CW_ERROR_INVALID_VALUE, cw_texture_destroy(a)); /* still has a view */
  OK(cw_texture_destroy(a12));
  OK(cw_texture_destroy(a));
  OK(cw_texture_destroy(u));
  OK(cw_free(iout));
}

/* Depth texture with a comparison sampler. */
void test_textures_depth_compare(void) {
  cw_texture d;
  OK(cw_texture_create(&(cw_texture_desc){.width = 4, .height = 4, .format = WGPUTextureFormat_Depth32Float}, &d));
  /* Depth32Float cannot be written by copies: clear it in a render pass. */
  cw_render_pass *pass;
  OK(cw_render_pass_begin(
      &(cw_render_pass_desc){.depth_stencil = &(cw_depth_stencil_attachment){.texture = d, .depth_clear_value = 0.5f}},
      &pass));
  OK(cw_render_pass_end(pass));
  cw_sampler cmp;
  OK(cw_sampler_create(&(WGPUSamplerDescriptor){.compare = WGPUCompareFunction_Less}, &cmp));
  float *out, o[3];
  OK(cw_malloc((void **)&out, 16));
  OK(cw_launch(probe_depth, cw_dim3_make(1, 1, 1), d, cmp, out));
  OK(cw_memcpy(o, out, sizeof o));
  CHECK(o[0] == 0.5f && o[1] == 0.0f && o[2] == 1.0f); /* passes when ref < texel */
  OK(cw_free(out));
  OK(cw_sampler_destroy(cmp));
  OK(cw_texture_destroy(d));
}

/* Textures and samplers that do not fit the parameter. */
void test_textures_mismatched_parameters(void) {
  cw_texture t = make_filled(), u, f;
  OK(cw_texture_create(&(cw_texture_desc){.width = 2, .height = 1, .format = WGPUTextureFormat_R32Uint}, &u));
  OK(cw_texture_create(&(cw_texture_desc){.width = N, .height = N, .format = WGPUTextureFormat_R32Float}, &f));
  cw_sampler s, cmp;
  OK(cw_sampler_create(NULL, &s));
  OK(cw_sampler_create(&(WGPUSamplerDescriptor){.compare = WGPUCompareFunction_Less}, &cmp));
  float *out;
  OK(cw_malloc((void **)&out, 64));
  EXPECT(CW_ERROR_INVALID_VALUE, cw_launch(probe, cw_dim3_make(1, 1, 1), u, s, out));  /* uint as float */
  EXPECT(CW_ERROR_INVALID_VALUE, cw_launch(probe, cw_dim3_make(1, 1, 1), t, cmp, out)); /* comparison */
  EXPECT(CW_ERROR_INVALID_VALUE, cw_launch(probe_depth, cw_dim3_make(1, 1, 1), t, cmp, out));
  EXPECT(CW_ERROR_INVALID_VALUE, cw_launch(fill_texture, cw_dim3_make(1, 1, 1), f)); /* format */
  EXPECT(CW_ERROR_INVALID_VALUE, cw_launch(probe, cw_dim3_make(1, 1, 1), NULL, s, out));
  CHECK(strstr(cw_get_error_string(), "NULL"));
  OK(cw_free(out));
  OK(cw_sampler_destroy(s));
  OK(cw_sampler_destroy(cmp));
  OK(cw_texture_destroy(f));
  OK(cw_texture_destroy(u));
  OK(cw_texture_destroy(t));
}

/* Formats that need a feature fail cleanly without it. */
void test_textures_feature_formats(void) {
  cw_texture bc;
  cw_result r = cw_texture_create(&(cw_texture_desc){.width = 4, .height = 4, .format = WGPUTextureFormat_BC1RGBAUnorm}, &bc);
  CHECK(r == CW_SUCCESS || r == CW_ERROR_UNSUPPORTED);
  if (r == CW_SUCCESS) {
    unsigned char block[8] = {0};
    OK(cw_memcpy_to_texture(bc, NULL, block, 0, 0));
    OK(cw_texture_destroy(bc));
  }
}

/* Wrapping a texture the program created. */
void test_textures_wrap(void) {
  WGPUTextureDescriptor td = WGPU_TEXTURE_DESCRIPTOR_INIT;
  td.size = (WGPUExtent3D){4, 4, 1};
  td.format = WGPUTextureFormat_RGBA8Unorm;
  td.usage = WGPUTextureUsage_CopyDst | WGPUTextureUsage_CopySrc | WGPUTextureUsage_TextureBinding;
  WGPUTexture raw = wgpuDeviceCreateTexture(cw_context_get_device(cw_get_context()), &td);
  cw_texture w;
  OK(cw_texture_wrap(raw, &w));
  CHECK(cw_texture_get_texture(w) == raw && cw_texture_get_format(w) == WGPUTextureFormat_RGBA8Unorm);
  unsigned px[16] = {0x11223344};
  OK(cw_memcpy_to_texture(w, NULL, px, 0, 0));
  unsigned back[16];
  OK(cw_memcpy_from_texture(back, w, NULL, 0, 0));
  CHECK(back[0] == 0x11223344);
  OK(cw_texture_destroy(w));
  wgpuTextureRelease(raw);
}
