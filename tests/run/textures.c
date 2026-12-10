/* Textures in kernels: storage texture writes and reads, loads, sampling
 * with explicit levels, integer and depth textures, arrays, views of mip
 * levels and layers, copies with padded rows and through device memory,
 * and the errors for textures that do not fit their parameter. Both with
 * cw_texture and with raw WebGPU objects. */
#define _POSIX_C_SOURCE 200809L /* setenv */
#include "cwtest.h"
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define N 8

/* Writes a gradient into a storage texture. */
__compute__ cw_workgroup_size(8, 8, 1) void fill_texture(__texture_format__(rgba8unorm) cw_storage_texture2d out) {
  cw_u32_3 g = cw_global_id;
  cw_f32_4 c = cw_f32_4_make((float)g.x / 7.0f, (float)g.y / 7.0f, 0.0f, 1.0f);
  cw_storage_texture2d_store(out, cw_i32_2_make((int)g.x, (int)g.y), c);
}

/* Read-write storage texture: doubles each texel. */
__compute__ cw_workgroup_size(8, 8, 1) void twice(__texture_format__(r32float) cw_storage_texture2d t) {
  cw_i32_2 p = cw_i32_2_make((int)cw_global_id.x, (int)cw_global_id.y);
  cw_f32_4 v = cw_storage_texture2d_load(t, p);
  cw_storage_texture2d_store(t, p, cw_f32_4_make(v.x * 2.0f, 0.0f, 0.0f, 1.0f));
}

/* Loads and samples into a buffer; textures passed on to a device function. */
__device__ cw_f32_4 at(cw_texture2d t, int x, int y) { return cw_texture2d_load(t, cw_i32_2_make(x, y), 0); }
__compute__ cw_workgroup_size(1, 1, 1) void probe(cw_texture2d t, cw_sampler s, float *out) {
  cw_f32_4 a = at(t, 7, 0);
  cw_f32_4 b = cw_texture2d_sample_level(t, s, cw_f32_2_make(0.5f / 8.0f, 7.5f / 8.0f), 0.0f);
  cw_u32_2 d = cw_texture2d_dimensions(t);
  out[0] = a.x;
  out[1] = b.y;
  out[2] = (float)d.x;
  out[3] = (float)cw_texture2d_num_levels(t);
}

/* The same with raw WebGPU types (and a shorthand mixed in): a loaded and
 * sampled texture, a sampler, a write-only storage texture and an array. */
__compute__ cw_workgroup_size(1, 1, 1) void probe_raw(cw_texture_type(2d, f32) WGPUTextureView t, WGPUSampler s,
                                                     cw_storage_texture_type(2d, r32float, write) WGPUTextureView o,
                                                     cw_texture2d_array arr, float *out) {
  out[0] = at(t, 7, 0).x;
  out[1] = cw_texture2d_sample_level(t, s, cw_f32_2_make(0.5f / 8.0f, 7.5f / 8.0f), 0.0f).y;
  out[2] = (float)cw_texture2d_array_num_layers(arr);
  cw_storage_texture2d_store(o, cw_i32_2_make(1, 0), cw_f32_4_make(42.0f, 0.0f, 0.0f, 1.0f));
}

__compute__ cw_workgroup_size(1, 1, 1) void probe_int(cw_utexture2d u, cw_itexture2d_array a, int *out) {
  out[0] = (int)cw_utexture2d_load(u, cw_i32_2_make(1, 0), 0).x;
  out[1] = cw_itexture2d_array_load(a, cw_i32_2_make(0, 0), 1, 0).x;
  out[2] = (int)cw_itexture2d_array_num_layers(a);
}

__compute__ cw_workgroup_size(1, 1, 1) void probe_depth(cw_depth_texture2d d, cw_sampler_comparison s, float *out) {
  out[0] = cw_depth_texture2d_load(d, cw_i32_2_make(0, 0), 0);
  out[1] = cw_depth_texture2d_sample_compare_level(d, s, cw_f32_2_make(0.5f, 0.5f), 0.75f);
  out[2] = cw_depth_texture2d_sample_compare_level(d, s, cw_f32_2_make(0.5f, 0.5f), 0.25f);
}

/* A cube: the registry binds a cube view of a 6-layer cw_texture. */
__compute__ cw_workgroup_size(1, 1, 1) void probe_cube(cw_texture_cube c, cw_sampler_nonfiltering s, float *out) {
  out[0] = cw_texture_cube_sample_level(c, s, cw_f32_3_make(1.0f, 0.0f, 0.0f), 0.0f).x;  /* +X: layer 0 */
  out[1] = cw_texture_cube_sample_level(c, s, cw_f32_3_make(0.0f, -1.0f, 0.0f), 0.0f).x; /* -Y: layer 3 */
  out[2] = cw_texture_cube_sample_level(c, s, cw_f32_3_make(0.0f, 0.0f, -1.0f), 0.0f).x; /* -Z: layer 5 */
}

/* The depth aspect of a depth-stencil texture, and its stencil aspect. */
__compute__ cw_workgroup_size(1, 1, 1) void probe_ds(cw_depth_texture2d d, cw_utexture2d st, float *out) {
  out[0] = cw_depth_texture2d_load(d, cw_i32_2_make(1, 1), 0);
  out[1] = (float)cw_utexture2d_load(st, cw_i32_2_make(1, 1), 0).x;
}

/* An r32float texture sampled with a non-filtering sampler, which needs no
 * float32-filterable feature. */
__compute__ cw_workgroup_size(1, 1, 1) void probe_r32(cw_texture2d t, cw_sampler_nonfiltering s, float *out) {
  out[0] = cw_texture2d_sample_level(t, s, cw_f32_2_make(2.5f / 4.0f, 0.5f / 4.0f), 0.0f).x;
}
__compute__ cw_workgroup_size(1, 1, 1) void probe_r32_raw(cw_texture_type(2d, f32) WGPUTextureView t,
                                                         cw_sampler_type(nonfiltering) WGPUSampler s, float *out) {
  out[0] = cw_texture2d_sample_level(t, s, cw_f32_2_make(2.5f / 4.0f, 0.5f / 4.0f), 0.0f).x;
}

static WGPUDevice device(void) { return cw_context_get_device(cw_get_context()); }

/* An NxN RGBA8 texture filled by fill_texture. */
static cw_texture make_filled(void) {
  cw_texture t;
  OK(cw_texture_create(&(cw_texture_desc){.width = N, .height = N, .format = WGPUTextureFormat_RGBA8Unorm}, &t));
  OK(cw_launch(fill_texture, cw_dim3_make(1, 1, 1), t.view));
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
  OK(cw_launch(fill_texture, cw_dim3_make(1, 1, 1), level0.view));
  unsigned char img[N * 40];
  memset(img, 0xee, sizeof img);
  OK(cw_texture_read(img, t, NULL, 40, 0)); /* rows 40 bytes apart */
  CHECK(img[0] == 0 && img[1] == 0 && img[3] == 255);
  CHECK(img[7 * 4] == 255 && img[7 * 4 + 1] == 0);
  CHECK(img[7 * 40 + 1] == 255);
  CHECK(img[32] == 0xee); /* padding untouched */

  /* Sub-region copies into the second mip level (4x4) and back. */
  unsigned char lvl[4 * 4 * 4];
  for (int i = 0; i < 64; ++i) lvl[i] = (unsigned char)i;
  OK(cw_texture_write(t, &(cw_texture_region){.mip_level = 1}, lvl, 0, 0));
  unsigned char part[2 * 2 * 4];
  OK(cw_texture_read(part, level1, &(cw_texture_region){.x = 1, .y = 2, .width = 2, .height = 2}, 0, 0));
  CHECK(part[0] == (2 * 4 + 1) * 4 && part[8] == (3 * 4 + 1) * 4 && part[15] == (3 * 4 + 2) * 4 + 3);
  /* The same region through the WebGPU form. */
  memset(part, 0, sizeof part);
  OK(cw_memcpy_from_texture(part, &(WGPUTexelCopyTextureInfo){.texture = t.texture, .mipLevel = 1, .origin = {1, 2, 0}},
                            &(WGPUExtent3D){2, 2, 1}, 0, 0));
  CHECK(part[0] == (2 * 4 + 1) * 4 && part[15] == (3 * 4 + 2) * 4 + 3);

  /* Through device memory: texture -> buffer (256-byte rows) -> texture. */
  unsigned char *dev;
  OK(cw_malloc((void **)&dev, 256 * N));
  OK(cw_texture_read(dev, level0, NULL, 256, 0));
  unsigned char row[256 * 2];
  OK(cw_memcpy(row, dev, sizeof row));
  CHECK(row[7 * 4] == 255 && row[256 + 1] >= 36 && row[256 + 1] <= 37); /* y = 1: 1/7 * 255 = 36.4 */
  cw_texture t2;
  OK(cw_texture_create(&(cw_texture_desc){.width = N, .height = N, .format = WGPUTextureFormat_RGBA8Unorm}, &t2));
  OK(cw_texture_write(t2, NULL, dev, 256, 0));
  EXPECT(CW_ERROR_INVALID_VALUE, cw_texture_write(t2, NULL, dev, 32, 0));
  unsigned char back[N * N * 4];
  OK(cw_texture_read(back, t2, NULL, 0, 0));
  CHECK(back[7 * 4] == 255 && back[7 * N * 4 + 1] == 255);

  OK(cw_free(dev));
  OK(cw_texture_destroy(t2));
  OK(cw_texture_destroy(level0));
  OK(cw_texture_destroy(level1));
  OK(cw_texture_destroy(t));
  EXPECT(CW_ERROR_INVALID_VALUE, cw_texture_destroy(t)); /* already destroyed */
}

/* Loads, sampling at level 0 and queries. */
void test_textures_sampling(void) {
  cw_texture t = make_filled();
  WGPUSampler s;
  OK(cw_sampler_create(NULL, &s));
  float *out, o[4];
  OK(cw_malloc((void **)&out, 64));
  OK(cw_launch(probe, cw_dim3_make(1, 1, 1), t.view, s, out));
  OK(cw_memcpy(o, out, sizeof o));
  CHECK(o[0] == 1.0f && o[1] == 1.0f && o[2] == 8.0f && o[3] == 1.0f);
  OK(cw_free(out));
  wgpuSamplerRelease(s);
  OK(cw_texture_destroy(t));
}

/* Everything created, viewed, copied and released with WebGPU. */
void test_textures_raw(void) {
  WGPUTextureDescriptor td = WGPU_TEXTURE_DESCRIPTOR_INIT;
  td.size = (WGPUExtent3D){N, N, 1};
  td.format = WGPUTextureFormat_RGBA8Unorm;
  td.usage = WGPUTextureUsage_TextureBinding | WGPUTextureUsage_StorageBinding | WGPUTextureUsage_CopySrc |
             WGPUTextureUsage_CopyDst;
  WGPUTexture tex = wgpuDeviceCreateTexture(device(), &td);
  WGPUTextureView view = wgpuTextureCreateView(tex, NULL);
  td.size = (WGPUExtent3D){4, 1, 1};
  td.format = WGPUTextureFormat_R32Float;
  WGPUTexture otex = wgpuDeviceCreateTexture(device(), &td);
  WGPUTextureView oview = wgpuTextureCreateView(otex, NULL);
  td.size = (WGPUExtent3D){1, 1, 3};
  td.usage = WGPUTextureUsage_TextureBinding;
  WGPUTexture atex = wgpuDeviceCreateTexture(device(), &td);
  WGPUTextureViewDescriptor avd = WGPU_TEXTURE_VIEW_DESCRIPTOR_INIT;
  avd.dimension = WGPUTextureViewDimension_2DArray;
  WGPUTextureView aview = wgpuTextureCreateView(atex, &avd);
  WGPUSamplerDescriptor sd = WGPU_SAMPLER_DESCRIPTOR_INIT;
  WGPUSampler s = wgpuDeviceCreateSampler(device(), &sd);

  OK(cw_launch(fill_texture, cw_dim3_make(1, 1, 1), view));
  float zero[4] = {0};
  OK(cw_memcpy_to_texture(&(WGPUTexelCopyTextureInfo){.texture = otex}, NULL, zero, 0, 0));
  float *out, o[3];
  OK(cw_malloc((void **)&out, 64));
  OK(cw_launch(probe_raw, cw_dim3_make(1, 1, 1), view, s, oview, aview, out));
  OK(cw_memcpy(o, out, sizeof o));
  CHECK(o[0] == 1.0f && o[1] == 1.0f && o[2] == 3.0f);
  float ov[4];
  OK(cw_memcpy_from_texture(ov, &(WGPUTexelCopyTextureInfo){.texture = otex}, NULL, 0, 0));
  CHECK(ov[0] == 0.0f && ov[1] == 42.0f);
  unsigned char px[4];
  OK(cw_memcpy_from_texture(px, &(WGPUTexelCopyTextureInfo){.texture = tex, .origin = {7, 7, 0}}, NULL, 0, 0));
  CHECK(px[0] == 255 && px[1] == 255 && px[3] == 255);
  /* cw_texture functions reject views they didn't make. */
  EXPECT(CW_ERROR_INVALID_VALUE, cw_texture_read(px, (cw_texture){tex, view}, NULL, 0, 0));
  CHECK(strstr(cw_get_error_string(), "not a cw_texture"));

  OK(cw_free(out));
  wgpuSamplerRelease(s);
  wgpuTextureViewRelease(aview);
  wgpuTextureRelease(atex);
  wgpuTextureViewRelease(oview);
  wgpuTextureRelease(otex);
  wgpuTextureViewRelease(view);
  wgpuTextureRelease(tex);
}

/* Read-write storage texture. */
void test_textures_read_write(void) {
  cw_texture f;
  OK(cw_texture_create(&(cw_texture_desc){.width = N, .height = N, .format = WGPUTextureFormat_R32Float}, &f));
  float fv[N * N];
  for (int i = 0; i < N * N; ++i) fv[i] = (float)i;
  OK(cw_texture_write(f, NULL, fv, 0, 0));
  cw_result rw = cw_launch(twice, cw_dim3_make(1, 1, 1), f.view);
  OK(cw_texture_destroy(f));
  if (rw != CW_SUCCESS) /* they need the readonly_and_readwrite_storage_textures WGSL feature */
    TEST_IGNORE_MESSAGE(cw_get_error_string());
  OK(cw_texture_create(&(cw_texture_desc){.width = N, .height = N, .format = WGPUTextureFormat_R32Float}, &f));
  OK(cw_texture_write(f, NULL, fv, 0, 0));
  OK(cw_launch(twice, cw_dim3_make(1, 1, 1), f.view));
  OK(cw_texture_read(fv, f, NULL, 0, 0));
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
  OK(cw_texture_write(u, NULL, uv, 0, 0));
  OK(cw_texture_write(a, NULL, av, 0, 0));
  int *iout, io[3];
  OK(cw_malloc((void **)&iout, 16));
  OK(cw_launch(probe_int, cw_dim3_make(1, 1, 1), u.view, a.view, iout));
  OK(cw_memcpy(io, iout, sizeof io));
  CHECK(io[0] == 7 && io[1] == -2 && io[2] == 3);
  cw_texture a12;
  OK(cw_texture_view(a, &(cw_texture_view_desc){.base_array_layer = 1}, &a12));
  OK(cw_launch(probe_int, cw_dim3_make(1, 1, 1), u.view, a12.view, iout));
  OK(cw_memcpy(io, iout, sizeof io));
  CHECK(io[1] == -3 && io[2] == 2);
  int one;
  OK(cw_texture_read(&one, a12, &(cw_texture_region){.z = 1}, 0, 0)); /* layer 2 of a */
  CHECK(one == -3);
  EXPECT(CW_ERROR_INVALID_VALUE, cw_texture_destroy(a)); /* still has a view */
  OK(cw_texture_destroy(a12));
  OK(cw_texture_destroy(a));
  OK(cw_texture_destroy(u));
  OK(cw_free(iout));
}

/* A 6-layer texture passed to a cube parameter. */
void test_textures_cube(void) {
  cw_texture c;
  OK(cw_texture_create(&(cw_texture_desc){.width = 2, .height = 2, .depth_or_layers = 6,
                                          .format = WGPUTextureFormat_R32Float},
                       &c));
  float v[6 * 4];
  for (int i = 0; i < 24; ++i) v[i] = (float)(i / 4);
  OK(cw_texture_write(c, NULL, v, 0, 0));
  WGPUSampler s;
  OK(cw_sampler_create(NULL, &s));
  float *out, o[3];
  OK(cw_malloc((void **)&out, 16));
  OK(cw_launch(probe_cube, cw_dim3_make(1, 1, 1), c.view, s, out));
  OK(cw_memcpy(o, out, sizeof o));
  CHECK(o[0] == 0.0f && o[1] == 3.0f && o[2] == 5.0f);
  OK(cw_free(out));
  wgpuSamplerRelease(s);
  OK(cw_texture_destroy(c));
}

/* Depth texture with a comparison sampler; the depth and stencil aspects of
 * a depth-stencil texture. */
void test_textures_depth_compare(void) {
  cw_texture d;
  OK(cw_texture_create(&(cw_texture_desc){.width = 4, .height = 4, .format = WGPUTextureFormat_Depth32Float}, &d));
  /* Depth32Float cannot be written by copies: clear it in a render pass. */
  cw_render_pass *pass;
  OK(cw_render_pass_begin(
      &(cw_render_pass_desc){.depth_stencil = &(cw_depth_stencil_attachment){.view = d.view, .depth_clear_value = 0.5f}},
      &pass));
  OK(cw_render_pass_end(pass));
  WGPUSampler cmp;
  OK(cw_sampler_create(&(WGPUSamplerDescriptor){.compare = WGPUCompareFunction_Less}, &cmp));
  float *out, o[3];
  OK(cw_malloc((void **)&out, 16));
  OK(cw_launch(probe_depth, cw_dim3_make(1, 1, 1), d.view, cmp, out));
  OK(cw_memcpy(o, out, sizeof o));
  CHECK(o[0] == 0.5f && o[1] == 0.0f && o[2] == 1.0f); /* passes when ref < texel */

  cw_texture ds;
  OK(cw_texture_create(&(cw_texture_desc){.width = 4, .height = 4, .format = WGPUTextureFormat_Depth24PlusStencil8}, &ds));
  OK(cw_render_pass_begin(&(cw_render_pass_desc){.depth_stencil = &(cw_depth_stencil_attachment){
                                                     .view = ds.view, .depth_clear_value = 0.25f, .stencil_clear_value = 9}},
                          &pass));
  OK(cw_render_pass_end(pass));
  OK(cw_launch(probe_ds, cw_dim3_make(1, 1, 1), ds.view, ds.view, out));
  OK(cw_memcpy(o, out, 2 * sizeof(float)));
  CHECK(fabsf(o[0] - 0.25f) < 1e-3f && o[1] == 9.0f);
  OK(cw_free(out));
  wgpuSamplerRelease(cmp);
  OK(cw_texture_destroy(ds));
  OK(cw_texture_destroy(d));
}

/* r32float: sampled with a non-filtering sampler (cw_texture and raw), and
 * with a filtering one, which needs float32-filterable. */
void test_textures_unfilterable(void) {
  cw_texture f;
  OK(cw_texture_create(&(cw_texture_desc){.width = 4, .height = 4, .format = WGPUTextureFormat_R32Float}, &f));
  float v[16];
  for (int i = 0; i < 16; ++i) v[i] = (float)i;
  OK(cw_texture_write(f, NULL, v, 0, 0));
  WGPUSampler s;
  OK(cw_sampler_create(NULL, &s));
  float *out, o[4];
  OK(cw_malloc((void **)&out, 64));
  OK(cw_launch(probe_r32, cw_dim3_make(1, 1, 1), f.view, s, out));
  OK(cw_memcpy(o, out, sizeof(float)));
  CHECK(o[0] == 2.0f);
  OK(cw_launch(probe_r32_raw, cw_dim3_make(1, 1, 1), f.view, s, out));
  OK(cw_memcpy(o, out, sizeof(float)));
  CHECK(o[0] == 2.0f);
  cw_result r = cw_launch(probe, cw_dim3_make(1, 1, 1), f.view, s, out);
  CHECK(r == CW_SUCCESS || (r == CW_ERROR_INVALID_VALUE && strstr(cw_get_error_string(), "can't be filtered")));
  OK(cw_device_synchronize());
  OK(cw_free(out));
  wgpuSamplerRelease(s);
  OK(cw_texture_destroy(f));
}

/* cw_textures that do not fit the parameter, checked by the runtime; raw
 * views that don't, reported by WebGPU. */
void test_textures_mismatched_parameters(void) {
  cw_texture t = make_filled(), u, f;
  OK(cw_texture_create(&(cw_texture_desc){.width = 2, .height = 1, .format = WGPUTextureFormat_R32Uint}, &u));
  OK(cw_texture_create(&(cw_texture_desc){.width = N, .height = N, .format = WGPUTextureFormat_R32Float}, &f));
  WGPUSampler s, cmp;
  OK(cw_sampler_create(NULL, &s));
  OK(cw_sampler_create(&(WGPUSamplerDescriptor){.compare = WGPUCompareFunction_Less}, &cmp));
  float *out;
  OK(cw_malloc((void **)&out, 64));
  EXPECT(CW_ERROR_INVALID_VALUE, cw_launch(probe, cw_dim3_make(1, 1, 1), u.view, s, out)); /* uint as float */
  CHECK(strstr(cw_get_error_string(), "'t' takes a float texture"));
  EXPECT(CW_ERROR_INVALID_VALUE, cw_launch(probe_depth, cw_dim3_make(1, 1, 1), t.view, cmp, out));
  EXPECT(CW_ERROR_INVALID_VALUE, cw_launch(fill_texture, cw_dim3_make(1, 1, 1), f.view)); /* format */
  EXPECT(CW_ERROR_INVALID_VALUE, cw_launch(probe, cw_dim3_make(1, 1, 1), NULL, s, out));
  CHECK(strstr(cw_get_error_string(), "NULL"));
  /* A comparison sampler in a filtering slot: WebGPU's error, at the next
   * synchronizing call. */
  OK(cw_launch(probe, cw_dim3_make(1, 1, 1), t.view, cmp, out));
  EXPECT(CW_ERROR_VALIDATION, cw_device_synchronize());
  OK(cw_free(out));
  wgpuSamplerRelease(s);
  wgpuSamplerRelease(cmp);
  OK(cw_texture_destroy(f));
  OK(cw_texture_destroy(u));
  OK(cw_texture_destroy(t));
}

/* CWUA_VALIDATE=1 names the parameter a raw handle doesn't fit. */
void test_textures_validate(void) {
  cw_context *prev = cw_get_context(), *c;
  setenv("CWUA_VALIDATE", "1", 1);
  cw_result r = cw_init_default(&c);
  unsetenv("CWUA_VALIDATE");
  OK(r);
  WGPUTextureDescriptor td = WGPU_TEXTURE_DESCRIPTOR_INIT;
  td.size = (WGPUExtent3D){4, 4, 1};
  td.format = WGPUTextureFormat_R32Uint;
  td.usage = WGPUTextureUsage_TextureBinding;
  WGPUTexture tex = wgpuDeviceCreateTexture(device(), &td);
  WGPUTextureView view = wgpuTextureCreateView(tex, NULL);
  WGPUSamplerDescriptor sd = WGPU_SAMPLER_DESCRIPTOR_INIT;
  WGPUSampler s = wgpuDeviceCreateSampler(device(), &sd);
  float *out;
  OK(cw_malloc((void **)&out, 64));
  EXPECT(CW_ERROR_VALIDATION, cw_launch(probe, cw_dim3_make(1, 1, 1), view, s, out));
  CHECK(strstr(cw_get_error_string(), "kernel probe: texture argument 't'"));
  OK(cw_free(out));
  wgpuSamplerRelease(s);
  wgpuTextureViewRelease(view);
  wgpuTextureRelease(tex);
  cw_context_destroy(c);
  cw_set_context(prev);
}

/* Formats that need a feature fail cleanly without it. */
void test_textures_feature_formats(void) {
  cw_texture bc;
  cw_result r = cw_texture_create(&(cw_texture_desc){.width = 4, .height = 4, .format = WGPUTextureFormat_BC1RGBAUnorm}, &bc);
  CHECK(r == CW_SUCCESS || r == CW_ERROR_UNSUPPORTED);
  if (r == CW_SUCCESS) {
    unsigned char block[8] = {0};
    OK(cw_texture_write(bc, NULL, block, 0, 0));
    OK(cw_texture_destroy(bc));
  }
}
