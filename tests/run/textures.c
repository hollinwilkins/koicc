/* Textures in kernels: storage texture writes and reads, loads, sampling
 * with explicit levels, integer and depth textures, arrays, views of mip
 * levels and layers, copies with padded rows and through device memory,
 * and the errors for textures that do not fit their parameter. Both with
 * koiw_texture and with raw WebGPU objects. */
#define _POSIX_C_SOURCE 200809L /* setenv */
#include "koitest.h"
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define N 8

/* Writes a gradient into a storage texture. */
__compute__ koi_workgroup_size(8, 8, 1) void fill_texture(__texture_format__(rgba8unorm) koiw_storage_texture2d out) {
  koi_u32_3 g = koi_global_id;
  koi_f32_4 c = koi_f32_4_make((float)g.x / 7.0f, (float)g.y / 7.0f, 0.0f, 1.0f);
  koi_storage_texture2d_store(out, koi_i32_2_make((int)g.x, (int)g.y), c);
}

/* Read-write storage texture: doubles each texel. */
__compute__ koi_workgroup_size(8, 8, 1) void twice(__texture_format__(r32float) koiw_storage_texture2d t) {
  koi_i32_2 p = koi_i32_2_make((int)koi_global_id.x, (int)koi_global_id.y);
  koi_f32_4 v = koi_storage_texture2d_load(t, p);
  koi_storage_texture2d_store(t, p, koi_f32_4_make(v.x * 2.0f, 0.0f, 0.0f, 1.0f));
}

/* Loads and samples into a buffer; textures passed on to a device function. */
__device__ koi_f32_4 at(koiw_texture2d t, int x, int y) { return koi_texture2d_load(t, koi_i32_2_make(x, y), 0); }
__compute__ koi_workgroup_size(1, 1, 1) void probe(koiw_texture2d t, koiw_sampler s, float *out) {
  koi_f32_4 a = at(t, 7, 0);
  koi_f32_4 b = koi_texture2d_sample_level(t, s, koi_f32_2_make(0.5f / 8.0f, 7.5f / 8.0f), 0.0f);
  koi_u32_2 d = koi_texture2d_dimensions(t);
  out[0] = a.x;
  out[1] = b.y;
  out[2] = (float)d.x;
  out[3] = (float)koi_texture2d_num_levels(t);
}

/* The same with raw WebGPU types (and a shorthand mixed in): a loaded and
 * sampled texture, a sampler, a write-only storage texture and an array. */
__compute__ koi_workgroup_size(1, 1, 1) void probe_raw(koi_texture_type(2d, f32) WGPUTextureView t, WGPUSampler s,
                                                     koi_storage_texture_type(2d, r32float, write) WGPUTextureView o,
                                                     koiw_texture2d_array arr, float *out) {
  out[0] = at(t, 7, 0).x;
  out[1] = koi_texture2d_sample_level(t, s, koi_f32_2_make(0.5f / 8.0f, 7.5f / 8.0f), 0.0f).y;
  out[2] = (float)koi_texture2d_array_num_layers(arr);
  koi_storage_texture2d_store(o, koi_i32_2_make(1, 0), koi_f32_4_make(42.0f, 0.0f, 0.0f, 1.0f));
}

__compute__ koi_workgroup_size(1, 1, 1) void probe_int(koiw_utexture2d u, koiw_itexture2d_array a, int *out) {
  out[0] = (int)koi_utexture2d_load(u, koi_i32_2_make(1, 0), 0).x;
  out[1] = koi_itexture2d_array_load(a, koi_i32_2_make(0, 0), 1, 0).x;
  out[2] = (int)koi_itexture2d_array_num_layers(a);
}

__compute__ koi_workgroup_size(1, 1, 1) void probe_depth(koiw_depth_texture2d d, koiw_sampler_comparison s, float *out) {
  out[0] = koi_depth_texture2d_load(d, koi_i32_2_make(0, 0), 0);
  out[1] = koi_depth_texture2d_sample_compare_level(d, s, koi_f32_2_make(0.5f, 0.5f), 0.75f);
  out[2] = koi_depth_texture2d_sample_compare_level(d, s, koi_f32_2_make(0.5f, 0.5f), 0.25f);
}

/* A cube: the registry binds a cube view of a 6-layer koiw_texture. */
__compute__ koi_workgroup_size(1, 1, 1) void probe_cube(koiw_texture_cube c, koiw_sampler_nonfiltering s, float *out) {
  out[0] = koi_texture_cube_sample_level(c, s, koi_f32_3_make(1.0f, 0.0f, 0.0f), 0.0f).x;  /* +X: layer 0 */
  out[1] = koi_texture_cube_sample_level(c, s, koi_f32_3_make(0.0f, -1.0f, 0.0f), 0.0f).x; /* -Y: layer 3 */
  out[2] = koi_texture_cube_sample_level(c, s, koi_f32_3_make(0.0f, 0.0f, -1.0f), 0.0f).x; /* -Z: layer 5 */
}

/* The depth aspect of a depth-stencil texture, and its stencil aspect. */
__compute__ koi_workgroup_size(1, 1, 1) void probe_ds(koiw_depth_texture2d d, koiw_utexture2d st, float *out) {
  out[0] = koi_depth_texture2d_load(d, koi_i32_2_make(1, 1), 0);
  out[1] = (float)koi_utexture2d_load(st, koi_i32_2_make(1, 1), 0).x;
}

/* An r32float texture sampled with a non-filtering sampler, which needs no
 * float32-filterable feature. */
__compute__ koi_workgroup_size(1, 1, 1) void probe_r32(koiw_texture2d t, koiw_sampler_nonfiltering s, float *out) {
  out[0] = koi_texture2d_sample_level(t, s, koi_f32_2_make(2.5f / 4.0f, 0.5f / 4.0f), 0.0f).x;
}
__compute__ koi_workgroup_size(1, 1, 1) void probe_r32_raw(koi_texture_type(2d, f32) WGPUTextureView t,
                                                         koi_sampler_type(nonfiltering) WGPUSampler s, float *out) {
  out[0] = koi_texture2d_sample_level(t, s, koi_f32_2_make(2.5f / 4.0f, 0.5f / 4.0f), 0.0f).x;
}

static WGPUDevice device(void) { return koiw_context_get_device(koi_get_context()); }

/* An NxN RGBA8 texture filled by fill_texture. */
static koiw_texture make_filled(void) {
  koiw_texture t;
  OK(koiw_texture_create(&(koiw_texture_desc){.width = N, .height = N, .format = WGPUTextureFormat_RGBA8Unorm}, &t));
  OK(koi_launch(fill_texture, koi_dim3_make(1, 1, 1), t.view));
  return t;
}

/* Storage write, readback with padded rows, sub-region copies into the
 * second mip level, and copies through device memory. */
void test_textures_copies(void) {
  koiw_texture t;
  OK(koiw_texture_create(&(koiw_texture_desc){.width = N, .height = N, .format = WGPUTextureFormat_RGBA8Unorm,
                                              .mip_levels = 2},
                         &t));
  koiw_texture level0, level1;
  OK(koiw_texture_view(t, &(koiw_texture_view_desc){.mip_level_count = 1}, &level0));
  OK(koiw_texture_view(t, &(koiw_texture_view_desc){.base_mip_level = 1}, &level1));
  OK(koi_launch(fill_texture, koi_dim3_make(1, 1, 1), level0.view));
  unsigned char img[N * 40];
  memset(img, 0xee, sizeof img);
  OK(koiw_texture_read(img, t, NULL, 40, 0)); /* rows 40 bytes apart */
  CHECK(img[0] == 0 && img[1] == 0 && img[3] == 255);
  CHECK(img[7 * 4] == 255 && img[7 * 4 + 1] == 0);
  CHECK(img[7 * 40 + 1] == 255);
  CHECK(img[32] == 0xee); /* padding untouched */

  /* Sub-region copies into the second mip level (4x4) and back. */
  unsigned char lvl[4 * 4 * 4];
  for (int i = 0; i < 64; ++i) lvl[i] = (unsigned char)i;
  OK(koiw_texture_write(t, &(koiw_texture_region){.mip_level = 1}, lvl, 0, 0));
  unsigned char part[2 * 2 * 4];
  OK(koiw_texture_read(part, level1, &(koiw_texture_region){.x = 1, .y = 2, .width = 2, .height = 2}, 0, 0));
  CHECK(part[0] == (2 * 4 + 1) * 4 && part[8] == (3 * 4 + 1) * 4 && part[15] == (3 * 4 + 2) * 4 + 3);
  /* The same region through the WebGPU form. */
  memset(part, 0, sizeof part);
  OK(koiw_memcpy_from_texture(part, &(WGPUTexelCopyTextureInfo){.texture = t.texture, .mipLevel = 1, .origin = {1, 2, 0}},
                            &(WGPUExtent3D){2, 2, 1}, 0, 0));
  CHECK(part[0] == (2 * 4 + 1) * 4 && part[15] == (3 * 4 + 2) * 4 + 3);

  /* Through device memory: texture -> buffer (256-byte rows) -> texture. */
  koi_dptr(unsigned char) dev;
  OK(koi_malloc(&dev, 256 * N));
  OK(koiw_texture_read(dev, level0, NULL, 256, 0));
  unsigned char row[256 * 2];
  OK(koi_memcpy(row, dev, sizeof row));
  CHECK(row[7 * 4] == 255 && row[256 + 1] >= 36 && row[256 + 1] <= 37); /* y = 1: 1/7 * 255 = 36.4 */
  koiw_texture t2;
  OK(koiw_texture_create(&(koiw_texture_desc){.width = N, .height = N, .format = WGPUTextureFormat_RGBA8Unorm}, &t2));
  OK(koiw_texture_write(t2, NULL, dev, 256, 0));
  EXPECT(KOI_ERROR_INVALID_VALUE, koiw_texture_write(t2, NULL, dev, 32, 0));
  unsigned char back[N * N * 4];
  OK(koiw_texture_read(back, t2, NULL, 0, 0));
  CHECK(back[7 * 4] == 255 && back[7 * N * 4 + 1] == 255);

  OK(koi_free(dev));
  OK(koiw_texture_destroy(t2));
  OK(koiw_texture_destroy(level0));
  OK(koiw_texture_destroy(level1));
  OK(koiw_texture_destroy(t));
  EXPECT(KOI_ERROR_INVALID_VALUE, koiw_texture_destroy(t)); /* already destroyed */
}

/* Loads, sampling at level 0 and queries. */
void test_textures_sampling(void) {
  koiw_texture t = make_filled();
  WGPUSampler s;
  OK(koiw_sampler_create(NULL, &s));
  float o[4]; koi_dptr(float) out;
  OK(koi_malloc(&out, 64));
  OK(koi_launch(probe, koi_dim3_make(1, 1, 1), t.view, s, out));
  OK(koi_memcpy(o, out, sizeof o));
  CHECK(o[0] == 1.0f && o[1] == 1.0f && o[2] == 8.0f && o[3] == 1.0f);
  OK(koi_free(out));
  wgpuSamplerRelease(s);
  OK(koiw_texture_destroy(t));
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

  OK(koi_launch(fill_texture, koi_dim3_make(1, 1, 1), view));
  float zero[4] = {0};
  OK(koiw_memcpy_to_texture(&(WGPUTexelCopyTextureInfo){.texture = otex}, NULL, zero, 0, 0));
  float o[3]; koi_dptr(float) out;
  OK(koi_malloc(&out, 64));
  OK(koi_launch(probe_raw, koi_dim3_make(1, 1, 1), view, s, oview, aview, out));
  OK(koi_memcpy(o, out, sizeof o));
  CHECK(o[0] == 1.0f && o[1] == 1.0f && o[2] == 3.0f);
  float ov[4];
  OK(koiw_memcpy_from_texture(ov, &(WGPUTexelCopyTextureInfo){.texture = otex}, NULL, 0, 0));
  CHECK(ov[0] == 0.0f && ov[1] == 42.0f);
  unsigned char px[4];
  OK(koiw_memcpy_from_texture(px, &(WGPUTexelCopyTextureInfo){.texture = tex, .origin = {7, 7, 0}}, NULL, 0, 0));
  CHECK(px[0] == 255 && px[1] == 255 && px[3] == 255);
  /* koiw_texture functions reject views they didn't make. */
  EXPECT(KOI_ERROR_INVALID_VALUE, koiw_texture_read(px, (koiw_texture){tex, view}, NULL, 0, 0));
  CHECK(strstr(koi_get_error_string(), "not a koiw_texture"));

  OK(koi_free(out));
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
  koiw_texture f;
  OK(koiw_texture_create(&(koiw_texture_desc){.width = N, .height = N, .format = WGPUTextureFormat_R32Float}, &f));
  float fv[N * N];
  for (int i = 0; i < N * N; ++i) fv[i] = (float)i;
  OK(koiw_texture_write(f, NULL, fv, 0, 0));
  koi_result rw = koi_launch(twice, koi_dim3_make(1, 1, 1), f.view);
  OK(koiw_texture_destroy(f));
  if (rw != KOI_SUCCESS) /* they need the readonly_and_readwrite_storage_textures WGSL feature */
    TEST_IGNORE_MESSAGE(koi_get_error_string());
  OK(koiw_texture_create(&(koiw_texture_desc){.width = N, .height = N, .format = WGPUTextureFormat_R32Float}, &f));
  OK(koiw_texture_write(f, NULL, fv, 0, 0));
  OK(koi_launch(twice, koi_dim3_make(1, 1, 1), f.view));
  OK(koiw_texture_read(fv, f, NULL, 0, 0));
  for (int i = 0; i < N * N; ++i) CHECK(fv[i] == 2.0f * (float)i);
  OK(koiw_texture_destroy(f));
}

/* Integer textures, a layer of an array, and a view of its layers 1-2. */
void test_textures_integer_and_arrays(void) {
  koiw_texture u, a;
  OK(koiw_texture_create(&(koiw_texture_desc){.width = 2, .height = 1, .format = WGPUTextureFormat_R32Uint}, &u));
  OK(koiw_texture_create(&(koiw_texture_desc){.width = 1, .height = 1, .depth_or_layers = 3, .format = WGPUTextureFormat_R32Sint},
                         &a));
  unsigned uv[2] = {5, 7};
  int av[3] = {-1, -2, -3};
  OK(koiw_texture_write(u, NULL, uv, 0, 0));
  OK(koiw_texture_write(a, NULL, av, 0, 0));
  int io[3]; koi_dptr(int) iout;
  OK(koi_malloc(&iout, 16));
  OK(koi_launch(probe_int, koi_dim3_make(1, 1, 1), u.view, a.view, iout));
  OK(koi_memcpy(io, iout, sizeof io));
  CHECK(io[0] == 7 && io[1] == -2 && io[2] == 3);
  koiw_texture a12;
  OK(koiw_texture_view(a, &(koiw_texture_view_desc){.base_array_layer = 1}, &a12));
  OK(koi_launch(probe_int, koi_dim3_make(1, 1, 1), u.view, a12.view, iout));
  OK(koi_memcpy(io, iout, sizeof io));
  CHECK(io[1] == -3 && io[2] == 2);
  int one;
  OK(koiw_texture_read(&one, a12, &(koiw_texture_region){.z = 1}, 0, 0)); /* layer 2 of a */
  CHECK(one == -3);
  EXPECT(KOI_ERROR_INVALID_VALUE, koiw_texture_destroy(a)); /* still has a view */
  OK(koiw_texture_destroy(a12));
  OK(koiw_texture_destroy(a));
  OK(koiw_texture_destroy(u));
  OK(koi_free(iout));
}

/* A 6-layer texture passed to a cube parameter. */
void test_textures_cube(void) {
  koiw_texture c;
  OK(koiw_texture_create(&(koiw_texture_desc){.width = 2, .height = 2, .depth_or_layers = 6,
                                          .format = WGPUTextureFormat_R32Float},
                       &c));
  float v[6 * 4];
  for (int i = 0; i < 24; ++i) v[i] = (float)(i / 4);
  OK(koiw_texture_write(c, NULL, v, 0, 0));
  WGPUSampler s;
  OK(koiw_sampler_create(NULL, &s));
  float o[3]; koi_dptr(float) out;
  OK(koi_malloc(&out, 16));
  OK(koi_launch(probe_cube, koi_dim3_make(1, 1, 1), c.view, s, out));
  OK(koi_memcpy(o, out, sizeof o));
  CHECK(o[0] == 0.0f && o[1] == 3.0f && o[2] == 5.0f);
  OK(koi_free(out));
  wgpuSamplerRelease(s);
  OK(koiw_texture_destroy(c));
}

/* Depth texture with a comparison sampler; the depth and stencil aspects of
 * a depth-stencil texture. */
void test_textures_depth_compare(void) {
  koiw_texture d;
  OK(koiw_texture_create(&(koiw_texture_desc){.width = 4, .height = 4, .format = WGPUTextureFormat_Depth32Float}, &d));
  /* Depth32Float cannot be written by copies: clear it (a render pass). */
  OK(koiw_clear_depth(d.view, 0, 0.5f, 0));
  WGPUSampler cmp;
  OK(koiw_sampler_create(&(WGPUSamplerDescriptor){.compare = WGPUCompareFunction_Less}, &cmp));
  float o[3]; koi_dptr(float) out;
  OK(koi_malloc(&out, 16));
  OK(koi_launch(probe_depth, koi_dim3_make(1, 1, 1), d.view, cmp, out));
  OK(koi_memcpy(o, out, sizeof o));
  CHECK(o[0] == 0.5f && o[1] == 0.0f && o[2] == 1.0f); /* passes when ref < texel */

  koiw_texture ds;
  OK(koiw_texture_create(&(koiw_texture_desc){.width = 4, .height = 4, .format = WGPUTextureFormat_Depth24PlusStencil8}, &ds));
  OK(koiw_clear_depth(ds.view, 0, 0.25f, 9));
  OK(koi_launch(probe_ds, koi_dim3_make(1, 1, 1), ds.view, ds.view, out));
  OK(koi_memcpy(o, out, 2 * sizeof(float)));
  CHECK(fabsf(o[0] - 0.25f) < 1e-3f && o[1] == 9.0f);
  OK(koi_free(out));
  wgpuSamplerRelease(cmp);
  OK(koiw_texture_destroy(ds));
  OK(koiw_texture_destroy(d));
}

/* r32float: sampled with a non-filtering sampler (koiw_texture and raw), and
 * with a filtering one, which needs float32-filterable. */
void test_textures_unfilterable(void) {
  koiw_texture f;
  OK(koiw_texture_create(&(koiw_texture_desc){.width = 4, .height = 4, .format = WGPUTextureFormat_R32Float}, &f));
  float v[16];
  for (int i = 0; i < 16; ++i) v[i] = (float)i;
  OK(koiw_texture_write(f, NULL, v, 0, 0));
  WGPUSampler s;
  OK(koiw_sampler_create(NULL, &s));
  float o[4]; koi_dptr(float) out;
  OK(koi_malloc(&out, 64));
  OK(koi_launch(probe_r32, koi_dim3_make(1, 1, 1), f.view, s, out));
  OK(koi_memcpy(o, out, sizeof(float)));
  CHECK(o[0] == 2.0f);
  OK(koi_launch(probe_r32_raw, koi_dim3_make(1, 1, 1), f.view, s, out));
  OK(koi_memcpy(o, out, sizeof(float)));
  CHECK(o[0] == 2.0f);
  koi_result r = koi_launch(probe, koi_dim3_make(1, 1, 1), f.view, s, out);
  CHECK(r == KOI_SUCCESS || (r == KOI_ERROR_INVALID_VALUE && strstr(koi_get_error_string(), "can't be filtered")));
  OK(koi_device_synchronize());
  OK(koi_free(out));
  wgpuSamplerRelease(s);
  OK(koiw_texture_destroy(f));
}

/* koi_textures that do not fit the parameter, checked by the runtime; raw
 * views that don't, reported by WebGPU. */
void test_textures_mismatched_parameters(void) {
  koiw_texture t = make_filled(), u, f;
  OK(koiw_texture_create(&(koiw_texture_desc){.width = 2, .height = 1, .format = WGPUTextureFormat_R32Uint}, &u));
  OK(koiw_texture_create(&(koiw_texture_desc){.width = N, .height = N, .format = WGPUTextureFormat_R32Float}, &f));
  WGPUSampler s, cmp;
  OK(koiw_sampler_create(NULL, &s));
  OK(koiw_sampler_create(&(WGPUSamplerDescriptor){.compare = WGPUCompareFunction_Less}, &cmp));
  koi_dptr(float) out;
  OK(koi_malloc(&out, 64));
  EXPECT(KOI_ERROR_INVALID_VALUE, koi_launch(probe, koi_dim3_make(1, 1, 1), u.view, s, out)); /* uint as float */
  CHECK(strstr(koi_get_error_string(), "'t' takes a float texture"));
  EXPECT(KOI_ERROR_INVALID_VALUE, koi_launch(probe_depth, koi_dim3_make(1, 1, 1), t.view, cmp, out));
  EXPECT(KOI_ERROR_INVALID_VALUE, koi_launch(fill_texture, koi_dim3_make(1, 1, 1), f.view)); /* format */
  EXPECT(KOI_ERROR_INVALID_VALUE, koi_launch(probe, koi_dim3_make(1, 1, 1), NULL, s, out));
  CHECK(strstr(koi_get_error_string(), "NULL"));
  /* A comparison sampler in a filtering slot: WebGPU's error, at the next
   * synchronizing call. */
  OK(koi_launch(probe, koi_dim3_make(1, 1, 1), t.view, cmp, out));
  EXPECT(KOI_ERROR_VALIDATION, koi_device_synchronize());
  OK(koi_free(out));
  wgpuSamplerRelease(s);
  wgpuSamplerRelease(cmp);
  OK(koiw_texture_destroy(f));
  OK(koiw_texture_destroy(u));
  OK(koiw_texture_destroy(t));
}

/* KOI_VALIDATE=1 names the parameter a raw handle doesn't fit. */
void test_textures_validate(void) {
  koi_context *prev = koi_get_context(), *c;
  setenv("KOI_VALIDATE", "1", 1);
  koi_result r = koiw_init(&c);
  unsetenv("KOI_VALIDATE");
  OK(r);
  WGPUTextureDescriptor td = WGPU_TEXTURE_DESCRIPTOR_INIT;
  td.size = (WGPUExtent3D){4, 4, 1};
  td.format = WGPUTextureFormat_R32Uint;
  td.usage = WGPUTextureUsage_TextureBinding;
  WGPUTexture tex = wgpuDeviceCreateTexture(device(), &td);
  WGPUTextureView view = wgpuTextureCreateView(tex, NULL);
  WGPUSamplerDescriptor sd = WGPU_SAMPLER_DESCRIPTOR_INIT;
  WGPUSampler s = wgpuDeviceCreateSampler(device(), &sd);
  koi_dptr(float) out;
  OK(koi_malloc(&out, 64));
  EXPECT(KOI_ERROR_VALIDATION, koi_launch(probe, koi_dim3_make(1, 1, 1), view, s, out));
  CHECK(strstr(koi_get_error_string(), "kernel probe: texture argument 't'"));
  OK(koi_free(out));
  wgpuSamplerRelease(s);
  wgpuTextureViewRelease(view);
  wgpuTextureRelease(tex);
  koi_context_destroy(c);
  koi_set_context(prev);
}

/* Formats that need a feature fail cleanly without it. */
void test_textures_feature_formats(void) {
  koiw_texture bc;
  koi_result r = koiw_texture_create(&(koiw_texture_desc){.width = 4, .height = 4, .format = WGPUTextureFormat_BC1RGBAUnorm}, &bc);
  CHECK(r == KOI_SUCCESS || r == KOI_ERROR_UNSUPPORTED);
  if (r == KOI_SUCCESS) {
    unsigned char block[8] = {0};
    OK(koiw_texture_write(bc, NULL, block, 0, 0));
    OK(koiw_texture_destroy(bc));
  }
}
