// Graphics constructs that are rejected, each with its message.
#include <koi.h>

typedef struct {
  koi_f32_4 pos __position__;
  koi_f32_2 uv;
} V;
typedef struct {
  koi_f32_2 p;
  koi_vertex_field(unorm8x4) color;
} Vertex;

// Built-ins and fragment-only operations in the wrong stage, also through
// a device function.
__device__ unsigned vid(void) { return koi_vertex_index; }
__compute__ koi_workgroup_size(1, 1, 1) void k_vid(unsigned *o) { o[0] = vid(); } // expected-error {{'koi_vertex_index' is only available in vertex shaders, but kernel 'k_vid' uses it}}
__vertex__ koi_f32_4 v_frag(void) { return koi_frag_coord; }                  // expected-error {{'koi_frag_coord' is only available in fragment shaders}}
__device__ void kill(void) { koi_discard(); }
__compute__ koi_workgroup_size(1, 1, 1) void k_kill(void) { kill(); }           // expected-error {{'koi_discard' is only available in fragment shaders}}
__compute__ koi_workgroup_size(1, 1, 1) void k_sample(koi_texture2d t, koi_sampler s, float *o) { // expected-error {{'koi_texture2d_sample' is only available in fragment shaders}}
  o[0] = koi_texture2d_sample(t, s, koi_f32_2_make(0.5f, 0.5f)).x;
}
__fragment__ koi_f32_4 f_sgsize(V in) { return koi_f32_4_splat((float)koi_subgroup_size); } // expected-error {{'koi_subgroup_size' is only available in kernels}}

// Shader signatures.
__vertex__ int v_ret(void) { return 0; }                                      // expected-error {{a vertex shader returns its output}}
__vertex__ koi_f32_4 v_write(float *p) { p[0] = 1.0f; return koi_f32_4_splat(0.0f); } // expected-error {{vertex shaders cannot write memory}}
__vertex__ koi_f32_4 v_attr_val(__vertex__ Vertex v) { return koi_f32_4_splat(0.0f); } // expected-error {{must be pointers to a vertex attribute record}}
__vertex__ koi_f32_4 v_attr_mut(__vertex__ Vertex *v) { return koi_f32_4_splat(0.0f); } // expected-error {{must point to const}}
__fragment__ koi_f32_4 f_attr(V in, __instance__ const Vertex *v) { return in.pos; } // expected-error {{for vertex shaders only}}
__vertex__ koi_f32_4 v_index(__vertex__ const Vertex *v) {
  return koi_f32_4_make(v[1].p.x, 0.0f, 0.0f, 1.0f); // expected-error {{refers to the current record only}}
}
__vertex__ koi_f32_4 v_field(__vertex__ const Vertex *v) {
  koi_vertex_unorm8x4 raw = v->color; // expected-error {{read koi_vertex_field members with koi_vertex_unpack(p->color)}} expected-error {{'koi_vertex_unorm8x4' values exist only in vertex attribute records}}
  return koi_vertex_unpack(v->color);
}

// Varyings.
typedef struct {
  koi_f32_4 pos __position__;
  int id __linear__; // expected-error {{integer fields cannot be interpolated}}
} BadInt;
__vertex__ BadInt v_badint(void) { BadInt o = {0}; return o; }
typedef struct {
  koi_f32_2 pos __position__; // expected-error {{the __position__ field must be a koi_f32_4}}
} BadPos;
__vertex__ BadPos v_badpos(void) { BadPos o = {0}; return o; }
typedef struct {
  koi_f32_4 c;
  int d __frag_depth__; // expected-error {{__frag_depth__ fields must be float}}
} BadOut;
__fragment__ BadOut f_badout(V in) { BadOut o = {0}; return o; }

// Handles.
__device__ void keep(koi_texture2d t) {
  koi_texture2d u = t; // expected-error {{texture and sampler variables are not supported}}
}
__compute__ koi_workgroup_size(1, 1, 1) void k_generic(koiw_texture t) {} // expected-error {{a koiw_texture cannot be a device parameter}}
__compute__ koi_workgroup_size(1, 1, 1) void k_raw(WGPUTextureView t) {} // expected-error {{texture parameter 't' needs its type}}
__compute__ koi_workgroup_size(1, 1, 1) void k_rawfmt(koi_storage_texture_type(2d, rgba8unorm) __texture_format__(rgba8unorm) WGPUTextureView t) {} // expected-error {{already gives the texel format}}
__compute__ koi_workgroup_size(1, 1, 1) void k_baddim(koi_texture_type(4d, f32) WGPUTextureView t) {} // expected-error {{koi_texture_type takes a dimension}}
__compute__ koi_workgroup_size(1, 1, 1) void k_badsample(koi_texture_type(2d, f64) WGPUTextureView t) {} // expected-error {{'f64' is not a texture sample type}}
__compute__ koi_workgroup_size(1, 1, 1) void k_depth3d(koi_texture_type(3d, depth) WGPUTextureView t) {} // expected-error {{depth textures cannot be 3d}}
__compute__ koi_workgroup_size(1, 1, 1) void k_cubestore(koi_storage_texture_type(cube, rgba8unorm) WGPUTextureView t) {} // expected-error {{koi_storage_texture_type takes a dimension}}
__compute__ koi_workgroup_size(1, 1, 1) void k_badaccess(koi_storage_texture_type(2d, rgba8unorm, rw) WGPUTextureView t) {} // expected-error {{'rw' is not a storage texture access}}
__compute__ koi_workgroup_size(1, 1, 1) void k_badsampler(koi_sampler_type(linear) WGPUSampler s) {} // expected-error {{koi_sampler_type takes filtering, nonfiltering or comparison}}
__compute__ koi_workgroup_size(1, 1, 1) void k_twice(koi_texture_type(2d, f32) koi_texture2d t) {} // expected-error {{koi_texture_type applies to WGPUTextureView parameters ('t' already has a texture or sampler type)}}
__compute__ koi_workgroup_size(1, 1, 1) void k_onsampler(koi_texture_type(2d, f32) WGPUSampler s) {} // expected-error {{koi_texture_type applies to WGPUTextureView parameters}}
__compute__ koi_workgroup_size(1, 1, 1) void k_onfloat(koi_sampler_type(comparison) float *x) {} // expected-error {{koi_sampler_type applies to WGPUSampler parameters}}
__compute__ koi_workgroup_size(1, 1, 1) void k_readonly(koi_storage_texture_type(2d, r32float, read) WGPUTextureView t) { // expected-error {{declared read-only but the code also stores to it}}
  koi_storage_texture2d_store(t, koi_i32_2_make(0, 0), koi_f32_4_make(1.0f, 0.0f, 0.0f, 1.0f));
}
__compute__ koi_workgroup_size(1, 1, 1) void k_shape(koi_texture_type(cube, f32) WGPUTextureView t, float *o) {
  o[0] = koi_texture2d_load(t, koi_i32_2_make(0, 0), 0).x; // expected-error {{'t' is a texture_cube<f32>, but koi_texture2d_load takes a texture_2d<f32>}}
}
__device__ float probe2d(koi_texture2d t) { return koi_texture2d_load(t, koi_i32_2_make(0, 0), 0).x; }
__device__ float sample_nf(koi_texture2d t, koi_sampler_nonfiltering s) { return koi_texture2d_sample_level(t, s, koi_f32_2_make(0.5f, 0.5f), 0.0f).x; }
__compute__ koi_workgroup_size(1, 1, 1) void k_shape2(koi_depth_texture2d d, koi_texture2d t, koi_sampler s, float *o) {
  o[0] = probe2d(d); // expected-error {{'d' is a texture_depth_2d, but parameter 't' of probe2d is a texture_2d<f32>}}
  o[1] = sample_nf(t, s); // expected-error {{'s' is a filtering sampler, but parameter 's' of sample_nf is a non-filtering sampler}}
}
__compute__ koi_workgroup_size(1, 1, 1) void k_nofmt(koi_storage_texture2d t) {} // expected-error {{storage texture parameter 't'}}
__compute__ koi_workgroup_size(1, 1, 1) void k_badfmt(__texture_format__(depth32float) koi_storage_texture2d t) {} // expected-error {{'depth32float' is not a storage texture format}}
__compute__ koi_workgroup_size(1, 1, 1) void k_fmt(__texture_format__(rgba8unorm) koi_texture2d t) {} // expected-error {{__texture_format__ only applies to storage textures}}

// Host code.
void host(void) {
  v_ret(); // expected-error {{shaders cannot be called directly}}
}
