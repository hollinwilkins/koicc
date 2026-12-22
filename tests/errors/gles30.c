// OpenGL ES 3.0's shaders (M30): GLSL ES 3.00 has unsigned integers, bitwise
// operators, while, do and switch, dynamic indexing and integer varyings,
// so this file's first shaders translate; the rest use what it lacks.
// koi-backends: gles30
#include <koi.h>

typedef struct Out { __position__ koi_f32_4 pos; __flat__ unsigned id; koi_f32_2 uv; } Out;
typedef struct Item { float w; unsigned bits; int k; } Item;

__device__ static unsigned mix_bits(unsigned x) {
  x ^= x >> 16;
  return x * 0x45d9f3bu;
}

__vertex__ Out ok_vs(const Item *items, unsigned n) {
  Out o;
  unsigned i = koi_vertex_index % n, j = 0;
  float arr[3] = {1, 2, 3};
  while (j < items[i].bits) j++;
  switch (items[i].k) {
  case 0: o.uv = koi_f32_2_make(arr[j % 3u], 0); break;
  default: o.uv = koi_f32_2_make(0, 1);
  }
  o.id = mix_bits(i) & 0xffu;
  o.pos = koi_f32_4_make(items[i].w, 0, 0, 1);
  return o;
}

__fragment__ koi_f32_4 ok_fs(Out in, koi_utexture2d t) {
  koi_u32_4 v = koi_utexture2d_load(t, koi_i32_2_make((int)in.id, 0), 0);
  return koi_f32_4_make(koi_u32_as_f32(v.x), (float)(in.id << 1), in.uv.x, 1);
}

typedef struct BadOut { __position__ koi_f32_4 pos; int n; __linear__ float f; } BadOut; // expected-error {{integer varyings are __flat__ (OpenGL ES 3.0)}} expected-error {{linear and per-sample interpolation are not available on OpenGL ES 3.0}}

__vertex__ BadOut bad_varyings(void) {
  BadOut o = {0};
  return o;
}

__fragment__ koi_f32_4 bad_bits(koi_f32_4 pos, unsigned x) {
  return koi_f32_4_make((float)koi_u32_count_one_bits(x), pos.y, 0, 1); // expected-error {{'koi_u32_count_one_bits' is not available on OpenGL ES 3.0}}
}

__fragment__ koi_f32_4 bad_write(koi_f32_4 pos, float *out) { // expected-error {{OpenGL ES 3.0 shaders can't write memory (only their outputs): 'out' is written}}
  out[0] = pos.x; // expected-error {{OpenGL ES 3.0 shaders can't write memory (only their outputs)}}
  return pos;
}

__fragment__ koi_f32_4 bad_compare(koi_f32_4 pos, koi_depth_texture2d d, koi_sampler_comparison s) {
  float c = koi_depth_texture2d_sample_compare(d, s, koi_f32_2_make(pos.x, pos.y), 0.5f); // expected-error {{'koi_depth_texture2d_sample_compare' is not available on OpenGL ES 3.0 (depth textures are read as floats there: no comparison)}}
  return koi_f32_4_make(c, 0, 0, 1);
}

__fragment__ koi_f32_4 bad_storage(koi_f32_4 pos, __texture_format__(rgba8unorm) koi_storage_texture2d t) { // expected-error {{OpenGL ES 3.0 has 2D, cube, 2D array and 3D textures (sampled; no storage, multisampled, 1D or cube array textures in shaders)}}
  return pos;
}

__koigles30_fragment__ koi_f32_4 own_fs(koi_f32_4 pos) { return pos; }

// A device function writing through a shader's pointer (each call a copy for
// it): still a write.
__device__ static void g30_put(float *p, unsigned i, float v) { p[i] = v; } // expected-error {{OpenGL ES 3.0 shaders can't write memory (only their outputs)}}
__fragment__ koi_f32_4 bad_write_fn(koi_f32_4 pos, float *out) { // expected-error {{OpenGL ES 3.0 shaders can't write memory (only their outputs): 'out' is written}}
  g30_put(out, (unsigned)pos.x, pos.y);
  return pos;
}
// 16-bit floats aren't GLSL ES 3.00's (the packed formats are, as words).
__fragment__ koi_f32_4 bad_half(koi_f32_4 pos, koi_f16_4 h) { return pos; } // expected-error {{'koi_f16_4' is not supported (GLSL ES 3.00 has 32-bit float, int, uint and bool vectors, and the packed formats as words) (OpenGL ES 3.0)}}
