// Graphics constructs that are rejected, each with its message.
#include <cwua.h>

typedef struct {
  cwua_float4 pos __position__;
  cwua_float2 uv;
} V;
typedef struct {
  cwua_float2 p;
  cwua_vertex_field(unorm8x4) color;
} Vertex;

// Built-ins and fragment-only operations in the wrong stage, also through
// a device function.
__device__ unsigned vid(void) { return cwua_vertex_index; }
__compute__ cwua_workgroup_size(1, 1, 1) void k_vid(unsigned *o) { o[0] = vid(); } // expected-error {{'cwua_vertex_index' is only available in vertex shaders, but kernel 'k_vid' uses it}}
__vertex__ cwua_float4 v_frag(void) { return cwua_frag_coord; }                  // expected-error {{'cwua_frag_coord' is only available in fragment shaders}}
__device__ void kill(void) { cwua_discard(); }
__compute__ cwua_workgroup_size(1, 1, 1) void k_kill(void) { kill(); }           // expected-error {{'cwua_discard' is only available in fragment shaders}}
__compute__ cwua_workgroup_size(1, 1, 1) void k_sample(cwua_texture2d t, cwua_sampler s, float *o) { // expected-error {{'cwua_texture2d_sample' is only available in fragment shaders}}
  o[0] = cwua_texture2d_sample(t, s, cwua_float2_make(0.5f, 0.5f)).x;
}

// Shader signatures.
__vertex__ int v_ret(void) { return 0; }                                      // expected-error {{a vertex shader returns its output}}
__vertex__ cwua_float4 v_write(float *p) { p[0] = 1.0f; return cwua_float4_splat(0.0f); } // expected-error {{vertex shaders cannot write memory}}
__vertex__ cwua_float4 v_attr_val(__vertex__ Vertex v) { return cwua_float4_splat(0.0f); } // expected-error {{must be pointers to a vertex attribute record}}
__vertex__ cwua_float4 v_attr_mut(__vertex__ Vertex *v) { return cwua_float4_splat(0.0f); } // expected-error {{must point to const}}
__fragment__ cwua_float4 f_attr(V in, __instance__ const Vertex *v) { return in.pos; } // expected-error {{for vertex shaders only}}
__vertex__ cwua_float4 v_index(__vertex__ const Vertex *v) {
  return cwua_float4_make(v[1].p.x, 0.0f, 0.0f, 1.0f); // expected-error {{refers to the current record only}}
}
__vertex__ cwua_float4 v_field(__vertex__ const Vertex *v) {
  cwua_vertex_unorm8x4 raw = v->color; // expected-error {{read cwua_vertex_field members with cwua_vertex_unpack(p->color)}} expected-error {{'cwua_vertex_unorm8x4' values exist only in vertex attribute records}}
  return cwua_vertex_unpack(v->color);
}

// Varyings.
typedef struct {
  cwua_float4 pos __position__;
  int id __linear__; // expected-error {{integer fields cannot be interpolated}}
} BadInt;
__vertex__ BadInt v_badint(void) { BadInt o = {0}; return o; }
typedef struct {
  cwua_float2 pos __position__; // expected-error {{the __position__ field must be a cwua_float4}}
} BadPos;
__vertex__ BadPos v_badpos(void) { BadPos o = {0}; return o; }
typedef struct {
  cwua_float4 c;
  int d __frag_depth__; // expected-error {{__frag_depth__ fields must be float}}
} BadOut;
__fragment__ BadOut f_badout(V in) { BadOut o = {0}; return o; }

// Handles.
__device__ void keep(cwua_texture2d t) {
  cwua_texture2d u = t; // expected-error {{texture and sampler variables are not supported}}
}
__compute__ cwua_workgroup_size(1, 1, 1) void k_generic(cwua_texture t) {} // expected-error {{need a specific type}}
__compute__ cwua_workgroup_size(1, 1, 1) void k_nofmt(cwua_storage_texture2d t) {} // expected-error {{storage texture parameter 't'}}
__compute__ cwua_workgroup_size(1, 1, 1) void k_badfmt(__texture_format__(depth32float) cwua_storage_texture2d t) {} // expected-error {{'depth32float' is not a storage texture format}}
__compute__ cwua_workgroup_size(1, 1, 1) void k_fmt(__texture_format__(rgba8unorm) cwua_texture2d t) {} // expected-error {{__texture_format__ only applies to storage textures}}

// Host code.
void host(void) {
  v_ret(); // expected-error {{shaders cannot be called directly}}
}
