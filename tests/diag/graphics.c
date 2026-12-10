// Graphics constructs that are rejected, each with its message.
#include <cwua.h>

typedef struct {
  cw_float4 pos __position__;
  cw_float2 uv;
} V;
typedef struct {
  cw_float2 p;
  cw_vertex_field(unorm8x4) color;
} Vertex;

// Built-ins and fragment-only operations in the wrong stage, also through
// a device function.
__device__ unsigned vid(void) { return cw_vertex_index; }
__compute__ cw_workgroup_size(1, 1, 1) void k_vid(unsigned *o) { o[0] = vid(); } // expected-error {{'cw_vertex_index' is only available in vertex shaders, but kernel 'k_vid' uses it}}
__vertex__ cw_float4 v_frag(void) { return cw_frag_coord; }                  // expected-error {{'cw_frag_coord' is only available in fragment shaders}}
__device__ void kill(void) { cw_discard(); }
__compute__ cw_workgroup_size(1, 1, 1) void k_kill(void) { kill(); }           // expected-error {{'cw_discard' is only available in fragment shaders}}
__compute__ cw_workgroup_size(1, 1, 1) void k_sample(cw_texture2d t, cw_sampler s, float *o) { // expected-error {{'cw_texture2d_sample' is only available in fragment shaders}}
  o[0] = cw_texture2d_sample(t, s, cw_float2_make(0.5f, 0.5f)).x;
}

// Shader signatures.
__vertex__ int v_ret(void) { return 0; }                                      // expected-error {{a vertex shader returns its output}}
__vertex__ cw_float4 v_write(float *p) { p[0] = 1.0f; return cw_float4_splat(0.0f); } // expected-error {{vertex shaders cannot write memory}}
__vertex__ cw_float4 v_attr_val(__vertex__ Vertex v) { return cw_float4_splat(0.0f); } // expected-error {{must be pointers to a vertex attribute record}}
__vertex__ cw_float4 v_attr_mut(__vertex__ Vertex *v) { return cw_float4_splat(0.0f); } // expected-error {{must point to const}}
__fragment__ cw_float4 f_attr(V in, __instance__ const Vertex *v) { return in.pos; } // expected-error {{for vertex shaders only}}
__vertex__ cw_float4 v_index(__vertex__ const Vertex *v) {
  return cw_float4_make(v[1].p.x, 0.0f, 0.0f, 1.0f); // expected-error {{refers to the current record only}}
}
__vertex__ cw_float4 v_field(__vertex__ const Vertex *v) {
  cw_vertex_unorm8x4 raw = v->color; // expected-error {{read cw_vertex_field members with cw_vertex_unpack(p->color)}} expected-error {{'cw_vertex_unorm8x4' values exist only in vertex attribute records}}
  return cw_vertex_unpack(v->color);
}

// Varyings.
typedef struct {
  cw_float4 pos __position__;
  int id __linear__; // expected-error {{integer fields cannot be interpolated}}
} BadInt;
__vertex__ BadInt v_badint(void) { BadInt o = {0}; return o; }
typedef struct {
  cw_float2 pos __position__; // expected-error {{the __position__ field must be a cw_float4}}
} BadPos;
__vertex__ BadPos v_badpos(void) { BadPos o = {0}; return o; }
typedef struct {
  cw_float4 c;
  int d __frag_depth__; // expected-error {{__frag_depth__ fields must be float}}
} BadOut;
__fragment__ BadOut f_badout(V in) { BadOut o = {0}; return o; }

// Handles.
__device__ void keep(cw_texture2d t) {
  cw_texture2d u = t; // expected-error {{texture and sampler variables are not supported}}
}
__compute__ cw_workgroup_size(1, 1, 1) void k_generic(cw_texture t) {} // expected-error {{need a specific type}}
__compute__ cw_workgroup_size(1, 1, 1) void k_nofmt(cw_storage_texture2d t) {} // expected-error {{storage texture parameter 't'}}
__compute__ cw_workgroup_size(1, 1, 1) void k_badfmt(__texture_format__(depth32float) cw_storage_texture2d t) {} // expected-error {{'depth32float' is not a storage texture format}}
__compute__ cw_workgroup_size(1, 1, 1) void k_fmt(__texture_format__(rgba8unorm) cw_texture2d t) {} // expected-error {{__texture_format__ only applies to storage textures}}

// Host code.
void host(void) {
  v_ret(); // expected-error {{shaders cannot be called directly}}
}
