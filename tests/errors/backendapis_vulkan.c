// Namespaced Vulkan code is strict although Vulkan is only a default here;
// generic code Vulkan can't run is just left out.
// koi-backends: webgpu,vulkan?,cpu
#include <koi.h>

__koiw_device__ int w_only(int x) { return x + 2; }

__koiv_compute__ koi_workgroup_size(1, 1, 1)
void kv(int *p) { p[0] = w_only(1); } // expected-error {{'w_only' is a WebGPU device function (__koiw_device__); Vulkan code can't call it (Vulkan)}}

__koiv_compute__ koi_workgroup_size(1, 1, 1)
void kv_wgsl(int *p) {
  koiw_wgsl("$p[0] = 1;"); // expected-error {{koiw_wgsl is WebGPU-only: use it in __koiw_ code or under #ifdef __KOI_BACKEND_WEBGPU__ (Vulkan)}}
}

__compute__ koi_workgroup_size(1, 1, 1)
void kg_wgsl(int *p) { koiw_wgsl("$p[0] = 1;"); } /* left out of Vulkan: no error */

__koiv_fragment__ koi_f32_4 fv(koi_f32_4 pos, koiw_texture2d t, koiv_sampler s) { // expected-error {{'koiw_texture2d' is a WebGPU type; Vulkan code can't use it (use the koiv_ or generic koi_ types) (Vulkan)}}
  return koi_texture2d_sample(t, s, koi_f32_2_make(pos.x, pos.y));
}

__koiv_compute__ koi_workgroup_size(1, 1, 1)
void kv_glsl_bad(int *p, int x) {
  koiv_glsl("$p = 1;"); // expected-error {{'$p' is a pointer: inline GLSL reads and writes its memory as $p[i] (Vulkan)}}
  koiv_glsl("$nope = 1;"); // expected-error {{'$nope' does not name a parameter, local variable, built-in, constant, type or device function here (Vulkan)}}
  koiv_glsl("$p[0] = $w_only(1);"); // expected-error {{'w_only' is a WebGPU device function (__koiw_device__); Vulkan code can't call it (Vulkan)}}
  (void)x;
}

// Tessellation and geometry shaders.
typedef struct { koi_f32_4 pos __position__; } GtV;
__koiv_geometry__ void g_no_output(const GtV in[1]) { // expected-error {{a geometry shader needs koiv_geometry_output(primitive, max_vertices), such as koiv_geometry_output(triangle_strip, 4) (Vulkan)}}
  koiv_emit_vertex(in[0]);
}
__koiv_geometry__ koiv_geometry_output(triangle_strip, 3) void g_no_emit(const GtV in[3]) {} // expected-error {{a geometry shader emits vertices with koiv_emit_vertex(v) (Vulkan)}}
__koiv_geometry__ koiv_geometry_output(quads, 3) void g_bad_prim(const GtV in[5]) { // expected-error {{koiv_geometry_output's primitive is points, line_strip or triangle_strip (Vulkan)}} expected-error {{a geometry shader's input has 1 (points), 2 (lines), 3 (triangles), 4 (lines with adjacency) or 6 vertices (triangles with adjacency) (Vulkan)}}
  koiv_emit_vertex(in[0]);
  koiv_emit_vertex(in[0].pos); // expected-error {{koiv_emit_vertex emits 'koi_f32_4' here but 'GtV' elsewhere: a geometry shader has one output type (Vulkan)}}
}
__koiv_tess_control__ GtV t_no_array(GtV in) { return in; } // expected-error {{a geometry or tessellation shader's first parameter is its input, an array of the previous stage's output type (const vout in[3]) (Vulkan)}}
__koiv_tess_eval__ void t_void(const GtV in[3]) {} // expected-error {{a tessellation shader returns its output vertex (Vulkan)}}
__koiv_tess_eval__ koiv_tess_layout(triangles, even, ccw) GtV t_layout(const GtV in[3]) { return in[0]; } // expected-error {{koiv_tess_layout takes a domain (triangles, quads, isolines), a spacing (equal_spacing, fractional_even_spacing, fractional_odd_spacing) and a winding (cw, ccw) (Vulkan)}}
__koiv_device__ void emits(GtV v) { koiv_emit_vertex(v); } // expected-error {{koiv_emit_vertex is for the body of a __koiv_geometry__ shader (Vulkan)}}

// Task and mesh shaders.
__koiv_mesh__ koi_workgroup_size(1, 1, 1) void m_no_output(GtV *v, koi_u32_3 *t) {} // expected-error {{a mesh shader needs koiv_mesh_output(max_vertices, max_primitives) (Vulkan)}}
__koiv_mesh__ koi_workgroup_size(1, 1, 1) koiv_mesh_output(3, 1) void m_bad_idx(GtV *v, float *t) {} // expected-error {{a mesh shader's indices are unsigned (points), koi_u32_2 (lines) or koi_u32_3 (triangles) (Vulkan)}}
__koiv_mesh__ koi_workgroup_size(1, 1, 1) koiv_mesh_output(3, 1) void m_no_arrays(int x) {} // expected-error {{a mesh shader's parameters start with its outputs: a pointer to its vertex type and one to its indices (unsigned, koi_u32_2 or koi_u32_3), after the payload if any (Vulkan)}} expected-error {{a mesh shader's parameters start with its outputs: a pointer to its vertex type and one to its indices (unsigned, koi_u32_2 or koi_u32_3), after the payload if any (Vulkan)}}
__koiv_task__ koi_workgroup_size(1, 1, 1) void t_no_payload(int x) { koiv_emit_mesh_tasks(1u, 1u, 1u); } // expected-error {{a task shader's first parameter is its payload, a pointer to a struct the mesh shaders read (__koiv_payload__ const Payload *) (Vulkan)}}
