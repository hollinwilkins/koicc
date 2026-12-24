// Direct3D 12's hull, domain and geometry shaders: what the HLSL emitter rejects.
// koi-backends: d3d12,cpu
#include <koi.h>

typedef struct { koi_f32_4 pos __position__; } GtD;
__koid12_geometry__ void dg_no_output(const GtD in[1]) { // expected-error {{a geometry shader needs koid12_geometry_output(primitive, max_vertices), such as koid12_geometry_output(triangle_strip, 4) (Direct3D 12)}}
  koid12_emit_vertex(in[0]);
}
__koid12_geometry__ koid12_geometry_output(triangle_strip, 3) void dg_no_emit(const GtD in[3]) {} // expected-error {{a geometry shader emits vertices with koid12_emit_vertex(v) (Direct3D 12)}}
__koid12_geometry__ koid12_geometry_output(quads, 3) void dg_bad_prim(const GtD in[5]) { // expected-error {{koid12_geometry_output's primitive is points, line_strip or triangle_strip (Direct3D 12)}} expected-error {{a geometry shader's input has 1 (points), 2 (lines), 3 (triangles), 4 (lines with adjacency) or 6 vertices (triangles with adjacency) (Direct3D 12)}}
  koid12_emit_vertex(in[0]);
  koid12_emit_vertex(in[0].pos); // expected-error {{koid12_emit_vertex emits 'koi_f32_4' here but 'GtD' elsewhere: a geometry shader has one output type (Direct3D 12)}}
}
__koid12_geometry__ koid12_geometry_output(points, 1) GtD dg_returns(const GtD in[1]) { return in[0]; } // expected-error {{a geometry shader returns void; it emits vertices with koid12_emit_vertex (Direct3D 12)}} expected-error {{a geometry shader emits vertices with koid12_emit_vertex(v) (Direct3D 12)}}
__koid12_hull__ GtD dh_no_array(GtD in) { return in; } // expected-error {{a geometry, hull or domain shader's first parameter is its input, an array of the previous stage's output type (const vout in[3]) (Direct3D 12)}}
__koid12_domain__ void dd_void(const GtD in[3]) {} // expected-error {{a hull or domain shader returns its output control point or vertex (Direct3D 12)}}
__koid12_hull__ koid12_tess_layout(triangles, even, ccw) GtD dh_layout(const GtD in[3]) { return in[0]; } // expected-error {{koid12_tess_layout takes a domain (triangles, quads, isolines), a spacing (equal_spacing, fractional_even_spacing, fractional_odd_spacing) and a winding (cw, ccw) (Direct3D 12)}}
__koid12_domain__ GtD dd_levels(const GtD in[3]) {
  koid12_set_tess_levels(in[0].pos, koi_f32_2_make(1.0f, 1.0f)); // expected-error {{koid12_set_tess_levels is for __koid12_hull__ shaders (Direct3D 12)}}
  return in[0];
}
__koid12_device__ void dg_emits(GtD v) { koid12_emit_vertex(v); } // expected-error {{koid12_emit_vertex is for the body of a __koid12_geometry__ shader (Direct3D 12)}}
__koid12_vertex__ GtD dv_strip(void) {
  GtD o = {koi_f32_4_make(0.0f, 0.0f, 0.0f, 1.0f)};
  koid12_end_primitive(); // expected-error {{koid12_end_primitive is for the body of a __koid12_geometry__ shader (Direct3D 12)}}
  return o;
}
