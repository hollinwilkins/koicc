// Namespaced Metal code is strict although Metal is only a default here.
// koi-backends: webgpu,metal?,cpu
#include <koi.h>

__koim_compute__ koi_workgroup_size(32, 1, 1)
void km_simd(const float *p, const koi_f16 *h, float *o, int lay) {
  koim_simdgroup_matrix_f16_8x8 a;
  koim_simdgroup_matrix_f32_8x8 c;
  int x = 0;
  koim_simdgroup_matrix_load(a, p, 8u, KOIM_SIMDGROUP_MATRIX_ROW_MAJOR); // expected-error {{koim_simdgroup_matrix_load: the pointer's elements are const float but the matrix's are half (Metal)}}
  koim_simdgroup_matrix_load(a, h, 8u, lay); // expected-error {{koim_simdgroup_matrix_load's layout is KOIM_SIMDGROUP_MATRIX_ROW_MAJOR or KOIM_SIMDGROUP_MATRIX_COL_MAJOR (Metal)}}
  koim_simdgroup_matrix_fill(x, 1.0f); // expected-error {{koim_simdgroup_matrix_fill's first argument is a SIMD-group matrix (koim_simdgroup_matrix_f32_8x8, ...) (Metal)}}
  koim_simdgroup_matrix_mul_add(c, a, x, c); // expected-error {{koim_simdgroup_matrix_mul_add(d, a, b, c) takes four SIMD-group matrices (Metal)}}
  koim_simdgroup_matrix_store(c, o, 8u, KOIM_SIMDGROUP_MATRIX_ROW_MAJOR);
}

__koim_compute__ koi_workgroup_size(1, 1, 1)
void km_glsl(int *p) {
  koiv_glsl("$p[0] = 1;"); // expected-error {{koiv_glsl is Vulkan-only: use it in __koiv_ code or under #ifdef __KOI_BACKEND_VULKAN__ (Metal)}}
}

typedef struct {
  koi_f32_4 pos __position__;
} MVert;
__koim_mesh__ koi_workgroup_size(4, 1, 1)
void km_no_output(MVert *v, koi_u32_3 *t) { koim_set_mesh_outputs(0u, 0u); } // expected-error {{a mesh shader needs koim_mesh_output(max_vertices, max_primitives) (Metal)}}

__koim_mesh__ koi_workgroup_size(4, 1, 1) koim_mesh_output(300, 2)
void km_too_many(MVert *v, koi_u32_3 *t) { koim_set_mesh_outputs(0u, 0u); } // expected-error {{koim_mesh_output: Metal meshes have at most 256 vertices and 512 primitives (Metal)}}

__koim_mesh__ koi_workgroup_size(4, 1, 1) koim_mesh_output(4, 2)
void km_bad_index(MVert *v, float *t) { koim_set_mesh_outputs(0u, 0u); } // expected-error {{a mesh shader's indices are unsigned (points), koi_u32_2 (lines) or koi_u32_3 (triangles) (Metal)}}

__koim_object__ koi_workgroup_size(1, 1, 1)
void ko_no_payload(int x) { koim_emit_mesh_tasks(1u, 1u, 1u); } // expected-error {{an object shader's first parameter is its payload, a pointer to a struct the mesh shaders read (__koim_payload__ const Payload *) (Metal)}}
