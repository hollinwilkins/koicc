// Direct3D 11's device code (shader model 5.0): what it can't translate,
// and other backends' inline code.
// koi-backends: d3d11,cpu
#include <koi.h>

__compute__ koi_workgroup_size(1, 1, 1)
void ke_double(double *p) {
  p[0] = 1; // expected-error {{doubles are not supported yet (vkd3d-shader compiles no double arithmetic at shader model 5.0) (Direct3D 11)}}
}

__compute__ koi_workgroup_size(1, 1, 1)
void ke_half(koi_f16 *p) {
  p[0] = 1; // expected-error {{koi_f16 is not supported (shader model 5.0 has no 16-bit types) (Direct3D 11)}}
}

__compute__ koi_workgroup_size(1, 1, 1)
void ke_long(unsigned long long *p) {
  p[0] = 1; // expected-error {{64-bit integers are not supported (shader model 5.0 has none) (Direct3D 11)}}
}

typedef struct {
  int *ptr;
} KeHolder;

__compute__ koi_workgroup_size(1, 1, 1)
void ke_store_ptr(KeHolder *h, int *p) {
  h->ptr = p; // (stored as an address: arenas)
}

__compute__ koi_workgroup_size(1, 1, 1)
void ke_int_ptr(int *p, unsigned a) {
  int *q = (int *)(unsigned long)a; // expected-error {{integers can't be converted to pointers (pointers aren't addresses on Direct3D 11) (Direct3D 11)}}
  q[0] = p[0];
}

__koid11_compute__ koi_workgroup_size(1, 1, 1)
void ke_hlsl12(int *p) {
  koid12_hlsl("$p[0] = 1;"); // expected-error {{koid12_hlsl is Direct3D 12-only: use it in __koid12_ code or under #ifdef __KOI_BACKEND_D3D12__ (Direct3D 11)}}
}

__koid11_compute__ koi_workgroup_size(1, 1, 1)
void ke_glsl(int *p) {
  koiv_glsl("$p[0] = 1;"); // expected-error {{koiv_glsl is Vulkan-only: use it in __koiv_ code or under #ifdef __KOI_BACKEND_VULKAN__ (Direct3D 11)}}
}

__koid11_compute__ koi_workgroup_size(1, 1, 1)
void ke_hlsl_ok(int *p) {
  koid11_hlsl("$p[0] = 1;");
}

__vertex__ koi_f32_4 ke_vertex(const float *p) {
  return koi_f32_4_make(p[koi_vertex_index], 0, 0, 1);
}

__vertex__ koi_f32_4 ke_vertex_writes(float *p) { // expected-error {{a vertex shader's pointers are read-only on Direct3D 11 (make it const, or write from a fragment or compute shader) (Direct3D 11)}}
  p[0] = 1.0f;
  return koi_f32_4_make(0, 0, 0, 1);
}

__vertex__ koi_f32_4 ke_vertex_storage(__texture_format__(rgba8unorm) koi_storage_texture2d t) { // expected-error {{storage textures in vertex shaders are not supported on Direct3D 11 (use a fragment or compute shader) (Direct3D 11)}}
  return koi_f32_4_make(0, 0, 0, 1);
}

__device__ static void ke_store_helper(__texture_format__(rgba8unorm) koi_storage_texture2d t) { // expected-error {{storage textures can't be passed to device functions on Direct3D 11 (use them in the kernel or shader that takes them) (Direct3D 11)}}
  koi_storage_texture2d_store(t, koi_i32_2_make(0, 0), koi_f32_4_make(1, 0, 0, 1));
}
__compute__ koi_workgroup_size(1, 1, 1)
void ke_store_via(__texture_format__(rgba8unorm) koi_storage_texture2d t) {
  ke_store_helper(t);
}
