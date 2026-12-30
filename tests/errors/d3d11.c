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

__vertex__ koi_f32_4 ke_vertex(unsigned id) { // expected-error {{shaders are not supported on Direct3D 11 yet (M32's third pull request) (Direct3D 11)}}
  return koi_f32_4_make((float)id, 0, 0, 1);
}
