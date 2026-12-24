// Direct3D 12's device code: other backends' inline code.
// koi-backends: d3d12,cpu
#include <koi.h>

__koid12_compute__ koi_workgroup_size(1, 1, 1)
void kd_glsl(int *p) {
  koiv_glsl("$p[0] = 1;"); // expected-error {{koiv_glsl is Vulkan-only: use it in __koiv_ code or under #ifdef __KOI_BACKEND_VULKAN__ (Direct3D 12)}}
}

__koid12_compute__ koi_workgroup_size(1, 1, 1)
void kd_wgsl(int *p) {
  koiw_wgsl("$p[0] = 1;"); // expected-error {{koiw_wgsl is WebGPU-only: use it in __koiw_ code or under #ifdef __KOI_BACKEND_WEBGPU__ (Direct3D 12)}}
}

__koid12_compute__ koi_workgroup_size(1, 1, 1)
void kd_msl(int *p) {
  koim_msl("$p[0] = 1;"); // expected-error {{koim_msl is Metal-only: use it in __koim_ code or under #ifdef __KOI_BACKEND_METAL__ (Direct3D 12)}}
}

__koid12_compute__ koi_workgroup_size(1, 1, 1)
void kd_hlsl_ok(int *p) {
  koid12_hlsl("$p[0] = 1;");
}
