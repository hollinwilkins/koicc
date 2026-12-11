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
