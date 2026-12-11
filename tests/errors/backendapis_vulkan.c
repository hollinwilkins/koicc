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
