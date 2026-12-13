// The backend APIs' namespaced code (M23): calls between backends, backends
// that aren't there yet, and errors in namespaced code, which are errors
// even where its backend is only a default.
// koi-backends: webgpu,vulkan?,cpu
#include <koi.h>

__koiv_device__ int v_only(int x) { return x + 1; }
__koiw_device__ int w_only(int x) { return x + 2; }

__koiw_compute__ koi_workgroup_size(1, 1, 1)
void kw(int *p) { p[0] = v_only(1); } // expected-error {{'v_only' is a Vulkan device function (__koiv_device__); WebGPU code can't call it}}

__compute__ koi_workgroup_size(1, 1, 1)
void kg(int *p) { p[0] = v_only(1); } // expected-error {{'v_only' is a Vulkan device function (__koiv_device__); WebGPU code can't call it}}

__koiw_compute__ koi_workgroup_size(1, 1, 1)
void kw_ok(int *p) { p[0] = w_only(1); }

__koim_compute__ koi_workgroup_size(1, 1, 1)
void km(int *p) { p[0] = 1; } // expected-error {{this is Metal code (__koim_), but this target has no Metal backend}}

__koigles20_fragment__ koi_f32_4 fg(koi_f32_4 pos) { return pos; } // expected-error {{this is OpenGL ES 2.0 code (__koigles20_), but this target has no OpenGL ES 2.0 backend}}

__koiw_compute__ koi_workgroup_size(1, 1, 1)
void kw_glsl(int *p) {
  koiv_glsl("$p[0] = 1;"); // expected-error {{koiv_glsl is Vulkan-only: use it in __koiv_ code or under #ifdef __KOI_BACKEND_VULKAN__}}
}
