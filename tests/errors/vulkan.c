// What Vulkan rejects when it is selected explicitly (strict), with the
// WGSL-only constructs it doesn't run, and how #ifdef keeps them out.
// koi-backends: vulkan,cpu
#include <koi.h>

__compute__ koi_workgroup_size(1, 1, 1)
void k_wgsl(int *p) {
  koiw_wgsl("$p[0] = 1;"); // expected-error {{koiw_wgsl is WebGPU-only: use it in __koiw_ code or under #ifdef __KOI_BACKEND_WEBGPU__ (Vulkan)}}
}

__compute__ koi_workgroup_size(1, 1, 1)
void k_ifdef(int *p) {
#ifdef __KOI_BACKEND_WEBGPU__
  koiw_wgsl("$p[0] = 1;");
#else
  p[0] = 1;
#endif
}

__compute__ koi_workgroup_size(1, 1, 1)
void k_texture(koi_texture2d t, float *o) { // expected-error {{textures and samplers are not supported on Vulkan yet (Vulkan)}}
  o[0] = 0.0f;
}

__vertex__ koi_f32_4 v_pos(void) { return koi_f32_4_splat(0.0f); } // expected-error {{shaders are not supported on Vulkan yet (Vulkan)}}

typedef struct { int a : 4; int b : 4; } Bits;
__compute__ koi_workgroup_size(1, 1, 1)
void k_bits(Bits *p) { p->a = 1; } // expected-error {{bit fields are not supported in device code (Vulkan)}}
