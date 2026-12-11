// Each backend API's texture and sampler types belong to its own code (and
// generic code takes the koi_ types; Vulkan's side is in
// backendapis_vulkan.c).
// koi-backends: webgpu,vulkan?,cpu
#include <koi.h>

__koiw_compute__ koi_workgroup_size(1, 1, 1)
void kw(koiv_texture2d t, float *p) { p[0] = koi_texture2d_load(t, koi_i32_2_make(0, 0), 0).x; } // expected-error {{'koiv_texture2d' is a Vulkan type; WebGPU code can't use it (use the koiw_ or generic koi_ types)}}

__compute__ koi_workgroup_size(1, 1, 1)
void kg(koiv_texture2d t, float *p) { p[0] = koi_texture2d_load(t, koi_i32_2_make(0, 0), 0).x; } // expected-error {{'koiv_texture2d' is a Vulkan type; WebGPU code can't use it (use the koiw_ or generic koi_ types)}}

__koiv_fragment__ koi_f32_4 fv_ok(koi_f32_4 pos, koiv_texture2d t, koi_sampler s) {
  return koi_texture2d_sample(t, s, koi_f32_2_make(pos.x, pos.y));
}
