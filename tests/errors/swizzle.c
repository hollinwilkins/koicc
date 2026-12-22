// Swizzle functions (M29) that don't compile, with their messages.
#include <koi.h>

__compute__ koi_workgroup_size(1, 1, 1)
void k_bad(koi_f32_4 *out, koi_f32_2 *in, int n) {
  out[0] = koi_f32_4_swizzle4(out[1], 0, n, 1, 2);       // expected-error {{needs constant component indices from 0 to 3}}
  out[1] = koi_f32_4_with2(out[1], in[0], 1, 4);         // expected-error {{needs constant component indices from 0 to 3}}
  out[2] = koi_f32_4_with2(out[1], in[0], 2, 2);         // expected-error {{sets a component twice}}
  out[3] = koi_f32_2_swizzle4(in[0], 0, 1, 2, 0);        // expected-error {{needs constant component indices from 0 to 1}}
  koi_f32_3 v = koi_xyz(in[0]);                          // expected-error {{not compatible with any generic association}}
  out[4] = koi_f32_4_make(v.x, v.y, v.z, 0.0f);
}
