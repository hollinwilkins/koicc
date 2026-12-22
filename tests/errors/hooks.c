// Hook points (M29) koicc rejects, with their messages.
#include <koi.h>

__hook__ float h_ok(float x) { return x; }
__hook__ koi_hook_textures(a) float h_slots(float x) { return x; }

static __hook__ float h_static(float x) { return x; }          // expected-error {{must have external linkage}}
typedef struct { float a; } HStruct;
__hook__ HStruct h_struct(float x) { HStruct r = {x}; return r; } // expected-error {{a hook point returns}}
__hook__ float h_ptr(float *p) { return 0.0f; }                 // expected-error {{a hook point's parameters are}}
__hook__ koi_hook_uniforms(2048) float h_big(float x) { return x; } // expected-error {{from 0 to 1024}}
__hook__ koi_hook_textures(1x) float h_slot(float x) { return x; }  // expected-error {{the texture slots' names}}
__hook__ koi_hook_children(h_none) float h_kid(float x) { return x; } // expected-error {{isn't a hook point declared in this file}}
__hook__ koi_hook_children(h_slots) float h_kid2(float x) { return x; } // expected-error {{has texture slots or children}}
__hook__ float h_body(float x) {
  float a[2];                                                   // expected-error {{default body must be hook source}}
  a[0] = x;
  return a[0];
}

__compute__ koi_workgroup_size(1, 1, 1)
void k_hooks(float *out) { out[0] = h_ok(1.0f); }
