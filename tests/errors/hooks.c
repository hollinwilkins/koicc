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
__hook__ koi_hook_children(h_slots) float h_kid2(float x) { return x; } // expected-error {{has slots or children}}
__hook__ koi_hook_buffers(b) float h_bufs(float x) { return x; }
__hook__ koi_hook_children(h_bufs) float h_kid3(float x) { return x; } // expected-error {{has slots or children}}
__hook__ koi_hook_buffers(2b) float h_buf(float x) { return x; }    // expected-error {{the buffer slots' names}}
__hook__ koi_hook_textures(a) koi_hook_buffers(a) float h_both(float x) { return x; } // expected-error {{named twice}}
__hook__ koi_hook_buffers(a, b, c, d, e, f, g, h, i) float h_nine(float x) { return x; } // expected-error {{at most 8 buffer slots}}
// Many-hook points (koi_hook_many).
__hook__ koi_hook_many(w) float h_many(int w, float x) { return x; }
__hook__ koi_hook_many(nope) float h_many_name(int w, float x) { return x; } // expected-error {{isn't one}}
__hook__ koi_hook_many(w) float h_many_float(float w, float x) { return x; } // expected-error {{an int or unsigned parameter}}
__hook__ koi_hook_many(w) koi_hook_textures(t) float h_many_tex(int w) { return 0.0f; } // expected-error {{can't have texture slots yet}}
__hook__ koi_hook_many(w) koi_hook_children(h_ok) float h_many_kid(int w) { return 0.0f; } // expected-error {{can't have children yet}}
__hook__ koi_hook_children(h_many) float h_many_parent(float x) { return x; } // expected-error {{is a many-hook point}}
__hook__ koi_hook_many(w) koi_hook_buffers(koi_hu) float h_many_hu(int w) { return 0.0f; } // expected-error {{the uniforms' slot}}
__hook__ koi_hook_many(w) koi_hook_uniforms(16) koi_hook_buffers(a, b, c, d, e, f, g, h) float h_many_8(int w) { return 0.0f; } // expected-error {{at most 7 buffer slots}}
// Per-call params (koi_hook_params).
__hook__ koi_hook_buffers(a) koi_hook_params(a, at) float h_par(unsigned at, float x) { return x; }
__hook__ koi_hook_buffers(a) koi_hook_params(b, at) float h_par_slot(int at) { return 0.0f; } // expected-error {{isn't one of the point's buffer slots}}
__hook__ koi_hook_buffers(a) koi_hook_params(a, nope) float h_par_at(int at) { return 0.0f; } // expected-error {{isn't one of the hook point's parameters}}
__hook__ koi_hook_buffers(a) koi_hook_params(a, at) float h_par_float(float at) { return 0.0f; } // expected-error {{base is an int or unsigned parameter}}
__hook__ float h_body(float x) {
  float a[2];                                                   // expected-error {{default body must be hook source}}
  a[0] = x;
  return a[0];
}

__compute__ koi_workgroup_size(1, 1, 1)
void k_hooks(float *out) { out[0] = h_ok(1.0f); }
