// Inline WGSL and explicit bindings (M14): what the device pass rejects.
#include <cwua.h>

typedef struct { int n; } S;
typedef struct { S inner; cw_f32_2x2 m; } O;
static const O glob = {{1}, {{{1.0f, 0.0f}, {0.0f, 1.0f}}}};
__device__ static int add(int *p, int v) { return p[0] + v; }
__device__ int helper(int v) { return v; }
int host_fn(int v) { return v; }

__compute__ cw_workgroup_size(1, 1, 1)
void k_names(int *p, cw_f32_4 v) {
  int x = 0;
  short s = 2;
  cw_wgsl("$x = $nope;");                // expected-error {{'$nope' does not name a parameter, local variable, built-in, constant, type or device function here}}
  cw_wgsl("$x = $p;");                   // expected-error {{'$p' is a pointer: inline WGSL reads and writes its memory as $p[i]}}
  cw_wgsl("$p[$x + 1] = $p[0];");        // fine
  cw_wgsl("$x = i32($s);");              // expected-error {{'$s' has type 'short', which inline WGSL cannot use}}
  cw_wgsl("$x = $add(1);");              // expected-error {{'$add' cannot be called from inline WGSL (it has pointer parameters)}}
  cw_wgsl("$x = $host_fn(1);");          // expected-error {{'$host_fn' is not a device function}}
  cw_wgsl("$x = $1;");                   // expected-error {{'$' in inline WGSL must be followed by a C name}}
  cw_wgsl("if ($x > 0) { $x = 1;");      // expected-error {{unclosed '{' in inline WGSL}}
  cw_wgsl("$x = (1));");                 // expected-error {{unmatched ')' in inline WGSL}}
  cw_wgsl("$x = $helper($x) + i32($v.x) + $S(1).n + $glob.inner.n + i32($glob.m.c[1].y);"); // fine
  cw_wgsl("$x = $glob.inner.count;");    // expected-error {{'count' is not a field of 'S'}}
  p[0] = x;
}

__device__ cw_wgsl_file("f.wgsl") int dev_file(int v); // expected-error {{cw_wgsl_file applies to kernels and shaders}}
__device__ int dev_bind(cw_binding(0, 0) int v) { return v; } // expected-error {{cw_binding applies to kernel and shader parameters}}

cw_wgsl_file("missing.wgsl") __compute__ cw_workgroup_size(1, 1, 1) // expected-error {{cw_wgsl_file: 'missing.wgsl' not found}}
void k_missing(cw_binding(0, 0) int *p);

cw_wgsl_file("missing2.wgsl") __compute__ cw_workgroup_size(1, 1, 1) // expected-error {{not found}}
void k_unbound(int *p); // expected-error {{parameter 'p' needs cw_binding(group, binding): every parameter of a kernel with a cw_wgsl_file body is bound by hand}}

__compute__ cw_workgroup_size(1, 1, 1)
void k_c_body(cw_binding(1, 0) int *p) { p[0] = 1; } // expected-error {{cw_binding is for kernels and shaders with a cw_wgsl_file body}}

__compute__ cw_workgroup_size(1, 1, 1)
void k_small(unsigned char *b, void *arena) {
  int x = 0;
  cw_wgsl("$x = i32($b[0]);");           // expected-error {{inline WGSL cannot index '$b': its elements are smaller than 32 bits}}
  cw_wgsl("$x = $arena[0];");            // expected-error {{inline WGSL cannot index '$arena': it is an arena pointer}}
  (void)x;
}

cw_wgsl_file("inline_wgsl.wgsl") __compute__ cw_workgroup_size(1, 1, 1)
void k_groups(cw_binding(2, 0) int *b,
              cw_binding(2, 0) int *c,      // expected-error {{binding 0 of group 2 is used by another parameter}}
              cw_binding(1, 3) cw_texture2d t,
              cw_binding(2, 7) void *arena); // expected-error {{arenas and arena allocators cannot have explicit bindings}}

cw_wgsl_file("inline_wgsl.wgsl") __compute__ cw_workgroup_size(1, 1, 1)
void k_range(cw_binding(4, 0) int *p); // expected-error {{cw_binding takes a group from 0 to 3}} expected-error {{needs cw_binding}}

typedef struct { cw_f32_4 pos __position__; } Pos;
__vertex__ Pos vs_mixed(cw_binding(0, 0) const float *a, const float *b) { // expected-error {{cw_binding is for kernels and shaders with a cw_wgsl_file body}}
  Pos o;
  o.pos = cw_f32_4_make(a[0], b[0], 0, 1);
  return o;
}
