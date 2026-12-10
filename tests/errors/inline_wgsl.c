// Inline WGSL and explicit bindings (M14): what the device pass rejects.
#include <koi.h>

typedef struct { int n; } S;
typedef struct { S inner; koi_f32_2x2 m; } O;
static const O glob = {{1}, {{{1.0f, 0.0f}, {0.0f, 1.0f}}}};
__device__ static int add(int *p, int v) { return p[0] + v; }
__device__ int helper(int v) { return v; }
int host_fn(int v) { return v; }

__compute__ koi_workgroup_size(1, 1, 1)
void k_names(int *p, koi_f32_4 v) {
  int x = 0;
  short s = 2;
  koi_wgsl("$x = $nope;");                // expected-error {{'$nope' does not name a parameter, local variable, built-in, constant, type or device function here}}
  koi_wgsl("$x = $p;");                   // expected-error {{'$p' is a pointer: inline WGSL reads and writes its memory as $p[i]}}
  koi_wgsl("$p[$x + 1] = $p[0];");        // fine
  koi_wgsl("$x = i32($s);");              // expected-error {{'$s' has type 'short', which inline WGSL cannot use}}
  koi_wgsl("$x = $add(1);");              // expected-error {{'$add' cannot be called from inline WGSL (it has pointer parameters)}}
  koi_wgsl("$x = $host_fn(1);");          // expected-error {{'$host_fn' is not a device function}}
  koi_wgsl("$x = $1;");                   // expected-error {{'$' in inline WGSL must be followed by a C name}}
  koi_wgsl("if ($x > 0) { $x = 1;");      // expected-error {{unclosed '{' in inline WGSL}}
  koi_wgsl("$x = (1));");                 // expected-error {{unmatched ')' in inline WGSL}}
  koi_wgsl("$x = $helper($x) + i32($v.x) + $S(1).n + $glob.inner.n + i32($glob.m.c[1].y);"); // fine
  koi_wgsl("$x = $glob.inner.count;");    // expected-error {{'count' is not a field of 'S'}}
  p[0] = x;
}

__device__ koi_wgsl_file("f.wgsl") int dev_file(int v); // expected-error {{koi_wgsl_file applies to kernels and shaders}}
__device__ int dev_bind(koi_binding(0, 0) int v) { return v; } // expected-error {{koi_binding applies to kernel and shader parameters}}

koi_wgsl_file("missing.wgsl") __compute__ koi_workgroup_size(1, 1, 1) // expected-error {{koi_wgsl_file: 'missing.wgsl' not found}}
void k_missing(koi_binding(0, 0) int *p);

koi_wgsl_file("missing2.wgsl") __compute__ koi_workgroup_size(1, 1, 1) // expected-error {{not found}}
void k_unbound(int *p); // expected-error {{parameter 'p' needs koi_binding(group, binding): every parameter of a kernel with a koi_wgsl_file body is bound by hand}}

__compute__ koi_workgroup_size(1, 1, 1)
void k_c_body(koi_binding(1, 0) int *p) { p[0] = 1; } // expected-error {{koi_binding is for kernels and shaders with a koi_wgsl_file body}}

__compute__ koi_workgroup_size(1, 1, 1)
void k_small(unsigned char *b, void *arena) {
  int x = 0;
  koi_wgsl("$x = i32($b[0]);");           // expected-error {{inline WGSL cannot index '$b': its elements are smaller than 32 bits}}
  koi_wgsl("$x = $arena[0];");            // expected-error {{inline WGSL cannot index '$arena': it is an arena pointer}}
  (void)x;
}

koi_wgsl_file("inline_wgsl.wgsl") __compute__ koi_workgroup_size(1, 1, 1)
void k_groups(koi_binding(2, 0) int *b,
              koi_binding(2, 0) int *c,      // expected-error {{binding 0 of group 2 is used by another parameter}}
              koi_binding(1, 3) koi_texture2d t,
              koi_binding(2, 7) void *arena); // expected-error {{arenas and arena allocators cannot have explicit bindings}}

koi_wgsl_file("inline_wgsl.wgsl") __compute__ koi_workgroup_size(1, 1, 1)
void k_range(koi_binding(4, 0) int *p); // expected-error {{koi_binding takes a group from 0 to 3}} expected-error {{needs koi_binding}}

typedef struct { koi_f32_4 pos __position__; } Pos;
__vertex__ Pos vs_mixed(koi_binding(0, 0) const float *a, const float *b) { // expected-error {{koi_binding is for kernels and shaders with a koi_wgsl_file body}}
  Pos o;
  o.pos = koi_f32_4_make(a[0], b[0], 0, 1);
  return o;
}
