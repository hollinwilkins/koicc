// Constructs with no WGSL equivalent are errors, never silently dropped.
#include <cwua.h>

int counter;
union U { int i; float f; };

__device__ double twice(double x) { return x * 2; }      // expected-error 3 {{'double' is not supported}}
__device__ long long wide(int x) { return x; }           // expected-error 2 {{64-bit integer type 'long long'}}
__device__ float half(float x) { return x * 0.5; }      // expected-error {{unsuffixed floating constant}}
__device__ int global(void) { return counter; }          // expected-error {{global variable 'counter'}}
__device__ int rec(int x) { if (x) return rec(x - 1); return 0; } // expected-error {{recursion is not supported}}
__device__ int jump(int x) {
  if (x) goto out;                                       // expected-error {{goto and labels}}
out:                                                     // expected-error {{goto and labels}}
  return x;
}
__device__ int un(union U u) { return u.i; }             // expected-error {{unions are not supported}}
__device__ int indirect(int (*f)(int)) { return f(1); }  // expected-error {{pointer parameters must point to a complete non-pointer type}} expected-error {{calls through function pointers}}

static __compute__ cwua_workgroup_size(1, 1, 1) void hidden(int *p) { p[0] = 0; } // expected-error {{kernels must have external linkage}}
__compute__ void no_size(int *p) { p[0] = 0; }           // expected-error {{needs a cwua_workgroup_size}}
__compute__ cwua_workgroup_size(1, 1, 1) int value(int *p) { return 0; } // expected-error {{kernels must return void}}
__compute__ cwua_workgroup_size(0, 1, 1) void zero(int *p) { p[0] = 0; } // expected-error {{positive integer constants}} expected-error {{needs a cwua_workgroup_size}}
__compute__ cwua_workgroup_size(1, 1, 1) void vp(void *p) {}            // expected-error {{must point to a complete non-pointer type}}
