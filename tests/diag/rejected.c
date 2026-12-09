// Device constructs that are rejected, one per line, each with its message.
#include <cwua.h>
#include <limits.h>

typedef struct { int ok; _Bool flag; } HasBool;
typedef struct __attribute__((packed)) { int a; float b; } Packed;
extern const int kElsewhere;
static int mutable_global;
__workgroup__ int wg_shared;
__workgroup__ int wg_init = 3;                                     // expected-error {{cannot have an initializer}}

__device__ int fallthrough(int x) {
  int r = 0;
  switch (x) {
  case 0:
    r = 1;
  case 1:                                                          // expected-error {{falling through into this case}}
    r += 2;
    break;
  }
  return r;
}
__device__ int duff(int x) {
  switch (x) {
  case 0: {
  case 1:                                                          // expected-error {{case labels must be directly inside the switch body}}
    x++;
  }
  }
  return x;
}
__device__ int before_case(int x) {
  switch (x) {
    x++;                                                           // expected-error {{statements before the first case label}}
  case 0: break;
  }
  return x;
}
__device__ int ranges(int x) {
  switch (x) {
  case 1 ... 3: return 1;                                          // expected-error {{case ranges}}
  }
  return 0;
}
__device__ int consts(int x) {
  int a = INT_MAX + 1;                                             // expected-error {{integer overflow in a constant expression}}
  int b = x / 0;                                                   // expected-error {{integer division by zero}}
  int c = x % (2 - 2);                                             // expected-error {{integer division by zero}}
  int d = x << 32;                                                 // expected-error {{shift count 32 is out of range}}
  float e = 1e40f;                                                 // expected-error {{this constant is infinite as a float}}
  return a + b + c + d + (int)e;
}
__device__ int small_types(int x) {
  char c = (char)x;                                                // expected-error 2 {{'char' is not supported as a value type}}
  short s = (short)x;                                              // expected-error 2 {{'short' is not supported as a value type}}
  return c + s;                                                    // expected-error {{'char' is not supported}} expected-error {{'short' is not supported}}
}
__device__ int globals(void) {
  static int counter;                                              // expected-error {{static local variables are not supported}}
  return mutable_global + kElsewhere;                              // expected-error {{global variable 'mutable_global'}} expected-error {{constant 'kElsewhere' must be defined}}
}
__host__ __device__ int both_wg(void) { return wg_shared; }        // expected-error {{cannot be used in host code}} expected-error {{cannot be used in a __host__ __device__ function}}
__device__ int vararg(int n, ...) { return n; }                    // expected-error {{variadic functions}}
__device__ int misc(int x) {
  const char *s = "text";                                          // expected-error {{pointers are only supported as kernel parameters}} expected-error {{strings are not supported}}
  int *p = &x;                                                     // expected-error {{pointers are only supported as kernel parameters}} expected-error {{taking the address}}
  int y = ({ x + 1; });                                            // expected-error {{statement expressions}}
  int z = x ?: 3;                                                  // expected-error {{'BinaryConditionalOperator' is not supported}}
  long long w = 0;                                                 // expected-error 2 {{64-bit integer type}}
  return y + z;
}

__compute__ cwua_workgroup_size(1, 1, 1) void flag_param(int *out, _Bool b) { out[0] = b; } // expected-error {{_Bool kernel parameters}}
__compute__ cwua_workgroup_size(1, 1, 1) void bool_buffer(HasBool *h) { h[0].ok = 1; }      // expected-error {{cannot be shared with the host: field 'flag': '_Bool' cannot be stored}}
__compute__ cwua_workgroup_size(1, 1, 1) void packed(Packed *p) { p[0].a = 1; }            // expected-error {{packed structs}}

void host_code(void) {
  wg_shared = 1;                                                   // expected-error {{__workgroup__ variables cannot be used in host code}}
  cwua_workgroup_barrier();                                        // expected-error {{cannot call __device__ function 'cwua_workgroup_barrier'}}
}
