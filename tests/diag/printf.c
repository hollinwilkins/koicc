// Device printf and assert (M12) constructs that are rejected, with their messages.
#include <cwua.h>
#include <assert.h>
#include <stdio.h>

__compute__ cw_workgroup_size(1, 1, 1)
void k_bad(int *p, const char *s, float f, double d) { // expected-error {{'double' is not supported in device code}}
  printf(s);                         // expected-error {{needs a string literal format}}
  printf("%s\n", s);                 // expected-error {{takes only string literals}}
  printf("%ld\n", 1L);               // expected-error {{length modifier 'l' is not supported}}
  printf("%*d\n", 3, 4);             // expected-error {{'*' widths and precisions are not supported}}
  printf("%n\n", p);                 // expected-error {{conversion '%n' is not supported}}
  printf("%d %d\n", 1);              // expected-error {{has no argument}}
  printf("%d\n", 1, 2);              // expected-error {{more printf arguments than the format uses}}
  printf("%f\n", 1);                 // expected-error {{takes a float}}
  printf("%d\n", f);                 // expected-error {{takes an integer}}
  printf("%p\n", p);                 // expected-error {{takes arena pointers}}
  p[0] = printf("x\n");              // expected-error {{printf's result is not available}}
  p[1] = (assert(f > 0), 1);         // allowed: the comma's left side is a statement
}

typedef struct { cw_float4 pos __position__; } Pos;
__device__ static void helper(void) { printf("hi\n"); }
__vertex__ Pos vs_print(void) { // expected-error {{vertex shader 'vs_print' uses printf or assert}}
  helper();
  Pos o;
  o.pos = cw_float4_make(0, 0, 0, 1);
  return o;
}
