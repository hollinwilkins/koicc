// Pointer, byte and atomic constructs that are rejected, with their messages.
#include <koi.h>
#include <stdatomic.h>

typedef struct { int a; float b[4]; } S;
__workgroup__ int wg_scalar;
__workgroup__ float wg_floats[8];
__device__ static int takes(const int *p) { return *p; }
__device__ int *ret_ptr(int *p) { return p; }                   // expected-error {{a device function returning a pointer needs an arena parameter}}

__compute__ koi_workgroup_size(1, 1, 1)
void k_bad(int *buf, float *fb, S *sb, unsigned char *bytes, short *halfs, _Atomic int *at,
           _Atomic unsigned char *abytes, int *other) {
  int local[4] = {0};
  int *p = buf;
  p = local;                                                     // expected-error {{given pointers into different arrays or buffers}}
  int *q = 0;
  float *f = (float *)buf;                                       // expected-error {{only arena pointers}}
  int *field = &sb->a;                                           // expected-error {{pointers to struct fields are not supported}}
  float *arr = sb->b;                                            // expected-error {{pointers into struct fields or nested arrays}}
  int c = takes(&wg_scalar);                                     // expected-error {{pointers to scalar global variables cannot be passed}}
  c += takes((const int *)fb);                                   // expected-error {{only arena pointers}}
  bytes[0] = 1;                                                  // expected-error {{storing a single byte or 16-bit value is not supported}}
  halfs[1] += 2;                                                 // expected-error {{storing a single byte or 16-bit value is not supported}}
  unsigned char uc = bytes[1];                                   // expected-error {{the address of a 'unsigned char' variable cannot be taken}}
  (void)&uc;
  int x = *at;                                                   // expected-error {{plain access to an _Atomic object implies seq_cst}}
  *at = 3;                                                       // expected-error {{plain assignment to an _Atomic object implies seq_cst}}
  atomic_fetch_add(at, 1);                                       // expected-error {{only memory_order_relaxed is supported}}
  atomic_fetch_add_explicit(at, 1, memory_order_seq_cst);        // expected-error {{only memory_order_relaxed is supported}}
  atomic_fetch_add_explicit(abytes, 1, memory_order_relaxed);    // expected-error {{only atomic loads and stores are supported on _Atomic char and short}}
  int d = (int)(buf < other);                                    // expected-error {{must point into the same array or buffer}}
  int e = (int)(p == 0);                                         // expected-error {{can be null in device code}}
  int *g = x ? buf : other;                                      // expected-error {{both pointers of '?:' must point into the same array}}
  ptrdiff_t pd = q - p;                                          // expected-error {{can be null in device code}} expected-error {{'ptrdiff_t' is 64-bit on this host, which device code does not support; use 'koi_ptrdiff'}}
  size_t sz = 4;                                                 // expected-error {{use 'koi_size'}}
  koi_ptrdiff ok_pd = q - p;                                      // expected-error {{can be null in device code}}
  buf[0] = c + x + d + e + (int)(q - p) + // expected-error {{can be null in device code}}
           (int)*f + *field + (int)arr[0] + *g + ok_pd;
  (void)pd;
  (void)sz;
  (void)uc;
  (void)wg_floats;
}
