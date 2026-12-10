// Host/device rules, checked by the device pass over the whole file.
#include <koi.h>

__device__ int dev(int x) { return x + 1; }
int host_only(int x) { return x * 2; }
__host__ __device__ int both(int x) { return dev(x); }   // expected-error {{cannot call __device__ function 'dev' from host code}}

__compute__ koi_workgroup_size(1, 1, 1) void k(int *p) {
  p[0] = host_only(1);                                  // expected-error {{cannot call host function 'host_only' from device code}}
  p[1] = dev(2) + both(3);
}

void host(int *p, koi_dptr(int) d) {
  dev(1);                                               // expected-error {{cannot call __device__ function 'dev' from host code}}
  k(p);                                                 // expected-error {{kernels cannot be called directly}}
  unsigned i = koi_global_id.x;                        // expected-error {{device built-ins}}
  (void)i;
  koi_launch(k, koi_dim3_make(1, 1, 1), d);
}

int not_a_function __device__;                           // expected-error {{'koi_device' only applies to functions}}
