// Host/device rules, checked by the device pass over the whole file.
#include <cwua.h>

__device__ int dev(int x) { return x + 1; }
int host_only(int x) { return x * 2; }
__host__ __device__ int both(int x) { return dev(x); }   // expected-error {{cannot call __device__ function 'dev' from host code}}

__compute__ cwua_workgroup_size(1, 1, 1) void k(int *p) {
  p[0] = host_only(1);                                  // expected-error {{cannot call host function 'host_only' from device code}}
  p[1] = dev(2) + both(3);
}

void host(int *p) {
  dev(1);                                               // expected-error {{cannot call __device__ function 'dev' from host code}}
  k(p);                                                 // expected-error {{kernels cannot be called directly}}
  unsigned i = cwua_global_id.x;                        // expected-error {{device built-ins}}
  (void)i;
  cwua_launch(k, cwua_dim3_make(1, 1, 1), p);
}

int not_a_function __device__;                           // expected-error {{'cwua_device' only applies to functions}}
