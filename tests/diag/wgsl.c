// Errors found by Tint in the generated WGSL are reported at the C source
// that produced it.
#include <cwua.h>

__device__ static void sync_if(int v) {                            // expected-note {{parameter 'v' of 'sync_if' may be non-uniform}}
  if (v > 3)                                                       // expected-note {{control flow depends on possibly non-uniform value}}
    cwua_workgroup_barrier();                                      // expected-error {{WGSL: 'workgroupBarrier' must only be called from uniform control flow}}
}

__compute__ cwua_workgroup_size(64, 1, 1) void k(int *p) {
  sync_if(p[cwua_local_index]);                                    // expected-note {{possibly non-uniform value passed here}} expected-note {{reading from read_write storage buffer 'p' may result in a non-uniform value}}
}

__compute__ cwua_workgroup_size(64, 1, 1) void k2(int *p) {
  if (cwua_local_index < 32u) {                                    // expected-note {{control flow depends}} expected-note {{reading from module-scope private variable 'cwua_local_index'}}
    cwua_storage_barrier();                                        // expected-error {{WGSL: 'storageBarrier' must only be called from uniform control flow}}
  }
}
