/*
 * cwua/vec.h - vector types shared by host and device code.
 *
 * Each type has the same size and alignment on the host as the matching WGSL
 * type has in GPU buffers, so structs containing them can be copied between
 * host and device unchanged.
 */
#ifndef CWUA_VEC_H
#define CWUA_VEC_H

/* Launch grid: number of workgroups in x, y, z. Host-side only. */
typedef struct cwua_dim3 { unsigned x, y, z; } cwua_dim3;
static inline cwua_dim3 cwua_dim3_make(unsigned x, unsigned y, unsigned z) {
  cwua_dim3 d = {x, y, z};
  return d;
}

/* vec3<u32>: 12 bytes of data, 16-byte alignment (WGSL storage layout). */
typedef struct cwua_uint3 { _Alignas(16) unsigned x; unsigned y, z; } cwua_uint3;

#endif /* CWUA_VEC_H */
