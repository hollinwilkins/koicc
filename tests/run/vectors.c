/* CWUA vector and matrix types: typed functions, generic macros, component
 * access, vectors in buffers and as by-value kernel parameters. */
#include "../include/check.h"

__host__ __device__ static cwua_float4 fvec(int i, cwua_float3 k) {
  cwua_float3 a = cwua_float3_make((float)i, 1.0f, -2.0f), b = cwua_add(a, k);
  cwua_float3 c = cwua_cross(a, b);
  float d = cwua_dot(a, cwua_scale(b, 0.5f));
  cwua_float3 m = cwua_clamp(cwua_sub(c, b), cwua_float3_splat(-4.0f), cwua_float3_splat(4.0f));
  m = cwua_max(cwua_min(m, a), cwua_neg(b));
  m.y *= 2.0f;
  cwua_float4 r = {m.x, m.y, m.z, d};
  r = cwua_mul(r, cwua_abs(cwua_float4_make(1.0f, -2.0f, 0.5f, -1.0f)));
  return cwua_div(r, cwua_float4_splat(2.0f));
}

__host__ __device__ static cwua_int4 ivec(int i) {
  cwua_int2 a = {i, -i};
  cwua_int4 v = cwua_int4_make(a.x, a.y, i * 3, 7);
  v = cwua_add(v, cwua_abs(cwua_neg(v)));
  cwua_uint3 u = cwua_uint3_make((unsigned)i, 2u, 3u);
  u = cwua_max(cwua_mul(u, u), cwua_uint3_splat(5u));
  v.w = cwua_dot(v, v) + (int)cwua_dot(u, u);
  return v;
}

__host__ __device__ static cwua_float4 mat(int i) {
  cwua_float4x4 m = cwua_float4x4_identity();
  m.c[1].x = (float)i; /* column 1, row 0 */
  m.c[3] = cwua_float4_make(1.0f, 2.0f, 3.0f, 1.0f);
  cwua_float4x4 t = cwua_transpose(m);
  cwua_float4x4 p = cwua_mul(m, t);
  cwua_float2x2 s = {{{1.0f, 2.0f}, {3.0f, 4.0f}}};
  cwua_float2 w = cwua_mul(s, cwua_float2_make(1.0f, (float)i));
  cwua_float3x3 r = cwua_float3x3_make(cwua_float3_make(0, 1, 0), cwua_float3_make(-1, 0, 0), cwua_float3_make(0, 0, 1));
  cwua_float3 q = cwua_mul(r, cwua_float3_make(1.0f, 2.0f, 3.0f));
  cwua_float4 v = cwua_mul(p, cwua_float4_make(1.0f, 1.0f, 1.0f, 1.0f));
  return cwua_add(v, cwua_float4_make(w.x, w.y, q.x, q.y));
}

__compute__ cwua_workgroup_size(32, 1, 1)
void k_vectors(cwua_float4 *fo, cwua_int4 *io, cwua_float4 *mo, cwua_float3 *v3, cwua_float3 k, int n) {
  int i = cwua_global_id.x;
  if (i >= n) return;
  fo[i] = fvec(i, k);
  io[i] = ivec(i);
  mo[i] = mat(i);
  v3[i] = cwua_add(v3[i], k); /* vec3 buffer: 16-byte stride */
}

static int near(float a, float b) { float d = a - b; return d <= 1e-4f && -d <= 1e-4f; }

int main(void) {
  CHECK(sizeof(cwua_float3) == 16 && _Alignof(cwua_float3) == 16 && sizeof(cwua_float2) == 8);
  CHECK(sizeof(cwua_float3x3) == 48 && sizeof(cwua_float2x2) == 16 && sizeof(cwua_half3) == 8);
  enum { N = 50 };
  static cwua_float4 fo[N], mo[N];
  static cwua_int4 io[N];
  static cwua_float3 v3[N];
  cwua_float3 k = {0.5f, -1.0f, 2.0f};
  for (int i = 0; i < N; ++i) v3[i] = cwua_float3_make((float)i, 0.0f, 1.0f);
  OK(cwua_init_default(NULL));
  cwua_float4 *dfo, *dmo;
  cwua_int4 *dio;
  cwua_float3 *dv3;
  OK(cwua_malloc((void **)&dfo, sizeof fo));
  OK(cwua_malloc((void **)&dio, sizeof io));
  OK(cwua_malloc((void **)&dmo, sizeof mo));
  OK(cwua_malloc((void **)&dv3, sizeof v3));
  OK(cwua_memcpy(dv3, v3, sizeof v3));
  OK(cwua_launch(k_vectors, cwua_dim3_make((N + 31) / 32, 1, 1), dfo, dio, dmo, dv3, k, N));
  OK(cwua_memcpy(fo, dfo, sizeof fo));
  OK(cwua_memcpy(io, dio, sizeof io));
  OK(cwua_memcpy(mo, dmo, sizeof mo));
  OK(cwua_memcpy(v3, dv3, sizeof v3));
  for (int i = 0; i < N; ++i) {
    cwua_float4 f = fvec(i, k), m = mat(i);
    cwua_int4 v = ivec(i);
    CHECK(near(fo[i].x, f.x) && near(fo[i].y, f.y) && near(fo[i].z, f.z) && near(fo[i].w, f.w));
    CHECK(io[i].x == v.x && io[i].y == v.y && io[i].z == v.z && io[i].w == v.w);
    CHECK(near(mo[i].x, m.x) && near(mo[i].y, m.y) && near(mo[i].z, m.z) && near(mo[i].w, m.w));
    CHECK(v3[i].x == (float)i + 0.5f && v3[i].y == -1.0f && v3[i].z == 3.0f);
  }
  return 0;
}
