/* CWUA vector and matrix types: typed functions, generic macros, component
 * access, vectors in buffers and as by-value kernel parameters. */
#include "cwtest.h"

/* Host code here uses vec.h's SIMD versions (M15): SSE2 natively, SIMD128 on
 * wasm (the tests build with -msimd128). */
#if !defined(__CW_DEVICE__) && (defined(__x86_64__) || defined(__aarch64__) || defined(__wasm__)) && !defined(CW_SIMD)
#  error "vec.h should use SIMD on this target"
#endif

__host__ __device__ static cw_float4 fvec(int i, cw_float3 k) {
  cw_float3 a = cw_float3_make((float)i, 1.0f, -2.0f), b = cw_add(a, k);
  cw_float3 c = cw_cross(a, b);
  float d = cw_dot(a, cw_scale(b, 0.5f));
  cw_float3 m = cw_clamp(cw_sub(c, b), cw_float3_splat(-4.0f), cw_float3_splat(4.0f));
  m = cw_max(cw_min(m, a), cw_neg(b));
  m.y *= 2.0f;
  cw_float4 r = {m.x, m.y, m.z, d};
  r = cw_mul(r, cw_abs(cw_float4_make(1.0f, -2.0f, 0.5f, -1.0f)));
  return cw_div(r, cw_float4_splat(2.0f));
}

__host__ __device__ static cw_int4 ivec(int i) {
  cw_int2 a = {i, -i};
  cw_int4 v = cw_int4_make(a.x, a.y, i * 3, 7);
  v = cw_add(v, cw_abs(cw_neg(v)));
  cw_uint3 u = cw_uint3_make((unsigned)i, 2u, 3u);
  u = cw_max(cw_mul(u, u), cw_uint3_splat(5u));
  v.w = cw_dot(v, v) + (int)cw_dot(u, u);
  return v;
}

__host__ __device__ static cw_float4 mat(int i) {
  cw_float4x4 m = cw_float4x4_identity();
  m.c[1].x = (float)i; /* column 1, row 0 */
  m.c[3] = cw_float4_make(1.0f, 2.0f, 3.0f, 1.0f);
  cw_float4x4 t = cw_transpose(m);
  cw_float4x4 p = cw_mul(m, t);
  cw_float2x2 s = {{{1.0f, 2.0f}, {3.0f, 4.0f}}};
  cw_float2 w = cw_mul(s, cw_float2_make(1.0f, (float)i));
  cw_float3x3 r = cw_float3x3_make(cw_float3_make(0, 1, 0), cw_float3_make(-1, 0, 0), cw_float3_make(0, 0, 1));
  cw_float3 q = cw_mul(r, cw_float3_make(1.0f, 2.0f, 3.0f));
  cw_float4 v = cw_mul(p, cw_float4_make(1.0f, 1.0f, 1.0f, 1.0f));
  return cw_add(v, cw_float4_make(w.x, w.y, q.x, q.y));
}

__compute__ cw_workgroup_size(32, 1, 1)
void k_vectors(cw_float4 *fo, cw_int4 *io, cw_float4 *mo, cw_float3 *v3, cw_float3 k, int n) {
  int i = cw_global_id.x;
  if (i >= n) return;
  fo[i] = fvec(i, k);
  io[i] = ivec(i);
  mo[i] = mat(i);
  v3[i] = cw_add(v3[i], k); /* vec3 buffer: 16-byte stride */
}

static int near(float a, float b) { float d = a - b; return d <= 1e-4f && -d <= 1e-4f; }

void test_vectors(void) {
  CHECK(sizeof(cw_float3) == 16 && _Alignof(cw_float3) == 16 && sizeof(cw_float2) == 8);
  CHECK(sizeof(cw_float3x3) == 48 && sizeof(cw_float2x2) == 16 && sizeof(cw_half3) == 8);
  enum { N = 50 };
  static cw_float4 fo[N], mo[N];
  static cw_int4 io[N];
  static cw_float3 v3[N];
  cw_float3 k = {0.5f, -1.0f, 2.0f};
  for (int i = 0; i < N; ++i) v3[i] = cw_float3_make((float)i, 0.0f, 1.0f);
  cw_float4 *dfo, *dmo;
  cw_int4 *dio;
  cw_float3 *dv3;
  OK(cw_malloc((void **)&dfo, sizeof fo));
  OK(cw_malloc((void **)&dio, sizeof io));
  OK(cw_malloc((void **)&dmo, sizeof mo));
  OK(cw_malloc((void **)&dv3, sizeof v3));
  OK(cw_memcpy(dv3, v3, sizeof v3));
  OK(cw_launch(k_vectors, cw_dim3_make((N + 31) / 32, 1, 1), dfo, dio, dmo, dv3, k, N));
  OK(cw_memcpy(fo, dfo, sizeof fo));
  OK(cw_memcpy(io, dio, sizeof io));
  OK(cw_memcpy(mo, dmo, sizeof mo));
  OK(cw_memcpy(v3, dv3, sizeof v3));
  for (int i = 0; i < N; ++i) {
    cw_float4 f = fvec(i, k), m = mat(i);
    cw_int4 v = ivec(i);
    CHECK(near(fo[i].x, f.x) && near(fo[i].y, f.y) && near(fo[i].z, f.z) && near(fo[i].w, f.w));
    CHECK(io[i].x == v.x && io[i].y == v.y && io[i].z == v.z && io[i].w == v.w);
    CHECK(near(mo[i].x, m.x) && near(mo[i].y, m.y) && near(mo[i].z, m.z) && near(mo[i].w, m.w));
    CHECK(v3[i].x == (float)i + 0.5f && v3[i].y == -1.0f && v3[i].z == 3.0f);
  }
}
