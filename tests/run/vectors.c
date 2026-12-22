/* Koi vector and matrix types: typed functions, generic macros, component
 * access, vectors in buffers and as by-value kernel parameters. */
#include "koitest.h"

/* Host code here uses vec.h's SIMD versions (M15): SSE2 natively, SIMD128 on
 * wasm (the tests build with -msimd128). */
#if !defined(__KOI_DEVICE__) && (defined(__x86_64__) || defined(__aarch64__) || defined(__wasm__)) && !defined(KOI_SIMD)
#  error "vec.h should use SIMD on this target"
#endif

__host__ __device__ static koi_f32_4 fvec(int i, koi_f32_3 k) {
  koi_f32_3 a = koi_f32_3_make((float)i, 1.0f, -2.0f), b = koi_add(a, k);
  koi_f32_3 c = koi_cross(a, b);
  float d = koi_dot(a, koi_scale(b, 0.5f));
  koi_f32_3 m = koi_clamp(koi_sub(c, b), koi_f32_3_splat(-4.0f), koi_f32_3_splat(4.0f));
  m = koi_max(koi_min(m, a), koi_neg(b));
  m.y *= 2.0f;
  koi_f32_4 r = {m.x, m.y, m.z, d};
  r = koi_mul(r, koi_abs(koi_f32_4_make(1.0f, -2.0f, 0.5f, -1.0f)));
  return koi_div(r, koi_f32_4_splat(2.0f));
}

__host__ __device__ static koi_i32_4 ivec(int i) {
  koi_i32_2 a = {i, -i};
  koi_i32_4 v = koi_i32_4_make(a.x, a.y, i * 3, 7);
  v = koi_add(v, koi_abs(koi_neg(v)));
  koi_u32_3 u = koi_u32_3_make((unsigned)i, 2u, 3u);
  u = koi_max(koi_mul(u, u), koi_u32_3_splat(5u));
  v.w = koi_dot(v, v) + (int)koi_dot(u, u);
  return v;
}

__host__ __device__ static koi_f32_4 mat(int i) {
  koi_f32_4x4 m = koi_f32_4x4_identity();
  m.c[1].x = (float)i; /* column 1, row 0 */
  m.c[3] = koi_f32_4_make(1.0f, 2.0f, 3.0f, 1.0f);
  koi_f32_4x4 t = koi_transpose(m);
  koi_f32_4x4 p = koi_mul(m, t);
  koi_f32_2x2 s = {{{1.0f, 2.0f}, {3.0f, 4.0f}}};
  koi_f32_2 w = koi_mul(s, koi_f32_2_make(1.0f, (float)i));
  koi_f32_3x3 r = koi_f32_3x3_make(koi_f32_3_make(0, 1, 0), koi_f32_3_make(-1, 0, 0), koi_f32_3_make(0, 0, 1));
  koi_f32_3 q = koi_mul(r, koi_f32_3_make(1.0f, 2.0f, 3.0f));
  koi_f32_4 v = koi_mul(p, koi_f32_4_make(1.0f, 1.0f, 1.0f, 1.0f));
  return koi_add(v, koi_f32_4_make(w.x, w.y, q.x, q.y));
}

__compute__ koi_workgroup_size(32, 1, 1)
void k_vectors(koi_f32_4 *fo, koi_i32_4 *io, koi_f32_4 *mo, koi_f32_3 *v3, koi_f32_3 k, int n) {
  int i = koi_global_id.x;
  if (i >= n) return;
  fo[i] = fvec(i, k);
  io[i] = ivec(i);
  mo[i] = mat(i);
  v3[i] = koi_add(v3[i], k); /* vec3 buffer: 16-byte stride */
}

static int near(float a, float b) { float d = a - b; return d <= 1e-4f && -d <= 1e-4f; }

void test_vectors(void) {
  CHECK(sizeof(koi_f32_3) == 16 && _Alignof(koi_f32_3) == 16 && sizeof(koi_f32_2) == 8);
  CHECK(sizeof(koi_f32_3x3) == 48 && sizeof(koi_f32_2x2) == 16 && sizeof(koi_f16_3) == 8);
  enum { N = 50 };
  static koi_f32_4 fo[N], mo[N];
  static koi_i32_4 io[N];
  static koi_f32_3 v3[N];
  koi_f32_3 k = {0.5f, -1.0f, 2.0f};
  for (int i = 0; i < N; ++i) v3[i] = koi_f32_3_make((float)i, 0.0f, 1.0f);
  koi_dptr(koi_f32_4) dfo, dmo;
  koi_dptr(koi_i32_4) dio;
  koi_dptr(koi_f32_3) dv3;
  OK(koi_malloc(&dfo, sizeof fo));
  OK(koi_malloc(&dio, sizeof io));
  OK(koi_malloc(&dmo, sizeof mo));
  OK(koi_malloc(&dv3, sizeof v3));
  OK(koi_memcpy(dv3, v3, sizeof v3));
  OK(koi_launch(k_vectors, koi_dim3_make((N + 31) / 32, 1, 1), dfo, dio, dmo, dv3, k, N));
  OK(koi_memcpy(fo, dfo, sizeof fo));
  OK(koi_memcpy(io, dio, sizeof io));
  OK(koi_memcpy(mo, dmo, sizeof mo));
  OK(koi_memcpy(v3, dv3, sizeof v3));
  for (int i = 0; i < N; ++i) {
    koi_f32_4 f = fvec(i, k), m = mat(i);
    koi_i32_4 v = ivec(i);
    CHECK(near(fo[i].x, f.x) && near(fo[i].y, f.y) && near(fo[i].z, f.z) && near(fo[i].w, f.w));
    CHECK(io[i].x == v.x && io[i].y == v.y && io[i].z == v.z && io[i].w == v.w);
    CHECK(near(mo[i].x, m.x) && near(mo[i].y, m.y) && near(mo[i].z, m.z) && near(mo[i].w, m.w));
    CHECK(v3[i].x == (float)i + 0.5f && v3[i].y == -1.0f && v3[i].z == 3.0f);
  }
}

/* Swizzles as functions (M29): by name, by index and typed, reading and
 * replacing components, in host and device code. */
__host__ __device__ static void swz(int i, koi_f32_4 *fo, koi_i32_4 *io, koi_u32_4 *uo) {
  koi_f32_4 a = koi_f32_4_make((float)i, 1.0f, 2.0f, 3.0f);
  koi_f32_3 b = koi_zyx(a);                                 /* (2, 1, i) */
  koi_f32_2 c = koi_ww(a);                                  /* (3, 3) */
  koi_f32_4 d = koi_with_zx(a, koi_f32_2_make(c.x, 9.0f));  /* (9, 1, 3, 3) */
  d = koi_add(d, koi_wzyx(a));                              /* + (3, 2, 1, i) */
  koi_f32_3 e = koi_with_xy(b, koi_yx(koi_xy(a)));          /* (1, i, i) */
  koi_f32_2 g = koi_swizzle2(e, 2, 0);                      /* (i, 1) */
  koi_f32_4 h = koi_f32_3_swizzle4(e, 0, 0, 1, 2);          /* (1, 1, i, i) */
  h = koi_with3(h, koi_f32_3_make(g.x, g.y, 7.0f), 3, 1, 0); /* (7, 1, i, i) */
  *fo = koi_add(koi_mul(d, h), koi_f32_4_make(g.x, g.y, e.z, koi_f32_4_with2(a, g, 2, 3).w));
  koi_i32_3 v = koi_i32_3_make(i, -i, 5);
  koi_i32_4 r = koi_xyzx(v);
  *io = koi_with_yw(r, koi_i32_2_make(koi_zy(v).y * 2, 11));
  koi_u32_2 x = koi_u32_2_make((unsigned)i, 7u);
  koi_u32_4 u = koi_yxxy(x);
  *uo = koi_with_wx(u, koi_yx(x));
}

__compute__ koi_workgroup_size(32, 1, 1)
void k_swizzles(koi_f32_4 *fo, koi_i32_4 *io, koi_u32_4 *uo, int n) {
  int i = koi_global_id.x;
  if (i >= n) return;
  swz(i, &fo[i], &io[i], &uo[i]);
}

void test_swizzles(void) {
  /* the host's functions against values worked out by hand */
  koi_f32_4 a = koi_f32_4_make(0, 1, 2, 3), w = koi_with_zx(a, koi_f32_2_make(8, 9));
  koi_f32_3 z = koi_zyx(a);
  CHECK(z.x == 2 && z.y == 1 && z.z == 0);
  CHECK(w.x == 9 && w.y == 1 && w.z == 8 && w.w == 3);
  koi_u32_4 q = koi_swizzle4(koi_u32_2_make(4, 5), 1, 1, 0, 1);
  CHECK(q.x == 5 && q.y == 5 && q.z == 4 && q.w == 5);
  koi_f32_4 hf;
  koi_i32_4 hi;
  koi_u32_4 hu;
  swz(5, &hf, &hi, &hu); /* d (12, 3, 4, 8), h (7, 1, 5, 5), g (5, 1), e.z 5, with2.w 1 */
  CHECK(hf.x == 89 && hf.y == 4 && hf.z == 25 && hf.w == 41);
  CHECK(hi.x == 5 && hi.y == -10 && hi.z == 5 && hi.w == 11);
  CHECK(hu.x == 5 && hu.y == 5 && hu.z == 5 && hu.w == 7);

  enum { N = 40 };
  static koi_f32_4 fo[N];
  static koi_i32_4 io[N];
  static koi_u32_4 uo[N];
  koi_dptr(koi_f32_4) dfo;
  koi_dptr(koi_i32_4) dio;
  koi_dptr(koi_u32_4) duo;
  OK(koi_malloc(&dfo, sizeof fo));
  OK(koi_malloc(&dio, sizeof io));
  OK(koi_malloc(&duo, sizeof uo));
  OK(koi_launch(k_swizzles, koi_dim3_make((N + 31) / 32, 1, 1), dfo, dio, duo, N));
  OK(koi_memcpy(fo, dfo, sizeof fo));
  OK(koi_memcpy(io, dio, sizeof io));
  OK(koi_memcpy(uo, duo, sizeof uo));
  for (int i = 0; i < N; ++i) {
    swz(i, &hf, &hi, &hu);
    CHECK(fo[i].x == hf.x && fo[i].y == hf.y && fo[i].z == hf.z && fo[i].w == hf.w);
    CHECK(io[i].x == hi.x && io[i].y == hi.y && io[i].z == hi.z && io[i].w == hi.w);
    CHECK(uo[i].x == hu.x && uo[i].y == hu.y && uo[i].z == hu.z && uo[i].w == hu.w);
  }
  OK(koi_free(dfo));
  OK(koi_free(dio));
  OK(koi_free(duo));
}
