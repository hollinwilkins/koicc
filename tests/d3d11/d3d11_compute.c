/* Direct3D 11 compute (M32's second pull request): kernels the HLSL
 * emitter's SM 5.0 mode translated and koicc's link step compiled to DXBC
 * (vkd3d-shader), launched with koi_launch and koid11_launch: namespaced
 * kernels, inline HLSL, both binding forms (pointers sharing allocations),
 * NULL pointers, byte stores, atomics, workgroup memory, printf and
 * indirect launches (the rest: the runtime suite, tests/run). */
#include "koitest.h"
#include <stdatomic.h>
#include <stdint.h>
#include <string.h>

typedef struct {
  float f;
  unsigned u;
  koi_f32_4 v;
} D11Item;

/* Generic code: a struct read and written through pointers. */
__compute__ koi_workgroup_size(64, 1, 1)
void d11_structs(const D11Item *in, D11Item *out, unsigned n) {
  unsigned i = koi_global_id.x;
  if (i >= n) return;
  D11Item t = in[i];
  t.f = t.f * 2.0f + (float)t.u;
  t.u += 1u;
  t.v = koi_f32_4_mul(t.v, koi_f32_4_make(1, 2, 3, 4));
  out[i] = t;
}

/* Direct3D 11 code, with inline HLSL (and the CPU's C alternative). */
__koid11_compute__ koi_workgroup_size(64, 1, 1)
void d11_inline(const unsigned *in, unsigned *out, unsigned n) {
  unsigned i = koi_global_id.x, r = 0;
  if (i >= n) return;
  unsigned x = in[i];
#ifdef __KOI_DEVICE__
  koid11_hlsl("$r = countbits($x) * 3u + firstbithigh($x | 1u);");
#else
  r = (unsigned)__builtin_popcount(x) * 3u + (31u - (unsigned)__builtin_clz(x | 1u));
#endif
  out[i] = r;
}

/* out[i] = a[i] + b[i]: a launch with out the same allocation as a (the
 * dynamic form), or b and a sharing one read-only (the static form). */
__compute__ koi_workgroup_size(64, 1, 1)
void d11_add(const int *a, const int *b, int *out, unsigned n) {
  unsigned i = koi_global_id.x;
  if (i < n) out[i] = a[i] + b[i];
}

/* A NULL pointer argument is NULL in the kernel. */
__compute__ koi_workgroup_size(1, 1, 1)
void d11_null(const int *maybe, int *out) {
  out[0] = maybe ? maybe[0] : -7;
  out[1] = maybe == NULL;
}

/* Bytes stored, each lane its own (four to a word). */
__compute__ koi_workgroup_size(64, 1, 1)
void d11_bytes(unsigned char *out, unsigned n) {
  unsigned i = koi_global_id.x;
  if (i < n) out[i] = (unsigned char)(i * 7u + 1u);
}

/* Atomics: a sum and a signed minimum in one allocation (the dynamic
 * form), and an exchange. */
__compute__ koi_workgroup_size(64, 1, 1)
void d11_atomics(_Atomic unsigned *sum, _Atomic int *lo, _Atomic unsigned *last) {
  unsigned i = koi_global_id.x;
  atomic_fetch_add_explicit(sum, i, memory_order_relaxed);
  koi_atomic_fetch_min_explicit(lo, 100 - (int)i, memory_order_relaxed);
  (void)atomic_exchange_explicit(last, 7u, memory_order_relaxed);
}

/* Workgroup memory starts at zero: each lane adds to its own word. */
__compute__ koi_workgroup_size(64, 1, 1)
void d11_shared(unsigned *out) {
  __workgroup__ unsigned w[64];
  unsigned l = koi_local_index;
  w[l] += l + 1u;
  koi_workgroup_barrier();
  out[koi_global_id.x] = w[63u - l];
}

/* The grid's size, and printf. */
__compute__ koi_workgroup_size(1, 1, 1)
void d11_grid(unsigned *out) {
  if (koi_global_id.x == 0) {
    out[0] = koi_num_workgroups.x;
    out[1] = koi_num_workgroups.y;
    out[2] = koi_num_workgroups.z;
  }
}

__compute__ koi_workgroup_size(1, 1, 1)
void d3d11_err_ptr(int *p) { p[0] = 1; }

__compute__ koi_workgroup_size(1, 1, 1)
void d11_print(int v) { printf("d3d11 says %d\n", v); }

void test_d3d11_compute_structs(void) {
  enum { N = 200 };
  static D11Item in[N], out[N];
  for (unsigned i = 0; i < N; ++i) in[i] = (D11Item){(float)i, i * 3u, koi_f32_4_make((float)i, 1, 2, 3)};
  koi_dptr(D11Item) din, dout;
  OK(koi_malloc(&din, sizeof in));
  OK(koi_malloc(&dout, sizeof out));
  OK(koi_memcpy(din, in, sizeof in));
  OK(koi_launch(d11_structs, koi_dim3_make((N + 63) / 64, 1, 1), din, dout, (unsigned)N));
  OK(koi_memcpy(out, dout, sizeof out));
  for (unsigned i = 0; i < N; ++i) {
    TEST_ASSERT_EQUAL_FLOAT(2.0f * i + 3.0f * i, out[i].f);
    TEST_ASSERT_EQUAL_UINT(i * 3u + 1u, out[i].u);
    TEST_ASSERT_EQUAL_FLOAT((float)i, out[i].v.x);
    TEST_ASSERT_EQUAL_FLOAT(12.0f, out[i].v.w);
  }
  OK(koi_free(din));
  OK(koi_free(dout));
}

void test_d3d11_compute_inline(void) {
  enum { N = 100 };
  unsigned in[N], out[N];
  for (unsigned i = 0; i < N; ++i) in[i] = i * 2654435761u;
  koi_dptr(unsigned) din, dout;
  OK(koi_malloc(&din, sizeof in));
  OK(koi_malloc(&dout, sizeof out));
  OK(koi_memcpy(din, in, sizeof in));
  OK(koi_launch(d11_inline, koi_dim3_make(2, 1, 1), din, dout, (unsigned)N));
  OK(koi_memcpy(out, dout, sizeof out));
  for (unsigned i = 0; i < N; ++i)
    TEST_ASSERT_EQUAL_UINT((unsigned)__builtin_popcount(in[i]) * 3u + (31u - (unsigned)__builtin_clz(in[i] | 1u)),
                           out[i]);
  OK(koi_free(din));
  OK(koi_free(dout));
}

void test_d3d11_compute_aliasing(void) {
  enum { N = 300 };
  int a[N], b[N], out[N];
  for (int i = 0; i < N; ++i) a[i] = i, b[i] = 1000 * i;
  koi_dptr(int) da, db;
  OK(koi_malloc(&da, sizeof a));
  OK(koi_malloc(&db, sizeof b));
  OK(koi_memcpy(da, a, sizeof a));
  OK(koi_memcpy(db, b, sizeof b));
  /* b and a both da (read-only): the static form */
  OK(koi_launch(d11_add, koi_dim3_make((N + 63) / 64, 1, 1), da, da, db, (unsigned)N));
  OK(koi_memcpy(out, db, sizeof out));
  for (int i = 0; i < N; ++i) TEST_ASSERT_EQUAL_INT(2 * i, out[i]);
  /* out is da, offset (writes and reads in one allocation): the dynamic form */
  OK(koi_memcpy(db, b, sizeof b));
  OK(koi_launch(d11_add, koi_dim3_make((N + 63) / 64, 1, 1), da, db, da, (unsigned)N));
  OK(koi_memcpy(out, da, sizeof out));
  for (int i = 0; i < N; ++i) TEST_ASSERT_EQUAL_INT(1001 * i, out[i]);
  /* pointers into the middle of an allocation */
  OK(koi_memcpy(da, a, sizeof a));
  OK(koi_launch(d11_add, koi_dim3_make(1, 1, 1), da + 100, da + 200, db + 10, 50u));
  OK(koi_memcpy(out, db, sizeof out));
  for (int i = 0; i < 50; ++i) TEST_ASSERT_EQUAL_INT(300 + 2 * i, out[10 + i]);
  TEST_ASSERT_EQUAL_INT(0, out[0]);
  OK(koi_free(da));
  OK(koi_free(db));
}

void test_d3d11_compute_null(void) {
  koi_dptr(int) in, out;
  int v = 42, got[2];
  OK(koi_malloc(&in, 4));
  OK(koi_malloc(&out, 8));
  OK(koi_memcpy(in, &v, 4));
  OK(koi_launch(d11_null, koi_dim3_make(1, 1, 1), in, out));
  OK(koi_memcpy(got, out, 8));
  TEST_ASSERT_EQUAL_INT(42, got[0]);
  TEST_ASSERT_EQUAL_INT(0, got[1]);
  OK(koi_launch(d11_null, koi_dim3_make(1, 1, 1), (koi_dptr(const int))NULL, out));
  OK(koi_memcpy(got, out, 8));
  TEST_ASSERT_EQUAL_INT(-7, got[0]);
  TEST_ASSERT_EQUAL_INT(1, got[1]);
  OK(koi_free(in));
  OK(koi_free(out));
}

void test_d3d11_compute_bytes(void) {
  enum { N = 250 };
  unsigned char out[N + 6];
  koi_dptr(unsigned char) d;
  OK(koi_malloc(&d, sizeof out));
  OK(koi_memset(d, 0xee, sizeof out));
  OK(koi_launch(d11_bytes, koi_dim3_make((N + 63) / 64, 1, 1), d + 3, (unsigned)N));
  OK(koi_memcpy(out, d, sizeof out));
  for (unsigned i = 0; i < 3; ++i) TEST_ASSERT_EQUAL_HEX8(0xee, out[i]);
  for (unsigned i = 0; i < N; ++i) TEST_ASSERT_EQUAL_HEX8((unsigned char)(i * 7u + 1u), out[3 + i]);
  for (unsigned i = N + 3; i < sizeof out; ++i) TEST_ASSERT_EQUAL_HEX8(0xee, out[i]);
  OK(koi_free(d));
}

void test_d3d11_compute_atomics(void) {
  koi_dptr(int) d;
  int w[3] = {0, 1000, 0};
  OK(koi_malloc(&d, sizeof w));
  OK(koi_memcpy(d, w, sizeof w));
  OK(koi_launch(d11_atomics, koi_dim3_make(4, 1, 1), (koi_dptr(void))d, (koi_dptr(void))(d + 1),
                (koi_dptr(void))(d + 2)));
  OK(koi_memcpy(w, d, sizeof w));
  TEST_ASSERT_EQUAL_UINT(255u * 256u / 2u, (unsigned)w[0]);
  TEST_ASSERT_EQUAL_INT(100 - 255, w[1]);
  TEST_ASSERT_EQUAL_INT(7, w[2]);
  OK(koi_free(d));
}

void test_d3d11_compute_shared(void) {
  enum { N = 256 };
  unsigned out[N];
  koi_dptr(unsigned) d;
  OK(koi_malloc(&d, sizeof out));
  for (int pass = 0; pass < 2; ++pass) { /* the second launch sees zeros again */
    OK(koi_launch(d11_shared, koi_dim3_make(N / 64, 1, 1), d));
    OK(koi_memcpy(out, d, sizeof out));
    for (unsigned i = 0; i < N; ++i) TEST_ASSERT_EQUAL_UINT(64u - i % 64u, out[i]);
  }
  OK(koi_free(d));
}

void test_d3d11_compute_grid(void) {
  koi_dptr(unsigned) d, ind;
  unsigned got[3], counts[3] = {3, 2, 5};
  OK(koi_malloc(&d, sizeof got));
  OK(koi_malloc(&ind, sizeof counts));
  OK(koid11_launch(d11_grid, koi_dim3_make(4, 6, 1), d));
  OK(koi_memcpy(got, d, sizeof got));
  TEST_ASSERT_EQUAL_UINT(4, got[0]);
  TEST_ASSERT_EQUAL_UINT(6, got[1]);
  TEST_ASSERT_EQUAL_UINT(1, got[2]);
  OK(koi_memcpy(ind, counts, sizeof counts));
  OK(koid11_launch_indirect(d11_grid, ind, d));
  OK(koi_memcpy(got, d, sizeof got));
  TEST_ASSERT_EQUAL_UINT(3, got[0]);
  TEST_ASSERT_EQUAL_UINT(2, got[1]);
  TEST_ASSERT_EQUAL_UINT(5, got[2]);
  EXPECT(KOI_ERROR_LIMIT_EXCEEDED, koi_launch(d11_grid, koi_dim3_make(65536, 1, 1), d));
  OK(koi_launch(d11_grid, koi_dim3_make(0, 1, 1), d)); /* (nothing to run) */
  OK(koi_free(d));
  OK(koi_free(ind));
}

void test_d3d11_compute_printf(void) {
  OK(koi_launch(d11_print, koi_dim3_make(1, 1, 1), 1234));
  OK(koi_device_synchronize());
}

/* Launches the runtime checks (the device pass's errors: tests/errors/d3d11.c). */
void test_d3d11_compute_errors(void) {
  koi_dptr(int) p;
  OK(koi_malloc(&p, 8));
  int host = 0;
  EXPECT(KOI_ERROR_INVALID_VALUE, koi_launch(d3d11_err_ptr, koi_dim3_make(1, 1, 1), (koi_dptr(int))(void *)&host));
  TEST_ASSERT_NOT_NULL(strstr(koi_get_error_string(), "not a device pointer"));
  koi_get_last_error();
  EXPECT(KOI_ERROR_INVALID_VALUE, koi_launch(d3d11_err_ptr, koi_dim3_make(1, 1, 1), (koi_dptr(int))((koi_dptr(char))p + 2)));
  koi_get_last_error();
  OK(koi_free(p));
}
