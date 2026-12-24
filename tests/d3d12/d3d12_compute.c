/* Direct3D 12 compute (M31's second pull request): kernels the HLSL emitter
 * translated and koicc's link step compiled to DXIL, launched with
 * koi_launch and koid12_launch: namespaced kernels, inline HLSL,
 * workgroup memory (zeroed), structs by pointer, 64-bit atomics, 16-bit
 * floats (printf and the rest: the runtime suite, tests/run). */
#include "koitest.h"
#include <stdatomic.h>
#include <stdint.h>
#include <string.h>

typedef struct {
  float f;
  unsigned u;
  koi_f32_4 v;
} D12Item;

/* Generic code: a struct read and written through pointers. */
__compute__ koi_workgroup_size(64, 1, 1)
void d12_structs(const D12Item *in, D12Item *out, unsigned n) {
  unsigned i = koi_global_id.x;
  if (i >= n) return;
  D12Item t = in[i];
  t.f = t.f * 2.0f + (float)t.u;
  t.u += 1u;
  t.v = koi_f32_4_mul(t.v, koi_f32_4_make(1, 2, 3, 4));
  out[i] = t;
}

/* Bits reversed (the C alternative). */
__device__ static unsigned rev(unsigned x) {
  unsigned r = 0;
  for (int b = 0; b < 32; ++b) r |= ((x >> b) & 1u) << (31 - b);
  return r;
}

/* Direct3D 12 code, with inline HLSL (and the CPU's C alternative). */
__koid12_compute__ koi_workgroup_size(64, 1, 1)
void d12_inline(const unsigned *in, unsigned *out, unsigned n) {
  unsigned i = koi_global_id.x, r = 0;
  if (i >= n) return;
  unsigned x = in[i];
#ifdef __KOI_DEVICE__
  koid12_hlsl("$r = countbits($x) + reversebits($x);");
#else
  r = (unsigned)__builtin_popcount(x) + rev(x);
#endif
  out[i] = r;
}

/* Workgroup memory starts at zero: each lane adds to its own word. */
__compute__ koi_workgroup_size(64, 1, 1)
void d12_shared(unsigned *out) {
  __workgroup__ unsigned w[64];
  unsigned l = koi_local_index;
  w[l] += l + 1u;
  koi_workgroup_barrier();
  out[koi_global_id.x] = w[63u - l];
}

/* 64-bit atomics. */
__compute__ koi_workgroup_size(64, 1, 1)
void d12_atomic64(_Atomic unsigned long long *sum) {
  atomic_fetch_add_explicit(sum, (unsigned long long)koi_global_id.x << 32, memory_order_relaxed);
}

/* 16-bit floats. */
__compute__ koi_workgroup_size(64, 1, 1)
void d12_f16(const koi_f16 *in, float *out, unsigned n) {
  unsigned i = koi_global_id.x;
  if (i < n) out[i] = (float)(in[i] * (koi_f16)2.0f);
}

void test_d3d12_compute_structs(void) {
  enum { N = 200 };
  static D12Item in[N], out[N];
  for (unsigned i = 0; i < N; ++i) in[i] = (D12Item){(float)i, i * 3u, koi_f32_4_make((float)i, 1, 2, 3)};
  koi_dptr(D12Item) din, dout;
  OK(koi_malloc(&din, sizeof in));
  OK(koi_malloc(&dout, sizeof out));
  OK(koi_memcpy(din, in, sizeof in));
  OK(koid12_launch(d12_structs, koi_dim3_make((N + 63) / 64, 1, 1), din, dout, (unsigned)N));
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

void test_d3d12_compute_inline(void) {
  enum { N = 100 };
  unsigned in[N], out[N];
  for (unsigned i = 0; i < N; ++i) in[i] = i * 2654435761u;
  koi_dptr(unsigned) din, dout;
  OK(koi_malloc(&din, sizeof in));
  OK(koi_malloc(&dout, sizeof out));
  OK(koi_memcpy(din, in, sizeof in));
  OK(koi_launch(d12_inline, koi_dim3_make(2, 1, 1), din, dout, (unsigned)N));
  OK(koi_memcpy(out, dout, sizeof out));
  for (unsigned i = 0; i < N; ++i) {
    unsigned r = 0;
    for (int b = 0; b < 32; ++b) r |= ((in[i] >> b) & 1u) << (31 - b);
    TEST_ASSERT_EQUAL_UINT((unsigned)__builtin_popcount(in[i]) + r, out[i]);
  }
  OK(koi_free(din));
  OK(koi_free(dout));
}

void test_d3d12_compute_shared(void) {
  enum { N = 256 };
  unsigned out[N];
  koi_dptr(unsigned) d;
  OK(koi_malloc(&d, sizeof out));
  for (int pass = 0; pass < 2; ++pass) { /* the second launch sees zeros again */
    OK(koi_launch(d12_shared, koi_dim3_make(N / 64, 1, 1), d));
    OK(koi_memcpy(out, d, sizeof out));
    for (unsigned i = 0; i < N; ++i) TEST_ASSERT_EQUAL_UINT(64u - i % 64u, out[i]);
  }
  OK(koi_free(d));
}

void test_d3d12_compute_atomic64(void) {
  koi_dptr(void) d;
  OK(koi_malloc(&d, sizeof(unsigned long long)));
  OK(koi_memset(d, 0, sizeof(unsigned long long)));
  koi_result r = koi_launch(d12_atomic64, koi_dim3_make(2, 1, 1), d);
  if (r == KOI_ERROR_UNSUPPORTED) {
    koi_get_last_error();
    OK(koi_free(d));
    TEST_IGNORE_MESSAGE("no 64-bit atomics on this device");
  }
  OK(r);
  unsigned long long h;
  OK(koi_memcpy(&h, d, sizeof h));
  TEST_ASSERT_EQUAL_UINT64((unsigned long long)(127 * 128 / 2) << 32, h);
  OK(koi_free(d));
}

void test_d3d12_compute_f16(void) {
  if (!koi_device_has(KOI_FEATURE_F16)) TEST_IGNORE_MESSAGE("no 16-bit floats on this device");
  enum { N = 64 };
  koi_f16 in[N];
  float out[N];
  for (unsigned i = 0; i < N; ++i) in[i] = (koi_f16)(i * 0.5f);
  koi_dptr(koi_f16) din;
  koi_dptr(float) dout;
  OK(koi_malloc(&din, sizeof in));
  OK(koi_malloc(&dout, sizeof out));
  OK(koi_memcpy(din, in, sizeof in));
  OK(koi_launch(d12_f16, koi_dim3_make(1, 1, 1), din, dout, (unsigned)N));
  OK(koi_memcpy(out, dout, sizeof out));
  for (unsigned i = 0; i < N; ++i) TEST_ASSERT_EQUAL_FLOAT((float)i, out[i]);
  OK(koi_free(din));
  OK(koi_free(dout));
}
