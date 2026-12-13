/* SIMD-group matrices on Metal (M24, feature set 2): an 8x8 tile of
 * C = A * B + C in f16 with an f32 accumulator and in f32, loaded from
 * device memory and from workgroup memory, stored row- and column-major,
 * and a filled matrix. Ignored unless the context is a Metal one. */
#include "koitest.h"
#include <string.h>

#ifdef KOI_METAL
__koim_compute__ koi_workgroup_size(32, 1, 1) void sm_mul_f16(const koi_f16 *a, const koi_f16 *b, const float *cin,
                                                               float *c, float *ct) {
  __workgroup__ koi_f16 tile[64];
  for (unsigned i = koi_local_index; i < 64u; i += 32u) tile[i] = b[i];
  koi_workgroup_barrier();
  koim_simdgroup_matrix_f16_8x8 ma, mb;
  koim_simdgroup_matrix_f32_8x8 mc;
  koim_simdgroup_matrix_load(ma, a, 8u, KOIM_SIMDGROUP_MATRIX_ROW_MAJOR);
  koim_simdgroup_matrix_load(mb, tile, 8u, KOIM_SIMDGROUP_MATRIX_ROW_MAJOR);
  koim_simdgroup_matrix_load(mc, cin, 8u, KOIM_SIMDGROUP_MATRIX_ROW_MAJOR);
  koim_simdgroup_matrix_mul_add(mc, ma, mb, mc);
  koim_simdgroup_matrix_store(mc, c, 8u, KOIM_SIMDGROUP_MATRIX_ROW_MAJOR);
  koim_simdgroup_matrix_store(mc, ct, 8u, KOIM_SIMDGROUP_MATRIX_COL_MAJOR);
}

/* f32 throughout, with A read column-major (so A^T * B + C). */
__koim_compute__ koi_workgroup_size(32, 1, 1) void sm_mul_f32(const float *a, const float *b, const float *cin,
                                                               float *c) {
  koim_simdgroup_matrix_f32_8x8 ma, mb, mc;
  koim_simdgroup_matrix_load(ma, a, 8u, KOIM_SIMDGROUP_MATRIX_COL_MAJOR);
  koim_simdgroup_matrix_load(mb, b, 8u, KOIM_SIMDGROUP_MATRIX_ROW_MAJOR);
  koim_simdgroup_matrix_load(mc, cin, 8u, KOIM_SIMDGROUP_MATRIX_ROW_MAJOR);
  koim_simdgroup_matrix_mul_add(mc, ma, mb, mc);
  koim_simdgroup_matrix_store(mc, c, 8u, KOIM_SIMDGROUP_MATRIX_ROW_MAJOR);
}

/* A filled matrix, stored with a row stride of 10. */
__koim_compute__ koi_workgroup_size(32, 1, 1) void sm_fill(float *c) {
  koim_simdgroup_matrix_f32_8x8 m;
  koim_simdgroup_matrix_fill(m, 2.5f);
  koim_simdgroup_matrix_store(m, c, 10u, KOIM_SIMDGROUP_MATRIX_ROW_MAJOR);
}

static void sm_inputs(float *a, float *b, float *c) {
  for (unsigned i = 0; i < 8; ++i)
    for (unsigned j = 0; j < 8; ++j) {
      a[i * 8 + j] = (float)((i + 2 * j) % 5);
      b[i * 8 + j] = (float)((3 * i + j) % 4) - 1.0f;
      c[i * 8 + j] = (float)i - (float)j;
    }
}
#endif

void test_mtsimdmatrix_f16(void) {
#ifdef KOI_METAL
  if (!koitest_metal()) TEST_IGNORE_MESSAGE("SIMD-group matrices are Metal's");
  float af[64], bf[64], c[64], ct[64], want[64];
  koi_f16 a[64], b[64];
  sm_inputs(af, bf, c);
  for (int i = 0; i < 64; ++i) a[i] = (koi_f16)af[i], b[i] = (koi_f16)bf[i];
  for (unsigned i = 0; i < 8; ++i)
    for (unsigned j = 0; j < 8; ++j) {
      float s = c[i * 8 + j];
      for (unsigned k = 0; k < 8; ++k) s += af[i * 8 + k] * bf[k * 8 + j];
      want[i * 8 + j] = s;
    }
  koi_dptr(koi_f16) da, db;
  koi_dptr(float) di, dc, dt;
  OK(koi_malloc(&da, sizeof a));
  OK(koi_malloc(&db, sizeof b));
  OK(koi_malloc(&di, sizeof c));
  OK(koi_malloc(&dc, sizeof c));
  OK(koi_malloc(&dt, sizeof c));
  OK(koi_memcpy(da, a, sizeof a));
  OK(koi_memcpy(db, b, sizeof b));
  OK(koi_memcpy(di, c, sizeof c));
  OK(koim_launch(sm_mul_f16, koi_dim3_make(1, 1, 1), da, db, di, dc, dt));
  OK(koi_memcpy(c, dc, sizeof c));
  OK(koi_memcpy(ct, dt, sizeof ct));
  for (unsigned i = 0; i < 8; ++i)
    for (unsigned j = 0; j < 8; ++j) {
      TEST_ASSERT_EQUAL_FLOAT(want[i * 8 + j], c[i * 8 + j]);
      TEST_ASSERT_EQUAL_FLOAT(want[i * 8 + j], ct[j * 8 + i]);
    }
  OK(koi_free(da));
  OK(koi_free(db));
  OK(koi_free(di));
  OK(koi_free(dc));
  OK(koi_free(dt));
#endif
}

void test_mtsimdmatrix_f32(void) {
#ifdef KOI_METAL
  if (!koitest_metal()) TEST_IGNORE_MESSAGE("SIMD-group matrices are Metal's");
  float a[64], b[64], c[64], want[64];
  sm_inputs(a, b, c);
  for (unsigned i = 0; i < 8; ++i)
    for (unsigned j = 0; j < 8; ++j) {
      float s = c[i * 8 + j];
      for (unsigned k = 0; k < 8; ++k) s += a[k * 8 + i] * b[k * 8 + j]; /* A^T */
      want[i * 8 + j] = s;
    }
  koi_dptr(float) da, db, di, dc;
  OK(koi_malloc(&da, sizeof a));
  OK(koi_malloc(&db, sizeof b));
  OK(koi_malloc(&di, sizeof c));
  OK(koi_malloc(&dc, sizeof c));
  OK(koi_memcpy(da, a, sizeof a));
  OK(koi_memcpy(db, b, sizeof b));
  OK(koi_memcpy(di, c, sizeof c));
  OK(koim_launch(sm_mul_f32, koi_dim3_make(1, 1, 1), da, db, di, dc));
  OK(koi_memcpy(c, dc, sizeof c));
  for (int i = 0; i < 64; ++i) TEST_ASSERT_EQUAL_FLOAT(want[i], c[i]);
  OK(koi_free(da));
  OK(koi_free(db));
  OK(koi_free(di));
  OK(koi_free(dc));
#endif
}

void test_mtsimdmatrix_fill(void) {
#ifdef KOI_METAL
  if (!koitest_metal()) TEST_IGNORE_MESSAGE("SIMD-group matrices are Metal's");
  float c[80];
  for (int i = 0; i < 80; ++i) c[i] = -1.0f;
  koi_dptr(float) dc;
  OK(koi_malloc(&dc, sizeof c));
  OK(koi_memcpy(dc, c, sizeof c));
  OK(koim_launch(sm_fill, koi_dim3_make(1, 1, 1), dc));
  OK(koi_memcpy(c, dc, sizeof c));
  for (int i = 0; i < 80; ++i) TEST_ASSERT_EQUAL_FLOAT(i % 10 < 8 ? 2.5f : -1.0f, c[i]);
  OK(koi_free(dc));
#endif
}
