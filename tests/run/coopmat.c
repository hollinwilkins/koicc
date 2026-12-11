/* Cooperative matrices on Vulkan (M23): a tile of C = A * B + C in f16
 * with an f32 accumulator, loaded from device memory and from workgroup
 * memory, stored row- and column-major, at the shape the device has
 * (16x16x16 on the RTX 2080, 8x8x8 on lavapipe); the shape it lacks fails
 * its launch with KOI_ERROR_UNSUPPORTED. Ignored unless the context is a
 * Vulkan one. */
#include "koitest.h"
#include <string.h>

#ifdef KOI_VULKAN
#define CM_KERNEL(n)                                                                                      \
  __koiv_compute__ koi_workgroup_size(32, 1, 1) void cm_mul_##n(const koi_f16 *a, const koi_f16 *b,       \
                                                                const float *cin, float *c, float *ct) {  \
    __workgroup__ koi_f16 tile[n * n];                                                                    \
    for (unsigned i = koi_local_index; i < n * n; i += 32u) tile[i] = b[i];                               \
    koi_workgroup_barrier();                                                                              \
    koiv_coopmat_f16_##n##x##n##_a ma;                                                                    \
    koiv_coopmat_f16_##n##x##n##_b mb;                                                                    \
    koiv_coopmat_f32_##n##x##n##_acc mc;                                                                  \
    koiv_coopmat_load(ma, a, n, KOIV_COOPMAT_ROW_MAJOR);                                                  \
    koiv_coopmat_load(mb, tile, n, KOIV_COOPMAT_ROW_MAJOR);                                               \
    koiv_coopmat_load(mc, cin, n, KOIV_COOPMAT_ROW_MAJOR);                                                \
    koiv_coopmat_mul_add(mc, ma, mb, mc);                                                                 \
    koiv_coopmat_store(mc, c, n, KOIV_COOPMAT_ROW_MAJOR);                                                 \
    koiv_coopmat_store(mc, ct, n, KOIV_COOPMAT_COL_MAJOR);                                                \
  }
CM_KERNEL(8)
CM_KERNEL(16)

/* A filled accumulator, stored. */
__koiv_compute__ koi_workgroup_size(32, 1, 1) void cm_fill(float *c) {
  koiv_coopmat_f32_8x8_acc m;
  koiv_coopmat_fill(m, 2.5f);
  koiv_coopmat_store(m, c, 8u, KOIV_COOPMAT_ROW_MAJOR);
}

static int cm_has(const koiv_coopmat_shape *s, uint32_t n, uint32_t size) {
  for (uint32_t i = 0; i < n; ++i)
    if (s[i].m == size && s[i].n == size && s[i].k == size && s[i].a == VK_COMPONENT_TYPE_FLOAT16_KHR &&
        s[i].b == VK_COMPONENT_TYPE_FLOAT16_KHR && s[i].c == VK_COMPONENT_TYPE_FLOAT32_KHR &&
        s[i].result == VK_COMPONENT_TYPE_FLOAT32_KHR)
      return 1;
  return 0;
}

static koi_result cm_run(unsigned n, koi_f16 *a, koi_f16 *b, float *c, float *ct) {
  koi_dptr(koi_f16) da, db;
  koi_dptr(float) di, dc, dt;
  size_t h = n * n * sizeof(koi_f16), f = n * n * sizeof(float);
  OK(koi_malloc(&da, h));
  OK(koi_malloc(&db, h));
  OK(koi_malloc(&di, f));
  OK(koi_malloc(&dc, f));
  OK(koi_malloc(&dt, f));
  OK(koi_memcpy(da, a, h));
  OK(koi_memcpy(db, b, h));
  OK(koi_memcpy(di, c, f));
  /* (every subgroup of the workgroup computes the same tile: 4 on lavapipe) */
  koi_result r = n == 8 ? koiv_launch(cm_mul_8, ((koi_dim3){1, 1, 1}), da, db, di, dc, dt)
                        : koiv_launch(cm_mul_16, ((koi_dim3){1, 1, 1}), da, db, di, dc, dt);
  if (r == KOI_SUCCESS) {
    OK(koi_memcpy(c, dc, f));
    OK(koi_memcpy(ct, dt, f));
  }
  OK(koi_free(di));
  OK(koi_free(da));
  OK(koi_free(db));
  OK(koi_free(dc));
  OK(koi_free(dt));
  return r;
}
#endif

void test_coopmat_multiply(void) {
#ifdef KOI_VULKAN
  if (!koitest_vulkan()) TEST_IGNORE_MESSAGE("cooperative matrices are Vulkan's");
  koiv_coopmat_shape shapes[64];
  uint32_t ns = 64;
  OK(koiv_coopmat_shapes(shapes, &ns));
  unsigned n = cm_has(shapes, ns, 16) ? 16 : cm_has(shapes, ns, 8) ? 8 : 0;
  if (!n) TEST_IGNORE_MESSAGE("no 8x8x8 or 16x16x16 f16 multiply with an f32 accumulator");
  koi_f16 a[256], b[256];
  float c[256], ct[256], want[256];
  for (unsigned i = 0; i < n; ++i)
    for (unsigned j = 0; j < n; ++j) {
      a[i * n + j] = (koi_f16)(float)((i + 2 * j) % 5);
      b[i * n + j] = (koi_f16)(float)((3 * i + j) % 4) - (koi_f16)1.0f;
      c[i * n + j] = (float)i - (float)j;
    }
  for (unsigned i = 0; i < n; ++i)
    for (unsigned j = 0; j < n; ++j) {
      float s = c[i * n + j];
      for (unsigned k = 0; k < n; ++k) s += (float)a[i * n + k] * (float)b[k * n + j];
      want[i * n + j] = s;
    }
  OK(cm_run(n, a, b, c, ct));
  for (unsigned i = 0; i < n; ++i)
    for (unsigned j = 0; j < n; ++j) {
      TEST_ASSERT_EQUAL_FLOAT(want[i * n + j], c[i * n + j]);
      TEST_ASSERT_EQUAL_FLOAT(want[i * n + j], ct[j * n + i]);
    }
  /* the other shape, where the device lacks it */
  unsigned other = n == 16 ? 8 : 16;
  if (!cm_has(shapes, ns, other)) {
    TEST_ASSERT_EQUAL_INT(KOI_ERROR_UNSUPPORTED, cm_run(other, a, b, c, ct));
    TEST_ASSERT_NOT_NULL(strstr(koi_get_error_string(), "cooperative matrices"));
    koi_get_last_error();
  }
#endif
}

void test_coopmat_fill(void) {
#ifdef KOI_VULKAN
  if (!koitest_vulkan()) TEST_IGNORE_MESSAGE("cooperative matrices are Vulkan's");
  uint32_t ns = 0;
  OK(koiv_coopmat_shapes(NULL, &ns));
  if (!ns) TEST_IGNORE_MESSAGE("no cooperative matrices");
  koi_dptr(float) dc;
  float c[64];
  OK(koi_malloc(&dc, sizeof c));
  koi_result r = koiv_launch(cm_fill, ((koi_dim3){1, 1, 1}), dc);
  if (r == KOI_SUCCESS) {
    OK(koi_memcpy(c, dc, sizeof c));
    for (int i = 0; i < 64; ++i) TEST_ASSERT_EQUAL_FLOAT(2.5f, c[i]);
  } else {
    koi_get_last_error(); /* (a device without 8x8 accumulators: a fill has no multiply to check) */
  }
  OK(koi_free(dc));
#endif
}
