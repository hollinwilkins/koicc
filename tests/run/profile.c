/* GPU timestamps (koi_profile_begin, koi_profile_end, koi_timestamp_mark):
 * records in submission order, durations that tell cheap work from costly,
 * draws timed per draw or per pass (koi_limits.timestamps), overflow. */
#define _POSIX_C_SOURCE 200809L /* (clock_gettime) */
#include "koitest.h"
#include <string.h>
#include <time.h>

/* ------------------------------------------------------------- kernels */
__compute__ koi_workgroup_size(64, 1, 1) void pf_cheap(float *out) { out[koi_global_id.x] = 1.0f; }

/* iters dependent multiply-adds per thread. */
__compute__ koi_workgroup_size(64, 1, 1) void pf_costly(float *out, int iters) {
  float x = (float)koi_global_id.x;
  for (int i = 0; i < iters; ++i) x = x * 0.999f + 0.5f;
  out[koi_global_id.x] = x;
}

typedef struct {
  koi_f32_4 pos __position__;
} PfVaryings;
__vertex__ PfVaryings pfvs_tri(float s) {
  int i = (int)koi_vertex_index;
  PfVaryings o;
  o.pos = koi_f32_4_make(i == 1 ? s : -s, i == 2 ? s : -s, 0.0f, 1.0f);
  return o;
}
__fragment__ koi_f32_4 pffs_red(PfVaryings in) { return koi_f32_4_make(1, 0, 0, 1); }
__fragment__ koi_f32_4 pffs_green(PfVaryings in) { return koi_f32_4_make(0, 1, 0, 1); }

/* ------------------------------------------------------------- helpers */
enum { PF_N = 65536 };

static uint32_t pf_level(void) {
  koi_limits l;
  OK(koi_context_get_limits(NULL, &l));
  return l.timestamps;
}

static void pf_dump(const koi_profile_record *r, uint32_t n) {
  for (uint32_t i = 0; i < n; ++i)
    printf("  %u %-28s %10llu %10llu (%llu ns)\n", r[i].kind, r[i].name, (unsigned long long)r[i].start_ns,
           (unsigned long long)r[i].end_ns, (unsigned long long)(r[i].end_ns - r[i].start_ns));
}

/* ------------------------------------------------------------- tests */
/* Timestamps by backend: none on the CPU runtime and OpenGL ES 2.0, where
 * koi_profile_begin fails; every command on Vulkan; passes on WebGPU. */
void test_profile_limits(void) {
  uint32_t t = pf_level();
  koi_backend b = koi_context_get_backend(NULL);
  if (b == KOI_BACKEND_CPU || b == KOI_BACKEND_GLES20 || b == KOI_BACKEND_GLES30) CHECK(t == 0);
  if (b == KOI_BACKEND_WEBGPU) CHECK(t <= 1);
  if (b == KOI_BACKEND_VULKAN) CHECK(t == 0 || t == 2);
  if (b == KOI_BACKEND_METAL) CHECK(t == 1 || t == 2);
  if (!t) {
    EXPECT(KOI_ERROR_UNSUPPORTED, koi_profile_begin(16));
    return;
  }
  uint32_t n = 5;
  EXPECT(KOI_ERROR_INVALID_VALUE, koi_profile_end(NULL, &n));
  CHECK(n == 0);
  EXPECT(KOI_ERROR_INVALID_VALUE, koi_timestamp_mark("nothing"));
  EXPECT(KOI_ERROR_INVALID_VALUE, koi_profile_begin(0));
  OK(koi_profile_begin(4));
  EXPECT(KOI_ERROR_INVALID_VALUE, koi_profile_begin(4));
  OK(koi_profile_end(NULL, &n));
  CHECK(n == 0);
}

/* A cheap kernel, then a costly one: in order, both with durations, the
 * costly one longer. */
void test_profile_kernels(void) {
  if (!pf_level()) TEST_IGNORE_MESSAGE("no GPU timestamps on this context");
  koi_dptr(float) out;
  OK(koi_malloc(&out, PF_N * sizeof(float)));
  OK(koi_launch(pf_costly, koi_dim3_make(PF_N / 64, 1, 1), out, 8)); /* (compiled and warm) */
  OK(koi_device_synchronize());
  OK(koi_profile_begin(8));
  OK(koi_launch(pf_cheap, koi_dim3_make(1, 1, 1), out));
  OK(koi_launch(pf_costly, koi_dim3_make(PF_N / 64, 1, 1), out, 4096));
  koi_profile_record r[8];
  uint32_t n = 8;
  OK(koi_profile_end(r, &n));
  pf_dump(r, n);
  TEST_ASSERT_EQUAL_UINT32(2, n);
  TEST_ASSERT_EQUAL_STRING("pf_cheap", r[0].name);
  TEST_ASSERT_EQUAL_STRING("pf_costly", r[1].name);
  CHECK(r[0].kind == KOI_PROFILE_LAUNCH && r[1].kind == KOI_PROFILE_LAUNCH);
  CHECK(r[0].start_ns == 0);
  CHECK(r[0].end_ns > r[0].start_ns);
  CHECK(r[1].end_ns > r[1].start_ns);
  CHECK(r[1].start_ns >= r[0].start_ns);
  CHECK(r[1].end_ns - r[1].start_ns > r[0].end_ns - r[0].start_ns);
  /* the records are the profile's; a new one starts empty */
  OK(koi_profile_begin(8));
  OK(koi_profile_end(r, &n));
  CHECK(n == 0);
  OK(koi_free(out));
}

static double pf_now_ms(void) {
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return t.tv_sec * 1e3 + t.tv_nsec / 1e6;
}

/* Nanoseconds: a kernel long enough to dwarf the overhead takes, by its
 * record, about the time the host waited for it. */
void test_profile_scale(void) {
  if (!pf_level()) TEST_IGNORE_MESSAGE("no GPU timestamps on this context");
  koi_dptr(float) out;
  OK(koi_malloc(&out, PF_N * sizeof(float)));
  OK(koi_launch(pf_costly, koi_dim3_make(PF_N / 64, 1, 1), out, 8));
  OK(koi_device_synchronize());
  /* The GPU's time is at most the host's. It is most of the host's too,
   * but only when nothing else holds the host or the GPU (the suite runs in
   * parallel, beside other processes on the GPU): the best of three tries. */
#ifdef __EMSCRIPTEN__
  const int tries = 1;
#else
  const int tries = 3;
#endif
  double best = 0;
  for (int attempt = 0; attempt < tries && best < 0.5; ++attempt) {
    double wall = 0, gpu = 0;
    for (int iters = 4096; iters <= (1 << 22); iters *= 4) {
      OK(koi_profile_begin(4));
      double t0 = pf_now_ms();
      OK(koi_launch(pf_costly, koi_dim3_make(PF_N / 64, 1, 1), out, iters));
      koi_profile_record r[4];
      uint32_t n = 4;
      OK(koi_profile_end(r, &n));
      wall = pf_now_ms() - t0;
      TEST_ASSERT_EQUAL_UINT32(1, n);
      gpu = (r[0].end_ns - r[0].start_ns) / 1e6;
      if (wall >= 20) break;
    }
    printf("  GPU %.3f ms, host %.3f ms\n", gpu, wall);
    CHECK(gpu <= wall * 1.05);
    if (gpu / wall > best) best = gpu / wall;
  }
#ifndef __EMSCRIPTEN__ /* (a browser's wait for the GPU takes a lot longer than the work) */
  CHECK(best >= 0.5);
#endif
  OK(koi_free(out));
}

/* Marks land among the records, after the work before them. Copies and
 * fills are timed where every command is (Vulkan). */
void test_profile_marks(void) {
  uint32_t t = pf_level();
  if (!t) TEST_IGNORE_MESSAGE("no GPU timestamps on this context");
  koi_dptr(float) out;
  OK(koi_malloc(&out, PF_N * sizeof(float)));
  OK(koi_launch(pf_costly, koi_dim3_make(PF_N / 64, 1, 1), out, 8));
  OK(koi_device_synchronize());
  OK(koi_profile_begin(16));
  OK(koi_launch(pf_costly, koi_dim3_make(PF_N / 64, 1, 1), out, 256));
  OK(koi_timestamp_mark("middle"));
  OK(koi_memset(out, 0, PF_N * sizeof(float)));
  OK(koi_launch(pf_cheap, koi_dim3_make(1, 1, 1), out));
  koi_profile_record r[16];
  uint32_t n = 16;
  OK(koi_profile_end(r, &n));
  pf_dump(r, n);
  TEST_ASSERT_EQUAL_UINT32(t == 2 || koi_context_get_backend(NULL) == KOI_BACKEND_METAL ? 4 : 3, n);
  TEST_ASSERT_EQUAL_STRING("pf_costly", r[0].name);
  TEST_ASSERT_EQUAL_STRING("middle", r[1].name);
  CHECK(r[1].kind == KOI_PROFILE_MARK);
  CHECK(r[1].start_ns == r[1].end_ns);
  CHECK(r[1].start_ns >= r[0].end_ns);
  if (n == 4) {
    TEST_ASSERT_EQUAL_STRING("fill", r[2].name);
    CHECK(r[2].kind == KOI_PROFILE_FILL);
    CHECK(r[2].start_ns >= r[1].start_ns);
  }
  TEST_ASSERT_EQUAL_STRING("pf_cheap", r[n - 1].name);
  CHECK(r[n - 1].start_ns >= r[1].start_ns);
  OK(koi_free(out));
}

/* Two draws in one render pass: a record each where draws are timed
 * (koi_limits.timestamps 2), else one for the pass, named after both. */
void test_profile_draws(void) {
  uint32_t t = pf_level();
  if (!t) TEST_IGNORE_MESSAGE("no GPU timestamps on this context");
  koi_texture *rt;
  OK(koi_texture_create(koi_texture_desc(.format = KOI_FORMAT_RGBA8_UNORM, .width = 64, .height = 64), &rt));
  OK(koi_draw(pfvs_tri, pffs_red, koi_draw_config(.color = {{rt, .clear = 1}}, .vertex_count = 3), (1.0f), ()));
  OK(koi_device_synchronize());
  OK(koi_profile_begin(8));
  OK(koi_draw(pfvs_tri, pffs_red, koi_draw_config(.color = {{rt, .clear = 1}}, .vertex_count = 3), (1.0f), ()));
  OK(koi_draw(pfvs_tri, pffs_green, koi_draw_config(.color = {{rt}}, .vertex_count = 3), (0.5f), ()));
  koi_profile_record r[8];
  uint32_t n = 8;
  OK(koi_profile_end(r, &n));
  pf_dump(r, n);
  if (t == 2) {
    TEST_ASSERT_EQUAL_UINT32(2, n);
    TEST_ASSERT_EQUAL_STRING("pfvs_tri+pffs_red", r[0].name);
    TEST_ASSERT_EQUAL_STRING("pfvs_tri+pffs_green", r[1].name);
    CHECK(r[0].kind == KOI_PROFILE_DRAW && r[1].kind == KOI_PROFILE_DRAW);
    CHECK(r[1].start_ns >= r[0].start_ns);
  } else {
    TEST_ASSERT_EQUAL_UINT32(1, n);
    TEST_ASSERT_EQUAL_STRING("pfvs_tri+pffs_red; pfvs_tri+pffs_green", r[0].name);
    CHECK(r[0].kind == KOI_PROFILE_PASS);
  }
  CHECK(r[n - 1].end_ns > r[0].start_ns);
  koi_texture_destroy(rt);
}

/* More commands than the capacity: the first ones, and an error. */
void test_profile_overflow(void) {
  if (!pf_level()) TEST_IGNORE_MESSAGE("no GPU timestamps on this context");
  koi_dptr(float) out;
  OK(koi_malloc(&out, 64 * sizeof(float)));
  OK(koi_profile_begin(2));
  for (int i = 0; i < 4; ++i) OK(koi_launch(pf_cheap, koi_dim3_make(1, 1, 1), out));
  OK(koi_timestamp_mark("late"));
  koi_profile_record r[2];
  uint32_t n = 0;
  EXPECT(KOI_ERROR_OUT_OF_MEMORY, koi_profile_end(r, &n));
  TEST_ASSERT_EQUAL_UINT32(2, n);
  TEST_ASSERT_EQUAL_STRING("pf_cheap", r[0].name);
  TEST_ASSERT_EQUAL_STRING("pf_cheap", r[1].name);
  CHECK(r[1].start_ns >= r[0].start_ns);
  /* and it has stopped */
  EXPECT(KOI_ERROR_INVALID_VALUE, koi_profile_end(r, &n));
  OK(koi_free(out));
}
