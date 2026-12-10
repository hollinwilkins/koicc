/* Device printf and assert: every conversion (in a kernel, a device
 * function and a fragment shader), records from many invocations, a full
 * buffer, a failed assert (sticky until cw_get_last_error) and NDEBUG. The
 * output is captured with cw__set_print_streams. On a CPU context printf
 * is the host's own, so only the kernels run there. */
#define _POSIX_C_SOURCE 200809L
#include "cwtest.h"
#include <cwua.h>
#include <assert.h>
#include <stdlib.h>
#include <string.h>

#define FMT "i=%d u=%u x=%x X=%#X o=%o c=%c w=[%5d|%-5d|%+d] hh=%hhd h=%hu f=%.2f e=%e g=%g G=%G a=%a " \
            "two=%.3f s=[%s|%6s] %% p=%p\n"

__device__ static void show(int i, unsigned u, float f, void *arena) {
  printf(FMT, i, u, u, u, u, 'A' + u % 26, i, i, i, 300, 70000u, f, f, f, f * 1e9f, f, f * 2.0f, "lit", "ab",
         (char *)arena + 16);
}

__compute__ cw_workgroup_size(64, 1, 1)
void k_printf(void *arena, int i, unsigned u, float f) {
  if (cw_global_id.x == 0) show(i, u, f, arena);
}

__compute__ cw_workgroup_size(64, 1, 1)
void k_printf_each(unsigned n) {
  if (cw_global_id.x < n) printf("inv %u of %u\n", cw_global_id.x, n);
}

__compute__ cw_workgroup_size(64, 1, 1)
void k_assert(const int *v) {
  unsigned i = cw_global_id.x;
  assert(v[i] >= 0);  /* holds */
  assert(v[i] < 10);  /* fails for v[i] >= 10 */
}

#define NDEBUG
#include <assert.h>
__compute__ cw_workgroup_size(1, 1, 1)
void k_assert_off(int *out) {
  assert(out[0] == 12345); /* removed */
  out[0] = 1;
}
#undef NDEBUG
#include <assert.h>

typedef struct {
  cw_f32_4 pos __position__;
} Pos;
__vertex__ Pos vs_cover(void) {
  unsigned i = cw_vertex_index;
  Pos o;
  o.pos = cw_f32_4_make((float)((i << 1) & 2u) * 2.0f - 1.0f, 1.0f - (float)(i & 2u) * 2.0f, 0.0f, 1.0f);
  return o;
}
__fragment__ cw_f32_4 fs_print(Pos in) {
  if (in.pos.x < 1.0f && in.pos.y < 1.0f) printf("frag %.1f %.1f\n", in.pos.x, in.pos.y);
  return cw_f32_4_make(0, 0, 0, 1);
}

static int on_host(void) { return cw_context_get_device(cw_get_context()) == NULL; }

/* Captured output. */
static char *out_buf, *err_buf;
static size_t out_len, err_len;
static FILE *out_f, *err_f;
static void capture(void) {
  out_f = open_memstream(&out_buf, &out_len);
  err_f = open_memstream(&err_buf, &err_len);
  cw__set_print_streams(out_f, err_f);
}
static void release(void) {
  cw__set_print_streams(NULL, NULL);
  fclose(out_f);
  fclose(err_f);
  free(out_buf);
  free(err_buf);
}

void test_printf_kernel(void) {
  void *arena;
  OK(cw_malloc(&arena, 64));
  int i = -42;
  unsigned u = 3054;
  float f = 1.5f;
  if (on_host()) {
    OK(cw_launch(k_printf, cw_dim3_make(1, 1, 1), arena, i, u, f));
    OK(cw_free(arena));
    return;
  }
  capture();
  OK(cw_launch(k_printf, cw_dim3_make(1, 1, 1), arena, i, u, f));
  OK(cw_device_synchronize());
  fflush(out_f);
  char want[512];
  snprintf(want, sizeof want, FMT, i, u, u, u, u, 'A' + u % 26, i, i, i, (signed char)300, (unsigned short)70000u, f, f, f,
           f * 1e9f, f, f * 2.0f, "lit", "ab", (void *)((char *)arena + 16));
  TEST_ASSERT_EQUAL_STRING(want, out_buf);
  TEST_ASSERT_EQUAL_size_t(0, err_len);
  release();
  OK(cw_free(arena));
}

/* printf from launches in the pending encoder: printed by the next
 * synchronizing call after they are submitted. */
void test_printf_encoder(void) {
  if (on_host()) {
    OK(cw_launch(k_printf_each, cw_dim3_make(1, 1, 1), 1u));
    OK(cw_submit());
    return;
  }
  capture();
  OK(cw_launch(k_printf_each, cw_dim3_make(1, 1, 1), 2u));
  OK(cw_launch(k_printf_each, cw_dim3_make(1, 1, 1), 1u));
  OK(cw_submit());
  OK(cw_device_synchronize());
  fflush(out_f);
  TEST_ASSERT_NOT_NULL(strstr(out_buf, "inv 0 of 2\n"));
  TEST_ASSERT_NOT_NULL(strstr(out_buf, "inv 1 of 2\n"));
  TEST_ASSERT_NOT_NULL(strstr(out_buf, "inv 0 of 1\n"));
  release();
}

void test_printf_each(void) {
  enum { N = 200 };
  if (on_host()) {
    OK(cw_launch(k_printf_each, cw_dim3_make(4, 1, 1), 3u));
    return;
  }
  capture();
  OK(cw_launch(k_printf_each, cw_dim3_make(4, 1, 1), (unsigned)N));
  int dummy;
  void *d;
  OK(cw_malloc(&d, 4));
  OK(cw_memcpy(&dummy, d, 4)); /* a device-to-host copy drains too */
  OK(cw_free(d));
  fflush(out_f);
  static char seen[N];
  memset(seen, 0, sizeof seen);
  int lines = 0;
  for (char *p = out_buf; p && *p; ++lines) {
    unsigned a, b;
    CHECK(sscanf(p, "inv %u of %u", &a, &b) == 2);
    CHECK(a < N && b == N && !seen[a]);
    if (a < N) seen[a] = 1;
    p = strchr(p, '\n');
    if (p) ++p;
  }
  TEST_ASSERT_EQUAL_INT(N, lines);
  release();
}

void test_printf_dropped(void) {
  if (on_host()) TEST_IGNORE_MESSAGE("printf is the host's on a CPU context");
  capture();
  OK(cw_set_printf_buffer_size(64)); /* 12 words: 4 records of "inv %u of %u" */
  OK(cw_launch(k_printf_each, cw_dim3_make(1, 1, 1), 64u));
  OK(cw_device_synchronize());
  fflush(out_f);
  fflush(err_f);
  int lines = 0;
  for (char *p = out_buf; p && (p = strchr(p, '\n')); ++p) ++lines;
  TEST_ASSERT_EQUAL_INT(4, lines);
  CHECK(err_buf && strstr(err_buf, "60 printf records were dropped"));
  OK(cw_set_printf_buffer_size(1 << 20));
  release();
}

void test_printf_assert(void) {
  if (on_host()) TEST_IGNORE_MESSAGE("assert aborts on a CPU context");
  enum { N = 64 };
  int v[N], *dv, *dout;
  for (int i = 0; i < N; ++i) v[i] = i == 37 ? 11 : i % 10;
  OK(cw_malloc((void **)&dv, sizeof v));
  OK(cw_malloc((void **)&dout, sizeof(int)));
  OK(cw_memcpy(dv, v, sizeof v));
  capture();
  OK(cw_launch(k_assert_off, cw_dim3_make(1, 1, 1), dout)); /* NDEBUG */
  OK(cw_device_synchronize());
  OK(cw_launch(k_assert, cw_dim3_make(1, 1, 1), dv));
  EXPECT(CW_ERROR_DEVICE_ASSERT, cw_device_synchronize());
  const char *e = cw_get_error_string();
  CHECK(strstr(e, "printf.c:") && strstr(e, "v[i] < 10") && strstr(e, "thread (37, 0, 0)"));
  fflush(err_f);
  CHECK(err_buf && strstr(err_buf, "device assertion `v[i] < 10' failed"));
  CHECK(!strstr(err_buf, "v[i] >= 0"));
  EXPECT(CW_ERROR_DEVICE_ASSERT, cw_launch(k_assert_off, cw_dim3_make(1, 1, 1), dout)); /* sticky */
  EXPECT(CW_ERROR_DEVICE_ASSERT, cw_device_synchronize());
  EXPECT(CW_ERROR_DEVICE_ASSERT, cw_get_last_error());
  OK(cw_get_last_error());
  OK(cw_launch(k_assert_off, cw_dim3_make(1, 1, 1), dout));
  int r;
  OK(cw_memcpy(&r, dout, sizeof r));
  TEST_ASSERT_EQUAL_INT(1, r);
  release();
  OK(cw_free(dv));
  OK(cw_free(dout));
}

void test_printf_fragment(void) {
  if (on_host()) TEST_IGNORE_MESSAGE("no graphics on a CPU context");
  cw_texture rt;
  OK(cw_texture_create(&(cw_texture_desc){.width = 8, .height = 8, .format = WGPUTextureFormat_RGBA8Unorm}, &rt));
  capture();
  OK(cw_texture_clear(rt.view, (WGPUColor){0, 0, 0, 0}));
  OK(cw_draw(vs_cover, fs_print, cw_draw_config(.color = {{.view = rt.view}}, .vertex_count = 3), (), ()));
  OK(cw_device_synchronize());
  fflush(out_f);
  TEST_ASSERT_EQUAL_STRING("frag 0.5 0.5\n", out_buf);
  release();
  OK(cw_texture_destroy(rt));
}
