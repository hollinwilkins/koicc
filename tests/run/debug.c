/* Debug labels for GPU tools: koi_set_label, koi_texture_desc.label and
 * koi_texture_set_label, koi_push_debug_group and koi_pop_debug_group
 * around every kind of command (and across submits), and koi_capture_begin
 * and koi_capture_end. Every backend runs these; with KOI_DEBUG_LABELS=1
 * (run.debug-labels.*) each command is labelled too, and the backends'
 * validation (Dawn's, the Vulkan layer's, Metal's) checks that the groups
 * balance. On Metal the labels are read back through the Objective-C
 * runtime. */
#include "koitest.h"
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#if defined(KOI_METAL) && defined(__APPLE__)
#define DBG_OBJC 1
#include <objc/message.h>
#include <objc/runtime.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#define W 8
#define H 8

__compute__ koi_workgroup_size(64, 1, 1)
void dbg_fill(unsigned *p, unsigned v, int n) {
  int i = koi_global_id.x;
  if (i < n) p[i] = v + (unsigned)i;
}

typedef struct {
  koi_f32_4 pos __position__;
} DbgVaryings;
__vertex__ DbgVaryings dbgvs_full(float z) {
  int i = (int)koi_vertex_index;
  float x = i == 1 ? 2.0f : 0.0f, y = i == 2 ? 2.0f : 0.0f;
  DbgVaryings o;
  o.pos = koi_f32_4_make(x * 2.0f - 1.0f, 1.0f - y * 2.0f, z, 1.0f);
  return o;
}
__fragment__ koi_f32_4 dbgfs_color(DbgVaryings in, koi_f32_4 color) { return color; }

#ifdef DBG_OBJC
typedef void *dbg_id;
#define MSG(T, ...) ((T(*)(dbg_id, SEL, ##__VA_ARGS__))objc_msgSend)
/* An object's label, as a C string (or NULL). */
static const char *dbg_label(dbg_id o) {
  dbg_id s = MSG(dbg_id)(o, sel_registerName("label"));
  return s ? MSG(const char *)(s, sel_registerName("UTF8String")) : NULL;
}
static int dbg_metal(void) { return koi_context_get_backend(NULL) == KOI_BACKEND_METAL; }
#endif

static int dbg_gpu(void) { return koi_context_get_backend(NULL) != KOI_BACKEND_CPU; }

/* Launches dbg_fill and checks what it wrote. */
static void dbg_launch_check(koi_dptr(unsigned) d, unsigned v) {
  enum { N = 100 };
  unsigned h[N];
  OK(koi_launch(dbg_fill, koi_dim3_make(2, 1, 1), d, v, N));
  OK(koi_memcpy(h, d, sizeof h));
  for (unsigned i = 0; i < N; ++i) TEST_ASSERT_EQUAL_UINT(v + i, h[i]);
}

void test_debug_buffer_labels(void) {
  koi_dptr(unsigned) d;
  OK(koi_malloc(&d, 400));
  OK(koi_set_label(d, "debug buffer"));
  OK(koi_set_label((char *)d + 16, "debug buffer (inside)")); /* (an address inside names the allocation) */
#ifdef DBG_OBJC
  if (dbg_metal()) {
    void *b = NULL;
    uint64_t off = 1;
    OK(koim_get_buffer(d, &b, &off));
    TEST_ASSERT_EQUAL_STRING("debug buffer (inside)", dbg_label(b));
  }
#endif
  OK(koi_set_label(d, NULL)); /* (no label) */
  unsigned host = 0;
  TEST_ASSERT_EQUAL_INT(KOI_ERROR_INVALID_VALUE, koi_set_label(&host, "host"));
  koi_get_last_error();
  dbg_launch_check(d, 5);
  OK(koi_free(d));
}

/* Groups around launches, copies, fills, and across submits and waits. */
void test_debug_groups(void) {
  koi_dptr(unsigned) d, e;
  OK(koi_malloc(&d, 400));
  OK(koi_malloc(&e, 400));
  OK(koi_push_debug_group("outer"));
  OK(koi_memset(d, 0, 400));
  OK(koi_push_debug_group("inner"));
  OK(koi_launch(dbg_fill, koi_dim3_make(2, 1, 1), d, 10u, 100));
  OK(koi_memcpy(e, d, 400));
  OK(koi_pop_debug_group());
  OK(koi_submit());
  OK(koi_launch(dbg_fill, koi_dim3_make(2, 1, 1), d, 20u, 100)); /* (a new command buffer: "outer" replayed) */
  OK(koi_push_debug_group("after a submit"));
  dbg_launch_check(d, 30); /* (waits: the command buffer ends with its groups) */
  OK(koi_pop_debug_group());
  unsigned h[100];
  OK(koi_memcpy(h, e, sizeof h));
  for (unsigned i = 0; i < 100; ++i) TEST_ASSERT_EQUAL_UINT(10 + i, h[i]);
  OK(koi_pop_debug_group());
  /* nothing is open */
  TEST_ASSERT_EQUAL_INT(KOI_ERROR_INVALID_VALUE, koi_pop_debug_group());
  koi_get_last_error();
  /* at most 64 open; a NULL name is an empty one */
  for (int i = 0; i < 64; ++i) OK(koi_push_debug_group(i ? "deep" : NULL));
  TEST_ASSERT_EQUAL_INT(KOI_ERROR_INVALID_VALUE, koi_push_debug_group("too deep"));
  koi_get_last_error();
  dbg_launch_check(d, 40);
  for (int i = 0; i < 64; ++i) OK(koi_pop_debug_group());
  dbg_launch_check(d, 50);
  OK(koi_free(d));
  OK(koi_free(e));
}

/* Textures: the label in the description and koi_texture_set_label, and
 * groups around writes, reads, clears and draws. */
void test_debug_textures(void) {
  if (!dbg_gpu()) TEST_IGNORE_MESSAGE("no textures on the CPU runtime");
  koi_texture *t;
  OK(koi_texture_create(koi_texture_desc(.width = W, .height = H, .label = "debug texture"), &t));
  TEST_ASSERT_EQUAL_STRING("debug texture", koi_texture_get_desc(t).label);
#ifdef DBG_OBJC
  if (dbg_metal()) TEST_ASSERT_EQUAL_STRING("debug texture", dbg_label(koi_texture_get_koim(t).texture));
#endif
  OK(koi_texture_set_label(t, "renamed"));
  TEST_ASSERT_EQUAL_STRING("renamed", koi_texture_get_desc(t).label);
#ifdef DBG_OBJC
  if (dbg_metal()) TEST_ASSERT_EQUAL_STRING("renamed", dbg_label(koi_texture_get_koim(t).texture));
#endif
  OK(koi_texture_set_label(t, NULL));
  TEST_ASSERT_NULL(koi_texture_get_desc(t).label);
  koi_texture *u;
  OK(koi_texture_create(koi_texture_desc(.width = W, .height = H), &u));
  TEST_ASSERT_NULL(koi_texture_get_desc(u).label);
  koi_texture_destroy(u);

  unsigned char img[W * H * 4];
  memset(img, 9, sizeof img);
  OK(koi_push_debug_group("textures"));
  OK(koi_texture_write(t, 0, 0, img, 0));
  OK(koi_texture_clear(t, NULL));
  OK(koi_push_debug_group("draw"));
  OK(koi_draw(dbgvs_full, dbgfs_color, koi_draw_config(.color = {{t}}, .vertex_count = 3), (0.0f),
              (koi_f32_4_make(1.0f, 0.0f, 1.0f, 1.0f))));
  OK(koi_pop_debug_group());
  OK(koi_texture_read(t, 0, 0, img, 0));
  OK(koi_pop_debug_group());
  TEST_ASSERT_EQUAL_UINT8(255, img[0]);
  TEST_ASSERT_EQUAL_UINT8(0, img[1]);
  TEST_ASSERT_EQUAL_UINT8(255, img[(H * W - 1) * 4 + 2]);
  koi_texture_destroy(t);
}

/* Capture: Metal's to a .gputrace (with MTL_CAPTURE_ENABLED=1), RenderDoc's
 * when running under it; refused otherwise. */
void test_debug_capture(void) {
  TEST_ASSERT_EQUAL_INT(KOI_ERROR_INVALID_VALUE, koi_capture_end());
  koi_get_last_error();
  koi_dptr(unsigned) d;
  OK(koi_malloc(&d, 400));
#ifdef DBG_OBJC
  const char *env = getenv("MTL_CAPTURE_ENABLED");
  if (dbg_metal() && env && !strcmp(env, "1")) {
    char path[256];
    snprintf(path, sizeof path, "%s/koi-debug-%d.gputrace", getenv("TMPDIR") ? getenv("TMPDIR") : "/tmp", (int)getpid());
    OK(koi_capture_begin(path));
    TEST_ASSERT_EQUAL_INT(KOI_ERROR_INVALID_VALUE, koi_capture_begin(path));
    koi_get_last_error();
    OK(koi_push_debug_group("captured"));
    OK(koi_launch(dbg_fill, koi_dim3_make(2, 1, 1), d, 1u, 100));
    OK(koi_pop_debug_group());
    OK(koi_capture_end());
    struct stat st;
    TEST_ASSERT_EQUAL_INT(0, stat(path, &st));
    char cmd[300];
    snprintf(cmd, sizeof cmd, "rm -rf '%s'", path);
    TEST_ASSERT_EQUAL_INT(0, system(cmd));
    OK(koi_free(d));
    return;
  }
#endif
  koi_result r = koi_capture_begin(NULL);
  if (r == KOI_SUCCESS) { /* (under RenderDoc, or Xcode) */
    dbg_launch_check(d, 1);
    OK(koi_capture_end());
  } else {
    TEST_ASSERT_EQUAL_INT(KOI_ERROR_UNSUPPORTED, r);
    koi_get_last_error();
    TEST_ASSERT_EQUAL_INT(KOI_ERROR_INVALID_VALUE, koi_capture_end());
    koi_get_last_error();
  }
  OK(koi_free(d));
}
