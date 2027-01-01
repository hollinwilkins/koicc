/* Bitwise operators in hook code: & | ^ ~ << >> and their compound
 * assignments, with C's precedence, in a many-hook point's hooks (a kernel,
 * per thread) and in a fragment shader's hook (OpenGL ES 2.0's float
 * arithmetic included), checked against the same C; and their errors. The
 * shaders keep to GLSL ES 1.00. */
#include "koitest.h"
#include <stdio.h>
#include <string.h>

/* ------------------------------------------------------------- hook points */
__hook__ koi_hook_many(which) koi_hook_buffers(params) koi_hook_params(params, at) koi_hook_uniforms(16)
int hb_op(unsigned which, int i, unsigned u, int at) {
  return -1;
}
__compute__ koi_workgroup_size(64, 1, 1)
void hb_kernel(int *out, int n) {
  int i = koi_global_id.x;
  if (i >= n) return;
  out[i] = hb_op((unsigned)(i % 4), i - 32, (unsigned)i * 2654435761u, i);
}

__hook__ koi_f32_4 hb_shade(koi_f32_2 uv, int v) { return koi_f32_4_make(0.0f, 0.0f, 0.0f, 1.0f); }
typedef struct {
  koi_f32_4 pos __position__;
  koi_f32_2 uv;
} HbVaryings;
__vertex__ HbVaryings hb_vs(float z) {
  int i = (int)koi_vertex_index;
  float x = i == 1 ? 2.0f : 0.0f, y = i == 2 ? 2.0f : 0.0f;
  HbVaryings o;
  o.pos = koi_f32_4_make(x * 2.0f - 1.0f, 1.0f - y * 2.0f, z, 1.0f);
  o.uv = koi_f32_2_make(x, y);
  return o;
}
__fragment__ koi_f32_4 hb_fs(HbVaryings in, int v) { return hb_shade(in.uv, v); }

/* ------------------------------------------------------------- the hooks, and the same in C */
#define HB_N 64
#define HB_SIG "int hb_op(unsigned which, int i, unsigned u, int at) {\n"
static const char *const hb_src[3] = {
    /* &, == binding tighter, >> arithmetic on a negative int, ~ */
    HB_SIG "  if ((i & 1) == 0) return i >> 2;\n"
           "  return ~i >> 1;\n"
           "}\n",
    /* the int compound assignments, | ^ and a param's word */
    "koi_hook_param float k;\n" HB_SIG "  int a = i ^ 0x5a;\n"
    "  a |= 0x100;\n"
    "  a &= ~3;\n"
    "  a <<= 2;\n"
    "  a ^= at;\n"
    "  a >>= 1;\n"
    "  return a + (int)k;\n"
    "}\n",
    /* unsigned: a xorshift (logical >>), ~, precedence of << against + and of | against & */
    HB_SIG "  unsigned v = u;\n"
           "  v ^= v << 13;\n"
           "  v ^= v >> 17;\n"
           "  v ^= v << 5;\n"
           "  return (int)(v >> 8) + (int)(~u & 0xffu) + (i & 3 | 4) + (1 << 3 + 1) + (int)(u >> 31 == 1u);\n"
           "}\n"};
static int hb_c(int which, int i, unsigned u, int at, float k) {
  switch (which) {
  case 0:
    if ((i & 1) == 0) return i >> 2;
    return ~i >> 1;
  case 1: {
    int a = i ^ 0x5a;
    a |= 0x100;
    a &= ~3;
    a <<= 2;
    a ^= at;
    a >>= 1;
    return a + (int)k;
  }
  case 2: {
    unsigned v = u;
    v ^= v << 13;
    v ^= v >> 17;
    v ^= v << 5;
    return (int)(v >> 8) + (int)(~u & 0xffu) + ((i & 3) | 4) + (1 << (3 + 1)) + (int)(u >> 31 == 1u);
  }
  default: return -1;
  }
}

static koi_hook *hb_create(const struct koi__hookpoint *point, const char *src) {
  koi_hook *h;
  koi_hook_error e;
  if (koi__hook_create(point, src, &h, &e) != KOI_SUCCESS) {
    char m[320];
    snprintf(m, sizeof m, "%d:%d: %s", e.line, e.column, e.message);
    TEST_FAIL_MESSAGE(m);
  }
  return h;
}

/* ------------------------------------------------------------- tests */
/* A list of the three hooks, thread i running hook i % 4 (3: the default). */
void test_hook_bits_list(void) {
  koi_hook *h[3];
  for (int j = 0; j < 3; ++j) h[j] = hb_create(KOI__HOOKPOINT(hb_op), hb_src[j]);
  float words[HB_N + 1];
  for (int i = 0; i <= HB_N; ++i) words[i] = 1000.0f; /* (k, at each thread's base) */
  koi_dptr(void) dw;
  koi_dptr(int) dout;
  OK(koi_malloc(&dw, sizeof words));
  OK(koi_malloc(&dout, HB_N * sizeof(int)));
  OK(koi_memcpy(dw, words, sizeof words));
  for (int j = 0; j < 3; ++j) OK(koi_hook_set_buffer(h[j], "params", dw, sizeof words));
  OK(koi_hook_bind_many(hb_op, h, 3));
  OK(koi_launch(hb_kernel, koi_dim3_make(1, 1, 1), dout, HB_N));
  int out[HB_N];
  OK(koi_memcpy(out, dout, sizeof out));
  for (int i = 0; i < HB_N; ++i) {
    int want = hb_c(i % 4, i - 32, (unsigned)i * 2654435761u, i, 1000.0f);
    if (out[i] != want) {
      char m[96];
      snprintf(m, sizeof m, "thread %d (hook %d): %d, expected %d", i, i % 4, out[i], want);
      TEST_FAIL_MESSAGE(m);
    }
  }
  OK(koi_hook_bind_many(hb_op, NULL, 0));
  OK(koi_free(dw));
  OK(koi_free(dout));
  for (int j = 0; j < 3; ++j) koi_hook_destroy(h[j]);
}

/* A fragment shader's hook, for a positive and a negative v: each channel
 * one operator's result, below 256. */
#define HB_SHADE(v)                                                              \
  int a = v & 0xf0;                                                              \
  int b = ((v >> 4) & 0xff) | 1;                                                 \
  int c = ((v ^ 0xff) << 1) & 0xff;                                              \
  int d = ~v & 0x7f;
#define HB_STR2(...) #__VA_ARGS__
#define HB_STR(...) HB_STR2(__VA_ARGS__)
void test_hook_bits_draw(void) {
  if (koi_context_get_backend(NULL) == KOI_BACKEND_CPU) TEST_IGNORE_MESSAGE("no draws on the CPU runtime");
  koi_hook *h = hb_create(KOI__HOOKPOINT(hb_shade),
                          "koi_f32_4 hb_shade(koi_f32_2 uv, int v) {\n" HB_STR(HB_SHADE(v)) "\n"
                          "  return koi_f32_4_make((float)a / 255.0f, (float)b / 255.0f, (float)c / 255.0f,\n"
                          "                        (float)d / 255.0f);\n"
                          "}\n");
  koi_hook *const hooks[] = {h, NULL};
  koi_texture *rt;
  OK(koi_texture_create(koi_texture_desc(.width = 4, .height = 4), &rt));
  unsigned char img[4 * 4 * 4];
  static const int vs[] = {0xa5, -91, 0x3c7, -1000};
  for (int k = 0; k < 4; ++k) {
    int v = vs[k];
    HB_SHADE(v)
    int want[4] = {a, b, c, d};
    OK(koi_draw(hb_vs, hb_fs, koi_draw_config(.color = {{rt, .clear = 1}}, .vertex_count = 3, .hooks = hooks), (0.5f),
                (v)));
    OK(koi_texture_read(rt, 0, 0, img, 0));
    const unsigned char *p = img + (1 * 4 + 1) * 4;
    for (int ch = 0; ch < 4; ++ch)
      if (p[ch] - want[ch] > 1 || want[ch] - p[ch] > 1) {
        char m[128];
        snprintf(m, sizeof m, "v %d: (%d, %d, %d, %d), expected (%d, %d, %d, %d)", v, p[0], p[1], p[2], p[3], want[0],
                 want[1], want[2], want[3]);
        TEST_FAIL_MESSAGE(m);
      }
  }
  koi_texture_destroy(rt);
  koi_hook_destroy(h);
}

/* Errors, with their place. */
static void hb_error(const char *body, int line, int col, const char *msg) {
  char src[512];
  snprintf(src, sizeof src, HB_SIG "%s}\n", body);
  koi_hook *h = NULL;
  koi_hook_error e;
  EXPECT(KOI_ERROR_INVALID_VALUE, koi__hook_create(KOI__HOOKPOINT(hb_op), src, &h, &e));
  if (e.line != line || e.column != col || !strstr(e.message, msg)) {
    char m[400];
    snprintf(m, sizeof m, "%d:%d: %s (expected %d:%d: ...%s...)", e.line, e.column, e.message, line, col, msg);
    TEST_FAIL_MESSAGE(m);
  }
}
void test_hook_bits_errors(void) {
  hb_error("  float f = 1.0f;\n  return (int)(f & 1.0f);\n", 3, 18, "'&' takes integers, not float");
  hb_error("  float f = 1.0f;\n  return i << f;\n", 3, 12, "'<<' takes integers, not float");
  hb_error("  return ~1.0f;\n", 2, 10, "'~' takes an integer, not float");
  hb_error("  float f = 1.0f;\n  f |= 1;\n  return 0;\n", 3, 5, "'|=' takes an int or unsigned variable");
  hb_error("  int a = 0;\n  return a <<= 1;\n", 3, 12, "assignments are statements");
}
