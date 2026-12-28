/* Hook lists: hook points marked koi_hook_many(sel) run one of a list of
 * hooks per call, chosen by a parameter, in a kernel (per thread) and a
 * fragment shader (per pixel): lists of 0, 1, 3 and many hooks, selectors
 * out of range, uniforms per hook, a shared buffer slot, the variants a
 * bind builds, and the errors. The shaders keep to GLSL ES 1.00. */
#include "koitest.h"
#include <stdio.h>
#include <string.h>

/* ------------------------------------------------------------- hook points */
/* A kernel's: an unsigned selector, a buffer slot, uniforms per hook. */
__hook__ koi_hook_many(which) koi_hook_buffers(params) koi_hook_uniforms(32)
float hl_pick(unsigned which, float x, int i) {
  return -1.0f;
}
__compute__ koi_workgroup_size(64, 1, 1)
void hl_kernel(float *out, const unsigned *sel, int n) {
  int i = koi_global_id.x;
  if (i >= n) return;
  out[i] = hl_pick(sel[i], (float)i, i);
}

/* A fragment shader's: an int selector, the pixel's column of four. */
__hook__ koi_hook_many(which) koi_hook_uniforms(16)
koi_f32_4 hl_shade(int which, koi_f32_2 uv, koi_f32_4 base) {
  return base;
}
typedef struct {
  koi_f32_4 pos __position__;
  koi_f32_2 uv;
} HlVaryings;
__vertex__ HlVaryings hl_vs(float z) {
  int i = (int)koi_vertex_index;
  float x = i == 1 ? 2.0f : 0.0f, y = i == 2 ? 2.0f : 0.0f;
  HlVaryings o;
  o.pos = koi_f32_4_make(x * 2.0f - 1.0f, 1.0f - y * 2.0f, z, 1.0f);
  o.uv = koi_f32_2_make(x, y);
  return o;
}
__fragment__ koi_f32_4 hl_fs(HlVaryings in, koi_f32_4 color, int shift) {
  int column = (int)(in.uv.x * 4.0f);
  return hl_shade(column - shift, in.uv, color);
}

/* ------------------------------------------------------------- helpers */
#define HL_N 64
#define HL_W 16
#define HL_H 16

/* The kernel with selectors sel (the list bound, or hooks for the launch). */
static void hl_run(float *out, const unsigned *sel, koi_hook *const *hooks) {
  koi_dptr(float) dout;
  koi_dptr(unsigned) dsel;
  OK(koi_malloc(&dout, HL_N * sizeof *out));
  OK(koi_malloc(&dsel, HL_N * sizeof *sel));
  OK(koi_memcpy(dsel, sel, HL_N * sizeof *sel));
  if (hooks) OK(koi_launch_hooks(hl_kernel, koi_dim3_make(1, 1, 1), hooks, dout, dsel, HL_N));
  else OK(koi_launch(hl_kernel, koi_dim3_make(1, 1, 1), dout, dsel, HL_N));
  OK(koi_memcpy(out, dout, HL_N * sizeof *out));
  OK(koi_free(dout));
  OK(koi_free(dsel));
}

/* Hook j of the kernel's lists: x * k + j, k its uniform. */
static koi_hook *hl_hook(int j, float k) {
  char src[256];
  snprintf(src, sizeof src,
           "koi_hook_uniform float k;\n"
           "float hl_pick(unsigned which, float x, int i) { return x * k + %d.0f; }\n", j);
  koi_hook *h;
  OK(koi_hook_create(hl_pick, src, &h, NULL));
  OK(koi_hook_set_f32(h, "k", k));
  return h;
}

static void hl_expect(const float *out, const unsigned *sel, unsigned n, const float *k, const int *tag, int line) {
  for (int i = 0; i < HL_N; ++i) {
    float want = sel[i] < n ? (float)i * k[sel[i]] + (float)tag[sel[i]] : -1.0f;
    if (out[i] != want) {
      char m[128];
      snprintf(m, sizeof m, "out[%d] (selector %u of %u hooks) is %g, expected %g", i, sel[i], n, out[i], want);
      UNITY_TEST_FAIL(line, m);
    }
  }
}
#define HL_EXPECT(out, sel, n, k, tag) hl_expect(out, sel, n, k, tag, __LINE__)

static int hl_gpu(void) { /* contexts whose kernels are built per list (else the interpreter runs them) */
  int bk = koi_context_get_backend(NULL);
  return bk != KOI_BACKEND_CPU && bk != KOI_BACKEND_GLES20 && bk != KOI_BACKEND_GLES30;
}

/* ------------------------------------------------------------- tests */
/* Lists of 0, 1 and 3 hooks, bound on the context and per launch, each
 * thread choosing; selectors past the list (and 0xffffffff) run the default. */
void test_hooks_list_kernel(void) {
  unsigned sel[HL_N];
  for (int i = 0; i < HL_N; ++i) sel[i] = (unsigned)(i % 5);
  sel[7] = 0xffffffffu;
  float out[HL_N], k[3] = {1.0f, 2.0f, 3.0f};
  int tag[3] = {100, 200, 300};
  koi_hook *h[3];
  for (int j = 0; j < 3; ++j) h[j] = hl_hook(tag[j], k[j]);

  hl_run(out, sel, NULL); /* nothing bound: the default */
  HL_EXPECT(out, sel, 0, k, tag);
  OK(koi_hook_bind_many(hl_pick, h, 0)); /* an empty list: the default */
  hl_run(out, sel, NULL);
  HL_EXPECT(out, sel, 0, k, tag);
  OK(koi_hook_bind_many(hl_pick, h, 1));
  hl_run(out, sel, NULL);
  HL_EXPECT(out, sel, 1, k, tag);
  OK(koi_hook_bind_many(hl_pick, h, 3));
  hl_run(out, sel, NULL);
  HL_EXPECT(out, sel, 3, k, tag);
  OK(koi_hook_bind(hl_pick, h[0])); /* one hook: a list of one */
  hl_run(out, sel, NULL);
  HL_EXPECT(out, sel, 1, k, tag);
  OK(koi_hook_bind_many(hl_pick, NULL, 0));
  hl_run(out, sel, NULL);
  HL_EXPECT(out, sel, 0, k, tag);

  /* per launch, as a list hook, over what the context binds */
  koi_hook *list;
  OK(koi_hook_list_create(hl_pick, h, 3, &list));
  OK(koi_hook_bind(hl_pick, h[2]));
  koi_hook *const hooks[] = {list, NULL};
  hl_run(out, sel, hooks);
  HL_EXPECT(out, sel, 3, k, tag);
  hl_run(out, sel, NULL);
  float k2[1] = {3.0f};
  int tag2[1] = {300};
  HL_EXPECT(out, sel, 1, k2, tag2);
  OK(koi_hook_bind(hl_pick, NULL));
  koi_hook_destroy(list);
  for (int j = 0; j < 3; ++j) koi_hook_destroy(h[j]);
}

/* The most hooks a list holds, each with its own uniform: every thread a
 * hook of its own, and the selectors past them. */
void test_hooks_list_max(void) {
  enum { N = KOI_HOOK_LIST_MAX };
  static koi_hook *h[N + 1];
  static float k[N];
  static int tag[N];
  for (int j = 0; j < N; ++j) {
    k[j] = (float)(j % 7) + 0.5f;
    tag[j] = j * 3;
    h[j] = hl_hook(tag[j], k[j]);
  }
  h[N] = h[0];
  koi_hook *list;
  EXPECT(KOI_ERROR_LIMIT_EXCEEDED, koi_hook_list_create(hl_pick, h, N + 1, &list));
  OK(koi_hook_list_create(hl_pick, h, N, &list));
  unsigned sel[HL_N];
  float out[HL_N];
  for (int pass = 0; pass < 4; ++pass) {
    for (int i = 0; i < HL_N; ++i) sel[i] = (unsigned)(pass * HL_N + i);
    if (pass == 3) sel[5] = N, sel[6] = N + 1, sel[9] = 1000;
    koi_hook *const hooks[] = {list, NULL};
    hl_run(out, sel, hooks);
    HL_EXPECT(out, sel, N, k, tag);
  }
  koi_hook_destroy(list);
  for (int j = 0; j < N; ++j) koi_hook_destroy(h[j]);
}

/* Uniforms are per hook: two hooks of one source differ by them, and a
 * change shows at the next launch without building anything. */
void test_hooks_list_uniforms(void) {
  koi_hook *h[2];
  h[0] = hl_hook(0, 2.0f);
  h[1] = hl_hook(0, 5.0f);
  unsigned sel[HL_N];
  for (int i = 0; i < HL_N; ++i) sel[i] = (unsigned)(i % 2);
  float out[HL_N], k[2] = {2.0f, 5.0f};
  int tag[2] = {0, 0};
  OK(koi_hook_bind_many(hl_pick, h, 2));
  hl_run(out, sel, NULL);
  HL_EXPECT(out, sel, 2, k, tag);
  unsigned built = koi__hook_variants();
  OK(koi_hook_set_f32(h[1], "k", 7.0f));
  k[1] = 7.0f;
  hl_run(out, sel, NULL);
  HL_EXPECT(out, sel, 2, k, tag);
  OK(koi_hook_set_f32(h[0], "k", -1.0f));
  k[0] = -1.0f;
  hl_run(out, sel, NULL);
  HL_EXPECT(out, sel, 2, k, tag);
  TEST_ASSERT_EQUAL_UINT(built, koi__hook_variants());
  OK(koi_hook_bind_many(hl_pick, NULL, 0));
  koi_hook_destroy(h[0]);
  koi_hook_destroy(h[1]);
}

/* A list is known by its hooks in order: binding it again (another list
 * holding them included) builds nothing; another order builds anew, and
 * runs that order. koi_hook_prepare builds a list ahead of its launch. */
void test_hooks_list_cache(void) {
  koi_hook *h[3];
  float k[3] = {1.0f, 1.0f, 1.0f};
  int tag[3] = {10, 20, 30};
  for (int j = 0; j < 3; ++j) h[j] = hl_hook(tag[j], k[j]);
  unsigned sel[HL_N];
  for (int i = 0; i < HL_N; ++i) sel[i] = (unsigned)(i % 3);
  float out[HL_N];
  int gpu = hl_gpu();
  OK(koi_hook_bind_many(hl_pick, h, 3));
  unsigned b0 = koi__hook_variants();
  hl_run(out, sel, NULL);
  HL_EXPECT(out, sel, 3, k, tag);
  unsigned b1 = koi__hook_variants();
  if (gpu) TEST_ASSERT_EQUAL_UINT(b0 + 1, b1);
  OK(koi_hook_bind_many(hl_pick, h, 3)); /* the same hooks: nothing new */
  hl_run(out, sel, NULL);
  koi_hook *list;
  OK(koi_hook_list_create(hl_pick, h, 3, &list));
  koi_hook *const hooks[] = {list, NULL};
  hl_run(out, sel, hooks);
  HL_EXPECT(out, sel, 3, k, tag);
  TEST_ASSERT_EQUAL_UINT(b1, koi__hook_variants());
  /* reversed: built, and run so */
  koi_hook *r[3] = {h[2], h[1], h[0]};
  float kr[3] = {1.0f, 1.0f, 1.0f};
  int tagr[3] = {30, 20, 10};
  koi_hook *rl;
  OK(koi_hook_list_create(hl_pick, r, 3, &rl));
  OK(koi_hook_prepare(rl));
  unsigned b2 = koi__hook_variants();
  if (gpu) TEST_ASSERT_EQUAL_UINT(b1 + 1, b2);
  koi_hook *const rh[] = {rl, NULL};
  hl_run(out, sel, rh);
  HL_EXPECT(out, sel, 3, kr, tagr);
  TEST_ASSERT_EQUAL_UINT(b2, koi__hook_variants());
  OK(koi_hook_bind_many(hl_pick, NULL, 0));
  koi_hook_destroy(rl);
  koi_hook_destroy(list);
  for (int j = 0; j < 3; ++j) koi_hook_destroy(h[j]);
}

/* A buffer slot the list's hooks share: bound by one, read by all; two
 * hooks binding different memory is unsupported. */
void test_hooks_list_buffers(void) {
  static const char src[] =
      "float hl_pick(unsigned which, float x, int i) {\n"
      "  return koi_hook_load(params, (int)which) + (float)koi_hook_length(params);\n"
      "}\n";
  koi_hook *h[3];
  for (int j = 0; j < 3; ++j) OK(koi_hook_create(hl_pick, src, &h[j], NULL));
  float words[3] = {0.5f, 1.5f, 2.5f};
  koi_dptr(float) dw, dx;
  OK(koi_malloc(&dw, sizeof words));
  OK(koi_malloc(&dx, sizeof words));
  OK(koi_memcpy(dw, words, sizeof words));
  OK(koi_hook_set_buffer(h[1], "params", dw, sizeof words));
  EXPECT(KOI_ERROR_INVALID_VALUE, koi_hook_set_buffer(h[1], "koi_hu", dw, sizeof words));
  unsigned sel[HL_N];
  for (int i = 0; i < HL_N; ++i) sel[i] = (unsigned)(i % 4);
  float out[HL_N];
  OK(koi_hook_bind_many(hl_pick, h, 3));
  hl_run(out, sel, NULL);
  for (int i = 0; i < HL_N; ++i) TEST_ASSERT_EQUAL_FLOAT(sel[i] < 3 ? words[sel[i]] + 3.0f : -1.0f, out[i]);
  OK(koi_hook_set_buffer(h[2], "params", dw, sizeof words)); /* the same: fine */
  hl_run(out, sel, NULL);
  TEST_ASSERT_EQUAL_FLOAT(words[2] + 3.0f, out[2]);
  OK(koi_hook_set_buffer(h[2], "params", dx, sizeof words));
  koi_dptr(float) dout;
  koi_dptr(unsigned) dsel;
  OK(koi_malloc(&dout, sizeof out));
  OK(koi_malloc(&dsel, sizeof sel));
  EXPECT(KOI_ERROR_UNSUPPORTED, koi_launch(hl_kernel, koi_dim3_make(1, 1, 1), dout, dsel, HL_N));
  OK(koi_hook_bind_many(hl_pick, NULL, 0));
  OK(koi_free(dout));
  OK(koi_free(dsel));
  OK(koi_free(dw));
  OK(koi_free(dx));
  for (int j = 0; j < 3; ++j) koi_hook_destroy(h[j]);
}

/* Misuse. */
void test_hooks_list_errors(void) {
  koi_hook *h, *list, *other;
  OK(koi_hook_create(hl_pick, "float hl_pick(unsigned which, float x, int i) { return x; }", &h, NULL));
  OK(koi_hook_create(hl_shade, "koi_f32_4 hl_shade(int which, koi_f32_2 uv, koi_f32_4 base) { return base; }", &other,
                     NULL));
  koi_hook *mixed[2] = {h, other};
  EXPECT(KOI_ERROR_INVALID_VALUE, koi_hook_list_create(hl_pick, mixed, 2, &list));
  EXPECT(KOI_ERROR_INVALID_VALUE, koi_hook_bind_many(hl_pick, mixed, 2));
  OK(koi_hook_list_create(hl_pick, &h, 1, &list));
  koi_hook *nested[1] = {list};
  koi_hook *l2;
  EXPECT(KOI_ERROR_INVALID_VALUE, koi_hook_list_create(hl_pick, nested, 1, &l2));
  EXPECT(KOI_ERROR_INVALID_VALUE, koi_hook_set_f32(list, "k", 1.0f));
  EXPECT(KOI_ERROR_INVALID_VALUE, koi_hook_bind(hl_shade, list));
  koi_hook_destroy(list);
  koi_hook_destroy(other);
  koi_hook_destroy(h);
}

/* A fragment shader choosing per pixel (its column, less a shift): lists
 * of 0, 1, 3 and many hooks, each hook's color its own uniform; columns
 * past the list or below 0 draw the default. */
static koi_hook *hl_color_hook(int j) {
  koi_hook *h;
  OK(koi_hook_create(hl_shade, "koi_hook_uniform koi_f32_4 c;\n"
                               "koi_f32_4 hl_shade(int which, koi_f32_2 uv, koi_f32_4 base) { return c; }\n",
                     &h, NULL));
  OK(koi_hook_set_f32_4(h, "c", koi_f32_4_make((float)(j % 4) / 3.0f, (float)(j / 4 % 4) / 3.0f, 0.5f, 1.0f)));
  return h;
}
void test_hooks_list_draw(void) {
  if (koi_context_get_backend(NULL) == KOI_BACKEND_CPU) TEST_IGNORE_MESSAGE("no draws on the CPU runtime");
  enum { N = 40 };
  koi_hook *h[N];
  for (int j = 0; j < N; ++j) h[j] = hl_color_hook(j);
  koi_texture *rt;
  OK(koi_texture_create(koi_texture_desc(.width = HL_W, .height = HL_H), &rt));
  unsigned char img[HL_W * HL_H * 4];
  koi_f32_4 red = koi_f32_4_make(1.0f, 0.0f, 0.0f, 1.0f);
  static const unsigned counts[] = {0, 1, 3, N};
  static const int shifts[] = {0, 1, -36};
  for (unsigned c = 0; c < 4; ++c) {
    koi_hook *list;
    OK(koi_hook_list_create(hl_shade, h, counts[c], &list));
    koi_hook *const hooks[] = {list, NULL};
    for (unsigned s = 0; s < 3; ++s) {
      OK(koi_draw(hl_vs, hl_fs, koi_draw_config(.color = {{rt, .clear = 1}}, .vertex_count = 3, .hooks = hooks), (0.5f),
                  (red, shifts[s])));
      OK(koi_texture_read(rt, 0, 0, img, 0));
      for (int col = 0; col < 4; ++col) {
        int which = col - shifts[s], x = col * 4 + 2, y = 8;
        const unsigned char *p = img + (y * HL_W + x) * 4;
        int r = 255, g = 0, b = 0;
        if (which >= 0 && (unsigned)which < counts[c]) {
          r = (int)((float)(which % 4) / 3.0f * 255.0f + 0.5f);
          g = (int)((float)(which / 4 % 4) / 3.0f * 255.0f + 0.5f);
          b = 128;
        }
        if (p[0] - r > 2 || r - p[0] > 2 || p[1] - g > 2 || g - p[1] > 2 || p[2] - b > 2 || b - p[2] > 2) {
          char m[160];
          snprintf(m, sizeof m, "%u hooks, shift %d: column %d is (%d, %d, %d), expected (%d, %d, %d)", counts[c],
                   shifts[s], col, p[0], p[1], p[2], r, g, b);
          TEST_FAIL_MESSAGE(m);
        }
      }
    }
    koi_hook_destroy(list);
  }
  /* bound on the context; rebinding builds nothing */
  OK(koi_hook_bind_many(hl_shade, h, 3));
  OK(koi_draw(hl_vs, hl_fs, koi_draw_config(.color = {{rt, .clear = 1}}, .vertex_count = 3), (0.5f), (red, 0)));
  unsigned built = koi__hook_variants();
  OK(koi_hook_bind_many(hl_shade, h, 3));
  OK(koi_draw(hl_vs, hl_fs, koi_draw_config(.color = {{rt, .clear = 1}}, .vertex_count = 3), (0.5f), (red, 0)));
  TEST_ASSERT_EQUAL_UINT(built, koi__hook_variants());
  OK(koi_texture_read(rt, 0, 0, img, 0));
  TEST_ASSERT_EQUAL_UINT8(0, img[(8 * HL_W + 2) * 4]);       /* hook 0: red 0 */
  TEST_ASSERT_EQUAL_UINT8(255, img[(8 * HL_W + 14) * 4]);    /* column 3: the default's red */
  OK(koi_hook_bind_many(hl_shade, NULL, 0));
  koi_texture_destroy(rt);
  for (int j = 0; j < N; ++j) koi_hook_destroy(h[j]);
}
