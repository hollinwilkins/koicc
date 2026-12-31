/* Per-call hook params (koi_hook_param on a point marked koi_hook_params):
 * a kernel whose threads read two blocks of params from one buffer slot, in
 * the hook function and its helpers; a fragment shader drawn with two bases;
 * a many-hook list mixing hooks with and without params; reflection; and
 * the compile errors. The shaders keep to GLSL ES 1.00. */
#include "koitest.h"
#include <stdio.h>
#include <string.h>

/* ------------------------------------------------------------- hook points */
/* A kernel's: per-call params in slot args from word `at`. */
__hook__ koi_hook_buffers(args) koi_hook_params(args, at) koi_hook_uniforms(16)
float hp_eval(koi_f32_2 p, int at) {
  return -1.0f;
}
/* A point without per-call params. */
__hook__ float hp_plain(float x) { return x; }
__compute__ koi_workgroup_size(64, 1, 1)
void hp_kernel(float *out, const int *base, int n) {
  int i = koi_global_id.x;
  if (i >= n) return;
  out[i] = hp_eval(koi_f32_2_make((float)i, 1.0f), base[i]) + hp_plain(0.0f);
}

/* A list's: an unsigned selector, an unsigned base. */
__hook__ koi_hook_many(which) koi_hook_buffers(args) koi_hook_params(args, at)
float hp_pick(unsigned which, float x, unsigned at) {
  return -1.0f;
}
__compute__ koi_workgroup_size(64, 1, 1)
void hp_pick_kernel(float *out, int n) {
  int i = koi_global_id.x;
  if (i >= n) return;
  out[i] = hp_pick((unsigned)(i % 4), (float)i, (unsigned)(i % 2) * 8u);
}

/* A fragment shader's. */
__hook__ koi_hook_buffers(args) koi_hook_params(args, at)
koi_f32_4 hp_shade(koi_f32_2 uv, int at) {
  return koi_f32_4_make(1.0f, 0.0f, 0.0f, 1.0f);
}
typedef struct {
  koi_f32_4 pos __position__;
  koi_f32_2 uv;
} HpVaryings;
__vertex__ HpVaryings hp_vs(float z) {
  int i = (int)koi_vertex_index;
  float x = i == 1 ? 2.0f : 0.0f, y = i == 2 ? 2.0f : 0.0f;
  HpVaryings o;
  o.pos = koi_f32_4_make(x * 2.0f - 1.0f, 1.0f - y * 2.0f, z, 1.0f);
  o.uv = koi_f32_2_make(x, y);
  return o;
}
__fragment__ koi_f32_4 hp_fs(HpVaryings in, int at) { return hp_shade(in.uv, at); }

/* ------------------------------------------------------------- helpers */
#define HP_N 64

static const char hp_src[] =
    "koi_hook_param float width = 10.0f;\n"
    "koi_hook_param koi_f32_2 offset = {0.0f};\n"
    "koi_hook_param koi_f32_4 tint = koi_f32_4_make(1.0f, 0.5f, -0.25f, 1.0f);\n"
    "koi_hook_param koi_f32_3 spare = {-1.0f, 2.0f};\n"
    "float inner(void) { return offset.x; }\n"
    "float scaled(float x) { return x * width + inner(); }\n"
    "float hp_eval(koi_f32_2 p, int at) {\n"
    "  koi_f32_4 t = tint;\n"
    "  return scaled(p.x) + offset.y * p.y + t.x + tint.y * 2.0f + koi_dot(tint, koi_f32_4_make(0.0f, 0.0f, 3.0f, 4.0f)) - tint.y * 0.0f;\n"
    "}\n";

static koi_hook *hp_create(const struct koi__hookpoint *point, const char *src) {
  koi_hook *h;
  koi_hook_error e;
  if (koi__hook_create(point, src, &h, &e) != KOI_SUCCESS) {
    char m[320];
    snprintf(m, sizeof m, "%d:%d: %s", e.line, e.column, e.message);
    TEST_FAIL_MESSAGE(m);
  }
  return h;
}

/* hp_src's value for a block {width, offset.x, offset.y, tint...} and p = (i, 1). */
static float hp_want(const float *b, int i) {
  return (float)i * b[0] + b[1] + b[2] + b[3] + b[4] * 2.0f + b[5] * 3.0f + b[6] * 4.0f;
}

/* ------------------------------------------------------------- tests */
/* Two blocks of params in one slot, at words 0 and 9: even threads read the
 * first, odd ones the second, through the hook function and two helpers. */
void test_hook_params_kernel(void) {
  koi_hook *h = hp_create(KOI__HOOKPOINT(hp_eval), hp_src);
  float words[16] = {2.0f, 5.0f, 7.0f, 1.0f, 2.0f, 3.0f, 4.0f, 0.0f, 0.0f,
                     3.0f, 11.0f, 13.0f, 10.0f, 20.0f, 30.0f, 40.0f};
  int base[HP_N];
  for (int i = 0; i < HP_N; ++i) base[i] = i % 2 ? 9 : 0;
  koi_dptr(void) dw;
  koi_dptr(int) db;
  koi_dptr(float) dout;
  OK(koi_malloc(&dw, sizeof words));
  OK(koi_malloc(&db, sizeof base));
  OK(koi_malloc(&dout, HP_N * sizeof(float)));
  OK(koi_memcpy(dw, words, sizeof words));
  OK(koi_memcpy(db, base, sizeof base));
  OK(koi_hook_set_buffer(h, "args", dw, sizeof words));
  koi_hook *const hooks[] = {h, NULL};
  OK(koi_launch_hooks(hp_kernel, koi_dim3_make(1, 1, 1), hooks, dout, db, HP_N));
  float out[HP_N];
  OK(koi_memcpy(out, dout, sizeof out));
  for (int i = 0; i < HP_N; ++i) {
    float want = hp_want(words + base[i], i);
    if (out[i] != want) {
      char m[96];
      snprintf(m, sizeof m, "out[%d] is %g, expected %g", i, out[i], want);
      TEST_FAIL_MESSAGE(m);
    }
  }
  /* the default body ignores them */
  OK(koi_launch(hp_kernel, koi_dim3_make(1, 1, 1), dout, db, HP_N));
  OK(koi_memcpy(out, dout, sizeof out));
  CHECK(out[3] == -1.0f);
  OK(koi_free(dw));
  OK(koi_free(db));
  OK(koi_free(dout));
  koi_hook_destroy(h);
}

/* Reflection: names, types, offsets, components and defaults, in order. */
void test_hook_params_reflection(void) {
  koi_hook *h = hp_create(KOI__HOOKPOINT(hp_eval), hp_src);
  TEST_ASSERT_EQUAL_UINT(4, koi_hook_param_count(h));
  TEST_ASSERT_EQUAL_UINT(10, koi_hook_param_words(h));
  static const char *names[] = {"width", "offset", "tint", "spare"};
  static const koi_hook_param_type types[] = {KOI_HOOK_PARAM_F32, KOI_HOOK_PARAM_F32_2, KOI_HOOK_PARAM_F32_4,
                                              KOI_HOOK_PARAM_F32_3};
  static const unsigned offs[] = {0, 1, 3, 7}, comps[] = {1, 2, 4, 3};
  static const float defs[4][4] = {{10.0f, 0, 0, 0}, {0, 0, 0, 0}, {1.0f, 0.5f, -0.25f, 1.0f}, {-1.0f, 2.0f, 0, 0}};
  for (unsigned i = 0; i < 4; ++i) {
    koi_hook_param_info info;
    OK(koi_hook_param_get(h, i, &info));
    TEST_ASSERT_EQUAL_STRING(names[i], info.name);
    TEST_ASSERT_EQUAL_INT(types[i], info.type);
    TEST_ASSERT_EQUAL_UINT(offs[i], info.offset);
    TEST_ASSERT_EQUAL_UINT(comps[i], info.components);
    for (int c = 0; c < 4; ++c) TEST_ASSERT_EQUAL_FLOAT(defs[i][c], info.defaults[c]);
  }
  koi_hook_param_info info;
  EXPECT(KOI_ERROR_INVALID_VALUE, koi_hook_param_get(h, 4, &info));
  koi_hook_destroy(h);
  /* none declared; a list hook */
  koi_hook *p = hp_create(KOI__HOOKPOINT(hp_plain), "float hp_plain(float x) { return x * 2.0f; }\n");
  TEST_ASSERT_EQUAL_UINT(0, koi_hook_param_count(p));
  TEST_ASSERT_EQUAL_UINT(0, koi_hook_param_words(p));
  EXPECT(KOI_ERROR_INVALID_VALUE, koi_hook_param_get(p, 0, &info));
  koi_hook_destroy(p);
  koi_hook *one = hp_create(KOI__HOOKPOINT(hp_pick), "koi_hook_param float k = -2.0f;\n"
                                                     "float hp_pick(unsigned which, float x, unsigned at) { return k; }\n");
  koi_hook *list;
  OK(koi_hook_list_create(hp_pick, &one, 1, &list));
  TEST_ASSERT_EQUAL_UINT(1, koi_hook_param_count(one));
  OK(koi_hook_param_get(one, 0, &info));
  TEST_ASSERT_EQUAL_FLOAT(-2.0f, info.defaults[0]);
  TEST_ASSERT_EQUAL_UINT(0, koi_hook_param_count(list));
  koi_hook_destroy(list);
  koi_hook_destroy(one);
}

/* A list of hooks with and without params, sharing the slot: per thread,
 * hook i % 4 (3: the default) with base 0 or 8. */
void test_hook_params_list(void) {
  koi_hook *h[3];
  h[0] = hp_create(KOI__HOOKPOINT(hp_pick), "koi_hook_param float k = 1.0f;\n"
                                            "float hp_pick(unsigned which, float x, unsigned at) { return x * k; }\n");
  h[1] = hp_create(KOI__HOOKPOINT(hp_pick), "float hp_pick(unsigned which, float x, unsigned at) {\n"
                                            "  return x + 1000.0f + koi_hook_load(args, 7u);\n"
                                            "}\n");
  h[2] = hp_create(KOI__HOOKPOINT(hp_pick), "koi_hook_param koi_f32_3 v;\n"
                                            "float hp_pick(unsigned which, float x, unsigned at) {\n"
                                            "  return v.x + v.y * x + v.z;\n"
                                            "}\n");
  float words[16] = {3.0f, 4.0f, 5.0f, 0.0f, 0.0f, 0.0f, 0.0f, 100.0f, -1.0f, 2.0f, 7.0f};
  koi_dptr(void) dw;
  koi_dptr(float) dout;
  OK(koi_malloc(&dw, sizeof words));
  OK(koi_malloc(&dout, HP_N * sizeof(float)));
  OK(koi_memcpy(dw, words, sizeof words));
  for (int j = 0; j < 3; ++j) OK(koi_hook_set_buffer(h[j], "args", dw, sizeof words));
  OK(koi_hook_bind_many(hp_pick, h, 3));
  OK(koi_launch(hp_pick_kernel, koi_dim3_make(1, 1, 1), dout, HP_N));
  float out[HP_N];
  OK(koi_memcpy(out, dout, sizeof out));
  for (int i = 0; i < HP_N; ++i) {
    const float *b = words + (i % 2) * 8, x = (float)i;
    float want = i % 4 == 0 ? x * b[0] : i % 4 == 1 ? x + 1100.0f : i % 4 == 2 ? b[0] + b[1] * x + b[2] : -1.0f;
    if (out[i] != want) {
      char m[96];
      snprintf(m, sizeof m, "out[%d] is %g, expected %g", i, out[i], want);
      TEST_FAIL_MESSAGE(m);
    }
  }
  OK(koi_hook_bind_many(hp_pick, NULL, 0));
  OK(koi_free(dw));
  OK(koi_free(dout));
  for (int j = 0; j < 3; ++j) koi_hook_destroy(h[j]);
}

/* A fragment shader drawn twice, with bases 0 and 5. */
void test_hook_params_draw(void) {
  if (koi_context_get_backend(NULL) == KOI_BACKEND_CPU) TEST_IGNORE_MESSAGE("no draws on the CPU runtime");
  koi_hook *h = hp_create(KOI__HOOKPOINT(hp_shade), "koi_hook_param koi_f32_4 color;\n"
                                                   "koi_hook_param float scale = 1.0f;\n"
                                                   "koi_f32_4 hp_shade(koi_f32_2 uv, int at) {\n"
                                                   "  return koi_mul(color, koi_f32_4_make(scale, scale, scale, 1.0f));\n"
                                                   "}\n");
  float words[10] = {0.0f, 1.0f, 0.0f, 1.0f, 0.5f, 1.0f, 0.0f, 1.0f, 1.0f, 1.0f};
  koi_dptr(void) dw;
  OK(koi_malloc(&dw, sizeof words));
  OK(koi_memcpy(dw, words, sizeof words));
  OK(koi_hook_set_buffer(h, "args", dw, sizeof words));
  koi_hook *const hooks[] = {h, NULL};
  koi_texture *rt;
  OK(koi_texture_create(koi_texture_desc(.width = 8, .height = 8), &rt));
  unsigned char img[8 * 8 * 4];
  static const int bases[] = {0, 5};
  static const int want[2][3] = {{0, 128, 0}, {255, 0, 255}};
  for (int d = 0; d < 2; ++d) {
    OK(koi_draw(hp_vs, hp_fs, koi_draw_config(.color = {{rt, .clear = 1}}, .vertex_count = 3, .hooks = hooks), (0.5f),
                (bases[d])));
    OK(koi_texture_read(rt, 0, 0, img, 0));
    const unsigned char *p = img + (2 * 8 + 2) * 4;
    for (int c = 0; c < 3; ++c)
      if (p[c] - want[d][c] > 2 || want[d][c] - p[c] > 2) {
        char m[96];
        snprintf(m, sizeof m, "base %d: (%d, %d, %d), expected (%d, %d, %d)", bases[d], p[0], p[1], p[2], want[d][0],
                 want[d][1], want[d][2]);
        TEST_FAIL_MESSAGE(m);
      }
  }
  koi_texture_destroy(rt);
  OK(koi_free(dw));
  koi_hook_destroy(h);
}

/* Errors, with their place. */
static void hp_error(const struct koi__hookpoint *point, const char *src, int line, int col, const char *msg) {
  koi_hook *h = NULL;
  koi_hook_error e;
  EXPECT(KOI_ERROR_INVALID_VALUE, koi__hook_create(point, src, &h, &e));
  if (e.line != line || e.column != col || !strstr(e.message, msg)) {
    char m[400];
    snprintf(m, sizeof m, "%d:%d: %s (expected %d:%d: ...%s...)", e.line, e.column, e.message, line, col, msg);
    TEST_FAIL_MESSAGE(m);
  }
}
void test_hook_params_errors(void) {
  const struct koi__hookpoint *ev = KOI__HOOKPOINT(hp_eval), *pl = KOI__HOOKPOINT(hp_plain);
  static const char fn[] = "float hp_eval(koi_f32_2 p, int at) { return 0.0f; }\n";
  char src[512];
  /* assigned, in the hook function and a helper, whole or a component */
  hp_error(ev, "koi_hook_param float width;\n"
               "float hp_eval(koi_f32_2 p, int at) {\n"
               "  width = 1.0f;\n"
               "  return 0.0f;\n"
               "}\n",
           3, 9, "'width' is a per-call param (koi_hook_param): it's read-only");
  hp_error(ev, "koi_hook_param koi_f32_2 offset;\n"
               "void f(void) { offset.x += 1.0f; }\n", 2, 25, "read-only");
  hp_error(ev, "koi_hook_param float width;\n"
               "float hp_eval(koi_f32_2 p, int at) {\n"
               "  width++;\n"
               "  return 0.0f;\n"
               "}\n",
           3, 8, "read-only");
  /* bad defaults and types */
  snprintf(src, sizeof src, "koi_hook_param float width = 1.0f + 2.0f;\n%s", fn);
  hp_error(ev, src, 1, 35, "default is made of constant numbers");
  snprintf(src, sizeof src, "koi_hook_param float width = p;\n%s", fn);
  hp_error(ev, src, 1, 30, "default is made of constant numbers");
  snprintf(src, sizeof src, "koi_hook_param koi_f32_2 o = koi_f32_4_make(1, 2, 3, 4);\n%s", fn);
  hp_error(ev, src, 1, 30, "koi_f32_2_make(...) or {...}");
  snprintf(src, sizeof src, "koi_hook_param koi_f32_2 o = koi_f32_2_make(1.0f, sinf(1.0f));\n%s", fn);
  hp_error(ev, src, 1, 51, "default is made of constant numbers");
  snprintf(src, sizeof src, "koi_hook_param koi_f32_2 o = {1.0f, 2.0f, 3.0f};\n%s", fn);
  hp_error(ev, src, 1, 43, "too many components");
  snprintf(src, sizeof src, "koi_hook_param int n;\n%s", fn);
  hp_error(ev, src, 1, 16, "a float, koi_f32_2, koi_f32_3 or koi_f32_4");
  /* a point without them */
  hp_error(pl, "koi_hook_param float k;\nfloat hp_plain(float x) { return x; }\n", 1, 1,
           "this hook point has no per-call params");
  /* name clashes */
  snprintf(src, sizeof src, "koi_hook_param float a, a;\n%s", fn);
  hp_error(ev, src, 1, 25, "'a' is already a koi_hook_param");
  snprintf(src, sizeof src, "koi_hook_param float args;\n%s", fn);
  hp_error(ev, src, 1, 22, "'args' is already a buffer slot");
  snprintf(src, sizeof src, "koi_hook_uniform float u;\nkoi_hook_param float u;\n%s", fn);
  hp_error(ev, src, 2, 22, "'u' is already a uniform");
  snprintf(src, sizeof src, "koi_hook_param float u;\nkoi_hook_uniform float u;\n%s", fn);
  hp_error(ev, src, 2, 24, "'u' is already a koi_hook_param");
  snprintf(src, sizeof src, "koi_hook_param float hp_eval;\n%s", fn);
  hp_error(ev, src, 2, 7, "'hp_eval' is already a koi_hook_param");
}
