/* Runtime shader hooks (M29): hook points in a kernel and a fragment
 * shader, run with their default bodies and with hooks compiled from source
 * at run time (uniforms, a child hook, a texture slot), bound on the
 * context, per launch and per draw. The shaders keep to what GLSL ES 1.00
 * allows, so every backend runs every test. */
#include "koitest.h"
#include <math.h>
#include <string.h>

/* ------------------------------------------------------------- hook points */
/* A child hook point (no slots or children of its own). Its hooks'
 * uniforms share their parent's room, and must fit its own. */
__hook__ koi_hook_uniforms(16) float hk_pattern(float x) { return 0.0f; }

/* The kernel's hook point: room for uniforms, and a child. */
__hook__ koi_hook_uniforms(128) koi_hook_children(hk_pattern)
float hk_map(float x, int i) {
  return x + 1.0f;
}

/* A device function between the kernel and its hook point. */
static __device__ float hk_through(float x, int i) { return hk_map(x, i) * 2.0f; }

__compute__ koi_workgroup_size(64, 1, 1)
void hk_kernel(float *out, const float *in, int n) {
  int i = koi_global_id.x;
  if (i >= n) return;
  out[i] = hk_through(in[i], i);
}

/* The fragment shader's hook point: a texture slot and uniforms. */
__hook__ koi_hook_textures(detail) koi_hook_uniforms(32)
koi_f32_4 hk_surface(koi_f32_2 uv, koi_f32_4 base) {
  return base;
}

typedef struct {
  koi_f32_4 pos __position__;
  koi_f32_2 uv;
} HkVaryings;

__vertex__ HkVaryings hk_vs(float z) {
  int i = (int)koi_vertex_index;
  float x = i == 1 ? 2.0f : 0.0f, y = i == 2 ? 2.0f : 0.0f;
  HkVaryings o;
  o.pos = koi_f32_4_make(x * 2.0f - 1.0f, 1.0f - y * 2.0f, z, 1.0f);
  o.uv = koi_f32_2_make(x, y);
  return o;
}
__fragment__ koi_f32_4 hk_fs(HkVaryings in, koi_f32_4 color) { return hk_surface(in.uv, color); }

/* ------------------------------------------------------------- helpers */
#define HW 16
#define HH 16

static void hk_run(float *out, int n, koi_hook *const *hooks) {
  float in[64];
  for (int i = 0; i < n; ++i) in[i] = (float)i;
  koi_dptr(float) din, dout;
  OK(koi_malloc(&din, sizeof in));
  OK(koi_malloc(&dout, sizeof in));
  OK(koi_memcpy(din, in, sizeof in));
  if (hooks) OK(koi_launch_hooks(hk_kernel, koi_dim3_make(1, 1, 1), hooks, dout, din, n));
  else OK(koi_launch(hk_kernel, koi_dim3_make(1, 1, 1), dout, din, n));
  OK(koi_memcpy(out, dout, n * sizeof *out));
  OK(koi_free(din));
  OK(koi_free(dout));
}

static int hk_near(int a, int b) { return a - b <= 3 && b - a <= 3; }
static void hk_pixel(const unsigned char *img, int x, int y, int r, int g, int b, int a, int line) {
  const unsigned char *p = img + (y * HW + x) * 4;
  if (!hk_near(p[0], r) || !hk_near(p[1], g) || !hk_near(p[2], b) || !hk_near(p[3], a)) {
    char m[160];
    snprintf(m, sizeof m, "pixel (%d, %d) is (%d, %d, %d, %d), expected (%d, %d, %d, %d)", x, y, p[0], p[1], p[2], p[3],
             r, g, b, a);
    UNITY_TEST_FAIL(line, m);
  }
}
#define HPX(img, x, y, r, g, b, a) hk_pixel(img, x, y, r, g, b, a, __LINE__)

static void hk_draw(koi_texture *rt, koi_hook *const *hooks, koi_f32_4 color) {
  OK(koi_draw(hk_vs, hk_fs, koi_draw_config(.color = {{rt, .clear = 1}}, .vertex_count = 3, .hooks = hooks), (0.5f),
              (color)));
}

/* A hook using much of the language. It is Koi C, so the test runs it on the
 * host too (hk_lang_host, its uniforms static variables) for the expected
 * values. */
#define HK_LANG(...)                                                                                                   \
  static const char hk_lang_src[] = #__VA_ARGS__;                                                                      \
  __VA_ARGS__
#define hk_map hk_lang_host
HK_LANG(
koi_hook_uniform koi_f32_4x4 hm;
koi_hook_uniform koi_i32_2 hofs;
koi_hook_uniform unsigned hu;
static koi_f32_3 hk_bend(koi_f32_3 v, int k) {
  if (k > 2) {
    v.y = v.y * 2.0f;
  } else if (k == 1) {
    return koi_f32_3_splat(1.0f);
  }
  koi_f32_3 c = koi_cross(v, koi_f32_3_make(0.0f, 0.0f, 1.0f));
  return koi_add(v, koi_scale(c, 0.5f));
}
static int hk_sign(int v) { return v < 0 ? -1 : v > 0 ? 1 : 0; }
float hk_map(float x, int i) {
  koi_f32_4 v = koi_f32_4_make(x, (float)i, 1.0f, -2.0f);
  koi_f32_4 w = koi_mul(hm, v);
  koi_f32_4x4 t = koi_transpose(hm);
  w = koi_add(w, koi_mul(t, v));
  w.z += 0.25f;
  t.c[1].y = 3.0f;
  int j = i % 4;
  t.c[j] = koi_f32_4_splat(x);
  koi_f32_3 b = hk_bend(koi_xyz(w), j);
  koi_i32_2 q = koi_i32_2_make(i, -i);
  q = koi_add(q, hofs);
  int d = koi_dot(q, koi_i32_2_make(2, 1)) + hk_sign(q.y);
  unsigned u = hu + (unsigned)i;
  u = u / 3u + u % 5u;
  float acc = 0.0f;
  for (int k = 0; k < 8; k += 2) {
    if (k == 4) continue;
    if (k > 6) break;
    acc += (float)k * 0.5f;
  }
  for (int k = 3; k >= 0; k--) acc -= 0.125f;
  float s = sinf(x * 0.1f) + sqrtf(fabsf(x)) + fmodf(x, 3.0f) + floorf(x * 0.5f) + powf(2.0f, (float)j);
  float r = i > 10 && i < 20 ? acc : -acc;
  koi_f32_4 l = koi_lerp(v, w, 0.25f);
  koi_f32_2 sw = koi_swizzle2(l, 3, 0);
  l = koi_with_yw(l, sw);
  koi_f32_4 n = koi_normalize(koi_add(w, koi_f32_4_splat(1.0f)));
  float e = 0.0f;
  if (i > 30) {
    if (j == 2) return -1.0f;
    e = 0.5f;
  } else {
    e = (float)!(i > 3) + fmaxf(koi_length(koi_clamp(n, koi_f32_4_splat(-0.5f), koi_f32_4_splat(0.5f))), 0.1f);
  }
  return b.x + b.y + b.z + (float)d + (float)u + r + s + koi_dot(l, koi_f32_4_splat(1.0f)) + t.c[j].x + t.c[1].y + e;
}
)
#undef hk_map

/* ------------------------------------------------------------- tests */
/* The default bodies, with no hooks bound. */
void test_hooks_default(void) {
  float out[64];
  hk_run(out, 64, NULL);
  for (int i = 0; i < 64; ++i) CHECK(out[i] == (i + 1.0f) * 2.0f);
}

/* A hook with uniforms and a loop, bound on the context, then per launch;
 * unbinding restores the default. */
void test_hooks_kernel(void) {
  static const char src[] =
      "koi_hook_uniform float scale;\n"
      "koi_hook_uniform koi_f32_2 offset;\n"
      "static float twice(float v) { return v + v; }\n"
      "float hk_map(float x, int i) {\n"
      "  float s = 0.0f;\n"
      "  for (int k = 0; k < 3; k++) s += 1.0f;\n"
      "  if (i % 2 == 1) return twice(x) * scale + offset.y;\n"
      "  return x * scale + s + offset.x;\n"
      "}\n";
  koi_hook *h;
  koi_hook_error e;
  OK(koi_hook_create(hk_map, src, &h, &e));
  OK(koi_hook_set_f32(h, "scale", 3.0f));
  OK(koi_hook_set_f32_2(h, "offset", koi_f32_2_make(10.0f, 100.0f)));
  OK(koi_hook_prepare(h)); /* (before any launch reaching the point, nothing to build) */
  float out[64];
  hk_run(out, 64, NULL);
  OK(koi_hook_prepare(h)); /* hk_kernel's code with the hook, now */
  OK(koi_hook_bind(hk_map, h));
  hk_run(out, 64, NULL);
  for (int i = 0; i < 64; ++i) {
    float m = i % 2 ? 2.0f * i * 3.0f + 100.0f : i * 3.0f + 3.0f + 10.0f;
    if (out[i] != m * 2.0f) {
      char msg[96];
      snprintf(msg, sizeof msg, "out[%d] is %g, expected %g", i, out[i], m * 2.0f);
      TEST_FAIL_MESSAGE(msg);
    }
  }
  /* uniforms change without a new variant */
  OK(koi_hook_set_f32(h, "scale", 1.0f));
  hk_run(out, 64, NULL);
  CHECK(out[2] == (2.0f + 3.0f + 10.0f) * 2.0f);
  OK(koi_hook_bind(hk_map, NULL));
  hk_run(out, 64, NULL);
  CHECK(out[2] == 6.0f);
  /* per launch */
  koi_hook *const hooks[] = {h, NULL};
  hk_run(out, 64, hooks);
  CHECK(out[2] == (2.0f + 3.0f + 10.0f) * 2.0f);
  hk_run(out, 64, NULL);
  CHECK(out[2] == 6.0f);
  koi_hook_destroy(h);
}

/* Hooks whose source is the default body give the default's results. */
void test_hooks_default_source(void) {
  koi_hook *h, *c;
  OK(koi_hook_create(hk_map, "float hk_map(float x, int i) {\n  return x + 1.0f;\n}", &h, NULL));
  OK(koi_hook_create(hk_pattern, "float hk_pattern(float x) { return 0.0f; }", &c, NULL));
  OK(koi_hook_set_child(h, "hk_pattern", c));
  koi_hook *const hooks[] = {h, NULL};
  float a[64], b[64];
  hk_run(a, 64, NULL);
  hk_run(b, 64, hooks);
  CHECK(!memcmp(a, b, sizeof a));
  if (koi_context_get_backend(NULL) != KOI_BACKEND_CPU) {
    koi_hook *s;
    OK(koi_hook_create(hk_surface, "koi_f32_4 hk_surface(koi_f32_2 uv, koi_f32_4 base) {\n  return base;\n}", &s, NULL));
    koi_texture *rt;
    OK(koi_texture_create(koi_texture_desc(.width = HW, .height = HH), &rt));
    unsigned char x[HW * HH * 4], y[HW * HH * 4];
    koi_f32_4 color = koi_f32_4_make(0.25f, 0.5f, 0.75f, 1.0f);
    hk_draw(rt, NULL, color);
    OK(koi_texture_read(rt, 0, 0, x, 0));
    koi_hook *const sh[] = {s, NULL};
    hk_draw(rt, sh, color);
    OK(koi_texture_read(rt, 0, 0, y, 0));
    CHECK(!memcmp(x, y, sizeof x));
    koi_texture_destroy(rt);
    koi_hook_destroy(s);
  }
  koi_hook_destroy(h);
  koi_hook_destroy(c);
}

/* A child hook, compiled for the child hook point, with its own uniforms. */
void test_hooks_child(void) {
  koi_hook *h, *c;
  OK(koi_hook_create(hk_map, "float hk_map(float x, int i) { return x + hk_pattern(x); }", &h, NULL));
  OK(koi_hook_create(hk_pattern, "koi_hook_uniform float k; float hk_pattern(float x) { return x * k; }", &c, NULL));
  OK(koi_hook_set_f32(c, "k", 5.0f));
  float out[64];
  koi_hook *const hooks[] = {h, NULL};
  hk_run(out, 64, hooks); /* the child's default: 0 */
  CHECK(out[3] == 6.0f);
  OK(koi_hook_set_child(h, "hk_pattern", c));
  hk_run(out, 64, hooks);
  CHECK(out[3] == (3.0f + 15.0f) * 2.0f);
  OK(koi_hook_set_child(h, "hk_pattern", NULL));
  hk_run(out, 64, hooks);
  CHECK(out[3] == 6.0f);
  koi_hook_destroy(h);
  koi_hook_destroy(c);
}

/* Much of the language, against the same code on the host. */
void test_hooks_language(void) {
  koi_hook *h;
  koi_hook_error e;
  if (koi_hook_create(hk_map, hk_lang_src, &h, &e) != KOI_SUCCESS) {
    char m[320];
    snprintf(m, sizeof m, "%d:%d: %s", e.line, e.column, e.message);
    TEST_FAIL_MESSAGE(m);
  }
  koi_f32_4x4 m;
  for (int c = 0; c < 4; ++c) m.c[c] = koi_f32_4_make(c + 0.5f, c - 1.0f, 0.25f * c, c == 2 ? 2.0f : -1.0f);
  OK(koi_hook_set_f32_4x4(h, "hm", m));
  OK(koi_hook_set_uniform(h, "hofs", (const float[]){3.0f, -5.0f}, 2));
  OK(koi_hook_set_uniform(h, "hu", (const float[]){7.0f}, 1));
  hm = m, hofs = koi_i32_2_make(3, -5), hu = 7;
  koi_hook *const hooks[] = {h, NULL};
  float out[64];
  hk_run(out, 64, hooks);
  for (int i = 0; i < 64; ++i) {
    float want = hk_lang_host((float)i, i) * 2.0f;
    if (fabsf(out[i] - want) > 1e-3f * (1.0f + fabsf(want))) {
      char msg[96];
      snprintf(msg, sizeof msg, "out[%d] is %g, expected %g", i, out[i], want);
      TEST_FAIL_MESSAGE(msg);
    }
  }
  koi_hook_destroy(h);
}

/* Compile errors: their place and message. */
void test_hooks_errors(void) {
  koi_hook *h = NULL;
  koi_hook_error e;
  EXPECT(KOI_ERROR_INVALID_VALUE, koi_hook_create(hk_map, "float hk_map(float x, int i) {\n  return y;\n}\n", &h, &e));
  CHECK(h == NULL);
  CHECK(e.line == 2);
  CHECK(strstr(e.message, "'y'") != NULL);
  EXPECT(KOI_ERROR_INVALID_VALUE,
         koi_hook_create(hk_map, "float hk_map(float x) { return x; }", &h, &e)); /* the wrong signature */
  EXPECT(KOI_ERROR_INVALID_VALUE, koi_hook_create(hk_surface, "koi_f32_4 hk_surface(koi_f32_2 uv, koi_f32_4 b) {"
                                                  " return koi_hook_sample(albedo, uv); }", &h, &e)); /* no such slot */
  CHECK(strstr(e.message, "albedo") != NULL);
  koi_hook_set_loop_cap(10);
  EXPECT(KOI_ERROR_INVALID_VALUE, koi_hook_create(hk_map, "float hk_map(float x, int i) { float s = x;"
                                                  " for (int k = 0; k < 11; k++) s += 1.0f; return s; }", &h, &e));
  koi_hook_set_loop_cap(0);
  OK(koi_hook_create(hk_map, "float hk_map(float x, int i) { float s = x;"
                             " for (int k = 0; k < 11; k++) s += 1.0f; return s; }", &h, &e));
  EXPECT(KOI_ERROR_INVALID_VALUE, koi_hook_set_f32(h, "nope", 1.0f));
  koi_hook_destroy(h);
}

/* A fragment shader's hook: uniforms and a texture slot, per draw and bound. */
void test_hooks_draw(void) {
  if (koi_context_get_backend(NULL) == KOI_BACKEND_CPU) TEST_IGNORE_MESSAGE("no draws on the CPU runtime");
  koi_texture *rt, *tex;
  OK(koi_texture_create(koi_texture_desc(.width = HW, .height = HH), &rt));
  OK(koi_texture_create(koi_texture_desc(.width = 1, .height = 1, .usage = KOI_TEXTURE_USAGE_SAMPLED), &tex));
  static const unsigned char texel[4] = {0, 0, 255, 255};
  OK(koi_texture_write(tex, 0, 0, texel, 0));
  koi_sampler smp;
  OK(koi_sampler_create(NULL, &smp));
  unsigned char img[HW * HH * 4];
  koi_f32_4 red = koi_f32_4_make(1.0f, 0.0f, 0.0f, 1.0f);
  hk_draw(rt, NULL, red); /* the default */
  OK(koi_texture_read(rt, 0, 0, img, 0));
  HPX(img, 4, 4, 255, 0, 0, 255);
  static const char src[] =
      "koi_hook_uniform koi_f32_4 tint;\n"
      "koi_f32_4 hk_surface(koi_f32_2 uv, koi_f32_4 base) {\n"
      "  koi_f32_4 d = koi_hook_sample(detail, uv);\n"
      "  return koi_add(koi_mul(base, tint), koi_with_xy(d, koi_f32_2_make(0.0f, 0.5f)));\n"
      "}\n";
  koi_hook *h;
  OK(koi_hook_create(hk_surface, src, &h, NULL));
  OK(koi_hook_set_f32_4(h, "tint", koi_f32_4_make(0.5f, 1.0f, 1.0f, 1.0f)));
  OK(koi_hook_prepare(h));
  koi_hook *const hooks[] = {h, NULL};
  hk_draw(rt, hooks, red); /* an empty slot: zero */
  OK(koi_texture_read(rt, 0, 0, img, 0));
  HPX(img, 4, 4, 128, 128, 0, 255);
  OK(koi_hook_set_texture(h, "detail", tex, smp));
  OK(koi_hook_bind(hk_surface, h));
  hk_draw(rt, NULL, red);
  OK(koi_texture_read(rt, 0, 0, img, 0));
  HPX(img, 4, 4, 128, 128, 255, 255);
  OK(koi_hook_bind(hk_surface, NULL));
  hk_draw(rt, NULL, red);
  OK(koi_texture_read(rt, 0, 0, img, 0));
  HPX(img, 4, 4, 255, 0, 0, 255);
  koi_hook_destroy(h);
  koi_sampler_destroy(smp);
  koi_texture_destroy(tex);
  koi_texture_destroy(rt);
}
