/* Runtime shader hooks (M29): hook points in a kernel and a fragment
 * shader, run with their default bodies and with hooks compiled from source
 * at run time (uniforms, a child hook, a texture slot, buffer slots), bound
 * on the context, per launch and per draw. The shaders keep to what GLSL ES 1.00
 * allows, so every backend runs every test. */
#define _POSIX_C_SOURCE 200809L /* setenv */
#include "koitest.h"
#include <math.h>
#include <stdlib.h>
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

/* Buffer slots: a kernel's hook point and a fragment shader's, whose
 * draws each pass the index of their parameters. */
__hook__ koi_hook_buffers(params, outs)
float hk_words(float x, int i) {
  return x;
}
__compute__ koi_workgroup_size(64, 1, 1)
void hk_words_kernel(float *out, int n) {
  int i = koi_global_id.x;
  if (i >= n) return;
  out[i] = hk_words((float)i, i);
}
__hook__ koi_hook_buffers(params, outs)
koi_f32_4 hk_paint(koi_f32_2 uv, koi_f32_4 base, int index) {
  return base;
}
__fragment__ koi_f32_4 hk_paint_fs(HkVaryings in, koi_f32_4 color, int index) {
  return hk_paint(in.uv, color, index);
}

/* Buffer slots in a vertex shader (read-only there), and a kernel that
 * reads a buffer its hook's slots may also point into. */
__hook__ koi_hook_buffers(vp) float hk_vlift(float z) { return z; }
static __device__ HkVaryings hk_tri(float z) {
  int i = (int)koi_vertex_index;
  float x = i == 1 ? 2.0f : 0.0f, y = i == 2 ? 2.0f : 0.0f;
  HkVaryings o;
  o.pos = koi_f32_4_make(x * 2.0f - 1.0f, 1.0f - y * 2.0f, z, 1.0f);
  o.uv = koi_f32_2_make(x, y);
  return o;
}
__vertex__ HkVaryings hk_vs_slot(float z) { return hk_tri(hk_vlift(z)); }
__vertex__ HkVaryings hk_vs_ptr(const float *zs) { return hk_tri(zs[0]); }
__compute__ koi_workgroup_size(64, 1, 1)
void hk_words_in(float *out, const float *in, int n) {
  int i = koi_global_id.x;
  if (i >= n) return;
  out[i] = hk_words(in[i], i);
}

/* A hook point with four buffer slots, in a kernel with five pointers: past
 * WebGPU's default 8 storage buffers per stage when all are distinct. */
__hook__ koi_hook_buffers(a, b, c, d) float hk_many(float x) { return x; }
__compute__ koi_workgroup_size(64, 1, 1)
void hk_many_kernel(float *o, const float *p0, const float *p1, const float *p2, const float *p3) {
  int i = koi_global_id.x;
  if (i >= 1) return;
  o[0] = hk_many(p0[0] + p1[0] + p2[0] + p3[0]);
}

/* A hook point whose name has "__" (MSL spells it "_Z"). */
__hook__ float hk__scaled(float x) { return x; }
__compute__ koi_workgroup_size(64, 1, 1)
void hk_scaled_kernel(float *out, int n) {
  int i = koi_global_id.x;
  if (i >= n) return;
  out[i] = hk__scaled((float)i);
}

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
/* A hook point named with "__" runs its hook on every backend. */
void test_hooks_reserved_name(void) {
  koi_hook *h;
  OK(koi_hook_create(hk__scaled, "float hk__scaled(float x) { return x * 3.0f; }\n", &h, NULL));
  koi_dptr(float) d;
  float out[8];
  OK(koi_malloc(&d, sizeof out));
  koi_hook *const hooks[] = {h, NULL};
  OK(koi_launch_hooks(hk_scaled_kernel, koi_dim3_make(1, 1, 1), hooks, d, 8));
  OK(koi_memcpy(out, d, sizeof out));
  for (int i = 0; i < 8; ++i) TEST_ASSERT_EQUAL_FLOAT(3.0f * (float)i, out[i]);
  OK(koi_free(d));
  koi_hook_destroy(h);
}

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

/* Buffer slots in a kernel: loads of each kind, stores, the length, and
 * what's past the end (no load reaches it, no store changes it). */
void test_hooks_buffers_kernel(void) {
  static const char src[] =
      "static void put(int i, float v) { koi_hook_store(outs, i, v); }\n"
      "float hk_words(float x, int i) {\n"
      "  float p = koi_hook_load(params, i % 4);\n"
      "  koi_f32_4 v = koi_hook_load_f32_4(params, 1);\n"
      "  int k = koi_hook_load_i32(params, 8);\n"
      "  unsigned u = koi_hook_load_u32(params, 9);\n"
      "  float past = koi_hook_load(params, 100) + koi_hook_load(params, -1);\n"
      "  put(i, x * p);\n"
      "  if (i == 0) {\n"
      "    koi_hook_store_i32(outs, 64, -7);\n"
      "    koi_hook_store_u32(outs, 65, 4000000000u);\n"
      "    koi_hook_store_f32_4(outs, 17, koi_f32_4_make(1.0f, 2.0f, 3.0f, 4.0f));\n"
      "    koi_hook_store(outs, 72, 9.0f);\n"
      "    koi_hook_store(outs, -1, 9.0f);\n"
      "  }\n"
      "  return p + v.w + (float)k + (float)(u / 1000000u) + past + (float)koi_hook_length(outs);\n"
      "}\n";
  int bk = koi_context_get_backend(NULL);
  koi_hook *h;
  koi_hook_error e;
  if (koi_hook_create(hk_words, src, &h, &e) != KOI_SUCCESS) {
    char m[320];
    snprintf(m, sizeof m, "%d:%d: %s", e.line, e.column, e.message);
    TEST_FAIL_MESSAGE(m);
  }
  uint32_t params[10], outs[73];
  float pf[8] = {1.0f, 2.0f, 3.0f, 4.0f, 10.0f, 20.0f, 30.0f, 40.0f};
  memcpy(params, pf, sizeof pf);
  params[8] = (uint32_t)-3;
  params[9] = 3000000000u;
  for (int i = 0; i < 73; ++i) outs[i] = 0x7fc00001u; /* (a NaN's bits: untouched words) */
  koi_dptr(void) dp, dq;
  koi_dptr(float) dout;
  OK(koi_malloc(&dp, sizeof params));
  OK(koi_malloc(&dq, sizeof outs));
  OK(koi_malloc(&dout, 64 * sizeof(float)));
  OK(koi_memcpy(dp, params, sizeof params));
  OK(koi_memcpy(dq, outs, sizeof outs));
  OK(koi_hook_set_buffer(h, "params", dp, sizeof params));
  OK(koi_hook_set_buffer(h, "outs", dq, 72 * 4)); /* (the last word past the end) */
  koi_hook *const hooks[] = {h, NULL};
  OK(koi_launch_hooks(hk_words_kernel, koi_dim3_make(1, 1, 1), hooks, dout, 64));
  float out[64];
  OK(koi_memcpy(out, dout, sizeof out));
  OK(koi_memcpy(outs, dq, sizeof outs));
  for (int i = 0; i < 64; ++i) {
    float want = pf[i % 4] + 40.0f - 3.0f + 3000.0f + 72.0f, o;
    memcpy(&o, &outs[i], 4);
    if (out[i] != want || (i < 17 || i > 20 ? o != (float)i * pf[i % 4] : 0)) {
      char m[128];
      snprintf(m, sizeof m, "%d: returned %g (expected %g), stored %g", i, out[i], want, o);
      TEST_FAIL_MESSAGE(m);
    }
  }
  float v[4];
  memcpy(v, &outs[68], 16); /* (koi_hook_store_f32_4's 17: words 68 to 71) */
  CHECK(v[0] == 1.0f && v[1] == 2.0f && v[2] == 3.0f && v[3] == 4.0f);
  CHECK((int32_t)outs[64] == -7);
  CHECK(outs[65] == 4000000000u);
  CHECK(outs[72] == 0x7fc00001u);
  /* an empty slot: length 0, loads 0, stores nothing */
  OK(koi_hook_set_buffer(h, "params", NULL, 0));
  OK(koi_launch_hooks(hk_words_kernel, koi_dim3_make(1, 1, 1), hooks, dout, 64));
  OK(koi_memcpy(out, dout, sizeof out));
  CHECK(out[5] == 72.0f);
  OK(koi_free(dp));
  OK(koi_free(dq));
  OK(koi_free(dout));
  koi_hook_destroy(h);
  (void)bk;
}

/* A slot reaches no more than its allocation holds from the pointer,
 * whatever the bytes given. */
void test_hooks_buffers_reach(void) {
  koi_hook *h;
  OK(koi_hook_create(hk_words, "float hk_words(float x, int i) { return (float)koi_hook_length(params); }", &h, NULL));
  koi_dptr(float) dp, dout;
  OK(koi_malloc(&dp, 64));
  OK(koi_malloc(&dout, 64 * sizeof(float)));
  OK(koi_hook_set_buffer(h, "params", dp + 4, 4096)); /* (12 words from there) */
  koi_hook *const hooks[] = {h, NULL};
  OK(koi_launch_hooks(hk_words_kernel, koi_dim3_make(1, 1, 1), hooks, dout, 64));
  float out[64];
  OK(koi_memcpy(out, dout, sizeof out));
  TEST_ASSERT_EQUAL_FLOAT(12.0f, out[0]);
  koi_hook_destroy(h);
  OK(koi_free(dp));
  OK(koi_free(dout));
}

/* One hook, many draws: each draw passes an index into a buffer of
 * parameters (here a color each), which uniforms (one set per hook)
 * can't give. Fragment shaders store, except on OpenGL ES. */
void test_hooks_buffers_draw(void) {
  int bk = koi_context_get_backend(NULL);
  if (bk == KOI_BACKEND_CPU) TEST_IGNORE_MESSAGE("no draws on the CPU runtime");
  int es = bk == KOI_BACKEND_GLES20 || bk == KOI_BACKEND_GLES30;
  koi_texture *rt;
  OK(koi_texture_create(koi_texture_desc(.width = HW, .height = HH), &rt));
  static const char src[] =
      "koi_f32_4 hk_paint(koi_f32_2 uv, koi_f32_4 base, int index) {\n"
      "  if (index >= (int)koi_hook_length(params) / 4) return base;\n"
      "  return koi_mul(base, koi_hook_load_f32_4(params, index));\n"
      "}\n";
  koi_hook *h;
  OK(koi_hook_create(hk_paint, src, &h, NULL));
  float colors[8] = {1.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.5f, 1.0f, 1.0f};
  koi_dptr(void) dp;
  OK(koi_malloc(&dp, sizeof colors));
  OK(koi_memcpy(dp, colors, sizeof colors));
  OK(koi_hook_set_buffer(h, "params", dp, sizeof colors));
  koi_hook *const hooks[] = {h, NULL};
  unsigned char img[HW * HH * 4];
  koi_f32_4 white = koi_f32_4_make(1.0f, 1.0f, 1.0f, 1.0f);
  for (int index = 0; index < 3; ++index) {
    OK(koi_draw(hk_vs, hk_paint_fs, koi_draw_config(.color = {{rt, .clear = 1}}, .vertex_count = 3, .hooks = hooks),
                (0.5f), (white, index)));
    OK(koi_texture_read(rt, 0, 0, img, 0));
    if (index == 0) HPX(img, 4, 4, 255, 0, 0, 255);
    if (index == 1) HPX(img, 4, 4, 0, 128, 255, 255);
    if (index == 2) HPX(img, 4, 4, 255, 255, 255, 255); /* (past the parameters: base) */
  }
  /* a fragment shader's stores: the pixels' count, each its own word */
  static const char store[] =
      "koi_f32_4 hk_paint(koi_f32_2 uv, koi_f32_4 base, int index) {\n"
      "  int x = (int)(uv.x * 16.0f), y = (int)(uv.y * 16.0f);\n"
      "  koi_hook_store_u32(outs, y * 16 + x, 1u + (unsigned)index);\n"
      "  return base;\n"
      "}\n";
  koi_hook *s;
  OK(koi_hook_create(hk_paint, store, &s, NULL));
  koi_dptr(uint32_t) dq;
  uint32_t words[HW * HH];
  memset(words, 0, sizeof words);
  OK(koi_malloc(&dq, sizeof words));
  OK(koi_memcpy(dq, words, sizeof words));
  OK(koi_hook_set_buffer(s, "outs", dq, sizeof words));
  koi_hook *const sh[] = {s, NULL};
  koi_result r = koi_draw(hk_vs, hk_paint_fs, koi_draw_config(.color = {{rt, .clear = 1}}, .vertex_count = 3, .hooks = sh),
                          (0.5f), (white, 4));
  if (es) EXPECT(KOI_ERROR_UNSUPPORTED, r);
  else {
    OK(r);
    OK(koi_memcpy(words, dq, sizeof words));
    for (int i = 0; i < HW * HH; ++i)
      if (words[i] != 5u) {
        char m[64];
        snprintf(m, sizeof m, "word %d is %u", i, words[i]);
        TEST_FAIL_MESSAGE(m);
      }
  }
  OK(koi_free(dq));
  OK(koi_free(dp));
  koi_hook_destroy(s);
  koi_hook_destroy(h);
  koi_texture_destroy(rt);
}

/* Slots sharing memory: with a kernel's float arguments (their words
 * bitcast), and in one pass of draws, where WebGPU binds no buffer both
 * read-only and writable: a slot whose hook doesn't store is read-only. */
void test_hooks_buffers_shared(void) {
  koi_hook *h;
  OK(koi_hook_create(hk_words, "float hk_words(float x, int i) {\n  if (i == 0) koi_hook_store(outs, 40, x + "
                     "koi_hook_load(params, 3));\n  return x + koi_hook_load(params, i);\n}\n", &h, NULL));
  float v[64];
  for (int i = 0; i < 64; ++i) v[i] = (float)i;
  koi_dptr(float) dp, dout;
  OK(koi_malloc(&dp, sizeof v));
  OK(koi_malloc(&dout, sizeof v));
  OK(koi_memcpy(dp, v, sizeof v));
  OK(koi_memset(dout, 0, sizeof v));
  OK(koi_hook_set_buffer(h, "params", dp, sizeof v));  /* (as the kernel's const float *in) */
  OK(koi_hook_set_buffer(h, "outs", dout, sizeof v)); /* (as its float *out) */
  koi_hook *const hooks[] = {h, NULL};
  OK(koi_launch_hooks(hk_words_in, koi_dim3_make(1, 1, 1), hooks, dout, dp, 32));
  float out[64];
  OK(koi_memcpy(out, dout, sizeof out));
  for (int i = 0; i < 32; ++i) TEST_ASSERT_EQUAL_FLOAT(2.0f * (float)i, out[i]);
  TEST_ASSERT_EQUAL_FLOAT(3.0f, out[40]);
  koi_hook_destroy(h);
  int bk = koi_context_get_backend(NULL);
  if (bk == KOI_BACKEND_CPU) {
    OK(koi_free(dp));
    OK(koi_free(dout));
    return;
  }
  koi_texture *rt;
  OK(koi_texture_create(koi_texture_desc(.width = HW, .height = HH), &rt));
  unsigned char img[HW * HH * 4];
  koi_f32_4 white = koi_f32_4_make(1.0f, 1.0f, 1.0f, 1.0f);
  /* a slot read in one draw, the same memory a const pointer in the next */
  koi_hook *p;
  OK(koi_hook_create(hk_paint, "koi_f32_4 hk_paint(koi_f32_2 uv, koi_f32_4 base, int index) {\n  return koi_mul(base, "
                     "koi_hook_load_f32_4(params, index));\n}\n", &p, NULL));
  float half[4] = {0.5f, 0.5f, 0.5f, 1.0f};
  OK(koi_memcpy(dp, half, sizeof half));
  OK(koi_hook_set_buffer(p, "params", dp, sizeof half));
  koi_hook *const ph[] = {p, NULL};
  OK(koi_draw(hk_vs, hk_paint_fs, koi_draw_config(.color = {{rt, .clear = 1}}, .vertex_count = 3, .hooks = ph), (0.5f),
              (white, 0)));
  OK(koi_draw(hk_vs_ptr, hk_fs, koi_draw_config(.color = {{rt}}, .vertex_count = 3, .scissor = {0, 0, 2, 2}), (dp),
              (white)));
  OK(koi_texture_read(rt, 0, 0, img, 0));
  HPX(img, 4, 4, 128, 128, 128, 255);
  HPX(img, 1, 1, 255, 255, 255, 255);
  koi_hook_destroy(p);
  /* slots in both stages of one draw, empty: no hooks, then a fragment hook that stores */
  OK(koi_draw(hk_vs_slot, hk_paint_fs, koi_draw_config(.color = {{rt, .clear = 1}}, .vertex_count = 3), (0.5f),
              (white, 0)));
  OK(koi_texture_read(rt, 0, 0, img, 0));
  HPX(img, 4, 4, 255, 255, 255, 255);
  int es = bk == KOI_BACKEND_GLES20 || bk == KOI_BACKEND_GLES30;
  if (!es) {
    koi_hook *s;
    OK(koi_hook_create(hk_paint, "koi_f32_4 hk_paint(koi_f32_2 uv, koi_f32_4 base, int index) {\n  koi_hook_store(outs, "
                       "0, 1.0f);\n  return base;\n}\n", &s, NULL));
    koi_hook *const sh[] = {s, NULL};
    OK(koi_draw(hk_vs_slot, hk_paint_fs, koi_draw_config(.color = {{rt, .clear = 1}}, .vertex_count = 3, .hooks = sh),
                (0.5f), (white, 0)));
    OK(koi_texture_read(rt, 0, 0, img, 0));
    HPX(img, 4, 4, 255, 255, 255, 255);
    koi_hook_destroy(s);
  }
  koi_texture_destroy(rt);
  OK(koi_free(dp));
  OK(koi_free(dout));
}

/* Buffer slots count against WebGPU's storage buffers per stage (a context
 * of its own, at the default 8): empty ones share one binding; bound to
 * distinct allocations each is one, and the error says how many are slots'. */
void test_hooks_buffers_limits(void) {
#if defined(__EMSCRIPTEN__) || !defined(KOI_WEBGPU)
  TEST_IGNORE_MESSAGE("WebGPU's limit, natively (it makes a context of its own)");
#else
  if (!koitest_webgpu()) TEST_IGNORE_MESSAGE("WebGPU's limit");
  koi_context *shared = koi_get_context(), *c;
  char *old = getenv("KOI_MAX_STORAGE_BUFFERS") ? strdup(getenv("KOI_MAX_STORAGE_BUFFERS")) : NULL;
  setenv("KOI_MAX_STORAGE_BUFFERS", "8", 1);
  koi_result ir = koi_init((const koi_backend[]){KOI_BACKEND_WEBGPU, KOI_BACKEND_NONE}, &c);
  if (old) setenv("KOI_MAX_STORAGE_BUFFERS", old, 1);
  else unsetenv("KOI_MAX_STORAGE_BUFFERS");
  free(old);
  OK(ir);
  koi_set_context(c);
  koi_dptr(float) m[9];
  for (int i = 0; i < 9; ++i) {
    OK(koi_malloc(&m[i], 16));
    OK(koi_memset(m[i], 0, 16));
  }
  OK(koi_launch(hk_many_kernel, koi_dim3_make(1, 1, 1), m[0], m[1], m[2], m[3], m[4])); /* (empty slots: 6 bindings) */
  koi_hook *h;
  OK(koi_hook_create(hk_many, "float hk_many(float x) { return x + koi_hook_load(a, 0) + koi_hook_load(b, 0) + "
                     "koi_hook_load(c, 0) + koi_hook_load(d, 0); }", &h, NULL));
  const char *names[4] = {"a", "b", "c", "d"};
  for (int i = 0; i < 4; ++i) OK(koi_hook_set_buffer(h, names[i], m[5 + i], 16));
  koi_hook *const hooks[] = {h, NULL};
  EXPECT(KOI_ERROR_LIMIT_EXCEEDED, koi_launch_hooks(hk_many_kernel, koi_dim3_make(1, 1, 1), hooks, m[0], m[1], m[2], m[3],
                                                    m[4]));
  TEST_ASSERT_NOT_NULL_MESSAGE(strstr(koi_get_error_string(), "uses 9 distinct buffers (4 of them only hook buffer "
                                      "slots'"), koi_get_error_string());
  OK(koi_hook_set_buffer(h, "d", m[1], 16)); /* (sharing p0's allocation: 8) */
  OK(koi_launch_hooks(hk_many_kernel, koi_dim3_make(1, 1, 1), hooks, m[0], m[1], m[2], m[3], m[4]));
  koi_hook_destroy(h);
  for (int i = 0; i < 9; ++i) OK(koi_free(m[i]));
  koi_set_context(shared);
  koi_context_destroy(c);
#endif
}

/* Buffer slots' errors: their names, alignment, and where stores may be. */
void test_hooks_buffers_errors(void) {
  koi_hook *h = NULL;
  koi_hook_error e;
  EXPECT(KOI_ERROR_INVALID_VALUE, koi_hook_create(hk_words, "static float f(int i) { koi_hook_store(outs, i, 1.0f); "
                                                  "return 0.0f; } float hk_words(float x, int i) { return f(i); }", &h, &e));
  CHECK(strstr(e.message, "void helper") != NULL);
  EXPECT(KOI_ERROR_INVALID_VALUE, koi_hook_create(hk_words, "float hk_words(float x, int i) { return koi_hook_load(x, i); "
                                                  "}", &h, &e));
  CHECK(strstr(e.message, "buffer slot") != NULL);
  EXPECT(KOI_ERROR_INVALID_VALUE, koi_hook_create(hk_map, "float hk_map(float x, int i) { return koi_hook_load(params, "
                                                  "i); }", &h, &e)); /* hk_map has no buffer slots */
  OK(koi_hook_create(hk_words, "float hk_words(float x, int i) { return x; }", &h, &e));
  koi_dptr(char) p;
  OK(koi_malloc(&p, 64));
  EXPECT(KOI_ERROR_INVALID_VALUE, koi_hook_set_buffer(h, "nope", p, 16));
  EXPECT(KOI_ERROR_INVALID_VALUE, koi_hook_set_buffer(h, "params", p, 6));
  EXPECT(KOI_ERROR_INVALID_VALUE, koi_hook_set_buffer(h, "params", p + 2, 16));
  koi_dptr(float) dout;
  OK(koi_malloc(&dout, 64 * sizeof(float)));
  OK(koi_hook_set_buffer(h, "params", p, 64));
  OK(koi_free(p));
  /* bound to memory that's gone (and not reused since): the launch fails, the hook reaches nothing */
  koi_hook *const hooks[] = {h, NULL};
  EXPECT(KOI_ERROR_INVALID_VALUE, koi_launch_hooks(hk_words_kernel, koi_dim3_make(1, 1, 1), hooks, dout, 64));
  CHECK(strstr(koi_get_error_string(), "isn't memory of this context") != NULL);
  OK(koi_hook_set_buffer(h, "params", NULL, 0));
  OK(koi_launch_hooks(hk_words_kernel, koi_dim3_make(1, 1, 1), hooks, dout, 64));
  OK(koi_free(dout));
  koi_hook_destroy(h);
}
