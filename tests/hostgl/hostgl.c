/* M30's host-context test: a program makes its own desktop OpenGL 3.3 core
 * context (Mesa's EGL, surfaceless, EGL_OPENGL_API), sets GL state and
 * draws with its own program, and Koi wraps the context through the
 * program's loader (koigles30_init(get_proc)) and draws into the program's
 * framebuffer between the program's own draws.
 *   - restore_state: every piece of state koigles20_draw_config lists is
 *     as the program left it, and Koi's triangle is in the framebuffer;
 *   - without it: the framebuffer binding is as it was, and vertex array
 *     0 and no buffers are bound;
 *   - the program's own draws work after Koi's, without GL errors;
 *   - the 2x16 packs (GLSL 3.30 has them with ARB_shading_language_packing,
 *     else the shader's own), with the extension and with it hidden.
 * Prints "hostgl: ok" and exits 0. */
#include <koi.h>
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ------------------------------------------------------------- Koi's shaders */
typedef struct {
  koi_f32_4 pos __position__;
  koi_f32_2 uv;
} HgOut;
__vertex__ HgOut hg_vs(void) {
  unsigned i = koi_vertex_index;
  float x = (float)((i << 1) & 2u), y = (float)(i & 2u);
  HgOut o;
  o.pos = koi_f32_4_make(x * 2.0f - 1.0f, 1.0f - y * 2.0f, 0.5f, 1.0f);
  o.uv = koi_f32_2_make(x, y);
  return o;
}
__fragment__ koi_f32_4 hg_fs(HgOut in, koi_texture2d t, koi_sampler s) { return koi_texture2d_sample(t, s, in.uv); }

/* The packs, the same code on the host (no ties: GLSL rounds them to even). */
typedef struct {
  unsigned v;
} HgWord;
__host__ __device__ static unsigned hg_packs(koi_float16x4 a, koi_unorm16x2 b, koi_snorm16x2 c, koi_f32_4 f) {
  koi_f32_4 h = koi_float16x4_unpack(a);
  koi_f32_2 un = koi_unorm16x2_unpack(b), sn = koi_snorm16x2_unpack(c), h2 = koi_float16x2_unpack((koi_float16x2){a.bits[1]});
  unsigned r = koi_unorm16x2_pack(koi_f32_2_make(f.x, f.y)).bits ^ koi_snorm16x2_pack(koi_f32_2_make(f.z, f.w)).bits * 3u;
  r += (unsigned)(h.x * 8.0f) + (unsigned)(h.w * 8.0f) * 256u + (unsigned)(h2.y * 4.0f) * 7u;
  return r + (unsigned)(un.y * 65535.0f + 0.5f) + (unsigned)((sn.x + 1.0f) * 1000.0f + 0.5f);
}
__fragment__ HgWord hg_packs_fs(koi_f32_4 pos, koi_float16x4 a, koi_unorm16x2 b, koi_snorm16x2 c, koi_f32_4 f) {
  HgWord w = {hg_packs(a, b, c, f)};
  return w;
}
__vertex__ koi_f32_4 hg_full_vs(void) {
  unsigned i = koi_vertex_index;
  return koi_f32_4_make(i == 1u ? 3.0f : -1.0f, i == 2u ? 3.0f : -1.0f, 0.0f, 1.0f);
}

/* ------------------------------------------------------------- EGL and GL */
#define EGL_NONE 0x3038
#define EGL_RENDERABLE_TYPE 0x3040
#define EGL_OPENGL_BIT 0x0008
#define EGL_OPENGL_API 0x30A2
#define EGL_PLATFORM_SURFACELESS_MESA 0x31DD
#define EGL_CONTEXT_MAJOR_VERSION 0x3098
#define EGL_CONTEXT_MINOR_VERSION 0x30FB
#define EGL_CONTEXT_OPENGL_PROFILE_MASK 0x30FD
#define EGL_CONTEXT_OPENGL_CORE_PROFILE_BIT 0x1

static void *(*egl_proc)(const char *);
/* (hide: glGetStringi doesn't list ARB_shading_language_packing) */
static int hide;
static const unsigned char *(*real_stringi)(unsigned, unsigned);
static const unsigned char *hidden_stringi(unsigned n, unsigned i) {
  const unsigned char *e = real_stringi(n, i);
  return e && !strcmp((const char *)e, "GL_ARB_shading_language_packing") ? (const unsigned char *)"GL_KOI_hidden" : e;
}
static void *hg_get_proc(const char *name) {
  if (hide && !strcmp(name, "glGetStringi")) {
    *(void **)&real_stringi = egl_proc(name);
    return (void *)hidden_stringi;
  }
  return egl_proc(name);
}

#define GLFNS(X)                                                                                                       \
  X(void, glGenTextures, (int, unsigned *))                                                                            \
  X(void, glBindTexture, (unsigned, unsigned))                                                                         \
  X(void, glTexImage2D, (unsigned, int, int, int, int, int, unsigned, unsigned, const void *))                         \
  X(void, glTexParameteri, (unsigned, unsigned, int))                                                                  \
  X(void, glGenFramebuffers, (int, unsigned *))                                                                        \
  X(void, glBindFramebuffer, (unsigned, unsigned))                                                                     \
  X(void, glFramebufferTexture2D, (unsigned, unsigned, unsigned, unsigned, int))                                      \
  X(unsigned, glCheckFramebufferStatus, (unsigned))                                                                    \
  X(void, glGenVertexArrays, (int, unsigned *))                                                                        \
  X(void, glBindVertexArray, (unsigned))                                                                               \
  X(void, glGenBuffers, (int, unsigned *))                                                                             \
  X(void, glBindBuffer, (unsigned, unsigned))                                                                          \
  X(unsigned, glCreateShader, (unsigned))                                                                              \
  X(void, glShaderSource, (unsigned, int, const char *const *, const int *))                                           \
  X(void, glCompileShader, (unsigned))                                                                                 \
  X(unsigned, glCreateProgram, (void))                                                                                 \
  X(void, glAttachShader, (unsigned, unsigned))                                                                        \
  X(void, glLinkProgram, (unsigned))                                                                                   \
  X(void, glGetProgramiv, (unsigned, unsigned, int *))                                                                 \
  X(void, glUseProgram, (unsigned))                                                                                    \
  X(void, glEnable, (unsigned))                                                                                        \
  X(void, glDisable, (unsigned))                                                                                       \
  X(void, glBlendFuncSeparate, (unsigned, unsigned, unsigned, unsigned))                                               \
  X(void, glBlendEquationSeparate, (unsigned, unsigned))                                                               \
  X(void, glViewport, (int, int, int, int))                                                                            \
  X(void, glScissor, (int, int, int, int))                                                                             \
  X(void, glClearColor, (float, float, float, float))                                                                  \
  X(void, glClear, (unsigned))                                                                                         \
  X(void, glDepthFunc, (unsigned))                                                                                     \
  X(void, glCullFace, (unsigned))                                                                                      \
  X(void, glFrontFace, (unsigned))                                                                                     \
  X(void, glColorMask, (unsigned char, unsigned char, unsigned char, unsigned char))                                  \
  X(void, glActiveTexture, (unsigned))                                                                                 \
  X(void, glStencilFuncSeparate, (unsigned, unsigned, int, unsigned))                                                  \
  X(void, glPixelStorei, (unsigned, int))                                                                              \
  X(void, glGetIntegerv, (unsigned, int *))                                                                            \
  X(void, glGetFloatv, (unsigned, float *))                                                                            \
  X(unsigned char, glIsEnabled, (unsigned))                                                                            \
  X(void, glReadPixels, (int, int, int, int, unsigned, unsigned, void *))                                              \
  X(void, glDrawArrays, (unsigned, int, int))                                                                          \
  X(void, glGenRenderbuffers, (int, unsigned *))                                                                      \
  X(void, glBindRenderbuffer, (unsigned, unsigned))                                                                    \
  X(void, glGenSamplers, (int, unsigned *))                                                                            \
  X(void, glBindSampler, (unsigned, unsigned))                                                                         \
  X(unsigned, glGetError, (void))
#define DECL(rt, n, a) static rt(*n) a;
GLFNS(DECL)
#undef DECL

#define FAIL(...) (fprintf(stderr, "hostgl: " __VA_ARGS__), fputc('\n', stderr), exit(1))
#define KOI_OK(x)                                                                                                      \
  do {                                                                                                                 \
    koi_result r_ = (x);                                                                                               \
    if (r_ != KOI_SUCCESS) FAIL("%s: %s", #x, koi_get_error_string());                                                 \
  } while (0)

/* The state restore_state puts back, as the program sees it. */
static const unsigned qi[] = {
    0x8B8D, 0x8CA6, 0x8CAA, 0x85B5, 0x8894, 0x84E0, 0x0CF5, 0x0BA2, 0x0C10, 0x80C9, 0x80C8, 0x80CB, 0x80CA, 0x8009,
    0x883D, 0x0C23, 0x0B74, 0x0B72, 0x0B46, 0x0B45, 0x0B91, 0x0B92, 0x0B97, 0x0B93, 0x0B94, 0x0B95, 0x0B96, 0x0B98,
    0x8800, 0x8CA3, 0x8CA4, 0x8801, 0x8802, 0x8803, 0x8CA5, 0x8069, 0x8919, 0x8895};
static const unsigned qf[] = {0x0B70, 0x8005, 0x0C22, 0x0B73};
static const unsigned qe[] = {0x0BE2, 0x0B44, 0x0B71, 0x0B90, 0x0C11};
typedef struct {
  int i[sizeof qi / sizeof *qi][4];
  float f[sizeof qf / sizeof *qf][4];
  int e[sizeof qe / sizeof *qe];
} State;
static void snapshot(State *s) {
  memset(s, 0, sizeof *s);
  for (unsigned k = 0; k < sizeof qi / sizeof *qi; ++k) glGetIntegerv(qi[k], s->i[k]);
  for (unsigned k = 0; k < sizeof qf / sizeof *qf; ++k) glGetFloatv(qf[k], s->f[k]);
  for (unsigned k = 0; k < sizeof qe / sizeof *qe; ++k) s->e[k] = glIsEnabled(qe[k]);
}
static void same(const State *a, const State *b) {
  for (unsigned k = 0; k < sizeof qi / sizeof *qi; ++k)
    if (memcmp(a->i[k], b->i[k], sizeof a->i[k]))
      FAIL("state 0x%x changed: %d %d %d %d, was %d %d %d %d", qi[k], b->i[k][0], b->i[k][1], b->i[k][2], b->i[k][3],
           a->i[k][0], a->i[k][1], a->i[k][2], a->i[k][3]);
  for (unsigned k = 0; k < sizeof qf / sizeof *qf; ++k)
    if (memcmp(a->f[k], b->f[k], sizeof a->f[k])) FAIL("state 0x%x changed", qf[k]);
  for (unsigned k = 0; k < sizeof qe / sizeof *qe; ++k)
    if (a->e[k] != b->e[k]) FAIL("enable 0x%x changed", qe[k]);
}

/* What koigles30_state_save keeps besides: units 0-3's 2D, cube, 2D
 * array and 3D bindings and samplers, the read framebuffer and
 * renderbuffer bindings and the pack alignment. */
typedef struct {
  int unit[4][5], rfb, rb, pack, active;
} Frame;
static void frame_snapshot(Frame *f) {
  static const unsigned tq[5] = {0x8069, 0x8514, 0x8C1D, 0x806A, 0x8919};
  memset(f, 0, sizeof *f);
  glGetIntegerv(0x84E0, &f->active);
  for (unsigned u = 0; u < 4; ++u) {
    glActiveTexture(0x84C0 + u);
    for (int i = 0; i < 5; ++i) glGetIntegerv(tq[i], &f->unit[u][i]);
  }
  glActiveTexture((unsigned)f->active);
  glGetIntegerv(0x8CAA, &f->rfb);
  glGetIntegerv(0x8CA7, &f->rb);
  glGetIntegerv(0x0D05, &f->pack);
}
static void frame_same(const Frame *a, const Frame *b) {
  for (unsigned u = 0; u < 4; ++u)
    for (int i = 0; i < 5; ++i)
      if (a->unit[u][i] != b->unit[u][i]) FAIL("unit %u's binding %d is %d, was %d", u, i, b->unit[u][i], a->unit[u][i]);
  if (a->rfb != b->rfb || a->rb != b->rb || a->pack != b->pack || a->active != b->active)
    FAIL("read framebuffer %d, renderbuffer %d, pack alignment %d, active texture 0x%x; were %d, %d, %d, 0x%x", b->rfb,
         b->rb, b->pack, b->active, a->rfb, a->rb, a->pack, a->active);
}

/* A draw through the packs into a texture of Koi's, against the host. */
static void packs(const char *how) {
  koi_texture *t;
  KOI_OK(koi_texture_create(koi_texture_desc(.format = KOI_FORMAT_R32_UINT, .width = 1, .height = 1), &t));
  koi_float16x4 a = koi_float16x4_pack(koi_f32_4_make(1.5f, -2.0f, 0.375f, 12.25f));
  koi_unorm16x2 b = koi_unorm16x2_pack(koi_f32_2_make(0.1f, 0.7f));
  koi_snorm16x2 c = koi_snorm16x2_pack(koi_f32_2_make(-0.3f, 0.9f));
  koi_f32_4 f = koi_f32_4_make(0.25f, 0.81f, -0.42f, 0.66f);
  KOI_OK(koi_draw(hg_full_vs, hg_packs_fs, koi_draw_config(.color = {{t}}, .vertex_count = 3), (), (a, b, c, f)));
  unsigned got = 0, want = hg_packs(a, b, c, f);
  KOI_OK(koi_texture_read(t, 0, 0, &got, 0));
  if (got != want) FAIL("the packs (%s) give 0x%x, expected 0x%x", how, got, want);
  koi_texture_destroy(t);
}

static unsigned shader(unsigned type, const char *src) {
  unsigned s = glCreateShader(type);
  glShaderSource(s, 1, &src, NULL);
  glCompileShader(s);
  return s;
}

int main(void) {
  /* the program's context: desktop OpenGL 3.3 core */
  void *lib = dlopen("libEGL.so.1", RTLD_NOW);
  if (!lib) FAIL("no libEGL.so.1");
  *(void **)&egl_proc = dlsym(lib, "eglGetProcAddress");
  void *(*get_display)(unsigned, void *, const intptr_t *);
  unsigned (*initialize)(void *, int *, int *), (*bind_api)(unsigned);
  unsigned (*choose)(void *, const int *, void **, int, int *);
  void *(*create)(void *, void *, void *, const int *);
  unsigned (*make_current)(void *, void *, void *, void *);
  *(void **)&get_display = egl_proc("eglGetPlatformDisplay");
  *(void **)&initialize = egl_proc("eglInitialize");
  *(void **)&bind_api = egl_proc("eglBindAPI");
  *(void **)&choose = egl_proc("eglChooseConfig");
  *(void **)&create = egl_proc("eglCreateContext");
  *(void **)&make_current = egl_proc("eglMakeCurrent");
  if (!get_display || !initialize || !bind_api || !choose || !create || !make_current) FAIL("EGL 1.5 is missing");
  void *dpy = get_display(EGL_PLATFORM_SURFACELESS_MESA, NULL, NULL);
  int maj, min, n = 0;
  if (!dpy || !initialize(dpy, &maj, &min)) FAIL("no surfaceless EGL display (Mesa)");
  if (!bind_api(EGL_OPENGL_API)) FAIL("no desktop OpenGL");
  const int cattr[] = {0x3033 /* EGL_SURFACE_TYPE */, 0x1 /* PBUFFER */, EGL_RENDERABLE_TYPE, EGL_OPENGL_BIT, EGL_NONE};
  void *cfg = NULL;
  if (!choose(dpy, cattr, &cfg, 1, &n) || n < 1) FAIL("no OpenGL config");
  const int xattr[] = {EGL_CONTEXT_MAJOR_VERSION, 3, EGL_CONTEXT_MINOR_VERSION, 3, EGL_CONTEXT_OPENGL_PROFILE_MASK,
                       EGL_CONTEXT_OPENGL_CORE_PROFILE_BIT, EGL_NONE};
  void *ctx = create(dpy, cfg, NULL, xattr);
  if (!ctx || !make_current(dpy, NULL, NULL, ctx)) FAIL("no OpenGL 3.3 core context");
#define LOAD(rt, n, a)                                                                                                 \
  if (!(*(void **)&n = egl_proc(#n))) FAIL("no " #n);
  GLFNS(LOAD)
#undef LOAD

  /* the program's objects and state */
  enum { W = 32 };
  unsigned tex, fb, vao, buf, other;
  glGenTextures(1, &tex);
  glBindTexture(0x0DE1, tex);
  glTexImage2D(0x0DE1, 0, 0x8058 /* RGBA8 */, W, W, 0, 0x1908, 0x1401, NULL);
  glGenFramebuffers(1, &fb);
  glBindFramebuffer(0x8D40, fb);
  glFramebufferTexture2D(0x8D40, 0x8CE0, 0x0DE1, tex, 0);
  if (glCheckFramebufferStatus(0x8D40) != 0x8CD5) FAIL("the program's framebuffer is incomplete");
  glClearColor(0, 0, 1, 1);
  glClear(0x4000);
  glGenTextures(1, &other);
  glActiveTexture(0x84C0); /* unit 0: a texture of the program's, which Koi's draw uses too */
  glBindTexture(0x0DE1, other);
  glGenVertexArrays(1, &vao);
  glBindVertexArray(vao);
  glGenBuffers(1, &buf);
  glBindBuffer(0x8892, buf);
  unsigned prog = glCreateProgram();
  glAttachShader(prog, shader(0x8B31, "#version 330 core\nvoid main() { gl_Position = vec4(0.0, 0.0, 0.0, 1.0); }\n"));
  glAttachShader(prog, shader(0x8B30, "#version 330 core\nout vec4 o;\nvoid main() { o = vec4(1.0); }\n"));
  glLinkProgram(prog);
  int linked = 0;
  glGetProgramiv(prog, 0x8B82, &linked);
  if (!linked) FAIL("the program's shaders don't link");
  glUseProgram(prog);
  glEnable(0x0BE2);
  glBlendFuncSeparate(0x0302, 0x0303, 1, 0x0303);
  glBlendEquationSeparate(0x800A, 0x8006);
  glViewport(1, 2, 20, 21);
  glEnable(0x0C11);
  glScissor(3, 4, 5, 6);
  glClearColor(0.25f, 0.5f, 0.75f, 1.0f);
  glDepthFunc(0x0206);
  glEnable(0x0B44);
  glCullFace(0x0404);
  glFrontFace(0x0900);
  glColorMask(1, 0, 1, 1);
  glStencilFuncSeparate(0x0404, 0x0203, 7, 0x3f);
  glPixelStorei(0x0CF5, 2);
  glActiveTexture(0x84C3);

  /* Koi on the program's context */
  koi_context *kc = NULL;
  KOI_OK(koigles30_init(hg_get_proc, &kc));
  koi_set_context(kc);
  if (koi_context_get_backend(kc) != KOI_BACKEND_GLES30) FAIL("not an OpenGL ES 3.0 context");
  koi_texture *green;
  KOI_OK(koi_texture_create(koi_texture_desc(.width = 1, .height = 1), &green));
  const unsigned char g[4] = {0, 255, 0, 255};
  KOI_OK(koi_texture_write(green, 0, 0, g, 0));
  koi_sampler smp;
  KOI_OK(koi_sampler_create(NULL, &smp));

  State before, after;
  glActiveTexture(0x84C3);
  snapshot(&before);
  KOI_OK(koigles30_draw(hg_vs, hg_fs,
                        koigles30_draw_config(.framebuffer = fb, .viewport = {0, 0, W, W, 0, 0}, .vertex_count = 3,
                                              .restore_state = 1),
                        (), (green, smp)));
  snapshot(&after);
  same(&before, &after);
  unsigned char px[4];
  glReadPixels(W / 2, W / 2, 1, 1, 0x1908, 0x1401, px);
  if (px[0] != 0 || px[1] != 255 || px[2] != 0) FAIL("Koi's pixel is %u %u %u, expected green", px[0], px[1], px[2]);

  /* without restore_state: the framebuffer binding stays; vertex array 0,
   * no buffers */
  glBindFramebuffer(0x8D40, 0);
  KOI_OK(koigles30_draw(hg_vs, hg_fs,
                        koigles30_draw_config(.framebuffer = fb, .viewport = {0, 0, W, W, 0, 0}, .vertex_count = 3),
                        (), (green, smp)));
  int v[4];
  glGetIntegerv(0x8CA6, v);
  if (v[0] != 0) FAIL("the framebuffer binding is %d, expected 0", v[0]);
  glGetIntegerv(0x85B5, v);
  if (v[0] != 0) FAIL("vertex array %d is bound, expected 0", v[0]);
  glGetIntegerv(0x8894, v);
  if (v[0] != 0) FAIL("array buffer %d is bound, expected 0", v[0]);

  /* the program draws on after Koi */
  glBindFramebuffer(0x8D40, fb);
  glBindVertexArray(vao);
  glUseProgram(prog);
  glDrawArrays(0, 0, 1);
  unsigned e = glGetError();
  if (e) FAIL("GL error 0x%x after Koi's draws", e);

  /* a frame of generic draws, uploads and reads between
   * koigles30_state_save and koigles30_state_restore: all as the program
   * left it */
  {
    unsigned t2[4], rb, smp2, rfb;
    glGenTextures(4, t2);
    for (unsigned u = 0; u < 4; ++u) {
      glActiveTexture(0x84C0 + u);
      glBindTexture(0x0DE1, t2[u]);
    }
    glGenSamplers(1, &smp2);
    glBindSampler(1, smp2);
    glGenRenderbuffers(1, &rb);
    glBindRenderbuffer(0x8D41, rb);
    glGenFramebuffers(1, &rfb);
    glBindFramebuffer(0x8CA8 /* READ_FRAMEBUFFER */, rfb);
    glPixelStorei(0x0D05, 8);
    glActiveTexture(0x84C2);
    State before2, after2;
    Frame fbefore, fafter;
    snapshot(&before2);
    frame_snapshot(&fbefore);
    koigles30_state st;
    KOI_OK(koigles30_state_save(&st));
    koi_texture *dst, *src2;
    KOI_OK(koi_texture_create(koi_texture_desc(.width = W, .height = W, .usage = KOI_TEXTURE_USAGE_RENDER_TARGET), &dst));
    KOI_OK(koi_texture_create(koi_texture_desc(.width = 1, .height = 1), &src2));
    KOI_OK(koi_texture_write(src2, 0, 0, g, 0));
    for (int i = 0; i < 3; ++i)
      KOI_OK(koi_draw(hg_vs, hg_fs, koi_draw_config(.color = {{dst, .clear = i == 0}}, .vertex_count = 3), (),
                      (i == 1 ? src2 : green, smp)));
    static unsigned char back[W * W * 4];
    KOI_OK(koi_texture_read(dst, 0, 0, back, 0));
    if (back[1] != 255) FAIL("the frame's draws gave %u %u %u, expected green", back[0], back[1], back[2]);
    koi_dptr(unsigned char) buf2;
    KOI_OK(koi_malloc(&buf2, sizeof back));
    KOI_OK(koi_memcpy(buf2, back, sizeof back));
    KOI_OK(koi_memcpy(back, buf2, sizeof back));
    KOI_OK(koi_free(buf2));
    KOI_OK(koigles30_state_restore(&st));
    snapshot(&after2);
    frame_snapshot(&fafter);
    same(&before2, &after2);
    frame_same(&fbefore, &fafter);
    e = glGetError();
    if (e) FAIL("GL error 0x%x after the frame", e);
    koi_texture_destroy(src2);
    koi_texture_destroy(dst);
    koigles30_state junk;
    memset(&junk, 0, sizeof junk);
    if (koigles30_state_restore(&junk) != KOI_ERROR_INVALID_VALUE) FAIL("a state never kept was restored");
  }

  packs("ARB_shading_language_packing");
  koi_sampler_destroy(smp);
  koi_texture_destroy(green);
  koi_context_destroy(kc);
  /* again, on a context that doesn't list the extension: the shader's own */
  hide = 1;
  KOI_OK(koigles30_init(hg_get_proc, &kc));
  koi_set_context(kc);
  packs("the shader's own");
  koi_context_destroy(kc);
  printf("hostgl: ok (%s)\n", koi_backend_name(KOI_BACKEND_GLES30));
  return 0;
}
