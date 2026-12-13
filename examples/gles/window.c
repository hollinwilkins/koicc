/* An OpenGL ES 2.0 window on Linux: the program opens an X11 window,
 * makes an EGL context current on it, and hands it to Koi (koigles20_init).
 * Each frame a kernel (on the CPU) moves a triangle's vertices and
 * koigles20_draw draws them into the window, framebuffer 0.
 *
 *   window                 a window, until it is closed
 *   window --frames 120    120 frames, then exit
 *   window --headless      no window: a 256x256 pbuffer surface, checked
 *                          and saved as window.ppm (what CI runs)
 *
 * Xlib and EGL are loaded with dlopen and declared below, so building it
 * needs neither's headers (koicc window.c -o window). Without $DISPLAY it
 * runs headless. */
#include <koi.h>
#include <dlfcn.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define W 256
#define H 256

/* ---------------------------------------------------------------- shaders */
typedef struct {
  koi_f32_2 pos;
  koi_f32_4 color;
} Vertex;

typedef struct {
  koi_f32_4 pos __position__;
  koi_f32_4 color;
} Varyings;

__vertex__ Varyings vs(__vertex__ const Vertex *v) {
  Varyings o;
  o.pos = koi_f32_4_make(v->pos.x, v->pos.y, 0.0f, 1.0f);
  o.color = v->color;
  return o;
}
__fragment__ koi_f32_4 fs(Varyings in, float glow) {
  return koi_f32_4_make(in.color.x * glow, in.color.y * glow, in.color.z * glow, 1.0f);
}

/* A triangle around the center, turned by angle: on the CPU, as kernels
 * are on OpenGL ES 2.0 contexts. */
__compute__ koi_workgroup_size(4, 1, 1) void spin(Vertex *v, float angle) {
  unsigned i = koi_global_id.x;
  if (i >= 3u) return;
  float a = angle + (float)i * 2.0943951f;
  v[i].pos = koi_f32_2_make(0.8f * sinf(a), 0.8f * cosf(a));
}

/* ------------------------------------------------- EGL and Xlib, by hand */
enum {
  EGL_NONE = 0x3038, EGL_SURFACE_TYPE = 0x3033, EGL_WINDOW_BIT = 0x0004, EGL_PBUFFER_BIT = 0x0001,
  EGL_RENDERABLE_TYPE = 0x3040, EGL_OPENGL_ES2_BIT = 0x0004, EGL_RED_SIZE = 0x3024, EGL_GREEN_SIZE = 0x3023,
  EGL_BLUE_SIZE = 0x3022, EGL_WIDTH = 0x3057, EGL_HEIGHT = 0x3056, EGL_CONTEXT_CLIENT_VERSION = 0x3098,
  EGL_OPENGL_ES_API = 0x30A0, GL_RGBA = 0x1908, GL_UNSIGNED_BYTE = 0x1401
};
static struct {
  void *(*GetDisplay)(void *);
  unsigned (*Initialize)(void *, int32_t *, int32_t *);
  unsigned (*BindAPI)(unsigned);
  unsigned (*ChooseConfig)(void *, const int32_t *, void **, int32_t, int32_t *);
  void *(*CreateContext)(void *, void *, void *, const int32_t *);
  void *(*CreateWindowSurface)(void *, void *, unsigned long, const int32_t *);
  void *(*CreatePbufferSurface)(void *, void *, const int32_t *);
  unsigned (*MakeCurrent)(void *, void *, void *, void *);
  unsigned (*SwapBuffers)(void *, void *);
  unsigned (*DestroySurface)(void *, void *);
  unsigned (*DestroyContext)(void *, void *);
  unsigned (*Terminate)(void *);
  void *(*GetProcAddress)(const char *);
} egl;
typedef struct { /* XEvent: its type, then padding (24 longs) */
  int type;
  long pad[24];
} XEvent;
enum { ClientMessage = 33, ExposureMask = 1L << 15, StructureNotifyMask = 1L << 17 };
static struct {
  void *(*OpenDisplay)(const char *);
  unsigned long (*DefaultRootWindow)(void *);
  unsigned long (*CreateSimpleWindow)(void *, unsigned long, int, int, unsigned, unsigned, unsigned, unsigned long,
                                      unsigned long);
  int (*StoreName)(void *, unsigned long, const char *);
  int (*SelectInput)(void *, unsigned long, long);
  int (*MapWindow)(void *, unsigned long);
  unsigned long (*InternAtom)(void *, const char *, int);
  int (*SetWMProtocols)(void *, unsigned long, unsigned long *, int);
  int (*Pending)(void *);
  int (*NextEvent)(void *, XEvent *);
  int (*DestroyWindow)(void *, unsigned long);
  int (*CloseDisplay)(void *);
} x;

static void *sym(void *lib, const char *name) {
  void *p = lib ? dlsym(lib, name) : NULL;
  if (!p) {
    fprintf(stderr, "window: %s is missing\n", name);
    exit(1);
  }
  return p;
}
#define LOAD(table, lib, prefix, name) (*(void **)&table.name = sym(lib, prefix #name))

#define CHECK(call)                                                                                     \
  do {                                                                                                  \
    koi_result r_ = (call);                                                                             \
    if (r_ != KOI_SUCCESS) {                                                                            \
      fprintf(stderr, "%s:%d: %s: %s\n", __FILE__, __LINE__, koi_result_name(r_), koi_get_error_string()); \
      exit(1);                                                                                          \
    }                                                                                                   \
  } while (0)

int main(int argc, char **argv) {
  const char *display = getenv("DISPLAY");
  int frames = -1, headless = !display || !*display;
  for (int i = 1; i < argc; ++i) {
    if (!strcmp(argv[i], "--frames") && i + 1 < argc) frames = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--headless")) headless = 1;
  }
  if (headless && frames < 0) frames = 1;
  if (headless) unsetenv("DISPLAY"); /* (else EGL's default display may be X11's) */

  void *libegl = dlopen("libEGL.so.1", RTLD_NOW);
  LOAD(egl, libegl, "egl", GetDisplay), LOAD(egl, libegl, "egl", Initialize), LOAD(egl, libegl, "egl", BindAPI);
  LOAD(egl, libegl, "egl", ChooseConfig), LOAD(egl, libegl, "egl", CreateContext);
  LOAD(egl, libegl, "egl", CreateWindowSurface), LOAD(egl, libegl, "egl", CreatePbufferSurface);
  LOAD(egl, libegl, "egl", MakeCurrent), LOAD(egl, libegl, "egl", SwapBuffers), LOAD(egl, libegl, "egl", DestroySurface);
  LOAD(egl, libegl, "egl", DestroyContext), LOAD(egl, libegl, "egl", Terminate), LOAD(egl, libegl, "egl", GetProcAddress);

  /* The window (or a pbuffer), and an OpenGL ES 2.0 context on it. */
  void *xdpy = NULL;
  unsigned long win = 0, wm_delete = 0;
  if (!headless) {
    void *libx = dlopen("libX11.so.6", RTLD_NOW);
    LOAD(x, libx, "X", OpenDisplay), LOAD(x, libx, "X", DefaultRootWindow), LOAD(x, libx, "X", CreateSimpleWindow);
    LOAD(x, libx, "X", StoreName), LOAD(x, libx, "X", SelectInput), LOAD(x, libx, "X", MapWindow);
    LOAD(x, libx, "X", InternAtom), LOAD(x, libx, "X", SetWMProtocols), LOAD(x, libx, "X", Pending);
    LOAD(x, libx, "X", NextEvent), LOAD(x, libx, "X", DestroyWindow), LOAD(x, libx, "X", CloseDisplay);
    if (!(xdpy = x.OpenDisplay(NULL))) {
      fprintf(stderr, "window: can't open the X display\n");
      return 1;
    }
    win = x.CreateSimpleWindow(xdpy, x.DefaultRootWindow(xdpy), 0, 0, W, H, 0, 0, 0);
    x.StoreName(xdpy, win, "Koi: OpenGL ES 2.0");
    x.SelectInput(xdpy, win, ExposureMask | StructureNotifyMask);
    wm_delete = x.InternAtom(xdpy, "WM_DELETE_WINDOW", 0);
    x.SetWMProtocols(xdpy, win, &wm_delete, 1);
    x.MapWindow(xdpy, win);
  }
  void *dpy = egl.GetDisplay(xdpy); /* (EGL_DEFAULT_DISPLAY when headless) */
  int32_t major, minor;
  if (!dpy || !egl.Initialize(dpy, &major, &minor)) {
    fprintf(stderr, "window: no EGL display\n");
    return 1;
  }
  egl.BindAPI(EGL_OPENGL_ES_API);
  int32_t attrs[] = {EGL_SURFACE_TYPE, headless ? EGL_PBUFFER_BIT : EGL_WINDOW_BIT, EGL_RENDERABLE_TYPE,
                     EGL_OPENGL_ES2_BIT, EGL_RED_SIZE, 8, EGL_GREEN_SIZE, 8, EGL_BLUE_SIZE, 8, EGL_NONE};
  void *config = NULL;
  int32_t n = 0;
  if (!egl.ChooseConfig(dpy, attrs, &config, 1, &n) || n < 1) {
    fprintf(stderr, "window: no EGL config\n");
    return 1;
  }
  int32_t pb[] = {EGL_WIDTH, W, EGL_HEIGHT, H, EGL_NONE};
  void *surface = headless ? egl.CreatePbufferSurface(dpy, config, pb) : egl.CreateWindowSurface(dpy, config, win, NULL);
  int32_t ca[] = {EGL_CONTEXT_CLIENT_VERSION, 2, EGL_NONE};
  void *ctx = egl.CreateContext(dpy, config, NULL, ca);
  if (!surface || !ctx || !egl.MakeCurrent(dpy, surface, surface, ctx)) {
    fprintf(stderr, "window: can't make an EGL context current\n");
    return 1;
  }

  /* Koi on the program's context: kernels on the CPU, draws to the window. */
  koi_context *kc;
  CHECK(koigles20_init(&kc));
  Vertex host[3] = {{{0, 0}, {1, 0.25f, 0.25f, 1}}, {{0, 0}, {0.25f, 1, 0.25f, 1}}, {{0, 0}, {0.25f, 0.25f, 1, 1}}};
  koi_dptr(Vertex) verts;
  CHECK(koi_malloc(&verts, sizeof host));
  CHECK(koi_memcpy(verts, host, sizeof host));

  int running = 1;
  for (int f = 0; running && (frames < 0 || f < frames); ++f) {
    CHECK(koi_launch(spin, koi_dim3_make(1, 1, 1), verts, 0.02f * (float)f));
    CHECK(koigles20_draw(vs, fs,
                         koigles20_draw_config(.color = {{.clear = 1, .clear_color = {0, 0, 0, 1}}}, /* the window */
                                               .vertex_count = 3),
                         (verts), (0.75f + 0.25f * sinf(0.05f * (float)f))));
    if (headless) break;
    egl.SwapBuffers(dpy, surface);
    while (x.Pending(xdpy)) {
      XEvent e;
      x.NextEvent(xdpy, &e);
      if (e.type == ClientMessage /* data.l[0] */ && (unsigned long)e.pad[6] == wm_delete) running = 0;
    }
  }

  int status = 0;
  if (headless) { /* check the center pixel and save the image */
    void (*ReadPixels)(int, int, int, int, unsigned, unsigned, void *) =
        (void (*)(int, int, int, int, unsigned, unsigned, void *))egl.GetProcAddress("glReadPixels");
    static unsigned char px[W * H * 4];
    ReadPixels(0, 0, W, H, GL_RGBA, GL_UNSIGNED_BYTE, px);
    const unsigned char *c = px + ((H / 2) * W + W / 2) * 4, *corner = px;
    printf("center (%d, %d, %d), corner (%d, %d, %d)\n", c[0], c[1], c[2], corner[0], corner[1], corner[2]);
    status = c[0] + c[1] + c[2] > 100 && corner[0] + corner[1] + corner[2] == 0 ? 0 : 1; /* (cleared to black) */
    FILE *out = fopen("window.ppm", "wb");
    if (out) { /* rows from the top (GL's are from the bottom) */
      fprintf(out, "P6\n%d %d\n255\n", W, H);
      for (int y = H - 1; y >= 0; --y)
        for (int i = 0; i < W; ++i) fwrite(px + (y * W + i) * 4, 1, 3, out);
      fclose(out);
    }
    printf(status ? "window: the triangle is missing\n" : "window: ok\n");
  }

  CHECK(koi_free(verts));
  koi_context_destroy(kc);
  egl.MakeCurrent(dpy, NULL, NULL, NULL);
  egl.DestroySurface(dpy, surface);
  egl.DestroyContext(dpy, ctx);
  egl.Terminate(dpy);
  if (xdpy) {
    x.DestroyWindow(xdpy, win);
    x.CloseDisplay(xdpy);
  }
  return status;
}
