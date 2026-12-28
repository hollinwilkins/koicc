/* example: Koi's scenes (scenes.c) in a GLFW window, on any backend, or
 * drawn headless into PNGs.
 *
 *   example <scene>                 show a scene in a window
 *   example --headless <scene>... | all
 *                                   draw scenes without a window
 *   example --list                  the scenes
 *
 * Options:
 *   --backend metal|webgpu|vulkan|gl
 *                     windowed: the backend that shows it (default:
 *                     KOI_BACKEND's, else Metal on macOS, Vulkan elsewhere).
 *                     Headless, koi_init chooses (KOI_BACKEND picks one).
 *   --frames N        stop after N frames (windowed default 0: when the
 *                     window closes; headless default 1)
 *   --out DIR         after the last frame, write each scene's frame as
 *                     DIR/<scene>.png (windowed: as it was shown)
 *   --sequence        headless, with --out: every frame, as
 *                     DIR/<scene>-<frame>.png
 *   --size N          headless: the frame's size, N x N (default 512)
 *   --fps N           headless: frames per second of scene time (default 60)
 *
 * Scenes animate with t, the time in seconds: the clock when windowed,
 * frame / fps when headless, so headless images are the same every run.
 *
 * Windowed, frames are drawn straight into the window's images
 * (present.c), on a render thread while the main thread waits for the
 * window's events, so it keeps drawing while it is live resized. */
#include <koi.h>

#include "present.h"
#include "scenes.h"

#define GLFW_INCLUDE_NONE
#include <GLFW/glfw3.h>

#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define WINDOW_SIZE 512
#define MAX_SCENES 16

typedef struct options {
  int headless, sequence, size;
  long frames;
  double fps;
  const char *out;
  example_present_kind kind;
} options;

/* ---- PNG: RGBA8, its image data in stored (uncompressed) deflate blocks */

static uint32_t crc_table[256];

static uint32_t crc(uint32_t c, const unsigned char *p, size_t n) {
  if (crc_table[1] == 0)
    for (uint32_t i = 0; i < 256; i++) {
      uint32_t k = i;
      for (int b = 0; b < 8; b++) k = k & 1 ? 0xedb88320u ^ (k >> 1) : k >> 1;
      crc_table[i] = k;
    }
  c = ~c;
  for (size_t i = 0; i < n; i++) c = crc_table[(c ^ p[i]) & 0xff] ^ (c >> 8);
  return ~c;
}

static void put32(unsigned char *p, uint32_t v) {
  p[0] = (unsigned char)(v >> 24), p[1] = (unsigned char)(v >> 16), p[2] = (unsigned char)(v >> 8);
  p[3] = (unsigned char)v;
}

static void chunk(FILE *f, const char *type, const unsigned char *data, size_t n) {
  unsigned char b[8];
  put32(b, (uint32_t)n);
  memcpy(b + 4, type, 4);
  fwrite(b, 1, 8, f);
  if (n) fwrite(data, 1, n, f);
  uint32_t c = crc(crc(0, b + 4, 4), data, n);
  put32(b, c);
  fwrite(b, 1, 4, f);
}

static int write_png(const char *path, const unsigned char *rgba, int width, int height) {
  /* the rows, each after its filter byte (0: none) */
  size_t row = (size_t)width * 4u + 1u, raw_n = row * (size_t)height;
  size_t blocks = (raw_n + 65534u) / 65535u, z_n = 2u + raw_n + blocks * 5u + 4u;
  unsigned char *raw = malloc(raw_n), *z = malloc(z_n);
  FILE *f = fopen(path, "wb");
  int ok = raw != NULL && z != NULL && f != NULL;
  if (ok) {
    for (int y = 0; y < height; y++) {
      raw[(size_t)y * row] = 0;
      memcpy(raw + (size_t)y * row + 1u, rgba + (size_t)y * (size_t)width * 4u, (size_t)width * 4u);
    }
    size_t at = 0;
    z[at++] = 0x78, z[at++] = 0x01;
    uint32_t a = 1, b = 0; /* adler32 */
    for (size_t i = 0; i < raw_n; i += 65535u) {
      size_t n = raw_n - i < 65535u ? raw_n - i : 65535u;
      z[at++] = i + n == raw_n ? 1 : 0;
      z[at++] = (unsigned char)n, z[at++] = (unsigned char)(n >> 8);
      z[at++] = (unsigned char)~n, z[at++] = (unsigned char)(~n >> 8);
      memcpy(z + at, raw + i, n);
      at += n;
      for (size_t k = 0; k < n; k++) a = (a + raw[i + k]) % 65521u, b = (b + a) % 65521u;
    }
    put32(z + at, (b << 16) | a);
    at += 4;
    static const unsigned char signature[8] = {137, 'P', 'N', 'G', '\r', '\n', 26, '\n'};
    unsigned char ihdr[13] = {0};
    put32(ihdr, (uint32_t)width);
    put32(ihdr + 4, (uint32_t)height);
    ihdr[8] = 8, ihdr[9] = 6; /* 8 bits, RGBA */
    fwrite(signature, 1, 8, f);
    chunk(f, "IHDR", ihdr, sizeof ihdr);
    chunk(f, "IDAT", z, at);
    chunk(f, "IEND", NULL, 0);
  }
  if (f != NULL && fclose(f) != 0) ok = 0;
  free(raw);
  free(z);
  if (!ok) fprintf(stderr, "example: writing %s failed\n", path);
  return ok;
}

/* ---- the scenes' frames */

typedef struct frame {
  const example_scene *scene;
  float t;
} frame;

static koi_result draw_frame(koi_texture *target, int width, int height, void *user) {
  frame *f = (frame *)user;
  return f->scene->draw(target, width, height, f->t);
}

static void usage(void) {
  fprintf(stderr, "usage: example [--backend metal|webgpu|vulkan|gl] [--frames N] [--out DIR] <scene>\n"
                  "       example --headless [--frames N] [--out DIR [--sequence]] [--size N] [--fps N] <scene>... | all\n"
                  "       example --list\n");
}

static void list_scenes(void) {
  for (int i = 0; i < example_scenes_n; i++) printf("  %-10s %s\n", example_scenes[i].name, example_scenes[i].description);
}

/* Headless: each scene into a texture of Koi's, read back for --out. */
static int run_headless(const options *o, const example_scene **scenes, int scenes_n) {
  koi_context *ctx = NULL;
  if (koi_init(NULL, &ctx) != KOI_SUCCESS) {
    fprintf(stderr, "example: koi_init: %s\n", koi_get_error_string());
    return 1;
  }
  printf("example: %s, headless, %dx%d\n", koi_backend_name(koi_context_get_backend(ctx)), o->size, o->size);
  koi_texture *target = NULL;
  unsigned char *pixels = malloc((size_t)o->size * (size_t)o->size * 4u);
  int status = pixels == NULL;
  if (!status && koi_texture_create(koi_texture_desc(.width = (uint32_t)o->size, .height = (uint32_t)o->size), &target) !=
                     KOI_SUCCESS) {
    fprintf(stderr, "example: %s\n", koi_get_error_string());
    status = 1;
  }
  for (int s = 0; s < scenes_n && status == 0; s++) {
    const example_scene *scene = scenes[s];
    koi_result r = scene->init();
    for (long i = 0; r == KOI_SUCCESS && i < o->frames; i++) {
      if (scene->prepare) r = scene->prepare(o->size, o->size);
      frame f = {scene, (float)((double)i / o->fps)};
      if (r == KOI_SUCCESS) r = draw_frame(target, o->size, o->size, &f);
      int last = i + 1 == o->frames;
      if (r != KOI_SUCCESS || o->out == NULL || (!last && !o->sequence)) continue;
      r = koi_texture_read(target, 0, 0, pixels, 0);
      char path[1024];
      if (o->sequence) snprintf(path, sizeof path, "%s/%s-%03ld.png", o->out, scene->name, i);
      else snprintf(path, sizeof path, "%s/%s.png", o->out, scene->name);
      if (r == KOI_SUCCESS && !write_png(path, pixels, o->size, o->size)) status = 1;
      else if (r == KOI_SUCCESS && (!o->sequence || last)) printf("example: wrote %s\n", path);
    }
    if (r != KOI_SUCCESS) {
      fprintf(stderr, "example: %s: %s: %s\n", scene->name, koi_result_name(r), koi_get_error_string());
      status = 1;
    }
    scene->release();
  }
  if (target) koi_texture_destroy(target);
  free(pixels);
  koi_context_destroy(ctx);
  return status;
}

/* ---- the window */

typedef struct window_run {
  const options *o;
  const example_scene *scene;
  GLFWwindow *window;
  example_present *present;
  int status;
} window_run;

static void glfw_error(int code, const char *description) {
  fprintf(stderr, "example: GLFW error %d: %s\n", code, description);
}

static void glfw_framebuffer(GLFWwindow *window, int width, int height) {
  example_present_resize((example_present *)glfwGetWindowUserPointer(window), width, height);
}

/* The render thread's frames, until the window closes (or --frames). */
static int window_frames(window_run *w) {
  const options *o = w->o;
  unsigned char *shot = NULL;
  int shot_done = 0, shot_w = 0, shot_h = 0;
  koi_result r = w->scene->init();
  for (long i = 0; r == KOI_SUCCESS && !glfwWindowShouldClose(w->window) && (o->frames == 0 || i < o->frames); i++) {
    int width, height;
    example_present_size(w->present, &width, &height);
    if (width < 16 || height < 16) { /* (minimized: nothing to draw) */
      const struct timespec wait = {0, 16 * 1000 * 1000};
      nanosleep(&wait, NULL);
      i--;
      continue;
    }
    if (w->scene->prepare) r = w->scene->prepare(width, height);
    if (r != KOI_SUCCESS) break;
    /* (--out: the last frame, read back as it is shown) */
    if (o->out != NULL && o->frames > 0 && i + 1 == o->frames) {
      shot = malloc((size_t)width * (size_t)height * 4u);
      shot_w = width, shot_h = height;
      if (shot != NULL) example_present_capture(w->present, shot, width, height, &shot_done);
    }
    frame f = {w->scene, (float)glfwGetTime()};
    r = example_present_frame(w->present, draw_frame, &f);
  }
  if (r != KOI_SUCCESS) fprintf(stderr, "example: %s: %s: %s\n", w->scene->name, koi_result_name(r), koi_get_error_string());
  w->scene->release();
  int ok = r == KOI_SUCCESS;
  if (ok && shot_done) {
    char path[1024];
    snprintf(path, sizeof path, "%s/%s.png", o->out, w->scene->name);
    ok = write_png(path, shot, shot_w, shot_h);
    if (ok) printf("example: wrote %s\n", path);
  }
  free(shot);
  return ok;
}

static void *window_render(void *arg) {
  window_run *w = (window_run *)arg;
  w->status = 1;
  if (example_present_attach(w->present) == KOI_SUCCESS) {
    printf("example: %s, windowed\n", koi_backend_name(koi_context_get_backend(NULL)));
    w->status = window_frames(w) ? 0 : 1;
    example_present_detach(w->present);
  } else {
    fprintf(stderr, "example: starting %s failed (%s)\n", example_present_name(example_present_kind_of(w->present)),
            koi_get_error_string());
  }
  glfwSetWindowShouldClose(w->window, GLFW_TRUE);
  glfwPostEmptyEvent();
  return NULL;
}

/* A scene in a window: the main thread waits for its events; a render
 * thread draws. */
static int run_window(const options *o, const example_scene *scene) {
  glfwSetErrorCallback(glfw_error);
  if (!glfwInit()) {
    fprintf(stderr, "example: no window system (try --headless)\n");
    return 1;
  }
  example_present_hints(o->kind);
  char title[128];
  snprintf(title, sizeof title, "Koi: %s", scene->name);
  window_run w = {.o = o, .scene = scene, .status = 1};
  w.window = glfwCreateWindow(WINDOW_SIZE, WINDOW_SIZE, title, NULL, NULL);
  if (w.window == NULL || example_present_create(&w.present, w.window, o->kind) != KOI_SUCCESS) {
    fprintf(stderr, "example: showing Koi in a window failed (%s)\n", koi_get_error_string());
    glfwTerminate();
    return 1;
  }
  glfwSetWindowUserPointer(w.window, w.present);
  glfwSetFramebufferSizeCallback(w.window, glfw_framebuffer);
  pthread_t thread;
  if (pthread_create(&thread, NULL, window_render, &w) != 0) return 1;
  while (!glfwWindowShouldClose(w.window)) glfwWaitEvents();
  pthread_join(thread, NULL);
  example_present_destroy(w.present);
  glfwDestroyWindow(w.window);
  glfwTerminate();
  return w.status;
}

int main(int argc, char **argv) {
  options o = {.frames = -1, .size = 512, .fps = 60.0};
  const example_scene *scenes[MAX_SCENES];
  int scenes_n = 0;
  for (int i = 1; i < argc; i++) {
    if (strcmp(argv[i], "--list") == 0) {
      list_scenes();
      return 0;
    } else if (strcmp(argv[i], "--headless") == 0) {
      o.headless = 1;
    } else if (strcmp(argv[i], "--sequence") == 0) {
      o.sequence = 1;
    } else if (strcmp(argv[i], "--frames") == 0 && i + 1 < argc) {
      o.frames = strtol(argv[++i], NULL, 10);
    } else if (strcmp(argv[i], "--out") == 0 && i + 1 < argc) {
      o.out = argv[++i];
    } else if (strcmp(argv[i], "--size") == 0 && i + 1 < argc) {
      o.size = (int)strtol(argv[++i], NULL, 10);
      if (o.size < 16 || o.size > 8192) return usage(), 2;
    } else if (strcmp(argv[i], "--fps") == 0 && i + 1 < argc) {
      o.fps = strtod(argv[++i], NULL);
      if (!(o.fps > 0.0)) return usage(), 2;
    } else if (strcmp(argv[i], "--backend") == 0 && i + 1 < argc) {
      o.kind = example_present_parse(argv[++i]);
      if (o.kind == EXAMPLE_PRESENT_INVALID) return usage(), 2;
    } else if (strcmp(argv[i], "all") == 0) {
      for (int s = 0; s < example_scenes_n && scenes_n < MAX_SCENES; s++) scenes[scenes_n++] = &example_scenes[s];
    } else if (argv[i][0] != '-' && scenes_n < MAX_SCENES) {
      scenes[scenes_n] = example_find_scene(argv[i]);
      if (scenes[scenes_n] == NULL) {
        fprintf(stderr, "example: no scene named %s; the scenes are:\n", argv[i]);
        list_scenes();
        return 2;
      }
      scenes_n++;
    } else {
      return usage(), 2;
    }
  }
  if (scenes_n == 0 || (!o.headless && scenes_n != 1)) {
    if (scenes_n > 1) fprintf(stderr, "example: a window shows one scene; draw several with --headless\n");
    return usage(), 2;
  }
  if (o.frames < 0) o.frames = o.headless ? 1 : 0;
  if (o.headless && o.frames == 0) o.frames = 1;
  return o.headless ? run_headless(&o, scenes, scenes_n) : run_window(&o, scenes[0]);
}
