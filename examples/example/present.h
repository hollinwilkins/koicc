/* example_present: Koi's draws shown in a GLFW window, on any of these
 * backends:
 *
 *   metal   Koi's Metal: drawn straight into the window's CAMetalLayer,
 *           in a command buffer of the program's (koim_set_command_buffer)
 *   webgpu  Koi's WebGPU: on a device the program makes (koiw_context_create),
 *           drawn straight into a surface on the window
 *   vulkan  Koi's Vulkan (Linux; macOS through MoltenVK): on a device the
 *           program makes (koiv_context_create2), drawn straight into a
 *           swapchain image, in a command buffer of the program's
 *           (koiv_set_command_buffer)
 *   gl      Koi's OpenGL ES 3.0 on the window's own GL context
 *           (koigles30_init with GLFW's loader; desktop GL 3.3): drawn into
 *           a texture, blitted into the window's framebuffer, swapped
 *
 * The window's images are wrapped as koi_textures (koi_texture_from_koiw,
 * _koiv, _koim) for the frame, so the scene draws with the generic API.
 *
 * Made on the main thread, after example_present_hints and the window.
 * Frames are drawn and shown on one other thread, between
 * example_present_attach and example_present_detach: a render thread, so
 * the window keeps drawing while the main thread is held in a live resize.
 *
 *     example_present_kind kind = example_present_parse("vulkan");
 *     example_present_hints(kind);
 *     GLFWwindow *window = glfwCreateWindow(...);
 *     example_present *p;
 *     example_present_create(&p, window, kind);                     main thread
 *     glfwSetFramebufferSizeCallback(...example_present_resize...)
 *     ... render thread:
 *     example_present_attach(p);                                   Koi's context current
 *     each frame: example_present_frame(p, draw, user);
 *     example_present_detach(p);
 */
#ifndef EXAMPLE_PRESENT_H
#define EXAMPLE_PRESENT_H

#include <koi.h>

typedef struct GLFWwindow GLFWwindow;
typedef struct example_present example_present;

typedef enum example_present_kind {
  /* KOI_BACKEND's (metal, webgpu, vulkan, gl), else Metal on macOS, Vulkan
   * elsewhere */
  EXAMPLE_PRESENT_AUTO = 0,
  EXAMPLE_PRESENT_METAL = 1,
  EXAMPLE_PRESENT_WEBGPU = 2,
  EXAMPLE_PRESENT_VULKAN = 3,
  EXAMPLE_PRESENT_GL = 4,
  EXAMPLE_PRESENT_INVALID = -1,
} example_present_kind;

/* A name's kind (NULL: auto; gles30 is gl); EXAMPLE_PRESENT_INVALID: not one. */
example_present_kind example_present_parse(const char *name);
const char *example_present_name(example_present_kind kind);
/* GLFW's window hints for kind, before glfwCreateWindow: a GL context for
 * gl, none otherwise; resizable. */
void example_present_hints(example_present_kind kind);

koi_result example_present_create(example_present **out, GLFWwindow *window, example_present_kind kind);
/* (after example_present_detach) */
void example_present_destroy(example_present *present);
example_present_kind example_present_kind_of(const example_present *present);

/* On the thread that draws: Koi's context (made there for gl) current; and
 * gone, its last frame shown. */
koi_result example_present_attach(example_present *present);
void example_present_detach(example_present *present);

/* The window's framebuffer size in pixels, from its framebuffer size
 * callback (the main thread). */
void example_present_resize(example_present *present, int width, int height);
/* The size the next frame is shown at. */
void example_present_size(example_present *present, int *width, int *height);

/* Draws a frame into the window's next image and shows it (vsynced):
 * draw(target, width, height, user) draws into target, the window's image
 * as a koi_texture, while Koi records into the frame's commands. Nothing
 * shown (a window minimized, a surface lost): KOI_SUCCESS, tried again next
 * frame. */
typedef koi_result (*example_present_draw)(koi_texture *target, int width, int height, void *user);
koi_result example_present_frame(example_present *present, example_present_draw draw, void *user);
/* The next frame read back as it is shown: width by height RGBA bytes, top
 * row first, into rgba if it is that size; *done set when it is. */
void example_present_capture(example_present *present, unsigned char *rgba, int width, int height, int *done);

#endif
