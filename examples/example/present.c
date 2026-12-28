/* example_present (present.h): Metal through present_metal.m's layer;
 * WebGPU through a surface on the window, on a device the program makes
 * here (with what Koi uses) and hands to Koi; Vulkan the same way, through a
 * swapchain (on macOS, MoltenVK's, on the same layer); GL through the
 * window's own context. */
#include "present.h"

#define GLFW_INCLUDE_NONE
#include <GLFW/glfw3.h>
#if defined(KOI_WEBGPU) && defined(__linux__)
#  define GLFW_EXPOSE_NATIVE_X11
#  define GLFW_EXPOSE_NATIVE_WAYLAND
#  include <GLFW/glfw3native.h>
#endif
#ifdef KOI_VULKAN
#  include <dlfcn.h>
#  ifdef __APPLE__
#    include <vulkan/vulkan_metal.h>
#  endif
#endif

#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>

#ifdef __APPLE__
void *example_present__metal_layer(GLFWwindow *window, void *device);
void example_present__metal_scale(void *layer, double scale);
int example_present__metal_frame(void *layer, void *queue, int width, int height, double scale,
                                 int (*encode)(void *command_buffer, void *texture, void *user), void *user,
                                 unsigned char *capture);
#endif

#ifdef KOI_VULKAN
/* What's loaded of Vulkan (instance functions, through the loader's
 * vkGetInstanceProcAddr). */
#define EXAMPLE_VK_FNS(X)                                                                                        \
  X(vkDestroyInstance) X(vkEnumeratePhysicalDevices) X(vkGetPhysicalDeviceProperties)                            \
  X(vkGetPhysicalDeviceQueueFamilyProperties) X(vkCreateDevice) X(vkDestroyDevice) X(vkGetDeviceQueue)           \
  X(vkDeviceWaitIdle) X(vkDestroySurfaceKHR) X(vkGetPhysicalDeviceSurfaceSupportKHR)                             \
  X(vkGetPhysicalDeviceSurfaceCapabilitiesKHR) X(vkGetPhysicalDeviceSurfaceFormatsKHR) X(vkCreateSwapchainKHR)   \
  X(vkDestroySwapchainKHR) X(vkGetSwapchainImagesKHR) X(vkAcquireNextImageKHR) X(vkQueuePresentKHR)              \
  X(vkCreateImageView) X(vkDestroyImageView) X(vkCreateCommandPool) X(vkDestroyCommandPool)                      \
  X(vkAllocateCommandBuffers) X(vkResetCommandBuffer) X(vkBeginCommandBuffer) X(vkEndCommandBuffer)              \
  X(vkCmdPipelineBarrier) X(vkCmdCopyImageToBuffer) X(vkCreateSemaphore) X(vkDestroySemaphore) X(vkCreateFence)  \
  X(vkDestroyFence) X(vkWaitForFences) X(vkResetFences)
#define EXAMPLE_VK_FRAMES 2u
#define EXAMPLE_VK_IMAGES 8u
typedef struct example_vk {
  void *library;
  PFN_vkGetInstanceProcAddr vkGetInstanceProcAddr;
#define EXAMPLE_VK_DECLARE(name) PFN_##name name;
  EXAMPLE_VK_FNS(EXAMPLE_VK_DECLARE)
#undef EXAMPLE_VK_DECLARE
  VkInstance instance;
  VkPhysicalDevice physical;
  VkDevice device;
  uint32_t family;
  VkQueue queue;
  VkSurfaceKHR surface;
  VkSwapchainKHR swapchain;
  VkSurfaceFormatKHR format;
  uint32_t images_n;
  VkImage images[EXAMPLE_VK_IMAGES];
  VkImageView views[EXAMPLE_VK_IMAGES];
  /* signalled as an image is drawn (one per image: waited for as it is
   * presented), and as a frame's image is acquired (one per frame in flight) */
  VkSemaphore drawn[EXAMPLE_VK_IMAGES];
  VkCommandPool pool;
  VkCommandBuffer commands[EXAMPLE_VK_FRAMES];
  VkFence fences[EXAMPLE_VK_FRAMES];
  VkSemaphore acquired[EXAMPLE_VK_FRAMES];
  uint32_t frame;
  /* what Koi asks of the device (its feature chain points into it, so it
   * stays here, unmoved) */
  koiv_device_config config;
  /* the capture's buffer (Koi's) and its size */
  koi_dptr(void) capture;
  size_t capture_size;
} example_vk;
#endif

struct example_present {
  example_present_kind kind;
  koi_context *context;
  GLFWwindow *window;
  /* the next frame read back into (its size), and its done flag */
  unsigned char *capture;
  int capture_width, capture_height;
  int *capture_done;
  /* gl: the frame's texture (Koi's), the framebuffer it is read through,
   * and the GL calls */
  koi_texture *gl_texture;
  unsigned gl_fbo;
  int gl_width, gl_height;
  void (*glGenFramebuffers)(int, unsigned *);
  void (*glDeleteFramebuffers)(int, const unsigned *);
  void (*glBindFramebuffer)(unsigned, unsigned);
  void (*glFramebufferTexture2D)(unsigned, unsigned, unsigned, unsigned, int);
  void (*glBlitFramebuffer)(int, int, int, int, int, int, int, int, unsigned, unsigned);
  void (*glReadPixels)(int, int, int, int, unsigned, unsigned, void *);
  /* the framebuffer's size (from its callback), its scale, and the size
   * last shown */
  pthread_mutex_t lock;
  int width, height;
  double scale;
  int shown_width, shown_height;
#ifdef __APPLE__
  void *layer;
  void *queue;
#endif
#ifdef KOI_WEBGPU
  WGPUInstance instance;
  WGPUAdapter adapter;
  WGPUDevice device;
  WGPUQueue wqueue;
  WGPUSurface surface;
  WGPUTextureFormat format;
  int configured;
#endif
#ifdef KOI_VULKAN
  example_vk vk;
#endif
};

/* (the main thread's: GLFW's window functions are) */
static void window_size(example_present *p, int width, int height) {
  int ww = 0, wh = 0;
  glfwGetWindowSize(p->window, &ww, &wh);
  p->width = width, p->height = height;
  p->scale = ww > 0 ? (double)width / (double)ww : 1.0;
}

/* The frame's draw, with its target wrapped. */
typedef struct frame_draw {
  example_present_draw draw;
  void *user;
  int width, height;
  koi_result result;
} frame_draw;

/* ---- WebGPU */

#ifdef KOI_WEBGPU

typedef struct request {
  WGPUAdapter adapter;
  WGPUDevice device;
  int done;
  char message[256];
} request;

static void request_message(request *q, WGPUStringView m) {
  size_t n = m.data == NULL ? 0u : m.length == WGPU_STRLEN ? strlen(m.data) : m.length;
  size_t k = n < sizeof q->message - 1u ? n : sizeof q->message - 1u;
  if (k > 0u) memcpy(q->message, m.data, k);
  q->message[k] = '\0';
}

static void on_adapter(WGPURequestAdapterStatus status, WGPUAdapter adapter, WGPUStringView message, void *user,
                       void *unused) {
  (void)unused;
  request *q = (request *)user;
  if (status == WGPURequestAdapterStatus_Success) q->adapter = adapter;
  else request_message(q, message);
  q->done = 1;
}

static void on_device(WGPURequestDeviceStatus status, WGPUDevice device, WGPUStringView message, void *user,
                      void *unused) {
  (void)unused;
  request *q = (request *)user;
  if (status == WGPURequestDeviceStatus_Success) q->device = device;
  else request_message(q, message);
  q->done = 1;
}

static void on_error(const WGPUDevice *device, WGPUErrorType type, WGPUStringView message, void *user, void *unused) {
  (void)device, (void)user, (void)unused;
  fprintf(stderr, "example: WebGPU error %d: %.*s\n", (int)type,
          (int)(message.length == WGPU_STRLEN ? strlen(message.data) : message.length), message.data);
}

/* A future's callback run (WebGPU runs them as it is asked to process
 * events). */
static void wait_for(example_present *p, int *done) {
  for (int i = 0; i < 1000000 && !*done; i++) {
#ifdef WGPU_H_
    if (p->device != NULL) wgpuDevicePoll(p->device, 1, NULL);
#endif
    wgpuInstanceProcessEvents(p->instance);
  }
}

static WGPUSurface webgpu_surface(example_present *p) {
  WGPUSurfaceDescriptor d = {0};
#if defined(__APPLE__)
  WGPUSurfaceSourceMetalLayer from = {.chain = {.sType = WGPUSType_SurfaceSourceMetalLayer}};
  from.layer = example_present__metal_layer(p->window, NULL);
  d.nextInChain = &from.chain;
  return wgpuInstanceCreateSurface(p->instance, &d);
#elif defined(__linux__)
  if (glfwGetPlatform() == GLFW_PLATFORM_WAYLAND) {
    WGPUSurfaceSourceWaylandSurface from = {.chain = {.sType = WGPUSType_SurfaceSourceWaylandSurface}};
    from.display = glfwGetWaylandDisplay();
    from.surface = glfwGetWaylandWindow(p->window);
    d.nextInChain = &from.chain;
    return wgpuInstanceCreateSurface(p->instance, &d);
  }
  WGPUSurfaceSourceXlibWindow from = {.chain = {.sType = WGPUSType_SurfaceSourceXlibWindow}};
  from.display = glfwGetX11Display();
  from.window = glfwGetX11Window(p->window);
  d.nextInChain = &from.chain;
  return wgpuInstanceCreateSurface(p->instance, &d);
#else
  (void)d;
  return NULL;
#endif
}

/* An adapter that shows in the surface, a device with what Koi uses (the
 * adapter's limits, and the features Koi uses where it has them), and Koi's
 * context on it. */
static koi_result webgpu_create(example_present *p) {
  WGPUInstanceDescriptor id = {0};
#ifdef KOI__DAWN
  /* (Koi waits for its work with timeouts, as on its own instances) */
  static const WGPUInstanceFeatureName timed[] = {WGPUInstanceFeatureName_TimedWaitAny};
  id.requiredFeatureCount = 1;
  id.requiredFeatures = timed;
#endif
#ifdef WGPU_H_
  /* (wgpu-native: Vulkan and Metal, as Koi's own) */
  WGPUInstanceExtras ix = {.chain = {.sType = (WGPUSType)WGPUSType_InstanceExtras},
                           .backends = WGPUInstanceBackend_Vulkan | WGPUInstanceBackend_Metal};
  id.nextInChain = &ix.chain;
#endif
  p->instance = wgpuCreateInstance(&id);
  if (p->instance == NULL) return KOI_ERROR_UNSUPPORTED;
  p->surface = webgpu_surface(p);
  if (p->surface == NULL) return KOI_ERROR_UNSUPPORTED;
  request q = {0};
  WGPURequestAdapterOptions ao = {0};
  ao.powerPreference = WGPUPowerPreference_HighPerformance;
  ao.compatibleSurface = p->surface;
  WGPURequestAdapterCallbackInfo ac = {0};
  ac.mode = WGPUCallbackMode_AllowSpontaneous;
  ac.callback = on_adapter;
  ac.userdata1 = &q;
  wgpuInstanceRequestAdapter(p->instance, &ao, ac);
  wait_for(p, &q.done);
  if (q.adapter == NULL) {
    fprintf(stderr, "example: no WebGPU adapter (%s)\n", q.message);
    return KOI_ERROR_UNSUPPORTED;
  }
  p->adapter = q.adapter;
  WGPULimits limits = {0};
  wgpuAdapterGetLimits(p->adapter, &limits);
  limits.nextInChain = NULL;
  static const WGPUFeatureName want[] = {
      WGPUFeatureName_ShaderF16,         WGPUFeatureName_Depth32FloatStencil8, WGPUFeatureName_Float32Filterable,
      WGPUFeatureName_Float32Blendable,  WGPUFeatureName_BGRA8UnormStorage,    WGPUFeatureName_DepthClipControl,
      WGPUFeatureName_IndirectFirstInstance, WGPUFeatureName_Subgroups,        WGPUFeatureName_TimestampQuery,
  };
  WGPUFeatureName features[sizeof want / sizeof want[0]];
  size_t features_n = 0;
  for (size_t i = 0; i < sizeof want / sizeof want[0]; i++)
    if (wgpuAdapterHasFeature(p->adapter, want[i])) features[features_n++] = want[i];
  WGPUDeviceDescriptor dd = {0};
  dd.requiredLimits = &limits;
  dd.requiredFeatures = features;
  dd.requiredFeatureCount = features_n;
  dd.uncapturedErrorCallbackInfo.callback = on_error;
  WGPURequestDeviceCallbackInfo dc = {0};
  dc.mode = WGPUCallbackMode_AllowSpontaneous;
  dc.callback = on_device;
  dc.userdata1 = &q;
  q.done = 0;
  wgpuAdapterRequestDevice(p->adapter, &dd, dc);
  wait_for(p, &q.done);
  if (q.device == NULL) {
    fprintf(stderr, "example: no WebGPU device (%s)\n", q.message);
    return KOI_ERROR_UNSUPPORTED;
  }
  p->device = q.device;
  p->wqueue = wgpuDeviceGetQueue(p->device);
  /* its format: an 8-bit UNORM one, else the surface's first */
  WGPUSurfaceCapabilities caps = {0};
  wgpuSurfaceGetCapabilities(p->surface, p->adapter, &caps);
  p->format = caps.formatCount > 0u ? caps.formats[0] : WGPUTextureFormat_BGRA8Unorm;
  for (size_t i = 0; i < caps.formatCount; i++)
    if (caps.formats[i] == WGPUTextureFormat_BGRA8Unorm || caps.formats[i] == WGPUTextureFormat_RGBA8Unorm) {
      p->format = caps.formats[i];
      break;
    }
  wgpuSurfaceCapabilitiesFreeMembers(caps);
  return koiw_context_create(p->device, &p->context);
}

static void webgpu_configure(example_present *p, int width, int height) {
  WGPUSurfaceConfiguration c = {0};
  c.device = p->device;
  c.format = p->format;
  c.usage = WGPUTextureUsage_RenderAttachment | WGPUTextureUsage_CopySrc;
  c.width = (uint32_t)width;
  c.height = (uint32_t)height;
  c.presentMode = WGPUPresentMode_Fifo;
  c.alphaMode = WGPUCompositeAlphaMode_Auto;
  wgpuSurfaceConfigure(p->surface, &c);
  p->configured = 1;
  p->shown_width = width, p->shown_height = height;
}

static void on_mapped(WGPUMapAsyncStatus status, WGPUStringView message, void *user, void *unused) {
  (void)status, (void)message, (void)unused;
  *(int *)user = 1;
}

/* The surface's texture (before it is presented) read into the capture. */
static void webgpu_read(example_present *p, WGPUTexture texture, int width, int height) {
  uint32_t stride = ((uint32_t)width * 4u + 255u) & ~255u;
  WGPUBufferDescriptor bd = {0};
  bd.size = (uint64_t)stride * (uint64_t)height;
  bd.usage = WGPUBufferUsage_CopyDst | WGPUBufferUsage_MapRead;
  WGPUBuffer buffer = wgpuDeviceCreateBuffer(p->device, &bd);
  WGPUCommandEncoder encoder = wgpuDeviceCreateCommandEncoder(p->device, NULL);
  WGPUTexelCopyTextureInfo from = {0};
  from.texture = texture;
  WGPUTexelCopyBufferInfo to = {0};
  to.buffer = buffer;
  to.layout.bytesPerRow = stride;
  to.layout.rowsPerImage = (uint32_t)height;
  WGPUExtent3D size = {(uint32_t)width, (uint32_t)height, 1u};
  wgpuCommandEncoderCopyTextureToBuffer(encoder, &from, &to, &size);
  WGPUCommandBuffer commands = wgpuCommandEncoderFinish(encoder, NULL);
  wgpuQueueSubmit(p->wqueue, 1, &commands);
  int mapped = 0;
  WGPUBufferMapCallbackInfo mc = {0};
  mc.mode = WGPUCallbackMode_AllowSpontaneous;
  mc.callback = on_mapped;
  mc.userdata1 = &mapped;
  wgpuBufferMapAsync(buffer, WGPUMapMode_Read, 0, bd.size, mc);
  wait_for(p, &mapped);
  const unsigned char *data = (const unsigned char *)wgpuBufferGetConstMappedRange(buffer, 0, bd.size);
  int bgra = p->format == WGPUTextureFormat_BGRA8Unorm || p->format == WGPUTextureFormat_BGRA8UnormSrgb;
  for (int y = 0; data != NULL && y < height; y++)
    for (int x = 0; x < width; x++) {
      const unsigned char *s = data + (size_t)y * stride + (size_t)x * 4u;
      unsigned char *d = p->capture + ((size_t)y * (size_t)width + (size_t)x) * 4u;
      d[0] = s[bgra ? 2 : 0], d[1] = s[1], d[2] = s[bgra ? 0 : 2], d[3] = s[3];
    }
  if (data != NULL) p->capture_done[0] = 1;
  wgpuBufferUnmap(buffer);
  wgpuBufferRelease(buffer);
  wgpuCommandBufferRelease(commands);
  wgpuCommandEncoderRelease(encoder);
}

/* The surface's next texture, wrapped for Koi and drawn into; Koi's
 * commands submitted, then the texture presented. */
static koi_result webgpu_frame(example_present *p, frame_draw *f) {
  int width = f->width, height = f->height;
  if (!p->configured || width != p->shown_width || height != p->shown_height) webgpu_configure(p, width, height);
  WGPUSurfaceTexture st = {0};
  wgpuSurfaceGetCurrentTexture(p->surface, &st);
  if (st.status == WGPUSurfaceGetCurrentTextureStatus_Lost ||
      st.status == WGPUSurfaceGetCurrentTextureStatus_Outdated) {
    /* (configured again, and tried once more) */
    if (st.texture != NULL) wgpuTextureRelease(st.texture);
    webgpu_configure(p, width, height);
    wgpuSurfaceGetCurrentTexture(p->surface, &st);
  }
  if (st.status != WGPUSurfaceGetCurrentTextureStatus_SuccessOptimal &&
      st.status != WGPUSurfaceGetCurrentTextureStatus_SuccessSuboptimal) {
    if (st.texture != NULL) wgpuTextureRelease(st.texture);
    return KOI_SUCCESS;
  }
  WGPUTextureView view = wgpuTextureCreateView(st.texture, NULL);
  koi_texture *target = NULL;
  koi_result r = koi_texture_from_koiw((koiw_texture){st.texture, view}, &target);
  if (r == KOI_SUCCESS) r = f->draw(target, width, height, f->user);
  if (r == KOI_SUCCESS) r = koi_submit(); /* Koi's commands, before the texture is shown */
  if (target != NULL) koi_texture_destroy(target); /* the wrapper only */
  if (r == KOI_SUCCESS && p->capture != NULL) webgpu_read(p, st.texture, width, height);
  if (wgpuSurfacePresent(p->surface) != WGPUStatus_Success && r == KOI_SUCCESS) r = KOI_ERROR_INTERNAL;
  wgpuTextureViewRelease(view);
  wgpuTextureRelease(st.texture);
  return r;
}

#endif

/* ---- Vulkan */

#ifdef KOI_VULKAN

/* The loader, where Koi finds it (on macOS: with MoltenVK, also where
 * Homebrew and the Vulkan SDK put it, which dlopen doesn't search). */
static int vk_load(example_vk *v) {
#ifdef __APPLE__
  static const char *const names[] = {"libvulkan.1.dylib", "libvulkan.dylib", "/opt/homebrew/lib/libvulkan.1.dylib",
                                      "/usr/local/lib/libvulkan.1.dylib"};
#else
  static const char *const names[] = {"libvulkan.so.1", "libvulkan.so"};
#endif
  for (size_t i = 0; i < sizeof names / sizeof names[0] && v->library == NULL; i++)
    v->library = dlopen(names[i], RTLD_NOW | RTLD_LOCAL);
  if (v->library != NULL) *(void **)&v->vkGetInstanceProcAddr = dlsym(v->library, "vkGetInstanceProcAddr");
  return v->vkGetInstanceProcAddr != NULL;
}

static int vk_has(const VkExtensionProperties *e, uint32_t n, const char *name) {
  for (uint32_t i = 0; i < n; i++)
    if (strcmp(e[i].extensionName, name) == 0) return 1;
  return 0;
}

/* The window's surface (macOS: on its CAMetalLayer, as Metal's is). */
static VkResult vk_surface(example_present *p) {
  example_vk *v = &p->vk;
#ifdef __APPLE__
  PFN_vkCreateMetalSurfaceEXT create =
      (PFN_vkCreateMetalSurfaceEXT)v->vkGetInstanceProcAddr(v->instance, "vkCreateMetalSurfaceEXT");
  p->layer = example_present__metal_layer(p->window, NULL);
  if (create == NULL || p->layer == NULL) return VK_ERROR_EXTENSION_NOT_PRESENT;
  VkMetalSurfaceCreateInfoEXT info = {.sType = VK_STRUCTURE_TYPE_METAL_SURFACE_CREATE_INFO_EXT, .pLayer = p->layer};
  return create(v->instance, &info, NULL, &v->surface);
#else
  return glfwCreateWindowSurface(v->instance, p->window, NULL, &v->surface);
#endif
}

/* An instance with the window's surfaces (and MoltenVK's portability
 * enumeration); a device that shows in it, with a queue that draws,
 * computes and presents, and what Koi asks for of it
 * (koiv_device_config_get); and Koi's context on it, told what is enabled. */
static koi_result vulkan_create(example_present *p) {
  example_vk *v = &p->vk;
  if (!vk_load(v)) {
    fprintf(stderr, "example: no Vulkan loader\n");
    return KOI_ERROR_UNSUPPORTED;
  }
  PFN_vkCreateInstance create_instance = (PFN_vkCreateInstance)v->vkGetInstanceProcAddr(NULL, "vkCreateInstance");
  PFN_vkEnumerateInstanceExtensionProperties instance_extensions =
      (PFN_vkEnumerateInstanceExtensionProperties)v->vkGetInstanceProcAddr(NULL, "vkEnumerateInstanceExtensionProperties");
  if (create_instance == NULL || instance_extensions == NULL) return KOI_ERROR_UNSUPPORTED;

  const char *extensions[16];
  uint32_t extensions_n = 0;
#ifdef __APPLE__
  extensions[extensions_n++] = VK_KHR_SURFACE_EXTENSION_NAME;
  extensions[extensions_n++] = VK_EXT_METAL_SURFACE_EXTENSION_NAME;
#else
  uint32_t glfw_n = 0;
  const char **glfw = glfwGetRequiredInstanceExtensions(&glfw_n);
  if (glfw == NULL) return KOI_ERROR_UNSUPPORTED;
  for (uint32_t i = 0; i < glfw_n && extensions_n < 14u; i++) extensions[extensions_n++] = glfw[i];
#endif
  VkInstanceCreateInfo ii = {.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
  uint32_t n = 0;
  instance_extensions(NULL, &n, NULL);
  VkExtensionProperties *ie = (VkExtensionProperties *)calloc(n > 0u ? n : 1u, sizeof(VkExtensionProperties));
  if (ie == NULL) return KOI_ERROR_OUT_OF_MEMORY;
  instance_extensions(NULL, &n, ie);
  if (vk_has(ie, n, VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME)) {
    extensions[extensions_n++] = VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME;
    ii.flags |= VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR;
  }
  free(ie);
  const VkApplicationInfo app = {.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO, .pApplicationName = "example",
                                 .apiVersion = VK_API_VERSION_1_3};
  ii.pApplicationInfo = &app;
  ii.enabledExtensionCount = extensions_n;
  ii.ppEnabledExtensionNames = extensions;
  VkResult vr = create_instance(&ii, NULL, &v->instance);
  if (vr != VK_SUCCESS) {
    fprintf(stderr, "example: vkCreateInstance failed (%d)\n", (int)vr);
    return KOI_ERROR_UNSUPPORTED;
  }
#define EXAMPLE_VK_LOAD(name)                                                                                   \
  v->name = (PFN_##name)v->vkGetInstanceProcAddr(v->instance, #name);                                           \
  if (v->name == NULL) return KOI_ERROR_UNSUPPORTED;
  EXAMPLE_VK_FNS(EXAMPLE_VK_LOAD)
#undef EXAMPLE_VK_LOAD
  vr = vk_surface(p);
  if (vr != VK_SUCCESS) {
    fprintf(stderr, "example: no Vulkan surface on the window (%d)\n", (int)vr);
    return KOI_ERROR_UNSUPPORTED;
  }

  /* the device: one Koi runs on (discrete first), with a queue that draws,
   * computes and shows in the window */
  VkPhysicalDevice devices[16];
  n = 16u;
  v->vkEnumeratePhysicalDevices(v->instance, &n, devices);
  int best = -1, best_score = -1;
  uint32_t best_family = 0;
  for (uint32_t i = 0; i < n; i++) {
    if (koiv_device_config_get(v->instance, devices[i], &v->config) != KOI_SUCCESS) continue;
    VkPhysicalDeviceProperties props;
    v->vkGetPhysicalDeviceProperties(devices[i], &props);
    VkQueueFamilyProperties families[32];
    uint32_t families_n = 32u;
    v->vkGetPhysicalDeviceQueueFamilyProperties(devices[i], &families_n, families);
    for (uint32_t f = 0; f < families_n; f++) {
      VkBool32 shows = VK_FALSE;
      v->vkGetPhysicalDeviceSurfaceSupportKHR(devices[i], f, v->surface, &shows);
      const VkQueueFlags want = VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT;
      if (!shows || (families[f].queueFlags & want) != want) continue;
      int score = props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU     ? 3
                  : props.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU ? 2
                                                                               : 1;
      if (score > best_score) best = (int)i, best_score = score, best_family = f;
      break;
    }
  }
  if (best < 0) {
    fprintf(stderr, "example: no Vulkan device Koi runs on that shows in the window\n");
    return KOI_ERROR_UNSUPPORTED;
  }
  v->physical = devices[best];
  v->family = best_family;

  /* what Koi enables (its extensions and features, as koiv_init's device
   * has them), and the swapchain's extension */
  if (koiv_device_config_get(v->instance, v->physical, &v->config) != KOI_SUCCESS) return KOI_ERROR_UNSUPPORTED;
  const char *device_extensions[16];
  uint32_t device_extensions_n = 0;
  int swapchain = 0;
  for (uint32_t i = 0; i < v->config.extension_count && device_extensions_n < 15u; i++) {
    device_extensions[device_extensions_n++] = v->config.extensions[i];
    if (strcmp(v->config.extensions[i], VK_KHR_SWAPCHAIN_EXTENSION_NAME) == 0) swapchain = 1;
  }
  if (!swapchain) device_extensions[device_extensions_n++] = VK_KHR_SWAPCHAIN_EXTENSION_NAME;
  const float priority = 1.0f;
  const VkDeviceQueueCreateInfo qi = {.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
                                      .queueFamilyIndex = v->family, .queueCount = 1, .pQueuePriorities = &priority};
  const VkDeviceCreateInfo di = {.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, .pNext = &v->config.features,
                                 .queueCreateInfoCount = 1, .pQueueCreateInfos = &qi,
                                 .enabledExtensionCount = device_extensions_n,
                                 .ppEnabledExtensionNames = device_extensions};
  vr = v->vkCreateDevice(v->physical, &di, NULL, &v->device);
  if (vr != VK_SUCCESS) {
    fprintf(stderr, "example: vkCreateDevice failed (%d)\n", (int)vr);
    return KOI_ERROR_UNSUPPORTED;
  }
  v->vkGetDeviceQueue(v->device, v->family, 0, &v->queue);

  /* its format: an 8-bit UNORM one, else the surface's first */
  VkSurfaceFormatKHR formats[64];
  n = 64u;
  v->vkGetPhysicalDeviceSurfaceFormatsKHR(v->physical, v->surface, &n, formats);
  if (n == 0u) return KOI_ERROR_UNSUPPORTED;
  v->format = formats[0];
  for (uint32_t i = 0; i < n; i++)
    if ((formats[i].format == VK_FORMAT_B8G8R8A8_UNORM || formats[i].format == VK_FORMAT_R8G8B8A8_UNORM) &&
        formats[i].colorSpace == VK_COLOR_SPACE_SRGB_NONLINEAR_KHR) {
      v->format = formats[i];
      break;
    }

  const VkCommandPoolCreateInfo pi = {.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
                                      .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
                                      .queueFamilyIndex = v->family};
  if (v->vkCreateCommandPool(v->device, &pi, NULL, &v->pool) != VK_SUCCESS) return KOI_ERROR_UNSUPPORTED;
  const VkCommandBufferAllocateInfo ai = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
                                          .commandPool = v->pool, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
                                          .commandBufferCount = EXAMPLE_VK_FRAMES};
  if (v->vkAllocateCommandBuffers(v->device, &ai, v->commands) != VK_SUCCESS) return KOI_ERROR_UNSUPPORTED;
  const VkSemaphoreCreateInfo si = {.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
  const VkFenceCreateInfo fi = {.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO, .flags = VK_FENCE_CREATE_SIGNALED_BIT};
  for (uint32_t i = 0; i < EXAMPLE_VK_FRAMES; i++) {
    if (v->vkCreateSemaphore(v->device, &si, NULL, &v->acquired[i]) != VK_SUCCESS) return KOI_ERROR_UNSUPPORTED;
    if (v->vkCreateFence(v->device, &fi, NULL, &v->fences[i]) != VK_SUCCESS) return KOI_ERROR_UNSUPPORTED;
  }
  for (uint32_t i = 0; i < EXAMPLE_VK_IMAGES; i++)
    if (v->vkCreateSemaphore(v->device, &si, NULL, &v->drawn[i]) != VK_SUCCESS) return KOI_ERROR_UNSUPPORTED;
  const koiv_context_options co = {.enabled_extension_count = device_extensions_n,
                                   .enabled_extensions = device_extensions,
                                   .enabled_features = &v->config.features};
  return koiv_context_create2(v->instance, v->physical, v->device, v->family, &co, &p->context);
}

static void vk_release_swapchain(example_vk *v, int swapchain) {
  for (uint32_t i = 0; i < v->images_n; i++) {
    if (v->views[i] != VK_NULL_HANDLE) v->vkDestroyImageView(v->device, v->views[i], NULL);
    v->views[i] = VK_NULL_HANDLE;
  }
  v->images_n = 0;
  if (swapchain && v->swapchain != VK_NULL_HANDLE) v->vkDestroySwapchainKHR(v->device, v->swapchain, NULL);
  if (swapchain) v->swapchain = VK_NULL_HANDLE;
}

/* The swapchain, made again at width by height from the old one; FIFO. */
static koi_result vk_configure(example_present *p, int width, int height) {
  example_vk *v = &p->vk;
  v->vkDeviceWaitIdle(v->device); /* (nothing drawing into the old images) */
  vk_release_swapchain(v, 0);
  VkSurfaceCapabilitiesKHR caps;
  if (v->vkGetPhysicalDeviceSurfaceCapabilitiesKHR(v->physical, v->surface, &caps) != VK_SUCCESS)
    return KOI_ERROR_INTERNAL;
  uint32_t images = caps.minImageCount + 1u;
  if (caps.maxImageCount > 0u && images > caps.maxImageCount) images = caps.maxImageCount;
  if (images > EXAMPLE_VK_IMAGES) images = EXAMPLE_VK_IMAGES;
  VkCompositeAlphaFlagBitsKHR alpha = (caps.supportedCompositeAlpha & VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR) != 0u
                                          ? VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR
                                          : VK_COMPOSITE_ALPHA_INHERIT_BIT_KHR;
  VkSwapchainKHR old = v->swapchain;
  const VkImageUsageFlags usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
  const VkSwapchainCreateInfoKHR ci = {
      .sType = VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR, .surface = v->surface, .minImageCount = images,
      .imageFormat = v->format.format, .imageColorSpace = v->format.colorSpace,
      .imageExtent = {(uint32_t)width, (uint32_t)height}, .imageArrayLayers = 1,
      .imageUsage = usage & caps.supportedUsageFlags, .imageSharingMode = VK_SHARING_MODE_EXCLUSIVE,
      .preTransform = caps.currentTransform, .compositeAlpha = alpha, .presentMode = VK_PRESENT_MODE_FIFO_KHR,
      .clipped = VK_TRUE, .oldSwapchain = old};
  VkResult vr = v->vkCreateSwapchainKHR(v->device, &ci, NULL, &v->swapchain);
  if (old != VK_NULL_HANDLE) v->vkDestroySwapchainKHR(v->device, old, NULL);
  if (vr != VK_SUCCESS) {
    v->swapchain = VK_NULL_HANDLE;
    return KOI_ERROR_INTERNAL;
  }
  v->images_n = EXAMPLE_VK_IMAGES;
  v->vkGetSwapchainImagesKHR(v->device, v->swapchain, &v->images_n, v->images);
  for (uint32_t i = 0; i < v->images_n; i++) {
    const VkImageViewCreateInfo vi = {.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, .image = v->images[i],
                                      .viewType = VK_IMAGE_VIEW_TYPE_2D, .format = v->format.format,
                                      .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
    if (v->vkCreateImageView(v->device, &vi, NULL, &v->views[i]) != VK_SUCCESS) return KOI_ERROR_INTERNAL;
  }
  p->shown_width = width, p->shown_height = height;
  return KOI_SUCCESS;
}

static void vk_barrier(const example_vk *v, VkCommandBuffer commands, VkImage image, VkImageLayout from,
                       VkImageLayout to, VkPipelineStageFlags src_stage, VkAccessFlags src_access,
                       VkPipelineStageFlags dst_stage, VkAccessFlags dst_access) {
  const VkImageMemoryBarrier b = {.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, .srcAccessMask = src_access,
                                  .dstAccessMask = dst_access, .oldLayout = from, .newLayout = to,
                                  .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                                  .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .image = image,
                                  .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
  v->vkCmdPipelineBarrier(commands, src_stage, dst_stage, 0, 0, NULL, 0, NULL, 1, &b);
}

/* The swapchain's next image, wrapped for Koi and drawn into, in a command
 * buffer of ours that Koi records into (in the layout Koi draws in, then
 * the one it is shown in), submitted on Koi's queue, presented. */
static koi_result vulkan_frame(example_present *p, frame_draw *f) {
  example_vk *v = &p->vk;
  int width = f->width, height = f->height;
  if (v->swapchain == VK_NULL_HANDLE || width != p->shown_width || height != p->shown_height)
    if (vk_configure(p, width, height) != KOI_SUCCESS) return KOI_SUCCESS;
#ifdef __APPLE__
  pthread_mutex_lock(&p->lock);
  double scale = p->scale;
  pthread_mutex_unlock(&p->lock);
  example_present__metal_scale(p->layer, scale);
#endif
  uint32_t frame = v->frame;
  v->vkWaitForFences(v->device, 1, &v->fences[frame], VK_TRUE, UINT64_MAX);
  uint32_t image = 0;
  VkResult vr = v->vkAcquireNextImageKHR(v->device, v->swapchain, UINT64_MAX, v->acquired[frame], VK_NULL_HANDLE, &image);
  if (vr == VK_ERROR_OUT_OF_DATE_KHR) {
    vk_configure(p, width, height); /* (shown next frame) */
    return KOI_SUCCESS;
  }
  if (vr != VK_SUCCESS && vr != VK_SUBOPTIMAL_KHR) return KOI_SUCCESS;
  v->vkResetFences(v->device, 1, &v->fences[frame]);

  /* (a capture: a buffer of Koi's, the image copied into it) */
  size_t capture_size = (size_t)width * (size_t)height * 4u;
  VkBuffer capture = VK_NULL_HANDLE;
  VkDeviceSize capture_offset = 0;
  if (p->capture != NULL) {
    if (v->capture_size < capture_size) {
      if (v->capture != NULL) koi_free(v->capture);
      v->capture = NULL, v->capture_size = 0;
      if (koi_malloc(&v->capture, capture_size) == KOI_SUCCESS) v->capture_size = capture_size;
    }
    if (v->capture != NULL) koiv_get_buffer(v->capture, &capture, &capture_offset);
  }

  VkCommandBuffer commands = v->commands[frame];
  v->vkResetCommandBuffer(commands, 0);
  const VkCommandBufferBeginInfo bi = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
                                       .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
  v->vkBeginCommandBuffer(commands, &bi);
  vk_barrier(v, commands, v->images[image], VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
             VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, 0, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
             VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_COLOR_ATTACHMENT_READ_BIT);
  /* Koi's draws go into our command buffer, into the image as a koi_texture */
  koi_result r = koiv_set_command_buffer(commands);
  const koiv_texture image_texture = {.image = v->images[image], .view = v->views[image], .format = v->format.format,
                                      .width = (uint32_t)width, .height = (uint32_t)height, .layers = 1,
                                      .mip_levels = 1, .samples = VK_SAMPLE_COUNT_1_BIT};
  koi_texture *target = NULL;
  if (r == KOI_SUCCESS) r = koi_texture_from_koiv(&image_texture, &target);
  if (r == KOI_SUCCESS) r = f->draw(target, width, height, f->user);
  if (target != NULL) koi_texture_destroy(target); /* the wrapper only */
  koiv_set_command_buffer(NULL);
  if (capture != VK_NULL_HANDLE) {
    vk_barrier(v, commands, v->images[image], VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
               VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
               VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT);
    const VkBufferImageCopy copy = {.bufferOffset = capture_offset,
                                    .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
                                    .imageExtent = {(uint32_t)width, (uint32_t)height, 1u}};
    v->vkCmdCopyImageToBuffer(commands, v->images[image], VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, capture, 1, &copy);
    const VkMemoryBarrier host = {.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                                  .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
                                  .dstAccessMask = VK_ACCESS_HOST_READ_BIT | VK_ACCESS_MEMORY_READ_BIT};
    v->vkCmdPipelineBarrier(commands, VK_PIPELINE_STAGE_TRANSFER_BIT,
                            VK_PIPELINE_STAGE_HOST_BIT | VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 1, &host, 0, NULL, 0,
                            NULL);
    vk_barrier(v, commands, v->images[image], VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
               VK_PIPELINE_STAGE_TRANSFER_BIT, 0, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 0);
  } else {
    vk_barrier(v, commands, v->images[image], VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
               VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
               VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 0);
  }
  v->vkEndCommandBuffer(commands);
  const VkPipelineStageFlags wait = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
  const VkSubmitInfo submit = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .waitSemaphoreCount = 1,
                               .pWaitSemaphores = &v->acquired[frame], .pWaitDstStageMask = &wait,
                               .commandBufferCount = 1, .pCommandBuffers = &commands, .signalSemaphoreCount = 1,
                               .pSignalSemaphores = &v->drawn[image]};
  koi_result s = koiv_queue_submit(1, &submit, v->fences[frame]);
  if (s != KOI_SUCCESS) return s;
  const VkPresentInfoKHR present = {.sType = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR, .waitSemaphoreCount = 1,
                                    .pWaitSemaphores = &v->drawn[image], .swapchainCount = 1,
                                    .pSwapchains = &v->swapchain, .pImageIndices = &image};
  vr = v->vkQueuePresentKHR(v->queue, &present);
  v->frame = (frame + 1u) % EXAMPLE_VK_FRAMES;
  if (vr == VK_ERROR_OUT_OF_DATE_KHR) p->shown_width = 0; /* (made again next frame) */
  if (capture != VK_NULL_HANDLE && r == KOI_SUCCESS) {
    v->vkWaitForFences(v->device, 1, &v->fences[frame], VK_TRUE, UINT64_MAX);
    if (koi_memcpy(p->capture, v->capture, capture_size) == KOI_SUCCESS) {
      if (v->format.format == VK_FORMAT_B8G8R8A8_UNORM || v->format.format == VK_FORMAT_B8G8R8A8_SRGB)
        for (size_t i = 0; i < capture_size; i += 4u) { /* (BGRA to RGBA) */
          unsigned char t = p->capture[i];
          p->capture[i] = p->capture[i + 2u], p->capture[i + 2u] = t;
        }
      p->capture_done[0] = 1;
    }
  }
  return r;
}

/* (on the thread that drew: Koi's capture buffer freed, nothing drawing) */
static void vulkan_detach(example_present *p) {
  example_vk *v = &p->vk;
  if (v->device != VK_NULL_HANDLE) v->vkDeviceWaitIdle(v->device);
  if (v->capture != NULL) koi_free(v->capture);
  v->capture = NULL, v->capture_size = 0;
}

static void vulkan_destroy(example_present *p) {
  example_vk *v = &p->vk;
  if (v->device != VK_NULL_HANDLE) {
    v->vkDeviceWaitIdle(v->device);
    vk_release_swapchain(v, 1);
    for (uint32_t i = 0; i < EXAMPLE_VK_FRAMES; i++) {
      if (v->acquired[i] != VK_NULL_HANDLE) v->vkDestroySemaphore(v->device, v->acquired[i], NULL);
      if (v->fences[i] != VK_NULL_HANDLE) v->vkDestroyFence(v->device, v->fences[i], NULL);
    }
    for (uint32_t i = 0; i < EXAMPLE_VK_IMAGES; i++)
      if (v->drawn[i] != VK_NULL_HANDLE) v->vkDestroySemaphore(v->device, v->drawn[i], NULL);
    if (v->pool != VK_NULL_HANDLE) v->vkDestroyCommandPool(v->device, v->pool, NULL);
    v->vkDestroyDevice(v->device, NULL);
  }
  if (v->surface != VK_NULL_HANDLE) v->vkDestroySurfaceKHR(v->instance, v->surface, NULL);
  /* (its functions loaded, unless that is what failed) */
  if (v->instance != VK_NULL_HANDLE && v->vkDestroyInstance != NULL) v->vkDestroyInstance(v->instance, NULL);
  /* (the loader stays: Koi's is the same library) */
}

#endif

/* ---- Metal */

#if defined(__APPLE__) && defined(KOI_METAL)
/* MTLPixelFormatBGRA8Unorm (C code can't include Metal's headers) */
enum { METAL_BGRA8_UNORM = 80 };

/* The drawable's texture, wrapped for Koi and drawn into, in the frame's
 * command buffer (present_metal.m commits and presents it). */
static int metal_encode(void *command_buffer, void *texture, void *user) {
  frame_draw *f = (frame_draw *)user;
  koi_result r = koim_set_command_buffer(command_buffer);
  const koim_texture drawable = {.texture = texture, .format = METAL_BGRA8_UNORM, .width = (uint32_t)f->width,
                                 .height = (uint32_t)f->height, .layers = 1, .mip_levels = 1, .samples = 1};
  koi_texture *target = NULL;
  if (r == KOI_SUCCESS) r = koi_texture_from_koim(&drawable, &target);
  if (r == KOI_SUCCESS) r = f->draw(target, f->width, f->height, f->user);
  if (target != NULL) koi_texture_destroy(target); /* the wrapper only */
  koim_set_command_buffer(NULL);
  f->result = r;
  return r == KOI_SUCCESS;
}
#endif

/* ---- GL */

#ifdef KOI_GLES30
#define GL_READ_FRAMEBUFFER_ 0x8CA8u
#define GL_DRAW_FRAMEBUFFER_ 0x8CA9u
#define GL_COLOR_ATTACHMENT0_ 0x8CE0u
#define GL_TEXTURE_2D_ 0x0DE1u
#define GL_COLOR_BUFFER_BIT_ 0x4000u
#define GL_NEAREST_ 0x2600u

static koi_result gl_attach(example_present *p) {
  glfwMakeContextCurrent(p->window);
  glfwSwapInterval(1);
#define EXAMPLE_GL_LOAD(name) *(void **)&p->name = (void *)glfwGetProcAddress(#name)
  EXAMPLE_GL_LOAD(glGenFramebuffers);
  EXAMPLE_GL_LOAD(glDeleteFramebuffers);
  EXAMPLE_GL_LOAD(glBindFramebuffer);
  EXAMPLE_GL_LOAD(glFramebufferTexture2D);
  EXAMPLE_GL_LOAD(glBlitFramebuffer);
  EXAMPLE_GL_LOAD(glReadPixels);
#undef EXAMPLE_GL_LOAD
  if (p->glGenFramebuffers == NULL || p->glBlitFramebuffer == NULL) return KOI_ERROR_UNSUPPORTED;
  koi_result r = koigles30_init((koigles30_get_proc)glfwGetProcAddress, &p->context);
  if (r != KOI_SUCCESS) return r;
  koi_set_context(p->context);
  p->glGenFramebuffers(1, &p->gl_fbo);
  return KOI_SUCCESS;
}

/* The frame into a texture of Koi's (made again at its size), blitted into
 * the window's framebuffer (turned over: Koi's rows go down, GL's up),
 * swapped. */
static koi_result gl_frame(example_present *p, frame_draw *f) {
  int width = f->width, height = f->height;
  if (p->gl_texture == NULL || p->gl_width != width || p->gl_height != height) {
    if (p->gl_texture != NULL) koi_texture_destroy(p->gl_texture);
    p->gl_texture = NULL;
    koi_result r = koi_texture_create(
        koi_texture_desc(.width = (uint32_t)width, .height = (uint32_t)height,
                         .usage = KOI_TEXTURE_USAGE_RENDER_TARGET | KOI_TEXTURE_USAGE_SAMPLED),
        &p->gl_texture);
    if (r != KOI_SUCCESS) return r;
    p->gl_width = width, p->gl_height = height;
  }
  koi_result r = f->draw(p->gl_texture, width, height, f->user);
  if (r != KOI_SUCCESS) return r;
  const koigles20_texture t = koi_texture_get_koigles20(p->gl_texture);
  p->glBindFramebuffer(GL_READ_FRAMEBUFFER_, p->gl_fbo);
  p->glFramebufferTexture2D(GL_READ_FRAMEBUFFER_, GL_COLOR_ATTACHMENT0_, GL_TEXTURE_2D_, t.texture, 0);
  p->glBindFramebuffer(GL_DRAW_FRAMEBUFFER_, 0u);
  p->glBlitFramebuffer(0, 0, width, height, 0, height, width, 0, GL_COLOR_BUFFER_BIT_, GL_NEAREST_);
  p->glBindFramebuffer(GL_READ_FRAMEBUFFER_, 0u);
  if (p->capture != NULL) {
    /* (the back buffer's rows go up: read, then turned over) */
    p->glReadPixels(0, 0, width, height, 0x1908u /* GL_RGBA */, 0x1401u /* GL_UNSIGNED_BYTE */, p->capture);
    size_t stride = (size_t)width * 4u;
    unsigned char *row = (unsigned char *)malloc(stride);
    for (int y = 0; row != NULL && y < height / 2; y++) {
      unsigned char *a = p->capture + (size_t)y * stride, *b = p->capture + (size_t)(height - 1 - y) * stride;
      memcpy(row, a, stride), memcpy(a, b, stride), memcpy(b, row, stride);
    }
    free(row);
    p->capture_done[0] = 1;
  }
  glfwSwapBuffers(p->window);
  p->shown_width = width, p->shown_height = height;
  return KOI_SUCCESS;
}
#endif

/* ---- the API */

static const char *const kind_names[] = {"auto", "metal", "webgpu", "vulkan", "gl"};

example_present_kind example_present_parse(const char *name) {
  if (name == NULL) return EXAMPLE_PRESENT_AUTO;
  if (strcasecmp(name, "gles30") == 0) return EXAMPLE_PRESENT_GL;
  for (int i = 0; i < (int)(sizeof kind_names / sizeof kind_names[0]); i++)
    if (strcasecmp(name, kind_names[i]) == 0) return (example_present_kind)i;
  return EXAMPLE_PRESENT_INVALID;
}

const char *example_present_name(example_present_kind kind) {
  return kind >= 0 && kind < (int)(sizeof kind_names / sizeof kind_names[0]) ? kind_names[kind] : "?";
}

/* auto's: KOI_BACKEND's, else Metal on macOS, else Vulkan */
static example_present_kind choose(example_present_kind kind) {
  if (kind != EXAMPLE_PRESENT_AUTO) return kind;
  example_present_kind env = example_present_parse(getenv("KOI_BACKEND"));
  if (env != EXAMPLE_PRESENT_AUTO && env != EXAMPLE_PRESENT_INVALID) return env;
#if defined(__APPLE__) && defined(KOI_METAL)
  return EXAMPLE_PRESENT_METAL;
#elif defined(KOI_VULKAN)
  return EXAMPLE_PRESENT_VULKAN;
#else
  return EXAMPLE_PRESENT_WEBGPU;
#endif
}

void example_present_hints(example_present_kind kind) {
  glfwWindowHint(GLFW_RESIZABLE, GLFW_TRUE);
  if (choose(kind) == EXAMPLE_PRESENT_GL) {
    glfwWindowHint(GLFW_CLIENT_API, GLFW_OPENGL_API);
    glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 3);
    glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 3);
    glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);
    glfwWindowHint(GLFW_OPENGL_FORWARD_COMPAT, GLFW_TRUE);
  } else {
    glfwWindowHint(GLFW_CLIENT_API, GLFW_NO_API);
  }
}

koi_result example_present_create(example_present **out, GLFWwindow *window, example_present_kind kind) {
  if (out == NULL || window == NULL) return KOI_ERROR_INVALID_VALUE;
  *out = NULL;
  example_present *p = (example_present *)calloc(1, sizeof(example_present));
  if (p == NULL) return KOI_ERROR_OUT_OF_MEMORY;
  p->window = window;
  p->kind = choose(kind);
  pthread_mutex_init(&p->lock, NULL);
  int fw = 0, fh = 0;
  glfwGetFramebufferSize(window, &fw, &fh);
  window_size(p, fw, fh);
  koi_result r = KOI_ERROR_UNSUPPORTED;
  switch (p->kind) {
#if defined(__APPLE__) && defined(KOI_METAL)
  case EXAMPLE_PRESENT_METAL:
    r = koim_init(&p->context);
    if (r != KOI_SUCCESS) break;
    p->queue = koim_context_get_queue(p->context);
    p->layer = example_present__metal_layer(window, koim_context_get_device(p->context));
    r = p->layer != NULL && p->queue != NULL ? KOI_SUCCESS : KOI_ERROR_UNSUPPORTED;
    break;
#endif
#ifdef KOI_WEBGPU
  case EXAMPLE_PRESENT_WEBGPU: r = webgpu_create(p); break;
#endif
#ifdef KOI_VULKAN
  case EXAMPLE_PRESENT_VULKAN: r = vulkan_create(p); break;
#endif
#ifdef KOI_GLES30
  case EXAMPLE_PRESENT_GL: r = KOI_SUCCESS; break; /* (its context made where it draws) */
#endif
  default: fprintf(stderr, "example: this build can't show %s in a window\n", example_present_name(p->kind)); break;
  }
  if (r != KOI_SUCCESS) {
    example_present_destroy(p);
    return r;
  }
  *out = p;
  return KOI_SUCCESS;
}

koi_result example_present_attach(example_present *p) {
  if (p == NULL) return KOI_ERROR_INVALID_VALUE;
#ifdef KOI_GLES30
  if (p->kind == EXAMPLE_PRESENT_GL) return gl_attach(p);
#endif
  if (p->context != NULL) koi_set_context(p->context);
  return KOI_SUCCESS;
}

void example_present_detach(example_present *p) {
  if (p == NULL) return;
  if (p->context != NULL) koi_device_synchronize();
#ifdef KOI_VULKAN
  if (p->kind == EXAMPLE_PRESENT_VULKAN) vulkan_detach(p);
#endif
#ifdef KOI_GLES30
  if (p->kind == EXAMPLE_PRESENT_GL) {
    if (p->gl_texture != NULL) koi_texture_destroy(p->gl_texture);
    p->gl_texture = NULL;
    if (p->gl_fbo != 0u) p->glDeleteFramebuffers(1, &p->gl_fbo);
    p->gl_fbo = 0u;
    if (p->context != NULL) koi_context_destroy(p->context);
    p->context = NULL;
    glfwMakeContextCurrent(NULL);
  }
#endif
  koi_set_context(NULL);
}

void example_present_destroy(example_present *p) {
  if (p == NULL) return;
#ifdef KOI_WEBGPU
  if (p->surface != NULL) {
    if (p->configured) wgpuSurfaceUnconfigure(p->surface);
    wgpuSurfaceRelease(p->surface);
  }
#endif
  if (p->context != NULL) koi_context_destroy(p->context); /* (before the device it is on) */
#ifdef KOI_VULKAN
  if (p->kind == EXAMPLE_PRESENT_VULKAN) vulkan_destroy(p);
#endif
#ifdef KOI_WEBGPU
  if (p->wqueue != NULL) wgpuQueueRelease(p->wqueue);
  if (p->device != NULL) wgpuDeviceRelease(p->device);
  if (p->adapter != NULL) wgpuAdapterRelease(p->adapter);
  if (p->instance != NULL) wgpuInstanceRelease(p->instance);
#endif
  pthread_mutex_destroy(&p->lock);
  free(p);
}

example_present_kind example_present_kind_of(const example_present *p) {
  return p != NULL ? p->kind : EXAMPLE_PRESENT_AUTO;
}

void example_present_resize(example_present *p, int width, int height) {
  pthread_mutex_lock(&p->lock);
  window_size(p, width, height);
  pthread_mutex_unlock(&p->lock);
}

void example_present_size(example_present *p, int *width, int *height) {
  pthread_mutex_lock(&p->lock);
  *width = p->width, *height = p->height;
  pthread_mutex_unlock(&p->lock);
}

void example_present_capture(example_present *p, unsigned char *rgba, int width, int height, int *done) {
  p->capture = rgba, p->capture_width = width, p->capture_height = height, p->capture_done = done;
}

static koi_result present_frame(example_present *p, frame_draw *f) {
  switch (p->kind) {
#if defined(__APPLE__) && defined(KOI_METAL)
  case EXAMPLE_PRESENT_METAL: {
    pthread_mutex_lock(&p->lock);
    double scale = p->scale;
    pthread_mutex_unlock(&p->lock);
    unsigned char *capture = p->capture;
    f->result = KOI_SUCCESS;
    int shown = example_present__metal_frame(p->layer, p->queue, f->width, f->height, scale, metal_encode, f, capture);
    p->shown_width = f->width, p->shown_height = f->height;
    if (capture != NULL && shown > 0) {
      for (size_t i = 0; i < (size_t)f->width * (size_t)f->height * 4u; i += 4u) { /* (BGRA to RGBA) */
        unsigned char t = capture[i];
        capture[i] = capture[i + 2u], capture[i + 2u] = t;
      }
      p->capture_done[0] = 1;
    }
    return f->result;
  }
#endif
#ifdef KOI_WEBGPU
  case EXAMPLE_PRESENT_WEBGPU: return webgpu_frame(p, f);
#endif
#ifdef KOI_VULKAN
  case EXAMPLE_PRESENT_VULKAN: return vulkan_frame(p, f);
#endif
#ifdef KOI_GLES30
  case EXAMPLE_PRESENT_GL: return gl_frame(p, f);
#endif
  default: return KOI_ERROR_UNSUPPORTED;
  }
}

koi_result example_present_frame(example_present *p, example_present_draw draw, void *user) {
  frame_draw f = {draw, user, 0, 0, KOI_SUCCESS};
  example_present_size(p, &f.width, &f.height);
  if (f.width <= 0 || f.height <= 0) return KOI_SUCCESS;
  /* (a capture of another size: not this frame) */
  unsigned char *capture = p->capture;
  if (capture != NULL && (f.width != p->capture_width || f.height != p->capture_height)) p->capture = NULL;
  koi_result r = present_frame(p, &f);
  if (p->capture != NULL && p->capture_done[0]) p->capture = NULL;
  else p->capture = capture;
  return r;
}
