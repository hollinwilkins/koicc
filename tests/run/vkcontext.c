/* koiv_context_create on the program's own Vulkan instance and device, made
 * as a windowing program makes them: the instance with VK_KHR_surface (and
 * VK_EXT_metal_surface or the platform's, where listed) and, on MoltenVK,
 * portability enumeration; the device with VK_KHR_swapchain where listed,
 * VK_KHR_portability_subset where listed, and only the features
 * koiv_context_create documents. A kernel runs on it. (Vulkan suites only.) */
#include "koitest.h"
#include <stdlib.h>
#include <string.h>

__compute__ koi_workgroup_size(64, 1, 1)
void vkc_scale(float *y, const float *x, float a, int n) {
  int i = koi_global_id.x;
  if (i < n) y[i] = a * x[i] + 1.0f;
}

/* A texture parameter (push descriptors), and a draw's shaders. */
__compute__ koi_workgroup_size(1, 1, 1) void vkc_load(koi_texture2d t, float *out) {
  out[0] = koi_texture2d_load(t, koi_i32_2_make(1, 0), 0).x;
}
__compute__ koi_workgroup_size(1, 1, 1) void vkc_load_array(koi_texture2d_array t, float *out) {
  out[0] = koi_texture2d_array_load(t, koi_i32_2_make(2, 0), 0, 0).x;
  out[1] = (float)koi_texture2d_array_num_layers(t);
}
typedef struct VkcTarget {
  unsigned v;
} VkcTarget;
__vertex__ koi_f32_4 vkc_full_vs(void) {
  unsigned i = koi_vertex_index;
  return koi_f32_4_make(i == 1u ? 3.0f : -1.0f, i == 2u ? 3.0f : -1.0f, 0.0f, 1.0f);
}
__fragment__ VkcTarget vkc_const_fs(koi_f32_4 pos, unsigned v) {
  VkcTarget t;
  t.v = v + (unsigned)pos.x;
  return t;
}

#ifdef KOI_VULKAN
static int vkc_listed(const VkExtensionProperties *e, uint32_t n, const char *name) {
  for (uint32_t i = 0; i < n; ++i)
    if (!strcmp(e[i].extensionName, name)) return 1;
  return 0;
}
#endif

void test_vkcontext_program_device(void) {
#ifndef KOI_VULKAN
  TEST_IGNORE_MESSAGE("no Vulkan in this build");
#else
  if (!koitest_vulkan()) TEST_IGNORE_MESSAGE("Vulkan suites only");
  void *lib = koitest_vulkan_loader();
  TEST_ASSERT_NOT_NULL_MESSAGE(lib, "the Vulkan loader");
  PFN_vkGetInstanceProcAddr gipa = (PFN_vkGetInstanceProcAddr)dlsym(lib, "vkGetInstanceProcAddr");
  TEST_ASSERT_NOT_NULL(gipa);
#  define VKC_I(inst, name) PFN_##name name = (PFN_##name)gipa(inst, #name)
  VKC_I(NULL, vkCreateInstance);
  VKC_I(NULL, vkEnumerateInstanceExtensionProperties);

  /* The instance: surfaces (as a windowing program has) and portability. */
  uint32_t n = 0;
  CHECK(vkEnumerateInstanceExtensionProperties(NULL, &n, NULL) == VK_SUCCESS);
  VkExtensionProperties *ie = malloc((n ? n : 1) * sizeof *ie);
  CHECK(vkEnumerateInstanceExtensionProperties(NULL, &n, ie) == VK_SUCCESS);
  const char *iexts[4];
  uint32_t ni = 0;
  VkInstanceCreateInfo ii = {.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
  if (vkc_listed(ie, n, "VK_KHR_surface")) iexts[ni++] = "VK_KHR_surface";
  if (vkc_listed(ie, n, "VK_EXT_metal_surface")) iexts[ni++] = "VK_EXT_metal_surface";
  if (vkc_listed(ie, n, VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME)) {
    iexts[ni++] = VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME;
    ii.flags |= VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR;
  }
  free(ie);
  VkApplicationInfo app = {VK_STRUCTURE_TYPE_APPLICATION_INFO, NULL, "vkcontext", 1, NULL, 0, VK_API_VERSION_1_3};
  ii.pApplicationInfo = &app;
  ii.enabledExtensionCount = ni;
  ii.ppEnabledExtensionNames = iexts;
  VkInstance inst;
  CHECK(vkCreateInstance(&ii, NULL, &inst) == VK_SUCCESS);
  VKC_I(inst, vkDestroyInstance);
  VKC_I(inst, vkEnumeratePhysicalDevices);
  VKC_I(inst, vkGetPhysicalDeviceProperties);
  VKC_I(inst, vkGetPhysicalDeviceQueueFamilyProperties);
  VKC_I(inst, vkEnumerateDeviceExtensionProperties);
  VKC_I(inst, vkCreateDevice);
  VKC_I(inst, vkDestroyDevice);
  VKC_I(inst, vkDeviceWaitIdle);

  /* A Vulkan 1.3 device: the CPU one in the cpu suites (KOI_ADAPTER=cpu). */
  const char *sel = getenv("KOI_ADAPTER");
  int want_cpu = sel && !strcmp(sel, "cpu");
  VkPhysicalDevice pds[16], pd = VK_NULL_HANDLE;
  uint32_t np = 16;
  vkEnumeratePhysicalDevices(inst, &np, pds);
  for (uint32_t i = 0; i < np; ++i) {
    VkPhysicalDeviceProperties p;
    vkGetPhysicalDeviceProperties(pds[i], &p);
    if (p.apiVersion < VK_API_VERSION_1_3) continue;
    int cpu = p.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU;
    if (cpu == want_cpu) {
      pd = pds[i];
      break;
    }
    if (!pd) pd = pds[i];
  }
  TEST_ASSERT_NOT_NULL_MESSAGE(pd, "a Vulkan 1.3 device");
  VkQueueFamilyProperties qp[16];
  uint32_t nq = 16, qf = ~0u;
  vkGetPhysicalDeviceQueueFamilyProperties(pd, &nq, qp);
  for (uint32_t i = 0; i < nq && qf == ~0u; ++i)
    if ((qp[i].queueFlags & (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT)) == (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT))
      qf = i;
  CHECK(qf != ~0u);

  /* The device: a swapchain and the portability subset where listed, and
   * the features koiv_context_create needs. */
  uint32_t nd = 0;
  CHECK(vkEnumerateDeviceExtensionProperties(pd, NULL, &nd, NULL) == VK_SUCCESS);
  VkExtensionProperties *de = malloc((nd ? nd : 1) * sizeof *de);
  CHECK(vkEnumerateDeviceExtensionProperties(pd, NULL, &nd, de) == VK_SUCCESS);
  const char *dexts[2];
  uint32_t ndx = 0;
  if (vkc_listed(de, nd, "VK_KHR_swapchain")) dexts[ndx++] = "VK_KHR_swapchain";
  if (vkc_listed(de, nd, "VK_KHR_portability_subset")) dexts[ndx++] = "VK_KHR_portability_subset";
  free(de);
  VkPhysicalDeviceVulkan13Features f13 = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
                                          .shaderZeroInitializeWorkgroupMemory = VK_TRUE};
  VkPhysicalDeviceVulkan12Features f12 = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
                                          .pNext = &f13,
                                          .bufferDeviceAddress = VK_TRUE,
                                          .timelineSemaphore = VK_TRUE,
                                          .scalarBlockLayout = VK_TRUE,
                                          .shaderInt8 = VK_TRUE,
                                          .storageBuffer8BitAccess = VK_TRUE};
  VkPhysicalDeviceVulkan11Features f11 = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES,
                                          .pNext = &f12,
                                          .storageBuffer16BitAccess = VK_TRUE};
  VkPhysicalDeviceFeatures2 f2 = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, .pNext = &f11};
  f2.features.shaderInt16 = VK_TRUE;
  f2.features.shaderInt64 = VK_TRUE;
  float prio = 1.0f;
  VkDeviceQueueCreateInfo qi = {VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, NULL, 0, qf, 1, &prio};
  VkDeviceCreateInfo di = {.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
                           .pNext = &f2,
                           .queueCreateInfoCount = 1,
                           .pQueueCreateInfos = &qi,
                           .enabledExtensionCount = ndx,
                           .ppEnabledExtensionNames = dexts};
  VkDevice dev;
  CHECK(vkCreateDevice(pd, &di, NULL, &dev) == VK_SUCCESS);

  /* Koi on it: a kernel, and the context's device and queue. */
  koi_context *shared = koi_get_context(), *c = NULL;
  OK(koiv_context_create(inst, pd, dev, qf, &c));
  koi_set_context(c);
  CHECK(koiv_context_get_device(c) == dev);
  uint32_t fam = ~0u;
  OK(koiv_context_get_queue(c, NULL, &fam));
  CHECK(fam == qf);
  enum { N = 300 };
  static float hx[N], hy[N];
  for (int i = 0; i < N; ++i) hx[i] = (float)i;
  koi_dptr(float) dx, dy;
  OK(koi_malloc(&dx, sizeof hx));
  OK(koi_malloc(&dy, sizeof hy));
  OK(koi_memcpy(dx, hx, sizeof hx));
  OK(koi_launch(vkc_scale, koi_dim3_make((N + 63) / 64, 1, 1), dy, dx, 2.0f, N));
  OK(koi_memcpy(hy, dy, sizeof hy));
  for (int i = 0; i < N; ++i) CHECK(hy[i] == 2.0f * i + 1.0f);
  OK(koi_free(dx));
  OK(koi_free(dy));
  OK(koi_device_synchronize());
  koi_context_destroy(c);
  koi_set_context(shared);
  vkDeviceWaitIdle(dev);
  vkDestroyDevice(dev, NULL);
  vkDestroyInstance(inst, NULL);
#  undef VKC_I
#endif
}

/* koiv_device_config_get's extensions and features on the program's device
 * (with its own swapchain), told to koiv_context_create2: texture
 * parameters work (VK_KHR_push_descriptor), and koi_draw renders into a
 * koiv_texture Koi didn't make (koi_texture_from_koiv: its format and size
 * come from the koiv_texture). Koi submits on the queue it is given (the
 * family's second where it has two, as an engine's graphics queue may be). */
void test_vkcontext_device_config(void) {
#ifndef KOI_VULKAN
  TEST_IGNORE_MESSAGE("no Vulkan in this build");
#else
  if (!koitest_vulkan()) TEST_IGNORE_MESSAGE("Vulkan suites only");
  void *lib = koitest_vulkan_loader();
  TEST_ASSERT_NOT_NULL_MESSAGE(lib, "the Vulkan loader");
  PFN_vkGetInstanceProcAddr gipa = (PFN_vkGetInstanceProcAddr)dlsym(lib, "vkGetInstanceProcAddr");
  TEST_ASSERT_NOT_NULL(gipa);
#  define VKC_I(inst, name) PFN_##name name = (PFN_##name)gipa(inst, #name)
  VKC_I(NULL, vkCreateInstance);
  VKC_I(NULL, vkEnumerateInstanceExtensionProperties);
  uint32_t n = 0;
  CHECK(vkEnumerateInstanceExtensionProperties(NULL, &n, NULL) == VK_SUCCESS);
  VkExtensionProperties *ie = malloc((n ? n : 1) * sizeof *ie);
  CHECK(vkEnumerateInstanceExtensionProperties(NULL, &n, ie) == VK_SUCCESS);
  const char *iexts[2];
  uint32_t ni = 0;
  VkInstanceCreateInfo ii = {.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
  if (vkc_listed(ie, n, "VK_KHR_surface")) iexts[ni++] = "VK_KHR_surface";
  if (vkc_listed(ie, n, VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME)) {
    iexts[ni++] = VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME;
    ii.flags |= VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR;
  }
  free(ie);
  VkApplicationInfo app = {VK_STRUCTURE_TYPE_APPLICATION_INFO, NULL, "vkcontext", 1, NULL, 0, VK_API_VERSION_1_3};
  ii.pApplicationInfo = &app;
  ii.enabledExtensionCount = ni;
  ii.ppEnabledExtensionNames = iexts;
  VkInstance inst;
  CHECK(vkCreateInstance(&ii, NULL, &inst) == VK_SUCCESS);
  VKC_I(inst, vkDestroyInstance);
  VKC_I(inst, vkEnumeratePhysicalDevices);
  VKC_I(inst, vkGetPhysicalDeviceProperties);
  VKC_I(inst, vkGetPhysicalDeviceQueueFamilyProperties);
  VKC_I(inst, vkEnumerateDeviceExtensionProperties);
  VKC_I(inst, vkCreateDevice);
  VKC_I(inst, vkDestroyDevice);
  VKC_I(inst, vkDeviceWaitIdle);
  const char *sel = getenv("KOI_ADAPTER");
  int want_cpu = sel && !strcmp(sel, "cpu");
  VkPhysicalDevice pds[16], pd = VK_NULL_HANDLE;
  uint32_t np = 16;
  vkEnumeratePhysicalDevices(inst, &np, pds);
  for (uint32_t i = 0; i < np; ++i) {
    VkPhysicalDeviceProperties p;
    vkGetPhysicalDeviceProperties(pds[i], &p);
    if (p.apiVersion < VK_API_VERSION_1_3) continue;
    if ((p.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU) == want_cpu) {
      pd = pds[i];
      break;
    }
    if (!pd) pd = pds[i];
  }
  TEST_ASSERT_NOT_NULL_MESSAGE(pd, "a Vulkan 1.3 device");
  VkQueueFamilyProperties qp[16];
  uint32_t nq = 16, qf = ~0u;
  vkGetPhysicalDeviceQueueFamilyProperties(pd, &nq, qp);
  for (uint32_t i = 0; i < nq && qf == ~0u; ++i)
    if ((qp[i].queueFlags & (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT)) == (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT))
      qf = i;
  CHECK(qf != ~0u);

  /* Koi's extensions and features, plus the program's swapchain. */
  koiv_device_config *cfg = malloc(sizeof *cfg);
  OK(koiv_device_config_get(inst, pd, cfg));
  const char *dexts[16];
  uint32_t ndx = 0;
  int push = 0;
  for (uint32_t i = 0; i < cfg->extension_count; ++i) {
    dexts[ndx++] = cfg->extensions[i];
    push |= !strcmp(cfg->extensions[i], VK_KHR_PUSH_DESCRIPTOR_EXTENSION_NAME);
  }
  uint32_t nd = 0;
  CHECK(vkEnumerateDeviceExtensionProperties(pd, NULL, &nd, NULL) == VK_SUCCESS);
  VkExtensionProperties *de = malloc((nd ? nd : 1) * sizeof *de);
  CHECK(vkEnumerateDeviceExtensionProperties(pd, NULL, &nd, de) == VK_SUCCESS);
  if (vkc_listed(de, nd, "VK_KHR_swapchain")) dexts[ndx++] = "VK_KHR_swapchain";
  free(de);
  float prio[2] = {1.0f, 1.0f};
  uint32_t nqueues = qp[qf].queueCount >= 2 ? 2 : 1;
  VkDeviceQueueCreateInfo qi = {VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, NULL, 0, qf, nqueues, prio};
  VkDeviceCreateInfo di = {.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
                           .pNext = &cfg->features,
                           .queueCreateInfoCount = 1,
                           .pQueueCreateInfos = &qi,
                           .enabledExtensionCount = ndx,
                           .ppEnabledExtensionNames = dexts};
  VkDevice dev;
  CHECK(vkCreateDevice(pd, &di, NULL, &dev) == VK_SUCCESS);
  koi_context *shared = koi_get_context(), *c = NULL;
  VKC_I(inst, vkGetDeviceQueue);
  VkQueue q = VK_NULL_HANDLE, got_q = VK_NULL_HANDLE;
  vkGetDeviceQueue(dev, qf, nqueues - 1, &q);
  koiv_context_options o = {ndx, dexts, &cfg->features, 0, q};
  OK(koiv_context_create2(inst, pd, dev, qf, &o, &c));
  uint32_t got_qf = ~0u;
  OK(koiv_context_get_queue(c, &got_q, &got_qf));
  CHECK(got_q == q && got_qf == qf);
  koi_set_context(c);

  /* A texture parameter. */
  if (push) {
    koi_texture *t;
    OK(koi_texture_create(koi_texture_desc(.format = KOI_FORMAT_R32_FLOAT, .width = 4, .height = 1), &t));
    float row[4] = {1.0f, 2.5f, 3.0f, 4.0f}, got = 0;
    OK(koi_texture_write(t, 0, 0, row, 0));
    koi_dptr(float) out;
    OK(koi_malloc(&out, sizeof got));
    OK(koi_launch(vkc_load, koi_dim3_make(1, 1, 1), t, out));
    OK(koi_memcpy(&got, out, sizeof got));
    TEST_ASSERT_EQUAL_FLOAT(2.5f, got);
    OK(koi_free(out));
    koi_texture_destroy(t);

    /* A program's 1-layer image, wrapped with its 2D view, given to a 2D
     * array parameter: Koi makes a 2D-array view of it (twice: the second
     * launch reuses the view). */
    koiv_texture img, prog;
    OK(koiv_texture_create(koiv_texture_desc(.format = VK_FORMAT_R32_SFLOAT, .width = 4, .height = 1), &img));
    OK(koiv_texture_write(&img, 0, 0, row, 0));
    prog = img;
    prog.koi_internal = NULL;
    koi_texture *pw;
    OK(koi_texture_from_koiv(&prog, &pw));
    koi_dptr(float) out2;
    float got2[2] = {0};
    OK(koi_malloc(&out2, sizeof got2));
    for (int i = 0; i < 2; ++i) {
      OK(koi_launch(vkc_load_array, koi_dim3_make(1, 1, 1), pw, out2));
      OK(koi_memcpy(got2, out2, sizeof got2));
      TEST_ASSERT_EQUAL_FLOAT(3.0f, got2[0]);
      TEST_ASSERT_EQUAL_FLOAT(1.0f, got2[1]);
    }
    OK(koi_free(out2));
    koi_texture_destroy(pw);
    koiv_texture_destroy(&img);
  }

  /* A draw into a texture Koi didn't make (the koiv_texture's view, format
   * and size only). */
  enum { W = 8, H = 4 };
  koiv_texture own, theirs;
  OK(koiv_texture_create(koiv_texture_desc(.format = VK_FORMAT_R32_UINT, .width = W, .height = H), &own));
  theirs = own;
  theirs.koi_internal = NULL;
  koi_texture *w;
  OK(koi_texture_from_koiv(&theirs, &w));
  OK(koi_draw(vkc_full_vs, vkc_const_fs, koi_draw_config(.color = {{w}}, .vertex_count = 3), (), (70u)));
  unsigned px[W * H];
  OK(koiv_texture_read(&own, 0, 0, px, 0));
  for (int i = 0; i < W * H; ++i) TEST_ASSERT_EQUAL_UINT32(70u + (unsigned)(i % W), px[i]);
  /* A layer the texture lacks. */
  CHECK(koi_draw(vkc_full_vs, vkc_const_fs, koi_draw_config(.color = {{w, .layer = 1}}, .vertex_count = 3), (), (1u)) ==
        KOI_ERROR_INVALID_VALUE);
  koi_texture_destroy(w);
  koiv_texture_destroy(&own);
  OK(koi_device_synchronize());
  koi_context_destroy(c);
  koi_set_context(shared);
  free(cfg);
  vkDeviceWaitIdle(dev);
  vkDestroyDevice(dev, NULL);
  vkDestroyInstance(inst, NULL);
#  undef VKC_I
#endif
}
