/* The WebGPU API (koiw_): what WebGPU has beyond the generic API.
 *
 *  1. Inline WGSL: a kernel counts bits with WGSL's countOneBits, and adds
 *     with subgroup operations where the device has them.
 *  2. Multisampling: a triangle drawn into a 4x multisampled koiw_texture,
 *     resolved into a single-sampled one, so its edges are smooth (written
 *     as image.ppm if a file name is given).
 *  3. WebGPU's own handles: the context's WGPUDevice, used with webgpu.h.
 *
 * Runs natively (Dawn on Vulkan, Metal or D3D12) and in the browser:
 *   make CC=koicc && make run */
#include <koi.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>

#define CHECK(call)                                                                                              \
  do {                                                                                                           \
    koi_result r_ = (call);                                                                                      \
    if (r_ != KOI_SUCCESS) {                                                                                     \
      fprintf(stderr, "%s:%d: %s: %s\n", __FILE__, __LINE__, koi_result_name(r_), koi_get_error_string());       \
      exit(1);                                                                                                   \
    }                                                                                                            \
  } while (0)

/* ---- 1. inline WGSL and subgroups */
__koiw_device__ static unsigned bits(unsigned x) {
  unsigned r = 0; /* set by the WGSL */
  koiw_wgsl("$r = countOneBits($x);");
  return r;
}

__koiw_compute__ koi_workgroup_size(64, 1, 1)
void count_bits(const unsigned *in, unsigned *out, unsigned *total) {
  unsigned i = koi_global_id.x;
  out[i] = bits(in[i]);
  if (i == 0) total[0] = 0u;
}

/* One sum per subgroup, added up by its first invocation. */
__koiw_compute__ koi_workgroup_size(64, 1, 1)
void sum_bits(const unsigned *counts, _Atomic unsigned *total) {
  unsigned s = koi_subgroup_add(counts[koi_global_id.x]);
  if (koi_subgroup_invocation_id == 0) atomic_fetch_add_explicit(total, s, memory_order_relaxed);
}

/* ---- 2. a triangle */
__koiw_vertex__ koi_f32_4 corner(void) {
  unsigned i = koi_vertex_index;
  return koi_f32_4_make(i == 0 ? 0.0f : i == 1 ? -0.8f : 0.8f, i == 0 ? 0.8f : -0.8f, 0.0f, 1.0f);
}
__koiw_fragment__ koi_f32_4 orange(koi_f32_4 pos) {
  (void)pos;
  return koi_f32_4_make(1.0f, 0.5f, 0.0f, 1.0f);
}

int main(int argc, char **argv) {
  koi_context *ctx;
  CHECK(koiw_init(&ctx));

  /* 3. The device is WebGPU's: ask it for its adapter's name. */
  WGPUAdapterInfo info = WGPU_ADAPTER_INFO_INIT;
  if (wgpuDeviceGetAdapterInfo(koiw_context_get_device(ctx), &info) == WGPUStatus_Success) {
    printf("webgpu: %.*s\n", (int)info.device.length, info.device.data);
    wgpuAdapterInfoFreeMembers(info);
  }

  /* 1. */
  enum { N = 1024 };
  static unsigned in[N], counts[N];
  unsigned want = 0;
  for (unsigned i = 0; i < N; ++i) {
    in[i] = i * 2654435761u;
    want += (unsigned)__builtin_popcount(in[i]);
  }
  koi_dptr(unsigned) din, dcounts, dtotal;
  CHECK(koi_malloc(&din, sizeof in));
  CHECK(koi_malloc(&dcounts, sizeof counts));
  CHECK(koi_malloc(&dtotal, sizeof(unsigned)));
  CHECK(koi_memcpy(din, in, sizeof in));
  CHECK(koiw_launch(count_bits, koi_dim3_make(N / 64, 1, 1), din, dcounts, dtotal));
  unsigned total = 0;
  if (koi_device_has(KOI_FEATURE_SUBGROUPS)) {
    CHECK(koiw_launch(sum_bits, koi_dim3_make(N / 64, 1, 1), dcounts, (koi_dptr(void))dtotal));
    CHECK(koi_memcpy(&total, dtotal, sizeof total));
  } else { /* add them up on the host */
    CHECK(koi_memcpy(counts, dcounts, sizeof counts));
    for (unsigned i = 0; i < N; ++i) total += counts[i];
  }
  if (total != want) {
    printf("webgpu: %u bits, expected %u\n", total, want);
    return 1;
  }
  printf("webgpu: %u bits set%s\n", total, koi_device_has(KOI_FEATURE_SUBGROUPS) ? " (summed by subgroups)" : "");

  /* 2. */
  enum { W = 64, H = 64 };
  koiw_texture ms, rt;
  CHECK(koiw_texture_create(&(koiw_texture_desc){.width = W, .height = H, .format = WGPUTextureFormat_RGBA8Unorm,
                                                 .sample_count = 4},
                            &ms));
  CHECK(koiw_texture_create(&(koiw_texture_desc){.width = W, .height = H, .format = WGPUTextureFormat_RGBA8Unorm}, &rt));
  CHECK(koiw_texture_clear(ms.view, (WGPUColor){0, 0, 0, 1}));
  CHECK(koiw_draw(corner, orange,
                  koiw_draw_config(.color = {{.view = ms.view, .resolve_view = rt.view, .discard = 1}}, .vertex_count = 3),
                  (), ()));
  static unsigned char img[W * H * 4];
  CHECK(koiw_texture_read(img, rt, NULL, 0, 0));
  int smooth = 0; /* pixels on the left edge between black and orange */
  for (int y = 0; y < H; ++y)
    for (int x = 0; x < W / 2; ++x) {
      int r = img[(y * W + x) * 4];
      smooth += r > 0 && r < 255;
    }
  const unsigned char *center = img + ((H / 2) * W + W / 2) * 4;
  if (center[0] != 255 || center[1] < 126 || center[1] > 129 || smooth < 8) {
    printf("webgpu: unexpected pixels (%d smooth)\n", smooth);
    return 1;
  }
  if (argc > 1) {
    FILE *f = fopen(argv[1], "wb");
    if (!f) { perror(argv[1]); return 1; }
    fprintf(f, "P6\n%d %d\n255\n", W, H);
    for (int i = 0; i < W * H; ++i) fwrite(img + 4 * i, 1, 3, f);
    fclose(f);
  }
  printf("webgpu: a 4x multisampled triangle, %d edge pixels blended\n", smooth);

  printf("webgpu: ok\n");
  CHECK(koiw_texture_destroy(ms));
  CHECK(koiw_texture_destroy(rt));
  CHECK(koi_free(din));
  CHECK(koi_free(dcounts));
  CHECK(koi_free(dtotal));
  koi_context_destroy(ctx);
  return 0;
}
