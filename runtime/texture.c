/* texture.c - textures, samplers and texture copies. */
#include "rt.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CW__ROUND_UP(x, a) (((x) + (a) - 1) / (a) * (a))

/* ------------------------------------------------------------- formats */
/* Every WebGPU texture format with a fixed block layout. renderable and
 * storage are the core (featureless) capabilities, used for default usages;
 * names are WebGPU's (WGSL texel format names for storage formats). */
#define CW__FMT(e, n, b, bw, bh, k, r, s, d) {WGPUTextureFormat_##e, n, b, bw, bh, k, r, s, d}
#define CW__FMT_F(e, n, b, bw, bh) CW__FMT(e, n, b, bw, bh, 'f', 0, 0, 0)
static const cw__format cw__formats[] = {
    CW__FMT(R8Unorm, "r8unorm", 1, 1, 1, 'f', 1, 0, 0),
    CW__FMT(R8Snorm, "r8snorm", 1, 1, 1, 'f', 0, 0, 0),
    CW__FMT(R8Uint, "r8uint", 1, 1, 1, 'i', 1, 0, 0),
    CW__FMT(R8Sint, "r8sint", 1, 1, 1, 's', 1, 0, 0),
    CW__FMT(R16Unorm, "r16unorm", 2, 1, 1, 'f', 0, 0, 0),
    CW__FMT(R16Snorm, "r16snorm", 2, 1, 1, 'f', 0, 0, 0),
    CW__FMT(R16Uint, "r16uint", 2, 1, 1, 'i', 1, 0, 0),
    CW__FMT(R16Sint, "r16sint", 2, 1, 1, 's', 1, 0, 0),
    CW__FMT(R16Float, "r16float", 2, 1, 1, 'f', 1, 0, 0),
    CW__FMT(RG8Unorm, "rg8unorm", 2, 1, 1, 'f', 1, 0, 0),
    CW__FMT(RG8Snorm, "rg8snorm", 2, 1, 1, 'f', 0, 0, 0),
    CW__FMT(RG8Uint, "rg8uint", 2, 1, 1, 'i', 1, 0, 0),
    CW__FMT(RG8Sint, "rg8sint", 2, 1, 1, 's', 1, 0, 0),
    CW__FMT(R32Float, "r32float", 4, 1, 1, 'u', 1, 1, 0),
    CW__FMT(R32Uint, "r32uint", 4, 1, 1, 'i', 1, 1, 0),
    CW__FMT(R32Sint, "r32sint", 4, 1, 1, 's', 1, 1, 0),
    CW__FMT(RG16Unorm, "rg16unorm", 4, 1, 1, 'f', 0, 0, 0),
    CW__FMT(RG16Snorm, "rg16snorm", 4, 1, 1, 'f', 0, 0, 0),
    CW__FMT(RG16Uint, "rg16uint", 4, 1, 1, 'i', 1, 0, 0),
    CW__FMT(RG16Sint, "rg16sint", 4, 1, 1, 's', 1, 0, 0),
    CW__FMT(RG16Float, "rg16float", 4, 1, 1, 'f', 1, 0, 0),
    CW__FMT(RGBA8Unorm, "rgba8unorm", 4, 1, 1, 'f', 1, 1, 0),
    CW__FMT(RGBA8UnormSrgb, "rgba8unorm-srgb", 4, 1, 1, 'f', 1, 0, 0),
    CW__FMT(RGBA8Snorm, "rgba8snorm", 4, 1, 1, 'f', 0, 1, 0),
    CW__FMT(RGBA8Uint, "rgba8uint", 4, 1, 1, 'i', 1, 1, 0),
    CW__FMT(RGBA8Sint, "rgba8sint", 4, 1, 1, 's', 1, 1, 0),
    CW__FMT(BGRA8Unorm, "bgra8unorm", 4, 1, 1, 'f', 1, 0, 0),
    CW__FMT(BGRA8UnormSrgb, "bgra8unorm-srgb", 4, 1, 1, 'f', 1, 0, 0),
    CW__FMT(RGB10A2Uint, "rgb10a2uint", 4, 1, 1, 'i', 1, 0, 0),
    CW__FMT(RGB10A2Unorm, "rgb10a2unorm", 4, 1, 1, 'f', 1, 0, 0),
    CW__FMT(RG11B10Ufloat, "rg11b10ufloat", 4, 1, 1, 'f', 0, 0, 0),
    CW__FMT(RGB9E5Ufloat, "rgb9e5ufloat", 4, 1, 1, 'f', 0, 0, 0),
    CW__FMT(RG32Float, "rg32float", 8, 1, 1, 'u', 1, 1, 0),
    CW__FMT(RG32Uint, "rg32uint", 8, 1, 1, 'i', 1, 1, 0),
    CW__FMT(RG32Sint, "rg32sint", 8, 1, 1, 's', 1, 1, 0),
    CW__FMT(RGBA16Unorm, "rgba16unorm", 8, 1, 1, 'f', 0, 0, 0),
    CW__FMT(RGBA16Snorm, "rgba16snorm", 8, 1, 1, 'f', 0, 0, 0),
    CW__FMT(RGBA16Uint, "rgba16uint", 8, 1, 1, 'i', 1, 1, 0),
    CW__FMT(RGBA16Sint, "rgba16sint", 8, 1, 1, 's', 1, 1, 0),
    CW__FMT(RGBA16Float, "rgba16float", 8, 1, 1, 'f', 1, 1, 0),
    CW__FMT(RGBA32Float, "rgba32float", 16, 1, 1, 'u', 1, 1, 0),
    CW__FMT(RGBA32Uint, "rgba32uint", 16, 1, 1, 'i', 1, 1, 0),
    CW__FMT(RGBA32Sint, "rgba32sint", 16, 1, 1, 's', 1, 1, 0),
    CW__FMT(Stencil8, "stencil8", 1, 1, 1, 'S', 1, 0, 0),
    CW__FMT(Depth16Unorm, "depth16unorm", 2, 1, 1, 'd', 1, 0, 2),
    CW__FMT(Depth24Plus, "depth24plus", 4, 1, 1, 'd', 1, 0, 0),
    CW__FMT(Depth24PlusStencil8, "depth24plus-stencil8", 4, 1, 1, 'D', 1, 0, 0),
    CW__FMT(Depth32Float, "depth32float", 4, 1, 1, 'd', 1, 0, 4),
    CW__FMT(Depth32FloatStencil8, "depth32float-stencil8", 5, 1, 1, 'D', 1, 0, 4),
    CW__FMT_F(BC1RGBAUnorm, "bc1-rgba-unorm", 8, 4, 4),
    CW__FMT_F(BC1RGBAUnormSrgb, "bc1-rgba-unorm-srgb", 8, 4, 4),
    CW__FMT_F(BC2RGBAUnorm, "bc2-rgba-unorm", 16, 4, 4),
    CW__FMT_F(BC2RGBAUnormSrgb, "bc2-rgba-unorm-srgb", 16, 4, 4),
    CW__FMT_F(BC3RGBAUnorm, "bc3-rgba-unorm", 16, 4, 4),
    CW__FMT_F(BC3RGBAUnormSrgb, "bc3-rgba-unorm-srgb", 16, 4, 4),
    CW__FMT_F(BC4RUnorm, "bc4-r-unorm", 8, 4, 4),
    CW__FMT_F(BC4RSnorm, "bc4-r-snorm", 8, 4, 4),
    CW__FMT_F(BC5RGUnorm, "bc5-rg-unorm", 16, 4, 4),
    CW__FMT_F(BC5RGSnorm, "bc5-rg-snorm", 16, 4, 4),
    CW__FMT_F(BC6HRGBUfloat, "bc6h-rgb-ufloat", 16, 4, 4),
    CW__FMT_F(BC6HRGBFloat, "bc6h-rgb-float", 16, 4, 4),
    CW__FMT_F(BC7RGBAUnorm, "bc7-rgba-unorm", 16, 4, 4),
    CW__FMT_F(BC7RGBAUnormSrgb, "bc7-rgba-unorm-srgb", 16, 4, 4),
    CW__FMT_F(ETC2RGB8Unorm, "etc2-rgb8unorm", 8, 4, 4),
    CW__FMT_F(ETC2RGB8UnormSrgb, "etc2-rgb8unorm-srgb", 8, 4, 4),
    CW__FMT_F(ETC2RGB8A1Unorm, "etc2-rgb8a1unorm", 8, 4, 4),
    CW__FMT_F(ETC2RGB8A1UnormSrgb, "etc2-rgb8a1unorm-srgb", 8, 4, 4),
    CW__FMT_F(ETC2RGBA8Unorm, "etc2-rgba8unorm", 16, 4, 4),
    CW__FMT_F(ETC2RGBA8UnormSrgb, "etc2-rgba8unorm-srgb", 16, 4, 4),
    CW__FMT_F(EACR11Unorm, "eac-r11unorm", 8, 4, 4),
    CW__FMT_F(EACR11Snorm, "eac-r11snorm", 8, 4, 4),
    CW__FMT_F(EACRG11Unorm, "eac-rg11unorm", 16, 4, 4),
    CW__FMT_F(EACRG11Snorm, "eac-rg11snorm", 16, 4, 4),
    CW__FMT_F(ASTC4x4Unorm, "astc-4x4-unorm", 16, 4, 4),
    CW__FMT_F(ASTC4x4UnormSrgb, "astc-4x4-unorm-srgb", 16, 4, 4),
    CW__FMT_F(ASTC5x4Unorm, "astc-5x4-unorm", 16, 5, 4),
    CW__FMT_F(ASTC5x4UnormSrgb, "astc-5x4-unorm-srgb", 16, 5, 4),
    CW__FMT_F(ASTC5x5Unorm, "astc-5x5-unorm", 16, 5, 5),
    CW__FMT_F(ASTC5x5UnormSrgb, "astc-5x5-unorm-srgb", 16, 5, 5),
    CW__FMT_F(ASTC6x5Unorm, "astc-6x5-unorm", 16, 6, 5),
    CW__FMT_F(ASTC6x5UnormSrgb, "astc-6x5-unorm-srgb", 16, 6, 5),
    CW__FMT_F(ASTC6x6Unorm, "astc-6x6-unorm", 16, 6, 6),
    CW__FMT_F(ASTC6x6UnormSrgb, "astc-6x6-unorm-srgb", 16, 6, 6),
    CW__FMT_F(ASTC8x5Unorm, "astc-8x5-unorm", 16, 8, 5),
    CW__FMT_F(ASTC8x5UnormSrgb, "astc-8x5-unorm-srgb", 16, 8, 5),
    CW__FMT_F(ASTC8x6Unorm, "astc-8x6-unorm", 16, 8, 6),
    CW__FMT_F(ASTC8x6UnormSrgb, "astc-8x6-unorm-srgb", 16, 8, 6),
    CW__FMT_F(ASTC8x8Unorm, "astc-8x8-unorm", 16, 8, 8),
    CW__FMT_F(ASTC8x8UnormSrgb, "astc-8x8-unorm-srgb", 16, 8, 8),
    CW__FMT_F(ASTC10x5Unorm, "astc-10x5-unorm", 16, 10, 5),
    CW__FMT_F(ASTC10x5UnormSrgb, "astc-10x5-unorm-srgb", 16, 10, 5),
    CW__FMT_F(ASTC10x6Unorm, "astc-10x6-unorm", 16, 10, 6),
    CW__FMT_F(ASTC10x6UnormSrgb, "astc-10x6-unorm-srgb", 16, 10, 6),
    CW__FMT_F(ASTC10x8Unorm, "astc-10x8-unorm", 16, 10, 8),
    CW__FMT_F(ASTC10x8UnormSrgb, "astc-10x8-unorm-srgb", 16, 10, 8),
    CW__FMT_F(ASTC10x10Unorm, "astc-10x10-unorm", 16, 10, 10),
    CW__FMT_F(ASTC10x10UnormSrgb, "astc-10x10-unorm-srgb", 16, 10, 10),
    CW__FMT_F(ASTC12x10Unorm, "astc-12x10-unorm", 16, 12, 10),
    CW__FMT_F(ASTC12x10UnormSrgb, "astc-12x10-unorm-srgb", 16, 12, 10),
    CW__FMT_F(ASTC12x12Unorm, "astc-12x12-unorm", 16, 12, 12),
    CW__FMT_F(ASTC12x12UnormSrgb, "astc-12x12-unorm-srgb", 16, 12, 12),
};
#undef CW__FMT
#undef CW__FMT_F

const cw__format *cw__format_info(WGPUTextureFormat f) {
  for (size_t i = 0; i < sizeof cw__formats / sizeof *cw__formats; ++i)
    if (cw__formats[i].format == f) return &cw__formats[i];
  return NULL;
}
const cw__format *cw__format_by_name(const char *name) {
  if (!name || !*name) return NULL;
  for (size_t i = 0; i < sizeof cw__formats / sizeof *cw__formats; ++i)
    if (!strcmp(cw__formats[i].name, name)) return &cw__formats[i];
  return NULL;
}

/* The device feature a format needs, or 0. */
static WGPUFeatureName cw__format_feature(WGPUTextureFormat f) {
  if (f >= WGPUTextureFormat_BC1RGBAUnorm && f <= WGPUTextureFormat_BC7RGBAUnormSrgb)
    return WGPUFeatureName_TextureCompressionBC;
  if (f >= WGPUTextureFormat_ETC2RGB8Unorm && f <= WGPUTextureFormat_EACRG11Snorm)
    return WGPUFeatureName_TextureCompressionETC2;
  if (f >= WGPUTextureFormat_ASTC4x4Unorm && f <= WGPUTextureFormat_ASTC12x12UnormSrgb)
    return WGPUFeatureName_TextureCompressionASTC;
  if (f == WGPUTextureFormat_Depth32FloatStencil8) return WGPUFeatureName_Depth32FloatStencil8;
  switch (f) {
  case WGPUTextureFormat_R16Unorm: case WGPUTextureFormat_RG16Unorm: case WGPUTextureFormat_RGBA16Unorm:
  case WGPUTextureFormat_R16Snorm: case WGPUTextureFormat_RG16Snorm: case WGPUTextureFormat_RGBA16Snorm:
    return WGPUFeatureName_TextureFormatsTier1;
  default: return (WGPUFeatureName)0;
  }
}

static int cw__format_supported(cw_context *c, WGPUTextureFormat f, const char **feat) {
  WGPUFeatureName need = cw__format_feature(f);
  if (!need || wgpuDeviceHasFeature(c->device, need)) return 1;
  if (need == WGPUFeatureName_TextureFormatsTier1 &&
      (f == WGPUTextureFormat_R16Unorm || f == WGPUTextureFormat_RG16Unorm || f == WGPUTextureFormat_RGBA16Unorm) &&
      wgpuDeviceHasFeature(c->device, WGPUFeatureName_Unorm16TextureFormats))
    return 1;
  *feat = need == WGPUFeatureName_TextureCompressionBC     ? "texture-compression-bc"
          : need == WGPUFeatureName_TextureCompressionETC2 ? "texture-compression-etc2"
          : need == WGPUFeatureName_TextureCompressionASTC ? "texture-compression-astc"
          : need == WGPUFeatureName_Depth32FloatStencil8   ? "depth32float-stencil8"
                                                           : "texture-formats-tier1";
  return 0;
}

static const char *cw__fmt_name(WGPUTextureFormat f) {
  const cw__format *i = cw__format_info(f);
  return i ? i->name : "this format";
}

/* ------------------------------------------------------------- textures */
static void cw__link_texture(cw_context *c, struct cw__texture *t) {
  t->next = c->textures;
  c->textures = t;
}

static void cw__release_texture(struct cw__texture *t) {
  for (unsigned i = 0; i < t->nviews; ++i) wgpuTextureViewRelease(t->views[i].view);
  if (t->owned) wgpuTextureDestroy(t->tex);
  wgpuTextureRelease(t->tex);
  free(t);
}

cw_result cw_texture_create(const cw_texture_desc *d, cw_texture *out) {
  cw_result r = CW_SUCCESS;
  cw_context *c = cw__current(&r);
  if (!c) return r;
  CW__NEED_GPU(c, "textures");
  if (!d || !out) return cw__fail(CW_ERROR_INVALID_VALUE, "cw_texture_create: desc and out must not be NULL");
  *out = NULL;
  if (!d->width) return cw__fail(CW_ERROR_INVALID_VALUE, "cw_texture_create: width is 0");
  const char *feat = NULL;
  pthread_mutex_lock(&c->lock);
  if (!cw__format_supported(c, d->format, &feat)) {
    pthread_mutex_unlock(&c->lock);
    return cw__fail(CW_ERROR_UNSUPPORTED, "cw_texture_create: %s needs the %s feature, which the device lacks",
                   cw__fmt_name(d->format), feat);
  }
  const cw__format *f = cw__format_info(d->format);
  WGPUTextureDescriptor td = WGPU_TEXTURE_DESCRIPTOR_INIT;
  td.label = CW__SV(d->label ? d->label : "cwua texture");
  td.dimension = d->dimension ? d->dimension : WGPUTextureDimension_2D;
  td.size.width = d->width;
  td.size.height = td.dimension == WGPUTextureDimension_1D ? 1 : d->height ? d->height : 1;
  td.size.depthOrArrayLayers = d->depth_or_layers ? d->depth_or_layers : 1;
  td.mipLevelCount = d->mip_levels ? d->mip_levels : 1;
  td.sampleCount = d->sample_count ? d->sample_count : 1;
  td.format = d->format;
  td.viewFormatCount = d->view_format_count;
  td.viewFormats = d->view_formats;
  td.usage = d->usage;
  if (!td.usage) {
    if (td.sampleCount > 1) td.usage = WGPUTextureUsage_TextureBinding | WGPUTextureUsage_RenderAttachment;
    else {
      td.usage = WGPUTextureUsage_TextureBinding | WGPUTextureUsage_CopySrc | WGPUTextureUsage_CopyDst;
      if (f && f->renderable && td.dimension != WGPUTextureDimension_1D) td.usage |= WGPUTextureUsage_RenderAttachment;
      if (f && (f->storage || (d->format == WGPUTextureFormat_BGRA8Unorm &&
                               wgpuDeviceHasFeature(c->device, WGPUFeatureName_BGRA8UnormStorage))))
        td.usage |= WGPUTextureUsage_StorageBinding;
    }
  }
  struct cw__texture *t = calloc(1, sizeof *t);
  if (!t) {
    pthread_mutex_unlock(&c->lock);
    return cw__fail(CW_ERROR_OUT_OF_MEMORY, "out of host memory");
  }
  cw__push_scope(c);
  t->tex = wgpuDeviceCreateTexture(c->device, &td);
  r = cw__pop_scope_now(c, CW_ERROR_VALIDATION, "cw_texture_create");
  if (r != CW_SUCCESS) {
    if (t->tex) wgpuTextureRelease(t->tex);
    free(t);
    pthread_mutex_unlock(&c->lock);
    return r;
  }
  t->ctx = c;
  t->owned = 1;
  t->format = td.format;
  t->dim = td.dimension;
  t->width = td.size.width;
  t->height = td.size.height;
  t->depth_or_layers = td.size.depthOrArrayLayers;
  t->mip_count = td.mipLevelCount;
  t->layer_count = td.dimension == WGPUTextureDimension_3D ? 1 : td.size.depthOrArrayLayers;
  t->samples = td.sampleCount;
  t->usage = td.usage;
  cw__link_texture(c, t);
  pthread_mutex_unlock(&c->lock);
  *out = t;
  return CW_SUCCESS;
}

cw_result cw_texture_wrap(WGPUTexture tex, cw_texture *out) {
  cw_result r = CW_SUCCESS;
  cw_context *c = cw__current(&r);
  if (!c) return r;
  CW__NEED_GPU(c, "textures");
  if (!tex || !out) return cw__fail(CW_ERROR_INVALID_VALUE, "cw_texture_wrap: texture and out must not be NULL");
  struct cw__texture *t = calloc(1, sizeof *t);
  if (!t) return cw__fail(CW_ERROR_OUT_OF_MEMORY, "out of host memory");
  wgpuTextureAddRef(tex);
  t->tex = tex;
  t->ctx = c;
  t->format = wgpuTextureGetFormat(tex);
  t->dim = wgpuTextureGetDimension(tex);
  t->width = wgpuTextureGetWidth(tex);
  t->height = wgpuTextureGetHeight(tex);
  t->depth_or_layers = wgpuTextureGetDepthOrArrayLayers(tex);
  t->mip_count = wgpuTextureGetMipLevelCount(tex);
  t->layer_count = t->dim == WGPUTextureDimension_3D ? 1 : t->depth_or_layers;
  t->samples = wgpuTextureGetSampleCount(tex);
  t->usage = wgpuTextureGetUsage(tex);
  pthread_mutex_lock(&c->lock);
  cw__link_texture(c, t);
  pthread_mutex_unlock(&c->lock);
  *out = t;
  return CW_SUCCESS;
}

cw_result cw_texture_view(cw_texture p, const cw_texture_view_desc *d, cw_texture *out) {
  if (!p || !out) return cw__fail(CW_ERROR_INVALID_VALUE, "cw_texture_view: texture and out must not be NULL");
  cw_texture_view_desc z = {0};
  if (!d) d = &z;
  if (d->base_mip_level >= p->mip_count || (d->mip_level_count && d->mip_level_count > p->mip_count - d->base_mip_level))
    return cw__fail(CW_ERROR_INVALID_VALUE, "cw_texture_view: mip levels %u+%u exceed the texture's %u",
                   d->base_mip_level, d->mip_level_count, p->mip_count);
  if (d->base_array_layer >= p->layer_count ||
      (d->array_layer_count && d->array_layer_count > p->layer_count - d->base_array_layer))
    return cw__fail(CW_ERROR_INVALID_VALUE, "cw_texture_view: layers %u+%u exceed the texture's %u",
                   d->base_array_layer, d->array_layer_count, p->layer_count);
  struct cw__texture *t = calloc(1, sizeof *t);
  if (!t) return cw__fail(CW_ERROR_OUT_OF_MEMORY, "out of host memory");
  cw_context *c = p->ctx;
  *t = *p;
  t->nviews = 0;
  t->nchildren = 0;
  t->owned = 0;
  t->parent = p;
  wgpuTextureAddRef(t->tex);
  t->base_mip = p->base_mip + d->base_mip_level;
  t->mip_count = d->mip_level_count ? d->mip_level_count : p->mip_count - d->base_mip_level;
  t->base_layer = p->base_layer + d->base_array_layer;
  t->layer_count = d->array_layer_count ? d->array_layer_count : p->layer_count - d->base_array_layer;
  if (d->format) t->format = d->format;
  pthread_mutex_lock(&c->lock);
  p->nchildren++;
  cw__link_texture(c, t);
  pthread_mutex_unlock(&c->lock);
  *out = t;
  return CW_SUCCESS;
}

cw_result cw_texture_destroy(cw_texture t) {
  if (!t) return CW_SUCCESS;
  cw_context *c = t->ctx;
  pthread_mutex_lock(&c->lock);
  if (t->nchildren) {
    pthread_mutex_unlock(&c->lock);
    return cw__fail(CW_ERROR_INVALID_VALUE, "cw_texture_destroy: the texture still has %d view(s); destroy them first",
                   t->nchildren);
  }
  struct cw__texture **pp = &c->textures;
  while (*pp && *pp != t) pp = &(*pp)->next;
  if (!*pp) {
    pthread_mutex_unlock(&c->lock);
    return cw__fail(CW_ERROR_INVALID_VALUE, "cw_texture_destroy: unknown or already destroyed texture");
  }
  *pp = t->next;
  if (t->parent) t->parent->nchildren--;
  cw__release_texture(t);
  pthread_mutex_unlock(&c->lock);
  return CW_SUCCESS;
}

WGPUTexture cw_texture_get_texture(cw_texture t) { return t ? t->tex : NULL; }
WGPUTextureFormat cw_texture_get_format(cw_texture t) { return t ? t->format : WGPUTextureFormat_Undefined; }

void cw__free_textures(cw_context *c) {
  while (c->textures) {
    struct cw__texture *t = c->textures;
    c->textures = t->next;
    cw__release_texture(t);
  }
  while (c->samplers) {
    struct cw__sampler *s = c->samplers;
    c->samplers = s->next;
    wgpuSamplerRelease(s->sampler);
    free(s);
  }
}

WGPUTextureView cw__texture_view(cw_context *c, struct cw__texture *t, WGPUTextureViewDimension dim,
                                WGPUTextureAspect aspect, int single_mip) {
  if (!dim) {
    dim = t->dim == WGPUTextureDimension_1D   ? WGPUTextureViewDimension_1D
          : t->dim == WGPUTextureDimension_3D ? WGPUTextureViewDimension_3D
                                              : WGPUTextureViewDimension_2D;
  }
  for (unsigned i = 0; i < t->nviews; ++i)
    if (t->views[i].dim == dim && t->views[i].aspect == aspect && t->views[i].single_mip == single_mip)
      return t->views[i].view;
  WGPUTextureViewDescriptor vd = WGPU_TEXTURE_VIEW_DESCRIPTOR_INIT;
  vd.format = aspect == WGPUTextureAspect_All ? t->format : WGPUTextureFormat_Undefined;
  vd.dimension = dim;
  vd.baseMipLevel = t->base_mip;
  vd.mipLevelCount = single_mip ? 1 : t->mip_count;
  vd.baseArrayLayer = t->base_layer;
  vd.arrayLayerCount = dim == WGPUTextureViewDimension_2D || dim == WGPUTextureViewDimension_1D ||
                               dim == WGPUTextureViewDimension_3D
                           ? 1
                       : dim == WGPUTextureViewDimension_Cube ? 6
                                                              : t->layer_count;
  vd.aspect = aspect;
  cw__push_scope(c);
  WGPUTextureView v = wgpuTextureCreateView(t->tex, &vd);
  cw__pop_scope_async(c);
  if (t->nviews < sizeof t->views / sizeof *t->views) {
    cw__view *x = &t->views[t->nviews++];
    x->dim = dim;
    x->aspect = aspect;
    x->single_mip = single_mip;
    x->view = v;
  } else {
    /* Rarely more than a few kinds per texture: drop the oldest. */
    wgpuTextureViewRelease(t->views[0].view);
    memmove(t->views, t->views + 1, (t->nviews - 1) * sizeof *t->views);
    cw__view *x = &t->views[t->nviews - 1];
    x->dim = dim;
    x->aspect = aspect;
    x->single_mip = single_mip;
    x->view = v;
  }
  return v;
}

/* ------------------------------------------------------------- copies */
typedef struct {
  WGPUTexelCopyTextureInfo tex;
  WGPUExtent3D size;
  uint32_t tight_bpr, rows, layers; /* bytes per block row, block rows, images */
} cw__copy;

static cw_result cw__plan_copy(struct cw__texture *t, const cw_texture_region *rg, cw__copy *cp, const char *cw__what) {
  cw_texture_region z = {0};
  if (!rg) rg = &z;
  const cw__format *f = cw__format_info(t->format);
  if (!f) return cw__fail(CW_ERROR_UNSUPPORTED, "%s: copies of this texture format are not supported", cw__what);
  if (t->samples > 1) return cw__fail(CW_ERROR_INVALID_VALUE, "%s: multisampled textures cannot be copied", cw__what);
  if (rg->mip_level >= t->mip_count)
    return cw__fail(CW_ERROR_INVALID_VALUE, "%s: mip level %u, but the texture has %u", cw__what, rg->mip_level,
                   t->mip_count);
  unsigned bytes = f->bytes;
  if (f->kind == 'D' || f->kind == 'd' || f->kind == 'S') {
    WGPUTextureAspect a = rg->aspect;
    if (a == WGPUTextureAspect_All || a == WGPUTextureAspect_Undefined)
      a = f->kind == 'd' ? WGPUTextureAspect_DepthOnly : f->kind == 'S' ? WGPUTextureAspect_StencilOnly : a;
    if (a == WGPUTextureAspect_DepthOnly) bytes = f->depth_bytes;
    else if (a == WGPUTextureAspect_StencilOnly) bytes = 1;
    else return cw__fail(CW_ERROR_INVALID_VALUE, "%s: give the aspect (depth or stencil) to copy of %s", cw__what, f->name);
    if (!bytes) return cw__fail(CW_ERROR_INVALID_VALUE, "%s: the depth of %s cannot be copied", cw__what, f->name);
  }
  unsigned lvl = t->base_mip + rg->mip_level;
  uint32_t w = t->width >> lvl, h = t->height >> lvl, d = t->dim == WGPUTextureDimension_3D ? t->depth_or_layers >> lvl
                                                                                             : t->layer_count;
  if (!w) w = 1;
  if (!h) h = 1;
  if (!d) d = 1;
  /* Compressed levels are copied in whole blocks. */
  w = CW__ROUND_UP(w, f->bw);
  h = CW__ROUND_UP(h, f->bh);
  if (rg->x >= w || rg->y >= h || rg->z >= d)
    return cw__fail(CW_ERROR_INVALID_VALUE, "%s: origin (%u, %u, %u) is outside the %ux%ux%u level", cw__what, rg->x,
                   rg->y, rg->z, w, h, d);
  cp->size.width = rg->width ? rg->width : w - rg->x;
  cp->size.height = rg->height ? rg->height : h - rg->y;
  cp->size.depthOrArrayLayers = rg->depth ? rg->depth : d - rg->z;
  cp->tex = (WGPUTexelCopyTextureInfo)WGPU_TEXEL_COPY_TEXTURE_INFO_INIT;
  cp->tex.texture = t->tex;
  cp->tex.mipLevel = lvl;
  cp->tex.origin.x = rg->x;
  cp->tex.origin.y = rg->y;
  cp->tex.origin.z = rg->z + (t->dim == WGPUTextureDimension_3D ? 0 : t->base_layer);
  cp->tex.aspect = rg->aspect ? rg->aspect : WGPUTextureAspect_All;
  cp->tight_bpr = (cp->size.width + f->bw - 1) / f->bw * bytes;
  cp->rows = (cp->size.height + f->bh - 1) / f->bh;
  cp->layers = cp->size.depthOrArrayLayers;
  return CW_SUCCESS;
}

/* Bytes spanned by a copy with the given layout. */
static uint64_t cw__span(const cw__copy *cp, uint64_t bpr, uint64_t rpi) {
  if (!cp->rows || !cp->layers || !cp->tight_bpr) return 0;
  return bpr * rpi * (cp->layers - 1) + bpr * (cp->rows - 1) + cp->tight_bpr;
}

cw_result cw_memcpy_to_texture(cw_texture dst, const cw_texture_region *region, const void *src,
                                   size_t bytes_per_row, size_t rows_per_image) {
  static const char cw__what[] = "cw_memcpy_to_texture";
  if (!dst || !src) return cw__fail(CW_ERROR_INVALID_VALUE, "%s: texture and source must not be NULL", cw__what);
  cw_context *c = dst->ctx;
  cw__copy cp;
  cw_result r = cw__plan_copy(dst, region, &cp, cw__what);
  if (r != CW_SUCCESS) return r;
  uint64_t bpr = bytes_per_row ? bytes_per_row : cp.tight_bpr, rpi = rows_per_image ? rows_per_image : cp.rows;
  if (bpr < cp.tight_bpr || rpi < cp.rows)
    return cw__fail(CW_ERROR_INVALID_VALUE, "%s: rows of %llu bytes / images of %llu rows are too small for the region",
                   cw__what, (unsigned long long)bpr, (unsigned long long)rpi);
  WGPUTexelCopyBufferLayout lay = WGPU_TEXEL_COPY_BUFFER_LAYOUT_INIT;
  lay.bytesPerRow = (uint32_t)bpr;
  lay.rowsPerImage = (uint32_t)rpi;
  pthread_mutex_lock(&c->lock);
  size_t off;
  cw__alloc *a = cw__lookup(c, src, &off);
  if (a) {
    if (bpr % 256 && cp.rows * cp.layers > 1)
      r = cw__fail(CW_ERROR_INVALID_VALUE, "%s: copies from device memory need bytes_per_row to be a multiple of 256 "
                                            "(it is %llu)", cw__what, (unsigned long long)bpr);
    else if (off + cw__span(&cp, bpr, rpi) > a->size)
      r = cw__fail(CW_ERROR_INVALID_VALUE, "%s: the region overruns the source allocation", cw__what);
    else {
      WGPUTexelCopyBufferInfo bi = WGPU_TEXEL_COPY_BUFFER_INFO_INIT;
      bi.buffer = a->buf;
      bi.layout = lay;
      bi.layout.offset = off;
      cw__push_scope(c);
      WGPUCommandEncoder e = wgpuDeviceCreateCommandEncoder(c->device, NULL);
      wgpuCommandEncoderCopyBufferToTexture(e, &bi, &cp.tex, &cp.size);
      WGPUCommandBuffer cb = wgpuCommandEncoderFinish(e, NULL);
      wgpuQueueSubmit(c->queue, 1, &cb);
      wgpuCommandBufferRelease(cb);
      wgpuCommandEncoderRelease(e);
      cw__pop_scope_async(c);
    }
  } else {
    cw__push_scope(c);
    wgpuQueueWriteTexture(c->queue, &cp.tex, src, cw__span(&cp, bpr, rpi), &lay, &cp.size);
    cw__pop_scope_async(c);
  }
  pthread_mutex_unlock(&c->lock);
  return r;
}

static void cw__on_map(WGPUMapAsyncStatus s, WGPUStringView m, void *u1, void *u2) {
  *(WGPUMapAsyncStatus *)u1 = s;
  (void)m; (void)u2;
}

cw_result cw_memcpy_from_texture(void *dst, cw_texture src, const cw_texture_region *region,
                                     size_t bytes_per_row, size_t rows_per_image) {
  static const char cw__what[] = "cw_memcpy_from_texture";
  if (!dst || !src) return cw__fail(CW_ERROR_INVALID_VALUE, "%s: destination and texture must not be NULL", cw__what);
  cw_context *c = src->ctx;
  cw__copy cp;
  cw_result r = cw__plan_copy(src, region, &cp, cw__what);
  if (r != CW_SUCCESS) return r;
  uint64_t bpr = bytes_per_row ? bytes_per_row : cp.tight_bpr, rpi = rows_per_image ? rows_per_image : cp.rows;
  if (bpr < cp.tight_bpr || rpi < cp.rows)
    return cw__fail(CW_ERROR_INVALID_VALUE, "%s: rows of %llu bytes / images of %llu rows are too small for the region",
                   cw__what, (unsigned long long)bpr, (unsigned long long)rpi);
  pthread_mutex_lock(&c->lock);
  size_t off;
  cw__alloc *a = cw__lookup(c, dst, &off);
  WGPUTexelCopyBufferInfo bi = WGPU_TEXEL_COPY_BUFFER_INFO_INIT;
  if (a) {
    if (bpr % 256 && cp.rows * cp.layers > 1)
      r = cw__fail(CW_ERROR_INVALID_VALUE, "%s: copies to device memory need bytes_per_row to be a multiple of 256 "
                                            "(it is %llu)", cw__what, (unsigned long long)bpr);
    else if (off % 4)
      r = cw__fail(CW_ERROR_INVALID_VALUE, "%s: the destination must be 4-byte aligned", cw__what);
    else if (off + cw__span(&cp, bpr, rpi) > a->size)
      r = cw__fail(CW_ERROR_INVALID_VALUE, "%s: the region overruns the destination allocation", cw__what);
    else {
      bi.buffer = a->buf;
      bi.layout.offset = off;
      bi.layout.bytesPerRow = (uint32_t)bpr;
      bi.layout.rowsPerImage = (uint32_t)rpi;
      cw__push_scope(c);
      WGPUCommandEncoder e = wgpuDeviceCreateCommandEncoder(c->device, NULL);
      wgpuCommandEncoderCopyTextureToBuffer(e, &cp.tex, &bi, &cp.size);
      WGPUCommandBuffer cb = wgpuCommandEncoderFinish(e, NULL);
      wgpuQueueSubmit(c->queue, 1, &cb);
      wgpuCommandBufferRelease(cb);
      wgpuCommandEncoderRelease(e);
      cw__pop_scope_async(c);
    }
    pthread_mutex_unlock(&c->lock);
    return r;
  }
  /* To host memory: through a staging buffer with rows padded to 256. */
  uint32_t pbpr = CW__ROUND_UP(cp.tight_bpr, 256);
  uint64_t n = (uint64_t)pbpr * cp.rows * cp.layers;
  if (!n) {
    pthread_mutex_unlock(&c->lock);
    return CW_SUCCESS;
  }
  WGPUBuffer st = cw__get_staging(c, n);
  bi.buffer = st;
  bi.layout.bytesPerRow = pbpr;
  bi.layout.rowsPerImage = cp.rows;
  cw__push_scope(c);
  WGPUCommandEncoder e = wgpuDeviceCreateCommandEncoder(c->device, NULL);
  wgpuCommandEncoderCopyTextureToBuffer(e, &cp.tex, &bi, &cp.size);
  WGPUCommandBuffer cb = wgpuCommandEncoderFinish(e, NULL);
  wgpuQueueSubmit(c->queue, 1, &cb);
  wgpuCommandBufferRelease(cb);
  wgpuCommandEncoderRelease(e);
  WGPUMapAsyncStatus ms = 0;
  WGPUBufferMapCallbackInfo ci = WGPU_BUFFER_MAP_CALLBACK_INFO_INIT;
  ci.mode = WGPUCallbackMode_WaitAnyOnly;
  ci.callback = cw__on_map;
  ci.userdata1 = &ms;
  r = cw__wait(c, wgpuBufferMapAsync(st, WGPUMapMode_Read, 0, wgpuBufferGetSize(st), ci));
  cw_result r2 = cw__pop_scope_now(c, CW_ERROR_VALIDATION, cw__what);
  if (r == CW_SUCCESS) r = r2;
  if (r == CW_SUCCESS && ms != WGPUMapAsyncStatus_Success)
    r = cw__fail(c->lost ? CW_ERROR_DEVICE_LOST : CW_ERROR_INTERNAL, "%s: mapping failed (%d)", cw__what, (int)ms);
  if (r == CW_SUCCESS) {
    const unsigned char *p = wgpuBufferGetConstMappedRange(st, 0, wgpuBufferGetSize(st));
    unsigned char *o = dst;
    for (uint32_t z = 0; z < cp.layers; ++z)
      for (uint32_t y = 0; y < cp.rows; ++y)
        memcpy(o + z * rpi * bpr + y * bpr, p + ((uint64_t)z * cp.rows + y) * pbpr, cp.tight_bpr);
  }
  cw__put_staging(c, st);
  pthread_mutex_unlock(&c->lock);
  return r;
}

/* ------------------------------------------------------------- samplers */
cw_result cw_sampler_create(const WGPUSamplerDescriptor *desc, cw_sampler *out) {
  cw_result r = CW_SUCCESS;
  cw_context *c = cw__current(&r);
  if (!c) return r;
  CW__NEED_GPU(c, "samplers");
  if (!out) return cw__fail(CW_ERROR_INVALID_VALUE, "cw_sampler_create: out must not be NULL");
  *out = NULL;
  WGPUSamplerDescriptor d = WGPU_SAMPLER_DESCRIPTOR_INIT;
  if (desc) d = *desc;
  if (d.lodMaxClamp == 0 && d.lodMinClamp == 0) d.lodMaxClamp = 32;
  if (!d.maxAnisotropy) d.maxAnisotropy = 1;
  struct cw__sampler *s = calloc(1, sizeof *s);
  if (!s) return cw__fail(CW_ERROR_OUT_OF_MEMORY, "out of host memory");
  pthread_mutex_lock(&c->lock);
  cw__push_scope(c);
  s->sampler = wgpuDeviceCreateSampler(c->device, &d);
  r = cw__pop_scope_now(c, CW_ERROR_VALIDATION, "cw_sampler_create");
  if (r != CW_SUCCESS) {
    if (s->sampler) wgpuSamplerRelease(s->sampler);
    free(s);
    pthread_mutex_unlock(&c->lock);
    return r;
  }
  s->ctx = c;
  s->type = d.compare != WGPUCompareFunction_Undefined ? WGPUSamplerBindingType_Comparison
            : d.magFilter == WGPUFilterMode_Linear || d.minFilter == WGPUFilterMode_Linear ||
                    d.mipmapFilter == WGPUMipmapFilterMode_Linear
                ? WGPUSamplerBindingType_Filtering
                : WGPUSamplerBindingType_NonFiltering;
  s->next = c->samplers;
  c->samplers = s;
  pthread_mutex_unlock(&c->lock);
  *out = s;
  return CW_SUCCESS;
}

cw_result cw_sampler_destroy(cw_sampler s) {
  if (!s) return CW_SUCCESS;
  cw_context *c = s->ctx;
  pthread_mutex_lock(&c->lock);
  struct cw__sampler **pp = &c->samplers;
  while (*pp && *pp != s) pp = &(*pp)->next;
  if (!*pp) {
    pthread_mutex_unlock(&c->lock);
    return cw__fail(CW_ERROR_INVALID_VALUE, "cw_sampler_destroy: unknown or already destroyed sampler");
  }
  *pp = s->next;
  wgpuSamplerRelease(s->sampler);
  free(s);
  pthread_mutex_unlock(&c->lock);
  return CW_SUCCESS;
}
