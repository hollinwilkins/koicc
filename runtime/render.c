/* render.c - render passes, render pipelines and draws.
 *
 * cw_draw expands to calls of the two shaders' stubs between
 * cw__draw_begin and cw__draw_end. Each stub hands its converted
 * arguments to cw__shader_args; cw__draw_end resolves them like a
 * launch's, finds or creates the render pipeline for the shaders' modules,
 * the pass's formats and the config's state, and records the draw. */
#include "rt.h"
#ifdef __EMSCRIPTEN__
#include <emscripten/emscripten.h>
#endif
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ------------------------------------------------------------- passes */
struct cw_render_pass {
  cw_context *ctx;
  WGPUCommandEncoder enc; /* NULL for a wrapped pass */
  WGPURenderPassEncoder pass;
  unsigned ncolor;
  WGPUTextureFormat color[CW_MAX_COLOR_ATTACHMENTS];
  WGPUTextureFormat depth;
  uint32_t samples;
};

const WGPUBlendState cw_blend_alpha = {
    .color = {.operation = WGPUBlendOperation_Add, .srcFactor = WGPUBlendFactor_SrcAlpha,
              .dstFactor = WGPUBlendFactor_OneMinusSrcAlpha},
    .alpha = {.operation = WGPUBlendOperation_Add, .srcFactor = WGPUBlendFactor_One,
              .dstFactor = WGPUBlendFactor_OneMinusSrcAlpha}};
const WGPUBlendState cw_blend_additive = {
    .color = {.operation = WGPUBlendOperation_Add, .srcFactor = WGPUBlendFactor_One, .dstFactor = WGPUBlendFactor_One},
    .alpha = {.operation = WGPUBlendOperation_Add, .srcFactor = WGPUBlendFactor_One, .dstFactor = WGPUBlendFactor_One}};
const WGPUBlendState cw_blend_premultiplied = {
    .color = {.operation = WGPUBlendOperation_Add, .srcFactor = WGPUBlendFactor_One,
              .dstFactor = WGPUBlendFactor_OneMinusSrcAlpha},
    .alpha = {.operation = WGPUBlendOperation_Add, .srcFactor = WGPUBlendFactor_One,
              .dstFactor = WGPUBlendFactor_OneMinusSrcAlpha}};

static int cw__has_depth(WGPUTextureFormat f) {
  const cw__format *i = cw__format_info(f);
  return i && (i->kind == 'd' || i->kind == 'D');
}
static int cw__has_stencil(WGPUTextureFormat f) {
  const cw__format *i = cw__format_info(f);
  return i && (i->kind == 'S' || i->kind == 'D');
}

/* Formats and sample count of desc's attachments (and their views when
 * views is not NULL). */
static cw_result cw__pass_formats(cw_context *c, const cw_render_pass_desc *d, cw_render_pass *p,
                                WGPURenderPassColorAttachment *ca, WGPURenderPassDepthStencilAttachment *da,
                                const char *cw__what) {
  p->samples = 0;
  for (unsigned i = 0; i < CW_MAX_COLOR_ATTACHMENTS; ++i) {
    const cw_color_attachment *a = &d->color[i];
    if (!a->texture && !a->view) break;
    uint32_t s;
    if (a->texture) {
      if (a->texture->ctx != c)
        return cw__fail(CW_ERROR_INVALID_VALUE, "%s: color attachment %u belongs to another context", cw__what, i);
      p->color[i] = a->texture->format;
      s = a->texture->samples;
    } else {
      if (!a->format)
        return cw__fail(CW_ERROR_INVALID_VALUE, "%s: color attachment %u is a view without a format", cw__what, i);
      p->color[i] = a->format;
      s = a->sample_count ? a->sample_count : 1;
    }
    if (p->samples && s != p->samples)
      return cw__fail(CW_ERROR_INVALID_VALUE, "%s: attachments have different sample counts (%u and %u)", cw__what,
                     p->samples, s);
    p->samples = s;
    if (ca) {
      WGPURenderPassColorAttachment x = WGPU_RENDER_PASS_COLOR_ATTACHMENT_INIT;
      x.view = a->texture ? cw__texture_view(c, a->texture, 0, WGPUTextureAspect_All, 1) : a->view;
      if (a->texture && a->texture->dim == WGPUTextureDimension_3D) x.depthSlice = a->depth_slice;
      else if (!a->texture && a->depth_slice) x.depthSlice = a->depth_slice;
      if (a->resolve_texture) x.resolveTarget = cw__texture_view(c, a->resolve_texture, 0, WGPUTextureAspect_All, 1);
      else x.resolveTarget = a->resolve_view;
      x.loadOp = a->load_op ? a->load_op : WGPULoadOp_Clear;
      x.storeOp = a->store_op ? a->store_op : WGPUStoreOp_Store;
      x.clearValue = a->clear_value;
      ca[i] = x;
    }
    p->ncolor = i + 1;
  }
  p->depth = WGPUTextureFormat_Undefined;
  const cw_depth_stencil_attachment *a = d->depth_stencil;
  if (a) {
    uint32_t s;
    if (a->texture) {
      if (a->texture->ctx != c)
        return cw__fail(CW_ERROR_INVALID_VALUE, "%s: the depth/stencil attachment belongs to another context", cw__what);
      p->depth = a->texture->format;
      s = a->texture->samples;
    } else if (a->view) {
      if (!a->format)
        return cw__fail(CW_ERROR_INVALID_VALUE, "%s: the depth/stencil attachment is a view without a format", cw__what);
      p->depth = a->format;
      s = a->sample_count ? a->sample_count : 1;
    } else return cw__fail(CW_ERROR_INVALID_VALUE, "%s: the depth/stencil attachment has no texture or view", cw__what);
    if (p->samples && s != p->samples)
      return cw__fail(CW_ERROR_INVALID_VALUE, "%s: attachments have different sample counts (%u and %u)", cw__what,
                     p->samples, s);
    p->samples = s;
    if (da) {
      WGPURenderPassDepthStencilAttachment x = WGPU_RENDER_PASS_DEPTH_STENCIL_ATTACHMENT_INIT;
      x.view = a->texture ? cw__texture_view(c, a->texture, 0, WGPUTextureAspect_All, 1) : a->view;
      if (cw__has_depth(p->depth) || !cw__format_info(p->depth)) {
        x.depthReadOnly = a->depth_read_only != 0;
        if (!a->depth_read_only) {
          x.depthLoadOp = a->depth_load_op ? a->depth_load_op : WGPULoadOp_Clear;
          x.depthStoreOp = a->depth_store_op ? a->depth_store_op : WGPUStoreOp_Store;
        }
        x.depthClearValue = a->depth_clear_value;
      }
      if (cw__has_stencil(p->depth)) {
        x.stencilReadOnly = a->stencil_read_only != 0;
        if (!a->stencil_read_only) {
          x.stencilLoadOp = a->stencil_load_op ? a->stencil_load_op : WGPULoadOp_Clear;
          x.stencilStoreOp = a->stencil_store_op ? a->stencil_store_op : WGPUStoreOp_Store;
        }
        x.stencilClearValue = a->stencil_clear_value;
      }
      *da = x;
    }
  }
  if (!p->ncolor && !a) return cw__fail(CW_ERROR_INVALID_VALUE, "%s: the pass has no attachments", cw__what);
  if (!p->samples) p->samples = 1;
  return CW_SUCCESS;
}

cw_result cw_render_pass_begin(const cw_render_pass_desc *d, cw_render_pass **out) {
  cw_result r = CW_SUCCESS;
  cw_context *c = cw__current(&r);
  if (!c) return r;
  CW__NEED_GPU(c, "render passes");
  if (!d || !out) return cw__fail(CW_ERROR_INVALID_VALUE, "cw_render_pass_begin: desc and out must not be NULL");
  *out = NULL;
  cw_render_pass *p = calloc(1, sizeof *p);
  if (!p) return cw__fail(CW_ERROR_OUT_OF_MEMORY, "out of host memory");
  WGPURenderPassColorAttachment ca[CW_MAX_COLOR_ATTACHMENTS];
  WGPURenderPassDepthStencilAttachment da;
  pthread_mutex_lock(&c->lock);
  if (c->lost) r = cw__fail(CW_ERROR_DEVICE_LOST, "device lost: %s", c->sticky_msg);
  else r = cw__pass_formats(c, d, p, ca, &da, "cw_render_pass_begin");
  if (r != CW_SUCCESS) {
    pthread_mutex_unlock(&c->lock);
    free(p);
    return r;
  }
  p->ctx = c;
  cw__push_scope(c);
  p->enc = wgpuDeviceCreateCommandEncoder(c->device, NULL);
  WGPURenderPassDescriptor rd = WGPU_RENDER_PASS_DESCRIPTOR_INIT;
  rd.label = CW__SV(d->label ? d->label : "cwua render pass");
  rd.colorAttachmentCount = p->ncolor;
  rd.colorAttachments = ca;
  rd.depthStencilAttachment = d->depth_stencil ? &da : NULL;
  rd.occlusionQuerySet = d->occlusion_query_set;
  rd.timestampWrites = d->timestamp_writes;
  p->pass = wgpuCommandEncoderBeginRenderPass(p->enc, &rd);
  cw__pop_scope_async(c);
  pthread_mutex_unlock(&c->lock);
  *out = p;
  return CW_SUCCESS;
}

cw_result cw_render_pass_wrap(WGPURenderPassEncoder enc, const cw_render_pass_desc *d, cw_render_pass **out) {
  cw_result r = CW_SUCCESS;
  cw_context *c = cw__current(&r);
  if (!c) return r;
  CW__NEED_GPU(c, "render passes");
  if (!enc || !d || !out)
    return cw__fail(CW_ERROR_INVALID_VALUE, "cw_render_pass_wrap: encoder, desc and out must not be NULL");
  *out = NULL;
  cw_render_pass *p = calloc(1, sizeof *p);
  if (!p) return cw__fail(CW_ERROR_OUT_OF_MEMORY, "out of host memory");
  r = cw__pass_formats(c, d, p, NULL, NULL, "cw_render_pass_wrap");
  if (r != CW_SUCCESS) {
    free(p);
    return r;
  }
  p->ctx = c;
  wgpuRenderPassEncoderAddRef(enc);
  p->pass = enc;
  *out = p;
  return CW_SUCCESS;
}

cw_result cw_render_pass_end(cw_render_pass *p) {
  if (!p) return cw__fail(CW_ERROR_INVALID_VALUE, "cw_render_pass_end: pass is NULL");
  cw_context *c = p->ctx;
  pthread_mutex_lock(&c->lock);
  if (p->enc) {
    cw__push_scope(c);
    wgpuRenderPassEncoderEnd(p->pass);
    WGPUCommandBuffer cb = wgpuCommandEncoderFinish(p->enc, NULL);
    wgpuQueueSubmit(c->queue, 1, &cb);
    wgpuCommandBufferRelease(cb);
    wgpuCommandEncoderRelease(p->enc);
    cw__pop_scope_async(c);
  }
  wgpuRenderPassEncoderRelease(p->pass);
  pthread_mutex_unlock(&c->lock);
  free(p);
  return CW_SUCCESS;
}

WGPURenderPassEncoder cw_render_pass_get_encoder(cw_render_pass *p) { return p ? p->pass : NULL; }

void cw_render_pass_set_viewport(cw_render_pass *p, float x, float y, float w, float h, float zmin, float zmax) {
  wgpuRenderPassEncoderSetViewport(p->pass, x, y, w, h, zmin, zmax);
}
void cw_render_pass_set_scissor(cw_render_pass *p, uint32_t x, uint32_t y, uint32_t w, uint32_t h) {
  wgpuRenderPassEncoderSetScissorRect(p->pass, x, y, w, h);
}
void cw_render_pass_set_blend_constant(cw_render_pass *p, WGPUColor color) {
  wgpuRenderPassEncoderSetBlendConstant(p->pass, &color);
}
void cw_render_pass_set_stencil_reference(cw_render_pass *p, uint32_t ref) {
  wgpuRenderPassEncoderSetStencilReference(p->pass, ref);
}

/* ------------------------------------------------------------- pipelines */
/* Everything a render pipeline depends on, compared bytewise (built from a
 * zeroed struct, chain pointers cleared). Modules stand for their shader
 * and binding key: they live as long as the context. */
typedef struct {
  cw__compiled *vm, *fm;
  unsigned ncolor;
  WGPUTextureFormat color[CW_MAX_COLOR_ATTACHMENTS];
  WGPUTextureFormat depth;
  uint32_t samples;
  WGPUPrimitiveState prim;
  WGPUDepthStencilState ds;
  WGPUMultisampleState ms;
  int blended[CW_MAX_COLOR_ATTACHMENTS];
  WGPUBlendState blend[CW_MAX_COLOR_ATTACHMENTS];
  WGPUColorWriteMask mask[CW_MAX_COLOR_ATTACHMENTS];
} cw__pkey;

typedef struct cw__rpipe {
  struct cw__rpipe *next;
  cw__pkey key;
  WGPURenderPipeline pipe;
} cw__rpipe;

void cw__release_render(cw_context *c) {
  while (c->rpipes) {
    cw__rpipe *p = c->rpipes;
    c->rpipes = p->next;
    wgpuRenderPipelineRelease(p->pipe);
    free(p);
  }
  if (c->empty_bg) wgpuBindGroupRelease(c->empty_bg);
  if (c->empty_bgl) wgpuBindGroupLayoutRelease(c->empty_bgl);
  c->empty_bg = NULL;
  c->empty_bgl = NULL;
}

/* Bind groups in a draw's pipeline layout. */
static unsigned cw__draw_groups(const cw__compiled *vm, const cw__compiled *fm) {
  unsigned n = 0;
  for (unsigned g = 0; g < 4; ++g)
    if (vm->bgl[g] || (fm && fm->bgl[g])) n = g + 1;
  return n;
}

void cw__ensure_empty(cw_context *c) {
  if (c->empty_bgl) return;
  WGPUBindGroupLayoutDescriptor ld = WGPU_BIND_GROUP_LAYOUT_DESCRIPTOR_INIT;
  c->empty_bgl = wgpuDeviceCreateBindGroupLayout(c->device, &ld);
  WGPUBindGroupDescriptor bd = WGPU_BIND_GROUP_DESCRIPTOR_INIT;
  bd.layout = c->empty_bgl;
  c->empty_bg = wgpuDeviceCreateBindGroup(c->device, &bd);
}

/* Vertex formats by name, in WGPUVertexFormat order from Uint8 (1). */
static const char *const cw__vformats[] = {
    "uint8",   "uint8x2",   "uint8x4",   "sint8",     "sint8x2",   "sint8x4",   "unorm8",    "unorm8x2",
    "unorm8x4", "snorm8",   "snorm8x2",  "snorm8x4",  "uint16",    "uint16x2",  "uint16x4",  "sint16",
    "sint16x2", "sint16x4", "unorm16",   "unorm16x2", "unorm16x4", "snorm16",   "snorm16x2", "snorm16x4",
    "float16", "float16x2", "float16x4", "float32",   "float32x2", "float32x3", "float32x4", "uint32",
    "uint32x2", "uint32x3", "uint32x4",  "sint32",    "sint32x2",  "sint32x3",  "sint32x4",  "unorm10_10_10_2",
    "unorm8x4_bgra", "snorm10_10_10_2"};
static WGPUVertexFormat cw__vertex_format(const char *name) {
  for (unsigned i = 0; i < sizeof cw__vformats / sizeof *cw__vformats; ++i)
    if (!strcmp(cw__vformats[i], name)) return (WGPUVertexFormat)(i + 1);
  return (WGPUVertexFormat)0;
}

#ifdef __EMSCRIPTEN__
/* Browsers that predate a vertex format throw a TypeError from
 * createRenderPipeline (Firefox 162: snorm10-10-10-2). Probe each format
 * once with a throwaway pipeline inside an error scope. */
EM_JS(int, cw__js_vertex_format_ok, (WGPUDevice dev, const char *name), {
  var d = WebGPU.getJsObject(dev);
  var ok = 1;
  d.pushErrorScope("validation");
  try {
    d.createRenderPipeline({layout: "auto", vertex: {module: d.createShaderModule({code: ""}), buffers: [
      {arrayStride: 16, attributes: [{format: UTF8ToString(name), offset: 0, shaderLocation: 0}]}]}});
  } catch (e) {
    ok = 0;
  }
  d.popErrorScope();
  return ok;
});
static int cw__vertex_format_ok(cw_context *c, WGPUVertexFormat f) {
  static signed char known[sizeof cw__vformats / sizeof *cw__vformats];
  if (f < 1 || f > sizeof known) return 1;
  if (!known[f - 1]) {
    char js[32];
    snprintf(js, sizeof js, "%s", cw__vformats[f - 1]);
    for (char *q = js; *q; ++q)
      if (*q == '_') *q = '-';
    known[f - 1] = cw__js_vertex_format_ok(c->device, js) ? 1 : -1;
  }
  return known[f - 1] > 0;
}
#else
static int cw__vertex_format_ok(cw_context *c, WGPUVertexFormat f) {
  (void)c, (void)f;
  return 1;
}
#endif

static int cw__blendable(cw_context *c, WGPUTextureFormat f) {
  const cw__format *i = cw__format_info(f);
  if (!i) return 1;
  return i->kind == 'f' || (i->kind == 'u' && wgpuDeviceHasFeature(c->device, WGPUFeatureName_Float32Blendable));
}

static WGPURenderPipeline cw__get_render_pipeline(cw_context *c, cw_render_pass *pass, const cw_draw_config *cfg,
                                              cw__bound_stage *vs, cw__compiled *vm, cw__bound_stage *fs, cw__compiled *fm,
                                              cw_result *r) {
  cw__pkey key;
  memset(&key, 0, sizeof key);
  key.vm = vm;
  key.fm = fm;
  key.ncolor = fm ? pass->ncolor : 0;
  for (unsigned i = 0; i < key.ncolor; ++i) key.color[i] = pass->color[i];
  key.depth = pass->depth;
  key.samples = pass->samples;
  key.prim = cfg->primitive;
  key.prim.nextInChain = NULL;
  if (pass->depth) {
    key.ds = cfg->depth_stencil;
    key.ds.nextInChain = NULL;
    key.ds.format = pass->depth;
    if (!cw__has_depth(pass->depth)) {
      key.ds.depthWriteEnabled = WGPUOptionalBool_Undefined;
      key.ds.depthCompare = WGPUCompareFunction_Undefined;
    } else if (!key.ds.depthCompare) key.ds.depthCompare = WGPUCompareFunction_Always;
    if (!key.ds.stencilReadMask) key.ds.stencilReadMask = 0xFFFFFFFF;
    if (!key.ds.stencilWriteMask) key.ds.stencilWriteMask = 0xFFFFFFFF;
  }
  key.ms = cfg->multisample;
  key.ms.nextInChain = NULL;
  key.ms.count = pass->samples;
  if (!key.ms.mask) key.ms.mask = 0xFFFFFFFF;
  const cw__kernel *fk = fs ? fs->k : NULL;
  for (unsigned i = 0; i < key.ncolor; ++i) {
    const WGPUBlendState *b = cfg->targets[i].blend;
    if (!b && cfg->blend && cw__blendable(c, pass->color[i])) b = cfg->blend;
    if (b) {
      key.blended[i] = 1;
      key.blend[i] = *b;
    }
    WGPUColorWriteMask m = cfg->targets[i].write_mask;
    key.mask[i] = i >= fk->ntargets || m == CW_COLOR_WRITE_NONE ? WGPUColorWriteMask_None
                  : m ? m
                      : WGPUColorWriteMask_All;
  }
  for (cw__rpipe *p = c->rpipes; p; p = p->next)
    if (!memcmp(&p->key, &key, sizeof key)) return p->pipe;

  /* Layout: each stage's groups (vertex 0-1 and fragment 2-3, or those
   * chosen with cw_binding), which cw__draw checked are disjoint. */
  cw__ensure_empty(c);
  WGPUBindGroupLayout bgl[4];
  unsigned ngroups = cw__draw_groups(vm, fm);
  for (unsigned g = 0; g < 4; ++g)
    bgl[g] = vm->bgl[g] ? vm->bgl[g] : fm && fm->bgl[g] ? fm->bgl[g] : c->empty_bgl;
  WGPUVertexBufferLayout vbl[CW__MAX_VERTEX_BUFFERS];
  WGPUVertexAttribute va[64];
  unsigned nva = 0, nvb = 0;
  memset(vbl, 0, sizeof vbl);
  const cw__kernel *vk = vs->k;
  for (unsigned i = 0; i < vk->nparams; ++i) {
    const cw__param *p = &vk->params[i];
    if (p->kind != CW__PARAM_VERTEX && p->kind != CW__PARAM_INSTANCE) continue;
    WGPUVertexBufferLayout *l = &vbl[p->offset];
    l->stepMode = p->kind == CW__PARAM_INSTANCE ? WGPUVertexStepMode_Instance : WGPUVertexStepMode_Vertex;
    l->arrayStride = p->size;
    l->attributes = va + nva;
    for (unsigned j = 0; j < p->nattrs; ++j) {
      if (nva == sizeof va / sizeof *va) {
        *r = cw__fail(CW_ERROR_LIMIT_EXCEEDED, "shader %s has too many vertex attributes", vk->name);
        return NULL;
      }
      WGPUVertexAttribute *a = &va[nva++];
      memset(a, 0, sizeof *a);
      a->format = cw__vertex_format(p->attrs[j].format);
      if (!cw__vertex_format_ok(c, a->format)) {
        *r = cw__fail(CW_ERROR_UNSUPPORTED, "shader %s: vertex format %s is not supported here", vk->name,
                     p->attrs[j].format);
        return NULL;
      }
      a->offset = p->attrs[j].offset;
      a->shaderLocation = p->attrs[j].location;
      l->attributeCount++;
    }
    if (p->offset + 1 > nvb) nvb = p->offset + 1;
  }
  cw__push_scope(c);
  WGPUPipelineLayoutDescriptor pld = WGPU_PIPELINE_LAYOUT_DESCRIPTOR_INIT;
  pld.bindGroupLayoutCount = ngroups;
  pld.bindGroupLayouts = bgl;
  WGPUPipelineLayout pl = wgpuDeviceCreatePipelineLayout(c->device, &pld);
  WGPURenderPipelineDescriptor pd = WGPU_RENDER_PIPELINE_DESCRIPTOR_INIT;
  char label[256];
  snprintf(label, sizeof label, "%s/%s", vk->name, fk ? fk->name : "-");
  pd.label = CW__SV(label);
  pd.layout = pl;
  pd.vertex.module = vm->mod;
  pd.vertex.entryPoint = CW__SV("cw_main");
  pd.vertex.bufferCount = nvb;
  pd.vertex.buffers = vbl;
  pd.primitive = key.prim;
  pd.depthStencil = pass->depth ? &key.ds : NULL;
  pd.multisample = key.ms;
  WGPUColorTargetState ct[CW_MAX_COLOR_ATTACHMENTS];
  WGPUFragmentState fst = WGPU_FRAGMENT_STATE_INIT;
  if (fm) {
    for (unsigned i = 0; i < key.ncolor; ++i) {
      WGPUColorTargetState x = WGPU_COLOR_TARGET_STATE_INIT;
      x.format = key.color[i];
      x.blend = key.blended[i] ? &key.blend[i] : NULL;
      x.writeMask = key.mask[i];
      ct[i] = x;
    }
    fst.module = fm->mod;
    fst.entryPoint = CW__SV("cw_main");
    fst.targetCount = key.ncolor;
    fst.targets = ct;
    pd.fragment = &fst;
  }
  WGPURenderPipeline pipe = wgpuDeviceCreateRenderPipeline(c->device, &pd);
  wgpuPipelineLayoutRelease(pl);
  char msg[512];
  snprintf(msg, sizeof msg, "cw_draw %s", label);
  *r = cw__pop_scope_now(c, CW_ERROR_VALIDATION, msg);
  if (*r != CW_SUCCESS) {
    if (pipe) wgpuRenderPipelineRelease(pipe);
    return NULL;
  }
  cw__rpipe *e = malloc(sizeof *e);
  if (!e) {
    wgpuRenderPipelineRelease(pipe);
    *r = cw__fail(CW_ERROR_OUT_OF_MEMORY, "out of host memory");
    return NULL;
  }
  e->key = key;
  e->pipe = pipe;
  e->next = c->rpipes;
  c->rpipes = e;
  return pipe;
}

/* ------------------------------------------------------------- draws */
typedef struct {
  const cw__kernel *k;
  void *ptrs[CW__MAX_BINDINGS + CW__MAX_VERTEX_BUFFERS];
  void *handles[CW__MAX_HANDLES];
  unsigned char *args;
} cw__shader_call;

static _Thread_local struct {
  int active, mode, n;
  cw_render_pass *pass;
  const cw_draw_config *cfg;
  cw__shader_call call[2];
  cw_result err;
} cw__tls_draw;

void cw__draw_begin(cw_render_pass *pass, const cw_draw_config *config, int mode) {
  cw__tls_draw.active = 1;
  cw__tls_draw.mode = mode;
  cw__tls_draw.n = 0;
  cw__tls_draw.pass = pass;
  cw__tls_draw.cfg = config;
  cw__tls_draw.err = CW_SUCCESS;
}

int cw__in_draw(const cw__kernel *k) {
  if (!cw__tls_draw.active) return 0;
  if (cw__tls_draw.err == CW_SUCCESS)
    cw__tls_draw.err = cw__fail(CW_ERROR_INVALID_VALUE, "cw_draw: %s is a kernel, not a shader", k->name);
  return 1;
}

void cw__shader_args(const cw__kernel *k, void *const *ptrs, const void *args, void *const *handles) {
  if (!cw__tls_draw.active) {
    cw__set_launch_result(cw__fail(CW_ERROR_INVALID_VALUE, "%s is a shader; draw it with cw_draw", k->name));
    return;
  }
  if (cw__tls_draw.err != CW_SUCCESS) return;
  if (cw__tls_draw.n >= 2) {
    cw__tls_draw.err = cw__fail(CW_ERROR_INTERNAL, "cw_draw: too many shaders");
    return;
  }
  cw__shader_call *s = &cw__tls_draw.call[cw__tls_draw.n++];
  s->k = k;
  unsigned np = 0, nh = 0;
  for (unsigned i = 0; i < k->nparams; ++i) {
    unsigned kind = k->params[i].kind;
    if (kind == CW__PARAM_BUFFER || kind == CW__PARAM_VERTEX || kind == CW__PARAM_INSTANCE) {
      if (np < sizeof s->ptrs / sizeof *s->ptrs) s->ptrs[np] = ptrs[np];
      ++np;
    } else if (kind == CW__PARAM_TEXTURE || kind == CW__PARAM_STORAGE_TEXTURE || kind == CW__PARAM_SAMPLER) {
      if (nh < CW__MAX_HANDLES) s->handles[nh] = handles[nh];
      ++nh;
    }
  }
  free(s->args);
  s->args = malloc(k->args_size ? k->args_size : 1);
  if (!s->args) {
    cw__tls_draw.err = cw__fail(CW_ERROR_OUT_OF_MEMORY, "out of host memory");
    return;
  }
  if (k->args_size) memcpy(s->args, args, k->args_size);
}

static void cw__set_groups(cw_context *c, WGPURenderPassEncoder pe, cw__bound_stage *vs, cw__compiled *vm,
                           cw__bound_stage *fs, cw__compiled *fm) {
  WGPUBindGroup bv[4], bf[4] = {NULL, NULL, NULL, NULL};
  cw__make_groups(c, vs, vm, bv);
  if (fs) cw__make_groups(c, fs, fm, bf);
  unsigned n = cw__draw_groups(vm, fm);
  for (unsigned g = 0; g < n; ++g)
    wgpuRenderPassEncoderSetBindGroup(pe, g, bv[g] ? bv[g] : bf[g] ? bf[g] : c->empty_bg, 0, NULL);
  cw__release_groups(vs, bv);
  if (fs) cw__release_groups(fs, bf);
}

static cw_result cw__draw(cw_context *c, int mode, cw_render_pass *pass, const cw_draw_config *cfg) {
  if (c->lost) return cw__fail(CW_ERROR_DEVICE_LOST, "device lost: %s", c->sticky_msg);
  if (c->assert_failed) return cw__fail(CW_ERROR_DEVICE_ASSERT, "%s (cw_get_last_error clears it)", c->assert_msg);
  int nshaders = mode == 2 ? 1 : 2;
  if (cw__tls_draw.n != nshaders) return cw__fail(CW_ERROR_INTERNAL, "cw_draw: shader arguments missing");
  const cw__kernel *vk = cw__tls_draw.call[0].k, *fk = mode == 2 ? NULL : cw__tls_draw.call[1].k;
  if (vk->stage != CW__STAGE_VERTEX)
    return cw__fail(CW_ERROR_INVALID_VALUE, "cw_draw: %s is not a __vertex__ shader", vk->name);
  if (fk && fk->stage != CW__STAGE_FRAGMENT)
    return cw__fail(CW_ERROR_INVALID_VALUE, "cw_draw: %s is not a __fragment__ shader", fk->name);
  if (fk && strcmp(vk->io_type, fk->io_type))
    return cw__fail(CW_ERROR_INVALID_VALUE, "cw_draw: %s outputs %s, but %s takes %s", vk->name, vk->io_type,
                   fk->name, fk->io_type);
  if (pass->ctx != c) return cw__fail(CW_ERROR_INVALID_VALUE, "cw_draw: the pass belongs to another context");
  cw__bound_stage *st = malloc(2 * sizeof *st);
  if (!st) return cw__fail(CW_ERROR_OUT_OF_MEMORY, "out of host memory");
  cw__bound_stage *vs = &st[0], *fs = fk ? &st[1] : NULL;
  unsigned char *vargs = malloc(vk->args_size + 1), *fargs = malloc((fk ? fk->args_size : 0) + 1);
  cw_result r = vargs && fargs ? CW_SUCCESS : cw__fail(CW_ERROR_OUT_OF_MEMORY, "out of host memory");
  cw__compiled *vm = NULL, *fm = NULL;
  if (r == CW_SUCCESS)
    r = cw__resolve_stage(c, vk, cw__tls_draw.call[0].ptrs, cw__tls_draw.call[0].args, cw__tls_draw.call[0].handles, 0, vs, vargs);
  if (r == CW_SUCCESS && fk)
    r = cw__resolve_stage(c, fk, cw__tls_draw.call[1].ptrs, cw__tls_draw.call[1].args, cw__tls_draw.call[1].handles, 0, fs, fargs);
  if (r == CW_SUCCESS) vm = cw__get_module(c, vs, &r);
  if (r == CW_SUCCESS && fk) fm = cw__get_module(c, fs, &r);
  for (unsigned g = 0; r == CW_SUCCESS && fm && g < 4; ++g)
    if (vm->bgl[g] && fm->bgl[g])
      r = cw__fail(CW_ERROR_INVALID_VALUE, "cw_draw: %s and %s both use bind group %u (choose other groups with "
                   "cw_binding)", vk->name, fk->name, g);
  WGPURenderPipeline pipe = NULL;
  if (r == CW_SUCCESS) pipe = cw__get_render_pipeline(c, pass, cfg, vs, vm, fs, fm, &r);
  /* Index and indirect buffers. */
  cw__alloc *ia = NULL, *ind = NULL;
  size_t ioff = 0, indoff = 0;
  WGPUIndexFormat ifmt = cfg->index_format ? cfg->index_format : WGPUIndexFormat_Uint32;
  if (r == CW_SUCCESS && cfg->indices) {
    ia = cw__lookup(c, cfg->indices, &ioff);
    if (!ia) r = cw__fail(CW_ERROR_INVALID_VALUE, "cw_draw: indices (%p) is not a device pointer", cfg->indices);
    else if (ioff % (ifmt == WGPUIndexFormat_Uint16 ? 2 : 4))
      r = cw__fail(CW_ERROR_INVALID_VALUE, "cw_draw: indices is not aligned to its index format");
  }
  if (r == CW_SUCCESS && cfg->indirect) {
    ind = cw__lookup(c, cfg->indirect, &indoff);
    if (!ind) r = cw__fail(CW_ERROR_INVALID_VALUE, "cw_draw: indirect (%p) is not a device pointer", cfg->indirect);
    else if (indoff % 4) r = cw__fail(CW_ERROR_INVALID_VALUE, "cw_draw: indirect is not 4-byte aligned");
  }
  if (r == CW_SUCCESS && mode != 1) {
    WGPURenderPassEncoder pe = pass->pass;
    cw__push_scope(c);
    wgpuRenderPassEncoderSetPipeline(pe, pipe);
    cw__set_groups(c, pe, vs, vm, fs, fm);
    for (unsigned i = 0; i < vs->nvb; ++i)
      if (vs->vb[i].buf) wgpuRenderPassEncoderSetVertexBuffer(pe, i, vs->vb[i].buf, vs->vb[i].off, WGPU_WHOLE_SIZE);
    uint32_t inst = cfg->instance_count ? cfg->instance_count : 1;
    if (ia) wgpuRenderPassEncoderSetIndexBuffer(pe, ia->buf, ifmt, ioff, WGPU_WHOLE_SIZE);
    if (ind) {
      if (ia) wgpuRenderPassEncoderDrawIndexedIndirect(pe, ind->buf, indoff);
      else wgpuRenderPassEncoderDrawIndirect(pe, ind->buf, indoff);
    } else if (ia) {
      wgpuRenderPassEncoderDrawIndexed(pe, cfg->index_count, inst, 0, cfg->base_vertex, cfg->first_instance);
    } else {
      wgpuRenderPassEncoderDraw(pe, cfg->vertex_count, inst, cfg->first_vertex, cfg->first_instance);
    }
    cw__pop_scope_async(c);
  }
  free(vargs);
  free(fargs);
  free(st);
  return r;
}

cw_result cw__draw_end(void) {
  int mode = cw__tls_draw.mode;
  cw_render_pass *pass = cw__tls_draw.pass;
  const cw_draw_config *cfg = cw__tls_draw.cfg;
  cw_result r = cw__tls_draw.err;
  cw__tls_draw.active = 0;
  if (r != CW_SUCCESS) return r;
  if (!pass) {
    cw_context *cur = cw_get_context();
    if (cur && cur->host) return cw__fail(CW_ERROR_UNSUPPORTED, "cw_draw is not supported on a CPU context");
    return cw__fail(CW_ERROR_INVALID_VALUE, "cw_draw: pass is NULL");
  }
  cw_draw_config zero;
  if (!cfg) {
    memset(&zero, 0, sizeof zero);
    cfg = &zero;
  }
  cw_context *c = pass->ctx;
  pthread_mutex_lock(&c->lock);
  r = cw__draw(c, mode, pass, cfg);
  pthread_mutex_unlock(&c->lock);
  return r;
}
