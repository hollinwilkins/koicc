/* render.c - render passes, render pipelines and draws.
 *
 * cwua_draw expands to calls of the two shaders' stubs between
 * cwua__draw_begin and cwua__draw_end. Each stub hands its converted
 * arguments to cwua__shader_args; cwua__draw_end resolves them like a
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
struct cwua_render_pass {
  cwua_context *ctx;
  WGPUCommandEncoder enc; /* NULL for a wrapped pass */
  WGPURenderPassEncoder pass;
  unsigned ncolor;
  WGPUTextureFormat color[CWUA_MAX_COLOR_ATTACHMENTS];
  WGPUTextureFormat depth;
  uint32_t samples;
};

const WGPUBlendState cwua_blend_alpha = {
    .color = {.operation = WGPUBlendOperation_Add, .srcFactor = WGPUBlendFactor_SrcAlpha,
              .dstFactor = WGPUBlendFactor_OneMinusSrcAlpha},
    .alpha = {.operation = WGPUBlendOperation_Add, .srcFactor = WGPUBlendFactor_One,
              .dstFactor = WGPUBlendFactor_OneMinusSrcAlpha}};
const WGPUBlendState cwua_blend_additive = {
    .color = {.operation = WGPUBlendOperation_Add, .srcFactor = WGPUBlendFactor_One, .dstFactor = WGPUBlendFactor_One},
    .alpha = {.operation = WGPUBlendOperation_Add, .srcFactor = WGPUBlendFactor_One, .dstFactor = WGPUBlendFactor_One}};
const WGPUBlendState cwua_blend_premultiplied = {
    .color = {.operation = WGPUBlendOperation_Add, .srcFactor = WGPUBlendFactor_One,
              .dstFactor = WGPUBlendFactor_OneMinusSrcAlpha},
    .alpha = {.operation = WGPUBlendOperation_Add, .srcFactor = WGPUBlendFactor_One,
              .dstFactor = WGPUBlendFactor_OneMinusSrcAlpha}};

static int has_depth(WGPUTextureFormat f) {
  const rt_format *i = rt_format_info(f);
  return i && (i->kind == 'd' || i->kind == 'D');
}
static int has_stencil(WGPUTextureFormat f) {
  const rt_format *i = rt_format_info(f);
  return i && (i->kind == 'S' || i->kind == 'D');
}

/* Formats and sample count of desc's attachments (and their views when
 * views is not NULL). */
static cwua_result pass_formats(cwua_context *c, const cwua_render_pass_desc *d, cwua_render_pass *p,
                                WGPURenderPassColorAttachment *ca, WGPURenderPassDepthStencilAttachment *da,
                                const char *what) {
  p->samples = 0;
  for (unsigned i = 0; i < CWUA_MAX_COLOR_ATTACHMENTS; ++i) {
    const cwua_color_attachment *a = &d->color[i];
    if (!a->texture && !a->view) break;
    uint32_t s;
    if (a->texture) {
      if (a->texture->ctx != c)
        return rt_fail(CWUA_ERROR_INVALID_VALUE, "%s: color attachment %u belongs to another context", what, i);
      p->color[i] = a->texture->format;
      s = a->texture->samples;
    } else {
      if (!a->format)
        return rt_fail(CWUA_ERROR_INVALID_VALUE, "%s: color attachment %u is a view without a format", what, i);
      p->color[i] = a->format;
      s = a->sample_count ? a->sample_count : 1;
    }
    if (p->samples && s != p->samples)
      return rt_fail(CWUA_ERROR_INVALID_VALUE, "%s: attachments have different sample counts (%u and %u)", what,
                     p->samples, s);
    p->samples = s;
    if (ca) {
      WGPURenderPassColorAttachment x = WGPU_RENDER_PASS_COLOR_ATTACHMENT_INIT;
      x.view = a->texture ? rt_texture_view(c, a->texture, 0, WGPUTextureAspect_All, 1) : a->view;
      if (a->texture && a->texture->dim == WGPUTextureDimension_3D) x.depthSlice = a->depth_slice;
      else if (!a->texture && a->depth_slice) x.depthSlice = a->depth_slice;
      if (a->resolve_texture) x.resolveTarget = rt_texture_view(c, a->resolve_texture, 0, WGPUTextureAspect_All, 1);
      else x.resolveTarget = a->resolve_view;
      x.loadOp = a->load_op ? a->load_op : WGPULoadOp_Clear;
      x.storeOp = a->store_op ? a->store_op : WGPUStoreOp_Store;
      x.clearValue = a->clear_value;
      ca[i] = x;
    }
    p->ncolor = i + 1;
  }
  p->depth = WGPUTextureFormat_Undefined;
  const cwua_depth_stencil_attachment *a = d->depth_stencil;
  if (a) {
    uint32_t s;
    if (a->texture) {
      if (a->texture->ctx != c)
        return rt_fail(CWUA_ERROR_INVALID_VALUE, "%s: the depth/stencil attachment belongs to another context", what);
      p->depth = a->texture->format;
      s = a->texture->samples;
    } else if (a->view) {
      if (!a->format)
        return rt_fail(CWUA_ERROR_INVALID_VALUE, "%s: the depth/stencil attachment is a view without a format", what);
      p->depth = a->format;
      s = a->sample_count ? a->sample_count : 1;
    } else return rt_fail(CWUA_ERROR_INVALID_VALUE, "%s: the depth/stencil attachment has no texture or view", what);
    if (p->samples && s != p->samples)
      return rt_fail(CWUA_ERROR_INVALID_VALUE, "%s: attachments have different sample counts (%u and %u)", what,
                     p->samples, s);
    p->samples = s;
    if (da) {
      WGPURenderPassDepthStencilAttachment x = WGPU_RENDER_PASS_DEPTH_STENCIL_ATTACHMENT_INIT;
      x.view = a->texture ? rt_texture_view(c, a->texture, 0, WGPUTextureAspect_All, 1) : a->view;
      if (has_depth(p->depth) || !rt_format_info(p->depth)) {
        x.depthReadOnly = a->depth_read_only != 0;
        if (!a->depth_read_only) {
          x.depthLoadOp = a->depth_load_op ? a->depth_load_op : WGPULoadOp_Clear;
          x.depthStoreOp = a->depth_store_op ? a->depth_store_op : WGPUStoreOp_Store;
        }
        x.depthClearValue = a->depth_clear_value;
      }
      if (has_stencil(p->depth)) {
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
  if (!p->ncolor && !a) return rt_fail(CWUA_ERROR_INVALID_VALUE, "%s: the pass has no attachments", what);
  if (!p->samples) p->samples = 1;
  return CWUA_SUCCESS;
}

cwua_result cwua_render_pass_begin(const cwua_render_pass_desc *d, cwua_render_pass **out) {
  cwua_result r = CWUA_SUCCESS;
  cwua_context *c = rt_current(&r);
  if (!c) return r;
  if (!d || !out) return rt_fail(CWUA_ERROR_INVALID_VALUE, "cwua_render_pass_begin: desc and out must not be NULL");
  *out = NULL;
  cwua_render_pass *p = calloc(1, sizeof *p);
  if (!p) return rt_fail(CWUA_ERROR_OUT_OF_MEMORY, "out of host memory");
  WGPURenderPassColorAttachment ca[CWUA_MAX_COLOR_ATTACHMENTS];
  WGPURenderPassDepthStencilAttachment da;
  pthread_mutex_lock(&c->lock);
  if (c->lost) r = rt_fail(CWUA_ERROR_DEVICE_LOST, "device lost: %s", c->sticky_msg);
  else r = pass_formats(c, d, p, ca, &da, "cwua_render_pass_begin");
  if (r != CWUA_SUCCESS) {
    pthread_mutex_unlock(&c->lock);
    free(p);
    return r;
  }
  p->ctx = c;
  rt_push_scope(c);
  p->enc = wgpuDeviceCreateCommandEncoder(c->device, NULL);
  WGPURenderPassDescriptor rd = WGPU_RENDER_PASS_DESCRIPTOR_INIT;
  rd.label = RT_SV(d->label ? d->label : "cwua render pass");
  rd.colorAttachmentCount = p->ncolor;
  rd.colorAttachments = ca;
  rd.depthStencilAttachment = d->depth_stencil ? &da : NULL;
  rd.occlusionQuerySet = d->occlusion_query_set;
  rd.timestampWrites = d->timestamp_writes;
  p->pass = wgpuCommandEncoderBeginRenderPass(p->enc, &rd);
  rt_pop_scope_async(c);
  pthread_mutex_unlock(&c->lock);
  *out = p;
  return CWUA_SUCCESS;
}

cwua_result cwua_render_pass_wrap(WGPURenderPassEncoder enc, const cwua_render_pass_desc *d, cwua_render_pass **out) {
  cwua_result r = CWUA_SUCCESS;
  cwua_context *c = rt_current(&r);
  if (!c) return r;
  if (!enc || !d || !out)
    return rt_fail(CWUA_ERROR_INVALID_VALUE, "cwua_render_pass_wrap: encoder, desc and out must not be NULL");
  *out = NULL;
  cwua_render_pass *p = calloc(1, sizeof *p);
  if (!p) return rt_fail(CWUA_ERROR_OUT_OF_MEMORY, "out of host memory");
  r = pass_formats(c, d, p, NULL, NULL, "cwua_render_pass_wrap");
  if (r != CWUA_SUCCESS) {
    free(p);
    return r;
  }
  p->ctx = c;
  wgpuRenderPassEncoderAddRef(enc);
  p->pass = enc;
  *out = p;
  return CWUA_SUCCESS;
}

cwua_result cwua_render_pass_end(cwua_render_pass *p) {
  if (!p) return rt_fail(CWUA_ERROR_INVALID_VALUE, "cwua_render_pass_end: pass is NULL");
  cwua_context *c = p->ctx;
  pthread_mutex_lock(&c->lock);
  if (p->enc) {
    rt_push_scope(c);
    wgpuRenderPassEncoderEnd(p->pass);
    WGPUCommandBuffer cb = wgpuCommandEncoderFinish(p->enc, NULL);
    wgpuQueueSubmit(c->queue, 1, &cb);
    wgpuCommandBufferRelease(cb);
    wgpuCommandEncoderRelease(p->enc);
    rt_pop_scope_async(c);
  }
  wgpuRenderPassEncoderRelease(p->pass);
  pthread_mutex_unlock(&c->lock);
  free(p);
  return CWUA_SUCCESS;
}

WGPURenderPassEncoder cwua_render_pass_get_encoder(cwua_render_pass *p) { return p ? p->pass : NULL; }

void cwua_render_pass_set_viewport(cwua_render_pass *p, float x, float y, float w, float h, float zmin, float zmax) {
  wgpuRenderPassEncoderSetViewport(p->pass, x, y, w, h, zmin, zmax);
}
void cwua_render_pass_set_scissor(cwua_render_pass *p, uint32_t x, uint32_t y, uint32_t w, uint32_t h) {
  wgpuRenderPassEncoderSetScissorRect(p->pass, x, y, w, h);
}
void cwua_render_pass_set_blend_constant(cwua_render_pass *p, WGPUColor color) {
  wgpuRenderPassEncoderSetBlendConstant(p->pass, &color);
}
void cwua_render_pass_set_stencil_reference(cwua_render_pass *p, uint32_t ref) {
  wgpuRenderPassEncoderSetStencilReference(p->pass, ref);
}

/* ------------------------------------------------------------- pipelines */
/* Everything a render pipeline depends on, compared bytewise (built from a
 * zeroed struct, chain pointers cleared). Modules stand for their shader
 * and binding key: they live as long as the context. */
typedef struct {
  rt_module *vm, *fm;
  unsigned ncolor;
  WGPUTextureFormat color[CWUA_MAX_COLOR_ATTACHMENTS];
  WGPUTextureFormat depth;
  uint32_t samples;
  WGPUPrimitiveState prim;
  WGPUDepthStencilState ds;
  WGPUMultisampleState ms;
  int blended[CWUA_MAX_COLOR_ATTACHMENTS];
  WGPUBlendState blend[CWUA_MAX_COLOR_ATTACHMENTS];
  WGPUColorWriteMask mask[CWUA_MAX_COLOR_ATTACHMENTS];
} rt_pkey;

typedef struct rt_rpipe {
  struct rt_rpipe *next;
  rt_pkey key;
  WGPURenderPipeline pipe;
} rt_rpipe;

void rt_release_render(cwua_context *c) {
  while (c->rpipes) {
    rt_rpipe *p = c->rpipes;
    c->rpipes = p->next;
    wgpuRenderPipelineRelease(p->pipe);
    free(p);
  }
  if (c->empty_bg) wgpuBindGroupRelease(c->empty_bg);
  if (c->empty_bgl) wgpuBindGroupLayoutRelease(c->empty_bgl);
  c->empty_bg = NULL;
  c->empty_bgl = NULL;
}

static void ensure_empty(cwua_context *c) {
  if (c->empty_bgl) return;
  WGPUBindGroupLayoutDescriptor ld = WGPU_BIND_GROUP_LAYOUT_DESCRIPTOR_INIT;
  c->empty_bgl = wgpuDeviceCreateBindGroupLayout(c->device, &ld);
  WGPUBindGroupDescriptor bd = WGPU_BIND_GROUP_DESCRIPTOR_INIT;
  bd.layout = c->empty_bgl;
  c->empty_bg = wgpuDeviceCreateBindGroup(c->device, &bd);
}

/* Vertex formats by name, in WGPUVertexFormat order from Uint8 (1). */
static const char *const k_vformats[] = {
    "uint8",   "uint8x2",   "uint8x4",   "sint8",     "sint8x2",   "sint8x4",   "unorm8",    "unorm8x2",
    "unorm8x4", "snorm8",   "snorm8x2",  "snorm8x4",  "uint16",    "uint16x2",  "uint16x4",  "sint16",
    "sint16x2", "sint16x4", "unorm16",   "unorm16x2", "unorm16x4", "snorm16",   "snorm16x2", "snorm16x4",
    "float16", "float16x2", "float16x4", "float32",   "float32x2", "float32x3", "float32x4", "uint32",
    "uint32x2", "uint32x3", "uint32x4",  "sint32",    "sint32x2",  "sint32x3",  "sint32x4",  "unorm10_10_10_2",
    "unorm8x4_bgra", "snorm10_10_10_2"};
static WGPUVertexFormat vertex_format(const char *name) {
  for (unsigned i = 0; i < sizeof k_vformats / sizeof *k_vformats; ++i)
    if (!strcmp(k_vformats[i], name)) return (WGPUVertexFormat)(i + 1);
  return (WGPUVertexFormat)0;
}

#ifdef __EMSCRIPTEN__
/* Browsers that predate a vertex format throw a TypeError from
 * createRenderPipeline (Firefox 162: snorm10-10-10-2). Probe each format
 * once with a throwaway pipeline inside an error scope. */
EM_JS(int, cwua__js_vertex_format_ok, (WGPUDevice dev, const char *name), {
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
static int vertex_format_ok(cwua_context *c, WGPUVertexFormat f) {
  static signed char known[sizeof k_vformats / sizeof *k_vformats];
  if (f < 1 || f > sizeof known) return 1;
  if (!known[f - 1]) {
    char js[32];
    snprintf(js, sizeof js, "%s", k_vformats[f - 1]);
    for (char *q = js; *q; ++q)
      if (*q == '_') *q = '-';
    known[f - 1] = cwua__js_vertex_format_ok(c->device, js) ? 1 : -1;
  }
  return known[f - 1] > 0;
}
#else
static int vertex_format_ok(cwua_context *c, WGPUVertexFormat f) {
  (void)c, (void)f;
  return 1;
}
#endif

static int blendable(cwua_context *c, WGPUTextureFormat f) {
  const rt_format *i = rt_format_info(f);
  if (!i) return 1;
  return i->kind == 'f' || (i->kind == 'u' && wgpuDeviceHasFeature(c->device, WGPUFeatureName_Float32Blendable));
}

static WGPURenderPipeline get_render_pipeline(cwua_context *c, cwua_render_pass *pass, const cwua_draw_config *cfg,
                                              rt_stage *vs, rt_module *vm, rt_stage *fs, rt_module *fm,
                                              cwua_result *r) {
  rt_pkey key;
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
    if (!has_depth(pass->depth)) {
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
  const cwua__kernel *fk = fs ? fs->k : NULL;
  for (unsigned i = 0; i < key.ncolor; ++i) {
    const WGPUBlendState *b = cfg->targets[i].blend;
    if (!b && cfg->blend && blendable(c, pass->color[i])) b = cfg->blend;
    if (b) {
      key.blended[i] = 1;
      key.blend[i] = *b;
    }
    WGPUColorWriteMask m = cfg->targets[i].write_mask;
    key.mask[i] = i >= fk->ntargets || m == CWUA_COLOR_WRITE_NONE ? WGPUColorWriteMask_None
                  : m ? m
                      : WGPUColorWriteMask_All;
  }
  for (rt_rpipe *p = c->rpipes; p; p = p->next)
    if (!memcmp(&p->key, &key, sizeof key)) return p->pipe;

  /* Layout: vertex groups 0-1, fragment groups 2-3. */
  ensure_empty(c);
  WGPUBindGroupLayout bgl[4] = {vm->bgl[0] ? vm->bgl[0] : c->empty_bgl, vm->bgl[1] ? vm->bgl[1] : c->empty_bgl,
                                fm && fm->bgl[0] ? fm->bgl[0] : c->empty_bgl,
                                fm && fm->bgl[1] ? fm->bgl[1] : c->empty_bgl};
  WGPUVertexBufferLayout vbl[CWUA__MAX_VERTEX_BUFFERS];
  WGPUVertexAttribute va[64];
  unsigned nva = 0, nvb = 0;
  memset(vbl, 0, sizeof vbl);
  const cwua__kernel *vk = vs->k;
  for (unsigned i = 0; i < vk->nparams; ++i) {
    const cwua__param *p = &vk->params[i];
    if (p->kind != CWUA__PARAM_VERTEX && p->kind != CWUA__PARAM_INSTANCE) continue;
    WGPUVertexBufferLayout *l = &vbl[p->offset];
    l->stepMode = p->kind == CWUA__PARAM_INSTANCE ? WGPUVertexStepMode_Instance : WGPUVertexStepMode_Vertex;
    l->arrayStride = p->size;
    l->attributes = va + nva;
    for (unsigned j = 0; j < p->nattrs; ++j) {
      if (nva == sizeof va / sizeof *va) {
        *r = rt_fail(CWUA_ERROR_LIMIT_EXCEEDED, "shader %s has too many vertex attributes", vk->name);
        return NULL;
      }
      WGPUVertexAttribute *a = &va[nva++];
      memset(a, 0, sizeof *a);
      a->format = vertex_format(p->attrs[j].format);
      if (!vertex_format_ok(c, a->format)) {
        *r = rt_fail(CWUA_ERROR_UNSUPPORTED, "shader %s: vertex format %s is not supported here", vk->name,
                     p->attrs[j].format);
        return NULL;
      }
      a->offset = p->attrs[j].offset;
      a->shaderLocation = p->attrs[j].location;
      l->attributeCount++;
    }
    if (p->offset + 1 > nvb) nvb = p->offset + 1;
  }
  rt_push_scope(c);
  WGPUPipelineLayoutDescriptor pld = WGPU_PIPELINE_LAYOUT_DESCRIPTOR_INIT;
  pld.bindGroupLayoutCount = fm ? 4 : 2;
  pld.bindGroupLayouts = bgl;
  WGPUPipelineLayout pl = wgpuDeviceCreatePipelineLayout(c->device, &pld);
  WGPURenderPipelineDescriptor pd = WGPU_RENDER_PIPELINE_DESCRIPTOR_INIT;
  char label[256];
  snprintf(label, sizeof label, "%s/%s", vk->name, fk ? fk->name : "-");
  pd.label = RT_SV(label);
  pd.layout = pl;
  pd.vertex.module = vm->mod;
  pd.vertex.entryPoint = RT_SV("cw_main");
  pd.vertex.bufferCount = nvb;
  pd.vertex.buffers = vbl;
  pd.primitive = key.prim;
  pd.depthStencil = pass->depth ? &key.ds : NULL;
  pd.multisample = key.ms;
  WGPUColorTargetState ct[CWUA_MAX_COLOR_ATTACHMENTS];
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
    fst.entryPoint = RT_SV("cw_main");
    fst.targetCount = key.ncolor;
    fst.targets = ct;
    pd.fragment = &fst;
  }
  WGPURenderPipeline pipe = wgpuDeviceCreateRenderPipeline(c->device, &pd);
  wgpuPipelineLayoutRelease(pl);
  char msg[512];
  snprintf(msg, sizeof msg, "cwua_draw %s", label);
  *r = rt_pop_scope_now(c, CWUA_ERROR_VALIDATION, msg);
  if (*r != CWUA_SUCCESS) {
    if (pipe) wgpuRenderPipelineRelease(pipe);
    return NULL;
  }
  rt_rpipe *e = malloc(sizeof *e);
  if (!e) {
    wgpuRenderPipelineRelease(pipe);
    *r = rt_fail(CWUA_ERROR_OUT_OF_MEMORY, "out of host memory");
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
  const cwua__kernel *k;
  void *ptrs[CWUA__MAX_BINDINGS + CWUA__MAX_VERTEX_BUFFERS];
  void *handles[CWUA__MAX_HANDLES];
  unsigned char *args;
} rt_shader_call;

static _Thread_local struct {
  int active, mode, n;
  cwua_render_pass *pass;
  const cwua_draw_config *cfg;
  rt_shader_call call[2];
  cwua_result err;
} tls_draw;

void cwua__draw_begin(cwua_render_pass *pass, const cwua_draw_config *config, int mode) {
  tls_draw.active = 1;
  tls_draw.mode = mode;
  tls_draw.n = 0;
  tls_draw.pass = pass;
  tls_draw.cfg = config;
  tls_draw.err = CWUA_SUCCESS;
}

int rt_in_draw(const cwua__kernel *k) {
  if (!tls_draw.active) return 0;
  if (tls_draw.err == CWUA_SUCCESS)
    tls_draw.err = rt_fail(CWUA_ERROR_INVALID_VALUE, "cwua_draw: %s is a kernel, not a shader", k->name);
  return 1;
}

void cwua__shader_args(const cwua__kernel *k, void *const *ptrs, const void *args, void *const *handles) {
  if (!tls_draw.active) {
    rt_set_launch_result(rt_fail(CWUA_ERROR_INVALID_VALUE, "%s is a shader; draw it with cwua_draw", k->name));
    return;
  }
  if (tls_draw.err != CWUA_SUCCESS) return;
  if (tls_draw.n >= 2) {
    tls_draw.err = rt_fail(CWUA_ERROR_INTERNAL, "cwua_draw: too many shaders");
    return;
  }
  rt_shader_call *s = &tls_draw.call[tls_draw.n++];
  s->k = k;
  unsigned np = 0, nh = 0;
  for (unsigned i = 0; i < k->nparams; ++i) {
    unsigned kind = k->params[i].kind;
    if (kind == CWUA__PARAM_BUFFER || kind == CWUA__PARAM_VERTEX || kind == CWUA__PARAM_INSTANCE) {
      if (np < sizeof s->ptrs / sizeof *s->ptrs) s->ptrs[np] = ptrs[np];
      ++np;
    } else if (kind == CWUA__PARAM_TEXTURE || kind == CWUA__PARAM_STORAGE_TEXTURE || kind == CWUA__PARAM_SAMPLER) {
      if (nh < CWUA__MAX_HANDLES) s->handles[nh] = handles[nh];
      ++nh;
    }
  }
  free(s->args);
  s->args = malloc(k->args_size ? k->args_size : 1);
  if (!s->args) {
    tls_draw.err = rt_fail(CWUA_ERROR_OUT_OF_MEMORY, "out of host memory");
    return;
  }
  if (k->args_size) memcpy(s->args, args, k->args_size);
}

static void set_groups(cwua_context *c, WGPURenderPassEncoder pe, rt_stage *s, rt_module *m, unsigned first) {
  WGPUBindGroup bg[2];
  WGPUBuffer ub;
  rt_make_groups(c, s, m, bg, &ub);
  for (unsigned i = 0; i < 2; ++i) {
    wgpuRenderPassEncoderSetBindGroup(pe, first + i, bg[i] ? bg[i] : c->empty_bg, 0, NULL);
    if (bg[i]) wgpuBindGroupRelease(bg[i]);
  }
  if (ub) wgpuBufferRelease(ub);
}

static cwua_result draw(cwua_context *c, int mode, cwua_render_pass *pass, const cwua_draw_config *cfg) {
  if (c->lost) return rt_fail(CWUA_ERROR_DEVICE_LOST, "device lost: %s", c->sticky_msg);
  int nshaders = mode == 2 ? 1 : 2;
  if (tls_draw.n != nshaders) return rt_fail(CWUA_ERROR_INTERNAL, "cwua_draw: shader arguments missing");
  const cwua__kernel *vk = tls_draw.call[0].k, *fk = mode == 2 ? NULL : tls_draw.call[1].k;
  if (vk->stage != CWUA__STAGE_VERTEX)
    return rt_fail(CWUA_ERROR_INVALID_VALUE, "cwua_draw: %s is not a __vertex__ shader", vk->name);
  if (fk && fk->stage != CWUA__STAGE_FRAGMENT)
    return rt_fail(CWUA_ERROR_INVALID_VALUE, "cwua_draw: %s is not a __fragment__ shader", fk->name);
  if (fk && strcmp(vk->io_type, fk->io_type))
    return rt_fail(CWUA_ERROR_INVALID_VALUE, "cwua_draw: %s outputs %s, but %s takes %s", vk->name, vk->io_type,
                   fk->name, fk->io_type);
  if (pass->ctx != c) return rt_fail(CWUA_ERROR_INVALID_VALUE, "cwua_draw: the pass belongs to another context");
  rt_stage *st = malloc(2 * sizeof *st);
  if (!st) return rt_fail(CWUA_ERROR_OUT_OF_MEMORY, "out of host memory");
  rt_stage *vs = &st[0], *fs = fk ? &st[1] : NULL;
  unsigned char *vargs = malloc(vk->args_size + 1), *fargs = malloc((fk ? fk->args_size : 0) + 1);
  cwua_result r = vargs && fargs ? CWUA_SUCCESS : rt_fail(CWUA_ERROR_OUT_OF_MEMORY, "out of host memory");
  rt_module *vm = NULL, *fm = NULL;
  if (r == CWUA_SUCCESS)
    r = rt_resolve_stage(c, vk, tls_draw.call[0].ptrs, tls_draw.call[0].args, tls_draw.call[0].handles, 0, vs, vargs);
  if (r == CWUA_SUCCESS && fk)
    r = rt_resolve_stage(c, fk, tls_draw.call[1].ptrs, tls_draw.call[1].args, tls_draw.call[1].handles, 0, fs, fargs);
  if (r == CWUA_SUCCESS) vm = rt_get_module(c, vs, &r);
  if (r == CWUA_SUCCESS && fk) fm = rt_get_module(c, fs, &r);
  WGPURenderPipeline pipe = NULL;
  if (r == CWUA_SUCCESS) pipe = get_render_pipeline(c, pass, cfg, vs, vm, fs, fm, &r);
  /* Index and indirect buffers. */
  rt_alloc *ia = NULL, *ind = NULL;
  size_t ioff = 0, indoff = 0;
  WGPUIndexFormat ifmt = cfg->index_format ? cfg->index_format : WGPUIndexFormat_Uint32;
  if (r == CWUA_SUCCESS && cfg->indices) {
    ia = rt_lookup(c, cfg->indices, &ioff);
    if (!ia) r = rt_fail(CWUA_ERROR_INVALID_VALUE, "cwua_draw: indices (%p) is not a device pointer", cfg->indices);
    else if (ioff % (ifmt == WGPUIndexFormat_Uint16 ? 2 : 4))
      r = rt_fail(CWUA_ERROR_INVALID_VALUE, "cwua_draw: indices is not aligned to its index format");
  }
  if (r == CWUA_SUCCESS && cfg->indirect) {
    ind = rt_lookup(c, cfg->indirect, &indoff);
    if (!ind) r = rt_fail(CWUA_ERROR_INVALID_VALUE, "cwua_draw: indirect (%p) is not a device pointer", cfg->indirect);
    else if (indoff % 4) r = rt_fail(CWUA_ERROR_INVALID_VALUE, "cwua_draw: indirect is not 4-byte aligned");
  }
  if (r == CWUA_SUCCESS && mode != 1) {
    WGPURenderPassEncoder pe = pass->pass;
    rt_push_scope(c);
    wgpuRenderPassEncoderSetPipeline(pe, pipe);
    set_groups(c, pe, vs, vm, 0);
    if (fs) set_groups(c, pe, fs, fm, 2);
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
    rt_pop_scope_async(c);
  }
  free(vargs);
  free(fargs);
  free(st);
  return r;
}

cwua_result cwua__draw_end(void) {
  int mode = tls_draw.mode;
  cwua_render_pass *pass = tls_draw.pass;
  const cwua_draw_config *cfg = tls_draw.cfg;
  cwua_result r = tls_draw.err;
  tls_draw.active = 0;
  if (r != CWUA_SUCCESS) return r;
  if (!pass) return rt_fail(CWUA_ERROR_INVALID_VALUE, "cwua_draw: pass is NULL");
  cwua_draw_config zero;
  if (!cfg) {
    memset(&zero, 0, sizeof zero);
    cfg = &zero;
  }
  cwua_context *c = pass->ctx;
  pthread_mutex_lock(&c->lock);
  r = draw(c, mode, pass, cfg);
  pthread_mutex_unlock(&c->lock);
  return r;
}
