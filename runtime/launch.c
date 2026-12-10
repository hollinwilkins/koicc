/* launch.c - argument resolution, the module cache and kernel launches.
 *
 * Kernels and shaders share the binding model: one storage binding per
 * distinct allocation their pointers point into (an "alias pattern"), the
 * argument block (immediates or a uniform buffer) and one binding per
 * texture or sampler. A compiled module is cached per kernel for each
 * binding key: alias pattern, read-only bindings, handle binding types and
 * the argument block's form. */
#include "rt.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static _Thread_local cwua_dim3 tls_groups;
static _Thread_local cwua_result tls_launch_result;

void cwua__set_launch(cwua_dim3 groups) { tls_groups = groups; }
void rt_set_launch_result(cwua_result r) { tls_launch_result = r; }
cwua_result cwua__take_launch_result(void) {
  cwua_result r = tls_launch_result;
  tls_launch_result = CWUA_SUCCESS;
  return r;
}

/* ------------------------------------------------------------- arguments */
static WGPUShaderStage stage_bit(const cwua__kernel *k) {
  return k->stage == CWUA__STAGE_VERTEX     ? WGPUShaderStage_Vertex
         : k->stage == CWUA__STAGE_FRAGMENT ? WGPUShaderStage_Fragment
                                            : WGPUShaderStage_Compute;
}
static const char *what(const cwua__kernel *k) { return k->stage == CWUA__STAGE_COMPUTE ? "kernel" : "shader"; }

/* The view a texture parameter binds, and its binding's sample type. */
static cwua_result bind_texture(cwua_context *c, const cwua__kernel *k, const cwua__param *p, struct cwua__texture *t,
                                rt_handle *h) {
  if (!t) return rt_fail(CWUA_ERROR_INVALID_VALUE, "%s %s: texture argument '%s' is NULL", what(k), k->name, p->name);
  if (t->ctx != c)
    return rt_fail(CWUA_ERROR_INVALID_VALUE, "%s %s: texture '%s' belongs to another context", what(k), k->name, p->name);
  const rt_format *f = rt_format_info(t->format);
  char kind = f ? f->kind : 'f';
  int ms = (p->flags & CWUA__P_MULTISAMPLED) != 0;
  if (ms != (t->samples > 1))
    return rt_fail(CWUA_ERROR_INVALID_VALUE, "%s %s: parameter '%s' takes a %smultisampled texture", what(k), k->name,
                   p->name, ms ? "" : "non-");
  WGPUTextureAspect aspect = WGPUTextureAspect_All;
  int single = 0;
  if (p->kind == CWUA__PARAM_STORAGE_TEXTURE) {
    const rt_format *want = rt_format_by_name(p->format);
    if (want && want->format != t->format)
      return rt_fail(CWUA_ERROR_INVALID_VALUE, "%s %s: parameter '%s' takes %s textures, not %s", what(k), k->name,
                     p->name, p->format, f ? f->name : "this format");
    single = 1;
    unsigned acc = p->flags & (CWUA__P_READ | CWUA__P_WRITE);
    h->type = acc == (CWUA__P_READ | CWUA__P_WRITE) ? WGPUStorageTextureAccess_ReadWrite
              : acc == CWUA__P_READ                 ? WGPUStorageTextureAccess_ReadOnly
                                                    : WGPUStorageTextureAccess_WriteOnly;
  } else {
    switch (p->sample) {
    case CWUA__S_DEPTH:
      if (kind != 'd' && kind != 'D')
        return rt_fail(CWUA_ERROR_INVALID_VALUE, "%s %s: parameter '%s' takes a depth texture", what(k), k->name, p->name);
      aspect = WGPUTextureAspect_DepthOnly;
      h->type = WGPUTextureSampleType_Depth;
      break;
    case CWUA__S_SINT:
      if (kind != 's')
        return rt_fail(CWUA_ERROR_INVALID_VALUE, "%s %s: parameter '%s' takes a signed integer texture", what(k),
                       k->name, p->name);
      h->type = WGPUTextureSampleType_Sint;
      break;
    case CWUA__S_UINT:
      if (kind == 'S' || kind == 'D') aspect = WGPUTextureAspect_StencilOnly;
      else if (kind != 'i')
        return rt_fail(CWUA_ERROR_INVALID_VALUE, "%s %s: parameter '%s' takes an unsigned integer texture", what(k),
                       k->name, p->name);
      h->type = WGPUTextureSampleType_Uint;
      break;
    default:
      if (kind == 's' || kind == 'i' || kind == 'S')
        return rt_fail(CWUA_ERROR_INVALID_VALUE, "%s %s: parameter '%s' takes a float texture", what(k), k->name, p->name);
      if (kind == 'd' || kind == 'D') aspect = WGPUTextureAspect_DepthOnly;
      h->type = kind == 'f' || (kind == 'u' && c->float32_filterable) ? WGPUTextureSampleType_Float
                                                                       : WGPUTextureSampleType_UnfilterableFloat;
      break;
    }
  }
  h->view = rt_texture_view(c, t, (WGPUTextureViewDimension)p->dim, aspect, single);
  return h->view ? CWUA_SUCCESS : CWUA_ERROR_VALIDATION;
}

cwua_result rt_resolve_stage(cwua_context *c, const cwua__kernel *k, void *const *ptrs, const void *args_in,
                             void *const *handles, int allow_imm, rt_stage *s, unsigned char *args) {
  memset(s, 0, offsetof(rt_stage, key));
  s->key[0] = 0;
  s->k = k;
  s->args = args;
  if (k->args_size) memcpy(args, args_in, k->args_size);
  int graphics = k->stage != CWUA__STAGE_COMPUTE;
  size_t keylen = 0;
  unsigned nbuf = 0, np = 0;
  for (unsigned i = 0; i < k->nparams; ++i) {
    const cwua__param *p = &k->params[i];
    if (p->kind == CWUA__PARAM_VERTEX || p->kind == CWUA__PARAM_INSTANCE) {
      size_t off;
      rt_alloc *a = rt_lookup(c, ptrs[np], &off);
      if (!a)
        return rt_fail(CWUA_ERROR_INVALID_VALUE, "shader %s: vertex attribute argument '%s' (%p) is not a device pointer",
                       k->name, p->name, ptrs[np]);
      if (off % 4)
        return rt_fail(CWUA_ERROR_INVALID_VALUE, "shader %s: vertex attribute argument '%s' is not 4-byte aligned",
                       k->name, p->name);
      if (p->offset >= CWUA__MAX_VERTEX_BUFFERS)
        return rt_fail(CWUA_ERROR_LIMIT_EXCEEDED, "shader %s has more than %d vertex attribute parameters", k->name,
                       CWUA__MAX_VERTEX_BUFFERS);
      s->vb[p->offset].buf = a->buf;
      s->vb[p->offset].off = off;
      s->vb[p->offset].size = a->size - off;
      if (p->offset + 1 > s->nvb) s->nvb = p->offset + 1;
      ++np;
      continue;
    }
    if (p->kind != CWUA__PARAM_BUFFER) continue;
    if (nbuf >= CWUA__MAX_BINDINGS)
      return rt_fail(CWUA_ERROR_LIMIT_EXCEEDED, "%s %s has more than %d pointer parameters", what(k), k->name,
                     CWUA__MAX_BINDINGS);
    size_t off;
    rt_alloc *a = rt_lookup(c, ptrs[np], &off);
    if (!a)
      return rt_fail(CWUA_ERROR_INVALID_VALUE, "%s %s: argument '%s' (%p) is not a device pointer", what(k), k->name,
                     p->name, ptrs[np]);
    if (off % p->size)
      return rt_fail(CWUA_ERROR_INVALID_VALUE, "%s %s: argument '%s' is not aligned to its %u-byte element type", what(k),
                     k->name, p->name, p->size);
    unsigned j = 0;
    while (j < s->nbind && s->bound[j] != a) ++j;
    if (j == s->nbind) {
      if (a->size > c->limits.maxStorageBufferBindingSize)
        return rt_fail(CWUA_ERROR_LIMIT_EXCEEDED,
                       "%s %s: argument '%s' points into a %zu-byte allocation; the device can bind at most %llu bytes",
                       what(k), k->name, p->name, a->size, (unsigned long long)c->limits.maxStorageBufferBindingSize);
      s->bound[j] = a;
      s->elem_of[j] = p->wgsl_type;
      s->readonly[j] = graphics; /* cleared below by a pointer to non-const */
      ++s->nbind;
    } else if (strcmp(s->elem_of[j], p->wgsl_type)) {
      return rt_fail(CWUA_ERROR_INVALID_VALUE,
                     "%s %s: argument '%s' points into the same allocation as another argument with a different "
                     "element type (%s vs %s)",
                     what(k), k->name, p->name, p->wgsl_type, s->elem_of[j]);
    }
    if (!(p->flags & CWUA__P_CONST)) s->readonly[j] = 0;
    s->binding_of[nbuf] = j;
    uint32_t eoff = (uint32_t)(off / p->size);
    memcpy(args + p->offset, &eoff, 4);
    ++nbuf;
    ++np;
  }
  if (s->nbind > c->limits.maxStorageBuffersPerShaderStage)
    return rt_fail(CWUA_ERROR_LIMIT_EXCEEDED, "%s %s uses %u distinct buffers; the device allows %u per %s", what(k),
                   k->name, s->nbind, c->limits.maxStorageBuffersPerShaderStage, k->stage ? "stage" : "kernel");
  for (unsigned b = 0; b < nbuf; ++b)
    keylen += snprintf(s->key + keylen, sizeof s->key - keylen, "%s%u%s", b ? "," : "", s->binding_of[b],
                       s->readonly[s->binding_of[b]] ? "r" : "");
  if (!nbuf) keylen = snprintf(s->key, sizeof s->key, "none");

  /* Handles. */
  unsigned nh = 0;
  for (unsigned i = 0; i < k->nparams; ++i) {
    const cwua__param *p = &k->params[i];
    if (p->kind != CWUA__PARAM_TEXTURE && p->kind != CWUA__PARAM_STORAGE_TEXTURE && p->kind != CWUA__PARAM_SAMPLER)
      continue;
    rt_handle *h = &s->h[p->offset];
    if (p->kind == CWUA__PARAM_SAMPLER) {
      struct cwua__sampler *sm = handles[nh];
      if (!sm) return rt_fail(CWUA_ERROR_INVALID_VALUE, "%s %s: sampler argument '%s' is NULL", what(k), k->name, p->name);
      if (sm->ctx != c)
        return rt_fail(CWUA_ERROR_INVALID_VALUE, "%s %s: sampler '%s' belongs to another context", what(k), k->name,
                       p->name);
      int cmp = (p->flags & CWUA__P_COMPARISON) != 0;
      if (cmp != (sm->type == WGPUSamplerBindingType_Comparison))
        return rt_fail(CWUA_ERROR_INVALID_VALUE, "%s %s: parameter '%s' takes a %scomparison sampler", what(k), k->name,
                       p->name, cmp ? "" : "non-");
      h->sampler = sm->sampler;
      h->type = sm->type;
    } else {
      cwua_result r = bind_texture(c, k, p, handles[nh], h);
      if (r != CWUA_SUCCESS) return r;
    }
    if (p->offset + 1 > s->nh) s->nh = p->offset + 1;
    keylen += snprintf(s->key + keylen, sizeof s->key - keylen, "%s%u", nh ? "," : "|", h->type);
    ++nh;
  }
  /* Argument block: immediates when supported and it fits, else a uniform
   * buffer. A struct or array passed by value needs the uniform buffer to
   * have storage layout; without uniform_buffer_standard_layout (Firefox)
   * the block goes in a read-only storage buffer instead. Each needs its
   * own module. */
  s->imm = allow_imm && k->args_decl[0] && c->immediates && k->args_size <= c->limits.maxImmediateSize &&
           !(k->flags & CWUA__NO_IMMEDIATES);
  s->args_storage = !s->imm && (k->flags & CWUA__UNIFORM_STD) && !c->std_uniform;
  if (keylen + 3 < sizeof s->key) strcat(s->key, s->imm ? ".i" : s->args_storage ? ".s" : ".u");
  return CWUA_SUCCESS;
}

/* ------------------------------------------------------------- module cache */
typedef struct rt_kstate {
  struct rt_kstate *next_state; /* list of all kernel states, for cleanup */
  rt_module *modules;
} rt_kstate;

static pthread_mutex_t g_lock = PTHREAD_MUTEX_INITIALIZER;
static rt_kstate *g_states;

void rt_release_pipelines(cwua_context *c) {
  pthread_mutex_lock(&g_lock);
  for (rt_kstate *s = g_states; s; s = s->next_state) {
    rt_module **pp = &s->modules;
    while (*pp) {
      rt_module *m = *pp;
      if (m->ctx != c) {
        pp = &m->next;
        continue;
      }
      *pp = m->next;
      if (m->pipe) wgpuComputePipelineRelease(m->pipe);
      if (m->mod) wgpuShaderModuleRelease(m->mod);
      for (int i = 0; i < 2; ++i)
        if (m->bgl[i]) wgpuBindGroupLayoutRelease(m->bgl[i]);
      free(m);
    }
  }
  pthread_mutex_unlock(&g_lock);
}

void rt_dump_wgsl(const cwua__kernel *k, const char *key, const char *wgsl) {
  const char *dir = getenv("CWUA_DUMP_WGSL");
  if (!dir || !*dir) return;
  char path[1024];
  snprintf(path, sizeof path, "%s/%s.%s.wgsl", dir, k->name, key);
  for (char *q = path + strlen(dir) + 1; *q; ++q)
    if (*q == ',' || *q == '|') *q = '_';
    else if (*q == '.' && strcmp(q, ".wgsl")) *q = '-';
  FILE *f = fopen(path, "w");
  if (!f) return;
  fputs(wgsl, f);
  fclose(f);
}

static void release_module(rt_module *m) {
  if (m->pipe) wgpuComputePipelineRelease(m->pipe);
  if (m->mod) wgpuShaderModuleRelease(m->mod);
  for (int i = 0; i < 2; ++i)
    if (m->bgl[i]) wgpuBindGroupLayoutRelease(m->bgl[i]);
  free(m);
}

/* Appends the compiler's error messages to the error string. Some
 * implementations (Firefox) leave them out of the validation error. */
static void on_compilation_info(WGPUCompilationInfoRequestStatus status, const WGPUCompilationInfo *info,
                                void *ud1, void *ud2) {
  (void)ud2;
  if (status != WGPUCompilationInfoRequestStatus_Success || !info) return;
  char *buf = ud1;
  size_t len = strlen(buf);
  for (size_t i = 0; i < info->messageCount && len + 1 < 1024; ++i) {
    const WGPUCompilationMessage *msg = &info->messages[i];
    if (msg->type != WGPUCompilationMessageType_Error || !msg->message.data) continue;
    char text[512];
    snprintf(text, sizeof text, "%.*s",
             (int)(msg->message.length == WGPU_STRLEN ? strlen(msg->message.data) : msg->message.length),
             msg->message.data);
    if (strstr(cwua_get_error_string(), text)) continue; /* already in the validation error */
    len += snprintf(buf + len, 1024 - len, "\n  line %llu: %s", (unsigned long long)msg->lineNum, text);
    if (len >= 1024) len = 1023;
  }
}

static void add_compilation_info(cwua_context *c, WGPUShaderModule mod) {
  if (!mod) return;
  char buf[1024] = "";
  WGPUCompilationInfoCallbackInfo ci = WGPU_COMPILATION_INFO_CALLBACK_INFO_INIT;
  ci.mode = WGPUCallbackMode_WaitAnyOnly;
  ci.callback = on_compilation_info;
  ci.userdata1 = buf;
  rt_wait(c, wgpuShaderModuleGetCompilationInfo(mod, ci));
  if (buf[0]) {
    char err[2048];
    snprintf(err, sizeof err, "%s%s", cwua_get_error_string(), buf);
    rt_fail(CWUA_ERROR_INVALID_KERNEL, "%s", err);
  }
}

/* Finds or creates the module (and for kernels the pipeline). Caller holds
 * the context lock. */
rt_module *rt_get_module(cwua_context *c, rt_stage *s, cwua_result *r) {
  const cwua__kernel *k = s->k;
  pthread_mutex_lock(&g_lock);
  rt_kstate *st = *k->state;
  if (!st) {
    st = calloc(1, sizeof *st);
    if (!st) {
      pthread_mutex_unlock(&g_lock);
      *r = rt_fail(CWUA_ERROR_OUT_OF_MEMORY, "out of host memory");
      return NULL;
    }
    st->next_state = g_states;
    g_states = st;
    *k->state = st;
  }
  for (rt_module *m = st->modules; m; m = m->next)
    if (m->ctx == c && !strcmp(m->key, s->key)) {
      pthread_mutex_unlock(&g_lock);
      return m;
    }
  pthread_mutex_unlock(&g_lock);

  unsigned flags;
  if (rt_kernel_flags(k, &flags)) {
    *r = CWUA_ERROR_INVALID_KERNEL;
    return NULL;
  }
  if ((flags & CWUA__F16) && !c->f16) {
    *r = rt_fail(CWUA_ERROR_UNSUPPORTED, "%s %s uses half precision (f16), but the device lacks shader-f16", what(k),
                 k->name);
    return NULL;
  }
  char *wgsl = rt_link_module(s);
  if (!wgsl) {
    *r = CWUA_ERROR_INVALID_KERNEL;
    return NULL;
  }
  rt_dump_wgsl(k, s->key, wgsl);
  rt_module *m = calloc(1, sizeof *m);
  if (!m) {
    free(wgsl);
    *r = rt_fail(CWUA_ERROR_OUT_OF_MEMORY, "out of host memory");
    return NULL;
  }
  m->ctx = c;
  snprintf(m->key, sizeof m->key, "%s", s->key);

  /* Explicit layouts: every buffer binding plus the argument block, whether
   * or not the body uses them; and every handle. */
  WGPUShaderStage vis = stage_bit(k);
  WGPUBindGroupLayoutEntry e[CWUA__MAX_BINDINGS + CWUA__MAX_HANDLES + 1];
  unsigned ne = 0;
  for (unsigned j = 0; j < s->nbind; ++j) {
    WGPUBindGroupLayoutEntry x = WGPU_BIND_GROUP_LAYOUT_ENTRY_INIT;
    x.binding = j;
    x.visibility = vis;
    x.buffer.type = s->readonly[j] ? WGPUBufferBindingType_ReadOnlyStorage : WGPUBufferBindingType_Storage;
    e[ne++] = x;
  }
  if (k->args_decl[0] && !s->imm) {
    WGPUBindGroupLayoutEntry x = WGPU_BIND_GROUP_LAYOUT_ENTRY_INIT;
    x.binding = s->nbind;
    x.visibility = vis;
    x.buffer.type = s->args_storage ? WGPUBufferBindingType_ReadOnlyStorage : WGPUBufferBindingType_Uniform;
    e[ne++] = x;
  }
  rt_push_scope(c);
  WGPUBindGroupLayoutDescriptor ld = WGPU_BIND_GROUP_LAYOUT_DESCRIPTOR_INIT;
  if (ne || k->stage == CWUA__STAGE_COMPUTE) {
    ld.entryCount = ne;
    ld.entries = e;
    m->bgl[0] = wgpuDeviceCreateBindGroupLayout(c->device, &ld);
  }
  ne = 0;
  for (unsigned i = 0; i < k->nparams; ++i) {
    const cwua__param *p = &k->params[i];
    WGPUBindGroupLayoutEntry x = WGPU_BIND_GROUP_LAYOUT_ENTRY_INIT;
    x.binding = p->offset;
    x.visibility = vis;
    const rt_handle *h = &s->h[p->offset];
    if (p->kind == CWUA__PARAM_SAMPLER) {
      x.sampler.type = (WGPUSamplerBindingType)h->type;
    } else if (p->kind == CWUA__PARAM_TEXTURE) {
      x.texture.sampleType = (WGPUTextureSampleType)h->type;
      x.texture.viewDimension = (WGPUTextureViewDimension)p->dim;
      x.texture.multisampled = (p->flags & CWUA__P_MULTISAMPLED) != 0;
    } else if (p->kind == CWUA__PARAM_STORAGE_TEXTURE) {
      const rt_format *f = rt_format_by_name(p->format);
      x.storageTexture.access = (WGPUStorageTextureAccess)h->type;
      x.storageTexture.format = f ? f->format : WGPUTextureFormat_Undefined;
      x.storageTexture.viewDimension = (WGPUTextureViewDimension)p->dim;
    } else continue;
    e[ne++] = x;
  }
  if (ne) {
    ld.entryCount = ne;
    ld.entries = e;
    m->bgl[1] = wgpuDeviceCreateBindGroupLayout(c->device, &ld);
  }
  WGPUShaderSourceWGSL src = WGPU_SHADER_SOURCE_WGSL_INIT;
  src.code = RT_SV(wgsl);
  WGPUShaderModuleDescriptor md = WGPU_SHADER_MODULE_DESCRIPTOR_INIT;
  md.nextInChain = &src.chain;
  md.label = RT_SV(k->name);
  m->mod = wgpuDeviceCreateShaderModule(c->device, &md);
  if (k->stage == CWUA__STAGE_COMPUTE) {
    WGPUPipelineLayoutDescriptor pld = WGPU_PIPELINE_LAYOUT_DESCRIPTOR_INIT;
    pld.bindGroupLayoutCount = m->bgl[1] ? 2 : 1;
    pld.bindGroupLayouts = m->bgl;
    if (s->imm) pld.immediateSize = k->args_size;
    WGPUPipelineLayout pl = wgpuDeviceCreatePipelineLayout(c->device, &pld);
    WGPUComputePipelineDescriptor pd = WGPU_COMPUTE_PIPELINE_DESCRIPTOR_INIT;
    pd.label = RT_SV(k->name);
    pd.layout = pl;
    pd.compute.module = m->mod;
    pd.compute.entryPoint = RT_SV("cw_main");
    m->pipe = wgpuDeviceCreateComputePipeline(c->device, &pd);
    wgpuPipelineLayoutRelease(pl);
  }
  char msg[256];
  snprintf(msg, sizeof msg, "%s %s (%s): WGSL module rejected", what(k), k->name, k->source);
  *r = rt_pop_scope_now(c, CWUA_ERROR_INVALID_KERNEL, msg);
  if (*r == CWUA_ERROR_INVALID_KERNEL) add_compilation_info(c, m->mod);
  if (k->stage == CWUA__STAGE_COMPUTE) {
    wgpuShaderModuleRelease(m->mod);
    m->mod = NULL;
  }
  free(wgsl);
  if (*r != CWUA_SUCCESS) {
    release_module(m);
    return NULL;
  }
  pthread_mutex_lock(&g_lock);
  m->next = st->modules;
  st->modules = m;
  pthread_mutex_unlock(&g_lock);
  return m;
}

void rt_make_groups(cwua_context *c, rt_stage *s, rt_module *m, WGPUBindGroup out[2], WGPUBuffer *ub) {
  const cwua__kernel *k = s->k;
  WGPUBindGroupEntry e[CWUA__MAX_BINDINGS + CWUA__MAX_HANDLES + 1];
  unsigned ne = 0;
  *ub = NULL;
  out[0] = out[1] = NULL;
  for (unsigned j = 0; j < s->nbind; ++j) {
    WGPUBindGroupEntry x = WGPU_BIND_GROUP_ENTRY_INIT;
    x.binding = j;
    x.buffer = s->bound[j]->buf;
    x.size = WGPU_WHOLE_SIZE;
    e[ne++] = x;
  }
  if (k->args_decl[0] && !s->imm) {
    WGPUBufferDescriptor bd = WGPU_BUFFER_DESCRIPTOR_INIT;
    bd.size = k->args_size;
    bd.usage = (s->args_storage ? WGPUBufferUsage_Storage : WGPUBufferUsage_Uniform) | WGPUBufferUsage_CopyDst;
    *ub = wgpuDeviceCreateBuffer(c->device, &bd);
    wgpuQueueWriteBuffer(c->queue, *ub, 0, s->args, k->args_size);
    WGPUBindGroupEntry x = WGPU_BIND_GROUP_ENTRY_INIT;
    x.binding = s->nbind;
    x.buffer = *ub;
    x.size = WGPU_WHOLE_SIZE;
    e[ne++] = x;
  }
  WGPUBindGroupDescriptor bgd = WGPU_BIND_GROUP_DESCRIPTOR_INIT;
  if (m->bgl[0]) {
    bgd.layout = m->bgl[0];
    bgd.entryCount = ne;
    bgd.entries = e;
    out[0] = wgpuDeviceCreateBindGroup(c->device, &bgd);
  }
  ne = 0;
  for (unsigned i = 0; i < s->nh; ++i) {
    WGPUBindGroupEntry x = WGPU_BIND_GROUP_ENTRY_INIT;
    x.binding = i;
    if (s->h[i].sampler) x.sampler = s->h[i].sampler;
    else x.textureView = s->h[i].view;
    e[ne++] = x;
  }
  if (m->bgl[1]) {
    bgd.layout = m->bgl[1];
    bgd.entryCount = ne;
    bgd.entries = e;
    out[1] = wgpuDeviceCreateBindGroup(c->device, &bgd);
  }
}

/* ------------------------------------------------------------- launch */
static cwua_result launch(cwua_context *c, const cwua__kernel *k, void *const *ptrs, const void *args_in,
                          void *const *handles) {
  cwua_dim3 g = tls_groups;
  if (c->lost) return rt_fail(CWUA_ERROR_DEVICE_LOST, "device lost: %s", c->sticky_msg);
  if (k->stage != CWUA__STAGE_COMPUTE)
    return rt_fail(CWUA_ERROR_INVALID_VALUE, "%s is a shader; draw it with cwua_draw", k->name);
  unsigned maxg = c->limits.maxComputeWorkgroupsPerDimension;
  if (g.x > maxg || g.y > maxg || g.z > maxg)
    return rt_fail(CWUA_ERROR_LIMIT_EXCEEDED, "kernel %s: grid (%u, %u, %u) exceeds the device limit of %u workgroups per dimension",
                   k->name, g.x, g.y, g.z, maxg);
  rt_stage *s = malloc(sizeof *s);
  unsigned char *args = malloc(k->args_size ? k->args_size : 1);
  cwua_result r = s && args ? CWUA_SUCCESS : rt_fail(CWUA_ERROR_OUT_OF_MEMORY, "out of host memory");
  if (r == CWUA_SUCCESS) r = rt_resolve_stage(c, k, ptrs, args_in, handles, 1, s, args);
  rt_module *m = NULL;
  if (r == CWUA_SUCCESS) m = rt_get_module(c, s, &r);
  if (m && g.x && g.y && g.z) { /* an empty grid does nothing */
    rt_push_scope(c);
    WGPUBindGroup bg[2];
    WGPUBuffer ub;
    rt_make_groups(c, s, m, bg, &ub);
    WGPUCommandEncoder enc = wgpuDeviceCreateCommandEncoder(c->device, NULL);
    WGPUComputePassEncoder pass = wgpuCommandEncoderBeginComputePass(enc, NULL);
    wgpuComputePassEncoderSetPipeline(pass, m->pipe);
    for (int i = 0; i < 2; ++i)
      if (bg[i]) wgpuComputePassEncoderSetBindGroup(pass, i, bg[i], 0, NULL);
    if (s->imm) wgpuComputePassEncoderSetImmediates(pass, 0, args, k->args_size);
    wgpuComputePassEncoderDispatchWorkgroups(pass, g.x, g.y, g.z);
    wgpuComputePassEncoderEnd(pass);
    WGPUCommandBuffer cb = wgpuCommandEncoderFinish(enc, NULL);
    wgpuQueueSubmit(c->queue, 1, &cb);
    wgpuCommandBufferRelease(cb);
    wgpuComputePassEncoderRelease(pass);
    wgpuCommandEncoderRelease(enc);
    for (int i = 0; i < 2; ++i)
      if (bg[i]) wgpuBindGroupRelease(bg[i]);
    if (ub) wgpuBufferRelease(ub);
    rt_pop_scope_async(c);
  }
  free(s);
  free(args);
  return r;
}

void cwua__launch(const cwua__kernel *k, void *const *ptrs, const void *args, void *const *handles) {
  if (rt_in_draw(k)) return;
  cwua_result r = CWUA_SUCCESS;
  cwua_context *c = rt_current(&r);
  if (c) {
    pthread_mutex_lock(&c->lock);
    r = launch(c, k, ptrs, args, handles);
    pthread_mutex_unlock(&c->lock);
  }
  tls_launch_result = r;
}
