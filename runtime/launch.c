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

static _Thread_local cw_dim3 cw__tls_groups;
static _Thread_local cw_result cw__tls_launch_result;

void cw__set_launch(cw_dim3 groups) { cw__tls_groups = groups; }
void cw__set_launch_result(cw_result r) { cw__tls_launch_result = r; }
cw_result cw__take_launch_result(void) {
  cw_result r = cw__tls_launch_result;
  cw__tls_launch_result = CW_SUCCESS;
  return r;
}

/* ------------------------------------------------------------- arguments */
static WGPUShaderStage cw__stage_bit(const cw__kernel *k) {
  return k->stage == CW__STAGE_VERTEX     ? WGPUShaderStage_Vertex
         : k->stage == CW__STAGE_FRAGMENT ? WGPUShaderStage_Fragment
                                            : WGPUShaderStage_Compute;
}
static const char *cw__what(const cw__kernel *k) { return k->stage == CW__STAGE_COMPUTE ? "kernel" : "shader"; }
/* The group of the stage's runtime-bound buffers and argument block; its
 * handles are in the next one. */
static unsigned cw__group_base(const cw__kernel *k) { return k->stage == CW__STAGE_FRAGMENT ? 2 : 0; }

/* The view a texture parameter binds, and its binding's sample type. */
static cw_result cw__bind_texture(cw_context *c, const cw__kernel *k, const cw__param *p, struct cw__texture *t,
                                cw__handle *h) {
  if (!t) return cw__fail(CW_ERROR_INVALID_VALUE, "%s %s: texture argument '%s' is NULL", cw__what(k), k->name, p->name);
  if (t->ctx != c)
    return cw__fail(CW_ERROR_INVALID_VALUE, "%s %s: texture '%s' belongs to another context", cw__what(k), k->name, p->name);
  const cw__format *f = cw__format_info(t->format);
  char kind = f ? f->kind : 'f';
  int ms = (p->flags & CW__P_MULTISAMPLED) != 0;
  if (ms != (t->samples > 1))
    return cw__fail(CW_ERROR_INVALID_VALUE, "%s %s: parameter '%s' takes a %smultisampled texture", cw__what(k), k->name,
                   p->name, ms ? "" : "non-");
  WGPUTextureAspect aspect = WGPUTextureAspect_All;
  int single = 0;
  if (p->kind == CW__PARAM_STORAGE_TEXTURE) {
    const cw__format *want = cw__format_by_name(p->format);
    if (want && want->format != t->format)
      return cw__fail(CW_ERROR_INVALID_VALUE, "%s %s: parameter '%s' takes %s textures, not %s", cw__what(k), k->name,
                     p->name, p->format, f ? f->name : "this format");
    single = 1;
    unsigned acc = p->flags & (CW__P_READ | CW__P_WRITE);
    h->type = acc == (CW__P_READ | CW__P_WRITE) ? WGPUStorageTextureAccess_ReadWrite
              : acc == CW__P_READ                 ? WGPUStorageTextureAccess_ReadOnly
                                                    : WGPUStorageTextureAccess_WriteOnly;
  } else {
    switch (p->sample) {
    case CW__S_DEPTH:
      if (kind != 'd' && kind != 'D')
        return cw__fail(CW_ERROR_INVALID_VALUE, "%s %s: parameter '%s' takes a depth texture", cw__what(k), k->name, p->name);
      aspect = WGPUTextureAspect_DepthOnly;
      h->type = WGPUTextureSampleType_Depth;
      break;
    case CW__S_SINT:
      if (kind != 's')
        return cw__fail(CW_ERROR_INVALID_VALUE, "%s %s: parameter '%s' takes a signed integer texture", cw__what(k),
                       k->name, p->name);
      h->type = WGPUTextureSampleType_Sint;
      break;
    case CW__S_UINT:
      if (kind == 'S' || kind == 'D') aspect = WGPUTextureAspect_StencilOnly;
      else if (kind != 'i')
        return cw__fail(CW_ERROR_INVALID_VALUE, "%s %s: parameter '%s' takes an unsigned integer texture", cw__what(k),
                       k->name, p->name);
      h->type = WGPUTextureSampleType_Uint;
      break;
    default:
      if (kind == 's' || kind == 'i' || kind == 'S')
        return cw__fail(CW_ERROR_INVALID_VALUE, "%s %s: parameter '%s' takes a float texture", cw__what(k), k->name, p->name);
      if (kind == 'd' || kind == 'D') aspect = WGPUTextureAspect_DepthOnly;
      h->type = kind == 'f' || (kind == 'u' && c->float32_filterable) ? WGPUTextureSampleType_Float
                                                                       : WGPUTextureSampleType_UnfilterableFloat;
      break;
    }
  }
  h->view = cw__texture_view(c, t, (WGPUTextureViewDimension)p->dim, aspect, single);
  return h->view ? CW_SUCCESS : CW_ERROR_VALIDATION;
}

cw_result cw__resolve_stage(cw_context *c, const cw__kernel *k, void *const *ptrs, const void *args_in,
                             void *const *handles, int allow_imm, cw__bound_stage *s, unsigned char *args) {
  memset(s, 0, offsetof(cw__bound_stage, key));
  s->key[0] = 0;
  s->k = k;
  s->args = args;
  if (k->args_size) memcpy(args, args_in, k->args_size);
  int graphics = k->stage != CW__STAGE_COMPUTE;
  size_t keylen = 0;
  unsigned nbuf = 0, np = 0;
  for (unsigned i = 0; i < k->nparams; ++i) {
    const cw__param *p = &k->params[i];
    if (p->kind == CW__PARAM_VERTEX || p->kind == CW__PARAM_INSTANCE) {
      size_t off;
      cw__alloc *a = cw__lookup(c, ptrs[np], &off);
      if (!a)
        return cw__fail(CW_ERROR_INVALID_VALUE, "shader %s: vertex attribute argument '%s' (%p) is not a device pointer",
                       k->name, p->name, ptrs[np]);
      if (off % 4)
        return cw__fail(CW_ERROR_INVALID_VALUE, "shader %s: vertex attribute argument '%s' is not 4-byte aligned",
                       k->name, p->name);
      if (p->offset >= CW__MAX_VERTEX_BUFFERS)
        return cw__fail(CW_ERROR_LIMIT_EXCEEDED, "shader %s has more than %d vertex attribute parameters", k->name,
                       CW__MAX_VERTEX_BUFFERS);
      s->vb[p->offset].buf = a->buf;
      s->vb[p->offset].off = off;
      s->vb[p->offset].size = a->size - off;
      if (p->offset + 1 > s->nvb) s->nvb = p->offset + 1;
      ++np;
      continue;
    }
    if (p->kind != CW__PARAM_BUFFER) continue;
    if (p->flags & CW__P_EXPLICIT) { /* its own binding, from the pointer to the end of the allocation */
      size_t off;
      cw__alloc *a = cw__lookup(c, ptrs[np], &off);
      uint32_t align = c->host ? 256 : c->limits.minStorageBufferOffsetAlignment; /* the same on CPU contexts */
      if (!a)
        return cw__fail(CW_ERROR_INVALID_VALUE, "%s %s: argument '%s' (%p) is not a device pointer", cw__what(k),
                        k->name, p->name, ptrs[np]);
      if (off % align)
        return cw__fail(CW_ERROR_INVALID_VALUE,
                        "%s %s: argument '%s' has cw_binding, so it must be %u-byte aligned in its allocation (it is "
                        "at byte %zu)", cw__what(k), k->name, p->name, align, off);
      if (off % p->size || off >= a->size)
        return cw__fail(CW_ERROR_INVALID_VALUE, "%s %s: argument '%s' is %s", cw__what(k), k->name, p->name,
                        off >= a->size ? "at the end of its allocation" : "not aligned to its element type");
      if (a->size - off > c->limits.maxStorageBufferBindingSize)
        return cw__fail(CW_ERROR_LIMIT_EXCEEDED, "%s %s: argument '%s' binds %zu bytes; the device can bind at most %llu",
                        cw__what(k), k->name, p->name, a->size - off,
                        (unsigned long long)c->limits.maxStorageBufferBindingSize);
      s->xb[s->nxb].p = p;
      s->xb[s->nxb].buf = a->buf;
      s->xb[s->nxb].off = off;
      s->xb[s->nxb].size = a->size - off;
      ++s->nxb;
      ++np;
      continue;
    }
    if (nbuf >= CW__MAX_BINDINGS)
      return cw__fail(CW_ERROR_LIMIT_EXCEEDED, "%s %s has more than %d pointer parameters", cw__what(k), k->name,
                     CW__MAX_BINDINGS);
    size_t off;
    cw__alloc *a = cw__lookup(c, ptrs[np], &off);
    if (!a)
      return cw__fail(CW_ERROR_INVALID_VALUE, "%s %s: argument '%s' (%p) is not a device pointer", cw__what(k), k->name,
                     p->name, ptrs[np]);
    if (off % p->size)
      return cw__fail(CW_ERROR_INVALID_VALUE, "%s %s: argument '%s' is not aligned to its %u-byte element type", cw__what(k),
                     k->name, p->name, p->size);
    unsigned j = 0;
    while (j < s->nbind && s->bound[j] != a) ++j;
    if (j == s->nbind) {
      if (a->size > c->limits.maxStorageBufferBindingSize)
        return cw__fail(CW_ERROR_LIMIT_EXCEEDED,
                       "%s %s: argument '%s' points into a %zu-byte allocation; the device can bind at most %llu bytes",
                       cw__what(k), k->name, p->name, a->size, (unsigned long long)c->limits.maxStorageBufferBindingSize);
      s->bound[j] = a;
      s->elem_of[j] = p->wgsl_type;
      s->readonly[j] = graphics; /* cleared below by a pointer to non-const */
      ++s->nbind;
    } else if (strcmp(s->elem_of[j], p->wgsl_type)) {
      return cw__fail(CW_ERROR_INVALID_VALUE,
                     "%s %s: argument '%s' points into the same allocation as another argument with a different "
                     "element type (%s vs %s)",
                     cw__what(k), k->name, p->name, p->wgsl_type, s->elem_of[j]);
    }
    if (!(p->flags & CW__P_CONST)) s->readonly[j] = 0;
    s->binding_of[nbuf] = j;
    uint32_t eoff = (uint32_t)(off / p->size);
    memcpy(args + p->offset, &eoff, 4);
    if (p->flags & CW__P_ARENA) { /* the allocation's start address, to convert stored pointers */
      uint64_t base = (uint64_t)a->addr;
      uint32_t w[2] = {(uint32_t)base, (uint32_t)(base >> 32)};
      memcpy(args + p->offset + 4, w, 8);
    }
    ++nbuf;
    ++np;
  }
  if (s->nbind + s->nxb > c->limits.maxStorageBuffersPerShaderStage)
    return cw__fail(CW_ERROR_LIMIT_EXCEEDED, "%s %s uses %u distinct buffers; the device allows %u per %s", cw__what(k),
                   k->name, s->nbind + s->nxb, c->limits.maxStorageBuffersPerShaderStage, k->stage ? "stage" : "kernel");
  for (unsigned b = 0; b < nbuf; ++b)
    keylen += snprintf(s->key + keylen, sizeof s->key - keylen, "%s%u%s", b ? "," : "", s->binding_of[b],
                       s->readonly[s->binding_of[b]] ? "r" : "");
  if (!nbuf) keylen = snprintf(s->key, sizeof s->key, "none");

  /* Handles. */
  unsigned nh = 0;
  for (unsigned i = 0; i < k->nparams; ++i) {
    const cw__param *p = &k->params[i];
    if (p->kind != CW__PARAM_TEXTURE && p->kind != CW__PARAM_STORAGE_TEXTURE && p->kind != CW__PARAM_SAMPLER)
      continue;
    cw__handle *h = &s->h[p->offset];
    if (p->kind == CW__PARAM_SAMPLER) {
      struct cw__sampler *sm = handles[nh];
      if (!sm) return cw__fail(CW_ERROR_INVALID_VALUE, "%s %s: sampler argument '%s' is NULL", cw__what(k), k->name, p->name);
      if (sm->ctx != c)
        return cw__fail(CW_ERROR_INVALID_VALUE, "%s %s: sampler '%s' belongs to another context", cw__what(k), k->name,
                       p->name);
      int cmp = (p->flags & CW__P_COMPARISON) != 0;
      if (cmp != (sm->type == WGPUSamplerBindingType_Comparison))
        return cw__fail(CW_ERROR_INVALID_VALUE, "%s %s: parameter '%s' takes a %scomparison sampler", cw__what(k), k->name,
                       p->name, cmp ? "" : "non-");
      h->sampler = sm->sampler;
      h->type = sm->type;
    } else {
      cw_result r = cw__bind_texture(c, k, p, handles[nh], h);
      if (r != CW_SUCCESS) return r;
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
           !(k->flags & CW__NO_IMMEDIATES);
  s->args_storage = !s->imm && (k->flags & CW__UNIFORM_STD) && !c->std_uniform;
  if (keylen + 3 < sizeof s->key) strcat(s->key, s->imm ? ".i" : s->args_storage ? ".s" : ".u");
  return CW_SUCCESS;
}

/* ------------------------------------------------------------- module cache */
typedef struct cw__kstate {
  struct cw__kstate *next_state; /* list of all kernel states, for cleanup */
  cw__compiled *modules;
} cw__kstate;

static pthread_mutex_t cw__lock = PTHREAD_MUTEX_INITIALIZER;
static cw__kstate *cw__states;

void cw__release_pipelines(cw_context *c) {
  pthread_mutex_lock(&cw__lock);
  for (cw__kstate *s = cw__states; s; s = s->next_state) {
    cw__compiled **pp = &s->modules;
    while (*pp) {
      cw__compiled *m = *pp;
      if (m->ctx != c) {
        pp = &m->next;
        continue;
      }
      *pp = m->next;
      if (m->pipe) wgpuComputePipelineRelease(m->pipe);
      if (m->mod) wgpuShaderModuleRelease(m->mod);
      for (int i = 0; i < 4; ++i)
        if (m->bgl[i]) wgpuBindGroupLayoutRelease(m->bgl[i]);
      free(m);
    }
  }
  pthread_mutex_unlock(&cw__lock);
}

void cw__dump_wgsl(const cw__kernel *k, const char *key, const char *wgsl) {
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

static void cw__release_module(cw__compiled *m) {
  if (m->pipe) wgpuComputePipelineRelease(m->pipe);
  if (m->mod) wgpuShaderModuleRelease(m->mod);
  for (int i = 0; i < 4; ++i)
    if (m->bgl[i]) wgpuBindGroupLayoutRelease(m->bgl[i]);
  free(m);
}

/* Appends the compiler's error messages to the error string. Some
 * implementations (Firefox) leave them out of the validation error. */
static void cw__on_compilation_info(WGPUCompilationInfoRequestStatus status, const WGPUCompilationInfo *info,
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
    if (strstr(cw_get_error_string(), text)) continue; /* already in the validation error */
    len += snprintf(buf + len, 1024 - len, "\n  line %llu: %s", (unsigned long long)msg->lineNum, text);
    if (len >= 1024) len = 1023;
  }
}

static void cw__add_compilation_info(cw_context *c, WGPUShaderModule mod) {
  if (!mod) return;
  char buf[1024] = "";
  WGPUCompilationInfoCallbackInfo ci = WGPU_COMPILATION_INFO_CALLBACK_INFO_INIT;
  ci.mode = WGPUCallbackMode_WaitAnyOnly;
  ci.callback = cw__on_compilation_info;
  ci.userdata1 = buf;
  cw__wait(c, wgpuShaderModuleGetCompilationInfo(mod, ci));
  if (buf[0]) {
    char err[2048];
    snprintf(err, sizeof err, "%s%s", cw_get_error_string(), buf);
    cw__fail(CW_ERROR_INVALID_KERNEL, "%s", err);
  }
}

/* Finds or creates the module (and for kernels the pipeline). Caller holds
 * the context lock. */
cw__compiled *cw__get_module(cw_context *c, cw__bound_stage *s, cw_result *r) {
  const cw__kernel *k = s->k;
  pthread_mutex_lock(&cw__lock);
  cw__kstate *st = *k->state;
  if (!st) {
    st = calloc(1, sizeof *st);
    if (!st) {
      pthread_mutex_unlock(&cw__lock);
      *r = cw__fail(CW_ERROR_OUT_OF_MEMORY, "out of host memory");
      return NULL;
    }
    st->next_state = cw__states;
    cw__states = st;
    *k->state = st;
  }
  for (cw__compiled *m = st->modules; m; m = m->next)
    if (m->ctx == c && !strcmp(m->key, s->key)) {
      pthread_mutex_unlock(&cw__lock);
      return m;
    }
  pthread_mutex_unlock(&cw__lock);

  unsigned flags;
  if (cw__kernel_flags(k, &flags)) {
    *r = CW_ERROR_INVALID_KERNEL;
    return NULL;
  }
  if ((flags & CW__PRINT) && k->stage == CW__STAGE_VERTEX) {
    *r = cw__fail(CW_ERROR_UNSUPPORTED, "shader %s uses printf or assert, which vertex shaders cannot (WebGPU vertex "
                                        "shaders cannot write to memory)", k->name);
    return NULL;
  }
  if ((flags & CW__PRINT) && s->nbind + 1 > c->limits.maxStorageBuffersPerShaderStage) {
    *r = cw__fail(CW_ERROR_LIMIT_EXCEEDED, "%s %s uses %u distinct buffers and printf's; the device allows %u per %s",
                  cw__what(k), k->name, s->nbind, c->limits.maxStorageBuffersPerShaderStage,
                  k->stage ? "stage" : "kernel");
    return NULL;
  }
  if ((flags & CW__F16) && !c->f16) {
    *r = cw__fail(CW_ERROR_UNSUPPORTED, "%s %s uses half precision (f16), but the device lacks shader-f16", cw__what(k),
                 k->name);
    return NULL;
  }
  char *wgsl = cw__link_module(s);
  if (!wgsl) {
    *r = CW_ERROR_INVALID_KERNEL;
    return NULL;
  }
  cw__dump_wgsl(k, s->key, wgsl);
  cw__compiled *m = calloc(1, sizeof *m);
  if (!m) {
    free(wgsl);
    *r = cw__fail(CW_ERROR_OUT_OF_MEMORY, "out of host memory");
    return NULL;
  }
  m->ctx = c;
  m->print = (flags & CW__PRINT) != 0;
  snprintf(m->key, sizeof m->key, "%s", s->key);

  /* Explicit layouts, by group: every buffer binding plus the argument
   * block, whether or not the body uses them; every handle; and the
   * parameters with cw_binding at their own group and binding. */
  WGPUShaderStage vis = cw__stage_bit(k);
  WGPUBindGroupLayoutEntry *e = malloc((CW__MAX_BINDINGS + CW__MAX_HANDLES + 2) * sizeof *e);
  if (!e) {
    free(wgsl);
    free(m);
    *r = cw__fail(CW_ERROR_OUT_OF_MEMORY, "out of host memory");
    return NULL;
  }
  unsigned base = cw__group_base(k);
  cw__push_scope(c);
  for (unsigned g = 0; g < 4; ++g) {
    unsigned ne = 0;
    if (g == base) {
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
      if (m->print) {
        WGPUBindGroupLayoutEntry x = WGPU_BIND_GROUP_LAYOUT_ENTRY_INIT;
        x.binding = CW__PRINT_BINDING;
        x.visibility = vis;
        x.buffer.type = WGPUBufferBindingType_Storage;
        e[ne++] = x;
      }
    }
    for (unsigned i = 0; i < k->nparams; ++i) {
      const cw__param *p = &k->params[i];
      int x_ = (p->flags & CW__P_EXPLICIT) != 0;
      if (x_ ? p->group != g : g != base + 1) continue;
      WGPUBindGroupLayoutEntry x = WGPU_BIND_GROUP_LAYOUT_ENTRY_INIT;
      x.binding = x_ ? p->binding : p->offset;
      x.visibility = vis;
      int handle = p->kind == CW__PARAM_TEXTURE || p->kind == CW__PARAM_STORAGE_TEXTURE || p->kind == CW__PARAM_SAMPLER;
      const cw__handle *h = handle ? &s->h[p->offset] : NULL;
      if (p->kind == CW__PARAM_SAMPLER) {
        x.sampler.type = (WGPUSamplerBindingType)h->type;
      } else if (p->kind == CW__PARAM_TEXTURE) {
        x.texture.sampleType = (WGPUTextureSampleType)h->type;
        x.texture.viewDimension = (WGPUTextureViewDimension)p->dim;
        x.texture.multisampled = (p->flags & CW__P_MULTISAMPLED) != 0;
      } else if (p->kind == CW__PARAM_STORAGE_TEXTURE) {
        const cw__format *f = cw__format_by_name(p->format);
        x.storageTexture.access = (WGPUStorageTextureAccess)h->type;
        x.storageTexture.format = f ? f->format : WGPUTextureFormat_Undefined;
        x.storageTexture.viewDimension = (WGPUTextureViewDimension)p->dim;
      } else if (x_ && p->kind == CW__PARAM_BUFFER) {
        x.buffer.type = (p->flags & CW__P_CONST) || k->stage == CW__STAGE_VERTEX ? WGPUBufferBindingType_ReadOnlyStorage
                                                                                 : WGPUBufferBindingType_Storage;
      } else if (x_ && p->kind == CW__PARAM_SCALAR) {
        x.buffer.type = WGPUBufferBindingType_Uniform;
      } else continue;
      e[ne++] = x;
    }
    if (ne || (g == 0 && k->stage == CW__STAGE_COMPUTE)) {
      WGPUBindGroupLayoutDescriptor ld = WGPU_BIND_GROUP_LAYOUT_DESCRIPTOR_INIT;
      ld.entryCount = ne;
      ld.entries = e;
      m->bgl[g] = wgpuDeviceCreateBindGroupLayout(c->device, &ld);
      m->ngroups = g + 1;
    }
  }
  free(e);
  WGPUShaderSourceWGSL src = WGPU_SHADER_SOURCE_WGSL_INIT;
  src.code = CW__SV(wgsl);
  WGPUShaderModuleDescriptor md = WGPU_SHADER_MODULE_DESCRIPTOR_INIT;
  md.nextInChain = &src.chain;
  md.label = CW__SV(k->name);
  m->mod = wgpuDeviceCreateShaderModule(c->device, &md);
  if (k->stage == CW__STAGE_COMPUTE) {
    WGPUPipelineLayoutDescriptor pld = WGPU_PIPELINE_LAYOUT_DESCRIPTOR_INIT;
    WGPUBindGroupLayout bgl[4];
    cw__ensure_empty(c);
    for (unsigned g = 0; g < m->ngroups; ++g) bgl[g] = m->bgl[g] ? m->bgl[g] : c->empty_bgl;
    pld.bindGroupLayoutCount = m->ngroups;
    pld.bindGroupLayouts = bgl;
    if (s->imm) pld.immediateSize = k->args_size;
    WGPUPipelineLayout pl = wgpuDeviceCreatePipelineLayout(c->device, &pld);
    WGPUComputePipelineDescriptor pd = WGPU_COMPUTE_PIPELINE_DESCRIPTOR_INIT;
    pd.label = CW__SV(k->name);
    pd.layout = pl;
    pd.compute.module = m->mod;
    pd.compute.entryPoint = CW__SV("cw_main");
    m->pipe = wgpuDeviceCreateComputePipeline(c->device, &pd);
    wgpuPipelineLayoutRelease(pl);
  }
  char msg[256];
  snprintf(msg, sizeof msg, "%s %s (%s): WGSL module rejected", cw__what(k), k->name, k->source);
  *r = cw__pop_scope_now(c, CW_ERROR_INVALID_KERNEL, msg);
  if (*r == CW_ERROR_INVALID_KERNEL) cw__add_compilation_info(c, m->mod);
  if (k->stage == CW__STAGE_COMPUTE) {
    wgpuShaderModuleRelease(m->mod);
    m->mod = NULL;
  }
  free(wgsl);
  if (*r != CW_SUCCESS) {
    cw__release_module(m);
    return NULL;
  }
  pthread_mutex_lock(&cw__lock);
  m->next = st->modules;
  st->modules = m;
  pthread_mutex_unlock(&cw__lock);
  return m;
}

static WGPUBuffer cw__uniform(cw_context *c, cw__bound_stage *s, const void *data, size_t size, int storage) {
  WGPUBufferDescriptor bd = WGPU_BUFFER_DESCRIPTOR_INIT;
  bd.size = (size + 15) / 16 * 16;
  bd.usage = (storage ? WGPUBufferUsage_Storage : WGPUBufferUsage_Uniform) | WGPUBufferUsage_CopyDst;
  WGPUBuffer b = wgpuDeviceCreateBuffer(c->device, &bd);
  wgpuQueueWriteBuffer(c->queue, b, 0, data, (size + 3) / 4 * 4);
  s->ub[s->nub++] = b;
  return b;
}

void cw__make_groups(cw_context *c, cw__bound_stage *s, cw__compiled *m, WGPUBindGroup out[4]) {
  const cw__kernel *k = s->k;
  WGPUBindGroupEntry e[CW__MAX_BINDINGS + CW__MAX_HANDLES + 2];
  unsigned base = cw__group_base(k);
  s->nub = 0;
  for (unsigned g = 0; g < 4; ++g) {
    unsigned ne = 0;
    out[g] = NULL;
    if (!m->bgl[g]) continue;
    if (g == base) {
      for (unsigned j = 0; j < s->nbind; ++j) {
        WGPUBindGroupEntry x = WGPU_BIND_GROUP_ENTRY_INIT;
        x.binding = j;
        x.buffer = s->bound[j]->buf;
        x.size = WGPU_WHOLE_SIZE;
        e[ne++] = x;
      }
      if (k->args_decl[0] && !s->imm) {
        WGPUBindGroupEntry x = WGPU_BIND_GROUP_ENTRY_INIT;
        x.binding = s->nbind;
        x.buffer = cw__uniform(c, s, s->args, k->args_size, s->args_storage);
        x.size = WGPU_WHOLE_SIZE;
        e[ne++] = x;
      }
      if (m->print) {
        WGPUBindGroupEntry x = WGPU_BIND_GROUP_ENTRY_INIT;
        x.binding = CW__PRINT_BINDING;
        x.buffer = cw__print_buffer(c);
        x.size = WGPU_WHOLE_SIZE;
        e[ne++] = x;
        c->print_dirty = 1;
      }
    }
    unsigned xb = 0;
    for (unsigned i = 0; i < k->nparams; ++i) {
      const cw__param *p = &k->params[i];
      int x_ = (p->flags & CW__P_EXPLICIT) != 0;
      int handle = p->kind == CW__PARAM_TEXTURE || p->kind == CW__PARAM_STORAGE_TEXTURE || p->kind == CW__PARAM_SAMPLER;
      if (x_ && p->kind == CW__PARAM_BUFFER) ++xb;
      if (x_ ? p->group != g : (g != base + 1 || !handle)) continue;
      WGPUBindGroupEntry x = WGPU_BIND_GROUP_ENTRY_INIT;
      x.binding = x_ ? p->binding : p->offset;
      if (handle) {
        if (s->h[p->offset].sampler) x.sampler = s->h[p->offset].sampler;
        else x.textureView = s->h[p->offset].view;
      } else if (p->kind == CW__PARAM_BUFFER) {
        x.buffer = s->xb[xb - 1].buf;
        x.offset = s->xb[xb - 1].off;
        x.size = s->xb[xb - 1].size;
      } else if (p->kind == CW__PARAM_SCALAR) {
        x.buffer = cw__uniform(c, s, s->args + p->offset, p->size, 0);
        x.size = WGPU_WHOLE_SIZE;
      } else continue;
      e[ne++] = x;
    }
    WGPUBindGroupDescriptor bgd = WGPU_BIND_GROUP_DESCRIPTOR_INIT;
    bgd.layout = m->bgl[g];
    bgd.entryCount = ne;
    bgd.entries = e;
    out[g] = wgpuDeviceCreateBindGroup(c->device, &bgd);
  }
}

void cw__release_groups(cw__bound_stage *s, WGPUBindGroup bg[4]) {
  for (int g = 0; g < 4; ++g)
    if (bg[g]) wgpuBindGroupRelease(bg[g]);
  for (unsigned i = 0; i < s->nub; ++i) wgpuBufferRelease(s->ub[i]);
  s->nub = 0;
}

/* ------------------------------------------------------------- launch */
static cw_result cw__launch_kernel(cw_context *c, const cw__kernel *k, void *const *ptrs, const void *args_in,
                          void *const *handles, const void *frame) {
  cw_dim3 g = cw__tls_groups;
  if (c->lost) return cw__fail(CW_ERROR_DEVICE_LOST, "device lost: %s", c->sticky_msg);
  if (c->assert_failed) return cw__fail(CW_ERROR_DEVICE_ASSERT, "%s (cw_get_last_error clears it)", c->assert_msg);
  if (k->stage != CW__STAGE_COMPUTE)
    return cw__fail(CW_ERROR_INVALID_VALUE, "%s is a shader; draw it with cw_draw", k->name);
  unsigned maxg = c->limits.maxComputeWorkgroupsPerDimension;
  if (g.x > maxg || g.y > maxg || g.z > maxg)
    return cw__fail(CW_ERROR_LIMIT_EXCEEDED, "kernel %s: grid (%u, %u, %u) exceeds the device limit of %u workgroups per dimension",
                   k->name, g.x, g.y, g.z, maxg);
  if (c->host && !k->host) return cw__host_launch(c, k, frame, g); /* reports why */
  cw__bound_stage *s = malloc(sizeof *s);
  unsigned char *args = malloc(k->args_size ? k->args_size : 1);
  cw_result r = s && args ? CW_SUCCESS : cw__fail(CW_ERROR_OUT_OF_MEMORY, "out of host memory");
  if (r == CW_SUCCESS) r = cw__resolve_stage(c, k, ptrs, args_in, handles, 1, s, args);
  if (c->host) { /* the arguments are checked as for a GPU; the kernel runs now */
    free(s);
    free(args);
    return r == CW_SUCCESS ? cw__host_launch(c, k, frame, g) : r;
  }
  cw__compiled *m = NULL;
  if (r == CW_SUCCESS) m = cw__get_module(c, s, &r);
  if (m && g.x && g.y && g.z) { /* an empty grid does nothing */
    cw__push_scope(c);
    WGPUBindGroup bg[4];
    cw__make_groups(c, s, m, bg);
    WGPUCommandEncoder enc = wgpuDeviceCreateCommandEncoder(c->device, NULL);
    WGPUComputePassEncoder pass = wgpuCommandEncoderBeginComputePass(enc, NULL);
    wgpuComputePassEncoderSetPipeline(pass, m->pipe);
    for (unsigned g = 0; g < m->ngroups; ++g)
      wgpuComputePassEncoderSetBindGroup(pass, g, bg[g] ? bg[g] : c->empty_bg, 0, NULL);
    if (s->imm) wgpuComputePassEncoderSetImmediates(pass, 0, args, k->args_size);
    wgpuComputePassEncoderDispatchWorkgroups(pass, g.x, g.y, g.z);
    wgpuComputePassEncoderEnd(pass);
    WGPUCommandBuffer cb = wgpuCommandEncoderFinish(enc, NULL);
    wgpuQueueSubmit(c->queue, 1, &cb);
    wgpuCommandBufferRelease(cb);
    wgpuComputePassEncoderRelease(pass);
    wgpuCommandEncoderRelease(enc);
    cw__release_groups(s, bg);
    cw__pop_scope_async(c);
  }
  free(s);
  free(args);
  return r;
}

void cw__launch(const cw__kernel *k, void *const *ptrs, const void *args, void *const *handles, const void *frame) {
  if (cw__in_draw(k)) return;
  cw_result r = CW_SUCCESS;
  cw_context *c = cw__current(&r);
  if (c) {
    pthread_mutex_lock(&c->lock);
    r = cw__launch_kernel(c, k, ptrs, args, handles, frame);
    pthread_mutex_unlock(&c->lock);
  }
  cw__tls_launch_result = r;
}
