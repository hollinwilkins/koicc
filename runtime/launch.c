/* launch.c - kernel launches and the pipeline cache. */
#include "rt.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static _Thread_local cwua_dim3 tls_groups;
static _Thread_local cwua_result tls_launch_result;

void cwua__set_launch(cwua_dim3 groups) { tls_groups = groups; }
cwua_result cwua__take_launch_result(void) {
  cwua_result r = tls_launch_result;
  tls_launch_result = CWUA_SUCCESS;
  return r;
}

/* ------------------------------------------------------------- cache */
/* A pipeline for one (context, kernel, binding pattern). */
typedef struct rt_pipeline {
  struct rt_pipeline *next;
  cwua_context *ctx;
  char key[256]; /* binding index of each buffer parameter, e.g. "0,1,0" */
  WGPUComputePipeline pipeline;
  WGPUBindGroupLayout layout;
} rt_pipeline;

typedef struct rt_kstate {
  struct rt_kstate *next_state; /* list of all kernel states, for cleanup */
  rt_pipeline *pipelines;
} rt_kstate;

static pthread_mutex_t g_lock = PTHREAD_MUTEX_INITIALIZER;
static rt_kstate *g_states;

void rt_release_pipelines(cwua_context *c) {
  pthread_mutex_lock(&g_lock);
  for (rt_kstate *s = g_states; s; s = s->next_state) {
    rt_pipeline **pp = &s->pipelines;
    while (*pp) {
      rt_pipeline *p = *pp;
      if (p->ctx != c) {
        pp = &p->next;
        continue;
      }
      *pp = p->next;
      wgpuComputePipelineRelease(p->pipeline);
      wgpuBindGroupLayoutRelease(p->layout);
      free(p);
    }
  }
  pthread_mutex_unlock(&g_lock);
}

static void dump_wgsl(const cwua__kernel *k, const char *key, const char *wgsl) {
  const char *dir = getenv("CWUA_DUMP_WGSL");
  if (!dir || !*dir) return;
  char path[1024];
  snprintf(path, sizeof path, "%s/%s.%s.wgsl", dir, k->name, key);
  for (char *q = path + strlen(dir) + 1; *q; ++q)
    if (*q == ',') *q = '_';
    else if (*q == '.' && strcmp(q, ".wgsl")) *q = '-';
  FILE *f = fopen(path, "w");
  if (!f) return;
  fputs(wgsl, f);
  fclose(f);
}

/* Finds or creates the pipeline. Caller holds the context lock. */
static rt_pipeline *get_pipeline(cwua_context *c, const cwua__kernel *k, const char *key, const unsigned *binding_of,
                                 unsigned nbind, const char *const *elem_of, int imm, cwua_result *r) {
  pthread_mutex_lock(&g_lock);
  rt_kstate *s = *k->state;
  if (!s) {
    s = calloc(1, sizeof *s);
    if (!s) {
      pthread_mutex_unlock(&g_lock);
      *r = rt_fail(CWUA_ERROR_OUT_OF_MEMORY, "out of host memory");
      return NULL;
    }
    s->next_state = g_states;
    g_states = s;
    *k->state = s;
  }
  for (rt_pipeline *p = s->pipelines; p; p = p->next)
    if (p->ctx == c && !strcmp(p->key, key)) {
      pthread_mutex_unlock(&g_lock);
      return p;
    }
  pthread_mutex_unlock(&g_lock);

  unsigned flags;
  if (rt_kernel_flags(k, &flags)) {
    *r = CWUA_ERROR_INVALID_KERNEL;
    return NULL;
  }
  if ((flags & CWUA__F16) && !c->f16) {
    *r = rt_fail(CWUA_ERROR_UNSUPPORTED, "kernel %s uses half precision (f16), but the device lacks shader-f16",
                 k->name);
    return NULL;
  }
  if ((flags & CWUA__UNIFORM_STD) && !imm && !c->std_uniform) {
    *r = rt_fail(CWUA_ERROR_UNSUPPORTED,
                 "kernel %s takes a struct or array by value, which needs WGSL uniform_buffer_standard_layout",
                 k->name);
    return NULL;
  }
  char *wgsl = rt_link_module(k, binding_of, nbind, elem_of, imm);
  if (!wgsl) {
    *r = CWUA_ERROR_INVALID_KERNEL;
    return NULL;
  }
  dump_wgsl(k, key, wgsl);

  /* Explicit layout: every buffer binding plus the argument block, whether
   * or not the kernel body uses them. */
  WGPUBindGroupLayoutEntry e[CWUA__MAX_BINDINGS + 1];
  unsigned ne = 0;
  for (unsigned j = 0; j < nbind; ++j) {
    WGPUBindGroupLayoutEntry x = WGPU_BIND_GROUP_LAYOUT_ENTRY_INIT;
    x.binding = j;
    x.visibility = WGPUShaderStage_Compute;
    x.buffer.type = WGPUBufferBindingType_Storage;
    e[ne++] = x;
  }
  if (k->args_decl[0] && !imm) {
    WGPUBindGroupLayoutEntry x = WGPU_BIND_GROUP_LAYOUT_ENTRY_INIT;
    x.binding = nbind;
    x.visibility = WGPUShaderStage_Compute;
    x.buffer.type = WGPUBufferBindingType_Uniform;
    e[ne++] = x;
  }
  rt_push_scope(c);
  WGPUBindGroupLayoutDescriptor ld = WGPU_BIND_GROUP_LAYOUT_DESCRIPTOR_INIT;
  ld.entryCount = ne;
  ld.entries = e;
  WGPUBindGroupLayout bgl = wgpuDeviceCreateBindGroupLayout(c->device, &ld);
  WGPUPipelineLayoutDescriptor pld = WGPU_PIPELINE_LAYOUT_DESCRIPTOR_INIT;
  pld.bindGroupLayoutCount = 1;
  pld.bindGroupLayouts = &bgl;
  if (imm) pld.immediateSize = k->args_size;
  WGPUPipelineLayout pl = wgpuDeviceCreatePipelineLayout(c->device, &pld);
  WGPUShaderSourceWGSL src = WGPU_SHADER_SOURCE_WGSL_INIT;
  src.code = RT_SV(wgsl);
  WGPUShaderModuleDescriptor md = WGPU_SHADER_MODULE_DESCRIPTOR_INIT;
  md.nextInChain = &src.chain;
  md.label = RT_SV(k->name);
  WGPUShaderModule mod = wgpuDeviceCreateShaderModule(c->device, &md);
  WGPUComputePipelineDescriptor pd = WGPU_COMPUTE_PIPELINE_DESCRIPTOR_INIT;
  pd.label = RT_SV(k->name);
  pd.layout = pl;
  pd.compute.module = mod;
  pd.compute.entryPoint = RT_SV("cw_main");
  WGPUComputePipeline pipe = wgpuDeviceCreateComputePipeline(c->device, &pd);
  wgpuShaderModuleRelease(mod);
  wgpuPipelineLayoutRelease(pl);
  char what[256];
  snprintf(what, sizeof what, "kernel %s (%s): WGSL module rejected", k->name, k->source);
  *r = rt_pop_scope_now(c, CWUA_ERROR_INVALID_KERNEL, what);
  free(wgsl);
  if (*r != CWUA_SUCCESS) {
    wgpuComputePipelineRelease(pipe);
    wgpuBindGroupLayoutRelease(bgl);
    return NULL;
  }
  rt_pipeline *p = calloc(1, sizeof *p);
  if (!p) {
    wgpuComputePipelineRelease(pipe);
    wgpuBindGroupLayoutRelease(bgl);
    *r = rt_fail(CWUA_ERROR_OUT_OF_MEMORY, "out of host memory");
    return NULL;
  }
  p->ctx = c;
  snprintf(p->key, sizeof p->key, "%s", key);
  p->pipeline = pipe;
  p->layout = bgl;
  pthread_mutex_lock(&g_lock);
  p->next = s->pipelines;
  s->pipelines = p;
  pthread_mutex_unlock(&g_lock);
  return p;
}

/* ------------------------------------------------------------- launch */
static cwua_result launch(cwua_context *c, const cwua__kernel *k, void *const *ptrs, const void *args_in) {
  cwua_dim3 g = tls_groups;
  if (c->lost) return rt_fail(CWUA_ERROR_DEVICE_LOST, "device lost: %s", c->sticky_msg);
  unsigned maxg = c->limits.maxComputeWorkgroupsPerDimension;
  if (g.x > maxg || g.y > maxg || g.z > maxg)
    return rt_fail(CWUA_ERROR_LIMIT_EXCEEDED, "kernel %s: grid (%u, %u, %u) exceeds the device limit of %u workgroups per dimension",
                   k->name, g.x, g.y, g.z, maxg);

  /* Resolve pointers and group them by buffer: one binding per distinct
   * allocation, shared by all parameters pointing into it. */
  rt_alloc *bound[CWUA__MAX_BINDINGS];
  const char *elem_of[CWUA__MAX_BINDINGS];
  unsigned binding_of[CWUA__MAX_BINDINGS], nbind = 0, nbuf = 0;
  unsigned char args[k->args_size ? k->args_size : 1];
  if (k->args_size) memcpy(args, args_in, k->args_size);
  char key[256] = "";
  size_t keylen = 0;
  for (unsigned i = 0; i < k->nparams; ++i) {
    const cwua__param *p = &k->params[i];
    if (p->kind != CWUA__PARAM_BUFFER) continue;
    if (nbuf >= CWUA__MAX_BINDINGS)
      return rt_fail(CWUA_ERROR_LIMIT_EXCEEDED, "kernel %s has more than %d pointer parameters", k->name, CWUA__MAX_BINDINGS);
    size_t off;
    rt_alloc *a = rt_lookup(c, ptrs[nbuf], &off);
    if (!a)
      return rt_fail(CWUA_ERROR_INVALID_VALUE, "kernel %s: argument '%s' (%p) is not a device pointer", k->name, p->name,
                     ptrs[nbuf]);
    if (off % p->size)
      return rt_fail(CWUA_ERROR_INVALID_VALUE, "kernel %s: argument '%s' is not aligned to its %u-byte element type",
                     k->name, p->name, p->size);
    unsigned j = 0;
    while (j < nbind && bound[j] != a) ++j;
    if (j == nbind) {
      if (a->size > c->limits.maxStorageBufferBindingSize)
        return rt_fail(CWUA_ERROR_LIMIT_EXCEEDED,
                       "kernel %s: argument '%s' points into a %zu-byte allocation; the device can bind at most %llu bytes",
                       k->name, p->name, a->size, (unsigned long long)c->limits.maxStorageBufferBindingSize);
      bound[nbind] = a;
      elem_of[nbind] = p->wgsl_type;
      ++nbind;
    } else if (strcmp(elem_of[j], p->wgsl_type)) {
      return rt_fail(CWUA_ERROR_INVALID_VALUE,
                     "kernel %s: argument '%s' points into the same allocation as another argument with a different "
                     "element type (%s vs %s)",
                     k->name, p->name, p->wgsl_type, elem_of[j]);
    }
    binding_of[nbuf] = j;
    uint32_t eoff = (uint32_t)(off / p->size);
    memcpy(args + p->offset, &eoff, 4);
    keylen += snprintf(key + keylen, sizeof key - keylen, "%s%u", nbuf ? "," : "", j);
    ++nbuf;
  }
  if (nbind > c->limits.maxStorageBuffersPerShaderStage)
    return rt_fail(CWUA_ERROR_LIMIT_EXCEEDED, "kernel %s uses %u distinct buffers; the device allows %u per kernel", k->name,
                   nbind, c->limits.maxStorageBuffersPerShaderStage);
  if (!nbuf) snprintf(key, sizeof key, "none");
  /* Argument block: immediates when supported and it fits, else a uniform
   * buffer. The two need different pipelines. */
  int imm = k->args_decl[0] && c->immediates && k->args_size <= c->limits.maxImmediateSize &&
            !(k->flags & CWUA__NO_IMMEDIATES);
  if (keylen + 3 < sizeof key) strcat(key, imm ? ".i" : ".u");

  cwua_result r = CWUA_SUCCESS;
  rt_pipeline *p = get_pipeline(c, k, key, binding_of, nbind, elem_of, imm, &r);
  if (!p) return r;
  if (!g.x || !g.y || !g.z) return CWUA_SUCCESS; /* empty grid: nothing to do */

  rt_push_scope(c);
  WGPUBindGroupEntry e[CWUA__MAX_BINDINGS + 1];
  unsigned ne = 0;
  for (unsigned j = 0; j < nbind; ++j) {
    WGPUBindGroupEntry x = WGPU_BIND_GROUP_ENTRY_INIT;
    x.binding = j;
    x.buffer = bound[j]->buf;
    x.size = WGPU_WHOLE_SIZE;
    e[ne++] = x;
  }
  WGPUBuffer ub = NULL;
  if (k->args_decl[0] && !imm) {
    WGPUBufferDescriptor bd = WGPU_BUFFER_DESCRIPTOR_INIT;
    bd.size = k->args_size;
    bd.usage = WGPUBufferUsage_Uniform | WGPUBufferUsage_CopyDst;
    ub = wgpuDeviceCreateBuffer(c->device, &bd);
    wgpuQueueWriteBuffer(c->queue, ub, 0, args, k->args_size);
    WGPUBindGroupEntry x = WGPU_BIND_GROUP_ENTRY_INIT;
    x.binding = nbind;
    x.buffer = ub;
    x.size = WGPU_WHOLE_SIZE;
    e[ne++] = x;
  }
  WGPUBindGroupDescriptor bgd = WGPU_BIND_GROUP_DESCRIPTOR_INIT;
  bgd.layout = p->layout;
  bgd.entryCount = ne;
  bgd.entries = e;
  WGPUBindGroup bg = wgpuDeviceCreateBindGroup(c->device, &bgd);
  WGPUCommandEncoder enc = wgpuDeviceCreateCommandEncoder(c->device, NULL);
  WGPUComputePassEncoder pass = wgpuCommandEncoderBeginComputePass(enc, NULL);
  wgpuComputePassEncoderSetPipeline(pass, p->pipeline);
  wgpuComputePassEncoderSetBindGroup(pass, 0, bg, 0, NULL);
  if (imm) wgpuComputePassEncoderSetImmediates(pass, 0, args, k->args_size);
  wgpuComputePassEncoderDispatchWorkgroups(pass, g.x, g.y, g.z);
  wgpuComputePassEncoderEnd(pass);
  WGPUCommandBuffer cb = wgpuCommandEncoderFinish(enc, NULL);
  wgpuQueueSubmit(c->queue, 1, &cb);
  wgpuCommandBufferRelease(cb);
  wgpuComputePassEncoderRelease(pass);
  wgpuCommandEncoderRelease(enc);
  wgpuBindGroupRelease(bg);
  if (ub) wgpuBufferRelease(ub);
  rt_pop_scope_async(c);
  return CWUA_SUCCESS;
}

void cwua__launch(const cwua__kernel *k, void *const *ptrs, const void *args) {
  cwua_result r = CWUA_SUCCESS;
  cwua_context *c = rt_current(&r);
  if (c) {
    pthread_mutex_lock(&c->lock);
    r = launch(c, k, ptrs, args);
    pthread_mutex_unlock(&c->lock);
  }
  tls_launch_result = r;
}
