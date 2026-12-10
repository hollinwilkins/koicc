/* cpu.c - the CPU runtime: contexts whose kernels run on the host.
 *
 * A launch calls the kernel's host body (cw__kernel.host, a thunk in the
 * launch stub) once per invocation, with the built-ins set in thread-local
 * variables (builtins.c). Launches are synchronous: they finish before
 * cw_launch returns, so copies, events and synchronization need no queue.
 *
 * Workgroups run in parallel on a thread pool natively and one at a time on
 * wasm. Invocations of a workgroup run one after another, unless the kernel
 * may reach a barrier (CW__BARRIER): then each invocation is a fiber, and a
 * barrier switches to the next one. Fibers are ucontext natively and
 * Emscripten fibers under Asyncify. Under JSPI, where Emscripten fibers do
 * not work, each invocation is its own call into wasm through
 * WebAssembly.promising (cw__jspi_invocation), with its own C stack, and a
 * barrier awaits a promise that is resolved when all have arrived.
 *
 * Under Asyncify, a fiber switch unwinds the C stack up to the JS that
 * called into wasm. If that were main, Emscripten would lose main's return
 * and never exit, so a launch with barriers sleeps (main unwinds as for any
 * blocking call) and JS runs its workgroups through another export,
 * cw__asyncify_run, before waking main.
 *
 * __workgroup__ variables are thread-local in the host pass, all in the
 * section cw_wg (cwua.h), so a workgroup starts them at zero as on a GPU by
 * clearing that section: directly on wasm, and natively in this thread's
 * copy of the TLS block, found with dl_iterate_phdr. */
#ifndef __EMSCRIPTEN__
#  ifndef _GNU_SOURCE
#    define _GNU_SOURCE /* dl_iterate_phdr */
#  endif
#endif
#include "rt.h"
#include <stdio.h>
#include <stdlib.h>
#include <stdatomic.h>
#include <string.h>
#ifdef __EMSCRIPTEN__
#include <emscripten.h>
#include <emscripten/fiber.h>
#else
#include <link.h>
#include <ucontext.h>
#include <unistd.h>
#endif

void cw__set_invocation(const unsigned wg[3], const unsigned wid[3], const unsigned nwg[3], unsigned lidx);

#define CW__FIBER_STACK (256 * 1024)

typedef struct cw__job {
  const cw__kernel *k;
  const void *frame;
  unsigned g[3], total;
  unsigned next; /* next workgroup (atomic) */
} cw__job;

/* ------------------------------------------------------------- fibers */
typedef struct cw__sched {
  const cw__job *job;
  unsigned wid[3], n, cur;
  unsigned char *finished;
  char *stacks; /* n stacks of CW__FIBER_STACK bytes */
  unsigned cap;
#ifdef __EMSCRIPTEN__
  emscripten_fiber_t main, *f;
  char *astacks; /* Asyncify stacks */
  char main_astack[16384];
#else
  ucontext_t main, *f;
#endif
} cw__sched;

static _Thread_local cw__sched *cw__cur_sched;
#ifdef __EMSCRIPTEN__
static void cw__jspi_barrier(void);
#endif

static int cw__sched_reserve(cw__sched *s, unsigned n) {
  if (n <= s->cap) return 1;
  free(s->stacks);
  free(s->f);
  free(s->finished);
#ifdef __EMSCRIPTEN__
  free(s->astacks);
  s->astacks = malloc((size_t)n * 16384);
#endif
  s->stacks = malloc((size_t)n * CW__FIBER_STACK);
  s->f = calloc(n, sizeof *s->f);
  s->finished = calloc(n, 1);
  s->cap = n;
#ifdef __EMSCRIPTEN__
  if (!s->astacks) s->cap = 0;
#endif
  if (!s->stacks || !s->f || !s->finished) s->cap = 0;
  return s->cap != 0;
}

static __attribute__((unused)) void cw__sched_free(cw__sched *s) {
  if (!s) return;
  free(s->stacks);
  free(s->f);
  free(s->finished);
#ifdef __EMSCRIPTEN__
  free(s->astacks);
#endif
  free(s);
}

#ifdef __EMSCRIPTEN__
static void cw__fiber_entry(void *arg) {
  cw__sched *s = arg;
  unsigned me = s->cur;
  s->job->k->host(s->job->frame);
  s->finished[me] = 1;
  emscripten_fiber_swap(&s->f[me], &s->main); /* never resumed */
}
#else
static void cw__fiber_entry(void) {
  cw__sched *s = cw__cur_sched;
  unsigned me = s->cur;
  s->job->k->host(s->job->frame);
  s->finished[me] = 1; /* returns to s->main through uc_link */
}
#endif

void cw__host_barrier(void) {
  cw__sched *s = cw__cur_sched;
#ifdef __EMSCRIPTEN__
  if (!s) return cw__jspi_barrier();
#endif
  if (!s) return; /* not in a fiber: plain host code */
  unsigned me = s->cur;
#ifdef __EMSCRIPTEN__
  emscripten_fiber_swap(&s->f[me], &s->main);
#else
  swapcontext(&s->f[me], &s->main);
#endif
}

/* Runs the n invocations of one workgroup as fibers, round by round: each
 * round resumes every unfinished invocation until its next barrier. */
static cw_result cw__run_fibers(cw__sched **sp, const cw__job *j, const unsigned wid[3], unsigned n) {
  if (!*sp && !(*sp = calloc(1, sizeof **sp))) return cw__fail(CW_ERROR_OUT_OF_MEMORY, "out of host memory");
  cw__sched *s = *sp;
  if (!cw__sched_reserve(s, n)) return cw__fail(CW_ERROR_OUT_OF_MEMORY, "out of host memory for fiber stacks");
  s->job = j;
  memcpy(s->wid, wid, sizeof s->wid);
  s->n = n;
#ifdef __EMSCRIPTEN__
  emscripten_fiber_init_from_current_context(&s->main, s->main_astack, sizeof s->main_astack);
#endif
  for (unsigned i = 0; i < n; ++i) {
    s->finished[i] = 0;
#ifdef __EMSCRIPTEN__
    emscripten_fiber_init(&s->f[i], cw__fiber_entry, s, s->stacks + (size_t)i * CW__FIBER_STACK, CW__FIBER_STACK,
                          s->astacks + (size_t)i * 16384, 16384);
#else
    getcontext(&s->f[i]);
    s->f[i].uc_stack.ss_sp = s->stacks + (size_t)i * CW__FIBER_STACK;
    s->f[i].uc_stack.ss_size = CW__FIBER_STACK;
    s->f[i].uc_link = &s->main;
    makecontext(&s->f[i], cw__fiber_entry, 0);
#endif
  }
  cw__sched *prev = cw__cur_sched;
  cw__cur_sched = s;
  for (unsigned alive = n; alive;) {
    for (unsigned i = 0; i < n; ++i) {
      if (s->finished[i]) continue;
      s->cur = i;
      cw__set_invocation(j->k->wg, wid, j->g, i);
#ifdef __EMSCRIPTEN__
      emscripten_fiber_swap(&s->main, &s->f[i]);
#else
      swapcontext(&s->main, &s->f[i]);
#endif
      if (s->finished[i]) --alive;
    }
  }
  cw__cur_sched = prev;
  return CW_SUCCESS;
}

/* ------------------------------------------------------------- JSPI */
#ifdef __EMSCRIPTEN__
EM_JS_DEPS(cw__cpu_deps, "$stackSave,$stackRestore,$runtimeKeepaliveCounter,$runtimeKeepalivePop");

/* Asyncify builds have Asyncify.State; JSPI builds do not. (cwua_jspi.js's
 * cwPromisingDepth is not set yet while main runs.) */
EM_JS(int, cw__js_is_jspi, (void), { return typeof Asyncify === 'undefined' || !Asyncify.State ? 1 : 0; });

static const cw__job *cw__jspi_job; /* while a workgroup runs under JSPI */
static unsigned cw__jspi_wid[3];
static unsigned cw__jspi_me; /* the invocation running now */

/* One invocation; called from JS through WebAssembly.promising (cwuacc adds
 * it to -sJSPI_EXPORTS), on the C stack JS set up for it. */
EMSCRIPTEN_KEEPALIVE void cw__jspi_invocation(unsigned i);
EMSCRIPTEN_KEEPALIVE void cw__jspi_invocation(unsigned i) {
  cw__jspi_me = i;
  cw__set_invocation(cw__jspi_job->k->wg, cw__jspi_wid, cw__jspi_job->g, i);
  cw__jspi_job->k->host(cw__jspi_job->frame);
}

EM_ASYNC_JS(void, cw__js_jspi_barrier, (unsigned i), {
  var sp = stackSave();
  await new Promise((resolve) => {
    Module.cwBarrierWait.push(resolve);
    Module.cwBarrierRelease();
  });
  stackRestore(sp);
});

EM_ASYNC_JS(int, cw__js_jspi_group, (unsigned n, unsigned stacks, unsigned size), {
  var sp = stackSave();
  Module.cwBarrierWait = [];
  Module.cwBarrierAlive = n;
  Module.cwBarrierRelease = () => {
    var w = Module.cwBarrierWait;
    if (w.length && w.length >= Module.cwBarrierAlive) {
      Module.cwBarrierWait = [];
      w.forEach((f) => f());
    }
  };
  var run = Module['_cw__jspi_invocation'];
  var all = [];
  try {
    for (var i = 0; i < n; ++i) {
      stackRestore(stacks + (i + 1) * size);
      all.push(Promise.resolve(run(i)).finally(() => {
        Module.cwBarrierAlive--;
        Module.cwBarrierRelease();
      }));
    }
    await Promise.all(all);
  } finally {
    stackRestore(sp);
  }
  return 0;
});

/* Asyncify: the workgroups of a launch with barriers (see the top). */
static const cw__job *cw__async_job;
static cw_result cw__async_r;
static cw_result cw__run_group(const cw__job *j, unsigned gi);

EMSCRIPTEN_KEEPALIVE void cw__asyncify_run(void);
EMSCRIPTEN_KEEPALIVE void cw__asyncify_run(void) {
  cw_result r = CW_SUCCESS;
  for (unsigned gi = 0; gi < cw__async_job->total && r == CW_SUCCESS; ++gi) r = cw__run_group(cw__async_job, gi);
  cw__async_r = r;
}

/* The fiber code uses Asyncify.currData, which holds main's sleep, so it is
 * saved; and fiber switches keep the runtime alive (Asyncify.maybeStopUnwind)
 * for a rewind that the fiber code does itself, which is undone. */
EM_ASYNC_JS(void, cw__js_asyncify_run, (void), {
  await null; /* let main finish unwinding */
  var keep = runtimeKeepaliveCounter, data = Asyncify.currData;
  try {
    Module['_cw__asyncify_run']();
  } finally {
    Asyncify.currData = data;
    while (runtimeKeepaliveCounter > keep) runtimeKeepalivePop();
  }
});

/* A barrier: wait for the others, then become this invocation again. */
static void cw__jspi_barrier(void) {
  if (!cw__jspi_job) return;
  unsigned me = cw__jspi_me;
  cw__js_jspi_barrier(me);
  cw__jspi_me = me;
  cw__set_invocation(cw__jspi_job->k->wg, cw__jspi_wid, cw__jspi_job->g, me);
}

static char *cw__jspi_stacks;
static unsigned cw__jspi_cap;

static cw_result cw__run_jspi(const cw__job *j, const unsigned wid[3], unsigned n) {
  if (n > cw__jspi_cap) {
    free(cw__jspi_stacks);
    cw__jspi_stacks = malloc((size_t)n * CW__FIBER_STACK);
    cw__jspi_cap = cw__jspi_stacks ? n : 0;
    if (!cw__jspi_stacks) return cw__fail(CW_ERROR_OUT_OF_MEMORY, "out of host memory for invocation stacks");
  }
  cw__jspi_job = j;
  memcpy(cw__jspi_wid, wid, sizeof cw__jspi_wid);
  cw__js_jspi_group(n, (unsigned)(uintptr_t)cw__jspi_stacks, CW__FIBER_STACK);
  cw__jspi_job = NULL;
  return CW_SUCCESS;
}
#endif

/* ------------------------------------------------------------- workgroups */
static _Thread_local cw__sched *cw__tls_sched; /* this thread's fibers, reused */

/* ------------------------------------------------- workgroup memory */
#if defined(__ELF__) || defined(__EMSCRIPTEN__)
/* Weak: a program may have no __workgroup__ variables. */
extern char __start_cw_wg[] __attribute__((weak)), __stop_cw_wg[] __attribute__((weak));
#ifdef __EMSCRIPTEN__
static void cw__wg_clear(void) {
  if (__start_cw_wg != __stop_cw_wg) memset(__start_cw_wg, 0, (size_t)(__stop_cw_wg - __start_cw_wg));
}
#else
static _Thread_local char *cw__wg_mem; /* this thread's copy of cw_wg */
static _Thread_local int cw__wg_found;

static int cw__wg_find(struct dl_phdr_info *info, size_t size, void *data) {
  (void)size, (void)data;
  for (int i = 0; i < info->dlpi_phnum; ++i) {
    const ElfW(Phdr) *ph = &info->dlpi_phdr[i];
    if (ph->p_type != PT_TLS) continue;
    char *tmpl = (char *)(info->dlpi_addr + ph->p_vaddr);
    if (__start_cw_wg < tmpl || __stop_cw_wg > tmpl + ph->p_memsz || !info->dlpi_tls_data) continue;
    cw__wg_mem = (char *)info->dlpi_tls_data + (__start_cw_wg - tmpl);
    return 1;
  }
  return 0;
}

static void cw__wg_clear(void) {
  if (__start_cw_wg == __stop_cw_wg) return;
  if (!cw__wg_found) {
    dl_iterate_phdr(cw__wg_find, NULL);
    cw__wg_found = 1;
  }
  if (cw__wg_mem) memset(cw__wg_mem, 0, (size_t)(__stop_cw_wg - __start_cw_wg));
}
#endif
#else
static void cw__wg_clear(void) {} /* other object formats: not cleared */
#endif

static cw_result cw__run_group(const cw__job *j, unsigned gi) {
  const cw__kernel *k = j->k;
  cw__wg_clear();
  unsigned wid[3] = {gi % j->g[0], gi / j->g[0] % j->g[1], gi / (j->g[0] * j->g[1])};
  unsigned n = k->wg[0] * k->wg[1] * k->wg[2];
  if (!(k->flags & CW__BARRIER)) {
    for (unsigned i = 0; i < n; ++i) {
      cw__set_invocation(k->wg, wid, j->g, i);
      k->host(j->frame);
    }
    return CW_SUCCESS;
  }
#ifdef __EMSCRIPTEN__
  if (cw__js_is_jspi()) return cw__run_jspi(j, wid, n);
#endif
  return cw__run_fibers(&cw__tls_sched, j, wid, n);
}

#ifndef __EMSCRIPTEN__
/* The thread pool of a CPU context. The launching thread works too. */
struct cw__pool {
  pthread_t *threads;
  unsigned n;
  pthread_mutex_t m;
  pthread_cond_t go, done;
  cw__job *job;
  unsigned gen, busy;
  int quit;
  cw_result err;
};

static void cw__work(struct cw__pool *p, cw__job *j) {
  unsigned gi;
  while ((gi = __atomic_fetch_add(&j->next, 1, __ATOMIC_RELAXED)) < j->total) {
    cw_result r = cw__run_group(j, gi);
    if (r != CW_SUCCESS && p) {
      pthread_mutex_lock(&p->m);
      if (p->err == CW_SUCCESS) p->err = r;
      pthread_mutex_unlock(&p->m);
    }
  }
}

static void *cw__worker(void *arg) {
  struct cw__pool *p = arg;
  unsigned seen = 0;
  pthread_mutex_lock(&p->m);
  for (;;) {
    while (!p->quit && p->gen == seen) pthread_cond_wait(&p->go, &p->m);
    if (p->quit) break;
    seen = p->gen;
    cw__job *j = p->job;
    pthread_mutex_unlock(&p->m);
    cw__work(p, j);
    pthread_mutex_lock(&p->m);
    if (--p->busy == 0) pthread_cond_signal(&p->done);
  }
  pthread_mutex_unlock(&p->m);
  cw__sched_free(cw__tls_sched);
  cw__tls_sched = NULL;
  return NULL;
}

static unsigned cw__host_threads(void) {
  const char *e = getenv("CWUA_HOST_THREADS");
  long n = e && *e ? strtol(e, NULL, 10) : sysconf(_SC_NPROCESSORS_ONLN);
  return n < 1 ? 1 : n > 256 ? 256 : (unsigned)n;
}

static struct cw__pool *cw__pool_create(unsigned nthreads) {
  struct cw__pool *p = calloc(1, sizeof *p);
  if (!p) return NULL;
  pthread_mutex_init(&p->m, NULL);
  pthread_cond_init(&p->go, NULL);
  pthread_cond_init(&p->done, NULL);
  p->threads = calloc(nthreads, sizeof *p->threads);
  for (unsigned i = 0; p->threads && i < nthreads; ++i) {
    if (pthread_create(&p->threads[p->n], NULL, cw__worker, p)) break;
    ++p->n;
  }
  return p;
}

static void cw__pool_destroy(struct cw__pool *p) {
  if (!p) return;
  pthread_mutex_lock(&p->m);
  p->quit = 1;
  pthread_cond_broadcast(&p->go);
  pthread_mutex_unlock(&p->m);
  for (unsigned i = 0; i < p->n; ++i) pthread_join(p->threads[i], NULL);
  free(p->threads);
  pthread_mutex_destroy(&p->m);
  pthread_cond_destroy(&p->go);
  pthread_cond_destroy(&p->done);
  free(p);
}
#endif

/* cw_wgsl reached in the host pass (cwua.h): the first place, per launch. */
static atomic_int cw__wgsl_hit;
static const char *cw__wgsl_file;
static int cw__wgsl_line;

void cw__wgsl_host(const char *file, int line) {
  int z = 0;
  if (atomic_compare_exchange_strong(&cw__wgsl_hit, &z, 1)) {
    cw__wgsl_file = file;
    cw__wgsl_line = line;
  }
}

static cw_result cw__host_run(cw_context *c, const cw__kernel *k, const void *frame, cw_dim3 g);

cw_result cw__host_launch(cw_context *c, const cw__kernel *k, const void *frame, cw_dim3 g) {
  if (!k->host && (k->flags & CW__WGSL_BODY))
    return cw__fail(CW_ERROR_UNSUPPORTED, "kernel %s has a WGSL body (cw_wgsl_file) and no C body, which CPU contexts "
                    "need", k->name);
  if (!k->host)
    return cw__fail(CW_ERROR_UNSUPPORTED, "kernel %s uses textures or samplers, which CPU contexts do not support",
                   k->name);
  atomic_store(&cw__wgsl_hit, 0);
  cw_result r = cw__host_run(c, k, frame, g);
  if (atomic_load(&cw__wgsl_hit) && r == CW_SUCCESS)
    r = cw__fail(CW_ERROR_UNSUPPORTED, "kernel %s reached inline WGSL (cw_wgsl at %s:%d), which CPU contexts cannot run "
                 "(give C code under #ifndef __CW_DEVICE__)", k->name, cw__wgsl_file, cw__wgsl_line);
  return r;
}

static cw_result cw__host_run(cw_context *c, const cw__kernel *k, const void *frame, cw_dim3 g) {
  cw__job j = {k, frame, {g.x, g.y, g.z}, 0, 0};
  uint64_t total = (uint64_t)g.x * g.y * g.z;
  if (!total) return CW_SUCCESS;
  if (total > 0xffffffffu) return cw__fail(CW_ERROR_LIMIT_EXCEEDED, "kernel %s: too many workgroups", k->name);
  j.total = (unsigned)total;
  cw_result r = CW_SUCCESS;
#ifdef __EMSCRIPTEN__
  if ((k->flags & CW__BARRIER) && cw__js_is_jspi() && !cw__js_can_block())
    return cw__fail(CW_ERROR_UNSUPPORTED, "kernel %s has barriers, which a CPU context under JSPI runs only below "
                                         "main (build with -sASYNCIFY to launch it elsewhere)", k->name);
  if ((k->flags & CW__BARRIER) && !cw__js_is_jspi()) {
    cw__async_job = &j;
    cw__async_r = (cw_result)-1;
    cw__js_asyncify_run();
    cw__async_job = NULL;
    if (cw__async_r == (cw_result)-1) return cw__fail(CW_ERROR_INTERNAL, "kernel %s did not run", k->name);
    return cw__async_r;
  }
  for (unsigned gi = 0; gi < j.total && r == CW_SUCCESS; ++gi) r = cw__run_group(&j, gi);
#else
  struct cw__pool *p = c->pool;
  if (j.total == 1 || !p || !p->n) { /* on this thread: easy to follow in a debugger */
    for (unsigned gi = 0; gi < j.total && r == CW_SUCCESS; ++gi) r = cw__run_group(&j, gi);
    return r;
  }
  pthread_mutex_lock(&p->m);
  p->job = &j;
  p->busy = p->n;
  p->err = CW_SUCCESS;
  ++p->gen;
  pthread_cond_broadcast(&p->go);
  pthread_mutex_unlock(&p->m);
  cw__work(p, &j);
  pthread_mutex_lock(&p->m);
  while (p->busy) pthread_cond_wait(&p->done, &p->m);
  r = p->err;
  pthread_mutex_unlock(&p->m);
#endif
  return r;
}

/* ------------------------------------------------------------- contexts */
cw_result cw_init_host(cw_context **out) {
  cw_context *c = calloc(1, sizeof *c);
  if (!c) return cw__fail(CW_ERROR_OUT_OF_MEMORY, "out of host memory");
  c->host = 1;
  c->va_base = 0;
  c->va_end = UINTPTR_MAX;
  /* WebGPU's limits where CWUA checks them, so programs behave the same. */
  c->limits = (WGPULimits)WGPU_LIMITS_INIT;
  c->limits.maxBufferSize = (uint64_t)SIZE_MAX / 2;
  c->limits.maxStorageBufferBindingSize = 0xfffffff0u;
  c->limits.maxStorageBuffersPerShaderStage = CW__MAX_BINDINGS;
  c->limits.maxComputeWorkgroupsPerDimension = 65535;
  c->limits.maxImmediateSize = 0;
  pthread_mutex_init(&c->lock, NULL);
#ifndef __EMSCRIPTEN__
  unsigned n = cw__host_threads();
  if (n > 1) c->pool = cw__pool_create(n - 1);
#endif
  if (getenv("CWUA_DEBUG")) fprintf(stderr, "cwua: adapter: host (CPU runtime)\n");
  cw_set_context(c);
  if (out) *out = c;
  return CW_SUCCESS;
}

void cw__host_destroy(cw_context *c) {
#ifndef __EMSCRIPTEN__
  cw__pool_destroy(c->pool);
#endif
  c->pool = NULL;
}

/* ------------------------------------------------------------- memory */
/* Device memory is host memory, zeroed like WebGPU buffers. Allocations get
 * 256 bytes of slack, so a pointer one past the end never lands in the next
 * allocation. `allocs` is kept sorted by address. */
cw_result cw__host_malloc(cw_context *c, void **dptr, size_t size) {
  if (size > c->limits.maxBufferSize)
    return cw__fail(CW_ERROR_LIMIT_EXCEEDED, "cw_malloc: %zu bytes exceeds the maximum buffer size", size);
  size_t bytes = (size + 256) / 256 * 256;
  void *p = aligned_alloc(256, bytes);
  if (!p) return cw__fail(CW_ERROR_OUT_OF_MEMORY, "cw_malloc: out of host memory (%zu bytes)", size);
  memset(p, 0, bytes);
  pthread_mutex_lock(&c->lock);
  if (c->nallocs == c->cap_allocs) {
    size_t n = c->cap_allocs ? 2 * c->cap_allocs : 64;
    cw__alloc *a = realloc(c->allocs, n * sizeof *a);
    if (!a) {
      pthread_mutex_unlock(&c->lock);
      free(p);
      return cw__fail(CW_ERROR_OUT_OF_MEMORY, "out of host memory");
    }
    c->allocs = a;
    c->cap_allocs = n;
  }
  size_t i = c->nallocs;
  while (i && c->allocs[i - 1].addr > (uintptr_t)p) --i;
  memmove(c->allocs + i + 1, c->allocs + i, (c->nallocs - i) * sizeof *c->allocs);
  c->allocs[i] = (cw__alloc){(uintptr_t)p, size, NULL};
  c->nallocs++;
  pthread_mutex_unlock(&c->lock);
  *dptr = p;
  return CW_SUCCESS;
}

void cw__host_free_all(cw_context *c) {
  for (size_t i = 0; i < c->nallocs; ++i) free((void *)c->allocs[i].addr);
  free(c->allocs);
  c->allocs = NULL;
  c->nallocs = c->cap_allocs = 0;
}
