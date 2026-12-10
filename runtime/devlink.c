/* devlink.c - the registry of WGSL items and device linking.
 *
 * Every object file built by cwuacc registers its items (structs and device
 * functions) from a constructor. When a kernel is first launched (or a shader
 * first drawn) with a given binding pattern, the items it needs are collected
 * and joined into one WGSL module together with the entry point. */
#include "rt.h"
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static pthread_mutex_t g_lock = PTHREAD_MUTEX_INITIALIZER;
static const cwua__module **g_modules;
static size_t g_nmodules, g_cap;

void cwua__register_module(const cwua__module *m) {
  if (m->abi_version != CWUA__ABI_VERSION) {
    fprintf(stderr, "cwua: %s was built for runtime ABI %u, this runtime is ABI %u; rebuild it\n", m->source,
            m->abi_version, CWUA__ABI_VERSION);
    abort();
  }
  pthread_mutex_lock(&g_lock);
  if (g_nmodules == g_cap) {
    size_t n = g_cap ? 2 * g_cap : 64;
    const cwua__module **p = realloc(g_modules, n * sizeof *p);
    if (!p) abort();
    g_modules = p;
    g_cap = n;
  }
  g_modules[g_nmodules++] = m;
  pthread_mutex_unlock(&g_lock);
}

/* ------------------------------------------------------------- strings */
typedef struct {
  char *s;
  size_t n, cap;
  int oom;
} sbuf;

static void sb_put(sbuf *b, const char *s, size_t n) {
  if (b->oom) return;
  if (b->n + n + 1 > b->cap) {
    size_t c = b->cap ? b->cap : 4096;
    while (c < b->n + n + 1) c *= 2;
    char *p = realloc(b->s, c);
    if (!p) {
      b->oom = 1;
      return;
    }
    b->s = p;
    b->cap = c;
  }
  memcpy(b->s + b->n, s, n);
  b->n += n;
  b->s[b->n] = 0;
}
static void sb_puts(sbuf *b, const char *s) { sb_put(b, s, strlen(s)); }
static void sb_printf(sbuf *b, const char *fmt, ...) __attribute__((format(printf, 2, 3)));
static void sb_printf(sbuf *b, const char *fmt, ...) {
  char tmp[512];
  va_list ap;
  va_start(ap, fmt);
  int n = vsnprintf(tmp, sizeof tmp, fmt, ap);
  va_end(ap);
  if (n > 0) sb_put(b, tmp, (size_t)n < sizeof tmp ? (size_t)n : sizeof tmp - 1);
}

/* ------------------------------------------------------------- linking */
typedef struct {
  const cwua__item **items;
  const char **sources;
  size_t n, cap;
} itemset;

/* Finds the item called name[0..len). Identical definitions from different
 * files (structs from a shared header) are merged; different ones are an
 * error. */
static const cwua__item *find_item(const char *name, size_t len, const char **source, cwua_result *r) {
  const cwua__item *found = NULL;
  for (size_t i = 0; i < g_nmodules; ++i) {
    const cwua__module *m = g_modules[i];
    for (unsigned j = 0; j < m->nitems; ++j) {
      const cwua__item *it = &m->items[j];
      if (strlen(it->name) != len || strncmp(it->name, name, len)) continue;
      if (!found) {
        found = it;
        *source = m->source;
      } else if (strcmp(found->wgsl, it->wgsl)) {
        *r = rt_fail(CWUA_ERROR_INVALID_KERNEL, "device item %s is defined differently in %s and %s", it->name, *source,
                     m->source);
        return NULL;
      }
    }
  }
  return found;
}

static cwua_result closure(const cwua__kernel *k, const char *deps, itemset *set) {
  while (deps && *deps) {
    const char *e = strchr(deps, ',');
    size_t len = e ? (size_t)(e - deps) : strlen(deps);
    cwua_result r = CWUA_SUCCESS;
    const char *src = NULL;
    const cwua__item *it = find_item(deps, len, &src, &r);
    if (r != CWUA_SUCCESS) return r;
    if (!it)
      return rt_fail(CWUA_ERROR_INVALID_KERNEL, "kernel %s: device item %.*s is not registered", k->name, (int)len,
                     deps);
    int seen = 0;
    for (size_t i = 0; i < set->n && !seen; ++i) seen = set->items[i] == it;
    if (!seen) {
      if (set->n == set->cap) {
        size_t n = set->cap ? 2 * set->cap : 32;
        const cwua__item **p = realloc(set->items, n * sizeof *p);
        if (!p) return rt_fail(CWUA_ERROR_OUT_OF_MEMORY, "out of host memory");
        set->items = p;
        set->cap = n;
      }
      set->items[set->n++] = it;
      if ((r = closure(k, it->deps, set)) != CWUA_SUCCESS) return r;
    }
    deps = e ? e + 1 : NULL;
  }
  return CWUA_SUCCESS;
}

int rt_kernel_flags(const cwua__kernel *k, unsigned *flags) {
  itemset set = {0};
  pthread_mutex_lock(&g_lock);
  cwua_result r = closure(k, k->deps, &set);
  pthread_mutex_unlock(&g_lock);
  *flags = k->flags;
  for (size_t i = 0; i < set.n; ++i) *flags |= set.items[i]->flags;
  free(set.items);
  return r == CWUA_SUCCESS ? 0 : -1;
}

/* ------------------------------------------------------------- templates */
/* See CWUA__TEMPLATE in cwua/internal.h. */
typedef struct {
  char **names;
  size_t n, cap;
} strset;

static int strset_add(strset *s, const char *name) { /* 1 if added, 0 if present, -1 on OOM */
  for (size_t i = 0; i < s->n; ++i)
    if (!strcmp(s->names[i], name)) return 0;
  if (s->n == s->cap) {
    size_t n = s->cap ? 2 * s->cap : 16;
    char **p = realloc(s->names, n * sizeof *p);
    if (!p) return -1;
    s->names = p;
    s->cap = n;
  }
  if (!(s->names[s->n] = strdup(name))) return -1;
  s->n++;
  return 1;
}

#define MAX_TARGS 32
typedef struct {
  const char *s[MAX_TARGS];
  size_t len[MAX_TARGS];
  unsigned n;
} targs;

/* Is template argument a[0..len) local storage ("F:<type>:<expr>")? Sets
 * the type and expression parts. */
static int targ_local(const char *a, size_t len, const char **ty, size_t *tylen, const char **ex, size_t *exlen) {
  if (len < 2 || a[0] != 'F' || a[1] != ':') return 0;
  const char *c = memchr(a + 2, ':', len - 2);
  if (!c) return 0;
  *ty = a + 2;
  *tylen = (size_t)(c - a - 2);
  *ex = c + 1;
  *exlen = len - (size_t)(c + 1 - a);
  return 1;
}

static void instance_name(sbuf *b, const char *name, size_t nlen, const targs *a) {
  uint32_t h = 2166136261u;
  for (unsigned i = 0; i < a->n; ++i) {
    const char *t, *e;
    size_t tl, el;
    size_t kl = targ_local(a->s[i], a->len[i], &t, &tl, &e, &el) ? tl + 2 : a->len[i];
    if (i) h = (h ^ '|') * 16777619u;
    for (size_t j = 0; j < kl; ++j) h = (h ^ (unsigned char)a->s[i][j]) * 16777619u;
  }
  sb_put(b, name, nlen);
  sb_printf(b, "_%08x", h);
}

static cwua_result expand(const cwua__kernel *k, sbuf *out, const char *text, const itemset *set, strset *done,
                          sbuf *insts, int depth);

/* Writes the instance of template item `it` for arguments a to insts. */
static cwua_result instantiate(const cwua__kernel *k, const cwua__item *it, const char *iname, const targs *a,
                               const itemset *set, strset *done, sbuf *insts, int depth) {
  sbuf t = {0};
  const char *p = it->wgsl;
  while (*p) {
    const char *d = strchr(p, '$');
    if (!d) {
      sb_puts(&t, p);
      break;
    }
    sb_put(&t, p, (size_t)(d - p));
    if (!strncmp(d, "$fn{", 4) && d[4] && !strncmp(d + 5, "}$", 2)) {
      sb_printf(&t, "%s(", iname);
      unsigned nloc = 0;
      for (unsigned i = 0; i < a->n; ++i) {
        const char *ty, *ex;
        size_t tl, el;
        if (targ_local(a->s[i], a->len[i], &ty, &tl, &ex, &el)) {
          sb_printf(&t, "%spk_%u: ptr<function, ", nloc++ ? ", " : "", i);
          sb_put(&t, ty, tl);
          sb_puts(&t, ">");
        }
      }
      if (nloc && d[4] == '1') sb_puts(&t, ", ");
      p = d + 7;
      continue;
    }
    if ((d[1] == 'p' || d[1] == 'a') && d[2] >= '0' && d[2] <= '9') {
      char *end;
      unsigned long i = strtoul(d + 2, &end, 10);
      if (*end == '$' && i < a->n) {
        const char *ty, *ex;
        size_t tl, el;
        if (!targ_local(a->s[i], a->len[i], &ty, &tl, &ex, &el)) sb_put(&t, a->s[i], a->len[i]);
        else if (d[1] == 'p') sb_printf(&t, "(*pk_%lu)", i);
        else {
          sb_puts(&t, "F:");
          sb_put(&t, ty, tl);
          sb_printf(&t, ":(*pk_%lu)", i);
        }
        p = end + 1;
        continue;
      }
    }
    sb_put(&t, d, 1);
    p = d + 1;
  }
  if (t.oom) {
    free(t.s);
    return rt_fail(CWUA_ERROR_OUT_OF_MEMORY, "out of host memory");
  }
  cwua_result r = expand(k, insts, t.s, set, done, insts, depth + 1);
  sb_puts(insts, "\n");
  free(t.s);
  return r;
}

/* Copies text to out, replacing each template call by a call of its
 * instance; new instances go to insts. */
static cwua_result expand(const cwua__kernel *k, sbuf *out, const char *text, const itemset *set, strset *done,
                          sbuf *insts, int depth) {
  if (depth > 64) return rt_fail(CWUA_ERROR_INVALID_KERNEL, "kernel %s: device function templates nest too deeply", k->name);
  sbuf pend = {0}; /* instance text is appended after the caller's, so build it separately */
  const char *p = text;
  cwua_result r = CWUA_SUCCESS;
  while (r == CWUA_SUCCESS) {
    const char *d = strstr(p, "$call{");
    if (!d) {
      sb_puts(out, p);
      break;
    }
    sb_put(out, p, (size_t)(d - p));
    const char *e = strstr(d, "}$");
    if (!e) {
      r = rt_fail(CWUA_ERROR_INVALID_KERNEL, "kernel %s: malformed template call", k->name);
      break;
    }
    /* NAME|H|A0|A1... */
    const char *f[MAX_TARGS + 2];
    size_t fl[MAX_TARGS + 2];
    unsigned nf = 0;
    for (const char *q = d + 6; q <= e && nf < MAX_TARGS + 2;) {
      const char *bar = memchr(q, '|', (size_t)(e - q));
      const char *stop = bar ? bar : e;
      f[nf] = q;
      fl[nf++] = (size_t)(stop - q);
      q = stop + 1;
    }
    if (nf < 2) {
      r = rt_fail(CWUA_ERROR_INVALID_KERNEL, "kernel %s: malformed template call", k->name);
      break;
    }
    targs a = {.n = nf - 2};
    for (unsigned i = 0; i < a.n; ++i) a.s[i] = f[i + 2], a.len[i] = fl[i + 2];
    const cwua__item *it = NULL;
    for (size_t i = 0; i < set->n && !it; ++i)
      if (strlen(set->items[i]->name) == fl[0] && !strncmp(set->items[i]->name, f[0], fl[0])) it = set->items[i];
    if (!it) {
      r = rt_fail(CWUA_ERROR_INVALID_KERNEL, "kernel %s: device function %.*s is not registered", k->name, (int)fl[0],
                  f[0]);
      break;
    }
    sbuf nm = {0};
    instance_name(&nm, f[0], fl[0], &a);
    if (nm.oom) {
      r = rt_fail(CWUA_ERROR_OUT_OF_MEMORY, "out of host memory");
      break;
    }
    sb_printf(out, "%s(", nm.s);
    unsigned nloc = 0;
    for (unsigned i = 0; i < a.n; ++i) {
      const char *ty, *ex;
      size_t tl, el;
      if (targ_local(a.s[i], a.len[i], &ty, &tl, &ex, &el)) {
        sb_puts(out, nloc++ ? ", &(" : "&(");
        sb_put(out, ex, el);
        sb_puts(out, ")");
      }
    }
    if (nloc && f[1][0] == '1') sb_puts(out, ", ");
    int added = strset_add(done, nm.s);
    if (added < 0) r = rt_fail(CWUA_ERROR_OUT_OF_MEMORY, "out of host memory");
    else if (added) r = instantiate(k, it, nm.s, &a, set, done, &pend, depth);
    free(nm.s);
    p = e + 2;
  }
  if (pend.s) sb_puts(insts, pend.s);
  free(pend.s);
  return r;
}

static char *finish_module(const cwua__kernel *k, char *m, const itemset *set, const unsigned *binding_of);

/* Must match the device pass's prelude (device/emitter.cpp). */
static const char k_prelude[] =
    "// Generated by the CWUA runtime.\n"
    "var<private> cw_global_id: vec3<u32>;\n"
    "var<private> cw_local_id: vec3<u32>;\n"
    "var<private> cw_workgroup_id: vec3<u32>;\n"
    "var<private> cw_num_workgroups: vec3<u32>;\n"
    "var<private> cw_local_index: u32;\n"
    "var<private> cw_vertex_index: u32;\n"
    "var<private> cw_instance_index: u32;\n"
    "var<private> cw_frag_coord: vec4<f32>;\n"
    "var<private> cw_front_facing: bool;\n"
    "var<private> cw_sample_index: u32;\n"
    "var<private> cw_sample_mask: u32;\n\n";

char *rt_link_module(const rt_stage *s) {
  const cwua__kernel *k = s->k;
  itemset set = {0};
  pthread_mutex_lock(&g_lock);
  cwua_result r = closure(k, k->deps, &set);
  sbuf b = {0};
  if (r == CWUA_SUCCESS) {
    unsigned flags = k->flags;
    for (size_t i = 0; i < set.n; ++i) flags |= set.items[i]->flags;
    if (flags & CWUA__F16) sb_puts(&b, "enable f16;\n");
    sb_puts(&b, k_prelude);
    for (size_t i = 0; i < set.n; ++i) {
      if (set.items[i]->flags & CWUA__TEMPLATE) continue; /* instantiated where called */
      sb_puts(&b, set.items[i]->wgsl);
      sb_puts(&b, "\n");
    }
  }
  pthread_mutex_unlock(&g_lock);
  if (r != CWUA_SUCCESS) {
    free(set.items);
    free(b.s);
    return NULL;
  }

  unsigned g = k->stage == CWUA__STAGE_FRAGMENT ? 2 : 0;
  for (unsigned j = 0; j < s->nbind; ++j)
    sb_printf(&b, "@group(%u) @binding(%u) var<storage, %s> cw_b%u: array<%s>;\n", g, j,
              s->readonly[j] ? "read" : "read_write", j, s->elem_of[j]);
  if (k->args_decl[0]) {
    sb_puts(&b, k->args_decl);
    if (s->imm) sb_puts(&b, "var<immediate> cw_args: CwArgs;\n");
    else sb_printf(&b, "@group(%u) @binding(%u) var<%s> cw_args: CwArgs;\n", g, s->nbind,
                   s->args_storage ? "storage, read" : "uniform");
  }
  sb_puts(&b, k->handles_decl);
  if (k->stage == CWUA__STAGE_COMPUTE) {
    sb_printf(&b,
              "\n@compute @workgroup_size(%u, %u, %u)\n"
              "fn cw_main(@builtin(global_invocation_id) gid: vec3<u32>,\n"
              "           @builtin(local_invocation_id) lid: vec3<u32>,\n"
              "           @builtin(workgroup_id) wid: vec3<u32>,\n"
              "           @builtin(num_workgroups) nwg: vec3<u32>,\n"
              "           @builtin(local_invocation_index) lidx: u32) {\n"
              "  cw_global_id = gid; cw_local_id = lid; cw_workgroup_id = wid;\n"
              "  cw_num_workgroups = nwg; cw_local_index = lidx;\n",
              k->wg[0], k->wg[1], k->wg[2]);
    sb_puts(&b, k->body);
    sb_puts(&b, "}\n");
  } else {
    sb_puts(&b, "\n");
    sb_puts(&b, k->body);
  }
  if (b.oom) {
    free(set.items);
    free(b.s);
    rt_fail(CWUA_ERROR_OUT_OF_MEMORY, "out of host memory");
    return NULL;
  }
  char *m = finish_module(k, b.s, &set, s->binding_of);
  free(set.items);
  return m;
}

/* Expands the templates used by the module text m (items and kernel), then
 * replaces each $bK$ by the binding chosen for buffer param K. */
static char *finish_module(const cwua__kernel *k, char *m, const itemset *set, const unsigned *binding_of) {
  sbuf x = {0}, insts = {0};
  strset done = {0};
  cwua_result r = expand(k, &x, m, set, &done, &insts, 0);
  for (size_t i = 0; i < done.n; ++i) free(done.names[i]);
  free(done.names);
  free(m);
  if (insts.s) sb_puts(&x, insts.s);
  free(insts.s);
  if (r != CWUA_SUCCESS || x.oom) {
    if (x.oom) rt_fail(CWUA_ERROR_OUT_OF_MEMORY, "out of host memory");
    free(x.s);
    return NULL;
  }
  sbuf b = {0};
  const char *p = x.s;
  while (*p) {
    const char *d = strstr(p, "$b");
    if (!d) {
      sb_puts(&b, p);
      break;
    }
    sb_put(&b, p, (size_t)(d - p));
    char *end;
    unsigned long idx = strtoul(d + 2, &end, 10);
    if (*end != '$') { /* not a placeholder */
      sb_put(&b, d, 2);
      p = d + 2;
      continue;
    }
    sb_printf(&b, "cw_b%u", binding_of[idx]);
    p = end + 1;
  }
  free(x.s);
  if (b.oom) {
    free(b.s);
    rt_fail(CWUA_ERROR_OUT_OF_MEMORY, "out of host memory");
    return NULL;
  }
  return b.s;
}
