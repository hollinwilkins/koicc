/* print.c - device printf and assert (see "printf and assert" in cwua.h and
 * CW__PRINT in cwua/internal.h).
 *
 * Each object file registers its formats with its module. Kernels and
 * fragment shaders that print bind the context's print buffer; the
 * synchronizing calls drain it: read the header, read the records, clear
 * the header, and format each record with the host's printf. */
#include "rt.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CW__PRINT_DEFAULT (1u << 20)

static FILE *cw__out, *cw__err;
void cw__set_print_streams(void *out, void *err) {
  cw__out = out;
  cw__err = err;
}
#define CW__OUT (cw__out ? cw__out : stdout)
#define CW__ERR (cw__err ? cw__err : stderr)

static pthread_mutex_t cw__fmt_lock = PTHREAD_MUTEX_INITIALIZER;
static const cw__fmt **cw__fmts; /* sorted by id */
static size_t cw__nfmts, cw__cap_fmts;

static int cw__same_fmt(const cw__fmt *a, const cw__fmt *b) {
  return a->kind == b->kind && a->line == b->line && !strcmp(a->text, b->text) && !strcmp(a->file, b->file);
}

void cw__register_fmts(const cw__module *m) {
  pthread_mutex_lock(&cw__fmt_lock);
  for (unsigned i = 0; i < m->nfmts; ++i) {
    const cw__fmt *f = &m->fmts[i];
    size_t lo = 0, hi = cw__nfmts;
    while (lo < hi) {
      size_t mid = (lo + hi) / 2;
      if (cw__fmts[mid]->id < f->id) lo = mid + 1;
      else hi = mid;
    }
    if (lo < cw__nfmts && cw__fmts[lo]->id == f->id) {
      if (!cw__same_fmt(cw__fmts[lo], f)) /* a header included twice gives the same format; this is a collision */
        fprintf(stderr, "cwua: printf formats at %s:%u and %s:%u have the same id; the second prints as the first\n",
                cw__fmts[lo]->file, cw__fmts[lo]->line, f->file, f->line);
      continue;
    }
    if (cw__nfmts == cw__cap_fmts) {
      size_t n = cw__cap_fmts ? 2 * cw__cap_fmts : 64;
      const cw__fmt **p = realloc(cw__fmts, n * sizeof *p);
      if (!p) abort();
      cw__fmts = p;
      cw__cap_fmts = n;
    }
    memmove(cw__fmts + lo + 1, cw__fmts + lo, (cw__nfmts - lo) * sizeof *cw__fmts);
    cw__fmts[lo] = f;
    ++cw__nfmts;
  }
  pthread_mutex_unlock(&cw__fmt_lock);
}

static const cw__fmt *cw__find_fmt(unsigned id) {
  pthread_mutex_lock(&cw__fmt_lock);
  size_t lo = 0, hi = cw__nfmts;
  while (lo < hi) {
    size_t mid = (lo + hi) / 2;
    if (cw__fmts[mid]->id < id) lo = mid + 1;
    else hi = mid;
  }
  const cw__fmt *f = lo < cw__nfmts && cw__fmts[lo]->id == id ? cw__fmts[lo] : NULL;
  pthread_mutex_unlock(&cw__fmt_lock);
  return f;
}

/* ------------------------------------------------------------- formatting */
static float cw__f32(uint32_t w) {
  float f;
  memcpy(&f, &w, 4);
  return f;
}

/* Formats one printf record's values (w[0..n)) with fmt into out. Returns
 * the number of words used, or -1 if the record is shorter than fmt says. */
static long cw__print_record(FILE *out, const char *fmt, const uint32_t *w, size_t n) {
  size_t used = 0;
  for (const char *p = fmt; *p;) {
    if (*p != '%') {
      const char *q = strchr(p, '%');
      size_t len = q ? (size_t)(q - p) : strlen(p);
      fwrite(p, 1, len, out);
      p += len;
      continue;
    }
    if (p[1] == '%') {
      fputc('%', out);
      p += 2;
      continue;
    }
    char spec[32];
    size_t sl = 0;
    const char *q = p;
    while (*q && !strchr("diuoxXcfFeEgGaAp", *q) && sl < sizeof spec - 2) spec[sl++] = *q++;
    if (!*q) break; /* the device pass checked the format; cannot happen */
    char conv = *q++;
    spec[sl++] = conv;
    spec[sl] = 0;
    p = q;
    if (conv == 'p') {
      size_t k = sizeof(void *) / 4;
      if (used + k > n) return -1;
      uint64_t a = w[used];
      if (k == 2) a |= (uint64_t)w[used + 1] << 32;
      used += k;
      fprintf(out, spec, (void *)(uintptr_t)a);
      continue;
    }
    if (used + 1 > n) return -1;
    uint32_t v = w[used++];
    if (strchr("fFeEgGaA", conv)) fprintf(out, spec, (double)cw__f32(v));
    else if (strchr("dic", conv)) fprintf(out, spec, (int)v);
    else fprintf(out, spec, (unsigned)v);
  }
  return (long)used;
}

/* Words of values a record of format f has. */
static size_t cw__record_words(const cw__fmt *f) {
  if (f->kind == CW__FMT_ASSERT) return 9;
  size_t n = 0;
  for (const char *p = f->text; *p; ++p) {
    if (*p != '%') continue;
    if (p[1] == '%') {
      ++p;
      continue;
    }
    while (*p && !strchr("diuoxXcfFeEgGaAp", *p)) ++p;
    if (!*p) break;
    n += *p == 'p' ? sizeof(void *) / 4 : 1;
  }
  return n;
}

static void cw__assert_record(cw_context *c, const cw__fmt *f, const uint32_t *w) {
  char where[160];
  if (w[0]) snprintf(where, sizeof where, "workgroup (%u, %u, %u), thread (%u, %u, %u)", w[1], w[2], w[3], w[4], w[5], w[6]);
  else snprintf(where, sizeof where, "fragment at (%g, %g)", (double)cw__f32(w[7]), (double)cw__f32(w[8]));
  char msg[1024];
  snprintf(msg, sizeof msg, "%s:%u: %s: device assertion `%s' failed (%s)", f->file, f->line, f->func, f->text, where);
  fprintf(CW__ERR, "%s\n", msg);
  if (!c->assert_failed) {
    c->assert_failed = 1;
    snprintf(c->assert_msg, sizeof c->assert_msg, "%s", msg);
  }
}

/* ------------------------------------------------------------- buffer */
WGPUBuffer cw__print_buffer(cw_context *c) {
  if (c->print_buf) return c->print_buf;
  if (!c->print_size) c->print_size = CW__PRINT_DEFAULT;
  if (c->print_size > c->limits.maxStorageBufferBindingSize) c->print_size = c->limits.maxStorageBufferBindingSize & ~(uint64_t)3;
  WGPUBufferDescriptor bd = WGPU_BUFFER_DESCRIPTOR_INIT;
  bd.label = CW__SV("cwua printf buffer");
  bd.size = c->print_size;
  bd.usage = WGPUBufferUsage_Storage | WGPUBufferUsage_CopySrc | WGPUBufferUsage_CopyDst;
  c->print_buf = wgpuDeviceCreateBuffer(c->device, &bd);
  return c->print_buf;
}

cw_result cw__print_drain(cw_context *c) {
  cw_result r = CW_SUCCESS;
  if (c->print_buf && c->print_dirty && !c->lost) {
    c->print_dirty = 0;
    uint32_t h[4];
    r = cw__read_bytes(c, c->print_buf, 0, h, sizeof h);
    size_t cap = (size_t)(c->print_size / 4) - 4, used = h[0] < cap ? h[0] : cap;
    uint32_t *w = NULL;
    if (r == CW_SUCCESS && used) {
      if (!(w = malloc(used * 4))) r = cw__fail(CW_ERROR_OUT_OF_MEMORY, "out of host memory");
      else r = cw__read_bytes(c, c->print_buf, 16, w, used * 4);
    }
    static const uint32_t zero[2] = {0, 0};
    wgpuQueueWriteBuffer(c->queue, c->print_buf, 0, zero, sizeof zero);
    if (r == CW_SUCCESS) {
      for (size_t i = 0; i < used;) {
        const cw__fmt *f = cw__find_fmt(w[i]);
        if (!f) {
          fprintf(CW__ERR, "cwua: unknown printf record %08x; the rest of the printf output is lost\n", w[i]);
          break;
        }
        size_t n = cw__record_words(f);
        if (i + 1 + n > used) break;
        if (f->kind == CW__FMT_ASSERT) cw__assert_record(c, f, w + i + 1);
        else cw__print_record(CW__OUT, f->text, w + i + 1, n);
        i += 1 + n;
      }
      fflush(CW__OUT);
      if (h[1])
        fprintf(CW__ERR, "cwua: %u printf record%s dropped: the printf buffer (%llu bytes) is full; see "
                        "cw_set_printf_buffer_size\n",
                h[1], h[1] == 1 ? " was" : "s were", (unsigned long long)c->print_size);
    }
    free(w);
  }
  if (r == CW_SUCCESS && c->assert_failed) r = cw__fail(CW_ERROR_DEVICE_ASSERT, "%s", c->assert_msg);
  return r;
}

cw_result cw_set_printf_buffer_size(size_t bytes) {
  cw_result r = CW_SUCCESS;
  cw_context *c = cw__current(&r);
  if (!c) return r;
  if (bytes < 64) return cw__fail(CW_ERROR_INVALID_VALUE, "cw_set_printf_buffer_size: %zu bytes is too small", bytes);
  pthread_mutex_lock(&c->lock);
  if (!c->host && bytes > c->limits.maxStorageBufferBindingSize)
    r = cw__fail(CW_ERROR_LIMIT_EXCEEDED, "cw_set_printf_buffer_size: the device binds at most %llu bytes",
                 (unsigned long long)c->limits.maxStorageBufferBindingSize);
  else {
    if (c->print_buf) {
      cw__print_drain(c); /* an assert stays sticky; the size still changes */
      wgpuBufferRelease(c->print_buf);
      c->print_buf = NULL;
    }
    c->print_size = (bytes + 3) & ~(size_t)3;
  }
  pthread_mutex_unlock(&c->lock);
  return r;
}

cw_result cw_get_last_error(void) {
  cw_result r = CW_SUCCESS;
  cw_context *c = cw__current(&r);
  if (!c) return r;
  pthread_mutex_lock(&c->lock);
  if (c->assert_failed) {
    r = cw__fail(CW_ERROR_DEVICE_ASSERT, "%s", c->assert_msg);
    c->assert_failed = 0;
  }
  pthread_mutex_unlock(&c->lock);
  return r;
}
