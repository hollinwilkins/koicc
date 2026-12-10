/* arena.c - cw_arena_allocator: allocation inside an arena from device code.
 *
 * The state is a 16-byte device allocation of four u32 words: the next free
 * byte and the end of the arena, as offsets from the start of the arena's
 * allocation (what device code's arena pointers hold), and the start offset
 * for cw_arena_allocator_reset. Device code allocates with one atomicAdd
 * on the first word (see cw_arena_alloc in device/emitter.cpp). */
#include "rt.h"
#include <string.h>

cw_result cw_arena_allocator_create(void *arena, size_t size, cw_arena_allocator *out) {
  cw_result r = CW_SUCCESS;
  if (!out) return cw__fail(CW_ERROR_INVALID_VALUE, "cw_arena_allocator_create: out is NULL");
  memset(out, 0, sizeof *out);
  cw_context *c = cw__current(&r);
  if (!c) return r;
  pthread_mutex_lock(&c->lock);
  size_t off = 0;
  cw__alloc *a = cw__lookup(c, arena, &off);
  size_t asize = a ? a->size : 0;
  pthread_mutex_unlock(&c->lock);
  if (!a) return cw__fail(CW_ERROR_INVALID_VALUE, "cw_arena_allocator_create: %p is not a device pointer", arena);
  if (off % 16) return cw__fail(CW_ERROR_INVALID_VALUE, "cw_arena_allocator_create: the arena must be 16-byte aligned");
  if (size > asize - off)
    return cw__fail(CW_ERROR_INVALID_VALUE, "cw_arena_allocator_create: %zu bytes at offset %zu overrun a %zu-byte allocation",
                   size, off, asize);
  if (off + size > 0xfffffff0u)
    return cw__fail(CW_ERROR_LIMIT_EXCEEDED, "cw_arena_allocator_create: arenas are limited to 4 GiB");
  unsigned *state;
  if ((r = cw_malloc((void **)&state, 16)) != CW_SUCCESS) return r;
  uint32_t init[4] = {(uint32_t)off, (uint32_t)(off + size), (uint32_t)off, 0};
  if ((r = cw_memcpy(state, init, sizeof init)) != CW_SUCCESS) {
    cw_free(state);
    return r;
  }
  out->arena = arena;
  out->state = state;
  return CW_SUCCESS;
}

cw_result cw_arena_allocator_reset(const cw_arena_allocator *a) {
  if (!a || !a->state) return cw__fail(CW_ERROR_INVALID_VALUE, "cw_arena_allocator_reset: no allocator");
  uint32_t start;
  cw_result r = cw_memcpy(&start, a->state + 2, 4);
  if (r != CW_SUCCESS) return r;
  return cw_memcpy(a->state, &start, 4);
}

cw_result cw_arena_allocator_used(const cw_arena_allocator *a, size_t *used) {
  if (!a || !a->state || !used) return cw__fail(CW_ERROR_INVALID_VALUE, "cw_arena_allocator_used: NULL argument");
  uint32_t s[4];
  cw_result r = cw_memcpy(s, a->state, sizeof s);
  if (r != CW_SUCCESS) return r;
  /* Failed allocations still advance the counter. */
  *used = (size_t)((s[0] < s[1] ? s[0] : s[1]) - s[2]);
  return CW_SUCCESS;
}

cw_result cw_arena_allocator_destroy(cw_arena_allocator *a) {
  if (!a) return CW_SUCCESS;
  cw_result r = cw_free(a->state);
  a->state = NULL;
  a->arena = NULL;
  return r;
}

/* The host body of cw_arena_alloc, which kernels run on CPU contexts
 * (where the state is host memory), like the device version. */
void *cw_arena_alloc(cw_arena_allocator a, unsigned size) {
  if (!a.state) return NULL;
  unsigned sz = (size + 15u) & ~15u;
  unsigned o = __atomic_fetch_add(&a.state[0], sz, __ATOMIC_RELAXED);
  unsigned end = __atomic_load_n(&a.state[1], __ATOMIC_RELAXED);
  if (o > end || sz > end - o) return NULL;
  return (char *)a.arena - a.state[2] + o;
}
