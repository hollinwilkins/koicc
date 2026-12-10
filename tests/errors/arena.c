// Arena (M10) constructs that are rejected, with their messages.
#include <koi.h>
#include <stdatomic.h>

struct node { int value; struct node *next; unsigned char tag[4]; koi_f16 h; };

__device__ static int typed_only(struct node *n) { return n->value; }
__device__ struct node *first(void *a, __arena__ struct node *b) { return b; } // expected-error {{must return a pointer into its first arena parameter}}
__device__ static int takes_alloc(koi_arena_allocator a) { return 0; }                 // expected-error {{koi_arena_allocator can only be a kernel parameter}}

__compute__ koi_workgroup_size(1, 1, 1)
void k_bad(void *a, __arena__ struct node *b, struct node **heads, int *out, koi_arena_allocator al) {
  struct node *n = a;
  _Atomic int *ai = (_Atomic int *)a;
  atomic_fetch_add_explicit(ai, 1, memory_order_relaxed);   // expected-error {{atomics are not supported in arenas}}
  n->next = b;                                              // expected-error {{must point into the same arena}}
  struct node *h = heads[0];                                // expected-error {{several arenas}}
  out[0] = typed_only(n);                                   // expected-error {{an arena pointer can only be passed to a void * or __arena__ parameter}}
  n->tag[1] = 3;                                            // expected-error {{storing a single byte or 16-bit value}}
  n->h = (koi_f16)1.0f;                                     // expected-error {{storing a single koi_f16}}
  void *v = (void *)out;                                    // expected-error {{only arena pointers}}
  out[1] = h->value + (v != 0);
  out[2] = takes_alloc(al);                                 // expected-error {{can only be used with koi_arena_alloc}}
}

__compute__ koi_workgroup_size(1, 1, 1)
void k_none(struct node **heads, int *out) {
  out[0] = heads[0]->value;                                 // expected-error {{the function has no arena parameter}}
}

__vertex__ koi_f32_4 vs(__arena__ const struct node *n) {    // expected-error {{supported in kernels only}}
  return koi_f32_4_make(0, 0, 0, 1);
}
