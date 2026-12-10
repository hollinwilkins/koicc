/* Arenas (M10): untyped buffers holding linked structures, and
 * koi_arena_allocator. Lists and trees built on the host and on the device,
 * walked on the device. */
#include "koitest.h"
#include <string.h>

struct node {
  int value;
  koi_dptr(struct node) next; /* written by the host too */
};

/* Sum of the list starting at head. */
__device__ static int list_sum(__arena__ const struct node *head) {
  int s = 0;
  for (const struct node *n = head; n; n = n->next) s += n->value;
  return s;
}

__compute__ koi_workgroup_size(1, 1, 1)
void walk_one(__arena__ const struct node *head, int *out) {
  out[0] = list_sum(head);
  int len = 0;
  const struct node *n = head;
  while (n) {
    ++len;
    n = n->next;
  }
  out[1] = len;
}

/* A list built on the host: device pointers written into arena memory. */
void test_arena_host_list(void) {
  enum { N = 10 };
  koi_dptr(struct node) arena;
  OK(koi_malloc(&arena, N * sizeof(struct node)));
  struct node host[N];
  memset(host, 0, sizeof host);
  for (int i = 0; i < N; ++i) {
    host[i].value = i * 3 + 1;
    host[i].next = i + 1 < N ? arena + (i + 1) : NULL; /* device addresses */
  }
  OK(koi_memcpy(arena, host, sizeof host));
  int res[2]; koi_dptr(int) out;
  OK(koi_malloc(&out, sizeof res));
  OK(koi_launch(walk_one, koi_dim3_make(1, 1, 1), arena, out));
  OK(koi_memcpy(res, out, sizeof res));
  int want = 0;
  for (int i = 0; i < N; ++i) want += i * 3 + 1;
  CHECK(res[0] == want);
  CHECK(res[1] == N);
  /* From the middle. */
  OK(koi_launch(walk_one, koi_dim3_make(1, 1, 1), arena + 7, out));
  OK(koi_memcpy(res, out, sizeof res));
  CHECK(res[0] == 22 + 25 + 28 && res[1] == 3);
  OK(koi_free(out));
  OK(koi_free(arena));
}

/* Each invocation builds its own list from allocator memory. */
__compute__ koi_workgroup_size(64, 1, 1)
void build_lists(koi_arena_allocator a, struct node **heads, unsigned n) {
  unsigned i = koi_global_id.x;
  if (i >= n) return;
  struct node *head = NULL;
  for (unsigned k = 0; k < i % 7 + 1; ++k) {
    struct node *e = koi_arena_alloc(a, sizeof(struct node));
    if (!e) break;
    e->value = (int)(i * 10 + k);
    e->next = head;
    head = e;
  }
  heads[i] = head;
}

__compute__ koi_workgroup_size(64, 1, 1)
void sum_lists(const void *arena, struct node *const *heads, int *out, unsigned n) {
  unsigned i = koi_global_id.x;
  if (i >= n) return;
  out[i] = list_sum(heads[i]);
}

void test_arena_device_lists(void) {
  enum { N = 300, BYTES = 64 * 1024 };
  koi_dptr(void) arena;
  koi_dptr(struct node *) heads;
  koi_dptr(int) out;
  OK(koi_malloc(&arena, BYTES));
  OK(koi_malloc(&heads, N * sizeof *heads));
  OK(koi_malloc(&out, N * sizeof *out));
  koi_arena_allocator a;
  OK(koi_arena_allocator_create(arena, BYTES, &a));
  OK(koi_launch(build_lists, koi_dim3_make((N + 63) / 64, 1, 1), a, heads, (unsigned)N));
  OK(koi_launch(sum_lists, koi_dim3_make((N + 63) / 64, 1, 1), arena, heads, out, (unsigned)N));
  int res[N];
  OK(koi_memcpy(res, out, sizeof res));
  int bad = 0;
  size_t nodes = 0;
  for (int i = 0; i < N; ++i) {
    int len = i % 7 + 1, want = 0;
    for (int k = 0; k < len; ++k) want += i * 10 + k;
    nodes += len;
    if (res[i] != want && bad++ < 5) printf("list %d: %d, want %d\n", i, res[i], want);
  }
  CHECK(bad == 0);
  size_t used;
  OK(koi_arena_allocator_used(&a, &used));
  CHECK(used == nodes * ((sizeof(struct node) + 15) / 16 * 16));

  /* The host reads the lists back: pointers are device addresses. */
  static unsigned char copy[BYTES];
  koi_dptr(struct node) h[N]; /* device addresses */
  OK(koi_memcpy(copy, arena, BYTES));
  OK(koi_memcpy(h, heads, sizeof h));
  int sum = 0;
  for (koi_dptr(struct node) p = h[5]; p; p = ((struct node *)(copy + ((char *)p - (char *)arena)))->next)
    sum += ((struct node *)(copy + ((char *)p - (char *)arena)))->value;
  CHECK(sum == 50 + 51 + 52 + 53 + 54 + 55);

  /* Full: allocation fails and returns NULL; reset frees everything. */
  OK(koi_arena_allocator_reset(&a));
  OK(koi_arena_allocator_used(&a, &used));
  CHECK(used == 0);
  koi_arena_allocator small;
  OK(koi_arena_allocator_create((char *)arena + 1024, 256, &small));
  OK(koi_launch(build_lists, koi_dim3_make((N + 63) / 64, 1, 1), small, heads, (unsigned)N));
  OK(koi_launch(sum_lists, koi_dim3_make((N + 63) / 64, 1, 1), arena, heads, out, (unsigned)N));
  OK(koi_arena_allocator_used(&small, &used));
  CHECK(used == 256);
  OK(koi_arena_allocator_destroy(&small));
  OK(koi_arena_allocator_destroy(&a));
  EXPECT(KOI_ERROR_INVALID_VALUE, koi_arena_allocator_create((char *)arena + 8, 64, &a)); /* unaligned */
  EXPECT(KOI_ERROR_INVALID_VALUE, koi_arena_allocator_create(arena, BYTES + 16, &a));    /* too big */
  OK(koi_free(out));
  OK(koi_free(heads));
  OK(koi_free(arena));
}

/* A binary search tree built by one invocation, searched by many. */
struct tnode {
  int key, value;
  struct tnode *left, *right;
};

__compute__ koi_workgroup_size(1, 1, 1)
void build_tree(koi_arena_allocator a, struct tnode **root, const int *keys, unsigned n) {
  for (unsigned i = 0; i < n; ++i) {
    struct tnode *e = koi_arena_alloc(a, sizeof *e);
    e->key = keys[i];
    e->value = keys[i] * 2 + 1;
    e->left = NULL;
    e->right = NULL;
    if (!*root) {
      *root = e;
      continue;
    }
    struct tnode *t = *root;
    for (;;) {
      if (e->key < t->key) {
        if (!t->left) {
          t->left = e;
          break;
        }
        t = t->left;
      } else {
        if (!t->right) {
          t->right = e;
          break;
        }
        t = t->right;
      }
    }
  }
}

__device__ static struct tnode *find(__arena__ struct tnode *t, int key) {
  while (t && t->key != key) t = key < t->key ? t->left : t->right;
  return t;
}

__device__ static int depth(__arena__ const struct tnode *t, int key) {
  int d = 0;
  while (t && t->key != key) {
    t = key < t->key ? t->left : t->right;
    ++d;
  }
  return t ? d : -1;
}

__compute__ koi_workgroup_size(64, 1, 1)
void search(void *arena, struct tnode *const *root, int *out, unsigned n) {
  unsigned i = koi_global_id.x;
  if (i >= n) return;
  struct tnode *f = find(*root, (int)i);
  out[2 * i] = f ? f->value : -1;
  out[2 * i + 1] = depth(*root, (int)i);
}

void test_arena_tree(void) {
  enum { N = 200, Q = 256 };
  int keys[N];
  for (int i = 0; i < N; ++i) keys[i] = (i * 37) % N; /* a permutation of 0..N-1 */
  koi_dptr(void) arena;
  koi_dptr(struct tnode *) root;
  koi_dptr(int) dkeys, out;
  OK(koi_malloc(&arena, N * 32));
  OK(koi_malloc(&root, sizeof *root));
  OK(koi_malloc(&dkeys, sizeof keys));
  OK(koi_malloc(&out, 2 * Q * sizeof(int)));
  OK(koi_memset(root, 0, sizeof *root));
  OK(koi_memcpy(dkeys, keys, sizeof keys));
  koi_arena_allocator a;
  OK(koi_arena_allocator_create(arena, N * 32, &a));
  OK(koi_launch(build_tree, koi_dim3_make(1, 1, 1), a, root, dkeys, (unsigned)N));
  OK(koi_launch(search, koi_dim3_make(Q / 64, 1, 1), arena, root, out, (unsigned)Q));
  int res[2 * Q];
  OK(koi_memcpy(res, out, sizeof res));
  int bad = 0;
  for (int i = 0; i < Q; ++i) {
    int want = i < N ? i * 2 + 1 : -1;
    if (res[2 * i] != want && bad++ < 5) printf("key %d: %d, want %d\n", i, res[2 * i], want);
    if ((i < N) != (res[2 * i + 1] >= 0) && bad++ < 5) printf("key %d: depth %d\n", i, res[2 * i + 1]);
  }
  CHECK(bad == 0);
  CHECK(res[2 * keys[0] + 1] == 0); /* the first key is the root */
  OK(koi_arena_allocator_destroy(&a));
  OK(koi_free(out));
  OK(koi_free(dkeys));
  OK(koi_free(root));
  OK(koi_free(arena));
}

/* Typed access to untyped memory: casts, byte and vector loads, nested
 * fields and arrays, &p->field, pointer arithmetic and comparison, compound
 * assignment and ++, struct copies, NULL. */
struct rec {
  int a;
  float f;
  unsigned char tag[4];
  int arr[3];
  koi_f32_4 v;
};
struct pair {
  int x, y;
};

__compute__ koi_workgroup_size(1, 1, 1)
void misc(void *arena, int *out) {
  struct rec *r = (struct rec *)arena;
  unsigned char *bytes = arena;
  out[0] = r->a;
  out[1] = (int)r->f;
  out[2] = (int)r[1].v.z;
  out[3] = r->tag[2];
  out[4] = bytes[sizeof(struct rec) + 9]; /* r[1].tag[1] */
  int *pa = &r[1].arr[1];
  out[5] = *pa;
  out[6] = pa[-1];
  r[1].a += 5;
  r[1].arr[2]++;
  ++r[1].arr[2];
  out[7] = (int)(&r[2] - r);
  out[8] = &r->arr[2] > &r->arr[0];
  r[2].v = r[1].v;
  r[2].v.x = 7.5f;
  struct pair *pp = (struct pair *)(bytes + 3 * sizeof(struct rec));
  struct pair q = *pp;
  out[9] = q.x * 100 + q.y;
  q.x += 1;
  pp[1] = q;
  out[10] = r == (struct rec *)arena;
  out[11] = !r;
  struct rec *z = NULL;
  out[12] = z == NULL;
  out[13] = z ? 1 : 2;
  struct rec *s = r;
  s++;
  s += 1;
  out[14] = (int)(s - r);
  void *back = s;
  out[15] = back == (void *)&r[2];
}

void test_arena_access(void) {
  enum { BYTES = 4 * sizeof(struct rec) };
  unsigned char host[BYTES];
  memset(host, 0, sizeof host);
  struct rec *r = (struct rec *)host;
  r[0].a = 41;
  r[0].f = 2.5f;
  memcpy(r[0].tag, "\x01\x02\x03\x04", 4);
  memcpy(r[1].tag, "\x0a\x0b\x0c\x0d", 4);
  r[1].a = 10;
  r[1].arr[0] = 100;
  r[1].arr[1] = 101;
  r[1].arr[2] = 102;
  r[1].v = koi_f32_4_make(1, 2, 3, 4);
  struct pair *pp = (struct pair *)(host + 3 * sizeof(struct rec));
  pp[0].x = 6;
  pp[0].y = 7;
  koi_dptr(void) arena;
  int res[16]; koi_dptr(int) out;
  OK(koi_malloc(&arena, BYTES));
  OK(koi_malloc(&out, sizeof res));
  OK(koi_memcpy(arena, host, BYTES));
  OK(koi_launch(misc, koi_dim3_make(1, 1, 1), arena, out));
  OK(koi_memcpy(res, out, sizeof res));
  int want[16] = {41, 2, 3, 3, 0x0b, 101, 100, 2, 1, 607, 1, 0, 1, 2, 2, 1};
  for (int i = 0; i < 16; ++i)
    if (res[i] != want[i]) printf("out[%d] = %d, want %d\n", i, res[i], want[i]);
  CHECK(!memcmp(res, want, sizeof want));
  unsigned char back[BYTES];
  OK(koi_memcpy(back, arena, BYTES));
  struct rec *b = (struct rec *)back;
  CHECK(b[1].a == 15 && b[1].arr[2] == 104);
  CHECK(b[2].v.x == 7.5f && b[2].v.y == 2 && b[2].v.w == 4);
  struct pair *bp = (struct pair *)(back + 3 * sizeof(struct rec));
  CHECK(bp[1].x == 7 && bp[1].y == 7);
  OK(koi_free(out));
  OK(koi_free(arena));
}
