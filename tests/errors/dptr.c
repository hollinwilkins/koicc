// Device pointers (M20): host code can't dereference a koi_dptr, convert it to
// a host pointer without a cast, or pass a host pointer to a kernel or shader.
#include <koi.h>
#include <string.h>

struct node {
  int value;
  koi_dptr(struct node) next;
};

__compute__ koi_workgroup_size(64, 1, 1)
void copy(float *out, const float *in) { out[koi_global_id.x] = in[koi_global_id.x]; }

// Device code uses koi_dptr values as ordinary pointers.
__compute__ koi_workgroup_size(1, 1, 1)
void walk(__arena__ struct node *n, koi_dptr(int) out) { out[0] = n->next ? n->next->value : n->value; }

__vertex__ koi_f32_4 vs(const koi_f32_2 *pos) { return koi_f32_4_make(pos[koi_vertex_index].x, 0.0f, 0.0f, 1.0f); }
__fragment__ koi_f32_4 fs(koi_f32_4 in) { return in; }

static float *leak(koi_dptr(float) d) { return d; }          // expected-error {{device pointer of type 'koi_dptr(float)' stored as host pointer type 'float *'}}
static void take(float *p) { (void)p; }

void errors(koi_dptr(float) d, koi_dptr(struct node) n, WGPUTextureView view) {
  float h[4], x = *d;                                         // expected-error {{cannot dereference device pointer of type 'koi_dptr(float)'}}
  x += d[1];                                                  // expected-error {{cannot dereference device pointer}}
  int v = n->value;                                           // expected-error {{cannot dereference device pointer of type 'koi_dptr(struct node)'}}
  float *p = d;                                               // expected-error {{stored as host pointer type 'float *'}}
  p = d + 1;                                                  // expected-error {{stored as host pointer type 'float *'}}
  memcpy(h, d, sizeof h);                                     // expected-error {{stored as host pointer type 'const void *'}}
  take(d);                                                    // expected-error {{stored as host pointer type 'float *'}}
  float *arr[1] = {d};                                        // expected-error {{stored as host pointer type 'float *'}}
  struct { float *f; } s = {d};                               // expected-error {{stored as host pointer type 'float *'}}
  koi_launch(copy, koi_dim3_make(1, 1, 1), h, d);             // expected-error {{argument 1 of 'copy' is a host pointer ('float[4]')}}
  koi_launch(copy, koi_dim3_make(1, 1, 1), d, p);             // expected-error {{argument 2 of 'copy' is a host pointer ('float *')}}
  koi_launch(walk, koi_dim3_make(1, 1, 1), n, &v);            // expected-error {{argument 2 of 'walk' is a host pointer ('int *')}}
  koi_f32_2 tri[3];
  koiw_draw(vs, fs, koiw_draw_config(.color = {{.view = view}}, .vertex_count = 3), (tri), ()); // expected-error {{argument 1 of 'vs' is a host pointer}}
  float *hp;
  koi_malloc(&hp, 16);                                        // expected-error {{koi_malloc stores a device pointer: pass the address of a koi_dptr, not 'float **'}}
  (void)x; (void)arr; (void)s; (void)leak;
}

void allowed(koi_dptr(float) d, koi_dptr(float) e, koi_dptr(struct node) n, WGPUTextureView view) {
  float h[4];
  koi_dptr(float) a, b;                                       // one type: both are device pointers
  koi_malloc(&a, 16);
  koi_malloc((void **)&b, 16);
  koi_dptr(float) q = d + 2;
  koi_ptrdiff diff = e - d;
  if (d == NULL || d != e || !q) diff = 0;
  float *cast = (float *)d;                                   // an explicit cast is deliberate
  koi_dptr(float) elem = &d[1];
  koi_dptr(int) field = &n->value;
  size_t size = sizeof *d + sizeof d[0];
  koi_memcpy(d, h, sizeof h);
  koi_memcpy(h, d, sizeof h);
  koi_memcpy(d, e, sizeof h);
  koi_memset(d, 0, sizeof h);
  koi_launch(copy, koi_dim3_make(1, 1, 1), q, d);
  koi_launch(copy, koi_dim3_make(1, 1, 1), (koi_dptr(float))h, NULL); // a cast gets past the check
  koi_launch(walk, koi_dim3_make(1, 1, 1), n, (koi_dptr(int))d);
  struct node host = {1, n};
  koi_dptr(koi_f32_2) tri = (koi_dptr(koi_f32_2))d;
  koiw_draw(vs, fs, koiw_draw_config(.color = {{.view = view}}, .vertex_count = 3), (tri), ());
  (void)diff; (void)cast; (void)elem; (void)field; (void)size; (void)host; (void)a; (void)b;
}
