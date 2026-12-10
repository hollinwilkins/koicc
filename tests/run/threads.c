/* Native multi-threaded use (I2.1): threads with their own contexts, and
 * threads sharing one context. */
#include "../include/check.h"
#include <pthread.h>

__compute__ cw_workgroup_size(64, 1, 1)
void scale(float *out, const float *in, float s, int n) {
  int i = cw_global_id.x;
  if (i < n) out[i] = in[i] * s;
}

enum { N = 4096, THREADS = 4, ROUNDS = 25 };
static cw_context *shared;

static void work(int id) {
  static _Thread_local float in[N], out[N];
  for (int i = 0; i < N; ++i) in[i] = (float)(i + id);
  float *din, *dout;
  OK(cw_malloc((void **)&din, sizeof in));
  OK(cw_malloc((void **)&dout, sizeof out));
  for (int r = 0; r < ROUNDS; ++r) {
    OK(cw_memcpy(din, in, sizeof in));
    OK(cw_launch(scale, cw_dim3_make(N / 64, 1, 1), dout, din, (float)(r + 1), N));
    OK(cw_memcpy(out, dout, sizeof out));
    for (int i = 0; i < N; ++i) CHECK(out[i] == (float)(i + id) * (float)(r + 1));
  }
  OK(cw_free(din));
  OK(cw_free(dout));
}

static void *own_context(void *arg) {
  cw_context *c;
  OK(cw_init_default(&c));
  work((int)(size_t)arg);
  cw_context_destroy(c);
  return NULL;
}

static void *shared_context(void *arg) {
  cw_set_context(shared);
  work((int)(size_t)arg);
  return NULL;
}

static void run(void *(*fn)(void *)) {
  pthread_t t[THREADS];
  for (size_t i = 0; i < THREADS; ++i) CHECK(pthread_create(&t[i], NULL, fn, (void *)i) == 0);
  for (int i = 0; i < THREADS; ++i) pthread_join(t[i], NULL);
}

int main(void) {
  run(own_context);
  OK(cw_init_default(&shared));
  run(shared_context);
  /* The current context is per thread: this thread's is still `shared`. */
  CHECK(cw_get_context() == shared);
  cw_context_destroy(shared);
  return 0;
}
