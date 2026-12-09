/* Native multi-threaded use (I2.1): threads with their own contexts, and
 * threads sharing one context. */
#include "../include/check.h"
#include <pthread.h>

__compute__ cwua_workgroup_size(64, 1, 1)
void scale(float *out, const float *in, float s, int n) {
  int i = cwua_global_id.x;
  if (i < n) out[i] = in[i] * s;
}

enum { N = 4096, THREADS = 4, ROUNDS = 25 };
static cwua_context *shared;

static void work(int id) {
  static _Thread_local float in[N], out[N];
  for (int i = 0; i < N; ++i) in[i] = (float)(i + id);
  float *din, *dout;
  OK(cwua_malloc((void **)&din, sizeof in));
  OK(cwua_malloc((void **)&dout, sizeof out));
  for (int r = 0; r < ROUNDS; ++r) {
    OK(cwua_memcpy(din, in, sizeof in));
    OK(cwua_launch(scale, cwua_dim3_make(N / 64, 1, 1), dout, din, (float)(r + 1), N));
    OK(cwua_memcpy(out, dout, sizeof out));
    for (int i = 0; i < N; ++i) CHECK(out[i] == (float)(i + id) * (float)(r + 1));
  }
  OK(cwua_free(din));
  OK(cwua_free(dout));
}

static void *own_context(void *arg) {
  cwua_context *c;
  OK(cwua_init_default(&c));
  work((int)(size_t)arg);
  cwua_context_destroy(c);
  return NULL;
}

static void *shared_context(void *arg) {
  cwua_set_context(shared);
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
  OK(cwua_init_default(&shared));
  run(shared_context);
  /* The current context is per thread: this thread's is still `shared`. */
  CHECK(cwua_get_context() == shared);
  cwua_context_destroy(shared);
  return 0;
}
