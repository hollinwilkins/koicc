/* Native multi-threaded use (I2.1): threads with their own contexts, and
 * threads sharing one context. */
#include "cwtest.h"
#include <pthread.h>
#include <stdio.h>

__compute__ cw_workgroup_size(64, 1, 1)
void scale(float *out, const float *in, float s, int n) {
  int i = cw_global_id.x;
  if (i < n) out[i] = in[i] * s;
}

enum { N = 4096, THREADS = 4, ROUNDS = 25 };
static cw_context *shared;

/* Unity cannot fail a test from another thread: workers record their first
 * failure here, and the test checks it after joining them. */
static _Atomic int failed;
static char failure[512];
#define W_CHECK(cond, ...)                                       \
  do {                                                           \
    if (!(cond)) {                                               \
      if (!failed++) snprintf(failure, sizeof failure, __VA_ARGS__); \
      return;                                                    \
    }                                                            \
  } while (0)
#define W_OK(call)                                                                                       \
  do {                                                                                                   \
    cw_result r_ = (call);                                                                               \
    W_CHECK(r_ == CW_SUCCESS, "line %d: %s returned %s: %s", __LINE__, #call, cw_result_name(r_),       \
            cw_get_error_string());                                                                      \
  } while (0)

static void work(int id) {
  static _Thread_local float in[N], out[N];
  for (int i = 0; i < N; ++i) in[i] = (float)(i + id);
  float *din, *dout;
  W_OK(cw_malloc((void **)&din, sizeof in));
  W_OK(cw_malloc((void **)&dout, sizeof out));
  for (int r = 0; r < ROUNDS; ++r) {
    W_OK(cw_memcpy(din, in, sizeof in));
    W_OK(cw_launch(scale, cw_dim3_make(N / 64, 1, 1), dout, din, (float)(r + 1), N));
    W_OK(cw_memcpy(out, dout, sizeof out));
    for (int i = 0; i < N; ++i)
      W_CHECK(out[i] == (float)(i + id) * (float)(r + 1), "thread %d, round %d: out[%d] = %g", id, r, i, out[i]);
  }
  W_OK(cw_free(din));
  W_OK(cw_free(dout));
}

static void *own_context(void *arg) {
  cw_context *c;
  cw_result r = cw_init_default(&c);
  if (r != CW_SUCCESS) {
    if (!failed++) snprintf(failure, sizeof failure, "cw_init_default: %s", cw_get_error_string());
    return NULL;
  }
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
  failed = 0;
  for (size_t i = 0; i < THREADS; ++i) CHECK(pthread_create(&t[i], NULL, fn, (void *)i) == 0);
  for (int i = 0; i < THREADS; ++i) pthread_join(t[i], NULL);
  TEST_ASSERT_FALSE_MESSAGE(failed, failure);
}

void test_threads_own_contexts(void) { run(own_context); }

void test_threads_shared_context(void) {
  OK(cw_init_default(&shared));
  run(shared_context);
  /* The current context is per thread: this thread's is still `shared`. */
  CHECK(cw_get_context() == shared);
  cw_context_destroy(shared);
}
