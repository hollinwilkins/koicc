/* Native multi-threaded use (I2.1): threads with their own contexts, and
 * threads sharing one context; each thread's pending command encoder. */
#define _POSIX_C_SOURCE 200809L
#include "koitest.h"
#include <pthread.h>
#include <stdio.h>

__compute__ koi_workgroup_size(64, 1, 1)
void scale(float *out, const float *in, float s, int n) {
  int i = koi_global_id.x;
  if (i < n) out[i] = in[i] * s;
}

enum { N = 4096, THREADS = 4, ROUNDS = 25 };
static koi_context *shared;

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
    koi_result r_ = (call);                                                                               \
    W_CHECK(r_ == KOI_SUCCESS, "line %d: %s returned %s: %s", __LINE__, #call, koi_result_name(r_),       \
            koi_get_error_string());                                                                      \
  } while (0)

static void work(int id) {
  static _Thread_local float in[N], out[N];
  for (int i = 0; i < N; ++i) in[i] = (float)(i + id);
  koi_dptr(float) din, dout;
  W_OK(koi_malloc(&din, sizeof in));
  W_OK(koi_malloc(&dout, sizeof out));
  for (int r = 0; r < ROUNDS; ++r) {
    W_OK(koi_memcpy(din, in, sizeof in));
    W_OK(koi_launch(scale, koi_dim3_make(N / 64, 1, 1), dout, din, (float)(r + 1), N));
    W_OK(koi_memcpy(out, dout, sizeof out));
    for (int i = 0; i < N; ++i)
      W_CHECK(out[i] == (float)(i + id) * (float)(r + 1), "thread %d, round %d: out[%d] = %g", id, r, i, out[i]);
  }
  W_OK(koi_free(din));
  W_OK(koi_free(dout));
}

static void *own_context(void *arg) {
  koi_context *c;
  koi_result r = koi_init_default(&c);
  if (r != KOI_SUCCESS) {
    if (!failed++) snprintf(failure, sizeof failure, "koi_init_default: %s", koi_get_error_string());
    return NULL;
  }
  work((int)(size_t)arg);
  koi_context_destroy(c);
  return NULL;
}

static void *shared_context(void *arg) {
  koi_set_context(shared);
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
  OK(koi_init_default(&shared));
  run(shared_context);
  /* The current context is per thread: this thread's is still `shared`. */
  CHECK(koi_get_context() == shared);
  koi_context_destroy(shared);
}

/* Each thread's pending work is its own: another thread sees it once it is
 * submitted (koi_submit, the submit limits, or the thread's exit). */
static koi_dptr(unsigned) hand;
/* A two-thread barrier (macOS has no POSIX barriers). */
typedef struct {
  pthread_mutex_t m;
  pthread_cond_t c;
  unsigned arrived, round;
} step_barrier;
static step_barrier step = {PTHREAD_MUTEX_INITIALIZER, PTHREAD_COND_INITIALIZER, 0, 0};

static void step_wait(step_barrier *b) {
  pthread_mutex_lock(&b->m);
  unsigned round = b->round;
  if (++b->arrived == 2) {
    b->arrived = 0;
    ++b->round;
    pthread_cond_broadcast(&b->c);
  } else {
    while (round == b->round) pthread_cond_wait(&b->c, &b->m);
  }
  pthread_mutex_unlock(&b->m);
}
static int hand_mode; /* 0: koi_submit, 1: exit, 2: submit limits */

__compute__ koi_workgroup_size(64, 1, 1)
void put(unsigned *p, unsigned v) { p[koi_global_id.x] = v; }

static void hand_work(void) {
  koi_set_context(shared);
  if (hand_mode == 2) W_OK(koi_set_submit_limit(1));
  W_OK(koi_launch(put, koi_dim3_make(1, 1, 1), hand, 7u));
  if (hand_mode == 1) return; /* submitted as the thread exits */
  step_wait(&step);     /* recorded */
  step_wait(&step);     /* checked by the main thread */
  if (hand_mode == 0) W_OK(koi_submit());
  step_wait(&step); /* submitted */
  W_OK(koi_set_submit_limit(0));
}
static void *hand_worker(void *arg) {
  (void)arg;
  hand_work();
  return NULL;
}

static void hand_off(int mode) {
  unsigned h[64];
  pthread_t t;
  failed = 0;
  hand_mode = mode;
  OK(koi_init_default(&shared));
  OK(koi_malloc(&hand, sizeof h));
  OK(koi_memset(hand, 0, sizeof h));
  OK(koi_device_synchronize());
  CHECK(pthread_create(&t, NULL, hand_worker, NULL) == 0);
  if (mode != 1) {
    step_wait(&step);
    OK(koi_memcpy(h, hand, sizeof h));
    /* Not submitted yet, unless the limits did it (or it's a CPU context,
     * where the work runs at once). */
    int ran = mode == 2 || koiw_context_get_device(shared) == NULL;
    TEST_ASSERT_EQUAL_UINT(ran ? 7u : 0u, h[0]);
    step_wait(&step);
    step_wait(&step);
  }
  pthread_join(t, NULL);
  TEST_ASSERT_FALSE_MESSAGE(failed, failure);
  OK(koi_memcpy(h, hand, sizeof h));
  for (int i = 0; i < 64; ++i) TEST_ASSERT_EQUAL_UINT(7u, h[i]);
  OK(koi_free(hand));
  koi_context_destroy(shared);
}

void test_threads_pending_submit(void) { hand_off(0); }
void test_threads_pending_exit(void) { hand_off(1); }
void test_threads_pending_limits(void) { hand_off(2); }
