/* teardown_race.c - stress for the context-teardown driver race (M9; see the
 * execution report). Not run by ctest. Build and run on a GPU:
 *   koicc -O2 -pthread teardown_race.c -o teardown_race && ./teardown_race 60
 * Thread T loops creating and destroying contexts, while churn threads keep
 * starting short-lived threads that use a shared context (launch + copy) and
 * exit. A watchdog reports a hang. */
#define _GNU_SOURCE
#include <koi.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <unistd.h>

__compute__ koi_workgroup_size(64, 1, 1) void bump(unsigned *p) { p[koi_global_id.x] += 1u; }

static koi_context *shared;
static volatile int stop;
static volatile long progress, cycles, shorts;

static void *short_lived(void *arg) {
  (void)arg;
  koi_set_context(shared);
  unsigned h[64]; koi_dptr(unsigned) d;
  if (koi_malloc(&d, sizeof h) == KOI_SUCCESS) {
    koi_launch(bump, koi_dim3_make(1, 1, 1), d);
    koi_memcpy(h, d, sizeof h);
    koi_free(d);
  }
  __atomic_add_fetch(&shorts, 1, __ATOMIC_RELAXED);
  return NULL; /* exits: thread-local destructors run here */
}
static void *churn(void *arg) {
  (void)arg;
  while (!stop) {
    pthread_t t[4];
    for (int i = 0; i < 4; ++i) pthread_create(&t[i], NULL, short_lived, NULL);
    for (int i = 0; i < 4; ++i) pthread_join(t[i], NULL);
    __atomic_add_fetch(&progress, 1, __ATOMIC_RELAXED);
  }
  return NULL;
}
static void *cycler(void *arg) {
  (void)arg;
  while (!stop) {
    koi_context *c;
    if (koi_init_default(&c) != KOI_SUCCESS) { fprintf(stderr, "init: %s\n", koi_get_error_string()); exit(2); }
    koi_dptr(unsigned) d;
    koi_malloc(&d, 256);
    koi_launch(bump, koi_dim3_make(1, 1, 1), d);
    koi_device_synchronize();
    koi_context_destroy(c);
    __atomic_add_fetch(&cycles, 1, __ATOMIC_RELAXED);
    __atomic_add_fetch(&progress, 1, __ATOMIC_RELAXED);
  }
  return NULL;
}
int main(int argc, char **argv) {
  int secs = argc > 1 ? atoi(argv[1]) : 30;
  if (koi_init_default(&shared) != KOI_SUCCESS) return 2;
  pthread_t a, b[3];
  pthread_create(&a, NULL, cycler, NULL);
  for (int i = 0; i < 3; ++i) pthread_create(&b[i], NULL, churn, NULL);
  long last = -1;
  for (int s = 0; s < secs; ++s) {
    sleep(1);
    long p = progress;
    if (p == last) {
      sleep(10);
      if (progress == p) { printf("HANG after %ld cycles, %ld short threads\n", cycles, shorts); fflush(stdout); _exit(3); }
    }
    last = p;
  }
  stop = 1;
  pthread_join(a, NULL);
  for (int i = 0; i < 3; ++i) pthread_join(b[i], NULL);
  koi_context_destroy(shared);
  printf("ok: %ld context cycles, %ld short-lived threads\n", cycles, shorts);
  return 0;
}
