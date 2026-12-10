/* Events and asynchronous copies. */
#include "koitest.h"
#include <string.h>
#ifdef __EMSCRIPTEN__
#include <emscripten/emscripten.h>
#define YIELD() emscripten_sleep(0) /* let the JS event loop deliver results */
#else
#define YIELD() ((void)0)
#endif

__compute__ koi_workgroup_size(64, 1, 1)
void fill_value(unsigned *p, unsigned v, int n) {
  int i = koi_global_id.x;
  if (i < n) p[i] = v + (unsigned)i;
}

enum { N = 1 << 16 };
static unsigned h[N], h2[N];

/* An event after a launch; argument errors. */
void test_events_record(void) {
  unsigned *d;
  OK(koi_malloc((void **)&d, sizeof h));
  OK(koi_launch(fill_value, koi_dim3_make(N / 64, 1, 1), d, 5u, N));
  koi_event *e;
  OK(koi_event_record(&e));
  koi_result q = koi_event_query(e);
  CHECK(q == KOI_SUCCESS || q == KOI_NOT_READY);
  OK(koi_event_wait(e));
  OK(koi_event_query(e)); /* stays complete */
  koi_event_destroy(e);
  EXPECT(KOI_ERROR_INVALID_VALUE, koi_event_wait(NULL));
  EXPECT(KOI_ERROR_INVALID_VALUE, koi_memcpy_async(h, d, sizeof h + 4, &e));
  EXPECT(KOI_ERROR_INVALID_VALUE, koi_event_record(NULL));
  OK(koi_free(d));
}

/* Asynchronous copies in every direction: dst is valid after the wait. */
void test_events_async_copies(void) {
  unsigned *d, *d2;
  koi_event *e;
  koi_result q;
  OK(koi_malloc((void **)&d, sizeof h));
  OK(koi_malloc((void **)&d2, sizeof h));
  OK(koi_launch(fill_value, koi_dim3_make(N / 64, 1, 1), d, 5u, N));
  memset(h, 0, sizeof h);
  OK(koi_memcpy_async(h, d, sizeof h, &e));
  OK(koi_event_wait(e));
  for (int i = 0; i < N; ++i) CHECK(h[i] == 5u + (unsigned)i);
  koi_event_destroy(e);

  /* Polling until done. */
  OK(koi_launch(fill_value, koi_dim3_make(N / 64, 1, 1), d, 9u, N));
  OK(koi_memcpy_async(h2 + 1, d + 1, (N - 2) * sizeof(unsigned), &e));
  while ((q = koi_event_query(e)) == KOI_NOT_READY) YIELD();
  OK(q);
  for (int i = 1; i < N - 1; ++i) CHECK(h2[i] == 9u + (unsigned)i);
  koi_event_destroy(e);

  /* Other directions return completed-able events too. */
  OK(koi_memcpy_async(d2, h, sizeof h, &e));
  OK(koi_event_wait(e));
  koi_event_destroy(e);
  koi_event *e2;
  OK(koi_memcpy_async(d, d2, sizeof h, &e2));
  OK(koi_memcpy_async(h2, d, sizeof h, &e));
  koi_event_destroy(e2); /* destroying waits */
  OK(koi_event_wait(e));
  for (int i = 0; i < N; ++i) CHECK(h2[i] == 5u + (unsigned)i);
  koi_event_destroy(e);

  /* A pending copy is completed by destroy without being waited for. */
  OK(koi_memcpy_async(h2, d, sizeof h, &e));
  koi_event_destroy(e);
  OK(koi_free(d));
  OK(koi_free(d2));
}
