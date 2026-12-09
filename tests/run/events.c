/* Events and asynchronous copies. */
#include "../include/check.h"
#include <string.h>
#ifdef __EMSCRIPTEN__
#include <emscripten/emscripten.h>
#define YIELD() emscripten_sleep(0) /* let the JS event loop deliver results */
#else
#define YIELD() ((void)0)
#endif

__compute__ cwua_workgroup_size(64, 1, 1)
void fill(unsigned *p, unsigned v, int n) {
  int i = cwua_global_id.x;
  if (i < n) p[i] = v + (unsigned)i;
}

int main(void) {
  enum { N = 1 << 16 };
  static unsigned h[N], h2[N];
  OK(cwua_init_default(NULL));
  unsigned *d, *d2;
  OK(cwua_malloc((void **)&d, sizeof h));
  OK(cwua_malloc((void **)&d2, sizeof h));

  /* An event after a launch. */
  OK(cwua_launch(fill, cwua_dim3_make(N / 64, 1, 1), d, 5u, N));
  cwua_event *e;
  OK(cwua_event_record(&e));
  cwua_result q = cwua_event_query(e);
  CHECK(q == CWUA_SUCCESS || q == CWUA_NOT_READY);
  OK(cwua_event_wait(e));
  OK(cwua_event_query(e)); /* stays complete */
  cwua_event_destroy(e);

  /* Asynchronous device-to-host copy: dst is valid after the wait. */
  memset(h, 0, sizeof h);
  OK(cwua_memcpy_async(h, d, sizeof h, &e));
  OK(cwua_event_wait(e));
  for (int i = 0; i < N; ++i) CHECK(h[i] == 5u + (unsigned)i);
  cwua_event_destroy(e);

  /* Polling until done. */
  OK(cwua_launch(fill, cwua_dim3_make(N / 64, 1, 1), d, 9u, N));
  OK(cwua_memcpy_async(h2 + 1, d + 1, (N - 2) * sizeof(unsigned), &e));
  while ((q = cwua_event_query(e)) == CWUA_NOT_READY) YIELD();
  OK(q);
  for (int i = 1; i < N - 1; ++i) CHECK(h2[i] == 9u + (unsigned)i);
  cwua_event_destroy(e);

  /* Other directions return completed-able events too. */
  OK(cwua_memcpy_async(d2, h, sizeof h, &e));
  OK(cwua_event_wait(e));
  cwua_event_destroy(e);
  cwua_event *e2;
  OK(cwua_memcpy_async(d, d2, sizeof h, &e2));
  OK(cwua_memcpy_async(h2, d, sizeof h, &e));
  cwua_event_destroy(e2); /* destroying waits */
  OK(cwua_event_wait(e));
  for (int i = 0; i < N; ++i) CHECK(h2[i] == 5u + (unsigned)i);
  cwua_event_destroy(e);

  /* A pending copy is completed by destroy without being waited for. */
  OK(cwua_memcpy_async(h2, d, sizeof h, &e));
  cwua_event_destroy(e);

  EXPECT(CWUA_ERROR_INVALID_VALUE, cwua_event_wait(NULL));
  EXPECT(CWUA_ERROR_INVALID_VALUE, cwua_memcpy_async(h, d, sizeof h + 4, &e));
  EXPECT(CWUA_ERROR_INVALID_VALUE, cwua_event_record(NULL));
  return 0;
}
