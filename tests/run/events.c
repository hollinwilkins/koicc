/* Events and asynchronous copies. */
#include "../include/check.h"
#include <string.h>
#ifdef __EMSCRIPTEN__
#include <emscripten/emscripten.h>
#define YIELD() emscripten_sleep(0) /* let the JS event loop deliver results */
#else
#define YIELD() ((void)0)
#endif

__compute__ cw_workgroup_size(64, 1, 1)
void fill(unsigned *p, unsigned v, int n) {
  int i = cw_global_id.x;
  if (i < n) p[i] = v + (unsigned)i;
}

int main(void) {
  enum { N = 1 << 16 };
  static unsigned h[N], h2[N];
  OK(cw_init_default(NULL));
  unsigned *d, *d2;
  OK(cw_malloc((void **)&d, sizeof h));
  OK(cw_malloc((void **)&d2, sizeof h));

  /* An event after a launch. */
  OK(cw_launch(fill, cw_dim3_make(N / 64, 1, 1), d, 5u, N));
  cw_event *e;
  OK(cw_event_record(&e));
  cw_result q = cw_event_query(e);
  CHECK(q == CW_SUCCESS || q == CW_NOT_READY);
  OK(cw_event_wait(e));
  OK(cw_event_query(e)); /* stays complete */
  cw_event_destroy(e);

  /* Asynchronous device-to-host copy: dst is valid after the wait. */
  memset(h, 0, sizeof h);
  OK(cw_memcpy_async(h, d, sizeof h, &e));
  OK(cw_event_wait(e));
  for (int i = 0; i < N; ++i) CHECK(h[i] == 5u + (unsigned)i);
  cw_event_destroy(e);

  /* Polling until done. */
  OK(cw_launch(fill, cw_dim3_make(N / 64, 1, 1), d, 9u, N));
  OK(cw_memcpy_async(h2 + 1, d + 1, (N - 2) * sizeof(unsigned), &e));
  while ((q = cw_event_query(e)) == CW_NOT_READY) YIELD();
  OK(q);
  for (int i = 1; i < N - 1; ++i) CHECK(h2[i] == 9u + (unsigned)i);
  cw_event_destroy(e);

  /* Other directions return completed-able events too. */
  OK(cw_memcpy_async(d2, h, sizeof h, &e));
  OK(cw_event_wait(e));
  cw_event_destroy(e);
  cw_event *e2;
  OK(cw_memcpy_async(d, d2, sizeof h, &e2));
  OK(cw_memcpy_async(h2, d, sizeof h, &e));
  cw_event_destroy(e2); /* destroying waits */
  OK(cw_event_wait(e));
  for (int i = 0; i < N; ++i) CHECK(h2[i] == 5u + (unsigned)i);
  cw_event_destroy(e);

  /* A pending copy is completed by destroy without being waited for. */
  OK(cw_memcpy_async(h2, d, sizeof h, &e));
  cw_event_destroy(e);

  EXPECT(CW_ERROR_INVALID_VALUE, cw_event_wait(NULL));
  EXPECT(CW_ERROR_INVALID_VALUE, cw_memcpy_async(h, d, sizeof h + 4, &e));
  EXPECT(CW_ERROR_INVALID_VALUE, cw_event_record(NULL));
  return 0;
}
