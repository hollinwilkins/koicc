// cwua-test: expect-fail outside main under JSPI
/* Blocking in an emscripten_set_main_loop callback cannot work under JSPI
 * (there is no promising frame to suspend). CWUA must say so clearly instead
 * of trapping with a bare SuspendError. */
#include <cwua.h>
#include <emscripten/emscripten.h>
#include <stdio.h>

static int *d;

static void frame(void) {
  int h = 0;
  cwua_memcpy(&h, d, sizeof h); /* blocks: reported and aborted */
  printf("unexpectedly returned\n");
  emscripten_cancel_main_loop();
}

int main(void) {
  if (cwua_init_default(NULL) || cwua_malloc((void **)&d, sizeof *d)) return 2;
  emscripten_set_main_loop(frame, 0, 1);
  return 0;
}
