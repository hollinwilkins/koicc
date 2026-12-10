// koi-test: expect-fail outside main under JSPI
/* Blocking in an emscripten_set_main_loop callback cannot work under JSPI
 * (there is no promising frame to suspend). Koi must say so clearly instead
 * of trapping with a bare SuspendError. */
#include <koi.h>
#include <emscripten/emscripten.h>
#include <stdio.h>

static koi_dptr(int) d;

static void frame(void) {
  int h = 0;
  koi_memcpy(&h, d, sizeof h); /* blocks: reported and aborted */
  printf("unexpectedly returned\n");
  emscripten_cancel_main_loop();
}

int main(void) {
  if (koi_init_default(NULL) || koi_malloc(&d, sizeof *d)) return 2;
  emscripten_set_main_loop(frame, 0, 1);
  return 0;
}
