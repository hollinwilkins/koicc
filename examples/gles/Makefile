# The OpenGL ES 2.0 API (koigles20_): offscreen.c on a context of Koi's own,
# and (Linux) window.c in an X11 window with EGL, loaded at run time.
#   make CC=koicc && ./offscreen && ./window
#   make run: both headless, as CI runs them (macOS: offscreen, on ANGLE
#   from KOI_ANGLE_DIR)
CC ?= koicc
CFLAGS ?= -O2 -Wall
# OpenGL ES 2.0 is opt-in: koicc emits GLSL ES 1.00 for programs that name it.
KOIFLAGS = --koi-backends=gles20,cpu
ifeq ($(shell uname -s),Linux)
PROGRAMS = offscreen window
else
PROGRAMS = offscreen
endif

all: $(PROGRAMS)

offscreen: offscreen.c
	$(CC) $(KOIFLAGS) $(CFLAGS) -o $@ offscreen.c -lm

window: window.c
	$(CC) $(KOIFLAGS) $(CFLAGS) -o $@ window.c -ldl -lm

run: $(PROGRAMS)
	./offscreen
	if [ -x window ]; then ./window --headless; fi

clean:
	rm -f offscreen window window.ppm image.ppm

.PHONY: all run clean
