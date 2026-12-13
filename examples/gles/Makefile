# An OpenGL ES 2.0 window on Linux (X11 and EGL, loaded at run time).
#   make CC=koicc && ./window      (or make run: headless, as CI runs it)
CC ?= koicc
CFLAGS ?= -O2 -Wall

window: window.c
	$(CC) $(CFLAGS) -o $@ window.c -ldl -lm

run: window
	./window --headless

clean:
	rm -f window window.ppm

.PHONY: run clean
