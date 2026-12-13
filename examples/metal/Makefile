# The Metal API (koim_): a SIMD-group matrix, a mesh shader and tile memory.
# macOS only.
#   make CC=koicc && make run      (./metal image.ppm saves the image)
CC ?= koicc
CFLAGS ?= -O2 -Wall

metal: metal.c
	$(CC) $(CFLAGS) -o $@ metal.c

run: metal
	./metal

clean:
	rm -f metal image.ppm

.PHONY: run clean
