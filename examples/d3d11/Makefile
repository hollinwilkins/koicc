# The Direct3D 11 API (koid11_): pointers in an arena, generic code on the
# same context, and a draw. Linux only, through DXVK
# (tools/fetch-deps.sh d3d11).
#   make CC=koicc && make run      (./d3d11 image.ppm saves the image)
CC ?= koicc
CFLAGS ?= -O2 -Wall

d3d11: d3d11.c
	$(CC) --koi-backends=d3d11,cpu $(CFLAGS) -o $@ d3d11.c

run: d3d11
	./d3d11

clean:
	rm -f d3d11 image.ppm

.PHONY: run clean
