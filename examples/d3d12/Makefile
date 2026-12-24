# The Direct3D 12 API (koid12_): real pointers, generic code on the same
# context, and a draw. Linux only, through vkd3d-proton
# (tools/fetch-deps.sh d3d12).
#   make CC=koicc && make run      (./d3d12 image.ppm saves the image)
CC ?= koicc
CFLAGS ?= -O2 -Wall

d3d12: d3d12.c
	$(CC) --koi-backends=d3d12,cpu $(CFLAGS) -o $@ d3d12.c

run: d3d12
	./d3d12

clean:
	rm -f d3d12 image.ppm

.PHONY: run clean
