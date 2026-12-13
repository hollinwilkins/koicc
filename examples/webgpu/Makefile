# The WebGPU API (koiw_): inline WGSL, subgroups, multisampling and
# webgpu.h on the context's device.
#   make CC=koicc && make run      (./webgpu image.ppm saves the triangle)
#   On the web: KOI_HOSTCC=emcc koicc -O2 webgpu.c -o webgpu.js
CC ?= koicc
CFLAGS ?= -O2 -Wall

webgpu: webgpu.c
	$(CC) $(CFLAGS) -o $@ webgpu.c

run: webgpu
	./webgpu

clean:
	rm -f webgpu image.ppm

.PHONY: run clean
