# The Vulkan API (koiv_): real pointers and doubles, a geometry shader and a
# cooperative matrix. Linux only.
#   make CC=koicc && make run      (./vulkan image.ppm saves the squares)
CC ?= koicc
CFLAGS ?= -O2 -Wall

vulkan: vulkan.c
	$(CC) $(CFLAGS) -o $@ vulkan.c

run: vulkan
	./vulkan

clean:
	rm -f vulkan image.ppm

.PHONY: run clean
