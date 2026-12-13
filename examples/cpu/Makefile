# The CPU runtime: kernels as C on the host, beside a GPU backend.
#   make CC=koicc && make run      (make CFLAGS='-g -O0' to debug the kernel)
CC ?= koicc
CFLAGS ?= -O2 -Wall

cpu: cpu.c
	$(CC) $(CFLAGS) -o $@ cpu.c

run: cpu
	./cpu

clean:
	rm -f cpu

.PHONY: run clean
