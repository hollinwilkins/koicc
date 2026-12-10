# A small multi-file Koi program with a static library of device functions.
#   make CC=koicc && make run
CC ?= koicc
CFLAGS ?= -O2 -Wall
AR ?= ar

OBJS = main.o blur.o
LIBOBJS = mathlib/lerp.o mathlib/clampi.o mathlib/window.o

blur: $(OBJS) mathlib/libmathlib.a
	$(CC) $(CFLAGS) -o $@ $(OBJS) -Lmathlib -lmathlib

mathlib/libmathlib.a: $(LIBOBJS)
	$(AR) rcs $@ $(LIBOBJS)

%.o: %.c
	$(CC) $(CFLAGS) -Imathlib -MMD -MP -c $< -o $@

run: blur
	./blur

clean:
	rm -f blur $(OBJS) $(LIBOBJS) $(OBJS:.o=.d) $(LIBOBJS:.o=.d) mathlib/libmathlib.a

-include $(OBJS:.o=.d) $(LIBOBJS:.o=.d)
.PHONY: run clean
