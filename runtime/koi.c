/* koi.c - the Koi runtime, for builds without koicc: compile this file
 * with any C11 compiler (clang, gcc, emcc) and link it into the program,
 * with the same KOI_NO_<NAME> defines as the program's other files. On
 * macOS with Metal, compile koi.m instead. */
#define KOI_IMPLEMENTATION
#include "koi.h"
