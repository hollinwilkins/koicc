/* koi.m - the Koi runtime on macOS, where the Metal backend is
 * Objective-C: compile this file with clang (without -fobjc-arc) and link
 * it into the program with -framework Foundation -framework Metal -lobjc,
 * with the same KOI_NO_<NAME> defines as the program's other files. */
#define KOI_IMPLEMENTATION
#include "koi.h"
