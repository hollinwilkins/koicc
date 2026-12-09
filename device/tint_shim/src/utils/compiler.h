// Stand-in for Dawn's src/utils/compiler.h, which Tint's public headers
// include but the Dawn release does not ship. Only these macros are used.
#ifndef CWUA_TINT_SHIM_COMPILER_H_
#define CWUA_TINT_SHIM_COMPILER_H_
#define DAWN_LIKELY(x) __builtin_expect(!!(x), 1)
#define DAWN_UNLIKELY(x) __builtin_expect(!!(x), 0)
#define DAWN_UNSAFE_BUFFERS(...) __VA_ARGS__
#endif
