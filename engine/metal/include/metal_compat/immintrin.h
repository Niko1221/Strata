// metal/include/metal_compat/immintrin.h - the x86 intrinsics the host loops use, on arm64: the spin-wait hint and
// the store fence before a host flag is raised (verify.cpp, session.cpp, mtp.cpp, graph.cpp).
#pragma once
#if defined(__x86_64__) || defined(__i386__)
// macOS on an Intel / AMD x86_64 host (a discrete GPU): the compiler has the real intrinsics; the arm64 stand-ins below would redeclare builtins.
#include_next <immintrin.h>
#else
static inline void _mm_pause() { __asm__ __volatile__("yield"); }
static inline void _mm_sfence() { __asm__ __volatile__("dmb ishst" ::: "memory"); }
#endif
