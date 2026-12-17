// include/strata/platform/cache_line.hpp - the cache line the false-sharing guards (`alignas`) pad to.
//
// POWER8/9 and Apple's aarch64 cores have 128-byte lines: two atomics 64 bytes apart share one line there, and the
// doorbell pads were written for x86's 64.
#pragma once
#if defined(__powerpc64__) || (defined(__aarch64__) && defined(__APPLE__))
#define STRATA_CACHE_LINE 128
#else
#define STRATA_CACHE_LINE 64
#endif
