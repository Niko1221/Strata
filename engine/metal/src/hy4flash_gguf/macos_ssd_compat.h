// SPDX-License-Identifier: MIT
// engine/metal/src/hy4flash_gguf/macos_ssd_compat.h - macOS compatibility shim for shared engram_io.cpp.
// Shared engine/include/strata/hy4flash_gguf/ssd_store.hpp references Linux O_DIRECT and posix_fadvise
// inside DirectIoFile (unused on macOS, where EngramRows uses F_NOCACHE/pread).
#pragma once

#if defined(__APPLE__)
#include <fcntl.h>
#include <sys/types.h>
#ifndef O_DIRECT
#define O_DIRECT 0
#endif
#ifndef POSIX_FADV_DONTNEED
#define POSIX_FADV_DONTNEED 4
#endif
static inline int posix_fadvise(int, off_t, off_t, int) { return 0; }
#endif
