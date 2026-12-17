// ling32_trace.hpp: one timestamped, flushed stderr line for the big start-up steps (device allocations, host registrations, uploads), so that a stall is visible in the log within a minute
// (Windows iGPU: a huge allocation or page-lock can sit in the driver for minutes with no output).  Lines: "[  12.34s] what".
#pragma once
#include <chrono>
#include <cstdarg>
#include <cstdio>

namespace l32 {
inline void trace(const char* fmt, ...) {
    static const std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();
    const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    char b[480];
    va_list a;
    va_start(a, fmt);
    std::vsnprintf(b, sizeof b, fmt, a);
    va_end(a);
    std::fprintf(stderr, "[%7.2fs] %s\n", s, b);
    std::fflush(stderr);
}
}  // namespace l32
