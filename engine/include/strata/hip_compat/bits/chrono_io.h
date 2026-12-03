#pragma once
// ROCm 5.7's clang (17) cannot parse libstdc++ 13's <format>, which <chrono> pulls in through
// <bits/chrono_io.h>: the out-of-line definition of basic_format_string is a C++20 form clang 17 does not
// accept ("does not match any declaration").  clang 18 reads it (the fix landed there), so only the older
// compilers take this path.  The engine uses <chrono> for its clocks and durations and never for the
// formatting operators that header adds, so on a compiler that cannot parse it this file stands in for the
// header.  A newer clang reads the real one.
#if defined(__clang__) && __clang_major__ < 18
#else
#include_next <bits/chrono_io.h>
#endif
