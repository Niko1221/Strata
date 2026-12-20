#pragma once
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
namespace lane_head {
inline bool flag(const char* k){ const char* s=std::getenv(k);return s && !std::strcmp(s,"1"); }
// Optional final selector output, alive only during the host-side graph recording.
struct Outputs { void* stream; float* values; int32_t* tokens; const int32_t* vocab; };
}
