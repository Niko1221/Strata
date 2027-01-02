#pragma once
#include <cstdint>

namespace strata::core {
void project_router_logits(const float* x, uint16_t* bf16_scratch, const uint16_t* weights,
                           float* logits, int64_t width, int64_t experts, void* stream);
}
