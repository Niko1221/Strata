#pragma once

#include <cstdint>
#include <vector>

namespace strata_vit::detail {

constexpr int kPrecisionBits = 32 - 8 - 2;  // 22 fixed-point fraction bits

struct ResizeTaps {
    int stride = 0;
    std::vector<int> first;
    std::vector<int> count;
    std::vector<int32_t> w;
};

#if defined(__x86_64__) || defined(_M_X64)
void pass_x_avx2(const uint8_t* src, int w, int h, uint8_t* dst, int out_w, const ResizeTaps& t);
void pass_y_avx2(const uint8_t* src, int w, int out_h, uint8_t* dst, const ResizeTaps& t);
#endif

}  // namespace strata_vit::detail
