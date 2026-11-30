// TRANSITION TEST (delete with the old artifact/dequant.hpp): wraps the CURRENT dequant.hpp in a private namespace and exposes it as a
// compiled black-box oracle for dequant_oracle_cmp_test.cpp.  The wrapper is never read, only called.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#define STRATA_GGUF_MAIN_DISABLED
#include "strata/artifact/gguf_reader.hpp"

namespace old_dq {
#include "strata/artifact/dequant.hpp"
}

#include "dequant_oracle.hpp"

namespace cp2 {
void oracle_block(int type, const uint8_t* b, float* out) {
    using namespace old_dq::strata;
    switch (type) {
        case OQ2_0: dequantize_q2_0(b, out); break;
        case OQ8_0: dequantize_q8_0(b, out); break;
        case OQ4_0: dequantize_q4_0(b, out); break;
        case OQ5_0: dequantize_q5_0(b, out); break;
        case OQ5_1: dequantize_q5_1(b, out); break;
        case OIQ4_NL: dequantize_iq4_nl(b, out); break;
        case OQ6_K: dequantize_q6_K(b, out); break;
        case OQ4_K: dequantize_q4_K(b, out); break;
        case OQ5_K: dequantize_q5_K(b, out); break;
        case OQ3_K: dequantize_q3_K(b, out); break;
        case OIQ4_XS: dequantize_iq4_xs(b, out); break;
    }
}
float oracle_fp16(uint16_t h) { return old_dq::strata::fp16_to_fp32(h); }
float oracle_bf16(uint16_t h) { return old_dq::strata::bf16_to_fp32(h); }
void oracle_f16_row(const uint8_t* p, float* out, int n) { old_dq::strata::dequantize_f16(p, out, n); }
void oracle_bf16_row(const uint8_t* p, float* out, int n) { old_dq::strata::dequantize_bf16(p, out, n); }
void oracle_f32_row(const uint8_t* p, float* out, int n) { old_dq::strata::dequantize_f32(p, out, n); }
void oracle_scale_min(int j, const uint8_t* q, uint8_t& d, uint8_t& m) { old_dq::strata::get_scale_min_k4(j, q, d, m); }
int oracle_kvalue(int i) { return old_dq::strata::kvalues_iq4nl[i]; }
}  // namespace cp2
