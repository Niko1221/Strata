// Host GGUF IQ dequant bridge shared by loader, embeddings, and CPU expert paths.
#include "nc_gguf.hpp"
#include "ncx/ncx_iq_codec.cuh"

namespace strata::nemochonk {

bool nc_iq_dequant_row_f32(NcQuantType qt, const uint8_t* src, float* dst, int64_t K) noexcept {
    const int code = static_cast<int>(qt);
    const size_t bytes = nc_qtype_block_bytes(qt);
    if (!ncx::is_gguf_iq_code(code) || bytes == 0 || K <= 0 || (K & 255) != 0) return false;
    for (int64_t b = 0; b < K / 256; ++b) {
        if (!ncx::iq_dequant_sb_host(code, src + static_cast<size_t>(b) * bytes, dst + b * 256)) return false;
    }
    return true;
}

float nc_iq_dot_sb_f32(NcQuantType qt, const uint8_t* src, const float* x) noexcept {
    return ncx::iq_dot_sb_host(static_cast<int>(qt), src, x);
}

} // namespace strata::nemochonk
