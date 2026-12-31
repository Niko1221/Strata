#pragma once

#include "strata/kernels/q4s_expert_sycl.hpp"

#include <array>
#include <cstdint>
#include <sycl/sycl.hpp>

namespace strata::kernels::q4s_hc {

// One projection for each attention and FFN half. Capturing the addresses
// by value keeps the metadata valid without another device allocation.
constexpr int workspace_banks = 80;
using Sources = std::array<const uint16_t*, workspace_banks>;

// Same layout as pack_hc_weight. One lane owns eight consecutive BF16
// values. Four or eight lanes select a common exponent base by XOR.
template <bool Striped, size_t Elements, bool Check>
inline void pack_plane(sycl::queue& q, Sources src, uint8_t* image, int* invalid) {
    constexpr int lanes = (Striped ? hc_down_exponent_group : hc_exponent_group) / 8;
    constexpr unsigned zero = Striped ? 7 : 15;
    static_assert(Elements % 1024 == 0 && (lanes == 4 || lanes == 8));
    q.parallel_for(sycl::nd_range<1>{workspace_banks * (Elements / 8), 128},
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            const int id = it.get_global_linear_id();
            const int bank = id / (Elements / 8), k = id % (Elements / 8);
            const auto words = reinterpret_cast<const sycl::ushort8*>(src[bank])[k];
            auto* dst = image + bank * bank_bytes;
            bool bad = false;
            unsigned low = 255, high = 0;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const unsigned value = words[j], e = (value >> 7) & 255u;
                if constexpr (Check) bad |= e == 255 || (!e && (value & 127u));
                const unsigned x = Striped ? e / 2 : e;
                low = sycl::min(low, e ? x : 255u);
                if constexpr (Check) high = sycl::max(high, x);
            }
            auto sg = it.get_sub_group();
#pragma unroll
            for (unsigned n = 1; n < lanes; n *= 2) {
                low = sycl::min(low, sycl::permute_group_by_xor(sg, low, n));
                if constexpr (Check) high = sycl::max(high, sycl::permute_group_by_xor(sg, high, n));
            }
            if constexpr (Check) {
                if (bad || (low != 255 && high - low >= zero)) {
                    sycl::atomic_ref<int, sycl::memory_order::relaxed, sycl::memory_scope::device,
                                     sycl::access::address_space::global_space>(*invalid).store(1);
                }
            }
            if (!(k % lanes)) dst[Elements + Elements / 2 + k / lanes] = low == 255 ? 0 : low;
            sycl::ushort8 mantissa = words;
            if constexpr (!Striped)
                mantissa = (words & uint16_t(127)) | ((words >> uint16_t(8)) & uint16_t(128));
            const auto sig = sycl::bit_cast<sycl::uint2>(mantissa.convert<uint8_t>());
            uint32_t delta = 0;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const unsigned v = words[j], e = (v >> 7) & 255u;
                unsigned code = e ? (Striped ? e / 2 : e) - low : zero;
                if constexpr (Striped) code |= (v >> 12) & 8u;
                delta |= code << (j * 4);
            }
            const int index = Striped ? ((k & ~63) | ((k & 12) << 2) | ((k & 48) >> 2) | (k & 3)) : k;
            const int offset = (index / 16) * 32 + index % 16;
            reinterpret_cast<uint32_t*>(dst)[offset] = sig[0];
            reinterpret_cast<uint32_t*>(dst)[offset + 16] = sig[1];
            reinterpret_cast<uint32_t*>(dst + Elements)[index] = delta;
        });
}

template <bool Check>
inline void pack_workspace(sycl::queue& q, const uint16_t* const* inputs, uint8_t* image, int* invalid = nullptr) {
    Sources down, inject, up;
    for (int b = 0; b < workspace_banks; ++b) {
        down[b] = inputs[3 * b];
        inject[b] = inputs[3 * b + 1];
        up[b] = inputs[3 * b + 2];
    }
    pack_plane<true, hc_up_elements, Check>(q, down, image, invalid);
    pack_plane<true, hc_inject_elements, Check>(q, inject, image + hc_down_packed_bytes, invalid);
    pack_plane<false, hc_up_elements, Check>(q, up, image + hc_down_inject_packed_bytes, invalid);
}

} // namespace strata::kernels::q4s_hc
