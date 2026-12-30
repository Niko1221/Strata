#include "bmg_direct_experts.hpp"
#include "strata/kernels/iq_dequant_expert.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/prefill/bmg_gate_up.hpp"
#include "strata/prefill/gemm.hpp"
#include "strata/prefill/kernels.hpp"
#include "strata/sycl_queue.hpp"
#include "strata/core/geometry.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {
namespace direct = strata::prefill::bmg_direct;
constexpr int guard = 64;

std::vector<uint8_t> packed_matrix(int type, size_t elements, std::mt19937& random) {
    const size_t block_size = type == 10 ? 84 : type == 11 ? 110 : type == 23 ? 136 : type == 12 ? 144 : type == 42 ? 18 : type == 16 ? 66 : type == 22 ? 82 : 56;
    std::vector<uint8_t> bytes(elements / (type == 42 ? 64 : 256) * block_size);
    for (auto& value : bytes) value = uint8_t(random());
    for (size_t i = 0; i < bytes.size(); i += block_size) {
        // Finite scales, including signed zero. IQ1_M splits its FP16 scale across four words.
        const auto scale_bits = [&] {
            if (type == 12 || type == 23) {
                const uint16_t bits = uint16_t(random() % 0x2800);
                return uint16_t((random() & 1 ? 0x8000u : 0) | bits);
            }
            return uint16_t((random() & 1 ? 0x8000u : 0u) | ((random() % 4) * 0x0c00u));
        };
        const uint16_t scale = scale_bits();
        if (type == 10 || type == 11) {
            const auto d = sycl::bit_cast<uint16_t>(sycl::half((int(random() % 65535) - 32767) / 16000000.f));
            std::memcpy(bytes.data() + i + (type == 10 ? 80 : 108), &d, sizeof(d));
            if (type == 10) {
                const auto minimum = sycl::bit_cast<uint16_t>(sycl::half((random() % 4096) / 2400000.f));
                std::memcpy(bytes.data() + i + 82, &minimum, sizeof(minimum));
            }
        } else if (type != 29) {
            std::memcpy(bytes.data() + i, &scale, sizeof(scale));
            if (type == 12) {
                const uint16_t minimum = scale_bits();
                std::memcpy(bytes.data() + i + 2, &minimum, sizeof(minimum));
            }
        } else {
            for (unsigned j = 0; j < 4; ++j) {
                auto& high = bytes[i + 49 + j * 2];
                high = uint8_t((high & 15u) | (((scale >> (4*j)) & 15u) << 4));
            }
        }
    }
    return bytes;
}

bool compare(sycl::queue& q, strata::prefill::Gemm& gemm, int type, std::mt19937& random, const std::vector<int>& counts,
             bool offset_down = false, int reference_rows = 0, size_t gate_offset = 0, size_t up_offset = 0,
             int wide_parts = 0, int down_format = 0) {
    const int rows = *std::max_element(counts.begin(), counts.end());
    const bool low = type == 10 || type == 11;
    const bool lite = low || type == 23;
    const int width = lite ? 2048 : 2560, hidden = lite ? 512 : 640;
    const int down_type = low ? down_format : type == 23 ? 12 : 42;
    const int gu_elems = 2 * hidden * width, d_elems = hidden * width;
    const int hidden_stride = rows * hidden + 2 * guard, output_stride = rows * width + 2 * guard;
    const size_t count = counts.size();
    auto* weights_gu = sycl::malloc_device<uint16_t>(gu_elems, q);
    auto* weights_d = sycl::malloc_device<uint16_t>(d_elems, q);
    auto* projected = sycl::malloc_device<float>(rows * 2 * hidden, q);
    auto* x = sycl::malloc_device<uint16_t>(count * rows * width, q);
    std::vector<uint16_t> input(count * rows * width);
    for (auto& item : input) {
        item = sycl::bit_cast<uint16_t>(sycl::half(float(int(random() % 4097) - 2048) / 256.0f));
    }
    q.memcpy(x, input.data(), input.size() * sizeof(input[0]));
    auto* h = sycl::malloc_device<uint16_t>(count * hidden_stride, q);
    auto* y = sycl::malloc_device<float>(count * output_stride, q);
    auto* href = sycl::malloc_device<uint16_t>(count * hidden_stride, q);
    auto* yref = sycl::malloc_device<float>(count * output_stride, q);
    q.fill(href, uint16_t(0x7d55), count * hidden_stride);
    q.fill(yref, -371.5f, count * output_stride);
    direct::Batch batch{};
    batch.count = count;
    std::vector<uint8_t*> allocations;
    auto upload = [&](int format, size_t elements, size_t offset = 0) {
        auto bytes = packed_matrix(format, elements, random);
        uint8_t* ptr = sycl::malloc_device<uint8_t>(offset + bytes.size(), q);
        q.memcpy(ptr + offset, bytes.data(), bytes.size()).wait_and_throw();
        allocations.push_back(ptr);
        return ptr + offset;
    };
    for (int i = 0; i < int(count); ++i) {
        auto& e = batch.experts[i];
        e = {x + i * rows * width, upload(type, d_elems, i == 0 ? gate_offset : 0), upload(type, d_elems, i == 0 ? up_offset : 0),
             upload(down_type, d_elems, offset_down && i == 0 ? 32 : 0),
             h + i * hidden_stride + guard, y + i * output_stride + guard, counts[i]};
        auto* hr = href + i * hidden_stride + guard;
        // Use the separate, generic weight decoders for the GEMM reference. Compare
        // the combined fallback directly as well, before rounding can hide a bad weight.
        std::vector<uint16_t> combined, reference;
        if (type == 23 && i == 0) {
            combined.resize(gu_elems + d_elems);
            strata::kernels::iq_dequant_expert_f16(type, down_type, e.gate, e.up, e.down,
                                                   hidden, width, weights_gu, weights_d, &q);
            q.memcpy(combined.data(), weights_gu, gu_elems * sizeof(uint16_t));
            q.memcpy(combined.data() + gu_elems, weights_d, d_elems * sizeof(uint16_t)).wait_and_throw();
        }
        strata::kernels::iq_dequant_gu_f16(type, e.gate, e.up, hidden, width, weights_gu, &q);
        strata::kernels::iq_dequant_f16(down_type, e.down, d_elems, weights_d, &q);
        if (!combined.empty()) {
            reference.resize(combined.size());
            q.memcpy(reference.data(), weights_gu, gu_elems * sizeof(uint16_t));
            q.memcpy(reference.data() + gu_elems, weights_d, d_elems * sizeof(uint16_t)).wait_and_throw();
            if (reference != combined) {
                std::fprintf(stderr, "combined expert dequant differs from independent G/U and down decoders\n");
                return false;
            }
        }
        // Multiple panels with the same split-K share a submission on the optimized path.
        const int step = reference_rows ? reference_rows : e.rows;
        for (int r = 0; r < e.rows; r += step) {
            const int n = std::min(step, e.rows - r);
            gemm.f16(e.x + r * width, weights_gu, projected, n, 2 * hidden, width);
            strata::prefill::swiglu_interleaved(projected, hr + r * hidden, n, &q);
            gemm.f16(hr + r * hidden, weights_d, yref + i * output_stride + guard + r * width, n, width, hidden);
        }
    }
    std::vector<uint16_t> expected_h(count * hidden_stride), actual_h(expected_h.size());
    std::vector<float> expected_y(count * output_stride), actual_y(expected_y.size());
    q.memcpy(expected_h.data(), href, expected_h.size() * sizeof(*href));
    q.memcpy(expected_y.data(), yref, expected_y.size() * sizeof(*yref)).wait_and_throw();
    bool ok = true;
    const std::vector<int> layouts = lite ? std::vector<int>{0} : std::vector<int>{0, 1, 3};
    for (int layout : layouts) {
        q.fill(h, uint16_t(0x7d55), count * hidden_stride);
        q.fill(y, -371.5f, count * output_stride);
        if (low) {
            direct::gate_kq(q, batch, type, reference_rows);
            direct::down_kq(q, batch, down_type, reference_rows);
        } else if (type == 23) {
            if (wide_parts) {
                if (wide_parts == 1) direct::gate_qwen4_wide(q, batch);
                else direct::gate_qwen4(q, batch, wide_parts == 4 ? 64 : 128);
                direct::down_qwen4(q, batch, 128);
            } else {
                direct::gate_qwen4(q, batch, reference_rows);
                direct::down_qwen4(q, batch, reference_rows);
            }
        } else {
            direct::gate(q, batch, type, layout);
            direct::down(q, batch, layout);
        }
        q.memcpy(actual_h.data(), h, actual_h.size() * sizeof(*h));
        q.memcpy(actual_y.data(), y, actual_y.size() * sizeof(*y)).wait_and_throw();
        if (std::memcmp(actual_h.data(), expected_h.data(), count * hidden_stride * sizeof(*h)) ||
            std::memcmp(actual_y.data(), expected_y.data(), count * output_stride * sizeof(*y))) {
            std::fprintf(stderr, "direct expert parity failed at format %d, layout %d\n", type, layout);
            for (int e = 0; e < int(count); ++e) {
                int dh = 0, dy = 0;
                for (int j = 0; j < counts[e] * hidden; ++j) dh += actual_h[e * hidden_stride + guard + j] != expected_h[e * hidden_stride + guard + j];
                for (int j = 0; j < counts[e] * width; ++j) dy += actual_y[e * output_stride + guard + j] != expected_y[e * output_stride + guard + j];
                std::fprintf(stderr, "rows=%d hidden_diff=%d output_diff=%d\n", counts[e], dh, dy);
            }
            ok = false;
        }
    }
    for (auto ptr : allocations) sycl::free(ptr, q);
    for (void* ptr : std::array<void*, 8>{weights_gu, weights_d, projected, x, h, y, href, yref}) sycl::free(ptr, q);
    return ok;
}
} // namespace

int main(int argc, char**) {
    auto& q = dpct::get_in_order_queue();
    if (!strata::prefill::bmg_gate_up::supported(q)) return 77;
    if (argc != 1) return 2;
    strata::prefill::Gemm gemm;
    std::string error;
    if (!gemm.init(&q, 0, error)) return 1;
    std::mt19937 random(17);
    if constexpr (strata::core::kCompiledGeometry.n_embd == 2048 && strata::core::kCompiledGeometry.n_ff == 512) {
#ifndef STRATA_SYCL_NO_ONEMKL
        const char* xmx = std::getenv("STRATA_DENSE_XMX");
        if (!xmx || xmx[0] != '1') {
            for (auto [gt, dt] : {std::pair{10, 12}, std::pair{10, 23}, std::pair{11, 23}, std::pair{11, 12}}) {
                for (int n : {1, 7, 16, 32, 33, 48, 64, 65, 96, 128}) {
                    if (!compare(q, gemm, gt, random, {n, 2 * n, 3 * n}, false, n, 0, 0, 0, dt)) return 1;
                }
                // Exercise both halves of the 16-entry descriptor tree and
                // an unaligned Q4_K base, including a partially filled batch.
                if (!compare(q, gemm, gt, random, {1, 3, 7, 12, 31, 8, 11, 4, 20, 30, 6, 7, 9, 17, 4, 32},
                             false, 32, 0, 0, 0, dt)) return 1;
                if (!compare(q, gemm, gt, random, {8, 4, 9, 7, 3, 32, 13, 2, 11, 18, 23},
                             true, 32, 0, 0, 0, dt)) return 1;
                std::printf("direct GGUF expert types %d/%d passed all three row classes\n", gt, dt);
            }
        }
#endif
        for (int first : {1, 2}) {
            std::vector<int> counts;
            for (int rows = first; rows <= 32; rows += 2) counts.push_back(rows);
            if (!compare(q, gemm, 23, random, counts)) return 1;
        }
        for (int first = 33; first <= 128; first += 16) {
            std::vector<int> counts;
            for (int n = first; n < first + 16; ++n) counts.push_back(n);
            if (!compare(q, gemm, 23, random, counts)) return 1;
        }
        if (!compare(q, gemm, 23, random, {7, 16}, true)) return 1;
        const std::vector<int> gate_rows{5, 11, 15, 18, 23, 27, 29, 32};
        if (!compare(q, gemm, 23, random, gate_rows, false, 0, 32, 0)) return 1;
        if (!compare(q, gemm, 23, random, gate_rows, false, 0, 0, 32)) return 1;
        for (int n : {19, 46, 90})
            if (!compare(q, gemm, 23, random, {2 * n, 3 * n}, false, n)) return 1;
        // The merged rows still use the original split-K of a 32-row panel.
        for (const std::vector<int>& rows : {
                 std::vector<int>{7, 8, 28, 2, 19, 28, 7, 8, 5, 31, 12, 1, 23, 9, 1, 40},
                 std::vector<int>{7, 38, 7, 12, 113, 78, 1, 19, 16, 36, 14, 116, 7, 13, 164, 105}})
            if (!compare(q, gemm, 23, random, rows, false, 32)) return 1;
        for (int n : {7, 33, 65}) if (!compare(q, gemm, 23, random, {n})) return 1;
#ifndef STRATA_SYCL_NO_ONEMKL
        const char* own_dense_gemm = std::getenv("STRATA_DENSE_XMX");
        if (!own_dense_gemm || own_dense_gemm[0] != '1') {
            for (int first : {129, 145, 161, 177, 193, 241, 257, 497}) {
                std::vector<int> counts;
                for (int n = first; n < first + 16; ++n) counts.push_back(n);
                const int parts = first <= 192 ? 1 : first <= 256 ? 4 : 2;
                if (!compare(q, gemm, 23, random, counts, false, 0, 0, 0, parts)) return 1;
            }
            const std::vector<int> mixed_rows{65, 257, 80, 275, 95, 288, 113, 343, 127, 412, 128, 491, 510, 512};
            if (!compare(q, gemm, 23, random, mixed_rows, false, 0, 0, 0, 2)) return 1;
        }
#endif
    } else if constexpr (strata::core::kCompiledGeometry.n_embd == 2560 && strata::core::kCompiledGeometry.n_ff == 640) {
        for (int type : {16, 22, 29}) if (!compare(q, gemm, type, random, {1, 7, 16, 32})) return 1;
    } else return 77;
    return 0;
}
