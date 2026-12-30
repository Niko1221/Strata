// Compare the filtered greedy head against every planar Q6_K score.
// Duplicate the vocabulary in two halves to force distant ties. Include a
// zero input for which every vocabulary entry must survive the filter.
#include "../qwen4_bmg.hpp"
#include "qwen4_greedy_head.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/verify_kernels.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <random>
#include <vector>

namespace k = strata::kernels;
namespace gh = k::qwen4_greedy;

static_assert(!gh::fits(gh::bytes - 1, 0));
static_assert(!gh::fits(gh::bytes + (512u << 20) - 1, 0));
static_assert(gh::fits(gh::bytes + (512u << 20), 0));
static_assert(!gh::fits(gh::bytes + (768u << 20), 1024u << 20));
static_assert(gh::fits(gh::bytes + (1024u << 20), 1024u << 20));
static_assert(!gh::fits(gh::bytes, size_t(-1)));

int main() {
    auto& q = dpct::get_in_order_queue();
    if (!strata::qwen4_bmg::verify(q.get_device()) || !k::native_q6_k_planar_enabled()) return 77;
    strata::qwen4_bmg::resident_serving.store(true, std::memory_order_relaxed);
    constexpr int width = 2048, vocab = gh::vocab, columns = 8;
    const size_t stride = k::native_mmvq_weight_bytes(14, width, 1);
    const size_t qbytes = k::native_q8_1_bytes(width, 1);
    auto release = [&](void* p) { sycl::free(p, q); };
    using Device = std::unique_ptr<uint8_t, decltype(release)>;
    auto take = [&](size_t n) {
        Device p(sycl::aligned_alloc_device<uint8_t>(128, n, q), release);
        if (!p) throw std::bad_alloc();
        return p;
    };

    auto raw = take(stride * vocab);
    std::mt19937 random(72187);
    constexpr int tile = 2048;
    std::vector<uint8_t> image(stride * tile);
    for (int base = 0; base < vocab / 2; base += tile) {
        const size_t count = size_t(std::min(tile, vocab / 2 - base)) * stride;
        for (size_t j = 0; j < count; ++j) image[j] = uint8_t(random());
        // Exercise both signs of the super-block scale, keeping it finite.
        for (size_t j = 209; j < count; j += 210) image[j] = uint8_t(0x20u | (image[j] & 0x83u));
        q.memcpy(raw.get() + base * stride, image.data(), count);
        q.memcpy(raw.get() + (base + vocab / 2) * stride, image.data(), count).wait_and_throw();
    }
    auto scratch = take(gh::bytes);
    float peak = 0.f;
    if (gh::prepare(raw.get(), scratch.get(), peak, q)) return 1;
    auto drop_head = [&](void* w) { k::native_q6_k_unpack(w); release(w); };
    std::unique_ptr<void, decltype(drop_head)> head(
        k::native_q6_k_planar_adopt(raw.release(), width, vocab, "greedy test head"), drop_head);
    if (!k::native_q6_k_is_planar(head.get()) ||
        gh::prepare(head.get(), scratch.get() + 1, peak, q) ||
        !gh::prepare(head.get(), scratch.get(), peak, q)) return 1;

    std::vector<float> input(columns * width), reference(vocab * columns), filtered(reference.size() + 32);
    for (auto& value : input) value = float(int(random() % 8193) - 4096) * 0x1p-11f;
    std::fill(input.end() - width, input.end(), 0.f);
    auto act = take(input.size() * sizeof(float)), quant = take(qbytes * columns);
    auto scores = take(filtered.size() * sizeof(float));
    auto* out = reinterpret_cast<float*>(scores.get());
    q.memcpy(act.get(), input.data(), input.size() * sizeof(float));
    k::native_quantize_q8_1(reinterpret_cast<float*>(act.get()), quant.get(), width, columns, &q);
    if (gh::select(head.get(), scratch.get(), peak, 0, quant.get(), out, q) ||
        gh::select(head.get(), scratch.get(), peak, 9, quant.get(), out, q)) return 1;

    auto picks = take(columns * sizeof(int32_t));
    const auto arg_bytes = k::argmax_rows_scratch_bytes(columns);
    auto parts = take(arg_bytes);
    q.memset(parts.get(), 0, arg_bytes);
    std::vector<int32_t> ids(columns);
    size_t kept = 0, ties = 0, total = 0;
    for (int n = 1; n <= columns; ++n) {
        const size_t count = size_t(n) * vocab;
        k::native_q6_k_mmvq(head.get(), quant.get(), out, width, vocab, n, &q);
        q.memcpy(reference.data(), out, count * sizeof(float));
        q.fill(out, 17.f, count + 32);
        if (!gh::select(head.get(), scratch.get(), peak, n, quant.get(), out, q)) return 1;
        k::argmax_rows(out, n, vocab, parts.get(), reinterpret_cast<int32_t*>(picks.get()), &q);
        q.memcpy(ids.data(), picks.get(), n * sizeof(int32_t));
        q.memcpy(filtered.data(), out, (count + 32) * sizeof(float)).wait_and_throw();
        if (!std::all_of(filtered.begin() + count, filtered.begin() + count + 32, [](float x) { return x == 17.f; }))
            return 1;
        for (int t = 0; t < n; ++t) {
            const float* ref = reference.data() + size_t(t) * vocab;
            const float* got = filtered.data() + size_t(t) * vocab;
            const float* best = std::max_element(ref, ref + vocab);
            if (ids[t] != best - ref) return 1;
            const float maximum = *best;
            int winners = 0;
            for (int i = 0; i < vocab; ++i) {
                const bool live = got[i] != -std::numeric_limits<float>::infinity();
                if (!std::isfinite(ref[i]) || (ref[i] == maximum && !live) ||
                    (live && std::memcmp(got + i, ref + i, sizeof(float)))) {
                    std::fprintf(stderr, "Q6 score mismatch at width %d, row %d, token %d\n", n, t, i);
                    return 1;
                }
                winners += ref[i] == maximum;
                kept += live;
            }
            if (winners < 2 || (t == columns - 1 && winners != vocab)) return 1;
            ties += winners;
        }

        // Reconstruct after the original activation buffer has been reused.
        q.memset(quant.get(), 0, n * qbytes);
        k::native_q6_k_mmvq(head.get(), scratch.get() + gh::saved_offset, out, width, vocab, n, &q);
        q.memcpy(filtered.data(), out, count * sizeof(float)).wait_and_throw();
        if (std::memcmp(filtered.data(), reference.data(), count * sizeof(float))) return 1;
        k::native_quantize_q8_1(reinterpret_cast<float*>(act.get()), quant.get(), width, columns, &q);
        total += count;
    }
    q.wait_and_throw();
    std::fprintf(stderr, "qwen4_greedy_head_parity: kept %zu of %zu scores, all %zu tied maxima\n", kept, total, ties);
    return kept < total ? 0 : 1;
}
