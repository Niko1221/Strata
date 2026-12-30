// Compare the shared+routed final projection with the separate production kernels.
// Repeated experts across tokens create different grouped and top-eight orders.
#include "../qwen4_bmg.hpp"
#include "qwen4_moe_down.hpp"
#ifdef STRATA_Q4_LITE
#include "strata/kernels/iq4_lut.hpp"
#endif
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/native_moe.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <vector>

namespace k = strata::kernels;

int main() {
    auto& q = dpct::get_in_order_queue();
    const auto l = k::native_expert_layout(23, 12, 2048, 512);
    if (!strata::qwen4_bmg::verify(q.get_device())) return 77;
    strata::qwen4_bmg::resident_serving.store(true, std::memory_order_relaxed);
    if (!k::qwen4_merge_down_supported(l, &q)) return 1;
#ifdef STRATA_Q4_LITE
    constexpr int width = 2048, inner = 512, top = 8, max_t = 8, pool = max_t * top;
#else
    constexpr int width = 2048, inner = 512, top = 8, max_t = 8, pool = 13;
#endif
    constexpr int entries = top * max_t;
    std::vector<void*> usm;
    auto take = [&]<class E>(size_t count) {
        E* p = sycl::malloc_shared<E>(count, q);
        if (!p) throw std::bad_alloc();
        usm.push_back(p);
        return p;
    };
#ifdef STRATA_Q4_LITE
    // Exhaust all adjacent byte pairs. Complement the upper half so
    // carries between the two halves of the same word are visible.
    constexpr size_t patterns = 1u << 16;
    auto* decoded = take.operator()<sycl::int2>(5 * patterns);
    q.parallel_for(sycl::range<1>(patterns), [=](sycl::id<1> item) {
        const uint32_t i = item[0];
        decoded[i] = k::iq4_decode::unpack_pair((i << 16) | (i ^ 0xffffu));
        sycl::int2 plane[4];
        k::iq4_decode::unpack_four(plane, (i << 16) | i, ~i, i ^ 0xa5a5f00fu, i * 0x10001u ^ 0x3c3c9696u);
        for (int j = 0; j < 4; ++j) decoded[(j + 1) * patterns + i] = plane[j];
    }).wait_and_throw();
    for (uint32_t i = 0; i < patterns; ++i) {
        const uint32_t src[] = {(i << 16) | i, ~i, i ^ 0xa5a5f00fu, i * 0x10001u ^ 0x3c3c9696u};
        for (int j = 0; j < 4; ++j) {
            const auto pair = decoded[(j + 1) * patterns + i];
            if (uint32_t(pair.x()) != k::iq4_decode::scalar(src[j]) ||
                uint32_t(pair.y()) != k::iq4_decode::scalar(src[j] >> 4)) {
                std::fprintf(stderr, "four-word IQ4 decode mismatch at %08x, word %d\n", i, j);
                return 1;
            }
        }
        const uint32_t word = (i << 16) | (i ^ 0xffffu);
        if (uint32_t(decoded[i].x()) != k::iq4_decode::scalar(word) ||
            uint32_t(decoded[i].y()) != k::iq4_decode::scalar(word >> 4)) {
            std::fprintf(stderr, "paired IQ4 decode mismatch at %08x\n", word);
            return 1;
        }
    }
#endif
    auto* memory = take.operator()<uint8_t>(pool * l.bytes);
    auto* weights = take.operator()<float>(entries);
    auto* input = take.operator()<float>(width * max_t);
    auto* xq = take.operator()<uint8_t>(k::native_q8_1_bytes(width, max_t));
    auto* h = take.operator()<float>(inner * max_t);
    auto* hq = take.operator()<uint8_t>(k::native_q8_1_bytes(inner, max_t));
    const size_t bytes = k::native_mmvq_weight_bytes(8, inner, width);
    auto* raw = take.operator()<uint8_t>(bytes);
    auto* packed = take.operator()<int8_t>(bytes);
    auto* scalar = take.operator()<float>(max_t);
    auto* shared = take.operator()<float>(max_t * width);
#ifdef STRATA_Q4_LITE
    auto* parts = take.operator()<float>(entries * width + 1);
    auto* ids = take.operator()<int32_t>(entries);
    auto* slots = take.operator()<int32_t>(pool);
    std::iota(slots, slots + pool, 0);
#else
    auto* parts = take.operator()<float>(entries * width);
#endif
    auto* reference = take.operator()<float>(max_t * width);
#ifdef STRATA_Q4_LITE
    auto* actual = take.operator()<float>(max_t * width + 2);
#else
    auto* actual = take.operator()<float>(max_t * width);
#endif
    auto* scratch = take.operator()<uint8_t>(k::native_expert_scratch_bytes(entries, inner));
    auto* pointers = take.operator()<unsigned long long>(pool);
    auto* starts = take.operator()<int32_t>(pool + 1);
    auto* counts = take.operator()<int32_t>(3);
    auto* dst = take.operator()<int32_t>(entries);
    auto* tokens = take.operator()<int32_t>(entries);

    // IQ4_XS: its block starts with one FP16 scale. Q4_K starts with two.
    const uint16_t qscale = 0x1800;
    for (size_t i = 0; i < pool * l.bytes; ++i) memory[i] = uint8_t(29 * i + (i >> 7));
    for (int e = 0; e < pool; ++e) {
        auto* blob = memory + size_t(e) * l.bytes;
        for (size_t off = 0; off < l.down_off; off += 136) std::memcpy(blob + off, &qscale, 2);
        for (size_t off = l.down_off; off < l.bytes; off += 144) {
            std::memcpy(blob + off, &qscale, 2);
            std::memcpy(blob + off + 2, &qscale, 2);
        }
    }
    for (size_t i = 0; i < bytes; ++i) raw[i] = uint8_t(i * 37 + i / 11);
    for (size_t b = 0; b < bytes / 34; ++b) {
        std::memcpy(raw + b * 34, &qscale, 2);
        std::memcpy(packed + b * 32, raw + b * 34 + 2, 32);
        std::memcpy(packed + inner * width + b * 2, &qscale, 2);
    }
    for (int i = 0; i < max_t * width; ++i) input[i] = float((i * 23) % 59 - 29) / 32.f;
    for (int i = 0; i < max_t * inner; ++i) h[i] = float((i * 19) % 79 - 39) / 64.f;
    for (int i = 0; i < entries; ++i) weights[i] = float(1 + i % top) / 36.f;
    for (int t = 0; t < max_t; ++t) scalar[t] = float(t - 4) / 4.f;
    k::native_quantize_q8_1(input, xq, width, max_t, &q);
    k::native_quantize_q8_1(h, hq, inner, max_t, &q);
    bool equal = true;
#ifdef STRATA_Q4_LITE
    // Include both repeated experts and plans that require a second pass over distinct groups.
    for (int test = 1; test <= max_t * 2; ++test) {
        const int n = (test - 1) % max_t + 1;
#else
    for (int n = 1; n <= max_t; ++n) {
#endif
        std::array<std::vector<int>, pool> groups;
        std::vector<int> order;
        for (int j = 0; j < n * top; ++j) {
#ifdef STRATA_Q4_LITE
            const int e = test <= max_t ? (5 * (j % top) + 3 * (j / top)) % 13 : j;
            ids[j] = e;
#else
            const int e = (5 * (j % top) + 3 * (j / top)) % pool;
#endif
            if (groups[e].empty()) order.push_back(e);
            groups[e].push_back(j);
        }
        int at = 0;
        for (size_t g = 0; g < order.size(); ++g) {
            starts[g] = at;
            pointers[g] = (uintptr_t) (memory + size_t(order[g]) * l.bytes);
            for (int j : groups[order[g]]) {
                dst[at] = j;
                tokens[at++] = j / top;
            }
        }
        starts[order.size()] = at;
        counts[0] = int(order.size()); counts[1] = n * top; counts[2] = 0;
        k::native_expert_grouped(l, pointers, starts, counts, dst, tokens, n * top, n * top, xq, scratch, parts, &q);
        k::native_q8_0_mmvq(raw, hq, shared, inner, width, n, &q);
        q.parallel_for(sycl::range<1>(n * width), [=](sycl::id<1> i) {
            shared[i] *= 1.f / (1.f + sycl::native::exp(-scalar[i[0] / width]));
        });
        k::native_moe_combine_multi(parts, weights, shared, reference, width, top, n, &q);
#ifdef STRATA_Q4_LITE
        for (int mode = 0; mode < 5; ++mode) {
#else
        {
#endif
            auto sh = k::Qwen4SharedDown{packed, packed + inner * width, hq, scalar};
#ifdef STRATA_Q4_LITE
            if (mode == 2) {
                sh.next_norm = reinterpret_cast<const float*>(packed);
                sh.next_inject = scalar;
            }
            if (mode) {
                sh.direct_cache = memory;
                sh.expert_ids = ids;
                sh.resident_slots = slots;
                sh.blob_stride = l.bytes;
                if (mode >= 2) sh.partials = parts + (mode == 4);
            }
            // Misalign the output and the scratch separately to exercise both alignment checks.
            auto* result = actual + (mode == 3);
            q.memset(actual, 0xff, (size_t(n) * width + 2) * sizeof(float));
#endif
            k::qwen4_grouped_merge_down(l, pointers, starts, counts, dst,
#ifdef STRATA_Q4_LITE
                                       tokens, n, xq, scratch, sh, weights, result, &q);
#else
                                       tokens, n, xq, scratch, sh, weights, actual, &q);
#endif
            q.wait_and_throw();
#ifdef STRATA_Q4_LITE
            if (!std::isnan(result[n * width]) || (mode == 3 && !std::isnan(actual[0]))) {
                std::fprintf(stderr, "Merged MoE down wrote outside the output (rows=%d, mode=%d)\n", n, mode);
                equal = false;
            }
#endif
            for (int i = 0; i < n * width; ++i) {
#ifdef STRATA_Q4_LITE
                if (!std::isfinite(result[i]) || std::memcmp(result + i, reference + i, 4)) {
                    std::fprintf(stderr, "Merged MoE down: rows=%d mode=%d at=%d expected=%a got=%a\n", n, mode, i,
                                 double(reference[i]), double(result[i]));
#else
                if (!std::isfinite(actual[i]) || std::memcmp(actual + i, reference + i, 4)) {
                    std::fprintf(stderr, "Merged MoE down: rows=%d at=%d expected=%a got=%a\n", n, i,
                                 double(reference[i]), double(actual[i]));
#endif
                    equal = false;
                    break;
                }
            }
        }
    }
    for (void* p : usm) sycl::free(p, q);
    std::fprintf(stderr, "qwen4_moe_down_parity: %s (1–8 rows, shared and routed projections)\n", equal ? "PASS" : "FAIL");
    return equal ? 0 : 1;
}
