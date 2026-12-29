// Compare the two resident projections at the same DPAS shapes. Reuse a
// non-contiguous set of blobs so that row starts, tails and empty experts vary.
#include "strata/prefill/esimd_moe.hpp"
#include <sycl/sycl.hpp>
#include <dpct/dpct.hpp>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {
namespace i8 = strata::prefill::i8;
constexpr int dim = 2048, hidden = 512, experts = 256, top = 8;
constexpr int q2k = 10, q3k = 11, q4k = 12, iq4xs = 23, q2_0 = 42;

int type_block_vals(int t) { return t == q2_0 ? 64 : 256; }
int type_block_bytes(int t) {
    return t == q2k ? 84 : t == q3k ? 110 : t == q4k ? 144 : t == iq4xs ? 136 : 18;
}

struct Buffers {
    sycl::queue& queue;
    std::vector<void*> buffers;
    template <class T> T* allocate(size_t n) {
        auto* p = sycl::malloc_device<T>(n, queue);
        if (!p) throw std::bad_alloc();
        buffers.push_back(p);
        return p;
    }
    template <class T> T* copy(const std::vector<T>& values) {
        auto* p = allocate<T>(values.size());
        queue.memcpy(p, values.data(), values.size() * sizeof(T)).wait_and_throw();
        return p;
    }
    ~Buffers() {
        queue.wait();
        for (auto* p : buffers) sycl::free(p, queue);
    }
};

bool compare(sycl::queue& q, int tokens, int gate, int down) {
    const int rows = tokens * top;
    const int up = (dim / type_block_vals(gate)) * type_block_bytes(gate) * hidden;
    const int dn_bytes = (hidden / type_block_vals(down)) * type_block_bytes(down) * dim;
    const int stride = 2 * up + dn_bytes;
    Buffers mem{q, {}};
    std::minstd_rand random(193 + tokens * 3 + gate + down);
    constexpr int blobs = 7;
    std::vector<uint8_t> bytes(blobs * stride);
    for (auto& v : bytes) v = uint8_t(random());
    for (int b = 0; b < blobs; ++b) {
        for (int m = 0; m < 3; ++m) {
            const int t = (m == 2 ? down : gate);
            const int bb = type_block_bytes(t), bv = type_block_vals(t);
            const int nblks = (dim * hidden) / bv;
            auto* base = bytes.data() + b * stride + m * up;
            for (int i = 0; i < nblks; ++i) {
                auto* block = base + i * bb;
                const uint16_t d = sycl::bit_cast<uint16_t>(sycl::half((t == q4k || t == q2k ? 0.00008f : 0.00002f) * (1 + random() % 3)));
                if (t == q2k) { std::memcpy(block + 80, &d, 2); std::memcpy(block + 82, &d, 2); }
                else if (t == q3k) { std::memcpy(block + 108, &d, 2); }
                else if (t == q4k) { std::memcpy(block, &d, 2); std::memcpy(block + 2, &d, 2); }
                else { std::memcpy(block, &d, 2); }
            }
        }
    }
    const uint8_t* cache = mem.copy(bytes);
    std::vector<const uint8_t*> pointers(experts);
    std::vector<int32_t> offsets(experts + 1), ids;
    // Leave the last expert empty. Exercise 8-row tile and 64-row block boundaries.
    constexpr int prefix[] = {1, 0, 7, 8, 9, 0, 63, 64, 65};
    for (int e = 0; e < experts; ++e) {
        pointers[e] = cache + (e * 5 % blobs) * stride;
        const int left = rows - int(ids.size());
        const int n = e < int(std::size(prefix)) ? prefix[e] : e == experts - 1 ? 0 : left / (experts - 1 - e);
        for (int i = 0; i < n; ++i) ids.push_back(int(ids.size()) % tokens);
        offsets[e + 1] = int(ids.size());
    }
    if (ids.size() != size_t(rows)) return false;
    auto** weights = mem.copy(pointers);
    auto* starts = mem.copy(offsets);
    auto* sorted = mem.copy(ids);
    std::vector<float> input(tokens * dim);
    for (size_t i = 0; i < input.size(); ++i)
        input[i] = i < dim ? 0.f : (int(random() % 4096) - 2048) / 1024.f;
    float* x = mem.copy(input);
    float* gu = mem.allocate<float>(rows * 2 * hidden);
    float* output = mem.allocate<float>(rows * dim + 2 * 16);
    std::vector<float> expected(rows * dim + 2 * 16), got(expected.size());
    auto run = [&](bool fuse, std::vector<float>& result) {
        q.fill(output, -12345.f, result.size());
        q.fill(gu, -23456.f, rows * 2 * hidden);
        if (!i8::device_project_all(gate, down, weights, starts, sorted, experts, tokens, rows,
                                    up, up * 2, dim, hidden, x, gu, output + 16, &q, fuse)) return false;
        float check;
        q.memcpy(&check, gu, sizeof(check));
        q.memcpy(result.data(), output, result.size() * sizeof(float)).wait_and_throw();
        // The fused path (IQ4_XS, Q4_K, Q2_0 at MT=8) must skip writing the FP32 gate/up scratch;
        // Q2_K and Q3_K intentionally stay on the 0-spill MT<=4 non-fused path.
        const bool expect_fused = fuse && rows / experts > 32 &&
            (gate == iq4xs || gate == q4k || gate == q2_0) &&
            (down == iq4xs || down == q4k || down == q2_0);
        return (check == -23456.f) == expect_fused;
    };
    if (!run(false, expected)) return false;
    // Invalidate the internal hidden workspace before testing the fused path.
    q.fill(x, 0.f, input.size());
    if (!run(false, got)) return false;
    q.memcpy(x, input.data(), input.size() * sizeof(float));
    if (!run(true, got)) return false;
    for (size_t i = 0; i < got.size(); ++i) {
        const bool guard = i < 16 || i >= got.size() - 16;
        if (!std::isfinite(got[i]) || (got[i] == -12345.f) != guard ||
            std::memcmp(&got[i], &expected[i], sizeof(float))) {
            std::fprintf(stderr, "tokens=%d types=%d/%d index=%zu expected=%g got=%g\n",
                         tokens, gate, down, i, expected[i], got[i]);
            return false;
        }
    }
    std::printf("tokens=%d types=%d/%d: %d FP32 results bitwise equal\n", tokens, gate, down, rows * dim);
    return true;
}
} // namespace

int main() {
    auto& q = dpct::get_in_order_queue();
    if (!i8::available(&q) || !i8::battlemage(&q)) {
        std::puts("SKIP: needs Battlemage INT8 DPAS");
        return 77;
    }
    if (!compare(q, 1024, iq4xs, iq4xs)) return 1;
    for (int gate : {iq4xs, q4k, q3k, q2k, q2_0})
        for (int down : {iq4xs, q4k, q3k, q2k, q2_0})
            if (!compare(q, 1056, gate, down) || !compare(q, 4095, gate, down)) return 1;
    return 0;
}
