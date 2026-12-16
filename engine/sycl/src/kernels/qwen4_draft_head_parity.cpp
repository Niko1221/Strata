// The draft shortlist is approximate. Check every finalist against the full
// Q6_K projection and compare the selected list with a host sort. The last
// input is all zero, so ties must follow the original vocabulary order.
#include "../qwen4_bmg.hpp"
#include "qwen4_draft_head.hpp"
#include "strata/kernels/native_mmvq.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <numeric>
#include <random>
#include <vector>

namespace k = strata::kernels;
namespace dh = k::qwen4_draft_head;

static_assert(!dh::supported(32767) && !dh::supported(131073));
static_assert(!dh::fits(SIZE_MAX, -1) && !dh::fits(SIZE_MAX, INT64_MAX));
static_assert(dh::bytes(98337) == 65777152);
static_assert(!dh::fits(dh::bytes(98337) + (512u << 20) - 1, 98337));
static_assert(dh::fits(dh::bytes(98337) + (512u << 20), 98337));

int main() {
#if !defined(STRATA_XMX_SG16)
    return 77;  // The draft screening kernels are only built in Xe2 AOT builds.
#else
    auto& q = dpct::get_in_order_queue();
    if (!strata::qwen4_bmg::verify(q.get_device()) || !k::native_q6_k_planar_enabled()) return 77;
    strata::qwen4_bmg::resident_serving.store(true, std::memory_order_relaxed);
    constexpr int n = 32769, d = dh::width, m = dh::rows, cap = dh::finalists, top = dh::top;
    auto release = [&](void* p) { sycl::free(p, q); };
    auto take = [&](size_t size) {
        std::unique_ptr<uint8_t, decltype(release)> p(sycl::aligned_alloc_device<uint8_t>(128, size, q), release);
        if (!p) throw std::bad_alloc();
        return p;
    };

    std::mt19937 rng(17173);
    const size_t stride = k::native_mmvq_weight_bytes(14, d, 1);
    std::vector<uint8_t> raw(stride * n);
    for (auto& v : raw) v = uint8_t(rng());
    // Preserve both scale signs. Put a strong, positive row alone in the
    // final partial tile and an exactly tied copy across a partition boundary.
    for (size_t i = 209; i < raw.size(); i += 210) raw[i] = 0x20 | (raw[i] & 0x83);
    for (int row : {17, n - 1}) {
        for (size_t i = 0; i < stride; i += 210) {
            auto* bytes = raw.data() + row * stride + i;
            std::memset(bytes, 0xff, 192);
            std::memset(bytes + 192, 1, 16);
            bytes[208] = 0;
            bytes[209] = 0x38;
        }
    }
    auto weights = take(raw.size()), space = take(dh::bytes(n) + 128);
    q.memcpy(weights.get(), raw.data(), raw.size()).wait_and_throw();
    if (dh::prepare(q, weights.get(), n, space.get())) return 1;
    auto free_head = [&](void* p) { k::native_q6_k_unpack(p); release(p); };
    std::unique_ptr<void, decltype(free_head)> w(k::native_q6_k_planar_adopt(weights.release(), d, n, "draft test"), free_head);
    if (!k::native_q6_k_is_planar(w.get()) || dh::prepare(q, w.get(), n, space.get() + 1) ||
        dh::prepare(q, w.get(), n - 1, space.get()) || !dh::prepare(q, w.get(), n, space.get())) return 1;
    q.memset(space.get() + dh::bytes(n), 0xa5, 128);

    std::vector<float> x(m * d), full(m * n), values(m * cap), actual(m * top);
    std::vector<int32_t> map(n), shortlist(m * cap), ids(m * top);
    for (auto& v : x) v = float(int(rng() % 4097) - 2048) * 0x1p-10f;
    std::fill_n(x.begin(), d, 1.f);
    std::fill_n(x.end() - d, d, 0.f);
    std::iota(map.rbegin(), map.rend(), 53);
    auto input = take(m * d * 4), xq = take(k::native_q8_1_bytes(d, m)), logits = take(m * n * 4);
    auto indices = take(n * 4), shared = take(m * cap * 8), scores = take(m * top * 4), choices = take(m * top * 4);
    q.memcpy(indices.get(), map.data(), n * 4);
    q.memcpy(input.get(), x.data(), m * d * 4);
    k::native_quantize_q8_1(reinterpret_cast<float*>(input.get()), xq.get(), d, m, &q);
    k::native_mmvq(14, w.get(), xq.get(), reinterpret_cast<float*>(logits.get()), d, n, m, &q);
    if (!dh::project(q, w.get(), n, space.get(), xq.get(), reinterpret_cast<int32_t*>(indices.get()),
                     reinterpret_cast<uint32_t*>(shared.get()), reinterpret_cast<float*>(scores.get()),
                     reinterpret_cast<int32_t*>(choices.get()))) return 1;
    uint8_t guard[128];
    q.memcpy(full.data(), logits.get(), m * n * 4);
    q.memcpy(shortlist.data(), shared.get(), m * cap * 4);
    q.memcpy(values.data(), shared.get() + m * cap * 4, m * cap * 4);
    q.memcpy(actual.data(), scores.get(), m * top * 4);
    q.memcpy(ids.data(), choices.get(), m * top * 4);
    q.memcpy(guard, space.get() + dh::bytes(n), sizeof guard).wait_and_throw();
    for (auto c : guard) if (c != 0xa5) return 1;

    for (int row = 0; row < m; ++row) {
        const auto* ref = full.data() + row * n;
        std::vector<bool> seen(n);
        auto* words = shortlist.data() + row * cap;
        for (int j = 0; j < cap; ++j) {
            const int i = words[j];
            if (i < 0 || i >= n || seen[i] || !std::isfinite(ref[i]) || values[row * cap + j] != ref[i]) return 1;
            seen[i] = true;
        }
        std::partial_sort(words, words + top, words + cap, [&](int i, int j) {
            return ref[i] == ref[j] ? i < j : ref[i] > ref[j];
        });
        for (int j = 0; j < top; ++j) {
            const int i = words[j];
            if (ids[row * top + j] != map[i] || actual[row * top + j] != ref[i]) return 1;
            if (row == m - 1 && i != j) return 1;
        }
        if (row == 0 && (words[0] != 17 || words[1] != n - 1)) return 1;
    }
    std::printf("Qwen4 draft screening: %d finalists and %d top scores, tail tile and ties passed\n", m * cap, m * top);
    return 0;
#endif
}
