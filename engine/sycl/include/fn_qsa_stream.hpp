#pragma once
#include <sycl/sycl.hpp>
#include <cstdint>
namespace strata::kernels::fn_qsa {
// The streaming selector covers the 128K prompt plus 512 decode cells.
inline constexpr int max_cells = 131584;
bool supported(const sycl::queue& q);
void scores(sycl::queue&, const float*, const float*, const float*, const int32_t*, int, int64_t, float*);
void select256(sycl::queue& q, const float* scores, const int32_t* steps, int rows, int stride,
               int cap, int32_t* out);
void select512(sycl::queue& q, const float* scores, const int32_t* steps, int rows, int stride,
               int cap, int32_t* out);

// Order finite scores, signed zeros and NaNs like qsa_block_topk_ref.
inline uint32_t rank_key(float value) {
    if (sycl::isnan(value)) return 0;
    const auto bits = sycl::bit_cast<uint32_t>(value + 0.f);
    return bits & 0x80000000u ? ~bits : bits | 0x80000000u;
}

// Up to 256 lanes own one histogram bin each. The last scan emits
// the selected blocks and the ties in their original cell order.
template<int Keys, int threads = 256>
inline void short_radix(sycl::nd_item<1> it, int* bins, const float* scores,
                        int cells, int full, int width, int32_t* out) {
    constexpr int subgroups = 8, R = 4;
    static_assert(threads == 256 || threads == 512);
    // Use the streaming selector's first digit for its register path too.
    // End bins are sentinels. If the cutoff is in either one, restart
    // with the full FP32 key, including signed values and NaNs.
    constexpr bool stream = threads == 512;
    constexpr int pitch = stream ? 257 : 256;
    constexpr int first_shift = stream ? 19 : 24;
    constexpr uint32_t base = (0xc0800000u >> 19) - 128u;
    const int t = it.get_local_linear_id();
    const auto group = it.get_group();
    const int blocks = (cells + R - 1) / R;
    const int per = (blocks + threads - 1) / threads, begin = t * per;
    auto weight = [&](int b) { return b < full ? R : b == full ? cells - full * R : 0; };
    uint32_t key[Keys];
#pragma unroll
    for (int j = 0; j < Keys; ++j)
        key[j] = j < per && begin + j < blocks ? rank_key(scores[begin + j]) : 0;
    uint32_t prefix = 0, mask = 0;
    int above = 0;
    for (int shift = first_shift;;) {
        const bool first = stream && shift == first_shift;
#pragma unroll
        for (int pos = t; pos < subgroups * 256; pos += threads)
            bins[(pos / 256) * pitch + pos % 256] = 0;
        it.barrier(sycl::access::fence_space::local_space);
#pragma unroll
        for (int j = 0; j < Keys; ++j) {
            if (j < per && (key[j] & mask) == prefix) {
                const int count = weight(begin + j);
                if (count) {
                    unsigned digit = (key[j] >> shift) & 255u;
                    if (first) {
                        const auto raw = key[j] >> first_shift;
                        if (raw <= base) continue;
                        digit = sycl::min(255u, raw - base);
                    }
                    const int bank = (stream ? t : t / 32) % subgroups;
                    sycl::atomic_ref<int, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                                     sycl::access::address_space::local_space>(bins[bank * pitch + digit]).fetch_add(count);
                }
            }
        }
        it.barrier(sycl::access::fence_space::local_space);
        const int digit = 255 - (t & 255);
        int count = 0;
        if (t < 256) {
#pragma unroll
            for (int w = 0; w < subgroups; ++w) count += bins[w * pitch + digit];
            if (first && digit == 0) count = width;
        }
        const int before = above + sycl::exclusive_scan_over_group(group, count, sycl::plus<int>());
        if (before < width && before + count >= width) {
            bins[subgroups * pitch] = digit;
            // A bin with at most R cells contains one block:
            // only the last block can be partial. Stop here if
            // it is unique, or the whole bin fits exactly.
            bins[subgroups * pitch + 1] = count <= R || before + count == width ? ~before : before;
        }
        it.barrier(sycl::access::fence_space::local_space);
        const auto winner = uint32_t(bins[subgroups * pitch]);
        const int next = bins[subgroups * pitch + 1];
        if (first && (winner == 0 || winner == 255)) {
            shift = 24;
            continue;
        }
        prefix |= (first ? winner + base : winner) << shift;
        mask = ~0u << shift;
        above = next;
        if (above < 0) {
            above = ~above;
            break;
        }
        if (!shift) break;
        shift = sycl::max(0, shift - 8);
    }
    int greater = 0, equal = 0;
#pragma unroll
    for (int j = 0; j < Keys; ++j) {
        const int count = j < per ? weight(begin + j) : 0;
        if ((key[j] & mask) > prefix) greater += count;
        if ((key[j] & mask) == prefix) equal += count;
    }
    // Neither counter can carry out of its half of the word.
    static_assert(Keys * threads * R < 65536);
    const unsigned both = (unsigned(equal) << 16) | unsigned(greater);
    const unsigned scan = sycl::exclusive_scan_over_group(group, both, sycl::plus<unsigned>());
    const int earlier = int(scan >> 16);
    int ties = sycl::clamp(width - above - earlier, 0, equal);
    int pos = int(scan & 65535) + sycl::min(earlier, width - above);
#pragma unroll
    for (int j = 0; j < Keys; ++j) {
        if (j >= per) break;
        const int b = begin + j, count = weight(b);
        int emit = 0;
        if ((key[j] & mask) > prefix) emit = count;
        else if ((key[j] & mask) == prefix) { emit = sycl::min(ties, count); ties -= emit; }
        for (int c = 0; c < emit; ++c) out[pos++] = b * R + c;
    }
}
} // namespace strata::kernels::fn_qsa
