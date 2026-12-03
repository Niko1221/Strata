// src/ling32/sycl/ling32_sy.hpp - how a Ling-3.2-Air kernel is written for SYCL (Intel Arc / Battlemage), and the shared device primitives.
//
// The CUDA kernels of ling32_kernels.cu / ling32_layers.cu / ling32_moe_tc.cu / ling32_spec.cu are written for a 32-thread warp.  The SYCL versions keep that structure so the
// arithmetic (and so the results) stay the same: a "warp" is a sub-group of 32 (reqd_sub_group_size(32), supported by Alchemist and Battlemage), a "block" is a work-group, the
// dynamic shared memory of a launch is one local accessor.  A kernel is a lambda; this header gives it CUDA-like names.
//
//   __global__ void k(args) { ... threadIdx.x ... blockIdx.x ... __shared__ ... __syncthreads() ... __shfl_xor_sync(m, v, x) ... }
//   becomes
//   sy::launch(stream, grid, block, smem_bytes, [=](sy::Blk b, char* smem) { ... b.tid() ... b.bid() ... carve smem ... b.sync() ... b.shfl_xor(v, x) ... });
//
// Rules for kernel authors (every owner of a sycl/ling32_sy_k_*.cpp file):
//   * NO double precision anywhere in a kernel (Alchemist has no fp64 units; the engine's double RoPE angles are computed on the host into a float table or in float pairs, see the launcher).
//   * no 8-wide sub-groups (IGC ICE on bmg_g31); only 32 (default here) or 16.
//   * same summation order as the CUDA kernel unless you also change the CPU reference: the fixture golden tests compare bit-for-bit where the CUDA kernels do.
//   * `launch` takes the cudaStream_t that the launcher received (strata::sy::queue_of); never wait() inside a launcher, the engine synchronises.
//   * every launcher has the signature of its declaration in ling32_kernels.hpp / ling32_spec.hpp; delete its stub from ling32_sy_todo.cpp when you add the definition.
#pragma once

#include "../ling32_kernels.hpp"

#include <sycl/sycl.hpp>

#include <cstdint>
#ifdef STRATA_SY_PROFILE
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <mutex>
#include <string>
#include <utility>
#include <vector>
#endif

namespace strata::ling32::gpu::sy {

constexpr int kSg = 32;                       // warp width
#define L32_SG32 [[sycl::reqd_sub_group_size(32)]]

// CUDA-like view of the work-item inside a launch
struct Blk {
    sycl::nd_item<1> it;
    int tid() const { return static_cast<int>(it.get_local_id(0)); }          // threadIdx.x
    int bid() const { return static_cast<int>(it.get_group(0)); }             // blockIdx.x (flat; a 2-D grid is decoded by the kernel: bx = bid % gx, by = bid / gx)
    int bdim() const { return static_cast<int>(it.get_local_range(0)); }      // blockDim.x
    int nblk() const { return static_cast<int>(it.get_group_range(0)); }      // gridDim.x
    int lane() const { return static_cast<int>(it.get_sub_group().get_local_linear_id()); }
    int warp() const { return tid() / kSg; }
    void sync() const { sycl::group_barrier(it.get_group()); }                // __syncthreads()
    void warp_sync() const { sycl::group_barrier(it.get_sub_group()); }       // __syncwarp()
    // warp shuffles (all 32 lanes participate, as with the full 0xFFFFFFFF mask)
    template <class T> T shfl_xor(T v, int m) const { return sycl::permute_group_by_xor(it.get_sub_group(), v, static_cast<unsigned>(m)); }
    template <class T> T shfl(T v, int src) const { return sycl::select_from_group(it.get_sub_group(), v, static_cast<unsigned>(src)); }
    template <class T> T shfl_down(T v, int d) const { return sycl::shift_group_left(it.get_sub_group(), v, static_cast<unsigned>(d)); }
    template <class T> T shfl_up(T v, int d) const { return sycl::shift_group_right(it.get_sub_group(), v, static_cast<unsigned>(d)); }
    // __reduce_*: lane-order independent only for max/min; for sums use a shfl_xor butterfly to keep the CUDA order
    float warp_max(float v) const { return sycl::reduce_over_group(it.get_sub_group(), v, sycl::maximum<float>()); }
    unsigned ballot(bool p) const {
        auto sg = it.get_sub_group();
        return static_cast<unsigned>(sycl::reduce_over_group(sg, p ? (1u << sg.get_local_linear_id()) : 0u, sycl::bit_or<unsigned>()));
    }
};

// Launches `f(Blk, char* smem)` on `grid` blocks of `block` threads (block % 32 == 0) with `smem` bytes of shared memory (dynamic, 16-byte aligned by the accessor).
#ifdef STRATA_SY_PROFILE
// per-kernel profile (profiling build only): every launch records its sycl::event under "caller:line"; the totals are printed at exit (STRATA_SY_PROF_TOP lines, default 40)
struct ProfLog {
    std::mutex m;
    std::vector<std::pair<std::string, sycl::event>> ev;
    std::vector<int> gridsum;
    ~ProfLog() {}
};
inline ProfLog& prof_log() { static ProfLog* p = new ProfLog(); return *p; }
inline void prof_dump() {
    ProfLog& L = prof_log();
    std::map<std::string, std::pair<double, long>> agg;
    double total = 0;
    for (auto& e : L.ev) {
        try {
            e.second.wait();
            const double ns = static_cast<double>(e.second.get_profiling_info<sycl::info::event_profiling::command_end>() - e.second.get_profiling_info<sycl::info::event_profiling::command_start>());
            auto& a = agg[e.first]; a.first += ns; a.second += 1; total += ns;
        } catch (...) {}
    }
    std::vector<std::pair<std::string, std::pair<double, long>>> v(agg.begin(), agg.end());
    std::sort(v.begin(), v.end(), [](auto& a, auto& b) { return a.second.first > b.second.first; });
    const char* t = std::getenv("STRATA_SY_PROF_TOP");
    const size_t top = t ? static_cast<size_t>(std::atoi(t)) : 40;
    std::printf("SYPROF kernel time total %.1f ms over %zu launches\n", total / 1e6, L.ev.size());
    for (size_t i = 0; i < v.size() && i < top; ++i)
        std::printf("SYPROF %8.1f ms %5.1f %% %7ld launches %9.1f us each  %s\n", v[i].second.first / 1e6, 100.0 * v[i].second.first / (total > 0 ? total : 1), v[i].second.second, v[i].second.first / 1e3 / static_cast<double>(v[i].second.second), v[i].first.c_str());
    std::fflush(stdout);
}
inline void prof_record(const char* fn, int line, sycl::event e) {
    ProfLog& L = prof_log();
    std::lock_guard<std::mutex> g(L.m);
    static bool reg = (std::atexit(prof_dump), true);
    (void)reg;
    L.ev.emplace_back(std::string(fn) + ":" + std::to_string(line), e);
}
#endif

template <class F>
#ifdef STRATA_SY_PROFILE
inline void launch(cudaStream_t s, int grid, int block, size_t smem, F f, const char* pfn = __builtin_FUNCTION(), int pline = __builtin_LINE()) {
#else
inline void launch(cudaStream_t s, int grid, int block, size_t smem, F f) {
#endif
    auto& q = strata::sy::queue_of(s);
#ifdef STRATA_SY_PROFILE
    prof_record(pfn, pline, q.submit([&](sycl::handler& h) {
#else
    q.submit([&](sycl::handler& h) {
#endif
        sycl::local_accessor<char, 1> lm(sycl::range<1>(smem ? smem : 1), h);
        h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(grid) * block, static_cast<size_t>(block)), [=](sycl::nd_item<1> it) L32_SG32 {
            f(Blk{it}, lm.get_multi_ptr<sycl::access::decorated::no>().get());
        });
#ifdef STRATA_SY_PROFILE
    }));
#else
    });
#endif
}

// ---------------------------------------------------------------------------------------------------- shared device primitives (ports of ling32_dev.cuh; helper owners extend, never fork)
constexpr float kNorm128 = 0.08838834764831845f;

// superblock bytes of a code id (2 and 3: the 2- and 3-bit codes of the MTP sidecar's experts)
constexpr int sk_sb_bytes(int code) { return code == 2 ? 70 : code == 3 ? 102 : code == 4 ? 134 : code == 5 ? 166 : code == 6 ? 198 : 262; }
template <int CODE> struct Sk {
    static constexpr int kBytes = sk_sb_bytes(CODE);
    static constexpr float kHalf = CODE == 2 ? 1.5f : CODE == 3 ? 3.5f : CODE == 4 ? 7.5f : CODE == 5 ? 15.5f : CODE == 6 ? 31.5f : 0.0f;
};

// u / 255.0f for u = 0..255 evaluated by the host compiler at compile time (exactly rounded): the device compiler does not guarantee a correctly rounded divide, and the S_K group scales
// are bit-exact against the CPU decode (sk_codecs.cpp: D * (u / 255.0f))
struct Div255Table {
    float v[256];
    constexpr Div255Table() : v() { for (int i = 0; i < 256; ++i) v[i] = static_cast<float>(i) / 255.0f; }
};
inline constexpr Div255Table kDiv255{};

// int8x4 dot product with accumulate (CUDA __dp4a)
inline int dp4a(int a, int b, int c) {
    const int8_t a0 = static_cast<int8_t>(a), a1 = static_cast<int8_t>(a >> 8), a2 = static_cast<int8_t>(a >> 16), a3 = static_cast<int8_t>(a >> 24);
    const int8_t b0 = static_cast<int8_t>(b), b1 = static_cast<int8_t>(b >> 8), b2 = static_cast<int8_t>(b >> 16), b3 = static_cast<int8_t>(b >> 24);
    return c + a0 * b0 + a1 * b1 + a2 * b2 + a3 * b3;   // the compiler maps this to DP4A on Xe
}

// fp16 <-> fp32 on the device (round to nearest even), bit patterns in and out
inline float h2f(uint16_t h) { return static_cast<float>(sycl::bit_cast<sycl::half>(h)); }
inline uint16_t f2h(float f) { return sycl::bit_cast<uint16_t>(static_cast<sycl::half>(f)); }

// 8 consecutive weights idx0..idx0+7 (idx0 % 8 == 0) of a superblock payload as two words of 4 q bytes (q unsigned for S4/5/6, int8 for S8) - ling32_dev.cuh load_w8
template <int CODE>
inline void load_w8(const uint8_t* pl, int idx0, uint32_t w[2]) {
    if (CODE == 8) {
        // the payload starts 6 bytes into a superblock of an even size: 2-byte aligned, so four 16-bit loads instead of eight byte loads (same little-endian words)
        const uint16_t* p = reinterpret_cast<const uint16_t*>(pl + idx0);
        w[0] = static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 16);
        w[1] = static_cast<uint32_t>(p[2]) | (static_cast<uint32_t>(p[3]) << 16);
        return;
    }
    if (CODE == 2 || CODE == 3) {
        const int nb2 = idx0 >> 2;
        const uint32_t c0 = pl[nb2], c1 = pl[nb2 + 1];
        uint32_t a = (c0 & 3u) | (((c0 >> 2) & 3u) << 8) | (((c0 >> 4) & 3u) << 16) | (((c0 >> 6) & 3u) << 24);
        uint32_t b = (c1 & 3u) | (((c1 >> 2) & 3u) << 8) | (((c1 >> 4) & 3u) << 16) | (((c1 >> 6) & 3u) << 24);
        if (CODE == 3) {
            const uint32_t hb = pl[64 + (idx0 >> 3)];
            a |= ((hb & 1u) << 2) | (((hb >> 1) & 1u) << 10) | (((hb >> 2) & 1u) << 18) | (((hb >> 3) & 1u) << 26);
            b |= (((hb >> 4) & 1u) << 2) | (((hb >> 5) & 1u) << 10) | (((hb >> 6) & 1u) << 18) | (((hb >> 7) & 1u) << 26);
        }
        w[0] = a;
        w[1] = b;
        return;
    }
    const int nb = idx0 >> 1;
    const uint16_t* pn = reinterpret_cast<const uint16_t*>(pl + nb);
    const uint32_t n01 = pn[0], n23 = pn[1];
    const uint32_t b0 = n01 & 0xFFu, b1 = n01 >> 8, b2 = n23 & 0xFFu, b3 = n23 >> 8;
    uint32_t a = (b0 & 0xFu) | ((b0 >> 4) << 8) | ((b1 & 0xFu) << 16) | ((b1 >> 4) << 24);
    uint32_t b = (b2 & 0xFu) | ((b2 >> 4) << 8) | ((b3 & 0xFu) << 16) | ((b3 >> 4) << 24);
    if (CODE == 5) {
        const uint32_t hb = pl[128 + (idx0 >> 3)];
        a |= ((hb & 1u) << 4) | (((hb >> 1) & 1u) << 12) | (((hb >> 2) & 1u) << 20) | (((hb >> 3) & 1u) << 28);
        b |= (((hb >> 4) & 1u) << 4) | (((hb >> 5) & 1u) << 12) | (((hb >> 6) & 1u) << 20) | (((hb >> 7) & 1u) << 28);
    } else if (CODE == 6) {
        const uint32_t h0 = pl[128 + (idx0 >> 2)], h1 = pl[128 + (idx0 >> 2) + 1];
        a |= ((h0 & 3u) << 4) | (((h0 >> 2) & 3u) << 12) | (((h0 >> 4) & 3u) << 20) | (((h0 >> 6) & 3u) << 28);
        b |= ((h1 & 3u) << 4) | (((h1 >> 2) & 3u) << 12) | (((h1 >> 4) & 3u) << 20) | (((h1 >> 6) & 3u) << 28);
    }
    w[0] = a;
    w[1] = b;
}

// FWHT-128 of one 128-element block held 4 per lane (lane l: elements 4l..4l+3): ling32_dev.cuh fwht128_warp, same order of operations
inline void fwht128_warp(const Blk& b, float v[4]) {
    const float a0 = v[0] + v[1], a1 = v[0] - v[1], a2 = v[2] + v[3], a3 = v[2] - v[3];
    v[0] = a0 + a2;
    v[1] = a1 + a3;
    v[2] = a0 - a2;
    v[3] = a1 - a3;
    const int lane = b.lane();
    for (int mask = 1; mask <= 16; mask <<= 1) {
        const bool upper = (lane & mask) != 0;
        for (int i = 0; i < 4; ++i) {
            const float p = b.shfl_xor(v[i], mask);
            v[i] = upper ? (p - v[i]) : (v[i] + p);
        }
    }
    for (int i = 0; i < 4; ++i) v[i] *= kNorm128;
}

// Q8_1 of one 128-wide block held 4 values per lane: writes the two 64-blocks dst2[0], dst2[1] (ling32_dev.cuh q8_store_warp)
inline void q8_store_warp(const Blk& b, const float v[4], Q8Blk* dst2) {
    const int lane = b.lane();
    float amax = sycl::fmax(sycl::fmax(sycl::fabs(v[0]), sycl::fabs(v[1])), sycl::fmax(sycl::fabs(v[2]), sycl::fabs(v[3])));
    for (int off = 8; off >= 1; off >>= 1) amax = sycl::fmax(amax, b.shfl_xor(amax, off));
    const float d = amax / 127.0f;
    const float inv = (d > 0.0f) ? (1.0f / d) : 0.0f;
    int q[4], qsum = 0;
    for (int i = 0; i < 4; ++i) {
        const float r = sycl::rint(v[i] * inv);   // round to nearest even == __float2int_rn
        q[i] = sycl::max(-127, sycl::min(127, static_cast<int>(r)));
        qsum += q[i];
    }
    for (int off = 8; off >= 1; off >>= 1) qsum += b.shfl_xor(qsum, off);
    Q8Blk& dst = dst2[lane >> 4];
    const uint32_t packed = (static_cast<uint32_t>(q[0]) & 0xFFu) | ((static_cast<uint32_t>(q[1]) & 0xFFu) << 8) | ((static_cast<uint32_t>(q[2]) & 0xFFu) << 16) | ((static_cast<uint32_t>(q[3]) & 0xFFu) << 24);
    *reinterpret_cast<uint32_t*>(dst.qs + (lane & 15) * 4) = packed;
    if ((lane & 15) == 0) {
        dst.d = d;
        dst.s = d * static_cast<float>(qsum);
    }
}

// A warp computes NT token dot products of one weight row (ling32_dev.cuh row_dot).  Lane = (group g of 64 weights, 8 weights): a superblock per step.  Q8: act = Q8Blk [N][K/64], else float [N][K].
template <int CODE, int NT, bool Q8>
inline void row_dot(const uint8_t* rowp, int nsb, const void* act, int K, int N, int t0, int lane, float acc[NT]) {
    const int g = lane >> 3, in_g = (lane & 7) * 8, idx0 = g * 64 + in_g;
    const Q8Blk* aq = static_cast<const Q8Blk*>(act);
    const float* af = static_cast<const float*>(act);
    for (int sb = 0; sb < nsb; ++sb) {
        const uint8_t* blk = rowp + static_cast<size_t>(sb) * Sk<CODE>::kBytes;
        const float D = h2f(static_cast<uint16_t>(blk[0] | (blk[1] << 8)));
        const float eff = D * kDiv255.v[blk[2 + g]];
        uint32_t w[2];
        load_w8<CODE>(blk + 6, idx0, w);
        for (int t = 0; t < NT; ++t) {
            if (t0 + t >= N) break;
            if (Q8) {
                const Q8Blk& xb = aq[static_cast<size_t>(t0 + t) * (K >> 6) + sb * 4 + g];
                int x0, x1;
                std::memcpy(&x0, xb.qs + in_g, 4);
                std::memcpy(&x1, xb.qs + in_g + 4, 4);
                int isum = dp4a(static_cast<int>(w[0]), x0, 0);
                isum = dp4a(static_cast<int>(w[1]), x1, isum);
                if (CODE == 8) acc[t] += eff * xb.d * static_cast<float>(isum);
                else acc[t] += eff * (xb.d * static_cast<float>(isum) - Sk<CODE>::kHalf * xb.s * 0.125f);
            } else {
                const float* xp = af + static_cast<size_t>(t0 + t) * K + sb * 256 + idx0;
                float s = 0.0f;
                for (int j = 0; j < 8; ++j) {
                    const uint32_t word = w[j >> 2];
                    const uint32_t byte = (word >> (8 * (j & 3))) & 0xFFu;
                    const float q = (CODE == 8) ? static_cast<float>(static_cast<int8_t>(byte)) : static_cast<float>(byte) - Sk<CODE>::kHalf;
                    s += q * xp[j];
                }
                acc[t] += eff * s;
            }
        }
    }
}

// sum over the 32 lanes in the butterfly order of the CUDA kernels (xor 16, 8, 4, 2, 1)
inline float warp_sum_xor(const Blk& b, float v) {
    for (int off = 16; off >= 1; off >>= 1) v += b.shfl_xor(v, off);
    return v;
}

}  // namespace strata::ling32::gpu::sy
