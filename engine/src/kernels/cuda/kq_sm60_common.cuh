// Shared primitives for the sm_60/sm_61 K-quant XMAD & DP4A kernels (dense and routed expert).
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <atomic>
#include <cstdint>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <mutex>

namespace kqsm60 {

constexpr int THREADS = 256;

// Cached per-device SM info (sm_61 check + SM count) for host launch dispatch.
struct SmDeviceInfo {
    bool sm61 = false;
    int sm_count = 0;
};

inline SmDeviceInfo sm_device_info() {
    static SmDeviceInfo cache[64];
    static std::atomic<bool> ready[64] = {};
    static std::mutex mu;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        cudaGetLastError();
        return {};
    }
    if (!ready[dev].load(std::memory_order_acquire)) {
        std::lock_guard<std::mutex> lk(mu);
        if (!ready[dev].load(std::memory_order_relaxed)) {
            int maj = 0, mnr = 0, sms = 0;
            if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                cudaDeviceGetAttribute(&mnr, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess &&
                cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess) {
                cache[dev] = {maj == 6 && mnr == 1, sms};
            } else {
                cudaGetLastError();
            }
            ready[dev].store(true, std::memory_order_release);
        }
    }
    return cache[dev];
}

inline bool is_sm61_device() { return sm_device_info().sm61; }

// Opt-in gate (default OFF) for sm_61 K-quant DP4A decode GEMVs (Q4_K expert down, Q5_K/Q6_K dense).
inline bool kq_kquant_dp4a_on() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_KQ_KQUANT_DP4A");
        const bool yes = v && v[0] == '1' && v[1] == '\0';
        if (yes && is_sm61_device()) {
            std::fprintf(stderr, "strata kq kquant dp4a: sm_61 DP4A Q4_K expert down + Q5_K/Q6_K dense active (STRATA_KQ_KQUANT_DP4A=1)\n");
        }
        return yes;
    }();
    return on;
}

// Zero-padding XOR-swizzled uint4 slot index for 32-elem block lb and chunk i (0..3) [s16x2, 64 B/blk]:
// lanes 0..7 reading lb = 0..7 map to all 8 disjoint 4-bank groups {0,4,1,5,2,6,3,7} -> 0 bank conflicts!
__device__ __forceinline__ int b32_swz_u4(int lb, int i) {
    return lb * 4 + (i ^ ((lb >> 1) & 3));
}

// Zero-padding XOR-swizzled uint4 slot index for packed int8x4 32-elem block lb and chunk i (0..1) [32 B/blk]:
// lanes 0..7 reading lb = 0..7 map to all 8 disjoint 4-bank groups -> 0 bank conflicts!
__device__ __forceinline__ int b32_dp4a_swz_u4(int lb, int i) {
    return lb * 2 + (i ^ ((lb >> 2) & 1));
}

__device__ __forceinline__ int dp4a_s8(uint32_t a, uint32_t b, int c) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610
    return __dp4a(int(a), int(b), c);
#else
    const int8_t a0 = int8_t(a & 0xFFu), a1 = int8_t((a >> 8) & 0xFFu),
                 a2 = int8_t((a >> 16) & 0xFFu), a3 = int8_t(a >> 24);
    const int8_t b0 = int8_t(b & 0xFFu), b1 = int8_t((b >> 8) & 0xFFu),
                 b2 = int8_t((b >> 16) & 0xFFu), b3 = int8_t(b >> 24);
    return c + int(a0) * int(b0) + int(a1) * int(b1) + int(a2) * int(b2) + int(a3) * int(b3);
#endif
}

__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {
    uint32_t r;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(sel));
    return r;
}

__device__ __forceinline__ int xmad2(uint32_t a, uint32_t b, int c) {
    // Portable exact s16x2 dot product: c + a0*b0 + a1*b1. Same arithmetic as the
    // XMAD asm below (integer-exact, same lane order); nvcc lowers it to IMADs.
    return c + (int)(int16_t)(a & 0xFFFFu) * (int)(int16_t)(b & 0xFFFFu)
             + (int)(int16_t)(a >> 16) * (int)(int16_t)(b >> 16);
}

__device__ __forceinline__ int xmad4(uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3, uint4 xv, int c) {
    c = xmad2(w0, xv.x, c);
    c = xmad2(w1, xv.y, c);
    c = xmad2(w2, xv.z, c);
    c = xmad2(w3, xv.w, c);
    return c;
}

__device__ __forceinline__ uint32_t s8_even_to_s16x2(uint32_t v) { return prmt(v, 0u, 0xA280u); }
__device__ __forceinline__ uint32_t s8_odd_to_s16x2(uint32_t v)  { return prmt(v, 0u, 0xB391u); }

template<int T> struct Fmt;
template<> struct Fmt<14> { static constexpr int BYTES = 210; };   // Q6_K
template<> struct Fmt<13> { static constexpr int BYTES = 176; };   // Q5_K
template<> struct Fmt<12> { static constexpr int BYTES = 144; };   // Q4_K
template<> struct Fmt<23> { static constexpr int BYTES = 136; };   // IQ4_XS
template<> struct Fmt<20> { static constexpr int BYTES = 18;  };   // IQ4_NL

__device__ __forceinline__ void load32_a16(const uint8_t* p, uint32_t (&w)[8]) {
    const uint4 a = __ldg(reinterpret_cast<const uint4*>(p));
    const uint4 b = __ldg(reinterpret_cast<const uint4*>(p + 16));
    w[0] = a.x; w[1] = a.y; w[2] = a.z; w[3] = a.w;
    w[4] = b.x; w[5] = b.y; w[6] = b.z; w[7] = b.w;
}

// Branchless 2-byte-aligned 32-byte load for Q6_K ql[0..127] and qh[128..191] (always >= 18 bytes follow inside block!).
__device__ __forceinline__ void load32_q6(const uint8_t* p, uint32_t (&w)[8]) {
    const uintptr_t a = reinterpret_cast<uintptr_t>(p);
    const uint32_t* q = reinterpret_cast<const uint32_t*>(a & ~uintptr_t(3));
    const uint32_t sh = (uint32_t(a) & 2u) * 8u;   // 0 or 16
    uint32_t prev = __ldg(q);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const uint32_t next = __ldg(q + i + 1);
        w[i] = __funnelshift_r(prev, next, sh);
        prev = next;
    }
}

// 2-byte-aligned 16-byte payload at blk+2 (18-byte Q4_0 / IQ4_NL block).
__device__ __forceinline__ void load_blk18_qs(const uint8_t* blk, uint32_t (&q4)[4]) {
    const uintptr_t pa = reinterpret_cast<uintptr_t>(blk + 2);
    const uint32_t* pq = reinterpret_cast<const uint32_t*>(pa & ~uintptr_t(3));
    const uint32_t sh = (uint32_t(pa) & 2u) * 8u;
    uint32_t prev = __ldg(pq);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t next = (i < 3) ? __ldg(pq + i + 1)
                                      : (sh ? uint32_t(__ldg(reinterpret_cast<const uint16_t*>(blk + 16))) : 0u);
        q4[i] = __funnelshift_r(prev, next, sh);
        prev = next;
    }
}

__device__ __forceinline__ uint32_t byte_of(const uint32_t (&w)[3], int i) { return (w[i >> 2] >> (8 * (i & 3))) & 0xFFu; }
__device__ __forceinline__ void scale_min(const uint32_t (&q)[3], int j, int& d, int& m) {
    if (j < 4) {
        d = int(byte_of(q, j) & 63u);
        m = int(byte_of(q, j + 4) & 63u);
    } else {
        d = int((byte_of(q, j + 4) & 0xFu) | ((byte_of(q, j - 4) >> 6) << 4));
        m = int((byte_of(q, j + 4) >> 4) | ((byte_of(q, j) >> 6) << 4));
    }
}

__device__ __forceinline__ void iq4nl_raw(uint32_t q4, uint32_t& t0_out, uint32_t& t1_out) {
    const uint32_t t0 = 0xBFAD9881u, t1 = 0xF6EADDCFu, t2 = 0x26190D01u, t3 = 0x71594535u;
    const uint32_t sel = 0x32103210u | ((q4 & 0x88888888u) >> 1);
    const uint32_t qx = q4 ^ 0x88888888u;
    t0_out = prmt(prmt(t0, t1, q4), prmt(t2, t3, qx), sel);
    t1_out = prmt(prmt(t0, t1, q4 >> 16), prmt(t2, t3, qx >> 16), sel >> 16);
}

__device__ __forceinline__ void iq4nl_unpack(uint32_t q4, uint32_t& al, uint32_t& ah, uint32_t& bl, uint32_t& bh) {
    uint32_t t0, t1;
    iq4nl_raw(q4, t0, t1);
    al = prmt(t0, t1, 0xC480u);
    ah = prmt(t0, t1, 0xE6A2u);
    bl = prmt(t0, t1, 0xD591u);
    bh = prmt(t0, t1, 0xF7B3u);
}

// De-interleave iq4nl_raw's (t0=[lo0,hi0,lo1,hi1], t1=[lo2,hi2,lo3,hi3]) into contiguous int8x4
// lo4=[lo0,lo1,lo2,lo3] and hi4=[hi0,hi1,hi2,hi3] for DP4A against contiguous block_q8_1::qs.
__device__ __forceinline__ void iq4nl_deinterleave(uint32_t t0, uint32_t t1, uint32_t& lo4, uint32_t& hi4) {
    lo4 = prmt(t0, t1, 0x6420u);
    hi4 = prmt(t0, t1, 0x7531u);
}

// Stage-time interleave of a 32-element block_q8_1::qs (src[0..3]=x[0..15], src[4..7]=x[16..31])
// into 2 uint4s (32 B) whose byte order matches iq4nl_raw(q4[0..3]) directly -> 0 inner-loop prmts!
__device__ __forceinline__ void q8_1_interleave_iq4(const uint32_t* src, uint4& out0, uint4& out1) {
    const uint32_t lo0 = src[0], lo1 = src[1], lo2 = src[2], lo3 = src[3];
    const uint32_t hi0 = src[4], hi1 = src[5], hi2 = src[6], hi3 = src[7];
    out0 = make_uint4(prmt(lo0, hi0, 0x5140u), prmt(lo0, hi0, 0x7362u),
                      prmt(lo1, hi1, 0x5140u), prmt(lo1, hi1, 0x7362u));
    out1 = make_uint4(prmt(lo2, hi2, 0x5140u), prmt(lo2, hi2, 0x7362u),
                      prmt(lo3, hi3, 0x5140u), prmt(lo3, hi3, 0x7362u));
}

}  // namespace kqsm60
