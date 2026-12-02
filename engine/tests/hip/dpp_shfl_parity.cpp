// tests/hip/dpp_shfl_parity.cpp - the gfx11 DPP xor shuffle of hip_compat/intrinsics.hpp (shfl_xor_dpp: DPP row_xmask for
// masks 1 / 2 / 4 / 8, v_permlanex16 for 16; what __shfl_xor_sync takes with cmake -DSTRATA_HIP_DPP_SHFL=ON) against the plain
// __shfl_xor (ds_bpermute), bit for bit.
//
// One wave of 32 lanes, all active (the only case the shim allows).  Every mask / width pair the engine can pass:
// width 32 with masks 1..16, the narrower widths 16 / 8 / 4 / 2 with every mask below them, and pairs that must keep the
// plain shuffle (mask 3, mask >= width).  Value kinds: 32-bit float and int, 64-bit double and uint64 (two moves); the
// float inputs carry NaN payloads (quiet and signalling), infinities, -0 and subnormals: a move must keep every bit.
// Then the reductions the kernels build from it (warp_sum and warp_max trees over 16, 8, 4, 2, 1) on finite values.
// Also checks __shfl_xor_sync itself (the DPP form when the build switch is on, else the plain one) against __shfl_xor.
//
// Exit 77 (skip): no device, a wave64 device, or a device pass without the DPP form (not gfx1100..gfx1103 / gfx1150 /
// gfx1151): both sides are then the same __shfl_xor and the comparison proves nothing.  GPU, synthetic, no model.
#include <hip/hip_runtime.h>
#include "strata/hip_compat/intrinsics.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#define CHECK(call)                                                                                                  \
    do {                                                                                                             \
        const hipError_t error_ = (call);                                                                            \
        if (error_ != hipSuccess) {                                                                                  \
            std::fprintf(stderr, "%s: %s\n", #call, hipGetErrorString(error_));                                    \
            return 2;                                                                                                \
        }                                                                                                            \
    } while (0)

namespace {

constexpr int kLanes = 32;
struct Pair { int mask, width; };
// the order of the kernel's instantiations below (keep them in step)
constexpr Pair kPairs[] = {
    {1, 32}, {2, 32}, {4, 32}, {8, 32}, {16, 32},          // the butterfly of every warp reduction
    {1, 16}, {2, 16}, {4, 16}, {8, 16},                    // narrower widths: every mask below the width
    {1, 8}, {2, 8}, {4, 8}, {1, 4}, {2, 4}, {1, 2},
    {3, 32}, {16, 16}, {8, 8}, {32, 32},                   // the plain shuffle: not a power-of-two mask, mask >= width
};
constexpr int kCases = int(sizeof(kPairs) / sizeof(kPairs[0]));
constexpr int kKinds = 4;   // float, int, double, uint64
constexpr int kReductions = 4;   // warp_sum dpp / plain, warp_max dpp / plain

template <int M, int W>
__device__ void one_case(int c, int lane, const uint32_t* in32, const uint64_t* in64, uint64_t* out) {
    // out layout: [case][kind][side 0 = dpp, 1 = plain, 2 = __shfl_xor_sync][lane], all as 64-bit words
    const uint32_t u = in32[c * kLanes + lane];
    float f;
    __builtin_memcpy(&f, &u, 4);
    const int i = int(in32[(kCases + c) * kLanes + lane]);
    const uint64_t q = in64[c * kLanes + lane];
    double d;
    __builtin_memcpy(&d, &q, 8);
    uint64_t* o = out + (size_t) c * kKinds * 3 * kLanes;
    auto put32 = [&](int kind, int side, float v) { uint32_t b; __builtin_memcpy(&b, &v, 4); o[(kind * 3 + side) * kLanes + lane] = b; };
    put32(0, 0, strata::hip_compat::shfl_xor_dpp(f, M, W));
    put32(0, 1, __shfl_xor(f, M, W));
    put32(0, 2, __shfl_xor_sync(0xffffffffu, f, M, W));
    o[(1 * 3 + 0) * kLanes + lane] = (uint32_t) strata::hip_compat::shfl_xor_dpp(i, M, W);
    o[(1 * 3 + 1) * kLanes + lane] = (uint32_t) __shfl_xor(i, M, W);
    o[(1 * 3 + 2) * kLanes + lane] = (uint32_t) __shfl_xor_sync(0xffffffffu, i, M, W);
    auto put64 = [&](int kind, int side, double v) { uint64_t b; __builtin_memcpy(&b, &v, 8); o[(kind * 3 + side) * kLanes + lane] = b; };
    put64(2, 0, strata::hip_compat::shfl_xor_dpp(d, M, W));
    put64(2, 1, __shfl_xor(d, M, W));
    put64(2, 2, __shfl_xor_sync(0xffffffffu, d, M, W));
    // uint64 through the 8-byte path: HIP's __shfl_xor has long long / unsigned long long overloads
    const unsigned long long qq = q;
    o[(3 * 3 + 0) * kLanes + lane] = strata::hip_compat::shfl_xor_dpp(qq, M, W);
    o[(3 * 3 + 1) * kLanes + lane] = __shfl_xor(qq, M, W);
    o[(3 * 3 + 2) * kLanes + lane] = __shfl_xor_sync(0xffffffffu, qq, M, W);
}

__global__ void dpp_probe(const uint32_t* in32, const uint64_t* in64, const float* red_in, uint64_t* out, float* red_out,
                          int* flags) {
    const int lane = int(threadIdx.x);
    int c = 0;
#define STRATA_DPP_CASE(M, W) one_case<M, W>(c++, lane, in32, in64, out);
    STRATA_DPP_CASE(1, 32) STRATA_DPP_CASE(2, 32) STRATA_DPP_CASE(4, 32) STRATA_DPP_CASE(8, 32) STRATA_DPP_CASE(16, 32)
    STRATA_DPP_CASE(1, 16) STRATA_DPP_CASE(2, 16) STRATA_DPP_CASE(4, 16) STRATA_DPP_CASE(8, 16)
    STRATA_DPP_CASE(1, 8) STRATA_DPP_CASE(2, 8) STRATA_DPP_CASE(4, 8) STRATA_DPP_CASE(1, 4) STRATA_DPP_CASE(2, 4)
    STRATA_DPP_CASE(1, 2)
    STRATA_DPP_CASE(3, 32) STRATA_DPP_CASE(16, 16) STRATA_DPP_CASE(8, 8) STRATA_DPP_CASE(32, 32)
#undef STRATA_DPP_CASE
    // the reductions native_mmvq's warp_sum / warp_max build (masks 16, 8, 4, 2, 1), over several rows of inputs
    for (int r = 0; r < 64; ++r) {
        const float x = red_in[r * kLanes + lane];
        float s0 = x, s1 = x, m0 = x, m1 = x;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            s0 += strata::hip_compat::shfl_xor_dpp(s0, off, 32);
            s1 += __shfl_xor(s1, off, 32);
            m0 = fmaxf(m0, strata::hip_compat::shfl_xor_dpp(m0, off, 32));
            m1 = fmaxf(m1, __shfl_xor(m1, off, 32));
        }
        float* ro = red_out + (size_t) r * kReductions * kLanes;
        ro[0 * kLanes + lane] = s0;
        ro[1 * kLanes + lane] = s1;
        ro[2 * kLanes + lane] = m0;
        ro[3 * kLanes + lane] = m1;
    }
    if (lane == 0) {
#if defined(STRATA_HIP_DPP_XOR)
        flags[0] = 1;   // this device pass has the DPP form
#else
        flags[0] = 0;
#endif
#if defined(STRATA_DPP_SHFL)
        flags[1] = 1;   // and __shfl_xor_sync takes it (cmake -DSTRATA_HIP_DPP_SHFL=ON)
#else
        flags[1] = 0;
#endif
    }
}

}  // namespace

int main() {
    int ndev = 0;
    if (hipGetDeviceCount(&ndev) != hipSuccess || ndev == 0) {
        std::printf("SKIP: no GPU\n");
        return 77;
    }
    hipDeviceProp_t prop{};
    CHECK(hipGetDeviceProperties(&prop, 0));
    if (prop.warpSize != kLanes) {
        std::printf("SKIP: wave%d device (the DPP form is wave32 gfx11 only)\n", prop.warpSize);
        return 77;
    }

    std::mt19937 rng(20261127u);
    std::vector<uint32_t> in32((size_t) 2 * kCases * kLanes);
    std::vector<uint64_t> in64((size_t) kCases * kLanes);
    const uint32_t specials[] = {0x7fc00000u, 0x7fc00001u, 0xffc12345u, 0x7f800001u, 0xff800abcu, 0x7f800000u, 0xff800000u,
                                 0x80000000u, 0x00000000u, 0x00000001u, 0x807fffffu, 0x00400000u, 0x3f800000u, 0xbf7fffffu};
    for (size_t k = 0; k < in32.size(); ++k) in32[k] = rng();
    for (size_t k = 0; k < sizeof(specials) / sizeof(specials[0]); ++k)
        for (int c = 0; c < kCases; ++c) in32[(size_t) c * kLanes + (k + (size_t) c) % kLanes] = specials[k];
    for (auto& v : in64) v = ((uint64_t) rng() << 32) | rng();
    in64[0] = 0x7ff8000000000001ull;   // a double NaN with a payload, and a signalling one
    in64[1] = 0x7ff0000000000001ull;
    std::vector<float> red((size_t) 64 * kLanes);
    std::normal_distribution<float> nd(0.f, 1.f);
    for (size_t k = 0; k < red.size(); ++k) red[k] = nd(rng) * std::ldexp(1.0f, int(k % 41) - 20);   // mixed magnitudes
    for (int lane = 0; lane < kLanes; ++lane) red[lane] = std::ldexp(1.0f, -140 + lane);              // subnormals in row 0

    uint32_t* d32 = nullptr;
    uint64_t* d64 = nullptr;
    float* dred = nullptr;
    uint64_t* dout = nullptr;
    float* dredo = nullptr;
    int* dflags = nullptr;
    const size_t nout = (size_t) kCases * kKinds * 3 * kLanes;
    const size_t nredo = (size_t) 64 * kReductions * kLanes;
    CHECK(hipMalloc(reinterpret_cast<void**>(&d32), in32.size() * 4));
    CHECK(hipMalloc(reinterpret_cast<void**>(&d64), in64.size() * 8));
    CHECK(hipMalloc(reinterpret_cast<void**>(&dred), red.size() * 4));
    CHECK(hipMalloc(reinterpret_cast<void**>(&dout), nout * 8));
    CHECK(hipMalloc(reinterpret_cast<void**>(&dredo), nredo * 4));
    CHECK(hipMalloc(reinterpret_cast<void**>(&dflags), 2 * sizeof(int)));
    CHECK(hipMemcpy(d32, in32.data(), in32.size() * 4, hipMemcpyHostToDevice));
    CHECK(hipMemcpy(d64, in64.data(), in64.size() * 8, hipMemcpyHostToDevice));
    CHECK(hipMemcpy(dred, red.data(), red.size() * 4, hipMemcpyHostToDevice));
    CHECK(hipMemset(dout, 0xa5, nout * 8));
    hipLaunchKernelGGL(dpp_probe, dim3(1), dim3(kLanes), 0, 0, d32, d64, dred, dout, dredo, dflags);
    CHECK(hipGetLastError());
    CHECK(hipDeviceSynchronize());
    std::vector<uint64_t> out(nout);
    std::vector<float> redo(nredo);
    int flags[2] = {0, 0};
    CHECK(hipMemcpy(out.data(), dout, nout * 8, hipMemcpyDeviceToHost));
    CHECK(hipMemcpy(redo.data(), dredo, nredo * 4, hipMemcpyDeviceToHost));
    CHECK(hipMemcpy(flags, dflags, sizeof(flags), hipMemcpyDeviceToHost));

    const char* kind_name[kKinds] = {"float", "int", "double", "uint64"};
    long long bad = 0, bad_sync = 0, checked = 0, partner_bad = 0;
    for (int c = 0; c < kCases; ++c) {
        const int m = kPairs[c].mask, w = kPairs[c].width;
        for (int kind = 0; kind < kKinds; ++kind) {
            long long diff = 0, diff_sync = 0;
            for (int lane = 0; lane < kLanes; ++lane) {
                const size_t base = ((size_t) c * kKinds + kind) * 3 * kLanes;
                const uint64_t dpp = out[base + 0 * kLanes + lane], plain = out[base + 1 * kLanes + lane],
                               sync = out[base + 2 * kLanes + lane];
                diff += dpp != plain;
                diff_sync += sync != plain;
                ++checked;
                // the oracle for the plain shuffle, CUDA's rule: lane ^ mask, unless that lane is in a LATER group of
                // `width` lanes (then its own); an EARLIER group can be read (mask >= width, e.g. 16 / 16 and 8 / 8)
                if (kind == 1) {
                    const int group_end = (lane / w + 1) * w;
                    const int src = ((lane ^ m) < group_end && (lane ^ m) < kLanes) ? (lane ^ m) : lane;
                    if ((uint32_t) plain != in32[(size_t) (kCases + c) * kLanes + src]) ++partner_bad;
                }
            }
            if (diff != 0 || diff_sync != 0)
                std::printf("mask %2d width %2d %-6s: %lld lanes differ (shfl_xor_dpp), %lld (__shfl_xor_sync)  FAIL\n", m, w,
                            kind_name[kind], diff, diff_sync);
            bad += diff;
            bad_sync += diff_sync;
        }
    }
    long long red_bad = 0;
    for (int r = 0; r < 64; ++r)
        for (int lane = 0; lane < kLanes; ++lane) {
            const float* ro = redo.data() + (size_t) r * kReductions * kLanes;
            uint32_t a, b, e, g;
            std::memcpy(&a, &ro[0 * kLanes + lane], 4);
            std::memcpy(&b, &ro[1 * kLanes + lane], 4);
            std::memcpy(&e, &ro[2 * kLanes + lane], 4);
            std::memcpy(&g, &ro[3 * kLanes + lane], 4);
            red_bad += (a != b) + (e != g);
        }
    std::printf("device %s: DPP form %s in this device pass; __shfl_xor_sync %s (build switch STRATA_HIP_DPP_SHFL %s)\n",
                prop.gcnArchName, flags[0] ? "built" : "NOT built", flags[1] ? "takes it" : "keeps __shfl_xor",
                flags[1] ? "ON" : "OFF");
    std::printf("%lld lane values over %d mask/width pairs x %d value kinds: %lld differ (shfl_xor_dpp vs __shfl_xor), %lld "
                "(__shfl_xor_sync vs __shfl_xor); %lld wrong partner lanes in the plain shuffle; reductions: %lld differ\n",
                checked, kCases, kKinds, bad, bad_sync, partner_bad, red_bad);
    hipFree(d32); hipFree(d64); hipFree(dred); hipFree(dout); hipFree(dredo); hipFree(dflags);
    if (bad != 0 || bad_sync != 0 || partner_bad != 0 || red_bad != 0) {
        std::printf("FAIL: the DPP xor shuffle does not move the same bits as __shfl_xor\n");
        return 1;
    }
    if (!flags[0]) {
        std::printf("SKIP: no DPP form on this device (not gfx11): both sides were the plain __shfl_xor\n");
        return 77;
    }
    std::printf("PASS: the DPP xor shuffle is bitwise __shfl_xor on every mask, width and value kind\n");
    return 0;
}
