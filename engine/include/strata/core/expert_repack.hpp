// include/strata/core/expert_repack.hpp - bit-exact Wave32 SoA ExpertCache repack layout.
//
// Scoped strictly to n_embd == 2048, n_ff == 512, gu_type == 12 (Q4_K), d_type in {12 (Q4_K), 14 (Q6_K)}.
// Modes:
//   0 = off (default; controlled by STRATA_EXPERT_REPACK_W32=1 on HIP Wave32 devices)
//   2 = W32_TILED2 (Wave32: 2 rows/wave, 16 lanes/row)
// Each 16-lane subwarp matches Split<12>/S27<12> and Split<14> lane-for-lane with zero FP re-association.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdlib>

namespace strata::core::repack {

enum Mode : int {
    kOff = 0,
    kW32Tiled2 = 2,
};

constexpr int kTypeQ4K = 12;
constexpr int kTypeQ6K = 14;

constexpr int64_t kNEmbd = 2048;
constexpr int64_t kNFf = 512;
constexpr size_t kAlignBytes = 256;

constexpr uint64_t kRawQ4K2048Row = 8ull * 144ull;             // 1,152 B
constexpr uint64_t kRawQ4K2048Mat = 512ull * kRawQ4K2048Row;   // 589,824 B
constexpr uint64_t kRawQ4K512Row = 2ull * 144ull;              // 288 B
constexpr uint64_t kRawQ4K512Mat = 2048ull * kRawQ4K512Row;    // 589,824 B
constexpr uint64_t kRawQ6K512Row = 2ull * 210ull;              // 420 B
constexpr uint64_t kRawQ6K512Mat = 2048ull * kRawQ6K512Row;    // 860,160 B

constexpr uint64_t kRawSlotQ4KBytes = kRawQ4K2048Mat * 2ull + kRawQ4K512Mat;   // 1,769,472 B
constexpr uint64_t kRawSlotQ6KBytes = kRawQ4K2048Mat * 2ull + kRawQ6K512Mat;   // 2,039,808 B

// Q4_K repacked SoA plane offsets (identical byte count for 512x2048 and 2048x512; all 256B aligned):
//   qs: 32,768 * uint4    = 524,288 B
//   sm: 32,768 * uint16_t =  65,536 B (unpacked sc | (m << 8))
//   dm:  4,096 * half2    =  16,384 B (raw d, dmin)
//   total = 606,208 B (+16,384 B vs raw 589,824 B)
constexpr uint64_t kQ4KQsBytes = 32768ull * 16ull;
constexpr uint64_t kQ4KSmBytes = 32768ull * 2ull;
constexpr uint64_t kQ4KDmBytes = 4096ull * 4ull;
constexpr uint64_t kRepackQ4KMatBytes = kQ4KQsBytes + kQ4KSmBytes + kQ4KDmBytes;   // 606,208 B

// Q6_K Down (2048x512) repacked SoA plane offsets (all 256B aligned):
//   ql: 32,768 * uint4    = 524,288 B
//   qh: 32,768 * uint2    = 262,144 B
//   sc: 32,768 * uint16_t =  65,536 B
//   d:   4,096 * half     =   8,192 B
//   total = 860,160 B (+0 B vs raw 860,160 B)
constexpr uint64_t kQ6KQlBytes = 32768ull * 16ull;
constexpr uint64_t kQ6KQhBytes = 32768ull * 8ull;
constexpr uint64_t kQ6KScBytes = 32768ull * 2ull;
constexpr uint64_t kQ6KDBytes  = 4096ull * 2ull;
constexpr uint64_t kRepackQ6KMatBytes = kQ6KQlBytes + kQ6KQhBytes + kQ6KScBytes + kQ6KDBytes;   // 860,160 B

constexpr uint64_t kRepackSlotQ4KBytes = kRepackQ4KMatBytes * 2ull + kRepackQ4KMatBytes;   // 1,818,624 B (+49,152 B)
constexpr uint64_t kRepackSlotQ6KBytes = kRepackQ4KMatBytes * 2ull + kRepackQ6KMatBytes;   // 2,072,576 B (+32,768 B)

static_assert((kQ4KQsBytes % kAlignBytes) == 0 && ((kQ4KQsBytes + kQ4KSmBytes) % kAlignBytes) == 0 &&
              (kRepackQ4KMatBytes % kAlignBytes) == 0, "Q4_K planes must be 256B aligned");
static_assert((kQ6KQlBytes % kAlignBytes) == 0 && ((kQ6KQlBytes + kQ6KQhBytes) % kAlignBytes) == 0 &&
              ((kQ6KQlBytes + kQ6KQhBytes + kQ6KScBytes) % kAlignBytes) == 0 &&
              (kRepackQ6KMatBytes % kAlignBytes) == 0, "Q6_K planes must be 256B aligned");

struct Q4KPlanes {
    uint64_t qs_off = 0;
    uint64_t sm_off = kQ4KQsBytes;
    uint64_t dm_off = kQ4KQsBytes + kQ4KSmBytes;
    uint64_t total  = kRepackQ4KMatBytes;
};

struct Q6KPlanes {
    uint64_t ql_off = 0;
    uint64_t qh_off = kQ6KQlBytes;
    uint64_t sc_off = kQ6KQlBytes + kQ6KQhBytes;
    uint64_t d_off  = kQ6KQlBytes + kQ6KQhBytes + kQ6KScBytes;
    uint64_t total  = kRepackQ6KMatBytes;
};

struct SlotLayout {
    uint64_t gate_off = 0;
    uint64_t up_off   = kRepackQ4KMatBytes;
    uint64_t down_off = 2ull * kRepackQ4KMatBytes;
    uint64_t total    = 0;
};

inline bool env_w32_enabled() noexcept {
#if (defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)) && \
    !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL) && !defined(SYCL_LANGUAGE_VERSION)
    static const bool on = [] {
        const char* v = std::getenv("STRATA_EXPERT_REPACK_W32");
        return v != nullptr && v[0] != '\0' && std::atoi(v) != 0;
    }();
    return on;
#else
    return false;
#endif
}

inline int mode_for_warp_size(int warp_size) noexcept {
    if (warp_size == 32 && env_w32_enabled()) return kW32Tiled2;
    return kOff;
}

constexpr int rows_per_wave(int mode) noexcept {
    return mode == kW32Tiled2 ? 2 : 0;
}

constexpr int lanes_per_wave(int mode) noexcept {
    return rows_per_wave(mode) * 16;
}

constexpr bool layer_supported(int gu_type, int d_type, int64_t n_embd, int64_t n_ff) noexcept {
    return n_embd == kNEmbd && n_ff == kNFf && gu_type == kTypeQ4K &&
           (d_type == kTypeQ4K || d_type == kTypeQ6K);
}

constexpr uint8_t infer_d_type_from_raw_bytes(int64_t raw_bytes) noexcept {
    if ((uint64_t) raw_bytes == kRawSlotQ4KBytes) return (uint8_t) kTypeQ4K;
    if ((uint64_t) raw_bytes == kRawSlotQ6KBytes) return (uint8_t) kTypeQ6K;
    return 0;
}

constexpr uint64_t raw_slot_bytes(int d_type) noexcept {
    return d_type == kTypeQ4K ? kRawSlotQ4KBytes : (d_type == kTypeQ6K ? kRawSlotQ6KBytes : 0ull);
}

constexpr SlotLayout slot_layout(int d_type) noexcept {
    SlotLayout s{};
    s.gate_off = 0;
    s.up_off = kRepackQ4KMatBytes;
    s.down_off = 2ull * kRepackQ4KMatBytes;
    s.total = (d_type == kTypeQ4K) ? kRepackSlotQ4KBytes
            : (d_type == kTypeQ6K) ? kRepackSlotQ6KBytes
                                   : 0ull;
    return s;
}

constexpr int64_t slot_bytes(int mode, int gu_type, int d_type, int64_t n_embd, int64_t n_ff,
                             int64_t raw_bytes) noexcept {
    if (mode != kW32Tiled2) return raw_bytes;
    if (!layer_supported(gu_type, d_type, n_embd, n_ff)) return raw_bytes;
    const uint64_t rep = slot_layout(d_type).total;
    return rep > 0 ? (int64_t) rep : raw_bytes;
}

constexpr uint64_t repack_mat_bytes(int mat_type) noexcept {
    return mat_type == kTypeQ4K ? kRepackQ4KMatBytes
         : mat_type == kTypeQ6K ? kRepackQ6KMatBytes
                                : 0ull;
}

}  // namespace strata::core::repack
