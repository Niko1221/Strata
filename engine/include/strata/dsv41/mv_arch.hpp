// engine/include/strata/dsv41/mv_arch.hpp
// Cleanroom multi-vendor architecture tuning tables & runtime policies for DeepSeek-V4.1-Flash-1214.
// Strict per-architecture separation:
//   - AMD HIP:    RDNA4 (gfx120x) != RDNA3 (gfx110x) != RDNA35 (gfx115x) != RDNA2 (gfx103x)
//   - Apple Metal: M5 != M4 != M3 != M2 != M1 (UMA, baseline arm64 without +i8mm)
//   - Intel SYCL:  Xe2 Battlemage (bmg-g31/g21) != Xe-LPG (lnl/mtl) != Xe-HPG (acm)
// Zero ggml / zero llama.cpp / zero MMQ / zero MITNC-1.0.
#pragma once

#include <algorithm>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace strata::ds4::mv {

// ---- GGUF Quant Type IDs (DeepSeek-V4.1-Flash-1214 + DSpark-3 + Engram + Vision) ----
constexpr int kQtF32     = 0;
constexpr int kQtF16     = 1;
constexpr int kQtQ8_0    = 8;
constexpr int kQtQ2_K    = 10;
constexpr int kQtQ3_K    = 11;
constexpr int kQtQ4_K    = 12;
constexpr int kQtQ5_K    = 13;
constexpr int kQtQ6_K    = 14;
constexpr int kQtIQ2_XXS = 16;
constexpr int kQtIQ2_XS  = 17;
constexpr int kQtIQ3_XXS = 18;
constexpr int kQtIQ1_S   = 19;
constexpr int kQtIQ4_NL  = 20;
constexpr int kQtIQ3_S   = 21;
constexpr int kQtIQ2_S   = 22;
constexpr int kQtIQ4_XS  = 23;
constexpr int kQtIQ1_M   = 29;
constexpr int kQtBF16    = 30;
constexpr int kQtMXFP4   = 39;  // DSpark-3 MoE drafter & FP4 experts (17 B / 32 elems)
constexpr int kQtQ1_0    = 41;  // Native 1-bit experts (18 B / 128 elems: fp16 d + 16 B sign bits)
constexpr int kQtMXFP8   = 43;  // Engram MXFP8 (32 E4M3 + 1 E8M0 scale = 33 B / 32 elems)

// ---- Engram Formats (aligned with CUDA ds4_kernels.cu engram_dequant_kernel) ----
enum class EngramFormat : int {
    MXFP8  = 0,  // Official 1214 model-00047/00048.safetensors: F8_E4M3 [N, hd] + F8_E8M0 [N, hd/32]
    Q6_K   = 1,  // 210 B / 256 elems
    IQ4_NL = 2,  // Engram-IQ4_NL.gguf (per_layer_token_embd.weight, qt=20, 18 B / 32 elems)
    BF16   = 4,  // BF16 safetensors (2 B / elem)
    Q8_0   = 5,  // Engram-Q8_0.gguf (qt=8, 34 B / 32 elems)
};

struct QTypeInfo {
    int qtype;
    const char* name;
    int block_elems;
    int block_bytes;
    bool gpu_supported;
};

constexpr QTypeInfo qtype_info(int qt) noexcept {
    switch (qt) {
        case kQtF32:     return {qt, "F32",     1,   4,   true};
        case kQtF16:     return {qt, "F16",     1,   2,   true};
        case kQtBF16:    return {qt, "BF16",    1,   2,   true};
        case kQtQ8_0:    return {qt, "Q8_0",    32,  34,  true};
        case kQtQ2_K:    return {qt, "Q2_K",    256, 84,  true};
        case kQtQ3_K:    return {qt, "Q3_K",    256, 110, true};
        case kQtQ4_K:    return {qt, "Q4_K",    256, 144, true};
        case kQtQ5_K:    return {qt, "Q5_K",    256, 176, true};
        case kQtQ6_K:    return {qt, "Q6_K",    256, 210, true};
        case kQtIQ2_XXS: return {qt, "IQ2_XXS", 256, 66,  true};
        case kQtIQ2_XS:  return {qt, "IQ2_XS",  256, 74,  true};
        case kQtIQ3_XXS: return {qt, "IQ3_XXS", 256, 98,  true};
        case kQtIQ1_S:   return {qt, "IQ1_S",   256, 50,  true};
        case kQtIQ4_NL:  return {qt, "IQ4_NL",  32,  18,  true};
        case kQtIQ3_S:   return {qt, "IQ3_S",   256, 110, true};
        case kQtIQ2_S:   return {qt, "IQ2_S",   256, 82,  true};
        case kQtIQ4_XS:  return {qt, "IQ4_XS",  256, 136, true};
        case kQtIQ1_M:   return {qt, "IQ1_M",   256, 56,  true};
        case kQtMXFP4:   return {qt, "MXFP4",   32,  17,  true};
        case kQtQ1_0:    return {qt, "Q1_0",    128, 18,  true};
        case kQtMXFP8:   return {qt, "MXFP8",   32,  33,  true};
        default:         return {qt, "UNKNOWN", 0,   0,   false};
    }
}

constexpr size_t qtype_row_bytes(int qt, int64_t k) noexcept {
    const QTypeInfo info = qtype_info(qt);
    if (info.block_elems <= 0 || k < 0 || (k % info.block_elems) != 0) return 0;
    return static_cast<size_t>(k / info.block_elems) * static_cast<size_t>(info.block_bytes);
}

constexpr size_t engram_row_payload_bytes(EngramFormat fmt, int hd) noexcept {
    if (hd <= 0) return 0;
    switch (fmt) {
        case EngramFormat::MXFP8:  return static_cast<size_t>(hd);                       // F8_E4M3 payload; scales are separate hd/32 bytes
        case EngramFormat::Q6_K:   return (hd % 256 == 0) ? static_cast<size_t>(hd / 256) * 210u : 0u;
        case EngramFormat::IQ4_NL: return (hd % 32 == 0)  ? static_cast<size_t>(hd / 32)  * 18u  : 0u;
        case EngramFormat::BF16:   return static_cast<size_t>(hd) * 2u;
        case EngramFormat::Q8_0:   return (hd % 32 == 0)  ? static_cast<size_t>(hd / 32)  * 34u  : 0u;
    }
    return 0;
}

constexpr size_t engram_row_scale_bytes(EngramFormat fmt, int hd) noexcept {
    return (fmt == EngramFormat::MXFP8 && hd > 0 && (hd % 32 == 0)) ? static_cast<size_t>(hd / 32) : 0u;
}

constexpr const char* engram_format_name(EngramFormat fmt) noexcept {
    switch (fmt) {
        case EngramFormat::MXFP8:  return "MXFP8";
        case EngramFormat::Q6_K:   return "Q6_K";
        case EngramFormat::IQ4_NL: return "IQ4_NL";
        case EngramFormat::BF16:   return "BF16";
        case EngramFormat::Q8_0:   return "Q8_0";
    }
    return "UNKNOWN";
}

// ---- Universal ALL-GPU Dynamic Elastic Vision Policy (Auto -> GPU on ALL GPUs + UMA; 0 MiB idle via lazy lend; CPU fallback on OOM or --vision-mode cpu) ----
enum class VisionMode : int {
    Auto = 0,
    Cpu  = 1,
    Gpu  = 2,
};

constexpr uint64_t kVisionGpuVramThresholdBytes = 0ull;  // ALL discrete GPUs (6..96 GB) + UMA default to GPU elastic vision

inline bool resolve_vision_use_gpu(VisionMode mode, uint64_t vram_bytes, bool is_uma) noexcept {
    if (mode == VisionMode::Cpu) return false;
    if (mode == VisionMode::Gpu) return true;
    if (is_uma) return true;
    return vram_bytes >= kVisionGpuVramThresholdBytes;
}

// ---- DSpark-3 Speculative Drafter Adaptive Backoff Policy ----
struct DsparkPolicy {
    bool enabled_by_default = true;
    int max_draft_block = 5;
    float confidence_threshold = 0.50f;
    // Adaptive backoff: disable DSpark automatically if routed experts exceed ratio * VRAM
    // or if rolling accepted-per-round drops below min_accept_for_keep after warmup.
    float max_expert_to_vram_ratio = 1.50f;
    float min_accept_for_keep = 0.65f;
    int backoff_check_rounds = 16;

    bool should_keep_active(double expert_bytes, double vram_bytes, bool is_uma,
                            int rounds_done, double mean_accepted) const noexcept {
        if (!enabled_by_default) return false;
        if (!is_uma && vram_bytes > 0.0 && expert_bytes > vram_bytes * static_cast<double>(max_expert_to_vram_ratio)) {
            return false;
        }
        if (rounds_done >= backoff_check_rounds && mean_accepted < static_cast<double>(min_accept_for_keep)) {
            return false;
        }
        return true;
    }
};

// ---- Zero-VRAM Suffix Lookahead Ring Matcher ----
// Deterministic n-gram suffix predictor with 0 bytes of GPU VRAM usage.
class SuffixLookahead {
public:
    explicit SuffixLookahead(size_t max_history = 16384) : max_history_(max_history) {}

    void reset() { history_.clear(); }

    void push(int32_t tok) {
        if (history_.size() >= max_history_) {
            history_.erase(history_.begin(), history_.begin() + static_cast<std::ptrdiff_t>(max_history_ / 4));
        }
        history_.push_back(tok);
    }

    void push_batch(const int32_t* toks, size_t n) {
        for (size_t i = 0; i < n; ++i) push(toks[i]);
    }

    // Propose up to `max_draft` continuation tokens matching the longest recent suffix in [min_ngram, max_ngram].
    std::vector<int32_t> speculate(int max_draft = 5, int min_ngram = 3, int max_ngram = 8) const {
        std::vector<int32_t> out;
        if (max_draft <= 0 || history_.size() < static_cast<size_t>(min_ngram + 1)) return out;
        const size_t n = history_.size();
        const int hi = std::min(max_ngram, static_cast<int>(n - 1));
        for (int len = hi; len >= min_ngram; --len) {
            const size_t L = static_cast<size_t>(len);
            const size_t suffix_pos = n - L;
            // Search backwards for the most recent exact match before suffix_pos.
            for (size_t pos = suffix_pos; pos-- > 0;) {
                bool match = true;
                for (size_t j = 0; j < L; ++j) {
                    if (history_[pos + j] != history_[suffix_pos + j]) {
                        match = false;
                        break;
                    }
                }
                if (match && pos + L < suffix_pos) {
                    const size_t avail = std::min(static_cast<size_t>(max_draft), suffix_pos - (pos + L));
                    out.reserve(avail);
                    for (size_t j = 0; j < avail; ++j) out.push_back(history_[pos + L + j]);
                    return out;
                }
            }
        }
        return out;
    }

    size_t size() const noexcept { return history_.size(); }

private:
    size_t max_history_;
    std::vector<int32_t> history_;
};

// ============================================================================
// STRICT PER-ARCHITECTURE TUNING TABLES
// ============================================================================

// ---- 1. AMD HIP: RDNA4 != RDNA3 != RDNA35 != RDNA2 ----
enum class HipArch : int {
    Unknown = 0,
    RDNA2   = 1,  // gfx1030 / gfx1031 / gfx1032 (RX 6700 XT / 6800 / 6900)
    RDNA3   = 2,  // gfx1100 / gfx1101 / gfx1102 (RX 7900 XT / XTX / 7800 XT)
    RDNA35  = 3,  // gfx1150 / gfx1151 / gfx1152 (Strix Halo / Strix Point UMA APU)
    RDNA4   = 4,  // gfx1200 / gfx1201           (Radeon AI PRO R9700 / RX 9070 XT)
};

struct HipArchTuning {
    HipArch arch;
    const char* name;
    int wave_size;
    bool has_wmma_f16;
    bool has_wmma_gfx12;
    bool has_dp4a;
    bool is_uma;
    int gemv_warps_per_block;   // rows per workgroup for Q1_0 / IQ / MXFP4 GEMV
    int q10_warps_per_block;    // tuned warp count for Q1_0 128-elem blocks
    int prompt_tile_bm;         // prefill MoE tile M
    int prompt_tile_bn;         // prefill MoE tile N
    int prompt_waves;           // prefill waves per block
    int verify_max_tokens;      // speculative/batch verify window width
    int vram_reserve_mib;       // OS/display reserve floor
    int engram_hot_pool_mib;    // VRAM hot cache for Engram rows
    bool default_dspark_on;
};

constexpr HipArchTuning hip_arch_tuning(HipArch arch) noexcept {
    switch (arch) {
        case HipArch::RDNA4:
            // R9700 (gfx1201, 32 GiB discrete, native gfx12 WMMA + Wave32 DPP, high L2/infinity cache)
            return {HipArch::RDNA4, "RDNA4", 32, true, true, true, false,
                    8, 8, 64, 128, 8, 64, 600, 1024, true};
        case HipArch::RDNA3:
            // RX 7900 XT (gfx1100, 20 GiB discrete, gfx11 WMMA-w32 + Wave32 DPP)
            return {HipArch::RDNA3, "RDNA3", 32, true, false, true, false,
                    8, 4, 64, 64, 8, 16, 600, 512, true};
        case HipArch::RDNA35:
            // Strix Halo (gfx1151, UMA APU: unified memory pool, DXGI/GTT budget aware, lower LDS contention)
            return {HipArch::RDNA35, "RDNA35", 32, true, false, true, true,
                    4, 4, 32, 64, 4, 16, 1536, 2048, true};
        case HipArch::RDNA2:
            // RX 6700 XT (gfx1031, 12 GiB discrete, NO WMMA, Wave32 DP4A, tighter VRAM & CU count)
            return {HipArch::RDNA2, "RDNA2", 32, false, false, true, false,
                    4, 4, 32, 32, 4, 8, 512, 256, true};
        default:
            return {HipArch::Unknown, "RDNA_GENERIC", 32, false, false, false, false,
                    4, 4, 32, 32, 4, 8, 768, 256, false};
    }
}

inline HipArch classify_hip_gcn_arch(const char* gcn_arch_name) noexcept {
    if (!gcn_arch_name) return HipArch::Unknown;
    if (std::strncmp(gcn_arch_name, "gfx120", 6) == 0) return HipArch::RDNA4;
    if (std::strncmp(gcn_arch_name, "gfx115", 6) == 0) return HipArch::RDNA35;
    if (std::strncmp(gcn_arch_name, "gfx110", 6) == 0) return HipArch::RDNA3;
    if (std::strncmp(gcn_arch_name, "gfx103", 6) == 0) return HipArch::RDNA2;
    return HipArch::Unknown;
}

// ---- 2. Apple Silicon Metal: M5 != M4 != M3 != M2 != M1 ----
enum class MetalArch : int {
    Unknown = 0,
    M1      = 1,
    M2      = 2,
    M3      = 3,
    M4      = 4,
    M5      = 5,
};

struct MetalArchTuning {
    MetalArch arch;
    const char* name;
    int simd_width;
    bool has_metal4_na;         // M5 Neural Accelerators / MPS FP16 matmul acceleration
    bool has_dynamic_caching;   // M3+ dynamic register/TG allocation
    bool is_uma;
    int gemv_sgs_per_tg;        // simdgroups per threadgroup for Q1_0 / IQ / MXFP4 GEMV
    int q10_sgs_per_tg;         // simdgroups per threadgroup for Q1_0
    int tg_iq_sram_limit_bytes; // max threadgroup SRAM for IQ codebook staging
    int verify_max_tokens;
    int keep_free_mib;          // macOS unified memory headroom
    int engram_hot_pool_mib;
    bool default_dspark_on;
};

constexpr MetalArchTuning metal_arch_tuning(MetalArch arch) noexcept {
    switch (arch) {
        case MetalArch::M5:
            return {MetalArch::M5, "Apple-M5", 32, true, true, true, 8, 8, 8192, 16, 4096, 4096, true};
        case MetalArch::M4:
            return {MetalArch::M4, "Apple-M4", 32, false, true, true, 8, 8, 8192, 16, 4096, 2048, true};
        case MetalArch::M3:
            return {MetalArch::M3, "Apple-M3", 32, false, true, true, 4, 8, 4096, 8, 4096, 2048, true};
        case MetalArch::M2:
            return {MetalArch::M2, "Apple-M2", 32, false, false, true, 4, 4, 4096, 8, 3072, 1024, true};
        case MetalArch::M1:
            return {MetalArch::M1, "Apple-M1", 32, false, false, true, 4, 4, 4096, 8, 3072, 1024, true};
        default:
            return {MetalArch::Unknown, "Apple-Generic", 32, false, false, true, 4, 4, 4096, 8, 4096, 1024, true};
    }
}

inline MetalArch classify_metal_device_name(const char* name) noexcept {
    if (!name) return MetalArch::Unknown;
    std::string s(name);
    for (char& c : s) c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
    if (s.find("M5") != std::string::npos) return MetalArch::M5;
    if (s.find("M4") != std::string::npos) return MetalArch::M4;
    if (s.find("M3") != std::string::npos) return MetalArch::M3;
    if (s.find("M2") != std::string::npos) return MetalArch::M2;
    if (s.find("M1") != std::string::npos) return MetalArch::M1;
    return MetalArch::Unknown;
}

// ---- 3. Intel SYCL: Xe2 Battlemage != Xe-LPG != Xe-HPG ----
enum class SyclArch : int {
    Unknown = 0,
    XeHPG   = 1,  // Alchemist (Arc A770 / A750)
    XeLPG   = 2,  // Meteor Lake / Arrow Lake / Lunar Lake iGPU
    Xe2BMG  = 3,  // Battlemage (Arc Pro B70 32 GB bmg-g31 / Arc B580 12 GB bmg-g21)
};

struct SyclArchTuning {
    SyclArch arch;
    const char* name;
    int sub_group_size;
    int grf_size;               // 128 for Xe2 Battlemage zero-spill, 128/256 for HPG
    bool has_xmx_dpas;
    bool prefer_esimd;
    int gemv_sgs_per_wg;        // subgroups per workgroup for Q1_0 / IQ / MXFP4 GEMV
    int q10_sgs_per_wg;
    int verify_max_tokens;
    int vram_reserve_mib;
    int engram_hot_pool_mib;
    bool default_dspark_on;
};

constexpr SyclArchTuning sycl_arch_tuning(SyclArch arch) noexcept {
    switch (arch) {
        case SyclArch::Xe2BMG:
            // Arc Pro B70 (32 GiB, bmg-g31) & Arc B580 (12 GiB, bmg-g21): SG32, 128-GRF, Xe2 XMX
            return {SyclArch::Xe2BMG, "Intel-Xe2-BMG", 32, 128, true, true, 8, 8, 64, 768, 1024, true};
        case SyclArch::XeLPG:
            // Integrated Xe-LPG / Lunar Lake: SG16, smaller WG, UMA-style memory sharing
            return {SyclArch::XeLPG, "Intel-Xe-LPG", 16, 128, false, false, 4, 4, 16, 1024, 512, true};
        case SyclArch::XeHPG:
            // Alchemist A770/A750: SG16, XMX DPAS, conservative WG
            return {SyclArch::XeHPG, "Intel-Xe-HPG", 16, 128, true, false, 4, 4, 16, 768, 512, true};
        default:
            return {SyclArch::Unknown, "Intel-SYCL-Generic", 16, 128, false, false, 4, 4, 8, 768, 256, false};
    }
}

inline SyclArch classify_sycl_device_name(const char* name) noexcept {
    if (!name) return SyclArch::Unknown;
    std::string s(name);
    for (char& c : s) c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
    if (s.find("B70") != std::string::npos || s.find("B60") != std::string::npos ||
        s.find("B580") != std::string::npos || s.find("B570") != std::string::npos ||
        s.find("BMG") != std::string::npos || s.find("BATTLEMAGE") != std::string::npos ||
        s.find("E20") != std::string::npos || s.find("E21") != std::string::npos ||
        s.find("E22") != std::string::npos) {
        return SyclArch::Xe2BMG;
    }
    if (s.find("140V") != std::string::npos || s.find("130V") != std::string::npos ||
        s.find("LUNAR") != std::string::npos || s.find("METEOR") != std::string::npos ||
        s.find("ARROW") != std::string::npos || s.find("LPG") != std::string::npos) {
        return SyclArch::XeLPG;
    }
    if (s.find("A770") != std::string::npos || s.find("A750") != std::string::npos ||
        s.find("A580") != std::string::npos || s.find("A380") != std::string::npos ||
        s.find("ALCHEMIST") != std::string::npos || s.find("ACM") != std::string::npos) {
        return SyclArch::XeHPG;
    }
    return SyclArch::Unknown;
}

// ---- Cleanroom FP16 / BF16 / OCP FP8 E4M3FN Host Helpers (zero external deps) ----
inline float f16_bits_to_f32(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp  = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            uint32_t m = mant;
            int e = -14;
            while ((m & 0x0400u) == 0) { m <<= 1; --e; }
            m &= 0x03FFu;
            bits = sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &bits, 4);
    return f;
}

inline uint16_t f32_to_f16_bits(float f) noexcept {
    uint32_t x = 0;
    std::memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    const uint32_t exp  = (x >> 23) & 0xFFu;
    const uint32_t mant = x & 0x007FFFFFu;
    if (exp == 255u) {
        if (mant != 0) return static_cast<uint16_t>(sign | 0x7E00u | (mant >> 13));
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    int e = static_cast<int>(exp) - 127 + 15;
    if (e >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    if (e <= 0) {
        if (e < -10) return static_cast<uint16_t>(sign);
        const uint32_t m = (mant | 0x00800000u) >> static_cast<uint32_t>(14 - e);
        return static_cast<uint16_t>(sign | ((m + 1u) >> 1));
    }
    const uint32_t round_bit = 0x00001000u;
    const uint32_t half_mant = (mant + round_bit - 1u + ((mant >> 13) & 1u)) >> 13;
    if (half_mant == 0x0400u) {
        ++e;
        if (e >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
        return static_cast<uint16_t>(sign | (static_cast<uint32_t>(e) << 10));
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(e) << 10) | (half_mant & 0x03FFu));
}

inline float bf16_bits_to_f32(uint16_t b) noexcept {
    const uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

inline uint16_t f32_to_bf16_bits(float f) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
    return static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

// OCP FP8 E4M3FN -> FP32 (exact, matches ds4_kernels.cu engram_dequant_kernel fmt=0)
inline float fp8_e4m3fn_to_f32(uint8_t c) noexcept {
    const uint32_t sign = static_cast<uint32_t>(c & 0x80u) << 24;
    const uint32_t exp  = (c >> 3) & 0x0Fu;
    const uint32_t man  = c & 0x07u;
    uint32_t bits = 0;
    if (exp == 0x0Fu && man == 0x07u) {
        bits = sign | 0x7FC00000u;  // NaN
    } else if (exp == 0u) {
        if (man == 0u) {
            bits = sign;
        } else {
            uint32_t m = man;
            int e = -6;
            while ((m & 0x08u) == 0u) { m <<= 1; --e; }
            m &= 0x07u;
            bits = sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 20);
        }
    } else {
        bits = sign | ((exp + 120u) << 23) | (man << 20);
    }
    float f = 0.0f;
    std::memcpy(&f, &bits, 4);
    return f;
}

// OCP E8M0 scale byte -> 2^(sb - 127) (exact, matches ds4_kernels.cu engram_dequant_kernel fmt=0)
inline float e8m0_scale_to_f32(uint8_t sb) noexcept {
    if (sb == 0xFFu) {
        uint32_t nan_bits = 0x7FC00000u;
        float f = 0.0f;
        std::memcpy(&f, &nan_bits, 4);
        return f;
    }
    if (sb == 0u) return 5.877471754111438e-39f;  // 2^-127
    const uint32_t bits = static_cast<uint32_t>(sb) << 23;
    float f = 0.0f;
    std::memcpy(&f, &bits, 4);
    return f;
}

}  // namespace strata::ds4::mv
