// src/core/mongrelkv.cpp - Mindfall MongrelKV (MKKV v1/v2, MHSP v1/v2, CHSP v1/v2) adapter for Strata.
//
// Consumes canonical `<mongrelkv.h>` directly (zero duplicated wire codec code).
// Zero ggml dependency; portable C++20.

#define MONGRELKV_IMPLEMENTATION
#include <mongrelkv.h>

#include "strata/core/mongrelkv.hpp"

#include "glimmer_kv_pool.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <limits>
#include <memory>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#if defined(__unix__) || defined(__APPLE__)
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#if defined(_MSC_VER)
#include <intrin.h>
#else
#include <cpuid.h>
#endif
#elif defined(__aarch64__) && (defined(__GNUC__) || defined(__clang__))
#include <arm_neon.h>
#if defined(__linux__)
#include <sys/auxv.h>
#endif
#endif

namespace strata::core {

const char* mongrelkv_status_name(MongrelKvStatus st) noexcept {
    switch (st) {
        case MongrelKvStatus::Ok: return "ok";
        case MongrelKvStatus::Disabled: return "disabled";
        case MongrelKvStatus::InvalidRequest: return "invalid_request";
        case MongrelKvStatus::SecurityViolation: return "security_violation";
        case MongrelKvStatus::UnsupportedArchitecture: return "unsupported_architecture";
        case MongrelKvStatus::CapacityExceeded: return "capacity_exceeded";
        case MongrelKvStatus::IoError: return "io_error";
    }
    return "unknown";
}

namespace {

constexpr size_t kMaxManifestBytes = 4u * 1024u * 1024u;
constexpr uint32_t kQwen4IdxRingLen = 64u;
constexpr uint32_t kQwen4IdxBlock = 4u;

struct MkBufGuard {
    uint8_t* ptr = nullptr;
    ~MkBufGuard() { mk_free(ptr); }
    MkBufGuard() = default;
    MkBufGuard(const MkBufGuard&) = delete;
    MkBufGuard& operator=(const MkBufGuard&) = delete;
};

struct MkMkkvGuard {
    mk_mkkv_page_t page{};
    ~MkMkkvGuard() { mk_mkkv_page_free(&page); }
    MkMkkvGuard() = default;
    MkMkkvGuard(const MkMkkvGuard&) = delete;
    MkMkkvGuard& operator=(const MkMkkvGuard&) = delete;
};

constexpr uint8_t kMkScopeGenericGlobal = 8u;
constexpr uint16_t kMkGenericGlobalMaxLayers = 64u;

mk_status_t validate_mkkv_tensor_raw_compat(const uint8_t* data,
                                            size_t data_len,
                                            const uint8_t* scales_f16,
                                            size_t scales_len,
                                            mk_mkkv_quant_t quant,
                                            size_t n_elements) noexcept {
    if (quant == MK_MKKV_QUANT_BF16) {
        if (scales_len != 0u || data_len != n_elements * 2u) return MK_ERR_BAD_HEADER;
        for (size_t i = 0u; i < n_elements; ++i) {
            const uint16_t bits = static_cast<uint16_t>(data[i * 2u]) |
                                  (static_cast<uint16_t>(data[i * 2u + 1u]) << 8u);
            if ((bits & 0x7F80u) == 0x7F80u) return MK_ERR_NON_FINITE;
        }
        return MK_OK;
    }
    if ((n_elements % 32u) != 0u) return MK_ERR_BAD_HEADER;
    const size_t n_groups = n_elements / 32u;
    if (scales_len != n_groups * 2u) return MK_ERR_BAD_HEADER;
    if (quant == MK_MKKV_QUANT_INT8_G32) {
        if (data_len != n_elements) return MK_ERR_BAD_HEADER;
        for (size_t g = 0u; g < n_groups; ++g) {
            const uint16_t sb = static_cast<uint16_t>(scales_f16[g * 2u]) |
                                (static_cast<uint16_t>(scales_f16[g * 2u + 1u]) << 8u);
            if ((sb & 0x7C00u) == 0x7C00u) return MK_ERR_NON_FINITE;
            if ((sb & 0x8000u) != 0u) return MK_ERR_BAD_QUANT;
            const int8_t* q = reinterpret_cast<const int8_t*>(data + g * 32u);
            for (size_t j = 0u; j < 32u; ++j) {
                if (q[j] == -128) return MK_ERR_BAD_QUANT;
                if (sb == 0u && q[j] != 0) return MK_ERR_BAD_QUANT;
            }
        }
        return MK_OK;
    }
    if (quant == MK_MKKV_QUANT_INT4_G32) {
        if (data_len != n_elements / 2u) return MK_ERR_BAD_HEADER;
        for (size_t g = 0u; g < n_groups; ++g) {
            const uint16_t sb = static_cast<uint16_t>(scales_f16[g * 2u]) |
                                (static_cast<uint16_t>(scales_f16[g * 2u + 1u]) << 8u);
            if ((sb & 0x7C00u) == 0x7C00u) return MK_ERR_NON_FINITE;
        }
        return MK_OK;
    }
    return MK_ERR_BAD_QUANT;
}

mk_status_t mk_mkkv_parse_compat(const uint8_t* data,
                                 size_t len,
                                 int strict_bolt_geometry,
                                 mk_mkkv_page_t* out) noexcept {
    if (out != nullptr) std::memset(out, 0, sizeof(*out));
    if (data == nullptr || out == nullptr) return MK_ERR_INVALID_ARG;
    if (len < MK_MKKV_HEADER_BYTES || std::memcmp(data, "MKKV", 4u) != 0 ||
        data[6u] != kMkScopeGenericGlobal) {
        return mk_mkkv_parse(data, len, strict_bolt_geometry, out);
    }
    size_t max_blob_bytes = static_cast<size_t>(1024ull * 1024ull * 1024ull);
    uint64_t max_decoded_bytes = 4ull * 1024ull * 1024ull * 1024ull;
#ifdef MK_MAX_DECODED_BYTES
    {
        size_t mb = 0u, md = 0u;
        mk_status_t lst = mk_resolve_max_page_bytes(&mb);
        if (lst != MK_OK) return lst;
        lst = mk_resolve_max_decoded_bytes(&md);
        if (lst != MK_OK) return lst;
        max_blob_bytes = mb;
        max_decoded_bytes = static_cast<uint64_t>(md);
    }
#endif
    if (len > max_blob_bytes) return MK_ERR_SIZE_LIMIT;
    if (strict_bolt_geometry != 0) return MK_ERR_BAD_HEADER;

    const auto rd16 = [](const uint8_t* p) noexcept -> uint16_t {
        return static_cast<uint16_t>(static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8u));
    };
    const auto rd32 = [](const uint8_t* p) noexcept -> uint32_t {
        return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8u) |
               (static_cast<uint32_t>(p[2]) << 16u) | (static_cast<uint32_t>(p[3]) << 24u);
    };

    const uint16_t version = rd16(data + 4u);
    const uint8_t quant_byte = data[7u];
    const uint16_t group_size = rd16(data + 8u);
    const uint16_t n_kv_heads = rd16(data + 10u);
    const uint32_t n_tokens = rd32(data + 12u);
    const uint16_t n_layers = rd16(data + 16u);
    const uint16_t flags = rd16(data + 18u);

    if (flags != 0u) return MK_ERR_BAD_FLAGS;
    if (n_tokens == 0u || n_kv_heads == 0u) return MK_ERR_BAD_HEADER;
    if (n_layers == 0u || n_layers > kMkGenericGlobalMaxLayers) return MK_ERR_BAD_HEADER;

    mk_mkkv_quant_t page_quant = MK_MKKV_QUANT_BF16;
    uint8_t is_mixed_v2 = 0u;
    size_t desc_bytes = 0u;
    if (version == MK_MKKV_VERSION_V1) {
        if (quant_byte == 0u) page_quant = MK_MKKV_QUANT_BF16;
        else if (quant_byte == 1u) page_quant = MK_MKKV_QUANT_INT8_G32;
        else if (quant_byte == 2u) page_quant = MK_MKKV_QUANT_INT4_G32;
        else return MK_ERR_BAD_QUANT;
        const uint16_t exp_gs = (page_quant == MK_MKKV_QUANT_BF16) ? 0u : MK_MKKV_GROUP_SIZE;
        if (group_size != exp_gs) return MK_ERR_BAD_HEADER;
        desc_bytes = MK_MKKV_V1_LAYER_DESC_BYTES;
    } else if (version == MK_MKKV_VERSION_V2) {
        if (quant_byte != MK_MKKV_QUANT_MIXED_V2) return MK_ERR_BAD_QUANT;
        if (group_size != 0u) return MK_ERR_BAD_HEADER;
        is_mixed_v2 = 1u;
        desc_bytes = MK_MKKV_V2_LAYER_DESC_BYTES;
    } else {
        return MK_ERR_UNSUPPORTED_VERSION;
    }

    auto* layers = static_cast<mk_mkkv_layer_view_t*>(
        std::calloc(n_layers, sizeof(mk_mkkv_layer_view_t)));
    if (layers == nullptr) return MK_ERR_ALLOC;

    size_t pos = MK_MKKV_HEADER_BYTES;
    uint64_t expanded_fp32_bytes = 0u;
    uint16_t prev_lid = 0u;
    for (uint16_t i = 0u; i < n_layers; ++i) {
        if (desc_bytes > len - pos) {
            std::free(layers);
            return MK_ERR_TRUNCATED;
        }
        const uint8_t* d = data + pos;
        pos += desc_bytes;

        const uint16_t lid = rd16(d);
        const uint16_t head_dim = rd16(d + 2u);
        if (i > 0u && lid <= prev_lid) {
            std::free(layers);
            return MK_ERR_BAD_HEADER;
        }
        prev_lid = lid;
        if (head_dim == 0u) {
            std::free(layers);
            return MK_ERR_BAD_HEADER;
        }

        mk_mkkv_quant_t lq = page_quant;
        uint32_t k_len = 0u, v_len = 0u, ks_len = 0u, vs_len = 0u;
        if (version == MK_MKKV_VERSION_V1) {
            if (d[4u] != 1u) {
                std::free(layers);
                return MK_ERR_BAD_HEADER;
            }
            if (d[5u] != 0u) {
                std::free(layers);
                return MK_ERR_BAD_FLAGS;
            }
            k_len = rd32(d + 6u);
            v_len = rd32(d + 10u);
            ks_len = rd32(d + 14u);
            vs_len = rd32(d + 18u);
        } else {
            if (d[4u] == 1u) lq = MK_MKKV_QUANT_BF16;
            else if (d[4u] == 2u) lq = MK_MKKV_QUANT_INT8_G32;
            else if (d[4u] == 3u) lq = MK_MKKV_QUANT_INT4_G32;
            else {
                std::free(layers);
                return MK_ERR_BAD_QUANT;
            }
            const uint8_t exp_gs = (lq == MK_MKKV_QUANT_BF16) ? 0u : static_cast<uint8_t>(MK_MKKV_GROUP_SIZE);
            if (d[5u] != exp_gs) {
                std::free(layers);
                return MK_ERR_BAD_HEADER;
            }
            if (d[6u] != 0u || d[7u] != 0u) {
                std::free(layers);
                return MK_ERR_BAD_FLAGS;
            }
            k_len = rd32(d + 8u);
            v_len = rd32(d + 12u);
            ks_len = rd32(d + 16u);
            vs_len = rd32(d + 20u);
        }

        const uint64_t n_el64 = static_cast<uint64_t>(n_tokens) * n_kv_heads * head_dim;
        if (n_el64 == 0u || n_el64 > max_decoded_bytes / 8u) {
            std::free(layers);
            return MK_ERR_SIZE_LIMIT;
        }
        const uint64_t layer_fp32 = n_el64 * 8u;
        if (layer_fp32 > max_decoded_bytes - expanded_fp32_bytes) {
            std::free(layers);
            return MK_ERR_SIZE_LIMIT;
        }
        expanded_fp32_bytes += layer_fp32;
        const size_t n_el = static_cast<size_t>(n_el64);
        size_t exp_dlen = 0u;
        size_t exp_slen = 0u;
        if (lq == MK_MKKV_QUANT_BF16) {
            exp_dlen = n_el * 2u;
            exp_slen = 0u;
        } else {
            if ((head_dim % 32u) != 0u) {
                std::free(layers);
                return MK_ERR_BAD_HEADER;
            }
            exp_slen = (n_el / 32u) * 2u;
            if (lq == MK_MKKV_QUANT_INT8_G32) {
                exp_dlen = n_el;
            } else {
                if ((n_el % 2u) != 0u) {
                    std::free(layers);
                    return MK_ERR_BAD_HEADER;
                }
                exp_dlen = n_el / 2u;
            }
        }
        if (k_len != exp_dlen || v_len != exp_dlen || ks_len != exp_slen || vs_len != exp_slen) {
            std::free(layers);
            return MK_ERR_BAD_HEADER;
        }
        const size_t need = exp_dlen * 2u + exp_slen * 2u;
        if (need > len - pos) {
            std::free(layers);
            return MK_ERR_TRUNCATED;
        }
        const uint8_t* k_ptr = data + pos;
        pos += exp_dlen;
        const uint8_t* v_ptr = data + pos;
        pos += exp_dlen;
        const uint8_t* ks_ptr = exp_slen ? (data + pos) : nullptr;
        pos += exp_slen;
        const uint8_t* vs_ptr = exp_slen ? (data + pos) : nullptr;
        pos += exp_slen;

        const mk_status_t kst = validate_mkkv_tensor_raw_compat(k_ptr, exp_dlen, ks_ptr, exp_slen, lq, n_el);
        if (kst != MK_OK) {
            std::free(layers);
            return kst;
        }
        const mk_status_t vst = validate_mkkv_tensor_raw_compat(v_ptr, exp_dlen, vs_ptr, exp_slen, lq, n_el);
        if (vst != MK_OK) {
            std::free(layers);
            return vst;
        }

        layers[i].layer_id = lid;
        layers[i].head_dim = head_dim;
        layers[i].is_global = 1u;
        layers[i].quant = lq;
        layers[i].k_data = k_ptr;
        layers[i].k_data_len = exp_dlen;
        layers[i].v_data = v_ptr;
        layers[i].v_data_len = exp_dlen;
        layers[i].k_scales_f16 = ks_ptr;
        layers[i].k_scales_len = exp_slen;
        layers[i].v_scales_f16 = vs_ptr;
        layers[i].v_scales_len = exp_slen;
    }

    if (pos != len) {
        std::free(layers);
        return MK_ERR_TRAILING_BYTES;
    }

    out->version = version;
    out->scope = static_cast<mk_mkkv_scope_t>(kMkScopeGenericGlobal);
    out->page_quant = page_quant;
    out->group_size = group_size;
    out->n_kv_heads = n_kv_heads;
    out->n_tokens = n_tokens;
    out->n_layers = n_layers;
    out->is_mixed_v2 = is_mixed_v2;
    out->layers = layers;
    return MK_OK;
}

struct MkMhspGuard {
    mk_mhsp_page_t page{};
    ~MkMhspGuard() { mk_mhsp_page_free(&page); }
    MkMhspGuard() = default;
    MkMhspGuard(const MkMhspGuard&) = delete;
    MkMhspGuard& operator=(const MkMhspGuard&) = delete;
};

struct MkChspGuard {
    mk_chsp_page_t page{};
    ~MkChspGuard() { mk_chsp_page_free(&page); }
    MkChspGuard() = default;
    MkChspGuard(const MkChspGuard&) = delete;
    MkChspGuard& operator=(const MkChspGuard&) = delete;
};

struct MkManifestGuard {
    mk_manifest_t manifest{};
    bool active = false;
    ~MkManifestGuard() {
        if (active) mk_manifest_free(&manifest);
    }
    MkManifestGuard() = default;
    MkManifestGuard(const MkManifestGuard&) = delete;
    MkManifestGuard& operator=(const MkManifestGuard&) = delete;
};

struct JoinAll {
    std::vector<std::thread>& threads;
    ~JoinAll() noexcept {
        for (auto& t : threads) {
            if (t.joinable()) t.join();
        }
    }
};

void secure_zero(void* ptr, size_t len) noexcept {
    volatile uint8_t* p = static_cast<volatile uint8_t*>(ptr);
    for (size_t i = 0; i < len; ++i) p[i] = 0u;
}

inline uint32_t read_u32_le(const uint8_t* p) noexcept {
    if constexpr (std::endian::native == std::endian::little) {
        uint32_t v = 0;
        std::memcpy(&v, p, sizeof(v));
        return v;
    } else {
        return static_cast<uint32_t>(p[0]) |
               (static_cast<uint32_t>(p[1]) << 8) |
               (static_cast<uint32_t>(p[2]) << 16) |
               (static_cast<uint32_t>(p[3]) << 24);
    }
}

inline uint32_t read_u32_be(const uint8_t* p) noexcept {
    return (static_cast<uint32_t>(p[0]) << 24) |
           (static_cast<uint32_t>(p[1]) << 16) |
           (static_cast<uint32_t>(p[2]) << 8) |
           static_cast<uint32_t>(p[3]);
}

// ---- Fast IEEE 802.3 CRC32 (reflected polynomial 0xEDB88320; NEVER Castagnoli!) ----

constexpr std::array<std::array<uint32_t, 256>, 8> make_crc32_tables() noexcept {
    std::array<std::array<uint32_t, 256>, 8> t{};
    for (uint32_t i = 0; i < 256u; ++i) {
        uint32_t c = i;
        for (int b = 0; b < 8; ++b) {
            c = (c & 1u) ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
        }
        t[0][i] = c;
    }
    for (size_t k = 1; k < 8u; ++k) {
        for (uint32_t i = 0; i < 256u; ++i) {
            const uint32_t prev = t[k - 1u][i];
            t[k][i] = (prev >> 8) ^ t[0][prev & 0xFFu];
        }
    }
    return t;
}

inline constexpr auto kCrc32Tables = make_crc32_tables();

uint32_t crc32_slice8_update(uint32_t crc, const uint8_t* data, size_t len) noexcept {
    if (!data || len == 0u) return crc;
    uint32_t c = crc ^ 0xFFFFFFFFu;
    const uint8_t* p = data;
    while (len >= 8u) {
        const uint32_t lo = read_u32_le(p) ^ c;
        const uint32_t hi = read_u32_le(p + 4u);
        c = kCrc32Tables[7][lo & 0xFFu] ^
            kCrc32Tables[6][(lo >> 8) & 0xFFu] ^
            kCrc32Tables[5][(lo >> 16) & 0xFFu] ^
            kCrc32Tables[4][lo >> 24] ^
            kCrc32Tables[3][hi & 0xFFu] ^
            kCrc32Tables[2][(hi >> 8) & 0xFFu] ^
            kCrc32Tables[1][(hi >> 16) & 0xFFu] ^
            kCrc32Tables[0][hi >> 24];
        p += 8u;
        len -= 8u;
    }
    while (len > 0u) {
        c = kCrc32Tables[0][(c ^ *p++) & 0xFFu] ^ (c >> 8);
        --len;
    }
    return c ^ 0xFFFFFFFFu;
}

#if defined(__x86_64__) || defined(_M_X64)
struct X86CpuFeatures {
    bool sha_ni = false;
    bool pclmul_sse41 = false;
    bool f16c_avx = false;
};

X86CpuFeatures detect_x86_features() noexcept {
    X86CpuFeatures f{};
    unsigned int eax0 = 0;
    unsigned int eax1 = 0, ebx1 = 0, ecx1 = 0, edx1 = 0;
    unsigned int eax7 = 0, ebx7 = 0, ecx7 = 0, edx7 = 0;
#if defined(_MSC_VER)
    int regs[4] = {0, 0, 0, 0};
    __cpuid(regs, 0);
    eax0 = static_cast<unsigned int>(regs[0]);
    if (eax0 >= 1u) {
        __cpuid(regs, 1);
        eax1 = static_cast<unsigned int>(regs[0]);
        ebx1 = static_cast<unsigned int>(regs[1]);
        ecx1 = static_cast<unsigned int>(regs[2]);
        edx1 = static_cast<unsigned int>(regs[3]);
    }
    if (eax0 >= 7u) {
        __cpuidex(regs, 7, 0);
        eax7 = static_cast<unsigned int>(regs[0]);
        ebx7 = static_cast<unsigned int>(regs[1]);
        ecx7 = static_cast<unsigned int>(regs[2]);
        edx7 = static_cast<unsigned int>(regs[3]);
    }
#else
    eax0 = __get_cpuid_max(0u, nullptr);
    if (eax0 >= 1u) {
        __cpuid(1u, eax1, ebx1, ecx1, edx1);
    }
    if (eax0 >= 7u) {
        __cpuid_count(7u, 0u, eax7, ebx7, ecx7, edx7);
    }
#endif
    (void) eax1; (void) ebx1; (void) edx1;
    (void) eax7; (void) ecx7; (void) edx7;
    const bool has_pclmul = (ecx1 & (1u << 1)) != 0u;
    const bool has_ssse3  = (ecx1 & (1u << 9)) != 0u;
    const bool has_sse41  = (ecx1 & (1u << 19)) != 0u;
    const bool has_osxsave = (ecx1 & (1u << 27)) != 0u;
    const bool has_avx    = (ecx1 & (1u << 28)) != 0u;
    const bool has_f16c   = (ecx1 & (1u << 29)) != 0u;
    const bool has_sha    = (ebx7 & (1u << 29)) != 0u;

    f.sha_ni = has_sha && has_ssse3 && has_sse41;
    f.pclmul_sse41 = has_pclmul && has_sse41;
    if (has_osxsave && has_avx && has_f16c && has_sse41) {
        uint64_t xcr0 = 0;
#if defined(_MSC_VER)
        xcr0 = _xgetbv(0);
#else
        uint32_t xlo = 0, xhi = 0;
        __asm__ volatile("xgetbv" : "=a"(xlo), "=d"(xhi) : "c"(0u));
        xcr0 = (static_cast<uint64_t>(xhi) << 32) | xlo;
#endif
        f.f16c_avx = ((xcr0 & 0x6u) == 0x6u);
    }
    return f;
}

const X86CpuFeatures& x86_features() noexcept {
    static const X86CpuFeatures feats = detect_x86_features();
    return feats;
}

// IEEE 802.3 reflected CRC32 folding via PCLMULQDQ (Intel whitepaper constants for poly 0xEDB88320).
#if defined(__GNUC__) || defined(__clang__)
__attribute__((noinline, target("pclmul,sse4.1")))
#endif
uint32_t crc32_pclmul_update(uint32_t crc, const uint8_t* data, size_t len) noexcept {
    if (!data || len == 0u) return crc;
    if (len < 64u) return crc32_slice8_update(crc, data, len);

    const uint8_t* p = data;
    uint32_t c = crc ^ 0xFFFFFFFFu;

    // Align to 16 bytes for clean cache-line loads when enough bytes remain.
    const uintptr_t misalign = reinterpret_cast<uintptr_t>(p) & 15u;
    if (misalign != 0u && len >= 64u + (16u - misalign)) {
        size_t head = 16u - misalign;
        len -= head;
        while (head-- > 0u) {
            c = kCrc32Tables[0][(c ^ *p++) & 0xFFu] ^ (c >> 8);
        }
    }

    const __m128i rk12 = _mm_set_epi64x(
        static_cast<long long>(0x1c6e41596ULL), static_cast<long long>(0x154442bd4ULL));
    const __m128i rk34 = _mm_set_epi64x(
        static_cast<long long>(0x0ccaa009eULL), static_cast<long long>(0x1751997d0ULL));
    const __m128i rk45 = _mm_set_epi64x(
        static_cast<long long>(0x163cd6124ULL), static_cast<long long>(0x0ccaa009eULL));
    const __m128i rmp = _mm_set_epi64x(
        static_cast<long long>(0x1db710641ULL), static_cast<long long>(0x1f7011641ULL));

#define MK_FOLD128(X, RK)                                                 \
    _mm_xor_si128(_mm_clmulepi64_si128((X), (RK), 0x00),                  \
                  _mm_clmulepi64_si128((X), (RK), 0x11))

    __m128i x0 = _mm_xor_si128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 0)),
                               _mm_cvtsi32_si128(static_cast<int>(c)));
    __m128i x1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 16));
    __m128i x2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 32));
    __m128i x3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 48));
    p += 64u;
    len -= 64u;

    while (len >= 64u) {
        x0 = _mm_xor_si128(MK_FOLD128(x0, rk12), _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 0)));
        x1 = _mm_xor_si128(MK_FOLD128(x1, rk12), _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 16)));
        x2 = _mm_xor_si128(MK_FOLD128(x2, rk12), _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 32)));
        x3 = _mm_xor_si128(MK_FOLD128(x3, rk12), _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 48)));
        p += 64u;
        len -= 64u;
    }

    x1 = _mm_xor_si128(x1, MK_FOLD128(x0, rk34));
    x2 = _mm_xor_si128(x2, MK_FOLD128(x1, rk34));
    x3 = _mm_xor_si128(x3, MK_FOLD128(x2, rk34));

    while (len >= 16u) {
        x3 = _mm_xor_si128(MK_FOLD128(x3, rk34), _mm_loadu_si128(reinterpret_cast<const __m128i*>(p)));
        p += 16u;
        len -= 16u;
    }
#undef MK_FOLD128

    const __m128i mask32 = _mm_set_epi32(0, 0, 0, static_cast<int>(0xFFFFFFFFu));
    const __m128i t = _mm_xor_si128(_mm_clmulepi64_si128(x3, rk34, 0x10), _mm_srli_si128(x3, 8));
    const __m128i t2 = _mm_xor_si128(_mm_clmulepi64_si128(_mm_and_si128(t, mask32), rk45, 0x10),
                                     _mm_srli_si128(t, 4));
    const __m128i b1 = _mm_clmulepi64_si128(_mm_and_si128(t2, mask32), rmp, 0x00);
    const __m128i b2 = _mm_clmulepi64_si128(_mm_and_si128(b1, mask32), rmp, 0x10);
    const uint32_t reduced = static_cast<uint32_t>(_mm_extract_epi32(_mm_xor_si128(t2, b2), 1));
    const uint32_t out_crc = reduced ^ 0xFFFFFFFFu;
    return len > 0u ? crc32_slice8_update(out_crc, p, len) : out_crc;
}
#elif defined(__aarch64__) && (defined(__GNUC__) || defined(__clang__))
struct Arm64CpuFeatures {
    bool sha2 = false;
    bool crc32 = false;
};

Arm64CpuFeatures detect_arm64_features() noexcept {
    Arm64CpuFeatures f{};
#if defined(__ARM_FEATURE_SHA2)
    f.sha2 = true;
#elif defined(__linux__)
    f.sha2 = (::getauxval(AT_HWCAP) & (1UL << 6)) != 0UL;
#elif defined(__APPLE__)
    f.sha2 = true;
#endif
#if defined(__ARM_FEATURE_CRC32)
    f.crc32 = true;
#elif defined(__linux__)
    f.crc32 = (::getauxval(AT_HWCAP) & (1UL << 7)) != 0UL;
#elif defined(__APPLE__)
    f.crc32 = true;
#endif
    return f;
}

const Arm64CpuFeatures& arm64_features() noexcept {
    static const Arm64CpuFeatures feats = detect_arm64_features();
    return feats;
}

// IEEE 802.3 hardware CRC32 instructions on ARM64 (crc32x/w/h/b — NEVER crc32c*).
#if !defined(__ARM_FEATURE_CRC32)
__attribute__((noinline, target("+crc")))
#endif
uint32_t crc32_arm64_hw_update(uint32_t crc, const uint8_t* data, size_t len) noexcept {
    if (!data || len == 0u) return crc;
    uint32_t c = crc ^ 0xFFFFFFFFu;
    const uint8_t* p = data;
    while (len >= 8u) {
        uint64_t v = 0;
        std::memcpy(&v, p, sizeof(v));
        __asm__("crc32x %w0, %w0, %x1" : "+r"(c) : "r"(v));
        p += 8u;
        len -= 8u;
    }
    if (len >= 4u) {
        uint32_t v = 0;
        std::memcpy(&v, p, sizeof(v));
        __asm__("crc32w %w0, %w0, %w1" : "+r"(c) : "r"(v));
        p += 4u;
        len -= 4u;
    }
    if (len >= 2u) {
        uint16_t v = 0;
        std::memcpy(&v, p, sizeof(v));
        __asm__("crc32h %w0, %w0, %w1" : "+r"(c) : "r"(static_cast<uint32_t>(v)));
        p += 2u;
        len -= 2u;
    }
    if (len > 0u) {
        __asm__("crc32b %w0, %w0, %w1" : "+r"(c) : "r"(static_cast<uint32_t>(*p)));
    }
    return c ^ 0xFFFFFFFFu;
}
#endif

// ---- Fast FIPS 180-4 SHA-256 (x86_64 SHA-NI / ARM64 SHA2 / portable scalar) ----

alignas(16) constexpr uint32_t kSha256K[64] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u,
    0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u,
    0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu,
    0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u,
    0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u,
    0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u,
    0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u,
    0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
    0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u,
};

inline uint32_t rotr32(uint32_t x, unsigned int n) noexcept {
    return (x >> n) | (x << (32u - n));
}

void sha256_blocks_scalar(uint32_t state[8], const uint8_t* data, size_t nblocks) noexcept {
    for (size_t blk = 0; blk < nblocks; ++blk, data += 64u) {
        uint32_t w[64];
        for (unsigned int i = 0; i < 16u; ++i) {
            w[i] = read_u32_be(data + i * 4u);
        }
        for (unsigned int i = 16u; i < 64u; ++i) {
            const uint32_t s0 = rotr32(w[i - 15u], 7u) ^ rotr32(w[i - 15u], 18u) ^ (w[i - 15u] >> 3u);
            const uint32_t s1 = rotr32(w[i - 2u], 17u) ^ rotr32(w[i - 2u], 19u) ^ (w[i - 2u] >> 10u);
            w[i] = w[i - 16u] + s0 + w[i - 7u] + s1;
        }
        uint32_t a = state[0], b = state[1], c = state[2], d = state[3];
        uint32_t e = state[4], f = state[5], g = state[6], h = state[7];
        for (unsigned int i = 0; i < 64u; ++i) {
            const uint32_t S1 = rotr32(e, 6u) ^ rotr32(e, 11u) ^ rotr32(e, 25u);
            const uint32_t ch = (e & f) ^ ((~e) & g);
            const uint32_t temp1 = h + S1 + ch + kSha256K[i] + w[i];
            const uint32_t S0 = rotr32(a, 2u) ^ rotr32(a, 13u) ^ rotr32(a, 22u);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t temp2 = S0 + maj;
            h = g; g = f; f = e; e = d + temp1;
            d = c; c = b; b = a; a = temp1 + temp2;
        }
        state[0] += a; state[1] += b; state[2] += c; state[3] += d;
        state[4] += e; state[5] += f; state[6] += g; state[7] += h;
    }
}

#if defined(__x86_64__) || defined(_M_X64)
#if defined(__GNUC__) || defined(__clang__)
__attribute__((noinline, target("sha,sse4.1")))
#endif
void sha256_blocks_x86_shani(uint32_t state[8], const uint8_t* data, size_t nblocks) noexcept {
    const __m128i SHUF_MASK = _mm_set_epi64x(
        static_cast<long long>(0x0c0d0e0f08090a0bULL),
        static_cast<long long>(0x0405060700010203ULL));

    // Load state[0..7] = (A,B,C,D,E,F,G,H) into STATE0 = [A,B,E,F], STATE1 = [C,D,G,H].
    __m128i tmp = _mm_loadu_si128(reinterpret_cast<const __m128i*>(state));
    __m128i state1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(state + 4));
    tmp = _mm_shuffle_epi32(tmp, 0xB1);
    state1 = _mm_shuffle_epi32(state1, 0x1B);
    __m128i state0 = _mm_alignr_epi8(tmp, state1, 8);
    state1 = _mm_blend_epi16(state1, tmp, 0xF0);

    for (size_t blk = 0; blk < nblocks; ++blk, data += 64u) {
        const __m128i abef_save = state0;
        const __m128i cdgh_save = state1;

        __m128i msg0 = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(data + 0)), SHUF_MASK);
        __m128i msg = _mm_add_epi32(msg0, _mm_loadu_si128(reinterpret_cast<const __m128i*>(kSha256K + 0)));
        state1 = _mm_sha256rnds2_epu32(state1, state0, msg);
        msg = _mm_shuffle_epi32(msg, 0x0E);
        state0 = _mm_sha256rnds2_epu32(state0, state1, msg);

        __m128i msg1 = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(data + 16)), SHUF_MASK);
        msg = _mm_add_epi32(msg1, _mm_loadu_si128(reinterpret_cast<const __m128i*>(kSha256K + 4)));
        state1 = _mm_sha256rnds2_epu32(state1, state0, msg);
        msg = _mm_shuffle_epi32(msg, 0x0E);
        state0 = _mm_sha256rnds2_epu32(state0, state1, msg);
        msg0 = _mm_sha256msg1_epu32(msg0, msg1);

        __m128i msg2 = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(data + 32)), SHUF_MASK);
        msg = _mm_add_epi32(msg2, _mm_loadu_si128(reinterpret_cast<const __m128i*>(kSha256K + 8)));
        state1 = _mm_sha256rnds2_epu32(state1, state0, msg);
        msg = _mm_shuffle_epi32(msg, 0x0E);
        state0 = _mm_sha256rnds2_epu32(state0, state1, msg);
        msg1 = _mm_sha256msg1_epu32(msg1, msg2);

        __m128i msg3 = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(data + 48)), SHUF_MASK);
        msg = _mm_add_epi32(msg3, _mm_loadu_si128(reinterpret_cast<const __m128i*>(kSha256K + 12)));
        state1 = _mm_sha256rnds2_epu32(state1, state0, msg);
        tmp = _mm_alignr_epi8(msg3, msg2, 4);
        msg0 = _mm_add_epi32(msg0, tmp);
        msg0 = _mm_sha256msg2_epu32(msg0, msg3);
        msg = _mm_shuffle_epi32(msg, 0x0E);
        state0 = _mm_sha256rnds2_epu32(state0, state1, msg);
        msg2 = _mm_sha256msg1_epu32(msg2, msg3);

#define MK_SHANI_STEP_MID(MA, MB, MD, R)                                                     \
        do {                                                                                 \
            msg = _mm_add_epi32((MA), _mm_loadu_si128(reinterpret_cast<const __m128i*>(kSha256K + (R)))); \
            state1 = _mm_sha256rnds2_epu32(state1, state0, msg);                             \
            tmp = _mm_alignr_epi8((MA), (MD), 4);                                            \
            (MB) = _mm_add_epi32((MB), tmp);                                                 \
            (MB) = _mm_sha256msg2_epu32((MB), (MA));                                         \
            msg = _mm_shuffle_epi32(msg, 0x0E);                                              \
            state0 = _mm_sha256rnds2_epu32(state0, state1, msg);                             \
            (MD) = _mm_sha256msg1_epu32((MD), (MA));                                         \
        } while (0)

        MK_SHANI_STEP_MID(msg0, msg1, msg3, 16u);
        MK_SHANI_STEP_MID(msg1, msg2, msg0, 20u);
        MK_SHANI_STEP_MID(msg2, msg3, msg1, 24u);
        MK_SHANI_STEP_MID(msg3, msg0, msg2, 28u);
        MK_SHANI_STEP_MID(msg0, msg1, msg3, 32u);
        MK_SHANI_STEP_MID(msg1, msg2, msg0, 36u);
        MK_SHANI_STEP_MID(msg2, msg3, msg1, 40u);
        MK_SHANI_STEP_MID(msg3, msg0, msg2, 44u);
        MK_SHANI_STEP_MID(msg0, msg1, msg3, 48u);
#undef MK_SHANI_STEP_MID

        // Rounds 52-55
        msg = _mm_add_epi32(msg1, _mm_loadu_si128(reinterpret_cast<const __m128i*>(kSha256K + 52)));
        state1 = _mm_sha256rnds2_epu32(state1, state0, msg);
        tmp = _mm_alignr_epi8(msg1, msg0, 4);
        msg2 = _mm_add_epi32(msg2, tmp);
        msg2 = _mm_sha256msg2_epu32(msg2, msg1);
        msg = _mm_shuffle_epi32(msg, 0x0E);
        state0 = _mm_sha256rnds2_epu32(state0, state1, msg);

        // Rounds 56-59
        msg = _mm_add_epi32(msg2, _mm_loadu_si128(reinterpret_cast<const __m128i*>(kSha256K + 56)));
        state1 = _mm_sha256rnds2_epu32(state1, state0, msg);
        tmp = _mm_alignr_epi8(msg2, msg1, 4);
        msg3 = _mm_add_epi32(msg3, tmp);
        msg3 = _mm_sha256msg2_epu32(msg3, msg2);
        msg = _mm_shuffle_epi32(msg, 0x0E);
        state0 = _mm_sha256rnds2_epu32(state0, state1, msg);

        // Rounds 60-63
        msg = _mm_add_epi32(msg3, _mm_loadu_si128(reinterpret_cast<const __m128i*>(kSha256K + 60)));
        state1 = _mm_sha256rnds2_epu32(state1, state0, msg);
        msg = _mm_shuffle_epi32(msg, 0x0E);
        state0 = _mm_sha256rnds2_epu32(state0, state1, msg);

        state0 = _mm_add_epi32(state0, abef_save);
        state1 = _mm_add_epi32(state1, cdgh_save);
    }

    tmp = _mm_shuffle_epi32(state0, 0x1B);
    state1 = _mm_shuffle_epi32(state1, 0xB1);
    state0 = _mm_blend_epi16(tmp, state1, 0xF0);
    state1 = _mm_alignr_epi8(state1, tmp, 8);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(state), state0);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(state + 4), state1);
}
#elif defined(__aarch64__) && (defined(__GNUC__) || defined(__clang__))
#if !defined(__ARM_FEATURE_SHA2)
__attribute__((noinline, target("+crypto")))
#endif
void sha256_blocks_arm64_sha2(uint32_t state[8], const uint8_t* data, size_t nblocks) noexcept {
    uint32x4_t s0 = vld1q_u32(state);
    uint32x4_t s1 = vld1q_u32(state + 4);
    for (size_t blk = 0; blk < nblocks; ++blk, data += 64u) {
        const uint32x4_t s0_save = s0;
        const uint32x4_t s1_save = s1;
        uint32x4_t m0 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(data + 0)));
        uint32x4_t m1 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(data + 16)));
        uint32x4_t m2 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(data + 32)));
        uint32x4_t m3 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(data + 48)));

#define MK_ARM64_ROUND4(M, R)                                                \
        do {                                                                 \
            const uint32x4_t wk = vaddq_u32((M), vld1q_u32(kSha256K + (R))); \
            const uint32x4_t prev_s0 = s0;                                   \
            s0 = vsha256hq_u32(s0, s1, wk);                                  \
            s1 = vsha256h2q_u32(s1, prev_s0, wk);                            \
        } while (0)
#define MK_ARM64_SCHED4(MA, MB, MC, MD)                                      \
        do {                                                                 \
            (MA) = vsha256su1q_u32(vsha256su0q_u32((MA), (MB)), (MC), (MD)); \
        } while (0)

        MK_ARM64_ROUND4(m0, 0u);  MK_ARM64_SCHED4(m0, m1, m2, m3);
        MK_ARM64_ROUND4(m1, 4u);  MK_ARM64_SCHED4(m1, m2, m3, m0);
        MK_ARM64_ROUND4(m2, 8u);  MK_ARM64_SCHED4(m2, m3, m0, m1);
        MK_ARM64_ROUND4(m3, 12u); MK_ARM64_SCHED4(m3, m0, m1, m2);

        MK_ARM64_ROUND4(m0, 16u); MK_ARM64_SCHED4(m0, m1, m2, m3);
        MK_ARM64_ROUND4(m1, 20u); MK_ARM64_SCHED4(m1, m2, m3, m0);
        MK_ARM64_ROUND4(m2, 24u); MK_ARM64_SCHED4(m2, m3, m0, m1);
        MK_ARM64_ROUND4(m3, 28u); MK_ARM64_SCHED4(m3, m0, m1, m2);

        MK_ARM64_ROUND4(m0, 32u); MK_ARM64_SCHED4(m0, m1, m2, m3);
        MK_ARM64_ROUND4(m1, 36u); MK_ARM64_SCHED4(m1, m2, m3, m0);
        MK_ARM64_ROUND4(m2, 40u); MK_ARM64_SCHED4(m2, m3, m0, m1);
        MK_ARM64_ROUND4(m3, 44u); MK_ARM64_SCHED4(m3, m0, m1, m2);

        MK_ARM64_ROUND4(m0, 48u);
        MK_ARM64_ROUND4(m1, 52u);
        MK_ARM64_ROUND4(m2, 56u);
        MK_ARM64_ROUND4(m3, 60u);
#undef MK_ARM64_ROUND4
#undef MK_ARM64_SCHED4

        s0 = vaddq_u32(s0, s0_save);
        s1 = vaddq_u32(s1, s1_save);
    }
    vst1q_u32(state, s0);
    vst1q_u32(state + 4, s1);
}
#endif

void sha256_blocks_dispatch(uint32_t state[8], const uint8_t* data, size_t nblocks) noexcept {
    if (nblocks == 0u) return;
#if defined(__x86_64__) || defined(_M_X64)
    if (x86_features().sha_ni) {
        sha256_blocks_x86_shani(state, data, nblocks);
        return;
    }
#elif defined(__aarch64__) && (defined(__GNUC__) || defined(__clang__))
    if (arm64_features().sha2) {
        sha256_blocks_arm64_sha2(state, data, nblocks);
        return;
    }
#endif
    sha256_blocks_scalar(state, data, nblocks);
}

void fast_combined_page_checksum(const uint8_t* raw, size_t raw_len,
                                 const uint8_t* page, size_t page_len,
                                 uint8_t out_digest[MK_SHA256_BYTES]) noexcept {
    MongrelKvSha256 ctx;
    const uint8_t sep = (page != nullptr) ? 0x01u : 0x00u;
    if (raw != nullptr && raw_len > 0u) ctx.update(raw, raw_len);
    ctx.update(&sep, 1u);
    if (page != nullptr && page_len > 0u) ctx.update(page, page_len);
    ctx.final(out_digest);
}

mk_status_t fast_hmac_sha256(const uint8_t* key, size_t key_len,
                             const uint8_t* msg, size_t msg_len,
                             uint8_t out_mac[MK_SHA256_BYTES]) noexcept {
    if (!key || key_len == 0u || !out_mac || (!msg && msg_len > 0u)) {
        return MK_ERR_INVALID_ARG;
    }
    uint8_t k_block[64]{};
    uint8_t ipad[64]{};
    uint8_t opad[64]{};
    uint8_t inner_digest[MK_SHA256_BYTES]{};
    if (key_len > 64u) {
        mongrelkv_sha256(key, key_len, k_block);
    } else {
        std::memcpy(k_block, key, key_len);
    }
    for (size_t i = 0; i < 64u; ++i) {
        ipad[i] = static_cast<uint8_t>(k_block[i] ^ 0x36u);
        opad[i] = static_cast<uint8_t>(k_block[i] ^ 0x5Cu);
    }
    MongrelKvSha256 ctx;
    ctx.update(ipad, sizeof(ipad));
    if (msg_len > 0u) ctx.update(msg, msg_len);
    ctx.final(inner_digest);

    ctx.reset();
    ctx.update(opad, sizeof(opad));
    ctx.update(inner_digest, sizeof(inner_digest));
    ctx.final(out_mac);

    secure_zero(k_block, sizeof(k_block));
    secure_zero(ipad, sizeof(ipad));
    secure_zero(opad, sizeof(opad));
    secure_zero(inner_digest, sizeof(inner_digest));
    return MK_OK;
}

bool mk_str_ct_eq_std(const mk_str_t& s, const std::string& want) noexcept {
    if (s.len != want.size()) return false;
    if (s.len == 0u) return true;
    return s.ptr != nullptr && mk_ct_eq(s.ptr, want.data(), s.len) != 0;
}

bool mk_str_ct_eq_cstr(const mk_str_t& s, const char* want) noexcept {
    if (!want) return false;
    const size_t wlen = std::strlen(want);
    if (s.len != wlen) return false;
    if (wlen == 0u) return true;
    return s.ptr != nullptr && mk_ct_eq(s.ptr, want, wlen) != 0;
}

bool mk_str_decode_hex32_exact(const mk_str_t& s, uint8_t out[MK_SHA256_BYTES]) noexcept {
    if (!s.ptr || s.len != MK_SHA256_HEX_LEN) return false;
    char tmp[65];
    std::memcpy(tmp, s.ptr, 64u);
    tmp[64] = '\0';
    return mk_hex_decode_32(tmp, out) == MK_OK;
}

MongrelKvStatus map_mk_status(mk_status_t st) noexcept {
    switch (st) {
        case MK_OK: return MongrelKvStatus::Ok;
        case MK_ERR_CRC_MISMATCH:
        case MK_ERR_DIGEST_MISMATCH:
        case MK_ERR_HMAC_MISMATCH:
        case MK_ERR_SECURITY:
            return MongrelKvStatus::SecurityViolation;
        case MK_ERR_UNSUPPORTED:
            return MongrelKvStatus::UnsupportedArchitecture;
        case MK_ERR_UNSUPPORTED_VERSION:
            return MongrelKvStatus::InvalidRequest;
        case MK_ERR_SIZE_LIMIT:
        case MK_ERR_BUFFER_TOO_SMALL:
        case MK_ERR_ALLOC:
            return MongrelKvStatus::CapacityExceeded;
        case MK_ERR_IO:
            return MongrelKvStatus::IoError;
        default:
            return MongrelKvStatus::InvalidRequest;
    }
}

std::string to_lower_ascii(const std::string& s) {
    std::string out = s;
    for (char& c : out) {
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
    }
    return out;
}

std::string trim_lower_ascii(const std::string& s) {
    size_t lo = 0;
    size_t hi = s.size();
    while (lo < hi && (s[lo] == ' ' || s[lo] == '\t' || s[lo] == '\r' || s[lo] == '\n')) ++lo;
    while (hi > lo && (s[hi - 1] == ' ' || s[hi - 1] == '\t' || s[hi - 1] == '\r' || s[hi - 1] == '\n')) --hi;
    return to_lower_ascii(s.substr(lo, hi - lo));
}

bool has_embedded_nul(const std::string& s) noexcept {
    return s.find('\0') != std::string::npos;
}

bool validate_safe_relative_page_path(const std::string& p, std::string& err) {
    if (p.empty()) {
        err = "mongrel_kv_page_path must be non-empty";
        return false;
    }
    if (p[0] == '/' || p[0] == '~' || p.back() == '/') {
        err = "mongrel_kv_page_path must be a clean relative path without leading '/', '~', or trailing '/'";
        return false;
    }
    for (char c : p) {
        const unsigned char uc = static_cast<unsigned char>(c);
        if (uc <= 0x20u || uc == 0x7Fu || std::isspace(uc) || c == '\\') {
            err = "mongrel_kv_page_path contains forbidden whitespace, control character, or backslash";
            return false;
        }
    }
    return true;
}

bool decode_optional_fp_hex(const std::string& hex, uint8_t out[MK_SHA256_BYTES], bool& present, std::string& err) {
    present = false;
    if (hex.empty()) return true;
    const std::string norm = to_lower_ascii(hex);
    if (norm.size() != 64 || mk_hex_decode_32(norm.c_str(), out) != MK_OK) {
        err = "invalid 64-hex SHA-256 fingerprint";
        return false;
    }
    present = true;
    return true;
}

std::string strip_ext(const std::string& p) {
    const size_t slash = p.find_last_of('/');
    const size_t dot = p.find_last_of('.');
    if (dot == std::string::npos || (slash != std::string::npos && dot < slash)) return p;
    return p.substr(0, dot);
}

bool is_valid_id(const std::string& s) {
    if (s.empty() || s.size() > 128) return false;
    for (char c : s) {
        const bool ok = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
                        (c >= '0' && c <= '9') || c == '-' || c == '_' || c == '.' || c == ':';
        if (!ok) return false;
    }
    return true;
}

// ---- Strict minimal JSON parser for MongrelKV sidecar manifests ----
// Rejects duplicate JSON object keys (including \u-escaped equivalents), lone surrogates,
// unescaped control characters, trailing garbage, and non-finite numbers.

struct JsonVal {
    enum class Kind { Null, Bool, Number, String, Array, Object } kind = Kind::Null;
    bool bval = false;
    bool is_int = false;
    int64_t ival = 0;
    double nval = 0.0;
    std::string sval;
    std::vector<JsonVal> arr;
    std::vector<std::string> obj_keys;
    std::vector<JsonVal> obj_vals;

    const JsonVal* get(const char* key) const {
        if (kind != Kind::Object) return nullptr;
        for (size_t i = 0; i < obj_keys.size(); ++i) {
            if (obj_keys[i] == key) return &obj_vals[i];
        }
        return nullptr;
    }
};

struct JsonParser {
    const char* p = nullptr;
    const char* end = nullptr;
    int depth = 0;

    void ws() {
        while (p < end && (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n')) ++p;
    }

    static bool parse_hex4(const char*& q, const char* e, uint32_t& out) {
        if (e - q < 4) return false;
        uint32_t cp = 0;
        for (int i = 0; i < 4; ++i) {
            const char c = *q++;
            uint32_t d = 0;
            if (c >= '0' && c <= '9') d = static_cast<uint32_t>(c - '0');
            else if (c >= 'a' && c <= 'f') d = static_cast<uint32_t>(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') d = static_cast<uint32_t>(c - 'A' + 10);
            else return false;
            cp = (cp << 4) | d;
        }
        out = cp;
        return true;
    }

    static void append_utf8(std::string& out, uint32_t cp) {
        if (cp < 0x80u) {
            out.push_back(static_cast<char>(cp));
        } else if (cp < 0x800u) {
            out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        } else if (cp < 0x10000u) {
            out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        } else {
            out.push_back(static_cast<char>(0xF0u | (cp >> 18)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        }
    }

    bool parse_str(std::string& out) {
        ws();
        if (p >= end || *p != '"') return false;
        ++p;
        out.clear();
        while (p < end && *p != '"') {
            if (static_cast<unsigned char>(*p) < 0x20u) return false;
            if (*p == '\\') {
                ++p;
                if (p >= end) return false;
                switch (*p++) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case 'u': {
                        uint32_t cp = 0;
                        if (!parse_hex4(p, end, cp)) return false;
                        if (cp >= 0xDC00u && cp <= 0xDFFFu) return false; // lone low surrogate
                        if (cp >= 0xD800u && cp <= 0xDBFFu) {
                            if (end - p < 6 || p[0] != '\\' || p[1] != 'u') return false;
                            p += 2;
                            uint32_t lo = 0;
                            if (!parse_hex4(p, end, lo) || lo < 0xDC00u || lo > 0xDFFFu) return false;
                            cp = 0x10000u + (((cp - 0xD800u) << 10) | (lo - 0xDC00u));
                        }
                        append_utf8(out, cp);
                        break;
                    }
                    default: return false;
                }
            } else {
                out.push_back(*p++);
            }
        }
        if (p >= end || *p != '"') return false;
        ++p;
        return true;
    }

    bool parse_val(JsonVal& out) {
        if (++depth > 32) return false;
        ws();
        if (p >= end) { --depth; return false; }
        bool ok = false;
        if (*p == '{') {
            ++p;
            out = JsonVal{};
            out.kind = JsonVal::Kind::Object;
            ws();
            if (p < end && *p == '}') { ++p; ok = true; }
            else {
                for (;;) {
                    std::string key;
                    if (!parse_str(key)) break;
                    // Reject duplicate JSON object keys (including \u-escaped equivalents).
                    bool dup = false;
                    for (const auto& existing : out.obj_keys) {
                        if (existing == key) { dup = true; break; }
                    }
                    if (dup) break;
                    ws();
                    if (p >= end || *p != ':') break;
                    ++p;
                    JsonVal val;
                    if (!parse_val(val)) break;
                    out.obj_keys.push_back(std::move(key));
                    out.obj_vals.push_back(std::move(val));
                    ws();
                    if (p < end && *p == ',') { ++p; continue; }
                    if (p < end && *p == '}') { ++p; ok = true; }
                    break;
                }
            }
        } else if (*p == '[') {
            ++p;
            out = JsonVal{};
            out.kind = JsonVal::Kind::Array;
            ws();
            if (p < end && *p == ']') { ++p; ok = true; }
            else {
                for (;;) {
                    JsonVal elem;
                    if (!parse_val(elem)) break;
                    out.arr.push_back(std::move(elem));
                    ws();
                    if (p < end && *p == ',') { ++p; continue; }
                    if (p < end && *p == ']') { ++p; ok = true; }
                    break;
                }
            }
        } else if (*p == '"') {
            out = JsonVal{};
            out.kind = JsonVal::Kind::String;
            ok = parse_str(out.sval);
        } else if (end - p >= 4 && std::memcmp(p, "true", 4) == 0) {
            p += 4;
            out = JsonVal{};
            out.kind = JsonVal::Kind::Bool;
            out.bval = true;
            ok = true;
        } else if (end - p >= 5 && std::memcmp(p, "false", 5) == 0) {
            p += 5;
            out = JsonVal{};
            out.kind = JsonVal::Kind::Bool;
            out.bval = false;
            ok = true;
        } else if (end - p >= 4 && std::memcmp(p, "null", 4) == 0) {
            p += 4;
            out = JsonVal{};
            out.kind = JsonVal::Kind::Null;
            ok = true;
        } else if (*p == '-' || (*p >= '0' && *p <= '9')) {
            const char* start = p;
            bool has_frac_or_exp = false;
            if (*p == '-') ++p;
            if (p < end && *p == '0') ++p;
            else if (p < end && *p >= '1' && *p <= '9') {
                while (p < end && *p >= '0' && *p <= '9') ++p;
            } else { --depth; return false; }
            if (p < end && *p == '.') {
                has_frac_or_exp = true;
                ++p;
                if (p >= end || *p < '0' || *p > '9') { --depth; return false; }
                while (p < end && *p >= '0' && *p <= '9') ++p;
            }
            if (p < end && (*p == 'e' || *p == 'E')) {
                has_frac_or_exp = true;
                ++p;
                if (p < end && (*p == '+' || *p == '-')) ++p;
                if (p >= end || *p < '0' || *p > '9') { --depth; return false; }
                while (p < end && *p >= '0' && *p <= '9') ++p;
            }
            std::string num_s(start, static_cast<size_t>(p - start));
            char* ep = nullptr;
            out = JsonVal{};
            out.kind = JsonVal::Kind::Number;
            out.nval = std::strtod(num_s.c_str(), &ep);
            ok = (ep == num_s.c_str() + num_s.size()) && std::isfinite(out.nval);
            if (ok && !has_frac_or_exp) {
                errno = 0;
                char* iep = nullptr;
                const long long iv = std::strtoll(num_s.c_str(), &iep, 10);
                if (errno == 0 && iep == num_s.c_str() + num_s.size()) {
                    out.is_int = true;
                    out.ival = static_cast<int64_t>(iv);
                }
            }
        }
        --depth;
        return ok;
    }
};

bool parse_json_object(const uint8_t* data, size_t len, JsonVal& out) {
    JsonParser jp{reinterpret_cast<const char*>(data), reinterpret_cast<const char*>(data) + len, 0};
    if (!jp.parse_val(out)) return false;
    jp.ws();
    return jp.p == jp.end && out.kind == JsonVal::Kind::Object;
}

bool check_hex64_str(const std::string& raw, std::string& norm_out) {
    if (raw.size() != 64) return false;
    uint8_t tmp[32];
    const std::string lo = to_lower_ascii(raw);
    if (mk_hex_decode_32(lo.c_str(), tmp) != MK_OK) return false;
    norm_out = lo;
    return true;
}

bool key_in_allowlist(const std::string& key, const char* const* list, size_t n) noexcept {
    for (size_t i = 0; i < n; ++i) {
        if (key == list[i]) return true;
    }
    return false;
}

bool parse_base_fp_obj(const JsonVal& obj, bool require_schema,
                       std::string& vo_basis, bool& has_folded, bool& folded, std::string& err) {
    if (obj.kind != JsonVal::Kind::Object) {
        err = "base_fingerprint must be a JSON object";
        return false;
    }
    static constexpr const char* kBaseFpKeys[] = {
        "schema",
        "base_model_name_or_path",
        "vo_basis_sha256",
        "is_oscar_rv_folded",
        "rotation_kind",
        "rotation_layers",
        "rotation_sha256",
    };
    for (const auto& k : obj.obj_keys) {
        if (!key_in_allowlist(k, kBaseFpKeys, std::size(kBaseFpKeys))) {
            err = "base_fingerprint contains unknown field '" + k + "'";
            return false;
        }
    }
    const JsonVal* sch = obj.get("schema");
    if (!sch || sch->kind == JsonVal::Kind::Null) {
        if (require_schema) {
            err = "base_fingerprint missing required schema field";
            return false;
        }
    } else if (sch->kind != JsonVal::Kind::String ||
               (sch->sval != "mindfall.base_vo_fingerprint.v1" && sch->sval != "mindfall.base_vo_fingerprint.v2")) {
        err = "unsupported base_fingerprint schema";
        return false;
    }
    vo_basis.clear();
    if (const JsonVal* vo = obj.get("vo_basis_sha256"); vo && vo->kind != JsonVal::Kind::Null) {
        if (vo->kind != JsonVal::Kind::String || !check_hex64_str(vo->sval, vo_basis)) {
            err = "base_fingerprint.vo_basis_sha256 invalid 64-hex SHA-256";
            return false;
        }
    }
    has_folded = false;
    folded = false;
    if (const JsonVal* f = obj.get("is_oscar_rv_folded"); f && f->kind != JsonVal::Kind::Null) {
        if (f->kind != JsonVal::Kind::Bool) {
            err = "base_fingerprint.is_oscar_rv_folded must be a strict JSON boolean";
            return false;
        }
        has_folded = true;
        folded = f->bval;
    }
    if (const JsonVal* rs = obj.get("rotation_sha256"); rs && rs->kind != JsonVal::Kind::Null) {
        std::string tmp_rot;
        if (rs->kind != JsonVal::Kind::String || !check_hex64_str(rs->sval, tmp_rot)) {
            err = "base_fingerprint.rotation_sha256 invalid 64-hex SHA-256";
            return false;
        }
    }
    if (const JsonVal* rl = obj.get("rotation_layers"); rl && rl->kind != JsonVal::Kind::Null) {
        if (rl->kind != JsonVal::Kind::Array) {
            err = "base_fingerprint.rotation_layers must be an array of integers";
            return false;
        }
        for (const auto& elem : rl->arr) {
            if (elem.kind != JsonVal::Kind::Number || !elem.is_int) {
                err = "base_fingerprint.rotation_layers elements must be integers";
                return false;
            }
        }
    }
    return true;
}

bool validate_closed_manifest_schema(const JsonVal& mobj, std::string& err) {
    if (mobj.kind != JsonVal::Kind::Object) {
        err = "manifest must be a JSON object";
        return false;
    }
    static constexpr const char* kManifestAllowedKeys[] = {
        "memory_id",
        "revision_id",
        "parent_id",
        "lineage_id",
        "principal_scope",
        "policy_generation",
        "transaction_generation",
        "valid_from_ts",
        "valid_to_ts",
        "content_hash",
        "source_byte_ranges",
        "tokenizer_fingerprint",
        "token_ids",
        "byte_token_map",
        "embedder_fingerprint",
        "representation_kind",
        "model_fingerprint",
        "adapter_fingerprint",
        "layer_set",
        "shape",
        "dtype",
        "quantization",
        "position_contract",
        "payload_reference",
        "checksum",
        "manifest_hmac_hex",
        "manifest_schema",
        "ordered_revisions",
        "prefix_token_sha256",
        "n_pos",
        "tmax",
        "enable_thinking",
        "separator",
        "family",
        "question_sha256",
        "system_prompt_sha256",
        "chunk_spans",
        "rank0_chunk_id",
        "chunk_layout_unknown",
        "constituent_memory_ids",
        "captured_token_origin",
        "base_fingerprint",
    };
    static constexpr const char* kOrderedRevisionKeys[] = {
        "memory_id",
        "revision_id",
        "lineage_id",
        "content_hash",
        "valid_from_ts",
        "valid_to_ts",
        "repo_id",
    };
    static constexpr const char* kChunkSpanKeys[] = {"id", "start", "end"};

    for (const auto& k : mobj.obj_keys) {
        if (!key_in_allowlist(k, kManifestAllowedKeys, std::size(kManifestAllowedKeys))) {
            err = "manifest contains unknown / unsigned top-level field '" + k + "'";
            return false;
        }
    }
    if (const JsonVal* revs = mobj.get("ordered_revisions"); revs && revs->kind != JsonVal::Kind::Null) {
        if (revs->kind != JsonVal::Kind::Array) {
            err = "manifest.ordered_revisions must be a JSON array";
            return false;
        }
        for (const auto& item : revs->arr) {
            if (item.kind != JsonVal::Kind::Object) {
                err = "manifest.ordered_revisions entries must be JSON objects";
                return false;
            }
            for (const auto& rk : item.obj_keys) {
                if (!key_in_allowlist(rk, kOrderedRevisionKeys, std::size(kOrderedRevisionKeys))) {
                    err = "manifest.ordered_revisions entry contains unknown key '" + rk + "'";
                    return false;
                }
            }
        }
    }
    if (const JsonVal* spans = mobj.get("chunk_spans"); spans && spans->kind != JsonVal::Kind::Null) {
        if (spans->kind != JsonVal::Kind::Array) {
            err = "manifest.chunk_spans must be a JSON array";
            return false;
        }
        for (const auto& item : spans->arr) {
            if (item.kind != JsonVal::Kind::Object) {
                err = "manifest.chunk_spans entries must be JSON objects";
                return false;
            }
            for (const auto& sk : item.obj_keys) {
                if (!key_in_allowlist(sk, kChunkSpanKeys, std::size(kChunkSpanKeys))) {
                    err = "manifest.chunk_spans entry contains unknown key '" + sk + "'";
                    return false;
                }
            }
        }
    }
    return true;
}

MongrelKvFormat detect_format_magic(const uint8_t* data, size_t len) noexcept {
    if (len < 4) return MongrelKvFormat::Unknown;
    if (std::memcmp(data, "MKKV", 4) == 0) return MongrelKvFormat::Mkkv;
    if (std::memcmp(data, "MHSP", 4) == 0) return MongrelKvFormat::Mhsp;
    if (std::memcmp(data, "CHSP", 4) == 0) return MongrelKvFormat::Chsp;
    return MongrelKvFormat::Unknown;
}

uint16_t f32_to_f16_bits(float x) noexcept {
    uint32_t bits = 0;
    std::memcpy(&bits, &x, sizeof(bits));
    const uint32_t sign = (bits >> 31) & 1u;
    const uint32_t exp = (bits >> 23) & 0xFFu;
    const uint32_t frac = bits & 0x7FFFFFu;
    if (exp == 0xFFu) {
        return static_cast<uint16_t>((sign << 15) | (frac ? 0x7E00u : 0x7C00u));
    }
    const int unb = static_cast<int>(exp) - 127 + 15;
    if (unb >= 0x1F) return static_cast<uint16_t>((sign << 15) | 0x7C00u);
    if (unb <= 0) {
        if (unb < -10) return static_cast<uint16_t>(sign << 15);
        const uint32_t mant = frac | 0x800000u;
        const int shift = 14 - unb;
        const uint32_t half = 1u << (shift - 1);
        const uint32_t mask = (1u << shift) - 1u;
        uint32_t out = mant >> shift;
        const uint32_t rem = mant & mask;
        if (rem > half || (rem == half && (out & 1u))) ++out;
        return static_cast<uint16_t>((sign << 15) | (out & 0xFFFFu));
    }
    uint32_t h_exp = static_cast<uint32_t>(unb);
    uint32_t h_frac = frac >> 13;
    const uint32_t rem = frac & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (h_frac & 1u))) {
        ++h_frac;
        if (h_frac == 0x0400u) {
            h_frac = 0;
            ++h_exp;
            if (h_exp >= 0x1Fu) return static_cast<uint16_t>((sign << 15) | 0x7C00u);
        }
    }
    return static_cast<uint16_t>((sign << 15) | (h_exp << 10) | h_frac);
}

float f16_bits_to_f32(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h >> 15) << 31;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t frac = h & 0x03FFu;
    uint32_t bits = 0;
    if (exp == 0) {
        if (frac == 0) {
            bits = sign;
        } else {
            uint32_t f = frac;
            int e = -14;
            while ((f & 0x0400u) == 0) { f <<= 1; --e; }
            f &= 0x03FFu;
            bits = sign | (static_cast<uint32_t>(e + 127) << 23) | (f << 13);
        }
    } else if (exp == 0x1Fu) {
        bits = sign | 0x7F800000u | (frac << 13);
    } else {
        bits = sign | ((exp + (127u - 15u)) << 23) | (frac << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

bool write_conv_buf(ConversationBuffer& dst, const void* src, size_t nbytes) {
    dst.resize(0);
    if (nbytes == 0) return true;
    dst.resize_for_overwrite(nbytes);
    const auto* src_u8 = static_cast<const uint8_t*>(src);
    return dst.visit(0, nbytes, [&](uint8_t* p, size_t n, size_t at) {
        std::memcpy(p, src_u8 + at, n);
        return true;
    });
}

bool read_conv_buf(const ConversationBuffer& src, std::vector<uint8_t>& dst) {
    const size_t n = src.size();
    dst.assign(n, 0);
    return n == 0 || src.read(dst.data(), 0, n);
}

uint32_t phys_gdn_head(bool tiled, uint32_t hk, uint32_t vpk, uint32_t qh, uint32_t v) noexcept {
    return tiled ? (v * hk + qh) : (qh * vpk + v);
}

inline void write_u16_le_bytes(uint8_t* dst, uint16_t v) noexcept {
    dst[0] = static_cast<uint8_t>(v & 0xFFu);
    dst[1] = static_cast<uint8_t>(v >> 8);
}

#if defined(__x86_64__) || defined(_M_X64)
#if defined(__GNUC__) || defined(__clang__)
__attribute__((noinline, target("f16c,avx,sse4.1")))
#endif
void f16_to_f32_block64_f16c(const uint8_t* src_bytes, float dst[64]) noexcept {
    for (size_t i = 0; i < 64u; i += 8u) {
        const __m128i h = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src_bytes + i * 2u));
        _mm256_storeu_ps(dst + i, _mm256_cvtph_ps(h));
    }
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((noinline, target("f16c,avx,sse4.1")))
#endif
bool q8_0_row_to_f16_f16c(const uint8_t* src_row, uint32_t n_blocks,
                          uint8_t* dst_row_bytes, bool& scale_nonfinite) noexcept {
    scale_nonfinite = false;
    const __m128i exp_mask = _mm_set1_epi16(0x7C00);
    for (uint32_t b = 0; b < n_blocks; ++b) {
        const uint8_t* bp = src_row + static_cast<size_t>(b) * 34u;
        const uint16_t sh = static_cast<uint16_t>(bp[0]) | (static_cast<uint16_t>(bp[1]) << 8);
        if ((sh & 0x7C00u) == 0x7C00u) {
            scale_nonfinite = true;
            return false;
        }
        const float scale = f16_bits_to_f32(sh);
        const __m256 vscale = _mm256_set1_ps(scale);
        const uint8_t* qb = bp + 2u;
        uint8_t* outp = dst_row_bytes + static_cast<size_t>(b) * 64u;
        for (uint32_t j = 0; j < 32u; j += 8u) {
            const __m128i qlo = _mm_cvtepi8_epi32(_mm_cvtsi32_si128(static_cast<int>(read_u32_le(qb + j))));
            const __m128i qhi = _mm_cvtepi8_epi32(_mm_cvtsi32_si128(static_cast<int>(read_u32_le(qb + j + 4u))));
            const __m256 qf = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_cvtepi32_ps(qlo)),
                                                   _mm_cvtepi32_ps(qhi), 1);
            const __m256 vf = _mm256_mul_ps(vscale, qf);
            const __m128i h8 = _mm256_cvtps_ph(vf, _MM_FROUND_TO_NEAREST_INT);
            const __m128i bad = _mm_cmpeq_epi16(_mm_and_si128(h8, exp_mask), exp_mask);
            if (_mm_movemask_epi8(bad) != 0) return false;
            _mm_storeu_si128(reinterpret_cast<__m128i*>(outp + j * 2u), h8);
        }
    }
    return true;
}
#endif

// Quantize 64 finite FP32 values into Strata --kv int8 (64-element group, int8_t codes + FP16 scale).
// Preserves exact IEEE-754 division and MXCSR rounding parity with kv_q8.cu.
bool quant_g64_f32_to_i8(const float src[64], uint8_t dst_q[64], uint8_t dst_s_le[2]) noexcept {
#if defined(__x86_64__) || defined(_M_X64)
    const __m128 sign_mask = _mm_set1_ps(-0.0f);
    __m128 vmax = _mm_setzero_ps();
    for (uint32_t t = 0; t < 64u; t += 4u) {
        vmax = _mm_max_ps(vmax, _mm_andnot_ps(sign_mask, _mm_loadu_ps(src + t)));
    }
    __m128 shuf = _mm_movehl_ps(vmax, vmax);
    vmax = _mm_max_ps(vmax, shuf);
    shuf = _mm_shuffle_ps(vmax, vmax, 1);
    vmax = _mm_max_ss(vmax, shuf);
    const float amax = _mm_cvtss_f32(vmax);
#else
    float amax = 0.0f;
    for (uint32_t t = 0; t < 64u; ++t) amax = std::fmax(amax, std::fabs(src[t]));
#endif
    const uint16_t sbits = f32_to_f16_bits(amax / 127.0f);
    if ((sbits & 0x7C00u) == 0x7C00u) return false;
    write_u16_le_bytes(dst_s_le, sbits);
    const float sf = f16_bits_to_f32(sbits);
    if (sf <= 0.0f) {
        std::memset(dst_q, 0, 64u);
        return true;
    }
#if defined(__x86_64__) || defined(_M_X64)
    const __m128 vsf = _mm_set1_ps(sf);
    const __m128 vlo = _mm_set1_ps(-127.0f);
    const __m128 vhi = _mm_set1_ps(127.0f);
    for (uint32_t t = 0; t < 64u; t += 16u) {
        const __m128i q0 = _mm_cvtps_epi32(_mm_min_ps(vhi, _mm_max_ps(vlo, _mm_div_ps(_mm_loadu_ps(src + t + 0u), vsf))));
        const __m128i q1 = _mm_cvtps_epi32(_mm_min_ps(vhi, _mm_max_ps(vlo, _mm_div_ps(_mm_loadu_ps(src + t + 4u), vsf))));
        const __m128i q2 = _mm_cvtps_epi32(_mm_min_ps(vhi, _mm_max_ps(vlo, _mm_div_ps(_mm_loadu_ps(src + t + 8u), vsf))));
        const __m128i q3 = _mm_cvtps_epi32(_mm_min_ps(vhi, _mm_max_ps(vlo, _mm_div_ps(_mm_loadu_ps(src + t + 12u), vsf))));
        const __m128i packed = _mm_packs_epi16(_mm_packs_epi32(q0, q1), _mm_packs_epi32(q2, q3));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst_q + t), packed);
    }
#else
    for (uint32_t t = 0; t < 64u; ++t) {
        const long r = std::lrintf(src[t] / sf);
        const int q = r < -127L ? -127 : (r > 127L ? 127 : static_cast<int>(r));
        dst_q[t] = static_cast<uint8_t>(static_cast<int8_t>(q));
    }
#endif
    return true;
}

bool decode_q8_0_pair_64(const uint8_t* src_pair, float dst[64]) noexcept {
    for (uint32_t blk = 0; blk < 2u; ++blk) {
        const uint8_t* bp = src_pair + static_cast<size_t>(blk) * 34u;
        const uint16_t sh = static_cast<uint16_t>(bp[0]) | (static_cast<uint16_t>(bp[1]) << 8);
        if ((sh & 0x7C00u) == 0x7C00u) return false;
        const float scale = f16_bits_to_f32(sh);
        const uint8_t* qb = bp + 2u;
        float* out = dst + static_cast<size_t>(blk) * 32u;
        for (uint32_t j = 0; j < 32u; ++j) {
            out[j] = scale * static_cast<float>(static_cast<int8_t>(qb[j]));
        }
    }
    return true;
}

bool decode_f16_group_64(const uint8_t* src_bytes, bool already_validated_finite, float dst[64]) noexcept {
#if defined(__x86_64__) || defined(_M_X64)
    if (already_validated_finite && x86_features().f16c_avx) {
        f16_to_f32_block64_f16c(src_bytes, dst);
        return true;
    }
#endif
    if (already_validated_finite) {
        for (uint32_t t = 0; t < 64u; ++t) {
            const uint16_t h = static_cast<uint16_t>(src_bytes[t * 2u]) |
                               (static_cast<uint16_t>(src_bytes[t * 2u + 1u]) << 8);
            dst[t] = f16_bits_to_f32(h);
        }
        return true;
    }
    for (uint32_t t = 0; t < 64u; ++t) {
        const uint16_t h = static_cast<uint16_t>(src_bytes[t * 2u]) |
                           (static_cast<uint16_t>(src_bytes[t * 2u + 1u]) << 8);
        if ((h & 0x7C00u) == 0x7C00u) return false;
        dst[t] = f16_bits_to_f32(h);
    }
    return true;
}

// Execute `n_tasks` independent indexed tasks across up to `max_workers` threads
// using an exception-safe JoinAll guard (main thread runs as worker 0).
template <class Fn>
void parallel_run_tasks(size_t n_tasks, size_t total_work_bytes, size_t min_parallel_bytes, Fn&& fn) {
    if (n_tasks == 0u) return;
    const size_t hw = std::max<size_t>(1u, static_cast<size_t>(std::thread::hardware_concurrency()));
    const size_t max_workers = std::min<size_t>(hw, 8u);
    const size_t n_workers = (n_tasks > 1u && total_work_bytes >= min_parallel_bytes && max_workers > 1u)
                                 ? std::min<size_t>(n_tasks, max_workers)
                                 : 1u;
    if (n_workers <= 1u) {
        for (size_t i = 0; i < n_tasks; ++i) fn(i);
        return;
    }

    std::atomic<size_t> next_task{0u};
    std::vector<std::exception_ptr> worker_ex(n_workers);
    std::vector<std::thread> workers;
    workers.reserve(n_workers - 1u);
    {
        JoinAll joiner{workers};
        auto worker_loop = [&](size_t wid) noexcept {
            try {
                for (;;) {
                    const size_t idx = next_task.fetch_add(1u, std::memory_order_relaxed);
                    if (idx >= n_tasks) break;
                    fn(idx);
                }
            } catch (...) {
                worker_ex[wid] = std::current_exception();
            }
        };
        for (size_t w = 1u; w < n_workers; ++w) {
            workers.emplace_back(worker_loop, w);
        }
        worker_loop(0u);
    }
    for (size_t w = 0u; w < n_workers; ++w) {
        if (worker_ex[w]) std::rethrow_exception(worker_ex[w]);
    }
}

}  // namespace

// ---- Fast IEEE 802.3 CRC32 & FIPS 180-4 SHA-256 public helpers ----

uint32_t mongrelkv_crc32_update(uint32_t crc, const uint8_t* data, size_t len) noexcept {
    if (!data || len == 0u) return crc;
#if defined(__x86_64__) || defined(_M_X64)
    if (len >= 64u && x86_features().pclmul_sse41) {
        return crc32_pclmul_update(crc, data, len);
    }
#elif defined(__aarch64__) && (defined(__GNUC__) || defined(__clang__))
    if (arm64_features().crc32) {
        return crc32_arm64_hw_update(crc, data, len);
    }
#endif
    return crc32_slice8_update(crc, data, len);
}

uint32_t mongrelkv_crc32(const uint8_t* data, size_t len) noexcept {
    return mongrelkv_crc32_update(0u, data, len);
}

void MongrelKvSha256::reset() noexcept {
    state[0] = 0x6a09e667u;
    state[1] = 0xbb67ae85u;
    state[2] = 0x3c6ef372u;
    state[3] = 0xa54ff53au;
    state[4] = 0x510e527fu;
    state[5] = 0x9b05688cu;
    state[6] = 0x1f83d9abu;
    state[7] = 0x5be0cd19u;
    total_bits = 0u;
    buf_len = 0u;
}

void MongrelKvSha256::update(const uint8_t* data, size_t len) noexcept {
    if (!data || len == 0u) return;
    total_bits += static_cast<uint64_t>(len) * 8u;
    size_t offset = 0u;
    if (buf_len > 0u) {
        const size_t need = 64u - buf_len;
        const size_t take = (len < need) ? len : need;
        std::memcpy(buf + buf_len, data, take);
        buf_len += take;
        offset += take;
        if (buf_len == 64u) {
            sha256_blocks_dispatch(state, buf, 1u);
            buf_len = 0u;
        }
    }
    const size_t rem = len - offset;
    const size_t full_blocks = rem / 64u;
    if (full_blocks > 0u) {
        sha256_blocks_dispatch(state, data + offset, full_blocks);
        offset += full_blocks * 64u;
    }
    if (offset < len) {
        buf_len = len - offset;
        std::memcpy(buf, data + offset, buf_len);
    }
}

void MongrelKvSha256::final(uint8_t out_digest[32]) noexcept {
    if (!out_digest) return;
    buf[buf_len++] = 0x80u;
    if (buf_len > 56u) {
        std::memset(buf + buf_len, 0, 64u - buf_len);
        sha256_blocks_dispatch(state, buf, 1u);
        buf_len = 0u;
    }
    std::memset(buf + buf_len, 0, 56u - buf_len);
    for (unsigned int i = 0; i < 8u; ++i) {
        buf[56u + i] = static_cast<uint8_t>((total_bits >> ((7u - i) * 8u)) & 0xFFu);
    }
    sha256_blocks_dispatch(state, buf, 1u);
    for (unsigned int i = 0; i < 8u; ++i) {
        out_digest[i * 4u + 0u] = static_cast<uint8_t>((state[i] >> 24) & 0xFFu);
        out_digest[i * 4u + 1u] = static_cast<uint8_t>((state[i] >> 16) & 0xFFu);
        out_digest[i * 4u + 2u] = static_cast<uint8_t>((state[i] >> 8) & 0xFFu);
        out_digest[i * 4u + 3u] = static_cast<uint8_t>(state[i] & 0xFFu);
    }
    secure_zero(this, sizeof(*this));
}

void mongrelkv_sha256(const uint8_t* data, size_t len, uint8_t out_digest[32]) noexcept {
    MongrelKvSha256 ctx;
    ctx.update(data, len);
    ctx.final(out_digest);
}

bool mongrelkv_parse_crc32_hex(std::string_view text, uint32_t& out) noexcept {
    if (text.empty()) return false;
    if (text.size() >= 2u && text[0] == '0' && (text[1] == 'x' || text[1] == 'X')) {
        text.remove_prefix(2u);
    }
    if (text.empty() || text.size() > 8u) return false;
    uint32_t acc = 0u;
    for (const char c : text) {
        uint32_t nib = 0u;
        if (c >= '0' && c <= '9') nib = static_cast<uint32_t>(c - '0');
        else if (c >= 'a' && c <= 'f') nib = static_cast<uint32_t>(c - 'a' + 10);
        else if (c >= 'A' && c <= 'F') nib = static_cast<uint32_t>(c - 'A' + 10);
        else return false;
        acc = (acc << 4u) | nib;
    }
    out = acc;
    return true;
}

void mongrelkv_warmup() noexcept {
    static const bool warmed = []() noexcept {
        alignas(16) uint8_t probe[64]{};
        for (size_t i = 0; i < sizeof(probe); ++i) probe[i] = static_cast<uint8_t>(i * 31u + 7u);
        volatile uint32_t crc_sink = mongrelkv_crc32(probe, sizeof(probe));
        uint8_t dig[32]{};
        mongrelkv_sha256(probe, sizeof(probe), dig);
        volatile uint8_t sha_sink = dig[0];
        (void) crc_sink;
        (void) sha_sink;
        return true;
    }();
    (void) warmed;
}

std::string mongrelkv_policy_digest(const MongrelKvPolicy& policy) {
    MongrelKvSha256 ctx;
    static const char kDomain[] = "strata:mk_policy_v1:";
    static const uint8_t kSep = 0u;
    ctx.update(reinterpret_cast<const uint8_t*>(kDomain), sizeof(kDomain) - 1u);
    auto feed = [&](std::string_view s) {
        if (!s.empty()) ctx.update(reinterpret_cast<const uint8_t*>(s.data()), s.size());
        ctx.update(&kSep, 1u);
    };
    for (const auto& d : policy.allowed_dirs) feed(d);
    feed("|");
    feed(policy.allow_inline_pages ? "1" : "0");
    feed(std::to_string(policy.max_inline_bytes));
    feed(std::to_string(policy.max_page_bytes));
    if (!policy.hmac_key.empty()) {
        uint8_t hk[MK_SHA256_BYTES];
        mongrelkv_sha256(reinterpret_cast<const uint8_t*>(policy.hmac_key.data()), policy.hmac_key.size(), hk);
        char hk_hex[65];
        mk_hex_encode(hk, MK_SHA256_BYTES, hk_hex);
        feed(hk_hex);
        secure_zero(hk, sizeof(hk));
        secure_zero(hk_hex, sizeof(hk_hex));
    } else {
        feed("");
    }
    feed(policy.require_hmac ? "1" : "0");
    feed(trim_lower_ascii(policy.expected_system_prompt_sha256));
    feed(policy.require_system_prompt_sha256 ? "1" : "0");
    feed(trim_lower_ascii(policy.expected_base_fingerprint));
    feed(policy.require_base_fingerprint ? "1" : "0");
    feed(policy.check_is_oscar_rv_folded ? (policy.expected_is_oscar_rv_folded ? "T" : "F") : "");
    feed(trim_lower_ascii(policy.expected_model_fingerprint));
    feed(trim_lower_ascii(policy.expected_tokenizer_fingerprint));
    feed(trim_lower_ascii(policy.expected_adapter_fingerprint));

    uint8_t digest[MK_SHA256_BYTES];
    ctx.final(digest);
    char hex[65];
    mk_hex_encode(digest, MK_SHA256_BYTES, hex);
    return std::string(hex);
}

// ---- Base64 + Salt helpers ----

bool mongrelkv_base64_decode(const std::string& b64, size_t max_bytes,
                             std::vector<uint8_t>& out, std::string& err) {
    out.clear();
    if (b64.empty() || (b64.size() % 4) != 0) {
        err = "base64 length must be a non-zero multiple of 4";
        return false;
    }
    size_t pad = 0;
    if (b64[b64.size() - 1] == '=') ++pad;
    if (b64[b64.size() - 2] == '=') ++pad;
    const size_t decoded_len = (b64.size() / 4) * 3 - pad;
    if (decoded_len == 0 || decoded_len > max_bytes) {
        err = "base64 payload empty or exceeds byte ceiling";
        return false;
    }
    auto dec = [](unsigned char c) -> int {
        if (c >= 'A' && c <= 'Z') return c - 'A';
        if (c >= 'a' && c <= 'z') return c - 'a' + 26;
        if (c >= '0' && c <= '9') return c - '0' + 52;
        if (c == '+') return 62;
        if (c == '/') return 63;
        return -1;
    };
    out.reserve(decoded_len);
    for (size_t i = 0; i < b64.size(); i += 4) {
        const bool last = (i + 4 == b64.size());
        const int a = dec(static_cast<unsigned char>(b64[i]));
        const int b = dec(static_cast<unsigned char>(b64[i + 1]));
        const bool p2 = last && b64[i + 2] == '=';
        const bool p3 = last && b64[i + 3] == '=';
        if (a < 0 || b < 0 || (p2 && !p3)) {
            out.clear();
            err = "invalid base64 character";
            return false;
        }
        const int c = p2 ? 0 : dec(static_cast<unsigned char>(b64[i + 2]));
        const int d = p3 ? 0 : dec(static_cast<unsigned char>(b64[i + 3]));
        if (c < 0 || d < 0) {
            out.clear();
            err = "invalid base64 character";
            return false;
        }
        if ((p2 && (b & 0x0F) != 0) || (p3 && !p2 && (c & 0x03) != 0)) {
            out.clear();
            err = "non-canonical base64 trailing bits";
            return false;
        }
        out.push_back(static_cast<uint8_t>((a << 2) | (b >> 4)));
        if (!p2) out.push_back(static_cast<uint8_t>(((b & 0x0F) << 4) | (c >> 2)));
        if (!p3) out.push_back(static_cast<uint8_t>(((c & 0x03) << 6) | d));
    }
    return true;
}

std::string mongrelkv_compute_cache_salt(const std::string& tenant_id,
                                         int64_t pos_offset,
                                         const std::string& system_prompt_sha256,
                                         const std::string& vo_basis_sha256,
                                         const std::vector<std::string>& page_sha256_list) {
    if (pos_offset < 0 || pos_offset > 0xFFFFFFFFll) return {};
    if (has_embedded_nul(tenant_id) || has_embedded_nul(system_prompt_sha256) || has_embedded_nul(vo_basis_sha256)) {
        return {};
    }
    for (const auto& h : page_sha256_list) {
        if (has_embedded_nul(h)) return {};
    }

    // Normative spec/SECURITY.md section 5 cross-language binary transcript:
    //   mongrelkv:<hex(SHA256(
    //       "mongrelkv:salt_v1:" || tenant_id || "\0"
    //       || le32(pos_offset) || "\0"
    //       || norm_lower(system_prompt_sha256) || "\0"
    //       || norm_lower(base_fingerprint)
    //       || ("\0" || norm_lower(page_sha256))*
    //   ))>
    // Preserves page_sha256_list order (never sorted).
    MongrelKvSha256 ctx;
    static const char kDomain[] = "mongrelkv:salt_v1:";
    static const uint8_t kNul = 0u;
    ctx.update(reinterpret_cast<const uint8_t*>(kDomain), sizeof(kDomain) - 1u);
    if (!tenant_id.empty()) {
        ctx.update(reinterpret_cast<const uint8_t*>(tenant_id.data()), tenant_id.size());
    }
    ctx.update(&kNul, 1u);
    const uint32_t upos = static_cast<uint32_t>(pos_offset);
    const uint8_t pos_le[4] = {
        static_cast<uint8_t>(upos & 0xFFu),
        static_cast<uint8_t>((upos >> 8) & 0xFFu),
        static_cast<uint8_t>((upos >> 16) & 0xFFu),
        static_cast<uint8_t>((upos >> 24) & 0xFFu),
    };
    ctx.update(pos_le, 4u);
    ctx.update(&kNul, 1u);
    const std::string norm_sys = trim_lower_ascii(system_prompt_sha256);
    if (!norm_sys.empty()) {
        ctx.update(reinterpret_cast<const uint8_t*>(norm_sys.data()), norm_sys.size());
    }
    ctx.update(&kNul, 1u);
    const std::string norm_bfp = trim_lower_ascii(vo_basis_sha256);
    if (!norm_bfp.empty()) {
        ctx.update(reinterpret_cast<const uint8_t*>(norm_bfp.data()), norm_bfp.size());
    }
    for (const auto& raw_h : page_sha256_list) {
        const std::string norm_h = trim_lower_ascii(raw_h);
        ctx.update(&kNul, 1u);
        if (!norm_h.empty()) {
            ctx.update(reinterpret_cast<const uint8_t*>(norm_h.data()), norm_h.size());
        }
    }
    uint8_t digest[MK_SHA256_BYTES];
    ctx.final(digest);
    char hex[65];
    mk_hex_encode(digest, MK_SHA256_BYTES, hex);
    return std::string("mongrelkv:") + hex;
}

MongrelKvStatus mongrelkv_apply_model_dir_base_fingerprint(const std::string& model_dir,
                                                           MongrelKvPolicy& policy,
                                                           std::string& err) {
    err.clear();
    if (model_dir.empty()) return MongrelKvStatus::Ok;
#if defined(__unix__) || defined(__APPLE__)
    const std::string full = model_dir + "/mindfall_base_fingerprint.json";
    struct stat st{};
    if (::lstat(full.c_str(), &st) != 0) {
        if (errno == ENOENT || errno == ENOTDIR) return MongrelKvStatus::Ok;
        err = "cannot stat serving model mindfall_base_fingerprint.json";
        return MongrelKvStatus::SecurityViolation;
    }
    if (S_ISLNK(st.st_mode) || !S_ISREG(st.st_mode)) {
        err = "serving model mindfall_base_fingerprint.json must be a regular non-symlink file";
        return MongrelKvStatus::SecurityViolation;
    }
#endif
    MkBufGuard buf;
    size_t len = 0;
    const mk_status_t rst = mk_read_file_confined(
        model_dir.c_str(), "mindfall_base_fingerprint.json", kMaxManifestBytes, &buf.ptr, &len);
    if (rst == MK_ERR_IO) return MongrelKvStatus::Ok;
    if (rst != MK_OK) {
        err = std::string("serving model mindfall_base_fingerprint.json rejected: ") + mk_status_str(rst);
        return MongrelKvStatus::SecurityViolation;
    }
    JsonVal obj;
    if (!parse_json_object(buf.ptr, len, obj)) {
        err = "serving model mindfall_base_fingerprint.json is malformed or has duplicate JSON keys";
        return MongrelKvStatus::SecurityViolation;
    }
    std::string vo_basis;
    bool has_folded = false;
    bool folded = false;
    if (!parse_base_fp_obj(obj, /*require_schema=*/true, vo_basis, has_folded, folded, err)) {
        err = "serving model mindfall_base_fingerprint.json invalid: " + err;
        return MongrelKvStatus::SecurityViolation;
    }
    if (vo_basis.empty()) {
        err = "serving model mindfall_base_fingerprint.json missing required vo_basis_sha256";
        return MongrelKvStatus::SecurityViolation;
    }
    if (!policy.expected_base_fingerprint.empty()) {
        std::string configured;
        if (!check_hex64_str(policy.expected_base_fingerprint, configured) ||
            !mk_ct_eq(configured.c_str(), vo_basis.c_str(), 64)) {
            err = "configured expected_base_fingerprint conflicts with serving model mindfall_base_fingerprint.json";
            return MongrelKvStatus::SecurityViolation;
        }
    } else {
        policy.expected_base_fingerprint = vo_basis;
    }
    policy.require_base_fingerprint = true;
    if (has_folded) {
        if (policy.check_is_oscar_rv_folded && policy.expected_is_oscar_rv_folded != folded) {
            err = "configured expected_is_oscar_rv_folded conflicts with serving model mindfall_base_fingerprint.json";
            return MongrelKvStatus::SecurityViolation;
        }
        policy.check_is_oscar_rv_folded = true;
        policy.expected_is_oscar_rv_folded = folded;
    }
    return MongrelKvStatus::Ok;
}

MongrelKvStatus mongrelkv_read_hmac_key_file(const std::string& path,
                                             std::string& out_key,
                                             std::string& err) {
    out_key.clear();
    err.clear();
    if (path.empty() || has_embedded_nul(path)) {
        err = "--mongrel-kv-hmac-key-file path must be non-empty";
        return MongrelKvStatus::SecurityViolation;
    }
    constexpr size_t kMaxHmacKeyBytes = 4096u;
#if defined(__unix__) || defined(__APPLE__)
    int flags = O_RDONLY;
#ifdef O_NOFOLLOW
    flags |= O_NOFOLLOW;
#endif
#ifdef O_NONBLOCK
    flags |= O_NONBLOCK;
#endif
#ifdef O_CLOEXEC
    flags |= O_CLOEXEC;
#endif
    const int fd = ::open(path.c_str(), flags);
    if (fd < 0) {
        err = "cannot safely open --mongrel-kv-hmac-key-file '" + path + "' (" + std::strerror(errno) + ")";
        return MongrelKvStatus::SecurityViolation;
    }
    struct stat st{};
    if (::fstat(fd, &st) != 0) {
        const int e = errno;
        ::close(fd);
        err = "cannot fstat --mongrel-kv-hmac-key-file '" + path + "' (" + std::strerror(e) + ")";
        return MongrelKvStatus::SecurityViolation;
    }
    if (!S_ISREG(st.st_mode)) {
        ::close(fd);
        err = "--mongrel-kv-hmac-key-file must be a regular file";
        return MongrelKvStatus::SecurityViolation;
    }
    if ((st.st_mode & 0077) != 0) {
        ::close(fd);
        err = "--mongrel-kv-hmac-key-file must have owner-only permissions (0600)";
        return MongrelKvStatus::SecurityViolation;
    }
    if (st.st_size <= 0 || static_cast<uint64_t>(st.st_size) > kMaxHmacKeyBytes) {
        ::close(fd);
        err = "--mongrel-kv-hmac-key-file is empty or exceeds 4096 bytes";
        return MongrelKvStatus::SecurityViolation;
    }
    std::string raw;
    raw.reserve(static_cast<size_t>(st.st_size));
    char buf[1024];
    for (;;) {
        const ssize_t n = ::read(fd, buf, sizeof(buf));
        if (n < 0) {
            if (errno == EINTR) continue;
            const int e = errno;
            ::close(fd);
            err = std::string("read failed on --mongrel-kv-hmac-key-file (") + std::strerror(e) + ")";
            return MongrelKvStatus::IoError;
        }
        if (n == 0) break;
        if (raw.size() + static_cast<size_t>(n) > kMaxHmacKeyBytes) {
            ::close(fd);
            err = "--mongrel-kv-hmac-key-file exceeds 4096 bytes";
            return MongrelKvStatus::SecurityViolation;
        }
        raw.append(buf, static_cast<size_t>(n));
    }
    ::close(fd);
#else
    FILE* fp = std::fopen(path.c_str(), "rb");
    if (!fp) {
        err = "cannot open --mongrel-kv-hmac-key-file '" + path + "'";
        return MongrelKvStatus::SecurityViolation;
    }
    std::string raw;
    char buf[1024];
    for (;;) {
        const size_t n = std::fread(buf, 1, sizeof(buf), fp);
        if (n == 0) break;
        if (raw.size() + n > kMaxHmacKeyBytes) {
            std::fclose(fp);
            err = "--mongrel-kv-hmac-key-file exceeds 4096 bytes";
            return MongrelKvStatus::SecurityViolation;
        }
        raw.append(buf, n);
    }
    std::fclose(fp);
#endif
    while (!raw.empty() && (raw.back() == '\n' || raw.back() == '\r')) raw.pop_back();
    if (raw.empty()) {
        err = "--mongrel-kv-hmac-key-file is empty";
        return MongrelKvStatus::SecurityViolation;
    }
    out_key = std::move(raw);
    return MongrelKvStatus::Ok;
}

uint64_t mongrelkv_isolation_tag(const std::string& isolation_salt) noexcept {
    if (isolation_salt.empty()) return 0;
    uint8_t digest[MK_SHA256_BYTES];
    mongrelkv_sha256(reinterpret_cast<const uint8_t*>(isolation_salt.data()), isolation_salt.size(), digest);
    uint64_t tag = 0;
    for (int i = 0; i < 8; ++i) tag |= static_cast<uint64_t>(digest[i]) << (8 * i);
    return tag == 0 ? 1ull : tag;
}

std::string mongrelkv_escape_standard_salt(const std::string& caller_salt) {
    if (caller_salt.rfind("mongrelkv:", 0) == 0) {
        return "standard:" + caller_salt;
    }
    return caller_salt;
}

// ---- Strict load + confinement + manifest/HMAC/.raw/provenance verification ----

MongrelKvStatus mongrelkv_load_and_verify(const MongrelKvPolicy& policy,
                                          const MongrelKvLoadRequest& req,
                                          MongrelKvLoadedPage& out,
                                          std::string& err) {
    out = MongrelKvLoadedPage{};
    err.clear();

    if (!policy.enabled()) {
        err = "MongrelKV is disabled; start Strata with --enable-mongrel-kv-dir";
        return MongrelKvStatus::Disabled;
    }
    if (!is_valid_id(req.tenant_id)) {
        err = "invalid mongrel_kv_tenant identifier";
        return MongrelKvStatus::InvalidRequest;
    }
    if (req.pos_offset < 0 || req.pos_offset > 0xFFFFFFFFll) {
        err = "mongrel_kv_pos_offset must be in [0, 2^32 - 1]";
        return MongrelKvStatus::InvalidRequest;
    }

    size_t runtime_max_blob = MK_MAX_PAGE_BYTES;
#ifdef MK_MAX_DECODED_BYTES
    if (mk_resolve_max_page_bytes(&runtime_max_blob) != MK_OK) {
        err = "invalid MONGRELKV_MAX_BLOB_BYTES environment override";
        return MongrelKvStatus::InvalidRequest;
    }
#endif
    const size_t max_page = std::min<size_t>(policy.max_page_bytes, runtime_max_blob);
    const size_t max_inline = std::min<size_t>(policy.max_inline_bytes, max_page);
    const bool manifest_req = policy.manifest_required();

    std::vector<uint8_t> page_bytes;
    std::string matched_dir;
    std::vector<uint8_t> manifest_bytes;
    bool has_manifest = false;
    std::vector<uint8_t> raw_sidecar_bytes;
    bool has_raw_sidecar = false;

    if (req.is_inline) {
        if (!policy.allow_inline_pages) {
            err = "inline MongrelKV payloads are disabled (pass --mongrel-kv-allow-inline)";
            return MongrelKvStatus::SecurityViolation;
        }
        if (manifest_req) {
            err = "inline MongrelKV payloads lack verified sidecar manifest provenance required by policy";
            return MongrelKvStatus::SecurityViolation;
        }
        if (req.inline_bytes.empty() || req.inline_bytes.size() > max_inline) {
            err = "inline MongrelKV payload empty or exceeds max_inline_bytes";
            return MongrelKvStatus::CapacityExceeded;
        }
        page_bytes = req.inline_bytes;
    } else {
        if (policy.allowed_dirs.empty()) {
            err = "MongrelKV disk loading is disabled (no --enable-mongrel-kv-dir allowlist configured)";
            return MongrelKvStatus::SecurityViolation;
        }
        if (!validate_safe_relative_page_path(req.page_path, err)) {
            return MongrelKvStatus::SecurityViolation;
        }
        mk_status_t last_st = MK_ERR_IO;
        bool loaded = false;
        for (const std::string& dir : policy.allowed_dirs) {
            MkBufGuard buf;
            size_t len = 0;
            const mk_status_t st = mk_read_file_confined(dir.c_str(), req.page_path.c_str(), max_page, &buf.ptr, &len);
            if (st == MK_OK) {
                page_bytes.assign(buf.ptr, buf.ptr + len);
                matched_dir = dir;
                loaded = true;
                break;
            }
            last_st = st;
            if (st == MK_ERR_SECURITY || st == MK_ERR_SIZE_LIMIT || st == MK_ERR_INVALID_ARG) {
                err = std::string("MongrelKV path rejected: ") + mk_status_str(st);
                return map_mk_status(st);
            }
        }
        if (!loaded) {
            err = std::string("MongrelKV page could not be read from allowed directories: ") + mk_status_str(last_st);
            return map_mk_status(last_st);
        }

        // Probe optional/mandatory sidecar manifest confined to the SAME allowed directory.
        const std::string m_cands[2] = {strip_ext(req.page_path) + ".manifest.json", req.page_path + ".manifest.json"};
        for (const auto& mc : m_cands) {
            MkBufGuard mbuf;
            size_t mlen = 0;
            const mk_status_t mst = mk_read_file_confined(matched_dir.c_str(), mc.c_str(), kMaxManifestBytes, &mbuf.ptr, &mlen);
            if (mst == MK_OK) {
                manifest_bytes.assign(mbuf.ptr, mbuf.ptr + mlen);
                has_manifest = true;
                break;
            }
            if (mst == MK_ERR_SECURITY || mst == MK_ERR_SIZE_LIMIT) {
                err = std::string("sidecar manifest rejected by confinement: ") + mk_status_str(mst);
                return MongrelKvStatus::SecurityViolation;
            }
        }
    }

    if (manifest_req && !has_manifest) {
        err = "sidecar manifest provenance required by security policy (manifest-less page rejected fail closed)";
        return MongrelKvStatus::SecurityViolation;
    }

    const uint32_t actual_crc = mongrelkv_crc32(page_bytes.data(), page_bytes.size());
    uint8_t actual_sha[MK_SHA256_BYTES];
    mongrelkv_sha256(page_bytes.data(), page_bytes.size(), actual_sha);
    char actual_sha_hex[65];
    mk_hex_encode(actual_sha, MK_SHA256_BYTES, actual_sha_hex);

    if (req.check_crc32 && actual_crc != req.expected_crc32) {
        err = "MongrelKV CRC32 mismatch";
        return MongrelKvStatus::SecurityViolation;
    }
    if (!req.expected_sha256.empty()) {
        std::string want_sha;
        if (!check_hex64_str(req.expected_sha256, want_sha)) {
            err = "invalid expected_sha256 format";
            return MongrelKvStatus::InvalidRequest;
        }
        if (!mk_ct_eq(actual_sha_hex, want_sha.c_str(), 64)) {
            err = "MongrelKV SHA-256 mismatch";
            return MongrelKvStatus::SecurityViolation;
        }
    }

    std::string observed_sp;
    std::string observed_vo;
    bool has_obs_folded = false;
    bool obs_folded = false;
    bool has_obs_origin = false;
    uint32_t obs_origin = 0;
    std::string manifest_model_fp;
    JsonVal mobj;
    MkManifestGuard parsed_mk_mf;
    bool verified_raw_ch = false;
    bool verified_raw_chk = false;
    const bool hmac_active = policy.require_hmac || !policy.hmac_key.empty();

    if (has_manifest) {
        if (!parse_json_object(manifest_bytes.data(), manifest_bytes.size(), mobj)) {
            err = "malformed sidecar manifest JSON or duplicate JSON keys";
            return MongrelKvStatus::SecurityViolation;
        }
        // Closed schema per spec/SECURITY.md section 1.2 (rejects unknown / unsigned top-level aliases).
        if (!validate_closed_manifest_schema(mobj, err)) {
            return MongrelKvStatus::SecurityViolation;
        }
        // enable_thinking MUST be absent, null, or strict false.
        if (const JsonVal* et = mobj.get("enable_thinking")) {
            if (et->kind != JsonVal::Kind::Null && !(et->kind == JsonVal::Kind::Bool && !et->bval)) {
                err = "manifest enable_thinking must be absent, null, or false";
                return MongrelKvStatus::SecurityViolation;
            }
        }
        // captured_token_origin MUST be absent, null, or exact uint32 integer.
        if (const JsonVal* cto = mobj.get("captured_token_origin"); cto && cto->kind != JsonVal::Kind::Null) {
            if (cto->kind != JsonVal::Kind::Number || !cto->is_int ||
                cto->ival < 0 || cto->ival > 0xFFFFFFFFll) {
                err = "manifest captured_token_origin must be an integer in [0, 2^32 - 1]";
                return MongrelKvStatus::SecurityViolation;
            }
            has_obs_origin = true;
            obs_origin = static_cast<uint32_t>(cto->ival);
        }
        // RFC 2104 HMAC-SHA256 verification using canonical signing JSON + fast SHA-256.
        // Retains parsed `mk_manifest_t` so hybrid bundle cross-checks avoid reparsing and re-hashing.
        if (hmac_active) {
            if (policy.hmac_key.empty()) {
                err = "empty HMAC key rejected fail closed";
                return MongrelKvStatus::SecurityViolation;
            }
            const mk_status_t pst = mk_manifest_parse(
                manifest_bytes.data(), manifest_bytes.size(), &parsed_mk_mf.manifest);
            if (pst != MK_OK) {
                err = std::string("manifest HMAC-SHA256 verification failed: ") + mk_status_str(pst);
                return MongrelKvStatus::SecurityViolation;
            }
            parsed_mk_mf.active = true;
            uint8_t tag_bytes[MK_SHA256_BYTES];
            if (!parsed_mk_mf.manifest.has_manifest_hmac_hex ||
                !mk_str_decode_hex32_exact(parsed_mk_mf.manifest.manifest_hmac_hex, tag_bytes)) {
                err = "manifest HMAC-SHA256 verification failed: hmac mismatch";
                return MongrelKvStatus::SecurityViolation;
            }
            MkBufGuard canon_buf;
            size_t canon_len = 0;
            const mk_status_t cst = mk_manifest_canonical_signing_json(
                &parsed_mk_mf.manifest, &canon_buf.ptr, &canon_len);
            if (cst != MK_OK) {
                secure_zero(tag_bytes, sizeof(tag_bytes));
                err = std::string("manifest HMAC-SHA256 verification failed: ") + mk_status_str(cst);
                return MongrelKvStatus::SecurityViolation;
            }
            uint8_t actual_mac[MK_SHA256_BYTES];
            const mk_status_t hst = fast_hmac_sha256(
                reinterpret_cast<const uint8_t*>(policy.hmac_key.data()), policy.hmac_key.size(),
                canon_buf.ptr, canon_len, actual_mac);
            const bool mac_ok = (hst == MK_OK) && (mk_ct_eq(actual_mac, tag_bytes, MK_SHA256_BYTES) != 0);
            secure_zero(actual_mac, sizeof(actual_mac));
            secure_zero(tag_bytes, sizeof(tag_bytes));
            if (!mac_ok) {
                err = std::string("manifest HMAC-SHA256 verification failed: ") +
                      mk_status_str(hst == MK_OK ? MK_ERR_HMAC_MISMATCH : hst);
                return MongrelKvStatus::SecurityViolation;
            }
        }
        if (const JsonVal* sp = mobj.get("system_prompt_sha256"); sp && sp->kind != JsonVal::Kind::Null) {
            if (sp->kind != JsonVal::Kind::String || !check_hex64_str(sp->sval, observed_sp)) {
                err = "invalid manifest.system_prompt_sha256";
                return MongrelKvStatus::SecurityViolation;
            }
        }
        // Page base_fingerprint MUST come exclusively from the authenticated nested manifest object
        // (never from unsigned top-level aliases or unsigned files in untrusted page directories).
        if (const JsonVal* bf = mobj.get("base_fingerprint"); bf && bf->kind != JsonVal::Kind::Null) {
            if (!parse_base_fp_obj(*bf, /*require_schema=*/false, observed_vo, has_obs_folded, obs_folded, err)) {
                return MongrelKvStatus::SecurityViolation;
            }
        }
        if (const JsonVal* mf = mobj.get("model_fingerprint"); mf && mf->kind != JsonVal::Kind::Null) {
            if (mf->kind != JsonVal::Kind::String) {
                err = "invalid manifest.model_fingerprint";
                return MongrelKvStatus::SecurityViolation;
            }
            manifest_model_fp = mf->sval;
        }

        // Verify .raw sidecar content_hash and combined checksum SHA256(raw || 0x01 || page).
        // Per spec/SECURITY.md section 1.2 (Mandatory Page-Digest Binding), whenever HMAC is active
        // BOTH content_hash and checksum MUST be present, non-empty valid 64-hex digests verified against .raw!
        const JsonVal* ch = mobj.get("content_hash");
        const JsonVal* chk = mobj.get("checksum");
        if (ch && ch->kind != JsonVal::Kind::Null && ch->kind != JsonVal::Kind::String) {
            err = "manifest.content_hash must be a string";
            return MongrelKvStatus::SecurityViolation;
        }
        if (chk && chk->kind != JsonVal::Kind::Null && chk->kind != JsonVal::Kind::String) {
            err = "manifest.checksum must be a string";
            return MongrelKvStatus::SecurityViolation;
        }
        const bool has_ch = (ch && ch->kind == JsonVal::Kind::String && !trim_lower_ascii(ch->sval).empty());
        const bool has_chk = (chk && chk->kind == JsonVal::Kind::String && !trim_lower_ascii(chk->sval).empty());
        if (hmac_active && (!has_ch || !has_chk)) {
            err = "authenticated HMAC manifest must carry non-empty content_hash and checksum bound to .raw and page";
            return MongrelKvStatus::SecurityViolation;
        }
        if (has_ch || has_chk) {
            const std::string raw_path = strip_ext(req.page_path) + ".raw";
            MkBufGuard rbuf;
            size_t rlen = 0;
            const mk_status_t rst = mk_read_file_confined(matched_dir.c_str(), raw_path.c_str(), max_page, &rbuf.ptr, &rlen);
            if (rst != MK_OK) {
                err = std::string("manifest declares content_hash/checksum but .raw sidecar could not be read: ") +
                      mk_status_str(rst);
                return MongrelKvStatus::SecurityViolation;
            }
            raw_sidecar_bytes.assign(rbuf.ptr, rbuf.ptr + rlen);
            has_raw_sidecar = true;
            if (has_ch) {
                std::string want_raw;
                if (!check_hex64_str(ch->sval, want_raw)) {
                    err = "invalid manifest.content_hash";
                    return MongrelKvStatus::SecurityViolation;
                }
                uint8_t got_raw[MK_SHA256_BYTES];
                mongrelkv_sha256(raw_sidecar_bytes.data(), raw_sidecar_bytes.size(), got_raw);
                char got_raw_hex[65];
                mk_hex_encode(got_raw, MK_SHA256_BYTES, got_raw_hex);
                if (!mk_ct_eq(got_raw_hex, want_raw.c_str(), 64)) {
                    err = "manifest content_hash does not match .raw sidecar";
                    return MongrelKvStatus::SecurityViolation;
                }
                verified_raw_ch = true;
            }
            if (has_chk) {
                std::string want_chk;
                if (!check_hex64_str(chk->sval, want_chk)) {
                    err = "invalid manifest.checksum";
                    return MongrelKvStatus::SecurityViolation;
                }
                uint8_t got_chk[MK_SHA256_BYTES];
                fast_combined_page_checksum(raw_sidecar_bytes.data(), raw_sidecar_bytes.size(),
                                            page_bytes.data(), page_bytes.size(), got_chk);
                char got_chk_hex[65];
                mk_hex_encode(got_chk, MK_SHA256_BYTES, got_chk_hex);
                if (!mk_ct_eq(got_chk_hex, want_chk.c_str(), 64)) {
                    err = "manifest combined checksum SHA256(raw || 0x01 || page) mismatch";
                    return MongrelKvStatus::SecurityViolation;
                }
                verified_raw_chk = true;
            }
        }
    }
    (void) has_raw_sidecar;

    // Enforce policy provenance requirements fail-closed.
    if (policy.require_system_prompt_sha256 && observed_sp.empty()) {
        err = "manifest missing required system_prompt_sha256";
        return MongrelKvStatus::SecurityViolation;
    }
    if (!policy.expected_system_prompt_sha256.empty()) {
        std::string want_sp;
        if (!check_hex64_str(policy.expected_system_prompt_sha256, want_sp)) {
            err = "policy expected_system_prompt_sha256 is not valid 64-hex";
            return MongrelKvStatus::InvalidRequest;
        }
        if (observed_sp.empty() || !mk_ct_eq(observed_sp.c_str(), want_sp.c_str(), 64)) {
            err = "manifest system_prompt_sha256 mismatch";
            return MongrelKvStatus::SecurityViolation;
        }
    }
    if (policy.require_base_fingerprint && observed_vo.empty()) {
        err = "manifest missing required base_fingerprint.vo_basis_sha256";
        return MongrelKvStatus::SecurityViolation;
    }
    if (!policy.expected_base_fingerprint.empty()) {
        std::string want_vo;
        if (!check_hex64_str(policy.expected_base_fingerprint, want_vo)) {
            err = "policy expected_base_fingerprint is not valid 64-hex";
            return MongrelKvStatus::InvalidRequest;
        }
        if (observed_vo.empty() || !mk_ct_eq(observed_vo.c_str(), want_vo.c_str(), 64)) {
            err = "manifest vo_basis_sha256 mismatch";
            return MongrelKvStatus::SecurityViolation;
        }
    }
    if (policy.check_is_oscar_rv_folded) {
        if (!has_obs_folded || obs_folded != policy.expected_is_oscar_rv_folded) {
            err = "manifest is_oscar_rv_folded missing or does not match policy";
            return MongrelKvStatus::SecurityViolation;
        }
    }

    const MongrelKvFormat fmt = detect_format_magic(page_bytes.data(), page_bytes.size());
    if (fmt == MongrelKvFormat::Unknown) {
        err = "unrecognized MongrelKV wire magic (expected MKKV, MHSP, or CHSP)";
        return MongrelKvStatus::InvalidRequest;
    }

    // Spec/SECURITY.md section 2.3: Hybrid manifests (MHSP/CHSP) MUST have captured_token_origin == None or 0,
    // and binary hybrid envelope fields MUST match both policy expectations and any declared sidecar manifest fields.
    if (fmt == MongrelKvFormat::Mhsp || fmt == MongrelKvFormat::Chsp) {
        if (obs_origin != 0u) {
            err = "hybrid manifest captured_token_origin must be absent, null, or 0";
            return MongrelKvStatus::SecurityViolation;
        }
        if (req.pos_offset != 0) {
            err = "hybrid pages require pos_offset == 0";
            return MongrelKvStatus::InvalidRequest;
        }
        mk_hybrid_envelope_t hyb_env{};
        const mk_status_t est = mk_hybrid_envelope_decode(page_bytes.data(), page_bytes.size(), &hyb_env);
        if (est != MK_OK) {
            err = std::string("hybrid envelope decode failed: ") + mk_status_str(est);
            return map_mk_status(est);
        }
        auto check_env_fp = [&](const std::string& want_hex, const uint8_t got[MK_FINGERPRINT_BYTES],
                                const char* label) -> bool {
            if (want_hex.empty()) return true;
            std::string norm;
            if (!check_hex64_str(want_hex, norm)) {
                err = std::string("invalid ") + label + " hex digest";
                return false;
            }
            uint8_t want_b[MK_FINGERPRINT_BYTES];
            if (mk_hex_decode_32(norm.c_str(), want_b) != MK_OK ||
                !mk_ct_eq(got, want_b, MK_FINGERPRINT_BYTES)) {
                err = std::string("hybrid envelope ") + label + " mismatch";
                return false;
            }
            return true;
        };
        if (!check_env_fp(policy.expected_model_fingerprint, hyb_env.model_fingerprint, "model_fingerprint") ||
            !check_env_fp(policy.expected_tokenizer_fingerprint, hyb_env.tokenizer_fingerprint, "tokenizer_fingerprint") ||
            !check_env_fp(policy.expected_adapter_fingerprint, hyb_env.adapter_fingerprint, "adapter_fingerprint")) {
            return MongrelKvStatus::SecurityViolation;
        }
        if (has_manifest) {
            if (const JsonVal* jn = mobj.get("n_pos"); jn && jn->kind != JsonVal::Kind::Null) {
                if (jn->kind != JsonVal::Kind::Number || !jn->is_int || jn->ival < 0 ||
                    static_cast<uint64_t>(jn->ival) != hyb_env.n_pos) {
                    err = "hybrid manifest n_pos does not match binary envelope";
                    return MongrelKvStatus::SecurityViolation;
                }
            }
            if (const JsonVal* jt = mobj.get("tmax"); jt && jt->kind != JsonVal::Kind::Null) {
                if (jt->kind != JsonVal::Kind::Number || !jt->is_int || jt->ival < 0 ||
                    static_cast<uint64_t>(jt->ival) != hyb_env.tmax) {
                    err = "hybrid manifest tmax does not match binary envelope";
                    return MongrelKvStatus::SecurityViolation;
                }
            }
            if (const JsonVal* jf = mobj.get("family"); jf && jf->kind != JsonVal::Kind::Null) {
                const char* exp_fam = (fmt == MongrelKvFormat::Mhsp) ? "qwen4" : "cascade";
                if (jf->kind != JsonVal::Kind::String || jf->sval != exp_fam) {
                    err = "hybrid manifest family does not match binary envelope";
                    return MongrelKvStatus::SecurityViolation;
                }
            }
            if (const JsonVal* jr = mobj.get("representation_kind");
                jr && jr->kind == JsonVal::Kind::String && !jr->sval.empty()) {
                const char* exp_rep = (fmt == MongrelKvFormat::Mhsp) ? "qwen4_hybrid_state" : "cascade_hybrid_state";
                if (jr->sval != exp_rep) {
                    err = "hybrid manifest representation_kind does not match binary envelope";
                    return MongrelKvStatus::SecurityViolation;
                }
            }
            auto check_mf_fp = [&](const char* key, const uint8_t env_fp[MK_FINGERPRINT_BYTES],
                                   bool allow_empty) -> bool {
                const JsonVal* jv = mobj.get(key);
                if (!jv || jv->kind == JsonVal::Kind::Null) return true;
                if (jv->kind != JsonVal::Kind::String) {
                    err = std::string("hybrid manifest ") + key + " must be a string";
                    return false;
                }
                if (allow_empty && jv->sval.empty()) return true;
                return check_env_fp(jv->sval, env_fp, key);
            };
            if (!check_mf_fp("model_fingerprint", hyb_env.model_fingerprint, true) ||
                !check_mf_fp("tokenizer_fingerprint", hyb_env.tokenizer_fingerprint, true) ||
                !check_mf_fp("adapter_fingerprint", hyb_env.adapter_fingerprint, true) ||
                !check_mf_fp("prefix_token_sha256", hyb_env.prefix_token_sha256, false)) {
                return MongrelKvStatus::SecurityViolation;
            }
            // When the manifest is a full canonical MemoryPageManifest (or HMAC is active),
            // validate canonical `mk_manifest_t` schema and cross-check all bundle invariants
            // against `hyb_env` and `policy` without re-hashing `.raw` or `page_bytes`.
            if (hmac_active || mobj.get("memory_id") != nullptr) {
                if (!parsed_mk_mf.active) {
                    const mk_status_t pst = mk_manifest_parse(
                        manifest_bytes.data(), manifest_bytes.size(), &parsed_mk_mf.manifest);
                    if (pst != MK_OK) {
                        err = std::string("hybrid manifest/envelope bundle cross-check failed: ") + mk_status_str(pst);
                        return MongrelKvStatus::SecurityViolation;
                    }
                    parsed_mk_mf.active = true;
                }
                const mk_manifest_t& mf = parsed_mk_mf.manifest;
                const char* exp_fam = (fmt == MongrelKvFormat::Mhsp) ? "qwen4" : "cascade";
                auto check_mk_fp_env = [&](const mk_str_t& s, const uint8_t env_fp[MK_FINGERPRINT_BYTES]) -> bool {
                    uint8_t dec[MK_FINGERPRINT_BYTES];
                    return mk_str_decode_hex32_exact(s, dec) && (mk_ct_eq(env_fp, dec, MK_FINGERPRINT_BYTES) != 0);
                };
                if ((mf.has_enable_thinking && mf.enable_thinking != 0u) ||
                    (mf.has_captured_token_origin && mf.captured_token_origin != 0u) ||
                    (mf.content_hash.len > 0u && !verified_raw_ch) ||
                    (mf.checksum.len > 0u && !verified_raw_chk) ||
                    (mf.has_n_pos && mf.n_pos != hyb_env.n_pos) ||
                    (mf.has_tmax && mf.tmax != hyb_env.tmax) ||
                    (mf.has_family && !mk_str_ct_eq_cstr(mf.family, exp_fam)) ||
                    (mf.model_fingerprint.len > 0u && !check_mk_fp_env(mf.model_fingerprint, hyb_env.model_fingerprint)) ||
                    (mf.tokenizer_fingerprint.len > 0u && !check_mk_fp_env(mf.tokenizer_fingerprint, hyb_env.tokenizer_fingerprint)) ||
                    (mf.has_adapter_fingerprint && mf.adapter_fingerprint.len > 0u &&
                     !check_mk_fp_env(mf.adapter_fingerprint, hyb_env.adapter_fingerprint)) ||
                    (mf.has_prefix_token_sha256 && !check_mk_fp_env(mf.prefix_token_sha256, hyb_env.prefix_token_sha256)) ||
                    (!policy.expected_model_fingerprint.empty() &&
                     !mk_str_ct_eq_std(mf.model_fingerprint, policy.expected_model_fingerprint)) ||
                    (!policy.expected_tokenizer_fingerprint.empty() &&
                     !mk_str_ct_eq_std(mf.tokenizer_fingerprint, policy.expected_tokenizer_fingerprint)) ||
                    (!policy.expected_adapter_fingerprint.empty() &&
                     (!mf.has_adapter_fingerprint ||
                      !mk_str_ct_eq_std(mf.adapter_fingerprint, policy.expected_adapter_fingerprint)))) {
                    err = "hybrid manifest/envelope bundle cross-check failed: security violation";
                    return MongrelKvStatus::SecurityViolation;
                }
            }
        }
    } else if (fmt == MongrelKvFormat::Mkkv) {
        const int64_t delta_pos = req.pos_offset - static_cast<int64_t>(obs_origin);
        if (req.pos_offset > 0 || delta_pos != 0) {
            MkMkkvGuard mg;
            const mk_status_t pst = mk_mkkv_parse_compat(page_bytes.data(), page_bytes.size(), 0, &mg.page);
            if (pst != MK_OK) {
                err = std::string("MKKV parse failed: ") + mk_status_str(pst);
                return map_mk_status(pst);
            }
            for (size_t li = 0; li < mg.page.n_layers; ++li) {
                if (!mg.page.layers[li].is_global) {
                    err = "MKKV scopes carrying local SWA layers require pos_offset == 0 and delta_pos == 0";
                    return MongrelKvStatus::InvalidRequest;
                }
            }
        }
    }

    // Check optional expected_model_fingerprint for MKKV pages (hybrid pages verify envelope fingerprints too).
    if (!policy.expected_model_fingerprint.empty() && fmt == MongrelKvFormat::Mkkv) {
        const std::string want_m = policy.expected_model_fingerprint;
        if (manifest_model_fp.empty() || manifest_model_fp.size() != want_m.size() ||
            !mk_ct_eq(manifest_model_fp.c_str(), want_m.c_str(), want_m.size())) {
            err = "MKKV manifest model_fingerprint missing or mismatch";
            return MongrelKvStatus::SecurityViolation;
        }
    }

    const std::string iso_salt = mongrelkv_compute_cache_salt(
        req.tenant_id, req.pos_offset, observed_sp, observed_vo, {actual_sha_hex});
    if (iso_salt.empty()) {
        err = "failed to compute canonical MongrelKV prefix-cache isolation salt";
        return MongrelKvStatus::SecurityViolation;
    }

    out.format = fmt;
    out.wire_bytes = std::move(page_bytes);
    out.sha256_hex = actual_sha_hex;
    out.crc32 = actual_crc;
    out.observed_system_prompt_sha256 = observed_sp;
    out.observed_vo_basis_sha256 = observed_vo;
    out.has_observed_oscar_rv_folded = has_obs_folded;
    out.observed_oscar_rv_folded = obs_folded;
    out.has_captured_token_origin = has_obs_origin;
    out.captured_token_origin = obs_origin;
    out.isolation_salt = iso_salt;
    out.isolation_tag = mongrelkv_isolation_tag(out.isolation_salt);
    return MongrelKvStatus::Ok;
}

// ---- Fail-closed validators for CHSP and MKKV ----

MongrelKvStatus mongrelkv_validate_chsp_fail_closed(const uint8_t* wire,
                                                    size_t wire_len,
                                                    const MongrelKvPolicy& policy,
                                                    std::string& err) {
    MkChspGuard cg;
    const mk_status_t st = mk_chsp_decode(wire, wire_len, &cg.page);
    if (st != MK_OK) {
        err = std::string("CHSP decode failed: ") + mk_status_str(st);
        return map_mk_status(st);
    }
    uint8_t exp_m[MK_SHA256_BYTES], exp_t[MK_SHA256_BYTES], exp_a[MK_SHA256_BYTES];
    bool has_m = false, has_t = false, has_a = false;
    if (!decode_optional_fp_hex(policy.expected_model_fingerprint, exp_m, has_m, err) ||
        !decode_optional_fp_hex(policy.expected_tokenizer_fingerprint, exp_t, has_t, err) ||
        !decode_optional_fp_hex(policy.expected_adapter_fingerprint, exp_a, has_a, err)) {
        return MongrelKvStatus::InvalidRequest;
    }
    if (has_m && !mk_ct_eq(cg.page.envelope.model_fingerprint, exp_m, MK_SHA256_BYTES)) {
        err = "CHSP envelope model_fingerprint mismatch";
        return MongrelKvStatus::SecurityViolation;
    }
    if (has_t && !mk_ct_eq(cg.page.envelope.tokenizer_fingerprint, exp_t, MK_SHA256_BYTES)) {
        err = "CHSP envelope tokenizer_fingerprint mismatch";
        return MongrelKvStatus::SecurityViolation;
    }
    if (has_a && !mk_ct_eq(cg.page.envelope.adapter_fingerprint, exp_a, MK_SHA256_BYTES)) {
        err = "CHSP envelope adapter_fingerprint mismatch";
        return MongrelKvStatus::SecurityViolation;
    }
    err = "UnsupportedArchitecture: Strata does not run Cascade 3 / Mamba-2 (CHSP) models";
    return MongrelKvStatus::UnsupportedArchitecture;
}

MongrelKvStatus mongrelkv_validate_mkkv_fail_closed(const uint8_t* wire,
                                                    size_t wire_len,
                                                    std::string& err) {
    MkMkkvGuard mg;
    const mk_status_t st = mk_mkkv_parse_compat(wire, wire_len, 0, &mg.page);
    if (st != MK_OK) {
        err = std::string("MKKV parse failed: ") + mk_status_str(st);
        return map_mk_status(st);
    }
    err = "UnsupportedArchitecture: MKKV attention-only pages cannot hydrate Qwen4 GDN/PLE models (use MHSP v1/v2)";
    return MongrelKvStatus::UnsupportedArchitecture;
}

// ---- Sparse global-only MKKV v1/v2 hydration + FP64 RoPE rebasing + empty-SWA semantics ----

SparseGlobalKvCache::SparseGlobalKvCache(std::vector<SparseLayerConfig> layers, uint32_t max_tokens)
    : max_tokens_(max_tokens) {
    layers_.reserve(layers.size());
    for (const auto& lc : layers) {
        SparseKvLayerBuffer buf;
        buf.cfg = lc;
        const size_t stride = static_cast<size_t>(lc.n_kv_heads) * static_cast<size_t>(lc.head_dim);
        buf.k.assign(static_cast<size_t>(max_tokens) * stride, 0.0f);
        buf.v.assign(static_cast<size_t>(max_tokens) * stride, 0.0f);
        buf.populated.assign(max_tokens, 0u);
        layers_.push_back(std::move(buf));
    }
}

void SparseGlobalKvCache::clear() {
    for (auto& l : layers_) {
        std::fill(l.k.begin(), l.k.end(), 0.0f);
        std::fill(l.v.begin(), l.v.end(), 0.0f);
        std::fill(l.populated.begin(), l.populated.end(), 0u);
    }
    seq_len_ = 0;
    isolation_salt_.clear();
    isolation_tag_ = 0;
    swa_skips_.clear();
}

const SparseKvLayerBuffer* SparseGlobalKvCache::find_layer(uint16_t layer_id) const {
    for (const auto& l : layers_) {
        if (l.cfg.layer_id == layer_id) return &l;
    }
    return nullptr;
}

SparseKvLayerBuffer* SparseGlobalKvCache::find_layer_mut(uint16_t layer_id) {
    for (auto& l : layers_) {
        if (l.cfg.layer_id == layer_id) return &l;
    }
    return nullptr;
}

bool SparseGlobalKvCache::append_token_kv(uint16_t layer_id, const float* k_row, const float* v_row, size_t elems) {
    if (seq_len_ >= max_tokens_ || !k_row || !v_row) return false;
    SparseKvLayerBuffer* l = find_layer_mut(layer_id);
    if (!l) return false;
    const size_t stride = static_cast<size_t>(l->cfg.n_kv_heads) * static_cast<size_t>(l->cfg.head_dim);
    if (elems != stride) return false;
    const size_t off = static_cast<size_t>(seq_len_) * stride;
    std::memcpy(l->k.data() + off, k_row, stride * sizeof(float));
    std::memcpy(l->v.data() + off, v_row, stride * sizeof(float));
    l->populated[seq_len_] = 1u;
    return true;
}

void SparseGlobalKvCache::advance_seq_len(uint32_t new_len) {
    if (new_len <= max_tokens_) seq_len_ = new_len;
}

MongrelKvStatus SparseGlobalKvCache::hydrate_mkkv(const uint8_t* wire,
                                                  size_t wire_len,
                                                  int64_t pos_offset,
                                                  int64_t captured_token_origin,
                                                  const SparseRopeConfig& rope,
                                                  const std::string& isolation_salt,
                                                  bool strict_bolt_geometry,
                                                  std::string& err,
                                                  strata::glimmer::SharedKvPageCore* glimmer_pool,
                                                  int glimmer_slot) {
    err.clear();
    if (!wire || wire_len == 0) {
        err = "empty MKKV payload";
        return MongrelKvStatus::InvalidRequest;
    }
    if (pos_offset < 0 || pos_offset > 0xFFFFFFFFll ||
        captured_token_origin < 0 || captured_token_origin > 0xFFFFFFFFll) {
        err = "pos_offset and captured_token_origin must be in [0, 2^32 - 1]";
        return MongrelKvStatus::InvalidRequest;
    }

    MkMkkvGuard mg;
    const int parse_flags = strict_bolt_geometry ? 1 : 0;
    const mk_status_t pst = mk_mkkv_parse_compat(wire, wire_len, parse_flags, &mg.page);
    if (pst != MK_OK) {
        err = std::string("MKKV parse failed: ") + mk_status_str(pst);
        return map_mk_status(pst);
    }
    const mk_mkkv_page_t& mp = mg.page;
    // Overflow-checked span bound BEFORE adding pos_offset + n_tokens.
    if (static_cast<uint64_t>(pos_offset) > static_cast<uint64_t>(max_tokens_) ||
        static_cast<uint64_t>(mp.n_tokens) > static_cast<uint64_t>(max_tokens_) - static_cast<uint64_t>(pos_offset)) {
        err = "hydrated MKKV span exceeds cache max_tokens";
        return MongrelKvStatus::CapacityExceeded;
    }
    const int64_t end_pos = pos_offset + static_cast<int64_t>(mp.n_tokens);

    const int64_t delta_pos = pos_offset - captured_token_origin;
    bool page_has_local = false;
    for (size_t li = 0; li < mp.n_layers; ++li) {
        if (!mp.layers[li].is_global) { page_has_local = true; break; }
    }
    if (page_has_local && (delta_pos != 0 || pos_offset > 0)) {
        err = "MKKV scopes carrying local SWA layers require pos_offset == 0 and delta_pos == 0";
        return MongrelKvStatus::InvalidRequest;
    }
    if (delta_pos != 0) {
        if (rope.post_rope_k_norm) {
            err = "UnsupportedArchitecture: RoPE rebasing is mathematically invalid for post-RoPE K-norm models";
            return MongrelKvStatus::UnsupportedArchitecture;
        }
        if (!std::isfinite(rope.yarn_ext_factor) || rope.yarn_ext_factor != 0.0) {
            err = "UnsupportedArchitecture: RoPE rebasing does not support YaRN (ext_factor != 0)";
            return MongrelKvStatus::UnsupportedArchitecture;
        }
        if (!std::isfinite(rope.freq_base) || rope.freq_base <= 1.0 ||
            !std::isfinite(rope.freq_scale) || rope.freq_scale <= 0.0) {
            err = "invalid RoPE freq_base or freq_scale";
            return MongrelKvStatus::InvalidRequest;
        }
    }

    // Phase 1 (pure staging — ZERO mutation of live cache on any failure!):
    struct StagedLayer {
        size_t dst_idx = 0;
        std::vector<float> k;
        std::vector<float> v;
    };
    std::vector<StagedLayer> staged;
    staged.reserve(mp.n_layers);

    mk_rope_style_t mk_style = MK_ROPE_NONE;
    switch (rope.style) {
        case SparseRopeStyle::None: mk_style = MK_ROPE_NONE; break;
        case SparseRopeStyle::Norm: mk_style = MK_ROPE_NORM; break;
        case SparseRopeStyle::Neox: mk_style = MK_ROPE_NEOX; break;
        case SparseRopeStyle::Gemma4Proportional: mk_style = MK_ROPE_PROPORTIONAL; break;
    }

    std::vector<uint8_t> seen_dst(layers_.size(), 0u);
    for (size_t li = 0; li < mp.n_layers; ++li) {
        const mk_mkkv_layer_view_t& ml = mp.layers[li];
        size_t dst_idx = SIZE_MAX;
        for (size_t j = 0; j < layers_.size(); ++j) {
            if (layers_[j].cfg.layer_id == ml.layer_id) { dst_idx = j; break; }
        }
        if (dst_idx == SIZE_MAX) {
            err = "MKKV layer_id " + std::to_string(ml.layer_id) + " not present in target model";
            return MongrelKvStatus::UnsupportedArchitecture;
        }
        if (seen_dst[dst_idx] != 0u) {
            err = "MKKV duplicate layer_id " + std::to_string(ml.layer_id);
            return MongrelKvStatus::InvalidRequest;
        }
        seen_dst[dst_idx] = 1u;
        const SparseLayerConfig& lc = layers_[dst_idx].cfg;
        if (lc.n_kv_heads != mp.n_kv_heads || lc.head_dim != ml.head_dim) {
            err = "MKKV geometry mismatch on layer " + std::to_string(ml.layer_id);
            return MongrelKvStatus::UnsupportedArchitecture;
        }
        // Symmetric global vs local SWA layer-kind validation.
        if (static_cast<bool>(ml.is_global) != lc.is_global) {
            err = "MKKV layer_id " + std::to_string(ml.layer_id) +
                  (ml.is_global ? " is global but target layer is local SWA"
                                : " is local SWA but target layer is global");
            return MongrelKvStatus::UnsupportedArchitecture;
        }

        const size_t n_elems = static_cast<size_t>(mp.n_tokens) * mp.n_kv_heads * ml.head_dim;
        StagedLayer sl;
        sl.dst_idx = dst_idx;
        sl.k.assign(n_elems, 0.0f);
        sl.v.assign(n_elems, 0.0f);
        const mk_status_t dst = mk_mkkv_dequantize_layer(&mp, li, sl.k.data(), sl.v.data(), n_elems);
        if (dst != MK_OK) {
            err = std::string("MKKV dequantize failed: ") + mk_status_str(dst);
            return map_mk_status(dst);
        }
        // rot_dim == 0 means pure NoPE (NEVER coerce 0 to head_dim!).
        const uint32_t eff_hd = rope.head_dim ? rope.head_dim : ml.head_dim;
        if (rope.rot_dim > 0) {
            if (eff_hd != ml.head_dim || rope.rot_dim > eff_hd || (rope.rot_dim % 2u) != 0u) {
                err = "invalid RoPE head_dim / rot_dim for layer " + std::to_string(ml.layer_id);
                return MongrelKvStatus::UnsupportedArchitecture;
            }
        }
        if (delta_pos != 0 && mk_style != MK_ROPE_NONE && rope.rot_dim > 0) {
            mk_rope_params_t rp{};
            rp.style = mk_style;
            rp.head_dim = eff_hd;
            rp.rope_dim = rope.rot_dim;
            rp.rope_base = rope.freq_base;
            rp.freq_scale = rope.freq_scale;
            rp.has_k_norm_after_rope = rope.post_rope_k_norm ? 1 : 0;
            const size_t n_vecs = static_cast<size_t>(mp.n_tokens) * mp.n_kv_heads;
            const mk_status_t rst = mk_rope_rebase_keys_f32(sl.k.data(), n_vecs, delta_pos, &rp);
            if (rst != MK_OK) {
                err = std::string("RoPE key rebase failed: ") + mk_status_str(rst);
                return map_mk_status(rst);
            }
        }
        staged.push_back(std::move(sl));
    }

    // Fail closed if ANY KV-owning global full-attention layer of the loaded model is omitted
    // (never silently zero or leave stale global layers such as 29..59 on Gemma 4 30L/60L).
    for (size_t j = 0; j < layers_.size(); ++j) {
        if (layers_[j].cfg.is_global && seen_dst[j] == 0u) {
            err = "MKKV page omits required global attention layer " +
                  std::to_string(layers_[j].cfg.layer_id) +
                  " (incomplete global layer coverage is forbidden)";
            return MongrelKvStatus::UnsupportedArchitecture;
        }
    }

    // Phase 2 (atomic commit — cannot fail):
    // When switching isolation context (new tenant/request/page or unisolated reused cache),
    // scrub ALL prior-tenant SWA data across [0, max_tokens_) including [0, pos_offset) per spec/MKKV-v2.md §7!
    const bool new_isolation_ctx = isolation_salt.empty() || isolation_salt != isolation_salt_;
    if (new_isolation_ctx) {
        swa_skips_.clear();
        seq_len_ = 0;
    }

    std::vector<uint8_t> written(layers_.size(), 0u);
    for (const auto& sl : staged) {
        SparseKvLayerBuffer& dst = layers_[sl.dst_idx];
        const size_t stride = static_cast<size_t>(dst.cfg.n_kv_heads) * dst.cfg.head_dim;
        if (new_isolation_ctx) {
            // Clear stale tokens outside [pos_offset, end_pos) on context switch.
            std::fill(dst.k.begin(), dst.k.end(), 0.0f);
            std::fill(dst.v.begin(), dst.v.end(), 0.0f);
            std::fill(dst.populated.begin(), dst.populated.end(), 0u);
        }
        const size_t off = static_cast<size_t>(pos_offset) * stride;
        std::memcpy(dst.k.data() + off, sl.k.data(), sl.k.size() * sizeof(float));
        std::memcpy(dst.v.data() + off, sl.v.data(), sl.v.size() * sizeof(float));
        for (uint32_t t = 0; t < mp.n_tokens; ++t) {
            dst.populated[static_cast<size_t>(pos_offset + t)] = 1u;
        }
        written[sl.dst_idx] = 1u;
    }

    // Scrub omitted (SWA) layers: full [0, max_tokens_) on a new isolation context (eliminating any
    // prior-tenant data in [0, pos_offset) as well as [pos_offset, end_pos)), or [pos_offset, end_pos)
    // when appending another page under the SAME verified isolation_salt.
    bool any_omitted_swa = false;
    for (size_t j = 0; j < layers_.size(); ++j) {
        if (written[j]) continue;
        SparseKvLayerBuffer& dst = layers_[j];
        const size_t stride = static_cast<size_t>(dst.cfg.n_kv_heads) * dst.cfg.head_dim;
        if (new_isolation_ctx) {
            std::fill(dst.k.begin(), dst.k.end(), 0.0f);
            std::fill(dst.v.begin(), dst.v.end(), 0.0f);
            std::fill(dst.populated.begin(), dst.populated.end(), 0u);
        } else {
            const size_t off = static_cast<size_t>(pos_offset) * stride;
            const size_t cnt = static_cast<size_t>(mp.n_tokens) * stride;
            std::fill(dst.k.begin() + static_cast<std::ptrdiff_t>(off),
                      dst.k.begin() + static_cast<std::ptrdiff_t>(off + cnt), 0.0f);
            std::fill(dst.v.begin() + static_cast<std::ptrdiff_t>(off),
                      dst.v.begin() + static_cast<std::ptrdiff_t>(off + cnt), 0.0f);
            for (uint32_t t = 0; t < mp.n_tokens; ++t) {
                dst.populated[static_cast<size_t>(pos_offset + t)] = 0u;
            }
        }
        if (!dst.cfg.is_global) any_omitted_swa = true;
    }

    if (any_omitted_swa && end_pos > 0) {
        if (new_isolation_ctx) {
            swa_skips_.push_back({0, end_pos});
        } else if (mp.n_tokens > 0) {
            swa_skips_.push_back({pos_offset, end_pos});
        }
    }
    if (static_cast<uint32_t>(end_pos) > seq_len_) {
        seq_len_ = static_cast<uint32_t>(end_pos);
    }
    isolation_salt_ = isolation_salt;
    isolation_tag_ = mongrelkv_isolation_tag(isolation_salt);

    // Isolate the target Glimmer SharedKvPageCore slot so it can never publish into or hit text radix cache!
    if (glimmer_pool != nullptr && glimmer_slot >= 0) {
        glimmer_pool->set_slot_isolated(glimmer_slot, true, isolation_tag_);
    }
    return MongrelKvStatus::Ok;
}

std::vector<int64_t> SparseGlobalKvCache::visible_positions(uint16_t layer_id, int64_t query_pos) const {
    std::vector<int64_t> out;
    const SparseKvLayerBuffer* l = find_layer(layer_id);
    if (!l || query_pos < 0) return out;
    const int64_t max_p = std::min<int64_t>(query_pos, static_cast<int64_t>(max_tokens_) - 1);
    int64_t lo = 0;
    if (!l->cfg.is_global && l->cfg.swa_window > 0) {
        lo = std::max<int64_t>(0, query_pos - static_cast<int64_t>(l->cfg.swa_window) + 1);
    }
    out.reserve(static_cast<size_t>(std::max<int64_t>(0, max_p - lo + 1)));
    for (int64_t p = lo; p <= max_p; ++p) {
        if (!l->populated[static_cast<size_t>(p)]) continue;
        if (!l->cfg.is_global) {
            bool skipped = false;
            for (const auto& sp : swa_skips_) {
                if (p >= sp.begin && p < sp.end) { skipped = true; break; }
            }
            if (skipped) continue;
        }
        out.push_back(p);
    }
    return out;
}

bool SparseGlobalKvCache::attend_head(uint16_t layer_id, uint16_t kv_head, int64_t query_pos,
                                      const float* q_vec, std::vector<float>& out_vec, std::string& err) const {
    err.clear();
    const SparseKvLayerBuffer* l = find_layer(layer_id);
    if (!l || !q_vec || kv_head >= l->cfg.n_kv_heads) {
        err = "invalid layer_id, kv_head, or null query";
        return false;
    }
    const uint16_t hd = l->cfg.head_dim;
    const size_t stride = static_cast<size_t>(l->cfg.n_kv_heads) * hd;
    const size_t h_off = static_cast<size_t>(kv_head) * hd;
    const auto vis = visible_positions(layer_id, query_pos);
    out_vec.assign(hd, 0.0f);
    if (vis.empty()) return true;

    const double scale = 1.0 / std::sqrt(static_cast<double>(hd));
    std::vector<double> scores(vis.size(), 0.0);
    double max_s = -std::numeric_limits<double>::infinity();
    for (size_t i = 0; i < vis.size(); ++i) {
        const float* k_ptr = l->k.data() + static_cast<size_t>(vis[i]) * stride + h_off;
        double dot = 0.0;
        for (uint16_t d = 0; d < hd; ++d) dot += static_cast<double>(q_vec[d]) * static_cast<double>(k_ptr[d]);
        scores[i] = dot * scale;
        if (scores[i] > max_s) max_s = scores[i];
    }
    double denom = 0.0;
    for (double& s : scores) {
        s = std::exp(s - max_s);
        denom += s;
    }
    if (denom <= 0.0 || !std::isfinite(denom)) {
        err = "non-finite attention softmax denominator";
        return false;
    }
    std::vector<double> acc(hd, 0.0);
    for (size_t i = 0; i < vis.size(); ++i) {
        const double w = scores[i] / denom;
        const float* v_ptr = l->v.data() + static_cast<size_t>(vis[i]) * stride + h_off;
        for (uint16_t d = 0; d < hd; ++d) acc[d] += w * static_cast<double>(v_ptr[d]);
    }
    for (uint16_t d = 0; d < hd; ++d) out_vec[d] = static_cast<float>(acc[d]);
    return true;
}

// ---- Native MHSP v1/v2 <-> Strata Qwen4 `SavedConversation` hydration & extraction ----

MongrelKvStatus mongrelkv_mhsp_to_saved_conversation(const uint8_t* wire,
                                                     size_t wire_len,
                                                     const strata::bridge::HybridGeometry& geom,
                                                     const Qwen4MhspOptions& opts,
                                                     int64_t pos_offset,
                                                     const MongrelKvPolicy& policy,
                                                     const std::string& isolation_salt,
                                                     SavedConversation& out_conv,
                                                     Qwen4MhspHydrationMeta& out_meta,
                                                     std::string& err) {
    err.clear();
    if (pos_offset != 0) {
        err = "MHSP pages are full-prefix hybrid snapshots and require pos_offset == 0";
        return MongrelKvStatus::InvalidRequest;
    }

    MkMhspGuard mg;
    const mk_status_t dst = mk_mhsp_decode(wire, wire_len, &mg.page);
    if (dst != MK_OK) {
        err = std::string("MHSP decode failed: ") + mk_status_str(dst);
        return map_mk_status(dst);
    }
    const mk_mhsp_page_t& mp = mg.page;

    // Verify each configured hybrid envelope fingerprint independently in constant time.
    uint8_t exp_m[MK_SHA256_BYTES], exp_t[MK_SHA256_BYTES], exp_a[MK_SHA256_BYTES];
    bool has_m = false, has_t = false, has_a = false;
    if (!decode_optional_fp_hex(policy.expected_model_fingerprint, exp_m, has_m, err) ||
        !decode_optional_fp_hex(policy.expected_tokenizer_fingerprint, exp_t, has_t, err) ||
        !decode_optional_fp_hex(policy.expected_adapter_fingerprint, exp_a, has_a, err)) {
        return MongrelKvStatus::InvalidRequest;
    }
    if (has_m && !mk_ct_eq(mp.envelope.model_fingerprint, exp_m, MK_SHA256_BYTES)) {
        err = "MHSP envelope model_fingerprint mismatch";
        return MongrelKvStatus::SecurityViolation;
    }
    if (has_t && !mk_ct_eq(mp.envelope.tokenizer_fingerprint, exp_t, MK_SHA256_BYTES)) {
        err = "MHSP envelope tokenizer_fingerprint mismatch";
        return MongrelKvStatus::SecurityViolation;
    }
    if (has_a && !mk_ct_eq(mp.envelope.adapter_fingerprint, exp_a, MK_SHA256_BYTES)) {
        err = "MHSP envelope adapter_fingerprint mismatch";
        return MongrelKvStatus::SecurityViolation;
    }

    // Validate geometry against Strata HybridGeometry.
    const mk_mhsp_header_t& mh = mp.header;
    const uint32_t expected_conv_ch = 2u * mh.gdn_nk * mh.gdn_dk + mh.gdn_nv * mh.gdn_dv;
    if (mh.n_layers != geom.n_layers || mh.n_gdn != geom.n_gdn || mh.n_qsa != geom.n_qsa ||
        mh.n_kv_heads != geom.qsa_kv_heads || mh.head_dim != geom.qsa_head_dim ||
        mh.idx_hd != geom.idx_dim || mh.gdn_nk != geom.gdn_hk || mh.gdn_nv != geom.gdn_hv ||
        mh.gdn_dk != geom.gdn_dk || mh.gdn_dv != geom.gdn_dv ||
        expected_conv_ch != geom.conv_channels || mh.gdn_dconv != geom.conv_hist + 1u ||
        mh.hidden != geom.d_embed) {
        err = "MHSP geometry does not match Strata Qwen4 HybridGeometry";
        return MongrelKvStatus::UnsupportedArchitecture;
    }
    if (geom.gdn_hk == 0 || (geom.gdn_hv % geom.gdn_hk) != 0) {
        err = "invalid Strata HybridGeometry GDN head counts";
        return MongrelKvStatus::InvalidRequest;
    }
    const uint32_t idx_block = geom.idx_block ? geom.idx_block : kQwen4IdxBlock;
    if (geom.idx_dim > 0 && mh.idx_kpool != idx_block) {
        err = "MHSP idx_kpool does not match Strata HybridGeometry idx_block";
        return MongrelKvStatus::UnsupportedArchitecture;
    }
    const uint32_t vpk = geom.gdn_hv / geom.gdn_hk;
    const uint32_t n_pos = mp.envelope.n_pos;
    if (n_pos == 0 || mp.tok_hist_len != n_pos) {
        err = "MHSP n_pos / tok_hist length mismatch";
        return MongrelKvStatus::InvalidRequest;
    }

    // Constant-time verification of prefix_token_sha256 against tok_hist (default ON).
    if (opts.verify_prefix_token_sha256) {
        uint8_t got_th[MK_SHA256_BYTES];
        if constexpr (std::endian::native == std::endian::little) {
            mongrelkv_sha256(reinterpret_cast<const uint8_t*>(mp.tok_hist),
                             static_cast<size_t>(n_pos) * 4u, got_th);
        } else {
            std::vector<uint8_t> tok_le(static_cast<size_t>(n_pos) * 4u);
            for (uint32_t i = 0; i < n_pos; ++i) {
                const uint32_t v = static_cast<uint32_t>(mp.tok_hist[i]);
                tok_le[i * 4 + 0] = static_cast<uint8_t>(v & 0xFFu);
                tok_le[i * 4 + 1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
                tok_le[i * 4 + 2] = static_cast<uint8_t>((v >> 16) & 0xFFu);
                tok_le[i * 4 + 3] = static_cast<uint8_t>((v >> 24) & 0xFFu);
            }
            mongrelkv_sha256(tok_le.data(), tok_le.size(), got_th);
        }
        if (!mk_ct_eq(got_th, mp.envelope.prefix_token_sha256, MK_SHA256_BYTES)) {
            err = "MHSP prefix_token_sha256 does not match tok_hist";
            return MongrelKvStatus::SecurityViolation;
        }
    }

    if (opts.kv_page_size <= 0) {
        err = "invalid Strata kv_page_size";
        return MongrelKvStatus::InvalidRequest;
    }
    if (opts.target_kv_format != 0 && opts.target_kv_format != 1) {
        err = "UnsupportedArchitecture: Strata MongrelKV MHSP hydration requires --kv fp16 or non-rotated --kv int8";
        return MongrelKvStatus::UnsupportedArchitecture;
    }
    if (opts.target_kv_format == 1 && (geom.qsa_head_dim % 64u) != 0u) {
        err = "UnsupportedArchitecture: Strata --kv int8 requires head_dim divisible by 64";
        return MongrelKvStatus::UnsupportedArchitecture;
    }
    if (mh.kv_type != MK_HYBRID_KV_F16 && mh.kv_type != MK_HYBRID_KV_Q8_0) {
        err = "unsupported MHSP kv_type";
        return MongrelKvStatus::InvalidRequest;
    }
    if (mh.kv_type == MK_HYBRID_KV_Q8_0 && (geom.qsa_head_dim % 32u) != 0u) {
        err = "MHSP Q8_0 K/V requires head_dim divisible by 32";
        return MongrelKvStatus::InvalidRequest;
    }

    // Fused zero-intermediate-allocation KV packer (thread-safe per layer).
    // `already_validated_finite` is true because `mk_mhsp_decode` already ran `mk_hybrid_kv_validate_finite`
    // over every layer's K/V buffers.
    auto pack_kv_to_strata_paged = [&](const uint8_t* k_src, const uint8_t* v_src, size_t kv_len,
                                       bool already_validated_finite,
                                       ConversationKv& ckv, std::string& local_err) -> MongrelKvStatus {
        const int64_t ps = opts.kv_page_size;
        const uint32_t psu = static_cast<uint32_t>(ps);
        const int64_t cells = ((static_cast<int64_t>(n_pos) + ps - 1) / ps) * ps;
        const uint32_t kh = geom.qsa_kv_heads;
        const uint32_t hd = geom.qsa_head_dim;
        const size_t total = static_cast<size_t>(n_pos) * kh * hd;
        const uint32_t full_pages = n_pos / psu;
        const uint32_t rem_pos = n_pos % psu;

        ckv.format = opts.target_kv_format;
        ckv.cells = cells;
        ckv.heads = static_cast<int64_t>(kh);
        ckv.head_dim = static_cast<int64_t>(hd);
        ckv.page_size = ps;
        ckv.idx_dim = static_cast<int64_t>(geom.idx_dim);

        if (mh.kv_type == MK_HYBRID_KV_F16) {
            if (kv_len != total * 2u) {
                local_err = "MHSP F16 K/V byte length mismatch";
                return MongrelKvStatus::InvalidRequest;
            }
        } else {
            const size_t n_blocks = total / 32u;
            if (kv_len != n_blocks * 34u) {
                local_err = "MHSP Q8_0 K/V byte length mismatch";
                return MongrelKvStatus::InvalidRequest;
            }
        }

        auto acquire_buf = [](ConversationBuffer& dst, size_t nbytes,
                              std::vector<uint8_t>& fallback, uint8_t*& ptr_out) -> bool {
            dst.resize(0);
            if (nbytes == 0u) {
                ptr_out = nullptr;
                return true;
            }
            if (nbytes <= ConversationBuffer::segment_bytes) {
                dst.resize_for_overwrite(nbytes);
                uint8_t* direct = nullptr;
                size_t got = 0u;
                const bool ok = dst.visit(0u, nbytes, [&](uint8_t* p, size_t n, size_t) {
                    direct = p;
                    got = n;
                    return true;
                });
                if (ok && direct && got == nbytes) {
                    ptr_out = direct;
                    return true;
                }
            }
            fallback.resize(nbytes);
            ptr_out = fallback.data();
            return true;
        };

        auto flush_fallback = [](ConversationBuffer& dst, const std::vector<uint8_t>& fallback) -> bool {
            if (fallback.empty()) return true;
            return write_conv_buf(dst, fallback.data(), fallback.size());
        };

        if (opts.target_kv_format == 0) {
            const size_t row_bytes = static_cast<size_t>(hd) * sizeof(uint16_t);
            const size_t buf_bytes = static_cast<size_t>(cells) * kh * row_bytes;
            std::vector<uint8_t> kp_fb, vp_fb;
            uint8_t* kp_bytes = nullptr;
            uint8_t* vp_bytes = nullptr;
            acquire_buf(ckv.k, buf_bytes, kp_fb, kp_bytes);
            acquire_buf(ckv.v, buf_bytes, vp_fb, vp_bytes);

            if (mh.kv_type == MK_HYBRID_KV_F16) {
                if constexpr (std::endian::native == std::endian::little) {
                    if (already_validated_finite) {
                        for (uint32_t pg = 0; pg < full_pages; ++pg) {
                            const uint32_t pos_base = pg * psu;
                            for (uint32_t h = 0; h < kh; ++h) {
                                uint8_t* kd = kp_bytes + (static_cast<size_t>(pg) * kh + h) * psu * row_bytes;
                                uint8_t* vd = vp_bytes + (static_cast<size_t>(pg) * kh + h) * psu * row_bytes;
                                for (uint32_t off = 0; off < psu; ++off) {
                                    const size_t sbyte = (static_cast<size_t>(pos_base + off) * kh + h) * row_bytes;
                                    std::memcpy(kd + static_cast<size_t>(off) * row_bytes, k_src + sbyte, row_bytes);
                                    std::memcpy(vd + static_cast<size_t>(off) * row_bytes, v_src + sbyte, row_bytes);
                                }
                            }
                        }
                        if (rem_pos > 0u) {
                            const uint32_t pos_base = full_pages * psu;
                            const size_t pad_bytes = static_cast<size_t>(psu - rem_pos) * row_bytes;
                            for (uint32_t h = 0; h < kh; ++h) {
                                uint8_t* kd = kp_bytes + (static_cast<size_t>(full_pages) * kh + h) * psu * row_bytes;
                                uint8_t* vd = vp_bytes + (static_cast<size_t>(full_pages) * kh + h) * psu * row_bytes;
                                for (uint32_t off = 0; off < rem_pos; ++off) {
                                    const size_t sbyte = (static_cast<size_t>(pos_base + off) * kh + h) * row_bytes;
                                    std::memcpy(kd + static_cast<size_t>(off) * row_bytes, k_src + sbyte, row_bytes);
                                    std::memcpy(vd + static_cast<size_t>(off) * row_bytes, v_src + sbyte, row_bytes);
                                }
                                std::memset(kd + static_cast<size_t>(rem_pos) * row_bytes, 0, pad_bytes);
                                std::memset(vd + static_cast<size_t>(rem_pos) * row_bytes, 0, pad_bytes);
                            }
                        }
                    } else {
                        for (uint32_t pg = 0; pg < full_pages + (rem_pos > 0u ? 1u : 0u); ++pg) {
                            const uint32_t lim = (pg < full_pages) ? psu : rem_pos;
                            const uint32_t pos_base = pg * psu;
                            for (uint32_t h = 0; h < kh; ++h) {
                                uint8_t* kd = kp_bytes + (static_cast<size_t>(pg) * kh + h) * psu * row_bytes;
                                uint8_t* vd = vp_bytes + (static_cast<size_t>(pg) * kh + h) * psu * row_bytes;
                                for (uint32_t off = 0; off < lim; ++off) {
                                    const size_t sbyte = (static_cast<size_t>(pos_base + off) * kh + h) * row_bytes;
                                    const uint8_t* ks = k_src + sbyte;
                                    const uint8_t* vs = v_src + sbyte;
                                    uint8_t* kdo = kd + static_cast<size_t>(off) * row_bytes;
                                    uint8_t* vdo = vd + static_cast<size_t>(off) * row_bytes;
                                    for (uint32_t d = 0; d < hd; ++d) {
                                        const uint16_t hk = static_cast<uint16_t>(ks[d * 2u]) |
                                                            (static_cast<uint16_t>(ks[d * 2u + 1u]) << 8);
                                        const uint16_t hv = static_cast<uint16_t>(vs[d * 2u]) |
                                                            (static_cast<uint16_t>(vs[d * 2u + 1u]) << 8);
                                        if ((hk & 0x7C00u) == 0x7C00u || (hv & 0x7C00u) == 0x7C00u) {
                                            local_err = "non-finite F16 K/V value in MHSP";
                                            return MongrelKvStatus::InvalidRequest;
                                        }
                                    }
                                    std::memcpy(kdo, ks, row_bytes);
                                    std::memcpy(vdo, vs, row_bytes);
                                }
                                if (lim < psu) {
                                    const size_t pad_bytes = static_cast<size_t>(psu - lim) * row_bytes;
                                    std::memset(kd + static_cast<size_t>(lim) * row_bytes, 0, pad_bytes);
                                    std::memset(vd + static_cast<size_t>(lim) * row_bytes, 0, pad_bytes);
                                }
                            }
                        }
                    }
                } else {
                    for (uint32_t pg = 0; pg < full_pages + (rem_pos > 0u ? 1u : 0u); ++pg) {
                        const uint32_t lim = (pg < full_pages) ? psu : rem_pos;
                        const uint32_t pos_base = pg * psu;
                        for (uint32_t h = 0; h < kh; ++h) {
                            uint8_t* kd = kp_bytes + (static_cast<size_t>(pg) * kh + h) * psu * row_bytes;
                            uint8_t* vd = vp_bytes + (static_cast<size_t>(pg) * kh + h) * psu * row_bytes;
                            for (uint32_t off = 0; off < lim; ++off) {
                                const size_t sbyte = (static_cast<size_t>(pos_base + off) * kh + h) * row_bytes;
                                uint8_t* kdo = kd + static_cast<size_t>(off) * row_bytes;
                                uint8_t* vdo = vd + static_cast<size_t>(off) * row_bytes;
                                for (uint32_t d = 0; d < hd; ++d) {
                                    const uint16_t hk = static_cast<uint16_t>(k_src[sbyte + d * 2u]) |
                                                        (static_cast<uint16_t>(k_src[sbyte + d * 2u + 1u]) << 8);
                                    const uint16_t hv = static_cast<uint16_t>(v_src[sbyte + d * 2u]) |
                                                        (static_cast<uint16_t>(v_src[sbyte + d * 2u + 1u]) << 8);
                                    if (!already_validated_finite &&
                                        ((hk & 0x7C00u) == 0x7C00u || (hv & 0x7C00u) == 0x7C00u)) {
                                        local_err = "non-finite F16 K/V value in MHSP";
                                        return MongrelKvStatus::InvalidRequest;
                                    }
                                    std::memcpy(kdo + d * 2u, &hk, 2u);
                                    std::memcpy(vdo + d * 2u, &hv, 2u);
                                }
                            }
                            if (lim < psu) {
                                const size_t pad_bytes = static_cast<size_t>(psu - lim) * row_bytes;
                                std::memset(kd + static_cast<size_t>(lim) * row_bytes, 0, pad_bytes);
                                std::memset(vd + static_cast<size_t>(lim) * row_bytes, 0, pad_bytes);
                            }
                        }
                    }
                }
            } else {
                // Fused Q8_0 -> FP16 directly into paged destination (zero intermediate kf/vf allocations).
                const uint32_t blocks_per_head = hd / 32u;
                const size_t src_row_bytes = static_cast<size_t>(blocks_per_head) * 34u;
                auto convert_q8_row = [&](const uint8_t* src_row, uint8_t* dst_row) -> MongrelKvStatus {
#if defined(__x86_64__) || defined(_M_X64)
                    if constexpr (std::endian::native == std::endian::little) {
                        if (x86_features().f16c_avx) {
                            bool scale_bad = false;
                            if (!q8_0_row_to_f16_f16c(src_row, blocks_per_head, dst_row, scale_bad)) {
                                local_err = scale_bad ? "non-finite Q8_0 K/V scale in MHSP"
                                                      : "MHSP K/V value overflows FP16";
                                return MongrelKvStatus::InvalidRequest;
                            }
                            return MongrelKvStatus::Ok;
                        }
                    }
#endif
                    for (uint32_t b = 0; b < blocks_per_head; ++b) {
                        const uint8_t* bp = src_row + static_cast<size_t>(b) * 34u;
                        const uint16_t sh = static_cast<uint16_t>(bp[0]) | (static_cast<uint16_t>(bp[1]) << 8);
                        if ((sh & 0x7C00u) == 0x7C00u) {
                            local_err = "non-finite Q8_0 K/V scale in MHSP";
                            return MongrelKvStatus::InvalidRequest;
                        }
                        const float scale = f16_bits_to_f32(sh);
                        const uint8_t* qb = bp + 2u;
                        uint8_t* outp = dst_row + static_cast<size_t>(b) * 64u;
                        for (uint32_t j = 0; j < 32u; ++j) {
                            const float v = scale * static_cast<float>(static_cast<int8_t>(qb[j]));
                            const uint16_t h16 = f32_to_f16_bits(v);
                            if ((h16 & 0x7C00u) == 0x7C00u) {
                                local_err = "MHSP K/V value overflows FP16";
                                return MongrelKvStatus::InvalidRequest;
                            }
                            std::memcpy(outp + j * 2u, &h16, 2u);
                        }
                    }
                    return MongrelKvStatus::Ok;
                };

                const uint32_t total_pages = full_pages + (rem_pos > 0u ? 1u : 0u);
                for (uint32_t pg = 0; pg < total_pages; ++pg) {
                    const uint32_t lim = (pg < full_pages) ? psu : rem_pos;
                    const uint32_t pos_base = pg * psu;
                    for (uint32_t h = 0; h < kh; ++h) {
                        uint8_t* kd = kp_bytes + (static_cast<size_t>(pg) * kh + h) * psu * row_bytes;
                        uint8_t* vd = vp_bytes + (static_cast<size_t>(pg) * kh + h) * psu * row_bytes;
                        for (uint32_t off = 0; off < lim; ++off) {
                            const size_t sbyte = (static_cast<size_t>(pos_base + off) * kh + h) * src_row_bytes;
                            auto st = convert_q8_row(k_src + sbyte, kd + static_cast<size_t>(off) * row_bytes);
                            if (st != MongrelKvStatus::Ok) return st;
                            st = convert_q8_row(v_src + sbyte, vd + static_cast<size_t>(off) * row_bytes);
                            if (st != MongrelKvStatus::Ok) return st;
                        }
                        if (lim < psu) {
                            const size_t pad_bytes = static_cast<size_t>(psu - lim) * row_bytes;
                            std::memset(kd + static_cast<size_t>(lim) * row_bytes, 0, pad_bytes);
                            std::memset(vd + static_cast<size_t>(lim) * row_bytes, 0, pad_bytes);
                        }
                    }
                }
            }

            if (!flush_fallback(ckv.k, kp_fb) || !flush_fallback(ckv.v, vp_fb)) {
                local_err = "failed to write FP16 paged ConversationKv K/V buffers";
                return MongrelKvStatus::CapacityExceeded;
            }
            return MongrelKvStatus::Ok;
        }

        // target_kv_format == 1: Strata --kv int8 (64-element groups, int8_t codes + fp16 scales matching kv_q8.cu).
        // Fused directly from F16 or Q8_0 wire bytes using a 64-float stack buffer (zero full-layer kf/vf allocations).
        const uint32_t groups = hd / 64u;
        const size_t q_row_bytes = static_cast<size_t>(hd);
        const size_t s_row_bytes = static_cast<size_t>(groups) * sizeof(uint16_t);
        const size_t q_buf_bytes = static_cast<size_t>(cells) * kh * q_row_bytes;
        const size_t s_buf_bytes = static_cast<size_t>(cells) * kh * s_row_bytes;

        std::vector<uint8_t> kq_fb, vq_fb, ks_fb, vs_fb;
        uint8_t* kq_bytes = nullptr;
        uint8_t* vq_bytes = nullptr;
        uint8_t* ks_bytes = nullptr;
        uint8_t* vs_bytes = nullptr;
        acquire_buf(ckv.k, q_buf_bytes, kq_fb, kq_bytes);
        acquire_buf(ckv.v, q_buf_bytes, vq_fb, vq_bytes);
        acquire_buf(ckv.k_scale, s_buf_bytes, ks_fb, ks_bytes);
        acquire_buf(ckv.v_scale, s_buf_bytes, vs_fb, vs_bytes);

        const uint32_t total_pages = full_pages + (rem_pos > 0u ? 1u : 0u);
        alignas(32) float tmp[64];
        if (mh.kv_type == MK_HYBRID_KV_F16) {
            const size_t src_row_bytes = static_cast<size_t>(hd) * 2u;
            for (uint32_t pg = 0; pg < total_pages; ++pg) {
                const uint32_t lim = (pg < full_pages) ? psu : rem_pos;
                const uint32_t pos_base = pg * psu;
                for (uint32_t h = 0; h < kh; ++h) {
                    const size_t row_base = (static_cast<size_t>(pg) * kh + h) * psu;
                    uint8_t* kqd = kq_bytes + row_base * q_row_bytes;
                    uint8_t* vqd = vq_bytes + row_base * q_row_bytes;
                    uint8_t* ksd = ks_bytes + row_base * s_row_bytes;
                    uint8_t* vsd = vs_bytes + row_base * s_row_bytes;
                    for (uint32_t off = 0; off < lim; ++off) {
                        const size_t sbyte = (static_cast<size_t>(pos_base + off) * kh + h) * src_row_bytes;
                        const uint8_t* ks = k_src + sbyte;
                        const uint8_t* vs = v_src + sbyte;
                        uint8_t* kqo = kqd + static_cast<size_t>(off) * q_row_bytes;
                        uint8_t* vqo = vqd + static_cast<size_t>(off) * q_row_bytes;
                        uint8_t* kso = ksd + static_cast<size_t>(off) * s_row_bytes;
                        uint8_t* vso = vsd + static_cast<size_t>(off) * s_row_bytes;
                        for (uint32_t g = 0; g < groups; ++g) {
                            if (!decode_f16_group_64(ks + static_cast<size_t>(g) * 128u, already_validated_finite, tmp)) {
                                local_err = "non-finite F16 K/V value in MHSP";
                                return MongrelKvStatus::InvalidRequest;
                            }
                            if (!quant_g64_f32_to_i8(tmp, kqo + static_cast<size_t>(g) * 64u,
                                                     kso + static_cast<size_t>(g) * 2u)) {
                                local_err = "MHSP K/V scale overflows FP16 for Strata --kv int8";
                                return MongrelKvStatus::InvalidRequest;
                            }
                            if (!decode_f16_group_64(vs + static_cast<size_t>(g) * 128u, already_validated_finite, tmp)) {
                                local_err = "non-finite F16 K/V value in MHSP";
                                return MongrelKvStatus::InvalidRequest;
                            }
                            if (!quant_g64_f32_to_i8(tmp, vqo + static_cast<size_t>(g) * 64u,
                                                     vso + static_cast<size_t>(g) * 2u)) {
                                local_err = "MHSP K/V scale overflows FP16 for Strata --kv int8";
                                return MongrelKvStatus::InvalidRequest;
                            }
                        }
                    }
                    if (lim < psu) {
                        const size_t pad_q = static_cast<size_t>(psu - lim) * q_row_bytes;
                        const size_t pad_s = static_cast<size_t>(psu - lim) * s_row_bytes;
                        std::memset(kqd + static_cast<size_t>(lim) * q_row_bytes, 0, pad_q);
                        std::memset(vqd + static_cast<size_t>(lim) * q_row_bytes, 0, pad_q);
                        std::memset(ksd + static_cast<size_t>(lim) * s_row_bytes, 0, pad_s);
                        std::memset(vsd + static_cast<size_t>(lim) * s_row_bytes, 0, pad_s);
                    }
                }
            }
        } else {
            // Q8_0 -> INT8-g64: each 64-element group spans 2 Q8_0 blocks (68 bytes).
            const size_t src_row_bytes = static_cast<size_t>(groups) * 68u;
            for (uint32_t pg = 0; pg < total_pages; ++pg) {
                const uint32_t lim = (pg < full_pages) ? psu : rem_pos;
                const uint32_t pos_base = pg * psu;
                for (uint32_t h = 0; h < kh; ++h) {
                    const size_t row_base = (static_cast<size_t>(pg) * kh + h) * psu;
                    uint8_t* kqd = kq_bytes + row_base * q_row_bytes;
                    uint8_t* vqd = vq_bytes + row_base * q_row_bytes;
                    uint8_t* ksd = ks_bytes + row_base * s_row_bytes;
                    uint8_t* vsd = vs_bytes + row_base * s_row_bytes;
                    for (uint32_t off = 0; off < lim; ++off) {
                        const size_t sbyte = (static_cast<size_t>(pos_base + off) * kh + h) * src_row_bytes;
                        const uint8_t* ks = k_src + sbyte;
                        const uint8_t* vs = v_src + sbyte;
                        uint8_t* kqo = kqd + static_cast<size_t>(off) * q_row_bytes;
                        uint8_t* vqo = vqd + static_cast<size_t>(off) * q_row_bytes;
                        uint8_t* kso = ksd + static_cast<size_t>(off) * s_row_bytes;
                        uint8_t* vso = vsd + static_cast<size_t>(off) * s_row_bytes;
                        for (uint32_t g = 0; g < groups; ++g) {
                            if (!decode_q8_0_pair_64(ks + static_cast<size_t>(g) * 68u, tmp)) {
                                local_err = "non-finite Q8_0 K/V scale in MHSP";
                                return MongrelKvStatus::InvalidRequest;
                            }
                            if (!quant_g64_f32_to_i8(tmp, kqo + static_cast<size_t>(g) * 64u,
                                                     kso + static_cast<size_t>(g) * 2u)) {
                                local_err = "MHSP K/V scale overflows FP16 for Strata --kv int8";
                                return MongrelKvStatus::InvalidRequest;
                            }
                            if (!decode_q8_0_pair_64(vs + static_cast<size_t>(g) * 68u, tmp)) {
                                local_err = "non-finite Q8_0 K/V scale in MHSP";
                                return MongrelKvStatus::InvalidRequest;
                            }
                            if (!quant_g64_f32_to_i8(tmp, vqo + static_cast<size_t>(g) * 64u,
                                                     vso + static_cast<size_t>(g) * 2u)) {
                                local_err = "MHSP K/V scale overflows FP16 for Strata --kv int8";
                                return MongrelKvStatus::InvalidRequest;
                            }
                        }
                    }
                    if (lim < psu) {
                        const size_t pad_q = static_cast<size_t>(psu - lim) * q_row_bytes;
                        const size_t pad_s = static_cast<size_t>(psu - lim) * s_row_bytes;
                        std::memset(kqd + static_cast<size_t>(lim) * q_row_bytes, 0, pad_q);
                        std::memset(vqd + static_cast<size_t>(lim) * q_row_bytes, 0, pad_q);
                        std::memset(ksd + static_cast<size_t>(lim) * s_row_bytes, 0, pad_s);
                        std::memset(vsd + static_cast<size_t>(lim) * s_row_bytes, 0, pad_s);
                    }
                }
            }
        }

        if (!flush_fallback(ckv.k, kq_fb) || !flush_fallback(ckv.v, vq_fb) ||
            !flush_fallback(ckv.k_scale, ks_fb) || !flush_fallback(ckv.v_scale, vs_fb)) {
            local_err = "failed to write INT8 paged ConversationKv K/V buffers";
            return MongrelKvStatus::CapacityExceeded;
        }
        return MongrelKvStatus::Ok;
    };

    // Two-phase staging into a fresh SavedConversation (target untouched on any failure).
    SavedConversation staged;
    staged.cvec = true;
    staged.layer_lo = 0;
    staged.layer_hi = static_cast<int64_t>(geom.n_layers);
    if (opts.has_model_geometry_key) {
        staged.geometry = opts.model_geometry_key;
    } else {
        staged.geometry = {
            static_cast<int64_t>(geom.d_embed),
            static_cast<int64_t>(geom.n_layers),
            static_cast<int64_t>(geom.qsa_interval),
            static_cast<int64_t>(geom.gdn_dk),
            static_cast<int64_t>(geom.gdn_hk),
            static_cast<int64_t>(geom.gdn_hv),
            static_cast<int64_t>(geom.conv_hist + 1u),
            static_cast<int64_t>(geom.conv_channels),
            static_cast<int64_t>(geom.gdn_hv * geom.gdn_dv),
            static_cast<int64_t>(geom.qsa_kv_heads),
            static_cast<int64_t>(geom.qsa_kv_heads),
            static_cast<int64_t>(geom.qsa_head_dim),
            static_cast<int64_t>(geom.idx_dim > 0 ? 4 : 0),
            static_cast<int64_t>(geom.idx_dim),
            static_cast<int64_t>(mh.hc),
            static_cast<int64_t>(0),
            static_cast<int64_t>(0),
            static_cast<int64_t>(0),
        };
    }
    staged.mongrel_kv_isolated = true;
    staged.cache_isolation_tag = mongrelkv_isolation_tag(isolation_salt);
    staged.cache_salt = isolation_salt;

    staged.live.ids.assign(mp.tok_hist, mp.tok_hist + n_pos);

    const size_t gdn_state_elems = static_cast<size_t>(geom.gdn_hv) * geom.gdn_dk * geom.gdn_dv;
    const size_t gdn_conv_elems = static_cast<size_t>(geom.conv_channels) * geom.conv_hist;
    const size_t gdn_layer_floats = gdn_state_elems + gdn_conv_elems;
    const uint32_t idx_dim = geom.idx_dim;
    const uint32_t block = idx_block;
    const uint32_t n_complete_blocks = n_pos / block;
    const int64_t pooled_rows = static_cast<int64_t>(n_complete_blocks) + 1;

    Qwen4MhspHydrationMeta meta;
    meta.n_pos = n_pos;
    meta.n_layers = mh.n_layers;
    meta.kv_type = mh.kv_type;
    meta.recurrent_quant = static_cast<uint32_t>(mp.envelope.recurrent_quant);
    meta.ple_conv_k = mh.ple_conv_k;
    meta.ple_ngram = mh.ple_ngram;
    meta.hc = mh.hc;
    if (mp.last_h_nextn && mp.last_h_nextn_len > 0) {
        meta.last_h_nextn.assign(mp.last_h_nextn, mp.last_h_nextn + mp.last_h_nextn_len);
    }

    // Pass 1: validate all layer metadata and PLE dimensions before allocating or spawning threads.
    struct GdnTask {
        size_t row_idx = 0;
        uint32_t gdn_idx = 0;
    };
    struct QsaTask {
        size_t row_idx = 0;
        uint32_t dst_kv_idx = 0;
        bool is_mtp = false;
    };
    std::vector<GdnTask> gdn_tasks;
    std::vector<QsaTask> qsa_tasks;
    gdn_tasks.reserve(geom.n_gdn);
    qsa_tasks.reserve(static_cast<size_t>(geom.n_qsa) + 1u);

    uint32_t seen_gdn = 0;
    uint32_t seen_qsa = 0;
    std::vector<uint8_t> seen_layer(geom.n_layers, 0u);
    bool seen_mtp = false;
    bool have_mtp_kv = false;
    size_t mtp_row_idx = 0;
    size_t total_work_bytes = 0;

    for (size_t ri = 0; ri < mp.n_layer_rows; ++ri) {
        const mk_mhsp_layer_t& lr = mp.layers[ri];
        if (lr.row.layer_type == MK_MHSP_LAYER_TYPE_GDN) {
            if (lr.row.layer_id >= geom.n_layers || seen_layer[lr.row.layer_id]) {
                err = "MHSP GDN layer_id out of range or duplicated";
                return MongrelKvStatus::InvalidRequest;
            }
            seen_layer[lr.row.layer_id] = 1u;
            if (seen_gdn >= geom.n_gdn) {
                err = "MHSP has more GDN layers than Strata HybridGeometry";
                return MongrelKvStatus::UnsupportedArchitecture;
            }
            if ((lr.row.presence & MK_MHSP_PRESENCE_GDN) == 0 ||
                (lr.row.presence & MK_MHSP_PRESENCE_CONV) == 0 ||
                !lr.gdn_state || !lr.gdn_conv_state ||
                lr.gdn_state_len != gdn_state_elems || lr.gdn_conv_len != gdn_conv_elems) {
                err = "MHSP GDN layer missing state or conv payload";
                return MongrelKvStatus::InvalidRequest;
            }
            gdn_tasks.push_back({ri, seen_gdn});
            total_work_bytes += gdn_layer_floats * sizeof(float);
            ++seen_gdn;
        } else if (lr.row.layer_type == MK_MHSP_LAYER_TYPE_QSA) {
            if (lr.row.layer_id >= geom.n_layers || seen_layer[lr.row.layer_id]) {
                err = "MHSP QSA layer_id out of range or duplicated";
                return MongrelKvStatus::InvalidRequest;
            }
            seen_layer[lr.row.layer_id] = 1u;
            if (seen_qsa >= geom.n_qsa) {
                err = "MHSP has more QSA/attention layers than Strata HybridGeometry";
                return MongrelKvStatus::UnsupportedArchitecture;
            }
            if ((lr.row.presence & MK_MHSP_PRESENCE_KV) == 0 || !lr.k_bytes || !lr.v_bytes) {
                err = "MHSP QSA layer missing K/V payload";
                return MongrelKvStatus::InvalidRequest;
            }
            if (idx_dim > 0) {
                if ((lr.row.presence & MK_MHSP_PRESENCE_INDEXER) == 0 || !lr.indexer_ring ||
                    lr.indexer_ring_len != static_cast<size_t>(kQwen4IdxRingLen) * idx_dim) {
                    err = "MHSP QSA layer missing required indexer ring state for idx_dim > 0";
                    return MongrelKvStatus::InvalidRequest;
                }
                if (lr.row.pool_stride != block) {
                    err = "MHSP QSA layer pool_stride does not match Strata HybridGeometry idx_block";
                    return MongrelKvStatus::UnsupportedArchitecture;
                }
                if (lr.row.n_pool != n_complete_blocks) {
                    err = "MHSP QSA layer n_pool does not match n_pos / idx_block";
                    return MongrelKvStatus::InvalidRequest;
                }
                if (n_complete_blocks > 0u) {
                    const size_t want_pooled = static_cast<size_t>(n_complete_blocks) * idx_dim;
                    if (!lr.indexer_pooled_keys || lr.indexer_pooled_len != want_pooled) {
                        err = "MHSP QSA layer pooled indexer keys length mismatch";
                        return MongrelKvStatus::InvalidRequest;
                    }
                }
            }
            qsa_tasks.push_back({ri, seen_qsa, /*is_mtp=*/false});
            total_work_bytes += lr.kv_bytes_len * 2u;
            ++seen_qsa;
        } else if (lr.row.layer_type == MK_MHSP_LAYER_TYPE_MTP) {
            if (seen_mtp || lr.row.layer_id != geom.n_layers) {
                err = "MHSP MTP layer_id invalid or duplicated";
                return MongrelKvStatus::InvalidRequest;
            }
            seen_mtp = true;
            if (!opts.has_mtp) {
                meta.has_mtp_layer = true;
                if (lr.k_bytes && lr.v_bytes && lr.kv_bytes_len > 0) {
                    meta.mtp_k_bytes.assign(lr.k_bytes, lr.k_bytes + lr.kv_bytes_len);
                    meta.mtp_v_bytes.assign(lr.v_bytes, lr.v_bytes + lr.kv_bytes_len);
                }
            } else {
                if ((lr.row.presence & MK_MHSP_PRESENCE_KV) == 0 || !lr.k_bytes || !lr.v_bytes) {
                    err = "MHSP MTP layer missing K/V payload";
                    return MongrelKvStatus::InvalidRequest;
                }
                meta.has_mtp_layer = true;
                have_mtp_kv = true;
                mtp_row_idx = ri;
                total_work_bytes += lr.kv_bytes_len * 2u;
            }
        } else {
            err = "MHSP contains unsupported layer_type";
            return MongrelKvStatus::InvalidRequest;
        }
    }

    if (seen_gdn != geom.n_gdn || seen_qsa != geom.n_qsa) {
        err = "MHSP layer counts do not match Strata HybridGeometry";
        return MongrelKvStatus::UnsupportedArchitecture;
    }
    if (have_mtp_kv) {
        qsa_tasks.push_back({mtp_row_idx, geom.n_qsa, /*is_mtp=*/true});
    }

    // Validate PLE dimensions before parallel staging.
    bool do_ple = false;
    uint32_t ple_hist = 0;
    uint32_t ple_hc_dim = 0;
    if (opts.expect_ple_state) {
        if (!mp.ple_conv || mp.ple_conv_len == 0) {
            if (geom.ple_hist > 0) {
                err = "MHSP missing required PLE conv state";
                return MongrelKvStatus::InvalidRequest;
            }
        } else {
            if (mh.ple_conv_k <= 1u || mh.ple_ngram == 0u || mh.hc == 0u) {
                err = "MHSP has invalid ple_conv_k, ple_ngram, or hc for non-empty ple_conv";
                return MongrelKvStatus::InvalidRequest;
            }
            const uint64_t ple_hist_u64 =
                static_cast<uint64_t>(mh.ple_conv_k - 1u) * static_cast<uint64_t>(mh.ple_ngram);
            const uint64_t mh_hc_dim_u64 =
                static_cast<uint64_t>(mh.hc) * static_cast<uint64_t>(geom.d_embed);
            if (ple_hist_u64 == 0u || ple_hist_u64 > 0xFFFFFFFFull ||
                mh_hc_dim_u64 == 0u || mh_hc_dim_u64 > 0xFFFFFFFFull) {
                err = "MHSP ple_conv dimensions overflow";
                return MongrelKvStatus::InvalidRequest;
            }
            ple_hist = static_cast<uint32_t>(ple_hist_u64);
            const uint32_t mh_hc_dim = static_cast<uint32_t>(mh_hc_dim_u64);
            if (geom.ple_hist > 0 && ple_hist != geom.ple_hist) {
                err = "MHSP ple_hist ((ple_conv_k - 1) * ple_ngram) does not match Strata HybridGeometry::ple_hist";
                return MongrelKvStatus::UnsupportedArchitecture;
            }
            if (opts.ple_hc_dim > 0 && opts.ple_hc_dim != mh_hc_dim) {
                err = "MHSP hc * hidden does not match Strata NG_HC_DIM";
                return MongrelKvStatus::UnsupportedArchitecture;
            }
            ple_hc_dim = opts.ple_hc_dim ? opts.ple_hc_dim : mh_hc_dim;
            if (static_cast<uint64_t>(ple_hist) * static_cast<uint64_t>(ple_hc_dim) != mp.ple_conv_len) {
                err = "MHSP ple_conv length does not match ple_hist * hc_dim";
                return MongrelKvStatus::InvalidRequest;
            }
            do_ple = true;
            total_work_bytes += mp.ple_conv_len * sizeof(float);
        }
    }

    // Pass 2: Pre-allocate disjoint staging buffers directly in `staged` (zero redundant copies).
    staged.live.gdn.resize(static_cast<size_t>(geom.n_gdn) * gdn_layer_floats * sizeof(float));
    staged.kv.resize(qsa_tasks.size());
    const size_t tail_layer_elems = static_cast<size_t>(block - 1u) * idx_dim;
    staged.live.tails.assign(static_cast<size_t>(geom.n_qsa) * tail_layer_elems * sizeof(float), 0u);
    staged.live.dead.assign(static_cast<size_t>(geom.n_qsa) * idx_dim * sizeof(float), 0u);
    staged.live.block_pos.assign(static_cast<size_t>(geom.n_qsa) * sizeof(int32_t), 0u);
    if (do_ple) {
        staged.live.ple.resize(mp.ple_conv_len * sizeof(float));
    }

    const size_t ple_chunks = do_ple
        ? ((mp.ple_conv_len * sizeof(float) >= 256u * 1024u)
               ? std::min<size_t>(8u, std::max<size_t>(1u, static_cast<size_t>(ple_hc_dim) / 256u))
               : 1u)
        : 0u;
    const size_t n_gdn_tasks = gdn_tasks.size();
    const size_t n_qsa_tasks = qsa_tasks.size();
    const size_t total_tasks = n_gdn_tasks + n_qsa_tasks + ple_chunks;

    std::vector<MongrelKvStatus> task_st(total_tasks, MongrelKvStatus::Ok);
    std::vector<std::string> task_err(total_tasks);
    std::atomic<bool> any_failed{false};

    // Unified parallel execution across QSA KV packing, GDN state/conv transposes, and PLE conv transpose.
    // Order QSA tasks first so heavier KV layers launch immediately while lighter GDN/PLE tasks balance the tail.
    constexpr size_t kMinParallelBytes = 256u * 1024u;
    parallel_run_tasks(total_tasks, total_work_bytes, kMinParallelBytes, [&](size_t task_idx) {
        if (any_failed.load(std::memory_order_relaxed)) return;

        if (task_idx < n_qsa_tasks) {
            const QsaTask& qt = qsa_tasks[task_idx];
            const mk_mhsp_layer_t& lr = mp.layers[qt.row_idx];
            ConversationKv& ckv = staged.kv[qt.dst_kv_idx];
            const auto kv_st = pack_kv_to_strata_paged(
                lr.k_bytes, lr.v_bytes, lr.kv_bytes_len,
                /*already_validated_finite=*/true, ckv, task_err[task_idx]);
            if (kv_st != MongrelKvStatus::Ok) {
                task_st[task_idx] = kv_st;
                any_failed.store(true, std::memory_order_relaxed);
                return;
            }
            if (qt.is_mtp) {
                ckv.pooled_rows = 0;
                return;
            }
            int32_t bpos = 0;
            if (idx_dim > 0) {
                const uint32_t rem = n_pos % block;
                bpos = static_cast<int32_t>(rem);
                const uint32_t tail_start = n_complete_blocks * block;
                uint8_t* tail_dst = staged.live.tails.data() +
                                    static_cast<size_t>(qt.dst_kv_idx) * tail_layer_elems * sizeof(float);
                for (uint32_t r = 0; r < rem; ++r) {
                    const uint32_t pos = tail_start + r;
                    const uint32_t slot = pos & (kQwen4IdxRingLen - 1u);
                    const float* src_row = lr.indexer_ring + static_cast<size_t>(slot) * idx_dim;
                    uint8_t* dst_row = tail_dst + static_cast<size_t>(r) * idx_dim * sizeof(float);
                    for (uint32_t d = 0; d < idx_dim; ++d) {
                        const float v = f16_bits_to_f32(f32_to_f16_bits(src_row[d]));
                        std::memcpy(dst_row + static_cast<size_t>(d) * sizeof(float), &v, sizeof(float));
                    }
                }
                if (n_pos <= kQwen4IdxRingLen) {
                    uint8_t* dead_dst = staged.live.dead.data() +
                                        static_cast<size_t>(qt.dst_kv_idx) * idx_dim * sizeof(float);
                    for (uint32_t d = 0; d < idx_dim; ++d) {
                        const float v = f16_bits_to_f32(f32_to_f16_bits(lr.indexer_ring[d]));
                        std::memcpy(dead_dst + static_cast<size_t>(d) * sizeof(float), &v, sizeof(float));
                    }
                }
                ckv.pooled_rows = pooled_rows;
                const size_t pooled_bytes = static_cast<size_t>(pooled_rows) * idx_dim * sizeof(float);
                const size_t copy_bytes = static_cast<size_t>(n_complete_blocks) * idx_dim * sizeof(float);
                ckv.pooled.resize(0);
                ckv.pooled.resize_for_overwrite(pooled_bytes);
                const auto* psrc = reinterpret_cast<const uint8_t*>(lr.indexer_pooled_keys);
                const bool pok = ckv.pooled.visit(0u, pooled_bytes, [&](uint8_t* p, size_t n, size_t at) {
                    if (at < copy_bytes) {
                        const size_t c = std::min(n, copy_bytes - at);
                        std::memcpy(p, psrc + at, c);
                        if (c < n) std::memset(p + c, 0, n - c);
                    } else {
                        std::memset(p, 0, n);
                    }
                    return true;
                });
                if (!pok) {
                    task_st[task_idx] = MongrelKvStatus::CapacityExceeded;
                    task_err[task_idx] = "failed to write ConversationKv pooled indexer buffer";
                    any_failed.store(true, std::memory_order_relaxed);
                    return;
                }
            }
            std::memcpy(staged.live.block_pos.data() + static_cast<size_t>(qt.dst_kv_idx) * sizeof(int32_t),
                        &bpos, sizeof(int32_t));
            return;
        }

        if (task_idx < n_qsa_tasks + n_gdn_tasks) {
            const GdnTask& gt = gdn_tasks[task_idx - n_qsa_tasks];
            const mk_mhsp_layer_t& lr = mp.layers[gt.row_idx];
            uint8_t* layer_dst_bytes = staged.live.gdn.data() +
                                       static_cast<size_t>(gt.gdn_idx) * gdn_layer_floats * sizeof(float);
            uint8_t* s_dst_bytes = layer_dst_bytes;
            uint8_t* c_dst_bytes = layer_dst_bytes + gdn_state_elems * sizeof(float);

            // Cache-blocked 16x16 tiled transpose of GDN recurrent state:
            // MHSP canonical [NV, DV, DK] -> Strata [DK, HV, DV] or [HV, DK, DV].
            const uint32_t dk_dim = geom.gdn_dk;
            const uint32_t dv_dim = geom.gdn_dv;
            const size_t dst_row_stride = opts.gdn_state_row_head_col
                ? (static_cast<size_t>(geom.gdn_hv) * dv_dim)
                : static_cast<size_t>(dv_dim);
            constexpr uint32_t kTile = 16u;
            float tile[kTile][kTile];

            for (uint32_t qh = 0; qh < geom.gdn_hk; ++qh) {
                for (uint32_t v = 0; v < vpk; ++v) {
                    const uint32_t src_vh = qh * vpk + v;
                    const uint32_t dst_vh = phys_gdn_head(opts.gdn_pairing_tiled, geom.gdn_hk, vpk, qh, v);
                    const float* src_head = lr.gdn_state + static_cast<size_t>(src_vh) * dk_dim * dv_dim;
                    const size_t dst_base = opts.gdn_state_row_head_col
                        ? (static_cast<size_t>(dst_vh) * dv_dim)
                        : (static_cast<size_t>(dst_vh) * dk_dim * dv_dim);
                    for (uint32_t dv0 = 0; dv0 < dv_dim; dv0 += kTile) {
                        const uint32_t dv_len = std::min(kTile, dv_dim - dv0);
                        for (uint32_t dk0 = 0; dk0 < dk_dim; dk0 += kTile) {
                            const uint32_t dk_len = std::min(kTile, dk_dim - dk0);
                            for (uint32_t idv = 0; idv < dv_len; ++idv) {
                                const float* srow = src_head + static_cast<size_t>(dv0 + idv) * dk_dim + dk0;
                                for (uint32_t idk = 0; idk < dk_len; ++idk) {
                                    tile[idk][idv] = srow[idk];
                                }
                            }
                            for (uint32_t idk = 0; idk < dk_len; ++idk) {
                                const size_t dst_fidx = dst_base + static_cast<size_t>(dk0 + idk) * dst_row_stride + dv0;
                                std::memcpy(s_dst_bytes + dst_fidx * sizeof(float), tile[idk], dv_len * sizeof(float));
                            }
                        }
                    }
                }
            }

            // GDN conv history transpose: MHSP [conv_hist, conv_channels] -> Strata [conv_channels, conv_hist].
            const uint32_t conv_ch = geom.conv_channels;
            const uint32_t conv_hist = geom.conv_hist;
            const uint32_t qk_ch = 2u * geom.gdn_hk * dk_dim;
            if (conv_hist == 3u) {
                const float* r0 = lr.gdn_conv_state;
                const float* r1 = r0 + conv_ch;
                const float* r2 = r1 + conv_ch;
                for (uint32_t ch = 0; ch < qk_ch; ++ch) {
                    const float tri[3] = {r0[ch], r1[ch], r2[ch]};
                    std::memcpy(c_dst_bytes + static_cast<size_t>(ch) * 3u * sizeof(float), tri, sizeof(tri));
                }
                for (uint32_t qh = 0; qh < geom.gdn_hk; ++qh) {
                    for (uint32_t v = 0; v < vpk; ++v) {
                        const uint32_t src_vh = qh * vpk + v;
                        const uint32_t dst_vh = phys_gdn_head(opts.gdn_pairing_tiled, geom.gdn_hk, vpk, qh, v);
                        const uint32_t sbase = qk_ch + src_vh * dv_dim;
                        const uint32_t dbase = qk_ch + dst_vh * dv_dim;
                        for (uint32_t dv = 0; dv < dv_dim; ++dv) {
                            const uint32_t sc = sbase + dv;
                            const float tri[3] = {r0[sc], r1[sc], r2[sc]};
                            std::memcpy(c_dst_bytes + static_cast<size_t>(dbase + dv) * 3u * sizeof(float),
                                        tri, sizeof(tri));
                        }
                    }
                }
            } else {
                for (uint32_t ch = 0; ch < qk_ch; ++ch) {
                    uint8_t* cd = c_dst_bytes + static_cast<size_t>(ch) * conv_hist * sizeof(float);
                    for (uint32_t t = 0; t < conv_hist; ++t) {
                        const float val = lr.gdn_conv_state[static_cast<size_t>(t) * conv_ch + ch];
                        std::memcpy(cd + static_cast<size_t>(t) * sizeof(float), &val, sizeof(float));
                    }
                }
                for (uint32_t qh = 0; qh < geom.gdn_hk; ++qh) {
                    for (uint32_t v = 0; v < vpk; ++v) {
                        const uint32_t src_vh = qh * vpk + v;
                        const uint32_t dst_vh = phys_gdn_head(opts.gdn_pairing_tiled, geom.gdn_hk, vpk, qh, v);
                        for (uint32_t dv = 0; dv < dv_dim; ++dv) {
                            const uint32_t src_ch = qk_ch + src_vh * dv_dim + dv;
                            const uint32_t dst_ch = qk_ch + dst_vh * dv_dim + dv;
                            uint8_t* cd = c_dst_bytes + static_cast<size_t>(dst_ch) * conv_hist * sizeof(float);
                            for (uint32_t t = 0; t < conv_hist; ++t) {
                                const float val = lr.gdn_conv_state[static_cast<size_t>(t) * conv_ch + src_ch];
                                std::memcpy(cd + static_cast<size_t>(t) * sizeof(float), &val, sizeof(float));
                            }
                        }
                    }
                }
            }
            return;
        }

        // PLE conv transpose chunk: MHSP [ple_hist, hc_dim] -> Strata [hc_dim, ple_hist].
        const size_t chunk_idx = task_idx - (n_qsa_tasks + n_gdn_tasks);
        const uint32_t ch_begin = static_cast<uint32_t>((static_cast<uint64_t>(ple_hc_dim) * chunk_idx) / ple_chunks);
        const uint32_t ch_end = static_cast<uint32_t>((static_cast<uint64_t>(ple_hc_dim) * (chunk_idx + 1u)) / ple_chunks);
        constexpr uint32_t kChTile = 64u;
        constexpr uint32_t kRTile = 32u;
        float ple_tile[kChTile][kRTile];
        uint8_t* ple_dst_bytes = staged.live.ple.data();
        for (uint32_t ch0 = ch_begin; ch0 < ch_end; ch0 += kChTile) {
            const uint32_t ch_len = std::min(kChTile, ch_end - ch0);
            for (uint32_t r0 = 0; r0 < ple_hist; r0 += kRTile) {
                const uint32_t r_len = std::min(kRTile, ple_hist - r0);
                for (uint32_t ir = 0; ir < r_len; ++ir) {
                    const float* srow = mp.ple_conv + static_cast<size_t>(r0 + ir) * ple_hc_dim + ch0;
                    for (uint32_t ic = 0; ic < ch_len; ++ic) {
                        ple_tile[ic][ir] = srow[ic];
                    }
                }
                for (uint32_t ic = 0; ic < ch_len; ++ic) {
                    const size_t dst_fidx = static_cast<size_t>(ch0 + ic) * ple_hist + r0;
                    std::memcpy(ple_dst_bytes + dst_fidx * sizeof(float), ple_tile[ic], r_len * sizeof(float));
                }
            }
        }
    });

    for (size_t t = 0; t < total_tasks; ++t) {
        if (task_st[t] != MongrelKvStatus::Ok) {
            err = std::move(task_err[t]);
            return task_st[t];
        }
    }

    // Atomic commit.
    out_conv = std::move(staged);
    out_meta = std::move(meta);
    return MongrelKvStatus::Ok;
}

MongrelKvStatus mongrelkv_saved_conversation_to_mhsp(const SavedConversation& conv,
                                                     const strata::bridge::HybridGeometry& geom,
                                                     const Qwen4MhspOptions& opts,
                                                     uint8_t kv_type,
                                                     int recurrent_quant,
                                                     const uint8_t model_fp[32],
                                                     const uint8_t tokenizer_fp[32],
                                                     const uint8_t adapter_fp[32],
                                                     const std::vector<float>& last_h_nextn,
                                                     std::vector<uint8_t>& out_mhsp,
                                                     std::string& err) {
    err.clear();
    out_mhsp.clear();

    if (conv.live.ids.empty() || geom.gdn_hk == 0 || (geom.gdn_hv % geom.gdn_hk) != 0) {
        err = "invalid SavedConversation or HybridGeometry for MHSP export";
        return MongrelKvStatus::InvalidRequest;
    }
    if (kv_type != MK_HYBRID_KV_F16 && kv_type != MK_HYBRID_KV_Q8_0) {
        err = "MHSP kv_type must be F16 (0) or Q8_0 (1)";
        return MongrelKvStatus::InvalidRequest;
    }
    mk_hybrid_recurrent_quant_t rquant = MK_RECURRENT_FP32;
    if (recurrent_quant == 1) rquant = MK_RECURRENT_INT8_G32;
    else if (recurrent_quant == 2) rquant = MK_RECURRENT_BF16;
    else if (recurrent_quant != 0) {
        err = "MHSP recurrent_quant must be 0 (FP32), 1 (Int8Group32), or 2 (BF16)";
        return MongrelKvStatus::InvalidRequest;
    }

    const uint32_t n_pos = static_cast<uint32_t>(conv.live.ids.size());
    const uint32_t vpk = geom.gdn_hv / geom.gdn_hk;
    const size_t gdn_state_elems = static_cast<size_t>(geom.gdn_hv) * geom.gdn_dk * geom.gdn_dv;
    const size_t gdn_conv_elems = static_cast<size_t>(geom.conv_channels) * geom.conv_hist;
    const size_t gdn_layer_floats = gdn_state_elems + gdn_conv_elems;
    if (conv.live.gdn.size() != static_cast<size_t>(geom.n_gdn) * gdn_layer_floats * sizeof(float)) {
        err = "SavedConversation gdn byte length does not match HybridGeometry";
        return MongrelKvStatus::InvalidRequest;
    }
    const size_t expected_kv = static_cast<size_t>(geom.n_qsa) + (opts.has_mtp ? 1u : 0u);
    if (conv.kv.size() < geom.n_qsa || conv.kv.size() > expected_kv) {
        err = "SavedConversation kv layer count does not match HybridGeometry";
        return MongrelKvStatus::InvalidRequest;
    }

    std::vector<float> gdn_packed(static_cast<size_t>(geom.n_gdn) * gdn_layer_floats);
    if (!gdn_packed.empty()) {
        std::memcpy(gdn_packed.data(), conv.live.gdn.data(), conv.live.gdn.size());
    }

    // Recompute prefix_token_sha256 from conv.live.ids.
    std::vector<uint8_t> tok_le(static_cast<size_t>(n_pos) * 4u);
    for (uint32_t i = 0; i < n_pos; ++i) {
        const uint32_t v = static_cast<uint32_t>(conv.live.ids[i]);
        tok_le[i * 4 + 0] = static_cast<uint8_t>(v & 0xFFu);
        tok_le[i * 4 + 1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
        tok_le[i * 4 + 2] = static_cast<uint8_t>((v >> 16) & 0xFFu);
        tok_le[i * 4 + 3] = static_cast<uint8_t>((v >> 24) & 0xFFu);
    }

    mk_mhsp_page_t mp{};
    mp.envelope.version = (rquant == MK_RECURRENT_FP32) ? MK_HYBRID_VERSION_V1 : MK_HYBRID_VERSION_V2;
    mp.envelope.flags = 0u;
    mp.envelope.n_pos = n_pos;
    mp.envelope.tmax = n_pos;
    std::memcpy(mp.envelope.model_fingerprint, model_fp, MK_SHA256_BYTES);
    std::memcpy(mp.envelope.tokenizer_fingerprint, tokenizer_fp, MK_SHA256_BYTES);
    std::memcpy(mp.envelope.adapter_fingerprint, adapter_fp, MK_SHA256_BYTES);
    mongrelkv_sha256(tok_le.data(), tok_le.size(), mp.envelope.prefix_token_sha256);

    const uint32_t ple_hist_cfg = geom.ple_hist
        ? geom.ple_hist
        : ((opts.ple_conv_k > 1u && opts.ple_ngram > 0u) ? ((opts.ple_conv_k - 1u) * opts.ple_ngram) : 9u);
    uint32_t ple_conv_k_out = 1u;
    uint32_t ple_ngram_out = 0u;
    uint32_t hc_out = 1u;
    if (!last_h_nextn.empty() && geom.d_embed > 0 && (last_h_nextn.size() % geom.d_embed) == 0) {
        hc_out = static_cast<uint32_t>(last_h_nextn.size() / geom.d_embed);
    }
    if (!conv.live.ple.empty()) {
        if ((conv.live.ple.size() % sizeof(float)) != 0 || ple_hist_cfg == 0u || geom.d_embed == 0u) {
            err = "invalid SavedConversation ple buffer size";
            return MongrelKvStatus::InvalidRequest;
        }
        const size_t total = conv.live.ple.size() / sizeof(float);
        if ((total % ple_hist_cfg) != 0) {
            err = "SavedConversation ple element count not divisible by ple_hist";
            return MongrelKvStatus::InvalidRequest;
        }
        const size_t hc_dim = total / ple_hist_cfg;
        if (opts.ple_hc_dim > 0 && hc_dim != opts.ple_hc_dim) {
            err = "SavedConversation ple hc_dim does not match opts.ple_hc_dim";
            return MongrelKvStatus::InvalidRequest;
        }
        if ((hc_dim % geom.d_embed) != 0) {
            err = "SavedConversation ple hc_dim is not a multiple of d_embed";
            return MongrelKvStatus::InvalidRequest;
        }
        hc_out = static_cast<uint32_t>(hc_dim / geom.d_embed);
        if (opts.ple_conv_k > 1u && opts.ple_ngram > 0u) {
            if (static_cast<uint64_t>(opts.ple_conv_k - 1u) * static_cast<uint64_t>(opts.ple_ngram) != ple_hist_cfg) {
                err = "opts.ple_conv_k and opts.ple_ngram inconsistent with ple_hist";
                return MongrelKvStatus::InvalidRequest;
            }
            ple_conv_k_out = opts.ple_conv_k;
            ple_ngram_out = opts.ple_ngram;
        } else if ((ple_hist_cfg % 3u) == 0u) {
            ple_ngram_out = 3u;
            ple_conv_k_out = (ple_hist_cfg / 3u) + 1u;
        } else {
            ple_ngram_out = 1u;
            ple_conv_k_out = ple_hist_cfg + 1u;
        }
    }

    mp.header.hidden = geom.d_embed;
    mp.header.n_layers = geom.n_layers;
    mp.header.n_qsa = geom.n_qsa;
    mp.header.n_gdn = geom.n_gdn;
    mp.header.n_kv_heads = geom.qsa_kv_heads;
    mp.header.head_dim = geom.qsa_head_dim;
    mp.header.idx_hd = geom.idx_dim;
    mp.header.idx_kpool = geom.idx_block ? geom.idx_block : kQwen4IdxBlock;
    mp.header.ple_index = conv.live.ple.empty() ? 0u : 1u;
    mp.header.hc = hc_out;
    mp.header.gdn_nk = geom.gdn_hk;
    mp.header.gdn_nv = geom.gdn_hv;
    mp.header.gdn_dk = geom.gdn_dk;
    mp.header.gdn_dv = geom.gdn_dv;
    mp.header.gdn_dconv = geom.conv_hist + 1u;
    mp.header.ple_conv_k = ple_conv_k_out;
    mp.header.ple_ngram = ple_ngram_out;
    mp.header.vocab = geom.vocab ? geom.vocab : 151936u;
    mp.header.kv_type = kv_type;
    mp.header.has_mtp = (opts.has_mtp && conv.kv.size() == geom.n_qsa + 1u) ? 1u : 0u;
    mp.header.enable_thinking = 0u;

    // Backing buffers for layer rows (kept alive until mk_mhsp_encode returns).
    std::vector<std::vector<float>> gdn_s_bufs(geom.n_gdn);
    std::vector<std::vector<float>> gdn_c_bufs(geom.n_gdn);
    std::vector<std::vector<uint8_t>> kv_k_bufs(conv.kv.size());
    std::vector<std::vector<uint8_t>> kv_v_bufs(conv.kv.size());
    std::vector<std::vector<float>> ring_bufs(geom.n_qsa);
    std::vector<std::vector<float>> pool_bufs(geom.n_qsa);

    const uint32_t block = geom.idx_block ? geom.idx_block : kQwen4IdxBlock;
    const uint32_t idx_dim = geom.idx_dim;
    const size_t tail_layer_floats = static_cast<size_t>(block - 1u) * idx_dim;
    std::vector<float> tails_all(conv.live.tails.size() / sizeof(float));
    if (!tails_all.empty()) std::memcpy(tails_all.data(), conv.live.tails.data(), conv.live.tails.size());
    std::vector<float> dead_all(conv.live.dead.size() / sizeof(float));
    if (!dead_all.empty()) std::memcpy(dead_all.data(), conv.live.dead.data(), conv.live.dead.size());

    auto unpack_strata_paged_kv_to_mhsp = [&](const ConversationKv& ckv,
                                              std::vector<uint8_t>& out_k,
                                              std::vector<uint8_t>& out_v) -> bool {
        const uint32_t kh = geom.qsa_kv_heads;
        const uint32_t hd = geom.qsa_head_dim;
        const int64_t ps = ckv.page_size > 0 ? ckv.page_size : opts.kv_page_size;
        if (ps <= 0 || ckv.cells < static_cast<int64_t>(n_pos)) {
            err = "SavedConversation QSA K/V page_size or cells invalid";
            return false;
        }
        std::vector<uint8_t> raw_k, raw_v;
        if (!read_conv_buf(ckv.k, raw_k) || !read_conv_buf(ckv.v, raw_v) || raw_k.size() != raw_v.size()) {
            err = "failed reading SavedConversation QSA K/V buffers";
            return false;
        }
        const size_t total = static_cast<size_t>(n_pos) * kh * hd;
        std::vector<float> kf(total, 0.0f), vf(total, 0.0f);
        if (ckv.format == 0) {
            const size_t need = static_cast<size_t>(ckv.cells) * kh * hd * sizeof(uint16_t);
            if (raw_k.size() != need) {
                err = "SavedConversation FP16 K/V buffer size mismatch";
                return false;
            }
            const auto* kp = reinterpret_cast<const uint16_t*>(raw_k.data());
            const auto* vp = reinterpret_cast<const uint16_t*>(raw_v.data());
            if (kv_type == MK_HYBRID_KV_F16) {
                out_k.resize(total * 2u);
                out_v.resize(total * 2u);
                for (uint32_t pos = 0; pos < n_pos; ++pos) {
                    const size_t pg = static_cast<size_t>(pos) / static_cast<size_t>(ps);
                    const size_t off = static_cast<size_t>(pos) % static_cast<size_t>(ps);
                    for (uint32_t h = 0; h < kh; ++h) {
                        const size_t row = (pg * kh + h) * static_cast<size_t>(ps) + off;
                        const size_t dbase = (static_cast<size_t>(pos) * kh + h) * hd;
                        for (uint32_t d = 0; d < hd; ++d) {
                            const uint16_t hk = kp[row * hd + d];
                            const uint16_t hv = vp[row * hd + d];
                            out_k[(dbase + d) * 2u + 0u] = static_cast<uint8_t>(hk & 0xFFu);
                            out_k[(dbase + d) * 2u + 1u] = static_cast<uint8_t>(hk >> 8);
                            out_v[(dbase + d) * 2u + 0u] = static_cast<uint8_t>(hv & 0xFFu);
                            out_v[(dbase + d) * 2u + 1u] = static_cast<uint8_t>(hv >> 8);
                        }
                    }
                }
                return true;
            }
            for (uint32_t pos = 0; pos < n_pos; ++pos) {
                const size_t pg = static_cast<size_t>(pos) / static_cast<size_t>(ps);
                const size_t off = static_cast<size_t>(pos) % static_cast<size_t>(ps);
                for (uint32_t h = 0; h < kh; ++h) {
                    const size_t row = (pg * kh + h) * static_cast<size_t>(ps) + off;
                    const size_t dbase = (static_cast<size_t>(pos) * kh + h) * hd;
                    for (uint32_t d = 0; d < hd; ++d) {
                        kf[dbase + d] = f16_bits_to_f32(kp[row * hd + d]);
                        vf[dbase + d] = f16_bits_to_f32(vp[row * hd + d]);
                    }
                }
            }
        } else if (ckv.format == 1) {
            if ((hd % 64u) != 0u) {
                err = "SavedConversation INT8 K/V requires head_dim divisible by 64";
                return false;
            }
            std::vector<uint8_t> raw_ks, raw_vs;
            const uint32_t groups = hd / 64u;
            const size_t need_q = static_cast<size_t>(ckv.cells) * kh * hd;
            const size_t need_s = static_cast<size_t>(ckv.cells) * kh * groups * sizeof(uint16_t);
            if (raw_k.size() != need_q || !read_conv_buf(ckv.k_scale, raw_ks) ||
                !read_conv_buf(ckv.v_scale, raw_vs) || raw_ks.size() != need_s || raw_vs.size() != need_s) {
                err = "SavedConversation INT8 K/V or scale buffer size mismatch";
                return false;
            }
            const auto* kq = reinterpret_cast<const int8_t*>(raw_k.data());
            const auto* vq = reinterpret_cast<const int8_t*>(raw_v.data());
            const auto* ks = reinterpret_cast<const uint16_t*>(raw_ks.data());
            const auto* vs = reinterpret_cast<const uint16_t*>(raw_vs.data());
            for (uint32_t pos = 0; pos < n_pos; ++pos) {
                const size_t pg = static_cast<size_t>(pos) / static_cast<size_t>(ps);
                const size_t off = static_cast<size_t>(pos) % static_cast<size_t>(ps);
                for (uint32_t h = 0; h < kh; ++h) {
                    const size_t row = (pg * kh + h) * static_cast<size_t>(ps) + off;
                    const size_t dbase = (static_cast<size_t>(pos) * kh + h) * hd;
                    for (uint32_t g = 0; g < groups; ++g) {
                        const float sk = f16_bits_to_f32(ks[row * groups + g]);
                        const float sv = f16_bits_to_f32(vs[row * groups + g]);
                        for (uint32_t t = 0; t < 64u; ++t) {
                            kf[dbase + g * 64u + t] = sk * static_cast<float>(kq[row * hd + g * 64u + t]);
                            vf[dbase + g * 64u + t] = sv * static_cast<float>(vq[row * hd + g * 64u + t]);
                        }
                    }
                }
            }
        } else {
            err = "unsupported SavedConversation K/V format for MHSP export";
            return false;
        }

        if (kv_type == MK_HYBRID_KV_F16) {
            out_k.resize(total * 2u);
            out_v.resize(total * 2u);
            for (size_t i = 0; i < total; ++i) {
                const uint16_t hk = f32_to_f16_bits(kf[i]);
                const uint16_t hv = f32_to_f16_bits(vf[i]);
                out_k[i * 2u + 0u] = static_cast<uint8_t>(hk & 0xFFu);
                out_k[i * 2u + 1u] = static_cast<uint8_t>(hk >> 8);
                out_v[i * 2u + 0u] = static_cast<uint8_t>(hv & 0xFFu);
                out_v[i * 2u + 1u] = static_cast<uint8_t>(hv >> 8);
            }
            return true;
        }
        // Encode linear FP32 -> ggml Q8_0 (32-element blocks, 34 bytes/block).
        if ((hd % 32u) != 0u) {
            err = "MHSP Q8_0 export requires head_dim divisible by 32";
            return false;
        }
        const size_t n_blocks = total / 32u;
        out_k.resize(n_blocks * 34u);
        out_v.resize(n_blocks * 34u);
        auto enc_q8_0 = [](const float* src, uint8_t* dst) {
            float amax = 0.0f;
            for (size_t j = 0; j < 32u; ++j) amax = std::fmax(amax, std::fabs(src[j]));
            const uint16_t sh = f32_to_f16_bits(amax / 127.0f);
            dst[0] = static_cast<uint8_t>(sh & 0xFFu);
            dst[1] = static_cast<uint8_t>(sh >> 8);
            const float sf = f16_bits_to_f32(sh);
            for (size_t j = 0; j < 32u; ++j) {
                int q = 0;
                if (sf > 0.0f) {
                    const long r = std::lrintf(src[j] / sf);
                    q = r < -127L ? -127 : (r > 127L ? 127 : static_cast<int>(r));
                }
                dst[2u + j] = static_cast<uint8_t>(static_cast<int8_t>(q));
            }
        };
        for (size_t b = 0; b < n_blocks; ++b) {
            enc_q8_0(&kf[b * 32u], &out_k[b * 34u]);
            enc_q8_0(&vf[b * 32u], &out_v[b * 34u]);
        }
        return true;
    };

    const uint32_t qsa_interval = geom.qsa_interval ? geom.qsa_interval : 4u;
    std::vector<mk_mhsp_layer_t> rows;
    rows.reserve(geom.n_layers + (conv.kv.size() > geom.n_qsa ? 1u : 0u));

    uint32_t gdn_i = 0;
    uint32_t qsa_i = 0;
    for (uint32_t l = 0; l < geom.n_layers; ++l) {
        const bool is_qsa = ((l + 1u) % qsa_interval == 0u) && (qsa_i < geom.n_qsa);
        mk_mhsp_layer_t lr{};
        lr.row.layer_id = static_cast<uint16_t>(l);
        if (!is_qsa && gdn_i < geom.n_gdn) {
            lr.row.layer_type = MK_MHSP_LAYER_TYPE_GDN;
            lr.row.presence = MK_MHSP_PRESENCE_GDN | MK_MHSP_PRESENCE_CONV;
            lr.row.pool_stride = 1u;
            lr.row.n_pool = n_pos;
            const float* src_layer = gdn_packed.data() + static_cast<size_t>(gdn_i) * gdn_layer_floats;
            const float* s_src = src_layer;
            const float* c_src = src_layer + gdn_state_elems;
            gdn_s_bufs[gdn_i].assign(gdn_state_elems, 0.0f);
            gdn_c_bufs[gdn_i].assign(gdn_conv_elems, 0.0f);
            for (uint32_t qh = 0; qh < geom.gdn_hk; ++qh) {
                for (uint32_t v = 0; v < vpk; ++v) {
                    const uint32_t mhsp_vh = qh * vpk + v;
                    const uint32_t src_vh = phys_gdn_head(opts.gdn_pairing_tiled, geom.gdn_hk, vpk, qh, v);
                    float* dst_head = gdn_s_bufs[gdn_i].data() + static_cast<size_t>(mhsp_vh) * geom.gdn_dk * geom.gdn_dv;
                    for (uint32_t dk = 0; dk < geom.gdn_dk; ++dk) {
                        for (uint32_t dv = 0; dv < geom.gdn_dv; ++dv) {
                            const size_t src_idx = opts.gdn_state_row_head_col
                                ? ((static_cast<size_t>(dk) * geom.gdn_hv + src_vh) * geom.gdn_dv + dv)
                                : ((static_cast<size_t>(src_vh) * geom.gdn_dk + dk) * geom.gdn_dv + dv);
                            dst_head[static_cast<size_t>(dv) * geom.gdn_dk + dk] = s_src[src_idx];
                        }
                    }
                }
            }
            const uint32_t qk_ch = 2u * geom.gdn_hk * geom.gdn_dk;
            for (uint32_t ch = 0; ch < qk_ch; ++ch) {
                for (uint32_t t = 0; t < geom.conv_hist; ++t) {
                    gdn_c_bufs[gdn_i][static_cast<size_t>(t) * geom.conv_channels + ch] =
                        c_src[static_cast<size_t>(ch) * geom.conv_hist + t];
                }
            }
            for (uint32_t qh = 0; qh < geom.gdn_hk; ++qh) {
                for (uint32_t v = 0; v < vpk; ++v) {
                    const uint32_t mhsp_vh = qh * vpk + v;
                    const uint32_t src_vh = phys_gdn_head(opts.gdn_pairing_tiled, geom.gdn_hk, vpk, qh, v);
                    for (uint32_t dv = 0; dv < geom.gdn_dv; ++dv) {
                        const uint32_t mhsp_ch = qk_ch + mhsp_vh * geom.gdn_dv + dv;
                        const uint32_t src_ch = qk_ch + src_vh * geom.gdn_dv + dv;
                        for (uint32_t t = 0; t < geom.conv_hist; ++t) {
                            gdn_c_bufs[gdn_i][static_cast<size_t>(t) * geom.conv_channels + mhsp_ch] =
                                c_src[static_cast<size_t>(src_ch) * geom.conv_hist + t];
                        }
                    }
                }
            }
            lr.gdn_state = gdn_s_bufs[gdn_i].data();
            lr.gdn_state_len = gdn_state_elems;
            lr.gdn_conv_state = gdn_c_bufs[gdn_i].data();
            lr.gdn_conv_len = gdn_conv_elems;
            ++gdn_i;
        } else {
            const ConversationKv& ckv = conv.kv[qsa_i];
            if (!unpack_strata_paged_kv_to_mhsp(ckv, kv_k_bufs[qsa_i], kv_v_bufs[qsa_i])) {
                return MongrelKvStatus::InvalidRequest;
            }
            lr.row.layer_type = MK_MHSP_LAYER_TYPE_QSA;
            lr.row.presence = MK_MHSP_PRESENCE_KV;
            lr.k_bytes = kv_k_bufs[qsa_i].data();
            lr.v_bytes = kv_v_bufs[qsa_i].data();
            lr.kv_bytes_len = kv_k_bufs[qsa_i].size();

            if (idx_dim > 0 && tails_all.size() >= static_cast<size_t>(qsa_i + 1u) * tail_layer_floats) {
                lr.row.presence |= MK_MHSP_PRESENCE_INDEXER;
                const uint32_t n_complete = n_pos / block;
                lr.row.pool_stride = block;
                lr.row.n_pool = n_complete;
                std::vector<uint8_t> pbytes;
                const bool have_pooled = (n_complete > 0u && ckv.pooled.size() > 0 &&
                                          ckv.pooled_rows >= static_cast<int64_t>(n_complete) &&
                                          read_conv_buf(ckv.pooled, pbytes) &&
                                          pbytes.size() >= static_cast<size_t>(n_complete) * idx_dim * sizeof(float));
                if (have_pooled) {
                    pool_bufs[qsa_i].resize(static_cast<size_t>(n_complete) * idx_dim);
                    std::memcpy(pool_bufs[qsa_i].data(), pbytes.data(), pool_bufs[qsa_i].size() * sizeof(float));
                    lr.indexer_pooled_keys = pool_bufs[qsa_i].data();
                    lr.indexer_pooled_len = pool_bufs[qsa_i].size();
                } else if (n_complete > 0u) {
                    pool_bufs[qsa_i].assign(static_cast<size_t>(n_complete) * idx_dim, 0.0f);
                    lr.indexer_pooled_keys = pool_bufs[qsa_i].data();
                    lr.indexer_pooled_len = pool_bufs[qsa_i].size();
                }
                ring_bufs[qsa_i].assign(static_cast<size_t>(kQwen4IdxRingLen) * idx_dim, 0.0f);
                const uint32_t rem = n_pos % block;
                const uint32_t tail_start = (n_pos / block) * block;
                const float* tsrc = tails_all.data() + static_cast<size_t>(qsa_i) * tail_layer_floats;
                for (uint32_t r = 0; r < rem; ++r) {
                    const uint32_t slot = (tail_start + r) & (kQwen4IdxRingLen - 1u);
                    std::memcpy(ring_bufs[qsa_i].data() + static_cast<size_t>(slot) * idx_dim,
                                tsrc + static_cast<size_t>(r) * idx_dim, idx_dim * sizeof(float));
                }
                if (n_pos <= kQwen4IdxRingLen && dead_all.size() >= static_cast<size_t>(qsa_i + 1u) * idx_dim &&
                    (tail_start > 0 || rem == 0)) {
                    std::memcpy(ring_bufs[qsa_i].data(),
                                dead_all.data() + static_cast<size_t>(qsa_i) * idx_dim, idx_dim * sizeof(float));
                }
                lr.indexer_ring = ring_bufs[qsa_i].data();
                lr.indexer_ring_len = ring_bufs[qsa_i].size();
            } else {
                lr.row.pool_stride = 1u;
                lr.row.n_pool = n_pos;
            }
            ++qsa_i;
        }
        rows.push_back(lr);
    }

    if (opts.has_mtp && conv.kv.size() == geom.n_qsa + 1u) {
        const size_t di = geom.n_qsa;
        if (!unpack_strata_paged_kv_to_mhsp(conv.kv[di], kv_k_bufs[di], kv_v_bufs[di])) {
            return MongrelKvStatus::InvalidRequest;
        }
        mk_mhsp_layer_t lr{};
        lr.row.layer_id = static_cast<uint16_t>(geom.n_layers);
        lr.row.layer_type = MK_MHSP_LAYER_TYPE_MTP;
        lr.row.presence = MK_MHSP_PRESENCE_KV;
        lr.row.pool_stride = 1u;
        lr.row.n_pool = n_pos;
        lr.k_bytes = kv_k_bufs[di].data();
        lr.v_bytes = kv_v_bufs[di].data();
        lr.kv_bytes_len = kv_k_bufs[di].size();
        rows.push_back(lr);
    }

    // Transpose PLE conv back from Strata [hc_dim, ple_hist] -> MHSP [ple_hist, hc_dim].
    std::vector<float> ple_mhsp;
    if (!conv.live.ple.empty()) {
        const uint32_t ple_hist = ple_hist_cfg;
        const size_t total = conv.live.ple.size() / sizeof(float);
        const uint32_t hc_dim = static_cast<uint32_t>(total / ple_hist);
        std::vector<float> ple_src(total);
        std::memcpy(ple_src.data(), conv.live.ple.data(), conv.live.ple.size());
        ple_mhsp.assign(total, 0.0f);
        for (uint32_t ch = 0; ch < hc_dim; ++ch) {
            for (uint32_t r = 0; r < ple_hist; ++r) {
                ple_mhsp[static_cast<size_t>(r) * hc_dim + ch] = ple_src[static_cast<size_t>(ch) * ple_hist + r];
            }
        }
    }

    std::vector<float> last_h = last_h_nextn;
    if (last_h.empty()) last_h.assign(static_cast<size_t>(hc_out) * geom.d_embed, 0.0f);

    mp.layers = rows.data();
    mp.n_layer_rows = rows.size();
    mp.ple_conv = ple_mhsp.empty() ? nullptr : ple_mhsp.data();
    mp.ple_conv_len = ple_mhsp.size();
    mp.tok_hist = const_cast<int32_t*>(conv.live.ids.data());
    mp.tok_hist_len = conv.live.ids.size();
    mp.last_h_nextn = last_h.data();
    mp.last_h_nextn_len = last_h.size();

    MkBufGuard encoded;
    size_t encoded_len = 0;
    const mk_status_t est = mk_mhsp_encode(&mp, rquant, &encoded.ptr, &encoded_len);
    if (est != MK_OK) {
        err = std::string("mk_mhsp_encode failed: ") + mk_status_str(est);
        return map_mk_status(est);
    }
    out_mhsp.assign(encoded.ptr, encoded.ptr + encoded_len);
    return MongrelKvStatus::Ok;
}

// ---- Bounded C++ Disk-Verified + Hydrated SavedConversation LRU Cache (I6/I7) ----

namespace {

std::string make_geom_opts_sig(const strata::bridge::HybridGeometry& geom,
                               const Qwen4MhspOptions& opts) {
    MongrelKvSha256 ctx;
    auto feed_u64 = [&](uint64_t v) {
        uint8_t b[8];
        for (int i = 0; i < 8; ++i) b[i] = static_cast<uint8_t>((v >> (8 * i)) & 0xFFu);
        ctx.update(b, 8u);
    };
    feed_u64(geom.n_layers);
    feed_u64(geom.n_gdn);
    feed_u64(geom.n_qsa);
    feed_u64(geom.gdn_hk);
    feed_u64(geom.gdn_hv);
    feed_u64(geom.gdn_dk);
    feed_u64(geom.gdn_dv);
    feed_u64(geom.conv_channels);
    feed_u64(geom.conv_hist);
    feed_u64(geom.qsa_kv_heads);
    feed_u64(geom.qsa_head_dim);
    feed_u64(geom.rope_dims);
    feed_u64(geom.idx_dim);
    feed_u64(geom.idx_block);
    feed_u64(geom.d_embed);
    feed_u64(geom.vocab);
    feed_u64(geom.ple_hist);
    feed_u64(geom.qsa_interval);
    feed_u64(opts.gdn_state_row_head_col ? 1u : 0u);
    feed_u64(opts.gdn_pairing_tiled ? 1u : 0u);
    feed_u64(opts.ple_hc_dim);
    feed_u64(opts.ple_conv_k);
    feed_u64(opts.ple_ngram);
    feed_u64(opts.expect_ple_state ? 1u : 0u);
    feed_u64(opts.has_mtp ? 1u : 0u);
    feed_u64(opts.verify_prefix_token_sha256 ? 1u : 0u);
    feed_u64(static_cast<uint64_t>(opts.kv_page_size));
    feed_u64(static_cast<uint64_t>(opts.target_kv_format));
    feed_u64(opts.has_model_geometry_key ? 1u : 0u);
    if (opts.has_model_geometry_key) {
        for (int64_t v : opts.model_geometry_key) feed_u64(static_cast<uint64_t>(v));
    }
    uint8_t dig[MK_SHA256_BYTES];
    ctx.final(dig);
    char hex[65];
    mk_hex_encode(dig, MK_SHA256_BYTES, hex);
    return std::string(hex);
}

std::string sha256_hex_bytes(const uint8_t* data, size_t len) {
    uint8_t d[MK_SHA256_BYTES];
    mongrelkv_sha256(data, len, d);
    char hex[65];
    mk_hex_encode(d, MK_SHA256_BYTES, hex);
    return std::string(hex);
}

bool env_strict_disk_reverify() noexcept {
    static const char* kVars[] = {
        "STRATA_MONGREL_KV_STRICT_DISK_REVERIFY",
        "MONGRELKV_STRICT_DISK_REVERIFY",
    };
    for (const char* name : kVars) {
        const char* v = std::getenv(name);
        if (!v || v[0] == '\0') continue;
        std::string low = trim_lower_ascii(v);
        if (low == "1" || low == "true" || low == "yes" || low == "on") return true;
        if (low == "0" || low == "false" || low == "no" || low == "off") return false;
    }
    return false;
}

#if defined(__unix__) || defined(__APPLE__)
MongrelKvFileIdentity make_file_id_from_stat(const struct stat& st) noexcept {
    MongrelKvFileIdentity id{};
    id.valid = true;
    id.dev = static_cast<uint64_t>(st.st_dev);
    id.ino = static_cast<uint64_t>(st.st_ino);
    id.size = static_cast<uint64_t>(st.st_size);
#if defined(__APPLE__)
    id.mtime_sec = static_cast<int64_t>(st.st_mtimespec.tv_sec);
    id.mtime_nsec = static_cast<int64_t>(st.st_mtimespec.tv_nsec);
    id.ctime_sec = static_cast<int64_t>(st.st_ctimespec.tv_sec);
    id.ctime_nsec = static_cast<int64_t>(st.st_ctimespec.tv_nsec);
#else
    id.mtime_sec = static_cast<int64_t>(st.st_mtim.tv_sec);
    id.mtime_nsec = static_cast<int64_t>(st.st_mtim.tv_nsec);
    id.ctime_sec = static_cast<int64_t>(st.st_ctim.tv_sec);
    id.ctime_nsec = static_cast<int64_t>(st.st_ctim.tv_nsec);
#endif
    return id;
}

bool split_rel_path_parts(const std::string& rel_path, std::vector<std::string>& out_parts, std::string& err) {
    out_parts.clear();
    if (!validate_safe_relative_page_path(rel_path, err)) return false;
    size_t pos = 0;
    while (pos < rel_path.size()) {
        size_t slash = rel_path.find('/', pos);
        if (slash == std::string::npos) slash = rel_path.size();
        if (slash == pos) {
            err = "empty path segment rejected";
            return false;
        }
        out_parts.push_back(rel_path.substr(pos, slash - pos));
        pos = (slash < rel_path.size()) ? (slash + 1u) : slash;
    }
    if (out_parts.empty()) {
        err = "empty relative path";
        return false;
    }
    return true;
}

struct ScopedFd {
    int fd = -1;
    ~ScopedFd() noexcept {
        if (fd >= 0) ::close(fd);
    }
    void reset(int nfd = -1) noexcept {
        if (fd >= 0) ::close(fd);
        fd = nfd;
    }
};

MongrelKvStatus open_confined_parent_fd(const std::string& base_dir,
                                        const std::vector<std::string>& parts,
                                        ScopedFd& out_dir_fd,
                                        bool& out_not_found,
                                        std::string& err) {
    out_not_found = false;
    out_dir_fd.reset(-1);
    struct stat bst{};
    if (::lstat(base_dir.c_str(), &bst) != 0) {
        err = "allowed directory unavailable";
        return MongrelKvStatus::SecurityViolation;
    }
    if (S_ISLNK(bst.st_mode) || !S_ISDIR(bst.st_mode)) {
        err = "allowed directory must be a non-symlink directory";
        return MongrelKvStatus::SecurityViolation;
    }
    int dflags = O_RDONLY;
#ifdef O_DIRECTORY
    dflags |= O_DIRECTORY;
#endif
#ifdef O_NOFOLLOW
    dflags |= O_NOFOLLOW;
#endif
#ifdef O_CLOEXEC
    dflags |= O_CLOEXEC;
#endif
    int cur = ::open(base_dir.c_str(), dflags);
    if (cur < 0) {
        err = "failed to open allowed directory safely";
        return MongrelKvStatus::SecurityViolation;
    }
    out_dir_fd.reset(cur);
    for (size_t i = 0; i + 1u < parts.size(); ++i) {
        int next = ::openat(out_dir_fd.fd, parts[i].c_str(), dflags);
        if (next < 0) {
            if (errno == ENOENT) {
                out_not_found = true;
                err = "MongrelKV file not found";
                return MongrelKvStatus::IoError;
            }
            err = "confined path directory component rejected";
            return MongrelKvStatus::SecurityViolation;
        }
        out_dir_fd.reset(next);
    }
    return MongrelKvStatus::Ok;
}

MongrelKvStatus stat_confined_file(const std::string& base_dir,
                                   const std::string& rel_path,
                                   size_t max_bytes,
                                   bool optional,
                                   bool& out_present,
                                   MongrelKvFileIdentity& out_id,
                                   std::string& err) {
    out_present = false;
    out_id = MongrelKvFileIdentity{};
    std::vector<std::string> parts;
    if (!split_rel_path_parts(rel_path, parts, err)) {
        return MongrelKvStatus::SecurityViolation;
    }
    ScopedFd dir_fd;
    bool not_found = false;
    const auto ost = open_confined_parent_fd(base_dir, parts, dir_fd, not_found, err);
    if (ost != MongrelKvStatus::Ok) {
        if (not_found && optional) {
            err.clear();
            return MongrelKvStatus::Ok;
        }
        return ost;
    }
    struct stat st{};
    if (::fstatat(dir_fd.fd, parts.back().c_str(), &st, AT_SYMLINK_NOFOLLOW) != 0) {
        if (errno == ENOENT) {
            if (optional) {
                err.clear();
                return MongrelKvStatus::Ok;
            }
            err = "MongrelKV file not found";
            return MongrelKvStatus::IoError;
        }
        err = "confined stat rejected";
        return MongrelKvStatus::SecurityViolation;
    }
    if (S_ISLNK(st.st_mode)) {
        err = "refusing symlinked MongrelKV file";
        return MongrelKvStatus::SecurityViolation;
    }
    if (!S_ISREG(st.st_mode)) {
        err = "MongrelKV path is not a regular file";
        return MongrelKvStatus::SecurityViolation;
    }
    if (st.st_size < 0 || static_cast<uint64_t>(st.st_size) > static_cast<uint64_t>(max_bytes)) {
        err = "MongrelKV file exceeds maximum byte limit";
        return MongrelKvStatus::CapacityExceeded;
    }
    out_present = true;
    out_id = make_file_id_from_stat(st);
    return MongrelKvStatus::Ok;
}

MongrelKvStatus read_confined_file_with_id(const std::string& base_dir,
                                           const std::string& rel_path,
                                           size_t max_bytes,
                                           bool optional,
                                           bool& out_present,
                                           std::vector<uint8_t>& out_bytes,
                                           MongrelKvFileIdentity& out_id,
                                           std::string& err) {
    out_present = false;
    out_bytes.clear();
    out_id = MongrelKvFileIdentity{};
    std::vector<std::string> parts;
    if (!split_rel_path_parts(rel_path, parts, err)) {
        return MongrelKvStatus::SecurityViolation;
    }
    ScopedFd dir_fd;
    bool not_found = false;
    const auto ost = open_confined_parent_fd(base_dir, parts, dir_fd, not_found, err);
    if (ost != MongrelKvStatus::Ok) {
        if (not_found && optional) {
            err.clear();
            return MongrelKvStatus::Ok;
        }
        return ost;
    }
    int fflags = O_RDONLY;
#ifdef O_NOFOLLOW
    fflags |= O_NOFOLLOW;
#endif
#ifdef O_NONBLOCK
    fflags |= O_NONBLOCK;
#endif
#ifdef O_CLOEXEC
    fflags |= O_CLOEXEC;
#endif
    ScopedFd fd;
    fd.reset(::openat(dir_fd.fd, parts.back().c_str(), fflags));
    if (fd.fd < 0) {
        if (errno == ENOENT) {
            if (optional) {
                err.clear();
                return MongrelKvStatus::Ok;
            }
            err = "MongrelKV file not found";
            return MongrelKvStatus::IoError;
        }
        err = "confined open rejected";
        return MongrelKvStatus::SecurityViolation;
    }
    struct stat st_pre{};
    if (::fstat(fd.fd, &st_pre) != 0 || !S_ISREG(st_pre.st_mode)) {
        err = "MongrelKV path is not a regular file";
        return MongrelKvStatus::SecurityViolation;
    }
    if (st_pre.st_size < 0 || static_cast<uint64_t>(st_pre.st_size) > static_cast<uint64_t>(max_bytes)) {
        err = "MongrelKV file exceeds maximum byte limit";
        return MongrelKvStatus::CapacityExceeded;
    }
    const MongrelKvFileIdentity id_pre = make_file_id_from_stat(st_pre);
    std::vector<uint8_t> buf;
    buf.reserve(static_cast<size_t>(st_pre.st_size));
    uint8_t chunk[65536];
    for (;;) {
        const ssize_t nr = ::read(fd.fd, chunk, sizeof(chunk));
        if (nr < 0) {
            if (errno == EINTR) continue;
            err = "I/O error reading confined MongrelKV file";
            return MongrelKvStatus::IoError;
        }
        if (nr == 0) break;
        const size_t n = static_cast<size_t>(nr);
        if (buf.size() + n > max_bytes) {
            err = "MongrelKV file grew past maximum byte limit";
            return MongrelKvStatus::CapacityExceeded;
        }
        buf.insert(buf.end(), chunk, chunk + n);
    }
    struct stat st_post{};
    if (::fstat(fd.fd, &st_post) == 0 && S_ISREG(st_post.st_mode)) {
        const MongrelKvFileIdentity id_post = make_file_id_from_stat(st_post);
        if (id_pre == id_post && static_cast<uint64_t>(buf.size()) == id_post.size) {
            out_id = id_post;
        }
    }
    out_present = true;
    out_bytes = std::move(buf);
    return MongrelKvStatus::Ok;
}
#endif

MongrelKvStatus verify_request_pins(const MongrelKvLoadRequest& req,
                                    const std::string& actual_sha,
                                    uint32_t actual_crc,
                                    std::string& err) {
    if (req.check_crc32) {
        const uint8_t got_b[4] = {
            static_cast<uint8_t>(actual_crc & 0xFFu),
            static_cast<uint8_t>((actual_crc >> 8u) & 0xFFu),
            static_cast<uint8_t>((actual_crc >> 16u) & 0xFFu),
            static_cast<uint8_t>((actual_crc >> 24u) & 0xFFu),
        };
        const uint8_t want_b[4] = {
            static_cast<uint8_t>(req.expected_crc32 & 0xFFu),
            static_cast<uint8_t>((req.expected_crc32 >> 8u) & 0xFFu),
            static_cast<uint8_t>((req.expected_crc32 >> 16u) & 0xFFu),
            static_cast<uint8_t>((req.expected_crc32 >> 24u) & 0xFFu),
        };
        if (!mk_ct_eq(got_b, want_b, 4u)) {
            err = "MongrelKV CRC32 mismatch";
            return MongrelKvStatus::SecurityViolation;
        }
    }
    if (!req.expected_sha256.empty()) {
        std::string want_sha;
        if (!check_hex64_str(req.expected_sha256, want_sha)) {
            err = "invalid expected_sha256 format";
            return MongrelKvStatus::InvalidRequest;
        }
        if (actual_sha.size() != 64u || !mk_ct_eq(actual_sha.c_str(), want_sha.c_str(), 64u)) {
            err = "MongrelKV SHA-256 mismatch";
            return MongrelKvStatus::SecurityViolation;
        }
    }
    return MongrelKvStatus::Ok;
}

size_t align_up_256(size_t n) noexcept {
    constexpr size_t kAlign = 256u;
    if (n == 0u) return 0u;
    const size_t rem = n % kAlign;
    if (rem == 0u) return n;
    if (n > SIZE_MAX - (kAlign - rem)) return SIZE_MAX;
    return n + (kAlign - rem);
}

}  // namespace

MongrelKvHydratedCache::MongrelKvHydratedCache(size_t max_hydrated_bytes,
                                               size_t max_hydrated_entries,
                                               size_t max_meta_entries,
                                               size_t max_path_meta_entries)
    : max_hydrated_bytes_(max_hydrated_bytes),
      max_hydrated_entries_(max_hydrated_entries),
      max_meta_entries_(max_meta_entries),
      max_path_meta_entries_(max_path_meta_entries) {}

bool MongrelKvHydratedCache::lookup_hydrated_locked(const std::string& key,
                                                    std::shared_ptr<const SavedConversation>& out_conv,
                                                    Qwen4MhspHydrationMeta& out_meta) {
    if (max_hydrated_bytes_ == 0u || max_hydrated_entries_ == 0u) return false;
    auto it = hydrated_idx_.find(key);
    if (it == hydrated_idx_.end()) {
        ++hydrated_misses_;
        return false;
    }
    hydrated_lru_.splice(hydrated_lru_.begin(), hydrated_lru_, it->second);
    out_conv = it->second->conv;
    out_meta = it->second->meta;
    ++hydrated_hits_;
    return true;
}

bool MongrelKvHydratedCache::lookup_hydrated_hit_only_locked(const std::string& key,
                                                             std::shared_ptr<const SavedConversation>& out_conv,
                                                             Qwen4MhspHydrationMeta& out_meta) {
    if (max_hydrated_bytes_ == 0u || max_hydrated_entries_ == 0u) return false;
    auto it = hydrated_idx_.find(key);
    if (it == hydrated_idx_.end()) return false;
    hydrated_lru_.splice(hydrated_lru_.begin(), hydrated_lru_, it->second);
    out_conv = it->second->conv;
    out_meta = it->second->meta;
    ++hydrated_hits_;
    return true;
}

void MongrelKvHydratedCache::insert_hydrated_locked(const std::string& key,
                                                    const std::string& tenant_id,
                                                    std::shared_ptr<const SavedConversation> conv,
                                                    const Qwen4MhspHydrationMeta& meta) {
    if (!conv || max_hydrated_bytes_ == 0u || max_hydrated_entries_ == 0u) return;
    const size_t entry_bytes = conv->bytes();
    if (entry_bytes > max_hydrated_bytes_) return;

    auto existing = hydrated_idx_.find(key);
    if (existing != hydrated_idx_.end()) {
        hydrated_bytes_ -= existing->second->bytes;
        hydrated_lru_.erase(existing->second);
        hydrated_idx_.erase(existing);
    }
    while (!hydrated_lru_.empty() &&
           (hydrated_lru_.size() >= max_hydrated_entries_ || hydrated_bytes_ + entry_bytes > max_hydrated_bytes_)) {
        const auto& victim = hydrated_lru_.back();
        hydrated_bytes_ -= victim.bytes;
        hydrated_idx_.erase(victim.key);
        hydrated_lru_.pop_back();
        ++evictions_;
    }
    hydrated_lru_.push_front(HydratedEntry{key, tenant_id, std::move(conv), meta, entry_bytes});
    hydrated_idx_[key] = hydrated_lru_.begin();
    hydrated_bytes_ += entry_bytes;
}

bool MongrelKvHydratedCache::lookup_meta_locked(
    std::list<MetaEntry>& lru,
    std::unordered_map<std::string, std::list<MetaEntry>::iterator>& idx,
    const std::string& key,
    MongrelKvVerifiedMeta& out_meta) {
    if (max_meta_entries_ == 0u) return false;
    auto it = idx.find(key);
    if (it == idx.end()) return false;
    lru.splice(lru.begin(), lru, it->second);
    out_meta = it->second->meta;
    return true;
}

void MongrelKvHydratedCache::insert_meta_locked(
    std::list<MetaEntry>& lru,
    std::unordered_map<std::string, std::list<MetaEntry>::iterator>& idx,
    const std::string& key,
    const std::string& tenant_id,
    const std::string& page_path,
    const MongrelKvVerifiedMeta& meta) {
    if (max_meta_entries_ == 0u) return;
    auto it = idx.find(key);
    if (it != idx.end()) {
        lru.erase(it->second);
        idx.erase(it);
    }
    while (lru.size() >= max_meta_entries_) {
        idx.erase(lru.back().key);
        lru.pop_back();
    }
    lru.push_front(MetaEntry{key, tenant_id, page_path, meta});
    idx[key] = lru.begin();
}

void MongrelKvHydratedCache::insert_path_meta_locked(const std::string& key,
                                                     const std::string& tenant_id,
                                                     const std::string& page_path,
                                                     const MongrelKvBundleIdentity& bundle_id,
                                                     const MongrelKvVerifiedMeta& meta) {
    if (max_path_meta_entries_ == 0u || !bundle_id.page.valid) return;
    auto it = path_meta_idx_.find(key);
    if (it != path_meta_idx_.end()) {
        path_meta_lru_.erase(it->second);
        path_meta_idx_.erase(it);
    }
    while (path_meta_lru_.size() >= max_path_meta_entries_) {
        path_meta_idx_.erase(path_meta_lru_.back().key);
        path_meta_lru_.pop_back();
    }
    path_meta_lru_.push_front(PathMetaEntry{key, tenant_id, page_path, bundle_id, meta});
    path_meta_idx_[key] = path_meta_lru_.begin();
}

uint64_t MongrelKvHydratedCache::invalidate_immutable_path_cache() {
    std::lock_guard<std::mutex> lk(mu_);
    ++immutable_generation_;
    ++path_meta_generation_;
    immutable_path_lru_.clear();
    immutable_path_idx_.clear();
    path_meta_lru_.clear();
    path_meta_idx_.clear();
    return immutable_generation_;
}

uint64_t MongrelKvHydratedCache::invalidate_path_meta_cache() {
    std::lock_guard<std::mutex> lk(mu_);
    ++path_meta_generation_;
    path_meta_lru_.clear();
    path_meta_idx_.clear();
    return path_meta_generation_;
}

void MongrelKvHydratedCache::invalidate_tenant(const std::string& tenant_id) {
    std::lock_guard<std::mutex> lk(mu_);
    ++path_meta_generation_;
    for (auto it = path_meta_lru_.begin(); it != path_meta_lru_.end(); ) {
        if (it->tenant_id == tenant_id) {
            path_meta_idx_.erase(it->key);
            it = path_meta_lru_.erase(it);
        } else {
            ++it;
        }
    }
    for (auto it = immutable_path_lru_.begin(); it != immutable_path_lru_.end(); ) {
        if (it->tenant_id == tenant_id) {
            immutable_path_idx_.erase(it->key);
            it = immutable_path_lru_.erase(it);
        } else {
            ++it;
        }
    }
    for (auto it = hydrated_lru_.begin(); it != hydrated_lru_.end(); ) {
        if (it->tenant_id == tenant_id) {
            hydrated_bytes_ -= it->bytes;
            hydrated_idx_.erase(it->key);
            it = hydrated_lru_.erase(it);
        } else {
            ++it;
        }
    }
}

void MongrelKvHydratedCache::invalidate_path(const std::string& tenant_id, const std::string& page_path) {
    std::lock_guard<std::mutex> lk(mu_);
    ++path_meta_generation_;
    for (auto it = path_meta_lru_.begin(); it != path_meta_lru_.end(); ) {
        if ((tenant_id.empty() || it->tenant_id == tenant_id) && it->page_path == page_path) {
            path_meta_idx_.erase(it->key);
            it = path_meta_lru_.erase(it);
        } else {
            ++it;
        }
    }
    for (auto it = immutable_path_lru_.begin(); it != immutable_path_lru_.end(); ) {
        if ((tenant_id.empty() || it->tenant_id == tenant_id) && it->page_path == page_path) {
            immutable_path_idx_.erase(it->key);
            it = immutable_path_lru_.erase(it);
        } else {
            ++it;
        }
    }
}

uint64_t MongrelKvHydratedCache::invalidate() {
    std::lock_guard<std::mutex> lk(mu_);
    ++immutable_generation_;
    ++path_meta_generation_;
    immutable_path_lru_.clear();
    immutable_path_idx_.clear();
    path_meta_lru_.clear();
    path_meta_idx_.clear();
    disk_digest_lru_.clear();
    disk_digest_idx_.clear();
    hydrated_lru_.clear();
    hydrated_idx_.clear();
    hydrated_bytes_ = 0u;
    return immutable_generation_;
}

MongrelKvCacheStats MongrelKvHydratedCache::stats() const {
    std::lock_guard<std::mutex> lk(mu_);
    MongrelKvCacheStats st{};
    st.disk_digest_hits = disk_digest_hits_;
    st.disk_digest_misses = disk_digest_misses_;
    st.immutable_path_hits = immutable_path_hits_;
    st.immutable_path_misses = immutable_path_misses_;
    st.stat_fast_path_hits = stat_fast_path_hits_;
    st.stat_fast_path_misses = stat_fast_path_misses_;
    st.stat_stale_evictions = stat_stale_evictions_;
    st.disk_reads = disk_reads_;
    st.hydrated_hits = hydrated_hits_;
    st.hydrated_misses = hydrated_misses_;
    st.evictions = evictions_;
    st.hydrated_entries = hydrated_lru_.size();
    st.hydrated_bytes = hydrated_bytes_;
    st.disk_digest_entries = disk_digest_lru_.size();
    st.immutable_path_entries = immutable_path_lru_.size();
    st.path_meta_entries = path_meta_lru_.size();
    st.immutable_generation = immutable_generation_;
    return st;
}

size_t MongrelKvHydratedCache::hydrated_bytes() const {
    std::lock_guard<std::mutex> lk(mu_);
    return hydrated_bytes_;
}

size_t MongrelKvHydratedCache::hydrated_entries() const {
    std::lock_guard<std::mutex> lk(mu_);
    return hydrated_lru_.size();
}

MongrelKvStatus MongrelKvHydratedCache::hydrate_mhsp_cached(const MongrelKvPolicy& policy,
                                                            const MongrelKvLoadRequest& req,
                                                            const strata::bridge::HybridGeometry& geom,
                                                            const Qwen4MhspOptions& opts,
                                                            std::shared_ptr<const SavedConversation>& out_conv,
                                                            MongrelKvVerifiedMeta& out_verified,
                                                            Qwen4MhspHydrationMeta& out_meta,
                                                            std::string& err) {
    out_conv.reset();
    out_verified = MongrelKvVerifiedMeta{};
    out_meta = Qwen4MhspHydrationMeta{};
    err.clear();

    if (!policy.enabled()) {
        err = "MongrelKV is disabled; start Strata with --enable-mongrel-kv-dir";
        return MongrelKvStatus::Disabled;
    }
    if (!is_valid_id(req.tenant_id)) {
        err = "invalid mongrel_kv_tenant identifier";
        return MongrelKvStatus::InvalidRequest;
    }
    if (req.pos_offset < 0 || req.pos_offset > 0xFFFFFFFFll) {
        err = "mongrel_kv_pos_offset must be in [0, 2^32 - 1]";
        return MongrelKvStatus::InvalidRequest;
    }

    const std::string policy_dig = mongrelkv_policy_digest(policy);
    const std::string geom_sig = make_geom_opts_sig(geom, opts);
    auto make_hydrated_key = [&](const std::string& sha, uint32_t crc) {
        char crc_hex[16];
        std::snprintf(crc_hex, sizeof(crc_hex), "%08x", crc);
        return req.tenant_id + "|" + sha + "|" + crc_hex + "|" + policy_dig + "|" + geom_sig;
    };

    // Inline path: compute HW CRC32 + SHA-256 and check hydrated cache before full decode.
    if (req.is_inline) {
        if (!policy.allow_inline_pages) {
            err = "inline MongrelKV payloads are disabled (pass --mongrel-kv-allow-inline)";
            return MongrelKvStatus::SecurityViolation;
        }
        if (policy.manifest_required()) {
            err = "inline MongrelKV payloads lack verified sidecar manifest provenance required by policy";
            return MongrelKvStatus::SecurityViolation;
        }
        const size_t max_inline = std::min<size_t>(policy.max_inline_bytes,
                                                   std::min<size_t>(policy.max_page_bytes, MK_MAX_PAGE_BYTES));
        if (req.inline_bytes.empty() || req.inline_bytes.size() > max_inline) {
            err = "inline MongrelKV payload empty or exceeds max_inline_bytes";
            return MongrelKvStatus::CapacityExceeded;
        }
        const uint32_t crc = mongrelkv_crc32(req.inline_bytes.data(), req.inline_bytes.size());
        const std::string sha = sha256_hex_bytes(req.inline_bytes.data(), req.inline_bytes.size());
        const auto pin_st = verify_request_pins(req, sha, crc, err);
        if (pin_st != MongrelKvStatus::Ok) return pin_st;

        if (detect_format_magic(req.inline_bytes.data(), req.inline_bytes.size()) == MongrelKvFormat::Mhsp &&
            req.pos_offset == 0) {
            const std::string hkey = make_hydrated_key(sha, crc);
            std::shared_ptr<const SavedConversation> hit_conv;
            Qwen4MhspHydrationMeta hit_meta;
            bool hit = false;
            {
                std::lock_guard<std::mutex> lk(mu_);
                hit = lookup_hydrated_locked(hkey, hit_conv, hit_meta);
            }
            if (hit && hit_conv) {
                const std::string iso_salt = mongrelkv_compute_cache_salt(req.tenant_id, 0, "", "", {sha});
                out_verified.format = MongrelKvFormat::Mhsp;
                out_verified.sha256_hex = sha;
                out_verified.crc32 = crc;
                out_verified.isolation_salt = iso_salt;
                out_verified.isolation_tag = mongrelkv_isolation_tag(iso_salt);
                out_conv = std::move(hit_conv);
                out_meta = std::move(hit_meta);
                return MongrelKvStatus::Ok;
            }
        }

        MongrelKvLoadedPage loaded;
        const auto lst = mongrelkv_load_and_verify(policy, req, loaded, err);
        if (lst != MongrelKvStatus::Ok) return lst;
        if (loaded.format == MongrelKvFormat::Mkkv) {
            return mongrelkv_validate_mkkv_fail_closed(loaded.wire_bytes.data(), loaded.wire_bytes.size(), err);
        }
        if (loaded.format == MongrelKvFormat::Chsp) {
            return mongrelkv_validate_chsp_fail_closed(loaded.wire_bytes.data(), loaded.wire_bytes.size(), policy, err);
        }
        SavedConversation conv;
        Qwen4MhspHydrationMeta meta;
        const auto hst = mongrelkv_mhsp_to_saved_conversation(
            loaded.wire_bytes.data(), loaded.wire_bytes.size(),
            geom, opts, req.pos_offset, policy, loaded.isolation_salt, conv, meta, err);
        if (hst != MongrelKvStatus::Ok) return hst;
        auto shared_conv = std::make_shared<SavedConversation>(std::move(conv));
        const std::string hkey = make_hydrated_key(loaded.sha256_hex, loaded.crc32);
        {
            std::lock_guard<std::mutex> lk(mu_);
            insert_hydrated_locked(hkey, req.tenant_id, shared_conv, meta);
        }
        out_verified.format = loaded.format;
        out_verified.sha256_hex = loaded.sha256_hex;
        out_verified.crc32 = loaded.crc32;
        out_verified.observed_system_prompt_sha256 = loaded.observed_system_prompt_sha256;
        out_verified.observed_vo_basis_sha256 = loaded.observed_vo_basis_sha256;
        out_verified.has_observed_oscar_rv_folded = loaded.has_observed_oscar_rv_folded;
        out_verified.observed_oscar_rv_folded = loaded.observed_oscar_rv_folded;
        out_verified.has_captured_token_origin = loaded.has_captured_token_origin;
        out_verified.captured_token_origin = loaded.captured_token_origin;
        out_verified.isolation_salt = loaded.isolation_salt;
        out_verified.isolation_tag = loaded.isolation_tag;
        out_conv = std::move(shared_conv);
        out_meta = std::move(meta);
        return MongrelKvStatus::Ok;
    }

    // Disk path: validate relative path before consulting any cache.
    if (policy.allowed_dirs.empty()) {
        err = "MongrelKV disk loading is disabled (no --enable-mongrel-kv-dir allowlist configured)";
        return MongrelKvStatus::SecurityViolation;
    }
    if (!validate_safe_relative_page_path(req.page_path, err)) {
        return MongrelKvStatus::SecurityViolation;
    }

    const bool strict_reverify = policy.strict_disk_reverify || env_strict_disk_reverify();
    size_t runtime_max_blob = MK_MAX_PAGE_BYTES;
#ifdef MK_MAX_DECODED_BYTES
    if (mk_resolve_max_page_bytes(&runtime_max_blob) != MK_OK) {
        err = "invalid MONGRELKV_MAX_BLOB_BYTES environment override";
        return MongrelKvStatus::InvalidRequest;
    }
#endif
    const size_t max_page = std::min<size_t>(policy.max_page_bytes, runtime_max_blob);
    uint64_t imm_gen = 0u;
    std::string imm_key;
    if (policy.immutable_page_cache && !strict_reverify) {
        MongrelKvVerifiedMeta imm_meta;
        bool imm_hit = false;
        {
            std::lock_guard<std::mutex> lk(mu_);
            imm_gen = immutable_generation_;
            imm_key = req.tenant_id + "|" + req.page_path + "|" + policy_dig + "|" + std::to_string(imm_gen);
            imm_hit = lookup_meta_locked(immutable_path_lru_, immutable_path_idx_, imm_key, imm_meta);
            if (imm_hit) ++immutable_path_hits_;
            else ++immutable_path_misses_;
        }
        if (imm_hit) {
            const auto pin_st = verify_request_pins(req, imm_meta.sha256_hex, imm_meta.crc32, err);
            if (pin_st != MongrelKvStatus::Ok) return pin_st;
            if (imm_meta.format == MongrelKvFormat::Mhsp) {
                if (req.pos_offset != 0) {
                    err = "hybrid pages require pos_offset == 0";
                    return MongrelKvStatus::InvalidRequest;
                }
                const std::string hkey = make_hydrated_key(imm_meta.sha256_hex, imm_meta.crc32);
                std::shared_ptr<const SavedConversation> hit_conv;
                Qwen4MhspHydrationMeta hit_meta;
                bool h_hit = false;
                {
                    std::lock_guard<std::mutex> lk(mu_);
                    h_hit = lookup_hydrated_locked(hkey, hit_conv, hit_meta);
                }
                if (h_hit && hit_conv) {
                    imm_meta.isolation_salt = mongrelkv_compute_cache_salt(
                        req.tenant_id, req.pos_offset,
                        imm_meta.observed_system_prompt_sha256,
                        imm_meta.observed_vo_basis_sha256,
                        {imm_meta.sha256_hex});
                    imm_meta.isolation_tag = mongrelkv_isolation_tag(imm_meta.isolation_salt);
                    out_verified = std::move(imm_meta);
                    out_conv = std::move(hit_conv);
                    out_meta = std::move(hit_meta);
                    return MongrelKvStatus::Ok;
                }
            }
        }
    }

#if defined(__unix__) || defined(__APPLE__)
    // TOCTOU-safe stat-verified hydrated-first fast path under default immutable_page_cache == false.
    if (!policy.immutable_page_cache && !strict_reverify &&
        max_path_meta_entries_ > 0u && max_hydrated_bytes_ > 0u && max_hydrated_entries_ > 0u) {
        MongrelKvBundleIdentity cur_bid{};
        bool stat_found = false;
        MongrelKvStatus last_stat_st = MongrelKvStatus::IoError;
        std::string last_stat_err;
        for (const std::string& dir : policy.allowed_dirs) {
            bool present = false;
            MongrelKvFileIdentity pid{};
            std::string serr;
            const auto sst = stat_confined_file(dir, req.page_path, max_page, /*optional=*/false, present, pid, serr);
            if (sst == MongrelKvStatus::Ok && present) {
                cur_bid.matched_dir = dir;
                cur_bid.page = pid;
                stat_found = true;
                break;
            }
            last_stat_st = sst;
            last_stat_err = serr;
            if (sst == MongrelKvStatus::SecurityViolation || sst == MongrelKvStatus::CapacityExceeded ||
                sst == MongrelKvStatus::InvalidRequest) {
                err = serr;
                return sst;
            }
        }
        if (!stat_found) {
            err = last_stat_err.empty() ? "MongrelKV page not found in allowed directories" : last_stat_err;
            return last_stat_st;
        }
        const std::string m_cands_stat[2] = {
            strip_ext(req.page_path) + ".manifest.json",
            req.page_path + ".manifest.json",
        };
        for (const auto& mc : m_cands_stat) {
            bool mp = false;
            MongrelKvFileIdentity mid{};
            std::string merr;
            const auto mst = stat_confined_file(cur_bid.matched_dir, mc, kMaxManifestBytes, /*optional=*/true, mp, mid, merr);
            if (mst != MongrelKvStatus::Ok) {
                err = merr;
                return mst;
            }
            if (mp) {
                cur_bid.has_manifest = true;
                cur_bid.manifest = mid;
                break;
            }
        }
        if (cur_bid.has_manifest) {
            const std::string raw_path = strip_ext(req.page_path) + ".raw";
            bool rp = false;
            MongrelKvFileIdentity rid{};
            std::string rerr;
            const auto rst = stat_confined_file(cur_bid.matched_dir, raw_path, max_page, /*optional=*/true, rp, rid, rerr);
            if (rst != MongrelKvStatus::Ok) {
                err = rerr;
                return rst;
            }
            if (rp) {
                cur_bid.has_raw_sidecar = true;
                cur_bid.raw_sidecar = rid;
            }
        }

        const std::string pmeta_key = req.tenant_id + "|" + cur_bid.matched_dir + "|" + req.page_path + "|" + policy_dig;
        MongrelKvVerifiedMeta pmeta{};
        bool pmeta_matched = false;
        {
            std::lock_guard<std::mutex> lk(mu_);
            auto pit = path_meta_idx_.find(pmeta_key);
            if (pit != path_meta_idx_.end()) {
                if (pit->second->bundle_id != cur_bid) {
                    // Fail-closed eviction on any stat mismatch (including ctime change).
                    path_meta_lru_.erase(pit->second);
                    path_meta_idx_.erase(pit);
                    ++stat_stale_evictions_;
                    ++stat_fast_path_misses_;
                } else {
                    path_meta_lru_.splice(path_meta_lru_.begin(), path_meta_lru_, pit->second);
                    pmeta = pit->second->meta;
                    pmeta_matched = true;
                }
            } else {
                ++stat_fast_path_misses_;
            }
        }
        if (pmeta_matched) {
            const auto pin_st = verify_request_pins(req, pmeta.sha256_hex, pmeta.crc32, err);
            if (pin_st != MongrelKvStatus::Ok) return pin_st;
            if (pmeta.format == MongrelKvFormat::Mhsp) {
                if (req.pos_offset != 0) {
                    err = "hybrid pages require pos_offset == 0";
                    return MongrelKvStatus::InvalidRequest;
                }
                const std::string hkey = make_hydrated_key(pmeta.sha256_hex, pmeta.crc32);
                std::shared_ptr<const SavedConversation> hit_conv;
                Qwen4MhspHydrationMeta hit_meta;
                bool h_hit = false;
                {
                    std::lock_guard<std::mutex> lk(mu_);
                    h_hit = lookup_hydrated_hit_only_locked(hkey, hit_conv, hit_meta);
                    if (h_hit && hit_conv) {
                        ++stat_fast_path_hits_;
                    } else {
                        ++stat_fast_path_misses_;
                    }
                }
                if (h_hit && hit_conv) {
                    pmeta.isolation_salt = mongrelkv_compute_cache_salt(
                        req.tenant_id, req.pos_offset,
                        pmeta.observed_system_prompt_sha256,
                        pmeta.observed_vo_basis_sha256,
                        {pmeta.sha256_hex});
                    pmeta.isolation_tag = mongrelkv_isolation_tag(pmeta.isolation_salt);
                    out_verified = std::move(pmeta);
                    out_conv = std::move(hit_conv);
                    out_meta = std::move(hit_meta);
                    return MongrelKvStatus::Ok;
                }
            } else {
                std::lock_guard<std::mutex> lk(mu_);
                ++stat_fast_path_misses_;
            }
        }
    }
#endif

    // Fallback: full confined disk read with pre/post fstat verification.
    uint64_t pmeta_gen_before = 0u;
    {
        std::lock_guard<std::mutex> lk(mu_);
        pmeta_gen_before = path_meta_generation_;
    }
    std::vector<uint8_t> page_bytes;
    std::string matched_dir;
    MongrelKvBundleIdentity read_bid{};
    bool read_bid_ok = true;
    bool loaded_file = false;
#if defined(__unix__) || defined(__APPLE__)
    MongrelKvStatus last_read_st = MongrelKvStatus::IoError;
    std::string last_read_err;
    for (const std::string& dir : policy.allowed_dirs) {
        bool present = false;
        MongrelKvFileIdentity pid{};
        std::string rerr;
        const auto rst = read_confined_file_with_id(dir, req.page_path, max_page, /*optional=*/false, present, page_bytes, pid, rerr);
        if (rst == MongrelKvStatus::Ok && present) {
            matched_dir = dir;
            read_bid.matched_dir = dir;
            read_bid.page = pid;
            if (!pid.valid) read_bid_ok = false;
            loaded_file = true;
            break;
        }
        last_read_st = rst;
        last_read_err = rerr;
        if (rst == MongrelKvStatus::SecurityViolation || rst == MongrelKvStatus::CapacityExceeded ||
            rst == MongrelKvStatus::InvalidRequest) {
            err = rerr;
            return rst;
        }
    }
    if (!loaded_file) {
        err = last_read_err.empty() ? "MongrelKV page could not be read from allowed directories" : last_read_err;
        return last_read_st;
    }
#else
    mk_status_t last_st = MK_ERR_IO;
    read_bid_ok = false;
    for (const std::string& dir : policy.allowed_dirs) {
        MkBufGuard buf;
        size_t len = 0;
        const mk_status_t st = mk_read_file_confined(dir.c_str(), req.page_path.c_str(), max_page, &buf.ptr, &len);
        if (st == MK_OK) {
            page_bytes.assign(buf.ptr, buf.ptr + len);
            matched_dir = dir;
            loaded_file = true;
            break;
        }
        last_st = st;
        if (st == MK_ERR_SECURITY || st == MK_ERR_SIZE_LIMIT || st == MK_ERR_INVALID_ARG) {
            err = std::string("MongrelKV path rejected: ") + mk_status_str(st);
            return map_mk_status(st);
        }
    }
    if (!loaded_file) {
        err = std::string("MongrelKV page could not be read from allowed directories: ") + mk_status_str(last_st);
        return map_mk_status(last_st);
    }
#endif
    {
        std::lock_guard<std::mutex> lk(mu_);
        ++disk_reads_;
    }

    std::vector<uint8_t> manifest_bytes;
    bool has_manifest = false;
    const std::string m_cands[2] = {strip_ext(req.page_path) + ".manifest.json", req.page_path + ".manifest.json"};
    for (const auto& mc : m_cands) {
#if defined(__unix__) || defined(__APPLE__)
        bool mp = false;
        MongrelKvFileIdentity mid{};
        std::string merr;
        const auto mst = read_confined_file_with_id(matched_dir, mc, kMaxManifestBytes, /*optional=*/true, mp, manifest_bytes, mid, merr);
        if (mst != MongrelKvStatus::Ok) {
            err = merr;
            return mst;
        }
        if (mp) {
            has_manifest = true;
            read_bid.has_manifest = true;
            read_bid.manifest = mid;
            if (!mid.valid) read_bid_ok = false;
            break;
        }
#else
        MkBufGuard mbuf;
        size_t mlen = 0;
        const mk_status_t mst = mk_read_file_confined(matched_dir.c_str(), mc.c_str(), kMaxManifestBytes, &mbuf.ptr, &mlen);
        if (mst == MK_OK) {
            manifest_bytes.assign(mbuf.ptr, mbuf.ptr + mlen);
            has_manifest = true;
            break;
        }
        if (mst == MK_ERR_SECURITY || mst == MK_ERR_SIZE_LIMIT) {
            err = std::string("sidecar manifest rejected by confinement: ") + mk_status_str(mst);
            return MongrelKvStatus::SecurityViolation;
        }
#endif
    }
    if (policy.manifest_required() && !has_manifest) {
        err = "sidecar manifest provenance required by security policy (manifest-less page rejected fail closed)";
        return MongrelKvStatus::SecurityViolation;
    }

    std::vector<uint8_t> raw_sidecar_bytes;
    bool has_raw_sidecar = false;
    if (has_manifest) {
        const std::string raw_path = strip_ext(req.page_path) + ".raw";
#if defined(__unix__) || defined(__APPLE__)
        bool rp = false;
        MongrelKvFileIdentity rid{};
        std::string rerr;
        const auto rst = read_confined_file_with_id(matched_dir, raw_path, max_page, /*optional=*/true, rp, raw_sidecar_bytes, rid, rerr);
        if (rst != MongrelKvStatus::Ok) {
            err = rerr;
            return rst;
        }
        if (rp) {
            has_raw_sidecar = true;
            read_bid.has_raw_sidecar = true;
            read_bid.raw_sidecar = rid;
            if (!rid.valid) read_bid_ok = false;
        }
#else
        MkBufGuard rbuf;
        size_t rlen = 0;
        const mk_status_t rst = mk_read_file_confined(matched_dir.c_str(), raw_path.c_str(), max_page, &rbuf.ptr, &rlen);
        if (rst == MK_OK) {
            raw_sidecar_bytes.assign(rbuf.ptr, rbuf.ptr + rlen);
            has_raw_sidecar = true;
        } else if (rst == MK_ERR_SECURITY || rst == MK_ERR_SIZE_LIMIT) {
            err = std::string("sidecar .raw rejected by confinement: ") + mk_status_str(rst);
            return MongrelKvStatus::SecurityViolation;
        }
#endif
    }

    const uint32_t page_crc = mongrelkv_crc32(page_bytes.data(), page_bytes.size());
    const std::string page_sha = sha256_hex_bytes(page_bytes.data(), page_bytes.size());
    const auto pin_st = verify_request_pins(req, page_sha, page_crc, err);
    if (pin_st != MongrelKvStatus::Ok) return pin_st;

    const std::string manifest_sha = has_manifest ? sha256_hex_bytes(manifest_bytes.data(), manifest_bytes.size()) : "";
    const std::string raw_sha = has_raw_sidecar ? sha256_hex_bytes(raw_sidecar_bytes.data(), raw_sidecar_bytes.size()) : "";
    char crc_hex[16];
    std::snprintf(crc_hex, sizeof(crc_hex), "%08x", page_crc);
    const std::string dkey = page_sha + "|" + crc_hex + "|" + manifest_sha + "|" + raw_sha + "|" + policy_dig;

    MongrelKvVerifiedMeta verified{};
    bool digest_hit = false;
    {
        std::lock_guard<std::mutex> lk(mu_);
        digest_hit = lookup_meta_locked(disk_digest_lru_, disk_digest_idx_, dkey, verified);
        if (digest_hit) ++disk_digest_hits_;
        else ++disk_digest_misses_;
    }

    if (!digest_hit) {
        MongrelKvLoadedPage loaded;
        const auto lst = mongrelkv_load_and_verify(policy, req, loaded, err);
        if (lst != MongrelKvStatus::Ok) return lst;
        // Re-verify bytes did not race between our initial read and mongrelkv_load_and_verify.
        if (loaded.sha256_hex != page_sha || loaded.crc32 != page_crc) {
            err = "MongrelKV file changed concurrently during verification";
            return MongrelKvStatus::SecurityViolation;
        }
        verified.format = loaded.format;
        verified.sha256_hex = loaded.sha256_hex;
        verified.crc32 = loaded.crc32;
        verified.observed_system_prompt_sha256 = loaded.observed_system_prompt_sha256;
        verified.observed_vo_basis_sha256 = loaded.observed_vo_basis_sha256;
        verified.has_observed_oscar_rv_folded = loaded.has_observed_oscar_rv_folded;
        verified.observed_oscar_rv_folded = loaded.observed_oscar_rv_folded;
        verified.has_captured_token_origin = loaded.has_captured_token_origin;
        verified.captured_token_origin = loaded.captured_token_origin;
        verified.isolation_salt = loaded.isolation_salt;
        verified.isolation_tag = loaded.isolation_tag;
        page_bytes = std::move(loaded.wire_bytes);

        std::lock_guard<std::mutex> lk(mu_);
        insert_meta_locked(disk_digest_lru_, disk_digest_idx_, dkey, req.tenant_id, req.page_path, verified);
    } else {
        verified.isolation_salt = mongrelkv_compute_cache_salt(
            req.tenant_id, req.pos_offset,
            verified.observed_system_prompt_sha256,
            verified.observed_vo_basis_sha256,
            {verified.sha256_hex});
        if (verified.isolation_salt.empty()) {
            err = "failed to compute canonical MongrelKV prefix-cache isolation salt";
            return MongrelKvStatus::SecurityViolation;
        }
        verified.isolation_tag = mongrelkv_isolation_tag(verified.isolation_salt);
    }

    if (verified.format == MongrelKvFormat::Mkkv) {
        return mongrelkv_validate_mkkv_fail_closed(page_bytes.data(), page_bytes.size(), err);
    }
    if (verified.format == MongrelKvFormat::Chsp) {
        return mongrelkv_validate_chsp_fail_closed(page_bytes.data(), page_bytes.size(), policy, err);
    }
    if (verified.format != MongrelKvFormat::Mhsp) {
        err = "unrecognized MongrelKV wire magic (expected MKKV, MHSP, or CHSP)";
        return MongrelKvStatus::InvalidRequest;
    }
    if (req.pos_offset != 0) {
        err = "hybrid pages require pos_offset == 0";
        return MongrelKvStatus::InvalidRequest;
    }

    const std::string pmeta_key = req.tenant_id + "|" + matched_dir + "|" + req.page_path + "|" + policy_dig;
    const std::string hkey = make_hydrated_key(verified.sha256_hex, verified.crc32);
    {
        std::shared_ptr<const SavedConversation> hit_conv;
        Qwen4MhspHydrationMeta hit_meta;
        bool h_hit = false;
        {
            std::lock_guard<std::mutex> lk(mu_);
            h_hit = lookup_hydrated_locked(hkey, hit_conv, hit_meta);
            if (policy.immutable_page_cache && !strict_reverify && immutable_generation_ == imm_gen) {
                insert_meta_locked(immutable_path_lru_, immutable_path_idx_, imm_key, req.tenant_id, req.page_path, verified);
            }
            if (!strict_reverify && read_bid_ok && read_bid.page.valid && path_meta_generation_ == pmeta_gen_before) {
                insert_path_meta_locked(pmeta_key, req.tenant_id, req.page_path, read_bid, verified);
            }
        }
        if (h_hit && hit_conv) {
            out_verified = std::move(verified);
            out_conv = std::move(hit_conv);
            out_meta = std::move(hit_meta);
            return MongrelKvStatus::Ok;
        }
    }

    SavedConversation conv;
    Qwen4MhspHydrationMeta meta;
    const auto hst = mongrelkv_mhsp_to_saved_conversation(
        page_bytes.data(), page_bytes.size(),
        geom, opts, req.pos_offset, policy, verified.isolation_salt, conv, meta, err);
    if (hst != MongrelKvStatus::Ok) return hst;
    auto shared_conv = std::make_shared<SavedConversation>(std::move(conv));
    {
        std::lock_guard<std::mutex> lk(mu_);
        insert_hydrated_locked(hkey, req.tenant_id, shared_conv, meta);
        if (policy.immutable_page_cache && !strict_reverify && immutable_generation_ == imm_gen) {
            insert_meta_locked(immutable_path_lru_, immutable_path_idx_, imm_key, req.tenant_id, req.page_path, verified);
        }
        if (!strict_reverify && read_bid_ok && read_bid.page.valid && path_meta_generation_ == pmeta_gen_before) {
            insert_path_meta_locked(pmeta_key, req.tenant_id, req.page_path, read_bid, verified);
        }
    }
    out_verified = std::move(verified);
    out_conv = std::move(shared_conv);
    out_meta = std::move(meta);
    return MongrelKvStatus::Ok;
}

// ---- Bounded GPU Hydrated Buffer Cache ----

MongrelKvGpuHydratedCache::MongrelKvGpuHydratedCache(MongrelKvDeviceOps ops,
                                                     size_t max_bytes,
                                                     size_t max_entries,
                                                     size_t min_free_headroom_bytes)
    : ops_(ops),
      max_bytes_(max_bytes),
      max_entries_(max_entries),
      min_free_headroom_bytes_(min_free_headroom_bytes) {}

MongrelKvGpuHydratedCache::~MongrelKvGpuHydratedCache() {
    clear();
}

void MongrelKvGpuHydratedCache::evict_oldest_locked() {
    if (lru_.empty()) return;
    GpuEntry& victim = lru_.back();
    if (victim.device_slab != nullptr && ops_.free_fn != nullptr) {
        ops_.free_fn(victim.device_slab, victim.slab_bytes, ops_.user);
    }
    cur_bytes_ -= victim.slab_bytes;
    idx_.erase(victim.key);
    lru_.pop_back();
    ++evictions_;
}

void MongrelKvGpuHydratedCache::clear() {
    std::lock_guard<std::mutex> lk(mu_);
    for (auto& e : lru_) {
        if (e.device_slab != nullptr && ops_.free_fn != nullptr) {
            ops_.free_fn(e.device_slab, e.slab_bytes, ops_.user);
            e.device_slab = nullptr;
        }
    }
    lru_.clear();
    idx_.clear();
    cur_bytes_ = 0u;
}

bool MongrelKvGpuHydratedCache::lookup_and_restore(const std::string& key,
                                                   const std::vector<MongrelKvGpuBufferSpan>& target_spans,
                                                   std::vector<int32_t>& out_ids,
                                                   std::string& err) {
    err.clear();
    if (!enabled()) return false;
    std::lock_guard<std::mutex> lk(mu_);
    auto it = idx_.find(key);
    if (it == idx_.end()) {
        ++misses_;
        return false;
    }
    const GpuEntry& entry = *it->second;
    // Phase 1: validate every target span size and pointer before copying a single byte.
    if (target_spans.size() != entry.span_sizes.size()) {
        err = "GPU hydrated cache span count mismatch";
        ++misses_;
        return false;
    }
    for (size_t i = 0; i < target_spans.size(); ++i) {
        if (target_spans[i].bytes != entry.span_sizes[i]) {
            err = "GPU hydrated cache span byte size mismatch";
            ++misses_;
            return false;
        }
        if (target_spans[i].bytes > 0u && target_spans[i].ptr == nullptr) {
            err = "GPU hydrated cache null target pointer";
            return false;
        }
    }
    // Phase 2: D2D restore from contiguous read-only device slab.
    const auto* base = static_cast<const uint8_t*>(entry.device_slab);
    for (size_t i = 0; i < target_spans.size(); ++i) {
        if (target_spans[i].bytes == 0u) continue;
        if (!ops_.copy_d2d_fn(target_spans[i].ptr, base + entry.span_offsets[i], target_spans[i].bytes, ops_.user)) {
            err = "GPU hydrated cache D2D restore copy failed";
            return false;
        }
    }
    lru_.splice(lru_.begin(), lru_, it->second);
    out_ids = entry.ids;
    ++hits_;
    return true;
}

bool MongrelKvGpuHydratedCache::capture(const std::string& key,
                                        const std::vector<MongrelKvGpuBufferSpan>& source_spans,
                                        const std::vector<int32_t>& ids,
                                        std::string& err) {
    err.clear();
    if (!enabled()) return false;

    std::vector<size_t> offsets;
    std::vector<size_t> sizes;
    offsets.reserve(source_spans.size());
    sizes.reserve(source_spans.size());
    size_t total = 0u;
    for (const auto& sp : source_spans) {
        if (sp.bytes > 0u && sp.ptr == nullptr) {
            err = "GPU hydrated cache null source pointer";
            return false;
        }
        const size_t aligned = align_up_256(sp.bytes);
        if (aligned == SIZE_MAX || aligned > SIZE_MAX - total) {
            err = "GPU hydrated cache size overflow";
            return false;
        }
        offsets.push_back(total);
        sizes.push_back(sp.bytes);
        total += aligned;
    }
    if (total == 0u || total > max_bytes_) {
        std::lock_guard<std::mutex> lk(mu_);
        ++skipped_budget_;
        return false;
    }

    std::lock_guard<std::mutex> lk(mu_);
    // Replace any existing entry for the same key first.
    if (auto it = idx_.find(key); it != idx_.end()) {
        if (it->second->device_slab != nullptr) {
            ops_.free_fn(it->second->device_slab, it->second->slab_bytes, ops_.user);
        }
        cur_bytes_ -= it->second->slab_bytes;
        lru_.erase(it->second);
        idx_.erase(it);
    }

    while (!lru_.empty() && (lru_.size() >= max_entries_ || cur_bytes_ + total > max_bytes_)) {
        evict_oldest_locked();
    }

    if (ops_.free_mem_fn != nullptr) {
        size_t free_b = ops_.free_mem_fn(ops_.user);
        const size_t need_b =
            (total > SIZE_MAX - min_free_headroom_bytes_) ? SIZE_MAX : (total + min_free_headroom_bytes_);
        if (free_b > 0u && free_b < need_b) {
            const size_t max_reclaimable = (free_b > SIZE_MAX - cur_bytes_) ? SIZE_MAX : (free_b + cur_bytes_);
            if (max_reclaimable < need_b) {
                ++skipped_budget_;
                return false;
            }
            while (!lru_.empty() && free_b > 0u && free_b < need_b) {
                evict_oldest_locked();
                free_b = ops_.free_mem_fn(ops_.user);
            }
            if (free_b > 0u && free_b < need_b) {
                ++skipped_budget_;
                return false;
            }
        }
    }

    void* slab = ops_.alloc_fn(total, ops_.user);
    if (slab == nullptr) {
        ++skipped_budget_;
        return false;
    }
    auto* dst_base = static_cast<uint8_t*>(slab);
    for (size_t i = 0; i < source_spans.size(); ++i) {
        if (source_spans[i].bytes == 0u) continue;
        if (!ops_.copy_d2d_fn(dst_base + offsets[i], source_spans[i].ptr, source_spans[i].bytes, ops_.user)) {
            ops_.free_fn(slab, total, ops_.user);
            err = "GPU hydrated cache D2D capture copy failed";
            return false;
        }
    }

    GpuEntry entry;
    entry.key = key;
    entry.device_slab = slab;
    entry.slab_bytes = total;
    entry.span_offsets = std::move(offsets);
    entry.span_sizes = std::move(sizes);
    entry.ids = ids;
    lru_.push_front(std::move(entry));
    idx_[key] = lru_.begin();
    cur_bytes_ += total;
    ++captures_;
    return true;
}

MongrelKvGpuCacheStats MongrelKvGpuHydratedCache::stats() const {
    std::lock_guard<std::mutex> lk(mu_);
    MongrelKvGpuCacheStats st{};
    st.hits = hits_;
    st.misses = misses_;
    st.captures = captures_;
    st.evictions = evictions_;
    st.skipped_budget = skipped_budget_;
    st.entries = lru_.size();
    st.bytes = cur_bytes_;
    return st;
}

}  // namespace strata::core
