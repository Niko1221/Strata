#pragma once

#include "strata/kernels/kv_ext.hpp"

#include <array>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace strata::kernels { struct QsaShapes; struct KvarnStage; }

namespace strata::core {
struct ModelGeometry;
struct SessionState;
struct QsaExtendedKv;
struct QsaState;

enum class KvPoolRole { Target, Draft, Placeholder };

struct KvExtFormatTraits {
    std::string_view name;
    kernels::KvExtFormat format;
    uint32_t wire_id;
    bool is_kvarn;
    uint32_t k_bits, v_bits, group_tokens;
    bool rot_k, rot_v, optional_rotation;
    uint32_t k_body_row_bytes, v_body_row_bytes;
    kernels::KvExtFormat draft_format;
};

inline constexpr KvExtFormatTraits kKvExtFormats[] = {
    {"fp16",   kernels::KvExtFormat::Fp16,   0, false, 0, 0,   0, false, false, false,   0,   0, kernels::KvExtFormat::Fp16},
    {"int8",   kernels::KvExtFormat::Int8,   1, false, 0, 0,   0, false, false, true,  528, 528, kernels::KvExtFormat::Int8},
    {"fp8",    kernels::KvExtFormat::Fp8,    2, false, 0, 0,   0, false, false, true,  528, 528, kernels::KvExtFormat::Fp8},
    {"q4_0",   kernels::KvExtFormat::Q4_0,   3, false, 0, 0,   0, true,  true,  false, 288, 288, kernels::KvExtFormat::Q4_0},
    {"k8v4",   kernels::KvExtFormat::K8V4,   4, false, 0, 0,   0, false, true,  false, 528, 288, kernels::KvExtFormat::Int8},
    {"kvarn2", kernels::KvExtFormat::Kvarn2, 6, true,  2, 2, 128, true,  true,  false,   0,   0, kernels::KvExtFormat::Q4_0},
    {"kvarn3", kernels::KvExtFormat::Kvarn3, 7, true,  3, 3, 128, true,  true,  false,   0,   0, kernels::KvExtFormat::Q4_0},
    {"kvarn4", kernels::KvExtFormat::Kvarn4, 5, true,  4, 4, 128, true,  true,  false,   0,   0, kernels::KvExtFormat::Q4_0},
    {"kvarn5", kernels::KvExtFormat::Kvarn5, 8, true,  5, 5, 128, true,  true,  false,   0,   0, kernels::KvExtFormat::Int8},
    {"kvarn6", kernels::KvExtFormat::Kvarn6, 9, true,  6, 6, 128, true,  true,  false,   0,   0, kernels::KvExtFormat::Int8},
    {"kvarn7", kernels::KvExtFormat::Kvarn7, 10,true,  7, 7, 128, true,  true,  false,   0,   0, kernels::KvExtFormat::Int8},
    {"kvarn8", kernels::KvExtFormat::Kvarn8, 11,true,  8, 8, 128, true,  true,  false,   0,   0, kernels::KvExtFormat::Int8},
};

// Mixed names are for reporting and snapshots. CLI selection uses the two side flags.
inline constexpr auto kMixedKvNames = [] {
    std::array<std::array<char, 14>, 49> names{};
    for (uint32_t k = 2; k <= 8; ++k) {
        for (uint32_t v = 2; v <= 8; ++v) {
            names[(k - 2) * 7 + v - 2] = {'k', 'v', 'a', 'r', 'n', char('0' + k), '/',
                                         'k', 'v', 'a', 'r', 'n', char('0' + v), '\0'};
        }
    }
    return names;
}();

inline constexpr auto kMixedKvTraits = [] {
    using namespace kernels;
    std::array<KvExtFormatTraits, 49> pairs{};
    for (uint32_t k = 2; k <= 8; ++k) {
        for (uint32_t v = 2; v <= 8; ++v) {
            if (k == v) continue;
            const size_t idx = (k - 2) * 7 + v - 2;
            const auto format = kv_ext_kvarn_format_for_pair(k, v);
            pairs[idx] = {kMixedKvNames[idx].data(), format, static_cast<uint32_t>(format),
                          true, k, v, kKvExtGroupTokens, true, true, false, 0, 0,
                          k <= 4 ? KvExtFormat::Q4_0 : KvExtFormat::Int8};
        }
    }
    return pairs;
}();

inline constexpr const KvExtFormatTraits* kv_ext_mixed_traits(uint32_t id) {
    if (!kernels::kv_ext_kvarn_mixed(id)) return nullptr;
    const auto k = kernels::kv_ext_kvarn_k_bits(id), v = kernels::kv_ext_kvarn_v_bits(id);
    return &kMixedKvTraits[(k - 2) * 7 + v - 2];
}

inline constexpr const KvExtFormatTraits* kv_ext_traits(kernels::KvExtFormat format) {
    for (const auto& traits : kKvExtFormats) if (traits.format == format) return &traits;
    return kv_ext_mixed_traits(static_cast<uint32_t>(format));
}

inline constexpr const KvExtFormatTraits* kv_ext_wire_traits(uint32_t id) {
    for (const auto& traits : kKvExtFormats) if (traits.wire_id == id) return &traits;
    return kv_ext_mixed_traits(id);
}

struct KvExtRoutes {
    int batch = 0;
    int pipeline_windows = 0;
    bool short_attention = false;
    bool loop_adapter = false;
    bool tree_verify = false;
};

// An empty diagnostic permits the caller to attach the extended state.
const char* validate_kv_ext_capability(std::string_view architecture, const ModelGeometry& g,
                                      const kernels::QsaShapes& shape, const kernels::KvExtPolicy& policy,
                                      const KvExtRoutes& routes);
bool kv_ext_tree_requested();
const kernels::KvExtPolicy& qsa_extended_policy();

struct KvExtOptions {
    std::optional<uint32_t> tail, tail_alias, iterations;
    std::optional<std::string> k, v;
    bool parse(std::string_view option, std::string_view value);
    // Resolve both sides and the requested policy before probing any device.
    const char* resolve(std::string_view base, int64_t max_context, kernels::KvExtPolicy& raw) const;
};

const char* configure_kv_ext(std::string& name, const KvExtOptions& options, int64_t max_context,
                            int64_t resident, int primary, std::span<const int> split,
                            const KvExtRoutes& routes, kernels::KvExtPolicy& policy);

class FollowLogitDump {
public:
    bool open(const std::string& path, uint32_t vocab);
    explicit operator bool() const { return file_ != nullptr; }
    float* row_data() { return row_.data(); }
    bool append(uint64_t q_pos, uint32_t target);
    bool flush_count();
private:
    bool write(const void* data, size_t bytes);
    std::unique_ptr<std::FILE, decltype(&std::fclose)> file_{nullptr, &std::fclose};
    std::vector<float> row_;
    uint64_t count_ = 0, flushed_ = 0;
};

void report_kv_ext_allocation(const ModelGeometry& g, std::span<const SessionState* const> owners);
void report_kv_ext_attention(int device);
void report_kv_ext_prefill_attention(bool timing);

#if defined(STRATA_HAS_KV_EXT)
bool prepare_extended_prompt(const QsaExtendedKv& ext, const float* k, const float* v,
                             uint16_t* k_exact, uint16_t* v_exact, const int32_t* steps,
                             uint32_t pos, uint32_t rows, cudaStream_t stream, bool rotate, std::string& err,
                             uint8_t* scratch, kernels::KvarnStage& stage);
bool attend_extended_prompt(const QsaState& st, const kernels::KvarnStage& stage, bool prefetched,
                            const float* q, const int32_t* ids,
                            const int32_t* steps, float* output, float* scratch, const kernels::QsaShapes& shape,
                            int64_t cap, int64_t batch, int64_t rows, cudaStream_t stream);
bool commit_extended_prompt(const QsaState& st, uint32_t pos, uint32_t rows,
                            const uint16_t* k, const uint16_t* v, cudaStream_t stream);
#endif

} // namespace strata::core
