#pragma once

#include "strata/core/geometry.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <utility>
#include <vector>

namespace strata::core {

inline bool ep2_env_on(const char* v) {
    return v != nullptr && v[0] != '\0' && std::atoi(v) != 0;
}

inline bool ep2_requested() {
    return ep2_env_on(std::getenv("STRATA_EP2"));
}

struct Ep2PolicyInput {
    bool enabled = false;
    int device_count = 0;
    ModelGeometry g{};
    bool multi_gpu = false;
    bool has_peer_device = false;
    int pipeline_windows = 0;
    int batch = 1;
    bool native_pack = false;
    bool has_native_head = false;
    bool loop_on = false;
    bool kv_streamed = false;
    bool has_drafter = false;
};

struct Ep2PolicyDecision {
    bool ok = false;
    std::string reason;
};

inline Ep2PolicyDecision ep2_check(const Ep2PolicyInput& in) {
    if (!in.enabled) return {false, "STRATA_EP2 not requested"};
    if (in.device_count < 2) return {false, "STRATA_EP2=1 requires at least 2 CUDA GPUs"};
    if (in.multi_gpu) return {false, "STRATA_EP2=1 cannot be combined with --layer-split"};
    if (in.has_peer_device) return {false, "STRATA_EP2=1 cannot be combined with --peer-device"};
    if (in.pipeline_windows > 0) return {false, "STRATA_EP2=1 cannot be combined with --pipeline-windows"};
    if (in.batch > 1) return {false, "STRATA_EP2=1 supports single-stream decode only (--batch 1)"};
    if (!in.native_pack) return {false, "STRATA_EP2=1 requires a native (IQ/GGUF) pack"};
    if (!in.has_native_head) return {false, "STRATA_EP2=1 requires the native output head"};
    if (in.loop_on) return {false, "STRATA_EP2=1 does not support looped adapters"};
    if (in.kv_streamed) return {false, "STRATA_EP2=1 requires VRAM-resident KV cache (no KV streaming)"};
    if (in.has_drafter) return {false, "STRATA_EP2=1 v1 supports no-MTP / no-DFlash2 decode only (omit --mtp / --dflash2)"};

    const ModelGeometry& g = in.g;
    const bool shape_ok =
        g.n_embd == 2048 && g.n_layers == 40 && g.qsa_interval == 4 &&
        g.n_head == 16 && g.n_head_kv == 2 && g.head_dim == 256 &&
        g.ssm_state_size == 128 && g.ssm_k_heads == 16 && g.ssm_v_heads == 32 &&
        g.ssm_conv_channels == 8192 && g.ssm_value_dim == 4096 &&
        g.hc == 4 && g.hc_lr == 256 &&
        g.n_expert == 256 && g.n_expert_used == 8 && g.n_ff == 512 && g.n_ff_shexp == 512;
    if (!shape_ok) return {false, "STRATA_EP2=1 currently supports q4_lite (Qwen4-35B-A3B) geometry only"};
    return {true, {}};
}

inline ModelGeometry ep2_half_geometry(const ModelGeometry& g) {
    ModelGeometry h = g;
    h.n_head = g.n_head / 2;
    h.n_head_kv = g.n_head_kv / 2;
    h.ssm_k_heads = g.ssm_k_heads / 2;
    h.ssm_v_heads = g.ssm_v_heads / 2;
    h.ssm_conv_channels = 2 * h.ssm_state_size * h.ssm_k_heads + h.ssm_state_size * h.ssm_v_heads;
    h.ssm_value_dim = h.ssm_state_size * h.ssm_v_heads;
    h.n_ff_shexp = g.n_ff_shexp / 2;
    return h;
}

struct Ep2HeadRange {
    int64_t begin = 0;
    int64_t count = 0;
};

struct Ep2GdnSlices {
    Ep2HeadRange q{};
    Ep2HeadRange k{};
    Ep2HeadRange v[2]{};
    int n_v_ranges = 0;
};

// Default GGUF GDN pairing is tiled (qh = hv % 16); STRATA_GDN_PAIR_GROUPED uses hv / 2.
// Each V-head span is a multiple of 8 heads (1024 cols), divisible by 256-elem quant super-blocks.
inline Ep2GdnSlices ep2_gdn_slices(int rank, bool grouped) {
    Ep2GdnSlices s{};
    if (rank == 0) {
        s.q = {0, 8};
        s.k = {0, 8};
        if (grouped) {
            s.v[0] = {0, 16};
            s.n_v_ranges = 1;
        } else {
            s.v[0] = {0, 8};
            s.v[1] = {16, 8};
            s.n_v_ranges = 2;
        }
    } else {
        s.q = {8, 8};
        s.k = {8, 8};
        if (grouped) {
            s.v[0] = {16, 16};
            s.n_v_ranges = 1;
        } else {
            s.v[0] = {8, 8};
            s.v[1] = {24, 8};
            s.n_v_ranges = 2;
        }
    }
    return s;
}

inline void ep2_partition_experts(const std::vector<std::pair<int32_t, int32_t>>& ranked,
                                  int64_t n_layers, int64_t n_expert,
                                  int64_t cap0, int64_t cap1,
                                  std::vector<std::pair<int32_t, int32_t>>& out0,
                                  std::vector<std::pair<int32_t, int32_t>>& out1) {
    out0.clear();
    out1.clear();
    if (n_layers <= 0 || n_expert <= 0 || (cap0 <= 0 && cap1 <= 0)) return;
    std::vector<uint8_t> seen((size_t) (n_layers * n_expert), 0);
    std::vector<int> layer_parity((size_t) n_layers, 0);

    auto emit = [&](int32_t l, int32_t e) {
        if (l < 0 || l >= n_layers || e < 0 || e >= n_expert) return;
        const size_t idx = (size_t) l * (size_t) n_expert + (size_t) e;
        if (seen[idx]) return;
        seen[idx] = 1;
        const bool can0 = (int64_t) out0.size() < cap0;
        const bool can1 = (int64_t) out1.size() < cap1;
        if (!can0 && !can1) return;
        int target = 0;
        if (can0 && can1) {
            target = layer_parity[(size_t) l] & 1;
            layer_parity[(size_t) l] ^= 1;
        } else {
            target = can0 ? 0 : 1;
        }
        if (target == 0) out0.emplace_back(l, e);
        else out1.emplace_back(l, e);
    };

    for (const auto& pr : ranked) {
        if ((int64_t) out0.size() >= cap0 && (int64_t) out1.size() >= cap1) break;
        emit(pr.first, pr.second);
    }
    for (int32_t e = 0; e < n_expert && ((int64_t) out0.size() < cap0 || (int64_t) out1.size() < cap1); ++e) {
        for (int32_t l = 0; l < n_layers && ((int64_t) out0.size() < cap0 || (int64_t) out1.size() < cap1); ++l) {
            emit(l, e);
        }
    }
}

}  // namespace strata::core
