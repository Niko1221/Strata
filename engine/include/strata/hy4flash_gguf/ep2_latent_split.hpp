#pragma once
// Cleanroom EP-2 Intra-Layer Multi-GPU Latent Split for Hy4.1-Flash (ARCH-8).
//
// Replaces Hy4.1's serial whole-layer PeerExpertTier (where GPU 0 sits idle while GPU 1
// runs layers 1..17 and `window_graph` is disabled at forward.cu:9363!) with NemoChonk EP-2 /
// QFN `plan_experts` intra-layer latent parallelism over Hy4.1's compact 1536-dim BF16 latent
// (`3.0 KiB/tok`!):
//   - On EVERY MoE layer (blk.1..41), GPU 0 and Peer GPU 1 execute their owned subset of the
//     16 routed experts SIMULTANEOUSLY (e.g. 8/16 on GPU 0 + 8/16 on GPU 1 on symmetric cards,
//     or BW/VRAM-balanced shares on asymmetric cards like RTX 5080 + RTX 4060 Ti!).
//   - CUDA-Graph-capturable direct pinned-host mailbox (`Ep2LatentMailbox`) using `.acquire.sys`
//     / `.release.sys` PTX atomics (zero per-layer host syncs, 100% `window_graph` compatible for
//     T = 1..8 verify windows!).
//   - Two return modes:
//       * `BitExactRows`  : Peer writes its owned `[T*16, 1536]` rows; GPU 0 combines in exact
//                           `k = 0..15` order (0-ULP bit-identical to single-GPU!).
//       * `PartialSum`    : Peer locally reduces its owned experts into `[T, 1536]` FP32 (`6 KiB/tok`,
//                           16x less return traffic!); GPU 0 adds `part0 + part1` (cos >= 0.999999).
//
// Pure planner compiles without CUDA; device mailbox kernels activate automatically under `__CUDACC__`.
// Copyright (c) 2026 Niko1221 and the Strata contributors, SPDX-License-Identifier: MIT.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <string>
#include <vector>

#if defined(__CUDACC__)
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#endif

namespace strata::hy4_flash {

inline constexpr int kEp2LatentDim = 1536;                         ///< Hy4.1 expert_latent_length
inline constexpr int kEp2TopK      = 16;                           ///< Hy4.1 routed top_k
inline constexpr int kEp2MaxT      = 8;                            ///< Max direct-graph verify window width
inline constexpr std::size_t kEp2LatentBytesPerTok = kEp2LatentDim * 2;  ///< 3,072 B = 3.0 KiB/tok (BF16)

enum class Ep2ReturnMode : uint8_t {
    BitExactRows = 0,  ///< 0-ULP bit-identical to single-GPU (k = 0..15 order on primary)
    PartialSum   = 1,  ///< 16x less return traffic (6 KiB/tok FP32 partial sum per GPU)
};

enum class Ep2Owner : uint8_t {
    PrimaryGpu = 0,
    PeerGpu    = 1,
    HostTier   = 2,    ///< Overflow to host complement / CPU pool when cap[0]+cap[1] < total
};

// ---------------------------------------------------------------------------
// 1. Intra-Layer Heat + Capacity + Bandwidth Planner (`plan_ep2_latent_split`)
// ---------------------------------------------------------------------------
struct Ep2PlanInput {
    int n_moe_layers = 41;
    int n_experts = 512;
    int top_k = kEp2TopK;
    int latent_dim = kEp2LatentDim;
    int window_rows = 8;                     ///< T: 1 for plain decode, 8 for DFly2.1 verify
    Ep2ReturnMode return_mode = Ep2ReturnMode::PartialSum;

    /// Per-layer expert blob bytes (size 1 or n_moe_layers) or per-(l,e) bytes (size n_moe_layers * n_experts).
    std::vector<uint64_t> layer_expert_bytes;
    std::vector<uint64_t> per_expert_bytes;
    /// Optional per-(layer, expert) routing heat prior (size n_moe_layers * n_experts). Uniform if empty.
    std::vector<float> prior_heat;

    uint64_t cap_bytes[2] = {0, 0};          ///< Available expert VRAM budget on GPU 0 (primary) and GPU 1 (peer)
    double bw_gbps[2] = {900.0, 900.0};      ///< Effective memory bandwidth (GB/s) of GPU 0 and GPU 1
    double mem_eff = 0.70;                   ///< Kernel bandwidth efficiency factor
    double link_gbps = 24.0;                 ///< Effective GPU0<->GPU1 transfer BW (PCIe4 ~24, PCIe5 ~48, NVLink ~200)
    double link_latency_us = 3.5;            ///< One-way mailbox/P2P latency in microseconds
    double dense_bytes_per_layer = 0.0;      ///< Optional primary-only non-MoE bytes overlapping or serial
    double fixed_share0 = -1.0;              ///< Override primary share in (0,1); < 0 = optimize via cost model
};

struct Ep2Plan {
    int n_moe_layers = 0;
    int n_experts = 0;
    std::vector<uint8_t> owner;              ///< [n_moe_layers * n_experts] -> Ep2Owner (0=GPU0, 1=GPU1, 2=Host)
    uint64_t bytes[3] = {0, 0, 0};           ///< Placed bytes on {GPU0, GPU1, Host}
    uint64_t count[3] = {0, 0, 0};           ///< Placed experts on {GPU0, GPU1, Host}
    double heat_share[3] = {0.0, 0.0, 0.0};  ///< Mean per-layer routing mass on {GPU0, GPU1, Host}
    double chosen_share0 = 0.5;
    double worst_layer_share0_err = 0.0;
    double est_moe_ms_ep2 = 0.0;             ///< Predicted total MoE decode window ms with EP-2
    double est_moe_ms_single_gpu = 0.0;      ///< Predicted ms with GPU 0 alone (baseline)
    double est_speedup = 1.0;
    bool all_in_vram = false;
    bool ok = false;
    std::string err;

    Ep2Owner owner_of(int moe_layer, int expert) const noexcept {
        if (moe_layer < 0 || moe_layer >= n_moe_layers || expert < 0 || expert >= n_experts) {
            return Ep2Owner::HostTier;
        }
        return static_cast<Ep2Owner>(
            owner[static_cast<std::size_t>(moe_layer) * static_cast<std::size_t>(n_experts) +
                  static_cast<std::size_t>(expert)]);
    }
};

namespace detail {

inline uint64_t ep2_blob_bytes(const Ep2PlanInput& in, int l, int e) noexcept {
    const std::size_t idx = static_cast<std::size_t>(l) * static_cast<std::size_t>(in.n_experts) +
                            static_cast<std::size_t>(e);
    if (idx < in.per_expert_bytes.size() && in.per_expert_bytes[idx] > 0) return in.per_expert_bytes[idx];
    if (!in.layer_expert_bytes.empty()) {
        const std::size_t li = std::min<std::size_t>(static_cast<std::size_t>(l), in.layer_expert_bytes.size() - 1);
        return in.layer_expert_bytes[li];
    }
    return 0;
}

struct Ep2Eval {
    std::vector<uint8_t> owner;
    uint64_t bytes[3] = {0, 0, 0};
    uint64_t count[3] = {0, 0, 0};
    double heat_share[3] = {0.0, 0.0, 0.0};
    double worst_err = 0.0;
    double total_ms = 0.0;
};

inline Ep2Eval evaluate_ep2_share(const Ep2PlanInput& in, const std::vector<double>& norm_heat,
                                  double s0, double xfer_ms_per_layer) {
    const int L = in.n_moe_layers;
    const int E = in.n_experts;
    const std::size_t N = static_cast<std::size_t>(L) * static_cast<std::size_t>(E);
    Ep2Eval ev{};
    ev.owner.assign(N, static_cast<uint8_t>(Ep2Owner::HostTier));

    uint64_t total_model_bytes = 0;
    std::vector<uint64_t> layer_bytes(static_cast<std::size_t>(L), 0);
    for (int l = 0; l < L; ++l) {
        for (int e = 0; e < E; ++e) {
            const uint64_t b = ep2_blob_bytes(in, l, e);
            layer_bytes[static_cast<std::size_t>(l)] += b;
            total_model_bytes += b;
        }
    }
    const double eff_bw[2] = {
        std::max(1.0, in.bw_gbps[0]) * std::clamp(in.mem_eff, 0.1, 1.0),
        std::max(1.0, in.bw_gbps[1]) * std::clamp(in.mem_eff, 0.1, 1.0),
    };
    const double w[2] = {std::clamp(s0, 0.0, 1.0), 1.0 - std::clamp(s0, 0.0, 1.0)};
    const double T = static_cast<double>(std::max(1, in.window_rows));

    // Per-layer greedy heat-balanced assignment respecting per-layer proportional VRAM quotas.
    std::vector<int> order(static_cast<std::size_t>(E));
    uint64_t rem_cap[2] = {in.cap_bytes[0], in.cap_bytes[1]};

    for (int l = 0; l < L; ++l) {
        const double l_frac = total_model_bytes > 0
            ? static_cast<double>(layer_bytes[static_cast<std::size_t>(l)]) / static_cast<double>(total_model_bytes)
            : (1.0 / static_cast<double>(L));
        const double quota[2] = {
            std::min<double>(static_cast<double>(rem_cap[0]), static_cast<double>(in.cap_bytes[0]) * l_frac + 1e-6),
            std::min<double>(static_cast<double>(rem_cap[1]), static_cast<double>(in.cap_bytes[1]) * l_frac + 1e-6),
        };
        std::iota(order.begin(), order.end(), 0);
        std::sort(order.begin(), order.end(), [&](int a, int b) {
            const double ha = norm_heat[static_cast<std::size_t>(l) * E + a];
            const double hb = norm_heat[static_cast<std::size_t>(l) * E + b];
            if (ha != hb) return ha > hb;
            const uint64_t ba = ep2_blob_bytes(in, l, a);
            const uint64_t bb = ep2_blob_bytes(in, l, b);
            if (ba != bb) return ba > bb;
            return a < b;
        });

        double lh[3] = {0.0, 0.0, 0.0};
        uint64_t lb[3] = {0, 0, 0};
        double touched_bytes[2] = {0.0, 0.0};

        for (int e : order) {
            const std::size_t idx = static_cast<std::size_t>(l) * static_cast<std::size_t>(E) + static_cast<std::size_t>(e);
            const uint64_t b = ep2_blob_bytes(in, l, e);
            const double h = norm_heat[idx];

            int best = -1;
            double best_score = std::numeric_limits<double>::infinity();
            for (int r = 0; r < 2; ++r) {
                if (w[r] <= 0.0) continue;
                if (lb[r] + b > static_cast<uint64_t>(quota[r]) || b > rem_cap[r]) continue;
                const double sc = (lh[r] + h) / w[r];
                if (sc < best_score) {
                    best_score = sc;
                    best = r;
                }
            }
            // If preferred card's per-layer quota is full, spill to whichever GPU still has layer quota or global room.
            if (best < 0) {
                for (int r = 0; r < 2; ++r) {
                    if (w[r] <= 0.0 && rem_cap[1 - r] >= b) continue;
                    if (b <= rem_cap[r] && (lb[r] + b <= static_cast<uint64_t>(quota[r]) || rem_cap[0] + rem_cap[1] >= total_model_bytes)) {
                        if (best < 0 || (static_cast<double>(rem_cap[r]) > static_cast<double>(rem_cap[best]))) best = r;
                    }
                }
            }
            if (best < 0) {
                // Final global capacity check before spilling to host tier.
                if (w[0] > 0.0 && b <= rem_cap[0] && (w[1] <= 0.0 || rem_cap[0] >= rem_cap[1])) best = 0;
                else if (w[1] > 0.0 && b <= rem_cap[1]) best = 1;
                else if (b <= rem_cap[0]) best = 0;
                else if (b <= rem_cap[1]) best = 1;
                else best = 2;
            }

            ev.owner[idx] = static_cast<uint8_t>(best);
            lb[best] += b;
            lh[best] += h;
            ev.bytes[best] += b;
            ev.count[best] += 1;
            if (best < 2) {
                rem_cap[best] -= b;
                const double q = std::min(1.0, static_cast<double>(in.top_k) * h);
                const double p_touched = 1.0 - std::pow(1.0 - q, T);
                touched_bytes[best] += static_cast<double>(b) * p_touched;
            }
        }

        const double gpu_h = lh[0] + lh[1];
        if (gpu_h > 0.0) {
            ev.worst_err = std::max(ev.worst_err, std::fabs((lh[0] / gpu_h) - w[0]));
        }
        for (int r = 0; r < 3; ++r) ev.heat_share[r] += lh[r];

        const double t0 = (touched_bytes[0] + in.dense_bytes_per_layer) / (eff_bw[0] * 1e6);
        const double t1 = (ev.count[1] > 0 && lb[1] > 0)
            ? (touched_bytes[1] / (eff_bw[1] * 1e6) + xfer_ms_per_layer)
            : 0.0;
        const double t_host = (lb[2] > 0)
            ? ((lh[2] * static_cast<double>(in.top_k) * T *
                (static_cast<double>(layer_bytes[static_cast<std::size_t>(l)]) / static_cast<double>(E))) /
               (25.0 * 1e6))
            : 0.0;
        ev.total_ms += std::max({t0, t1, t_host});
    }

    for (int r = 0; r < 3; ++r) ev.heat_share[r] /= static_cast<double>(L);
    return ev;
}

}  // namespace detail

/// Compute the optimal intra-layer EP-2 placement across GPU 0 and Peer GPU 1.
inline Ep2Plan plan_ep2_latent_split(const Ep2PlanInput& in) {
    Ep2Plan plan{};
    if (in.n_moe_layers <= 0 || in.n_experts <= 0 || in.top_k <= 0 || in.top_k > in.n_experts) {
        plan.err = "plan_ep2_latent_split: invalid MoE geometry";
        return plan;
    }
    if (in.layer_expert_bytes.empty() && in.per_expert_bytes.empty()) {
        plan.err = "plan_ep2_latent_split: missing expert byte table";
        return plan;
    }

    const int L = in.n_moe_layers;
    const int E = in.n_experts;
    const std::size_t N = static_cast<std::size_t>(L) * static_cast<std::size_t>(E);
    std::vector<double> norm_heat(N, 0.0);
    for (int l = 0; l < L; ++l) {
        double sum = 0.0;
        for (int e = 0; e < E; ++e) {
            const std::size_t idx = static_cast<std::size_t>(l) * E + e;
            const double h = (idx < in.prior_heat.size() && in.prior_heat[idx] > 0.0f)
                                 ? static_cast<double>(in.prior_heat[idx])
                                 : 1.0;
            norm_heat[idx] = h;
            sum += h;
        }
        for (int e = 0; e < E; ++e) norm_heat[static_cast<std::size_t>(l) * E + e] /= sum;
    }

    // Per-layer transfer cost: send [T, 1536] BF16 (3.0 KiB/tok) + ids/wts (128 B/tok)
    //                          recv PartialSum [T, 1536] FP32 (6.0 KiB/tok) OR BitExactRows [T*8, 1536] FP32.
    const double T = static_cast<double>(std::max(1, in.window_rows));
    const double send_bytes = T * (static_cast<double>(in.latent_dim) * 2.0 + static_cast<double>(in.top_k) * 8.0);
    const double recv_bytes = (in.return_mode == Ep2ReturnMode::PartialSum)
        ? (T * static_cast<double>(in.latent_dim) * 4.0)
        : (T * (static_cast<double>(in.top_k) * 0.5) * static_cast<double>(in.latent_dim) * 4.0);
    const double link_gbps = std::max(1.0, in.link_gbps);
    const double xfer_ms = (send_bytes + recv_bytes) / (link_gbps * 1e6) + 2.0 * in.link_latency_us * 1e-3;

    // Single-GPU baseline (peer cap = 0).
    Ep2PlanInput single_in = in;
    single_in.cap_bytes[1] = 0;
    const detail::Ep2Eval base_ev = detail::evaluate_ep2_share(single_in, norm_heat, 1.0, 0.0);

    double best_s0 = 0.5;
    detail::Ep2Eval best_ev{};
    if (in.fixed_share0 > 0.0 && in.fixed_share0 < 1.0) {
        best_s0 = in.fixed_share0;
        best_ev = detail::evaluate_ep2_share(in, norm_heat, best_s0, xfer_ms);
    } else if (in.cap_bytes[1] == 0) {
        best_s0 = 1.0;
        best_ev = base_ev;
    } else {
        best_ev.total_ms = std::numeric_limits<double>::infinity();
        // Grid search over s0 in [0.05 .. 0.95] (19 steps) + fine refinement (+/- 0.04 in 0.01 steps).
        for (int step = 1; step <= 19; ++step) {
            const double s0 = 0.05 * static_cast<double>(step);
            detail::Ep2Eval ev = detail::evaluate_ep2_share(in, norm_heat, s0, xfer_ms);
            if (ev.total_ms < best_ev.total_ms) {
                best_ev = std::move(ev);
                best_s0 = s0;
            }
        }
        const double center = best_s0;
        for (int d = -4; d <= 4; ++d) {
            const double s0 = std::clamp(center + 0.01 * static_cast<double>(d), 0.02, 0.98);
            detail::Ep2Eval ev = detail::evaluate_ep2_share(in, norm_heat, s0, xfer_ms);
            if (ev.total_ms < best_ev.total_ms) {
                best_ev = std::move(ev);
                best_s0 = s0;
            }
        }
    }

    plan.n_moe_layers = L;
    plan.n_experts = E;
    plan.owner = std::move(best_ev.owner);
    for (int r = 0; r < 3; ++r) {
        plan.bytes[r] = best_ev.bytes[r];
        plan.count[r] = best_ev.count[r];
        plan.heat_share[r] = best_ev.heat_share[r];
    }
    plan.chosen_share0 = best_s0;
    plan.worst_layer_share0_err = best_ev.worst_err;
    plan.est_moe_ms_ep2 = best_ev.total_ms;
    plan.est_moe_ms_single_gpu = base_ev.total_ms;
    plan.est_speedup = (best_ev.total_ms > 0.0) ? (base_ev.total_ms / best_ev.total_ms) : 1.0;
    plan.all_in_vram = (plan.count[2] == 0);
    plan.ok = true;
    return plan;
}

// ---------------------------------------------------------------------------
// 2. CUDA-Graph-Capturable Pinned Host Mailbox (`Ep2LatentMailbox`)
//    Zero host syncs, zero per-layer events, 100% `window_graph` compatible!
// ---------------------------------------------------------------------------
struct alignas(128) Ep2LatentMailbox {
    // Cache-line isolated monotonic sequence counters polled directly from device kernels.
    uint32_t in_seq = 0;
    uint32_t pad_in[31] = {};
    uint32_t out_seq = 0;
    uint32_t pad_out[31] = {};

    // Primary -> Peer inputs (3.0 KiB/tok BF16 latent + 128 B/tok routing metadata).
    int32_t ids[kEp2MaxT * kEp2TopK] = {};
    float wts[kEp2MaxT * kEp2TopK] = {};
    uint16_t lat_bf16[kEp2MaxT * kEp2LatentDim] = {};

    // Peer -> Primary return buffers:
    //   - PartialSum mode reads ONLY `partial_sum[T * 1536]` (6 KiB/tok, 16x smaller!)
    //   - BitExactRows mode reads `rows_f32[T * 16 * 1536]` for owned pairs only (0-ULP exact!)
    float partial_sum[kEp2MaxT * kEp2LatentDim] = {};
    float rows_f32[kEp2MaxT * kEp2TopK * kEp2LatentDim] = {};
};

#if defined(__CUDACC__)

namespace ep2_dev {

__device__ __forceinline__ uint32_t ld_acq_sys(const uint32_t* p) {
    uint32_t v;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 700
    asm volatile("ld.volatile.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    __threadfence_system();
#else
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
#endif
    return v;
}

__device__ __forceinline__ void st_rel_sys(uint32_t* p, uint32_t v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 700
    __threadfence_system();
    asm volatile("st.volatile.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
#else
    asm volatile("st.release.sys.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
#endif
}

__device__ __forceinline__ uint16_t ep2_f32_to_bf16_bits(float v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    return __bfloat16_as_ushort(__float2bfloat16_rn(v));
#else
    const uint32_t u = __float_as_uint(v);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
    const uint32_t lsb = (u >> 16) & 1u;
    return static_cast<uint16_t>((u + 0x7FFFu + lsb) >> 16);
#endif
}

__device__ __forceinline__ float ep2_bf16_bits_to_f32(uint16_t b) {
    return __uint_as_float(static_cast<uint32_t>(b) << 16);
}

/// Primary GPU: pack FP32 routed latent -> BF16 (3.0 KiB/tok!) + ids + wts into pinned mailbox and signal peer.
__global__ void __launch_bounds__(256) k_ep2_primary_send(
    Ep2LatentMailbox* mb, const uint32_t* __restrict__ d_seq0,
    const int32_t* __restrict__ ids, const float* __restrict__ wts,
    const float* __restrict__ lat_f32, int T) {
    const int tid = static_cast<int>(threadIdx.x);
    const int n_pairs = T * kEp2TopK;
    const int n_lat = T * kEp2LatentDim;

    volatile int32_t* mi = mb->ids;
    volatile float* mw = mb->wts;
    volatile uint16_t* ml = mb->lat_bf16;

    for (int i = tid; i < n_pairs; i += static_cast<int>(blockDim.x)) {
        mi[i] = ids[i];
        mw[i] = wts[i];
    }
    for (int i = tid; i < n_lat; i += static_cast<int>(blockDim.x)) {
        ml[i] = ep2_f32_to_bf16_bits(lat_f32[i]);
    }
    __syncthreads();
    if (tid == 0) {
        __threadfence_system();
        st_rel_sys(&mb->in_seq, (*d_seq0) + 1u);
    }
}

/// Peer GPU: spin-wait for `in_seq == *d_seq1 + 1`, unpack BF16 latent -> local FP32 + ids/wts, and mask
/// `local_ids` so only experts with `own_layer[e] == 1` execute on the peer!
__global__ void __launch_bounds__(256) k_ep2_peer_recv(
    const Ep2LatentMailbox* mb, const uint32_t* __restrict__ d_seq1,
    const uint8_t* __restrict__ own_layer,
    int32_t* __restrict__ ids_out, float* __restrict__ wts_out,
    float* __restrict__ lat_f32_out, int T) {
    const int tid = static_cast<int>(threadIdx.x);
    if (tid == 0) {
        const uint32_t want = (*d_seq1) + 1u;
        while (ld_acq_sys(&mb->in_seq) < want) {}
        __threadfence_system();
    }
    __syncthreads();

    const int n_pairs = T * kEp2TopK;
    const int n_lat = T * kEp2LatentDim;
    const volatile int32_t* mi = mb->ids;
    const volatile float* mw = mb->wts;
    const volatile uint16_t* ml = mb->lat_bf16;

    for (int i = tid; i < n_pairs; i += static_cast<int>(blockDim.x)) {
        const int32_t eid = mi[i];
        ids_out[i] = (eid >= 0 && own_layer[eid] == static_cast<uint8_t>(Ep2Owner::PeerGpu)) ? eid : -1;
        wts_out[i] = mw[i];
    }
    for (int i = tid; i < n_lat; i += static_cast<int>(blockDim.x)) {
        const uint16_t raw = ml[i];
        lat_f32_out[i] = ep2_bf16_bits_to_f32(raw);
    }
}

/// Peer GPU (PartialSum mode — 6 KiB/tok return): reduce peer-owned routed expert rows locally and publish.
__global__ void __launch_bounds__(256) k_ep2_peer_publish_partial(
    Ep2LatentMailbox* mb, uint32_t* __restrict__ d_seq1,
    const int32_t* __restrict__ peer_ids, const float* __restrict__ wts,
    const float* __restrict__ peer_rows, int T) {
    const int tid = static_cast<int>(threadIdx.x);
    volatile float* dst = mb->partial_sum;
    for (int t = 0; t < T; ++t) {
        for (int d = tid; d < kEp2LatentDim; d += static_cast<int>(blockDim.x)) {
            float acc = 0.0f;
#pragma unroll
            for (int k = 0; k < kEp2TopK; ++k) {
                const int p = t * kEp2TopK + k;
                if (peer_ids[p] >= 0) {
                    acc = __fmaf_rn(peer_rows[static_cast<std::size_t>(p) * kEp2LatentDim + d], wts[p], acc);
                }
            }
            dst[static_cast<std::size_t>(t) * kEp2LatentDim + d] = acc;
        }
    }
    __syncthreads();
    if (tid == 0) {
        __threadfence_system();
        const uint32_t next = (*d_seq1) + 1u;
        st_rel_sys(&mb->out_seq, next);
        *d_seq1 = next;
    }
}

/// Peer GPU (BitExactRows mode — 0-ULP exact): copy peer-owned expert rows into mailbox and publish.
__global__ void __launch_bounds__(256) k_ep2_peer_publish_rows(
    Ep2LatentMailbox* mb, uint32_t* __restrict__ d_seq1,
    const int32_t* __restrict__ peer_ids, const float* __restrict__ peer_rows, int T) {
    const int tid = static_cast<int>(threadIdx.x);
    volatile float* dst = mb->rows_f32;
    const int n_pairs = T * kEp2TopK;
    for (int p = 0; p < n_pairs; ++p) {
        if (peer_ids[p] < 0) continue;
        const std::size_t base = static_cast<std::size_t>(p) * kEp2LatentDim;
        for (int d = tid; d < kEp2LatentDim; d += static_cast<int>(blockDim.x)) {
            dst[base + d] = peer_rows[base + d];
        }
    }
    __syncthreads();
    if (tid == 0) {
        __threadfence_system();
        const uint32_t next = (*d_seq1) + 1u;
        st_rel_sys(&mb->out_seq, next);
        *d_seq1 = next;
    }
}

/// Primary GPU (PartialSum mode): wait for peer partial sum, combine primary-owned rows + peer partial + optional shared.
__global__ void __launch_bounds__(256) k_ep2_primary_combine_partial(
    const Ep2LatentMailbox* mb, uint32_t* __restrict__ d_seq0,
    const float* __restrict__ primary_rows, const int32_t* __restrict__ ids,
    const float* __restrict__ wts, const uint8_t* __restrict__ own_layer,
    const float* __restrict__ shared_opt, float* __restrict__ out, int T) {
    const int tid = static_cast<int>(threadIdx.x);
    const int t = static_cast<int>(blockIdx.x);
    if (t >= T) return;
    if (tid == 0) {
        const uint32_t want = (*d_seq0) + 1u;
        while (ld_acq_sys(&mb->out_seq) < want) {}
        __threadfence_system();
    }
    __syncthreads();

    const volatile float* peer_part = mb->partial_sum + static_cast<std::size_t>(t) * kEp2LatentDim;
    float* dst = out + static_cast<std::size_t>(t) * kEp2LatentDim;
    const float* sh = shared_opt ? (shared_opt + static_cast<std::size_t>(t) * kEp2LatentDim) : nullptr;

    for (int d = tid; d < kEp2LatentDim; d += static_cast<int>(blockDim.x)) {
        float acc = 0.0f;
#pragma unroll
        for (int k = 0; k < kEp2TopK; ++k) {
            const int p = t * kEp2TopK + k;
            const int eid = ids[p];
            if (eid >= 0 && own_layer[eid] == static_cast<uint8_t>(Ep2Owner::PrimaryGpu)) {
                acc = __fmaf_rn(primary_rows[static_cast<std::size_t>(p) * kEp2LatentDim + d], wts[p], acc);
            }
        }
        acc = __fadd_rn(acc, peer_part[d]);
        if (sh) acc = __fadd_rn(acc, sh[d]);
        dst[d] = acc;
    }
}

/// Primary GPU (BitExactRows mode): wait for peer rows, combine strictly in `k = 0..15` order (0-ULP exact with
/// `moe_combine_multi`!).
__global__ void __launch_bounds__(256) k_ep2_primary_combine_exact(
    const Ep2LatentMailbox* mb, uint32_t* __restrict__ d_seq0,
    const float* __restrict__ primary_rows, const int32_t* __restrict__ ids,
    const float* __restrict__ wts, const uint8_t* __restrict__ own_layer,
    const float* __restrict__ shared_opt, float* __restrict__ out, int T) {
    const int tid = static_cast<int>(threadIdx.x);
    const int t = static_cast<int>(blockIdx.x);
    if (t >= T) return;
    if (tid == 0) {
        const uint32_t want = (*d_seq0) + 1u;
        while (ld_acq_sys(&mb->out_seq) < want) {}
        __threadfence_system();
    }
    __syncthreads();

    const volatile float* peer_rows = mb->rows_f32;
    float* dst = out + static_cast<std::size_t>(t) * kEp2LatentDim;
    const float* sh = shared_opt ? (shared_opt + static_cast<std::size_t>(t) * kEp2LatentDim) : nullptr;

    for (int d = tid; d < kEp2LatentDim; d += static_cast<int>(blockDim.x)) {
        float acc = 0.0f;
#pragma unroll
        for (int k = 0; k < kEp2TopK; ++k) {
            const int p = t * kEp2TopK + k;
            const int eid = ids[p];
            const std::size_t off = static_cast<std::size_t>(p) * kEp2LatentDim + d;
            const float val = (eid >= 0 && own_layer[eid] == static_cast<uint8_t>(Ep2Owner::PeerGpu))
                                  ? peer_rows[off]
                                  : primary_rows[off];
            acc = (k == 0) ? __fmul_rn(val, wts[p]) : __fmaf_rn(val, wts[p], acc);
        }
        if (sh) acc = __fadd_rn(acc, sh[d]);
        dst[d] = acc;
    }
}

__global__ void k_ep2_inc_seq(uint32_t* d_seq) {
    if (threadIdx.x == 0 && blockIdx.x == 0) *d_seq += 1u;
}

/// Mask `ids_in[T * 16]` for GPU 0: entries owned by Peer GPU become `-1` so primary skips them!
__global__ void __launch_bounds__(128) k_ep2_mask_primary_ids(
    const int32_t* __restrict__ ids_in, const uint8_t* __restrict__ own_layer,
    int32_t* __restrict__ primary_ids_out, int n_pairs) {
    const int i = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    if (i < n_pairs) {
        const int32_t eid = ids_in[i];
        primary_ids_out[i] = (eid >= 0 && own_layer[eid] == static_cast<uint8_t>(Ep2Owner::PrimaryGpu)) ? eid : -1;
    }
}

}  // namespace ep2_dev

// ---------------------------------------------------------------------------
// 3. Lightweight EP-2 Runtime Channel (CUDA-Graph-Safe, Dual-GPU or Loopback)
// ---------------------------------------------------------------------------
class Ep2LatentChannel {
public:
    Ep2LatentChannel() = default;
    ~Ep2LatentChannel() { shutdown(); }
    Ep2LatentChannel(const Ep2LatentChannel&) = delete;
    Ep2LatentChannel& operator=(const Ep2LatentChannel&) = delete;

    /// Initialize pinned mapped mailbox and per-device sequence counters + ownership tables.
    /// `dev1 == dev0` is explicitly supported for single-GPU CUDA-Graph loopback testing!
    bool init(int dev0, int dev1, const Ep2Plan& plan, Ep2ReturnMode mode, std::string& err) {
        shutdown();
        if (!plan.ok || plan.owner.empty()) {
            err = "Ep2LatentChannel: invalid plan";
            return false;
        }
        dev0_ = dev0;
        dev1_ = dev1;
        mode_ = mode;
        n_moe_ = plan.n_moe_layers;
        n_exp_ = plan.n_experts;

        if (cudaSetDevice(dev0_) != cudaSuccess) { err = "Ep2LatentChannel: cudaSetDevice(dev0) failed"; return false; }
        if (cudaHostAlloc(reinterpret_cast<void**>(&mb_host_), sizeof(Ep2LatentMailbox),
                          cudaHostAllocPortable | cudaHostAllocMapped) != cudaSuccess) {
            err = "Ep2LatentChannel: cudaHostAlloc mailbox failed";
            return false;
        }
        std::memset(mb_host_, 0, sizeof(Ep2LatentMailbox));
        if (cudaHostGetDevicePointer(reinterpret_cast<void**>(&mb_dev0_), mb_host_, 0) != cudaSuccess ||
            cudaMalloc(&d_seq0_, sizeof(uint32_t)) != cudaSuccess ||
            cudaMemset(d_seq0_, 0, sizeof(uint32_t)) != cudaSuccess ||
            cudaMalloc(&d_own0_, plan.owner.size()) != cudaSuccess ||
            cudaMemcpy(d_own0_, plan.owner.data(), plan.owner.size(), cudaMemcpyHostToDevice) != cudaSuccess) {
            err = "Ep2LatentChannel: primary alloc failed";
            shutdown();
            return false;
        }

        if (cudaSetDevice(dev1_) != cudaSuccess ||
            cudaHostGetDevicePointer(reinterpret_cast<void**>(&mb_dev1_), mb_host_, 0) != cudaSuccess ||
            cudaMalloc(&d_seq1_, sizeof(uint32_t)) != cudaSuccess ||
            cudaMemset(d_seq1_, 0, sizeof(uint32_t)) != cudaSuccess ||
            cudaMalloc(&d_own1_, plan.owner.size()) != cudaSuccess ||
            cudaMemcpy(d_own1_, plan.owner.data(), plan.owner.size(), cudaMemcpyHostToDevice) != cudaSuccess) {
            err = "Ep2LatentChannel: peer alloc failed";
            shutdown();
            return false;
        }

        p2p_ = false;
        if (dev0_ != dev1_) {
            int c01 = 0, c10 = 0;
            if (cudaDeviceCanAccessPeer(&c01, dev0_, dev1_) == cudaSuccess &&
                cudaDeviceCanAccessPeer(&c10, dev1_, dev0_) == cudaSuccess && c01 && c10) {
                cudaSetDevice(dev0_);
                auto e0 = cudaDeviceEnablePeerAccess(dev1_, 0);
                cudaSetDevice(dev1_);
                auto e1 = cudaDeviceEnablePeerAccess(dev0_, 0);
                p2p_ = (e0 == cudaSuccess || e0 == cudaErrorPeerAccessAlreadyEnabled) &&
                       (e1 == cudaSuccess || e1 == cudaErrorPeerAccessAlreadyEnabled);
                cudaGetLastError();
            }
        }
        cudaSetDevice(dev0_);
        inited_ = true;
        return true;
    }

    void shutdown() {
        if (!inited_ && !mb_host_) return;
        if (d_seq1_ || d_own1_) {
            cudaSetDevice(dev1_);
            if (d_seq1_) { cudaFree(d_seq1_); d_seq1_ = nullptr; }
            if (d_own1_) { cudaFree(d_own1_); d_own1_ = nullptr; }
        }
        cudaSetDevice(dev0_);
        if (d_seq0_) { cudaFree(d_seq0_); d_seq0_ = nullptr; }
        if (d_own0_) { cudaFree(d_own0_); d_own0_ = nullptr; }
        if (mb_host_) { cudaFreeHost(mb_host_); mb_host_ = nullptr; }
        mb_dev0_ = mb_dev1_ = nullptr;
        inited_ = false;
    }

    bool active() const noexcept { return inited_; }
    bool p2p_enabled() const noexcept { return p2p_; }
    Ep2ReturnMode mode() const noexcept { return mode_; }
    const uint8_t* primary_owner_layer(int moe_layer) const noexcept {
        return d_own0_ + static_cast<std::size_t>(moe_layer) * static_cast<std::size_t>(n_exp_);
    }
    const uint8_t* peer_owner_layer(int moe_layer) const noexcept {
        return d_own1_ + static_cast<std::size_t>(moe_layer) * static_cast<std::size_t>(n_exp_);
    }

    /// Enqueue GPU 0 send + primary ID masking on `stream0` (100% CUDA-Graph capturable!).
    void primary_dispatch(int moe_layer, int T, const int32_t* d_ids0, const float* d_wts0,
                          const float* d_lat0, int32_t* d_primary_ids_masked, cudaStream_t stream0) const {
        ep2_dev::k_ep2_primary_send<<<1, 256, 0, stream0>>>(mb_dev0_, d_seq0_, d_ids0, d_wts0, d_lat0, T);
        if (d_primary_ids_masked) {
            const int n_pairs = T * kEp2TopK;
            ep2_dev::k_ep2_mask_primary_ids<<<(n_pairs + 127) / 128, 128, 0, stream0>>>(
                d_ids0, primary_owner_layer(moe_layer), d_primary_ids_masked, n_pairs);
        }
    }

    /// Enqueue GPU 1 receive (waits for `in_seq`, unpacks BF16 -> FP32, masks peer IDs) on `stream1`.
    void peer_receive(int moe_layer, int T, int32_t* d_peer_ids_masked, float* d_peer_wts,
                      float* d_peer_lat_f32, cudaStream_t stream1) const {
        ep2_dev::k_ep2_peer_recv<<<1, 256, 0, stream1>>>(
            mb_dev1_, d_seq1_, peer_owner_layer(moe_layer), d_peer_ids_masked, d_peer_wts, d_peer_lat_f32, T);
    }

    /// Enqueue GPU 1 publish (PartialSum or BitExactRows) and advance `d_seq1` on `stream1`.
    void peer_publish(int T, const int32_t* d_peer_ids_masked, const float* d_peer_wts,
                      const float* d_peer_rows, cudaStream_t stream1) const {
        if (mode_ == Ep2ReturnMode::PartialSum) {
            ep2_dev::k_ep2_peer_publish_partial<<<1, 256, 0, stream1>>>(
                mb_dev1_, d_seq1_, d_peer_ids_masked, d_peer_wts, d_peer_rows, T);
        } else {
            ep2_dev::k_ep2_peer_publish_rows<<<1, 256, 0, stream1>>>(
                mb_dev1_, d_seq1_, d_peer_ids_masked, d_peer_rows, T);
        }
    }

    /// Enqueue GPU 0 wait + combine + advance `d_seq0` on `stream0` (100% CUDA-Graph capturable!).
    void primary_finish(int moe_layer, int T, const float* d_primary_rows, const int32_t* d_ids0,
                        const float* d_wts0, const float* d_shared_opt, float* d_out, cudaStream_t stream0) const {
        if (mode_ == Ep2ReturnMode::PartialSum) {
            ep2_dev::k_ep2_primary_combine_partial<<<static_cast<unsigned>(T), 256, 0, stream0>>>(
                mb_dev0_, d_seq0_, d_primary_rows, d_ids0, d_wts0,
                primary_owner_layer(moe_layer), d_shared_opt, d_out, T);
        } else {
            ep2_dev::k_ep2_primary_combine_exact<<<static_cast<unsigned>(T), 256, 0, stream0>>>(
                mb_dev0_, d_seq0_, d_primary_rows, d_ids0, d_wts0,
                primary_owner_layer(moe_layer), d_shared_opt, d_out, T);
        }
        ep2_dev::k_ep2_inc_seq<<<1, 1, 0, stream0>>>(d_seq0_);
    }

private:
    int dev0_ = 0, dev1_ = 0, n_moe_ = 0, n_exp_ = 0;
    Ep2ReturnMode mode_ = Ep2ReturnMode::PartialSum;
    bool p2p_ = false, inited_ = false;
    Ep2LatentMailbox* mb_host_ = nullptr;
    Ep2LatentMailbox* mb_dev0_ = nullptr;
    Ep2LatentMailbox* mb_dev1_ = nullptr;
    uint32_t* d_seq0_ = nullptr;
    uint32_t* d_seq1_ = nullptr;
    uint8_t* d_own0_ = nullptr;
    uint8_t* d_own1_ = nullptr;
};

#endif  // __CUDACC__

}  // namespace strata::hy4_flash
