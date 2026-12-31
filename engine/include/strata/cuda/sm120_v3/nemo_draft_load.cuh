#pragma once
// nemo_draft_load.cuh — from the tensors of the public draft file to the Layer of nemo_draft_sm120.cuh: large matrices and experts to IQ4_XS on the GPU, small ones to Q8_0.
//
//   File f;  f.up_exps = ...;                       // host addresses of the raw tensors, for example in the mapped file; types and shapes as in the comments
//   const std::size_t n = layer_bytes(kept);        // 1.76 GB with all experts, 0.90 GB with half of them
//   build_layer(f, levels, kept, memory, &layer, stream);      // memory: n bytes, device; levels: the 16 levels of IQ4_XS, a runtime input
//
// KEPT EXPERTS. kept[e] = false leaves expert e out: its memory is not needed and the router never chooses it. nullptr keeps all. With the half that was chosen most often in
// other texts the tokens per step fall by 2 to 4% with 1 or 2 drafts (Task 23).
// The levels must ascend, as those of the format do.
#include "nemo_draft_sm120.cuh"

#include <cstring>
#include <vector>

namespace strata::cuda::sm120_v3::nemo_draft {

struct File {  // [rows][columns], raw bytes as in the file (names without "blk.40.")
    const std::uint8_t *up_exps, *down_exps;                                 // ffn_up_exps, ffn_down_exps: MXFP4, [512][4096][768] and [512][768][4096]
    const std::uint8_t *eh, *q, *k, *v, *out;                                // nextn.eh_proj [3072][6144], attn_q [4096][3072], attn_k, attn_v [256][3072], attn_output [3072][4096]: Q8_0
    const std::uint8_t *shared_up, *shared_down, *latent_down, *latent_up;   // ffn_up_shexp, ffn_down_shexp, ffn_latent_down, ffn_latent_up: Q8_0
    const std::uint8_t *index_q, *index_k;                                   // indexer.attn_q_b [512][3072], indexer.attn_k [128][3072]: Q8_0
    const float *index_w, *router;                                           // indexer.proj [4][3072], ffn_gate_inp [512][3072]
    const float *enorm, *hnorm, *attn_norm, *moe_norm, *ffn_norm, *routed_norm, *head_norm;  // nextn.enorm, nextn.hnorm, attn_norm, ffn_pre_exp_norm, ffn_norm, ffn_routed_norm, nextn.shared_head_norm
    const float *index_q_norm, *index_q_bias, *index_k_norm, *index_k_bias, *router_bias;    // indexer.q_norm, indexer.k_norm (weight and bias), exp_probs_b.bias
};

namespace detail {
constexpr std::size_t kExpertWeights = static_cast<std::size_t>(kWidth) * kLatent;
struct Layout {  // offsets, each a multiple of 256
    std::size_t at = 0;
    std::size_t take(std::size_t bytes) {
        const std::size_t p = at;
        at += (bytes + 16 + 255) / 256 * 256;
        return p;
    }
};
struct Places {
    std::size_t eh, q, out, shared_up, shared_down, latent_down, latent_up, kvi, index_q, index_w, router, norms[12], up_table, down_table, experts;
    std::size_t total;
};
inline Places places(int kept) {
    Layout l;
    Places p{};
    const auto iq4 = [&](std::size_t n, std::size_t k) { return l.take(iq4_bytes(n * k)); };
    const auto q8 = [&](std::size_t n, std::size_t k) { return l.take(q8_bytes(n * k)); };
    p.eh = iq4(kDim, 2 * kDim), p.q = iq4(kHeadsDim, kDim), p.out = iq4(kDim, kHeadsDim), p.shared_up = iq4(kWidth, kDim), p.shared_down = iq4(kDim, kWidth), p.latent_down = iq4(kLatent, kDim), p.latent_up = iq4(kDim, kLatent);
    p.kvi = q8(kProjected, kDim), p.index_q = q8(kIndexQuery, kDim), p.index_w = q8(4, kDim), p.router = q8(kExperts, kDim);
    for (std::size_t& n : p.norms) n = l.take(kDim * sizeof(float));
    p.up_table = l.take(kExperts * 8), p.down_table = l.take(kExperts * 8);
    p.experts = l.take(2 * static_cast<std::size_t>(kept) * iq4_bytes(kExpertWeights));
    p.total = l.at;
    return p;
}
inline int count_kept(const bool* kept) {
    int n = 0;
    for (int e = 0; e < kExperts; ++e) n += kept == nullptr || kept[e];
    return n;
}
}  // namespace detail

inline std::size_t layer_bytes(const bool* kept) { return detail::places(detail::count_kept(kept)).total; }

// Synchronous. Needs 32 MB more device memory while it runs. memory: a multiple of 256.
inline cudaError_t build_layer(const File& f, const std::int8_t levels[16], const bool* kept, void* memory, Layer* out, cudaStream_t s) {
    using namespace detail;
    const int count = count_kept(kept);
    if (memory == nullptr || (reinterpret_cast<std::uintptr_t>(memory) & 255u) != 0 || count < kTopK) return cudaErrorInvalidValue;
    for (int i = 1; i < 16; ++i) if (levels[i] <= levels[i - 1]) return cudaErrorInvalidValue;
    const Places p = places(count);
    std::uint8_t* const base = static_cast<std::uint8_t*>(memory);
    constexpr std::size_t kStep = 32u << 20;
    std::uint8_t* buffer = nullptr;
    cudaError_t e = cudaMalloc(&buffer, kStep + 256);
    if (e != cudaSuccess) return e;
    float* const level = reinterpret_cast<float*>(buffer + kStep);
    float host_level[16];
    for (int i = 0; i < 16; ++i) host_level[i] = levels[i];
    e = cudaMemcpyAsync(level, host_level, sizeof(host_level), cudaMemcpyHostToDevice, s);
    const auto to_iq4 = [&](From from, const std::uint8_t* src, std::size_t weights, std::size_t to) {  // piece by piece through the buffer
        const std::size_t block = from == From::kMxfp4 ? 17 : 34, piece = kStep / (block * 8) * 256;     // weights per piece, a multiple of 256
        for (std::size_t at = 0; at < weights && e == cudaSuccess; at += piece) {
            const std::size_t n = weights - at < piece ? weights - at : piece;
            e = cudaMemcpyAsync(buffer, src + at / 32 * block, n / 32 * block, cudaMemcpyHostToDevice, s);
            if (e == cudaSuccess) e = convert(from, buffer, base + to + iq4_bytes(at), n, level, s);
            if (e == cudaSuccess) e = cudaStreamSynchronize(s);
        }
    };
    const auto copy = [&](const void* src, std::size_t bytes, std::size_t to) {
        if (e == cudaSuccess) e = cudaMemcpyAsync(base + to, src, bytes, cudaMemcpyHostToDevice, s);
        if (e == cudaSuccess) e = cudaStreamSynchronize(s);
    };
    const std::size_t D = kDim;
    to_iq4(From::kQ8_0, f.eh, D * 2 * D, p.eh), to_iq4(From::kQ8_0, f.q, kHeadsDim * D, p.q), to_iq4(From::kQ8_0, f.out, D * kHeadsDim, p.out);
    to_iq4(From::kQ8_0, f.shared_up, kWidth * D, p.shared_up), to_iq4(From::kQ8_0, f.shared_down, D * kWidth, p.shared_down);
    to_iq4(From::kQ8_0, f.latent_down, kLatent * D, p.latent_down), to_iq4(From::kQ8_0, f.latent_up, D * kLatent, p.latent_up);
    copy(f.k, q8_bytes(kRow * D), p.kvi), copy(f.v, q8_bytes(kRow * D), p.kvi + q8_bytes(kRow * D)), copy(f.index_k, q8_bytes(kIndexDim * D), p.kvi + 2 * q8_bytes(kRow * D));
    copy(f.index_q, q8_bytes(kIndexQuery * D), p.index_q);
    std::vector<std::uint8_t> small(q8_bytes(kExperts * D));
    quantise_q8_0(f.router, kExperts * D, small.data());
    copy(small.data(), q8_bytes(kExperts * D), p.router);
    quantise_q8_0(f.index_w, 4 * D, small.data());
    copy(small.data(), q8_bytes(4 * D), p.index_w);
    std::vector<float> bias(f.router_bias, f.router_bias + kExperts);
    std::vector<const std::uint8_t*> up(kExperts, nullptr), down(kExperts, nullptr);
    const std::size_t size = iq4_bytes(kExpertWeights), raw = kExpertWeights / 32 * 17;
    int place = 0;
    for (int x = 0; x < kExperts; ++x) {
        if (kept != nullptr && !kept[x]) {
            bias[static_cast<std::size_t>(x)] = -INFINITY;
            continue;
        }
        const std::size_t at = p.experts + 2 * static_cast<std::size_t>(place++) * size;
        to_iq4(From::kMxfp4, f.up_exps + static_cast<std::size_t>(x) * raw, kExpertWeights, at);
        to_iq4(From::kMxfp4, f.down_exps + static_cast<std::size_t>(x) * raw, kExpertWeights, at + size);
        up[static_cast<std::size_t>(x)] = base + at, down[static_cast<std::size_t>(x)] = base + at + size;
    }
    copy(up.data(), kExperts * 8, p.up_table), copy(down.data(), kExperts * 8, p.down_table);
    const struct { const float* from; int n; const float** to; } norms[12] = {{f.enorm, kDim, &out->enorm}, {f.hnorm, kDim, &out->hnorm}, {f.attn_norm, kDim, &out->attn_norm}, {f.moe_norm, kDim, &out->moe_norm},
        {f.ffn_norm, kDim, &out->ffn_norm}, {f.routed_norm, kLatent, &out->routed_norm}, {f.head_norm, kDim, &out->head_norm}, {f.index_q_norm, kDim, &out->index_q_norm}, {f.index_q_bias, kDim, &out->index_q_bias},
        {f.index_k_norm, kIndexDim, &out->index_k_norm}, {f.index_k_bias, kIndexDim, &out->index_k_bias}, {bias.data(), kExperts, &out->router_bias}};
    for (int i = 0; i < 12; ++i) {
        copy(norms[i].from, static_cast<std::size_t>(norms[i].n) * 4, p.norms[i]);
        *norms[i].to = reinterpret_cast<const float*>(base + p.norms[i]);
    }
    out->eh = base + p.eh, out->q = base + p.q, out->out = base + p.out, out->shared_up = base + p.shared_up, out->shared_down = base + p.shared_down, out->latent_down = base + p.latent_down, out->latent_up = base + p.latent_up;
    out->kvi = base + p.kvi, out->index_q = base + p.index_q, out->index_w = base + p.index_w, out->router = base + p.router;
    out->up = reinterpret_cast<const std::uint8_t* const*>(base + p.up_table), out->down = reinterpret_cast<const std::uint8_t* const*>(base + p.down_table);
    const cudaError_t freed = cudaFree(buffer);
    return e != cudaSuccess ? e : freed;
}

}  // namespace strata::cuda::sm120_v3::nemo_draft
