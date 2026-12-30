#pragma once
// prefill_sm120.cuh — the feed-forward matrices of the four models times many rows of x at once, for weights in IQ2_XXS, IQ2_S, IQ3_XXS, IQ3_S and
// Q4_K, on the INT8 tensor cores: the routed experts, and the shared and dense matrices that are listed in Q4_K. Optional: include it for the prefill.
//
// IQ2_S is less accurate here than the other formats: up to 2.9e-5 of sum|w x| measured, against at most 4.2e-7. Its blocks have two scales, and the kernel takes its
// rounding constant away for both halves at once.
//
// For M = 1, 4 and 8 use the entry points of the model headers. These here take any M; they are made for hundreds of rows.
//
//   models::Device dev;  models::init_device(&dev);
//   prefill::Books books;  prefill::register_codebook(&books, WeightFormat::IQ2_XXS, magnitudes, 256, 8, unit);   // once per IQ format; Q4_K needs none
//   const prefill::Plan p = prefill::hy41::moe_routed_gate_up.plan(dev, books, WeightFormat::IQ2_XXS, /*M=*/512, /*experts=*/16);
//   // once per stream: p.progress_words 32-bit words of device memory, set to zero. Every launch leaves them zero.
//   GroupedGemv<ActQ81> g{};  g.experts = {ptr, ids, 16};  g.x = {q8, meta};  g.y = y;  g.M = 512;  g.shared_x = true;      // N and K may stay 0
//   prefill::hy41::moe_routed_gate_up(g, p, progress, stream, /*pdl=*/true);
//
// BUFFERS. y: FP32 [slot][M][N], at a multiple of 8 bytes. x: Q8_1 rows, [M][K] if g.shared_x, else [slot][M][K]; codes, meta data and every weight matrix
// at multiples of 16 bytes. A slot with id -1 is left out and its part of y stays as it is. Sums over the experts (g.sum) are refused.
// The codebooks are not those of models::register_codebook(): this kernel has a table of its own. Every magnitude is in 1 ... 63.
//
// RETURN VALUES as in model_ops_sm120.cuh. Nothing is launched unless it is cudaSuccess.
//
// REPEATABILITY. If a tile is cut, its parts are added in the order in which they finish, so the last bits can differ from run to run.
// Plan::config.snap = 1 << 20 keeps every tile whole; that can be slower.
//
// PDL. The codebook is read before the wait, so no kernel of the same chain may write it. Launches that can overlap in time need progress words of their own.
#include "dsv41_sm120.cuh"
#include "hy41_sm120.cuh"
#include "nemochonk_sm120.cuh"
#include "qwen4_sm120.cuh"
#include "tma_quant_gemm.cuh"

namespace strata::cuda::sm120_v3::prefill {

constexpr std::uint32_t kFormats = models::formats(WeightFormat::IQ2_XXS, WeightFormat::IQ2_S, WeightFormat::IQ3_XXS, WeightFormat::IQ3_S, WeightFormat::Q4_K);
constexpr qgemm::Format format_of(WeightFormat q) {  // q is one of kFormats
    return q == WeightFormat::IQ2_XXS ? qgemm::Format::kIQ2_XXS : q == WeightFormat::IQ2_S ? qgemm::Format::kIQ2_S : q == WeightFormat::IQ3_XXS ? qgemm::Format::kIQ3_XXS
           : q == WeightFormat::IQ3_S ? qgemm::Format::kIQ3_S : qgemm::Format::kQ4_K;
}

// The caller owns it. One per device.
struct Books {
    qgemm::Book book[5];           // indexed by qgemm::Format
    std::uint32_t registered = 0;  // models::formats() bits
};
// The arguments of models::register_codebook(). Uses device memory, release_books() frees it. Waits for the device.
inline cudaError_t register_codebook(Books* b, WeightFormat q, const std::uint8_t* magnitudes, int codes, int weights, float unit) {
    if ((models::formats(q) & kFormats & models::kCodebookFormats) == 0 || (b->registered & models::formats(q)) != 0) return cudaErrorInvalidValue;
    const cudaError_t e = qgemm::register_book(format_of(q), magnitudes, codes, weights, unit, &b->book[static_cast<int>(format_of(q))]);
    if (e != cudaSuccess) return e;
    b->registered |= models::formats(q);
    return cudaDeviceSynchronize();
}
inline cudaError_t release_books(Books* b) {
    cudaError_t first = cudaSuccess;
    for (qgemm::Book& x : b->book) {
        const cudaError_t e = cudaFree(x.table);
        if (first == cudaSuccess) first = e;
        x.table = nullptr;
    }
    b->registered = 0;
    return first;
}

struct Plan {
    cudaError_t status = cudaErrorInvalidValue;  // cudaSuccess: the plan can be launched
    WeightFormat quant = WeightFormat::IQ2_XXS;
    qgemm::Config config;                        // any member may be changed; config.progress is not used
    int M = 0, N = 0, K = 0, experts = 0;
    std::size_t progress_words = 0;              // 32-bit words
};

template <const models::Op& op>
struct Product {
    static_assert((op.listed & kFormats) != 0 && op.groups == 0, "the operation has no weights in these formats");

    // experts: slots per launch, at most the number of experts of the layer; 1 for a dense matrix.
    Plan plan(const models::Device& d, const Books& b, WeightFormat q, int M, int experts = 1) const {
        Plan p;
        p.quant = q;
        if (!models::has_card(d)) {
            p.status = cudaErrorInvalidDevice;
            return p;
        }
        if ((op.listed & models::formats(q)) == 0 || M < 1 || experts < 1 || experts > (op.top_k > 0 ? op.experts : 1)) return p;
        if ((kFormats & models::formats(q)) == 0) {
            p.status = cudaErrorNotSupported;
            return p;
        }
        if ((models::formats(q) & models::kCodebookFormats & ~b.registered) != 0) {
            p.status = cudaErrorInvalidResourceHandle;
            return p;
        }
        p.config = qgemm::default_config(d.card, format_of(q), M, op.N, op.K, experts);
        p.config.book = b.book[static_cast<int>(format_of(q))];
        p.M = M;
        p.N = op.N;
        p.K = op.K;
        p.experts = experts;
        p.progress_words = qgemm::progress_words(M, op.N, experts);
        p.status = cudaSuccess;
        return p;
    }
    cudaError_t operator()(const GroupedGemv<ActQ81>& g, const Plan& p, std::uint32_t* progress, cudaStream_t stream, bool pdl) const { return only<kFormats>(g, p, progress, stream, pdl); }
    // Compiles only the formats in kOnly, for example models::formats(WeightFormat::Q4_K).
    template <std::uint32_t kOnly>
    cudaError_t only(GroupedGemv<ActQ81> g, const Plan& p, std::uint32_t* progress, cudaStream_t stream, bool pdl) const {
        if (p.status != cudaSuccess) return p.status;
        const auto odd = [](const void* at, std::uintptr_t to) { return at == nullptr || (reinterpret_cast<std::uintptr_t>(at) & (to - 1)) != 0; };
        const bool lists = op.top_k > 0;
        if (g.M != p.M || p.N != op.N || p.K != op.K || (g.N != 0 && g.N != op.N) || (g.K != 0 && g.K != op.K) || g.sum || odd(g.y, 8) || odd(g.x.q, 16) || odd(g.x.meta, 16) || odd(progress, 4)) return cudaErrorInvalidValue;
        if (lists ? g.dense != nullptr || g.experts.ptr == nullptr || g.experts.ids == nullptr || g.experts.count != p.experts : odd(g.dense, 16) || g.experts.ptr != nullptr) return cudaErrorInvalidValue;
        g.N = op.N;
        g.K = op.K;
        qgemm::Config c = p.config;
        c.progress = progress;
        constexpr std::uint32_t kUse = kOnly & op.listed & kFormats;
        if constexpr ((kUse & models::formats(WeightFormat::IQ2_XXS)) != 0) {
            if (p.quant == WeightFormat::IQ2_XXS) return qgemm::launch<qgemm::IQ2_XXS>(g, c, stream, pdl);
        }
        if constexpr ((kUse & models::formats(WeightFormat::IQ2_S)) != 0) {
            if (p.quant == WeightFormat::IQ2_S) return qgemm::launch<qgemm::IQ2_S>(g, c, stream, pdl);
        }
        if constexpr ((kUse & models::formats(WeightFormat::IQ3_XXS)) != 0) {
            if (p.quant == WeightFormat::IQ3_XXS) return qgemm::launch<qgemm::IQ3_XXS>(g, c, stream, pdl);
        }
        if constexpr ((kUse & models::formats(WeightFormat::IQ3_S)) != 0) {
            if (p.quant == WeightFormat::IQ3_S) return qgemm::launch<qgemm::IQ3_S>(g, c, stream, pdl);
        }
        if constexpr ((kUse & models::formats(WeightFormat::Q4_K)) != 0) {
            if (p.quant == WeightFormat::Q4_K) return qgemm::launch<qgemm::Q4_K>(g, c, stream, pdl);
        }
        return cudaErrorInvalidValue;
    }
    static constexpr const models::Op& shape() { return op; }
};

namespace hy41 {
inline constexpr Product<sm120_v3::hy41::ops::moe_routed_gate_up> moe_routed_gate_up{};
inline constexpr Product<sm120_v3::hy41::ops::moe_routed_down> moe_routed_down{};
}  // namespace hy41
namespace nemochonk {
inline constexpr Product<sm120_v3::nemochonk::ops::moe_routed_w1> moe_routed_w1{};
inline constexpr Product<sm120_v3::nemochonk::ops::moe_routed_w2> moe_routed_w2{};
inline constexpr Product<sm120_v3::nemochonk::ops::moe_shared_w1> moe_shared_w1{};
inline constexpr Product<sm120_v3::nemochonk::ops::moe_shared_w2> moe_shared_w2{};
inline constexpr Product<sm120_v3::nemochonk::ops::dense_ffn_w1> dense_ffn_w1{};
inline constexpr Product<sm120_v3::nemochonk::ops::dense_ffn_w2> dense_ffn_w2{};
}  // namespace nemochonk
namespace qwen4 {
inline constexpr Product<sm120_v3::qwen4::ops::moe_routed_gate_up> moe_routed_gate_up{};
inline constexpr Product<sm120_v3::qwen4::ops::moe_routed_down> moe_routed_down{};
}  // namespace qwen4
namespace dsv41 {
inline constexpr Product<sm120_v3::dsv41::ops::moe_routed_gate_up> moe_routed_gate_up{};
inline constexpr Product<sm120_v3::dsv41::ops::moe_routed_down> moe_routed_down{};
}  // namespace dsv41

// Every product of this file, for tests and tables.
template <class Fn>
inline void for_each_product(Fn&& fn) {
    fn("hy41", hy41::moe_routed_gate_up);
    fn("hy41", hy41::moe_routed_down);
    fn("nemochonk", nemochonk::moe_routed_w1);
    fn("nemochonk", nemochonk::moe_routed_w2);
    fn("nemochonk", nemochonk::moe_shared_w1);
    fn("nemochonk", nemochonk::moe_shared_w2);
    fn("nemochonk", nemochonk::dense_ffn_w1);
    fn("nemochonk", nemochonk::dense_ffn_w2);
    fn("qwen4", qwen4::moe_routed_gate_up);
    fn("qwen4", qwen4::moe_routed_down);
    fn("dsv41", dsv41::moe_routed_gate_up);
    fn("dsv41", dsv41::moe_routed_down);
}

}  // namespace strata::cuda::sm120_v3::prefill
