// engine/src/glimmer/glimmer_sm120_wave2.cu
// Compiled ONLY for sm_120a (RTX 5090 / 5080 / 5070 Ti / 5070 / 5060 Ti / RTX PRO 6000 Blackwell).
// Strictly fenced from sm_121 (GB10) and all pre-Blackwell architectures at both compile time and runtime.

#include "glimmer_sm120_wave2.hpp"

#include "nc_iq_tables.hpp"
#include "strata/cuda/sm120/act_quant_sm120.cuh"
#include "strata/cuda/sm120/dense_sm120.cuh"
#include "strata/cuda/sm120/glue_sm120.cuh"
#include "strata/cuda/sm120/iq_single_sm120.cuh"
#include "strata/cuda/sm120/kv_fp16_q8_sm120.cuh"
#include "strata/cuda/sm120/q4_sm120.cuh"
#include "strata/cuda/sm120/tma_quant_gemm.cuh"

#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace strata::glimmer::sm120w2 {

using namespace strata::cuda::sm120;

namespace {

inline bool aligned_to(const void* p, std::size_t a) noexcept {
    return p != nullptr && (reinterpret_cast<std::uintptr_t>(p) & (a - 1u)) == 0u;
}

inline int single_book_idx(int qtype) noexcept {
    switch (qtype) {
        case 16: return 0;  // IQ2_XXS
        case 17: return 1;  // IQ2_XS
        case 22: return 2;  // IQ2_S
        case 18: return 3;  // IQ3_XXS
        case 21: return 4;  // IQ3_S
        default: return -1;
    }
}

inline int qgemm_book_idx(int qtype) noexcept {
    switch (qtype) {
        case 16: return 0;  // IQ2_XXS
        case 22: return 1;  // IQ2_S
        case 18: return 2;  // IQ3_XXS
        case 21: return 3;  // IQ3_S
        default: return -1;
    }
}

}  // namespace

struct Context::Impl {
    int dev = 0;
    Card card{};
    uint32_t mask = 0u;
    int max_m = 0;
    int max_k = 0;
    int max_n = 0;

    std::int8_t* d_q8_q = nullptr;
    Q81Meta* d_q8_meta = nullptr;
    std::uint32_t* d_progress = nullptr;
    std::size_t progress_words_cap = 0;
    bool q8_valid = false;
    const float* q8_src = nullptr;
    int q8_m = 0;
    int q8_k = 0;

    // Native D=128 GQA workspace (allocated lazily if launch_gqa128_fp16 is called).
    kv::Workspace gqa_ws{};
    int gqa_ws_rows = 0;
    int gqa_ws_splits = 0;

    // Registered exact IQ codebooks.
    single::Book single_books[5]{};
    bool single_books_ok[5]{};
    qgemm::Book qgemm_books[4]{};
    bool qgemm_books_ok[4]{};

    ~Impl() { destroy(); }

    void destroy() {
        cudaSetDevice(dev);
        for (int i = 0; i < 5; ++i) {
            if (single_books_ok[i]) {
                single::release_book(&single_books[i]);
                single_books_ok[i] = false;
            }
        }
        for (int i = 0; i < 4; ++i) {
            if (qgemm_books_ok[i]) {
                if (qgemm_books[i].table) cudaFree(qgemm_books[i].table);
                qgemm_books[i].table = nullptr;
                qgemm_books_ok[i] = false;
            }
        }
        if (gqa_ws.o) { cudaFree(gqa_ws.o); gqa_ws.o = nullptr; }
        if (gqa_ws.ml) { cudaFree(gqa_ws.ml); gqa_ws.ml = nullptr; }
        if (d_progress) { cudaFree(d_progress); d_progress = nullptr; }
        if (d_q8_meta) { cudaFree(d_q8_meta); d_q8_meta = nullptr; }
        if (d_q8_q) { cudaFree(d_q8_q); d_q8_q = nullptr; }
    }
};

Context::~Context() { release(); }

void Context::release() {
    delete impl;
    impl = nullptr;
}

bool Context::init(int device, int max_m, int max_k, int max_n, uint32_t feature_mask) {
    release();
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, device) != cudaSuccess) return false;
    // Strict per-architecture separation: sm_120 ONLY (exclude sm_121 GB10 and pre-Blackwell).
    if (prop.major != 12 || prop.minor != 0) return false;

    if (const char* env = std::getenv("STRATA_GLIMMER_SM120_MASK"); env != nullptr && env[0] != '\0') {
        feature_mask = static_cast<uint32_t>(std::strtoul(env, nullptr, 0));
    }
    if (feature_mask == 0u) return false;

    if (cudaSetDevice(device) != cudaSuccess) return false;
    auto* st = new Impl();
    st->dev = device;
    st->card = classify_card(prop.multiProcessorCount, prop.totalGlobalMem, prop.l2CacheSize);
    st->mask = feature_mask;
    st->max_m = max_m;
    st->max_k = max_k;
    st->max_n = max_n;

    const std::size_t q_bytes = static_cast<std::size_t>(max_m) * static_cast<std::size_t>(max_k);
    const std::size_t meta_count = static_cast<std::size_t>(max_m) * static_cast<std::size_t>((max_k + 31) / 32);
    if (cudaMalloc(&st->d_q8_q, q_bytes) != cudaSuccess ||
        cudaMalloc(&st->d_q8_meta, meta_count * sizeof(Q81Meta)) != cudaSuccess) {
        delete st;
        return false;
    }

    const std::size_t pwords = qgemm::progress_words(max_m, max_n, 1);
    if (pwords > 0) {
        if (cudaMalloc(&st->d_progress, pwords * sizeof(std::uint32_t)) != cudaSuccess ||
            cudaMemset(st->d_progress, 0, pwords * sizeof(std::uint32_t)) != cudaSuccess) {
            delete st;
            return false;
        }
        st->progress_words_cap = pwords;
    }

    // Register exact IQ codebooks from Strata's single-source-of-truth host tables.
    namespace iqtab = strata::nemochonk::iq;
    struct BookSpec {
        int s_idx;
        int q_idx;
        iq::Format s_fmt;
        qgemm::Format q_fmt;
        const std::uint8_t* mag;
        int codes;
        int weights;
        float unit;
    };
    const BookSpec specs[5] = {
        {0, 0, iq::Format::kIQ2_XXS, qgemm::Format::kIQ2_XXS,
         reinterpret_cast<const std::uint8_t*>(iqtab::g_host_iq2xxs_grid), 256, 8, 0.125f},
        {1, -1, iq::Format::kIQ2_XS, qgemm::Format::kIQ2_XXS,
         reinterpret_cast<const std::uint8_t*>(iqtab::g_host_iq2xs_grid), 512, 8, 0.125f},
        {2, 1, iq::Format::kIQ2_S, qgemm::Format::kIQ2_S,
         reinterpret_cast<const std::uint8_t*>(iqtab::g_host_iq2s_grid), 1024, 8, 0.125f},
        {3, 2, iq::Format::kIQ3_XXS, qgemm::Format::kIQ3_XXS,
         reinterpret_cast<const std::uint8_t*>(iqtab::g_host_iq3xxs_grid), 256, 4, 0.25f},
        {4, 3, iq::Format::kIQ3_S, qgemm::Format::kIQ3_S,
         reinterpret_cast<const std::uint8_t*>(iqtab::g_host_iq3s_grid), 512, 4, 1.0f},
    };
    for (const auto& sp : specs) {
        if (sp.mag == nullptr) continue;
        if (single::register_book(sp.s_fmt, sp.mag, sp.codes, sp.weights, sp.unit, &st->single_books[sp.s_idx]) == cudaSuccess) {
            st->single_books_ok[sp.s_idx] = true;
        }
        if (sp.q_idx >= 0) {
            if (qgemm::register_book(sp.q_fmt, sp.mag, sp.codes, sp.weights, sp.unit, &st->qgemm_books[sp.q_idx]) == cudaSuccess) {
                st->qgemm_books_ok[sp.q_idx] = true;
            }
        }
    }

    impl = st;
    std::fprintf(stderr,
                 "[glimmer] sm120_wave2 ready: dev=%d sms=%d tier=%d mask=0x%x q8_mib=%.1f\n",
                 device, st->card.sm_count, static_cast<int>(st->card.tier), feature_mask,
                 static_cast<double>(q_bytes + meta_count * sizeof(Q81Meta)) / (1024.0 * 1024.0));
    return true;
}

bool Context::available() const noexcept { return impl != nullptr; }
uint32_t Context::mask() const noexcept { return impl ? impl->mask : 0u; }
bool Context::q8_valid() const noexcept { return impl && impl->q8_valid; }
void Context::invalidate_q8() noexcept {
    if (impl) {
        impl->q8_valid = false;
        impl->q8_src = nullptr;
    }
}

bool Context::rmsnorm_q8(const float* x, const float* gamma, float* out_f,
                         int M, int K, float eps, cudaStream_t stream, bool pdl) {
    if (!has(kPdlGlue) || M < 1 || M > impl->max_m || K > impl->max_k || K > 8192 || (K & 31) != 0) return false;
    if (!aligned_to(x, 16) || !aligned_to(gamma, 16) || (out_f != nullptr && !aligned_to(out_f, 16))) return false;
    const glue::Out<std::int8_t> out{out_f, impl->d_q8_q, impl->d_q8_meta};
    if (glue::launch_rmsnorm<std::int8_t>(x, gamma, out, M, K, eps, stream, pdl) != cudaSuccess) return false;
    impl->q8_valid = true;
    impl->q8_src = out_f;
    impl->q8_m = M;
    impl->q8_k = K;
    return true;
}

bool Context::residual_norm_q8(float* res, const float* branch, const float* post_gamma,
                               const float* pre_gamma, float* out_f,
                               int M, int K, float post_eps, float pre_eps,
                               cudaStream_t stream, bool pdl) {
    if (!has(kPdlGlue) || M < 1 || M > impl->max_m || K > impl->max_k || K > 8192 || (K & 31) != 0) return false;
    if (!aligned_to(res, 16) || !aligned_to(branch, 16) || !aligned_to(pre_gamma, 16) ||
        (post_gamma != nullptr && !aligned_to(post_gamma, 16)) ||
        (out_f != nullptr && !aligned_to(out_f, 16))) return false;
    glue::ResidualNorm rn{};
    rn.residual = res;
    rn.a = branch;
    rn.b = nullptr;
    rn.post_gamma = post_gamma;
    rn.pre_gamma = pre_gamma;
    rn.K = K;
    rn.eps = pre_eps;
    rn.post_eps = post_eps;
    const glue::Out<std::int8_t> out{out_f, impl->d_q8_q, impl->d_q8_meta};
    if (glue::launch_residual_norm<std::int8_t>(rn, out, M, stream, pdl) != cudaSuccess) return false;
    impl->q8_valid = true;
    impl->q8_src = out_f;
    impl->q8_m = M;
    impl->q8_k = K;
    return true;
}

bool Context::quantize_q8(const float* x, int M, int K, cudaStream_t stream, bool pdl) {
    if (!available() || M < 1 || M > impl->max_m || K > impl->max_k || (K & 31) != 0) return false;
    if (!aligned_to(x, 16)) return false;
    if (act::launch_quantize<std::int8_t>(x, impl->d_q8_q, impl->d_q8_meta, M, K, stream, pdl) != cudaSuccess) return false;
    impl->q8_valid = true;
    impl->q8_src = x;
    impl->q8_m = M;
    impl->q8_k = K;
    return true;
}

bool Context::supports_decode(int qtype, int M, int N, int K, const void* w_ptr) const noexcept {
    if (!available() || w_ptr == nullptr || N < 1 || K < 256 || (K & 255) != 0) return false;
    if (M != 1 && M != 4 && M != 8) return false;
    if (M > impl->max_m || K > impl->max_k) return false;

    const uint32_t q4_bit    = (M == 1) ? kDecodeQ4K_M1    : (M == 4 ? kDecodeQ4K_M4    : kDecodeQ4K_M8);
    const uint32_t dense_bit = (M == 1) ? kDecodeDense_M1  : (M == 4 ? kDecodeDense_M4  : kDecodeDense_M8);
    const uint32_t iq_bit    = (M == 1) ? kDecodeIQ_M1     : (M == 4 ? kDecodeIQ_M4     : kDecodeIQ_M8);
    if (qtype == 12) {
        return has(q4_bit) && aligned_to(w_ptr, 16);
    }
    if (qtype == 8 || qtype == 14 || qtype == 23 || qtype == 30) {
        if (!has(dense_bit) || !aligned_to(w_ptr, 16)) return false;
        const dense::Fmt f = (qtype == 30) ? dense::Fmt::BF16
                           : (qtype == 8)  ? dense::Fmt::Q8_0
                           : (qtype == 14) ? dense::Fmt::Q6_K
                                           : dense::Fmt::IQ4_XS;
        return dense::row_bytes(f, K) * static_cast<std::size_t>(N) < (static_cast<std::size_t>(1) << 32);
    }
    const int sidx = single_book_idx(qtype);
    if (sidx >= 0) {
        return has(iq_bit) &&
               impl->single_books_ok[sidx] &&
               K <= 16384 &&
               aligned_to(w_ptr, 2);
    }
    return false;
}

bool Context::launch_decode(int qtype, const void* w_ptr, const float* x_f32, float* y_f32,
                            int M, int N, int K, bool reuse_q8, cudaStream_t stream, bool pdl) {
    if (!supports_decode(qtype, M, N, K, w_ptr)) return false;

    // BF16 uses FP32 activations directly (zero activation quantization).
    if (qtype == 30) {
        if (!aligned_to(x_f32, 16) || !aligned_to(y_f32, 4)) return false;
        GroupedGemv<ActF32> g{};
        g.experts.count = 1;
        g.dense = static_cast<const std::uint8_t*>(w_ptr);
        g.x = {x_f32};
        g.y = y_f32;
        g.M = M;
        g.N = N;
        g.K = K;
        g.shared_x = true;
        g.sum = false;
        const dense::Config cfg = dense::default_config<ActF32>(impl->card, dense::Fmt::BF16, M, N, K);
        return dense::launch_as<dense::Fmt::BF16, ActF32>(g, cfg, stream, pdl) == cudaSuccess;
    }

    // Ensure planar ActQ81 is ready for (M, K).
    if (!reuse_q8 || !impl->q8_valid || impl->q8_src != x_f32 || impl->q8_m != M || impl->q8_k != K) {
        if (!quantize_q8(x_f32, M, K, stream, pdl)) return false;
    }

    GroupedGemv<ActQ81> g{};
    g.experts.count = 1;
    g.dense = static_cast<const std::uint8_t*>(w_ptr);
    g.x = {impl->d_q8_q, impl->d_q8_meta};
    g.y = y_f32;
    g.M = M;
    g.N = N;
    g.K = K;
    g.shared_x = true;
    g.sum = false;

    if (qtype == 12) {
        const q4::Config cfg = q4::default_config<ActQ81>(impl->card, q4::Format::Q4_K, M, N, K, 1, pdl);
        return q4::launch_as<q4::Format::Q4_K, ActQ81>(g, cfg, stream, pdl) == cudaSuccess;
    }
    if (qtype == 8 || qtype == 14 || qtype == 23) {
        const dense::Fmt f = (qtype == 8) ? dense::Fmt::Q8_0
                           : (qtype == 14) ? dense::Fmt::Q6_K
                                           : dense::Fmt::IQ4_XS;
        dense::Config cfg = dense::default_config<ActQ81>(impl->card, f, M, N, K);
        if (qtype == 23) dense::set_levels(cfg, strata::nemochonk::iq::g_host_kvalues_iq4nl);
        if (qtype == 8)  return dense::launch_as<dense::Fmt::Q8_0, ActQ81>(g, cfg, stream, pdl) == cudaSuccess;
        if (qtype == 14) return dense::launch_as<dense::Fmt::Q6_K, ActQ81>(g, cfg, stream, pdl) == cudaSuccess;
        return dense::launch_as<dense::Fmt::IQ4_XS, ActQ81>(g, cfg, stream, pdl) == cudaSuccess;
    }
    const int sidx = single_book_idx(qtype);
    if (sidx >= 0) {
        const single::Config cfg = single::default_config(impl->card, impl->single_books[sidx], M, N, K);
        return single::launch(g, cfg, stream, pdl) == cudaSuccess;
    }
    return false;
}

bool Context::supports_prefill(int qtype, int M, int N, int K, const void* w_ptr) const noexcept {
    if (!available() || w_ptr == nullptr || impl->d_progress == nullptr) return false;
    if (M < 64 || M > impl->max_m || N < 8 || (N & 7) != 0 || K < 256 || (K & 255) != 0 || K > impl->max_k) return false;
    if (!aligned_to(w_ptr, 16)) return false;
    if (qgemm::progress_words(M, N, 1) > impl->progress_words_cap) return false;

    if (qtype == 12) return has(kPrefillQ4K);
    const int qidx = qgemm_book_idx(qtype);
    if (qidx >= 0) return has(kPrefillIQ) && impl->qgemm_books_ok[qidx];
    return false;
}

bool Context::launch_prefill(int qtype, const void* w_ptr, const float* x_f32, float* y_f32,
                             int M, int N, int K, bool reuse_q8, cudaStream_t stream, bool pdl) {
    if (!supports_prefill(qtype, M, N, K, w_ptr) || !aligned_to(y_f32, 8)) return false;
    if (!reuse_q8 || !impl->q8_valid || impl->q8_src != x_f32 || impl->q8_m != M || impl->q8_k != K) {
        if (!quantize_q8(x_f32, M, K, stream, pdl)) return false;
    }

    GroupedGemv<ActQ81> g{};
    g.experts.count = 1;
    g.dense = static_cast<const std::uint8_t*>(w_ptr);
    g.x = {impl->d_q8_q, impl->d_q8_meta};
    g.y = y_f32;
    g.M = M;
    g.N = N;
    g.K = K;
    g.shared_x = true;
    g.sum = false;

    if (qtype == 12) {
        qgemm::Config cfg = qgemm::default_config(impl->card, qgemm::Format::kQ4_K, M, N, K, 1);
        cfg.progress = impl->d_progress;
        return qgemm::launch<qgemm::Q4_K>(g, cfg, stream, pdl) == cudaSuccess;
    }
    const int qidx = qgemm_book_idx(qtype);
    if (qidx < 0) return false;
    const qgemm::Format fmt = (qtype == 16) ? qgemm::Format::kIQ2_XXS
                            : (qtype == 22) ? qgemm::Format::kIQ2_S
                            : (qtype == 18) ? qgemm::Format::kIQ3_XXS
                                            : qgemm::Format::kIQ3_S;
    qgemm::Config cfg = qgemm::default_config(impl->card, fmt, M, N, K, 1);
    cfg.book = impl->qgemm_books[qidx];
    cfg.progress = impl->d_progress;
    if (qtype == 16) return qgemm::launch<qgemm::IQ2_XXS>(g, cfg, stream, pdl) == cudaSuccess;
    if (qtype == 22) return qgemm::launch<qgemm::IQ2_S>(g, cfg, stream, pdl) == cudaSuccess;
    if (qtype == 18) return qgemm::launch<qgemm::IQ3_XXS>(g, cfg, stream, pdl) == cudaSuccess;
    return qgemm::launch<qgemm::IQ3_S>(g, cfg, stream, pdl) == cudaSuccess;
}

bool Context::launch_gqa128_fp16(const __half* k_hm, const __half* v_hm,
                                 int cap, int len, int window, const int* d_slot,
                                 int M, int heads, int kv_heads, bool token_major,
                                 const float* q, float scale, float* out,
                                 cudaStream_t stream, bool pdl) {
    if (!available() || k_hm == nullptr || v_hm == nullptr || q == nullptr || out == nullptr) return false;
    kv::Gqa128CacheF16 cache{k_hm, v_hm, cap, len, window, d_slot, nullptr};
    kv::GqaShape sh{M, heads, kv_heads, token_major};
    kv::HalfConfig cfg = kv::default_gqa128_config(impl->card, cache, sh);
    cfg.pdl = pdl ? 2 : 0;

    const int rows = M * heads;
    if (rows > impl->gqa_ws_rows || cfg.splits > impl->gqa_ws_splits) {
        const int new_rows = rows > impl->gqa_ws_rows ? rows : impl->gqa_ws_rows;
        const int new_splits = cfg.splits > impl->gqa_ws_splits ? cfg.splits : impl->gqa_ws_splits;
        if (impl->gqa_ws.o) cudaFree(impl->gqa_ws.o);
        if (impl->gqa_ws.ml) cudaFree(impl->gqa_ws.ml);
        impl->gqa_ws.o = nullptr;
        impl->gqa_ws.ml = nullptr;
        const std::size_t o_bytes = static_cast<std::size_t>(new_rows) * static_cast<std::size_t>(new_splits) * 128u * sizeof(float);
        const std::size_t ml_bytes = static_cast<std::size_t>(new_rows) * static_cast<std::size_t>(new_splits) * sizeof(float2);
        if (cudaMalloc(&impl->gqa_ws.o, o_bytes) != cudaSuccess ||
            cudaMalloc(&impl->gqa_ws.ml, ml_bytes) != cudaSuccess) {
            return false;
        }
        impl->gqa_ws_rows = new_rows;
        impl->gqa_ws_splits = new_splits;
    }
    return kv::launch_gqa128(cache, sh, q, scale, cfg, impl->gqa_ws, out, stream) == cudaSuccess;
}

}  // namespace strata::glimmer::sm120w2
