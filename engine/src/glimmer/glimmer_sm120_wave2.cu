// engine/src/glimmer/glimmer_sm120_wave2.cu
// Compiled ONLY for sm_120a (RTX 5090 / 5080 / 5070 Ti / 5070 / 5060 Ti / RTX PRO 6000 Blackwell).
// Strictly fenced from sm_121 (GB10) and all pre-Blackwell architectures at both compile time and runtime.

#include "glimmer_sm120_wave2.hpp"

#include "nc_iq_tables.hpp"
#include "strata/cuda/sm120/act_quant_sm120.cuh"
#include "strata/cuda/sm120/allreduce_sm120.cuh"
#include "strata/cuda/sm120/dense_sm120.cuh"
#include "strata/cuda/sm120/glue_sm120.cuh"
#include "strata/cuda/sm120/iq_single_sm120.cuh"
#include "strata/cuda/sm120/kv_fp16_q8_sm120.cuh"
#include "strata/cuda/sm120/q4_sm120.cuh"
#include "strata/cuda/sm120/tables/table_adapters_v2.hpp"
#include "strata/cuda/sm120/tma_quant_gemm.cuh"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <unordered_map>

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

inline bool qtype_to_quant_v2(int qtype, QuantV2& out) noexcept {
    switch (qtype) {
        case 8:  out = QuantV2::Q8_0;    return true;
        case 12: out = QuantV2::Q4_K;    return true;
        case 14: out = QuantV2::Q6_K;    return true;
        case 16: out = QuantV2::IQ2_XXS; return true;
        case 17: out = QuantV2::IQ2_XS;  return true;
        case 18: out = QuantV2::IQ3_XXS; return true;
        case 21: out = QuantV2::IQ3_S;   return true;
        case 22: out = QuantV2::IQ2_S;   return true;
        case 23: out = QuantV2::IQ4_XS;  return true;
        case 30: out = QuantV2::BF16;    return true;
        default: return false;
    }
}

inline TuningResultV2 find_tier_tuning(const Card& card, const TuningQueryV2& q) {
    if (card.tier == Tier::BW_BIG) return find_bw_big_tuning_v2(q);
    if (card.tier == Tier::BW_MID) return find_bw_mid_tuning_v2(q);
    return find_bw_small_tuning_v2(q);
}

inline int nearest_prefill_m_bucket(int M) noexcept {
    if (M <= 192) return 128;
    if (M <= 1024) return 512;
    if (M <= 3072) return 2048;
    return 4096;
}

struct TuneKey {
    int kind = 0;   // 0=dense, 1=q4, 2=single, 3=qgemm, 4=gqa128
    int qtype = 0;
    int m = 0;
    int n = 0;
    int k = 0;
    int extra = 0;  // kv_heads for gqa128, pdl bit otherwise
    bool pdl = false;

    bool operator==(const TuneKey& o) const noexcept {
        return kind == o.kind && qtype == o.qtype && m == o.m &&
               n == o.n && k == o.k && extra == o.extra && pdl == o.pdl;
    }
};

struct TuneKeyHash {
    std::size_t operator()(const TuneKey& x) const noexcept {
        std::uint64_t h = 14695981039346656037ull;
        auto mix = [&](std::uint64_t v) {
            h ^= v;
            h *= 1099511628211ull;
        };
        mix(static_cast<std::uint64_t>(x.kind));
        mix(static_cast<std::uint64_t>(x.qtype));
        mix(static_cast<std::uint64_t>(x.m));
        mix(static_cast<std::uint64_t>(x.n));
        mix(static_cast<std::uint64_t>(x.k));
        mix(static_cast<std::uint64_t>(x.extra));
        mix(static_cast<std::uint64_t>(x.pdl ? 1 : 0));
        return static_cast<std::size_t>(h);
    }
};

}  // namespace

struct Context::Impl {
    int dev = 0;
    Card card{};
    uint32_t mask = 0u;
    int max_m = 0;
    int max_k = 0;
    int max_n = 0;
    bool use_v2_tables = true;
    uint64_t v2_hits = 0;
    uint64_t v2_misses = 0;
    uint64_t decode_hits = 0;
    uint64_t glue_hits = 0;
    uint64_t gqa128_hits = 0;

    std::int8_t* d_q8_q = nullptr;
    Q81Meta* d_q8_meta = nullptr;
    std::uint32_t* d_progress = nullptr;
    std::size_t progress_words_cap = 0;
    bool q8_valid = false;
    const float* q8_src = nullptr;
    int q8_m = 0;
    int q8_k = 0;

    // Native D=128 GQA workspace (allocated lazily when launch_gqa128_fp16 is called).
    kv::Workspace gqa_ws{};
    int gqa_ws_rows = 0;
    int gqa_ws_splits = 0;

    // Registered exact IQ codebooks.
    single::Book single_books[5]{};
    bool single_books_ok[5]{};
    qgemm::Book qgemm_books[4]{};
    bool qgemm_books_ok[4]{};

    // O(1) lookup caches for table_adapters_v2.hpp rows (avoids scanning 8K-16K rows per kernel launch!).
    std::unordered_map<TuneKey, dense::Config, TuneKeyHash> dense_cfg_cache;
    std::unordered_map<TuneKey, q4::Config, TuneKeyHash> q4_cfg_cache;
    std::unordered_map<TuneKey, single::Config, TuneKeyHash> single_cfg_cache;
    std::unordered_map<TuneKey, qgemm::Config, TuneKeyHash> qgemm_cfg_cache;
    std::unordered_map<TuneKey, kv::HalfConfig, TuneKeyHash> gqa_cfg_cache;

    ~Impl() { destroy(); }

    void destroy() {
        if (decode_hits + glue_hits + gqa128_hits > 0) {
            std::fprintf(stderr,
                         "[glimmer] sm120_wave2 dispatch summary: dev=%d mask=0x%x decode_hits=%llu glue_hits=%llu gqa128_hits=%llu v2_table_hits=%llu\n",
                         dev, mask,
                         static_cast<unsigned long long>(decode_hits),
                         static_cast<unsigned long long>(glue_hits),
                         static_cast<unsigned long long>(gqa128_hits),
                         static_cast<unsigned long long>(v2_hits));
        }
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

    dense::Config lookup_dense_cfg(int qtype, dense::Fmt f, bool act_f32, int M, int N, int K, bool pdl) {
        const TuneKey key{0, qtype, M, N, K, act_f32 ? 1 : 0, pdl};
        if (auto it = dense_cfg_cache.find(key); it != dense_cfg_cache.end()) return it->second;
        dense::Config std_cfg = act_f32 ? dense::default_config<ActF32>(card, f, M, N, K)
                                        : dense::default_config<ActQ81>(card, f, M, N, K);
        dense::Config cfg = std_cfg;
        QuantV2 qv{};
        if (use_v2_tables && qtype_to_quant_v2(qtype, qv)) {
            const std::string_view var = act_f32 ? std::string_view("act=f32,sum=0,shared_x=1")
                                                 : std::string_view("act=q81,sum=0,shared_x=1");
            const TuningResultV2 hit = find_tier_tuning(
                card, {"dense_gemv", qv, M, N, K, card.sm_count, card.vram_gb, pdl, 1, var,
                       /*allow_early_trigger=*/false, /*wave1_layout=*/false});
            if (hit.found()) {
                cfg = config_or_default(hit, [&](const KernelTuningV2& r) { return to_dense_v2<dense::Config>(r); }, std_cfg);
                ++v2_hits;
            } else {
                ++v2_misses;
            }
        }
        if (qtype == 23) dense::set_levels(cfg, strata::nemochonk::iq::g_host_kvalues_iq4nl);
        dense_cfg_cache.emplace(key, cfg);
        return cfg;
    }

    q4::Config lookup_q4_cfg(int M, int N, int K, bool pdl) {
        const TuneKey key{1, 12, M, N, K, 0, pdl};
        if (auto it = q4_cfg_cache.find(key); it != q4_cfg_cache.end()) return it->second;
        const q4::Config std_cfg = q4::default_config<ActQ81>(card, q4::Format::Q4_K, M, N, K, 1, pdl);
        q4::Config cfg = std_cfg;
        if (use_v2_tables) {
            const TuningResultV2 hit = find_tier_tuning(
                card, {"q4_gemv_sm120", QuantV2::Q4_K, M, N, K, card.sm_count, card.vram_gb, pdl, 1,
                       "act=q81,sum=0,shared_x=1", /*allow_early_trigger=*/false, /*wave1_layout=*/false});
            if (hit.found()) {
                cfg = config_or_default(hit, [&](const KernelTuningV2& r) { return to_q4_v2<q4::Config>(r); }, std_cfg);
                ++v2_hits;
            } else {
                ++v2_misses;
            }
        }
        q4_cfg_cache.emplace(key, cfg);
        return cfg;
    }

    single::Config lookup_single_cfg(int qtype, int sidx, int M, int N, int K, bool pdl) {
        const TuneKey key{2, qtype, M, N, K, 0, pdl};
        if (auto it = single_cfg_cache.find(key); it != single_cfg_cache.end()) return it->second;
        const single::Config std_cfg = single::default_config(card, single_books[sidx], M, N, K);
        single::Config cfg = std_cfg;
        QuantV2 qv{};
        if (use_v2_tables && qtype_to_quant_v2(qtype, qv)) {
            const TuningResultV2 hit = find_tier_tuning(
                card, {"iq_single_sm120", qv, M, N, K, card.sm_count, card.vram_gb, pdl, 1,
                       "act=q81,sum=0,shared_x=1", /*allow_early_trigger=*/false, /*wave1_layout=*/false});
            if (hit.found()) {
                cfg = config_or_default(hit, [&](const KernelTuningV2& r) { return to_iq_single_v2(r, std_cfg); }, std_cfg);
                ++v2_hits;
            } else {
                ++v2_misses;
            }
        }
        single_cfg_cache.emplace(key, cfg);
        return cfg;
    }

    qgemm::Config lookup_qgemm_cfg(int qtype, qgemm::Format fmt, int qidx, int M, int N, int K, bool pdl) {
        const TuneKey key{3, qtype, M, N, K, 0, pdl};
        if (auto it = qgemm_cfg_cache.find(key); it != qgemm_cfg_cache.end()) return it->second;
        qgemm::Config std_cfg = qgemm::default_config(card, fmt, M, N, K, 1);
        if (qidx >= 0) std_cfg.book = qgemm_books[qidx];
        std_cfg.progress = d_progress;
        qgemm::Config cfg = std_cfg;
        QuantV2 qv{};
        if (use_v2_tables && qtype_to_quant_v2(qtype, qv)) {
            TuningResultV2 hit = find_tier_tuning(
                card, {"tma_quant_gemm", qv, M, N, K, card.sm_count, card.vram_gb, pdl, 1, "act=q81",
                       /*allow_early_trigger=*/false, /*wave1_layout=*/false});
            if (!hit.found()) {
                const int mb = nearest_prefill_m_bucket(M);
                if (mb != M) {
                    hit = find_tier_tuning(
                        card, {"tma_quant_gemm", qv, mb, N, K, card.sm_count, card.vram_gb, pdl, 1, "act=q81",
                               /*allow_early_trigger=*/false, /*wave1_layout=*/false});
                }
            }
            if (hit.found()) {
                cfg = config_or_default(hit, [&](const KernelTuningV2& r) { return to_quant_gemm_v2(r, std_cfg); }, std_cfg);
                ++v2_hits;
            } else {
                ++v2_misses;
            }
        }
        qgemm_cfg_cache.emplace(key, cfg);
        return cfg;
    }

    kv::HalfConfig lookup_gqa128_cfg(const kv::Gqa128CacheF16& cache, const kv::GqaShape& sh, bool pdl) {
        // Quantize len to 256-token buckets for O(1) cache hits during autoregressive decode.
        const int len_bucket = (cache.len <= 256) ? cache.len : ((cache.len + 255) & ~255);
        const TuneKey key{4, 0, sh.M, sh.heads, len_bucket, sh.kv_heads, pdl};
        if (auto it = gqa_cfg_cache.find(key); it != gqa_cfg_cache.end()) return it->second;
        kv::HalfConfig std_cfg = kv::default_gqa128_config(card, cache, sh);
        std_cfg.pdl = pdl ? 2 : 0;
        kv::HalfConfig cfg = std_cfg;
        if (use_v2_tables && (sh.kv_heads == 1 || sh.kv_heads == 2)) {
            const std::string_view var = (sh.kv_heads == 1) ? std::string_view("kv_heads=1")
                                                            : std::string_view("kv_heads=2");
            const TuningResultV2 hit = find_tier_tuning(
                card, {"gqa_fp16kv", QuantV2::FP16, sh.M, sh.heads, cache.len, card.sm_count, card.vram_gb,
                       pdl, 1, var, /*allow_early_trigger=*/false, /*wave1_layout=*/false});
            if (hit.found()) {
                cfg = config_or_default(hit, [&](const KernelTuningV2& r) { return to_half_kv_v2<kv::HalfConfig>(r); }, std_cfg);
                cfg.sums = kv::Sums::kF32;  // Preserve full FP32 accumulation precision.
                cfg.pdl = pdl ? (cfg.pdl > 0 ? cfg.pdl : 2) : 0;
                const int max_s = std::max(1, std::min(kv::kMaxSplits, (cache.len + 15) / 16));
                cfg.splits = std::clamp(cfg.splits, 1, max_s);
                ++v2_hits;
            } else {
                ++v2_misses;
            }
        }
        gqa_cfg_cache.emplace(key, cfg);
        return cfg;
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
    // Strict per-architecture separation: sm_120 (BW_BIG/BW_SMALL) != sm_121 (DGX Spark GB10).
    const bool is_sm120 = (prop.major == 12 && prop.minor == 0);
    const bool is_sm121 = (prop.major == 12 && prop.minor == 1);
    if (!is_sm120 && !is_sm121) return false;

    if (is_sm121) {
        // GB10 uses its own dedicated mask (strictly decoupled from sm_120 discrete cards).
        feature_mask = 0u;
        if (const char* env = std::getenv("STRATA_GLIMMER_GB10_W2_MASK"); env != nullptr && env[0] != '\0') {
            feature_mask = static_cast<uint32_t>(std::strtoul(env, nullptr, 0));
        }
    } else if (const char* env = std::getenv("STRATA_GLIMMER_SM120_MASK"); env != nullptr && env[0] != '\0') {
        feature_mask = static_cast<uint32_t>(std::strtoul(env, nullptr, 0));
    }
    if (const char* hm_env = std::getenv("STRATA_GLIMMER_KV_HEADMAJOR");
        hm_env != nullptr && std::atoi(hm_env) != 0) {
        feature_mask |= kGqa128Fp16;
    }
    if (feature_mask == 0u) return false;

    if (cudaSetDevice(device) != cudaSuccess) return false;
    auto* st = new Impl();
    st->dev = device;
    st->card = classify_card(prop.multiProcessorCount, prop.totalGlobalMem, prop.l2CacheSize,
                             prop.integrated != 0, prop.minor);
    st->mask = feature_mask;
    st->max_m = max_m;
    st->max_k = max_k;
    st->max_n = max_n;
    if (const char* tenv = std::getenv("STRATA_GLIMMER_SM120_V2_TABLES"); tenv != nullptr && tenv[0] != '\0') {
        st->use_v2_tables = (std::atoi(tenv) != 0);
    }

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
    const char* tier_str = is_sm121 ? "GB10_UMA"
                         : (st->card.tier == Tier::BW_BIG) ? "BW_BIG"
                         : (st->card.tier == Tier::BW_MID) ? "BW_MID" : "BW_SMALL";
    std::fprintf(stderr,
                 "[glimmer] sm120_wave2 ready: dev=%d sms=%d tier=%s v2_tables=%d mask=0x%x q8_mib=%.1f\n",
                 device, st->card.sm_count, tier_str, st->use_v2_tables ? 1 : 0, feature_mask,
                 static_cast<double>(q_bytes + meta_count * sizeof(Q81Meta)) / (1024.0 * 1024.0));
    std::fprintf(stderr,
                 "[glimmer] ACTIVE_FEATURES arch=sm_%d%d tier=%s mask=0x%x q4k_m4=%d dense_m4=%d pdl_glue=%d gqa128_fp16=%d\n",
                 prop.major, prop.minor, tier_str, feature_mask,
                 (feature_mask & kDecodeQ4K_M4) ? 1 : 0,
                 (feature_mask & kDecodeDense_M4) ? 1 : 0,
                 (feature_mask & kPdlGlue) ? 1 : 0,
                 (feature_mask & kGqa128Fp16) ? 1 : 0);
    return true;
}

bool Context::available() const noexcept { return impl != nullptr; }
uint32_t Context::mask() const noexcept { return impl ? impl->mask : 0u; }
bool Context::q8_valid() const noexcept { return impl && impl->q8_valid; }
uint64_t Context::v2_table_hits() const noexcept { return impl ? impl->v2_hits : 0u; }
uint64_t Context::v2_table_misses() const noexcept { return impl ? impl->v2_misses : 0u; }
uint64_t Context::dispatch_decode_hits() const noexcept { return impl ? impl->decode_hits : 0u; }
uint64_t Context::dispatch_glue_hits() const noexcept { return impl ? impl->glue_hits : 0u; }
uint64_t Context::dispatch_gqa128_hits() const noexcept { return impl ? impl->gqa128_hits : 0u; }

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
    ++impl->glue_hits;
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
    ++impl->glue_hits;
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
        const dense::Config cfg = impl->lookup_dense_cfg(30, dense::Fmt::BF16, /*act_f32=*/true, M, N, K, pdl);
        if (dense::launch_as<dense::Fmt::BF16, ActF32>(g, cfg, stream, pdl) != cudaSuccess) return false;
        ++impl->decode_hits;
        return true;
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
        const q4::Config cfg = impl->lookup_q4_cfg(M, N, K, pdl);
        if (q4::launch_as<q4::Format::Q4_K, ActQ81>(g, cfg, stream, pdl) != cudaSuccess) return false;
        ++impl->decode_hits;
        return true;
    }
    if (qtype == 8 || qtype == 14 || qtype == 23) {
        const dense::Fmt f = (qtype == 8) ? dense::Fmt::Q8_0
                           : (qtype == 14) ? dense::Fmt::Q6_K
                                           : dense::Fmt::IQ4_XS;
        const dense::Config cfg = impl->lookup_dense_cfg(qtype, f, /*act_f32=*/false, M, N, K, pdl);
        const cudaError_t e = (qtype == 8)  ? dense::launch_as<dense::Fmt::Q8_0, ActQ81>(g, cfg, stream, pdl)
                            : (qtype == 14) ? dense::launch_as<dense::Fmt::Q6_K, ActQ81>(g, cfg, stream, pdl)
                                            : dense::launch_as<dense::Fmt::IQ4_XS, ActQ81>(g, cfg, stream, pdl);
        if (e != cudaSuccess) return false;
        ++impl->decode_hits;
        return true;
    }
    const int sidx = single_book_idx(qtype);
    if (sidx >= 0) {
        const single::Config cfg = impl->lookup_single_cfg(qtype, sidx, M, N, K, pdl);
        if (single::launch(g, cfg, stream, pdl) != cudaSuccess) return false;
        ++impl->decode_hits;
        return true;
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
        const qgemm::Config cfg = impl->lookup_qgemm_cfg(12, qgemm::Format::kQ4_K, -1, M, N, K, pdl);
        return qgemm::launch<qgemm::Q4_K>(g, cfg, stream, pdl) == cudaSuccess;
    }
    const int qidx = qgemm_book_idx(qtype);
    if (qidx < 0) return false;
    const qgemm::Format fmt = (qtype == 16) ? qgemm::Format::kIQ2_XXS
                            : (qtype == 22) ? qgemm::Format::kIQ2_S
                            : (qtype == 18) ? qgemm::Format::kIQ3_XXS
                                            : qgemm::Format::kIQ3_S;
    const qgemm::Config cfg = impl->lookup_qgemm_cfg(qtype, fmt, qidx, M, N, K, pdl);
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
    if (!has(kGqa128Fp16) || k_hm == nullptr || v_hm == nullptr || q == nullptr || out == nullptr) return false;
    if (M < 1 || len < M || cap < len || heads < 1 || kv_heads < 1 || (heads % kv_heads) != 0) return false;
    kv::Gqa128CacheF16 cache{k_hm, v_hm, cap, len, window, d_slot, nullptr};
    kv::GqaShape sh{M, heads, kv_heads, token_major};
    kv::HalfConfig cfg = impl->lookup_gqa128_cfg(cache, sh, pdl);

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
    if (kv::launch_gqa128(cache, sh, q, scale, cfg, impl->gqa_ws, out, stream) != cudaSuccess) return false;
    ++impl->gqa128_hits;
    return true;
}

// ============================================================================
// Task 20: Dual-Blackwell Fused AllReduce (`allreduce_sm120.cuh`)
// ============================================================================
struct TpAllReduceChannel::Impl {
    tp::Channel ch{};
    tp::SyncConfig cfg{};
    std::int8_t* d_q[2] = {nullptr, nullptr};
    Q81Meta* d_meta[2] = {nullptr, nullptr};
    bool created = false;
    const char* tname = "pinned";

    ~Impl() { destroy(); }

    void destroy() {
        for (int r = 0; r < 2; ++r) {
            if (d_q[r] || d_meta[r]) {
                const tp::DeviceScope on(ch.device[r]);
                if (d_q[r]) { cudaFree(d_q[r]); d_q[r] = nullptr; }
                if (d_meta[r]) { cudaFree(d_meta[r]); d_meta[r] = nullptr; }
            }
        }
        if (created) {
            (void)tp::destroy_channel(&ch);
            created = false;
        }
    }
};

TpAllReduceChannel::~TpAllReduceChannel() { release(); }

void TpAllReduceChannel::release() {
    delete impl;
    impl = nullptr;
}

bool TpAllReduceChannel::available() const noexcept { return impl != nullptr && impl->created; }
const char* TpAllReduceChannel::transport_name() const noexcept { return impl ? impl->tname : "none"; }

bool TpAllReduceChannel::init(int dev0, int dev1, int max_rows) {
    release();
    if (max_rows < 2) max_rows = 2;
    if (const char* env = std::getenv("STRATA_GLIMMER_TP_ALLREDUCE"); env != nullptr && std::atoi(env) == 0) {
        return false;
    }
    cudaDeviceProp p0{}, p1{};
    if (cudaGetDeviceProperties(&p0, dev0) != cudaSuccess ||
        cudaGetDeviceProperties(&p1, dev1) != cudaSuccess) {
        return false;
    }
    if (p0.major != 12 || p0.minor != 0 || p1.major != 12 || p1.minor != 0) {
        return false;
    }

    bool peer_ok = false;
    (void)tp::query_peer_access(dev0, dev1, &peer_ok);
    tp::Transport tr = peer_ok ? tp::Transport::kPeer : tp::Transport::kPinned;
    const char* tname = peer_ok ? "peer" : "pinned";
    if (const char* tenv = std::getenv("STRATA_GLIMMER_TP_TRANSPORT"); tenv != nullptr && tenv[0] != '\0') {
        if (std::strcmp(tenv, "pinned") == 0) {
            tr = tp::Transport::kPinned;
            tname = "pinned";
        } else if (std::strcmp(tenv, "pinned_wc") == 0) {
            tr = tp::Transport::kPinnedWC;
            tname = "pinned_wc";
        } else if (std::strcmp(tenv, "peer") == 0 && peer_ok) {
            tr = tp::Transport::kPeer;
            tname = "peer";
        }
    }

    auto* st = new Impl();
    cudaError_t e = tp::create_channel(&st->ch, dev0, dev1, tr, max_rows);
    if (e != cudaSuccess && tr != tp::Transport::kPinned) {
        tr = tp::Transport::kPinned;
        tname = "pinned";
        e = tp::create_channel(&st->ch, dev0, dev1, tr, max_rows);
    }
    if (e != cudaSuccess) {
        delete st;
        return false;
    }
    st->created = true;
    st->tname = tname;
    st->cfg = tp::default_config(st->ch);
    if (const char* penv = std::getenv("STRATA_GLIMMER_TP_PROTO"); penv != nullptr && penv[0] != '\0') {
        if (std::strcmp(penv, "packet") == 0 && !tp::uses_peer(tr)) st->cfg.proto = tp::Proto::kPacket;
        else if (std::strcmp(penv, "flag") == 0) st->cfg.proto = tp::Proto::kFlag;
        else if (std::strcmp(penv, "dense") == 0) st->cfg.proto = tp::Proto::kDense;
    }

    const std::size_t q_bytes = static_cast<std::size_t>(max_rows) * static_cast<std::size_t>(tp::kMaxD);
    const std::size_t meta_bytes = static_cast<std::size_t>(max_rows) * static_cast<std::size_t>(tp::kMaxD / 32) * sizeof(Q81Meta);
    for (int r = 0; r < 2; ++r) {
        const tp::DeviceScope on(st->ch.device[r]);
        if (on.error() != cudaSuccess ||
            cudaMalloc(&st->d_q[r], q_bytes) != cudaSuccess ||
            cudaMalloc(&st->d_meta[r], meta_bytes) != cudaSuccess) {
            delete st;
            return false;
        }
    }
    impl = st;
    std::fprintf(stderr,
                 "[glimmer] sm120_tp_allreduce ready: dev0=%d dev1=%d transport=%s proto=%d max_rows=%d\n",
                 dev0, dev1, tname, static_cast<int>(st->cfg.proto), max_rows);
    return true;
}

bool TpAllReduceChannel::allreduce_f32(int rank, float* x, int M, int D, cudaStream_t stream, bool pdl) {
    if (!available() || (rank != 0 && rank != 1) || x == nullptr || M < 1 || D < 32) return false;
    int eff_d = D;
    int eff_m = M;
    // Muse-Glimmer D = 6656 exceeds tp::kMaxD (6144): split cleanly into [2*M, 3328] in ONE launch!
    if (eff_d > tp::kMaxD) {
        if ((eff_d & 1) != 0) return false;
        eff_d >>= 1;
        eff_m <<= 1;
    }
    if (eff_d > tp::kMaxD || (eff_d & 31) != 0) return false;

    const int step = impl->ch.max_rows;
    for (int m0 = 0; m0 < eff_m; m0 += step) {
        const int cm = std::min(step, eff_m - m0);
        float* ptr = x + static_cast<std::size_t>(m0) * static_cast<std::size_t>(eff_d);
        tp::SyncJob job{};
        job.part = ptr;
        job.elem = tp::Elem::kF32;
        job.residual = nullptr;
        job.gamma = nullptr;
        job.hidden = ptr;
        job.q = impl->d_q[rank];
        job.meta = impl->d_meta[rank];
        job.eps = 1e-5f;
        job.M = cm;
        job.D = eff_d;
        if (tp::launch_allreduce(impl->ch, rank, job, impl->cfg, stream, pdl && m0 == 0) != cudaSuccess) {
            return false;
        }
    }
    return true;
}

bool TpAllReduceChannel::allreduce_f32_pair(float* x0, float* x1, int M, int D, cudaStream_t s0, cudaStream_t s1, bool pdl) {
    if (!available() || x0 == nullptr || x1 == nullptr || M < 1 || D < 32) return false;
    int eff_d = D;
    int eff_m = M;
    if (eff_d > tp::kMaxD) {
        if ((eff_d & 1) != 0) return false;
        eff_d >>= 1;
        eff_m <<= 1;
    }
    if (eff_d > tp::kMaxD || (eff_d & 31) != 0) return false;

    const int step = impl->ch.max_rows;
    for (int m0 = 0; m0 < eff_m; m0 += step) {
        const int cm = std::min(step, eff_m - m0);
        const std::size_t off = static_cast<std::size_t>(m0) * static_cast<std::size_t>(eff_d);
        tp::SyncJob j0{};
        j0.part = x0 + off;
        j0.elem = tp::Elem::kF32;
        j0.residual = nullptr;
        j0.gamma = nullptr;
        j0.hidden = x0 + off;
        j0.q = impl->d_q[0];
        j0.meta = impl->d_meta[0];
        j0.eps = 1e-5f;
        j0.M = cm;
        j0.D = eff_d;
        tp::SyncJob j1 = j0;
        j1.part = x1 + off;
        j1.hidden = x1 + off;
        j1.q = impl->d_q[1];
        j1.meta = impl->d_meta[1];
        const bool p = pdl && (m0 == 0);
        if (tp::launch_allreduce(impl->ch, 0, j0, impl->cfg, s0, p) != cudaSuccess) return false;
        if (tp::launch_allreduce(impl->ch, 1, j1, impl->cfg, s1, p) != cudaSuccess) return false;
    }
    return true;
}

bool TpAllReduceChannel::check_ok(int* bad_rank, uint32_t* bad_code) const noexcept {
    if (!available()) return true;
    tp::Status st{};
    int br = -1;
    const tp::StatusCode code = tp::read_status(impl->ch, &st, &br);
    if (bad_rank) *bad_rank = br;
    if (bad_code) *bad_code = static_cast<uint32_t>(code);
    return code == tp::kOk;
}

bool TpAllReduceChannel::reset() {
    if (!available()) return false;
    return tp::reset_channel(impl->ch) == cudaSuccess;
}

}  // namespace strata::glimmer::sm120w2
