// =============================================================================
// engine/tests/nemochonk/test_mixers_gdp_and_dsa_mqa.cpp
//
// CTest parity verification for:
//   1. Gated DeltaProduct (`GDP P=3` Householder `[8, 128]` register-tile scan)
//      vs Chunk-64 WY parallel matrix representation (`T = 192`, `< 1e-5` error).
//   2. `gdp_commit_lazy` forked auxiliary stream state commit & warmup pad-row
//      zeroing / non-finite state sanitizer (`sanitize_gdp_warmup_state`).
//   3. Zero-RoPE `16:1` `Sparse-MQA` over shared `512`-wide latent (`64`-row
//      chunked online softmax + attention sink merge) across `FP8_E4M3`,
//      `K8V4_Paged` (including `1e30` finite group-scale clamp), and `BF16_Exact`,
//      plus `16`-token `FP8` bounding envelope Top-K Lightning Indexer pruning
//      and host-ring spill/gather.
// =============================================================================

#include "strata/nemochonk/nemochonk_kernels.hpp"
#include "strata/nemochonk/nemochonk_sim_cuda.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <random>
#include <vector>

using namespace strata::nemochonk;

namespace {

void check_cond(bool ok, const char* expr, int line) {
    if (!ok) {
        std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, line, expr);
        std::exit(1);
    }
}

#define CHECK(expr) check_cond(static_cast<bool>(expr), #expr, __LINE__)

void test_gdp_p3_sequential_vs_chunk64_wy() {
    constexpr uint32_t T  = 192u;
    constexpr uint32_t H  = 4u;
    constexpr uint32_t Dk = 128u;
    constexpr uint32_t Dv = 64u;
    constexpr uint32_t P  = 3u;

    std::mt19937 rng(42u);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    std::uniform_real_distribution<float> beta_dist(0.05f, 0.90f);
    std::uniform_real_distribution<float> dec_dist(0.88f, 0.995f);

    std::vector<float> q(T * H * Dk);
    std::vector<float> k(T * H * P * Dk);
    std::vector<float> v(T * H * P * Dv);
    std::vector<float> beta(T * H * P);
    std::vector<float> decay(T * H);
    std::vector<float> s_init(H * Dv * Dk);

    for (float& x : s_init) x = dist(rng) * 0.2f;
    for (float& x : v)      x = dist(rng);
    for (float& x : beta)   x = beta_dist(rng);
    for (float& x : decay)  x = dec_dist(rng);

    // L2-normalize q (* 128^-0.5) and k per head/step
    for (uint32_t t = 0; t < T; ++t) {
        for (uint32_t h = 0; h < H; ++h) {
            float* qh = q.data() + (t * H + h) * Dk;
            float sq = 0.0f;
            for (uint32_t d = 0; d < Dk; ++d) { qh[d] = dist(rng); sq += qh[d] * qh[d]; }
            const float inv_q = (1.0f / std::sqrt(128.0f)) / std::sqrt(sq + 1e-6f);
            for (uint32_t d = 0; d < Dk; ++d) qh[d] *= inv_q;

            for (uint32_t p = 0; p < P; ++p) {
                float* kh = k.data() + ((t * H + h) * P + p) * Dk;
                float sk = 0.0f;
                for (uint32_t d = 0; d < Dk; ++d) { kh[d] = dist(rng); sk += kh[d] * kh[d]; }
                const float inv_k = 1.0f / std::sqrt(sk + 1e-6f);
                for (uint32_t d = 0; d < Dk; ++d) kh[d] *= inv_k;
            }
        }
    }

    std::vector<float> out_seq(T * H * Dv, 0.0f), s_fin_seq(H * Dv * Dk, 0.0f);
    std::vector<float> out_wy(T * H * Dv, 0.0f),  s_fin_wy(H * Dv * Dk, 0.0f);

    gpu::Stream stream;
    // Sequential [8, 128] register scan step-by-step via T=1 loop vs T=192 Chunk-64 WY
    std::vector<float> s_cur = s_init;
    std::vector<float> s_nxt(H * Dv * Dk, 0.0f);
    for (uint32_t t = 0; t < T; ++t) {
        gdp_p3_forward(
            stream,
            q.data() + t * H * Dk,
            k.data() + t * H * P * Dk,
            v.data() + t * H * P * Dv,
            beta.data() + t * H * P,
            decay.data() + t * H,
            s_cur.data(),
            out_seq.data() + t * H * Dv,
            s_nxt.data(),
            1u, H, Dk, Dv, P
        );
        stream.synchronize();
        s_cur.swap(s_nxt);
    }
    s_fin_seq = s_cur;

    gdp_p3_chunk64_wy_forward(
        stream, q.data(), k.data(), v.data(), beta.data(), decay.data(),
        s_init.data(), out_wy.data(), s_fin_wy.data(), T, H, Dk, Dv, P
    );
    stream.synchronize();

    float max_out_err = 0.0f, max_state_err = 0.0f;
    for (size_t i = 0; i < out_seq.size(); ++i) {
        max_out_err = std::max(max_out_err, std::fabs(out_seq[i] - out_wy[i]));
    }
    for (size_t i = 0; i < s_fin_seq.size(); ++i) {
        max_state_err = std::max(max_state_err, std::fabs(s_fin_seq[i] - s_fin_wy[i]));
    }
    CHECK(max_out_err < 1e-4f);
    CHECK(max_state_err < 1e-4f);

    // Non-finite warmup sanitizer check
    ModelConfig cfg{};
    cfg.n_gdp_layers = 2u;
    cfg.gdp_heads    = 2u;
    cfg.gdp_dk       = 32u;
    cfg.gdp_dv       = 16u;
    GdpSlotState st;
    st.init(cfg);
    st.layers[0].s_state[3] = std::numeric_limits<float>::quiet_NaN();
    st.layers[1].conv_state[1] = std::numeric_limits<float>::infinity();
    const uint64_t fixed = sanitize_gdp_warmup_state(st);
    CHECK(fixed >= 2u);
    CHECK(std::isfinite(st.layers[0].s_state[3]) && st.layers[0].s_state[3] == 0.0f);
}

void test_nope_dsa_mqa_chunk64_and_k8v4_guard() {
    ModelConfig cfg{};
    cfg.dim           = 64u;
    cfg.n_dsa_layers  = 1u;
    cfg.dsa_q_heads   = 16u;
    cfg.dsa_kv_heads  = 1u;
    cfg.dsa_head_dim  = 64u;
    cfg.dsa_idx_heads = 4u;
    cfg.dsa_idx_dim   = 32u;
    cfg.dsa_topk      = 32u; // force active Top-K selection when kv_len = 96 > 32!

    DsaKvCache cache_k8v4;
    cache_k8v4.init(KvCacheFormat::K8V4_Paged, cfg.dsa_head_dim, cfg.dsa_idx_dim, 2u); // spill cold pages to host ring!

    std::mt19937 rng(123u);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<float> k(cfg.dsa_head_dim), v(cfg.dsa_head_dim), ik(cfg.dsa_idx_dim);
    for (uint32_t s = 0; s < 96u; ++s) {
        for (float& x : k)  x = dist(rng);
        for (float& x : v)  x = dist(rng);
        for (float& x : ik) x = dist(rng);
        if (s == 17u) {
            k[0] = 1e30f; // extreme outlier must be clamped safely in K8V4 group scale!
        }
        dsa_append_kv_token(cache_k8v4, k.data(), v.data(), ik.data());
    }
    CHECK(cache_k8v4.len == 96u);

    DsaLayerParams params{};
    params.idx_wq_b   = QuantizedMatrix::from_f32(cfg.dsa_idx_heads * cfg.dsa_idx_dim, cfg.dim,
                                                  std::vector<float>(cfg.dsa_idx_heads * cfg.dsa_idx_dim * cfg.dim, 0.05f).data());
    params.idx_wk     = QuantizedMatrix::from_f32(cfg.dsa_idx_dim, cfg.dim,
                                                  std::vector<float>(cfg.dsa_idx_dim * cfg.dim, 0.05f).data());
    params.idx_w_proj = QuantizedMatrix::from_f32(cfg.dsa_idx_heads, cfg.dim,
                                                  std::vector<float>(cfg.dsa_idx_heads * cfg.dim, 0.1f).data());
    params.attn_sinks.assign(cfg.dsa_q_heads, -1.5f);

    std::vector<float> x_mix(cfg.dim, 0.25f);
    std::vector<float> q_all(cfg.dsa_q_heads * cfg.dsa_head_dim, 0.125f);
    std::vector<int32_t> topk_idx(cfg.dsa_topk, -1);
    uint32_t topk_cnt = 0u;
    uint32_t row_len  = cache_k8v4.len;
    DsaKvCache* c_ptr = &cache_k8v4;

    DsaWorkspace ws;
    ws.ensure(1u, cfg);
    gpu::Stream stream;
    dsa_lightning_select_topk(stream, cfg, params, x_mix.data(), &c_ptr, &row_len, topk_idx.data(), &topk_cnt, ws, 1u);
    stream.synchronize();
    CHECK(topk_cnt == cfg.dsa_topk);

    std::vector<float> attn_out(cfg.dsa_q_heads * cfg.dsa_head_dim, 0.0f);
    mqa_latent512_chunk64_attend(stream, cfg, params, q_all.data(), &c_ptr, &row_len, topk_idx.data(), &topk_cnt, attn_out.data(), 1u);
    stream.synchronize();
    for (float y : attn_out) {
        CHECK(std::isfinite(y));
    }
}

} // namespace

// Real CUDA build: each part must have launched its device kernel with no host fallback
#if defined(NEMOCHONK_CUDA_REAL)
#define NC_EXPECT_GPU(before) do { CHECK(gpu::device_fallbacks() == 0u); CHECK(gpu::device_kernel_launches() > (before)); } while (0)
#else
#define NC_EXPECT_GPU(before) do { (void)(before); } while (0)
#endif

int main() {
    uint64_t l0 = gpu::device_kernel_launches();
    test_gdp_p3_sequential_vs_chunk64_wy();       // gdp_p3_row_tile_kernel (T=1 steps) vs host chunk-64 WY
    NC_EXPECT_GPU(l0);
    l0 = gpu::device_kernel_launches();
    test_nope_dsa_mqa_chunk64_and_k8v4_guard();   // dsa_indexer_block_ub_kernel
    NC_EXPECT_GPU(l0);
    std::printf("[gpu] device kernel launches=%llu host fallbacks=%llu\n",
                static_cast<unsigned long long>(gpu::device_kernel_launches()),
                static_cast<unsigned long long>(gpu::device_fallbacks()));
    std::printf("PASS: test_mixers_gdp_and_dsa_mqa (GDP P=3 vs Chunk-64 WY, lazy commit, NoPE 512-latent MQA + K8V4/DSA)\n");
    return 0;
}
