#include "../../src/q4lite/q4_attn.hpp"
#include "../../src/q4lite/q4_sgf.hpp"

#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

using namespace strata::q4lite;

#define CK(x) do { \
    cudaError_t e_ = (x); \
    if (e_ != cudaSuccess) { \
        std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); \
        return 2; \
    } \
} while (0)

#define ASSERT_TRUE(cond, msg, ...) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "FAIL [%s:%d]: " msg "\n", __FILE__, __LINE__, ##__VA_ARGS__); \
        return 1; \
    } \
} while (0)

int main() {
    SgfConfig dflt;
    ASSERT_TRUE(!dflt.enabled, "SgfConfig must default to disabled");
    ASSERT_TRUE(dflt.gist_buf_cap() <= 1024, "default gist_buf_cap=%d exceeds 1024", dflt.gist_buf_cap());

    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev <= 0) {
        std::printf("q4_sgf_test: no GPU available, CPU default-off checks passed\n");
        return 0;
    }

    cudaStream_t stream = nullptr;
    CK(cudaStreamCreate(&stream));

    AttnShape shape;
    std::string err;
    ASSERT_TRUE(attn_global_init(shape, 32768, err), "attn_global_init: %s", err.c_str());

    std::mt19937 rng(42);
    std::normal_distribution<float> nd(0.0f, 0.35f);

    std::vector<float> h_qg(shape.hd), h_kg(shape.hd), h_ixqg(shape.ixd, 1.0f), h_ixkg(shape.ixd, 1.0f);
    for (int i = 0; i < shape.hd; ++i) {
        h_qg[i] = 1.0f + 0.1f * nd(rng);
        h_kg[i] = 1.0f + 0.1f * nd(rng);
    }
    float *d_qg = nullptr, *d_kg = nullptr, *d_ixqg = nullptr, *d_ixkg = nullptr;
    CK(cudaMalloc(&d_qg, shape.hd * 4));
    CK(cudaMalloc(&d_kg, shape.hd * 4));
    CK(cudaMalloc(&d_ixqg, shape.ixd * 4));
    CK(cudaMalloc(&d_ixkg, shape.ixd * 4));
    CK(cudaMemcpy(d_qg, h_qg.data(), shape.hd * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_kg, h_kg.data(), shape.hd * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_ixqg, h_ixqg.data(), shape.ixd * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_ixkg, h_ixkg.data(), shape.ixd * 4, cudaMemcpyHostToDevice));
    AttnWeights w{d_qg, d_kg, d_ixqg, d_ixkg};

    {
        const int T = 160;
        const int max_ctx = 1024;
        std::vector<float> h_q((size_t)T * shape.nh * 2 * shape.hd);
        std::vector<float> h_k((size_t)T * shape.nkv * shape.hd);
        std::vector<float> h_v((size_t)T * shape.nkv * shape.hd);
        std::vector<float> h_ix((size_t)T * shape.ix_width(), 0.0f);
        for (auto& x : h_q) x = nd(rng);
        for (auto& x : h_k) x = nd(rng);
        for (auto& x : h_v) x = nd(rng);

        float *d_q = nullptr, *d_k = nullptr, *d_v = nullptr, *d_ix = nullptr;
        float *d_out_ref = nullptr, *d_out_sgf = nullptr;
        CK(cudaMalloc(&d_q, h_q.size() * 4));
        CK(cudaMalloc(&d_k, h_k.size() * 4));
        CK(cudaMalloc(&d_v, h_v.size() * 4));
        CK(cudaMalloc(&d_ix, h_ix.size() * 4));
        CK(cudaMalloc(&d_out_ref, (size_t)T * shape.nh * shape.hd * 4));
        CK(cudaMalloc(&d_out_sgf, (size_t)T * shape.nh * shape.hd * 4));
        CK(cudaMemcpy(d_q, h_q.data(), h_q.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_k, h_k.data(), h_k.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_v, h_v.data(), h_v.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_ix, h_ix.data(), h_ix.size() * 4, cudaMemcpyHostToDevice));

        void *st_mem = nullptr, *sc_mem = nullptr;
        CK(cudaMalloc(&st_mem, attn_state_bytes(shape, max_ctx)));
        CK(cudaMalloc(&sc_mem, attn_scratch_bytes(shape, T, max_ctx)));
        AttnState ref_st;
        AttnScratch ref_sc;
        ASSERT_TRUE(attn_state_assign(shape, max_ctx, st_mem, ref_st), "attn_state_assign");
        ASSERT_TRUE(attn_scratch_assign(shape, T, max_ctx, sc_mem, ref_sc), "attn_scratch_assign");
        attn_state_reset(shape, ref_st, stream);

        SgfConfig cfg;
        cfg.enabled = true;
        cfg.anchor_cap = 64;
        cfg.gist_cap = 768;
        cfg.recall_cap = 256;
        cfg.bridge_cap = 64;
        cfg.window_cap = 384;
        cfg.frame_span = 1536;

        SgfLayerState sgf_st;
        ASSERT_TRUE(sgf_layer_init(sgf_st, shape, cfg, 1.0e7, stream, err), "sgf_layer_init: %s", err.c_str());

        const int chunks[] = {50, 45, 64, 1};
        int pos = 0;
        for (int n : chunks) {
            ASSERT_TRUE(attn_run(shape, w, ref_st, ref_sc,
                                 d_q + (size_t)pos * shape.nh * 2 * shape.hd,
                                 d_k + (size_t)pos * shape.nkv * shape.hd,
                                 d_v + (size_t)pos * shape.nkv * shape.hd,
                                 d_ix + (size_t)pos * shape.ix_width(),
                                 n, pos, d_out_ref + (size_t)pos * shape.nh * shape.hd, stream, err),
                        "attn_run: %s", err.c_str());
            ASSERT_TRUE(sgf_attn_run(sgf_st, w,
                                     d_q + (size_t)pos * shape.nh * 2 * shape.hd,
                                     d_k + (size_t)pos * shape.nkv * shape.hd,
                                     d_v + (size_t)pos * shape.nkv * shape.hd,
                                     n, nullptr, d_out_sgf + (size_t)pos * shape.nh * shape.hd, stream, err),
                        "sgf_attn_run: %s", err.c_str());
            pos += n;
        }
        CK(cudaStreamSynchronize(stream));

        std::vector<float> h_ref((size_t)T * shape.nh * shape.hd);
        std::vector<float> h_sgf((size_t)T * shape.nh * shape.hd);
        CK(cudaMemcpy(h_ref.data(), d_out_ref, h_ref.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(h_sgf.data(), d_out_sgf, h_sgf.size() * 4, cudaMemcpyDeviceToHost));

        float max_diff = 0.0f;
        int worst_idx = 0;
        for (size_t i = 0; i < h_ref.size(); ++i) {
            float d = std::fabs(h_ref[i] - h_sgf[i]);
            if (d > max_diff) { max_diff = d; worst_idx = (int)i; }
        }
        std::printf("[TEST 1] Lossless parity below budget (T=%d across 4 chunks): max_abs_diff = %.6g (at idx %d: ref=%.6f sgf=%.6f)\n",
                    T, max_diff, worst_idx, h_ref[worst_idx], h_sgf[worst_idx]);
        ASSERT_TRUE(max_diff < 2.0e-3f, "Parity diff too large: %g", max_diff);

        sgf_layer_free(sgf_st);
        CK(cudaFree(st_mem)); CK(cudaFree(sc_mem));
        CK(cudaFree(d_q)); CK(cudaFree(d_k)); CK(cudaFree(d_v)); CK(cudaFree(d_ix));
        CK(cudaFree(d_out_ref)); CK(cudaFree(d_out_sgf));
    }

    {
        SgfConfig cfg;
        cfg.enabled = true;
        cfg.anchor_cap = 64;
        cfg.gist_cap = 768;
        cfg.recall_cap = 256;
        cfg.bridge_cap = 64;
        cfg.window_cap = 384;
        cfg.frame_span = 1536;

        SgfLayerState st_prefill, st_decode;
        ASSERT_TRUE(sgf_layer_init(st_prefill, shape, cfg, 1.0e7, stream, err), "init prefill: %s", err.c_str());
        ASSERT_TRUE(sgf_layer_init(st_decode, shape, cfg, 1.0e7, stream, err), "init decode: %s", err.c_str());

        const int pre_T = 2048;
        const int dec_T = 16;
        const int tot_T = pre_T + dec_T;
        std::vector<float> h_q((size_t)tot_T * shape.nh * 2 * shape.hd);
        std::vector<float> h_k((size_t)tot_T * shape.nkv * shape.hd);
        std::vector<float> h_v((size_t)tot_T * shape.nkv * shape.hd);
        for (auto& x : h_q) x = nd(rng);
        for (auto& x : h_k) x = nd(rng);
        for (auto& x : h_v) x = nd(rng);

        float *d_q = nullptr, *d_k = nullptr, *d_v = nullptr, *d_out_p = nullptr, *d_out_d = nullptr;
        CK(cudaMalloc(&d_q, h_q.size() * 4));
        CK(cudaMalloc(&d_k, h_k.size() * 4));
        CK(cudaMalloc(&d_v, h_v.size() * 4));
        CK(cudaMalloc(&d_out_p, (size_t)tot_T * shape.nh * shape.hd * 4));
        CK(cudaMalloc(&d_out_d, (size_t)tot_T * shape.nh * shape.hd * 4));
        CK(cudaMemcpy(d_q, h_q.data(), h_q.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_k, h_k.data(), h_k.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_v, h_v.data(), h_v.size() * 4, cudaMemcpyHostToDevice));

        ASSERT_TRUE(sgf_attn_run(st_prefill, w, d_q, d_k, d_v, pre_T, nullptr, d_out_p, stream, err), "pre p: %s", err.c_str());
        ASSERT_TRUE(sgf_attn_run(st_decode, w, d_q, d_k, d_v, pre_T, nullptr, d_out_d, stream, err), "pre d: %s", err.c_str());

        for (int t = pre_T; t < tot_T; ++t) {
            const float* qt = d_q + (size_t)t * shape.nh * 2 * shape.hd;
            const float* kt = d_k + (size_t)t * shape.nkv * shape.hd;
            const float* vt = d_v + (size_t)t * shape.nkv * shape.hd;
            ASSERT_TRUE(sgf_attn_run(st_prefill, w, qt, kt, vt, 1, nullptr, d_out_p + (size_t)t * shape.nh * shape.hd, stream, err),
                        "step run: %s", err.c_str());
            ASSERT_TRUE(sgf_prepare_decode_step(st_decode, 0, stream, err) &&
                        sgf_attn_decode_dev(st_decode, w, qt, kt, vt, d_out_d + (size_t)t * shape.nh * shape.hd, stream, err),
                        "step dec_dev: %s", err.c_str());
        }
        CK(cudaStreamSynchronize(stream));

        const size_t dec_elems = (size_t)dec_T * shape.nh * shape.hd;
        std::vector<float> hp(dec_elems), hd_v(dec_elems);
        CK(cudaMemcpy(hp.data(), d_out_p + (size_t)pre_T * shape.nh * shape.hd, dec_elems * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(hd_v.data(), d_out_d + (size_t)pre_T * shape.nh * shape.hd, dec_elems * 4, cudaMemcpyDeviceToHost));
        float max_dec_diff = 0.0f;
        for (size_t i = 0; i < dec_elems; ++i) max_dec_diff = std::max(max_dec_diff, std::fabs(hp[i] - hd_v[i]));
        const SgfStats gs = sgf_layer_stats(st_decode);
        ASSERT_TRUE(gs.n_gist <= cfg.gist_cap && gs.total_merges > 0, "G=768 merge check: n_gist=%d merges=%lld", gs.n_gist, (long long)gs.total_merges);
        std::printf("[TEST 2] Graph-capturable decode Split-K parity at G=%d (merges=%lld): max_abs_diff = %.6g\n",
                    cfg.gist_cap, (long long)gs.total_merges, max_dec_diff);
        ASSERT_TRUE(max_dec_diff < 1.0e-4f, "Decode Split-K diff too large: %g", max_dec_diff);

        sgf_layer_free(st_prefill);
        sgf_layer_free(st_decode);
        CK(cudaFree(d_q)); CK(cudaFree(d_k)); CK(cudaFree(d_v)); CK(cudaFree(d_out_p)); CK(cudaFree(d_out_d));
    }

    {
        SgfConfig cfg;
        cfg.enabled = true;
        cfg.anchor_cap = 64;
        cfg.gist_cap = 256;
        cfg.recall_cap = 128;
        cfg.bridge_cap = 32;
        cfg.window_cap = 128;
        cfg.frame_span = 1024;
        cfg.filter_sinks = true;

        SgfLayerState st;
        ASSERT_TRUE(sgf_layer_init(st, shape, cfg, 1.0e7, stream, err), "sgf_layer_init: %s", err.c_str());

        const int step_N = 128;
        const int total_T = 16384;
        std::vector<float> h_q((size_t)step_N * shape.nh * 2 * shape.hd);
        std::vector<float> h_k((size_t)step_N * shape.nkv * shape.hd);
        std::vector<float> h_v((size_t)step_N * shape.nkv * shape.hd);
        std::vector<uint8_t> h_sink(step_N);
        float *d_q = nullptr, *d_k = nullptr, *d_v = nullptr, *d_out = nullptr;
        CK(cudaMalloc(&d_q, h_q.size() * 4));
        CK(cudaMalloc(&d_k, h_k.size() * 4));
        CK(cudaMalloc(&d_v, h_v.size() * 4));
        CK(cudaMalloc(&d_out, (size_t)step_N * shape.nh * shape.hd * 4));

        for (int t0 = 0; t0 < total_T; t0 += step_N) {
            for (auto& x : h_q) x = nd(rng);
            for (auto& x : h_k) x = nd(rng);
            for (auto& x : h_v) x = nd(rng);
            for (int i = 0; i < step_N; ++i) h_sink[i] = (((t0 + i) % 8) == 0) ? 1 : 0;
            CK(cudaMemcpyAsync(d_q, h_q.data(), h_q.size() * 4, cudaMemcpyHostToDevice, stream));
            CK(cudaMemcpyAsync(d_k, h_k.data(), h_k.size() * 4, cudaMemcpyHostToDevice, stream));
            CK(cudaMemcpyAsync(d_v, h_v.data(), h_v.size() * 4, cudaMemcpyHostToDevice, stream));
            ASSERT_TRUE(sgf_attn_run(st, w, d_q, d_k, d_v, step_N, h_sink.data(), d_out, stream, err),
                        "sgf_attn_run 16k: %s", err.c_str());
        }
        CK(cudaStreamSynchronize(stream));

        const SgfStats stats = sgf_layer_stats(st);
        ASSERT_TRUE(stats.true_len == total_T, "true_len=%lld", (long long)stats.true_len);
        ASSERT_TRUE(stats.n_gist <= cfg.gist_cap, "n_gist=%d > %d", stats.n_gist, cfg.gist_cap);
        ASSERT_TRUE(stats.n_window == cfg.window_cap, "n_window=%d", stats.n_window);
        ASSERT_TRUE(stats.sinks_filtered > 1500, "sinks_filtered=%lld", (long long)stats.sinks_filtered);

        const int tot_slots = cfg.total_buf_slots();
        const int gb = cfg.gist_buf_cap();
        std::vector<float> h_gm((size_t)shape.nkv * gb);
        std::vector<float> h_gp((size_t)shape.nkv * gb);
        std::vector<float> h_fp((size_t)shape.nkv * tot_slots);
        CK(cudaMemcpy(h_gm.data(), st.gist_mass, h_gm.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(h_gp.data(), st.gist_pos, h_gp.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(h_fp.data(), st.frame_pos, h_fp.size() * 4, cudaMemcpyDeviceToHost));

        for (int h = 0; h < shape.nkv; ++h) {
            const int ng = st.n_gist[h];
            double mass_sum = 0.0;
            for (int i = 0; i < ng; ++i) {
                mass_sum += h_gm[(size_t)h * gb + i];
                if (i > 0) {
                    ASSERT_TRUE(h_gp[(size_t)h * gb + i] >= h_gp[(size_t)h * gb + i - 1] - 1e-3f,
                                "gist_pos unsorted at h=%d i=%d (%f < %f)",
                                h, i, h_gp[(size_t)h * gb + i], h_gp[(size_t)h * gb + i - 1]);
                }
            }
            const double accounted = mass_sum + (double)st.sinks_filtered + st.n_anchor + st.n_bridge + st.n_window;
            ASSERT_TRUE(std::fabs(accounted - (double)total_T) < 0.5,
                        "mass conservation failed h=%d: accounted=%.2f vs %d", h, accounted, total_T);

            const int n_act = st.n_anchor + ng + st.n_recall + st.n_bridge + st.n_window;
            const float frame_top = (float)(cfg.anchor_cap + st.cfg.frame_span);
            for (int c = 0; c < n_act; ++c) {
                const float p = h_fp[(size_t)h * tot_slots + c];
                ASSERT_TRUE(p >= -1e-4f && p <= frame_top + 1e-4f,
                            "frame_pos out of bounds h=%d c=%d p=%f top=%f", h, c, p, frame_top);
                if (c > 0) {
                    const float prev = h_fp[(size_t)h * tot_slots + c - 1];
                    ASSERT_TRUE(p > prev + 1e-4f,
                                "frame_pos non-monotonic h=%d c=%d (%f <= %f)", h, c, p, prev);
                }
            }
        }

        std::vector<float> h_out((size_t)step_N * shape.nh * shape.hd);
        CK(cudaMemcpy(h_out.data(), d_out, h_out.size() * 4, cudaMemcpyDeviceToHost));
        for (float v : h_out) {
            ASSERT_TRUE(std::isfinite(v), "non-finite output after 16384 tokens");
        }
        std::printf("[TEST 3] 16,384-token SGF invariants OK: n_gist=%d/%d merges=%lld sinks_filtered=%lld resident=%.2f KiB\n",
                    stats.n_gist, cfg.gist_cap, (long long)stats.total_merges, (long long)stats.sinks_filtered,
                    stats.resident_bytes / 1024.0);

        sgf_layer_free(st);
        CK(cudaFree(d_q)); CK(cudaFree(d_k)); CK(cudaFree(d_v)); CK(cudaFree(d_out));
    }

    {
        SgfConfig cfg;
        cfg.enabled = true;
        cfg.anchor_cap = 16;
        cfg.gist_cap = 64;
        cfg.recall_cap = 32;
        cfg.bridge_cap = 16;
        cfg.window_cap = 32;
        cfg.frame_span = 256;

        SgfLayerState st;
        ASSERT_TRUE(sgf_layer_init(st, shape, cfg, 1.0e7, stream, err), "sgf_layer_init: %s", err.c_str());

        const int bg_T = 80;
        std::vector<float> h_q((size_t)bg_T * shape.nh * 2 * shape.hd, 0.0f);
        std::vector<float> h_k((size_t)bg_T * shape.nkv * shape.hd);
        std::vector<float> h_v((size_t)bg_T * shape.nkv * shape.hd);
        for (auto& x : h_k) x = 0.05f * nd(rng);
        for (auto& x : h_v) x = 0.05f * nd(rng);

        float *d_q = nullptr, *d_k = nullptr, *d_v = nullptr, *d_out = nullptr;
        CK(cudaMalloc(&d_q, h_q.size() * 4));
        CK(cudaMalloc(&d_k, h_k.size() * 4));
        CK(cudaMalloc(&d_v, h_v.size() * 4));
        CK(cudaMalloc(&d_out, (size_t)bg_T * shape.nh * shape.hd * 4));
        CK(cudaMemcpy(d_q, h_q.data(), h_q.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_k, h_k.data(), h_k.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_v, h_v.data(), h_v.size() * 4, cudaMemcpyHostToDevice));
        ASSERT_TRUE(sgf_attn_run(st, w, d_q, d_k, d_v, bg_T, nullptr, d_out, stream, err), "bg run: %s", err.c_str());

        std::vector<float> needle_dir(shape.hd, 0.0f);
        std::vector<float> needle_val(shape.hd, 0.0f);
        for (int d = 64; d < shape.hd; ++d) {
            needle_dir[d] = (d % 2 == 0) ? 3.0f : -3.0f;
            needle_val[d] = (d % 3 == 0) ? 5.0f : -2.0f;
        }
        const int reh_N = 12, rec_off = 4, rec_len = 4;
        std::vector<float> h_rk((size_t)reh_N * shape.nkv * shape.hd, 0.0f);
        std::vector<float> h_rv((size_t)reh_N * shape.nkv * shape.hd, 0.0f);
        for (int t = rec_off; t < rec_off + rec_len; ++t) {
            for (int h = 0; h < shape.nkv; ++h) {
                for (int d = 0; d < shape.hd; ++d) {
                    h_rk[((size_t)t * shape.nkv + h) * shape.hd + d] = needle_dir[d];
                    h_rv[((size_t)t * shape.nkv + h) * shape.hd + d] = needle_val[d];
                }
            }
        }
        CK(cudaMemcpy(d_k, h_rk.data(), h_rk.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_v, h_rv.data(), h_rv.size() * 4, cudaMemcpyHostToDevice));
        ASSERT_TRUE(sgf_capture_to_recall(st, w, d_k, d_v, reh_N, reh_N - 1, 4, 12.0f, stream, err), "oob guard: %s", err.c_str());
        ASSERT_TRUE(st.n_recall == 0, "oob slice should be ignored");
        ASSERT_TRUE(sgf_capture_to_recall(st, w, d_k, d_v, reh_N, rec_off, rec_len, 12.0f, stream, err),
                    "sgf_capture_to_recall: %s", err.c_str());
        ASSERT_TRUE(st.n_recall == rec_len, "n_recall=%d", st.n_recall);

        std::vector<float> h_qq(shape.nh * 2 * shape.hd, 0.0f);
        std::vector<float> h_qk(shape.nkv * shape.hd, 0.0f);
        std::vector<float> h_qv(shape.nkv * shape.hd, 0.0f);
        for (int qh = 0; qh < shape.nh; ++qh) {
            for (int d = 0; d < shape.hd; ++d) {
                h_qq[qh * 2 * shape.hd + d] = needle_dir[d];
                h_qq[qh * 2 * shape.hd + shape.hd + d] = 10.0f;
            }
        }
        CK(cudaMemcpy(d_q, h_qq.data(), h_qq.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_k, h_qk.data(), h_qk.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_v, h_qv.data(), h_qv.size() * 4, cudaMemcpyHostToDevice));
        ASSERT_TRUE(sgf_attn_run(st, w, d_q, d_k, d_v, 1, nullptr, d_out, stream, err), "query with recall: %s", err.c_str());
        CK(cudaStreamSynchronize(stream));

        std::vector<float> h_out_rec(shape.nh * shape.hd);
        CK(cudaMemcpy(h_out_rec.data(), d_out, h_out_rec.size() * 4, cudaMemcpyDeviceToHost));
        double dot = 0.0, na = 0.0, nb = 0.0;
        for (int d = 64; d < shape.hd; ++d) {
            dot += h_out_rec[d] * needle_val[d];
            na += h_out_rec[d] * h_out_rec[d];
            nb += needle_val[d] * needle_val[d];
        }
        const double cos_with = dot / (std::sqrt(na * nb) + 1e-9);

        sgf_layer_clear_recall(st);
        ASSERT_TRUE(st.n_recall == 0, "n_recall not cleared");
        ASSERT_TRUE(sgf_attn_run(st, w, d_q, d_k, d_v, 1, nullptr, d_out, stream, err), "query after clear: %s", err.c_str());
        CK(cudaStreamSynchronize(stream));

        std::vector<float> h_out_clr(shape.nh * shape.hd);
        CK(cudaMemcpy(h_out_clr.data(), d_out, h_out_clr.size() * 4, cudaMemcpyDeviceToHost));
        double dot2 = 0.0, na2 = 0.0;
        for (int d = 64; d < shape.hd; ++d) {
            dot2 += h_out_clr[d] * needle_val[d];
            na2 += h_out_clr[d] * h_out_clr[d];
        }
        const double cos_after_clear = dot2 / (std::sqrt(na2 * nb) + 1e-9);
        std::printf("[TEST 4] Recalled pool injection & transient clear OK: cos_with_recall=%.4f -> cos_after_clear=%.4f\n",
                    cos_with, cos_after_clear);
        ASSERT_TRUE(cos_with > 0.98 && std::fabs(cos_after_clear) < 0.35, "recall injection/clear failed");

        sgf_layer_free(st);
        CK(cudaFree(d_q)); CK(cudaFree(d_k)); CK(cudaFree(d_v)); CK(cudaFree(d_out));
    }

    {
        SgfConfig cfg;
        cfg.enabled = true;
        cfg.anchor_cap = 64;
        cfg.gist_cap = 0;
        cfg.recall_cap = 0;
        cfg.bridge_cap = 0;
        cfg.window_cap = 256;
        cfg.frame_span = 256;

        SgfLayerState st;
        ASSERT_TRUE(sgf_layer_init(st, shape, cfg, 1.0e7, stream, err), "sgf_layer_init stream: %s", err.c_str());

        const int step_N = 64;
        const int total_T = 2048;
        std::vector<float> h_q((size_t)step_N * shape.nh * 2 * shape.hd, 0.1f);
        std::vector<float> h_k((size_t)step_N * shape.nkv * shape.hd, 0.1f);
        std::vector<float> h_v((size_t)step_N * shape.nkv * shape.hd, 0.2f);
        float *d_q = nullptr, *d_k = nullptr, *d_v = nullptr, *d_out = nullptr;
        CK(cudaMalloc(&d_q, h_q.size() * 4));
        CK(cudaMalloc(&d_k, h_k.size() * 4));
        CK(cudaMalloc(&d_v, h_v.size() * 4));
        CK(cudaMalloc(&d_out, (size_t)step_N * shape.nh * shape.hd * 4));
        CK(cudaMemcpy(d_q, h_q.data(), h_q.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_k, h_k.data(), h_k.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_v, h_v.data(), h_v.size() * 4, cudaMemcpyHostToDevice));

        for (int t0 = 0; t0 < total_T; t0 += step_N) {
            ASSERT_TRUE(sgf_attn_run(st, w, d_q, d_k, d_v, step_N, nullptr, d_out, stream, err), "stream run: %s", err.c_str());
        }
        CK(cudaStreamSynchronize(stream));
        ASSERT_TRUE(st.n_anchor == 64 && st.n_window == 256 && st.n_gist[0] == 0 && st.true_len == total_T, "stream counts");

        std::vector<float> h_fp(cfg.total_buf_slots());
        CK(cudaMemcpy(h_fp.data(), st.frame_pos, h_fp.size() * 4, cudaMemcpyDeviceToHost));
        for (int c = 0; c < 64 + 256; ++c) {
            ASSERT_TRUE(std::fabs(h_fp[c] - (float)c) < 1e-4f, "stream frame_pos[%d]=%f != %d", c, h_fp[c], c);
        }
        std::printf("[TEST 5] Equal-Memory StreamingLLM mode (A=64, W=256, T=%d -> frame [0..319]) OK!\n", total_T);
        sgf_layer_free(st);
        CK(cudaFree(d_q)); CK(cudaFree(d_k)); CK(cudaFree(d_v)); CK(cudaFree(d_out));
    }

    attn_global_release();
    CK(cudaFree(d_qg)); CK(cudaFree(d_kg)); CK(cudaFree(d_ixqg)); CK(cudaFree(d_ixkg));
    CK(cudaStreamDestroy(stream));
    std::printf("ALL Q4_SGF_TESTS PASSED!\n");
    return 0;
}
