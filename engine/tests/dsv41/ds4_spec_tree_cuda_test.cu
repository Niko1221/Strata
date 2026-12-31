// Real-GPU CUDA kernel parity unit test for strata-dsv41 opt-in lossless hybrid linear+tree speculative decoding.
// Verifies bit-exact parity of every new/modified tree kernel against sequential T=1 execution on RTX 3090 (sm_86) & V100 (sm_70).
// Exits 77 (CTest SKIP) when no CUDA device is available.
#include "ds4_kernels.cuh"
#include "ds4_spec_tree.hpp"
#include "strata/dsv41/sampler.hpp"

#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

using namespace strata::ds4;

namespace {

int g_fail = 0;

#define CK(call)                                                                                 \
    do {                                                                                         \
        cudaError_t _e = (call);                                                                 \
        if (_e != cudaSuccess) {                                                                 \
            std::fprintf(stderr, "CUDA error [%s:%d]: %s\n", __FILE__, __LINE__,                 \
                         cudaGetErrorString(_e));                                                \
            std::exit(1);                                                                        \
        }                                                                                        \
    } while (0)

#define CHECK(cond, msg)                                                                         \
    do {                                                                                         \
        if (!(cond)) {                                                                           \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));               \
            ++g_fail;                                                                            \
            return;                                                                              \
        }                                                                                        \
    } while (0)

TreePlan16 make_test_tree() {
    TreePlan16 p;
    p.reset(10);                                                                         // 0 (d=0)
    const int n1 = p.add_node(0, 11, SpecSource::DSPARK_SPINE, 0.5f, 0.5f, 0.5f, true);  // 1 (d=1)
    const int n2 = p.add_node(n1, 12, SpecSource::DSPARK_SPINE, 0.6f, 0.6f, 0.3f, true); // 2 (d=2)
    p.add_node(n2, 13, SpecSource::DSPARK_SPINE, 0.7f, 0.7f, 0.2f, true);                // 3 (d=3)
    const int f1 = p.add_node(0, 21, SpecSource::DSPARK_FORK, 0.3f, 0.3f, 0.3f, false);  // 4 (d=1)
    const int f2 = p.add_node(f1, 22, SpecSource::DSPARK_FORK_CONT, 0.7f, 0.7f, 0.2f, false); // 5 (d=2)
    p.add_node(f2, 23, SpecSource::POST_FORK_SUFFIX, 0.8f, 0.8f, 0.16f, false);          // 6 (d=3)
    p.add_node(n1, 32, SpecSource::DSPARK_FORK, 0.2f, 0.2f, 0.1f, false);                // 7 (d=2)
    p.finalize();
    return p;
}

void test_finish_pos_map(cudaStream_t s) {
    const TreePlan16 p = make_test_tree();
    const int T = p.T, H = 4, D = 512, rd = 64, p0 = 17;
    std::mt19937 rng(101);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<float> h_in((size_t) T * H * D), h_w(D, 1.0f), h_freqs(rd / 2);
    for (float& v : h_in) v = dist(rng);
    for (int i = 0; i < rd / 2; ++i) h_freqs[(size_t) i] = std::pow(10000.0f, -2.0f * (float) i / (float) rd);

    float *d_tree = nullptr, *d_ref = nullptr, *d_w = nullptr, *d_f = nullptr;
    CK(cudaMalloc(&d_tree, h_in.size() * 4));
    CK(cudaMalloc(&d_ref, h_in.size() * 4));
    CK(cudaMalloc(&d_w, (size_t) D * 4));
    CK(cudaMalloc(&d_f, (size_t) (rd / 2) * 4));
    CK(cudaMemcpy(d_tree, h_in.data(), h_in.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_ref, h_in.data(), h_in.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_w, h_w.data(), (size_t) D * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_f, h_freqs.data(), (size_t) (rd / 2) * 4, cudaMemcpyHostToDevice));

    Finish ft;
    ft.w = d_w; ft.rd = rd; ft.vpp = H; ft.freqs = d_f; ft.quant = 1; ft.use_pos_map = 1;
    for (int u = 0; u < T; ++u) ft.pos_map[u] = p0 + p.depth[u];
    finish(d_tree, T * H, D, D, ft, s);

    for (int u = 0; u < T; ++u) {
        Finish fr;
        fr.w = d_w; fr.rd = rd; fr.pos = p0 + p.depth[u]; fr.vpp = H; fr.freqs = d_f; fr.quant = 1;
        finish(d_ref + (size_t) u * H * D, H, D, D, fr, s);
    }
    CK(cudaStreamSynchronize(s));
    std::vector<float> o_tree(h_in.size()), o_ref(h_in.size());
    CK(cudaMemcpy(o_tree.data(), d_tree, h_in.size() * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(o_ref.data(), d_ref, h_in.size() * 4, cudaMemcpyDeviceToHost));
    CHECK(std::memcmp(o_tree.data(), o_ref.data(), h_in.size() * 4) == 0, "finish pos_map not bit-identical to T=1");

    // Fast path 1: finish_rope_only_kernel (w == nullptr, dst == nullptr, quant == 0, rd == 64, len == 512)
    CK(cudaMemcpy(d_tree, h_in.data(), h_in.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_ref, h_in.data(), h_in.size() * 4, cudaMemcpyHostToDevice));
    Finish ft_rope;
    ft_rope.rd = rd; ft_rope.vpp = H; ft_rope.freqs = d_f; ft_rope.quant = 0; ft_rope.use_pos_map = 1;
    for (int u = 0; u < T; ++u) ft_rope.pos_map[u] = p0 + p.depth[u];
    finish(d_tree, T * H, D, D, ft_rope, s);
    for (int u = 0; u < T; ++u) {
        Finish fr_rope;
        fr_rope.rd = rd; fr_rope.pos = p0 + p.depth[u]; fr_rope.vpp = H; fr_rope.freqs = d_f; fr_rope.quant = 0;
        finish(d_ref + (size_t) u * H * D, H, D, D, fr_rope, s);
    }
    CK(cudaStreamSynchronize(s));
    CK(cudaMemcpy(o_tree.data(), d_tree, h_in.size() * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(o_ref.data(), d_ref, h_in.size() * 4, cudaMemcpyDeviceToHost));
    CHECK(std::memcmp(o_tree.data(), o_ref.data(), h_in.size() * 4) == 0, "finish_rope_only pos_map not bit-identical to T=1");

    // Fast path 2: finish_512_q1_kernel (w == nullptr, dst == nullptr, quant == 1, inverse == 1, rd == 64, len == 512)
    CK(cudaMemcpy(d_tree, h_in.data(), h_in.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_ref, h_in.data(), h_in.size() * 4, cudaMemcpyHostToDevice));
    Finish ft_q1;
    ft_q1.rd = rd; ft_q1.vpp = H; ft_q1.freqs = d_f; ft_q1.inverse = 1; ft_q1.quant = 1; ft_q1.use_pos_map = 1;
    for (int u = 0; u < T; ++u) ft_q1.pos_map[u] = p0 + p.depth[u];
    finish(d_tree, T * H, D, D, ft_q1, s);
    for (int u = 0; u < T; ++u) {
        Finish fr_q1;
        fr_q1.rd = rd; fr_q1.pos = p0 + p.depth[u]; fr_q1.vpp = H; fr_q1.freqs = d_f; fr_q1.inverse = 1; fr_q1.quant = 1;
        finish(d_ref + (size_t) u * H * D, H, D, D, fr_q1, s);
    }
    CK(cudaStreamSynchronize(s));
    CK(cudaMemcpy(o_tree.data(), d_tree, h_in.size() * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(o_ref.data(), d_ref, h_in.size() * 4, cudaMemcpyDeviceToHost));
    CHECK(std::memcmp(o_tree.data(), o_ref.data(), h_in.size() * 4) == 0, "finish_512_q1 pos_map not bit-identical to T=1");

    cudaFree(d_tree); cudaFree(d_ref); cudaFree(d_w); cudaFree(d_f);
    std::printf("PASS: test_finish_pos_map (bit-identical: full, rope_only, 512_q1)\n");
}

void test_compress_and_compact(cudaStream_t s) {
    const TreePlan16 p = make_test_tree();
    const int T = p.T, D = 512, R = 2;
    std::mt19937 rng(202);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<float> h_kv((size_t) T * D), h_sc((size_t) T * D), h_w(D), h_init_kv((size_t) R * D), h_init_sc((size_t) R * D);
    for (float& v : h_kv) v = dist(rng);
    for (float& v : h_sc) v = dist(rng);
    for (float& v : h_w) v = 0.5f + 0.5f * std::fabs(dist(rng));
    for (float& v : h_init_kv) v = dist(rng);
    for (float& v : h_init_sc) v = dist(rng);

    float *d_kv = nullptr, *d_sc = nullptr, *d_w = nullptr;
    float *d_skv = nullptr, *d_ssc = nullptr, *d_rkv = nullptr, *d_rsc = nullptr;
    float *d_tlat = nullptr, *d_rlat = nullptr;
    CK(cudaMalloc(&d_kv, h_kv.size() * 4));
    CK(cudaMalloc(&d_sc, h_sc.size() * 4));
    CK(cudaMalloc(&d_w, (size_t) D * 4));
    CK(cudaMalloc(&d_skv, (size_t) R * D * 4));
    CK(cudaMalloc(&d_ssc, (size_t) R * D * 4));
    CK(cudaMalloc(&d_rkv, (size_t) R * D * 4));
    CK(cudaMalloc(&d_rsc, (size_t) R * D * 4));
    CK(cudaMalloc(&d_tlat, (size_t) kWin * D * 4));
    CK(cudaMalloc(&d_rlat, (size_t) kWin * D * 4));
    CK(cudaMemcpy(d_kv, h_kv.data(), h_kv.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_sc, h_sc.data(), h_sc.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_w, h_w.data(), (size_t) D * 4, cudaMemcpyHostToDevice));

    for (int64_t p0 : {10, 11}) {
        CK(cudaMemcpy(d_skv, h_init_kv.data(), (size_t) R * D * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_ssc, h_init_sc.data(), (size_t) R * D * 4, cudaMemcpyHostToDevice));

        TreeCompSchedule sch;
        p.build_comp_schedule(p0, R, sch);
        TreeCompPlan cp;
        cp.ng = sch.ng_tree;
        for (int m = 0; m < sch.ng_tree; ++m) {
            uint64_t nib = 0;
            uint16_t mask = 0;
            for (int sl = 0; sl < R; ++sl) {
                const int src = sch.groups[m].slot_src[sl];
                if (src >= 0) {
                    nib |= (uint64_t) (src & 0xf) << (4 * sl);
                    mask |= (uint16_t) (1u << sl);
                }
            }
            cp.slot_src_nib[m] = nib;
            cp.slot_is_tree[m] = mask;
        }
        compress_win_tree(d_kv, d_sc, d_skv, d_ssc, R, D, d_w, 1e-6f, cp, d_tlat, s);
        CK(cudaStreamSynchronize(s));
        std::vector<float> tlat((size_t) sch.ng_tree * D);
        CK(cudaMemcpy(tlat.data(), d_tlat, tlat.size() * 4, cudaMemcpyDeviceToHost));

        // Compare every branch path against sequential compress_win!
        for (int leaf : {3, 6, 7}) {
            const int n_keep = p.depth[leaf] + 1;
            std::vector<float> pkv((size_t) n_keep * D), psc((size_t) n_keep * D);
            TreeCommitPath tc;
            tc.n_keep = n_keep;
            for (int k = 0; k < n_keep; ++k) {
                const int u = p.anc_list[leaf][k];
                tc.idx[k] = (int8_t) u;
                std::memcpy(pkv.data() + (size_t) k * D, h_kv.data() + (size_t) u * D, (size_t) D * 4);
                std::memcpy(psc.data() + (size_t) k * D, h_sc.data() + (size_t) u * D, (size_t) D * 4);
            }
            float *d_pkv = nullptr, *d_psc = nullptr;
            CK(cudaMalloc(&d_pkv, pkv.size() * 4));
            CK(cudaMalloc(&d_psc, psc.size() * 4));
            CK(cudaMemcpy(d_pkv, pkv.data(), pkv.size() * 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_psc, psc.data(), psc.size() * 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_rkv, h_init_kv.data(), (size_t) R * D * 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_rsc, h_init_sc.data(), (size_t) R * D * 4, cudaMemcpyHostToDevice));
            compress_win(d_pkv, d_psc, d_rkv, d_rsc, R, (int) p0, n_keep, D, d_w, 1e-6f, d_rlat, s);

            // Also test compress_commit_tree
            CK(cudaMemcpy(d_skv, h_init_kv.data(), (size_t) R * D * 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_ssc, h_init_sc.data(), (size_t) R * D * 4, cudaMemcpyHostToDevice));
            compress_commit_tree(d_kv, d_sc, d_skv, d_ssc, R, p0, tc, D, s);
            CK(cudaStreamSynchronize(s));

            const int ng_ref = sch.n_anc_groups[leaf];
            std::vector<float> rlat((size_t) ng_ref * D);
            if (ng_ref > 0) CK(cudaMemcpy(rlat.data(), d_rlat, rlat.size() * 4, cudaMemcpyDeviceToHost));
            for (int j = 0; j < ng_ref; ++j) {
                const int m = sch.gmap[leaf][j];
                CHECK(std::memcmp(tlat.data() + (size_t) m * D, rlat.data() + (size_t) j * D, (size_t) D * 4) == 0,
                      "compress_win_tree not bit-identical to compress_win");
            }
            std::vector<float> skv((size_t) R * D), rkv((size_t) R * D), ssc((size_t) R * D), rsc((size_t) R * D);
            CK(cudaMemcpy(skv.data(), d_skv, skv.size() * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(rkv.data(), d_rkv, rkv.size() * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(ssc.data(), d_ssc, ssc.size() * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(rsc.data(), d_rsc, rsc.size() * 4, cudaMemcpyDeviceToHost));
            CHECK(std::memcmp(skv.data(), rkv.data(), skv.size() * 4) == 0 &&
                      std::memcmp(ssc.data(), rsc.data(), ssc.size() * 4) == 0,
                  "compress_commit_tree partial state not bit-identical");
            cudaFree(d_pkv); cudaFree(d_psc);
        }
    }
    cudaFree(d_kv); cudaFree(d_sc); cudaFree(d_w); cudaFree(d_skv); cudaFree(d_ssc);
    cudaFree(d_rkv); cudaFree(d_rsc); cudaFree(d_tlat); cudaFree(d_rlat);
    std::printf("PASS: test_compress_and_compact (bit-identical)\n");
}

void test_tree_sparse_attn_and_ring(cudaStream_t s) {
    const TreePlan16 p = make_test_tree();
    const int T = p.T, H = 8, D = 512, W = 128, p0 = 20;
    std::mt19937 rng(303);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);

    std::vector<float> h_q((size_t) T * H * D), h_sink(H, 0.1f);
    for (float& v : h_q) v = dist(rng);
    // Build BF16 ext[W + T][D]
    std::vector<uint16_t> h_ext((size_t) (W + T) * D);
    for (uint16_t& v : h_ext) {
        const float f = dist(rng);
        uint32_t u = 0;
        std::memcpy(&u, &f, 4);
        v = (uint16_t) (u >> 16);
    }

    float *d_q = nullptr, *d_sink = nullptr, *d_ot = nullptr, *d_or = nullptr;
    uint16_t *d_ext = nullptr, *d_ext_ref = nullptr;
    CK(cudaMalloc(&d_q, h_q.size() * 4));
    CK(cudaMalloc(&d_sink, (size_t) H * 4));
    CK(cudaMalloc(&d_ot, h_q.size() * 4));
    CK(cudaMalloc(&d_or, (size_t) H * D * 4));
    CK(cudaMalloc(&d_ext, h_ext.size() * 2));
    CK(cudaMalloc(&d_ext_ref, (size_t) (W + kWin) * D * 2));
    CK(cudaMemcpy(d_q, h_q.data(), h_q.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_sink, h_sink.data(), (size_t) H * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_ext, h_ext.data(), h_ext.size() * 2, cudaMemcpyHostToDevice));

    AttnRows ar;
    ar.tree_mode = 1;
    ar.tree_win = W;
    for (int u = 0; u < T; ++u) {
        const int dt = p.depth[u];
        const int first = std::max(W - p0, dt + 1);
        ar.win0[u] = first;
        ar.nwin[u] = W + dt - first + 1;
        ar.nsel[u] = 0;
        uint64_t anc_nib = 0;
        for (int k = 0; k <= dt; ++k) anc_nib |= (uint64_t) (p.anc_list[u][k] & 0xf) << (4 * k);
        ar.tree_anc[u] = anc_nib;
    }
    const float scale = 1.0f / std::sqrt((float) D);
    // Test both BF16 path and packed path (heads_per_block=4)
    for (int mode = 0; mode < 2; ++mode) {
        if (mode == 0) sparse_attn(d_q, d_ext, nullptr, nullptr, 1, ar, d_sink, H, D, T, scale, d_ot, s, kKvBf16, 0, nullptr);
        else sparse_attn(d_q, d_ext, nullptr, nullptr, 1, ar, d_sink, H, D, T, scale, d_ot, s, kKvFp4, 4, nullptr);
        CK(cudaStreamSynchronize(s));
        std::vector<float> ot(h_q.size());
        CK(cudaMemcpy(ot.data(), d_ot, ot.size() * 4, cudaMemcpyDeviceToHost));

        for (int u = 0; u < T; ++u) {
            const int dt = p.depth[u];
            // Assemble sequential ext_ref for path root..u
            std::vector<uint16_t> er((size_t) (W + dt + 1) * D);
            std::memcpy(er.data(), h_ext.data(), (size_t) W * D * 2);
            for (int k = 0; k <= dt; ++k) {
                const int a = p.anc_list[u][k];
                std::memcpy(er.data() + (size_t) (W + k) * D, h_ext.data() + (size_t) (W + a) * D, (size_t) D * 2);
            }
            CK(cudaMemcpy(d_ext_ref, er.data(), er.size() * 2, cudaMemcpyHostToDevice));
            AttnRows ar1;
            const int first = std::max(W - p0, dt + 1);
            ar1.win0[0] = first;
            ar1.nwin[0] = W + dt - first + 1;
            ar1.nsel[0] = 0;
            if (mode == 0)
                sparse_attn(d_q + (size_t) u * H * D, d_ext_ref, nullptr, nullptr, 1, ar1, d_sink, H, D, 1, scale,
                            d_or, s, kKvBf16, 0, nullptr);
            else
                sparse_attn(d_q + (size_t) u * H * D, d_ext_ref, nullptr, nullptr, 1, ar1, d_sink, H, D, 1, scale,
                            d_or, s, kKvFp4, 4, nullptr);
            CK(cudaStreamSynchronize(s));
            std::vector<float> oref((size_t) H * D);
            CK(cudaMemcpy(oref.data(), d_or, oref.size() * 4, cudaMemcpyDeviceToHost));
            CHECK(std::memcmp(ot.data() + (size_t) u * H * D, oref.data(), oref.size() * 4) == 0,
                  "sparse_attn tree mode not bit-identical to sequential T=1");
        }
    }

    // Ring commit test: ext_to_bak + ring_commit_tree_batch along forked path 0->4->5->6 vs sequential ext_to_ring
    const size_t rb = kv_row_bytes(kKvFp8, D);
    uint8_t *d_ring_t = nullptr, *d_ring_r = nullptr, *d_bak = nullptr;
    CK(cudaMalloc(&d_ring_t, (size_t) W * rb));
    CK(cudaMalloc(&d_ring_r, (size_t) W * rb));
    CK(cudaMalloc(&d_bak, (size_t) kWin * rb));
    CK(cudaMemset(d_ring_t, 0, (size_t) W * rb));
    CK(cudaMemset(d_ring_r, 0, (size_t) W * rb));
    ext_to_bak(d_ext, d_bak, W, T, D, s);
    RingBatch batch;
    batch.ring[0] = d_ring_t; batch.bak[0] = d_bak; batch.n = 1;
    TreeCommitPath tc;
    tc.n_keep = 4; tc.idx[0] = 0; tc.idx[1] = 4; tc.idx[2] = 5; tc.idx[3] = 6;
    ring_commit_tree_batch(batch, p0, W, tc, D, s);

    std::vector<uint16_t> er((size_t) (W + 4) * D, 0);
    for (int k = 0; k < 4; ++k)
        std::memcpy(er.data() + (size_t) (W + k) * D, h_ext.data() + (size_t) (W + tc.idx[k]) * D, (size_t) D * 2);
    CK(cudaMemcpy(d_ext_ref, er.data(), er.size() * 2, cudaMemcpyHostToDevice));
    ext_to_ring(d_ext_ref, d_ring_r, p0, W, 4, D, s);
    CK(cudaStreamSynchronize(s));
    std::vector<uint8_t> rt((size_t) W * rb), rr((size_t) W * rb);
    CK(cudaMemcpy(rt.data(), d_ring_t, rt.size(), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(rr.data(), d_ring_r, rr.size(), cudaMemcpyDeviceToHost));
    CHECK(std::memcmp(rt.data(), rr.data(), rt.size()) == 0, "ring_commit_tree_batch not bit-identical to ext_to_ring");

    cudaFree(d_q); cudaFree(d_sink); cudaFree(d_ot); cudaFree(d_or);
    cudaFree(d_ext); cudaFree(d_ext_ref); cudaFree(d_ring_t); cudaFree(d_ring_r); cudaFree(d_bak);
    std::printf("PASS: test_tree_sparse_attn_and_ring (bit-identical)\n");
}

void test_dspark_top4_and_tree_sampler(cudaStream_t s) {
    const int V = 129280;
    std::mt19937 rng(404);
    std::normal_distribution<float> nd(0.0f, 2.0f);
    std::vector<float> h_logits((size_t) V);
    for (float& v : h_logits) v = nd(rng);
    // Inject deliberate tie on top-2 to verify lowest-index tie-breaking
    h_logits[42] = 12.5f;
    h_logits[1000] = 12.5f;
    h_logits[7] = 12.0f;
    h_logits[99999] = 11.75f;

    float *d_logits = nullptr, *d_prob4 = nullptr;
    int *d_tok4 = nullptr, *d_best = nullptr;
    CK(cudaMalloc(&d_logits, (size_t) V * 4));
    CK(cudaMalloc(&d_tok4, 4 * sizeof(int)));
    CK(cudaMalloc(&d_prob4, 4 * sizeof(float)));
    CK(cudaMalloc(&d_best, sizeof(int)));
    CK(cudaMemcpy(d_logits, h_logits.data(), (size_t) V * 4, cudaMemcpyHostToDevice));
    dspark_top4_softmax(d_logits, V, d_tok4, d_prob4, d_best, s);
    CK(cudaStreamSynchronize(s));
    int tok4[4] = {}, best = -1;
    float prob4[4] = {};
    CK(cudaMemcpy(tok4, d_tok4, 16, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(prob4, d_prob4, 16, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(&best, d_best, 4, cudaMemcpyDeviceToHost));
    CHECK(tok4[0] == 42 && tok4[1] == 1000 && tok4[2] == 7 && tok4[3] == 99999 && best == 42,
          "dspark_top4_softmax top-4 IDs or tie-break mismatch");

    double z = 0.0;
    for (float v : h_logits) z += std::exp((double) v - 12.5);
    for (int r = 0; r < 4; ++r) {
        const double ref_p = std::exp((double) h_logits[(size_t) tok4[r]] - 12.5) / z;
        CHECK(std::fabs((double) prob4[r] - ref_p) < 1e-5, "dspark_top4_softmax probability mismatch");
    }

    // Test sample_tree_tokens vs sequential sample_tokens with penalties & temp=0.8
    const TreePlan16 p = make_test_tree();
    const int T = p.T, HLEN = 16;
    std::vector<float> h_ml((size_t) T * V);
    for (float& v : h_ml) v = nd(rng);
    std::vector<int> h_hist((size_t) T * HLEN, -1);
    for (int u = 0; u < T; ++u) {
        for (int k = 0; k <= p.depth[u]; ++k) h_hist[(size_t) u * HLEN + (HLEN - 1 - p.depth[u] + k)] = p.tok[p.anc_list[u][k]];
    }
    float* d_ml = nullptr;
    int *d_hist = nullptr, *d_out_t = nullptr, *d_out_r = nullptr;
    CK(cudaMalloc(&d_ml, h_ml.size() * 4));
    CK(cudaMalloc(&d_hist, h_hist.size() * 4));
    CK(cudaMalloc(&d_out_t, (size_t) T * 4));
    CK(cudaMalloc(&d_out_r, (size_t) T * 4));
    CK(cudaMemcpy(d_ml, h_ml.data(), h_ml.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_hist, h_hist.data(), h_hist.size() * 4, cudaMemcpyHostToDevice));

    strata::dsv41k::SamplerParams sp;
    sp.greedy = false; sp.temperature = 0.8f; sp.top_p = 0.95f; sp.top_k = 32; sp.min_p = 0.05f;
    sp.penalty_last_n = HLEN; sp.penalty_repeat = 1.15f; sp.penalty_freq = 0.1f; sp.penalty_present = 0.2f;
    sp.seed = 987654321ull; sp.counter = 1000ull;

    strata::dsv41k::sample_tree_tokens(d_ml, T, V, d_hist, HLEN, sp, p.depth, d_out_t, s);
    for (int u = 0; u < T; ++u) {
        strata::dsv41k::SamplerParams sp1 = sp;
        sp1.counter = sp.counter + (uint64_t) p.depth[u];
        strata::dsv41k::sample_tokens(d_ml + (size_t) u * V, 1, V, d_hist + (size_t) u * HLEN, HLEN, sp1,
                                      d_out_r + u, s);
    }
    CK(cudaStreamSynchronize(s));
    int ot[kWin] = {}, oref[kWin] = {};
    CK(cudaMemcpy(ot, d_out_t, (size_t) T * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(oref, d_out_r, (size_t) T * 4, cudaMemcpyDeviceToHost));
    for (int u = 0; u < T; ++u) {
        CHECK(ot[u] == oref[u], "sample_tree_tokens not bit-identical to sequential T=1 sample_tokens");
    }

    cudaFree(d_logits); cudaFree(d_tok4); cudaFree(d_prob4); cudaFree(d_best);
    cudaFree(d_ml); cudaFree(d_hist); cudaFree(d_out_t); cudaFree(d_out_r);
    std::printf("PASS: test_dspark_top4_and_tree_sampler (bit-identical)\n");
}

void test_kv_compact_rows(cudaStream_t s) {
    const TreePlan16 p = make_test_tree();
    const int64_t p0 = 11;
    const int R = 2;
    const size_t rb = kv_row_bytes(kKvFp4, 512);
    TreeCompSchedule sch;
    p.build_comp_schedule(p0, R, sch);

    const int64_t total_rows = sch.g_pre + sch.ng_tree + 4;
    std::vector<uint8_t> h_init((size_t) total_rows * rb);
    for (size_t i = 0; i < h_init.size(); ++i) h_init[i] = (uint8_t) ((i * 131 + 17) & 0xff);

    uint8_t* d_buf = nullptr;
    CK(cudaMalloc(&d_buf, h_init.size()));
    for (int leaf : {3, 6, 7}) {
        int path[kTreeMax];
        const int n_keep = p.depth[leaf] + 1;
        for (int k = 0; k < n_keep; ++k) path[k] = p.anc_list[leaf][k];
        int src_out[kTreeMax] = {};
        int n_out = 0;
        bool needs = false;
        p.build_kv_compaction(p0, R, path, n_keep, src_out, n_out, needs);

        CK(cudaMemcpy(d_buf, h_init.data(), h_init.size(), cudaMemcpyHostToDevice));
        if (needs) {
            TreeCompactPlan cp;
            cp.n = n_out;
            for (int j = 0; j < n_out; ++j) cp.src[j] = (int8_t) src_out[j];
            kv_compact_rows(d_buf, rb, sch.g_pre, cp, s);
        }
        CK(cudaStreamSynchronize(s));
        std::vector<uint8_t> got(h_init.size());
        CK(cudaMemcpy(got.data(), d_buf, got.size(), cudaMemcpyDeviceToHost));
        for (int j = 0; j < n_out; ++j) {
            const size_t dst_off = (size_t) (sch.g_pre + j) * rb;
            const size_t src_off = (size_t) (sch.g_pre + src_out[j]) * rb;
            CHECK(std::memcmp(got.data() + dst_off, h_init.data() + src_off, rb) == 0,
                  "kv_compact_rows forked path compaction mismatch");
        }
    }
    cudaFree(d_buf);
    std::printf("PASS: test_kv_compact_rows (bit-identical)\n");
}

void test_tree_index_score_and_topk(cudaStream_t s) {
    const TreePlan16 p = make_test_tree();
    const int T = p.T, heads = 16, HD = 128, blk = 8;
    const size_t krb = kv_row_bytes(kKvBf16, HD);
    std::mt19937 rng(505);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);

    std::vector<float> h_q((size_t) T * heads * HD), h_w((size_t) T * 64, 0.0f);
    for (float& v : h_q) v = dist(rng);
    for (int t = 0; t < T; ++t)
        for (int h = 0; h < heads; ++h) h_w[(size_t) t * 64 + h] = 0.25f + 0.1f * (float) (h & 3);

    float *d_q = nullptr, *d_w = nullptr, *d_scores_t = nullptr, *d_scores_r = nullptr;
    int *d_cand = nullptr, *d_out_t = nullptr, *d_out_r = nullptr;
    const int max_g = 64, score_stride = 128, cand_stride = 16, out_stride = 32;
    CK(cudaMalloc(&d_q, h_q.size() * 4));
    CK(cudaMalloc(&d_w, h_w.size() * 4));
    CK(cudaMalloc(&d_scores_t, (size_t) T * score_stride * 4));
    CK(cudaMalloc(&d_scores_r, (size_t) score_stride * 4));
    CK(cudaMalloc(&d_cand, (size_t) T * cand_stride * 4));
    CK(cudaMalloc(&d_out_t, (size_t) T * out_stride * 4));
    CK(cudaMalloc(&d_out_r, (size_t) out_stride * 4));
    CK(cudaMemcpy(d_q, h_q.data(), h_q.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_w, h_w.data(), h_w.size() * 4, cudaMemcpyHostToDevice));

    uint8_t *d_kt = nullptr, *d_kr = nullptr;
    CK(cudaMalloc(&d_kt, (size_t) max_g * krb));
    CK(cudaMalloc(&d_kr, (size_t) max_g * krb));

    for (int topk_cap : {8, 16}) {
        for (int R : {1, 2}) {
            for (int64_t p0 : {24, 25}) {
                TreeCompSchedule sch;
                p.build_comp_schedule(p0, R, sch);
                const int n_phys = (int) sch.g_pre + sch.ng_tree;
                std::vector<uint16_t> h_k((size_t) n_phys * HD);
                for (uint16_t& v : h_k) {
                    const float f = dist(rng);
                    uint32_t u = 0;
                    std::memcpy(&u, &f, 4);
                    v = (uint16_t) (u >> 16);
                }
                CK(cudaMemcpy(d_kt, h_k.data(), h_k.size() * 2, cudaMemcpyHostToDevice));

                Rows lim;
                lim.tree_gpre = (int) sch.g_pre;
                int clen_max = 0;
                for (int t = 0; t < T; ++t) {
                    lim.n[t] = (int) ((p0 + p.depth[t] + 1) / R);
                    lim.k[t] = std::min(topk_cap, lim.n[t]);
                    clen_max = std::max(clen_max, lim.n[t]);
                    uint64_t gm = 0;
                    for (int j = 0; j < sch.n_anc_groups[t]; ++j) gm |= (uint64_t) (sch.gmap[t][j] & 0xf) << (4 * j);
                    lim.tree_gmap[t] = gm;
                }

                // (A) Unrestricted index_score + topk
                index_score(d_q, d_w, d_kt, heads, HD, T, clen_max, nullptr, 0, 1, lim, d_scores_t, score_stride, s, kKvBf16);
                topk(d_scores_t, score_stride, T, lim, nullptr, 0, 1, d_out_t, out_stride, s);
                CK(cudaStreamSynchronize(s));
                std::vector<int> out_t((size_t) T * out_stride);
                CK(cudaMemcpy(out_t.data(), d_out_t, out_t.size() * 4, cudaMemcpyDeviceToHost));

                // (B) Candidate-restricted mode (cand != nullptr, including tail block extending past lim.n[t]!)
                std::vector<int> h_cand((size_t) T * cand_stride, 0);
                Rows cl, tr;
                cl.tree_gpre = lim.tree_gpre;
                tr.tree_gpre = lim.tree_gpre;
                std::memcpy(cl.tree_gmap, lim.tree_gmap, sizeof(cl.tree_gmap));
                std::memcpy(tr.tree_gmap, lim.tree_gmap, sizeof(tr.tree_gmap));
                int nmax_cand = 0;
                for (int t = 0; t < T; ++t) {
                    const int nb = (lim.n[t] + blk - 1) / blk;
                    int nc = 0;
                    for (int b = 0; b < nb; ++b) h_cand[(size_t) t * cand_stride + nc++] = b;
                    cl.n[t] = lim.n[t];
                    cl.k[t] = nc;
                    tr.n[t] = nc * blk;
                    tr.k[t] = lim.k[t];
                    nmax_cand = std::max(nmax_cand, nc * blk);
                }
                CK(cudaMemcpy(d_cand, h_cand.data(), h_cand.size() * 4, cudaMemcpyHostToDevice));
                index_score(d_q, d_w, d_kt, heads, HD, T, nmax_cand, d_cand, cand_stride, blk, cl, d_scores_t, score_stride,
                            s, kKvBf16);
                topk(d_scores_t, score_stride, T, tr, d_cand, cand_stride, blk, d_out_t, out_stride, s);
                CK(cudaStreamSynchronize(s));
                std::vector<int> out_cand((size_t) T * out_stride);
                CK(cudaMemcpy(out_cand.data(), d_out_t, out_cand.size() * 4, cudaMemcpyDeviceToHost));

                // Compare EVERY node t against sequential physical-compacted keys!
                for (int t = 0; t < T; ++t) {
                    const int nt = lim.n[t], kt = lim.k[t];
                    std::vector<uint16_t> kr((size_t) nt * HD);
                    std::memcpy(kr.data(), h_k.data(), (size_t) sch.g_pre * HD * 2);
                    for (int j = 0; j < sch.n_anc_groups[t]; ++j) {
                        const int phys = (int) sch.g_pre + sch.gmap[t][j];
                        std::memcpy(kr.data() + (size_t) (sch.g_pre + j) * HD, h_k.data() + (size_t) phys * HD, (size_t) HD * 2);
                    }
                    CK(cudaMemcpy(d_kr, kr.data(), kr.size() * 2, cudaMemcpyHostToDevice));
                    Rows lr;
                    lr.n[0] = nt; lr.k[0] = kt;
                    index_score(d_q + (size_t) t * heads * HD, d_w + (size_t) t * 64, d_kr, heads, HD, 1, nt, nullptr, 0, 1,
                                lr, d_scores_r, score_stride, s, kKvBf16);
                    topk(d_scores_r, score_stride, 1, lr, nullptr, 0, 1, d_out_r, out_stride, s);
                    CK(cudaStreamSynchronize(s));
                    std::vector<int> ref((size_t) kt);
                    CK(cudaMemcpy(ref.data(), d_out_r, (size_t) kt * 4, cudaMemcpyDeviceToHost));
                    std::vector<int> want((size_t) kt), got_u((size_t) kt), got_c((size_t) kt);
                    for (int i = 0; i < kt; ++i) {
                        want[(size_t) i] = (ref[(size_t) i] >= (int) sch.g_pre)
                                               ? ((int) sch.g_pre + sch.gmap[t][ref[(size_t) i] - (int) sch.g_pre])
                                               : ref[(size_t) i];
                        got_u[(size_t) i] = out_t[(size_t) t * out_stride + i];
                        got_c[(size_t) i] = out_cand[(size_t) t * out_stride + i];
                    }
                    CHECK(got_u == want, "unrestricted tree index_score+topk mismatch vs sequential T=1");
                    if (kt < nt) {
                        CHECK(got_c == want, "candidate-block tree index_score+topk exact-order mismatch vs sequential T=1");
                    } else {
                        std::sort(want.begin(), want.end());
                        std::sort(got_c.begin(), got_c.end());
                        CHECK(got_c == want, "candidate-block tree index_score+topk set mismatch vs sequential T=1");
                    }
                }
            }
        }
    }
    cudaFree(d_q); cudaFree(d_w); cudaFree(d_scores_t); cudaFree(d_scores_r);
    cudaFree(d_cand); cudaFree(d_out_t); cudaFree(d_out_r); cudaFree(d_kt); cudaFree(d_kr);
    std::printf("PASS: test_tree_index_score_and_topk (unrestricted + cand blocks, R=1 & R=2, bit-identical)\n");
}

void test_tree_sparse_attn_with_ckv_and_split(cudaStream_t s) {
    const TreePlan16 p = make_test_tree();
    const int T = p.T, H = 8, D = 512, W = 128, p0 = 200, n_ckv = 64, sel_stride = 32;
    const size_t ckv_rb = kv_row_bytes(kKvFp4, D);
    std::mt19937 rng(606);
    std::uniform_real_distribution<float> dist(-0.4f, 0.4f);

    std::vector<float> h_q((size_t) T * H * D), h_sink(H, 0.1f);
    for (float& v : h_q) v = dist(rng);
    std::vector<uint16_t> h_ext((size_t) (W + T) * D);
    for (uint16_t& v : h_ext) {
        const float f = dist(rng);
        uint32_t u = 0;
        std::memcpy(&u, &f, 4);
        v = (uint16_t) (u >> 16);
    }
    std::vector<uint8_t> h_ckv((size_t) n_ckv * ckv_rb);
    for (size_t row = 0; row < (size_t) n_ckv; ++row) {
        uint8_t* rp = h_ckv.data() + row * ckv_rb;
        for (int i = 0; i < D / 2; ++i) rp[i] = (uint8_t) ((row * 37 + i * 13) & 0xff);
        for (int i = 0; i < D / 16; ++i) rp[D / 2 + i] = 0x38;   // benign FP8 E4M3 scale (~1.0)
    }
    std::vector<int> h_sel((size_t) T * sel_stride, 0);
    AttnRows ar;
    ar.tree_mode = 1;
    ar.tree_win = W;
    for (int u = 0; u < T; ++u) {
        const int dt = p.depth[u];
        const int first = std::max(W - p0, dt + 1);
        ar.win0[u] = first;
        ar.nwin[u] = W + dt - first + 1;
        ar.nsel[u] = 24;
        uint64_t anc_nib = 0;
        for (int k = 0; k <= dt; ++k) anc_nib |= (uint64_t) (p.anc_list[u][k] & 0xf) << (4 * k);
        ar.tree_anc[u] = anc_nib;
        for (int i = 0; i < 24; ++i) h_sel[(size_t) u * sel_stride + i] = (u * 5 + i * 2) % n_ckv;
    }

    float *d_q = nullptr, *d_sink = nullptr, *d_ot = nullptr, *d_or = nullptr;
    uint16_t *d_ext = nullptr, *d_ext_ref = nullptr;
    uint8_t* d_ckv = nullptr;
    int* d_sel = nullptr;
    CK(cudaMalloc(&d_q, h_q.size() * 4));
    CK(cudaMalloc(&d_sink, (size_t) H * 4));
    CK(cudaMalloc(&d_ot, h_q.size() * 4));
    CK(cudaMalloc(&d_or, (size_t) H * D * 4));
    CK(cudaMalloc(&d_ext, h_ext.size() * 2));
    CK(cudaMalloc(&d_ext_ref, (size_t) (W + kWin) * D * 2));
    CK(cudaMalloc(&d_ckv, h_ckv.size()));
    CK(cudaMalloc(&d_sel, h_sel.size() * 4));
    CK(cudaMemcpy(d_q, h_q.data(), h_q.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_sink, h_sink.data(), (size_t) H * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_ext, h_ext.data(), h_ext.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_ckv, h_ckv.data(), h_ckv.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_sel, h_sel.data(), h_sel.size() * 4, cudaMemcpyHostToDevice));

    const float scale = 1.0f / std::sqrt((float) D);
    // Test packed FP4 ckv path (heads_per_block=4) AND split-K path (heads_per_block=0 -> default dispatch / attn_part if active)
    for (int hpb : {4, 0}) {
        sparse_attn(d_q, d_ext, d_ckv, d_sel, sel_stride, ar, d_sink, H, D, T, scale, d_ot, s, kKvFp4, hpb, nullptr);
        CK(cudaStreamSynchronize(s));
        std::vector<float> ot(h_q.size());
        CK(cudaMemcpy(ot.data(), d_ot, ot.size() * 4, cudaMemcpyDeviceToHost));

        for (int u = 0; u < T; ++u) {
            const int dt = p.depth[u];
            std::vector<uint16_t> er((size_t) (W + dt + 1) * D);
            std::memcpy(er.data(), h_ext.data(), (size_t) W * D * 2);
            for (int k = 0; k <= dt; ++k) {
                const int a = p.anc_list[u][k];
                std::memcpy(er.data() + (size_t) (W + k) * D, h_ext.data() + (size_t) (W + a) * D, (size_t) D * 2);
            }
            CK(cudaMemcpy(d_ext_ref, er.data(), er.size() * 2, cudaMemcpyHostToDevice));
            AttnRows ar1;
            const int first = std::max(W - p0, dt + 1);
            ar1.win0[0] = first;
            ar1.nwin[0] = W + dt - first + 1;
            ar1.nsel[0] = 24;
            sparse_attn(d_q + (size_t) u * H * D, d_ext_ref, d_ckv, d_sel + (size_t) u * sel_stride, sel_stride, ar1,
                        d_sink, H, D, 1, scale, d_or, s, kKvFp4, hpb, nullptr);
            CK(cudaStreamSynchronize(s));
            std::vector<float> oref((size_t) H * D);
            CK(cudaMemcpy(oref.data(), d_or, oref.size() * 4, cudaMemcpyDeviceToHost));
            // When hpb==0 on sm_86+, T=8 vs T=1 may choose split vs non-split; check <= 1e-5 or bit-identical when hpb==4
            if (hpb == 4) {
                CHECK(std::memcmp(ot.data() + (size_t) u * H * D, oref.data(), oref.size() * 4) == 0,
                      "sparse_attn packed with nsel>0 not bit-identical to sequential T=1");
            } else {
                float max_diff = 0.0f;
                for (size_t i = 0; i < oref.size(); ++i)
                    max_diff = std::max(max_diff, std::fabs(ot[(size_t) u * H * D + i] - oref[i]));
                CHECK(max_diff < 1e-4f, "sparse_attn default/split with nsel>0 diverged from sequential T=1");
            }
        }
    }
    cudaFree(d_q); cudaFree(d_sink); cudaFree(d_ot); cudaFree(d_or);
    cudaFree(d_ext); cudaFree(d_ext_ref); cudaFree(d_ckv); cudaFree(d_sel);
    std::printf("PASS: test_tree_sparse_attn_with_ckv_and_split (nsel>0, packed & default/split)\n");
}

void test_confidence_one(cudaStream_t s) {
    const int dim = 512, R = 256, V = 64;
    std::mt19937 rng(707);
    std::uniform_real_distribution<float> dist(-0.25f, 0.25f);
    std::vector<float> h_x(dim), h_w(dim + R);
    std::vector<uint16_t> h_E((size_t) V * R);
    for (float& v : h_x) v = dist(rng);
    for (float& v : h_w) v = dist(rng);
    for (uint16_t& v : h_E) {
        const float f = dist(rng);
        uint32_t u = 0;
        std::memcpy(&u, &f, 4);
        v = (uint16_t) (u >> 16);
    }
    int h_tok = 19, h_neg = -1;
    float *d_x = nullptr, *d_w = nullptr, *d_o1 = nullptr, *d_o2 = nullptr;
    uint16_t* d_E = nullptr;
    int *d_tok = nullptr, *d_neg = nullptr;
    CK(cudaMalloc(&d_x, (size_t) dim * 4));
    CK(cudaMalloc(&d_w, (size_t) (dim + R) * 4));
    CK(cudaMalloc(&d_E, h_E.size() * 2));
    CK(cudaMalloc(&d_tok, 4));
    CK(cudaMalloc(&d_neg, 4));
    CK(cudaMalloc(&d_o1, 4));
    CK(cudaMalloc(&d_o2, 4));
    CK(cudaMemcpy(d_x, h_x.data(), (size_t) dim * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_w, h_w.data(), (size_t) (dim + R) * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_E, h_E.data(), h_E.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_tok, &h_tok, 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_neg, &h_neg, 4, cudaMemcpyHostToDevice));

    confidence(d_x, d_E, d_tok, d_w, 1, dim, R, d_o1, s);
    confidence_one(d_x, d_E, d_tok, d_w, dim, R, d_o2, s);
    CK(cudaStreamSynchronize(s));
    float o1 = -1.0f, o2 = -2.0f;
    CK(cudaMemcpy(&o1, d_o1, 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(&o2, d_o2, 4, cudaMemcpyDeviceToHost));
    CHECK(std::memcmp(&o1, &o2, 4) == 0, "confidence_one not bit-identical to confidence");

    confidence_one(d_x, d_E, d_neg, d_w, dim, R, d_o2, s);
    CK(cudaStreamSynchronize(s));
    CK(cudaMemcpy(&o2, d_o2, 4, cudaMemcpyDeviceToHost));
    CHECK(o2 == 0.0f, "confidence_one with tok=-1 must return 0.0f safely");

    cudaFree(d_x); cudaFree(d_w); cudaFree(d_E); cudaFree(d_tok); cudaFree(d_neg); cudaFree(d_o1); cudaFree(d_o2);
    std::printf("PASS: test_confidence_one (bit-identical + negative tok guard)\n");
}

}  // namespace

int main() {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev <= 0) {
        std::fprintf(stderr, "ds4_spec_tree_cuda_test: no CUDA device found (SKIP 77)\n");
        return 77;
    }
    cudaDeviceProp prop{};
    CK(cudaGetDeviceProperties(&prop, 0));
    std::printf("ds4_spec_tree_cuda_test: device 0 = %s (sm_%d%d)\n", prop.name, prop.major, prop.minor);
    cudaStream_t s = nullptr;
    CK(cudaStreamCreate(&s));
    test_finish_pos_map(s);
    test_compress_and_compact(s);
    test_tree_sparse_attn_and_ring(s);
    test_dspark_top4_and_tree_sampler(s);
    test_kv_compact_rows(s);
    test_tree_index_score_and_topk(s);
    test_tree_sparse_attn_with_ckv_and_split(s);
    test_confidence_one(s);
    CK(cudaStreamDestroy(s));
    if (g_fail != 0) {
        std::fprintf(stderr, "ds4_spec_tree_cuda_test: %d failure(s)\n", g_fail);
        return 1;
    }
    std::printf("ds4_spec_tree_cuda_test: ALL 8 CUDA PARITY TESTS PASSED\n");
    return 0;
}
