// ncx_spec_tree_cuda_test.cu - Real-GPU CUDA unit test for ncx hybrid linear+tree speculative kernels.
// Verifies 0-ULP bit-identity across sm_70..sm_120:
//   1. k_gdp_verify_tree_ro (2-slot heavy-child-last DFS) vs sequential T=1 k_gdp_verify_ro
//   2. k_gdp_commit_tree along a non-linear fork path vs sequential k_gdp_commit
//   3. nc_mqa_attention_tree (BF16 & Q8_0 dense KV) vs sequential T=1 nc_mqa_attention
//   4. k_dsa_mask_tree_scores + launch_topk_det_fast + k_dsa_tree_fill_short_topk (incl. p0 <= 2048 < p0+T boundary)
//   5. k_dsa_kv_compact_tree in-place non-linear branch compaction (BF16 & Q8_0)
//   6. launch_filter_logits_batch single-sync inline + overflow parity vs exact CPU reference
#include "nc_kernels.cuh"
#include "ncx_kernels.hpp"
#include "ncx_spec_tree.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

using namespace strata::nemochonk;
using namespace ncx::spectree;

#define CK(x) do { cudaError_t _e = (x); if (_e != cudaSuccess) { \
    std::fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(_e), __FILE__, __LINE__); return 1; } } while (0)

static __nv_bfloat16 f2bf(float f) { return __float2bfloat16_rn(f); }

// Build a rich 8-node tree that exercises BOTH DFS stack slots (depth 0->1->2->3 + nested branch!)
//   0 -> 1 -> 2 -> 3
//   0 -> 4 -> 5
//        4 -> 6
//   1 -> 7
static TreePlan8 make_test_tree8() {
    TreePlan8 p;
    p.init_root(10);
    p.add_node(0, 11, NodeSource::DMTP_SPINE, 0.6f, 0.6f, true);      // 1
    p.add_node(1, 12, NodeSource::DMTP_SPINE, 0.4f, 0.7f, true);      // 2
    p.add_node(2, 13, NodeSource::DMTP_SPINE, 0.3f, 0.8f, true);      // 3
    p.add_node(0, 21, NodeSource::DMTP_FORK, 0.3f, 0.6f, false);      // 4
    p.add_node(4, 22, NodeSource::POST_FORK_SUFFIX, 0.2f, -1.f, false); // 5
    p.add_node(4, 23, NodeSource::DMTP_FORK_CONT, 0.15f, 0.5f, false);  // 6
    p.add_node(1, 31, NodeSource::DMTP_FORK, 0.12f, 0.7f, false);     // 7
    return p;
}

static int test_gdp_tree_parity(cudaStream_t st) {
    constexpr int H = 24;
    constexpr int DQ = H * 128, DK = H * 3 * 128, DV = H * 3 * 64, DG = H * 64, DD = H, DB = H * 3;
    constexpr int FUSED = DQ + DK + DV + DG + DD + DB;  // 18528
    constexpr int T = 8;

    const TreePlan8 plan = make_test_tree8();
    const GdpTreeSchedule sch = build_gdp_tree_schedule(plan);
    if (!plan.validate() || sch.max_stack != 2) {
        std::fprintf(stderr, "FAIL: test tree expected max_stack==2, got %d\n", sch.max_stack);
        return 1;
    }

    std::mt19937 rng(1337);
    std::uniform_real_distribution<float> dist(-0.35f, 0.35f);

    std::vector<__nv_bfloat16> h_fused((size_t)T * FUSED);
    std::vector<__nv_bfloat16> h_qconv((size_t)DQ * 3), h_kconv((size_t)DK * 3), h_vconv((size_t)DV * 3);
    std::vector<__nv_bfloat16> h_convw((size_t)(DQ + DK + DV) * 4), h_onorm((size_t)H * 64);
    std::vector<float> h_alog(H), h_dtbias(H), h_ssm((size_t)H * 64 * 128);
    for (auto& x : h_fused) x = f2bf(dist(rng));
    for (auto& x : h_qconv) x = f2bf(dist(rng));
    for (auto& x : h_kconv) x = f2bf(dist(rng));
    for (auto& x : h_vconv) x = f2bf(dist(rng));
    for (auto& x : h_convw) x = f2bf(dist(rng));
    for (auto& x : h_onorm) x = f2bf(0.5f + std::fabs(dist(rng)));
    for (auto& x : h_alog) x = -1.5f + dist(rng);
    for (auto& x : h_dtbias) x = -0.2f + dist(rng);
    for (auto& x : h_ssm) x = dist(rng) * 0.1f;

    __nv_bfloat16 *d_fused = nullptr, *d_qconv = nullptr, *d_kconv = nullptr, *d_vconv = nullptr;
    __nv_bfloat16 *d_convw = nullptr, *d_onorm = nullptr, *d_o = nullptr, *d_on_tree = nullptr, *d_on_seq = nullptr;
    float *d_alog = nullptr, *d_dtbias = nullptr, *d_ssm = nullptr;
    GdpTreeSchedule* d_sched = nullptr;
    ncx::GdpCommitDesc* d_desc_arr = nullptr;

    CK(cudaMalloc(&d_fused, h_fused.size() * 2));
    CK(cudaMalloc(&d_qconv, h_qconv.size() * 2));
    CK(cudaMalloc(&d_kconv, h_kconv.size() * 2));
    CK(cudaMalloc(&d_vconv, h_vconv.size() * 2));
    CK(cudaMalloc(&d_convw, h_convw.size() * 2));
    CK(cudaMalloc(&d_onorm, h_onorm.size() * 2));
    CK(cudaMalloc(&d_o, (size_t)T * H * 64 * 2));
    CK(cudaMalloc(&d_on_tree, (size_t)T * H * 64 * 2));
    CK(cudaMalloc(&d_on_seq, (size_t)T * H * 64 * 2));
    CK(cudaMalloc(&d_alog, H * 4));
    CK(cudaMalloc(&d_dtbias, H * 4));
    CK(cudaMalloc(&d_ssm, h_ssm.size() * 4));
    CK(cudaMalloc(&d_sched, sizeof(GdpTreeSchedule)));
    CK(cudaMalloc(&d_desc_arr, sizeof(ncx::GdpCommitDesc)));

    CK(cudaMemcpy(d_fused, h_fused.data(), h_fused.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_qconv, h_qconv.data(), h_qconv.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_kconv, h_kconv.data(), h_kconv.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_vconv, h_vconv.data(), h_vconv.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_convw, h_convw.data(), h_convw.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_onorm, h_onorm.data(), h_onorm.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_alog, h_alog.data(), H * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_dtbias, h_dtbias.data(), H * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_ssm, h_ssm.data(), h_ssm.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_sched, &sch, sizeof(sch), cudaMemcpyHostToDevice));

    ncx::GdpCommitDesc desc{d_fused, d_qconv, d_kconv, d_vconv, d_convw, d_alog, d_dtbias, d_ssm};
    ncx::launch_gdp_verify_tree_ro(desc, d_sched, d_onorm, d_o, d_on_tree, T, H, -1e30f, 1e-5f, st);
    CK(cudaStreamSynchronize(st));
    std::vector<uint16_t> out_tree((size_t)T * H * 64);
    CK(cudaMemcpy(out_tree.data(), d_on_tree, out_tree.size() * 2, cudaMemcpyDeviceToHost));

    // Verify each node u in [0..7] against linear launch_gdp_verify_ro on its exact ancestor chain [anc_list[u][0..depth]]
    __nv_bfloat16* d_chain = nullptr;
    CK(cudaMalloc(&d_chain, (size_t)T * FUSED * 2));
    size_t verify_bit_diffs = 0;
    for (int u = 0; u < T; ++u) {
        const int len = (int)plan.depth[u] + 1;
        std::vector<__nv_bfloat16> h_chain((size_t)len * FUSED);
        for (int k = 0; k < len; ++k) {
            const int v = plan.anc_list[u][k];
            std::memcpy(h_chain.data() + (size_t)k * FUSED, h_fused.data() + (size_t)v * FUSED, (size_t)FUSED * 2);
        }
        CK(cudaMemcpy(d_chain, h_chain.data(), h_chain.size() * 2, cudaMemcpyHostToDevice));
        ncx::GdpCommitDesc cdesc = desc;
        cdesc.ver_fused = d_chain;
        ncx::launch_gdp_verify_ro(cdesc, d_onorm, d_o, d_on_seq, len, H, -1e30f, 1e-5f, st);
        CK(cudaStreamSynchronize(st));
        std::vector<uint16_t> out_seq((size_t)len * H * 64);
        CK(cudaMemcpy(out_seq.data(), d_on_seq, out_seq.size() * 2, cudaMemcpyDeviceToHost));
        for (int i = 0; i < H * 64; ++i) {
            if (out_tree[(size_t)u * H * 64 + i] != out_seq[(size_t)(len - 1) * H * 64 + i]) ++verify_bit_diffs;
        }
    }

    // Verify non-linear commit path {0, 4, 6} bit-for-bit against linear commit on packed chain
    GdpTreePath cpath{};
    cpath.n_commit = 3;
    cpath.idx[0] = 0; cpath.idx[1] = 4; cpath.idx[2] = 6;
    cpath.idx_packed = 0ull | (4ull << 8) | (6ull << 16);
    cpath.is_linear = 0;
    CK(cudaMemcpy(d_desc_arr, &desc, sizeof(desc), cudaMemcpyHostToDevice));
    ncx::launch_gdp_commit_tree(d_desc_arr, 1, cpath, H, -1e30f, st);
    CK(cudaStreamSynchronize(st));
    std::vector<float> ssm_tree(h_ssm.size());
    std::vector<uint16_t> qc_tree(h_qconv.size()), kc_tree(h_kconv.size()), vc_tree(h_vconv.size());
    CK(cudaMemcpy(ssm_tree.data(), d_ssm, h_ssm.size() * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(qc_tree.data(), d_qconv, h_qconv.size() * 2, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(kc_tree.data(), d_kconv, h_kconv.size() * 2, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(vc_tree.data(), d_vconv, h_vconv.size() * 2, cudaMemcpyDeviceToHost));

    // Reset live state and run linear launch_gdp_commit on packed {0, 4, 6}
    CK(cudaMemcpy(d_qconv, h_qconv.data(), h_qconv.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_kconv, h_kconv.data(), h_kconv.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_vconv, h_vconv.data(), h_vconv.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_ssm, h_ssm.data(), h_ssm.size() * 4, cudaMemcpyHostToDevice));
    std::vector<__nv_bfloat16> h_pack((size_t)3 * FUSED);
    for (int k = 0; k < 3; ++k)
        std::memcpy(h_pack.data() + (size_t)k * FUSED, h_fused.data() + (size_t)cpath.idx[k] * FUSED, (size_t)FUSED * 2);
    CK(cudaMemcpy(d_chain, h_pack.data(), h_pack.size() * 2, cudaMemcpyHostToDevice));
    ncx::GdpCommitDesc ldesc = desc;
    ldesc.ver_fused = d_chain;
    CK(cudaMemcpy(d_desc_arr, &ldesc, sizeof(ldesc), cudaMemcpyHostToDevice));
    ncx::launch_gdp_commit(d_desc_arr, 1, 3, H, -1e30f, st);
    CK(cudaStreamSynchronize(st));
    std::vector<float> ssm_lin(h_ssm.size());
    std::vector<uint16_t> qc_lin(h_qconv.size()), kc_lin(h_kconv.size()), vc_lin(h_vconv.size());
    CK(cudaMemcpy(ssm_lin.data(), d_ssm, h_ssm.size() * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(qc_lin.data(), d_qconv, h_qconv.size() * 2, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(kc_lin.data(), d_kconv, h_kconv.size() * 2, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(vc_lin.data(), d_vconv, h_vconv.size() * 2, cudaMemcpyDeviceToHost));

    size_t commit_bit_diffs = 0;
    for (size_t i = 0; i < ssm_tree.size(); ++i) commit_bit_diffs += (std::memcmp(&ssm_tree[i], &ssm_lin[i], 4) != 0);
    for (size_t i = 0; i < qc_tree.size(); ++i) commit_bit_diffs += (qc_tree[i] != qc_lin[i]);
    for (size_t i = 0; i < kc_tree.size(); ++i) commit_bit_diffs += (kc_tree[i] != kc_lin[i]);
    for (size_t i = 0; i < vc_tree.size(); ++i) commit_bit_diffs += (vc_tree[i] != vc_lin[i]);

    cudaFree(d_chain); cudaFree(d_fused); cudaFree(d_qconv); cudaFree(d_kconv); cudaFree(d_vconv);
    cudaFree(d_convw); cudaFree(d_onorm); cudaFree(d_o); cudaFree(d_on_tree); cudaFree(d_on_seq);
    cudaFree(d_alog); cudaFree(d_dtbias); cudaFree(d_ssm); cudaFree(d_sched); cudaFree(d_desc_arr);

    if (verify_bit_diffs != 0 || commit_bit_diffs != 0) {
        std::fprintf(stderr, "FAIL GDP parity: verify_bit_diffs=%zu commit_bit_diffs=%zu\n", verify_bit_diffs, commit_bit_diffs);
        return 1;
    }
    std::printf("  [PASS] GDP tree verify (2-slot DFS) & non-linear commit: 0-ULP bit-exact (0 diffs)\n");
    return 0;
}

static int test_dsa_tree_parity(cudaStream_t st, NcKvType kv_type) {
    constexpr int HEADS = 16, HD = 256, IDX_HD = 128, T = 8;
    constexpr int POS0 = 96;
    const TreePlan8 plan = make_test_tree8();
    const TreeAttnMeta meta = build_tree_attn_meta(plan);
    NcTreeAttnMeta nm{};
    nm.T = meta.T;
    nm.depth_packed = meta.depth_packed;
    nm.anc_mask_packed = meta.anc_mask_packed;
    std::memcpy(nm.anc_row, meta.anc_row, sizeof(nm.anc_row));

    std::mt19937 rng(4242 + (int)kv_type);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);

    const int total_kv = POS0 + T;
    std::vector<__nv_bfloat16> h_q((size_t)T * HEADS * HD);
    std::vector<__nv_bfloat16> h_k((size_t)total_kv * HD), h_v((size_t)total_kv * HD);
    std::vector<__nv_bfloat16> h_ik((size_t)total_kv * IDX_HD);
    for (auto& x : h_q) x = f2bf(dist(rng));
    for (auto& x : h_k) x = f2bf(dist(rng));
    for (auto& x : h_v) x = f2bf(dist(rng));
    for (auto& x : h_ik) x = f2bf(dist(rng));

    const size_t kv_rb = nc_kv_row_bytes(HD, kv_type);
    __nv_bfloat16 *d_q = nullptr, *d_k_in = nullptr, *d_v_in = nullptr, *d_ik_in = nullptr, *d_ikc = nullptr;
    __nv_bfloat16 *d_o_tree = nullptr, *d_o_seq = nullptr;
    void *d_kc = nullptr, *d_vc = nullptr, *d_kc_ref = nullptr, *d_vc_ref = nullptr;
    float *d_split_o = nullptr, *d_split_ml = nullptr;

    CK(cudaMalloc(&d_q, h_q.size() * 2));
    CK(cudaMalloc(&d_k_in, h_k.size() * 2));
    CK(cudaMalloc(&d_v_in, h_v.size() * 2));
    CK(cudaMalloc(&d_ik_in, h_ik.size() * 2));
    CK(cudaMalloc(&d_kc, (size_t)total_kv * kv_rb));
    CK(cudaMalloc(&d_vc, (size_t)total_kv * kv_rb));
    CK(cudaMalloc(&d_kc_ref, (size_t)total_kv * kv_rb));
    CK(cudaMalloc(&d_vc_ref, (size_t)total_kv * kv_rb));
    CK(cudaMalloc(&d_ikc, (size_t)total_kv * IDX_HD * 2));
    CK(cudaMalloc(&d_o_tree, (size_t)T * HEADS * HD * 2));
    CK(cudaMalloc(&d_o_seq, (size_t)T * HEADS * HD * 2));
    CK(cudaMalloc(&d_split_o, (size_t)T * 32 * HEADS * HD * 4));
    CK(cudaMalloc(&d_split_ml, (size_t)T * 32 * HEADS * 2 * 4));

    CK(cudaMemcpy(d_q, h_q.data(), h_q.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_k_in, h_k.data(), h_k.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_v_in, h_v.data(), h_v.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_ik_in, h_ik.data(), h_ik.size() * 2, cudaMemcpyHostToDevice));

    nc_kv_cache_append(d_k_in, d_v_in, d_kc, d_vc, 0, total_kv, HD, st, kv_type);
    nc_idx_k_cache_append(d_ik_in, d_ikc, 0, total_kv, IDX_HD, st);
    nc_mqa_attention_tree(d_q, d_kc, d_vc, nullptr, 0, d_o_tree, d_split_o, d_split_ml, POS0, nm, HEADS, HD, st, kv_type);
    CK(cudaStreamSynchronize(st));
    std::vector<uint16_t> out_tree((size_t)T * HEADS * HD);
    CK(cudaMemcpy(out_tree.data(), d_o_tree, out_tree.size() * 2, cudaMemcpyDeviceToHost));

    // Compare each node u against sequential T=1 nc_mqa_attention with contiguous ancestor KV rows
    size_t mqa_diffs = 0;
    for (int u = 0; u < T; ++u) {
        const int len = (int)plan.depth[u] + 1;
        CK(cudaMemcpy(d_kc_ref, d_kc, (size_t)POS0 * kv_rb, cudaMemcpyDeviceToDevice));
        CK(cudaMemcpy(d_vc_ref, d_vc, (size_t)POS0 * kv_rb, cudaMemcpyDeviceToDevice));
        for (int k = 0; k < len; ++k) {
            const int v = plan.anc_list[u][k];
            CK(cudaMemcpy((uint8_t*)d_kc_ref + (size_t)(POS0 + k) * kv_rb,
                          (const uint8_t*)d_kc + (size_t)(POS0 + v) * kv_rb, kv_rb, cudaMemcpyDeviceToDevice));
            CK(cudaMemcpy((uint8_t*)d_vc_ref + (size_t)(POS0 + k) * kv_rb,
                          (const uint8_t*)d_vc + (size_t)(POS0 + v) * kv_rb, kv_rb, cudaMemcpyDeviceToDevice));
        }
        nc_mqa_attention(d_q + (size_t)u * HEADS * HD, d_kc_ref, d_vc_ref, nullptr, 0, d_o_seq,
                         d_split_o, d_split_ml, POS0 + len - 1, 1, HEADS, HD, st, nullptr, kv_type, false);
        CK(cudaStreamSynchronize(st));
        std::vector<uint16_t> out_seq((size_t)HEADS * HD);
        CK(cudaMemcpy(out_seq.data(), d_o_seq, out_seq.size() * 2, cudaMemcpyDeviceToHost));
        for (int i = 0; i < HEADS * HD; ++i) {
            if (out_tree[(size_t)u * HEADS * HD + i] != out_seq[i]) ++mqa_diffs;
        }
    }

    // Verify in-place DSA KV compaction along non-linear path {0, 4, 6}
    std::vector<uint8_t> kc_before((size_t)total_kv * kv_rb), vc_before((size_t)total_kv * kv_rb);
    std::vector<uint16_t> ik_before((size_t)total_kv * IDX_HD);
    CK(cudaMemcpy(kc_before.data(), d_kc, kc_before.size(), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(vc_before.data(), d_vc, vc_before.size(), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(ik_before.data(), d_ikc, ik_before.size() * 2, cudaMemcpyDeviceToHost));

    GdpTreePath cpath{};
    cpath.n_commit = 3;
    cpath.idx[0] = 0; cpath.idx[1] = 4; cpath.idx[2] = 6;
    cpath.idx_packed = 0ull | (4ull << 8) | (6ull << 16);
    cpath.is_linear = 0;
    ncx::DsaCompactDesc h_cd{d_kc, d_vc, d_ikc};
    ncx::DsaCompactDesc* d_cd = nullptr;
    CK(cudaMalloc(&d_cd, sizeof(h_cd)));
    CK(cudaMemcpy(d_cd, &h_cd, sizeof(h_cd), cudaMemcpyHostToDevice));
    ncx::launch_dsa_kv_compact_tree(d_cd, 1, POS0, kv_rb, IDX_HD, cpath, st);
    CK(cudaStreamSynchronize(st));

    std::vector<uint8_t> kc_after((size_t)total_kv * kv_rb), vc_after((size_t)total_kv * kv_rb);
    std::vector<uint16_t> ik_after((size_t)total_kv * IDX_HD);
    CK(cudaMemcpy(kc_after.data(), d_kc, kc_after.size(), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(vc_after.data(), d_vc, vc_after.size(), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(ik_after.data(), d_ikc, ik_after.size() * 2, cudaMemcpyDeviceToHost));

    size_t compact_diffs = 0;
    for (int k = 0; k < 3; ++k) {
        const size_t dst_r = (size_t)(POS0 + k);
        const size_t src_r = (size_t)(POS0 + cpath.idx[k]);
        compact_diffs += (std::memcmp(kc_after.data() + dst_r * kv_rb, kc_before.data() + src_r * kv_rb, kv_rb) != 0);
        compact_diffs += (std::memcmp(vc_after.data() + dst_r * kv_rb, vc_before.data() + src_r * kv_rb, kv_rb) != 0);
        compact_diffs += (std::memcmp(ik_after.data() + dst_r * IDX_HD, ik_before.data() + src_r * IDX_HD, (size_t)IDX_HD * 2) != 0);
    }

    // Verify #12312 ikc-only ({nullptr, nullptr, d_ikc}) + OOM-fallback no-op ({nullptr, nullptr, nullptr}) descriptors
    __nv_bfloat16* d_ikc_only = nullptr;
    CK(cudaMalloc(&d_ikc_only, ik_before.size() * 2));
    CK(cudaMemcpy(d_ikc_only, ik_before.data(), ik_before.size() * 2, cudaMemcpyHostToDevice));
    ncx::DsaCompactDesc h_cd_mix[2] = {
        {nullptr, nullptr, d_ikc_only},
        {nullptr, nullptr, nullptr},
    };
    ncx::DsaCompactDesc* d_cd_mix = nullptr;
    CK(cudaMalloc(&d_cd_mix, sizeof(h_cd_mix)));
    CK(cudaMemcpy(d_cd_mix, h_cd_mix, sizeof(h_cd_mix), cudaMemcpyHostToDevice));
    ncx::launch_dsa_kv_compact_tree(d_cd_mix, 2, POS0, kv_rb, IDX_HD, cpath, st);
    CK(cudaStreamSynchronize(st));
    std::vector<uint16_t> ik_only_after((size_t)total_kv * IDX_HD);
    CK(cudaMemcpy(ik_only_after.data(), d_ikc_only, ik_only_after.size() * 2, cudaMemcpyDeviceToHost));
    for (int k = 0; k < 3; ++k) {
        const size_t dst_r = (size_t)(POS0 + k);
        const size_t src_r = (size_t)(POS0 + cpath.idx[k]);
        compact_diffs += (std::memcmp(ik_only_after.data() + dst_r * IDX_HD, ik_before.data() + src_r * IDX_HD, (size_t)IDX_HD * 2) != 0);
    }

    cudaFree(d_cd_mix); cudaFree(d_ikc_only);
    cudaFree(d_cd); cudaFree(d_q); cudaFree(d_k_in); cudaFree(d_v_in); cudaFree(d_ik_in);
    cudaFree(d_kc); cudaFree(d_vc); cudaFree(d_kc_ref); cudaFree(d_vc_ref); cudaFree(d_ikc);
    cudaFree(d_o_tree); cudaFree(d_o_seq); cudaFree(d_split_o); cudaFree(d_split_ml);

    if (mqa_diffs != 0 || compact_diffs != 0) {
        std::fprintf(stderr, "FAIL DSA (%s): mqa_diffs=%zu compact_diffs=%zu\n", nc_kv_type_name(kv_type), mqa_diffs, compact_diffs);
        return 1;
    }
    std::printf("  [PASS] DSA dense tree MQA + in-place KV compaction (%s): 0-ULP bit-exact (0 diffs)\n", nc_kv_type_name(kv_type));
    return 0;
}

static int test_dsa_sparse_mask_boundary(cudaStream_t st) {
    constexpr int T = 8, TOPK = 2048;
    const TreePlan8 plan = make_test_tree8();
    const TreeAttnMeta meta = build_tree_attn_meta(plan);

    for (int pos0 : {2046, 3000}) {
        const int stride = pos0 + T;
        std::vector<float> h_scores((size_t)T * stride, 0.0f);
        std::mt19937 rng(777 + pos0);
        std::uniform_real_distribution<float> dist(0.0f, 10.0f);
        for (int t = 0; t < T; ++t) {
            for (int j = 0; j <= pos0 + t; ++j) h_scores[(size_t)t * stride + j] = dist(rng);
            // Put huge scores on non-ancestor intra-window keys to verify they are strictly masked out!
            for (int v = 0; v <= t; ++v) {
                if (((meta.anc_mask[t] >> v) & 1u) == 0u) h_scores[(size_t)t * stride + pos0 + v] = 9999.0f;
            }
        }
        float* d_scores = nullptr;
        int32_t* d_topk = nullptr;
        CK(cudaMalloc(&d_scores, h_scores.size() * 4));
        CK(cudaMalloc(&d_topk, (size_t)T * TOPK * 4));
        CK(cudaMemcpy(d_scores, h_scores.data(), h_scores.size() * 4, cudaMemcpyHostToDevice));

        ncx::launch_dsa_mask_tree_scores(d_scores, stride, pos0, meta, st);
        ncx::launch_topk_det_fast(d_scores, stride, d_topk, pos0, T, TOPK, st);
        if (pos0 <= TOPK) ncx::launch_dsa_tree_fill_short_topk(d_topk, pos0, TOPK, meta, st);
        CK(cudaStreamSynchronize(st));

        std::vector<int32_t> h_topk((size_t)T * TOPK);
        CK(cudaMemcpy(h_topk.data(), d_topk, h_topk.size() * 4, cudaMemcpyDeviceToHost));
        cudaFree(d_scores); cudaFree(d_topk);

        for (int t = 0; t < T; ++t) {
            const int true_len = pos0 + (int)meta.depth[t] + 1;
            int valid_cnt = 0;
            for (int i = 0; i < TOPK; ++i) {
                const int32_t idx = h_topk[(size_t)t * TOPK + i];
                if (idx < 0) continue;
                ++valid_cnt;
                if (idx >= pos0) {
                    const int v = idx - pos0;
                    if (v < 0 || v >= T || ((meta.anc_mask[t] >> v) & 1u) == 0u) {
                        std::fprintf(stderr, "FAIL sparse mask (pos0=%d, t=%d): leaked non-ancestor key %d!\n", pos0, t, idx);
                        return 1;
                    }
                }
            }
            const int want = std::min(TOPK, true_len);
            if (valid_cnt != want) {
                std::fprintf(stderr, "FAIL sparse mask (pos0=%d, t=%d): valid_cnt=%d != want=%d\n", pos0, t, valid_cnt, want);
                return 1;
            }
        }
    }
    std::printf("  [PASS] DSA sparse tree indexer mask & boundary short-topk fill (pos0=2046 & 3000)\n");
    return 0;
}

static int test_batch_filter_logits(cudaStream_t st) {
    constexpr int T = 8, VOCAB = 262144, FAST_CAND = 256;
    std::mt19937 rng(9001);
    std::uniform_real_distribution<float> dist(-15.0f, -6.0f);
    std::vector<float> h_logits((size_t)T * VOCAB);
    for (auto& x : h_logits) x = dist(rng);
    // Plant 6..12 high logits in rows 0..6 (<= FAST_CAND) and 300 high logits in row 7 (> FAST_CAND overflow)
    std::vector<int> expected_cnt(T, 0);
    for (int r = 0; r < T; ++r) {
        const int n_hi = (r == 7) ? 300 : (6 + r);
        expected_cnt[r] = n_hi;
        for (int k = 0; k < n_hi; ++k) {
            h_logits[(size_t)r * VOCAB + (k * 1021 + r * 17) % VOCAB] = 10.0f - 0.01f * (float)k;
        }
    }

    float *d_logits = nullptr, *d_maxv = nullptr, *d_cuts = nullptr;
    int32_t *d_cnts = nullptr;
    uint32_t* d_hists = nullptr;
    ncx::LogitCand *d_cands = nullptr;
    CK(cudaMalloc(&d_logits, h_logits.size() * 4));
    CK(cudaMalloc(&d_maxv, T * 4));
    CK(cudaMalloc(&d_cnts, T * 4));
    CK(cudaMalloc(&d_cands, (size_t)T * FAST_CAND * sizeof(ncx::LogitCand)));
    CK(cudaMalloc(&d_hists, (size_t)T * 256u * 4));
    CK(cudaMalloc(&d_cuts, T * 4));
    CK(cudaMemcpy(d_logits, h_logits.data(), h_logits.size() * 4, cudaMemcpyHostToDevice));

    ncx::launch_filter_logits_batch(d_logits, T, VOCAB, -5.0f, d_maxv, d_cnts, d_cands, FAST_CAND, st, 0, d_hists, d_cuts);
    CK(cudaStreamSynchronize(st));

    std::vector<int32_t> h_cnts(T);
    std::vector<ncx::LogitCand> h_cands((size_t)T * FAST_CAND);
    CK(cudaMemcpy(h_cnts.data(), d_cnts, T * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_cands.data(), d_cands, h_cands.size() * sizeof(ncx::LogitCand), cudaMemcpyDeviceToHost));
    for (int r = 0; r < T; ++r) {
        if (h_cnts[r] != expected_cnt[r]) {
            std::fprintf(stderr, "FAIL batch filter row %d: got cnt=%d want=%d\n", r, h_cnts[r], expected_cnt[r]);
            return 1;
        }
        if (h_cnts[r] <= FAST_CAND) {
            for (int k = 0; k < h_cnts[r]; ++k) {
                const auto c = h_cands[(size_t)r * FAST_CAND + k];
                if (c.id < 0 || c.id >= VOCAB || h_logits[(size_t)r * VOCAB + c.id] != c.val) {
                    std::fprintf(stderr, "FAIL batch filter row %d cand %d mismatch\n", r, k);
                    return 1;
                }
            }
        }
    }
    cudaFree(d_logits); cudaFree(d_maxv); cudaFree(d_cnts);
    cudaFree(d_cands); cudaFree(d_hists); cudaFree(d_cuts);
    std::printf("  [PASS] batched logit filter (single-sync inline + overflow parity across T=8)\n");
    return 0;
}

static int test_kv_hot_invalidate_range(cudaStream_t st) {
    constexpr int MAX_CTX = 128, RES_CELLS = 32;
    std::vector<int32_t> h_t2s(MAX_CTX, -1), h_s2t(RES_CELLS, -1);
    std::vector<uint32_t> h_ep(RES_CELLS, 0u);
    // Populate slots 0..7 with tokens 100..107 (simulating a speculative verify window [100..108))
    // plus warm slot 12 with token 42 (outside rollback range).
    for (int i = 0; i < 8; ++i) {
        h_t2s[100 + i] = i;
        h_s2t[i] = 100 + i;
        h_ep[i] = 7u;
    }
    h_t2s[42] = 12;
    h_s2t[12] = 42;
    h_ep[12] = 5u;

    int32_t *d_t2s = nullptr, *d_s2t = nullptr;
    uint32_t* d_ep = nullptr;
    CK(cudaMalloc(&d_t2s, MAX_CTX * sizeof(int32_t)));
    CK(cudaMalloc(&d_s2t, RES_CELLS * sizeof(int32_t)));
    CK(cudaMalloc(&d_ep, RES_CELLS * sizeof(uint32_t)));
    CK(cudaMemcpy(d_t2s, h_t2s.data(), MAX_CTX * sizeof(int32_t), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_s2t, h_s2t.data(), RES_CELLS * sizeof(int32_t), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_ep, h_ep.data(), RES_CELLS * sizeof(uint32_t), cudaMemcpyHostToDevice));

    // Invalidate rejected speculative range [102, 108)
    ncx::launch_kv_hot_invalidate_range(d_t2s, d_s2t, d_ep, 102, 108, MAX_CTX, RES_CELLS, st);
    CK(cudaStreamSynchronize(st));
    CK(cudaMemcpy(h_t2s.data(), d_t2s, MAX_CTX * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_s2t.data(), d_s2t, RES_CELLS * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_ep.data(), d_ep, RES_CELLS * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    cudaFree(d_t2s); cudaFree(d_s2t); cudaFree(d_ep);

    // Preserved: token 42 (slot 12), tokens 100..101 (slots 0..1)
    if (h_t2s[42] != 12 || h_s2t[12] != 42 || h_ep[12] != 5u ||
        h_t2s[100] != 0 || h_s2t[0] != 100 || h_ep[0] != 7u ||
        h_t2s[101] != 1 || h_s2t[1] != 101 || h_ep[1] != 7u) {
        std::fprintf(stderr, "FAIL kv_hot_invalidate_range: preserved entries corrupted\n");
        return 1;
    }
    // Invalidated: tokens 102..107 (slots 2..7)
    for (int i = 2; i < 8; ++i) {
        if (h_t2s[100 + i] != -1 || h_s2t[i] != -1 || h_ep[i] != 0u) {
            std::fprintf(stderr, "FAIL kv_hot_invalidate_range: tok %d / slot %d not cleared\n", 100 + i, i);
            return 1;
        }
    }
    std::printf("  [PASS] kv-resident hot-cache bijective range invalidation ([beg, end))\n");
    return 0;
}

int main() {
    cudaDeviceProp prop{};
    CK(cudaGetDeviceProperties(&prop, 0));
    std::printf("Running ncx_spec_tree_cuda_test on %s (sm_%d%d)...\n", prop.name, prop.major, prop.minor);
    cudaStream_t st = nullptr;
    CK(cudaStreamCreate(&st));
    if (test_gdp_tree_parity(st) != 0) return 1;
    if (test_dsa_tree_parity(st, NcKvType::BF16) != 0) return 1;
    if (test_dsa_tree_parity(st, NcKvType::Q8_0) != 0) return 1;
    if (test_dsa_sparse_mask_boundary(st) != 0) return 1;
    if (test_batch_filter_logits(st) != 0) return 1;
    if (test_kv_hot_invalidate_range(st) != 0) return 1;
    CK(cudaStreamDestroy(st));
    std::printf("ALL ncx_spec_tree_cuda_test CHECKS PASSED!\n");
    return 0;
}
