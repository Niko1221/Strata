// src/kernels/q4s_parity.cpp - Operator-level GPU parity & graph-capture test for Q4S (.strata S_K) kernels
// (CUDA sm_60..sm_121 and HIP wave32 via hip_compat).
//
// Tests:
//   1. q4s_fwht128 (out-of-place and in-place) vs strata::q4lite::cpu::fwht128 -> 0 ULP.
//   2. q4s_expert_grouped across all 8 S_K codes (1..8), mixed (gu_code, dn_code) groups,
//      sxd_off = 0 (main model) AND sxd_off = -1 (MTP.strata), empty/null groups,
//      permuted ent_dst/ent_tok, device n_groups_dev & strided grid_groups -> 0 ULP.
//   3. CUDA/HIP Graph capture & multi-replay of q4s_fwht128 + q4s_expert_grouped -> 0 ULP.
//   4. q4s_prefill_grouped_host:
//      (a) scalar exact path (small batch & force_exact=true) across all 8 codes -> 0 ULP.
//      (b) large batch (n_entries >= 64) with q4s_prefill_prep_x + Tensor-Core path on CUDA sm_70+
//          (tight FP32 rel-L2 tolerance on TC codes {1,3..8}, 0 ULP on code 2 S2_K; 0 ULP on HIP/sm_60).

#include "strata/core/q4s_header.hpp"
#include "strata/kernels/q4s_expert.hpp"
#include "q4_moe_cpu.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

#define CU_CHECK(call)                                                                                       \
    do {                                                                                                     \
        const cudaError_t _e = (call);                                                                       \
        if (_e != cudaSuccess) {                                                                             \
            std::fprintf(stderr, "q4s_parity CUDA/HIP error at %s:%d: %s\n", __FILE__, __LINE__,             \
                         cudaGetErrorString(_e));                                                            \
            std::exit(1);                                                                                    \
        }                                                                                                    \
    } while (0)

struct SplitMix64 {
    uint64_t s;
    explicit SplitMix64(uint64_t seed) : s(seed) {}
    uint64_t next_u64() {
        uint64_t z = (s += 0x9E3779B97F4A7C15ull);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31);
    }
    uint32_t next_u32() { return static_cast<uint32_t>(next_u64()); }
    float next_f32(float lo, float hi) {
        const double u = static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0);
        return static_cast<float>(lo + (hi - lo) * u);
    }
};

// IEEE-754 float32 -> binary16 (round-to-nearest-even) for synthetic test scales.
uint16_t f32_to_f16(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, 4);
    const uint32_t sign = (u >> 16) & 0x8000u;
    const int exp = static_cast<int>((u >> 23) & 0xFFu) - 127 + 15;
    const uint32_t mant = u & 0x7FFFFFu;
    if (exp <= 0) return static_cast<uint16_t>(sign);
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    const uint32_t half_m = mant >> 13;
    const uint32_t rem = mant & 0x1FFFu;
    uint32_t rounded = (static_cast<uint32_t>(exp) << 10) | half_m;
    if (rem > 0x1000u || (rem == 0x1000u && (half_m & 1u))) ++rounded;
    return static_cast<uint16_t>(sign | rounded);
}

uint32_t ulp_diff(float a, float b) {
    if (std::isnan(a) || std::isnan(b)) return 0xFFFFFFFFu;
    uint32_t ua = 0, ub = 0;
    std::memcpy(&ua, &a, 4);
    std::memcpy(&ub, &b, 4);
    if (a == 0.0f && b == 0.0f) return 0;
    const int32_t ia = (ua & 0x80000000u) ? static_cast<int32_t>(0x80000000u - ua) : static_cast<int32_t>(ua);
    const int32_t ib = (ub & 0x80000000u) ? static_cast<int32_t>(0x80000000u - ub) : static_cast<int32_t>(ub);
    return static_cast<uint32_t>(ia > ib ? (ia - ib) : (ib - ia));
}

void fill_sk_matrix(uint8_t* dst, int rows, int K, int code, SplitMix64& rng) {
    const int nsb = K / 256;
    const int sbb = strata::q4lite::sb_bytes(code);
    for (int r = 0; r < rows; ++r) {
        for (int s = 0; s < nsb; ++s) {
            uint8_t* blk = dst + (static_cast<size_t>(r) * nsb + s) * sbb;
            // FP16 superblock scale D in [0.008, 0.03] (positive or negative)
            const float d_val = (rng.next_u32() & 1u ? 1.0f : -1.0f) * rng.next_f32(0.008f, 0.03f);
            const uint16_t d16 = f32_to_f16(d_val);
            std::memcpy(blk, &d16, 2);
            // 4 sub-block uint8 scales in [32, 255]
            for (int g = 0; g < 4; ++g) blk[2 + g] = static_cast<uint8_t>(32u + (rng.next_u32() % 224u));
            // Codeword payload (bytes 6..sbb-1)
            for (int b = 6; b < sbb; ++b) {
                if (code == 1) {
                    // S1.5 base-3 packing: valid values are 0..242 (3^5 - 1)
                    blk[b] = static_cast<uint8_t>(rng.next_u32() % 243u);
                } else {
                    blk[b] = static_cast<uint8_t>(rng.next_u32() & 0xFFu);
                }
            }
        }
    }
}

struct SynthExpert {
    int gu_code = 0;
    int dn_code = 0;
    bool has_sxd = true;
    std::vector<uint8_t> gpu_blob;       // [256-B Q4sBlobHeader | body]
    std::vector<uint8_t> cpu_ref_body;   // Always has fp16 S_xd[I] prefix (1.0 when !has_sxd) for cpu::expert_forward
    strata::q4lite::cpu::ExpertSlab cpu_slab{};
};

SynthExpert make_expert(int D, int I, int gu_code, int dn_code, bool has_sxd, int expert_id, SplitMix64& rng) {
    SynthExpert ex;
    ex.gu_code = gu_code;
    ex.dn_code = dn_code;
    ex.has_sxd = has_sxd;

    const size_t sxd_bytes = static_cast<size_t>(2 * I);
    const size_t gu_bytes = static_cast<size_t>(2 * I) * (D / 256) * strata::q4lite::sb_bytes(gu_code);
    const size_t dn_bytes = static_cast<size_t>(D) * (I / 256) * strata::q4lite::sb_bytes(dn_code);

    const uint32_t gu_off = has_sxd ? static_cast<uint32_t>(sxd_bytes) : 0u;
    const uint32_t dn_off = static_cast<uint32_t>((gu_off + gu_bytes + 255u) & ~255u);
    const uint32_t body_bytes = static_cast<uint32_t>((dn_off + dn_bytes + 255u) & ~255u);

    ex.gpu_blob.assign(strata::core::kQ4sHeaderBytes + body_bytes, 0);
    const auto hdr = strata::core::make_q4s_blob_header(
        static_cast<uint8_t>(gu_code), static_cast<uint8_t>(dn_code),
        dn_off, body_bytes,
        has_sxd ? 0 : -1, gu_off,
        0u, static_cast<uint32_t>(expert_id));
    std::memcpy(ex.gpu_blob.data(), &hdr, sizeof(hdr));

    uint8_t* body = ex.gpu_blob.data() + strata::core::kQ4sHeaderBytes;
    if (has_sxd) {
        uint16_t* sxd = reinterpret_cast<uint16_t*>(body);
        for (int i = 0; i < I; ++i) sxd[i] = f32_to_f16(rng.next_f32(0.5f, 2.0f));
    }
    fill_sk_matrix(body + gu_off, 2 * I, D, gu_code, rng);
    fill_sk_matrix(body + dn_off, D, I, dn_code, rng);

    // Build CPU reference ExpertSlab (always expects fp16 S_xd[I] at offset 0 and W_gu at 2*I).
    if (has_sxd) {
        ex.cpu_ref_body.assign(body, body + body_bytes);
        ex.cpu_slab.dn_off = dn_off;
    } else {
        const uint32_t ref_dn_off = static_cast<uint32_t>(sxd_bytes + dn_off);
        ex.cpu_ref_body.assign(sxd_bytes + body_bytes, 0);
        uint16_t* sxd = reinterpret_cast<uint16_t*>(ex.cpu_ref_body.data());
        for (int i = 0; i < I; ++i) sxd[i] = 0x3C00u;   // fp16 1.0f
        std::memcpy(ex.cpu_ref_body.data() + sxd_bytes, body, body_bytes);
        ex.cpu_slab.dn_off = ref_dn_off;
    }
    ex.cpu_slab.body = ex.cpu_ref_body.data();
    ex.cpu_slab.gu_code = gu_code;
    ex.cpu_slab.dn_code = dn_code;
    return ex;
}

bool test_fwht128(cudaStream_t stream) {
    SplitMix64 rng(0x123456789ABCDEF0ull);
    const int cases[][2] = {{1, 2048}, {7, 512}, {37, 2048}};
    for (const auto& c : cases) {
        const int M = c[0], K = c[1];
        std::vector<float> hx(static_cast<size_t>(M) * K);
        for (float& v : hx) v = rng.next_f32(-2.0f, 2.0f);

        std::vector<float> ref(hx.size());
        for (int m = 0; m < M; ++m)
            strata::q4lite::cpu::fwht128(hx.data() + static_cast<size_t>(m) * K,
                                         ref.data() + static_cast<size_t>(m) * K, K);

        float *dx = nullptr, *dy = nullptr;
        CU_CHECK(cudaMalloc(&dx, hx.size() * sizeof(float)));
        CU_CHECK(cudaMalloc(&dy, hx.size() * sizeof(float)));
        CU_CHECK(cudaMemcpy(dx, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice));

        // Out-of-place
        strata::kernels::q4s_fwht128(dx, dy, M, K, stream);
        CU_CHECK(cudaStreamSynchronize(stream));
        std::vector<float> got(hx.size());
        CU_CHECK(cudaMemcpy(got.data(), dy, hx.size() * sizeof(float), cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < got.size(); ++i) {
            if (ulp_diff(got[i], ref[i]) != 0) {
                std::fprintf(stderr, "FAIL fwht128 out-of-place M=%d K=%d idx=%zu got=%g ref=%g ulp=%u\n",
                             M, K, i, got[i], ref[i], ulp_diff(got[i], ref[i]));
                cudaFree(dx);
                cudaFree(dy);
                return false;
            }
        }

        // In-place (dx -> dx)
        strata::kernels::q4s_fwht128(dx, dx, M, K, stream);
        CU_CHECK(cudaStreamSynchronize(stream));
        CU_CHECK(cudaMemcpy(got.data(), dx, hx.size() * sizeof(float), cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < got.size(); ++i) {
            if (ulp_diff(got[i], ref[i]) != 0) {
                std::fprintf(stderr, "FAIL fwht128 in-place M=%d K=%d idx=%zu got=%g ref=%g ulp=%u\n",
                             M, K, i, got[i], ref[i], ulp_diff(got[i], ref[i]));
                cudaFree(dx);
                cudaFree(dy);
                return false;
            }
        }
        cudaFree(dx);
        cudaFree(dy);
    }
    std::printf("PASS [1/4] q4s_fwht128 (out-of-place & in-place): 0 ULP\n");
    return true;
}

bool test_grouped_and_graph(cudaStream_t stream) {
    constexpr int D = 2048;
    constexpr int I = 512;
    constexpr int n_tok = 9;
    SplitMix64 rng(0xCAFEBABE00010002ull);

    // Build 10 experts:
    //   0..7: codes (1,2), (2,3), (3,4), (4,5), (5,6), (6,7), (7,8), (8,1) with has_sxd = true
    //   8:    MTP.strata (has_sxd = false, sxd_off = -1, gu_off = 0), codes (4, 6)
    //   9:    MTP.strata (has_sxd = false, sxd_off = -1, gu_off = 0), codes (1, 8)
    std::vector<SynthExpert> experts;
    experts.reserve(10);
    for (int c = 1; c <= 8; ++c) {
        experts.push_back(make_expert(D, I, c, (c % 8) + 1, /*has_sxd=*/true, c - 1, rng));
    }
    experts.push_back(make_expert(D, I, 4, 6, /*has_sxd=*/false, 8, rng));
    experts.push_back(make_expert(D, I, 1, 8, /*has_sxd=*/false, 9, rng));

    // Upload all expert blobs to device
    std::vector<uint8_t*> dev_blobs(experts.size(), nullptr);
    for (size_t i = 0; i < experts.size(); ++i) {
        CU_CHECK(cudaMalloc(&dev_blobs[i], experts[i].gpu_blob.size()));
        CU_CHECK(cudaMemcpy(dev_blobs[i], experts[i].gpu_blob.data(), experts[i].gpu_blob.size(), cudaMemcpyHostToDevice));
    }

    // Build 12 groups: 10 real + 1 empty + 1 nullptr group
    // Entry counts per group exercise 1, 2, 3, 4, 5, 7 entries (4-entry chunks + tails)
    const int grp_counts_per[12] = {1, 2, 3, 4, 5, 7, 2, 4, 3, 5, 0, 2};
    std::vector<unsigned long long> h_grp_ptr(12, 0ull);
    std::vector<int32_t> h_grp_start(13, 0);
    std::vector<int32_t> h_ent_tok;
    std::vector<int32_t> h_ent_dst;
    std::vector<int> ent_expert;
    int total_entries = 0;
    for (int g = 0; g < 12; ++g) {
        if (g < 10) h_grp_ptr[g] = reinterpret_cast<unsigned long long>(dev_blobs[g]);
        else if (g == 10) h_grp_ptr[g] = reinterpret_cast<unsigned long long>(dev_blobs[0]);   // empty group
        else h_grp_ptr[g] = 0ull;                                                              // nullptr group (skipped)
        h_grp_start[g] = total_entries;
        for (int k = 0; k < grp_counts_per[g]; ++k) {
            h_ent_tok.push_back(static_cast<int32_t>((g * 3 + k) % n_tok));
            h_ent_dst.push_back(total_entries);
            ent_expert.push_back(g < 10 ? g : -1);
            ++total_entries;
        }
    }
    h_grp_start[12] = total_entries;
    // Permute ent_dst to verify non-identity scatter
    for (int i = 0; i < total_entries; ++i) h_ent_dst[i] = total_entries - 1 - i;

    unsigned long long* d_grp_ptr = nullptr;
    int32_t *d_grp_start = nullptr, *d_n_groups = nullptr, *d_ent_dst = nullptr, *d_ent_tok = nullptr;
    float *d_x = nullptr, *d_xr = nullptr, *d_out = nullptr;
    void* d_scratch = nullptr;

    CU_CHECK(cudaMalloc(&d_grp_ptr, h_grp_ptr.size() * sizeof(unsigned long long)));
    CU_CHECK(cudaMalloc(&d_grp_start, h_grp_start.size() * sizeof(int32_t)));
    CU_CHECK(cudaMalloc(&d_n_groups, sizeof(int32_t)));
    CU_CHECK(cudaMalloc(&d_ent_dst, h_ent_dst.size() * sizeof(int32_t)));
    CU_CHECK(cudaMalloc(&d_ent_tok, h_ent_tok.size() * sizeof(int32_t)));
    CU_CHECK(cudaMalloc(&d_x, static_cast<size_t>(n_tok) * D * sizeof(float)));
    CU_CHECK(cudaMalloc(&d_xr, static_cast<size_t>(n_tok) * D * sizeof(float)));
    CU_CHECK(cudaMalloc(&d_out, static_cast<size_t>(total_entries) * D * sizeof(float)));
    CU_CHECK(cudaMalloc(&d_scratch, strata::kernels::q4s_expert_scratch_bytes(total_entries, I)));

    const int32_t h_ng = 12;
    CU_CHECK(cudaMemcpy(d_grp_ptr, h_grp_ptr.data(), h_grp_ptr.size() * sizeof(unsigned long long), cudaMemcpyHostToDevice));
    CU_CHECK(cudaMemcpy(d_grp_start, h_grp_start.data(), h_grp_start.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CU_CHECK(cudaMemcpy(d_n_groups, &h_ng, sizeof(int32_t), cudaMemcpyHostToDevice));
    CU_CHECK(cudaMemcpy(d_ent_dst, h_ent_dst.data(), h_ent_dst.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CU_CHECK(cudaMemcpy(d_ent_tok, h_ent_tok.data(), h_ent_tok.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

    auto verify_run = [&](const std::vector<float>& hx, const char* label, const std::vector<float>& got) -> bool {
        std::vector<float> hxr(hx.size());
        for (int t = 0; t < n_tok; ++t)
            strata::q4lite::cpu::fwht128(hx.data() + static_cast<size_t>(t) * D,
                                         hxr.data() + static_cast<size_t>(t) * D, D);
        std::vector<float> ref_row(D);
        uint32_t max_ulp = 0;
        for (int e = 0; e < total_entries; ++e) {
            const int ex_id = ent_expert[e];
            const int dst = h_ent_dst[e];
            if (ex_id < 0) {
                // nullptr group was skipped: output must remain 0.0f
                for (int d = 0; d < D; ++d) {
                    if (got[static_cast<size_t>(dst) * D + d] != 0.0f) {
                        std::fprintf(stderr, "FAIL %s: nullptr group wrote non-zero at dst=%d d=%d\n", label, dst, d);
                        return false;
                    }
                }
                continue;
            }
            const int tok = h_ent_tok[e];
            strata::q4lite::cpu::expert_forward(
                experts[ex_id].cpu_slab, D, I,
                hxr.data() + static_cast<size_t>(tok) * D,
                0.0f, false, false, ref_row.data());
            for (int d = 0; d < D; ++d) {
                const uint32_t u = ulp_diff(got[static_cast<size_t>(dst) * D + d], ref_row[d]);
                if (u > max_ulp) max_ulp = u;
                if (u != 0) {
                    std::fprintf(stderr, "FAIL %s: expert=%d (gu=%d dn=%d sxd=%d) e=%d dst=%d d=%d got=%g ref=%g ulp=%u\n",
                                 label, ex_id, experts[ex_id].gu_code, experts[ex_id].dn_code,
                                 (int) experts[ex_id].has_sxd, e, dst, d,
                                 got[static_cast<size_t>(dst) * D + d], ref_row[d], u);
                    return false;
                }
            }
        }
        std::printf("PASS %s: %d entries across 8 S_K codes + MTP (sxd_off=-1) -> max_ulp=%u\n",
                    label, total_entries, max_ulp);
        return true;
    };

    // Direct launch (with strided grid_groups = 4 to exercise grid.y loop!)
    std::vector<float> hx_a(static_cast<size_t>(n_tok) * D);
    for (float& v : hx_a) v = rng.next_f32(-1.5f, 1.5f);
    CU_CHECK(cudaMemcpy(d_x, hx_a.data(), hx_a.size() * sizeof(float), cudaMemcpyHostToDevice));
    CU_CHECK(cudaMemsetAsync(d_out, 0, static_cast<size_t>(total_entries) * D * sizeof(float), stream));
    strata::kernels::q4s_fwht128(d_x, d_xr, n_tok, D, stream);
    strata::kernels::q4s_expert_grouped(d_grp_ptr, d_grp_start, d_n_groups, d_ent_dst, d_ent_tok,
                                        12, total_entries, d_xr, d_scratch, d_out, D, I, stream, /*grid_groups=*/4);
    CU_CHECK(cudaStreamSynchronize(stream));
    std::vector<float> got(static_cast<size_t>(total_entries) * D);
    CU_CHECK(cudaMemcpy(got.data(), d_out, got.size() * sizeof(float), cudaMemcpyDeviceToHost));
    bool ok = verify_run(hx_a, "[2/4] q4s_expert_grouped direct (all 8 codes + MTP + strided grid)", got);

    // Test 3: CUDA / HIP Graph capture & 2 replays with distinct inputs
    if (ok) {
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        CU_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        strata::kernels::q4s_fwht128(d_x, d_xr, n_tok, D, stream);
        strata::kernels::q4s_expert_grouped(d_grp_ptr, d_grp_start, d_n_groups, d_ent_dst, d_ent_tok,
                                            12, total_entries, d_xr, d_scratch, d_out, D, I, stream, /*grid_groups=*/0);
        CU_CHECK(cudaStreamEndCapture(stream, &graph));
        CU_CHECK(cudaGraphInstantiate(&exec, graph, 0));

        // Replay 1 (hx_a)
        CU_CHECK(cudaMemsetAsync(d_out, 0, got.size() * sizeof(float), stream));
        CU_CHECK(cudaMemcpyAsync(d_x, hx_a.data(), hx_a.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
        CU_CHECK(cudaGraphLaunch(exec, stream));
        CU_CHECK(cudaStreamSynchronize(stream));
        CU_CHECK(cudaMemcpy(got.data(), d_out, got.size() * sizeof(float), cudaMemcpyDeviceToHost));
        ok = verify_run(hx_a, "[3/4] CUDA/HIP Graph replay #1", got);

        // Replay 2 (fresh hx_b)
        if (ok) {
            std::vector<float> hx_b(static_cast<size_t>(n_tok) * D);
            for (float& v : hx_b) v = rng.next_f32(-1.5f, 1.5f);
            CU_CHECK(cudaMemsetAsync(d_out, 0, got.size() * sizeof(float), stream));
            CU_CHECK(cudaMemcpyAsync(d_x, hx_b.data(), hx_b.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
            CU_CHECK(cudaGraphLaunch(exec, stream));
            CU_CHECK(cudaStreamSynchronize(stream));
            CU_CHECK(cudaMemcpy(got.data(), d_out, got.size() * sizeof(float), cudaMemcpyDeviceToHost));
            ok = verify_run(hx_b, "[3/4] CUDA/HIP Graph replay #2 (new input)", got);
        }

        cudaGraphExecDestroy(exec);
        cudaGraphDestroy(graph);
    }

    for (uint8_t* p : dev_blobs) cudaFree(p);
    cudaFree(d_grp_ptr);
    cudaFree(d_grp_start);
    cudaFree(d_n_groups);
    cudaFree(d_ent_dst);
    cudaFree(d_ent_tok);
    cudaFree(d_x);
    cudaFree(d_xr);
    cudaFree(d_out);
    cudaFree(d_scratch);
    return ok;
}

bool test_prefill(cudaStream_t stream) {
    constexpr int D = 2048;
    constexpr int I = 512;
    constexpr int n_tok = 96;
    SplitMix64 rng(0xFEEDFACE12340001ull);

    // 9 experts: all 8 S_K codes (1..8) with S_xd + 1 MTP expert without S_xd
    std::vector<SynthExpert> experts;
    experts.reserve(9);
    for (int c = 1; c <= 8; ++c) {
        experts.push_back(make_expert(D, I, c, (c % 8) + 1, /*has_sxd=*/true, c - 1, rng));
    }
    experts.push_back(make_expert(D, I, 5, 3, /*has_sxd=*/false, 8, rng));

    std::vector<uint8_t*> dev_blobs(experts.size(), nullptr);
    std::vector<uint64_t> h_ptr(experts.size(), 0ull);
    uint32_t gu_mask = 0, dn_mask = 0;
    for (size_t i = 0; i < experts.size(); ++i) {
        CU_CHECK(cudaMalloc(&dev_blobs[i], experts[i].gpu_blob.size()));
        CU_CHECK(cudaMemcpy(dev_blobs[i], experts[i].gpu_blob.data(), experts[i].gpu_blob.size(), cudaMemcpyHostToDevice));
        h_ptr[i] = reinterpret_cast<uint64_t>(dev_blobs[i]);
        gu_mask |= (1u << experts[i].gu_code);
        dn_mask |= (1u << experts[i].dn_code);
    }

    // 18 entries per expert -> 162 total entries (>= 32 so TC engages on sm_70+!)
    constexpr int kPerExp = 18;
    const int n_groups = static_cast<int>(experts.size());
    const int n_entries = n_groups * kPerExp;
    std::vector<int32_t> h_start(n_groups + 1, 0);
    std::vector<int32_t> h_tok(n_entries);
    for (int g = 0; g < n_groups; ++g) {
        h_start[g] = g * kPerExp;
        for (int k = 0; k < kPerExp; ++k) h_tok[g * kPerExp + k] = (g * 7 + k * 5) % n_tok;
    }
    h_start[n_groups] = n_entries;

    std::vector<float> hx(static_cast<size_t>(n_tok) * D);
    for (float& v : hx) v = rng.next_f32(-1.2f, 1.2f);
    std::vector<float> hxr(hx.size());
    for (int t = 0; t < n_tok; ++t)
        strata::q4lite::cpu::fwht128(hx.data() + static_cast<size_t>(t) * D,
                                     hxr.data() + static_cast<size_t>(t) * D, D);

    // Compute CPU reference for all n_entries
    std::vector<float> ref(static_cast<size_t>(n_entries) * D);
    for (int g = 0; g < n_groups; ++g) {
        for (int k = 0; k < kPerExp; ++k) {
            const int e = g * kPerExp + k;
            const int tok = h_tok[e];
            strata::q4lite::cpu::expert_forward(
                experts[g].cpu_slab, D, I,
                hxr.data() + static_cast<size_t>(tok) * D,
                0.0f, false, false, ref.data() + static_cast<size_t>(e) * D);
        }
    }

    int32_t* d_tok = nullptr;
    float *d_x = nullptr, *d_xr = nullptr, *d_gu = nullptr, *d_act = nullptr, *d_out = nullptr;
    CU_CHECK(cudaMalloc(&d_tok, h_tok.size() * sizeof(int32_t)));
    CU_CHECK(cudaMalloc(&d_x, hx.size() * sizeof(float)));
    CU_CHECK(cudaMalloc(&d_xr, hx.size() * sizeof(float)));
    CU_CHECK(cudaMalloc(&d_gu, static_cast<size_t>(n_entries) * 2 * I * sizeof(float)));
    CU_CHECK(cudaMalloc(&d_act, static_cast<size_t>(n_entries) * I * sizeof(float)));
    CU_CHECK(cudaMalloc(&d_out, static_cast<size_t>(n_entries) * D * sizeof(float)));

    CU_CHECK(cudaMemcpy(d_tok, h_tok.data(), h_tok.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CU_CHECK(cudaMemcpy(d_x, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice));

    strata::kernels::q4s_fwht128(d_x, d_xr, n_tok, D, stream);
    strata::kernels::q4s_prefill_prep_x(d_xr, n_tok, D, stream);

    // 4a: force_exact = true (scalar tile-grouped fallback across all 8 codes + MTP -> 0 ULP)
    CU_CHECK(cudaMemsetAsync(d_out, 0, ref.size() * sizeof(float), stream));
    strata::kernels::q4s_prefill_grouped_host(
        h_ptr.data(), h_start.data(), nullptr, d_tok,
        n_groups, n_entries, n_tok, d_xr, d_gu, d_act, d_out,
        D, I, stream, gu_mask, dn_mask, /*prep_x=*/false, /*force_exact=*/true);
    CU_CHECK(cudaStreamSynchronize(stream));

    std::vector<float> got(ref.size());
    CU_CHECK(cudaMemcpy(got.data(), d_out, got.size() * sizeof(float), cudaMemcpyDeviceToHost));
    bool ok = true;
    for (int g = 0; g < n_groups && ok; ++g) {
        for (int k = 0; k < kPerExp && ok; ++k) {
            const int e = g * kPerExp + k;
            for (int d = 0; d < D; ++d) {
                const size_t idx = static_cast<size_t>(e) * D + d;
                const uint32_t u = ulp_diff(got[idx], ref[idx]);
                if (u != 0) {
                    std::fprintf(stderr, "FAIL [4a] prefill scalar exact g=%d (gu=%d dn=%d sxd=%d) e=%d d=%d got=%g ref=%g ulp=%u\n",
                                 g, experts[g].gu_code, experts[g].dn_code, (int) experts[g].has_sxd,
                                 e, d, got[idx], ref[idx], u);
                    ok = false;
                    break;
                }
            }
        }
    }
    if (ok) std::printf("PASS [4a/4] q4s_prefill_grouped_host scalar exact (%d entries, all 8 codes + MTP): 0 ULP\n", n_entries);

    // 4b: default fast path (CUDA sm_70+ FP16 hi+lo Tensor Core for {1,3..8}, scalar 0-ULP for code 2 / HIP / sm_60)
    if (ok) {
        CU_CHECK(cudaMemsetAsync(d_out, 0, ref.size() * sizeof(float), stream));
        strata::kernels::q4s_prefill_grouped_host(
            h_ptr.data(), h_start.data(), nullptr, d_tok,
            n_groups, n_entries, n_tok, d_xr, d_gu, d_act, d_out,
            D, I, stream, gu_mask, dn_mask, /*prep_x=*/false, /*force_exact=*/false);
        CU_CHECK(cudaStreamSynchronize(stream));
        CU_CHECK(cudaMemcpy(got.data(), d_out, got.size() * sizeof(float), cudaMemcpyDeviceToHost));

        const bool tc_on = strata::kernels::q4s_prefill_tc_available();
        double max_rel_l2 = 0.0;
        double max_abs = 0.0;
        for (int g = 0; g < n_groups && ok; ++g) {
            const bool exact_expected = !tc_on || (experts[g].gu_code == 2 && experts[g].dn_code == 2);
            double num = 0.0, den = 0.0;
            uint32_t grp_ulp = 0;
            for (int k = 0; k < kPerExp; ++k) {
                const int e = g * kPerExp + k;
                for (int d = 0; d < D; ++d) {
                    const size_t idx = static_cast<size_t>(e) * D + d;
                    const double diff = static_cast<double>(got[idx]) - static_cast<double>(ref[idx]);
                    num += diff * diff;
                    den += static_cast<double>(ref[idx]) * static_cast<double>(ref[idx]);
                    const double ad = std::fabs(diff);
                    if (ad > max_abs) max_abs = ad;
                    const uint32_t u = ulp_diff(got[idx], ref[idx]);
                    if (u > grp_ulp) grp_ulp = u;
                }
            }
            const double rel_l2 = den > 0.0 ? std::sqrt(num / den) : std::sqrt(num);
            if (rel_l2 > max_rel_l2) max_rel_l2 = rel_l2;
            if (exact_expected && grp_ulp != 0) {
                std::fprintf(stderr, "FAIL [4b] prefill expected 0 ULP on g=%d (gu=%d dn=%d), got max_ulp=%u\n",
                             g, experts[g].gu_code, experts[g].dn_code, grp_ulp);
                ok = false;
            } else if (!exact_expected && !(rel_l2 <= 5e-4)) {
                std::fprintf(stderr, "FAIL [4b] prefill TC tolerance exceeded on g=%d (gu=%d dn=%d): rel_l2=%.3e\n",
                             g, experts[g].gu_code, experts[g].dn_code, rel_l2);
                ok = false;
            }
        }
        if (ok) {
            std::printf("PASS [4b/4] q4s_prefill_grouped_host %s (%d entries): max_rel_l2=%.3e max_abs=%.3e\n",
                        tc_on ? "Tensor-Core sm_70+" : "scalar fallback (HIP/sm_60)",
                        n_entries, max_rel_l2, max_abs);
        }
    }

    for (uint8_t* p : dev_blobs) cudaFree(p);
    cudaFree(d_tok);
    cudaFree(d_x);
    cudaFree(d_xr);
    cudaFree(d_gu);
    cudaFree(d_act);
    cudaFree(d_out);
    return ok;
}

}  // namespace

int main() {
    int ndev = 0;
    const cudaError_t e = cudaGetDeviceCount(&ndev);
    if (e != cudaSuccess || ndev <= 0) {
        std::fprintf(stderr, "q4s_parity: no CUDA/HIP device available (skipping with 77)\n");
        return 77;
    }
    CU_CHECK(cudaSetDevice(0));
    if (!strata::kernels::q4s_init(0)) {
        std::fprintf(stderr, "q4s_parity: q4s_init failed\n");
        return 1;
    }

    cudaStream_t stream = nullptr;
    CU_CHECK(cudaStreamCreate(&stream));

    bool ok = true;
    ok = ok && test_fwht128(stream);
    ok = ok && test_grouped_and_graph(stream);
    ok = ok && test_prefill(stream);

    CU_CHECK(cudaStreamDestroy(stream));
    return ok ? 0 : 1;
}
