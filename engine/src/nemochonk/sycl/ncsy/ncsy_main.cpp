// ncsy_main.cpp - driver of the Intel SYCL NemoChonk engine: greedy generation, logit dumps for golden/KL, speed rows.
//   ncsy --pack P.strata --idx P.idx --prompts prompts.txt --gen N [--dump out.bin] [--chunk 1024] [--ctx 32768] [--pool-gib X] [--prof]
//   ncsy --pack ... --bench-prefill 4096 [--bench-decode 64]
// prompts.txt: one prompt per line: "<name> <id> <id> ..."
#include "ncsy_engine.hpp"
#include "ncsy_xmx.hpp"
#include "ncsy_xmx_i8.hpp"
#include "ncsy_serve.hpp"
#include "../../ncx/ncx_pack.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>

using namespace ncsy;

static void topk64(const float* l, int V, int32_t* ids, float* vals, float* lse) {
    std::vector<int> ix(V);
    std::iota(ix.begin(), ix.end(), 0);
    std::partial_sort(ix.begin(), ix.begin() + 64, ix.end(), [&](int a, int b) { return l[a] > l[b] || (l[a] == l[b] && a < b); });
    float m = l[ix[0]];
    double s = 0;
    for (int i = 0; i < V; ++i) s += std::exp(static_cast<double>(l[i] - m));
    *lse = m + static_cast<float>(std::log(s));
    for (int i = 0; i < 64; ++i) { ids[i] = ix[i]; vals[i] = l[ix[i]]; }
}

// unit check of all 10 GGUF SOA-16 + 6 lossless R4_SOA16 ESIMD kernels & AVX2 CPU kernels against scalar exact reference + bit-exact M=1 vs M=4 parity!
static int selftest_iq() {
    sycl::queue q(sycl::gpu_selector_v, sycl::property_list{sycl::property::queue::in_order()});
    IqTables tbl = iq_alloc_tables(q);
    CpuMoeTables cpuT;
    cpuT.build(nullptr);
    const bool has_avx2 = cpu_supports_avx2();
    std::printf("[selftest-iq] device=%s avx2=%d\n", q.get_device().get_info<sycl::info::device::name>().c_str(), has_avx2 ? 1 : 0);

    const int K = 768;
    const int N_list[] = {64, 24};
    int bad = 0;
    uint32_t rng = 0x12345678u;
    auto next_u32 = [&]() { rng = rng * 1664525u + 1013904223u; return rng; };

    const int wire_codes[] = {C_IQ1_S, C_IQ1_M, C_IQ2_XXS, C_IQ2_XS, C_IQ2_S, C_IQ3_XXS, C_IQ3_S, C_IQ4_XS, C_Q4_K, C_Q8_0};
    const char* wire_names[] = {"IQ1_S", "IQ1_M", "IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ3_XXS", "IQ3_S", "IQ4_XS", "Q4_K", "Q8_0"};

    Q81Blk* qraw = sycl::malloc_device<Q81Blk>(64 * (K / 32), q);
    Q81Tile8* qt8 = sycl::malloc_device<Q81Tile8>(8 * (K / 32), q);
    Q81Tile8Split* qsp8 = sycl::malloc_device<Q81Tile8Split>(8 * (K / 32), q);
    float* xd = sycl::malloc_device<float>(32 * K, q);
    float* yd1 = sycl::malloc_device<float>(32 * 64, q);
    float* yd4 = sycl::malloc_device<float>(32 * 64, q);
    float* yd8 = sycl::malloc_device<float>(32 * 64, q);
    float* yd32 = sycl::malloc_device<float>(32 * 64, q);

    std::vector<float> hx(32 * K);
    for (auto& v : hx) v = (static_cast<int>(next_u32() >> 20) % 2000 - 1000) * 0.001f;
    q.memcpy(xd, hx.data(), hx.size() * 4).wait();

    for (int ci = 0; ci < 10; ++ci) {
        const int wc = wire_codes[ci];
        for (int N : N_list) {
            const size_t wb_wire = iq_mat_bytes(wc, static_cast<size_t>(N), static_cast<size_t>(K));
            std::vector<uint8_t> hw(wb_wire);
            for (auto& b : hw) b = static_cast<uint8_t>(next_u32() >> 24);
            // Set valid finite FP16 super-scales so random bytes never produce NaN/Inf
            const int sbb = iq_sb_bytes(wc);
            const int nsb = K >> 8;
            for (int r = 0; r < N; ++r) {
                for (int s = 0; s < nsb; ++s) {
                    uint8_t* blk = hw.data() + (static_cast<size_t>(r) * nsb + s) * sbb;
                    if (wc == C_IQ1_M) {
                        // fp16 0x3000 = 0.125 across top nibbles of s0..s3
                        blk[49] = (blk[49] & 0x0Fu) | 0x00u;
                        blk[51] = (blk[51] & 0x0Fu) | 0x00u;
                        blk[53] = (blk[53] & 0x0Fu) | 0x00u;
                        blk[55] = (blk[55] & 0x0Fu) | 0x30u;
                    } else if (wc == C_Q8_0) {
                        for (int ib = 0; ib < 8; ++ib) { blk[ib * 34] = 0x00; blk[ib * 34 + 1] = 0x30; }
                    } else {
                        blk[0] = 0x00; blk[1] = 0x30;
                        if (wc == C_Q4_K) { blk[2] = 0x00; blk[3] = 0x2C; }
                    }
                }
            }

            // Scalar reference & AVX2 check on M=1
            std::vector<float> ref(static_cast<size_t>(N)), avx(static_cast<size_t>(N));
            cpu_rows_dot_scalar(cpuT, wc, hw.data(), N, K, 0, N, hx.data(), ref.data(), nullptr, -1, nullptr);
            cpu_rows_dot_avx2(cpuT, wc, hw.data(), N, K, 0, N, hx.data(), avx.data(), nullptr, -1, nullptr);
            double avx_err = 0.0, ref_rms = 0.0;
            for (int r = 0; r < N; ++r) {
                avx_err = std::max(avx_err, std::fabs(static_cast<double>(ref[r] - avx[r])));
                ref_rms += static_cast<double>(ref[r]) * ref[r];
            }
            ref_rms = std::sqrt(ref_rms / N) + 1e-12;

            // Test SOA-16 + optional R4_SOA16 on GPU
            int gpu_codes[2] = {soa_code_for(wc), r4_code_for(wc)};
            const char* tags[2] = {"SOA16", "R4"};
            for (int gi = 0; gi < 2; ++gi) {
                const int gc = gpu_codes[gi];
                if (gc < 0) continue;
                const size_t wb_g = iq_mat_bytes(gc, static_cast<size_t>(N), static_cast<size_t>(K));
                std::vector<uint8_t> hg(wb_g, 0);
                if (is_r4_soa(gc)) iq_repack_mat_r4_soa16(wc, hw.data(), N, K, hg.data(), 1);
                else iq_transpose_mat_soa16(wc, hw.data(), N, K, hg.data(), 1);
                uint8_t* wd = sycl::malloc_device<uint8_t>(wb_g, q);
                q.memcpy(wd, hg.data(), wb_g).wait();

                iq_quant_x(q, xd, 1, K, qraw, nullptr, nullptr);
                iq_esimd_dense(q, gc, wd, N, K, 1, qraw, nullptr, nullptr, yd1, tbl);
                iq_quant_x(q, xd, 4, K, qraw, qt8, qsp8);
                iq_esimd_dense(q, gc, wd, N, K, 4, qraw, qt8, qsp8, yd4, tbl);
                iq_quant_x(q, xd, 8, K, qraw, qt8, qsp8);
                iq_esimd_dense(q, gc, wd, N, K, 8, qraw, qt8, qsp8, yd8, tbl);
                iq_quant_x(q, xd, 32, K, qraw, qt8, qsp8);
                iq_esimd_dense(q, gc, wd, N, K, 32, qraw, qt8, qsp8, yd32, tbl);
                q.wait();

                std::vector<float> y1h(static_cast<size_t>(N)), y4h(static_cast<size_t>(N)), y8h(static_cast<size_t>(N)), y32h(static_cast<size_t>(N));
                q.memcpy(y1h.data(), yd1, static_cast<size_t>(N) * 4).wait();
                q.memcpy(y4h.data(), yd4, static_cast<size_t>(N) * 4).wait();
                q.memcpy(y8h.data(), yd8, static_cast<size_t>(N) * 4).wait();
                q.memcpy(y32h.data(), yd32, static_cast<size_t>(N) * 4).wait();
                sycl::free(wd, q);

                double err1 = 0.0, d14 = 0.0, d18 = 0.0, d132 = 0.0;
                for (int r = 0; r < N; ++r) {
                    err1 += static_cast<double>(y1h[r] - ref[r]) * (y1h[r] - ref[r]);
                    d14 = std::max(d14, std::fabs(static_cast<double>(y1h[r] - y4h[r])));
                    d18 = std::max(d18, std::fabs(static_cast<double>(y1h[r] - y8h[r])));
                    d132 = std::max(d132, std::fabs(static_cast<double>(y1h[r] - y32h[r])));
                }
                const double rel_rms = std::sqrt(err1 / N) / ref_rms;
                const bool ok = (rel_rms < 0.015) && (d14 == 0.0) && (d18 == 0.0) && (d132 < 1e-4 * ref_rms + 1e-5) && (avx_err < 1e-4 * ref_rms + 1e-5);
                if (!ok) ++bad;
                std::printf("  %-7s %-5s N=%2d: rel_rms=%.4g  M1-M4=%.1g  M1-M8=%.1g  M1-M32=%.2g  avx2_err=%.2g  %s\n",
                            wire_names[ci], tags[gi], N, rel_rms, d14, d18, d132, avx_err, ok ? "OK" : "FAIL");
            }
        }
    }

    // Verify DMTP-5 proxy head decoders (iq_soa16_dec32_lm & iq_soa16_lane_dot_sb) for C_R4_IQ3S and C_SOA_IQ3_S (K=3072)
    {
        constexpr int KP = 3072, NP = 32;
        std::vector<uint8_t> hw3(iq_mat_bytes(C_IQ3_S, NP, KP));
        for (auto& b : hw3) b = static_cast<uint8_t>(next_u32() >> 24);
        for (int r = 0; r < NP; ++r)
            for (int s = 0; s < KP / 256; ++s) {
                uint8_t* blk = hw3.data() + (static_cast<size_t>(r) * (KP / 256) + s) * 110u;
                blk[0] = 0x00; blk[1] = 0x30;
            }
        std::vector<float> xp(KP);
        for (auto& v : xp) v = (static_cast<int>(next_u32() >> 20) % 2000 - 1000) * 0.001f;
        std::vector<float> ref3(NP);
        cpu_rows_dot_scalar(cpuT, C_IQ3_S, hw3.data(), NP, KP, 0, NP, xp.data(), ref3.data(), nullptr, -1, nullptr);
        const IqHostTables& ht = iq_host_tables();
        const int codes3[2] = {C_R4_IQ3S, C_SOA_IQ3_S};
        const char* names3[2] = {"R4_IQ3S", "SOA_IQ3S"};
        for (int ci = 0; ci < 2; ++ci) {
            const int c = codes3[ci];
            std::vector<uint8_t> hg(iq_mat_bytes(c, NP, KP), 0);
            if (is_r4_soa(c)) iq_repack_mat_r4_soa16(C_IQ3_S, hw3.data(), NP, KP, hg.data(), 1);
            else iq_transpose_mat_soa16(C_IQ3_S, hw3.data(), NP, KP, hg.data(), 1);
            double max_dec_err = 0.0, max_dot_err = 0.0, ref_rms3 = 0.0;
            for (int r = 0; r < NP; ++r) {
                double d_dec = 0.0, d_dot = 0.0;
                for (int g = 0; g < KP / 32; ++g) {
                    float w32[32];
                    iq_soa16_dec32_lm(c, hg.data(), KP, r, g, w32, ht.iq3s_grid);
                    for (int j = 0; j < 32; ++j) d_dec += static_cast<double>(w32[j]) * xp[g * 32 + j];
                }
                for (int sb = 0; sb < KP / 256; ++sb)
                    for (int l = 0; l < 16; ++l)
                        d_dot += static_cast<double>(iq_soa16_lane_dot_sb(c, hg.data(), KP, r, sb, l, xp.data() + sb * 256, ht.iq3s_grid));
                max_dec_err = std::max(max_dec_err, std::fabs(d_dec - ref3[r]));
                max_dot_err = std::max(max_dot_err, std::fabs(d_dot - ref3[r]));
                ref_rms3 += static_cast<double>(ref3[r]) * ref3[r];
            }
            ref_rms3 = std::sqrt(ref_rms3 / NP) + 1e-12;
            const bool ok3 = (max_dec_err < 1e-4 * ref_rms3 + 1e-5) && (max_dot_err < 1e-4 * ref_rms3 + 1e-5);
            if (!ok3) ++bad;
            std::printf("  DMTP-proxy %-8s: dec_err=%.2g  dot_err=%.2g  %s\n", names3[ci], max_dec_err, max_dot_err, ok3 ? "OK" : "FAIL");
        }
    }

    sycl::free(qraw, q); sycl::free(qt8, q); sycl::free(qsp8, q);
    sycl::free(xd, q); sycl::free(yd1, q); sycl::free(yd4, q); sycl::free(yd8, q); sycl::free(yd32, q);
    if (tbl.arena) sycl::free(tbl.arena, q);
    std::printf("SELFTEST-IQ %s (failures=%d)\n", bad == 0 ? "PASS" : "FAIL", bad);
    return bad;
}

// unit check of Wave-3 xe2_splitk_narrow_gemv (gemm2_jobs) across all 8 formats on real NemoChonk narrow projection shapes
// (DSA {4096, 256, 256, 128} x 3072 + non-16-aligned GDP {72, 24} x 3072): scalar accuracy + bit-exact M=1 vs M=4 vs M=8 parity!
static int selftest_gemm2_jobs() {
    auto props = Engine::make_qprops();
    sycl::queue q(sycl::gpu_selector_v, props);
    sycl::queue qc(q.get_context(), q.get_device(), props);
    Xe2State xe2{};
    xe2.init(q, 64, true, true);
    CpuMoeTables cpuT;
    cpuT.build(nullptr);
    std::printf("[selftest-gemm2-jobs] device=%s xe_cores=%d\n",
                q.get_device().get_info<sycl::info::device::name>().c_str(), xe2.xe_cores);

    const int K = 3072;
    const int dsa_N[4] = {4096, 256, 256, 128};
    const int wire_codes[8] = {C_IQ2_XXS, C_IQ2_XS, C_IQ2_S, C_IQ3_XXS, C_IQ3_S, C_IQ4_XS, C_Q4_K, C_Q8_0};
    const char* wire_names[8] = {"IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ3_XXS", "IQ3_S", "IQ4_XS", "Q4_K", "Q8_0"};
    int bad = 0;
    uint32_t rng = 0x2468ACE1u;
    auto next_u32 = [&]() { rng = rng * 1664525u + 1013904223u; return rng; };

    auto fill_valid_wire = [&](int wc, int N, std::vector<uint8_t>& hw) {
        hw.resize(iq_mat_bytes(wc, static_cast<size_t>(N), static_cast<size_t>(K)));
        for (auto& b : hw) b = static_cast<uint8_t>(next_u32() >> 24);
        const int sbb = iq_sb_bytes(wc);
        const int nsb = K >> 8;
        for (int r = 0; r < N; ++r) {
            for (int s = 0; s < nsb; ++s) {
                uint8_t* blk = hw.data() + (static_cast<size_t>(r) * nsb + s) * sbb;
                if (wc == C_Q8_0) {
                    for (int ib = 0; ib < 8; ++ib) { blk[ib * 34] = 0x00; blk[ib * 34 + 1] = 0x30; }
                } else {
                    blk[0] = 0x00; blk[1] = 0x30;
                    if (wc == C_Q4_K) { blk[2] = 0x00; blk[3] = 0x2C; }
                }
            }
        }
    };

    const int M_max = 32;
    std::vector<float> hx(static_cast<size_t>(M_max) * K);
    for (auto& v : hx) v = (static_cast<int>(next_u32() >> 20) % 2000 - 1000) * 0.001f;
    float* xd = sycl::malloc_device<float>(hx.size(), q);
    q.memcpy(xd, hx.data(), hx.size() * sizeof(float)).wait();

    auto run_group_test = [&](const char* label, int wc, const int* Ns, int nj) {
        const int xc = xe2_jobs_code_for(wc);
        std::vector<std::vector<uint8_t>> hw(static_cast<size_t>(nj));
        std::vector<std::vector<float>> ref(static_cast<size_t>(nj));
        std::vector<uint8_t*> wd(static_cast<size_t>(nj), nullptr);
        std::vector<float*> yd1(static_cast<size_t>(nj), nullptr), yd4(static_cast<size_t>(nj), nullptr);
        std::vector<float*> yd8(static_cast<size_t>(nj), nullptr), yd32(static_cast<size_t>(nj), nullptr);
        Xe2State::JobSpec sp1[Xe2State::kMaxFusedJobs]{}, sp4[Xe2State::kMaxFusedJobs]{};
        Xe2State::JobSpec sp8[Xe2State::kMaxFusedJobs]{}, sp32[Xe2State::kMaxFusedJobs]{};

        for (int j = 0; j < nj; ++j) {
            fill_valid_wire(wc, Ns[j], hw[j]);
            ref[j].resize(static_cast<size_t>(Ns[j]));
            cpu_rows_dot_scalar(cpuT, wc, hw[j].data(), Ns[j], K, 0, Ns[j], hx.data(), ref[j].data(), nullptr, -1, nullptr);
            const size_t pb = Xe2State::iq_packed_bytes(xc, Ns[j], K);
            std::vector<uint8_t> hp(pb, 0);
            xe2.iq_pack_weights(xc, hw[j].data(), hp.data(), Ns[j], K, 4);
            wd[j] = sycl::aligned_alloc_device<uint8_t>(64, pb, q);
            q.memcpy(wd[j], hp.data(), pb);
            yd1[j]  = sycl::malloc_device<float>(static_cast<size_t>(1) * Ns[j], q);
            yd4[j]  = sycl::malloc_device<float>(static_cast<size_t>(4) * Ns[j], q);
            yd8[j]  = sycl::malloc_device<float>(static_cast<size_t>(8) * Ns[j], q);
            yd32[j] = sycl::malloc_device<float>(static_cast<size_t>(32) * Ns[j], q);
            sp1[j]  = Xe2State::JobSpec{wd[j], yd1[j],  Ns[j]};
            sp4[j]  = Xe2State::JobSpec{wd[j], yd4[j],  Ns[j]};
            sp8[j]  = Xe2State::JobSpec{wd[j], yd8[j],  Ns[j]};
            sp32[j] = Xe2State::JobSpec{wd[j], yd32[j], Ns[j]};
        }
        q.wait();

        const bool ok_run = xe2.gemm2_jobs_run(q, qc, xc, sp1, nj, xd, 1, K) &&
                            xe2.gemm2_jobs_run(q, qc, xc, sp4, nj, xd, 4, K) &&
                            xe2.gemm2_jobs_run(q, qc, xc, sp8, nj, xd, 8, K) &&
                            xe2.gemm2_jobs_run(q, qc, xc, sp32, nj, xd, 32, K);
        q.wait();

        double max_rel = 0.0, max_d14 = 0.0, max_d18 = 0.0, max_d132 = 0.0, max_ref_rms = 0.0;
        for (int j = 0; j < nj; ++j) {
            const int N = Ns[j];
            std::vector<float> y1h(N), y4h(N), y8h(N), y32h(N);
            q.memcpy(y1h.data(), yd1[j], static_cast<size_t>(N) * 4);
            q.memcpy(y4h.data(), yd4[j], static_cast<size_t>(N) * 4);
            q.memcpy(y8h.data(), yd8[j], static_cast<size_t>(N) * 4);
            q.memcpy(y32h.data(), yd32[j], static_cast<size_t>(N) * 4);
            q.wait();
            double e2 = 0.0, r2 = 0.0;
            for (int r = 0; r < N; ++r) {
                e2 += static_cast<double>(y1h[r] - ref[j][r]) * (y1h[r] - ref[j][r]);
                r2 += static_cast<double>(ref[j][r]) * ref[j][r];
                max_d14  = std::max(max_d14,  std::fabs(static_cast<double>(y1h[r] - y4h[r])));
                max_d18  = std::max(max_d18,  std::fabs(static_cast<double>(y1h[r] - y8h[r])));
                max_d132 = std::max(max_d132, std::fabs(static_cast<double>(y1h[r] - y32h[r])));
            }
            const double rrms = std::sqrt(r2 / N) + 1e-12;
            max_ref_rms = std::max(max_ref_rms, rrms);
            max_rel = std::max(max_rel, std::sqrt(e2 / N) / rrms);
            sycl::free(wd[j], q); sycl::free(yd1[j], q); sycl::free(yd4[j], q); sycl::free(yd8[j], q); sycl::free(yd32[j], q);
        }
        const bool ok = ok_run && (max_rel < 0.015) && (max_d14 == 0.0) && (max_d18 == 0.0) && (max_d132 < 1e-3 * max_ref_rms + 1e-4);
        if (!ok) ++bad;
        std::printf("  %-14s nj=%d: max_rel_rms=%.4g  M1-M4=%.1g  M1-M8=%.1g  M1-M32=%.2g  %s\n",
                    label, nj, max_rel, max_d14, max_d18, max_d132, ok ? "OK" : "FAIL");
    };

    for (int ci = 0; ci < 8; ++ci) run_group_test(wire_names[ci], wire_codes[ci], dsa_N, 4);
    const int gdp_tail_N[2] = {72, 24};
    run_group_test("Q8_0_tail72_24", C_Q8_0, gdp_tail_N, 2);

    sycl::free(xd, q);
    xe2.free_all(q);
    std::printf("SELFTEST-GEMM2-JOBS %s (failures=%d)\n", bad == 0 ? "PASS" : "FAIL", bad);
    return bad;
}

// unit check of --kv-resident (host-pinned USM + Sink/Recent-Ring VRAM window + bulk unstage_to_host + rewind_ring)
// AND --kv-grow (chunked grow/shrink) against flat VRAM BF16 KV reference -> 0.0 bit-exact diff!
static int selftest_kv() {
    sycl::queue q(sycl::gpu_selector_v, Engine::make_qprops());
    std::printf("[selftest-kv] device=%s\n", q.get_device().get_info<sycl::info::device::name>().c_str());
    int bad = 0;

    // 1. Planner & host pin ceiling checks
    const uint64_t pin_cap = kv_host_pin_ceiling_bytes();
    const KvStreamDecision p_exp = kv_stream_plan(12.0, 131072, 8, false, 32ull << 30, 1024, -1, true);
    const KvStreamDecision p_off = kv_stream_plan(12.0, 131072, 8, false, 32ull << 30, 0, -1, true);
    const KvStreamDecision p_uma = kv_stream_plan(12.0, 131072, 8, true,  32ull << 30, -1, -1, true);
    const KvGrowDecision   g_exp = kv_grow_plan(32.0, 131072, 8, false, 1);
    const KvGrowDecision   g_off = kv_grow_plan(32.0, 131072, 8, false, 0);
    const KvGrowDecision   g_str = kv_grow_plan(32.0, 131072, 8, true, 1);
    const bool plan_ok = (pin_cap > 0) && p_exp.enabled && (p_exp.resident_cells == kKvResidentMinCells) &&
                         !p_off.enabled && !p_uma.enabled && g_exp.enabled && (g_exp.init_cells == kKvGrowMinCells) &&
                         !g_off.enabled && !g_str.enabled;
    if (!plan_ok) ++bad;
    std::printf("  planner: pin_cap=%.2f GiB floor=%d off=%d uma=%d grow=%d/%d  %s\n",
                static_cast<double>(pin_cap) / 1073741824.0, p_exp.resident_cells,
                p_off.enabled ? 1 : 0, p_uma.enabled ? 1 : 0, g_exp.enabled ? 1 : 0, g_off.enabled ? 1 : 0,
                plan_ok ? "OK" : "FAIL");

    // 2. End-to-end GPU parity: flat VRAM KV vs KvStreamLayer (res=4096, ctx=10240) + KvStreamStage
    constexpr int CTX = 10240;
    constexpr int RES = 4096;
    uint32_t rng = 0x55AA1337u;
    auto next_f = [&]() { rng = rng * 1664525u + 1013904223u; return (static_cast<int>(rng >> 20) % 2000 - 1000) * 0.002f; };

    std::vector<float> h_k(static_cast<size_t>(CTX) * 256), h_v(static_cast<size_t>(CTX) * 256), h_ik(static_cast<size_t>(CTX) * 128);
    for (auto& x : h_k) x = next_f();
    for (auto& x : h_v) x = next_f();
    for (auto& x : h_ik) x = next_f();

    float* d_k_f32  = sycl::malloc_device<float>(static_cast<size_t>(CTX) * 256, q);
    float* d_v_f32  = sycl::malloc_device<float>(static_cast<size_t>(CTX) * 256, q);
    float* d_ik_f32 = sycl::malloc_device<float>(static_cast<size_t>(CTX) * 128, q);
    q.memcpy(d_k_f32,  h_k.data(),  h_k.size() * 4);
    q.memcpy(d_v_f32,  h_v.data(),  h_v.size() * 4);
    q.memcpy(d_ik_f32, h_ik.data(), h_ik.size() * 4);

    uint16_t* flat_k  = sycl::aligned_alloc_device<uint16_t>(64, static_cast<size_t>(CTX) * 256, q);
    uint16_t* flat_v  = sycl::aligned_alloc_device<uint16_t>(64, static_cast<size_t>(CTX) * 256, q);
    uint16_t* flat_ik = sycl::aligned_alloc_device<uint16_t>(64, static_cast<size_t>(CTX) * 128, q);
    f32_to_bf16(q, d_k_f32,  flat_k,  static_cast<size_t>(CTX) * 256);
    f32_to_bf16(q, d_v_f32,  flat_v,  static_cast<size_t>(CTX) * 256);
    f32_to_bf16(q, d_ik_f32, flat_ik, static_cast<size_t>(CTX) * 128);
    q.wait();

    KvStreamLayer ks{};
    KvStreamStage stg{};
    size_t vram_b = 0, host_b = 0;
    if (!ks.init_vram(q, CTX, RES, &vram_b) || !stg.init(q, 2048, &vram_b)) {
        std::printf("  init_vram/stage FAILED\n");
        return 1;
    }

    auto append_stream = [&](int p0, int Tn) {
        if (ks.host_cap == 0) {
            f32_to_bf16(q, d_k_f32  + static_cast<size_t>(p0) * 256, ks.d_res_kc  + static_cast<size_t>(p0) * 256, static_cast<size_t>(Tn) * 256);
            f32_to_bf16(q, d_v_f32  + static_cast<size_t>(p0) * 256, ks.d_res_vc  + static_cast<size_t>(p0) * 256, static_cast<size_t>(Tn) * 256);
            f32_to_bf16(q, d_ik_f32 + static_cast<size_t>(p0) * 128, ks.d_res_ikc + static_cast<size_t>(p0) * 128, static_cast<size_t>(Tn) * 128);
        } else if (Tn == 1) {
            const int slot = (p0 < ks.sink_cells) ? p0 : (ks.sink_cells + ((p0 - ks.sink_cells) & ks.recent_mask));
            uint16_t* dk = ks.d_res_kc + static_cast<size_t>(slot) * 256;
            uint16_t* dv = ks.d_res_vc + static_cast<size_t>(slot) * 256;
            uint16_t* di = ks.d_res_ikc + static_cast<size_t>(slot) * 128;
            f32_to_bf16(q, d_k_f32  + static_cast<size_t>(p0) * 256, dk, 256);
            f32_to_bf16(q, d_v_f32  + static_cast<size_t>(p0) * 256, dv, 256);
            f32_to_bf16(q, d_ik_f32 + static_cast<size_t>(p0) * 128, di, 128);
            q.memcpy(ks.h_kc  + static_cast<size_t>(p0) * 256, dk, kKvKRowBytes);
            q.memcpy(ks.h_vc  + static_cast<size_t>(p0) * 256, dv, kKvVRowBytes);
            q.memcpy(ks.h_ikc + static_cast<size_t>(p0) * 128, di, kKvIkRowBytes);
        } else {
            for (int off = 0; off < Tn; off += stg.cap_rows) {
                const int cnt = std::min(stg.cap_rows, Tn - off);
                f32_to_bf16(q, d_k_f32  + static_cast<size_t>(p0 + off) * 256, stg.d_kc,  static_cast<size_t>(cnt) * 256);
                f32_to_bf16(q, d_v_f32  + static_cast<size_t>(p0 + off) * 256, stg.d_vc,  static_cast<size_t>(cnt) * 256);
                f32_to_bf16(q, d_ik_f32 + static_cast<size_t>(p0 + off) * 128, stg.d_ikc, static_cast<size_t>(cnt) * 128);
                stg.unstage_to_host(q, ks, p0 + off, cnt);
            }
        }
    };

    // Phase 1: Short ctx <= 4096 (lazy host_cap == 0)
    append_stream(0, 2000);
    append_stream(2000, 1000);
    q.wait();

    // Prepare query / indexer buffers for up to 16 rows
    std::vector<float> h_qd(16 * 4096), h_qi(16 * 512), h_wi(16 * 4);
    for (auto& x : h_qd) x = next_f();
    for (auto& x : h_qi) x = next_f();
    for (auto& x : h_wi) x = next_f() * 0.25f;
    float* d_qd   = sycl::malloc_device<float>(h_qd.size(), q);
    float* d_qi   = sycl::malloc_device<float>(h_qi.size(), q);
    float* d_wi   = sycl::malloc_device<float>(h_wi.size(), q);
    float* d_sc1  = sycl::malloc_device<float>(16 * CTX, q);
    float* d_sc2  = sycl::malloc_device<float>(16 * CTX, q);
    int32_t* d_sel1 = sycl::malloc_device<int32_t>(16 * 2048, q);
    int32_t* d_sel2 = sycl::malloc_device<int32_t>(16 * 2048, q);
    float* d_o1   = sycl::malloc_device<float>(16 * 4096, q);
    float* d_o2   = sycl::malloc_device<float>(16 * 4096, q);
    float* d_dsc  = sycl::malloc_device<float>(8 * 16 * 2048, q);
    float* d_dpt  = sycl::malloc_device<float>(8 * 16 * 32 * 258, q);
    q.memcpy(d_qd, h_qd.data(), h_qd.size() * 4);
    q.memcpy(d_qi, h_qi.data(), h_qi.size() * 4);
    q.memcpy(d_wi, h_wi.data(), h_wi.size() * 4);
    q.wait();

    auto max_diff_dev = [&](const float* a, const float* b, size_t n) {
        std::vector<float> ha(n), hb(n);
        q.memcpy(ha.data(), a, n * 4);
        q.memcpy(hb.data(), b, n * 4);
        q.wait();
        double md = 0.0;
        for (size_t i = 0; i < n; ++i) md = std::max(md, std::fabs(static_cast<double>(ha[i] - hb[i])));
        return md;
    };

    // Short-ctx check (past = 2996, Tn = 4, kvlen = 3000 <= 4096, host_cap == 0)
    dsa_scores(q, d_qi, d_wi, flat_ik, d_sc1, CTX, 4, 2996);
    dsa_scores(q, d_qi, d_wi, ks.d_res_ikc, d_sc2, CTX, 4, 2996);
    dsa_topk(q, d_sc1, CTX, d_sel1, 4, 2996, 2048);
    dsa_topk(q, d_sc2, CTX, d_sel2, 4, 2996, 2048);
    dsa_attn_verify2(q, d_qd, flat_k, flat_v, d_sel1, 2048, d_o1, 2996, 4, d_dsc, d_dpt);
    dsa_attn_verify2(q, d_qd, ks.d_res_kc, ks.d_res_vc, d_sel2, 2048, d_o2, 2996, 4, d_dsc, d_dpt);
    const double d_short = max_diff_dev(d_o1, d_o2, 4 * 4096);
    const bool ok_short = (ks.host_cap == 0) && (d_short == 0.0);
    if (!ok_short) ++bad;
    std::printf("  short-ctx (<=4096, lazy host=0): max_diff=%.1g  %s\n", d_short, ok_short ? "OK" : "FAIL");

    // Phase 2: Spill across 4096 -> 9008 via ensure_host + bulk unstage_to_host + Tn=1 appends
    const bool ok_grow_h = ks.ensure_host(q, CTX, 3000, &host_b);
    append_stream(3000, 1500);
    append_stream(4500, 2048);
    append_stream(6548, 2452);
    for (int p = 9000; p < 9008; ++p) append_stream(p, 1);
    q.wait();

    const int kvlen = 9008;
    const int rlo = std::max(ks.sink_cells, kvlen - ks.recent_cells);
    KvStreamView k_sv{ks.h_kc, ks.d_res_kc, ks.sink_cells, ks.recent_mask, rlo};
    KvStreamView v_sv{ks.h_vc, ks.d_res_vc, ks.sink_cells, ks.recent_mask, rlo};
    KvStreamView ik_sv{ks.h_ikc, ks.d_res_ikc, ks.sink_cells, ks.recent_mask, rlo};

    // Prefill T=16 (past=8992)
    dsa_scores(q, d_qi, d_wi, flat_ik, d_sc1, CTX, 16, 8992);
    dsa_scores_streamed(q, d_qi, d_wi, ik_sv, d_sc2, CTX, 16, 8992);
    dsa_topk(q, d_sc1, CTX, d_sel1, 16, 8992, 2048);
    dsa_topk(q, d_sc2, CTX, d_sel2, 16, 8992, 2048);
    dsa_attn(q, d_qd, flat_k, flat_v, d_sel1, 2048, d_o1, 16, 8992);
    dsa_attn_streamed(q, d_qd, k_sv, v_sv, d_sel2, 2048, d_o2, 16, 8992);
    const double d_pf16 = max_diff_dev(d_o1, d_o2, 16 * 4096);

    // Verify T=4 (past=9004)
    dsa_scores(q, d_qi, d_wi, flat_ik, d_sc1, CTX, 4, 9004);
    dsa_scores_streamed(q, d_qi, d_wi, ik_sv, d_sc2, CTX, 4, 9004);
    dsa_topk(q, d_sc1, CTX, d_sel1, 4, 9004, 2048);
    dsa_topk(q, d_sc2, CTX, d_sel2, 4, 9004, 2048);
    dsa_attn_verify2(q, d_qd, flat_k, flat_v, d_sel1, 2048, d_o1, 9004, 4, d_dsc, d_dpt);
    dsa_attn_verify2_streamed(q, d_qd, k_sv, v_sv, d_sel2, 2048, d_o2, 9004, 4, d_dsc, d_dpt);
    const double d_ver4 = max_diff_dev(d_o1, d_o2, 4 * 4096);

    // Decode T=1 (past=9007)
    dsa_scores(q, d_qi, d_wi, flat_ik, d_sc1, CTX, 1, 9007);
    dsa_scores_streamed(q, d_qi, d_wi, ik_sv, d_sc2, CTX, 1, 9007);
    dsa_topk(q, d_sc1, CTX, d_sel1, 1, 9007, 2048);
    dsa_topk(q, d_sc2, CTX, d_sel2, 1, 9007, 2048);
    dsa_attn_decode2(q, d_qd, flat_k, flat_v, d_sel1, 2048, d_o1, 9007, d_dsc, d_dpt);
    dsa_attn_decode2_streamed(q, d_qd, k_sv, v_sv, d_sel2, 2048, d_o2, 9007, d_dsc, d_dpt);
    const double d_dec1 = max_diff_dev(d_o1, d_o2, 4096);

    const bool ok_long = ok_grow_h && (d_pf16 == 0.0) && (d_ver4 == 0.0) && (d_dec1 == 0.0);
    if (!ok_long) ++bad;
    std::printf("  long-ctx (9008, sink+host+ring): pf16=%.1g ver4=%.1g dec1=%.1g  %s\n",
                d_pf16, d_ver4, d_dec1, ok_long ? "OK" : "FAIL");

    // Phase 3: Rewind parity (MTP small rollback 9008->9001 + deep checkpoint rollback 9001->3200 <= 4096)
    ks.rewind_ring(q, 9008, 9001);
    q.wait();
    const int rlo2 = std::max(ks.sink_cells, 9001 - ks.recent_cells);
    KvStreamView k_sv2{ks.h_kc, ks.d_res_kc, ks.sink_cells, ks.recent_mask, rlo2};
    KvStreamView v_sv2{ks.h_vc, ks.d_res_vc, ks.sink_cells, ks.recent_mask, rlo2};
    KvStreamView ik_sv2{ks.h_ikc, ks.d_res_ikc, ks.sink_cells, ks.recent_mask, rlo2};
    dsa_scores(q, d_qi, d_wi, flat_ik, d_sc1, CTX, 1, 9000);
    dsa_scores_streamed(q, d_qi, d_wi, ik_sv2, d_sc2, CTX, 1, 9000);
    dsa_topk(q, d_sc1, CTX, d_sel1, 1, 9000, 2048);
    dsa_topk(q, d_sc2, CTX, d_sel2, 1, 9000, 2048);
    dsa_attn_decode2(q, d_qd, flat_k, flat_v, d_sel1, 2048, d_o1, 9000, d_dsc, d_dpt);
    dsa_attn_decode2_streamed(q, d_qd, k_sv2, v_sv2, d_sel2, 2048, d_o2, 9000, d_dsc, d_dpt);
    const double d_rew_mtp = max_diff_dev(d_o1, d_o2, 4096);

    ks.rewind_ring(q, 9001, 3200);
    q.wait();
    std::vector<uint16_t> h_flat3200(3200u * 256u), h_res3200(3200u * 256u);
    q.memcpy(h_flat3200.data(), flat_k, h_flat3200.size() * 2);
    q.memcpy(h_res3200.data(), ks.d_res_kc, h_res3200.size() * 2);
    q.wait();
    const bool ok_rew_ckpt = (h_flat3200 == h_res3200);
    const bool ok_rew = (d_rew_mtp == 0.0) && ok_rew_ckpt;
    if (!ok_rew) ++bad;
    std::printf("  rewind (MTP 9008->9001 & ckpt 9001->3200): mtp=%.1g ckpt_exact=%d  %s\n",
                d_rew_mtp, ok_rew_ckpt ? 1 : 0, ok_rew ? "OK" : "FAIL");

    // Phase 4: Chunked grow + shrink parity (4096 -> 8192 -> 4096)
    uint16_t* gk = sycl::aligned_alloc_device<uint16_t>(64, 4096u * 256u, q);
    q.memcpy(gk, flat_k, 3500u * kKvKRowBytes).wait();
    uint16_t* gk2 = sycl::aligned_alloc_device<uint16_t>(64, 8192u * 256u, q);
    q.memcpy(gk2, gk, 3500u * kKvKRowBytes).wait();
    sycl::free(gk, q);
    gk = gk2;
    q.memcpy(gk + 3500u * 256u, flat_k + 3500u * 256u, 2500u * kKvKRowBytes).wait();
    std::vector<uint16_t> h_f6000(6000u * 256u), h_g6000(6000u * 256u);
    q.memcpy(h_f6000.data(), flat_k, h_f6000.size() * 2);
    q.memcpy(h_g6000.data(), gk, h_g6000.size() * 2);
    q.wait();
    sycl::free(gk, q);
    const bool ok_grow = (h_f6000 == h_g6000);
    if (!ok_grow) ++bad;
    std::printf("  kv-grow (4096->8192 preserve 6000 rows): exact=%d  %s\n", ok_grow ? 1 : 0, ok_grow ? "OK" : "FAIL");

    ks.release(q); stg.release(q);
    sycl::free(d_k_f32, q); sycl::free(d_v_f32, q); sycl::free(d_ik_f32, q);
    sycl::free(flat_k, q); sycl::free(flat_v, q); sycl::free(flat_ik, q);
    sycl::free(d_qd, q); sycl::free(d_qi, q); sycl::free(d_wi, q);
    sycl::free(d_sc1, q); sycl::free(d_sc2, q); sycl::free(d_sel1, q); sycl::free(d_sel2, q);
    sycl::free(d_o1, q); sycl::free(d_o2, q); sycl::free(d_dsc, q); sycl::free(d_dpt, q);
    std::printf("SELFTEST-KV %s (failures=%d)\n", bad == 0 ? "PASS" : "FAIL", bad);
    return bad;
}

// unit check of the top-2048 selection kernel against a CPU selection (ties included)
static int selftest_topk() {
    sycl::queue q(sycl::gpu_selector_v, sycl::property_list{sycl::property::queue::in_order()});
    const int T = 4, past = 3000, stride = 8192, k = 2048;
    std::vector<float> sc(static_cast<size_t>(T) * stride, 0.f);
    uint32_t s = 12345u;
    for (auto& v : sc) { s = s * 1664525u + 1013904223u; v = static_cast<float>(static_cast<int>(s >> 20) % 400 - 200) * 0.25f; }  // many ties
    float* d = sycl::malloc_device<float>(sc.size(), q);
    int32_t* sel = sycl::malloc_device<int32_t>(static_cast<size_t>(T) * k, q);
    q.memcpy(d, sc.data(), sc.size() * 4).wait();
    ncsy::dsa_topk(q, d, stride, sel, T, past, k);
    std::vector<int32_t> hs(static_cast<size_t>(T) * k);
    q.memcpy(hs.data(), sel, hs.size() * 4).wait();
    int bad = 0;
    for (int t = 0; t < T; ++t) {
        const int n = past + t + 1;
        std::vector<float> v(sc.begin() + static_cast<size_t>(t) * stride, sc.begin() + static_cast<size_t>(t) * stride + n);
        std::vector<float> sorted = v;
        std::nth_element(sorted.begin(), sorted.begin() + (k - 1), sorted.end(), std::greater<float>());
        const float thr = sorted[k - 1];
        int gt = 0;
        for (float x : v) gt += x > thr;
        std::vector<char> seen(n, 0);
        int cgt = 0, ceq = 0, dup = 0, oob = 0, other = 0;
        for (int j = 0; j < k; ++j) {
            const int i = hs[static_cast<size_t>(t) * k + j];
            if (i < 0 || i >= n) { ++oob; continue; }
            if (seen[i]) ++dup;
            seen[i] = 1;
            if (v[i] > thr) ++cgt; else if (v[i] == thr) ++ceq; else ++other;
        }
        const bool ok = (cgt == gt && ceq == k - gt && !dup && !oob && !other);
        std::printf("topk t=%d n=%d thr=%.3f gt=%d  got gt=%d eq=%d dup=%d oob=%d below=%d  %s\n", t, n, thr, gt, cgt, ceq, dup, oob, other, ok ? "OK" : "FAIL");
        bad += !ok;
    }
    return bad;
}

// every kernel of the binary: spill memory (bytes) and the compiled sub-group size, from the Level Zero module properties
static int report_spills() {
    sycl::queue q(sycl::gpu_selector_v);
    auto dev = q.get_device();
    int n = 0, spilled = 0;
    size_t worst = 0;
    for (auto& id : sycl::get_kernel_ids()) {
        try {
            auto kb = sycl::get_kernel_bundle<sycl::bundle_state::executable>(q.get_context(), {id});
            auto k = kb.get_kernel(id);
            const size_t sp = k.get_info<sycl::ext::intel::info::kernel_device_specific::spill_memory_size>(dev);
            const size_t priv = k.get_info<sycl::info::kernel_device_specific::private_mem_size>(dev);
            const size_t sgs = k.get_info<sycl::info::kernel_device_specific::compile_sub_group_size>(dev);
            ++n;
            if (sp) { ++spilled; worst = std::max(worst, sp); }
            std::printf("kernel spill=%zu private=%zu sg=%zu %s\n", sp, priv, sgs, id.get_name());
        } catch (const std::exception& e) {
            std::printf("kernel ? %s (%s)\n", id.get_name(), e.what());
        }
    }
    std::printf("SPILL SUMMARY kernels=%d with_spills=%d worst_spill_bytes=%zu\n", n, spilled, worst);
    return 0;
}

// decode check: the first expert whose w1 is of codec 7 (E8P), 3 (S3_K) and 9 (MXFP4) of a real pack, rows 0..3 of w1 [4096][768], decoded by the production kernels
// with one-hot activations (y[m][n] = W[n][m]): the scalar GEMV, the XMX GEMM (fp16 weight tile) and the decode kernel (lane-contiguous expert GEMV).  Dump for tools/dc_compare.
//   file: per codec: i32 code, i32 raw_bytes, raw rows 0..3 (the bytes the kernels read), then float Y_gemv[768][4], Y_xmx[768][4], Y_lc[768][4];  first: 2048 bytes of the E8P table
static int decode_check(const std::string& pack, const std::string& out) {
    ncx::Pack pk;
    std::string err;
    if (!pk.open(pack, err)) { std::fprintf(stderr, "decode-check: %s\n", err.c_str()); return 1; }
    sycl::queue q(sycl::gpu_selector_v, sycl::property_list{sycl::property::queue::in_order()});
    const ncx::Tensor* et = pk.find("sq.e8p_tables");
    if (!et || et->bytes != 2048) { std::fprintf(stderr, "no E8P table\n"); return 1; }
    uint8_t* e8 = sycl::malloc_device<uint8_t>(2048, q);
    q.memcpy(e8, pk.map + et->off, 2048).wait();
    std::FILE* f = std::fopen(out.c_str(), "wb");
    std::fwrite(pk.map + et->off, 1, 2048, f);
    const int N = 4096, K = 768, M = K;
    float* X = sycl::malloc_device<float>(static_cast<size_t>(M) * K, q);
    sycl::half* Xh = sycl::malloc_device<sycl::half>(static_cast<size_t>(M + 64) * K, q);
    float* Y = sycl::malloc_device<float>(static_cast<size_t>(M) * N, q);
    float* Y1 = sycl::malloc_device<float>(N, q);
    std::vector<float> hx(static_cast<size_t>(M) * K, 0.f);
    for (int m = 0; m < M; ++m) hx[static_cast<size_t>(m) * K + m] = 1.0f;
    q.memcpy(X, hx.data(), hx.size() * 4).wait();
    ncsy::to_half(q, X, Xh, hx.size());
    q.memset(Xh + static_cast<size_t>(M) * K, 0, static_cast<size_t>(64) * K * 2).wait();
    ncsy::MultiItem* items = sycl::malloc_device<ncsy::MultiItem>(1, q);
    for (int code : {7, 3, 9}) {
        const ncx::Expert* ex = nullptr;
        for (auto& e : pk.experts) if (e.c1 == code) { ex = &e; break; }
        if (!ex) { std::fprintf(stderr, "no expert with w1 codec %d\n", code); continue; }
        const size_t wb = ncsy::mat_bytes(code, N, K);
        uint8_t* W = sycl::malloc_device<uint8_t>(wb + 4096, q);
        q.memcpy(W, pk.map + ex->off, wb).wait();
        const int nsb = K / 256;
        std::vector<uint8_t> raw;
        auto add = [&](const uint8_t* p, size_t n) { raw.insert(raw.end(), p, p + n); };
        const uint8_t* hw = pk.map + ex->off;
        if (code == 9) {
            for (int n = 0; n < 4; ++n) add(hw + static_cast<size_t>(n) * (K / 2), K / 2);
            for (int n = 0; n < 4; ++n) add(hw + static_cast<size_t>(N) * (K / 2) + static_cast<size_t>(n) * (K / 32), K / 32);
        } else {
            add(hw, static_cast<size_t>(4) * nsb * ncsy::sb_bytes(code));
        }
        ncsy::gemv(q, code, W, N, K, X, Y, M, e8);
        q.wait();
        std::vector<float> a(static_cast<size_t>(M) * N), b, c(static_cast<size_t>(M) * 4);
        q.memcpy(a.data(), Y, a.size() * 4).wait();
        std::vector<float> ya(static_cast<size_t>(M) * 4), yb(static_cast<size_t>(M) * 4);
        for (int m = 0; m < M; ++m) for (int n = 0; n < 4; ++n) ya[static_cast<size_t>(m) * 4 + n] = a[static_cast<size_t>(m) * N + n];
        const bool xok = ncsy::gemm_xmx(q, code, W, N, K, Xh, Y, M, e8);
        q.wait();
        q.memcpy(a.data(), Y, a.size() * 4).wait();
        for (int m = 0; m < M; ++m) for (int n = 0; n < 4; ++n) yb[static_cast<size_t>(m) * 4 + n] = xok ? a[static_cast<size_t>(m) * N + n] : 0.f;
        for (int m = 0; m < M; ++m) {
            ncsy::MultiItem it{W, X + static_cast<size_t>(m) * K, Y1, code, 0};
            q.memcpy(items, &it, sizeof(it)).wait();
            ncsy::gemv_multi_lcr<4>(q, items, 1, N, K, e8);
            q.wait();
            float h4[4];
            q.memcpy(h4, Y1, 16).wait();
            for (int n = 0; n < 4; ++n) c[static_cast<size_t>(m) * 4 + n] = h4[n];
        }
        const int32_t hdr[2] = {code, static_cast<int32_t>(raw.size())};
        std::fwrite(hdr, 4, 2, f);
        std::fwrite(raw.data(), 1, raw.size(), f);
        std::fwrite(ya.data(), 4, ya.size(), f);
        std::fwrite(yb.data(), 4, yb.size(), f);
        std::fwrite(c.data(), 4, c.size(), f);
        std::printf("decode-check codec %d: expert slab at %llu, %zu raw bytes, xmx %s\n", code, static_cast<unsigned long long>(ex->off), raw.size(), xok ? "ok" : "n/a");
        sycl::free(W, q);
    }
    std::fclose(f);
    return 0;
}

// gemv micro-benchmark on random weight bytes: ncsy --bench-gemv <code> <N> <K> <M>
static int bench_gemv(int code, int N, int K, int M) {
    sycl::queue q(sycl::gpu_selector_v, sycl::property_list{sycl::property::queue::in_order()});
    const size_t wb = ncsy::mat_bytes(code, N, K);
    uint8_t* W = sycl::malloc_device<uint8_t>(wb + 4096, q);
    float* X = sycl::malloc_device<float>(static_cast<size_t>(M) * K, q);
    float* Y = sycl::malloc_device<float>(static_cast<size_t>(M) * N, q);
    uint8_t* e8 = sycl::malloc_device<uint8_t>(2048, q);
    std::vector<uint8_t> h(wb);
    uint32_t s = 7;
    for (auto& b : h) { s = s * 1664525u + 1013904223u; b = static_cast<uint8_t>(s >> 24); }
    // keep fp16 scales finite: first two bytes of every superblock = 0x3C00 (1.0)
    if (code >= 2 && code <= 8) { const int bs = ncsy::sb_bytes(code); for (size_t o = 0; o + bs <= wb; o += bs) { h[o] = 0; h[o + 1] = 0x3C; } }
    std::vector<float> hx(static_cast<size_t>(M) * K, 0.01f);
    q.memcpy(W, h.data(), wb).wait();
    q.memcpy(X, hx.data(), hx.size() * 4).wait();
    q.memset(e8, 1, 2048).wait();
    for (int i = 0; i < 3; ++i) ncsy::gemv(q, code, W, N, K, X, Y, M, e8);
    q.wait();
    const int it = 20;
    const double t0 = now_s();
    for (int i = 0; i < it; ++i) ncsy::gemv(q, code, W, N, K, X, Y, M, e8);
    q.wait();
    const double dt = (now_s() - t0) / it;
    std::printf("gemv code %d N %d K %d M %d: %.3f ms  weights %.1f MB -> %.0f GB/s  %.1f GFMA/s (x%d rows)\n", code, N, K, M, dt * 1e3, wb / 1e6, wb / dt / 1e9, 1.0 * N * K * M / dt / 1e9, M);
    return 0;
}

// XMX GEMM check + speed against the scalar gemv: ncsy --bench-xmx <code> <N> <K> <M>
// S8R trunk GEMM micro-benchmark: ncsy --bench-i8 N K M: scalar GEMV, fp16 XMX and int8 XMX on random int8 weights / real-shaped activations

static int bench_i8(int N, int K, int M) {

    sycl::queue q(sycl::gpu_selector_v, sycl::property_list{sycl::property::queue::in_order()});

    const size_t wb = ncsy::mat_bytes(ncsy::C_S8R, N, K);

    uint8_t* W = sycl::malloc_device<uint8_t>(wb + 4096, q);

    float* X = sycl::malloc_device<float>(static_cast<size_t>(M + 64) * K, q);

    sycl::half* Xh = sycl::malloc_device<sycl::half>(static_cast<size_t>(M + 64) * K, q);

    int8_t* Xq = sycl::malloc_device<int8_t>(static_cast<size_t>(M + 64) * K, q);

    float* Sx = sycl::malloc_device<float>(static_cast<size_t>(M + 64) * (K / 64), q);

    float* Y1 = sycl::malloc_device<float>(static_cast<size_t>(M) * N, q);

    float* Y2 = sycl::malloc_device<float>(static_cast<size_t>(M) * N, q);

    float* Y3 = sycl::malloc_device<float>(static_cast<size_t>(M) * N, q);

    uint8_t* e8 = sycl::malloc_device<uint8_t>(2048, q);

    std::vector<uint8_t> h(wb);

    uint32_t s = 7;

    for (size_t i = 0; i < static_cast<size_t>(N) * K; ++i) { s = s * 1664525u + 1013904223u; h[i] = static_cast<uint8_t>(s >> 24); }

    for (size_t i = 0; i < static_cast<size_t>(N) * (K / 64); ++i) { const sycl::half v = static_cast<sycl::half>(0.001f + ((i * 7919) % 100) * 1e-5f); std::memcpy(&h[static_cast<size_t>(N) * K + 2 * i], &v, 2); }

    std::vector<float> hx(static_cast<size_t>(M + 64) * K, 0.f);

    for (size_t i = 0; i < static_cast<size_t>(M) * K; ++i) { s = s * 1664525u + 1013904223u; hx[i] = ((static_cast<int>(s >> 20) % 2000) - 1000) * 0.001f; }

    q.memcpy(W, h.data(), wb).wait();

    q.memcpy(X, hx.data(), hx.size() * 4).wait();

    ncsy::to_half(q, X, Xh, hx.size());

    ncsy::gemv(q, ncsy::C_S8R, W, N, K, X, Y1, M, e8);

    ncsy::gemm_xmx(q, ncsy::C_S8R, W, N, K, Xh, Y2, M, e8);

    ncsy::quant_rows64(q, X, Xq, Sx, M, K);

    ncsy::gemm_i8(q, W, N, K, Xq, Sx, Y3, M);

    q.wait();

    std::vector<float> a(static_cast<size_t>(M) * N), b(a.size()), c(a.size());

    q.memcpy(a.data(), Y1, a.size() * 4).wait();

    q.memcpy(b.data(), Y2, b.size() * 4).wait();

    q.memcpy(c.data(), Y3, c.size() * 4).wait();

    double s2 = 0, sv = 0, s3 = 0;

    for (size_t i = 0; i < a.size(); ++i) { s2 += (static_cast<double>(a[i]) - b[i]) * (a[i] - b[i]); s3 += (static_cast<double>(a[i]) - c[i]) * (a[i] - c[i]); sv += static_cast<double>(a[i]) * a[i]; }

    std::printf("S8R N %d K %d M %d: rel rms vs scalar: fp16 xmx %.3g, int8 xmx %.3g (y rms %.3g)\n", N, K, M, std::sqrt(s2 / sv), std::sqrt(s3 / sv), std::sqrt(sv / a.size()));

    auto time = [&](const char* name, auto&& fn) {

        for (int i = 0; i < 3; ++i) fn();

        q.wait();

        const int it = 20;

        const double t0 = now_s();

        for (int i = 0; i < it; ++i) fn();

        q.wait();

        const double dt = (now_s() - t0) / it;

        std::printf("   %-22s %8.1f us  %7.2f TMAC/s\n", name, dt * 1e6, 1.0 * N * K * M / dt / 1e12);

    };

    time("fp16 xmx (to_half+mm)", [&] { ncsy::to_half(q, X, Xh, static_cast<size_t>(M) * K); ncsy::gemm_xmx(q, ncsy::C_S8R, W, N, K, Xh, Y2, M, e8); });

    time("int8 xmx (quant+mm)", [&] { ncsy::quant_rows64(q, X, Xq, Sx, M, K); ncsy::gemm_i8(q, W, N, K, Xq, Sx, Y3, M); });

    time("int8 xmx (mm only)", [&] { ncsy::gemm_i8(q, W, N, K, Xq, Sx, Y3, M); });

    return 0;

}



static int bench_s4(int N, int K, int M) {
    sycl::queue q(sycl::gpu_selector_v, sycl::property_list{sycl::property::queue::in_order(), sycl::ext::intel::property::queue::immediate_command_list()});
    const size_t wb_wire = ncsy::mat_bytes(ncsy::C_S4K, N, K);
    const size_t wb_rep = ncsy::mat_bytes(ncsy::C_S4R, N, K);
    uint8_t* Ww = sycl::malloc_device<uint8_t>(wb_wire + 4096, q);
    uint8_t* Wr = sycl::malloc_device<uint8_t>(wb_rep + 4096, q);
    float* X = sycl::malloc_device<float>(static_cast<size_t>(M + 64) * K, q);
    int8_t* Xq = sycl::malloc_device<int8_t>(static_cast<size_t>(M + 64) * K, q);
    float* Sx = sycl::malloc_device<float>(static_cast<size_t>(M + 64) * (K / 64), q);
    float* Yw = sycl::malloc_device<float>(static_cast<size_t>(M) * N, q);
    float* Yr = sycl::malloc_device<float>(static_cast<size_t>(M) * N, q);
    float* Yx = sycl::malloc_device<float>(static_cast<size_t>(M) * N, q);
    uint8_t* e8 = sycl::malloc_device<uint8_t>(2048, q);
    std::vector<uint8_t> hw(wb_wire), hr(wb_rep);
    uint32_t s = 17;
    const int nsb = K >> 8;
    for (int n = 0; n < N; ++n) {
        for (int i = 0; i < nsb; ++i) {
            uint8_t* bp = hw.data() + (static_cast<size_t>(n) * nsb + i) * 134;
            const sycl::half dv = static_cast<sycl::half>(0.05f + ((n * 31 + i * 17) % 50) * 0.002f);
            std::memcpy(bp, &dv, 2);
            for (int g = 0; g < 4; ++g) { s = s * 1664525u + 1013904223u; bp[2 + g] = static_cast<uint8_t>(50 + (s >> 25)); }
            for (int j = 0; j < 128; ++j) { s = s * 1664525u + 1013904223u; bp[6 + j] = static_cast<uint8_t>(s >> 24); }
            std::memcpy(hr.data() + static_cast<size_t>(n) * (K >> 1) + static_cast<size_t>(i) * 128, bp + 6, 128);
            const float D = static_cast<float>(dv);
            uint16_t* scp = reinterpret_cast<uint16_t*>(hr.data() + static_cast<size_t>(N) * (K >> 1));
            for (int g = 0; g < 4; ++g) {
                const float eff_half = 0.5f * D * ncsy::div255(bp[2 + g]);
                scp[static_cast<size_t>(n) * (K >> 6) + i * 4 + g] = sycl::bit_cast<uint16_t>(static_cast<sycl::half>(eff_half));
            }
        }
    }
    std::vector<float> hx(static_cast<size_t>(M + 64) * K, 0.f);
    for (size_t i = 0; i < static_cast<size_t>(M) * K; ++i) { s = s * 1664525u + 1013904223u; hx[i] = ((static_cast<int>(s >> 20) % 2000) - 1000) * 0.001f; }
    q.memcpy(Ww, hw.data(), wb_wire).wait();
    q.memcpy(Wr, hr.data(), wb_rep).wait();
    q.memcpy(X, hx.data(), hx.size() * 4).wait();
    ncsy::gemv(q, ncsy::C_S4K, Ww, N, K, X, Yw, M, e8);
    ncsy::gemv(q, ncsy::C_S4R, Wr, N, K, X, Yr, M, e8);
    ncsy::quant_rows64(q, X, Xq, Sx, M, K);
    ncsy::gemm_i8_s4r(q, Wr, N, K, Xq, Sx, Yx, M);
    q.wait();
    std::vector<float> a(static_cast<size_t>(M) * N), b(a.size()), c(a.size());
    q.memcpy(a.data(), Yw, a.size() * 4).wait();
    q.memcpy(b.data(), Yr, b.size() * 4).wait();
    q.memcpy(c.data(), Yx, c.size() * 4).wait();
    double sr = 0, sx = 0, sv = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        sr += (static_cast<double>(a[i]) - b[i]) * (a[i] - b[i]);
        sx += (static_cast<double>(a[i]) - c[i]) * (a[i] - c[i]);
        sv += static_cast<double>(a[i]) * a[i];
    }
    std::printf("S4R N %d K %d M %d: rel rms vs wire S4_K: gemv_s4r %.3g, int8_xmx_s4r %.3g (bytes %.1f MB)\n", N, K, M, std::sqrt(sr / sv), std::sqrt(sx / sv), wb_rep / 1e6);
    auto time = [&](const char* name, auto&& fn) {
        for (int i = 0; i < 3; ++i) fn();
        q.wait();
        const int it = 20;
        const double t0 = now_s();
        for (int i = 0; i < it; ++i) fn();
        q.wait();
        const double dt = (now_s() - t0) / it;
        std::printf("   %-22s %8.1f us  %6.0f GB/s  %7.2f TMAC/s\n", name, dt * 1e6, wb_rep / dt / 1e9, 1.0 * N * K * M / dt / 1e12);
    };
    time("gemv_s4r (M=1)", [&] { ncsy::gemv(q, ncsy::C_S4R, Wr, N, K, X, Yr, 1, e8); });
    time("gemv_s4r (M=4)", [&] { ncsy::gemv(q, ncsy::C_S4R, Wr, N, K, X, Yr, 4, e8); });
    time("int8 xmx s4r (q+mm)", [&] { ncsy::quant_rows64(q, X, Xq, Sx, M, K); ncsy::gemm_i8_s4r(q, Wr, N, K, Xq, Sx, Yx, M); });
    return 0;
}

static int bench_xmx(int code, int N, int K, int M) {
    sycl::queue q(sycl::gpu_selector_v, sycl::property_list{sycl::property::queue::in_order()});
    const size_t wb = ncsy::mat_bytes(code, N, K);
    uint8_t* W = sycl::malloc_device<uint8_t>(wb + 4096, q);
    float* X = sycl::malloc_device<float>(static_cast<size_t>(M + 64) * K, q);
    sycl::half* Xh = sycl::malloc_device<sycl::half>(static_cast<size_t>(M + 64) * K, q);
    float* Y1 = sycl::malloc_device<float>(static_cast<size_t>(M) * N, q);
    float* Y2 = sycl::malloc_device<float>(static_cast<size_t>(M) * N, q);
    uint8_t* e8 = sycl::malloc_device<uint8_t>(2048, q);
    std::vector<uint8_t> h(wb);
    uint32_t s = 7;
    for (auto& b : h) { s = s * 1664525u + 1013904223u; b = static_cast<uint8_t>(s >> 24); }
    if (code >= 2 && code <= 8) { const int bs = ncsy::sb_bytes(code); for (size_t o = 0; o + bs <= wb; o += bs) { h[o] = 0; h[o + 1] = 0x30; } }  // fp16 0x3000 = 0.125
    if (code == 9) { for (size_t o = static_cast<size_t>(N) * K / 2; o < wb; ++o) h[o] = 124 + (h[o] & 3); }  // scales 2^-3 .. 2^0
    std::vector<float> hx(static_cast<size_t>(M + 64) * K);
    for (auto& v : hx) { s = s * 1664525u + 1013904223u; v = (static_cast<int>(s >> 20) % 2000 - 1000) * 0.001f; }
    std::vector<uint8_t> e8h(2048);
    for (auto& b : e8h) { s = s * 1664525u + 1013904223u; b = static_cast<uint8_t>((s >> 24) & 7); }
    q.memcpy(W, h.data(), wb).wait();
    q.memcpy(X, hx.data(), hx.size() * 4).wait();
    q.memcpy(e8, e8h.data(), 2048).wait();
    ncsy::to_half(q, X, Xh, hx.size());
    ncsy::gemv(q, code, W, N, K, X, Y1, M, e8);
    const bool ok = ncsy::gemm_xmx(q, code, W, N, K, Xh, Y2, M, e8);
    q.wait();
    if (!ok) { std::printf("xmx not available for code %d\n", code); return 1; }
    std::vector<float> a(static_cast<size_t>(M) * N), b(a.size());
    q.memcpy(a.data(), Y1, a.size() * 4).wait();
    q.memcpy(b.data(), Y2, b.size() * 4).wait();
    double maxd = 0, maxv = 0, sd = 0, sv = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        maxd = std::max(maxd, static_cast<double>(std::fabs(a[i] - b[i])));
        maxv = std::max(maxv, static_cast<double>(std::fabs(a[i])));
        sd += static_cast<double>(a[i] - b[i]) * (a[i] - b[i]);
        sv += static_cast<double>(a[i]) * a[i];
    }
    const int it = 10;
    double t0 = now_s();
    for (int i = 0; i < it; ++i) ncsy::gemv(q, code, W, N, K, X, Y1, M, e8);
    q.wait();
    const double t_s = (now_s() - t0) / it;
    t0 = now_s();
    for (int i = 0; i < it; ++i) ncsy::gemm_xmx(q, code, W, N, K, Xh, Y2, M, e8);
    q.wait();
    const double t_x = (now_s() - t0) / it;
    std::printf("xmx code %d N %d K %d M %d: maxdiff %.3g (maxy %.3g) relrms %.3g | scalar %.3f ms (%.0f GFMA/s)  xmx %.3f ms (%.0f GFMA/s) x%.1f\n", code, N, K, M, maxd, maxv, std::sqrt(sd / sv),
                t_s * 1e3, 1.0 * N * K * M / t_s / 1e9, t_x * 1e3, 1.0 * N * K * M / t_x / 1e9, t_s / t_x);
    return 0;
}

// launch cost: back-to-back tiny kernels on an in-order queue, plain launches and a recorded command graph
static void bench_launch_q(const char* label, sycl::queue& q) {
    float* d = sycl::malloc_device<float>(1 << 16, q);
    q.memset(d, 0, (1 << 16) * 4).wait();
    // tiny kernel (host submit cost) and a kernel with ~spin iterations of dependent work per work-item (GPU time), 4096 work-items
    auto tiny = [&]() { q.parallel_for(sycl::range<1>(4096), [=](sycl::id<1> id) { d[id[0]] += 1.0f; }); };
    auto spin = [&](int it) { q.parallel_for(sycl::range<1>(1 << 16), [=](sycl::id<1> id) { float x = d[id[0]]; for (int i = 0; i < it; ++i) x = x * 1.0001f + 0.5f; d[id[0]] = x; }); };
    for (int i = 0; i < 100; ++i) { tiny(); spin(1000); }
    q.wait();
    for (int rep = 0; rep < 2; ++rep) {
        const int n = 2000;
        double t0 = now_s();
        for (int i = 0; i < n; ++i) tiny();
        double t1 = now_s();
        q.wait();
        double t2 = now_s();
        std::printf("[%s] tiny x%d: submit %.2f us/launch, total %.2f us/launch\n", label, n, (t1 - t0) / n * 1e6, (t2 - t0) / n * 1e6);
        // one long kernel of 2000 x the work of the short one gives the pure GPU time of the short one
        const int it = 2000;
        t0 = now_s(); spin(it * n / 20); q.wait(); t2 = now_s();
        const double gpu_one = (t2 - t0) / (n / 20.0) * 1e6;  // us per  iterations kernel, from a kernel 100x longer
        t0 = now_s();
        for (int i = 0; i < n / 20; ++i) spin(it);
        t1 = now_s();
        q.wait();
        t2 = now_s();
        std::printf("[%s] spin x%d: submit %.2f us, total %.2f us per launch, pure GPU %.2f us => per-launch overhead %.2f us\n", label, n / 20, (t1 - t0) / (n / 20) * 1e6, (t2 - t0) / (n / 20) * 1e6, gpu_one, (t2 - t0) / (n / 20) * 1e6 - gpu_one);
    }
    sycl::free(d, q);
}

// command graph: record 100 spin kernels once, replay it; per-kernel total time against the plain in-order submission of the same kernels
static void bench_graph() {
    namespace sx = sycl::ext::oneapi::experimental;
    sycl::queue q(sycl::gpu_selector_v, sycl::property_list{sycl::property::queue::in_order()});
    float* d = sycl::malloc_device<float>(1 << 16, q);
    q.memset(d, 0, (1 << 16) * 4).wait();
    const int it = 2000, nk = 100;
    auto spin = [&](sycl::queue& qq) { qq.parallel_for(sycl::range<1>(1 << 16), [=](sycl::id<1> id) { float x = d[id[0]]; for (int i = 0; i < it; ++i) x = x * 1.0001f + 0.5f; d[id[0]] = x; }); };
    auto tiny = [&](sycl::queue& qq) { qq.parallel_for(sycl::range<1>(4096), [=](sycl::id<1> id) { d[id[0]] += 1.0f; }); };
    try {
        for (int variant = 0; variant < 2; ++variant) {
            sx::command_graph<sx::graph_state::modifiable> g(q.get_context(), q.get_device());
            g.begin_recording(q);
            for (int i = 0; i < nk; ++i) { if (variant == 0) spin(q); else tiny(q); }
            g.end_recording();
            auto ex = g.finalize();
            for (int w = 0; w < 5; ++w) q.ext_oneapi_graph(ex);
            q.wait();
            const int reps = 20;
            double t0 = now_s();
            for (int r = 0; r < reps; ++r) q.ext_oneapi_graph(ex);
            double t1 = now_s();
            q.wait();
            const double tg = (now_s() - t0) / (reps * nk) * 1e6, sub = (t1 - t0) / (reps * nk) * 1e6;
            t0 = now_s();
            for (int r = 0; r < reps; ++r) for (int i = 0; i < nk; ++i) { if (variant == 0) spin(q); else tiny(q); }
            const double t2 = now_s();
            q.wait();
            const double tp = (now_s() - t0) / (reps * nk) * 1e6, subp = (t2 - t0) / (reps * nk) * 1e6;
            std::printf("[graph] %s x%d: graph replay %.2f us/kernel (host submit %.3f us/kernel) | plain in-order %.2f us/kernel (host submit %.2f us/kernel)\n", variant == 0 ? "spin" : "tiny", nk, tg, sub, tp, subp);
        }
    } catch (const std::exception& e) {
        std::printf("[graph] not available: %s\n", e.what());
    }
}

static int bench_launch() {
    bench_graph();
    namespace sp = sycl::property;
    { sycl::queue q(sycl::gpu_selector_v, sycl::property_list{sp::queue::in_order()}); bench_launch_q("in_order", q); }
    { sycl::queue q(sycl::gpu_selector_v, sycl::property_list{sp::queue::in_order(), sycl::ext::oneapi::property::queue::discard_events()}); bench_launch_q("in_order+discard_events", q); }
    { sycl::queue q(sycl::gpu_selector_v, sycl::property_list{sp::queue::in_order(), sycl::ext::intel::property::queue::immediate_command_list()}); bench_launch_q("in_order+immediate_cl", q); }
    { sycl::queue q(sycl::gpu_selector_v, sycl::property_list{sp::queue::in_order(), sycl::ext::oneapi::property::queue::discard_events(), sycl::ext::intel::property::queue::immediate_command_list()}); bench_launch_q("in_order+discard+immediate", q); }
    return 0;
}

#ifndef NCSY_VERSION
#define NCSY_VERSION "0.1.85"
#endif

// --info FILE [--kv]: what the pack is (section sizes, experts); --kv adds the manifest JSON (Section 0)
static int cmd_info(const std::string& model, bool kv) {
    ncx::Pack p;
    std::string err;
    if (model.empty() || !p.open(model, err)) { std::fprintf(stderr, "info: %s\n", err.empty() ? "no pack given (--info FILE)" : err.c_str()); return 1; }
    if (p.is_gguf) {
        std::printf("file:        %s\nformat:      NemoChonk GGUF (GSQ-RCO)\nsize:        %.2f GiB\n", model.c_str(), p.size / 1073741824.0);
    } else {
        std::printf("file:        %s\nformat:      NemoChonk .strata v3.1 (profile %u)\nsize:        %.2f GiB\n", model.c_str(), static_cast<unsigned>(p.profile), p.size / 1073741824.0);
        for (int s = 0; s < 6; ++s) std::printf("section %d:   %.3f GiB\n", s, p.sec_len[s] / 1073741824.0);
    }
    std::printf("tensors:     %zu\nmoe layers:  %zu\nexperts:     %d per layer (%zu slabs)\n", p.tensors.size(), p.moe_ids.size(), p.n_experts, p.experts.size());
    if (kv) std::printf("%s\n", p.manifest_text.c_str());
    return 0;
}

static std::string auto_find_dmtp5(const std::string& model_path) {
    if (model_path.empty()) return {};
    const size_t pos = model_path.find_last_of("/\\");
    const std::string dir = (pos == std::string::npos) ? std::string() : model_path.substr(0, pos + 1);
    const std::string cand = dir + "NemoChonk-Nano-95B-A7B-DMTP5.strata";
    std::FILE* f = std::fopen(cand.c_str(), "rb");
    if (f) { std::fclose(f); return cand; }
    return {};
}

static void print_help() {
    std::printf(
        "strata-nemochonk %s (ncsy SYCL runtime for NemoChonk-Nano-95B-A7B)\n"
        "Usage:\n"
        "  strata-nemochonk --serve --model PACK [options]\n"
        "  strata-nemochonk --info PACK [--kv]\n"
        "  strata-nemochonk --pack PACK [--prompts FILE] [--gen N] [options]\n"
        "Options:\n"
        "  --ctx N               Max context length (default: 32768)\n"
        "  --chunk N / --tmax N  Prefill chunk size (default: 1024 / 2048 serve)\n"
        "  --kv-resident N       Streamed host-pinned DSA KV with N VRAM-resident hot cells (floor 4096; 0=off; omit=auto)\n"
        "  --kv-grow             Elastic chunked VRAM DSA KV (starts at 4096 cells, shrinks on reset)\n"
        "  --no-kv-grow          Disable elastic VRAM DSA KV (allocate full --ctx eagerly)\n"
        "  --dmtp5 PACK          Path to DMTP-5 drafter pack (auto-detected if beside model)\n"
        "  --spec 0|1            Enable/disable speculative drafting (default: 1 when drafter found)\n"
        "  --mtp-depth N         Chained MTP depth 1..3\n"
        "  --dcut F              MTP chaining confidence threshold\n"
        "  --vram-gib X          Total VRAM cap in GiB (0 = whole card)\n"
        "  --pool-gib X          Expert VRAM pool cap in GiB (-1 = auto)\n"
        "  --ram-gib X           Pinned host RAM tier cap in GiB (-1 = auto)\n"
        "  --reserve-gib X       VRAM headroom reserved beside expert pool (default: 1.0)\n"
        "  --prefix-cache 0|1    Enable/disable serve prefix cache\n"
        "  --max-ckpts N         Max serve prefix checkpoints\n"
        "  --prof                Enable per-phase timing breakdown\n"
        "  --version / -v        Print version\n"
        "  --help / -h           Show this help\n"
        "Diagnostics:\n"
        "  --spills              Audit .ze_info register spill bytes for every compiled kernel\n"
        "  --selftest-iq         Test all GGUF SOA-16 / R4_SOA16 kernels vs CPU reference\n"
        "  --selftest-gemm2-jobs Test Wave-3 fused gemm2_jobs across all 8 formats + M=1/4/8 parity\n"
        "  --selftest-kv         Test --kv-resident & --kv-grow bit-exact parity + rewind\n"
        "  --selftest-topk       Test Lightning indexer top-2048 kernel\n"
        "Environment switches (A/B & tuning):\n"
        "  NCSY_XE2_GEMM2_JOBS=1|0  Fused multi-matrix narrow GEMV job lists (default: 0)\n"
        "  NCSY_XE2_IQX=1|0         Wave-3 compact Xe2 IQ trunk kernels (default: 0)\n"
        "  NCSY_XE2_ROUTER=1|0      Wave-3 1-launch fused F32 MoE router (default: 1)\n"
        "  NCSY_KV_RESIDENT=N       Override --kv-resident cells\n"
        "  NCSY_KV_GROW=1|0         Override --kv-grow\n"
        "  NCSY_KV_HOST_DMA=1|0     Bulk VRAM-staged D2H prompt unstage (default: 1)\n"
        "  NCSY_KV_HOST_LAZY=1|0    Lazy host USM pinning until ctx > resident (default: 1)\n"
        "  NCSY_KV_GROW_INIT=N      Initial cell count for --kv-grow (default: 4096)\n",
        NCSY_VERSION);
}

// strata-nemochonk compatible entry points: --version, --info FILE [--kv], --serve (flags in any order)
static int strata_entry(int argc, char** argv) {
    bool serve = false, info = false, kv = false, spec_set = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--help" || a == "-h") { print_help(); return 0; }
        if (a == "--serve") serve = true;
        else if (a == "--info") info = true;
        else if (a == "--kv") kv = true;
    }
    std::string model;
    Opts o;
    o.chunk = 2048;
    ServeOpts so;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto nx = [&]() -> std::string { if (i + 1 >= argc) { std::fprintf(stderr, "missing value for %s\n", a.c_str()); std::exit(2); } return argv[++i]; };
        if (a == "--model") model = nx();
        else if (a == "--info") { if (i + 1 < argc && std::string(argv[i + 1]).rfind("--", 0) != 0) model = nx(); }
        else if (a == "--serve" || a == "--kv") {}
        else if (a == "--ctx") o.max_ctx = std::atoi(nx().c_str());
        else if (a == "--chunk" || a == "--tmax") o.chunk = std::atoi(nx().c_str());
        else if (a == "--kv-resident") o.kv_resident = std::atoi(nx().c_str());
        else if (a == "--kv-grow") o.kv_grow = 1;
        else if (a == "--no-kv-grow") o.kv_grow = 0;
        else if (a == "--ram-gib") o.ram_gib = std::atof(nx().c_str());
        else if (a == "--vram-gib") o.vram_gib = std::atof(nx().c_str());
        else if (a == "--reserve-gib") o.reserve_gib = std::atof(nx().c_str());
        else if (a == "--pool-gib") o.pool_gib = std::atof(nx().c_str());
        else if (a == "--prefix-cache") so.prefix_cache = std::atoi(nx().c_str()) != 0;
        else if (a == "--max-ckpts") so.max_ckpts = std::max(1, std::atoi(nx().c_str()));
        else if (a == "--parallel") o.parallel = std::max(1, std::min(Engine::kMaxParallel, std::atoi(nx().c_str())));
        else if (a == "--dmtp5") { o.dmtp5 = nx(); if (!spec_set) o.spec = true; spec_set = true; }
        else if (a == "--spec") { o.spec = std::atoi(nx().c_str()) != 0; spec_set = true; }
        else if (a == "--vision") o.vision = nx();
        else if (a == "--vision-mode") o.vision_gpu = (nx() == "gpu");
        else if (a == "--mtp-depth") o.mtp_depth = std::atoi(nx().c_str());
        else if (a == "--dcut") o.dcut = static_cast<float>(std::atof(nx().c_str()));
        else if (a == "--prof") o.prof = true;
        else {
            // flags of the CUDA engine that this one has no use for (drafter flags beyond --dmtp5/--spec, second card, CPU experts ...): accepted and ignored, said on stderr
            std::string val;
            if (i + 1 < argc && std::string(argv[i + 1]).rfind("--", 0) != 0) val = argv[++i];
            std::fprintf(stderr, "[ncsy] ignoring %s %s (not used by the SYCL engine)\n", a.c_str(), val.c_str());
        }
    }
    if (info && !serve) return cmd_info(model, kv);
    if (!serve) { std::fprintf(stderr, "strata-nemochonk: no command (use --serve --model PACK, --info FILE [--kv], --version, --help)\n"); return 1; }
    if (model.empty()) { std::fprintf(stderr, "strata-nemochonk: --serve needs --model PACK\n"); return 1; }
    if (o.chunk < 64 || o.chunk > 8192) o.chunk = 2048;
    o.pack = model;
    if (o.dmtp5.empty() && !spec_set) {
        const std::string found = auto_find_dmtp5(o.pack);
        if (!found.empty()) { o.dmtp5 = found; o.spec = true; std::fprintf(stderr, "[ncsy] auto-detected drafter %s (DMTP-5 ON by default; pass --spec 0 to disable)\n", found.c_str()); }
    }
    try {
        auto gpus = Engine::enumerate_l0_gpus();
        if (gpus.size() >= 2 && std::getenv("NCSY_SINGLE_GPU") == nullptr) {
            const int split = std::getenv("NCSY_SPLIT") ? std::atoi(std::getenv("NCSY_SPLIT")) : 20;
            Opts o0 = o; o0.dev_idx = 0; o0.layer_begin = 0; o0.layer_end = split; o0.spec = false; o0.dmtp5.clear();
            o0.alloc_rb = (o.spec && !o.dmtp5.empty());
            Opts o1 = o; o1.dev_idx = 1; o1.layer_begin = split; o1.layer_end = 40;
            Engine E0(gpus[0], 0, 0, split);
            Engine E1(gpus[1], 1, split, 40);
            std::fprintf(stderr, "[ncsy] dual-GPU layer split: GPU0 %s [0..%d), GPU1 %s [%d..40)\n",
                         gpus[0].get_info<sycl::info::device::name>().c_str(), split,
                         gpus[1].get_info<sycl::info::device::name>().c_str(), split);
            E0.load(o0);
            E1.load(o1);
            const int eff_slots = std::min(E0.num_slots, E1.num_slots);
            if (eff_slots > 1) return run_serve_multi(E0, &E1, so, eff_slots);
            return run_serve_dual(E0, E1, so);
        }
        Engine E;
        std::fprintf(stderr, "[ncsy] device %s\n", E.q.get_device().get_info<sycl::info::device::name>().c_str());
        E.load(o);
        if (E.num_slots > 1) return run_serve_multi(E, nullptr, so, E.num_slots);
        return run_serve(E, so);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "ncsy error: %s\n", e.what());
        return 1;
    }
}

int main(int argc, char** argv) {
    if (argc >= 2 && (std::string(argv[1]) == "--version" || std::string(argv[1]) == "-v")) {
        std::printf("strata-nemochonk %s (ncsy runtime, NemoChonk .strata v3.1, SYCL)\n", NCSY_VERSION);
        return 0;
    }
    for (int i = 1; i < argc; ++i) { const std::string a = argv[i]; if (a == "--help" || a == "-h") { print_help(); return 0; } }
    for (int i = 1; i < argc; ++i) { const std::string a = argv[i]; if (a == "--serve" || a == "--info" || a == "--model") return strata_entry(argc, argv); }
    for (int i = 1; i + 2 < argc; ++i) if (std::string(argv[i]) == "--decode-check") return decode_check(argv[i + 1], argv[i + 2]);
    for (int i = 1; i + 3 < argc; ++i) if (std::string(argv[i]) == "--bench-i8") return bench_i8(std::atoi(argv[i + 1]), std::atoi(argv[i + 2]), std::atoi(argv[i + 3]));
    for (int i = 1; i + 3 < argc; ++i) if (std::string(argv[i]) == "--bench-s4") return bench_s4(std::atoi(argv[i + 1]), std::atoi(argv[i + 2]), std::atoi(argv[i + 3]));
    for (int i = 1; i + 4 < argc; ++i) if (std::string(argv[i]) == "--bench-xmx") return bench_xmx(std::atoi(argv[i + 1]), std::atoi(argv[i + 2]), std::atoi(argv[i + 3]), std::atoi(argv[i + 4]));
    for (int i = 1; i < argc; ++i) if (std::string(argv[i]) == "--selftest-topk") return selftest_topk() ? 1 : 0;
    for (int i = 1; i < argc; ++i) if (std::string(argv[i]) == "--selftest-iq") return selftest_iq() ? 1 : 0;
    for (int i = 1; i < argc; ++i) if (std::string(argv[i]) == "--selftest-gemm2-jobs") return selftest_gemm2_jobs() ? 1 : 0;
    for (int i = 1; i < argc; ++i) if (std::string(argv[i]) == "--selftest-kv") return selftest_kv() ? 1 : 0;
    for (int i = 1; i + 4 < argc; ++i) if (std::string(argv[i]) == "--bench-gemv") return bench_gemv(std::atoi(argv[i + 1]), std::atoi(argv[i + 2]), std::atoi(argv[i + 3]), std::atoi(argv[i + 4]));
    for (int i = 1; i < argc; ++i) if (std::string(argv[i]) == "--spills") return report_spills();
    for (int i = 1; i < argc; ++i) if (std::string(argv[i]) == "--bench-launch") return bench_launch();
    Opts o;
    std::string prompts, dump;
    int gen = 16, bench_prefill = 0, bench_decode = 0;
    bool golden = false, golden_decode = false, spec_set = false;
    std::vector<int> speed_sizes;
    int speed_decode = 64;
    std::string speed_tokens;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto nx = [&]() -> std::string { if (i + 1 >= argc) { std::fprintf(stderr, "missing value for %s\n", a.c_str()); std::exit(2); } return argv[++i]; };
        if (a == "--pack") o.pack = nx();
        else if (a == "--idx") o.idx = nx();
        else if (a == "--dmtp5") { o.dmtp5 = nx(); if (!spec_set) o.spec = true; spec_set = true; }
        else if (a == "--spec") { o.spec = std::atoi(nx().c_str()) != 0; spec_set = true; }
        else if (a == "--vision") o.vision = nx();
        else if (a == "--vision-mode") o.vision_gpu = (nx() == "gpu");
        else if (a == "--mtp-depth") o.mtp_depth = std::atoi(nx().c_str());
        else if (a == "--dcut") o.dcut = static_cast<float>(std::atof(nx().c_str()));
        else if (a == "--prompts") prompts = nx();
        else if (a == "--gen") gen = std::atoi(nx().c_str());
        else if (a == "--dump") dump = nx();
        else if (a == "--chunk") o.chunk = std::atoi(nx().c_str());
        else if (a == "--ctx") o.max_ctx = std::atoi(nx().c_str());
        else if (a == "--kv-resident") o.kv_resident = std::atoi(nx().c_str());
        else if (a == "--kv-grow") o.kv_grow = 1;
        else if (a == "--no-kv-grow") o.kv_grow = 0;
        else if (a == "--pool-gib") o.pool_gib = std::atof(nx().c_str());
        else if (a == "--vram-gib") o.vram_gib = std::atof(nx().c_str());
        else if (a == "--reserve-gib") o.reserve_gib = std::atof(nx().c_str());
        else if (a == "--ram-gib") o.ram_gib = std::atof(nx().c_str());
        else if (a == "--prof") o.prof = true;
        else if (a == "--golden") golden = true;
        else if (a == "--golden-decode") golden = golden_decode = true;
        else if (a == "--bench-prefill") bench_prefill = std::atoi(nx().c_str());
        else if (a == "--speed") { std::istringstream ss(nx()); std::string t; while (std::getline(ss, t, '_')) { std::istringstream s2(t); std::string u; while (std::getline(s2, u, ',')) speed_sizes.push_back(std::atoi(u.c_str())); } }
        else if (a == "--speed-decode") speed_decode = std::atoi(nx().c_str());
        else if (a == "--speed-tokens") speed_tokens = nx();
        else if (a == "--bench-decode") bench_decode = std::atoi(nx().c_str());
        else { std::fprintf(stderr, "unknown arg %s\n", a.c_str()); return 2; }
    }
    if (o.dmtp5.empty() && !spec_set && !golden && !bench_prefill) {
        const std::string found = auto_find_dmtp5(o.pack);
        if (!found.empty()) { o.dmtp5 = found; o.spec = true; std::fprintf(stderr, "[ncsy] auto-detected drafter %s (DMTP-5 ON by default; pass --spec 0 to disable)\n", found.c_str()); }
    }
    try {
        Engine E;
        std::fprintf(stderr, "[ncsy] device %s\n", E.q.get_device().get_info<sycl::info::device::name>().c_str());
        E.load(o);
        const int V = E.V;
        std::FILE* df = dump.empty() ? nullptr : std::fopen(dump.c_str(), "wb");
        if (!prompts.empty()) {
            std::ifstream f(prompts);
            std::string line;
            while (std::getline(f, line)) {
                std::istringstream ss(line);
                std::string name;
                ss >> name;
                std::vector<int32_t> ids;
                int x;
                while (ss >> x) ids.push_back(x);
                if (ids.empty()) continue;
                E.reset();
                if (golden) {  // teacher-forced: top-64 + logsumexp of every position
                    const double g0 = now_s();
                    int32_t hdr[3] = {static_cast<int32_t>(name.size()), static_cast<int32_t>(ids.size()), static_cast<int32_t>(ids.size())};
                    std::fwrite(hdr, 4, 3, df);
                    std::fwrite(name.data(), 1, name.size(), df);
                    E.all_cb = [&](const float* l, int, int nr) {
                        for (int r = 0; r < nr; ++r) {
                            int32_t tid[64]; float tv[64], lse;
                            topk64(l + static_cast<size_t>(r) * V, V, tid, tv, &lse);
                            std::fwrite(tid, 4, 64, df); std::fwrite(tv, 4, 64, df); std::fwrite(&lse, 4, 1, df);
                        }
                    };
                    if (golden_decode) {  // the same positions one token at a time through the decode kernels (M=1 GEMVs, lane-contiguous experts, no-sync MoE)
                        E.all_cb = nullptr;
                        std::vector<float> l1;
                        for (size_t i = 0; i < ids.size(); ++i) {
                            E.forward(&ids[i], 1, &l1, 1);
                            int32_t tid[64]; float tv[64], lse;
                            topk64(l1.data(), V, tid, tv, &lse);
                            std::fwrite(tid, 4, 64, df); std::fwrite(tv, 4, 64, df); std::fwrite(&lse, 4, 1, df);
                        }
                    } else {
                    E.forward(ids.data(), static_cast<int>(ids.size()), nullptr, 0);
                    }
                    E.all_cb = nullptr;
                    std::printf("golden %s: %zu positions in %.1fs\n", name.c_str(), ids.size(), now_s() - g0);
                    std::fflush(stdout);
                    continue;
                }
                const double t0 = now_s();
                std::vector<int32_t> gens;
                double t1 = 0, t2 = 0, t3 = 0;
                if (E.mtp.loaded && E.o.spec && !df) {
                    E.mtp.reset_stats();
                    E.forward_prompt_mtp(ids.data(), static_cast<int>(ids.size()));
                    t1 = now_s();
                    int32_t nxt = E.next_token_greedy();
                    gens.push_back(nxt);
                    mtp_note_tokens(E, &nxt, 1);
                    t2 = now_s();
                    std::vector<int32_t> em;
                    bool stop = false;
                    while (static_cast<int>(gens.size()) < gen && nxt != 2 && !stop) {
                        const int budget = gen - static_cast<int>(gens.size());
                        mtp_spec_cycle(E, nxt, budget, em, stop);
                        for (int32_t tok : em) gens.push_back(tok);
                        if (!em.empty()) nxt = em.back();
                        else break;
                    }
                    t3 = now_s();
                    std::printf("%s prompt %zu gen", name.c_str(), ids.size());
                    for (auto g : gens) std::printf(" %d", g);
                    const double ar = E.mtp.drafted ? (100.0 * E.mtp.accepted / E.mtp.drafted) : 0.0;
                    const double tpc = E.mtp.cycles ? (static_cast<double>(E.mtp.emitted) / E.mtp.cycles) : 1.0;
                    std::printf("  | prefill %.2fs (%.1f tok/s) spec-decode %.1f tok/s (acc %.1f%% %llu/%llu [look %llu/%llu, mtp %llu/%llu], %.2f tok/cyc, draft %.1fms ver %.1fms)\n",
                                t1 - t0, ids.size() / (t1 - t0), (gens.size() > 1) ? (gens.size() - 1) / (t3 - t2) : 0.0,
                                ar, static_cast<unsigned long long>(E.mtp.accepted), static_cast<unsigned long long>(E.mtp.drafted),
                                static_cast<unsigned long long>(E.mtp.look_accepted), static_cast<unsigned long long>(E.mtp.look_drafted),
                                static_cast<unsigned long long>(E.mtp.mtp_accepted), static_cast<unsigned long long>(E.mtp.mtp_drafted),
                                tpc, E.mtp.t_draft * 1e3, E.mtp.t_verify * 1e3);
                    std::fflush(stdout);
                    continue;
                }
                std::vector<float> lg;
                const int nlog = std::min<int>(64, static_cast<int>(ids.size()));
                E.forward(ids.data(), static_cast<int>(ids.size()), &lg, nlog);
                const int logged = static_cast<int>(lg.size() / V);
                t1 = now_s();
                // The final chunk may produce fewer rows than the requested cap.
                if (df) {
                    int32_t hdr[3] = {static_cast<int32_t>(name.size()), logged, static_cast<int32_t>(ids.size())};
                    std::fwrite(hdr, 4, 3, df);
                    std::fwrite(name.data(), 1, name.size(), df);
                    for (int r = 0; r < logged; ++r) {
                        int32_t tid[64]; float tv[64], lse;
                        topk64(lg.data() + static_cast<size_t>(r) * V, V, tid, tv, &lse);
                        std::fwrite(tid, 4, 64, df); std::fwrite(tv, 4, 64, df); std::fwrite(&lse, 4, 1, df);
                    }
                }
                int32_t nxt = E.next_token_greedy_from(lg.data() + static_cast<size_t>(logged - 1) * V);
                gens.push_back(nxt);
                t2 = now_s();
                for (int g = 1; g < gen; ++g) {
                    std::vector<float> l1;
                    E.forward(&nxt, 1, &l1, 1);
                    if (df) {
                        int32_t tid[64]; float tv[64], lse;
                        topk64(l1.data(), V, tid, tv, &lse);
                        std::fwrite(tid, 4, 64, df); std::fwrite(tv, 4, 64, df); std::fwrite(&lse, 4, 1, df);
                    }
                    nxt = E.next_token_greedy_from(l1.data());
                    gens.push_back(nxt);
                }
                t3 = now_s();
                std::printf("%s prompt %zu gen", name.c_str(), ids.size());
                for (auto g : gens) std::printf(" %d", g);
                std::printf("  | prefill %.2fs (%.1f tok/s) decode %.1f tok/s (incl. host argmax)\n", t1 - t0, ids.size() / (t1 - t0), (gen > 1) ? (gen - 1) / (t3 - t2) : 0.0);
                std::fflush(stdout);
            }
        }
        if (df) std::fclose(df);
        if (!speed_sizes.empty()) {
            // speed rows: real token stream (cycled), prefill at each size then a greedy decode at that context; JSON to stdout lines "SPEED {...}"
            std::vector<int32_t> pool_ids;
            {
                std::ifstream f(speed_tokens);
                std::string line;
                while (std::getline(f, line)) {
                    std::istringstream ss(line);
                    std::string nm;
                    ss >> nm;
                    int x;
                    while (ss >> x) pool_ids.push_back(x);
                }
            }
            if (pool_ids.empty()) { std::fprintf(stderr, "no --speed-tokens\n"); return 2; }
            for (int P : speed_sizes) {
                std::vector<int32_t> ids(P);
                for (int i = 0; i < P; ++i) ids[i] = pool_ids[i % pool_ids.size()];
                E.reset();
                E.n_hit = E.n_miss = E.n_ram_hit = E.n_disk_hit = 0;
                E.mtp.reset_stats();
                const bool use_spec = E.mtp.loaded && E.o.spec;
                const double t0 = now_s();
                if (use_spec) E.forward_prompt_mtp(ids.data(), P);
                else E.forward(ids.data(), P, nullptr, 1);
                const double t1 = now_s();
                E.fold_counters();
                const long h1 = E.n_hit, m1 = E.n_miss, rr1 = E.n_ram_hit, dd1 = E.n_disk_hit;
                if (o.prof) { for (auto& kv : E.prof.t) std::printf("PROF-PREFILL %-14s %8.3fs  calls %ld\n", kv.first.c_str(), kv.second, E.prof.n[kv.first]); E.prof.t.clear(); E.prof.n.clear(); }
                // decode: the first token from the prefill logits, then speed_decode steps
                int32_t tok = E.next_token_greedy();
                if (use_spec) mtp_note_tokens(E, &tok, 1);
                E.fold_counters();
                E.n_hit = E.n_miss = 0;
                int produced = 0;
                const double d0 = now_s();
                if (use_spec) {
                    std::vector<int32_t> em;
                    bool stop = false;
                    while (produced < speed_decode) {
                        const int budget = speed_decode - produced;
                        mtp_spec_cycle(E, tok, budget, em, stop);
                        produced += static_cast<int>(em.size());
                        if (!em.empty()) tok = em.back();
                        else break;
                        // In speed benchmark, if EOS is reached keep decoding with a non-EOS token so full count is timed
                        if (stop && produced < speed_decode) { tok = pool_ids[produced % pool_ids.size()]; mtp_note_tokens(E, &tok, 1); stop = false; }
                    }
                } else {
                    for (int g = 0; g < speed_decode; ++g) {
                        E.forward(&tok, 1, nullptr, 1);
                        tok = E.next_token_greedy();
                        ++produced;
                    }
                }
                const double d1 = now_s();
                E.fold_counters();
                if (use_spec) {
                    const double tpc = E.mtp.cycles ? static_cast<double>(E.mtp.emitted) / E.mtp.cycles : 1.0;
                    std::printf("SPEED {\"prefill_tokens\": %d, \"prefill_s\": %.3f, \"prefill_tok_s\": %.1f, \"decode_tokens\": %d, \"decode_s\": %.3f, \"decode_tok_s\": %.2f, "
                                "\"mtp_cycles\": %llu, \"mtp_drafted\": %llu, \"mtp_accepted\": %llu, \"look_cycles\": %llu, \"look_accepted\": %llu, \"mtp_tok_per_cyc\": %.2f, \"mtp_draft_ms\": %.1f, \"mtp_verify_ms\": %.1f, \"mtp_post_ms\": %.1f, "
                                "\"prefill_expert_layer_hits\": %ld, \"prefill_expert_layer_misses\": %ld, \"decode_expert_hits\": %ld, \"decode_expert_misses\": %ld, \"misses_from_ram_tier\": %ld, \"misses_from_pack_file\": %ld, \"vram_free_gib\": %.2f}\n",
                                P, t1 - t0, P / (t1 - t0), produced, d1 - d0, produced / (d1 - d0),
                                static_cast<unsigned long long>(E.mtp.cycles), static_cast<unsigned long long>(E.mtp.drafted), static_cast<unsigned long long>(E.mtp.accepted),
                                static_cast<unsigned long long>(E.mtp.look_cycles), static_cast<unsigned long long>(E.mtp.look_accepted),
                                tpc, E.mtp.t_draft * 1e3, E.mtp.t_verify * 1e3, E.mtp.t_post * 1e3,
                                h1, m1, E.n_hit, E.n_miss, rr1, dd1, E.free_gib());
                } else {
                    std::printf("SPEED {\"prefill_tokens\": %d, \"prefill_s\": %.3f, \"prefill_tok_s\": %.1f, \"decode_tokens\": %d, \"decode_s\": %.3f, \"decode_tok_s\": %.2f, "
                                "\"prefill_expert_layer_hits\": %ld, \"prefill_expert_layer_misses\": %ld, \"decode_expert_hits\": %ld, \"decode_expert_misses\": %ld, \"misses_from_ram_tier\": %ld, \"misses_from_pack_file\": %ld, \"vram_free_gib\": %.2f}\n",
                                P, t1 - t0, P / (t1 - t0), produced, d1 - d0, produced / (d1 - d0), h1, m1, E.n_hit, E.n_miss, rr1, dd1, E.free_gib());
                }
                std::fflush(stdout);
            }
        }
        if (std::getenv("NCSY_CACHE_VERIFY")) E.verify_cache();
        if (bench_prefill > 0) {
            std::vector<int32_t> ids(bench_prefill);
            for (int i = 0; i < bench_prefill; ++i) ids[i] = 1000 + (i * 7919) % 50000;
            E.reset();
            const double t0 = now_s();
            E.forward(ids.data(), bench_prefill, nullptr, 1);
            const double t1 = now_s();
            std::printf("BENCH prefill %d tokens: %.2fs = %.1f tok/s (expert hits %ld misses %ld)\n", bench_prefill, t1 - t0, bench_prefill / (t1 - t0), E.n_hit, E.n_miss);
            if (bench_decode > 0) {
                int32_t tok = ids.back();
                E.n_hit = E.n_miss = 0;
                if (o.prof) { for (auto& kv : E.prof.t) std::printf("PROF-PREFILL %-14s %8.3fs  calls %ld\n", kv.first.c_str(), kv.second, E.prof.n[kv.first]); E.prof.t.clear(); E.prof.n.clear(); }
                const double d0 = now_s();
                for (int g = 0; g < bench_decode; ++g) {
                    E.forward(&tok, 1, nullptr, 1);
                    tok = E.next_token_greedy();
                }
                const double d1 = now_s();
                std::printf("BENCH decode %d tokens: %.2fs = %.2f tok/s (expert hits %ld misses %ld)\n", bench_decode, d1 - d0, bench_decode / (d1 - d0), E.n_hit, E.n_miss);
            }
        }
        if (o.prof) for (auto& kv : E.prof.t) std::printf("PROF %-14s %8.3fs  calls %ld\n", kv.first.c_str(), kv.second, E.prof.n[kv.first]);
        std::printf("expert hits %ld misses %ld (from the RAM tier %ld, from the pack file %ld) resident %d ram-tier %d\n", E.n_hit, E.n_miss, E.n_ram_hit, E.n_disk_hit, E.n_resident, E.n_ram);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "ncsy error: %s\n", e.what());
        return 1;
    }
    return 0;
}
