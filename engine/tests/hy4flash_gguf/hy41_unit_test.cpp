// Standalone unit test for Hy4.1-flash support in Strata (own_rows + Engram FP8/IQ4_NL + 15-format pgemm/dense_gemm).
#include "strata/hy4flash_gguf/cpu/own_rows.hpp"
#include "strata/hy4flash_gguf/fp8.hpp"
#if defined(STRATA_HY41_TEST_PGEMM)
#include "strata/hy4flash_gguf/kv_cache.hpp"
#include "strata/hy4flash_gguf/own_decode.hpp"
#include "pgemm/dense_gemm.hpp"
#include "pgemm/prompt_gemm.hpp"
#include "own/act_format.hpp"
#include <cuda_runtime.h>
#endif

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

int main() {
    namespace rows = strata::hy4_flash::cpu::own_rows;
    int fails = 0;
    auto check = [&](bool ok, const char* msg) {
        if (!ok) {
            std::fprintf(stderr, "FAIL: %s\n", msg);
            ++fails;
        }
    };

    struct Case { int type; int elems; std::size_t bytes; const char* name; };
    const Case cases[] = {
        {rows::kTypeQ4_0,    32,  18,  "Q4_0"},
        {rows::kTypeQ4_1,    32,  20,  "Q4_1"},
        {rows::kTypeQ5_0,    32,  22,  "Q5_0"},
        {rows::kTypeQ5_1,    32,  24,  "Q5_1"},
        {rows::kTypeQ8_0,    32,  34,  "Q8_0"},
        {rows::kTypeQ2_K,    256, 84,  "Q2_K"},
        {rows::kTypeQ3_K,    256, 110, "Q3_K"},
        {rows::kTypeQ4_K,    256, 144, "Q4_K"},
        {rows::kTypeQ5_K,    256, 176, "Q5_K"},
        {rows::kTypeQ6_K,    256, 210, "Q6_K"},
        {rows::kTypeIQ2_XXS, 256, 66,  "IQ2_XXS"},
        {rows::kTypeIQ2_XS,  256, 74,  "IQ2_XS"},
        {rows::kTypeIQ2_S,   256, 82,  "IQ2_S"},
        {rows::kTypeIQ3_XXS, 256, 98,  "IQ3_XXS"},
        {rows::kTypeIQ1_S,   256, 50,  "IQ1_S"},
        {rows::kTypeIQ4_NL,  32,  18,  "IQ4_NL"},
        {rows::kTypeIQ3_S,   256, 110, "IQ3_S"},
        {rows::kTypeIQ4_XS,  256, 136, "IQ4_XS"},
        {rows::kTypeIQ1_M,   256, 56,  "IQ1_M"},
        {rows::kTypeMXFP4,   32,  17,  "MXFP4"},
        {rows::kTypeNVFP4,   64,  36,  "NVFP4"},
        {rows::kTypeQ1_0,    128, 18,  "Q1_0"},
        {rows::kTypeQ2_0,    64,  18,  "Q2_0"},
    };
    for (const auto& c : cases) {
        check(rows::type_supported(c.type), c.name);
        check(rows::block_elems(c.type) == c.elems, c.name);
        check(rows::block_bytes(c.type) == c.bytes, c.name);
        check(rows::row_bytes(c.type, 1536) == (std::size_t(1536) / c.elems) * c.bytes, c.name);
    }

    // Engram IQ4_NL (type 20): 32 values / 18 bytes.
    check(rows::block_elems(rows::kTypeIQ4_NL) == 32, "IQ4_NL elems");
    check(rows::block_bytes(rows::kTypeIQ4_NL) == 18, "IQ4_NL bytes");

    // Verify dequant_iq4_nl_row: scale = 1.0 (fp16 0x3C00), nibble 0 -> -127, nibble 15 -> +113.
    {
        std::uint8_t blk[18] = {};
        blk[0] = 0x00;
        blk[1] = 0x3C;
        blk[2] = 0xF0;  // lo=0 (-127), hi=15 (+113)
        float out[32] = {};
        strata::hy4_flash::dequant_iq4_nl_row(blk, 32, out);
        check(out[0] == -127.0f, "IQ4_NL lo=0 -> -127");
        check(out[16] == 113.0f, "IQ4_NL hi=15 -> +113");
    }

    // Verify dequant_f8_e4m3_row (AngelSlim Engram FP8 without scale): 0x38 -> 1.0, 0xB8 -> -1.0.
    {
        const std::uint8_t src[4] = {0x00, 0x38, 0xB8, 0x7F};
        float out[4] = {};
        strata::hy4_flash::dequant_f8_e4m3_row(src, 4, out);
        check(out[0] == 0.0f, "FP8 0x00 -> 0.0");
        check(out[1] == 1.0f, "FP8 0x38 -> 1.0");
        check(out[2] == -1.0f, "FP8 0xB8 -> -1.0");
        check(std::isnan(out[3]), "FP8 0x7F -> NaN");
    }

#if defined(STRATA_HY41_TEST_PGEMM)
    // Verify all 23 quantized formats in pgemm (MMA vs dp4a), own::mmvq, own_rows CPU, and dense_gemm dequant_f32.
    namespace pg = strata::hy4_flash::pgemm;
    namespace own = strata::hy4_flash::own;
    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) == cudaSuccess && dev_count > 0 && pg::built()) {
        const Case pg_cases[] = {
            {pg::kTypeQ4_0,    32,  18,  "pg:Q4_0"},
            {pg::kTypeQ4_1,    32,  20,  "pg:Q4_1"},
            {pg::kTypeQ5_0,    32,  22,  "pg:Q5_0"},
            {pg::kTypeQ5_1,    32,  24,  "pg:Q5_1"},
            {pg::kTypeQ8_0,    32,  34,  "pg:Q8_0"},
            {pg::kTypeQ2_K,    256, 84,  "pg:Q2_K"},
            {pg::kTypeQ3_K,    256, 110, "pg:Q3_K"},
            {pg::kTypeQ4_K,    256, 144, "pg:Q4_K"},
            {pg::kTypeQ5_K,    256, 176, "pg:Q5_K"},
            {pg::kTypeQ6_K,    256, 210, "pg:Q6_K"},
            {pg::kTypeIQ2_XXS, 256, 66,  "pg:IQ2_XXS"},
            {pg::kTypeIQ2_XS,  256, 74,  "pg:IQ2_XS"},
            {pg::kTypeIQ3_XXS, 256, 98,  "pg:IQ3_XXS"},
            {pg::kTypeIQ1_S,   256, 50,  "pg:IQ1_S"},
            {pg::kTypeIQ4_NL,  32,  18,  "pg:IQ4_NL"},
            {pg::kTypeIQ3_S,   256, 110, "pg:IQ3_S"},
            {pg::kTypeIQ2_S,   256, 82,  "pg:IQ2_S"},
            {pg::kTypeIQ4_XS,  256, 136, "pg:IQ4_XS"},
            {pg::kTypeIQ1_M,   256, 56,  "pg:IQ1_M"},
            {pg::kTypeMXFP4,   32,  17,  "pg:MXFP4"},
            {pg::kTypeNVFP4,   64,  36,  "pg:NVFP4"},
            {pg::kTypeQ1_0,    128, 18,  "pg:Q1_0"},
            {pg::kTypeQ2_0,    64,  18,  "pg:Q2_0"},
        };
        constexpr int M = 16, N = 8, K = 512;
        std::vector<float> h_x(N * K);
        for (int i = 0; i < N * K; ++i) h_x[i] = std::sin(0.13f * float(i + 1)) * 1.5f;

        float* d_x = nullptr;
        void* d_xq = nullptr;
        void* d_dec_x = nullptr;
        int32_t* d_bounds = nullptr;
        int32_t* d_ids = nullptr;
        float* d_out_mma = nullptr;
        float* d_out_dp4a = nullptr;
        float* d_out_mv = nullptr;
        float* d_wf32 = nullptr;
        cudaMalloc(&d_x, h_x.size() * sizeof(float));
        cudaMalloc(&d_xq, pg::q8_bytes(N, K));
        cudaMalloc(&d_dec_x, own::act_size(K, N));
        cudaMalloc(&d_bounds, 2 * sizeof(int32_t));
        cudaMalloc(&d_ids, N * sizeof(int32_t));
        cudaMalloc(&d_out_mma, M * N * sizeof(float));
        cudaMalloc(&d_out_dp4a, M * N * sizeof(float));
        cudaMalloc(&d_out_mv, M * N * sizeof(float));
        cudaMalloc(&d_wf32, M * K * sizeof(float));
        cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice);
        const int32_t h_bounds[2] = {0, N};
        cudaMemcpy(d_bounds, h_bounds, sizeof(h_bounds), cudaMemcpyHostToDevice);
        cudaStream_t st = nullptr;
        cudaStreamCreate(&st);
        pg::iota(d_ids, N, st);
        pg::quantize(d_x, nullptr, d_xq, pg::kTypeQ8_0, K, K, N, st);
        own::quantize_act(d_x, d_dec_x, K, N, st);
        cudaStreamSynchronize(st);

        // Read quantized activations back to host so CPU reference uses exact same quantized x.
        std::vector<std::uint8_t> h_xq(pg::q8_bytes(N, K));
        cudaMemcpy(h_xq.data(), d_xq, h_xq.size(), cudaMemcpyDeviceToHost);
        std::vector<float> h_x_deq(N * K);
        const int nblk = K / 32;
        for (int n = 0; n < N; ++n) {
            for (int b = 0; b < nblk; ++b) {
                const std::uint8_t* p = h_xq.data() + (std::size_t(n) * nblk + b) * strata::hy4_flash::own::kActBlockBytes;
                float d = 0.f;
                std::memcpy(&d, p, 4);
                const std::int8_t* q = reinterpret_cast<const std::int8_t*>(p + 8);
                for (int i = 0; i < 32; ++i) h_x_deq[n * K + b * 32 + i] = d * float(q[i]);
            }
        }

        pg::Context ctx;
        std::uint32_t rng = 0x12345678u;
        auto next_u8 = [&]() -> std::uint8_t {
            rng = rng * 1664525u + 1013904223u;
            return static_cast<std::uint8_t>(rng >> 24);
        };
        auto set_fp16 = [](std::uint8_t* p, std::uint16_t h) {
            p[0] = static_cast<std::uint8_t>(h & 0xFFu);
            p[1] = static_cast<std::uint8_t>(h >> 8);
        };

        for (const auto& c : pg_cases) {
            check(pg::supported(c.type), c.name);
            check(pg::fits(c.type, M), c.name);
            check(pg::dequant_supported(c.type), c.name);
            const std::size_t wbytes = pg::matrix_bytes(c.type, M, K);
            check(wbytes == std::size_t(M) * (K / c.elems) * c.bytes, c.name);

            std::vector<std::uint8_t> h_w(wbytes);
            for (auto& b : h_w) b = next_u8();
            // Ensure all block scale fields are finite normal values (~0.125..0.5).
            const int bpr = K / c.elems;
            const std::uint16_t fp16_scales[4] = {0x3000u, 0x3400u, 0x3800u, 0xB400u};
            for (int r = 0; r < M; ++r) {
                for (int b = 0; b < bpr; ++b) {
                    std::uint8_t* blk = h_w.data() + (std::size_t(r) * bpr + b) * c.bytes;
                    const std::uint16_t s0 = fp16_scales[(r + b) & 3];
                    const std::uint16_t s1 = fp16_scales[(r + b + 1) & 3];
                    if (c.type == pg::kTypeQ2_K) { set_fp16(blk + 80, s0); set_fp16(blk + 82, s1); }
                    else if (c.type == pg::kTypeQ3_K) { set_fp16(blk + 108, s0); }
                    else if (c.type == pg::kTypeQ4_K || c.type == pg::kTypeQ5_K ||
                             c.type == pg::kTypeQ4_1 || c.type == pg::kTypeQ5_1) { set_fp16(blk, s0); set_fp16(blk + 2, s1); }
                    else if (c.type == pg::kTypeQ6_K) { set_fp16(blk + 208, s0); }
                    else if (c.type == pg::kTypeIQ1_M) {
                        for (int k = 0; k < 4; ++k) {
                            std::uint16_t sc = static_cast<std::uint16_t>(blk[48 + 2 * k] | (blk[49 + 2 * k] << 8));
                            sc = static_cast<std::uint16_t>((sc & 0x0FFFu) | (((s0 >> (4 * k)) & 0x0Fu) << 12));
                            set_fp16(blk + 48 + 2 * k, sc);
                        }
                    }
                    else if (c.type == pg::kTypeMXFP4) { blk[0] = static_cast<std::uint8_t>(125 + ((r + b) & 3)); }
                    else if (c.type == pg::kTypeNVFP4) {
                        for (int k = 0; k < 4; ++k) blk[k] = static_cast<std::uint8_t>(0x30u + ((r + b + k) & 7));
                    } else {
                        set_fp16(blk, s0);
                    }
                }
            }

            void* d_w = nullptr;
            cudaMalloc(&d_w, wbytes);
            cudaMemcpy(d_w, h_w.data(), wbytes, cudaMemcpyHostToDevice);

            // Reference dequant via dense_gemm::dequant_f32
            check(pg::dequant_f32(c.type, d_w, 0, M, K, d_wf32, nullptr), c.name);
            std::vector<float> h_wf32(M * K);
            cudaMemcpy(h_wf32.data(), d_wf32, M * K * sizeof(float), cudaMemcpyDeviceToHost);

            pg::Product prod;
            prod.w = d_w; prod.type = c.type; prod.w_rows = M; prod.w_cols = K;
            prod.expert_bytes = wbytes; prod.n = 1; prod.xq = d_xq;
            prod.bounds = d_bounds; prod.ids = d_ids; prod.total_rows = N;
            prod.max_rows = N; prod.ld_dst = M;

            prod.dst = d_out_mma;
            pg::test_force(0, 0);
            ctx.run(prod, nullptr);

            prod.dst = d_out_dp4a;
            pg::test_force(1, 0);
            ctx.run(prod, nullptr);
            pg::test_force(0, -1);

            check(own::mmvq_supported(c.type), c.name);
            check(own::mmvq_weight_bytes(c.type, K, M) == wbytes, c.name);
            own::mmvq(c.type, d_w, d_dec_x, d_out_mv, K, M, N, st);
            cudaStreamSynchronize(st);

            std::vector<float> h_mma(M * N), h_dp4a(M * N), h_mv(M * N);
            cudaMemcpy(h_mma.data(), d_out_mma, M * N * sizeof(float), cudaMemcpyDeviceToHost);
            cudaMemcpy(h_dp4a.data(), d_out_dp4a, M * N * sizeof(float), cudaMemcpyDeviceToHost);
            cudaMemcpy(h_mv.data(), d_out_mv, M * N * sizeof(float), cudaMemcpyDeviceToHost);
            cudaFree(d_w);

            // Also verify CPU own_rows dot product against the exact same reference.
            const auto cpu_fn = rows::best().for_type(c.type);
            check(cpu_fn != nullptr, c.name);
            std::vector<float> h_cpu(M * N, 0.f);
            if (cpu_fn != nullptr) {
                const void* act_ptrs[N];
                float* out_ptrs[N];
                for (int n = 0; n < N; ++n) {
                    act_ptrs[n] = h_xq.data() + std::size_t(n) * nblk * strata::hy4_flash::own::kActBlockBytes;
                    out_ptrs[n] = h_cpu.data() + std::size_t(n) * M;
                }
                cpu_fn(h_w.data(), rows::row_bytes(c.type, K), K, act_ptrs, N, 0, M, out_ptrs);
            }

            float max_mma_dp4a = 0.f, max_ref_err = 0.f, max_mv_err = 0.f, max_cpu_err = 0.f, max_ref_mag = 1.f;
            for (int n = 0; n < N; ++n) {
                for (int m = 0; m < M; ++m) {
                    double ref = 0.0;
                    for (int k = 0; k < K; ++k) ref += double(h_wf32[m * K + k]) * double(h_x_deq[n * K + k]);
                    const float vm = h_mma[n * M + m];
                    const float vd = h_dp4a[n * M + m];
                    const float vmv = h_mv[n * M + m];
                    const float vc = h_cpu[n * M + m];
                    max_mma_dp4a = std::fmax(max_mma_dp4a, std::fabs(vm - vd));
                    max_ref_err = std::fmax(max_ref_err, std::fabs(vm - float(ref)));
                    max_mv_err = std::fmax(max_mv_err, std::fabs(vmv - float(ref)));
                    max_cpu_err = std::fmax(max_cpu_err, std::fabs(vc - float(ref)));
                    max_ref_mag = std::fmax(max_ref_mag, std::fabs(float(ref)));
                }
            }
            const bool ok = std::isfinite(max_mma_dp4a) && std::isfinite(max_ref_err) &&
                            std::isfinite(max_mv_err) && std::isfinite(max_cpu_err) &&
                            max_mma_dp4a <= 1e-4f * max_ref_mag && max_ref_err <= 1e-3f * max_ref_mag &&
                            max_mv_err <= 1e-3f * max_ref_mag && max_cpu_err <= 1e-3f * max_ref_mag;
            if (!ok) {
                std::fprintf(stderr, "FAIL: %s (mma_vs_dp4a=%.6g, mma_vs_ref=%.6g, mv_vs_ref=%.6g, cpu_vs_ref=%.6g, mag=%.6g)\n",
                             c.name, max_mma_dp4a, max_ref_err, max_mv_err, max_cpu_err, max_ref_mag);
                ++fails;
            }
        }
        cudaStreamDestroy(st);
        cudaFree(d_x); cudaFree(d_xq); cudaFree(d_dec_x); cudaFree(d_bounds); cudaFree(d_ids);
        cudaFree(d_out_mma); cudaFree(d_out_dp4a); cudaFree(d_out_mv); cudaFree(d_wf32);

        // Verify --elastic CUDA VMM grow + shrink on NVFP4 KV cache (4 blocks x 32768 max_pos).
        {
            strata::hy4_flash::KvCache kv;
            std::string kerr;
            const bool init_ok = strata::hy4_flash::kv_cache_init(
                kv, 4, 512, 64, 32768, strata::hy4_flash::kKvNvfp4, kerr, true);
            check(init_ok, "elastic kv_cache_init");
            if (init_ok && kv.elastic) {
                const std::size_t m0 = strata::hy4_flash::kv_cache_mapped_bytes(kv);
                check(strata::hy4_flash::kv_cache_ensure_mapped(kv, 32768, kerr), "elastic grow 32768");
                const std::size_t m1 = strata::hy4_flash::kv_cache_mapped_bytes(kv);
                check(m1 > m0, "elastic mapped bytes grew");
                strata::hy4_flash::kv_cache_shrink(kv, 256);
                const std::size_t m2 = strata::hy4_flash::kv_cache_mapped_bytes(kv);
                check(m2 == m0, "elastic shrink restored initial mapped bytes");
            }
        }
    }
#endif

    if (fails == 0) {
        std::printf("hy41_unit_test: PASS (23 own_rows + F8_E4M3 + 23 mmvq/pgemm/dense_gemm GPU formats + elastic VMM)\n");
        return 0;
    }
    std::printf("hy41_unit_test: FAIL (%d error(s))\n", fails);
    return 1;
}
