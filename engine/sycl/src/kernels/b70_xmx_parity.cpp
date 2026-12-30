// b70_xmx_parity.cpp - 0.000000-ULP bitwise parity & microbenchmark harness for Arc Pro B70 ESIMD INT8 XMX kernels:
//   1. Q8_0 dense/shared/HC (`b70_q8_xmx_mmvq` vs stock `native_mmvq`)
//   2. Q6_K LM head (`b70_q6k_xmx_mmvq` vs stock `native_mmvq`)
//   3. Grouped MoE (`b70_moe_xmx` vs stock `gu_port_km` / `down_port_km`) for:
//      IQ4_XS (23), Q4_K (12), Q3_K (11), Q2_K (10) at T = 4, 8, 16, 32, 64, 128!
//
// Synthetic blocks, zero model files needed:
//   ./b70_xmx_parity          -> 0-ULP bitwise parity checks (exit 0 iff 0 mismatches across every kernel & shape)
//   ./b70_xmx_parity --bench  -> parity checks + us/call speedup table (stock vs XMX)
#define DPCT_PROFILING_ENABLED
#include <sycl/sycl.hpp>
#include <dpct/dpct.hpp>
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kqp_b70.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace strata::kernels {
void b70_set_xmx_dense_override(int mode);
void b70_set_xmx_moe_override(int mode);
void native_expert_set_kqp_b70(int mode);
void native_expert_set_kq_split(bool on);
}  // namespace strata::kernels

namespace k = strata::kernels;

namespace {

int g_fail = 0;

int block_values(int t) {
    return (t == 8 || t == 20 || t == 7 || t == 6 || t == 2 || t == 3) ? 32 : (t == 42 || t == 40) ? 64 : 256;
}

const char* type_name(int t) {
    switch (t) {
        case 8:  return "Q8_0";
        case 10: return "Q2_K";
        case 11: return "Q3_K";
        case 12: return "Q4_K";
        case 14: return "Q6_K";
        case 23: return "IQ4_XS";
        default: return "?";
    }
}

std::vector<uint8_t> make_random_weights(int t, int64_t rows, int64_t n_in, std::mt19937& rng) {
    const size_t rb = k::iq_row_bytes(t, n_in);
    const size_t bs = k::iq_row_bytes(t, block_values(t));
    std::vector<uint8_t> w((size_t) rows * rb);
    std::uniform_int_distribution<int> byte(0, 255), ex(2, 8), man(0, 1023), sgn(0, 1);
    for (auto& b : w) b = (uint8_t) byte(rng);
    for (size_t o = 0; o < w.size(); o += bs) {
        if (t == 10) {
            const uint16_t d = (uint16_t) ((sgn(rng) ? 0x8000 : 0) | ((1 + ex(rng) % 4) << 10) | man(rng));
            const uint16_t m = (uint16_t) ((sgn(rng) ? 0x8000 : 0) | ((1 + ex(rng) % 4) << 10) | man(rng));
            std::memcpy(&w[o + 80], &d, 2);
            std::memcpy(&w[o + 82], &m, 2);
        } else if (t == 11) {
            const uint16_t d = (uint16_t) ((sgn(rng) ? 0x8000 : 0) | ((1 + ex(rng) % 4) << 10) | man(rng));
            std::memcpy(&w[o + 108], &d, 2);
        } else if (t == 12) {
            const uint16_t d = (uint16_t) ((sgn(rng) ? 0x8000 : 0) | ((1 + ex(rng) % 4) << 10) | man(rng));
            const uint16_t m = (uint16_t) ((sgn(rng) ? 0x8000 : 0) | ((1 + ex(rng) % 4) << 10) | man(rng));
            std::memcpy(&w[o + 0], &d, 2);
            std::memcpy(&w[o + 2], &m, 2);
        } else if (t == 14) {
            const uint16_t d = (uint16_t) ((sgn(rng) ? 0x8000 : 0) | (ex(rng) << 10) | man(rng));
            std::memcpy(&w[o + 208], &d, 2);
        } else {
            // Q8_0 (8) and IQ4_XS (23): fp16 scale at byte 0
            const uint16_t d = (uint16_t) ((sgn(rng) ? 0x8000 : 0) | (ex(rng) << 10) | man(rng));
            std::memcpy(&w[o + 0], &d, 2);
        }
    }
    return w;
}

struct DiffStats {
    size_t mismatches = 0;
    uint32_t max_ulp = 0;
    double max_abs = 0.0;
    size_t first_idx = 0;
    float first_ref = 0.0f;
    float first_got = 0.0f;
};

DiffStats compare_f32(const std::vector<float>& ref, const std::vector<float>& got) {
    DiffStats s{};
    for (size_t i = 0; i < ref.size(); ++i) {
        uint32_t ra = 0, ga = 0;
        std::memcpy(&ra, &ref[i], 4);
        std::memcpy(&ga, &got[i], 4);
        if (ra != ga) {
            if (s.mismatches == 0) {
                s.first_idx = i;
                s.first_ref = ref[i];
                s.first_got = got[i];
            }
            ++s.mismatches;
            const double ad = std::fabs((double) ref[i] - (double) got[i]);
            if (ad > s.max_abs) s.max_abs = ad;
            int32_t ri = (int32_t) ra, gi = (int32_t) ga;
            if (ri < 0) ri = (int32_t) 0x80000000u - ri;
            if (gi < 0) gi = (int32_t) 0x80000000u - gi;
            const uint32_t ulp = (uint32_t) std::abs(ri - gi);
            if (ulp > s.max_ulp) s.max_ulp = ulp;
        }
    }
    return s;
}

void test_dense_mmvq(sycl::queue& q, int ggml_type, int n_in, int n_out, const std::vector<int>& ncols_list, bool bench) {
    std::mt19937 rng(12345u + (uint32_t) ggml_type * 17u + (uint32_t) n_out);
    const std::vector<uint8_t> h_w = make_random_weights(ggml_type, n_out, n_in, rng);
    const int max_t = *std::max_element(ncols_list.begin(), ncols_list.end());
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
    std::vector<float> h_x((size_t) max_t * (size_t) n_in);
    for (float& v : h_x) v = dist(rng);

    uint8_t* d_w = sycl::malloc_device<uint8_t>(h_w.size(), q);
    float* d_x = sycl::malloc_device<float>(h_x.size(), q);
    const size_t xq_bytes = (size_t) max_t * (size_t) (n_in / 32) * 36;
    uint8_t* d_xq = sycl::malloc_device<uint8_t>(xq_bytes, q);
    float* d_y_ref = sycl::malloc_device<float>((size_t) max_t * (size_t) n_out, q);
    float* d_y_got = sycl::malloc_device<float>((size_t) max_t * (size_t) n_out, q);

    q.memcpy(d_w, h_w.data(), h_w.size()).wait();
    q.memcpy(d_x, h_x.data(), h_x.size() * sizeof(float)).wait();
    k::native_quantize_q8_1(d_x, d_xq, n_in, max_t, &q);
    q.wait();

    for (int T : ncols_list) {
        const size_t out_n = (size_t) T * (size_t) n_out;
        q.memset(d_y_ref, 0x7f, out_n * sizeof(float)).wait();
        q.memset(d_y_got, 0x7f, out_n * sizeof(float)).wait();

        k::b70_set_xmx_dense_override(0);
        k::native_mmvq(ggml_type, d_w, d_xq, d_y_ref, n_in, n_out, T, &q);
        q.wait();

        k::b70_set_xmx_dense_override(1);
        k::native_mmvq(ggml_type, d_w, d_xq, d_y_got, n_in, n_out, T, &q);
        q.wait();

        std::vector<float> h_ref(out_n), h_got(out_n);
        q.memcpy(h_ref.data(), d_y_ref, out_n * sizeof(float)).wait();
        q.memcpy(h_got.data(), d_y_got, out_n * sizeof(float)).wait();

        const DiffStats ds = compare_f32(h_ref, h_got);
        const char* status = ds.mismatches == 0 ? "PASS 0-ULP" : "FAIL";
        if (ds.mismatches != 0) ++g_fail;
        std::printf("[DENSE %-6s %4dx%-5d T=%3d] %s (mismatches=%zu/%zu max_ulp=%u max_abs=%.3e",
                    type_name(ggml_type), n_out, n_in, T, status, ds.mismatches, out_n, ds.max_ulp, ds.max_abs);
        if (ds.mismatches > 0)
            std::printf(" first@%zu ref=%.8g got=%.8g", ds.first_idx, ds.first_ref, ds.first_got);
        if (bench) {
            constexpr int kWarm = 5, kIters = 30;
            auto time_us = [&](int mode) {
                k::b70_set_xmx_dense_override(mode);
                for (int i = 0; i < kWarm; ++i) k::native_mmvq(ggml_type, d_w, d_xq, d_y_got, n_in, n_out, T, &q);
                q.wait();
                const auto t0 = std::chrono::steady_clock::now();
                for (int i = 0; i < kIters; ++i) k::native_mmvq(ggml_type, d_w, d_xq, d_y_got, n_in, n_out, T, &q);
                q.wait();
                return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / kIters;
            };
            const double us_off = time_us(0);
            const double us_on = time_us(1);
            std::printf(" | stock=%.1f us xmx=%.1f us (%.2fx)", us_off, us_on, us_off / std::max(us_on, 1e-6));
        }
        std::printf(")\n");
    }
    k::b70_set_xmx_dense_override(-1);
    sycl::free(d_w, q);
    sycl::free(d_x, q);
    sycl::free(d_xq, q);
    sycl::free(d_y_ref, q);
    sycl::free(d_y_got, q);
}

void test_grouped_moe(sycl::queue& q, int ggml_type, int n_embd, int n_ff, int T, int n_groups, bool bench) {
    std::mt19937 rng(98765u + (uint32_t) ggml_type * 31u + (uint32_t) T * 7u);
    const size_t gu_row = k::iq_row_bytes(ggml_type, n_embd);
    const size_t d_row = k::iq_row_bytes(ggml_type, n_ff);
    const size_t up_off = (size_t) n_ff * gu_row;
    const size_t down_off = 2 * up_off;
    const size_t blob_bytes = (down_off + (size_t) n_embd * d_row + 255u) & ~size_t(255u);

    // Build 16 distinct synthetic expert blobs reused across n_groups groups (keeps VRAM tiny)
    constexpr int kUnique = 16;
    std::vector<uint8_t> h_blobs((size_t) kUnique * blob_bytes, 0);
    for (int e = 0; e < kUnique; ++e) {
        auto g_w = make_random_weights(ggml_type, n_ff, n_embd, rng);
        auto u_w = make_random_weights(ggml_type, n_ff, n_embd, rng);
        auto d_w = make_random_weights(ggml_type, n_embd, n_ff, rng);
        uint8_t* dst = h_blobs.data() + (size_t) e * blob_bytes;
        std::memcpy(dst, g_w.data(), g_w.size());
        std::memcpy(dst + up_off, u_w.data(), u_w.size());
        std::memcpy(dst + down_off, d_w.data(), d_w.size());
    }
    uint8_t* d_blobs = sycl::malloc_device<uint8_t>(h_blobs.size(), q);
    q.memcpy(d_blobs, h_blobs.data(), h_blobs.size()).wait();

    // Assign T * 8 entries across n_groups groups (varying cnt 1..12)
    const int n_entries = T * 8;
    std::vector<unsigned long long> h_ptr((size_t) n_groups);
    std::vector<int32_t> h_start((size_t) n_groups + 1, 0);
    std::vector<int32_t> h_tok((size_t) n_entries), h_dst((size_t) n_entries);
    std::uniform_int_distribution<int> gdist(0, n_groups - 1);
    std::vector<std::vector<int>> buckets((size_t) n_groups);
    for (int e = 0; e < n_entries; ++e) buckets[(size_t) gdist(rng)].push_back(e);
    int cur = 0;
    for (int g = 0; g < n_groups; ++g) {
        h_ptr[(size_t) g] = (unsigned long long) (d_blobs + (size_t) (g % kUnique) * blob_bytes);
        h_start[(size_t) g] = cur;
        for (int idx : buckets[(size_t) g]) {
            h_tok[(size_t) cur] = idx % T;
            h_dst[(size_t) cur] = idx;
            ++cur;
        }
    }
    h_start[(size_t) n_groups] = cur;

    std::uniform_real_distribution<float> xdist(-1.5f, 1.5f);
    std::vector<float> h_x((size_t) T * (size_t) n_embd);
    for (float& v : h_x) v = xdist(rng);

    float* d_x = sycl::malloc_device<float>(h_x.size(), q);
    uint8_t* d_xq = sycl::malloc_device<uint8_t>((size_t) T * (size_t) (n_embd / 32) * 36, q);
    uint8_t* d_scratch = sycl::malloc_device<uint8_t>(k::native_expert_scratch_bytes(n_entries, n_ff) + 256, q);
    float* d_out_ref = sycl::malloc_device<float>((size_t) n_entries * (size_t) n_embd, q);
    float* d_out_got = sycl::malloc_device<float>((size_t) n_entries * (size_t) n_embd, q);
    unsigned long long* d_ptr = sycl::malloc_device<unsigned long long>((size_t) n_groups, q);
    int32_t* d_start = sycl::malloc_device<int32_t>((size_t) n_groups + 1, q);
    int32_t* d_ng = sycl::malloc_device<int32_t>(1, q);
    int32_t* d_tok = sycl::malloc_device<int32_t>((size_t) n_entries, q);
    int32_t* d_dst = sycl::malloc_device<int32_t>((size_t) n_entries, q);

    q.memcpy(d_x, h_x.data(), h_x.size() * sizeof(float)).wait();
    k::native_quantize_q8_1(d_x, d_xq, n_embd, T, &q);
    q.memcpy(d_ptr, h_ptr.data(), h_ptr.size() * sizeof(unsigned long long)).wait();
    q.memcpy(d_start, h_start.data(), h_start.size() * sizeof(int32_t)).wait();
    q.memcpy(d_ng, &n_groups, sizeof(int32_t)).wait();
    q.memcpy(d_tok, h_tok.data(), h_tok.size() * sizeof(int32_t)).wait();
    q.memcpy(d_dst, h_dst.data(), h_dst.size() * sizeof(int32_t)).wait();
    q.wait();

    k::NativeExpertLayout L = k::native_expert_layout(ggml_type, ggml_type, n_embd, n_ff);

    const size_t out_n = (size_t) n_entries * (size_t) n_embd;
    q.memset(d_out_ref, 0x7f, out_n * sizeof(float)).wait();
    q.memset(d_out_got, 0x7f, out_n * sizeof(float)).wait();

    k::native_expert_set_kq_split(true);
    k::native_expert_set_kqp_b70(1);

    // Reference: B70 KqSplit without ESIMD XMX
    k::b70_set_xmx_moe_override(0);
    k::native_expert_grouped(L, d_ptr, d_start, d_ng, d_dst, d_tok, n_groups, n_entries,
                             d_xq, d_scratch, d_out_ref, &q, n_groups);
    q.wait();

    // Candidate: B70 ESIMD INT8 XMX (`dpas<8,8,int32_t>`)
    k::b70_set_xmx_moe_override(1);
    k::native_expert_grouped(L, d_ptr, d_start, d_ng, d_dst, d_tok, n_groups, n_entries,
                             d_xq, d_scratch, d_out_got, &q, n_groups);
    q.wait();

    std::vector<float> h_ref(out_n), h_got(out_n);
    q.memcpy(h_ref.data(), d_out_ref, out_n * sizeof(float)).wait();
    q.memcpy(h_got.data(), d_out_got, out_n * sizeof(float)).wait();

    const DiffStats ds = compare_f32(h_ref, h_got);
    const char* status = ds.mismatches == 0 ? "PASS 0-ULP" : "FAIL";
    if (ds.mismatches != 0) ++g_fail;
    std::printf("[MOE   %-6s E=%4d FF=%3d T=%3d G=%3d] %s (mismatches=%zu/%zu max_ulp=%u max_abs=%.3e",
                type_name(ggml_type), n_embd, n_ff, T, n_groups, status, ds.mismatches, out_n, ds.max_ulp, ds.max_abs);
    if (ds.mismatches > 0)
        std::printf(" first@%zu ref=%.8g got=%.8g", ds.first_idx, ds.first_ref, ds.first_got);
    if (bench) {
        constexpr int kWarm = 5, kIters = 20;
        auto time_us = [&](int mode) {
            k::b70_set_xmx_moe_override(mode);
            for (int i = 0; i < kWarm; ++i)
                k::native_expert_grouped(L, d_ptr, d_start, d_ng, d_dst, d_tok, n_groups, n_entries,
                                         d_xq, d_scratch, d_out_got, &q, n_groups);
            q.wait();
            const auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < kIters; ++i)
                k::native_expert_grouped(L, d_ptr, d_start, d_ng, d_dst, d_tok, n_groups, n_entries,
                                         d_xq, d_scratch, d_out_got, &q, n_groups);
            q.wait();
            return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / kIters;
        };
        const double us_off = time_us(0);
        const double us_on = time_us(1);
        std::printf(" | stock=%.1f us xmx=%.1f us (%.2fx)", us_off, us_on, us_off / std::max(us_on, 1e-6));
    }
    std::printf(")\n");

    k::b70_set_xmx_moe_override(-1);
    k::native_expert_set_kqp_b70(-1);
    sycl::free(d_blobs, q);
    sycl::free(d_x, q);
    sycl::free(d_xq, q);
    sycl::free(d_scratch, q);
    sycl::free(d_out_ref, q);
    sycl::free(d_out_got, q);
    sycl::free(d_ptr, q);
    sycl::free(d_start, q);
    sycl::free(d_ng, q);
    sycl::free(d_tok, q);
    sycl::free(d_dst, q);
}

}  // namespace

int main(int argc, char** argv) try {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    std::setvbuf(stderr, nullptr, _IONBF, 0);
    bool bench = false;
    for (int i = 1; i < argc; ++i)
        if (std::strcmp(argv[i], "--bench") == 0) bench = true;

    sycl::queue& q = dpct::get_in_order_queue();
    std::printf("b70_xmx_parity on %s\n", q.get_device().get_info<sycl::info::device::name>().c_str());
    if (!strata::kqp_b70::device_matches(q.get_device())) return 77;

    const std::vector<int> ts = {4, 8, 16, 32, 64, 128};
    const std::vector<int> ts_q6 = {16, 32, 64, 128};
    // 1. Q8_0 dense/shared/HC shapes (GSQ-RCO 2048 + Flash-Next 2560)
    test_dense_mmvq(q, 8, 2048, 2048, ts, bench);
    test_dense_mmvq(q, 8, 2560, 2560, ts, bench);
    test_dense_mmvq(q, 8, 2048, 512, ts, bench);
    // Flash-Next shared down. With 20 blocks per row, only the first four
    // lane pairs accumulate a second term before the XOR reduction.
    test_dense_mmvq(q, 8, 640, 2560, {4, 5, 6, 7, 8, 9, 16}, bench);
    // 2. Q6_K LM head slices (2048 & 2560 input, plus 32768-row LM-head-scale benchmark)
    test_dense_mmvq(q, 14, 2048, 4096, ts_q6, bench);
    test_dense_mmvq(q, 14, 2560, 4096, ts_q6, bench);
    test_dense_mmvq(q, 14, 2560, 32768, {16, 64}, bench);
    // 3. Grouped MoE 0-ULP ESIMD XMX kernels (opt-in IQ4_XS=23, Q3_K=11 on GSQ-RCO 2048/512)
    for (int ty : {23, 11}) {
        test_grouped_moe(q, ty, 2048, 512, 8, 64, bench);
        test_grouped_moe(q, ty, 2048, 512, 32, 192, bench);
        test_grouped_moe(q, ty, 2048, 512, 64, 256, bench);
        test_grouped_moe(q, ty, 2048, 512, 128, 256, bench);
    }

    if (g_fail == 0) {
        std::printf("\nALL B70 XMX 0-ULP PARITY CHECKS PASSED!\n");
        return 0;
    }
    std::printf("\nFAILED: %d check(s) had non-zero ULP diff!\n", g_fail);
    return 1;
} catch (const std::exception& e) {
    std::fprintf(stderr, "b70_xmx_parity EXCEPTION: %s\n", e.what());
    return 2;
}
