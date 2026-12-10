// sycl/src/kernels/sycl_q4s_parity.cpp - Synthetic parity test for Q4S (.strata v1.1/v1.2 S_K codes 1..8 + FWHT-128)
// SYCL kernels (`q4s_fwht128`, `q4s_expert_grouped`, `q4s_prefill_grouped`) against `q4_moe_cpu.cpp` and `native_expert.cpp`.
//
// Checks:
//   1. `native_expert_supported(kNativeTypeQ4s, kNativeTypeQ4s)` is true.
//   2. `q4s_fwht128` bit-for-bit (0 ULP) vs `strata::q4lite::cpu::fwht128` (out-of-place and in-place).
//   3. `q4s_expert_grouped` with all 8 S_K codes (1..8) mixed in one grouped launch, multi-token sharing (T=4),
//      `sxd_off = 0` (`flags = kQ4sFlagHasSxd`): 0 ULP bit-for-bit vs `strata::q4lite::cpu::expert_forward`.
//   4. `q4s_expert_grouped` in MTP mode (`sxd_off = -1`, `flags = 0`, `gu_off = 0`): 0 ULP bit-for-bit vs
//      `strata::kernels::cpu::q4s_gu_rows` + `fwht128` + `q4s_down_rows`.
//   5. SYCL command-graph capture & replay (`strata::core::CapturedGraph`) of `q4s_fwht128` + `q4s_expert_grouped`
//      with dynamic input/group-count updates across replays: 0 ULP bit-for-bit.
//   6. `q4s_prefill_grouped` (T=24 tokens, 4 mixed-code experts):
//      - `force_exact = true`: 0 ULP bit-for-bit vs `strata::q4lite::cpu::expert_forward`.
//      - `force_exact = false` (Xe2 XMX joint_matrix path on Battlemage, SG32 exact on Alchemist): tight FP32 bound.
//
// Exits 77 (CTest SKIP) when no SYCL GPU device is available.

#include "strata/core/graph.hpp"
#include "strata/core/q4s_header.hpp"
#include "strata/kernels/cpu/native_expert.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/q4s_expert_sycl.hpp"
#include "strata/sycl_queue.hpp"

#include "q4_codec.hpp"
#include "q4_moe_cpu.hpp"

#include <dpct/dpct.hpp>
#include <sycl/sycl.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

constexpr int kD = 2048;
constexpr int kI = 512;

uint16_t float_to_half_host(float f) {
    return sycl::bit_cast<uint16_t>(static_cast<sycl::half>(f));
}

uint32_t f32_bits(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    return u;
}

int32_t ulp_diff(float a, float b) {
    if (std::isnan(a) || std::isnan(b)) return INT32_MAX;
    if (a == 0.0f && b == 0.0f) return 0;
    uint32_t ua = f32_bits(a), ub = f32_bits(b);
    int32_t ia = (ua & 0x80000000u) ? static_cast<int32_t>(0x80000000u - ua) : static_cast<int32_t>(ua);
    int32_t ib = (ub & 0x80000000u) ? static_cast<int32_t>(0x80000000u - ub) : static_cast<int32_t>(ub);
    int64_t d = static_cast<int64_t>(ia) - static_cast<int64_t>(ib);
    return static_cast<int32_t>(d < 0 ? -d : d);
}

void fill_random_sk_matrix(std::mt19937& rng, int code, int rows, int K, uint8_t* dst) {
    const int sb_b = strata::q4lite::sb_bytes(code);
    const int n_sb = K / 256;
    std::uniform_real_distribution<float> d_dist(0.01f, 0.25f);
    std::uniform_int_distribution<int> u_dist(1, 255);
    std::uniform_int_distribution<int> byte_dist(0, 255);
    std::uniform_int_distribution<int> s15_dist(0, 242);

    for (int r = 0; r < rows; ++r) {
        for (int s = 0; s < n_sb; ++s) {
            uint8_t* blk = dst + (static_cast<size_t>(r) * static_cast<size_t>(n_sb) + static_cast<size_t>(s)) * static_cast<size_t>(sb_b);
            const uint16_t d16 = float_to_half_host(d_dist(rng));
            blk[0] = static_cast<uint8_t>(d16 & 0xFFu);
            blk[1] = static_cast<uint8_t>(d16 >> 8);
            for (int g = 0; g < 4; ++g) blk[2 + g] = static_cast<uint8_t>(u_dist(rng));
            for (int b = 6; b < sb_b; ++b) {
                blk[b] = static_cast<uint8_t>(code == strata::q4lite::kCodeS15 ? s15_dist(rng) : byte_dist(rng));
            }
        }
    }
}

struct SynthExpert {
    strata::core::Q4sBlobHeader hdr{};
    std::vector<uint8_t> blob;   // [256-B Q4sBlobHeader | Section 4 body]
    const uint8_t* body() const { return blob.data() + strata::core::kQ4sHeaderBytes; }
};

SynthExpert make_synthetic_expert(std::mt19937& rng, int gu_code, int dn_code, bool has_sxd) {
    SynthExpert ex;
    const uint32_t sxd_bytes = has_sxd ? static_cast<uint32_t>(2 * kI) : 0u;
    const uint32_t gu_off = sxd_bytes;
    const uint32_t gu_bytes = static_cast<uint32_t>(2 * kI) * static_cast<uint32_t>(kD / 256) *
                              static_cast<uint32_t>(strata::q4lite::sb_bytes(gu_code));
    const uint32_t dn_off = gu_off + gu_bytes;
    const uint32_t dn_bytes = static_cast<uint32_t>(kD) * static_cast<uint32_t>(kI / 256) *
                              static_cast<uint32_t>(strata::q4lite::sb_bytes(dn_code));
    const uint32_t body_bytes = (dn_off + dn_bytes + 255u) & ~255u;

    ex.hdr = strata::core::Q4sBlobHeader{};
    ex.hdr.magic = strata::core::kQ4sBlobMagic;
    ex.hdr.gu_code = static_cast<uint8_t>(gu_code);
    ex.hdr.dn_code = static_cast<uint8_t>(dn_code);
    ex.hdr.gu_off = gu_off;
    ex.hdr.dn_off = dn_off;
    ex.hdr.sxd_off = has_sxd ? 0 : -1;
    ex.hdr.flags = has_sxd ? strata::core::kQ4sFlagHasSxd : 0u;
    ex.hdr.body_bytes = body_bytes;

    ex.blob.assign(strata::core::kQ4sHeaderBytes + body_bytes, 0);
    std::memcpy(ex.blob.data(), &ex.hdr, sizeof(ex.hdr));
    uint8_t* body = ex.blob.data() + strata::core::kQ4sHeaderBytes;

    if (has_sxd) {
        std::uniform_real_distribution<float> sxd_dist(0.5f, 2.5f);
        for (int i = 0; i < kI; ++i) {
            const uint16_t h = float_to_half_host(sxd_dist(rng));
            body[2 * i] = static_cast<uint8_t>(h & 0xFFu);
            body[2 * i + 1] = static_cast<uint8_t>(h >> 8);
        }
    }
    fill_random_sk_matrix(rng, gu_code, 2 * kI, kD, body + gu_off);
    fill_random_sk_matrix(rng, dn_code, kD, kI, body + dn_off);
    return ex;
}

bool check_exact(const char* label, const std::vector<float>& got, const std::vector<float>& ref) {
    if (got.size() != ref.size()) {
        std::fprintf(stderr, "FAIL [%s]: size mismatch %zu vs %zu\n", label, got.size(), ref.size());
        return false;
    }
    int64_t bad = 0;
    int32_t max_ulp = 0;
    double max_abs = 0.0;
    size_t first_idx = 0;
    for (size_t i = 0; i < got.size(); ++i) {
        const int32_t u = ulp_diff(got[i], ref[i]);
        const double ad = std::fabs(static_cast<double>(got[i]) - static_cast<double>(ref[i]));
        if (u > 0) {
            if (bad == 0) first_idx = i;
            ++bad;
        }
        if (u > max_ulp) max_ulp = u;
        if (ad > max_abs) max_abs = ad;
    }
    if (bad > 0) {
        std::fprintf(stderr,
                     "FAIL [%s]: %lld / %zu mismatches (max_ulp=%d, max_abs=%.6g, first[%zu] got=%.8g ref=%.8g)\n",
                     label, (long long) bad, got.size(), max_ulp, max_abs, first_idx, got[first_idx], ref[first_idx]);
        return false;
    }
    std::printf("PASS [%s]: %zu floats, 0 ULP exact\n", label, got.size());
    return true;
}

// The outputs are dot products: the rounding error of an element scales with the magnitude of the terms
// that were summed (here the largest value in its row), not with the value it cancels down to. An element
// passes when |got - ref| <= max(max_abs_tol, rel_row_tol * max|ref| over its row of kD columns); the first is
// an absolute floor for rows of small values, the second keeps rows near 1e5 judged in float steps of their
// own scale. rel_l1 over the whole output must stay <= rel_l1_tol as well.
bool check_close(const char* label, const std::vector<float>& got, const std::vector<float>& ref,
                 double max_abs_tol, double rel_row_tol, double rel_l1_tol) {
    if (got.size() != ref.size()) {
        std::fprintf(stderr, "FAIL [%s]: size mismatch %zu vs %zu\n", label, got.size(), ref.size());
        return false;
    }
    std::vector<double> row_scale((ref.size() + kD - 1) / kD, 0.0);
    for (size_t i = 0; i < ref.size(); ++i)
        row_scale[i / kD] = std::max(row_scale[i / kD], std::fabs(static_cast<double>(ref[i])));
    auto tol_of = [&](size_t i) { return std::max(max_abs_tol, rel_row_tol * row_scale[i / kD]); };
    double max_abs = 0.0, max_rel = 0.0, l1_err = 0.0, l1_ref = 0.0;
    size_t worst = 0, n_over = 0, n_diff = 0;
    for (size_t i = 0; i < got.size(); ++i) {
        if (!std::isfinite(got[i])) {
            std::fprintf(stderr, "FAIL [%s]: non-finite output at %zu\n", label, i);
            return false;
        }
        const double ad = std::fabs(static_cast<double>(got[i]) - static_cast<double>(ref[i]));
        const double ar = std::fabs(static_cast<double>(ref[i]));
        const bool elem_ok = ad <= tol_of(i);
        if (ad > max_abs) max_abs = ad;
        if (ar > 0.0 && ad / ar > max_rel) max_rel = ad / ar;
        if (!elem_ok) { if (n_over == 0) worst = i; ++n_over; }
        if (ad != 0.0) ++n_diff;
        l1_err += ad;
        l1_ref += ar;
    }
    const double rel_l1 = l1_err / (l1_ref + 1e-30);
    if (n_over != 0 || rel_l1 > rel_l1_tol) {
        std::fprintf(stderr, "FAIL [%s]: %zu elements outside max(abs %.6g, row-scale x %.6g), max_abs=%.6g max_rel=%.6g, rel_l1=%.6g (tol %.6g)\n",
                     label, n_over, max_abs_tol, rel_row_tol, max_abs, max_rel, rel_l1, rel_l1_tol);
        std::fprintf(stderr, "     [%s]: %zu of %zu floats differ; first outside at %zu (row %zu col %zu of %d): got %.8g ref %.8g\n",
                     label, n_diff, got.size(), worst, worst / kD, worst % kD, kD, got[worst], ref[worst]);
        for (size_t i = 0, shown = 0; i < got.size() && shown < 8; ++i) {
            const double ad = std::fabs(static_cast<double>(got[i]) - static_cast<double>(ref[i]));
            if (ad > tol_of(i)) {
                std::fprintf(stderr, "     [%s]: over tol at %zu (row %zu col %zu): got %.8g ref %.8g\n", label, i, i / kD, i % kD, got[i], ref[i]);
                ++shown;
            }
        }
        return false;
    }
    std::printf("PASS [%s]: %zu floats, max_abs=%.3e, max_rel=%.3e, rel_l1=%.3e\n", label, got.size(), max_abs, max_rel, rel_l1);
    return true;
}

}  // namespace

int main() {
    // Skip cleanly (exit 77) when no SYCL GPU device is present.
    sycl::queue* q = nullptr;
    try {
        if (dpct::device_count() <= 0) {
            std::fprintf(stderr, "SKIP: no SYCL GPU device available\n");
            return 77;
        }
        q = &dpct::get_in_order_queue();
        if (!q->get_device().is_gpu()) {
            std::fprintf(stderr, "SKIP: default SYCL device is not a GPU (%s)\n",
                         q->get_device().get_info<sycl::info::device::name>().c_str());
            return 77;
        }
        std::printf("sycl_q4s_parity: device = %s\n",
                    q->get_device().get_info<sycl::info::device::name>().c_str());
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "SKIP: SYCL GPU init failed: %s\n", e.what());
        return 77;
    }

    if (!strata::kernels::native_expert_supported(strata::core::kNativeTypeQ4s, strata::core::kNativeTypeQ4s, kD, kI)) {
        std::fprintf(stderr, "FAIL: native_expert_supported(kNativeTypeQ4s, kNativeTypeQ4s, %d, %d) returned false\n", kD, kI);
        return 1;
    }
    if (!strata::kernels::q4s_init(*q)) {
        std::fprintf(stderr, "FAIL: q4s_init failed\n");
        return 1;
    }

    std::mt19937 rng(20261209u);
    std::uniform_real_distribution<float> x_dist(-1.0f, 1.0f);
    bool all_ok = true;

    // ---- 1. FWHT-128 parity (out-of-place and in-place) ----
    {
        constexpr int M = 5;
        std::vector<float> h_x(M * kD), h_ref(M * kD), h_got(M * kD);
        for (float& v : h_x) v = x_dist(rng);
        for (int m = 0; m < M; ++m) strata::q4lite::cpu::fwht128(h_x.data() + m * kD, h_ref.data() + m * kD, kD);

        float* d_x = sycl::malloc_device<float>(h_x.size(), *q);
        float* d_y = sycl::malloc_device<float>(h_x.size(), *q);
        q->memcpy(d_x, h_x.data(), h_x.size() * sizeof(float)).wait();
        strata::kernels::q4s_fwht128(d_x, d_y, M, kD, q);
        q->memcpy(h_got.data(), d_y, h_got.size() * sizeof(float)).wait();
        all_ok &= check_exact("q4s_fwht128_oop", h_got, h_ref);

        // In-place (x == y)
        strata::kernels::q4s_fwht128(d_x, d_x, M, kD, q);
        q->memcpy(h_got.data(), d_x, h_got.size() * sizeof(float)).wait();
        all_ok &= check_exact("q4s_fwht128_inplace", h_got, h_ref);

        sycl::free(d_x, *q);
        sycl::free(d_y, *q);
    }

    // ---- 2. q4s_expert_grouped: all 8 S_K codes (1..8) mixed in one launch, T=4 tokens, sxd_off=0 ----
    {
        constexpr int T = 4;
        const int pairs[8][2] = {
            {1, 7}, {2, 4}, {3, 8}, {4, 6},
            {5, 3}, {6, 5}, {7, 2}, {8, 1},
        };
        constexpr int G = 8;
        std::vector<SynthExpert> exs;
        exs.reserve(G);
        for (int g = 0; g < G; ++g) exs.push_back(make_synthetic_expert(rng, pairs[g][0], pairs[g][1], true));

        std::vector<float> h_x(T * kD), h_xr(T * kD);
        for (float& v : h_x) v = x_dist(rng);
        for (int t = 0; t < T; ++t) strata::q4lite::cpu::fwht128(h_x.data() + t * kD, h_xr.data() + t * kD, kD);

        std::vector<int32_t> grp_start(G + 1, 0), ent_tok, ent_dst;
        for (int g = 0; g < G; ++g) {
            grp_start[g] = static_cast<int32_t>(ent_tok.size());
            const int cnt = 1 + (g % T);   // 1, 2, 3, 4, 1, 2, 3, 4 entries per group
            for (int k = 0; k < cnt; ++k) {
                ent_tok.push_back((g + k) % T);
                ent_dst.push_back(static_cast<int32_t>(ent_dst.size()));
            }
        }
        const int E = static_cast<int>(ent_tok.size());
        grp_start[G] = E;

        // CPU reference
        std::vector<float> h_ref(static_cast<size_t>(E) * kD, 0.0f);
        for (int g = 0; g < G; ++g) {
            strata::q4lite::cpu::ExpertSlab slab{};
            slab.body = exs[g].body();
            slab.gu_code = exs[g].hdr.gu_code;
            slab.dn_code = exs[g].hdr.dn_code;
            slab.dn_off = exs[g].hdr.dn_off;
            for (int e = grp_start[g]; e < grp_start[g + 1]; ++e) {
                strata::q4lite::cpu::expert_forward(
                    slab, kD, kI, h_xr.data() + static_cast<size_t>(ent_tok[e]) * kD,
                    0.0f, false, false, h_ref.data() + static_cast<size_t>(ent_dst[e]) * kD);
            }
        }

        // Upload blobs to device
        std::vector<uint8_t*> d_blobs(G, nullptr);
        std::vector<unsigned long long> h_ptrs(G, 0);
        for (int g = 0; g < G; ++g) {
            d_blobs[g] = sycl::malloc_device<uint8_t>(exs[g].blob.size(), *q);
            q->memcpy(d_blobs[g], exs[g].blob.data(), exs[g].blob.size());
            h_ptrs[g] = static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(d_blobs[g]));
        }

        unsigned long long* d_ptr = sycl::malloc_device<unsigned long long>(G, *q);
        int32_t* d_start = sycl::malloc_device<int32_t>(G + 1, *q);
        int32_t* d_count = sycl::malloc_device<int32_t>(1, *q);
        int32_t* d_dst = sycl::malloc_device<int32_t>(E, *q);
        int32_t* d_tok = sycl::malloc_device<int32_t>(E, *q);
        float* d_x = sycl::malloc_device<float>(h_x.size(), *q);
        float* d_xr = sycl::malloc_device<float>(h_x.size(), *q);
        float* d_gu = sycl::malloc_device<float>(strata::kernels::q4s_gu_scratch_floats(E, kI), *q);
        float* d_act = sycl::malloc_device<float>(strata::kernels::q4s_act_scratch_floats(E, kI), *q);
        float* d_out = sycl::malloc_device<float>(h_ref.size(), *q);

        const int32_t h_count = G;
        q->memcpy(d_ptr, h_ptrs.data(), G * sizeof(unsigned long long));
        q->memcpy(d_start, grp_start.data(), (G + 1) * sizeof(int32_t));
        q->memcpy(d_count, &h_count, sizeof(int32_t));
        q->memcpy(d_dst, ent_dst.data(), E * sizeof(int32_t));
        q->memcpy(d_tok, ent_tok.data(), E * sizeof(int32_t));
        q->memcpy(d_x, h_x.data(), h_x.size() * sizeof(float));
        q->wait();

        strata::kernels::q4s_fwht128(d_x, d_xr, T, kD, q);
        strata::kernels::q4s_expert_grouped(d_ptr, d_start, d_count, d_dst, d_tok, G, E,
                                            d_xr, d_gu, d_act, d_out, kD, kI, q);
        std::vector<float> h_got(h_ref.size(), 0.0f);
        q->memcpy(h_got.data(), d_out, h_got.size() * sizeof(float)).wait();
        all_ok &= check_exact("q4s_expert_grouped_all8_codes", h_got, h_ref);

        // ---- 4. SYCL command-graph capture & replay with updated input and active group count ----
        strata::core::CapturedGraph graph;
        std::string gerr;
        if (!graph.begin(q, gerr)) {
            std::fprintf(stderr, "FAIL [q4s_graph_capture]: begin failed: %s\n", gerr.c_str());
            all_ok = false;
        } else {
            strata::kernels::q4s_fwht128(d_x, d_xr, T, kD, q);
            strata::kernels::q4s_expert_grouped(d_ptr, d_start, d_count, d_dst, d_tok, G, E,
                                                d_xr, d_gu, d_act, d_out, kD, kI, q);
            if (!graph.end(q, gerr)) {
                std::fprintf(stderr, "FAIL [q4s_graph_capture]: end failed: %s\n", gerr.c_str());
                all_ok = false;
            } else {
                // Replay 1: new inputs, only first 5 groups active
                std::vector<float> h_x2(T * kD), h_xr2(T * kD);
                for (float& v : h_x2) v = x_dist(rng);
                for (int t = 0; t < T; ++t) strata::q4lite::cpu::fwht128(h_x2.data() + t * kD, h_xr2.data() + t * kD, kD);
                const int32_t active_g = 5;
                const int active_e = grp_start[active_g];
                std::vector<float> h_ref2(static_cast<size_t>(active_e) * kD, 0.0f);
                for (int g = 0; g < active_g; ++g) {
                    strata::q4lite::cpu::ExpertSlab slab{};
                    slab.body = exs[g].body();
                    slab.gu_code = exs[g].hdr.gu_code;
                    slab.dn_code = exs[g].hdr.dn_code;
                    slab.dn_off = exs[g].hdr.dn_off;
                    for (int e = grp_start[g]; e < grp_start[g + 1]; ++e) {
                        strata::q4lite::cpu::expert_forward(
                            slab, kD, kI, h_xr2.data() + static_cast<size_t>(ent_tok[e]) * kD,
                            0.0f, false, false, h_ref2.data() + static_cast<size_t>(ent_dst[e]) * kD);
                    }
                }
                q->memcpy(d_x, h_x2.data(), h_x2.size() * sizeof(float));
                q->memcpy(d_count, &active_g, sizeof(int32_t));
                q->memset(d_out, 0, h_ref.size() * sizeof(float));
                if (!graph.launch(q, gerr)) {
                    std::fprintf(stderr, "FAIL [q4s_graph_replay]: launch failed: %s\n", gerr.c_str());
                    all_ok = false;
                } else {
                    std::vector<float> h_got2(h_ref2.size(), 0.0f);
                    q->memcpy(h_got2.data(), d_out, h_got2.size() * sizeof(float)).wait();
                    all_ok &= check_exact("q4s_graph_capture_replay", h_got2, h_ref2);
                }
            }
        }

        for (uint8_t* p : d_blobs) sycl::free(p, *q);
        sycl::free(d_ptr, *q);
        sycl::free(d_start, *q);
        sycl::free(d_count, *q);
        sycl::free(d_dst, *q);
        sycl::free(d_tok, *q);
        sycl::free(d_x, *q);
        sycl::free(d_xr, *q);
        sycl::free(d_gu, *q);
        sycl::free(d_act, *q);
        sycl::free(d_out, *q);
    }

    // ---- 3. MTP mode (sxd_off = -1, flags = 0, gu_off = 0) vs CPU q4s_gu_rows + fwht128 + q4s_down_rows ----
    {
        constexpr int G = 3;
        constexpr int T = 2;
        const int pairs[G][2] = {{2, 4}, {7, 3}, {1, 8}};
        std::vector<SynthExpert> exs;
        for (int g = 0; g < G; ++g) exs.push_back(make_synthetic_expert(rng, pairs[g][0], pairs[g][1], false));

        std::vector<float> h_x(T * kD), h_xr(T * kD);
        for (float& v : h_x) v = x_dist(rng);
        for (int t = 0; t < T; ++t) strata::q4lite::cpu::fwht128(h_x.data() + t * kD, h_xr.data() + t * kD, kD);

        std::vector<int32_t> grp_start = {0, 2, 3, 5};
        std::vector<int32_t> ent_tok = {0, 1, 1, 0, 1};
        std::vector<int32_t> ent_dst = {0, 1, 2, 3, 4};
        const int E = static_cast<int>(ent_tok.size());

        strata::kernels::cpu::NativeFmt nf{};
        std::string ferr;
        if (!strata::kernels::cpu::native_fmt(strata::core::kNativeTypeQ4s, strata::core::kNativeTypeQ4s, kD, kI, nf, ferr)) {
            std::fprintf(stderr, "FAIL [q4s_mtp_no_sxd]: native_fmt failed: %s\n", ferr.c_str());
            all_ok = false;
        } else {
            std::vector<float> h_ref(static_cast<size_t>(E) * kD, 0.0f);
            for (int g = 0; g < G; ++g) {
                const int n_e = grp_start[g + 1] - grp_start[g];
                std::vector<const void*> act_p(n_e), hrot_p(n_e);
                std::vector<std::vector<float>> ff_v(n_e, std::vector<float>(kI));
                std::vector<std::vector<float>> hrot_v(n_e, std::vector<float>(kI));
                std::vector<float*> ff_p(n_e), out_p(n_e);
                for (int k = 0; k < n_e; ++k) {
                    const int e = grp_start[g] + k;
                    act_p[k] = h_xr.data() + static_cast<size_t>(ent_tok[e]) * kD;
                    ff_p[k] = ff_v[k].data();
                    out_p[k] = h_ref.data() + static_cast<size_t>(ent_dst[e]) * kD;
                }
                strata::kernels::cpu::q4s_gu_rows(nf, exs[g].hdr, exs[g].body(), act_p.data(), n_e, ff_p.data(), 0, kI);
                for (int k = 0; k < n_e; ++k) {
                    strata::q4lite::cpu::fwht128(ff_v[k].data(), hrot_v[k].data(), kI);
                    hrot_p[k] = hrot_v[k].data();
                }
                strata::kernels::cpu::q4s_down_rows(nf, exs[g].hdr, exs[g].body(), hrot_p.data(), n_e, out_p.data(), 0, kD);
            }

            std::vector<uint8_t*> d_blobs(G, nullptr);
            std::vector<unsigned long long> h_ptrs(G, 0);
            for (int g = 0; g < G; ++g) {
                d_blobs[g] = sycl::malloc_device<uint8_t>(exs[g].blob.size(), *q);
                q->memcpy(d_blobs[g], exs[g].blob.data(), exs[g].blob.size());
                h_ptrs[g] = static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(d_blobs[g]));
            }
            unsigned long long* d_ptr = sycl::malloc_device<unsigned long long>(G, *q);
            int32_t* d_start = sycl::malloc_device<int32_t>(G + 1, *q);
            int32_t* d_count = sycl::malloc_device<int32_t>(1, *q);
            int32_t* d_dst = sycl::malloc_device<int32_t>(E, *q);
            int32_t* d_tok = sycl::malloc_device<int32_t>(E, *q);
            float* d_xr = sycl::malloc_device<float>(h_xr.size(), *q);
            float* d_gu = sycl::malloc_device<float>(strata::kernels::q4s_gu_scratch_floats(E, kI), *q);
            float* d_act = sycl::malloc_device<float>(strata::kernels::q4s_act_scratch_floats(E, kI), *q);
            float* d_out = sycl::malloc_device<float>(h_ref.size(), *q);

            const int32_t h_count = G;
            q->memcpy(d_ptr, h_ptrs.data(), G * sizeof(unsigned long long));
            q->memcpy(d_start, grp_start.data(), (G + 1) * sizeof(int32_t));
            q->memcpy(d_count, &h_count, sizeof(int32_t));
            q->memcpy(d_dst, ent_dst.data(), E * sizeof(int32_t));
            q->memcpy(d_tok, ent_tok.data(), E * sizeof(int32_t));
            q->memcpy(d_xr, h_xr.data(), h_xr.size() * sizeof(float));
            q->wait();

            strata::kernels::q4s_expert_grouped(d_ptr, d_start, d_count, d_dst, d_tok, G, E,
                                                d_xr, d_gu, d_act, d_out, kD, kI, q);
            std::vector<float> h_got(h_ref.size(), 0.0f);
            q->memcpy(h_got.data(), d_out, h_got.size() * sizeof(float)).wait();
            all_ok &= check_exact("q4s_expert_grouped_mtp_no_sxd", h_got, h_ref);

            for (uint8_t* p : d_blobs) sycl::free(p, *q);
            sycl::free(d_ptr, *q);
            sycl::free(d_start, *q);
            sycl::free(d_count, *q);
            sycl::free(d_dst, *q);
            sycl::free(d_tok, *q);
            sycl::free(d_xr, *q);
            sycl::free(d_gu, *q);
            sycl::free(d_act, *q);
            sycl::free(d_out, *q);
        }
    }

    // ---- 5. q4s_prefill_grouped: exact (0 ULP) and auto/XMX (tight FP32 tolerance) ----
    {
        constexpr int T = 24;
        constexpr int G = 4;
        const int pairs[G][2] = {{1, 4}, {7, 2}, {4, 6}, {8, 3}};
        const int counts[G] = {20, 12, 7, 1};   // exercises XMX (>= 8) and SG32 tail (< 8) in one launch
        std::vector<SynthExpert> exs;
        for (int g = 0; g < G; ++g) exs.push_back(make_synthetic_expert(rng, pairs[g][0], pairs[g][1], true));

        std::vector<float> h_x(T * kD), h_xr(T * kD);
        for (float& v : h_x) v = x_dist(rng);
        for (int t = 0; t < T; ++t) strata::q4lite::cpu::fwht128(h_x.data() + t * kD, h_xr.data() + t * kD, kD);

        std::vector<int32_t> grp_start(G + 1, 0), ent_tok, ent_dst;
        int max_rows = 0;
        for (int g = 0; g < G; ++g) {
            grp_start[g] = static_cast<int32_t>(ent_tok.size());
            max_rows = std::max(max_rows, counts[g]);
            for (int k = 0; k < counts[g]; ++k) {
                ent_tok.push_back((g * 5 + k) % T);
                ent_dst.push_back(static_cast<int32_t>(ent_dst.size()));
            }
        }
        const int E = static_cast<int>(ent_tok.size());
        grp_start[G] = E;

        std::vector<float> h_ref(static_cast<size_t>(E) * kD, 0.0f);
        for (int g = 0; g < G; ++g) {
            strata::q4lite::cpu::ExpertSlab slab{};
            slab.body = exs[g].body();
            slab.gu_code = exs[g].hdr.gu_code;
            slab.dn_code = exs[g].hdr.dn_code;
            slab.dn_off = exs[g].hdr.dn_off;
            for (int e = grp_start[g]; e < grp_start[g + 1]; ++e) {
                strata::q4lite::cpu::expert_forward(
                    slab, kD, kI, h_xr.data() + static_cast<size_t>(ent_tok[e]) * kD,
                    0.0f, false, false, h_ref.data() + static_cast<size_t>(ent_dst[e]) * kD);
            }
        }

        std::vector<uint8_t*> d_blobs(G, nullptr);
        std::vector<const uint8_t*> h_ptrs(G, nullptr);
        for (int g = 0; g < G; ++g) {
            d_blobs[g] = sycl::malloc_device<uint8_t>(exs[g].blob.size(), *q);
            q->memcpy(d_blobs[g], exs[g].blob.data(), exs[g].blob.size());
            h_ptrs[g] = d_blobs[g];
        }
        const uint8_t** d_ptr = sycl::malloc_device<const uint8_t*>(G, *q);
        int32_t* d_start = sycl::malloc_device<int32_t>(G + 1, *q);
        int32_t* d_tok = sycl::malloc_device<int32_t>(E, *q);
        int32_t* d_dst = sycl::malloc_device<int32_t>(E, *q);
        float* d_xr = sycl::malloc_device<float>(h_xr.size(), *q);
        float* d_gu = sycl::malloc_device<float>(strata::kernels::q4s_gu_scratch_floats(E, kI), *q);
        float* d_act = sycl::malloc_device<float>(strata::kernels::q4s_act_scratch_floats(E, kI), *q);
        float* d_out = sycl::malloc_device<float>(h_ref.size(), *q);

        q->memcpy(d_ptr, h_ptrs.data(), G * sizeof(const uint8_t*));
        q->memcpy(d_start, grp_start.data(), (G + 1) * sizeof(int32_t));
        q->memcpy(d_tok, ent_tok.data(), E * sizeof(int32_t));
        q->memcpy(d_dst, ent_dst.data(), E * sizeof(int32_t));
        q->memcpy(d_xr, h_xr.data(), h_xr.size() * sizeof(float));
        q->wait();

        // Exact mode (0 ULP)
        strata::kernels::q4s_prefill_grouped(d_ptr, d_start, d_tok, d_dst, G, E, max_rows,
                                             d_xr, d_gu, d_act, d_out, kD, kI, q, /*force_exact=*/true);
        std::vector<float> h_got(h_ref.size(), 0.0f);
        q->memcpy(h_got.data(), d_out, h_got.size() * sizeof(float)).wait();
        all_ok &= check_exact("q4s_prefill_grouped_exact", h_got, h_ref);

        // Auto mode (Xe2 XMX on Battlemage, SG32 exact on Alchemist)
        q->memset(d_out, 0, h_ref.size() * sizeof(float));
        strata::kernels::q4s_prefill_grouped(d_ptr, d_start, d_tok, d_dst, G, E, max_rows,
                                             d_xr, d_gu, d_act, d_out, kD, kI, q, /*force_exact=*/false);
        q->memcpy(h_got.data(), d_out, h_got.size() * sizeof(float)).wait();
        all_ok &= check_close("q4s_prefill_grouped_auto", h_got, h_ref, 5e-3, 1e-5, 1e-3);

        for (uint8_t* p : d_blobs) sycl::free(p, *q);
        sycl::free(d_ptr, *q);
        sycl::free(d_start, *q);
        sycl::free(d_tok, *q);
        sycl::free(d_dst, *q);
        sycl::free(d_xr, *q);
        sycl::free(d_gu, *q);
        sycl::free(d_act, *q);
        sycl::free(d_out, *q);
    }

    if (!all_ok) {
        std::fprintf(stderr, "sycl_q4s_parity: FAILED\n");
        return 1;
    }
    std::printf("sycl_q4s_parity: ALL PASS\n");
    return 0;
}
