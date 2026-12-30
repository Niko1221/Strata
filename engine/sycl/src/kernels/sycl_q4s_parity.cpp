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
//   6. `q4s_prefill_grouped` (small groups and uneven groups around 64-entry boundaries):
//      - `force_exact = true`: 0 ULP bit-for-bit vs `strata::q4lite::cpu::expert_forward`.
//      - `force_exact = false` (Xe2 XMX joint_matrix path on Battlemage, SG32 exact on Alchemist): tight FP32 bound.
//
// Exits 77 (CTest SKIP) when no SYCL GPU device is available.

#include "strata/core/graph.hpp"
#include "strata/core/q4s_header.hpp"
#include "strata/kernels/cpu/native_expert.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/q4s_expert_sycl.hpp"
#ifdef STRATA_Q4S_BMG_AOT
#ifdef STRATA_Q4_LITE
#ifdef STRATA_Q4_LITE
#include "../core/q4s_hc_workspace.hpp"
#include "strata/core/layout.hpp"
#include "strata/core/verify.hpp"
#endif
#ifdef STRATA_Q4_LITE
#include "../q4s_bmg_pack.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"
#endif
#include "../core/q4s_hybrid_sum.hpp"
#include "../qwen4_bmg.hpp"
#endif
#include "b60_mtp_q8_cache.hpp"
#include "strata/kernels/dequant_bf16.hpp"
#ifdef STRATA_Q4_LITE
#include "strata/kernels/elementwise.hpp"
#endif
#include "strata/kernels/fused_gr.hpp"
#include "strata/kernels/native_mmvq.hpp"
#ifdef STRATA_Q4_LITE
#include "strata/kernels/native_moe.hpp"
#include "strata/kernels/s2_expert_grouped.hpp"
#endif
#endif
#include "strata/sycl_queue.hpp"

#include "q4_codec.hpp"
#include "q4_moe_cpu.hpp"

#include <dpct/dpct.hpp>
#include <sycl/sycl.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#ifdef STRATA_Q4_LITE
#include <memory>
#endif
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

#ifdef STRATA_Q4S_BMG_AOT
#ifdef STRATA_Q4_LITE
#ifdef STRATA_Q4_LITE
namespace strata::core {

// Exercise the real verifier entry point without loading an entire model.
struct Q4sWorkspaceTest {
    static bool check_workspace_hc(sycl::queue& q) {
        using namespace kernels::q4s_hc;
        constexpr size_t elements = 2 * hc_up_elements + hc_inject_elements;
        constexpr size_t bytes = workspace_banks * bank_bytes;
        auto release = [&q](void* p) { sycl::free(p, q); };
        std::unique_ptr<uint16_t, decltype(release)> raw(
            sycl::malloc_device<uint16_t>(workspace_banks * elements, q), release);
        std::unique_ptr<uint8_t, decltype(release)> image(sycl::malloc_device<uint8_t>(bytes, q), release);
        if (!raw || !image) return false;

        WeightTable weights;
        std::vector<uint16_t> host(hc_up_elements);
        std::vector<uint8_t> reference(bytes);
        for (int bank = 0; bank < workspace_banks; ++bank) {
            const LayerView layer(weights, bank / 2);
            const std::string prefix = bank % 2 ? "hc_ffn_" : "hc_attn_";
            auto* src = raw.get() + bank * elements;
            auto* dst = reference.data() + bank * bank_bytes;
            auto add = [&](const char* name, int plane, int cols, int rows, size_t offset) {
                const size_t n = size_t(rows) * cols;
                for (size_t i = 0; i < n; ++i) {
                    const unsigned seed = unsigned(i + 17 * bank + 103 * plane);
                    const unsigned sign = (seed % 3 == 1) << 15;
                    const unsigned exponent = (112 + seed % 13) << 7;
                    host[i] = uint16_t(sign | (i < 64 || seed % 7 == 0 ? 0u : exponent | (seed & 127)));
                }
                q.memcpy(src, host.data(), n * sizeof(uint16_t)).wait_and_throw();
                auto& w = weights.table_[layer.name((prefix + name).c_str())];
                w.data = src;
                w.bytes = n * sizeof(uint16_t);
                w.ne0 = cols;
                w.ne1 = rows;
                w.elements = n;
                w.kind = WeightKind::Bf16InF32;
                src += n;
                return plane == 2 ? pack_hc_weight<false>(host.data(), n, dst + offset)
                                  : pack_hc_weight<true>(host.data(), n, dst + offset);
            };
            if (!add("down.weight", 0, 8192, 256, 0) ||
                !add("inject.weight", 1, 8192, 4, hc_down_packed_bytes) ||
                !add("up.weight", 2, 256, 8192, hc_down_inject_packed_bytes)) return false;
        }

        Verifier v;
        v.g_ = &kCompiledGeometry;
        v.wt_ = &weights;
        v.cs_ = &q;
        v.prepare_workspace_hc(image.get(), bytes - 1);
        if (v.q4s_hc_) return false;
        // One bad group anywhere must reject the entire image. Check the
        // last bank, including the shorter inject plane between down and up.
        auto rejects = [&](size_t offset, uint16_t bad) {
            auto* p = raw.get() + (workspace_banks - 1) * elements + offset + 128;
            uint16_t saved;
            q.memcpy(&saved, p, sizeof(saved)).wait_and_throw();
            q.memcpy(p, &bad, sizeof(bad)).wait_and_throw();
            v.prepare_workspace_hc(image.get(), bytes);
            q.memcpy(p, &saved, sizeof(saved)).wait_and_throw();
            return !v.q4s_hc_ && v.q4s_hc_sources_.empty();
        };
        if (!rejects(0, 0x7f80) || !rejects(hc_up_elements, 1) ||
            !rejects(hc_up_elements + hc_inject_elements, 0x5100)) return false;

        auto matches = [&] {
            std::vector<uint8_t> actual(bank_bytes);
            for (int bank = 0; bank < workspace_banks; ++bank) {
                const size_t offset = bank * bank_bytes;
                q.memcpy(actual.data(), image.get() + offset, bank_bytes).wait_and_throw();
                if (std::memcmp(actual.data(), reference.data() + offset, bank_bytes)) {
                    std::fprintf(stderr, "Q4S workspace mismatch at bank %d\n", bank);
                    return false;
                }
            }
            return true;
        };
        q.memset(image.get(), 0xa5, bytes);
        v.prepare_workspace_hc(image.get(), bytes);
        if (v.q4s_hc_ != image.get() || v.q4s_hc_sources_.size() != 3 * workspace_banks || !matches()) return false;
        q.memset(image.get(), 0, bytes);
        pack_workspace<false>(q, v.q4s_hc_sources_.data(), v.q4s_hc_);
        return matches();
    }
};

}  // namespace strata::core

static bool check_workspace_hc(sycl::queue& q) {
    const bool ok = strata::core::Q4sWorkspaceTest::check_workspace_hc(q);
    std::printf("%s [Q4S HC workspace, 80 banks, down/inject/up]\n", ok ? "PASS" : "FAIL");
    return ok;
}

#endif
// Exercise the partial-cache producer, including all-hit windows where the CPU input must stay untouched.
static bool check_partial_publish(sycl::queue& q) {
    using namespace strata::kernels;
    constexpr int ranks = 8, count = 2 * kD;
    float* input = sycl::malloc_shared<float>(count, q);
    float* ref = sycl::malloc_shared<float>(count, q);
    float* got = sycl::malloc_shared<float>(count, q);
    auto* slots = sycl::malloc_shared<int32_t>(256, q);
    auto* ids = sycl::malloc_shared<int32_t>(2 * ranks, q);
    auto* published = sycl::malloc_host<int32_t>(2 * ranks, q);
    auto* host = sycl::malloc_host<float>(count, q);
    auto* seq = sycl::malloc_host<uint32_t>(9, q);
    if (!input || !ref || !got || !slots || !ids || !published || !host || !seq) throw std::bad_alloc();

    std::mt19937 rng(374);
    for (int i = 0; i < count; ++i) input[i] = std::ldexp(float(int(rng() % 65536) - 32768), -15);
    for (int i = 0; i < 2 * ranks; ++i) ids[i] = 7 + 3 * i;
    std::fill_n(seq, 9, 0u);
    uint32_t next = 0;
    bool ok = true;
    for (int rows : {1, 2}) {
        const int n = rows * kD, routes = rows * ranks;
        q4s_fwht128(input, ref, rows, kD, &q);
        q.wait_and_throw();
        for (int mode : {0, 1, 2}) {
            // All hits, one miss in the last route, and no residency map.
            std::fill_n(slots, 256, 0);
            if (mode == 1) slots[ids[routes - 1]] = -1;
            std::fill_n(host, count, -99.f);
            std::fill_n(got, count, -99.f);
            std::fill_n(published, 2 * ranks, -1);
            const unsigned tag = 1 + 2 * (++next % 4);
            seq[tag + 1] = ~0u;
            q4s_publish_rotated(q, input, got, rows, ids, mode == 2 ? nullptr : slots, host, published, seq);
            q.wait_and_throw();
            ok &= seq[0] == next && seq[tag] == next && seq[tag + 1] == 0;
            ok &= std::memcmp(ref, got, n * sizeof(float)) == 0;
            ok &= std::equal(ids, ids + routes, published);
            if (mode != 0) ok &= std::memcmp(input, host, n * sizeof(float)) == 0;
            for (int i = mode == 0 ? 0 : n; i < count; ++i) ok &= host[i] == -99.f;
            for (int i = n; i < count; ++i) ok &= got[i] == -99.f;
            for (int i = routes; i < 2 * ranks; ++i) ok &= published[i] == -1;
        }
    }
    for (float* p : {input, ref, got, host}) sycl::free(p, q);
    for (int32_t* p : {slots, ids, published}) sycl::free(p, q);
    sycl::free(seq, q);
    std::printf("Q4S partial FWHT and host publication: %s\n", ok ? "PASS" : "FAIL");
    return ok;
}

static bool check_q4s_hybrid(sycl::queue& q) {
    using namespace strata::kernels;
    std::mt19937 rng(24357);
    std::uniform_real_distribution<float> sample(-1.f, 1.f);
    constexpr int ranks = 16, parts_size = ranks * kD, result_size = 2 * kD;
    auto* host = sycl::malloc_host<float>(parts_size, q);
    auto* buf = sycl::malloc_shared<float>(2 * parts_size + 3 * result_size + ranks, q);
    auto* plan = sycl::malloc_shared<int32_t>(ranks + 1, q);
    if (!host || !buf || !plan) throw std::bad_alloc();
    float* hits = buf;
    float* parts = hits + parts_size;
    float* shared = parts + parts_size;
    float* ref = shared + result_size;
    float* out = ref + result_size;
    float* weights = out + result_size;
    int32_t* dst = plan + 1;
    bool ok = true;
    size_t checked = 0;
    for (int rows : {1, 2}) {
        const int entries = 8 * rows;
        for (int h = 0; h <= entries; ++h) {
            *plan = h;
            for (int i = 0; i < entries; ++i) dst[i] = i;
            std::shuffle(dst, dst + entries, rng);
            for (int i = 0; i < entries; ++i) {
                weights[i] = sample(rng);
                for (int j = 0; j < kD; ++j) {
                    const int pos = dst[i] * kD + j;
                    const float x = j == 0 ? -0.f : sample(rng);
                    hits[pos] = i < h ? x : NAN;
                    host[pos] = i < h ? NAN : x;
                }
            }
            for (int i = 0; i < rows * kD; ++i) shared[i] = i % kD ? sample(rng) : -0.f;
            copy_rows_from_mapped(parts, host, entries, kD, dst, plan, &q);
            moe_hit_add(parts, hits, dst, plan, entries, kD, &q);
            if (rows == 1) native_moe_combine(parts, weights, shared, ref, kD, 8, &q);
            else native_moe_combine_multi(parts, weights, shared, ref, kD, 8, rows, &q);
            q4s_hybrid_sum(q, hits, host, dst, plan, weights, shared, out, rows);
            q.wait_and_throw();
            if (std::memcmp(ref, out, rows * kD * sizeof(float)) ||
                !std::all_of(out, out + rows * kD, [](float x) { return std::isfinite(x); })) {
                std::fprintf(stderr, "FAIL [q4s hybrid] rows=%d hits=%d\n", rows, h);
                ok = false;
            }
            checked += rows * kD;
        }
    }
    sycl::free(plan, q);
    sycl::free(buf, q);
    sycl::free(host, q);
    if (ok) std::printf("PASS [q4s hybrid] %zu floats bitwise identical\n", checked);
    return ok;
}

#endif
static bool check_native_hc(sycl::queue& q, bool mixed) {
    using namespace strata::kernels;
    constexpr int n = 2048, d = n * 4, rank = 256, hc = 4, width = 8;
    constexpr int rb = rank + 2 * hc + n + d, qb = n / 32 * 36;
    std::mt19937 rng(19283);
    std::vector<void*> owned;
    auto memory = [&]<class T>(size_t count) {
        auto* ptr = sycl::aligned_alloc_shared<T>(64, count, q);
        if (!ptr) throw std::bad_alloc();
        owned.push_back(ptr);
        return ptr;
    };
    auto bf = [&](size_t count) {
        auto* p = memory.template operator()<uint16_t>(count);
        for (size_t i = 0; i < count; ++i)
            p[i] = (rng() & 0x807f) | ((119 + rng() % 6) << 7);
        p[2] = 0; p[3] = 0x8000;
        return p;
    };
    auto sample = [&](size_t count) {
        auto* p = memory.template operator()<float>(count);
        for (size_t i = 0; i < count; ++i) p[i] = float(int(rng() % 301) - 150) / 111.f;
        return p;
    };
    auto *wd = bf(d * rank), *wi = bf(d * hc), *wu = bf(d * rank);
    auto* packed = memory.template operator()<uint8_t>(q4s_hc::bank_bytes);
    size_t raw_groups = 0;
    if (mixed) {
        // A single outlier in each tensor used to discard the whole packed image.
        wd[9] = wi[d * hc - 5] = wu[d * rank - 56] = uint16_t(91 << 7);
    }
    std::array<uint16_t, 512> outside{};
    outside[0] = 0x1000;
    outside[1] = 0x6000;
    if (q4s_hc::pack_hc_weight<true>(outside.data(), outside.size(), packed) ||
        q4s_hc::pack_hc_weight<false>(outside.data(), outside.size(), packed) ||
        !q4s_hc::pack_hc_weight<true>(wd, d * rank, packed, &raw_groups) ||
        !q4s_hc::pack_hc_weight<true>(wi, d * hc, packed + q4s_hc::hc_down_packed_bytes, &raw_groups) ||
        !q4s_hc::pack_hc_weight<false>(wu, d * rank, packed + q4s_hc::hc_down_inject_packed_bytes, &raw_groups) ||
        raw_groups != size_t(mixed ? 3 : 0))
        return false;
    auto *wn = sample(d), *r = sample(width * d), *bo = sample(width * n), *inj = sample(width * hc);
    auto* xn = sample(width * d);
    auto* output = memory.template operator()<float>(width * rb);
    auto* q8 = memory.template operator()<uint8_t>(width * qb);
    std::vector<uint8_t> ref(width * (rb * 4 + qb));
    bool ok = true;
    for (int count = 1; count <= width && ok; ++count) {
        for (bool apply : {false, true}) {
            for (int mode = 0; mode < 3; ++mode) {
                FusedGrArgs args[width]{};
                std::fill_n(output, count * rb, mode ? -41.f : -17.f);
                std::copy_n(r, count * d, output);
                std::fill_n(q8, count * qb, mode ? 0x2b : 0x4a);
                for (int t = 0; t < count; ++t) {
                    auto& a = args[t];
                    a.R = a.R_out = output + t * d;
                    a.apply = apply; a.bo_prev = bo + t * n; a.inj_prev = inj + t * hc;
                    a.w_norm = wn; a.w_down = wd; a.w_up = wu; a.w_inject = wi; a.eps = 1.e-6f;
                    a.lo = output + count * d + t * rank;
                    a.rs = output + count * (d + rank) + t * hc;
                    a.inject_out = output + count * (d + rank + hc) + t * hc;
                    a.mixed = output + count * (d + rank + 2 * hc) + t * n;
                }
                if (mode == 0) {
                    fused_gr_read_multi(args, count, xn, &q);
                    native_quantize_q8_1(args[0].mixed, q8, n, count, &q);
                } else {
                    args[0].q8_mixed = q8;
                    ok &= q4s_hc::read(args[0], count, xn, &q, mode == 2 ? packed : nullptr, mixed);
                }
                q.wait_and_throw();
                const size_t bytes = size_t(count) * rb * sizeof(float);
                if (!mode) {
                    std::memcpy(ref.data(), output, bytes);
                    std::memcpy(ref.data() + bytes, q8, count * qb);
                } else {
                    ok &= std::memcmp(ref.data(), output, bytes) == 0;
                    ok &= std::memcmp(ref.data() + bytes, q8, count * qb) == 0;
                    if (!ok) std::fprintf(stderr, "Q4S HC mismatch for %d rows, apply=%d packed=%d\n",
                                          count, int(apply), int(mode == 2));
                }
            }
        }
    }
    for (void* p : owned) sycl::free(p, q);
    std::printf("Q4S HC vs ordered BF16 read and Q8_1 quantizer, 1..8 rows %s\n", ok ? "PASS" : "FAIL");
    return ok;
}

// Compare against the two ordinary Q8_0 projections, including unequal row counts.
static bool check_cached_pair(sycl::queue& q, int a_rows, int b_rows) {
    using namespace strata::kernels;
    std::mt19937 rng(0x1234);
    const int dev = int(dpct::get_device_id(q.get_device()));
    const auto make_weight = [&](int rows) {
        std::vector<uint8_t> w(size_t(rows) * (kD / 32) * 34);
        for (size_t i = 0; i < w.size(); i += 34) {
            const uint16_t scale = float_to_half_host(float(1 + rng() % 20) / 512);
            std::memcpy(w.data() + i, &scale, sizeof(scale));
            for (int j = 2; j < 34; ++j) w[i + j] = uint8_t(rng());
        }
        auto* d = sycl::malloc_device<uint8_t>(w.size(), q);
        q.memcpy(d, w.data(), w.size()).wait_and_throw();
        return d;
    };
    auto* a = make_weight(a_rows);
    auto* b = make_weight(b_rows);
    std::vector<float> input(8 * kD);
    for (auto& x : input) x = float(int(rng() % 201) - 100) / 99.0f;
    auto* x = sycl::malloc_device<float>(input.size(), q);
    auto* xq = sycl::malloc_device<uint8_t>(native_q8_1_bytes(kD, 8), q);
    const int size = 8 * (a_rows + b_rows);
    auto* y = sycl::malloc_device<float>(size, q);
    q.memcpy(x, input.data(), input.size() * sizeof(float));
    native_quantize_q8_1(x, xq, kD, 8, &q);
    // Use the unmodified row-major blocks as the reference, before
    // registering their tiled Q8_0 image for the verifier.
    std::vector<uint16_t> dense(size_t(a_rows) * kD), expanded(dense.size());
    auto* scratch = sycl::malloc_device<uint16_t>(dense.size(), q);
    bool ok = !q4s_prompt_q8(a, a_rows, kD, scratch, &q);
    dequant_f16(8, a, 0, a_rows, kD, scratch, &q);
    q.memcpy(dense.data(), scratch, dense.size() * sizeof(uint16_t)).wait_and_throw();
    b60_make_mtp_q8_cache(a, a_rows, kD, 0x1fe, dev, &q);
    q.memset(scratch, 0xff, dense.size() * sizeof(uint16_t));
    ok &= !q4s_prompt_q8(a, a_rows - 1, kD, scratch, &q);
    ok &= !q4s_prompt_q8(a, a_rows, kD - 32, scratch, &q);
    ok &= q4s_prompt_q8(a, a_rows, kD, scratch, &q);
    q.memcpy(expanded.data(), scratch, expanded.size() * sizeof(uint16_t)).wait_and_throw();
    ok &= dense == expanded;
    std::printf("q4s_prompt_q8 %d x %d %s\n", a_rows, kD, ok ? "PASS" : "FAIL");
    sycl::free(scratch, q);
    ok &= !q4s_q8_pair(a, b, xq, y, y + 2 * a_rows, kD, a_rows, b_rows, 2, &q);
    b60_make_mtp_q8_cache(b, b_rows, kD, 0x1fe, dev, &q);
    for (int n = 1; n <= 8 && ok; ++n) {
        auto* z = y + n * a_rows;
        std::vector<float> ref(n * (a_rows + b_rows)), got(ref.size());
        native_mmvq(8, a, xq, y, kD, a_rows, n, &q);
        native_mmvq(8, b, xq, z, kD, b_rows, n, &q);
        q.memcpy(ref.data(), y, ref.size() * sizeof(float)).wait_and_throw();
        q.memset(y, 0xff, size * sizeof(float));
        ok = q4s_q8_pair(a, b, xq, y, z, kD, a_rows, b_rows, n, &q);
        q.memcpy(got.data(), y, got.size() * sizeof(float)).wait_and_throw();
        ok &= check_exact("q4s_q8_pair", got, ref);
    }
    b60_release_mtp_q8_cache(a, dev, &q);
    b60_release_mtp_q8_cache(b, dev, &q);
    for (void* p : std::vector<void*>{a, b, x, xq, y}) sycl::free(p, q);
    return ok;
}

// The output order within an expert is intentionally unspecified. Every
// (token, rank) must recover its own input and weight through the inverse map.
static bool check_device_groups(sycl::queue& q, int tokens) {
    using namespace strata::kernels;
    constexpr int experts = 256, k = 8;
    const int entries = tokens * k;
    auto* arena = sycl::malloc_shared<int32_t>(4 * entries + experts + 1, q);
    auto* ptrs = sycl::malloc_shared<const uint8_t*>(experts, q);
    auto* scratch = sycl::malloc_device<int32_t>(32 * experts, q);
    auto* weights = sycl::malloc_device<uint8_t>(experts * 64, q);
    auto* active = sycl::malloc_shared<int64_t>(1, q);
    if (!arena || !ptrs || !scratch || !weights || !active) throw std::bad_alloc();
    auto *ids = arena, *slots = ids + entries, *tok = slots + entries;
    auto *owner = tok + entries, *starts = owner + entries;
    Q4sResidentLayer layer{weights, {}};
    for (int i = 0; i < experts; ++i) layer.lines[i] = (i * 31 + 5) % experts;
    std::vector<int> counts(experts);
    for (int j = 0; j < entries; ++j) {
        // One expert per token is hot. Some experts receive no rows.
        ids[j] = j % k == 0 ? 255 : ((j / k * 17 + j % k * 31) % 233);
        ++counts[ids[j]];
    }
    *active = 7;
    auto group = [&](size_t bytes) {
        return q4s_group_routes(q, layer, ids, tokens, {ptrs, starts, tok, owner, slots},
                                scratch, bytes, active);
    };
    bool ok = !group(1) && group(32 * experts * sizeof(int32_t));
    q.wait_and_throw();
    ok &= starts[0] == 0 && starts[experts] == entries &&
          *active == 7 + std::count_if(counts.begin(), counts.end(), [](int n) { return n != 0; });
    for (int i = 0; i < experts; ++i)
        ok &= starts[i+1] - starts[i] == counts[i] && ptrs[i] == weights + layer.lines[i] * 64;
    std::vector<bool> seen(entries);
    for (int i = 0; i < entries && ok; ++i) {
        const int j = slots[i], e = ids[i];
        ok = j >= starts[e] && j < starts[e+1] && !seen[j] && tok[j] == i / k && owner[j] == e;
        if (ok) seen[j] = true;
    }
    for (void* p : std::vector<void*>{arena, ptrs, scratch, weights, active}) sycl::free(p, q);
    std::printf("Q4S device groups (%d tokens) %s\n", tokens, ok ? "PASS" : "FAIL");
    return ok;
}
#endif

#ifdef STRATA_Q4_LITE
#ifdef STRATA_Q4S_BMG_AOT
// Exercise every supported gate/down pair, both native and panelled slots
// in one verify call, and restoration for the exact prompt path.
static bool check_panel_case(sycl::queue& q, const std::array<int, 12>& counts) {
    using namespace strata::kernels;
    constexpr int groups = 12;
    std::mt19937 rng(13917);
    std::vector<SynthExpert> weights;
    for (int up : {3, 4, 7}) {
        for (int down : {3, 4, 5, 7}) {
            auto e = make_synthetic_expert(rng, up, down, true);
            e.hdr.body_bytes += 7168;
            e.blob.resize(e.blob.size() + 7168, 0xb3);
            std::memcpy(e.blob.data(), &e.hdr, sizeof(e.hdr));
            if (!q4s_bmg::supports_panels(e.hdr)) return false;
            weights.push_back(std::move(e));
        }
    }
    auto unsupported = weights[0].hdr;
    unsupported.gu_code = 1;
    if (q4s_bmg::supports_panels(unsupported)) return false;
    std::vector<void*> allocated;
    auto memory = [&]<class T>(size_t n) {
        auto* ptr = sycl::aligned_alloc_device<T>(256, n, q);
        if (!ptr) throw std::bad_alloc();
        allocated.push_back(ptr);
        return ptr;
    };
    std::vector<uint8_t*> blobs;
#ifdef STRATA_Q4_LITE
    std::vector<int32_t> prefix{0}, tokens, dest, tiles, verify_start{0}, verify_dst, verify_tok;
#else
    std::vector<int32_t> prefix{0}, tokens, dest, verify_start{0}, verify_dst, verify_tok;
#endif
    for (int g = 0; g < groups; ++g) {
        auto& b = weights[g].blob;
        blobs.push_back(memory.operator()<uint8_t>(b.size()));
        q.memcpy(blobs.back(), b.data(), b.size());
        const int start = prefix.back(), end = start + counts[g];
        prefix.push_back(end);
        for (int r = start; r < end; ++r) tokens.push_back((g + r) % 71);
#ifdef STRATA_Q4_LITE
        for (int r = start; r < end; r += 32)
            tiles.push_back(g | (r << 8) | (std::min(end - r, 32) << 23));
#endif
        for (int i = g; i < 16; i += groups) {
            verify_tok.push_back(i / 8);
            verify_dst.push_back(i);
        }
        verify_start.push_back(int(verify_dst.size()));
    }
    const int n = int(tokens.size());
    for (int i = n; i > 0; --i) dest.push_back(i - 1);
    std::vector<float> x(71 * kD);
    for (auto& v : x) v = std::uniform_real_distribution<float>(-0.125f, 0.125f)(rng);
    auto upload = [&]<class T>(const std::vector<T>& host) {
        auto* p = memory.operator()<T>(host.size());
        q.memcpy(p, host.data(), host.size() * sizeof(T));
        return p;
    };
    auto** ptr = upload(blobs);
#ifdef STRATA_Q4_LITE
    auto *begin = upload(prefix), *src = upload(tokens), *dst = upload(dest), *map = upload(tiles);
#else
    auto *begin = upload(prefix), *src = upload(tokens), *dst = upload(dest);
#endif
    auto *vb = upload(verify_start), *vs = upload(verify_tok), *vd = upload(verify_dst);
    int32_t active = groups;
    auto* size = memory.operator()<int32_t>(1);
    q.memcpy(size, &active, sizeof(active));
    auto* input = upload(x);
    auto* gu = memory.operator()<float>(q4s_gu_scratch_floats(n, kI));
    auto* act = memory.operator()<float>(q4s_act_scratch_floats(n, kI));
    auto* out = memory.operator()<float>(size_t(n) * kD);
#ifdef STRATA_Q4_LITE
    auto evaluate = [&](bool decode, bool exact, bool mapped) {
#else
    auto evaluate = [&](bool decode, bool exact) {
#endif
        std::vector<float> result((decode ? 16 : n) * kD);
        q.memset(out, 0xa5, result.size() * sizeof(float));
        if (decode) {
            q4s_expert_grouped(reinterpret_cast<const unsigned long long*>(ptr), vb, size, vd, vs, groups, 16, input,
                               gu, act, out, kD, kI, &q, true);
        } else {
#ifdef STRATA_Q4_LITE
            q4s_prefill_grouped(ptr, begin, src, dst, groups, n, 71, input, gu, act, out, kD, kI, &q,
                                exact, mapped ? map : nullptr, mapped ? int(tiles.size()) : 0);
#else
            q4s_prefill_grouped(ptr, begin, src, dst, groups, n, 71, input, gu, act, out, kD, kI, &q, exact);
#endif
        }
        q.memcpy(result.data(), out, result.size() * sizeof(float)).wait_and_throw();
        return result;
    };
    // Each case needs the original reader even after an earlier case
    // initialized the process-wide panel cache.
    strata::qwen4_bmg::partial_q4s_serving.store(false, std::memory_order_relaxed);
#ifdef STRATA_Q4_LITE
    const auto verify = evaluate(true, false, false);
    const auto prompt = evaluate(false, false, false);
    const auto exact = evaluate(false, true, false);
#else
    const auto verify = evaluate(true, false);
    const auto prompt = evaluate(false, false);
    const auto exact = evaluate(false, true);
#endif
    // Exercise both scale orders within each tile. Include zero blocks,
    // exponents around the lower fast-path bound, and very small rows.
    auto tail = x;
    constexpr int shifts[] = {-110, -82, -44, -43, -42, -41, -32, 0};
    for (size_t i = 0; i < tail.size(); ++i) {
        const size_t group = i / 64;
        tail[i] = (group % 13 == 0) ? 0.f : std::ldexp(tail[i], shifts[group % 8]);
    }
    q.memcpy(input, tail.data(), tail.size() * sizeof(float));
#ifdef STRATA_Q4_LITE
    const auto tiny = evaluate(false, false, false);
#else
    const auto tiny = evaluate(false, false);
#endif
    q.memcpy(input, x.data(), x.size() * sizeof(float));
    strata::qwen4_bmg::partial_q4s_serving.store(true, std::memory_order_relaxed);
    bool ok = q4s_prepare_panel_cache(q, blobs.data(), groups);
    for (int g = 0; g < groups; ++g) {
        auto& e = weights[g];
        const size_t bytes = e.blob.size();
        if (cpu::cpu_avx2_ok()) {
            auto* packed = sycl::aligned_alloc_host<uint8_t>(64, bytes, q);
            if (!packed) throw std::bad_alloc();
            std::vector<uint8_t> actual(bytes);
            q.memcpy(actual.data(), blobs[g], bytes).wait_and_throw();
            ok &= q4s_bmg::pack_avx2(e.hdr, e.body(), packed);
            ok &= std::memcmp(actual.data(), packed, bytes) == 0;
            sycl::free(packed, q);
        }
        if ((g % 3) == 0) q.memcpy(blobs[g], e.blob.data(), bytes);
    }
    auto same = [&](const char* name, const auto& got, const auto& expected) {
        return check_exact(name, got, expected) &&
               std::memcmp(got.data(), expected.data(), got.size() * sizeof(float)) == 0;
    };
    auto restored = [&] {
        for (int g = 0; g < groups; ++g) {
            std::vector<uint8_t> bytes(weights[g].blob.size());
            q.memcpy(bytes.data(), blobs[g], bytes.size()).wait_and_throw();
            if (bytes != weights[g].blob) return false;
        }
        return true;
    };
#ifdef STRATA_Q4_LITE
    ok &= same("q4s_partial_mixed_verify", evaluate(true, false, false), verify);
    ok &= same("q4s_partial_tiles", evaluate(false, false, true), prompt);
    ok &= same("q4s_partial_panels", evaluate(false, false, false), prompt);
#else
    ok &= same("q4s_partial_mixed_verify", evaluate(true, false), verify);
    ok &= same("q4s_partial_panels", evaluate(false, false), prompt);
#endif
    if (n / groups < 4) ok &= restored();  // Check before force_exact can restore the blobs.
    q.memcpy(input, tail.data(), tail.size() * sizeof(float));
#ifdef STRATA_Q4_LITE
    ok &= same("q4s_partial_exponents", evaluate(false, false, true), tiny);
#else
    ok &= same("q4s_partial_exponents", evaluate(false, false), tiny);
#endif
    q.memcpy(input, x.data(), x.size() * sizeof(float));
#ifdef STRATA_Q4_LITE
    ok &= same("q4s_partial_exact", evaluate(false, true, true), exact);
#else
    ok &= same("q4s_partial_exact", evaluate(false, true), exact);
#endif
    ok &= restored();
    for (auto* p : allocated) sycl::free(p, q);
    std::printf("Partial Q4S S_K layout, %d rows in %d groups: %s\n", n, groups, ok ? "PASS" : "FAIL");
    return ok;
}
static bool check_partial_panels(sycl::queue& q) {
    // Cover the scalar restore path, all three XMX density thresholds
    // and partial 8/16/24/32-row fragments at irregular group boundaries.
    bool ok = check_panel_case(q, {1, 2, 3, 4, 2, 3, 4, 1, 2, 3, 4, 7});
    ok &= check_panel_case(q, {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 6});
    ok &= check_panel_case(q, {1, 4, 7, 8, 9, 10, 12, 15, 16, 17, 20, 25});
    ok &= check_panel_case(q, {1, 8, 9, 15, 16, 17, 23, 24, 25, 31, 32, 71});
    ok &= check_panel_case(q, {31, 32, 33, 47, 48, 49, 55, 56, 57, 63, 64, 71});
    return ok;
}
#endif

#endif
int main(int argc, char** argv) {
    const bool resident = argc == 2 && !std::strcmp(argv[1], "--resident");
#ifdef STRATA_Q4_LITE
    const bool partial = argc == 2 && !std::strcmp(argv[1], "--partial");
#endif
#ifndef STRATA_Q4S_BMG_AOT
#ifdef STRATA_Q4_LITE
    if (resident || partial) return 77;
#else
    if (resident) return 77;
#endif
#endif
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
#ifdef STRATA_Q4S_BMG_AOT
#ifdef STRATA_Q4_LITE
    if (partial) {
        if (!strata::qwen4_bmg::verify(q->get_device())) return 77;
        strata::qwen4_bmg::partial_q4s_serving.store(true, std::memory_order_relaxed);
        strata::kernels::cpu::q4s_use_short_rows(true);
        all_ok &= check_partial_publish(*q);
#ifdef STRATA_Q4_LITE
        all_ok &= check_workspace_hc(*q);
        all_ok &= check_native_hc(*q, false);
#endif
    }
    if (!resident) all_ok &= check_q4s_hybrid(*q);
#endif
    if (resident) {
        if (strata::intel_gpu_gen(q->get_device()) != strata::IntelGpuGen::Battlemage ||
            strata::intel_gpu_xe3(q->get_device())) return 77;
        const char* mode = std::getenv("STRATA_Q4S_XMX_1PASS");
        if (!mode || std::strcmp(mode, "1")) return 1;
        for (int tokens : {1, 1535, 1536, 1537, 4095, 4096})
            all_ok &= check_device_groups(*q, tokens);
    }
    if (strata::kernels::b60_mtp_q8_cache_requested()) {
        all_ok &= check_cached_pair(*q, 8192, 4096);
        all_ok &= check_cached_pair(*q, 512, 512);
        all_ok &= check_native_hc(*q, false);
        all_ok &= check_native_hc(*q, true);
    }
#endif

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
#ifdef STRATA_Q4_LITE
            // The short partial-cache path handles up to 16 routes for a one- or two-row verify window.
            const int cnt = 1 + g % (partial ? 2 : T);
#else
            const int cnt = 1 + (g % T);   // 1, 2, 3, 4, 1, 2, 3, 4 entries per group
#endif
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
    for (int panel : {0, 16, 32, 64}) {
        if (resident && panel != 64) continue;
        // Include empty groups, a partial first panel and a group spanning three
        // panels. Reverse the destinations to catch stores to the group index.
        const bool wide = panel != 0;
        const int T = wide ? 133 : 24;
        const std::vector<int> counts = wide ? std::vector<int>{1, panel - 1, panel, panel + 1, 0,
            2 * panel + 1, panel / 4 + 1, panel / 2, 5 * panel / 4} : std::vector<int>{20, 12, 7, 1};
        const int G = static_cast<int>(counts.size());
        const int pairs[][2] = {{1, 4}, {7, 2}, {4, 6}, {8, 3}, {1, 1}, {5, 7}, {3, 1}, {6, 8}, {2, 5}};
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

        if (wide) std::reverse(ent_dst.begin(), ent_dst.end());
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
        all_ok &= check_exact(wide ? "q4s_prefill_panels_exact" : "q4s_prefill_grouped_exact", h_got, h_ref);

        // Auto mode (Xe2 XMX on Battlemage, SG32 exact on Alchemist)
        q->memset(d_out, 0, h_ref.size() * sizeof(float));
        strata::kernels::q4s_prefill_grouped(d_ptr, d_start, d_tok, d_dst, G, E, max_rows,
                                             d_xr, d_gu, d_act, d_out, kD, kI, q, /*force_exact=*/false);
        q->memcpy(h_got.data(), d_out, h_got.size() * sizeof(float)).wait();
#ifdef STRATA_Q4S_BMG_AOT
        if (resident) {
            // The reference above uses main's original 16-row one-pass XMX.
            // Match all eight weight codes, uneven panels, and a reversed
            // destination map after rounding each down result just once.
            auto* owner = sycl::malloc_shared<int32_t>(E, *q);
            for (int g = 0; g < G; ++g)
                std::fill(owner + grp_start[g], owner + grp_start[g + 1], g);
            auto* input = sycl::malloc_device<float>(h_x.size(), *q);
            q->memcpy(input, h_x.data(), h_x.size() * sizeof(float));
            auto* down = reinterpret_cast<sycl::half*>(d_out);
            q->memset(down, 0xff, h_got.size() * sizeof(sycl::half));
            strata::kernels::q4s_project_routes(*q, {d_ptr, d_start, d_tok, owner, nullptr}, G, E,
                                                input, T, d_xr, d_gu, d_act, down);
            std::vector<uint16_t> packed(h_got.size());
            q->memcpy(packed.data(), down, packed.size() * sizeof(uint16_t)).wait_and_throw();
            size_t errors = 0;
            for (int e = 0; e < E; ++e) {
                for (int d = 0; d < kD; ++d) {
                    float ref = h_got[size_t(ent_dst[e]) * kD + d];
                    const auto expected = float_to_half_host(std::clamp(ref, -65504.f, 65504.f));
                    errors += !std::isfinite(ref) || packed[size_t(e) * kD + d] != expected;
                }
            }
            std::printf("Q4S resident one-pass vs original, %zu / %zu unequal\n", errors, packed.size());
            all_ok &= !errors;
            sycl::free(input, *q);
            sycl::free(owner, *q);
        } else
#endif
        {
            all_ok &= check_close(wide ? "q4s_prefill_panels_auto" : "q4s_prefill_grouped_auto",
                                  h_got, h_ref, 5e-3, 1e-5, 1e-3);
        }
#ifdef STRATA_Q4S_BMG_AOT
        if (!resident && wide && strata::intel_gpu_gen(q->get_device()) == strata::IntelGpuGen::Battlemage) {
            // Append empty groups. The original XMX path handles an average
            // of six entries per group, without changing any nonempty group,
            // arithmetic inputs, or destinations. No test dispatch flag.
            const int padded = E / 6;
            if (padded <= G || E / padded != 6) return 1;
            h_ptrs.resize(padded, nullptr);
            grp_start.resize(padded + 1, E);
            auto** ptrs = sycl::malloc_device<const uint8_t*>(padded, *q);
            auto* starts = sycl::malloc_device<int32_t>(padded + 1, *q);
            q->memcpy(ptrs, h_ptrs.data(), h_ptrs.size() * sizeof(*ptrs));
            q->memcpy(starts, grp_start.data(), grp_start.size() * sizeof(*starts));
            q->memset(d_out, 0xa5, h_ref.size() * sizeof(float));
            strata::kernels::q4s_prefill_grouped(ptrs, starts, d_tok, d_dst, padded, E, max_rows,
                                                  d_xr, d_gu, d_act, d_out, kD, kI, q, false);
            std::vector<float> old(h_ref.size());
            q->memcpy(old.data(), d_out, old.size() * sizeof(float)).wait_and_throw();
            sycl::free(starts, *q);
            sycl::free(ptrs, *q);
            all_ok &= check_exact("q4s_panels_vs_original_xmx", h_got, old);
            all_ok &= std::memcmp(h_got.data(), old.data(), old.size() * sizeof(float)) == 0;
        }
#endif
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

#ifdef STRATA_Q4_LITE
#ifdef STRATA_Q4S_BMG_AOT
    if (partial) all_ok &= check_partial_panels(*q);
#endif
#endif
    if (!all_ok) {
        std::fprintf(stderr, "sycl_q4s_parity: FAILED\n");
        return 1;
    }
    std::printf("sycl_q4s_parity: ALL PASS\n");
    return 0;
}
