// tests/core/uncert_gate_cpu_test.cpp - Pure CPU unit & adversarial test suite for the
// on-GPU 12-byte/tok uncertainty gate (compatible with dflash2, UBTree, and CUDA Graphs).
//
// Zero CUDA runtime calls / zero GPU init. Simulates the exact warp/block bitonic top-32 reduction,
// inter-block merge, epilogue, and late-layer router entropy accumulation against an FP64 oracle.
#include "strata/kernels/uncert_gate.hpp"
#include "strata/spec/ubtree.hpp"

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

namespace {

using namespace strata::kernels;

inline uint32_t f32_bits(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    return u;
}

inline int popcnt32(uint32_t v) {
    int c = 0;
    while (v != 0u) {
        v &= (v - 1u);
        ++c;
    }
    return c;
}

inline int ctz32(uint32_t v) {
    int c = 0;
    while ((v & 1u) == 0u) {
        v >>= 1;
        ++c;
    }
    return c;
}

inline float bits_f32(uint32_t u) {
    float x = 0.0f;
    std::memcpy(&x, &u, sizeof(x));
    return x;
}

inline float neg_inf_f() { return bits_f32(0xff800000u); }
inline float pos_inf_f() { return bits_f32(0x7f800000u); }
inline float qnan_f() { return bits_f32(0x7fc00000u); }

// ---- Exact CPU mirror of CUDA warp primitives (32 lanes) ----
using WarpF = std::array<float, 32>;

WarpF sim_bitonic_cmp_exch(const WarpF& v, int dist, bool ascending_mask_uniform, int size_for_dir = 0) {
    WarpF out{};
    for (int lane = 0; lane < 32; ++lane) {
        const float other = v[lane ^ dist];
        const bool ascending = (size_for_dir == 0) ? ascending_mask_uniform : ((lane & size_for_dir) == 0);
        const bool is_upper = (lane & dist) != 0;
        const bool want_max = ascending ? is_upper : !is_upper;
        out[lane] = want_max ? std::fmax(v[lane], other) : std::fmin(v[lane], other);
    }
    return out;
}

WarpF sim_warp_bitonic_sort_asc(WarpF v) {
    v = sim_bitonic_cmp_exch(v, 1, false, 2);

    v = sim_bitonic_cmp_exch(v, 2, false, 4);
    v = sim_bitonic_cmp_exch(v, 1, false, 4);

    v = sim_bitonic_cmp_exch(v, 4, false, 8);
    v = sim_bitonic_cmp_exch(v, 2, false, 8);
    v = sim_bitonic_cmp_exch(v, 1, false, 8);

    v = sim_bitonic_cmp_exch(v, 8, false, 16);
    v = sim_bitonic_cmp_exch(v, 4, false, 16);
    v = sim_bitonic_cmp_exch(v, 2, false, 16);
    v = sim_bitonic_cmp_exch(v, 1, false, 16);

    v = sim_bitonic_cmp_exch(v, 16, true);
    v = sim_bitonic_cmp_exch(v, 8, true);
    v = sim_bitonic_cmp_exch(v, 4, true);
    v = sim_bitonic_cmp_exch(v, 2, true);
    v = sim_bitonic_cmp_exch(v, 1, true);
    return v;
}

WarpF sim_warp_bitonic_merge_top32_desc(const WarpF& a_desc, const WarpF& b_asc) {
    WarpF v{};
    for (int lane = 0; lane < 32; ++lane) v[lane] = std::fmax(a_desc[lane], b_asc[lane]);
    v = sim_bitonic_cmp_exch(v, 16, false);
    v = sim_bitonic_cmp_exch(v, 8, false);
    v = sim_bitonic_cmp_exch(v, 4, false);
    v = sim_bitonic_cmp_exch(v, 2, false);
    v = sim_bitonic_cmp_exch(v, 1, false);
    return v;
}

WarpF sim_warp_insert_top32_desc(const WarpF& w_top, float val) {
    int pos = -1;
    for (int lane = 0; lane < 32; ++lane) {
        if (val > w_top[lane]) { pos = lane; break; }
    }
    assert(pos >= 0 && pos < 32);
    WarpF out{};
    for (int lane = 0; lane < 32; ++lane) {
        if (lane == pos) out[lane] = val;
        else if (lane > pos) out[lane] = w_top[lane - 1];
        else out[lane] = w_top[lane];
    }
    return out;
}

WarpF reverse_warp(const WarpF& a) {
    WarpF r{};
    for (int i = 0; i < 32; ++i) r[i] = a[31 - i];
    return r;
}

// ---- Exact CPU mirror of router_entropy_accum_kernel ----
void sim_router_entropy_accum(const float* logits, int n_tok, int n_expert, float* rsum_out, bool overwrite) {
    const float ninf = neg_inf_f();
    for (int tk = 0; tk < n_tok; ++tk) {
        if (n_expert <= 0) {
            if (overwrite) rsum_out[tk] = 0.0f;
            continue;
        }
        const float* row = logits + (size_t) tk * (size_t) n_expert;
        float lane_mx[32];
        int has_nan = 0;
        for (int lane = 0; lane < 32; ++lane) {
            float mx = ninf;
            for (int e = lane; e < n_expert; e += 32) {
                const float x = row[e];
                if (uncert_is_nan_bits(f32_bits(x))) has_nan = 1;
                else if (x > mx) mx = x;
            }
            lane_mx[lane] = mx;
        }
        float mx = ninf;
        for (int lane = 0; lane < 32; ++lane) mx = std::fmax(mx, lane_mx[lane]);

        float h = 0.0f;
        if (has_nan) {
            h = qnan_f();
        } else if (uncert_is_pos_inf_bits(f32_bits(mx))) {
            int c_inf = 0;
            for (int e = 0; e < n_expert; ++e) c_inf += uncert_is_pos_inf_bits(f32_bits(row[e])) ? 1 : 0;
            h = c_inf > 1 ? std::log((float) c_inf) : 0.0f;
        } else if (mx > ninf) {
            // Exact warp-xor butterfly sum order (32 lanes)
            float z_lane[32] = {};
            float ned_lane[32] = {};
            for (int lane = 0; lane < 32; ++lane) {
                float z = 0.0f, ned = 0.0f;
                for (int e = lane; e < n_expert; e += 32) {
                    const float x = row[e];
                    if (x > ninf) {
                        const float d = x - mx;
                        const float ex = std::exp(d);
                        z += ex;
                        if (ex > 0.0f) ned += (-d) * ex;
                    }
                }
                z_lane[lane] = z;
                ned_lane[lane] = ned;
            }
            for (int off = 16; off > 0; off >>= 1) {
                float nz[32], nn[32];
                for (int lane = 0; lane < 32; ++lane) {
                    nz[lane] = z_lane[lane] + z_lane[lane ^ off];
                    nn[lane] = ned_lane[lane] + ned_lane[lane ^ off];
                }
                std::memcpy(z_lane, nz, sizeof(z_lane));
                std::memcpy(ned_lane, nn, sizeof(ned_lane));
            }
            const float z = z_lane[0];
            const float ned = ned_lane[0];
            h = z > 0.0f ? std::fmax(0.0f, std::log(z) + ned / z) : 0.0f;
        }
        if (overwrite) rsum_out[tk] = h;
        else rsum_out[tk] += h;
    }
}

// ---- Exact CPU mirror of vocab_uncertainty_rows_kernel ----
void sim_vocab_uncertainty_rows(const float* logits, int n_rows, int n_vocab,
                                const float* router_h_sum, int n_late_layers,
                                UncertRow* out_rows,
                                std::vector<WarpF>* out_top32 = nullptr) {
    constexpr int kWarps = kUncertThreads / 32;
    const int nb = std::min(kUncertBlocks, std::max(1, (n_vocab + 4095) / 4096));
    const int per_block = (n_vocab + nb - 1) / nb;
    const float ninf = neg_inf_f();

    if (out_top32 != nullptr) out_top32->resize((size_t) n_rows);

    for (int row = 0; row < n_rows; ++row) {
        const float* l = logits + (size_t) row * (size_t) n_vocab;
        std::array<WarpF, kUncertBlocks> block_tops{};
        unsigned any_nan = 0u;

        // Stage 1: nb blocks
        for (int b = 0; b < nb; ++b) {
            const int lo = b * per_block;
            const int hi = std::min(n_vocab, lo + per_block);
            const int n_elem = hi > lo ? (hi - lo) : 0;
            const int n_steps = (n_elem + (kUncertThreads - 1)) / kUncertThreads;

            std::array<WarpF, kWarps> s_top{};
            int b_nan = 0;

            for (int w = 0; w < kWarps; ++w) {
                WarpF w_top;
                w_top.fill(ninf);
                int nan_flag = 0;
                for (int s = 0; s < n_steps; ++s) {
                    WarpF xv{};
                    unsigned mask = 0u;
                    const float thresh = w_top[31];
                    for (int lane = 0; lane < 32; ++lane) {
                        const int tid = w * 32 + lane;
                        const int idx = lo + s * kUncertThreads + tid;
                        float x = (idx < hi) ? l[idx] : ninf;
                        if (uncert_is_nan_bits(f32_bits(x))) {
                            nan_flag = 1;
                            x = ninf;
                        }
                        xv[lane] = x;
                        if (x > thresh) mask |= (1u << lane);
                    }
                    if (mask == 0u) continue;
                    const int cnt = popcnt32(mask);
                    if (cnt == 1) {
                        const int src = ctz32(mask);
                        w_top = sim_warp_insert_top32_desc(w_top, xv[src]);
                    } else {
                        WarpF cand{};
                        for (int lane = 0; lane < 32; ++lane) cand[lane] = (xv[lane] > thresh) ? xv[lane] : ninf;
                        cand = sim_warp_bitonic_sort_asc(cand);
                        w_top = sim_warp_bitonic_merge_top32_desc(w_top, cand);
                    }
                }
                if (nan_flag) b_nan = 1;
                s_top[w] = w_top;
            }
            for (int w = 0; w < 4; ++w) s_top[w] = sim_warp_bitonic_merge_top32_desc(s_top[w], reverse_warp(s_top[w + 4]));
            for (int w = 0; w < 2; ++w) s_top[w] = sim_warp_bitonic_merge_top32_desc(s_top[w], reverse_warp(s_top[w + 2]));
            block_tops[b] = sim_warp_bitonic_merge_top32_desc(s_top[0], reverse_warp(s_top[1]));
            if (b_nan) any_nan = 1u;
        }

        // Stage 2: last block reduces nb <= 32 block_tops -> global top-32
        std::array<WarpF, kWarps> s_top{};
        for (int w = 0; w < kWarps; ++w) {
            WarpF w_top;
            if (w < nb) w_top = block_tops[w];
            else w_top.fill(ninf);
            for (int bb = w + kWarps; bb < nb; bb += kWarps) {
                w_top = sim_warp_bitonic_merge_top32_desc(w_top, reverse_warp(block_tops[bb]));
            }
            s_top[w] = w_top;
        }
        for (int w = 0; w < 4; ++w) s_top[w] = sim_warp_bitonic_merge_top32_desc(s_top[w], reverse_warp(s_top[w + 4]));
        for (int w = 0; w < 2; ++w) s_top[w] = sim_warp_bitonic_merge_top32_desc(s_top[w], reverse_warp(s_top[w + 2]));
        const WarpF g_top = sim_warp_bitonic_merge_top32_desc(s_top[0], reverse_warp(s_top[1]));
        if (out_top32 != nullptr) (*out_top32)[(size_t) row] = g_top;

        // Epilogue in warp 0
        const float z1 = g_top[0];
        const float z2 = g_top[1];
        float h_vocab = 0.0f;
        float margin = 0.0f;
        if (any_nan != 0u) {
            h_vocab = qnan_f();
            margin = qnan_f();
        } else if (uncert_is_pos_inf_bits(f32_bits(z1))) {
            int n_inf = 0;
            for (int lane = 0; lane < 32; ++lane) n_inf += uncert_is_pos_inf_bits(f32_bits(g_top[lane])) ? 1 : 0;
            h_vocab = n_inf > 1 ? std::log((float) n_inf) : 0.0f;
            margin = n_inf >= 2 ? 0.0f : pos_inf_f();
        } else if (z1 > ninf) {
            margin = (z2 > ninf) ? (z1 - z2) : pos_inf_f();
            float et[32] = {};
            float ned[32] = {};
            for (int lane = 1; lane < 32; ++lane) {
                if (uncert_is_finite_bits(f32_bits(g_top[lane]))) {
                    const float d = g_top[lane] - z1;
                    const float ex = std::exp(d);
                    et[lane] = ex;
                    if (ex > 0.0f) ned[lane] = (-d) * ex;
                }
            }
            for (int off = 16; off > 0; off >>= 1) {
                float net[32], nned[32];
                for (int lane = 0; lane < 32; ++lane) {
                    net[lane] = et[lane] + et[lane ^ off];
                    nned[lane] = ned[lane] + ned[lane ^ off];
                }
                std::memcpy(et, net, sizeof(et));
                std::memcpy(ned, nned, sizeof(ned));
            }
            h_vocab = std::fmax(0.0f, std::log1p(et[0]) + ned[0] / (1.0f + et[0]));
        }
        const float h_router =
            (router_h_sum != nullptr && n_late_layers > 0) ? (router_h_sum[row] / (float) n_late_layers) : 0.0f;
        out_rows[row] = UncertRow{h_vocab, margin, h_router};
    }
}

// ---- Independent FP64 Reference Oracle ----
struct OracleResult {
    double h_vocab_top32 = 0.0;
    double margin_z1_z2 = 0.0;
    double h_vocab_trunc_fullz = 0.0;  // Option 2 for mathematical falsification comparison
    std::array<float, 32> top32{};
    bool has_nan = false;
};

OracleResult fp64_vocab_oracle(const std::vector<float>& logits) {
    OracleResult res;
    res.top32.fill(neg_inf_f());
    std::vector<float> valid;
    valid.reserve(logits.size());
    for (float x : logits) {
        if (uncert_is_nan_bits(f32_bits(x))) {
            res.has_nan = true;
            return res;
        }
        valid.push_back(x);
    }
    if (valid.empty()) return res;
    std::sort(valid.begin(), valid.end(), [](float a, float b) { return a > b; });
    const size_t k = std::min<size_t>(32, valid.size());
    for (size_t i = 0; i < k; ++i) res.top32[i] = valid[i];

    const float z1 = res.top32[0];
    const float z2 = res.top32[1];
    if (uncert_is_pos_inf_bits(f32_bits(z1))) {
        int n_inf = 0;
        for (size_t i = 0; i < k; ++i) n_inf += uncert_is_pos_inf_bits(f32_bits(res.top32[i])) ? 1 : 0;
        res.h_vocab_top32 = n_inf > 1 ? std::log((double) n_inf) : 0.0;
        res.margin_z1_z2 = n_inf >= 2 ? 0.0 : std::numeric_limits<double>::infinity();
        return res;
    }
    if (!(z1 > neg_inf_f())) {
        res.h_vocab_top32 = 0.0;
        res.margin_z1_z2 = 0.0;
        return res;
    }
    res.margin_z1_z2 = (z2 > neg_inf_f()) ? ((double) z1 - (double) z2) : std::numeric_limits<double>::infinity();

    // Exact FP64 renormalized top-32 entropy
    double z32 = 0.0;
    double p32[32] = {};
    for (size_t i = 0; i < k; ++i) {
        if (uncert_is_finite_bits(f32_bits(res.top32[i]))) {
            p32[i] = std::exp((double) res.top32[i] - (double) z1);
            z32 += p32[i];
        }
    }
    double h = 0.0;
    for (size_t i = 0; i < k; ++i) {
        if (p32[i] > 0.0) {
            const double pi = p32[i] / z32;
            h -= pi * std::log(pi);
        }
    }
    res.h_vocab_top32 = std::max(0.0, h);

    // Option 2 (truncated full-vocab Z numerator) for contrast proof
    double zfull = 0.0;
    for (float x : valid) {
        if (uncert_is_finite_bits(f32_bits(x))) zfull += std::exp((double) x - (double) z1);
    }
    double h_trunc = 0.0;
    for (size_t i = 0; i < k; ++i) {
        if (p32[i] > 0.0) {
            const double pi = p32[i] / zfull;
            h_trunc -= pi * std::log(pi);
        }
    }
    res.h_vocab_trunc_fullz = h_trunc;
    return res;
}

double fp64_router_oracle(const std::vector<float>& logits) {
    for (float x : logits)
        if (uncert_is_nan_bits(f32_bits(x))) return std::numeric_limits<double>::quiet_NaN();
    if (logits.empty()) return 0.0;
    float mx = neg_inf_f();
    for (float x : logits) mx = std::fmax(mx, x);
    if (uncert_is_pos_inf_bits(f32_bits(mx))) {
        int c = 0;
        for (float x : logits) c += uncert_is_pos_inf_bits(f32_bits(x)) ? 1 : 0;
        return c > 1 ? std::log((double) c) : 0.0;
    }
    if (!(mx > neg_inf_f())) return 0.0;
    double z = 0.0;
    for (float x : logits)
        if (x > neg_inf_f()) z += std::exp((double) x - (double) mx);
    double h = 0.0;
    for (float x : logits) {
        if (x > neg_inf_f()) {
            const double p = std::exp((double) x - (double) mx) / z;
            if (p > 0.0) h -= p * std::log(p);
        }
    }
    return std::max(0.0, h);
}

int g_pass = 0;
int g_fail = 0;

void check_case(const char* name, const std::vector<float>& logits, double h_abs_tol = 2e-5, double h_rel_tol = 1e-4,
                double m_abs_tol = 1e-5) {
    UncertRow got{};
    std::vector<WarpF> got_top32;
    sim_vocab_uncertainty_rows(logits.data(), 1, (int) logits.size(), nullptr, 0, &got, &got_top32);
    const OracleResult ref = fp64_vocab_oracle(logits);

    bool ok = true;
    if (ref.has_nan) {
        ok = std::isnan(got.h_vocab_top32) && std::isnan(got.margin_z1_z2);
    } else {
        // Exact bit-for-bit top-32 multiset parity!
        for (int i = 0; i < 32; ++i) {
            if (got_top32[0][i] != ref.top32[i]) {
                if (!(std::isinf(got_top32[0][i]) && std::isinf(ref.top32[i]) &&
                      std::signbit(got_top32[0][i]) == std::signbit(ref.top32[i]))) {
                    std::fprintf(stderr, "FAIL [%s] top32[%d] mismatch: got=%.9g ref=%.9g\n", name, i,
                                 got_top32[0][i], ref.top32[i]);
                    ok = false;
                }
            }
        }
        const double herr = std::fabs((double) got.h_vocab_top32 - ref.h_vocab_top32);
        const double hlim = std::max(h_abs_tol, h_rel_tol * std::fabs(ref.h_vocab_top32));
        if (std::isnan(got.h_vocab_top32) || herr > hlim) {
            std::fprintf(stderr, "FAIL [%s] H_vocab_top32: got=%.9g ref=%.9g err=%.3e > %.3e\n", name,
                         got.h_vocab_top32, ref.h_vocab_top32, herr, hlim);
            ok = false;
        }
        if (std::isinf(ref.margin_z1_z2)) {
            if (!std::isinf(got.margin_z1_z2) || got.margin_z1_z2 <= 0.0f) {
                std::fprintf(stderr, "FAIL [%s] margin expected +inf, got=%.9g\n", name, got.margin_z1_z2);
                ok = false;
            }
        } else {
            const double merr = std::fabs((double) got.margin_z1_z2 - ref.margin_z1_z2);
            if (std::isnan(got.margin_z1_z2) || merr > m_abs_tol) {
                std::fprintf(stderr, "FAIL [%s] margin_z1_z2: got=%.9g ref=%.9g err=%.3e\n", name,
                             got.margin_z1_z2, ref.margin_z1_z2, merr);
                ok = false;
            }
        }
    }
    if (ok) {
        ++g_pass;
        std::printf("PASS [%-36s] H=%.6f (ref=%.6f) margin=%.6f\n", name, got.h_vocab_top32, ref.h_vocab_top32,
                    got.margin_z1_z2);
    } else {
        ++g_fail;
    }
}

void test_vocab_distributions() {
    constexpr int V = 248320;
    std::mt19937 rng(20261210);
    std::normal_distribution<float> norm(0.0f, 1.5f);

    // 1. Sharp peak
    {
        std::vector<float> z(V);
        for (int i = 0; i < V; ++i) z[i] = norm(rng);
        z[42] = 25.0f;
        z[199999] = 5.0f;
        check_case("sharp_peak_V248320", z);
    }

    // 2. Ultra-sharp peak (tests log1pf precision at e^-25 ~ 1.39e-11)
    {
        std::vector<float> z(V, -50.0f);
        z[7] = 40.0f;
        z[248319] = 15.0f;
        check_case("ultra_sharp_log1pf_V248320", z, 1e-12, 1e-4, 1e-6);
    }

    // 3. Flat uniform distributions (0.0, +65504, -65504) + prove Option 2 collapse
    {
        std::vector<float> z0(V, 0.0f);
        check_case("flat_uniform_zero_V248320", z0);
        const OracleResult ref_u = fp64_vocab_oracle(z0);
        // Option 1 gives ln(32) = 3.4657 nats; Option 2 collapses to 0.00160 nats!
        assert(std::fabs(ref_u.h_vocab_top32 - std::log(32.0)) < 1e-9);
        assert(ref_u.h_vocab_trunc_fullz < 0.002);
        std::printf("INFO [uniform_collapse_proof           ] Option1(renorm)=%.6f nats vs Option2(trunc_fullZ)=%.6f nats\n",
                    ref_u.h_vocab_top32, ref_u.h_vocab_trunc_fullz);

        std::vector<float> zp(V, 65504.0f);
        check_case("flat_uniform_+65504_V248320", zp);

        std::vector<float> zn(V, -65504.0f);
        check_case("flat_uniform_-65504_V248320", zn);
    }

    // 4. Exact ties at z1 == z2 (cross-block), 5-way tie, and 100-way tie at rank-32 boundary
    {
        std::vector<float> z(V, -10.0f);
        z[0] = 12.5f;
        z[V - 1] = 12.5f;
        check_case("exact_2way_tie_crossblock", z);

        std::vector<float> z5(V, -10.0f);
        for (int p : {3, 7759, 7760, 123456, 248319}) z5[p] = 7.25f;
        check_case("exact_5way_tie_crossblock", z5);

        std::vector<float> z100(V, -5.0f);
        for (int i = 0; i < 100; ++i) z100[i * 2000 + 17] = 4.0f;
        z100[99999] = 6.0f;
        check_case("boundary_100way_tie_rank2", z100);
    }

    // 5. Extreme FP16/BF16 magnitudes (+-65504) & shift invariance
    {
        std::vector<float> z(V, -65504.0f);
        z[100] = 65504.0f;
        z[200000] = 65503.5f;
        for (int i = 0; i < 30; ++i) z[5000 + i * 311] = 65502.0f - 0.1f * (float) i;
        check_case("extreme_fp16_near_peak", z);

        std::vector<float> z_span(V, -65504.0f);
        z_span[12345] = 65504.0f;
        check_case("extreme_fp16_full_span_131008", z_span);

        // Shift invariance check: shift a realistic distribution by -65500.0f and +65400.0f
        std::vector<float> base(V);
        for (int i = 0; i < V; ++i) base[i] = norm(rng);
        for (int k = 0; k < 20; ++k) base[k * 9973] = 10.0f - 0.25f * (float) k;
        std::vector<float> sh_neg(V), sh_pos(V);
        for (int i = 0; i < V; ++i) {
            sh_neg[i] = base[i] - 65400.0f;
            sh_pos[i] = base[i] + 65400.0f;
        }
        UncertRow r_base{}, r_neg{}, r_pos{};
        sim_vocab_uncertainty_rows(base.data(), 1, V, nullptr, 0, &r_base);
        sim_vocab_uncertainty_rows(sh_neg.data(), 1, V, nullptr, 0, &r_neg);
        sim_vocab_uncertainty_rows(sh_pos.data(), 1, V, nullptr, 0, &r_pos);
        // At +-65400, float32 ULP is 2^-7 = 0.0078125; check against FP64 oracle on the shifted floats themselves!
        check_case("extreme_shifted_neg65400", sh_neg, 5e-5, 1e-4, 1e-4);
        check_case("extreme_shifted_pos65400", sh_pos, 5e-5, 1e-4, 1e-4);
        assert(std::fabs(r_base.h_vocab_top32 - r_neg.h_vocab_top32) < 0.01f);
        assert(std::fabs(r_base.h_vocab_top32 - r_pos.h_vocab_top32) < 0.01f);
        ++g_pass;
        std::printf("PASS [%-36s] base=%.6f neg=%.6f pos=%.6f\n", "shift_invariance_+-65400", r_base.h_vocab_top32,
                    r_neg.h_vocab_top32, r_pos.h_vocab_top32);
    }

    // 6. Adversarial orderings (worst-case bitonic sort trigger on every iteration)
    {
        std::vector<float> asc(V), desc(V);
        for (int i = 0; i < V; ++i) {
            asc[i] = (float) i * 1e-4f;
            desc[i] = (float) (V - 1 - i) * 1e-4f;
        }
        check_case("monotonic_ascending_V248320", asc);
        check_case("monotonic_descending_V248320", desc);

        // Realistic Qwen4 heavy-tailed Zipf-like logits
        std::vector<float> zipf(V);
        for (int i = 0; i < V; ++i) zipf[i] = norm(rng) - 3.0f;
        for (int k = 0; k < 40; ++k) zipf[(k * 6197 + 13) % V] = 14.0f - 1.4f * std::log((float) (k + 1));
        check_case("realistic_zipf_llm_V248320", zipf);
    }

    // 7. Non-finite adversarial inputs (NaN, -Inf masked, all -Inf, +Inf, double +Inf)
    {
        std::vector<float> z_nan(V, 1.0f);
        z_nan[173921] = qnan_f();
        check_case("single_qnan_hidden_V248320", z_nan);

        std::vector<float> z_mask(V, neg_inf_f());
        z_mask[11] = 3.0f; z_mask[9999] = 2.0f; z_mask[88888] = 1.5f; z_mask[150000] = 1.0f; z_mask[248319] = 0.5f;
        check_case("masked_5_finite_rest_-inf", z_mask);

        std::vector<float> z_all_ninf(V, neg_inf_f());
        check_case("all_-inf_V248320", z_all_ninf);

        std::vector<float> z_1pinf(V, 0.0f);
        z_1pinf[50000] = pos_inf_f();
        check_case("single_+inf_V248320", z_1pinf);

        std::vector<float> z_2pinf(V, 0.0f);
        z_2pinf[5] = pos_inf_f();
        z_2pinf[248300] = pos_inf_f();
        check_case("double_+inf_tie_V248320", z_2pinf);
    }

    // 8. Small / edge vocab sizes (V = 1, 2, 16, 31, 32, 33, 4096)
    for (int sv : {1, 2, 16, 31, 32, 33, 4096}) {
        std::vector<float> z(sv);
        for (int i = 0; i < sv; ++i) z[i] = norm(rng);
        char label[64];
        std::snprintf(label, sizeof(label), "small_vocab_V%d", sv);
        check_case(label, z);
    }
}

void test_router_entropy_and_layer_range() {
    // parse_uncert_router_layers tests
    int lo = -1, hi = -1;
    parse_uncert_router_layers(nullptr, 40, lo, hi);
    assert(lo == 30 && hi == 40);
    parse_uncert_router_layers("", 48, lo, hi);
    assert(lo == 36 && hi == 48);
    parse_uncert_router_layers("20-40", 40, lo, hi);
    assert(lo == 20 && hi == 40);
    parse_uncert_router_layers("35-40", 40, lo, hi);
    assert(lo == 35 && hi == 40);
    // Invalid inputs must safely fall back to default [30, 40)
    for (const char* bad : {"bad", "40-30", "30-30", "-1-40", "0-41", "30-", "-40", "30-40x"}) {
        parse_uncert_router_layers(bad, 40, lo, hi);
        assert(lo == 30 && hi == 40);
    }
    ++g_pass;
    std::printf("PASS [%-36s] Qwen4=[30,40) FlashNext=[36,48) + invalid fallback\n", "parse_uncert_router_layers");

    // Multi-layer late MoE router entropy (10 late layers, NE=256 and NE=512, T=7, stale rsum overwrite!)
    std::mt19937 rng(424242);
    std::normal_distribution<float> norm(0.0f, 1.2f);
    for (int NE : {256, 512}) {
        constexpr int T = 7;
        constexpr int L_LATE = 10;
        // Pre-seed rsum with garbage (simulating an aborted previous window!) to prove overwrite=true cleans it.
        std::vector<float> rsum(T, 99999.0f);
        std::vector<double> ref_sum(T, 0.0);

        for (int l = 0; l < L_LATE; ++l) {
            std::vector<float> rlog((size_t) T * (size_t) NE);
            for (int t = 0; t < T; ++t) {
                std::vector<float> row(NE);
                if (t == 0 && l == 0) {
                    std::fill(row.begin(), row.end(), 0.0f);  // uniform router
                } else if (t == 1 && l == 3) {
                    std::fill(row.begin(), row.end(), -65504.0f);
                    row[17] = 65504.0f;  // extreme sharp router
                } else if (t == 2 && l == 5) {
                    std::fill(row.begin(), row.end(), -10.0f);
                    for (int e = 0; e < 8; ++e) row[e * 31] = 5.0f;  // exact 8-way tie
                } else {
                    for (int e = 0; e < NE; ++e) row[e] = norm(rng);
                }
                std::memcpy(rlog.data() + (size_t) t * (size_t) NE, row.data(), (size_t) NE * sizeof(float));
                ref_sum[t] += fp64_router_oracle(row);
            }
            // Also test G=2 split-group accumulation (grp 0 = [0..4), grp 1 = [4..7))!
            const int split = (T + 1) / 2;
            sim_router_entropy_accum(rlog.data(), split, NE, rsum.data(), l == 0);
            sim_router_entropy_accum(rlog.data() + (size_t) split * (size_t) NE, T - split, NE, rsum.data() + split,
                                     l == 0);
        }

        double max_err = 0.0;
        for (int t = 0; t < T; ++t) {
            const double got_mean = (double) (rsum[t] / (float) L_LATE);
            const double ref_mean = ref_sum[t] / (double) L_LATE;
            const double err = std::fabs(got_mean - ref_mean);
            max_err = std::max(max_err, err);
            if (err > 1e-5) {
                std::fprintf(stderr, "FAIL [router_late_NE%d] t=%d got=%.8f ref=%.8f err=%.3e\n", NE, t, got_mean,
                             ref_mean, err);
                ++g_fail;
                return;
            }
        }
        ++g_pass;
        std::printf("PASS [router_late_10L_T7_G2_NE%-9d] max_err=%.3e (overwrite-clean verified)\n", NE, max_err);
    }

    // Router NaN propagation
    {
        std::vector<float> rlog(256, 0.5f);
        rlog[123] = qnan_f();
        float rsum[1] = {0.0f};
        sim_router_entropy_accum(rlog.data(), 1, 256, rsum, true);
        assert(std::isnan(rsum[0]));
        ++g_pass;
        std::printf("PASS [%-36s] NaN propagated cleanly\n", "router_nan_propagation");
    }
}

void test_dflash2_speculative_mapping_T1_to_T7() {
    // Full end-to-end speculative verification simulation for T in 1..7 (--draft dflash2 --spec 6):
    // partial draft acceptance, full acceptance + bonus token, 0 acceptance (all drafts rejected),
    // merged prompt-tail window, and max_new truncation.
    constexpr int V = 248320;
    constexpr int NE = 256;
    constexpr int L_LATE = 10;
    std::mt19937 rng(987654321);
    std::normal_distribution<float> norm(0.0f, 1.3f);

    struct RoundSpec {
        int T;
        int accepted;
        bool merged;
        int rem_cap;
    };
    const std::vector<RoundSpec> rounds = {
        {4, 3, true,  64},  // merged prompt-tail window -> emits ONLY row 3 (1 token)
        {1, 0, false, 63},  // T=1 single-token decode -> emits row 0 (1 token)
        {7, 0, false, 62},  // T=7 all 6 drafts rejected -> emits row 0 ONLY (correction token)
        {7, 3, false, 61},  // T=7 partial acceptance a=3 -> emits rows 0,1,2,3 (3 drafts + 1 correction)
        {7, 6, false, 57},  // T=7 all 6 drafts accepted -> emits rows 0..6 (6 drafts + 1 bonus)
        {5, 4, false, 50},  // T=5 all 4 drafts accepted -> emits rows 0..4 (5 tokens)
        {6, 5, false,  2},  // T=6 truncated by max_new cap=2 -> emits rows 0,1 ONLY (2 tokens)
    };

    std::vector<uint8_t> emitted_bytes;
    std::vector<UncertRow> oracle_stream;

    for (const auto& rd : rounds) {
        std::vector<float> head_logits((size_t) rd.T * (size_t) V);
        std::vector<float> rsum((size_t) rd.T, 0.0f);
        std::vector<double> ref_rsum((size_t) rd.T, 0.0);

        for (int t = 0; t < rd.T; ++t) {
            for (int v = 0; v < V; ++v) head_logits[(size_t) t * (size_t) V + (size_t) v] = norm(rng);
            // Make rejected rows (> accepted) have extreme decoy peaks so any desync would explode!
            const bool rejected = !rd.merged && t > rd.accepted;
            if (rejected) {
                head_logits[(size_t) t * (size_t) V + 0] = 65000.0f;
            } else {
                head_logits[(size_t) t * (size_t) V + (size_t) (t * 100 + 5)] = 12.0f + (float) t;
                head_logits[(size_t) t * (size_t) V + (size_t) (t * 100 + 6)] = 10.5f + 0.5f * (float) t;
            }
        }
        for (int l = 0; l < L_LATE; ++l) {
            std::vector<float> rlog((size_t) rd.T * (size_t) NE);
            for (int t = 0; t < rd.T; ++t) {
                std::vector<float> rrow(NE);
                for (int e = 0; e < NE; ++e) rrow[e] = norm(rng) * (t == rd.accepted ? 2.0f : 1.0f);
                std::memcpy(rlog.data() + (size_t) t * (size_t) NE, rrow.data(), (size_t) NE * sizeof(float));
                ref_rsum[t] += fp64_router_oracle(rrow);
            }
            sim_router_entropy_accum(rlog.data(), rd.T, NE, rsum.data(), l == 0);
        }

        // Batched T-row GPU uncertainty reduction (simulating 12 B/tok pinned output, <= 84 bytes!)
        std::vector<UncertRow> win_out((size_t) rd.T);
        sim_vocab_uncertainty_rows(head_logits.data(), rd.T, V, rsum.data(), L_LATE, win_out.data());
        assert(win_out.size() * sizeof(UncertRow) <= 84u);  // T <= 7 => <= 84 bytes!

        int b = 0, e = 0;
        uncert_accept_slice(rd.T, rd.accepted, rd.merged, rd.rem_cap, b, e);
        for (int i = b; i < e; ++i) {
            // Append raw 12 bytes to binary sink
            const auto* raw = reinterpret_cast<const uint8_t*>(&win_out[(size_t) i]);
            emitted_bytes.insert(emitted_bytes.end(), raw, raw + sizeof(UncertRow));

            // Compare against single-token (T=1) FP64 oracle for row `i`
            std::vector<float> single_row(head_logits.begin() + (size_t) i * (size_t) V,
                                          head_logits.begin() + (size_t) (i + 1) * (size_t) V);
            const OracleResult oref = fp64_vocab_oracle(single_row);
            oracle_stream.push_back(UncertRow{(float) oref.h_vocab_top32, (float) oref.margin_z1_z2,
                                              (float) (ref_rsum[i] / (double) L_LATE)});
        }
    }

    // Expected emitted token count: 1 + 1 + 1 + 4 + 7 + 5 + 2 = 21 tokens => exact 252 bytes!
    assert(oracle_stream.size() == 21u);
    assert(emitted_bytes.size() == 21u * 12u);
    double max_h_err = 0.0, max_m_err = 0.0, max_r_err = 0.0;
    for (size_t k = 0; k < oracle_stream.size(); ++k) {
        UncertRow got{};
        std::memcpy(&got, emitted_bytes.data() + k * 12u, 12u);
        const double he = std::fabs((double) got.h_vocab_top32 - (double) oracle_stream[k].h_vocab_top32);
        const double me = std::fabs((double) got.margin_z1_z2 - (double) oracle_stream[k].margin_z1_z2);
        const double re = std::fabs((double) got.mean_h_router_late - (double) oracle_stream[k].mean_h_router_late);
        max_h_err = std::max(max_h_err, he);
        max_m_err = std::max(max_m_err, me);
        max_r_err = std::max(max_r_err, re);
        assert(he < 2e-5 && me < 1e-5 && re < 1e-5);
        assert(got.margin_z1_z2 < 100.0f);  // proves NO rejected 65000 decoy leaked!
    }
    ++g_pass;
    std::printf("PASS [%-36s] 21 emitted toks (252 B = 12 B/tok) max_err H=%.2e M=%.2e R=%.2e\n",
                "dflash2_T1_to_T7_accept_mapping", max_h_err, max_m_err, max_r_err);
}

void test_ubtree_forked_path_mapping() {
    // strata 0.1.77 UBTree (run_tree / walk_tree_greedy): verify non-linear tree branch
    // maps emitted token k to tree node row `tree_path[k]` (NEVER linear index `k`!).
    constexpr int T = strata::spec::TreePlan::kMaxT;  // 8
    constexpr int V = 2048;
    constexpr int NE = 256;
    constexpr int L_LATE = 10;

    strata::spec::TreePlan plan{};
    plan.T = T;
    // Rooted forked tree:
    //   0 -> {1, 2}
    //   1 -> {3, 4}
    //   2 -> {5, 6}
    //   5 -> {7}
    const int32_t parents[T] = {-1, 0, 0, 1, 1, 2, 2, 5};
    const int32_t toks[T]    = {100, 201, 202, 301, 302, 305, 306, 407};
    for (int u = 0; u < T; ++u) {
        plan.parent[u] = parents[u];
        plan.tok[u] = toks[u];
        plan.depth[u] = (u == 0) ? 0 : (plan.depth[parents[u]] + 1);
    }
    // Target argmax predictions per node:
    //   node 0 predicts 202 (matches child 2!)
    //   node 2 predicts 305 (matches child 5!)
    //   node 5 predicts 407 (matches child 7!)
    //   node 7 predicts 999 (bonus token, no child)
    const int32_t ver_out[T] = {202, 888, 305, 888, 888, 407, 888, 999};
    int32_t tree_path[T] = {};
    int32_t tree_emitted[T] = {};
    const int a = strata::spec::walk_tree_greedy(plan, T, ver_out, tree_path, tree_emitted);
    assert(a == 3);
    assert(tree_path[0] == 0 && tree_path[1] == 2 && tree_path[2] == 5 && tree_path[3] == 7);
    assert(tree_emitted[0] == 202 && tree_emitted[1] == 305 && tree_emitted[2] == 407 && tree_emitted[3] == 999);

    std::mt19937 rng(0x5B78EEu);
    std::normal_distribution<float> norm(0.0f, 1.0f);
    std::vector<float> head_logits((size_t) T * (size_t) V);
    std::vector<float> rsum((size_t) T, 0.0f);
    std::vector<double> ref_rsum((size_t) T, 0.0);

    for (int u = 0; u < T; ++u) {
        for (int v = 0; v < V; ++v) head_logits[(size_t) u * (size_t) V + (size_t) v] = norm(rng);
        const bool on_path = (u == 0 || u == 2 || u == 5 || u == 7);
        if (!on_path) {
            // Put decoy 65000 peak on every off-path sibling (including rows 1 and 3!) so linear indexing explodes!
            head_logits[(size_t) u * (size_t) V + 0] = 65000.0f;
        } else {
            head_logits[(size_t) u * (size_t) V + (size_t) (u * 10 + 1)] = 10.0f + (float) u;
            head_logits[(size_t) u * (size_t) V + (size_t) (u * 10 + 2)] = 8.5f + 0.5f * (float) u;
        }
    }
    for (int l = 0; l < L_LATE; ++l) {
        std::vector<float> rlog((size_t) T * (size_t) NE);
        for (int u = 0; u < T; ++u) {
            std::vector<float> rrow(NE);
            for (int e = 0; e < NE; ++e) rrow[e] = norm(rng) * (float) (1 + (u % 3));
            std::memcpy(rlog.data() + (size_t) u * (size_t) NE, rrow.data(), (size_t) NE * sizeof(float));
            ref_rsum[u] += fp64_router_oracle(rrow);
        }
        sim_router_entropy_accum(rlog.data(), T, NE, rsum.data(), l == 0);
    }

    std::vector<UncertRow> win_out((size_t) T);
    sim_vocab_uncertainty_rows(head_logits.data(), T, V, rsum.data(), L_LATE, win_out.data());
    assert(win_out.size() * sizeof(UncertRow) == 96u);  // T=8 UBTree step = 96 bytes

    double max_h_err = 0.0, max_m_err = 0.0, max_r_err = 0.0;
    for (int i = 0; i <= a; ++i) {
        const int u_row = (int) tree_path[i];
        const UncertRow& got = win_out[(size_t) u_row];
        assert(got.margin_z1_z2 < 100.0f);  // proves sibling decoy rows (1,3,4,6) did NOT leak
        std::vector<float> single_row(head_logits.begin() + (size_t) u_row * (size_t) V,
                                      head_logits.begin() + (size_t) (u_row + 1) * (size_t) V);
        const OracleResult oref = fp64_vocab_oracle(single_row);
        const double he = std::fabs((double) got.h_vocab_top32 - oref.h_vocab_top32);
        const double me = std::fabs((double) got.margin_z1_z2 - oref.margin_z1_z2);
        const double re = std::fabs((double) got.mean_h_router_late - ref_rsum[u_row] / (double) L_LATE);
        max_h_err = std::max(max_h_err, he);
        max_m_err = std::max(max_m_err, me);
        max_r_err = std::max(max_r_err, re);
        assert(he < 2e-5 && me < 1e-5 && re < 1e-5);
    }
    ++g_pass;
    std::printf("PASS [%-36s] path={0,2,5,7} (48 B = 12 B/tok) max_err H=%.2e M=%.2e R=%.2e\n",
                "ubtree_T8_forked_path_mapping", max_h_err, max_m_err, max_r_err);
}

void test_enable_and_bitplane_policy() {
    // Default OFF: all env vars unset or zero/empty
    assert(!uncert_gate_resolve_enabled(-1, nullptr, nullptr));
    assert(!uncert_gate_resolve_enabled(-1, "", ""));
    assert(!uncert_gate_resolve_enabled(-1, "0", nullptr));
    assert(!uncert_gate_resolve_enabled(-1, "0", "/tmp/u.bin"));  // explicit STRATA_UNCERT_GATE=0 wins over file env
    // Env ON: STRATA_UNCERT_GATE=1 or STRATA_UNCERT_FILE non-empty
    assert(uncert_gate_resolve_enabled(-1, "1", nullptr));
    assert(uncert_gate_resolve_enabled(-1, nullptr, "/tmp/u.bin"));
    assert(uncert_gate_resolve_enabled(-1, "", "/tmp/u.bin"));
    // Explicit CLI override wins over env
    assert(!uncert_gate_resolve_enabled(0, "1", "/tmp/u.bin"));
    assert(uncert_gate_resolve_enabled(1, "0", nullptr));
    assert(uncert_gate_resolve_enabled(1, nullptr, nullptr));

    // Bitplane allocation guard (avoids +277.6 MiB unused bitplane_ VRAM on >=28 GiB / STRATA_VHEAD_BITPLANE=1)
    assert(!uncert_should_alloc_bitplane(false, false));
    assert(uncert_should_alloc_bitplane(true, false));   // default-OFF untouched
    assert(!uncert_should_alloc_bitplane(false, true));
    assert(!uncert_should_alloc_bitplane(true, true));   // skips unused bitplane_ when uncert gate ON

    ++g_pass;
    std::printf("PASS [%-36s] default-OFF untouched + bitplane_ alloc skipped when ON\n",
                "enable_and_bitplane_policy");
}

}  // namespace

int main() {
    static_assert(sizeof(UncertRow) == 12, "UncertRow must be 12 bytes");
    static_assert(7 * sizeof(UncertRow) == 84, "T=7 dflash2 step must be 84 bytes");

    test_vocab_distributions();
    test_router_entropy_and_layer_range();
    test_dflash2_speculative_mapping_T1_to_T7();
    test_ubtree_forked_path_mapping();
    test_enable_and_bitplane_policy();

    std::printf("\nSUMMARY: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
