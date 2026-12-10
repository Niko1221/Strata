// The batched routed-expert path (latent_moe_experts_mmq on Strata's own prompt GEMM), three ways:
//  1. slot-addressed (scattered) expert planes give the bit-identical latent of the contiguous layout;
//  2. the latent matches a float64 oracle of the whole pipeline (rule-D activation rounding of the routed input, gate and
//     up products, clamped SwiGLU, rule-D rounding of the SwiGLU rows, down product, rank-ordered weighted sum) within
//     1e-5 x (sum of the absolute terms), for the type mixes of the real model files: Q4_K gate/up with a Q6_K or a Q4_K
//     down, and Q8_0 everywhere;
//  3. the output is finite and not trivially zero.
// The rounding of the SwiGLU rows is a step function of a float32 pipeline the oracle only knows to ~1e-6; a value within
// 3e-4 of a rounding boundary could round either way on the device and move the result by one quantum, so the test
// draws data (fixed seed list) until no element of the oracle's SwiGLU rows is that close to a boundary.
#include "strata/hy4flash_gguf/attention.hpp"
#include "strata/hy4flash_gguf/prefill_moe.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#if defined(__HIP_PLATFORM_AMD__) || defined(STRATA_USE_HIP)
#include <hip/hip_runtime.h>
#else
#include <cuda_runtime.h>
#endif

#include "pgemm_ref.hpp"

namespace {

int g_fail = 0;

void check(bool ok, const std::string& what) {
    std::printf("  %-100s %s\n", what.c_str(), ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

bool dev_ok() {
    int n = 0;
    return cudaGetDeviceCount(&n) == cudaSuccess && n > 0;
}

const char* tname(int t) { return t == 8 ? "Q8_0" : (t == 12 ? "Q4_K" : "Q6_K"); }

struct Problem {
    int expert_dim, expert_ff, n_expert, k, n_tok;
    int gt, ut, dt;
    std::vector<std::vector<uint8_t>> gate, up, down;
    std::vector<int32_t> ids;
    std::vector<float> rw, routed_in;
    // oracle
    std::vector<double> latent, mag;
    int ambiguous = 0;
};

constexpr float kClamp = 10.0f;

/// Build the weights and routing for `seed` and run the float64 oracle; counts the SwiGLU elements near a rounding boundary.
void build(Problem& p, uint64_t seed) {
    using namespace strata::hy4_flash;
    pgref::Rng r(seed);
    p.gate.assign(p.n_expert, {});
    p.up.assign(p.n_expert, {});
    p.down.assign(p.n_expert, {});
    for (int e = 0; e < p.n_expert; ++e) {
        p.gate[e] = pgref::random_matrix(r, p.gt, p.expert_ff, p.expert_dim, 0);
        p.up[e] = pgref::random_matrix(r, p.ut, p.expert_ff, p.expert_dim, 0);
        p.down[e] = pgref::random_matrix(r, p.dt, p.expert_dim, p.expert_ff, 0);
    }
    // duplicate picks within a token, a hot expert, an unused expert
    p.ids.resize(static_cast<size_t>(p.n_tok) * p.k);
    p.rw.resize(p.ids.size());
    for (int t = 0; t < p.n_tok; ++t)
        for (int j = 0; j < p.k; ++j) {
            int e;
            if (j == 0) e = 3;
            else if (t % 4 == 0 && j == 1) e = 3;
            else e = static_cast<int>(r.u() % static_cast<unsigned>(p.n_expert - 1));
            p.ids[static_cast<size_t>(t) * p.k + j] = e;
            p.rw[static_cast<size_t>(t) * p.k + j] = 0.1f + 0.01f * static_cast<float>((t + j) % 17);
        }
    p.routed_in.resize(static_cast<size_t>(p.expert_dim) * p.n_tok);
    for (float& v : p.routed_in) v = static_cast<float>(r.uni() * 2.0 - 1.0);

    // ---- oracle
    p.latent.assign(static_cast<size_t>(p.n_tok) * p.expert_dim, 0.0);
    p.mag.assign(p.latent.size(), 0.0);
    p.ambiguous = 0;
    const auto xa = pgref::quantize_rows(p.routed_in.data(), nullptr, p.expert_dim, p.expert_dim, p.n_tok);
    const int nbx = p.expert_dim / 32, nbh = p.expert_ff / 32;
    for (int t = 0; t < p.n_tok; ++t)
        for (int j = 0; j < p.k; ++j) {
            const int e = p.ids[static_cast<size_t>(t) * p.k + j];
            std::vector<float> h(static_cast<size_t>(p.expert_ff));
            for (int i = 0; i < p.expert_ff; ++i) {
                const double g = pgref::oracle_dot(p.gt, p.gate[e].data() + static_cast<size_t>(i) * pgref::row_bytes(p.gt, p.expert_dim),
                                                  p.expert_dim, &xa[static_cast<size_t>(t) * nbx]).val;
                const double u = pgref::oracle_dot(p.ut, p.up[e].data() + static_cast<size_t>(i) * pgref::row_bytes(p.ut, p.expert_dim),
                                                  p.expert_dim, &xa[static_cast<size_t>(t) * nbx]).val;
                const double gc = std::min(g, static_cast<double>(kClamp));
                const double uc = std::max(-static_cast<double>(kClamp), std::min(static_cast<double>(kClamp), u));
                h[static_cast<size_t>(i)] = static_cast<float>(gc / (1.0 + std::exp(-gc)) * uc);
            }
            // boundary proximity of the rounding of x * 127 / amax (per 32-block)
            for (int b = 0; b < nbh; ++b) {
                double amax = 0;
                for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(static_cast<double>(h[static_cast<size_t>(b * 32 + i)])));
                if (amax == 0) continue;
                for (int i = 0; i < 32; ++i) {
                    const double v = std::fabs(static_cast<double>(h[static_cast<size_t>(b * 32 + i)])) * 127.0 / amax;
                    const double fr = v - std::floor(v);
                    if (std::fabs(fr - 0.5) < 3e-4) ++p.ambiguous;
                }
            }
            const auto ha = pgref::quantize_rows(h.data(), nullptr, p.expert_ff, p.expert_ff, 1);
            for (int c = 0; c < p.expert_dim; ++c) {
                const pgref::Dot o = pgref::oracle_dot(p.dt, p.down[e].data() + static_cast<size_t>(c) * pgref::row_bytes(p.dt, p.expert_ff),
                                                      p.expert_ff, ha.data());
                const double w = p.rw[static_cast<size_t>(t) * p.k + j];
                p.latent[static_cast<size_t>(t) * p.expert_dim + c] += w * o.val;
                p.mag[static_cast<size_t>(t) * p.expert_dim + c] += std::fabs(w) * o.mag;
            }
        }
}

void run_combo(int gt, int ut, int dt) {
    using namespace strata::hy4_flash;
    std::printf("gate %s, up %s, down %s\n", tname(gt), tname(ut), tname(dt));
    Problem p{};
    p.expert_dim = 256;
    p.expert_ff = 256;
    p.n_expert = 8;
    p.k = 2;
    p.n_tok = 9;
    p.gt = gt;
    p.ut = ut;
    p.dt = dt;
    const int n_slot = p.n_expert + 5;
    if (!moe_mmq_usable(gt, ut, dt, p.expert_dim, p.expert_ff, p.n_tok)) {
        std::printf("  this build declines the batched MoE here (no prompt GEMM for this device): skipping\n");
        return;
    }
    uint64_t seed = 1;
    int best_amb = 1 << 30;
    uint64_t best_seed = 1;
    for (; seed <= 4000; ++seed) {
        build(p, seed * 7919u);
        if (p.ambiguous < best_amb) {
            best_amb = p.ambiguous;
            best_seed = seed;
        }
        if (p.ambiguous == 0) break;
    }
    if (p.ambiguous != 0) {
        build(p, best_seed * 7919u);
        std::printf("  no seed free of rounding-boundary elements in 4000 tries; using the best (%d near a boundary)\n", p.ambiguous);
    } else {
        std::printf("  data seed %llu: no SwiGLU element within 3e-4 of an activation rounding boundary\n", static_cast<unsigned long long>(seed));
    }

    const size_t gu_stride = p.gate[0].size(), d_stride = p.down[0].size();
    std::vector<int32_t> perm(static_cast<size_t>(p.n_expert));
    {
        std::vector<int32_t> free_slots(static_cast<size_t>(n_slot));
        for (int s = 0; s < n_slot; ++s) free_slots[static_cast<size_t>(s)] = s;
        std::mt19937 rng(20261109u);
        std::shuffle(free_slots.begin(), free_slots.end(), rng);
        for (int e = 0; e < p.n_expert; ++e) perm[static_cast<size_t>(e)] = free_slots[static_cast<size_t>(e)];
    }
    auto fill_plane = [&](std::vector<uint8_t>& host, const std::vector<std::vector<uint8_t>>& src, size_t stride, int slots, const int32_t* at) {
        host.assign(static_cast<size_t>(slots) * stride, 0);
        for (int e = 0; e < p.n_expert; ++e) {
            const size_t s = at != nullptr ? static_cast<size_t>(at[e]) : static_cast<size_t>(e);
            std::memcpy(host.data() + s * stride, src[static_cast<size_t>(e)].data(), stride);
        }
    };
    std::vector<uint8_t> a_g, a_u, a_d, b_g, b_u, b_d;
    fill_plane(a_g, p.gate, gu_stride, p.n_expert, nullptr);
    fill_plane(a_u, p.up, gu_stride, p.n_expert, nullptr);
    fill_plane(a_d, p.down, d_stride, p.n_expert, nullptr);
    fill_plane(b_g, p.gate, gu_stride, n_slot, perm.data());
    fill_plane(b_u, p.up, gu_stride, n_slot, perm.data());
    fill_plane(b_d, p.down, d_stride, n_slot, perm.data());

    auto up_dev = [](const void* src, size_t n) {
        void* q = nullptr;
        if (cudaMalloc(&q, n) != cudaSuccess) return static_cast<void*>(nullptr);
        if (cudaMemcpy(q, src, n, cudaMemcpyHostToDevice) != cudaSuccess) {
            cudaFree(q);
            return static_cast<void*>(nullptr);
        }
        return q;
    };
    void* d_ag = up_dev(a_g.data(), a_g.size());
    void* d_au = up_dev(a_u.data(), a_u.size());
    void* d_ad = up_dev(a_d.data(), a_d.size());
    void* d_bg = up_dev(b_g.data(), b_g.size());
    void* d_bu = up_dev(b_u.data(), b_u.size());
    void* d_bd = up_dev(b_d.data(), b_d.size());
    void* d_in = up_dev(p.routed_in.data(), p.routed_in.size() * 4);
    void* d_ids = up_dev(p.ids.data(), p.ids.size() * 4);
    void* d_rw = up_dev(p.rw.data(), p.rw.size() * 4);
    void* d_slot = up_dev(perm.data(), perm.size() * 4);
    float* d_out_a = nullptr;
    float* d_out_b = nullptr;
    void* d_scratch = nullptr;
    const size_t scratch_a = latent_moe_mmq_scratch_bytes(p.expert_dim, p.expert_ff, p.n_expert, p.k, p.n_tok);
    const size_t scratch_b = latent_moe_mmq_scratch_bytes(p.expert_dim, p.expert_ff, n_slot, p.k, p.n_tok);
    const size_t scratch = std::max(scratch_a, scratch_b);
    const size_t out_n = static_cast<size_t>(p.expert_dim) * p.n_tok;
    bool alloc_ok = d_ag && d_au && d_ad && d_bg && d_bu && d_bd && d_in && d_ids && d_rw && d_slot && scratch != 0 &&
                    cudaMalloc(reinterpret_cast<void**>(&d_out_a), out_n * 4) == cudaSuccess &&
                    cudaMalloc(reinterpret_cast<void**>(&d_out_b), out_n * 4) == cudaSuccess &&
                    cudaMalloc(&d_scratch, scratch) == cudaSuccess;
    if (!alloc_ok) {
        std::printf("  cannot allocate, skipping\n");
        return;
    }
    cudaStream_t st{};
    cudaStreamCreate(&st);

    ExpertGroup ga{};
    ga.gate = d_ag; ga.gate_stride = gu_stride;
    ga.up = d_au;   ga.up_stride = gu_stride;
    ga.down = d_ad; ga.down_stride = d_stride;
    ExpertGroup gb{};
    gb.gate = d_bg; gb.gate_stride = gu_stride;
    gb.up = d_bu;   gb.up_stride = gu_stride;
    gb.down = d_bd; gb.down_stride = d_stride;

    const bool ok_a = latent_moe_experts_mmq(static_cast<const float*>(d_in), ga, 0, gt, ut, dt, p.expert_dim, p.expert_ff, p.n_expert, p.k,
                                             p.n_tok, static_cast<const int32_t*>(d_ids), static_cast<const float*>(d_rw), kClamp, d_out_a,
                                             d_scratch, scratch, st);
    const bool ok_b = latent_moe_experts_mmq(static_cast<const float*>(d_in), gb, 0, gt, ut, dt, p.expert_dim, p.expert_ff, p.n_expert, p.k,
                                             p.n_tok, static_cast<const int32_t*>(d_ids), static_cast<const float*>(d_rw), kClamp, d_out_b,
                                             d_scratch, scratch, st, static_cast<const int32_t*>(d_slot), n_slot);
    cudaStreamSynchronize(st);
    check(ok_a, "the equidistant layout runs");
    check(ok_b, "the scattered layout with slot_of runs");

    if (ok_a && ok_b) {
        std::vector<float> ha(out_n), hb(out_n);
        cudaMemcpy(ha.data(), d_out_a, out_n * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(hb.data(), d_out_b, out_n * 4, cudaMemcpyDeviceToHost);
        size_t diff = 0;
        bool finite = true;
        double mag = 0.0;
        for (size_t i = 0; i < out_n; ++i) {
            if (!std::isfinite(ha[i]) || !std::isfinite(hb[i])) finite = false;
            if (std::memcmp(&ha[i], &hb[i], 4) != 0) ++diff;
            mag += std::fabs(static_cast<double>(ha[i]));
        }
        check(finite, "both outputs are finite");
        check(diff == 0, "scattered == equidistant, bit for bit (" + std::to_string(diff) + " of " + std::to_string(out_n) + " differ)");
        check(mag > 0.0, "the output is not all zero");
        double worst = 0;
        size_t over = 0;
        for (size_t i = 0; i < out_n; ++i) {
            const double err = std::fabs(static_cast<double>(ha[i]) - p.latent[i]);
            const double rel = err / (p.mag[i] + 1e-30);
            worst = std::max(worst, rel);
            if (err > 1e-5 * (p.mag[i] + 1e-30)) ++over;
        }
        char buf[200];
        std::snprintf(buf, sizeof buf, "latent vs float64 oracle: worst |diff| / sum|terms| = %.2e (bound 1e-5), %zu of %zu over", worst, over, out_n);
        check(over == 0, buf);
    }
    for (void* q : {d_ag, d_au, d_ad, d_bg, d_bu, d_bd, d_in, d_ids, d_rw, d_slot, d_scratch}) cudaFree(q);
    cudaFree(d_out_a);
    cudaFree(d_out_b);
    cudaStreamDestroy(st);
}

}  // namespace

int main() {
    if (!dev_ok()) {
        std::printf("prefill_slot_parity: no CUDA device, skipping\n");
        return 0;
    }
    run_combo(12, 12, 14);
    run_combo(12, 12, 12);
    run_combo(8, 8, 8);
    std::printf("%s\n", g_fail ? "FAILED" : "all ok");
    return g_fail ? 1 : 0;
}
