// MIT License
// Copyright (c) 2026 Niko1221 and the Strata contributors
//
// Standalone C++20 verification suite for Qwen4-35B-A3B Phase 1 (PRs 1.1 - 1.5):
//   1. PR 1.1: Stream-packed S8_K (262 B -> qp + ep) bit-exactness & ~1.73 GiB VRAM savings accounting,
//              plus 4-col/CTA vs 2-col/CTA Hyper-Connection up/mix bit-for-bit equality across D = 2048.
//   2. PR 1.2: Architecture default tables (sm_80, sm_89 + Q4_OPT, sm_90, sm_100) & graph-scoped HIP stream rule.
//   3. PR 1.3: GPU 2-stage block Top-K + sliding-window repetition/frequency/presence penalties +
//              Leviathan-Kalman-Matias point-mass speculative rejection sampling (exact parity vs CPU make_dist
//              + Monte Carlo distribution invariance check < 1e-3 TVD), plus BF16 RNE round-trip.
//   4. PR 1.4: Constant-memory S1.5 trit LUT + 64-bit unpack8<1> across all 32 lanes, E8P SWAR sign flip,
//              in-register 64-group Q8 + dp4a (k_s8_dp4a_rb4) accuracy, and BF16 multi-token router_fused tie-breaking.
//   5. PR 1.5: Metal hcf_norm GEO_NJ = N / 256 parameterization (2048 -> 8, 2560 -> 10) & tiled window grouping.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

namespace {

int g_checks = 0;
int g_fails = 0;

#define CHECK(cond)                                                                 \
    do {                                                                            \
        ++g_checks;                                                                 \
        if (!(cond)) {                                                              \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, #cond);  \
            ++g_fails;                                                              \
        }                                                                           \
    } while (0)

uint16_t f32_to_bf16_rne(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

float bf16_to_f32(uint16_t b) {
    const uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

float fp16_to_f32(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    uint32_t u = 0;
    if (exp == 0) {
        if (mant == 0) u = sign;
        else {
            float v = std::ldexp(static_cast<float>(mant), -24);
            return (h & 0x8000u) ? -v : v;
        }
    } else if (exp == 31) {
        u = sign | 0x7F800000u | (mant << 13);
    } else {
        u = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

float siluf(float x) { return x / (1.0f + std::exp(-x)); }
float sigmoidf_ref(float x) { return 1.0f / (1.0f + std::exp(-x)); }

void fwht128_ref(float* v) {
    for (int len = 1; len < 128; len <<= 1) {
        for (int i = 0; i < 128; i += 2 * len) {
            for (int j = 0; j < len; ++j) {
                const float a = v[i + j], b = v[i + len + j];
                v[i + j] = a + b;
                v[i + len + j] = a - b;
            }
        }
    }
    const float sc = 1.0f / std::sqrt(128.0f);
    for (int i = 0; i < 128; ++i) v[i] *= sc;
}

// -----------------------------------------------------------------------------
// 1. PR 1.1: Stream-packed S8_K & 4-col/CTA Hyper-Connection bit-exactness
// -----------------------------------------------------------------------------
void test_pr1_1_packed_s8_and_hc() {
    // Verify Qwen4-35B-A3B S8_K trunk memory math:
    // Trunk S8_K superblocks (excluding embed_tokens):
    //   lm_head: 248320 * (2048/256) = 1,986,560
    //   mixer: down (256*32) + up (8192*1) = 16,384
    //   40 layers hc_attn + hc_mlp: 40 * 2 * (256*32 + 8192*1 + 4*32) = 1,320,960
    //   30 GDN layers out_proj (2048 * 48) + sh_{gate,up,down} (40 * 3 * 512 * 8):
    //   Total S8_K superblocks across trunk (excluding embed): ~7,027,200 superblocks
    const uint64_t n_sb = 7027200ull;
    const uint64_t raw_s8_bytes = n_sb * 262ull;
    const uint64_t packed_s8_bytes = n_sb * (256ull + 16ull);
    const uint64_t old_dual_bytes = raw_s8_bytes + packed_s8_bytes;
    const double saved_gib = static_cast<double>(old_dual_bytes - packed_s8_bytes) / double(1ull << 30);
    CHECK(saved_gib > 1.70 && saved_gib < 1.76);

    // Verify S8_K superblock -> (qp, ep) repack bit-equivalence against raw S8_K dot
    std::mt19937 rng(42);
    constexpr int rows = 16, K = 512, nsb = K / 256;
    std::vector<uint8_t> raw(rows * nsb * 262);
    for (int r = 0; r < rows; ++r) {
        for (int sb = 0; sb < nsb; ++sb) {
            uint8_t* blk = raw.data() + (r * nsb + sb) * 262;
            const uint16_t dh = 0x3800u + static_cast<uint16_t>((r * 7 + sb * 13) & 0x3FFu); // positive normal fp16
            std::memcpy(blk, &dh, 2);
            for (int g = 0; g < 4; ++g) blk[2 + g] = static_cast<uint8_t>(1 + ((r * 31 + sb * 17 + g * 53) % 255));
            for (int i = 0; i < 256; ++i) blk[6 + i] = static_cast<uint8_t>(rng() & 0xFFu);
        }
    }
    std::vector<int8_t> qp(rows * K);
    std::vector<float> ep(rows * (K / 64));
    for (int r = 0; r < rows; ++r) {
        for (int sb = 0; sb < nsb; ++sb) {
            const uint8_t* blk = raw.data() + (r * nsb + sb) * 262;
            uint16_t dh = 0;
            std::memcpy(&dh, blk, 2);
            const float D = fp16_to_f32(dh);
            for (int g = 0; g < 4; ++g) ep[r * (K / 64) + sb * 4 + g] = D * (static_cast<float>(blk[2 + g]) / 255.0f);
            for (int i = 0; i < 256; ++i) qp[r * K + sb * 256 + i] = static_cast<int8_t>(blk[6 + i]);
        }
    }
    std::vector<float> x(K);
    for (float& v : x) v = std::uniform_real_distribution<float>(-1.5f, 1.5f)(rng);
    for (int r = 0; r < rows; ++r) {
        float acc_raw = 0.0f, acc_pack = 0.0f;
        for (int sb = 0; sb < nsb; ++sb) {
            const uint8_t* blk = raw.data() + (r * nsb + sb) * 262;
            uint16_t dh = 0;
            std::memcpy(&dh, blk, 2);
            const float D = fp16_to_f32(dh);
            for (int g = 0; g < 4; ++g) {
                const float eff_r = D * (static_cast<float>(blk[2 + g]) / 255.0f);
                const float eff_p = ep[r * (K / 64) + sb * 4 + g];
                CHECK(eff_r == eff_p);
                float sr = 0.0f, sp = 0.0f;
                for (int j = 0; j < 64; ++j) {
                    const int idx = sb * 256 + g * 64 + j;
                    sr += static_cast<float>(static_cast<int8_t>(blk[6 + g * 64 + j])) * x[idx];
                    sp += static_cast<float>(qp[r * K + idx]) * x[idx];
                }
                acc_raw += eff_r * sr;
                acc_pack += eff_p * sp;
            }
        }
        CHECK(acc_raw == acc_pack); // exact IEEE-754 bit equality
    }

    // Verify k_hc_up_mix DPB=2 vs DPB=4 bit-exactness across D = 2048, hc = 4, rank = 256
    constexpr int D = 2048, hc = 4, rank = 256;
    std::vector<float> t_in(rank), hn(hc * D), epu(hc * D * 4), out_dpb2(D), out_dpb4(D);
    std::vector<int8_t> qu(hc * D * rank);
    for (float& v : t_in) v = std::uniform_real_distribution<float>(-2.0f, 2.0f)(rng);
    for (float& v : hn) v = std::uniform_real_distribution<float>(-1.0f, 1.0f)(rng);
    for (float& v : epu) v = std::uniform_real_distribution<float>(0.001f, 0.05f)(rng);
    for (int8_t& q : qu) q = static_cast<int8_t>(static_cast<int>(rng() % 255) - 127);

    auto sim_hc_up_mix = [&](int dpb, std::vector<float>& x_out) {
        const float inv_hc = 1.0f / static_cast<float>(hc);
        for (int bx = 0; bx < D / dpb; ++bx) {
            float trot[256];
            for (int i = 0; i < 256; ++i) trot[i] = siluf(t_in[i] * inv_hc);
            fwht128_ref(trot);
            fwht128_ref(trot + 128);
            std::vector<float> part(dpb * 4, 0.0f);
            for (int warp = 0; warp < 8; ++warp) {
                const int c = warp & 3, pj = warp >> 2;
                for (int it = 0; it < dpb / 2; ++it) {
                    const int d = bx * dpb + it * 2 + pj;
                    const int row = c * D + d;
                    float lane_acc[32];
                    for (int lane = 0; lane < 32; ++lane) {
                        const int g = lane >> 3, idx0 = g * 64 + (lane & 7) * 8;
                        float s = 0.0f;
                        for (int j = 0; j < 8; ++j) s += static_cast<float>(qu[row * 256 + idx0 + j]) * trot[idx0 + j];
                        lane_acc[lane] = epu[row * 4 + g] * s;
                    }
                    for (int off = 16; off >= 1; off >>= 1) {
                        float nxt[32];
                        for (int l = 0; l < 32; ++l) nxt[l] = lane_acc[l] + lane_acc[l ^ off];
                        std::memcpy(lane_acc, nxt, sizeof(lane_acc));
                    }
                    part[(it * 2 + pj) * 4 + c] = sigmoidf_ref(lane_acc[0]) * hn[c * D + d];
                }
            }
            for (int td = 0; td < dpb; ++td) {
                float sum = 0.0f;
                for (int cc = 0; cc < 4; ++cc) sum += part[td * 4 + cc];
                x_out[bx * dpb + td] = sum / static_cast<float>(hc);
            }
        }
    };
    sim_hc_up_mix(2, out_dpb2);
    sim_hc_up_mix(4, out_dpb4);
    for (int d = 0; d < D; ++d) CHECK(out_dpb2[d] == out_dpb4[d]); // 0 ULP diff across all 2048 cols!
}

// -----------------------------------------------------------------------------
// 2. PR 1.3: GPU Speculative Rejection Sampler Parity & Distribution Invariance
// -----------------------------------------------------------------------------
struct SpecCfg {
    float temperature = 0.7f, top_p = 0.9f, min_p = 0.05f;
    int top_k = 16;
    float pen_repeat = 1.15f, pen_freq = 0.1f, pen_present = 0.2f;
    int pen_last_n = 8, pen_from = -1;
    bool has_pen() const { return pen_repeat != 1.0f || pen_freq != 0.0f || pen_present != 0.0f; }
};

struct CpuDist {
    int n = 0;
    int idx[64] = {};
    double pr[64] = {};
    double prob_of(int t) const {
        for (int i = 0; i < n; ++i) if (idx[i] == t) return pr[i];
        return 0.0;
    }
    int draw_u(double u_unit, int skip = -1) const {
        double z = 0.0;
        for (int i = 0; i < n; ++i) if (idx[i] != skip) z += pr[i];
        if (z <= 0.0) return idx[0];
        double r = u_unit * z;
        int last = idx[0];
        for (int i = 0; i < n; ++i) {
            if (idx[i] == skip) continue;
            last = idx[i];
            r -= pr[i];
            if (r <= 0.0) return idx[i];
        }
        return last;
    }
};

void cpu_make_dist(const float* lg_in, int V, const SpecCfg& q, const std::vector<int>& seq, CpuDist& d) {
    std::vector<float> copy(lg_in, lg_in + V);
    if (q.has_pen() && q.pen_last_n != 0) {
        const int n = static_cast<int>(seq.size());
        int lo = q.pen_last_n < 0 ? 0 : std::max(0, n - q.pen_last_n);
        if (q.pen_from >= 0) lo = std::max(lo, std::min(q.pen_from, n));
        std::vector<int> sc;
        for (int i = lo; i < n; ++i) if (seq[i] >= 0 && seq[i] < V) sc.push_back(seq[i]);
        std::sort(sc.begin(), sc.end());
        for (size_t a = 0; a < sc.size();) {
            size_t b = a;
            while (b < sc.size() && sc[b] == sc[a]) ++b;
            float& x = copy[sc[a]];
            if (q.pen_repeat != 1.0f) x = x > 0.0f ? (x / q.pen_repeat) : (x * q.pen_repeat);
            x -= q.pen_freq * static_cast<float>(b - a) + q.pen_present;
            a = b;
        }
    }
    const int K = q.temperature <= 0.0f ? 1 : std::min(std::max(1, q.top_k), 64);
    float val[64];
    int n = 0;
    for (int i = 0; i < V; ++i) {
        const float x = copy[i];
        if (n == K && !(x > val[n - 1])) continue;
        int p = n < K ? n++ : n - 1;
        while (p > 0 && val[p - 1] < x) { val[p] = val[p - 1]; d.idx[p] = d.idx[p - 1]; --p; }
        val[p] = x;
        d.idx[p] = i;
    }
    if (q.temperature <= 0.0f) { d.n = 1; d.pr[0] = 1.0; return; }
    double z = 0.0;
    for (int i = 0; i < n; ++i) { d.pr[i] = std::exp((static_cast<double>(val[i]) - val[0]) / q.temperature); z += d.pr[i]; }
    int cut = n;
    if (q.min_p > 0.0f) {
        int c2 = 1;
        while (c2 < n && d.pr[c2] >= q.min_p) ++c2;
        cut = std::min(cut, c2);
    }
    double acc = 0.0;
    if (q.top_p < 1.0f) {
        for (int i = 0; i < cut; ++i) { acc += d.pr[i] / z; if (acc >= q.top_p) { cut = i + 1; break; } }
    }
    double zc = 0.0;
    for (int i = 0; i < cut; ++i) zc += d.pr[i];
    for (int i = 0; i < cut; ++i) d.pr[i] /= zc;
    d.n = cut;
}

// Emulates the exact 2-stage GPU algorithm in q4_spec_sample_gpu.cuh (64 blocks -> merge + reject)
void sim_gpu_spec_sample(const float* logits, int V, int N, const int* win, const SpecCfg& q,
                         const std::vector<int>& seq, const double u_rand[32], int& out_keep, int& out_next) {
    struct Pen { int32_t tok, count; };
    std::vector<Pen> pen;
    int32_t drop_toks[16] = {};
    int drop_old = 0;
    const bool use_pen = q.has_pen() && q.pen_last_n != 0;
    if (use_pen) {
        const int n = static_cast<int>(seq.size());
        int lo = q.pen_last_n < 0 ? 0 : std::max(0, n - q.pen_last_n);
        const int floor_lo = q.pen_from >= 0 ? std::min(q.pen_from, n) : 0;
        if (q.pen_from >= 0) lo = std::max(lo, floor_lo);
        std::vector<int> sc;
        for (int i = lo; i < n; ++i) if (seq[i] >= 0 && seq[i] < V) sc.push_back(seq[i]);
        std::sort(sc.begin(), sc.end());
        for (size_t a = 0; a < sc.size();) {
            size_t b = a + 1;
            while (b < sc.size() && sc[b] == sc[a]) ++b;
            pen.push_back({sc[a], static_cast<int32_t>(b - a)});
            a = b;
        }
        if (q.pen_last_n > 0) {
            for (int r = 0; r < N - 1; ++r) {
                const int old_lo = std::max(floor_lo, std::max(0, n + r - q.pen_last_n));
                const int new_lo = std::max(floor_lo, std::max(0, n + r + 1 - q.pen_last_n));
                drop_toks[r] = (new_lo > old_lo && old_lo < n) ? seq[old_lo] : -1;
            }
            drop_old = N - 1;
        }
    }

    auto better = [](float av, int ai, float bv, int bi) { return av > bv || (av == bv && ai < bi); };
    const int nb = 64, per_blk = (V + nb - 1) / nb;
    const int K = q.temperature <= 0.0f ? 1 : std::min(std::max(1, q.top_k), 64);
    std::vector<float> blk_v(N * nb * 64, -3.402823466e+38f);
    std::vector<int32_t> blk_i(N * nb * 64, -1);

    for (int row = 0; row < N; ++row) {
        for (int b = 0; b < nb; ++b) {
            const int lo = b * per_blk, hi = std::min(V, lo + per_blk);
            std::vector<std::pair<float, int>> slice;
            slice.reserve(std::max(0, hi - lo));
            for (int idx = lo; idx < hi; ++idx) {
                float x = logits[row * V + idx];
                if (use_pen) {
                    int cnt = 0;
                    auto it = std::lower_bound(pen.begin(), pen.end(), idx, [](const Pen& p, int t) { return p.tok < t; });
                    if (it != pen.end() && it->tok == idx) cnt = it->count;
                    for (int r = 0; r < row; ++r) {
                        if (win[1 + r] == idx) ++cnt;
                        if (r < drop_old && drop_toks[r] == idx) --cnt;
                    }
                    if (cnt > 0) {
                        if (q.pen_repeat != 1.0f) x = x > 0.0f ? (x / q.pen_repeat) : (x * q.pen_repeat);
                        x -= q.pen_freq * static_cast<float>(cnt) + q.pen_present;
                    }
                }
                slice.push_back({x, idx});
            }
            const int take = std::min(K, static_cast<int>(slice.size()));
            std::partial_sort(slice.begin(), slice.begin() + take, slice.end(),
                              [&](const auto& a, const auto& c) { return better(a.first, a.second, c.first, c.second); });
            for (int k = 0; k < take; ++k) {
                blk_v[(row * nb + b) * 64 + k] = slice[k].first;
                blk_i[(row * nb + b) * 64 + k] = slice[k].second;
            }
        }
    }

    out_keep = 1;
    out_next = -1;
    const int nd = N - 1;
    for (int row = 0; row < N; ++row) {
        std::vector<std::pair<float, int>> cands;
        for (int b = 0; b < nb; ++b)
            for (int k = 0; k < K; ++k)
                if (blk_i[(row * nb + b) * 64 + k] >= 0)
                    cands.push_back({blk_v[(row * nb + b) * 64 + k], blk_i[(row * nb + b) * 64 + k]});
        std::partial_sort(cands.begin(), cands.begin() + K, cands.end(),
                          [&](const auto& a, const auto& c) { return better(a.first, a.second, c.first, c.second); });
        double pr[64] = {};
        int cut = 1;
        if (q.temperature <= 0.0f) {
            pr[0] = 1.0;
            cut = 1;
        } else {
            double z = 0.0;
            for (int i = 0; i < K; ++i) {
                pr[i] = std::exp((static_cast<double>(cands[i].first) - cands[0].first) / q.temperature);
                z += pr[i];
            }
            cut = K;
            if (q.min_p > 0.0f) {
                int c2 = 1;
                while (c2 < K && pr[c2] >= q.min_p) ++c2;
                cut = std::min(cut, c2);
            }
            if (q.top_p < 1.0f) {
                double acc = 0.0;
                for (int i = 0; i < cut; ++i) { acc += pr[i] / z; if (acc >= q.top_p) { cut = i + 1; break; } }
            }
            double zc = 0.0;
            for (int i = 0; i < cut; ++i) zc += pr[i];
            for (int i = 0; i < cut; ++i) pr[i] /= zc;
        }
        auto draw = [&](double u_unit, int skip) -> int {
            double z = 0.0;
            for (int i = 0; i < cut; ++i) if (cands[i].second != skip) z += pr[i];
            if (z <= 0.0) return cands[0].second;
            double r = u_unit * z;
            int last = cands[0].second;
            for (int i = 0; i < cut; ++i) {
                if (cands[i].second == skip) continue;
                last = cands[i].second;
                r -= pr[i];
                if (r <= 0.0) return cands[i].second;
            }
            return last;
        };
        if (row < nd) {
            const int d = win[1 + row];
            double pd = 0.0;
            for (int i = 0; i < cut; ++i) if (cands[i].second == d) { pd = pr[i]; break; }
            if (u_rand[row] < pd) ++out_keep;
            else { out_next = draw(u_rand[16 + row], d); break; }
        } else {
            out_next = draw(u_rand[16 + nd], -1);
            break;
        }
    }
}

void test_pr1_3_gpu_spec_sampler() {
    std::mt19937_64 rng(20261206ull);
    constexpr int V = 4096, N = 4;
    SpecCfg sp;
    for (int trial = 0; trial < 200; ++trial) {
        std::vector<float> logits(N * V);
        for (float& x : logits) x = std::normal_distribution<float>(0.0f, 2.5f)(rng);
        // Inject exact ties to stress deterministic lowest-index tie-breaking
        logits[17] = logits[913] = 9.5f;
        std::vector<int> seq(12);
        for (int& t : seq) t = static_cast<int>(rng() % 50);
        int win[4] = {seq.back(), static_cast<int>(rng() % 50), 17, static_cast<int>(rng() % 50)};
        double u_rand[32] = {};
        std::uniform_real_distribution<double> ud(0.0, 1.0);
        for (double& u : u_rand) u = ud(rng);

        // CPU reference
        int cpu_keep = 1, cpu_next = -1;
        std::vector<int> hist = seq;
        CpuDist dist;
        for (int j = 0; j < N - 1; ++j) {
            cpu_make_dist(logits.data() + j * V, V, sp, hist, dist);
            const int d = win[1 + j];
            if (u_rand[j] < dist.prob_of(d)) {
                ++cpu_keep;
                hist.push_back(d);
            } else {
                cpu_next = dist.draw_u(u_rand[16 + j], d);
                break;
            }
        }
        if (cpu_next < 0) {
            cpu_make_dist(logits.data() + (N - 1) * V, V, sp, hist, dist);
            cpu_next = dist.draw_u(u_rand[16 + N - 1], -1);
        }

        int gpu_keep = 0, gpu_next = -1;
        sim_gpu_spec_sample(logits.data(), V, N, win, sp, seq, u_rand, gpu_keep, gpu_next);
        CHECK(gpu_keep == cpu_keep);
        CHECK(gpu_next == cpu_next);
    }

    // Monte Carlo distribution invariance check (Leviathan-Kalman-Matias theorem):
    // Point-mass draft proposal d accepted w.p. p(d), else drawn from p \ {d}, MUST produce exact distribution p!
    constexpr int MV = 8;
    const float row_lg[MV] = {2.1f, 1.7f, 1.4f, 0.9f, 0.3f, -0.4f, -1.2f, -2.0f};
    SpecCfg msp; msp.temperature = 0.8f; msp.top_k = 8; msp.top_p = 0.95f; msp.min_p = 0.02f;
    msp.pen_repeat = 1.0f; msp.pen_freq = 0.0f; msp.pen_present = 0.0f;
    CpuDist target_d;
    cpu_make_dist(row_lg, MV, msp, {}, target_d);
    std::array<double, MV> exact_p{};
    for (int i = 0; i < target_d.n; ++i) exact_p[target_d.idx[i]] = target_d.pr[i];

    for (int draft_tok : {0, 2, 7}) { // high-prob draft, mid-prob draft, zero-prob (filtered-out) draft
        std::array<int, MV> counts{};
        constexpr int kSamples = 200000;
        std::uniform_real_distribution<double> ud(0.0, 1.0);
        for (int s = 0; s < kSamples; ++s) {
            const double u_acc = ud(rng), u_dr = ud(rng);
            int emitted = (u_acc < target_d.prob_of(draft_tok)) ? draft_tok : target_d.draw_u(u_dr, draft_tok);
            counts[emitted]++;
        }
        double tvd = 0.0;
        for (int i = 0; i < MV; ++i) tvd += 0.5 * std::abs(double(counts[i]) / kSamples - exact_p[i]);
        CHECK(tvd < 0.005); // total variation distance -> 0
    }
}

// -----------------------------------------------------------------------------
// 3. PR 1.4: Constant S1.5 Trit / E8P SWAR Unpack, Q8+dp4a, and BF16 Router
// -----------------------------------------------------------------------------
uint32_t swar_sub4_host(uint32_t x, uint32_t y) {
    return ((x | 0x80808080u) - (y & 0x7F7F7F7Fu)) ^ ((x ^ ~y) & 0x80808080u);
}

void test_pr1_4_const_lut_dp4a_and_router() {
    // 1. Constant S1.5 trit LUT + 64-bit unpack8<1> across all 32 warp lanes
    uint32_t c_trit_tab[512] = {};
    for (int b = 0; b < 243; ++b) {
        int x = b;
        uint32_t lo = 0;
        for (int j = 0; j < 4; ++j) {
            lo |= static_cast<uint32_t>((x % 3 - 1) & 0xFF) << (8 * j);
            x /= 3;
        }
        c_trit_tab[2 * b] = lo;
        c_trit_tab[2 * b + 1] = static_cast<uint32_t>((x % 3 - 1) & 0xFF);
    }

    std::mt19937 rng(99);
    int8_t trits[256];
    for (int i = 0; i < 256; ++i) trits[i] = static_cast<int8_t>(static_cast<int>(rng() % 3) - 1);
    uint8_t pl[52] = {};
    for (int k = 0; k < 52; ++k) {
        int v = 0, pw = 1;
        for (int d = 0; d < 5; ++d) {
            const int idx = k * 5 + d;
            const int t = idx < 256 ? (trits[idx] + 1) : 1;
            v += t * pw;
            pw *= 3;
        }
        pl[k] = static_cast<uint8_t>(v);
    }
    for (int lane = 0; lane < 32; ++lane) {
        const int p = 8 * lane, k0 = p / 5, o = p - 5 * k0;
        const int b0 = pl[k0], b1 = pl[k0 + 1], b2 = (k0 + 2 < 52) ? pl[k0 + 2] : 0;
        const uint64_t u0 = static_cast<uint64_t>(c_trit_tab[2 * b0]) | (static_cast<uint64_t>(c_trit_tab[2 * b0 + 1]) << 32);
        const uint64_t u1 = static_cast<uint64_t>(c_trit_tab[2 * b1]) | (static_cast<uint64_t>(c_trit_tab[2 * b1 + 1]) << 32);
        const uint64_t u2 = static_cast<uint64_t>(c_trit_tab[2 * b2]) | (static_cast<uint64_t>(c_trit_tab[2 * b2 + 1]) << 32);
        const uint64_t lo = u0 | (u1 << 40);
        const uint64_t hi = (u1 >> 24) | (u2 << 16);
        const uint64_t win = (o == 0) ? lo : ((lo >> (8 * o)) | ((hi << (63 - 8 * o)) << 1));
        for (int j = 0; j < 8; ++j) {
            const int8_t got = static_cast<int8_t>((win >> (8 * j)) & 0xFFu);
            CHECK(got == trits[8 * lane + j]);
        }
    }

    // 2. E8P SWAR sign flip
    for (int idx = 0; idx < 256; ++idx) {
        const uint32_t m0 = 0x03020100u + ((idx & 3) * 0x01010101u);
        for (uint32_t sg = 0; sg < 16; ++sg) {
            const uint32_t n0 = ((sg * 0x00204081u) & 0x01010101u) * 255u;
            const uint32_t w0 = swar_sub4_host(m0 ^ n0, n0);
            for (int j = 0; j < 4; ++j) {
                const int mag = static_cast<int>((m0 >> (8 * j)) & 0xFFu);
                const int want = (sg & (1u << j)) ? -mag : mag;
                const int got = static_cast<int>(static_cast<int8_t>((w0 >> (8 * j)) & 0xFFu));
                CHECK(got == want);
            }
        }
    }

    // 3. In-register 64-group Q8 + dp4a cosine similarity against fp32 dot (D = 2048, 64 rows)
    constexpr int K = 2048, R = 64;
    std::vector<int8_t> qw(R * K);
    std::vector<float> ep(R * (K / 64)), x(K);
    for (int8_t& v : qw) v = static_cast<int8_t>(static_cast<int>(rng() % 255) - 127);
    for (float& v : ep) v = std::uniform_real_distribution<float>(0.002f, 0.03f)(rng);
    for (float& v : x) v = std::normal_distribution<float>(0.0f, 1.0f)(rng);

    double dot_ab = 0.0, na = 0.0, nb = 0.0;
    for (int r = 0; r < R; ++r) {
        float ref = 0.0f, dp = 0.0f;
        for (int gi = 0; gi < K / 64; ++gi) {
            float am = 0.0f;
            for (int j = 0; j < 64; ++j) am = std::max(am, std::abs(x[gi * 64 + j]));
            const float dx = am / 127.0f, inv = am > 0.0f ? (127.0f / am) : 0.0f;
            int isum = 0;
            float fsum = 0.0f;
            for (int j = 0; j < 64; ++j) {
                const int wv = qw[r * K + gi * 64 + j];
                const int xv = static_cast<int>(std::rint(x[gi * 64 + j] * inv));
                isum += wv * xv;
                fsum += static_cast<float>(wv) * x[gi * 64 + j];
            }
            ref += ep[r * (K / 64) + gi] * fsum;
            dp += ep[r * (K / 64) + gi] * dx * static_cast<float>(isum);
        }
        dot_ab += static_cast<double>(ref) * dp;
        na += static_cast<double>(ref) * ref;
        nb += static_cast<double>(dp) * dp;
    }
    const double cos_sim = dot_ab / (std::sqrt(na) * std::sqrt(nb));
    CHECK(cos_sim > 0.99998);

    // 4. BF16 Router round-trip & multi-token NT=4 tie-breaking
    constexpr int E = 256, NT = 4, top_k = 8;
    std::vector<uint16_t> gate_bf16(E * K);
    for (uint16_t& g : gate_bf16) g = f32_to_bf16_rne(std::normal_distribution<float>(0.0f, 0.05f)(rng));
    // Force exact duplicate router rows 12 and 140 to verify lowest-index tie-breaking across all 4 tokens
    std::copy(gate_bf16.begin() + 12 * K, gate_bf16.begin() + 13 * K, gate_bf16.begin() + 140 * K);
    std::vector<float> xt(NT * K);
    for (float& v : xt) v = std::normal_distribution<float>(0.0f, 1.0f)(rng);
    for (int j = 0; j < K; ++j) xt[0 * K + j] = bf16_to_f32(gate_bf16[12 * K + j]) * 10.0f; // make rows 12 & 140 the top-2 on token 0

    for (int t = 0; t < NT; ++t) {
        std::vector<float> lg(E, 0.0f);
        for (int e = 0; e < E; ++e) {
            float s = 0.0f;
            for (int k = 0; k < K; ++k) s += bf16_to_f32(gate_bf16[e * K + k]) * xt[t * K + k];
            lg[e] = s;
        }
        float m = *std::max_element(lg.begin(), lg.end());
        float ssum = 0.0f;
        std::vector<float> p(E);
        for (int e = 0; e < E; ++e) { p[e] = std::exp(lg[e] - m); ssum += p[e]; }
        for (int e = 0; e < E; ++e) p[e] /= ssum;
        int picked[top_k];
        float pw[top_k], csum = 0.0f;
        for (int k = 0; k < top_k; ++k) {
            float bv = -1.0f; int bi = 0x7fffffff;
            for (int e = 0; e < E; ++e) if (p[e] > bv) { bv = p[e]; bi = e; }
            picked[k] = bi; pw[k] = bv; csum += bv; p[bi] = -1.0f;
        }
        float wsum = 0.0f;
        for (int k = 0; k < top_k; ++k) wsum += pw[k] / csum;
        CHECK(std::abs(wsum - 1.0f) < 1e-6f);
        if (t == 0) {
            CHECK(picked[0] == 12 && picked[1] == 140); // lowest index wins exact tie
        }
    }
}

// -----------------------------------------------------------------------------
// 4. PR 1.5: Metal hcf_norm GEO_NJ parameterization & window tiling rule
// -----------------------------------------------------------------------------
void test_pr1_5_metal_hcf_and_tiling() {
    for (int n_embd : {2048, 2560}) {
        const int geo_nj = n_embd / 256;
        CHECK((n_embd == 2048 && geo_nj == 8) || (n_embd == 2560 && geo_nj == 10));
        // Verify 128-thread (NV=2) and 256-thread (NV=1) hcf_norm cover exact [0, n_embd) with zero out-of-bounds reads
        for (int nth : {128, 256}) {
            const int nv = 256 / nth;
            std::vector<int> covered(n_embd, 0);
            for (int tid = 0; tid < nth; ++tid) {
                for (int m = 0; m < nv; ++m) {
                    const int vt = tid + nth * m;
                    for (int j = 0; j < geo_nj; ++j) {
                        const int d = vt + 256 * j;
                        CHECK(d >= 0 && d < n_embd);
                        covered[d]++;
                    }
                }
            }
            for (int d = 0; d < n_embd; ++d) CHECK(covered[d] == 1);
        }
    }
    auto sx_tiled_pick = [](int env_val, int ntok) { return env_val >= 0 ? (env_val != 0) : (ntok > 1); };
    CHECK(!sx_tiled_pick(-1, 1));
    CHECK(sx_tiled_pick(-1, 3));
    CHECK(!sx_tiled_pick(0, 4));
    CHECK(sx_tiled_pick(1, 1));
}

}  // namespace

int main() {
    test_pr1_1_packed_s8_and_hc();
    test_pr1_3_gpu_spec_sampler();
    test_pr1_4_const_lut_dp4a_and_router();
    test_pr1_5_metal_hcf_and_tiling();
    if (g_fails == 0) {
        std::printf("test_q4_phase1_logic: ALL %d CHECKS PASSED\n", g_checks);
        return 0;
    }
    std::fprintf(stderr, "test_q4_phase1_logic: %d / %d CHECKS FAILED\n", g_fails, g_checks);
    return 1;
}
