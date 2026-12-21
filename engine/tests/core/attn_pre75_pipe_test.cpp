// tests/core/attn_pre75_pipe_test.cpp - CPU unit, SMEM bank-conflict, and 0-ULP bit-exact equivalence validator
// for opt-in STRATA_ATTN_PRE75_PIPE (engine/include/strata/kernels/attn_pre75_pipe.hpp & qsa_decode_attn.cu).
#include "strata/kernels/attn_pre75_pipe.hpp"
#include "strata/kernels/kv_fp8.hpp"
#include "strata/kernels/kv_q4.hpp"
#include "strata/kernels/kv_q8.hpp"

#include <algorithm>
#include <array>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

namespace {

using namespace strata::kernels;

constexpr int kHD = 256;
constexpr int kChunk = 64;
constexpr int kThreads = 256;
constexpr int kWarps = kThreads / 32;

int g_failures = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_failures;
    }
}

float bits_f32(uint32_t u) {
    float x = 0.0f;
    std::memcpy(&x, &u, sizeof(x));
    return x;
}

// Exact IEEE-754 binary16 -> binary32 conversion (handles normals, subnormals, +-0, Inf, NaN).
float f16_to_f32(uint16_t h) {
    const uint32_t sign = (uint32_t) (h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t frac = h & 0x03FFu;
    if (exp == 0) {
        if (frac == 0) return bits_f32(sign);
        uint32_t m = frac;
        int e = -14;
        while ((m & 0x0400u) == 0) {
            m <<= 1;
            --e;
        }
        m &= 0x03FFu;
        const uint32_t fexp = (uint32_t) (e + 127) << 23;
        return bits_f32(sign | fexp | (m << 13));
    }
    if (exp == 31) {
        const uint32_t ffrac = frac ? ((frac << 13) | 0x00400000u) : 0u;
        return bits_f32(sign | 0x7F800000u | ffrac);
    }
    const uint32_t fexp = (exp + 112u) << 23;
    return bits_f32(sign | fexp | (frac << 13));
}

// Deterministic xorshift32 PRNG.
struct Rng {
    uint32_t s = 0x12345678u;
    explicit Rng(uint32_t seed) : s(seed ? seed : 1u) {}
    uint32_t next_u32() {
        uint32_t x = s;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        s = x;
        return x;
    }
    float next_f32(float lo, float hi) {
        const double u = (double) (next_u32() & 0x00FFFFFFu) / (double) 0x01000000u;
        return (float) (lo + (hi - lo) * u);
    }
};

// Exact mirror of head_of_lane / reduce12 / warp_max / warp_sum in qsa_decode_attn.cu.
int head_of_lane(int lane) {
    return ((lane >> 4) & 1) * 8 + ((lane >> 3) & 1) * 4 + ((lane >> 2) & 1) * 2 + ((lane >> 1) & 1);
}

void reduce12_warp(const float part[32][16], float out[32]) {
    float r8[32][8];
    for (int lane = 0; lane < 32; ++lane) {
        const bool hi = (lane & 16) != 0;
        const int mate = lane ^ 16;
        const bool mate_hi = (mate & 16) != 0;
        for (int i = 0; i < 8; ++i) {
            const float local_v = hi ? part[lane][i + 8] : part[lane][i];
            const float mate_v = mate_hi ? part[mate][i] : part[mate][i + 8];
            r8[lane][i] = local_v + mate_v;
        }
    }
    float r4[32][4];
    for (int lane = 0; lane < 32; ++lane) {
        const bool hi = (lane & 8) != 0;
        const int mate = lane ^ 8;
        const bool mate_hi = (mate & 8) != 0;
        for (int i = 0; i < 4; ++i) {
            const float local_v = hi ? r8[lane][i + 4] : r8[lane][i];
            const float mate_v = mate_hi ? r8[mate][i] : r8[mate][i + 4];
            r4[lane][i] = local_v + mate_v;
        }
    }
    float r2[32][2];
    for (int lane = 0; lane < 32; ++lane) {
        const bool hi = (lane & 4) != 0;
        const int mate = lane ^ 4;
        const bool mate_hi = (mate & 4) != 0;
        for (int i = 0; i < 2; ++i) {
            const float local_v = hi ? r4[lane][i + 2] : r4[lane][i];
            const float mate_v = mate_hi ? r4[mate][i] : r4[mate][i + 2];
            r2[lane][i] = local_v + mate_v;
        }
    }
    float r1[32];
    for (int lane = 0; lane < 32; ++lane) {
        const bool hi = (lane & 2) != 0;
        const int mate = lane ^ 2;
        const bool mate_hi = (mate & 2) != 0;
        const float local_v = hi ? r2[lane][1] : r2[lane][0];
        const float mate_v = mate_hi ? r2[mate][0] : r2[mate][1];
        r1[lane] = local_v + mate_v;
    }
    for (int lane = 0; lane < 32; ++lane) {
        out[lane] = r1[lane] + r1[lane ^ 1];
    }
}

float warp_max_32(const float in[32]) {
    float v[32];
    for (int i = 0; i < 32; ++i) v[i] = in[i];
    for (int off : {16, 8, 4, 2, 1}) {
        float nxt[32];
        for (int i = 0; i < 32; ++i) nxt[i] = std::fmax(v[i], v[i ^ off]);
        for (int i = 0; i < 32; ++i) v[i] = nxt[i];
    }
    return v[0];
}

float warp_sum_32(const float in[32]) {
    float v[32];
    for (int i = 0; i < 32; ++i) v[i] = in[i];
    for (int off : {16, 8, 4, 2, 1}) {
        float nxt[32];
        for (int i = 0; i < 32; ++i) nxt[i] = v[i] + v[i ^ off];
        for (int i = 0; i < 32; ++i) v[i] = nxt[i];
    }
    return v[0];
}

// -----------------------------------------------------------------------------
// 1. Policy & parser tests
// -----------------------------------------------------------------------------
void test_policy_and_parser() {
    check(attn_pre75_pipe_parse(nullptr) == 0, "parse(nullptr) == 0");
    check(attn_pre75_pipe_parse("") == 0, "parse(\"\") == 0");
    check(attn_pre75_pipe_parse("0") == 0, "parse(\"0\") == 0");
    check(attn_pre75_pipe_parse("1") == 1, "parse(\"1\") == 1");
    check(attn_pre75_pipe_parse("2") == 2, "parse(\"2\") == 2");
    check(attn_pre75_pipe_parse("3") == 3, "parse(\"3\") == 3");
    // Out-of-range / malformed strings must fail closed to 0 (stock untouched).
    for (const char* bad : {"-1", "4", "9", "00", "01", "10", "1a", " 1", "1 ", "on", "true"}) {
        check(attn_pre75_pipe_parse(bad) == 0, "parse(invalid) fails closed to 0");
    }

    // Lookahead mode matrix
    check(!attn_pre75_pipe_use_lookahead(0), "mode 0: no lookahead");
    check(attn_pre75_pipe_use_lookahead(1), "mode 1: lookahead enabled");
    check(!attn_pre75_pipe_use_lookahead(2), "mode 2: no lookahead (Stage-1 ablation)");
    check(attn_pre75_pipe_use_lookahead(3), "mode 3: lookahead enabled (Stage-1+2 ablation)");
    check(!attn_pre75_pipe_use_lookahead(4), "mode 4: no lookahead");

    // Dead-write skip safety matrix: MUST be false whenever merge_v2 is false!
    check(!attn_pre75_pipe_skip_dead_writes(0, false), "skip_dead(0, false) == false");
    check(!attn_pre75_pipe_skip_dead_writes(0, true), "skip_dead(0, true) == false");
    check(!attn_pre75_pipe_skip_dead_writes(1, false), "skip_dead(1, false) == false (legacy merge safety)");
    check(attn_pre75_pipe_skip_dead_writes(1, true), "skip_dead(1, true) == true");
    check(!attn_pre75_pipe_skip_dead_writes(2, true), "skip_dead(2, true) == false");
    check(!attn_pre75_pipe_skip_dead_writes(3, true), "skip_dead(3, true) == false");

    // Active chunk count boundary cases
    check(attn_pre75_active_chunks(0, 64, 8) == 0, "active_chunks(0) == 0");
    check(attn_pre75_active_chunks(-5, 64, 8) == 0, "active_chunks(<0) == 0");
    check(attn_pre75_active_chunks(1, 64, 8) == 1, "active_chunks(1) == 1");
    check(attn_pre75_active_chunks(64, 64, 8) == 1, "active_chunks(64) == 1");
    check(attn_pre75_active_chunks(65, 64, 8) == 2, "active_chunks(65) == 2");
    check(attn_pre75_active_chunks(1024, 64, 8) == 8, "active_chunks clamped to n_chunks");
    check(attn_pre75_active_chunks(100, 0, 8) == 0, "active_chunks(chunk<=0) == 0");
    check(attn_pre75_active_chunks(100, 64, 0) == 0, "active_chunks(n_chunks<=0) == 0");
}

// -----------------------------------------------------------------------------
// 2. SMEM bank-conflict analyzer (exact 32-bank 4B model, with negative controls)
// -----------------------------------------------------------------------------
int max_bank_ways_u32(const std::vector<int>& word_addrs) {
    // Coalesce identical word addresses (SMEM broadcast), then count max distinct addresses per bank.
    std::vector<int> uniq = word_addrs;
    std::sort(uniq.begin(), uniq.end());
    uniq.erase(std::unique(uniq.begin(), uniq.end()), uniq.end());
    int cnt[32] = {};
    int mx = 0;
    for (int a : uniq) {
        const int b = ((a % 32) + 32) % 32;
        mx = std::max(mx, ++cnt[b]);
    }
    return mx;
}

void test_smem_swizzle_and_bank_conflicts() {
    // (a) Bijection, involution, 16B alignment, and float4 contiguity on [0, 255]
    int seen[kHD] = {};
    for (int d = 0; d < kHD; ++d) {
        const int c = attn_pre75_sq_col(d);
        check(c >= 0 && c < kHD, "sq_col in [0, 255]");
        ++seen[c];
        check(attn_pre75_sq_col(c) == d, "sq_col is an involution");
        if ((d & 3) == 0) check((c & 3) == 0, "sq_col preserves 16B float4 alignment");
    }
    for (int d = 0; d < kHD; ++d) check(seen[d] == 1, "sq_col is a bijection on [0, 255]");
    for (int lane = 0; lane < 32; ++lane) {
        const int qflip = lane & 4;
        for (int j = 0; j < 4; ++j) {
            check(attn_pre75_sq_col(lane * 8 + j) == lane * 8 + qflip + j,
                  "qa float4 matches exact sq_col(lane*8 + 0..3)");
            check(attn_pre75_sq_col(lane * 8 + 4 + j) == lane * 8 + (qflip ^ 4) + j,
                  "qb float4 matches exact sq_col(lane*8 + 4..7)");
        }
    }

    // (b) STS.32 on sq write phase: for all G in {4,8,12,16} and every warp/iter -> 1-way (0 conflicts)
    for (int g : {4, 8, 12, 16}) {
        for (int base = 0; base < g * kHD; base += kThreads) {
            for (int w = 0; w < kWarps; ++w) {
                std::vector<int> addrs;
                addrs.reserve(32);
                for (int lane = 0; lane < 32; ++lane) {
                    const int idx = base + w * 32 + lane;
                    const int h = idx / kHD;
                    const int d = idx % kHD;
                    addrs.push_back(h * kHD + attn_pre75_sq_col(d));
                }
                check(max_bank_ways_u32(addrs) == 1, "sq STS.32 swizzled is 1-way (0 conflicts)");
            }
        }
    }

    // (c) LDS.128 on sq score phase: 4 quarter-warp 8-lane phases (each loading 8 x 4 = 32 floats)
    for (int g : {4, 8, 12, 16}) {
        for (int h = 0; h < g; ++h) {
            for (int phase = 0; phase < 4; ++phase) {
                std::vector<int> stock_qa, stock_qb, pipe_qa, pipe_qb;
                for (int k = 0; k < 8; ++k) {
                    const int lane = phase * 8 + k;
                    const int qflip = lane & 4;
                    for (int j = 0; j < 4; ++j) {
                        stock_qa.push_back(h * kHD + lane * 8 + j);
                        stock_qb.push_back(h * kHD + lane * 8 + 4 + j);
                        pipe_qa.push_back(h * kHD + lane * 8 + qflip + j);
                        pipe_qb.push_back(h * kHD + lane * 8 + (qflip ^ 4) + j);
                    }
                }
                // Negative control: stock unswizzled layout MUST trigger exact 2-way conflict
                check(max_bank_ways_u32(stock_qa) == 2, "negative control: stock sq qa LDS.128 is 2-way");
                check(max_bank_ways_u32(stock_qb) == 2, "negative control: stock sq qb LDS.128 is 2-way");
                // Swizzled layout: exact 1-way (0 bank conflicts!)
                check(max_bank_ways_u32(pipe_qa) == 1, "pipe sq qa LDS.128 is 1-way (0 conflicts)");
                check(max_bank_ways_u32(pipe_qb) == 1, "pipe sq qb LDS.128 is 1-way (0 conflicts)");
            }
        }
    }

    // (d) spt stride & STS.32 / LDS.128 bank-conflict verification across all valid G in {4, 8, 12, 16}
    for (int g : {4, 8, 12, 16}) {
        const int stride = attn_pre75_spt_stride(g);
        check(stride >= g && (stride % 4) == 0, "spt stride >= G and float4-aligned");
        check(kChunk * stride <= g * kHD, "spt fits inside sq with +0 B SMEM");
        for (int h = 0; h < g; ++h) {
            std::vector<int> stock_a, stock_b, pipe_a, pipe_b;
            for (int lane = 0; lane < 32; ++lane) {
                stock_a.push_back(lane * g + h);
                stock_b.push_back((lane + 32) * g + h);
                pipe_a.push_back(lane * stride + h);
                pipe_b.push_back((lane + 32) * stride + h);
            }
            const int pipe_ways_a = max_bank_ways_u32(pipe_a);
            const int pipe_ways_b = max_bank_ways_u32(pipe_b);
            check(pipe_ways_a == 4 && pipe_ways_b == 4, "pipe spt STS.32 achieves exact 4-way lower bound");
            if (g == 8) {
                // Negative control: stock G=8 triggers 8-way conflict
                check(max_bank_ways_u32(stock_a) == 8 && max_bank_ways_u32(stock_b) == 8,
                      "negative control: stock G=8 spt STS.32 is 8-way");
            } else if (g == 16) {
                // Negative control: stock G=16 triggers 16-way conflict
                check(max_bank_ways_u32(stock_a) == 16 && max_bank_ways_u32(stock_b) == 16,
                      "negative control: stock G=16 spt STS.32 is 16-way");
            }
        }
        // Uniform broadcast read in fold_cell: all 32 lanes read identical float4 word addresses -> 1-way
        for (int c = 0; c < kChunk; ++c) {
            for (int blk = 0; blk < g / 4; ++blk) {
                std::vector<int> bcast;
                for (int lane = 0; lane < 32; ++lane) {
                    for (int j = 0; j < 4; ++j) bcast.push_back(c * stride + blk * 4 + j);
                }
                check(max_bank_ways_u32(bcast) == 1, "spt fold_cell broadcast LDS.128 is 1-way");
            }
        }
    }
}

// -----------------------------------------------------------------------------
// 3. Exact 0-ULP CPU emulator for stock vs ATTN-PIPE chunk + merge kernels
// -----------------------------------------------------------------------------
struct MockPools {
    int kv_mode = 1;  // 0=fp16, 1=int8, 2=q4_0, 3=k8v4
    bool fp8 = false;
    int n_kv_heads = 2;
    int page_size = 16;
    std::vector<uint16_t> k_pool, v_pool;
    std::vector<int8_t> k_q, v_q;
    std::vector<uint16_t> k_scale, v_scale;
    std::vector<uint8_t> k_q4, v_q4;
    std::vector<int32_t> page_table;
};

void emu_load8_f16(const MockPools& p, bool value, long long row, int d0, float out[8]) {
    const uint16_t* base = (value ? p.v_pool.data() : p.k_pool.data()) + row * kHD + d0;
    for (int j = 0; j < 8; ++j) out[j] = f16_to_f32(base[j]);
}

void emu_load8_q8(const MockPools& p, bool value, bool kv_fp8, long long row, int d0, float out[8]) {
    const int8_t* codes = (value ? p.v_q.data() : p.k_q.data()) + row * kHD + d0;
    const uint16_t sbits = (value ? p.v_scale.data() : p.k_scale.data())[row * (kHD / KV_Q8_GROUP) + d0 / KV_Q8_GROUP];
    const float sc = f16_to_f32(sbits);
    if (kv_fp8) {
        for (int j = 0; j < 8; ++j) out[j] = kv_fp8_to_f32((uint8_t) codes[j]) * sc;
    } else {
        for (int j = 0; j < 8; ++j) out[j] = (float) codes[j] * sc;
    }
}

void emu_load8_q4(const MockPools& p, bool value, long long row, int d0, float out[8]) {
    constexpr int bytes_per_head = (kHD / QK4_0) * (int) sizeof(block_q4_0);
    const int b = d0 / QK4_0;
    const int rem = d0 % QK4_0;
    const block_q4_0* blk =
        reinterpret_cast<const block_q4_0*>((value ? p.v_q4.data() : p.k_q4.data()) + row * bytes_per_head) + b;
    const float dd = f16_to_f32(blk->d);
    const int j = (rem == 0 || rem == 16) ? 0 : 8;
    const uint8_t* bytes = blk->qs + j;
    if (rem < 16) {
        for (int k = 0; k < 8; ++k) out[k] = (float) ((int) (bytes[k] & 0x0F) - 8) * dd;
    } else {
        for (int k = 0; k < 8; ++k) out[k] = (float) ((int) (bytes[k] >> 4) - 8) * dd;
    }
}

void emu_load8_k(const MockPools& p, bool kv_fp8, long long row, int d0, float out[8]) {
    if (p.kv_mode == 0) emu_load8_f16(p, false, row, d0, out);
    else if (p.kv_mode == 1) emu_load8_q8(p, false, kv_fp8, row, d0, out);
    else if (p.kv_mode == 3) emu_load8_q8(p, false, false, row, d0, out);
    else emu_load8_q4(p, false, row, d0, out);
}

float emu_load_v1(const MockPools& p, bool kv_fp8, long long row, int d) {
    if (p.kv_mode == 0) {
        return f16_to_f32(p.v_pool[row * kHD + d]);
    } else if (p.kv_mode == 1) {
        const float sc = f16_to_f32(p.v_scale[row * (kHD / KV_Q8_GROUP) + d / KV_Q8_GROUP]);
        const int8_t code = p.v_q[row * kHD + d];
        return (kv_fp8 ? kv_fp8_to_f32((uint8_t) code) : (float) code) * sc;
    } else {
        constexpr int bytes_per_head = (kHD / QK4_0) * (int) sizeof(block_q4_0);
        const int b = d / QK4_0;
        const int rem = d % QK4_0;
        const block_q4_0* blk = reinterpret_cast<const block_q4_0*>(p.v_q4.data() + row * bytes_per_head) + b;
        const float dd = f16_to_f32(blk->d);
        const int j = rem < 16 ? rem : (rem - 16);
        const uint8_t byte = blk->qs[j];
        const int nibble = (rem < 16) ? ((byte & 0x0F) - 8) : ((byte >> 4) - 8);
        return (float) nibble * dd;
    }
}

struct Partials {
    std::vector<float> acc;
    std::vector<float> m;
    std::vector<float> l;
};

struct EmuFault {
    bool drop_sq_read_swizzle = false;
    bool reverse_v_fold_group = false;
};

template <int G, int NC>
void emu_chunk_kernel(bool use_pipe, bool pipe_kv, bool skip_dead, const float* q, const MockPools& p,
                      const int32_t* ids, int n_ids, float scale, int n_chunks, Partials& out,
                      EmuFault fault = {}) {
    constexpr int kSptStride = attn_pre75_spt_stride(G);
    constexpr int kCellsPerWarp = kChunk / kWarps;
    constexpr int kSteps = kCellsPerWarp / NC;

    for (int kvh = 0; kvh < p.n_kv_heads; ++kvh) {
        for (int chunk = 0; chunk < n_chunks; ++chunk) {
            const int c0 = chunk * kChunk;
            const int n_here = std::min(kChunk, n_ids - c0);
            const int slot = kvh * n_chunks + chunk;
            if (n_here <= 0) {
                if (!use_pipe || !skip_dead) {
                    for (int h = 0; h < G; ++h) {
                        out.m[slot * G + h] = -FLT_MAX;
                        out.l[slot * G + h] = 0.0f;
                    }
                }
                continue;
            }

            // Shared memory buffers (spt aliases sq just like on device)
            std::array<float, G * kHD> sq_buf{};
            float sp[G][kChunk];
            long long srow[kChunk];

            // Phase 1: Q load and page-table lookup
            for (int i = 0; i < G * kHD; ++i) {
                const int h = i / kHD;
                const int d = i % kHD;
                const int col = use_pipe ? attn_pre75_sq_col(d) : d;
                sq_buf[h * kHD + col] = q[(size_t) (kvh * G) * kHD + i];
            }
            for (int t = 0; t < kChunk; ++t) {
                long long r = -1;
                if (t < n_here) {
                    const int cell = ids[c0 + t];
                    const long long page = (long long) p.page_table[cell / p.page_size];
                    if (page >= 0) r = (page * p.n_kv_heads + kvh) * p.page_size + (cell % p.page_size);
                }
                srow[t] = r;
            }

            // Phase 2: Scores
            for (int warp = 0; warp < kWarps; ++warp) {
                const bool take_pipe_k = use_pipe && pipe_kv && p.kv_mode == 1 && !p.fp8 && (kSteps > 1);
                bool did_pipe_k = false;
                if (take_pipe_k) {
                    bool all_warp_ok = (warp + kWarps * (kCellsPerWarp - 1) < n_here);
                    if (all_warp_ok) {
                        for (int k = 0; k < kCellsPerWarp; ++k) {
                            if (srow[warp + kWarps * k] < 0) all_warp_ok = false;
                        }
                    }
                    if (all_warp_ok) {
                        did_pipe_k = true;
                        int8_t cur_kq[32][NC][8];
                        uint16_t cur_ks[32][NC];
                        for (int lane = 0; lane < 32; ++lane) {
                            const int sc_off = (lane * 8) / KV_Q8_GROUP;
                            for (int j = 0; j < NC; ++j) {
                                const long long r = srow[warp + kWarps * j];
                                std::memcpy(cur_kq[lane][j], p.k_q.data() + r * kHD + lane * 8, 8);
                                cur_ks[lane][j] = p.k_scale[r * (kHD / KV_Q8_GROUP) + sc_off];
                            }
                        }
                        for (int st = 0; st < kSteps; ++st) {
                            int8_t nxt_kq[32][NC][8];
                            uint16_t nxt_ks[32][NC];
                            if (st + 1 < kSteps) {
                                for (int lane = 0; lane < 32; ++lane) {
                                    const int sc_off = (lane * 8) / KV_Q8_GROUP;
                                    for (int j = 0; j < NC; ++j) {
                                        const long long nr = srow[warp + kWarps * ((st + 1) * NC + j)];
                                        std::memcpy(nxt_kq[lane][j], p.k_q.data() + nr * kHD + lane * 8, 8);
                                        nxt_ks[lane][j] = p.k_scale[nr * (kHD / KV_Q8_GROUP) + sc_off];
                                    }
                                }
                            }
                            float pp[NC][32][16];
                            for (int lane = 0; lane < 32; ++lane) {
                                float kk[NC][8];
                                for (int j = 0; j < NC; ++j) {
                                    const float sc = f16_to_f32(cur_ks[lane][j]);
                                    for (int b = 0; b < 8; ++b) kk[j][b] = (float) cur_kq[lane][j][b] * sc;
                                }
                                const int qflip = (use_pipe && !fault.drop_sq_read_swizzle) ? (lane & 4) : 0;
                                for (int h = 0; h < G; ++h) {
                                    const float* qa = &sq_buf[h * kHD + lane * 8 + qflip];
                                    const float* qb = &sq_buf[h * kHD + lane * 8 + (qflip ^ 4)];
                                    for (int j = 0; j < NC; ++j) {
                                        pp[j][lane][h] = kk[j][0] * qa[0] + kk[j][1] * qa[1] + kk[j][2] * qa[2] +
                                                         kk[j][3] * qa[3] + kk[j][4] * qb[0] + kk[j][5] * qb[1] +
                                                         kk[j][6] * qb[2] + kk[j][7] * qb[3];
                                    }
                                }
                                for (int j = 0; j < NC; ++j) {
                                    for (int h = G; h < 16; ++h) pp[j][lane][h] = 0.0f;
                                }
                            }
                            for (int j = 0; j < NC; ++j) {
                                float sj[32];
                                reduce12_warp(pp[j], sj);
                                for (int lane = 0; lane < 32; ++lane) {
                                    const int hd = head_of_lane(lane);
                                    if ((lane & 1) == 0 && hd < G) sp[hd][warp + kWarps * (st * NC + j)] = sj[lane] * scale;
                                }
                            }
                            if (st + 1 < kSteps) {
                                std::memcpy(cur_kq, nxt_kq, sizeof(cur_kq));
                                std::memcpy(cur_ks, nxt_ks, sizeof(cur_ks));
                            }
                        }
                    }
                }

                if (!did_pipe_k) {
                    for (int i = 0; i < kCellsPerWarp; i += NC) {
                        int cc[NC];
                        bool all_ok = true;
                        for (int j = 0; j < NC; ++j) {
                            cc[j] = warp + kWarps * (i + j);
                            all_ok = all_ok && cc[j] < n_here && srow[cc[j]] >= 0;
                        }
                        if (all_ok) {
                            float pp[NC][32][16];
                            for (int lane = 0; lane < 32; ++lane) {
                                float kk[NC][8];
                                for (int j = 0; j < NC; ++j) emu_load8_k(p, p.fp8, srow[cc[j]], lane * 8, kk[j]);
                                const int qflip = (use_pipe && !fault.drop_sq_read_swizzle) ? (lane & 4) : 0;
                                for (int h = 0; h < G; ++h) {
                                    const float* qa = &sq_buf[h * kHD + lane * 8 + qflip];
                                    const float* qb = &sq_buf[h * kHD + lane * 8 + (qflip ^ 4)];
                                    for (int j = 0; j < NC; ++j) {
                                        pp[j][lane][h] = kk[j][0] * qa[0] + kk[j][1] * qa[1] + kk[j][2] * qa[2] +
                                                         kk[j][3] * qa[3] + kk[j][4] * qb[0] + kk[j][5] * qb[1] +
                                                         kk[j][6] * qb[2] + kk[j][7] * qb[3];
                                    }
                                }
                                for (int j = 0; j < NC; ++j) {
                                    for (int h = G; h < 16; ++h) pp[j][lane][h] = 0.0f;
                                }
                            }
                            for (int j = 0; j < NC; ++j) {
                                float sj[32];
                                reduce12_warp(pp[j], sj);
                                for (int lane = 0; lane < 32; ++lane) {
                                    const int hd = head_of_lane(lane);
                                    if ((lane & 1) == 0 && hd < G) sp[hd][cc[j]] = sj[lane] * scale;
                                }
                            }
                        } else {
                            for (int k = 0; k < NC; ++k) {
                                const int c = cc[k];
                                if (c >= n_here || srow[c] < 0) {
                                    for (int h = 0; h < G; ++h) sp[h][c] = -FLT_MAX;
                                    continue;
                                }
                                float part[32][16];
                                for (int lane = 0; lane < 32; ++lane) {
                                    float k8[8];
                                    emu_load8_k(p, p.fp8, srow[c], lane * 8, k8);
                                    const int qflip = (use_pipe && !fault.drop_sq_read_swizzle) ? (lane & 4) : 0;
                                    for (int h = 0; h < G; ++h) {
                                        const float* qa = &sq_buf[h * kHD + lane * 8 + qflip];
                                        const float* qb = &sq_buf[h * kHD + lane * 8 + (qflip ^ 4)];
                                        part[lane][h] = k8[0] * qa[0] + k8[1] * qa[1] + k8[2] * qa[2] + k8[3] * qa[3] +
                                                        k8[4] * qb[0] + k8[5] * qb[1] + k8[6] * qb[2] + k8[7] * qb[3];
                                    }
                                    for (int h = G; h < 16; ++h) part[lane][h] = 0.0f;
                                }
                                float s[32];
                                reduce12_warp(part, s);
                                for (int lane = 0; lane < 32; ++lane) {
                                    const int hd = head_of_lane(lane);
                                    if ((lane & 1) == 0 && hd < G) sp[hd][c] = s[lane] * scale;
                                }
                            }
                        }
                    }
                }
            }

            // Phase 3: Softmax max & exp-sum into spt overlaid on sq_buf
            const int spt_stride = use_pipe ? kSptStride : G;
            for (int h = 0; h < G; ++h) {
                float ab[32];
                for (int lane = 0; lane < 32; ++lane) ab[lane] = std::fmax(sp[h][lane], sp[h][lane + 32]);
                const float m = warp_max_32(ab);
                float ea_eb[32];
                for (int lane = 0; lane < 32; ++lane) {
                    const float ea = (lane < n_here && srow[lane] >= 0) ? std::exp(sp[h][lane] - m) : 0.0f;
                    const float eb = (lane + 32 < n_here && srow[lane + 32] >= 0) ? std::exp(sp[h][lane + 32] - m) : 0.0f;
                    sq_buf[lane * spt_stride + h] = ea;
                    sq_buf[(lane + 32) * spt_stride + h] = eb;
                    ea_eb[lane] = ea + eb;
                }
                const float l = warp_sum_32(ea_eb);
                out.m[slot * G + h] = m;
                out.l[slot * G + h] = l;
            }

            // Phase 4: Value accumulation in exact ascending cell order
            for (int t = 0; t < kHD; ++t) {
                float acc[G] = {};
                auto fold = [&](int c, float v) {
                    const float* w = &sq_buf[c * spt_stride];
                    for (int h = 0; h < G; ++h) acc[h] = std::fma(w[h], v, acc[h]);
                };
                int c = 0;
                if (use_pipe && pipe_kv && p.kv_mode == 1 && !p.fp8) {
                    const int v_sc_off = t / KV_Q8_GROUP;
                    if (c + 4 <= n_here) {
                        const long long r0 = srow[0], r1 = srow[1], r2 = srow[2], r3 = srow[3];
                        if ((r0 | r1 | r2 | r3) >= 0) {
                            int8_t cq0 = p.v_q[r0 * kHD + t], cq1 = p.v_q[r1 * kHD + t];
                            int8_t cq2 = p.v_q[r2 * kHD + t], cq3 = p.v_q[r3 * kHD + t];
                            uint16_t cs0 = p.v_scale[r0 * (kHD / KV_Q8_GROUP) + v_sc_off];
                            uint16_t cs1 = p.v_scale[r1 * (kHD / KV_Q8_GROUP) + v_sc_off];
                            uint16_t cs2 = p.v_scale[r2 * (kHD / KV_Q8_GROUP) + v_sc_off];
                            uint16_t cs3 = p.v_scale[r3 * (kHD / KV_Q8_GROUP) + v_sc_off];
                            while (true) {
                                const int cn = c + 4;
                                bool has_next = (cn + 4 <= n_here);
                                int8_t nq0 = 0, nq1 = 0, nq2 = 0, nq3 = 0;
                                uint16_t ns0 = 0, ns1 = 0, ns2 = 0, ns3 = 0;
                                if (has_next) {
                                    const long long nr0 = srow[cn], nr1 = srow[cn + 1], nr2 = srow[cn + 2],
                                                    nr3 = srow[cn + 3];
                                    if ((nr0 | nr1 | nr2 | nr3) >= 0) {
                                        nq0 = p.v_q[nr0 * kHD + t];
                                        nq1 = p.v_q[nr1 * kHD + t];
                                        nq2 = p.v_q[nr2 * kHD + t];
                                        nq3 = p.v_q[nr3 * kHD + t];
                                        ns0 = p.v_scale[nr0 * (kHD / KV_Q8_GROUP) + v_sc_off];
                                        ns1 = p.v_scale[nr1 * (kHD / KV_Q8_GROUP) + v_sc_off];
                                        ns2 = p.v_scale[nr2 * (kHD / KV_Q8_GROUP) + v_sc_off];
                                        ns3 = p.v_scale[nr3 * (kHD / KV_Q8_GROUP) + v_sc_off];
                                    } else {
                                        has_next = false;
                                    }
                                }
                                const float v0 = (float) cq0 * f16_to_f32(cs0);
                                const float v1 = (float) cq1 * f16_to_f32(cs1);
                                const float v2 = (float) cq2 * f16_to_f32(cs2);
                                const float v3 = (float) cq3 * f16_to_f32(cs3);
                                if (fault.reverse_v_fold_group) {
                                    fold(c + 3, v3);
                                    fold(c + 2, v2);
                                    fold(c + 1, v1);
                                    fold(c, v0);
                                } else {
                                    fold(c, v0);
                                    fold(c + 1, v1);
                                    fold(c + 2, v2);
                                    fold(c + 3, v3);
                                }
                                c = cn;
                                if (!has_next) break;
                                cq0 = nq0; cq1 = nq1; cq2 = nq2; cq3 = nq3;
                                cs0 = ns0; cs1 = ns1; cs2 = ns2; cs3 = ns3;
                            }
                        }
                    }
                } else {
                    for (; c + 4 <= n_here; c += 4) {
                        const long long r0 = srow[c], r1 = srow[c + 1], r2 = srow[c + 2], r3 = srow[c + 3];
                        if ((r0 | r1 | r2 | r3) < 0) break;
                        const float v0 = emu_load_v1(p, p.fp8, r0, t);
                        const float v1 = emu_load_v1(p, p.fp8, r1, t);
                        const float v2 = emu_load_v1(p, p.fp8, r2, t);
                        const float v3 = emu_load_v1(p, p.fp8, r3, t);
                        if (fault.reverse_v_fold_group) {
                            fold(c + 3, v3);
                            fold(c + 2, v2);
                            fold(c + 1, v1);
                            fold(c, v0);
                        } else {
                            fold(c, v0);
                            fold(c + 1, v1);
                            fold(c + 2, v2);
                            fold(c + 3, v3);
                        }
                    }
                }
                for (; c < n_here; ++c) {
                    if (srow[c] < 0) continue;
                    fold(c, emu_load_v1(p, p.fp8, srow[c], t));
                }
                for (int h = 0; h < G; ++h) out.acc[((size_t) slot * G + h) * kHD + t] = acc[h];
            }
        }
    }
}

template <int G>
std::vector<float> emu_merge(const Partials& pt, int n_kv_heads, int n_chunks, int n_ids, bool merge_v2) {
    const int n_head = n_kv_heads * G;
    const int n_act = merge_v2 ? attn_pre75_active_chunks(n_ids, kChunk, n_chunks) : n_chunks;
    std::vector<float> attn((size_t) n_head * kHD, 0.0f);
    for (int h = 0; h < n_head; ++h) {
        const int kvh = h / G;
        const int hl = h % G;
        float M = -FLT_MAX;
        for (int c = 0; c < n_act; ++c) M = std::fmax(M, pt.m[(kvh * n_chunks + c) * G + hl]);
        for (int d = 0; d < kHD; ++d) {
            float L = 0.0f, acc = 0.0f;
            for (int c = 0; c < n_act; ++c) {
                const int slot = kvh * n_chunks + c;
                const float m = pt.m[slot * G + hl];
                if (m == -FLT_MAX) continue;
                const float w = std::exp(m - M);
                L = std::fma(pt.l[slot * G + hl], w, L);
                acc = std::fma(pt.acc[((size_t) slot * G + hl) * kHD + d], w, acc);
            }
            attn[(size_t) h * kHD + d] = L > 0.0f ? acc / L : 0.0f;
        }
    }
    return attn;
}

MockPools make_pools(int kv_mode, bool fp8, int n_kv_heads, int n_pages, int page_size, Rng& rng,
                     bool edge_values = false) {
    MockPools p;
    p.kv_mode = kv_mode;
    p.fp8 = fp8;
    p.n_kv_heads = n_kv_heads;
    p.page_size = page_size;
    const size_t n_rows = (size_t) n_pages * n_kv_heads * page_size;
    p.page_table.resize(n_pages);
    for (int i = 0; i < n_pages; ++i) p.page_table[i] = i;

    static const uint16_t kScales[] = {
        0x3C00u, 0x3800u, 0x3400u, 0x4000u, 0x3E00u, 0x3555u, 0x0001u, 0x0000u, 0x8000u, 0x4200u,
    };
    if (kv_mode == 0) {
        p.k_pool.resize(n_rows * kHD);
        p.v_pool.resize(n_rows * kHD);
        for (size_t i = 0; i < n_rows * kHD; ++i) {
            // Avoid NaN/Inf exponents (31); mix normals, signed zeros, subnormals
            const uint16_t sign = (uint16_t) ((rng.next_u32() & 1u) << 15);
            const uint16_t exp = edge_values && (i % 19 == 0) ? 0u : (uint16_t) ((rng.next_u32() % 14u + 6u) << 10);
            const uint16_t frac = (uint16_t) (rng.next_u32() & 0x03FFu);
            p.k_pool[i] = (uint16_t) (sign | exp | frac);
            const uint16_t vsign = (uint16_t) ((rng.next_u32() & 1u) << 15);
            const uint16_t vexp = edge_values && (i % 23 == 0) ? 0u : (uint16_t) ((rng.next_u32() % 14u + 6u) << 10);
            const uint16_t vfrac = (uint16_t) (rng.next_u32() & 0x03FFu);
            p.v_pool[i] = (uint16_t) (vsign | vexp | vfrac);
        }
    }
    if (kv_mode == 1 || kv_mode == 3) {
        p.k_q.resize(n_rows * kHD);
        p.k_scale.resize(n_rows * (kHD / KV_Q8_GROUP));
        for (size_t i = 0; i < p.k_q.size(); ++i) {
            if (fp8 && kv_mode == 1) {
                uint8_t b = (uint8_t) (rng.next_u32() & 0xFFu);
                if ((b & 0x7Fu) == 0x7Fu) b = 0x7Eu;  // E4M3 NaN -> finite max
                p.k_q[i] = (int8_t) b;
            } else {
                p.k_q[i] = (int8_t) ((int) (rng.next_u32() % 255u) - 127);
            }
        }
        for (size_t i = 0; i < p.k_scale.size(); ++i) {
            p.k_scale[i] = edge_values ? kScales[rng.next_u32() % 10u] : kScales[rng.next_u32() % 6u];
        }
    }
    if (kv_mode == 1) {
        p.v_q.resize(n_rows * kHD);
        p.v_scale.resize(n_rows * (kHD / KV_Q8_GROUP));
        for (size_t i = 0; i < p.v_q.size(); ++i) {
            if (fp8) {
                uint8_t b = (uint8_t) (rng.next_u32() & 0xFFu);
                if ((b & 0x7Fu) == 0x7Fu) b = 0x7Eu;
                p.v_q[i] = (int8_t) b;
            } else {
                p.v_q[i] = (int8_t) ((int) (rng.next_u32() % 255u) - 127);
            }
        }
        for (size_t i = 0; i < p.v_scale.size(); ++i) {
            p.v_scale[i] = edge_values ? kScales[rng.next_u32() % 10u] : kScales[rng.next_u32() % 6u];
        }
    }
    if (kv_mode == 2 || kv_mode == 3) {
        constexpr int bytes_per_head = (kHD / QK4_0) * (int) sizeof(block_q4_0);
        if (kv_mode == 2) p.k_q4.resize(n_rows * bytes_per_head);
        p.v_q4.resize(n_rows * bytes_per_head);
        auto fill_q4 = [&](std::vector<uint8_t>& buf) {
            for (size_t r = 0; r < n_rows; ++r) {
                auto* blks = reinterpret_cast<block_q4_0*>(buf.data() + r * bytes_per_head);
                for (int b = 0; b < kHD / QK4_0; ++b) {
                    blks[b].d = edge_values ? kScales[rng.next_u32() % 10u] : kScales[rng.next_u32() % 6u];
                    for (int j = 0; j < 16; ++j) blks[b].qs[j] = (uint8_t) (rng.next_u32() & 0xFFu);
                }
            }
        };
        if (kv_mode == 2) fill_q4(p.k_q4);
        fill_q4(p.v_q4);
    }
    return p;
}

bool vec_bit_equal(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) return false;
    return std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

template <int G, int NC>
void run_case(int kv_mode, bool fp8, int width, int cap, int mask_pattern, bool edge_values, uint32_t seed) {
    Rng rng(seed);
    const int n_kv_heads = 2;
    const int page_size = 16;
    const int n_pages = std::max(1, (cap + page_size - 1) / page_size + 2);
    MockPools p = make_pools(kv_mode, fp8, n_kv_heads, n_pages, page_size, rng, edge_values);

    // Mask patterns: 0=none, 1=first page, 2=interior page (breaks 4-cell V-group), 3=all masked, 4=checkerboard pages
    if (mask_pattern == 1 && n_pages > 0) p.page_table[0] = -1;
    else if (mask_pattern == 2 && n_pages > 1) p.page_table[1] = -1;
    else if (mask_pattern == 3) std::fill(p.page_table.begin(), p.page_table.end(), -1);
    else if (mask_pattern == 4) {
        for (int i = 0; i < n_pages; i += 2) p.page_table[i] = -1;
    }

    std::vector<float> q((size_t) n_kv_heads * G * kHD);
    for (size_t i = 0; i < q.size(); ++i) {
        if (edge_values && (i % 17 == 0)) q[i] = -0.0f;
        else if (edge_values && (i % 29 == 0)) q[i] = 1e-39f;  // subnormal
        else if (edge_values && (i % 41 == 0)) q[i] = 64.0f;   // extreme score gap -> underflow exp
        else q[i] = rng.next_f32(-1.5f, 1.5f);
    }

    std::vector<int32_t> ids(cap);
    for (int i = 0; i < cap; ++i) ids[i] = (i * 7 + 3) % (n_pages * page_size);
    // For mask_pattern == 2, force cell 5 (inside 4-cell group 1) onto masked page 1 so lookahead breaks mid-chunk!
    if (mask_pattern == 2 && cap > 5 && n_pages > 1) {
        ids[0] = 0; ids[1] = 1; ids[2] = 2; ids[3] = 3;
        ids[4] = 4; ids[5] = page_size + 1;  // page 1 is -1!
    }

    const int n_chunks = (cap + kChunk - 1) / kChunk;
    const float scale = 1.0f / std::sqrt((float) kHD);

    auto make_poisoned = [&]() {
        Partials pt;
        const float qnan = std::numeric_limits<float>::quiet_NaN();
        pt.acc.assign((size_t) n_kv_heads * n_chunks * G * kHD, qnan);
        pt.m.assign((size_t) n_kv_heads * n_chunks * G, qnan);
        pt.l.assign((size_t) n_kv_heads * n_chunks * G, qnan);
        return pt;
    };

    // Stock baseline
    Partials ref = make_poisoned();
    emu_chunk_kernel<G, NC>(false, false, false, q.data(), p, ids.data(), width, scale, n_chunks, ref);
    const auto ref_merge_v0 = emu_merge<G>(ref, n_kv_heads, n_chunks, width, false);
    const auto ref_merge_v2 = emu_merge<G>(ref, n_kv_heads, n_chunks, width, true);
    check(vec_bit_equal(ref_merge_v0, ref_merge_v2), "stock merge v0 vs v2 bit-identical");

    // Test all three ATTN-PIPE modes (1=full, 2=template+swizzle, 3=template+swizzle+lookahead)
    for (int mode : {1, 2, 3}) {
        const bool pipe_kv = attn_pre75_pipe_use_lookahead(mode);
        for (bool merge_v2 : {false, true}) {
            const bool skip_dead = attn_pre75_pipe_skip_dead_writes(mode, merge_v2);
            Partials got = make_poisoned();
            emu_chunk_kernel<G, NC>(true, pipe_kv, skip_dead, q.data(), p, ids.data(), width, scale, n_chunks, got);
            const auto got_attn = emu_merge<G>(got, n_kv_heads, n_chunks, width, merge_v2);
            check(vec_bit_equal(ref_merge_v2, got_attn), "ATTN-PIPE merged output 0-ULP bit-identical to stock");
            // When not skipping dead writes, every active & inactive partial m/l/acc must also match stock bit-for-bit!
            if (!skip_dead) {
                check(vec_bit_equal(ref.m, got.m), "ATTN-PIPE part_m bit-identical when !skip_dead");
                check(vec_bit_equal(ref.l, got.l), "ATTN-PIPE part_l bit-identical when !skip_dead");
                const int n_act = attn_pre75_active_chunks(width, kChunk, n_chunks);
                for (int kvh = 0; kvh < n_kv_heads; ++kvh) {
                    for (int c = 0; c < n_act; ++c) {
                        const int slot = kvh * n_chunks + c;
                        for (int h = 0; h < G; ++h) {
                            const size_t off = ((size_t) slot * G + h) * kHD;
                            check(std::memcmp(&ref.acc[off], &got.acc[off], kHD * sizeof(float)) == 0,
                                  "ATTN-PIPE active part_acc bit-identical");
                        }
                    }
                }
            }
        }
    }
}

void test_negative_controls() {
    Rng rng(0xCAFEBABEu);
    const int n_kv_heads = 2;
    const int page_size = 16;
    const int cap = 192;
    const int width = 72;  // 2 active chunks, 1 trailing empty chunk (n_chunks = 3, n_act = 2)
    const int n_chunks = 3;
    MockPools p = make_pools(1, false, n_kv_heads, 16, page_size, rng, false);
    std::vector<float> q((size_t) n_kv_heads * 8 * kHD);
    for (float& x : q) x = rng.next_f32(-1.5f, 1.5f);
    std::vector<int32_t> ids(cap);
    for (int i = 0; i < cap; ++i) ids[i] = i;
    const float scale = 1.0f / std::sqrt((float) kHD);

    auto make_poisoned = [&](float poison) {
        Partials pt;
        pt.acc.assign((size_t) n_kv_heads * n_chunks * 8 * kHD, poison);
        pt.m.assign((size_t) n_kv_heads * n_chunks * 8, poison);
        pt.l.assign((size_t) n_kv_heads * n_chunks * 8, poison);
        return pt;
    };

    Partials ref = make_poisoned(0.0f);
    emu_chunk_kernel<8, 2>(false, false, false, q.data(), p, ids.data(), width, scale, n_chunks, ref);
    const auto ref_attn = emu_merge<8>(ref, n_kv_heads, n_chunks, width, true);

    // Negative control 1: skipping dead writes with legacy merge_v0 MUST fail on poisoned trailing chunk!
    Partials bad_dead = make_poisoned(123.0f);
    emu_chunk_kernel<8, 2>(true, true, /*skip_dead=*/true, q.data(), p, ids.data(), width, scale, n_chunks, bad_dead);
    const auto bad_dead_v0 = emu_merge<8>(bad_dead, n_kv_heads, n_chunks, width, /*merge_v2=*/false);
    check(!vec_bit_equal(ref_attn, bad_dead_v0),
          "negative control: skip_dead=true + legacy merge_v0 MUST corrupt output on poisoned trailing chunk");
    // Same poisoned partials merged with merge_v2 MUST still match 0-ULP!
    const auto ok_dead_v2 = emu_merge<8>(bad_dead, n_kv_heads, n_chunks, width, /*merge_v2=*/true);
    check(vec_bit_equal(ref_attn, ok_dead_v2),
          "positive control: same skip_dead=true partials + merge_v2 remain 0-ULP bit-identical");

    // Negative control 2: dropping sq read swizzle MUST mismatch!
    Partials bad_swz = make_poisoned(0.0f);
    EmuFault f_swz;
    f_swz.drop_sq_read_swizzle = true;
    emu_chunk_kernel<8, 2>(true, true, false, q.data(), p, ids.data(), width, scale, n_chunks, bad_swz, f_swz);
    const auto bad_swz_attn = emu_merge<8>(bad_swz, n_kv_heads, n_chunks, width, true);
    check(!vec_bit_equal(ref_attn, bad_swz_attn),
          "negative control: omitting sq read swizzle MUST produce bit mismatch");

    // Negative control 3: reversing V fold order MUST mismatch (detector catches non-associative FMA reordering)!
    Partials bad_ord = make_poisoned(0.0f);
    EmuFault f_ord;
    f_ord.reverse_v_fold_group = true;
    emu_chunk_kernel<8, 2>(true, true, false, q.data(), p, ids.data(), width, scale, n_chunks, bad_ord, f_ord);
    const auto bad_ord_attn = emu_merge<8>(bad_ord, n_kv_heads, n_chunks, width, true);
    check(!vec_bit_equal(ref_attn, bad_ord_attn),
          "negative control: reversing V fold order MUST produce bit mismatch");
}

void test_full_equivalence_matrix() {
    uint32_t seed = 1001u;
    // Ragged widths covering 0, 1..9, 15..17, 31..33, 60, 63..65, 127..128, 195 with trailing empty chunks
    const int widths[] = {0, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 60, 63, 64, 65, 127, 128, 195};

    // Primary Qwen3.6 geometry (G=8, CUDA NC=2) across all 5 KV formats (FP16, INT8, Q4_0, K8V4, FP8)
    for (int w : widths) {
        const int cap = std::max(128, ((w + 127) / 64) * 64);  // always >= 1 trailing empty chunk
        run_case<8, 2>(1, false, w, cap, 0, false, seed++);
    }
    for (int mask : {0, 1, 2, 3, 4}) {
        run_case<8, 2>(1, false, 64, 192, mask, false, seed++);
        run_case<8, 2>(1, false, 73, 192, mask, true, seed++);
        run_case<8, 2>(1, false, 19, 128, mask, true, seed++);
    }
    // All other KV modes + FP8 on G=8, CUDA NC=2
    for (int kv_mode : {0, 2, 3}) {
        for (int mask : {0, 2, 3}) {
            run_case<8, 2>(kv_mode, false, 77, 192, mask, true, seed++);
        }
    }
    run_case<8, 2>(1, /*fp8=*/true, 77, 192, 0, true, seed++);
    run_case<8, 2>(1, /*fp8=*/true, 77, 192, 2, true, seed++);

    // HIP wave32 path (NC=8 -> kSteps=1, lookahead cleanly bypassed)
    run_case<8, 8>(1, false, 77, 192, 0, true, seed++);
    run_case<8, 8>(1, false, 77, 192, 2, true, seed++);
    run_case<8, 8>(1, /*fp8=*/true, 64, 128, 0, true, seed++);

    // All remaining valid GQA ratios: G=4, G=12 (Flash-Next), G=16
    for (int mask : {0, 2}) {
        run_case<4, 2>(1, false, 75, 192, mask, true, seed++);
        run_case<12, 2>(1, false, 75, 192, mask, true, seed++);
        run_case<16, 2>(1, false, 75, 192, mask, true, seed++);
        run_case<12, 2>(1, /*fp8=*/true, 64, 128, mask, false, seed++);
        run_case<12, 8>(1, false, 75, 192, mask, false, seed++);
    }
}

}  // namespace

int main() {
    test_policy_and_parser();
    test_smem_swizzle_and_bank_conflicts();
    test_full_equivalence_matrix();
    test_negative_controls();

    if (g_failures != 0) {
        std::fprintf(stderr, "attn_pre75_pipe_test: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("attn_pre75_pipe_test: ALL PASS (policy, SMEM bank-conflict 2->1 & 8/16->4, 0-ULP matrix, negative controls)\n");
    return 0;
}
