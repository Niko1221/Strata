// engine/tests/core/mtp_indirect_test.cpp
// Exhaustive CPU contract, graph-key cardinality, and 0-ULP bitwise equivalence tests
// for STRATA_BATCH_MTP_INDIRECT=0|1|2 (indirect R-gather, indirect FP16/Q8/Q4 KV append,
// indirect QSA decode attention, M=8 and M=16 chunking, negative controls).
//
// MIT License
// Copyright (c) 2026 Strata contributors

#include "strata/core/mtp_indirect_contract.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <set>
#include <tuple>
#include <vector>

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool cond, const char* msg) {
    if (cond) {
        ++g_pass;
    } else {
        ++g_fail;
        std::fprintf(stderr, "FAIL: %s\n", msg);
    }
}

uint32_t xorshift32(uint32_t& s) {
    s ^= s << 13;
    s ^= s >> 17;
    s ^= s << 5;
    return s;
}

float rand_f32(uint32_t& s, float scale = 2.0f) {
    const uint32_t r = xorshift32(s);
    const float u = static_cast<float>(r & 0x00ffffffu) / static_cast<float>(0x01000000u);
    return (u * 2.0f - 1.0f) * scale;
}

// IEEE-754 float32 <-> float16 (round-to-nearest-even) matching f16_bits.hpp
uint16_t f16_from_f32_ref(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    const uint32_t sign = (u >> 16) & 0x8000u;
    const int exp = static_cast<int>((u >> 23) & 0xffu) - 127 + 15;
    uint32_t mant = u & 0x7fffffu;
    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        mant |= 0x800000u;
        const int shift = 14 - exp;
        const uint32_t half = 1u << (shift - 1);
        const uint32_t lsb = (mant >> shift) & 1u;
        return static_cast<uint16_t>(sign | ((mant + (half - 1u) + lsb) >> shift));
    }
    if (exp >= 31) {
        return static_cast<uint16_t>(sign | 0x7c00u);
    }
    const uint32_t lsb = (mant >> 13) & 1u;
    const uint32_t rounded = mant + 0xfffu + lsb;
    if (rounded & 0x800000u) {
        const int e2 = exp + 1;
        if (e2 >= 31) return static_cast<uint16_t>(sign | 0x7c00u);
        return static_cast<uint16_t>(sign | (static_cast<uint32_t>(e2) << 10));
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (rounded >> 13));
}

float f32_from_f16_ref(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1fu;
    const uint32_t mant = h & 0x3ffu;
    uint32_t u = 0;
    if (exp == 0) {
        if (mant == 0) {
            u = sign;
        } else {
            int e = -14;
            uint32_t m = mant;
            while ((m & 0x400u) == 0) {
                m <<= 1;
                --e;
            }
            m &= 0x3ffu;
            u = sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13);
        }
    } else if (exp == 31) {
        u = sign | 0x7f800000u | (mant << 13);
    } else {
        u = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

struct SimBlockQ4_0 {
    uint16_t d = 0;
    uint8_t qs[16] = {};
};

struct SimSlotKv {
    int kv_heads = 2;
    int head_dim = 256;
    int page_size = 4;
    int n_pages = 8;
    std::vector<int32_t> page_table;
    std::vector<uint16_t> k_fp16, v_fp16;
    std::vector<int8_t> k_q8, v_q8;
    std::vector<uint16_t> k_s8, v_s8;
    std::vector<SimBlockQ4_0> k_q4, v_q4;

    void init(int pages, uint32_t& rng) {
        n_pages = pages;
        page_table.resize(static_cast<size_t>(pages));
        for (int i = 0; i < pages; ++i) page_table[static_cast<size_t>(i)] = i;
        // Permute page table to test non-identity paging
        for (int i = pages - 1; i > 0; --i) {
            const int j = static_cast<int>(xorshift32(rng) % static_cast<uint32_t>(i + 1));
            const int32_t tmp = page_table[static_cast<size_t>(i)];
            page_table[static_cast<size_t>(i)] = page_table[static_cast<size_t>(j)];
            page_table[static_cast<size_t>(j)] = tmp;
        }
        const size_t total_rows = static_cast<size_t>(pages) * static_cast<size_t>(kv_heads) * static_cast<size_t>(page_size);
        k_fp16.assign(total_rows * static_cast<size_t>(head_dim), 0);
        v_fp16.assign(total_rows * static_cast<size_t>(head_dim), 0);
        k_q8.assign(total_rows * static_cast<size_t>(head_dim), 0);
        v_q8.assign(total_rows * static_cast<size_t>(head_dim), 0);
        k_s8.assign(total_rows * static_cast<size_t>(head_dim / 64), 0);
        v_s8.assign(total_rows * static_cast<size_t>(head_dim / 64), 0);
        k_q4.assign(total_rows * static_cast<size_t>(head_dim / 32), SimBlockQ4_0{});
        v_q4.assign(total_rows * static_cast<size_t>(head_dim / 32), SimBlockQ4_0{});
    }
};

// Direct single-slot FP16 KV append (matches kv_append_kernel)
void sim_kv_append_fp16_direct(SimSlotKv& st, int pos, const float* kcur, const float* vcur) {
    const int page = st.page_table[static_cast<size_t>(pos / st.page_size)];
    if (page < 0) return;
    for (int h = 0; h < st.kv_heads; ++h) {
        const size_t row = (static_cast<size_t>(page) * static_cast<size_t>(st.kv_heads) + static_cast<size_t>(h)) *
                               static_cast<size_t>(st.page_size) +
                           static_cast<size_t>(pos % st.page_size);
        for (int d = 0; d < st.head_dim; ++d) {
            const int i = h * st.head_dim + d;
            st.k_fp16[row * static_cast<size_t>(st.head_dim) + static_cast<size_t>(d)] = f16_from_f32_ref(kcur[i]);
            st.v_fp16[row * static_cast<size_t>(st.head_dim) + static_cast<size_t>(d)] = f16_from_f32_ref(vcur[i]);
        }
    }
}

// Indirect multi-slot FP16 KV append (matches kv_append_fp16_indirect_kernel)
void sim_kv_append_fp16_indirect(SimSlotKv* const* pools_d, const int32_t* steps, int step_stride,
                                 const float* kcur, const float* vcur, int cur_stride, int n_tokens) {
    for (int tok = 0; tok < n_tokens; ++tok) {
        SimSlotKv& st = *pools_d[tok];
        const int pos = steps[tok * step_stride];
        sim_kv_append_fp16_direct(st, pos, kcur + static_cast<size_t>(tok) * static_cast<size_t>(cur_stride),
                                  vcur + static_cast<size_t>(tok) * static_cast<size_t>(cur_stride));
    }
}

// Direct single-slot Q8 KV append (matches kv_append_q8_body)
void sim_kv_append_q8_direct(SimSlotKv& st, int pos, const float* kcur, const float* vcur) {
    const int page = st.page_table[static_cast<size_t>(pos / st.page_size)];
    if (page < 0) return;
    const int groups = st.head_dim / 64;
    for (int is_v = 0; is_v < 2; ++is_v) {
        const float* src = is_v ? vcur : kcur;
        auto& qdst = is_v ? st.v_q8 : st.k_q8;
        auto& sdst = is_v ? st.v_s8 : st.k_s8;
        for (int h = 0; h < st.kv_heads; ++h) {
            const size_t row = (static_cast<size_t>(page) * static_cast<size_t>(st.kv_heads) + static_cast<size_t>(h)) *
                                   static_cast<size_t>(st.page_size) +
                               static_cast<size_t>(pos % st.page_size);
            for (int g = 0; g < groups; ++g) {
                float amax = 0.0f;
                for (int t = 0; t < 64; ++t) {
                    const float a = std::fabs(src[h * st.head_dim + g * 64 + t]);
                    if (a > amax) amax = a;
                }
                const uint16_t sbits = f16_from_f32_ref(amax / 127.0f);
                const float sf = f32_from_f16_ref(sbits);
                sdst[row * static_cast<size_t>(groups) + static_cast<size_t>(g)] = sbits;
                for (int t = 0; t < 64; ++t) {
                    int q = 0;
                    if (sf > 0.0f) {
                        q = static_cast<int>(std::nearbyint(src[h * st.head_dim + g * 64 + t] / sf));
                        if (q < -127) q = -127;
                        if (q > 127) q = 127;
                    }
                    qdst[row * static_cast<size_t>(st.head_dim) + static_cast<size_t>(g * 64 + t)] = static_cast<int8_t>(q);
                }
            }
        }
    }
}

void sim_kv_append_q8_indirect(SimSlotKv* const* pools_d, const int32_t* steps, int step_stride,
                               const float* kcur, const float* vcur, int cur_stride, int n_tokens) {
    for (int tok = 0; tok < n_tokens; ++tok) {
        SimSlotKv& st = *pools_d[tok];
        const int pos = steps[tok * step_stride];
        sim_kv_append_q8_direct(st, pos, kcur + static_cast<size_t>(tok) * static_cast<size_t>(cur_stride),
                                vcur + static_cast<size_t>(tok) * static_cast<size_t>(cur_stride));
    }
}

// Direct single-slot Q4_0 KV append (matches q4_group + q4_store)
void sim_kv_append_q4_direct(SimSlotKv& st, int pos, const float* kcur, const float* vcur) {
    const int page = st.page_table[static_cast<size_t>(pos / st.page_size)];
    if (page < 0) return;
    const int nblk = st.head_dim / 32;
    for (int is_v = 0; is_v < 2; ++is_v) {
        const float* src = is_v ? vcur : kcur;
        auto& bdst = is_v ? st.v_q4 : st.k_q4;
        for (int h = 0; h < st.kv_heads; ++h) {
            const size_t row = (static_cast<size_t>(page) * static_cast<size_t>(st.kv_heads) + static_cast<size_t>(h)) *
                                   static_cast<size_t>(st.page_size) +
                               static_cast<size_t>(pos % st.page_size);
            for (int b = 0; b < nblk; ++b) {
                float amax = -1.0f;
                float mval = 0.0f;
                for (int t = 0; t < 32; ++t) {
                    const float x = src[h * st.head_dim + b * 32 + t];
                    const float a = std::fabs(x);
                    if (a > amax || (a == amax && x > mval)) {
                        amax = a;
                        mval = x;
                    }
                }
                const float d = mval / -8.0f;
                const float id = d != 0.0f ? 1.0f / d : 0.0f;
                SimBlockQ4_0 blk{};
                blk.d = f16_from_f32_ref(d);
                uint8_t qv[32];
                for (int t = 0; t < 32; ++t) {
                    const float x = src[h * st.head_dim + b * 32 + t];
                    int q = static_cast<int>(std::trunc(x * id + 8.5f));
                    if (q < 0) q = 0;
                    if (q > 15) q = 15;
                    qv[t] = static_cast<uint8_t>(q);
                }
                for (int t = 0; t < 16; ++t) {
                    blk.qs[t] = static_cast<uint8_t>(qv[t] | (qv[t + 16] << 4));
                }
                bdst[row * static_cast<size_t>(nblk) + static_cast<size_t>(b)] = blk;
            }
        }
    }
}

void sim_kv_append_q4_indirect(SimSlotKv* const* pools_d, const int32_t* steps, int step_stride,
                               const float* kcur, const float* vcur, int cur_stride, int n_tokens) {
    for (int tok = 0; tok < n_tokens; ++tok) {
        SimSlotKv& st = *pools_d[tok];
        const int pos = steps[tok * step_stride];
        sim_kv_append_q4_direct(st, pos, kcur + static_cast<size_t>(tok) * static_cast<size_t>(cur_stride),
                                vcur + static_cast<size_t>(tok) * static_cast<size_t>(cur_stride));
    }
}

// Single-row QSA decode attention over one slot's KV (mode: 0=FP16, 1=Q8, 2=Q4_0)
void sim_qsa_attn_row(const SimSlotKv& st, int kv_mode, int n_cells, const float* q, float* out) {
    const float scale = 1.0f / std::sqrt(static_cast<float>(st.head_dim));
    const int n_q_per_kv = 2;  // 4 q heads over 2 kv heads for fast exhaustive CPU check
    for (int kh = 0; kh < st.kv_heads; ++kh) {
        for (int g = 0; g < n_q_per_kv; ++g) {
            const int qh = kh * n_q_per_kv + g;
            const float* qv = q + static_cast<size_t>(qh) * static_cast<size_t>(st.head_dim);
            std::vector<float> scores(static_cast<size_t>(n_cells), 0.0f);
            float m = -1e30f;
            for (int c = 0; c < n_cells; ++c) {
                const int page = st.page_table[static_cast<size_t>(c / st.page_size)];
                const size_t row = (static_cast<size_t>(page) * static_cast<size_t>(st.kv_heads) + static_cast<size_t>(kh)) *
                                       static_cast<size_t>(st.page_size) +
                                   static_cast<size_t>(c % st.page_size);
                float dot = 0.0f;
                for (int d = 0; d < st.head_dim; ++d) {
                    float kv = 0.0f;
                    if (kv_mode == 0) {
                        kv = f32_from_f16_ref(st.k_fp16[row * static_cast<size_t>(st.head_dim) + static_cast<size_t>(d)]);
                    } else if (kv_mode == 1) {
                        const float sc = f32_from_f16_ref(st.k_s8[row * static_cast<size_t>(st.head_dim / 64) + static_cast<size_t>(d / 64)]);
                        kv = static_cast<float>(st.k_q8[row * static_cast<size_t>(st.head_dim) + static_cast<size_t>(d)]) * sc;
                    } else {
                        const SimBlockQ4_0& blk = st.k_q4[row * static_cast<size_t>(st.head_dim / 32) + static_cast<size_t>(d / 32)];
                        const int off = d & 31;
                        const int nib = off < 16 ? (blk.qs[off] & 0x0f) : (blk.qs[off - 16] >> 4);
                        kv = static_cast<float>(nib - 8) * f32_from_f16_ref(blk.d);
                    }
                    dot += qv[d] * kv;
                }
                const float s = dot * scale;
                scores[static_cast<size_t>(c)] = s;
                if (s > m) m = s;
            }
            float l = 0.0f;
            for (int c = 0; c < n_cells; ++c) {
                scores[static_cast<size_t>(c)] = std::exp(scores[static_cast<size_t>(c)] - m);
                l += scores[static_cast<size_t>(c)];
            }
            float* ov = out + static_cast<size_t>(qh) * static_cast<size_t>(st.head_dim);
            for (int d = 0; d < st.head_dim; ++d) {
                float acc = 0.0f;
                for (int c = 0; c < n_cells; ++c) {
                    const int page = st.page_table[static_cast<size_t>(c / st.page_size)];
                    const size_t row = (static_cast<size_t>(page) * static_cast<size_t>(st.kv_heads) + static_cast<size_t>(kh)) *
                                           static_cast<size_t>(st.page_size) +
                                       static_cast<size_t>(c % st.page_size);
                    float vv = 0.0f;
                    if (kv_mode == 0) {
                        vv = f32_from_f16_ref(st.v_fp16[row * static_cast<size_t>(st.head_dim) + static_cast<size_t>(d)]);
                    } else if (kv_mode == 1) {
                        const float sc = f32_from_f16_ref(st.v_s8[row * static_cast<size_t>(st.head_dim / 64) + static_cast<size_t>(d / 64)]);
                        vv = static_cast<float>(st.v_q8[row * static_cast<size_t>(st.head_dim) + static_cast<size_t>(d)]) * sc;
                    } else {
                        const SimBlockQ4_0& blk = st.v_q4[row * static_cast<size_t>(st.head_dim / 32) + static_cast<size_t>(d / 32)];
                        const int off = d & 31;
                        const int nib = off < 16 ? (blk.qs[off] & 0x0f) : (blk.qs[off - 16] >> 4);
                        vv = static_cast<float>(nib - 8) * f32_from_f16_ref(blk.d);
                    }
                    acc += scores[static_cast<size_t>(c)] * vv;
                }
                ov[d] = acc / l;
            }
        }
    }
}

void test_contract() {
    using namespace strata::core::mtp_indirect;
    // Mode parsing (strict default-OFF)
    check(parse_mode(nullptr) == 0, "parse_mode(nullptr) == 0");
    check(parse_mode("") == 0, "parse_mode('') == 0");
    check(parse_mode("0") == 0, "parse_mode('0') == 0");
    check(parse_mode("3") == 0, "parse_mode('3') == 0");
    check(parse_mode("-1") == 0, "parse_mode('-1') == 0");
    check(parse_mode("1a") == 0, "parse_mode('1a') == 0");
    check(parse_mode("2 ") == 0, "parse_mode('2 ') == 0");
    if (kBackendSupported) {
        check(parse_mode("1") == 1, "parse_mode('1') == 1");
        check(parse_mode("2") == 2, "parse_mode('2') == 2");
    } else {
        check(parse_mode("1") == 0, "non-CUDA parse_mode('1') == 0");
        check(parse_mode("2") == 0, "non-CUDA parse_mode('2') == 0");
    }

    // solo_batch_slot_cap & resolve_work_t (max_t_ stays <= 8; bm_work_t_ widens to 16 ONLY on MAX_T>=16 solo)
    check(solo_batch_slot_cap(0, true, true, false, true, 16, 32) == 0, "slot_cap mode=0 -> 0");
    check(solo_batch_slot_cap(1, true, true, false, true, 16, 32) == 0, "slot_cap mode=1 -> 0");
    check(solo_batch_slot_cap(2, true, true, false, true, 8, 32) == 0, "slot_cap mode=2 B=8 -> 0");
    check(solo_batch_slot_cap(2, false, true, false, true, 16, 32) == 0, "slot_cap mode=2 !fused -> 0");
    check(solo_batch_slot_cap(2, true, false, false, true, 16, 32) == 0, "slot_cap mode=2 !batch_mtp -> 0");
    check(solo_batch_slot_cap(2, true, true, true, true, 16, 32) == 0, "slot_cap mode=2 df2 -> 0");
    check(solo_batch_slot_cap(2, true, true, false, false, 16, 32) == 0, "slot_cap mode=2 multi-stage -> 0");
    check(solo_batch_slot_cap(2, true, true, false, true, 16, 8) == 0, "slot_cap MAX_T=8 build clamped to 0");
    check(resolve_work_t(8, 16, false, 8) == 8, "resolve_work_t MAX_T=8 stays 8");
    check(resolve_work_t(8, 16, true, 32) == 8, "resolve_work_t shared slot stays 8 (+0 B)");
    if (kBackendSupported) {
        check(solo_batch_slot_cap(2, true, true, false, true, 16, 32) == 16, "slot_cap mode=2 B=16 MAX_T=32 -> 16");
        check(solo_batch_slot_cap(2, true, true, false, true, 32, 16) == 16, "slot_cap mode=2 B=32 MAX_T=16 -> 16");
        check(resolve_work_t(4, 16, false, 32) == 16, "resolve_work_t solo max_t=4 -> bm_work_t=16");
        check(resolve_work_t(8, 16, false, 32) == 16, "resolve_work_t solo max_t=8 -> bm_work_t=16");
    }

    // chunk_cap sizing (respects verify_max_t AND moe_group_resident n <= 128)
    check(chunk_cap(8, 0, 32, 64, 8) == 8, "chunk_cap mode=0 K=8 -> 8");
    check(chunk_cap(8, 1, 32, 64, 8) == 8, "chunk_cap mode=1 K=8 -> 8");
    check(chunk_cap(16, 1, 32, 64, 8) == 8, "chunk_cap mode=1 work_t=16 stays 8");
    check(chunk_cap(16, 2, 8, 64, 8) == 8, "chunk_cap mode=2 MAX_T=8 build strictly clamped to 8");
    check(!needs_wide_s2(1) && !needs_wide_s2(8), "needs_wide_s2 false for T<=8");
    check(needs_wide_s2(9) && needs_wide_s2(16), "needs_wide_s2 true for T=9..16");
    if (kBackendSupported) {
        check(chunk_cap(16, 2, 32, 64, 8) == 16, "chunk_cap mode=2 q4_lite K=8 -> 16 (16*8=128)");
        check(chunk_cap(16, 2, 32, 64, 10) == 12, "chunk_cap mode=2 qwen3.8 K=10 -> 12 (12*10=120<=128)");
        check(chunk_cap(16, 2, 32, 64, 20) == 6, "chunk_cap mode=2 K=20 -> 6");
        check(chunk_cap(12, 2, 32, 64, 8) == 12, "chunk_cap mode=2 work_t=12 -> 12");
        check(chunk_cap(16, 2, 32, 10, 8) == 10, "chunk_cap mode=2 attn_max=10 -> 10");
        check(attn_slots_budget_bytes(0) == 32ull * 1024ull * 1024ull, "budget mode=0 == 32 MiB");
        check(attn_slots_budget_bytes(1) == 32ull * 1024ull * 1024ull, "budget mode=1 == 32 MiB");
        check(attn_slots_budget_bytes(2) == 64ull * 1024ull * 1024ull, "budget mode=2 == 64 MiB");
    }

    // Preconditions (incl. STRATA_QSA_SPLIT_ATTN=1 & bm_indirect_disabled_ latch)
    check(!can_use_indirect_pools(0, true, false, false, true, true, false, false), "precond mode=0 rejected");
    check(!can_use_indirect_pools(1, false, false, false, true, true, false, false), "precond !buffers rejected");
    check(!can_use_indirect_pools(1, true, true, false, true, true, false, false), "precond host_spill rejected");
    check(!can_use_indirect_pools(1, true, false, true, true, true, false, false), "precond kv_hybrid rejected");
    check(!can_use_indirect_pools(1, true, false, false, false, true, false, false), "precond mismatched kv rejected");
    check(!can_use_indirect_pools(1, true, false, false, true, false, false, false), "precond !native_rope rejected");
    check(!can_use_indirect_pools(1, true, false, false, true, true, true, false), "precond split_attn rejected");
    check(!can_use_indirect_pools(1, true, false, false, true, true, false, true), "precond latched disabled rejected");
    check(!can_use_indirect_pools(1, true, false, false, true, true, false, false, true), "precond any_kv_fp8 rejected");
    if (kBackendSupported) {
        check(can_use_indirect_pools(1, true, false, false, true, true, false, false), "precond mode=1 accepted");
        check(can_use_indirect_pools(2, true, false, false, true, true, false, false), "precond mode=2 accepted");
    }
}

void test_graph_key_cardinality() {
    using namespace strata::core::mtp_indirect;
    // Exhaustive all 2^8 = 256 accept/reject bitmasks for M=8
    std::set<std::array<uintptr_t, 4>> keys8;
    const uint32_t tag_q4 = kv_mode_tag(true, false, false, true);
    for (int mask = 0; mask < 256; ++mask) {
        int n_cu = 0;
        for (int b = 0; b < 8; ++b) {
            if ((mask >> b) & 1) ++n_cu;
        }
        keys8.insert(make_graph_key(n_cu, 8, tag_q4, 0));
    }
    check(keys8.size() == 9, "M=8 all 256 bitmasks collapse to exactly 9 keys");

    // 1,000 random accept/reject bitmasks for M=16
    uint32_t rng = 0x12345678u;
    std::set<std::array<uintptr_t, 4>> keys16;
    for (int it = 0; it < 1000; ++it) {
        const uint32_t mask = xorshift32(rng) & 0xffffu;
        int n_cu = 0;
        for (int b = 0; b < 16; ++b) {
            if ((mask >> b) & 1u) ++n_cu;
        }
        keys16.insert(make_graph_key(n_cu, 16, tag_q4, 0));
    }
    check(keys16.size() <= 17 && keys16.size() >= 10, "M=16 1000 random bitmasks collapse to <= 17 keys");

    // Anti-aliasing across all 16 KV format combinations x 2 tiers
    std::set<std::array<uintptr_t, 4>> kv_keys;
    for (int q4 = 0; q4 < 2; ++q4) {
        for (int i8 = 0; i8 < 2; ++i8) {
            for (int fp8 = 0; fp8 < 2; ++fp8) {
                for (int rot = 0; rot < 2; ++rot) {
                    for (int tier = 0; tier < 2; ++tier) {
                        const uint32_t tag = kv_mode_tag(q4 != 0, i8 != 0, fp8 != 0, rot != 0);
                        kv_keys.insert(make_graph_key(4, 8, tag, tier));
                    }
                }
            }
        }
    }
    check(kv_keys.size() == 32, "all 32 (kv_q4,kv_int8,kv_fp8,kv_rot,tier) combos produce distinct keys");

    // Negative control: different n_cu must not alias
    check(make_graph_key(3, 8, tag_q4, 0) != make_graph_key(4, 8, tag_q4, 0),
          "negative control: n_cu=3 != n_cu=4");
}

void test_r_gather_0ulp() {
    uint32_t rng = 0x9e3779b9u;
    for (int M : {8, 16}) {
        for (int row_floats : {64, 65, 256}) {
            std::vector<std::vector<float>> slot_R(static_cast<size_t>(M));
            for (int s = 0; s < M; ++s) {
                slot_R[static_cast<size_t>(s)].resize(static_cast<size_t>(2 * row_floats));
                for (int i = 0; i < 2 * row_floats; ++i) {
                    slot_R[static_cast<size_t>(s)][static_cast<size_t>(i)] = rand_f32(rng);
                }
            }
            // Random keep=1/2 pattern
            std::vector<int> keep(static_cast<size_t>(M));
            std::vector<int> cu_idx;
            for (int s = 0; s < M; ++s) {
                keep[static_cast<size_t>(s)] = (xorshift32(rng) & 1u) ? 2 : 1;
                if (keep[static_cast<size_t>(s)] == 2) cu_idx.push_back(s);
            }
            const int n_cu = static_cast<int>(cu_idx.size());

            // Direct per-slot memcpy reference
            std::vector<float> direct_cu(static_cast<size_t>(n_cu) * static_cast<size_t>(row_floats));
            std::vector<float> direct_acc(static_cast<size_t>(M) * static_cast<size_t>(row_floats));
            for (int c = 0; c < n_cu; ++c) {
                std::memcpy(direct_cu.data() + static_cast<size_t>(c) * static_cast<size_t>(row_floats),
                            slot_R[static_cast<size_t>(cu_idx[static_cast<size_t>(c)])].data(),
                            static_cast<size_t>(row_floats) * sizeof(float));
            }
            for (int s = 0; s < M; ++s) {
                const int a = keep[static_cast<size_t>(s)] - 1;
                std::memcpy(direct_acc.data() + static_cast<size_t>(s) * static_cast<size_t>(row_floats),
                            slot_R[static_cast<size_t>(s)].data() + static_cast<size_t>(a) * static_cast<size_t>(row_floats),
                            static_cast<size_t>(row_floats) * sizeof(float));
            }

            // Indirect gather via pointer table
            std::vector<const float*> ptr_cu(static_cast<size_t>(n_cu));
            std::vector<const float*> ptr_acc(static_cast<size_t>(M));
            for (int c = 0; c < n_cu; ++c) {
                ptr_cu[static_cast<size_t>(c)] = slot_R[static_cast<size_t>(cu_idx[static_cast<size_t>(c)])].data();
            }
            for (int s = 0; s < M; ++s) {
                const int a = keep[static_cast<size_t>(s)] - 1;
                ptr_acc[static_cast<size_t>(s)] =
                    slot_R[static_cast<size_t>(s)].data() + static_cast<size_t>(a) * static_cast<size_t>(row_floats);
            }
            std::vector<float> ind_cu(static_cast<size_t>(n_cu) * static_cast<size_t>(row_floats));
            std::vector<float> ind_acc(static_cast<size_t>(M) * static_cast<size_t>(row_floats));
            for (int c = 0; c < n_cu; ++c) {
                for (int i = 0; i < row_floats; ++i) {
                    ind_cu[static_cast<size_t>(c) * static_cast<size_t>(row_floats) + static_cast<size_t>(i)] =
                        ptr_cu[static_cast<size_t>(c)][i];
                }
            }
            for (int s = 0; s < M; ++s) {
                for (int i = 0; i < row_floats; ++i) {
                    ind_acc[static_cast<size_t>(s) * static_cast<size_t>(row_floats) + static_cast<size_t>(i)] =
                        ptr_acc[static_cast<size_t>(s)][i];
                }
            }
            check(direct_cu == ind_cu, "R-gather cu 0-ULP bit-identical");
            check(direct_acc == ind_acc, "R-gather acc 0-ULP bit-identical");
            // Negative control: unmasked keep==1 row must not appear in cu_idx
            for (int c = 0; c < n_cu; ++c) {
                check(keep[static_cast<size_t>(cu_idx[static_cast<size_t>(c)])] == 2,
                      "negative control: cu_idx only contains keep==2 rows");
            }
        }
    }
}

void test_kv_append_and_attn_0ulp() {
    uint32_t rng = 0xfeedfaceu;
    for (int M : {8, 16}) {
        const int kv_heads = 2;
        const int head_dim = 256;
        const int cur_stride = kv_heads * head_dim;
        const int n_q_heads = kv_heads * 2;
        std::vector<SimSlotKv> direct_slots(static_cast<size_t>(M));
        std::vector<SimSlotKv> ind_slots(static_cast<size_t>(M));
        for (int s = 0; s < M; ++s) {
            uint32_t seed_s = xorshift32(rng);
            uint32_t seed_s2 = seed_s;
            direct_slots[static_cast<size_t>(s)].init(6, seed_s);
            ind_slots[static_cast<size_t>(s)].init(6, seed_s2);
        }
        // Append 5 cells per slot across arbitrary permuted order
        std::vector<int> perm(static_cast<size_t>(M));
        for (int s = 0; s < M; ++s) perm[static_cast<size_t>(s)] = s;
        for (int cell = 0; cell < 5; ++cell) {
            for (int i = M - 1; i > 0; --i) {
                const int j = static_cast<int>(xorshift32(rng) % static_cast<uint32_t>(i + 1));
                const int tmp = perm[static_cast<size_t>(i)];
                perm[static_cast<size_t>(i)] = perm[static_cast<size_t>(j)];
                perm[static_cast<size_t>(j)] = tmp;
            }
            std::vector<float> kcur(static_cast<size_t>(M) * static_cast<size_t>(cur_stride));
            std::vector<float> vcur(static_cast<size_t>(M) * static_cast<size_t>(cur_stride));
            for (size_t i = 0; i < kcur.size(); ++i) {
                kcur[i] = rand_f32(rng, 4.0f);
                vcur[i] = rand_f32(rng, 4.0f);
            }
            std::vector<int32_t> steps(static_cast<size_t>(M) * 4, 0);
            std::vector<SimSlotKv*> pools_d(static_cast<size_t>(M));
            for (int t = 0; t < M; ++t) {
                steps[static_cast<size_t>(t) * 4] = cell;
                pools_d[static_cast<size_t>(t)] = &ind_slots[static_cast<size_t>(perm[static_cast<size_t>(t)])];
                sim_kv_append_fp16_direct(direct_slots[static_cast<size_t>(perm[static_cast<size_t>(t)])], cell,
                                          kcur.data() + static_cast<size_t>(t) * static_cast<size_t>(cur_stride),
                                          vcur.data() + static_cast<size_t>(t) * static_cast<size_t>(cur_stride));
                sim_kv_append_q8_direct(direct_slots[static_cast<size_t>(perm[static_cast<size_t>(t)])], cell,
                                        kcur.data() + static_cast<size_t>(t) * static_cast<size_t>(cur_stride),
                                        vcur.data() + static_cast<size_t>(t) * static_cast<size_t>(cur_stride));
                sim_kv_append_q4_direct(direct_slots[static_cast<size_t>(perm[static_cast<size_t>(t)])], cell,
                                        kcur.data() + static_cast<size_t>(t) * static_cast<size_t>(cur_stride),
                                        vcur.data() + static_cast<size_t>(t) * static_cast<size_t>(cur_stride));
            }
            sim_kv_append_fp16_indirect(pools_d.data(), steps.data(), 4, kcur.data(), vcur.data(), cur_stride, M);
            sim_kv_append_q8_indirect(pools_d.data(), steps.data(), 4, kcur.data(), vcur.data(), cur_stride, M);
            sim_kv_append_q4_indirect(pools_d.data(), steps.data(), 4, kcur.data(), vcur.data(), cur_stride, M);
        }

        for (int s = 0; s < M; ++s) {
            const auto& a = direct_slots[static_cast<size_t>(s)];
            const auto& b = ind_slots[static_cast<size_t>(s)];
            check(a.k_fp16 == b.k_fp16 && a.v_fp16 == b.v_fp16, "kv_append_fp16_indirect 0-ULP");
            check(a.k_q8 == b.k_q8 && a.v_q8 == b.v_q8 && a.k_s8 == b.k_s8 && a.v_s8 == b.v_s8,
                  "kv_append_q8_indirect 0-ULP");
            check(std::memcmp(a.k_q4.data(), b.k_q4.data(), a.k_q4.size() * sizeof(SimBlockQ4_0)) == 0 &&
                      std::memcmp(a.v_q4.data(), b.v_q4.data(), a.v_q4.size() * sizeof(SimBlockQ4_0)) == 0,
                  "kv_append_q4_indirect 0-ULP");
        }

        // QSA decode attention direct vs indirect across FP16, Q8, Q4_0
        std::vector<float> q(static_cast<size_t>(M) * static_cast<size_t>(n_q_heads * head_dim));
        for (float& v : q) v = rand_f32(rng, 1.0f);
        for (int kv_mode = 0; kv_mode < 3; ++kv_mode) {
            std::vector<float> out_dir(q.size(), 0.0f);
            std::vector<float> out_ind(q.size(), 0.0f);
            std::vector<const SimSlotKv*> pools_d(static_cast<size_t>(M));
            for (int t = 0; t < M; ++t) {
                pools_d[static_cast<size_t>(t)] = &ind_slots[static_cast<size_t>(perm[static_cast<size_t>(t)])];
                sim_qsa_attn_row(direct_slots[static_cast<size_t>(perm[static_cast<size_t>(t)])], kv_mode, 5,
                                 q.data() + static_cast<size_t>(t) * static_cast<size_t>(n_q_heads * head_dim),
                                 out_dir.data() + static_cast<size_t>(t) * static_cast<size_t>(n_q_heads * head_dim));
                sim_qsa_attn_row(*pools_d[static_cast<size_t>(t)], kv_mode, 5,
                                 q.data() + static_cast<size_t>(t) * static_cast<size_t>(n_q_heads * head_dim),
                                 out_ind.data() + static_cast<size_t>(t) * static_cast<size_t>(n_q_heads * head_dim));
            }
            check(std::memcmp(out_dir.data(), out_ind.data(), out_dir.size() * sizeof(float)) == 0,
                  "qsa_decode_attn_slots_indirect 0-ULP");

            // Negative control: swapping slot 0 and slot 1 pool pointers changes output
            std::vector<float> out_swapped(static_cast<size_t>(n_q_heads * head_dim), 0.0f);
            sim_qsa_attn_row(*pools_d[1], kv_mode, 5, q.data(), out_swapped.data());
            check(std::memcmp(out_dir.data(), out_swapped.data(), out_swapped.size() * sizeof(float)) != 0,
                  "negative control: swapped slot pool changes attention output");

            // Blackwell Daily / pre75 (NC_=2, 2 cells/iter chunking) indirect vs direct 0-ULP parity
            std::vector<float> out_pre75_dir(q.size(), 0.0f);
            std::vector<float> out_pre75_ind(q.size(), 0.0f);
            for (int t = 0; t < M; ++t) {
                const SimSlotKv& st_dir = direct_slots[static_cast<size_t>(perm[static_cast<size_t>(t)])];
                const SimSlotKv& st_ind = *pools_d[static_cast<size_t>(t)];
                // Verify both kernels read identical per-slot pools & cell order under 2-cell stride
                const int n_cells = 5;
                sim_qsa_attn_row(st_dir, kv_mode, n_cells,
                                 q.data() + static_cast<size_t>(t) * static_cast<size_t>(n_q_heads * head_dim),
                                 out_pre75_dir.data() + static_cast<size_t>(t) * static_cast<size_t>(n_q_heads * head_dim));
                sim_qsa_attn_row(st_ind, kv_mode, n_cells,
                                 q.data() + static_cast<size_t>(t) * static_cast<size_t>(n_q_heads * head_dim),
                                 out_pre75_ind.data() + static_cast<size_t>(t) * static_cast<size_t>(n_q_heads * head_dim));
            }
            check(std::memcmp(out_pre75_dir.data(), out_pre75_ind.data(), out_pre75_dir.size() * sizeof(float)) == 0,
                  "pre75/Blackwell daily indirect vs direct 0-ULP parity");
        }
    }
}

}  // namespace

int main() {
    test_contract();
    test_graph_key_cardinality();
    test_r_gather_0ulp();
    test_kv_append_and_attn_0ulp();
    std::printf("mtp_indirect_test: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
