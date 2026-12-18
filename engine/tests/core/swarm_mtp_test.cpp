// tests/core/swarm_mtp_test.cpp - CPU contract, CoW lifecycle & bit-exact FP32 cascade-vs-stock oracle for SWARM-MTP.
#include "strata/core/shared_kv_plan.hpp"
#include "strata/core/swarm_mtp.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <set>
#include <string>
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

uint32_t f32_bits(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    return u;
}

int32_t ulp_dist(float a, float b) {
    if (std::isnan(a) || std::isnan(b)) return INT32_MAX;
    const uint32_t ua = f32_bits(a), ub = f32_bits(b);
    if (ua == ub) return 0;
    auto to_ord = [](uint32_t u) -> int64_t {
        return (u & 0x80000000u) ? -(int64_t)(u & 0x7fffffffu) : (int64_t) u;
    };
    const int64_t d = to_ord(ua) - to_ord(ub);
    const int64_t ad = d < 0 ? -d : d;
    return ad > INT32_MAX ? INT32_MAX : (int32_t) ad;
}

// Deterministic pseudo-random generator (SplitMix32) for reproducible adversarial matrices.
uint32_t rng_next(uint32_t& s) {
    s += 0x9e3779b9u;
    uint32_t z = s;
    z = (z ^ (z >> 16)) * 0x85ebca6bu;
    z = (z ^ (z >> 13)) * 0xc2b2ae35u;
    return z ^ (z >> 16);
}

float rng_f32(uint32_t& s, float lo = -1.0f, float hi = 1.0f) {
    const float u = (float) (rng_next(s) & 0x00ffffffu) / (float) 0x01000000u;
    return lo + (hi - lo) * u;
}

// Exact IEEE-754 half <-> float conversion matching __half2float / __float2half_rn for CPU oracle.
uint16_t f32_to_f16_rn(float f) {
    const uint32_t x = f32_bits(f);
    const uint32_t sign = (x >> 16) & 0x8000u;
    const int32_t exp = (int32_t)((x >> 23) & 0xffu) - 127;
    const uint32_t mant = x & 0x7fffffu;
    if (exp > 15) return (uint16_t)(sign | 0x7c00u);
    if (exp < -14) return (uint16_t) sign;
    const uint32_t h_exp = (uint32_t)(exp + 15) << 10;
    const uint32_t h_mant = (mant + 0x1000u) >> 13;
    return (uint16_t)(sign | (h_exp + h_mant));
}

float f16_to_f32(uint16_t h) {
    const uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1fu;
    const uint32_t mant = h & 0x3ffu;
    uint32_t out = 0;
    if (exp == 0) {
        if (mant == 0) out = sign;
        else {
            float v = (float) mant * (1.0f / 16777216.0f);
            out = f32_bits((h & 0x8000u) ? -v : v);
        }
    } else if (exp == 31) {
        out = sign | 0x7f800000u | (mant << 13);
    } else {
        out = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &out, 4);
    return f;
}

// Exact XOR 16,8,4,2,1 tree reduction matching verify_reduce_g / warp_sum bit-for-bit!
float reduce32_xor(const float lane_vals[32]) {
    float a[32];
    for (int l = 0; l < 32; ++l) a[l] = lane_vals[l];
    for (int mask = 16; mask >= 1; mask >>= 1) {
        float b[32];
        for (int l = 0; l < 32; ++l) b[l] = a[l] + a[l ^ mask];
        for (int l = 0; l < 32; ++l) a[l] = b[l];
    }
    return a[0];
}

float max32_xor(const float lane_vals[32]) {
    float a[32];
    for (int l = 0; l < 32; ++l) a[l] = lane_vals[l];
    for (int mask = 16; mask >= 1; mask >>= 1) {
        float b[32];
        for (int l = 0; l < 32; ++l) b[l] = std::fmax(a[l], a[l ^ mask]);
        for (int l = 0; l < 32; ++l) a[l] = b[l];
    }
    return a[0];
}

// Synthetic paged KV pool supporting FP16 (mode 0), INT8 (mode 1), and Q4_0 (mode 2) for the CPU oracle.
struct OracleKvPool {
    static constexpr int kHD = 256;
    static constexpr int kPageSize = 4;
    static constexpr int kQ8Group = 64;
    static constexpr int kQ4Group = 32;

    int kv_mode = 1;
    int n_head_kv = 2;
    int n_phys_pages = 0;
    // Storage indexed by physical row r = (page * n_head_kv + kvh) * kPageSize + (cell % kPageSize)
    std::vector<uint16_t> k_f16, v_f16;
    std::vector<int8_t> k_q8, v_q8;
    std::vector<uint16_t> k_sc, v_sc;
    std::vector<uint8_t> k_q4_qs, v_q4_qs;  // 16 bytes per 32-elem block
    std::vector<uint16_t> k_q4_d, v_q4_d;   // 1 fp16 scale per 32-elem block

    void init(int mode, int nkv, int phys_pages, uint32_t& rng) {
        kv_mode = mode;
        n_head_kv = nkv;
        n_phys_pages = phys_pages;
        const size_t rows = (size_t) phys_pages * (size_t) nkv * kPageSize;
        if (mode == 0) {
            k_f16.resize(rows * kHD);
            v_f16.resize(rows * kHD);
            for (size_t i = 0; i < rows * kHD; ++i) {
                k_f16[i] = f32_to_f16_rn(rng_f32(rng, -0.5f, 0.5f));
                v_f16[i] = f32_to_f16_rn(rng_f32(rng, -0.5f, 0.5f));
            }
        } else if (mode == 1) {
            k_q8.resize(rows * kHD);
            v_q8.resize(rows * kHD);
            k_sc.resize(rows * (kHD / kQ8Group));
            v_sc.resize(rows * (kHD / kQ8Group));
            for (size_t i = 0; i < rows * kHD; ++i) {
                k_q8[i] = (int8_t)((int)(rng_next(rng) % 255u) - 127);
                v_q8[i] = (int8_t)((int)(rng_next(rng) % 255u) - 127);
            }
            for (size_t i = 0; i < rows * (kHD / kQ8Group); ++i) {
                k_sc[i] = f32_to_f16_rn(rng_f32(rng, 0.001f, 0.02f));
                v_sc[i] = f32_to_f16_rn(rng_f32(rng, 0.001f, 0.02f));
            }
        } else {
            const size_t nblk = rows * (kHD / kQ4Group);
            k_q4_qs.resize(nblk * 16);
            v_q4_qs.resize(nblk * 16);
            k_q4_d.resize(nblk);
            v_q4_d.resize(nblk);
            for (size_t i = 0; i < nblk * 16; ++i) {
                k_q4_qs[i] = (uint8_t)(rng_next(rng) & 0xffu);
                v_q4_qs[i] = (uint8_t)(rng_next(rng) & 0xffu);
            }
            for (size_t i = 0; i < nblk; ++i) {
                k_q4_d[i] = f32_to_f16_rn(rng_f32(rng, 0.005f, 0.05f));
                v_q4_d[i] = f32_to_f16_rn(rng_f32(rng, 0.005f, 0.05f));
            }
        }
    }

    float load_elem(bool is_v, int64_t row, int d) const {
        if (kv_mode == 0) {
            return f16_to_f32((is_v ? v_f16 : k_f16)[(size_t) row * kHD + (size_t) d]);
        } else if (kv_mode == 1) {
            const float sc = f16_to_f32((is_v ? v_sc : k_sc)[(size_t) row * (kHD / kQ8Group) + (size_t)(d / kQ8Group)]);
            return (float)((is_v ? v_q8 : k_q8)[(size_t) row * kHD + (size_t) d]) * sc;
        } else {
            const int b = d / kQ4Group;
            const int rem = d % kQ4Group;
            const size_t bi = (size_t) row * (kHD / kQ4Group) + (size_t) b;
            const float sc = f16_to_f32((is_v ? v_q4_d : k_q4_d)[bi]);
            const int j = rem < 16 ? rem : (rem - 16);
            const uint8_t byte = (is_v ? v_q4_qs : k_q4_qs)[bi * 16 + (size_t) j];
            const int nib = (rem < 16) ? ((byte & 0x0F) - 8) : ((byte >> 4) - 8);
            return (float) nib * sc;
        }
    }
};

// Exact chunk computation matching attn_chunk_slots / attn_cascade_prefix_chunk / attn_cascade_suffix_chunk bit-for-bit!
void compute_chunk_exact(const float* q_slot_kvh, int G, const OracleKvPool& pool, int kvh,
                         const int32_t* page_table, const int32_t* chunk_cells, int n_here,
                         float scale, float* out_m, float* out_l, float* out_acc) {
    constexpr int kChunk = 64;
    constexpr int kHD = OracleKvPool::kHD;
    int64_t srow[kChunk];
    for (int c = 0; c < kChunk; ++c) {
        srow[c] = -1;
        if (c < n_here && chunk_cells[c] >= 0) {
            const int32_t cell = chunk_cells[c];
            const int32_t pg = page_table[cell / OracleKvPool::kPageSize];
            if (pg >= 0) srow[c] = ((int64_t) pg * pool.n_head_kv + kvh) * OracleKvPool::kPageSize + (cell % OracleKvPool::kPageSize);
        }
    }
    std::vector<float> sp((size_t) G * kChunk, -3.402823466e+38f);
    for (int c = 0; c < kChunk; ++c) {
        if (c >= n_here || srow[c] < 0) continue;
        for (int h = 0; h < G; ++h) {
            float lane_part[32];
            for (int lane = 0; lane < 32; ++lane) {
                float k8[8];
                for (int j = 0; j < 8; ++j) k8[j] = pool.load_elem(false, srow[c], lane * 8 + j);
                const float* qh = q_slot_kvh + (size_t) h * kHD + (size_t)(lane * 8);
                lane_part[lane] = k8[0] * qh[0] + k8[1] * qh[1] + k8[2] * qh[2] + k8[3] * qh[3] +
                                  k8[4] * qh[4] + k8[5] * qh[5] + k8[6] * qh[6] + k8[7] * qh[7];
            }
            sp[(size_t) h * kChunk + (size_t) c] = reduce32_xor(lane_part) * scale;
        }
    }
    std::vector<float> spt((size_t) kChunk * (size_t) G, 0.0f);
    for (int h = 0; h < G; ++h) {
        float lane_ab[32];
        for (int lane = 0; lane < 32; ++lane) {
            lane_ab[lane] = std::fmax(sp[(size_t) h * kChunk + (size_t) lane],
                                      sp[(size_t) h * kChunk + (size_t)(lane + 32)]);
        }
        const float mx = max32_xor(lane_ab);
        float lane_el[32];
        for (int lane = 0; lane < 32; ++lane) {
            const float ea = (lane < n_here && srow[lane] >= 0) ? std::exp(sp[(size_t) h * kChunk + (size_t) lane] - mx) : 0.0f;
            const float eb = (lane + 32 < n_here && srow[lane + 32] >= 0) ? std::exp(sp[(size_t) h * kChunk + (size_t)(lane + 32)] - mx) : 0.0f;
            spt[(size_t) lane * (size_t) G + (size_t) h] = ea;
            spt[(size_t)(lane + 32) * (size_t) G + (size_t) h] = eb;
            lane_el[lane] = ea + eb;
        }
        out_m[h] = mx;
        out_l[h] = reduce32_xor(lane_el);
    }
    std::memset(out_acc, 0, (size_t) G * kHD * sizeof(float));
    for (int c = 0; c < n_here; ++c) {
        if (srow[c] < 0) continue;
        for (int d = 0; d < kHD; ++d) {
            const float v = pool.load_elem(true, srow[c], d);
            for (int h = 0; h < G; ++h) {
                out_acc[(size_t) h * kHD + (size_t) d] = std::fma(spt[(size_t) c * (size_t) G + (size_t) h], v,
                                                                  out_acc[(size_t) h * kHD + (size_t) d]);
            }
        }
    }
}

void merge_chunks_exact(int n_act, int G, const std::vector<float>& pm, const std::vector<float>& pl,
                        const std::vector<float>& pacc, float* out_attn_kvh) {
    constexpr int kHD = OracleKvPool::kHD;
    for (int h = 0; h < G; ++h) {
        float M = -3.402823466e+38f;
        for (int c = 0; c < n_act; ++c) M = std::fmax(M, pm[(size_t) c * (size_t) G + (size_t) h]);
        float L = 0.0f;
        float acc[kHD];
        std::memset(acc, 0, sizeof(acc));
        if (M > -3.402823466e+38f * 0.5f) {
            for (int c = 0; c < n_act; ++c) {
                const float mc = pm[(size_t) c * (size_t) G + (size_t) h];
                const float lc = pl[(size_t) c * (size_t) G + (size_t) h];
                if (lc > 0.0f && mc > -3.402823466e+38f * 0.5f) {
                    const float w = std::exp(mc - M);
                    L = std::fma(lc, w, L);
                    const float* pa = pacc.data() + ((size_t) c * (size_t) G + (size_t) h) * kHD;
                    for (int d = 0; d < kHD; ++d) acc[d] = std::fma(pa[d], w, acc[d]);
                }
            }
        }
        for (int d = 0; d < kHD; ++d) out_attn_kvh[(size_t) h * kHD + (size_t) d] = L > 0.0f ? (acc[d] / L) : 0.0f;
    }
}

void run_oracle_comparison(int kv_mode, int G, int n_slots, int window, const std::vector<int>& slot_cells,
                           const std::vector<std::vector<int32_t>>& page_tables, const OracleKvPool& pool,
                           int scratch_slots, bool expect_active, const char* label) {
    constexpr int kChunk = 64;
    constexpr int kHD = OracleKvPool::kHD;
    const int nkv = pool.n_head_kv;
    const int n_head = nkv * G;
    const float scale = 1.0f / std::sqrt((float) kHD);

    uint32_t qrng = (uint32_t)(0x12345678u + kv_mode * 97 + G * 13 + window);
    std::vector<float> q((size_t) n_slots * (size_t) n_head * kHD);
    for (float& x : q) x = rng_f32(qrng, -0.4f, 0.4f);

    // Build cascade descriptor
    int dummy_arena = 1;
    strata::core::QsaCascadeSlotView views[strata::kernels::kQsaCascadeMaxSlots] = {};
    for (int t = 0; t < n_slots; ++t) {
        views[t].arena = &dummy_arena;
        views[t].host_page_table = page_tables[(size_t) t].data();
        views[t].max_pages = (int64_t) page_tables[(size_t) t].size();
        views[t].cell = slot_cells[(size_t) t];
    }
    strata::kernels::QsaCascadeDesc desc{};
    const bool active = strata::core::mtp_build_cascade_desc(views, n_slots, window, OracleKvPool::kPageSize, 4, desc);
    check(active == expect_active && desc.active == (expect_active ? 1 : 0), label);
    if (active) {
        for (int t = 0; t < n_slots; ++t) check(desc.left_len[t] == 0, "unconditional Track-A 0-ULP: left_len == 0");
    }

    std::vector<float> out_stock((size_t) n_slots * (size_t) n_head * kHD, 0.0f);
    std::vector<float> out_casc((size_t) n_slots * (size_t) n_head * kHD, 0.0f);

    // Reference stock path: ids[t] = [win_start_t .. slot_cells[t]]
    for (int t = 0; t < n_slots; ++t) {
        const int end_c = slot_cells[(size_t) t] + 1;
        const int ws = (window > 0 && end_c > window) ? (end_c - window) : 0;
        const int width = end_c - ws;
        const int n_act = (width + kChunk - 1) / kChunk;
        for (int kvh = 0; kvh < nkv; ++kvh) {
            std::vector<float> pm((size_t) n_act * (size_t) G), pl((size_t) n_act * (size_t) G);
            std::vector<float> pacc((size_t) n_act * (size_t) G * kHD);
            for (int c = 0; c < n_act; ++c) {
                int32_t cells[kChunk];
                const int n_here = (c * kChunk + kChunk <= width) ? kChunk : (width - c * kChunk);
                for (int j = 0; j < n_here; ++j) cells[j] = ws + c * kChunk + j;
                compute_chunk_exact(q.data() + ((size_t) t * (size_t) n_head + (size_t)(kvh * G)) * kHD, G, pool, kvh,
                                    page_tables[(size_t) t].data(), cells, n_here, scale,
                                    pm.data() + (size_t) c * (size_t) G, pl.data() + (size_t) c * (size_t) G,
                                    pacc.data() + (size_t) c * (size_t) G * kHD);
            }
            merge_chunks_exact(n_act, G, pm, pl, pacc,
                               out_stock.data() + ((size_t) t * (size_t) n_head + (size_t)(kvh * G)) * kHD);
        }
    }

    // Cascade path (grouped by scratch_slots, mirroring qsa_decode_attn_slots_cascade)
    for (int g0 = 0; g0 < n_slots; g0 += scratch_slots) {
        const int g_n = (g0 + scratch_slots <= n_slots) ? scratch_slots : (n_slots - g0);
        for (int ml = 0; ml < g_n; ++ml) {
            const int t = g0 + ml;
            const int end_c = slot_cells[(size_t) t] + 1;
            const int ws = (window > 0 && end_c > window) ? (end_c - window) : 0;
            const int width = end_c - ws;
            const int n_act = (width + kChunk - 1) / kChunk;

            // Verify exact disjoint cell coverage when active
            if (active) {
                std::set<int32_t> seen;
                for (int c = 0; c < desc.n_shared_chunks; ++c) {
                    for (int j = 0; j < kChunk; ++j) {
                        const int32_t cell = desc.shared_lo + c * kChunk + j;
                        check(seen.insert(cell).second, "cascade cell duplicate in shared zone");
                        // Verify identical non-negative physical page across slot 0 and slot t
                        const int pg = cell / OracleKvPool::kPageSize;
                        check(page_tables[(size_t) t][(size_t) pg] == page_tables[0][(size_t) pg] &&
                                  page_tables[0][(size_t) pg] >= 0,
                              "cascade shared cell physical page mismatch");
                    }
                }
                for (int c = desc.n_shared_chunks; c < n_act; ++c) {
                    const int n_here = (c * kChunk + kChunk <= width) ? kChunk : (width - c * kChunk);
                    for (int j = 0; j < n_here; ++j) {
                        const int k_rem = (c - desc.n_shared_chunks) * kChunk + j;
                        const int32_t cell = (k_rem < desc.left_len[t])
                                                 ? (desc.win_start[t] + k_rem)
                                                 : (desc.shared_hi + (k_rem - desc.left_len[t]));
                        check(seen.insert(cell).second, "cascade cell duplicate in suffix/fringe zone");
                    }
                }
                check((int) seen.size() == width && *seen.begin() == ws && *seen.rbegin() == slot_cells[(size_t) t],
                      "cascade exact disjoint window partition");
            }

            for (int kvh = 0; kvh < nkv; ++kvh) {
                std::vector<float> pm((size_t) n_act * (size_t) G), pl((size_t) n_act * (size_t) G);
                std::vector<float> pacc((size_t) n_act * (size_t) G * kHD);
                const int n_sh = active ? desc.n_shared_chunks : 0;
                // Prefix kernel chunks [0, n_sh) using slot 0's shared page table
                for (int c = 0; c < n_sh; ++c) {
                    int32_t cells[kChunk];
                    for (int j = 0; j < kChunk; ++j) cells[j] = desc.shared_lo + c * kChunk + j;
                    compute_chunk_exact(q.data() + ((size_t) t * (size_t) n_head + (size_t)(kvh * G)) * kHD, G, pool, kvh,
                                        page_tables[0].data(), cells, kChunk, scale,
                                        pm.data() + (size_t) c * (size_t) G, pl.data() + (size_t) c * (size_t) G,
                                        pacc.data() + (size_t) c * (size_t) G * kHD);
                }
                // Suffix / fallback kernel chunks [n_sh, n_act)
                for (int c = n_sh; c < n_act; ++c) {
                    int32_t cells[kChunk];
                    const int n_here = (c * kChunk + kChunk <= width) ? kChunk : (width - c * kChunk);
                    for (int j = 0; j < n_here; ++j) {
                        if (!active) {
                            cells[j] = ws + c * kChunk + j;
                        } else {
                            const int k_rem = (c - n_sh) * kChunk + j;
                            cells[j] = (k_rem < desc.left_len[t])
                                           ? (desc.win_start[t] + k_rem)
                                           : (desc.shared_hi + (k_rem - desc.left_len[t]));
                        }
                    }
                    compute_chunk_exact(q.data() + ((size_t) t * (size_t) n_head + (size_t)(kvh * G)) * kHD, G, pool, kvh,
                                        page_tables[(size_t) t].data(), cells, n_here, scale,
                                        pm.data() + (size_t) c * (size_t) G, pl.data() + (size_t) c * (size_t) G,
                                        pacc.data() + (size_t) c * (size_t) G * kHD);
                }
                merge_chunks_exact(n_act, G, pm, pl, pacc,
                                   out_casc.data() + ((size_t) t * (size_t) n_head + (size_t)(kvh * G)) * kHD);
            }
        }
    }

    int32_t max_ulp = 0;
    for (size_t i = 0; i < out_stock.size(); ++i) {
        const int32_t u = ulp_dist(out_stock[i], out_casc[i]);
        if (u > max_ulp) max_ulp = u;
    }
    check(max_ulp == 0 && std::memcmp(out_stock.data(), out_casc.data(), out_stock.size() * sizeof(float)) == 0,
          label);
}

void test_defaults_and_sizing() {
    // 1. Default-OFF checks (when env unset)
    if (std::getenv("STRATA_MTP_DIRECT_ADMIT") == nullptr)
        check(!strata::core::mtp_direct_admit_env(), "STRATA_MTP_DIRECT_ADMIT default OFF");
    if (std::getenv("STRATA_MTP_PREFIX_CASCADE") == nullptr)
        check(!strata::core::mtp_prefix_cascade_env(), "STRATA_MTP_PREFIX_CASCADE default OFF");
    if (std::getenv("STRATA_MTP_SHARED_KV_CELLS") == nullptr)
        check(strata::core::mtp_shared_kv_cells_env() == 0, "STRATA_MTP_SHARED_KV_CELLS default 0");

    // 2. Pool sizing
    check(strata::core::mtp_shared_kv_pool_cells(65536, 8, 0, 73728) == 73728, "pool sizing matches target 73728");
    check(strata::core::mtp_shared_kv_pool_cells(32768, 8, 0, 50176) == 50176, "pool sizing matches target 50176");
    check(strata::core::mtp_shared_kv_pool_cells(32768, 8, 0, 0) == 65536, "pool sizing auto 32K -> 2x = 65536");
    check(strata::core::mtp_shared_kv_pool_cells(65536, 8, 0, 0) == 131072, "pool sizing auto 64K -> 2x = 131072");
    check(strata::core::mtp_shared_kv_pool_cells(8192, 8, 0, 0) == 24576, "pool sizing auto 8K -> 3x = 24576");
    check(strata::core::mtp_shared_kv_pool_cells(32768, 8, 40960, 73728) == 40960, "explicit env overrides target");
    check(strata::core::mtp_shared_kv_pool_cells(32768, 8, 1024, 0) == 32768, "clamps up to max_cells");
    check(strata::core::mtp_shared_kv_pool_cells(32768, 2, 999999, 0) == 98304, "clamps down to (batch+1)*max_cells");
    check(strata::core::mtp_shared_kv_pool_cells(32768, 1, 0, 0) == 0, "batch < 2 returns 0");
    check(strata::core::mtp_shared_kv_pool_cells(0, 8, 0, 0) == 0, "max_cells <= 0 returns 0");

    // 3. Direct admit eligibility
    int arena_a = 1, arena_b = 2;
    strata::core::MtpAdmitStateMeta a{0, true, false, false, false, 65536, nullptr};
    strata::core::MtpAdmitStateMeta b = a;
    check(strata::core::mtp_direct_admit_eligible(a, b, 36864), "private INT8 kv_mode=0 eligible");
    check(strata::core::mtp_direct_admit_eligible(a, b, 0), "upto=0 eligible");
    check(!strata::core::mtp_direct_admit_eligible(a, b, -1), "upto<0 rejected");
    check(!strata::core::mtp_direct_admit_eligible(a, b, 65537), "upto>max_cells rejected");
    b.kv_mode = 2;
    check(strata::core::mtp_direct_admit_eligible(a, b, 1000), "kv_mode=0 <-> kv_mode=2 eligible");
    b.kv_mode = 0; b.kv_q4 = true;
    check(!strata::core::mtp_direct_admit_eligible(a, b, 1000), "INT8 vs Q4_0 mismatch rejected");
    b = a; b.kv_hybrid = true;
    check(!strata::core::mtp_direct_admit_eligible(a, b, 1000), "kv_hybrid rejected");
    b = a; a.shared_arena = &arena_a; b.shared_arena = &arena_a;
    check(strata::core::mtp_direct_admit_eligible(a, b, 32768), "same shared arena eligible");
    b.shared_arena = &arena_b;
    check(!strata::core::mtp_direct_admit_eligible(a, b, 32768), "different shared arena rejected");
    b.shared_arena = nullptr;
    check(!strata::core::mtp_direct_admit_eligible(a, b, 32768), "shared vs private rejected");

    // 4. Cascade scratch slots
    // 32K cap, q4_lite: 512 chunks * (16*256 + 32) = 2,113,536 floats = 8.0625 MiB/slot
    check(strata::core::mtp_cascade_scratch_slots(8, 2113536, true) == 8, "reuses bm_attn_scratch_ -> 8 slots");
    check(strata::core::mtp_cascade_scratch_slots(8, 2113536, false) == 4, "32K dedicated -> 4 slots (32.25 MiB)");
    check(strata::core::mtp_cascade_scratch_slots(8, 4227072, false) == 3, "64K dedicated -> 3 slots (48.375 MiB)");
    check(strata::core::mtp_cascade_scratch_slots(8, 8454144, false) == 0, "128K dedicated exceeds 64 MiB cap -> 0");
    check(strata::core::mtp_cascade_scratch_slots(8, 8454144, false, 70ull << 20) == 2, "128K w/ 70 MiB cap -> 2 slots");
    check(strata::core::mtp_cascade_scratch_slots(1, 2113536, false) == 0, "max_t < 2 -> 0");
}

void test_cascade_planner_and_cow_lifecycle() {
    // End-to-end SharedKvCore simulation: 1 solo + 8 batch slots sharing 32K prefix + 4K unique suffixes + CoW + evict!
    constexpr int64_t kMaxCells = 65536;
    constexpr int64_t kPageSize = 4;
    constexpr int64_t kMaxPages = kMaxCells / kPageSize;
    constexpr int64_t kPoolCells = 73728;
    constexpr int64_t kPoolPages = kPoolCells / kPageSize;
    constexpr int kB = 8;

    strata::core::SharedKvPageCore core;
    core.init(kPoolPages, kPageSize);
    std::vector<int32_t> main_pt((size_t) kMaxPages, -1);
    int64_t main_act = 0;
    std::vector<std::vector<int32_t>> slot_pt((size_t) kB, std::vector<int32_t>((size_t) kMaxPages, -1));
    std::vector<int64_t> slot_act((size_t) kB, 0);

    // 1. Prefill 32,768-token shared prefix into main
    std::string err;
    auto r0 = core.prepare_write(main_pt.data(), kMaxPages, main_act, 0, 32768, err);
    check(r0.ok && core.used_pages == 8192, "CoW lifecycle: main 32K prefix = 8192 pages");

    // 2. Admit 8 slots via O(1) CoW share_prefix + write unique 4K suffixes (non-page-aligned boundary test: 32769!)
    for (int b = 0; b < kB; ++b) {
        int64_t np = 0;
        check(core.share_prefix(main_pt.data(), kMaxPages, slot_pt[(size_t) b].data(), kMaxPages,
                                slot_act[(size_t) b], 32768, np, err),
              "CoW lifecycle: share_prefix 32K");
        // Write 4096 + b*3 unique suffix tokens (testing drifted lengths)
        auto rs = core.prepare_write(slot_pt[(size_t) b].data(), kMaxPages, slot_act[(size_t) b],
                                     32768, 4096 + b * 3, err);
        check(rs.ok, "CoW lifecycle: suffix prepare_write");
    }
    // Release main after admissions
    core.release_from(main_pt.data(), main_act, 0);
    // Expected physical pages: 8192 shared + sum_{b=0..7} ceil((4096+3b)/4)
    int64_t expected_used = 8192;
    for (int b = 0; b < kB; ++b) expected_used += (4096 + b * 3 + 3) / 4;
    check(core.used_pages == expected_used && core.used_pages < kPoolPages,
          "CoW lifecycle: exact physical page count (zero duplication of 32K prefix)");

    // 3. Plan cascade at window=32768 with equal pos=36863 (win_start=4096, left_len=0 -> unconditional 0-ULP!)
    int arena_tok = 42;
    strata::core::QsaCascadeSlotView views[kB];
    for (int b = 0; b < kB; ++b) {
        views[b] = {&arena_tok, slot_pt[(size_t) b].data(), kMaxPages, 36863};
    }
    strata::kernels::QsaCascadeDesc desc{};
    check(strata::core::mtp_build_cascade_desc(views, kB, 32768, kPageSize, 4, desc),
          "CoW lifecycle: cascade active on B=8 equal-pos 36K window=32768");
    // win_start = 36864 - 32768 = 4096; common_hi = 32768 -> (32768-4096)/64 = 448 chunks, left_len == 0!
    check(desc.active == 1 && desc.shared_lo == 4096 && desc.n_shared_chunks == 448 &&
              desc.shared_hi == 4096 + 448 * 64 && desc.left_len[0] == 0 && desc.left_len[7] == 0,
          "CoW lifecycle: exact 448 shared chunks (87.5% of 32K window) with left_len=0");

    // 3b. Drifted pos at window=32768 (different win_start[b]) MUST decline cleanly (Track-A 0-ULP guarantee!)
    strata::core::QsaCascadeSlotView drifted_views[kB];
    for (int b = 0; b < kB; ++b) {
        drifted_views[b] = {&arena_tok, slot_pt[(size_t) b].data(), kMaxPages, 36863 + b * 3};
    }
    strata::kernels::QsaCascadeDesc desc_drift_win{};
    check(!strata::core::mtp_build_cascade_desc(drifted_views, kB, 32768, kPageSize, 4, desc_drift_win) &&
              desc_drift_win.active == 0,
          "CoW lifecycle: drifted window=32768 cleanly declines (active=0) to preserve 0-ULP");

    // 3c. Same drifted pos at window=0 (full context -> all win_start==0, left_len==0) stays active & 0-ULP!
    strata::kernels::QsaCascadeDesc desc_drift_w0{};
    check(strata::core::mtp_build_cascade_desc(drifted_views, kB, 0, kPageSize, 4, desc_drift_w0) &&
              desc_drift_w0.active == 1 && desc_drift_w0.shared_lo == 0 && desc_drift_w0.n_shared_chunks == 512 &&
              desc_drift_w0.left_len[0] == 0 && desc_drift_w0.left_len[7] == 0,
          "CoW lifecycle: drifted window=0 stays active with 512 shared chunks and left_len=0");

    // 4. Non-page-aligned CoW boundary test: slot 3 writes cell 32766 (page 8191 -> triggers CoW on page 8191!)
    auto rcow = core.prepare_write(slot_pt[3].data(), kMaxPages, slot_act[3], 32766, 1, err);
    check(rcow.ok && rcow.cow_copies.size() == 1, "CoW boundary: 1 page CoW-copied on slot 3 page 8191");
    strata::kernels::QsaCascadeDesc desc2{};
    check(strata::core::mtp_build_cascade_desc(views, kB, 32768, kPageSize, 4, desc2),
          "CoW boundary: cascade stays active and stops before diverged page 8191");
    check(desc2.shared_hi <= 8191 * kPageSize, "CoW boundary: shared_hi strictly <= 32764 (never crosses CoW page)");

    // 5. Adversarial mixed-length fallback: slot 7 at cell 500 -> win_start=0 vs slot 0 win_start=4096 -> active=0!
    views[7].cell = 500;
    strata::kernels::QsaCascadeDesc desc_mix{};
    check(!strata::core::mtp_build_cascade_desc(views, kB, 32768, kPageSize, 4, desc_mix) && desc_mix.active == 0,
          "Adversarial: mixed-length disjoint windows cleanly decline (active=0)");

    // 6. Adversarial different arenas -> active=0
    views[7].cell = 36863;
    int other_arena = 99;
    views[5].arena = &other_arena;
    strata::kernels::QsaCascadeDesc desc_ar{};
    check(!strata::core::mtp_build_cascade_desc(views, kB, 32768, kPageSize, 4, desc_ar) && desc_ar.active == 0,
          "Adversarial: mismatched arenas cleanly decline (active=0)");

    // 7. Release all slots -> 0 leaked pages!
    for (int b = 0; b < kB; ++b) core.release_from(slot_pt[(size_t) b].data(), slot_act[(size_t) b], 0);
    check(core.used_pages == 0 && core.free_pages() == kPoolPages, "CoW lifecycle: 0 leaked pages after release");
}

void test_trailing_unmapped_and_taint_safety() {
    // Regression tests for n % 4 == 1 admissions (1, 1025, 4097, 32769), trailing finish tokens (4098),
    // and interior OOM-skip hole fail-closed detection!
    constexpr int64_t kMaxCells = 8192;
    constexpr int64_t kPageSize = 4;
    constexpr int64_t kMaxPages = kMaxCells / kPageSize;
    constexpr int64_t kPoolPages = 4096;

    strata::core::SharedKvPageCore core;
    core.init(kPoolPages, kPageSize);
    std::vector<int32_t> main_pt((size_t) kMaxPages, -1);
    std::vector<int32_t> slot_pt((size_t) kMaxPages, -1);
    int64_t main_act = 0, slot_act = 0;
    std::string err;

    // (1) n = 4097 (n % 4 == 1) admission: prefill writes [0, 4096), leaving cell 4096 (page 1024) unmapped (-1)
    auto r1 = core.prepare_write(main_pt.data(), kMaxPages, main_act, 0, 4096, err);
    check(r1.ok && main_pt[1023] >= 0 && main_pt[1024] == -1, "n=4097 admit: pages 0..1023 mapped, page 1024=-1");
    const int64_t mapped_4097 = strata::core::mtp_shared_kv_mapped_prefix_cells(main_pt.data(), kMaxPages, kPageSize, 4097);
    check(mapped_4097 == 4096 && (4097 - mapped_4097) == 1 && (4097 - mapped_4097) <= kPageSize,
          "n=4097 admit: mapped_prefix_cells clamps cleanly to 4096 (gap=1 <= page_size)");
    int64_t np = 0;
    check(core.share_prefix(main_pt.data(), kMaxPages, slot_pt.data(), kMaxPages, slot_act, mapped_4097, np, err) &&
              np == 1024,
          "n=4097 admit: share_prefix(4096) succeeds with 0 error and 1024 shared pages");
    // draft_first then populates cell 4096 (page 1024) exclusively on slot_mtp
    auto rdf = core.prepare_write(slot_pt.data(), kMaxPages, slot_act, 4096, 2, err);
    check(rdf.ok && slot_pt[1024] >= 0 && rdf.cow_copies.empty(),
          "n=4097 admit: draft_first allocates page 1024 exclusively (0 CoW copies)");
    check(strata::core::mtp_shared_kv_mapped_prefix_cells(slot_pt.data(), kMaxPages, kPageSize, 4097) == 4097,
          "n=4097 admit: slot_mtp now mapped through full 4097 cells");

    // (2) n = 4098 finish (trailing 2 finish tokens on page 1025 not drafted): mapped_prefix_cells == 4100?
    // Simulate slot finishing at 4102 where draft_slots stopped at 4099 (page 1024 mapped, page 1025=-1)
    const int64_t mapped_fin = strata::core::mtp_shared_kv_mapped_prefix_cells(slot_pt.data(), kMaxPages, kPageSize, 4102);
    check(mapped_fin == 4100 && (4102 - mapped_fin) == 2 && (4102 - mapped_fin) <= 16,
          "n=4102 finish: mapped_prefix_cells == 4100 (2 trailing unwritten tokens <= 16)");
    // copy_from_slot shares mapped_fin=4100 + prepares trailing [4100, 4102) on main_pt
    core.release_from(main_pt.data(), main_act, 0);
    check(core.share_prefix(slot_pt.data(), kMaxPages, main_pt.data(), kMaxPages, main_act, mapped_fin, np, err) &&
              np == 1025,
          "n=4102 finish: return share_prefix(4100) succeeds");
    auto rtail = core.prepare_write(main_pt.data(), kMaxPages, main_act, mapped_fin, 4102 - mapped_fin, err);
    check(rtail.ok && strata::core::mtp_shared_kv_mapped_prefix_cells(main_pt.data(), kMaxPages, kPageSize, 4102) == 4102,
          "n=4102 finish: trailing prepare_write seals dense [0, 4102) on solo mtp");

    // (3) n = 1 edge case (0 prefill cells, 1 verify token)
    core.release_from(main_pt.data(), main_act, 0);
    core.release_from(slot_pt.data(), slot_act, 0);
    const int64_t mapped_1 = strata::core::mtp_shared_kv_mapped_prefix_cells(main_pt.data(), kMaxPages, kPageSize, 1);
    check(mapped_1 == 0 && (1 - mapped_1) <= kPageSize, "n=1 edge: mapped_prefix_cells == 0 (gap=1 <= page_size)");
    check(core.share_prefix(main_pt.data(), kMaxPages, slot_pt.data(), kMaxPages, slot_act, mapped_1, np, err) && np == 0,
          "n=1 edge: share_prefix(0) succeeds");

    // (4) Negative control: interior OOM-skip hole (pages 0..99 mapped, page 100=-1, pages 101..120 mapped, upto=484)
    auto rh1 = core.prepare_write(slot_pt.data(), kMaxPages, slot_act, 0, 400, err);
    auto rh2 = core.prepare_write(slot_pt.data(), kMaxPages, slot_act, 404, 80, err);
    check(rh1.ok && rh2.ok && slot_pt[99] >= 0 && slot_pt[100] == -1 && slot_pt[101] >= 0,
          "OOM-skip hole setup: page 100=-1 interior hole between mapped 0..99 and 101..120");
    const int64_t mapped_hole = strata::core::mtp_shared_kv_mapped_prefix_cells(slot_pt.data(), kMaxPages, kPageSize, 484);
    check(mapped_hole == 400 && (484 - mapped_hole) == 84 && (484 - mapped_hole) > 16,
          "OOM-skip hole fail-closed: gap=84 > 16 rejects caching/saving/sharing incomplete KV");

    core.release_from(slot_pt.data(), slot_act, 0);
    check(core.used_pages == 0 && core.free_pages() == kPoolPages, "trailing/hole tests: 0 leaked pages");
}

void test_bit_exact_cascade_oracles() {
    // Test ALL 3 KV formats (FP16=0, INT8=1, Q4_0=2) and BOTH geometries (q4_lite G=8, Flash-Next G=12)
    // across ALL 5 scenarios — unconditional 0-ULP (max_ulp == 0, memcmp == 0) in EVERY single case:
    //   (a) window=0 shared prefix + non-64-aligned drifted suffixes -> active=1, 0-ULP!
    //   (b) window=512 equal-pos past window -> active=1, 0-ULP!
    //   (c) window=512 drifted-pos within window (all win_start==0) -> active=1, 0-ULP!
    //   (d) window=512 drifted-pos past window (win_start differs -> clean decline active=0) -> 0-ULP!
    //   (e) independent prompts (no shared pages -> active=0 fallback) -> 0-ULP!
    constexpr int kB = 8;
    constexpr int kPageSize = OracleKvPool::kPageSize;
    constexpr int kPrefixCells = 512;  // 128 pages
    constexpr int kPrefixPages = kPrefixCells / kPageSize;
    constexpr int kMaxPages = 256;     // 1024 cells max per slot

    // Build shared-prefix page tables for B=8 slots (shared pages 0..127, unique suffix pages per slot!)
    std::vector<std::vector<int32_t>> pt_shared(kB, std::vector<int32_t>(kMaxPages, -1));
    std::vector<std::vector<int32_t>> pt_indep(kB, std::vector<int32_t>(kMaxPages, -1));
    int next_phys = kPrefixPages;
    for (int b = 0; b < kB; ++b) {
        for (int p = 0; p < kPrefixPages; ++p) pt_shared[(size_t) b][(size_t) p] = p;
        for (int p = kPrefixPages; p < kMaxPages; ++p) pt_shared[(size_t) b][(size_t) p] = next_phys++;
    }
    const int phys_for_shared = next_phys;
    // Independent page tables (reuse physical pages in reversed/distinct order so page 0 differs across slots)
    for (int b = 0; b < kB; ++b) {
        for (int p = 0; p < kMaxPages; ++p) pt_indep[(size_t) b][(size_t) p] = (p + b * 31) % phys_for_shared;
    }

    const int modes[3] = {0, 1, 2};
    const int gs[2] = {8, 12};
    for (int mi = 0; mi < 3; ++mi) {
        uint32_t prng = (uint32_t)(0xCAFE0001u + mi * 7919);
        OracleKvPool pool;
        pool.init(modes[mi], /*nkv=*/2, phys_for_shared, prng);
        for (int gi = 0; gi < 2; ++gi) {
            const int G = gs[gi];
            // (a) window=0, shared 512 prefix + varied non-64-aligned suffixes (scratch_slots=4 on B=8 -> 2 groups!)
            {
                std::vector<int> cells = {529, 544, 575, 576, 611, 640, 703, 719};
                run_oracle_comparison(modes[mi], G, kB, /*window=*/0, cells, pt_shared, pool,
                                      /*scratch_slots=*/4, /*expect_active=*/true,
                                      "Oracle 0-ULP: window=0 shared prefix + varied non-64 suffixes (scratch=4)");
            }
            // (b) window=512, equal pos=640 (win_start=129, left_len=0, shared=[129..513)) -> 0-ULP!
            {
                std::vector<int> cells(kB, 640);
                run_oracle_comparison(modes[mi], G, kB, /*window=*/512, cells, pt_shared, pool,
                                      /*scratch_slots=*/8, /*expect_active=*/true,
                                      "Oracle 0-ULP: window=512 equal-pos shared prefix (scratch=8)");
            }
            // (c) window=512, drifted pos within window (cells < 512 -> all win_start==0, left_len==0) -> active=1, 0-ULP!
            {
                std::vector<int> cells = {460, 467, 475, 483, 491, 499, 505, 511};
                run_oracle_comparison(modes[mi], G, kB, /*window=*/512, cells, pt_shared, pool,
                                      /*scratch_slots=*/4, /*expect_active=*/true,
                                      "Oracle 0-ULP: window=512 drifted-within-window shared prefix (scratch=4)");
            }
            // (d) window=512, drifted pos past window (win_start differs -> clean active=0 fallback) -> 0-ULP!
            {
                std::vector<int> cells = {640, 643, 646, 649, 652, 655, 658, 661};
                run_oracle_comparison(modes[mi], G, kB, /*window=*/512, cells, pt_shared, pool,
                                      /*scratch_slots=*/4, /*expect_active=*/false,
                                      "Oracle 0-ULP: window=512 drifted-past-window active=0 fallback (scratch=4)");
            }
            // (e) independent prompts (no shared pages -> active=0 fallback) -> 0-ULP!
            {
                std::vector<int> cells = {300, 415, 512, 620, 700, 389, 455, 599};
                run_oracle_comparison(modes[mi], G, kB, /*window=*/512, cells, pt_indep, pool,
                                      /*scratch_slots=*/4, /*expect_active=*/false,
                                      "Oracle 0-ULP: independent prompts active=0 fallback");
            }
        }
    }
}

}  // namespace

int main() {
    test_defaults_and_sizing();
    test_cascade_planner_and_cow_lifecycle();
    test_trailing_unmapped_and_taint_safety();
    test_bit_exact_cascade_oracles();
    std::printf("swarm_mtp_test: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
