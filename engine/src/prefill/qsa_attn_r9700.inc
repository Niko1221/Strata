// engine/src/prefill/qsa_attn_r9700.inc
// Included inside engine/src/prefill/kernels.cu (under namespace strata::prefill).
// RDNA 4 (gfx1201, Radeon AI PRO R9700, STRATA_R9700_Q4=1) Shared-KV Q_BLK=8 Block-Union WMMA QSA Prompt Attention.
//
// 1. qsa_union_q8_r9700_kernel: O(cap) 1-warp-per-group 8-way sorted block merge (0 B LDS, constant time from 4K to 128K!).
//    Emits compacted ((blk_id << 8) | q_mask) into already-allocated idle m.attn scratch with coalesced 128B warp stores.
// 2. qsa_prompt_attn_q8_r9700_kernel: 256 threads (4 dim-warps x 2 q-groups = 8 queries), WCH=16, 26 KiB LDS,
//    <= 192 VGPRs -> 2 CTAs/CU (8 waves/SIMD), PRIV=0, fused gated BF16 output.

#if defined(__HIPCC__)
namespace r9700_qsa_pa {

constexpr int PA_HD = 256;
constexpr int PA_G = 8;
constexpr int PA_QBLK = 8;
constexpr int PA_WCH = 16;
constexpr int PA_R = 4;               // idx_block = 4
constexpr int PA_KV_Q8_GRP = 64;
constexpr int PA_U_STRIDE = 4128;     // >= 8 * (2051/4 + 2) = 4112

using pa_h8 = _Float16 __attribute__((ext_vector_type(8)));
using pa_h2 = _Float16 __attribute__((ext_vector_type(2)));
using pa_f8 = float __attribute__((ext_vector_type(8)));

__device__ __forceinline__ pa_f8 pa_wmma_f16(pa_h8 a, pa_h8 b, pa_f8 c) {
#if defined(__GFX12__)
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, c);
#else
    (void) a; (void) b;
    __builtin_trap();
    return c;
#endif
}

__device__ __forceinline__ pa_h8 pa_i8_to_h8(uint32_t u0, uint32_t u1) {
#if defined(__GFX12__)
    const pa_h2 off = {(_Float16) -1152.0f, (_Float16) -1152.0f};
    u0 ^= 0x80808080u;
    u1 ^= 0x80808080u;
    const pa_h2 h0 = __builtin_bit_cast(pa_h2, __builtin_amdgcn_perm(0x64646464u, u0, 0x07010700u)) + off;
    const pa_h2 h1 = __builtin_bit_cast(pa_h2, __builtin_amdgcn_perm(0x64646464u, u0, 0x07030702u)) + off;
    const pa_h2 h2 = __builtin_bit_cast(pa_h2, __builtin_amdgcn_perm(0x64646464u, u1, 0x07010700u)) + off;
    const pa_h2 h3 = __builtin_bit_cast(pa_h2, __builtin_amdgcn_perm(0x64646464u, u1, 0x07030702u)) + off;
    return pa_h8{h0[0], h0[1], h1[0], h1[1], h2[0], h2[1], h3[0], h3[1]};
#else
    pa_h8 h;
    for (int i = 0; i < 4; ++i) h[i] = (_Float16) (int) (int8_t) (u0 >> (8 * i));
    for (int i = 0; i < 4; ++i) h[4 + i] = (_Float16) (int) (int8_t) (u1 >> (8 * i));
    return h;
#endif
}

__device__ __forceinline__ void pa_lds_sync() {
#if defined(__GFX12__)
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    asm volatile("s_wait_dscnt 0x0" ::: "memory");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
#else
    __syncthreads();
#endif
}

// Kernel 1: O(cap) 1-warp-per-group 8-way sorted block merge (0 B LDS, 8 warps/CTA).
__global__ void __launch_bounds__(256, 4)
qsa_union_q8_r9700_kernel(const int32_t* __restrict__ ids, const int32_t* __restrict__ steps,
                          int64_t cap, int64_t n_q, int64_t n_grp,
                          uint32_t* __restrict__ u_cnt, uint32_t* __restrict__ u_entries) {
#if defined(__GFX12__)
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int64_t g = (int64_t) blockIdx.x * 8 + warp;
    if (g >= n_grp) return;

    const int64_t qi0 = g * PA_QBLK;
    uint32_t* out = u_entries + (size_t) g * PA_U_STRIDE;

    int nkv = 0, wid = 0;
    const int32_t* qids = nullptr;
    if (lane < PA_QBLK && qi0 + lane < n_q) {
        const int32_t* st = steps + (size_t) (qi0 + lane) * strata::kernels::kStepCount;
        nkv = __ldg(st + strata::kernels::kStepNKv);
        wid = __ldg(st + strata::kernels::kStepWidth);
        qids = ids + (size_t) (qi0 + lane) * cap;
    }

    int max_nkv = nkv;
    max_nkv = max(max_nkv, __shfl_xor(max_nkv, 1));
    max_nkv = max(max_nkv, __shfl_xor(max_nkv, 2));
    max_nkv = max(max_nkv, __shfl_xor(max_nkv, 4));
    max_nkv = __shfl(max_nkv, 0);
    const int n_blks = (max_nkv + PA_R - 1) >> 2;
    const bool dense_ok = (lane >= PA_QBLK) || (wid >= nkv);
    const bool all_dense = ((__ballot(dense_ok) & 0xffu) == 0xffu) && (n_blks <= PA_U_STRIDE);

    if (all_dense) {
        int nkv_a[8];
#pragma unroll
        for (int r = 0; r < 8; ++r) nkv_a[r] = __shfl(nkv, r);
        for (int b = lane; b < n_blks; b += 32) {
            const int c0 = b << 2;
            uint32_t m = 0u;
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                if (c0 < nkv_a[r]) m |= (1u << r);
            }
            out[b] = ((uint32_t) b << 8) | m;
        }
        if (lane == 0) u_cnt[g] = (uint32_t) n_blks;
        return;
    }

    int j = 0;
    int cur_id = (lane < PA_QBLK && wid > 0) ? __ldg(qids) : 0x7fffffff;
    int cur_blk = (cur_id == 0x7fffffff) ? 0x7fffffff : (cur_id >> 2);

    uint32_t cnt = 0u;
    uint32_t out_reg = 0u;
    uint32_t buf_base = 0u;

    while (true) {
        int mb = min(cur_blk, __shfl_xor(cur_blk, 1));
        mb = min(mb, __shfl_xor(mb, 2));
        mb = min(mb, __shfl_xor(mb, 4));
        mb = __shfl(mb, 0);
        if (mb == 0x7fffffff) break;

        const uint32_t m = (uint32_t) (__ballot(cur_blk == mb) & 0xffu);
        const uint32_t slot = cnt & 31u;
        if ((uint32_t) lane == slot) out_reg = ((uint32_t) mb << 8) | m;
        ++cnt;
        if (slot == 31u) {
            if (buf_base + (uint32_t) lane < (uint32_t) PA_U_STRIDE) out[buf_base + lane] = out_reg;
            buf_base = cnt;
        }

        if (lane < PA_QBLK && cur_blk == mb) {
            const int step = 4 - (cur_id & 3);
            j += step;
            if (j < wid) {
                const int prev_id = __ldg(qids + j - 1);
                if ((prev_id >> 2) > mb) {
                    j -= (step - 1);
                    while (j < wid && (__ldg(qids + j) >> 2) == mb) ++j;
                }
            }
            if (j < wid) {
                cur_id = __ldg(qids + j);
                cur_blk = cur_id >> 2;
            } else {
                cur_id = 0x7fffffff;
                cur_blk = 0x7fffffff;
            }
        }
    }
    const uint32_t rem = cnt - buf_base;
    if ((uint32_t) lane < rem && buf_base + (uint32_t) lane < (uint32_t) PA_U_STRIDE) {
        out[buf_base + lane] = out_reg;
    }
    if (lane == 0) u_cnt[g] = cnt < (uint32_t) PA_U_STRIDE ? cnt : (uint32_t) PA_U_STRIDE;
#else
    (void) ids; (void) steps; (void) cap; (void) n_q; (void) n_grp; (void) u_cnt; (void) u_entries;
#endif
}

struct SmemPaQ8Tight {
    uint32_t sVt[4][64][4];          //  4,096 B: 4 dim-warps x 64 dims x 4 u32 cells (16B-aligned!)
    float    sPart[4][64][16];       // 16,384 B: 4 dim-warps x 64 rows x 16 cells (separate from sP -> eliminates barrier!)
    union {
        uint32_t sK[4][PA_WCH][16];  //  4,096 B: 4 dim-warps x 16 cells x 64 B
        float    sP[64][16];         //  4,096 B: aliases sK only (sK is dead after QK!)
    } u;
    float    sKs[4][PA_WCH];         //    256 B
    float    sVs[4][PA_WCH];         //    256 B
    float    sQdown[PA_QBLK];        //     32 B
    float    sQup[PA_QBLK];          //     32 B
    int      sNkv[PA_QBLK];          //     32 B
    float    sMrow[64];              //    256 B
    float    sLsum[64];              //    256 B
    float    sAlpha[64];             //    256 B
    int      sCell[PA_WCH];          //     64 B
    uint8_t  sQmask[PA_WCH];         //     16 B
    uint8_t  sValid[PA_WCH];         //     16 B
};

template <bool OUT_BF16>
__global__ void __launch_bounds__(256, 2)
qsa_prompt_attn_q8_r9700_kernel(const float* __restrict__ q, strata::kernels::QsaAttnPools p,
                                const int32_t* __restrict__ steps,
                                const uint32_t* __restrict__ u_cnt,
                                const uint32_t* __restrict__ u_entries,
                                int n_q, int n_kv_heads, int page_size, float scale_log2,
                                const float* __restrict__ qf, uint16_t* __restrict__ o16, int64_t ld16) {
#if defined(__GFX12__)
    __shared__ __align__(16) SmemPaQ8Tight S;

    const int g = (int) blockIdx.x;
    const int kvh = (int) blockIdx.y;
    const int qi0 = g * PA_QBLK;
    const int n_head = n_kv_heads * PA_G;
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int qg = warp >> 2;      // 0: queries 0..3, 1: queries 4..7
    const int dw = warp & 3;       // 0..3: dim slice dw * 64
    const int col = lane & 15;
    const int half = lane >> 4;
    const int dim0 = dw * 64;

    if (tid < 64) {
        S.sMrow[tid] = -INFINITY;
        S.sLsum[tid] = 0.0f;
    }
    if (tid < PA_QBLK) {
        S.sNkv[tid] = (qi0 + tid < n_q) ? __ldg(steps + (size_t) (qi0 + tid) * strata::kernels::kStepCount + strata::kernels::kStepNKv) : 0;
    }

    {
        float qm = 0.0f;
        if (qi0 + warp < n_q) {
            const float4* q4 = reinterpret_cast<const float4*>(q + (size_t) (qi0 + warp) * n_head * PA_HD + (size_t) kvh * PA_G * PA_HD);
            for (int i = lane; i < (PA_G * PA_HD) / 4; i += 32) {
                const float4 v = __ldg(q4 + i);
                qm = fmaxf(qm, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
            }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) qm = fmaxf(qm, __shfl_xor(qm, o));
        if (lane == 0) {
            int qe = 0;
            if (qm > 0.0f) frexpf(qm, &qe);
            S.sQup[warp] = ldexpf(1.0f, 14 - qe);
            S.sQdown[warp] = ldexpf(scale_log2, qe - 14);
        }
    }
    pa_lds_sync();

    pa_h8 qh[2][4];
#pragma unroll
    for (int qt = 0; qt < 2; ++qt) {
        const int qr = 4 * qg + 2 * qt + (col >> 3);
        const int h = col & 7;
        const bool live = (qi0 + qr) < n_q;
        const float qup = S.sQup[qr];
        const float* qrow = live ? (q + (size_t) (qi0 + qr) * n_head * PA_HD + (size_t) (kvh * PA_G + h) * PA_HD + dim0) : nullptr;
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            if (live) {
                const float4 a0 = __ldg(reinterpret_cast<const float4*>(qrow + kk * 16 + half * 8));
                const float4 a1 = __ldg(reinterpret_cast<const float4*>(qrow + kk * 16 + half * 8 + 4));
                qh[qt][kk] = pa_h8{(_Float16) (a0.x * qup), (_Float16) (a0.y * qup), (_Float16) (a0.z * qup), (_Float16) (a0.w * qup),
                                   (_Float16) (a1.x * qup), (_Float16) (a1.y * qup), (_Float16) (a1.z * qup), (_Float16) (a1.w * qup)};
            } else {
                qh[qt][kk] = pa_h8{0, 0, 0, 0, 0, 0, 0, 0};
            }
        }
    }

    pa_f8 acc[2][4];
#pragma unroll
    for (int qt = 0; qt < 2; ++qt)
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[qt][j] = pa_f8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    const uint32_t nb_u = u_cnt[g];
    const uint32_t* ug = u_entries + (size_t) g * PA_U_STRIDE;
    const bool ps_pow2 = (page_size > 0) && ((page_size & (page_size - 1)) == 0);
    const int ps_shift = ps_pow2 ? (__ffs(page_size) - 1) : 0;
    const int ps_mask = page_size - 1;

    const int sm_r = tid >> 2;
    const int sm_sub = tid & 3;
    const int sm_qr = sm_r >> 3;
    const float sm_qdn = S.sQdown[sm_qr];
    const int sm_nkv = S.sNkv[sm_qr];

    const int base4 = lane & ~3;
    const int c4 = col >> 2;
    const int sub = lane & 3;
    const int d_half = half * 32;
    const uint32_t s_lo = (uint32_t) sub | ((uint32_t) (4 + sub) << 8);

    auto emit_vt4 = [&](uint4 vv, int d_off) {
        const uint32_t w_arr[4] = {vv.x, vv.y, vv.z, vv.w};
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            const uint32_t x = w_arr[w];
            const uint32_t w0 = __shfl(x, base4 | 0);
            const uint32_t w1 = __shfl(x, base4 | 1);
            const uint32_t w2 = __shfl(x, base4 | 2);
            const uint32_t w3 = __shfl(x, base4 | 3);
            const uint32_t p01 = __builtin_amdgcn_perm(w1, w0, s_lo);
            const uint32_t p23 = __builtin_amdgcn_perm(w3, w2, s_lo);
            S.sVt[dw][d_off + 4 * w + sub][c4] = __builtin_amdgcn_perm(p23, p01, 0x05040100u);
        }
    };

    for (uint32_t b0 = 0; b0 < nb_u; b0 += 4) {
        const uint32_t bi = b0 + (col >> 2);
        int cell = -1;
        uint8_t qm_c = 0;
        long long row = -1;
        if (bi < nb_u) {
            const uint32_t ent = __ldg(ug + bi);
            cell = (int) ((ent >> 8) << 2) + (col & 3);
            qm_c = (uint8_t) (ent & 0xffu);
            const int pg_idx = ps_pow2 ? (cell >> ps_shift) : (cell / page_size);
            const int pg_off = ps_pow2 ? (cell & ps_mask)   : (cell % page_size);
            const long long page = (long long) __ldg(p.page_table + pg_idx);
            if (page >= 0) row = (page * n_kv_heads + kvh) * page_size + pg_off;
        }
        uint4 v0 = make_uint4(0, 0, 0, 0), v1 = make_uint4(0, 0, 0, 0);
        float sc_kv = 0.0f;
        if (row >= 0) {
            if (qg == 0) {
                const uint4* ks = reinterpret_cast<const uint4*>(p.k_q + row * PA_HD + dim0 + half * 32);
                v0 = __ldg(ks + 0);
                v1 = __ldg(ks + 1);
                if (half == 0) sc_kv = __half2float(__ushort_as_half(__ldg(p.k_scale + row * (PA_HD / PA_KV_Q8_GRP) + dw)));
            } else {
                const uint4* vs = reinterpret_cast<const uint4*>(p.v_q + row * PA_HD + dim0 + half * 32);
                v0 = __ldg(vs + 0);
                v1 = __ldg(vs + 1);
                if (half == 0) sc_kv = __half2float(__ushort_as_half(__ldg(p.v_scale + row * (PA_HD / PA_KV_Q8_GRP) + dw)));
            }
        }
        if (b0 > 0) pa_lds_sync();

        if (warp == 0 && half == 0) {
            S.sCell[col] = cell;
            S.sQmask[col] = qm_c;
            S.sValid[col] = row >= 0 ? 1 : 0;
        }
        if (qg == 0) {
            if (half == 0) S.sKs[dw][col] = sc_kv;
            uint4* kd = reinterpret_cast<uint4*>(&S.u.sK[dw][col][half * 8]);
            kd[0] = v0;
            kd[1] = v1;
        } else {
            if (half == 0) S.sVs[dw][col] = sc_kv;
            emit_vt4(v0, d_half);
            emit_vt4(v1, d_half + 16);
        }
        pa_lds_sync();

        {
            const float ksc = S.sKs[dw][col];
            pa_f8 s0 = pa_f8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            pa_f8 s1 = pa_f8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                const uint2 k2 = *reinterpret_cast<const uint2*>(&S.u.sK[dw][col][kk * 4 + half * 2]);
                const pa_h8 kb = pa_i8_to_h8(k2.x, k2.y);
                s0 = pa_wmma_f16(qh[0][kk], kb, s0);
                s1 = pa_wmma_f16(qh[1][kk], kb, s1);
            }
            const int rbase0 = 32 * qg + 8 * half;
            const int rbase1 = 32 * qg + 16 + 8 * half;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                S.sPart[dw][rbase0 + i][col] = s0[i] * ksc;
                S.sPart[dw][rbase1 + i][col] = s1[i] * ksc;
            }
        }
        pa_lds_sync();

        {
            float x[4], mx = -INFINITY;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int c = sm_sub * 4 + j;
                const bool ok = S.sValid[c] && (((S.sQmask[c] >> sm_qr) & 1u) != 0u) && (S.sCell[c] < sm_nkv);
                x[j] = ok ? (((S.sPart[0][sm_r][c] + S.sPart[1][sm_r][c]) +
                              S.sPart[2][sm_r][c]) + S.sPart[3][sm_r][c]) * sm_qdn
                          : -INFINITY;
                mx = fmaxf(mx, x[j]);
            }
            mx = fmaxf(mx, __shfl_xor(mx, 1));
            mx = fmaxf(mx, __shfl_xor(mx, 2));
            const float m_old = S.sMrow[sm_r];
            const float m_new = fmaxf(m_old, mx);
            float sum = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float e = (x[j] == -INFINITY) ? 0.0f : exp2f(x[j] - m_new);
                S.u.sP[sm_r][sm_sub * 4 + j] = e;
                sum += e;
            }
            sum += __shfl_xor(sum, 1);
            sum += __shfl_xor(sum, 2);
            if (sm_sub == 0) {
                const float a = (m_old == -INFINITY) ? 0.0f : exp2f(m_old - m_new);
                S.sAlpha[sm_r] = a;
                S.sLsum[sm_r] = fmaf(S.sLsum[sm_r], a, sum);
                S.sMrow[sm_r] = m_new;
            }
        }
        pa_lds_sync();

        {
            float vmax = fabsf(S.sVs[dw][col]);
            vmax = fmaxf(vmax, __shfl_xor(vmax, 1));
            vmax = fmaxf(vmax, __shfl_xor(vmax, 2));
            vmax = fmaxf(vmax, __shfl_xor(vmax, 4));
            vmax = fmaxf(vmax, __shfl_xor(vmax, 8));
            const float vup = vmax > 0.0f ? 16384.0f / vmax : 0.0f;
            const float vdown = vmax * (1.0f / 16384.0f);

            const int cb = half * 8;
            pa_h8 ah0, ah1;
            const int row0 = 32 * qg + col;
            const int row1 = 32 * qg + 16 + col;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float vs_sc = S.sVs[dw][cb + i] * vup;
                ah0[i] = (_Float16) (S.u.sP[row0][cb + i] * vs_sc);
                ah1[i] = (_Float16) (S.u.sP[row1][cb + i] * vs_sc);
            }

            const int ar0 = 32 * qg + 8 * half;
            const int ar1 = 32 * qg + 16 + 8 * half;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int d = j * 16 + col;
                const uint2 v2 = *reinterpret_cast<const uint2*>(&S.sVt[dw][d][2 * half]);
                const pa_h8 vb = pa_i8_to_h8(v2.x, v2.y);
                const pa_f8 t0 = pa_wmma_f16(ah0, vb, pa_f8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f});
                const pa_f8 t1 = pa_wmma_f16(ah1, vb, pa_f8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f});
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    acc[0][j][i] = fmaf(acc[0][j][i], S.sAlpha[ar0 + i], t0[i] * vdown);
                    acc[1][j][i] = fmaf(acc[1][j][i], S.sAlpha[ar1 + i], t1[i] * vdown);
                }
            }
        }
    }

#pragma unroll
    for (int qt = 0; qt < 2; ++qt) {
        const int rbase = 32 * qg + 16 * qt + 8 * half;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int r = rbase + i;
            const int qr = r >> 3;
            const int qi = qi0 + qr;
            if (qi >= n_q) continue;
            const int h = kvh * PA_G + (r & 7);
            const float inv = S.sLsum[r] > 0.0f ? (1.0f / S.sLsum[r]) : 0.0f;
            const float* gbase = qf + (size_t) qi * (n_head * 2 * PA_HD) + (size_t) h * (2 * PA_HD) + PA_HD + dim0;
            uint16_t* obase = o16 + (size_t) qi * ld16 + (size_t) h * PA_HD + dim0;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int d = j * 16 + col;
                const float v = acc[qt][j][i] * inv;
                const float g_val = __ldg(gbase + d);
                const float out_v = v / (1.0f + __expf(-g_val));
                obase[d] = OUT_BF16 ? bf(out_v) : hf_sat(out_v);
            }
        }
    }
#else
    (void) q; (void) p; (void) steps; (void) u_cnt; (void) u_entries; (void) n_q; (void) n_kv_heads;
    (void) page_size; (void) scale_log2; (void) qf; (void) o16; (void) ld16;
#endif
}


constexpr int PA_QBLK4 = 4;
constexpr int PA_U_STRIDE4 = 2064;    // >= 4 * (2051/4 + 2) = 2056

// Kernel 3: O(cap) 1-warp-per-group 4-way sorted block merge (0 B LDS, 8 warps/CTA).
__global__ void __launch_bounds__(256, 4)
qsa_union_q4_r9700_kernel(const int32_t* __restrict__ ids, const int32_t* __restrict__ steps,
                          int64_t cap, int64_t n_q, int64_t n_grp,
                          uint32_t* __restrict__ u_cnt, uint32_t* __restrict__ u_entries) {
#if defined(__GFX12__)
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int64_t g = (int64_t) blockIdx.x * 8 + warp;
    if (g >= n_grp) return;

    const int64_t qi0 = g * PA_QBLK4;
    uint32_t* out = u_entries + (size_t) g * PA_U_STRIDE4;

    int nkv = 0, wid = 0;
    const int32_t* qids = nullptr;
    if (lane < PA_QBLK4 && qi0 + lane < n_q) {
        const int32_t* st = steps + (size_t) (qi0 + lane) * strata::kernels::kStepCount;
        nkv = __ldg(st + strata::kernels::kStepNKv);
        wid = __ldg(st + strata::kernels::kStepWidth);
        qids = ids + (size_t) (qi0 + lane) * cap;
    }

    int max_nkv = nkv;
    max_nkv = max(max_nkv, __shfl_xor(max_nkv, 1));
    max_nkv = max(max_nkv, __shfl_xor(max_nkv, 2));
    max_nkv = __shfl(max_nkv, 0);
    const int n_blks = (max_nkv + PA_R - 1) >> 2;
    const bool dense_ok = (lane >= PA_QBLK4) || (wid >= nkv);
    const bool all_dense = ((__ballot(dense_ok) & 0xfu) == 0xfu) && (n_blks <= PA_U_STRIDE4);

    if (all_dense) {
        int nkv_a[4];
#pragma unroll
        for (int r = 0; r < 4; ++r) nkv_a[r] = __shfl(nkv, r);
        for (int b = lane; b < n_blks; b += 32) {
            const int c0 = b << 2;
            uint32_t m = 0u;
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                if (c0 < nkv_a[r]) m |= (1u << r);
            }
            out[b] = ((uint32_t) b << 8) | m;
        }
        if (lane == 0) u_cnt[g] = (uint32_t) n_blks;
        return;
    }

    int j = 0;
    int cur_id = (lane < PA_QBLK4 && wid > 0) ? __ldg(qids) : 0x7fffffff;
    int cur_blk = (cur_id == 0x7fffffff) ? 0x7fffffff : (cur_id >> 2);

    uint32_t cnt = 0u;
    uint32_t out_reg = 0u;
    uint32_t buf_base = 0u;

    while (true) {
        int mb = min(cur_blk, __shfl_xor(cur_blk, 1));
        mb = min(mb, __shfl_xor(mb, 2));
        mb = __shfl(mb, 0);
        if (mb == 0x7fffffff) break;

        const uint32_t m = (uint32_t) (__ballot(cur_blk == mb) & 0xfu);
        const uint32_t slot = cnt & 31u;
        if ((uint32_t) lane == slot) out_reg = ((uint32_t) mb << 8) | m;
        ++cnt;
        if (slot == 31u) {
            if (buf_base + (uint32_t) lane < (uint32_t) PA_U_STRIDE4) out[buf_base + lane] = out_reg;
            buf_base = cnt;
        }

        if (lane < PA_QBLK4 && cur_blk == mb) {
            const int step = 4 - (cur_id & 3);
            j += step;
            if (j < wid) {
                const int prev_id = __ldg(qids + j - 1);
                if ((prev_id >> 2) > mb) {
                    j -= (step - 1);
                    while (j < wid && (__ldg(qids + j) >> 2) == mb) ++j;
                }
            }
            if (j < wid) {
                cur_id = __ldg(qids + j);
                cur_blk = cur_id >> 2;
            } else {
                cur_id = 0x7fffffff;
                cur_blk = 0x7fffffff;
            }
        }
    }
    const uint32_t rem = cnt - buf_base;
    if ((uint32_t) lane < rem && buf_base + (uint32_t) lane < (uint32_t) PA_U_STRIDE4) {
        out[buf_base + lane] = out_reg;
    }
    if (lane == 0) u_cnt[g] = cnt < (uint32_t) PA_U_STRIDE4 ? cnt : (uint32_t) PA_U_STRIDE4;
#else
    (void) ids; (void) steps; (void) cap; (void) n_q; (void) n_grp; (void) u_cnt; (void) u_entries;
#endif
}

struct SmemPaQ4Tight {
    uint32_t sVt[4][64][4];          //  4,096 B
    float    sPart[4][32][16];       //  8,192 B (half of Q8 -> 17.0 KiB total -> 3 CTAs/CU!)
    union {
        uint32_t sK[4][PA_WCH][16];  //  4,096 B
        float    sP[32][16];         //  2,048 B
    } u;
    float    sKs[4][PA_WCH];         //    256 B
    float    sVs[4][PA_WCH];         //    256 B
    float    sQdown[PA_QBLK4];       //     16 B
    float    sQup[PA_QBLK4];         //     16 B
    int      sNkv[PA_QBLK4];         //     16 B
    float    sMrow[32];              //    128 B
    float    sLsum[32];              //    128 B
    float    sAlpha[32];             //    128 B
    int      sCell[PA_WCH];          //     64 B
    uint8_t  sQmask[PA_WCH];         //     16 B
    uint8_t  sValid[PA_WCH];         //     16 B
};

// Kernel 4: 3-CTA/CU Shared-KV Q_BLK=4 WMMA QSA Prompt Attention (1 WMMA M-tile/warp -> ~110 VGPRs, PRIV=0).
template <bool OUT_BF16>
__global__ void __launch_bounds__(256, 3)
qsa_prompt_attn_q4_r9700_kernel(const float* __restrict__ q, strata::kernels::QsaAttnPools p,
                                const int32_t* __restrict__ steps,
                                const uint32_t* __restrict__ u_cnt,
                                const uint32_t* __restrict__ u_entries,
                                int n_q, int n_kv_heads, int page_size, float scale_log2,
                                const float* __restrict__ qf, uint16_t* __restrict__ o16, int64_t ld16) {
#if defined(__GFX12__)
    __shared__ __align__(16) SmemPaQ4Tight S;

    const int g = (int) blockIdx.x;
    const int kvh = (int) blockIdx.y;
    const int qi0 = g * PA_QBLK4;
    const int n_head = n_kv_heads * PA_G;
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int qg = warp >> 2;      // 0: queries 0..1 (rows 0..15), 1: queries 2..3 (rows 16..31)
    const int dw = warp & 3;       // 0..3: dim slice dw * 64
    const int col = lane & 15;
    const int half = lane >> 4;
    const int dim0 = dw * 64;

    if (tid < 32) {
        S.sMrow[tid] = -INFINITY;
        S.sLsum[tid] = 0.0f;
    }
    if (tid < PA_QBLK4) {
        S.sNkv[tid] = (qi0 + tid < n_q) ? __ldg(steps + (size_t) (qi0 + tid) * strata::kernels::kStepCount + strata::kernels::kStepNKv) : 0;
    }

    if (warp < PA_QBLK4) {
        float qm = 0.0f;
        if (qi0 + warp < n_q) {
            const float4* q4 = reinterpret_cast<const float4*>(
                q + (size_t) (qi0 + warp) * (n_head * PA_HD) + (size_t) (kvh * PA_G) * PA_HD);
            for (int idx = lane; idx < (PA_G * PA_HD) / 4; idx += 32) {
                const float4 v = __ldg(q4 + idx);
                qm = fmaxf(qm, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
            }
        }
        qm = fmaxf(qm, __shfl_xor(qm, 16));
        qm = fmaxf(qm, __shfl_xor(qm, 8));
        qm = fmaxf(qm, __shfl_xor(qm, 4));
        qm = fmaxf(qm, __shfl_xor(qm, 2));
        qm = fmaxf(qm, __shfl_xor(qm, 1));
        if (lane == 0) {
            S.sQup[warp] = qm > 0.0f ? 256.0f / qm : 0.0f;
            S.sQdown[warp] = (qm > 0.0f ? qm * (1.0f / 256.0f) : 0.0f) * scale_log2;
        }
    }
    pa_lds_sync();

    pa_h8 qh[4];
    {
        const int row = 16 * qg + col;
        const int qr = row >> 3;
        const int h = kvh * PA_G + (row & 7);
        const int qi = qi0 + qr;
        const bool live = (qi < n_q);
        const float qup = S.sQup[qr];
        const float* qrow = live ? (q + (size_t) qi * (n_head * PA_HD) + (size_t) h * PA_HD + dim0) : nullptr;
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            if (live) {
                const float4 a0 = __ldg(reinterpret_cast<const float4*>(qrow + kk * 16 + half * 8));
                const float4 a1 = __ldg(reinterpret_cast<const float4*>(qrow + kk * 16 + half * 8 + 4));
                qh[kk] = pa_h8{(_Float16) (a0.x * qup), (_Float16) (a0.y * qup), (_Float16) (a0.z * qup), (_Float16) (a0.w * qup),
                               (_Float16) (a1.x * qup), (_Float16) (a1.y * qup), (_Float16) (a1.z * qup), (_Float16) (a1.w * qup)};
            } else {
                qh[kk] = pa_h8{0, 0, 0, 0, 0, 0, 0, 0};
            }
        }
    }

    pa_f8 acc[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) acc[j] = pa_f8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    const uint32_t nb_u = u_cnt[g];
    const uint32_t* ug = u_entries + (size_t) g * PA_U_STRIDE4;
    const bool ps_pow2 = (page_size > 0) && ((page_size & (page_size - 1)) == 0);
    const int ps_shift = ps_pow2 ? (__ffs(page_size) - 1) : 0;
    const int ps_mask = page_size - 1;

    // 256 threads / 32 rows = 8 threads per row (2 cells per thread!)
    const int sm_r = tid >> 3;
    const int sm_sub = tid & 7;
    const int sm_qr = sm_r >> 3;
    const float sm_qdn = S.sQdown[sm_qr];
    const int sm_nkv = S.sNkv[sm_qr];

    const int base4 = lane & ~3;
    const int c4 = col >> 2;
    const int sub = lane & 3;
    const int d_half = half * 32;
    const uint32_t s_lo = (uint32_t) sub | ((uint32_t) (4 + sub) << 8);

    auto emit_vt4 = [&](uint4 vv, int d_off) {
        const uint32_t w_arr[4] = {vv.x, vv.y, vv.z, vv.w};
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            const uint32_t x = w_arr[w];
            const uint32_t w0 = __shfl(x, base4 | 0);
            const uint32_t w1 = __shfl(x, base4 | 1);
            const uint32_t w2 = __shfl(x, base4 | 2);
            const uint32_t w3 = __shfl(x, base4 | 3);
            const uint32_t p01 = __builtin_amdgcn_perm(w1, w0, s_lo);
            const uint32_t p23 = __builtin_amdgcn_perm(w3, w2, s_lo);
            S.sVt[dw][d_off + 4 * w + sub][c4] = __builtin_amdgcn_perm(p23, p01, 0x05040100u);
        }
    };

    for (uint32_t b0 = 0; b0 < nb_u; b0 += 4) {
        const uint32_t bi = b0 + (col >> 2);
        int cell = -1;
        uint8_t qm_c = 0;
        long long row = -1;
        if (bi < nb_u) {
            const uint32_t ent = __ldg(ug + bi);
            cell = (int) ((ent >> 8) << 2) + (col & 3);
            qm_c = (uint8_t) (ent & 0xffu);
            const int pg_idx = ps_pow2 ? (cell >> ps_shift) : (cell / page_size);
            const int pg_off = ps_pow2 ? (cell & ps_mask)   : (cell % page_size);
            const long long page = (long long) __ldg(p.page_table + pg_idx);
            if (page >= 0) row = (page * n_kv_heads + kvh) * page_size + pg_off;
        }
        uint4 v0 = make_uint4(0, 0, 0, 0), v1 = make_uint4(0, 0, 0, 0);
        float sc_kv = 0.0f;
        if (row >= 0) {
            if (qg == 0) {
                const uint4* ks = reinterpret_cast<const uint4*>(p.k_q + row * PA_HD + dim0 + half * 32);
                v0 = __ldg(ks + 0);
                v1 = __ldg(ks + 1);
                if (half == 0) sc_kv = __half2float(__ushort_as_half(__ldg(p.k_scale + row * (PA_HD / PA_KV_Q8_GRP) + dw)));
            } else {
                const uint4* vs = reinterpret_cast<const uint4*>(p.v_q + row * PA_HD + dim0 + half * 32);
                v0 = __ldg(vs + 0);
                v1 = __ldg(vs + 1);
                if (half == 0) sc_kv = __half2float(__ushort_as_half(__ldg(p.v_scale + row * (PA_HD / PA_KV_Q8_GRP) + dw)));
            }
        }
        if (b0 > 0) pa_lds_sync();

        if (warp == 0 && half == 0) {
            S.sCell[col] = cell;
            S.sQmask[col] = qm_c;
            S.sValid[col] = row >= 0 ? 1 : 0;
        }
        if (qg == 0) {
            if (half == 0) S.sKs[dw][col] = sc_kv;
            uint4* kd = reinterpret_cast<uint4*>(&S.u.sK[dw][col][half * 8]);
            kd[0] = v0;
            kd[1] = v1;
        } else {
            if (half == 0) S.sVs[dw][col] = sc_kv;
            emit_vt4(v0, d_half);
            emit_vt4(v1, d_half + 16);
        }
        pa_lds_sync();

        {
            const float ksc = S.sKs[dw][col];
            pa_f8 s0 = pa_f8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                const uint2 k2 = *reinterpret_cast<const uint2*>(&S.u.sK[dw][col][kk * 4 + half * 2]);
                const pa_h8 kb = pa_i8_to_h8(k2.x, k2.y);
                s0 = pa_wmma_f16(qh[kk], kb, s0);
            }
            const int rbase0 = 16 * qg + 8 * half;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                S.sPart[dw][rbase0 + i][col] = s0[i] * ksc;
            }
        }
        pa_lds_sync();

        {
            float x0, x1;
            const int c0 = sm_sub * 2;
            const int c1 = c0 + 1;
            const bool ok0 = S.sValid[c0] && (((S.sQmask[c0] >> sm_qr) & 1u) != 0u) && (S.sCell[c0] < sm_nkv);
            const bool ok1 = S.sValid[c1] && (((S.sQmask[c1] >> sm_qr) & 1u) != 0u) && (S.sCell[c1] < sm_nkv);
            x0 = ok0 ? (((S.sPart[0][sm_r][c0] + S.sPart[1][sm_r][c0]) +
                         S.sPart[2][sm_r][c0]) + S.sPart[3][sm_r][c0]) * sm_qdn : -INFINITY;
            x1 = ok1 ? (((S.sPart[0][sm_r][c1] + S.sPart[1][sm_r][c1]) +
                         S.sPart[2][sm_r][c1]) + S.sPart[3][sm_r][c1]) * sm_qdn : -INFINITY;
            float mx = fmaxf(x0, x1);
            mx = fmaxf(mx, __shfl_xor(mx, 1));
            mx = fmaxf(mx, __shfl_xor(mx, 2));
            mx = fmaxf(mx, __shfl_xor(mx, 4));
            const float m_old = S.sMrow[sm_r];
            const float m_new = fmaxf(m_old, mx);
            const float e0 = (x0 == -INFINITY) ? 0.0f : exp2f(x0 - m_new);
            const float e1 = (x1 == -INFINITY) ? 0.0f : exp2f(x1 - m_new);
            S.u.sP[sm_r][c0] = e0;
            S.u.sP[sm_r][c1] = e1;
            float sum = e0 + e1;
            sum += __shfl_xor(sum, 1);
            sum += __shfl_xor(sum, 2);
            sum += __shfl_xor(sum, 4);
            if (sm_sub == 0) {
                const float a = (m_old == -INFINITY) ? 0.0f : exp2f(m_old - m_new);
                S.sAlpha[sm_r] = a;
                S.sLsum[sm_r] = fmaf(S.sLsum[sm_r], a, sum);
                S.sMrow[sm_r] = m_new;
            }
        }
        pa_lds_sync();

        {
            float vmax = fabsf(S.sVs[dw][col]);
            vmax = fmaxf(vmax, __shfl_xor(vmax, 1));
            vmax = fmaxf(vmax, __shfl_xor(vmax, 2));
            vmax = fmaxf(vmax, __shfl_xor(vmax, 4));
            vmax = fmaxf(vmax, __shfl_xor(vmax, 8));
            const float vup = vmax > 0.0f ? 16384.0f / vmax : 0.0f;
            const float vdown = vmax * (1.0f / 16384.0f);

            const int cb = half * 8;
            pa_h8 ah0;
            const int row0 = 16 * qg + col;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float vs_sc = S.sVs[dw][cb + i] * vup;
                ah0[i] = (_Float16) (S.u.sP[row0][cb + i] * vs_sc);
            }

            const int ar0 = 16 * qg + 8 * half;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int d = j * 16 + col;
                const uint2 v2 = *reinterpret_cast<const uint2*>(&S.sVt[dw][d][2 * half]);
                const pa_h8 vb = pa_i8_to_h8(v2.x, v2.y);
                const pa_f8 t0 = pa_wmma_f16(ah0, vb, pa_f8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f});
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    acc[j][i] = fmaf(acc[j][i], S.sAlpha[ar0 + i], t0[i] * vdown);
                }
            }
        }
    }

    {
        const int rbase = 16 * qg + 8 * half;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int r = rbase + i;
            const int qr = r >> 3;
            const int qi = qi0 + qr;
            if (qi >= n_q) continue;
            const int h = kvh * PA_G + (r & 7);
            const float inv = S.sLsum[r] > 0.0f ? (1.0f / S.sLsum[r]) : 0.0f;
            const float* gbase = qf + (size_t) qi * (n_head * 2 * PA_HD) + (size_t) h * (2 * PA_HD) + PA_HD + dim0;
            uint16_t* obase = o16 + (size_t) qi * ld16 + (size_t) h * PA_HD + dim0;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int d = j * 16 + col;
                const float v = acc[j][i] * inv;
                const float g_val = __ldg(gbase + d);
                const float out_v = v / (1.0f + __expf(-g_val));
                obase[d] = OUT_BF16 ? bf(out_v) : hf_sat(out_v);
            }
        }
    }
#else
    (void) q; (void) p; (void) steps; (void) u_cnt; (void) u_entries; (void) n_q; (void) n_kv_heads;
    (void) page_size; (void) scale_log2; (void) qf; (void) o16; (void) ld16;
#endif
}

}  // namespace r9700_qsa_pa
#endif

bool qsa_prompt_attn_q8_r9700(const float* q, const strata::kernels::QsaAttnPools& pools, const int32_t* ids,
                              const int32_t* steps, int64_t cap, const strata::kernels::QsaShapes& s,
                              const float* qf, uint16_t* o16, int64_t ld16, int64_t n_q, int64_t max_kv,
                              void* scratch_attn, void* stream, bool* out_bf16) {
#if defined(__HIPCC__)
    const int pa_q8_max_kv = strata::core::r9700_pf_sub_int("STRATA_R9700_Q4_PF_PA_Q8_MAXKV", 4096);
    if (n_q < 64 || max_kv <= 0 || max_kv > pa_q8_max_kv ||
        qf == nullptr || o16 == nullptr || scratch_attn == nullptr) return false;
    if (strata::kernels::qsa_pools_fp8(pools) || !pools.k_q || !pools.v_q || !pools.k_scale || !pools.v_scale ||
        pools.k_q4 || pools.v_q4 || !pools.page_table) return false;
    if (s.head_dim != r9700_qsa_pa::PA_HD || s.n_head != s.n_head_kv * r9700_qsa_pa::PA_G ||
        s.idx_block != r9700_qsa_pa::PA_R || ld16 < s.n_head * r9700_qsa_pa::PA_HD || cap > 2056) return false;
    if (!strata::core::r9700_pf_fast() || !strata::core::r9700_pf_sub("STRATA_R9700_Q4_PF_PA_Q8", true)) return false;

    const int64_t n_grp = (n_q + r9700_qsa_pa::PA_QBLK - 1) / r9700_qsa_pa::PA_QBLK;
    uint32_t* u_cnt = reinterpret_cast<uint32_t*>(scratch_attn);
    const size_t cnt_words = ((size_t) n_grp + 63u) & ~size_t(63u);
    uint32_t* u_entries = u_cnt + cnt_words;

    cudaStream_t st = (cudaStream_t) stream;
    const unsigned u_blks = (unsigned) ((n_grp + 7) / 8);
    r9700_qsa_pa::qsa_union_q8_r9700_kernel<<<u_blks, 256, 0, st>>>(ids, steps, cap, n_q, n_grp, u_cnt, u_entries);
    const float scale_log2 = 1.4426950408889634f / sqrtf((float) r9700_qsa_pa::PA_HD);
    const dim3 grid((unsigned) n_grp, (unsigned) s.n_head_kv);
    static const bool r97_pa_bf16 = strata::core::r9700_pf_sub("STRATA_R9700_Q4_PF_W16_BF16", false);
    const bool do_bf16 = (out_bf16 != nullptr) && r97_pa_bf16;
    if (do_bf16) {
        r9700_qsa_pa::qsa_prompt_attn_q8_r9700_kernel<true><<<grid, 256, 0, st>>>(
            q, pools, steps, u_cnt, u_entries, (int) n_q, (int) s.n_head_kv, (int) s.page_size, scale_log2, qf, o16, ld16);
    } else {
        r9700_qsa_pa::qsa_prompt_attn_q8_r9700_kernel<false><<<grid, 256, 0, st>>>(
            q, pools, steps, u_cnt, u_entries, (int) n_q, (int) s.n_head_kv, (int) s.page_size, scale_log2, qf, o16, ld16);
    }
    if (out_bf16) *out_bf16 = do_bf16;
    check("qsa_prompt_attn_q8_r9700");
    return true;
#else
    (void) q; (void) pools; (void) ids; (void) steps; (void) cap; (void) s;
    (void) qf; (void) o16; (void) ld16; (void) n_q; (void) max_kv; (void) scratch_attn; (void) stream; (void) out_bf16;
    return false;
#endif
}


bool qsa_prompt_attn_q4_r9700(const float* q, const strata::kernels::QsaAttnPools& pools, const int32_t* ids,
                              const int32_t* steps, int64_t cap, const strata::kernels::QsaShapes& s,
                              const float* qf, uint16_t* o16, int64_t ld16, int64_t n_q, int64_t max_kv,
                              void* scratch_attn, void* stream, bool* out_bf16) {
#if defined(__HIPCC__)
    const int pa_q4_max_kv = strata::core::r9700_pf_sub_int("STRATA_R9700_Q4_PF_PA_Q4_MAXKV", 4096);
    if (n_q < 64 || max_kv <= 0 || max_kv > pa_q4_max_kv ||
        qf == nullptr || o16 == nullptr || scratch_attn == nullptr) return false;
    if (strata::kernels::qsa_pools_fp8(pools) || !pools.k_q || !pools.v_q || !pools.k_scale || !pools.v_scale ||
        pools.k_q4 || pools.v_q4 || !pools.page_table) return false;
    if (s.head_dim != r9700_qsa_pa::PA_HD || s.n_head != s.n_head_kv * r9700_qsa_pa::PA_G ||
        s.idx_block != r9700_qsa_pa::PA_R || ld16 < s.n_head * r9700_qsa_pa::PA_HD || cap > 2056) return false;
    if (!strata::core::r9700_pf_fast() || !strata::core::r9700_pf_sub("STRATA_R9700_Q4_PF_PA_Q4", false)) return false;

    const int64_t n_grp = (n_q + r9700_qsa_pa::PA_QBLK4 - 1) / r9700_qsa_pa::PA_QBLK4;
    uint32_t* u_cnt = reinterpret_cast<uint32_t*>(scratch_attn);
    const size_t cnt_words = ((size_t) n_grp + 63u) & ~size_t(63u);
    uint32_t* u_entries = u_cnt + cnt_words;

    cudaStream_t st = (cudaStream_t) stream;
    const unsigned u_blks = (unsigned) ((n_grp + 7) / 8);
    r9700_qsa_pa::qsa_union_q4_r9700_kernel<<<u_blks, 256, 0, st>>>(ids, steps, cap, n_q, n_grp, u_cnt, u_entries);
    const float scale_log2 = 1.4426950408889634f / sqrtf((float) r9700_qsa_pa::PA_HD);
    const dim3 grid((unsigned) n_grp, (unsigned) s.n_head_kv);
    static const bool r97_pa_bf16 = strata::core::r9700_pf_sub("STRATA_R9700_Q4_PF_W16_BF16", false);
    const bool do_bf16 = (out_bf16 != nullptr) && r97_pa_bf16;
    if (do_bf16) {
        r9700_qsa_pa::qsa_prompt_attn_q4_r9700_kernel<true><<<grid, 256, 0, st>>>(
            q, pools, steps, u_cnt, u_entries, (int) n_q, (int) s.n_head_kv, (int) s.page_size, scale_log2, qf, o16, ld16);
    } else {
        r9700_qsa_pa::qsa_prompt_attn_q4_r9700_kernel<false><<<grid, 256, 0, st>>>(
            q, pools, steps, u_cnt, u_entries, (int) n_q, (int) s.n_head_kv, (int) s.page_size, scale_log2, qf, o16, ld16);
    }
    if (out_bf16) *out_bf16 = do_bf16;
    check("qsa_prompt_attn_q4_r9700");
    return true;
#else
    (void) q; (void) pools; (void) ids; (void) steps; (void) cap; (void) s;
    (void) qf; (void) o16; (void) ld16; (void) n_q; (void) max_kv; (void) scratch_attn; (void) stream; (void) out_bf16;
    return false;
#endif
}
