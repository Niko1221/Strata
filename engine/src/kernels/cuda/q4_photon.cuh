// q4_photon.cuh - Opt-in Modern Hopfield (PHOTON) Zero-Drop Residual & Pure-PHOTON
// attention for Strata Qwen4 (q4_lite) QSA layers. 100% CUDA-Graph safe, 0 prefill overhead.
//
// CLI switches (all off by default -> stock QSA untouched bit-for-bit; compile-guarded by -DSTRATA_PHOTON=ON):
//   --qsa-photon                   add m=2 Hopfield atoms for all unselected 64-tok blocks
//   --qsa-photon-alpha F           log-weight scale alpha for Hopfield residual (default 1.0)
//   --qsa-photon-topk N            clamp QSA raw selection budget (e.g. 256, 512, 1024)
#pragma once
// System headers (<cuda_fp16.h>, <cuda_runtime.h>, <mutex>, <unordered_map>, etc.)
// are included at file scope by qsa_decode_attn.cu before entering namespace strata::kernels.

constexpr int Q4P_BLK = 64;          // 64 tokens per PHOTON page (= 16 QSA 4-tok blocks)
constexpr int Q4P_M = 2;             // 2 Modern Hopfield atoms per 64-token block
constexpr int Q4P_MAX_BLKS = 4096;   // supports up to 262,144 tokens per layer
constexpr int Q4P_SPLITS = 32;       // 32 splits * 2 kvh * 4 MTP = 256 CTAs across Blackwell SMs
constexpr int Q4P_MAX_NQ = 16;       // max queries in a single decode/verify batch

struct Q4PhotonCfg {
    int topk = 0;            // 0 = stock (2048)
    bool residual = false;   // Zero-Drop QSA Hopfield residual
    bool pure = false;       // Pure PHOTON routing (ignores QSA ids)
    float alpha = 1.0f;      // residual mass multiplier
    float open_frac = 0.05f; // fraction of blocks opened raw in PURE mode
    int min_open = 8;        // minimum raw blocks in PURE mode (512 tokens)
    int sink_blks = 2;       // always keep first 2 blocks (128 sink tokens) raw in PURE
    int recent_blks = 4;     // always keep last 4 blocks (256 recent tokens) raw in PURE
};

inline Q4PhotonCfg& q4_photon_cfg_mut() {
    static Q4PhotonCfg cfg;
    return cfg;
}
inline const Q4PhotonCfg& q4_photon_cfg() {
    return q4_photon_cfg_mut();
}

struct Q4PhotonBank {
    __half* ak = nullptr;        // [Q4P_MAX_BLKS, HKV, Q4P_M, HD]
    __half* av = nullptr;        // [Q4P_MAX_BLKS, HKV, Q4P_M, HD]
    float* alw = nullptr;        // [Q4P_MAX_BLKS, HKV, Q4P_M]
    int32_t* d_built = nullptr;  // [1] number of 64-tok blocks currently built
    float* atom_acc = nullptr;   // [Q4P_MAX_NQ, HKV, Q4P_SPLITS, G, HD]
    float* atom_m = nullptr;     // [Q4P_MAX_NQ, HKV, Q4P_SPLITS, G]
    float* atom_l = nullptr;     // [Q4P_MAX_NQ, HKV, Q4P_SPLITS, G]
    float* blk_scores = nullptr; // [Q4P_MAX_NQ, Q4P_MAX_BLKS] (PURE mode)
    int32_t* top_blks = nullptr; // [Q4P_MAX_NQ, Q4P_MAX_BLKS] (PURE mode)
    int n_kv_heads = 0;
    int head_dim = 0;
    // Optional host-mapped KV pointers for --kv-resident streaming mode
    const uint16_t* host_k_f16 = nullptr;
    const uint16_t* host_v_f16 = nullptr;
    int64_t host_page_size = 4;
};

struct Q4PhotonRegistry {
    std::mutex mu;
    std::unordered_map<const int32_t*, Q4PhotonBank*> banks;

    Q4PhotonBank* find(const int32_t* key) {
        std::lock_guard<std::mutex> lk(mu);
        auto it = banks.find(key);
        return it == banks.end() ? nullptr : it->second;
    }

    Q4PhotonBank* get_or_create(const int32_t* key, int n_kv_heads, int head_dim, int g_heads) {
        std::lock_guard<std::mutex> lk(mu);
        auto it = banks.find(key);
        if (it != banks.end()) return it->second;
        auto* b = new Q4PhotonBank();
        b->n_kv_heads = n_kv_heads;
        b->head_dim = head_dim;
        const size_t atom_elems = (size_t) Q4P_MAX_BLKS * n_kv_heads * Q4P_M * head_dim;
        const size_t lw_elems = (size_t) Q4P_MAX_BLKS * n_kv_heads * Q4P_M;
        const size_t acc_elems = (size_t) Q4P_MAX_NQ * n_kv_heads * Q4P_SPLITS * g_heads * head_dim;
        const size_t ml_elems = (size_t) Q4P_MAX_NQ * n_kv_heads * Q4P_SPLITS * g_heads;
        cudaMalloc(&b->ak, atom_elems * sizeof(__half));
        cudaMalloc(&b->av, atom_elems * sizeof(__half));
        cudaMalloc(&b->alw, lw_elems * sizeof(float));
        cudaMalloc(&b->d_built, sizeof(int32_t));
        cudaMemset(b->d_built, 0, sizeof(int32_t));
        cudaMalloc(&b->atom_acc, acc_elems * sizeof(float));
        cudaMalloc(&b->atom_m, ml_elems * sizeof(float));
        cudaMalloc(&b->atom_l, ml_elems * sizeof(float));
        cudaMalloc(&b->blk_scores, (size_t) Q4P_MAX_NQ * Q4P_MAX_BLKS * sizeof(float));
        cudaMalloc(&b->top_blks, (size_t) Q4P_MAX_NQ * Q4P_MAX_BLKS * sizeof(int32_t));
        banks[key] = b;
        return b;
    }

    void invalidate(const int32_t* key, cudaStream_t st) {
        std::lock_guard<std::mutex> lk(mu);
        auto it = banks.find(key);
        if (it != banks.end() && it->second->d_built) {
            cudaMemsetAsync(it->second->d_built, 0, sizeof(int32_t), st);
        }
    }

    void set_host_f16(const int32_t* key, const uint16_t* hk, const uint16_t* hv, int64_t ps) {
        std::lock_guard<std::mutex> lk(mu);
        auto it = banks.find(key);
        if (it != banks.end()) {
            it->second->host_k_f16 = hk;
            it->second->host_v_f16 = hv;
            it->second->host_page_size = ps;
        }
    }
};

inline Q4PhotonRegistry& q4_photon_reg() {
    static Q4PhotonRegistry r;
    return r;
}

inline void q4_photon_invalidate_page_table(const int32_t* page_table, void* stream) {
    const auto& cfg = q4_photon_cfg();
    if (!cfg.residual && !cfg.pure) return;
    if (!page_table) return;
    q4_photon_reg().invalidate(page_table, (cudaStream_t) stream);
}

// Helper: load 1 scalar K or V element for cell `cell`, kv head `kvh`, dim `d` (0..HD-1).
// Returns false if page is non-resident and no host fallback exists.
template <int KV_MODE>
__device__ __forceinline__ bool q4p_load1(const QsaAttnPools& p, const uint16_t* host_k_f16,
                                          const uint16_t* host_v_f16, bool value, int cell,
                                          int kvh, int n_kv_heads, int page_size, int d, float& out) {
    const int lpage = cell / page_size;
    const int off = cell % page_size;
    const int ppage = p.page_table[lpage];
    if (ppage < 0) {
        if constexpr (KV_MODE == 0) {
            const uint16_t* hp = value ? host_v_f16 : host_k_f16;
            if (hp) {
                const long long hrow = ((long long) lpage * n_kv_heads + kvh) * page_size + off;
                out = __half2float(__ushort_as_half(hp[hrow * HD + d]));
                return true;
            }
        }
        out = 0.0f;
        return false;
    }
    const long long row = ((long long) ppage * n_kv_heads + kvh) * page_size + off;
    if constexpr (KV_MODE == 0) {
        const uint16_t* base = value ? p.v_pool : p.k_pool;
        out = __half2float(__ushort_as_half(base[row * HD + d]));
    } else if constexpr (KV_MODE == 1) {
        const int8_t* codes = value ? p.v_q : p.k_q;
        const uint16_t* scales = value ? p.v_scale : p.k_scale;
        const float sc = __half2float(__ushort_as_half(scales[row * (HD / KV_Q8_GROUP) + d / KV_Q8_GROUP]));
        out = Q8_CODE(p, codes[row * HD + d]) * sc;
    } else if constexpr (KV_MODE == 3) {
        if (!value) {
            const float sc = __half2float(__ushort_as_half(p.k_scale[row * (HD / KV_Q8_GROUP) + d / KV_Q8_GROUP]));
            out = Q8_CODE(p, p.k_q[row * HD + d]) * sc;
        } else {
            constexpr int bph = (HD / QK4_0) * sizeof(block_q4_0);
            const block_q4_0* blk = reinterpret_cast<const block_q4_0*>(p.v_q4 + row * bph) + (d / QK4_0);
            const int rem = d % QK4_0;
            const uint8_t byte = blk->qs[rem < 16 ? rem : (rem - 16)];
            const int nib = (rem < 16) ? ((byte & 0x0F) - 8) : ((byte >> 4) - 8);
            out = (float) nib * __half2float(__ushort_as_half(blk->d));
        }
    } else {
        constexpr int bph = (HD / QK4_0) * sizeof(block_q4_0);
        const uint8_t* ptr = value ? p.v_q4 : p.k_q4;
        const block_q4_0* blk = reinterpret_cast<const block_q4_0*>(ptr + row * bph) + (d / QK4_0);
        const int rem = d % QK4_0;
        const uint8_t byte = blk->qs[rem < 16 ? rem : (rem - 16)];
        const int nib = (rem < 16) ? ((byte & 0x0F) - 8) : ((byte >> 4) - 8);
        out = (float) nib * __half2float(__ushort_as_half(blk->d));
    }
    return true;
}

// Fixed-grid CUDA-graph-safe Hopfield atom builder.
// Grid: (128, n_kv_heads), Block: 256 (1 thread per head_dim).
template <int KV_MODE>
__global__ void __launch_bounds__(HD) q4_photon_sync_atoms_kernel(
        QsaAttnPools p, const uint16_t* __restrict__ host_k_f16, const uint16_t* __restrict__ host_v_f16,
        const int32_t* __restrict__ steps, int n_q, int n_kv_heads, int page_size,
        int32_t* __restrict__ d_built, __half* __restrict__ ak, __half* __restrict__ av,
        float* __restrict__ alw) {
    const int n_kv = __ldg(steps + (size_t) (n_q - 1) * kStepCount + kStepNKv);
    int target = n_kv / Q4P_BLK;
    if (target > Q4P_MAX_BLKS) target = Q4P_MAX_BLKS;
    const int built = *d_built;
    int start = built;
    if (built == 0 || target < built) {
        start = (built == 0) ? 0 : max(0, target - 1);
    } else if (target == built) {
        if (target > 0 && (n_kv & (Q4P_BLK - 1)) < 8) start = target - 1;
        else return;
    }
    const int kvh = blockIdx.y;
    const int d = threadIdx.x;
    __shared__ float s_reduce[8];
    __shared__ int s_far_idx;
    __shared__ uint64_t s_mask;

    for (int blk = start + blockIdx.x; blk < target; blk += gridDim.x) {
        const int c0 = blk * Q4P_BLK;
        float ks[Q4P_BLK];
        float mu = 0.0f;
        int valid_cnt = 0;
#pragma unroll 4
        for (int i = 0; i < Q4P_BLK; ++i) {
            float kv = 0.0f;
            if (q4p_load1<KV_MODE>(p, host_k_f16, host_v_f16, false, c0 + i, kvh, n_kv_heads, page_size, d, kv)) {
                ks[i] = kv;
                mu += kv;
                ++valid_cnt;
            } else {
                ks[i] = 0.0f;
            }
        }
        const float inv_n = valid_cnt > 0 ? (1.0f / (float) valid_cnt) : 0.0f;
        mu *= inv_n;

        // Pick furthest token from mean as split axis (fast 1-pass deterministic 2-means)
        float best_d2 = -1.0f;
        int best_i = 0;
        for (int i = 0; i < Q4P_BLK; ++i) {
            const float diff = ks[i] - mu;
            float d2 = warp_sum(diff * diff);
            if ((d & 31) == 0) s_reduce[d >> 5] = d2;
            __syncthreads();
            if (d == 0) {
                float tot = 0.0f;
#pragma unroll
                for (int w = 0; w < 8; ++w) tot += s_reduce[w];
                if (tot > best_d2) { best_d2 = tot; best_i = i; }
            }
            __syncthreads();
        }
        if (d == 0) { s_far_idx = best_i; s_mask = 0ULL; }
        __syncthreads();
        const float axis = ks[s_far_idx] - mu;

        // Assign each token i to cluster 0 (dot < 0) or cluster 1 (dot >= 0)
        for (int i = 0; i < Q4P_BLK; ++i) {
            float dot = warp_sum((ks[i] - mu) * axis);
            if ((d & 31) == 0) s_reduce[d >> 5] = dot;
            __syncthreads();
            if (d == 0) {
                float tot = 0.0f;
#pragma unroll
                for (int w = 0; w < 8; ++w) tot += s_reduce[w];
                if (tot >= 0.0f) s_mask |= (1ULL << i);
            }
            __syncthreads();
        }
        const uint64_t mask = s_mask;
        const int cnt1 = __popcll(mask);
        const int cnt0 = Q4P_BLK - cnt1;
        float k0 = 0.0f, k1 = 0.0f, v0 = 0.0f, v1 = 0.0f;
        for (int i = 0; i < Q4P_BLK; ++i) {
            float vv = 0.0f;
            q4p_load1<KV_MODE>(p, host_k_f16, host_v_f16, true, c0 + i, kvh, n_kv_heads, page_size, d, vv);
            if ((mask >> i) & 1ULL) { k1 += ks[i]; v1 += vv; }
            else { k0 += ks[i]; v0 += vv; }
        }
        const size_t base = ((size_t) blk * n_kv_heads + kvh) * Q4P_M;
        const float inv0 = cnt0 > 0 ? (1.0f / (float) cnt0) : 0.0f;
        const float inv1 = cnt1 > 0 ? (1.0f / (float) cnt1) : 0.0f;
        ak[(base + 0) * HD + d] = __float2half(k0 * inv0);
        av[(base + 0) * HD + d] = __float2half(v0 * inv0);
        ak[(base + 1) * HD + d] = __float2half(k1 * inv1);
        av[(base + 1) * HD + d] = __float2half(v1 * inv1);
        if (d == 0) {
            alw[base + 0] = cnt0 > 0 ? logf((float) cnt0) : -1e20f;
            alw[base + 1] = cnt1 > 0 ? logf((float) cnt1) : -1e20f;
        }
    }
}

__global__ void q4_photon_commit_built_kernel(const int32_t* __restrict__ steps, int n_q, int32_t* __restrict__ d_built) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        int target = __ldg(steps + (size_t) (n_q - 1) * kStepCount + kStepNKv) / Q4P_BLK;
        if (target > Q4P_MAX_BLKS) target = Q4P_MAX_BLKS;
        *d_built = target;
    }
}

// GQA-shared Hopfield atom residual pass over all unselected 64-tok blocks.
// Grid: (Q4P_SPLITS, n_kv_heads, n_q), Block: 256 (8 warps).
__global__ void __launch_bounds__(HD) q4_photon_atom_chunks_kernel(
        const float* __restrict__ q, const int32_t* __restrict__ ids, const int32_t* __restrict__ steps,
        const __half* __restrict__ ak, const __half* __restrict__ av, const float* __restrict__ alw,
        int n_kv_heads, int cap, float scale, float log_alpha,
        float* __restrict__ atom_acc, float* __restrict__ atom_m, float* __restrict__ atom_l) {
    const int split = blockIdx.x;
    const int kvh = blockIdx.y;
    const int qi = blockIdx.z;
    const int t = threadIdx.x;
    const int warp = t >> 5;
    const int lane = t & 31;

    const int32_t* st = steps + (size_t) qi * kStepCount;
    const int n_kv = __ldg(st + kStepNKv);
    const int width = __ldg(st + kStepWidth);
    int n_pblks = n_kv / Q4P_BLK;
    if (n_pblks > Q4P_MAX_BLKS) n_pblks = Q4P_MAX_BLKS;

    const size_t out_slot = (((size_t) qi * n_kv_heads + kvh) * Q4P_SPLITS + split) * G;
    if (n_pblks <= 0 || n_kv <= width) {
        if (t < G) {
            atom_m[out_slot + t] = -FLT_MAX;
            atom_l[out_slot + t] = 0.0f;
        }
        return;
    }

    // Exact per-cell count of how many tokens in each 64-tok block are ALREADY covered by QSA ids[0..width-1]
    __shared__ uint32_t s_cnt_u32[Q4P_MAX_BLKS];
    for (int i = t; i < n_pblks; i += HD) s_cnt_u32[i] = 0u;
    __syncthreads();
    const int32_t* q_ids = ids + (size_t) qi * cap;
    for (int i = t; i < width; i += HD) {
        const int cell = q_ids[i];
        if (cell >= 0) {
            const int b = cell >> 6;
            if (b < n_pblks) atomicAdd(&s_cnt_u32[b], 1u);
        }
    }
    __syncthreads();

    // Load G query heads for this kvh into registers (warp h owns head h, lane owns dims [lane*8..lane*8+7])
    static_assert(G <= 8 || G == 12 || G == 16, "q4_photon: G up to 16");
    constexpr int HPW = (G + 7) / 8; // heads per warp (1 for q4_lite where G=8!)
    float qreg[HPW][8];
    float acc[HPW][8];
    float m_run[HPW];
    float l_run[HPW];
    const float* q_base = q + ((size_t) qi * n_kv_heads * G + (size_t) kvh * G) * HD;
#pragma unroll
    for (int hi = 0; hi < HPW; ++hi) {
        const int h = warp + hi * 8;
        m_run[hi] = -FLT_MAX;
        l_run[hi] = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            acc[hi][j] = 0.0f;
            qreg[hi][j] = (h < G) ? q_base[(size_t) h * HD + lane * 8 + j] : 0.0f;
        }
    }

    __shared__ float s_ak[Q4P_M][HD];
    __shared__ float s_av[Q4P_M][HD];
    __shared__ float s_alw[Q4P_M];

    // GQA-shared atom load: 1 global load per CTA shared across all G=8 query heads
    for (int blk = split; blk < n_pblks; blk += Q4P_SPLITS) {
        const int covered = (int) s_cnt_u32[blk];
        const int rem = Q4P_BLK - covered;
        if (rem <= 0) continue;
        const float log_adj = log_alpha + (rem < Q4P_BLK ? logf((float) rem * (1.0f / (float) Q4P_BLK)) : 0.0f);
        const size_t base = ((size_t) blk * n_kv_heads + kvh) * Q4P_M;
        s_ak[0][t] = __half2float(ak[(base + 0) * HD + t]);
        s_ak[1][t] = __half2float(ak[(base + 1) * HD + t]);
        s_av[0][t] = __half2float(av[(base + 0) * HD + t]);
        s_av[1][t] = __half2float(av[(base + 1) * HD + t]);
        if (t < Q4P_M) s_alw[t] = alw[base + t] + log_adj;
        __syncthreads();

#pragma unroll
        for (int a = 0; a < Q4P_M; ++a) {
            const float lw = s_alw[a];
            if (lw <= -1e10f) continue;
            float k8[8], v8[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                k8[j] = s_ak[a][lane * 8 + j];
                v8[j] = s_av[a][lane * 8 + j];
            }
#pragma unroll
            for (int hi = 0; hi < HPW; ++hi) {
                const int h = warp + hi * 8;
                if (h >= G) continue;
                float dot = 0.0f;
#pragma unroll
                for (int j = 0; j < 8; ++j) dot = fmaf(qreg[hi][j], k8[j], dot);
                dot = warp_sum(dot) * scale + lw;
                const float m_new = fmaxf(m_run[hi], dot);
                const float e_old = (m_run[hi] == -FLT_MAX) ? 0.0f : __expf(m_run[hi] - m_new);
                const float e_new = __expf(dot - m_new);
                l_run[hi] = l_run[hi] * e_old + e_new;
#pragma unroll
                for (int j = 0; j < 8; ++j) acc[hi][j] = fmaf(e_new, v8[j], acc[hi][j] * e_old);
                m_run[hi] = m_new;
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int hi = 0; hi < HPW; ++hi) {
        const int h = warp + hi * 8;
        if (h >= G) continue;
        if (lane == 0) {
            atom_m[out_slot + h] = m_run[hi];
            atom_l[out_slot + h] = l_run[hi];
        }
        float* dst = atom_acc + (out_slot + h) * HD + lane * 8;
#pragma unroll
        for (int j = 0; j < 8; ++j) dst[j] = acc[hi][j];
    }
}

// Unified log-sum-exp merge of QSA raw chunks + PHOTON Hopfield atom splits.
// Grid: (n_head, n_q), Block: 256 (1 thread per head_dim).
__global__ void __launch_bounds__(HD) q4_photon_merge_kernel(
        const float* __restrict__ part_acc, const float* __restrict__ part_m, const float* __restrict__ part_l,
        int n_chunks, long long scratch_stride,
        const float* __restrict__ atom_acc, const float* __restrict__ atom_m, const float* __restrict__ atom_l,
        int n_kv_heads, float* __restrict__ attn) {
    const int qi = blockIdx.y;
    const int h = blockIdx.x;
    const int kvh = h / G;
    const int hl = h % G;
    const int d = threadIdx.x;

    part_acc += (size_t) qi * (size_t) scratch_stride;
    part_m += (size_t) qi * (size_t) scratch_stride;
    part_l += (size_t) qi * (size_t) scratch_stride;
    attn += (size_t) qi * (size_t) gridDim.x * HD;

    float M = -FLT_MAX;
    for (int c = 0; c < n_chunks; ++c) {
        M = fmaxf(M, part_m[(kvh * n_chunks + c) * G + hl]);
    }
    const size_t abase = ((size_t) qi * n_kv_heads + kvh) * Q4P_SPLITS;
    for (int s = 0; s < Q4P_SPLITS; ++s) {
        M = fmaxf(M, atom_m[(abase + s) * G + hl]);
    }

    float L = 0.0f, acc = 0.0f;
    for (int c = 0; c < n_chunks; ++c) {
        const int slot = kvh * n_chunks + c;
        const float m = part_m[slot * G + hl];
        if (m == -FLT_MAX) continue;
        const float w = __expf(m - M);
        L = fmaf(part_l[slot * G + hl], w, L);
        acc = fmaf(part_acc[((size_t) slot * G + hl) * HD + d], w, acc);
    }
    for (int s = 0; s < Q4P_SPLITS; ++s) {
        const size_t slot = (abase + s) * G + hl;
        const float m = atom_m[slot];
        if (m == -FLT_MAX) continue;
        const float w = __expf(m - M);
        L = fmaf(atom_l[slot], w, L);
        acc = fmaf(atom_acc[slot * HD + d], w, acc);
    }
    attn[(size_t) h * HD + d] = L > 0.0f ? acc / L : 0.0f;
}

inline bool q4_photon_maybe_run_residual(
        const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps,
        int64_t cap, const QsaShapes& s, float* scratch, float* attn, int64_t n_q,
        int kv_mode, cudaStream_t st) {
    const auto& cfg = q4_photon_cfg();
    if (!cfg.residual || n_q <= 0 || n_q > Q4P_MAX_NQ) return false;
    Q4PhotonBank* bank = q4_photon_reg().find(pools.page_table);
    if (!bank) return false;

    // 1. Lazy CUDA-graph-safe Hopfield atom sync (no-op on 63/64 tokens)
    const dim3 sync_grid(128, (unsigned) s.n_head_kv);
    if (kv_mode == 0) {
        q4_photon_sync_atoms_kernel<0><<<sync_grid, HD, 0, st>>>(
            pools, bank->host_k_f16, bank->host_v_f16, steps, (int) n_q, (int) s.n_head_kv,
            (int) s.page_size, bank->d_built, bank->ak, bank->av, bank->alw);
    } else if (kv_mode == 1) {
        q4_photon_sync_atoms_kernel<1><<<sync_grid, HD, 0, st>>>(
            pools, nullptr, nullptr, steps, (int) n_q, (int) s.n_head_kv,
            (int) s.page_size, bank->d_built, bank->ak, bank->av, bank->alw);
    } else if (kv_mode == 3) {
        q4_photon_sync_atoms_kernel<3><<<sync_grid, HD, 0, st>>>(
            pools, nullptr, nullptr, steps, (int) n_q, (int) s.n_head_kv,
            (int) s.page_size, bank->d_built, bank->ak, bank->av, bank->alw);
    } else {
        q4_photon_sync_atoms_kernel<2><<<sync_grid, HD, 0, st>>>(
            pools, nullptr, nullptr, steps, (int) n_q, (int) s.n_head_kv,
            (int) s.page_size, bank->d_built, bank->ak, bank->av, bank->alw);
    }
    q4_photon_commit_built_kernel<<<1, 1, 0, st>>>(steps, (int) n_q, bank->d_built);

    // 2. Scan Hopfield atoms for all unselected 64-tok blocks (GQA-shared)
    const float scale = 1.0f / sqrtf((float) HD);
    const float log_alpha = logf(cfg.alpha);
    const dim3 atom_grid(Q4P_SPLITS, (unsigned) s.n_head_kv, (unsigned) n_q);
    q4_photon_atom_chunks_kernel<<<atom_grid, HD, 0, st>>>(
        q, ids, steps, bank->ak, bank->av, bank->alw,
        (int) s.n_head_kv, (int) cap, scale, log_alpha,
        bank->atom_acc, bank->atom_m, bank->atom_l);

    // 3. Unified exact log-sum-exp merge of raw QSA chunks + Hopfield atom splits
    const int n_chunks = (int) ((cap + CHUNK - 1) / CHUNK);
    const long long stride = (long long) qsa_decode_attn_scratch_floats(cap, s);
    const float* part_acc = scratch;
    const float* part_m = scratch + (size_t) n_chunks * s.n_head * HD;
    const float* part_l = part_m + (size_t) n_chunks * s.n_head;
    q4_photon_merge_kernel<<<dim3((unsigned) s.n_head, (unsigned) n_q), HD, 0, st>>>(
        part_acc, part_m, part_l, n_chunks, stride,
        bank->atom_acc, bank->atom_m, bank->atom_l, (int) s.n_head_kv, attn);
    return true;
}
