#include "strata/hy4flash_gguf/dfly.hpp"
#include "strata/hy4flash_gguf/dfly21_schema.hpp"
#include "strata/hy4flash_gguf/dfly_slim.hpp"

#include "strata/artifact/gguf_reader.hpp"
#include "strata/hy4flash_gguf/attention.hpp"
#include "strata/hy4flash_gguf/forward.hpp"
#include "strata/hy4flash_gguf/geometry.hpp"
#include "strata/hy4flash_gguf/kv_cache.hpp"
#include "strata/hy4flash_gguf/mat.hpp"
#include "strata/hy4flash_gguf/model_file.hpp"
#include "strata/kernels/elementwise.hpp"
#include "strata/hy4flash_gguf/own.hpp"
#include "strata/hy4flash_gguf/own_decode.hpp"
#include "strata/hy4flash_gguf/peer_tier.hpp"
#include "strata/kernels/verify_kernels.hpp"
#include "own/act_quant.cuh"
#include "own/bf16_gemv_r4.cuh"
#include "own/dfly_head_v3.cuh"
#include "own/swiglu_math.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <stdexcept>

namespace strata::hy4_flash {

namespace {

constexpr int kF32 = 0, kQ8_0 = 8, kIQ4_NL = 20, kBF16 = 30;
constexpr int kThreads = 256;
constexpr int kRows = DflyDrafter::kMaxK + 1;   // 8 for DFly2.1 (block_size=8)

// Zero-env DFly Head Turbo v3 telemetry counters (accurate across both eager execution & CUDA graph replay).
std::atomic<int> g_v3_iq4_nl_active{0};
std::atomic<uint64_t> g_v3_vram_saved_bytes{0};
std::atomic<uint64_t> g_v3_load_us{0};
std::atomic<uint64_t> g_v3_rv512_hits{0};
std::atomic<uint64_t> g_v3_engaged0_clamp_hits{0};
std::atomic<uint64_t> g_v3_suffix_bypass_rounds{0};
std::atomic<int> g_v3_capture_blocks{0};
std::atomic<uint64_t> g_v3_think_gate_updates{0};
std::atomic<uint64_t> g_v3_answer_gate_updates{0};
std::atomic<int> g_v3_shortlist_k{0};
std::atomic<uint64_t> g_v3_shortlist_tier0_hits{0};
std::atomic<uint64_t> g_v3_shortlist_tier1_fallbacks{0};
std::atomic<uint64_t> g_v3_rope_delta_rounds{0};
std::atomic<uint64_t> g_v3_lm2bit_rounds{0};

int dfly_shortlist_k_cfg() {
    // T2.2 silicon verdict (Rule 2): on all official GSQ-RCO quantized models (output.weight is IQ3_S/Q4_K/IQ4_XS,
    // 152-209 MiB), full-vocab own::mmvq is already ~0.08-0.15 ms/round, so 8K/16K shortlist + row-gather + Tier-1
    // fallback hurt Q3_K TG (-0.6%..-2.9%) and tight-VRAM 5080 acceptance (-13%..-23% tau). Default is strictly 0;
    // opt-in STRATA_HY4_FLASH_DFLY_SHORTLIST=16384 remains available for BF16-head models (0-VRAM indexed GEMV).
    static const int k = [] {
        const char* v = std::getenv("STRATA_HY4_FLASH_DFLY_SHORTLIST");
        if (v == nullptr) return 0;
        const int n = std::atoi(v);
        if (n <= 0) return 0;
        return std::clamp(n, 512, own::DflyActiveVocabShortlist::kMaxShortlist);
    }();
    return k;
}

float dfly_shortlist_margin_cfg() {
    static const float m = [] {
        const char* v = std::getenv("STRATA_HY4_FLASH_DFLY_SHORTLIST_MARGIN");
        if (v == nullptr || *v == '\0') return 1.25f;
        const float f = std::strtof(v, nullptr);
        return (std::isfinite(f) && f >= 0.0f) ? f : 1.25f;
    }();
    return m;
}

unsigned blocks_for(long long n) {
    long long b = (n + kThreads - 1) / kThreads;
    return (unsigned) std::max(1LL, std::min(b, 65535LL));
}

/// x += d * g, the fusion's RAW gate: a learned vector, no sigmoid. Multiply then add, as two roundings.
__global__ void gate_add_k(float* x, const float* d, const float* g, int n) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
        x[i] = __fadd_rn(x[i], __fmul_rn(d[i], g[i]));
}

/// In-place SwiGLU for BF16 FFN/correction down-projections: gate[i] = silu(gate[i]) * up[i].
__global__ void swiglu_inplace_k(float* gate, const float* up, long long n) {
    for (long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += (long long) gridDim.x * blockDim.x)
        gate[i] = __fmul_rn(own::own_silu(gate[i]), up[i]);
}

/// Scale rank-128 logit-correction vector in place by slot_scale[slot_idx] BEFORE out_proj & confidence_head.
__global__ void scale_vec_k(float* v, const float* slot_scales, int slot_idx, int n) {
    const float sc = slot_scales[slot_idx];
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
        v[i] = __fmul_rn(v[i], sc);
}

/// Concatenate [h (n_embd); lc (lc_rank)] for DFly2.1 confidence_head [3200].
__global__ void concat_conf_k(const float* h, const float* lc, float* dst, int n_embd, int lc_rank) {
    const int total = n_embd + lc_rank;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < total; i += gridDim.x * blockDim.x)
        dst[i] = i < n_embd ? h[i] : lc[i - n_embd];
}

__global__ void iota_k(int32_t* p, int n) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) p[i] = i;
}

/// Row j of the drafter's key list: the target's selection for the source row (`n_ctx` cells, -1 padded, all
/// <= a-1), then the block rows a .. a+j, then -1. The kernel enforces causality on its own as well.
__global__ void sel_rows_k(const int32_t* ctx, int n_ctx, int a, int w, int32_t* rows) {
    const int j = blockIdx.x, width = n_ctx + w;
    for (int t = threadIdx.x; t < width; t += blockDim.x) {
        const int b = t - n_ctx;
        rows[(long long) j * width + t] = t < n_ctx ? ctx[t] : (b <= j ? a + b : -1);
    }
}

/// Read the chosen ID on device and gather its embedding for the next slot.
__global__ void row_by_id_k(const uint8_t* src, std::size_t row_bytes, const int32_t* id, int n_rows, uint8_t* dst) {
    const int r = *id;
    const uint8_t* row = src + (std::size_t) (r >= 0 && r < n_rows ? r : 0) * row_bytes;
    for (std::size_t i = blockIdx.x * (std::size_t) blockDim.x + threadIdx.x; i < row_bytes;
         i += (std::size_t) gridDim.x * blockDim.x)
        dst[i] = row[i];
}

/// c = sigmoid(w . h + b), one block.
__global__ void confidence_k(const float* h, const float* w, const float* b, float* out, int n) {
    __shared__ float part[kThreads];
    float s = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) s += h[i] * w[i];
    part[threadIdx.x] = s;
    __syncthreads();
    for (int k = blockDim.x / 2; k > 0; k >>= 1) {
        if ((int) threadIdx.x < k) part[threadIdx.x] += part[threadIdx.x + k];
        __syncthreads();
    }
    if (threadIdx.x == 0) out[0] = 1.f / (1.f + expf(-(part[0] + b[0])));
}

bool dfly_fuse_lc_on() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_HY4_FLASH_DFLY_FUSE_LC");
        return v == nullptr || std::atoi(v) != 0;
    }();
    return on;
}

bool dfly_draft_graph_on() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_HY4_FLASH_DFLY_DRAFT_GRAPH");
        if (v != nullptr && std::atoi(v) == 0) return false;
        const char* g = std::getenv("STRATA_HY4_FLASH_GRAPHS");
        if (g != nullptr && std::atoi(g) == 0) return false;
        for (const char* diag : {"STRATA_HY4_FLASH_SEL_DIAG", "STRATA_HY4_FLASH_SPLIT_CHECK",
                                 "STRATA_HY4_FLASH_FUSED_CHECK"}) {
            const char* d = std::getenv(diag);
            if (d != nullptr && std::atoi(d) != 0) return false;
        }
        return true;
    }();
    return on;
}

struct DraftRoundParams {
    int32_t anchor;
    int32_t a;
    int32_t rope_delta;
    int32_t pad0;
    const float* ctx_hidden;
    const int32_t* ctx_sel[5];
};

__global__ void draft_prep_k(const DraftRoundParams* __restrict__ p, const uint8_t* __restrict__ emb_src,
                             std::size_t emb_row_bytes, int vocab, int n_embd, int w, int n_head,
                             int32_t* __restrict__ d_pos, int32_t* __restrict__ d_pos_rope,
                             int32_t* __restrict__ d_pq,
                             float* __restrict__ d_ctx_hidden, uint8_t* __restrict__ emb_row) {
    const int32_t a = p->a;
    const int32_t rd = p->rope_delta;
    const int32_t r = p->anchor;
    const float* src_h = p->ctx_hidden;
    const uint8_t* row = emb_src + (std::size_t) (r >= 0 && r < vocab ? r : 0) * emb_row_bytes;
    const std::size_t idx0 = (std::size_t) blockIdx.x * blockDim.x + threadIdx.x;
    const std::size_t stride = (std::size_t) gridDim.x * blockDim.x;
    const std::size_t pq_n = (std::size_t) w * (std::size_t) n_head;
    for (std::size_t i = idx0; i < (std::size_t) w; i += stride) {
        d_pos[i] = a + (int32_t) i;
        d_pos_rope[i] = a + rd + (int32_t) i;
        d_pq[i] = a + (int32_t) i + 1;
    }
    for (std::size_t i = idx0; i < pq_n; i += stride)
        d_pq[(std::size_t) w + i] = (int32_t) (i / (std::size_t) w);
    for (std::size_t i = idx0; i < (std::size_t) n_embd; i += stride)
        d_ctx_hidden[i] = src_h[i];
    for (std::size_t i = idx0; i < emb_row_bytes; i += stride)
        emb_row[i] = row[i];
}

__global__ void sel_rows_dev_k(const DraftRoundParams* __restrict__ p, int layer_idx, int n_ctx, int w,
                               int32_t* __restrict__ rows) {
    const int j = (int) blockIdx.x, width = n_ctx + w;
    const int32_t* ctx = p->ctx_sel[layer_idx];
    const int32_t a = p->a;
    for (int t = (int) threadIdx.x; t < width; t += (int) blockDim.x) {
        const int b = t - n_ctx;
        rows[(long long) j * width + t] = t < n_ctx ? ctx[t] : (b <= j ? a + b : -1);
    }
}

__global__ void fill_block_embed_k(float* __restrict__ x, const float* __restrict__ e0,
                                   const float* __restrict__ emask, int n) {
    const int row = (int) blockIdx.y;
    const float* src = (row == 0) ? e0 : emask;
    float* dst = x + (std::size_t) row * n;
    for (int i = (int) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int) gridDim.x * blockDim.x)
        dst[i] = src[i];
}

constexpr int kFusedArgBlocks = 256;

struct FusedArgRow {
    unsigned counter;
    unsigned pad[3];
    float v[kFusedArgBlocks];
    int32_t i[kFusedArgBlocks];
    uint32_t nf[kFusedArgBlocks];
};

struct DraftRoundOut {
    int32_t ids[DflyDrafter::kMaxK];
    float conf[DflyDrafter::kMaxK];
    uint32_t flags[DflyDrafter::kMaxK * kernels::kNonfiniteBlocks];
    float slot0_margin;
};

int own_rms_threads(int cols) { return cols <= 256 ? 64 : cols <= 2048 ? 256 : 512; }

bool dfly_dequant_supported(int type, int cols) {
    if (cols < 1) return false;
    if (type == own::kTypeQ8_0) return cols % 32 == 0;
    if (type == own::kTypeQ4_K || type == own::kTypeQ6_K) return cols % 256 == 0;
    return type == own::kTypeBF16 || type == own::kTypeF16 || type == own::kTypeF32;
}

__device__ __forceinline__ int dfly_dp4a_s8(int a, int b, int c) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610
    return __dp4a(a, b, c);
#else
    int r = c;
    r += ((a << 24) >> 24) * ((b << 24) >> 24);
    r += ((a << 16) >> 24) * ((b << 16) >> 24);
    r += ((a << 8) >> 24) * ((b << 8) >> 24);
    r += (a >> 24) * (b >> 24);
    return r;
#endif
}

__device__ __forceinline__ float dfly_h2f(unsigned bits) {
    return __half2float(__ushort_as_half(static_cast<unsigned short>(bits)));
}

__device__ __forceinline__ void dfly_q8_load_half(const char* wp, int part, float& dw,
                                                  unsigned& v0, unsigned& v1, unsigned& v2, unsigned& v3) {
    dw = dfly_h2f(__ldg(reinterpret_cast<const unsigned short*>(wp)));
    const char* a = wp + 2 + 16 * part;
    const std::uintptr_t ua = reinterpret_cast<std::uintptr_t>(a);
    const char* base = reinterpret_cast<const char*>(ua & ~static_cast<std::uintptr_t>(3));
    const unsigned sh = static_cast<unsigned>(ua & 2u) * 8u;
    const unsigned w0 = __ldg(reinterpret_cast<const unsigned*>(base));
    const unsigned w1 = __ldg(reinterpret_cast<const unsigned*>(base + 4));
    const unsigned w2 = __ldg(reinterpret_cast<const unsigned*>(base + 8));
    const unsigned w3 = __ldg(reinterpret_cast<const unsigned*>(base + 12));
    const unsigned tl = __ldg(reinterpret_cast<const unsigned short*>(a + 14));
    v0 = __funnelshift_r(w0, w1, sh);
    v1 = __funnelshift_r(w1, w2, sh);
    v2 = __funnelshift_r(w2, w3, sh);
    v3 = __funnelshift_r(w3, tl, sh);
}

__device__ __forceinline__ float dfly_dequant_elem(int type, const unsigned char* blocks, long long r, int c,
                                                   int cols) {
    switch (type) {
        case own::kTypeQ8_0: {
            const unsigned char* b = blocks + (r * (cols / 32) + c / 32) * 34;
            const float d = dfly_h2f(b[0] | (b[1] << 8));
            return __fmul_rn(d, (float) (int) (signed char) b[2 + (c & 31)]);
        }
        case own::kTypeQ4_K: {
            const unsigned char* b = blocks + (r * (cols / 256) + c / 256) * 144;
            const int i = c & 255, g = i >> 6, hh = (i >> 5) & 1, l = i & 31, j = 2 * g + hh;
            const float d = dfly_h2f(b[0] | (b[1] << 8)), dmin = dfly_h2f(b[2] | (b[3] << 8));
            const unsigned char* sc = b + 4;
            int s, m;
            if (j < 4) {
                s = sc[j] & 63;
                m = sc[j + 4] & 63;
            } else {
                s = (sc[j + 4] & 15) | ((sc[j - 4] >> 6) << 4);
                m = (sc[j + 4] >> 4) | ((sc[j] >> 6) << 4);
            }
            const unsigned char qb = b[16 + 32 * g + l];
            const int q = hh ? (qb >> 4) : (qb & 15);
            return __fsub_rn(__fmul_rn(__fmul_rn(d, (float) s), (float) q), __fmul_rn(dmin, (float) m));
        }
        case own::kTypeQ6_K: {
            const unsigned char* b = blocks + (r * (cols / 256) + c / 256) * 210;
            const int i = c & 255, n = i >> 7, p = (i >> 5) & 3, l = i & 31;
            const unsigned char qlb = b[64 * n + (p & 1) * 32 + l];
            const int low4 = (p >> 1) ? (qlb >> 4) : (qlb & 15);
            const int high2 = (b[128 + 32 * n + l] >> (2 * p)) & 3;
            const int q = low4 + 16 * high2 - 32;
            const int sc = (int) (signed char) b[192 + 8 * n + 2 * p + (l >> 4)];
            const float d = dfly_h2f(b[208] | (b[209] << 8));
            return __fmul_rn(__fmul_rn(d, (float) sc), (float) q);
        }
        case own::kTypeBF16: {
            const unsigned short* h = reinterpret_cast<const unsigned short*>(blocks) + r * cols + c;
            return __uint_as_float(((unsigned) *h) << 16);
        }
        case own::kTypeF16: {
            const unsigned short* h = reinterpret_cast<const unsigned short*>(blocks) + r * cols + c;
            return dfly_h2f(*h);
        }
        default: {
            return reinterpret_cast<const float*>(blocks)[r * cols + c];
        }
    }
}

__device__ __forceinline__ void dfly_warp_quant_store_dec(float val, char* col_q, float* col_d, float* col_s,
                                                          int blk_idx) {
    const int lane = (int) (threadIdx.x & 31);
    float amax = fabsf(val);
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 16));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 8));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    const bool live = amax >= own::kActFlush;
    const float id = live ? __fdiv_rn(127.0f, amax) : 0.0f;
    float r = own::round_half_away_dev(__fmul_rn(val, id));
    r = fminf(127.0f, fmaxf(-127.0f, r));
    const int qi = static_cast<int>(r);
    const unsigned b0 = static_cast<unsigned>(qi) & 0xffu;
    const unsigned b1 = static_cast<unsigned>(__shfl_down_sync(0xffffffffu, qi, 1)) & 0xffu;
    const unsigned b2 = static_cast<unsigned>(__shfl_down_sync(0xffffffffu, qi, 2)) & 0xffu;
    const unsigned b3 = static_cast<unsigned>(__shfl_down_sync(0xffffffffu, qi, 3)) & 0xffu;
    if ((lane & 3) == 0) {
        const unsigned word = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
        reinterpret_cast<unsigned*>(col_q + 32 * (size_t) blk_idx)[lane >> 2] = word;
    }
    int sq = qi;
    sq += __shfl_xor_sync(0xffffffffu, sq, 16);
    sq += __shfl_xor_sync(0xffffffffu, sq, 8);
    sq += __shfl_xor_sync(0xffffffffu, sq, 4);
    sq += __shfl_xor_sync(0xffffffffu, sq, 2);
    sq += __shfl_xor_sync(0xffffffffu, sq, 1);
    if (lane == 0) {
        const float d = live ? __fdiv_rn(amax, 127.0f) : 0.0f;
        col_d[blk_idx] = d;
        col_s[blk_idx] = __fmul_rn(d, static_cast<float>(sq));
    }
}

__device__ __forceinline__ void dfly_warp_quant_to_smem(float val, int8_t* sq_out, float* sd_out, int blk_idx) {
    const int lane = (int) (threadIdx.x & 31);
    float amax = fabsf(val);
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 16));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 8));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    const bool live = amax >= own::kActFlush;
    const float id = live ? __fdiv_rn(127.0f, amax) : 0.0f;
    float r = own::round_half_away_dev(__fmul_rn(val, id));
    r = fminf(127.0f, fmaxf(-127.0f, r));
    const int qi = static_cast<int>(r);
    const unsigned b0 = static_cast<unsigned>(qi) & 0xffu;
    const unsigned b1 = static_cast<unsigned>(__shfl_down_sync(0xffffffffu, qi, 1)) & 0xffu;
    const unsigned b2 = static_cast<unsigned>(__shfl_down_sync(0xffffffffu, qi, 2)) & 0xffu;
    const unsigned b3 = static_cast<unsigned>(__shfl_down_sync(0xffffffffu, qi, 3)) & 0xffu;
    if ((lane & 3) == 0) {
        const unsigned word = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
        reinterpret_cast<unsigned*>(sq_out + 32 * (size_t) blk_idx)[lane >> 2] = word;
    }
    if (lane == 0) {
        sd_out[blk_idx] = live ? __fdiv_rn(amax, 127.0f) : 0.0f;
    }
}

__global__ __launch_bounds__(kThreads) void draft_prep_fused_k(
    const DraftRoundParams* __restrict__ p, const unsigned char* __restrict__ emb_src, int emb_type,
    int vocab, int n_embd, int w, int n_head, const float* __restrict__ emask,
    int32_t* __restrict__ d_pos, int32_t* __restrict__ d_pos_rope,
    int32_t* __restrict__ d_pq, float* __restrict__ d_ctx_hidden,
    float* __restrict__ e0, float* __restrict__ x) {
    const int32_t a = p->a;
    const int32_t rd = p->rope_delta;
    const int32_t r_raw = p->anchor;
    const long long r = (r_raw >= 0 && r_raw < vocab) ? r_raw : 0;
    const float* src_h = p->ctx_hidden;
    const std::size_t idx0 = (std::size_t) blockIdx.x * blockDim.x + threadIdx.x;
    const std::size_t stride = (std::size_t) gridDim.x * blockDim.x;
    const std::size_t pq_n = (std::size_t) w * (std::size_t) n_head;
    for (std::size_t i = idx0; i < (std::size_t) w; i += stride) {
        d_pos[i] = a + (int32_t) i;
        d_pos_rope[i] = a + rd + (int32_t) i;
        d_pq[i] = a + (int32_t) i + 1;
    }
    for (std::size_t i = idx0; i < pq_n; i += stride)
        d_pq[(std::size_t) w + i] = (int32_t) (i / (std::size_t) w);
    for (std::size_t i = idx0; i < (std::size_t) n_embd; i += stride) {
        d_ctx_hidden[i] = src_h[i];
        const float ev = dfly_dequant_elem(emb_type, emb_src, r, (int) i, n_embd);
        e0[i] = ev;
        x[i] = ev;
        const float mv = emask[i];
        for (int row = 1; row < w; ++row) x[(std::size_t) row * n_embd + i] = mv;
    }
}

__global__ __launch_bounds__(kThreads) void gate_add_fuse012_k(
    float* __restrict__ x, const float* __restrict__ d,
    const float* __restrict__ g0, const float* __restrict__ g1, const float* __restrict__ g2,
    int n, int rows) {
    for (int i = (int) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int) gridDim.x * blockDim.x) {
        const float di = d[i];
        x[i] = __fadd_rn(x[i], __fmul_rn(di, g0[i]));
        if (rows > 1) x[(std::size_t) n + i] = __fadd_rn(x[(std::size_t) n + i], __fmul_rn(di, g1[i]));
        if (rows > 2) x[(std::size_t) 2 * n + i] = __fadd_rn(x[(std::size_t) 2 * n + i], __fmul_rn(di, g2[i]));
    }
}

__device__ __forceinline__ float dfly_rms_inv(float acc, int cols, float eps) {
    __shared__ float warp_sum[32];
    acc = __fadd_rn(acc, __shfl_xor_sync(0xffffffffu, acc, 16));
    acc = __fadd_rn(acc, __shfl_xor_sync(0xffffffffu, acc, 8));
    acc = __fadd_rn(acc, __shfl_xor_sync(0xffffffffu, acc, 4));
    acc = __fadd_rn(acc, __shfl_xor_sync(0xffffffffu, acc, 2));
    acc = __fadd_rn(acc, __shfl_xor_sync(0xffffffffu, acc, 1));
    if ((threadIdx.x & 31) == 0) warp_sum[threadIdx.x >> 5] = acc;
    __syncthreads();
    float total = 0.0f;
    for (int i = 0; i < (int) (blockDim.x >> 5); ++i) total = __fadd_rn(total, warp_sum[i]);
    const float mean = __fdiv_rn(total, (float) cols);
    return __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(mean, eps)));
}

__device__ __forceinline__ void dfly_block_quant_store_dec(const float* snorm, char* col_q, float* col_d, float* col_s,
                                                           int cols, int blk_off) {
    const int warp = (int) (threadIdx.x >> 5), lane = (int) (threadIdx.x & 31);
    const int nwarps = (int) (blockDim.x >> 5);
    const int nb = cols >> 5;
    for (int b = warp; b < nb; b += nwarps) {
        dfly_warp_quant_store_dec(snorm[b * 32 + lane], col_q, col_d, col_s, blk_off + b);
    }
}

__global__ __launch_bounds__(512) void add_rms_norm_and_quant_k(
    float* __restrict__ x_mut, const float* __restrict__ x_ro, const float* __restrict__ delta,
    const float* __restrict__ w, float* __restrict__ out, char* __restrict__ q8,
    int cols, float eps, std::size_t act_row, std::size_t dsz) {
    extern __shared__ float snorm[];
    const long long r = blockIdx.x;
    float* xmr = x_mut ? (x_mut + r * cols) : nullptr;
    const float* xr = x_mut ? xmr : (x_ro + r * cols);
    const float* dr = delta ? (delta + r * cols) : nullptr;
    float acc = 0.0f;
    for (int c = (int) threadIdx.x; c < cols; c += (int) blockDim.x) {
        float v = xr[c];
        if (dr != nullptr) {
            v = __fadd_rn(v, dr[c]);
            xmr[c] = v;
        }
        snorm[c] = v;
        acc = __fmaf_rn(v, v, acc);
    }
    const float inv = dfly_rms_inv(acc, cols, eps);
    float* orow = out ? (out + r * cols) : nullptr;
    for (int c = (int) threadIdx.x; c < cols; c += (int) blockDim.x) {
        float v = __fmul_rn(snorm[c], inv);
        if (w != nullptr) v = __fmul_rn(v, w[c]);
        if (orow != nullptr) orow[c] = v;
        snorm[c] = v;
    }
    if (q8 == nullptr) return;
    __syncthreads();
    char* col_q = q8 + (std::size_t) r * act_row;
    float* col_d = reinterpret_cast<float*>(col_q + cols);
    float* col_s = reinterpret_cast<float*>(col_q + cols + dsz);
    dfly_block_quant_store_dec(snorm, col_q, col_d, col_s, cols, 0);
}

__global__ __launch_bounds__(512) void dual_rms_norm_quant_k(
    const float* __restrict__ x0, const float* __restrict__ w0,
    const float* __restrict__ x1, const float* __restrict__ w1,
    char* __restrict__ q8, int cols, float eps, std::size_t dsz_2n) {
    extern __shared__ float snorm[];
    const int half = (int) blockIdx.x;
    const float* xr = (half == 0) ? x0 : x1;
    const float* wr = (half == 0) ? w0 : w1;
    float acc = 0.0f;
    for (int c = (int) threadIdx.x; c < cols; c += (int) blockDim.x) {
        const float v = xr[c];
        snorm[c] = v;
        acc = __fmaf_rn(v, v, acc);
    }
    const float inv = dfly_rms_inv(acc, cols, eps);
    for (int c = (int) threadIdx.x; c < cols; c += (int) blockDim.x) {
        snorm[c] = __fmul_rn(__fmul_rn(snorm[c], inv), wr[c]);
    }
    __syncthreads();
    float* col_d = reinterpret_cast<float*>(q8 + 2 * (std::size_t) cols);
    float* col_s = reinterpret_cast<float*>(q8 + 2 * (std::size_t) cols + dsz_2n);
    dfly_block_quant_store_dec(snorm, q8, col_d, col_s, cols, half * (cols >> 5));
}

__global__ __launch_bounds__(512) void dequant_emb_rms_norm_quant_k(
    int emb_type, const unsigned char* __restrict__ emb_src, const int32_t* __restrict__ d_id, int vocab,
    const float* __restrict__ w, char* __restrict__ q8, int cols, float eps, std::size_t dsz) {
    extern __shared__ float snorm[];
    const int r_raw = *d_id;
    const long long r = (r_raw >= 0 && r_raw < vocab) ? r_raw : 0;
    float acc = 0.0f;
    for (int c = (int) threadIdx.x; c < cols; c += (int) blockDim.x) {
        const float v = dfly_dequant_elem(emb_type, emb_src, r, c, cols);
        snorm[c] = v;
        acc = __fmaf_rn(v, v, acc);
    }
    const float inv = dfly_rms_inv(acc, cols, eps);
    for (int c = (int) threadIdx.x; c < cols; c += (int) blockDim.x) {
        snorm[c] = __fmul_rn(__fmul_rn(snorm[c], inv), w[c]);
    }
    __syncthreads();
    float* col_d = reinterpret_cast<float*>(q8 + cols);
    float* col_s = reinterpret_cast<float*>(q8 + cols + dsz);
    dfly_block_quant_store_dec(snorm, q8, col_d, col_s, cols, 0);
}

template <int NC>
__global__ __launch_bounds__(128) void lc_gate_up_h_batch_k(
    const char* __restrict__ w_gate, const char* __restrict__ w_up,
    const char* __restrict__ x_h, size_t x_stride, int n, int n_corr, int nc,
    float* __restrict__ acc_h) {
    const int lane = (int) (threadIdx.x & 31);
    const int row = (int) blockIdx.x * 4 + (int) (threadIdx.x >> 5);
    if (row >= n_corr) return;
    const int nb_half = n >> 5;
    const size_t w_row_bytes = (size_t) (2 * nb_half) * 34u;
    const char* wg = w_gate + (size_t) row * w_row_bytes;
    const char* wu = w_up + (size_t) row * w_row_bytes;
    const int part = lane & 1;
    const int bl = lane >> 1;
    float acc_g[NC], acc_u[NC];
#pragma unroll
    for (int j = 0; j < NC; ++j) {
        acc_g[j] = 0.0f;
        acc_u[j] = 0.0f;
    }
    for (int b0 = 0; b0 < nb_half; b0 += 16) {
        const int b = b0 + bl;
        float dw_g, dw_u;
        unsigned vg0, vg1, vg2, vg3, vu0, vu1, vu2, vu3;
        dfly_q8_load_half(wg + 34 * b, part, dw_g, vg0, vg1, vg2, vg3);
        dfly_q8_load_half(wu + 34 * b, part, dw_u, vu0, vu1, vu2, vu3);
#pragma unroll
        for (int j = 0; j < NC; ++j) {
            if (j < nc) {
                const char* xc = x_h + (size_t) j * x_stride;
                const float da = __ldg(reinterpret_cast<const float*>(xc + n + 4 * b));
                const int4 a = __ldg(reinterpret_cast<const int4*>(xc + 32 * (size_t) b + 16 * part));
                int sg = dfly_dp4a_s8(static_cast<int>(vg0), a.x, 0);
                sg = dfly_dp4a_s8(static_cast<int>(vg1), a.y, sg);
                sg = dfly_dp4a_s8(static_cast<int>(vg2), a.z, sg);
                sg = dfly_dp4a_s8(static_cast<int>(vg3), a.w, sg);
                acc_g[j] = __fmaf_rn(static_cast<float>(sg), __fmul_rn(dw_g, da), acc_g[j]);
                int su = dfly_dp4a_s8(static_cast<int>(vu0), a.x, 0);
                su = dfly_dp4a_s8(static_cast<int>(vu1), a.y, su);
                su = dfly_dp4a_s8(static_cast<int>(vu2), a.z, su);
                su = dfly_dp4a_s8(static_cast<int>(vu3), a.w, su);
                acc_u[j] = __fmaf_rn(static_cast<float>(su), __fmul_rn(dw_u, da), acc_u[j]);
            }
        }
    }
#pragma unroll
    for (int j = 0; j < NC; ++j) {
        if (j < nc) {
            float* dst = acc_h + ((size_t) j * n_corr + row) * 64u;
            dst[lane] = acc_g[j];
            dst[32 + lane] = acc_u[j];
        }
    }
}

void launch_lc_gate_up_h_batch(const char* w_gate, const char* w_up, const char* x_h, size_t x_stride,
                               int n, int n_corr, int k, float* acc_h, cudaStream_t s) {
    const unsigned grid = (unsigned) ((n_corr + 3) / 4);
    if (k <= 1) lc_gate_up_h_batch_k<1><<<grid, 128, 0, s>>>(w_gate, w_up, x_h, x_stride, n, n_corr, k, acc_h);
    else if (k <= 2) lc_gate_up_h_batch_k<2><<<grid, 128, 0, s>>>(w_gate, w_up, x_h, x_stride, n, n_corr, k, acc_h);
    else if (k <= 4) lc_gate_up_h_batch_k<4><<<grid, 128, 0, s>>>(w_gate, w_up, x_h, x_stride, n, n_corr, k, acc_h);
    else lc_gate_up_h_batch_k<8><<<grid, 128, 0, s>>>(w_gate, w_up, x_h, x_stride, n, n_corr, k, acc_h);
}

__global__ __launch_bounds__(128) void lc_gate_up_e_swiglu_k(
    const char* __restrict__ w_gate, const char* __restrict__ w_up,
    const char* __restrict__ x_e, const float* __restrict__ acc_h_step,
    float* __restrict__ h_out, int n, int n_corr) {
    const int lane = (int) (threadIdx.x & 31);
    const int row = (int) blockIdx.x * 4 + (int) (threadIdx.x >> 5);
    if (row >= n_corr) return;
    const int nb_half = n >> 5;
    const size_t w_row_bytes = (size_t) (2 * nb_half) * 34u;
    const char* wg = w_gate + (size_t) row * w_row_bytes + (size_t) nb_half * 34u;
    const char* wu = w_up + (size_t) row * w_row_bytes + (size_t) nb_half * 34u;
    const int part = lane & 1;
    const int bl = lane >> 1;
    const float* ah = acc_h_step + (size_t) row * 64u;
    float acc_g = __ldg(ah + lane);
    float acc_u = __ldg(ah + 32 + lane);
    float dw_g, dw_u, da;
    unsigned vg0, vg1, vg2, vg3, vu0, vu1, vu2, vu3;
    int4 a;
    dfly_q8_load_half(wg + 34 * bl, part, dw_g, vg0, vg1, vg2, vg3);
    dfly_q8_load_half(wu + 34 * bl, part, dw_u, vu0, vu1, vu2, vu3);
    da = __ldg(reinterpret_cast<const float*>(x_e + n + 4 * bl));
    a = __ldg(reinterpret_cast<const int4*>(x_e + 32 * (size_t) bl + 16 * part));
    for (int b0 = 0; b0 < nb_half; b0 += 16) {
        const bool more = (b0 + 16 < nb_half);
        float ndw_g = 0.0f, ndw_u = 0.0f, nda = 0.0f;
        unsigned nvg0 = 0, nvg1 = 0, nvg2 = 0, nvg3 = 0, nvu0 = 0, nvu1 = 0, nvu2 = 0, nvu3 = 0;
        int4 na = make_int4(0, 0, 0, 0);
        if (more) {
            const int nb_next = b0 + 16 + bl;
            dfly_q8_load_half(wg + 34 * nb_next, part, ndw_g, nvg0, nvg1, nvg2, nvg3);
            dfly_q8_load_half(wu + 34 * nb_next, part, ndw_u, nvu0, nvu1, nvu2, nvu3);
            nda = __ldg(reinterpret_cast<const float*>(x_e + n + 4 * nb_next));
            na = __ldg(reinterpret_cast<const int4*>(x_e + 32 * (size_t) nb_next + 16 * part));
        }
        int sg = dfly_dp4a_s8(static_cast<int>(vg0), a.x, 0);
        sg = dfly_dp4a_s8(static_cast<int>(vg1), a.y, sg);
        sg = dfly_dp4a_s8(static_cast<int>(vg2), a.z, sg);
        sg = dfly_dp4a_s8(static_cast<int>(vg3), a.w, sg);
        acc_g = __fmaf_rn(static_cast<float>(sg), __fmul_rn(dw_g, da), acc_g);
        int su = dfly_dp4a_s8(static_cast<int>(vu0), a.x, 0);
        su = dfly_dp4a_s8(static_cast<int>(vu1), a.y, su);
        su = dfly_dp4a_s8(static_cast<int>(vu2), a.z, su);
        su = dfly_dp4a_s8(static_cast<int>(vu3), a.w, su);
        acc_u = __fmaf_rn(static_cast<float>(su), __fmul_rn(dw_u, da), acc_u);
        if (!more) break;
        dw_g = ndw_g; vg0 = nvg0; vg1 = nvg1; vg2 = nvg2; vg3 = nvg3;
        dw_u = ndw_u; vu0 = nvu0; vu1 = nvu1; vu2 = nvu2; vu3 = nvu3;
        da = nda; a = na;
    }
    acc_g = __fadd_rn(acc_g, __shfl_xor_sync(0xffffffffu, acc_g, 16));
    acc_g = __fadd_rn(acc_g, __shfl_xor_sync(0xffffffffu, acc_g, 8));
    acc_g = __fadd_rn(acc_g, __shfl_xor_sync(0xffffffffu, acc_g, 4));
    acc_g = __fadd_rn(acc_g, __shfl_xor_sync(0xffffffffu, acc_g, 2));
    acc_g = __fadd_rn(acc_g, __shfl_xor_sync(0xffffffffu, acc_g, 1));
    acc_u = __fadd_rn(acc_u, __shfl_xor_sync(0xffffffffu, acc_u, 16));
    acc_u = __fadd_rn(acc_u, __shfl_xor_sync(0xffffffffu, acc_u, 8));
    acc_u = __fadd_rn(acc_u, __shfl_xor_sync(0xffffffffu, acc_u, 4));
    acc_u = __fadd_rn(acc_u, __shfl_xor_sync(0xffffffffu, acc_u, 2));
    acc_u = __fadd_rn(acc_u, __shfl_xor_sync(0xffffffffu, acc_u, 1));
    if (lane == 0) {
        h_out[row] = __fmul_rn(own::own_silu(acc_g), acc_u);
    }
}

__global__ __launch_bounds__(128) void fused_quant_lc_down_k(
    const float* __restrict__ h_in, const char* __restrict__ w_down, float* __restrict__ out,
    int n_corr, int lc_rank) {
    extern __shared__ unsigned char smem_raw[];
    int8_t* s_q = reinterpret_cast<int8_t*>(smem_raw);
    float* s_d = reinterpret_cast<float*>(smem_raw + n_corr);
    const int warp = (int) (threadIdx.x >> 5);
    const int lane = (int) (threadIdx.x & 31);
    const int nb = n_corr >> 5;
    for (int b = warp; b < nb; b += 4) {
        dfly_warp_quant_to_smem(h_in[b * 32 + lane], s_q, s_d, b);
    }
    __syncthreads();
    const int row = (int) blockIdx.x * 4 + warp;
    if (row >= lc_rank) return;
    const char* wr = w_down + (size_t) row * (size_t) nb * 34u;
    const int part = lane & 1;
    const int bl = lane >> 1;
    float acc = 0.0f;
    for (int b0 = 0; b0 < nb; b0 += 16) {
        const int b = b0 + bl;
        if (b < nb) {
            float dw;
            unsigned v0, v1, v2, v3;
            dfly_q8_load_half(wr + 34 * b, part, dw, v0, v1, v2, v3);
            const float da = s_d[b];
            const int4 a = reinterpret_cast<const int4*>(s_q + 32 * (size_t) b + 16 * part)[0];
            int sum = dfly_dp4a_s8(static_cast<int>(v0), a.x, 0);
            sum = dfly_dp4a_s8(static_cast<int>(v1), a.y, sum);
            sum = dfly_dp4a_s8(static_cast<int>(v2), a.z, sum);
            sum = dfly_dp4a_s8(static_cast<int>(v3), a.w, sum);
            acc = __fmaf_rn(static_cast<float>(sum), __fmul_rn(dw, da), acc);
        }
    }
    acc = __fadd_rn(acc, __shfl_xor_sync(0xffffffffu, acc, 16));
    acc = __fadd_rn(acc, __shfl_xor_sync(0xffffffffu, acc, 8));
    acc = __fadd_rn(acc, __shfl_xor_sync(0xffffffffu, acc, 4));
    acc = __fadd_rn(acc, __shfl_xor_sync(0xffffffffu, acc, 2));
    acc = __fadd_rn(acc, __shfl_xor_sync(0xffffffffu, acc, 1));
    if (lane == 0) out[row] = acc;
}

__global__ __launch_bounds__(kThreads) void confidence_batch_k(
    const float* __restrict__ hs_base, int n,
    const float* __restrict__ lc_all, int lc_rank,
    const float* __restrict__ slot_scale, int lc_slots, bool scale_lc,
    const float* __restrict__ w, const float* __restrict__ b,
    float* __restrict__ out) {
    __shared__ float part[kThreads];
    const int step = (int) blockIdx.x;
    const float* h0 = hs_base + (std::size_t) step * n;
    const float* h1 = (lc_all != nullptr) ? (lc_all + (std::size_t) step * lc_rank) : nullptr;
    const float sc = (scale_lc && slot_scale != nullptr)
                         ? slot_scale[step < lc_slots ? step : (lc_slots - 1)]
                         : 1.0f;
    const int total = n + (h1 != nullptr ? lc_rank : 0);
    float s = 0.f;
    for (int i = (int) threadIdx.x; i < total; i += (int) blockDim.x) {
        float hv;
        if (i < n) {
            hv = h0[i];
        } else {
            hv = h1[i - n];
            if (scale_lc) hv = __fmul_rn(hv, sc);
        }
        s += hv * w[i];
    }
    part[threadIdx.x] = s;
    __syncthreads();
    for (int stride = (int) blockDim.x / 2; stride > 0; stride >>= 1) {
        if ((int) threadIdx.x < stride) part[threadIdx.x] += part[threadIdx.x + stride];
        __syncthreads();
    }
    if (threadIdx.x == 0) out[step] = 1.f / (1.f + expf(-(part[0] + b[0])));
}

__device__ __forceinline__ void dfly_arg_take(float ov, int oi, float& bv, int& bi) {
    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
}

__device__ __forceinline__ void dfly_arg_block(float& bv, int& bi, int none) {
    __shared__ float sv[32];
    __shared__ int si[32];
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_down_sync(0xffffffffu, bv, off);
        const int oi = __shfl_down_sync(0xffffffffu, bi, off);
        dfly_arg_take(ov, oi, bv, bi);
    }
    const int warp = (int) (threadIdx.x >> 5), lane = (int) (threadIdx.x & 31);
    if (lane == 0) { sv[warp] = bv; si[warp] = bi; }
    __syncthreads();
    if (warp == 0) {
        const int nw = (int) (blockDim.x >> 5);
        bv = lane < nw ? sv[lane] : __int_as_float(0xff800000);
        bi = lane < nw ? si[lane] : none;
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_down_sync(0xffffffffu, bv, off);
            const int oi = __shfl_down_sync(0xffffffffu, bi, off);
            dfly_arg_take(ov, oi, bv, bi);
        }
    }
}

__global__ __launch_bounds__(kThreads) void fused_add_argmax_nonfinite_k(
    const float* __restrict__ base, const float* __restrict__ lc, int n,
    int per_block, FusedArgRow* __restrict__ sc, int32_t* __restrict__ out_id, uint32_t* __restrict__ out_flags) {
    const int b = (int) blockIdx.x, nb = (int) gridDim.x;
    const int lo = b * per_block, hi = min(n, lo + per_block);
    float bv = __int_as_float(0xff800000);
    int bi = n;
    int bad = 0;
    for (int v = lo + (int) threadIdx.x; v < hi; v += (int) blockDim.x) {
        const float val = __fadd_rn(base[v], lc[v]);
        bad |= (__float_as_uint(val) & 0x7f800000u) == 0x7f800000u;
        if (val > bv) { bv = val; bi = v; }
    }
    dfly_arg_block(bv, bi, n);
    bad = __syncthreads_or(bad);
    __shared__ bool last;
    if (threadIdx.x == 0) {
        sc->v[b] = bv;
        sc->i[b] = bi;
        sc->nf[b] = bad ? 1u : 0u;
        __threadfence();
        last = atomicAdd(&sc->counter, 1u) == (unsigned) (nb - 1);
    }
    __syncthreads();
    if (!last) return;
    __threadfence();
    bv = __int_as_float(0xff800000);
    bi = n;
    int any_bad = 0;
    if ((int) threadIdx.x < nb) {
        bv = ((volatile const float*) sc->v)[threadIdx.x];
        bi = ((volatile const int32_t*) sc->i)[threadIdx.x];
        any_bad = ((volatile const uint32_t*) sc->nf)[threadIdx.x] != 0u ? 1 : 0;
    }
    dfly_arg_block(bv, bi, n);
    any_bad = __syncthreads_or(any_bad);
    if (threadIdx.x == 0) {
        *out_id = bi < n ? bi : 0;
        sc->counter = 0u;
    }
    if ((int) threadIdx.x < kernels::kNonfiniteBlocks) {
        out_flags[threadIdx.x] = (threadIdx.x == 0 && any_bad) ? 1u : 0u;
    }
}

const char* kLayerNames[] = {
    "attn_norm", "attn_q_a", "attn_q_a_norm", "attn_q_b", "attn_kv_a_mqa", "attn_kv_a_norm", "attn_k_b",
    "attn_v_b", "attn_sinks", "attn_gate", "attn_output", "post_attention_norm", "ffn_norm", "ffn_gate",
    "ffn_up", "ffn_down",
};
enum LayerT {
    L_ATTN_NORM, L_Q_A, L_Q_A_NORM, L_Q_B, L_KV_A, L_KV_NORM, L_K_B, L_V_B, L_SINKS, L_GATE, L_WO, L_POST_NORM,
    L_FFN_NORM, L_FFN_GATE, L_FFN_UP, L_FFN_DOWN, L_COUNT
};
enum GlobalT {
    G_OUT_NORM,
    G_F_ENORM, G_F_HNORM, G_F_EH, G_F_GATE, G_F_GATE1, G_F_GATE2,
    G_C_HNORM, G_C_ENORM, G_C_GATE, G_C_UP, G_C_DOWN,
    G_LC_OUT, G_LC_SLOT_SCALE,
    G_CONF_W, G_CONF_B,
    G_COUNT
};
const char* kGlobalNamesV1[] = {
    "output_norm.weight",
    "dfly_fusion_enorm.weight", "dfly_fusion_hnorm.weight", "dfly_fusion_eh.weight", "dfly_fusion_gate.weight",
    nullptr, nullptr,
    "dfly_correction_hnorm.weight", "dfly_correction_enorm.weight",
    "dfly_correction_gate.weight", "dfly_correction_up.weight", "dfly_correction_down.weight",
    nullptr, nullptr,
    "dfly_confidence.weight", "dfly_confidence.bias",
};
const char* kGlobalNamesV2[] = {
    dfly_schema::kV2OutputNorm,
    dfly_schema::kV2FusionEnorm, dfly_schema::kV2FusionHnorm, dfly_schema::kV2FusionEh,
    dfly_schema::kV2FusionGate, dfly_schema::kV2FusionGate1, dfly_schema::kV2FusionGate2,
    dfly_schema::kV2LcHnorm, dfly_schema::kV2LcEnorm,
    dfly_schema::kV2LcGate, dfly_schema::kV2LcUp, dfly_schema::kV2LcDown,
    dfly_schema::kV2LcOut, dfly_schema::kV2LcSlotScale,
    dfly_schema::kV2ConfWeight, dfly_schema::kV2ConfBias,
};
// Compact DFly2.1 v2 naming (dfly-Q8_0.gguf / dfly-BF16.gguf): dfly_correction_* + dfly_correction_scale.weight.
const char* kGlobalNamesV2Compact[] = {
    "output_norm.weight",
    "dfly_fusion_enorm.weight", "dfly_fusion_hnorm.weight", "dfly_fusion_eh.weight",
    "dfly_fusion_gate.weight", "dfly_fusion_gate1.weight", "dfly_fusion_gate2.weight",
    "dfly_correction_hnorm.weight", "dfly_correction_enorm.weight",
    "dfly_correction_gate.weight", "dfly_correction_up.weight", "dfly_correction_down.weight",
    "dfly_correction_out.weight", "dfly_correction_scale.weight",
    "dfly_confidence.weight", "dfly_confidence.bias",
};

struct Expect {
    std::string name;
    int type;
    std::vector<uint64_t> shape;
};

std::string shape_str(const std::vector<uint64_t>& s) {
    std::string r = "[";
    for (std::size_t i = 0; i < s.size(); ++i) r += (i ? "," : "") + std::to_string(s[i]);
    return r + "]";
}

}  // namespace

const char* dfly_result_name(DflyResult r) {
    switch (r) {
    case DflyResult::ok: return "ok";
    case DflyResult::safe_fallback: return "safe_fallback";
    case DflyResult::abort_request: return "abort_request";
    case DflyResult::restart_worker: return "restart_worker";
    }
    return "?";
}

bool dfly_context_from_capture(const DflyCapture& cap, int row, const std::array<int, 5>& layers,
                               DflyContext& out, std::string& err) {
    out = DflyContext{};
    if (!cap.valid) { err = "dfly context: the capture is not valid"; return false; }
    if (row < 0 || row >= cap.n_rows) {
        err = "dfly context: row " + std::to_string(row) + " outside the capture's " + std::to_string(cap.n_rows);
        return false;
    }
    out.source_pos = cap.pos_begin + row;
    out.hidden = (const float*) cap.hidden + (std::size_t) row * cap.n_embd;
    out.engaged = cap.engaged;
    out.n_sel = cap.engaged ? cap.n_sel : 0;
    if (cap.engaged) {
        for (int i = 0; i < 5; ++i) {
            int at = -1;
            for (std::size_t s = 0; s < cap.sel_blocks.size(); ++s)
                if (cap.sel_blocks[s] == layers[(std::size_t) i]) at = (int) s;
            if (at < 0 || at >= (int) cap.sel.size() || cap.sel[(std::size_t) at] == nullptr) {
                err = "dfly context: the capture holds no selection for target block " +
                      std::to_string(layers[(std::size_t) i]);
                out = DflyContext{};
                return false;
            }
            out.sel[(std::size_t) i] = (const int32_t*) cap.sel[(std::size_t) at] + (std::size_t) row * cap.n_sel;
        }
    }
    out.owner = &cap;
    out.generation = cap.generation;
    return true;
}

struct DflyDrafter::Impl {
    // ---- the drafter's hyper-parameters, from its file
    int schema_ver = 1;
    int n_embd = 0, n_ff = 0, n_head = 0, q_lora = 0, kv_lora = 0, n_rot = 0, qk = 0, nope = 0, v_head = 0;
    int n_corr = 0, lc_rank = 0, lc_slots = 0, conf_dim = 0, top_k = 0, mask_id = -1;
    bool fuse012 = false, has_lc = false, conf_with_lc = false, sample_from_anchor = false;
    float eps = 0.f, rope_base = 0.f;
    std::array<int, 5> file_layers{};
    // ---- what the target geometry says, kept for bind
    int vocab = 0, t_kpool = 0;
    // ---- the weights, one device arena
    void* arena = nullptr;
    std::size_t arena_bytes = 0;
    std::size_t orig_weight_bytes = 0;
    std::size_t vram_saved_bytes = 0;
    bool iq4_nl_active = false;
    double load_ms = 0.0;
    struct Wt { const void* p = nullptr; int type = 0; };
    Wt layer[5][L_COUNT];
    Wt glob[G_COUNT];
    bool is_loaded = false;

    // ---- the binding
    const DenseResidency* res = nullptr;
    KvCache* cache = nullptr;
    DflyTargetWeights tw;
    std::array<int, 5> layers{};
    std::array<void*, 5> kv_ptr{}, pe_ptr{};
    int max_tokens = 0, max_sel = 0, max_drafts = 0;
    cudaStream_t stream = nullptr;
    cudaStream_t aux_stream = nullptr;
    cudaEvent_t ev_gate_fork[5]{};
    cudaEvent_t ev_gate_join[5]{};
    void* scratch = nullptr;
    std::size_t scratch_bytes = 0;
    bool is_bound = false;
    Pending pending;
    std::array<int32_t, kRows> host_pos{};
    std::array<int32_t, kRows> host_pos_rope{};
    std::vector<int32_t> host_pq;                 // MlaPerQuery's two arrays for this round, staged
    bool pq_ok = false;                           // the attention takes every query in one call a stage
    std::size_t emb_row_bytes = 0;                // one row of the target's token_embd

    // scratch views
    int32_t *d_pos = nullptr, *d_pos_rope = nullptr, *d_kv_pos = nullptr, *d_sel = nullptr;
    int32_t *d_pq = nullptr, *d_ids = nullptr;    // [W key counts | W * n_head head map]; the k picks
    uint32_t* d_flags = nullptr;                  // logits_nonfinite_rows, a row a slot
    DraftRoundOut* d_out = nullptr;
    void* arg_sc = nullptr;                       // argmax_rows' partials, zero between launches
    FusedArgRow* fused_arg_sc = nullptr;
    uint8_t* emb_row = nullptr;
    float *emask = nullptr, *e0 = nullptr, *eprev = nullptr;
    float *x = nullptr, *u = nullptr, *attn_out = nullptr, *t = nullptr, *ffn_out = nullptr, *hs = nullptr;
    void *u_q8 = nullptr, *t_q8 = nullptr, *f_q8 = nullptr, *ff_q8 = nullptr, *c_q8 = nullptr, *cff_q8 = nullptr,
         *h_q8 = nullptr, *hs_q8 = nullptr, *lc_q8 = nullptr, *c_h_q8 = nullptr, *c_e_q8 = nullptr;
    float *f_in = nullptr, *f_delta = nullptr;
    void *proj_sc = nullptr, *abs_sc = nullptr, *att_sc = nullptr, *out_sc = nullptr;
    float *absorbed = nullptr, *kqv = nullptr, *gate = nullptr, *up = nullptr;
    float *c_in = nullptr, *cg = nullptr, *cu = nullptr, *c_delta = nullptr, *h_corr = nullptr, *logits = nullptr,
          *base_logits = nullptr, *lc_vec = nullptr, *lc_vec_all = nullptr, *lc_acc_h = nullptr,
          *lc_logits = nullptr, *conf_in = nullptr, *conf = nullptr;
    // Head Turbo v3 buffers (rv=512 candidate gather + T2.2 dynamic active-vocab shortlist)
    int32_t* d_cand_ids = nullptr;
    float* d_cand_base = nullptr;
    uint32_t* d_slot_nf = nullptr;
    int32_t* d_short_ids = nullptr;
    float* d_short_logits = nullptr;
    void* d_short_w = nullptr;
    std::size_t short_row_bytes = 0;
    own::DflyActiveVocabShortlist shortlist;
    int shortlist_k = 0;
    int shortlist_cooldown = 0;
    double shortlist_acc_ema = 1.0;
    int shortlist_obs_rounds = 0;
    bool last_round_used_shortlist = false;
    // W2-3: 94.03 MiB 2-bit Lloyd-Max DFly2.1 LM-head shortlist buffer (packed once on bind)
    own::DflyLm2BitBlock* d_lm_2bit = nullptr;

    struct DraftGraph {
        cudaGraphExec_t exec = nullptr;
        int n_sel = -1;
        bool warm = false;
        bool failed = false;
    };
    DraftGraph graphs[DflyDrafter::kMaxK + 1][2][2]{};
    DraftRoundParams* h_params = nullptr;
    DraftRoundOut* h_out = nullptr;
    DraftRoundParams* d_params = nullptr;
    float* d_ctx_hidden = nullptr;

    ~Impl() { release_binding(); if (arena) cudaFree(arena); }

    void release_binding() {
        if (stream) { cudaStreamSynchronize(stream); }
        if (aux_stream) { cudaStreamSynchronize(aux_stream); }
        for (int ki = 0; ki <= DflyDrafter::kMaxK; ++ki)
            for (int ei = 0; ei < 2; ++ei)
                for (int si = 0; si < 2; ++si) {
                    if (graphs[ki][ei][si].exec) {
                        cudaGraphExecDestroy(graphs[ki][ei][si].exec);
                        graphs[ki][ei][si].exec = nullptr;
                    }
                    graphs[ki][ei][si] = DraftGraph{};
                }
        for (int i = 0; i < 5; ++i) {
            if (ev_gate_join[i]) { cudaEventDestroy(ev_gate_join[i]); ev_gate_join[i] = nullptr; }
            if (ev_gate_fork[i]) { cudaEventDestroy(ev_gate_fork[i]); ev_gate_fork[i] = nullptr; }
        }
        if (aux_stream) { cudaStreamDestroy(aux_stream); aux_stream = nullptr; }
        if (stream) { cudaStreamDestroy(stream); stream = nullptr; }
        if (h_out) { cudaFreeHost(h_out); h_out = nullptr; }
        if (h_params) { cudaFreeHost(h_params); h_params = nullptr; }
        if (d_lm_2bit) { cudaFree(d_lm_2bit); d_lm_2bit = nullptr; }
        if (scratch) { cudaFree(scratch); scratch = nullptr; }
        scratch_bytes = 0;
        res = nullptr; cache = nullptr; tw = DflyTargetWeights{};
        is_bound = false;
        pending = Pending{};
    }

    DflyResult run(int32_t anchor, int a, const DflyContext& ctx, int k, int32_t* draft, float* confidence,
                   std::string& err, int rope_delta);
};

DflyDrafter::DflyDrafter() : p_(std::make_unique<Impl>()) {}
DflyDrafter::~DflyDrafter() = default;

bool DflyDrafter::loaded() const { return p_->is_loaded; }
bool DflyDrafter::bound() const { return p_->is_bound; }
const std::array<int, 5>& DflyDrafter::target_layers() const { return p_->is_bound ? p_->layers : p_->file_layers; }
int DflyDrafter::max_drafts() const { return p_->max_drafts; }
int DflyDrafter::schema_version() const { return p_->schema_ver; }
int DflyDrafter::mask_id() const { return p_->mask_id; }
int DflyDrafter::vocab() const { return p_->vocab; }
std::size_t DflyDrafter::weight_bytes() const { return p_->arena_bytes; }
std::size_t DflyDrafter::scratch_bytes() const { return p_->scratch_bytes; }
bool DflyDrafter::iq4_nl_active() const { return p_->iq4_nl_active; }
std::size_t DflyDrafter::vram_saved_bytes() const { return p_->vram_saved_bytes; }
double DflyDrafter::load_ms() const { return p_->load_ms; }
int DflyDrafter::shortlist_size() const { return p_->shortlist_k; }

void DflyDrafter::reset_shortlist_for_prompt(const int32_t* prompt, std::size_t n_prompt) {
    Impl& m = *p_;
    m.shortlist_cooldown = 0;
    m.shortlist_acc_ema = 1.0;
    m.shortlist_obs_rounds = 0;
    if (m.shortlist_k > 0) m.shortlist.reset_for_prompt(prompt, n_prompt);
}

void DflyDrafter::observe_output_tokens(const int32_t* tokens, std::size_t n_tokens) {
    Impl& m = *p_;
    if (m.shortlist_k > 0) (void) m.shortlist.observe_output_tokens(tokens, n_tokens);
}

void DflyDrafter::observe_round_outcome(int kv, int accepted) {
    Impl& m = *p_;
    if (m.shortlist_k <= 0 || kv <= 0) return;
    if (m.shortlist_cooldown > 0) {
        --m.shortlist_cooldown;
        return;
    }
    if (!m.last_round_used_shortlist) return;
    const double rate = static_cast<double>(accepted) / static_cast<double>(kv);
    m.shortlist_acc_ema = 0.75 * m.shortlist_acc_ema + 0.25 * rate;
    ++m.shortlist_obs_rounds;
    if (m.shortlist_obs_rounds >= 8 && m.shortlist_acc_ema < 0.45) {
        m.shortlist_cooldown = 16;
        m.shortlist_acc_ema = 0.75;
        m.shortlist_obs_rounds = 0;
    }
}

DflyTurboV3Stats dfly_turbo_v3_stats() noexcept {
    DflyTurboV3Stats st{};
    st.iq4_nl_active = g_v3_iq4_nl_active.load(std::memory_order_relaxed);
    st.vram_saved_mib = static_cast<double>(g_v3_vram_saved_bytes.load(std::memory_order_relaxed)) / (1024.0 * 1024.0);
    st.load_ms = static_cast<double>(g_v3_load_us.load(std::memory_order_relaxed)) / 1000.0;
    st.rv512_hits = g_v3_rv512_hits.load(std::memory_order_relaxed);
    st.engaged0_clamp_hits = g_v3_engaged0_clamp_hits.load(std::memory_order_relaxed);
    st.suffix_bypass_rounds = g_v3_suffix_bypass_rounds.load(std::memory_order_relaxed);
    st.capture_blocks = g_v3_capture_blocks.load(std::memory_order_relaxed);
    st.think_gate_updates = g_v3_think_gate_updates.load(std::memory_order_relaxed);
    st.answer_gate_updates = g_v3_answer_gate_updates.load(std::memory_order_relaxed);
    st.shortlist_k = g_v3_shortlist_k.load(std::memory_order_relaxed);
    st.shortlist_tier0_hits = g_v3_shortlist_tier0_hits.load(std::memory_order_relaxed);
    st.shortlist_tier1_fallbacks = g_v3_shortlist_tier1_fallbacks.load(std::memory_order_relaxed);
    st.rope_delta_rounds = g_v3_rope_delta_rounds.load(std::memory_order_relaxed);
    st.lm2bit_rounds = g_v3_lm2bit_rounds.load(std::memory_order_relaxed);
    return st;
}

void dfly_turbo_v3_stats_reset() noexcept {
    g_v3_rv512_hits.store(0, std::memory_order_relaxed);
    g_v3_engaged0_clamp_hits.store(0, std::memory_order_relaxed);
    g_v3_suffix_bypass_rounds.store(0, std::memory_order_relaxed);
    g_v3_think_gate_updates.store(0, std::memory_order_relaxed);
    g_v3_answer_gate_updates.store(0, std::memory_order_relaxed);
    g_v3_shortlist_tier0_hits.store(0, std::memory_order_relaxed);
    g_v3_shortlist_tier1_fallbacks.store(0, std::memory_order_relaxed);
    g_v3_rope_delta_rounds.store(0, std::memory_order_relaxed);
    g_v3_lm2bit_rounds.store(0, std::memory_order_relaxed);
}

void dfly_turbo_v3_record_loop_stats(uint64_t suffix_bypass_delta, int capture_blocks,
                                     uint64_t think_updates_delta, uint64_t answer_updates_delta) noexcept {
    g_v3_suffix_bypass_rounds.fetch_add(suffix_bypass_delta, std::memory_order_relaxed);
    if (capture_blocks > 0) g_v3_capture_blocks.store(capture_blocks, std::memory_order_relaxed);
    g_v3_think_gate_updates.fetch_add(think_updates_delta, std::memory_order_relaxed);
    g_v3_answer_gate_updates.fetch_add(answer_updates_delta, std::memory_order_relaxed);
}
const DflyDrafter::Pending& DflyDrafter::pending() const { return p_->pending; }
void DflyDrafter::drop_pending() { p_->pending = Pending{}; }
bool DflyDrafter::consume_pending(int a, int verify_w, uint64_t generation, std::string& err) {
    const Pending& p = p_->pending;
    if (!p.active) { err = "no proposal is pending"; return false; }
    if (p.a != a || p.generation != generation) {
        err = "the pending proposal is at " + std::to_string(p.a) + " (generation " + std::to_string(p.generation) +
              "), not at " + std::to_string(a) + " (generation " + std::to_string(generation) + ")";
        return false;
    }
    if (verify_w < 1 || verify_w > p.w) {
        err = "a verify of " + std::to_string(verify_w) + " rows is not a prefix of the " + std::to_string(p.w) +
              " the proposal wrote";
        return false;
    }
    p_->pending = Pending{};
    return true;
}

bool DflyDrafter::load(const std::string& path, const Geometry& g, std::string& err) {
    Impl& m = *p_;
    if (m.is_loaded) { err = "dfly load: already loaded"; return false; }
    const std::string P = "dfly load: " + path + ": ";
    try {
        const strata::GgufFile f(path);
        const auto key = [&](const std::string& k) { return f.get(k); };
        const std::string A = "hy_v4_next_dfly.";
        std::vector<std::string> bad;
        const auto is_int_type = [](MetaType t) {
            return t == MetaType::U32 || t == MetaType::I32 ||
                   t == MetaType::U64 || t == MetaType::I64 ||
                   t == MetaType::U16 || t == MetaType::I16 ||
                   t == MetaType::U8  || t == MetaType::I8;
        };
        const auto is_signed_int = [](MetaType t) {
            return t == MetaType::I32 || t == MetaType::I64 ||
                   t == MetaType::I16 || t == MetaType::I8;
        };
        const auto u_req = [&](const std::string& k) -> uint64_t {
            const strata::MetaValue* v = key(k);
            if (v == nullptr) { bad.push_back("missing key " + k); return 0; }
            if (!is_int_type(v->type)) { bad.push_back("key " + k + " has the wrong type"); return 0; }
            if (is_signed_int(v->type) && static_cast<int64_t>(v->u) < 0) {
                bad.push_back("key " + k + " is negative");
                return 0;
            }
            return v->u;
        };
        const auto u_opt = [&](const std::string& k, uint64_t fallback) -> uint64_t {
            const strata::MetaValue* v = key(k);
            if (v == nullptr) return fallback;
            if (!is_int_type(v->type)) { bad.push_back("key " + k + " has the wrong type"); return 0; }
            if (is_signed_int(v->type) && static_cast<int64_t>(v->u) < 0) {
                bad.push_back("key " + k + " is negative");
                return 0;
            }
            return v->u;
        };
        const auto bool_opt = [&](const std::string& k, bool fallback) -> bool {
            const strata::MetaValue* v = key(k);
            if (v == nullptr) return fallback;
            if (v->type == MetaType::BOOL || is_int_type(v->type)) return v->u != 0;
            bad.push_back("key " + k + " has the wrong type");
            return false;
        };
        const auto fl_opt = [&](const std::string& k, float fallback) -> float {
            const strata::MetaValue* v = key(k);
            if (v == nullptr) return fallback;
            if (v->type != MetaType::F32 && v->type != MetaType::F64) {
                bad.push_back("non-float key " + k);
                return 0.f;
            }
            return (float) v->f;
        };
        const auto str_opt = [&](const std::string& k, const std::string& fallback) -> std::string {
            const strata::MetaValue* v = key(k);
            if (v == nullptr) return fallback;
            if (v->type != MetaType::STRING) { bad.push_back("non-string key " + k); return ""; }
            return v->s;
        };
        const auto arr_opt = [&](const std::string& k, const std::vector<uint64_t>& fallback) -> std::vector<uint64_t> {
            const strata::MetaValue* v = key(k);
            if (v == nullptr) return fallback;
            std::vector<uint64_t> r;
            const bool int_elem = is_int_type(v->elem);
            if (v->type != MetaType::ARRAY || !int_elem || v->count != v->items.size()) {
                bad.push_back("non-int-array key " + k);
                return r;
            }
            for (const auto& it : v->items) {
                if (is_signed_int(v->elem) && static_cast<int64_t>(it.u) < 0) {
                    bad.push_back("negative entry in " + k);
                    return r;
                }
                r.push_back(it.u);
            }
            return r;
        };
        const auto shape_dim = [&](const std::string& name, std::size_t idx, uint64_t def) -> uint64_t {
            const strata::TensorInfo* t = f.find(name);
            return (t != nullptr && idx < t->shape.size() && t->shape[idx] > 0) ? t->shape[idx] : def;
        };
        {
            const strata::MetaValue* arch = key("general.architecture");
            if (arch == nullptr || arch->s != "hy_v4_next_dfly") {
                err = P + "general.architecture is not hy_v4_next_dfly";
                return false;
            }
        }
        const uint64_t schema = u_req(A + "schema_version");
        const bool is_v2 = (schema == dfly_schema::kSchemaV2_Dfly21);
        const bool compact_v2 = is_v2 && f.find("dfly_correction_out.weight") != nullptr &&
                                f.find(dfly_schema::kV2LcOut) == nullptr;
        const char* const* gnames = is_v2 ? (compact_v2 ? kGlobalNamesV2Compact : kGlobalNamesV2) : kGlobalNamesV1;

        const uint64_t def_heads = g.layers.size() > 25 ? (uint64_t) g.layers[25].n_heads : 32u;
        const uint64_t block_size = u_opt(A + "block_size", is_v2 ? (uint64_t) dfly_schema::kDfly21BlockSize : 6u);
        const uint64_t n_layer = u_opt(A + "block_count", (uint64_t) dfly_schema::kDfly21Layers);
        const uint64_t n_embd = u_opt(A + "embedding_length", shape_dim("output_norm.weight", 0, (uint64_t) g.hidden_dim));
        const uint64_t n_ff = u_opt(A + "feed_forward_length", shape_dim("blk.0.ffn_gate.weight", 1, 9216u));
        const uint64_t n_head = u_opt(A + "attention.head_count", shape_dim("blk.0.attn_sinks.weight", 0, def_heads));
        const uint64_t n_head_kv = u_opt(A + "attention.head_count_kv", 1u);
        const uint64_t q_lora = u_opt(A + "attention.q_lora_rank",
                                      shape_dim("blk.0.attn_q_a.weight", 1, (uint64_t) g.q_lora_rank));
        const uint64_t kv_lora = u_opt(A + "attention.kv_lora_rank",
                                       shape_dim("blk.0.attn_kv_a_norm.weight", 0, (uint64_t) g.kv_lora_rank));
        const uint64_t n_rot = u_opt(A + "rope.dimension_count", (uint64_t) g.rope_dim);
        const uint64_t key_len = u_opt(A + "attention.key_length",
                                       shape_dim("blk.0.attn_kv_a_mqa.weight", 1, kv_lora + n_rot));
        const uint64_t val_len = u_opt(A + "attention.value_length", kv_lora);
        const uint64_t def_nope = shape_dim("blk.0.attn_k_b.weight", 0,
                                            g.qk_head_dim > g.rope_dim ? (uint64_t) (g.qk_head_dim - g.rope_dim) : 192u);
        const uint64_t k_mla = u_opt(A + "attention.key_length_mla", def_nope + n_rot);
        const uint64_t v_mla = u_opt(A + "attention.value_length_mla",
                                     shape_dim("blk.0.attn_v_b.weight", 1, (uint64_t) g.v_head_dim));
        const uint64_t top_k = u_opt(A + "target_index_top_k", (uint64_t) g.idx_top_k);
        const uint64_t mask = u_opt("tokenizer.ggml.mask_token_id", (uint64_t) dfly_schema::kDfly21MaskTokenId);

        const uint64_t infer_lc_rank = is_v2
            ? shape_dim(gnames[G_LC_OUT], 0, shape_dim(gnames[G_C_DOWN], 1, 0u))
            : 0u;
        const uint64_t infer_corr = shape_dim(gnames[G_C_GATE], 1, 0u);
        const uint64_t infer_slots = is_v2
            ? shape_dim(gnames[G_LC_SLOT_SCALE], 0, block_size >= 2 ? block_size - 1 : 0u)
            : 0u;
        const uint64_t lc_rank = is_v2 ? u_opt(A + "logit_correction_rank", infer_lc_rank) : 0u;
        const uint64_t n_corr = is_v2
            ? u_opt(A + "logit_correction_length", infer_corr)
            : u_opt(A + "hidden_correction_length", infer_corr);
        const uint64_t lc_slots = is_v2 ? u_opt(A + "logit_correction_num_slots", infer_slots) : 0u;
        const bool causal = bool_opt(A + "attention.causal", true);
        const bool infer_has_conf = f.find(gnames[G_CONF_W]) != nullptr && f.find(gnames[G_CONF_B]) != nullptr;
        const bool has_conf = bool_opt(A + "has_confidence_head", infer_has_conf);
        const bool infer_has_lc = is_v2 && (f.find(gnames[G_LC_OUT]) != nullptr) && lc_rank > 0;
        const bool has_lc = is_v2 ? bool_opt(A + "has_logit_correction", infer_has_lc) : false;
        const bool infer_conf_lc = (shape_dim(gnames[G_CONF_W], 0, 0u) == n_embd + lc_rank);
        const bool conf_with_lc = is_v2 ? bool_opt(A + "confidence_head_with_lc", infer_conf_lc) : false;
        const bool sample_from_anchor = bool_opt(A + "sample_from_anchor", is_v2);
        const float rope_base = fl_opt(A + "rope.freq_base", g.rope_theta_sparse);
        const float eps = fl_opt(A + "attention.layer_norm_rms_epsilon",
                                 g.rms_norm_eps > 0.f ? g.rms_norm_eps : 1e-5f);
        const std::string fusion = str_opt(A + "mtp_fusion", is_v2 ? "fuse012" : "slot0");
        const std::string rope_layout = str_opt(A + "rope_layout", "norm_adjacent");
        const std::vector<uint64_t> default_layers = {25, 29, 33, 37, 41};
        const std::vector<uint64_t> kv_layers = arr_opt(A + "target_kv_layers", default_layers);
        const std::vector<uint64_t> ix_layers = arr_opt(A + "target_index_layers", kv_layers);
        const strata::MetaValue* toks = key("tokenizer.ggml.tokens");
        if (!bad.empty()) { err = P + bad.front(); return false; }

        // ---- schema v1 (DFly2.0) and schema v2 (DFly2.1) semantics, then agreement with the target
        const auto need = [&](bool ok, const std::string& what) { if (!ok) bad.push_back(what); };
        need(schema == dfly_schema::kSchemaV1_Dfly20 || schema == dfly_schema::kSchemaV2_Dfly21,
             "schema_version " + std::to_string(schema) + ", expected 1 (DFly2.0) or 2 (DFly2.1)");
        need(block_size >= 2, "block_size " + std::to_string(block_size) + " must be >= 2");
        if (block_size >= 2) m.max_drafts = (int) std::min<uint64_t>(block_size - 1, kMaxK);
        need(causal, "attention.causal is false; only the causal schema is supported");
        need(has_conf, "has_confidence_head is false");
        if (is_v2) {
            need(fusion == "fuse012", "mtp_fusion '" + fusion + "', expected 'fuse012' for DFly2.1");
            need(has_lc, "has_logit_correction is false in schema v2");
            need(lc_rank > 0 && lc_rank % 32 == 0, "logit_correction_rank must be a positive multiple of 32");
            need(lc_slots >= (uint64_t) m.max_drafts, "logit_correction_num_slots smaller than max_drafts");
        } else {
            need(fusion == "slot0", "mtp_fusion '" + fusion + "', expected 'slot0' for DFly2.0");
        }
        need(rope_layout == "norm_adjacent", "rope_layout '" + rope_layout + "', expected 'norm_adjacent'");
        need(n_layer == 5, "block_count " + std::to_string(n_layer) + ", expected 5");
        need(n_head_kv == 1, "head_count_kv must be 1");
        need(key_len == kv_lora + n_rot, "key_length must be kv_lora_rank + rope.dimension_count");
        need(val_len == kv_lora, "value_length must be kv_lora_rank");
        need(k_mla > n_rot, "key_length_mla must exceed rope.dimension_count");
        need(std::isfinite(eps) && eps > 0.f, "layer_norm_rms_epsilon must be finite and > 0");
        need(std::isfinite(rope_base) && rope_base > 0.f, "rope.freq_base must be finite and > 0");
        need(kv_layers.size() == 5 && kv_layers == ix_layers, "target_kv_layers must be 5 entries equal to target_index_layers");
        const std::vector<uint64_t> prod = {25, 29, 33, 37, 41};
        need(kv_layers == prod, "target_kv_layers differ from [25,29,33,37,41], the only pairing this build supports");
        // the target
        const int n_trunk = (int) g.layers.size() - g.n_mtp_blocks;
        need((int) n_embd == g.hidden_dim, "embedding_length differs from the target's");
        need((int) kv_lora == g.kv_lora_rank, "kv_lora_rank differs from the target's");
        need((int) n_rot == g.rope_dim, "rope.dimension_count differs from the target's");
        need((int) top_k == g.idx_top_k, "target_index_top_k differs from the target's indexer top_k");
        need(g.idx_kpool == 4 && g.idx_select_tail, "the target's indexer must have kpool 4 and the forced tail");
        need(rope_base == g.rope_theta_sparse, "rope.freq_base differs from the target's sparse layers");
        need(mask < (uint64_t) g.vocab_size, "mask_token_id outside the target vocab");
        if (toks != nullptr) {
            need(toks->type == MetaType::ARRAY && toks->count == (uint64_t) g.vocab_size,
                 "tokenizer.ggml.tokens count differs from the target vocab");
        }
        for (uint64_t l : kv_layers) {
            if ((int) l >= n_trunk) { need(false, "target layer " + std::to_string(l) + " is not a trunk block"); continue; }
            const LayerSpec& ls = g.layers[(std::size_t) l];
            need(ls.attention == Attention::Sparse && ls.has_indexer,
                 "target layer " + std::to_string(l) + " is not a full-attention layer with an indexer");
            need(ls.n_heads == (int) n_head, "target layer " + std::to_string(l) + " has another head count");
        }
        // unknown keys of this architecture
        for (const auto& kv : f.metadata()) {
            if (kv.first.rfind(A, 0) != 0) continue;
            bool ok = false;
            for (const char* k : dfly_schema::kKnownArchKeys) ok = ok || kv.first == A + k;
            need(ok, "unknown key " + kv.first);
        }
        if (!bad.empty()) { err = P + bad.front() + (bad.size() > 1 ? " (+" + std::to_string(bad.size() - 1) + " more)" : ""); return false; }

        m.schema_ver = (int) schema;
        m.n_embd = (int) n_embd; m.n_ff = (int) n_ff; m.n_head = (int) n_head; m.q_lora = (int) q_lora;
        m.kv_lora = (int) kv_lora; m.n_rot = (int) n_rot; m.qk = (int) k_mla; m.nope = (int) (k_mla - n_rot);
        m.v_head = (int) v_mla; m.n_corr = (int) n_corr; m.lc_rank = (int) lc_rank; m.lc_slots = (int) lc_slots;
        m.fuse012 = (fusion == "fuse012"); m.has_lc = has_lc; m.conf_with_lc = conf_with_lc;
        m.sample_from_anchor = sample_from_anchor;
        m.conf_dim = (int) n_embd + (conf_with_lc ? (int) lc_rank : 0);
        m.top_k = (int) top_k; m.mask_id = (int) mask;
        m.eps = eps; m.rope_base = rope_base; m.vocab = g.vocab_size; m.t_kpool = g.idx_kpool;
        for (int i = 0; i < 5; ++i) m.file_layers[(std::size_t) i] = (int) kv_layers[(std::size_t) i];

        // ---- tensors: 92 (schema v1 DFly2.0) or 96 (schema v2 DFly2.1)
        const uint64_t E = n_embd, H = n_head, V = (uint64_t) g.vocab_size;
        // Matrix type may be Q8_0 (type 8) or BF16 (type 30); -1 in Expect means Q8_0 or BF16.
        constexpr int kMatType = -1;
        std::vector<Expect> want;
        for (int i = 0; i < 5; ++i) {
            const std::string b = "blk." + std::to_string(i) + ".";
            const std::vector<Expect> l = {
                {b + "attn_norm.weight", kF32, {E}},
                {b + "attn_q_a.weight", kMatType, {E, q_lora}},
                {b + "attn_q_a_norm.weight", kF32, {q_lora}},
                {b + "attn_q_b.weight", kMatType, {q_lora, H * k_mla}},
                {b + "attn_kv_a_mqa.weight", kMatType, {E, kv_lora + n_rot}},
                {b + "attn_kv_a_norm.weight", kF32, {kv_lora}},
                {b + "attn_k_b.weight", kMatType, {k_mla - n_rot, kv_lora, H}},
                {b + "attn_v_b.weight", kMatType, {kv_lora, v_mla, H}},
                {b + "attn_sinks.weight", kF32, {H}},
                {b + "attn_gate.weight", kMatType, {E, H * v_mla}},
                {b + "attn_output.weight", kMatType, {H * v_mla, E}},
                {b + "post_attention_norm.weight", kF32, {E}},
                {b + "ffn_norm.weight", kF32, {E}},
                {b + "ffn_gate.weight", kMatType, {E, n_ff}},
                {b + "ffn_up.weight", kMatType, {E, n_ff}},
                {b + "ffn_down.weight", kMatType, {n_ff, E}},
            };
            want.insert(want.end(), l.begin(), l.end());
        }
        std::vector<Expect> gl = {
            {gnames[G_OUT_NORM], kF32, {E}},
            {gnames[G_F_ENORM], kF32, {E}},
            {gnames[G_F_HNORM], kF32, {E}},
            {gnames[G_F_EH], kMatType, {2 * E, E}},
            {gnames[G_F_GATE], kF32, {E}},
        };
        if (is_v2) {
            gl.push_back({gnames[G_F_GATE1], kF32, {E}});
            gl.push_back({gnames[G_F_GATE2], kF32, {E}});
            gl.push_back({gnames[G_C_HNORM], kF32, {E}});
            gl.push_back({gnames[G_C_ENORM], kF32, {E}});
            gl.push_back({gnames[G_C_GATE], kMatType, {2 * E, n_corr}});
            gl.push_back({gnames[G_C_UP], kMatType, {2 * E, n_corr}});
            gl.push_back({gnames[G_C_DOWN], kMatType, {n_corr, lc_rank}});
            gl.push_back({gnames[G_LC_OUT], kMatType, {lc_rank, V}});
            gl.push_back({gnames[G_LC_SLOT_SCALE], kF32, {lc_slots}});
            gl.push_back({gnames[G_CONF_W], kF32, {(uint64_t) m.conf_dim}});
            gl.push_back({gnames[G_CONF_B], kF32, {1}});
        } else {
            gl.push_back({gnames[G_C_HNORM], kF32, {E}});
            gl.push_back({gnames[G_C_ENORM], kF32, {E}});
            gl.push_back({gnames[G_C_GATE], kMatType, {2 * E, n_corr}});
            gl.push_back({gnames[G_C_UP], kMatType, {2 * E, n_corr}});
            gl.push_back({gnames[G_C_DOWN], kMatType, {n_corr, E}});
            gl.push_back({gnames[G_CONF_W], kF32, {E}});
            gl.push_back({gnames[G_CONF_B], kF32, {1}});
        }
        want.insert(want.end(), gl.begin(), gl.end());
        if (f.tensors().size() != want.size()) {
            err = P + std::to_string(f.tensors().size()) + " tensors, expected " + std::to_string(want.size());
            return false;
        }
        const auto t_load0 = std::chrono::steady_clock::now();
        const bool want_slim = dfly_slim::slim_enabled_default();
        std::map<std::string, std::size_t> offset;
        std::map<std::string, int> dst_types;
        std::map<std::string, std::size_t> slim_host_off;
        std::size_t total = 0;
        std::size_t orig_total = 0;
        std::size_t slim_host_bytes = 0;
        int n_slimmed = 0;
        int n_native_iq4 = 0;
        for (const Expect& x : want) {
            const strata::TensorInfo* t = f.find(x.name);
            if (t == nullptr) { err = P + "missing tensor " + x.name; return false; }
            std::vector<uint64_t> shape = t->shape;
            if (x.name == gnames[G_CONF_W] && shape.size() == 2 && shape[1] == 1) shape.pop_back();
            const int src_type = (int) t->type;
            const bool type_match = x.type == kMatType
                ? (src_type == kQ8_0 || src_type == kBF16 || src_type == kIQ4_NL)
                : (src_type == x.type);
            if (!type_match) {
                err = P + x.name + " has type " + t->type_name() + ", expected " +
                      (x.type == kF32 ? "F32" : "Q8_0/IQ4_NL/BF16");
                return false;
            }
            if (shape != x.shape) {
                err = P + x.name + " has shape " + shape_str(t->shape) + ", expected " + shape_str(x.shape);
                return false;
            }
            const uint64_t src_bytes = hy4_tensor_payload_bytes(*t);
            if (src_bytes == 0 || t->offset + src_bytes + f.data_start() > f.file_size()) {
                err = P + x.name + " lies outside the file";
                return false;
            }
            const bool do_slim = want_slim && dfly_slim::should_slim_tensor(x.name, src_type) &&
                                 (src_bytes % dfly_slim::kQ8BlockBytes == 0);
            const int dst_type = do_slim ? kIQ4_NL : src_type;
            const std::size_t dst_bytes = do_slim
                ? (std::size_t) (src_bytes / dfly_slim::kQ8BlockBytes) * dfly_slim::kIq4BlockBytes
                : (std::size_t) src_bytes;
            if (do_slim) {
                slim_host_off[x.name] = slim_host_bytes;
                slim_host_bytes += dst_bytes;
                ++n_slimmed;
            } else if (src_type == kIQ4_NL) {
                ++n_native_iq4;
            }
            offset[x.name] = total;
            dst_types[x.name] = dst_type;
            orig_total += ((std::size_t) src_bytes + 255) & ~(std::size_t) 255;
            total += (dst_bytes + 255) & ~(std::size_t) 255;
        }
        // Single-barrier multi-threaded Q8_0 -> Hybrid IQ4_NL transcoding on host (< 120 ms for 848 MiB -> 449 MiB).
        // Use uninitialized buffer so worker threads first-touch their slices in parallel (zero main-thread calloc stall!).
        std::unique_ptr<uint8_t[]> slim_host;
        if (slim_host_bytes > 0) {
            slim_host.reset(new uint8_t[slim_host_bytes]);
            std::vector<dfly_slim::TranscodeJob> jobs;
            jobs.reserve((std::size_t) n_slimmed);
            for (const Expect& x : want) {
                const auto it = slim_host_off.find(x.name);
                if (it == slim_host_off.end()) continue;
                const strata::TensorInfo* t = f.find(x.name);
                const uint64_t src_bytes = hy4_tensor_payload_bytes(*t);
                jobs.push_back(dfly_slim::TranscodeJob{
                    f.tensor_data(*t),
                    slim_host.get() + it->second,
                    (std::size_t) (src_bytes / dfly_slim::kQ8BlockBytes),
                });
            }
            dfly_slim::transcode_batch_q8_0_to_iq4_nl(jobs);
        }
        if (cudaMalloc(&m.arena, total) != cudaSuccess) {
            cudaGetLastError();
            m.arena = nullptr;
            err = P + "cannot allocate " + std::to_string(total >> 20) + " MiB for the weights";
            return false;
        }
        m.arena_bytes = total;
        m.orig_weight_bytes = orig_total;
        m.vram_saved_bytes = orig_total > total ? (orig_total - total) : 0;
        m.iq4_nl_active = (n_slimmed > 0 || n_native_iq4 > 0);
        for (const Expect& x : want) {
            const strata::TensorInfo* t = f.find(x.name);
            char* dst = (char*) m.arena + offset[x.name];
            const auto sit = slim_host_off.find(x.name);
            const void* src_ptr = (sit != slim_host_off.end()) ? (const void*) (slim_host.get() + sit->second)
                                                               : f.tensor_data(*t);
            const std::size_t copy_bytes = (sit != slim_host_off.end())
                ? (std::size_t) (hy4_tensor_payload_bytes(*t) / dfly_slim::kQ8BlockBytes) * dfly_slim::kIq4BlockBytes
                : (std::size_t) hy4_tensor_payload_bytes(*t);
            if (cudaMemcpyAsync(dst, src_ptr, copy_bytes, cudaMemcpyHostToDevice, 0) != cudaSuccess) {
                cudaGetLastError();
                err = P + "upload of " + x.name + " failed";
                return false;
            }
        }
        if (cudaStreamSynchronize(0) != cudaSuccess) {
            cudaGetLastError();
            err = P + "upload sync failed";
            return false;
        }
        m.load_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_load0).count();
        g_v3_iq4_nl_active.store(m.iq4_nl_active ? 1 : 0, std::memory_order_relaxed);
        g_v3_vram_saved_bytes.store((uint64_t) m.vram_saved_bytes, std::memory_order_relaxed);
        g_v3_load_us.store((uint64_t) std::max(0.0, m.load_ms * 1000.0), std::memory_order_relaxed);
        for (int i = 0; i < 5; ++i)
            for (int l = 0; l < L_COUNT; ++l) {
                const std::string n = "blk." + std::to_string(i) + "." + kLayerNames[l] + ".weight";
                m.layer[i][l] = {(char*) m.arena + offset[n], dst_types[n]};
            }
        for (int gi = 0; gi < G_COUNT; ++gi) {
            if (gnames[gi] != nullptr)
                m.glob[gi] = {(char*) m.arena + offset[gnames[gi]], dst_types[gnames[gi]]};
            else
                m.glob[gi] = {nullptr, 0};
        }
        std::fprintf(stderr, "HY4_FLASH_DFLY loaded schema=v%d (%s) block_size=%llu max_drafts=%d fusion=%s anchor=%d %zu MiB\n",
                     m.schema_ver, is_v2 ? "DFly2.1" : "DFly2.0", (unsigned long long) block_size, m.max_drafts,
                     fusion.c_str(), m.sample_from_anchor ? 1 : 0, total >> 20);
        std::fprintf(stderr,
                     "HY4_FLASH_DFLY_V3_LOAD iq4_nl_active=%d orig_mib=%.2f slim_mib=%.2f vram_saved_mib=%.2f load_ms=%.1f slimmed_tensors=%d\n",
                     m.iq4_nl_active ? 1 : 0,
                     (double) orig_total / (1024.0 * 1024.0),
                     (double) total / (1024.0 * 1024.0),
                     (double) m.vram_saved_bytes / (1024.0 * 1024.0),
                     m.load_ms, n_slimmed);
    } catch (const std::exception& e) {
        err = P + e.what();
        return false;
    }
    m.is_loaded = true;
    return true;
}

bool DflyDrafter::bind(const DenseResidency& res, KvCache& cache, std::string& err) {
    return bind(res, cache, err, BindOptions{});
}

bool DflyDrafter::bind(const DenseResidency& res, KvCache& cache, std::string& err, const BindOptions& o) {
    Impl& m = *p_;
    if (!m.is_loaded) { err = "dfly bind: load first"; return false; }
    m.release_binding();
    DflyTargetWeights tw;
    if (!dfly_target_weights(res, tw, err)) return false;
    auto strip_ones = [](std::vector<int64_t> s) {
        while (s.size() > 2 && s.back() == 1) s.pop_back();
        return s;
    };
    const std::vector<int64_t> eo = {m.n_embd, m.vocab};
    if (strip_ones(tw.token_embd_shape) != eo || strip_ones(tw.output_shape) != eo) {
        err = "dfly bind: the target's token_embd/output are not [n_embd, vocab]";
        return false;
    }
    if (tw.peer_lm == nullptr && tw.output_type != 30 && !own::mmvq_supported(tw.output_type)) {
        err = "dfly bind: the target's output type " + std::to_string(tw.output_type) + " has no matvec";
        return false;
    }
    if (kv_format(cache) == kKvF32 || cache.kv_lora != m.kv_lora || cache.n_rot != m.n_rot) {
        err = "dfly bind: the KV cache must be F16 or Q8_0 with the drafter's latent and rope widths";
        return false;
    }
    std::array<int, 5> layers = m.file_layers;
    if (o.reverse_layers) std::reverse(layers.begin(), layers.end());
    for (int i = 0; i < 5; ++i) {
        const int b = layers[(std::size_t) i];
        if (b < 0 || b >= cache.n_blocks || cache.kv_cmpr[(std::size_t) b] == nullptr ||
            cache.k_pe[(std::size_t) b] == nullptr) {
            err = "dfly bind: the KV cache has no block " + std::to_string(b);
            return false;
        }
        m.kv_ptr[(std::size_t) i] = cache.kv_cmpr[(std::size_t) b];
        m.pe_ptr[(std::size_t) i] = cache.k_pe[(std::size_t) b];
    }
    m.layers = layers;
    m.max_tokens = cache.max_tokens;
    m.pq_ok = true;
    for (int i = 0; i < 5; ++i)
        m.pq_ok = m.pq_ok && mla_per_query_supported(m.kv_lora, m.n_rot, m.n_head, cache.fp16,
                                                     m.layer[i][L_K_B].type, m.layer[i][L_V_B].type);
    {
        int elems = 0, bytes = 0;
        if (!hy4_block_geometry((uint32_t) tw.token_embd_type, elems, bytes) || elems <= 0 ||
            m.n_embd % elems != 0) {
            err = "dfly bind: no row size for the target's token_embd type " + std::to_string(tw.token_embd_type);
            return false;
        }
        m.emb_row_bytes = (std::size_t) (m.n_embd / elems) * bytes;
    }
    // The context is at most the target's per-query cell count (top_k plus the tail), and the block adds w.
    m.max_sel = m.top_k + m.t_kpool + kRows;

    // ---- scratch, one allocation
    const int n = m.n_embd, W = kRows;
    m.short_row_bytes = 0;
    if (tw.output_type != kBF16 && own::mmvq_supported(tw.output_type)) {
        int o_elems = 0, o_bytes = 0;
        if (hy4_block_geometry((uint32_t) tw.output_type, o_elems, o_bytes) &&
            o_elems > 0 && o_bytes > 0 && (m.n_embd % o_elems) == 0) {
            m.short_row_bytes = (std::size_t) (m.n_embd / o_elems) * (std::size_t) o_bytes;
        }
    }
    const bool short_type_ok = (tw.output_type == kBF16) || (m.short_row_bytes > 0);
    const int want_short_k = (m.has_lc && tw.peer_lm == nullptr && short_type_ok)
        ? dfly_shortlist_k_cfg()
        : 0;
    m.shortlist.configure(m.vocab, want_short_k);
    m.shortlist_k = m.shortlist.size();
    g_v3_shortlist_k.store(m.shortlist_k, std::memory_order_relaxed);
    std::vector<std::pair<void**, std::size_t>> plan;
    const auto f4 = [](long long c) { return (std::size_t) c * 4; };
    plan = {
        {(void**) &m.d_pos, f4(W)},
        {(void**) &m.d_pos_rope, f4(W)},
        {(void**) &m.d_pq, f4(W + (long long) W * m.n_head)},
        {(void**) &m.d_out, sizeof(DraftRoundOut)},
        {&m.arg_sc, (std::size_t) kernels::argmax_rows_scratch_bytes(1)},
        {(void**) &m.fused_arg_sc, sizeof(FusedArgRow)},
        {(void**) &m.emb_row, m.emb_row_bytes},
        {(void**) &m.d_kv_pos, f4(m.max_tokens)},
        {(void**) &m.d_sel, f4((long long) W * m.max_sel)},
        {(void**) &m.emask, f4(n)}, {(void**) &m.e0, f4(n)}, {(void**) &m.eprev, f4(n)},
        {(void**) &m.x, f4((long long) W * n)}, {(void**) &m.u, f4((long long) W * n)},
        {(void**) &m.attn_out, f4((long long) W * n)}, {(void**) &m.t, f4((long long) W * n)},
        {(void**) &m.ffn_out, f4((long long) W * n)}, {(void**) &m.hs, f4((long long) W * n)},
        {&m.u_q8, own::act_size(n, W)}, {&m.t_q8, own::act_size(n, W)},
        {(void**) &m.f_in, f4(2 * n)}, {&m.f_q8, own::act_size(2 * n, 1)},
        {(void**) &m.f_delta, f4(n)},
        {&m.proj_sc, mla_project_scratch_bytes(n, m.q_lora, m.kv_lora, m.qk, m.n_rot, m.n_head, W)},
        {&m.abs_sc, mla_absorb_scratch_bytes(m.nope, W, m.n_head)},
        {(void**) &m.absorbed, f4((long long) W * m.kv_lora * m.n_head)},
        {&m.att_sc, std::max(mla_attention_scratch_bytes(m.kv_lora, m.v_head, m.n_head, 1, m.max_tokens, m.max_sel),
                             mla_attention_scratch_bytes(m.kv_lora, m.v_head, m.n_head, W, m.max_tokens, m.max_sel,
                                                         /*per_query=*/true))},
        {(void**) &m.kqv, f4((long long) W * m.v_head * m.n_head)},
        {&m.out_sc, mla_output_scratch_bytes(n, m.v_head * m.n_head, W)},
        {(void**) &m.gate, f4((long long) W * m.n_ff)}, {(void**) &m.up, f4((long long) W * m.n_ff)},
        {&m.ff_q8, own::act_size(m.n_ff, W)},
        {(void**) &m.c_in, f4(2 * n)}, {&m.c_q8, own::act_size(2 * n, 1)},
        {&m.c_h_q8, own::act_size(n, m.has_lc ? DflyDrafter::kMaxK : 1)},
        {&m.c_e_q8, own::act_size(n, 1)},
        {(void**) &m.cg, f4(m.n_corr)}, {(void**) &m.cu, f4(m.n_corr)},
        {&m.cff_q8, own::act_size(m.n_corr, 1)},
        {(void**) &m.c_delta, f4(n)}, {(void**) &m.h_corr, f4(n)}, {&m.h_q8, own::act_size(n, 1)},
        {&m.hs_q8, own::act_size(n, DflyDrafter::kMaxK)},
        {(void**) &m.lc_vec, f4(std::max(32, m.lc_rank))},
        {(void**) &m.lc_vec_all, f4((long long) DflyDrafter::kMaxK * std::max(1, m.lc_rank))},
        {(void**) &m.lc_acc_h, f4(m.has_lc ? (long long) DflyDrafter::kMaxK * m.n_corr * 64 : 1)},
        {&m.lc_q8, own::act_size(std::max(32, m.lc_rank), 1)},
        {(void**) &m.lc_logits, f4(m.has_lc ? m.vocab : 1)},
        {(void**) &m.conf_in, f4(std::max(n, m.conf_dim))},
        {(void**) &m.logits, f4(m.vocab)},
        {(void**) &m.base_logits, f4(m.has_lc ? (long long) W * m.vocab : 1)},
        {(void**) &m.d_cand_ids, f4(m.has_lc ? (long long) DflyDrafter::kMaxK * own::kDflyCandRv : 1)},
        {(void**) &m.d_cand_base, f4(m.has_lc ? (long long) DflyDrafter::kMaxK * own::kDflyCandRv : 1)},
        {(void**) &m.d_slot_nf, f4(DflyDrafter::kMaxK)},
        {(void**) &m.d_short_ids, f4(m.shortlist_k > 0 ? m.shortlist_k : 1)},
        {(void**) &m.d_short_logits, f4(m.shortlist_k > 0 ? (long long) DflyDrafter::kMaxK * m.shortlist_k : 1)},
        {&m.d_short_w, (m.shortlist_k > 0 && tw.output_type != kBF16 && m.short_row_bytes > 0)
                           ? (std::size_t) m.shortlist_k * m.short_row_bytes
                           : (std::size_t) 1},
        {(void**) &m.d_params, sizeof(DraftRoundParams)},
        {(void**) &m.d_ctx_hidden, f4(n)},
    };
    std::size_t total = 0;
    for (auto& e : plan) total += (e.second + 255) & ~(std::size_t) 255;
    if (cudaMalloc(&m.scratch, total) != cudaSuccess) {
        cudaGetLastError();
        m.scratch = nullptr;
        err = "dfly bind: cannot allocate " + std::to_string(total >> 20) + " MiB of scratch";
        return false;
    }
    m.scratch_bytes = total;
    std::size_t at = 0;
    for (auto& e : plan) {
        *e.first = (char*) m.scratch + at;
        at += (e.second + 255) & ~(std::size_t) 255;
    }
    m.d_ids = m.d_out->ids;
    m.conf = m.d_out->conf;
    m.d_flags = m.d_out->flags;
    if (cudaStreamCreateWithFlags(&m.stream, cudaStreamNonBlocking) != cudaSuccess) {
        cudaGetLastError();
        m.stream = nullptr;
        m.release_binding();
        err = "dfly bind: cannot create a stream";
        return false;
    }
    if (cudaStreamCreateWithFlags(&m.aux_stream, cudaStreamNonBlocking) != cudaSuccess) {
        cudaGetLastError();
        m.aux_stream = nullptr;
        m.release_binding();
        err = "dfly bind: cannot create an aux stream";
        return false;
    }
    for (int i = 0; i < 5; ++i) {
        if (cudaEventCreateWithFlags(&m.ev_gate_fork[i], cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&m.ev_gate_join[i], cudaEventDisableTiming) != cudaSuccess) {
            cudaGetLastError();
            m.release_binding();
            err = "dfly bind: cannot create gate sync events";
            return false;
        }
    }
    if (cudaHostAlloc(&m.h_params, sizeof(DraftRoundParams), cudaHostAllocDefault) != cudaSuccess ||
        cudaHostAlloc(&m.h_out, sizeof(DraftRoundOut), cudaHostAllocDefault) != cudaSuccess) {
        cudaGetLastError();
        m.release_binding();
        err = "dfly bind: cannot allocate pinned round buffers";
        return false;
    }
    try {
        iota_k<<<blocks_for(m.max_tokens), kThreads, 0, m.stream>>>(m.d_kv_pos, m.max_tokens);
        if (cudaMemsetAsync(m.arg_sc, 0, (std::size_t) kernels::argmax_rows_scratch_bytes(1), m.stream) != cudaSuccess)
            throw std::runtime_error("the argmax scratch did not clear");
        if (cudaMemsetAsync(m.fused_arg_sc, 0, sizeof(FusedArgRow), m.stream) != cudaSuccess)
            throw std::runtime_error("the fused argmax scratch did not clear");
        if (cudaMemsetAsync(m.hs, 0, f4((long long) W * n), m.stream) != cudaSuccess)
            throw std::runtime_error("the hidden scratch did not clear");
        if (!own::dequant_f32(tw.token_embd_type, tw.token_embd, m.mask_id, 1, n, m.emask, m.stream))
            throw std::runtime_error("unsupported target token_embd type " + std::to_string(tw.token_embd_type) +
                                     " for dequant_f32");
    } catch (const std::exception& e) {
        cudaStreamSynchronize(m.stream);
        m.release_binding();
        err = std::string("dfly bind: ") + e.what();
        return false;
    }
    if (cudaStreamSynchronize(m.stream) != cudaSuccess || cudaGetLastError() != cudaSuccess) {
        m.release_binding();
        err = "dfly bind: the setup kernels failed";
        return false;
    }
    // W2-3: Allocate & pack 94.03 MiB 2-bit Lloyd-Max LM-head shortlist when output.weight is BF16/Q8_0/Q6_K
    // and >= 2 GiB VRAM remains free (never crowds tight 12-16 GB GPUs; 3.1x-7.53x less LM-head HBM read!).
    const bool want_lm2bit = [&] {
        const char* e = std::getenv("STRATA_HY4_FLASH_DFLY_LM2BIT");
        return e == nullptr || std::atoi(e) != 0;
    }();
    if (want_lm2bit && m.has_lc && tw.peer_lm == nullptr && m.shortlist_k == 0 &&
        own::dfly_lm2bit_supported(tw.output_type) && (n & 255) == 0) {
        std::size_t free_v = 0, tot_v = 0;
        if (cudaMemGetInfo(&free_v, &tot_v) == cudaSuccess) {
            const std::size_t need = own::dfly_lm2bit_bytes(n, m.vocab);
            if (free_v >= need + (std::size_t(2) << 30)) {
                own::DflyLm2BitBlock* buf = nullptr;
                if (cudaMalloc(&buf, need) == cudaSuccess && buf != nullptr) {
                    if (own::dfly_lm2bit_pack_gpu(tw.output_type, tw.output, buf, n, m.vocab, m.stream) &&
                        cudaStreamSynchronize(m.stream) == cudaSuccess) {
                        m.d_lm_2bit = buf;
                    } else {
                        cudaFree(buf);
                        (void) cudaGetLastError();
                    }
                } else {
                    (void) cudaGetLastError();
                }
            }
        } else {
            (void) cudaGetLastError();
        }
    }
    m.res = &res;
    m.cache = &cache;
    m.tw = tw;
    m.host_pq.assign((std::size_t) W + (std::size_t) W * m.n_head, 0);
    m.is_bound = true;
    return true;
}

void DflyDrafter::unbind() { p_->release_binding(); }

DflyResult DflyDrafter::propose(int32_t anchor, int a, const DflyContext& ctx, int k, int32_t* draft,
                                float* confidence, std::string& err, int rope_delta) {
    Impl& m = *p_;
    err.clear();
    const auto refuse = [&](const std::string& why) { err = "dfly propose: " + why; return DflyResult::abort_request; };
    if (!m.is_bound) return refuse("not bound");
    if (k < 0 || k > m.max_drafts) return refuse("k " + std::to_string(k) + " outside 0.." + std::to_string(m.max_drafts));
    if (k == 0) return DflyResult::ok;
    if (draft == nullptr || confidence == nullptr) return refuse("null output buffers");
    if (m.pending.active) return refuse("a previous proposal is still pending");
    if (anchor < 0 || anchor >= m.vocab) return refuse("anchor " + std::to_string(anchor) + " outside the vocab");
    const int w = k + 1;
    if (a != m.cache->len) return refuse("a = " + std::to_string(a) + " but cache.len = " + std::to_string(m.cache->len));
    if (a < 1 || a + w > m.max_tokens) return refuse("the block [a, a+w) does not fit the KV reservation");
    if (m.cache->elastic) {
        std::string merr;
        if (!kv_cache_ensure_mapped(*m.cache, a + w, merr))
            return refuse("elastic KV grow failed: " + merr);
    }
    if (ctx.owner == nullptr || !ctx.owner->valid || ctx.owner->generation != ctx.generation)
        return refuse("the context's capture is no longer valid");
    if (ctx.source_pos != a - 1)
        return refuse("context from position " + std::to_string(ctx.source_pos) + ", expected " + std::to_string(a - 1));
    if (ctx.hidden == nullptr) return refuse("the context has no hidden row");
    if (ctx.engaged) {
        if (ctx.n_sel <= 0 || ctx.n_sel + w > m.max_sel) return refuse("the context's selection width is out of range");
        for (const int32_t* s : ctx.sel) if (s == nullptr) return refuse("the context lacks a layer's selection");
    }
    // The borrowed pointers are the ones bound; a residency or cache rebuilt since is refused, not followed.
    {
        DflyTargetWeights now;
        std::string e2;
        if (!dfly_target_weights(*m.res, now, e2) || now.token_embd != m.tw.token_embd ||
            now.output != m.tw.output || now.peer_lm != m.tw.peer_lm)
            return refuse("the target's E/O moved since bind");
        for (int i = 0; i < 5; ++i) {
            const int b = m.layers[(std::size_t) i];
            if (m.cache->kv_cmpr[(std::size_t) b] != m.kv_ptr[(std::size_t) i] ||
                m.cache->k_pe[(std::size_t) b] != m.pe_ptr[(std::size_t) i] || m.cache->max_tokens != m.max_tokens)
                return refuse("the KV cache moved since bind");
        }
    }
    try {
        const DflyResult r = m.run(anchor, a, ctx, k, draft, confidence, err, rope_delta);
        if (r == DflyResult::ok) m.pending = Pending{true, a, w, ctx.generation};
        return r;
    } catch (const std::exception& e) {
        err = std::string("dfly propose: ") + e.what();
        if (cudaStreamSynchronize(m.stream) != cudaSuccess) {
            cudaGetLastError();
            return DflyResult::restart_worker;
        }
        return DflyResult::abort_request;
    }
}

DflyResult DflyDrafter::Impl::run(int32_t anchor, int a, const DflyContext& ctx, int k, int32_t* draft,
                                  float* confidence, std::string& err, int rope_delta) {
    const bool fuse_lc = dfly_fuse_lc_on();
    const int n = n_embd;
    // When sample_from_anchor is true (DFly2.1), slots 0..k-1 predict draft[0..k-1], so running
    // dw = k causal slots [anchor, MASK x (k-1)] produces bit-exact hs[0..k-1] with 12.5% less work.
    const int w = sample_from_anchor ? k : (k + 1);
    const int slot_offset = sample_from_anchor ? 0 : 1;
    cudaStream_t s = stream;
    std::string e;
    const auto check = [&](cudaError_t c, const char* what) {
        if (c != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(c));
    };
    const auto norm_q8 = [&](const float* in, const float* wt, float* out, void* q8, int rows, int cols) {
        own::rms_norm_block(in, wt, out, rows, cols, eps, s);
        own::quantize_act(out, q8, cols, rows, s);
    };
    const auto mat_1 = [&](const Wt& wt, const float* xf, const void* xq, float* y, int ni, int no, int nc) {
        if (wt.type == kBF16) own::bf16_gemv_r4(xf, static_cast<const uint16_t*>(wt.p), y, ni, no, nc, s);
        else own::mmvq(wt.type, wt.p, xq, y, ni, no, nc, s);
    };
    const auto F = [&](int gi) { return (const float*) glob[gi].p; };

    // T1.3: Clamp n_kv and kv_stride when !ctx.engaged and a + w <= top_k + 16 (prevents 135K split-KV over-launch!).
    const int dense_cap = std::min(max_tokens, top_k + 16);
    const bool clamp_e0 = !ctx.engaged && (a + w <= dense_cap);
    const bool fast_lc_out = fuse_lc && has_lc && lc_rank == 128 && glob[G_LC_OUT].type == kQ8_0;
    const bool can_shortlist = fast_lc_out && tw.peer_lm == nullptr &&
                               (tw.output_type == kBF16 || (d_short_w != nullptr && short_row_bytes > 0)) &&
                               shortlist_k > 0 && shortlist_k < vocab && shortlist_cooldown == 0;
    if (can_shortlist && shortlist.dirty()) {
        check(cudaMemcpyAsync(d_short_ids, shortlist.ids().data(),
                              (std::size_t) shortlist_k * sizeof(int32_t), cudaMemcpyHostToDevice, s),
              "shortlist ids upload");
        if (tw.output_type != kBF16) {
            if (!own::dfly_gather_weight_rows(tw.output, d_short_ids, shortlist_k, vocab, short_row_bytes, d_short_w, s))
                throw std::runtime_error("dfly_gather_weight_rows failed");
        }
        shortlist.clear_dirty();
    }

    (void) cudaGetLastError();

    const bool can_fused_norm = fuse_lc && n <= 8192 && (n % 32 == 0);
    const bool emb_deq_ok = dfly_dequant_supported(tw.token_embd_type, n);
    const int rms_threads = own_rms_threads(n);
    const std::size_t rms_smem = (std::size_t) n * sizeof(float);
    const std::size_t act_row_n = own::act_row_size(n);
    const std::size_t act_dsz_n = own::row_dsz(n);
    const bool fast_lc_split_q8 = fuse_lc && has_lc && can_fused_norm && (n % 512 == 0) &&
                                  glob[G_C_GATE].type == kQ8_0 && glob[G_C_UP].type == kQ8_0 &&
                                  (n_corr % 32 == 0) && emb_deq_ok;
    const bool fast_lc_split_iq4 = fuse_lc && has_lc && can_fused_norm && (n % 32 == 0) &&
                                   glob[G_C_GATE].type == kIQ4_NL && glob[G_C_UP].type == kIQ4_NL &&
                                   (n_corr % 32 == 0) && emb_deq_ok;
    const bool fast_lc_split = fast_lc_split_q8 || fast_lc_split_iq4;
    const bool fast_lc_down = fast_lc_split && n_corr <= 8192 && glob[G_C_DOWN].type == kQ8_0;

    // Enqueue LM head + rv=512 gather + sequential lc chain + confidence (also reusable for zero-backbone-redo Tier-1 fallback!).
    const auto enqueue_head_and_lc = [&](bool use_shortlist, bool reuse_lc_h_acc) {
        const float* h_base = hs + (std::size_t) slot_offset * n;
        int base_row = slot_offset;
        const float* head_logits_ptr = base_logits;
        const int32_t* head_row_ids = nullptr;
        int head_n_rows = vocab;
        bool cand_already_rescored = false;
        if (has_lc) {
            if (use_shortlist) {
                base_row = slot_offset;
                if (tw.output_type == kBF16) {
                    if (!own::bf16_gemv_r4_indexed(h_base, static_cast<const uint16_t*>(tw.output), d_short_ids,
                                                   d_short_logits, n, shortlist_k, k, s))
                        throw std::runtime_error("bf16_gemv_r4_indexed failed");
                } else {
                    own::quantize_act(h_base, hs_q8, n, k, s);
                    own::mmvq(tw.output_type, d_short_w, hs_q8, d_short_logits, n, shortlist_k, k, s);
                }
                head_logits_ptr = d_short_logits;
                head_row_ids = d_short_ids;
                head_n_rows = shortlist_k;
            } else if (tw.peer_lm != nullptr) {
                base_row = slot_offset;
                if (!tw.peer_lm->lm_head_prefill(h_base, base_logits, k, s))
                    throw std::runtime_error("peer lm_head_prefill failed");
            } else if (fast_lc_out && d_lm_2bit != nullptr) {
                // W2-3: 94.03 MiB 2-bit Lloyd-Max full-vocab screen -> top-512 gather -> exact BF16/Q8/Q6 rescore!
                base_row = slot_offset;
                own::quantize_act(h_base, hs_q8, n, k, s);
                if (!own::dfly_lm2bit_screen(d_lm_2bit, hs_q8, base_logits, n, vocab, k, s))
                    throw std::runtime_error("dfly_lm2bit_screen failed");
                if (!own::dfly_topn512_gather(base_logits, nullptr, vocab, k, own::kDflyCandRv,
                                              d_cand_ids, d_cand_base, d_slot_nf, s))
                    throw std::runtime_error("dfly_topn512_gather (lm2bit) failed");
                if (!own::dfly_lm2bit_rescore_exact(tw.output_type, tw.output, h_base, hs_q8,
                                                    d_cand_ids, d_cand_base, n, vocab, k, own::kDflyCandRv, s))
                    throw std::runtime_error("dfly_lm2bit_rescore_exact failed");
                cand_already_rescored = true;
            } else if (tw.output_type == kBF16) {
                // T1.2: exact k columns via bf16_gemv_r4 (single weight read, 0 wasted padding columns!).
                base_row = slot_offset;
                if (!own::bf16_gemv_r4(h_base, static_cast<const uint16_t*>(tw.output), base_logits, n, vocab, k, s))
                    throw std::runtime_error("bf16_gemv_r4 failed");
            } else {
                base_row = slot_offset;
                own::quantize_act(h_base, hs_q8, n, k, s);
                own::mmvq(tw.output_type, tw.output, hs_q8, base_logits, n, vocab, k, s);
            }
        }

        // T1.2: Batched rv=512 radix Top-N candidate gather right after base_logits (109.7 MiB -> 0.47 MiB lc_out BW!).
        if (fast_lc_out && !cand_already_rescored) {
            if (!own::dfly_topn512_gather(head_logits_ptr, head_row_ids, head_n_rows, k, own::kDflyCandRv,
                                          d_cand_ids, d_cand_base, d_slot_nf, s))
                throw std::runtime_error("dfly_topn512_gather failed");
        }

        if (fast_lc_split) {
            if (!reuse_lc_h_acc) {
                add_rms_norm_and_quant_k<<<(unsigned) k, rms_threads, rms_smem, s>>>(
                    nullptr, h_base, nullptr, F(G_C_HNORM), nullptr,
                    static_cast<char*>(c_h_q8), n, eps, act_row_n, act_dsz_n);
                if (fast_lc_split_iq4) {
                    own::dfly_lc_gate_up_h_batch_iq4nl(static_cast<const char*>(glob[G_C_GATE].p),
                                                       static_cast<const char*>(glob[G_C_UP].p),
                                                       static_cast<const char*>(c_h_q8), act_row_n,
                                                       n, n_corr, k, lc_acc_h, s);
                } else {
                    launch_lc_gate_up_h_batch(static_cast<const char*>(glob[G_C_GATE].p),
                                              static_cast<const char*>(glob[G_C_UP].p),
                                              static_cast<const char*>(c_h_q8), act_row_n, n, n_corr, k, lc_acc_h, s);
                }
            }
            // Always refresh slot-0 e0 norm (slot 0 reads e0; subsequent slots overwrite c_e_q8).
            add_rms_norm_and_quant_k<<<1, rms_threads, rms_smem, s>>>(
                nullptr, e0, nullptr, F(G_C_ENORM), nullptr, static_cast<char*>(c_e_q8),
                n, eps, act_row_n, act_dsz_n);
        }

        const int fused_nb = std::min(kFusedArgBlocks, std::max(1, (vocab + 511) / 512));
        const int fused_per_block = (vocab + fused_nb - 1) / fused_nb;
        for (int j = 1; j <= k; ++j) {
            const int step = j - 1;
            const float* hj = h_base + (std::size_t) step * n;
            const float* prev = step == 0 ? e0 : eprev;
            if (has_lc) {
                const int slot_idx = std::min(step, std::max(1, lc_slots) - 1);
                float* row_logits = base_logits + (std::size_t) (step + slot_offset - base_row) * vocab;
                float* slot_lc = fuse_lc ? (lc_vec_all + (std::size_t) step * lc_rank) : lc_vec;
                if (fast_lc_split) {
                    if (step > 0) {
                        dequant_emb_rms_norm_quant_k<<<1, rms_threads, rms_smem, s>>>(
                            tw.token_embd_type, (const unsigned char*) tw.token_embd, d_ids + (step - 1), vocab,
                            F(G_C_ENORM), static_cast<char*>(c_e_q8), n, eps, act_dsz_n);
                    }
                    if (fast_lc_split_iq4) {
                        own::dfly_lc_gate_up_e_swiglu_iq4nl(
                            static_cast<const char*>(glob[G_C_GATE].p), static_cast<const char*>(glob[G_C_UP].p),
                            static_cast<const char*>(c_e_q8), lc_acc_h + (std::size_t) step * n_corr * 64u,
                            cg, n, n_corr, s);
                    } else {
                        lc_gate_up_e_swiglu_k<<<(unsigned) ((n_corr + 3) / 4), 128, 0, s>>>(
                            static_cast<const char*>(glob[G_C_GATE].p), static_cast<const char*>(glob[G_C_UP].p),
                            static_cast<const char*>(c_e_q8), lc_acc_h + (std::size_t) step * n_corr * 64u,
                            cg, n, n_corr);
                    }
                    if (fast_lc_down) {
                        const std::size_t down_smem = (std::size_t) n_corr + (std::size_t) (n_corr / 32) * 4u;
                        fused_quant_lc_down_k<<<(unsigned) ((lc_rank + 3) / 4), 128, down_smem, s>>>(
                            cg, static_cast<const char*>(glob[G_C_DOWN].p), slot_lc, n_corr, lc_rank);
                    } else if (glob[G_C_DOWN].type == kBF16) {
                        own::bf16_gemv_r4(cg, static_cast<const uint16_t*>(glob[G_C_DOWN].p), slot_lc, n_corr, lc_rank, 1, s);
                    } else {
                        own::quantize_act(cg, cff_q8, n_corr, 1, s);
                        own::mmvq(glob[G_C_DOWN].type, glob[G_C_DOWN].p, cff_q8, slot_lc, n_corr, lc_rank, 1, s);
                    }
                } else {
                    const bool c_both_q = glob[G_C_GATE].type != kBF16 && glob[G_C_UP].type != kBF16;
                    if (can_fused_norm && c_both_q) {
                        dual_rms_norm_quant_k<<<2, rms_threads, rms_smem, s>>>(
                            hj, F(G_C_HNORM), prev, F(G_C_ENORM), static_cast<char*>(c_q8), n, eps,
                            own::row_dsz(2 * n));
                    } else {
                        own::rms_norm_block(hj, F(G_C_HNORM), c_in, 1, n, eps, s);
                        own::rms_norm_block(prev, F(G_C_ENORM), c_in + n, 1, n, eps, s);
                        if (glob[G_C_GATE].type != kBF16 || glob[G_C_UP].type != kBF16)
                            own::quantize_act(c_in, c_q8, 2 * n, 1, s);
                    }
                    if (fuse_lc && c_both_q && glob[G_C_GATE].type == glob[G_C_UP].type &&
                        own::mmvq_pair(glob[G_C_GATE].type, glob[G_C_GATE].p, glob[G_C_UP].p, c_q8, cg, cu, 2 * n,
                                       n_corr, 1, s)) {
                    } else {
                        mat_1(glob[G_C_GATE], c_in, c_q8, cg, 2 * n, n_corr, 1);
                        mat_1(glob[G_C_UP], c_in, c_q8, cu, 2 * n, n_corr, 1);
                    }
                    if (glob[G_C_DOWN].type == kBF16) {
                        swiglu_inplace_k<<<blocks_for(n_corr), kThreads, 0, s>>>(cg, cu, n_corr);
                        own::bf16_gemv_r4(cg, static_cast<const uint16_t*>(glob[G_C_DOWN].p), slot_lc, n_corr, lc_rank, 1, s);
                    } else {
                        own::swiglu_quantize_act(cg, cu, cff_q8, n_corr, 1, s);
                        own::mmvq(glob[G_C_DOWN].type, glob[G_C_DOWN].p, cff_q8, slot_lc, n_corr, lc_rank, 1, s);
                    }
                }
                if (fast_lc_out) {
                    // T1.2: Single-CTA 512-thread candidate lc_out scorer + argmax + slot-0 margin!
                    own::dfly_lc_out_cand512_argmax(
                        d_cand_ids + (std::size_t) step * own::kDflyCandRv,
                        d_cand_base + (std::size_t) step * own::kDflyCandRv,
                        static_cast<const char*>(glob[G_LC_OUT].p), slot_lc, F(G_LC_SLOT_SCALE),
                        slot_idx, vocab, own::kDflyCandRv, d_slot_nf + step,
                        d_ids + step, step == 0 ? &d_out->slot0_margin : nullptr,
                        d_flags + (std::size_t) step * kernels::kNonfiniteBlocks,
                        kernels::kNonfiniteBlocks, s);
                } else {
                    scale_vec_k<<<blocks_for(lc_rank), kThreads, 0, s>>>(slot_lc, F(G_LC_SLOT_SCALE), slot_idx, lc_rank);
                    if (glob[G_LC_OUT].type != kBF16) own::quantize_act(slot_lc, lc_q8, lc_rank, 1, s);
                    mat_1(glob[G_LC_OUT], slot_lc, lc_q8, lc_logits, lc_rank, vocab, 1);
                    if (fuse_lc) {
                        fused_add_argmax_nonfinite_k<<<(unsigned) fused_nb, kThreads, 0, s>>>(
                            row_logits, lc_logits, vocab, fused_per_block, fused_arg_sc, d_ids + step,
                            d_flags + (std::size_t) step * kernels::kNonfiniteBlocks);
                    } else {
                        kernels::add_inplace(row_logits, lc_logits, vocab, s);
                        kernels::argmax_rows(row_logits, 1, vocab, arg_sc, d_ids + step, s);
                        kernels::logits_nonfinite_rows(row_logits, 1, vocab,
                                                       d_flags + (std::size_t) step * kernels::kNonfiniteBlocks, s);
                    }
                }
                if (!fuse_lc) {
                    if (conf_with_lc) {
                        concat_conf_k<<<blocks_for(n + lc_rank), kThreads, 0, s>>>(hj, slot_lc, conf_in, n, lc_rank);
                        confidence_k<<<1, kThreads, 0, s>>>(conf_in, F(G_CONF_W), F(G_CONF_B), conf + step,
                                                            n + lc_rank);
                    } else {
                        confidence_k<<<1, kThreads, 0, s>>>(hj, F(G_CONF_W), F(G_CONF_B), conf + step, n);
                    }
                }
            } else {
                own::rms_norm_block(hj, F(G_C_HNORM), c_in, 1, n, eps, s);
                own::rms_norm_block(prev, F(G_C_ENORM), c_in + n, 1, n, eps, s);
                if (glob[G_C_GATE].type != kBF16 || glob[G_C_UP].type != kBF16)
                    own::quantize_act(c_in, c_q8, 2 * n, 1, s);
                if (fuse_lc && glob[G_C_GATE].type != kBF16 && glob[G_C_GATE].type == glob[G_C_UP].type &&
                    own::mmvq_pair(glob[G_C_GATE].type, glob[G_C_GATE].p, glob[G_C_UP].p, c_q8, cg, cu, 2 * n,
                                   n_corr, 1, s)) {
                } else {
                    mat_1(glob[G_C_GATE], c_in, c_q8, cg, 2 * n, n_corr, 1);
                    mat_1(glob[G_C_UP], c_in, c_q8, cu, 2 * n, n_corr, 1);
                }
                if (glob[G_C_DOWN].type == kBF16) {
                    swiglu_inplace_k<<<blocks_for(n_corr), kThreads, 0, s>>>(cg, cu, n_corr);
                    own::bf16_gemv_r4(cg, static_cast<const uint16_t*>(glob[G_C_DOWN].p), c_delta, n_corr, n, 1, s);
                } else {
                    own::swiglu_quantize_act(cg, cu, cff_q8, n_corr, 1, s);
                    own::mmvq(glob[G_C_DOWN].type, glob[G_C_DOWN].p, cff_q8, c_delta, n_corr, n, 1, s);
                }
                check(cudaMemcpyAsync(h_corr, hj, (std::size_t) n * 4, cudaMemcpyDeviceToDevice, s), "h copy");
                kernels::add_inplace(h_corr, c_delta, n, s);
                if (tw.peer_lm != nullptr) {
                    if (!tw.peer_lm->lm_head_prefill(h_corr, logits, 1, s))
                        throw std::runtime_error("peer lm_head_prefill failed");
                } else if (tw.output_type == kBF16) {
                    own::bf16_gemv_r4(h_corr, static_cast<const uint16_t*>(tw.output), logits, n, vocab, 1, s);
                } else {
                    own::quantize_act(h_corr, h_q8, n, 1, s);
                    own::mmvq(tw.output_type, tw.output, h_q8, logits, n, vocab, 1, s);
                }
                kernels::argmax_rows(logits, 1, vocab, arg_sc, d_ids + step, s);
                kernels::logits_nonfinite_rows(logits, 1, vocab,
                                               d_flags + (std::size_t) step * kernels::kNonfiniteBlocks, s);
                confidence_k<<<1, kThreads, 0, s>>>(h_corr, F(G_CONF_W), F(G_CONF_B), conf + step, n);
            }
            if (j < k && !fast_lc_split) {
                row_by_id_k<<<blocks_for((int) emb_row_bytes), kThreads, 0, s>>>(
                    (const uint8_t*) tw.token_embd, emb_row_bytes, d_ids + step, vocab, emb_row);
                if (!own::dequant_f32(tw.token_embd_type, emb_row, 0, 1, n, eprev, s))
                    throw std::runtime_error("dequant_f32 failed for slot embedding (type " +
                                             std::to_string(tw.token_embd_type) + ")");
            }
        }
        if (fuse_lc && has_lc) {
            confidence_batch_k<<<(unsigned) k, kThreads, 0, s>>>(
                h_base, n, conf_with_lc ? lc_vec_all : nullptr, lc_rank,
                F(G_LC_SLOT_SCALE), std::max(1, lc_slots), fast_lc_out, F(G_CONF_W), F(G_CONF_B), conf);
        }
    };

    const auto enqueue_body = [&](bool device_params, bool use_shortlist) {
        MlaPerQuery pq{};
        const float* ctx_h_ptr = ctx.hidden;
        if (device_params) {
            if (fuse_lc && emb_deq_ok) {
                const long long prep_n = std::max((long long) n, (long long) w * (long long) n_head);
                draft_prep_fused_k<<<blocks_for(prep_n), kThreads, 0, s>>>(
                    d_params, (const unsigned char*) tw.token_embd, tw.token_embd_type, vocab, n, w, n_head,
                    emask, d_pos, d_pos_rope, d_pq, d_ctx_hidden, e0, x);
                pq.n_kv = d_pq;
                pq.head_of = d_pq + w;
                ctx_h_ptr = d_ctx_hidden;
            } else {
                const long long prep_n = std::max(
                    (long long) n, std::max((long long) emb_row_bytes, (long long) w * (long long) n_head));
                draft_prep_k<<<blocks_for(prep_n), kThreads, 0, s>>>(
                    d_params, (const uint8_t*) tw.token_embd, emb_row_bytes, vocab, n, w, n_head,
                    d_pos, d_pos_rope, d_pq, d_ctx_hidden, emb_row);
                pq.n_kv = d_pq;
                pq.head_of = d_pq + w;
                ctx_h_ptr = d_ctx_hidden;
                if (!own::dequant_f32(tw.token_embd_type, emb_row, 0, 1, n, e0, s))
                    throw std::runtime_error("dequant_f32 failed for anchor embedding (type " +
                                             std::to_string(tw.token_embd_type) + ")");
                fill_block_embed_k<<<dim3(blocks_for(n), (unsigned) w), kThreads, 0, s>>>(x, e0, emask, n);
            }
        } else {
            for (int j = 0; j < w; ++j) {
                host_pos[(std::size_t) j] = a + j;
                host_pos_rope[(std::size_t) j] = a + rope_delta + j;
            }
            check(cudaMemcpyAsync(d_pos, host_pos.data(), (std::size_t) w * 4, cudaMemcpyHostToDevice, s), "positions");
            check(cudaMemcpyAsync(d_pos_rope, host_pos_rope.data(), (std::size_t) w * 4, cudaMemcpyHostToDevice, s),
                  "rope positions");
            if (pq_ok) {
                for (int j = 0; j < w; ++j) host_pq[(std::size_t) j] = a + j + 1;
                for (int idx = 0; idx < n_head * w; ++idx) host_pq[(std::size_t) (w + idx)] = idx / w;
                check(cudaMemcpyAsync(d_pq, host_pq.data(), (std::size_t) (w + n_head * w) * 4,
                                      cudaMemcpyHostToDevice, s),
                      "per-query counts");
                pq.n_kv = d_pq;
                pq.head_of = d_pq + w;
            }
            if (!own::dequant_f32(tw.token_embd_type, tw.token_embd, anchor, 1, n, e0, s))
                throw std::runtime_error("dequant_f32 failed for anchor embedding (type " +
                                         std::to_string(tw.token_embd_type) + ")");
            if (fuse_lc) {
                fill_block_embed_k<<<dim3(blocks_for(n), (unsigned) w), kThreads, 0, s>>>(x, e0, emask, n);
            } else {
                check(cudaMemcpyAsync(x, e0, (std::size_t) n * 4, cudaMemcpyDeviceToDevice, s), "embedding");
                for (int j = 1; j < w; ++j)
                    check(cudaMemcpyAsync(x + (std::size_t) j * n, emask, (std::size_t) n * 4,
                                          cudaMemcpyDeviceToDevice, s),
                          "mask embedding");
            }
        }
        if (can_fused_norm && glob[G_F_EH].type != kBF16) {
            dual_rms_norm_quant_k<<<2, rms_threads, rms_smem, s>>>(
                e0, F(G_F_ENORM), ctx_h_ptr, F(G_F_HNORM), static_cast<char*>(f_q8), n, eps, own::row_dsz(2 * n));
        } else {
            own::rms_norm_block(e0, F(G_F_ENORM), f_in, 1, n, eps, s);
            own::rms_norm_block(ctx_h_ptr, F(G_F_HNORM), f_in + n, 1, n, eps, s);
            if (glob[G_F_EH].type != kBF16) own::quantize_act(f_in, f_q8, 2 * n, 1, s);
        }
        mat_1(glob[G_F_EH], f_in, f_q8, f_delta, 2 * n, n, 1);
        if (fuse_lc && fuse012 && w > 1 && glob[G_F_GATE1].p != nullptr &&
            (w <= 2 || glob[G_F_GATE2].p != nullptr)) {
            gate_add_fuse012_k<<<blocks_for(n), kThreads, 0, s>>>(
                x, f_delta, F(G_F_GATE), F(G_F_GATE1), F(G_F_GATE2), n, w > 2 ? 3 : 2);
        } else {
            gate_add_k<<<blocks_for(n), kThreads, 0, s>>>(x, f_delta, F(G_F_GATE), n);
            if (fuse012) {
                if (w > 1 && glob[G_F_GATE1].p != nullptr)
                    gate_add_k<<<blocks_for(n), kThreads, 0, s>>>(x + (std::size_t) n, f_delta, F(G_F_GATE1), n);
                if (w > 2 && glob[G_F_GATE2].p != nullptr)
                    gate_add_k<<<blocks_for(n), kThreads, 0, s>>>(x + (std::size_t) 2 * n, f_delta, F(G_F_GATE2), n);
            }
        }

        // ---- five layers
        if (can_fused_norm) {
            add_rms_norm_and_quant_k<<<(unsigned) w, rms_threads, rms_smem, s>>>(
                nullptr, x, nullptr, (const float*) layer[0][L_ATTN_NORM].p, u, static_cast<char*>(u_q8),
                n, eps, act_row_n, act_dsz_n);
        }
        const float kq_scale = 1.0f / std::sqrt((float) qk);
        const bool gate_fork_on = fuse_lc && aux_stream != nullptr;
        const int eff_kv_stride = clamp_e0 ? dense_cap : max_tokens;
        const int eff_n_kv = device_params ? eff_kv_stride : (a + w);
        for (int i = 0; i < 5; ++i) {
            const Wt* L = layer[i];
            const int blk = layers[(std::size_t) i];
            if (!can_fused_norm) norm_q8(x, (const float*) L[L_ATTN_NORM].p, u, u_q8, w, n);
            MatIn u_in = mat_q8_only(u_q8, n);
            u_in.f32 = u;
            struct GateJoinGuard {
                cudaStream_t main_s;
                cudaStream_t aux_s;
                cudaEvent_t join_ev;
                bool forked = false;
                bool join_recorded = false;
                ~GateJoinGuard() {
                    if (forked) {
                        if (!join_recorded) cudaEventRecord(join_ev, aux_s);
                        cudaStreamWaitEvent(main_s, join_ev, 0);
                    }
                }
            } gate_guard{s, aux_stream, ev_gate_join[i], false, false};
            cudaEvent_t gate_join = nullptr;
            if (gate_fork_on) {
                check(cudaEventRecord(ev_gate_fork[i], s), "gate fork record");
                check(cudaStreamWaitEvent(aux_stream, ev_gate_fork[i], 0), "gate fork wait");
                gate_guard.forked = true;
                mla_gate(L[L_GATE].p, L[L_GATE].type, u_in, n, v_head * n_head, w, out_sc, aux_stream);
                check(cudaEventRecord(ev_gate_join[i], aux_stream), "gate join record");
                gate_guard.join_recorded = true;
                gate_join = ev_gate_join[i];
            }
            MlaProjected pj{};
            // T1.1: d_pos_rope carries a + rope_delta + j for RoPE while d_pos / KV append / sel_rows keep unshifted a + j.
            mla_project(u, L[L_Q_A].p, L[L_Q_A].type, (const float*) L[L_Q_A_NORM].p, L[L_Q_B].p, L[L_Q_B].type,
                        L[L_KV_A].p, L[L_KV_A].type, (const float*) L[L_KV_NORM].p, n, q_lora, kv_lora, qk, n_rot,
                        n_head, w, d_pos_rope, eps, rope_base, proj_sc, pj, u_in, s);
            if (device_params) {
                if (!kv_cache_append_dev(*cache, blk, &d_params->a, pj.kv_cmpr, pj.k_pe, w, e, s))
                    throw std::runtime_error(e);
            } else {
                if (!kv_cache_append(*cache, blk, a, pj.kv_cmpr, pj.k_pe, w, e, s))
                    throw std::runtime_error(e);
            }
            if (ctx.engaged) {
                if (device_params)
                    sel_rows_dev_k<<<w, kThreads, 0, s>>>(d_params, i, ctx.n_sel, w, d_sel);
                else
                    sel_rows_k<<<w, kThreads, 0, s>>>(ctx.sel[(std::size_t) i], ctx.n_sel, a, w, d_sel);
            }
            // C5 + W2-2: On --kv-resident cards, serve <= resident_cells directly from VRAM, and when
            // overflowing (> resident_cells) bind directly to the 6.8 MiB DFly-paired VRAM slab
            // (0 PCIe bytes for DFly2.1 at 512K-1M context!).
            const void* active_kv = cache->kv_cmpr[(std::size_t) blk];
            const void* active_pe = cache->k_pe[(std::size_t) blk];
            const int32_t* active_kv_pos = d_kv_pos;
            const int32_t* active_sel = ctx.engaged ? d_sel : nullptr;
            int active_width = ctx.engaged ? ctx.n_sel + w : 0;
            int active_kv_stride = eff_kv_stride;
            int active_eff_n_kv = device_params ? active_kv_stride : (a + w);
            if (cache->resident_streaming) {
                if ((a + w) > cache->resident_cells) cache->res_l1_wrapped = true;
                bool dfly_bound = false;
                if (!cache->res_l1_wrapped && a + w <= cache->resident_cells) {
                    int tmp_stride = active_kv_stride;
                    kv_cache_active_ptrs(*cache, blk, a + w, active_kv, active_pe, tmp_stride);
                    active_kv_stride = clamp_e0 ? std::min(dense_cap, tmp_stride) : tmp_stride;
                    active_eff_n_kv = device_params ? active_kv_stride : (a + w);
                    dfly_bound = true;
                } else if (ctx.engaged && !device_params && ctx.n_sel > 0 && ctx.n_sel + w <= cache->gather_cap) {
                    const void* s_lat = nullptr;
                    const void* s_pe = nullptr;
                    const int32_t* s_pos = nullptr;
                    int s_n_kv = 0;
                    if (kv_cache_dfly_slab_bind(*cache, blk, i, ctx.source_pos, a, w,
                                                ctx.sel[(std::size_t) i], ctx.n_sel,
                                                s_lat, s_pe, s_pos, s_n_kv, s)) {
                        active_kv = s_lat;
                        active_pe = s_pe;
                        active_kv_pos = s_pos;
                        active_kv_stride = s_n_kv;
                        active_eff_n_kv = s_n_kv;
                        active_sel = nullptr;
                        active_width = 0;
                        dfly_bound = true;
                    }
                }
                if (cache->ssd_spill && !dfly_bound &&
                    ((a + w) > cache->ssd_ram_cells || cache->ssd_has_evicted(blk))) {
                    throw std::runtime_error("dfly: E12 SSD slab bind required beyond host RAM ring at block " +
                                             std::to_string(blk));
                }
            }
            if (pq_ok) {
                mla_absorb(pj.q, L[L_K_B].p, L[L_K_B].type, qk, nope, kv_lora, n_head, w, absorbed, abs_sc, s, &pq);
                mla_attention(absorbed, pj.q_pe, active_kv, active_pe,
                              kv_format(*cache), (const float*) L[L_SINKS].p, L[L_V_B].p, L[L_V_B].type, kv_lora,
                              n_rot, v_head, n_head, w, active_eff_n_kv, d_pos, active_kv_pos,
                              /*causal_window=*/0, kq_scale, kqv, att_sc, s, active_kv_stride, nullptr,
                              active_sel, active_width, max_sel, &pq);
            } else
            for (int j = 0; j < w; ++j) {
                float* abs_j = absorbed + (std::size_t) j * kv_lora * n_head;
                mla_absorb(pj.q + (std::size_t) j * qk * n_head, L[L_K_B].p, L[L_K_B].type, qk, nope, kv_lora, n_head,
                           1, abs_j, abs_sc, s);
                mla_attention(abs_j, pj.q_pe + (std::size_t) j * n_rot * n_head, active_kv,
                              active_pe, kv_format(*cache), (const float*) L[L_SINKS].p,
                              L[L_V_B].p, L[L_V_B].type, kv_lora, n_rot, v_head, n_head, 1,
                              active_sel == nullptr ? active_eff_n_kv : (a + j + 1), d_pos + j,
                              active_kv_pos, /*causal_window=*/0, kq_scale, kqv + (std::size_t) j * v_head * n_head,
                              att_sc, s, active_kv_stride, nullptr,
                              active_sel != nullptr ? active_sel + (std::size_t) j * active_width : nullptr, active_width, max_sel);
            }
            mla_output(kqv, u, L[L_GATE].p, L[L_GATE].type, L[L_WO].p, L[L_WO].type, (const float*) L[L_POST_NORM].p, n,
                       v_head * n_head, w, eps, attn_out, out_sc, s, u_in, gate_join);
            gate_guard.forked = false;
            if (can_fused_norm) {
                add_rms_norm_and_quant_k<<<(unsigned) w, rms_threads, rms_smem, s>>>(
                    x, nullptr, attn_out, (const float*) L[L_FFN_NORM].p, t, static_cast<char*>(t_q8),
                    n, eps, act_row_n, act_dsz_n);
            } else {
                kernels::add_inplace(x, attn_out, (int64_t) w * n, s);
                norm_q8(x, (const float*) L[L_FFN_NORM].p, t, t_q8, w, n);
            }
            if (L[L_FFN_GATE].type == kBF16 || L[L_FFN_UP].type == kBF16) {
                mat_1(L[L_FFN_GATE], t, t_q8, gate, n, n_ff, w);
                mat_1(L[L_FFN_UP], t, t_q8, up, n, n_ff, w);
            } else if (L[L_FFN_GATE].type != L[L_FFN_UP].type ||
                !own::mmvq_pair(L[L_FFN_GATE].type, L[L_FFN_GATE].p, L[L_FFN_UP].p, t_q8, gate, up, n, n_ff,
                                w, s)) {
                own::mmvq(L[L_FFN_GATE].type, L[L_FFN_GATE].p, t_q8, gate, n, n_ff, w, s);
                own::mmvq(L[L_FFN_UP].type, L[L_FFN_UP].p, t_q8, up, n, n_ff, w, s);
            }
            if (L[L_FFN_DOWN].type == kBF16) {
                swiglu_inplace_k<<<blocks_for((long long) w * n_ff), kThreads, 0, s>>>(gate, up, (long long) w * n_ff);
                own::bf16_gemv_r4(gate, static_cast<const uint16_t*>(L[L_FFN_DOWN].p), ffn_out, n_ff, n, w, s);
            } else {
                own::swiglu_quantize_act(gate, up, ff_q8, n_ff, w, s);
                own::mmvq(L[L_FFN_DOWN].type, L[L_FFN_DOWN].p, ff_q8, ffn_out, n_ff, n, w, s);
            }
            if (can_fused_norm) {
                if (i < 4) {
                    add_rms_norm_and_quant_k<<<(unsigned) w, rms_threads, rms_smem, s>>>(
                        x, nullptr, ffn_out, (const float*) layer[i + 1][L_ATTN_NORM].p, u, static_cast<char*>(u_q8),
                        n, eps, act_row_n, act_dsz_n);
                } else {
                    add_rms_norm_and_quant_k<<<(unsigned) w, rms_threads, rms_smem, s>>>(
                        x, nullptr, ffn_out, F(G_OUT_NORM), hs, nullptr, n, eps, 0, 0);
                }
            } else {
                kernels::add_inplace(x, ffn_out, (int64_t) w * n, s);
            }
        }
        if (!can_fused_norm) own::rms_norm_block(x, F(G_OUT_NORM), hs, w, n, eps, s);

        enqueue_head_and_lc(use_shortlist, /*reuse_lc_h_acc=*/false);
    };

    // #12333: PeerExpertTier::lm_head_prefill() crosses CUDA devices/streams and cannot execute
    // inside cudaStreamBeginCapture(ThreadLocal). Skip DraftGraph capture only when enqueue_body
    // itself invokes peer_lm->lm_head_prefill (full-vocab non-shortlist body); prompt-shortlist
    // and local-shortlist paths remain 100% CUDA-graph captured.
    const bool uses_peer_lm_in_body = (tw.peer_lm != nullptr) && (!has_lc || !can_shortlist);
    // W2-2: When --kv-resident overflows VRAM and DSA is engaged, run eager body so DFly2.1 binds
    // directly to the 6.8 MiB DFly-paired VRAM slab (0 PCIe bytes vs 32*w scattered PCIe reads!).
    const bool kv_res_slab_mode = cache->resident_streaming && ctx.engaged &&
                                  (a + w > cache->resident_cells || cache->res_l1_wrapped || cache->ssd_spill) &&
                                  (ctx.n_sel > 0 && ctx.n_sel + w <= cache->gather_cap);
    // E12 SSD spill synchronizes on host inside kv_cache_append_dev, so never capture a draft graph when active.
    const bool want_graph = dfly_draft_graph_on() && pq_ok && !uses_peer_lm_in_body && !kv_res_slab_mode &&
                            !cache->ssd_spill;
    const int s_idx = can_shortlist ? 1 : 0;
    if (want_graph) {
        DraftGraph& dg = graphs[k][ctx.engaged ? 1 : 0][s_idx];
        const bool kv_res_vram = cache->resident_streaming && !cache->res_l1_wrapped && (a + w <= cache->resident_cells);
        const int base_sel = ctx.engaged ? ctx.n_sel : (clamp_e0 ? -2 : 0);
        const int need_sel = kv_res_vram ? (base_sel + 1000000) : base_sel;
        if (dg.exec != nullptr && dg.n_sel != need_sel) {
            cudaGraphExecDestroy(dg.exec);
            dg.exec = nullptr;
            dg.n_sel = -1;
            dg.warm = false;
        }
        if (!dg.failed) {
            h_params->anchor = anchor;
            h_params->a = a;
            h_params->rope_delta = rope_delta;
            h_params->pad0 = 0;
            h_params->ctx_hidden = ctx.hidden;
            for (int i = 0; i < 5; ++i)
                h_params->ctx_sel[i] = ctx.engaged ? ctx.sel[(std::size_t) i] : nullptr;
            check(cudaMemcpyAsync(d_params, h_params, sizeof(DraftRoundParams), cudaMemcpyHostToDevice, s),
                  "draft params");
            if (dg.exec != nullptr) {
                check(cudaGraphLaunch(dg.exec, s), "draft graph launch");
            } else if (!dg.warm) {
                enqueue_body(/*device_params=*/true, can_shortlist);
                dg.warm = true;
            } else {
                struct CaptureGuard {
                    cudaStream_t stream;
                    bool active = false;
                    ~CaptureGuard() {
                        if (active) {
                            cudaGraph_t abandoned = nullptr;
                            cudaStreamEndCapture(stream, &abandoned);
                            if (abandoned) cudaGraphDestroy(abandoned);
                        }
                    }
                } cap_guard{s};
                if (cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal) == cudaSuccess) {
                    cap_guard.active = true;
                    enqueue_body(/*device_params=*/true, can_shortlist);
                    cudaGraph_t graph = nullptr;
                    const cudaError_t end_rc = cudaStreamEndCapture(s, &graph);
                    cap_guard.active = false;
                    if (end_rc == cudaSuccess && graph != nullptr) {
                        std::size_t nodes = 0;
                        cudaGraphGetNodes(graph, nullptr, &nodes);
                        cudaGraphExec_t exec = nullptr;
                        const cudaError_t inst_rc = cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0);
                        cudaGraphDestroy(graph);
                        if (inst_rc == cudaSuccess && exec != nullptr) {
                            dg.exec = exec;
                            dg.n_sel = need_sel;
                            std::fprintf(stderr, "HY4_FLASH_DFLY_DRAFT_GRAPH captured k=%d engaged=%d shortlist=%d clamp_e0=%d nodes=%zu\n",
                                         k, ctx.engaged ? 1 : 0, s_idx, clamp_e0 ? 1 : 0, nodes);
                            check(cudaGraphLaunch(dg.exec, s), "draft graph launch");
                        } else {
                            cudaGetLastError();
                            std::fprintf(stderr, "HY4_FLASH_DFLY_DRAFT_GRAPH instantiate failed k=%d engaged=%d rc=%d\n",
                                         k, ctx.engaged ? 1 : 0, (int) inst_rc);
                            dg.failed = true;
                            enqueue_body(/*device_params=*/true, can_shortlist);
                        }
                    } else {
                        if (graph) cudaGraphDestroy(graph);
                        cudaGetLastError();
                        std::fprintf(stderr, "HY4_FLASH_DFLY_DRAFT_GRAPH capture failed k=%d engaged=%d rc=%d\n",
                                     k, ctx.engaged ? 1 : 0, (int) end_rc);
                        dg.failed = true;
                        enqueue_body(/*device_params=*/true, can_shortlist);
                    }
                } else {
                    cudaGetLastError();
                    dg.failed = true;
                    enqueue_body(/*device_params=*/true, can_shortlist);
                }
            }
        } else {
            enqueue_body(/*device_params=*/false, can_shortlist);
        }
    } else {
        enqueue_body(/*device_params=*/false, can_shortlist);
    }
    check(cudaMemcpyAsync(h_out, d_out, sizeof(DraftRoundOut), cudaMemcpyDeviceToHost, s), "round out copy");
    if (cudaStreamSynchronize(s) != cudaSuccess || cudaGetLastError() != cudaSuccess) {
        err = "dfly propose: the device failed at the end of the round";
        return DflyResult::restart_worker;
    }

    // Update zero-env per-round telemetry (covers both eager and graph replay!).
    if (fast_lc_out) g_v3_rv512_hits.fetch_add(1, std::memory_order_relaxed);
    if (fast_lc_out && !can_shortlist && d_lm_2bit != nullptr && tw.peer_lm == nullptr)
        g_v3_lm2bit_rounds.fetch_add(1, std::memory_order_relaxed);
    if (clamp_e0) g_v3_engaged0_clamp_hits.fetch_add(1, std::memory_order_relaxed);
    if (rope_delta != 0) g_v3_rope_delta_rounds.fetch_add(1, std::memory_order_relaxed);

    // T2.2 Tier-1 Head-Only Fallback (zero 5-layer backbone redo!) if Tier-0 slot-0 margin < threshold.
    last_round_used_shortlist = can_shortlist;
    if (can_shortlist) {
        g_v3_shortlist_tier0_hits.fetch_add(1, std::memory_order_relaxed);
        const float m_thresh = dfly_shortlist_margin_cfg();
        bool need_t1 = (h_out->slot0_margin < m_thresh);
        for (int j = 0; j < k && !need_t1; ++j) {
            if (h_out->ids[j] < 0 || h_out->ids[j] >= vocab) need_t1 = true;
            for (int b = 0; b < kernels::kNonfiniteBlocks && !need_t1; ++b)
                if (h_out->flags[j * kernels::kNonfiniteBlocks + b] != 0) need_t1 = true;
        }
        if (need_t1) {
            g_v3_shortlist_tier1_fallbacks.fetch_add(1, std::memory_order_relaxed);
            last_round_used_shortlist = false;
            enqueue_head_and_lc(/*use_shortlist=*/false, /*reuse_lc_h_acc=*/fast_lc_split);
            check(cudaMemcpyAsync(h_out, d_out, sizeof(DraftRoundOut), cudaMemcpyDeviceToHost, s),
                  "tier1 round out copy");
            if (cudaStreamSynchronize(s) != cudaSuccess || cudaGetLastError() != cudaSuccess) {
                err = "dfly propose: the device failed during Tier-1 fallback";
                return DflyResult::restart_worker;
            }
        }
    }

    for (int j = 1; j <= k; ++j) {
        bool bad = h_out->ids[j - 1] < 0 || h_out->ids[j - 1] >= vocab;
        for (int b = 0; b < kernels::kNonfiniteBlocks; ++b)
            bad = bad || h_out->flags[(j - 1) * kernels::kNonfiniteBlocks + b] != 0;
        if (bad) {
            err = "dfly propose: slot " + std::to_string(j) + " has non-finite logits";
            return DflyResult::safe_fallback;
        }
        draft[j - 1] = h_out->ids[j - 1];
        confidence[j - 1] = h_out->conf[j - 1];
    }
    return DflyResult::ok;
}

}  // namespace strata::hy4_flash
