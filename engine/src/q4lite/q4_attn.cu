// src/q4lite/q4_attn.cu - see q4_attn.hpp.  The heavy kernels (norm + rope, indexer pooling / scores / top-k, attention) are Flash-Next's, compiled at the q4_lite
// geometry; this file wires them to the HF semantics of Qwen4 (gammas 1 + w, selection width 512 groups + tail, projection layouts) and adds the small
// glue kernels (index_qk split, batched fp16 KV append, rope position fill).  Plain CUDA, no tensor-core or PTX code of its own.
#include "q4_attn.hpp"
#include "q4_bw.hpp"
#include "q4_qsa_bw.hpp"
#include "q4_qsa_tc_bw.hpp"
#include "q4_sealkv_bw.hpp"

#include "strata/core/geometry.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/kernels/kv_fp8.hpp"
#include "strata/kernels/kv_q4.hpp"
#include "strata/kernels/kv_q8.hpp"
#include "strata/kernels/mrope.hpp"
#include "strata/kernels/native_qsa.hpp"
#include "strata/kernels/native_qsa_indexer.hpp"
#include "strata/kernels/native_rope.hpp"
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"
#include "strata/kernels/qsa_prompt_attn.hpp"
#include "strata/kernels/qsa_select.hpp"
#include "strata/kernels/rope.hpp"
#include "strata/kernels/rope_scaling.hpp"

#include <cuda_fp16.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <vector>

namespace strata::q4lite {
namespace K = strata::kernels;
namespace {

constexpr float kEps = 1e-6f;
constexpr int kTail = 3;   // ixb - 1

inline size_t al16(size_t x) { return (x + 15) & ~size_t(15); }

float* g_cos = nullptr;
float* g_sin = nullptr;

bool shape_ok(const AttnShape& s, std::string& err) {
    const auto& g = strata::core::kCompiledGeometry;
    if (s.nh != g.n_head || s.nkv != g.n_head_kv || s.hd != g.head_dim || s.n_rot != g.n_rot || s.ixh != g.idx_q_heads || s.ixd != g.idx_key_dim ||
        s.ixb != g.idx_block || s.ix_budget != g.idx_top_k) {
        err = "attn: the shape differs from the compiled geometry (core/geometry.hpp)";
        return false;
    }
    return true;
}
bool launch_ok(std::string& err, const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e == cudaSuccess) return true;
    err = std::string(what) + ": " + cudaGetErrorString(e);
    return false;
}

K::QsaShapes qshapes(const AttnShape& s) {
    K::QsaShapes q = K::qsa_real_shapes();   // page_size 4
    q.n_head = s.nh; q.n_head_kv = s.nkv; q.head_dim = s.hd; q.n_rot = s.n_rot;
    q.idx_n_head = s.ixh; q.idx_dim = s.ixd; q.idx_block = s.ixb; q.idx_top_k = s.ix_budget;
    return q;
}

// positions of the rows of a [N][per] row-major block: pos0 + row / per
__global__ void fill_pos_kernel(int32_t* pos, int rows, int per, int pos0) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < rows) pos[i] = pos0 + i / per;
}

// index_qk_proj [N][(ixh+1)*ixd] -> qi [N][ixh*ixd] and raw [N][ixd]
__global__ void split_idx_kernel(const float* __restrict__ idx, float* __restrict__ qi, float* __restrict__ raw, int N, int qw, int kw) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    const size_t total = (size_t) N * (qw + kw);
    if (i >= total) return;
    const size_t t = i / (qw + kw);
    const int c = (int) (i % (qw + kw));
    const float v = idx[i];
    if (c < qw) qi[t * qw + c] = v; else raw[t * kw + (c - qw)] = v;
}

// fp16 KV append of N cells at pos0..: pool layout [page][kv_head][4][hd], identity page table
__global__ void kv_append_batch_kernel(uint16_t* __restrict__ kp, uint16_t* __restrict__ vp, const float* __restrict__ k, const float* __restrict__ v, int N,
                                       int pos0, int nkv, int hd) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    const size_t total = (size_t) N * nkv * hd;
    if (i >= total) return;
    const size_t t = i / ((size_t) nkv * hd);
    const int r = (int) (i % ((size_t) nkv * hd));
    const int h = r / hd, d = r % hd;
    const size_t cell = (size_t) pos0 + t;
    const size_t row = ((cell / 4) * nkv + h) * 4 + (cell % 4);
    kp[row * hd + d] = K::f16_from_f32(k[i]);
    vp[row * hd + d] = K::f16_from_f32(v[i]);
}

__global__ void gamma_kernel(const float* __restrict__ w, float* __restrict__ out, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = 1.0f + w[i];
}

__global__ void fill_ones_kernel(int32_t* p, int n, int v) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) p[i] = v;
}

// step records {pos, n_kv, n_bid, width} of N queries, written on the device (no host copy: nothing synchronises the stream).
// HF width: 512 complete groups + the unfinished group's tokens (NOT the GGUF engine's min(n_kv, budget + r - 1) cells).
__global__ void steps_kernel(int32_t* steps, int N, int pos0, int budget, int ixb) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= N) return;
    const int n_kv = pos0 + t + 1;
    int32_t* r = steps + (size_t) t * K::kStepCount;
    r[K::kStepPos] = pos0 + t;
    r[K::kStepNKv] = n_kv;
    r[K::kStepNBid] = n_kv / ixb;
    r[K::kStepWidth] = min(n_kv, budget + n_kv % ixb);
}
void upload_steps(const AttnShape& s, AttnScratch& sc, int N, int pos0, cudaStream_t st) {
    steps_kernel<<<(N + 127) / 128, 128, 0, st>>>(sc.steps, N, pos0, s.ix_budget, s.ixb);
}

// native_qsa_rms_norm_rope launches one block per row and refuses more than 65535 rows: long prefill chunks (N * 16 query rows) go in slices
void norm_rope_rows(const float* x, int in_stride, const float* gamma, float* out, int rows, int head_dim, int n_rot, float eps, const K::RopeScaling& sc, const int32_t* pos,
                    cudaStream_t stream) {
    constexpr int kMaxRows = 65535;
    for (int r0 = 0; r0 < rows; r0 += kMaxRows) {
        const int nr = std::min(kMaxRows, rows - r0);
        K::native_qsa_rms_norm_rope(x + (size_t) r0 * in_stride, in_stride, gamma, out + (size_t) r0 * head_dim, nr, head_dim, n_rot, eps, sc, pos + r0, stream);
    }
}

K::QsaAttnPools pools_of(const AttnState& st) {
    K::QsaAttnPools p;
    p.k_pool = st.k_pool;
    p.v_pool = st.v_pool;
    p.page_table = st.page_table;
    if (st.kv_fmt != kKvFp16) {   // --kv int8 | fp8 | k8v4 (p.fp8 took the process-wide switch when p was built)
        p.k_q = st.k_q;
        p.v_q = st.v_q;
        p.k_scale = st.k_scale;
        p.v_scale = st.v_scale;
        p.v_q4 = st.v_q4;
        p.k_q4 = st.k_q4;
    }
    return p;
}

int g_kv_fmt = kKvFp16;

inline bool kv_is_seal(int fmt) { return fmt == kKvSeal4 || fmt == kKvSeal2; }
inline int kv_seal_bits(int fmt) { return fmt == kKvSeal2 ? 2 : 4; }

// bytes of the K/V pools of `pages` pages (4 cells each) per format; fp16 is the 2 x al16 it always was
size_t kv_pool_bytes(const AttnShape& s, size_t pages, int fmt) {
    const size_t cells = pages * s.nkv * 4;
    if (kv_is_seal(fmt)) {
        const size_t seal_blocks = (pages * 4 + kSealBlockToks - 1) / kSealBlockToks;
        const size_t one = al16(seal_blocks * s.nkv * (s.hd / 128) * sealkv_block_bytes(kv_seal_bits(fmt)));
        return 2 * one;
    }
    if (fmt == kKvInt8 || fmt == kKvFp8) return 2 * al16(cells * s.hd) + 2 * al16(cells * (s.hd / 64) * 2);
    if (fmt == kKvQ4) return 2 * al16(cells * K::kv_q4_bytes_per_head(s.hd));
    if (fmt == kKvK8V4) return al16(cells * s.hd) + al16(cells * (s.hd / 64) * 2) + al16(cells * K::kv_q4_bytes_per_head(s.hd));
    return 2 * al16(cells * s.hd * 2);
}

// KV append of N tokens whose step records (kStepCount ints each, position in kStepPos, on the device) are `steps`: N == 1 is the decode token (the *_step kernels), N > 1 a
// batch / speculative window (the *_steps kernels).  Quantized formats only (fp16 has its own append kernels at the call sites).
void kv_append_fmt(const AttnShape& s, const AttnState& st, AttnScratch& sc, const float* k, const float* v, int N, const int32_t* steps, cudaStream_t stream) {
    if (kv_is_seal(st.kv_fmt)) {
        sealkv_append_dev(st.seal, k, v, N, steps, K::kStepCount, s.nkv, s.hd, stream);
        return;
    }
    const K::QsaShapes q = qshapes(s);
    const bool one = N == 1;
    const int32_t* d_steps = steps;
    if (st.kv_fmt == kKvInt8 || st.kv_fmt == kKvFp8) {
        if (one) K::kv_append_q8_step(st.k_q, st.v_q, st.k_scale, st.v_scale, st.page_table, d_steps, k, v, q, stream);
        else K::kv_append_q8_steps(st.k_q, st.v_q, st.k_scale, st.v_scale, st.page_table, steps, K::kStepCount, k, v, s.kv_width(), N, q, stream, nullptr);
    } else if (st.kv_fmt == kKvQ4) {   // q4_0: K and V rotated (K in place in sc.k, V into sc.v_rot), the queries are rotated by the caller
        K::fwht256_cuda(k, sc.k, (int64_t) (one ? 1 : N) * s.nkv, stream);
        K::fwht256_cuda(v, sc.v_rot, (int64_t) (one ? 1 : N) * s.nkv, stream);
        if (one) K::kv_append_q4_step(st.k_q4, st.v_q4, st.page_table, d_steps, sc.k, sc.v_rot, q, stream);
        else K::kv_append_q4_steps(st.k_q4, st.v_q4, st.page_table, steps, K::kStepCount, N, sc.k, sc.v_rot, q, stream);
    } else {   // k8v4: int8 K (unrotated, so the scores stay exact; both halves of the call write K's array) + rotated q4_0 V
        if (one) {
            K::kv_append_q8_step(st.k_q, st.k_q, st.k_scale, st.k_scale, st.page_table, d_steps, k, k, q, stream);
            K::fwht256_cuda(v, sc.v_rot, (int64_t) s.nkv, stream);
            K::kv_append_q4_step(st.v_q4, st.v_q4, st.page_table, d_steps, sc.v_rot, sc.v_rot, q, stream);
        } else {
            K::kv_append_q8_steps(st.k_q, st.k_q, st.k_scale, st.k_scale, st.page_table, steps, K::kStepCount, k, k, s.kv_width(), N, q, stream, nullptr);
            K::fwht256_cuda(v, sc.v_rot, (int64_t) N * s.nkv, stream);
            K::kv_append_q4_steps(st.v_q4, st.v_q4, st.page_table, steps, K::kStepCount, N, sc.v_rot, sc.v_rot, q, stream);
        }
    }
}

// the indexer append of N raw keys at p0 (steps already uploaded for these positions when !native)
void indexer_append(const AttnShape& s, const AttnWeights& w, const AttnState& st, AttnScratch& sc, const float* raw, int N, int p0, const AttnOptions& opt,
                    cudaStream_t stream) {
    const K::QsaShapes q = qshapes(s);
    const K::QsaIndexerBuffers ib{st.ix_tail, st.ix_dead, st.ix_pooled, st.ix_block_pos};
    if (opt.ix_native) {
        K::native_qsa_indexer_append_batch(raw, N, p0, 0, w.ixk_g, kEps, ib, q, st.max_ctx, K::rope_scaling(), stream);
    } else {
        upload_steps(s, sc, N, p0, stream);
        for (int t = 0; t < N; ++t)
            K::indexer_key_append(raw + (size_t) t * s.ixd, sc.steps + (size_t) t * K::kStepCount + K::kStepPos, 0, w.ixk_g, kEps, ib, q, g_cos, g_sin, stream);
    }
}

}  // namespace

bool attn_set_kv_format(int fmt) {
    if (fmt < kKvFp16 || fmt > kKvSeal2 || (fmt == kKvFp8 && !K::kKvFp8Built)) return false;
    g_kv_fmt = fmt;
    K::kv_set_fp8(fmt == kKvFp8);
    return true;
}
int attn_kv_format() { return g_kv_fmt; }
bool attn_parse_kv_format(const char* name, int& fmt) {
    const std::string n = name ? name : "";
    if (n == "fp16") fmt = kKvFp16;
    else if (n == "int8") fmt = kKvInt8;
    else if (n == "fp8") fmt = kKvFp8;
    else if (n == "k8v4") fmt = kKvK8V4;
    else if (n == "q4_0" || n == "q4") fmt = kKvQ4;
    else if (n == "seal4") fmt = kKvSeal4;
    else if (n == "seal2") fmt = kKvSeal2;
    else return false;
    return true;
}
const char* attn_kv_format_name(int fmt) {
    return fmt == kKvInt8 ? "int8" : fmt == kKvFp8 ? "fp8" : fmt == kKvK8V4 ? "k8v4" :
           fmt == kKvQ4 ? "q4_0" : fmt == kKvSeal4 ? "seal4" : fmt == kKvSeal2 ? "seal2" : "fp16";
}
size_t attn_state_bytes(const AttnShape& s, int max_ctx) {
    const size_t pages = (size_t) max_ctx / 4;
    const size_t seal_aux = kv_is_seal(g_kv_fmt) ? sealkv_aux_bytes(s.nkv, s.hd) : 0;
    return kv_pool_bytes(s, pages, g_kv_fmt) + seal_aux + al16(pages * 4) + al16((size_t) kTail * s.ixd * 4) + al16((size_t) s.ixd * 4) + al16((pages + 1) * s.ixd * 4) + 16;
}

bool attn_state_assign(const AttnShape& s, int max_ctx, void* base, AttnState& o) {
    if (!base || max_ctx % 4 != 0 || max_ctx < 8) return false;
    const size_t pages = (size_t) max_ctx / 4;
    uint8_t* p = (uint8_t*) base;
    o.max_ctx = max_ctx;
    o.kv_fmt = g_kv_fmt;
    {
        const size_t cells = pages * s.nkv * 4;
        if (g_kv_fmt == kKvFp16) {
            o.k_pool = (uint16_t*) p; p += al16(cells * s.hd * 2);
            o.v_pool = (uint16_t*) p; p += al16(cells * s.hd * 2);
        } else if (kv_is_seal(g_kv_fmt)) {
            const int bits = kv_seal_bits(g_kv_fmt);
            const size_t seal_blocks = (pages * 4 + kSealBlockToks - 1) / kSealBlockToks;
            const size_t one = al16(seal_blocks * s.nkv * (s.hd / 128) * sealkv_block_bytes(bits));
            uint8_t* kp = p; p += one;
            uint8_t* vp = p; p += one;
            sealkv_assign_aux(o.seal, kp, vp, p, s.nkv, s.hd, bits);
            p += sealkv_aux_bytes(s.nkv, s.hd);
        } else if (g_kv_fmt == kKvInt8 || g_kv_fmt == kKvFp8) {
            o.k_q = (int8_t*) p;      p += al16(cells * s.hd);
            o.v_q = (int8_t*) p;      p += al16(cells * s.hd);
            o.k_scale = (uint16_t*) p; p += al16(cells * (s.hd / 64) * 2);
            o.v_scale = (uint16_t*) p; p += al16(cells * (s.hd / 64) * 2);
        } else if (g_kv_fmt == kKvQ4) {
            o.k_q4 = (uint8_t*) p;    p += al16(cells * K::kv_q4_bytes_per_head(s.hd));
            o.v_q4 = (uint8_t*) p;    p += al16(cells * K::kv_q4_bytes_per_head(s.hd));
        } else {
            o.k_q = (int8_t*) p;      p += al16(cells * s.hd);
            o.k_scale = (uint16_t*) p; p += al16(cells * (s.hd / 64) * 2);
            o.v_q4 = (uint8_t*) p;    p += al16(cells * K::kv_q4_bytes_per_head(s.hd));
        }
    }
    o.page_table = (int32_t*) p; p += al16(pages * 4);
    o.ix_tail = (float*) p;   p += al16((size_t) kTail * s.ixd * 4);
    o.ix_dead = (float*) p;   p += al16((size_t) s.ixd * 4);
    o.ix_pooled = (float*) p; p += al16((pages + 1) * s.ixd * 4);
    o.ix_block_pos = (int32_t*) p;
    std::vector<int32_t> tab(pages);
    for (size_t i = 0; i < pages; ++i) tab[i] = (int32_t) i;
    return cudaMemcpy(o.page_table, tab.data(), pages * 4, cudaMemcpyHostToDevice) == cudaSuccess;
}

// Q4-ELASTIC: the same state with the K and V pools given from outside (virtual ranges mapped as the context grows, q4_kv_elastic.hpp); the rest is carved from base
size_t attn_state_bytes_ext(const AttnShape& s, int max_ctx) {
    const size_t pages = (size_t) max_ctx / 4;
    const size_t seal_aux = kv_is_seal(g_kv_fmt) ? sealkv_aux_bytes(s.nkv, s.hd) : 0;
    return seal_aux + al16(pages * 4) + al16((size_t) kTail * s.ixd * 4) + al16((size_t) s.ixd * 4) + al16((pages + 1) * s.ixd * 4) + 16;
}

size_t attn_state_bytes_ext_ix(const AttnShape& s, int max_ctx) {
    const size_t pages = (size_t) max_ctx / 4;
    const size_t seal_aux = kv_is_seal(g_kv_fmt) ? sealkv_aux_bytes(s.nkv, s.hd) : 0;
    return seal_aux + al16(pages * 4) + al16((size_t) kTail * s.ixd * 4) + al16((size_t) s.ixd * 4) + 16;
}

int attn_kv_pool_specs(const AttnShape& s, int max_ctx, KvPoolSpec out[4]) {
    const uint64_t pos = (uint64_t) max_ctx;
    const uint64_t nkv = (uint64_t) s.nkv, hd = (uint64_t) s.hd;
    auto put = [&](int i, uint64_t per_cell) { out[i].per_cell = per_cell; out[i].full = per_cell * pos; };
    const uint64_t scale = nkv * (hd / 64) * 2, q4 = nkv * (uint64_t) K::kv_q4_bytes_per_head(s.hd);
    if (g_kv_fmt == kKvFp16) { put(0, nkv * hd * 2); put(1, nkv * hd * 2); return 2; }
    if (kv_is_seal(g_kv_fmt)) {
        const uint64_t per = (uint64_t) sealkv_per_cell_bytes(s.nkv, s.hd, kv_seal_bits(g_kv_fmt));
        const uint64_t pos16 = ((pos + kSealBlockToks - 1) / kSealBlockToks) * kSealBlockToks;
        out[0].per_cell = per; out[0].full = per * pos16;
        out[1].per_cell = per; out[1].full = per * pos16;
        return 2;
    }
    if (g_kv_fmt == kKvInt8 || g_kv_fmt == kKvFp8) { put(0, nkv * hd); put(1, nkv * hd); put(2, scale); put(3, scale); return 4; }
    if (g_kv_fmt == kKvQ4) { put(0, q4); put(1, q4); return 2; }
    put(0, nkv * hd); put(1, scale); put(2, q4); return 3;   // k8v4: K int8 + its scales, V q4_0
}

int attn_kv_pool_specs_ext(const AttnShape& s, int max_ctx, KvPoolSpec out[5], bool elastic_ix) {
    const int n = attn_kv_pool_specs(s, max_ctx, out);
    if (elastic_ix) {
        // ix_pooled: 1 float[ixd] per 4-token block -> ixd bytes per cell (512 B per 4-token page = 128 B/cell).
        // Reserve +64 blocks (32 KiB) extra so ix_pooled[n_bid] tail & TC 16-block score tiles never fault on 2 MiB boundaries (e.g. 16384 cells)!
        out[n].per_cell = (uint64_t) s.ixd;
        out[n].full = ((uint64_t) max_ctx / 4 + 1) * (uint64_t) s.ixd * 4;
        out[n].extra = 64ull * (uint64_t) s.ixd * 4;
        return n + 1;
    }
    return n;
}

bool attn_state_assign_ext(const AttnShape& s, int max_ctx, void* base, uint8_t* const* pools, int n_pools, AttnState& o) {
    KvPoolSpec sp[4];
    if (!base || !pools || max_ctx % 4 != 0 || max_ctx < 8 || n_pools != attn_kv_pool_specs(s, max_ctx, sp)) return false;
    const size_t pg = (size_t) max_ctx / 4;
    uint8_t* p = (uint8_t*) base;
    o.max_ctx = max_ctx;
    o.kv_fmt = g_kv_fmt;
    o.ix_elastic = false;
    o.ix_init_pages = 0;
    if (g_kv_fmt == kKvFp16) {
        o.k_pool = (uint16_t*) pools[0]; o.v_pool = (uint16_t*) pools[1];
    } else if (kv_is_seal(g_kv_fmt)) {
        sealkv_assign_aux(o.seal, pools[0], pools[1], p, s.nkv, s.hd, kv_seal_bits(g_kv_fmt));
        p += sealkv_aux_bytes(s.nkv, s.hd);
    } else if (g_kv_fmt == kKvInt8 || g_kv_fmt == kKvFp8) {
        o.k_q = (int8_t*) pools[0]; o.v_q = (int8_t*) pools[1]; o.k_scale = (uint16_t*) pools[2]; o.v_scale = (uint16_t*) pools[3];
    } else if (g_kv_fmt == kKvQ4) {
        o.k_q4 = pools[0]; o.v_q4 = pools[1];
    } else {
        o.k_q = (int8_t*) pools[0]; o.k_scale = (uint16_t*) pools[1]; o.v_q4 = pools[2];
    }
    o.page_table = (int32_t*) p; p += al16(pg * 4);
    o.ix_tail = (float*) p;   p += al16((size_t) kTail * s.ixd * 4);
    o.ix_dead = (float*) p;   p += al16((size_t) s.ixd * 4);
    o.ix_pooled = (float*) p; p += al16((pg + 1) * s.ixd * 4);
    o.ix_block_pos = (int32_t*) p;
    std::vector<int32_t> tab(pg);
    for (size_t i = 0; i < pg; ++i) tab[i] = (int32_t) i;
    return cudaMemcpy(o.page_table, tab.data(), pg * 4, cudaMemcpyHostToDevice) == cudaSuccess;
}

bool attn_state_assign_ext_ix(const AttnShape& s, int max_ctx, void* base, uint8_t* const* pools, int n_pools, int init_cells, AttnState& o) {
    KvPoolSpec sp[5];
    if (!base || !pools || max_ctx % 4 != 0 || max_ctx < 8 || n_pools != attn_kv_pool_specs_ext(s, max_ctx, sp, true)) return false;
    const size_t pg = (size_t) max_ctx / 4;
    uint8_t* p = (uint8_t*) base;
    o.max_ctx = max_ctx;
    o.kv_fmt = g_kv_fmt;
    o.ix_elastic = true;
    o.ix_init_pages = std::max(1, std::min(max_ctx / 4, (init_cells + 3) / 4));
    if (g_kv_fmt == kKvFp16) {
        o.k_pool = (uint16_t*) pools[0]; o.v_pool = (uint16_t*) pools[1];
    } else if (kv_is_seal(g_kv_fmt)) {
        sealkv_assign_aux(o.seal, pools[0], pools[1], p, s.nkv, s.hd, kv_seal_bits(g_kv_fmt));
        p += sealkv_aux_bytes(s.nkv, s.hd);
    } else if (g_kv_fmt == kKvInt8 || g_kv_fmt == kKvFp8) {
        o.k_q = (int8_t*) pools[0]; o.v_q = (int8_t*) pools[1]; o.k_scale = (uint16_t*) pools[2]; o.v_scale = (uint16_t*) pools[3];
    } else if (g_kv_fmt == kKvQ4) {
        o.k_q4 = pools[0]; o.v_q4 = pools[1];
    } else {
        o.k_q = (int8_t*) pools[0]; o.k_scale = (uint16_t*) pools[1]; o.v_q4 = pools[2];
    }
    o.ix_pooled = (float*) pools[n_pools - 1];
    o.page_table = (int32_t*) p; p += al16(pg * 4);
    o.ix_tail = (float*) p;   p += al16((size_t) kTail * s.ixd * 4);
    o.ix_dead = (float*) p;   p += al16((size_t) s.ixd * 4);
    o.ix_block_pos = (int32_t*) p;
    std::vector<int32_t> tab(pg);
    for (size_t i = 0; i < pg; ++i) tab[i] = (int32_t) i;
    return cudaMemcpy(o.page_table, tab.data(), pg * 4, cudaMemcpyHostToDevice) == cudaSuccess;
}

void attn_state_reset(const AttnShape& s, const AttnState& st, cudaStream_t stream) {
    const size_t pages = st.ix_elastic ? (size_t) st.ix_init_pages : (size_t) st.max_ctx / 4;
    cudaMemsetAsync(st.ix_tail, 0, (size_t) kTail * s.ixd * 4, stream);
    cudaMemsetAsync(st.ix_dead, 0, (size_t) s.ixd * 4, stream);
    cudaMemsetAsync(st.ix_pooled, 0, (pages + 1) * s.ixd * 4, stream);
    cudaMemsetAsync(st.ix_block_pos, 0, 4, stream);
    if (kv_is_seal(st.kv_fmt)) sealkv_reset(st.seal, stream);
    // the KV pools need no clearing: cells are read only after they are written
}

size_t attn_scratch_bytes(const AttnShape& s, int max_n, int max_ctx) {
    const K::QsaShapes q = qshapes(s);
    const int cap = (int) K::qsa_selection_width(K::kTopkMaxCells, q);
    const int max_blocks = max_ctx / 4 + 2;
    const size_t attn_scr = (size_t) 32 * K::qsa_decode_attn_scratch_floats(cap, q) * 4;
    return 2 * al16((size_t) max_n * s.q_width() * 4) + al16((size_t) max_n * s.kv_width() * 4) + al16((size_t) max_n * s.ixh * s.ixd * 4) +
           al16((size_t) max_n * s.ixd * 4) + al16((size_t) max_n * s.nh * 4) + al16((size_t) max_n * K::kStepCount * 4) + al16((size_t) 256 * max_blocks * 4) +
           al16((size_t) max_n * cap * 4) + al16(attn_scr) + ((g_kv_fmt == kKvK8V4 || g_kv_fmt == kKvQ4) ? al16((size_t) max_n * s.kv_width() * 4) : 0) + 64;
}

bool attn_scratch_assign(const AttnShape& s, int max_n, int max_ctx, void* base, AttnScratch& o) {
    if (!base) return false;
    const K::QsaShapes q = qshapes(s);
    o.max_n = max_n;
    o.cap = (int) K::qsa_selection_width(K::kTopkMaxCells, q);
    o.max_blocks = max_ctx / 4 + 2;
    o.sel_batch = 256;
    o.attn_batch = 32;
    uint8_t* p = (uint8_t*) base;
    o.q = (float*) p;      p += al16((size_t) max_n * s.q_width() * 4);
    o.attn = (float*) p;   p += al16((size_t) max_n * s.q_width() * 4);
    o.k = (float*) p;      p += al16((size_t) max_n * s.kv_width() * 4);
    o.qi = (float*) p;     p += al16((size_t) max_n * s.ixh * s.ixd * 4);
    o.raw = (float*) p;    p += al16((size_t) max_n * s.ixd * 4);
    o.pos = (int32_t*) p;  p += al16((size_t) max_n * s.nh * 4);
    o.steps = (int32_t*) p; p += al16((size_t) max_n * K::kStepCount * 4);
    o.sel_scores = (float*) p; p += al16((size_t) 256 * o.max_blocks * 4);
    o.sel_ids = (int32_t*) p;  p += al16((size_t) max_n * o.cap * 4);
    o.attn_scratch = (float*) p;
    if (g_kv_fmt == kKvK8V4 || g_kv_fmt == kKvQ4) o.v_rot = (float*) (p + al16((size_t) 32 * K::qsa_decode_attn_scratch_floats(o.cap, q) * 4));
    return true;
}

void attn_gamma_1pw(const float* w, float* out, int n, cudaStream_t st) { gamma_kernel<<<(n + 127) / 128, 128, 0, st>>>(w, out, n); }

bool attn_global_init(const AttnShape& s, int max_pos, std::string& err) {
    if (!shape_ok(s, err)) return false;
#if defined(_WIN32)
    _putenv_s("STRATA_ROPE_TABLE", "1");
#else
    setenv("STRATA_ROPE_TABLE", "1", 1);
#endif
    // the decode attention variant with the lower latency at this geometry (attn_chunk_kernel_pre75 + merge v2, qsa_decode_attn.cu): 83 -> 55 us per layer at 4K on an A6000,
    // same results (tests); a user setting of STRATA_ATTN_DAILY (0 / 1) wins.  Read once at the first attention call.
    if (std::getenv("STRATA_ATTN_DAILY") == nullptr) {
#if defined(_WIN32)
        _putenv_s("STRATA_ATTN_DAILY", "1");
#else
        setenv("STRATA_ATTN_DAILY", "1", 1);
#endif
    }
    if (g_cos) attn_global_release();
    const int pairs = s.n_rot / 2;
    std::vector<float> hc((size_t) max_pos * pairs), hs((size_t) max_pos * pairs);
    K::build_rope_table(s.n_rot, K::rope_scaling(), max_pos, hc.data(), hs.data());
    if (cudaMalloc((void**) &g_cos, hc.size() * 4) != cudaSuccess || cudaMalloc((void**) &g_sin, hs.size() * 4) != cudaSuccess) {
        err = "attn_global_init: cudaMalloc failed";
        return false;
    }
    cudaMemcpy(g_cos, hc.data(), hc.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(g_sin, hs.data(), hs.size() * 4, cudaMemcpyHostToDevice);
    K::rope_table_set(g_cos, g_sin, max_pos, K::rope_scaling());
    return true;
}

void attn_global_release() {
    if (g_cos) K::rope_table_release(g_cos);
    cudaFree(g_cos);
    cudaFree(g_sin);
    g_cos = g_sin = nullptr;
    gpu::bw_qsa_release();
}

size_t attn_verify_bytes(const AttnShape& s, int max_n) {
    const size_t n = static_cast<size_t>(std::max(kAttnVerifyMax, max_n));
    return al16((size_t) kTail * s.ixd * 4)
         + al16(n * s.ixd * 4)
         + al16((size_t) kAttnVerifyMax * s.ixd * 4)
         + 4 * al16((size_t) kAttnVerifyMax * s.kv_width() * 4);
}
bool attn_verify_assign(const AttnShape& s, void* base, AttnVerifyBuf& o, int max_n) {
    if (!base) return false;
    const int cap = std::max(kAttnVerifyMax, max_n);
    const size_t n = static_cast<size_t>(cap);
    uint8_t* p = (uint8_t*) base;
    o.tail_save = (float*) p; p += al16((size_t) kTail * s.ixd * 4);
    o.raw       = (float*) p; p += al16(n * s.ixd * 4);
    o.raw_win   = (float*) p; p += al16((size_t) kAttnVerifyMax * s.ixd * 4);
    o.k_save    = (float*) p; p += al16((size_t) kAttnVerifyMax * s.kv_width() * 4);
    o.v_save    = (float*) p; p += al16((size_t) kAttnVerifyMax * s.kv_width() * 4);
    o.k_win     = (float*) p; p += al16((size_t) kAttnVerifyMax * s.kv_width() * 4);
    o.v_win     = (float*) p;
    o.n = 0;
    o.cap = cap;
    return true;
}

bool attn_run(const AttnShape& s, const AttnWeights& w, const AttnState& st, AttnScratch& sc, const float* q_proj, const float* k_proj, const float* v_proj,
              const float* idx_qk, int N, int pos0, float* out, cudaStream_t stream, std::string& err, const AttnOptions& opt, AttnVerifyBuf* vb) {
    if (!shape_ok(s, err)) return false;
    if (N < 1 || N > sc.max_n) { err = "attn_run: N out of range of the scratch"; return false; }
    if (pos0 < 0 || pos0 + N > st.max_ctx) { err = "attn_run: context exceeds max_ctx"; return false; }
    if (vb && N > kAttnVerifyMax) { err = "attn_run: a verify window holds at most 16 tokens"; return false; }
    const K::QsaShapes q = qshapes(s);
    const int qw = s.ixh * s.ixd;
    try {
        // 1. q / k norm + rope (q rows are the per-head [query | gate] rows of q_proj: stride 2*hd, the gate half is skipped), index split
        fill_pos_kernel<<<(N * s.nh + 255) / 256, 256, 0, stream>>>(sc.pos, N * s.nh, s.nh, pos0);
        norm_rope_rows(q_proj, 2 * s.hd, w.q_g, sc.q, N * s.nh, s.hd, s.n_rot, kEps, K::rope_scaling(), sc.pos, stream);
        fill_pos_kernel<<<(N * s.nkv + 255) / 256, 256, 0, stream>>>(sc.pos, N * s.nkv, s.nkv, pos0);
        norm_rope_rows(k_proj, s.hd, w.k_g, sc.k, N * s.nkv, s.hd, s.n_rot, kEps, K::rope_scaling(), sc.pos, stream);
        split_idx_kernel<<<(unsigned) (((size_t) N * (qw + s.ixd) + 255) / 256), 256, 0, stream>>>(idx_qk, sc.qi, sc.raw, N, qw, s.ixd);
        fill_pos_kernel<<<(N * s.ixh + 255) / 256, 256, 0, stream>>>(sc.pos, N * s.ixh, s.ixh, pos0);
        norm_rope_rows(sc.qi, s.ixd, w.ixq_g, sc.qi, N * s.ixh, s.ixd, s.n_rot, kEps, K::rope_scaling(), sc.pos, stream);
        // 2. KV append
        if (st.kv_fmt == kKvFp16) {
            kv_append_batch_kernel<<<(unsigned) (((size_t) N * s.kv_width() + 255) / 256), 256, 0, stream>>>(st.k_pool, st.v_pool, sc.k, v_proj, N, pos0, s.nkv, s.hd);
        } else if (kv_is_seal(st.kv_fmt)) {
            sealkv_append_host(st.seal, sc.k, v_proj, N, pos0, s.nkv, s.hd, stream);
        } else {
            upload_steps(s, sc, N, pos0, stream);
            kv_append_fmt(s, st, sc, sc.k, v_proj, N, sc.steps, stream);
        }
        // 3. indexer append (a window keeps what it needs to be undone)
        if (vb) {
            cudaMemcpyAsync(vb->tail_save, st.ix_tail, (size_t) kTail * s.ixd * 4, cudaMemcpyDeviceToDevice, stream);
            cudaMemcpyAsync(vb->raw, sc.raw, (size_t) N * s.ixd * 4, cudaMemcpyDeviceToDevice, stream);
            vb->n = N;
            vb->pos0 = pos0;
        }
        indexer_append(s, w, st, sc, sc.raw, N, pos0, opt, stream);
        // 4. selection: scores + top-k per query (HF widths in the step records)
        upload_steps(s, sc, N, pos0, stream);
        int dev_bw = 0;
        const bool have_dev = (cudaGetDevice(&dev_bw) == cudaSuccess);
        const bool use_bw_two_pass = have_dev && bw::qsa_fp8_on(dev_bw);
        const bool use_bw_topk256k = have_dev && bw::qsa_256k_on(dev_bw);
        std::vector<int32_t> nbid(N);
        for (int t = 0; t < N; ++t) nbid[t] = (pos0 + t + 1) / s.ixb;
        for (int t0 = 0; t0 < N; t0 += sc.sel_batch) {
            const int nb = std::min(sc.sel_batch, N - t0);
            const int32_t* steps0 = sc.steps + (size_t) t0 * K::kStepCount;
            const int64_t active = (int64_t) nbid[t0 + nb - 1] + 1;
            const float* qi0 = sc.qi + (size_t) t0 * qw;
            bool scored = false;
            if (use_bw_two_pass && active >= 4096) {
                scored = gpu::bw_qsa_two_pass_scores(st.ix_pooled, st.ix_dead, qi0, steps0, nb, sc.max_blocks, active, sc.sel_scores, stream);
            }
            if (!scored && !(opt.score_tc && K::qsa_block_scores_tc(st.ix_pooled, st.ix_dead, qi0, steps0, nb, sc.max_blocks, q, sc.sel_scores, stream, active)))
                K::qsa_block_scores(st.ix_pooled, st.ix_dead, qi0, steps0, nb, sc.max_blocks, q, sc.sel_scores, stream, active);
            if (!(use_bw_topk256k && gpu::bw_qsa_block_topk_256k(sc.sel_scores, steps0, nb, sc.max_blocks, sc.cap, active, sc.sel_ids + (size_t) t0 * sc.cap, stream)))
                K::qsa_block_topk(sc.sel_scores, steps0, nb, sc.max_blocks, sc.cap, q, sc.sel_ids + (size_t) t0 * sc.cap, stream, active);
        }
        // 5. attention over the selected tokens
        bool gated_done = false;
        if (kv_is_seal(st.kv_fmt)) {
            sealkv_attention(st.seal, sc.q, sc.sel_ids, sc.steps, K::kStepCount, sc.cap, N, s.nh, s.nkv, s.hd, sc.attn_scratch, sc.attn, stream);
        } else {
            if (st.kv_fmt == kKvQ4) K::fwht256_inplace_cuda(sc.q, (int64_t) N * s.nh, stream);   // <Hq, Hk> = <q, k>
            const K::QsaAttnPools pools = pools_of(st);
            bool done = false;
            if (opt.prompt_tc && N >= 8 && have_dev && bw::qsa_tc_on(dev_bw)) {
                done = gpu::bw_qsa_prompt_tc_gqa16(sc.q, pools, st.kv_fmt, sc.sel_ids, sc.steps, sc.cap, q, N,
                                                   q_proj, out, bw::exact_mode(dev_bw), stream);
                if (done) gated_done = true;
            }
            if (!done && opt.prompt_tc && N >= 8)
                done = K::qsa_prompt_attn_batch(sc.q, pools, sc.sel_ids, sc.steps, sc.cap, q, sc.attn, N, stream);
            if (!done) {
                for (int t0 = 0; t0 < N; t0 += sc.attn_batch) {
                    const int nb = std::min(sc.attn_batch, N - t0);
                    K::qsa_decode_attn_batch(sc.q + (size_t) t0 * s.q_width(), pools, sc.sel_ids + (size_t) t0 * sc.cap, sc.steps + (size_t) t0 * K::kStepCount, sc.cap,
                                             q, sc.attn_scratch, sc.attn + (size_t) t0 * s.q_width(), nb, stream);
                }
            }
            if (st.kv_fmt == kKvK8V4 || st.kv_fmt == kKvQ4) K::fwht256_inplace_cuda(sc.attn, (int64_t) N * s.nh, stream);   // the values are stored rotated: rotate the mix back
        }
        // 6. sigmoid output gate (second half of each q_proj head row)
        if (!gated_done) K::native_qsa_gate_apply(sc.attn, q_proj, out, N * s.nh, s.hd, stream);
    } catch (const std::exception& e) {
        err = std::string("attn_run: ") + e.what();
        return false;
    }
    return launch_ok(err, "attn_run");
}

// ---- graph-capturable decode
namespace {
__global__ void decode_pos_kernel(int32_t* pos, int32_t* steps, int p, int budget, int ixb) {
    const int i = threadIdx.x;
    if (i < 16) pos[i] = p;
    if (i == 0) {
        const int n_kv = p + 1;
        steps[K::kStepPos] = p;
        steps[K::kStepNKv] = n_kv;
        steps[K::kStepNBid] = n_kv / ixb;
        steps[K::kStepWidth] = min(n_kv, budget + n_kv % ixb);
    }
}
}  // namespace

size_t attn_decode_dev_bytes() { return 128; }
bool attn_decode_dev_assign(void* base, AttnDecodeDev& o) {
    if (!base) return false;
    o.pos = (int32_t*) base;
    o.steps = (int32_t*) ((uint8_t*) base + 64);
    return true;
}
void attn_decode_set_pos(const AttnShape& s, const AttnDecodeDev& d, int pos, cudaStream_t stream) {
    decode_pos_kernel<<<1, 32, 0, stream>>>(d.pos, d.steps, pos, s.ix_budget, s.ixb);
}

bool attn_decode_dev(const AttnShape& s, const AttnWeights& w, const AttnState& st, AttnScratch& sc, const AttnDecodeDev& d, const float* q_proj, const float* k_proj,
                     const float* v_proj, const float* idx_qk, float* out, cudaStream_t stream, std::string& err) {
    if (!shape_ok(s, err)) return false;
    if (s.nh > 16 || s.nkv > 16 || s.ixh > 16) { err = "attn_decode_dev: more than 16 rows per token"; return false; }
    const K::QsaShapes q = qshapes(s);
    const int qw = s.ixh * s.ixd;
    try {
        K::native_qsa_rms_norm_rope(q_proj, 2 * s.hd, w.q_g, sc.q, s.nh, s.hd, s.n_rot, kEps, K::rope_scaling(), d.pos, stream);
        K::native_qsa_rms_norm_rope(k_proj, s.hd, w.k_g, sc.k, s.nkv, s.hd, s.n_rot, kEps, K::rope_scaling(), d.pos, stream);
        split_idx_kernel<<<(unsigned) ((qw + s.ixd + 255) / 256), 256, 0, stream>>>(idx_qk, sc.qi, sc.raw, 1, qw, s.ixd);
        K::native_qsa_rms_norm_rope(sc.qi, s.ixd, w.ixq_g, sc.qi, s.ixh, s.ixd, s.n_rot, kEps, K::rope_scaling(), d.pos, stream);
        if (st.kv_fmt == kKvFp16) K::kv_append_step(st.k_pool, st.v_pool, st.page_table, d.steps, sc.k, v_proj, q, stream);
        else kv_append_fmt(s, st, sc, sc.k, v_proj, 1, d.steps, stream);
        const K::QsaIndexerBuffers ib{st.ix_tail, st.ix_dead, st.ix_pooled, st.ix_block_pos};
        K::native_qsa_indexer_append(sc.raw, d.steps + K::kStepPos, 0, w.ixk_g, kEps, ib, q, st.max_ctx, K::rope_scaling(), stream);
        K::qsa_block_scores(st.ix_pooled, st.ix_dead, sc.qi, d.steps, 1, sc.max_blocks, q, sc.sel_scores, stream);          // capacity grid (active = -1)
        int dev_bw = 0;
        const bool use_bw_topk256k = (cudaGetDevice(&dev_bw) == cudaSuccess) && bw::qsa_256k_on(dev_bw);
        if (!(use_bw_topk256k && gpu::bw_qsa_block_topk_256k(sc.sel_scores, d.steps, 1, sc.max_blocks, sc.cap, -1, sc.sel_ids, stream)))
            K::qsa_block_topk(sc.sel_scores, d.steps, 1, sc.max_blocks, sc.cap, q, sc.sel_ids, stream);
        if (kv_is_seal(st.kv_fmt)) {
            sealkv_attention(st.seal, sc.q, sc.sel_ids, d.steps, K::kStepCount, sc.cap, 1, s.nh, s.nkv, s.hd, sc.attn_scratch, sc.attn, stream);
        } else {
            if (st.kv_fmt == kKvQ4) K::fwht256_inplace_cuda(sc.q, (int64_t) s.nh, stream);
            K::qsa_decode_attn_batch(sc.q, pools_of(st), sc.sel_ids, d.steps, sc.cap, q, sc.attn_scratch, sc.attn, 1, stream);
            if (st.kv_fmt == kKvK8V4 || st.kv_fmt == kKvQ4) K::fwht256_inplace_cuda(sc.attn, (int64_t) s.nh, stream);
        }
        K::native_qsa_gate_apply(sc.attn, q_proj, out, s.nh, s.hd, stream);
    } catch (const std::exception& e) {
        char dbg[512];
        std::snprintf(dbg, sizeof dbg, " [q=%p qg=%p out=%p pos=%p stream=%p nh=%d nkv=%d hd=%d ixd=%d rot=%d scaling.type=%d base=%g]", (const void*) q_proj, (const void*) w.q_g,
                      (const void*) sc.q, (const void*) d.pos, (void*) stream, s.nh, s.nkv, s.hd, s.ixd, s.n_rot, (int) K::rope_scaling().type, K::rope_scaling().freq_base);
        err = std::string("attn_decode_dev: ") + e.what() + dbg;
        return false;
    }
    return launch_ok(err, "attn_decode_dev");
}

// ---- graph-capturable windows
namespace {
__global__ void win_pos_kernel(const AttnShape s, int32_t* pos_q, int32_t* pos_k, int32_t* pos_i, int32_t* steps, int pos0, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < kAttnVerifyWideMax * 16) pos_q[i] = pos0 + min(i / s.nh, n - 1);
    if (i < kAttnVerifyWideMax * 16) pos_k[i] = pos0 + min(i / s.nkv, n - 1);
    if (i < kAttnVerifyWideMax * 16) pos_i[i] = pos0 + min(i / s.ixh, n - 1);
    if (i < n) {
        const int n_kv = pos0 + i + 1;
        int32_t* r = steps + (size_t) i * K::kStepCount;
        r[K::kStepPos] = pos0 + i;
        r[K::kStepNKv] = n_kv;
        r[K::kStepNBid] = n_kv / s.ixb;
        r[K::kStepWidth] = min(n_kv, s.ix_budget + n_kv % s.ixb);
    }
}
// fp16 KV append of n cells at the positions of the step records
__global__ void kv_append_win_kernel(uint16_t* __restrict__ kp, uint16_t* __restrict__ vp, const float* __restrict__ k, const float* __restrict__ v, int n, int nkv, int hd,
                                     const int32_t* __restrict__ steps) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    const size_t total = (size_t) n * nkv * hd;
    if (i >= total) return;
    const size_t t = i / ((size_t) nkv * hd);
    const int r = (int) (i % ((size_t) nkv * hd));
    const int h = r / hd, dd = r % hd;
    const size_t cell = (size_t) steps[t * K::kStepCount + K::kStepPos];
    const size_t row = ((cell / 4) * nkv + h) * 4 + (cell % 4);
    kp[row * hd + dd] = K::f16_from_f32(k[i]);
    vp[row * hd + dd] = K::f16_from_f32(v[i]);
}
// positions of the commit's re-append: the first *keep tokens keep their position, the others become -1 (the append skips out-of-range positions)
__global__ void commit_pos_kernel(int32_t* posc, const int32_t* steps, const int32_t* keep, int n) {
    const int t = threadIdx.x;
    if (t < n) posc[t] = t < *keep ? steps[t * K::kStepCount + K::kStepPos] : -1;
}
}  // namespace

size_t attn_win_dev_bytes(const AttnShape&) { return 32768; }
bool attn_win_dev_assign(const AttnShape&, void* base, AttnWinDev& o) {
    if (!base) return false;
    uint8_t* p = (uint8_t*) base;
    o.pos_q     = (int32_t*) p; p += 4096;
    o.pos_k     = (int32_t*) p; p += 4096;
    o.pos_i     = (int32_t*) p; p += 4096;
    o.steps     = (int32_t*) p; p += 2048;
    o.posc      = (int32_t*) p; p += 2048;
    o.steps_kv  = (int32_t*) p; p += 2048;
    o.steps_win = (int32_t*) p; p += 2048;
    o.pos0_save = (int32_t*) p;
    return true;
}
void attn_win_set_pos(const AttnShape& s, const AttnWinDev& d, int pos0, int n, cudaStream_t stream) {
    win_pos_kernel<<<4, 256, 0, stream>>>(s, d.pos_q, d.pos_k, d.pos_i, d.steps, pos0, n);
}
// the same with the first position in DEVICE memory: *pos0_dev + add (MTP drafter: the position depends on the accepted count of the window before)
namespace {
__global__ void win_pos_dev_kernel(const AttnShape s, int32_t* pos_q, int32_t* pos_k, int32_t* pos_i, int32_t* steps, const int32_t* pos0p, int add, int n) {
    const int pos0 = *pos0p + add;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < kAttnVerifyWideMax * 16) pos_q[i] = pos0 + min(i / s.nh, n - 1);
    if (i < kAttnVerifyWideMax * 16) pos_k[i] = pos0 + min(i / s.nkv, n - 1);
    if (i < kAttnVerifyWideMax * 16) pos_i[i] = pos0 + min(i / s.ixh, n - 1);
    if (i < n) {
        const int n_kv = pos0 + i + 1;
        int32_t* r = steps + (size_t) i * K::kStepCount;
        r[K::kStepPos] = pos0 + i;
        r[K::kStepNKv] = n_kv;
        r[K::kStepNBid] = n_kv / s.ixb;
        r[K::kStepWidth] = min(n_kv, s.ix_budget + n_kv % s.ixb);
    }
}
}  // namespace
void attn_win_set_pos_dev(const AttnShape& s, const AttnWinDev& d, const int32_t* pos0_dev, int add, int n, cudaStream_t stream) {
    win_pos_dev_kernel<<<4, 256, 0, stream>>>(s, d.pos_q, d.pos_k, d.pos_i, d.steps, pos0_dev, add, n);
}

bool attn_window_dev(const AttnShape& s, const AttnWeights& w, const AttnState& st, AttnScratch& sc, const AttnWinDev& d, const AttnVerifyBuf& vb, int n, const float* q_proj,
                     const float* k_proj, const float* v_proj, const float* idx_qk, float* out, cudaStream_t stream, std::string& err) {
    if (!shape_ok(s, err)) return false;
    if (n < 1 || n > vb.cap || n > sc.max_n || s.nh > 16 || s.nkv > 16 || s.ixh > 16) { err = "attn_window_dev: n out of range"; return false; }
    const K::QsaShapes q = qshapes(s);
    const int qw = s.ixh * s.ixd;
    try {
        K::native_qsa_rms_norm_rope(q_proj, 2 * s.hd, w.q_g, sc.q, n * s.nh, s.hd, s.n_rot, kEps, K::rope_scaling(), d.pos_q, stream);
        K::native_qsa_rms_norm_rope(k_proj, s.hd, w.k_g, sc.k, n * s.nkv, s.hd, s.n_rot, kEps, K::rope_scaling(), d.pos_k, stream);
        split_idx_kernel<<<(unsigned) (((size_t) n * (qw + s.ixd) + 255) / 256), 256, 0, stream>>>(idx_qk, sc.qi, sc.raw, n, qw, s.ixd);
        K::native_qsa_rms_norm_rope(sc.qi, s.ixd, w.ixq_g, sc.qi, n * s.ixh, s.ixd, s.n_rot, kEps, K::rope_scaling(), d.pos_i, stream);
        if (st.kv_fmt == kKvFp16) kv_append_win_kernel<<<(unsigned) (((size_t) n * s.kv_width() + 255) / 256), 256, 0, stream>>>(st.k_pool, st.v_pool, sc.k, v_proj, n, s.nkv, s.hd, d.steps);
        else kv_append_fmt(s, st, sc, sc.k, v_proj, n, d.steps, stream);   // --kv int8 | fp8 | k8v4 | q4_0: the window's cells go through the format's own append (device step records)
        if (st.kv_fmt == kKvQ4) K::fwht256_inplace_cuda(sc.q, (int64_t) n * s.nh, stream);   // <Hq, Hk> = <q, k>
        cudaMemcpyAsync(vb.tail_save, st.ix_tail, (size_t) kTail * s.ixd * 4, cudaMemcpyDeviceToDevice, stream);
        cudaMemcpyAsync(vb.raw, sc.raw, (size_t) n * s.ixd * 4, cudaMemcpyDeviceToDevice, stream);
        const K::QsaIndexerBuffers ib{st.ix_tail, st.ix_dead, st.ix_pooled, st.ix_block_pos};
        K::native_qsa_indexer_append_steps(sc.raw, d.steps + K::kStepPos, K::kStepCount, n, 0, w.ixk_g, kEps, ib, q, st.max_ctx, K::rope_scaling(), stream);
        K::qsa_block_scores(st.ix_pooled, st.ix_dead, sc.qi, d.steps, n, sc.max_blocks, q, sc.sel_scores, stream);             // capacity grid (active = -1)
        int dev_bw = 0;
        const bool use_bw_topk256k = (cudaGetDevice(&dev_bw) == cudaSuccess) && bw::qsa_256k_on(dev_bw);
        if (!(use_bw_topk256k && gpu::bw_qsa_block_topk_256k(sc.sel_scores, d.steps, n, sc.max_blocks, sc.cap, -1, sc.sel_ids, stream)))
            K::qsa_block_topk(sc.sel_scores, d.steps, n, sc.max_blocks, sc.cap, q, sc.sel_ids, stream);
        if (kv_is_seal(st.kv_fmt)) {
            for (int t0 = 0; t0 < n; t0 += sc.attn_batch) {
                const int nb = std::min(sc.attn_batch, n - t0);
                sealkv_attention(st.seal, sc.q + (size_t) t0 * s.q_width(), sc.sel_ids + (size_t) t0 * sc.cap,
                                 d.steps + (size_t) t0 * K::kStepCount, K::kStepCount, sc.cap, nb, s.nh, s.nkv, s.hd,
                                 sc.attn_scratch, sc.attn + (size_t) t0 * s.q_width(), stream);
            }
        } else {
            const K::QsaAttnPools pools = pools_of(st);
            for (int t0 = 0; t0 < n; t0 += sc.attn_batch) {
                const int nb = std::min(sc.attn_batch, n - t0);
                K::qsa_decode_attn_batch(sc.q + (size_t) t0 * s.q_width(), pools, sc.sel_ids + (size_t) t0 * sc.cap,
                                         d.steps + (size_t) t0 * K::kStepCount, sc.cap, q, sc.attn_scratch,
                                         sc.attn + (size_t) t0 * s.q_width(), nb, stream);
            }
            if (st.kv_fmt == kKvK8V4 || st.kv_fmt == kKvQ4) K::fwht256_inplace_cuda(sc.attn, (int64_t) n * s.nh, stream);   // the values are stored rotated: rotate the mix back
        }
        K::native_qsa_gate_apply(sc.attn, q_proj, out, n * s.nh, s.hd, stream);
    } catch (const std::exception& e) {
        err = std::string("attn_window_dev: ") + e.what();
        return false;
    }
    return launch_ok(err, "attn_window_dev");
}

bool attn_window_commit_dev(const AttnShape& s, const AttnWeights& w, const AttnState& st, const AttnWinDev& d, const AttnVerifyBuf& vb, int n, const int32_t* keep_dev,
                            cudaStream_t stream, std::string& err) {
    if (n < 1 || n > vb.cap) { err = "attn_window_commit_dev: n out of range"; return false; }
    const K::QsaShapes q = qshapes(s);
    try {
        cudaMemcpyAsync(st.ix_tail, vb.tail_save, (size_t) kTail * s.ixd * 4, cudaMemcpyDeviceToDevice, stream);
        commit_pos_kernel<<<1, 64, 0, stream>>>(d.posc, d.steps, keep_dev, n);
        const K::QsaIndexerBuffers ib{st.ix_tail, st.ix_dead, st.ix_pooled, st.ix_block_pos};
        K::native_qsa_indexer_append_steps(vb.raw, d.posc, 1, n, 0, w.ixk_g, kEps, ib, q, st.max_ctx, K::rope_scaling(), stream);
    } catch (const std::exception& e) {
        err = std::string("attn_window_commit_dev: ") + e.what();
        return false;
    }
    return launch_ok(err, "attn_window_commit_dev");
}

// ---- Blackwell Stage 9: graph-capturable m<=16 tree verify + commit (100% greedy bit-identical to T=1)
namespace {

__global__ void win_tree_pos_dev_kernel(const AttnShape s,
                                        int32_t* __restrict__ pos_q,
                                        int32_t* __restrict__ pos_k,
                                        int32_t* __restrict__ pos_i,
                                        int32_t* __restrict__ steps,
                                        int32_t* __restrict__ steps_kv,
                                        int32_t* __restrict__ pos0_save,
                                        const int32_t* __restrict__ pos0p,
                                        const int32_t* __restrict__ d_depth,
                                        int n) {
    const int pos0 = *pos0p;
    const int i = threadIdx.x;
    if (i == 0) *pos0_save = pos0;
    if (i < 16 * 16) {
        const int tq = min(i / s.nh, n - 1);
        const int tk = min(i / s.nkv, n - 1);
        const int ti = min(i / s.ixh, n - 1);
        pos_q[i] = pos0 + d_depth[tq];
        pos_k[i] = pos0 + d_depth[tk];
        pos_i[i] = pos0 + d_depth[ti];
    }
    if (i < n) {
        const int dep = d_depth[i];
        const int lpos = pos0 + dep;
        const int n_kv = lpos + 1;
        int32_t* r = steps + (size_t) i * K::kStepCount;
        r[K::kStepPos]   = lpos;
        r[K::kStepNKv]   = n_kv;
        r[K::kStepNBid]  = n_kv / s.ixb;
        r[K::kStepWidth] = min(n_kv, s.ix_budget + n_kv % s.ixb);

        // Provisional KV write places node i into unique cell pos0 + i (zero sibling collision)
        int32_t* rk = steps_kv + (size_t) i * K::kStepCount;
        rk[K::kStepPos]   = pos0 + i;
        rk[K::kStepNKv]   = pos0 + i + 1;
        rk[K::kStepNBid]  = (pos0 + i + 1) / s.ixb;
        rk[K::kStepWidth] = min(pos0 + i + 1, s.ix_budget + (pos0 + i + 1) % s.ixb);
    }
}

// Exact per-node intra-window indexer block score for completed 4-token blocks b in [pos0/4, n_bid[t]).
// Matches native_qsa_indexer.cu bit-for-bit without mutating st.ix_tail or st.ix_pooled.
// Grid: (n, 5), Block: 128 (4 warps = ixd=128 dims).
__global__ void __launch_bounds__(128)
k_tree_intra_block_scores(const float* __restrict__ ix_tail,
                          const float* __restrict__ raw_win,
                          const float* __restrict__ ixk_g,
                          const float* __restrict__ qi,
                          const int32_t* __restrict__ steps,
                          const int32_t* __restrict__ pos0p,
                          const int32_t* __restrict__ d_anc,
                          const float* __restrict__ cos_tab,
                          const float* __restrict__ sin_tab,
                          int max_blocks,
                          float* __restrict__ sel_scores) {
    const int t = blockIdx.x;
    const int b_off = blockIdx.y;
    const int d = threadIdx.x;   // 0..127
    const int pos0 = *pos0p;
    const int b0 = pos0 / 4;
    const int n_bid = steps[t * K::kStepCount + K::kStepNBid];
    const int b = b0 + b_off;
    if (b >= n_bid || b >= max_blocks) return;

    __shared__ float s_val[128];
    __shared__ float s_part[4];

    // Gather 4 F16-rounded raw keys for logical positions 4*b + j (j=0..3)
    float sum = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int p = b * 4 + j;
        float v = 0.0f;
        if (p < pos0) {
            v = ix_tail[(p & 3) * 128 + d];
        } else {
            const int anc_node = d_anc[t * 16 + (p - pos0)];
            v = __half2float(__float2half_rn(raw_win[(size_t) anc_node * 128 + d]));
        }
        sum = (j == 0) ? v : __fadd_rn(sum, v);
    }
    const float mean = __fmaf_rn(0.25f, sum, 0.0f);

    float sq = mean * mean;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off);
    if ((d & 31) == 0) s_part[d >> 5] = sq;
    __syncthreads();
    const float tot_sq = s_part[0] + s_part[1] + s_part[2] + s_part[3];
    const float inv = rsqrtf(tot_sq * (1.0f / 128.0f) + kEps);
    s_val[d] = inv * mean * ixk_g[d];
    __syncthreads();

    float ky = s_val[d];
    if (d < 64) {
        const int pair = d & 31;
        const int rope_pos = b * 4;
        const float c = cos_tab[(size_t) rope_pos * 32 + pair];
        const float s = sin_tab[(size_t) rope_pos * 32 + pair];
        const float a = s_val[pair];
        const float z = s_val[pair + 32];
        ky = (d < 32) ? (a * c - z * s) : (a * s + z * c);
    }

    float score = 0.0f;
    const float* qt = qi + (size_t) t * 4 * 128;
#pragma unroll
    for (int h = 0; h < 4; ++h) {
        float dot = ky * qt[h * 128 + d];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, off);
        if ((d & 31) == 0) s_part[d >> 5] = dot;
        __syncthreads();
        if (d == 0) {
            const float hd_sum = s_part[0] + s_part[1] + s_part[2] + s_part[3];
            if (hd_sum > 0.0f) score += hd_sum;
        }
        __syncthreads();
    }
    if (d == 0) sel_scores[(size_t) t * max_blocks + b] = score;
}

// Remap selected logical cells >= pos0 to their provisional physical KV cells pos0 + anc[t][cell - pos0].
// Grid: (n, 1), Block: 256.
__global__ void __launch_bounds__(256)
k_remap_tree_sel_ids(int32_t* __restrict__ sel_ids,
                     const int32_t* __restrict__ steps,
                     const int32_t* __restrict__ pos0p,
                     const int32_t* __restrict__ d_anc,
                     int cap) {
    const int t = blockIdx.x;
    const int pos0 = *pos0p;
    const int width = steps[t * K::kStepCount + K::kStepWidth];
    int32_t* row = sel_ids + (size_t) t * cap;
    const int32_t* anc = d_anc + t * 16;
    for (int j = threadIdx.x; j < width; j += blockDim.x) {
        const int cell = row[j];
        if (cell >= pos0) {
            const int d = cell - pos0;
            if (d < 16) row[j] = pos0 + anc[d];
        }
    }
}

__global__ void k_tree_commit_meta(int32_t* __restrict__ posc,
                                   int32_t* __restrict__ steps_win,
                                   const int32_t* __restrict__ pos0p,
                                   const int32_t* __restrict__ keep_dev,
                                   int n, int budget, int ixb) {
    const int t = threadIdx.x;
    if (t >= n) return;
    const int pos0 = *pos0p;
    const int keep = max(1, min(*keep_dev, n));
    posc[t] = (t < keep) ? (pos0 + t) : -1;
    const int ct = min(t, keep - 1);
    const int cpos = pos0 + ct;
    int32_t* r = steps_win + (size_t) t * K::kStepCount;
    r[K::kStepPos]   = cpos;
    r[K::kStepNKv]   = cpos + 1;
    r[K::kStepNBid]  = (cpos + 1) / ixb;
    r[K::kStepWidth] = min(cpos + 1, budget + (cpos + 1) % ixb);
}

__global__ void __launch_bounds__(256)
k_tree_gather_commit(const float* __restrict__ k_save,
                     const float* __restrict__ v_save,
                     const float* __restrict__ raw_save,
                     float* __restrict__ k_win,
                     float* __restrict__ v_win,
                     float* __restrict__ raw_win,
                     const int32_t* __restrict__ win_slots,
                     const int32_t* __restrict__ keep_dev,
                     int n, int kv_w, int ixd) {
    const int keep = max(1, min(*keep_dev, n));
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int tot_kv = n * kv_w;
    if (i < tot_kv) {
        const int t = i / kv_w;
        const int c = i - t * kv_w;
        const int slot = win_slots[min(t, keep - 1)];
        k_win[i] = k_save[(size_t) slot * kv_w + c];
        v_win[i] = v_save[(size_t) slot * kv_w + c];
    }
    const int tot_raw = n * ixd;
    if (i < tot_raw) {
        const int t = i / ixd;
        const int c = i - t * ixd;
        const int slot = win_slots[min(t, keep - 1)];
        raw_win[i] = raw_save[(size_t) slot * ixd + c];
    }
}

__global__ void __launch_bounds__(256)
k_tree_commit_kv_fp16(uint16_t* __restrict__ kp,
                      uint16_t* __restrict__ vp,
                      const float* __restrict__ k_win,
                      const float* __restrict__ v_win,
                      const int32_t* __restrict__ pos0p,
                      const int32_t* __restrict__ keep_dev,
                      int n, int nkv, int hd) {
    const int keep = max(0, min(*keep_dev, n));
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    const size_t w = (size_t) nkv * hd;
    if (i >= (size_t) keep * w) return;
    const size_t t = i / w;
    const int r = (int) (i - t * w);
    const int h = r / hd, dd = r - h * hd;
    const size_t cell = (size_t) (*pos0p) + t;
    const size_t row = ((cell / 4) * nkv + h) * 4 + (cell % 4);
    kp[row * hd + dd] = K::f16_from_f32(k_win[i]);
    vp[row * hd + dd] = K::f16_from_f32(v_win[i]);
}

}  // namespace

void attn_win_set_tree_dev(const AttnShape& s, const AttnWinDev& d, const int32_t* pos0_dev, const int32_t* d_depth, int n, cudaStream_t stream) {
    win_tree_pos_dev_kernel<<<1, 256, 0, stream>>>(s, d.pos_q, d.pos_k, d.pos_i, d.steps, d.steps_kv, d.pos0_save, pos0_dev, d_depth, n);
}

bool attn_window_tree_dev(const AttnShape& s, const AttnWeights& w, const AttnState& st, AttnScratch& sc, const AttnWinDev& d, const AttnVerifyBuf& vb, int n,
                          const int32_t* d_anc, const float* q_proj, const float* k_proj, const float* v_proj, const float* idx_qk, float* out,
                          cudaStream_t stream, std::string& err) {
    if (!shape_ok(s, err)) return false;
    if (n < 1 || n > kAttnVerifyMax || n > sc.max_n || s.nh > 16 || s.nkv > 16 || s.ixh > 16) {
        err = "attn_window_tree_dev: n out of range";
        return false;
    }
    const K::QsaShapes q = qshapes(s);
    const int qw = s.ixh * s.ixd;
    try {
        // 1. Q/K/IXQ RMSNorm + RoPE at logical depth positions pos0 + depth[t]
        K::native_qsa_rms_norm_rope(q_proj, 2 * s.hd, w.q_g, sc.q, n * s.nh, s.hd, s.n_rot, kEps, K::rope_scaling(), d.pos_q, stream);
        K::native_qsa_rms_norm_rope(k_proj, s.hd, w.k_g, sc.k, n * s.nkv, s.hd, s.n_rot, kEps, K::rope_scaling(), d.pos_k, stream);
        split_idx_kernel<<<(unsigned) (((size_t) n * (qw + s.ixd) + 255) / 256), 256, 0, stream>>>(idx_qk, sc.qi, sc.raw, n, qw, s.ixd);
        K::native_qsa_rms_norm_rope(sc.qi, s.ixd, w.ixq_g, sc.qi, n * s.ixh, s.ixd, s.n_rot, kEps, K::rope_scaling(), d.pos_i, stream);

        // 2. Save unrotated K, raw V, raw indexer keys for commit (zero sibling collision)
        cudaMemcpyAsync(vb.k_save, sc.k, (size_t) n * s.kv_width() * 4, cudaMemcpyDeviceToDevice, stream);
        cudaMemcpyAsync(vb.v_save, v_proj, (size_t) n * s.kv_width() * 4, cudaMemcpyDeviceToDevice, stream);
        cudaMemcpyAsync(vb.raw, sc.raw, (size_t) n * s.ixd * 4, cudaMemcpyDeviceToDevice, stream);

        // 3. Provisional KV write into unique physical cells pos0 + t (t = 0..n-1)
        if (st.kv_fmt == kKvFp16) {
            kv_append_win_kernel<<<(unsigned) (((size_t) n * s.kv_width() + 255) / 256), 256, 0, stream>>>(
                st.k_pool, st.v_pool, sc.k, v_proj, n, s.nkv, s.hd, d.steps_kv);
        } else {
            kv_append_fmt(s, st, sc, sc.k, v_proj, n, d.steps_kv, stream);
        }
        if (st.kv_fmt == kKvQ4) K::fwht256_inplace_cuda(sc.q, (int64_t) n * s.nh, stream);

        // 4. Indexer block scores WITHOUT mutating st.ix_tail / st.ix_pooled:
        //    - committed blocks b < pos0/4 are already exact in st.ix_pooled
        //    - intra-window blocks pos0/4 <= b < n_bid[t] are overwritten per-node along d_anc[t]
        K::qsa_block_scores(st.ix_pooled, st.ix_dead, sc.qi, d.steps, n, sc.max_blocks, q, sc.sel_scores, stream);
        if (g_cos && g_sin) {
            k_tree_intra_block_scores<<<dim3(n, 5), 128, 0, stream>>>(
                st.ix_tail, sc.raw, w.ixk_g, sc.qi, d.steps, d.pos0_save, d_anc, g_cos, g_sin, sc.max_blocks, sc.sel_scores);
        }
        int dev_bw = 0;
        const bool use_bw_topk256k = (cudaGetDevice(&dev_bw) == cudaSuccess) && bw::qsa_256k_on(dev_bw);
        if (!(use_bw_topk256k && gpu::bw_qsa_block_topk_256k(sc.sel_scores, d.steps, n, sc.max_blocks, sc.cap, -1, sc.sel_ids, stream)))
            K::qsa_block_topk(sc.sel_scores, d.steps, n, sc.max_blocks, sc.cap, q, sc.sel_ids, stream);

        // 5. Remap logical cells >= pos0 to provisional physical cells pos0 + d_anc[t][cell - pos0]
        k_remap_tree_sel_ids<<<n, 256, 0, stream>>>(sc.sel_ids, d.steps, d.pos0_save, d_anc, sc.cap);

        // 6. Standard attention over the remapped exact ancestor cells + output gate
        if (kv_is_seal(st.kv_fmt)) {
            sealkv_attention(st.seal, sc.q, sc.sel_ids, d.steps, K::kStepCount, sc.cap, n, s.nh, s.nkv, s.hd, sc.attn_scratch, sc.attn, stream);
        } else {
            K::qsa_decode_attn_batch(sc.q, pools_of(st), sc.sel_ids, d.steps, sc.cap, q, sc.attn_scratch, sc.attn, n, stream);
            if (st.kv_fmt == kKvK8V4 || st.kv_fmt == kKvQ4) K::fwht256_inplace_cuda(sc.attn, (int64_t) n * s.nh, stream);
        }
        K::native_qsa_gate_apply(sc.attn, q_proj, out, n * s.nh, s.hd, stream);
    } catch (const std::exception& e) {
        err = std::string("attn_window_tree_dev: ") + e.what();
        return false;
    }
    return launch_ok(err, "attn_window_tree_dev");
}

bool attn_window_commit_tree_dev(const AttnShape& s, const AttnWeights& w, const AttnState& st, AttnScratch& sc, const AttnWinDev& d, const AttnVerifyBuf& vb, int n,
                                 const int32_t* d_win_slots, const int32_t* keep_dev, cudaStream_t stream, std::string& err) {
    if (n < 1 || n > kAttnVerifyMax) { err = "attn_window_commit_tree_dev: n out of range"; return false; }
    const K::QsaShapes q = qshapes(s);
    try {
        k_tree_commit_meta<<<1, 32, 0, stream>>>(d.posc, d.steps_win, d.pos0_save, keep_dev, n, s.ix_budget, s.ixb);
        const int max_el = std::max(n * s.kv_width(), n * s.ixd);
        k_tree_gather_commit<<<(max_el + 255) / 256, 256, 0, stream>>>(
            vb.k_save, vb.v_save, vb.raw, vb.k_win, vb.v_win, vb.raw_win, d_win_slots, keep_dev, n, s.kv_width(), s.ixd);
        // Write winning KV cells into contiguous positions pos0 .. pos0 + keep - 1
        if (st.kv_fmt == kKvFp16) {
            k_tree_commit_kv_fp16<<<(unsigned) (((size_t) n * s.kv_width() + 255) / 256), 256, 0, stream>>>(
                st.k_pool, st.v_pool, vb.k_win, vb.v_win, d.pos0_save, keep_dev, n, s.nkv, s.hd);
        } else {
            kv_append_fmt(s, st, sc, vb.k_win, vb.v_win, n, d.steps_win, stream);
        }
        // Append winning raw indexer keys at pos0 .. pos0 + keep - 1 (st.ix_tail was untouched during verify!)
        const K::QsaIndexerBuffers ib{st.ix_tail, st.ix_dead, st.ix_pooled, st.ix_block_pos};
        K::native_qsa_indexer_append_steps(vb.raw_win, d.posc, 1, n, 0, w.ixk_g, kEps, ib, q, st.max_ctx, K::rope_scaling(), stream);
    } catch (const std::exception& e) {
        err = std::string("attn_window_commit_tree_dev: ") + e.what();
        return false;
    }
    return launch_ok(err, "attn_window_commit_tree_dev");
}

bool attn_rollback(const AttnShape& s, const AttnWeights& w, const AttnState& st, AttnScratch& sc, AttnVerifyBuf& vb, int n_keep, cudaStream_t stream, std::string& err,
                   const AttnOptions& opt) {
    if (n_keep < 0 || n_keep > vb.n) { err = "attn_rollback: n_keep out of range"; return false; }
    try {
        cudaMemcpyAsync(st.ix_tail, vb.tail_save, (size_t) kTail * s.ixd * 4, cudaMemcpyDeviceToDevice, stream);
        if (n_keep > 0) indexer_append(s, w, st, sc, vb.raw, n_keep, vb.pos0, opt, stream);
    } catch (const std::exception& e) {
        err = std::string("attn_rollback: ") + e.what();
        return false;
    }
    vb.n = 0;
    return launch_ok(err, "attn_rollback");
}

}  // namespace strata::q4lite
