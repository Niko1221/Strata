#pragma once
// Cleanroom CUDA implementation of DFlash2 (Block Diffusion Parallel Speculative Decoding)
// + MTP (Multi-Token Prediction) sidecar (`MGDF0001`) for Muse-Glimmer 1.5 30B.
//
// Generates all B=7 speculative token hidden states in parallel in a single block-diffusion
// forward pass conditioned on the target model's last hidden state h_last[N], then projects
// through the shared target LM head (output.weight) for lossless 8-row target verification.

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#if defined(__CUDACC__) && !defined(__HIPCC__) && !defined(STRATA_USE_HIP)
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include "muse_index.cuh"
#include "muse_pdl.cuh"
#include "strata/kernels/research_opt_primitives.cuh"

namespace strata::muse_glimmer::dflash2 {

static constexpr int kBlockLen = 7;  // Generates 7 draft tokens -> 8-row verify tile [t0, d1..d7]

struct Header {
    char magic[8];        // "MGDF0001"
    uint32_t block_len;   // 7
    uint32_t n_embd;      // 6656
    uint32_t rank;        // 256
    uint32_t ffn_dim;     // 512
    uint32_t n_steps;     // 2 (DFlash2 bidirectional block denoising steps)
    uint32_t reserved;
};

struct WeightsDev {
    int block_len = 0;
    int n_embd = 0;
    int rank = 0;
    int ffn_dim = 0;
    int n_steps = 0;
    // FP32 device pointers (total ~14 MiB for rank=256, N=6656)
    float* ctx_down = nullptr;    // [R, N]
    float* slot_emb = nullptr;    // [B, R]
    float* block_attn = nullptr;  // [S, B, B] (DFlash2 non-causal full-block mixing per step)
    float* ff_up = nullptr;       // [S, F, R]
    float* ff_down = nullptr;     // [S, R, F]
    float* out_up = nullptr;      // [N, R] (shared MTP projection back to model hidden space)
    float* mtp_scale = nullptr;   // [B, R] (per-position MTP modulation)
    // Reusable tiny scratch buffers
    float* z_cur = nullptr;       // [B, R]
    float* z_nxt = nullptr;       // [B, R]
    float* ff_buf = nullptr;      // [B, F]

    bool valid() const { return ctx_down != nullptr && out_up != nullptr && block_len == kBlockLen; }

    void free_all() {
        auto rel = [](float*& p) {
            if (p) {
                cudaFree(p);
                p = nullptr;
            }
        };
        rel(ctx_down);
        rel(slot_emb);
        rel(block_attn);
        rel(ff_up);
        rel(ff_down);
        rel(out_up);
        rel(mtp_scale);
        rel(z_cur);
        rel(z_nxt);
        rel(ff_buf);
        block_len = n_embd = rank = ffn_dim = n_steps = 0;
    }
};

// Step 1: Project target h_last[N] -> ctx[R] and initialize z[B, R] = ctx + slot_emb[b]
__global__ void k_dflash2_init(const float* __restrict__ h_last,
                               const float* __restrict__ ctx_down,
                               const float* __restrict__ slot_emb,
                               float* __restrict__ z_out,
                               int n_embd, int rank, int block_len) {
    const int r = int(blockIdx.x);
    if (r >= rank) return;
    const int tid = int(threadIdx.x);
    const float* w = ctx_down + size_t(r) * size_t(n_embd);
    float acc = 0.0f;
    for (int i = tid; i < n_embd; i += int(blockDim.x)) acc = fmaf(h_last[i], w[i], acc);
    // Block reduction (256 threads = 8 warps)
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
    __shared__ float sm[8];
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (lane == 0) sm[warp] = acc;
    __syncthreads();
    if (tid == 0) {
        float c = 0.0f;
        for (int w_i = 0; w_i < (int(blockDim.x) >> 5); ++w_i) c += sm[w_i];
        for (int b = 0; b < block_len; ++b) z_out[b * rank + r] = c + slot_emb[b * rank + r];
    }
    muse_pdl_trigger();
}

// Step 1b: Personal Research — Normed Triality 8D-block Spin(8) orthogonal rotation (7 Clifford
// generators parameterized from context z[b, 0..7], applied identically to all R/8 = 32 8D blocks).
// Strictly preserves ||z_b||_2 (normed orthogonal transformation) while adapting block geometry.
__global__ void k_dflash2_triality_rot(float* __restrict__ z, int block_len, int rank) {
    muse_pdl_wait();
    const int b = int(blockIdx.y);
    const int blk8 = int(blockIdx.x);  // 0 .. (rank/8 - 1)
    if (b >= block_len || blk8 * 8 + 7 >= rank) return;
    // Derive 7 bounded plane-rotation angles from slot context head (shared across blocks)
    const float* z0 = z + size_t(b) * size_t(rank);
    float v[8];
    float* zb = z + size_t(b) * size_t(rank) + size_t(blk8) * 8;
#pragma unroll
    for (int i = 0; i < 8; ++i) v[i] = zb[i];
    strata::kernels::research_opt::triality_rot8_inplace(v, z0);
#pragma unroll
    for (int i = 0; i < 8; ++i) zb[i] = v[i];
    muse_pdl_trigger();
}

// Step 2a: Light-Cone constrained + Sinkhorn-Knopp Doubly Stochastic (Birkhoff polytope)
// 7x7 block diffusion mixing + SiLU FFN up-projection.
// Guarantees spectral norm <= 1 (exact row/col sum == 1, non-negative) and causal light-cone decay.
__global__ void k_dflash2_mix_up(const float* __restrict__ z_in,
                                 const float* __restrict__ b_attn,
                                 const float* __restrict__ ff_up,
                                 float* __restrict__ ff_buf,
                                 int block_len, int rank, int ffn_dim, int step_idx) {
    muse_pdl_wait();
    // Compute 7x7 Light-Cone + Sinkhorn-Knopp doubly stochastic matrix once per block in shared memory
    __shared__ float ds[kBlockLen][kBlockLen];
    if (threadIdx.x == 0) {
        strata::kernels::research_opt::lightcone_sinkhorn_project<kBlockLen>(b_attn, ds, step_idx);
    }
    __syncthreads();

    const int b = int(blockIdx.y);
    const int f = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x);
    if (b >= block_len || f >= ffn_dim) return;
    const float* wu = ff_up + size_t(f) * size_t(rank);
    float acc = 0.0f;
    for (int r = 0; r < rank; ++r) {
        float m = 0.0f;
#pragma unroll
        for (int j = 0; j < kBlockLen; ++j) m = fmaf(ds[b][j], z_in[j * rank + r], m);
        acc = fmaf(m, wu[r], acc);
    }
    const float sig = 1.0f / (1.0f + expf(-fminf(fmaxf(acc, -30.0f), 30.0f)));
    ff_buf[b * ffn_dim + f] = acc * sig;
}

// Step 2b: FFN down-projection + residual + RMSNorm over rank dimension
__global__ void k_dflash2_down_norm(const float* __restrict__ z_in,
                                    const float* __restrict__ ff_buf,
                                    const float* __restrict__ ff_down,
                                    float* __restrict__ z_out,
                                    int block_len, int rank, int ffn_dim) {
    const int b = int(blockIdx.x);
    if (b >= block_len) return;
    const int tid = int(threadIdx.x);
    extern __shared__ float sm_z[];
    const float* fb = ff_buf + size_t(b) * size_t(ffn_dim);
    float ss = 0.0f;
    for (int r = tid; r < rank; r += int(blockDim.x)) {
        const float* wd = ff_down + size_t(r) * size_t(ffn_dim);
        float acc = z_in[b * rank + r];
        for (int f = 0; f < ffn_dim; ++f) acc = fmaf(fb[f], wd[f], acc);
        sm_z[r] = acc;
        ss = fmaf(acc, acc, ss);
    }
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, off);
    __shared__ float sm_w[8];
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (lane == 0) sm_w[warp] = ss;
    __syncthreads();
    __shared__ float inv_rms;
    if (tid == 0) {
        float tot = 0.0f;
        for (int w_i = 0; w_i < (int(blockDim.x) >> 5); ++w_i) tot += sm_w[w_i];
        inv_rms = rsqrtf(tot / float(rank) + 1e-5f);
    }
    __syncthreads();
    for (int r = tid; r < rank; r += int(blockDim.x)) {
        z_out[b * rank + r] = sm_z[r] * inv_rms;
    }
    muse_pdl_trigger();
}

// Step 3: MTP output projection z[B, R] * mtp_scale[B, R] -> h_pred[B, N]
__global__ void k_dflash2_mtp_out(const float* __restrict__ z_in,
                                  const float* __restrict__ mtp_scale,
                                  const float* __restrict__ out_up,
                                  float* __restrict__ h_out,
                                  int block_len, int rank, int n_embd) {
    muse_pdl_wait();
    const int b = int(blockIdx.y);
    const int n = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x);
    if (b >= block_len || n >= n_embd) return;
    const float* wo = out_up + size_t(n) * size_t(rank);
    const float* zb = z_in + size_t(b) * size_t(rank);
    const float* ms = mtp_scale + size_t(b) * size_t(rank);
    float acc = 0.0f;
    for (int r = 0; r < rank; ++r) acc = fmaf(zb[r] * ms[r], wo[r], acc);
    h_out[size_t(b) * size_t(n_embd) + size_t(n)] = acc;
}

inline bool load_mgdf(const char* path, int expected_n_embd, WeightsDev& out, std::string& err) {
    out.free_all();
    std::ifstream fi(path, std::ios::binary);
    if (!fi) {
        err = std::string("failed to open MGDF0001 file: ") + path;
        return false;
    }
    Header hdr{};
    fi.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
    if (!fi || std::memcmp(hdr.magic, "MGDF0001", 8) != 0) {
        err = "invalid MGDF0001 magic";
        return false;
    }
    if (int(hdr.block_len) != kBlockLen || int(hdr.n_embd) != expected_n_embd ||
        hdr.rank == 0 || hdr.rank > 1024 || hdr.ffn_dim == 0 || hdr.n_steps == 0 || hdr.n_steps > 4) {
        err = "invalid MGDF0001 dimensions";
        return false;
    }
    const int B = int(hdr.block_len);
    const int N = int(hdr.n_embd);
    const int R = int(hdr.rank);
    const int F = int(hdr.ffn_dim);
    const int S = int(hdr.n_steps);

    auto read_upload = [&](size_t count, float*& dev_ptr) -> bool {
        std::vector<float> host(count);
        fi.read(reinterpret_cast<char*>(host.data()), std::streamsize(count * sizeof(float)));
        if (!fi) return false;
        if (cudaMalloc(&dev_ptr, count * sizeof(float)) != cudaSuccess) return false;
        if (cudaMemcpy(dev_ptr, host.data(), count * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) return false;
        return true;
    };

    bool ok = read_upload(size_t(R) * N, out.ctx_down) &&
              read_upload(size_t(B) * R, out.slot_emb) &&
              read_upload(size_t(S) * B * B, out.block_attn) &&
              read_upload(size_t(S) * F * R, out.ff_up) &&
              read_upload(size_t(S) * R * F, out.ff_down) &&
              read_upload(size_t(N) * R, out.out_up) &&
              read_upload(size_t(B) * R, out.mtp_scale) &&
              cudaMalloc(&out.z_cur, size_t(B) * R * sizeof(float)) == cudaSuccess &&
              cudaMalloc(&out.z_nxt, size_t(B) * R * sizeof(float)) == cudaSuccess &&
              cudaMalloc(&out.ff_buf, size_t(B) * F * sizeof(float)) == cudaSuccess;
    if (!ok) {
        out.free_all();
        err = "failed reading or uploading MGDF0001 weights";
        return false;
    }
    out.block_len = B;
    out.n_embd = N;
    out.rank = R;
    out.ffn_dim = F;
    out.n_steps = S;
    return true;
}

// Step 4: GPU-internal token decision integrating NKAT-URT-CIK calibrated expected-acceptance
// budget certificate + QSA semantic page match boost.
// Computes exact top-1 posterior probability p1[b] = 1 / sum_v exp(l_v - l_max) on GPU for each
// slot b=0..6, evaluates CIK expected accepted length E_acc = sum_{k=0..6} prod_{j=0..k} p1[j],
// and sets offered = 1 iff (E_acc + qsa_boost) >= margin_floor (zero host logit transfer).
__global__ void k_dflash2_token_decision(const float* __restrict__ logits_7v,
                                         int vocab, int32_t last_tok, float margin_floor,
                                         const float* __restrict__ qsa_keys, int qsa_pos,
                                         const MuseCone* __restrict__ cone,
                                         int32_t* __restrict__ out_ids,
                                         int32_t* __restrict__ out_offered,
                                         float* __restrict__ out_margin) {
    muse_pdl_wait();
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int nw = int(blockDim.x) >> 5;

    // Optional QSA semantic page similarity boost (128-dim page key match)
    float qsa_boost = 0.0f;
    if (qsa_keys != nullptr && qsa_pos >= 8 && tid < 32) {
        const int cur_page = (qsa_pos - 1) >> 2;
        const int first_page = cur_page > 64 ? cur_page - 64 : 0;
        const float* cur_k = qsa_keys + size_t(cur_page) * 128;
        float ck[4];
#pragma unroll
        for (int d = 0; d < 4; ++d) ck[d] = cur_k[tid + d * 32];
        float max_dot = 0.0f;
        for (int p = cur_page - 1; p >= first_page; --p) {
            const float* pk = qsa_keys + size_t(p) * 128;
            float dot = 0.0f;
#pragma unroll
            for (int d = 0; d < 4; ++d) dot = fmaf(ck[d], pk[tid + d * 32], dot);
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, off);
            if (dot > max_dot) max_dot = dot;
        }
        if (tid == 0 && max_dot > 0.65f) qsa_boost = (max_dot - 0.65f) * 0.5f;
    }
    __shared__ float sm_qsa_boost;
    if (tid == 0) sm_qsa_boost = qsa_boost;
    __syncthreads();

    __shared__ float sm_val[8];
    __shared__ int sm_idx[8];
    __shared__ float sm_max;
    __shared__ float sm_p1[kBlockLen];

    for (int b = 0; b < kBlockLen; ++b) {
        const float* row = logits_7v + size_t(b) * size_t(vocab);
        float m1 = -1e30f;
        int idx1 = 0;
        for (int v = tid; v < vocab; v += int(blockDim.x)) {
            const float val = row[v];
            if (val > m1) {
                m1 = val;
                idx1 = v;
            }
        }
        for (int off = 16; off > 0; off >>= 1) {
            const float o1 = __shfl_down_sync(0xffffffffu, m1, off);
            const int oi = __shfl_down_sync(0xffffffffu, idx1, off);
            if (o1 > m1) {
                m1 = o1;
                idx1 = oi;
            }
        }
        if (lane == 0) {
            sm_val[warp] = m1;
            sm_idx[warp] = idx1;
        }
        __syncthreads();
        if (tid == 0) {
            float best1 = -1e30f;
            int best_i = 0;
            for (int w = 0; w < nw; ++w) {
                if (sm_val[w] > best1) {
                    best1 = sm_val[w];
                    best_i = sm_idx[w];
                }
            }
            sm_max = best1;
            out_ids[b + 1] = best_i;
        }
        __syncthreads();

        // Exact softmax denominator for CIK calibrated top-1 posterior probability p1[b]
        const float mx = sm_max;
        float sum_e = 0.0f;
        for (int v = tid; v < vocab; v += int(blockDim.x)) {
            const float diff = row[v] - mx;
            if (diff > -20.0f) sum_e += expf(diff);
        }
        for (int off = 16; off > 0; off >>= 1) sum_e += __shfl_down_sync(0xffffffffu, sum_e, off);
        if (lane == 0) sm_val[warp] = sum_e;
        __syncthreads();
        if (tid == 0) {
            float tot = 0.0f;
            for (int w = 0; w < nw; ++w) tot += sm_val[w];
            sm_p1[b] = (tot > 0.0f) ? (1.0f / tot) : 0.0f;
        }
        __syncthreads();
    }

    if (tid == 0) {
        out_ids[0] = last_tok;
        const float cone_tau = (cone != nullptr && cone->pages > 0 && isfinite(cone->tau)) ? cone->tau : -1.0f;
        const float score = strata::kernels::research_opt::cik_expected_acceptance<kBlockLen>(
            sm_p1, sm_qsa_boost, cone_tau);
        *out_margin = score;
        *out_offered = (isfinite(score) && score >= margin_floor) ? 1 : 0;
    }
}

// Launch complete DFlash2 + MTP + Triality 8D orthogonal rotation into h_out[7, N]
inline cudaError_t run_hidden(const WeightsDev& w, const float* h_last_dev, float* h_out_dev, cudaStream_t stream) {
    const int B = w.block_len;
    const int N = w.n_embd;
    const int R = w.rank;
    const int F = w.ffn_dim;
    k_dflash2_init<<<R, 256, 0, stream>>>(h_last_dev, w.ctx_down, w.slot_emb, w.z_cur, N, R, B);
    if ((R & 7) == 0) {
        dim3 grid_tri(R / 8, B);
        k_dflash2_triality_rot<<<grid_tri, 1, 0, stream>>>(w.z_cur, B, R);
    }
    float* cur = w.z_cur;
    float* nxt = w.z_nxt;
    for (int s = 0; s < w.n_steps; ++s) {
        const float* ba = w.block_attn + size_t(s) * B * B;
        const float* fu = w.ff_up + size_t(s) * F * R;
        const float* fd = w.ff_down + size_t(s) * R * F;
        dim3 grid_up((F + 127) / 128, B);
        k_dflash2_mix_up<<<grid_up, 128, 0, stream>>>(cur, ba, fu, w.ff_buf, B, R, F, s);
        k_dflash2_down_norm<<<B, 256, size_t(R) * sizeof(float), stream>>>(cur, w.ff_buf, fd, nxt, B, R, F);
        float* tmp = cur;
        cur = nxt;
        nxt = tmp;
    }
    dim3 grid_out((N + 127) / 128, B);
    k_dflash2_mtp_out<<<grid_out, 128, 0, stream>>>(cur, w.mtp_scale, w.out_up, h_out_dev, B, R, N);
    return cudaGetLastError();
}

inline cudaError_t run_token_decision(const float* logits_7v, int vocab, int32_t last_tok, float margin_floor,
                                      const float* qsa_keys, int qsa_pos, const MuseCone* cone,
                                      int32_t* out_ids, int32_t* out_offered, float* out_margin, cudaStream_t stream) {
    // Single-block exact CIK posterior mass + Light-Cone (MuseCone) reduction over all 7 slots
    k_dflash2_token_decision<<<1, 256, 0, stream>>>(
        logits_7v, vocab, last_tok, margin_floor, qsa_keys, qsa_pos, cone, out_ids, out_offered, out_margin);
    return cudaGetLastError();
}

}  // namespace strata::muse_glimmer::dflash2

#endif  // defined(__CUDACC__) && !defined(__HIPCC__) && !defined(STRATA_USE_HIP)
