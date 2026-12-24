// hy4_mtp.hip.h - Cleanroom built-in blk.42 MTP (Multi-Token Prediction) drafter fallback for Hy4.1-Flash GGUF.
// Supports native BF16(30) and load-time BF16->Q8_0(28) quantization of blk.42.* from Shard 1,
// reusing Strata's cleanroom HIP MLA + GGUF quant kernels across RDNA4 / RDNA3 / RDNA3.5 UMA / RDNA2.
// Copyright (c) 2026 Niko1221 and the Strata contributors, SPDX-License-Identifier: MIT.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>

#include "hy4_graph.hip.h"

namespace hy4 {

namespace mtpk {

// Cleanroom host BF16 -> Q8_0 (32-weight block: fp16 d + 32 int8 qs = 34 B) quantizer for blk.42 load-time compression.
inline uint16_t f32_to_fp16_host(float v) {
    uint32_t x;
    std::memcpy(&x, &v, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = (int32_t)((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x007FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        mant |= 0x00800000u;
        const uint32_t shift = (uint32_t)(14 - exp);
        return (uint16_t)(sign | ((mant + (1u << (shift - 1))) >> shift));
    }
    if (exp >= 31) return (uint16_t)(sign | 0x7BFFu);
    return (uint16_t)(sign | ((uint32_t)exp << 10) | ((mant + 0x1000u) >> 13));
}

inline void quantize_bf16_to_q8_0(const uint16_t* src, size_t n_elems, uint8_t* dst) {
    const size_t nblk = n_elems / 32;
    for (size_t b = 0; b < nblk; ++b) {
        const uint16_t* s = src + b * 32;
        float vals[32];
        float amax = 0.f;
        for (int i = 0; i < 32; ++i) {
            vals[i] = gcpu::bf16_to_f32(s[i]);
            amax = std::max(amax, std::fabs(vals[i]));
        }
        const float d = amax / 127.0f;
        const float inv = (d > 0.f) ? (1.0f / d) : 0.f;
        uint8_t* out = dst + b * 34;
        const uint16_t d16 = f32_to_fp16_host(d);
        std::memcpy(out, &d16, 2);
        int8_t* q = reinterpret_cast<int8_t*>(out + 2);
        for (int i = 0; i < 32; ++i) {
            int qi = (int)std::lrintf(vals[i] * inv);
            if (qi > 127) qi = 127;
            if (qi < -127) qi = -127;
            q[i] = (int8_t)qi;
        }
    }
}

// Direct top-k routed MoE expert GU + SwiGLU(clamp=10) for blk.42 (single token or small batch M <= 8).
// Wg / Wu: [512][1536][1536] in GGUF FMT_G_Q8_0 or FMT_G_BF16.
// grid: (192, topk * M), block: 256 (8 waves x 32 lanes = 8 output rows per block).
template <int FMT>
__global__ void __launch_bounds__(256) k_mtp_moe_gu(const uint8_t* __restrict__ Wg, const uint8_t* __restrict__ Wu,
                                                    const __half* __restrict__ z, const int32_t* __restrict__ ids,
                                                    __half* __restrict__ h2, int topk) {
    const int pid = blockIdx.y;
    const int tok = pid / topk;
    const int e = ids[pid];
    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
    const int r = blockIdx.x * 8 + wave;
    __shared__ uint4 xs[192];
    for (int i = tid; i < 192; i += 256) xs[i] = *reinterpret_cast<const uint4*>(z + (size_t)tok * 1536 + i * 8);
    __syncthreads();
    const size_t rb = gq::gguf_row_bytes(FMT, 1536);
    const size_t e_bytes = (size_t)1536 * rb;
    const uint8_t* rg = Wg + (size_t)e * e_bytes + (size_t)r * rb;
    const uint8_t* ru = Wu + (size_t)e * e_bytes + (size_t)r * rb;
    float ag = 0.f, au = 0.f;
#pragma unroll
    for (int s = 0; s < 6; ++s) {
        float wg[8], wu[8];
        gq::decode_8_f32<FMT>(rg, s, lane, wg);
        gq::decode_8_f32<FMT>(ru, s, lane, wu);
        const uint4 xv = xs[s * 32 + lane];
        float x0, x1, x2, x3, x4, x5, x6, x7;
        h2_unpack(xv.x, x0, x1); h2_unpack(xv.y, x2, x3);
        h2_unpack(xv.z, x4, x5); h2_unpack(xv.w, x6, x7);
        ag += wg[0]*x0 + wg[1]*x1 + wg[2]*x2 + wg[3]*x3 + wg[4]*x4 + wg[5]*x5 + wg[6]*x6 + wg[7]*x7;
        au += wu[0]*x0 + wu[1]*x1 + wu[2]*x2 + wu[3]*x3 + wu[4]*x4 + wu[5]*x5 + wu[6]*x6 + wu[7]*x7;
    }
#pragma unroll
    for (int o = 16; o >= 1; o >>= 1) { ag += __shfl_xor(ag, o); au += __shfl_xor(au, o); }
    if (lane == 0) h2[(size_t)pid * 1536 + r] = __float2half(gq::hy4_swiglu_clamp(ag, au));
}

// Direct top-k routed MoE expert Down for blk.42: grid (192, topk * M), block 256.
template <int FMT>
__global__ void __launch_bounds__(256) k_mtp_moe_dn(const uint8_t* __restrict__ Wd, const __half* __restrict__ h2,
                                                    const int32_t* __restrict__ ids, const float* __restrict__ wts,
                                                    float* __restrict__ parts) {
    const int pid = blockIdx.y;
    const int e = ids[pid];
    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
    const int r = blockIdx.x * 8 + wave;
    __shared__ uint4 xs[192];
    for (int i = tid; i < 192; i += 256) xs[i] = *reinterpret_cast<const uint4*>(h2 + (size_t)pid * 1536 + i * 8);
    __syncthreads();
    const size_t rb = gq::gguf_row_bytes(FMT, 1536);
    const size_t e_bytes = (size_t)1536 * rb;
    const uint8_t* rd = Wd + (size_t)e * e_bytes + (size_t)r * rb;
    float acc = 0.f;
#pragma unroll
    for (int s = 0; s < 6; ++s) {
        float wd[8];
        gq::decode_8_f32<FMT>(rd, s, lane, wd);
        const uint4 xv = xs[s * 32 + lane];
        float x0, x1, x2, x3, x4, x5, x6, x7;
        h2_unpack(xv.x, x0, x1); h2_unpack(xv.y, x2, x3);
        h2_unpack(xv.z, x4, x5); h2_unpack(xv.w, x6, x7);
        acc += wd[0]*x0 + wd[1]*x1 + wd[2]*x2 + wd[3]*x3 + wd[4]*x4 + wd[5]*x5 + wd[6]*x6 + wd[7]*x7;
    }
#pragma unroll
    for (int o = 16; o >= 1; o >>= 1) acc += __shfl_xor(acc, o);
    if (lane == 0) parts[(size_t)pid * 1536 + r] = acc * wts[pid];
}

__global__ void k_mtp_reduce_parts(const float* __restrict__ parts, __half* __restrict__ zout, int M, int topk) {
    const int m = blockIdx.x;
    if (m >= M) return;
    for (int d = threadIdx.x; d < 1536; d += blockDim.x) {
        float s = 0.f;
        for (int k = 0; k < topk; ++k) s += parts[((size_t)m * topk + k) * 1536 + d];
        zout[(size_t)m * 1536 + d] = __float2half(s);
    }
}

__global__ void k_mtp_cat_eh(const float* __restrict__ e, const float* __restrict__ we,
                             const float* __restrict__ h, const float* __restrict__ wh,
                             __half* __restrict__ out, float eps) {
    __shared__ float sh[32];
    const int m = blockIdx.x;
    const float* er = e + (size_t)m * HID;
    const float* hr = h + (size_t)m * HID;
    float se = 0.f, sh2 = 0.f;
    for (int i = threadIdx.x; i < HID; i += blockDim.x) { se += er[i] * er[i]; sh2 += hr[i] * hr[i]; }
    const float ie = rsqrtf(block_sum(se, sh) / HID + eps);
    const float ih = rsqrtf(block_sum(sh2, sh) / HID + eps);
    __half* dst = out + (size_t)m * (2 * HID);
    for (int i = threadIdx.x; i < HID; i += blockDim.x) {
        dst[i] = __float2half(er[i] * ie * we[i]);
        dst[HID + i] = __float2half(hr[i] * ih * wh[i]);
    }
}

__global__ void k_mtp_add_rms(const float* __restrict__ a, const float* __restrict__ b,
                              const float* __restrict__ w, float* __restrict__ dst, float eps) {
    __shared__ float sh[32];
    const int m = blockIdx.x;
    const float* ar = a + (size_t)m * HID;
    const float* br = b ? (b + (size_t)m * HID) : nullptr;
    float ss = 0.f;
    for (int i = threadIdx.x; i < HID; i += blockDim.x) {
        const float v = ar[i] + (br ? br[i] : 0.f);
        ss += v * v;
    }
    const float inv = rsqrtf(block_sum(ss, sh) / HID + eps);
    float* dr = dst + (size_t)m * HID;
    for (int i = threadIdx.x; i < HID; i += blockDim.x) {
        const float v = ar[i] + (br ? br[i] : 0.f);
        dr[i] += v * inv * w[i];
    }
}

__global__ void k_mtp_f2h_rows(const float* __restrict__ in, __half* __restrict__ out, size_t n) {
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
        out[i] = __float2half(in[i]);
}

__global__ void k_mtp_h2f_rows(const __half* __restrict__ in, float* __restrict__ out, size_t n) {
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
        out[i] = __half2float(in[i]);
}

}  // namespace mtpk

// Built-in blk.42 MTP fallback drafter for Hy4.1-Flash GGUF models without external DFly2.1.
struct MtpDraft {
    Runner& r;
    const Cfg& c;
    hipStream_t st;
    bool ok = false;
    bool q8_mode = false;
    bool mapped_experts = false;
    uint8_t* d_buf = nullptr;
    uint8_t* h_exp_mapped = nullptr;  // pinned zero-copy host buffer when experts stay on host
    uint8_t* d_exp_ptr = nullptr;     // device pointer alias for h_exp_mapped (or d_buf)
    std::unordered_map<std::string, TInfo> T;
    std::unordered_map<std::string, bool> in_exp_buf;
    __half* kcache = nullptr;
    int kv_slots = 0;

    // Scratch buffers (M <= 1 for decode draft step)
    float *d_emb = nullptr, *d_hprev = nullptr, *d_state = nullptr, *d_f1 = nullptr, *d_f2 = nullptr, *d_f3 = nullptr, *d_f4 = nullptr;
    float *d_scores = nullptr, *d_wts = nullptr, *d_parts = nullptr, *d_shg = nullptr, *d_shu = nullptr, *d_sho = nullptr;
    __half *d_eh = nullptr, *d_hn = nullptr, *d_qr = nullptr, *d_qa = nullptr, *d_ctx = nullptr, *d_oh = nullptr;
    __half *d_zh = nullptr, *d_h2 = nullptr, *d_zout = nullptr, *d_shact = nullptr, *d_st_h = nullptr;
    int32_t *d_tok = nullptr, *d_ids = nullptr;
    int32_t* h_arg = nullptr;

    explicit MtpDraft(Runner& rr) : r(rr), c(rr.c), st(rr.st) {}

    ~MtpDraft() {
        if (d_buf) { (void)hipFree(d_buf); d_buf = nullptr; }
        if (h_exp_mapped) { (void)hipHostFree(h_exp_mapped); h_exp_mapped = nullptr; }
        if (kcache) { (void)hipFree(kcache); kcache = nullptr; }
        if (h_arg) { (void)hipHostFree(h_arg); h_arg = nullptr; }
    }

    const TInfo& ti(const std::string& n) const {
        auto it = T.find(n);
        if (it == T.end()) {
            fprintf(stderr, "[mtp] missing blk.42 tensor %s\n", n.c_str());
            exit(2);
        }
        return it->second;
    }
    const void* tw(const std::string& n) const {
        const TInfo& t = ti(n);
        const bool is_e = in_exp_buf.count(n) && in_exp_buf.at(n);
        return (is_e ? d_exp_ptr : d_buf) + t.off;
    }
    const float* wf(const std::string& n) const { return (const float*)tw(n); }
    void lin(const std::string& n, const __half* X, float* Y, int M) const {
        const TInfo& t = ti(n);
        linear_h(st, t.fmt, tw(n), (int)t.rows(), (int)t.cols(), X, Y, M);
    }

    bool init(const std::string& shard1_path, std::string& err) {
        if (!r.g.is_gguf || !r.g.has_mtp) {
            err = "model has no built-in blk.42 MTP layer";
            return false;
        }
        GgufDoc doc;
        if (!parse_gguf_file(shard1_path, doc, err, false)) return false;
        const std::string pfx = "blk." + std::to_string(c.n_layers) + ".";
        std::vector<const GgufTensor*> mtp_ts;
        for (const auto& t : doc.tensors) {
            if (t.name.rfind(pfx, 0) == 0) mtp_ts.push_back(&t);
        }
        if (mtp_ts.empty()) {
            err = "Shard 1 has no " + pfx + "* MTP tensors";
            return false;
        }
        size_t fr = 0, tot = 0;
        if (hipMemGetInfo(&fr, &tot) != hipSuccess) (void)hipGetLastError();
        // Decide BF16 vs load-time Q8_0 compression and whether the 3 expert stacks sit in VRAM or host-mapped RAM.
        const char* env_q8 = getenv("HY4_MTP_Q8");
        const bool is_uma = gpu_is_uma();
        if (env_q8) q8_mode = (atoi(env_q8) != 0);
        else q8_mode = !is_uma && (fr < (12ull << 30));

        auto is_exp_stack = [](const std::string& sub) {
            return sub == "ffn_gate_exps.weight" || sub == "ffn_up_exps.weight" || sub == "ffn_down_exps.weight";
        };
        auto want_q8 = [&](const GgufTensor* t, const std::string& sub) -> bool {
            if (!q8_mode) return false;
            if (t->gtype != 30 || t->ndim < 2 || (t->dims[0] % 32) != 0) return false;
            return is_exp_stack(sub) || sub == "nextn.eh_proj.weight" || sub == "attn_q_b.weight" || sub == "attn_gate.weight" || sub == "attn_output.weight";
        };

        uint64_t trunk_bytes = 0, exp_bytes = 0;
        for (const GgufTensor* t : mtp_ts) {
            const std::string sub = t->name.substr(pfx.size());
            const bool q8 = want_q8(t, sub);
            const bool up1d = (t->ndim == 1) && (t->gtype == 1 || t->gtype == 30);
            uint64_t ne = 1;
            for (uint32_t d = 0; d < t->ndim; ++d) ne *= t->dims[d];
            const uint64_t nb = q8 ? ((ne / 32ull) * 34ull) : (up1d ? (ne * 4ull) : t->nbytes);
            if (is_exp_stack(sub)) {
                exp_bytes = ((exp_bytes + 255ull) & ~255ull) + nb;
            } else {
                trunk_bytes = ((trunk_bytes + 255ull) & ~255ull) + nb;
            }
        }
        // Keep KV cache bounded to r.slots_sparse (same as target sparse layers).
        kv_slots = r.slots_sparse;
        const size_t kv_bytes = mla_cache_bytes(kv_slots, r.kv_q8);
        const size_t need_all = (size_t)(trunk_bytes + exp_bytes) + kv_bytes + (256ull << 20);
        const bool env_host_exp = getenv("HY4_MTP_HOST_EXPERTS") && atoi(getenv("HY4_MTP_HOST_EXPERTS")) != 0;
        mapped_experts = env_host_exp || (!is_uma && fr < need_all);
        if (mapped_experts && fr < (size_t)trunk_bytes + kv_bytes + (192ull << 20)) {
            err = "insufficient free VRAM for blk.42 MTP (" + std::to_string(fr / 1048576) + " MiB free)";
            return false;
        }

        const double t0 = now_s();
        const size_t dev_alloc = mapped_experts ? (size_t)trunk_bytes : (size_t)(trunk_bytes + exp_bytes);
        if (hipMalloc((void**)&d_buf, dev_alloc) != hipSuccess) {
            (void)hipGetLastError();
            err = "hipMalloc failed for blk.42 MTP trunk";
            return false;
        }
        if (mapped_experts) {
            if (hipHostMalloc((void**)&h_exp_mapped, (size_t)exp_bytes, hipHostMallocMapped) != hipSuccess) {
                (void)hipGetLastError();
                (void)hipFree(d_buf); d_buf = nullptr;
                err = "hipHostMalloc failed for blk.42 MTP host-mapped experts";
                return false;
            }
            HCK(hipHostGetDevicePointer((void**)&d_exp_ptr, h_exp_mapped, 0));
        } else {
            d_exp_ptr = d_buf;
        }
        if (hipMalloc((void**)&kcache, kv_bytes) != hipSuccess) {
            (void)hipGetLastError();
            err = "hipMalloc failed for blk.42 MTP KV cache";
            return false;
        }
        HCK(hipMemset(kcache, 0, kv_bytes));

        FILE* f = fopen(shard1_path.c_str(), "rb");
        if (!f) { err = "cannot reopen Shard 1 for blk.42 MTP"; return false; }
        uint64_t off_trunk = 0;
        uint64_t off_exp = mapped_experts ? 0 : ((trunk_bytes + 255ull) & ~255ull);
        std::vector<uint8_t> raw, conv;
        for (const GgufTensor* t : mtp_ts) {
            const std::string sub = t->name.substr(pfx.size());
            const bool is_e = is_exp_stack(sub);
            const bool q8 = want_q8(t, sub);
            const bool up1d = (t->ndim == 1) && (t->gtype == 1 || t->gtype == 30);
            uint64_t ne = 1;
            for (uint32_t d = 0; d < t->ndim; ++d) ne *= t->dims[d];
            const uint64_t nb = q8 ? ((ne / 32ull) * 34ull) : (up1d ? (ne * 4ull) : t->nbytes);
            uint64_t& cur_off = is_e ? off_exp : off_trunk;
            cur_off = (cur_off + 255ull) & ~255ull;
            TInfo ti_loc;
            ti_loc.fmt = q8 ? FMT_G_Q8_0 : (up1d ? FMT_F32 : gguf_type_to_hy4_fmt(t->gtype));
            ti_loc.off = cur_off;
            ti_loc.bytes = nb;
            if (t->ndim == 1) ti_loc.shape = {(int64_t)t->dims[0]};
            else if (t->ndim == 2) ti_loc.shape = {(int64_t)t->dims[1], (int64_t)t->dims[0]};
            else ti_loc.shape = {(int64_t)t->dims[2], (int64_t)t->dims[1], (int64_t)t->dims[0]};
            T[sub] = ti_loc;
            in_exp_buf[sub] = is_e;

            raw.resize((size_t)t->nbytes);
#ifdef _WIN32
            _fseeki64(f, (__int64)t->abs_off, SEEK_SET);
#else
            fseeko(f, (off_t)t->abs_off, SEEK_SET);
#endif
            if (t->nbytes > 0 && fread(raw.data(), 1, (size_t)t->nbytes, f) != (size_t)t->nbytes) {
                fclose(f);
                err = "truncated read of blk.42 tensor " + t->name;
                return false;
            }
            const void* src_ptr = raw.data();
            if (q8) {
                conv.resize((size_t)nb);
                mtpk::quantize_bf16_to_q8_0(reinterpret_cast<const uint16_t*>(raw.data()), (size_t)ne, conv.data());
                src_ptr = conv.data();
            } else if (up1d) {
                conv.resize((size_t)nb);
                float* dstf = reinterpret_cast<float*>(conv.data());
                const uint16_t* s16 = reinterpret_cast<const uint16_t*>(raw.data());
                for (size_t k = 0; k < (size_t)ne; ++k) dstf[k] = (t->gtype == 30) ? gcpu::bf16_to_f32(s16[k]) : gcpu::fp16_to_f32(s16[k]);
                src_ptr = conv.data();
            }
            if (is_e && mapped_experts) {
                std::memcpy(h_exp_mapped + cur_off, src_ptr, (size_t)nb);
            } else {
                HCK(hipMemcpy((is_e ? d_exp_ptr : d_buf) + cur_off, src_ptr, (size_t)nb, hipMemcpyHostToDevice));
            }
            cur_off += nb;
        }
        fclose(f);

        // Allocate small M=1 scratch buffers via Runner::dalloc.
        d_emb = r.dalloc<float>(HID);
        d_hprev = r.dalloc<float>(HID);
        d_state = r.dalloc<float>(HID);
        d_f1 = r.dalloc<float>(16384);
        d_f2 = r.dalloc<float>(16384);
        d_f3 = r.dalloc<float>(16384);
        d_f4 = r.dalloc<float>(16384);
        d_scores = r.dalloc<float>(MOE_E);
        d_wts = r.dalloc<float>(MOE_TOPK);
        d_parts = r.dalloc<float>(MOE_TOPK * 1536);
        d_shg = r.dalloc<float>(1536);
        d_shu = r.dalloc<float>(1536);
        d_sho = r.dalloc<float>(HID);
        d_eh = r.dalloc<__half>(2 * HID);
        d_hn = r.dalloc<__half>(HID);
        d_qr = r.dalloc<__half>(1024);
        d_qa = r.dalloc<__half>(32 * 576);
        d_ctx = r.dalloc<__half>(32 * 512);
        d_oh = r.dalloc<__half>(8192);
        d_zh = r.dalloc<__half>(1536);
        d_h2 = r.dalloc<__half>(MOE_TOPK * 1536);
        d_zout = r.dalloc<__half>(1536);
        d_shact = r.dalloc<__half>(1536);
        d_st_h = r.dalloc<__half>(HID);
        d_tok = r.dalloc<int32_t>(4);
        d_ids = r.dalloc<int32_t>(MOE_TOPK);
        HCK(hipHostMalloc((void**)&h_arg, 16, hipHostMallocDefault));
        ok = true;
        fprintf(stderr, "[mtp] loaded built-in blk.42 (%s, experts=%s, trunk=%.1f MiB, exp=%.2f GiB) in %.2f s\n",
                q8_mode ? "Q8_0" : "BF16", mapped_experts ? "host-mapped" : "VRAM",
                trunk_bytes / 1048576.0, exp_bytes / 1073741824.0, now_s() - t0);
        return true;
    }

    void snap_h(const __half* hfin_row) {
        hipLaunchKernelGGL(mtpk::k_mtp_h2f_rows, dim3((HID + 255) / 256), dim3(256), 0, st, hfin_row, d_hprev, (size_t)HID);
    }

    bool can_draft(int a) const {
        return ok && a >= 1 && a + 2 < kv_slots;
    }

    // Run one causal blk.42 forward step at position `pos` for token `tok_id` and hidden state `d_hprev`.
    // Produces logits[0..V-1] in r.logits and updates d_hprev = post-norm state for optional chaining.
    bool step_one(int pos, int32_t tok_id) {
        const TInfo& emb = r.ti("model.embed_tokens.weight");
        const TInfo& lm = r.ti("lm_head.weight");
        HCK(hipMemcpyAsync(d_tok, &tok_id, 4, hipMemcpyHostToDevice, st));
        embed_rows(st, emb.fmt, r.tw("model.embed_tokens.weight"), (int)emb.rows(), (int)emb.cols(), d_tok, d_emb, 1);
        hipLaunchKernelGGL(mtpk::k_mtp_cat_eh, dim3(1), dim3(256), 0, st, d_emb, wf("nextn.enorm.weight"), d_hprev, wf("nextn.hnorm.weight"), d_eh, c.rms_eps);
        lin("nextn.eh_proj.weight", d_eh, d_state, 1);

        // MLA attention (causal over [0..pos] in blk.42's private KV cache)
        hipLaunchKernelGGL(k_rms_rows, dim3(1), dim3(256), 0, st, (const float*)d_state, wf("attn_norm.weight"), (float*)nullptr, d_hn, HID, c.rms_eps);
        lin("attn_q_a.weight", d_hn, d_f1, 1);
        hipLaunchKernelGGL(k_rms_rows, dim3(1), dim3(256), 0, st, (const float*)d_f1, wf("attn_q_a_norm.weight"), (float*)nullptr, d_qr, c.q_lora, c.rms_eps);
        lin("attn_q_b.weight", d_qr, d_f2, 1);
        lin("attn_kv_a_mqa.weight", d_hn, d_f3, 1);
        mla_write_kv(st, d_f3, wf("attn_kv_a_norm.weight"), kcache, kv_slots, 1, pos, 0, (float)c.theta_sparse, c.rms_eps, TreePos{}, r.kv_q8);
        const TInfo& tkb = ti("attn_k_b.weight");
        gq::mla_prep_q_dec_gguf(st, tkb.fmt, tw("attn_k_b.weight"), d_f2, d_qa, 1, 32, pos, (float)c.theta_sparse);
        lin("attn_gate.weight", d_hn, d_f4, 1);
        MlaAttnArgs ma;
        ma.M = 1; ma.NH = 32; ma.p0 = pos; ma.cache_slots = kv_slots; ma.kv_q8 = r.kv_q8; ma.mode = MLA_CAUSAL;
        r.ensure_mla_ws(mla_workspace_bytes(ma));
        mla_attend(st, d_qa, kcache, wf("attn_sinks.weight"), d_ctx, ma, r.mla_ws, r.mla_ws_bytes);
        const TInfo& tvb = ti("attn_v_b.weight");
        gq::mla_vup_dec_gguf(st, tvb.fmt, tw("attn_v_b.weight"), d_ctx, d_f4, d_oh, 1, 32);
        lin("attn_output.weight", d_oh, d_f1, 1);
        hipLaunchKernelGGL(mtpk::k_mtp_add_rms, dim3(1), dim3(256), 0, st, (const float*)d_f1, (const float*)nullptr, wf("post_attention_norm.weight"), d_state, c.rms_eps);

        // Latent MoE (512 experts, top-16) + shared expert
        hipLaunchKernelGGL(k_rms_rows, dim3(1), dim3(256), 0, st, (const float*)d_state, wf("ffn_norm.weight"), d_f4, d_hn, HID, c.rms_eps);
        linear_f32(st, wf("ffn_gate_inp.weight"), MOE_E, HID, d_f4, d_scores, 1);
        hipLaunchKernelGGL(k_router_topk_w32, dim3(1), dim3(32), 0, st, (const float*)d_scores, wf("exp_probs_b.bias"), d_ids, d_wts, MOE_TOPK, c.routed_scale, (const uint4*)nullptr, (uint4*)nullptr);
        lin("ffn_routed_down.weight", d_hn, d_f1, 1);
        hipLaunchKernelGGL(mtpk::k_mtp_f2h_rows, dim3((1536 + 255) / 256), dim3(256), 0, st, (const float*)d_f1, d_zh, 1536);

        const int ef = ti("ffn_gate_exps.weight").fmt;
        const int df = ti("ffn_down_exps.weight").fmt;
        if (ef == FMT_G_Q8_0) {
            hipLaunchKernelGGL((mtpk::k_mtp_moe_gu<FMT_G_Q8_0>), dim3(192, MOE_TOPK), dim3(256), 0, st,
                               (const uint8_t*)tw("ffn_gate_exps.weight"), (const uint8_t*)tw("ffn_up_exps.weight"), d_zh, d_ids, d_h2, MOE_TOPK);
        } else {
            hipLaunchKernelGGL((mtpk::k_mtp_moe_gu<FMT_G_BF16>), dim3(192, MOE_TOPK), dim3(256), 0, st,
                               (const uint8_t*)tw("ffn_gate_exps.weight"), (const uint8_t*)tw("ffn_up_exps.weight"), d_zh, d_ids, d_h2, MOE_TOPK);
        }
        if (df == FMT_G_Q8_0) {
            hipLaunchKernelGGL((mtpk::k_mtp_moe_dn<FMT_G_Q8_0>), dim3(192, MOE_TOPK), dim3(256), 0, st,
                               (const uint8_t*)tw("ffn_down_exps.weight"), d_h2, d_ids, d_wts, d_parts);
        } else {
            hipLaunchKernelGGL((mtpk::k_mtp_moe_dn<FMT_G_BF16>), dim3(192, MOE_TOPK), dim3(256), 0, st,
                               (const uint8_t*)tw("ffn_down_exps.weight"), d_h2, d_ids, d_wts, d_parts);
        }
        hipLaunchKernelGGL(mtpk::k_mtp_reduce_parts, dim3(1), dim3(256), 0, st, (const float*)d_parts, d_zout, 1, MOE_TOPK);
        lin("ffn_routed_up.weight", d_zout, d_f2, 1);

        // Shared expert (no clamp)
        lin("ffn_gate_shexp.weight", d_hn, d_shg, 1);
        lin("ffn_up_shexp.weight", d_hn, d_shu, 1);
        hipLaunchKernelGGL(k_swiglu_h, dim3((1536 + 255) / 256), dim3(256), 0, st, (const float*)d_shg, (const float*)d_shu, d_shact, 1536);
        lin("ffn_down_shexp.weight", d_shact, d_sho, 1);
        hipLaunchKernelGGL(mtpk::k_mtp_add_rms, dim3(1), dim3(256), 0, st, (const float*)d_f2, (const float*)d_sho, wf("post_ffw_norm.weight"), d_state, c.rms_eps);

        // Final shared_head_norm + lm_head
        hipLaunchKernelGGL(k_rms_rows, dim3(1), dim3(256), 0, st, (const float*)d_state, wf("nextn.shared_head_norm.weight"), d_hprev, d_st_h, HID, c.rms_eps);
        linear_h(st, lm.fmt, r.tw("lm_head.weight"), (int)lm.rows(), (int)lm.cols(), d_st_h, r.logits, 1);
        return true;
    }
};

}  // namespace hy4
