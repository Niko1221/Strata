// engine/src/nemochonk/nc_mmproj.hpp - Native Pixtral vision encoder (mmproj tensors in a GGUF file) for NemoChonk.
#pragma once

#include "nc_gguf.hpp"
#include "nc_strata.hpp"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <thread>
#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#endif
#include <unordered_map>
#include <vector>

#if defined(NC_MMPROJ_STB_IMPL) && !defined(STB_IMAGE_IMPLEMENTATION)
#define STB_IMAGE_IMPLEMENTATION
#define STBI_NO_FAILURE_STRINGS
#endif
#include "third_party/stb/stb_image.h"

namespace strata::nemochonk {

#ifdef __CUDACC__
__global__ void k_mmproj_softmax_rows(float* __restrict__ scores, int N, float scale) {
    const int row = blockIdx.x;
    float* r = scores + (int64_t)row * N;
    float mx = -1e30f;
    for (int j = threadIdx.x; j < N; j += blockDim.x) {
        float v = r[j] * scale;
        r[j] = v;
        if (v > mx) mx = v;
    }
    __shared__ float s_red[32];
    const int lane = threadIdx.x & 31;
    const int wid  = threadIdx.x >> 5;
    for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, off));
    if (lane == 0) s_red[wid] = mx;
    __syncthreads();
    if (wid == 0) {
        float v = (threadIdx.x < (blockDim.x >> 5)) ? s_red[threadIdx.x] : -1e30f;
        for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
        s_red[0] = v;
    }
    __syncthreads();
    const float row_max = s_red[0];
    __syncthreads();  // all threads must read row_max before s_red is reused for the sum

    float sum_e = 0.0f;
    for (int j = threadIdx.x; j < N; j += blockDim.x) {
        float e = __expf(r[j] - row_max);
        r[j] = e;
        sum_e += e;
    }
    for (int off = 16; off > 0; off >>= 1) sum_e += __shfl_xor_sync(0xFFFFFFFFu, sum_e, off);
    if (lane == 0) s_red[wid] = sum_e;
    __syncthreads();
    if (wid == 0) {
        float v = (threadIdx.x < (blockDim.x >> 5)) ? s_red[threadIdx.x] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
        s_red[0] = v;
    }
    __syncthreads();
    const float inv_sum = 1.0f / fmaxf(s_red[0], 1e-12f);
    for (int j = threadIdx.x; j < N; j += blockDim.x) r[j] *= inv_sum;
}
#endif


// One owner per call. Check cleanup even during unwinding or an early return.
struct MmGpu {
    cublasHandle_t handle = nullptr;
    void* pool = nullptr;
    std::string& err;
    bool& oom;
    // Weight prefetch: a copy stream and, per weight slot, "copied" and "last read by a GEMM" events.
    cudaStream_t copy = nullptr;
    cudaEvent_t ready[2] = {nullptr, nullptr}, used[2] = {nullptr, nullptr};
    bool fail(const char* op, int status, bool memory) {
        err = std::string("mmproj ") + op + " status " + std::to_string(status);
        oom = memory;
        return false;
    }
    bool check(cudaError_t s, const char* op) {
        if (s == cudaSuccess) return true;
        if (s == cudaErrorMemoryAllocation) {
            const auto last = cudaGetLastError();
            if (last != cudaSuccess && last != s) return fail("previous CUDA error", last, false);
        }
        return fail(op, s, s == cudaErrorMemoryAllocation);
    }
    bool blas(cublasStatus_t s, const char* op) {
        return s == CUBLAS_STATUS_SUCCESS || fail(op, s, s == CUBLAS_STATUS_ALLOC_FAILED);
    }
    bool close() noexcept {
        if (copy) cudaStreamSynchronize(copy);
        for (int i = 0; i < 2; ++i) {
            if (ready[i]) cudaEventDestroy(ready[i]);
            if (used[i]) cudaEventDestroy(used[i]);
            ready[i] = used[i] = nullptr;
        }
        if (copy) cudaStreamDestroy(copy);
        copy = nullptr;
        const auto b = handle ? cublasDestroy(handle) : CUBLAS_STATUS_SUCCESS;
        const auto c = pool ? cudaFree(pool) : cudaSuccess;
        handle = nullptr;
        pool = nullptr;
        if (b == CUBLAS_STATUS_SUCCESS && c == cudaSuccess) return true;
        std::fprintf(stderr, "mmproj cleanup failed: cublas=%d cuda=%d\n", int(b), int(c));
        oom = false;
        return false;
    }
    ~MmGpu() { close(); }
};

#ifdef __CUDACC__
// Keep the CPU dot product order. Each thread owns 2x2 outputs.
// Products of binary32 operands are exact in binary64.
__global__ void k_mm_dot(const float* a, const float* w, float* out, int rows, int cols, int depth) {
    __shared__ float A[32][17], W[32][17];
    int i = threadIdx.y, j = threadIdx.x;
    int r = blockIdx.y * 32, c = blockIdx.x * 32;
    double sum[2][2] = {};
    for (int k = 0; k < depth; k += 16) {
        #pragma unroll
        for (int t = i; t < 32; t += 16) {
            A[t][j] = r+t < rows && k+j < depth ? a[(r+t)*depth+k+j] : 0;
            W[t][j] = c+t < cols && k+j < depth ? w[(c+t)*depth+k+j] : 0;
        }
        __syncthreads();
        #pragma unroll
        for (int z = 0; z < 16; ++z) {
            #pragma unroll
            for (int u = 0; u < 2; ++u) {
                #pragma unroll
                for (int v = 0; v < 2; ++v)
                    sum[u][v] = __fma_rn(double(A[i+16*u][z]), double(W[j+16*v][z]), sum[u][v]);
            }
        }
        __syncthreads();
    }
    for (int u=0; u<2; ++u)
        for (int v=0; v<2; ++v)
            if (r+i+16*u < rows && c+j+16*v < cols)
                out[(r+i+16*u)*cols+c+j+16*v] = float(sum[u][v]);
}

// One warp stages 32 consecutive rows, then each lane sums one in order.
__global__ void k_mm_norm(float* x, const float* w, __nv_bfloat16* dst, int n, int h, float eps) {
    __shared__ float buf[4][32][33];
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    int base = blockIdx.x * 128 + warp * 32;
    auto& tile = buf[warp];
    double ss = 0;
    for (int c=0; c<h; c+=32) {
        #pragma unroll
        for (int i=0; i<32; ++i)
            tile[i][lane] = base+i<n ? x[(base+i)*h+c+lane] : 0;
        __syncwarp();
        #pragma unroll
        for (int i=0; i<32; ++i) {
            double a = tile[lane][i];
            ss = __fma_rn(a,a,ss);
        }
        __syncwarp();
    }
    float inv = __fdiv_rn(1.f,__fsqrt_rn(__fadd_rn(float(ss/h),eps)));
    for (int i=0; i<32 && base+i<n; ++i) {
        float s = __shfl_sync(0xffffffffu,inv,i);
        for (int j=lane; j<h; j+=32) {
            int p=(base+i)*h+j;
            float y = (x[p]*s)*w[j];
            if (dst) dst[p]=__float2bfloat16_rn(y);
            else x[p]=y;
        }
    }
}

using MmB = __nv_bfloat16;
__global__ void k_mm_weights(const float* in, MmB* out, int count) {
    int t=blockIdx.x*blockDim.x+threadIdx.x;
    if (t<count) out[t]=__float2bfloat16_rn(in[t]);
}
__global__ void k_mm_heads(const MmB* in, float* out, const float* cs, const float* sn, int n) {
    int t=blockIdx.x*blockDim.x+threadIdx.x;
    if (t>=n*1024) return;
    int row=t/1024, h=t/64%16, j=t%64*2;
    int p=(h*n+row)*128+j, a=row*128+j;
    float x=__bfloat162float(in[2*t]), y=__bfloat162float(in[2*t+1]);
    out[p]   = cs ? __fmul_rn(x,cs[a])-__fmul_rn(y,sn[a]) : x;
    out[p+1] = cs ? __fmul_rn(x,sn[a])+__fmul_rn(y,cs[a]) : y;
}

__global__ void k_mm_flat(const float* in, MmB* out, int n) {
    int t=blockIdx.x*blockDim.x+threadIdx.x;
    if (t<n*2048) out[t]=__float2bfloat16_rn(in[((t/128%16)*n+t/2048)*128+t%128]);
}
__global__ void k_mm_add(float* x, const MmB* y, int count) {
    int t=blockIdx.x*blockDim.x+threadIdx.x;
    if (t<count) x[t]+=__bfloat162float(y[t]);
}
__global__ void k_mm_silu(MmB* gate, const MmB* up, const float* lut, int count) {
    int t=blockIdx.x*blockDim.x+threadIdx.x;
    if (t<count) gate[t]=__float2bfloat16_rn(lut[__bfloat16_as_ushort(gate[t])]*__bfloat162float(up[t]));
}
__global__ void k_mm_cat(const float* x, float* cat, int nw, int count) {
    int t=blockIdx.x*blockDim.x+threadIdx.x;
    if (t>=count) return;
    int m=t/8192, mw=nw/2;
    int row=(2*(m/mw)+t/2%2)*nw+2*(m%mw)+t%2;
    cat[t]=x[row*2048+t/4%2048];
}
#endif

struct NcMmprojConfig {
    std::string projector_type = "pixtral";
    int projection_dim = 3072;
    int image_size = 1540;
    int patch_size = 14;
    int hidden_size = 2048;
    int ffn_size = 6144;
    int block_count = 30;
    int head_count = 16;
    int spatial_merge_size = 2;
    float norm_eps = 1e-5f;
    float rope_freq_base = 10000.0f;
    bool use_silu = true;
    bool use_gelu_tanh = false;
    bool mistral_names = false;
    float image_mean[3] = {0.48145467f, 0.45782751f, 0.40821072f};
    float image_std[3]  = {0.26862955f, 0.26130259f, 0.27577710f};
};

inline bool parse_mmproj_config(const NcGgufDir& gguf, NcMmprojConfig& cfg, std::string& err) {
    auto get_i = [&](const char* k, int def) -> int {
        const auto* v = gguf.get_meta(k);
        return v ? (int)v->as_i64(def) : def;
    };
    auto get_f = [&](const char* k, float def) -> float {
        const auto* v = gguf.get_meta(k);
        return v ? (float)v->as_f64(def) : def;
    };
    const auto* arch = gguf.get_meta("general.architecture");
    if (!arch || arch->str != "clip") {
        err = "mmproj GGUF missing general.architecture='clip'";
        return false;
    }
    if (const auto* pt = gguf.get_meta("clip.projector_type")) {
        if (!pt->str.empty()) cfg.projector_type = pt->str;
    }
    cfg.projection_dim     = get_i("clip.vision.projection_dim", 3072);
    cfg.image_size         = get_i("clip.vision.preproc_image_size", get_i("clip.vision.image_size", 1540));
    cfg.patch_size         = get_i("clip.vision.patch_size", 14);
    cfg.hidden_size        = get_i("clip.vision.embedding_length", 2048);
    cfg.ffn_size           = get_i("clip.vision.feed_forward_length", 6144);
    cfg.block_count        = get_i("clip.vision.block_count", 30);
    cfg.head_count         = get_i("clip.vision.attention.head_count", 16);
    cfg.spatial_merge_size = get_i("clip.vision.spatial_merge_size", 2);
    cfg.norm_eps           = get_f("clip.vision.attention.layer_norm_epsilon", 1e-5f);
    if (gguf.get_meta("clip.rope.freq_base")) {
        cfg.rope_freq_base = get_f("clip.rope.freq_base", 10000.0f);
    } else if (gguf.get_meta("clip.vision.rope.freq_base")) {
        cfg.rope_freq_base = get_f("clip.vision.rope.freq_base", 10000.0f);
    } else {
        cfg.rope_freq_base = get_f("nemochonk.vision_encoder.rope_theta", 10000.0f);
    }
    cfg.use_silu           = get_i("clip.use_silu", 1) != 0;
    cfg.use_gelu_tanh      = get_i("nemochonk.vision_encoder.projector_gelu_tanh_approximate", 0) != 0;

    if (const auto* m = gguf.get_meta("clip.vision.image_mean")) {
        if (m->arr_f64.size() == 3) {
            for (int c = 0; c < 3; ++c) cfg.image_mean[c] = (float)m->arr_f64[(size_t)c];
        }
    }
    if (const auto* s = gguf.get_meta("clip.vision.image_std")) {
        if (s->arr_f64.size() == 3) {
            for (int c = 0; c < 3; ++c) cfg.image_std[c] = (float)s->arr_f64[(size_t)c];
        }
    }
    if (cfg.hidden_size <= 0 || cfg.head_count <= 0 || cfg.hidden_size % cfg.head_count != 0) {
        err = "invalid mmproj hidden_size/head_count";
        return false;
    }
    const bool has_llama_names = gguf.has("v.patch_embd.weight") && gguf.has("mm.patch_merger.weight");
    const bool has_mistral_names = gguf.has("vision_encoder.patch_conv.weight") && gguf.has("patch_merger.merging_layer.weight");
    if (!has_llama_names && !has_mistral_names) {
        err = "mmproj GGUF missing Pixtral vision/merger tensors";
        return false;
    }
    cfg.mistral_names = (!has_llama_names && has_mistral_names);
    return true;
}

class NcMmprojEncoder {
public:
    ~NcMmprojEncoder() { unload(); }

    bool is_loaded() const { return loaded_; }
    bool needs_img_break() const { return loaded_ && img_break_.empty(); }
    void set_img_break_bf16(const uint16_t* bf16, int dim) {
        if (!bf16 || dim <= 0) return;
        img_break_.resize((size_t)dim);
        for (int i = 0; i < dim; ++i) img_break_[(size_t)i] = nc_dq::bf16_to_f32(bf16[i]);
    }
    const NcMmprojConfig& config() const { return cfg_; }

    bool load(const std::string& path, int cuda_dev, std::string& err) {
        unload();
        cuda_dev_ = cuda_dev;
        if (NcStrataFile::is_strata_path(path)) {
            if (!strata_.open(path, err)) return false;
            int s5_v = 0;
            if (!strata_.verify_section5_cpu(err, &s5_v)) { strata_.close(); return false; }
            std::fprintf(stderr, "[mmproj] .strata Vision Section 5 self-check PASS (%d codecs, arch=%s)\n",
                         s5_v, strata_.architecture().c_str());
            is_strata_ = true;
            cfg_ = NcMmprojConfig{};
            if (const auto* w_out = strata_.find_trunk("vision_language_adapter.w_out.weight")) {
                if (!w_out->shape.empty()) cfg_.projection_dim = (int)w_out->shape[0];
            }
            if (const auto* ln = strata_.find_trunk("vision_encoder.ln_pre.weight")) {
                if (!ln->shape.empty()) cfg_.hidden_size = (int)ln->shape[0];
            }
            if (const auto* w1 = strata_.find_trunk("vision_encoder.transformer.layers.0.feed_forward.w1.weight")) {
                if (!w1->shape.empty()) cfg_.ffn_size = (int)w1->shape[0];
            }
            int nb = 0;
            while (strata_.has_trunk("vision_encoder.transformer.layers." + std::to_string(nb) + ".attention_norm.weight")) ++nb;
            if (nb > 0) cfg_.block_count = nb;

            if (!strata_.read_trunk_as_f32("vision_encoder.patch_conv.weight", patch_embd_, 0, err)) return false;
            if (!strata_.read_trunk_as_f32("vision_encoder.ln_pre.weight", pre_ln_, (size_t)cfg_.hidden_size, err)) return false;
            if (!strata_.read_trunk_as_f32("pre_mm_projector_norm.weight", mm_input_norm_, (size_t)cfg_.hidden_size, err)) return false;
            if (!strata_.read_trunk_as_f32("patch_merger.merging_layer.weight", mm_patch_merger_, 0, err)) return false;
            ln1_.resize((size_t)cfg_.block_count);
            ln2_.resize((size_t)cfg_.block_count);
            for (int i = 0; i < cfg_.block_count; ++i) {
                std::string p = "vision_encoder.transformer.layers." + std::to_string(i);
                if (!strata_.read_trunk_as_f32(p + ".attention_norm.weight", ln1_[(size_t)i], (size_t)cfg_.hidden_size, err)) return false;
                if (!strata_.read_trunk_as_f32(p + ".ffn_norm.weight", ln2_[(size_t)i], (size_t)cfg_.hidden_size, err)) return false;
            }
            loaded_ = true;
            return true;
        }
        if (!gguf_.open(path, err)) return false;
        if (!parse_mmproj_config(gguf_, cfg_, err)) { gguf_.close(); return false; }

        // Preload small F32 vectors (norms, patch_embd, img_break); stream quantized block weights on demand
        const bool mn = cfg_.mistral_names;
        if (!gguf_.read_tensor_f32(mn ? "vision_encoder.patch_conv.weight" : "v.patch_embd.weight", patch_embd_, err)) return false;
        if (!gguf_.read_tensor_f32(mn ? "vision_encoder.ln_pre.weight" : "v.pre_ln.weight", pre_ln_, err)) return false;
        if (!gguf_.read_tensor_f32(mn ? "pre_mm_projector_norm.weight" : "mm.input_norm.weight", mm_input_norm_, err)) return false;
        if (!gguf_.read_tensor_f32(mn ? "patch_merger.merging_layer.weight" : "mm.patch_merger.weight", mm_patch_merger_, err)) return false;
        if (gguf_.has("v.token_embd.img_break")) {
            if (!gguf_.read_tensor_f32("v.token_embd.img_break", img_break_, err)) return false;
        }
        ln1_.resize((size_t)cfg_.block_count);
        ln2_.resize((size_t)cfg_.block_count);
        for (int i = 0; i < cfg_.block_count; ++i) {
            if (mn) {
                std::string p = "vision_encoder.transformer.layers." + std::to_string(i);
                if (!gguf_.read_tensor_f32(p + ".attention_norm.weight", ln1_[(size_t)i], err)) return false;
                if (!gguf_.read_tensor_f32(p + ".ffn_norm.weight", ln2_[(size_t)i], err)) return false;
            } else {
                std::string p = "v.blk." + std::to_string(i);
                if (!gguf_.read_tensor_f32(p + ".ln1.weight", ln1_[(size_t)i], err)) return false;
                if (!gguf_.read_tensor_f32(p + ".ln2.weight", ln2_[(size_t)i], err)) return false;
            }
        }
        loaded_ = true;
        return true;
    }

    // Keep the projector's linear weights in host RAM, already converted to BF16, after the first image (default
    // on). Without it every image reads ~210 tensors from the file, converts them to F32 on one CPU core and uploads
    // twice their BF16 size: ~2.7 s per image on PCIe 3.0, most of it CPU. Costs the projector's BF16 size in
    // pinned RAM (3.4 GB for NemoChonk-Nano); VRAM use is unchanged.
    void set_keep_weights(bool on) { keep_weights_ = on; if (!on) free_weight_cache(); }
    // --vision-cpu 0|1: run the Pixtral tower on the host CPU (fp32, no CUDA, no VRAM).
    void set_vision_cpu(bool on) { vision_cpu_ = on; }
    // Whether the last encode had to shrink the picture because GPU memory was short (its tokens then depend on
    // that moment's free VRAM, so a persistent cache must not keep them).
    bool last_encode_shrunk() const { return last_shrunk_; }

    void unload() {
        free_weight_cache();
        lin_order_.clear();
        loaded_ = false;
        is_strata_ = false;
        gguf_.close();
        strata_.close();
        patch_embd_.clear();
        pre_ln_.clear();
        mm_input_norm_.clear();
        mm_patch_merger_.clear();
        img_break_.clear();
        ln1_.clear();
        ln2_.clear();
    }

    bool encode_image_file(const std::string& path, std::vector<uint16_t>& out_bf16,
                           int& out_tokens, std::string& err) const {
        int w = 0, h = 0, ch = 0;
        uint8_t* rgb = stbi_load(path.c_str(), &w, &h, &ch, 3);
        if (!rgb) {
            err = "failed to decode image file: " + path;
            return false;
        }
        bool ok = encode_rgb(rgb, w, h, out_bf16, out_tokens, err);
        stbi_image_free(rgb);
        return ok;
    }

    bool encode_image_url(const std::string& url, std::vector<uint16_t>& out_bf16,
                          int& out_tokens, std::string& err) const {
        if (url.rfind("data:image/", 0) == 0) {
            size_t comma = url.find(',');
            if (comma == std::string::npos) { err = "invalid data URI image"; return false; }
            std::vector<uint8_t> raw = decode_base64(url.data() + comma + 1, url.size() - comma - 1);
            if (raw.empty()) { err = "empty image"; return false; }
            int w = 0, h = 0, ch = 0;
            uint8_t* rgb = stbi_load_from_memory(raw.data(), (int)raw.size(), &w, &h, &ch, 3);
            if (!rgb) { err = "failed to decode base64 image"; return false; }
            bool ok = encode_rgb(rgb, w, h, out_bf16, out_tokens, err);
            stbi_image_free(rgb);
            return ok;
        }
        err = "image_url over HTTP must use a data:image/...;base64,... URI";
        return false;
    }

    // 18/12/2026: a large phone photo at full size (longest edge image_size) may need more temporary GPU memory
    // than is free next to the language model; then the photo is encoded again at a smaller size instead of failing.
    bool encode_rgb(const uint8_t* rgb, int src_w, int src_h,
                    std::vector<uint16_t>& out_bf16, int& out_tokens, std::string& err) const {
        if (vision_cpu_) {
            last_shrunk_ = false;
            return encode_rgb_capped_cpu(rgb, src_w, src_h, cfg_.image_size, out_bf16, out_tokens, err);
        }
        const int unit = std::max(1, cfg_.patch_size * cfg_.spatial_merge_size);
        int cap = cfg_.image_size;
        last_shrunk_ = false;
        for (int attempt = 0; attempt < 4; ++attempt) {
            bool oom = false;
            if (encode_rgb_capped(rgb, src_w, src_h, cap, out_bf16, out_tokens, err, oom)) {
                last_shrunk_ = attempt > 0;
                if (attempt > 0)
                    std::fprintf(stderr, "[nc-mmproj] image encoded at longest edge %d (GPU memory short at full size)\n", cap);
                return true;
            }
            if (!oom) return false;
            const int next = std::max(unit, (cap * 4 / 5) / unit * unit);
            if (next >= cap || std::max(src_w, src_h) <= next) break;
            cap = next;
        }
        err = "not enough free GPU memory to encode the image";
        return false;
    }

    bool encode_rgb_capped(const uint8_t* rgb, int src_w, int src_h, int cap,
                           std::vector<uint16_t>& out_bf16, int& out_tokens, std::string& err, bool& oom) const {
        oom = false;
        if (!loaded_) { err = "mmproj encoder not loaded"; return false; }
        if (!rgb || src_w <= 0 || src_h <= 0) { err = "invalid RGB image"; return false; }

        if (cfg_.patch_size<=0 || cfg_.spatial_merge_size<=0) { err="invalid patch geometry"; return false; }
        const int unit = cfg_.patch_size * cfg_.spatial_merge_size;
        // Matches llama.cpp mtmd (Pixtral, image_resize_algo=bicubic_opencv): cap longest edge at image_size,
        // round to nearest, align UP to patch*merge, OpenCV bicubic (a=-0.75, half-pixel centres), no clipping.
        const double ratio = std::max(1.0, (double)std::max(src_w, src_h) / (double)std::max(1, cap));
        auto align_up = [&](int n) {
            int v = std::max(1, (int)std::nearbyint((double)n / ratio));
            return (v + unit - 1) / unit * unit;
        };
        const int dst_w = align_up(src_w), dst_h = align_up(src_h);
        struct Tap { int p[4]; float w[4]; };
        auto taps = [](int n, int m) {
            std::vector<Tap> t((size_t)m);
            constexpr float A = -0.75f;
            for (int i = 0; i < m; ++i) {
                const double z = (i + 0.5) * ((double)n / m) - 0.5;
                const int b0 = (int)std::floor(z);
                const float x = (float)(z - b0), y = 1.0f - x;
                for (int j = 0; j < 4; ++j) t[(size_t)i].p[j] = std::clamp(b0 + j - 1, 0, n - 1);
                float* w = t[(size_t)i].w;
                w[0] = A * x * y * y;
                w[1] = ((A + 2) * x - (A + 3)) * x * x + 1;
                w[2] = ((A + 2) * y - (A + 3)) * y * y + 1;
                w[3] = 1 - w[0] - w[1] - w[2];
            }
            return t;
        };
        const auto TX = taps(src_w, dst_w), TY = taps(src_h, dst_h);

        std::vector<float> img((size_t)3 * dst_h * dst_w);
        for (int y = 0; y < dst_h; ++y) {
            const Tap& ty = TY[(size_t)y];
            for (int x = 0; x < dst_w; ++x) {
                const Tap& tx = TX[(size_t)x];
                for (int c = 0; c < 3; ++c) {
                    float v = 0.0f;
                    for (int j = 0; j < 4; ++j)
                        for (int i = 0; i < 4; ++i)
                            v += (float)rgb[((size_t)ty.p[j] * src_w + tx.p[i]) * 3 + c] * (tx.w[i] * ty.w[j]);
                    img[(size_t)c * dst_h * dst_w + (size_t)y * dst_w + x] =
                        (v / 255.0f - cfg_.image_mean[c]) / cfg_.image_std[c];
                }
            }
        }

        const int ps = cfg_.patch_size;
        const int nh = dst_h / ps;
        const int nw = dst_w / ps;
        const int N = nh * nw;
        const int H = cfg_.hidden_size;
        const int F = cfg_.ffn_size;
        const int n_heads = cfg_.head_count;
        const int hd = H / n_heads;

        const int P = cfg_.projection_dim;
        const int patch_elems = 3 * ps * ps;
        const int sm = cfg_.spatial_merge_size;
        if (P<=0 || F<=0 || patch_embd_.size()!=size_t(H)*patch_elems ||
            mm_patch_merger_.size()!=size_t(H)*H*sm*sm || pre_ln_.size()!=size_t(H) ||
            mm_input_norm_.size()!=size_t(H)) {
            err="mmproj invalid dimensions"; return false;
        }
        for (int i=0; i<cfg_.block_count; ++i)
            if (ln1_[i].size()!=size_t(H) || ln2_[i].size()!=size_t(H)) {
                err="mmproj invalid norm"; return false;
            }
        MmGpu gpu{nullptr,nullptr,err,oom};
        int cc_major=0;
        if (!gpu.check(cudaSetDevice(cuda_dev_), "device") ||
            !gpu.check(cudaDeviceGetAttribute(&cc_major,cudaDevAttrComputeCapabilityMajor,cuda_dev_), "compute capability"))
            return false;
        const bool use_bf16_tc = cc_major>=8;
#ifdef __CUDACC__
        const bool fast = use_bf16_tc && H==2048 && F==6144 && P==3072 &&
                          n_heads==16 && sm==2 && ps==14 && N<=12100;
#else
        const bool fast = false;
#endif
        const size_t elem_sz=use_bf16_tc ? 2 : 4;
        const size_t nhid=size_t(N)*H, nf=size_t(N)*F;
        const size_t max_w_elems=std::max({size_t(H)*H,size_t(H)*F,size_t(P)*H,size_t(P)*P});
        const size_t max_act_elems=std::max({nhid,nf,size_t(N/sm/sm)*P});
        const int q_tile=int(std::min<size_t>(N,(64ull<<20)/(4ull*N)));
        if (!q_tile) return gpu.fail("score tile",N,true);
        // Two passes over the same layout. Align every allocation for cuBLAS.
        size_t used=0;
        void *d_w, *d_a, *d_b;
        // With the weights cached in RAM, two more weight buffers let the next layer's weights be copied while the
        // current layer computes. Only when they fit the arena budget and GPU memory: never at a picture's expense.
        bool overlap = use_bf16_tc && keep_weights_ && !wcache_.empty() && !lin_order_.empty();
        void *d_wa = nullptr, *d_wb = nullptr;
        float *d_qh,*d_kh,*d_vh,*d_oh,*d_scores,*dx,*cs,*sn,*norm,*lut;
        auto layout = [&]() {
            used=0;
            auto take = [&](size_t bytes) -> void* {
                size_t start=used;
                used+=(bytes+255)&~size_t(255);
                return gpu.pool ? static_cast<char*>(gpu.pool)+start : nullptr;
            };
            d_w=take(std::max(max_w_elems*elem_sz,fast ? std::max(mm_patch_merger_.size()*4,max_w_elems*6) : size_t(0)));
            d_a=take(max_act_elems*elem_sz);
            d_b=take(max_act_elems*elem_sz);
            d_qh=(float*)take(nhid*4);
            d_kh=(float*)take(nhid*4);
            d_vh=(float*)take(nhid*4);
            d_oh=(float*)take(nhid*4);
            d_scores=(float*)take(size_t(N)*q_tile*4);
            if (fast) {
                dx=(float*)take(nhid*4);
                cs=(float*)take(size_t(N)*hd*4);
                sn=(float*)take(size_t(N)*hd*4);
                norm=(float*)take(H*4);
                lut=(float*)take(65536*4);
            }
            if (overlap) {
                d_wa=take(max_w_elems*2);
                d_wb=take(max_w_elems*2);
            }
        };
        layout();
        if (overlap && used>960000000) { overlap=false; layout(); }
        if (used>960000000) return gpu.fail("arena budget",int(used>>20),true);
        if (!gpu.blas(cublasCreate(&gpu.handle),"create")) return false;
        if (overlap && cudaMalloc(&gpu.pool,used)!=cudaSuccess) {
            cudaGetLastError();
            gpu.pool=nullptr;
            overlap=false;
            layout();
        }
        if (!gpu.pool && !gpu.check(cudaMalloc(&gpu.pool,used),"arena")) return false;
        layout();
        if (overlap) {
            if (!gpu.check(cudaStreamCreateWithFlags(&gpu.copy,cudaStreamNonBlocking),"copy stream")) return false;
            for (int i=0; i<2; ++i)
                if (!gpu.check(cudaEventCreateWithFlags(&gpu.ready[i],cudaEventDisableTiming),"event") ||
                    !gpu.check(cudaEventCreateWithFlags(&gpu.used[i],cudaEventDisableTiming),"event")) return false;
        }
        std::vector<std::string> order_now;
        int lin_idx=0, pref_idx=-1;
        // Copy a cached weight into slot `slot` on the copy stream once the GEMM that last read the slot is done.
        auto issue_copy = [&](int slot,const CachedWeight& cw) {
            return gpu.check(cudaStreamWaitEvent(gpu.copy,gpu.used[slot],0),"wait") &&
                   gpu.check(cudaMemcpyAsync(slot ? d_wb : d_wa,cw.bf16,cw.count*2,cudaMemcpyHostToDevice,gpu.copy),"upload") &&
                   gpu.check(cudaEventRecord(gpu.ready[slot],gpu.copy),"event");
        };
        auto cublas=gpu.handle;
        auto put = [&](void* dst,const void* src,size_t bytes) {
            return gpu.check(cudaMemcpy(dst,src,bytes,cudaMemcpyHostToDevice),"upload");
        };
        auto get = [&](void* dst,const void* src,size_t bytes) {
            return gpu.check(cudaMemcpy(dst,src,bytes,cudaMemcpyDeviceToHost),"download");
        };
        std::vector<float> rope_cos((size_t)N * hd), rope_sin((size_t)N * hd);
        build_2d_rope(nh, nw, hd, cfg_.rope_freq_base, rope_cos.data(), rope_sin.data());
        std::vector<float> x;
#ifdef __CUDACC__
        auto launch = [&](const char* op) { return gpu.check(cudaGetLastError(),op); };
        auto A=static_cast<MmB*>(d_a), B=static_cast<MmB*>(d_b);
        auto normalize = [&](const std::vector<float>& w,MmB* result) {
            if (!put(norm,w.data(),H*4)) return false;
            k_mm_norm<<<(N+127)/128,128>>>(dx,norm,result,N,H,cfg_.norm_eps);
            return launch("norm");
        };
        auto dot = [&](const std::vector<float>& w,float* result,int rows,int depth) {
            if (!put(d_w,w.data(),w.size()*4)) return false;
            k_mm_dot<<<dim3(H/32,(rows+31)/32),dim3(16,16)>>>(d_qh,(float*)d_w,result,rows,H,depth);
            return launch("dot");
        };
        if (fast) {
            // Gate is already rounded to BF16. Evaluate host exp only once per bit pattern.
            std::vector<float> table(65536);
            for (unsigned i=0; i<table.size(); ++i) {
                uint32_t bits=i<<16;
                float g;
                std::memcpy(&g,&bits,4);
                table[i]=g/(1.f+std::exp(-g));  // same expression as the CPU path, infinities included
            }
            std::vector<float> packed(size_t(N)*patch_elems);
            for (int t=0; t<N; ++t)
                for (int c=0; c<3; ++c)
                    for (int y=0; y<ps; ++y)
                        std::memcpy(&packed[((t*3+c)*ps+y)*ps],
                            &img[((c*dst_h+t/nw*ps+y)*dst_w+t%nw*ps)],ps*4);
            if (!put(cs,rope_cos.data(),rope_cos.size()*4) ||
                !put(sn,rope_sin.data(),rope_sin.size()*4) ||
                !put(lut,table.data(),table.size()*4) ||
                !put(d_qh,packed.data(),packed.size()*4) ||
                !dot(patch_embd_,dx,N,patch_elems) || !normalize(pre_ln_,nullptr)) return false;
        } else
#endif
        {
            x.resize(nhid);
            for (int py = 0; py < nh; ++py) {
                for (int px = 0; px < nw; ++px) {
                    float* dst = x.data() + (size_t)(py * nw + px) * H;
                    for (int oc = 0; oc < H; ++oc) {
                        const float* w_oc = patch_embd_.data() + (size_t)oc * patch_elems;
                        double acc = 0.0;
                        for (int c = 0; c < 3; ++c) {
                            for (int ky = 0; ky < ps; ++ky) {
                                const float* im_row = img.data() + ((size_t)c * dst_h + py * ps + ky) * dst_w + px * ps;
                                const float* wk_row = w_oc + ((size_t)c * ps + ky) * ps;
                                for (int kx = 0; kx < ps; ++kx) acc += (double)im_row[kx] * wk_row[kx];
                            }
                        }
                        dst[oc] = (float)acc;
                    }
                }
            }
            rmsnorm_inplace(x.data(), pre_ln_.data(), N, H, cfg_.norm_eps);

        }
        std::vector<float> wf;
        std::vector<uint16_t> wb,ab,bb;
        auto read_linear_f32 = [&](const std::string& tname, int out_d, int in_d, std::vector<float>& out_w) -> bool {
            if (!is_strata_ && !cfg_.mistral_names) return gguf_.read_tensor_f32(tname, out_w, err);
            std::string sname = tname;
            if (tname == "mm.1.weight") sname = "vision_language_adapter.w_in.weight";
            else if (tname == "mm.2.weight") sname = "vision_language_adapter.w_out.weight";
            else if (tname.rfind("v.blk.", 0) == 0) {
                size_t dot = tname.find('.', 6);
                std::string idx = tname.substr(6, dot - 6);
                std::string tail = tname.substr(dot + 1);
                std::string pref = "vision_encoder.transformer.layers." + idx + ".";
                if (tail == "attn_q.weight") sname = pref + "attention.wq.weight";
                else if (tail == "attn_k.weight") sname = pref + "attention.wk.weight";
                else if (tail == "attn_v.weight") sname = pref + "attention.wv.weight";
                else if (tail == "attn_out.weight") sname = pref + "attention.wo.weight";
                else if (tail == "ffn_gate.weight") sname = pref + "feed_forward.w1.weight";
                else if (tail == "ffn_down.weight") sname = pref + "feed_forward.w2.weight";
                else if (tail == "ffn_up.weight") sname = pref + "feed_forward.w3.weight";
            }
            if (!is_strata_) return gguf_.read_tensor_f32(sname, out_w, err);
            const auto* t = strata_.find_trunk(sname);
            if (!t) { err = "missing .strata vision tensor: " + sname; return false; }
            if (t->format == "S8_K") {
                const size_t row_b = (size_t)(in_d / 256) * 262u;
                std::vector<uint8_t> raw((size_t)out_d * row_b);
                if (!strata_.read_trunk_raw(sname, raw.data(), raw.size(), err)) return false;
                out_w.resize((size_t)out_d * (size_t)in_d);
                for (int r = 0; r < out_d; ++r) {
                    float* dst = out_w.data() + (size_t)r * (size_t)in_d;
                    strata::quant::sk::dequant_sk_row(raw.data() + (size_t)r * row_b,
                                                      strata::quant::sk::SkCode::S8_K, dst, (size_t)in_d);
                    if (t->fwht128) nc_fwht128_f32_cpu(dst, dst, (size_t)in_d);
                }
                return true;
            }
            return strata_.read_trunk_as_f32(sname, out_w, (size_t)out_d * (size_t)in_d, err);
        };
        auto linear = [&](const std::string& name,int rows,int in_d,int out_d,
                          const void* input,void* output) {
            const size_t want = size_t(in_d)*out_d;
            const bool cacheable = keep_weights_ && use_bf16_tc;
            order_now.push_back(name);
            const int idx = lin_idx++;
            const void* wgemm = d_w;
            int slot = -1;
            auto hit = cacheable ? wcache_.find(name) : wcache_.end();
            if (hit == wcache_.end()) {
                wf.clear();
                if (!read_linear_f32(name,out_d,in_d,wf)) return false;
                if (wf.size()!=want || wf.size()>max_w_elems) {
                    err="mmproj linear dim mismatch for "+name; return false;
                }
                if (cacheable) {
                    // The same bits k_mm_weights and the CPU path produce (round to nearest even).
                    CachedWeight cw;
                    cw.count = wf.size();
                    void* p = nullptr;
                    if (cudaHostAlloc(&p, cw.count * 2, cudaHostAllocPortable) == cudaSuccess) cw.pinned = true;
                    else { cudaGetLastError(); p = std::malloc(cw.count * 2); }
                    if (p) {
                        cw.bf16 = static_cast<uint16_t*>(p);
                        for (size_t i = 0; i < cw.count; ++i) cw.bf16[i] = nc_dq::f32_to_bf16_rn(wf[i]);
                        hit = wcache_.emplace(name, cw).first;
                        wcache_bytes_ += cw.count * 2;
                    }
                }
            }
            if (hit != wcache_.end()) {
                if (hit->second.count != want || want > max_w_elems) {
                    err="mmproj linear dim mismatch for "+name; return false;
                }
                if (overlap) {
                    slot = idx & 1;
                    const bool have = pref_idx == idx && size_t(idx) < lin_order_.size() && lin_order_[size_t(idx)] == name;
                    if (!have && !issue_copy(slot,hit->second)) return false;  // not prefetched: copy now
                    if (!gpu.check(cudaStreamWaitEvent(0,gpu.ready[slot],0),"wait")) return false;
                    wgemm = slot ? d_wb : d_wa;
                } else if (!put(d_w,hit->second.bf16,want*2)) return false;
            } else
#ifdef __CUDACC__
            if (fast) {
                auto out=static_cast<MmB*>(d_w);
                auto stage=reinterpret_cast<float*>(out+max_w_elems);
                if (!put(stage,wf.data(),wf.size()*4)) return false;
                k_mm_weights<<<(wf.size()+255)/256,256>>>(stage,out,wf.size());
                if (!launch("weight conversion")) return false;
            } else
#endif
            {
                const void* weights=wf.data();
                if (use_bf16_tc) {
                    if (wb.size()<wf.size()) wb.resize(wf.size());
                    for (size_t i=0; i<wf.size(); ++i) wb[i]=nc_dq::f32_to_bf16_rn(wf[i]);
                    weights=wb.data();
                }
                if (!put(d_w,weights,wf.size()*elem_sz)) return false;
            }
            float alpha=1, beta=0;
            auto dtype=use_bf16_tc ? CUDA_R_16BF : CUDA_R_32F;
            if (!gpu.blas(cublasGemmEx(cublas,CUBLAS_OP_T,CUBLAS_OP_N,out_d,rows,in_d,&alpha,
                wgemm,dtype,in_d,input,dtype,in_d,&beta,output,dtype,out_d,CUBLAS_COMPUTE_32F,
                use_bf16_tc ? CUBLAS_GEMM_DEFAULT_TENSOR_OP : CUBLAS_GEMM_DEFAULT),name.c_str())) return false;
            if (slot >= 0) {
                if (!gpu.check(cudaEventRecord(gpu.used[slot],0),"event")) return false;
                // Prefetch the weight the previous picture used next, into the other slot.
                if (size_t(idx+1) < lin_order_.size()) {
                    auto nx = wcache_.find(lin_order_[size_t(idx+1)]);
                    if (nx != wcache_.end() && nx->second.count <= max_w_elems) {
                        if (!issue_copy(slot^1,nx->second)) return false;
                        pref_idx = idx+1;
                    }
                }
            }
            return true;
        };
        auto gpu_linear = [&](const std::string& name,const std::vector<float>& in,int rows,int in_d,
                              int out_d,std::vector<float>& out) {
            out.resize(size_t(rows)*out_d);
            if (!use_bf16_tc)
                return put(d_a,in.data(),in.size()*4) && linear(name,rows,in_d,out_d,d_a,d_b)
                    && get(out.data(),d_b,out.size()*4);
            ab.resize(in.size());
            bb.resize(out.size());
            for (size_t i=0; i<ab.size(); ++i) ab[i]=nc_dq::f32_to_bf16_rn(in[i]);
            if (!put(d_a,ab.data(),ab.size()*2) || !linear(name,rows,in_d,out_d,d_a,d_b)
                || !get(bb.data(),d_b,bb.size()*2)) return false;
            for (size_t i=0; i<bb.size(); ++i) {
                uint32_t u=uint32_t(bb[i])<<16;
                std::memcpy(&out[i],&u,4);
            }
            return true;
        };

        std::vector<float> hnorm,q,k,v,attn_out,proj,gate,up,ff_in,ff_out,oh;
        if (!fast) {
            hnorm.resize(nhid);
            attn_out.resize(nhid);
            ff_in.resize(nf);
            oh.resize(nhid);
        }
        bool ok=true;
        for (int bi=0; bi<cfg_.block_count && ok; ++bi) {
            const std::string bp="v.blk."+std::to_string(bi);
#ifdef __CUDACC__
            if (fast) {
                auto heads = [&](const char* suffix,float* dst,bool rotate) {
                    if (!linear(bp+suffix,N,H,H,A,B)) return false;
                    k_mm_heads<<<nhid/512,256>>>(B,dst,rotate ? cs : nullptr,rotate ? sn : nullptr,N);
                    return launch("heads");
                };
                if (!normalize(ln1_[bi],A) || !heads(".attn_q.weight",d_qh,true) ||
                    !heads(".attn_k.weight",d_kh,true) || !heads(".attn_v.weight",d_vh,false)) return false;
            } else
#endif
            {
                std::memcpy(hnorm.data(), x.data(), (size_t)N * H * sizeof(float));
                rmsnorm_inplace(hnorm.data(), ln1_[(size_t)bi].data(), N, H, cfg_.norm_eps);

                ok = gpu_linear(bp + ".attn_q.weight", hnorm, N, H, H, q) &&
                     gpu_linear(bp + ".attn_k.weight", hnorm, N, H, H, k) &&
                     gpu_linear(bp + ".attn_v.weight", hnorm, N, H, H, v);
                if (!ok) break;

                apply_2d_rope(q.data(), N, n_heads, hd, rope_cos.data(), rope_sin.data());
                apply_2d_rope(k.data(), N, n_heads, hd, rope_cos.data(), rope_sin.data());

                // Bidirectional multi-head attention on GPU (per-head cublasGemmEx + CUDA softmax)

                std::vector<float> qh((size_t)N * H), kh((size_t)N * H), vh((size_t)N * H);
                for (int h = 0; h < n_heads; ++h) {
                    for (int i = 0; i < N; ++i) {
                        std::memcpy(&qh[((size_t)h * N + i) * hd], &q[((size_t)i * n_heads + h) * hd], (size_t)hd * sizeof(float));
                        std::memcpy(&kh[((size_t)h * N + i) * hd], &k[((size_t)i * n_heads + h) * hd], (size_t)hd * sizeof(float));
                        std::memcpy(&vh[((size_t)h * N + i) * hd], &v[((size_t)i * n_heads + h) * hd], (size_t)hd * sizeof(float));
                    }
                }
                if (!put(d_qh,qh.data(),nhid*4) || !put(d_kh,kh.data(),nhid*4) ||
                    !put(d_vh,vh.data(),nhid*4)) return false;
            }
            const float inv_sqrt_d = 1.0f / std::sqrt((float)hd);
            float alpha = 1.0f, beta = 0.0f;
            for (int h = 0; h < n_heads && ok; ++h) {
              const size_t hoff = (size_t)h * N * hd;
              for (int q0 = 0; q0 < N; q0 += q_tile) {
                const int QT = std::min(q_tile, N - q0);
                const size_t qoff = hoff + (size_t)q0 * hd;
                if (!gpu.blas(cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                             N, QT, hd, &alpha,
                             d_kh + hoff, CUDA_R_32F, hd,
                             d_qh + qoff, CUDA_R_32F, hd, &beta,
                             d_scores, CUDA_R_32F, N,
                             CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT),"attention")) return false;
#ifdef __CUDACC__
                k_mmproj_softmax_rows<<<QT, 256>>>(d_scores, N, inv_sqrt_d);
                if (!launch("softmax")) return false;
#else
                std::vector<float> h_sc((size_t)N * QT);
                if (!get(h_sc.data(),d_scores,h_sc.size()*4)) return false;
                for (int r = 0; r < QT; ++r) {
                    float* rowp = h_sc.data() + (size_t)r * N;
                    float mx = -1e30f;
                    for (int j = 0; j < N; ++j) { rowp[j] *= inv_sqrt_d; if (rowp[j] > mx) mx = rowp[j]; }
                    float se = 0.0f;
                    for (int j = 0; j < N; ++j) { rowp[j] = std::exp(rowp[j] - mx); se += rowp[j]; }
                    const float isum = 1.0f / std::max(se, 1e-12f);
                    for (int j = 0; j < N; ++j) rowp[j] *= isum;
                }
                if (!put(d_scores,h_sc.data(),h_sc.size()*4)) return false;
#endif
                if (!gpu.blas(cublasGemmEx(cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                             hd, QT, N, &alpha,
                             d_vh + hoff, CUDA_R_32F, hd,
                             d_scores, CUDA_R_32F, N, &beta,
                             d_oh + qoff, CUDA_R_32F, hd,
                             CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT),"attention")) return false;
              }
            }
#ifdef __CUDACC__
            if (fast) {
                k_mm_flat<<<nhid/256,256>>>(d_oh,A,N);
                if (!launch("flatten") || !linear(bp+".attn_out.weight",N,H,H,A,B)) return false;
                k_mm_add<<<nhid/256,256>>>(dx,B,nhid);
                // Reuse dead Q storage as the normalized input of both FFN branches.
                auto input=reinterpret_cast<MmB*>(d_qh);
                if (!launch("attention residual") || !normalize(ln2_[bi],input) ||
                    !linear(bp+".ffn_gate.weight",N,H,F,input,A) ||
                    !linear(bp+".ffn_up.weight",N,H,F,input,B)) return false;
                k_mm_silu<<<nf/256,256>>>(A,B,lut,nf);
                if (!launch("SiLU") || !linear(bp+".ffn_down.weight",N,F,H,A,B)) return false;
                k_mm_add<<<nhid/256,256>>>(dx,B,nhid);
                if (!launch("FFN residual")) return false;
                continue;
            }
#endif
            if (!get(oh.data(),d_oh,oh.size()*4)) return false;
            for (int h = 0; h < n_heads; ++h) {
                for (int i = 0; i < N; ++i) {
                    std::memcpy(&attn_out[((size_t)i * n_heads + h) * hd], &oh[((size_t)h * N + i) * hd], (size_t)hd * sizeof(float));
                }
            }

            if (!gpu_linear(bp + ".attn_out.weight", attn_out, N, H, H, proj)) { ok = false; break; }
            for (size_t i = 0; i < x.size(); ++i) x[i] += proj[i];

            std::memcpy(hnorm.data(), x.data(), (size_t)N * H * sizeof(float));
            rmsnorm_inplace(hnorm.data(), ln2_[(size_t)bi].data(), N, H, cfg_.norm_eps);

            ok = gpu_linear(bp + ".ffn_gate.weight", hnorm, N, H, F, gate) &&
                 gpu_linear(bp + ".ffn_up.weight", hnorm, N, H, F, up);
            if (!ok) break;
            for (size_t i = 0; i < ff_in.size(); ++i) {
                float g = gate[i];
                ff_in[i] = (g / (1.0f + std::exp(-g))) * up[i];
            }
            if (!gpu_linear(bp + ".ffn_down.weight", ff_in, N, F, H, ff_out)) { ok = false; break; }
            for (size_t i = 0; i < x.size(); ++i) x[i] += ff_out[i];
        }

        if (ok) {

            const int mh = nh / sm;
            const int mw = nw / sm;
            const int M = mh * mw;
            const int merge_in_dim = sm * sm * H;
            std::vector<float> merged((size_t)M * H, 0.0f);
#ifdef __CUDACC__
            if (fast) {
                if (!normalize(mm_input_norm_,nullptr)) return false;
                k_mm_cat<<<nhid/256,256>>>(dx,d_qh,nw,nhid);
                if (!launch("cat") || !dot(mm_patch_merger_,d_oh,M,merge_in_dim) ||
                    !get(merged.data(),d_oh,merged.size()*4)) return false;
            } else
#endif
            {
                rmsnorm_inplace(x.data(), mm_input_norm_.data(), N, H, cfg_.norm_eps);
                for (int my = 0; my < mh; ++my) {
                    for (int mx = 0; mx < mw; ++mx) {
                        float* dst = merged.data() + (size_t)(my * mw + mx) * H;
                        std::vector<float> cat((size_t)merge_in_dim);
                        for (int c = 0; c < H; ++c) {
                            for (int dy = 0; dy < sm; ++dy) {
                                for (int dx = 0; dx < sm; ++dx) {
                                    const float* src = x.data() + (size_t)((my * sm + dy) * nw + (mx * sm + dx)) * H;
                                    cat[(size_t)(c * sm * sm + dy * sm + dx)] = src[c];
                                }
                            }
                        }
                        for (int o = 0; o < H; ++o) {
                            const float* wrow = mm_patch_merger_.data() + (size_t)o * merge_in_dim;
                            double acc = 0.0;
                            for (int k_i = 0; k_i < merge_in_dim; ++k_i) acc += (double)cat[(size_t)k_i] * wrow[k_i];
                            dst[o] = (float)acc;
                        }
                    }
                }

            }
            std::vector<float> p1, p2;
            ok = gpu_linear("mm.1.weight", merged, M, H, cfg_.projection_dim, p1);
            if (ok) {
                if (cfg_.use_gelu_tanh) {
                    constexpr float kSqrt2OverPi = 0.7978845608028654f;
                    for (float& v_i : p1) {
                        v_i = 0.5f * v_i * (1.0f + std::tanh(kSqrt2OverPi * (v_i + 0.044715f * v_i * v_i * v_i)));
                    }
                } else {
                    for (float& v_i : p1) {
                        v_i = 0.5f * v_i * (1.0f + std::erf(v_i * 0.7071067811865475f));
                    }
                }
                ok = gpu_linear("mm.2.weight", p1, M, cfg_.projection_dim, cfg_.projection_dim, p2);
            }
            if (ok) lin_order_ = order_now;
            if (ok) {
                const bool has_brk = !img_break_.empty() && (int)img_break_.size() == cfg_.projection_dim;
                out_tokens = has_brk ? (mh * mw + std::max(0, mh - 1)) : M;
                out_bf16.resize((size_t)out_tokens * cfg_.projection_dim);
                size_t wpos = 0;
                for (int my = 0; my < mh; ++my) {
                    for (int mx = 0; mx < mw; ++mx) {
                        const float* src = p2.data() + (size_t)(my * mw + mx) * cfg_.projection_dim;
                        for (int d = 0; d < cfg_.projection_dim; ++d) {
                            out_bf16[wpos++] = nc_dq::f32_to_bf16_rn(src[d]);
                        }
                    }
                    if (has_brk && my + 1 < mh) {
                        for (int d = 0; d < cfg_.projection_dim; ++d) {
                            out_bf16[wpos++] = nc_dq::f32_to_bf16_rn(img_break_[(size_t)d]);
                        }
                    }
                }
                double sum2 = 0.0; int nans = 0;
                for (float v_i : p2) {
                    if (!std::isfinite(v_i)) nans++;
                    else sum2 += (double)v_i * v_i;
                }
                for (uint16_t w : out_bf16) if ((w & 0x7f80u) == 0x7f80u) {
                    err = "nonfinite image embedding"; ok = false; break;
                }
                std::fprintf(stderr, "[mmproj] %dx%d -> %dx%d patches -> %d vision tokens (rms=%.4f, nans=%d)\n",
                             dst_w, dst_h, nw, nh, out_tokens, std::sqrt(sum2 / std::max<size_t>(1, p2.size())), nans);
            }
        }

        if (!gpu.close()) { err += " mmproj cleanup failed"; return false; }
        return ok;
    }

private:
    static void rmsnorm_inplace(float* x, const float* w, int rows, int dim, float eps) {
        for (int r = 0; r < rows; ++r) {
            float* row = x + (size_t)r * dim;
            double ss = 0.0;
            for (int c = 0; c < dim; ++c) ss += (double)row[c] * row[c];
            float inv = 1.0f / std::sqrt((float)(ss / dim) + eps);
            for (int c = 0; c < dim; ++c) row[c] = row[c] * inv * w[c];
        }
    }

    static void build_2d_rope(int nh, int nw, int hd, float base, float* out_cos, float* out_sin) {
        // Pixtral 2D RoPE as in the model card: row and column positions rotate alternate frequency slots (interleaved).
        // Normal (non-NeoX) adjacent pairs (2*i, 2*i+1) in each half:
        //   first half  [0, hd/2):    pos_h (py), inv_freq_even = base^(-4*i / hd)
        //   second half [hd/2, hd):   pos_w (px), inv_freq_odd  = base^(-(4*i + 2) / hd)
        const int half = hd / 2;
        const int qtr = half / 2;
        std::vector<float> inv_h((size_t)qtr), inv_w((size_t)qtr);
        for (int i = 0; i < qtr; ++i) {
            inv_h[(size_t)i] = 1.0f / std::pow(base, (4.0f * i) / (float)hd);
            inv_w[(size_t)i] = 1.0f / std::pow(base, (4.0f * i + 2.0f) / (float)hd);
        }
        for (int py = 0; py < nh; ++py) {
            for (int px = 0; px < nw; ++px) {
                float* c = out_cos + (size_t)(py * nw + px) * hd;
                float* s = out_sin + (size_t)(py * nw + px) * hd;
                for (int i = 0; i < qtr; ++i) {
                    const float th = py * inv_h[(size_t)i];
                    const float tw = px * inv_w[(size_t)i];
                    const float ch = std::cos(th), sh = std::sin(th);
                    const float cw = std::cos(tw), sw = std::sin(tw);
                    c[2 * i]            = ch; c[2 * i + 1]        = ch;
                    s[2 * i]            = sh; s[2 * i + 1]        = sh;
                    c[half + 2 * i]     = cw; c[half + 2 * i + 1] = cw;
                    s[half + 2 * i]     = sw; s[half + 2 * i + 1] = sw;
                }
            }
        }
    }

    static void apply_2d_rope(float* t, int N, int n_heads, int hd, const float* rcos, const float* rsin) {
        const int half = hd / 2;
        for (int tok = 0; tok < N; ++tok) {
            const float* c = rcos + (size_t)tok * hd;
            const float* s = rsin + (size_t)tok * hd;
            for (int h = 0; h < n_heads; ++h) {
                float* v = t + ((size_t)tok * n_heads + h) * hd;
                for (int i = 0; i < half; ++i) {
                    const float x0 = v[2 * i];
                    const float x1 = v[2 * i + 1];
                    v[2 * i]     = x0 * c[2 * i] - x1 * s[2 * i];
                    v[2 * i + 1] = x0 * s[2 * i] + x1 * c[2 * i];
                }
            }
        }
    }

    static std::vector<uint8_t> decode_base64(const char* s, size_t len) {
        static const std::array<int8_t, 256> T = [] {
            std::array<int8_t, 256> t{};
            t.fill(-1);
            const char* alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
            for (int i = 0; i < 64; ++i) t[(uint8_t)alphabet[i]] = (int8_t)i;
            return t;
        }();
        std::vector<uint8_t> out;
        out.reserve((len * 3) / 4);
        uint32_t val = 0;
        int valb = -8;
        for (size_t i = 0; i < len; ++i) {
            int8_t d = T[(uint8_t)s[i]];
            if (d == -1) continue;
            val = (val << 6) + (uint32_t)d;
            valb += 6;
            if (valb >= 0) {
                out.push_back((uint8_t)((val >> valb) & 0xFF));
                valb -= 8;
            }
        }
        return out;
    }


    // ---------------------------------------------------------------- CPU (host) encoder
    // Same math as the host branch of encode_rgb_capped(), with multithreaded fp32 GEMMs and the
    // transformer weights read layer-by-layer from the GGUF / .strata vision file (no CUDA, no VRAM).
    void vision_cpu_for(int n, const std::function<void(int, int)>& fn) const {
        const int nt = (int)std::max(1u, std::thread::hardware_concurrency());
        if (nt <= 1 || n < 8) { fn(0, n); return; }
        std::vector<std::thread> th;
        const int chunk = (n + nt - 1) / nt;
        for (int t = 0; t < nt; ++t) {
            const int a = t * chunk, b = std::min(n, a + chunk);
            if (a < b) th.emplace_back(fn, a, b);
        }
        for (auto& t : th) t.join();
    }

    bool read_linear_f32_any(const std::string& tname, int out_d, int in_d,
                             std::vector<float>& out_w, std::string& err) const {
        if (!is_strata_ && !cfg_.mistral_names) return gguf_.read_tensor_f32(tname, out_w, err);
        std::string sname = tname;
        if (tname == "mm.1.weight") sname = "vision_language_adapter.w_in.weight";
        else if (tname == "mm.2.weight") sname = "vision_language_adapter.w_out.weight";
        else if (tname.rfind("v.blk.", 0) == 0) {
            size_t dot = tname.find('.', 6);
            std::string idx = tname.substr(6, dot - 6);
            std::string tail = tname.substr(dot + 1);
            std::string pref = "vision_encoder.transformer.layers." + idx + ".";
            if (tail == "attn_q.weight") sname = pref + "attention.wq.weight";
            else if (tail == "attn_k.weight") sname = pref + "attention.wk.weight";
            else if (tail == "attn_v.weight") sname = pref + "attention.wv.weight";
            else if (tail == "attn_out.weight") sname = pref + "attention.wo.weight";
            else if (tail == "ffn_gate.weight") sname = pref + "feed_forward.w1.weight";
            else if (tail == "ffn_down.weight") sname = pref + "feed_forward.w2.weight";
            else if (tail == "ffn_up.weight") sname = pref + "feed_forward.w3.weight";
        }
        if (!is_strata_) return gguf_.read_tensor_f32(sname, out_w, err);
        const auto* t = strata_.find_trunk(sname);
        if (!t) { err = "missing .strata vision tensor: " + sname; return false; }
        if (t->format == "S8_K") {
            const size_t row_b = (size_t)(in_d / 256) * 262u;
            std::vector<uint8_t> raw((size_t)out_d * row_b);
            if (!strata_.read_trunk_raw(sname, raw.data(), raw.size(), err)) return false;
            out_w.resize((size_t)out_d * (size_t)in_d);
            for (int r = 0; r < out_d; ++r) {
                float* dst = out_w.data() + (size_t)r * (size_t)in_d;
                strata::quant::sk::dequant_sk_row(raw.data() + (size_t)r * row_b,
                                                  strata::quant::sk::SkCode::S8_K, dst, (size_t)in_d);
                if (t->fwht128) nc_fwht128_f32_cpu(dst, dst, (size_t)in_d);
            }
            return true;
        }
        return strata_.read_trunk_as_f32(sname, out_w, (size_t)out_d * (size_t)in_d, err);
    }

    // Tile kernels for the host GEMM (acc[r][0..out_d) += in[r][k] * wt[k][0..out_d)), scalar + AVX2.
    static void vision_cpu_tile_scalar(const float* wt, const float* in, float* acc, int nr, int in_d, int out_d) {
        for (int k = 0; k < in_d; ++k) {
            const float* wk = wt + (size_t)k * out_d;
            for (int r = 0; r < nr; ++r) {
                const float a = in[(size_t)r * in_d + k];
                if (a == 0.0f) continue;
                float* ar = acc + (size_t)r * out_d;
                for (int o = 0; o < out_d; ++o) ar[o] += a * wk[o];
            }
        }
    }
#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
    __attribute__((target("avx2,fma")))
    static void vision_cpu_tile_avx2(const float* wt, const float* in, float* acc, int nr, int in_d, int out_d) {
        for (int k = 0; k < in_d; ++k) {
            const float* wk = wt + (size_t)k * out_d;
            for (int r = 0; r < nr; ++r) {
                const float a = in[(size_t)r * in_d + k];
                if (a == 0.0f) continue;
                float* ar = acc + (size_t)r * out_d;
                for (int o = 0; o < out_d; ++o) ar[o] += a * wk[o];
            }
        }
    }
#endif

    // out[rows, out_d] = in[rows, in_d] * w[out_d, in_d]^T on the host CPU (w row-major, read from the GGUF/.strata).
    bool vision_cpu_linear(const std::string& name, int rows, int in_d, int out_d,
                           const std::vector<float>& in, std::vector<float>& out, std::string& err) const {
        std::vector<float> w;
        if (!read_linear_f32_any(name, out_d, in_d, w, err)) return false;
        if ((int)w.size() != in_d * out_d) { err = "mmproj linear dim mismatch for " + name; return false; }
        out.assign((size_t)rows * out_d, 0.0f);
        // Transpose the weights once into [in_d, out_d] (32x32 tiles) so the kernel writes contiguous output rows.
        std::vector<float> wt((size_t)in_d * out_d);
        const int TB = 32;
        const int nt_k = (in_d + TB - 1) / TB, nt_o = (out_d + TB - 1) / TB;
        vision_cpu_for(nt_k * nt_o, [&](int t0, int t1) {
            for (int t = t0; t < t1; ++t) {
                const int k0 = (t / nt_o) * TB, o0 = (t % nt_o) * TB;
                const int ke = std::min(in_d, k0 + TB), oe = std::min(out_d, o0 + TB);
                for (int o = o0; o < oe; ++o) {
                    const float* src = w.data() + (size_t)o * in_d + k0;
                    for (int k = 0; k < ke - k0; ++k) wt[(size_t)(k0 + k) * out_d + o] = src[k];
                }
            }
        });
        const int TR = 32;
        const int n_tiles = (rows + TR - 1) / TR;
#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
        const bool avx2 = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
#endif
        vision_cpu_for(n_tiles, [&](int t0, int t1) {
            std::vector<float> acc((size_t)TR * out_d);
            for (int t = t0; t < t1; ++t) {
                const int r0 = t * TR;
                const int nr = std::min(TR, rows - r0);
                std::fill(acc.begin(), acc.begin() + (size_t)nr * out_d, 0.0f);
#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
                if (avx2) vision_cpu_tile_avx2(wt.data(), in.data() + (size_t)r0 * in_d, acc.data(), nr, in_d, out_d);
                else vision_cpu_tile_scalar(wt.data(), in.data() + (size_t)r0 * in_d, acc.data(), nr, in_d, out_d);
#else
                vision_cpu_tile_scalar(wt.data(), in.data() + (size_t)r0 * in_d, acc.data(), nr, in_d, out_d);
#endif
                for (int r = 0; r < nr; ++r)
                    std::memcpy(out.data() + (size_t)(r0 + r) * out_d, acc.data() + (size_t)r * out_d,
                                sizeof(float) * (size_t)out_d);
            }
        });
        return true;
    }

    bool encode_rgb_capped_cpu(const uint8_t* rgb, int src_w, int src_h, int cap,
                               std::vector<uint16_t>& out_bf16, int& out_tokens, std::string& err) const {
        if (!loaded_) { err = "mmproj encoder not loaded"; return false; }
        if (!rgb || src_w <= 0 || src_h <= 0) { err = "invalid RGB image"; return false; }
        if (cfg_.patch_size <= 0 || cfg_.spatial_merge_size <= 0) { err = "invalid patch geometry"; return false; }
        const int unit = cfg_.patch_size * cfg_.spatial_merge_size;
        const double ratio = std::max(1.0, (double)std::max(src_w, src_h) / (double)std::max(1, cap));
        auto align_up = [&](int n) {
            int v = std::max(1, (int)std::nearbyint((double)n / ratio));
            return (v + unit - 1) / unit * unit;
        };
        const int dst_w = align_up(src_w), dst_h = align_up(src_h);
        struct Tap { int p[4]; float w[4]; };
        auto taps = [](int n, int m) {
            std::vector<Tap> t((size_t)m);
            constexpr float A = -0.75f;
            for (int i = 0; i < m; ++i) {
                const double z = (i + 0.5) * ((double)n / m) - 0.5;
                const int b0 = (int)std::floor(z);
                const float x = (float)(z - b0), y = 1.0f - x;
                for (int j = 0; j < 4; ++j) t[(size_t)i].p[j] = std::clamp(b0 + j - 1, 0, n - 1);
                float* w = t[(size_t)i].w;
                w[0] = A * x * y * y;
                w[1] = ((A + 2) * x - (A + 3)) * x * x + 1;
                w[2] = ((A + 2) * y - (A + 3)) * y * y + 1;
                w[3] = 1 - w[0] - w[1] - w[2];
            }
            return t;
        };
        const auto TX = taps(src_w, dst_w), TY = taps(src_h, dst_h);
        std::vector<float> img((size_t)3 * dst_h * dst_w);
        for (int y = 0; y < dst_h; ++y) {
            const Tap& ty = TY[(size_t)y];
            for (int x = 0; x < dst_w; ++x) {
                const Tap& tx = TX[(size_t)x];
                for (int c = 0; c < 3; ++c) {
                    float v = 0.0f;
                    for (int j = 0; j < 4; ++j)
                        for (int i = 0; i < 4; ++i)
                            v += (float)rgb[((size_t)ty.p[j] * src_w + tx.p[i]) * 3 + c] * (tx.w[i] * ty.w[j]);
                    img[(size_t)c * dst_h * dst_w + (size_t)y * dst_w + x] =
                        (v / 255.0f - cfg_.image_mean[c]) / cfg_.image_std[c];
                }
            }
        }
        const int ps = cfg_.patch_size;
        const int nh = dst_h / ps, nw = dst_w / ps;
        const int N = nh * nw;
        const int H = cfg_.hidden_size;
        const int F = cfg_.ffn_size;
        const int n_heads = cfg_.head_count;
        const int hd = H / n_heads;
        const int P = cfg_.projection_dim;
        const int patch_elems = 3 * ps * ps;
        const int sm = cfg_.spatial_merge_size;
        if (P <= 0 || F <= 0 || patch_embd_.size() != size_t(H) * patch_elems ||
            mm_patch_merger_.size() != size_t(H) * H * sm * sm || pre_ln_.size() != size_t(H) ||
            mm_input_norm_.size() != size_t(H)) {
            err = "mmproj invalid dimensions"; return false;
        }
        for (int i = 0; i < cfg_.block_count; ++i)
            if (ln1_[(size_t)i].size() != size_t(H) || ln2_[(size_t)i].size() != size_t(H)) {
                err = "mmproj invalid norm"; return false;
            }
        std::vector<float> rope_cos((size_t)N * hd), rope_sin((size_t)N * hd);
        build_2d_rope(nh, nw, hd, cfg_.rope_freq_base, rope_cos.data(), rope_sin.data());
        std::vector<float> x((size_t)N * H, 0.0f);
        vision_cpu_for(N, [&](int t0, int t1) {
            for (int t = t0; t < t1; ++t) {
                const int py = t / nw, px = t % nw;
                float* dst = x.data() + (size_t)t * H;
                for (int oc = 0; oc < H; ++oc) {
                    const float* w_oc = patch_embd_.data() + (size_t)oc * patch_elems;
                    double acc = 0.0;
                    for (int c = 0; c < 3; ++c) {
                        for (int ky = 0; ky < ps; ++ky) {
                            const float* im_row = img.data() + ((size_t)c * dst_h + py * ps + ky) * dst_w + px * ps;
                            const float* wk_row = w_oc + ((size_t)c * ps + ky) * ps;
                            for (int kx = 0; kx < ps; ++kx) acc += (double)im_row[kx] * wk_row[kx];
                        }
                    }
                    dst[oc] = (float)acc;
                }
            }
        });
        rmsnorm_inplace(x.data(), pre_ln_.data(), N, H, cfg_.norm_eps);

        std::vector<float> hnorm((size_t)N * H), q, k, v, att, proj, gate, up, ff_in, ff_out;
        bool ok = true;
        for (int bi = 0; bi < cfg_.block_count && ok; ++bi) {
            const std::string bp = "v.blk." + std::to_string(bi);
            std::memcpy(hnorm.data(), x.data(), (size_t)N * H * sizeof(float));
            rmsnorm_inplace(hnorm.data(), ln1_[(size_t)bi].data(), N, H, cfg_.norm_eps);
            ok = vision_cpu_linear(bp + ".attn_q.weight", N, H, H, hnorm, q, err) &&
                 vision_cpu_linear(bp + ".attn_k.weight", N, H, H, hnorm, k, err) &&
                 vision_cpu_linear(bp + ".attn_v.weight", N, H, H, hnorm, v, err);
            if (!ok) break;
            apply_2d_rope(q.data(), N, n_heads, hd, rope_cos.data(), rope_sin.data());
            apply_2d_rope(k.data(), N, n_heads, hd, rope_cos.data(), rope_sin.data());
            att.assign((size_t)N * H, 0.0f);
            const float inv_sqrt_d = 1.0f / std::sqrt((float)hd);
            vision_cpu_for(n_heads, [&](int h0, int h1) {
                std::vector<float> sc((size_t)N);
                for (int h = h0; h < h1; ++h) {
                    for (int i = 0; i < N; ++i) {
                        const float* qr = q.data() + ((size_t)i * n_heads + h) * hd;
                        float mx = -1e30f;
                        for (int j = 0; j < N; ++j) {
                            const float* kr = k.data() + ((size_t)j * n_heads + h) * hd;
                            float sv = 0.0f;
                            for (int d = 0; d < hd; ++d) sv += qr[d] * kr[d];
                            sv *= inv_sqrt_d;
                            sc[(size_t)j] = sv;
                            if (sv > mx) mx = sv;
                        }
                        float se = 0.0f;
                        for (int j = 0; j < N; ++j) { sc[(size_t)j] = std::exp(sc[(size_t)j] - mx); se += sc[(size_t)j]; }
                        const float isum = 1.0f / std::max(se, 1e-12f);
                        float* orow = att.data() + ((size_t)i * n_heads + h) * hd;
                        for (int j = 0; j < N; ++j) {
                            const float pj = sc[(size_t)j] * isum;
                            const float* vr = v.data() + ((size_t)j * n_heads + h) * hd;
                            for (int d = 0; d < hd; ++d) orow[d] += pj * vr[d];
                        }
                    }
                }
            });
            ok = vision_cpu_linear(bp + ".attn_out.weight", N, H, H, att, proj, err);
            if (!ok) break;
            for (size_t i = 0; i < x.size(); ++i) x[i] += proj[i];
            std::memcpy(hnorm.data(), x.data(), (size_t)N * H * sizeof(float));
            rmsnorm_inplace(hnorm.data(), ln2_[(size_t)bi].data(), N, H, cfg_.norm_eps);
            ok = vision_cpu_linear(bp + ".ffn_gate.weight", N, H, F, hnorm, gate, err) &&
                 vision_cpu_linear(bp + ".ffn_up.weight", N, H, F, hnorm, up, err);
            if (!ok) break;
            ff_in.resize((size_t)N * F);
            for (size_t i = 0; i < ff_in.size(); ++i) {
                const float g = gate[i];
                ff_in[i] = (g / (1.0f + std::exp(-g))) * up[i];
            }
            ok = vision_cpu_linear(bp + ".ffn_down.weight", N, F, H, ff_in, ff_out, err);
            if (!ok) break;
            for (size_t i = 0; i < x.size(); ++i) x[i] += ff_out[i];
        }
        if (!ok) return false;

        const int mh = nh / sm, mw = nw / sm;
        const int M = mh * mw;
        const int merge_in_dim = sm * sm * H;
        std::vector<float> merged((size_t)M * H, 0.0f);
        rmsnorm_inplace(x.data(), mm_input_norm_.data(), N, H, cfg_.norm_eps);
        vision_cpu_for(M, [&](int m0, int m1) {
            std::vector<float> cat((size_t)merge_in_dim);
            for (int m = m0; m < m1; ++m) {
                const int my = m / mw, mx = m % mw;
                for (int c = 0; c < H; ++c)
                    for (int dy = 0; dy < sm; ++dy)
                        for (int dx = 0; dx < sm; ++dx)
                            cat[(size_t)(c * sm * sm + dy * sm + dx)] =
                                x[(size_t)((my * sm + dy) * nw + (mx * sm + dx)) * H + c];
                float* dst = merged.data() + (size_t)m * H;
                for (int o = 0; o < H; ++o) {
                    const float* wrow = mm_patch_merger_.data() + (size_t)o * merge_in_dim;
                    double acc = 0.0;
                    for (int k_i = 0; k_i < merge_in_dim; ++k_i) acc += (double)cat[(size_t)k_i] * wrow[k_i];
                    dst[o] = (float)acc;
                }
            }
        });
        std::vector<float> p1, p2;
        if (!vision_cpu_linear("mm.1.weight", M, H, P, merged, p1, err)) return false;
        if (cfg_.use_gelu_tanh) {
            constexpr float kSqrt2OverPi = 0.7978845608028654f;
            for (float& vi : p1)
                vi = 0.5f * vi * (1.0f + std::tanh(kSqrt2OverPi * (vi + 0.044715f * vi * vi * vi)));
        } else {
            for (float& vi : p1)
                vi = 0.5f * vi * (1.0f + std::erf(vi * 0.7071067811865475f));
        }
        if (!vision_cpu_linear("mm.2.weight", M, P, P, p1, p2, err)) return false;

        const bool has_brk = !img_break_.empty() && (int)img_break_.size() == P;
        out_tokens = has_brk ? (mh * mw + std::max(0, mh - 1)) : M;
        out_bf16.resize((size_t)out_tokens * P);
        size_t wpos = 0;
        for (int my = 0; my < mh; ++my) {
            for (int mx = 0; mx < mw; ++mx) {
                const float* src = p2.data() + (size_t)(my * mw + mx) * P;
                for (int d = 0; d < P; ++d) out_bf16[wpos++] = nc_dq::f32_to_bf16_rn(src[d]);
            }
            if (has_brk && my + 1 < mh) {
                for (int d = 0; d < P; ++d) out_bf16[wpos++] = nc_dq::f32_to_bf16_rn(img_break_[(size_t)d]);
            }
        }
        double sum2 = 0.0; int nans = 0;
        for (float vi : p2) {
            if (!std::isfinite(vi)) nans++;
            else sum2 += (double)vi * vi;
        }
        for (uint16_t w : out_bf16) if ((w & 0x7f80u) == 0x7f80u) {
            err = "nonfinite image embedding"; return false;
        }
        std::fprintf(stderr, "[mmproj-cpu] %dx%d -> %dx%d patches -> %d vision tokens (rms=%.4f, nans=%d)\n",
                     dst_w, dst_h, nw, nh, out_tokens, std::sqrt(sum2 / std::max<size_t>(1, p2.size())), nans);
        return true;
    }

    bool loaded_ = false;
    bool is_strata_ = false;
    int cuda_dev_ = 0;
    bool keep_weights_ = true;
    bool vision_cpu_ = false;
    mutable bool last_shrunk_ = false;
    mutable std::vector<std::string> lin_order_;  // the linear layers in the order the last picture ran them
    struct CachedWeight { uint16_t* bf16 = nullptr; size_t count = 0; bool pinned = false; };
    mutable std::unordered_map<std::string, CachedWeight> wcache_;
    mutable size_t wcache_bytes_ = 0;
    void free_weight_cache() const {
        for (auto& kv : wcache_) {
            if (kv.second.pinned) cudaFreeHost(kv.second.bf16);
            else std::free(kv.second.bf16);
        }
        wcache_.clear();
        wcache_bytes_ = 0;
    }
    NcMmprojConfig cfg_;
    NcGgufDir gguf_;
    NcStrataFile strata_;
    std::vector<float> patch_embd_, pre_ln_, mm_input_norm_, mm_patch_merger_, img_break_;
    std::vector<std::vector<float>> ln1_, ln2_;
};

} // namespace strata::nemochonk
