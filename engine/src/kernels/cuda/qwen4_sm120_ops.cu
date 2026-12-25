// qwen4_sm120_ops.cu - Blackwell sm_120a adapter for Wave-0 qwen4_sm120.cuh.
// Compiled exclusively for 120a-real / 121a-real on CUDA >= 12.8.
#include "strata/kernels/qwen4_sm120_ops.hpp"
#include "strata/cuda/sm120/qwen4_sm120.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cstdlib>
#include <mutex>

namespace strata::kernels {
namespace {

using namespace strata::cuda::sm120;

struct GgufQ81Block {
    __half2 ds;
    int8_t qs[32];
};

// Tiny unpack kernel converting interleaved GGUF Q8_1 (36 B/32) -> Wave-0 split ActQ81 (int8 q + Q81Meta).
__global__ void unpack_gguf_q81_kernel(const GgufQ81Block* __restrict__ src,
                                       int8_t* __restrict__ dst_q,
                                       Q81Meta* __restrict__ dst_meta,
                                       int n_blocks) {
    const int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= n_blocks) return;
    const GgufQ81Block& in = src[b];
    const float d = __half2float(in.ds.x);
    const float s = __half2float(in.ds.y);
    // Q81Meta stores float scale and int32 sum of q values (`s = d * sum`, so recover exact int32 sum).
    int32_t qsum = 0;
    int8_t* out = dst_q + static_cast<size_t>(b) * 32;
#pragma unroll
    for (int i = 0; i < 32; ++i) {
        const int8_t v = in.qs[i];
        out[i] = v;
        qsum += static_cast<int32_t>(v);
    }
    (void) s;
    dst_meta[b].scale = d;
    dst_meta[b].sum = qsum;
}

struct DevState {
    std::once_flag once;
    bool ok = false;
    models::Device dev{};
    int8_t* q_scratch = nullptr;
    Q81Meta* meta_scratch = nullptr;
    size_t scratch_blocks = 0;
    std::mutex scratch_mu;

    bool init(int device_id) {
        std::call_once(once, [this, device_id]() {
            cudaDeviceProp p{};
            if (cudaGetDeviceProperties(&p, device_id) != cudaSuccess) {
                (void) cudaGetLastError();
                return;
            }
            if (p.major != 12) return;
            if (models::init_device(&dev, device_id) != cudaSuccess) {
                (void) cudaGetLastError();
                return;
            }
            ok = models::has_card(dev);
        });
        return ok;
    }

    bool ensure_scratch(size_t blocks, cudaStream_t stream) {
        if (blocks <= scratch_blocks) return true;
        if (stream != nullptr) {
            cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
            if (cudaStreamIsCapturing(stream, &cap) != cudaSuccess) {
                (void) cudaGetLastError();
                return false;
            }
            if (cap != cudaStreamCaptureStatusNone) return false;
        }
        std::lock_guard<std::mutex> lk(scratch_mu);
        if (blocks <= scratch_blocks) return true;
        const size_t alloc_blocks = blocks < 2048 ? 2048 : blocks;
        if (q_scratch) cudaFree(q_scratch);
        if (meta_scratch) cudaFree(meta_scratch);
        q_scratch = nullptr;
        meta_scratch = nullptr;
        scratch_blocks = 0;
        if (cudaMalloc(&q_scratch, alloc_blocks * 32) != cudaSuccess ||
            cudaMalloc(&meta_scratch, alloc_blocks * sizeof(Q81Meta)) != cudaSuccess) {
            if (q_scratch) cudaFree(q_scratch);
            if (meta_scratch) cudaFree(meta_scratch);
            q_scratch = nullptr;
            meta_scratch = nullptr;
            (void) cudaGetLastError();
            return false;
        }
        scratch_blocks = alloc_blocks;
        return true;
    }
};

DevState& dev_state(int device_id) {
    static DevState states[16];
    return states[(device_id >= 0 && device_id < 16) ? device_id : 0];
}

int cur_device() {
    int d = 0;
    if (cudaGetDevice(&d) != cudaSuccess) {
        (void) cudaGetLastError();
        return -1;
    }
    return d;
}

template <class Act>
cudaError_t dispatch_dense_op(const models::Device& dev, int n_out, int n_in,
                              WeightFormat wf, GroupedGemv<Act> g,
                              cudaStream_t stream, bool pdl) {
    if (n_out == 8192 && n_in == 2048) {
        if constexpr (models::family_of<Act>(WeightFormat::Q4_K) != models::Family::kNone) {
            if (wf == WeightFormat::Q4_K) return qwen4::gdn_in_proj_qkv(dev, wf, g, stream, pdl);
        }
        return qwen4::gdn_in_proj_qkv(dev, wf, g, stream, pdl);
    }
    if (n_out == 4096 && n_in == 2048) return qwen4::gdn_in_proj_z(dev, wf, g, stream, pdl);
    if (n_out == 2048 && n_in == 4096) return qwen4::gdn_out_proj(dev, wf, g, stream, pdl);
    if (n_out == 512 && n_in == 2048) return qwen4::qsa_attn_kv(dev, wf, g, stream, pdl);
    if (n_out == 1024 && n_in == 2048) return qwen4::moe_shared_gate_up(dev, wf, g, stream, pdl);
    if (n_out == 2048 && n_in == 512) return qwen4::moe_shared_down(dev, wf, g, stream, pdl);
    if (n_out == 256 && n_in == 8192) return qwen4::hc_down(dev, wf, g, stream, pdl);
    if (n_out == 8192 && n_in == 256) return qwen4::hc_up(dev, wf, g, stream, pdl);
    if (n_out == 248320 && n_in == 2048) return qwen4::lm_head(dev, wf, g, stream, pdl);
    return cudaErrorInvalidValue;
}

template <class Act>
cudaError_t dispatch_by_id(const models::Device& dev, int op_id, WeightFormat wf,
                           GroupedGemv<Act> g, cudaStream_t stream, bool pdl) {
    switch (op_id) {
        case 0: return qwen4::gdn_in_proj_qkv(dev, wf, g, stream, pdl);
        case 1: return qwen4::gdn_in_proj_z(dev, wf, g, stream, pdl);
        case 2: return qwen4::gdn_out_proj(dev, wf, g, stream, pdl);
        case 3: return qwen4::qsa_attn_q_gated(dev, wf, g, stream, pdl);
        case 4: return qwen4::qsa_attn_kv(dev, wf, g, stream, pdl);
        case 5: return qwen4::qsa_attn_o(dev, wf, g, stream, pdl);
        case 6: return qwen4::moe_shared_gate_up(dev, wf, g, stream, pdl);
        case 7: return qwen4::moe_shared_down(dev, wf, g, stream, pdl);
        case 8: return qwen4::hc_down(dev, wf, g, stream, pdl);
        case 9: return qwen4::hc_up(dev, wf, g, stream, pdl);
        case 10: return qwen4::lm_head(dev, wf, g, stream, pdl);
        default: return cudaErrorInvalidValue;
    }
}

WeightFormat wf_from_quant_type(int t) {
    switch (t) {
        case 8: return WeightFormat::Q8_0;
        case 12: return WeightFormat::Q4_K;
        case 30: return WeightFormat::BF16;
        default: return WeightFormat::F32;
    }
}

bool supported_m(int ncols) { return ncols == 1 || ncols == 4 || ncols == 8; }

bool aligned16(const void* p) { return (reinterpret_cast<uintptr_t>(p) & 15u) == 0; }

bool try_dense_q81_common(WeightFormat wf, const void* weights, const void* x_q8_1, float* y,
                          int n_in, int n_out, int ncols, void* stream) noexcept {
    // Only dispatch to Wave-0 qwen4_sm120.cuh on large Qwen4 dense shapes (n_out >= 2048 && n_in >= 2048)
    // proven faster than live native_mmvq in cold-cache RTX 5090 benchmarks (+11%..+71%; smaller shared-expert
    // and KV shapes keep live native_mmvq which ties or beats on 1024x2048 / 2048x512).
    if (n_out < 2048 || n_in < 2048 || !supported_m(ncols) || !aligned16(weights) || !aligned16(y) || (n_in & 255) != 0)
        return false;
    const int d = cur_device();
    if (d < 0) return false;
    DevState& st = dev_state(d);
    if (!st.init(d)) return false;
    const size_t n_blocks = static_cast<size_t>(ncols) * static_cast<size_t>(n_in / 32);
    auto s = static_cast<cudaStream_t>(stream);
    if (!st.ensure_scratch(n_blocks, s)) return false;
    const int threads = 256;
    const int grid = static_cast<int>((n_blocks + threads - 1) / threads);
    unpack_gguf_q81_kernel<<<grid, threads, 0, s>>>(
        static_cast<const GgufQ81Block*>(x_q8_1), st.q_scratch, st.meta_scratch, static_cast<int>(n_blocks));
    GroupedGemv<ActQ81> g{};
    g.dense = static_cast<const std::uint8_t*>(weights);
    g.x = {st.q_scratch, st.meta_scratch};
    g.y = y;
    g.M = ncols;
    g.N = n_out;
    g.K = n_in;
    g.shared_x = true;
    const cudaError_t e = dispatch_dense_op(st.dev, n_out, n_in, wf, g, s, /*pdl=*/false);
    if (e != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    return true;
}

}  // namespace

bool qwen4_sm120_ops_compiled() noexcept { return true; }

bool qwen4_sm120_ops_enabled() noexcept {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_SM120_QWEN4_OPS");
        return v != nullptr && v[0] != '\0' && v[0] != '0';
    }();
    return on;
}

void qwen4_sm120_prewarm() noexcept {
    if (!qwen4_sm120_ops_enabled()) return;
    const int d = cur_device();
    if (d < 0) return;
    DevState& st = dev_state(d);
    if (!st.init(d)) return;
    (void) st.ensure_scratch(2048, nullptr);
}

bool qwen4_sm120_try_dense_q8_0(const void* weights, const void* x_q8_1, float* y,
                                int n_in, int n_out, int ncols, void* stream) noexcept {
    return try_dense_q81_common(WeightFormat::Q8_0, weights, x_q8_1, y, n_in, n_out, ncols, stream);
}

bool qwen4_sm120_try_dense_q4_k(const void* weights, const void* x_q8_1, float* y,
                                int n_in, int n_out, int ncols, void* stream) noexcept {
    return try_dense_q81_common(WeightFormat::Q4_K, weights, x_q8_1, y, n_in, n_out, ncols, stream);
}

bool qwen4_sm120_try_dense_bf16(const void* weights, const float* x_f32, float* y,
                                int n_in, int n_out, int ncols, void* stream) noexcept {
    if (!supported_m(ncols) || !aligned16(weights) || !aligned16(x_f32) || !aligned16(y) || (n_in & 255) != 0) return false;
    const int d = cur_device();
    if (d < 0) return false;
    DevState& st = dev_state(d);
    if (!st.init(d)) return false;
    GroupedGemv<ActF32> g{};
    g.dense = static_cast<const std::uint8_t*>(weights);
    g.x = {x_f32};
    g.y = y;
    g.M = ncols;
    g.N = n_out;
    g.K = n_in;
    g.shared_x = true;
    const cudaError_t e = dispatch_dense_op(st.dev, n_out, n_in, WeightFormat::BF16, g,
                                            static_cast<cudaStream_t>(stream), /*pdl=*/false);
    if (e != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    return true;
}

bool qwen4_sm120_bench_dense_f32(int op_id, int quant_type, const void* weights,
                                 const float* x_f32, float* y, int M, void* stream, bool pdl) noexcept {
    const int d = cur_device();
    if (d < 0) return false;
    DevState& st = dev_state(d);
    if (!st.init(d)) return false;
    GroupedGemv<ActF32> g{};
    g.dense = static_cast<const std::uint8_t*>(weights);
    g.x = {x_f32};
    g.y = y;
    g.M = M;
    g.shared_x = true;
    const cudaError_t e = dispatch_by_id(st.dev, op_id, wf_from_quant_type(quant_type), g,
                                         static_cast<cudaStream_t>(stream), pdl);
    return e == cudaSuccess;
}

bool qwen4_sm120_bench_dense_q81(int op_id, int quant_type, const void* weights,
                                 const int8_t* x_q, const void* x_meta, float* y,
                                 int M, void* stream, bool pdl) noexcept {
    const int d = cur_device();
    if (d < 0) return false;
    DevState& st = dev_state(d);
    if (!st.init(d)) return false;
    GroupedGemv<ActQ81> g{};
    g.dense = static_cast<const std::uint8_t*>(weights);
    g.x = {x_q, static_cast<const Q81Meta*>(x_meta)};
    g.y = y;
    g.M = M;
    g.shared_x = true;
    const cudaError_t e = dispatch_by_id(st.dev, op_id, wf_from_quant_type(quant_type), g,
                                         static_cast<cudaStream_t>(stream), pdl);
    return e == cudaSuccess;
}

bool qwen4_sm120_quantize_act(const float* x_f32, int8_t* q_out, void* meta_out,
                              int M, int K, void* stream, bool pdl) noexcept {
    return act::launch_quantize(x_f32, q_out, static_cast<Q81Meta*>(meta_out),
                                M, K, static_cast<cudaStream_t>(stream), pdl) == cudaSuccess;
}

}  // namespace strata::kernels
