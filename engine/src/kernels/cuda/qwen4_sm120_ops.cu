// qwen4_sm120_ops.cu - Blackwell sm_120a adapter for Wave-0/Wave-2 qwen4_sm120.cuh with Task 22 v2 tables.
// Compiled exclusively for 120a-real / 121a-real on CUDA >= 12.8.
#include "strata/kernels/qwen4_sm120_ops.hpp"
#include "strata/cuda/sm120/qwen4_sm120.cuh"
#include "strata/cuda/sm120/tables/table_adapters_v2.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cstdlib>
#include <mutex>
#include <string_view>

namespace strata::kernels {
namespace {

using namespace strata::cuda::sm120;

inline TuningResultV2 find_tier_tuning(const Card& card, const TuningQueryV2& q) {
    if (card.tier == Tier::BW_BIG) return find_bw_big_tuning_v2(q);
    if (card.tier == Tier::BW_MID) return find_bw_mid_tuning_v2(q);
    return find_bw_small_tuning_v2(q);
}

inline bool quant_v2_of(WeightFormat wf, QuantV2& out) {
    switch (wf) {
        case WeightFormat::Q8_0: out = QuantV2::Q8_0; return true;
        case WeightFormat::Q4_K: out = QuantV2::Q4_K; return true;
        case WeightFormat::Q4_0: out = QuantV2::Q4_0; return true;
        case WeightFormat::Q6_K: out = QuantV2::Q6_K; return true;
        case WeightFormat::BF16: out = QuantV2::BF16; return true;
        case WeightFormat::F32:  out = QuantV2::F32;  return true;
        default: return false;
    }
}

template <const models::Op& kOp, class Act>
cudaError_t run_op_v2(const models::Device& dev, WeightFormat wf, GroupedGemv<Act> g,
                      cudaStream_t stream, bool pdl) {
    models::Plan p = models::make_plan<kOp, Act>(dev, wf, g.M, /*experts=*/1, /*sum=*/false, pdl);
    if (p.status != cudaSuccess) return p.status;
    QuantV2 qv = QuantV2::Q8_0;
    if (quant_v2_of(wf, qv)) {
        constexpr std::string_view kVar = std::is_same_v<Act, ActQ81>
            ? std::string_view("act=q81,sum=0,shared_x=1")
            : std::string_view("act=f32,sum=0,shared_x=1");
        if (p.family == models::Family::kQ4) {
            const TuningResultV2 hit = find_tier_tuning(
                dev.card, {"q4_gemv_sm120", qv, g.M, kOp.N, kOp.K, dev.card.sm_count, dev.card.vram_gb, pdl, 1, kVar});
            p.q4_config = config_or_default(
                hit, [&](const KernelTuningV2& r) { return to_q4_v2<q4::Config>(r); }, p.q4_config);
        } else if (p.family == models::Family::kDense) {
            const TuningResultV2 hit = find_tier_tuning(
                dev.card, {"dense_gemv", qv, g.M, kOp.N, kOp.K, dev.card.sm_count, dev.card.vram_gb, pdl, 1, kVar});
            p.dense_config = config_or_default(
                hit, [&](const KernelTuningV2& r) { return to_dense_v2<dense::Config>(r); }, p.dense_config);
        }
    }
    return models::run<kOp, Act, models::kAnyFormat>(dev, wf, g, stream, pdl, &p);
}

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
            // Strict per-architecture separation: sm_120 discrete Blackwell only (exclude sm_121 GB10 UMA).
            if (p.major != 12 || p.minor != 0) return;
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
    if (n_out == 8192 && n_in == 2048) return run_op_v2<qwen4::ops::gdn_in_proj_qkv, Act>(dev, wf, g, stream, pdl);
    if (n_out == 4096 && n_in == 2048) return run_op_v2<qwen4::ops::gdn_in_proj_z, Act>(dev, wf, g, stream, pdl);
    if (n_out == 2048 && n_in == 4096) return run_op_v2<qwen4::ops::gdn_out_proj, Act>(dev, wf, g, stream, pdl);
    if (n_out == 512 && n_in == 2048) return run_op_v2<qwen4::ops::qsa_attn_kv, Act>(dev, wf, g, stream, pdl);
    if (n_out == 1024 && n_in == 2048) return run_op_v2<qwen4::ops::moe_shared_gate_up, Act>(dev, wf, g, stream, pdl);
    if (n_out == 2048 && n_in == 512) return run_op_v2<qwen4::ops::moe_shared_down, Act>(dev, wf, g, stream, pdl);
    if (n_out == 256 && n_in == 8192) return run_op_v2<qwen4::ops::hc_down, Act>(dev, wf, g, stream, pdl);
    if (n_out == 8192 && n_in == 256) return run_op_v2<qwen4::ops::hc_up, Act>(dev, wf, g, stream, pdl);
    if (n_out == 248320 && n_in == 2048) return run_op_v2<qwen4::ops::lm_head, Act>(dev, wf, g, stream, pdl);
    return cudaErrorInvalidValue;
}

template <class Act>
cudaError_t dispatch_by_id(const models::Device& dev, int op_id, WeightFormat wf,
                           GroupedGemv<Act> g, cudaStream_t stream, bool pdl) {
    switch (op_id) {
        case 0: return run_op_v2<qwen4::ops::gdn_in_proj_qkv, Act>(dev, wf, g, stream, pdl);
        case 1: return run_op_v2<qwen4::ops::gdn_in_proj_z, Act>(dev, wf, g, stream, pdl);
        case 2: return run_op_v2<qwen4::ops::gdn_out_proj, Act>(dev, wf, g, stream, pdl);
        case 3: return run_op_v2<qwen4::ops::qsa_attn_q_gated, Act>(dev, wf, g, stream, pdl);
        case 4: return run_op_v2<qwen4::ops::qsa_attn_kv, Act>(dev, wf, g, stream, pdl);
        case 5: return run_op_v2<qwen4::ops::qsa_attn_o, Act>(dev, wf, g, stream, pdl);
        case 6: return run_op_v2<qwen4::ops::moe_shared_gate_up, Act>(dev, wf, g, stream, pdl);
        case 7: return run_op_v2<qwen4::ops::moe_shared_down, Act>(dev, wf, g, stream, pdl);
        case 8: return run_op_v2<qwen4::ops::hc_down, Act>(dev, wf, g, stream, pdl);
        case 9: return run_op_v2<qwen4::ops::hc_up, Act>(dev, wf, g, stream, pdl);
        case 10: return run_op_v2<qwen4::ops::lm_head, Act>(dev, wf, g, stream, pdl);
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
