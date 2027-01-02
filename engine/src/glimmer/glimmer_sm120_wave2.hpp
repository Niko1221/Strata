#pragma once
// engine/src/glimmer/glimmer_sm120_wave2.hpp
// Cleanroom NVIDIA Blackwell (sm_120a ONLY; strictly fenced from sm_121 GB10 and older arches)
// Wave-2 kernel bridge for Muse-Glimmer 1.5:
//   - Task 22: v2 per-tier tuning tables (`table_adapters_v2.hpp`: BW_BIG / BW_MID / BW_SMALL) with O(1) lookup cache
//   - Q4_K / Q8_0 / Q6_K / IQ4_XS / BF16 / exact-IQ (IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S) decode (M=1,4,8)
//   - TMA quantized prefill (Q4_K, IQ2_XXS, IQ2_S, IQ3_XXS, IQ3_S) via INT8 tensor cores
//   - 52-layer PDL glue (RMSNorm + ResidualNorm with distinct post_eps=1e-8f / pre_eps=1e-5f -> planar ActQ81)
//   - Task 18c: Native D=128 16:1 GQA NoPE attention (kv_fp16_q8_sm120.cuh, opt-in head-major FP16 KV)
//   - Task 20: Dual-Blackwell fused AllReduce (`allreduce_sm120.cuh`, 2x sm_120 TP residual sync)

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace strata::glimmer::sm120w2 {

// Feature bitmask (for A/B gating per format & M; locked to verified Blackwell winners by default).
enum FeatureBits : uint32_t {
    kNone            = 0u,
    kDecodeQ4K_M1    = 1u << 0,   // q4_sm120.cuh Q4_K M=1
    kDecodeQ4K_M4    = 1u << 1,   // q4_sm120.cuh Q4_K M=4 (+5.0% w/ dense+PDL on RTX 5090!)
    kDecodeDense_M1  = 1u << 2,   // dense_sm120.cuh Q8_0/Q6_K/IQ4_XS/BF16 M=1
    kDecodeDense_M4  = 1u << 3,   // dense_sm120.cuh Q8_0/Q6_K/IQ4_XS/BF16 M=4
    kDecodeIQ_M1     = 1u << 4,   // iq_single_sm120.cuh raw IQ M=1 (only when R4 repack absent)
    kDecodeIQ_M4     = 1u << 5,   // iq_single_sm120.cuh raw IQ M=4 (only when R4 repack absent)
    kPrefillQ4K      = 1u << 6,   // tma_quant_gemm.cuh Q4_K prefill (M >= 64)
    kPrefillIQ       = 1u << 7,   // tma_quant_gemm.cuh IQ prefill (M >= 64)
    kPdlGlue         = 1u << 8,   // glue_sm120.cuh RMSNorm / ResidualNorm (post_eps=1e-8f) -> planar ActQ81
    kDecodeQ4K_M8    = 1u << 9,   // q4_sm120.cuh Q4_K M=8
    kDecodeDense_M8  = 1u << 10,  // dense_sm120.cuh Q8_0/Q6_K/IQ4_XS/BF16 M=8
    kDecodeIQ_M8     = 1u << 11,  // iq_single_sm120.cuh raw IQ M=8 (only when R4 repack absent)
    kGqa128Fp16      = 1u << 12,  // kv_fp16_q8_sm120.cuh native D=128 16:1 GQA NoPE attention
};

// Default mask locked strictly to live Blackwell A/B winners (zero regressions on any format or M):
//   - M=1: Glimmer fused QKVG + fused SwiGLU->Q8_1 wins (154.1 vs 149.7 tok/s) -> keep baseline.
//   - M=4: q4_sm120 + dense_sm120 + glue_sm120 PDL wins (+3.6% to +5.0%, 100% parity).
//   - M=8: Glimmer tc16 wins cleanly without extra ActQ81 switches -> keep baseline.
//   - Prefill (M>=64): Glimmer cuBLASLt NVFP4/MXFP8 wins -> keep baseline.
//   - kGqa128Fp16: opt-in ONLY (STRATA_GLIMMER_KV_HEADMAJOR=1 disables cond_loop, regressing DFlash-2
//     -22.7%..-32.6% on RTX PRO 6000 Blackwell); Context::init ORs kGqa128Fp16 in dynamically when requested.
inline constexpr uint32_t kDefaultFeatureMask =
    kDecodeQ4K_M4 |
    kDecodeDense_M4 |
    kPdlGlue;

struct Context {
    struct Impl;
    Impl* impl = nullptr;

    Context() = default;
    ~Context();
    Context(const Context&) = delete;
    Context& operator=(const Context&) = delete;
    Context(Context&& o) noexcept : impl(o.impl) { o.impl = nullptr; }
    Context& operator=(Context&& o) noexcept {
        if (this != &o) {
            release();
            impl = o.impl;
            o.impl = nullptr;
        }
        return *this;
    }

    // Returns true iff compiled with SM120a support AND device is strictly sm_120 (major==12 && minor==0).
    bool init(int device, int max_m, int max_k, int max_n, uint32_t feature_mask = kDefaultFeatureMask);
    void release();

    bool available() const noexcept;
    uint32_t mask() const noexcept;
    bool has(uint32_t bit) const noexcept { return available() && ((mask() & bit) != 0u); }

    bool q8_valid() const noexcept;
    void invalidate_q8() noexcept;

    // Task 22 v2 tuning table diagnostics (number of unique shapes resolved via table_adapters_v2.hpp).
    uint64_t v2_table_hits() const noexcept;
    uint64_t v2_table_misses() const noexcept;
    uint64_t dispatch_decode_hits() const noexcept;
    uint64_t dispatch_glue_hits() const noexcept;
    uint64_t dispatch_gqa128_hits() const noexcept;

    // 52-layer PDL glue (produces both FP32 out_f and planar ActQ81 in one launch).
    bool rmsnorm_q8(const float* x, const float* gamma, float* out_f,
                    int M, int K, float eps, cudaStream_t stream, bool pdl);
    bool residual_norm_q8(float* res, const float* branch, const float* post_gamma,
                          const float* pre_gamma, float* out_f,
                          int M, int K, float post_eps, float pre_eps,
                          cudaStream_t stream, bool pdl);
    bool quantize_q8(const float* x, int M, int K, cudaStream_t stream, bool pdl);

    // A/B-gated decode (M = 1, 4, 8): Q4_K, Q8_0, Q6_K, IQ4_XS, BF16, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S.
    bool supports_decode(int qtype, int M, int N, int K, const void* w_ptr) const noexcept;
    bool launch_decode(int qtype, const void* w_ptr, const float* x_f32, float* y_f32,
                       int M, int N, int K, bool reuse_q8, cudaStream_t stream, bool pdl);

    // A/B-gated TMA quantized prefill (M >= 64): Q4_K, IQ2_XXS, IQ2_S, IQ3_XXS, IQ3_S.
    bool supports_prefill(int qtype, int M, int N, int K, const void* w_ptr) const noexcept;
    bool launch_prefill(int qtype, const void* w_ptr, const float* x_f32, float* y_f32,
                        int M, int N, int K, bool reuse_q8, cudaStream_t stream, bool pdl);

    // Native D=128 16:1 GQA NoPE attention (head-major FP16 KV [kv_heads][cap][128]).
    bool launch_gqa128_fp16(const __half* k_hm, const __half* v_hm,
                            int cap, int len, int window, const int* d_slot,
                            int M, int heads, int kv_heads, bool token_major,
                            const float* q, float scale, float* out,
                            cudaStream_t stream, bool pdl);
};

// Task 20 Dual-Blackwell Fused AllReduce (`allreduce_sm120.cuh`) for 2x sm_120 TP.
// Supports arbitrary D <= 6144 directly, and D = 6656 (Muse-Glimmer n_embd) via single-launch
// [2*M, 3328] half-row packing (zero extra kernel launches, bit-identical IEEE p0 + p1 on both GPUs).
struct TpAllReduceChannel {
    struct Impl;
    Impl* impl = nullptr;

    TpAllReduceChannel() = default;
    ~TpAllReduceChannel();
    TpAllReduceChannel(const TpAllReduceChannel&) = delete;
    TpAllReduceChannel& operator=(const TpAllReduceChannel&) = delete;
    TpAllReduceChannel(TpAllReduceChannel&& o) noexcept : impl(o.impl) { o.impl = nullptr; }
    TpAllReduceChannel& operator=(TpAllReduceChannel&& o) noexcept {
        if (this != &o) {
            release();
            impl = o.impl;
            o.impl = nullptr;
        }
        return *this;
    }

    // Returns true iff compiled with SM120a support AND both dev0, dev1 are strictly sm_120.
    bool init(int dev0, int dev1, int max_rows = 64);
    void release();
    bool available() const noexcept;
    const char* transport_name() const noexcept;

    // In-place bit-identical AllReduce: x[M, D] = x_rank0[M, D] + x_rank1[M, D].
    // Caller must launch rank 0 on stream0 and rank 1 on stream1 without host blocking between them.
    bool allreduce_f32(int rank, float* x, int M, int D, cudaStream_t stream, bool pdl = false);

    // Paired single-host-thread launch for both ranks (interleaves chunks for large prefill M so neither rank stalls).
    bool allreduce_f32_pair(float* x0, float* x1, int M, int D, cudaStream_t s0, cudaStream_t s1, bool pdl = false);

    // Check sticky channel error status after both streams complete (returns true iff kOk).
    bool check_ok(int* bad_rank = nullptr, uint32_t* bad_code = nullptr) const noexcept;
    bool reset();
};

#if !defined(STRATA_GLIMMER_HAS_SM120_WAVE2) || !STRATA_GLIMMER_HAS_SM120_WAVE2
inline Context::~Context() {}
inline bool Context::init(int, int, int, int, uint32_t) { return false; }
inline void Context::release() {}
inline bool Context::available() const noexcept { return false; }
inline uint32_t Context::mask() const noexcept { return 0u; }
inline bool Context::q8_valid() const noexcept { return false; }
inline void Context::invalidate_q8() noexcept {}
inline uint64_t Context::v2_table_hits() const noexcept { return 0u; }
inline uint64_t Context::v2_table_misses() const noexcept { return 0u; }
inline bool Context::rmsnorm_q8(const float*, const float*, float*, int, int, float, cudaStream_t, bool) { return false; }
inline bool Context::residual_norm_q8(float*, const float*, const float*, const float*, float*, int, int, float, float, cudaStream_t, bool) { return false; }
inline bool Context::quantize_q8(const float*, int, int, cudaStream_t, bool) { return false; }
inline bool Context::supports_decode(int, int, int, int, const void*) const noexcept { return false; }
inline bool Context::launch_decode(int, const void*, const float*, float*, int, int, int, bool, cudaStream_t, bool) { return false; }
inline bool Context::supports_prefill(int, int, int, int, const void*) const noexcept { return false; }
inline bool Context::launch_prefill(int, const void*, const float*, float*, int, int, int, bool, cudaStream_t, bool) { return false; }
inline bool Context::launch_gqa128_fp16(const __half*, const __half*, int, int, int, const int*, int, int, int, bool, const float*, float, float*, cudaStream_t, bool) { return false; }

inline TpAllReduceChannel::~TpAllReduceChannel() {}
inline bool TpAllReduceChannel::init(int, int, int) { return false; }
inline void TpAllReduceChannel::release() {}
inline bool TpAllReduceChannel::available() const noexcept { return false; }
inline const char* TpAllReduceChannel::transport_name() const noexcept { return "none"; }
inline bool TpAllReduceChannel::allreduce_f32(int, float*, int, int, cudaStream_t, bool) { return false; }
inline bool TpAllReduceChannel::allreduce_f32_pair(float*, float*, int, int, cudaStream_t, cudaStream_t, bool) { return false; }
inline bool TpAllReduceChannel::check_ok(int*, uint32_t*) const noexcept { return true; }
inline bool TpAllReduceChannel::reset() { return false; }
#endif

}  // namespace strata::glimmer::sm120w2
