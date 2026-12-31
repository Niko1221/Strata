// src/hy4flash_gguf/mat.cu - see include/strata/hy4flash_gguf/mat.hpp.
#include "strata/hy4flash_gguf/arch_tuning.hpp"
#include "strata/hy4flash_gguf/mat.hpp"
#include "strata/hy4flash_gguf/moe_tma_fp4_sm120.hpp"
#if !defined(__HIPCC__)
#include "strata/hy4flash_gguf/ampere_sm86_moe_v2.hpp"
#include "strata/hy4flash_gguf/ada_fp8_prefill.hpp"
#include "strata/hy4flash_gguf/pascal_dp4a_moe.hpp"
#include "strata/hy4flash_gguf/pascal_sm60_hfma2.hpp"
#include "strata/hy4flash_gguf/selective_dense_pp.hpp"
#endif

#include "strata/hy4flash_gguf/own_decode.hpp"
#include "own/sm120_backend.hpp"
#include "pgemm/dense_bf16_w8a8.cuh"
#include "pgemm/dense_gemm.hpp"
#include "pgemm/prompt_gemm.hpp"

#include <atomic>
#include <unordered_map>

#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#else
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#endif

#include <cublas_v2.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <stdexcept>

namespace MMQ = strata::hy4_flash::pgemm;

namespace strata::hy4_flash {
namespace {
thread_local bool decode_equivalent = false;
thread_local int g_current_layer = -1;
}
bool mat_decode_equivalent() { return decode_equivalent; }
void mat_set_decode_equivalent(bool enabled) { decode_equivalent = enabled; }
void mat_set_current_layer(int layer_idx) noexcept { g_current_layer = layer_idx; }
int mat_current_layer() noexcept { return g_current_layer; }
namespace {

constexpr int kBlock = 256;

/// F32 -> FP16, the whole activation in one launch. `__float2half` is round-to-nearest-even, which is what
/// `DenseGemm::native` expects of an FP16 activation (it is what the main engine's own writers produce).
__global__ __launch_bounds__(kBlock) void to_f16_k(const float* __restrict__ x, __half* __restrict__ y,
                                                   long long n) {
    for (long long i = blockIdx.x * (long long) blockDim.x + threadIdx.x; i < n;
         i += (long long) gridDim.x * blockDim.x)
        y[i] = __float2half(x[i]);
}

/// Store MMQ bounds for one group covering all activation rows.
__global__ void set_bounds_k(int* b, int rows) {
    b[0] = 0;
    b[1] = rows;
}

unsigned grid_for(long long n) {
    const long long g = (n + kBlock - 1) / kBlock;
    return (unsigned) (g < 1 ? 1 : (g > 65535 ? 65535 : g));
}

}  // namespace

/// The definition the header keeps opaque.
struct MatCtx {
    // Keep device workspaces when switching compute streams.
    std::unique_ptr<strata::hy4_flash::pgemm::DenseGemm> gemm;
    std::unique_ptr<strata::hy4_flash::pgemm::DenseBf16W8A8> fast_dense;
#if !defined(__HIPCC__)
    std::unique_ptr<strata::hy4_flash::selective_dense_pp::SelectiveDensePrefill> selective_pp;
#endif
    bool strict_router = false;
    void* cublas = nullptr;            ///< our own handle for the router's SGEMM (Gemm keeps its own private)
    void* stream = nullptr;
    std::uint16_t* f16 = nullptr;      ///< unified activation arena (lazy F16 / BF16 / W8A8 X_i8), bump-allocated
    std::size_t f16_elems = 0;
    std::size_t f16_used = 0;
    std::uint16_t* wscratch = nullptr; ///< Gemm's dequantisation scratch (owned here, not by Gemm::init)
    std::int64_t wscratch_elems = 0;
    void* workspace = nullptr;
    std::size_t ws_bytes = 0;
    std::unique_ptr<MMQ::Context> mctx;   ///< the prompt GEMM context (stateless today); one per context
    void* q8 = nullptr;                   ///< the quantised activation arena, bump-allocated like `f16`
    std::size_t q8_cap = 0, q8_used = 0;
    std::int32_t* ident = nullptr;        ///< iota(chunk_max): MMQ's dst row map, the identity here
    std::int32_t* dbounds = nullptr;      ///< {0, T}: one "expert" covering every row
    int ident_rows = 0;
    int bounds_rows = -1;              ///< what `dbounds` currently says, so it is written once a chunk
    /// Cache one quantized image per staged activation for reuse across projections.
    struct Q8Image {
        std::uint64_t stamp = 0;
        std::int64_t n = 0;
        int type = -1;
        void* p = nullptr;
    };
    struct ActImage {
        std::uint64_t stamp = 0;
        std::int64_t n = 0;
        int T = 0;
        int kind = 0;  // 0=f16, 1=bf16, 2=i8
        void* p = nullptr;
        float* scale = nullptr;
    };
    std::uint64_t stamp = 0;           ///< counted up at every staging; 0 is "not staged", never cached
    static constexpr int kQ8Cache = 16;
    static constexpr int kActCache = 16;
    Q8Image q8_cache[kQ8Cache];
    int q8_cached = 0;
    ActImage act_cache[kActCache];
    int act_cached = 0;
    long q8_reused = 0;
    long dense_mmq_taken = 0, dense_mmq_declined = 0;
    // The shape the Gemm would need, kept so it can be built on the first fallback instead of up front.
    int chunk_max = 0;
    std::int64_t widest_row = 0, want_weight_elems = 0;
    bool gemm_deferred = false;        ///< the arena, the scratch and the handle are not allocated yet
    bool ok = false;
    int device = -1;                   ///< the CUDA device this context was built on
    long overflow = 0;                 ///< preps that did not fit the arena (reported once)
    bool overflow_said = false;
#if !defined(__HIPCC__)
    // Phase B (46-3 / 46-4): lazy scratch for exact block-32 Q8_0xQ8_1 & Ada FP8 dense prefill
    void* pb_act_sc = nullptr;
    std::size_t pb_act_sc_bytes = 0;
    struct AdaFp8PackedEntry {
        void* buf = nullptr;
        std::size_t bytes = 0;
        ada_fp8::PackedFp8Weight view{};
    };
    std::unordered_map<const void*, AdaFp8PackedEntry> ada_fp8_cache;
    std::size_t ada_fp8_cache_bytes = 0;
    // P7: Per-layer unpacked FP16 dense weight cache (reused across all chunks of one layer on
    // tight 12-16 GB cards, auto-reset when layer changes, auto-freed in mat_ctx_release()).
    std::uint16_t* layer_f16_arena = nullptr;
    std::size_t layer_f16_cap_elems = 0;
    std::size_t layer_f16_used_elems = 0;
    int layer_f16_id = -1;
    std::unordered_map<const void*, std::uint16_t*> layer_f16_map;
#endif

    ~MatCtx() {
#if !defined(__HIPCC__)
        if (layer_f16_arena != nullptr) { cudaFree(layer_f16_arena); layer_f16_arena = nullptr; }
        layer_f16_map.clear();
        for (auto& kv : ada_fp8_cache) {
            if (kv.second.buf != nullptr) cudaFree(kv.second.buf);
        }
        ada_fp8_cache.clear();
        if (pb_act_sc != nullptr) cudaFree(pb_act_sc);
        selective_pp.reset();
#endif
        fast_dense.reset();
        gemm.reset();
        if (f16 != nullptr) cudaFree(f16);
        if (wscratch != nullptr) cudaFree(wscratch);
        if (workspace != nullptr) cudaFree(workspace);
        if (cublas != nullptr) cublasDestroy((cublasHandle_t) cublas);
        if (q8 != nullptr) cudaFree(q8);
        if (ident != nullptr) cudaFree(ident);
        if (dbounds != nullptr) cudaFree(dbounds);
    }
};

namespace {

std::atomic<std::uint64_t> g_bf16_direct_calls{0};
std::atomic<std::uint64_t> g_w8a8_q8_calls{0};
std::atomic<std::uint64_t> g_w8a8_cache_hits{0};
std::atomic<std::uint64_t> g_w8a8_arch_blocked{0};
std::atomic<std::uint64_t> g_dead_f16_skipped{0};
std::atomic<std::uint64_t> g_bf16_act_reused{0};
std::atomic<std::uint64_t> g_i8_act_reused{0};

bool dense_bf16_on() {
    static const bool v = [] {
        const char* e = std::getenv("STRATA_HY4_FLASH_DENSE_BF16");
        return e == nullptr || std::atoi(e) != 0;
    }();
    return v;
}

bool dense_w8a8_on() {
    static const bool v = [] {
        // Silicon-gated (Rule 2): W8A8 CUBLAS_COMPUTE_32I measured -0.1% on PRO 6000, +0.6% on 4090,
        // and 2.8x worse KLD (0.111 vs 0.040) + -6.6 TG on 5080 IQ2_XXS (also #10804 recall risk).
        // Default OFF across all arches; opt-in via STRATA_HY4_FLASH_DENSE_W8A8=1 (still hard-blocked on sm_86/sm_121).
        const char* e = std::getenv("STRATA_HY4_FLASH_DENSE_W8A8");
        return e != nullptr && std::atoi(e) != 0;
    }();
    return v;
}

#if !defined(__HIPCC__)
bool pb_dense_q8_tc_on() {
    static const bool v = [] {
        // Opt-in only (Rule-2 KLD gate): 8-bit activation quantization across 42 dense layers adds 0.003-0.053 KLD
        // vs FP16 cuBLAS baseline and does not improve E2E on PCIe-bound cards; opt-in via STRATA_HY4_FLASH_PB_Q8_TC=1.
        const char* e = std::getenv("STRATA_HY4_FLASH_PB_Q8_TC");
        return e != nullptr && std::atoi(e) != 0;
    }();
    return v;
}

bool ada_fp8_dense_on() {
    static const bool v = [] {
        const char* e = std::getenv("STRATA_HY4_FLASH_ADA_FP8_DENSE");
        return e != nullptr && std::atoi(e) != 0;
    }();
    return v;
}

bool selective_dense_pp_on() {
    static const bool v = [] {
        // Rule-2 Quality Gate (measured on PRO 6000 sm_120a & RTX 5090 sm_120):
        // MXFP8/INT8 selective dense prefill saves ~1% wall time (-29..-40 ms at 8K) but increases
        // Golden-36 KLD to 0.0266-0.0604 (5.3x-12.1x above the 0.005 quality ceiling, 31-34/36 top-1).
        // Keep strictly opt-in via STRATA_HY4_FLASH_SELECTIVE_DENSE_PP=1 (default OFF -> 0.0000 KLD).
        const char* e = std::getenv("STRATA_HY4_FLASH_SELECTIVE_DENSE_PP");
        return e != nullptr && std::atoi(e) != 0;
    }();
    return v;
}

bool ensure_pb_act_scratch(MatCtx* mc, std::size_t need) {
    if (mc == nullptr || need == 0) return false;
    if (mc->pb_act_sc != nullptr && mc->pb_act_sc_bytes >= need) return true;
    if (mc->pb_act_sc != nullptr) { cudaFree(mc->pb_act_sc); mc->pb_act_sc = nullptr; mc->pb_act_sc_bytes = 0; }
    if (cudaMalloc(&mc->pb_act_sc, need) != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    mc->pb_act_sc_bytes = need;
    return true;
}

bool ensure_mat_cublas(MatCtx* mc, void* stream) {
    if (mc == nullptr) return false;
    if (mc->cublas == nullptr) {
        cublasHandle_t h = nullptr;
        if (cublasCreate(&h) != CUBLAS_STATUS_SUCCESS) return false;
        if (cublasSetMathMode(h, CUBLAS_PEDANTIC_MATH) != CUBLAS_STATUS_SUCCESS) {
            cublasDestroy(h);
            return false;
        }
        mc->cublas = h;
    }
    return cublasSetStream(static_cast<cublasHandle_t>(mc->cublas), static_cast<cudaStream_t>(stream)) == CUBLAS_STATUS_SUCCESS;
}

/// 46-3: Exact block-32 Q8_0 x Q8_1 INT8 Tensor Core dense GEMM on Ampere/Ada (cc 80/86/89 ONLY — NEVER sm_120a!).
/// Strictly #10804-safe (native per-32 FP16 weight scales, zero per-row W8A8 collapse, 0x4B400000 zero-I2F).
bool try_pb_dense_q8_tc(MatCtx* mc, const void* w, const float* x, float* y,
                        std::int64_t n_in, std::int64_t n_out, int T, void* stream) {
    if (!pb_dense_q8_tc_on() || mc == nullptr || x == nullptr || T < 16 || (n_in % 64) != 0) return false;
    const int cc = detect_arch_tuning(mc->device).cc;
    if (cc != 80 && cc != 86 && cc != 89) return false;
    const std::size_t need = ampere_sm86::dense_q8_scratch_bytes(T, static_cast<int>(n_in));
    if (!ensure_pb_act_scratch(mc, need)) return false;
    ampere_sm86::DenseQ8Params dp{};
    dp.w_q8_0 = w;
    dp.x_f32  = x;
    dp.y_f32  = y;
    dp.M      = T;
    dp.N      = static_cast<int>(n_out);
    dp.K      = static_cast<int>(n_in);
    dp.scratch = mc->pb_act_sc;
    dp.scratch_bytes = mc->pb_act_sc_bytes;
    return ampere_sm86::can_run_dense_q8(dp, mc->device) && ampere_sm86::run_dense_q8_tc(dp, stream);
}

/// 46-4: Ada sm_89 pre-packed FP8 E4M3 dense GEMM (strictly cc == 89, NEVER sm_86 or sm_120a; KLD-gated in Step A).
bool try_ada_fp8_dense(MatCtx* mc, int ggml_type, const void* w, const float* x, float* y,
                       std::int64_t n_in, std::int64_t n_out, int T, void* stream) {
    if (!ada_fp8_dense_on() || mc == nullptr || x == nullptr || T < 32 || (n_in % 64) != 0 || (n_out % 16) != 0)
        return false;
    if (ggml_type != ada_fp8::kTypeBF16 && ggml_type != ada_fp8::kTypeQ8_0) return false;
    if (detect_arch_tuning(mc->device).cc != 89 || !ada_fp8::fp8_supported(mc->device)) return false;
    const std::size_t sc_need = ada_fp8::dense_fp8_scratch_bytes(T, static_cast<int>(n_in));
    if (!ensure_pb_act_scratch(mc, sc_need)) return false;
    const auto mode = []() {
        const char* e = std::getenv("STRATA_HY4_FLASH_ADA_FP8_F16ACC");
        return (e != nullptr && std::atoi(e) != 0) ? ada_fp8::AccumMode::Fp16Block : ada_fp8::AccumMode::Fp32Accum;
    }();
    auto it = mc->ada_fp8_cache.find(w);
    if (it == mc->ada_fp8_cache.end()) {
        const std::size_t wb = ada_fp8::packed_fp8_weight_bytes(static_cast<int>(n_out), static_cast<int>(n_in));
        std::size_t fb = 0, tb = 0;
        const bool room = (cudaMemGetInfo(&fb, &tb) == cudaSuccess) &&
                          (fb > wb + (1536ull << 20)) &&
                          (mc->ada_fp8_cache_bytes + wb <= (2048ull << 20));
        if (room) {
            void* pbuf = nullptr;
            if (cudaMalloc(&pbuf, wb) == cudaSuccess) {
                ada_fp8::PackedFp8Weight pv{};
                if (ada_fp8::pack_dense_weights_fp8(w, ggml_type, static_cast<int>(n_out),
                                                    static_cast<int>(n_in), mode, pbuf, pv, stream)) {
                    mc->ada_fp8_cache_bytes += wb;
                    it = mc->ada_fp8_cache.emplace(w, MatCtx::AdaFp8PackedEntry{pbuf, wb, pv}).first;
                } else {
                    cudaFree(pbuf);
                }
            } else {
                cudaGetLastError();
            }
        }
    }
    if (it != mc->ada_fp8_cache.end() && it->second.view.N == static_cast<int>(n_out) &&
        it->second.view.K == static_cast<int>(n_in)) {
        return ada_fp8::run_dense_fp8_packed(it->second.view, x, y, T, mc->pb_act_sc, mc->pb_act_sc_bytes, stream);
    }
    return false;
}
#endif

inline std::size_t align128_u16(std::size_t elems) {
    return (elems + 127u) & ~std::size_t(127u);
}

}  // namespace

namespace {

/// The FP16 arena, the weight dequantisation scratch, the cuBLAS workspace and the Gemm over them. Split
/// out of `mat_ctx` because it is now called from two places: up front when MMQ cannot cover the pass, and
/// on the first matrix that declines MMQ when it can.
bool build_gemm(MatCtx* mc, void* stream, std::string& err);

/// STRATA_HY4_FLASH_DENSE_MMQ=0 turns it off; on by default where it is available. Read in three places now -
/// the allocation decision, the staging decision and the product itself - so it is declared here.
bool dense_mmq_on();

/// The int8 activation images (and the buffers that go with them) are only needed when some dense projection can take the int8 prompt GEMM.
/// Dense Q8_0 goes to cuBLAS (pgemm::dense_fits), so by default nothing is allocated for them.
bool int8_images_wanted() { return MMQ::built() && dense_mmq_on() && MMQ::dense_int8_possible(); }

/// One per thread. A forward pass is serial within an engine and the context survives chunks on purpose:
/// `Gemm::init_external` builds a cuBLAS handle, and the dequantisation scratch is tens of MB.
std::unique_ptr<MatCtx>& ctx_slot() {
    static thread_local std::unique_ptr<MatCtx> c;
    return c;
}

}  // namespace

namespace {

bool build_gemm(MatCtx* mc, void* stream, std::string& err) {
    // 16A fix: mat_pass_begin resets per block and F32 sites (hc_*_fn / routers) never stage into f16.
    // Max live activation width in blk.0 is <= 2.0 * widest_row (24,576 vs 12,288), so kImages = 3
    // saves 503 MiB of permanent VRAM at 4K chunk (805 MiB -> 302 MiB) with headroom for F16/BF16/I8 images.
    constexpr int kImages = 3;
    mc->f16_elems = align128_u16((std::size_t) mc->widest_row * (std::size_t) mc->chunk_max * kImages);
    if (cudaMalloc(&mc->f16, mc->f16_elems * sizeof(std::uint16_t)) != cudaSuccess) {
        cudaGetLastError();
        err = "mat_ctx: " + std::to_string(mc->f16_elems * 2 / (1u << 20)) +
              " MiB for the FP16 activation arena";
        mc->f16_elems = 0;
        return false;
    }
    mc->wscratch_elems = mc->want_weight_elems;
    if (cudaMalloc(&mc->wscratch, (std::size_t) mc->wscratch_elems * sizeof(std::uint16_t)) !=
        cudaSuccess) {
        cudaGetLastError();
        err = "mat_ctx: " + std::to_string((std::size_t) mc->wscratch_elems * 2 / (1u << 20)) +
              " MiB for the weight dequantisation scratch";
        mc->wscratch_elems = 0;
        return false;
    }
    // cuBLAS's own workspace. `init_external` takes a caller-owned one so nothing in this path allocates
    // on the token path later.
    mc->ws_bytes = 32u << 20;
    if (cudaMalloc(&mc->workspace, mc->ws_bytes) != cudaSuccess) {
        cudaGetLastError();
        err = "mat_ctx: 32 MiB for the cuBLAS workspace";
        mc->ws_bytes = 0;
        return false;
    }
    std::string gerr;
    mc->gemm = std::make_unique<strata::hy4_flash::pgemm::DenseGemm>();
    if (!mc->gemm->init_external(stream, mc->wscratch, mc->wscratch_elems, mc->workspace, mc->ws_bytes,
                                 gerr)) {
        err = "mat_ctx: DenseGemm::init_external: " + gerr;
        mc->gemm.reset();
        return false;
    }
    // Wire direct native BF16 (`CUDA_R_16BF`) and guarded Q8_0 W8A8 (`CUBLAS_COMPUTE_32I`) sharing
    // the exact same wscratch & cuBLAS workspace (0 B extra VRAM!).
    std::string ferr;
    auto fd = std::make_unique<strata::hy4_flash::pgemm::DenseBf16W8A8>();
    if (fd->init_external(stream, mc->wscratch, (std::size_t) mc->wscratch_elems * sizeof(std::uint16_t),
                          mc->workspace, mc->ws_bytes, ferr)) {
        mc->fast_dense = std::move(fd);
    }
#if !defined(__HIPCC__)
    {
        std::string serr;
        auto sp = std::make_unique<strata::hy4_flash::selective_dense_pp::SelectiveDensePrefill>();
        if (sp->init_external(stream, mc->wscratch, (std::size_t) mc->wscratch_elems * sizeof(std::uint16_t),
                              mc->workspace, mc->ws_bytes, serr)) {
            // On surplus-VRAM Blackwell GPUs (>= 48 GiB, e.g. PRO 6000 96G), allow bounded MXFP8 weight cache
            // (<= 2.5 GiB, strictly keeping >= 8 GiB free VRAM) so multi-chunk 8K/64K/128K prompts pack weights ONCE!
            const auto prof = selective_dense_pp::query_device_profile(mc->device);
            if (!prof.integrated && prof.cc == 120 && prof.vram_gib >= 48.0) {
                sp->set_weight_cache_budget(2560ull << 20, 8ull << 30);
            }
            mc->selective_pp = std::move(sp);
        }
    }
#endif
    mc->gemm_deferred = false;
    return true;
}

}  // namespace

MatCtx* mat_ctx(int chunk_max, std::int64_t widest_row, std::int64_t weight_elems, void* stream,
                std::string& err) {
    std::unique_ptr<MatCtx>& slot = ctx_slot();
    {   // a context belongs to the device it was built on (its arenas, cuBLAS handle and scratch are that device's)
        int cur = 0;
        cudaGetDevice(&cur);
        if (slot != nullptr && slot->device != cur) slot.reset();
    }
    const std::size_t want_f16 = (std::size_t) widest_row * (std::size_t) chunk_max;
    if (slot != nullptr && slot->ok && slot->gemm_deferred && slot->chunk_max >= chunk_max &&
        slot->widest_row >= widest_row && slot->want_weight_elems >= weight_elems) {
        // Nothing to rebuild: the deferred context owns no stream-bound object except the router's handle,
        // which `mat_router_f32` re-binds per call.
        slot->stream = stream;
        return slot.get();
    }
    if (slot != nullptr && slot->ok && !slot->gemm_deferred && slot->f16_elems >= want_f16 &&
        slot->wscratch_elems >= weight_elems) {
        if (slot->stream == stream) return slot.get();
        // Rebind the existing cuBLAS handle to the new stream (zero cublasDestroy/cublasCreate overhead).
        MatCtx* mc = slot.get();
        if (!mc->gemm || !mc->gemm->set_stream(stream)) {
            err = "mat_ctx: DenseGemm::set_stream on a new stream failed";
            slot.reset();   // the context is unusable now; the caller falls back to the matvecs
            return nullptr;
        }
        if (mc->fast_dense && !mc->fast_dense->set_stream(stream)) {
            mc->fast_dense.reset();
        }
#if !defined(__HIPCC__)
        if (mc->selective_pp && !mc->selective_pp->set_stream(stream)) {
            mc->selective_pp.reset();
        }
#endif
        mc->stream = stream;
        mc->f16_used = 0;
        mc->act_cached = 0;
        return mc;
    }
    if (chunk_max <= gemm_t() || widest_row <= 0 || weight_elems <= 0 || stream == nullptr) {
        err = "mat_ctx: a stream, a chunk above the GEMM threshold and positive extents";
        return nullptr;
    }
    slot.reset(new MatCtx());
    cudaGetDevice(&slot->device);
    MatCtx* mc = slot.get();
    mc->stream = stream;
    mc->chunk_max = chunk_max;
    mc->widest_row = widest_row;
    mc->want_weight_elems = weight_elems;

    // Determine MMQ coverage before allocating fallback workspace.
    if (int8_images_wanted()) {
        constexpr int kQ8Images = 6;
        mc->q8_cap = kQ8Images * MMQ::q8_bytes((std::int64_t) chunk_max, widest_row);
        const bool have = cudaMalloc(&mc->q8, mc->q8_cap) == cudaSuccess &&
                          cudaMalloc(&mc->ident, (std::size_t) chunk_max * sizeof(std::int32_t)) ==
                              cudaSuccess &&
                          cudaMalloc(&mc->dbounds, 2 * sizeof(std::int32_t)) == cudaSuccess;
        if (!have) {
            cudaGetLastError();
            if (mc->q8 != nullptr) { cudaFree(mc->q8); mc->q8 = nullptr; }
            if (mc->ident != nullptr) { cudaFree(mc->ident); mc->ident = nullptr; }
            mc->q8_cap = 0;
        } else {
            MMQ::iota(mc->ident, (std::int64_t) chunk_max, stream);
            mc->ident_rows = chunk_max;
            mc->mctx = std::make_unique<MMQ::Context>();
        }
    }

    // Defer GEMM initialization while MMQ covers all projections.
    if (mc->q8 != nullptr) {
        mc->gemm_deferred = true;
        mc->ok = true;
        std::fprintf(stderr,
                     "hy4_flash: the prompt's projections on the int8 prompt GEMM above %d columns (%.0f MiB of "
                     "quantised images; the FP16 arena and the dequantisation scratch are not allocated "
                     "unless a matrix declines it)\n",
                     gemm_t(), (double) mc->q8_cap / (1024.0 * 1024.0));
        return mc;
    }
    if (!build_gemm(mc, stream, err)) {
        slot.reset();
        return nullptr;
    }
    mc->ok = true;
    std::fprintf(stderr, "hy4_flash: the prompt's projections on tensor-core GEMMs above %d columns "
                         "(%.0f MiB of activation images, %.0f MiB of dequantisation scratch)\n",
                 gemm_t(), (double) (mc->f16_elems * 2) / (1024.0 * 1024.0),
                 (double) ((std::size_t) weight_elems * 2) / (1024.0 * 1024.0));
    return mc;
}

void mat_ctx_release() { ctx_slot().reset(); }

std::size_t mat_ctx_owned_bytes() {
    const auto* m=ctx_slot().get();
    if(!m)return 0;
    return m->q8_cap+(m->ident?(std::size_t)m->ident_rows*4:0)+(m->dbounds?8:0)+
        m->f16_elems*2+(std::size_t)m->wscratch_elems*2+m->ws_bytes;
}

std::size_t mat_ctx_plan_bytes(int tokens, std::int64_t widest_row, std::int64_t weight_elems) {
    if(tokens<=gemm_t())return 0;
    const std::size_t q8=int8_images_wanted()
        ?6*MMQ::q8_bytes(tokens,widest_row)+(std::size_t)tokens*4+8:0;
    return q8+(std::size_t)tokens*widest_row*3*2+(std::size_t)weight_elems*2+(32u<<20);
}

void mat_pass_begin(MatCtx* mc) {
    if (mc != nullptr) {
        mc->f16_used = 0;
        mc->q8_used = 0;
        mc->q8_cached = 0;
        mc->act_cached = 0;
#if !defined(__HIPCC__)
        if (mc->selective_pp) mc->selective_pp->begin_pass();
#endif
    }
}

void* mat_cublas_handle(MatCtx* mc, void* stream) {
#if !defined(__HIPCC__)
    if (!ensure_mat_cublas(mc, stream)) return nullptr;
    return mc->cublas;
#else
    (void) mc; (void) stream;
    return nullptr;
#endif
}

int gemm_t() {
    static const int t = [] {
        const char* v = std::getenv("STRATA_HY4_FLASH_GEMM_T");
        if (v == nullptr) return kGemmT;
        const int want = std::atoi(v);
        return want < 0 ? kGemmT : (want > kGemmT ? kGemmT : want);
    }();
    return t;
}

/// STRATA_HY4_FLASH_GEMM_SITES, a hex or decimal mask over MatSite. All sites by default.
unsigned gemm_sites() {
    static const unsigned m = [] {
        const char* v = std::getenv("STRATA_HY4_FLASH_GEMM_SITES");
        if (v == nullptr) return (unsigned) kSiteAll;
        return (unsigned) std::strtoul(v, nullptr, 0);
    }();
    return m;
}

bool mat_gemm_path(const MatCtx* mc, int T, unsigned site) {
    return mc != nullptr && mc->ok && T > gemm_t() && (site & gemm_sites()) != 0;
}

namespace {

/// The FP16 activation image uses token-major rows in the pass arena.
const std::uint16_t* prep(MatCtx* mc, const float* x, std::int64_t n, int T, void* stream) {
    if (!mat_gemm_path(mc, T) || x == nullptr || n <= 0) return nullptr;
    if (stream != mc->stream) return nullptr;   // see mat_apply
    // Allocate the fallback context only when a matrix declines MMQ.
    if (mc->gemm_deferred) {
        std::string gerr;
        if (!build_gemm(mc, stream, gerr)) {
            if (!mc->overflow_said) {
                mc->overflow_said = true;
                std::fprintf(stderr, "hy4_flash: a matrix declined the int8 GEMM and the dequantise + cuBLAS "
                                     "fallback could not be built (%s); it takes the matvec, which "
                                     "refuses more than 8 columns\n", gerr.c_str());
            }
            return nullptr;
        }
        std::fprintf(stderr, "hy4_flash: a matrix declined the int8 GEMM, so the FP16 arena (%.0f MiB) and the "
                             "dequantisation scratch (%.0f MiB) were allocated after all\n",
                     (double) (mc->f16_elems * 2) / (1024.0 * 1024.0),
                     (double) ((std::size_t) mc->wscratch_elems * 2) / (1024.0 * 1024.0));
    }
    const std::size_t want = align128_u16((std::size_t) n * (std::size_t) T);
    if (mc->f16_used + want > mc->f16_elems) {
        // Fall back to matvec if this matrix cannot use the GEMM workspace.
        if (!mc->overflow_said) {
            mc->overflow_said = true;
            std::fprintf(stderr, "hy4_flash: the FP16 activation arena is full (%zu of %zu elements); those "
                                 "projections take the matvec path\n", mc->f16_used, mc->f16_elems);
        }
        ++mc->overflow;
        return nullptr;
    }
    std::uint16_t* at = mc->f16 + mc->f16_used;
    mc->f16_used += want;
    to_f16_k<<<grid_for((long long) ((std::size_t) n * (std::size_t) T)), kBlock, 0,
               static_cast<cudaStream_t>(stream)>>>(
        x, reinterpret_cast<__half*>(at), (long long) ((std::size_t) n * (std::size_t) T));
    return at;
}

const std::uint16_t* get_cached_f16(MatCtx* mc, const float* x, std::int64_t n, int T,
                                    std::uint64_t stamp, void* stream) {
    if (mc != nullptr && stamp != 0) {
        for (int i = 0; i < mc->act_cached; ++i) {
            const auto& e = mc->act_cache[i];
            if (e.kind == 0 && e.stamp == stamp && e.n == n && e.T == T) {
                return static_cast<const std::uint16_t*>(e.p);
            }
        }
    }
    const std::uint16_t* p = prep(mc, x, n, T, stream);
    if (p != nullptr && mc != nullptr && stamp != 0 && mc->act_cached < MatCtx::kActCache) {
        mc->act_cache[mc->act_cached++] = MatCtx::ActImage{stamp, n, T, 0, const_cast<std::uint16_t*>(p), nullptr};
    }
    return p;
}

bool ensure_fast_dense(MatCtx* mc, void* stream) {
    if (mc == nullptr || stream != mc->stream) return false;
    if (mc->gemm_deferred) {
        std::string gerr;
        if (!build_gemm(mc, stream, gerr)) return false;
    }
    return mc->fast_dense != nullptr;
}

bool dense_bf16_direct(MatCtx* mc, const float* x, const void* w, float* y,
                       std::int64_t n_in, std::int64_t n_out, int T, std::uint64_t stamp, void* stream) {
    if (!dense_bf16_on() || !MMQ::bf16_tc_allowed_on_device()) return false;
    if (!ensure_fast_dense(mc, stream)) return false;
    const std::uint16_t* x_bf16 = nullptr;
    if (stamp != 0) {
        for (int i = 0; i < mc->act_cached; ++i) {
            const auto& e = mc->act_cache[i];
            if (e.kind == 1 && e.stamp == stamp && e.n == n_in && e.T == T) {
                x_bf16 = static_cast<const std::uint16_t*>(e.p);
                g_bf16_act_reused.fetch_add(1, std::memory_order_relaxed);
                break;
            }
        }
    }
    if (x_bf16 == nullptr) {
        const std::size_t raw_elems = (std::size_t) n_in * (std::size_t) T;
        const std::size_t want = align128_u16(raw_elems);
        if (mc->f16_used + want <= mc->f16_elems) {
            std::uint16_t* dst = mc->f16 + mc->f16_used;
            if (MMQ::convert_f32_to_bf16(x, dst, (std::int64_t) raw_elems, stream)) {
                mc->f16_used += want;
                x_bf16 = dst;
                if (stamp != 0 && mc->act_cached < MatCtx::kActCache) {
                    mc->act_cache[mc->act_cached++] = MatCtx::ActImage{stamp, n_in, T, 1, dst, nullptr};
                }
            }
        }
    }
    bool ok = false;
    if (x_bf16 != nullptr) {
        ok = mc->fast_dense->gemm_bf16_preconverted(x_bf16, static_cast<const std::uint16_t*>(w), y, T, n_out, n_in);
    } else {
        ok = mc->fast_dense->gemm_bf16_f32x(x, static_cast<const std::uint16_t*>(w), y, T, n_out, n_in);
    }
    if (ok) g_bf16_direct_calls.fetch_add(1, std::memory_order_relaxed);
    return ok;
}

bool dense_q8_w8a8(MatCtx* mc, const void* w, const float* x, float* y,
                   std::int64_t n_in, std::int64_t n_out, int T, std::uint64_t stamp, void* stream) {
    if (!dense_w8a8_on() || T < 16) return false;
    if (!MMQ::w8a8_dense_allowed_on_device()) {
        g_w8a8_arch_blocked.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    if (!ensure_fast_dense(mc, stream)) return false;
    const std::int8_t* x_i8 = nullptr;
    const float* x_scale = nullptr;
    if (stamp != 0) {
        for (int i = 0; i < mc->act_cached; ++i) {
            const auto& e = mc->act_cache[i];
            if (e.kind == 2 && e.stamp == stamp && e.n == n_in && e.T == T) {
                x_i8 = static_cast<const std::int8_t*>(e.p);
                x_scale = e.scale;
                g_i8_act_reused.fetch_add(1, std::memory_order_relaxed);
                break;
            }
        }
    }
    if (x_i8 == nullptr) {
        const std::size_t xi8_u16 = align128_u16(((std::size_t) T * (std::size_t) n_in + 1u) / 2u);
        const std::size_t xsc_u16 = align128_u16((std::size_t) T * 2u);
        if (mc->f16_used + xi8_u16 + xsc_u16 <= mc->f16_elems) {
            auto* dst_i8 = reinterpret_cast<std::int8_t*>(mc->f16 + mc->f16_used);
            auto* dst_sc = reinterpret_cast<float*>(mc->f16 + mc->f16_used + xi8_u16);
            if (MMQ::quantize_f32_rows_i8(x, dst_i8, dst_sc, T, n_in, stream)) {
                mc->f16_used += xi8_u16 + xsc_u16;
                x_i8 = dst_i8;
                x_scale = dst_sc;
                if (stamp != 0 && mc->act_cached < MatCtx::kActCache) {
                    mc->act_cache[mc->act_cached++] = MatCtx::ActImage{stamp, n_in, T, 2, dst_i8, dst_sc};
                }
            }
        }
    }
    const auto before_st = mc->fast_dense->stats();
    bool ok = false;
    if (x_i8 != nullptr && x_scale != nullptr) {
        ok = mc->fast_dense->gemm_q8_0_w8a8_prequant(x_i8, x_scale, w, y, T, n_out, n_in);
    } else {
        ok = mc->fast_dense->gemm_q8_0_w8a8_f32x(x, w, y, T, n_out, n_in);
    }
    if (ok) {
        const auto after_st = mc->fast_dense->stats();
        g_w8a8_q8_calls.fetch_add(1, std::memory_order_relaxed);
        if (after_st.w8a8_cache_hits > before_st.w8a8_cache_hits) {
            g_w8a8_cache_hits.fetch_add(after_st.w8a8_cache_hits - before_st.w8a8_cache_hits,
                                        std::memory_order_relaxed);
        }
    }
    return ok;
}

/// STRATA_HY4_FLASH_DENSE_MMQ=0 turns it off; on by default where it is available. Read in two places, so it
/// lives here rather than beside `dense_mmq`.
bool dense_mmq_on() {
    static const bool v = [] {
        const char* e = std::getenv("STRATA_HY4_FLASH_DENSE_MMQ");
        return e == nullptr || *e != '0';
    }();
    return v;
}

}  // namespace

MatIn mat_stage(MatCtx* mc, const float* x, void* q8, std::int64_t n, int T, void* stream, unsigned site) {
    own::quantize_act(x, q8, (int) n, T, stream);
    return mat_staged(mc, x, q8, n, T, stream, site);
}

MatIn mat_staged(MatCtx* mc, const float* x, const void* q8, std::int64_t n, int T, void* stream,
                 unsigned site) {
    MatIn in;
    in.mc = mc;
    in.q8 = q8;
    in.f32 = x; // BF16, F32, and W8A8 projections consume the original FP32 activation directly.
    // Only on the GEMM path and only on this context's stream, for exactly the reasons the FP16 image is:
    // a consumer on another stream would read what was written on this one with nothing ordering the two.
    if (mat_gemm_path(mc, T, site) && stream == mc->stream) {
        in.f32 = x;
        in.stamp = ++mc->stamp;
    }
    // 16A Smoking Gun #1 fix: NEVER eagerly launch to_f16_k here! F32 sites (85 hc_*_fn + 41 routers)
    // and direct BF16 / Q8_0 W8A8 sites never read FP16 activations; fallback quantized sites build and
    // cache their FP16 activation lazily on demand in mat_apply (eliminates 25 GB/4K dead HBM cast storm).
    in.f16 = nullptr;
    in.n = n;
    return in;
}

namespace {

void dense_mmq_say(const char* why) {
    static bool said = false;
    if (said) return;
    said = true;
    std::fprintf(stderr, "hy4_flash: some prompt projections stay on dequantise + cuBLAS - %s\n", why);
}

/// Run a dense projection through quantized MMQ.
bool dense_mmq(MatCtx* mc, int ggml_type, const void* w, const float* x, float* y, std::int64_t n_in,
               std::int64_t n_out, int T, std::uint64_t stamp, void* stream) {
    if (mc == nullptr || mc->q8 == nullptr || mc->mctx == nullptr || !dense_mmq_on()) return false;
    if (x == nullptr || stamp == 0 || T > mc->ident_rows) return false;
    if (n_in % 256 != 0) {
        dense_mmq_say("a width that is not a multiple of 256 (MMQ would read past the row)");
        ++mc->dense_mmq_declined;
        return false;
    }
    if (!MMQ::dense_fits(ggml_type, n_out, n_in)) {   // cuBLAS on our own fp16 dequantisation is faster for this shape
        ++mc->dense_mmq_declined;
        return false;
    }
    if (!MMQ::supported(ggml_type) || !MMQ::fits(ggml_type, n_out)) {
        dense_mmq_say("a weight type or row count the prompt GEMM has no kernel for "
                      "(K-quant and Q8_0 weights, K a multiple of 32)");
        ++mc->dense_mmq_declined;
        return false;
    }
    // ---- the image this matrix reads, made once per (activation, width, type) in a block.
    void* xq = nullptr;
    for (int i = 0; i < mc->q8_cached; ++i)
        if (mc->q8_cache[i].stamp == stamp && mc->q8_cache[i].n == n_in &&
            mc->q8_cache[i].type == ggml_type) {
            xq = mc->q8_cache[i].p;
            ++mc->q8_reused;
            break;
        }
    const bool fresh = xq == nullptr;
    if (fresh) {
        const std::size_t want = MMQ::q8_bytes(T, n_in);
        if (mc->q8_used + want > mc->q8_cap) {
            dense_mmq_say("the quantised activation arena is full for this block "
                          "(STRATA_HY4_FLASH_DENSE_MMQ=0 for the dequantise + cuBLAS path)");
            ++mc->dense_mmq_declined;
            return false;
        }
        xq = static_cast<char*>(mc->q8) + mc->q8_used;
        mc->q8_used += want;
        if (mc->q8_cached < MatCtx::kQ8Cache)
            mc->q8_cache[mc->q8_cached++] = MatCtx::Q8Image{stamp, n_in, ggml_type, xq};
    }
    // Once per column count, not once per site: the last chunk of a prompt is shorter than the rest, and
    // every site within a chunk has the same T.
    if (mc->bounds_rows != T) {
        set_bounds_k<<<1, 1, 0, static_cast<cudaStream_t>(stream)>>>(mc->dbounds, T);
        mc->bounds_rows = T;
    }

    // The activation is [n_in, T] with a token's values contiguous, i.e. [T, n_in] row-major with n_in
    // floats a row - the same reading `DenseGemm::native` is given, so no transpose here either.
    if (fresh) MMQ::quantize(x, nullptr, xq, ggml_type, n_in, n_in, T, stream);

    MMQ::Product p;
    p.w = w;
    p.type = ggml_type;
    p.w_rows = n_out;
    p.w_cols = n_in;
    p.expert_bytes = MMQ::matrix_bytes(ggml_type, n_out, n_in);
    p.n = 1;                 ///< one "expert": the whole matrix, every row of the activation
    p.xq = xq;
    p.bounds = mc->dbounds;  ///< {0, T}
    p.ids = mc->ident;       ///< dst row = row, i.e. [T, n_out] in order
    p.total_rows = T;
    p.max_rows = T;
    p.dst = y;
    p.ld_dst = n_out;
    mc->mctx->run(p, stream);
    ++mc->dense_mmq_taken;
    return true;
}

}  // namespace

static bool mat_sgemm(MatCtx* mc, const float* w, const float* x, float* y, std::int64_t n_in,
                      std::int64_t n_out, int T, void* stream, bool allow_tf32);

static bool mat_sgemm_ldc(MatCtx* mc, const float* w, const float* x, float* y, std::int64_t n_in,
                          std::int64_t n_out, std::int64_t ld_y, int T, void* stream, bool allow_tf32) {
    if (mc == nullptr || !mc->ok || T <= gemm_t() || stream != mc->stream) return false;
    if (w == nullptr || x == nullptr || y == nullptr || n_in <= 0 || n_out <= 0 || ld_y < n_out) return false;
    if (mc->cublas == nullptr) {
        cublasHandle_t h = nullptr;
        if (cublasCreate(&h) != CUBLAS_STATUS_SUCCESS) return false;
        if (cublasSetMathMode(h, CUBLAS_PEDANTIC_MATH) != CUBLAS_STATUS_SUCCESS) {
            cublasDestroy(h);
            return false;
        }
        mc->cublas = h;
    }
    cublasHandle_t h = (cublasHandle_t) mc->cublas;
    if (cublasSetStream(h, static_cast<cudaStream_t>(stream)) != CUBLAS_STATUS_SUCCESS) return false;
    const float alpha = 1.0f, beta = 0.0f;
    if (allow_tf32 && cublasSetMathMode(h, CUBLAS_TF32_TENSOR_OP_MATH) != CUBLAS_STATUS_SUCCESS) return false;
    const cublasStatus_t rc =
        cublasSgemm(h, CUBLAS_OP_T, CUBLAS_OP_N, (int) n_out, T, (int) n_in, &alpha, w, (int) n_in, x,
                    (int) n_in, &beta, y, (int) ld_y);
    if (allow_tf32) (void) cublasSetMathMode(h, CUBLAS_PEDANTIC_MATH);
    return rc == CUBLAS_STATUS_SUCCESS;
}

static bool dense_bf16_sgemm_sm61(MatCtx* mc, const void* w, const float* x, float* y,
                                  std::int64_t n_in, std::int64_t n_out, int T, void* stream) {
    if (mc == nullptr || !mc->ok || mc->wscratch == nullptr || mc->wscratch_elems <= 0) return false;
#if !defined(__HIPCC__)
    if (ensure_mat_cublas(mc, stream) &&
        pgemm::pascal_bf16_dense_sgemm(mc->cublas, static_cast<const std::uint16_t*>(w), x, y,
                                       n_in, n_out, T, reinterpret_cast<float*>(mc->wscratch),
                                       mc->wscratch_elems / 2, stream)) {
        return true;
    }
#endif
    const std::int64_t f32_cap = mc->wscratch_elems / 2;
    const std::int64_t rows_per = f32_cap / n_in;
    if (rows_per <= 0) return false;
    float* w_f32 = reinterpret_cast<float*>(mc->wscratch);
    for (std::int64_t r0 = 0; r0 < n_out; r0 += rows_per) {
        const std::int64_t nr = std::min(rows_per, n_out - r0);
        if (!strata::hy4_flash::pgemm::dequant_f32(30, w, r0, nr, n_in, w_f32, stream)) return false;
        if (!mat_sgemm_ldc(mc, w_f32, x, y + r0, n_in, nr, n_out, T, stream, false)) return false;
    }
    return true;
}

#if !defined(__HIPCC__)
static bool dense_bf16_fp16_sm60(MatCtx* mc, const void* w, const float* x, float* y,
                                 std::int64_t n_in, std::int64_t n_out, int T, std::uint64_t stamp, void* stream) {
    if (mc == nullptr || !mc->ok || !sm60::sm60_device_is_gp100(mc->device)) return false;
    if (mc->gemm_deferred) {
        std::string gerr;
        if (!build_gemm(mc, stream, gerr)) return false;
    }
    if (mc->wscratch == nullptr || mc->wscratch_elems <= 0) return false;
    if (!ensure_mat_cublas(mc, stream)) return false;
    const std::uint16_t* x_f16 = get_cached_f16(mc, x, n_in, T, stamp, stream);
    if (x_f16 == nullptr) return false;
    const std::int64_t rows_per = mc->wscratch_elems / n_in;
    if (rows_per <= 0) return false;
    for (std::int64_t r0 = 0; r0 < n_out; r0 += rows_per) {
        const std::int64_t nr = std::min(rows_per, n_out - r0);
        const auto* w_slice = static_cast<const std::uint16_t*>(w) + r0 * n_in;
        if (!sm60::sm60_dequant_to_f16(30, w_slice, mc->wscratch, nr, n_in, stream)) return false;
        if (!sm60::sm60_fp16_cublas_gemm(mc->cublas, mc->wscratch, x_f16, y + r0, n_in, nr, T, n_out, stream))
            return false;
    }
    return true;
}
#endif

#if !defined(__HIPCC__)
static bool try_selective_dense_pp(MatCtx* mc, int ggml_type, const void* w, const float* x, float* y,
                                   std::int64_t n_in, std::int64_t n_out, int T, std::uint64_t stamp,
                                   void* stream, unsigned site) {
    if (!selective_dense_pp_on() || mc == nullptr || x == nullptr || w == nullptr || y == nullptr) return false;
    if (T < selective_dense_pp::kMinSelectiveM) return false;
    const int layer = mat_current_layer();
    if (layer < selective_dense_pp::kMinSelectiveLayer || layer > selective_dense_pp::kMaxSelectiveLayer) return false;
    selective_dense_pp::DenseProjQuery q{};
    q.kind = selective_dense_pp::proj_kind_from_mat_site(site, layer);
    q.layer_idx = layer;
    q.M = T;
    q.N = static_cast<int>(n_out);
    q.K = static_cast<int>(n_in);
    q.weight_type = ggml_type;
    if (!selective_dense_pp::is_eligible_for_fast_pp(q)) return false;
    if (!ensure_fast_dense(mc, stream) || mc->selective_pp == nullptr) return false;
    if (!mc->selective_pp->can_run(q)) return false;

    // Carve optional activation scratch from mc->f16 arena so sibling projections (ShexpGate/Up, AttnGate)
    // reuse the exact same quantized activation image with 0 B extra persistent VRAM!
    void* act_sc = nullptr;
    std::size_t act_sc_b = 0;
    if (mc->f16 != nullptr) {
        const auto prof = selective_dense_pp::query_device_profile(mc->device);
        selective_dense_pp::ActFormat fmt = selective_dense_pp::ActFormat::None;
        if (prof.default_path == selective_dense_pp::ArchFastPath::BlackwellSm120Mxfp8)
            fmt = prof.cublaslt_mxfp8_available ? selective_dense_pp::ActFormat::Mxfp8Swizzled
                                                : selective_dense_pp::ActFormat::Mxfp8Linear;
        else if (prof.default_path == selective_dense_pp::ArchFastPath::AdaSm89Block32Fp8)
            fmt = selective_dense_pp::ActFormat::Fp8Block32;
        else if (prof.default_path == selective_dense_pp::ArchFastPath::AmpereSm86Block32Int8)
            fmt = selective_dense_pp::ActFormat::Q8_1Block32;
        const std::size_t need_b = selective_dense_pp::act_quant_bytes(fmt, T, static_cast<int>(n_in));
        const std::size_t need_u16 = align128_u16((need_b + 1u) / 2u);
        if (need_b > 0 && mc->f16_used + need_u16 <= mc->f16_elems) {
            act_sc = static_cast<void*>(mc->f16 + mc->f16_used);
            act_sc_b = need_u16 * sizeof(std::uint16_t);
            mc->f16_used += need_u16;
        }
    }
    return mc->selective_pp->gemm(q, x, w, y, act_sc, act_sc_b, stamp);
}
#endif

void mat_apply(const MatIn& x, int ggml_type, const void* w, float* y, std::int64_t n_in,
               std::int64_t n_out, int T, void* stream, unsigned site) {
    if (decode_equivalent && T>1 && T<=8 && ggml_type!=30 && ggml_type!=0) {
        if (ggml_type == own::kTypeQ8_0 && x.f32 != nullptr &&
            own::sm120_dense_q8_f32(w, x.f32, y, (int)n_in, (int)n_out, T, stream))
            return;
        // The own matvec gives every column the bits of a single-column call (the multi-column contract), so the
        // T columns are one launch.
        own::mmvq(ggml_type,w,x.q8,y,(int)n_in,(int)n_out,T,stream);
        return;
    }
    if (ggml_type == 0) {
        if (!x.f32) throw std::invalid_argument("F32 projection needs its F32 activation");
        if (x.mc != nullptr && T > gemm_t()) {
            g_dead_f16_skipped.fetch_add(1, std::memory_order_relaxed);
        }
        static const bool reference_mix = [] {
            const char* value = std::getenv("STRATA_HY4_FLASH_REFERENCE_MIX");
            return value && std::strcmp(value, "1") == 0;
        }();
        if (!mat_sgemm(x.mc, static_cast<const float*>(w), x.f32, y, n_in, n_out, T, stream,
                       reference_mix && site == kSiteMixes))
            mat_f32(static_cast<const float*>(w), x.f32, y, (int)n_in, (int)n_out, T, stream);
        return;
    }
    // Keep short decode projections on MMVQ / BF16 GEMV; route T > gemm_t() through Tensor-Core GEMM.
    const bool gemm_ok = mat_gemm_path(x.mc, T, site) && stream == x.mc->stream;
    if (ggml_type == 30) {
        if (!x.f32) throw std::invalid_argument("BF16 projection needs its F32 activation");
        if (gemm_ok) {
#if !defined(__HIPCC__)
            // ARCH-19b: Selective Non-Sensitive Dense Prefill (layers 1..41 allowlist, M>=128, 0 B extra VRAM).
            if (try_selective_dense_pp(x.mc, ggml_type, w, x.f32, y, n_in, n_out, T, x.stamp, stream, site)) return;
            // 46-4: Ada sm_89 pre-packed FP8 E4M3 dense prefill (opt-in / KLD-gated; strictly cc == 89).
            if (try_ada_fp8_dense(x.mc, ggml_type, w, x.f32, y, n_in, n_out, T, stream)) return;
#endif
            // Direct native CUDA_R_16BF Tensor Core GEMM on sm_80+ (zero BF16->FP16 weight round-trip).
            if (dense_bf16_direct(x.mc, x.f32, w, y, n_in, n_out, T, x.stamp, stream)) return;
#if !defined(__HIPCC__)
            // 46-8: Pascal GP100 (sm_60) native 18.7 TFLOPS FP16 cuBLAS GEMM (ZERO __dp4a!).
            if (dense_bf16_fp16_sm60(x.mc, w, x.f32, y, n_in, n_out, T, x.stamp, stream)) return;
#endif
            // A2 / 46-7: Pascal GP102/104/106 (sm_61) has 1/64x FP16 throughput -> use FP32 cublasSgemm!
            if (detect_arch_tuning().allow_bf16_f32_sgemm &&
                dense_bf16_sgemm_sm61(x.mc, w, x.f32, y, n_in, n_out, T, stream)) return;
            const std::uint16_t* f16 =
                x.f16 != nullptr ? x.f16 : get_cached_f16(x.mc, x.f32, n_in, T, x.stamp, stream);
            if (f16 != nullptr && x.mc->gemm->native(f16, ggml_type, w, y, T, n_out, n_in)) return;
        }
        own::bf16_gemv_cols(x.f32, static_cast<const uint16_t*>(w), y, n_in, n_out, T, stream);
        return;
    }
    if (!gemm_ok || (x.f16 == nullptr && x.f32 == nullptr)) {
        if (ggml_type == own::kTypeQ8_0 && x.f32 != nullptr &&
            own::sm120_dense_q8_f32(w, x.f32, y, (int) n_in, (int) n_out, T, stream))
            return;
        own::mmvq(ggml_type, w, x.q8, y, (int) n_in, (int) n_out, T, stream);
        return;
    }
    // C9: Native Blackwell sm_120a kind::mxf4nvf4 (2x INT8/FP8 TC TOPS) for open GGUF MXFP4 (39) / NVFP4 (40)!
    if ((ggml_type == sm120_moe::kTypeMXFP4 || ggml_type == sm120_moe::kTypeNVFP4) &&
        x.f32 != nullptr && T >= 16 && (n_in % 64) == 0 && (n_out % 64) == 0 &&
        sm120_moe::sm120_available()) {
        const std::size_t fp4_bytes = (std::size_t) T * (std::size_t) (n_in / 64) * sm120_moe::kFp4ActBlockBytes;
        const std::size_t fp4_u16 = align128_u16((fp4_bytes + 1u) / 2u);
        if (x.mc != nullptr && x.mc->f16 != nullptr && x.mc->f16_used + fp4_u16 <= x.mc->f16_elems) {
            void* dst_fp4 = static_cast<void*>(x.mc->f16 + x.mc->f16_used);
            if (sm120_moe::quantize_act_fp4(x.f32, T, (int) n_in, ggml_type, dst_fp4, stream)) {
                x.mc->f16_used += fp4_u16;
                sm120_moe::Fp4TcGemmParams fp{};
                fp.weight_type = ggml_type;
                fp.act_fp4 = dst_fp4;
                fp.weights = w;
                fp.out = y;
                fp.M = T;
                fp.N = (int) n_out;
                fp.K = (int) n_in;
                if (sm120_moe::run_fp4_tc_gemm(fp, stream)) return;
            }
        }
    }
    // Direct Q8_0 W8A8 INT8 Tensor Core GEMM (strictly guarded OFF on sm_86 #10804 & sm_121/UMA GB10!).
    if (ggml_type == own::kTypeQ8_0 && x.f32 != nullptr &&
        dense_q8_w8a8(x.mc, w, x.f32, y, n_in, n_out, T, x.stamp, stream)) {
        return;
    }
#if !defined(__HIPCC__)
    // ARCH-19b: Selective Non-Sensitive Dense Prefill for Q8_0 / F16 / Q8_0_Packed (layers 1..41, M>=128, #10804-safe!).
    if ((ggml_type == own::kTypeQ8_0 || ggml_type == 1 || ggml_type == 108) && x.f32 != nullptr &&
        try_selective_dense_pp(x.mc, ggml_type, w, x.f32, y, n_in, n_out, T, x.stamp, stream, site)) {
        return;
    }
    // 46-4: Ada sm_89 pre-packed FP8 E4M3 dense prefill for Q8_0 weights (strictly cc == 89, KLD-gated).
    if (ggml_type == own::kTypeQ8_0 && x.f32 != nullptr &&
        try_ada_fp8_dense(x.mc, ggml_type, w, x.f32, y, n_in, n_out, T, stream)) {
        return;
    }
    // 46-3: Exact block-32 Q8_0 x Q8_1 INT8 TC dense prefill on Ampere/Ada (cc 80/86/89, #10804-safe!).
    if (ggml_type == own::kTypeQ8_0 && x.f32 != nullptr &&
        try_pb_dense_q8_tc(x.mc, w, x.f32, y, n_in, n_out, T, stream)) {
        return;
    }
#endif
    // ---- MMQ FIRST, when it covers this matrix: the weight stays quantised and nothing is dequantised.
    // Reached only past the guard above, so every condition that protects decode protects this too.
    if (dense_mmq(x.mc, ggml_type, w, x.f32, y, n_in, n_out, T, x.stamp, stream)) return;

    // The token-major FP16 rows match the GEMM input layout without a transpose (lazily built & cached per stamp).
    const std::uint16_t* f16 =
        x.f16 != nullptr ? x.f16 : get_cached_f16(x.mc, x.f32, n_in, T, x.stamp, stream);
    if (f16 == nullptr) {
        own::mmvq(ggml_type, w, x.q8, y, (int) n_in, (int) n_out, T, stream);
        return;
    }
#if !defined(__HIPCC__)
    // P7: During layer-major prefill, keep one layer's unpacked FP16 dense weights across chunks
    // (~120-160 MiB reusable arena, strictly bounded by live VRAM headroom) instead of re-unpacking
    // the same quantized dense weights on every 256-token chunk!
    if (g_current_layer >= 0 && T <= 512 && ggml_type != 1 && ggml_type != 0 && ggml_type != 30 && x.mc != nullptr &&
        x.mc->gemm != nullptr && pgemm::dequant_supported(ggml_type)) {
        const std::size_t elems = static_cast<std::size_t>(n_out) * static_cast<std::size_t>(n_in);
        const std::size_t max_single_elems = (std::size_t(40) << 20); // <= 80 MiB per matrix
        if (elems > 0 && elems <= max_single_elems) {
            if (x.mc->layer_f16_id != g_current_layer) {
                x.mc->layer_f16_id = g_current_layer;
                x.mc->layer_f16_used_elems = 0;
                x.mc->layer_f16_map.clear();
            }
            if (x.mc->layer_f16_arena == nullptr && x.mc->layer_f16_cap_elems == 0) {
                static const bool p7_on = [] {
                    const char* e = std::getenv("STRATA_HY4_FLASH_LAYER_F16_CACHE");
                    return e == nullptr || std::atoi(e) != 0;
                }();
                if (p7_on) {
                    std::size_t fb = 0, tb = 0;
                    constexpr std::size_t kArenaBytes = std::size_t(160) << 20;
                    // Strictly target tight 12-16 GB cards (<= 17 GiB) where quantized dense runs many
                    // <= 512 chunks/layer; never trigger cublasCreate or consume 160 MiB on 24-32 GB cards.
                    if (cudaMemGetInfo(&fb, &tb) == cudaSuccess && tb > 0 && tb <= (std::size_t(17) << 30) &&
                        fb >= kArenaBytes + (std::size_t(1024) << 20)) {
                        if (cudaMalloc(&x.mc->layer_f16_arena, kArenaBytes) == cudaSuccess) {
                            x.mc->layer_f16_cap_elems = kArenaBytes / sizeof(std::uint16_t);
                            std::fprintf(stderr, "HY4_FLASH_LAYER_F16_CACHE active=1 arena_mib=%zu\n",
                                         kArenaBytes >> 20);
                        } else {
                            cudaGetLastError();
                            x.mc->layer_f16_cap_elems = 1; // sentinel: do not retry every call
                        }
                    } else {
                        x.mc->layer_f16_cap_elems = 1;
                    }
                } else {
                    x.mc->layer_f16_cap_elems = 1;
                }
            }
            if (x.mc->layer_f16_arena != nullptr) {
                auto it = x.mc->layer_f16_map.find(w);
                std::uint16_t* w16 = (it != x.mc->layer_f16_map.end()) ? it->second : nullptr;
                if (w16 == nullptr) {
                    const std::size_t aligned = (elems + 127u) & ~std::size_t(127u);
                    if (x.mc->layer_f16_used_elems + aligned <= x.mc->layer_f16_cap_elems) {
                        std::uint16_t* dst = x.mc->layer_f16_arena + x.mc->layer_f16_used_elems;
                        if (pgemm::dequant_f16(ggml_type, w, 0, n_out, n_in, dst, stream)) {
                            x.mc->layer_f16_used_elems += aligned;
                            x.mc->layer_f16_map.emplace(w, dst);
                            w16 = dst;
                        }
                    }
                }
                if (w16 != nullptr && ensure_mat_cublas(x.mc, stream)) {
                    const float one = 1.0f, zero = 0.0f;
                    const cublasStatus_t rc = cublasGemmEx(
                        (cublasHandle_t) x.mc->cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                        static_cast<int>(n_out), T, static_cast<int>(n_in), &one,
                        w16, CUDA_R_16F, static_cast<int>(n_in),
                        f16, CUDA_R_16F, static_cast<int>(n_in), &zero,
                        y, CUDA_R_32F, static_cast<int>(n_out),
                        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                    if (rc == CUBLAS_STATUS_SUCCESS) return;
                }
            }
        }
    }
#endif
    if (!x.mc->gemm->native(f16, ggml_type, w, y, T, n_out, n_in))
        own::mmvq(ggml_type, w, x.q8, y, (int) n_in, (int) n_out, T, stream);
}

bool mat_ctx_require_prefill(MatCtx* mc, void* stream, std::string& err) {
    if(!mc || !mc->ok || mc->stream!=stream){err="planned prefill: matrix context unavailable";return false;}
    if(int8_images_wanted() && !mc->q8){err="planned prefill: Q8 workspace allocation failed";return false;}
    if(!mc->cublas){
        cublasHandle_t h=nullptr;
        auto rc=cublasCreate(&h);
        if(rc==CUBLAS_STATUS_SUCCESS)rc=cublasSetMathMode(h,CUBLAS_PEDANTIC_MATH);
        if(rc!=CUBLAS_STATUS_SUCCESS){
            if(h)cublasDestroy(h);
            err="planned prefill: router backend initialization failed, status="+std::to_string((int)rc);
            return false;
        }
        mc->cublas=h;
    }
    mc->strict_router=true;
    return true;
}

static bool mat_sgemm(MatCtx* mc, const float* w, const float* x, float* y, std::int64_t n_in,
                      std::int64_t n_out, int T, void* stream, bool allow_tf32) {
    // The same three conditions as the GEMM path, for the same reasons: no context, too few columns (one
    // token reads the weight once either way, and decode must keep the kernel it was measured on), or
    // another stream than the one this context's handle is bound to.
    if (mc == nullptr || !mc->ok || T <= gemm_t() || stream != mc->stream) return false;
    if (w == nullptr || x == nullptr || y == nullptr || n_in <= 0 || n_out <= 0) return false;

    if (mc->cublas == nullptr) {
        cublasHandle_t h = nullptr;
        if (cublasCreate(&h) != CUBLAS_STATUS_SUCCESS) return false;
        // PEDANTIC MATH, i.e. no TF32 substitution behind our back: the default on Hopper would let cuBLAS
        // run an FP32 GEMM on TF32 tensor cores, which is the precision the comment in mat.hpp declines.
        if (cublasSetMathMode(h, CUBLAS_PEDANTIC_MATH) != CUBLAS_STATUS_SUCCESS) {
            cublasDestroy(h);
            return false;
        }
        mc->cublas = h;
        std::fprintf(stderr, "hy4_flash: the router's product on cuBLAS SGEMM above %d columns\n", gemm_t());
    }
    cublasHandle_t h = (cublasHandle_t) mc->cublas;
    if (cublasSetStream(h, static_cast<cudaStream_t>(stream)) != CUBLAS_STATUS_SUCCESS) {
        if(mc->strict_router)throw std::runtime_error("planned prefill: router stream setup failed");
        return false;
    }

    // Express the activation and weight layouts in cuBLAS column-major coordinates.
    const float alpha = 1.0f, beta = 0.0f;
    if (allow_tf32 && cublasSetMathMode(h, CUBLAS_TF32_TENSOR_OP_MATH) != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error("cannot enable TF32 for the reference projection");
    const cublasStatus_t rc =
        cublasSgemm(h, CUBLAS_OP_T, CUBLAS_OP_N, (int) n_out, T, (int) n_in, &alpha, w, (int) n_in, x,
                    (int) n_in, &beta, y, (int) n_out);
    if (allow_tf32 && cublasSetMathMode(h, CUBLAS_PEDANTIC_MATH) != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error("cannot restore FP32 math after the reference projection");
    if(rc!=CUBLAS_STATUS_SUCCESS && mc->strict_router)
        throw std::runtime_error("planned prefill: router SGEMM failed, status="+std::to_string((int)rc));
    return rc == CUBLAS_STATUS_SUCCESS;
}

bool mat_router_f32(MatCtx* mc, const float* w, const float* x, float* y, std::int64_t n_in,
                    std::int64_t n_out, int T, void* stream) {
    static const bool reference_router = [] {
        const char* value = std::getenv("STRATA_HY4_FLASH_REFERENCE_ROUTER");
        return value && std::strcmp(value, "1") == 0;
    }();
    return mat_sgemm(mc, w, x, y, n_in, n_out, T, stream, reference_router);
}

MatV2Stats mat_v2_stats() {
    return MatV2Stats{
        g_bf16_direct_calls.load(std::memory_order_relaxed),
        g_w8a8_q8_calls.load(std::memory_order_relaxed),
        g_w8a8_cache_hits.load(std::memory_order_relaxed),
        g_w8a8_arch_blocked.load(std::memory_order_relaxed),
        g_dead_f16_skipped.load(std::memory_order_relaxed),
        g_bf16_act_reused.load(std::memory_order_relaxed),
        g_i8_act_reused.load(std::memory_order_relaxed),
    };
}

void mat_v2_stats_reset() {
    g_bf16_direct_calls.store(0, std::memory_order_relaxed);
    g_w8a8_q8_calls.store(0, std::memory_order_relaxed);
    g_w8a8_cache_hits.store(0, std::memory_order_relaxed);
    g_w8a8_arch_blocked.store(0, std::memory_order_relaxed);
    g_dead_f16_skipped.store(0, std::memory_order_relaxed);
    g_bf16_act_reused.store(0, std::memory_order_relaxed);
    g_i8_act_reused.store(0, std::memory_order_relaxed);
}

}  // namespace strata::hy4_flash
