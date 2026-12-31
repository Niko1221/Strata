// src/prefill/gemm.cu - see include/strata/prefill/gemm.hpp.
#define DPCT_PROFILING_ENABLED
#include "bmg_gdn_tiles.hpp"
#include "../qwen4_bmg.hpp"
#include <sycl/sycl.hpp>
#include "strata/kprof.hpp"
#include <dpct/dpct.hpp>
#include "strata/sycl_queue.hpp"
#include "strata/core/geometry.hpp"
#include "strata/prefill/gemm.hpp"
#include "strata/workload_trace.hpp"
#include "strata/kernels/dequant_bf16.hpp"
#include "strata/kernels/qwen4_xe2_w3.hpp"
#ifndef STRATA_SYCL_NO_ONEMKL
#include <dpct/blas_utils.hpp>
#endif
#include "strata/prefill/xmx_dense_gemm.hpp"

#if defined(STRATA_PREFILL_MMQ) && defined(__HIPCC__)
#include "strata/prefill/moe_mmq.hpp"
#endif

#ifdef STRATA_USE_HIP
#include "wmma_gemm.h"
#endif

#include <algorithm>
#include <atomic>

#if defined(__HIPCC__) && defined(STRATA_HIPBLASLT_AVAILABLE)
// The HIP compatibility shim maps CUDA shuffle spellings to Strata helpers.
// hipBLASLt's public headers declare native HIP shuffle functions, so keep
// those declarations from being macro-expanded in this translation unit.
#undef __shfl_xor_sync
#undef __shfl_down_sync
#undef __shfl_up_sync
#undef __shfl_sync
#undef __ballot_sync
#endif

#include <algorithm>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <cmath>

#ifndef STRATA_SYCL_NO_ONEMKL
#include <dpct/lib_common_utils.hpp>
#endif

#if defined(__HIPCC__) && defined(STRATA_HIPBLASLT_AVAILABLE)
#include "hipblaslt_tuning.hpp"
#include <hip/hip_runtime_api.h>
#include <hipblaslt/hipblaslt.h>
#include <hipblaslt/hipblaslt-ext.hpp>
#include <map>
#include <set>
#include <tuple>
#endif

#if defined(__HIPCC__)
#include <hip/hip_fp16.h>
#endif

namespace strata::prefill {
namespace {
#if defined(__HIPCC__)
// Y's rows, written by an FP16-out GEMM as FP16 at the start of each FP32 row (ldc = 2 ldy halves), widened in place.
// Float c overwrites halves 2c and 2c+1, so a row is walked from its end in blocks: a block's halves are read into
// registers, the block syncs, then writes its floats - which only cover halves of blocks already read.
// STRATA_DBG_NAN: the FP16 outputs that are not finite (an FP32-accumulated sum past 65504 becomes inf in FP16).
__device__ unsigned long long g_f16_nonfinite = 0;
__global__ void widen_rows_f16(float* __restrict__ Y, int64_t n, int64_t ldy, int count_nonfinite) {
    float* y = Y + (int64_t) blockIdx.x * ldy;
    const __half* h = reinterpret_cast<const __half*>(y);
    const int64_t nb = (n + blockDim.x - 1) / blockDim.x;
    for (int64_t b = nb - 1; b >= 0; --b) {
        const int64_t c = b * blockDim.x + threadIdx.x;
        const float v = c < n ? __half2float(h[c]) : 0.0f;
        if (count_nonfinite && c < n && !isfinite(v)) atomicAdd(&g_f16_nonfinite, 1ull);
        __syncthreads();
        if (c < n) y[c] = v;
        __syncthreads();
    }
}
// BF16 weight rows -> FP16, saturated (bench/results/2026-10-04-rdna2-fp16-prompt: none leaves FP16's range)
__global__ void bf16_to_f16_rows(const uint16_t* __restrict__ s, __half* __restrict__ d, int64_t n) {
    for (int64_t i = blockIdx.x * (int64_t) blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x) {
        const float f = __uint_as_float((uint32_t) s[i] << 16);
        d[i] = __float2half(isnan(f) ? f : fminf(fmaxf(f, -65504.0f), 65504.0f));   // as hf_sat: a NaN stays NaN
    }
}
#endif

void ck(int s, const char *what) {
    if (s != 0) {
        std::fprintf(stderr, "prefill gemm: %s: cuBLAS status %d\n", what, (int) s);
        std::exit(1);
    }
}

// #247/#325: on Windows (seen on gfx1201), hipBLAS can return success with the correct BF16/FP16 product for some
// shapes (hc up once T >= 96, the router) and still leave hipErrorInvalidValue set, which the next kernel's error
// check turns into an exit. The multiply has finished, so that one stale error is cleared after a GEMM that succeeded;
// any other error still stops the engine. Windows only: on Linux a stale hipErrorInvalidValue is a real error from
// an earlier call and keeps being reported. A no-op everywhere else (CUDA compiles none of it).
#if defined(__HIPCC__) && defined(_WIN32)
void absorb_hipblas_sticky(const char* what) {
    const hipError_t sticky = hipGetLastError();
    if (sticky == hipSuccess || sticky == hipErrorInvalidValue) return;
    std::fprintf(stderr, "prefill gemm: %s left %s\n", what, hipGetErrorString(sticky));
    std::exit(1);
}
#define STRATA_ABSORB_HIPBLAS_STICKY(what) absorb_hipblas_sticky(what)
#else
#define STRATA_ABSORB_HIPBLAS_STICKY(what) ((void) 0)
#endif

// A setup call whose failure the engine survives (the handle keeps its defaults), as before #240 - but said.
void note(int s, const char *what) {
    if (s != 0) std::fprintf(
        stderr, "prefill gemm: %s: cuBLAS status %d (continuing)\n", what,
        (int)s);
}

#if defined(__HIPCC__) && defined(STRATA_HIPBLASLT_AVAILABLE)
struct HipLtCallKey {
    strata::prefill::hipblaslt::InputType type;
    int t;
    int n;
    int k;
    int ldy;
    uint32_t beta_bits;

    bool operator<(const HipLtCallKey& other) const {
        return std::tie(type, n, k, ldy, t, beta_bits) <
               std::tie(other.type, other.n, other.k, other.ldy, other.t, other.beta_bits);
    }
};

struct HipLtCachedAlgo {
    bool supported = false;
    hipblasLtMatmulAlgo_t algo{};
    size_t workspace_bytes = 0;
};

struct HipLtState {
    hipblasLtHandle_t handle = nullptr;
    void* workspace = nullptr;
    size_t workspace_bytes = 0;
    strata::prefill::hipblaslt::TuningTable table;
    std::map<HipLtCallKey, HipLtCachedAlgo> cache;
    uint64_t lt_launches = 0;
    uint64_t fallbacks = 0;
    std::set<std::tuple<strata::prefill::hipblaslt::InputType, int, int, int, int>> fallback_shapes;

    ~HipLtState() {
        if (std::getenv("STRATA_HIPBLASLT_VERBOSE")) {
            std::fprintf(stderr, "prefill gemm: hipBLASLt summary launches=%llu fallbacks=%llu unique_fallback_shapes=%zu\n",
                         (unsigned long long) lt_launches, (unsigned long long) fallbacks, fallback_shapes.size());
            for (const auto& shape : fallback_shapes) {
                const auto type = std::get<0>(shape);
                std::fprintf(stderr, "prefill gemm: fallback shape dtype=%s T=%d N=%d K=%d ldy=%d\n",
                             type == strata::prefill::hipblaslt::InputType::bf16 ? "bf16" : "f16",
                             std::get<1>(shape), std::get<2>(shape), std::get<3>(shape), std::get<4>(shape));
            }
        }
        if (handle) hipblasLtDestroy(handle);
    }
};

struct HipLtDescriptors {
    hipblasLtMatmulDesc_t op = nullptr;
    hipblasLtMatrixLayout_t a = nullptr;
    hipblasLtMatrixLayout_t b = nullptr;
    hipblasLtMatrixLayout_t c = nullptr;

    ~HipLtDescriptors() {
        if (op) hipblasLtMatmulDescDestroy(op);
        if (a) hipblasLtMatrixLayoutDestroy(a);
        if (b) hipblasLtMatrixLayoutDestroy(b);
        if (c) hipblasLtMatrixLayoutDestroy(c);
    }

    bool init(hipDataType type, int t, int n, int k, int ldy, int ldb = 0) {
        const hipblasOperation_t trans_a = HIPBLAS_OP_T;
        const hipblasOperation_t trans_b = HIPBLAS_OP_N;
        if (hipblasLtMatmulDescCreate(&op, HIPBLAS_COMPUTE_32F, HIP_R_32F) != HIPBLAS_STATUS_SUCCESS ||
            hipblasLtMatmulDescSetAttribute(op, HIPBLASLT_MATMUL_DESC_TRANSA, &trans_a, sizeof(trans_a)) !=
                HIPBLAS_STATUS_SUCCESS ||
            hipblasLtMatmulDescSetAttribute(op, HIPBLASLT_MATMUL_DESC_TRANSB, &trans_b, sizeof(trans_b)) !=
                HIPBLAS_STATUS_SUCCESS ||
            hipblasLtMatrixLayoutCreate(&a, type, k, n, k) != HIPBLAS_STATUS_SUCCESS ||
            hipblasLtMatrixLayoutCreate(&b, type, k, t, ldb > k ? ldb : k) != HIPBLAS_STATUS_SUCCESS ||
            hipblasLtMatrixLayoutCreate(&c, HIP_R_32F, n, t, ldy) != HIPBLAS_STATUS_SUCCESS) {
            return false;
        }
        return true;
    }
};

std::unique_ptr<HipLtState> create_hipblaslt_state(void* workspace, size_t workspace_bytes) {
    const char* path = std::getenv("STRATA_HIPBLASLT_TUNING");
    if (!path || !*path) return nullptr;

    auto state = std::make_unique<HipLtState>();
    state->workspace = workspace;
    state->workspace_bytes = workspace_bytes;
    if (hipblasLtCreate(&state->handle) != HIPBLAS_STATUS_SUCCESS) {
        std::fprintf(stderr, "prefill gemm: hipBLASLt handle creation failed; using hipBLASEx\n");
        return nullptr;
    }

    int version = 0;
    if (hipblasLtGetVersion(state->handle, &version) != HIPBLAS_STATUS_SUCCESS) {
        std::fprintf(stderr, "prefill gemm: hipBLASLt version query failed; using hipBLASEx\n");
        return nullptr;
    }
    int device = 0;
    hipDeviceProp_t properties{};
    if (hipGetDevice(&device) != hipSuccess || hipGetDeviceProperties(&properties, device) != hipSuccess) {
        std::fprintf(stderr, "prefill gemm: HIP device query failed; using hipBLASEx\n");
        return nullptr;
    }
    std::string arch(properties.gcnArchName);
    const auto suffix = arch.find(':');
    if (suffix != std::string::npos) arch.resize(suffix);

    std::string error;
    if (!state->table.load(path, arch, version, error)) {
        std::fprintf(stderr, "prefill gemm: %s; using hipBLASEx\n", error.c_str());
        return nullptr;
    }
    std::fprintf(stderr, "prefill gemm: hipBLASLt tuning enabled (%zu rows, %s, version %d)\n",
                 state->table.rows().size(), arch.c_str(), version);
    return state;
}

HipLtCachedAlgo resolve_hipblaslt_algo(HipLtState& state, strata::prefill::hipblaslt::InputType type, int t,
                                       int n, int k, int ldy, float beta) {
    uint32_t beta_bits = 0;
    static_assert(sizeof(beta_bits) == sizeof(beta));
    std::memcpy(&beta_bits, &beta, sizeof(beta));
    const HipLtCallKey key{type, t, n, k, ldy, beta_bits};
    const auto cached = state.cache.find(key);
    if (cached != state.cache.end()) return cached->second;

    HipLtCachedAlgo resolved;
    const bool verbose = std::getenv("STRATA_HIPBLASLT_VERBOSE") != nullptr;
    const auto* row = state.table.closest(type, n, k, ldy, t);
    if (!row) {
        if (verbose) {
            std::fprintf(stderr, "prefill gemm: Lt fallback; no calibration for dtype=%s T=%d N=%d K=%d ldy=%d\n",
                         type == strata::prefill::hipblaslt::InputType::bf16 ? "bf16" : "f16", t, n, k, ldy);
        }
        return state.cache.emplace(key, resolved).first->second;
    }

    HipLtDescriptors desc;
    const hipDataType input_type = type == strata::prefill::hipblaslt::InputType::bf16 ? HIP_R_16BF : HIP_R_16F;
    if (!desc.init(input_type, t, n, k, ldy)) {
        return state.cache.emplace(key, resolved).first->second;
    }

    std::vector<int> solution_ids{row->solution_id};
    std::vector<hipblasLtMatmulHeuristicResult_t> candidates;
    if (hipblaslt_ext::getAlgosFromIndex(state.handle, solution_ids, candidates) != HIPBLAS_STATUS_SUCCESS ||
        candidates.empty() || candidates.front().state != HIPBLAS_STATUS_SUCCESS ||
        hipblaslt_ext::getIndexFromAlgo(candidates.front().algo) != row->solution_id) {
        if (verbose) {
            std::fprintf(stderr, "prefill gemm: Lt fallback; solution %d unavailable for T=%d N=%d K=%d ldy=%d\n",
                         row->solution_id, t, n, k, ldy);
        }
        return state.cache.emplace(key, resolved).first->second;
    }

    const float alpha = 1.0f;
    size_t required_workspace = 0;
    auto algo = candidates.front().algo;
    if (hipblaslt_ext::matmulIsAlgoSupported(state.handle, desc.op, &alpha, desc.a, desc.b, &beta, desc.c, desc.c,
                                             algo, required_workspace) != HIPBLAS_STATUS_SUCCESS) {
        if (verbose) {
            std::fprintf(stderr, "prefill gemm: Lt fallback; solution %d rejects actual T=%d N=%d K=%d ldy=%d beta=%.9g\n",
                         row->solution_id, t, n, k, ldy, beta);
        }
        return state.cache.emplace(key, resolved).first->second;
    }

    resolved.supported = true;
    resolved.algo = algo;
    resolved.workspace_bytes = required_workspace;
    if (verbose) {
        std::fprintf(stderr,
                     "prefill gemm: Lt solution=%d dtype=%s T=%d N=%d K=%d ldy=%d beta=%.9g workspace=%zu\n",
                     row->solution_id, type == strata::prefill::hipblaslt::InputType::bf16 ? "bf16" : "f16", t, n,
                     k, ldy, beta, required_workspace);
    }
    return state.cache.emplace(key, resolved).first->second;
}

// the hipBLASLt solution index the tuning table gives this call (-1: none / unsupported)
int hipblaslt_solution_for(void* opaque_state, strata::prefill::hipblaslt::InputType type, int64_t t, int64_t n, int64_t k,
                           int64_t ldy, float beta) {
    auto* state = static_cast<HipLtState*>(opaque_state);
    if (!state || t <= 0 || n <= 0 || k <= 0 || t > INT_MAX || n > INT_MAX || k > INT_MAX || ldy > INT_MAX || ldy < n) return -1;
    const auto resolved = resolve_hipblaslt_algo(*state, type, (int) t, (int) n, (int) k, (int) ldy, beta);
    if (!resolved.supported || resolved.workspace_bytes > state->workspace_bytes) return -1;
    auto algo = resolved.algo;
    return hipblaslt_ext::getIndexFromAlgo(algo);
}

bool try_hipblaslt(void* opaque_state, strata::prefill::hipblaslt::InputType type, const uint16_t* x,
                   const uint16_t* w, float* y, int64_t t, int64_t n, int64_t k, int64_t ldy, float beta,
                   void* stream, int64_t ldx = 0) {
    auto* state = static_cast<HipLtState*>(opaque_state);
    if (!state || t <= 0 || n <= 0 || k <= 0 || t > INT_MAX || n > INT_MAX || k > INT_MAX || ldy > INT_MAX ||
        ldy < n) {
        return false;
    }
    const auto resolved = resolve_hipblaslt_algo(*state, type, (int) t, (int) n, (int) k, (int) ldy, beta);
    if (!resolved.supported) {
        ++state->fallbacks;
        state->fallback_shapes.emplace(type, (int) t, (int) n, (int) k, (int) ldy);
        return false;
    }
    if (resolved.workspace_bytes > state->workspace_bytes) {
        ++state->fallbacks;
        state->fallback_shapes.emplace(type, (int) t, (int) n, (int) k, (int) ldy);
        if (std::getenv("STRATA_HIPBLASLT_VERBOSE")) {
            std::fprintf(stderr, "prefill gemm: Lt fallback; solution needs %zu workspace bytes, have %zu\n",
                         resolved.workspace_bytes, state->workspace_bytes);
        }
        return false;
    }

    HipLtDescriptors desc;
    const hipDataType input_type = type == strata::prefill::hipblaslt::InputType::bf16 ? HIP_R_16BF : HIP_R_16F;
    if (!desc.init(input_type, (int) t, (int) n, (int) k, (int) ldy, (int) ldx)) return false;
    const float alpha = 1.0f;
    const hipblasStatus_t status = hipblasLtMatmul(state->handle, desc.op, &alpha, w, desc.a, x, desc.b, &beta, y,
                                                   desc.c, y, desc.c, &resolved.algo, state->workspace,
                                                   state->workspace_bytes, (hipStream_t) stream);
    if (status == HIPBLAS_STATUS_SUCCESS) {
        ++state->lt_launches;
        return true;
    }

    std::fprintf(stderr, "prefill gemm: hipBLASLt launch failed with status %d\n", (int) status);
    if (beta != 0.0f) {
        std::fprintf(stderr, "prefill gemm: refusing a fallback after hipBLASLt failed with nonzero beta\n");
        std::exit(1);
    }
    auto* mutable_state = static_cast<HipLtState*>(opaque_state);
    uint32_t beta_bits = 0;
    std::memcpy(&beta_bits, &beta, sizeof(beta_bits));
    auto cached = mutable_state->cache.find(HipLtCallKey{type, (int) t, (int) n, (int) k, (int) ldy, beta_bits});
    if (cached != mutable_state->cache.end()) cached->second.supported = false;
    ++mutable_state->fallbacks;
    mutable_state->fallback_shapes.emplace(type, (int) t, (int) n, (int) k, (int) ldy);
    return false;
}
#endif

}  // namespace

bool prompt_f16() {
#if defined(__HIPCC__)
    constexpr int kMaxDev = 64;
    static std::atomic<int8_t> cached[kMaxDev] = {};   // 0 unknown, 1 off, 2 on
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess || dev < 0 || dev >= kMaxDev) { (void) hipGetLastError(); return false; }
    if (const int8_t c = cached[dev].load(std::memory_order_relaxed)) return c == 2;
    // Opt-in (#835): only STRATA_HIP_PROMPT_F16=1 turns it on.  It changes the prompt path's numbers (an FP16 rounding of
    // each 16-bit GEMM's output), so no card gets it unasked.  On gfx103x it is ~2x faster, so we say so once.
    const char* e = std::getenv("STRATA_HIP_PROMPT_F16");
    const bool on = e != nullptr && e[0] == '1';
    hipDeviceProp_t p{};
    if (hipGetDeviceProperties(&p, dev) != hipSuccess) { (void) hipGetLastError(); p.gcnArchName[0] = 0; }
    if (on) std::fprintf(stderr, "strata prefill: HIP device %d%s%s - STRATA_HIP_PROMPT_F16=1: the prompt's 16-bit GEMMs run FP16 in and out "
                                 "(rocBLAS is tuned only for that on gfx103x; not bit-identical to the default)%s",
                         dev, p.gcnArchName[0] ? " " : "", p.gcnArchName, "\n");
    else if (e == nullptr && std::strncmp(p.gcnArchName, "gfx103", 6) == 0)
        std::fprintf(stderr, "strata prefill: HIP device %d %s - tip: STRATA_HIP_PROMPT_F16=1 reads long prompts about 2x faster here "
                             "(FP16 prompt GEMMs, rocBLAS is tuned only for FP16 on gfx103x; the numbers differ slightly, see docs/AMD_HIP.md)%s",
                     dev, p.gcnArchName, "\n");
    cached[dev].store(on ? 2 : 1, std::memory_order_relaxed);
    return on;
#else
    return false;
#endif
}

Gemm::~Gemm() {
#if defined(STRATA_PREFILL_MMQ) && defined(__HIPCC__)
    delete static_cast<strata::prefill::mmq::Context*>(mmq_ctx_);
    if (mmq_buf_) cudaFree(mmq_buf_);
#endif
#if defined(__HIPCC__) && defined(STRATA_HIPBLASLT_AVAILABLE)
    delete static_cast<HipLtState*>(hipblaslt_state_);
#endif
#ifndef STRATA_SYCL_NO_ONEMKL
    if (handle_) delete ((dpct::blas::descriptor_ptr)handle_);
#endif
    if (tc_w_) sycl::free(tc_w_, dpct::get_in_order_queue());
    if (tc_x_) sycl::free(tc_x_, dpct::get_in_order_queue());
    if (!external_) {
        if (scratch_) sycl::free(scratch_, dpct::get_in_order_queue());
        if (workspace_) sycl::free(workspace_, dpct::get_in_order_queue());
    }
}

bool Gemm::init_external(void *stream, uint16_t *scratch, int64_t scratch_elems,
                         void *workspace, size_t ws_bytes,
                         std::string &err) try {
#ifndef STRATA_SYCL_NO_ONEMKL
    dpct::blas::descriptor_ptr h = nullptr;
    if (const int s = DPCT_CHECK_ERROR(h = new dpct::blas::descriptor());
        s != 0) {
        err = "prefill gemm: cublasCreate: cuBLAS status " + std::to_string((int) s);
        return false;
    }
    handle_ = h;
#endif
    stream_ = stream;
    external_ = true;
#ifndef STRATA_SYCL_NO_ONEMKL
    note(DPCT_CHECK_ERROR(h->set_queue(strata::q_of(stream))),
         "cublasSetStream");
#endif
    workspace_ = workspace;
    /*
    DPCT1027: The call to cublasSetWorkspace was replaced with 0 because
    this functionality is redundant in SYCL.
    */
    note(0, "cublasSetWorkspace");
#ifndef STRATA_SYCL_NO_ONEMKL
    note(DPCT_CHECK_ERROR(h->set_math_mode(dpct::blas::math_mode::mm_default)),
         "cublasSetMathMode");
#endif
    scratch_ = scratch;
    scratch_elems_ = scratch_elems;
#if defined(__HIPCC__) && defined(STRATA_HIPBLASLT_AVAILABLE)
    hipblaslt_state_ = create_hipblaslt_state(workspace_, ws_bytes).release();
#endif
    return true;
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

void Gemm::rebind(uint16_t* scratch, int64_t scratch_elems, void* workspace, size_t ws_bytes) {
    scratch_ = scratch;
    scratch_elems_ = scratch_elems;
    workspace_ = workspace;
    /*
    DPCT1026: The call to cublasSetWorkspace was removed because this
    functionality is redundant in SYCL.
    */
#if defined(__HIPCC__) && defined(STRATA_HIPBLASLT_AVAILABLE)
    if (hipblaslt_state_) {
        auto* state = static_cast<HipLtState*>(hipblaslt_state_);
        state->workspace = workspace_;
        state->workspace_bytes = ws_bytes;
    }
#endif
}

bool Gemm::init(void *stream, int64_t scratch_elems, std::string &err) try {
    // #240: every failure names the call and the real status, so "no VRAM" can be told from a broken install
#ifndef STRATA_SYCL_NO_ONEMKL
    dpct::blas::descriptor_ptr h = nullptr;
    if (const int s = DPCT_CHECK_ERROR(h = new dpct::blas::descriptor());
        s != 0) {
        err = "prefill gemm: cublasCreate: cuBLAS status " + std::to_string((int) s);
        return false;
    }
    handle_ = h;
#endif
    stream_ = stream;
#ifndef STRATA_SYCL_NO_ONEMKL
    note(DPCT_CHECK_ERROR(h->set_queue(strata::q_of(stream))),
         "cublasSetStream");
#endif
    // A fixed workspace so the handle never allocates on the way (and graphs could capture it later).
    const size_t ws = 32u << 20;
    /*
    DPCT1000: Error handling if-stmt was detected but could not be
    rewritten.
    */
    if (const dpct::err0 e =
            DPCT_CHECK_ERROR(workspace_ = (void *)sycl::malloc_device(
                                 ws, dpct::get_in_order_queue()));
        e != 0) {
        /*
        DPCT1009: SYCL reports errors using exceptions and does not use
        error codes. Please replace the "get_error_string_dummy(...)" with a
        real error-handling function.
        */
        /*
        DPCT1001: The statement could not be removed.
        */
        err = std::string("prefill gemm: workspace of 32 MiB: ") +
              dpct::get_error_string_dummy(e);
        return false;
    }
    /*
    DPCT1027: The call to cublasSetWorkspace was replaced with 0 because
    this functionality is redundant in SYCL.
    */
    note(0, "cublasSetWorkspace");
#ifndef STRATA_SYCL_NO_ONEMKL
    note(DPCT_CHECK_ERROR(h->set_math_mode(dpct::blas::math_mode::mm_default)),
         "cublasSetMathMode");
#endif
#if defined(__HIPCC__) && defined(STRATA_HIPBLASLT_AVAILABLE)
    hipblaslt_state_ = create_hipblaslt_state(workspace_, ws).release();
#endif
    if (scratch_elems > 0) {
        /*
        DPCT1000: Error handling if-stmt was detected but could not be
        rewritten.
        */
        if (const dpct::err0 e = DPCT_CHECK_ERROR(
                scratch_ = (uint16_t *)sycl::malloc_device(
                    (size_t)scratch_elems * 2, dpct::get_in_order_queue()));
            e != 0) {
            /*
            DPCT1001: The statement could not be removed.
            */
            err = "prefill gemm: dequant scratch of " +
                  std::to_string(scratch_elems * 2 >> 20) + " MiB: " +
                  /*
                  DPCT1009: SYCL reports errors using exceptions and does
                  not use error codes. Please replace the
                  "get_error_string_dummy(...)" with a real error-handling
                  function.
                  */
                  dpct::get_error_string_dummy(e);
            return false;
        }
    }
    scratch_elems_ = scratch_elems;
    return true;
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

#if !defined(__HIPCC__)
// ---- below sm_80: BF16 GEMMs without BF16 tensor cores (PR #655, #540, #395) ----------------------------------------
// Turing and Volta have no BF16 tensor cores: cublasGemmEx on CUDA_R_16BF inputs falls back to a SIMT fp32 kernel
// (magma_sgemmEx), a fifth of a 4K prompt on an RTX 2080 Ti (#655) and ~10% of a V100's prompt (#540).  BF16 -> FP16
// is exact for every value inside FP16's normal range (the 7-bit mantissa fits in 10 bits); weights and normalized
// activations sit there.  With the FP16 path, the weight is converted once per call and the activations in row
// slices, into the instance's own buffers, and the product runs as the FP16 GEMM (fp32 accumulate) on the tensor
// cores.  Finite values beyond FP16's range are clamped to +-65504 (#540) instead of becoming Inf.  A beta = 1
// product (STRATA_PREFILL_BF16X2's remainder, ~2^-9 of the original, deep in FP16's subnormal band) keeps cuBLAS.
//   Default: on for compute capability 7.0 - 7.4 (Volta: only the experimental STRATA_EXPERIMENTAL_SM60 build runs
//   there), OFF for 7.5 (RTX 20 in the ready-made engine: the sums round differently, so it is opt-in until it has
//   been gated).  STRATA_BF16_TC=1 / =0 turns it on / off on any 7.x card (=2, a test mode: on any card).
// Pascal (6.x) has no tensor cores and cuBLAS has no BF16 GEMM for it (#395, measured NOT_SUPPORTED on a P40): both
// operands are widened to fp32 by an exact shift and the product is cublasSgemm with the same fp32 accumulator.
namespace {
__dpct_inline__ void bf16_to_f16_kernel(const uint16_t *__restrict__ in,
                                        sycl::half *__restrict__ out,
                                        int64_t n) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int64_t i =
        (int64_t)item_ct1.get_group(2) * item_ct1.get_local_range(2) +
        item_ct1.get_local_id(2);
    if (i < n) {
        float f = sycl::bit_cast<float>((uint32_t)in[i] << 16);
        if (f > 65504.0f && !sycl::isinf(f)) f = 65504.0f;
        else if (f < -65504.0f && !sycl::isinf(f)) f = -65504.0f;
        out[i] = sycl::vec<float, 1>(f)
                     .convert<sycl::half, sycl::rounding_mode::rte>()[0];
    }
}
void bf16_to_f16(const uint16_t *in, uint16_t *out, int64_t n,
                 dpct::queue_ptr st) {
    if (n <= 0) return;
    {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};
        dpct::has_capability_or_fail(st->get_device(), {sycl::aspect::fp16});

        strata::kprof::kp(st, __FILE__, __func__, __LINE__)->template parallel_for<dpct_kernel_name<class bf16_to_f16_kernel_a0031a>>(
            sycl::nd_range<3>(sycl::range(1, 1, (unsigned)((n + 255) / 256)) *
                                  sycl::range(1, 1, 256),
                              sycl::range(1, 1, 256)),
            exp_props, [=](sycl::nd_item<3> item_ct1) {
                bf16_to_f16_kernel(in, reinterpret_cast<sycl::half *>(out), n);
            });
    }
}
#if defined(STRATA_EXPERIMENTAL_SM60)   // Pascal runs only the experimental build
__global__ void bf16_to_f32_kernel(const uint16_t* __restrict__ in, float* __restrict__ out, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __uint_as_float((uint32_t) in[i] << 16);
}
void bf16_to_f32(const uint16_t* in, float* out, int64_t n, cudaStream_t st) {
    if (n <= 0) return;
    bf16_to_f32_kernel<<<(unsigned) ((n + 255) / 256), 256, 0, st>>>(in, out, n);
}
#endif
// The current device's compute capability as 10 * major + minor, per device (a layer split can mix cards); 0: not
// known, read as "not an old card" so a failed query keeps the cuBLAS BF16 call.
int current_cc() try {
    static std::atomic<int> cc[64] = {};
    int dev = 0;
    /*
    DPCT1026: The call to cudaGetLastError was removed because this
    functionality is redundant in SYCL.
    */
    if (DPCT_CHECK_ERROR(dev = dpct::get_current_device_id()) != 0 || dev < 0 ||
        dev >= 64) {
        ; return 0;
    }
    int v = cc[dev].load(std::memory_order_relaxed);
    if (v == 0) {
        int major = 0, minor = 0;
        if (DPCT_CHECK_ERROR(
                major = dpct::get_device(dev).get_major_version()) != 0 ||
            DPCT_CHECK_ERROR(
                minor = dpct::get_device(dev).get_minor_version()) != 0) {
            /*
            DPCT1026: The call to cudaGetLastError was removed because this
            functionality is redundant in SYCL.
            */
            return 0;
        }
        v = 10 * major + minor;
        cc[dev].store(v, std::memory_order_relaxed);
    }
    return v;
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}
// 0: cuBLAS's BF16 GEMM, 1: through FP16 (tensor cores), 2: through FP32 (Pascal)
int bf16_path() {
    static const int forced = [] {
        const char* v = std::getenv("STRATA_BF16_TC");
        return v != nullptr && v[0] != '\0' ? std::atoi(v) : -1;
    }();
    const int cc = current_cc();
    if (forced == 2 && cc > 0) return 1;   // a test mode: the FP16 path on any card (gemm_bf16_parity on sm_80+)
    if (cc <= 0 || cc >= 80) return 0;
    if (cc < 70) return 2;
    if (forced >= 0) return forced != 0 ? 1 : 0;
    return cc < 75 ? 1 : 0;
}
bool grow(uint16_t *&p, int64_t &have,
          int64_t want) try { // `have`, `want`: 2-byte elements
    if (have >= want) return true;
    if (p) sycl::free(p, dpct::get_in_order_queue());
    p = nullptr;
    have = 0;
    /*
    DPCT1026: The call to cudaGetLastError was removed because this
    functionality is redundant in SYCL.
    */
    if (DPCT_CHECK_ERROR(p = (uint16_t *)sycl::malloc_device(
                             (size_t)want * 2, dpct::get_in_order_queue())) !=
        0) {
        ; p = nullptr; return false;
    }
    have = want;
    return true;
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}
constexpr int64_t kXSliceElems = 16ll << 20;   // 32 MiB of FP16 activations per slice (64 MiB as fp32)
}  // namespace
#endif
bool Gemm::bf16_hcd_exact(const uint16_t* X, int64_t ldx, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K) {
#if defined(__HIPCC__) && defined(STRATA_HIPBLASLT_AVAILABLE)
    static std::atomic<bool> told{false};
    if (!hipblaslt_state_ || N != 320 || K != 10240 || T < 1) {
        if (N == 320 && K == 10240 && !told.exchange(true))
            std::fprintf(stderr, "strata: STRATA_HCD_EXACT: no hipBLASLt tuning table is loaded, so the exact kernel has nothing to match: "
                                 "the hyper-connection down projection stays on hipBLAS\n");
        return false;
    }
    // The kernel copies hipBLASLt solution 1176 / 1177's summation order, which is only true of the library build the
    // table was calibrated with: take it only when the table makes hipBLASLt pick one of those two for this T.
    const int id = hipblaslt_solution_for(hipblaslt_state_, strata::prefill::hipblaslt::InputType::bf16, T, N, K, N, 0.0f);
    if (id != 1176 && id != 1177) {
        if (T >= 4096 && !told.exchange(true))   // (a short chunk may legitimately get another solution: not worth a line)
            std::fprintf(stderr, "strata: STRATA_HCD_EXACT: the tuning table gives the hyper-connection down projection (N 320, K 10240) "
                                 "solution %d at T %lld, not 1176 / 1177: hipBLASLt runs it (a changed table or library; "
                                 "tools/hip/gfx1151-hipblaslt-100401.txt is the one measured)\n",
                         id, (long long) T);
        return false;
    }
    return strata_pf_hcdown_exact_bf16(X, ldx, W, Y, T, N, K, stream_);
#else
    (void) X; (void) ldx; (void) W; (void) Y; (void) T; (void) N; (void) K;
    return false;
#endif
}


// ---------------------------------------------------------------------------------------------------------------
// CLEAN-6.0: oneMKL's bf16 GEMM is not repeatable on the Arc A750 for skinny shapes (measured: M=48,T=86,K=2560 and
// M=4,T=86,K=10240 give a different result on every launch; T below ~128-160 at those M and K; M<=64 at T=1..8).  The
// prompt path's ssm_alpha / ssm_beta (48 outputs) and hyper-connection inject (4 outputs) projections hit it in every
// GDN layer, so the GDN state, and with it every token after a small near-tie, changed from run to run.  Gemm::bf16
// runs outputs <= 64 on the fixed-order kernel below instead (repeatable, and 3-36x faster than oneMKL on the shapes tried, standalone).
// STRATA_SYCL_BF16_DET=0 gives the oneMKL call back (A/B and diagnosis).
// Deterministic bf16 x bf16 -> f32 skinny GEMM (CLEAN-6.0).  Y[t*ldy + n] (+)= sum_k W[n*K + k] * X[t*ldx + k]
// Fixed accumulation order: lane l of a 16-lane sub-group takes the k pairs 2l, 2l+32, 2l+64, ... in order (two fp32
// fused multiply-adds per pair), the 16 lane sums are then combined by the sub-group reduction (a fixed shuffle tree).
// No atomics, no split-K, no dependence on scheduling: the same bits on every run.  oneMKL's GEMM for these shapes is
// not repeatable on the Arc A750 (it accumulates the K split in an order that varies from launch to launch).
// K must be even; W rows 4-byte aligned (any bf16 tensor from the pack is).
namespace strata_bf16_det {
constexpr int kLanes = 16, kSgPerWg = 4, kOut = 4;
inline float bf16lo(uint32_t u) { return sycl::bit_cast<float>(u << 16); }
inline float bf16hi(uint32_t u) { return sycl::bit_cast<float>(u & 0xFFFF0000u); }
// Adjacent prompt rows share weight loads for skinny projections.
// Each dot retains the lane assignment, FP32 FMA order and subgroup reduction.
template<int Outputs, int Inner, int Rows, int Cols, bool FullTiles = false>
void bmg_skinny_projection(sycl::queue& q, const uint16_t* x, int64_t ldx, const uint16_t* w,
                    float* y, int64_t tokens, int64_t ldy, float beta) {
    static_assert(Outputs % Cols == 0);
    constexpr int output_tiles = Outputs / Cols;
    const size_t subgroups = size_t((tokens + Rows - 1) / Rows) * output_tiles;
    const size_t groups = (subgroups + kSgPerWg - 1) / kSgPerWg;
    q.parallel_for(sycl::nd_range<1>(groups * kSgPerWg * kLanes, kSgPerWg * kLanes),
                   [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
        const auto sg = it.get_sub_group();
        const size_t group = it.get_group(0) * kSgPerWg + sg.get_group_linear_id();
        if constexpr (!FullTiles) { if (group >= subgroups) return; }
        const size_t token = group / output_tiles * Rows;
        const int out = int(group % output_tiles) * Cols;
        const int lane = sg.get_local_linear_id();
        float sum[Rows][Cols] = {};
        for (int k = lane; k < Inner / 2; k += kLanes) {
            uint32_t weights[Cols];
#pragma unroll
            for (int o = 0; o < Cols; ++o)
                weights[o] = reinterpret_cast<const uint32_t*>(w + (out + o) * Inner)[k];
#pragma unroll
            for (int r = 0; r < Rows; ++r) {
                const size_t row = FullTiles ? token + r : sycl::min(token + r, size_t(tokens - 1));
                const auto input = reinterpret_cast<const uint32_t*>(x + row * ldx)[k];
#pragma unroll
                for (int o = 0; o < Cols; ++o) {
                    sum[r][o] = sycl::fma(bf16lo(weights[o]), bf16lo(input), sum[r][o]);
                    sum[r][o] = sycl::fma(bf16hi(weights[o]), bf16hi(input), sum[r][o]);
                }
            }
        }
#pragma unroll
        for (int r = 0; r < Rows; ++r) {
#pragma unroll
            for (int o = 0; o < Cols; ++o) {
                const float value = sycl::reduce_over_group(sg, sum[r][o], sycl::plus<float>());
                if (lane == 0 && (FullTiles || token + r < size_t(tokens))) {
                    auto& dst = y[(token + r) * ldy + out + o];
                    dst = beta == 0.0f ? value : sycl::fma(beta, dst, value);
                }
            }
        }
    });
}
void bmg_gdn_projection(sycl::queue& q, const uint16_t* x, int64_t ldx, const uint16_t* w,
                        float* y, int64_t tokens, int64_t ldy) {
    constexpr int outputs = strata::core::kCompiledGeometry.ssm_v_heads;
    constexpr int inner = strata::core::kCompiledGeometry.n_embd;
    bmg_skinny_projection<(outputs > 0 && outputs % 4 == 0 ? outputs : 48),
                          (inner > 0 && inner % 32 == 0 ? inner : 2560), 4, 4, true>(q, x, ldx, w, y, tokens, ldy, 0.0f);
}
void gemm(sycl::queue& q, const uint16_t* X, int64_t ldx, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K,
                 int64_t ldy, float beta) {
    constexpr int Rows = 4;
    const int64_t nblk = (N + kOut - 1) / kOut;
    const int64_t tblk = (T + Rows - 1) / Rows;
    const int64_t total_sg = tblk * nblk;
    const int64_t wgs = (total_sg + kSgPerWg - 1) / kSgPerWg;
    q.parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t)(wgs * kSgPerWg * kLanes)), sycl::range<1>(kSgPerWg * kLanes)),
                   [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
        const sycl::sub_group sg = it.get_sub_group();
        const int64_t id = (int64_t) it.get_group(0) * kSgPerWg + (int64_t) sg.get_group_linear_id();
        if (id >= total_sg) return;   // (whole sub-group: uniform)
        const int64_t t0 = (id / nblk) * Rows, n0 = (id % nblk) * kOut;
        const int64_t nr = std::min<int64_t>(Rows, T - t0);
        const uint32_t* xr[Rows];
#pragma unroll
        for (int r = 0; r < Rows; ++r) xr[r] = reinterpret_cast<const uint32_t*>(X + (t0 + (r < nr ? r : 0)) * ldx);
        const uint32_t* wr[kOut];
        float acc[Rows][kOut];
#pragma unroll
        for (int o = 0; o < kOut; ++o) wr[o] = reinterpret_cast<const uint32_t*>(W + (n0 + (o < N - n0 ? o : 0)) * K);
#pragma unroll
        for (int r = 0; r < Rows; ++r)
#pragma unroll
            for (int o = 0; o < kOut; ++o) acc[r][o] = 0.0f;
        const int lane = (int) sg.get_local_linear_id();
        for (int64_t k2 = lane; k2 < K / 2; k2 += kLanes) {
            float wlo[kOut], whi[kOut];
#pragma unroll
            for (int o = 0; o < kOut; ++o) {
                const uint32_t wv = wr[o][k2];
                wlo[o] = bf16lo(wv);
                whi[o] = bf16hi(wv);
            }
#pragma unroll
            for (int r = 0; r < Rows; ++r) {
                const uint32_t xv = xr[r][k2];
                const float x0 = bf16lo(xv), x1 = bf16hi(xv);
#pragma unroll
                for (int o = 0; o < kOut; ++o) {
                    acc[r][o] = sycl::fma(wlo[o], x0, acc[r][o]);
                    acc[r][o] = sycl::fma(whi[o], x1, acc[r][o]);
                }
            }
        }
#pragma unroll
        for (int r = 0; r < Rows; ++r) {
            if (r >= nr) break;
#pragma unroll
            for (int o = 0; o < kOut; ++o) {
                const float s = sycl::reduce_over_group(sg, acc[r][o], sycl::plus<float>());
                if (lane == 0 && n0 + o < N) {
                    float* y = Y + (t0 + r) * ldy + n0 + o;
                    *y = beta == 0.0f ? s : sycl::fma(beta, *y, s);
                }
            }
        }
    });
}
}  // namespace strata_bf16_det

namespace {
// oneMKL's GEMM reads the last, partial tile of an operand from the wrong place when it lies more than 4 GiB into its
// allocation (Arc A770, oneMKL 2026.1: a BF16 B placed past 4 GiB of a 10.5 GiB allocation gave its last 21 columns
// wrong, and none below 4 GiB).  The prompt path borrows the top of the ~10 GiB expert cache for its buffers, so its
// GEMMs met this and the prompt came out non-finite / garbage.  An operand past 4 GiB is copied into a scratch buffer
// of the queue's own - a fresh allocation, so at offset 0 - and the GEMM runs on that.  Returns false, so the caller
// runs the direct GEMM, when neither operand needs staging (the common, correct case).
uint8_t* gemm_stage(size_t need, sycl::queue& q) {
    static thread_local uint8_t* p = nullptr;
    static thread_local size_t cap = 0;
    if (need > cap) {
        if (p != nullptr) {
            q.wait();   // the queue is in-order but asynchronous: a previous staged GEMM may still read p
            sycl::free(p, q);
        }
        p = (uint8_t*) sycl::malloc_device(need, q);
        cap = p != nullptr ? need : 0;
    }
    return p;
}

// One dense GEMM, Y[t][n] = alpha * sum_k X[t][k] W[n][k] + beta Y[t][n] (the column-major call Y^T = W^T X).  oneMKL where this
// build has it (STRATA_DENSE_XMX=1 takes the engine's own XMX kernel instead, for A/B runs); without oneMKL
// (STRATA_SYCL_NO_ONEMKL, the Windows build) the own kernel always.
enum class GemmDt { f16, bf16 };
#ifndef STRATA_SYCL_NO_ONEMKL
void transpose_prompt_f16(sycl::queue& q, const uint16_t* source, uint16_t* dst, int n, int k) {
    constexpr int tile_size = 32, work_item_rows = 8;
    strata::kprof::kp(&q, __FILE__, __func__, __LINE__)->submit([&](sycl::handler& h) {
        sycl::local_accessor<uint16_t, 2> tile(sycl::range<2>(tile_size, tile_size + 1), h);
        h.parallel_for(sycl::nd_range<2>{{size_t(n / tile_size * work_item_rows), size_t(k)},
                                         {work_item_rows, tile_size}},
            [=](sycl::nd_item<2> item) {
                const int row = item.get_group(0) * tile_size;
                const int col = item.get_group(1) * tile_size;
                const int y = item.get_local_id(0), x = item.get_local_id(1);
#pragma unroll
                for (int dy = 0; dy < tile_size; dy += work_item_rows)
                    tile[y + dy][x] = source[(row + y + dy) * k + col + x];
                item.barrier(sycl::access::fence_space::local_space);
#pragma unroll
                for (int dy = 0; dy < tile_size; dy += work_item_rows)
                    dst[(col + y + dy) * n + row + x] = tile[x][y + dy];
            });
    });
}
#endif

inline void gemm_run(const Gemm& gemm, sycl::queue& q, void* handle, GemmDt dt, const uint16_t* W, int64_t lda, const uint16_t* X, int64_t ldx,
                     float* Y, int64_t ldy, int64_t N, int64_t T, int64_t K, float alpha, float beta,
                     bool prepared_f16 = false) {
#ifndef STRATA_SYCL_NO_ONEMKL
    static const bool own = [] { const char* v = std::getenv("STRATA_DENSE_XMX"); return v && v[0] == '1'; }();
    if (!own) {
        const auto lt = dt == GemmDt::bf16 ? dpct::library_data_t::real_bfloat16 : dpct::library_data_t::real_half;
        // oneMKL selects the K reduction from the matrix shape. Keep the Qwen4
        // reference row count for each product, including the final partial panel.
        const auto prefix = qwen4_bmg::PromptPanelScope::first_rows(gemm, T);
        const bool panelled = prefix.has_value() && T > qwen4_bmg::prompt_panel_rows && qwen4_bmg::supported(q.get_device());
        const int64_t first = prefix.value_or(0);
        // This wide product uses the same K reduction across full panels and
        // the joined 256-row PLE prefix. Keep small tails on their original
        // GEMM shape, where oneMKL may partition K differently.
        const bool merge_qkv = panelled && prepared_f16 && beta == 0.0f && N == 8192 && K == 2048 &&
                               lda == K && ldx == K && ldy == N && T <= 4096 &&
                               (first == 0 || (first == 256 && T >= 768));
        // Amortize one transpose over the long prompt's output-projection
        // panels. Reuse the dequantization scratch and keep the original
        // weights available for oneMKL's short-panel K partition.
        const bool repack_output = panelled && prepared_f16 && beta == 0.0f && N == 2048 && K == 4096 &&
                                   lda == K && ldx == K && ldy == N && T >= 2048 &&
                                   gemm.scratch_elems() >= N * K && gemm.scratch() != W;
        if (repack_output) transpose_prompt_f16(q, W, gemm.scratch(), int(N), int(K));
        const int64_t tail = (T - first) % qwen4_bmg::prompt_panel_rows;
        const int64_t merge_end = tail <= 128 ? T - tail : T;
        for (int64_t row = 0; row < T;) {
            const int64_t end = merge_qkv ? (row == 0 ? merge_end : T)
                : (panelled ? std::min(T, qwen4_bmg::next_prompt_panel(row, first)) : T);
            const int rows = int(end - row);
            const bool transposed = repack_output && rows > 128;
            constexpr auto nt = oneapi::mkl::transpose::nontrans;
            const auto op_w = transposed ? nt : oneapi::mkl::transpose::trans;
            dpct::blas::gemm((dpct::blas::descriptor_ptr) handle, op_w, nt,
                             (int) N, rows, (int) K, &alpha, transposed ? gemm.scratch() : W, lt,
                             (int) (transposed ? N : lda), X + row * ldx, lt, (int) ldx,
                             &beta, Y + row * ldy, dpct::library_data_t::real_float, (int) ldy, dpct::compute_type::f32);
            row = end;
        }
        return;
    }
#else
    (void) handle;
#endif
    strata::prefill::xmxd::gemm_tn(q, dt == GemmDt::bf16 ? strata::prefill::xmxd::Elem::bf16 : strata::prefill::xmxd::Elem::f16,
                                   W, lda, X, ldx, Y, ldy, N, T, K, alpha, beta);
}
inline bool staged_gemm(const Gemm& gemm, sycl::queue& q, void* handle, const uint16_t* W, int lda, const uint16_t* X, int ldb,
                        GemmDt dt, int64_t N, int64_t T, int64_t K, float alpha, float beta,
                        float* Y, int64_t ldy) {
    // STRATA_SYCL_GEMM_NO_STAGE: the tests' negative control.  0.1.43: not on Battlemage either (the A770 oneMKL bug above did not
    // show on a B70: 4K and 49K prompts, operands at 18 GiB into the cache arena, first-token logits byte-identical with and
    // without staging; the 10 MB copy per expert was ~10% of a prompt).  STRATA_SYCL_GEMM_STAGE=1 stages there as before.
    static const bool no_stage = std::getenv("STRATA_SYCL_GEMM_NO_STAGE") != nullptr ||
        (strata::intel_gpu_gen(q.get_device()) == strata::IntelGpuGen::Battlemage && !(std::getenv("STRATA_SYCL_GEMM_STAGE") && std::getenv("STRATA_SYCL_GEMM_STAGE")[0] == '1'));
    constexpr size_t k4G = 4ull << 30;
    const size_t es = 2;
    const size_t w_bytes = (size_t) lda * (size_t) N * es;   // W stored K x N, col-major (lda = K)
    const size_t x_bytes = (size_t) ldb * (size_t) T * es;   // X stored ldb x T
    const bool far_w = strata::device_offset_end(W, w_bytes) > k4G;
    const bool far_x = strata::device_offset_end(X, x_bytes) > k4G;
    if (no_stage || (!far_w && !far_x)) return false;
    uint8_t* s = gemm_stage(w_bytes + x_bytes, q);
    if (s == nullptr) {
        std::fprintf(stderr, "strata: WARNING: a GEMM operand lies past 4 GiB and the %zu MiB staging buffer could not be "
                             "allocated; the GEMM runs directly and may be wrong on this card\n",
                     (w_bytes + x_bytes) >> 20);
        return false;
    }
    uint8_t* sw = s;
    uint8_t* sx = s + w_bytes;
    if (far_w) q.memcpy(sw, W, w_bytes);
    if (far_x) q.memcpy(sx, X, x_bytes);
    const uint16_t* Wu = far_w ? (const uint16_t*) sw : W;
    const uint16_t* Xu = far_x ? (const uint16_t*) sx : X;
    ck(DPCT_CHECK_ERROR(gemm_run(gemm, q, handle, dt, Wu, lda, Xu, ldb, Y, ldy, N, T, K, alpha, beta)),
       "cublasGemmEx (staged)");
    return true;
}
}  // namespace

// (#2091, CUDA Turing only) no FP16 activation image on this backend
bool Gemm::bf16_converts_x() const { return false; }

void Gemm::bf16(const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy,
                float beta, int64_t ldx, bool /*x_f16*/) {
    if (T <= 0 || N <= 0) return;
    strata::kprof::Section kp_sec(strata::q_of(stream_), strata::kprof::enabled() ? "gemm bf16 N=" + std::to_string((long long) N) + " K=" + std::to_string((long long) K) : std::string());
    if (ldy <= 0) ldy = N;
    if (ldx <= K) ldx = 0;
#ifdef STRATA_USE_HIP
    // #313 (opt-in STRATA_WMMA_GEMM=1; STRATA_WMMA_BF16=0 excludes bf16): RDNA3 / RDNA3.5 WMMA dense GEMM, before
    // hipBLASLt; it returns false for shapes it does not take (and off gfx11) and this falls through
    static const bool wmma_on = [] { const char* v = std::getenv("STRATA_WMMA_GEMM"); return v && v[0] != 0 && v[0] != '0'; }();
    static const bool bf16_on = [] { const char* v = std::getenv("STRATA_WMMA_BF16"); return !v || (v[0] != 0 && v[0] != '0'); }();
    if (wmma_on && bf16_on && ldx == 0 && T >= 16 && (beta == 0.0f || beta == 1.0f) &&
        strata_wmma_gemm_bf16(X, W, Y, T, N, K, ldy, beta, stream_)) {
        return;
    }
#endif
#if defined(__HIPCC__)
    if (f16_io_) {   // X is the FP16 image (set_act_f16); W goes through the dequantization scratch as FP16
        // the only accumulating BF16 product is the BF16X2 low part, which bf16x2_mode() turns off with this path
        if (beta != 0.0f) { std::fprintf(stderr, "prefill gemm: an accumulating BF16 GEMM on the FP16 prompt path\n"); std::exit(1); }
        const int64_t rows = std::min<int64_t>(N, scratch_elems_ / K);
        if (rows <= 0) { std::fprintf(stderr, "prefill gemm: scratch too small for K=%lld\n", (long long) K); std::exit(1); }
        for (int64_t r0 = 0; r0 < N; r0 += rows) {
            const int64_t n = std::min(rows, N - r0);
            bf16_to_f16_rows<<<1024, 256, 0, (cudaStream_t) stream_>>>(W + r0 * K, (__half*) scratch_, n * K);
            f16_inplace(X, scratch_, Y + r0, T, n, K, ldy);
        }
        return;
    }
#endif
    workload_trace::Scope trace("gemm.bf16_to_f32", stream_, T, N, K, ldx ? ldx : K, ldy);
    const float alpha = 1.0f;
    {   // CLEAN-6.0: the repeatable path for skinny outputs (see strata_bf16_det).
        // When built without oneMKL on Battlemage, our ESIMD XMX GEMM is already deterministic (fixed K order)
        // and faster than strata_bf16_det for N >= 16 (e.g. GDN alpha/beta N=48); keep strata_bf16_det for N < 16 (e.g. hc inject N=4).
        static const int det_mode = [] { const char* v = std::getenv("STRATA_SYCL_BF16_DET"); return v == nullptr || v[0] == 0 ? 1 : std::atoi(v); }();
        const int64_t xs = ldx ? ldx : K;
        auto& queue = *strata::q_of(stream_);
#ifdef STRATA_SYCL_NO_ONEMKL
        const bool esimd_det_ok = det_mode == 1 &&
            strata::intel_gpu_gen(queue.get_device()) == strata::IntelGpuGen::Battlemage &&
            N >= 16 && T >= 32 && (K % 16) == 0 && (ldy % 4) == 0 &&
            (reinterpret_cast<uintptr_t>(X) & 63u) == 0 && (reinterpret_cast<uintptr_t>(W) & 63u) == 0 &&
            (reinterpret_cast<uintptr_t>(Y) & 63u) == 0;
#else
        const bool esimd_det_ok = false;
#endif
        if (!esimd_det_ok && det_mode != 0 && (K & 1) == 0 && (xs & 1) == 0 && N <= (det_mode == 2 ? (int64_t) 1 << 30 : (int64_t) 64) &&
            (reinterpret_cast<uintptr_t>(X) & 3u) == 0 && (reinterpret_cast<uintptr_t>(W) & 3u) == 0) {
            constexpr int64_t kGdnOut = strata::core::kCompiledGeometry.ssm_v_heads;
            constexpr int64_t kGdnIn  = strata::core::kCompiledGeometry.n_embd;
            if (kGdnOut > 0 && kGdnOut % 4 == 0 && kGdnIn % 32 == 0 &&
                N == kGdnOut && K == kGdnIn && ldy == 2 * kGdnOut && beta == 0.0f && T % 4 == 0 && use_bmg_gdn_tiles(queue, T))
                strata_bf16_det::bmg_gdn_projection(queue, X, xs, W, Y, T, ldy);
            else if (K == 2048 && (N == 32 || N == 1) && T >= 512 &&
                     qwen4_bmg::PromptPanelScope::first_rows(*this, T).has_value() &&
                     qwen4_bmg::supported(queue.get_device())) {
                if (N == 32)
                    strata_bf16_det::bmg_skinny_projection<32, 2048, 8, 4>(queue, X, xs, W, Y, T, ldy, beta);
                else
                    strata_bf16_det::bmg_skinny_projection<1, 2048, 2, 1>(queue, X, xs, W, Y, T, ldy, beta);
            } else
                strata_bf16_det::gemm(queue, X, xs, W, Y, T, N, K, ldy, beta);
            return;
        }
    }
#if defined(__HIPCC__) && defined(STRATA_HIPBLASLT_AVAILABLE)
    if (try_hipblaslt(hipblaslt_state_, strata::prefill::hipblaslt::InputType::bf16, X, W, Y, T, N, K, ldy,
                      beta, stream_, ldx)) {
        STRATA_ABSORB_HIPBLAS_STICKY("hipBLASLt bf16");
        return;
    }
#endif
#if !defined(__HIPCC__)
    if (const int path = K > 0 ? bf16_path() : 0; path == 1 && N > 1 && beta == 0.0f) {
        // a single output row stays cuBLAS's GEMV, faster than the conversions; beta = 1: see above
        const int64_t x_rows = std::max<int64_t>(1, std::min<int64_t>(T, kXSliceElems / K));
        if (grow(tc_w_, tc_w_elems_, N * K) && grow(tc_x_, tc_x_elems_, x_rows * K)) {
            bf16_to_f16(W, tc_w_, N * K, strata::q_of(stream_));
            for (int64_t t0 = 0; t0 < T; t0 += x_rows) {
                const int64_t n = std::min<int64_t>(x_rows, T - t0);
                bf16_to_f16(X + t0 * K, tc_x_, n * K, strata::q_of(stream_));
                f16(tc_x_, tc_w_, Y + t0 * ldy, n, N, K, ldy, beta);
            }
            return;
        }
    }
#if defined(STRATA_EXPERIMENTAL_SM60)
    else if (path == 2) {
        // Pascal: fp32 copies (2 elements of the 2-byte buffers each).  Every tile is a disjoint block of Y, so each
        // gets the caller's beta.
        const int64_t x_rows = std::max<int64_t>(1, std::min<int64_t>(T, kXSliceElems / K));
        if (grow(tc_w_, tc_w_elems_, 2 * N * K) && grow(tc_x_, tc_x_elems_, 2 * x_rows * K)) {
            float* const wf = reinterpret_cast<float*>(tc_w_);
            float* const xf = reinterpret_cast<float*>(tc_x_);
            bf16_to_f32(W, wf, N * K, (cudaStream_t) stream_);
            for (int64_t t0 = 0; t0 < T; t0 += x_rows) {
                const int64_t n = std::min<int64_t>(x_rows, T - t0);
                bf16_to_f32(X + t0 * K, xf, n * K, (cudaStream_t) stream_);
                ck(cublasSgemm((cublasHandle_t) handle_, CUBLAS_OP_T, CUBLAS_OP_N, (int) N, (int) n, (int) K, &alpha,
                               wf, (int) K, xf, (int) K, &beta, Y + t0 * ldy, (int) ldy),
                   "cublasSgemm (bf16 on Pascal)");
            }
            return;
        }
    }
#endif
#endif
    if (staged_gemm(*this, *strata::q_of(stream_), handle_, W, (int) K, X, (int) (ldx ? ldx : K), GemmDt::bf16, N, T, K,
                    alpha, beta, Y, ldy))
        return;
    // Column-major view: Y^T[N, T] = W[N, K] (stored K x N col-major, transposed) . X^T[K, T].
    ck(DPCT_CHECK_ERROR(gemm_run(*this, *strata::q_of(stream_), handle_, GemmDt::bf16, W, K, X, ldx ? ldx : K, Y, ldy, N, T, K, alpha, beta)),
       "cublasGemmEx");
    STRATA_ABSORB_HIPBLAS_STICKY("cublasGemmEx");
}

void Gemm::f16(const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy,
               float beta) {
    if (T <= 0 || N <= 0) return;
    strata::kprof::Section kp_sec(strata::q_of(stream_), strata::kprof::enabled() ? "gemm f16 N=" + std::to_string((long long) N) + " K=" + std::to_string((long long) K) : std::string());
    if (ldy <= 0) ldy = N;
#ifdef STRATA_USE_HIP
    // #313 (opt-in STRATA_WMMA_GEMM=1): RDNA3 / RDNA3.5 WMMA dense GEMM, before hipBLASLt (falls through when false)
    static const bool wmma_on = [] { const char* v = std::getenv("STRATA_WMMA_GEMM"); return v && v[0] != 0 && v[0] != '0'; }();
    static const bool pf_on = [] { const char* v = std::getenv("STRATA_PF_GEMM"); return v && v[0] == '1'; }();
    static const int64_t pf_min_t = [] { const char* v = std::getenv("STRATA_PF_SWITCH_MIN_T"); return v ? (int64_t) std::atoll(v) : (int64_t) 0; }();
    if (pf_on && T >= pf_min_t && strata_pf_gemm_f16(X, W, Y, T, N, K, ldy, beta, stream_)) return;   // S23: opt-in
    if (wmma_on && T >= 16 && (beta == 0.0f || beta == 1.0f) &&
        strata_wmma_gemm_f16(X, W, Y, T, N, K, ldy, beta, stream_)) {
        return;
    }
#endif
#if defined(__HIPCC__)
    if (f16_io_ && beta == 0.0f) { f16_inplace(X, W, Y, T, N, K, ldy); return; }
#endif
    workload_trace::Scope trace("gemm.f16_to_f32", stream_, T, N, K, K, ldy);
    const float alpha = 1.0f;
#if defined(__HIPCC__) && defined(STRATA_HIPBLASLT_AVAILABLE)
    if (try_hipblaslt(hipblaslt_state_, strata::prefill::hipblaslt::InputType::f16, X, W, Y, T, N, K, ldy,
                      beta, stream_)) {
        STRATA_ABSORB_HIPBLAS_STICKY("hipBLASLt f16");
        return;
    }
#endif
    if (staged_gemm(*this, *strata::q_of(stream_), handle_, W, (int) K, X, (int) K, GemmDt::f16, N, T, K, alpha, beta, Y, ldy))
        return;
    ck(DPCT_CHECK_ERROR(gemm_run(*this, *strata::q_of(stream_), handle_, GemmDt::f16, W, K, X, K, Y, ldy, N, T, K, alpha, beta)),
       "cublasGemmEx f16");
    STRATA_ABSORB_HIPBLAS_STICKY("cublasGemmEx f16");
}

#if defined(STRATA_PREFILL_MMQ) && defined(__HIPCC__)
bool Gemm::native_mmq(const uint16_t* X, int type, const void* W, float* Y, int64_t T, int64_t N, int64_t K,
                      int64_t ldy) {
    namespace mmq = strata::prefill::mmq;
    constexpr int64_t kRows = 1024, kMaxK = 8192;
    static const bool enabled = [] {
        const char* e = std::getenv("STRATA_DENSE_MMQ");
        return e && e[0] == '1';
    }();
    if (!enabled || mmq_failed_ || !mmq::built() || !mmq::fits(type, N)) return false;
    // K must be a multiple of 256: llama.cpp's MMQ loads the weights in 256-value K chunks, and the
    // chunk past a partial row reads past the row (the next row's bytes - or, for the last weight
    // row, bytes past the tensor, which no caller guarantees to be zeros). The MoE path is safe
    // because its gather buffers carry a zeroed tail; a dense tensor is passed as-is, so a K that
    // is not a full chunk multiple (e.g. the 640-value shared-expert down: 20 blocks of 32) stays on
    // the dequantize + cuBLAS path.
    if (K > kMaxK || K % 256 != 0) return false;
    int64_t R = scratch_elems_ / (2 * K);   // FP32 activations for a chunk fit in the FP16 dequant scratch
    if (R > kRows) R = kRows;
    if (R > T) R = T;
    if (R < 1) return false;
    if (ldy <= 0) ldy = N;

    const auto up = [](size_t v) { return (v + 255) & ~(size_t) 255; };
    const size_t ident_off = up(mmq::q8_bytes(kRows, kMaxK));
    const size_t bounds_off = ident_off + up((size_t) kRows * 4);
    if (!mmq_buf_) {
        if (cudaMalloc(&mmq_buf_, bounds_off + 256) != cudaSuccess) {
            cudaGetLastError();
            mmq_failed_ = true;
            return false;
        }
        mmq_ctx_ = new mmq::Context();
        mmq::iota((int32_t*) ((uint8_t*) mmq_buf_ + ident_off), kRows, stream_);
        std::fprintf(stderr, "prefill gemm: dense MMQ on (STRATA_DENSE_MMQ=1)\n");
    }
    void* xq = mmq_buf_;
    const int32_t* ident = (const int32_t*) ((uint8_t*) mmq_buf_ + ident_off);
    int32_t* bounds = (int32_t*) ((uint8_t*) mmq_buf_ + bounds_off);
    float* xf = (float*) scratch_;
    auto* ctx = static_cast<mmq::Context*>(mmq_ctx_);

    for (int64_t r0 = 0; r0 < T; r0 += R) {
        const int64_t rows = (T - r0 < R) ? T - r0 : R;
        mmq::f16_to_f32(X + r0 * K, xf, rows * K, stream_);
        mmq::quantize(xf, nullptr, xq, type, K, K, rows, stream_);
        mmq::set_bounds(bounds, (int32_t) rows, stream_);
        mmq::Product p;
        p.w = W;
        p.type = type;
        p.w_rows = N;
        p.w_cols = K;
        p.expert_bytes = mmq::matrix_bytes(type, N, K);
        p.n = 1;
        p.xq = xq;
        p.bounds = bounds;
        p.ids = ident;
        p.total_rows = rows;
        p.max_rows = rows;
        p.dst = Y + r0 * ldy;
        p.ld_dst = ldy;
        ctx->run(p, stream_);
    }
    return true;
}
#endif
void Gemm::f16_inplace(const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy) {
#if defined(__HIPCC__)
    const float one = 1.0f, zero = 0.0f;
    ck(cublasGemmEx((cublasHandle_t) handle_, CUBLAS_OP_T, CUBLAS_OP_N, (int) N, (int) T, (int) K, &one, W, CUDA_R_16F,
                    (int) K, X, CUDA_R_16F, (int) K, &zero, Y, CUDA_R_16F, (int) (2 * ldy), CUBLAS_COMPUTE_32F,
                    CUBLAS_GEMM_DEFAULT),
       "cublasGemmEx f16 out");
    static const bool dbg_nan = std::getenv("STRATA_DBG_NAN") != nullptr;
    widen_rows_f16<<<(unsigned) T, 256, 0, (cudaStream_t) stream_>>>(Y, N, ldy, dbg_nan ? 1 : 0);
    if (dbg_nan) {   // debug only: a sync per GEMM
        unsigned long long bad = 0, zero_count = 0;
        (void) hipStreamSynchronize((hipStream_t) stream_);
        if (hipMemcpyFromSymbol(&bad, HIP_SYMBOL(g_f16_nonfinite), sizeof bad) == hipSuccess && bad != 0) {
            std::fprintf(stderr, "strata prefill: STRATA_DBG_NAN: %llu non-finite FP16 GEMM outputs (T=%lld N=%lld K=%lld; FP16 ends at 65504)%s",
                         bad, (long long) T, (long long) N, (long long) K, "\n");
            (void) hipMemcpyToSymbol(HIP_SYMBOL(g_f16_nonfinite), &zero_count, sizeof zero_count);
        }
    }
#else
    (void) X; (void) W; (void) Y; (void) T; (void) N; (void) K; (void) ldy;
#endif
}

void Gemm::native(const uint16_t* X, int ggml_type, const void* W_blocks, float* Y, int64_t T, int64_t N, int64_t K,
                  int64_t ldy, float beta, int64_t ldx, const uint16_t* /*X_bf16*/) {   // X_bf16: an optional BF16 copy of X for the R9700 HIP path; X is always valid
    if (T <= 0 || N <= 0) return;
    if (ldy <= 0) ldy = N;
    if (ldx <= 0) ldx = K;
    if (beta == 0.0f && ldx == K && ldy == N && T >= 64 &&
        strata::kernels::qwen4_xe2_w3_try_iq_gemm_f16(ggml_type, static_cast<const uint8_t*>(W_blocks),
                                                      X, Y, (int) T, (int) N, (int) K, stream_)) {
        return;
    }
    auto multiply = [&](int64_t first, int64_t n, float* out) {
        const uint16_t* weights = scratch_;
        if (ggml_type == 1) {
            weights = static_cast<const uint16_t*>(W_blocks) + first * K;
        } else {
            strata::kernels::dequant_f16(ggml_type, W_blocks, first, n, K, scratch_, stream_);
        }
        workload_trace::Scope trace("gemm.native_f16_to_f32", stream_, T, n, K, ldx, ldy, ggml_type);
        const float alpha = 1.0f;
        // Same oneMKL operand rule as bf16() / f16(): a borrowed prompt buffer can sit past 4 GiB in the
        // expert-cache arena, where oneMKL misreads the last partial tile (Arc A770). Stage such operands.
        if (!staged_gemm(*this, *strata::q_of(stream_), handle_, weights, (int) K, X, (int) ldx, GemmDt::f16,
                         n, T, K, alpha, beta, out, ldy))
            ck(DPCT_CHECK_ERROR(gemm_run(*this, *strata::q_of(stream_), handle_, GemmDt::f16, weights, K, X, ldx,
                                        out, ldy, n, T, K, alpha, beta, ggml_type == 1)),
               "cublasGemmEx native");
    };
    if (N * K > scratch_elems_) {
        // Too large for the scratch at once: in row slices.
        const int64_t rows = scratch_elems_ / K;
        if (rows <= 0) { std::fprintf(stderr, "prefill gemm: scratch too small for K=%lld\n", (long long) K); std::exit(1); }
        if (ldy <= 0) ldy = N;
        for (int64_t r0 = 0; r0 < N; r0 += rows) {
            const int64_t n = (N - r0 < rows) ? N - r0 : rows;
            multiply(r0, n, Y + r0);
        }
        return;
    }
    multiply(0, N, Y);
}

}  // namespace strata::prefill
