#include "strata/xing4_gguf/moe_gpu.hpp"

#include "strata/xing4_gguf/mat.hpp"
#include "strata/xing4_gguf/own.hpp"
#include "strata/xing4_gguf/own_decode.hpp"
#include "strata/xing4_gguf/prefill_moe.hpp"

#if !defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_USE_HIP)
#include "strata/prefill/moe_fused.hpp"
#include "strata/prefill/moe_fused_xing4.hpp"
#endif

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>
#include <stdexcept>
#include <string>

#if defined(__HIP_PLATFORM_AMD__) || defined(STRATA_USE_HIP)
#include <hip/hip_runtime.h>
#else
#include <cuda_runtime.h>
#endif

namespace strata::xing4_0 {
namespace {

using namespace strata::xing4_0::own;

std::size_t align16(std::size_t n) { return (n + 15u) & ~std::size_t(15u); }

/// STRATA_XING4_MOE_MMQ: send the routed experts through the prompt GEMM (`latent_moe_experts_mmq`), which sorts the
/// (token, picked expert) rows by expert and reads each expert once per chunk instead of once per row.  The standard
/// MoE has always used the per-row grouped matvec; keep that as the default until the batched path has its own parity
/// evidence.  The same variable also gates the older latent path in prefill_moe.cu; this gate is deliberately off when
/// it is unset so the switch is opt-in for the standard MoE only.
bool standard_moe_mmq_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_XING4_MOE_MMQ");
        return v != nullptr && *v != '\0' && *v != '0';
    }();
    return on;
}

/// STRATA_XING4_MOE_FUSED: the prompt's routed experts on the fused int8 tensor-core kernels of the Xing4 copy of
/// moe_fused_iq.cu (src/prefill/moe_fused_iq_xing4.cu).  Needs the Turing set there (STRATA_PF_FUSED_SM75=1 and
/// STRATA_PF_FUSED=1) and the prompt arena in its per-expert blob layout (forward.cu packs it only when this
/// variable is set).  Opt-in.
bool standard_moe_fused_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_XING4_MOE_FUSED");
        return v != nullptr && *v != '\0' && *v != '0';
    }();
    return on;
}

/// STRATA_XING4_SHARED_FUSED: run the one shared expert through the same IQ4_XS fused prompt kernels as the routed
/// experts.  Independent of STRATA_XING4_MOE_FUSED so the shared path can be measured and rolled back on its own.
bool standard_moe_shared_fused_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_XING4_SHARED_FUSED");
        return v != nullptr && *v != '\0' && *v != '0';
    }();
    return on;
}

/// STRATA_XING4_MOE_PROFILE: one line a layer with the router, shared expert, expert staging, routed
/// experts and combine times.  Off by default; when on it syncs once at the end of the call.
bool standard_moe_prof_on() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_XING4_MOE_PROFILE");
        return v != nullptr && *v != '\0' && *v != '0';
    }();
    return on;
}

struct MoeLayout {
    std::size_t q8_x = 0, q8_xr = 0, q8_ff = 0, gate_out = 0, up_out = 0, parts = 0, mmq = 0, mmq_bytes = 0;
    std::size_t fused = 0, fused_bytes = 0, fused_grp = 0, fused_xa = 0, fused_ha = 0, fused_slot = 0, fused_src = 0;
    std::size_t q8_shared = 0, shared_gate = 0, shared_up = 0, shared_out = 0, logits = 0, total = 0;
};

MoeLayout moe_layout(int n_tok, int n_embd, int n_ff, int n_expert, int top_k, int n_shared_ff) {
    MoeLayout l;
    const std::size_t pairs = (std::size_t) n_tok * (std::size_t) top_k;
    std::size_t off = 0;
    auto bytes = [&](std::size_t n) { off = align16(off); const std::size_t at = off; off += n; return at; };
    auto floats = [&](std::size_t n) { off = align16(off); const std::size_t at = off; off += n * sizeof(float); return at; };
    l.q8_x = bytes(act_size(n_embd, n_tok));
    // The grouped matvec takes one activation row per (token, expert) group.  The rows are duplicated here
    // (the same quantised image, copied top_k times) so one grouped launch serves the whole chunk.
    l.q8_xr = bytes(act_size(n_embd, (int) pairs));
    l.q8_ff = bytes(act_size(n_ff, (int) pairs));
    l.gate_out = floats(pairs * (std::size_t) n_ff);
    l.up_out = floats(pairs * (std::size_t) n_ff);
    l.parts = floats(pairs * (std::size_t) n_embd);
    // Reserve the prompt-GEMM scratch only when the opt-in switch is on, so the default layout and every offset the
    // per-row path uses stay byte-identical to before.
    l.mmq_bytes = standard_moe_mmq_enabled()
                      ? latent_moe_mmq_scratch_bytes(n_embd, n_ff, n_expert, top_k, n_tok)
                      : 0;
    l.mmq = l.mmq_bytes > 0 ? bytes(l.mmq_bytes) : off;
#if !defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_USE_HIP)
    // The fused prompt kernels' own buffers: the grouping tables, the int8 image of the chunk's T token rows, the
    // int8 image of its grouped H rows, and the pair -> grouped-row map the combine reads.  Reserved only with the
    // opt-in switch, so the default layout stays byte-identical.
    l.fused = off;
    if (standard_moe_fused_enabled()) {
        using strata::prefill::fused::act_bytes;
        using strata::prefill::fused::group_bytes;
        l.fused_grp = bytes(group_bytes((int64_t) pairs, n_expert));
        l.fused_xa = bytes(act_bytes((int64_t) n_tok, n_embd));
        l.fused_ha = bytes(act_bytes((int64_t) pairs, n_ff));
        l.fused_slot = bytes(pairs * sizeof(int32_t));
        l.fused_src = bytes(pairs * sizeof(int32_t));
        l.fused_bytes = align16(off - l.fused);
    }
#endif
    if (n_shared_ff > 0) {
        l.q8_shared = bytes(act_size(n_shared_ff, n_tok));
        l.shared_gate = floats((std::size_t) n_tok * n_shared_ff);
        l.shared_up = floats((std::size_t) n_tok * n_shared_ff);
        l.shared_out = floats((std::size_t) n_tok * n_embd);
    }
    l.logits = floats((std::size_t) n_tok * n_expert);
    l.total = align16(off);
    return l;
}

struct DenseLayout {
    std::size_t q8_x = 0, q8_ff = 0, gate_out = 0, up_out = 0, total = 0;
};

DenseLayout dense_layout(int n_tok, int n_embd, int n_ff) {
    DenseLayout l;
    std::size_t off = 0;
    auto bytes = [&](std::size_t n) { off = align16(off); const std::size_t at = off; off += n; return at; };
    auto floats = [&](std::size_t n) { off = align16(off); const std::size_t at = off; off += n * sizeof(float); return at; };
    l.q8_x = bytes(act_size(n_embd, n_tok));
    l.q8_ff = bytes(act_size(n_ff, n_tok));
    l.gate_out = floats((std::size_t) n_tok * n_ff);
    l.up_out = floats((std::size_t) n_tok * n_ff);
    l.total = align16(off);
    return l;
}

/// Copy every token row of the decode image `top_k` times: destination row t*top_k + r is source row t.
__global__ void dup_act_rows(const unsigned char* __restrict__ src, unsigned char* __restrict__ dst,
                             int row_bytes, int n_tok, int top_k) {
    const long long total = (long long) row_bytes * n_tok * top_k;
    for (long long i = blockIdx.x * (long long) blockDim.x + threadIdx.x; i < total;
         i += (long long) gridDim.x * blockDim.x) {
        const long long g = i / row_bytes;
        const int t = (int) (g / top_k);
        dst[i] = src[(long long) t * row_bytes + i % row_bytes];
    }
}

/// The fused shared-expert kernels write rows in the gather's order.  Put each row back under its token before the
/// combine reads the shared output.
__global__ void scatter_shared_rows(const float* __restrict__ grouped, const int32_t* __restrict__ slot,
                                    float* __restrict__ out, int n_tok, int n_embd) {
    const int t = blockIdx.x;
    if (t >= n_tok) return;
    const float* src = grouped + (std::size_t) slot[t] * n_embd;
    float* dst = out + (std::size_t) t * n_embd;
    for (int c = threadIdx.x; c < n_embd; c += blockDim.x) dst[c] = src[c];
}

const char* g_debug_dir = nullptr;
int g_debug_layer = -1;

/// Dump an [rows, width] float block named by hook, layer and token count.
void debug_dump(const char* tag, int n_tok, const float* src, std::size_t n, void* stream) {
    if (g_debug_dir == nullptr || g_debug_layer < 0) return;
    std::vector<float> host(n);
    if (cudaMemcpyAsync(host.data(), src, n * sizeof(float), cudaMemcpyDeviceToHost,
                        static_cast<cudaStream_t>(stream)) != cudaSuccess)
        return;
    cudaStreamSynchronize(static_cast<cudaStream_t>(stream));
    char name[256];
    std::snprintf(name, sizeof(name), "%s/%s_%02d_nt%d.bin", g_debug_dir, tag, g_debug_layer, n_tok);
    if (FILE* f = std::fopen(name, "wb"); f != nullptr) {
        std::fwrite(host.data(), sizeof(float), host.size(), f);
        std::fclose(f);
    }
}

void launched(const char* where) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string(where) + ": " + cudaGetErrorString(e));
}

bool valid(const MoeGpuWeights& w, int n_tok, int n_embd, int n_ff, int n_expert, int top_k, int n_shared_ff) {
    if (n_tok <= 0 || n_embd <= 0 || n_ff <= 0 || n_expert <= 0 || top_k <= 0 || top_k > n_expert ||
        n_shared_ff < 0 || w.router == nullptr || w.expert_gate == nullptr || w.expert_up == nullptr ||
        w.expert_down == nullptr || (w.router_type != kTypeF32 && !mmvq_supported(w.router_type)) ||
        !mmvq_supported(w.expert_type))
        return false;
    if (n_shared_ff > 0 && (w.shared_gate == nullptr || w.shared_up == nullptr || w.shared_down == nullptr ||
                            !mmvq_supported(w.shared_type)))
        return false;
    return true;
}

}  // namespace

std::size_t standard_moe_scratch_bytes(int n_tok, int n_embd, int n_ff, int n_expert, int top_k, int n_shared_ff) {
    if (n_tok <= 0 || n_embd <= 0 || n_ff <= 0 || n_expert <= 0 || top_k <= 0 || n_shared_ff < 0) return 0;
    return moe_layout(n_tok, n_embd, n_ff, n_expert, top_k, n_shared_ff).total;
}

void standard_moe_debug(const char* dir, int layer) {
    g_debug_dir = dir;
    g_debug_layer = layer;
}

void standard_moe(const float* x, const MoeGpuWeights& w, int n_tok, int n_embd, int n_ff, int n_expert, int top_k,
                  int n_shared_ff, float routed_scale, int32_t* ids, float* topk_weights, float* out, void* scratch,
                  void* stream, const MoeStage* stage) {
    if (x == nullptr || ids == nullptr || topk_weights == nullptr || out == nullptr || scratch == nullptr ||
        stream == nullptr || !valid(w, n_tok, n_embd, n_ff, n_expert, top_k, n_shared_ff))
        throw std::invalid_argument("xing4 standard_moe: bad shape/type or a null buffer");
    const MoeLayout l = moe_layout(n_tok, n_embd, n_ff, n_expert, top_k, n_shared_ff);
    char* base = static_cast<char*>(scratch);
    auto at = [&](std::size_t off) { return base + off; };
    auto f32 = [&](std::size_t off) { return reinterpret_cast<float*>(base + off); };

    const std::size_t pairs = (std::size_t) n_tok * (std::size_t) top_k;
    const std::size_t gate_stride = mmvq_weight_bytes(w.expert_type, n_embd, n_ff);
    const std::size_t down_stride = mmvq_weight_bytes(w.expert_type, n_ff, n_embd);
    const std::size_t x_stride = act_row_size(n_embd);
    const std::size_t ff_stride = act_row_size(n_ff);
    void* q8_x = at(l.q8_x);
    void* q8_xr = at(l.q8_xr);
    void* q8_ff = at(l.q8_ff);
    float* gate_out = f32(l.gate_out);
    float* up_out = f32(l.up_out);
    float* parts = f32(l.parts);
    float* logits = f32(l.logits);
    struct MoeProfEv {
        cudaEvent_t enter = nullptr, start = nullptr, route = nullptr, shared = nullptr, stage0 = nullptr,
                    stage1 = nullptr, staged = nullptr, routed = nullptr, comb = nullptr, exit = nullptr;
        bool on = false;
        // A skipped stage (prefetched identity window) records no shared/stage events; timing them anyway makes
        // cudaEventElapsedTime return cudaErrorInvalidResourceHandle and leaves that error for the next launch.
        bool shared_rec = false, stage0_rec = false, stage1_rec = false, staged_rec = false, routed_rec = false,
             comb_rec = false;
        double pro_ms = 0.0;
    } mp;
    const auto t_enter = std::chrono::steady_clock::now();
    auto host_ms = [](std::chrono::steady_clock::time_point a) {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - a).count();
    };
    const auto main_stream0 = static_cast<cudaStream_t>(stream);
    if (standard_moe_prof_on()) {
        mp.on = cudaEventCreate(&mp.enter) == cudaSuccess && cudaEventCreate(&mp.exit) == cudaSuccess &&
                cudaEventCreate(&mp.start) == cudaSuccess && cudaEventCreate(&mp.route) == cudaSuccess &&
                cudaEventCreate(&mp.shared) == cudaSuccess && cudaEventCreate(&mp.stage0) == cudaSuccess &&
                cudaEventCreate(&mp.stage1) == cudaSuccess && cudaEventCreate(&mp.staged) == cudaSuccess &&
                cudaEventCreate(&mp.routed) == cudaSuccess && cudaEventCreate(&mp.comb) == cudaSuccess;
        mp.pro_ms = host_ms(t_enter);
        if (mp.on) cudaEventRecord(mp.enter, main_stream0);
        if (mp.on) cudaEventRecord(mp.start, main_stream0);
    }

    quantize_act(x, q8_x, n_embd, n_tok, stream);
    {
        const long long total = (long long) x_stride * n_tok * top_k;
        const int threads = 256;
        const long long blocks = (total + threads - 1) / threads;
        dup_act_rows<<<(unsigned) (blocks < 1 ? 1 : (blocks > 65535 ? 65535 : blocks)), threads, 0,
                       static_cast<cudaStream_t>(stream)>>>(
            static_cast<const unsigned char*>(q8_x), static_cast<unsigned char*>(q8_xr), (int) x_stride, n_tok,
            top_k);
    }
    if (w.router_type == kTypeF32)
        strata::xing4_0::mat_f32(static_cast<const float*>(w.router), x, logits, n_embd, n_expert, n_tok, stream);
    else
        mmvq(w.router_type, w.router, q8_x, logits, n_embd, n_expert, n_tok, stream);
    router_sigmoid(logits, w.router_bias, ids, topk_weights, n_expert, top_k, n_tok, routed_scale, stream);
    if (mp.on) cudaEventRecord(mp.route, main_stream0);
    std::vector<int32_t> fallback_ids, fallback_slots;
    int32_t* host_ids = nullptr;
    int32_t* host_slots = nullptr;
    // The optional overlap path moves the route readback and the expert uploads to an auxiliary stream.  The
    // shared expert's matvecs are then issued on the main stream while the copy engine is busy; the grouped
    // routed-expert launches wait for one event once the arena rows are ready.
    // A prefetched identity window needs no host round trip at all: the ids the router wrote are the arena slots.
    const bool stage_readback = stage != nullptr && stage->fn != nullptr && !stage->direct_ids;
    const bool overlap =
        stage_readback && stage->aux_stream != nullptr &&
        stage->route_ready_event != nullptr && stage->ids_ready_event != nullptr &&
        stage->copies_done_event != nullptr && stage->host_ids != nullptr && stage->host_slots != nullptr;
    const auto main_stream = static_cast<cudaStream_t>(stream);
    const auto aux_stream = overlap ? static_cast<cudaStream_t>(stage->aux_stream) : main_stream;
    // Opt-in verify-window pipeline: stage the routed experts one token at a time so token t's grouped compute
    // hides token t+1's H2D.  Requires the overlap resources, a debug-free run, and a protection set large
    // enough for every slot the window can still be reading.
    MoeStageProtect* vprotect = nullptr;
    bool verify = overlap && stage->verify_pipeline && stage->verify_protect != nullptr && n_tok >= 2 &&
                  n_tok <= 4 && g_debug_dir == nullptr && stage->verify_protect->slots != nullptr &&
                  stage->verify_protect->capacity >= n_tok * top_k;
    for (int t = 0; verify && t < n_tok; ++t)
        if (stage->verify_events[t] == nullptr) verify = false;
    if (verify) vprotect = stage->verify_protect;
    if (stage_readback) {
        // The router chooses on the device; the uploader needs to know WHICH experts before the grouped calls.
        // A few hundred bytes back (n_tok*top_k ids) buys staging 4 experts instead of 64 a layer on decode.
        if (overlap) {
            host_ids = stage->host_ids;
            host_slots = stage->host_slots;
            if (cudaEventRecord(static_cast<cudaEvent_t>(stage->route_ready_event), main_stream) != cudaSuccess ||
                cudaStreamWaitEvent(aux_stream, static_cast<cudaEvent_t>(stage->route_ready_event), 0) !=
                    cudaSuccess ||
                cudaMemcpyAsync(host_ids, ids, pairs * sizeof(int32_t), cudaMemcpyDeviceToHost, aux_stream) !=
                    cudaSuccess ||
                cudaEventRecord(static_cast<cudaEvent_t>(stage->ids_ready_event), aux_stream) != cudaSuccess)
                throw std::runtime_error("xing4 standard_moe: cannot read the routed ids back");
            if (mp.on && cudaEventRecord(mp.stage0, aux_stream) == cudaSuccess) mp.stage0_rec = true;
        } else {
            fallback_ids.resize(pairs);
            fallback_slots.resize(pairs);
            host_ids = fallback_ids.data();
            host_slots = fallback_slots.data();
            if (cudaMemcpyAsync(host_ids, ids, pairs * sizeof(int32_t), cudaMemcpyDeviceToHost, main_stream) !=
                cudaSuccess)
                throw std::runtime_error("xing4 standard_moe: cannot read the routed ids back");
            cudaStreamSynchronize(main_stream);
        }
    }

    auto run_shared = [&]() -> float* {
        if (n_shared_ff <= 0) return nullptr;
        void* q8_shared = at(l.q8_shared);
        float* sg = f32(l.shared_gate);
        float* su = f32(l.shared_up);
        float* so = f32(l.shared_out);
#if !defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_USE_HIP)
        if (standard_moe_shared_fused_enabled() && w.shared_type == kTypeIQ4_XS && n_tok > 1 && l.fused_bytes > 0 &&
            strata::prefill::fused_xing4::native_supported(w.shared_type, w.shared_type)) {
            const auto* gate_base = static_cast<const uint8_t*>(w.shared_gate);
            const auto* up_base = static_cast<const uint8_t*>(w.shared_up);
            const auto* down_base = static_cast<const uint8_t*>(w.shared_down);
            const uint8_t* const blob = std::min({gate_base, up_base, down_base});
            strata::prefill::fused_xing4::NativeGeom ng;
            ng.gu_type = w.shared_type;
            ng.d_type = w.shared_type;
            ng.gu_row = (std::size_t) (n_embd / 256) * 136u;
            ng.d_row = (std::size_t) (n_shared_ff / 256) * 136u;
            ng.up_off = (std::size_t) (up_base - blob);
            ng.down_off = (std::size_t) (down_base - blob);
            void* const grp = at(l.fused_grp);
            void* const xa = at(l.fused_xa);
            void* const ha = at(l.fused_ha);
            auto* const slot = reinterpret_cast<int32_t*>(at(l.fused_slot));
            auto* const src = reinterpret_cast<int32_t*>(at(l.fused_src));
            // The router's logits are dead after router_sigmoid; their storage is a convenient token-sized id array.
            auto* const shared_ids = reinterpret_cast<int32_t*>(logits);
            if (cudaMemsetAsync(shared_ids, 0, (std::size_t) n_tok * sizeof(int32_t), main_stream) != cudaSuccess)
                throw std::runtime_error("xing4 standard_moe: cannot prepare the shared expert gather");
            strata::prefill::fused_xing4::quantize_act_native(x, n_tok, n_embd, xa, stream);
            strata::prefill::fused::group(shared_ids, n_tok, 1, 1, grp, slot, src, stream);
            strata::prefill::fused_xing4::Batch fb;
            fb.e0 = 0;
            fb.e1 = 1;
            fb.blob[0] = blob;
            strata::prefill::fused_xing4::experts_native(fb, ng, 1, n_tok, grp, xa, src, ha, gate_out, stream);
            scatter_shared_rows<<<n_tok, 256, 0, main_stream>>>(gate_out, slot, so, n_tok, n_embd);
            launched("xing4 standard_moe shared expert (fused tensor cores)");
            return so;
        }
#endif
        if (!mmvq_pair(w.shared_type, w.shared_gate, w.shared_up, q8_x, sg, su, n_embd, n_shared_ff, n_tok, stream))
            throw std::runtime_error("xing4 standard_moe: shared gate/up matvec refused");
        swiglu_quantize_act(sg, su, q8_shared, n_shared_ff, n_tok, stream);
        mmvq(w.shared_type, w.shared_down, q8_shared, so, n_shared_ff, n_embd, n_tok, stream);
        launched("xing4 standard_moe shared expert");
        return so;
    };

    float* shared = nullptr;
    if (verify) {
        vprotect->count = 0;
        const auto stage_one = [&](int t) {
            std::string stage_err;
            if (!stage->fn(stage->ctx, host_ids + (std::size_t) t * top_k,
                           host_slots + (std::size_t) t * top_k, top_k, static_cast<void*>(aux_stream), &stage_err))
                throw std::runtime_error(stage_err.empty() ? "xing4 standard_moe: staging the selected experts failed"
                                                           : stage_err);
            if (cudaMemcpyAsync(ids + (std::size_t) t * top_k, host_slots + (std::size_t) t * top_k,
                                (std::size_t) top_k * sizeof(int32_t), cudaMemcpyHostToDevice, aux_stream) !=
                    cudaSuccess ||
                cudaEventRecord(static_cast<cudaEvent_t>(stage->verify_events[t]), aux_stream) != cudaSuccess)
                throw std::runtime_error("xing4 standard_moe: cannot publish the staged expert slots");
        };
        // The shared expert runs on the main stream while token 0's upload fills the arena on the copy stream.
        shared = run_shared();
        if (cudaEventSynchronize(static_cast<cudaEvent_t>(stage->ids_ready_event)) != cudaSuccess)
            throw std::runtime_error("xing4 standard_moe: the route readback did not complete");
        const auto run_token = [&](int t) {
            if (cudaStreamWaitEvent(main_stream, static_cast<cudaEvent_t>(stage->verify_events[t]), 0) != cudaSuccess)
                throw std::runtime_error("xing4 standard_moe: cannot wait for a verify-window token");
            const std::size_t o = (std::size_t) t * top_k;
            if (!mmvq_grouped_pair(w.expert_type, w.expert_gate, gate_stride, w.expert_up, gate_stride,
                                   static_cast<const unsigned char*>(q8_xr) + o * x_stride, x_stride,
                                   gate_out + o * (std::size_t) n_ff, up_out + o * (std::size_t) n_ff, n_embd, n_ff,
                                   top_k, stream, ids + o, 1))
                throw std::runtime_error("xing4 standard_moe: grouped gate/up matvec refused");
            swiglu_quantize_act(gate_out + o * (std::size_t) n_ff, up_out + o * (std::size_t) n_ff,
                                static_cast<unsigned char*>(q8_ff) + o * ff_stride, n_ff, top_k, stream);
            mmvq_grouped(w.expert_type, w.expert_down, down_stride,
                         static_cast<const unsigned char*>(q8_ff) + o * ff_stride, ff_stride,
                         parts + o * (std::size_t) n_embd, n_ff, n_embd, top_k, stream, ids + o);
            launched("xing4 standard_moe routed experts");
            float* const sh_t = shared == nullptr ? nullptr : shared + (std::size_t) t * n_embd;
            moe_combine_multi(parts + o * (std::size_t) n_embd, topk_weights + o, sh_t,
                              out + (std::size_t) t * n_embd, n_embd, top_k, 1, stream);
            launched("xing4 standard_moe combine");
        };
        stage_one(0);
        for (int t = 0; t < n_tok; ++t) {
            if (t + 1 < n_tok) {
                // Token t's grouped launches may not have executed yet: every slot it reads stays out of the
                // uploader's victim set until the last token has been staged.
                if (vprotect->count + top_k > vprotect->capacity)
                    throw std::runtime_error("xing4 standard_moe: the verify-window protection set is full");
                for (int r = 0; r < top_k; ++r)
                    vprotect->slots[vprotect->count++] = host_slots[(std::size_t) t * top_k + r];
            }
            run_token(t);
            if (t + 1 < n_tok) stage_one(t + 1);
        }
    } else {
        shared = overlap ? run_shared() : nullptr;
        if (mp.on && overlap && cudaEventRecord(mp.shared, main_stream) == cudaSuccess) mp.shared_rec = true;

        if (stage_readback) {
            if (overlap && cudaEventSynchronize(static_cast<cudaEvent_t>(stage->ids_ready_event)) != cudaSuccess)
                throw std::runtime_error("xing4 standard_moe: the route readback did not complete");
            std::string stage_err;
            if (!stage->fn(stage->ctx, host_ids, host_slots, (int) pairs,
                           overlap ? static_cast<void*>(aux_stream) : stream, &stage_err))
                throw std::runtime_error(stage_err.empty() ? "xing4 standard_moe: staging the selected experts failed"
                                                           : stage_err);
            if (overlap) {
                if (mp.on && cudaEventRecord(mp.stage1, aux_stream) == cudaSuccess) mp.stage1_rec = true;
                if (cudaMemcpyAsync(ids, host_slots, pairs * sizeof(int32_t), cudaMemcpyHostToDevice, aux_stream) !=
                        cudaSuccess ||
                    cudaEventRecord(static_cast<cudaEvent_t>(stage->copies_done_event), aux_stream) != cudaSuccess ||
                    cudaStreamWaitEvent(main_stream, static_cast<cudaEvent_t>(stage->copies_done_event), 0) !=
                        cudaSuccess)
                    throw std::runtime_error("xing4 standard_moe: cannot publish the staged expert slots");
                if (mp.on && cudaEventRecord(mp.staged, main_stream) == cudaSuccess) mp.staged_rec = true;
            } else if (cudaMemcpyAsync(ids, host_slots, pairs * sizeof(int32_t), cudaMemcpyHostToDevice,
                                       main_stream) != cudaSuccess) {
                throw std::runtime_error("xing4 standard_moe: cannot publish the staged expert slots");
            }
        }

        bool routed_mmq = false;
        bool routed_fused = false;
#if !defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_USE_HIP)
        // STRATA_XING4_MOE_FUSED: the whole chunk's experts through the Xing4 copy of the fused kernels.  The arena
        // holds one [gate | up | down] blob per expert (forward.cu packs it when this switch is on), so the kernels
        // read each expert where it already is and write every pair's down row where the grouping put it.
        if (standard_moe_fused_enabled() && w.expert_packed && w.expert_blob_stride > 0 &&
            w.expert_type == kTypeIQ4_XS && n_tok > 1 && l.fused_bytes > 0 && stage != nullptr &&
            stage->identity_ids && strata::prefill::fused_xing4::native_supported(w.expert_type, w.expert_type)) {
            const auto gate_base = static_cast<const uint8_t*>(w.expert_gate);
            const auto up_base = static_cast<const uint8_t*>(w.expert_up);
            const auto down_base = static_cast<const uint8_t*>(w.expert_down);
            const std::size_t kIq4xsBlock = 136;   // bytes of 256 IQ4_XS values
            strata::prefill::fused_xing4::NativeGeom ng;
            ng.gu_type = w.expert_type;
            ng.d_type = w.expert_type;
            ng.gu_row = (std::size_t) (n_embd / 256) * kIq4xsBlock;
            ng.d_row = (std::size_t) (n_ff / 256) * kIq4xsBlock;
            ng.up_off = (std::size_t) (up_base - gate_base);
            ng.down_off = (std::size_t) (down_base - gate_base);
            void* const grp = at(l.fused_grp);
            void* const xa = at(l.fused_xa);
            void* const ha = at(l.fused_ha);
            auto* const fslot = reinterpret_cast<int32_t*>(at(l.fused_slot));
            auto* const fsrc = reinterpret_cast<int32_t*>(at(l.fused_src));
            strata::prefill::fused_xing4::quantize_act_native(x, n_tok, n_embd, xa, stream);
            strata::prefill::fused::group(ids, (int64_t) pairs, top_k, n_expert, grp, fslot, fsrc, stream);
            strata::prefill::fused_xing4::Batch fb;
            fb.e0 = 0;
            fb.e1 = n_expert;
            for (int e = 0; e < n_expert; ++e)
                fb.blob[e] = gate_base + (std::size_t) e * w.expert_blob_stride;
            strata::prefill::fused_xing4::experts_native(fb, ng, n_expert, (int64_t) pairs, grp, xa, fsrc, ha,
                                                         parts, stream);
            launched("xing4 standard_moe routed experts (fused tensor cores)");
            routed_fused = true;
        }
#endif
        // Opt-in: one prompt-GEMM product per expert instead of one matvec per (token, expert) row. The ids already
        // name rows of the weight plane (`w.expert_*` is either the layer itself or a staging arena indexed by slot),
        // so they go in unchanged; `parts_out` keeps the entry order the combine expects.
        // A staging callback can replace expert ids with arena slots.  MMQ indexes the weight plane by expert id,
        // so only the identity mapping may take it; cache/global slots and a nonzero prefetch window must keep the
        // grouped matvec.
        const bool identity_ids = stage == nullptr || stage->fn == nullptr || stage->identity_ids;
        if (!routed_fused && standard_moe_mmq_enabled() && identity_ids && g_debug_dir == nullptr && l.mmq_bytes > 0 &&
            moe_mmq_usable(w.expert_type, w.expert_type, w.expert_type, n_embd, n_ff, n_tok)) {
            ExpertGroup grp{};
            grp.gate = w.expert_gate;
            grp.gate_stride = gate_stride;
            grp.up = w.expert_up;
            grp.up_stride = gate_stride;
            grp.down = w.expert_down;
            grp.down_stride = down_stride;
            routed_mmq = latent_moe_experts_mmq(x, grp, 0, w.expert_type, w.expert_type, w.expert_type, n_embd, n_ff,
                                                n_expert, top_k, n_tok, ids, topk_weights,
                                                std::numeric_limits<float>::max(), parts, at(l.mmq), l.mmq_bytes,
                                                stream, nullptr, 0, false, parts);
            if (routed_mmq) launched("xing4 standard_moe routed experts (prompt MMQ)");
        }
        if (!routed_fused && !routed_mmq) {
            // One group per (token, selected expert). The activation stride selects the token row, the weight index
            // selects the expert: no per-expert launch and no host readback.
            if (!mmvq_grouped_pair(w.expert_type, w.expert_gate, gate_stride, w.expert_up, gate_stride, q8_xr,
                                   x_stride, gate_out, up_out, n_embd, n_ff, (int) pairs, stream, ids, n_tok))
                throw std::runtime_error("xing4 standard_moe: grouped gate/up matvec refused");
            debug_dump("moe_gate", n_tok, gate_out, pairs * (std::size_t) n_ff, stream);
            debug_dump("moe_up", n_tok, up_out, pairs * (std::size_t) n_ff, stream);
            swiglu_quantize_act(gate_out, up_out, q8_ff, n_ff, (int) pairs, stream);
            mmvq_grouped(w.expert_type, w.expert_down, down_stride, q8_ff, ff_stride, parts, n_ff, n_embd,
                         (int) pairs, stream, ids);
            launched("xing4 standard_moe routed experts");
        }

        if (mp.on && cudaEventRecord(mp.routed, main_stream) == cudaSuccess) mp.routed_rec = true;
        if (!overlap) shared = run_shared();
#if !defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_USE_HIP)
        if (routed_fused)
            moe_combine_multi_map(parts, topk_weights, shared, out, n_embd, top_k, n_tok,
                                  reinterpret_cast<const int32_t*>(at(l.fused_slot)), stream);
        else
#endif
            moe_combine_multi(parts, topk_weights, shared, out, n_embd, top_k, n_tok, stream);
        launched("xing4 standard_moe combine");
        if (mp.on && cudaEventRecord(mp.comb, main_stream) == cudaSuccess) mp.comb_rec = true;
    }
    if (mp.on && !mp.comb_rec && cudaEventRecord(mp.comb, main_stream) == cudaSuccess) mp.comb_rec = true;
    // The grouped kernels have read their slots.  Put the routed ids back so the debug hooks keep naming experts,
    // not cache rows (the copy is ordered after the expert work on the same stream).
    if (host_ids != nullptr && cudaMemcpyAsync(ids, host_ids, pairs * sizeof(int32_t), cudaMemcpyHostToDevice,
                                               main_stream) != cudaSuccess)
        throw std::runtime_error("xing4 standard_moe: cannot restore the routed ids");
    debug_dump("moe_parts", n_tok, parts, (std::size_t) pairs * n_embd, stream);
    if (shared != nullptr) debug_dump("moe_shared", n_tok, shared, (std::size_t) n_tok * n_embd, stream);
    debug_dump("moe_w", n_tok, topk_weights, pairs, stream);
    debug_dump("moe_out", n_tok, out, (std::size_t) n_tok * n_embd, stream);
    if (mp.on) {
        const auto t_sync = std::chrono::steady_clock::now();
        if (cudaEventRecord(mp.exit, main_stream) == cudaSuccess) cudaEventSynchronize(mp.exit);
        float head = 0.f, route = 0.f, shared_t = 0.f, stage = 0.f, wait_t = 0.f, routed = 0.f, comb = 0.f, out_t = 0.f;
        cudaEventElapsedTime(&head, mp.enter, mp.start);
        cudaEventElapsedTime(&route, mp.start, mp.route);
        if (mp.shared_rec && mp.staged_rec) {
            cudaEventElapsedTime(&shared_t, mp.route, mp.shared);
            cudaEventElapsedTime(&wait_t, mp.shared, mp.staged);
        }
        if (mp.stage0_rec && mp.stage1_rec)
            cudaEventElapsedTime(&stage, mp.stage0, mp.stage1);
        if (mp.routed_rec)
            cudaEventElapsedTime(&routed, mp.staged_rec ? mp.staged : mp.route, mp.routed);
        if (mp.comb_rec)
            cudaEventElapsedTime(&comb, mp.routed_rec ? mp.routed : (mp.staged_rec ? mp.staged : mp.route), mp.comb);
        cudaEventElapsedTime(&out_t, mp.comb_rec ? mp.comb : mp.start, mp.exit);
        std::fprintf(stderr,
                     "xing4 moe prof: tok %d pro %.1f tail %.1f head %.1f route %.1f shared %.1f stage %.1f wait %.1f "
                     "routed %.1f combine %.1f out %.1f ms\n",
                     n_tok, mp.pro_ms, host_ms(t_sync), (double) head, (double) route, (double) shared_t,
                     (double) stage, (double) wait_t, (double) routed, (double) comb, (double) out_t);
        cudaEventDestroy(mp.enter); cudaEventDestroy(mp.exit); cudaEventDestroy(mp.start);
        cudaEventDestroy(mp.route); cudaEventDestroy(mp.shared);
        cudaEventDestroy(mp.stage0); cudaEventDestroy(mp.stage1); cudaEventDestroy(mp.staged);
        cudaEventDestroy(mp.routed); cudaEventDestroy(mp.comb);
    }
}

std::size_t dense_mlp_scratch_bytes(int n_tok, int n_embd, int n_ff) {
    if (n_tok <= 0 || n_embd <= 0 || n_ff <= 0) return 0;
    return dense_layout(n_tok, n_embd, n_ff).total;
}

void dense_mlp(const float* x, const void* gate, int gate_type, const void* up, int up_type, const void* down,
               int down_type, int n_tok, int n_embd, int n_ff, float* out, void* scratch, void* stream) {
    if (x == nullptr || gate == nullptr || up == nullptr || down == nullptr || out == nullptr || scratch == nullptr ||
        stream == nullptr || n_tok <= 0 || n_embd <= 0 || n_ff <= 0 || !mmvq_supported(gate_type) ||
        !mmvq_supported(up_type) || !mmvq_supported(down_type))
        throw std::invalid_argument("xing4 dense_mlp: bad shape/type or a null buffer");
    const DenseLayout l = dense_layout(n_tok, n_embd, n_ff);
    char* base = static_cast<char*>(scratch);
    std::size_t bytes = l.q8_x;
    void* q8_x = base + bytes;
    bytes = l.q8_ff;
    void* q8_ff = base + bytes;
    float* gate_out = reinterpret_cast<float*>(base + l.gate_out);
    float* up_out = reinterpret_cast<float*>(base + l.up_out);
    quantize_act(x, q8_x, n_embd, n_tok, stream);
    if (!mmvq_pair(gate_type, gate, up, q8_x, gate_out, up_out, n_embd, n_ff, n_tok, stream))
        throw std::runtime_error("xing4 dense_mlp: gate/up matvec refused");
    swiglu_quantize_act(gate_out, up_out, q8_ff, n_ff, n_tok, stream);
    mmvq(down_type, down, q8_ff, out, n_ff, n_embd, n_tok, stream);
    launched("xing4 dense_mlp");
}

}  // namespace strata::xing4_0
