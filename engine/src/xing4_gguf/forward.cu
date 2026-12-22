// Xing4.0-29B-A4B's model-level forward.  See include/strata/xing4_gguf/forward.hpp for the shape of a pass.
//
// The weights are uploaded from the GGUF's mapping as they are (quantised), never dequantised on the host.  The
// routed expert tensors are the only ones that do not stay resident: one arena is sized for the widest MoE layer
// and refilled per layer, which keeps the T4 below its 15 GiB with q6_k.  M3 replaces that refill with a bounded
// expert cache; the arithmetic does not change.
#include "strata/xing4_gguf/forward.hpp"
#include <chrono>

#include "strata/artifact/gguf_reader.hpp"
#include "strata/xing4_gguf/attention.hpp"
#include "strata/xing4_gguf/expert_cache.hpp"
#include "strata/xing4_gguf/kv_cache.hpp"
#include "strata/xing4_gguf/own.hpp"
#include "strata/xing4_gguf/own_decode.hpp"
#include "pgemm/prompt_gemm.hpp"
#include "strata/kernels/rope_scaling.hpp"
#include "strata/xing4_gguf/head_gpu.hpp"
#include "strata/xing4_gguf/layer_gpu.hpp"
#include "strata/xing4_gguf/mat.hpp"
#include "strata/xing4_gguf/mtp.hpp"
#include "strata/xing4_gguf/rope.hpp"

#if !defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_USE_HIP)
#include "strata/prefill/moe_fused_xing4.hpp"
#endif

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#if defined(__HIP_PLATFORM_AMD__) || defined(STRATA_USE_HIP)
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#else
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#endif

namespace strata::xing4_0 {
namespace {

struct DevBuf {
    void* p = nullptr;
    void* host = nullptr;   ///< pinned host allocation behind `p` when the tensor is mapped, not copied
    int type = 0;
    std::vector<int64_t> shape;

    DevBuf() = default;
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;
    DevBuf(DevBuf&& o) noexcept : p(o.p), host(o.host), type(o.type), shape(std::move(o.shape)) {
        o.p = nullptr;
        o.host = nullptr;
    }
    ~DevBuf() { reset(); }
    void reset() {
        if (host != nullptr)
            cudaFreeHost(host);
        else if (p != nullptr)
            cudaFree(p);
        p = nullptr;
        host = nullptr;
    }
    template <class T>
    T* as() const { return static_cast<T*>(p); }
};

bool find_tensor(const GgufModel& m, const std::string& name, const TensorInfo*& t, size_t& shard, std::string& err) {
    t = m.find(name, &shard);
    if (t == nullptr) {
        err = "missing tensor " + name;
        return false;
    }
    return true;
}

/// XING4_ROUTE_TRACE=<path>: one `layer expert` line per cache lookup, for offline cache-policy simulation.  The
/// file is truncated once per process and flushed per layer; the environment variable is unset in serving.
void trace_route(const int32_t* ids, int count, int layer_ordinal) {
    const char* path = std::getenv("XING4_ROUTE_TRACE");
    if (path == nullptr || ids == nullptr || count <= 0) return;
    static FILE* file = std::fopen(path, "w");
    if (file == nullptr) return;
    for (int i = 0; i < count; ++i) std::fprintf(file, "%d %d\n", layer_ordinal, ids[i]);
    std::fflush(file);
}

bool upload(const GgufModel& m, const std::string& name, DevBuf& out, std::string& err) {
    const TensorInfo* t = nullptr;
    size_t shard = 0;
    if (!find_tensor(m, name, t, shard, err)) return false;
    const std::size_t bytes = (std::size_t) tensor_payload_bytes(*t);
    if (bytes == 0) {
        err = "tensor " + name + " has no payload";
        return false;
    }
    void* p = nullptr;
    if (cudaMalloc(&p, bytes) != cudaSuccess) {
        err = "cannot allocate " + std::to_string(bytes >> 20) + " MiB for " + name + " (" +
              cudaGetErrorString(cudaGetLastError()) + ")";
        return false;
    }
    if (cudaMemcpy(p, m.shard(shard).tensor_data(*t), bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
        cudaFree(p);
        err = "cannot upload " + name + ": " + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    out.p = p;
    out.type = (int) t->type;
    out.shape.assign(t->shape.begin(), t->shape.end());
    return true;
}

/// Keep a tensor in pinned host memory and map it into the device address space.  The token embedding table is
/// 264 MiB but decode reads only one row per draft and one per prompt token, so PCIe latency is not the limit;
/// the VRAM it frees goes to the routed-expert cache instead.  Falls back to `upload` when mapping is unavailable.
bool upload_host(const GgufModel& m, const std::string& name, DevBuf& out, std::string& err) {
    const TensorInfo* t = nullptr;
    size_t shard = 0;
    if (!find_tensor(m, name, t, shard, err)) return false;
    const std::size_t bytes = (std::size_t) tensor_payload_bytes(*t);
    if (bytes == 0) {
        err = "tensor " + name + " has no payload";
        return false;
    }
    void* host = nullptr;
    if (cudaHostAlloc(&host, bytes, cudaHostAllocMapped) != cudaSuccess) {
        err = "cannot allocate " + std::to_string(bytes >> 20) + " MiB of pinned memory for " + name + " (" +
              cudaGetErrorString(cudaGetLastError()) + ")";
        return false;
    }
    std::memcpy(host, m.shard(shard).tensor_data(*t), bytes);
    void* device = nullptr;
    if (cudaHostGetDevicePointer(&device, host, 0) != cudaSuccess) {
        err = "cannot map " + name + " into the device address space: " + cudaGetErrorString(cudaGetLastError());
        cudaFreeHost(host);
        return false;
    }
    out.p = device;
    out.host = host;
    out.type = (int) t->type;
    out.shape.assign(t->shape.begin(), t->shape.end());
    return true;
}

__global__ void widen_f16_kernel(const __half* src, float* dst, long long n) {
    const long long stride = (long long) gridDim.x * blockDim.x;
    for (long long i = blockIdx.x * (long long) blockDim.x + threadIdx.x; i < n; i += stride) dst[i] = __half2float(src[i]);
}

/// `hc_*_fn` is F16 in the official GGUF.  The hyper-connection mixes/gates go through mat_apply, which has
/// F32, BF16 and quantised paths but no F16 one, so widen these two tensors once at load: F16 -> F32 is exact
/// and the tensors are tiny (344K values each).
bool widen_f16(DevBuf& b, std::string& err) {
    if (b.type != 1 || b.p == nullptr) return true;
    long long n = 1;
    for (int64_t d : b.shape) n *= d;
    void* p = nullptr;
    if (cudaMalloc(&p, (std::size_t) n * sizeof(float)) != cudaSuccess) {
        err = std::string("cannot widen an F16 weight to F32: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    const int block = 256;
    const unsigned grid = (unsigned) std::min<long long>((n + block - 1) / block, 65535);
    widen_f16_kernel<<<grid, block>>>(static_cast<const __half*>(b.p), static_cast<float*>(p), n);
    if (cudaGetLastError() != cudaSuccess) {
        cudaFree(p);
        err = "cannot widen an F16 weight to F32: launch failed";
        return false;
    }
    cudaFree(b.p);
    b.p = p;
    b.type = 0;
    return true;
}

/// Every weight of a trunk block that is not a routed expert.  The routed `_exps` live in the one shared arena.
struct LayerW {
    DevBuf hc_attn_fn, hc_attn_base, hc_attn_scale, attn_norm;
    DevBuf q_a, q_a_norm, q_b, kv_a, kv_a_norm, k_b, v_b, o;
    DevBuf hc_ffn_fn, hc_ffn_base, hc_ffn_scale, ffn_norm;
    DevBuf dense_gate, dense_up, dense_down;
    DevBuf router, router_bias;
    DevBuf shared_gate, shared_up, shared_down;
};

bool load_layer(const GgufModel& m, int il, bool dense, LayerW& w, std::string& err) {
    const std::string b = "blk." + std::to_string(il) + ".";
    auto up = [&](const char* suffix, DevBuf& d) { return upload(m, b + suffix, d, err); };
    if (!up("hc_attn_fn.weight", w.hc_attn_fn) || !up("hc_attn_base.weight", w.hc_attn_base) ||
        !up("hc_attn_scale.weight", w.hc_attn_scale) || !up("attn_norm.weight", w.attn_norm) ||
        !up("attn_q_a.weight", w.q_a) || !up("attn_q_a_norm.weight", w.q_a_norm) || !up("attn_q_b.weight", w.q_b) ||
        !up("attn_kv_a_mqa.weight", w.kv_a) || !up("attn_kv_a_norm.weight", w.kv_a_norm) ||
        !up("attn_k_b.weight", w.k_b) || !up("attn_v_b.weight", w.v_b) || !up("attn_output.weight", w.o) ||
        !up("hc_ffn_fn.weight", w.hc_ffn_fn) || !up("hc_ffn_base.weight", w.hc_ffn_base) ||
        !up("hc_ffn_scale.weight", w.hc_ffn_scale) || !up("ffn_norm.weight", w.ffn_norm))
        return false;
    if (!widen_f16(w.hc_attn_fn, err) || !widen_f16(w.hc_ffn_fn, err)) return false;
    if (dense) {
        if (!up("ffn_gate.weight", w.dense_gate) || !up("ffn_up.weight", w.dense_up) ||
            !up("ffn_down.weight", w.dense_down))
            return false;
    } else {
        if (!up("ffn_gate_inp.weight", w.router) || !up("exp_probs_b.bias", w.router_bias) ||
            !up("ffn_gate_shexp.weight", w.shared_gate) || !up("ffn_up_shexp.weight", w.shared_up) ||
            !up("ffn_down_shexp.weight", w.shared_down))
            return false;
    }
    return true;
}

void point(LayerGpuWeights& dst, const LayerW& w, bool dense) {
    dst.attn_hc_fn = w.hc_attn_fn.p;
    dst.attn_hc_fn_type = w.hc_attn_fn.type;
    dst.attn_hc_base = w.hc_attn_base.as<float>();
    dst.attn_hc_scale = w.hc_attn_scale.as<float>();
    dst.attn_norm = w.attn_norm.as<float>();
    dst.q_a_weight = w.q_a.p;
    dst.q_a_type = w.q_a.type;
    dst.q_a_norm = w.q_a_norm.as<float>();
    dst.q_b_weight = w.q_b.p;
    dst.q_b_type = w.q_b.type;
    dst.kv_a_weight = w.kv_a.p;
    dst.kv_a_type = w.kv_a.type;
    dst.kv_a_norm = w.kv_a_norm.as<float>();
    dst.k_b_weight = w.k_b.p;
    dst.k_b_type = w.k_b.type;
    dst.v_b_weight = w.v_b.p;
    dst.v_b_type = w.v_b.type;
    dst.o_weight = w.o.p;
    dst.o_type = w.o.type;

    dst.ffn_hc_fn = w.hc_ffn_fn.p;
    dst.ffn_hc_fn_type = w.hc_ffn_fn.type;
    dst.ffn_hc_base = w.hc_ffn_base.as<float>();
    dst.ffn_hc_scale = w.hc_ffn_scale.as<float>();
    dst.ffn_norm = w.ffn_norm.as<float>();
    if (dense) {
        dst.dense_gate = w.dense_gate.p;
        dst.dense_up = w.dense_up.p;
        dst.dense_down = w.dense_down.p;
        dst.dense_type = w.dense_gate.type;
    } else {
        dst.moe.router = w.router.p;
        dst.moe.router_type = w.router.type;
        dst.moe.router_bias = w.router_bias.as<float>();
        dst.moe.shared_gate = w.shared_gate.p;
        dst.moe.shared_up = w.shared_up.p;
        dst.moe.shared_down = w.shared_down.p;
        dst.moe.shared_type = w.shared_gate.type;
    }
}

/// The previous fixed number of expert slots per routed layer, kept as the safe fallback.  One Q4_K expert is
/// about 5.9 MiB across gate/up/down, so 32 slots a layer is about 7.2 GiB; one Q6_K expert is about 8.6 MiB.
/// The load option or the automatic sizing replaces it for a normal start.
constexpr int kDefaultExpertCacheSlots = 32;

struct ExpertLayout {
    const uint8_t* src_gate = nullptr;
    const uint8_t* src_up = nullptr;
    const uint8_t* src_down = nullptr;
    std::size_t gate_one = 0;   ///< one expert's Q6_K/Q4_K/Q8_0 rows in gate
    std::size_t up_one = 0;
    std::size_t down_one = 0;
    std::size_t src_gate_step = 0;   ///< one expert's bytes in the source tensor (0: gate_one); differs from
    std::size_t src_up_step = 0;     ///< gate_one when a packed arena has a blob stride
    std::size_t src_down_step = 0;
    std::size_t up_at = 0;      ///< byte offset of the up cache inside the arena
    std::size_t down_at = 0;
    std::size_t arena_bytes = 0;
    int type = 0;
    int n_expert = 0;
    int slots = 0;
    bool packed = false;   ///< one [gate | up | down] blob per expert (the fused prompt kernels' arena layout)
};

struct LayerExpertCache {
    ExpertLayout layout;
    uint8_t* arena = nullptr;
    std::vector<int32_t> slot_of;   ///< expert id -> slot, -1 when absent
    std::vector<int32_t> owner;     ///< slot -> expert id, -1 when empty
    std::vector<uint64_t> last_use;
    uint64_t tick = 0;
    std::size_t hits = 0;
    std::size_t misses = 0;
};

/// One pool shared by every routed layer.  A slot is keyed by (routed layer, expert id), so a hot layer can keep
/// more than its average share while a layer that routes fewer experts gives slots back.  The grouped kernels
/// only need the returned global slot number; their arithmetic is unchanged.
struct GlobalExpertCache {
    ExpertLayout layout;                    ///< `slots` is the total pool size, not a per-layer count
    uint8_t* arena = nullptr;
    int routed_layers = 0;
    int n_expert = 0;
    std::vector<int32_t> slot_of;           ///< (routed layer, expert) -> global slot, -1 when absent
    std::vector<int32_t> owner_layer;       ///< global slot -> routed-layer ordinal, -1 when empty
    std::vector<int32_t> owner_expert;      ///< global slot -> expert id, -1 when empty
    std::vector<uint64_t> last_use;
    std::vector<uint32_t> freq;             ///< (routed layer, expert) -> lookups seen this process
    std::vector<uint8_t> pinned;            ///< (routed layer, expert) -> keep out of the LRU victim set
    uint64_t tick = 0;
    std::size_t hits = 0;
    std::size_t misses = 0;
    std::uint64_t lookups = 0;
    int pin_per_layer = 0;
    bool pin_global = false;                ///< pick the pinned set by global frequency instead of per-layer quotas
    int pin_budget = 0;                     ///< global mode: total keys to pin (pool size minus the dynamic reserve)
    std::uint64_t profile_at = 0;           ///< lookups at the last (re)profile
    std::uint64_t profile_interval = 4096;  ///< lookups between in-request profile refreshes
    bool profile = false;
};

struct ExpertStageCtx {
    LayerExpertCache* cache = nullptr;
    GlobalExpertCache* global = nullptr;
    const ExpertLayout* source = nullptr;
    int layer_ordinal = 0;
    const MoeStageProtect* protect = nullptr;   ///< verify-window slots another token still reads
};

bool slot_protected(const MoeStageProtect* p, int slot) {
    if (p == nullptr) return false;
    for (int i = 0; i < p->count; ++i)
        if (p->slots[i] == slot) return true;
    return false;
}

struct FullStageCtx {
    const ExpertLayout* layout = nullptr;
    uint8_t* arena = nullptr;
    int slot_base = 0;         ///< slots[i] = slot_base + id; nonzero when a prefetch window starts mid-arena
    bool prefetched = false;   ///< the window already holds every expert of this layer, so staging only maps slots
    GlobalExpertCache* cache = nullptr;  ///< device-resident source for the full arena's D2D fill
    int layer_ordinal = 0;
    const MoeStageProtect* protect = nullptr;
    int32_t* host_pairs = nullptr;  ///< pinned [id, source slot] for the gather-pack kernel
    int32_t* dev_pairs = nullptr;
    int pair_capacity = 0;
};

#if !defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_USE_HIP)
struct PackExpertsArgs {
    uint8_t* dst = nullptr;
    const uint8_t* src = nullptr;
    const int32_t* pairs = nullptr;
    int n_pairs = 0;
    std::size_t dst_gate_stride = 0, dst_up_stride = 0, dst_down_stride = 0;
    std::size_t dst_up_at = 0, dst_down_at = 0;
    std::size_t src_gate_stride = 0, src_up_stride = 0, src_down_stride = 0;
    std::size_t src_up_at = 0, src_down_at = 0;
    std::size_t gate_bytes = 0, up_bytes = 0, down_bytes = 0;
};

/// One launch moves every distinct selected expert from the planar global pool into the prompt arena.  The
/// destination may be planar or packed: both are described by the three stride/offset pairs.  The sizes of every
/// plane are multiples of 16 for the quantised formats this path accepts, so one thread copies one uint4 and no
/// vector straddles a plane boundary.
__global__ void pack_experts_kernel(PackExpertsArgs a) {
    const std::size_t segment = a.gate_bytes + a.up_bytes + a.down_bytes;
    const std::size_t vectors_per_pair = segment / 16u;
    const std::size_t total = (std::size_t) a.n_pairs * vectors_per_pair;
    for (std::size_t i = (std::size_t) blockIdx.x * blockDim.x + threadIdx.x; i < total;
         i += (std::size_t) gridDim.x * blockDim.x) {
        const int p = (int) (i / vectors_per_pair);
        const std::size_t r = (i - (std::size_t) p * vectors_per_pair) * 16u;
        const int id = a.pairs[(std::size_t) p * 2];
        const int slot = a.pairs[(std::size_t) p * 2 + 1];
        const uint8_t* src;
        uint8_t* dst;
        if (r < a.gate_bytes) {
            src = a.src + (std::size_t) slot * a.src_gate_stride + r;
            dst = a.dst + (std::size_t) id * a.dst_gate_stride + r;
        } else if (r < a.gate_bytes + a.up_bytes) {
            const std::size_t q = r - a.gate_bytes;
            src = a.src + a.src_up_at + (std::size_t) slot * a.src_up_stride + q;
            dst = a.dst + a.dst_up_at + (std::size_t) id * a.dst_up_stride + q;
        } else {
            const std::size_t q = r - a.gate_bytes - a.up_bytes;
            src = a.src + a.src_down_at + (std::size_t) slot * a.src_down_stride + q;
            dst = a.dst + a.dst_down_at + (std::size_t) id * a.dst_down_stride + q;
        }
        *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(src);
    }
}
#endif

bool expert_layout(const GgufModel& m, int il, int n_expert, int n_embd, int n_ff, int slots, ExpertLayout& out,
                   std::string& err) {
    const std::string b = "blk." + std::to_string(il) + ".";
    const TensorInfo* tg = nullptr;
    const TensorInfo* tu = nullptr;
    const TensorInfo* td = nullptr;
    size_t sg = 0, su = 0, sd = 0;
    if (!find_tensor(m, b + "ffn_gate_exps.weight", tg, sg, err) ||
        !find_tensor(m, b + "ffn_up_exps.weight", tu, su, err) ||
        !find_tensor(m, b + "ffn_down_exps.weight", td, sd, err))
        return false;
    if (tg->shape.size() != 3 || tu->shape.size() != 3 || td->shape.size() != 3 || tg->type != tu->type ||
        tg->type != td->type) {
        err = "block " + std::to_string(il) + ": the expert tensors are not three equal-typed 3-D tensors";
        return false;
    }
    if ((int) tg->shape[0] != n_embd || (int) tg->shape[1] != n_ff || (int) tg->shape[2] != n_expert ||
        (int) tu->shape[0] != n_embd || (int) tu->shape[1] != n_ff || (int) tu->shape[2] != n_expert ||
        (int) td->shape[0] != n_ff || (int) td->shape[1] != n_embd || (int) td->shape[2] != n_expert) {
        err = "block " + std::to_string(il) + ": the expert tensor shapes do not match the model geometry";
        return false;
    }
    const std::size_t gate_one = own::mmvq_weight_bytes((int) tg->type, n_embd, n_ff);
    const std::size_t up_one = own::mmvq_weight_bytes((int) tu->type, n_embd, n_ff);
    const std::size_t down_one = own::mmvq_weight_bytes((int) td->type, n_ff, n_embd);
    if (tensor_payload_bytes(*tg) != gate_one * (std::size_t) n_expert ||
        tensor_payload_bytes(*tu) != up_one * (std::size_t) n_expert ||
        tensor_payload_bytes(*td) != down_one * (std::size_t) n_expert) {
        err = "block " + std::to_string(il) + ": the expert tensor payload is not a whole number of experts";
        return false;
    }
    out.src_gate = m.shard(sg).tensor_data(*tg);
    out.src_up = m.shard(su).tensor_data(*tu);
    out.src_down = m.shard(sd).tensor_data(*td);
    out.gate_one = gate_one;
    out.up_one = up_one;
    out.down_one = down_one;
    out.src_gate_step = gate_one;
    out.src_up_step = up_one;
    out.src_down_step = down_one;
    const ExpertArenaLayout a = expert_arena_layout(gate_one, up_one, down_one, slots);
    out.up_at = a.up_at;
    out.down_at = a.down_at;
    out.arena_bytes = a.arena_bytes;
    out.type = (int) tg->type;
    out.n_expert = n_expert;
    out.slots = slots;
    return true;
}

/// Re-shape a full-prompt layout into one [gate | up | down] blob per expert (offsets up to 16-byte alignment),
/// which is what the fused prompt kernels read: b.blob[e] = arena + e * gate_one, gate at 0, up at up_at, down at
/// down_at.  The source steps keep pointing into the GGUF tensor's original planes, so the staging copies only
/// change their destination offsets.
void pack_expert_arena(ExpertLayout& l) {
    auto a16 = [](std::size_t n) { return (n + 15u) & ~std::size_t(15u); };
    const std::size_t g = a16(l.src_gate_step ? l.src_gate_step : l.gate_one);
    const std::size_t u = a16(l.src_up_step ? l.src_up_step : l.up_one);
    const std::size_t d = a16(l.src_down_step ? l.src_down_step : l.down_one);
    const std::size_t blob = g + u + d;
    l.up_at = g;
    l.down_at = g + u;
    l.gate_one = l.up_one = l.down_one = blob;
    l.arena_bytes = (std::size_t) std::max(0, l.slots) * blob;
    l.packed = true;
}

bool stage_for_cache(LayerExpertCache& c, MoeGpuWeights& w, ExpertStageCtx& ctx, std::string& err) {
    if (c.arena == nullptr || c.layout.slots <= 0 || c.layout.n_expert <= 0) {
        err = "xing4 staged experts: the layer cache is not allocated";
        return false;
    }
    w.expert_gate = c.arena;
    w.expert_up = c.arena + c.layout.up_at;
    w.expert_down = c.arena + c.layout.down_at;
    w.expert_type = c.layout.type;
    ctx.cache = &c;
    return true;
}

bool stage_for_global(GlobalExpertCache& c, const ExpertLayout& source, int layer_ordinal, MoeGpuWeights& w,
                      ExpertStageCtx& ctx, std::string& err) {
    if (c.arena == nullptr || c.layout.slots <= 0 || c.layout.n_expert <= 0 || layer_ordinal < 0 ||
        layer_ordinal >= c.routed_layers) {
        err = "xing4 staged experts: the global cache is not allocated";
        return false;
    }
    w.expert_gate = c.arena;
    w.expert_up = c.arena + c.layout.up_at;
    w.expert_down = c.arena + c.layout.down_at;
    w.expert_type = c.layout.type;
    ctx.global = &c;
    ctx.source = &source;
    ctx.layer_ordinal = layer_ordinal;
    return true;
}

bool stage_for_full(const ExpertLayout& layout, void* arena, MoeGpuWeights& w, FullStageCtx& ctx, std::string& err) {
    if (arena == nullptr || layout.slots <= 0 || layout.n_expert <= 0) {
        err = "xing4 staged experts: the full arena is not allocated";
        return false;
    }
    uint8_t* const p = static_cast<uint8_t*>(arena);
    w.expert_gate = p;
    w.expert_up = p + layout.up_at;
    w.expert_down = p + layout.down_at;
    w.expert_type = layout.type;
    w.expert_packed = layout.packed;
    w.expert_blob_stride = layout.packed ? layout.gate_one : 0;
    ctx.layout = &layout;
    ctx.arena = p;
    return true;
}

/// Upload every expert plane of one layer into a 64-slot window: three contiguous copies, because the arena keeps
/// the experts in id order exactly as the file does.  Used by the prefetch pipeline, which runs this on the copy
/// stream while the previous layer computes.
bool prefetch_full_experts(const ExpertLayout& l, uint8_t* arena, int slot_base, cudaStream_t stream,
                           std::string& err) {
    if (arena == nullptr || l.n_expert <= 0 || l.gate_one == 0 || l.up_one == 0 || l.down_one == 0) {
        err = "xing4 staged experts: cannot prefetch an unshaped layer";
        return false;
    }
    // One copy per expert plane, like the miss path: a few 1.9 MiB pageable transfers run several times faster
    // than the same bytes as three 124 MiB blocks.
    const std::size_t gb = l.src_gate_step ? l.src_gate_step : l.gate_one;
    const std::size_t ub = l.src_up_step ? l.src_up_step : l.up_one;
    const std::size_t db = l.src_down_step ? l.src_down_step : l.down_one;
    cudaError_t e = cudaSuccess;
    for (int i = 0; i < l.n_expert && e == cudaSuccess; ++i) {
        const std::size_t slot = (std::size_t) (slot_base + i);
        e = cudaMemcpyAsync(arena + slot * l.gate_one,
                            l.src_gate + (std::size_t) i * (l.src_gate_step ? l.src_gate_step : l.gate_one),
                            gb,
                            cudaMemcpyHostToDevice, stream);
        if (e == cudaSuccess)
            e = cudaMemcpyAsync(arena + l.up_at + slot * l.up_one,
                                l.src_up + (std::size_t) i * (l.src_up_step ? l.src_up_step : l.up_one),
                                ub, cudaMemcpyHostToDevice, stream);
        if (e == cudaSuccess)
            e = cudaMemcpyAsync(arena + l.down_at + slot * l.down_one,
                                l.src_down + (std::size_t) i * (l.src_down_step ? l.src_down_step : l.down_one),
                                db, cudaMemcpyHostToDevice, stream);
    }
    if (e != cudaSuccess) {
        err = std::string("xing4 staged experts: cannot prefetch a layer: ") + cudaGetErrorString(e);
        return false;
    }
    return true;
}

/// Fill one layer's packed prompt window from the global pool on the copy stream: resident experts are copied
/// device-to-device, only the misses go over PCIe.  Nothing in the pool moves, so this can run while the
/// previous layer computes.
bool global_cache_shaped(const GlobalExpertCache& gc, const ExpertLayout& l);
bool stage_global_one(GlobalExpertCache& gc, const ExpertLayout& l, int layer, const MoeStageProtect* protect,
                      int id, cudaStream_t s, int* out_slot, std::string* err);

bool prefetch_full_experts_cached(GlobalExpertCache& gc, const ExpertLayout& l, int layer, uint8_t* arena,
                                  cudaStream_t stream, std::string& err) {
    if (arena == nullptr || l.n_expert <= 0 || !global_cache_shaped(gc, l)) {
        err = "xing4 staged experts: cannot prefetch a layer from the pool";
        return false;
    }
    const std::size_t gb = gc.layout.gate_one, ub = gc.layout.up_one, db = gc.layout.down_one;
    cudaError_t e = cudaSuccess;
    for (int i = 0; i < l.n_expert && e == cudaSuccess; ++i) {
        int slot = -1;
        std::string miss_err;
        if (!stage_global_one(gc, l, layer, nullptr, i, stream, &slot, &miss_err)) {
            err = "xing4 staged experts: cannot fill the pool for expert " + std::to_string(i) + ": " + miss_err;
            return false;
        }
        uint8_t* dg = arena + (std::size_t) i * l.gate_one;
        uint8_t* du = arena + l.up_at + (std::size_t) i * l.gate_one;
        uint8_t* dd = arena + l.down_at + (std::size_t) i * l.gate_one;
        e = cudaMemcpyAsync(dg, gc.arena + (std::size_t) slot * gc.layout.gate_one, gb,
                            cudaMemcpyDeviceToDevice, stream);
        if (e == cudaSuccess)
            e = cudaMemcpyAsync(du, gc.arena + gc.layout.up_at + (std::size_t) slot * gc.layout.up_one, ub,
                                cudaMemcpyDeviceToDevice, stream);
        if (e == cudaSuccess)
            e = cudaMemcpyAsync(dd, gc.arena + gc.layout.down_at + (std::size_t) slot * gc.layout.down_one,
                                db, cudaMemcpyDeviceToDevice, stream);
    }
    if (e != cudaSuccess) {
        err = std::string("xing4 staged experts: cannot prefetch a layer from the pool: ") +
              cudaGetErrorString(e);
        return false;
    }
    return true;
}

/// A prefill call can select more distinct experts than a cache has slots; those experts must all stay live for
/// one grouped launch.  This path stages them by their original ids into the shared full arena (64 slots, reused
/// by every layer) and returns the identity mapping.  Decode takes the cache path above.
bool copy_routed_experts_full(void* raw, const int32_t* ids, int32_t* slots, int count, void* stream, std::string* err) {
    const auto* c = static_cast<const FullStageCtx*>(raw);
    if (c == nullptr || c->layout == nullptr || c->arena == nullptr || ids == nullptr || slots == nullptr ||
        count <= 0 || stream == nullptr) {
        if (err != nullptr) *err = "xing4 staged experts: a null buffer or an empty routing call";
        return false;
    }
    const ExpertLayout& l = *c->layout;
    if (c->prefetched) {
        for (int i = 0; i < count; ++i) {
            const int id = ids[i];
            if (id < 0 || id >= l.n_expert) {
                if (err != nullptr)
                    *err = "xing4 staged experts: the router returned expert " + std::to_string(id) + " of " +
                           std::to_string(l.n_expert);
                return false;
            }
            slots[i] = c->slot_base + id;
        }
        return true;
    }
    std::vector<uint8_t> copied((std::size_t) l.n_expert, 0);
    const auto s = static_cast<cudaStream_t>(stream);
    const std::size_t gb = l.src_gate_step ? l.src_gate_step : l.gate_one;
    const std::size_t ub = l.src_up_step ? l.src_up_step : l.up_one;
    const std::size_t db = l.src_down_step ? l.src_down_step : l.down_one;
    for (int i = 0; i < count; ++i) {
        const int id = ids[i];
        if (id < 0 || id >= l.n_expert) {
            if (err != nullptr)
                *err = "xing4 staged experts: the router returned expert " + std::to_string(id) + " of " +
                       std::to_string(l.n_expert);
            return false;
        }
        if (copied[(std::size_t) id] == 0) {
            copied[(std::size_t) id] = 1;
            cudaError_t e = cudaMemcpyAsync(c->arena + (std::size_t) id * l.gate_one,
                                            l.src_gate + (std::size_t) id * (l.src_gate_step ? l.src_gate_step : l.gate_one),
                                            gb,
                                            cudaMemcpyHostToDevice, s);
            if (e == cudaSuccess)
                e = cudaMemcpyAsync(c->arena + l.up_at + (std::size_t) id * l.up_one,
                                    l.src_up + (std::size_t) id * (l.src_up_step ? l.src_up_step : l.up_one),
                                    ub, cudaMemcpyHostToDevice, s);
            if (e == cudaSuccess)
                e = cudaMemcpyAsync(c->arena + l.down_at + (std::size_t) id * l.down_one,
                                    l.src_down + (std::size_t) id * (l.src_down_step ? l.src_down_step : l.down_one),
                                    db, cudaMemcpyHostToDevice, s);
            if (e != cudaSuccess) {
                if (err != nullptr)
                    *err = std::string("xing4 staged experts: cannot upload expert ") + std::to_string(id) + ": " +
                           cudaGetErrorString(e);
                return false;
            }
        }
        slots[i] = id;
    }
    return true;
}

/// Upload only the experts the router picked and return their cache slots.  A hit costs no PCIe traffic; a miss
/// evicts the least recently used slot and copies the three expert tensors into that slot.  The grouped kernel
/// still reads `arena + slots[g] * stride`, so its arithmetic and launch shape do not change.
bool copy_routed_experts(void* raw, const int32_t* ids, int32_t* slots, int count, void* stream, std::string* err) {
    const auto* c = static_cast<const ExpertStageCtx*>(raw);
    if (c == nullptr || c->cache == nullptr || ids == nullptr || slots == nullptr || count <= 0 ||
        stream == nullptr) {
        if (err != nullptr) *err = "xing4 staged experts: a null buffer or an empty routing call";
        return false;
    }
    LayerExpertCache& lc = *c->cache;
    const ExpertLayout& l = lc.layout;
    if (lc.arena == nullptr || l.slots <= 0 || l.n_expert <= 0 ||
        (int) lc.slot_of.size() != l.n_expert || (int) lc.owner.size() != l.slots ||
        (int) lc.last_use.size() != l.slots) {
        if (err != nullptr) *err = "xing4 staged experts: the layer cache is not shaped";
        return false;
    }
    const auto s = static_cast<cudaStream_t>(stream);
    trace_route(ids, count, c->layer_ordinal);
    for (int i = 0; i < count; ++i) {
        const int id = ids[i];
        if (id < 0 || id >= l.n_expert) {
            if (err != nullptr)
                *err = "xing4 staged experts: the router returned expert " + std::to_string(id) + " of " +
                       std::to_string(l.n_expert);
            return false;
        }
        int slot = lc.slot_of[(std::size_t) id];
        if (slot < 0) {
            slot = -1;
            for (int k = 0; k < l.slots; ++k)
                if (lc.owner[(std::size_t) k] < 0) {
                    slot = k;
                    break;
                }
            if (slot < 0) {
                // A slot protected by the verify-window pipeline is still being read by an earlier token's
                // grouped launch.  Never make it a victim; if every slot is protected, refuse rather than
                // corrupt that token.
                slot = -1;
                for (int k = 0; k < l.slots; ++k) {
                    if (slot_protected(c->protect, k)) continue;
                    if (slot < 0 || lc.last_use[(std::size_t) k] < lc.last_use[(std::size_t) slot]) slot = k;
                }
                if (slot < 0) {
                    if (err != nullptr)
                        *err = "xing4 staged experts: every layer-cache slot is protected by a verify-window token";
                    return false;
                }
                const int old = lc.owner[(std::size_t) slot];
                if (old >= 0) lc.slot_of[(std::size_t) old] = -1;
            }
            const std::size_t g = (std::size_t) slot * l.gate_one;
            const std::size_t u = (std::size_t) slot * l.up_one;
            const std::size_t d = (std::size_t) slot * l.down_one;
            cudaError_t e = cudaMemcpyAsync(lc.arena + g, l.src_gate + (std::size_t) id * l.gate_one, l.gate_one,
                                            cudaMemcpyHostToDevice, s);
            if (e == cudaSuccess)
                e = cudaMemcpyAsync(lc.arena + l.up_at + u, l.src_up + (std::size_t) id * l.up_one, l.up_one,
                                    cudaMemcpyHostToDevice, s);
            if (e == cudaSuccess)
                e = cudaMemcpyAsync(lc.arena + l.down_at + d, l.src_down + (std::size_t) id * l.down_one,
                                    l.down_one, cudaMemcpyHostToDevice, s);
            if (e != cudaSuccess) {
                if (err != nullptr)
                    *err = std::string("xing4 staged experts: cannot upload expert ") + std::to_string(id) + ": " +
                           cudaGetErrorString(e);
                return false;
            }
            lc.owner[(std::size_t) slot] = id;
            lc.slot_of[(std::size_t) id] = slot;
            ++lc.misses;
        } else {
            ++lc.hits;
        }
        lc.last_use[(std::size_t) slot] = ++lc.tick;
        slots[i] = slot;
    }
    return true;
}

/// Byte size of one source weight plane.  A packed prompt layout reuses gate_one/up_one/down_one as the blob
/// stride, so the original plane sizes live in the src_*_step fields after pack_expert_arena().
std::size_t source_gate_bytes(const ExpertLayout& l) {
    return l.src_gate_step != 0 ? l.src_gate_step : l.gate_one;
}
std::size_t source_up_bytes(const ExpertLayout& l) {
    return l.src_up_step != 0 ? l.src_up_step : l.up_one;
}
std::size_t source_down_bytes(const ExpertLayout& l) {
    return l.src_down_step != 0 ? l.src_down_step : l.down_one;
}

/// The global-pool variant of `copy_routed_experts`: same hit/miss rule, but the LRU list is shared by all routed
/// layers and its key carries the layer ordinal.  Source pointers still come from the current layer's mapping.
/// Packed prompt layouts are accepted because the source is still three planar tensors; only the destination
/// arena interleaves the planes per expert.
bool global_cache_shaped(const GlobalExpertCache& gc, const ExpertLayout& l) {
    return gc.arena != nullptr && gc.layout.slots > 0 && gc.n_expert > 0 && l.n_expert == gc.n_expert &&
           l.type == gc.layout.type && source_gate_bytes(l) == gc.layout.gate_one &&
           source_up_bytes(l) == gc.layout.up_one && source_down_bytes(l) == gc.layout.down_one &&
           (int) gc.slot_of.size() == gc.routed_layers * gc.n_expert &&
           (int) gc.owner_layer.size() == gc.layout.slots && (int) gc.owner_expert.size() == gc.layout.slots &&
           (int) gc.last_use.size() == gc.layout.slots && (int) gc.freq.size() == gc.routed_layers * gc.n_expert &&
           (int) gc.pinned.size() == gc.routed_layers * gc.n_expert;
}

/// Make one (layer, expert) resident in the global pool and return its slot.  Misses upload the three weight planes;
/// hits cost no H2D.  The caller owns the stream ordering: a later victim may reuse the slot only after its consumer.
bool stage_global_one(GlobalExpertCache& gc, const ExpertLayout& l, int layer, const MoeStageProtect* protect,
                      int id, cudaStream_t s, int* out_slot, std::string* err) {
    if (id < 0 || id >= gc.n_expert) {
        if (err != nullptr)
            *err = "xing4 staged experts: the router returned expert " + std::to_string(id) + " of " +
                   std::to_string(gc.n_expert);
        return false;
    }
    const int key = layer * gc.n_expert + id;
    ++gc.lookups;
    ++gc.freq[(std::size_t) key];
    int slot = gc.slot_of[(std::size_t) key];
    if (slot < 0) {
        slot = -1;
        for (int k = 0; k < gc.layout.slots; ++k)
            if (gc.owner_layer[(std::size_t) k] < 0) {
                slot = k;
                break;
            }
        if (slot < 0) {
            // A profile pin keeps the learned hot experts out of the victim set.  If every slot is pinned,
            // fall back to plain LRU rather than refusing the request.
            int victim = -1;
            for (int k = 0; k < gc.layout.slots; ++k) {
                if (slot_protected(protect, k)) continue;
                if (gc.profile && gc.owner_layer[(std::size_t) k] >= 0) {
                    const int ok = gc.owner_layer[(std::size_t) k] * gc.n_expert +
                                   gc.owner_expert[(std::size_t) k];
                    if (gc.pinned[(std::size_t) ok] != 0) continue;
                }
                if (victim < 0 || gc.last_use[(std::size_t) k] < gc.last_use[(std::size_t) victim]) victim = k;
            }
            if (victim < 0) {
                // Pinned slots may be borrowed when nothing else is left, but protected slots may not: a
                // protected slot belongs to a token whose grouped launch has already been issued.
                for (int k = 0; k < gc.layout.slots; ++k) {
                    if (slot_protected(protect, k)) continue;
                    if (victim < 0 || gc.last_use[(std::size_t) k] < gc.last_use[(std::size_t) victim])
                        victim = k;
                }
            }
            if (victim < 0) {
                if (err != nullptr)
                    *err = "xing4 staged experts: every global-pool slot is protected by a verify-window token";
                return false;
            }
            slot = victim;
            const int old_layer = gc.owner_layer[(std::size_t) slot];
            const int old_expert = gc.owner_expert[(std::size_t) slot];
            if (old_layer >= 0 && old_expert >= 0)
                gc.slot_of[(std::size_t) (old_layer * gc.n_expert + old_expert)] = -1;
        }
        const std::size_t src_gate = source_gate_bytes(l);
        const std::size_t src_up = source_up_bytes(l);
        const std::size_t src_down = source_down_bytes(l);
        const std::size_t g = (std::size_t) slot * gc.layout.gate_one;
        const std::size_t u = (std::size_t) slot * gc.layout.up_one;
        const std::size_t d = (std::size_t) slot * gc.layout.down_one;
        cudaError_t e = cudaMemcpyAsync(gc.arena + g, l.src_gate + (std::size_t) id * src_gate, src_gate,
                                        cudaMemcpyHostToDevice, s);
        if (e == cudaSuccess)
            e = cudaMemcpyAsync(gc.arena + gc.layout.up_at + u, l.src_up + (std::size_t) id * src_up, src_up,
                                cudaMemcpyHostToDevice, s);
        if (e == cudaSuccess)
            e = cudaMemcpyAsync(gc.arena + gc.layout.down_at + d, l.src_down + (std::size_t) id * src_down,
                                src_down, cudaMemcpyHostToDevice, s);
        if (e != cudaSuccess) {
            if (err != nullptr)
                *err = std::string("xing4 staged experts: cannot upload expert ") + std::to_string(id) + ": " +
                       cudaGetErrorString(e);
            return false;
        }
        gc.owner_layer[(std::size_t) slot] = layer;
        gc.owner_expert[(std::size_t) slot] = id;
        gc.slot_of[(std::size_t) key] = slot;
        ++gc.misses;
    } else {
        ++gc.hits;
    }
    gc.last_use[(std::size_t) slot] = ++gc.tick;
    *out_slot = slot;
    return true;
}

bool copy_routed_experts_global(void* raw, const int32_t* ids, int32_t* slots, int count, void* stream,
                                std::string* err) {
    const auto* c = static_cast<const ExpertStageCtx*>(raw);
    if (c == nullptr || c->global == nullptr || c->source == nullptr || ids == nullptr || slots == nullptr ||
        count <= 0 || stream == nullptr) {
        if (err != nullptr) *err = "xing4 staged experts: a null buffer or an empty routing call";
        return false;
    }
    GlobalExpertCache& gc = *c->global;
    const ExpertLayout& l = *c->source;
    if (!global_cache_shaped(gc, l)) {
        if (err != nullptr) *err = "xing4 staged experts: the global cache is not shaped";
        return false;
    }
    const int layer = c->layer_ordinal;
    const auto s = static_cast<cudaStream_t>(stream);
    trace_route(ids, count, layer);
    for (int i = 0; i < count; ++i) {
        int slot = -1;
        if (!stage_global_one(gc, l, layer, c->protect, ids[i], s, &slot, err)) return false;
        slots[i] = slot;
    }
    return true;
}

/// Fill the prompt's 64-slot identity arena from the global pool: H2D only on a cache miss, then D2D into
/// `arena + id * stride`.  The next chunk and the next request reuse the same device-resident experts.
bool copy_routed_experts_full_cached(void* raw, const int32_t* ids, int32_t* slots, int count, void* stream,
                                     std::string* err) {
    const auto* c = static_cast<const FullStageCtx*>(raw);
    if (c == nullptr || c->layout == nullptr || c->arena == nullptr || c->cache == nullptr || ids == nullptr ||
        slots == nullptr || count <= 0 || stream == nullptr) {
        if (err != nullptr) *err = "xing4 staged experts: a null buffer or an empty cached prompt call";
        return false;
    }
    GlobalExpertCache& gc = *c->cache;
    const ExpertLayout& l = *c->layout;
    if (!global_cache_shaped(gc, l)) {
        if (err != nullptr) *err = "xing4 staged experts: the global cache is not shaped";
        return false;
    }
    const auto s = static_cast<cudaStream_t>(stream);
    trace_route(ids, count, c->layer_ordinal);
    const std::uint64_t hits_before = gc.hits;
    const std::uint64_t misses_before = gc.misses;
    int distinct = 0;
    std::vector<uint8_t> seen((std::size_t) l.n_expert, 0);
#if !defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_USE_HIP)
    auto a16 = [](std::size_t n) { return (n & 15u) == 0; };
    const bool pack_ok = c->host_pairs != nullptr && c->dev_pairs != nullptr && c->pair_capacity >= l.n_expert &&
                         a16(gc.layout.gate_one) && a16(gc.layout.up_one) && a16(gc.layout.down_one) &&
                         a16(gc.layout.up_at) && a16(gc.layout.down_at) && a16(l.gate_one) && a16(l.up_one) &&
                         a16(l.down_one) && a16(l.up_at) && a16(l.down_at) &&
                         a16(reinterpret_cast<uintptr_t>(c->arena)) && a16(reinterpret_cast<uintptr_t>(gc.arena));
#else
    const bool pack_ok = false;
#endif
    for (int i = 0; i < count; ++i) {
        const int id = ids[i];
        if (id < 0 || id >= l.n_expert) {
            if (err != nullptr)
                *err = "xing4 staged experts: the router returned expert " + std::to_string(id) + " of " +
                       std::to_string(l.n_expert);
            return false;
        }
        slots[i] = id;
        if (seen[(std::size_t) id] != 0) continue;
        seen[(std::size_t) id] = 1;
        int slot = -1;
        if (!stage_global_one(gc, l, c->layer_ordinal, c->protect, id, s, &slot, err)) return false;
        if (pack_ok) {
            c->host_pairs[(std::size_t) distinct * 2] = id;
            c->host_pairs[(std::size_t) distinct * 2 + 1] = slot;
        } else {
            const std::size_t g = (std::size_t) id * l.gate_one;
            const std::size_t u = (std::size_t) id * l.up_one;
            const std::size_t d = (std::size_t) id * l.down_one;
            cudaError_t e = cudaMemcpyAsync(c->arena + g, gc.arena + (std::size_t) slot * gc.layout.gate_one,
                                            gc.layout.gate_one, cudaMemcpyDeviceToDevice, s);
            if (e == cudaSuccess)
                e = cudaMemcpyAsync(c->arena + l.up_at + u,
                                    gc.arena + gc.layout.up_at + (std::size_t) slot * gc.layout.up_one,
                                    gc.layout.up_one, cudaMemcpyDeviceToDevice, s);
            if (e == cudaSuccess)
                e = cudaMemcpyAsync(c->arena + l.down_at + d,
                                    gc.arena + gc.layout.down_at + (std::size_t) slot * gc.layout.down_one,
                                    gc.layout.down_one, cudaMemcpyDeviceToDevice, s);
            if (e != cudaSuccess) {
                if (err != nullptr)
                    *err = std::string("xing4 staged experts: cannot fill prompt expert ") + std::to_string(id) +
                           " from the cache: " + cudaGetErrorString(e);
                return false;
            }
        }
        ++distinct;
    }
#if !defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_USE_HIP)
    if (pack_ok && distinct > 0) {
        const std::size_t n_pairs = (std::size_t) distinct;
        if (cudaMemcpyAsync(c->dev_pairs, c->host_pairs, n_pairs * 2 * sizeof(int32_t), cudaMemcpyHostToDevice, s) !=
            cudaSuccess) {
            if (err != nullptr)
                *err = std::string("xing4 staged experts: cannot upload the gather list: ") +
                       cudaGetErrorString(cudaGetLastError());
            return false;
        }
        PackExpertsArgs pa;
        pa.dst = c->arena;
        pa.src = gc.arena;
        pa.pairs = c->dev_pairs;
        pa.n_pairs = distinct;
        pa.dst_gate_stride = l.gate_one;
        pa.dst_up_stride = l.up_one;
        pa.dst_down_stride = l.down_one;
        pa.dst_up_at = l.up_at;
        pa.dst_down_at = l.down_at;
        pa.src_gate_stride = gc.layout.gate_one;
        pa.src_up_stride = gc.layout.up_one;
        pa.src_down_stride = gc.layout.down_one;
        pa.src_up_at = gc.layout.up_at;
        pa.src_down_at = gc.layout.down_at;
        pa.gate_bytes = gc.layout.gate_one;
        pa.up_bytes = gc.layout.up_one;
        pa.down_bytes = gc.layout.down_one;
        const std::size_t vectors = n_pairs * ((pa.gate_bytes + pa.up_bytes + pa.down_bytes) / 16u);
        const unsigned blocks = (unsigned) std::min<std::size_t>(65535, (vectors + 255u) / 256u);
        pack_experts_kernel<<<blocks, 256, 0, s>>>(pa);
        if (cudaGetLastError() != cudaSuccess) {
            if (err != nullptr)
                *err = std::string("xing4 staged experts: the gather-pack kernel failed: ") +
                       cudaGetErrorString(cudaGetLastError());
            return false;
        }
    }
#endif
    static const bool trace = [] {
        const char* v = std::getenv("STRATA_XING4_STAGE_TRACE");
        return v != nullptr && *v != '\0' && *v != '0';
    }();
    if (trace)
        std::fprintf(stderr, "xing4 stage-cache: layer %d, %d distinct, %llu hits, %llu misses\n",
                     c->layer_ordinal, distinct,
                     (unsigned long long) (gc.hits - hits_before),
                     (unsigned long long) (gc.misses - misses_before));
    return true;
}

/// The prompt's full-expert staging borrows the first n_expert slots of the global pool.  After the prompt pass,
/// those slots hold the last layer's experts, so drop their metadata; the pinned hot keys are re-admitted by the
/// normal cache path on their next lookup.
void release_global_staging(GlobalExpertCache& gc, int n_expert, int windows = 1) {
    const int n = std::min(n_expert * std::max(1, windows), gc.layout.slots);
    for (int k = 0; k < n; ++k) {
        const int layer = gc.owner_layer[(std::size_t) k];
        const int expert = gc.owner_expert[(std::size_t) k];
        if (layer >= 0 && expert >= 0 && layer < gc.routed_layers && expert < gc.n_expert)
            gc.slot_of[(std::size_t) layer * gc.n_expert + expert] = -1;
        gc.owner_layer[(std::size_t) k] = -1;
        gc.owner_expert[(std::size_t) k] = -1;
        gc.last_use[(std::size_t) k] = 0;
    }
}

/// STRATA_XING4_STAGE_PREFETCH: copy the next layer's whole expert plane under this layer's compute (default on).
bool stage_prefetch_on() {
    static const bool v = [] {
        const char* e = std::getenv("STRATA_XING4_STAGE_PREFETCH");
        return e != nullptr && *e != 0 && std::atoi(e) != 0;
    }();
    return v;
}

/// STRATA_XING4_MOE_DIRECT_IDS: a prefetched window at base 0 already holds every expert at its own id, so the
/// router's ids need no host readback, staging callback or slot upload (default off; opt in per profile).
bool direct_ids_on() {
    static const bool v = [] {
        const char* e = std::getenv("STRATA_XING4_MOE_DIRECT_IDS");
        return e != nullptr && *e != 0 && std::atoi(e) != 0;
    }();
    return v;
}

/// STRATA_XING4_REQ_POOL: keep the two per-request hyper-connection stream buffers between requests.  A 4000-token
/// chunk makes them ~237 MiB each, and a cudaMalloc that size costs about a second; the buffers are only read and
/// written by the layer kernels, so a larger one from an earlier chunk serves a smaller one unchanged.
bool req_pool_on() {
    static const bool v = [] {
        const char* e = std::getenv("STRATA_XING4_REQ_POOL");
        return e != nullptr && *e != 0 && std::atoi(e) != 0;
    }();
    return v;
}

/// STRATA_XING4_GRAPH=1: replay each decode layer's attention half from a CUDA graph.  The grid is sized from the
/// reserved KV stride, the live length comes from a device counter, and the position/route buffers are pooled, so
/// the captured nodes stay valid as the sequence grows.  Off by default.
bool decode_graph_on() {
    static const bool v = [] {
        const char* e = std::getenv("STRATA_XING4_GRAPH");
        return e != nullptr && *e != '\0' && std::atoi(e) != 0;
    }();
    return v;
}

/// STRATA_XING4_LONG_PREFILL=1: a prompt longer than the configured chunk may borrow the global expert pool's
/// VRAM for its layer scratch, run in a few large chunks, and hand the pool back before decoding.  Off by
/// default so the shipped path stays byte-identical.
bool long_prefill_on() {
    static const bool v = [] {
        const char* e = std::getenv("STRATA_XING4_LONG_PREFILL");
        return e != nullptr && *e != '\0' && std::atoi(e) != 0;
    }();
    return v;
}

/// Upper bound on the chunk the lent-pool prefill may pick.  Capped below the point where a single chunk would
/// swallow the card: 8192 tokens needs about 7 GiB of scratch, streams and GEMM images on Xing4.
int long_prefill_max_chunk() {
    static const int v = [] {
        const char* e = std::getenv("STRATA_XING4_LONG_PREFILL_MAX");
        return e != nullptr ? std::max(1, std::atoi(e)) : 8192;
    }();
    return v;
}
}  // namespace

struct Model::Impl {
    Geometry g;
    GgufModel model;
    DevBuf token_embd, output, output_norm;
    std::vector<std::unique_ptr<LayerW>> layers;
    std::vector<LayerExpertCache> expert_cache;   // one routed layer each; dense entries stay empty
    GlobalExpertCache global_expert_cache;
    bool global_expert_cache_active = false;
    bool stage_cache = false;                    ///< fill the prompt's full arena from the global pool (H2D on miss)
    bool fused_prompt = false;                   ///< the prompt's full arena is packed per expert for the fused kernels
    int expert_cache_slots_actual = 0;            // per-layer count, or the average share in global mode
    std::vector<ExpertLayout> expert_full;         // identity staging for prefill
    std::vector<ExpertLayout> expert_full_solo;    // the 64-expert standalone layouts the borrowed pool hides
    std::vector<ExpertLayout> expert_full_packed;  // the fused kernels' per-expert blob layouts (lent prompt only)
    ExpertLayout global_unit_layout;               ///< one-expert routed shape of the global pool
    void* expert_full_arena = nullptr;
    std::size_t expert_full_bytes = 0;
    std::size_t expert_full_packed_bytes = 0;
    bool fused_supported = false;                 ///< the fused prompt kernels can run this model (lent prompt only)
    bool prefill_lent = false;                    ///< long-prompt mode: the global pool is out for the prompt pass
    int prefill_lent_slots = 0;                   ///< slots/layer to restore in end_prefill
    std::unique_ptr<Mtp> mtp;                       // optional nextn draft block (--spec)
    cudaStream_t stream{};
    std::vector<const void*> pinned_maps;           // STRATA_GGUF_PIN: mappings registered for direct H2D
    void* prefill_scratch = nullptr;                // per-chunk layer scratch, kept between prompt chunks
    std::size_t prefill_scratch_bytes = 0;
    void* prefill_streams_a = nullptr;              // STRATA_XING4_REQ_POOL: the pair of hc stream buffers, kept
    void* prefill_streams_b = nullptr;
    std::size_t prefill_streams_bytes = 0;
    void* prefill_embed = nullptr;
    std::size_t prefill_embed_bytes = 0;
    // Decode reuses these tiny device buffers.  They used to be cudaMalloc'd and freed on every token, and the
    // identity slot table (one int per reserved position) was rebuilt and uploaded each time as well.
    int32_t* dec_pos = nullptr;
    int32_t* dec_kv_pos = nullptr;
    std::size_t dec_kv_pos_len = 0;
    int32_t* dec_ids = nullptr;
    float* dec_weights = nullptr;
    std::size_t dec_pairs = 0;
    int32_t* dec_nkv = nullptr;                   // live visible-slot count for a captured decode graph
    LayerGpuGraphs* layer_graphs = nullptr;       // one captured attention half per layer
    // The logits row a forward returns (host copy or `device_logits_out` borrow).  Pooled like the decode
    // buffers above: a decode token used to cudaMalloc/cudaFree its 512 KiB row every step.
    float* logits_pool = nullptr;
    std::size_t logits_pool_bytes = 0;
    // Optional overlap path (STRATA_XING4_OVERLAP=1): route readback and expert uploads use a second stream so
    // the shared expert can compute while the copy engine fills the routed-expert arena.
    bool overlap_copies = false;
    cudaStream_t copy_stream{};
    cudaEvent_t overlap_route_ready{};
    cudaEvent_t overlap_ids_ready{};
    cudaEvent_t overlap_copies_done{};
    int32_t* overlap_host_ids = nullptr;
    int32_t* overlap_host_slots = nullptr;
    std::size_t overlap_host_pairs = 0;
    // Opt-in verify-window pipeline (STRATA_XING4_VERIFY_PIPE=1): the routed experts of tokens 1..n-1 are staged on
    // the copy stream one at a time so token t's grouped compute hides token t+1's H2D.  Needs the overlap path.
    bool verify_pipe = false;
    cudaEvent_t verify_events[4] = {nullptr, nullptr, nullptr, nullptr};
    int32_t verify_protect_slots[64] = {};
    MoeStageProtect verify_protect;

    Impl(GgufModel&& m, const Geometry& geom) : g(geom), model(std::move(m)) {
        verify_protect.slots = verify_protect_slots;
        verify_protect.capacity = (int) (sizeof(verify_protect_slots) / sizeof(verify_protect_slots[0]));
        // STRATA_GGUF_PIN=1 maps the shards read/write and registers them as pinned host memory: the expert
        // uploads then run as DMA at PCIe speed instead of through the runtime's pageable bounce buffer.
        static const bool pin = [] {
            const char* e = std::getenv("STRATA_GGUF_PIN");
            return e != nullptr && *e != '\0' && *e != '0';
        }();
        if (pin) {
            std::size_t pinned = 0;
            for (std::size_t i = 0; i < model.size(); ++i) {
                const GgufFile& f = model.shard(i);
                const void* p = f.mapping_base();
                if (p == nullptr || f.file_size() == 0) continue;
                const cudaError_t e = cudaHostRegister(const_cast<void*>(p), (std::size_t) f.file_size(),
                                                       cudaHostRegisterPortable | cudaHostRegisterMapped);
                if (e == cudaSuccess) {
                    pinned_maps.push_back(p);
                    pinned += (std::size_t) f.file_size();
                } else {
                    (void) cudaGetLastError();
                    std::fprintf(stderr, "xing4_0: cannot pin %s (%s); its H2D stays pageable\n",
                                 f.path().c_str(), cudaGetErrorString(e));
                }
            }
            if (!pinned_maps.empty())
                std::fprintf(stderr, "xing4_0: pinned %zu GGUF mapping(s), %.1f GiB, for DMA uploads\n",
                             pinned_maps.size(), (double) pinned / 1073741824.0);
        }
    }
    ~Impl() {
        for (const void* p : pinned_maps) (void) cudaHostUnregister(const_cast<void*>(p));
        if (prefill_scratch != nullptr) cudaFree(prefill_scratch);
        if (prefill_streams_a != nullptr) cudaFree(prefill_streams_a);
        if (prefill_streams_b != nullptr) cudaFree(prefill_streams_b);
        if (prefill_embed != nullptr) cudaFree(prefill_embed);
        if (dec_pos != nullptr) cudaFree(dec_pos);
        if (dec_kv_pos != nullptr) cudaFree(dec_kv_pos);
        if (dec_ids != nullptr) cudaFree(dec_ids);
        if (dec_weights != nullptr) cudaFree(dec_weights);
        if (dec_nkv != nullptr) cudaFree(dec_nkv);
        if (logits_pool != nullptr) cudaFree(logits_pool);
        if (layer_graphs != nullptr) layer_gpu_graphs_free(layer_graphs);
        if (const char* stats = std::getenv("XING4_EXPERT_CACHE_STATS"); stats != nullptr) {
            if (global_expert_cache_active) {
                const std::size_t total = global_expert_cache.hits + global_expert_cache.misses;
                std::fprintf(stderr,
                             "xing4_0 expert cache: %zu hits, %zu misses (%.1f%% hit), global pool %d slots "
                             "(%d/layer average) over %d routed layers\n",
                             global_expert_cache.hits, global_expert_cache.misses,
                             total == 0 ? 0.0 : 100.0 * (double) global_expert_cache.hits / (double) total,
                             global_expert_cache.layout.slots, expert_cache_slots_actual,
                             global_expert_cache.routed_layers);
            } else {
                std::size_t hits = 0, misses = 0;
                int slots = 0;
                for (const LayerExpertCache& c : expert_cache) {
                    hits += c.hits;
                    misses += c.misses;
                    if (c.layout.slots > slots) slots = c.layout.slots;
                }
                const std::size_t total = hits + misses;
                std::fprintf(stderr, "xing4_0 expert cache: %zu hits, %zu misses (%.1f%% hit), %d slots/layer\n",
                             hits, misses, total == 0 ? 0.0 : 100.0 * (double) hits / (double) total, slots);
            }
        }
        for (LayerExpertCache& c : expert_cache)
            if (c.arena != nullptr) cudaFree(c.arena);
        if (global_expert_cache.arena != nullptr) cudaFree(global_expert_cache.arena);
        if (expert_full_arena != nullptr && expert_full_arena != global_expert_cache.arena)
            cudaFree(expert_full_arena);
        if (overlap_host_ids != nullptr) cudaFreeHost(overlap_host_ids);
        if (overlap_host_slots != nullptr) cudaFreeHost(overlap_host_slots);
        if (overlap_route_ready != nullptr) cudaEventDestroy(overlap_route_ready);
        if (overlap_ids_ready != nullptr) cudaEventDestroy(overlap_ids_ready);
        if (overlap_copies_done != nullptr) cudaEventDestroy(overlap_copies_done);
        for (cudaEvent_t e : verify_events)
            if (e != nullptr) cudaEventDestroy(e);
        if (copy_stream != nullptr) cudaStreamDestroy(copy_stream);
        if (stream != nullptr) cudaStreamDestroy(stream);
    }

    bool forward(const std::vector<int32_t>& tokens, std::vector<float>& logits, std::string& err,
                 const ForwardOptions& opt);
    bool alloc_global_cache(int slots, std::string& err);
    void free_global_cache();
    bool begin_prefill(int tokens, int& chunk, std::string& err);
    bool end_prefill(std::string& err);
    void reprofile(bool force);
    void begin_request();
};

/// Allocate the shared pool at `slots` per routed layer.  Used at load and when the pool comes back after a
/// long prompt; the routing counters and profile state are kept across the round trip, the slot maps are reset.
bool Model::Impl::alloc_global_cache(int slots, std::string& err) {
    const int routed_layers = std::max(0, g.trunk_blocks - g.dense_blocks);
    if (slots <= 0 || routed_layers <= 0 || g.n_experts <= 0) {
        err = "global expert cache: cannot allocate " + std::to_string(slots) + " slots";
        return false;
    }
    const int total_slots = slots * routed_layers;
    const ExpertArenaLayout a = expert_arena_layout(global_unit_layout.gate_one, global_unit_layout.up_one,
                                                     global_unit_layout.down_one, total_slots);
    void* arena = nullptr;
    const cudaError_t e = cudaMalloc(&arena, a.arena_bytes);
    if (e != cudaSuccess) {
        err = "cannot allocate the " + std::to_string(a.arena_bytes >> 20) + " MiB global expert cache at " +
              std::to_string(total_slots) + " slots: " + cudaGetErrorString(e);
        (void) cudaGetLastError();
        return false;
    }
    GlobalExpertCache& gc = global_expert_cache;
    gc.layout = global_unit_layout;
    gc.layout.up_at = a.up_at;
    gc.layout.down_at = a.down_at;
    gc.layout.arena_bytes = a.arena_bytes;
    gc.layout.slots = total_slots;
    gc.arena = static_cast<uint8_t*>(arena);
    gc.routed_layers = routed_layers;
    gc.n_expert = g.n_experts;
    gc.slot_of.assign((std::size_t) routed_layers * g.n_experts, -1);
    gc.owner_layer.assign((std::size_t) total_slots, -1);
    gc.owner_expert.assign((std::size_t) total_slots, -1);
    gc.last_use.assign((std::size_t) total_slots, 0);
    if (gc.freq.size() != (std::size_t) routed_layers * g.n_experts)
        gc.freq.assign((std::size_t) routed_layers * g.n_experts, 0);
    if (gc.pinned.size() != (std::size_t) routed_layers * g.n_experts)
        gc.pinned.assign((std::size_t) routed_layers * g.n_experts, 0);
    gc.tick = 0;
    return true;
}

void Model::Impl::free_global_cache() {
    if (global_expert_cache.arena != nullptr) {
        cudaFree(global_expert_cache.arena);
        global_expert_cache.arena = nullptr;
    }
    global_expert_cache.layout.slots = 0;
}

bool Model::Impl::begin_prefill(int tokens, int& chunk, std::string& err) {
    if (!long_prefill_on() || prefill_lent) return false;
    if (!global_expert_cache_active || global_expert_cache.arena == nullptr) return false;
    if (stage_cache || fused_prompt) return false;
    if (tokens <= chunk) return false;
    if (g.n_experts <= 0 || g.top_k <= 0) return false;
    std::size_t free_now = 0, total_vram = 0;
    if (cudaMemGetInfo(&free_now, &total_vram) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    const std::size_t lendable = free_now + global_expert_cache.layout.arena_bytes;
    // 4352 tokens measured 2406 MiB layer scratch + 499 MiB stream state + 476 MiB GEMM images = ~0.78 MiB/token;
    // budget 1 MiB/token and 768 MiB for the two 64-expert windows and the fixed parts.
    const std::size_t reserve = std::size_t(768) << 20;
    const std::size_t per_token = std::size_t(1) << 20;
    if (lendable <= reserve + per_token * (std::size_t) chunk) return false;
    const int by_mem = (int) std::min<std::size_t>((lendable - reserve) / per_token, (std::size_t) INT32_MAX);
    const int target = std::min(tokens, std::min(long_prefill_max_chunk(), by_mem));
    if (target <= chunk) return false;

    const int slots = expert_cache_slots_actual;
    const int old_chunk = chunk;
    // Lending the pool rewrites every decode-cache slot.  Make sure no earlier request still has work in flight
    // before the arena disappears, including work queued on the copy/prefetch streams.
    if (cudaDeviceSynchronize() != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    // A big chunk's GEMM context is hundreds of MiB and is kept per thread; rebuild it later instead of holding it.
    // A prior prompt's unabsorbed-MLA expansion scratch is process-wide; release it before we hand the pool back.
    xing4_0::mat_ctx_release();
    xing4_0::mla_prefill_release();
    const bool borrowed_full_arena = expert_full_arena == global_expert_cache.arena;
    free_global_cache();
    global_expert_cache_active = false;
    if (borrowed_full_arena || expert_full_arena == nullptr) expert_full_arena = nullptr;
    const bool use_fused = fused_supported;
    const std::size_t full_bytes = use_fused ? expert_full_packed_bytes : expert_full_bytes;

    // The prompt pass needs its own 64-expert window now that the pool is gone (the prefetch pipeline adds a second
    // one per chunk).  If it does not fit, put the pool back untouched and keep the configured chunk.
    void* full = nullptr;
    if (full_bytes != 0 && cudaMalloc(&full, full_bytes) != cudaSuccess) {
        (void) cudaGetLastError();
        std::string aerr;
        if (!alloc_global_cache(slots, aerr)) {
            err = "xing4_0 long prefill: " + aerr;
            return false;
        }
        global_expert_cache_active = true;
        expert_full_arena = global_expert_cache.arena;
        for (int il = g.dense_blocks; il < g.trunk_blocks; ++il) {
            ExpertLayout layout = expert_full_solo[(std::size_t) il];
            layout.up_at = global_expert_cache.layout.up_at;
            layout.down_at = global_expert_cache.layout.down_at;
            layout.arena_bytes = global_expert_cache.layout.arena_bytes;
            expert_full[(std::size_t) il] = layout;
        }
        return false;
    }
    expert_full_arena = full;
    fused_prompt = use_fused;
    for (int il = g.dense_blocks; il < g.trunk_blocks; ++il) {
        const ExpertLayout& shaped = use_fused ? expert_full_packed[(std::size_t) il]
                                               : expert_full_solo[(std::size_t) il];
        if (shaped.slots > 0) expert_full[(std::size_t) il] = shaped;
    }
    prefill_lent = true;
    prefill_lent_slots = slots;
    chunk = target;
    std::fprintf(stderr,
                 "xing4_0 long prefill: lent the %zu MiB expert pool (%d slots/layer), chunk %d -> %d for %d tokens%s\n",
                 global_expert_cache.layout.arena_bytes >> 20, slots, old_chunk, chunk, tokens,
                 use_fused ? " (fused prompt kernels)" : "");
    return true;
}

bool Model::Impl::end_prefill(std::string& err) {
    if (!prefill_lent) return true;
    (void) cudaStreamSynchronize(stream);
    if (prefill_scratch != nullptr) {
        cudaFree(prefill_scratch);
        prefill_scratch = nullptr;
    }
    prefill_scratch_bytes = 0;
    if (prefill_streams_a != nullptr) {
        cudaFree(prefill_streams_a);
        prefill_streams_a = nullptr;
    }
    if (prefill_streams_b != nullptr) {
        cudaFree(prefill_streams_b);
        prefill_streams_b = nullptr;
    }
    prefill_streams_bytes = 0;
    if (expert_full_arena != nullptr) {
        cudaFree(expert_full_arena);
        expert_full_arena = nullptr;
    }
    xing4_0::mat_ctx_release();
    xing4_0::mla_prefill_release();
    (void) cudaDeviceSynchronize();
    prefill_lent = false;
    fused_prompt = false;

    // The pool goes back at the same size it left with.  If another allocation is still holding a little VRAM,
    // step down a few slots rather than leaving the service without a decode cache at all.
    std::size_t free_before = 0, total_vram = 0;
    (void) cudaMemGetInfo(&free_before, &total_vram);
    int restored = prefill_lent_slots;
    std::string aerr;
    while (!alloc_global_cache(restored, aerr)) {
        if (restored <= 24) {
            err = "xing4_0 long prefill: " + aerr;
            return false;
        }
        --restored;
    }
    expert_cache_slots_actual = restored;
    global_expert_cache_active = true;
    for (int il = g.dense_blocks; il < g.trunk_blocks; ++il) {
        ExpertLayout layout = expert_full_solo[(std::size_t) il];
        layout.up_at = global_expert_cache.layout.up_at;
        layout.down_at = global_expert_cache.layout.down_at;
        layout.arena_bytes = global_expert_cache.layout.arena_bytes;
        expert_full[(std::size_t) il] = layout;
    }
    expert_full_arena = global_expert_cache.arena;
    std::fprintf(stderr,
                 "xing4_0 long prefill: restored %d slots/layer (%zu MiB pool, %zu MiB free before the pool)%s\n",
                 restored, global_expert_cache.layout.arena_bytes >> 20, free_before >> 20,
                 restored == prefill_lent_slots ? "" : " (fewer than requested)");
    return true;
}

void Model::Impl::reprofile(bool force) {
    GlobalExpertCache& gc = global_expert_cache;
    if (!global_expert_cache_active || !gc.profile || gc.n_expert <= 0) return;
    if (!force && gc.lookups - gc.profile_at < gc.profile_interval) return;
    // A few generated tokens do not make a profile.  Wait for about a dozen tokens before pinning anything, so a
    // short warm-up request cannot freeze an accidental set of experts for the next one.
    if (gc.lookups < 2048) {
        std::fill(gc.pinned.begin(), gc.pinned.end(), 0);
        gc.profile_at = gc.lookups;
        return;
    }
    std::fill(gc.pinned.begin(), gc.pinned.end(), 0);
    if (gc.pin_global && gc.pin_budget > 0) {
        // Slots are shared by every layer, so rank the (layer, expert) keys against each other.  A layer whose
        // routing is concentrated keeps more slots; a flat layer gives them back.  The dynamic reserve below the
        // pinned budget stays available for the long tail without evicting a pinned key.
        std::vector<std::pair<uint32_t, uint32_t>> items;
        items.reserve(gc.freq.size());
        for (std::size_t key = 0; key < gc.freq.size(); ++key)
            if (gc.freq[key] != 0) items.emplace_back(gc.freq[key], (uint32_t) key);
        std::sort(items.begin(), items.end(), [](const auto& a, const auto& b) {
            return a.first != b.first ? a.first > b.first : a.second < b.second;
        });
        const std::size_t n = std::min(items.size(), (std::size_t) gc.pin_budget);
        for (std::size_t i = 0; i < n; ++i) gc.pinned[items[i].second] = 1;
    } else {
        std::vector<int> order((std::size_t) gc.n_expert);
        for (int layer = 0; layer < gc.routed_layers; ++layer) {
            const std::size_t base = (std::size_t) layer * gc.n_expert;
            for (int e = 0; e < gc.n_expert; ++e) order[(std::size_t) e] = e;
            std::sort(order.begin(), order.end(), [&](int a, int b) {
                const std::size_t ka = base + (std::size_t) a, kb = base + (std::size_t) b;
                return gc.freq[ka] != gc.freq[kb] ? gc.freq[ka] > gc.freq[kb] : ka < kb;
            });
            for (int i = 0; i < gc.pin_per_layer; ++i) {
                const std::size_t key = base + (std::size_t) order[(std::size_t) i];
                if (gc.freq[key] != 0) gc.pinned[key] = 1;
            }
        }
    }
    gc.profile_at = gc.lookups;
}

void Model::Impl::begin_request() { reprofile(true); }

bool Model::Impl::forward(const std::vector<int32_t>& tokens, std::vector<float>& logits, std::string& err,
                          const ForwardOptions& opt) {
    logits.clear();
    err.clear();
    try {
        const Geometry& g = this->g;
        const int nt = (int) tokens.size();
        const std::size_t stage_hits0 = global_expert_cache.hits;
        const std::size_t stage_misses0 = global_expert_cache.misses;
        const auto t_fwd = std::chrono::steady_clock::now();
        auto chunk_ms = [&t_fwd] {
            return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_fwd).count();
        };
        static const bool chunk_time = std::getenv("XING4_CHUNK_TIME") != nullptr;
        if (nt <= 0) {
            err = "forward_prefill: the chunk is empty";
            return false;
        }
        if (g.hc_mult <= 0 || g.hidden_dim <= 0 || g.qk_head_dim <= g.rope_dim || g.v_head_dim <= 0) {
            err = "forward_prefill: the geometry is not a Xing4 decoder";
            return false;
        }
        const int n_embd = g.hidden_dim, hc = g.hc_mult, d = g.hidden_dim;
        const int qk = g.qk_head_dim, qkr = g.rope_dim, qkn = qk - qkr;
        if (opt.cache != nullptr &&
            (opt.cache->n_blocks < g.trunk_blocks || opt.cache->kv_lora != g.kv_lora_rank ||
             opt.cache->n_rot != g.rope_dim)) {
            err = "forward_prefill: the KV cache is not shaped for this model";
            return false;
        }
        const int n_kv = opt.cache != nullptr ? opt.cache->len + nt : nt;
        const int kv_stride = opt.cache != nullptr ? opt.cache->max_tokens : nt;
        const int base_pos = opt.cache != nullptr ? opt.cache->len : opt.first_pos;
        if (n_kv > kv_stride) {
            err = "forward_prefill: the cache holds " + std::to_string(kv_stride) + " positions and this call needs " +
                  std::to_string(n_kv);
            return false;
        }
        // Reserve the MLA expansion buffer while the card is still empty. It is process-wide and reused by every
        // chunk, but allocating it after the 3 GiB layer scratch is what made a single 4.3K chunk fall back to the
        // absorbed path with no error. Strict mode turns a failed reservation into this request's error.
        if (opt.cache != nullptr) {
            std::int64_t pre_heads = 0;
            for (const LayerSpec& ls : g.layers) pre_heads = std::max<std::int64_t>(pre_heads, ls.n_heads);
            std::string reserve_err;
            if (!xing4_0::mla_prefill_reserve((int) pre_heads, g.kv_lora_rank, qkn, qkr, g.v_head_dim, n_kv, nt,
                                              reserve_err)) {
                err = "forward_prefill: " + reserve_err;
                return false;
            }
        }
        // The prompt GEMM context goes up before the per-request scratch: the arenas are small, and the
        // scratch allocation below is what presses against the card's memory ceiling.
        xing4_0::MatCtx* mc = nullptr;
        if (nt > xing4_0::gemm_t()) {
            std::int64_t heads = 0;
            for (const LayerSpec& ls : g.layers) heads = std::max<std::int64_t>(heads, ls.n_heads);
            const std::int64_t widest = std::max<std::int64_t>({
                (std::int64_t) n_embd, (std::int64_t) g.q_lora_rank, (std::int64_t) g.dense_ff,
                (std::int64_t) g.v_head_dim * heads, (std::int64_t) g.qk_head_dim * heads,
                (std::int64_t) g.kv_lora_rank + g.rope_dim, (std::int64_t) n_embd * hc});
            const std::int64_t welems = std::max<std::int64_t>({
                (std::int64_t) g.dense_ff * n_embd,
                (std::int64_t) g.q_lora_rank * g.qk_head_dim * heads,
                (std::int64_t) g.v_head_dim * heads * n_embd});
            std::string merr;
            mc = xing4_0::mat_ctx(nt, widest, welems, stream, merr);
            if (mc == nullptr) {
                static int said = 0;
                if (said++ == 0)
                    std::fprintf(stderr, "xing4_0: the prompt's GEMM backend could not be built for %d-token "
                                         "chunks, so they run on the matvecs - %s\n", nt, merr.c_str());
            }
        }
        if (overlap_copies && g.n_experts > 0 && g.top_k > 0) {
            const std::size_t pairs = (std::size_t) nt * (std::size_t) g.top_k;
            if (pairs > overlap_host_pairs) {
                if (overlap_host_ids != nullptr) {
                    cudaFreeHost(overlap_host_ids);
                    overlap_host_ids = nullptr;
                }
                if (overlap_host_slots != nullptr) {
                    cudaFreeHost(overlap_host_slots);
                    overlap_host_slots = nullptr;
                }
                overlap_host_pairs = 0;
                if (cudaHostAlloc(reinterpret_cast<void**>(&overlap_host_ids), pairs * sizeof(int32_t),
                                  cudaHostAllocDefault) != cudaSuccess ||
                    cudaHostAlloc(reinterpret_cast<void**>(&overlap_host_slots), pairs * sizeof(int32_t),
                                  cudaHostAllocDefault) != cudaSuccess) {
                    if (overlap_host_ids != nullptr) {
                        cudaFreeHost(overlap_host_ids);
                        overlap_host_ids = nullptr;
                    }
                    if (overlap_host_slots != nullptr) {
                        cudaFreeHost(overlap_host_slots);
                        overlap_host_slots = nullptr;
                    }
                    err = "forward_prefill: cannot allocate the pinned routing buffers";
                    return false;
                }
                overlap_host_pairs = pairs;
            }
        }

        int n_ff = g.dense_ff, n_expert = 0, top_k = 0, n_shared_ff = 0;
        LayerGpuShape shape{};
        shape.n_tok = nt;
        shape.n_embd = n_embd;
        shape.hc = hc;
        shape.rms_eps = g.rms_norm_eps;
        shape.sinkhorn_iters = g.sinkhorn_iters;
        shape.hc_eps = g.hc_eps;
        shape.clamp_min = g.hc_clamp_min;
        shape.clamp_max = g.hc_clamp_max;
        shape.n_head = g.layers[0].n_heads;
        shape.q_lora = g.q_lora_rank;
        shape.kv_lora = g.kv_lora_rank;
        shape.qk_nope = qkn;
        shape.qk_rope = qkr;
        shape.v_head = g.v_head_dim;
        shape.n_ff = n_ff;
        shape.n_expert = n_expert;
        shape.top_k = top_k;
        shape.n_shared_ff = n_shared_ff;
        shape.routed_scale = g.routed_scale;
        shape.rope_base = g.rope_theta_sparse;
        // Hugging Face's Xing4_0Attention.scaling = qk_head_dim^-0.5 * mscale(factor)^2 (mscale_all_dim = 1), while
        // its cos/sin carry no magnitude. make_rope_scaling() takes the same split, so the factor lands here once.
        const double yarn_mscale = 1.0 + 0.1 * std::log((double) g.rope_factor);
        shape.kq_scale = (float) (yarn_mscale * yarn_mscale / std::sqrt((double) g.qk_head_dim));
        shape.n_kv = n_kv;
        shape.kv_stride = kv_stride;
        shape.mla_prefill_unabsorbed =
            opt.cache != nullptr && xing4_0::mla_prefill_unabsorbed_only(shape.n_head, shape.kv_lora, shape.qk_nope,
                                                                         shape.qk_rope, shape.v_head, n_kv, nt);
        std::size_t scratch_bytes = layer_gpu_scratch_bytes(shape);
        shape.n_ff = g.expert_ff;
        shape.n_expert = g.n_experts;
        shape.top_k = g.top_k;
        shape.n_shared_ff = g.expert_ff * g.n_shared_experts;
        scratch_bytes = std::max(scratch_bytes, layer_gpu_scratch_bytes(shape));

        void* scratch = prefill_scratch;
        if (prefill_scratch_bytes < scratch_bytes) {
            if (prefill_scratch != nullptr) cudaFree(prefill_scratch);
            prefill_scratch = nullptr;
            prefill_scratch_bytes = 0;
            if (cudaMalloc(&prefill_scratch, scratch_bytes) == cudaSuccess) {
                prefill_scratch_bytes = scratch_bytes;
                scratch = prefill_scratch;
            }
        }
        if (scratch == nullptr) {
            err = "forward_prefill: cannot allocate the " + std::to_string(scratch_bytes >> 20) +
                  " MiB layer scratch: " + cudaGetErrorString(cudaGetLastError());
            return false;
        }
        if (chunk_time) std::fprintf(stderr, "xing4 chunk %d scratch: %.1f MiB\n", nt, (double) scratch_bytes / 1048576.0);
        const std::size_t embed_bytes = xing4_0::embed_tokens_scratch_bytes(n_embd, nt);
        if (embed_bytes > scratch_bytes) {
            err = "forward_prefill: the embedding scratch does not fit the layer scratch";
            return false;
        }
        void* embed_scratch = scratch;  // the layer loop starts after embedding has finished

        const std::size_t streams_bytes = (std::size_t) nt * hc * d * sizeof(float);
        float *streams_a = nullptr, *streams_b = nullptr;
        const bool graph_decode = decode_graph_on() && nt == 1 && opt.cache != nullptr;
        const bool req_pool = req_pool_on() || graph_decode;   // a captured graph bakes the stream addresses
        if (req_pool) {
            if (prefill_streams_bytes < streams_bytes) {
                if (prefill_streams_a != nullptr) cudaFree(prefill_streams_a);
                if (prefill_streams_b != nullptr) cudaFree(prefill_streams_b);
                prefill_streams_a = prefill_streams_b = nullptr;
                prefill_streams_bytes = 0;
                if (cudaMalloc(&prefill_streams_a, streams_bytes) != cudaSuccess ||
                    cudaMalloc(&prefill_streams_b, streams_bytes) != cudaSuccess) {
                    const cudaError_t e = cudaGetLastError();
                    std::size_t free_bytes = 0, total_bytes = 0;
                    (void) cudaMemGetInfo(&free_bytes, &total_bytes);
                    if (prefill_streams_a != nullptr) cudaFree(prefill_streams_a);
                    if (prefill_streams_b != nullptr) cudaFree(prefill_streams_b);
                    prefill_streams_a = prefill_streams_b = nullptr;
                    (void) cudaGetLastError();
                    err = "forward_prefill: cannot allocate the " + std::to_string(streams_bytes >> 20) +
                          " MiB stream state (" + std::to_string(free_bytes >> 20) + " MiB free): " +
                          cudaGetErrorString(e);
                    return false;
                }
                prefill_streams_bytes = streams_bytes;
            }
            streams_a = static_cast<float*>(prefill_streams_a);
            streams_b = static_cast<float*>(prefill_streams_b);
        } else if (cudaMalloc(&streams_a, streams_bytes) != cudaSuccess ||
                   cudaMalloc(&streams_b, streams_bytes) != cudaSuccess) {
            const cudaError_t e = cudaGetLastError();
            std::size_t free_bytes = 0, total_bytes = 0;
            (void) cudaMemGetInfo(&free_bytes, &total_bytes);
            err = "forward_prefill: cannot allocate the " + std::to_string(streams_bytes >> 20) +
                  " MiB stream state (" + std::to_string(free_bytes >> 20) + " MiB free): " +
                  cudaGetErrorString(e);
            if (streams_a) cudaFree(streams_a);
            if (streams_b) cudaFree(streams_b);
            return false;
        }
        std::unique_ptr<void, void (*)(void*)> a_guard(req_pool ? nullptr : streams_a, [](void* p) { cudaFree(p); });
        std::unique_ptr<void, void (*)(void*)> b_guard(req_pool ? nullptr : streams_b, [](void* p) { cudaFree(p); });
        if (chunk_time) std::fprintf(stderr, "xing4 chunk %d alloc streams (%zu MiB): %.1f ms\n", nt, streams_bytes >> 20, chunk_ms());

        std::vector<int32_t> positions((std::size_t) nt);
        for (int i = 0; i < nt; ++i) positions[(std::size_t) i] = base_pos + i;
        // Decode keeps one set of position/routing buffers: a per-token cudaMalloc/cudaFree plus a 32K-entry
        // identity table upload costs host time in every inter-token gap for values that never change.
        const bool dec_pool = nt == 1 && opt.cache != nullptr;
        int32_t* d_pos = nullptr;
        std::unique_ptr<void, void (*)(void*)> pos_guard(nullptr, [](void* p) { cudaFree(p); });
        if (dec_pool) {
            if (dec_pos == nullptr && cudaMalloc(&dec_pos, sizeof(int32_t)) != cudaSuccess) {
                err = "forward_prefill: cannot allocate the decode position buffer";
                return false;
            }
            d_pos = dec_pos;
        } else {
            if (cudaMalloc(&d_pos, (std::size_t) nt * sizeof(int32_t)) != cudaSuccess) {
                err = "forward_prefill: cannot allocate the positions";
                return false;
            }
            pos_guard = std::unique_ptr<void, void (*)(void*)>(d_pos, [](void* p) { cudaFree(p); });
        }
        if (cudaMemcpy(d_pos, positions.data(), (std::size_t) nt * sizeof(int32_t), cudaMemcpyHostToDevice) !=
            cudaSuccess) {
            err = "forward_prefill: cannot upload the positions";
            return false;
        }
        int32_t* d_kv_pos = nullptr;
        std::unique_ptr<void, void (*)(void*)> kvpos_guard(nullptr, [](void* p) { cudaFree(p); });
        if (dec_pool) {
            if (dec_kv_pos_len < (std::size_t) kv_stride) {
                if (dec_kv_pos != nullptr) cudaFree(dec_kv_pos);
                dec_kv_pos = nullptr;
                dec_kv_pos_len = 0;
                std::vector<int32_t> kv_pos((std::size_t) kv_stride);
                for (int i = 0; i < kv_stride; ++i) kv_pos[(std::size_t) i] = i;
                if (cudaMalloc(&dec_kv_pos, (std::size_t) kv_stride * sizeof(int32_t)) != cudaSuccess ||
                    cudaMemcpy(dec_kv_pos, kv_pos.data(), (std::size_t) kv_stride * sizeof(int32_t),
                               cudaMemcpyHostToDevice) != cudaSuccess) {
                    err = "forward_prefill: cannot upload the KV slot table";
                    if (dec_kv_pos != nullptr) cudaFree(dec_kv_pos);
                    dec_kv_pos = nullptr;
                    return false;
                }
                dec_kv_pos_len = (std::size_t) kv_stride;
            }
            d_kv_pos = dec_kv_pos;
        } else {
            std::vector<int32_t> kv_pos((std::size_t) kv_stride);
            for (int i = 0; i < kv_stride; ++i) kv_pos[(std::size_t) i] = i;
            if (cudaMalloc(&d_kv_pos, (std::size_t) kv_stride * sizeof(int32_t)) != cudaSuccess ||
                cudaMemcpy(d_kv_pos, kv_pos.data(), (std::size_t) kv_stride * sizeof(int32_t),
                           cudaMemcpyHostToDevice) != cudaSuccess) {
                err = "forward_prefill: cannot upload the KV slot table";
                return false;
            }
            kvpos_guard = std::unique_ptr<void, void (*)(void*)>(d_kv_pos, [](void* p) { cudaFree(p); });
        }
        int32_t* d_ids = nullptr;
        float* d_weights = nullptr;
        std::unique_ptr<void, void (*)(void*)> ids_guard(nullptr, [](void* p) { cudaFree(p); });
        std::unique_ptr<void, void (*)(void*)> weights_guard(nullptr, [](void* p) { cudaFree(p); });
        if (g.n_experts > 0 && g.top_k > 0) {
            const std::size_t pairs = (std::size_t) nt * g.top_k;
            if (dec_pool) {
                if (dec_pairs < pairs) {
                    if (dec_ids != nullptr) cudaFree(dec_ids);
                    if (dec_weights != nullptr) cudaFree(dec_weights);
                    dec_ids = nullptr;
                    dec_weights = nullptr;
                    dec_pairs = 0;
                    if (cudaMalloc(&dec_ids, pairs * sizeof(int32_t)) != cudaSuccess ||
                        cudaMalloc(&dec_weights, pairs * sizeof(float)) != cudaSuccess) {
                        err = "forward_prefill: cannot allocate the decode routing outputs";
                        if (dec_ids != nullptr) cudaFree(dec_ids);
                        if (dec_weights != nullptr) cudaFree(dec_weights);
                        dec_ids = nullptr;
                        dec_weights = nullptr;
                        return false;
                    }
                    dec_pairs = pairs;
                }
                d_ids = dec_ids;
                d_weights = dec_weights;
            } else if (cudaMalloc(&d_ids, pairs * sizeof(int32_t)) == cudaSuccess &&
                       cudaMalloc(&d_weights, pairs * sizeof(float)) == cudaSuccess) {
                ids_guard = std::unique_ptr<void, void (*)(void*)>(d_ids, [](void* p) { cudaFree(p); });
                weights_guard = std::unique_ptr<void, void (*)(void*)>(d_weights, [](void* p) { cudaFree(p); });
            } else {
                if (d_ids != nullptr) cudaFree(d_ids);
                if (d_weights != nullptr) cudaFree(d_weights);
                err = "forward_prefill: cannot allocate the routing outputs";
                return false;
            }
        }

        if (graph_decode) {
            if (layer_graphs == nullptr) layer_graphs = layer_gpu_graphs_new();
            if (dec_nkv == nullptr && cudaMalloc(&dec_nkv, sizeof(int32_t)) != cudaSuccess) {
                err = "forward_prefill: cannot allocate the decode length counter";
                return false;
            }
            if (cudaMemcpyAsync(dec_nkv, &n_kv, sizeof(int32_t), cudaMemcpyHostToDevice, stream) != cudaSuccess) {
                err = "forward_prefill: cannot upload the decode length";
                return false;
            }
            if (layer_graphs == nullptr) {
                std::fprintf(stderr, "xing4_0: STRATA_XING4_GRAPH is set, but the graph cache could not be allocated; "
                                     "using the eager decode path\n");
            }
        }
        xing4_0::embed_tokens(token_embd.p, token_embd.type, tokens.data(), n_embd, hc, nt, streams_a,
                                embed_scratch, stream);

        float* cur = streams_a;
        float* next = streams_b;
        // XING4_DEBUG_STATE=<dir>: write every token's hc streams after the embedding and after each block, so a
        // Hugging Face per-layer capture can be diffed against the engine one block at a time.
        const char* debug_dir = std::getenv("XING4_DEBUG_STATE");
        std::vector<float> debug_host;
        auto dump_state = [&](const char* tag) {
            if (debug_dir == nullptr) return;
            debug_host.resize((std::size_t) nt * hc * n_embd);
            if (cudaMemcpy(debug_host.data(), cur, debug_host.size() * sizeof(float), cudaMemcpyDeviceToHost) !=
                cudaSuccess)
                return;
            char suffix[32];
            std::snprintf(suffix, sizeof(suffix), "_kv%05d", n_kv);
            const std::string path = std::string(debug_dir) + "/" + tag + suffix + ".bin";
            if (FILE* f = std::fopen(path.c_str(), "wb"); f != nullptr) {
                std::fwrite(debug_host.data(), sizeof(float), debug_host.size(), f);
                std::fclose(f);
            }
        };
        dump_state("embed");
        const int kv_fmt = opt.cache != nullptr ? xing4_0::kv_format(*opt.cache) : xing4_0::kKvF32;
        bool borrowed_full_arena = false;
        // Full-expert staging uploads all 64 experts of a layer.  When a prompt chunk selects more experts than the
        // cache can hold, every layer takes that full path and the upload of the NEXT layer does not depend on this
        // layer's routing: prefetch it into the other half of a two-window arena while this layer computes.
        const int routed_layer_count = g.trunk_blocks - g.dense_blocks;
        bool full_path = false;
        if (routed_layer_count > 0 && g.n_experts > 0 && g.top_k > 0) {
            const int capacity = global_expert_cache_active
                                     ? expert_cache_slots_actual
                                     : expert_cache[(std::size_t) g.dense_blocks].layout.slots;
            full_path = (std::size_t) nt * (std::size_t) g.top_k > (std::size_t) std::max(0, capacity);
        }
        // A layer can select every expert, and the gather list is read asynchronously by the H2D copy.  Give every
        // layer its own tiny list (at most 64 * 64 * 2 int32) instead of overwriting a shared pinned buffer while a
        // previous layer's copy is still in flight.
        int32_t* pair_host = nullptr;
        int32_t* pair_dev = nullptr;
        std::size_t pair_stride = 0;
        const bool pair_buffers = stage_cache && global_expert_cache_active && full_path && g.n_experts > 0;
        if (pair_buffers) {
            pair_stride = (std::size_t) g.n_experts * 2u;
            const std::size_t pair_bytes = (std::size_t) g.trunk_blocks * pair_stride * sizeof(int32_t);
            if (cudaHostAlloc(reinterpret_cast<void**>(&pair_host), pair_bytes, cudaHostAllocDefault) != cudaSuccess ||
                cudaMalloc(reinterpret_cast<void**>(&pair_dev), pair_bytes) != cudaSuccess) {
                if (pair_host != nullptr) cudaFreeHost(pair_host);
                if (pair_dev != nullptr) cudaFree(pair_dev);
                (void) cudaGetLastError();
                err = "forward_prefill: cannot allocate the expert gather lists";
                return false;
            }
        }
        if (chunk_time) std::fprintf(stderr, "xing4 chunk %d alloc pairs: %.1f ms\n", nt, chunk_ms());
        std::unique_ptr<int32_t, void (*)(int32_t*)> pair_host_guard(pair_host, [](int32_t* p) {
            if (p != nullptr) cudaFreeHost(p);
        });
        std::unique_ptr<int32_t, void (*)(int32_t*)> pair_dev_guard(pair_dev, [](int32_t* p) {
            if (p != nullptr) cudaFree(p);
        });
        struct PrefetchWindow {
            uint8_t* arena = nullptr;
            int slot_base = 0;
        };
        PrefetchWindow pf[2];
        void* pf_second = nullptr;
        std::size_t pf_second_bytes = 0;
        // A lent prompt also uses the two-window prefetch: both windows start at base 0, which is exactly the
        // identity layout the fused prompt kernels expect, and the next layer uploads under this layer's compute.
        bool prefetch = stage_prefetch_on() && full_path && overlap_copies && copy_stream != nullptr;
        if (prefetch) {
            if (global_expert_cache_active && stage_cache) {
                // A dedicated second packed window: the global pool keeps serving decode untouched.
                pf[0] = {static_cast<uint8_t*>(expert_full_arena), 0};
                if (expert_full_bytes != 0 && cudaMalloc(&pf_second, expert_full_bytes) == cudaSuccess) {
                    pf[1] = {static_cast<uint8_t*>(pf_second), 0};
                } else {
                    (void) cudaGetLastError();
                    prefetch = false;
                }
            } else if (global_expert_cache_active) {
                if (global_expert_cache.layout.slots >= 2 * g.n_experts) {
                    pf[0] = {global_expert_cache.arena, 0};
                    pf[1] = {global_expert_cache.arena, g.n_experts};
                } else {
                    prefetch = false;
                }
            } else if (expert_full_arena != nullptr &&
                       (pf_second_bytes = std::max(expert_full_bytes,
                                                   fused_prompt ? expert_full_packed_bytes : std::size_t(0))) != 0 &&
                       cudaMalloc(&pf_second, pf_second_bytes) == cudaSuccess) {
                pf[0] = {static_cast<uint8_t*>(expert_full_arena), 0};
                pf[1] = {static_cast<uint8_t*>(pf_second), 0};
            } else {
                (void) cudaGetLastError();
                prefetch = false;
            }
        }
        if (chunk_time) std::fprintf(stderr, "xing4 chunk %d alloc prefetch window: %.1f ms\n", nt, chunk_ms());
        std::unique_ptr<void, void (*)(void*)> pf_second_guard(pf_second, [](void* p) {
            if (p != nullptr) cudaFree(p);
        });
        struct PrefetchEvents {
            cudaEvent_t ready[2] = {nullptr, nullptr};
            cudaEvent_t free_at[2] = {nullptr, nullptr};
            ~PrefetchEvents() {
                for (int i = 0; i < 2; ++i) {
                    if (ready[i] != nullptr) cudaEventDestroy(ready[i]);
                    if (free_at[i] != nullptr) cudaEventDestroy(free_at[i]);
                }
            }
        } pf_events;
        if (prefetch) {
            for (int i = 0; i < 2; ++i) {
                if (cudaEventCreateWithFlags(&pf_events.ready[i], cudaEventDisableTiming) != cudaSuccess ||
                    cudaEventCreateWithFlags(&pf_events.free_at[i], cudaEventDisableTiming) != cudaSuccess) {
                    (void) cudaGetLastError();
                    prefetch = false;
                    break;
                }
            }
        }
        if (prefetch) {
            std::string pf_err;
            const bool first_ok =
                global_expert_cache_active && stage_cache
                    ? prefetch_full_experts_cached(global_expert_cache,
                                                   expert_full[(std::size_t) g.dense_blocks],
                                                   g.dense_blocks - g.dense_blocks, pf[0].arena, copy_stream, pf_err)
                    : prefetch_full_experts(expert_full[(std::size_t) g.dense_blocks], pf[0].arena, pf[0].slot_base,
                                            copy_stream, pf_err);
            if (!first_ok ||
                cudaEventRecord(pf_events.ready[0], copy_stream) != cudaSuccess) {
                err = "forward_prefill: " + (pf_err.empty() ? std::string(cudaGetErrorString(cudaGetLastError()))
                                                            : pf_err);
                return false;
            }
        }
        if (chunk_time) std::fprintf(stderr, "xing4 chunk %d setup: %.1f ms\n", nt, chunk_ms());
        const double setup_ms = chunk_ms();
        for (int il = 0; il < g.trunk_blocks; ++il) {
            xing4_0::mat_pass_begin(mc);
            const bool dense = il < g.dense_blocks;
            shape.n_ff = dense ? g.dense_ff : g.expert_ff;
            shape.n_expert = dense ? 0 : g.n_experts;
            shape.top_k = dense ? 0 : g.top_k;
            shape.n_shared_ff = dense ? 0 : g.expert_ff * g.n_shared_experts;
            shape.layer_index = il;
            LayerGpuWeights w{};
            point(w, *layers[(std::size_t) il], dense);
            ExpertStageCtx expert_ctx;
            FullStageCtx full_ctx;
            MoeStage expert_stage;
            if (pair_host != nullptr && pair_dev != nullptr) {
                const std::size_t pair_off = (std::size_t) il * pair_stride;
                full_ctx.host_pairs = pair_host + pair_off;
                full_ctx.dev_pairs = pair_dev + pair_off;
                full_ctx.pair_capacity = g.n_experts;
            }
            if (overlap_copies && overlap_host_ids != nullptr && overlap_host_slots != nullptr &&
                overlap_host_pairs >= (std::size_t) nt * (std::size_t) g.top_k) {
                expert_stage.aux_stream = static_cast<void*>(copy_stream);
                expert_stage.route_ready_event = static_cast<void*>(overlap_route_ready);
                expert_stage.ids_ready_event = static_cast<void*>(overlap_ids_ready);
                expert_stage.copies_done_event = static_cast<void*>(overlap_copies_done);
                expert_stage.host_ids = overlap_host_ids;
                expert_stage.host_slots = overlap_host_slots;
            }
            if (verify_pipe) {
                expert_stage.verify_pipeline = true;
                expert_stage.verify_protect = &verify_protect;
                for (int t = 0; t < 4; ++t)
                    expert_stage.verify_events[t] = static_cast<void*>(verify_events[t]);
            }
            shape.moe_stage = nullptr;
            if (!dense) {
                expert_stage.identity_ids = false;
                // Decode fits a cache; a multi-token call can select more distinct experts than the cache holds,
                // and every one of them must survive until the single grouped launch at the end of the layer.
                const int cache_capacity = global_expert_cache_active ? expert_cache_slots_actual
                                                                      : expert_cache[(std::size_t) il].layout.slots;
                const bool cache_fits = (std::size_t) nt * (std::size_t) g.top_k <=
                                        (std::size_t) cache_capacity;
                if (cache_fits && global_expert_cache_active) {
                    if (!stage_for_global(global_expert_cache, expert_cache[(std::size_t) il].layout,
                                          il - g.dense_blocks, w.moe, expert_ctx, err))
                        return false;
                    expert_stage.fn = copy_routed_experts_global;
                    expert_stage.ctx = &expert_ctx;
                } else if (cache_fits) {
                    if (!stage_for_cache(expert_cache[(std::size_t) il], w.moe, expert_ctx, err)) return false;
                    expert_ctx.layer_ordinal = il - g.dense_blocks;
                    expert_stage.fn = copy_routed_experts;
                    expert_stage.ctx = &expert_ctx;
                } else {
                    const int r = il - g.dense_blocks;
                    const int b = r & 1;
                    if (prefetch) {
                        // Queue the NEXT layer before this one starts.  The next window was used by layer r-1,
                        // whose work is already ordered by free_at; waiting now would put the prefetch after the
                        // current layer and turn its H2D into pure idle time (it did: about 29 ms a layer).
                        const int nxt = il + 1;
                        if (nxt < g.trunk_blocks) {
                            const int nb = (nxt - g.dense_blocks) & 1;
                            std::string pf_err;
                            if (r >= 1 && cudaStreamWaitEvent(copy_stream, pf_events.free_at[nb], 0) != cudaSuccess) {
                                err = "forward_prefill: cannot order the prefetch window";
                                return false;
                            }
                            const bool queued =
                                global_expert_cache_active && stage_cache
                                    ? prefetch_full_experts_cached(global_expert_cache,
                                                                   expert_full[(std::size_t) nxt],
                                                                   nxt - g.dense_blocks, pf[nb].arena, copy_stream,
                                                                   pf_err)
                                    : prefetch_full_experts(expert_full[(std::size_t) nxt], pf[nb].arena,
                                                            pf[nb].slot_base, copy_stream, pf_err);
                            if (!queued || cudaEventRecord(pf_events.ready[nb], copy_stream) != cudaSuccess) {
                                err = "forward_prefill: " +
                                      (pf_err.empty() ? std::string(cudaGetErrorString(cudaGetLastError()))
                                                      : pf_err);
                                return false;
                            }
                        }
                        if (cudaStreamWaitEvent(stream, pf_events.ready[b], 0) != cudaSuccess) {
                            err = "forward_prefill: cannot wait for the prefetched expert window";
                            return false;
                        }
                        if (!stage_for_full(expert_full[(std::size_t) il], pf[b].arena, w.moe, full_ctx, err))
                            return false;
                        full_ctx.slot_base = pf[b].slot_base;
                        full_ctx.prefetched = true;
                    } else if (stage_cache && global_expert_cache_active) {
                        if (!stage_for_full(expert_full[(std::size_t) il], expert_full_arena, w.moe, full_ctx,
                                            err))
                            return false;
                        full_ctx.cache = &global_expert_cache;
                        full_ctx.layer_ordinal = il - g.dense_blocks;
                    } else if (!stage_for_full(expert_full[(std::size_t) il], expert_full_arena, w.moe, full_ctx,
                                               err)) {
                        return false;
                    }
                    if (expert_full_arena == global_expert_cache.arena) borrowed_full_arena = true;
                    expert_stage.fn = full_ctx.cache != nullptr ? copy_routed_experts_full_cached
                                                                : copy_routed_experts_full;
                    expert_stage.ctx = &full_ctx;
                    expert_stage.identity_ids = !full_ctx.prefetched || full_ctx.slot_base == 0;
                    expert_stage.direct_ids = direct_ids_on() && full_ctx.prefetched && full_ctx.slot_base == 0;
                }
                // The verifier only needs the protection set when the cache may evict; the full arena never does.
                if (expert_stage.fn != copy_routed_experts_full &&
                    expert_stage.fn != copy_routed_experts_full_cached)
                    expert_ctx.protect = &verify_protect;
                shape.moe_stage = &expert_stage;
            }
            const void* cache_cmpr = opt.cache != nullptr ? opt.cache->kv_cmpr[(std::size_t) il] : nullptr;
            const void* cache_pe = opt.cache != nullptr ? opt.cache->k_pe[(std::size_t) il] : nullptr;
            if (!layer_forward(cur, d_pos, d_kv_pos, cache_cmpr, cache_pe, kv_fmt, n_kv, kv_stride, w, shape, next,
                               d_ids, d_weights, scratch, stream, mc, true,
                               graph_decode ? dec_nkv : nullptr,
                               graph_decode ? layer_graphs : nullptr)) {
                err = "forward_prefill: block " + std::to_string(il) + " refused the shape";
                return false;
            }
            std::swap(cur, next);
            if (prefetch && !dense) {
                const int b = (il - g.dense_blocks) & 1;
                if (cudaEventRecord(pf_events.free_at[b], stream) != cudaSuccess) {
                    err = "forward_prefill: cannot mark the used expert window";
                    return false;
                }
            }
            {
                char tag[16];
                std::snprintf(tag, sizeof(tag), "layer%02d", il);
                dump_state(tag);
            }
        }
        pgemm::profile_dump();
        layer_stage_dump();
        if (chunk_time) std::fprintf(stderr, "xing4 chunk %d layers: %.1f ms\n", nt, chunk_ms() - setup_ms);

        const int rows = opt.want_logits ? (opt.logits_last_only ? 1 : nt) : 0;
        float* d_logits = nullptr;
        // Pooled across calls (a decode token no longer mallocs and frees its 512 KiB row); the caller
        // that borrows it through `device_logits_out` keeps it valid until the next forward.
        {
            const std::size_t logits_bytes = (std::size_t) rows * g.vocab_size * sizeof(float);
            if (logits_bytes > 0) {
                if (logits_pool_bytes < logits_bytes) {
                    if (logits_pool != nullptr) cudaFree(logits_pool);
                    logits_pool = nullptr;
                    logits_pool_bytes = 0;
                    if (cudaMalloc(&logits_pool, logits_bytes) == cudaSuccess) {
                        logits_pool_bytes = logits_bytes;
                    } else {
                        (void) cudaGetLastError();
                    }
                }
                d_logits = logits_pool;
            }
            if (rows != 0 && d_logits == nullptr) {
                err = "forward_prefill: cannot allocate " +
                      std::to_string(((std::size_t) rows * g.vocab_size * 4) >> 20) + " MiB of logits";
                return false;
            }
        }
        if (rows != 0 || opt.hidden_out != nullptr) {
            const std::size_t head_bytes = output_head_mean_scratch_bytes(n_embd, nt);
            if (head_bytes > scratch_bytes) {
                err = "forward_prefill: the output-head scratch does not fit the layer scratch";
                return false;
            }
            void* head_scratch = scratch;  // the last layer has finished
            output_head_mean(cur, output_norm.as<float>(), output.p, output.type, n_embd, hc, g.vocab_size, nt,
                             g.rms_norm_eps, d_logits, rows, opt.hidden_out, head_scratch, stream);
        }
        if (cudaStreamSynchronize(stream) != cudaSuccess) {
            err = std::string("forward_prefill: the device pass failed: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
        if (borrowed_full_arena)
            release_global_staging(global_expert_cache, g.n_experts, prefetch ? 2 : 1);
        if (rows != 0 && opt.device_logits_out != nullptr) {
            // The caller samples on the device: hand the row over still on the GPU (it is synchronized
            // above). Borrowed until the next forward, which reuses the same pooled buffer.
            *opt.device_logits_out = d_logits;
        } else if (rows != 0) {
            logits.resize((std::size_t) rows * g.vocab_size);
            if (cudaMemcpy(logits.data(), d_logits, logits.size() * sizeof(float), cudaMemcpyDeviceToHost) !=
                cudaSuccess) {
                err = "forward_prefill: the logits copy failed";
                return false;
            }
        }
        if (opt.cache != nullptr) opt.cache->len += nt;
        if (global_expert_cache_active && global_expert_cache.profile) reprofile(false);
        if (std::getenv("XING4_STAGE_STATS") != nullptr && global_expert_cache_active) {
            const std::size_t per = global_expert_cache.layout.gate_one + global_expert_cache.layout.up_one +
                                    global_expert_cache.layout.down_one;
            const std::size_t miss = global_expert_cache.misses - stage_misses0;
            std::fprintf(stderr, "xing4 prompt stage: %d tok, %zu hits, %zu misses, %.1f MiB uploaded\n", nt,
                         global_expert_cache.hits - stage_hits0, miss, (double) (miss * per) / 1048576.0);
        }
        return true;
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
}

Model::Model(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
Model::~Model() = default;

const Geometry& Model::geometry() const { return impl_->g; }

bool Model::forward(const std::vector<int32_t>& tokens, std::vector<float>& logits, std::string& err,
                    const ForwardOptions& opt) {
    return impl_->forward(tokens, logits, err, opt);
}

void Model::begin_request() { impl_->begin_request(); }
bool Model::begin_prefill(int tokens, int& chunk, std::string& err) {
    return impl_->begin_prefill(tokens, chunk, err);
}
bool Model::end_prefill(std::string& err) { return impl_->end_prefill(err); }

bool Model::mtp_loaded() const { return impl_->mtp != nullptr; }

bool Model::mtp_forward(const std::vector<int32_t>& tokens, const float* seeds, xing4_0::KvCache& cache,
                        std::vector<float>* logits_last, float* hidden_last, std::string& err) {
    if (!impl_->mtp) {
        err = "MTP was not loaded (start with --spec N)";
        return false;
    }
    return impl_->mtp->forward(tokens, seeds, cache, logits_last, hidden_last, err);
}

std::unique_ptr<Model> Model::load(const std::string& gguf_path, const Geometry& g, std::string& err,
                                   const LoadOptions& load_opt) {
    err.clear();
    if (g.hc_mult <= 0 || g.hidden_dim <= 0 || g.qk_head_dim <= g.rope_dim || g.v_head_dim <= 0) {
        err = "Model::load: the geometry is not a Xing4 decoder";
        return nullptr;
    }
    kernels::RopeScaling scaling;
    const std::string rope_err = make_rope_scaling(g, scaling);
    if (!rope_err.empty()) {
        err = "Model::load: " + rope_err;
        return nullptr;
    }
    kernels::rope_scaling_set(scaling);   // process-wide; set before the first kernel launches
    try {
        auto impl = std::make_unique<Impl>(GgufModel::open(gguf_path), g);
        const char* token_host_env = std::getenv("STRATA_XING4_TOKEN_EMBD_HOST");
        const bool token_host = token_host_env != nullptr && std::atoi(token_host_env) != 0;
        bool token_ok = token_host && upload_host(impl->model, "token_embd.weight", impl->token_embd, err);
        if (!token_ok) {
            err.clear();
            token_ok = upload(impl->model, "token_embd.weight", impl->token_embd, err);
        }
        if (token_host && impl->token_embd.host != nullptr)
            std::fprintf(stderr, "xing4_0: token embedding is mapped from pinned host memory\n");
        if (!token_ok ||
            !upload(impl->model, "output.weight", impl->output, err) ||
            !upload(impl->model, "output_norm.weight", impl->output_norm, err))
            return nullptr;
        if (!xing4_0::own::mmvq_supported(impl->output.type)) {
            err = "Model::load: the output head is not Q8_0, Q4_K, Q6_K or IQ4_XS";
            return nullptr;
        }
        impl->layers.resize((std::size_t) g.trunk_blocks);
        for (int il = 0; il < g.trunk_blocks; ++il) {
            impl->layers[(std::size_t) il] = std::make_unique<LayerW>();
            if (!load_layer(impl->model, il, il < g.dense_blocks, *impl->layers[(std::size_t) il], err)) {
                err = "block " + std::to_string(il) + ": " + err;
                return nullptr;
            }
        }
        if (load_opt.enable_mtp) {
            impl->mtp = Mtp::load(impl->model, g, impl->token_embd.p, impl->token_embd.type, impl->output.p,
                                  impl->output.type, err);
            if (!impl->mtp) return nullptr;
            const std::string nextn_prefix = "blk." + std::to_string(g.trunk_blocks) + ".nextn.";
            const bool has_nextn_weights =
                impl->model.find(nextn_prefix + "embed_tokens.weight") != nullptr &&
                impl->model.find(nextn_prefix + "shared_head_head.weight") != nullptr;
            std::fprintf(stderr, "xing4_0 MTP: block %d resident, %zu MiB (%s)\n", g.trunk_blocks,
                         impl->mtp->weight_bytes() >> 20,
                         has_nextn_weights ? "nextn embedding and head"
                                           : "trunk embedding and head shared");
        }
        impl->expert_cache.resize((std::size_t) g.trunk_blocks);
        impl->expert_full.resize((std::size_t) g.trunk_blocks);
        impl->expert_full_solo.resize((std::size_t) g.trunk_blocks);
        const int routed_layers = std::max(0, g.trunk_blocks - g.dense_blocks);
        std::size_t slot_bytes_total = 0;
        bool full_iq4xs = routed_layers > 0 && g.n_experts <= 64;
        for (int il = g.dense_blocks; il < g.trunk_blocks; ++il) {
            LayerExpertCache& c = impl->expert_cache[(std::size_t) il];
            ExpertLayout& full = impl->expert_full[(std::size_t) il];
            ExpertLayout unit;
            if (!expert_layout(impl->model, il, g.n_experts, g.hidden_dim, g.expert_ff, 1, unit, err) ||
                !expert_layout(impl->model, il, g.n_experts, g.hidden_dim, g.expert_ff, g.n_experts, full, err)) {
                err = "block " + std::to_string(il) + ": " + err;
                return nullptr;
            }
            slot_bytes_total += unit.gate_one + unit.up_one + unit.down_one;
            impl->expert_full_bytes = std::max(impl->expert_full_bytes, full.arena_bytes);
            impl->expert_full_solo[(std::size_t) il] = full;
            full_iq4xs = full_iq4xs && unit.type == own::kTypeIQ4_XS;
        }

        // A global pool can lend its first n_expert slots to the prompt's full-expert staging, so the dedicated
        // full arena is only needed for the per-layer fallback.  Decide this before sizing the pool.
        bool use_global_cache = load_opt.global_expert_cache && routed_layers > 0 && g.n_experts > 0;
        ExpertLayout global_unit;
        if (use_global_cache) {
            bool uniform = true;
            for (int il = g.dense_blocks; il < g.trunk_blocks; ++il) {
                LayerExpertCache& c = impl->expert_cache[(std::size_t) il];
                if (!expert_layout(impl->model, il, g.n_experts, g.hidden_dim, g.expert_ff, 1, c.layout, err)) {
                    err = "block " + std::to_string(il) + ": " + err;
                    return nullptr;
                }
                if (il == g.dense_blocks) {
                    global_unit = c.layout;
                } else if (c.layout.gate_one != global_unit.gate_one || c.layout.up_one != global_unit.up_one ||
                           c.layout.down_one != global_unit.down_one || c.layout.type != global_unit.type ||
                           c.layout.n_expert != global_unit.n_expert) {
                    uniform = false;
                }
            }
            if (!uniform) {
                std::fprintf(stderr,
                             "xing4_0 expert cache: global policy needs one expert shape for every routed layer; "
                             "falling back to per-layer pools\n");
                use_global_cache = false;
            }
        }
        if (use_global_cache) {
            const char* sc = std::getenv("STRATA_XING4_STAGE_CACHE");
            impl->stage_cache = sc != nullptr && *sc != '\0' && *sc != '0';
        }

        // STRATA_XING4_MOE_FUSED: give the prompt's full arena the fused kernels' per-expert blob layout (gate, up
        // and down of one expert side by side).  Decode pools and the global cache keep the three-plane layout;
        // the prompt therefore gets its own 64-slot arena instead of borrowing the pool's first slots.  The staged
        // fill copies planar cache slots into packed prompt blobs, so stage cache and fused can coexist.
        const char* fz_env = std::getenv("STRATA_XING4_MOE_FUSED");
        const bool fz_want = fz_env != nullptr && *fz_env != '\0' && *fz_env != '0';
        bool fz_on = false;
#if !defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_USE_HIP)
        if (fz_want && full_iq4xs &&
            strata::prefill::fused_xing4::native_supported(own::kTypeIQ4_XS, own::kTypeIQ4_XS))
            fz_on = true;
#endif
        if (fz_want) {
            if (!fz_on)
#if !defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_USE_HIP)
                strata::prefill::fused_xing4::debug_device();
#else
                {}
#endif
            if (!fz_on)
                std::fprintf(stderr,
                             "xing4_0 prompt experts: STRATA_XING4_MOE_FUSED is set, but the fused kernels are not "
                             "covered here (need one IQ4_XS type for every routed layer and "
                             "STRATA_PF_FUSED=1 with STRATA_PF_FUSED_SM75=1 on sm_75); all_iq4xs=%d stage_cache=%d; "
                             "keeping the grouped/MMQ path\n",
                             (int) full_iq4xs, (int) impl->stage_cache);
            else
                std::fprintf(stderr, "xing4_0 prompt experts: fused tensor-core kernels, per-expert blob arena (%d experts)\n",
                             g.n_experts);
        }
        if (fz_on && long_prefill_on()) {
            // The resident decode profile keeps its 57-slot pool and has no room for another 358 MiB arena.  Build
            // the packed layouts now and allocate the arena only while the pool is lent to a long prompt.
            impl->fused_supported = true;
            impl->expert_full_packed.resize((std::size_t) g.trunk_blocks);
            for (int il = g.dense_blocks; il < g.trunk_blocks; ++il) {
                ExpertLayout packed = impl->expert_full_solo[(std::size_t) il];
                pack_expert_arena(packed);
                impl->expert_full_packed[(std::size_t) il] = packed;
                impl->expert_full_packed_bytes = std::max(impl->expert_full_packed_bytes, packed.arena_bytes);
            }
            std::fprintf(stderr,
                         "xing4_0 prompt experts: fused tensor-core kernels kept for the lent prompt pool "
                         "(packed %zu MiB arena, %d experts)\n",
                         impl->expert_full_packed_bytes >> 20, g.n_experts);
        } else if (fz_on) {
            for (int il = g.dense_blocks; il < g.trunk_blocks; ++il)
                pack_expert_arena(impl->expert_full[(std::size_t) il]);
        }
        impl->fused_prompt = fz_on && !long_prefill_on();

        // The automatic count is read after the non-expert weights are resident and before any routed arena is
        // allocated.  The reserve keeps the prompt's full-expert arena (per-layer pools only) and 1 GiB of headroom
        // out of the cache.
        std::size_t free_before = 0, total_vram = 0;
        const bool free_before_ok = cudaMemGetInfo(&free_before, &total_vram) == cudaSuccess;
        if (!free_before_ok) {
            free_before = 0;
            (void) cudaGetLastError();
        }
        const int max_slots = std::max(1, std::min(64, g.n_experts));
        const int min_slots = std::min(kDefaultExpertCacheSlots, max_slots);
        const bool auto_slots = load_opt.expert_cache_slots <= 0;
        const std::uint64_t reserve_bytes = (std::uint64_t(512) << 20) +
                                            ((use_global_cache && !impl->stage_cache && !impl->fused_prompt)
                                                 ? 0
                                                 : impl->expert_full_bytes) +
                                            (std::uint64_t(512) << 20);
        int computed_slots = auto_slots ? auto_expert_cache_slots(free_before, reserve_bytes, slot_bytes_total,
                                                                  routed_layers, min_slots, max_slots)
                                        : load_opt.expert_cache_slots;
        if (routed_layers == 0 || slot_bytes_total == 0) computed_slots = 0;
        if (computed_slots <= 0) computed_slots = auto_slots ? min_slots : 0;
        if (!auto_slots) computed_slots = std::min(computed_slots, max_slots);

        if (!use_global_cache && impl->expert_full_bytes != 0 &&
            cudaMalloc(&impl->expert_full_arena, impl->expert_full_bytes) != cudaSuccess) {
            err = "Model::load: cannot allocate the " + std::to_string(impl->expert_full_bytes >> 20) +
                  " MiB full expert arena: " + cudaGetErrorString(cudaGetLastError());
            return nullptr;
        }
        if (use_global_cache && impl->fused_prompt && impl->expert_full_bytes != 0 &&
            cudaMalloc(&impl->expert_full_arena, impl->expert_full_bytes) != cudaSuccess) {
            err = "Model::load: cannot allocate the " + std::to_string(impl->expert_full_bytes >> 20) +
                  " MiB packed full expert arena: " + cudaGetErrorString(cudaGetLastError());
            return nullptr;
        }

        int actual_slots = computed_slots;
        std::size_t cache_bytes_total = 0, cache_bytes_min = 0, cache_bytes_max = 0;
        bool allocation_retried = false;
        std::string allocation_error;
        impl->global_expert_cache_active = use_global_cache;
        impl->expert_cache_slots_actual = actual_slots;
        if (use_global_cache) {
            impl->global_unit_layout = global_unit;
            for (;;) {
                std::string aerr;
                if (impl->alloc_global_cache(actual_slots, aerr)) {
                    GlobalExpertCache& gc = impl->global_expert_cache;
                    const int total_slots = gc.layout.slots;
                    // Without STAGE_CACHE the prompt pass borrows the first n_expert slots.  With it, a separate
                    // 64-slot arena is filled from the pool by D2D so the pool survives the prompt pass.
                    if (impl->fused_prompt) {
                        // the packed prompt arena was allocated above; the pool keeps its planar layout for decode
                    } else if (impl->stage_cache) {
                        void* full = nullptr;
                        if (cudaMalloc(&full, impl->expert_full_bytes) == cudaSuccess) {
                            impl->expert_full_arena = full;
                        } else {
                            (void) cudaGetLastError();
                            std::fprintf(stderr,
                                         "xing4_0 expert cache: cannot allocate the %zu MiB cached prompt arena; "
                                         "using the borrowed full arena\n",
                                         impl->expert_full_bytes >> 20);
                            impl->stage_cache = false;
                            impl->expert_full_arena = gc.arena;
                        }
                    } else {
                        impl->expert_full_arena = gc.arena;
                    }
                    if (!impl->stage_cache && !impl->fused_prompt) {
                        for (int il = g.dense_blocks; il < g.trunk_blocks; ++il) {
                            ExpertLayout& full = impl->expert_full[(std::size_t) il];
                            full.up_at = gc.layout.up_at;
                            full.down_at = gc.layout.down_at;
                            full.arena_bytes = gc.layout.arena_bytes;
                        }
                    }
                    const char* profile = std::getenv("STRATA_XING4_CACHE_PROFILE");
                    gc.profile = profile != nullptr && std::strcmp(profile, "0") != 0;
                    if (gc.profile) {
                        const char* alloc = std::getenv("STRATA_XING4_PROFILE_ALLOC");
                        gc.pin_global = alloc == nullptr || std::strcmp(alloc, "layer") != 0;
                        const char* pv = std::getenv("STRATA_XING4_PROFILE_PIN");
                        const int want = pv != nullptr ? std::atoi(pv) : std::max(0, actual_slots - 4);
                        gc.pin_per_layer = std::max(0, std::min(want, actual_slots - 1));
                        if (gc.pin_global) {
                            const char* rv = std::getenv("STRATA_XING4_PROFILE_RESERVE");
                            const int reserve = rv != nullptr ? std::max(0, std::atoi(rv)) : 0;
                            gc.pin_budget = std::max(0, total_slots - std::min(reserve, total_slots));
                        }
                        const char* iv = std::getenv("STRATA_XING4_PROFILE_INTERVAL");
                        if (iv != nullptr) gc.profile_interval = (std::uint64_t) std::max(1, std::atoi(iv));
                    }
                    for (int il = g.dense_blocks; il < g.trunk_blocks; ++il) {
                        LayerExpertCache& c = impl->expert_cache[(std::size_t) il];
                        if (!expert_layout(impl->model, il, g.n_experts, g.hidden_dim, g.expert_ff, 1, c.layout,
                                           err)) {
                            err = "block " + std::to_string(il) + ": " + err;
                            return nullptr;
                        }
                        c.arena = nullptr;
                        c.slot_of.clear();
                        c.owner.clear();
                        c.last_use.clear();
                    }
                    cache_bytes_total = gc.layout.arena_bytes;
                    cache_bytes_min = gc.layout.arena_bytes;
                    cache_bytes_max = gc.layout.arena_bytes;
                    break;
                }
                allocation_error = aerr;
                if (!auto_slots) {
                    err = "Model::load: " + allocation_error;
                    return nullptr;
                }
                const int retry_floor = std::min(24, max_slots);
                const int next_slots = std::max(retry_floor, actual_slots * 3 / 4);
                if (next_slots >= actual_slots) {
                    err = "Model::load: " + allocation_error + "; the automatic cache retried down to " +
                          std::to_string(actual_slots) + " slots/layer";
                    return nullptr;
                }
                allocation_retried = true;
                actual_slots = next_slots;
                impl->expert_cache_slots_actual = actual_slots;
            }
        } else {
        for (;;) {
            bool ok = true;
            cache_bytes_total = 0;
            cache_bytes_min = 0;
            cache_bytes_max = 0;
            for (int il = g.dense_blocks; il < g.trunk_blocks; ++il) {
                LayerExpertCache& c = impl->expert_cache[(std::size_t) il];
                if (!expert_layout(impl->model, il, g.n_experts, g.hidden_dim, g.expert_ff, actual_slots, c.layout,
                                   err)) {
                    err = "block " + std::to_string(il) + ": " + err;
                    return nullptr;
                }
                c.slot_of.assign((std::size_t) g.n_experts, -1);
                c.owner.assign((std::size_t) actual_slots, -1);
                c.last_use.assign((std::size_t) actual_slots, 0);
                const cudaError_t e = cudaMalloc(reinterpret_cast<void**>(&c.arena), c.layout.arena_bytes);
                if (e != cudaSuccess) {
                    allocation_error = "cannot allocate the " + std::to_string(c.layout.arena_bytes >> 20) +
                                       " MiB expert cache for block " + std::to_string(il) + " at " +
                                       std::to_string(actual_slots) + " slots/layer: " + cudaGetErrorString(e);
                    ok = false;
                    break;
                }
                cache_bytes_total += c.layout.arena_bytes;
                cache_bytes_min = cache_bytes_min == 0 ? c.layout.arena_bytes
                                                       : std::min(cache_bytes_min, c.layout.arena_bytes);
                cache_bytes_max = std::max(cache_bytes_max, c.layout.arena_bytes);
            }
            if (ok) {
                impl->expert_cache_slots_actual = actual_slots;
                break;
            }
            for (LayerExpertCache& c : impl->expert_cache)
                if (c.arena != nullptr) {
                    cudaFree(c.arena);
                    c.arena = nullptr;
                }
            if (!auto_slots) {
                err = "Model::load: " + allocation_error;
                return nullptr;
            }
            const int retry_floor = std::min(24, max_slots);
            const int next_slots = std::max(retry_floor, actual_slots * 3 / 4);
            if (next_slots >= actual_slots) {
                err = "Model::load: " + allocation_error + "; the automatic cache retried down to " +
                      std::to_string(actual_slots) + " slots/layer";
                return nullptr;
            }
            allocation_retried = true;
            actual_slots = next_slots;
            impl->expert_cache_slots_actual = actual_slots;
        }
        }

        if (cudaStreamCreate(&impl->stream) != cudaSuccess) {
            err = "Model::load: no CUDA stream";
            return nullptr;
        }
        if (const char* ov = std::getenv("STRATA_XING4_OVERLAP"); ov != nullptr && std::atoi(ov) != 0)
            impl->overlap_copies = true;
        if (const char* vp = std::getenv("STRATA_XING4_VERIFY_PIPE"); vp != nullptr && std::atoi(vp) != 0)
            impl->verify_pipe = true;
        if (impl->overlap_copies) {
            if (cudaStreamCreateWithFlags(&impl->copy_stream, cudaStreamNonBlocking) != cudaSuccess ||
                cudaEventCreateWithFlags(&impl->overlap_route_ready, cudaEventDisableTiming) != cudaSuccess ||
                cudaEventCreateWithFlags(&impl->overlap_ids_ready, cudaEventDisableTiming) != cudaSuccess ||
                cudaEventCreateWithFlags(&impl->overlap_copies_done, cudaEventDisableTiming) != cudaSuccess) {
                std::fprintf(stderr,
                             "xing4_0 overlap: cannot create the copy stream/events (%s); using the serial path\n",
                             cudaGetErrorString(cudaGetLastError()));
                impl->overlap_copies = false;
            }
        }
        if (impl->verify_pipe) {
            if (!impl->overlap_copies) {
                std::fprintf(stderr,
                             "xing4_0 verify pipe: needs STRATA_XING4_OVERLAP=1; using the whole-window path\n");
                impl->verify_pipe = false;
            } else {
                bool events_ok = true;
                for (cudaEvent_t& e : impl->verify_events)
                    if (cudaEventCreateWithFlags(&e, cudaEventDisableTiming) != cudaSuccess) events_ok = false;
                if (!events_ok) {
                    for (cudaEvent_t& e : impl->verify_events) {
                        if (e != nullptr) cudaEventDestroy(e);
                        e = nullptr;
                    }
                    std::fprintf(stderr,
                                 "xing4_0 verify pipe: cannot create the per-token events (%s); using the "
                                 "whole-window path\n",
                                 cudaGetErrorString(cudaGetLastError()));
                    impl->verify_pipe = false;
                }
            }
        }

        std::size_t free_after = 0;
        const bool free_after_ok = cudaMemGetInfo(&free_after, &total_vram) == cudaSuccess;
        if (!free_after_ok) {
            free_after = 0;
            (void) cudaGetLastError();
        }
        const auto vram_text = [](bool ok, std::size_t bytes) {
            return ok ? std::to_string(bytes >> 20) + " MiB" : std::string("unknown");
        };
        std::string per_layer = std::to_string(cache_bytes_max >> 20) + " MiB/layer";
        if (cache_bytes_min != cache_bytes_max)
            per_layer = std::to_string(cache_bytes_min >> 20) + "-" + std::to_string(cache_bytes_max >> 20) +
                        " MiB/layer";
        std::string fit_note;
        if (auto_slots) fit_note = " (fit " + std::to_string(computed_slots) + ")";
        if (allocation_retried) fit_note += " (allocation retry)";
        const double slot_mib = routed_layers > 0 ? (double) slot_bytes_total / (double) routed_layers /
                                                        (1024.0 * 1024.0)
                                                  : 0.0;
        if (use_global_cache) {
            const GlobalExpertCache& gcp = impl->global_expert_cache;
            const char* pmode = !gcp.profile ? "off" : gcp.pin_global ? "global" : "per-layer";
            const int ppin = !gcp.profile ? 0 : gcp.pin_global ? gcp.pin_budget : gcp.pin_per_layer;
            const char* punit = !gcp.profile ? "" : gcp.pin_global ? " total" : "/layer";
            std::fprintf(stderr,
                         "xing4_0 expert cache: policy global, requested %s%s, actual %d slots/layer average "
                         "(%d total slots), %d routed layers; %.1f MiB/expert slot; %zu MiB total; profile %s pin "
                         "%d%s; free VRAM %s before, %s after\n",
                         auto_slots ? "auto" : std::to_string(load_opt.expert_cache_slots).c_str(), fit_note.c_str(),
                         actual_slots, impl->global_expert_cache.layout.slots, routed_layers, slot_mib,
                         cache_bytes_total >> 20, pmode, ppin, punit, vram_text(free_before_ok, free_before).c_str(),
                         vram_text(free_after_ok, free_after).c_str());
        } else {
            std::fprintf(stderr,
                         "xing4_0 expert cache: requested %s%s, actual %d slots/layer, %d routed layers; %.1f "
                         "MiB/expert slot; %s, %zu MiB total; free VRAM %s before, %s after\n",
                         auto_slots ? "auto" : std::to_string(load_opt.expert_cache_slots).c_str(), fit_note.c_str(),
                         actual_slots, routed_layers, slot_mib, per_layer.c_str(), cache_bytes_total >> 20,
                         vram_text(free_before_ok, free_before).c_str(), vram_text(free_after_ok, free_after).c_str());
        }
        return std::unique_ptr<Model>(new Model(std::move(impl)));
    } catch (const std::exception& e) {
        err = e.what();
        return nullptr;
    }
}

bool forward_prefill(const std::string& gguf_path, const Geometry& g, const std::vector<int32_t>& tokens,
                     std::vector<float>& logits, std::string& err, const ForwardOptions& opt,
                     const LoadOptions& load_opt) {
    auto model = Model::load(gguf_path, g, err, load_opt);
    if (!model) return false;
    return model->forward(tokens, logits, err, opt);
}

}  // namespace strata::xing4_0
