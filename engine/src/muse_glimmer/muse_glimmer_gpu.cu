#include "strata/kernels/greedy_top1.cuh"
#if defined(_WIN32) && defined(__CUDACC__) && !defined(__HIPCC__) && !defined(STRATA_USE_HIP)
#define STRATA_MUSE_WIN_RELAY 1
#ifndef STRATA_ENABLE_CUDA_PSEUDO_P2P
#define STRATA_ENABLE_CUDA_PSEUDO_P2P 1
#endif
#include "strata/comm/win_pseudo_p2p_si.hpp"
#endif
// src/muse_glimmer/muse_glimmer_gpu.cu - the Muse-Glimmer CUDA forward (C++20, CUDA 13.5).
//
// The same block and head as the CPU reference in forward.hpp, on one card:
//   RMSNorm (pre- and post-norms), the q/k projections with their per-head RMSNorm, the interleaved RoPE, GQA
//   attention (32 query / 2 KV heads x 128) under the causal sliding-window-2048 mask (only the [T,T,T,F]
//   layers with a window mask; the full layers attend to everything), the sigmoid output gate, the SwiGLU
//   FFN, and the head's logit_scale then softcap 20.
//
// The residual and KV state use FP32. The Q4_K path keeps packed weights
// and can batch independent causal prompt rows on SM86 and SM120. The
// scalar path also handles tiered weights and nonconstant expert routers.
//
// The device is CUDA's order (0 first); the runner's --device/--gpus selects it, and the test checks
// parity against the CPU reference on every visible device.

#include "muse_glimmer_cuda.hpp"

#ifdef STRATA_HAVE_MUSE_GLIMMER_CUDA

#include <cuda_runtime.h>
#include <cuda_fp16.h>

#include "placement.hpp"
#ifdef STRATA_MUSE_WIN_RELAY
#include "muse_host_embedding.cuh"
#endif
#include "muse_split.hpp"
#include "muse_history.hpp"
#include "muse_draft.cuh"
#include "muse_dflash2_mtp.cuh"
#include "muse_logit_corr.cuh"
#include "muse_dsv41_mhc_q8.cuh"
#include "muse_qk.cuh"
#include "muse_fused_ops.cuh"
#include "muse_attention.cuh"
#include "muse_index.hpp"
#include "muse_index.cuh"
#include "muse_sparse_index.cuh"
#include "muse_compact.cuh"
#include "muse_q4_packed86.cuh"
#include "muse_q4_tc32.cuh"
#include "muse_q4_batch.cuh"
#include "muse_q4_rows85.cuh"
#include "muse_q4_factor86.cuh"
#include "muse_graph.cuh"
#include "muse_julietta.cuh"
#include "muse_q8_batch.cuh"
#include "muse_q8_exact.cuh"

#include "strata/kernels/iq_kernels.hpp"

#include <algorithm>
#include <future>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace strata::muse_glimmer {
namespace {

constexpr int kThreads = 256;

std::string pci_address(int device) {
    char bus[32]{};
    if (cudaDeviceGetPCIBusId(bus, sizeof(bus), device) != cudaSuccess) return {};
    return bus;
}
constexpr int kWarp = 32;
constexpr int64_t kInitialContext = 16;
static_assert(Runner::kMaxVerifyRows == draft::rows);

// Leave the legacy single-digit switch and eight-row default unchanged.
// The new switch controls prompt processing only, including the FP32 relay.
int requested_prefill_rows() {
    const char* width = std::getenv("STRATA_MUSE_PREFILL_ROWS");
    if (width && *width) {
        if (*width >= '1' && *width <= '8' && !width[1]) return *width - '0';
        if (!std::strcmp(width, "16")) return 16;
        if (!std::strcmp(width, "32")) return 32;
        if (!std::strcmp(width, "64")) return 64;
        if (!std::strcmp(width, "128")) return 128;
        throw std::runtime_error("STRATA_MUSE_PREFILL_ROWS expects 1-8, 16, 32, 64 or 128");
    }
    width = std::getenv("STRATA_MUSE_PREFILL_BATCH");
    if (!width) return int(Runner::kDefaultPrefillRows);
    if (*width >= '2' && *width <= '8' && !width[1]) return *width - '0';
    return 1;
}

void cuda_check(cudaError_t st, const char* what) {
    if (st != cudaSuccess) throw std::runtime_error(std::string("Muse-Glimmer CUDA: ") + what + ": " + cudaGetErrorString(st));
}

struct DevFree {
    void operator()(void* p) const {
        if (p != nullptr) cudaFree(p);
    }
};
using DevPtr = std::unique_ptr<void, DevFree>;

int blocks_of(int64_t n) { return (int) ((n + kThreads - 1) / kThreads); }

#if defined(__CUDACC__) && !defined(__HIPCC__) && !defined(STRATA_USE_HIP) && __CUDACC_VER_MAJOR__ >= 12
// Pass the IDs by value. CUDA copies the launch arguments before returning,
// so no pageable H2D or outstanding host buffer needs to be synchronized.
template<int Max> struct MuseInputIds { int32_t value[Max]; };
template<int Max>
__global__ void k_muse_input(int* cursor, int position, int32_t* dst, int rows,
                             const __grid_constant__ MuseInputIds<Max> packet) {
    const int t = int(threadIdx.x);
    if (!t) *cursor = position;
    if (t < rows) dst[t] = packet.value[t];
}

template<int Max>
void submit_input(int* cursor, int position, int32_t* dst, int rows, const int32_t* src) {
    MuseInputIds<Max> packet{};
    std::copy_n(src, rows, packet.value);
    k_muse_input<Max><<<1, (Max < 32 ? 32 : Max)>>>(cursor, position, dst, rows, packet);
    cuda_check(cudaGetLastError(), "prompt IDs and graph position");
}
#endif

/// F16 rows as Q8_0 blocks ({half d; int8 qs[32]}): iq_mmvq has no F16 kernel, and Q8_0 keeps an 8-bit
/// mantissa per 32 values at half the bytes.  The CPU reference still reads the file's F16 exactly.
std::vector<uint8_t> f16_rows_to_q8_0(const uint8_t* src, int64_t rows, int64_t cols) {
    std::vector<uint8_t> out((size_t) rows * (size_t) (cols / 32) * 34);
    uint8_t* dst = out.data();
    for (int64_t r = 0; r < rows; ++r) {
        const __half* row = (const __half*) (src + (size_t) r * (size_t) cols * 2);
        for (int64_t b = 0; b < cols / 32; ++b) {
            float v[32];
            float amax = 0.0f;
            for (int j = 0; j < 32; ++j) {
                v[j] = __half2float(row[b * 32 + j]);
                amax = std::max(amax, std::fabs(v[j]));
            }
            const float d = amax / 127.0f, id = d != 0.0f ? 1.0f / d : 0.0f;
            const __half h = __float2half_rn(d);
            std::memcpy(dst, &h, 2);
            for (int j = 0; j < 32; ++j) dst[2 + j] = (uint8_t) (int8_t) std::lround(v[j] * id);
            dst += 34;
        }
    }
    return out;
}

/// One weight matrix on the card: F32 values (the reference dot), or the GGUF blocks as stored (the engine's
/// quantized matvec reads them).
struct GpuMat {
    float* f32 = nullptr;
    const void* raw = nullptr;
    int type = -1;
    int64_t rows = 0, cols = 0;
};

// ---- kernels ---------------------------------------------------------------------------------------

#if defined(__CUDACC__) && !defined(__HIPCC__)
// Audit only. Keep Q4_K on the card and form the same F32 dot products
// as k_gemv on dequantized weights, including the reduction order. This
// isolates activation quantization from architecture and packing errors.
__global__ void k_q4k_f32_gemv(const uint8_t* weights, const float* x, float* y, int cols) {
    extern __shared__ float sh[];
    const int g = int(threadIdx.x) / 32;
    const int lane = int(threadIdx.x) & 31;
    const int nb = cols / 256;
    x += size_t(blockIdx.y) * cols;
    y += size_t(blockIdx.y) * gridDim.x;
    const uint8_t* row = weights + size_t(blockIdx.x) * nb * 144;
    float sum = 0.f;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* block = row + b * 144;
        const float2 dm = __half22float2(*reinterpret_cast<const __half2*>(block));
        const int2 u = q4_batch::detail::scales(block, g/2, g & 1);
        const int q = (block[16+(g/2)*32+lane] >> ((g&1)*4)) & 15;
        const float w = __fmul_rn(dm.x * float(u.x), float(q)) - dm.y * float(u.y);
        sum += w * x[b * 256 + threadIdx.x];
    }
    sum = block_sum(sum, sh);
    if (!threadIdx.x) y[blockIdx.x] = sum;
}

#endif

// Matvec output is token-major. Store K and V interleaved by token
// before attention, which still ends at the individual query position.
__global__ void k_cache_rows(float* cache, const float* keys, const float* values, int width, const int* cursor) {
    if (cursor) cache += 2 * (size_t) *cursor * width;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int r = blockIdx.y;
    if (i < width) {
        cache[2 * r * width + i] = keys[r * width + i];
        cache[(2 * r + 1) * width + i] = values[r * width + i];
    }
}

__global__ void k_paired_swiglu(const float* gu, float* out, int width) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int r = blockIdx.y;
    if (i < width) {
        const float g = gu[2 * r * width + i];
        out[r * width + i] = (g / (1.0f + expf(-g))) * gu[(2 * r + 1) * width + i];
    }
}

/// g[i] = silu(g[i]) * u[i].
__global__ void k_swiglu(float* g, const float* u, int n) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x)
        g[i] = (g[i] / (1.0f + expf(-g[i]))) * u[i];
}



/// acc[i] += w * eout[i], accumulated in double: an exactly uniform router over identical experts
/// sums to the dense result exactly.
__global__ void k_moe_combine(double* acc, const float* eout, float w, int n) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x)
        acc[i] += (double) w * (double) eout[i];
}
__global__ void k_moe_finalize(const double* acc, float* y, int n) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x)
        y[i] = (float) acc[i];
}

/// The head's last two steps: the logit scale followed by softcapping.
__global__ void k_head_finalize(float* t, int n, float cap, float scale) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
        float v = t[i] * scale;
        if (cap > 0.0f) v = cap * tanhf(v / cap);
        t[i] = v;
    }
}




// ---- the model -------------------------------------------------------------------------------------

// ---- the placement -----------------------------------------------------------------------------
/// Every forward matrix's bytes, read through the weight source (no rows are widened: Mat's raw view
/// gives the stored size, and a source without one costs rows x cols x 4).
std::vector<MatFootprint> footprints_of(const Config& cfg, const WeightSource& w) {
    std::vector<MatFootprint> out;
    auto add = [&](const std::string& name, int64_t layer) {
        Mat m = w.mat(name);
        if (!m) throw std::runtime_error("Muse-Glimmer CUDA: the model has no tensor " + name);
        uint64_t bytes = m.raw != nullptr && m.raw_type != 0
                             ? (uint64_t) m.raw_row_bytes * (uint64_t) m.rows
                             : (uint64_t) m.rows * (uint64_t) m.cols * sizeof(float);
        if (m.raw != nullptr && m.raw_type == 1)   // F16 is kept as Q8_0 (see f16_rows_to_q8_0)
            bytes = (uint64_t) (m.rows * m.cols / 32) * 34;
        out.push_back({name, layer, bytes});
    };
    for (const core::TensorWant& t : core::global_tensors(cfg.g)) add(t.name, -1);
    for (int64_t l = 0; l < cfg.g.n_layers; ++l)
        for (const core::TensorWant& t : core::layer_tensors(cfg.g, l)) add("blk." + std::to_string(l) + "." + t.name, l);
    return out;
}
#ifdef STRATA_MUSE_WIN_RELAY
// Only use a bandwidth hint where the measured per-card budgets still fit
// every matrix. Never turn a resident model into a streaming one just to
// rebalance. The regular tier planner remains the final admission check.
size_t fit_resident_cut(const Config& cfg, const WeightSource& w, const PlacementOptions& o,
                        uint64_t left, uint64_t right, size_t preferred, bool mapped_embedding = false) {
    const auto& g = cfg.g;
    std::vector<uint64_t> cost(size_t(g.n_layers), 0);
    auto feet = footprints_of(cfg, w);
    if (!o.julietta_layer0.empty()) account_julietta(feet, g.n_ff == 4992);
    for (const auto& m : feet) {
        if (m.layer < 0) {
            if (mapped_embedding && m.name == "token_embd.weight") continue;
            auto& available = m.name == "token_embd.weight" ? left : right;
            if (available < m.bytes) return 0;
            available -= m.bytes;
        } else {
            auto& bytes = cost.at(size_t(m.layer));
            if (m.bytes > UINT64_MAX-bytes) return 0;
            bytes += m.bytes;
        }
    }
    // The index projection and norms are allocated before per-GPU
    // planning. Charge those layers only. Leave the existing reserve for
    // the KV cache, workspace, CUDA runtime and later graph allocations.
    if (!o.qsa_path.empty()) {
        uint64_t bytes = (640ull*6656 + 256)*sizeof(float);
        if (o.host_map_embedding) {
            const auto* gate = std::getenv("STRATA_HP_LIGHTCONE");
            if (!gate || *gate != '0') bytes += sizeof(MuseCone);
            const uint64_t scratch = 640ull * sizeof(float) *
                                     std::max(int(Runner::kDefaultPrefillRows), requested_prefill_rows());
            if (left < scratch || right < scratch) return 0;
            left -= scratch;
            right -= scratch;
        }
        for (int64_t i=0; i<g.n_layers; ++i) {
            if (!full_attention_layer(g, i)) continue;
            if (cost[size_t(i)] > UINT64_MAX-bytes) return 0;
            cost[size_t(i)] += bytes;
        }
    }
    // Preserve headroom for wide prefill scratch (64/128 rows) so GPU 0 never
    // drops from 64-row TC32 prefill down to 8 rows just to pack 1 extra layer.
    const int req_rows = requested_prefill_rows();
    if (req_rows > int(Runner::kDefaultPrefillRows)) {
        const uint64_t prefill_headroom = uint64_t(req_rows) * (1ull << 20);
        if (left > prefill_headroom && right > prefill_headroom) {
            left -= prefill_headroom;
            right -= prefill_headroom;
        }
    }
    // Give a requested wide graph room for activation buffers, QSA scores
    // and the verification head. Prefer a nearby cut over a silent drop
    // to eight rows. Never cause a spill when no wide split fits.
    const int rows = requested_prefill_rows();
    if (rows > 8 && g.n_embd == 6656 && g.n_layers == 52 && !o.qsa_path.empty()) {
        const uint64_t extra = (uint64_t(32) + rows) << 20;
        if (left > extra && right > extra) {
            const auto fit = resident_cut(cost, left - extra, right - extra, preferred);
            if (fit) return fit;
        }
    }
    return resident_cut(cost, left, right, preferred);
}
#endif

void check_mapped_options(const PlacementOptions& o) {
    if (!o.host_map_embedding) return;
#ifndef STRATA_MUSE_WIN_RELAY
    throw std::runtime_error("Muse mapped embedding requires Windows CUDA");
#else
    if (o.vram_only) throw std::runtime_error("VRAM-only inference excludes host-mapped token embeddings");
    const auto* direct = std::getenv("STRATA_MUSE_DIRECT_LOAD");
    if (direct && !std::strcmp(direct, "0"))
        throw std::runtime_error("Muse mapped embedding requires direct GGUF reads");
    constexpr int64_t upper = INT64_MAX >> 20;
    if (o.reserve_mib > upper || o.vram_budget_mib > upper || o.ram_budget_mib > upper)
        throw std::runtime_error("Muse mapped embedding: budget overflow");
#endif
}

TierBudget budget_of(const PlacementOptions& o, int device, uint64_t pending_index = 0) {
    TierBudget b;
    cuda_check(cudaSetDevice(device), "cudaSetDevice");
    size_t free_b = 0, total_b = 0;
    cuda_check(cudaMemGetInfo(&free_b, &total_b), "cudaMemGetInfo");
    // --print-placement has not allocated the QSA sidecar and scratch.
    free_b = pending_index <= free_b ? free_b - size_t(pending_index) : 0;
    const int64_t reserve = (o.reserve_mib >= 0 ? o.reserve_mib : 1024) << 20;
    int64_t usable = (int64_t) free_b - reserve;
    if (o.vram_budget_mib >= 0) usable = std::min(usable, o.vram_budget_mib << 20);
    b.vram_bytes = std::max<int64_t>(usable, 0);
    const int64_t ram = o.ram_budget_mib >= 0 ? o.ram_budget_mib << 20 : 0;
    b.pinned_bytes = std::min<int64_t>(ram / 4, 2ll << 30);   // pinned memory is the scarce part
    b.ram_bytes = ram - b.pinned_bytes;
    if (!o.nvme_dir.empty()) {
        std::error_code ec;
        const auto sp = std::filesystem::space(o.nvme_dir, ec);
        b.nvme_bytes = ec ? 0 : (int64_t) sp.available;
    }
    return b;
}

// Also used by the dry-run table, which never pins or reads a tensor.
PlacementPlan model_placement(const std::vector<MatFootprint>& feet, const TierBudget& budget,
                              const PlacementOptions& o, const Config& cfg, const WeightSource& w,
                              int device, bool owns_input, int64_t& stage) {
    auto result = plan_staged_matrices(feet, budget, stage);
#ifdef STRATA_MUSE_WIN_RELAY
    // Charge both staging slots and host memory to each GPU's plan
    // before allocating. This does not enable host mapping for Q8_0.
    if (!o.host_map_embedding && (!stage || cfg.g.n_expert != 4 || cfg.g.n_expert_used != 4 ||
                                  cfg.g.n_ff % 256 == 0 ||
                                  w.mat("blk.0.ffn_down_exps.weight").raw_type != 8))
        return result;
    // An opt-in request may still keep the ordinary staging plan, for
    // instance when the table exceeds its pinned quota. Apply the same
    // Windows floors to both shards and account for BOTH device slots.
    // Delay this check until the mapping alternative has been considered:
    // the original plan may exceed the limit while the mapped one fits.
    const auto keep_original = [&]() -> PlacementPlan {
        if (result.fits && stage) {
            if (budget.vram_bytes >= 0) {
                const auto limit = uint64_t(budget.vram_bytes);
                if (uint64_t(stage) > limit / 2 ||
                    result.tier_bytes[int(Tier::kVram)] > limit - 2 * uint64_t(stage))
                    throw std::runtime_error("Muse embedding: ordinary staging slots exceed the VRAM budget");
            }
            host_embedding::check_plan_memory(result);
        }
        return std::move(result);
    };
    if (!o.host_map_embedding || !owns_input) return keep_original();
    if (result.fits && !stage) {
        std::fprintf(stderr, "CUDA %d Muse embedding stays in VRAM: resident placement fits\n", device);
        return result;
    }
    const Mat table = w.mat("token_embd.weight");
    if (table.raw_type != 12) {
        std::fprintf(stderr, "CUDA %d Muse mapped embedding skipped: GGML type %u is not Q4_K\n",
                     device, unsigned(table.raw_type));
        return keep_original();
    }
    const auto bytes = host_embedding::table_bytes(table, cfg.g.n_vocab, cfg.g.n_embd);
    if (bytes > uint64_t(budget.pinned_bytes)) {
        std::fprintf(stderr, "CUDA %d Muse embedding needs %zu pinned bytes, budget %lld; using original plan\n",
                     device, bytes, (long long)budget.pinned_bytes);
        return keep_original();
    }
    if (!plan_mapped_embedding(feet, budget, bytes, result, stage)) {
        std::fprintf(stderr, "CUDA %d Muse embedding: keeping original plan (no feasible transfer reduction)\n",
                     device);
        return keep_original();
    }
    const auto bus = host_embedding::device_bus(device);
    host_embedding::check_plan_memory(result);
    std::fprintf(stderr, "CUDA %d PCI %s Muse mapped embedding plan: %zu bytes, stage %lld bytes/slot\n",
                 device, bus.c_str(), bytes, (long long)stage);
#else
    (void)o; (void)cfg; (void)w; (void)device; (void)owns_input;
#endif
    return result;
}

/// One forward matrix and where it lives: directly addressable on the device,
/// or a host or NVMe copy streamed into a staging slot when it is used.
struct TieredMat {
    GpuMat resident;          // VRAM or the device alias of the mapped embedding
    std::string name;         // for the messages
    int64_t order = -1;       // its place in the forward's use order
    Tier tier = Tier::kVram;
    void* host = nullptr;     // the pinned or pageable host copy
    uint64_t spill_offset = 0;
    uint64_t bytes = 0;
    int type = -1;            // the device type after any F16 conversion
    bool source_q8 = false;   // tag 8 in the source, never an F16 upload
    int64_t rows = 0, cols = 0;
    int slot = -1;            // the staging slot, while a copy is in flight or the tensor is in use
    cudaEvent_t ready = nullptr;
    GpuMat staged;            // the staging slot's view, while in use
};

class CudaModel final : public Runner {
public:
    CudaModel(const Config& cfg, const WeightSource& w, int device, const PlacementOptions* placement,
              int64_t first = 0, int64_t last = -1)
        : cfg_(cfg), dev_(device), first_(first), last_(last < 0 ? cfg.g.n_layers : last) {
        const core::ModelGeometry& g = cfg_.g;
        if (g.family != ModelFamily::MuseGlimmer)
            throw std::runtime_error("Muse-Glimmer CUDA: the geometry is not the Muse-Glimmer family");
        if (g.qsa_interval != 4)
            throw std::runtime_error("Muse-Glimmer CUDA: only the 3 sliding : 1 full pattern (interval 4) is implemented");
        if (g.n_head <= 0 || g.n_head_kv <= 0 || g.head_dim <= 0 || g.head_dim % 2 != 0 || g.n_head % g.n_head_kv != 0)
            throw std::runtime_error("Muse-Glimmer CUDA: the attention head counts are inconsistent");
        if (g.head_dim > 256)
            throw std::runtime_error("Muse-Glimmer CUDA: head_dim is over 256, the attention kernel's per-lane registers");
        if (g.n_embd <= 0 || g.n_ff <= 0 || g.n_vocab <= 0)
            throw std::runtime_error("Muse-Glimmer CUDA: the embedding, FFN or vocabulary width is not positive");
        int count = 0;
        cuda_check(cudaGetDeviceCount(&count), "cudaGetDeviceCount");
        if (device < 0 || device >= count)
            throw std::runtime_error("CUDA device " + std::to_string(device) + " is not there (" + std::to_string(count) + " visible)");
        cuda_check(cudaSetDevice(dev_), "cudaSetDevice");
        cudaDeviceProp prop{};
        cuda_check(cudaGetDeviceProperties(&prop, dev_), "cudaGetDeviceProperties");
        sm_ = prop.major * 10 + prop.minor;
        name_ = prop.name;
        const int64_t N = g.n_embd, V = g.n_vocab, D = g.head_dim;
        const int64_t QW = g.n_head * D, KVW = g.n_head_kv * D, FF = g.n_ff;
        if (placement) check_mapped_options(*placement);
        if (placement && placement->reserve_mib >= 0)
            reserve_mib_ = uint64_t(placement->reserve_mib);
        const bool strict = placement && placement->vram_only;
        if (strict && (std::getenv("STRATA_MUSE_EXPERT_PROBE") ||
                       std::getenv("STRATA_MUSE_GLIMMER_DUMP")))
            throw std::runtime_error("VRAM-only inference excludes diagnostic readback");
        const bool routed = placement && !placement->julietta_layer0.empty();
        if (const char* tk = std::getenv("STRATA_MUSE_TOP_K"); tk && *tk) {
            const int v = std::atoi(tk);
            if (v >= 1 && v < int(g.n_expert)) top_k_ = v;
        } else if (g.n_expert == 4 && g.n_expert_used >= 1 && g.n_expert_used < g.n_expert) {
            // Native baked sparse MoE-4 GGUF (e.g., Julietta Top-2 distilled GGUF):
            // activate GPU Top-K fast path (batch prefill + DSV4.1-1214 n-gram verify + fast decode) automatically.
            top_k_ = int(g.n_expert_used);
        }
        if (top_k_ > 0)
            std::fprintf(stderr, "CUDA %d Muse sparse MoE Top-%d/%lld active\n",
                         dev_, top_k_, (long long) g.n_expert);
        const char* router_file = (top_k_ > 0) ? std::getenv("STRATA_MUSE_ROUTER_FILE") : nullptr;
        std::vector<float> jt_router_all;
        if (router_file && *router_file) {
            std::ifstream rf(router_file, std::ios::binary);
            if (!rf) throw std::runtime_error(std::string("Cannot open STRATA_MUSE_ROUTER_FILE: ") + router_file);
            char magic[8]{};
            uint32_t hdr[3]{};
            rf.read(magic, 8);
            rf.read(reinterpret_cast<char*>(hdr), sizeof(hdr));
            if (!rf || std::memcmp(magic, "MGSR0001", 8) != 0 ||
                int64_t(hdr[0]) != g.n_layers || int64_t(hdr[1]) != g.n_expert || int64_t(hdr[2]) != N)
                throw std::runtime_error("Invalid MGSR0001 header in STRATA_MUSE_ROUTER_FILE");
            const size_t elems = size_t(g.n_layers) * size_t(g.n_expert) * size_t(N);
            jt_router_all.resize(elems);
            rf.read(reinterpret_cast<char*>(jt_router_all.data()), std::streamsize(elems * sizeof(float)));
            if (!rf) throw std::runtime_error("Truncated MGSR0001 weights in STRATA_MUSE_ROUTER_FILE");
            jt_router_loaded_ = true;
            jt_router_apply_mix_ = true;
            cuda_check(cudaHostAlloc(&jt_route_idx_, 4 * sizeof(int), cudaHostAllocMapped), "jt_route_idx");
            cuda_check(cudaHostAlloc(&jt_route_w_, 4 * sizeof(float), cudaHostAllocMapped), "jt_route_w");
            cuda_check(cudaHostGetDevicePointer(&jt_route_idx_dev_, jt_route_idx_, 0), "jt_route_idx_dev");
            cuda_check(cudaHostGetDevicePointer(&jt_route_w_dev_, jt_route_w_, 0), "jt_route_w_dev");
            std::fprintf(stderr, "CUDA %d Muse Julietta 52L sparse router loaded: %s (Top-%d)\n",
                         dev_, router_file, top_k_);
        } else if (top_k_ > 0 && g.n_expert == 4 && g.n_expert_used < g.n_expert) {
            jt_router_loaded_ = true;
            jt_router_apply_mix_ = false;  // baked GGUF router weights already incorporate routing mix
            cuda_check(cudaHostAlloc(&jt_route_idx_, 4 * sizeof(int), cudaHostAllocMapped), "jt_route_idx");
            cuda_check(cudaHostAlloc(&jt_route_w_, 4 * sizeof(float), cudaHostAllocMapped), "jt_route_w");
            cuda_check(cudaHostGetDevicePointer(&jt_route_idx_dev_, jt_route_idx_, 0), "jt_route_idx_dev");
            cuda_check(cudaHostGetDevicePointer(&jt_route_w_dev_, jt_route_w_, 0), "jt_route_w_dev");
            std::fprintf(stderr, "CUDA %d Muse native baked Top-%d GGUF GPU router active\n", dev_, top_k_);
        }
        std::ifstream down_ov_f;
        uint32_t down_ov_layer_bytes = 0;
        if (const char* ov = (top_k_ > 0) ? std::getenv("STRATA_MUSE_DOWN_OVERLAY") : nullptr; ov && *ov) {
            down_ov_f.open(ov, std::ios::binary);
            if (!down_ov_f) throw std::runtime_error(std::string("Cannot open STRATA_MUSE_DOWN_OVERLAY: ") + ov);
            char magic[8]{};
            uint32_t hdr[4]{};
            down_ov_f.read(magic, 8);
            down_ov_f.read(reinterpret_cast<char*>(hdr), sizeof(hdr));
            if (!down_ov_f || std::memcmp(magic, "MGSD0001", 8) != 0 ||
                int64_t(hdr[0]) != g.n_layers || int64_t(hdr[1]) != g.n_expert || int64_t(hdr[2]) != N)
                throw std::runtime_error("Invalid MGSD0001 header in STRATA_MUSE_DOWN_OVERLAY");
            down_ov_layer_bytes = hdr[3];
            std::fprintf(stderr, "CUDA %d Muse Julietta 52L distilled Q4_K down overlay loaded: %s (%u B/layer)\n",
                         dev_, ov, down_ov_layer_bytes);
        }
        if (routed && (N != 6656 || (FF != 5120 && FF != 4992) || g.n_layers != 52 ||
                       g.n_expert != 4 || g.n_expert_used != 4))
            throw std::runtime_error("Julietta requires the 52-layer Muse Q4_K or Q8_0 MoE-4 layout");
        if (placement && !placement->qsa_path.empty()) load_index(placement->qsa_path);
        if (placement != nullptr) plan(*placement, w);
        if (!first_) emb_ = make_tiered(w, "token_embd.weight", V, N);
        if (last_ == g.n_layers) out_ = make_tiered(w, "output.weight", V, N);
        if (last_ == g.n_layers) out_norm_ = upload_vec(w, "output_norm.weight", N);
#if defined(__CUDACC__) && !defined(__HIPCC__) && !defined(STRATA_USE_HIP)
        if (last_ == g.n_layers) {
            if (const char* df_path = std::getenv("STRATA_MUSE_DFLASH2_FILE"); df_path && *df_path) {
                std::string df_err;
                if (!dflash2::load_mgdf(df_path, int(N), dflash2_, df_err))
                    throw std::runtime_error("STRATA_MUSE_DFLASH2_FILE: " + df_err);
                dflash2_h_last_ = alloc(N);
                dflash2_h_draft_ = alloc(size_t(dflash2::kBlockLen) * N);
                dflash2_ids_dev_ = static_cast<int32_t*>(alloc_bytes(size_t(dflash2::kBlockLen + 1) * sizeof(int32_t)));
                dflash2_offered_dev_ = static_cast<int32_t*>(alloc_bytes(sizeof(int32_t)));
                dflash2_margin_dev_ = alloc(1);
                std::fprintf(stderr, "CUDA %d Muse DFlash2+MTP GPU token-decision NN loaded: %s (B=%d R=%d S=%d)\n",
                             dev_, df_path, dflash2_.block_len, dflash2_.rank, dflash2_.n_steps);
            }
            if (const char* lc_path = std::getenv("STRATA_MUSE_LOGIT_CORR_FILE"); lc_path && *lc_path) {
                std::string lc_err;
                if (!logit_corr_.load(lc_path, int(N), lc_err))
                    throw std::runtime_error("STRATA_MUSE_LOGIT_CORR_FILE: " + lc_err);
                std::fprintf(stderr, "CUDA %d Muse Vanilla-MoE Logit Error Corrector (MGLC0001) loaded: %s (R=%d alpha=%.4f)\n",
                             dev_, lc_path, logit_corr_.rank, logit_corr_.temp_scale);
            }
            const char* ec_env = std::getenv("STRATA_MUSE_ENGRAM_CORR_FILE");
            const std::string ec_path_str = (placement && !placement->engram_corr.empty())
                ? placement->engram_corr
                : (ec_env ? std::string(ec_env) : std::string());
            if (!ec_path_str.empty()) {
                const char* shard3_env = std::getenv("STRATA_MUSE_DSV41_SHARD3");
                const std::string shard3_str = (placement && !placement->dsv41_shard3.empty())
                    ? placement->dsv41_shard3
                    : ((shard3_env && *shard3_env)
                        ? std::string(shard3_env)
                        : std::string("C:\\Strata\\models\\deepseek-v4.1-flash-1214-iq2_xxs\\DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-00003-of-00007.gguf"));
                const char* q4d4_map = std::getenv("STRATA_MUSE_Q4D4_MAP");
                std::string ec_err;
                if (!engram_corr_.load(ec_path_str.c_str(), shard3_str.c_str(), int(N), ec_err, q4d4_map))
                    throw std::runtime_error("--engram-corr / STRATA_MUSE_ENGRAM_CORR_FILE: " + ec_err);
                std::fprintf(stderr, "CUDA %d Muse DSV4.1 DSE1 N-gram + mHC-Q8 Corrector loaded: %s (R=%d alpha=%.4f q4d4=%d)\n",
                             dev_, ec_path_str.c_str(), engram_corr_.rank, engram_corr_.temp_scale, engram_corr_.q4d4_loaded_ ? 1 : 0);
            }
        }
#endif
        layers_.resize((size_t) g.n_layers);
        for (int64_t l = first_; l < last_; ++l) {
            Layer& L = layers_[(size_t) l];
            auto t = [&](const char* s) { return "blk." + std::to_string(l) + "." + s; };
            L.an = upload_vec(w, t("attn_norm.weight"), N);
            L.wq = make_tiered(w, t("attn_q.weight"), QW, N);
            L.wk = make_tiered(w, t("attn_k.weight"), KVW, N);
            L.wv = make_tiered(w, t("attn_v.weight"), KVW, N);
            L.wg = make_tiered(w, t("attn_gate.weight"), QW, N);
            L.qn = upload_vec(w, t("attn_q_norm.weight"), D);
            L.kn = upload_vec(w, t("attn_k_norm.weight"), D);
            L.wo = make_tiered(w, t("attn_output.weight"), N, QW);
            L.pa = upload_vec(w, t("post_attention_norm.weight"), N);
            L.fn = upload_vec(w, t("ffn_norm.weight"), N);
            L.pf = upload_vec(w, t("post_ffw_norm.weight"), N);
            if (g.n_expert > 1) {
                L.moe = true;
                L.router_bias = w.vec(t("exp_probs_b.bias"), g.n_expert);
                // A constant all-active router always selects 0,1,2,3 in that order.
                // Check every entry, since trained routers can have the same shape.
                if (g.n_expert == 4 && g.n_expert_used == 4 && !L.router_bias &&
                    !std::getenv("STRATA_MUSE_DISABLE_FUSION")) {
                    Mat router = w.mat(t("ffn_gate_inp.weight"));
                    bool uniform = router && router.rows == 4 && router.cols == N && router.raw_type == 0;
                    for (int e = 0; uniform && e < 4; ++e) {
                        const float* row = router.row(e);
                        uniform = std::all_of(row, row + N, [](float v) { return v == 0.25f; });
                    }
                    if (uniform) L.fixed_route = Routing{{0, 1, 2, 3}, {0.25, 0.25, 0.25, 0.25}};
                }
                if (strict && L.fixed_route.experts.empty())
                    throw std::runtime_error("VRAM-only inference requires a fixed GPU expert route");
                if (L.fixed_route.experts.empty())
                    L.router = make_tiered(w, t("ffn_gate_inp.weight"), g.n_expert, N);
                const auto dn = t("ffn_down_exps.weight");
                if (!(l == 0 && routed) && !top_k_ && !L.fixed_route.experts.empty() && N <= 6656 && FF > 0 && FF <= 5120 && FF % 256 == 0 &&
                    !std::getenv("STRATA_MUSE_EXPERT_PROBE") && !std::getenv("STRATA_MUSE_SEPARATE_DOWN"))
                    L.compact = compact_down(w, dn, L.down_exps);
                if (L.compact && !std::getenv("STRATA_MUSE_SEPARATE_GATE_UP"))
                    L.paired = pair_gate_up(w, t("ffn_gate_exps.weight"), t("ffn_up_exps.weight"), L.gate_exps);
                if (!L.paired) {
                    L.gate_exps = make_tiered(w, t("ffn_gate_exps.weight"), FF * g.n_expert, N);
                    L.up_exps = make_tiered(w, t("ffn_up_exps.weight"), FF * g.n_expert, N);
                }
                if (l == 0 && routed && FF == 5120) {
                    if (L.fixed_route.experts.empty() || L.gate_exps.tier != Tier::kVram ||
                        L.up_exps.tier != Tier::kVram || L.gate_exps.type != 12 || L.up_exps.type != 12)
                        throw std::runtime_error("Julietta requires resident Q4_K gate/up and a mechanical router");
                    load_julietta(placement->julietta_layer0);
                    L.julietta = true;
                    continue;
                }
                if (!L.compact) L.down_exps = make_tiered(w, dn, N * g.n_expert, FF);
                if (down_ov_f.is_open() && L.down_exps.tier == Tier::kVram && L.down_exps.resident.raw &&
                    L.down_exps.bytes == uint64_t(down_ov_layer_bytes)) {
                    std::vector<uint8_t> buf(down_ov_layer_bytes);
                    down_ov_f.seekg(std::streamoff(24ULL + uint64_t(l) * uint64_t(down_ov_layer_bytes)));
                    down_ov_f.read(reinterpret_cast<char*>(buf.data()), std::streamsize(down_ov_layer_bytes));
                    if (!down_ov_f) throw std::runtime_error("Truncated MGSD0001 layer data");
                    cuda_check(cudaMemcpy(const_cast<void*>(L.down_exps.resident.raw), buf.data(),
                                          down_ov_layer_bytes, cudaMemcpyHostToDevice),
                               "upload distilled Q4_K down overlay");
                }
                if (jt_router_loaded_ && !jt_router_all.empty()) {
                    const size_t per_layer = size_t(g.n_expert) * size_t(N);
                    L.jt_router_52 = alloc(per_layer);
                    cuda_check(cudaMemcpy(L.jt_router_52, jt_router_all.data() + size_t(l) * per_layer,
                                          per_layer * sizeof(float), cudaMemcpyHostToDevice),
                               "upload Julietta 52L sparse router");
                } else if (jt_router_loaded_ && L.router.tier == Tier::kVram && L.router.resident.f32) {
                    L.jt_router_52 = L.router.resident.f32;
                }
                const bool q8_route = l == 0 && routed && FF == 4992;
#if defined(__CUDACC__) && !defined(__HIPCC__)
                if (!L.fixed_route.experts.empty() && !L.compact &&
                    (L.down_exps.source_q8 || (L.down_exps.type == 8 && q8_prompt::enabled("STRATA_MUSE_F16_BATCH"))) &&
                    FF > 0 && FF <= 5120 && FF % 32 == 0 && (sm_ == 86 || sm_ == 120) &&
                    !std::getenv("STRATA_MUSE_EXPERT_PROBE") &&
                    !std::getenv("STRATA_MUSE_SEPARATE_DOWN")) {
                    L.q8_group = true;
                    xq_cols_ = std::max<int64_t>(xq_cols_, 4 * FF);
                }
#endif
                if (q8_route) {
                    if (!L.q8_group || !L.down_exps.source_q8 || !L.gate_exps.source_q8 || !L.up_exps.source_q8)
                        throw std::runtime_error("Julietta Q8_0 needs grouped mechanical experts on SM86 or SM120");
                    load_julietta_q8(placement->julietta_layer0);
                    L.julietta_q8 = true;
                }
            } else {
                L.fg = make_tiered(w, t("ffn_gate.weight"), FF, N);
                L.fu = make_tiered(w, t("ffn_up.weight"), FF, N);
                L.fd = make_tiered(w, t("ffn_down.weight"), N, FF);
            }
        }
        // the order one step streams in: the placement prefetches one ahead of it
        if (!first_) stream_order_.push_back(&emb_);
        for (int64_t l = first_; l < last_; ++l) {
            Layer& L = layers_[(size_t) l];
            for (TieredMat* m : {&L.wq, &L.wk, &L.wv, &L.wg, &L.wo}) stream_order_.push_back(m);
            if (L.moe) {
                if (L.fixed_route.experts.empty()) stream_order_.push_back(&L.router);
                if (L.paired) {
                    stream_order_.push_back(&L.gate_exps);
                    stream_order_.push_back(&L.down_exps);
                } else if (!L.julietta)
                    for (TieredMat* m : {&L.gate_exps, &L.up_exps, &L.down_exps}) stream_order_.push_back(m);
            } else
                for (TieredMat* m : {&L.fg, &L.fu, &L.fd}) stream_order_.push_back(m);
        }
        const auto fused = std::count_if(layers_.begin(), layers_.end(),
            [](const Layer& l) { return !l.julietta && !l.fixed_route.experts.empty(); });
        const auto grouped = std::count_if(layers_.begin(), layers_.end(), [](const Layer& l) { return l.q8_group; });
        if (grouped)
            std::fprintf(stderr, "CUDA %d Muse Q8_0 grouped down, four experts, %lld layers\n", dev_, (long long)grouped);
        if (fused) {
            std::fprintf(stderr, "CUDA %d Muse fused gate/up for %lld all-active layers\n", dev_, (long long) fused);
            moe_up_ = alloc((size_t) (4 * FF));
            const auto compact = std::count_if(layers_.begin(), layers_.end(), [](const Layer& l) { return l.compact; });
            if (compact) {
                std::fprintf(stderr, "CUDA %d Muse compact Q4_K reduction for %lld layers\n", dev_, (long long) compact);
                const auto paired = std::count_if(layers_.begin(), layers_.end(), [](const Layer& l) { return l.paired; });
                std::fprintf(stderr, "CUDA %d Muse paired gate/up for %lld layers\n", dev_, (long long) paired);
            }
        } else if (top_k_ > 0 && FF > 0) {
            moe_up_ = alloc((size_t) (4 * FF));
        }
        if (last_ == g.n_layers) stream_order_.push_back(&out_);
        for (size_t i = 0; i < stream_order_.size(); ++i) stream_order_[i]->order = (int64_t) i;
        kv_.resize((size_t) g.n_layers);
        kv_own_.resize((size_t) g.n_layers);
        for (int64_t l = first_; l < last_; ++l) {
            kv_own_[(size_t) l].reset(alloc_raw((size_t) (2 * kInitialContext * KVW)));
            kv_[(size_t) l] = (float*) kv_own_[(size_t) l].get();
        }
        cap_ = kInitialContext;
        // A batch shares weights but never activations, positions or masks.
        // Leave streamed tensors, arbitrary routers and the probes on the
        // scalar reference until they have their own batch parity coverage.
        const char* evolve = std::getenv("STRATA_HAKUA_EVOLVE");
        if ((!evolve || std::strcmp(evolve, "0") != 0) &&
            !std::getenv("STRATA_MUSE_SERIAL_PREFILL") && !std::getenv("STRATA_MUSE_FULL_PROMPT_HEAD") &&
            !std::getenv("STRATA_MUSE_GLIMMER_DUMP") && !std::getenv("STRATA_MUSE_EXPERT_PROBE") &&
            std::all_of(stream_order_.begin(), stream_order_.end(), [](const auto* m) { return directly_addressable(m->tier); }) &&
            std::none_of(layers_.begin(), layers_.end(), [this](const Layer& l) { return l.julietta || (l.moe && !l.paired && !top_k_); })) {
            const int requested = requested_prefill_rows();
            batch_ = std::min(requested, int(kDefaultPrefillRows));
            size_t free_bytes, total_bytes;
            cuda_check(cudaMemGetInfo(&free_bytes, &total_bytes), "batch capacity");
            const size_t per_row = sizeof(float) * (4*N + 3*QW + 2*KVW + 2*FF +
                                                    (fused ? 3*19968 : 0) + xq_cols_ / 32 * 9);
#if !defined(__HIPCC__) && !defined(STRATA_USE_HIP)
            if (requested > int(kDefaultPrefillRows) && (sm_ == 86 || sm_ == 120)) {
                // Include optional workspaces before committing to a width.
                // The head and open-page snapshots never scale with the prompt.
                const size_t extra_row = sizeof(float) * (g.n_head * muse_attn_stride + D)
                                       + 512 * sizeof(int);
                const size_t moe_scratch = g.n_expert > 1 ?
                    size_t(g.n_expert) + size_t(g.n_expert_used) * FF + 2 * N : 0;
                const size_t fixed = sizeof(float) * (
                    (last_ == g.n_layers ? kMaxVerifyRows * size_t(V) : 0) + index_.size() * (513 * 129 + kMaxVerifyRows * 128)
                    + moe_scratch)
                    + sizeof(draft::Network) + draft::window * sizeof(int32_t) + sizeof(draft::Prediction);
                const uint64_t floor_mib = std::max<uint64_t>(64, reserve_mib_);
                if (floor_mib <= (free_bytes >> 20)) {
                    const size_t room = free_bytes - (floor_mib << 20);
                    for (int width = requested; width > int(kDefaultPrefillRows); width /= 2) {
                        if (room >= fixed && (room - fixed) / size_t(width) >= per_row + extra_row) {
                            batch_ = width;
                            break;
                        }
                    }
                }
            }
#endif
            if (free_bytes < per_row * batch_ + V * sizeof(float) + (64u << 20)) batch_ = 1;
            if (requested > int(kDefaultPrefillRows) && batch_ != requested)
                std::fprintf(stderr, "CUDA %d Muse prefill requested %d rows, admitted %d\n",
                             dev_, requested, batch_);
        }
        // Staged Dense and fixed 4/4 shards can share transfers across rows.
        // Explicitly opt in to the legacy F16-to-Q8 conversion separately.
        // Its rounded bytes cannot qualify a native Q8 router.
        bool q8_verify = false;
#if defined(__CUDACC__) && !defined(__HIPCC__) && !defined(STRATA_USE_HIP)
        static_assert(q8_prompt::max_rows == int(kMaxPrefillRows));
        static_assert(q8_prompt::verify_rows == int(kMaxVerifyRows));
        const bool f16_batch = q8_prompt::enabled("STRATA_MUSE_F16_BATCH");
        const bool dense_batch = g.n_expert <= 1 && FF <= 4*q8_prompt::width;
        const bool split_batch = g.n_expert == 4 && g.n_expert_used == 4 && FF <= q8_prompt::width;
        if ((q8_prompt::enabled("STRATA_MUSE_Q8_BATCH") || f16_batch) && batch_ == 1 &&
            (sm_ == 86 || sm_ == 120) && (dense_batch || split_batch) &&
            N >= 256 && N <= q8_prompt::hidden && N % 256 == 0 && D <= 128 &&
            QW <= 4096 && KVW <= 256 && V <= INT32_MAX / q8_prompt::max_rows &&
            FF > 0 && FF % 32 == 0 &&
            (!evolve || std::strcmp(evolve, "0") != 0) &&
            !std::getenv("STRATA_MUSE_SERIAL_PREFILL") && !std::getenv("STRATA_MUSE_FULL_PROMPT_HEAD") &&
            !std::getenv("STRATA_MUSE_GLIMMER_DUMP") && !std::getenv("STRATA_MUSE_EXPERT_PROBE") &&
            std::all_of(layers_.begin() + first_, layers_.begin() + last_, [](const Layer& l) {
                return !l.moe || (l.q8_group && !l.compact && !l.paired && !l.julietta &&
                                  l.fixed_route.experts.size() == 4);
            }) &&
            std::all_of(stream_order_.begin(), stream_order_.end(), [f16_batch](const TieredMat* m) {
                return (m->type == 12 || (m->type == 8 && (m->source_q8 || f16_batch))) &&
                       (m->tier == Tier::kVram || m->tier == Tier::kRamPinned || m->tier == Tier::kRam);
            })) {
            size_t available = 0, total = 0;
            cuda_check(cudaMemGetInfo(&available, &total), "Q8 prompt capacity");
            const int requested = requested_prefill_rows();
            const auto admission = q8_prompt::admit(requested, q8_prompt::enabled("STRATA_MUSE_Q8_VERIFY"),
                available, V, index_.size(), xq_cols_,
                sizeof(draft::Network) + draft::window * sizeof(int32_t) + sizeof(draft::Prediction));
            batch_ = admission.rows;
            q8_prompt_ = batch_ > 1;
            q8_verify = admission.verify;
            if (q8_prompt_ && jt_order_) jt_batch_orders_ = static_cast<int*>(alloc_bytes(batch_ * 4 * sizeof(int)));
            std::fprintf(stderr, "CUDA %d Muse Q8_0 prompt requested %d rows, admitted %d, staged=%d\n",
                         dev_, requested, batch_, int(stage_bytes_ > 0));
        }
#endif
        const int B = batch_;
        constexpr int verify_rows = int(kMaxVerifyRows);
        q8_imma_ = B >= verify_rows && (sm_ == 86 || sm_ == 120) &&
            q8_prompt::enabled("STRATA_MUSE_Q8_IMMA") &&
            std::any_of(stream_order_.begin(), stream_order_.end(),
                        [](const TieredMat* m) { return m->type == 8; });
        // Streamed Q8 runners require explicit admission for the extra
        // verification head and per-token snapshots of the open QSA page.
        const auto* lookup = std::getenv("STRATA_MUSE_LOOKUP");
        const bool neural = placement && !placement->julietta_draft.empty();
        if ((!q8_prompt_ || q8_verify) && B >= verify_rows && (sm_ == 86 || sm_ == 120) &&
            (neural || (placement && placement->engram) || (lookup && !std::strcmp(lookup,"1"))) &&
            V <= INT32_MAX / verify_rows && N >= 256) {
            size_t bytes=0, total=0;
            cuda_check(cudaMemGetInfo(&bytes,&total),"verification head capacity");
            history_enabled_ = bytes > size_t(verify_rows) * (V + index_.size()*128) * sizeof(float) + (64u << 20);
        }
#if !defined(__HIPCC__) && !defined(STRATA_USE_HIP)
        if (neural) {
            serial_draft_ = !history_enabled_ && (sm_ == 86 || sm_ == 120) && g.n_expert == 4 &&
                            g.n_expert_used == 4 && FF % 32 == 0 && FF % 256 != 0 &&
                            std::all_of(layers_.begin() + first_, layers_.begin() + last_, [](const Layer& layer) {
                                return layer.moe && !layer.fixed_route.experts.empty() && layer.down_exps.source_q8 &&
                                       layer.gate_exps.source_q8 && layer.up_exps.source_q8;
                            });
            if (!history_enabled_ && !serial_draft_)
                throw std::runtime_error("Julietta proposal needs eight resident rows or all-active Q8_0 on SM86 or SM120");
            if (serial_draft_)
                std::fprintf(stderr, "CUDA %d Muse Julietta Q8_0 target, sequential token verification\n", dev_);
            if (first_ == 0) {
                const auto weights = draft::read(placement->julietta_draft);
                proposal_net_ = static_cast<draft::Network*>(alloc_bytes(sizeof(weights)));
                proposal_in_ = static_cast<int32_t*>(alloc_bytes(draft::window*sizeof(int32_t)));
                proposal_out_ = static_cast<draft::Prediction*>(alloc_bytes(sizeof(draft::Prediction)));
                cuda_check(cudaMemcpy(proposal_net_, &weights, sizeof(weights), cudaMemcpyHostToDevice),
                           "Julietta draft upload");
                std::fprintf(stderr, "CUDA %d Muse Julietta neural draft, %d visible tokens, %d predictions\n",
                             dev_, draft::window, draft::rows-1);
            }
        }
        const auto* active = std::getenv("STRATA_MUSE_QSA_PARALLEL");
        // Q8 batches retain the chronological QSA selection and one-warp
        // attention recurrence of the scalar runner, parallel across tokens.
        parallel_index_ = !q8_prompt_ && !index_.empty() && B > 1 && (sm_ == 86 || sm_ == 120) &&
                          (!active || std::strcmp(active,"0") != 0);
        const auto* parallel = std::getenv("STRATA_MUSE_PARALLEL_ATTN");
        if (!q8_prompt_ && B > 1 && g.n_head == 32 && g.n_head_kv == 2 && D == 128 && (sm_ == 86 || sm_ == 120) &&
            (!parallel || std::strcmp(parallel,"0") != 0)) {
            const size_t count = size_t(B) * g.n_head * muse_attn_stride;
            size_t available=0,total=0;
            cuda_check(cudaMemGetInfo(&available,&total),"attention capacity");
            if (available > count*sizeof(float) + (64u << 20)) {
                attn_scores_ = alloc(count);
                if (parallel_index_) page_ids_ = static_cast<int*>(alloc_bytes(B*512*sizeof(int)));
                std::fprintf(stderr,"CUDA %d Muse parallel attention 32Q/2K D=128\n",dev_);
            }
        }
        const auto* qk = std::getenv("STRATA_MUSE_FUSED_QK");
        if ((!evolve || std::strcmp(evolve,"0") != 0) && (!qk || std::strcmp(qk,"0") != 0) &&
            (sm_ == 86 || sm_ == 120) && fused_qk_width(int(D))) {
            phase_ = static_cast<float2*>(alloc_bytes(size_t(B) * (D/2) * sizeof(float2)));
            std::fprintf(stderr,"CUDA %d Muse fused QK width %d\n",dev_,int(D));
        }
#endif
        const char* tensor = std::getenv("STRATA_MUSE_IMMA");
        const auto* fp32 = std::getenv("STRATA_MUSE_Q4_ACTIVATION_FP32");
        audit_q4_ = fp32 && !std::strcmp(fp32, "1");
        if (audit_q4_)
            std::fprintf(stderr, "CUDA %d Muse Q4_K audit using FP32 activations\n", dev_);
        allow_imma_ = !audit_q4_ && B >= 8 && (!tensor || std::strcmp(tensor, "0") != 0);
        if (allow_imma_ && B >= 16 && (sm_ == 86 || sm_ == 120)) {
            const auto* opt = std::getenv(sm_ == 86 ? "STRATA_MUSE_PACK_86_SM86" : "STRATA_MUSE_PACK_86_SM120");
            if (opt && *opt && std::strcmp(opt, "0")) {
                if (!std::strcmp(opt, "pack8")) q4_pack86_ = &q4_batch::tensor8_packed86<false, 1>;
                else if (!std::strcmp(opt, "packn8")) q4_pack86_ = &q4_batch::tensor8_packed86<true, 1>;
                else if (!std::strcmp(opt, "pack16")) q4_pack86_ = &q4_batch::tensor8_packed86<false, 2>;
                else if (!std::strcmp(opt, "packn16")) q4_pack86_ = &q4_batch::tensor8_packed86<true, 2>;
                else if (!std::strcmp(opt, "pack32")) q4_pack86_ = &q4_batch::tensor8_packed86<false, 4>;
                else if (!std::strcmp(opt, "packn32")) q4_pack86_ = &q4_batch::tensor8_packed86<true, 4>;
                else if (!std::strcmp(opt, "triplet")) q4_pack86_ = &q4_batch::tensor8_packed86<false, 2, true>;
                else if (!std::strcmp(opt, "tripletn")) q4_pack86_ = &q4_batch::tensor8_packed86<true, 2, true>;
                else if (!std::strcmp(opt, "triplet32")) q4_pack86_ = &q4_batch::tensor8_packed86<false, 4, true>;
                else if (!std::strcmp(opt, "tripletn32")) q4_pack86_ = &q4_batch::tensor8_packed86<true, 4, true>;
                else throw std::runtime_error("Invalid STRATA_MUSE_PACK_86_SM86/SM120 mode");
                std::fprintf(stderr, "CUDA %d Muse Q4_K FFN prepack configured: %s\n", dev_, opt);
            }
        }
        // The selected function stays fixed for this runner, including
        // CUDA graph capture. All other row counts use tensor8.
        if (allow_imma_ && B >= 32 && (sm_ == 86 || sm_ == 120)) {
            const char* opt = std::getenv(sm_ == 86 ? "STRATA_MUSE_Q4_85_SM86" : "STRATA_MUSE_Q4_85_SM120");
            if (opt && *opt && std::strcmp(opt, "0")) {
                using q4_batch::Kernel85;
                if (!std::strcmp(opt, "mma")) q4_85_ = &q4_batch::tensor8_85<Kernel85::mma>;
                else if (!std::strcmp(opt, "direct")) q4_85_ = &q4_batch::tensor8_85<Kernel85::direct>;
                else if (!std::strcmp(opt, "reuse2")) q4_85_ = &q4_batch::tensor8_85<Kernel85::reuse2>;
                else if (!std::strcmp(opt, "rows2")) q4_85_ = &q4_batch::tensor8_rows85<false>;
                else if (!std::strcmp(opt, "rows2direct")) q4_85_ = &q4_batch::tensor8_rows85<true>;
                else if (!std::strcmp(opt, "bias")) q4_85_ = &q4_batch::tensor8_86<false, false>;
                else if (!std::strcmp(opt, "biasd")) q4_85_ = &q4_batch::tensor8_86<true, false>;
                else if (!std::strcmp(opt, "mix")) q4_85_ = &q4_batch::tensor8_86<false, true>;
                else if (!std::strcmp(opt, "mixd")) q4_85_ = &q4_batch::tensor8_86<true, true>;
                else if (!std::strcmp(opt, "square")) q4_85_ = &q4_batch::tensor8_86<false, false, 2>;
                else if (!std::strcmp(opt, "squared")) q4_85_ = &q4_batch::tensor8_86<true, false, 2>;
                else if (!std::strcmp(opt, "fac8")) q4_85_ = &q4_batch::tensor8_factor86<false, false, 1>;
                else if (!std::strcmp(opt, "native8")) q4_85_ = &q4_batch::tensor8_factor86<false, true, 1>;
                else if (!std::strcmp(opt, "fac16")) q4_85_ = &q4_batch::tensor8_factor86<false, false, 2>;
                else if (!std::strcmp(opt, "native16")) q4_85_ = &q4_batch::tensor8_factor86<false, true, 2>;
                else if (!std::strcmp(opt, "fac16d")) q4_85_ = &q4_batch::tensor8_factor86<true, false, 2>;
                else throw std::runtime_error("Invalid STRATA_MUSE_Q4_85_SM86/SM120 mode");
                std::fprintf(stderr, "CUDA %d Muse Q4_K 32-row experiment enabled: %s\n", dev_, opt);
            }
        }
        if (B > 1) {
            const auto* graph = std::getenv("STRATA_MUSE_GRAPH");
            // Zero-sync Top-K MoE (Q4_K aligned) has no host syncs, so CUDA Graph capture is safe.
            const bool jt_graph_safe = !jt_router_loaded_ || (top_k_ > 0 && !audit_q4_ && (N % 256 == 0) && (FF % 256 == 0));
            if (!q8_prompt_ && jt_graph_safe && (!graph || std::strcmp(graph, "0") != 0) && (sm_ == 86 || sm_ == 120))
                cursor_ = static_cast<int*>(alloc_bytes(sizeof(int)));
#ifdef STRATA_MUSE_WIN_RELAY
            const char* pipeline = std::getenv("STRATA_MUSE_VERIFY_PIPELINE");
            if (history_enabled_ && cursor_ && (first_ || last_ != g.n_layers) &&
                pipeline && !std::strcmp(pipeline, "1")) {
                size_t free_b = 0, total_b = 0;
                cuda_check(cudaMemGetInfo(&free_b, &total_b), "Muse verification capacity");
                const size_t extra = kMaxVerifySpan * (sizeof(int32_t) + index_.size()*128*sizeof(float));
                if (free_b > extra + (64u << 20))
                    queued_ids_ = static_cast<int32_t*>(alloc_bytes(kMaxVerifySpan*sizeof(int32_t)));
            }
#endif
            for (auto& [layer, ix] : index_) {
                // Positions 0..2050 touch pages 0..512. Reserve the partial
                // page too so its first three keys survive the graph boundary.
                if (history_enabled_) ix.partial = alloc((verify_rows + (queued_ids_ ? kMaxVerifySpan : 0)) * 128);
                ix.capacity = 513;
                ix.keys.reset(alloc_raw(ix.capacity * 128));
                if (ix.cone) ix.scores.reset(alloc_raw(ix.capacity));
            }
            key_batch_ = alloc(B * KVW);
            value_batch_ = alloc(B * KVW);
            std::fprintf(stderr, "CUDA %d Muse prefill batch %d, causal KV\n", dev_, B);
            if (q8_prompt_ && history_enabled_)
                std::fprintf(stderr, "CUDA %d Muse Q8_0 eight-row verifier, chronological attention\n", dev_);
        }
#if defined(__CUDACC__) && !defined(__HIPCC__) && !defined(STRATA_USE_HIP)
        const auto* tail = std::getenv("STRATA_MUSE_PP_TAIL");
        prompt_tail_ = B > 1 && (sm_ == 86 || sm_ == 120) && tail && !std::strcmp(tail, "1");
#if __CUDACC_VER_MAJOR__ >= 12
        const auto* input = std::getenv("STRATA_MUSE_GRAPH_INPUT");
        // cursor_ is allocated only for stable device pointers, including
        // an immutable mapped embedding owned by this model.
        graph_input_ = cursor_ && input && !std::strcmp(input, "1");
        packed_ids_ = graph_input_ && !first_ && tok_dev_ && directly_addressable(emb_.tier) &&
                      emb_.type >= 0 && emb_.resident.raw;
#endif
        if (prompt_tail_ || graph_input_)
            std::fprintf(stderr, "CUDA %d Muse prompt tail=%d graph input=%d packed IDs=%d\n",
                         dev_, int(prompt_tail_), int(graph_input_), int(packed_ids_));
#endif
        const auto* fused_ops = std::getenv("STRATA_MUSE_FUSED_OPS");
        fused_ops_ = fused_ops && !std::strcmp(fused_ops, "1");
        const auto* gqa_attn = std::getenv("STRATA_MUSE_GQA_ATTN");
        gqa_attn_ = gqa_attn && !std::strcmp(gqa_attn, "1");
        const auto* q4_tc32_env = std::getenv("STRATA_MUSE_Q4_TC32");
        q4_tc32_ = allow_imma_ && (sm_ == 86 || sm_ == 120) && q4_tc32_env && !std::strcmp(q4_tc32_env, "1");
        pdl_ctx_.init(dev_, sm_);
        pdl_ = pdl_ctx_.hardware_pdl();
        if (fused_ops_ || gqa_attn_ || q4_tc32_ || pdl_ctx_.mode() != MusePdlMode::kOff)
            std::fprintf(stderr, "CUDA %d Muse opt-in kernels: fused_ops=%d gqa_attn=%d q4_tc32=%d pdl=%s\n",
                         dev_, int(fused_ops_), int(gqa_attn_), int(q4_tc32_),
                         pdl_ctx_.hardware_pdl() ? "hw-sm120"
                         : pdl_ctx_.sm86_dual_stream() ? "compat-sm86-dual"
                         : pdl_ctx_.mode() == MusePdlMode::kCompatSm86 ? "compat-sm86" : "off");
        if (fused && std::any_of(layers_.begin(), layers_.end(), [](const Layer& l) { return l.compact; }))
            compact_fg_ = alloc(B * 2 * 19968);
        x_ = alloc(B * N); h_ = alloc(B * N); q_ = alloc(B * QW); z_ = alloc(B * QW);
        o_ = alloc(B * QW); aout_ = alloc(B * N);
        fg_ = alloc(B * (B > 1 && fused ? std::max<int64_t>(FF, 19968) : FF));
        fu_ = alloc(B * FF); fd_ = alloc(B * N);
        logits_ = alloc((history_enabled_ && last_ == g.n_layers ? verify_rows : 1) * V);
        if (std::getenv("STRATA_MUSE_GLIMMER_TEST_OCCUPY") != nullptr) {
            // the test hook: both slots look occupied by not-yet-used tensors, so every streamed use
            // must take the cancel path (the state the real MoE-4 run once hit)
            stage_dummy_.order = std::numeric_limits<int64_t>::max();
            occupant_[0] = occupant_[1] = &stage_dummy_;
        }
        if (xq_cols_ > 0) {
            const int64_t xq_elems = std::max<int64_t>((int64_t) B * xq_cols_,
                                                       top_k_ > 0 ? (int64_t) top_k_ * FF : 0);
            xq_ = alloc((size_t) (xq_elems / 32 * 9));   // a q8_1 block is 36 bytes (9 floats)
        }
        if (top_k_ > 0 && N % 32 == 0) xq_h_ = alloc((size_t) (B * N / 32 * 9));
        if (g.n_expert > 1) {
            rl_ = alloc((size_t) g.n_expert);
            moe_fg_ = alloc((size_t) (g.n_expert_used * g.n_ff) * (q8_prompt_ ? B : 1));
            moe_acc_ = (double*) alloc_bytes((size_t) g.n_embd * sizeof(double));
        }
        if (q8_imma_ && q8_prompt_ && g.n_expert == 4) {
            // Do not overcommit a stage-constrained card. Retain the existing
            // warp-per-expert DP4A path if there is no extra output workspace.
            size_t available=0, total=0;
            const size_t need=q8_exact::down4_floats(B,int(N));
            cuda_check(cudaMemGetInfo(&available,&total), "Q8 verification workspace");
            if (need && available >= need*sizeof(float) + (66u<<20)) q8_workspace_=alloc(need);
        }
        cuda_check(cudaGetLastError(), "the setup");
    }

    ~CudaModel() override {
        cudaSetDevice(dev_);
#ifdef STRATA_MUSE_WIN_RELAY
        if (mapped_embedding_) {
            // A cancelled GEN may have a final graph or prefill in flight.
            // Wait once at teardown, never per lookup or per graph replay.
            const auto e = cudaDeviceSynchronize();
            if (e != cudaSuccess)
                std::fprintf(stderr, "CUDA %d Muse mapped teardown: %s\n", dev_, cudaGetErrorString(e));
        }
#endif
        graphs_.clear();
        for (TieredMat* m : stream_order_)
            if (m->ready != nullptr) cudaEventDestroy(m->ready);
        if (copy_stream_ != nullptr) cudaStreamDestroy(copy_stream_);
        if (jt_route_idx_ != nullptr) cudaFreeHost(jt_route_idx_);
        if (jt_route_w_ != nullptr) cudaFreeHost(jt_route_w_);
#if defined(__CUDACC__) && !defined(__HIPCC__) && !defined(STRATA_USE_HIP)
        dflash2_.free_all();
        logit_corr_.free_all();
        engram_corr_.free_all();
#endif
        for (cudaEvent_t& e : slot_done_)
            if (e != nullptr) cudaEventDestroy(e);
        for (cudaEvent_t& e : dma_done_)
            if (e != nullptr) cudaEventDestroy(e);
        for (void* p : host_pinned_) cudaFreeHost(p);
        for (void* p : host_pageable_) std::free(p);
        spill_out_.close();
        spill_in_.close();   // the file must be closed before it can be removed (Windows)
        if (!spill_path_.empty()) {
            std::error_code ec;
            std::filesystem::remove(spill_path_, ec);
        }
    }

#ifdef STRATA_MUSE_WIN_RELAY
    void connect_relay(CudaModel& next, strata::comm::win_p2p_si::CudaPseudoP2PChannel& relay, bool overlap) {
        relay_ = &relay;
        next.relay_prefill_ = overlap;
        connect_peer(next);
    }
#endif
    void connect_peer(CudaModel& next) {
        peer_out_ = next.x_;
        peer_device_ = next.dev_;
        next.peer_input_ = true;
    }
    const Config& config() const override { return cfg_; }
    int64_t position() const override { return pos_; }

    void reset() override {
        pos_ = 0;
#if defined(__CUDACC__) && !defined(__HIPCC__) && !defined(STRATA_USE_HIP)
        engram_corr_.reset();
#endif
        cudaSetDevice(dev_);
        for (const DevPtr& p : kv_own_)
            if (p) cudaMemset(p.get(), 0, kv_bytes());
        (void) cudaGetLastError();
    }

    bool step(int64_t token, std::vector<float>& logits, std::string& err) override {
        return forward_step(token, logits, err, false);
    }
    bool prefill_step(int64_t token, std::vector<float>& logits, std::string& err) override {
        static const bool enabled = !std::getenv("STRATA_MUSE_FULL_PROMPT_HEAD") &&
                                    !std::getenv("STRATA_MUSE_GLIMMER_DUMP") &&
                                    !std::getenv("STRATA_MUSE_EXPERT_PROBE");
        return forward_step(token, logits, err, enabled && last_ == cfg_.g.n_layers);
    }
    bool step_top1(int64_t token, std::vector<float>& scratch, int64_t& best, std::string& err) override {
        return forward_step(token, scratch, err, false, &best);
    }
    bool prepare_prompt(size_t tokens, std::string& err) override {
        // A growth invalidates every recorded graph. At the start of a
        // request, grow once to the same power of two the first <=2048
        // prompt tokens would have required, without copying old KV.
        if (!cursor_ || pos_ || tokens <= size_t(cap_) || cap_ >= 2048) return true;
        const char* opt = std::getenv("STRATA_MUSE_KV_HINT");
        if (opt && std::strcmp(opt, "0") == 0) return true;
        try {
            const auto want = std::bit_ceil(std::min<size_t>(tokens,2048));
            cuda_check(cudaSetDevice(dev_), "KV hint device");
            size_t free_b = 0, total_b = 0;
            cuda_check(cudaMemGetInfo(&free_b,&total_b), "KV hint capacity");
            // Charge all new pages while retaining the current pages, and
            // preserve the entire requested GPU reserve. Tight configurations
            // still use the existing per-step admission and growth.
            const uint64_t row_bytes = 2ull*cfg_.g.n_head_kv*cfg_.g.head_dim*sizeof(float);
            if (reserve_mib_ > (free_b >> 20)) return true;
            const uint64_t available = free_b - (reserve_mib_ << 20);
            if (!row_bytes || available/row_bytes/want < uint64_t(last_-first_)) return true;
            reserve(int64_t(want));
            std::fprintf(stderr,"CUDA %d Muse prompt KV reserved %zu positions\n",dev_,want);
            return true;
        } catch (const std::exception& e) {
            err=e.what();
            return false;
        }
    }
    size_t prefill_width() const override {
        // Do not send an entire wide batch through the serial QSA transition.
        // Consume the prefix, then use the existing scalar initializer at 2051.
        if (batch_ > int(kDefaultPrefillRows) && !index_.empty() && pos_ <= 2051)
            return size_t(std::min<int64_t>(batch_, std::max<int64_t>(1, 2051 - pos_)));
        return size_t(batch_);
    }

    size_t verify_width() const override {
        // Let the scalar step initialize each temporal bound at 2051.
        if (!history_enabled_ || (!index_.empty() && pos_ + int64_t(kMaxVerifyRows) > 2051 &&
                                  !(parallel_index_ && pos_ > 2051))) return 0;
        return kMaxVerifyRows;
    }

    // Called when only one half of a split runner admitted an eight-row
    // verifier. Neither half may submit a speculative KV update alone.
    void match_serial_q8_draft() {
        if (q8_prompt_ && history_enabled_) {
            history_enabled_ = false;
            serial_draft_ = true;
            std::fprintf(stderr, "CUDA %d Muse Q8_0 using the peer's serial verifier\n", dev_);
        }
    }
    bool serial_verification() const override {
        return serial_draft_ || (q8_prompt_ && history_enabled_ && !index_.empty() &&
                                 pos_ + int64_t(kMaxVerifyRows) > 2051);
    }
    bool has_neural_draft() const override {
#if defined(__CUDACC__) && !defined(__HIPCC__) && !defined(STRATA_USE_HIP)
        if (dflash2_.valid() && last_ == cfg_.g.n_layers && history_enabled_) return true;
#endif
        return proposal_net_ != nullptr;
    }
    bool propose(std::span<const int32_t> history, std::span<int64_t> ids,
                 bool& offered, std::string& err) override {
        offered = false;
#if defined(__CUDACC__) && !defined(__HIPCC__) && !defined(STRATA_USE_HIP)
        if (dflash2_.valid() && dflash2_h_last_ && dflash2_h_draft_ && last_ == cfg_.g.n_layers &&
            history_enabled_ && !history.empty() && ids.size() == size_t(dflash2::kBlockLen + 1)) {
            try {
                cuda_check(cudaSetDevice(dev_), "DFlash2 device");
                const int64_t N = cfg_.g.n_embd;
                const int64_t V = cfg_.g.n_vocab;
                const float floor = [] {
                    const char* v = std::getenv("STRATA_MUSE_DFLASH2_FLOOR");
                    if (!v || !*v) return 0.5f;
                    char* end = nullptr;
                    const float f = std::strtof(v, &end);
                    return (end && *end == '\0' && std::isfinite(f)) ? f : 0.5f;
                }();
                // 1. DFlash2 parallel 7-token block diffusion + MTP hidden projection on GPU
                cuda_check(dflash2::run_hidden(dflash2_, dflash2_h_last_, dflash2_h_draft_, nullptr), "DFlash2 hidden");
                launch_rms_norm(dflash2_h_draft_, out_norm_, N, dflash2::kBlockLen, 0.0f, nullptr);
                // 2. Shared target LM head projection for all 7 slots on GPU
                const GpuMat& out_m = use(out_);
                gemv_rows(out_m, dflash2_h_draft_, logits_, 0, V, nullptr, dflash2::kBlockLen, nullptr);
                done(out_);
                // 3. GPU-internal token decision (CIK exact posterior mass + QSA + Light-Cone MuseCone; zero host logit copy)
                const float* df_qsa_keys = nullptr;
                const MuseCone* df_cone = nullptr;
                int df_qsa_pos = 0;
                if (!index_.empty() && pos_ >= 8) {
                    const auto& ix = index_.rbegin()->second;
                    if (ix.keys && size_t((pos_ - 1) / 4) < ix.capacity) {
                        df_qsa_keys = static_cast<const float*>(ix.keys.get());
                        df_qsa_pos = int(pos_);
                    }
                    df_cone = ix.cone;
                }
                cuda_check(dflash2::run_token_decision(
                               logits_, int(V), history.back(), floor, df_qsa_keys, df_qsa_pos, df_cone,
                               dflash2_ids_dev_, dflash2_offered_dev_, dflash2_margin_dev_, nullptr),
                           "DFlash2 token decision");
                int32_t h_ids[dflash2::kBlockLen + 1]{};
                int32_t h_off = 0;
                cuda_check(cudaMemcpy(h_ids, dflash2_ids_dev_, sizeof(h_ids), cudaMemcpyDeviceToHost), "DFlash2 ids");
                cuda_check(cudaMemcpy(&h_off, dflash2_offered_dev_, sizeof(h_off), cudaMemcpyDeviceToHost), "DFlash2 off");
                if (h_off == 1) {
                    for (size_t j = 0; j < ids.size(); ++j) {
                        if (h_ids[j] < 0 || h_ids[j] >= V) throw std::runtime_error("DFlash2 token out of vocab");
                        ids[j] = h_ids[j];
                    }
                    offered = true;
                    return true;
                }
                // Cascade fallback: if DFlash2 confidence < floor, fall through to Julietta+QSA (if loaded) or DSE1
                if (!proposal_net_) return true;
            } catch (const std::exception& e) {
                err = e.what();
                return false;
            }
        }
#endif
        if (!proposal_net_ || history.empty() || ids.size() != draft::rows ||
            (!serial_verification() && ids.size() != verify_width())) {
            err = "invalid Julietta proposal request";
            return false;
        }
        try {
            const auto tail = history.last(std::min<size_t>(history.size(),draft::window));
            cuda_check(cudaSetDevice(dev_), "Julietta draft device");
            cuda_check(cudaMemcpy(proposal_in_, tail.data(), tail.size_bytes(), cudaMemcpyHostToDevice),
                       "Julietta draft context");
            const float floor = [] {
                const char* v = std::getenv("STRATA_MUSE_DRAFT_FLOOR");
                if (!v || !*v) return 0.f;
                char* end = nullptr;
                const float f = std::strtof(v, &end);
                return (end && *end == '\0' && std::isfinite(f)) ? f : 0.f;
            }();
            const float* qsa_keys = nullptr;
            int qsa_pos = 0;
            static const bool qsa_draft = [] {
                const char* q = std::getenv("STRATA_MUSE_QSA_DRAFT");
                return q && !std::strcmp(q, "1");
            }();
            if (qsa_draft && !index_.empty() && pos_ >= 8) {
                const auto& ix = index_.rbegin()->second;
                if (ix.keys && size_t((pos_ - 1) / 4) < ix.capacity) {
                    qsa_keys = static_cast<const float*>(ix.keys.get());
                    qsa_pos = int(pos_);
                }
            }
            cuda_check(draft::run(proposal_net_,proposal_in_,int(tail.size()),int(cfg_.g.n_vocab),proposal_out_,
                                  floor,nullptr,qsa_keys,qsa_pos),
                       "Julietta proposal");
            draft::Prediction p{};
            cuda_check(cudaMemcpy(&p,proposal_out_,sizeof(p),cudaMemcpyDeviceToHost), "Julietta draft IDs");
            if (!std::isfinite(p.margin) || p.ids[0] != history.back() || (p.offered != 0 && p.offered != 1))
                throw std::runtime_error("invalid Julietta prediction");
            if (p.offered) {
                for (size_t j=0; j<ids.size(); ++j) {
                    if (p.ids[j]<0 || p.ids[j]>=cfg_.g.n_vocab)
                        throw std::runtime_error("Julietta proposal outside vocabulary");
                    ids[j]=p.ids[j];
                }
                offered=true;
            }
            return true;
        } catch (const std::exception& e) {
            err=e.what();
            return false;
        }
    }

    bool history_forward(std::span<const int64_t> ids, std::span<int64_t> predictions,
                         std::vector<float>& scratch, std::string& err) {
        if (ids.empty() || ids.size()!=verify_width() || ids.size()!=predictions.size()) {
            err = "invalid Muse verification shape";
            return false;
        }
        return forward_step(ids.front(), scratch, err, false, predictions.data(), ids);
    }

    bool pipeline_ready() const {
        return queued_ids_ && verify_width() == kMaxVerifyRows &&
               (index_.empty() || pos_ + int64_t(kMaxVerifySpan) <= 2051);
    }

    // Submit one fixed-size tile. The CUDA graph always writes its normal
    // eight-row scratch. Preserve the open page after every token separately,
    // so rejecting a token in an earlier tile also restores that tile's sum.
    bool queue_history(std::span<const int64_t> ids, size_t offset, std::vector<float>& scratch,
                       std::string& err) {
        if (!queued_ids_ || ids.size()!=verify_width() || ids.size()!=kMaxVerifyRows ||
            offset > kMaxVerifySpan - ids.size()) {
            err = "invalid pipelined Muse tile";
            return false;
        }
        int64_t unused[kMaxVerifyRows];
        if (!forward_step(ids.front(), scratch, err, false, unused, ids, false, queued_ids_+offset))
            return false;
        for (auto& [layer, ix] : index_) {
            cuda_check(cudaMemcpyAsync(ix.partial+(kMaxVerifyRows+offset)*128, ix.partial,
                                       ids.size()*128*sizeof(float), cudaMemcpyDeviceToDevice),
                       "Muse pipelined QSA snapshot");
        }
        return true;
    }
    void collect_history(std::span<int64_t> predictions) {
        if (!queued_ids_ || last_!=cfg_.g.n_layers || predictions.size()>kMaxVerifySpan)
            throw std::runtime_error("invalid Muse verification output");
        cuda_check(cudaSetDevice(dev_), "Muse verification output device");
        int32_t ids[kMaxVerifySpan];
        cuda_check(cudaMemcpy(ids,queued_ids_,predictions.size()*sizeof(*ids),cudaMemcpyDeviceToHost),
                   "Muse pipelined predictions");
        for (size_t i=0; i<predictions.size(); ++i) {
            if (ids[i]<0 || ids[i]>=cfg_.g.n_vocab) throw std::runtime_error("invalid pipelined token");
            predictions[i] = ids[i];
        }
    }

    bool finish_history(size_t submitted, size_t keep, std::string& err) {
        if (!keep || keep>submitted || submitted>size_t(pos_)) {
            err = "invalid Muse verified prefix";
            return false;
        }
        const auto discarded = int64_t(submitted - keep);
        if (!discarded) return true;
        try {
            cuda_check(cudaSetDevice(dev_), "history device");
            const int64_t end = pos_ - discarded;
            // The KV cache is position-addressed, never circular. Future
            // writes replace rejected rows. The open QSA page is a running
            // sum, so it must be restored even if the rejected suffix closed
            // it. No completed page preceding the split can have changed.
            for (auto& item : index_) {
                auto& ix = item.second;
                const auto* rows = ix.partial + (submitted > kMaxVerifyRows ? kMaxVerifyRows*128 : 0);
                cuda_check(muse_index_restore(static_cast<float*>(ix.keys.get()), rows,
                                              pos_>2051 ? ix.cone : nullptr, end, keep, nullptr),
                           "restore verified QSA prefix");
            }
            pos_ = end;
            step_no_ -= discarded;
#if defined(__CUDACC__) && !defined(__HIPCC__) && !defined(STRATA_USE_HIP)
            engram_corr_.truncate(end);
#endif
            return true;
        } catch (const std::exception& e) {
            err = e.what();
            return false;
        }
    }

    bool verify_history(std::span<const int64_t> ids, std::span<int64_t> predictions,
                        size_t& keep, std::vector<float>& scratch, std::string& err) override {
        if (!history_forward(ids,predictions,scratch,err)) return false;
        keep = muse_verified_prefix(ids,predictions);
        return finish_history(ids.size(),keep,err);
    }
    bool prefill_many(std::span<const int64_t> ids, std::vector<float>& scratch, std::string& err) override {
        if (ids.empty()) return true;
        if (ids.size() > prefill_width() || ids.size() == 1)
            return Runner::prefill_many(ids, scratch, err);
        return forward_step(ids.front(), scratch, err, last_ == cfg_.g.n_layers, nullptr, ids);
    }
    bool can_finish_prompt(size_t rows) const override {
        // No sparse-boundary changes, no speculative rows and no extra
        // vocabulary storage. Earlier shards still forward the whole batch.
        return prompt_tail_ && rows >= 2 && rows <= size_t(batch_) &&
               rows <= kMaxPrefillRows && pos_ <= 2048 - int64_t(rows);
    }
    bool finish_prompt(std::span<const int64_t> ids, std::vector<float>& scratch,
                       int64_t* best, std::string& err) override {
        if (!can_finish_prompt(ids.size()) || last_ != cfg_.g.n_layers) {
            err = "invalid final Muse prompt group";
            return false;
        }
        return forward_step(ids.front(), scratch, err, false, best, ids, true);
    }
    bool forward_step(int64_t token, std::vector<float>& logits, std::string& err, bool kv_only,
                      int64_t* best = nullptr, std::span<const int64_t> batch = {}, bool last_only = false,
                      int32_t* queued = nullptr) {
        try {
            const core::ModelGeometry& g = cfg_.g;
            if (token < 0 || token >= g.n_vocab)
                throw std::runtime_error("Muse-Glimmer CUDA: token " + std::to_string(token) + " is outside the vocabulary");
            cuda_check(cudaSetDevice(dev_), "cudaSetDevice");
            const int rows = batch.empty() ? 1 : (int) batch.size();
            const int outputs = last_only ? 1 : rows;
            if (rows > batch_ || rows > int(kMaxPrefillRows) ||
                (best && outputs > int(kMaxVerifyRows)) ||
                (last_only && (kv_only || last_ != g.n_layers || !can_finish_prompt(batch.size()))) ||
                (rows > 1 && !last_only && last_ == g.n_layers && !kv_only && (!best || !history_enabled_)))
                throw std::runtime_error("invalid Muse prompt or verification width");
            int32_t ids[kMaxPrefillRows];
            ids[0] = (int32_t) token;
            for (size_t i = 0; i < batch.size(); ++i) {
                if (batch[i] < 0 || batch[i] >= g.n_vocab)
                    throw std::runtime_error("Muse-Glimmer CUDA: prompt id is outside the vocabulary");
                ids[i] = (int32_t) batch[i];
            }
            reserve(pos_ + rows);
            std::future<void> prompt_engram;
#if defined(__CUDACC__) && !defined(__HIPCC__) && !defined(STRATA_USE_HIP)
            if (engram_corr_.valid()) {
                engram_corr_.record_tokens(pos_, ids, rows);
                if (last_only) {
                    // The final prompt ID is known before the transformer runs.
                    // Keep file I/O off the CUDA submission thread and join on errors too.
                    prompt_engram = std::async(std::launch::async, [this, end = pos_ + rows - 1] {
                        engram_corr_.gather_features(end, 1);
                    });
                } else if (!kv_only && last_ == g.n_layers) {
                    engram_corr_.upload_features(pos_, rows, nullptr);
                }
            }
#endif
            const int64_t N = g.n_embd, V = g.n_vocab;
            use_seen_ = -1;
            prefetch_cursor_ = 0;
            // Do not leave speculative copies of unused final-layer tensors in the slots.
            prefetch_skip_ = kv_only ? &layers_.back().wq : nullptr;
            prefetch_end_ = kv_only ? size_t(layers_.back().wv.order + 1) : stream_order_.size();
            if (graph_input_) prefetch_end_ = 0;  // no staged tensors in this mode
            prefetch_next();
            if (first_ && !peer_input_) {
                if (logits.size() != (size_t) (rows * N)) throw std::runtime_error("invalid layer handoff");
                cuda_check(cudaMemcpy(x_, logits.data(), rows * N * sizeof(float), cudaMemcpyHostToDevice), "receive hidden state");
            }
#if defined(__CUDACC__) && !defined(__HIPCC__) && !defined(STRATA_USE_HIP) && __CUDACC_VER_MAJOR__ >= 12
            else if (packed_ids_) {
                if (rows <= int(kDefaultPrefillRows))
                    submit_input<int(kDefaultPrefillRows)>(cursor_, int(pos_), tok_dev_, rows, ids);
                else
                    submit_input<int(kMaxPrefillRows)>(cursor_, int(pos_), tok_dev_, rows, ids);
            }
#endif
            else if (!first_) {   // the embedding: a quantized table through iq_embed_rows, else its row copied
                const GpuMat& E = use(emb_);
                if (emb_.type >= 0 && E.raw != nullptr) {
                    cuda_check(cudaMemcpy(tok_dev_, ids, rows * sizeof(*ids), cudaMemcpyHostToDevice), "the token ids");
                    kernels::iq_embed_rows(E.type, E.raw, emb_row_bytes_, tok_dev_, rows, N, x_, nullptr);
                } else {
                    for (int j = 0; j < rows; ++j)
                        cuda_check(cudaMemcpyAsync(x_ + j * N, E.f32 + ids[j] * N, (size_t) N * sizeof(float),
                                                   cudaMemcpyDeviceToDevice), "the embedding row");
                }
                launch_rms_norm(x_, nullptr, N, rows);
                done(emb_);
                prefetch_next();
            }
            // The batch containing position 2051 takes the scalar path,
            // which initializes the cone and handles the open prefix page.
            // Grow all backing arrays before touching a capture stream.
            const bool sparse = parallel_index_ && pos_ > 2051;
            if (sparse) {
                for (auto& entry : index_) reserve_index(entry.second, pos_ + rows - 1);
                reserve_masks(size_t((pos_ + rows) / 4 + 1));
            }
            // Keep file I/O, changing IDs, the two-GPU handoff and host
            // readback outside capture. Each slot has one invariant shape.
            bool submitted = false;
            const int phase = sparse ? 2 : use_parallel_attention(rows) ? 1 : 0;
            int slot = last_only ? -1 : MuseGraphs::slot(phase, rows, kv_only, best != nullptr);
            if (cursor_ && slot < 0 && prompt_tail_ && rows > 1 && pos_ + rows <= 2048 &&
                (last_only || !best))
                slot = graphs_.recurring_tail(phase, rows, kv_only, best != nullptr, last_only);
            if (cursor_ && slot >= 0 && (index_.empty() || pos_ + rows <= 2051 || sparse)) {
#if defined(__CUDACC__) && !defined(__HIPCC__) && !defined(STRATA_USE_HIP)
                // A captured graph replays the head without re-entering enqueue_layers.
                if (prompt_engram.valid()) {
                    prompt_engram.get();
                    engram_corr_.upload_gathered(1, nullptr);
                }
#endif
                if (!packed_ids_) muse_graph_position<<<1, 1>>>(cursor_, (int) pos_);
                submitted = graphs_.submit(dev_, slot, [&](cudaStream_t stream) {
                    enqueue_layers(rows, kv_only, best != nullptr, stream, cursor_, last_only);
                });
            }
            if (!submitted) enqueue_layers(rows, kv_only, best != nullptr, nullptr, nullptr, last_only, &prompt_engram);
            if (kv_only) {
                cuda_check(cudaGetLastError(), "prefill cache update");
                if (!relay_prefill_) cuda_check(cudaDeviceSynchronize(), "prefill completion");
                logits.clear();
                pos_ += rows;
                step_no_ += rows;
                return true;
            }
            if (last_ < g.n_layers) {
                cuda_check(cudaGetLastError(), "first GPU kernels");
#ifdef STRATA_MUSE_WIN_RELAY
                if (relay_) {
                    cuda_check(relay_->relay_async(peer_out_, x_, rows * N * sizeof(float), nullptr, nullptr),
                               "Muse pseudo-P2P relay");
                } else
#endif
                if (peer_out_) {
                    cuda_check(cudaMemcpyPeer(peer_out_, peer_device_, x_, dev_, rows * N * sizeof(float)), "peer hidden state");
                } else {
                    logits.resize((size_t) (rows * N));
                    cuda_check(cudaMemcpy(logits.data(), x_, rows * N * sizeof(float), cudaMemcpyDeviceToHost), "send hidden state");
                }
                pos_ += rows;
                step_no_ += rows;
                return true;
            }
            if (queued) {
                cuda_check(cudaGetLastError(), "pipelined greedy selection");
                cuda_check(cudaMemcpyAsync(queued, x_, outputs*sizeof(*queued), cudaMemcpyDeviceToDevice),
                           "retain Muse predictions");
            } else if (best) {
                cuda_check(cudaGetLastError(), "greedy selection");
                cuda_check(cudaMemcpy(ids, x_, outputs*sizeof(*ids), cudaMemcpyDeviceToHost), "greedy token");
                for (int j=0; j<outputs; ++j) {
                    if (ids[j] < 0 || ids[j] >= V) throw std::runtime_error("invalid GPU token");
                    best[j] = ids[j];
                }
            } else {
                cuda_check(cudaGetLastError(), "a kernel launch");
                logits.resize((size_t) V);
                cuda_check(cudaMemcpy(logits.data(), logits_, (size_t) V * sizeof(float), cudaMemcpyDeviceToHost), "the logits");
            }
            pos_ += rows;
            step_no_ += rows;
            return true;
        } catch (const std::exception& e) {
            err = e.what();
            return false;
        }
    }

private:
    void enqueue_layers(int rows, bool kv_only, bool greedy, cudaStream_t stream, const int* cursor,
                        bool last_only, [[maybe_unused]] std::future<void>* prompt_engram = nullptr) {
        const auto& g = cfg_.g;
        const int64_t N = g.n_embd, V = g.n_vocab, H = g.n_head, KVH = g.n_head_kv, D = g.head_dim;
        const int64_t QW = H * D, KVW = KVH * D, FF = g.n_ff, NE = g.n_expert, K = g.n_expert_used;
#if !defined(__HIPCC__) && !defined(STRATA_USE_HIP)
        if (packed_ids_) {
            // Capture only reads of the permanent device ID buffer. In
            // eager fallback the same work runs on the normal stream.
            const auto& E = emb_.resident;
            kernels::iq_embed_rows(E.type, E.raw, emb_row_bytes_, tok_dev_, rows, N, x_, stream);
            launch_rms_norm(x_, nullptr, N, rows, 0.0f, stream);
        }
        if (phase_) k_rope_table<<<rows,128,0,stream>>>(phase_,int(D),int(pos_),float(cfg_.rope_base),cursor);
#endif
        // a gemv whose weight may be streamed: prefetch the next one while this runs
        auto gemv_t = [&](TieredMat& W, const float* x, float* y, int64_t* shared_cols = nullptr) {
            const GpuMat& M = use(W);
            gemv_rows(M, x, y, 0, M.rows, shared_cols, rows, stream);
            done(W);
            prefetch_next();
        };
        static const bool prof_env = [] {
            const char* v = std::getenv("STRATA_MUSE_PROFILE");
            return v && !std::strcmp(v, "1");
        }();
        const bool prof = prof_env && !cursor && rows >= 64;
        cudaEvent_t pe[12]{};
        if (prof) {
            for (int k = 0; k < 12; ++k) cudaEventCreate(&pe[k]);
        }
        auto mark = [&](int idx) {
            if (prof) cudaEventRecord(pe[idx], stream);
        };
        static const bool dump_active = [] {
            const char* d = std::getenv("STRATA_MUSE_GLIMMER_DUMP");
            return d != nullptr && *d != '\0';
        }();
        bool pre_normed = false;
        for (int64_t l = first_; l < last_; ++l) {
            const bool p0 = prof && l == first_;
            if (p0) mark(0);
            Layer& L = layers_[(size_t) l];
            if (!pre_normed)
                k_rms_norm<<<rows, kThreads, kThreads * sizeof(float), stream>>>(x_, L.an, h_, (int) N, cfg_.rms_eps);
            pre_normed = false;
            const auto it = index_.find(l);
            const bool final_kv = kv_only && l + 1 == g.n_layers;
            const bool indexed = it != index_.end();
            const bool sparse = indexed && parallel_index_ && pos_ > 2051;
            const bool per_row = indexed && !sparse && (pos_ + rows) / 4 > 512;
            const uint8_t* masks = nullptr;
#if defined(__CUDACC__) && !defined(__HIPCC__) && !defined(STRATA_USE_HIP)
            if (sparse && !final_kv) {
                auto& ix = it->second;
                k_gemv<<<dim3(640, rows), kThreads, kThreads * sizeof(float), stream>>>(
                    ix.projection, h_, projected_, 6656);
                active_select_rows(projected_,static_cast<float*>(ix.keys.get()),ix.norms,int(pos_),rows,
                                   cfg_.rms_eps,cursor,static_cast<uint64_t*>(ranks_.get()),
                                   static_cast<uint8_t*>(page_mask_.get()),mask_capacity_,ix.cone,
                                   static_cast<float*>(ix.scores.get()),stream,page_ids_,
                                   greedy && !last_only && rows>1 ? ix.partial : nullptr);
                masks = static_cast<const uint8_t*>(page_mask_.get());
            } else
#endif
            if (indexed && !per_row && batch_ > 1) {
                // Before pruning, or if this is a key-only final layer,
                // project only keys. A future query bounds all new pages.
                auto& ix = it->second;
                k_gemv<<<dim3(128, rows), kThreads, kThreads * sizeof(float), stream>>>(
                    ix.projection + 512 * 6656, h_, projected_, 6656);
                muse_index_append_keys<<<(rows + 6) / 4, 128, 0, stream>>>(
                    projected_, static_cast<float*>(ix.keys.get()), ix.norms, (int) pos_, rows, cfg_.rms_eps, cursor,
                    greedy && !last_only && rows>1 ? ix.partial : nullptr);
            } else if (indexed && (!per_row || (kv_only && l + 1 == g.n_layers))) {
                for (int j = 0; j < rows; ++j) select_pages(it->second, h_ + j * N, pos_ + j);
            }
            if (p0) mark(1);
            // All four projections consume the same normalized hidden state.
            // Keep the activation local to this group so stale Q8 data cannot cross a layer.
            int64_t attn_cols = 0;
            float* cache = kv_[(size_t) l];
            float* dst = cursor ? cache : cache + 2 * pos_ * KVW;
            float* key_row = rows == 1 && !cursor ? dst : key_batch_;
            float* value_row = rows == 1 && !cursor ? dst + KVW : value_batch_;
#if defined(__CUDACC__) && !defined(__HIPCC__) && !defined(STRATA_USE_HIP)
            const bool paired_attn_q4 = !final_kv && fused_ops_ && q4_tc32_ && !audit_q4_ &&
                directly_addressable(L.wq.tier) && directly_addressable(L.wg.tier) &&
                directly_addressable(L.wk.tier) && directly_addressable(L.wv.tier) &&
                L.wq.type == 12 && L.wg.type == 12 && L.wk.type == 12 && L.wv.type == 12 &&
                (N % 256 == 0) && (QW % 64 == 0) && (KVW % 64 == 0);
            if (paired_attn_q4 && rows == 1) {
                packed_current_ = false;
                kernels::quantize_q8_1_rows(h_, 1, N, xq_, stream);
                const auto* xq_u = reinterpret_cast<const unsigned*>(xq_);
                const bool pdl_now = pdl_ && sm_ >= 90;
                const dim3 blk(32u, 4u);
                muse_launch(k_q4k_q8_1_moe_indexed_gemv, dim3(unsigned((QW + 3) / 4), 1u, 2u), blk, 0, stream, pdl_now,
                            static_cast<const uint8_t*>(L.wq.resident.raw), xq_u, q_, int(N / 256), int(QW),
                            static_cast<const uint8_t*>(L.wg.resident.raw), z_,
                            static_cast<const int*>(nullptr), 0, size_t(0), static_cast<const float*>(nullptr), false);
                muse_launch(k_q4k_q8_1_moe_indexed_gemv, dim3(unsigned((KVW + 3) / 4), 1u, 2u), blk, 0, stream, pdl_now,
                            static_cast<const uint8_t*>(L.wk.resident.raw), xq_u, key_row, int(N / 256), int(KVW),
                            static_cast<const uint8_t*>(L.wv.resident.raw), value_row,
                            static_cast<const int*>(nullptr), 0, size_t(0), static_cast<const float*>(nullptr), false);
            } else if (paired_attn_q4 && rows >= 8 && (rows % 8 == 0) && (sm_ == 86 || sm_ == 120)) {
                packed_current_ = false;
                kernels::quantize_q8_1_rows(h_, rows, N, xq_, stream);
                const int tc_tiles = rows / 8;
                const bool ok_qg = q4_tc32::launch(L.wq.resident.raw, xq_, q_, int(N), int(QW), sm_, stream,
                                                   L.wg.resident.raw, z_, tc_tiles, pdl_);
                const bool ok_kv = ok_qg && q4_tc32::launch(L.wk.resident.raw, xq_, key_row, int(N), int(KVW), sm_, stream,
                                                            L.wv.resident.raw, value_row, tc_tiles, pdl_);
                if (!ok_kv) {
                    gemv_t(L.wq, h_, q_, &attn_cols);
                    gemv_t(L.wk, h_, key_row, &attn_cols);
                    gemv_t(L.wv, h_, value_row, &attn_cols);
                    gemv_t(L.wg, h_, z_, &attn_cols);
                }
            } else
#endif
            {
                if (!final_kv) gemv_t(L.wq, h_, q_, &attn_cols);
                gemv_t(L.wk, h_, key_row, &attn_cols);
                gemv_t(L.wv, h_, value_row, &attn_cols);
                if (!final_kv) gemv_t(L.wg, h_, z_, &attn_cols);
            }
            if (p0) mark(2);
            // Full-attention layers have no RoPE. The last prefill layer
            // still normalizes keys even when it can skip the query.
#if !defined(__HIPCC__) && !defined(STRATA_USE_HIP)
            if (phase_) {
                norm_qk(q_,key_row,L.qn,L.kn,final_kv?0:int(H),int(KVH),int(D),rows,
                        cfg_.rms_eps,full_attention_layer(g,l)?nullptr:phase_,stream);
            } else
#endif
            {
                if (!final_kv) launch_rms_norm(q_, L.qn, D, rows * H, 0.0f, stream);
                launch_rms_norm(key_row, L.kn, D, rows * KVH, 0.0f, stream);
                if (!full_attention_layer(g, l)) {
                    if (!final_kv) k_rope<<<dim3(H, rows), 64, 0, stream>>>(q_, (int) D, (int) pos_, (float) cfg_.rope_base, cursor);
                    k_rope<<<dim3(KVH, rows), 64, 0, stream>>>(key_row, (int) D, (int) pos_, (float) cfg_.rope_base, cursor);
                }
            }
            if (rows > 1 || cursor)
                k_cache_rows<<<dim3(blocks_of(KVW), rows), kThreads, 0, stream>>>(dst, key_row, value_row, (int) KVW, cursor);
            if (final_kv) return;
            if (p0) mark(3);
            const int window = full_attention_layer(g, l) ? 0 : (int) cfg_.sliding_window;
#if defined(__CUDACC__) && !defined(__HIPCC__) && !defined(STRATA_USE_HIP)
            // The graph owns one fixed KV capacity. Growing it clears
            // the graph, so this bound holds for every replay. Long full
            // attention without a page list retains the scalar kernel.
            const int64_t limit = sparse ? muse_attn_stride : window > 0 ?
                                  std::min<int64_t>(window,cap_) : cap_;
            if (!per_row && use_parallel_attention(rows) && limit <= muse_attn_stride) {
                const MuseAttentionSpan span{sparse ? page_ids_ : nullptr, cursor, int(pos_), window, int(KVH)};
                muse_attention_parallel(q_,cache,z_,o_,attn_scores_,int(H),rows,int(limit),span,stream,gqa_attn_);
            } else
#endif
            if (per_row) {
                for (int j = 0; j < rows; ++j) {
                    const auto* mask = select_pages(it->second, h_ + j * N, pos_ + j);
#if defined(__CUDACC__) && !defined(__HIPCC__) && !defined(STRATA_USE_HIP)
                    if (gqa_attn_ && H == 32 && KVH == 2 && D == 128) {
                        muse_launch(muse_flash_decode_gqa16, dim3(8, 2), dim3(256), 0, stream, pdl_,
                                    q_ + j * QW, cache, o_ + j * QW, mask, z_ + j * QW,
                                    (int) pos_ + j, 0, (int) KVW, window, (const int*) nullptr);
                    } else
#endif
                    k_attention<<<H, kWarp, 0, stream>>>(q_ + j * QW, cache, o_ + j * QW, (int) H, (int) KVH, (int) D,
                                             (int) pos_ + j, 0, (int) KVW, mask, z_ + j * QW, window);
                }
            } else {
#if defined(__CUDACC__) && !defined(__HIPCC__) && !defined(STRATA_USE_HIP)
                if (gqa_attn_ && rows == 1 && H == 32 && KVH == 2 && D == 128) {
                    muse_launch(muse_flash_decode_gqa16, dim3(8, 2), dim3(256), 0, stream, pdl_,
                                q_, cache, o_, masks, z_, (int) pos_, 0, (int) KVW, window, cursor);
                } else
#endif
                k_attention<<<dim3(H, rows), kWarp, 0, stream>>>(q_, cache, o_, (int) H, (int) KVH, (int) D,
                                                     (int) pos_, 0, (int) KVW, masks, z_, window, cursor, mask_capacity_);
            }
            if (p0) mark(4);
            gemv_t(L.wo, o_, aout_);
            if (p0) mark(5);
#if defined(__CUDACC__) && !defined(__HIPCC__) && !defined(STRATA_USE_HIP)
            if (fused_ops_) {
                muse_launch(k_post_norm_add_rms_norm, dim3(unsigned(rows)), dim3(kThreads),
                            size_t(kThreads) * sizeof(float), stream, pdl_,
                            aout_, L.pa, x_, L.fn, h_, (int) N, 1e-8f, cfg_.rms_eps);
            } else
#endif
            {
                k_rms_norm<<<rows, kThreads, kThreads * sizeof(float), stream>>>(aout_, L.pa, x_, (int) N, 1e-8f, true);
                k_rms_norm<<<rows, kThreads, kThreads * sizeof(float), stream>>>(x_, L.fn, h_, (int) N, cfg_.rms_eps);
            }
            if (p0) mark(6);
            if (L.julietta) {
                jt_forward(h_, jt_weights_, jt_route_, L.gate_exps.resident.raw, L.up_exps.resident.raw,
                           jt_weights_ + 4 * N, moe_fg_, fd_, true);
                cuda_check(cudaGetLastError(), "Julietta top-3 dispatch");
            } else if (L.paired) {
                const int width = int(L.down_exps.cols);
                gemv_t(L.gate_exps, h_, compact_fg_);
                if (p0) mark(7);
#if defined(__CUDACC__) && !defined(__HIPCC__) && !defined(STRATA_USE_HIP)
                if (fused_ops_ && !audit_q4_ && L.down_exps.type >= 0 && width % 32 == 0) {
                    const long long total = (long long) rows * width;
                    k_paired_swiglu_q8_1<<<(unsigned)((total + kThreads - 1) / kThreads), kThreads, 0, stream>>>(
                        compact_fg_, reinterpret_cast<MuseBlockQ8_1*>(xq_), width, rows);
                    packed_current_ = false;
                    if (p0) mark(8);
                    int64_t prequant = width;
                    gemv_t(L.down_exps, fg_, fd_, &prequant);
                } else
#endif
                if (rows == 1) {
                    k_swiglu<<<blocks_of(width), kThreads, 0, stream>>>(compact_fg_, compact_fg_ + width, width);
                    if (p0) mark(8);
                    gemv_t(L.down_exps, compact_fg_, fd_);
                } else {
                    k_paired_swiglu<<<dim3(blocks_of(width), rows), kThreads, 0, stream>>>(compact_fg_, fg_, width);
                    if (p0) mark(8);
                    gemv_t(L.down_exps, fg_, fd_);
                }
                if (p0) mark(9);
            } else if (L.compact) {
                gemv_t(L.gate_exps, h_, moe_fg_);
                gemv_t(L.up_exps, h_, moe_up_);
                const int width = int(L.down_exps.cols);
                k_compact_swiglu<<<blocks_of(width), kThreads, 0, stream>>>(moe_fg_, moe_up_, compact_fg_, width);
                gemv_t(L.down_exps, compact_fg_, fd_);
#if defined(__CUDACC__) && !defined(__HIPCC__) && !defined(STRATA_USE_HIP)
            } else if (q8_prompt_ && L.moe && rows > 1) {
                // Gate/up rows are [token][expert][FF]. fg_ is already
                // B*19968 for fused MoE and the single-row scratch stays
                // unchanged. Quantize h once and stage each matrix once.
                if (L.julietta_q8)
                    q8_prompt::rank_rows<<<rows, 256, 0, stream>>>(h_, jt_weights_, jt_batch_orders_, jt_mix_);
                int64_t shared_width = 0;
                gemv_t(L.gate_exps, h_, moe_fg_, &shared_width);
                gemv_t(L.up_exps, h_, fg_, &shared_width);
                const int count = int(rows * 4 * FF);
                k_swiglu<<<blocks_of(count), kThreads, 0, stream>>>(moe_fg_, fg_, count);
                kernels::quantize_q8_1_rows(moe_fg_, rows * 4, FF, xq_, stream);
                const auto& dn = use(L.down_exps);
                const auto mode = sm_ == 86 ? q8_exact::Mode::direct : q8_exact::Mode::wide;
                if (L.julietta_q8 || !q8_workspace_ ||
                    !q8_exact::down4(dn.raw,xq_,fd_,int(FF),int(N),sm_,stream,rows,q8_workspace_,
                                     q8_exact::down4_floats(batch_,int(N)),mode)) {
                    q8_prompt::down_rows<<<dim3(unsigned(N),rows), dim3(32,4), 0, stream>>>(
                        static_cast<const uint16_t*>(dn.raw), reinterpret_cast<const uint32_t*>(xq_),
                        L.julietta_q8 ? jt_batch_orders_ : nullptr, fd_, int(FF / 32), int(N));
                }
                cuda_check(cudaGetLastError(), "Muse Q8_0 prompt down");
                done(L.down_exps);
                prefetch_next();
#endif
            } else if (L.moe && top_k_ > 0 && (!L.fixed_route.experts.empty() || L.jt_router_52 != nullptr)) {
                // Sparse MoE Top-K execution (baked native Top-K GGUF or opt-in STRATA_MUSE_TOP_K):
                // Uses GPU router (baked ffn_gate_inp.weight or MGSR0001) when loaded,
                // otherwise falls back to static fixed_route[0..top_k_-1].
                const GpuMat& G = use(L.gate_exps);
                const GpuMat& U = use(L.up_exps);
                const GpuMat& Dn = use(L.down_exps);
                const long long total_ff = (long long) rows * FF;
                const long long total_n = (long long) rows * N;
                bool handled_zero_sync = false;
#if defined(__CUDACC__) && !defined(__HIPCC__) && !defined(STRATA_USE_HIP)
                const bool q4k_aligned = !audit_q4_ && G.type == 12 && U.type == 12 && Dn.type == 12 &&
                    G.raw && U.raw && Dn.raw && (N % 256 == 0) && (FF % 256 == 0) &&
                    (((uintptr_t) G.raw & 15) == 0) && (((uintptr_t) U.raw & 15) == 0) &&
                    (((uintptr_t) Dn.raw & 15) == 0);
                if (L.jt_router_52 && jt_route_idx_dev_ && jt_route_w_dev_ && q4k_aligned) {
                    const size_t gu_exp_bytes = size_t(FF) * kernels::iq_row_bytes(12, int(N));
                    const size_t dn_exp_bytes = size_t(N) * kernels::iq_row_bytes(12, int(FF));
                    const bool pdl_now = pdl_ && sm_ >= 90;
                    if (rows == 1 && moe_fg_ && moe_up_) {
                        // Zero-sync Decode fast path:
                        // GPU router -> 1x Q8_1 quant(h) -> 1x fused Top-K Gate+Up+SwiGLU+Q8_1 (zero VRAM intermediates) -> 1x fused Top-K Down+weighted sum.
                        k_jt_route_52<<<1, 128, 0, stream>>>(
                            h_, L.jt_router_52, 1, int(N), top_k_, jt_route_idx_dev_, jt_route_w_dev_, jt_router_apply_mix_);
                        packed_current_ = false;
                        void* xq_in = xq_h_ ? xq_h_ : xq_;
                        kernels::quantize_q8_1_rows(h_, 1, N, xq_in, stream);
                        const auto* xq_in_u = reinterpret_cast<const unsigned*>(xq_in);
                        const auto* xq_u = reinterpret_cast<const unsigned*>(xq_);
                        const dim3 dn_grid(unsigned((N + 3) / 4), 1u, 1u);
                        const dim3 blk(32u, 4u);
                        if (xq_h_ && (FF % 32 == 0)) {
                            const dim3 gu_q8_grid(unsigned(FF / 32), 1u, unsigned(top_k_));
                            muse_launch(k_q4k_q8_1_moe_gu_swiglu_q8_fused, gu_q8_grid, blk, 0, stream, pdl_now,
                                        static_cast<const uint8_t*>(G.raw), static_cast<const uint8_t*>(U.raw),
                                        xq_in_u, reinterpret_cast<MuseBlockQ8_1*>(xq_), int(N / 256), int(FF),
                                        jt_route_idx_dev_, gu_exp_bytes);
                        } else {
                            const dim3 gu_grid(unsigned((FF + 3) / 4), 1u, unsigned(2 * top_k_));
                            muse_launch(k_q4k_q8_1_moe_gu_fused, gu_grid, blk, 0, stream, pdl_now,
                                        static_cast<const uint8_t*>(G.raw), static_cast<const uint8_t*>(U.raw),
                                        xq_in_u, moe_fg_, moe_up_, int(N / 256), int(FF),
                                        jt_route_idx_dev_, gu_exp_bytes);
                            const long long total_k_ff = (long long) top_k_ * FF;
                            k_swiglu_q8_1<<<(unsigned)((total_k_ff + kThreads - 1) / kThreads), kThreads, 0, stream>>>(
                                moe_fg_, moe_up_, reinterpret_cast<MuseBlockQ8_1*>(xq_), total_k_ff);
                        }
                        muse_launch(k_q4k_q8_1_moe_down_fused, dn_grid, blk, 0, stream, pdl_now,
                                    static_cast<const uint8_t*>(Dn.raw), xq_u, fd_,
                                    int(FF / 256), int(N), top_k_,
                                    jt_route_idx_dev_, jt_route_w_dev_, dn_exp_bytes);
                        handled_zero_sync = true;
                    } else if (q4_tc32_ && rows >= 8 && (rows % 8 == 0) && (sm_ == 86 || sm_ == 120)) {
                        // Zero-sync Prefill / Verify fast path:
                        // GPU router -> 1x Q8_1 quant of h (into xq_h_) -> paired Gate+Up q4_tc32 -> SwiGLU+Q8_1 -> fused-epilogue Down q4_tc32.
                        k_jt_route_52<<<1, 128, 0, stream>>>(
                            h_, L.jt_router_52, rows, int(N), top_k_, jt_route_idx_dev_, jt_route_w_dev_, jt_router_apply_mix_);
                        const int tc_tiles = rows / 8;
                        void* xq_in = xq_h_ ? xq_h_ : xq_;
                        packed_current_ = false;
                        kernels::quantize_q8_1_rows(h_, rows, N, xq_in, stream);
                        bool ok_tc = true;
                        for (int i = 0; i < top_k_; ++i) {
                            if (i > 0 && !xq_h_) kernels::quantize_q8_1_rows(h_, rows, N, xq_, stream);
                            if (!q4_tc32::launch(G.raw, xq_in, fg_, int(N), int(FF), sm_, stream,
                                                 U.raw, fu_, tc_tiles, pdl_,
                                                 jt_route_idx_dev_, i, gu_exp_bytes)) {
                                ok_tc = false;
                                break;
                            }
                            k_swiglu_q8_1<<<(unsigned)((total_ff + kThreads - 1) / kThreads), kThreads, 0, stream>>>(
                                fg_, fu_, reinterpret_cast<MuseBlockQ8_1*>(xq_), total_ff);
                            if (!q4_tc32::launch(Dn.raw, xq_, fd_, int(FF), int(N), sm_, stream,
                                                 nullptr, nullptr, tc_tiles, pdl_,
                                                 jt_route_idx_dev_, i, dn_exp_bytes,
                                                 jt_route_w_dev_, i > 0)) {
                                ok_tc = false;
                                break;
                            }
                        }
                        if (ok_tc) {
                            if (!logged_tc32_) {
                                cuda_check(cudaGetLastError(), "Muse Top-K zero-sync Q4_K TC32 launch");
                                std::fprintf(stderr, "CUDA %d Muse Top-K zero-sync Q4_K TC32 active, %d rows (pdl=%d)\n",
                                             dev_, rows, int(pdl_));
                                logged_tc32_ = true;
                            }
                            handled_zero_sync = true;
                        }
                    }
                }
#endif
                if (!handled_zero_sync) {
                    int sel_idx[4] = {0, 1, 2, 3};
                    float sel_w[4] = {1.0f / float(top_k_), 1.0f / float(top_k_),
                                      1.0f / float(top_k_), 1.0f / float(top_k_)};
#if defined(__CUDACC__) && !defined(__HIPCC__) && !defined(STRATA_USE_HIP)
                    if (L.jt_router_52 && jt_route_idx_dev_ && jt_route_w_dev_) {
                        k_jt_route_52<<<1, 128, 0, stream>>>(
                            h_, L.jt_router_52, rows, int(N), top_k_, jt_route_idx_dev_, jt_route_w_dev_, jt_router_apply_mix_);
                        cuda_check(cudaStreamSynchronize(stream), "Julietta 52L sparse router sync");
                        for (int i = 0; i < top_k_; ++i) {
                            sel_idx[i] = jt_route_idx_[i];
                            sel_w[i] = jt_route_w_[i];
                        }
                    } else
#endif
                    {
                        for (int i = 0; i < top_k_; ++i)
                            sel_idx[i] = int(L.fixed_route.experts[size_t(i)]);
                    }
                    if (rows == 1 && moe_fg_ && moe_up_) {
                        int64_t shared_h = 0;
                        for (int i = 0; i < top_k_; ++i) {
                            const int64_t e = sel_idx[i];
                            gemv_rows(G, h_, moe_fg_ + i * FF, e * FF, FF, &shared_h, 1, stream);
                            gemv_rows(U, h_, moe_up_ + i * FF, e * FF, FF, &shared_h, 1, stream);
                        }
                        for (int i = 0; i < top_k_; ++i) {
                            const int64_t e = sel_idx[i];
                            const float w_scale = sel_w[i];
                            float* fgi = moe_fg_ + i * FF;
                            float* fui = moe_up_ + i * FF;
#if defined(__CUDACC__) && !defined(__HIPCC__) && !defined(STRATA_USE_HIP)
                            if (fused_ops_ && !audit_q4_ && Dn.type >= 0 && FF % 32 == 0) {
                                k_swiglu_q8_1<<<(unsigned)((FF + kThreads - 1) / kThreads), kThreads, 0, stream>>>(
                                    fgi, fui, reinterpret_cast<MuseBlockQ8_1*>(xq_), FF);
                                packed_current_ = false;
                                int64_t prequant = FF;
                                gemv_rows(Dn, fgi, (i == 0 ? fd_ : aout_), e * N, N, &prequant, 1, stream);
                            } else
#endif
                            {
                                k_swiglu<<<(unsigned)((FF + kThreads - 1) / kThreads), kThreads, 0, stream>>>(fgi, fui, (int) FF);
                                gemv_rows(Dn, fgi, (i == 0 ? fd_ : aout_), e * N, N, nullptr, 1, stream);
                            }
#if defined(__CUDACC__) && !defined(__HIPCC__) && !defined(STRATA_USE_HIP)
                            if (i == 0) {
                                if (w_scale != 1.0f)
                                    k_moe_scale_acc<<<(unsigned)((N + kThreads - 1) / kThreads), kThreads, 0, stream>>>(
                                        fd_, nullptr, w_scale, N);
                            } else {
                                k_moe_scale_acc<<<(unsigned)((N + kThreads - 1) / kThreads), kThreads, 0, stream>>>(
                                    fd_, aout_, w_scale, N);
                            }
#endif
                        }
                    } else {
                        for (int i = 0; i < top_k_; ++i) {
                            int64_t shared_h = 0;
                            const int64_t e = sel_idx[i];
                            const float w_scale = sel_w[i];
                            gemv_rows(G, h_, fg_, e * FF, FF, &shared_h, rows, stream);
                            gemv_rows(U, h_, fu_, e * FF, FF, &shared_h, rows, stream);
#if defined(__CUDACC__) && !defined(__HIPCC__) && !defined(STRATA_USE_HIP)
                            if (fused_ops_ && !audit_q4_ && Dn.type >= 0 && FF % 32 == 0) {
                                k_swiglu_q8_1<<<(unsigned)((total_ff + kThreads - 1) / kThreads), kThreads, 0, stream>>>(
                                    fg_, fu_, reinterpret_cast<MuseBlockQ8_1*>(xq_), total_ff);
                                packed_current_ = false;
                                int64_t prequant = FF;
                                gemv_rows(Dn, fg_, (i == 0 ? fd_ : aout_), e * N, N, &prequant, rows, stream);
                            } else
#endif
                            {
                                k_swiglu<<<(unsigned)((total_ff + kThreads - 1) / kThreads), kThreads, 0, stream>>>(fg_, fu_, (int) total_ff);
                                gemv_rows(Dn, fg_, (i == 0 ? fd_ : aout_), e * N, N, nullptr, rows, stream);
                            }
#if defined(__CUDACC__) && !defined(__HIPCC__) && !defined(STRATA_USE_HIP)
                            if (i == 0) {
                                if (w_scale != 1.0f)
                                    k_moe_scale_acc<<<(unsigned)((total_n + kThreads - 1) / kThreads), kThreads, 0, stream>>>(
                                        fd_, nullptr, w_scale, total_n);
                            } else {
                                k_moe_scale_acc<<<(unsigned)((total_n + kThreads - 1) / kThreads), kThreads, 0, stream>>>(
                                    fd_, aout_, w_scale, total_n);
                            }
#endif
                        }
                    }
                }
                done(L.gate_exps);
                done(L.up_exps);
                done(L.down_exps);
                prefetch_next();
            } else if (L.moe) {
                Routing dynamic;
                const bool fixed = !L.fixed_route.experts.empty();
                if (fixed) {
                    // Concatenated rows share the same input. Keep the four separate
                    // down projections and their original double-precision reduction.
                    if (L.julietta_q8)
                        jt_q8_rank<<<1, 256, 0, stream>>>(h_, jt_weights_, jt_order_, jt_mix_);
                    int64_t shared_width = 0;
                    gemv_t(L.gate_exps, h_, moe_fg_, &shared_width);
                    gemv_t(L.up_exps, h_, moe_up_, &shared_width);
                    k_swiglu<<<blocks_of(4 * FF), kThreads, 0, stream>>>(moe_fg_, moe_up_, (int) (4 * FF));
                } else {
                    gemv_t(L.router, h_, rl_);
                    std::vector<float> host_rl((size_t) NE);
                    cuda_check(cudaMemcpy(host_rl.data(), rl_, (size_t) NE * sizeof(float), cudaMemcpyDeviceToHost), "the router");
                    dynamic = route_token(host_rl.data(), L.router_bias, NE, K);
                    const GpuMat& G = use(L.gate_exps);
                    const GpuMat& U = use(L.up_exps);
                    for (size_t i = 0; i < dynamic.experts.size(); ++i) {
                        const int64_t e = dynamic.experts[i];
                        gemv_rows(G, h_, fg_, e * FF, FF);
                        gemv_rows(U, h_, fu_, e * FF, FF);
                        k_swiglu<<<blocks_of(FF), kThreads, 0, stream>>>(fg_, fu_, (int) FF);
                        cuda_check(cudaMemcpy(moe_fg_ + i * FF, fg_, (size_t) FF * sizeof(float), cudaMemcpyDeviceToDevice), "the expert output");
                    }
                    done(L.gate_exps);
                    done(L.up_exps);
                }
#if defined(__CUDACC__) && !defined(__HIPCC__)
                if (L.q8_group) {
                    kernels::quantize_q8_1_rows(moe_fg_, 4, FF, xq_, stream);
                    const auto& dn = use(L.down_exps);
                    jt_q8_down<<<unsigned(N), dim3(32, 4), 0, stream>>>(
                        static_cast<const uint16_t*>(dn.raw), reinterpret_cast<const uint32_t*>(xq_),
                        L.julietta_q8 ? jt_order_ : nullptr, fd_, int(FF / 32), int(N));
                    done(L.down_exps);
                } else
#endif
                {
                const Routing& rt = fixed ? L.fixed_route : dynamic;
                cuda_check(cudaMemset(moe_acc_, 0, (size_t) N * sizeof(double)), "the combine");
                const GpuMat& Dn = use(L.down_exps);
                // Diagnostics only, limited to the first two steps of the process.
                const bool probe = step_no_ < 2 && NE == 4 && K == 4 &&
                                   std::getenv("STRATA_MUSE_EXPERT_PROBE") != nullptr;
                std::vector<float> contribution(probe ? (size_t)(4 * N) : 0);
                for (size_t i = 0; i < rt.experts.size(); ++i) {
                    gemv_rows(Dn, moe_fg_ + i * FF, fd_, rt.experts[i] * N, N);
                    if (probe)
                        cuda_check(cudaMemcpy(contribution.data() + i * N, fd_, N * sizeof(float),
                                              cudaMemcpyDeviceToHost), "expert probe");
                    k_moe_combine<<<blocks_of(N), kThreads, 0, stream>>>(moe_acc_, fd_, (float) rt.weights[i], (int) N);
                }
                if (probe) {
                    // Gram matrix recovers the squared error of every omitted subset
                    // without saving hidden states or changing the forward pass.
                    std::fprintf(stderr, "MUSE_GRAM %lld %lld", (long long)step_no_, (long long)l);
                    for (int j = 0; j < 4; ++j) {
                        for (int k = 0; k < 4; ++k) {
                            double dot = 0;
                            for (int64_t d = 0; d < N; ++d)
                                dot += (double)contribution[j*N+d] * contribution[k*N+d];
                            std::fprintf(stderr, " %.12g", dot * rt.weights[j] * rt.weights[k]);
                        }
                    }
                    std::fprintf(stderr, "\n");
                }
                done(L.down_exps);
                k_moe_finalize<<<blocks_of(N), kThreads, 0, stream>>>(moe_acc_, fd_, (int) N);
                }
            } else {
                // The paired Dense projection reads the two original matrices
                // in a single grid. No repacking or duplicate weight allocation.
                const auto& gate = L.fg.resident;
                const auto& up = L.fu.resident;
                int64_t ffn_cols = 0;
                bool paired = false;
                if (rows >= 8 && rows % 8 == 0 && allow_imma_ && gate.type == 12 && up.type == 12 &&
                    gate.raw && up.raw && gate.rows == up.rows && gate.cols == up.cols && FF * N >= (1 << 20)) {
                    kernels::quantize_q8_1_rows(h_, rows, N, xq_, stream);
                    ffn_cols = N;
                    packed_current_ = false;
                    if (q4_tc32_)
                        paired = q4_tc32::launch(gate.raw, xq_, fg_, int(N), int(FF), sm_, stream,
                                                 up.raw, fu_, rows / 8, pdl_);
                    if (!paired && q4_pack86_ && rows % 16 == 0 && pack_space())
                        paired = q4_pack86_(gate.raw,xq_,fg_,int(N),int(FF),sm_,stream,up.raw,fu_,
                                             rows/8,attn_scores_,pack_space(),false);
                    if (!paired)
                        paired = (rows == 32 ? q4_85_ : &q4_batch::tensor8)(
                            gate.raw, xq_, fg_, (int) N, (int) FF, sm_, stream, up.raw, fu_, rows / 8);
                    if (paired && !logged_pair_) {
                        cuda_check(cudaGetLastError(), "paired Dense Q4_K launch");
                        std::fprintf(stderr, "CUDA %d Muse Dense Q4_K IMMA 16x8x16 paired gate/up\n", dev_);
                        logged_pair_ = true;
                    }
                }
                if (!paired) {
                    gemv_t(L.fg, h_, fg_, &ffn_cols);
                    gemv_t(L.fu, h_, fu_, &ffn_cols);
                }
#if defined(__CUDACC__) && !defined(__HIPCC__) && !defined(STRATA_USE_HIP)
                if (fused_ops_ && !audit_q4_ && L.fd.type >= 0 && FF % 32 == 0) {
                    const long long total = (long long) rows * FF;
                    k_swiglu_q8_1<<<(unsigned)((total + kThreads - 1) / kThreads), kThreads, 0, stream>>>(
                        fg_, fu_, reinterpret_cast<MuseBlockQ8_1*>(xq_), total);
                    packed_current_ = false;
                    int64_t prequant = FF;
                    gemv_t(L.fd, fg_, fd_, &prequant);
                } else
#endif
                {
                    k_swiglu<<<blocks_of(rows * FF), kThreads, 0, stream>>>(fg_, fu_, (int) (rows * FF));
                    gemv_t(L.fd, fg_, fd_);
                }
            }
#if defined(__CUDACC__) && !defined(__HIPCC__) && !defined(STRATA_USE_HIP)
            if (fused_ops_ && !dump_active && l + 1 < last_) {
                muse_launch(k_post_norm_add_rms_norm, dim3(unsigned(rows)), dim3(kThreads),
                            size_t(kThreads) * sizeof(float), stream, pdl_,
                            fd_, L.pf, x_, layers_[(size_t) (l + 1)].an, h_, (int) N, 1e-8f, cfg_.rms_eps);
                pre_normed = true;
            } else
#endif
            {
                k_rms_norm<<<rows, kThreads, kThreads * sizeof(float), stream>>>(fd_, L.pf, x_, (int) N, 1e-8f, true);
            }
            if (p0) mark(10);
            dump_hidden(l, N);
        }
        if (prof) {
            mark(11);
            cudaEventSynchronize(pe[11]);
            auto dt = [&](int a, int b) { float m = 0; cudaEventElapsedTime(&m, pe[a], pe[b]); return m; };
            std::fprintf(stderr,
                "PROF GPU %d rows=%d pos=%lld | norm+qsa=%.2f qkvg=%.2f qk+rope=%.2f attn=%.2f wo=%.2f pnorm=%.2f gateup=%.2f swiglu=%.2f down=%.2f fnorm=%.2f | L0=%.2fms ALL=%lldL=%.2fms\n",
                dev_, rows, (long long) pos_,
                dt(0, 1), dt(1, 2), dt(2, 3), dt(3, 4), dt(4, 5), dt(5, 6), dt(6, 7), dt(7, 8), dt(8, 9), dt(9, 10),
                dt(0, 10), (long long) (last_ - first_), dt(0, 11));
            for (int k = 0; k < 12; ++k) cudaEventDestroy(pe[k]);
        }
        if (last_ != g.n_layers) return;
        // Verification needs all rows. A completed prompt needs exactly
        // one distribution even if its last transformer pass was wide.
        float* head = x_;
        if (last_only) {
            head += (rows - 1) * N;
            rows = 1;  // gemv_t captures this local by reference
        }
        launch_rms_norm(head, out_norm_, N, rows, 0.0f, stream);
#if defined(__CUDACC__) && !defined(__HIPCC__) && !defined(STRATA_USE_HIP)
        if (logit_corr_.valid()) {
            logit_corr_.apply(head, rows, stream);
        }
        if (engram_corr_.valid()) {
            if (prompt_engram && prompt_engram->valid()) {
                prompt_engram->get();
                engram_corr_.upload_gathered(1, stream);
            }
            engram_corr_.apply(head, rows, stream);
        }
        if (dflash2_.valid() && dflash2_h_last_) {
            cuda_check(cudaMemcpyAsync(dflash2_h_last_, head + size_t(rows - 1) * size_t(N),
                                       size_t(N) * sizeof(float), cudaMemcpyDeviceToDevice, stream),
                       "DFlash2 capture h_last");
        }
#endif
        gemv_t(out_, head, logits_);
        float eff_logit_scale = cfg_.logit_scale;
#if defined(__CUDACC__) && !defined(__HIPCC__) && !defined(STRATA_USE_HIP)
        if (logit_corr_.valid()) eff_logit_scale *= logit_corr_.temp_scale;
        if (engram_corr_.valid()) eff_logit_scale *= engram_corr_.temp_scale;
#endif
        k_head_finalize<<<blocks_of(rows*V), kThreads, 0, stream>>>(
            logits_, (int)(rows*V), cfg_.logit_softcap, eff_logit_scale);
        if (greedy) {
            // Each pass leaves its ID in scratch[0]. Advancing the base by
            // one int preserves all prior results on the same CUDA stream.
            for (int j=0; j<rows; ++j)
                ::strata::greedy::launch_top1(logits_+j*V, (int) V, reinterpret_cast<int*>(x_)+j,
                                              strata_greedy_blocks(sm_, (int) V, (int) N), stream);
        }
    }

    struct DeviceIndex {
        const float* projection = nullptr;
        const float* norms = nullptr;
        DevPtr keys, scores;
        float* partial = nullptr;
        MuseCone* cone = nullptr;
        size_t capacity = 0;
    };
    std::map<int64_t, DeviceIndex> index_;
    DevPtr ranks_;
    float* projected_ = nullptr;
    DevPtr page_mask_;
    size_t mask_capacity_ = 0;
    bool parallel_index_ = false;
    float* attn_scores_ = nullptr;
    int* page_ids_ = nullptr;
    bool use_parallel_attention(int rows) const {
        // Two launches only amortize once the prompt is long enough.
        return attn_scores_ && pos_+1 >= (rows==1 ? 64 : 256);
    }

    float* jt_weights_ = nullptr;
    JuliettaRoute* jt_route_ = nullptr;

    int* jt_order_ = nullptr;
    int* jt_batch_orders_ = nullptr;
    bool jt_mix_ = true;
    void load_julietta_q8(const std::string& path) {
        constexpr size_t n = 4 * 6656;
        std::ifstream file(path, std::ios::binary | std::ios::ate);
        char tag[8];
        std::vector<float> coeff(n);
        if (!file || file.tellg() != std::streamoff(8 + n * sizeof(float)) ||
            !file.seekg(0).read(tag, 8) || std::memcmp(tag, "MGJQ8001", 8) ||
            !file.read(reinterpret_cast<char*>(coeff.data()), n * sizeof(float)) ||
            !std::all_of(coeff.begin(), coeff.end(), [](float x) { return std::isfinite(x); }))
            throw std::runtime_error("invalid Julietta Q8_0 routing coefficients");
        jt_order_ = static_cast<int*>(alloc_bytes(4 * sizeof(int)));
        jt_weights_ = alloc(n);
        cuda_check(cudaMemcpy(jt_weights_, coeff.data(), n * sizeof(float), cudaMemcpyHostToDevice),
                   "Julietta Q8_0 router upload");
        const char* mix = std::getenv("STRATA_MUSE_ROUTER_MIX");
        jt_mix_ = !mix || *mix != '0';
        std::fprintf(stderr, "CUDA %d Julietta Q8_0 layer 0, GPU ranked 4/4, canonical sum, mix %d\n",
                     dev_, int(jt_mix_));
    }

    void load_julietta(const std::string& path) {
        constexpr size_t bytes = julietta_bytes;
        std::ifstream stream(path, std::ios::binary | std::ios::ate);
        char tag[8];
        if (!stream || stream.tellg() != bytes + 8 || !stream.seekg(bytes).read(tag, 8) ||
            std::memcmp(tag, "MGJT0001", 8))
            throw std::runtime_error("invalid Julietta layer-zero weights");
        stream.seekg(0);
        jt_weights_ = alloc(bytes / sizeof(float));
        jt_route_ = static_cast<JuliettaRoute*>(alloc_bytes(sizeof(JuliettaRoute)));
        std::vector<float> stripe(1 << 18);
        for (size_t off = 0; off < bytes / sizeof(float); off += stripe.size()) {
            const size_t n = std::min(stripe.size(), bytes / sizeof(float) - off);
            if (!stream.read((char*)stripe.data(), n * sizeof(float)) ||
                !std::all_of(stripe.begin(), stripe.begin()+n, [](float x) { return std::isfinite(x); }))
                throw std::runtime_error("invalid Julietta coefficient");
            cuda_check(cudaMemcpy(jt_weights_ + off, stripe.data(), n * sizeof(float),
                                  cudaMemcpyHostToDevice), "Julietta weight upload");
        }
        std::fprintf(stderr, "CUDA %d Julietta top-3 active on layer 0 (research)\n", dev_);
    }

    void load_index(const std::string& path) {
        constexpr size_t weights = 640 * 6656;
        constexpr size_t stride = weights + 256;
        std::ifstream f(path, std::ios::binary | std::ios::ate);
        char magic[8];
        if (cfg_.g.n_layers != 52 || cfg_.g.n_embd != 6656 || !f || f.tellg() != 8 + 13 * stride * 2
            || !f.seekg(0).read(magic, 8) || std::memcmp(magic, "MGQSA001", 8))
            throw std::runtime_error("invalid Muse QSA sidecar or incompatible geometry");
        std::vector<uint16_t> raw(stride);
        std::vector<float> decoded(stride);
        for (int64_t l = first_; l < last_; ++l) {
            if (!full_attention_layer(cfg_.g, l)) continue;
            if (!f.seekg(8 + (l / 4) * stride * 2).read((char*)raw.data(), stride * 2))
                throw std::runtime_error("truncated Muse QSA sidecar");
            for (size_t i = 0; i < stride; ++i) {
                const uint32_t bits = (uint32_t) raw[i] << 16;
                std::memcpy(&decoded[i], &bits, sizeof(float));
            }
            auto& ix = index_[l];
            ix.projection = (const float*) upload_bytes(decoded.data(), weights * sizeof(float), "QSA projection");
            const auto* gate = std::getenv("STRATA_HP_LIGHTCONE");
            if (!gate || *gate != '0') ix.cone = static_cast<MuseCone*>(alloc_bytes(sizeof(MuseCone)));
            ix.norms = (const float*) upload_bytes(decoded.data() + weights, 256 * sizeof(float), "QSA norms");
        }
        projected_ = alloc(640 * std::max(int(kDefaultPrefillRows), requested_prefill_rows()));
        std::fprintf(stderr, "CUDA %d Muse QSA loaded %zu layers, 512 pages of 4 tokens\n", dev_, index_.size());
    }

    void reserve_index(DeviceIndex& ix, int64_t position) {
        const size_t want = size_t(position / 4) + 1;
        if (want > ix.capacity) {
            graphs_.clear();  // a later request may replay the prefix
            DevPtr next(alloc_raw(want * 2 * 128));
            if (ix.capacity)
                cuda_check(cudaMemcpy(next.get(), ix.keys.get(), ix.capacity * 128 * sizeof(float),
                                      cudaMemcpyDeviceToDevice), "grow QSA keys");
            if (ix.cone) {
                DevPtr scores(alloc_raw(want * 2));
                if (ix.capacity)
                    cuda_check(cudaMemcpy(scores.get(), ix.scores.get(), ix.capacity * sizeof(float),
                                          cudaMemcpyDeviceToDevice), "grow cone scores");
                ix.scores.swap(scores);
            }
            ix.keys.swap(next);
            ix.capacity = want * 2;
        }
    }
    void reserve_masks(size_t required) {
        if (required <= mask_capacity_) return;
        graphs_.clear();
        const size_t capacity = required * 2;
        DevPtr ranks(alloc_raw(capacity * 2));
        DevPtr masks(alloc_raw((capacity * (parallel_index_ ? batch_ : 1) + 3)/4));
        ranks_.swap(ranks);
        page_mask_.swap(masks);
        mask_capacity_ = capacity;
    }

    const uint8_t* select_pages(DeviceIndex& ix, const float* hidden, int64_t position) {
        const int pages = int((position + 1) / 4);
        reserve_index(ix, position);
        auto* keys = static_cast<float*>(ix.keys.get());
        k_gemv<<<640, kThreads, kThreads * sizeof(float)>>>(ix.projection, hidden, projected_, 6656);
        muse_index_update<<<1, 5>>>(projected_, keys, ix.norms, (int)position, cfg_.rms_eps);
        if (pages <= 512) return nullptr;
        if (position == 2051 && &ix == &index_.begin()->second)
            std::fprintf(stderr, "CUDA %d Muse QSA active at position 2051, 512 of 513 full pages selected\n", dev_);
        reserve_masks(size_t(pages + 1));
        auto* ranks = static_cast<uint64_t*>(ranks_.get());
        auto* mask = static_cast<uint8_t*>(page_mask_.get());
        if (ix.cone) {
            if (position == 2051) cuda_check(cudaMemset(ix.cone, 0, sizeof(MuseCone)), "reset cone");
            muse_cone_prepare<<<1,1>>>(ix.cone, projected_, keys, pages);
        }
        muse_index_scores<<<(pages + 127) / 128, 128>>>(projected_, keys, ranks, pages, ix.cone,
                                                       static_cast<float*>(ix.scores.get()));
        muse_index_mask<<<1, 256>>>(ranks, mask, pages, ix.cone);
        cuda_check(cudaGetLastError(), "CUDA QSA page selection");
        return mask;
    }

    struct Layer {
        float* an = nullptr;
        TieredMat wq, wk, wv, wg;
        float* qn = nullptr;
        float* kn = nullptr;
        TieredMat wo;
        float* pa = nullptr;
        float* fn = nullptr;
        bool moe = false;
        bool compact = false;
        bool paired = false;
        bool julietta = false;
        bool julietta_q8 = false;
        bool q8_group = false;
        Routing fixed_route;   // mechanical four-way split only
        TieredMat fg, fu, fd;            // the dense FFN
        TieredMat router, gate_exps, up_exps, down_exps;   // the expertified FFN
        const float* router_bias = nullptr;                // exp_probs_b.bias, when the file has one
        float* jt_router_52 = nullptr;                     // optional 4xN trained Julietta sparse router
        float* pf = nullptr;
    };

    /// Plans the tiers, then plans again while the two staging slots' size changes what VRAM the
    /// weights have left.  The staging is the largest streamed matrix (bounded by the model, not by
    /// the tensor count), two slots for the overlap.
    void plan(const PlacementOptions& o, const WeightSource& w) {
        nvme_dir_ = o.nvme_dir;
        std::vector<MatFootprint> feet;
        for (const auto& m : footprints_of(cfg_, w)) {
            if (m.layer >= 0 ? (m.layer >= first_ && m.layer < last_)
                             : (m.name == "token_embd.weight" ? !first_ : last_ == cfg_.g.n_layers))
                feet.push_back(m);
        }
        if (!o.julietta_layer0.empty()) account_julietta(feet, cfg_.g.n_ff == 4992);
        mark_overlay(feet,o.overlay_layers);
        const TierBudget budget = budget_of(o, dev_);
        int64_t stage = 0;
        auto best = model_placement(feet, budget, o, cfg_, w, dev_, first_ == 0, stage);
        if (best.resident_overflow)
            throw std::runtime_error("Julietta layer-zero weights exceed available VRAM");
        if (o.vram_only && stage > 0)
            throw std::runtime_error("VRAM-only inference excludes host weight staging");
        if (!best.fits)
            throw std::runtime_error("Muse-Glimmer CUDA: the model does not fit VRAM + RAM + the NVMe spill; "
                                     "raise a budget or free space");
        plan_ = std::move(best);
        for (size_t i = 0; i < plan_.mats.size(); ++i) plan_index_[plan_.mats[i].name] = i;
        stage_bytes_ = (size_t) stage;
        int64_t nvme_max = 0;
        for (const PlacedMat& m : plan_.mats)
            if (m.tier == Tier::kNvme) nvme_max = std::max<int64_t>(nvme_max, (int64_t) m.bytes);
        if (stage_bytes_ > 0) {
            for (int s = 0; s < 2; ++s) stage_[s] = (float*) alloc_bytes(stage_bytes_);
            cuda_check(cudaStreamCreateWithFlags(&copy_stream_, cudaStreamNonBlocking), "the copy stream");
            for (int s = 0; s < 2; ++s) {
                cuda_check(cudaEventCreateWithFlags(&slot_done_[s], cudaEventDisableTiming), "the staging events");
                cuda_check(cudaEventCreateWithFlags(&dma_done_[s], cudaEventDisableTiming), "the spill events");
            }
            if (nvme_max > 0)
                for (int s = 0; s < 2; ++s) read_buf_[s] = alloc_host((size_t) nvme_max, /*pinned*/ true);
        }
    }

    // ---- staging: two slots, the copies on their own stream ahead of the compute stream ------------
    /// STRATA_MUSE_GLIMMER_VERIFY_STAGE=1: reads every staged slot back and compares it with its source,
    /// naming the tensor when the bytes differ (a diagnostic: it costs a full device-to-host copy each use).
    static bool verify_stage() {
        static const bool on = std::getenv("STRATA_MUSE_GLIMMER_VERIFY_STAGE") != nullptr;
        return on;
    }
    void verify_staged(TieredMat& m, const char* when) {
        if (!verify_stage() || m.tier == Tier::kNvme) return;
        std::vector<uint8_t> back((size_t) m.bytes);
        if (cudaMemcpy(back.data(), stage_[m.slot], (size_t) m.bytes, cudaMemcpyDeviceToHost) != cudaSuccess) {
            std::fprintf(stderr, "stage verify: %s: the readback failed\n", m.name.c_str());
            return;
        }
        const uint8_t* src = (const uint8_t*) m.host;
        size_t first = (size_t) -1, nbad = 0;
        for (size_t i = 0; i < (size_t) m.bytes; ++i)
            if (back[i] != src[i]) {
                if (first == (size_t) -1) first = i;
                ++nbad;
            }
        if (nbad != 0)
            std::fprintf(stderr, "STAGE MISMATCH at %s: %s: %zu of %llu bytes differ, first at %zu\n", when,
                         m.name.c_str(), nbad, (unsigned long long) m.bytes, first);
        else
            std::fprintf(stderr, "stage ok at %s: %s slot %d\n", when, m.name.c_str(), m.slot);
    }
    /// STRATA_MUSE_GLIMMER_STAGE_SYNC=1 serializes every copy with the compute (a diagnostic: the
    /// overlap's correctness question, and the fallback if a card ever needs it).
    static bool stage_sync() {
        static const bool on = std::getenv("STRATA_MUSE_GLIMMER_STAGE_SYNC") != nullptr;
        return on;
    }
    /// A slot is free when no prefetched tensor holds it.  occupant_[s] is that tensor until done().
    TieredMat* occupant_[2] = {nullptr, nullptr};
    int free_slot() const {
        for (int s = 0; s < 2; ++s)
            if (occupant_[s] == nullptr) return s;
        return -1;
    }
    /// Prefetches the next streamed tensor, one ahead of the compute.  It does nothing while both slots
    /// hold tensors not used yet: when the tensors in between are resident the prefetch cursor runs
    /// ahead of the use cursor, and taking the slot of an unconsumed tensor is how the same request
    /// used to give different answers.  The cursor stays on that tensor until done() frees a slot.
    void prefetch_next() {
        while (prefetch_cursor_ < prefetch_end_) {
            TieredMat& m = *stream_order_[prefetch_cursor_];
            // a tensor already used is skipped, never copied again: the cursor can fall behind the
            // use cursor (a deferred prefetch, then a use that prefetches its tensor directly), and
            // re-prefetching used tensors filled both slots with stale work
            if (&m == prefetch_skip_ || directly_addressable(m.tier) || m.slot >= 0 || m.order <= use_seen_) {
                ++prefetch_cursor_;
                continue;
            }
            if (free_slot() < 0) return;
            prefetch(m);
            ++prefetch_cursor_;
            return;
        }
    }
    void prefetch(TieredMat& m) {
        const int slot = free_slot();
        if (slot < 0) return;
        if (verify_stage()) std::fprintf(stderr, "PREFETCH %s slot %d\n", m.name.c_str(), slot);
        // Both edges of the hand-off are waited on by the HOST: the copy must not start before the
        // kernel that read the slot's last contents finished, and the kernel must not start before
        // the copy is done (waiting through events queued on the legacy default stream proved
        // unreliable: the same session gave different logits each request).  The copy still overlaps
        // the PREVIOUS kernel, which is where the time is.
        if (slot_done_used_[slot]) cuda_check(cudaEventSynchronize(slot_done_[slot]), "the staging reuse wait");
        occupant_[slot] = &m;
        if (m.tier == Tier::kNvme) {
            // the read buffer of this slot is reused: its last DMA must have completed (the host
            // read below would otherwise overwrite it under the copy engine)
            if (dma_used_[slot]) cuda_check(cudaEventSynchronize(dma_done_[slot]), "the spill read wait");
            spill_read(m.spill_offset, m.bytes, read_buf_[slot]);
            cuda_check(cudaMemcpyAsync(stage_[slot], read_buf_[slot], (size_t) m.bytes, cudaMemcpyHostToDevice, copy_stream_),
                       "the spill copy");
            cuda_check(cudaEventRecord(dma_done_[slot], copy_stream_), "the spill copy event");
            dma_used_[slot] = true;
        } else {
            cuda_check(cudaMemcpyAsync(stage_[slot], m.host, (size_t) m.bytes, cudaMemcpyHostToDevice, copy_stream_),
                       "the staged copy");
        }
        cuda_check(cudaEventRecord(m.ready, copy_stream_), "the staging ready event");
        if (stage_sync()) cuda_check(cudaStreamSynchronize(copy_stream_), "the staging sync");
        m.slot = slot;
        verify_staged(m, "copy");
    }
    const GpuMat& use(TieredMat& m) {
        if (directly_addressable(m.tier)) return m.resident;
        if (m.slot < 0) {
            if (free_slot() < 0) {
                // Both slots hold tensors ahead of this use: cancel the farthest one (it was never
                // used, so it prefetches again at its own use) rather than fail.  A tensor already
                // used (the MoE's held gate/up) is never cancelled - that would be a bug in the
                // block's hold, and it is reported instead.
                int victim = -1;
                int64_t farthest = -1;
                for (int s = 0; s < 2; ++s)
                    if (occupant_[s] != nullptr && occupant_[s]->order > use_seen_ && occupant_[s]->order > farthest) {
                        farthest = occupant_[s]->order;
                        victim = s;
                    }
                if (victim < 0) {
                    std::string held;
                    for (int s = 0; s < 2; ++s)
                        held += " slot" + std::to_string(s) + "=" + (occupant_[s] ? occupant_[s]->name : "-");
                    throw std::runtime_error("Muse-Glimmer CUDA: no staging slot for " + m.name + " (cursor " +
                                             std::to_string((long long) prefetch_cursor_) + " of " +
                                             std::to_string((long long) stream_order_.size()) + ";" + held + ")");
                }
                occupant_[victim]->slot = -1;
                occupant_[victim] = nullptr;
            }
            prefetch(m);
        }
        use_seen_ = std::max(use_seen_, m.order);
        cuda_check(cudaEventSynchronize(m.ready), "the staging wait");
        verify_staged(m, "use");
        m.staged.f32 = m.type < 0 ? (float*) stage_[m.slot] : nullptr;
        m.staged.raw = m.type < 0 ? nullptr : (const void*) stage_[m.slot];
        m.staged.type = m.type;
        m.staged.rows = m.rows;
        m.staged.cols = m.cols;
        return m.staged;
    }
    void done(TieredMat& m) {
        if (directly_addressable(m.tier)) return;
        if (verify_stage()) std::fprintf(stderr, "DONE %s slot %d\n", m.name.c_str(), m.slot);
        cuda_check(cudaEventRecord(slot_done_[m.slot], nullptr), "the staging done event");
        if (stage_sync()) cuda_check(cudaDeviceSynchronize(), "the staging sync");
        slot_done_used_[m.slot] = true;
        occupant_[m.slot] = nullptr;
        m.slot = -1;
    }

    // ---- memory -----------------------------------------------------------------------------------
    void* alloc_raw(size_t n) {
        void* p = nullptr;
        cuda_check(cudaMalloc(&p, n * sizeof(float)), "cudaMalloc");
        return p;
    }
    float* alloc(size_t n) {
        owned_.emplace_back(alloc_raw(n));
        return (float*) owned_.back().get();
    }
    void* alloc_bytes(size_t bytes) {
        void* p = nullptr;
        cuda_check(cudaMalloc(&p, bytes), "cudaMalloc");
        owned_.emplace_back(p);
        return p;
    }
    void* alloc_host(size_t bytes, bool pinned) {
        void* p = nullptr;
        if (pinned) {
            cuda_check(cudaHostAlloc(&p, bytes, cudaHostAllocDefault), "cudaHostAlloc");
            host_pinned_.push_back(p);
        } else {
            p = std::malloc(bytes);
            if (p == nullptr) throw std::bad_alloc();
            host_pageable_.push_back(p);
        }
        return p;
    }
    uint64_t kv_bytes() const {
        return (uint64_t) (2 * cap_ * cfg_.g.n_head_kv * cfg_.g.head_dim) * sizeof(float);
    }
    void reserve(int64_t cap) {
        if (cap <= cap_) return;
        graphs_.clear();   // recorded attention nodes hold the old cache pointers
        const int64_t want = std::max<int64_t>(cap, cap_ * 2);
        const int64_t kvw = cfg_.g.n_head_kv * cfg_.g.head_dim;
        for (size_t l = (size_t) first_; l < (size_t) last_; ++l) {
            DevPtr np(alloc_raw((size_t) (2 * want * kvw)));
            if (pos_ > 0)
                cuda_check(cudaMemcpy(np.get(), kv_[l], (size_t) (2 * pos_ * kvw) * sizeof(float), cudaMemcpyDeviceToDevice), "the KV move");
            kv_own_[l].swap(np);   // the old buffer frees as `np` goes out of scope
            kv_[l] = (float*) kv_own_[l].get();
        }
        cap_ = want;
    }

    // ---- the spill file: a 64-bit seek index of the NVMe tier --------------------------------------
    void spill_write(TieredMat& t, const Mat& m, int64_t rows, int64_t cols, const std::vector<uint8_t>& requantized = {}) {
        if (spill_path_.empty()) {
            static int counter = 0;
            spill_path_ = std::filesystem::path(nvme_dir_) /
                          ("muse-glimmer-spill-" + std::to_string(++counter) + "-" +
                           std::to_string((unsigned long long) (uintptr_t) this) + ".bin");
            spill_out_.open(spill_path_, std::ios::binary | std::ios::trunc);
            if (!spill_out_) throw std::runtime_error("Muse-Glimmer CUDA: cannot create the spill file " + spill_path_.string());
        }
        t.spill_offset = spill_size_;
        if (!requantized.empty()) {
            spill_out_.write((const char*) requantized.data(), (std::streamsize) requantized.size());
        } else if (m.raw != nullptr && m.raw_type != 0) {
            m.chunks(0, (size_t) rows * m.raw_row_bytes, [&](const uint8_t* src, size_t n) {
                spill_out_.write(reinterpret_cast<const char*>(src), std::streamsize(n));
            });
        } else {
            std::vector<float> row((size_t) cols);
            for (int64_t r = 0; r < rows; ++r) {
                std::memcpy(row.data(), m.row(r), (size_t) cols * sizeof(float));
                spill_out_.write((const char*) row.data(), (std::streamsize) (cols * sizeof(float)));
            }
        }
        spill_out_.flush();
        if (!spill_out_) throw std::runtime_error("Muse-Glimmer CUDA: writing the spill file failed");
        spill_size_ += t.bytes;
    }
    void spill_read(uint64_t offset, uint64_t bytes, void* dst) {
        if (!spill_in_.is_open()) {
            spill_in_.open(spill_path_, std::ios::binary);
            if (!spill_in_) throw std::runtime_error("Muse-Glimmer CUDA: cannot read the spill file " + spill_path_.string());
        }
        spill_in_.clear();
        spill_in_.seekg((std::streamoff) offset);
        spill_in_.read((char*) dst, (std::streamsize) bytes);
        if ((uint64_t) spill_in_.gcount() != bytes)
            throw std::runtime_error("Muse-Glimmer CUDA: the spill file read at " + std::to_string(offset) + " failed");
    }

    // ---- the tensors -------------------------------------------------------------------------------
    /// A forward matrix: resident when the plan says VRAM (the default path: everything), else a host
    /// copy (pinned or pageable) or a spill-file range, with an event for its staging.
    // Merge the four equal coefficients into the Q4_K d and dmin fields.
    // Once compact_down has verified zero padding, the corresponding gate and up
    // rows cannot contribute. One MMVQ launch can share the quantized input.
    bool pair_gate_up(const WeightSource& w, const std::string& gate, const std::string& up, TieredMat& out) {
        const int64_t n = cfg_.g.n_embd;
        if (n % 256) return false;
        const size_t stride = (n / 256) * 144;
        const int64_t full = 4 * cfg_.g.n_ff;
        const int64_t width = full == 20480 ? 19968 : full;
        for (const auto& name : {gate, up}) {
            const auto it = plan_index_.find(name);
            if (it != plan_index_.end() && plan_.mats[it->second].tier != Tier::kVram) return false;
            const Mat m = w.mat(name);
            if (!m || !m.raw || m.raw_type != 12 || m.rows != full || m.cols != n ||
                m.raw_row_bytes != stride) return false;
        }
        out.name = gate;
        out.rows = out.resident.rows = 2 * width;
        out.cols = out.resident.cols = n;
        out.type = out.resident.type = 12;
        out.bytes = stride * out.rows;
        auto* dst = static_cast<uint8_t*>(alloc_bytes(out.bytes));
        out.resident.raw = dst;
        for (const auto& name : {gate, up}) {
            const Mat m = w.mat(name);
            if (width == full) {
                copy_range(dst, m, 0, width * stride, "gate/up aligned");
            } else {
                copy_range(dst, m, 0, 15104 * stride, "gate/up prefix");
                copy_range(dst + 15104 * stride, m, 15360 * stride, 4864 * stride, "gate/up suffix");
            }
            dst += width * stride;
        }
        xq_cols_ = std::max(xq_cols_, n);
        return true;
    }

    // Preserve each expert's codes and the original 78-block reduction order.
    bool compact_down(const WeightSource& w, const std::string& name, TieredMat& out) {
        const auto it = plan_index_.find(name);
        if (it != plan_index_.end() && plan_.mats[it->second].tier != Tier::kVram) return false;
        const Mat m = w.mat(name);
        const size_t n = (size_t) cfg_.g.n_embd;
        constexpr size_t block = 144;
        const int blocks = int(cfg_.g.n_ff / 256);
        const bool padded = blocks == 20;
        const int width = padded ? 19968 : 4 * blocks * 256;
        const size_t row = (width / 256) * block;
        if (!m || !m.raw || m.raw_type != 12 || m.rows != 4 * n ||
            m.cols != cfg_.g.n_ff || m.raw_row_bytes != blocks * block) return false;
        size_t free_bytes = 0, total = 0;
        cuda_check(cudaMemGetInfo(&free_bytes, &total), "compact VRAM availability");
        const size_t bytes = 4 * n * m.raw_row_bytes;
        if (free_bytes < bytes + n * row + (32ULL << 20)) return false;
        auto temp = [](size_t bytes) {
            void* p = nullptr;
            cuda_check(cudaMalloc(&p, bytes), "compact device allocation");
            return DevPtr(p);
        };
        auto src = temp(bytes), dst = temp(n * row), bad = temp(sizeof(unsigned));
        copy_range(src.get(), m, 0, bytes, "upload expert blocks");
        cuda_check(cudaMemset(bad.get(), 0, sizeof(unsigned)), "clear compact status");
        k_pack_down<<<n, kThreads>>>((const unsigned*) src.get(), (unsigned*) dst.get(), (unsigned*) bad.get(), blocks, padded);
        cuda_check(cudaGetLastError(), "compact Q4_K launch");
        unsigned invalid = 0;
        cuda_check(cudaMemcpy(&invalid, bad.get(), sizeof(invalid), cudaMemcpyDeviceToHost), "compact status");
        if (invalid) return false;
        out.name = name;
        out.rows = out.resident.rows = n;
        out.cols = out.resident.cols = width;
        out.type = out.resident.type = 12;
        out.bytes = n * row;
        out.resident.raw = dst.get();
        owned_.push_back(std::move(dst));
        xq_cols_ = std::max<int64_t>(xq_cols_, out.cols);
        return true;
    }

    TieredMat make_tiered(const WeightSource& w, const std::string& name, int64_t rows, int64_t cols) {
        Mat m = w.mat(name);
        if (!m) throw std::runtime_error("Muse-Glimmer CUDA: the model has no tensor " + name);
        if (m.rows != rows || m.cols != cols)
            throw std::runtime_error("Muse-Glimmer CUDA: " + name + " is [" + std::to_string(m.cols) + ", " +
                                     std::to_string(m.rows) + "], the forward needs [" + std::to_string(cols) + ", " +
                                     std::to_string(rows) + "]");
        TieredMat t;
        t.name = name;
        t.rows = rows;
        t.cols = cols;
        t.type = (m.raw != nullptr && m.raw_type != 0) ? (int) m.raw_type : -1;
        t.source_q8 = t.type == 8;
        t.bytes = t.type >= 0 ? (uint64_t) m.raw_row_bytes * (uint64_t) rows
                             : (uint64_t) rows * (uint64_t) cols * sizeof(float);
        std::vector<uint8_t> requantized;   // F16 -> Q8_0, when the file's matrix is F16
        if (t.type == 1) {
            requantized = f16_rows_to_q8_0(m.raw, rows, cols);
            t.type = 8;
            t.bytes = (uint64_t) requantized.size();
        }
        if (!plan_.mats.empty()) {
            const auto it = plan_index_.find(name);
            if (it != plan_index_.end()) t.tier = plan_.mats[it->second].tier;
        }
        if (name == "token_embd.weight" && t.type >= 0) {
            // the embedding kernel's types and its 256-value tiles
            if (!kernels::embed_type_supported(t.type) || cols % 256 != 0)
                throw std::runtime_error("Muse-Glimmer CUDA: token_embd.weight is ggml type " + std::to_string(t.type) +
                                         ", which iq_embed_rows does not take");
            emb_row_bytes_ = requantized.empty() ? m.raw_row_bytes : size_t(cols / 32) * 34;
            void* tok = nullptr;
            cuda_check(cudaMalloc(&tok, kMaxPrefillRows * sizeof(int32_t)), "cudaMalloc for the token id");
            owned_.emplace_back(tok);
            tok_dev_ = (int32_t*) tok;
        }
        if (t.tier == Tier::kMappedEmbedding) {
#ifdef STRATA_MUSE_WIN_RELAY
            if (first_ || name != "token_embd.weight" || !tok_dev_ || t.type != 12 ||
                t.bytes != plan_.tier_bytes[int(Tier::kMappedEmbedding)])
                throw std::runtime_error("Muse mapped embedding: unexpected tensor or device");
            t.resident.raw = host_embedding::load(mapped_embedding_, dev_, m, rows, cols, t.bytes);
            // WDDM and other applications can change the free allocation
            // budget while the table is loaded. Do not spend the reserve.
            size_t available = 0, total = 0;
            cuda_check(cudaMemGetInfo(&available, &total), "post-map VRAM capacity");
            if (reserve_mib_ > (available >> 20) ||
                plan_.tier_bytes[int(Tier::kVram)] > available - (reserve_mib_ << 20))
                throw std::runtime_error("Muse mapped embedding: insufficient VRAM after host mapping");
            t.resident.rows = rows;
            t.resident.cols = cols;
            t.resident.type = t.type;
            xq_cols_ = std::max<int64_t>(xq_cols_, cols);
            return t;
#else
            throw std::runtime_error("Muse mapped embedding requires Windows CUDA");
#endif
        }
        if (t.tier == Tier::kVram) {
            if (!requantized.empty()) {
                t.resident.rows = rows;
                t.resident.cols = cols;
                t.resident.raw = upload_bytes(requantized.data(), requantized.size(), name);
                t.resident.type = 8;
                xq_cols_ = std::max<int64_t>(xq_cols_, cols);
            } else {
                t.resident = upload_mat(w, name, rows, cols);
            }
        } else {
            if (t.type >= 0) {
                if (name != "token_embd.weight" && !kernels::iq_mmvq_supported(t.type))
                    throw std::runtime_error("Muse-Glimmer CUDA: " + name + " is ggml type " + std::to_string(t.type) +
                                             ", which iq_mmvq does not support; the CPU reference runs it");
                if (cols % 32 != 0)
                    throw std::runtime_error("Muse-Glimmer CUDA: " + name + "'s row width " + std::to_string(cols) +
                                             " is not a multiple of 32 (the q8_1 activation)");
                xq_cols_ = std::max<int64_t>(xq_cols_, cols);
            }
            if (t.tier == Tier::kNvme) {
                spill_write(t, m, rows, cols, requantized);
            } else {
                t.host = alloc_host((size_t) t.bytes, t.tier == Tier::kRamPinned);
                fill_host(t.host, m, rows, cols, requantized);
            }
            cuda_check(cudaEventCreateWithFlags(&t.ready, cudaEventDisableTiming), "the staging event");
        }
        return t;
    }
    static void fill_host(void* dst, const Mat& m, int64_t rows, int64_t cols, const std::vector<uint8_t>& requantized = {}) {
        uint8_t* d = (uint8_t*) dst;
        if (!requantized.empty()) {
            std::memcpy(d, requantized.data(), requantized.size());
            return;
        }
        if (m.raw != nullptr && m.raw_type != 0) {
            m.chunks(0, (size_t) rows * m.raw_row_bytes, [&](const uint8_t* src, size_t n) {
                std::memcpy(d, src, n);
                d += n;
            });
        } else {
            for (int64_t r = 0; r < rows; ++r)
                std::memcpy(d + (size_t) r * (size_t) cols * sizeof(float), m.row(r), (size_t) cols * sizeof(float));
        }
    }

    /// STRATA_MUSE_GLIMMER_DUMP=<dir>: every layer's hidden state (x) written after the layer, one file a
    /// step and layer (step<step>_layer<l>.f32), for comparing two runs element by element.
    void dump_hidden(int64_t layer, int64_t n) {
        static const char* dir = std::getenv("STRATA_MUSE_GLIMMER_DUMP");
        if (dir == nullptr || *dir == '\0') return;
        std::vector<float> host((size_t) n);
        if (cudaMemcpy(host.data(), x_, (size_t) n * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) return;
        char name[600];
        std::snprintf(name, sizeof name, "%s/step%lld_layer%lld.f32", dir, (long long) step_no_, (long long) layer);
        if (FILE* f = std::fopen(name, "wb")) {
            std::fwrite(host.data(), sizeof(float), host.size(), f);
            std::fclose(f);
        }
    }

    // ---- launches ----------------------------------------------------------------------------------
    void launch_rms_norm(float* x, const float* w, int n, int rows, float eps = 0.0f, cudaStream_t stream = nullptr) {
        k_rms_norm<<<rows, kThreads, (size_t) kThreads * sizeof(float), stream>>>(x, w, x, n, eps > 0 ? eps : cfg_.rms_eps);
    }
    /// y = W x: the F32 reference kernel for F32 weights, the engine's quantized matvec (iq_mmvq) for the
    /// GGUF blocks, its activation quantized to q8_1 on the device first.
    /// y[r] = W row (row0 + r) . x, r < nrows (the MoE's experts are row ranges of one tensor).
    void gemv_rows(const GpuMat& W, const float* x, float* y, int64_t row0, int64_t nrows,
                   int64_t* shared_cols = nullptr, int batch = 1, cudaStream_t stream = nullptr) {
        if (W.f32 != nullptr) {
            k_gemv<<<dim3((unsigned) nrows, batch), kThreads, (size_t) kThreads * sizeof(float), stream>>>(W.f32 + row0 * W.cols, x, y, (int) W.cols);
            return;
        }
#if defined(__CUDACC__) && !defined(__HIPCC__)
        if (audit_q4_ && W.type == 12) {
            const auto* src = static_cast<const uint8_t*>(W.raw) + size_t(row0) * (W.cols/256) * 144;
            k_q4k_f32_gemv<<<dim3((unsigned)nrows, batch), 256, 256*sizeof(float), stream>>>(
                src, x, y, (int)W.cols);
            return;
        }
#endif
        if (!shared_cols || *shared_cols != W.cols) {
            packed_current_ = false;
            kernels::quantize_q8_1_rows(x, batch, W.cols, xq_, stream);
            if (shared_cols) *shared_cols = W.cols;
        }
        const auto* ptr = (const uint8_t*) W.raw + (size_t) row0 * kernels::iq_row_bytes(W.type, (int) W.cols);
        if (q8_imma_ && W.type == 8 && batch >= 8 && batch % 8 == 0 &&
            q8_exact::project(ptr, xq_, y, int(W.cols), int(nrows), sm_, stream, batch,
                              sm_ == 86 ? q8_exact::Mode::direct : q8_exact::Mode::wide)) {
            if (!q8_logged_) {
                cuda_check(cudaGetLastError(), "Q8_0 IMMA projection");
                std::fprintf(stderr, "CUDA %d Muse Q8_0 IMMA active, %d rows\n", dev_, batch);
                q8_logged_ = true;
            }
            return;
        }
        // Opt-in full-subblock m16n8k32 INT8 Tensor Core Q4_K x Q8_1 GEMM.
        if (q4_tc32_ && W.type == 12 && batch >= 8 && W.cols * nrows >= (1 << 20)) {
            const int tc_tiles = batch / 8;
            if (q4_tc32::launch(ptr, xq_, y, int(W.cols), int(nrows), sm_, stream,
                                nullptr, nullptr, tc_tiles, pdl_)) {
                if (!logged_tc32_) {
                    cuda_check(cudaGetLastError(), "Q4_K TC32 m16n8k32 launch");
                    std::fprintf(stderr, "CUDA %d Muse Q4_K TC32 m16n8k32 active, %d rows (pdl=%d)\n",
                                 dev_, tc_tiles * 8, int(pdl_));
                    logged_tc32_ = true;
                }
                const int done_tc = tc_tiles * 8;
                const size_t q8_stride = size_t(W.cols / 32) * 9;
                for (int r = done_tc; r < batch; r += 8)
                    kernels::iq_mmvq(W.type, ptr, xq_ + size_t(r) * q8_stride, y + r * nrows,
                                     (int) W.cols, (int) nrows, std::min(8, batch - r), stream);
                return;
            }
        }
        // One activation transform for all Q/K/V/gate products. Attention
        // scores use the same storage only after the projections finish.
        const size_t work = pack_space();
        if (q4_pack86_ && W.type == 12 && batch >= 16 && !(batch % 16) &&
            nrows % 16 == 0 && nrows / 16 <= 65535 && W.cols % 256 == 0 &&
            work >= q4_batch::packed86::bytes(int(W.cols),batch/8) &&
            q4_pack86_(ptr,xq_,y,int(W.cols),int(nrows),sm_,stream,nullptr,nullptr,batch/8,
                       attn_scores_,work,packed_current_ && shared_cols)) {
            packed_current_ = true;
            if (!logged_pack86_) {
                cuda_check(cudaGetLastError(),"Q4_K packed projection");
                std::fprintf(stderr,"CUDA %d Muse Q4_K packed prefill active, %d rows\n",dev_,batch);
                logged_pack86_ = true;
            }
            return;
        }
        // Run all complete eight-token groups in one grid. Tail rows and
        // unsupported matrices use MMVQ with at most the original eight rows.
        int done_rows = 0;
        if (allow_imma_ && batch >= 8 && W.type == 12 && W.cols * nrows >= (1 << 20) &&
            (batch == 32 ? q4_85_ : &q4_batch::tensor8)(
                ptr, xq_, y, (int) W.cols, (int) nrows, sm_, stream, nullptr, nullptr, batch / 8)) {
            done_rows = (batch / 8) * 8;
            if (!logged_imma_) {
                cuda_check(cudaGetLastError(), "Q4_K Tensor Core launch");
                std::fprintf(stderr, "CUDA %d Muse Q4_K IMMA 16x8x16 prefill, %d rows\n", dev_, done_rows);
                logged_imma_ = true;
            }
        }
        const size_t q8_stride = size_t(W.cols / 32) * 9;
        for (; done_rows < batch; done_rows += 8)
            kernels::iq_mmvq(W.type, ptr, xq_ + size_t(done_rows) * q8_stride, y + done_rows * nrows,
                             (int) W.cols, (int) nrows, std::min(8, batch - done_rows), stream);
    }

    // ---- the tensors as files (the F32 widening is the default path's) ------------------------------
    GpuMat upload_mat(const WeightSource& w, const std::string& name, int64_t rows, int64_t cols) {
        Mat m = w.mat(name);
        if (!m) throw std::runtime_error("Muse-Glimmer CUDA: the model has no tensor " + name);
        GpuMat g;
        g.rows = rows;
        g.cols = cols;
        if (m.raw != nullptr && m.raw_type != 0) {
            if (!kernels::iq_mmvq_supported((int) m.raw_type))
                throw std::runtime_error("Muse-Glimmer CUDA: " + name + " is ggml type " + std::to_string(m.raw_type) +
                                         ", which iq_mmvq does not support; the CPU reference runs it");
            if (cols % 32 != 0)
                throw std::runtime_error("Muse-Glimmer CUDA: " + name + "'s row width " + std::to_string(cols) +
                                         " is not a multiple of 32 (the q8_1 activation)");
            const size_t bytes = (size_t) rows * m.raw_row_bytes;
            void* dst = alloc_bytes(bytes);
            copy_range(dst, m, 0, bytes, name.c_str());
            g.raw = dst;
            g.type = (int) m.raw_type;
            xq_cols_ = std::max<int64_t>(xq_cols_, cols);
            return g;
        }
        g.f32 = alloc((size_t) (rows * cols));
        std::vector<float> host((size_t) (rows * cols));
        for (int64_t r = 0; r < rows; ++r) std::memcpy(host.data() + (size_t) (r * cols), m.row(r), (size_t) cols * sizeof(float));
        cuda_check(cudaMemcpy(g.f32, host.data(), host.size() * sizeof(float), cudaMemcpyHostToDevice), ("the upload of " + name).c_str());
        return g;
    }
    static void copy_range(void* dst, const Mat& m, size_t offset, size_t bytes, const char* what) {
        size_t written = 0;
        auto copy = [&](const uint8_t* p, size_t n) {
            if (n > bytes - written) throw std::runtime_error("Oversized Muse upload");
            cuda_check(cudaMemcpy(static_cast<uint8_t*>(dst) + written, p, n, cudaMemcpyHostToDevice), what);
            written += n;
        };
        m.chunks(offset, bytes, copy);
        if (written != bytes) throw std::runtime_error("Short Muse upload");
    }
    const void* upload_bytes(const void* src, size_t bytes, const std::string& what) {
        void* p = nullptr;
        cuda_check(cudaMalloc(&p, bytes), ("cudaMalloc for " + what).c_str());
        owned_.emplace_back(p);
        cuda_check(cudaMemcpy(p, src, bytes, cudaMemcpyHostToDevice), ("the upload of " + what).c_str());
        return p;
    }
    float* upload_vec(const WeightSource& w, const std::string& name, int64_t n) {
        const float* v = w.vec(name, n);
        if (v == nullptr) throw std::runtime_error("Muse-Glimmer CUDA: the model has no tensor " + name);
        const void* p = upload_bytes(v, (size_t) n * sizeof(float), name);
        return (float*) p;
    }

    float* moe_up_ = nullptr;
    float* xq_h_ = nullptr;
    float* compact_fg_ = nullptr;
    float* key_batch_ = nullptr;
    float* value_batch_ = nullptr;
    int batch_ = 1;
    bool q8_prompt_ = false;
    bool q8_imma_ = false, q8_logged_ = false;
    float* q8_workspace_ = nullptr;
    bool history_enabled_ = false;
    int32_t* queued_ids_ = nullptr;
    bool serial_draft_ = false;
    draft::Network* proposal_net_ = nullptr;
#if defined(__CUDACC__) && !defined(__HIPCC__) && !defined(STRATA_USE_HIP)
    dflash2::WeightsDev dflash2_;
    logit_corr::LogitCorrector logit_corr_;
    mhc_engram::MhcEngramCorrector engram_corr_;
    float* dflash2_h_last_ = nullptr;
    float* dflash2_h_draft_ = nullptr;
    int32_t* dflash2_ids_dev_ = nullptr;
    int32_t* dflash2_offered_dev_ = nullptr;
    float* dflash2_margin_dev_ = nullptr;
#endif
    int32_t* proposal_in_ = nullptr;
    draft::Prediction* proposal_out_ = nullptr;
#ifdef STRATA_MUSE_WIN_RELAY
    // Declared before graphs_ so even exceptional teardown destroys graph
    // resources before cudaFreeHost. Never store the alias in owned_.
    host_embedding::Storage mapped_embedding_;
#endif
    MuseGraphs graphs_;
    int* cursor_ = nullptr;
    bool graph_input_ = false, packed_ids_ = false, prompt_tail_ = false;
    bool audit_q4_ = false;
    bool fused_ops_ = false, gqa_attn_ = false;
    int top_k_ = 0;
    bool jt_router_loaded_ = false;
    bool jt_router_apply_mix_ = true;
    int* jt_route_idx_ = nullptr;
    int* jt_route_idx_dev_ = nullptr;
    float* jt_route_w_ = nullptr;
    float* jt_route_w_dev_ = nullptr;
    bool q4_tc32_ = false, logged_tc32_ = false, pdl_ = false;
    MusePdlContext pdl_ctx_;
    bool allow_imma_ = false, logged_imma_ = false, logged_pair_ = false;
    decltype(&q4_batch::tensor8_packed86<false, 2>) q4_pack86_ = nullptr;
    bool logged_pack86_ = false;
    // The first projection in a group always requantizes. Reuse is
    // limited to that group and the same stream, never across layers.
    bool packed_current_ = false;
    size_t pack_space() const {
        // Scores are dead before Q/K/V/gate and after attention consumes
        // them. The loader charges this allocation in the existing plan.
#if defined(__CUDACC__) && !defined(__HIPCC__) && !defined(STRATA_USE_HIP)
        return attn_scores_ ? size_t(batch_) * 32 * muse_attn_stride * sizeof(float) : 0;
#else
        return 0;
#endif
    }
    decltype(&q4_batch::tensor8) q4_85_ = &q4_batch::tensor8;
    float* peer_out_ = nullptr;
    int peer_device_ = -1;
    bool peer_input_ = false;
    bool relay_prefill_ = false;
#ifdef STRATA_MUSE_WIN_RELAY
    strata::comm::win_p2p_si::CudaPseudoP2PChannel* relay_ = nullptr;
#endif
    Config cfg_;
    int dev_ = 0;
    int64_t first_, last_;
    std::string name_;
    int64_t pos_ = 0, cap_ = 0;
    uint64_t reserve_mib_ = 1024;
    std::vector<DevPtr> owned_;          // the weights and the scratch, freed at the end
    std::vector<DevPtr> kv_own_;         // the KV cache, reallocated when the context grows
    std::vector<float*> kv_;
    std::vector<Layer> layers_;
    TieredMat emb_;
    TieredMat out_;
    const float* out_norm_ = nullptr;
    int32_t* tok_dev_ = nullptr;
    size_t emb_row_bytes_ = 0;
    float* xq_ = nullptr;        // the q8_1 activation of the widest quantized gemv
    int64_t xq_cols_ = 0;
    // the placement
    PlacementPlan plan_;
    std::map<std::string, size_t> plan_index_;
    std::vector<TieredMat*> stream_order_;
    TieredMat* prefetch_skip_ = nullptr;
    size_t prefetch_cursor_ = 0, prefetch_end_ = 0;
    float* stage_[2] = {nullptr, nullptr};
    size_t stage_bytes_ = 0;
    bool slot_done_used_[2] = {false, false};
    int64_t use_seen_ = -1;      // the order index of the last used tensor
    TieredMat stage_dummy_;      // the test hook's fake occupant
    cudaEvent_t slot_done_[2] = {nullptr, nullptr};
    cudaStream_t copy_stream_ = nullptr;
    std::string nvme_dir_;
    std::filesystem::path spill_path_;
    std::ofstream spill_out_;
    std::ifstream spill_in_;
    uint64_t spill_size_ = 0;
    void* read_buf_[2] = {nullptr, nullptr};
    cudaEvent_t dma_done_[2] = {nullptr, nullptr};
    bool dma_used_[2] = {false, false};
    std::vector<void*> host_pinned_;
    std::vector<void*> host_pageable_;
    int sm_ = 0;
    float* x_ = nullptr;
    float* h_ = nullptr;
    float* q_ = nullptr;
    float* z_ = nullptr;
    float* o_ = nullptr;
    float* aout_ = nullptr;
    float* fg_ = nullptr;
    float* fu_ = nullptr;
    float* fd_ = nullptr;
    float2* phase_ = nullptr;
    float* logits_ = nullptr;
    float* rl_ = nullptr;        // the router's logits (MoE)
    float* moe_fg_ = nullptr;    // the selected experts' SwiGLU outputs, one FF each (MoE)
    double* moe_acc_ = nullptr;  // the combine's double accumulator (MoE)
    int64_t step_no_ = 0;        // the dump's file names
};

// Host staging works even on consumer cards without peer access. The second
// stage consumes the residual vector before replacing it with vocabulary logits.
class SplitRunner final : public Runner {
#ifdef STRATA_MUSE_WIN_RELAY
    // Outlives both models. The shared channel uses two portable pinned
    // buffers and cross-device CUDA events, with no conversion of FP32.
    std::unique_ptr<strata::comm::win_p2p_si::CudaPseudoP2PChannel> relay_;
#endif
    std::unique_ptr<CudaModel> a_, b_;
    // At most one residual is in flight. Only the worker touches b_ until get().
    bool pipeline_ = false;
    std::future<std::string> pending_;
    bool drain(std::string& err) {
        if (pending_.valid()) {
            try { err = pending_.get(); }
            catch (const std::exception& e) { err = e.what(); return false; }
            if (!err.empty()) return false;
        }
        return true;
    }
    bool advance(int64_t token, std::vector<float>& x, std::string& err) {
        if (!pending_.valid() && a_->position() != b_->position()) {
            err = "reset required after incomplete CUDA step";
            return false;
        }
        const bool ok = a_->step(token, x, err);
        std::string prev;
        if (!drain(prev)) { err = prev; return false; }
        return ok;
    }
public:
    SplitRunner(const Config& cfg, const WeightSource& w, int a, int b, const PlacementOptions* options) {
        cudaDeviceProp pa{}, pb{};
        cuda_check(cudaGetDeviceProperties(&pa, a), "first CUDA device");
        cuda_check(cudaGetDeviceProperties(&pb, b), "second CUDA device");
        const int64_t layers = cfg.g.n_layers;
        if (a == b || layers < 2) throw std::runtime_error("need two devices and at least two layers");
        int64_t cut = std::clamp<int64_t>(layers * pa.totalGlobalMem / (pa.totalGlobalMem + pb.totalGlobalMem), 1, layers - 1);
        PlacementOptions local = options ? *options : PlacementOptions{};
        check_mapped_options(local);
        int peer = 0;
        if (local.vram_only) {
            cuda_check(cudaDeviceCanAccessPeer(&peer, a, b), "peer access check");
            if (!peer) throw std::runtime_error("VRAM-only inference needs CUDA P2P, host relay refused");
        }
        const bool overlap = !std::getenv("STRATA_MUSE_SERIAL_PREFILL") &&
                             !std::getenv("STRATA_MUSE_GLIMMER_DUMP");
        pipeline_ = !peer && overlap;
#ifdef STRATA_MUSE_WIN_RELAY
        namespace link = strata::comm::win_p2p_si;
        const auto enabled = [](const char* key) {
            const char* v = std::getenv(key);
            return !v || std::strcmp(v, "0") != 0;
        };
        if (enabled("STRATA_HAKUA_EVOLVE") && enabled("STRATA_PSEUDO_SI")) {
            // Preserve the requested PCI order and per-device budgets. Only
            // these two cards may participate in the layer assignment.
            link::DeviceDescriptor lhs{}, rhs{};
            lhs.device_id = a;
            rhs.device_id = b;
            lhs.free_vram_bytes = budget_of(local, a).vram_bytes;
            rhs.free_vram_bytes = budget_of(local, b).vram_bytes;
            if (lhs.free_vram_bytes && rhs.free_vram_bytes) {
                link::PseudoSIFabric si;
                si.init({lhs, rhs}, layers, 1);
                cut = std::clamp<int64_t>(si.plan_layer_split(int(layers))[0], 1, layers - 1);
                const auto* mode = std::getenv("STRATA_MUSE_ROOFLINE");
                if (mode && std::strcmp(mode, "1") == 0) {
                    lhs.mem_bandwidth_gbps = link::cuda_memory_bandwidth_gbps(a);
                    rhs.mem_bandwidth_gbps = link::cuda_memory_bandwidth_gbps(b);
                    if (lhs.mem_bandwidth_gbps > 0 && rhs.mem_bandwidth_gbps > 0) {
                        si.init({lhs, rhs}, layers, 1);
                        const auto target = si.plan_roofline_layer_split(int(layers))[0];
                        const size_t bw_target = size_t(std::clamp<int64_t>(
                            int64_t(std::llround(double(layers) * lhs.mem_bandwidth_gbps /
                                                 (lhs.mem_bandwidth_gbps + rhs.mem_bandwidth_gbps))),
                            1, layers - 1));
                        size_t fit = fit_resident_cut(cfg, w, local, lhs.free_vram_bytes, rhs.free_vram_bytes, target);
                        if (local.host_map_embedding && fit < bw_target) {
                            const auto table = w.mat("token_embd.weight");
                            const auto left_b = budget_of(local, a);
                            if (table.raw_type == 12 &&
                                host_embedding::table_bytes(table, cfg.g.n_vocab, cfg.g.n_embd) <= uint64_t(left_b.pinned_bytes)) {
                                const size_t mapped_fit = fit_resident_cut(
                                    cfg, w, local, lhs.free_vram_bytes, rhs.free_vram_bytes, bw_target, true);
                                if (mapped_fit > fit) fit = mapped_fit;
                            }
                        }
                        std::fprintf(stderr, "Muse Pseudo-SI bandwidth %.0f + %.0f GB/s, target %d (bw %zu), resident %zu\n",
                                     lhs.mem_bandwidth_gbps, rhs.mem_bandwidth_gbps, target, bw_target, fit);
                        if (fit) cut = int64_t(fit);
                    }
                }
                std::fprintf(stderr, "Muse Pseudo-SI usable MiB %llu + %llu, cut %lld/%lld\n",
                             (unsigned long long)(lhs.free_vram_bytes >> 20),
                             (unsigned long long)(rhs.free_vram_bytes >> 20), (long long)cut, (long long)layers);
            }
        }
        if (!peer && enabled("STRATA_HAKUA_EVOLVE") && enabled("STRATA_PSEUDO_P2P")) {
            const auto relay_rows = std::max(int(kDefaultPrefillRows), requested_prefill_rows());
            relay_ = std::make_unique<link::CudaPseudoP2PChannel>(
                a, b, size_t(cfg.g.n_embd) * sizeof(float) * relay_rows, 2);
            if (!relay_->init()) {
                // A failed pinned allocation may be recoverable on the old relay.
                relay_.reset();
                cudaGetLastError();
                std::fprintf(stderr, "Muse pinned relay unavailable, using pageable transfer\n");
            } else if (relay_->hardware_p2p_safe()) {
                peer = 1;  // enable once, after both allocations, with the relay as fallback
            }
            // The ring already overlaps both GPUs on their CUDA streams.
            if (peer || relay_) pipeline_ = false;
        }
#endif
        if (local.ram_budget_mib > 0) local.ram_budget_mib /= 2;
#ifdef STRATA_MUSE_WIN_RELAY
        if (local.host_map_embedding) {
            // Prefer any all-VRAM split in the requested PCI order. Only
            // the first shard may hold the input table. Neither GPU may
            // borrow the other one's RAM or VRAM budget.
            const auto left = budget_of(local, a), right = budget_of(local, b);
            auto fit = fit_resident_cut(cfg, w, local, left.vram_bytes, right.vram_bytes, size_t(cut));
            bool resident = fit != 0;
            if (!fit || fit < size_t(cut)) {
                const auto table = w.mat("token_embd.weight");
                if (table.raw_type == 12 &&
                    host_embedding::table_bytes(table, cfg.g.n_vocab, cfg.g.n_embd) <= uint64_t(left.pinned_bytes)) {
                    const auto mapped_fit = fit_resident_cut(cfg, w, local, left.vram_bytes, right.vram_bytes, size_t(cut), true);
                    if (mapped_fit > fit) {
                        fit = mapped_fit;
                        resident = false;
                    }
                }
            }
            if (fit) cut = int64_t(fit);
            std::fprintf(stderr, "Muse embedding split: %s, PCI %s then %s, cut %lld/%lld\n",
                         resident ? "VRAM" : fit ? "mapped candidate" : "tiered candidate",
                         pci_address(a).c_str(), pci_address(b).c_str(), (long long)cut, (long long)layers);
        }
#endif
        a_ = std::make_unique<CudaModel>(cfg, w, a, &local, 0, cut);
        b_ = std::make_unique<CudaModel>(cfg, w, b, &local, cut, layers);
        if (a_->serial_verification() || b_->serial_verification()) {
            a_->match_serial_q8_draft();
            b_->match_serial_q8_draft();
        }
        if (peer) {
            cuda_check(cudaSetDevice(a), "enable peer device");
            const auto status = cudaDeviceEnablePeerAccess(b, 0);
            if (status == cudaErrorPeerAccessAlreadyEnabled) cudaGetLastError();
#ifdef STRATA_MUSE_WIN_RELAY
            else if (status != cudaSuccess && relay_ &&
                     (status == cudaErrorPeerAccessUnsupported || status == cudaErrorTooManyPeers)) {
                cudaGetLastError();
                peer = 0;
            }
#endif
            else cuda_check(status, "enable direct peer access");
#ifdef STRATA_MUSE_WIN_RELAY
            if (peer) relay_.reset();
#endif
        }
        if (peer) {
            a_->connect_peer(*b_);
            std::fprintf(stderr, "Muse transfer: CUDA P2P FP32\n");
#ifdef STRATA_MUSE_WIN_RELAY
        } else if (relay_) {
            a_->connect_relay(*b_, *relay_, overlap);
            std::fprintf(stderr, "Muse transfer: Pseudo-P2P FP32 pinned ring x2, overlap=%d\n", int(overlap));
#endif
        } else {
            std::fprintf(stderr, "Muse transfer: pageable FP32\n");
        }
        std::fprintf(stderr, "CUDA %d PCI %s, CUDA %d PCI %s\n",
                     a, pci_address(a).c_str(), b, pci_address(b).c_str());
        std::fprintf(stderr, "CUDA %d %s layers [0,%lld), CUDA %d %s layers [%lld,%lld)\n",
                     a, pa.name, (long long) cut, b, pb.name, (long long) cut, (long long) layers);
    }
    const Config& config() const override { return a_->config(); }
    bool prepare_prompt(size_t tokens, std::string& err) override {
        return drain(err) && a_->prepare_prompt(tokens,err) && b_->prepare_prompt(tokens,err);
    }
    size_t prefill_width() const override {
        return std::min(a_->prefill_width(), b_->prefill_width());
    }
    bool prefill_many(std::span<const int64_t> ids, std::vector<float>& x, std::string& err) override {
        if (ids.size() <= 1 || ids.size() > prefill_width()) return Runner::prefill_many(ids, x, err);
        if (!drain(err)) return false;
        if (a_->position() != b_->position()) {
            err = "reset required after incomplete CUDA batch";
            return false;
        }
        return a_->prefill_many(ids, x, err) && b_->prefill_many(ids, x, err);
    }
    bool can_finish_prompt(size_t rows) const override {
        return !pending_.valid() && a_->position() == b_->position() &&
               a_->can_finish_prompt(rows) && b_->can_finish_prompt(rows);
    }
    bool finish_prompt(std::span<const int64_t> ids, std::vector<float>& scratch,
                       int64_t* best, std::string& err) override {
        if (!can_finish_prompt(ids.size())) {
            err = "invalid split Muse prompt tail";
            return false;
        }
        return a_->prefill_many(ids, scratch, err) && b_->finish_prompt(ids, scratch, best, err);
    }
    size_t verify_width() const override {
        if (pending_.valid() || a_->position()!=b_->position()) return 0;
        return std::min(a_->verify_width(),b_->verify_width());
    }
    size_t verify_capacity() const override {
#ifdef STRATA_MUSE_WIN_RELAY
        if (relay_ && !pending_.valid() && a_->position()==b_->position() &&
            a_->pipeline_ready() && b_->pipeline_ready()) return kMaxVerifySpan;
#endif
        return verify_width();
    }
    bool serial_verification() const override {
        return a_->serial_verification() || b_->serial_verification();
    }
    bool has_neural_draft() const override { return a_->has_neural_draft(); }
    bool propose(std::span<const int32_t> history, std::span<int64_t> ids,
                 bool& offered, std::string& err) override {
        return drain(err) && a_->propose(history,ids,offered,err);
    }
    bool verify_history(std::span<const int64_t> ids, std::span<int64_t> predictions,
                        size_t& keep, std::vector<float>& scratch, std::string& err) override {
        if (!drain(err)) return false;
        if (ids.size() > kMaxVerifyRows && ids.size() <= verify_capacity() &&
            ids.size() % kMaxVerifyRows == 0 && predictions.size() == ids.size()) {
            // FIFO per-device default streams plus the relay's two pinned
            // slots let GPU A start tile j+1 while GPU B finishes tile j.
            // Do not read any ID back until the whole span is available.
            try {
                for (size_t j=0; j<ids.size(); j+=kMaxVerifyRows) {
                    const auto tile = ids.subspan(j,kMaxVerifyRows);
                    if (!a_->queue_history(tile,j,scratch,err) || !b_->queue_history(tile,j,scratch,err))
                        return false;
                }
                b_->collect_history(predictions);
                keep = muse_verified_prefix(ids,predictions);
                return a_->finish_history(ids.size(),keep,err) && b_->finish_history(ids.size(),keep,err);
            } catch (const std::exception& e) {
                err = e.what();
                return false;
            }
        }
        if (ids.empty() || ids.size()!=verify_width()) {
            err = "reset required before split verification";
            return false;
        }
        if (!a_->history_forward(ids,predictions,scratch,err) ||
            !b_->history_forward(ids,predictions,scratch,err)) return false;
        keep = muse_verified_prefix(ids,predictions);
        return a_->finish_history(ids.size(),keep,err) && b_->finish_history(ids.size(),keep,err);
    }
    int64_t position() const override { return a_->position(); }
    void reset() override {
        if (pending_.valid()) { pending_.wait(); pending_ = {}; }
        a_->reset();
        b_->reset();
    }
    bool prefill_step(int64_t token, std::vector<float>& logits, std::string& err) override {
        if (!advance(token, logits, err)) return false;
        if (!pipeline_) return b_->prefill_step(token, logits, err);
        try {
            pending_ = std::async(std::launch::async, [this, token, x = std::move(logits)]() mutable {
                std::string message;
                if (b_->prefill_step(token, x, message)) return std::string{};
                return message.empty() ? std::string("second GPU prefill failed") : message;
            });
            return true;
        } catch (const std::exception& e) { err = e.what(); return false; }
    }
    bool step_top1(int64_t token, std::vector<float>& x, int64_t& best, std::string& err) override {
        return advance(token, x, err) && b_->step_top1(token, x, best, err);
    }
    bool step(int64_t token, std::vector<float>& logits, std::string& err) override {
        return advance(token, logits, err) && b_->step(token, logits, err);
    }
};

}  // namespace

std::vector<CudaDevice> cuda_devices() {
    std::vector<CudaDevice> out;
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess) {
        cudaGetLastError();
        return out;
    }
    for (int i = 0; i < count; ++i) {
        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, i) != cudaSuccess) {
            cudaGetLastError();
            continue;
        }
        CudaDevice d;
        d.index = i;
        d.name = prop.name;
        d.pci_bus_id = pci_address(i);
        d.compute_major = prop.major;
        d.compute_minor = prop.minor;
        out.push_back(std::move(d));
    }
    return out;
}

std::string placement_table_for(const Config& cfg, const WeightSource& weights, int device,
                                const PlacementOptions& placement, std::string& err) {
    try {
        int count = 0;
        cuda_check(cudaGetDeviceCount(&count), "cudaGetDeviceCount");
        if (device < 0 || device >= count) {
            err = "CUDA device " + std::to_string(device) + " is not there (" + std::to_string(count) + " visible)";
            return {};
        }
        auto feet = footprints_of(cfg, weights);
        mark_overlay(feet,placement.overlay_layers);
        if (!placement.julietta_layer0.empty()) {
            if (cfg.g.n_embd != 6656 || (cfg.g.n_ff != 5120 && cfg.g.n_ff != 4992) || cfg.g.n_layers != 52 ||
                cfg.g.n_expert != 4 || cfg.g.n_expert_used != 4)
                throw std::runtime_error("Julietta requires the 52-layer Muse Q4_K or Q8_0 MoE-4 layout");
            account_julietta(feet, cfg.g.n_ff == 4992);
        }
        check_mapped_options(placement);
        if (!placement.host_map_embedding && placement.overlay_layers.empty())
            return placement_table(plan_matrix_placement(feet, budget_of(placement, device)));
        uint64_t pending_index = 0;
        if (!placement.qsa_path.empty()) {
            const auto* gate = std::getenv("STRATA_HP_LIGHTCONE");
            const auto per_layer = (640ull * 6656 + 256) * sizeof(float) +
                                   ((!gate || *gate != '0') ? sizeof(MuseCone) : 0);
            pending_index = 640ull * sizeof(float) *
                            std::max(int(Runner::kDefaultPrefillRows), requested_prefill_rows());
            for (int64_t l = 0; l < cfg.g.n_layers; ++l)
                if (full_attention_layer(cfg.g, l)) pending_index += per_layer;
        }
        const auto budget = budget_of(placement, device, pending_index);
        int64_t stage = 0;
        return placement_table(model_placement(feet, budget, placement, cfg, weights, device, true, stage));
    } catch (const std::exception& e) {
        err = e.what();
        return {};
    }
}

std::unique_ptr<Runner> make_cuda_model(const Config& cfg, const WeightSource& weights, int device, std::string& err,
                                        const PlacementOptions* placement, int second) {
    try {
        if (second >= 0) return std::make_unique<SplitRunner>(cfg, weights, device, second, placement);
        return std::make_unique<CudaModel>(cfg, weights, device, placement);
    } catch (const std::exception& e) {
        err = e.what();
        return nullptr;
    }
}

}  // namespace strata::muse_glimmer

#endif  // STRATA_HAVE_MUSE_GLIMMER_CUDA
