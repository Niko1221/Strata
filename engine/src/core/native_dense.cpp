#include "strata/core/native_dense.hpp"
#include "strata/core/act_sat.hpp"
#include "strata/core/dense_arena.hpp"
#include "strata/core/gfx11_extra.hpp"
#include "strata/core/run_manifest.hpp"
#include <cstdlib>
#include "strata/core/weights.hpp"
#include "strata/artifact/gguf_reader.hpp"
#include "strata/kernels/fused_gr.hpp"
#include "strata/kernels/gfx_arch.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/platform/memory.hpp"

#include <cuda_runtime.h>
#include <algorithm>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <limits>
#include <memory>
#include <set>
#include <cmath>
#include <cstring>
#include <map>
#include <mutex>
#include <thread>
#include <vector>

namespace strata::core {
namespace {
float read_gguf_scale_max(const strata::GgufFile& gguf, const strata::TensorInfo& sc) {
    if (sc.type != 0) return 0.0f;
    uint64_t n = 1;
    for (uint64_t d : sc.shape) n *= d;
    if (n == 0) return 0.0f;
    const float* p = (const float*) gguf.tensor_data(sc);
    float hi = 0.0f;
    for (uint64_t k = 0; k < n; ++k) hi = (std::max)(hi, p[k]);
    return (hi > 0.0f && std::isfinite(hi)) ? hi : 0.0f;
}
bool gguf_has_native_fp8_or_nvfp4(const strata::GgufFile& gguf) {
    for (const auto& t : gguf.tensors()) {
        if (t.type == 39 /* F8_E4M3 */ || t.type == 40 /* NVFP4 */) return true;
    }
    return false;
}
void free_dev_slots(std::atomic<float*> (&slots)[kActSatMaxDevices]) noexcept {
    int prev = 0;
    const bool have_dev = (cudaGetDevice(&prev) == cudaSuccess);
    for (int d = 0; d < kActSatMaxDevices; ++d) {
        if (float* p = slots[d].exchange(nullptr, std::memory_order_acq_rel)) {
            if (have_dev) {
                (void) cudaSetDevice(d);
                (void) cudaFree(p);
                (void) cudaSetDevice(prev);
            }
        }
    }
}
const float* get_or_upload_dev(const std::vector<float>& host, std::atomic<float*> (&slots)[kActSatMaxDevices],
                               std::mutex& mu) noexcept {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= kActSatMaxDevices) dev = 0;
    if (const float* cur = slots[dev].load(std::memory_order_acquire)) return cur;
    if (host.empty()) return nullptr;
    std::lock_guard<std::mutex> lk(mu);
    if (const float* cur = slots[dev].load(std::memory_order_acquire)) return cur;
    float* dptr = nullptr;
    const size_t bytes = host.size() * sizeof(float);
    if (cudaMalloc(&dptr, bytes) == cudaSuccess &&
        cudaMemcpy(dptr, host.data(), bytes, cudaMemcpyHostToDevice) == cudaSuccess) {
        slots[dev].store(dptr, std::memory_order_release);
    } else if (dptr != nullptr) {
        (void) cudaFree(dptr);
    }
    return slots[dev].load(std::memory_order_acquire);
}
}  // namespace

void act_sat_reset() noexcept {
    auto& st = act_sat_store();
    std::lock_guard<std::mutex> lk(st.mu);
    for (auto& lay : st.layers) {
        lay.gu_limit = 0.0f;
        lay.down_host.clear();
        lay.down_wscale_host.clear();
        free_dev_slots(lay.down_dev);
        free_dev_slots(lay.down_wscale_dev);
    }
    st.any.store(false, std::memory_order_release);
    st.native_skip.store(false, std::memory_order_release);
}

size_t act_sat_load_moe_from_gguf(const strata::GgufFile& gguf) {
    // Skip native FP8 (type 39) and native NVFP4 (type 40) GGUFs: FP8 uses `.input_scale` for FP8
    // scaling, and native NVFP4 packs `{s_gate, s_up, s_down}` at tail_off and applies them in-kernel.
    auto& st = act_sat_store();
    if (gguf_has_native_fp8_or_nvfp4(gguf)) {
        act_sat_reset();
        st.native_skip.store(true, std::memory_order_release);
        return 0;
    }
    if (st.native_skip.load(std::memory_order_acquire)) return 0;
    const bool sat_on = act_sat_enabled();
    std::lock_guard<std::mutex> lk(st.mu);
    constexpr uint64_t kMinExpertSlots = 512;   // safe broadcast floor for scalar (n == 1) tensors
    size_t loaded = 0;
    for (const auto& t : gguf.tensors()) {
        if (t.type != 0 || t.name.rfind("blk.", 0) != 0) continue;
        const size_t dot = t.name.find('.', 4);
        if (dot == std::string::npos) continue;
        const int l = std::atoi(t.name.c_str() + 4);
        if (l < 0 || l >= kActSatMaxLayers) continue;
        const std::string suffix = t.name.substr(dot + 1);
        if (sat_on && (suffix == "ffn_gate_exps.input_scale" || suffix == "ffn_up_exps.input_scale")) {
            const float hi = read_gguf_scale_max(gguf, t);
            if (hi > 0.0f) {
                st.layers[l].gu_limit = (std::max)(st.layers[l].gu_limit, 6.0f * 448.0f * hi);
                st.any.store(true, std::memory_order_release);
                ++loaded;
            }
        } else if (sat_on && suffix == "ffn_down_exps.input_scale") {
            uint64_t n = 1;
            for (uint64_t d : t.shape) n *= d;
            if (n == 0 || n > 4096) continue;
            const float* p = (const float*) gguf.tensor_data(t);
            const size_t alloc_n = (n == 1) ? (size_t) kMinExpertSlots : (size_t) n;
            std::vector<float> lims(alloc_n, 0.0f);
            bool any_pos = false;
            if (n == 1) {
                if (p[0] > 0.0f && std::isfinite(p[0])) {
                    std::fill(lims.begin(), lims.end(), 6.0f * 448.0f * p[0]);
                    any_pos = true;
                }
            } else {
                for (uint64_t k = 0; k < n; ++k) {
                    if (p[k] > 0.0f && std::isfinite(p[k])) {
                        lims[(size_t) k] = 6.0f * 448.0f * p[k];
                        any_pos = true;
                    }
                }
            }
            if (any_pos) {
                st.layers[l].down_host = std::move(lims);
                free_dev_slots(st.layers[l].down_dev);
                st.any.store(true, std::memory_order_release);
                ++loaded;
            }
        } else if (suffix == "ffn_down_exps.scale") {
            // Decoupled from STRATA_NVFP4_ACT_SAT: weight scaling is required even when act clamping is disabled.
            uint64_t n = 1;
            for (uint64_t d : t.shape) n *= d;
            if (n == 0 || n > 4096) continue;
            const float* p = (const float*) gguf.tensor_data(t);
            const size_t alloc_n = (n == 1) ? (size_t) kMinExpertSlots : (size_t) n;
            std::vector<float> ws(alloc_n, 1.0f);
            bool any_non1 = false;
            if (n == 1) {
                if (std::isfinite(p[0]) && p[0] != 0.0f && p[0] != 1.0f) {
                    std::fill(ws.begin(), ws.end(), p[0]);
                    any_non1 = true;
                }
            } else {
                for (uint64_t k = 0; k < n; ++k) {
                    if (std::isfinite(p[k]) && p[k] != 0.0f) {
                        ws[(size_t) k] = p[k];
                        if (p[k] != 1.0f) any_non1 = true;
                    }
                }
            }
            if (any_non1) {
                st.layers[l].down_wscale_host = std::move(ws);
                free_dev_slots(st.layers[l].down_wscale_dev);
                ++loaded;
            }
        }
    }
    return loaded;
}

const float* act_sat_layer_down_limits_dev(int layer) noexcept {
    auto& st = act_sat_store();
    if (!st.any.load(std::memory_order_acquire) || layer < 0 || layer >= kActSatMaxLayers) return nullptr;
    return get_or_upload_dev(st.layers[layer].down_host, st.layers[layer].down_dev, st.mu);
}

const float* act_sat_layer_down_wscales_dev(int layer) noexcept {
    auto& st = act_sat_store();
    if (layer < 0 || layer >= kActSatMaxLayers) return nullptr;
    return get_or_upload_dev(st.layers[layer].down_wscale_host, st.layers[layer].down_wscale_dev, st.mu);
}

void act_sat_warm_device() noexcept {
    for (int l = 0; l < kActSatMaxLayers; ++l) {
        (void) act_sat_layer_down_limits_dev(l);
        (void) act_sat_layer_down_wscales_dev(l);
    }
}

namespace {
// `load` makes one cudaMalloc per projection matrix, and the driver backs each call with 2 MiB granules
// (measured on the RTX 5060: 300 buffers of 6.73 MiB asked 2019 MiB and cost 2400).  So a stage's real
// footprint is the granule-rounded sum, not the payload sum.  This rule - a granule for every matrix of a
// MiB or more, the payload for the rest - prices the iq3_s pack's 300 matrices at 2255 MiB where they
// really take 2238 (+0.8%).  It over-prices, which is the safe side.  (Pricing every matrix at a granule is
// far worse, 2378 MiB: the driver packs the sub-MiB matrices into the slack of the rounded ones.)
constexpr uint64_t kAllocGranule = 2ull << 20;
constexpr uint64_t kSmallAlloc = 1ull << 20;
uint64_t alloc_bytes(uint64_t bytes) {
    return bytes < kSmallAlloc ? bytes : (bytes + kAllocGranule - 1) / kAllocGranule * kAllocGranule;
}
int g_layer_lb = -1, g_layer_le = -1;   // set_layer_range; -1: every layer
bool in_range(const std::string& name) {
    if (g_layer_lb < 0 || name.rfind("blk.", 0) != 0) return true;
    const int l = std::atoi(name.c_str() + 4);
    return l >= g_layer_lb && l < g_layer_le;
}
// S23 experiment (STRATA_HC_Q8=1): the hyper-connection projections' Q8_0 bytes for the verify read
bool hc_q8_env() {
    // STRATA_HC_Q8: 1 = on (the GGUF's own Q8_0 projections, or - a bf16 pack - a Q8_0 copy quantized at load); 0 = off;
    // unset / auto = on for gfx12 (RDNA4: the R9700 decode +2.5 to +4%, KL 0.0003-0.0010 over its noise floor) unless
    // STRATA_GFX12_DEFAULTS=0; also on for gfx1151 (Strix Halo, STRATA_HC_Q8=0 turns it off), off elsewhere
    static const bool on = [] {
        const char* v = std::getenv("STRATA_HC_Q8");
        if (v != nullptr && v[0] == '1') return true;
        if (v != nullptr && v[0] != '\0' && std::strcmp(v, "auto") != 0) return false;
#if defined(STRATA_USE_HIP)
        {   // Strix Halo (gfx1151): on by default (decode +9.5%, json/code/tool/chat/agent +7.9..+10.7%); the answers differ in
            // near-tie tokens by about the size of the engine's own CPU-vs-GPU expert rounding (docs/AMD_HIP.md);
            // STRATA_HC_Q8=0 keeps the bf16 read
            int dev1151 = 0;
            cudaDeviceProp p1151;
            const bool g1151 = cudaGetDevice(&dev1151) == cudaSuccess && cudaGetDeviceProperties(&p1151, dev1151) == cudaSuccess &&
                               strata::kernels::gfx_arch_is_gfx1151(p1151.gcnArchName);
            (void) cudaGetLastError();
            if (g1151) {
                std::fprintf(stderr, "strata: Strix Halo (gfx1151): 8-bit hyper-connection weights are on (decode about 9%% faster, "
                                     "answers can differ in near-tie tokens); STRATA_HC_Q8=0 keeps the bf16 read\n");
                return true;
            }
        }
        {   // Discrete RDNA3 (gfx1100 / gfx1101 / gfx1102): Q8_0 hyper-connection projections halve verify HC memory traffic
            if (!strata::core::gfx11_wmma_defaults_disabled(strata::qwen_defaults_026())) {
                int dev11 = 0;
                cudaDeviceProp p11;
                const bool g11 = cudaGetDevice(&dev11) == cudaSuccess && cudaGetDeviceProperties(&p11, dev11) == cudaSuccess &&
                                 !p11.integrated && strata::kernels::gfx_arch_is_discrete_rdna3(p11.gcnArchName);
                (void) cudaGetLastError();
                if (g11) {
                    std::fprintf(stderr, "strata: gfx11 (RDNA3): 8-bit hyper-connection weights are on (quantized at load, "
                                         "decode faster, answers can differ slightly); STRATA_HC_Q8=0 or STRATA_GFX11_DEFAULTS=0 keeps the bf16 read\n");
                    return true;
                }
            }
        }
        const char* d = std::getenv("STRATA_GFX12_DEFAULTS");
        if (d != nullptr && d[0] == '0') return false;
        int dev = 0;
        cudaDeviceProp p;
        const bool g12 = cudaGetDevice(&dev) == cudaSuccess && cudaGetDeviceProperties(&p, dev) == cudaSuccess &&
                         strata::kernels::gfx_arch_is_gfx12(p.gcnArchName);
        (void) cudaGetLastError();
        if (g12) std::fprintf(stderr, "strata: gfx12 (RDNA4): the hyper-connection projections are read as Q8_0 (quantized at load, "
                                      "decode faster, answers differ slightly); STRATA_HC_Q8=0 keeps the bf16 read\n");
        return g12;
#else
        return false;
#endif
    }();
    return on;
}
// STRATA_HC_Q8_ALL_STAGES=1: the Q8_0 hyper-connection rows of every layer are copied to every stage (the behaviour before #3559)
bool hc_q8_stage_local() {
    static const bool on = [] { const char* v = std::getenv("STRATA_HC_Q8_ALL_STAGES"); return !(v != nullptr && v[0] == '1'); }();
    return on;
}
// STRATA_HC_Q8_INJECT=1: the F32 inject rows get a Q8_0 copy too (S25)
bool hc_q8_inject_env() {
    static const bool on = [] { const char* v = std::getenv("STRATA_HC_Q8_INJECT"); return v && v[0] == '1'; }();
    return on;
}
bool hc_q8_name(const std::string& name) {
    if (name == "output_hc_down.weight" || name == "output_hc_up.weight") return true;   // S25: the final mixer too
    if (name.rfind("blk.", 0) != 0) return false;
    static const char* suffixes[] = {".hc_attn_down.weight", ".hc_attn_up.weight", ".hc_attn_inject.weight",
                                     ".hc_ffn_down.weight", ".hc_ffn_up.weight", ".hc_ffn_inject.weight"};
    for (const char* suffix : suffixes) if (name.ends_with(suffix)) return true;
    return false;
}
// S25: the GGUF keeps the inject rows as F32 - quantized here to Q8_0 (ggml's reference rounding) so the Q8_0 read
// covers every hc projection
uint16_t half_bits(float f) {
    uint32_t x;
    std::memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    int32_t e = (int32_t) ((x >> 23) & 0xff) - 127 + 15;
    uint32_t m = x & 0x7fffffu;
    if (e <= 0) {                                   // subnormal or zero
        if (e < -10) return (uint16_t) sign;
        m |= 0x800000u;
        const uint32_t shift = (uint32_t) (14 - e);
        uint32_t h = m >> shift;
        const uint32_t rem = m & ((1u << shift) - 1), half = 1u << (shift - 1);
        if (rem > half || (rem == half && (h & 1u))) ++h;
        return (uint16_t) (sign | h);
    }
    if (e >= 31) return (uint16_t) (sign | 0x7c00u);
    uint32_t h = ((uint32_t) e << 10) | (m >> 13);
    const uint32_t rem = m & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (h & 1u))) ++h;
    return (uint16_t) (sign | h);
}
std::vector<uint8_t> q8_0_of(const float* x, uint64_t n) {
    std::vector<uint8_t> out((size_t) (n / 32 * 34));
    for (uint64_t b = 0; b < n / 32; ++b) {
        float amax = 0.0f;
        for (int j = 0; j < 32; ++j) amax = (std::max)(amax, std::fabs(x[b * 32 + j]));
        const float d = amax / 127.0f, id = d != 0.0f ? 1.0f / d : 0.0f;
        uint8_t* o = out.data() + b * 34;
        const uint16_t hb = half_bits(d);
        std::memcpy(o, &hb, 2);
        for (int j = 0; j < 32; ++j) o[2 + j] = (uint8_t) (int8_t) std::lround(x[b * 32 + j] * id);
    }
    return out;
}
// A bf16 matrix (the pack file's values) as Q8_0, ggml's reference rounding; the blocks are independent, so a few threads
std::vector<uint8_t> q8_0_of_bf16(const uint16_t* x, uint64_t n) {
    std::vector<uint8_t> out((size_t) (n / 32 * 34));
    const uint64_t nb = n / 32;
    auto work = [&](uint64_t b0, uint64_t b1) {
        for (uint64_t b = b0; b < b1; ++b) {
            float v[32], amax = 0.0f;
            for (int j = 0; j < 32; ++j) {
                const uint32_t u = (uint32_t) x[b * 32 + j] << 16;
                std::memcpy(&v[j], &u, 4);
                amax = (std::max)(amax, std::fabs(v[j]));
            }
            const float d = amax / 127.0f, id = d != 0.0f ? 1.0f / d : 0.0f;
            uint8_t* o = out.data() + b * 34;
            const uint16_t hb = half_bits(d);
            std::memcpy(o, &hb, 2);
            for (int j = 0; j < 32; ++j) o[2 + j] = (uint8_t) (int8_t) std::lround(v[j] * id);
        }
    };
    const unsigned nt = (std::min)(8u, (std::max)(1u, std::thread::hardware_concurrency()));
    std::vector<std::thread> pool;
    for (unsigned i = 0; i < nt; ++i) pool.emplace_back(work, nb * i / nt, nb * (i + 1) / nt);
    for (auto& th : pool) th.join();
    return out;
}
bool eligible(const strata::TensorInfo& tensor, bool include_ple_key) {
    const auto& name = tensor.name;
    if (name.rfind("blk.", 0) != 0) return false;
    // Match the native PLE kernel: Q2_0, IQ3_XXS, IQ4_XS and Q8_0 (UD-Q4_K_XL). Other keys retain the packed BF16
    // fallback.
    if (name == "blk.1.ple_key.weight")
        return include_ple_key && (tensor.type == 42 || tensor.type == 18 || tensor.type == 23 || tensor.type == 8);
    static const char* suffixes[] = {".attn_qkv.weight", ".attn_gate.weight", ".ssm_out.weight",
        ".attn_q.weight", ".attn_k.weight", ".attn_v.weight", ".attn_output.weight",
        ".ffn_gate_shexp.weight", ".ffn_up_shexp.weight", ".ffn_down_shexp.weight",
        // Include the split MLA query and KV projection weights.
        ".attn_q_a.weight", ".attn_q_b.weight", ".attn_kv_a_mqa.weight",
        ".ffn_gate.weight", ".ffn_up.weight", ".ffn_down.weight",
        ".ffn_routed_down.weight", ".ffn_routed_up.weight",
        ".hc_attn_fn.weight", ".hc_ffn_fn.weight",
        ".indexer.attn_q_b.weight", ".indexer.attn_k.weight", ".indexer.proj.weight",
        ".indexer_compressor_gate.weight", ".indexer_compressor_value.weight",
        ".engram_kv.weight", ".nextn.eh_proj.weight"};
    for (const char* suffix : suffixes) if (name.ends_with(suffix)) return true;
    return false;
}
// #4741: a native-eligible projection a pack keeps unquantized (BF16, GGUF type 30; Heretic v2 IQ4_NL has its layer-0 attn_gate so)
// has no native kernel.  Its siblings are Q8_0, so it is served as Q8_0 made from the file's BF16 values (ggml's rounding), and
// the dispatchers that need a native projection find one.  The pack's BF16 copy stays where it is.
bool bf16_as_q8_0(const strata::TensorInfo& tensor, const WeightRef& ref) {
    return tensor.type == 30 && tensor.name != "blk.1.ple_key.weight" && tensor.shape.size() == 2 &&
           !ref.quantized() && ref.kind == WeightKind::Bf16InF32 &&
           ref.ne0 > 0 && ref.ne0 <= INT_MAX && ref.ne1 > 0 && ref.ne1 <= INT_MAX && ref.ne0 % 32 == 0 &&
           tensor.shape[0] == (uint64_t) ref.ne0 && tensor.shape[1] == (uint64_t) ref.ne1;
}
// The arena needs a second slice only when decode keeps a separate packed copy.
bool arena_packed_copy(const strata::TensorInfo& tensor, int n_in, int n_out) {
    return tensor.type == 8 && tensor.name != "blk.1.ple_key.weight" &&
           strata::kernels::native_q8_0_packed_enabled() &&
           !(strata::kernels::native_q8_0_inplace_enabled() &&
             strata::kernels::native_q8_0_inplace_eligible(n_in, n_out)) &&
           strata::kernels::native_q8_0_packed_eligible(n_in, n_out);
}
struct DeviceFree { void operator()(void* p) const { if (p) cudaFree(p); } };
using DevicePtr = std::unique_ptr<void, DeviceFree>;
struct Pending {
    WeightRef* ref;
    int type;
    uint64_t bytes;
    void* data_ptr;
    DevicePtr data;
    void* packed_ptr;
    DevicePtr packed;   // STRATA_Q8_PACKED=1 copy, or null
    bool inplace_packed = false;
};
}

bool NativeDense::served_names(const std::vector<std::string>& shards, bool include_ple_key,
                               std::set<std::string>& out, std::string& err) {
    try {
        for (const auto& path : shards) {
            strata::GgufFile gguf(path);
            for (const auto& tensor : gguf.tensors())
                if (eligible(tensor, include_ple_key) && strata::kernels::native_mmvq_supported(tensor.type) &&
                    tensor.shape.size() == 2)
                    out.insert(tensor.name);
        }
        return true;
    } catch (const std::exception& error) {
        err = std::string("native dense: ") + error.what();
        return false;
    }
}

void NativeDense::set_layer_range(int lb, int le) { g_layer_lb = lb; g_layer_le = le; }
// The byte walk `load` does for the layers [lb, le), without the allocations: the same filters in the same order,
// reading the GGUF headers and the canonical table without loading weights. A later stage's projections are not
// on the card when the split search prices that stage. Match the arena plan when enabled, otherwise keep the
// per-matrix price (#1238). A repeated name is skipped rather than refused (`load` refuses it).
bool NativeDense::weight_bytes_for(const std::vector<std::string>& shards, WeightTable& table, bool include_ple_key,
                                   int64_t lb, int64_t le, uint64_t& out, std::string& err) {
    out = 0;
    try {
        std::set<std::string> seen, hc_seen;
        const bool arena_on = dense_arena_enabled(std::getenv("STRATA_NATIVE_DENSE_ARENA"));
        auto price_matrix = [&](uint64_t sz) -> uint64_t {
            return arena_on ? dense_arena_align_up(sz) : alloc_bytes(sz);
        };
        uint64_t total = 0;
        auto in_stage = [&](const std::string& name) {   // a blk.<l>. tensor of layers [lb, le); the rest belongs to every stage
            if (name.rfind("blk.", 0) != 0) return true;
            const long l = std::strtol(name.c_str() + 4, nullptr, 10);
            return l >= lb && l < le;
        };
        for (const auto& path : shards) {
            strata::GgufFile gguf(path);
            for (const auto& tensor : gguf.tensors()) {
                // STRATA_HC_Q8: `load` copies the GGUF's Q8_0 hyper-connection rows of its layers (and the final mixer's)
                // to the card, one cudaMalloc each, and the pack's bf16 rows get a Q8_0 copy below: priced as `load` makes them
                if (hc_q8_env() && hc_q8_name(tensor.name) && tensor.shape.size() == 2) {
                    const bool f32_inject = hc_q8_inject_env() && tensor.type == 0 && tensor.name.ends_with("_inject.weight");
                    if ((tensor.type == 8 || f32_inject) && (!hc_q8_stage_local() || in_stage(tensor.name)) &&
                        hc_seen.insert(tensor.name).second) {
                        const auto found = table.table_.find(tensor.name);
                        if (found != table.table_.end() && found->second.ne0 % 32 == 0 &&
                            tensor.shape[0] == (uint64_t) found->second.ne0 && tensor.shape[1] == (uint64_t) found->second.ne1)
                            total += price_matrix((uint64_t) found->second.ne0 / 32 * 34 * (uint64_t) found->second.ne1);
                    }
                }
                if (!eligible(tensor, include_ple_key)) continue;
                if (tensor.name.rfind("blk.", 0) == 0 && tensor.name.find("ple") == std::string::npos) {   // `load` takes the PLE key on every stage
                    const long l = std::strtol(tensor.name.c_str() + 4, nullptr, 10);
                    if (l < lb || l >= le) continue;
                }
                if (!seen.insert(tensor.name).second) continue;
                auto found = table.table_.find(tensor.name);
                if (found == table.table_.end()) {
                    err = "native dense: tensor absent from canonical table: " + tensor.name;
                    return false;
                }
                const auto& ref = found->second;
                if (bf16_as_q8_0(tensor, ref)) {   // #4741
                    total += price_matrix((uint64_t) ref.ne0 / 32 * 34 * (uint64_t) ref.ne1);
                    continue;
                }
                if (!strata::kernels::native_mmvq_supported(tensor.type)) continue;
                if (tensor.name == "blk.1.ple_key.weight" && !ref.quantized()) continue;
                if (!ref.quantized() || tensor.shape.size() != 2 ||
                    ref.ne0 <= 0 || ref.ne0 > INT_MAX || ref.ne1 <= 0 || ref.ne1 > INT_MAX ||
                    tensor.shape[0] != (uint64_t) ref.ne0 || tensor.shape[1] != (uint64_t) ref.ne1) {
                    err = "native dense: incompatible matrix " + tensor.name;
                    return false;
                }
                const auto bytes = strata::kernels::native_mmvq_weight_bytes(tensor.type, (int) ref.ne0, (int) ref.ne1);
                total += price_matrix(bytes);
                if (arena_on && arena_packed_copy(tensor, (int) ref.ne0, (int) ref.ne1))
                    total += price_matrix(bytes);
            }
        }
        if (hc_q8_env())   // a bf16 pack: `load` quantizes the layers' down / up projections that the GGUF does not carry as Q8_0
            for (const auto& [name, ref] : table.table_) {
                if (name.rfind("blk.", 0) != 0 || !in_stage(name) || !hc_q8_name(name) || hc_seen.count(name) ||
                    !(name.ends_with("_down.weight") || name.ends_with("_up.weight")))
                    continue;
                if (ref.ne0 % 32 == 0 && ref.elements == ref.ne0 * ref.ne1) total += price_matrix((uint64_t) ref.elements / 32 * 34);
            }
        out = arena_on ? dense_arena_granule_bytes(total) : total;
        return true;
    } catch (const std::exception& error) {
        err = std::string("native dense: ") + error.what();
        return false;
    }
}
bool NativeDense::keep_unquantized_ple_key(const std::string& pack_dir, std::set<std::string>& skip,
                                           std::string& err) {
    const std::string key = "blk.1.ple_key.weight";
    if (!skip.count(key)) return true;
    int code_bits = -1;
    if (!WeightTable::index_code_bits(pack_dir, key, code_bits, err)) return false;
    if (code_bits == 0) skip.erase(key);
    return true;
}

// STRATA_HC_Q8 without a bf16 copy: the two dequantization scratches (one bf16 matrix each) of `hc_bf16_view`, per device,
// allocated by `load` - never on first use, so a graph capture cannot meet the allocation
static void* g_hc_scratch[64][2][2] = {};     // [device][class][slot]
static cudaEvent_t g_hc_ev[64][2] = {};        // [device][slot]: the prompt path's last reader of the slot
static bool g_hc_ev_set[64][2] = {};

NativeDense::~NativeDense() {
    release();
}

void NativeDense::release() {
    // what the destructor always did first: no HC scratch pointer and no packed-Q8 registry key may outlive the memory
    for (auto& dev : g_hc_scratch)
        for (auto& cl : dev)
            for (void*& b : cl)
                if (b != nullptr && std::find(weights_.begin(), weights_.end(), b) != weights_.end()) b = nullptr;
    for (const void* p : packed_keys_) strata::kernels::native_q8_0_packed_unregister(p);
    for (const void* p : hc_soa_keys_) strata::kernels::fused_gr_hc_soa128_unregister(p);
    if (scratch_) cudaFree(scratch_);
    for (void* p : weights_) cudaFree(p);
    scratch_ = nullptr;
    weights_.clear();
    packed_keys_.clear();
    hc_soa_keys_.clear();
    layer_bytes_.clear();
    bytes_ = 0;
    tensor_count_ = 0;
}

uint64_t NativeDense::bytes_in(int64_t lo, int64_t hi) const {
    uint64_t n = 0;
    for (int64_t l = std::max<int64_t>(lo, 0); l < hi && l < (int64_t) layer_bytes_.size(); ++l) n += layer_bytes_[(size_t) l];
    return n;
}

bool NativeDense::load(const std::vector<std::string>& shards, WeightTable& table, std::string& err,
                       bool include_ple_key, int64_t layer_lo, int64_t layer_hi) {
    auto outside = [&](const std::string& name) {   // a blk.<l>. tensor of another stage's layers
        if (layer_hi < 0 || name.rfind("blk.", 0) != 0) return false;
        const long l = std::strtol(name.c_str() + 4, nullptr, 10);
        return l < layer_lo || l >= layer_hi;
    };
    auto layer_of = [&](const std::string& name) -> int64_t {   // the layer of a blk.<l>. tensor, -1 otherwise
        if (name.rfind("blk.", 0) != 0) return -1;
        return std::strtoll(name.c_str() + 4, nullptr, 10);
    };
    if (scratch_ || !weights_.empty()) { err = "native dense: already loaded"; return false; }
    if (shards.empty()) { err = "native dense: at least one GGUF shard is required"; return false; }
    if (layer_lo <= 0 && g_layer_lb <= 0) act_sat_reset();
    try {
        std::vector<Pending> pending;
        std::set<std::string> seen;
        int max_in = 0;
        uint64_t total = 0, hc_q8_bytes = 0, allocated = 0, hc_q8_skipped_bytes = 0, hc_q8_skipped = 0;
        size_t hc_q8_count = 0;
        std::vector<uint64_t> per_layer;
        uint64_t split_count = 0, split_tensors = 0;
        std::set<uint64_t> split_numbers;
        bool have_architecture = false;
        const bool arena_on = dense_arena_enabled(std::getenv("STRATA_NATIVE_DENSE_ARENA"));
        DenseArena arena;
        DevicePtr arena_own;
        if (arena_on) {
            std::set<std::string> p_seen, p_hc_seen;
            for (const auto& path : shards) {
                strata::GgufFile gguf(path);
                for (const auto& tensor : gguf.tensors()) {
                    if (eligible(tensor, include_ple_key) && !outside(tensor.name) &&
                        (in_range(tensor.name) || tensor.name.find("ple") != std::string::npos) &&
                        p_seen.insert(tensor.name).second) {
                        auto found = table.table_.find(tensor.name);
                        if (found != table.table_.end()) {
                            const auto& ref = found->second;
                            if (bf16_as_q8_0(tensor, ref)) {
                                const uint64_t q8b = (uint64_t) ref.ne0 / 32 * 34 * (uint64_t) ref.ne1;
                                if (!arena.plan_add(q8b)) { err = "native dense arena overflow"; return false; }
                            } else if (strata::kernels::native_mmvq_supported(tensor.type) &&
                                       !(tensor.name == "blk.1.ple_key.weight" && !ref.quantized()) &&
                                       ref.quantized() && tensor.shape.size() == 2 &&
                                       ref.ne0 > 0 && ref.ne0 <= INT_MAX && ref.ne1 > 0 && ref.ne1 <= INT_MAX &&
                                       tensor.shape[0] == (uint64_t) ref.ne0 && tensor.shape[1] == (uint64_t) ref.ne1) {
                                const uint64_t mb = strata::kernels::native_mmvq_weight_bytes(tensor.type, (int) ref.ne0, (int) ref.ne1);
                                if (!arena.plan_add(mb)) { err = "native dense arena overflow"; return false; }
                                if (arena_packed_copy(tensor, (int) ref.ne0, (int) ref.ne1)) {
                                    if (!arena.plan_add(mb)) { err = "native dense arena overflow"; return false; }
                                }
                            }
                        }
                    }
                    if (hc_q8_env() && hc_q8_name(tensor.name) && tensor.shape.size() == 2) {
                        const bool f32_inj = hc_q8_inject_env() && tensor.type == 0 && tensor.name.ends_with("_inject.weight");
                        if ((tensor.type == 8 || f32_inj) && (!hc_q8_stage_local() || in_range(tensor.name)) &&
                            p_hc_seen.insert(tensor.name).second) {
                            auto found = table.table_.find(tensor.name);
                            if (found != table.table_.end() && found->second.ne0 % 32 == 0 &&
                                tensor.shape[0] == (uint64_t) found->second.ne0 && tensor.shape[1] == (uint64_t) found->second.ne1) {
                                const uint64_t hb = (uint64_t) found->second.ne0 / 32 * 34 * (uint64_t) found->second.ne1;
                                if (!arena.plan_add(hb)) { err = "native dense arena overflow"; return false; }
                            }
                        }
                    }
                }
            }
            if (hc_q8_env()) {
                for (const auto& [name, ref] : table.table_) {
                    if (ref.q8_scale != nullptr || ref.hc_q8 != nullptr || name.rfind("blk.", 0) != 0 || !in_range(name) ||
                        !hc_q8_name(name) || p_hc_seen.count(name) ||
                        !(name.ends_with("_down.weight") || name.ends_with("_up.weight")))
                        continue;
                    if (ref.data == nullptr && ref.resident) continue;
                    if (ref.ne0 % 32 == 0 && ref.elements == ref.ne0 * ref.ne1) {
                        const uint64_t hb = (uint64_t) ref.elements / 32 * 34;
                        if (!arena.plan_add(hb)) { err = "native dense arena overflow"; return false; }
                    }
                }
            }
            if (arena.cap > 0) {
                size_t fb0 = 0, tb0 = 0, fb1 = 0, tb1 = 0;
                (void) cudaMemGetInfo(&fb0, &tb0);
                void* raw = nullptr;
                const auto st = cudaMalloc(&raw, arena.cap);
                if (st != cudaSuccess) {
                    err = std::string("native dense arena alloc: ") + cudaGetErrorString(st);
                    return false;
                }
                arena_own.reset(raw);
                arena.bind(raw);
                (void) cudaMemGetInfo(&fb1, &tb1);
                const double drop_mib = fb0 > fb1 ? (double) (fb0 - fb1) / 1048576.0 : 0.0;
                std::fprintf(stderr, "native dense: STRATA_NATIVE_DENSE_ARENA=1: %llu matrices packed into 1 arena "
                                     "(%.1f MiB slab, %.1f MiB actual free drop)\n",
                             (unsigned long long) arena.count, (double) arena.cap / 1048576.0, drop_mib);
            }
        }
        auto alloc_weight = [&](uint64_t n, void*& out_ptr, DevicePtr& own) -> cudaError_t {
            if (arena_on && arena.base != nullptr) {
                out_ptr = arena.carve(n);
                own.reset();
                return out_ptr != nullptr ? cudaSuccess : cudaErrorMemoryAllocation;
            }
            void* raw = nullptr;
            const auto st = cudaMalloc(&raw, n);
            if (st == cudaSuccess) {
                own.reset(raw);
                out_ptr = raw;
            }
            return st;
        };
        for (const auto& path : shards) {
            strata::GgufFile gguf(path);
            const auto* count = gguf.get("split.count");
            const auto* number = gguf.get("split.no");
            const auto* tensors = gguf.get("split.tensors.count");
            if (gguf.get("general.architecture") && (!number || number->u == 0)) {
                // splitter may copy general.architecture into every shard (Huihui abliterated re-split)
                // Validate that the file can be read before selecting the execution backend.
                err = strata::check_architecture(gguf);
                if (!err.empty()) return false;
                have_architecture = true;
                if (count && number && tensors && number->u == 0 && count->u > 1) {
                    split_count = count->u;
                    split_tensors = tensors->u;
                }
            } else if (!have_architecture || !split_count || !count || !number || !tensors ||
                       count->u != split_count || number->u == 0 || number->u >= split_count ||
                       tensors->u != split_tensors) {
                err = "native dense: additional shard must match the architecture-validated first shard's split metadata";
                return false;
            }
            if (number && !split_numbers.insert(number->u).second) {
                err = "native dense: duplicate split shard number"; return false;
            }
            std::vector<uint64_t> offsets;
            for (const auto& tensor : gguf.tensors()) offsets.push_back(tensor.offset);
            std::sort(offsets.begin(), offsets.end());
            if (std::adjacent_find(offsets.begin(), offsets.end()) != offsets.end()) {
                err = "native dense: tensor payload offsets overlap"; return false;
            }
            // Validate every directory span, including tensors we do not upload:
            // an ignored tensor must not overlap the native matrix that follows it.
            const uint64_t payload = gguf.file_size() - gguf.data_start();
            for (const auto& tensor : gguf.tensors()) {
                int block_elements = 0, block_bytes = 0;
                uint64_t elements = 1;
                if (tensor.shape.empty() || !strata::block_geometry(tensor.type, block_elements, block_bytes) ||
                    tensor.shape[0] % (uint64_t) block_elements != 0) {
                    err = "native dense: invalid block geometry " + tensor.name; return false;
                }
                for (uint64_t dimension : tensor.shape) {
                    if (!dimension || elements > (std::numeric_limits<uint64_t>::max)() / dimension) {
                        err = "native dense: invalid tensor extent " + tensor.name; return false;
                    }
                    elements *= dimension;
                }
                const uint64_t blocks = elements / (uint64_t) block_elements;
                if (blocks > (std::numeric_limits<uint64_t>::max)() / (uint64_t) block_bytes) {
                    err = "native dense: tensor byte count overflow " + tensor.name; return false;
                }
                const uint64_t bytes = blocks * (uint64_t) block_bytes;
                if (tensor.offset > payload || bytes > payload - tensor.offset) {
                    err = "native dense: truncated payload " + tensor.name; return false;
                }
                const auto next = std::upper_bound(offsets.begin(), offsets.end(), tensor.offset);
                if (next != offsets.end() && bytes > *next - tensor.offset) {
                    err = "native dense: overlapping payload " + tensor.name; return false;
                }
                // the uploads below read these: ask for them now so the reads overlap
                if (eligible(tensor, include_ple_key) && !outside(tensor.name) &&
                    strata::kernels::native_mmvq_supported(tensor.type))
                    strata::platform::advise_willneed(gguf.tensor_data(tensor), bytes);
            }
            // Load NVFP4 W4A4 routed-MoE activation saturation limits and ffn_down_exps.scale
            const bool native_fp8_or_nvfp4 = gguf_has_native_fp8_or_nvfp4(gguf);
            (void) act_sat_load_moe_from_gguf(gguf);
            size_t dense_sat_loaded = 0;
            for (const auto& tensor : gguf.tensors()) {
                if (!eligible(tensor, include_ple_key) || outside(tensor.name)) continue;
                if (!in_range(tensor.name) && tensor.name.find("ple") == std::string::npos) continue;
                if (!seen.insert(tensor.name).second) {
                    err = "native dense: duplicate tensor " + tensor.name; return false;
                }
                auto found = table.table_.find(tensor.name);
                if (found == table.table_.end()) {
                    err = "native dense: tensor absent from canonical table: " + tensor.name; return false;
                }
                auto& ref = found->second;
                if (ref.native_data) { err = "native dense: override already attached"; return false; }
                if (!native_fp8_or_nvfp4 && act_sat_enabled()) {
                    if (const auto* sc = gguf.find_input_scale_for(tensor.name); sc != nullptr) {
                        const float hi = read_gguf_scale_max(gguf, *sc);
                        if (hi > 0.0f) {
                            ref.act_limit = 6.0f * 448.0f * hi;
                            act_sat_store().any = true;
                            ++dense_sat_loaded;
                        }
                    }
                }
                if (bf16_as_q8_0(tensor, ref)) {   // #4741: a BF16 projection of the pack, served as Q8_0
                    const uint64_t n = (uint64_t) ref.ne0 * (uint64_t) ref.ne1;
                    const std::vector<uint8_t> q8 = q8_0_of_bf16((const uint16_t*) gguf.tensor_data(tensor), n);
                    void* data_ptr = nullptr;
                    DevicePtr data;
                    auto status = alloc_weight(q8.size(), data_ptr, data);
                    if (status == cudaSuccess) status = cudaMemcpy(data_ptr, q8.data(), q8.size(), cudaMemcpyHostToDevice);
                    if (status != cudaSuccess) {
                        err = "native dense upload " + tensor.name + ": " + cudaGetErrorString(status); return false;
                    }
                    max_in = (std::max)(max_in, (int) ref.ne0);
                    total += q8.size();
                    allocated += arena_on ? dense_arena_align_up(q8.size()) : alloc_bytes(q8.size());
                    std::fprintf(stderr, "native dense: %s is BF16 in the file: served as Q8_0 like its siblings (#4741)\n",
                                 tensor.name.c_str());
                    pending.push_back(Pending{&ref, 8, (uint64_t) q8.size(), data_ptr, std::move(data), nullptr, DevicePtr()});
                    continue;
                }
                if (!strata::kernels::native_mmvq_supported(tensor.type)) continue;
                // #326: the pack keeps an unquantized (--compat-bf16) key, which the PLE reads from the arena
                if (tensor.name == "blk.1.ple_key.weight" && !ref.quantized()) continue;
                if (!ref.quantized() || tensor.shape.size() != 2 ||
                    ref.ne0 <= 0 || ref.ne0 > INT_MAX || ref.ne1 <= 0 || ref.ne1 > INT_MAX ||
                    tensor.shape[0] != (uint64_t) ref.ne0 || tensor.shape[1] != (uint64_t) ref.ne1) {
                    err = "native dense: incompatible matrix " + tensor.name; return false;
                }
                const auto bytes = strata::kernels::native_mmvq_weight_bytes(
                    tensor.type, (int) ref.ne0, (int) ref.ne1);
                const bool do_inplace = tensor.type == 8 && tensor.name != "blk.1.ple_key.weight" &&
                                        strata::kernels::native_q8_0_inplace_enabled() &&
                                        strata::kernels::native_q8_0_inplace_eligible((int) ref.ne0, (int) ref.ne1);
                void* data_ptr = nullptr;
                DevicePtr data;
                auto status = alloc_weight(bytes, data_ptr, data);
                if (status == cudaSuccess) {
                    if (do_inplace) {
                        std::vector<uint8_t> host(bytes);
                        strata::kernels::native_q8_0_pack_host(gguf.tensor_data(tensor), host.data(), (int) ref.ne0,
                                                               (int) ref.ne1);
                        status = cudaMemcpy(data_ptr, host.data(), bytes, cudaMemcpyHostToDevice);
                    } else {
                        status = cudaMemcpy(data_ptr, gguf.tensor_data(tensor), bytes, cudaMemcpyHostToDevice);
                    }
                }
                if (status != cudaSuccess) {
                    err = "native dense upload " + tensor.name + ": " + cudaGetErrorString(status); return false;
                }
                max_in = (std::max)(max_in, (int) ref.ne0);
                total += bytes;
                allocated += arena_on ? dense_arena_align_up(bytes) : alloc_bytes(bytes);
                {
                    const int64_t layer = layer_of(tensor.name);
                    if (layer >= 0) {
                        if (per_layer.size() <= (size_t) layer) per_layer.resize((size_t) layer + 1, 0);
                        per_layer[(size_t) layer] += bytes;
                    }
                }
                // STRATA_Q8_PACKED=1: a second, packed copy of an eligible Q8_0 matrix for the decode MMVQ (the GGUF
                // copy stays: the prompt path's GEMMs read it).
                void* packed_ptr = nullptr;
                // (act_limit already populated above if `.input_scale` is present)
                DevicePtr packed;
                if (!do_inplace && tensor.type == 8 && tensor.name != "blk.1.ple_key.weight" &&   // the PLE has its own kernel
                    strata::kernels::native_q8_0_packed_enabled() &&
                    strata::kernels::native_q8_0_packed_eligible((int) ref.ne0, (int) ref.ne1)) {
                    std::vector<uint8_t> host(bytes);
                    strata::kernels::native_q8_0_pack_host(gguf.tensor_data(tensor), host.data(), (int) ref.ne0,
                                                           (int) ref.ne1);
                    auto packed_status = alloc_weight(bytes, packed_ptr, packed);
                    if (packed_status == cudaSuccess)
                        packed_status = cudaMemcpy(packed_ptr, host.data(), bytes, cudaMemcpyHostToDevice);
                    if (packed_status != cudaSuccess) {
                        err = "native dense packed upload " + tensor.name + ": " + cudaGetErrorString(packed_status);
                        return false;
                    }
                }
                if (strata::core::manifest::enabled()) {   // STRATA_MANIFEST: the dense formats as held, and the packed copies
                    strata::core::manifest::instance().tensors("dense", strata::gguf_type_name((uint32_t) tensor.type), 1, bytes);
                    if (packed_ptr) strata::core::manifest::instance().tensors("dense_packed_copy", "Q8_0", 1, bytes);
                }
                pending.push_back(Pending{&ref, (int) tensor.type, bytes, data_ptr, std::move(data), packed_ptr, std::move(packed), do_inplace});
            }
            if (strata::core::manifest::enabled()) {
                const char* v = std::getenv("STRATA_HC_Q8");
                strata::core::manifest::instance().path("dense", "hc_q8", hc_q8_env(),
                    hc_q8_env() ? (v != nullptr && v[0] == '1' ? "STRATA_HC_Q8=1" : "architecture default (gfx12 / gfx1151 HIP)")
                                : (v != nullptr && v[0] != '\0' && std::strcmp(v, "auto") != 0 ? "STRATA_HC_Q8 turned it off"
                                                                                               : "off by default on this backend"));
            }
            if (hc_q8_env())
                for (const auto& tensor : gguf.tensors()) {
                    // S25: the F32 inject rows hold BF16-exact values: the read takes the pack's BF16 rows unless
                    // STRATA_HC_Q8_INJECT=1 asks for a Q8_0 copy
                    const bool f32_inject = hc_q8_inject_env() && tensor.type == 0 && tensor.name.ends_with("_inject.weight");
                    if ((tensor.type != 8 && !f32_inject) || !hc_q8_name(tensor.name) || tensor.shape.size() != 2) continue;
                    // a trimmed layer split: another stage's layers are never read here, so their rows are not copied (the upload
                    // loop above and the bf16 pack path below already filter this way; PR #3559, havok2-htwo).
                    // STRATA_HC_Q8_ALL_STAGES=1 copies them as before.
                    if (hc_q8_stage_local() && (outside(tensor.name) || !in_range(tensor.name))) {
                        hc_q8_skipped_bytes += (uint64_t) tensor.shape[0] / 32 * 34 * (uint64_t) tensor.shape[1];
                        ++hc_q8_skipped;
                        continue;
                    }
                    auto found = table.table_.find(tensor.name);
                    if (found == table.table_.end() || found->second.hc_q8 != nullptr) continue;
                    auto& ref = found->second;
                    if (tensor.shape[0] != (uint64_t) ref.ne0 || tensor.shape[1] != (uint64_t) ref.ne1 || ref.ne0 % 32 != 0) {
                        err = "native dense (STRATA_HC_Q8): incompatible matrix " + tensor.name; return false;
                    }
                    const uint64_t bytes = (uint64_t) ref.ne0 / 32 * 34 * (uint64_t) ref.ne1;
                    void* p = nullptr;
                    std::vector<uint8_t> q8;
                    if (f32_inject) q8 = q8_0_of((const float*) gguf.tensor_data(tensor), (uint64_t) ref.ne0 * (uint64_t) ref.ne1);
                    DevicePtr hc_own;
                    if (alloc_weight(bytes, p, hc_own) != cudaSuccess ||
                        cudaMemcpy(p, f32_inject ? (const void*) q8.data() : gguf.tensor_data(tensor), bytes,
                                   cudaMemcpyHostToDevice) != cudaSuccess) {
                        err = "native dense (STRATA_HC_Q8) upload " + tensor.name; return false;
                    }
                    ref.hc_q8 = p;
                    if (hc_own) weights_.push_back(hc_own.release());
                    hc_q8_bytes += bytes;
                    ++hc_q8_count;
                    allocated += arena_on ? dense_arena_align_up(bytes) : alloc_bytes(bytes);
                    strata::core::manifest::instance().tensors("dense_hc_q8_copy", f32_inject ? "F32->Q8_0" : "Q8_0", 1, bytes);
                }
        }
        if (hc_q8_env()) {
            // a bf16 pack stores no Q8_0 copy: quantize the layers' down / up projections. A row the arena kept
            // (--keep-canonical, a layer split) is quantized on the GPU from the arena's bf16; a skipped row (the
            // single-GPU default: add_hc_skip) from the pack file on the host, and has no bf16 copy at all. The
            // inject rows stay bf16 (82 KB), the final mixer stays bf16 (it runs once a window).
            uint64_t made = 0;
            for (auto& [name, ref] : table.table_) {
                if (ref.q8_scale != nullptr || ref.hc_q8 != nullptr || name.rfind("blk.", 0) != 0 || !in_range(name) ||
                    !hc_q8_name(name) || !(name.ends_with("_down.weight") || name.ends_with("_up.weight"))) continue;
                const bool skipped = ref.data == nullptr;
                if (skipped && ref.resident) continue;
                if (ref.ne0 % 32 != 0 || ref.elements != ref.ne0 * ref.ne1 || (!skipped && ref.bytes != (uint64_t) ref.elements * 2)) {
                    err = "native dense (STRATA_HC_Q8): " + name + " is not a bf16 matrix"; return false;
                }
                const uint64_t nb = (uint64_t) ref.elements / 32, bytes = nb * 34;
                void* p = nullptr;
                DevicePtr hc_own;
                if (alloc_weight(bytes, p, hc_own) != cudaSuccess) { err = "native dense (STRATA_HC_Q8) alloc " + name; return false; }
                if (hc_own) weights_.push_back(hc_own.release());
                if (skipped) {
                    std::vector<uint16_t> host;
                    if (!table.read_bf16_host(name, host, err)) return false;
                    const std::vector<uint8_t> q8 = q8_0_of_bf16(host.data(), (uint64_t) host.size());
                    if (cudaMemcpy(p, q8.data(), bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
                        err = "native dense (STRATA_HC_Q8) upload " + name; return false;
                    }
                } else {
                    strata::kernels::fused_gr_quantize_q8_0((const uint16_t*) ref.data, (uint8_t*) p, (int64_t) nb, nullptr);
                }
                ref.hc_q8 = p;
                hc_q8_bytes += bytes;
                ++hc_q8_count;
                allocated += arena_on ? dense_arena_align_up(bytes) : alloc_bytes(bytes);
                ++made;
            }
            if (made && (cudaGetLastError() != cudaSuccess || cudaDeviceSynchronize() != cudaSuccess)) {
                err = "native dense (STRATA_HC_Q8): quantizing the projections failed"; return false;
            }
        }
        if (hc_q8_env() && strata::kernels::fused_gr_hc_soa128_enabled()) {
            size_t soa_repacked = 0;
            for (auto& [name, ref] : table.table_) {
                if (ref.hc_q8 == nullptr || name.rfind("blk.", 0) != 0 || !hc_q8_name(name)) continue;
                const bool is_down = name.ends_with("_down.weight");
                const bool is_up = name.ends_with("_up.weight");
                if (!is_down && !is_up) continue;
                // A pair must share one layout. Earlier in-place writes cannot fall back to AoS.
                if (!strata::kernels::fused_gr_hc_soa128_repack_inplace((uint8_t*) ref.hc_q8, ref.ne0, ref.ne1, is_up, nullptr)) {
                    err = "native dense (STRATA_HC_SOA128): failed to repack " + name;
                    return false;
                }
                hc_soa_keys_.push_back(ref.hc_q8);
                ++soa_repacked;
            }
            if (soa_repacked > 0) {
                std::fprintf(stderr, "strata: STRATA_HC_SOA128=1: repacked %zu HC Q8_0 matrices in-place (+0.0 MiB VRAM)\n",
                             soa_repacked);
            }
        }
        if (hc_q8_env()) {   // the scratches of hc_bf16_view (rows without a bf16 copy), here and not on first use
            uint64_t elems = 0;
            for (const auto& [name, ref] : table.table_)
                if (ref.hc_q8 != nullptr && ref.data == nullptr) elems = (std::max)(elems, (uint64_t) ref.elements);
            int dev = 0;
            if (elems != 0 && cudaGetDevice(&dev) == cudaSuccess && dev >= 0 && dev < 64 && g_hc_scratch[dev][0][0] == nullptr) {
                for (int c = 0; c < 2; ++c)
                    for (int i = 0; i < 2; ++i) {
                        void* b = nullptr;
                        if (cudaMalloc(&b, (size_t) elems * 2) != cudaSuccess) { err = "native dense (STRATA_HC_Q8): scratch alloc"; return false; }
                        weights_.push_back(b);
                        g_hc_scratch[dev][c][i] = b;
                    }
                for (int i = 0; i < 2; ++i)
                    if (g_hc_ev[dev][i] == nullptr && cudaEventCreateWithFlags(&g_hc_ev[dev][i], cudaEventDisableTiming) != cudaSuccess) {
                        err = "native dense (STRATA_HC_Q8): scratch event"; return false;
                    }
            }
        }
        if (pending.empty()) { err = "native dense: no supported GDN/QSA matrices in supplied shards"; return false; }
        void* allocation = nullptr;
        const auto status = cudaMalloc(&allocation, strata::kernels::native_q8_1_bytes(max_in));
        DevicePtr scratch(allocation);
        if (status != cudaSuccess) { err = std::string("native dense scratch: ") + cudaGetErrorString(status); return false; }        // All checks and allocations finish before publishing any reference.
        if (arena_own) {
            weights_.push_back(arena_own.release());
            allocated = dense_arena_granule_bytes(arena.cap);
        } else {
            weights_.reserve(weights_.size() + pending.size());
        }
        uint64_t packed_bytes = 0, inplace_bytes = 0;
        size_t packed_count = 0, inplace_count = 0;
        for (auto& item : pending) {
            item.ref->native_data = item.data_ptr;
            item.ref->native_type = item.type;
            item.ref->native_bytes = item.bytes;
            item.ref->native_q8_1 = scratch.get();
            if (item.inplace_packed) {
                strata::kernels::native_q8_0_packed_register(item.data_ptr, item.data_ptr, (int) item.ref->ne0,
                                                             (int) item.ref->ne1);
                packed_keys_.push_back(item.data_ptr);
                inplace_bytes += item.bytes;
                ++inplace_count;
            } else if (item.packed_ptr) {
                strata::kernels::native_q8_0_packed_register(item.data_ptr, item.packed_ptr, (int) item.ref->ne0,
                                                             (int) item.ref->ne1);
                packed_keys_.push_back(item.data_ptr);
                packed_bytes += item.bytes;
                ++packed_count;
                if (item.packed) weights_.push_back(item.packed.release());
            }
            if (item.data) weights_.push_back(item.data.release());
        }
        if (packed_count)
            std::fprintf(stderr, "native dense: STRATA_Q8_PACKED=1 packed %zu Q8_0 matrices for decode (+%.1f MiB)\n",
                         packed_count, packed_bytes / 1048576.0);
        if (inplace_count)
            std::fprintf(stderr, "native dense: STRATA_Q8_INPLACE=1 packed %zu Q8_0 matrices in-place (%.1f MiB, +0.0 MiB VRAM)\n",
                         inplace_count, inplace_bytes / 1048576.0);
        scratch_ = scratch.release();
        bytes_ = total + hc_q8_bytes;
        tensor_count_ = pending.size() + hc_q8_count;
        layer_bytes_ = std::move(per_layer);
        allocated_ = allocated;
        if (hc_q8_skipped != 0 && strata::core::manifest::enabled())   // STRATA_MANIFEST: what the stage filter did not copy
            strata::core::manifest::instance().tensors("dense_hc_q8_out_of_stage_not_copied", "Q8_0", hc_q8_skipped, hc_q8_skipped_bytes);
        if (hc_q8_env())
            std::fprintf(stderr, "strata: STRATA_HC_Q8=1: %.2f GiB of Q8_0 hyper-connection projections for the verify read\n",
                         (double) hc_q8_bytes / 1073741824.0);
        if (act_sat_store().any)
            std::fprintf(stderr, "strata: NVFP4 activation saturation enabled (W4A4 range, STRATA_NVFP4_ACT_SAT=0 to disable)\n");
        return true;
    } catch (const std::exception& error) {
        err = std::string("native dense: ") + error.what();
        return false;
    }
}
bool NativeDense::gguf_carries_q8_hc(const std::vector<std::string>& shards) {
    try {
        for (const auto& path : shards) {
            const strata::GgufFile g(path);
            for (const auto& tensor : g.tensors())
                if (tensor.type == 8 && tensor.shape.size() == 2 && hc_q8_name(tensor.name) && !tensor.name.ends_with("_inject.weight")) return true;
        }
    } catch (const std::exception&) {}
    return false;
}

bool NativeDense::apply_hc_q8_default(const std::vector<std::string>& shards) {
    if (std::getenv("STRATA_HC_Q8") != nullptr || !gguf_carries_q8_hc(shards)) return false;
#if defined(_WIN32)
    _putenv_s("STRATA_HC_Q8", "1");
#else
    setenv("STRATA_HC_Q8", "1", 0);
#endif
    return true;
}

bool NativeDense::hc_q8_requested() { return hc_q8_env(); }

bool NativeDense::add_hc_skip(const std::string& pack_dir, std::set<std::string>& skip) {
    std::FILE* f = std::fopen((pack_dir + "/index.txt").c_str(), "rb");
    if (!f) return false;
    char line[1024], name[256];
    while (std::fgets(line, sizeof line, f)) {
        if (line[0] == '#' || std::sscanf(line, "%255s", name) != 1) continue;
        const std::string n = name;
        if (n.rfind("blk.", 0) == 0 && hc_q8_name(n) && (n.ends_with("_down.weight") || n.ends_with("_up.weight"))) skip.insert(n);
    }
    std::fclose(f);
    return true;
}

const uint16_t* NativeDense::hc_bf16_view(const WeightRef& w, void* stream, int slot, int cls) {
    if (w.data != nullptr) return (const uint16_t*) w.data;
    if (w.hc_q8 == nullptr) return nullptr;
    // the device's scratch (allocated at load, one pair per device): the prompt path and the single-token read run one
    // after the other on a device, and each use is stream-ordered after the previous GEMM that read the slot
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64 || slot < 0 || slot > 1 || cls < 0 || cls > 1) return nullptr;
    void* buf = g_hc_scratch[dev][cls][slot];
    if (buf == nullptr) return nullptr;
    // the prompt path: the scratch may still be read by a GEMM another stream enqueued (batch serving: several slots' prompts)
    if (cls == 0 && g_hc_ev_set[dev][slot]) cudaStreamWaitEvent((cudaStream_t) stream, g_hc_ev[dev][slot], 0);
    strata::kernels::fused_gr_dequant_q8_0((const uint8_t*) w.hc_q8, (uint16_t*) buf, w.elements / 32, stream);
    return (const uint16_t*) buf;
}

void NativeDense::hc_bf16_release(void* stream, int slot, int cls) {
    int dev = 0;
    if (cls != 0 || slot < 0 || slot > 1 || cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64 || g_hc_ev[dev][slot] == nullptr) return;
    cudaEventRecord(g_hc_ev[dev][slot], (cudaStream_t) stream);
    g_hc_ev_set[dev][slot] = true;
}
} // namespace strata::core
