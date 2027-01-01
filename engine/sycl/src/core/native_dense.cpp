#define DPCT_PROFILING_ENABLED
#include <sycl/sycl.hpp>
#include <dpct/dpct.hpp>
#include "strata/sycl_queue.hpp"
#include "strata/core/native_dense.hpp"
#include "strata/core/sycl_hc_q8.hpp"
#include <cstdlib>
#include "strata/core/weights.hpp"
#include "strata/artifact/gguf_reader.hpp"
#include "strata/kernels/native_mmvq.hpp"
#ifdef STRATA_Q4S_BMG_AOT
#include "strata/kernels/cpu/expert_layout.hpp"
#endif
#include "strata/kernels/fused_gr_q8.hpp"
#include "strata/platform/memory.hpp"
#include "strata/core/geometry.hpp"
#include "b60_mtp_q8_cache.hpp"

#include <algorithm>
#include <array>
#include <map>
#include <string_view>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <limits>
#include <memory>
#include <mutex>
#include <set>
#include <cmath>
#include <cstring>
#include <thread>
#include <vector>

namespace strata::core {
namespace {
int g_layer_lb = -1, g_layer_le = -1;   // set_layer_range; -1: every layer
bool in_range(const std::string& name) {
    if (g_layer_lb < 0 || name.rfind("blk.", 0) != 0) return true;
    const int l = std::atoi(name.c_str() + 4);
    return l >= g_layer_lb && l < g_layer_le;
}
// S23 experiment (STRATA_HC_Q8=1): the hyper-connection projections' Q8_0 bytes for the verify read
bool hc_q8_env() {
    static const bool on = [] { const char* v = std::getenv("STRATA_HC_Q8"); return v != nullptr && v[0] == '1'; }();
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
float f16_bits_to_f32(uint16_t h) {
    const uint32_t sign = (uint32_t) (h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1fu;
    const uint32_t mant = h & 0x03ffu;
    uint32_t u = 0;
    if (exp == 0) {
        if (mant == 0) {
            u = sign;
        } else {
            uint32_t m = mant;
            int32_t e = -14;
            while ((m & 0x0400u) == 0) { m <<= 1; --e; }
            m &= 0x03ffu;
            u = sign | ((uint32_t) (e + 127) << 23) | (m << 13);
        }
    } else if (exp == 31) {
        u = sign | 0x7f800000u | (mant << 13);
    } else {
        u = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}
std::vector<uint8_t> q8_0_of_half16(const uint16_t* x, uint64_t n, bool is_bf16) {
    std::vector<uint8_t> out((size_t) (n / 32 * 34));
    const uint64_t nb = n / 32;
    auto work = [&](uint64_t b0, uint64_t b1) {
        for (uint64_t b = b0; b < b1; ++b) {
            float v[32], amax = 0.0f;
            for (int j = 0; j < 32; ++j) {
                if (is_bf16) {
                    const uint32_t u = (uint32_t) x[b * 32 + j] << 16;
                    std::memcpy(&v[j], &u, 4);
                } else {
                    v[j] = f16_bits_to_f32(x[b * 32 + j]);
                }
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
bool convert_half_projection(const strata::TensorInfo& tensor) {
    // INT-0178 (REVIEW-INTEL G5): the BF16/F16 -> Q8_0 conversion at load is lossy and was on with no way back; STRATA_SYCL_DENSE_Q8=0 keeps the file's own BF16/F16 projections (the pre-0.1.78 behaviour).
    static const bool off = [] { const char* v = std::getenv("STRATA_SYCL_DENSE_Q8"); return v != nullptr && v[0] == '0'; }();
    if (off) return false;
    return (tensor.type == 30 || tensor.type == 1) && tensor.name != "blk.1.ple_key.weight" &&
           tensor.shape.size() == 2 && tensor.shape[0] > 0 && tensor.shape[0] <= INT_MAX &&
           tensor.shape[0] % 32 == 0 && tensor.shape[1] > 0 && tensor.shape[1] <= INT_MAX;
}
bool float_as_q8_0(const strata::TensorInfo& tensor, const WeightRef& ref) {
    return convert_half_projection(tensor) && !ref.quantized() &&
           (ref.kind == WeightKind::Bf16InF32 || ref.kind == WeightKind::F16InF32 || ref.kind == WeightKind::Verbatim) &&
           tensor.shape[0] == (uint64_t) ref.ne0 && tensor.shape[1] == (uint64_t) ref.ne1;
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
        ".ffn_gate_shexp.weight", ".ffn_up_shexp.weight", ".ffn_down_shexp.weight"};
    for (const char* suffix : suffixes) if (name.ends_with(suffix)) return true;
    return false;
}
// The native dense matrices (one allocation each, ~300 of them) are carved out of a few big blocks. On an Arc A-series card
// (i915) every kernel launch costs the host time proportional to the number of live device allocations (12 us with none,
// 131 us with 300, 1.8 ms with 3000) and the kernels themselves run slower; the allocation size does not matter.
// STRATA_DENSE_SLAB_MIB=<n>: block size in MiB (default 256 under the i915 driver, 0 = one allocation per matrix, which is
// what every other driver does); matrices of half a block or more keep their own allocation.
struct DenseSlab {
    struct Block { void* base; size_t size; size_t used; };
    std::mutex mu;
    std::vector<Block> blocks;
};
DenseSlab& dense_slab() { static DenseSlab s; return s; }
size_t dense_slab_bytes() {
    static const size_t v = [] {
        if (const char* e = std::getenv("STRATA_DENSE_SLAB_MIB")) return (size_t) (std::atol(e) > 0 ? std::atol(e) : 0) << 20;
        if (strata::core::kCompiledGeometry.n_embd != 2560 &&
            strata::intel_gpu_gen(dpct::get_in_order_queue().get_device()) == strata::IntelGpuGen::Battlemage)
            return (size_t) 256 << 20;
        // on by default where it is measured: an Arc A-series card under the i915 driver (A750: 4K-token prompt 112.6 ->
        // 185.6 tok/s, output bit-identical); other drivers and cards keep one allocation per matrix
        return strata::intel_gpu_driver() == "i915" ? ((size_t) 256 << 20) : (size_t) 0;
    }();
    return v;
}
bool dense_slab_owns(const void* p) {
    DenseSlab& s = dense_slab();
    std::lock_guard<std::mutex> lk(s.mu);
    for (const auto& b : s.blocks) if ((uintptr_t) p >= (uintptr_t) b.base && (uintptr_t) p < (uintptr_t) b.base + b.size) return true;
    return false;
}
void* dense_alloc(size_t bytes) {
    const size_t sb = dense_slab_bytes();
    const size_t need = (bytes + 255) & ~(size_t) 255;
    if (sb == 0 || need >= sb / 2) return strata::malloc_device_guarded(bytes, dpct::get_in_order_queue());
    DenseSlab& s = dense_slab();
    std::lock_guard<std::mutex> lk(s.mu);
    for (auto& b : s.blocks)   // first fit: a gap left by a big matrix is filled by a later small one
        if (b.size - b.used >= need) { void* p = (uint8_t*) b.base + b.used; b.used += need; return p; }
    void* base = strata::malloc_device_guarded(sb, dpct::get_in_order_queue(), "native dense block");
    if (base == nullptr) return nullptr;
    s.blocks.push_back({base, sb, need});
    return base;
}
void dense_slab_free_blocks() {
    DenseSlab& s = dense_slab();
    std::lock_guard<std::mutex> lk(s.mu);
    for (auto& b : s.blocks) { strata::device_alloc_unregister(b.base); sycl::free(b.base, dpct::get_in_order_queue()); }
    s.blocks.clear();
}
struct DeviceFree {
    void
    operator()(void *p) const {
        if (p && !dense_slab_owns(p)) sycl::free(p, dpct::get_in_order_queue());
    }
};
using DevicePtr = std::unique_ptr<void, DeviceFree>;
struct Pending {
    WeightRef* ref;
    int type;
    uint64_t bytes;
    DevicePtr data;
    DevicePtr packed;   // STRATA_Q8_PACKED=1 copy, or null
};
// The block with the most unused room is copied into an allocation of exactly its used size (and freed): the VRAM the
// last, part-filled block would waste is the expert cache's (192 slots became 53 on an 8 GB card without this).
// Called before the matrices' pointers are published, so the Pending items are the only holders of them.
bool dense_slab_trim(std::vector<Pending>& pending) {
    DenseSlab& s = dense_slab();
    size_t at = s.blocks.size(), best = 0;
    for (size_t i = 0; i < s.blocks.size(); ++i)
        if (s.blocks[i].size - s.blocks[i].used > best) { best = s.blocks[i].size - s.blocks[i].used; at = i; }
    if (at == s.blocks.size() || best < ((size_t) 4 << 20)) return true;
    DenseSlab::Block old = s.blocks[at];
    void* fresh = strata::malloc_device_guarded(old.used, dpct::get_in_order_queue(), "native dense block");
    if (fresh == nullptr) return true;   // keep the part-filled block
    dpct::get_in_order_queue().memcpy(fresh, old.base, old.used).wait();
    auto rebase = [&](DevicePtr& d) {
        const uintptr_t a = (uintptr_t) d.get();
        if (d && a >= (uintptr_t) old.base && a < (uintptr_t) old.base + old.used)
            (void) d.release(), d.reset((uint8_t*) fresh + (a - (uintptr_t) old.base));
    };
    for (auto& item : pending) { rebase(item.data); rebase(item.packed); }
    {
        std::lock_guard<std::mutex> lk(s.mu);
        s.blocks[at] = {fresh, old.used, old.used};   // the new block now owns those pointers
    }
    strata::device_alloc_unregister(old.base);
    sycl::free(old.base, dpct::get_in_order_queue());
    return true;
}
}

// STRATA_HC_Q8=1 without a BF16 copy: per-device BF16 dequantization scratches (slot 0 = down, slot 1 = up;
// cls 0 = prefill, cls 1 = single-token layer/lm_head), allocated once at load time.
static void* g_sycl_hc_scratch[64][2][2] = {};
static uint64_t g_sycl_hc_scratch_elems[64] = {};

// the shared header declares the static member (b60aab1b); this port only needs the env switch
bool NativeDense::hc_q8_requested() { return hc_q8_env(); }

// The GGUFs the dense weights were read from, for the verifier's packed copies.
static std::vector<std::string>& dense_shards() { static std::vector<std::string> s; return s; }
// The Q4_K blocks of a matrix as the GGUF holds them (one 256-value block a row); false when it has another type.
bool native_dense_q4k_rows(const std::string& name, uint64_t ne0, uint64_t ne1, std::vector<uint8_t>& out) {
    if (ne0 != 256) return false;
    for (const auto& path : dense_shards()) {
        strata::GgufFile gguf(path);
        const auto* t = gguf.find(name);
        if (!t) continue;
        if (t->type != 12 || t->shape.size() != 2 || t->shape[0] != ne0 || t->shape[1] != ne1) return false;
        const uint8_t* p = gguf.tensor_data(*t);
        out.assign(p, p + ne1 * 144);
        return true;
    }
    return false;
}

const uint16_t* NativeDense::hc_bf16_view(const WeightRef& w, void* stream, int slot, int cls) {
    if (w.data != nullptr) return static_cast<const uint16_t*>(w.data);
    if (w.hc_q8 == nullptr || slot < 0 || slot > 1 || cls < 0 || cls > 1) return nullptr;
    const int dev = dpct::get_current_device_id();
    if (dev < 0 || dev >= 64) return nullptr;
    void* buf = g_sycl_hc_scratch[dev][cls][slot];
    if (buf == nullptr || static_cast<uint64_t>(w.elements) > g_sycl_hc_scratch_elems[dev]) return nullptr;
    strata::kernels::fused_gr_dequant_q8_0_split(static_cast<const uint8_t*>(w.hc_q8),
                                                 static_cast<uint16_t*>(buf), w.elements, stream);
    return static_cast<const uint16_t*>(buf);
}

void NativeDense::hc_bf16_release(void*, int, int) {}

bool NativeDense::served_names(const std::vector<std::string>& shards, bool include_ple_key,
                               std::set<std::string>& out, std::string& err) {
    try {
        // Q4S Ultra stores projections as BF16. When the loader converts them
        // to Q8_0, both prompt and verify use native_data. Keep the index
        // metadata for shape validation, without a second device allocation.
#ifdef STRATA_Q4S_BMG_AOT
        const bool q4s = strata::kernels::cpu::expert_layout().sk;
#else
        constexpr bool q4s = false;
#endif
        for (const auto& path : shards) {
            strata::GgufFile gguf(path);
            for (const auto& tensor : gguf.tensors())
                if (eligible(tensor, include_ple_key) && tensor.shape.size() == 2 &&
                    (strata::kernels::native_mmvq_supported(tensor.type) || (q4s && convert_half_projection(tensor))))
                    out.insert(tensor.name);
        }
        return true;
    } catch (const std::exception& error) {
        err = std::string("native dense: ") + error.what();
        return false;
    }
}

void NativeDense::set_layer_range(int lb, int le) { g_layer_lb = lb; g_layer_le = le; }
bool NativeDense::keep_unquantized_ple_key(const std::string& pack_dir, std::set<std::string>& skip,
                                           std::string& err) {
    const std::string key = "blk.1.ple_key.weight";
    if (!skip.count(key)) return true;
    int code_bits = -1;
    if (!WeightTable::index_code_bits(pack_dir, key, code_bits, err)) return false;
    if (code_bits == 0) skip.erase(key);
    return true;
}

NativeDense::~NativeDense() {
    strata::kernels::b60_release_dense_q8_caches();
    for (const void* p : packed_keys_) strata::kernels::native_q8_0_packed_unregister(p);
    if (scratch_) sycl::free(scratch_, dpct::get_in_order_queue());
    for (void *p : weights_)
        if (!dense_slab_owns(p)) DPCT_CHECK_ERROR(sycl::free(p, dpct::get_in_order_queue()));
    dense_slab_free_blocks();
}

void NativeDense::materialize_packed_decode(bool, uint64_t) {
    // SYCL repacks trunk Q8_0 matrices in-place via b60_build_dense_q8_caches() (+0 duplicate VRAM).
    deferred_packs_.clear();
}

bool NativeDense::load(const std::vector<std::string> &shards,
                       WeightTable &table, std::string &err,
                       bool include_ple_key, int64_t layer_lo,
                       int64_t layer_hi, bool defer_packed) try {
    (void) defer_packed;
    auto outside = [&](const std::string& name) {   // a blk.<l>. tensor of another stage's layers
        if (layer_hi < 0 || name.rfind("blk.", 0) != 0) return false;
        const long l = std::strtol(name.c_str() + 4, nullptr, 10);
        return l < layer_lo || l >= layer_hi;
    };
    if (scratch_ || !weights_.empty()) { err = "native dense: already loaded"; return false; }
    if (shards.empty()) { err = "native dense: at least one GGUF shard is required"; return false; }
    dense_shards() = shards;
    try {
        std::vector<Pending> pending;
        std::set<std::string> seen;
        std::set<std::string> hc_dual;
        if (hc_q8_requested()) {
            if (!sycl_hc_q8_dual_names(shards, hc_dual, err)) return false;
        }
        int max_in = 0;
        uint64_t total = 0, hc_q8_bytes = 0, hc_bf16_skipped_bytes = 0;
        size_t hc_q8_count = 0;
        uint64_t split_count = 0, split_tensors = 0;
        std::set<uint64_t> split_numbers;
        bool have_architecture = false;
        for (const auto& path : shards) {
            strata::GgufFile gguf(path);
            const auto* count = gguf.get("split.count");
            const auto* number = gguf.get("split.no");
            const auto* tensors = gguf.get("split.tensors.count");
            if (gguf.get("general.architecture")) {
                err = strata::check_engine_architecture(gguf);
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
#ifdef STRATA_Q4S_BMG_AOT
                if (!ref.data && convert_half_projection(tensor) && !float_as_q8_0(tensor, ref) &&
                    strata::kernels::cpu::expert_layout().sk) {
                    err = "native dense: Q4S projection does not match the pack index: " + tensor.name;
                    return false;
                }
#endif
                if (float_as_q8_0(tensor, ref)) {   // #4741: a BF16/F16 projection of the pack (GSQ-RCO / UD-Q8_K_XL), served as Q8_0
                    const uint64_t n = (uint64_t) ref.ne0 * (uint64_t) ref.ne1;
                    const std::vector<uint8_t> q8 = q8_0_of_half16((const uint16_t*) gguf.tensor_data(tensor), n, tensor.type == 30);
                    void* allocation = dense_alloc(q8.size());
                    if (allocation == nullptr) {
                        err = "native dense upload " + tensor.name + ": allocation failed";
                        return false;
                    }
                    DevicePtr data(allocation);
                    dpct::get_in_order_queue().memcpy(data.get(), q8.data(), q8.size()).wait();
                    max_in = (std::max)(max_in, (int) ref.ne0);
                    total += q8.size();
                    std::fprintf(stderr, "native dense: %s is %s in the file: served as Q8_0 like its siblings (#4741)\n",
                                 tensor.name.c_str(), tensor.type == 30 ? "BF16" : "F16");
                    pending.push_back(Pending{&ref, 8, (uint64_t) q8.size(), std::move(data), DevicePtr()});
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
                void* allocation = nullptr;
                auto status =
                    DPCT_CHECK_ERROR(allocation = dense_alloc(bytes));
                DevicePtr data(allocation);
                if (status == 0)
                    status = DPCT_CHECK_ERROR(
                        dpct::get_in_order_queue()
                            .memcpy(data.get(), gguf.tensor_data(tensor), bytes)
                            .wait());
                /*
                DPCT1000: Error handling if-stmt was detected but could not
                be rewritten.
                */
                if (status != 0) {
                    /*
                    DPCT1009: SYCL reports errors using exceptions and does
                    not use error codes. Please replace the
                    "get_error_string_dummy(...)" with a real error-handling
                    function.
                    */
                    /*
                    DPCT1001: The statement could not be removed.
                    */
                    err = "native dense upload " + tensor.name + ": " +
                          dpct::get_error_string_dummy(status);
                        return false;
                }
                max_in = (std::max)(max_in, (int) ref.ne0);
                total += bytes;
                // STRATA_Q8_PACKED=1: a second, packed copy of an eligible Q8_0 matrix for the decode MMVQ (the GGUF
                // copy stays: the prompt path's GEMMs read it).
                DevicePtr packed;
                if (tensor.type == 8 && tensor.name != "blk.1.ple_key.weight" &&   // the PLE has its own kernel
                    strata::kernels::native_q8_0_packed_enabled() &&
                    strata::kernels::native_q8_0_packed_eligible((int) ref.ne0, (int) ref.ne1)) {
                    std::vector<uint8_t> host(bytes);
                    strata::kernels::native_q8_0_pack_host(gguf.tensor_data(tensor), host.data(), (int) ref.ne0,
                                                           (int) ref.ne1);
                    void* packed_allocation = nullptr;
                    auto packed_status = DPCT_CHECK_ERROR(
                        packed_allocation = dense_alloc(bytes));
                    packed.reset(packed_allocation);
                    if (packed_status == 0)
                        packed_status = DPCT_CHECK_ERROR(
                            dpct::get_in_order_queue()
                                .memcpy(packed.get(), host.data(), bytes)
                                .wait());
                    /*
                    DPCT1000: Error handling if-stmt was detected but could
                    not be rewritten.
                    */
                    if (packed_status != 0) {
                        /*
                        DPCT1009: SYCL reports errors using exceptions and
                        does not use error codes. Please replace the
                        "get_error_string_dummy(...)" with a real error-handling
                        function.
                        */
                        /*
                        DPCT1001: The statement could not be removed.
                        */
                        err = "native dense packed upload " + tensor.name +
                              ": " +
                              dpct::get_error_string_dummy(packed_status);
                        return false;
                    }
                }
                pending.push_back(Pending{&ref, (int) tensor.type, bytes, std::move(data), std::move(packed)});
            }
            // X1-Arc (STRATA_HC_Q8=1): upload ONLY hyper-connection pairs where BOTH down and up matrices are native
            // Q8_0 (type 8) in the GGUF (strict dual-Q8 guard via hc_dual). Non-Q8_0 matrices (BF16, Q4_K, Q6_K, etc.)
            // are never re-quantized. When the canonical BF16 copy was skipped in WeightTable::load, prefill and
            // single-token fallback paths dequantize on the fly via NativeDense::hc_bf16_view().
            if (hc_q8_requested() && !hc_dual.empty())
                for (const auto& tensor : gguf.tensors()) {
                    if (tensor.type != 8 || !hc_dual.count(tensor.name) || tensor.shape.size() != 2 ||
                        outside(tensor.name) || !in_range(tensor.name)) continue;
                    auto found = table.table_.find(tensor.name);
                    if (found == table.table_.end() || found->second.hc_q8 != nullptr) continue;
                    auto& ref = found->second;
                    if (tensor.shape[0] != (uint64_t) ref.ne0 || tensor.shape[1] != (uint64_t) ref.ne1 || ref.ne0 % 32 != 0) {
                        err = "native dense (STRATA_HC_Q8): incompatible matrix " + tensor.name; return false;
                    }
                    // the read is compiled for the model geometry (hc_lr rows of hc * n_embd, or the transpose)
                    constexpr int64_t hc_dim = strata::core::kCompiledGeometry.hc_dim(), hc_lr = strata::core::kCompiledGeometry.hc_lr;
                    if (!((ref.ne0 == hc_dim && ref.ne1 == hc_lr) || (ref.ne0 == hc_lr && ref.ne1 == hc_dim))) {
                        err = "native dense (STRATA_HC_Q8): " + tensor.name + " is not a hyper-connection projection of the compiled geometry";
                        return false;
                    }
                    const uint64_t n = (uint64_t) ref.ne0 * (uint64_t) ref.ne1, bytes = n / 32 * 34;
                    const uint8_t* blocks = (const uint8_t*) gguf.tensor_data(tensor);
                    std::vector<uint8_t> split((size_t) bytes);
                    strata::kernels::fused_gr_q8_0_split_host(blocks, split.data(), ref.ne1, ref.ne0);
                    void* p = nullptr;
                    if (DPCT_CHECK_ERROR(
                            p = (void *)strata::malloc_device_guarded(
                                bytes, dpct::get_in_order_queue())) != 0 ||
                        DPCT_CHECK_ERROR(dpct::get_in_order_queue().memcpy(p, split.data(), bytes).wait()) != 0) {
                        err = "native dense (STRATA_HC_Q8) upload " + tensor.name; return false;
                    }
                    ref.hc_q8 = p;
                    weights_.push_back(p);
                    hc_q8_bytes += bytes;
                    ++hc_q8_count;
                    if (ref.data == nullptr) hc_bf16_skipped_bytes += n * 2;
                }
        }
        if (hc_q8_requested()) {
            uint64_t max_elems = 0;
            for (const auto& [name, ref] : table.table_)
                if (ref.hc_q8 != nullptr && ref.data == nullptr)
                    max_elems = (std::max)(max_elems, (uint64_t) ref.elements);
            const int dev = dpct::get_current_device_id();
            if (max_elems > 0 && dev >= 0 && dev < 64 && max_elems > g_sycl_hc_scratch_elems[dev]) {
                for (int c = 0; c < 2; ++c)
                    for (int s = 0; s < 2; ++s) {
                        if (g_sycl_hc_scratch[dev][c][s]) {
                            sycl::free(g_sycl_hc_scratch[dev][c][s], dpct::get_in_order_queue());
                            g_sycl_hc_scratch[dev][c][s] = nullptr;
                        }
                        void* b = strata::malloc_device_guarded((size_t) max_elems * 2, dpct::get_in_order_queue(),
                                                                "hc_bf16_view scratch");
                        if (!b) {
                            err = "native dense (STRATA_HC_Q8): scratch allocation failed";
                            return false;
                        }
                        g_sycl_hc_scratch[dev][c][s] = b;
                    }
                g_sycl_hc_scratch_elems[dev] = max_elems;
            }
        }
        if (pending.empty()) { err = "native dense: no supported GDN/QSA matrices in supplied shards"; return false; }
        void* allocation = nullptr;
        const auto status =
            DPCT_CHECK_ERROR(allocation = (void *)strata::malloc_device_guarded(
                                 strata::kernels::native_q8_1_bytes(max_in),
                                 dpct::get_in_order_queue()));
        DevicePtr scratch(allocation);
        /*
        DPCT1009: SYCL reports errors using exceptions and does not use
        error codes. Please replace the "get_error_string_dummy(...)" with a
        real error-handling function.
        */
        /*
        DPCT1001: The statement could not be removed.
        */
        /*
        DPCT1000: Error handling if-stmt was detected but could not be
        rewritten.
        */
        if (status != 0) {
            err = std::string("native dense scratch: ") +
                  dpct::get_error_string_dummy(status);
            return false;
        }
        // All checks and allocations finish before publishing any reference.
        dense_slab_trim(pending);
        weights_.reserve(weights_.size()+2*pending.size());
        uint64_t packed_bytes = 0;
        size_t packed_count = 0;
        for (auto& item : pending) {
            item.ref->native_data = item.data.get();
            item.ref->native_type = item.type;
            item.ref->native_q8_1 = scratch.get();
            if (item.type == 8 && !item.packed) {
                strata::kernels::b60_register_dense_q8_candidate(
                    item.data.get(), (int) item.ref->ne1, (int) item.ref->ne0, dpct::get_current_device_id());
            }
            if (item.packed) {
                strata::kernels::native_q8_0_packed_register(item.data.get(), item.packed.get(), (int) item.ref->ne0,
                                                             (int) item.ref->ne1);
                packed_keys_.push_back(item.data.get());
                packed_bytes += item.bytes;
                ++packed_count;
                weights_.push_back(item.packed.release());
            }
            weights_.push_back(item.data.release());
        }
        if (packed_count)
            std::fprintf(stderr, "native dense: STRATA_Q8_PACKED=1 packed %zu Q8_0 matrices for decode (+%.1f MiB)\n",
                         packed_count, packed_bytes / 1048576.0);
        scratch_ = scratch.release();
        bytes_ = total + hc_q8_bytes;
        if (hc_q8_requested()) {
            const double q8_mib = (double) hc_q8_bytes / 1048576.0;
            const double skipped_mib = (double) hc_bf16_skipped_bytes / 1048576.0;
            if (hc_q8_count > 0)
                std::fprintf(stderr, "strata: STRATA_HC_Q8=1: %zu dual-Q8_0 HC projections (%.1f MiB Q8_0, %.1f MiB BF16 skipped, net %+.1f MiB VRAM)\n",
                             hc_q8_count, q8_mib, skipped_mib, q8_mib - skipped_mib);
            else
                std::fprintf(stderr, "strata: STRATA_HC_Q8=1: 0 dual-Q8_0 HC pairs in GGUF (strict dual-Q8 guard kept BF16)\n");
        }
        return true;
    } catch (const std::exception& error) {
        err = std::string("native dense: ") + error.what();
        return false;
    }
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}
} // namespace strata::core
