#ifdef STRATA_Q4_LITE
#define DPCT_PROFILING_ENABLED
#include <sycl/sycl.hpp>
#include <dpct/dpct.hpp>
#include "strata/sycl_queue.hpp"
#include "strata/core/native_head.hpp"
#include "strata/artifact/gguf_reader.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/qwen4_xe2_w3.hpp"
#include "strata/platform/memory.hpp"
#include "strata/core/geometry.hpp"

#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <algorithm>
#include <cmath>
#include <memory>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>

namespace strata::core {

namespace {
// F22 / #4741: IEEE 754 float32 -> float16 (round-to-nearest-even) and standard Q8_0 block layout (BF16 -> Q8_0),
// matching engine/src/core/native_head.cpp (2a06cbcaba) so unquantized BF16 output.weight is served as Q8_0.
uint16_t half_bits(float f) {
    uint32_t x;
    std::memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    int32_t e = (int32_t) ((x >> 23) & 0xff) - 127 + 15;
    uint32_t m = x & 0x7fffffu;
    if (e <= 0) {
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
}  // namespace

NativeHead::~NativeHead() {
    if (weights_) strata::kernels::native_q6_k_unpack(weights_);
    if (scratch_) sycl::free(scratch_, dpct::get_in_order_queue());
    if (weights_) sycl::free(weights_, dpct::get_in_order_queue());
}

bool NativeHead::load(const std::vector<std::string> &shards, int64_t n_in,
                      int64_t n_out, std::string &err, int peer_device,
                      bool defer_packed) try {
    (void) peer_device;
    if (loaded()) { err = "native head is already loaded"; return false; }
    if (n_in <= 0 || n_out <= 0 || n_in > INT_MAX || n_out > INT_MAX || n_in % 256) {
        err = "native head requires positive int32 dimensions and whole 256-value rows";
        return false;
    }
    try {
        // The architecture is the metadata shard's; output.weight comes from whichever shard holds it (shard 2
        // of Unsloth's UD-Q4_K_XL, whose shard 1 holds no tensor).  GgufModel refuses a duplicate across shards.
        const strata::GgufModel model(shards);
        err = strata::check_engine_architecture(model.meta());
        if (!err.empty()) return false;
        size_t at = 0;
        const strata::TensorInfo* tensor = model.find("output.weight", &at);
        const strata::GgufFile& gguf = model.shard(at);
        const bool bf16_to_q8 = tensor != nullptr && tensor->type == 30;
        if (!tensor || (!strata::kernels::native_mmvq_supported((int) tensor->type) && !bf16_to_q8) ||
            tensor->shape.size() != 2 ||
            tensor->shape[0] != (uint64_t) n_in || tensor->shape[1] != (uint64_t) n_out) {
            err = "native head: expected a natively supported output.weight with the canonical head dimensions";
            return false;
        }
        const int eff_type = bf16_to_q8 ? 8 : (int) tensor->type;
        const uint64_t src_bytes = bf16_to_q8
            ? (uint64_t) n_in * (uint64_t) n_out * sizeof(uint16_t)
            : strata::kernels::native_mmvq_weight_bytes(eff_type, (int) n_in, (int) n_out);
        const uint64_t payload = gguf.file_size() - gguf.data_start();
        if (tensor->offset > payload || src_bytes > payload - tensor->offset) {
            err = "native head: truncated output.weight payload";
            return false;
        }
        const uint64_t bytes = strata::kernels::native_mmvq_weight_bytes(eff_type, (int) n_in, (int) n_out);
        std::vector<uint8_t> q8_buf;
        const void* src_ptr = gguf.tensor_data(*tensor);
        if (bf16_to_q8) {
            strata::platform::advise_willneed(src_ptr, src_bytes);
            q8_buf = q8_0_of_bf16(static_cast<const uint16_t*>(src_ptr), (uint64_t) n_in * (uint64_t) n_out);
            src_ptr = q8_buf.data();
            std::fprintf(stderr, "native head: output.weight is BF16 in the file: served as Q8_0 (#4741)\n");
        }
#else
#define DPCT_PROFILING_ENABLED
#include <sycl/sycl.hpp>
#include <dpct/dpct.hpp>
#include "strata/sycl_queue.hpp"
#include "strata/core/native_head.hpp"
#include "strata/artifact/gguf_reader.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/qwen4_xe2_w3.hpp"
#include "strata/platform/memory.hpp"
#include "strata/core/geometry.hpp"

#include <climits>
#include <cstdio>
#include <cstring>
#include <exception>
#ifdef STRATA_Q4_LITE
#include <algorithm>
#include <cmath>
#include <thread>
#include <vector>
#endif

namespace strata::core {

#ifdef STRATA_Q4_LITE
namespace {
// F22 / #4741: IEEE 754 float32 -> float16 (round-to-nearest-even) and standard Q8_0 block layout (BF16 -> Q8_0),
// matching engine/src/core/native_head.cpp (2a06cbcaba) so unquantized BF16 output.weight is served as Q8_0.
uint16_t half_bits(float f) {
    uint32_t x;
    std::memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    int32_t e = (int32_t) ((x >> 23) & 0xff) - 127 + 15;
    uint32_t m = x & 0x7fffffu;
    if (e <= 0) {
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
}  // namespace
#endif

NativeHead::~NativeHead() {
    if (weights_) strata::kernels::native_q6_k_unpack(weights_);
    if (scratch_) sycl::free(scratch_, dpct::get_in_order_queue());
    if (weights_) sycl::free(weights_, dpct::get_in_order_queue());
}

bool NativeHead::load(const std::vector<std::string> &shards, int64_t n_in,
                      int64_t n_out, std::string &err, int peer_device,
                      bool defer_packed) try {
    (void) peer_device;
    if (loaded()) { err = "native head is already loaded"; return false; }
    if (n_in <= 0 || n_out <= 0 || n_in > INT_MAX || n_out > INT_MAX || n_in % 256) {
        err = "native head requires positive int32 dimensions and whole 256-value rows";
        return false;
    }
    try {
        // The architecture is the metadata shard's; output.weight comes from whichever shard holds it (shard 2
        // of Unsloth's UD-Q4_K_XL, whose shard 1 holds no tensor).  GgufModel refuses a duplicate across shards.
        const strata::GgufModel model(shards);
        err = strata::check_engine_architecture(model.meta());
        if (!err.empty()) return false;
        size_t at = 0;
        const strata::TensorInfo* tensor = model.find("output.weight", &at);
        const strata::GgufFile& gguf = model.shard(at);
#ifdef STRATA_Q4_LITE
        const bool bf16_to_q8 = tensor != nullptr && tensor->type == 30;
        if (!tensor || (!strata::kernels::native_mmvq_supported((int) tensor->type) && !bf16_to_q8) ||
            tensor->shape.size() != 2 ||
            tensor->shape[0] != (uint64_t) n_in || tensor->shape[1] != (uint64_t) n_out) {
            err = "native head: expected a natively supported output.weight with the canonical head dimensions";
            return false;
        }
        const int eff_type = bf16_to_q8 ? 8 : (int) tensor->type;
        const uint64_t src_bytes = bf16_to_q8
            ? (uint64_t) n_in * (uint64_t) n_out * sizeof(uint16_t)
            : strata::kernels::native_mmvq_weight_bytes(eff_type, (int) n_in, (int) n_out);
        const uint64_t payload = gguf.file_size() - gguf.data_start();
        if (tensor->offset > payload || src_bytes > payload - tensor->offset) {
            err = "native head: truncated output.weight payload";
            return false;
        }
        const uint64_t bytes = strata::kernels::native_mmvq_weight_bytes(eff_type, (int) n_in, (int) n_out);
        std::vector<uint8_t> q8_buf;
        const void* src_ptr = gguf.tensor_data(*tensor);
        if (bf16_to_q8) {
            strata::platform::advise_willneed(src_ptr, src_bytes);
            q8_buf = q8_0_of_bf16(static_cast<const uint16_t*>(src_ptr), (uint64_t) n_in * (uint64_t) n_out);
            src_ptr = q8_buf.data();
            std::fprintf(stderr, "native head: output.weight is BF16 in the file: served as Q8_0 (#4741)\n");
        }
#else
        if (!tensor || !strata::kernels::native_mmvq_supported((int) tensor->type) || tensor->shape.size() != 2 ||
            tensor->shape[0] != (uint64_t) n_in || tensor->shape[1] != (uint64_t) n_out) {
            err = "native head: expected a natively supported output.weight with the canonical head dimensions";
            return false;
        }
        const int eff_type = (int) tensor->type;
        const uint64_t bytes = strata::kernels::native_mmvq_weight_bytes(eff_type, (int) n_in, (int) n_out);
        const uint64_t payload = gguf.file_size() - gguf.data_start();
        if (tensor->offset > payload || bytes > payload - tensor->offset) {
            err = "native head: truncated output.weight payload";
            return false;
        }
        const void* src_ptr = gguf.tensor_data(*tensor);
#endif
#endif
        void* weights = nullptr;
        void* scratch = nullptr;
        std::string upload_err;
        try {
            weights = (void*) strata::malloc_device_guarded(bytes, dpct::get_in_order_queue(), "native head weights");
            if (!weights) upload_err = "VRAM allocation returned null";
            if (upload_err.empty()) {
                scratch = (void*) strata::malloc_device_guarded(
                    strata::kernels::native_q8_1_bytes((int) n_in, 1), dpct::get_in_order_queue(), "native head scratch");
                if (!scratch) upload_err = "scratch VRAM allocation returned null";
            }
#ifdef STRATA_Q4_LITE
            if (upload_err.empty()) {
                if (!bf16_to_q8) strata::platform::advise_willneed(src_ptr, bytes);
#else
            if (upload_err.empty()) {
#ifdef STRATA_Q4_LITE
                if (!bf16_to_q8) strata::platform::advise_willneed(src_ptr, bytes);
#else
                strata::platform::advise_willneed(src_ptr, bytes);
#endif
#endif
                dpct::get_in_order_queue().memcpy(weights, src_ptr, bytes).wait();
            }
        } catch (const std::exception& ex) {
            upload_err = ex.what();
        }
        if (!upload_err.empty()) {
            if (scratch) sycl::free(scratch, dpct::get_in_order_queue());
            if (weights) {
                strata::device_alloc_unregister(weights);
                sycl::free(weights, dpct::get_in_order_queue());
            }
            err = "native head upload (" + std::to_string(bytes >> 20) + " MiB): " + upload_err;
            return false;
        }
        weights_ = weights;
        scratch_ = scratch;
        bytes_ = bytes;
        n_in_ = (int) n_in;
        n_out_ = (int) n_out;
        type_ = eff_type;
        deferred_q6_pack_ = false;
        if (type_ == 14 && strata::kernels::native_q6_k_packed_enabled()) {   // STRATA_Q6_PACKED=1
            if (defer_packed && host_ == nullptr) {
                deferred_q6_pack_ = true;
            } else {
                strata::kernels::native_q6_k_pack(weights_, n_in_, n_out_, "output head");
            }
        }
#ifdef STRATA_Q4_LITE
        // Wave-4 Intel Xe2 fused head + argmax (strictly q4_lite via #ifdef STRATA_Q4_LITE; inline no-op on flash_next).
        // Skip Q8_0 (type_ == 8) because Battlemage already runs SyclBitplaneHead (vhead_bp_) by default on Q8_0.
        // For single-request Qwen4 Q6_K (type_ == 14, V=248320, K=2048, max_rows_ in [1, 8]) with planar Q6 enabled
        // and #11966 greedy head eligible, skip eager ~400 MiB Wave-4 packed Q6_K prewarm BEFORE expert cache, KV,
        // prefill, and the 127.5 MiB shared-expert decode packs (#12646), unless STRATA_B70_W4_HEAD=1 is explicitly set.
        const char* w4_env = std::getenv("STRATA_B70_W4_HEAD");
        const bool w4_explicit_on = w4_env && w4_env[0] != '\0' && w4_env[0] != '0';
        const char* gh_env = std::getenv("STRATA_QWEN4_BMG_GREEDY_HEAD");
        const bool q6_greedy_preferred =
            type_ == 14 && n_out_ == 248320 && n_in_ == 2048 && max_rows_ >= 1 && max_rows_ <= 8 &&
            !w4_explicit_on && !(gh_env && gh_env[0] == '0') &&
            !std::getenv("STRATA_B70_VHEAD") && !std::getenv("STRATA_B70_VHEAD_Q6") &&
            !std::getenv("STRATA_LOGITS_DUMP") && !std::getenv("STRATA_DBG_NAN") &&
            !strata::kernels::native_q6_k_packed_enabled() && strata::kernels::native_q6_k_planar_enabled();
        if (host_ == nullptr && (type_ == 12 || type_ == 13 || (type_ == 14 && !q6_greedy_preferred))) {
            strata::kernels::qwen4_xe2_w4_prewarm_head_host(
                type_, src_ptr, weights_, n_out_, n_in_, 32, &dpct::get_in_order_queue());
        }
#else
        // Wave-4 Intel Xe2 fused head + argmax (strictly q4_lite via #ifdef STRATA_Q4_LITE; inline no-op on flash_next).
        // Skip Q8_0 (type_ == 8) because Battlemage already runs SyclBitplaneHead (vhead_bp_) by default on Q8_0.
        // Pack directly from host GGUF bytes BEFORE native_q6_k_planar_adopt rewrites weights_ in-place.
        if (host_ == nullptr && (type_ == 14 || type_ == 13 || type_ == 12)) {
            strata::kernels::qwen4_xe2_w4_prewarm_head_host(
                type_, src_ptr, weights_, n_out_, n_in_, 32, &dpct::get_in_order_queue());
        }
#endif
        if (type_ == 14 && !strata::kernels::native_q6_k_packed_enabled() && strata::kernels::native_q6_k_planar_enabled()) {  // STRATA_Q6_PLANAR: stored as planes (same bytes)
            void* old_w = weights_;
            weights_ = strata::kernels::native_q6_k_planar_adopt(weights_, n_in_, n_out_, "output head");
            strata::kernels::qwen4_xe2_w4_rebind_head_key(old_w, weights_);
        }
        return true;
    } catch (const std::exception& error) {
        err = std::string("native head: ") + error.what();
        return false;
    }
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

void NativeHead::materialize_packed_decode(bool all_experts_resident, uint64_t reserve_bytes) {
    (void) reserve_bytes;
    if (!deferred_q6_pack_) return;
    deferred_q6_pack_ = false;
    if (weights_ == nullptr || host_ != nullptr || type_ != 14 ||
        !strata::kernels::native_q6_k_packed_enabled() || !all_experts_resident) return;
    strata::kernels::native_q6_k_pack(weights_, n_in_, n_out_, "output head");
}

bool NativeHead::run(const float *mixed, float *logits, void *stream,
                     std::string &err) const try {
    if (!loaded() || !mixed || !logits || !stream) {
        err = "native head requires loaded weights, device buffers and an explicit stream";
        return false;
    }
    try {
        if (type_ == 13) {
            strata::kernels::native_q5_k_f32(weights_, mixed, scratch_, logits, n_in_, n_out_, 1, stream);
        } else {
            strata::kernels::native_quantize_q8_1(mixed, scratch_, n_in_, 1, stream);
            strata::kernels::native_mmvq(type_, weights_, scratch_, logits, n_in_, n_out_, 1, stream);
        }
    } catch (const std::exception& error) {
        err = std::string("native head launch: ") + error.what();
        return false;
    }
    /*
    DPCT1010: SYCL uses exceptions to report errors and does not use the
    error codes. The cudaPeekAtLastError function call was replaced with 0. You
    need to rewrite this code.
    */
    const dpct::err0 status = 0;
    /*
    DPCT1000: Error handling if-stmt was detected but could not be
    rewritten.
    */
    if (status != 0) {
        /*
        DPCT1009: SYCL reports errors using exceptions and does not use
        error codes. Please replace the "get_error_string_dummy(...)" with a
        real error-handling function.
        */
        /*
        DPCT1001: The statement could not be removed.
        */
        err = std::string("native head launch: ") +
              dpct::get_error_string_dummy(status);
        return false;
    }
    return true;
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

// ================================ plan v0.3 P6: THE NATIVE EMBEDDING ================================

namespace {
const NativeEmbed* g_embed = nullptr;
#ifdef STRATA_Q4_LITE
// #12566 (2x Arc B580 SYCL layer-split + MTP): On Level Zero each dpct device owns a separate
// sycl::context, so a NativeEmbed table placed on GPU 0 (in GPU 0 VRAM or GPU 0's host USM context)
// faults with UR_RESULT_ERROR_DEVICE_LOST when GPU 1's MtpDrafter calls gather_dev() on GPU 1's queue.
// Mirror the table lazily (or via native_embed_ensure_context() before graph capture) into each
// secondary (device, context), preferring pinned host USM so tight secondary cards spend 0 MiB VRAM.
struct NativeEmbedReplica {
    sycl::device dev;
    sycl::context ctx;
    std::unique_ptr<sycl::queue> own_q;
    void* host = nullptr;
    const void* dev_ptr = nullptr;
};
struct NativeEmbedState {
    std::unique_ptr<sycl::queue> load_q;
    void* primary_host = nullptr;
    const void* primary_dev = nullptr;
    uint64_t bytes = 0;
    std::vector<NativeEmbedReplica> replicas;
};
std::mutex g_embed_ctx_mu;
std::vector<std::pair<const NativeEmbed*, std::unique_ptr<NativeEmbedState>>> g_embed_states;

NativeEmbedState* embed_state_find_locked(const NativeEmbed* self, bool create) {
    for (auto& kv : g_embed_states) {
        if (kv.first == self) return kv.second.get();
    }
    if (!create) return nullptr;
    auto st = std::make_unique<NativeEmbedState>();
    NativeEmbedState* raw = st.get();
    g_embed_states.emplace_back(self, std::move(st));
    return raw;
}

void embed_state_release_replicas_locked(NativeEmbedState* st) {
    if (!st) return;
    for (auto& rep : st->replicas) {
        if (!rep.own_q) continue;
        try {
            if (rep.host) {
                sycl::free(rep.host, *rep.own_q);
            } else if (rep.dev_ptr) {
                strata::device_alloc_unregister(const_cast<void*>(rep.dev_ptr));
                sycl::free(const_cast<void*>(rep.dev_ptr), *rep.own_q);
            }
        } catch (...) {}
        rep.host = nullptr;
        rep.dev_ptr = nullptr;
        rep.own_q.reset();
    }
    st->replicas.clear();
}

const void* resolve_embed_ptr(const NativeEmbed* self, const void* primary_dev, void* primary_host,
                              uint64_t bytes, sycl::queue& q, bool* ok_out = nullptr) {
    if (ok_out) *ok_out = true;
    if (primary_dev == nullptr || bytes == 0) {
        if (ok_out) *ok_out = false;
        return primary_dev;
    }
    try {
        if (sycl::get_pointer_type(primary_dev, q.get_context()) != sycl::usm::alloc::unknown) {
            return primary_dev;
        }
    } catch (...) {}

    std::lock_guard<std::mutex> lk(g_embed_ctx_mu);
    NativeEmbedState* st = embed_state_find_locked(self, true);
    const sycl::device dev = q.get_device();
    const sycl::context ctx = q.get_context();
    for (const auto& rep : st->replicas) {
        if (rep.dev == dev && rep.ctx == ctx && rep.dev_ptr != nullptr) {
            return rep.dev_ptr;
        }
    }

    const uint8_t* src_bytes = nullptr;
    std::vector<uint8_t> tmp;
    if (primary_host != nullptr) {
        src_bytes = static_cast<const uint8_t*>(primary_host);
    } else if (st->load_q != nullptr) {
        try {
            tmp.resize((size_t) bytes);
            st->load_q->memcpy(tmp.data(), primary_dev, (size_t) bytes).wait();
            src_bytes = tmp.data();
        } catch (...) {
            if (ok_out) *ok_out = false;
            return primary_dev;
        }
    } else {
        if (ok_out) *ok_out = false;
        return primary_dev;
    }

    try {
        auto own_q = std::make_unique<sycl::queue>(ctx, dev, sycl::property::queue::in_order{});
        NativeEmbedReplica rep{dev, ctx, std::move(own_q), nullptr, nullptr};
        // Prefer pinned host USM in the secondary context (0 MiB secondary VRAM cost for MTP rows).
        void* h = nullptr;
        try { h = sycl::malloc_host((size_t) bytes, *rep.own_q); } catch (...) { h = nullptr; }
        if (h != nullptr) {
            std::memcpy(h, src_bytes, (size_t) bytes);
            rep.host = h;
            rep.dev_ptr = h;
            std::fprintf(stderr, "strata: native embedding: mirrored %llu MiB into secondary SYCL context (pinned host)\n",
                         (unsigned long long) (bytes >> 20));
        } else {
            void* d = strata::malloc_device_guarded((size_t) bytes, *rep.own_q, "native embedding (peer)");
            if (d == nullptr) {
                if (ok_out) *ok_out = false;
                return primary_dev;
            }
            rep.own_q->memcpy(d, src_bytes, (size_t) bytes).wait();
            rep.dev_ptr = d;
            std::fprintf(stderr, "strata: native embedding: mirrored %llu MiB into secondary SYCL context (VRAM fallback)\n",
                         (unsigned long long) (bytes >> 20));
        }
        const void* ret = rep.dev_ptr;
        st->replicas.push_back(std::move(rep));
        return ret;
    } catch (...) {
        if (ok_out) *ok_out = false;
        return primary_dev;
    }
}
#endif
}
void set_native_embed(const NativeEmbed* e) { g_embed = e; }
const NativeEmbed* native_embed() { return g_embed; }

NativeEmbed::~NativeEmbed() {
#ifdef STRATA_Q4_LITE
    std::unique_ptr<sycl::queue> primary_q;
    {
        std::lock_guard<std::mutex> lk(g_embed_ctx_mu);
        for (auto it = g_embed_states.begin(); it != g_embed_states.end(); ++it) {
            if (it->first == this) {
                embed_state_release_replicas_locked(it->second.get());
                primary_q = std::move(it->second->load_q);
                g_embed_states.erase(it);
                break;
            }
        }
    }
    sycl::queue& q = primary_q ? *primary_q : dpct::get_in_order_queue();
    if (host_) {
        try { sycl::free(host_, q); } catch (...) {}
    } else if (dev_) {
#else
    if (host_) sycl::free(host_, dpct::get_in_order_queue());
    else if (dev_) {
#endif
        strata::device_alloc_unregister((void *) dev_);
#ifdef STRATA_Q4_LITE
        try { sycl::free((void *) dev_, q); } catch (...) {}
#else
        sycl::free((void *) dev_, dpct::get_in_order_queue()); // the VRAM fallback below
#endif
    }
#ifdef STRATA_Q4_LITE
    if (prefill_buffer_) {
        strata::device_alloc_unregister(prefill_buffer_);
        try { sycl::free(prefill_buffer_, q); } catch (...) {}
        prefill_buffer_ = nullptr;
    }
}

bool NativeEmbed::map_for_prefill() {
    if (!in_vram() || !bytes_ || prefill_buffer_) return false;
    auto& q = dpct::get_in_order_queue();
    void* mapped = nullptr;
    try {
        mapped = sycl::malloc_host(bytes_, q);
        if (!mapped) return false;
        q.memcpy(mapped, dev_, bytes_).wait_and_throw();
    } catch (const sycl::exception&) {
        if (mapped) sycl::free(mapped, q);
        return false;
    }
    prefill_buffer_ = const_cast<void*>(dev_);
    dev_ = host_ = mapped;
    {
        std::lock_guard<std::mutex> lk(g_embed_ctx_mu);
        if (NativeEmbedState* st = embed_state_find_locked(this)) {
            st->primary_dev = dev_;
            st->primary_host = host_;
        }
    }
    return true;
#endif
}

bool NativeEmbed::load(const std::vector<std::string> &shards, int64_t n_embd,
                       int64_t n_vocab, std::string &err) try {
    try {
        const strata::GgufModel model(shards);
        // --embd-gguf's one-tensor file (tools/embd_bf16_pack.py) says "strata-embd": only its tensor is checked
        const strata::MetaValue* arch = model.meta().get("general.architecture");
        err = arch != nullptr && arch->s == "strata-embd" ? std::string() : strata::check_engine_architecture(model.meta());
        if (!err.empty()) { err = "native embedding: " + err; return false; }
        size_t at = 0;
        const strata::TensorInfo* t = model.find("token_embd.weight", &at);
        const strata::GgufFile& gguf = model.shard(at);
        if (!t || t->shape.size() != 2 || t->shape[0] != (uint64_t) n_embd || t->shape[1] != (uint64_t) n_vocab ||
            !strata::kernels::embed_type_supported((int) t->type) || n_embd % 256) {
            err = "native embedding: token_embd.weight is absent, of another shape, or of a type without a GPU "
                  "dequantizer";
            return false;
        }
        row_ = strata::kernels::iq_row_bytes((int) t->type, n_embd);
        bytes_ = (uint64_t) row_ * (uint64_t) n_vocab;
        // the table is copied out of the mapping below: a truncated shard must be an error, not a read past EOF
        if (!model.in_bounds(*t, at) || strata::tensor_payload_bytes(*t) != bytes_) {
            err = "native embedding: token_embd.weight's payload is truncated or not " + std::to_string(bytes_) +
                  " B (" + gguf.path() + ")";
            bytes_ = 0;
            return false;
        }
        strata::platform::advise_willneed(gguf.tensor_data(*t), bytes_);   // copied out of the mapping below
        /*
        DPCT1048: The original value cudaHostAllocMapped is not meaningful in
        the migrated code and was removed or replaced with 0. You may need to
        check the migrated code.
        */
        /*
        DPCT1048: The original value cudaHostAllocPortable is not meaningful
        in the migrated code and was removed or replaced with 0. You may need to
        check the migrated code.
        */
        size_t free_b = 0, total_b = 0;
        const bool want_vram = strata::core::kCompiledGeometry.n_embd != 2560 &&
            (dpct::get_current_device().get_memory_info(free_b, total_b), free_b > bytes_ + (4ULL << 30));
        auto try_pin_host = [&](std::string& why) -> bool {
            void* h = nullptr;
            try {
                h = (void*) sycl::malloc_host(bytes_, dpct::get_in_order_queue());
                if (!h) {
                    why = "sycl::malloc_host returned null";
                    return false;
                }
            } catch (const std::exception& ex) {
                why = ex.what();
                return false;
            }
            std::memcpy(h, gguf.tensor_data(*t), bytes_);
            host_ = h;
            dev_ = h;
            return true;
        };
        auto try_place_vram = [&](std::string& why) -> bool {
            void* d = nullptr;
            try {
                d = (void*) strata::malloc_device_guarded(bytes_, dpct::get_in_order_queue(), "native embedding");
                if (!d) {
                    why = "VRAM allocation returned null";
                    return false;
                }
            } catch (const std::exception& ex) {
                why = std::string("VRAM allocation: ") + ex.what();
                return false;
            }
            try {
                dpct::get_in_order_queue().memcpy(d, gguf.tensor_data(*t), bytes_).wait();
            } catch (const std::exception& ex) {
                strata::device_alloc_unregister(d);
                sycl::free(d, dpct::get_in_order_queue());
                why = std::string("VRAM copy: ") + ex.what();
                return false;
            }
            dev_ = d;
            return true;
        };
        // #11614 (Q4-13): record only the placement paths actually attempted and include the SYCL/L0 runtime error.
        if (want_vram) {
            std::string vram_err, host_err;
            if (try_place_vram(vram_err)) {
                std::fprintf(stderr, "strata: native embedding: placed directly in VRAM (%llu MiB in VRAM)\n",
                             (unsigned long long) (bytes_ >> 20));
            } else if (try_pin_host(host_err)) {
                std::fprintf(stderr, "strata: native embedding: VRAM placement failed (%s), kept in pinned host memory (%llu MiB)\n",
                             vram_err.c_str(), (unsigned long long) (bytes_ >> 20));
            } else {
                err = "native embedding: failed to place " + std::to_string(bytes_ >> 20) +
                      " MiB in VRAM (" + vram_err + "); pinned host fallback also failed (" + host_err + ")";
                return false;
            }
        } else {
            std::string host_err, vram_err;
            if (try_pin_host(host_err)) {
                // placed in pinned host memory; dev_ == host_ on SYCL unified host USM
            } else if (try_place_vram(vram_err)) {
                std::fprintf(stderr, "strata: native embedding: cannot pin (%s), kept in VRAM instead (%llu MiB in VRAM)\n",
                             host_err.c_str(), (unsigned long long) (bytes_ >> 20));
            } else {
                err = "native embedding: failed to pin " + std::to_string(bytes_ >> 20) +
                      " MiB in host memory (" + host_err + "); VRAM fallback also failed (" + vram_err + ")";
                return false;
            }
        }
        type_ = (int) t->type;
        n_embd_ = n_embd;
        n_vocab_ = n_vocab;
#ifdef STRATA_Q4_LITE
        {
            std::lock_guard<std::mutex> lk(g_embed_ctx_mu);
            NativeEmbedState* st = embed_state_find_locked(this, true);
            embed_state_release_replicas_locked(st);
            sycl::queue& lq = dpct::get_in_order_queue();
            st->load_q = std::make_unique<sycl::queue>(lq.get_context(), lq.get_device(),
                                                       sycl::property::queue::in_order{});
            st->primary_host = host_;
            st->primary_dev = dev_;
            st->bytes = bytes_;
        }
#endif
        return true;
    } catch (const std::exception& e) {
        err = std::string("native embedding: ") + e.what();
        return false;
    }
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

#ifdef STRATA_Q4_LITE
bool native_embed_ensure_context(void* stream) {
    const NativeEmbed* ne = g_embed;
    if (ne == nullptr || ne->bytes() == 0) return true;
    sycl::queue* q = strata::q_of(stream);
    if (q == nullptr) return true;
    const void* pdev = nullptr;
    void* phost = nullptr;
    uint64_t pbytes = 0;
    {
        std::lock_guard<std::mutex> lk(g_embed_ctx_mu);
        NativeEmbedState* st = embed_state_find_locked(ne, false);
        if (!st || st->primary_dev == nullptr || st->bytes == 0) return true;
        pdev = st->primary_dev;
        phost = st->primary_host;
        pbytes = st->bytes;
    }
    bool ok = false;
    (void) resolve_embed_ptr(ne, pdev, phost, pbytes, *q, &ok);
    return ok;
}

#endif
void NativeEmbed::gather_dev(const int32_t* tokens, int64_t n_tok, float* out, void* stream) const {
#ifdef STRATA_Q4_LITE
    const void* tbl = dev_;
    if (sycl::queue* q = strata::q_of(stream)) {
        tbl = resolve_embed_ptr(this, dev_, host_, bytes_, *q);
    }
    strata::kernels::iq_embed_rows(type_, tbl, row_, tokens, n_tok, n_embd_, out, stream);
#else
    strata::kernels::iq_embed_rows(type_, dev_, row_, tokens, n_tok, n_embd_, out, stream);
#endif
}

void NativeEmbed::gather_one(int64_t token, float* out, void* stream) const {
#ifdef STRATA_Q4_LITE
    const void* tbl = dev_;
    if (sycl::queue* q = strata::q_of(stream)) {
        tbl = resolve_embed_ptr(this, dev_, host_, bytes_, *q);
    }
    strata::kernels::iq_dequant_f32(type_, (const uint8_t*) tbl + (size_t) token * row_, n_embd_, out, stream);
#else
    strata::kernels::iq_dequant_f32(type_, (const uint8_t*) dev_ + (size_t) token * row_, n_embd_, out, stream);
#endif
}

}  // namespace strata::core
