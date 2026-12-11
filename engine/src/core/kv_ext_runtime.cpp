#include "strata/core/kv_ext_runtime.hpp"

#if !defined(STRATA_KV_EXT_HOST_ONLY)
#include "strata/core/layer.hpp"
#include "strata/core/layout.hpp"
#include "strata/kernels/kv_fp8.hpp"
#endif
#if defined(STRATA_HAS_KV_EXT)
#include "strata/core/on_device.hpp"
#include "strata/core/session.hpp"
#include "strata/kernels/kv_kvarn.hpp"
#include "strata/kernels/qsa_ext_attn.hpp"
#endif

#include <algorithm>
#include <bit>
#include <charconv>
#include <cstdlib>
#include <limits>

namespace strata::core {
using namespace kernels;

namespace {
KvExtPolicy extended_policy;

#if !defined(STRATA_KV_EXT_HOST_ONLY)
const KvExtFormatTraits* base_kv_format(std::string_view name) {
    if (name == "q4") name = "q4_0";
    for (const auto& traits : kKvExtFormats) if (traits.name == name) return &traits;
    return nullptr;
}

const KvExtFormatTraits* side_format(std::string_view name) {
    const auto* traits = base_kv_format(name);
    return traits && traits->format != KvExtFormat::K8V4 ? traits : nullptr;
}

const char* resolve_kv_sides(const KvExtOptions& options, const KvExtFormatTraits*& format) {
    if (!options.k && !options.v) return nullptr;
    const auto k8v4 = format->format == KvExtFormat::K8V4;
    const auto* k = options.k ? side_format(*options.k) : k8v4 ? kv_ext_traits(KvExtFormat::Int8) : format;
    const auto* v = options.v ? side_format(*options.v) : k8v4 ? kv_ext_traits(KvExtFormat::Q4_0) : format;
    if (!k) return "invalid --k cache type (use fp16, int8, fp8, q4_0 or kvarn2 through kvarn8)";
    if (!v) return "invalid --v cache type (use fp16, int8, fp8, q4_0 or kvarn2 through kvarn8)";
    if (k->format == v->format) format = k;
    else if (k->format == KvExtFormat::Int8 && v->format == KvExtFormat::Q4_0)
        format = kv_ext_traits(KvExtFormat::K8V4);
    else if (k->is_kvarn && v->is_kvarn)
        format = kv_ext_traits(kv_ext_kvarn_format_for_pair(k->k_bits, v->v_bits));
    else return "unsupported --k/--v combination (use matching types, int8/q4_0, or two KVarN types)";
    return nullptr;
}
#endif
}

void qsa_set_kv_extended(const KvExtPolicy& policy) { extended_policy = policy; }
const KvExtPolicy& qsa_extended_policy() { return extended_policy; }

bool qsa_kv_extended() {
#if defined(STRATA_HAS_KV_EXT)
    const auto* format = kv_ext_traits(extended_policy.format);
    return extended_policy.tail_tokens || (format && format->is_kvarn);
#else
    return false;
#endif
}

const char* validate_kv_ext_capability(std::string_view architecture, const ModelGeometry& g,
                                      const QsaShapes& s, const KvExtPolicy& policy, const KvExtRoutes& routes) {
#if defined(STRATA_HAS_KV_EXT)
    if (architecture != "q4_lite" || g.family != ModelFamily::Qwen4Exp || g.qsa_interval != 4 ||
        g.n_layers != 40 || g.idx_q_heads != 4 || g.idx_top_k <= 0)
        return "extended KV requires the registered Qwen4 q4_lite QSA/indexer architecture";
    if (s.n_head != 16 || s.n_head_kv != 2 || s.head_dim != 256 || s.page_size != 4 ||
        s.idx_dim != 128 || s.idx_block != 4)
        return "extended KV requires q4_lite head, page and indexer geometry";
    if (policy.cuda_sm < 75) return "extended KV requires CUDA SM 75 or newer on every owner";
    if (policy.streaming) return "extended KV requires full GPU residency (--kv-resident 0)";
    if (routes.batch > 1 || routes.pipeline_windows > 0)
        return "extended KV requires single-slot, non-pipelined verification";
    if (routes.short_attention || routes.loop_adapter)
        return "extended KV does not support the requested attention or loop adapter";
    if (routes.tree_verify) return "extended KV does not support tree verification (STRATA_UBTREE)";
    return nullptr;
#else
    (void) architecture; (void) g; (void) s; (void) policy; (void) routes;
    return "extended KV requires a build with CUDA extended KV support";
#endif
}

bool kv_ext_tree_requested() {
    const char* mode = std::getenv("STRATA_UBTREE");
    return mode && std::atoi(mode) > 0;
}

bool KvExtOptions::parse(std::string_view option, std::string_view value) {
    if (value.empty()) return false;
    uint32_t n = 0;
    const auto parsed = std::from_chars(value.data(), value.data() + value.size(), n);
    if (parsed.ec != std::errc{} || parsed.ptr != value.data() + value.size()) return false;
    if (option == "--kv-tail") tail = n;
    else if (option == "--kv-tail-tokens") tail_alias = n;
    else if (option == "--kv-kvarn-iters") iterations = n;
    else return false;
    return true;
}

const char* configure_kv_ext(std::string& name, const KvExtOptions& options, int64_t max_context,
                            int64_t resident, int primary, std::span<const int> split,
                            const KvExtRoutes& routes, KvExtPolicy& policy) {
#if defined(STRATA_KV_EXT_HOST_ONLY)
    (void) name; (void) options; (void) max_context; (void) resident;
    (void) primary; (void) split; (void) routes; (void) policy;
    return "K/V configuration requires a GPU engine";
#else
    policy = {};
    qsa_set_kv_extended(policy);
    if (name == "q4") name = "q4_0";
    const auto* found = base_kv_format(name);
    constexpr auto fp8 = KvExtFormat::Fp8;
#if defined(STRATA_KV_FP8)
    constexpr const char* invalid_format = "--kv must be fp16, int8, fp8, q4_0, k8v4 or kvarn2 through kvarn8";
#else
    constexpr const char* invalid_format = "--kv must be fp16, int8, q4_0, k8v4 or kvarn2 through kvarn8";
#endif
    if (!found) return invalid_format;
    if (const char* why = resolve_kv_sides(options, found)) return why;
    name = found->name;
#if defined(STRATA_KV_FP8)
    kv_set_fp8(found->format == fp8);
#else
    if (found->format == fp8)
        return options.k || options.v ? "fp8 cache requires a build with FP8 KV support" : invalid_format;
#endif
#if defined(STRATA_HAS_KV_EXT)
    if (found->is_kvarn && !kv_ext_kvarn_pair_compiled(found->k_bits, found->v_bits))
        return found->k_bits < found->v_bits
            ? "KVarN pair was not compiled (rebuild with -DSTRATA_KVARN_ALL_PAIRS=ON)"
            : "KVarN pair was not compiled (rebuild with -DSTRATA_KVARN_K_GE_V=ON or -DSTRATA_KVARN_ALL_PAIRS=ON)";
#endif
    const auto legacy = found->draft_format;
    qsa_set_kv_int8(legacy == KvExtFormat::Int8 || legacy == fp8);
    qsa_set_kv_q4(legacy == KvExtFormat::Q4_0);
    qsa_set_kv_hybrid(legacy == KvExtFormat::K8V4);
    const char* rot = std::getenv("STRATA_KV_ROT");
    const bool rotate = rot && rot[0] == '1';
    qsa_set_kv_int8_rotate(rotate);
    if (rotate && name == "int8")
        std::fprintf(stderr, "strata generate: STRATA_KV_ROT=1: INT8 K/V through the Hadamard rotation (opt-in)\n");
    if (resident < 0) return "--kv-resident must be >= 0";
    qsa_set_kv_resident(resident);
    if (!(found->is_kvarn || options.tail || options.tail_alias || options.iterations)) return nullptr;

    if (options.tail && options.tail_alias && options.tail != options.tail_alias)
        return "--kv-tail and --kv-tail-tokens disagree";
    const auto tail = options.tail ? options.tail : options.tail_alias;
    KvExtPolicy raw{};
    raw.format = found->format;
    if (max_context > 0 && max_context <= INT32_MAX) raw.max_context = static_cast<uint32_t>(max_context);
    raw.has_tail = tail.has_value();
    raw.tail_tokens = tail.value_or(0);
    raw.has_iterations = options.iterations.has_value();
    raw.iterations = options.iterations.value_or(0);
    const auto& g = kCompiledGeometry;
#if defined(STRATA_HAS_KV_EXT)
    raw.streaming = raw.max_context && qsa_kv_streams(g, raw.max_context);
    if (found->is_kvarn || raw.tail_tokens) {
        auto sm = [](int dev) {
            cudaDeviceProp prop{};
            return cudaGetDeviceProperties(&prop, dev) == cudaSuccess ?
                static_cast<uint32_t>(10 * prop.major + prop.minor) : 0u;
        };
        raw.cuda_sm = sm(primary);
        for (int dev : split) raw.cuda_sm = std::min(raw.cuda_sm, sm(dev));
    }
#else
    (void) primary; (void) split;
#endif
    if (found->is_kvarn || raw.tail_tokens)
        if (const char* why = validate_kv_ext_capability(kGeometryName, g, qsa_shapes(g), raw, routes))
            return why;
    switch (kv_ext_validate_policy(raw, policy)) {
        case KvExtPolicyError::None: break;
        case KvExtPolicyError::Context: return "invalid --max-context";
        case KvExtPolicyError::Tail: return "--kv-tail must be 0 or a multiple of 128 within --max-context";
        case KvExtPolicyError::Format: return "this format cannot use a nonzero --kv-tail";
        case KvExtPolicyError::Architecture: return "extended KV requires CUDA SM 75 or newer on every owner";
        case KvExtPolicyError::Streaming: return "extended KV requires full GPU residency (--kv-resident 0)";
        case KvExtPolicyError::Iterations: return "only KVarN accepts nonzero --kv-kvarn-iters (8 or 16)";
        case KvExtPolicyError::Ring: return "exact ring capacity overflows";
    }
#if defined(STRATA_HAS_KV_EXT)
    qsa_set_kv_extended(policy);
#endif
    return nullptr;
#endif
}

bool FollowLogitDump::open(const std::string& path, uint32_t vocab) {
    static_assert(std::endian::native == std::endian::little);
    static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);
    file_.reset(std::fopen(path.c_str(), "wb"));
    if (!file_) return false;
    row_.resize(vocab);
    const uint32_t header[] = {1, vocab};
    return write("STRLOGIT", 8) && write(header, sizeof(header)) &&
           write(&count_, sizeof(count_)) && std::fflush(file_.get()) == 0;
}

bool FollowLogitDump::append(uint64_t q_pos, uint32_t target) {
    const uint64_t location[] = {0, q_pos};
    const uint32_t token[] = {target, 0};
    if (target >= row_.size() || !write(location, sizeof(location)) || !write(token, sizeof(token)) ||
        !write(row_.data(), row_.size() * sizeof(float))) return false;
    ++count_;
    return true;
}

bool FollowLogitDump::flush_count() {
    if (count_ == flushed_) return true;
    std::fpos_t end;
    if (std::fgetpos(file_.get(), &end) != 0 || std::fseek(file_.get(), 16, SEEK_SET) != 0 ||
        !write(&count_, sizeof(count_)) || std::fflush(file_.get()) != 0 ||
        std::fsetpos(file_.get(), &end) != 0) return false;
    flushed_ = count_;
    return true;
}

bool FollowLogitDump::write(const void* data, size_t bytes) {
    return std::fwrite(data, 1, bytes, file_.get()) == bytes;
}

void report_kv_ext_allocation(const ModelGeometry& g, std::span<const SessionState* const> owners) {
#if defined(STRATA_HAS_KV_EXT)
    uint64_t mapped = 0, reserved = 0, ring = 0;
    for (const auto* owner : owners) {
        for (int64_t i = 0; i < owner->owned_qsa_count; ++i) {
            const auto& layer = owner->qsa_states[owner->qsa_ord0 + i];
            qsa_extended_allocation(layer, g, mapped, reserved);
            if (layer.extended) ring = layer.extended->layout.ring_capacity;
        }
    }
    const auto& policy = qsa_extended_policy();
    const auto* format = kv_ext_traits(policy.format);
    std::printf("INFO kv_extended=%s bits=%u", format->name.data(), format->k_bits);
    if (format->k_bits != format->v_bits) std::printf(" v_bits=%u", format->v_bits);
    std::printf(" T=%u R=%u I=%u ring_cap=%llu kv_mapped_bytes=%llu kv_reserved_bytes=%llu\n",
                policy.tail_tokens, policy.rewind_horizon, policy.iterations,
                (unsigned long long) ring, (unsigned long long) mapped, (unsigned long long) reserved);
#else
    (void) g; (void) owners;
#endif
}

void report_kv_ext_attention(int device) {
#if defined(STRATA_HAS_KV_EXT)
    const OnDevice on(device);
    const auto counters = kv_ext_attn_counters_read();
    std::fprintf(stderr, "strata serve: extended attention CUDA%d simt_launches_total=%llu tc_launches_total=%llu\n",
                 device, (unsigned long long) counters.simt, (unsigned long long) counters.tensor_core);
#else
    (void) device;
#endif
}

void report_kv_ext_prefill_attention(bool timing) {
#if defined(STRATA_HAS_KV_EXT)
    if (!timing || !qsa_kv_extended()) return;
    const auto counters = kv_ext_attn_counters_read();
    std::fprintf(stderr, "strata prefill: extended KV routes, Tensor-Core=%llu SIMT=%llu (cumulative)\n",
                 (unsigned long long) counters.tensor_core, (unsigned long long) counters.simt);
#else
    (void) timing;
#endif
}

#if defined(STRATA_HAS_KV_EXT)
bool prepare_extended_prompt(const QsaExtendedKv& ext, const float* k, const float* v,
                             uint16_t* k_exact, uint16_t* v_exact, const int32_t* steps,
                             uint32_t pos, uint32_t rows, cudaStream_t stream, bool rotate,
                             strata::kernels::KvExtAppend& append, std::string& err) {
    using namespace strata::kernels;
    KvExtState state{};
    const auto& d = ext.binding;
    // The host packer launches exactly the newly eligible groups. Read the
    // epoch on this stream so restores and graph replays share one authority.
    if (cudaMemcpyAsync(&state, d.state, sizeof(state), cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
        cudaStreamSynchronize(stream) != cudaSuccess || state.status || state.committed_end != pos) {
        err = "prefill: invalid extended KV state at position " + std::to_string(pos);
        return false;
    }
    append = {pos, pos + rows, state.epoch};
    const KvExtCurrent current{k_exact, v_exact};
    const bool prepared = rotate
        ? kv_ext_prepare_window(ext.desc, ext.append, ext.query, current, steps, rows, 0, k, v, stream, true) == cudaSuccess
        : kv_ext_stage_fp16_from_fp32(d.state, k, v, k_exact, v_exact, uint64_t{rows} * 512, stream) == cudaSuccess &&
          kv_ext_bind_step(ext.desc, ext.append, ext.query, current, steps, rows, nullptr, 0, stream) == cudaSuccess &&
          kv_ext_prepare_host(ext.desc, append, stream) == cudaSuccess;
    if (!prepared ||
        (kv_ext_group_size(d) &&
         kvarn_seal_eligible_host(ext.desc, append, current, 2, 256, d.tail_tokens, stream,
                                  static_cast<KvExtFormat>(d.format)) != cudaSuccess)) {
        err = "prefill: extended KV append failed";
        return false;
    }
    return true;
}

bool attend_extended_prompt(const QsaExtendedKv& ext, const float* q, const int32_t* ids, const int32_t* steps,
                            float* output, float* scratch, const strata::kernels::QsaShapes& shape,
                            int64_t cap, int64_t batch, int64_t rows, cudaStream_t stream) {
    using namespace strata::kernels;
    const auto format = static_cast<KvExtFormat>(ext.binding.format);
    if (qsa_ext_prompt_batch(q, ext.query, ids, cap, shape, output, rows, stream, format)) return true;
    const int64_t width = shape.n_head * shape.head_dim;
    for (int64_t first = 0; first < rows; first += batch) {
        if (kv_ext_set_query_steps(ext.query, steps + first * kStepCount, stream) != cudaSuccess) return false;
        qsa_ext_decode_batch(q + first * width, ext.query, ids + first * cap, cap, shape,
                             output + first * width, scratch, std::min(batch, rows - first), stream, format);
    }
    return true;
}

bool commit_extended_prompt(const QsaState& st, strata::kernels::KvExtAppend append,
                            const uint16_t* k, const uint16_t* v, cudaStream_t stream) {
    using namespace strata::kernels;
    const auto* desc = st.extended->desc;
    return kv_ext_commit_exact_host(desc, append, {k, v}, 512, stream) == cudaSuccess &&
           kv_ext_publish_host(desc, append, stream) == cudaSuccess &&
           qsa_extended_copy_status(st, stream);
}
#endif

} // namespace strata::core
