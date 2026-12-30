#pragma once
// model_ops_sm120.cuh — what hy41_sm120.cuh, nemochonk_sm120.cuh, qwen4_sm120.cuh and dsv41_sm120.cuh share. Include one of those, not this file.
//
// A model header names every operation of its model once, with the exact matrix shape and the weight formats that the model is shipped in. An
// entry point checks a call against that description, picks a configuration for the card and calls the kernel of the format's family. There is
// no fallback: a shape or format that the operation does not have is refused.
//
//   using namespace strata::cuda::sm120;
//   models::Device dev;  models::init_device(&dev);                                     // once; reads the device properties, no environment
//   models::register_codebook(&dev, WeightFormat::IQ2_XXS, magnitudes, 256, 8, unit);          // once per codebook format that the file uses
//   GroupedGemv<ActQ81> g{};                                                            // N and K may stay 0: the operation knows them
//   g.experts = {ptr, ids, 16};  g.x = {q8, meta};  g.y = y;  g.M = 1;  g.shared_x = true;
//   hy41::moe_routed_gate_up(dev, WeightFormat::IQ2_XXS, g, stream, /*pdl=*/true);
//
// To use another configuration than the default, for example one from the tuning tables:
//   models::Plan p = hy41::moe_routed_gate_up.plan<ActQ81>(dev, WeightFormat::IQ2_XXS, /*M=*/1, /*experts=*/16);
//   p.iq_config.items = 2;
//   hy41::moe_routed_gate_up(dev, WeightFormat::IQ2_XXS, g, stream, true, &p);
//
// Only what is called gets compiled, but a call compiles every format that the operation is listed with. only<>() limits that, and it also opens
// the formats that are not part of the model's own list (Op::extra):
//   hy41::moe_routed_down.only<models::formats(WeightFormat::IQ3_XXS)>(dev, WeightFormat::IQ3_XXS, g, stream, true);
//
// RETURN VALUES (nothing is launched unless it is cudaSuccess)
//   cudaErrorInvalidValue           the operation does not have this format, or M, N, K, the number of experts or an address is wrong
//   cudaErrorNotSupported           the operation has this format, but the kernel family does not take this activation type
//   cudaErrorInvalidResourceHandle  the format needs a codebook that was not registered
//
// PDL. Every default is the order "wait, fence, trigger", which is safe in every chain. allow_early_trigger() switches a plan to the order
// "trigger, wait". It is allowed only if every later kernel that reads what the kernel in front of this one wrote does so after its own wait, or
// if there is no such kernel. Otherwise that later kernel can read stale data, on large cards in particular.

#include "act_quant_sm120.cuh"
#include "dense_sm120.cuh"
#include "glue_sm120.cuh"
#include "indexer_sm120.cuh"
#include "iq_sm120.cuh"
#include "kv_fp16_q8_sm120.cuh"
#include "kv_fp8_sm120.cuh"
#include "q4_sm120.cuh"

#include <type_traits>

namespace strata::cuda::sm120 {

enum class WeightFormat : unsigned char { IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_XS, Q4_K, Q4_0, Q6_K, Q8_0, BF16, F32, MXFP4 };

namespace models {

constexpr int kQuants = 13;
template <class... Q>
constexpr std::uint32_t formats(Q... q) {
    return (... | (std::uint32_t{1} << static_cast<int>(q)));
}
constexpr std::uint32_t kAnyFormat = 0xFFFFFFFFu;
constexpr std::uint32_t kCodebookFormats = formats(WeightFormat::IQ2_XXS, WeightFormat::IQ2_XS, WeightFormat::IQ2_S, WeightFormat::IQ3_XXS, WeightFormat::IQ3_S);

// Wave 0 Safety Guardrail (Patch 5):
// Strata's public GGUF codebooks for IQ2_XXS/IQ2_XS/IQ2_S ({8, 25, 43}) and IQ3_XXS ({4, 12, 20, 28, 36, 44, 52, 62})
// contain even magnitudes. Wave-1 IQ kernels (iq_decode_m1, iq_verify, iq_gemv_fp32) force bit 0 = 1 on every magnitude,
// silently corrupting outputs by ~2% rel_l2. These formats MUST route strictly to Wave-2 iq_sm120.cuh / iq_single_sm120.cuh / iq_groups_sm120.cuh.
constexpr std::uint32_t kEvenLevelIqFormats =
    formats(WeightFormat::IQ2_XXS, WeightFormat::IQ2_XS, WeightFormat::IQ2_S, WeightFormat::IQ3_XXS);

constexpr bool is_even_level_iq(WeightFormat q) {
    return (formats(q) & kEvenLevelIqFormats) != 0;
}

template <WeightFormat Q>
constexpr void assert_wave1_iq_allowed() {
    static_assert((formats(Q) & kEvenLevelIqFormats) == 0,
                  "Wave-1 IQ kernels silently corrupt even-level codebooks (IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS); "
                  "route strictly to Wave-2 iq_sm120.cuh / iq_single_sm120.cuh / iq_groups_sm120.cuh");
}

constexpr const char* name_of(WeightFormat q) {
    constexpr const char* names[kQuants] = {"IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ3_XXS", "IQ3_S", "IQ4_XS", "Q4_K", "Q4_0", "Q6_K", "Q8_0", "BF16", "F32", "MXFP4"};
    return names[static_cast<int>(q)];
}
// Bytes of one matrix row in the file's own layout. K is a multiple of 256.
constexpr std::size_t row_bytes(WeightFormat q, int K) {
    constexpr int per_256[kQuants] = {66, 74, 82, 98, 110, 136, 144, 144, 210, 272, 512, 1024, 136};
    return static_cast<std::size_t>(K / 256) * static_cast<std::size_t>(per_256[static_cast<int>(q)]);
}

// ============================================================================
// Per device: the card and the registered codebooks. The caller owns it; the pack has no global state.
// ============================================================================
struct Device {
    Card card;
    std::uint32_t registered = 0;  // formats() bits
    std::uint32_t odd_levels = 0;  // formats() bits of the codebooks in which every magnitude is odd
    iq::Book book[6];              // indexed by WeightFormat, IQ2_XXS ... IQ4_XS
    std::int8_t levels[16] = {};   // IQ4_XS
};

inline cudaError_t init_device(Device* d, int device = 0) { return query_card(&d->card, device); }
// False before init_device(). Every plan asks first, because the default configurations divide by the number of SMs.
inline bool has_card(const Device& d) { return d.card.sm_count > 0; }

// magnitudes: codes x weights bytes, as the loader has them. unit: the constant factor of the format. Uses device memory; release_device() frees it.
// Waits for the device.
inline cudaError_t register_codebook(Device* d, WeightFormat q, const std::uint8_t* magnitudes, int codes, int weights, float unit) {
    if ((formats(q) & kCodebookFormats) == 0 || (d->registered & formats(q)) != 0) return cudaErrorInvalidValue;
    cudaError_t e = iq::register_book(static_cast<iq::Format>(q), magnitudes, codes, weights, unit, &d->book[static_cast<int>(q)]);
    if (e != cudaSuccess) return e;
    d->registered |= formats(q);
    std::uint8_t all = 1;
    for (std::size_t i = 0; i < static_cast<std::size_t>(codes) * static_cast<std::size_t>(weights); ++i) all = static_cast<std::uint8_t>(all & magnitudes[i]);
    if (all != 0) d->odd_levels |= formats(q);
    // A plain cudaMemcpy of pageable memory may return before the bytes have arrived, and a kernel on a non-blocking stream would not wait for it.
    return cudaDeviceSynchronize();
}
// May a caller run a Wave-1 kernel for IQ2 or IQ3 (iq_decode_m1, iq_verify, iq_gemv_fp32) on weights of this format? They set the lowest bit of every
// magnitude, so with even magnitudes in the codebook their results are about 2% off without any error. The pack never launches them, and its own kernels
// take every magnitude from 1 to 63. Even-level Strata GGUF formats (IQ2_XXS/XS/S, IQ3_XXS) are unconditionally refused here as well as at compile time
// via assert_wave1_iq_allowed<Q>(). This says nothing about the order of the block fields, which Wave 1 has its own of for IQ2_S.
inline bool wave1_can_decode(const Device& d, WeightFormat q) {
    if (is_even_level_iq(q)) return false;
    return (formats(q) & kCodebookFormats & d.registered & d.odd_levels) != 0;
}
// IQ4_XS: the 16 signed levels.
inline cudaError_t register_levels(Device* d, const std::int8_t levels[16]) {
    const cudaError_t e = iq::register_levels(levels, &d->book[static_cast<int>(WeightFormat::IQ4_XS)]);
    if (e != cudaSuccess) return e;
    for (int i = 0; i < 16; ++i) d->levels[i] = levels[i];
    d->registered |= formats(WeightFormat::IQ4_XS);
    return e;
}
inline cudaError_t release_device(Device* d) {
    cudaError_t first = cudaSuccess;
    for (iq::Book& b : d->book) {
        const cudaError_t e = iq::release_book(&b);
        if (first == cudaSuccess) first = e;
    }
    d->registered = 0;
    d->odd_levels = 0;
    return first;
}

// ============================================================================
// Matrix products
// ============================================================================
struct Op {
    const char* name;      // as in the shape list
    int N, K;
    int experts, top_k;    // 0: one dense matrix. groups > 0: that many matrices in one launch, each with its own rows
    int groups;
    std::uint32_t listed;  // the formats of the model
    std::uint32_t extra;   // further formats that kernels were tuned for at this shape; compiled only if the caller names them
    constexpr int most_slots() const { return top_k > 0 ? 8 * top_k : groups > 0 ? groups : 1; }
};
constexpr Op routed(const char* name, int N, int K, int experts, int top_k, std::uint32_t listed, std::uint32_t extra = 0) { return {name, N, K, experts, top_k, 0, listed, extra}; }
constexpr Op dense_op(const char* name, int N, int K, std::uint32_t listed, std::uint32_t extra = 0) { return {name, N, K, 0, 0, 0, listed, extra}; }

enum class Family : unsigned char { kNone, kIq, kQ4, kDense };

// Which kernel family multiplies this format with this activation type.
template <class Act>
constexpr Family family_of(WeightFormat q) {
    constexpr bool kQ8 = std::is_same<Act, ActQ81>::value, kF = std::is_same<Act, ActF32>::value, kQ16 = std::is_same<Act, ActQ16>::value, kFused = std::is_same<Act, q4::ActF32ToQ81>::value;
    switch (q) {
        case WeightFormat::IQ2_XXS: case WeightFormat::IQ2_XS: case WeightFormat::IQ2_S: case WeightFormat::IQ3_XXS: case WeightFormat::IQ3_S: return kQ8 || kF ? Family::kIq : Family::kNone;
        case WeightFormat::IQ4_XS: return kQ8 || kF ? Family::kIq : kQ16 ? Family::kDense : Family::kNone;
        case WeightFormat::Q4_K: case WeightFormat::Q4_0: return kQ8 || kF || kFused ? Family::kQ4 : Family::kNone;
        case WeightFormat::Q8_0: return kQ8 || kF || kQ16 ? Family::kDense : Family::kNone;
        case WeightFormat::Q6_K: return kQ8 || kQ16 ? Family::kDense : Family::kNone;
        case WeightFormat::BF16: case WeightFormat::F32: return kF ? Family::kDense : Family::kNone;
        default: return Family::kNone;
    }
}
constexpr dense::Fmt dense_format(WeightFormat q) {
    return q == WeightFormat::BF16 ? dense::Fmt::BF16 : q == WeightFormat::F32 ? dense::Fmt::F32 : q == WeightFormat::Q8_0 ? dense::Fmt::Q8_0 : q == WeightFormat::Q6_K ? dense::Fmt::Q6_K : dense::Fmt::IQ4_XS;
}

// The activation type of a launch, and whether it has rows at all.
enum class Activations : unsigned char { kNone, kQ81, kQ16, kF32, kF32ToQ81 };
template <class Act>
constexpr Activations activations_of() {
    return std::is_same<Act, ActQ81>::value ? Activations::kQ81 : std::is_same<Act, ActQ16>::value ? Activations::kQ16 : std::is_same<Act, ActF32>::value ? Activations::kF32
         : std::is_same<Act, q4::ActF32ToQ81>::value ? Activations::kF32ToQ81 : Activations::kNone;
}
inline bool has_rows(const ActQ81& a) { return a.q != nullptr && a.meta != nullptr; }
inline bool has_rows(const ActQ16& a) { return a.q != nullptr && a.meta != nullptr; }
inline bool has_rows(const ActF32& a) { return a.x != nullptr; }
inline bool has_rows(const q4::ActF32ToQ81& a) { return a.x != nullptr; }

// A configuration for one operation, format, activation type, M, number of experts and card. Make it once per shape and reuse it; any member may be changed.
struct Plan {
    cudaError_t status = cudaErrorInvalidValue;  // cudaSuccess: the plan can be launched
    WeightFormat quant = WeightFormat::IQ2_XXS;
    Family family = Family::kNone;
    Activations act = Activations::kNone;
    int M = 0, N = 0, K = 0, experts = 0;
    bool sum = false;
    iq::Config iq_config;        // the member that belongs to `family` counts
    q4::Config q4_config;
    dense::Config dense_config;
};

// experts: expert slots of one launch, 1 for a dense matrix. sum: GroupedGemv::sum. pdl: will the launch be linked to the kernel in front?
template <const Op& op, class Act>
inline Plan make_plan(const Device& d, WeightFormat q, int M, int experts, bool sum, bool pdl) {
    Plan p;
    p.quant = q;
    p.M = M;
    p.N = op.N;
    p.K = op.K;
    p.experts = experts;
    p.sum = sum;
    p.act = activations_of<Act>();
    if (!has_card(d)) {
        p.status = cudaErrorInvalidDevice;
        return p;
    }
    if (static_cast<int>(q) >= kQuants || ((op.listed | op.extra) & formats(q)) == 0 || (M != 1 && M != 4 && M != 8) || experts < 1 || experts > op.most_slots() || (op.groups > 0 && experts != op.groups)) return p;
    p.family = family_of<Act>(q);
    if (p.family == Family::kNone || (std::is_same<Act, q4::ActF32ToQ81>::value && M != 1)) {
        p.status = cudaErrorNotSupported;
        return p;
    }
    if ((formats(q) & (kCodebookFormats | formats(WeightFormat::IQ4_XS)) & ~d.registered) != 0) {
        p.status = cudaErrorInvalidResourceHandle;
        return p;
    }
    if (p.family == Family::kIq) {
        p.iq_config = iq::default_config(d.card, d.book[static_cast<int>(q)], M, op.N, op.K, experts, sum, std::is_same<Act, ActF32>::value);
    } else if (p.family == Family::kQ4) {
        p.q4_config = q4::default_config<Act>(d.card, q == WeightFormat::Q4_K ? q4::Format::Q4_K : q4::Format::Q4_0, M, op.N, op.K, experts, pdl, /*early_trigger=*/false, sum, /*list=*/op.top_k > 0 || op.groups > 0);
    } else {
        p.dense_config = dense::default_config<Act>(d.card, dense_format(q), M, op.N, op.K, experts, sum);
        if (q == WeightFormat::IQ4_XS) dense::set_levels(p.dense_config, d.levels);
    }
    p.status = cudaSuccess;
    return p;
}

// Does the plan belong to a launch with these arguments?
template <const Op& op, class Act>
inline cudaError_t check_plan(const Plan& p, WeightFormat q, int M, int experts, bool sum) {
    if (p.status != cudaSuccess) return p.status;
    const bool same = p.quant == q && p.act == activations_of<Act>() && p.family == family_of<Act>(q) && p.M == M && p.N == op.N && p.K == op.K && p.experts == experts && p.sum == sum;
    return same ? cudaSuccess : cudaErrorInvalidValue;
}

// Read the condition at the top of this file before you use it.
inline void allow_early_trigger(Plan* p) {
    p->iq_config.trigger = iq::Trigger::kStart;
    p->q4_config.early_trigger = true;
    p->dense_config.order = dense::Order::kSolo;
}

// Launches one operation. plan = nullptr: the default configuration.
template <const Op& op, class Act, std::uint32_t kFormats>
inline cudaError_t run(const Device& d, WeightFormat q, GroupedGemv<Act> g, cudaStream_t stream, bool pdl, const Plan* plan) {
    (void)stream;  // unused if no format is left
    constexpr std::uint32_t kUse = kFormats == kAnyFormat ? op.listed : kFormats;
    static_assert((kUse & ~(op.listed | op.extra)) == 0, "the operation does not have one of these formats");
    const bool one_matrix = op.top_k == 0 && op.groups == 0;
    if (static_cast<int>(q) >= kQuants || (kUse & formats(q)) == 0 || (g.N != 0 && g.N != op.N) || (g.K != 0 && g.K != op.K) || g.y == nullptr || !has_rows(g.x)) return cudaErrorInvalidValue;
    if (one_matrix ? g.dense == nullptr || g.experts.ptr != nullptr : g.dense != nullptr || g.experts.ptr == nullptr || g.experts.ids == nullptr) return cudaErrorInvalidValue;
    g.N = op.N;
    g.K = op.K;
    if (one_matrix) {
        g.experts.count = 1;
        g.shared_x = true;
    } else if (op.groups > 0) {
        g.shared_x = false;  // every group multiplies its own part of the row
    }
    const Plan p = plan != nullptr ? *plan : make_plan<op, Act>(d, q, g.M, g.experts.count, g.sum, pdl);
    const cudaError_t fits = check_plan<op, Act>(p, q, g.M, g.experts.count, g.sum);
    if (fits != cudaSuccess) return fits;

    if constexpr (family_of<Act>(WeightFormat::IQ2_XXS) == Family::kIq) {
        if constexpr ((kUse & formats(WeightFormat::IQ2_XXS)) != 0) {
            if (q == WeightFormat::IQ2_XXS) return iq::launch_as<iq::Format::kIQ2_XXS>(g, p.iq_config, stream, pdl);
        }
        if constexpr ((kUse & formats(WeightFormat::IQ2_XS)) != 0) {
            if (q == WeightFormat::IQ2_XS) return iq::launch_as<iq::Format::kIQ2_XS>(g, p.iq_config, stream, pdl);
        }
        if constexpr ((kUse & formats(WeightFormat::IQ2_S)) != 0) {
            if (q == WeightFormat::IQ2_S) return iq::launch_as<iq::Format::kIQ2_S>(g, p.iq_config, stream, pdl);
        }
        if constexpr ((kUse & formats(WeightFormat::IQ3_XXS)) != 0) {
            if (q == WeightFormat::IQ3_XXS) return iq::launch_as<iq::Format::kIQ3_XXS>(g, p.iq_config, stream, pdl);
        }
        if constexpr ((kUse & formats(WeightFormat::IQ3_S)) != 0) {
            if (q == WeightFormat::IQ3_S) return iq::launch_as<iq::Format::kIQ3_S>(g, p.iq_config, stream, pdl);
        }
        if constexpr ((kUse & formats(WeightFormat::IQ4_XS)) != 0) {
            if (q == WeightFormat::IQ4_XS) return iq::launch_as<iq::Format::kIQ4_XS>(g, p.iq_config, stream, pdl);
        }
    }
    if constexpr (family_of<Act>(WeightFormat::Q4_K) == Family::kQ4) {
        if constexpr ((kUse & formats(WeightFormat::Q4_K)) != 0) {
            if (q == WeightFormat::Q4_K) return q4::launch_as<q4::Format::Q4_K>(g, p.q4_config, stream, pdl);
        }
        if constexpr ((kUse & formats(WeightFormat::Q4_0)) != 0) {
            if (q == WeightFormat::Q4_0) return q4::launch_as<q4::Format::Q4_0>(g, p.q4_config, stream, pdl);
        }
    }
    if constexpr (family_of<Act>(WeightFormat::Q8_0) == Family::kDense && (kUse & formats(WeightFormat::Q8_0)) != 0) {
        if (q == WeightFormat::Q8_0) return dense::launch_as<dense::Fmt::Q8_0>(g, p.dense_config, stream, pdl);
    }
    if constexpr (family_of<Act>(WeightFormat::Q6_K) == Family::kDense && (kUse & formats(WeightFormat::Q6_K)) != 0) {
        if (q == WeightFormat::Q6_K) return dense::launch_as<dense::Fmt::Q6_K>(g, p.dense_config, stream, pdl);
    }
    if constexpr (family_of<Act>(WeightFormat::IQ4_XS) == Family::kDense && (kUse & formats(WeightFormat::IQ4_XS)) != 0) {
        if (q == WeightFormat::IQ4_XS) return dense::launch_as<dense::Fmt::IQ4_XS>(g, p.dense_config, stream, pdl);
    }
    if constexpr (family_of<Act>(WeightFormat::BF16) == Family::kDense && (kUse & formats(WeightFormat::BF16)) != 0) {
        if (q == WeightFormat::BF16) return dense::launch_as<dense::Fmt::BF16>(g, p.dense_config, stream, pdl);
    }
    if constexpr (family_of<Act>(WeightFormat::F32) == Family::kDense && (kUse & formats(WeightFormat::F32)) != 0) {
        if (q == WeightFormat::F32) return dense::launch_as<dense::Fmt::F32>(g, p.dense_config, stream, pdl);
    }
    return cudaErrorNotSupported;
}

// What the model headers export: one object per operation, called like a function.
template <const Op& op>
struct Product {
    template <class Act>
    cudaError_t operator()(const Device& d, WeightFormat q, const GroupedGemv<Act>& g, cudaStream_t stream, bool pdl, const Plan* plan = nullptr) const {
        return run<op, Act, kAnyFormat>(d, q, g, stream, pdl, plan);
    }
    template <std::uint32_t kFormats, class Act>
    cudaError_t only(const Device& d, WeightFormat q, const GroupedGemv<Act>& g, cudaStream_t stream, bool pdl, const Plan* plan = nullptr) const {
        return run<op, Act, kFormats>(d, q, g, stream, pdl, plan);
    }
    template <class Act>
    Plan plan(const Device& d, WeightFormat q, int M, int experts = 1, bool sum = false, bool pdl = true) const {
        return make_plan<op, Act>(d, q, M, experts, sum, pdl);
    }
    static constexpr const Op& shape() { return op; }
};
template <const Op&... op> struct OpList {};  // all operations of a model, for loops over them at compile time

// ============================================================================
// The routed experts of M tokens, from the picks of the router to the gate-weighted sum
// ============================================================================
// Every token has its own top_k experts (glue::SlotForm::kPairs). For M > 1 the top_k * M slots of all tokens go into one launch per matrix, and
// every slot reads its own copy of its token's row.
//   M = 1   [quantise x] -> gate/up or w1 -> activation -> down or w2 with the gates
//   M > 1   copy the rows -> quantise -> gate/up or w1 -> activation -> down or w2 -> gate-weighted sum
// The matrix products run with M = 1. With the codebook formats every token gets the same rows, bit for bit, as in a launch of its own; with Q4_K they
// can differ in the last places.
// Plans of your own: up_plan = <gate/up or w1>.plan<ActQ81>(dev, format, 1, top_k * M, false), down_plan = <down or w2>.plan<ActQ81>(dev, format, 1, top_k * M, M == 1).
// The last argument is `sum`: for M = 1 the product adds up the experts itself, for M > 1 a kernel behind it does.
struct RoutedExperts {
    const std::uint8_t* const* up;    // device, [experts]: the address of every expert's gate/up (or w1) matrix
    const std::uint8_t* const* down;  // the same for down (or w2)
    const std::int32_t* ids;          // [M][top_k], as router() with kPairs writes them
    const float* gate;                // [M][top_k]
    const float* x;                   // [M][K of up]; may be null if x_q8 is given and M = 1
    ActQ81 x_q8;                      // the same row, already quantised; used for M = 1 only. Null: it is made from x
    glue::Out<std::int8_t> out;       // [M][N of down], FP32, quantised or both
    void* work;                       // expert_work_bytes(M) bytes, 16-byte aligned. Launches that can overlap need separate ones
};

struct ExpertWork {  // byte offsets into RoutedExperts::work
    std::size_t rows, q, meta, up, act_q, act_meta, down, bytes;
};
template <const Op& up, const Op& down>
constexpr ExpertWork expert_work(int M) {
    const std::size_t slots = static_cast<std::size_t>(up.top_k) * static_cast<std::size_t>(M), k_up = static_cast<std::size_t>(up.K), k_down = static_cast<std::size_t>(down.K);
    ExpertWork w{};
    w.q = w.rows + slots * k_up * sizeof(float);
    w.meta = w.q + slots * k_up;
    w.up = w.meta + slots * (k_up / 32) * sizeof(Q81Meta);
    w.act_q = w.up + slots * static_cast<std::size_t>(up.N) * sizeof(float);
    w.act_meta = w.act_q + slots * k_down;
    w.down = w.act_meta + slots * (k_down / 32) * sizeof(Q81Meta);
    w.bytes = w.down + slots * static_cast<std::size_t>(down.N) * sizeof(float);
    return w;
}

// M = 1 ... 8. activation(rows, out, ids, slots, stream) launches the model's activation function.
template <const Op& up, const Op& down, std::uint32_t kUp, std::uint32_t kDown, class Activation>
inline cudaError_t run_routed_experts(const Device& d, WeightFormat q_up, WeightFormat q_down, const RoutedExperts& e, int M, cudaStream_t stream, bool pdl, const Plan* up_plan, const Plan* down_plan, const Activation& activation) {
    static_assert(up.top_k > 0 && up.top_k == down.top_k && up.experts == down.experts, "two operations of the same experts");
    const auto bad = [](const void* p) { return (reinterpret_cast<std::uintptr_t>(p) & 15u) != 0; };
    const bool given = M == 1 && e.x_q8.q != nullptr && e.x_q8.meta != nullptr;
    if (M < 1 || M > 8 || e.up == nullptr || e.down == nullptr || e.ids == nullptr || e.gate == nullptr || e.work == nullptr || bad(e.work) || bad(e.x) || (!given && e.x == nullptr) || bad(e.out.f) || bad(e.out.q) ||
        bad(e.out.meta) || (e.out.f == nullptr && e.out.q == nullptr) || (e.out.q == nullptr) != (e.out.meta == nullptr)) return cudaErrorInvalidValue;
    const int slots = up.top_k * M;
    // Both plans are compared with the launch before the first kernel starts, so wrong arguments launch nothing. Only a configuration that the caller edited
    // to something its kernel does not have is noticed later, when that kernel is launched.
    const Plan first = up_plan != nullptr ? *up_plan : make_plan<up, ActQ81>(d, q_up, 1, slots, false, true);
    const Plan second = down_plan != nullptr ? *down_plan : make_plan<down, ActQ81>(d, q_down, 1, slots, M == 1, true);
    const cudaError_t up_fits = check_plan<up, ActQ81>(first, q_up, 1, slots, false), down_fits = check_plan<down, ActQ81>(second, q_down, 1, slots, M == 1);
    if (up_fits != cudaSuccess) return up_fits;
    if (down_fits != cudaSuccess) return down_fits;
    constexpr std::uint32_t kUseUp = kUp == kAnyFormat ? up.listed : kUp, kUseDown = kDown == kAnyFormat ? down.listed : kDown;
    if ((kUseUp & formats(q_up)) == 0 || (kUseDown & formats(q_down)) == 0) return cudaErrorInvalidValue;

    const ExpertWork at = expert_work<up, down>(M);
    char* const work = static_cast<char*>(e.work);
    float* const rows = reinterpret_cast<float*>(work + at.rows);
    float* const up_y = reinterpret_cast<float*>(work + at.up);
    float* const down_y = reinterpret_cast<float*>(work + at.down);
    const glue::Out<std::int8_t> x{nullptr, reinterpret_cast<std::int8_t*>(work + at.q), reinterpret_cast<Q81Meta*>(work + at.meta)};
    const glue::Out<std::int8_t> a{nullptr, reinterpret_cast<std::int8_t*>(work + at.act_q), reinterpret_cast<Q81Meta*>(work + at.act_meta)};
    bool link = pdl;
    cudaError_t error = cudaSuccess;
    const auto next = [&](cudaError_t result) {
        error = result;
        link = true;
        return result == cudaSuccess;
    };
    if (M > 1 && !next(glue::launch_repeat_rows(e.x, rows, M, up.top_k, up.K, stream, link))) return error;
    if (!given && !next(act::launch_quantize(M > 1 ? rows : e.x, x.q, x.meta, M > 1 ? slots : 1, up.K, stream, link))) return error;

    GroupedGemv<ActQ81> g{};
    g.experts = {e.up, e.ids, slots};
    g.x = given ? e.x_q8 : ActQ81{x.q, x.meta};
    g.y = up_y;
    g.M = 1;
    g.shared_x = M == 1;
    if (!next(run<up, ActQ81, kUp>(d, q_up, g, stream, link, &first))) return error;
    if (!next(activation(up_y, a, e.ids, slots, stream))) return error;

    g = GroupedGemv<ActQ81>{};
    g.experts = {e.down, e.ids, slots};
    g.x = {a.q, a.meta};
    g.M = 1;
    g.shared_x = false;
    if (M > 1) {
        g.y = down_y;
        if (!next(run<down, ActQ81, kDown>(d, q_down, g, stream, link, &second))) return error;
        glue::Router r{};
        r.ids = const_cast<std::int32_t*>(e.ids);
        r.gate = const_cast<float*>(e.gate);
        r.M = M;
        r.k = up.top_k;
        r.slots = slots;
        return glue::launch_expert_sum(down_y, r, glue::SlotForm::kPairs, down.N, e.out, stream, true);
    }
    float* const y = e.out.f != nullptr ? e.out.f : down_y;
    g.y = y;
    g.gate = e.gate;
    g.sum = true;
    if (!next(run<down, ActQ81, kDown>(d, q_down, g, stream, link, &second))) return error;
    return e.out.q != nullptr ? act::launch_quantize(y, e.out.q, e.out.meta, 1, down.N, stream, true) : cudaSuccess;
}

// ============================================================================
// Attention over an FP8 E4M3 cache
// ============================================================================
// Device memory for the partial results between the two kernels of a launch, at a multiple of 16 bytes. Launches that can overlap in time need separate ones.
//
// SIZE. The kernels cut the cache into ranges, and every range needs its own partial results. The number of ranges does NOT grow steadily with the length:
// on an RTX 5090 a sparse layer of Hy4.1 with M = 1 takes 80 ranges for 2560 tokens of an FP8 cache and 64 for 4096 tokens. So the plan of the longest length is not enough
// for the shorter ones. Use the ..._workspace_bytes(dev, M, max_len) of the model header: it goes through all lengths up to max_len.
// Every launch compares `bytes` with the configuration that it is about to use, and returns cudaErrorMemoryAllocation instead of writing past the end.
struct AttentionWorkspace {
    void* memory = nullptr;
    std::size_t bytes = 0;
};
inline std::size_t attention_bytes(int rows, int dim, int splits) {
    return kv::workspace_floats(rows, dim, splits) * sizeof(float) + static_cast<std::size_t>(rows) * static_cast<std::size_t>(splits) * sizeof(float2);
}
inline cudaError_t divide_workspace(const AttentionWorkspace& ws, int rows, int dim, int splits, kv::Workspace* out) {
    if (splits < 1 || ws.memory == nullptr || (reinterpret_cast<std::uintptr_t>(ws.memory) & 15) != 0) return cudaErrorInvalidValue;
    if (ws.bytes < attention_bytes(rows, dim, splits)) return cudaErrorMemoryAllocation;
    out->o = static_cast<float*>(ws.memory);
    out->ml = reinterpret_cast<float2*>(out->o + kv::workspace_floats(rows, dim, splits));
    return cudaSuccess;
}
// The most that any length from 1 to max_len needs, for M = 1, 4 and 8 up to the given M. 0 if M is none of these or init_device() is missing. plan(m, len) is a plan function below. It
// depends on len only through the number of tiles, except that latent caches have other constants below kv::kShortCache tokens.
// Host time: well below 1 ms for a few thousand tokens, but up to about a second for a million. Call it when you allocate, not per step.
template <class PlanOf>
inline std::size_t most_workspace(int M, int max_len, int tile, const PlanOf& plan) {
    if (M != 1 && M != 4 && M != 8) return 0;
    std::size_t most = 0;
    for (int m = 1; m <= M; m = m == 1 ? 4 : 2 * m) {
        const auto look = [&](int len) {
            const std::size_t bytes = plan(m, len).workspace_bytes;
            if (bytes > most) most = bytes;
        };
        if (max_len >= kv::kShortCache) look(kv::kShortCache - 1);
        for (std::int64_t end = tile; end < static_cast<std::int64_t>(max_len) + tile; end += tile) look(static_cast<int>(end < max_len ? end : max_len));
    }
    return most;
}

struct AttentionPlan {
    cudaError_t status = cudaErrorInvalidValue;
    kv::Config config;
    std::size_t workspace_bytes = 0;  // for exactly this M and length
};
inline AttentionPlan attention_plan(const kv::Config& c, int rows, int dim) { return {cudaSuccess, c, attention_bytes(rows, dim, c.splits)}; }
// heads x M latent queries against one latent cache.
inline AttentionPlan plan_mla(const Device& d, int heads, int M, int len) {
    if (!has_card(d)) return {cudaErrorInvalidDevice, {}, 0};
    if ((M != 1 && M != 4 && M != 8) || len < 1) return {};
    return attention_plan(kv::default_mla_config(d.card, {M, heads}, len), heads * M, kv::kLatent);
}
inline AttentionPlan plan_gqa(const Device& d, int heads, int kv_heads, int M, int len) {
    if (!has_card(d)) return {cudaErrorInvalidDevice, {}, 0};
    if ((M != 1 && M != 4 && M != 8) || len < 1) return {};
    return attention_plan(kv::default_gqa_config(d.card, {M, heads, kv_heads}, len), heads * M, kv::kGqaDim);
}
inline std::size_t mla_workspace_bytes(const Device& d, int heads, int M, int max_len) {
    return most_workspace(M, max_len, kv::kTile, [&](int m, int len) { return plan_mla(d, heads, m, len); });
}
inline std::size_t gqa_workspace_bytes(const Device& d, int heads, int kv_heads, int M, int max_len) {
    return most_workspace(M, max_len, kv::kTile, [&](int m, int len) { return plan_gqa(d, heads, kv_heads, m, len); });
}
// link: also start before the kernel in front has finished (it must not write the workspace or `out`).
template <int PARTS>
inline cudaError_t run_mla(const Device& d, int heads, const kv::MlaCache& cache, int M, const float* q, float scale, const AttentionWorkspace& ws, float* out, cudaStream_t stream, bool link, const kv::Config* config) {
    const AttentionPlan p = plan_mla(d, heads, M, cache.len);
    if (p.status != cudaSuccess) return p.status;
    kv::Config c = config != nullptr ? *config : p.config;
    if (link) c.pdl = 2;
    kv::Workspace room{};
    const cudaError_t e = divide_workspace(ws, heads * M, kv::kLatent, c.splits, &room);
    if (e != cudaSuccess) return e;
    return kv::launch_mla<PARTS>(cache, kv::MlaShape{M, heads}, q, scale, c, room, out, stream);
}
template <int PARTS>
inline cudaError_t run_gqa(const Device& d, int heads, int kv_heads, bool token_major, const kv::GqaCache& cache, int M, const float* q, float scale, const AttentionWorkspace& ws, float* out, cudaStream_t stream, bool link,
                           const kv::Config* config) {
    const AttentionPlan p = plan_gqa(d, heads, kv_heads, M, cache.len);
    if (p.status != cudaSuccess) return p.status;
    kv::Config c = config != nullptr ? *config : p.config;
    if (link) c.pdl = 2;
    kv::Workspace room{};
    const cudaError_t e = divide_workspace(ws, heads * M, kv::kGqaDim, c.splits, &room);
    if (e != cudaSuccess) return e;
    return kv::launch_gqa<PARTS>(cache, kv::GqaShape{M, heads, kv_heads, token_major}, q, scale, c, room, out, stream);
}

// The same over an FP16 or a Q8_0 cache (kv_fp16_q8_sm120.cuh). One plan serves both formats: it depends on the length, not on the format.
struct WideAttentionPlan {
    cudaError_t status = cudaErrorInvalidValue;
    kv::HalfConfig config;
    std::size_t workspace_bytes = 0;  // as in AttentionPlan
};
inline WideAttentionPlan wide_plan(const kv::HalfConfig& c, int rows, int dim) { return {cudaSuccess, c, attention_bytes(rows, dim, c.splits)}; }
inline WideAttentionPlan plan_wide_mla(const Device& d, int heads, int M, int len) {
    if (!has_card(d)) return {cudaErrorInvalidDevice, {}, 0};
    if ((M != 1 && M != 4 && M != 8) || len < 1) return {};
    kv::MlaCacheF16 any{};
    any.len = len;
    return wide_plan(kv::default_mla_config(d.card, any, kv::MlaShape{M, heads}), heads * M, kv::kLatent);
}
inline WideAttentionPlan plan_wide_gqa(const Device& d, int heads, int kv_heads, int M, int len) {
    if (!has_card(d)) return {cudaErrorInvalidDevice, {}, 0};
    if ((M != 1 && M != 4 && M != 8) || len < 1) return {};
    kv::GqaCacheF16 any{};
    any.len = len;
    return wide_plan(kv::default_gqa_config(d.card, any, kv::GqaShape{M, heads, kv_heads}), heads * M, kv::kGqaDim);
}
inline std::size_t wide_mla_workspace_bytes(const Device& d, int heads, int M, int max_len) {
    return most_workspace(M, max_len, kv::half_detail::kStep, [&](int m, int len) { return plan_wide_mla(d, heads, m, len); });
}
inline std::size_t wide_gqa_workspace_bytes(const Device& d, int heads, int kv_heads, int M, int max_len) {
    return most_workspace(M, max_len, kv::half_detail::kStep, [&](int m, int len) { return plan_wide_gqa(d, heads, kv_heads, m, len); });
}
// Cache: MlaCacheF16 or MlaCacheQ8. link: as for the FP8 cache.
template <class Cache>
inline cudaError_t run_wide_mla(const Device& d, int heads, const Cache& cache, int M, const float* q, float scale, const AttentionWorkspace& ws, float* out, cudaStream_t stream, bool link, const kv::HalfConfig* config) {
    const WideAttentionPlan p = plan_wide_mla(d, heads, M, cache.len);
    if (p.status != cudaSuccess) return p.status;
    kv::HalfConfig c = config != nullptr ? *config : p.config;
    if (link) c.pdl = 2;
    kv::Workspace room{};
    const cudaError_t e = divide_workspace(ws, heads * M, kv::kLatent, c.splits, &room);
    if (e != cudaSuccess) return e;
    return kv::launch_mla(cache, kv::MlaShape{M, heads}, q, scale, c, room, out, stream);
}
// Cache: GqaCacheF16 or GqaCacheQ8.
template <class Cache>
inline cudaError_t run_wide_gqa(const Device& d, int heads, int kv_heads, bool token_major, const Cache& cache, int M, const float* q, float scale, const AttentionWorkspace& ws, float* out, cudaStream_t stream, bool link,
                                const kv::HalfConfig* config) {
    const WideAttentionPlan p = plan_wide_gqa(d, heads, kv_heads, M, cache.len);
    if (p.status != cudaSuccess) return p.status;
    kv::HalfConfig c = config != nullptr ? *config : p.config;
    if (link) c.pdl = 2;
    kv::Workspace room{};
    const cudaError_t e = divide_workspace(ws, heads * M, kv::kGqaDim, c.splits, &room);
    if (e != cudaSuccess) return e;
    return kv::launch_gqa(cache, kv::GqaShape{M, heads, kv_heads, token_major}, q, scale, c, room, out, stream);
}

// ============================================================================
// Sparse-attention indexer
// ============================================================================
template <indexer::KeyFormat F, int H, int M>
inline cudaError_t run_indexer(const Device& d, int most, const indexer::Problem& p, const indexer::State& state, const indexer::Output& out, cudaStream_t stream, const indexer::Config* config) {
    static_assert(M == 1 || M == 4 || M == 8, "M is 1, 4 or 8");
    if (p.k < 1 || p.k > most) return cudaErrorInvalidValue;
    if (config == nullptr && !has_card(d)) return cudaErrorInvalidDevice;
    return indexer::topk<F, H, M>(p, config != nullptr ? *config : indexer::default_config(d.card, F, H, M, p.entries), state, out, stream);
}

// ============================================================================
// Small helpers for the model headers
// ============================================================================
// slots = 0: the most that M tokens can need. ids: [slots], gate: [slots] for kPairs, [slots][M] for kUnion, see glue_sm120.cuh.
inline glue::Router make_router(glue::RouterKind kind, int experts, int top_k, const float* logits, const float* bias, int M, glue::SlotForm form, int slots, std::int32_t* ids, float* gate, std::int32_t* overflow,
                                float gate_scale = 1.0f, const float* bias_vl = nullptr, std::uint32_t vl_mask = 0u, bool bias_in_score_space = true, std::int32_t* bad_flag = nullptr) {
    const int most = form == glue::SlotForm::kUnion && top_k * M > experts ? experts : top_k * M;
    return {logits, bias, ids, gate, overflow, M, experts, top_k, slots > 0 ? slots : most, gate_scale, kind, bias_vl, vl_mask, bias_in_score_space, bad_flag};
}

}  // namespace models
}  // namespace strata::cuda::sm120
