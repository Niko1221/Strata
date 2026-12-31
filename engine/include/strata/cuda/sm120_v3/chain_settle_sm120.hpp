#pragma once
// chain_settle_sm120.hpp — the one place where a complete decoder takes the settings of its launches from. Host code, no kernels, no environment variables.
// THREE THINGS TO DO:  1. chain_versions.py --check in every build.  2. Log chain::text(chain::state(card, model, M)) at the start.  3. Launches of other shapes than the whole model
// (halves on two cards, cut experts, other builds) through a decoder's code: put chain::OtherShapes around them, or they get rows that belong to other matrices. Details below.
//
//   dense::Config c = dense::default_config<Act>(card, F, M, N, K);                         // the kernel's own choice first
//   chain::settle(card, {chain::Model::kQwen4, M, "output_matrix/dense", type, N, K}, &c);   // then what was measured inside the whole step, if there is a row
//   ... launch with c ...
//
// settle() looks for a row of exactly this card (SM count and memory size), model, M and launch in chain_settings_sm120.hpp and writes its fields into c.
//   kMeasured     a row was found and written into c
//   kDefaultWon   this launch was searched on this card, and nothing was reliably faster than the default: c is unchanged
//   kNotMeasured  no row: "not measured on this card: default of the kernel". c is unchanged. A row of another card is never used, so none of another tier either
//   kStale        the row names a field that c does not have, because the kernel has changed since: c is unchanged
//   kOtherVersion the rows of this model were measured with another version of its decoder: none is used, c is unchanged
//   kOtherShape   the caller has said that it launches other shapes than the whole model (OtherShapes, below): no row is used, c is unchanged
//
// VERSIONS. chain_settings_sm120.hpp says with which version of each decoder its rows were measured, chain_versions_sm120.hpp which version is here. Only if both are the same
// are the rows used. chain_versions.py writes the second file from the decoder's sources and checks it (--check in the build: the compiler cannot see that a kernel was edited).
// If it names no version for a model, none of its rows is used. chain::rows_in_use(model) tells whether they are.
// ENGINES: log this line once per model at the start. A table for another version is no error, only slower, and nothing else tells you:
//   const chain::State s = chain::state(card, chain::Model::kQwen4, M);   printf("settings: %s\n", chain::text(s));
// It names the reason: rows of this card, rows of the same chip, no rows for this card, rows for another version of the decoder, no version in chain_versions_sm120.hpp.
// What NO call can find: a kernel or decoder that was edited while chain_versions_sm120.hpp kept its old version. The rows are then used and everything says "this version". Only
// chain_versions.py --check finds that (exit code 1); it belongs into the build.
//
// NAMES. "<launch>/<kernel>": the kernel is part of the name, because the same field means something else in another kernel. Launches that are to be tuned separately
// need different names, formats or sizes. "<launch>/choice" with the field kernel: which kernel the launch takes, a number of the decoder's own. The name has to live as long as the program (a literal).
//
// OTHER SHAPES. The rows belong to the matrices of the whole model on one card. A row with N and K acts only on a launch of exactly that size. But where a launch has no single matrix
// (joined launches, reads of the streams, state update, attention, index search, stages) the decoders pass 0, and the decoder of Qwen4 adds the K of an expert by itself: from there
// settle() cannot see that a launch is half as wide. Whoever launches other shapes through the code of a decoder, for example the halves of two cards, experts cut in two for
// offloading, or another build of the model, therefore says so:
//   { chain::OtherShapes other;  decoder.launch_step(...); }   // as long as `other` lives, settle() uses no row on this thread
// Then every launch runs with the kernels' defaults, and measured() and how_measured() say no. A launch of one's own that calls settle() directly needs none of this if it passes
// its real N and K: they fit no row of another size, and none without a size.
//
// LIMIT. The rows were measured with activations in 16 bits, the default of all three decoders. A launch does not say which activations it reads, so with Q8_1 the rows act as
// well: the results are right, but nobody has measured whether these settings are the fastest there. Whoever chooses Q8_1 and wants the kernels' defaults leaves
// chain_versions_sm120.hpp without a version.
//
// Any struct with int or bool members out of STRATA_CHAIN_FIELDS works; the kernels' headers need not be known here. Nested settings: call settle() for every inner struct.
//
// chain::measured(card, model) or (card, model, M): are there rows for exactly this card and the present version of the decoder? If not, every launch runs with the kernels'
// defaults, which may come from another card.
// chain::how_measured(card, model, M) tells more, and only for the M asked for, because a model can have rows for one M and none for another: kThisCard, or kSameChip for rows from a card with the same chip and memory speed but another memory size (RTX 5060 Ti with 8 GB: measured on the one
// with 16 GB). Whoever shows the user where settings come from has to use this one.
//
// A card is known by its number of SMs and its memory only. A laptop card with the same two numbers gets the same rows: the RTX 5070 Laptop with 36 SMs and 8 GB would take those
// of the RTX 5060 Ti with 8 GB and be called kSameChip, although nobody has measured anything on it, nor its memory speed.
//
// chain::hook: for the tuner only. If it is set, it sees every setting after the row has been applied and may change it.

#include "sm120_common.cuh"

#include <cstring>
#include <type_traits>
#include <utility>

namespace strata::cuda::sm120_v3::chain {

enum class Model : unsigned char { kQwen4, kNemoChonk, kHy41 };
struct Launch {
    Model model;
    int M;
    const char* name;
    std::uint32_t format;  // GGUF number of the weights, 0 where there is no single matrix
    int N, K;              // 0 likewise
};
struct Value {
    const char* field;     // nullptr behind the last one
    int value;             // flags: 0 or 1
};
constexpr int kMaxFields = 8;
struct Row {
    short sm_count, vram_gb;  // the card
    Launch launch;
    // All fields of the setting, because a default may change later; only the changed ones where the default differs between the layers that share the name. None: the default won
    Value set[kMaxFields];
    bool same_chip = false;  // measured on a card with the same chip and the same memory speed but another memory size, not on this one
};
enum class Origin : unsigned char { kNotMeasured, kDefaultWon, kMeasured, kStale, kOtherVersion, kOtherShape };

inline thread_local int other_shapes = 0;  // how many OtherShapes are alive on this thread
struct OtherShapes {
    OtherShapes() { ++other_shapes; }
    ~OtherShapes() { --other_shapes; }
    OtherShapes(const OtherShapes&) = delete;
    OtherShapes& operator=(const OtherShapes&) = delete;
};

// ---- fields by name
#define STRATA_CHAIN_FIELDS(X)                                                                                                                           \
    X(warps) X(split) X(fat_rows) X(lane_rows) X(ahead) X(rows) X(batch) X(groups) X(burst) X(loads_first) X(ctas) X(dense_cost) X(row_cost) X(rows_per_warp) X(lazy) \
    X(down_warps) X(down_rows) X(up_rows) X(scan_ctas) X(scan_warps) X(select_ctas) X(merge_columns)                                     \
    X(stage_input) X(stage_output) X(stage_middle) X(stage_down) X(stage_small) X(stage_streams) \
    X(key_units) X(value_units) X(pace) X(slices) X(small) X(kernel) X(stage_query) X(stage_ffn) X(early) X(threads) X(per_cta) X(regs64) X(cores)
namespace detail {
template <class T> constexpr bool kSimple = std::is_same<std::decay_t<T>, int>::value || std::is_same<std::decay_t<T>, bool>::value;
#define STRATA_CHAIN_HAS(name)                                               \
    template <class C, class = void> struct Has_##name : std::false_type {}; \
    template <class C> struct Has_##name<C, std::void_t<decltype(std::declval<C&>().name)>> : std::bool_constant<kSimple<decltype(std::declval<C&>().name)>> {};
STRATA_CHAIN_FIELDS(STRATA_CHAIN_HAS)
#undef STRATA_CHAIN_HAS
}  // namespace detail

// Calls f(field name, reference to the member) for every known field of c.
template <class C, class F>
inline void for_each_field(C& c, F&& f) {
#define STRATA_CHAIN_VISIT(name) \
    if constexpr (detail::Has_##name<C>::value) f(#name, c.name);
    STRATA_CHAIN_FIELDS(STRATA_CHAIN_VISIT)
#undef STRATA_CHAIN_VISIT
}
#undef STRATA_CHAIN_FIELDS

template <class C>
inline bool set_field(C& c, const char* name, int value) {
    bool found = false;
    for_each_field(c, [&](const char* n, auto& member) {
        if (std::strcmp(n, name) != 0) return;
        member = static_cast<std::remove_reference_t<decltype(member)>>(value);
        found = true;
    });
    return found;
}

inline bool same(const Launch& a, const Launch& b) {
    return a.model == b.model && a.M == b.M && a.format == b.format && a.N == b.N && a.K == b.K && std::strcmp(a.name, b.name) == 0;
}

// The tuner's view of one setting: fields by name, whatever the struct behind them is.
struct View {
    const Launch& launch;
    Origin origin;
    int count;  // more than kMaxFields: the setting does not fit into a row, and the tuner refuses it
    Value now[kMaxFields];
    void* config;
    bool (*set)(void* config, const char* field, int value);
};
inline void (*hook)(View& v) = nullptr;

}  // namespace strata::cuda::sm120_v3::chain

#include "chain_settings_sm120.hpp"  // the measured rows, written by a script
#include "chain_versions_sm120.hpp"  // the versions of the decoders that are here, written by a script

namespace strata::cuda::sm120_v3::chain {

inline bool same_version(const char* measured, const char* present) { return measured[0] != 0 && std::strcmp(measured, present) == 0; }
inline bool rows_in_use(Model m) { return same_version(kMeasuredWith[static_cast<int>(m)], kPresent[static_cast<int>(m)]); }

inline bool measured_in(const Row* rows, std::size_t count, const Card& card, Model m, int M) {
    if (card.is_laptop || is_gb10(card)) return false;
    for (std::size_t i = 0; i < count; ++i) {
        if (rows[i].sm_count == card.sm_count && rows[i].vram_gb == card.vram_gb && card.sm_count > 0 && rows[i].launch.model == m && (M == 0 || rows[i].launch.M == M)) return true;
    }
    return false;
}
inline bool measured(const Card& card, Model m, int M = 0) { return other_shapes == 0 && rows_in_use(m) && measured_in(kRows, sizeof(kRows) / sizeof(kRows[0]), card, m, M); }  // M = 0: any

enum class Measured : unsigned char { kNo, kSameChip, kThisCard };
inline Measured how_measured_in(const Row* rows, std::size_t count, const Card& card, Model m, int M) {
    if (card.is_laptop || is_gb10(card)) return Measured::kNo;
    Measured how = Measured::kNo;
    for (std::size_t i = 0; i < count; ++i) {
        const Row& r = rows[i];
        if (card.sm_count < 1 || r.sm_count != card.sm_count || r.vram_gb != card.vram_gb || r.launch.model != m || (M != 0 && r.launch.M != M)) continue;
        if (r.same_chip) return Measured::kSameChip;
        how = Measured::kThisCard;
    }
    return how;
}
inline Measured how_measured(const Card& card, Model m, int M) { return other_shapes == 0 && rows_in_use(m) ? how_measured_in(kRows, sizeof(kRows) / sizeof(kRows[0]), card, m, M) : Measured::kNo; }

// Why rows are used or not, for the log. how_measured() keeps its three values, because programs use them as numbers.
enum class State : unsigned char { kThisCard, kSameChip, kNoRows, kOtherVersion, kNoVersion, kOtherShape };
inline State state_in(const Row* rows, std::size_t count, const char* measured_with, const char* present, const Card& card, Model m, int M) {
    if (other_shapes > 0) return State::kOtherShape;
    const Measured how = how_measured_in(rows, count, card, m, M);
    if (how == Measured::kNo) return State::kNoRows;
    if (present[0] == 0) return State::kNoVersion;
    if (!same_version(measured_with, present)) return State::kOtherVersion;
    return how == Measured::kSameChip ? State::kSameChip : State::kThisCard;
}
inline State state(const Card& card, Model m, int M) {
    return state_in(kRows, sizeof(kRows) / sizeof(kRows[0]), kMeasuredWith[static_cast<int>(m)], kPresent[static_cast<int>(m)], card, m, M);
}
inline const char* text(State s) {
    switch (s) {
        case State::kThisCard: return "measured on this card, in use";
        case State::kSameChip: return "measured on a desktop card with the same chip and another memory size, in use";
        case State::kNoRows: return "NOT IN USE: not measured on this card, the kernels' defaults are used";
        case State::kOtherVersion: return "NOT IN USE: the table was measured with another version of the decoder than the one built in, the kernels' defaults are used";
        case State::kNoVersion: return "NOT IN USE: chain_versions_sm120.hpp names no version of this decoder, the kernels' defaults are used";
        case State::kOtherShape: return "NOT IN USE: switched off for launches of another shape (OtherShapes)";
    }
    return "unknown";
}

// The rule by itself, for any table. A later row for the same card and launch is never reached: the script writes one.
template <class C>
inline Origin apply(const Row* rows, std::size_t count, const Card& card, const Launch& launch, C* c) {
    if (card.is_laptop || is_gb10(card)) return Origin::kNotMeasured;
    for (std::size_t i = 0; i < count; ++i) {
        const Row& r = rows[i];
        if (r.sm_count != card.sm_count || r.vram_gb != card.vram_gb || !same(r.launch, launch)) continue;
        C measured = *c;
        int fields = 0;
        for (const Value& v : r.set) {
            if (v.field == nullptr) break;
            if (!set_field(measured, v.field, v.value)) return Origin::kStale;
            ++fields;
        }
        *c = measured;
        return fields > 0 ? Origin::kMeasured : Origin::kDefaultWon;
    }
    return Origin::kNotMeasured;
}
template <class C>
inline Origin choose(const Row* rows, std::size_t count, bool in_use, const Card& card, const Launch& launch, C* c) {
    return other_shapes > 0 ? Origin::kOtherShape : in_use ? apply(rows, count, card, launch, c) : Origin::kOtherVersion;
}
template <class C>
inline Origin settle(const Card& card, const Launch& launch, C* c) {
    const Origin origin = choose(kRows, sizeof(kRows) / sizeof(kRows[0]), rows_in_use(launch.model), card, launch, c);
    if (hook != nullptr) {
        View v{launch, origin, 0, {}, c, [](void* p, const char* field, int value) { return set_field(*static_cast<C*>(p), field, value); }};
        for_each_field(*c, [&v](const char* name, auto& member) {
            if (v.count < kMaxFields) v.now[v.count] = {name, static_cast<int>(member)};
            ++v.count;
        });
        hook(v);
    }
    return origin;
}

}  // namespace strata::cuda::sm120_v3::chain
