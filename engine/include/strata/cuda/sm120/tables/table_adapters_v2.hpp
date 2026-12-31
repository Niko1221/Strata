// table_adapters_v2.hpp — Looks up a Wave-2 tuning row and turns it into the configuration of its kernel.
//
//   namespace sm = strata::cuda::sm120;
//   const sm::TuningResultV2 hit = sm::find_bw_big_tuning_v2({"iq_sm120", sm::QuantV2::IQ2_XXS, 1, 3072, 1536, 170, 32, true, 16, "act=q81,sum=0,shared_x=1"});
//   const sm::iq::Config standard = sm::iq::default_config(...);  // has your codebook
//   const sm::iq::Config cfg = sm::config_or_default(hit, [&](const sm::KernelTuningV2& r) { return sm::to_iq_v2(r, standard); }, standard);
//
// Names: "iq_sm120" asks for whichever of iq_dot, iq_mma, iq_rows and iq_wide is best here, the four paths of iq_sm120.cuh, and "iq_single_sm120" does the
// same for iq_single_dot and iq_single_mma; hit.row->kernel says which one it is. iq_groups_mma and the kernels of all other headers are asked for by
// their own names, as in the first column of the table. A name or a variant that the table does not have finds nothing, without any other sign.
//
// What a lookup returns:
//   kExact     the row of this kernel, format, M, N, K, expert count and SM count. exact_shape_match = true.
//   kNear      the same in everything except N and K, which differ by at most a factor of 1.5 each and 2 together. exact_shape_match = false:
//              check the configuration against your shape before you launch it.
//   kNotFound  row = nullptr: the header's default, no verdict against Wave 1. Nobody timed this kernel against its baseline for this shape on this card, so
//              use_kernel() is empty. Use the kernel's own default_config(), which takes the SM count into account. exact_shape_match = false.
//              config_or_default() returns that default unchanged, so where the Config has a member exact_shape, it still says whether the default
//              itself was measured for this shape. Read the member only in this case: an adapter leaves it false, whatever the row is.
// A row goes before the rules in the kernel's header, because it was measured: config_or_default() takes every setting from the row, and usable() and
// use_kernel() replace a cut-off such as dense_cutoff() of zeroskip_sm120.cuh. The header's rules are for kNotFound.
// Another M, another expert count, another variant, another SM count or another tier never matches, and nothing is chosen silently.
//
// The weight kernels of Tasks 13, 14, 14b, 16, 19 and 21b always have a variant, and it starts with the activations that you pass: "act=q81" (Q8_1),
// "act=q16", "act=f32", or "act=f32_to_q81" (FP32 rows that the kernel quantizes itself). Tasks 14 and 14b
// have words of their own for the format of X, such as "act=f16" or "act=nvfp4"; the table shows them. There is no answer for a type that was not measured, nor
// for a query that does not name one. Further parts follow in the order of the table: "act=q81,zero_frac=0.85", "act=f32,sum=0".
//
// A row says how the kernel did on this card: usable() if it won (ships) or tied, wins() only if it won. A tie is at most 1% slower than the
// baseline and makes sense where the kernel's interface is needed. use_kernel() names the kernel to launch here if both interfaces suit: this one,
// the baseline it was timed against, or another task's kernel that does the same product as fast (use_kernel_note says which task). If a row is found but not usable, do not launch this kernel here: default_config() would only give you
// the same slow kernel.
//
// The baseline that a row names may be of no use to you: it was timed linked and you do not allow PDL; it triggers early and you do not allow that; or
// it is a Wave 1 kernel for Q4_K, IQ2_XXS, IQ2_S or IQ3_S (use_kernel_layout = "wave1"). Those need the lab's own block order, and the IQ ones also a
// codebook with only odd levels: with even levels their results are wrong (rel_l2 about 2e-2). They also leave out the
// format's constant factor: multiply their result by the codebook's unit. Then use_kernel() names this wave's kernel, as measured in the returned row. Where the table has several rows for a
// place, you get the one with the fastest launch that you can use; the comments in the table name the runs that were compared. Always launch what
// use_kernel() names, in use_kernel_pdl_mode(), and with the settings in use_kernel_cfg() if there are any: some baselines are up to 2.8 times slower with their default.
//
// Host code in plain C++17: no CUDA type, no environment variable, no macro.
#ifndef STRATA_CUDA_SM120_TABLE_ADAPTERS_V2_HPP
#define STRATA_CUDA_SM120_TABLE_ADAPTERS_V2_HPP

#include "bw_big_table_v2.hpp"
#include "bw_mid_table_v2.hpp"
#include "bw_small_table_v2.hpp"

#include <charconv>
#include <cstddef>
#include <initializer_list>
#include <optional>
#include <string_view>
#include <type_traits>
#include <utility>

namespace strata::cuda::sm120 {

// Wave 0 Safety Guardrail (Patch 5): Strata GGUF IQ2_XXS/XS/S and IQ3_XXS codebooks have even levels and MUST NEVER
// route to Wave-1 IQ kernels (even if a caller sets wave1_layout = true).
constexpr bool is_even_level_iq_v2(QuantV2 q) {
    return q == QuantV2::IQ2_XXS || q == QuantV2::IQ2_XS || q == QuantV2::IQ2_S || q == QuantV2::IQ3_XXS;
}

template <QuantV2 Q>
constexpr void assert_wave1_iq_allowed_v2() {
    static_assert(!is_even_level_iq_v2(Q),
                  "Wave-1 IQ kernels corrupt even-level codebooks (IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS); "
                  "route strictly to Wave-2 iq_sm120.cuh / iq_single_sm120.cuh / iq_groups_sm120.cuh");
}

struct TuningQueryV2 {
    std::string_view kernel;        // required: a name from the table, or "iq_sm120" or "iq_single_sm120", see the top
    QuantV2 quant;
    int m, n, k;
    int sm_count, vram_gb;          // of the running card: Card in sm120_common.cuh has both
    bool allow_pdl;                 // false if the kernels in front and behind do not take part in PDL
    int experts = 1;                // matrices in one launch
    std::string_view variant = {};  // exactly as in the table, e.g. "act=q81"; empty only for kernels whose rows have none
    // May the kernel let its successor start before its own wait? In a PDL chain A, B, C where B and C both read what A wrote, that lets C start
    // before A is done. Set it for B only if every later kernel that reads what the kernel in front of B wrote does so after its own pdl_wait(), or if
    // there is no such kernel. Otherwise C reads old data: seen in 25 of 25 runs on an RTX 5090 and in none on an RTX 5060 Ti, so a test that passes
    // proves nothing.
    bool allow_early_trigger = false;
    // true: your weights are (also) there in Wave 1's block order AND, for the IQ formats, your codebook has only odd levels. The order differs for
    // Q4_K and IQ2_S; the codebook matters for IQ2_XXS, IQ2_S and IQ3_S, because Wave 1's kernels turn every even level into the next odd one. If in
    // doubt, leave it false. This wave's kernels take every codebook and always read the order of the file format, so a caller that has nothing else
    // than Wave 1's order has to convert the weights before it launches one of them.
    bool wave1_layout = false;
};

enum class TuningMatchV2 : unsigned char { kNotFound, kNear, kExact };

struct TuningResultV2 {
    const KernelTuningV2* row = nullptr;
    TuningMatchV2 match = TuningMatchV2::kNotFound;
    bool exact_shape_match = false;
    bool pdl_allowed = false, early_trigger_allowed = false, wave1_layout = false;  // from the query
    bool same_memory_size = false;  // false: the row comes from the card with the same SM count and another memory size (RTX 5060 Ti 8 / 16 GB)

    constexpr bool found() const { return row != nullptr; }
    constexpr bool wins() const { return row != nullptr && row->ships; }
    constexpr bool ties() const { return row != nullptr && row->tie; }
    // Also true for a loss against a baseline that this query cannot use: this kernel is the best of what is left.
    constexpr bool usable() const { return wins() || ties() || (row != nullptr && use_kernel() == row->kernel); }
    // row->use_kernel is the baseline, and the query cannot use it as it was timed: linked, linked with an early trigger, or with Wave 1's
    // block order or codebook. What a row does not state about PDL counts as linked and early.
    constexpr bool use_kernel_blocked() const {
        const bool eff_wave1 = wave1_layout && (row == nullptr || !is_even_level_iq_v2(row->quant));
        return row != nullptr && !row->use_kernel.empty() && row->use_kernel != row->kernel &&
               ((row->use_kernel_early && !early_trigger_allowed) || (!row->use_kernel_layout.empty() && !eff_wave1) ||
                (!pdl_allowed && row->use_kernel_pdl_mode != 0 && row->use_kernel_pdl_mode != 1));
    }
    // This kernel stays within the register limit of its tier, or has an exemption that the table explains.
    constexpr bool within_registers() const {
        return row != nullptr && (row->reg_cap == 0 || !row->reg_exception.empty() || (row->regs_per_thread <= row->reg_cap && row->regs_peak <= row->reg_cap));
    }
    // The kernel to launch. Empty: this kernel is over the register limit and the baseline is blocked, or see row->use_kernel_note and the task's
    // report. Read the note as well if this is the baseline: it may need another format.
    constexpr std::string_view use_kernel() const {
        return row == nullptr ? std::string_view{} : !use_kernel_blocked() ? row->use_kernel : within_registers() ? row->kernel : std::string_view{};
    }
    // The settings with which that kernel was timed, if it is a baseline that was tuned for the test: launch it with these, not with its default. Empty: its own
    // row, or its default_config() if it has none; the note says so if the settings were not logged.
    constexpr std::string_view use_kernel_cfg() const { return row == nullptr || use_kernel() != row->use_kernel ? std::string_view{} : row->use_kernel_cfg; }
    // 0 serial, 1 linked inside the operation, 2 also linked to the kernel in front; -1 if use_kernel() is empty or nobody stated it.
    constexpr int use_kernel_pdl_mode() const { return use_kernel().empty() ? -1 : use_kernel_blocked() ? row->pdl_mode : row->use_kernel_pdl_mode; }
};

namespace tuning_v2_detail {

constexpr double kMaxRatio = 1.5;         // for N and for K
constexpr double kMaxRatioProduct = 2.0;  // for both together

constexpr double ratio(int a, int b) { return a > b ? static_cast<double>(a) / b : static_cast<double>(b) / a; }

constexpr double shape_distance(const KernelTuningV2& r, const TuningQueryV2& q) { return ratio(r.n, q.n) * ratio(r.k, q.k); }

constexpr bool needs_pdl_neighbour(const KernelTuningV2& r) { return r.pdl_mode == 2 || (r.use_pdl && r.pdl_mode != 1); }

constexpr bool triggers_early(const KernelTuningV2& r) { return needs_pdl_neighbour(r) && r.early_trigger; }

constexpr bool candidate(const KernelTuningV2& r, const TuningQueryV2& q) {
    return r.kernel == q.kernel && r.quant == q.quant && r.m == q.m && r.experts == q.experts && r.variant == q.variant && r.sm_count == q.sm_count &&
           (q.allow_pdl || !needs_pdl_neighbour(r)) && (q.allow_early_trigger || !triggers_early(r)) && ratio(r.n, q.n) <= kMaxRatio && ratio(r.k, q.k) <= kMaxRatio &&
           shape_distance(r, q) <= kMaxRatioProduct;
}

// Nearest shape, then the same memory size, then the row that the table marks for this kind of caller, then a usable row before one that
// is not, then the faster one.
constexpr bool better(const KernelTuningV2& a, const KernelTuningV2& b, const TuningQueryV2& q) {
    const double da = shape_distance(a, q), db = shape_distance(b, q);
    if (da < db) return true;
    if (db < da) return false;
    if ((a.vram_gb == q.vram_gb) != (b.vram_gb == q.vram_gb)) return a.vram_gb == q.vram_gb;
    const int bit = !q.allow_pdl ? 0 : (q.allow_early_trigger ? 2 : 1) << (q.wave1_layout ? 2 : 0);
    const bool ca = (a.choice & bit) != 0, cb = (b.choice & bit) != 0;
    if (ca != cb) return ca;
    const bool ua = a.ships || a.tie, ub = b.ships || b.tie;
    if (ua != ub) return ua;
    return a.measured_us < b.measured_us;
}

template <std::size_t Size>
constexpr TuningResultV2 find_kernel(const KernelTuningV2 (&table)[Size], const TuningQueryV2& q_in) {
    TuningQueryV2 q = q_in;
    if (is_even_level_iq_v2(q.quant)) q.wave1_layout = false;  // Patch 5: never select Wave-1 IQ on even-level formats
    TuningResultV2 out{};
    if (q.kernel.empty() || q.m < 1 || q.n < 1 || q.k < 1 || q.experts < 1) return out;
    for (const KernelTuningV2& r : table) {
        if (candidate(r, q) && (out.row == nullptr || better(r, *out.row, q))) out.row = &r;
    }
    if (out.row == nullptr) return out;
    out.exact_shape_match = out.row->n == q.n && out.row->k == q.k;
    out.match = out.exact_shape_match ? TuningMatchV2::kExact : TuningMatchV2::kNear;
    out.same_memory_size = out.row->vram_gb == q.vram_gb;
    out.pdl_allowed = q.allow_pdl;
    out.early_trigger_allowed = q.allow_early_trigger;
    out.wave1_layout = q.wave1_layout;
    return out;
}

// Headers whose rows are stored under the name of the path that won.
struct HeaderNameV2 {
    std::string_view header;
    std::string_view kernels[4];
};
inline constexpr HeaderNameV2 kHeaderNames[] = {
    {"iq_sm120", {"iq_dot", "iq_mma", "iq_rows", "iq_wide"}},
    {"iq_single_sm120", {"iq_single_dot", "iq_single_mma"}},
};

// Between the answers for two kernels of one header. KernelTuningV2::choice only orders the rows of one kernel, so better() cannot do this.
constexpr bool better_kernel(const TuningResultV2& a, const TuningResultV2& b, const TuningQueryV2& q) {
    const double da = shape_distance(*a.row, q), db = shape_distance(*b.row, q);
    if (da < db) return true;
    if (db < da) return false;
    if (a.same_memory_size != b.same_memory_size) return a.same_memory_size;
    if (a.usable() != b.usable()) return a.usable();
    return a.row->measured_us < b.row->measured_us;
}

template <std::size_t Size>
constexpr TuningResultV2 find(const KernelTuningV2 (&table)[Size], const TuningQueryV2& q) {
    for (const HeaderNameV2& h : kHeaderNames) {
        if (h.header != q.kernel) continue;
        TuningResultV2 best{};
        for (const std::string_view name : h.kernels) {
            if (name.empty()) continue;
            TuningQueryV2 one = q;
            one.kernel = name;
            const TuningResultV2 hit = find_kernel(table, one);
            if (hit.found() && (!best.found() || better_kernel(hit, best, q))) best = hit;
        }
        return best;
    }
    return find_kernel(table, q);
}

}  // namespace tuning_v2_detail

// RTX PRO 6000, RTX 5090.
constexpr TuningResultV2 find_bw_big_tuning_v2(const TuningQueryV2& q) { return tuning_v2_detail::find(kBwBigTableV2, q); }
// RTX 5080, RTX 5070 Ti.
constexpr TuningResultV2 find_bw_mid_tuning_v2(const TuningQueryV2& q) { return tuning_v2_detail::find(kBwMidTableV2, q); }
// RTX 5070, RTX 5060 Ti, RTX 5060.
constexpr TuningResultV2 find_bw_small_tuning_v2(const TuningQueryV2& q) { return tuning_v2_detail::find(kBwSmallTableV2, q); }

// The table's configuration where there is a row, the kernel's own default otherwise. Ask hit.usable() first. An adapter below returns nothing for
// a row that it cannot convert; that also gives the default. apply_table_v2.cu fails if a table has such a row.
template <class Config, class Adapter>
constexpr Config config_or_default(const TuningResultV2& hit, Adapter&& to_config, const Config& fallback) {
    if (!hit.found()) return fallback;
    if constexpr (std::is_same_v<std::decay_t<decltype(to_config(*hit.row))>, std::optional<Config>>) return to_config(*hit.row).value_or(fallback);
    else return static_cast<Config>(to_config(*hit.row));
}

// Reads the settings in KernelTuningV2::options. ok becomes false, and stays so, if one is missing or cannot be read: nothing is guessed.
struct OptionReaderV2 {
    const KernelTuningV2& row;
    bool ok = true;

    int number(std::string_view name) {
        const std::string_view text = option_v2(row, name);
        int value = 0;
        const std::from_chars_result r = std::from_chars(text.data(), text.data() + text.size(), value);
        if (text.empty() || r.ec != std::errc() || r.ptr != text.data() + text.size()) ok = false;
        return value;
    }
    bool flag(std::string_view name) {
        const int value = number(name);
        if (value != 0 && value != 1) ok = false;
        return value == 1;
    }
    template <class Enum>
    Enum choice(std::string_view name, std::initializer_list<std::pair<std::string_view, Enum>> values) {
        const std::string_view text = option_v2(row, name);
        for (const auto& v : values) {
            if (v.first == text) return v.second;
        }
        ok = false;
        return values.begin()->second;
    }
};

// ============================================================================
// KERNEL MAPPING — the only part that knows the configuration structs of Tasks 13, 14, 16, 18, 19 and 21.
// Each adapter is a template on the kernel's own Config, so this file includes no kernel header. It returns nothing if the kernel does not have
// the row's format, or if an option is missing. Convention for the rows: TuneCfg holds the Config members named here, and every option is logged
// in Row.extra under its own name and listed in table_kernels_v2.json. apply_table_v2.cu checks every row of every table against its kernel, and it
// pins the number of members of each Config, because an adapter cannot notice a member that was added later.
// The activation type is a template argument of the kernels, not a member of a Config: use the one that you named in the query.
// ============================================================================

// Task 13, iq_sm120.cuh, iq::Config. warps = warps_per_cta. Options: path ("dot", "mma", "rows", "wide"), ctas, items, depth, smem_floor, trigger
// ("after_wait", "start", "end"), list_ready. In a linked row "start" and early_trigger have to agree. The codebook is a runtime input: pass a Config that has it, e.g. from default_config().
template <class IqConfig>
std::optional<IqConfig> to_iq_v2(const KernelTuningV2& row, IqConfig c) {
    using Format = decltype(c.book.format);
    using Path = decltype(c.path);
    using Trigger = decltype(c.trigger);
    Format f{};
    switch (row.quant) {
        case QuantV2::IQ2_XXS: f = Format::kIQ2_XXS; break;
        case QuantV2::IQ2_XS: f = Format::kIQ2_XS; break;
        case QuantV2::IQ2_S: f = Format::kIQ2_S; break;
        case QuantV2::IQ3_XXS: f = Format::kIQ3_XXS; break;
        case QuantV2::IQ3_S: f = Format::kIQ3_S; break;
        case QuantV2::IQ4_XS: f = Format::kIQ4_XS; break;
        default: return std::nullopt;
    }
    if (f != c.book.format) return std::nullopt;  // the codebook of another format
    OptionReaderV2 o{row};
    c.warps = row.warps_per_cta;
    c.path = o.choice<Path>("path", {{"dot", Path::kDot}, {"mma", Path::kMma}, {"rows", Path::kRows}, {"wide", Path::kWide}});
    c.ctas = o.number("ctas");
    c.items = o.number("items");
    c.depth = o.number("depth");
    c.smem_floor = o.number("smem_floor");
    c.trigger = o.choice<Trigger>("trigger", {{"after_wait", Trigger::kAfterWait}, {"start", Trigger::kStart}, {"end", Trigger::kEnd}});
    if (tuning_v2_detail::needs_pdl_neighbour(row) && row.early_trigger != (c.trigger == Trigger::kStart)) return std::nullopt;
    c.list_ready = o.flag("list_ready");
    if (!o.ok) return std::nullopt;
    return c;
}

// Task 13, iq_single_sm120.cuh, single::Config: iq_single_dot and iq_single_mma, one matrix with M = 1, 4 or 8. Options: path ("dot", "mma"), split,
// depth (Config::ahead), table_smem (Config::smem), trigger. In a linked row warps_per_cta counts the extra warp that waits and triggers, Config::warps
// does not. Pass a Config that has the codebook.
template <class SingleConfig>
std::optional<SingleConfig> to_iq_single_v2(const KernelTuningV2& row, SingleConfig c) {
    using Format = decltype(c.book.format);
    using Path = decltype(c.path);
    using Trigger = decltype(c.trigger);
    Format f{};
    switch (row.quant) {
        case QuantV2::IQ2_XXS: f = Format::kIQ2_XXS; break;
        case QuantV2::IQ2_XS: f = Format::kIQ2_XS; break;
        case QuantV2::IQ2_S: f = Format::kIQ2_S; break;
        case QuantV2::IQ3_XXS: f = Format::kIQ3_XXS; break;
        case QuantV2::IQ3_S: f = Format::kIQ3_S; break;
        default: return std::nullopt;
    }
    if (f != c.book.format) return std::nullopt;  // the codebook of another format
    OptionReaderV2 o{row};
    c.path = o.choice<Path>("path", {{"dot", Path::kDot}, {"mma", Path::kMma}});
    c.split = o.number("split");
    c.ahead = o.number("depth");
    c.smem = o.flag("table_smem");
    c.trigger = o.choice<Trigger>("trigger", {{"after_wait", Trigger::kAfterWait}, {"start", Trigger::kStart}});
    const bool linked = tuning_v2_detail::needs_pdl_neighbour(row), start = c.trigger == Trigger::kStart;
    if (linked && row.early_trigger != start) return std::nullopt;
    c.warps = row.warps_per_cta - (linked && !start ? 1 : 0);
    if (!o.ok || c.warps < 1 || c.split < 1 || c.warps % c.split != 0) return std::nullopt;
    return c;
}

// Task 13b, iq_groups_sm120.cuh, groups::Config: iq_groups_mma, a group of experts with M = 4 or 8 (a sum over at most 32 list entries). Options: split,
// table_smem (Config::smem). All rows ran in the safe order, so the trigger is kAfterWait. In a linked row warps_per_cta counts the extra warp that waits
// and triggers, Config::warps does not. Pass a Config that has the codebook.
template <class GroupsConfig>
std::optional<GroupsConfig> to_iq_groups_v2(const KernelTuningV2& row, GroupsConfig c) {
    using Format = decltype(c.book.format);
    using Trigger = decltype(c.trigger);
    Format f{};
    switch (row.quant) {
        case QuantV2::IQ2_XXS: f = Format::kIQ2_XXS; break;
        case QuantV2::IQ2_XS: f = Format::kIQ2_XS; break;
        case QuantV2::IQ2_S: f = Format::kIQ2_S; break;
        case QuantV2::IQ3_XXS: f = Format::kIQ3_XXS; break;
        case QuantV2::IQ3_S: f = Format::kIQ3_S; break;
        default: return std::nullopt;
    }
    if (f != c.book.format) return std::nullopt;  // the codebook of another format
    OptionReaderV2 o{row};
    c.split = o.number("split");
    c.smem = o.flag("table_smem");
    c.trigger = Trigger::kAfterWait;
    const bool linked = tuning_v2_detail::needs_pdl_neighbour(row);
    if (linked && row.early_trigger) return std::nullopt;
    c.warps = row.warps_per_cta - (linked ? 1 : 0);
    if (!o.ok || c.warps < 1 || c.split < 1 || c.warps % c.split != 0) return std::nullopt;
    return c;
}

// Tasks 14 (MXFP4, NVFP4) and 14c (MXFP8), tma_fp_gemm.cuh, gemm::FpConfig. ctas_per_sm = cta_per_sm_cap. Options: tile (index into
// fp_tiles<F>(); the tile itself is in mma_tile_m and mma_tile_n), snap, m_inner, late_trigger. The format is a template argument of the kernel.
template <class FpConfig>
std::optional<FpConfig> to_fp_gemm_v2(const KernelTuningV2& row) {
    if (row.quant != QuantV2::MXFP4 && row.quant != QuantV2::NVFP4 && row.quant != QuantV2::MXFP8) return std::nullopt;
    OptionReaderV2 o{row};
    FpConfig c;
    c.tile = o.number("tile");
    c.ctas_per_sm = row.cta_per_sm_cap;
    c.snap = o.number("snap");
    c.m_inner = o.flag("m_inner");
    c.late_trigger = o.flag("late_trigger");
    if (!o.ok || c.tile < 0 || c.ctas_per_sm < 1 || (tuning_v2_detail::needs_pdl_neighbour(row) && row.early_trigger == c.late_trigger)) return std::nullopt;
    return c;
}

// Task 14b, tma_quant_gemm.cuh, qgemm::Config. Options: tile (index into tiles<F>()), ctas, snap, spread, m_inner, late_trigger. The format is a
// template argument of the kernel. Runtime inputs: pass a Config that has the codebook (IQ formats) and the progress words.
template <class QuantConfig>
std::optional<QuantConfig> to_quant_gemm_v2(const KernelTuningV2& row, QuantConfig c) {
    if (row.quant != QuantV2::IQ2_XXS && row.quant != QuantV2::IQ2_S && row.quant != QuantV2::IQ3_XXS && row.quant != QuantV2::IQ3_S && row.quant != QuantV2::Q4_K) return std::nullopt;
    OptionReaderV2 o{row};
    c.tile = o.number("tile");
    c.ctas = o.number("ctas");
    c.snap = o.number("snap");
    c.spread = o.flag("spread");
    c.m_inner = o.flag("m_inner");
    c.late_trigger = o.flag("late_trigger");
    if (!o.ok || c.tile < 0 || c.ctas < 1 || (tuning_v2_detail::needs_pdl_neighbour(row) && row.early_trigger == c.late_trigger)) return std::nullopt;
    return c;
}

// Task 16, q4_sm120.cuh, q4::Config. rows = fat_rows, warps = warps_per_cta, blocks_per_sm = cta_per_sm_cap, early_trigger, split = split_k. Options:
// spread, batch, groups, mma. batch > 0 selects the whole-row kernel (rows, batch, groups, split, warps), mma the tensor-core kernel (split, warps),
// otherwise it is the general kernel (rows, spread, warps, blocks_per_sm). q4_quantize_gemv_sm120 is the quantiser and then this kernel, two launches.
template <class Q4Config>
std::optional<Q4Config> to_q4_v2(const KernelTuningV2& row) {
    if (row.quant != QuantV2::Q4_K && row.quant != QuantV2::Q4_0) return std::nullopt;
    OptionReaderV2 o{row};
    Q4Config c;
    using Format = decltype(c.format);
    c.format = row.quant == QuantV2::Q4_K ? Format::Q4_K : Format::Q4_0;
    c.rows = row.fat_rows;
    c.spread = o.number("spread");
    c.warps = row.warps_per_cta;
    c.blocks_per_sm = row.cta_per_sm_cap;
    c.sm_count = row.sm_count;
    c.early_trigger = row.early_trigger;
    c.batch = o.number("batch");
    c.groups = o.number("groups");
    c.split = row.split_k;
    c.mma = o.flag("mma");
    if (!o.ok || (c.batch == 0 && !c.mma && c.blocks_per_sm < 1)) return std::nullopt;  // 0 means "no limit" in the table, but the kernel needs a number
    return c;
}

// Task 16b, q4_plain_sm120.cuh, q4_plain::Config of q4_plain_gemv_sm120: Q4_0, M = 4 and 8, one matrix, FP32 activations. rows = fat_rows, warps =
// warps_per_cta. No options. It never triggers before its own wait.
template <class PlainConfig>
std::optional<PlainConfig> to_q4_plain_v2(const KernelTuningV2& row) {
    if (row.quant != QuantV2::Q4_0 || row.early_trigger || row.fat_rows < 1 || row.warps_per_cta < 1) return std::nullopt;
    PlainConfig c;
    c.rows = row.fat_rows;
    c.warps = row.warps_per_cta;
    return c;
}

// Task 18, kv_fp8_sm120.cuh, kv::Config (18c: to_half_kv_v2 below). splits = split_k, pdl = pdl_mode. Option: late_trigger. In these rows m = tokens per step, n = query
// heads, k = context length, and the variant is "kv_heads=1". Options window and parts describe the call; they are not in the Config.
// gqa_fp8kv_sm120 has one more option: capped = 1 means the build within 64 registers, launch_gqa<3, true>, a template argument. Check
// option_v2(row, "capped"), and use the splits of the row: default_gqa_config() computes them for the larger build.
template <class KvConfig>
std::optional<KvConfig> to_kv_v2(const KernelTuningV2& row) {
    if (row.quant != QuantV2::FP8 && row.quant != QuantV2::FP16 && row.quant != QuantV2::Q8_0) return std::nullopt;
    OptionReaderV2 o{row};
    KvConfig c;
    c.splits = row.split_k;
    c.pdl = row.pdl_mode;
    c.late_trigger = o.flag("late_trigger");
    if (!o.ok) return std::nullopt;
    return c;
}

// Task 18c, kv_fp16_q8_sm120.cuh, kv::HalfConfig: kv::Config and `sums`. Option besides those of to_kv_v2: accumulator, "f32" (the default) or "f16", which
// is less exact with sharp scores.
template <class HalfConfig>
std::optional<HalfConfig> to_half_kv_v2(const KernelTuningV2& row) {
    if (row.quant != QuantV2::FP16 && row.quant != QuantV2::Q8_0) return std::nullopt;
    std::optional<HalfConfig> c = to_kv_v2<HalfConfig>(row);
    if (!c) return std::nullopt;
    OptionReaderV2 o{row};
    using Sums = decltype(c->sums);
    c->sums = o.choice<Sums>("accumulator", {{"f32", Sums::kF32}, {"f16", Sums::kF16}});
    if (!o.ok) return std::nullopt;
    return c;
}

// Task 18, indexer_sm120.cuh, indexer::Config. Options: grid, warps, finish_ctas, pdl, pdl_finish, refresh. In these rows n = k of the top-k and
// k = entries (tokens / tokens per key), and the variant is "heads=16,key_dim=128". Key format, heads, key_dim and M are template arguments of the kernel.
template <class IndexerConfig>
std::optional<IndexerConfig> to_indexer_v2(const KernelTuningV2& row) {
    if (row.quant != QuantV2::FP8 && row.quant != QuantV2::FP16) return std::nullopt;
    OptionReaderV2 o{row};
    IndexerConfig c;
    c.grid = o.number("grid");
    c.warps = o.number("warps");
    c.finish_ctas = o.number("finish_ctas");
    c.pdl = o.flag("pdl");
    c.pdl_finish = o.flag("pdl_finish");
    c.refresh = o.number("refresh");
    if (!o.ok) return std::nullopt;
    return c;
}

// Task 19, zeroskip_sm120.cuh, zeroskip::Config. warps = warps_per_cta. Options: rows (per lane), lanes, stages, part_log2,
// late_trigger. These kernels never trigger before their own wait: Config::early_trigger = true means right after it and is late_trigger = 0 in the
// table, and the column early_trigger is always false.
// Runtime inputs that the caller sets afterwards: levels (IQ formats) and scratch (sum = true or part_log2 > 0).
template <class ZeroskipConfig>
std::optional<ZeroskipConfig> to_zeroskip_v2(const KernelTuningV2& row) {
    ZeroskipConfig c;
    using Format = decltype(c.format);
    switch (row.quant) {
        case QuantV2::IQ2_XXS: c.format = Format::IQ2_XXS; break;
        case QuantV2::IQ2_S: c.format = Format::IQ2_S; break;
        case QuantV2::IQ3_XXS: c.format = Format::IQ3_XXS; break;
        case QuantV2::IQ3_S: c.format = Format::IQ3_S; break;
        case QuantV2::Q4_K: c.format = Format::Q4_K; break;
        case QuantV2::Q8_0: c.format = Format::Q8_0; break;
        default: return std::nullopt;
    }
    OptionReaderV2 o{row};
    c.rows = o.number("rows");
    c.lanes = o.number("lanes");
    c.stages = o.number("stages");
    c.part_log2 = o.number("part_log2");
    c.warps = row.warps_per_cta;
    c.early_trigger = !o.flag("late_trigger");
    if (!o.ok || row.early_trigger) return std::nullopt;
    return c;
}

// Task 19, zeroskip_sm120.cuh, zeroskip::SkipConfig of blockskip_gemv_q81, for launch_blockskip(). warps = warps_per_cta. Option: split_log2, and
// split_k = 1 << split_log2. early_trigger as in to_zeroskip_v2. It reads the original block layout and only has Q4_K and Q8_0.
template <class SkipConfig>
std::optional<SkipConfig> to_blockskip_v2(const KernelTuningV2& row) {
    SkipConfig c;
    using Format = decltype(c.format);
    if (row.quant != QuantV2::Q4_K && row.quant != QuantV2::Q8_0) return std::nullopt;
    c.format = row.quant == QuantV2::Q4_K ? Format::Q4_K : Format::Q8_0;
    OptionReaderV2 o{row};
    c.warps = row.warps_per_cta;
    c.split_log2 = o.number("split_log2");
    c.early_trigger = !o.flag("late_trigger");
    if (!o.ok || row.early_trigger || c.split_log2 < 0 || c.split_log2 > 8 || row.split_k != 1 << c.split_log2) return std::nullopt;
    return c;
}

// Task 21b, dense_sm120.cuh, dense::Config. warps = warps_per_cta, split = split_k, fat_rows. Options: lane_rows, ahead,
// late_trigger, plain, batch_rows. max_ctas = cta_per_sm_cap * sm_count, which only the plain kernel has. order is kSolo for a row with early_trigger and kFirstReader otherwise; where the kernel stands behind such a first reader, the
// caller can change it to kLaterReader. Set by the caller afterwards: for IQ4_XS, the levels with set_levels().
// The variant names the activations and whether experts are summed: "act=f32,sum=0"; act is f32, q81 or q16.
template <class DenseConfig>
std::optional<DenseConfig> to_dense_v2(const KernelTuningV2& row) {
    DenseConfig c;
    using Fmt = decltype(c.fmt);
    switch (row.quant) {
        case QuantV2::BF16: c.fmt = Fmt::BF16; break;
        case QuantV2::F32: c.fmt = Fmt::F32; break;
        case QuantV2::Q8_0: c.fmt = Fmt::Q8_0; break;
        case QuantV2::Q6_K: c.fmt = Fmt::Q6_K; break;
        case QuantV2::IQ4_XS: c.fmt = Fmt::IQ4_XS; break;
        default: return std::nullopt;
    }
    OptionReaderV2 o{row};
    c.warps = row.warps_per_cta;
    c.split = row.split_k;
    c.fat_rows = row.fat_rows;
    c.lane_rows = o.number("lane_rows");
    c.ahead = o.number("ahead");
    c.late_trigger = o.flag("late_trigger");
    c.plain = o.flag("plain");
    c.batch_rows = o.number("batch_rows");
    c.max_ctas = row.cta_per_sm_cap * row.sm_count;
    if (!c.plain && c.max_ctas != 0) return std::nullopt;
    using Order = decltype(c.order);
    c.order = tuning_v2_detail::triggers_early(row) ? Order::kSolo : Order::kFirstReader;
    if (!o.ok) return std::nullopt;
    return c;
}

}  // namespace strata::cuda::sm120

#endif  // STRATA_CUDA_SM120_TABLE_ADAPTERS_V2_HPP
