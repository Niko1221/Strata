#pragma once
// Cleanroom MoE Router Profiler (Prefill vs Decode split) & Teacher-Forced SCORE (SSCR v1)
// for Hy4.1-Flash (41 x 512, top-16).
//
// Zero GPU dependencies, header-only, portable across CUDA, HIP, SYCL, Metal, and CPU backends.
// Tracks (count, top1, sum_w, max_w) separately for Prefill and Decode across all (L, E),
// supports STATS_RESET / STATS_DUMP (binary STRS v1 + JSON), and provides SSCR v1 binary
// serialization + exact token-level Top-32 KL divergence computation.

#include "strata/hy4flash_gguf/expert_mask.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <string>
#include <vector>

namespace strata::hy4_flash {

enum class StatsPhase : int32_t {
    Prefill = 0,
    Decode = 1,
};

/// 32-byte device/host-shared routing accumulator per (layer, expert).
/// GPU atomic kernel updates `count`, `top1`, `sum_w` (FP64), and `max_w_bits` (IEEE-754 uint32 of non-negative float).
struct alignas(8) ExpertStatSlot {
    uint64_t count = 0;       ///< Total top-k selections
    uint64_t top1 = 0;        ///< Rank-0 (top-1) selections
    double sum_w = 0.0;       ///< Sum of normalized routing weights (sum across top-k = 1.0 per token)
    uint32_t max_w_bits = 0;  ///< IEEE-754 bit pattern of peak non-negative normalized routing weight
    uint32_t pad = 0;

    float max_w() const noexcept {
        float v = 0.0f;
        std::memcpy(&v, &max_w_bits, sizeof(float));
        return v;
    }

    void observe_max_w(float w) noexcept {
        if (!(w > 0.0f)) return;
        uint32_t bits = 0u;
        std::memcpy(&bits, &w, sizeof(uint32_t));
        if (bits > max_w_bits) max_w_bits = bits;
    }
};
static_assert(sizeof(ExpertStatSlot) == 32u, "ExpertStatSlot must be 32 bytes for direct GPU/host layout");

inline constexpr uint32_t kExpertStatsMagic = 0x53525453u;  // "STRS" little-endian
inline constexpr uint32_t kExpertStatsVersion = 1u;

inline constexpr uint32_t kScoreMagic = 0x52435353u;        // "SSCR" little-endian
inline constexpr uint32_t kScoreVersion = 1u;
inline constexpr uint32_t kScoreTopK = 32u;

namespace detail {

inline void write_u64_le(uint8_t* dst, uint64_t v) noexcept {
    for (int i = 0; i < 8; ++i) dst[i] = static_cast<uint8_t>((v >> (8 * i)) & 0xFFu);
}

inline uint64_t read_u64_le(const uint8_t* src) noexcept {
    uint64_t v = 0u;
    for (int i = 0; i < 8; ++i) v |= static_cast<uint64_t>(src[i]) << (8 * i);
    return v;
}

inline void write_f32_le(uint8_t* dst, float f) noexcept {
    uint32_t u = 0u;
    std::memcpy(&u, &f, sizeof(uint32_t));
    write_u32_le(dst, u);
}

inline float read_f32_le(const uint8_t* src) noexcept {
    const uint32_t u = read_u32_le(src);
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(float));
    return f;
}

inline void write_f64_le(uint8_t* dst, double d) noexcept {
    uint64_t u = 0u;
    std::memcpy(&u, &d, sizeof(uint64_t));
    write_u64_le(dst, u);
}

inline double read_f64_le(const uint8_t* src) noexcept {
    const uint64_t u = read_u64_le(src);
    double d = 0.0;
    std::memcpy(&d, &u, sizeof(double));
    return d;
}

}  // namespace detail

/// Diagnostic report verifying router-profiler invariants (mean_k == top_k, mean_sum_w == 1.0, leaks == 0).
struct PhaseInvariantReport {
    bool ok = false;
    uint64_t total_tokens = 0;
    uint64_t total_routings = 0;
    double mean_k = 0.0;
    double max_k_err = 0.0;
    double mean_sum_w = 0.0;
    double max_sum_w_err = 0.0;
    uint64_t masked_leaks = 0;
    int32_t worst_layer = -1;
};

/// Host-side MoE router profiler storing Prefill and Decode statistics across all (n_layers x n_experts).
class ExpertStats {
public:
    struct PhaseData {
        uint64_t tokens = 0;
        std::vector<uint64_t> layer_tokens;
        std::vector<ExpertStatSlot> slots;
    };

    ExpertStats() = default;

    bool init(int32_t n_layers, int32_t n_experts, int32_t top_k) {
        if (n_layers <= 0 || n_experts <= 0 || top_k <= 0 || top_k > n_experts) return false;
        n_layers_ = n_layers;
        n_experts_ = n_experts;
        top_k_ = top_k;
        const std::size_t total = static_cast<std::size_t>(n_layers) * static_cast<std::size_t>(n_experts);
        for (int p = 0; p < 2; ++p) {
            phases_[p].tokens = 0;
            phases_[p].layer_tokens.assign(static_cast<std::size_t>(n_layers), 0u);
            phases_[p].slots.assign(total, ExpertStatSlot{});
        }
        return true;
    }

    /// Implements `STATS_RESET`: clears all Prefill & Decode counters while keeping geometry intact.
    void reset() noexcept {
        for (int p = 0; p < 2; ++p) {
            phases_[p].tokens = 0;
            std::fill(phases_[p].layer_tokens.begin(), phases_[p].layer_tokens.end(), 0u);
            std::fill(phases_[p].slots.begin(), phases_[p].slots.end(), ExpertStatSlot{});
        }
    }

    int32_t n_layers() const noexcept { return n_layers_; }
    int32_t n_experts() const noexcept { return n_experts_; }
    int32_t top_k() const noexcept { return top_k_; }
    std::size_t total_slots() const noexcept {
        return static_cast<std::size_t>(n_layers_) * static_cast<std::size_t>(n_experts_);
    }

    const PhaseData& phase(StatsPhase p) const noexcept {
        return phases_[p == StatsPhase::Prefill ? 0 : 1];
    }
    PhaseData& phase_mut(StatsPhase p) noexcept {
        return phases_[p == StatsPhase::Prefill ? 0 : 1];
    }

    const ExpertStatSlot& at(StatsPhase p, int32_t layer, int32_t expert) const noexcept {
        return phase(p).slots[static_cast<std::size_t>(layer) * static_cast<std::size_t>(n_experts_) +
                              static_cast<std::size_t>(expert)];
    }

    /// Merge a GPU readback buffer (`n_layers * n_experts` slots) into host state for `p`.
    bool merge_device_slots(StatsPhase p, const ExpertStatSlot* src, std::size_t count,
                            uint64_t add_tokens) noexcept {
        PhaseData& dst = phase_mut(p);
        if (src == nullptr || count != dst.slots.size()) return false;
        dst.tokens += add_tokens;
        for (uint64_t& lt : dst.layer_tokens) lt += add_tokens;
        for (std::size_t i = 0; i < count; ++i) {
            dst.slots[i].count += src[i].count;
            dst.slots[i].top1 += src[i].top1;
            dst.slots[i].sum_w += src[i].sum_w;
            if (src[i].max_w_bits > dst.slots[i].max_w_bits) dst.slots[i].max_w_bits = src[i].max_w_bits;
        }
        return true;
    }

    /// Record routing outputs directly on CPU (useful for CPU-only paths or unit tests).
    bool observe_layer_host(StatsPhase p, int32_t layer, const int32_t* ids, const float* weights,
                            int32_t n_tok, float routed_scale = 1.0f) noexcept {
        if (layer < 0 || layer >= n_layers_ || ids == nullptr || weights == nullptr || n_tok <= 0) return false;
        PhaseData& dst = phase_mut(p);
        const float inv_scale = (routed_scale != 0.0f) ? (1.0f / routed_scale) : 1.0f;
        const std::size_t row_base = static_cast<std::size_t>(layer) * static_cast<std::size_t>(n_experts_);
        dst.layer_tokens[static_cast<std::size_t>(layer)] += static_cast<uint64_t>(n_tok);
        if (layer == 0) dst.tokens += static_cast<uint64_t>(n_tok);
        for (int32_t t = 0; t < n_tok; ++t) {
            for (int32_t r = 0; r < top_k_; ++r) {
                const int32_t e = ids[static_cast<std::size_t>(t) * static_cast<std::size_t>(top_k_) +
                                      static_cast<std::size_t>(r)];
                if (e < 0 || e >= n_experts_) continue;
                const float wn = weights[static_cast<std::size_t>(t) * static_cast<std::size_t>(top_k_) +
                                         static_cast<std::size_t>(r)] * inv_scale;
                ExpertStatSlot& s = dst.slots[row_base + static_cast<std::size_t>(e)];
                ++s.count;
                if (r == 0) ++s.top1;
                s.sum_w += static_cast<double>(wn);
                s.observe_max_w(wn);
            }
        }
        return true;
    }

    /// Verify strict profiler invariants across all layers:
    ///   - mean_k == top_k
    ///   - mean_sum_w == 1.0
    ///   - masked_leaks == 0 (when `mask` is provided)
    PhaseInvariantReport verify_invariants(StatsPhase p, const ExpertMask* mask = nullptr,
                                           double tol_k = 1e-9, double tol_w = 1e-4) const noexcept {
        PhaseInvariantReport rep{};
        const PhaseData& pd = phase(p);
        rep.total_tokens = pd.tokens;
        if (n_layers_ <= 0 || n_experts_ <= 0 || pd.slots.size() != total_slots()) return rep;

        double sum_layer_k = 0.0;
        double sum_layer_w = 0.0;
        int32_t counted_layers = 0;
        bool all_ok = true;

        for (int32_t l = 0; l < n_layers_; ++l) {
            const uint64_t ltok = pd.layer_tokens[static_cast<std::size_t>(l)];
            const std::size_t base = static_cast<std::size_t>(l) * static_cast<std::size_t>(n_experts_);
            uint64_t l_cnt = 0;
            double l_w = 0.0;
            for (int32_t e = 0; e < n_experts_; ++e) {
                const ExpertStatSlot& s = pd.slots[base + static_cast<std::size_t>(e)];
                l_cnt += s.count;
                l_w += s.sum_w;
                if (mask != nullptr && mask->active() && mask->is_masked(l, e)) {
                    if (s.count != 0u || s.top1 != 0u || s.sum_w != 0.0 || s.max_w_bits != 0u) {
                        rep.masked_leaks += (s.count > 0u ? s.count : 1u);
                        all_ok = false;
                    }
                }
            }
            rep.total_routings += l_cnt;
            if (ltok > 0u) {
                const double mk = static_cast<double>(l_cnt) / static_cast<double>(ltok);
                const double mw = l_w / static_cast<double>(ltok);
                const double ek = std::fabs(mk - static_cast<double>(top_k_));
                const double ew = std::fabs(mw - 1.0);
                sum_layer_k += mk;
                sum_layer_w += mw;
                ++counted_layers;
                if (ek > rep.max_k_err) {
                    rep.max_k_err = ek;
                    if (ek > tol_k) rep.worst_layer = l;
                }
                if (ew > rep.max_sum_w_err) {
                    rep.max_sum_w_err = ew;
                    if (ew > tol_w) rep.worst_layer = l;
                }
                if (ek > tol_k || ew > tol_w) all_ok = false;
            }
        }
        if (counted_layers > 0) {
            rep.mean_k = sum_layer_k / static_cast<double>(counted_layers);
            rep.mean_sum_w = sum_layer_w / static_cast<double>(counted_layers);
        } else {
            all_ok = (rep.masked_leaks == 0u);
        }
        rep.ok = all_ok && (rep.masked_leaks == 0u);
        return rep;
    }

    /// Serialize binary STRS v1 (`STATS_DUMP <path.strs>`).
    bool serialize_binary(std::vector<uint8_t>& out, std::string& err) const {
        out.clear();
        err.clear();
        if (n_layers_ <= 0 || n_experts_ <= 0) {
            err = "expert_stats: uninitialized";
            return false;
        }
        const std::size_t n_slots = total_slots();
        // Header (40 bytes): magic(4), ver(4), nl(4), ne(4), top_k(4), pad(4), pf_tok(8), dec_tok(8), crc(4) = 44 B
        constexpr std::size_t kHdr = 44u;
        const std::size_t layer_tok_bytes = 2u * static_cast<std::size_t>(n_layers_) * 8u;
        const std::size_t slot_bytes = 2u * n_slots * 28u;  // count(8)+top1(8)+sum_w(8)+max_w_bits(4)
        out.resize(kHdr + layer_tok_bytes + slot_bytes, 0u);

        detail::write_u32_le(out.data() + 0, kExpertStatsMagic);
        detail::write_u32_le(out.data() + 4, kExpertStatsVersion);
        detail::write_u32_le(out.data() + 8, static_cast<uint32_t>(n_layers_));
        detail::write_u32_le(out.data() + 12, static_cast<uint32_t>(n_experts_));
        detail::write_u32_le(out.data() + 16, static_cast<uint32_t>(top_k_));
        detail::write_u32_le(out.data() + 20, 0u);
        detail::write_u64_le(out.data() + 24, phases_[0].tokens);
        detail::write_u64_le(out.data() + 32, phases_[1].tokens);

        uint8_t* p = out.data() + kHdr;
        for (int ph = 0; ph < 2; ++ph) {
            for (int32_t l = 0; l < n_layers_; ++l) {
                detail::write_u64_le(p, phases_[ph].layer_tokens[static_cast<std::size_t>(l)]);
                p += 8;
            }
        }
        for (int ph = 0; ph < 2; ++ph) {
            for (std::size_t i = 0; i < n_slots; ++i) {
                const ExpertStatSlot& s = phases_[ph].slots[i];
                detail::write_u64_le(p + 0, s.count);
                detail::write_u64_le(p + 8, s.top1);
                detail::write_f64_le(p + 16, s.sum_w);
                detail::write_u32_le(p + 24, s.max_w_bits);
                p += 28;
            }
        }
        uint32_t crc = detail::expert_mask_crc32_update(0u, out.data(), 40u);
        crc = detail::expert_mask_crc32_update(crc, out.data() + kHdr, out.size() - kHdr);
        detail::write_u32_le(out.data() + 40, crc);
        return true;
    }

    bool deserialize_binary(const uint8_t* data, std::size_t size, std::string& err) {
        err.clear();
        constexpr std::size_t kHdr = 44u;
        if (data == nullptr || size < kHdr) {
            err = "expert_stats: STRS buffer truncated";
            return false;
        }
        if (detail::read_u32_le(data + 0) != kExpertStatsMagic ||
            detail::read_u32_le(data + 4) != kExpertStatsVersion) {
            err = "expert_stats: invalid STRS header";
            return false;
        }
        const int32_t nl = static_cast<int32_t>(detail::read_u32_le(data + 8));
        const int32_t ne = static_cast<int32_t>(detail::read_u32_le(data + 12));
        const int32_t tk = static_cast<int32_t>(detail::read_u32_le(data + 16));
        if (!init(nl, ne, tk)) {
            err = "expert_stats: invalid STRS dimensions";
            return false;
        }
        const std::size_t n_slots = total_slots();
        const std::size_t expected = kHdr + 2u * static_cast<std::size_t>(nl) * 8u + 2u * n_slots * 28u;
        if (size != expected) {
            err = "expert_stats: STRS size mismatch";
            return false;
        }
        const uint32_t expected_crc = detail::read_u32_le(data + 40);
        uint32_t crc = detail::expert_mask_crc32_update(0u, data, 40u);
        crc = detail::expert_mask_crc32_update(crc, data + kHdr, size - kHdr);
        if (crc != expected_crc) {
            err = "expert_stats: STRS CRC32 mismatch";
            return false;
        }
        phases_[0].tokens = detail::read_u64_le(data + 24);
        phases_[1].tokens = detail::read_u64_le(data + 32);
        const uint8_t* p = data + kHdr;
        for (int ph = 0; ph < 2; ++ph) {
            for (int32_t l = 0; l < nl; ++l) {
                phases_[ph].layer_tokens[static_cast<std::size_t>(l)] = detail::read_u64_le(p);
                p += 8;
            }
        }
        for (int ph = 0; ph < 2; ++ph) {
            for (std::size_t i = 0; i < n_slots; ++i) {
                ExpertStatSlot& s = phases_[ph].slots[i];
                s.count = detail::read_u64_le(p + 0);
                s.top1 = detail::read_u64_le(p + 8);
                s.sum_w = detail::read_f64_le(p + 16);
                s.max_w_bits = detail::read_u32_le(p + 24);
                s.pad = 0u;
                p += 28;
            }
        }
        return true;
    }

    bool save_binary(const std::string& path, std::string& err) const {
        std::vector<uint8_t> buf;
        if (!serialize_binary(buf, err)) return false;
        std::ofstream f(path, std::ios::binary | std::ios::trunc);
        if (!f) { err = "expert_stats: cannot open '" + path + "'"; return false; }
        f.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
        if (!f) { err = "expert_stats: write failed for '" + path + "'"; return false; }
        return true;
    }

    bool load_binary(const std::string& path, std::string& err) {
        std::ifstream f(path, std::ios::binary | std::ios::ate);
        if (!f) { err = "expert_stats: cannot open '" + path + "'"; return false; }
        const std::streamoff sz = f.tellg();
        if (sz <= 0) { err = "expert_stats: empty file '" + path + "'"; return false; }
        f.seekg(0, std::ios::beg);
        std::vector<uint8_t> buf(static_cast<std::size_t>(sz));
        if (!f.read(reinterpret_cast<char*>(buf.data()), sz)) {
            err = "expert_stats: read failed for '" + path + "'";
            return false;
        }
        return deserialize_binary(buf.data(), buf.size(), err);
    }

    /// Serialize compact JSON report for `STATS_DUMP <path.json>`.
    std::string to_json(bool include_experts = true) const {
        const auto pf_rep = verify_invariants(StatsPhase::Prefill);
        const auto dec_rep = verify_invariants(StatsPhase::Decode);
        std::string out;
        out.reserve(include_experts ? total_slots() * 64u : 1024u);
        char hdr[512];
        std::snprintf(
            hdr, sizeof(hdr),
            "{\"format\":\"strata_expert_stats_v1\",\"n_layers\":%d,\"n_experts\":%d,\"top_k\":%d,"
            "\"prefill\":{\"tokens\":%llu,\"routings\":%llu,\"mean_k\":%.6f,\"mean_sum_w\":%.6f",
            n_layers_, n_experts_, top_k_,
            static_cast<unsigned long long>(pf_rep.total_tokens),
            static_cast<unsigned long long>(pf_rep.total_routings),
            pf_rep.mean_k, pf_rep.mean_sum_w);
        out += hdr;
        auto append_slots = [&](const PhaseData& pd) {
            if (!include_experts) return;
            out += ",\"experts\":[";
            char row[128];
            for (std::size_t i = 0; i < pd.slots.size(); ++i) {
                if (i > 0u) out.push_back(',');
                const ExpertStatSlot& s = pd.slots[i];
                std::snprintf(row, sizeof(row), "[%llu,%llu,%.8g,%.6g]",
                              static_cast<unsigned long long>(s.count),
                              static_cast<unsigned long long>(s.top1),
                              s.sum_w, static_cast<double>(s.max_w()));
                out += row;
            }
            out.push_back(']');
        };
        append_slots(phases_[0]);
        std::snprintf(
            hdr, sizeof(hdr),
            "},\"decode\":{\"tokens\":%llu,\"routings\":%llu,\"mean_k\":%.6f,\"mean_sum_w\":%.6f",
            static_cast<unsigned long long>(dec_rep.total_tokens),
            static_cast<unsigned long long>(dec_rep.total_routings),
            dec_rep.mean_k, dec_rep.mean_sum_w);
        out += hdr;
        append_slots(phases_[1]);
        out += "}}\n";
        return out;
    }

    bool save_json(const std::string& path, std::string& err, bool include_experts = true) const {
        err.clear();
        std::ofstream f(path, std::ios::binary | std::ios::trunc);
        if (!f) { err = "expert_stats: cannot open '" + path + "'"; return false; }
        const std::string js = to_json(include_experts);
        f.write(js.data(), static_cast<std::streamsize>(js.size()));
        if (!f) { err = "expert_stats: write failed for '" + path + "'"; return false; }
        return true;
    }

    /// Unified `STATS_DUMP <path>` dispatcher (writes JSON for `.json` suffix, binary STRS v1 otherwise).
    bool dump_to_path(const std::string& path, std::string& err) const {
        if (path.size() >= 5u && path.compare(path.size() - 5u, 5u, ".json") == 0) {
            return save_json(path, err, true);
        }
        return save_binary(path, err);
    }

private:
    int32_t n_layers_ = 0;
    int32_t n_experts_ = 0;
    int32_t top_k_ = 0;
    PhaseData phases_[2]{};
};

// =================================================================================================
// SCORE (`SSCR` v1) — Exact Teacher-Forced Perplexity + Top-32 Logprobs + Token-Level KL Divergence
// =================================================================================================

struct ScoreTokenRecord {
    int32_t target_id = -1;
    float target_logp = 0.0f;
    int32_t top_ids[kScoreTopK]{};
    float top_logp[kScoreTopK]{};
};

struct ScoreResult {
    uint32_t vocab_size = 0;
    uint32_t top_k = kScoreTopK;
    uint32_t flags = 0;
    double total_nll = 0.0;
    double ppl = 0.0;
    std::vector<ScoreTokenRecord> tokens;

    /// Recompute exact `total_nll` and `ppl` from `tokens` (`target_logp`).
    void finalize_ppl() noexcept {
        double nll = 0.0;
        for (const auto& r : tokens) nll -= static_cast<double>(r.target_logp);
        total_nll = nll;
        ppl = tokens.empty() ? 0.0 : std::exp(nll / static_cast<double>(tokens.size()));
    }
};

struct KlDivergenceReport {
    uint64_t n_tokens = 0;
    double base_ppl = 0.0;
    double cand_ppl = 0.0;
    double delta_ppl_pct = 0.0;
    double mean_kl = 0.0;
    double max_kl = 0.0;
    double top1_agreement = 0.0;
};

/// Serialize `ScoreResult` into binary `SSCR` v1 with CRC32 integrity protection.
inline bool serialize_sscr(const ScoreResult& res, std::vector<uint8_t>& out, std::string& err) {
    out.clear();
    err.clear();
    if (res.vocab_size == 0u || res.top_k == 0u || res.top_k > kScoreTopK) {
        err = "sscr: invalid vocab_size or top_k";
        return false;
    }
    constexpr std::size_t kHdr = 44u;
    const std::size_t rec_bytes = 8u + static_cast<std::size_t>(res.top_k) * 8u;
    out.assign(kHdr + res.tokens.size() * rec_bytes, 0u);

    detail::write_u32_le(out.data() + 0, kScoreMagic);
    detail::write_u32_le(out.data() + 4, kScoreVersion);
    detail::write_u32_le(out.data() + 8, res.vocab_size);
    detail::write_u32_le(out.data() + 12, static_cast<uint32_t>(res.tokens.size()));
    detail::write_u32_le(out.data() + 16, res.top_k);
    detail::write_u32_le(out.data() + 20, res.flags);
    detail::write_f64_le(out.data() + 24, res.total_nll);
    detail::write_f64_le(out.data() + 32, res.ppl);

    uint8_t* p = out.data() + kHdr;
    for (const auto& rec : res.tokens) {
        detail::write_u32_le(p + 0, static_cast<uint32_t>(rec.target_id));
        detail::write_f32_le(p + 4, rec.target_logp);
        p += 8;
        for (uint32_t k = 0; k < res.top_k; ++k) {
            detail::write_u32_le(p, static_cast<uint32_t>(rec.top_ids[k]));
            p += 4;
        }
        for (uint32_t k = 0; k < res.top_k; ++k) {
            detail::write_f32_le(p, rec.top_logp[k]);
            p += 4;
        }
    }
    uint32_t crc = detail::expert_mask_crc32_update(0u, out.data(), 40u);
    crc = detail::expert_mask_crc32_update(crc, out.data() + kHdr, out.size() - kHdr);
    detail::write_u32_le(out.data() + 40, crc);
    return true;
}

/// Deserialize binary `SSCR` v1 buffer with strict magic, version, length, and CRC32 checks.
inline bool deserialize_sscr(const uint8_t* data, std::size_t size, ScoreResult& out, std::string& err) {
    out = ScoreResult{};
    err.clear();
    constexpr std::size_t kHdr = 44u;
    if (data == nullptr || size < kHdr) {
        err = "sscr: buffer truncated";
        return false;
    }
    if (detail::read_u32_le(data + 0) != kScoreMagic) {
        err = "sscr: invalid magic";
        return false;
    }
    if (detail::read_u32_le(data + 4) != kScoreVersion) {
        err = "sscr: unsupported version";
        return false;
    }
    out.vocab_size = detail::read_u32_le(data + 8);
    const uint32_t n_tok = detail::read_u32_le(data + 12);
    out.top_k = detail::read_u32_le(data + 16);
    out.flags = detail::read_u32_le(data + 20);
    out.total_nll = detail::read_f64_le(data + 24);
    out.ppl = detail::read_f64_le(data + 32);
    const uint32_t expected_crc = detail::read_u32_le(data + 40);

    if (out.vocab_size == 0u || out.top_k == 0u || out.top_k > kScoreTopK) {
        err = "sscr: invalid header geometry";
        return false;
    }
    const std::size_t rec_bytes = 8u + static_cast<std::size_t>(out.top_k) * 8u;
    if (kHdr + static_cast<std::size_t>(n_tok) * rec_bytes != size) {
        err = "sscr: size mismatch";
        return false;
    }
    uint32_t crc = detail::expert_mask_crc32_update(0u, data, 40u);
    crc = detail::expert_mask_crc32_update(crc, data + kHdr, size - kHdr);
    if (crc != expected_crc) {
        err = "sscr: CRC32 mismatch";
        return false;
    }

    out.tokens.resize(n_tok);
    const uint8_t* p = data + kHdr;
    for (uint32_t t = 0; t < n_tok; ++t) {
        ScoreTokenRecord& rec = out.tokens[t];
        rec.target_id = static_cast<int32_t>(detail::read_u32_le(p + 0));
        rec.target_logp = detail::read_f32_le(p + 4);
        p += 8;
        for (uint32_t k = 0; k < out.top_k; ++k) {
            rec.top_ids[k] = static_cast<int32_t>(detail::read_u32_le(p));
            p += 4;
        }
        for (uint32_t k = 0; k < out.top_k; ++k) {
            rec.top_logp[k] = detail::read_f32_le(p);
            p += 4;
        }
        for (uint32_t k = out.top_k; k < kScoreTopK; ++k) {
            rec.top_ids[k] = -1;
            rec.top_logp[k] = -std::numeric_limits<float>::infinity();
        }
    }
    return true;
}

inline bool write_sscr_file(const std::string& path, const ScoreResult& res, std::string& err) {
    std::vector<uint8_t> buf;
    if (!serialize_sscr(res, buf, err)) return false;
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    if (!f) { err = "sscr: cannot open '" + path + "' for writing"; return false; }
    f.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
    if (!f) { err = "sscr: write failed for '" + path + "'"; return false; }
    return true;
}

inline bool read_sscr_file(const std::string& path, ScoreResult& out, std::string& err) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) { err = "sscr: cannot open '" + path + "'"; return false; }
    const std::streamoff sz = f.tellg();
    if (sz <= 0) { err = "sscr: empty file '" + path + "'"; return false; }
    f.seekg(0, std::ios::beg);
    std::vector<uint8_t> buf(static_cast<std::size_t>(sz));
    if (!f.read(reinterpret_cast<char*>(buf.data()), sz)) {
        err = "sscr: read failed for '" + path + "'";
        return false;
    }
    return deserialize_sscr(buf.data(), buf.size(), out, err);
}

/// Compute exact token-level Top-K KL divergence `D_KL(base || cand)` and PPL delta between two `SSCR` runs.
/// Exact KL vs self is identically `0.0`.
inline bool compute_sscr_kl(const ScoreResult& base, const ScoreResult& cand,
                            KlDivergenceReport& out, std::string& err) {
    out = KlDivergenceReport{};
    err.clear();
    if (base.tokens.size() != cand.tokens.size() || base.vocab_size != cand.vocab_size ||
        base.tokens.empty()) {
        err = "sscr: mismatched or empty ScoreResult";
        return false;
    }
    const uint32_t k_b = std::min(base.top_k, kScoreTopK);
    const uint32_t k_c = std::min(cand.top_k, kScoreTopK);
    const double rem_vocab = std::max(1.0, static_cast<double>(base.vocab_size) - static_cast<double>(k_c));

    out.n_tokens = base.tokens.size();
    out.base_ppl = base.ppl;
    out.cand_ppl = cand.ppl;
    out.delta_ppl_pct = (base.ppl > 0.0) ? ((cand.ppl / base.ppl - 1.0) * 100.0) : 0.0;

    double kl_sum = 0.0;
    uint64_t top1_hits = 0u;

    for (std::size_t t = 0; t < base.tokens.size(); ++t) {
        const auto& b = base.tokens[t];
        const auto& c = cand.tokens[t];
        if (b.top_ids[0] == c.top_ids[0]) ++top1_hits;

        double p_sum = 0.0;
        double q_sum = 0.0;
        for (uint32_t i = 0; i < k_b; ++i) {
            if (b.top_ids[i] >= 0 && std::isfinite(b.top_logp[i])) p_sum += std::exp(static_cast<double>(b.top_logp[i]));
        }
        for (uint32_t j = 0; j < k_c; ++j) {
            if (c.top_ids[j] >= 0 && std::isfinite(c.top_logp[j])) q_sum += std::exp(static_cast<double>(c.top_logp[j]));
        }
        const double p_tail = std::max(0.0, 1.0 - p_sum);
        const double q_tail = std::max(0.0, 1.0 - q_sum);
        // Uniform tail density fallback for base tokens absent from cand's top-K.
        double q_miss_logp = -40.0;
        if (q_tail > 1e-18) {
            q_miss_logp = std::log(q_tail / rem_vocab);
            if (k_c > 0u && std::isfinite(c.top_logp[k_c - 1u])) {
                q_miss_logp = std::min(q_miss_logp, static_cast<double>(c.top_logp[k_c - 1u]));
            }
        } else if (k_c > 0u && std::isfinite(c.top_logp[k_c - 1u])) {
            q_miss_logp = std::min(-25.0, static_cast<double>(c.top_logp[k_c - 1u]) - 1.0);
        }

        double tok_kl = 0.0;
        for (uint32_t i = 0; i < k_b; ++i) {
            const int32_t id = b.top_ids[i];
            if (id < 0 || !std::isfinite(b.top_logp[i])) continue;
            const double lp = static_cast<double>(b.top_logp[i]);
            const double p = std::exp(lp);
            double lq = q_miss_logp;
            for (uint32_t j = 0; j < k_c; ++j) {
                if (c.top_ids[j] == id && std::isfinite(c.top_logp[j])) {
                    lq = static_cast<double>(c.top_logp[j]);
                    break;
                }
            }
            tok_kl += p * (lp - lq);
        }
        if (p_tail > 1e-12) {
            const double qt_eff = std::max(q_tail, 1e-18);
            tok_kl += p_tail * (std::log(p_tail) - std::log(qt_eff));
        }
        if (tok_kl < 0.0 && tok_kl > -1e-9) tok_kl = 0.0;
        kl_sum += tok_kl;
        if (tok_kl > out.max_kl) out.max_kl = tok_kl;
    }

    out.mean_kl = kl_sum / static_cast<double>(base.tokens.size());
    out.top1_agreement = static_cast<double>(top1_hits) / static_cast<double>(base.tokens.size());
    return true;
}

}  // namespace strata::hy4_flash
