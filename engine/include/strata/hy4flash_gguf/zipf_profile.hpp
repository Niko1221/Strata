#pragma once
// Cleanroom offline Zipf `STRP` `--expert-profile` reader, writer, and warm-prior synthesizer
// for Hy4.1-Flash (ARCH-5 / ARCH-9).
//
// Binary compatibility:
//   - STRP v1 (matches Strata's tools/make_profile.py and core/expert_cache.cpp byte-for-byte):
//       magic[4]   = "STRP"
//       u32[5]     = { version=1, n_layers, n_expert, slots, n_ranked }
//       u16[2*nr]  = { (layer_0, expert_0), ..., (layer_{nr-1}, expert_{nr-1}) }
//       (optional trailing i32[n_layers * n_expert] rank lookup table)
//   - STRP v2 (extended prior table with explicit float32 per-expert routing probabilities):
//       magic[4]   = "STRP"
//       u32[5]     = { version=2, n_layers, n_expert, slots, n_ranked }
//       u16[2*nr]  = ranked (layer, expert) pairs
//       f32[L*E]   = per-(layer, expert) routing probability / hit mass p_hit[l * E + e]
//
// Copyright (c) 2026 Niko1221 and the Strata contributors, SPDX-License-Identifier: MIT.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <string>
#include <utility>
#include <vector>

namespace strata::hy4_flash {

struct ZipfExpertProfile {
    int32_t n_layers = 0;
    int32_t n_expert = 0;
    int32_t slots = 0;
    uint32_t version = 0;
    double zipf_s = 1.05;                                ///< Zipf exponent for v1 rank-only mass synthesis
    std::vector<std::pair<int32_t, int32_t>> ranked;     ///< hottest-first (layer, expert) pairs
    std::vector<float> p_hit;                            ///< [n_layers * n_expert] normalized per-layer mass

    bool valid() const noexcept {
        return n_layers > 0 && n_expert > 0 &&
               p_hit.size() == static_cast<std::size_t>(n_layers) * static_cast<std::size_t>(n_expert);
    }

    float prior_of(int32_t layer, int32_t expert) const noexcept {
        if (layer < 0 || layer >= n_layers || expert < 0 || expert >= n_expert) return 0.0f;
        const std::size_t idx = static_cast<std::size_t>(layer) * static_cast<std::size_t>(n_expert) +
                                static_cast<std::size_t>(expert);
        return idx < p_hit.size() ? p_hit[idx] : 0.0f;
    }

    /// Export fixed-point uint16_t warm-start scores compatible with `ExpertHeat::import_scores()`
    /// (scale 64 = 1.0 slow heat; hottest expert receives `max_warm_heat`, default 8.0).
    void export_warm_heat_u16(std::vector<uint16_t>& out, float max_warm_heat = 8.0f) const {
        const std::size_t total = static_cast<std::size_t>(n_layers) * static_cast<std::size_t>(n_expert);
        out.assign(total, 0u);
        if (!valid() || !(max_warm_heat > 0.0f)) return;
        float peak = 0.0f;
        for (float v : p_hit) peak = std::max(peak, v);
        if (!(peak > 0.0f)) return;
        const float scale = (max_warm_heat * 64.0f) / peak;
        for (std::size_t i = 0; i < total; ++i) {
            const float s = p_hit[i] * scale;
            out[i] = s >= 65535.0f ? uint16_t{65535u} : (s > 0.0f ? static_cast<uint16_t>(s + 0.5f) : uint16_t{0u});
        }
    }

    /// Return the top `budget_slots` hottest (layer, expert) pairs for initial VRAM residency pre-warming.
    std::vector<std::pair<int32_t, int32_t>> top_resident_pairs(std::size_t budget_slots) const {
        if (!valid() || budget_slots == 0) return {};
        const std::size_t total = static_cast<std::size_t>(n_layers) * static_cast<std::size_t>(n_expert);
        const std::size_t take = std::min(budget_slots, total);
        if (ranked.size() >= take) {
            return std::vector<std::pair<int32_t, int32_t>>(ranked.begin(), ranked.begin() + static_cast<std::ptrdiff_t>(take));
        }
        std::vector<std::size_t> idx(total);
        std::iota(idx.begin(), idx.end(), 0);
        std::stable_sort(idx.begin(), idx.end(), [&](std::size_t a, std::size_t b) {
            return p_hit[a] > p_hit[b];
        });
        std::vector<std::pair<int32_t, int32_t>> out;
        out.reserve(take);
        for (std::size_t i = 0; i < take; ++i) {
            out.emplace_back(static_cast<int32_t>(idx[i] / static_cast<std::size_t>(n_expert)),
                             static_cast<int32_t>(idx[i] % static_cast<std::size_t>(n_expert)));
        }
        return out;
    }

    /// Protected Zipf-head pin count on tight partial-VRAM caches (< 25% resident).
    static std::size_t protected_pin_slots(std::size_t vram_slots, std::size_t total_experts,
                                           bool calibrated_strp) noexcept {
        if (!calibrated_strp || vram_slots == 0 || total_experts == 0) return 0;
        const double cov = static_cast<double>(vram_slots) / static_cast<double>(total_experts);
        if (cov >= 0.40) return 0;
        const double frac = (cov < 0.25) ? 0.35 : 0.20;
        return static_cast<std::size_t>(static_cast<double>(vram_slots) * frac);
    }
};

namespace detail {

inline void synthesize_zipf_mass(ZipfExpertProfile& p) {
    const std::size_t L = static_cast<std::size_t>(p.n_layers);
    const std::size_t E = static_cast<std::size_t>(p.n_expert);
    const std::size_t N = L * E;
    p.p_hit.assign(N, 0.0f);
    std::vector<uint8_t> seen(N, 0u);
    std::vector<double> layer_rank(L, 0.0);
    std::vector<double> raw(N, 0.0);
    const double s = std::max(0.0, p.zipf_s);
    for (const auto& [l, e] : p.ranked) {
        if (l < 0 || l >= p.n_layers || e < 0 || e >= p.n_expert) continue;
        const std::size_t id = static_cast<std::size_t>(l) * E + static_cast<std::size_t>(e);
        if (seen[id]) continue;
        seen[id] = 1u;
        layer_rank[static_cast<std::size_t>(l)] += 1.0;
        raw[id] = std::pow(layer_rank[static_cast<std::size_t>(l)], -s);
    }
    for (std::size_t id = 0; id < N; ++id) {
        if (seen[id]) continue;
        const std::size_t l = id / E;
        layer_rank[l] += 1.0;
        raw[id] = std::pow(layer_rank[l], -s);
    }
    for (std::size_t l = 0; l < L; ++l) {
        double z = 0.0;
        for (std::size_t e = 0; e < E; ++e) z += raw[l * E + e];
        for (std::size_t e = 0; e < E; ++e) {
            p.p_hit[l * E + e] = (z > 0.0) ? static_cast<float>(raw[l * E + e] / z)
                                           : static_cast<float>(1.0 / static_cast<double>(E));
        }
    }
}

}  // namespace detail

/// Read a Strata `STRP` v1 (rank-only) or v2 (rank + float32 probability table) profile from disk.
inline bool read_strp_profile(const std::string& path, int32_t expected_layers, int32_t expected_experts,
                              ZipfExpertProfile& out, std::string& err, double zipf_s = 1.05) {
    out = ZipfExpertProfile{};
    err.clear();
    if (expected_layers <= 0 || expected_experts <= 0) {
        err = "read_strp_profile: invalid model geometry";
        return false;
    }
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) {
        err = "read_strp_profile: cannot open " + path;
        return false;
    }
    char magic[4]{};
    uint32_t hdr[5]{};
    if (std::fread(magic, 1, 4, f) != 4 || std::fread(hdr, 4, 5, f) != 5) {
        std::fclose(f);
        err = "read_strp_profile: truncated header in " + path;
        return false;
    }
    if (std::memcmp(magic, "STRP", 4) != 0) {
        std::fclose(f);
        err = "read_strp_profile: invalid magic (expected STRP) in " + path;
        return false;
    }
    const uint32_t ver = hdr[0], nl = hdr[1], ne = hdr[2], slots = hdr[3], n_ranked = hdr[4];
    if (ver != 1u && ver != 2u) {
        std::fclose(f);
        err = "read_strp_profile: unsupported STRP version " + std::to_string(ver);
        return false;
    }
    if (static_cast<int32_t>(nl) != expected_layers || static_cast<int32_t>(ne) != expected_experts) {
        std::fclose(f);
        err = "read_strp_profile: geometry mismatch (" + std::to_string(nl) + "x" + std::to_string(ne) +
              " vs expected " + std::to_string(expected_layers) + "x" + std::to_string(expected_experts) + ")";
        return false;
    }
    const std::size_t total = static_cast<std::size_t>(nl) * static_cast<std::size_t>(ne);
    if (n_ranked > slots || n_ranked > total) {
        std::fclose(f);
        err = "read_strp_profile: header n_ranked exceeds slots/total";
        return false;
    }

    std::vector<uint16_t> raw_pairs(static_cast<std::size_t>(n_ranked) * 2u);
    if (n_ranked > 0 && std::fread(raw_pairs.data(), 2, raw_pairs.size(), f) != raw_pairs.size()) {
        std::fclose(f);
        err = "read_strp_profile: truncated ranked pairs in " + path;
        return false;
    }

    out.n_layers = expected_layers;
    out.n_expert = expected_experts;
    out.slots = static_cast<int32_t>(slots);
    out.version = ver;
    out.zipf_s = zipf_s;
    out.ranked.resize(n_ranked);

    std::vector<uint8_t> seen(total, 0u);
    for (uint32_t i = 0; i < n_ranked; ++i) {
        const int32_t l = static_cast<int32_t>(raw_pairs[static_cast<std::size_t>(i) * 2u]);
        const int32_t e = static_cast<int32_t>(raw_pairs[static_cast<std::size_t>(i) * 2u + 1u]);
        if (l < 0 || l >= expected_layers || e < 0 || e >= expected_experts) {
            std::fclose(f);
            err = "read_strp_profile: pair out of range at index " + std::to_string(i);
            return false;
        }
        const std::size_t idx = static_cast<std::size_t>(l) * static_cast<std::size_t>(expected_experts) +
                                static_cast<std::size_t>(e);
        if (seen[idx]) {
            std::fclose(f);
            err = "read_strp_profile: duplicate (layer, expert) pair at index " + std::to_string(i);
            return false;
        }
        seen[idx] = 1u;
        out.ranked[i] = {l, e};
    }

    if (ver == 2u) {
        out.p_hit.resize(total);
        if (std::fread(out.p_hit.data(), sizeof(float), total, f) != total) {
            std::fclose(f);
            err = "read_strp_profile: truncated v2 probability table in " + path;
            return false;
        }
        // Sanitize & normalize per-layer probabilities.
        for (int32_t l = 0; l < expected_layers; ++l) {
            double sum = 0.0;
            for (int32_t e = 0; e < expected_experts; ++e) {
                float& v = out.p_hit[static_cast<std::size_t>(l) * expected_experts + e];
                if (!std::isfinite(v) || v < 0.0f) v = 0.0f;
                sum += static_cast<double>(v);
            }
            if (sum > 0.0) {
                for (int32_t e = 0; e < expected_experts; ++e) {
                    out.p_hit[static_cast<std::size_t>(l) * expected_experts + e] =
                        static_cast<float>(out.p_hit[static_cast<std::size_t>(l) * expected_experts + e] / sum);
                }
            }
        }
    } else {
        detail::synthesize_zipf_mass(out);
    }

    std::fclose(f);
    return true;
}

/// Write a Strata `STRP` v1 (exact match to core/expert_cache.cpp) or v2 (with explicit probabilities) profile.
inline bool write_strp_profile(const std::string& path, const ZipfExpertProfile& prof,
                               bool write_v2, std::string& err) {
    err.clear();
    if (prof.n_layers <= 0 || prof.n_expert <= 0 || prof.n_layers > 65535 || prof.n_expert > 65535) {
        err = "write_strp_profile: invalid geometry";
        return false;
    }
    const std::size_t total = static_cast<std::size_t>(prof.n_layers) * static_cast<std::size_t>(prof.n_expert);
    if (write_v2 && prof.p_hit.size() != total) {
        err = "write_strp_profile: v2 requires full p_hit table";
        return false;
    }
    std::vector<uint16_t> pairs;
    pairs.reserve(prof.ranked.size() * 2u);
    std::vector<int32_t> rank_tbl(total, -1);
    for (std::size_t i = 0; i < prof.ranked.size(); ++i) {
        const auto [l, e] = prof.ranked[i];
        if (l < 0 || l >= prof.n_layers || e < 0 || e >= prof.n_expert) {
            err = "write_strp_profile: ranked pair out of range";
            return false;
        }
        const std::size_t idx = static_cast<std::size_t>(l) * static_cast<std::size_t>(prof.n_expert) +
                                static_cast<std::size_t>(e);
        if (rank_tbl[idx] >= 0) {
            err = "write_strp_profile: duplicate ranked pair";
            return false;
        }
        rank_tbl[idx] = static_cast<int32_t>(i);
        pairs.push_back(static_cast<uint16_t>(l));
        pairs.push_back(static_cast<uint16_t>(e));
    }

    std::FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) {
        err = "write_strp_profile: cannot open " + path + " for write";
        return false;
    }
    const uint32_t ver = write_v2 ? 2u : 1u;
    const uint32_t n_ranked = static_cast<uint32_t>(prof.ranked.size());
    const uint32_t slots = static_cast<uint32_t>(std::max<std::size_t>(
        static_cast<std::size_t>(std::max(0, prof.slots)), prof.ranked.size()));
    const uint32_t hdr[5] = {ver, static_cast<uint32_t>(prof.n_layers),
                             static_cast<uint32_t>(prof.n_expert), slots, n_ranked};
    bool ok = (std::fwrite("STRP", 1, 4, f) == 4) &&
              (std::fwrite(hdr, 4, 5, f) == 5) &&
              (pairs.empty() || std::fwrite(pairs.data(), 2, pairs.size(), f) == pairs.size());
    if (ok && write_v2) {
        ok = std::fwrite(prof.p_hit.data(), sizeof(float), total, f) == total;
    } else if (ok && !write_v2) {
        ok = std::fwrite(rank_tbl.data(), sizeof(int32_t), total, f) == total;
    }
    std::fclose(f);
    if (!ok) {
        err = "write_strp_profile: write failed on " + path;
        return false;
    }
    return true;
}

/// Build a synthetic Zipf profile (for testing or cold-start fallback when no offline profile exists).
inline ZipfExpertProfile make_synthetic_zipf_profile(int32_t n_layers, int32_t n_expert,
                                                     double zipf_s = 1.05, uint32_t seed = 0x57524154u) {
    ZipfExpertProfile p{};
    p.n_layers = n_layers;
    p.n_expert = n_expert;
    p.slots = n_layers * n_expert;
    p.version = 2u;
    p.zipf_s = zipf_s;
    std::vector<std::vector<int32_t>> perm(static_cast<std::size_t>(n_layers),
                                           std::vector<int32_t>(static_cast<std::size_t>(n_expert)));
    uint64_t st = 0x9E3779B97F4A7C15ull ^ static_cast<uint64_t>(seed);
    auto next_u64 = [&]() {
        st ^= st << 13;
        st ^= st >> 7;
        st ^= st << 17;
        return st;
    };
    for (int32_t l = 0; l < n_layers; ++l) {
        auto& row = perm[static_cast<std::size_t>(l)];
        std::iota(row.begin(), row.end(), 0);
        for (int32_t i = n_expert - 1; i > 0; --i) {
            std::swap(row[static_cast<std::size_t>(i)],
                      row[static_cast<std::size_t>(next_u64() % static_cast<uint64_t>(i + 1))]);
        }
    }
    p.ranked.reserve(static_cast<std::size_t>(n_layers) * static_cast<std::size_t>(n_expert));
    for (int32_t r = 0; r < n_expert; ++r) {
        for (int32_t l = 0; l < n_layers; ++l) {
            p.ranked.emplace_back(l, perm[static_cast<std::size_t>(l)][static_cast<std::size_t>(r)]);
        }
    }
    detail::synthesize_zipf_mass(p);
    return p;
}

}  // namespace strata::hy4_flash
