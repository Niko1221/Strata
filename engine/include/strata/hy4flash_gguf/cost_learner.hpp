#pragma once
// Cleanroom per-context-bucket CostLearner + trimmed mean + thermal state-effect detector +
// persistent cost table file + dynamic CpuMoeMissPool CPU-vs-PCIe share calibrator for Hy4.1-Flash.
//
// Header-only, zero GPU dependencies, zero mutable global state. Heap-boxes wide 64-slot
// arrays so Windows MSVC 1 MiB stacks never overflow.

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

namespace strata::hy4_flash {

namespace cost_detail {

template <typename T>
struct HeapBox {
    std::unique_ptr<T> p;
    HeapBox() : p(std::make_unique<T>()) {}
    HeapBox(const HeapBox& o) : p(o.p ? std::make_unique<T>(*o.p) : std::make_unique<T>()) {}
    HeapBox(HeapBox&&) noexcept = default;
    HeapBox& operator=(const HeapBox& o) {
        if (this != &o) {
            if (!o.p) clear();
            else if (!p) p = std::make_unique<T>(*o.p);
            else *p = *o.p;
        }
        return *this;
    }
    HeapBox& operator=(HeapBox&&) noexcept = default;
    void clear() {
        if (!p) p = std::make_unique<T>();
        else *p = T{};
    }
    T& operator*() { return *p; }
    const T& operator*() const { return *p; }
    auto& operator[](std::size_t i) { return (*p)[i]; }
    const auto& operator[](std::size_t i) const { return (*p)[i]; }
};

inline double trimmed_mean_f(std::vector<float> v, double trim_frac) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    const std::size_t k = static_cast<std::size_t>(static_cast<double>(v.size()) * trim_frac);
    double s = 0.0;
    std::size_t n = 0;
    for (std::size_t i = k; i + k < v.size(); ++i, ++n) s += static_cast<double>(v[i]);
    if (n == 0) {
        for (float x : v) s += static_cast<double>(x);
        n = v.size();
    }
    return n > 0 ? s / static_cast<double>(n) : 0.0;
}

inline double median_f(std::vector<float> v) {
    if (v.empty()) return 0.0;
    const std::size_t mid = v.size() / 2u;
    std::nth_element(v.begin(), v.begin() + static_cast<std::ptrdiff_t>(mid), v.end());
    if (v.size() % 2u == 1u) return static_cast<double>(v[mid]);
    const float hi = v[mid];
    const float lo = *std::max_element(v.begin(), v.begin() + static_cast<std::ptrdiff_t>(mid));
    return 0.5 * (static_cast<double>(lo) + static_cast<double>(hi));
}

inline std::string one_line(std::string s) {
    for (char& c : s) {
        if (c == '\n' || c == '\r') c = ' ';
    }
    return s;
}

inline double clamp01(double v) noexcept { return std::max(0.0, std::min(1.0, v)); }

}  // namespace cost_detail

/// Prior relative round-cost curve for unmeasured window widths T=1..64 (post-A1 deduplicated verify).
inline constexpr std::array<double, 65> kHy4WindowPriorShape = {
    0.00, 1.00, 1.18, 1.36, 1.54, 1.72, 1.90, 2.08, 2.26,
    2.56, 2.86, 3.16, 3.46, 3.76, 4.06, 4.36, 4.66, 4.86,
    5.06, 5.26, 5.46, 5.66, 5.86, 6.06, 6.26, 6.46, 6.66,
    6.86, 7.06, 7.26, 7.46, 7.66, 7.86, 8.06, 8.26, 8.46,
    8.66, 8.86, 9.06, 9.26, 9.46, 9.66, 9.86, 10.06, 10.26,
    10.46, 10.66, 10.86, 11.06, 11.26, 11.46, 11.66, 11.86, 12.06,
    12.26, 12.46, 12.66, 12.86, 13.06, 13.26, 13.46, 13.66, 13.86,
    14.06, 14.26
};

/// Context length bucket helper: 0 (< 6K), 1 (6K..24K), 2 (>= 24K).
inline int context_cost_bucket(int64_t pos) noexcept {
    return (pos < 6000) ? 0 : (pos < 24000 ? 1 : 2);
}

/// Per-context-bucket round-cost learner with symmetric trimmed mean and thermal/boost state split.
class CostLearner {
public:
    static constexpr int kMaxT = 64;
    static constexpr int kCtxBuckets = 3;
    static constexpr int kKeep = 4096;
    static constexpr double kFreshS = 6.0;
    static constexpr double kIdleS = 0.5;
    static constexpr double kStateTol = 0.02;
    static constexpr int kFallbackFactor = 3;
    static constexpr int kFallbackShare = 5;
    static constexpr int kWeakN = 5;
    static constexpr double kWeakMax = 1.5;
    static constexpr double kTrim = 0.1;
    static constexpr double kDriftMax = 0.15;
    static constexpr double kSpikeMax = 0.05;
    static constexpr double kOrderSlack = 0.10;

    static constexpr bool starts_busy_run(bool seen_request, double gap_s, bool learning_stretch) noexcept {
        return !seen_request || learning_stretch || gap_s >= kIdleS;
    }

    void add(int bucket, int t, double ms, double busy_age_s = -1.0) {
        if (!(ms > 0.0) || !std::isfinite(ms)) return;
        bucket = std::clamp(bucket, 0, kCtxBuckets - 1);
        t = std::clamp(t, 1, kMaxT);
        const bool late = (busy_age_s > kFreshS);
        ++(late ? late_ : rounds_);
        auto& v = (late ? late_s_ : s_)[static_cast<std::size_t>(bucket)][static_cast<std::size_t>(t)];
        if (static_cast<int>(v.size()) < kKeep) v.push_back(static_cast<float>(ms));
    }

    void reset() {
        for (int b = 0; b < kCtxBuckets; ++b) {
            for (int t = 0; t <= kMaxT; ++t) {
                s_[static_cast<std::size_t>(b)][static_cast<std::size_t>(t)].clear();
                late_s_[static_cast<std::size_t>(b)][static_cast<std::size_t>(t)].clear();
            }
        }
        rounds_ = 0;
        late_ = 0;
    }

    int64_t rounds() const noexcept { return rounds_; }
    int64_t late_rounds() const noexcept { return late_; }

    int samples(int bucket, int t) const noexcept {
        if (bucket < 0 || bucket >= kCtxBuckets || t < 1 || t > kMaxT) return 0;
        return static_cast<int>(s_[static_cast<std::size_t>(bucket)][static_cast<std::size_t>(t)].size());
    }

    bool state_effect(int bucket, int min_n) const {
        if (bucket < 0 || bucket >= kCtxBuckets) return false;
        const int need = std::max(1, min_n);
        for (int t = 1; t <= kMaxT; ++t) {
            const auto& f = s_[static_cast<std::size_t>(bucket)][static_cast<std::size_t>(t)];
            const auto& l = late_s_[static_cast<std::size_t>(bucket)][static_cast<std::size_t>(t)];
            if (static_cast<int>(f.size()) < need || static_cast<int>(l.size()) < need) continue;
            const double tf = cost_detail::trimmed_mean_f(f, kTrim);
            const double tl = cost_detail::trimmed_mean_f(l, kTrim);
            if (tf > 0.0 && std::fabs(tl - tf) / tf > kStateTol) return true;
        }
        return false;
    }

    bool state_known(int bucket, int min_n) const noexcept {
        if (bucket < 0 || bucket >= kCtxBuckets) return false;
        const int need = std::max(1, min_n);
        for (int t = 1; t <= kMaxT; ++t) {
            if (static_cast<int>(s_[static_cast<std::size_t>(bucket)][static_cast<std::size_t>(t)].size()) >= need &&
                static_cast<int>(late_s_[static_cast<std::size_t>(bucket)][static_cast<std::size_t>(t)].size()) >= need) {
                return true;
            }
        }
        return false;
    }

    int usable(int bucket, int t, int min_n) const {
        if (bucket < 0 || bucket >= kCtxBuckets || t < 1 || t > kMaxT) return 0;
        int n = static_cast<int>(s_[static_cast<std::size_t>(bucket)][static_cast<std::size_t>(t)].size());
        if (!state_effect(bucket, min_n)) {
            n += static_cast<int>(late_s_[static_cast<std::size_t>(bucket)][static_cast<std::size_t>(t)].size());
        }
        return n;
    }

    std::vector<double> table(int bucket, int min_n, int upto = 0) const {
        std::vector<double> out;
        if (bucket < 0 || bucket >= kCtxBuckets) return out;
        const auto b = sets(bucket, !state_effect(bucket, min_n));
        int top = 0;
        std::array<double, kMaxT + 1> got{};
        std::vector<int> seen;
        for (int t = 1; t <= kMaxT; ++t) {
            if (!b[static_cast<std::size_t>(t)].empty()) top = t;
            if (static_cast<int>(b[static_cast<std::size_t>(t)].size()) >= std::max(1, min_n)) {
                got[static_cast<std::size_t>(t)] = cost_detail::trimmed_mean_f(b[static_cast<std::size_t>(t)], kTrim);
                seen.push_back(t);
            }
        }
        if (top == 0 || seen.empty()) return out;
        top = std::max(top, std::min(upto, kMaxT));
        const auto fill = [&](int t) -> double {
            int lo = 0, hi = 0;
            for (int u : seen) {
                if (u < t) lo = u;
                if (u > t && hi == 0) hi = u;
            }
            if (lo > 0 && hi > 0) {
                return got[static_cast<std::size_t>(lo)] +
                       (got[static_cast<std::size_t>(hi)] - got[static_cast<std::size_t>(lo)]) *
                           static_cast<double>(t - lo) / static_cast<double>(hi - lo);
            }
            if (hi > 0) {
                return got[static_cast<std::size_t>(hi)] * kHy4WindowPriorShape[static_cast<std::size_t>(t)] /
                       kHy4WindowPriorShape[static_cast<std::size_t>(hi)];
            }
            if (seen.size() < 2) {
                return got[static_cast<std::size_t>(lo)] * kHy4WindowPriorShape[static_cast<std::size_t>(t)] /
                       kHy4WindowPriorShape[static_cast<std::size_t>(lo)];
            }
            const int u2 = seen.back(), u1 = seen[seen.size() - 2], u0 = seen.front();
            const double slope = std::max({
                0.0,
                (got[static_cast<std::size_t>(u2)] - got[static_cast<std::size_t>(u1)]) / static_cast<double>(u2 - u1),
                (got[static_cast<std::size_t>(u2)] - got[static_cast<std::size_t>(u0)]) / static_cast<double>(u2 - u0),
            });
            return got[static_cast<std::size_t>(u2)] + slope * static_cast<double>(t - u2);
        };
        for (int t = 1; t <= top; ++t) {
            if (got[static_cast<std::size_t>(t)] > 0.0) {
                out.push_back(got[static_cast<std::size_t>(t)]);
                continue;
            }
            double v = fill(t);
            const int n = static_cast<int>(b[static_cast<std::size_t>(t)].size());
            if (n >= kWeakN) {
                const double med = cost_detail::median_f(b[static_cast<std::size_t>(t)]);
                if (med >= v && med <= kWeakMax * v) {
                    v = med;
                    got[static_cast<std::size_t>(t)] = med;
                    seen.insert(std::upper_bound(seen.begin(), seen.end(), t), t);
                }
            }
            out.push_back(v);
        }
        for (std::size_t i = 1; i < out.size(); ++i) out[i] = std::max(out[i], out[i - 1]);
        return out;
    }

    struct Verdict {
        bool ready = false;
        bool disturbed = false;
        std::string why;
    };

    Verdict check(int64_t min_rounds, int min_n) const {
        Verdict v{};
        char buf[160];
        bool any = false, every_bucket_ok = true, effect = false;
        for (int k = 0; k < kCtxBuckets; ++k) {
            bool has = false, measured = false;
            double prev_ms = 0.0;
            int prev_t = 0;
            const bool eff = state_effect(k, min_n);
            effect = effect || eff;
            const auto use = sets(k, !eff);
            for (int t = 1; t <= kMaxT; ++t) {
                const auto& s = use[static_cast<std::size_t>(t)];
                has = has || !s.empty();
                if (static_cast<int>(s.size()) < std::max(1, min_n)) continue;
                measured = true;
                const double tm = cost_detail::trimmed_mean_f(s, kTrim);
                if (prev_t > 0 && tm < prev_ms * (1.0 - kOrderSlack) && v.why.empty()) {
                    std::snprintf(buf, sizeof(buf), "bucket %d: T%d %.2f ms below T%d %.2f ms",
                                  k, t, tm, prev_t, prev_ms);
                    v.disturbed = true;
                    v.why = buf;
                }
                prev_ms = tm;
                prev_t = t;
                if (static_cast<int>(s.size()) < 2 * std::max(1, min_n)) continue;
                const std::size_t h = s.size() / 2u;
                const double a = cost_detail::trimmed_mean_f(
                    std::vector<float>(s.begin(), s.begin() + static_cast<std::ptrdiff_t>(h)), kTrim);
                const double c = cost_detail::trimmed_mean_f(
                    std::vector<float>(s.begin() + static_cast<std::ptrdiff_t>(h), s.end()), kTrim);
                if (a > 0.0 && std::fabs(c - a) / a > kDriftMax && v.why.empty()) {
                    std::snprintf(buf, sizeof(buf), "bucket %d: T%d drift %.2f -> %.2f ms", k, t, a, c);
                    v.disturbed = true;
                    v.why = buf;
                }
                const double med = cost_detail::median_f(s);
                std::size_t spikes = 0;
                for (float x : s) if (static_cast<double>(x) > 2.0 * med) ++spikes;
                if (static_cast<double>(spikes) > kSpikeMax * static_cast<double>(s.size()) && v.why.empty()) {
                    std::snprintf(buf, sizeof(buf), "bucket %d: T%d %zu/%zu spikes > 2x median %.2f ms",
                                  k, t, spikes, s.size(), med);
                    v.disturbed = true;
                    v.why = buf;
                }
            }
            any = any || measured;
            if (has && !measured) every_bucket_ok = false;
        }
        const bool enough = effect
            ? (rounds_ >= min_rounds || (rounds_ + late_ >= kFallbackFactor * min_rounds &&
                                         rounds_ * kFallbackShare >= min_rounds))
            : (rounds_ + late_ >= min_rounds);
        v.ready = enough && any && every_bucket_ok;
        return v;
    }

private:
    std::array<std::vector<float>, kMaxT + 1> sets(int bucket, bool pooled) const {
        std::array<std::vector<float>, kMaxT + 1> out;
        for (int t = 1; t <= kMaxT; ++t) {
            out[static_cast<std::size_t>(t)] = s_[static_cast<std::size_t>(bucket)][static_cast<std::size_t>(t)];
            if (pooled) {
                const auto& l = late_s_[static_cast<std::size_t>(bucket)][static_cast<std::size_t>(t)];
                out[static_cast<std::size_t>(t)].insert(out[static_cast<std::size_t>(t)].end(), l.begin(), l.end());
            }
        }
        return out;
    }

    cost_detail::HeapBox<std::array<std::array<std::vector<float>, kMaxT + 1>, kCtxBuckets>> s_{};
    cost_detail::HeapBox<std::array<std::array<std::vector<float>, kMaxT + 1>, kCtxBuckets>> late_s_{};
    int64_t rounds_ = 0;
    int64_t late_ = 0;
};

/// Persistent per-machine cost table file (`--draft-costs`), storing context-bucketed window times
/// plus calibrated `pcie_frac` and `cpu_share`.
struct CostTableFile {
    static constexpr const char* kHeader = "strata-hy4-draft-costs 1";
    std::string key;
    std::array<std::vector<double>, CostLearner::kCtxBuckets> tables{};
    double cpu_share = -1.0;
    double pcie_frac = -1.0;
    bool state_effect = false;
};

inline bool write_cost_table_file(const std::string& path, const CostTableFile& c, std::string& why) {
    namespace fs = std::filesystem;
    std::error_code ec;
    const fs::path p(path);
    if (p.has_parent_path()) fs::create_directories(p.parent_path(), ec);
    if (ec) { why = "could not create parent directory: " + ec.message(); return false; }
    fs::path tmp = p;
    tmp += ".tmp";
    {
        std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
        if (!f) { why = "could not open temp cost file"; return false; }
        f << CostTableFile::kHeader << "\nkey " << cost_detail::one_line(c.key) << "\n";
        char b[64];
        for (int k = 0; k < CostLearner::kCtxBuckets; ++k) {
            const auto& tab = c.tables[static_cast<std::size_t>(k)];
            if (tab.empty()) continue;
            f << "bucket " << k << " ";
            for (std::size_t i = 0; i < tab.size(); ++i) {
                std::snprintf(b, sizeof(b), "%s%.3f", i ? "," : "", tab[i]);
                f << b;
            }
            f << "\n";
        }
        if (c.state_effect) f << "state 1\n";
        if (c.cpu_share >= 0.0) {
            std::snprintf(b, sizeof(b), "share %.3f\n", cost_detail::clamp01(c.cpu_share));
            f << b;
        }
        if (c.pcie_frac >= 0.0) {
            std::snprintf(b, sizeof(b), "pcie %.3f\n", cost_detail::clamp01(c.pcie_frac));
            f << b;
        }
        f << "end\n";
        f.flush();
        if (!f) { why = "write failed"; fs::remove(tmp, ec); return false; }
    }
    fs::rename(tmp, p, ec);
    if (ec) { why = "rename failed: " + ec.message(); fs::remove(tmp, ec); return false; }
    return true;
}

inline bool read_cost_table_file(const std::string& path, const std::string& expected_key,
                                 CostTableFile& out, std::string& why) {
    out = CostTableFile{};
    std::ifstream f(path, std::ios::binary);
    if (!f) { why = "cost file not found"; return false; }
    std::string line;
    auto strip_cr = [](std::string& s) { if (!s.empty() && s.back() == '\r') s.pop_back(); };
    if (!std::getline(f, line)) { why = "empty cost file"; return false; }
    strip_cr(line);
    if (line != CostTableFile::kHeader) { why = "unexpected cost file header"; return false; }
    if (!std::getline(f, line)) { why = "missing key line"; return false; }
    strip_cr(line);
    if (line.rfind("key ", 0) != 0 || line.substr(4) != cost_detail::one_line(expected_key)) {
        why = "cost file key mismatch";
        return false;
    }
    bool ended = false, any = false;
    while (std::getline(f, line)) {
        strip_cr(line);
        if (line == "end") { ended = true; break; }
        if (line == "state 1") { out.state_effect = true; continue; }
        if (line == "state 0") { out.state_effect = false; continue; }
        if (line.rfind("share ", 0) == 0) {
            char* e = nullptr;
            const double v = std::strtod(line.c_str() + 6, &e);
            if (e == line.c_str() + 6 || *e != '\0' || !(v >= 0.0 && v <= 1.0)) { why = "bad share"; return false; }
            out.cpu_share = v;
            continue;
        }
        if (line.rfind("pcie ", 0) == 0) {
            char* e = nullptr;
            const double v = std::strtod(line.c_str() + 5, &e);
            if (e == line.c_str() + 5 || *e != '\0' || !(v >= 0.0 && v <= 1.0)) { why = "bad pcie"; return false; }
            out.pcie_frac = v;
            continue;
        }
        if (line.rfind("bucket ", 0) != 0) {
            why = "malformed bucket line";
            return false;
        }
        char* b_end = nullptr;
        const long bl = std::strtol(line.c_str() + 7, &b_end, 10);
        if (b_end == line.c_str() + 7 || *b_end != ' ' || bl < 0 || bl >= CostLearner::kCtxBuckets) {
            why = "malformed bucket line";
            return false;
        }
        const int b = static_cast<int>(bl);
        std::vector<double> vals;
        const char* q = b_end + 1;
        while (*q == ' ') ++q;
        while (*q != '\0') {
            char* e = nullptr;
            const double x = std::strtod(q, &e);
            if (e == q || !(x > 0.0 && x < 1e5)) { why = "malformed bucket value"; return false; }
            vals.push_back(x);
            q = e;
            if (*q == ',') ++q;
            else if (*q != '\0') { why = "unexpected separator"; return false; }
        }
        if (vals.empty() || static_cast<int>(vals.size()) > CostLearner::kMaxT) {
            why = "invalid table length";
            return false;
        }
        out.tables[static_cast<std::size_t>(b)] = std::move(vals);
        any = true;
    }
    if (!ended || !any) { why = "truncated cost file"; return false; }
    out.key = expected_key;
    return true;
}

// =================================================================================================
// Dynamic CpuMoeMissPool Policy & Online CPU-vs-PCIe Share Calibrator
// =================================================================================================

inline constexpr double kPcieCeilingShipped = 0.60;
inline constexpr double kPcieCeilingFollow = 0.95;

/// Pool bandwidth contention factor k(R): 1.85 at R >= 30 GB/s, falling linearly to 0.8 at R <= 12 GB/s.
inline double pcie_pool_k(double cpu_gbs, bool k_rule) noexcept {
    if (!k_rule || cpu_gbs >= 30.0) return 1.85;
    if (cpu_gbs <= 12.0) return 0.80;
    return 0.80 + (cpu_gbs - 12.0) / 18.0 * (1.85 - 0.80);
}

/// Optimal PCIe share for link bandwidth `link_gbs` against CPU pool `cpu_gbs`, rounded to 0.05.
inline double pcie_share_for(double link_gbs, double cpu_gbs, double ceiling, bool k_rule) noexcept {
    const double den = link_gbs + pcie_pool_k(cpu_gbs, k_rule) * cpu_gbs;
    if (!(den > 0.0)) return 0.10;
    const double raw = link_gbs / den;
    return std::min(ceiling, std::max(0.10, std::round(raw * 20.0) / 20.0));
}

enum class CpuExpertsMode : int { Auto = 0, Off = 1, Fixed = 2 };

struct CpuExpertsConfig {
    CpuExpertsMode mode = CpuExpertsMode::Auto;
    int forced_threads = 0;
};

inline CpuExpertsConfig parse_cpu_experts_env(const char* env) noexcept {
    CpuExpertsConfig cfg{};
    if (env == nullptr) return cfg;
    while (*env && std::isspace(static_cast<unsigned char>(*env))) ++env;
    auto eq_icase = [](const char* a, const char* b) noexcept -> bool {
        while (*a && *b) {
            if (std::tolower(static_cast<unsigned char>(*a)) != std::tolower(static_cast<unsigned char>(*b)))
                return false;
            ++a; ++b;
        }
        return *a == '\0' && *b == '\0';
    };
    if (*env == '\0' || eq_icase(env, "auto") || eq_icase(env, "default")) {
        cfg.mode = CpuExpertsMode::Auto;
        return cfg;
    }
    if (eq_icase(env, "0") || eq_icase(env, "off") || eq_icase(env, "false") || eq_icase(env, "no")) {
        cfg.mode = CpuExpertsMode::Off;
        return cfg;
    }
    char* end = nullptr;
    const long val = std::strtol(env, &end, 10);
    if (end != env) {
        while (*end && std::isspace(static_cast<unsigned char>(*end))) ++end;
        if (*end == '\0') {
            if (val <= 0) cfg.mode = CpuExpertsMode::Off;
            else {
                cfg.mode = CpuExpertsMode::Fixed;
                cfg.forced_threads = static_cast<int>(std::min<long>(256, val));
            }
        }
    }
    return cfg;
}

/// Dynamic worker scaling (uncaps high-core EPYC/Xeon/Ultra hosts cleanly up to per-CCX sweet spot).
inline int dynamic_cpu_miss_workers(int physical_cores, int max_auto_workers = 32) noexcept {
    if (physical_cores <= 2) return 1;
    // Reserve 1 core for GPU mailbox/driver service thread; cap only at max_auto_workers.
    const int avail = std::max(1, physical_cores - 1);
    return (max_auto_workers > 0) ? std::min(avail, max_auto_workers) : avail;
}

struct CpuMoePolicyThresholds {
    double cpu_on_pool_frac = 0.99;
    double cpu_off_link_gbs = 10.0;
    double fast_link_ratio = 0.80;
    double share_ceiling = 0.95;
    double share_floor = 0.10;
    int batch_dma_max_rows = 4;
};

struct CpuMoeActivationInput {
    CpuExpertsConfig cfg{};
    double pool_frac = 1.0;
    double link_gbs = 0.0;
    int cpu_workers = 0;
    int batch_slots = 0;
    int staging_cap = 16;
    bool discrete_gpu = true;
    bool pcie_explicit = false;
    double explicit_pcie_frac = -1.0;
    bool deterministic = false;
    bool pcie_capable = true;
    bool user_device_hits = false;
    bool auto_device_hits = false;
    bool k_rule_on = true;
    double fallback_pcie_frac = 0.55;
    CpuMoePolicyThresholds thr{};
};

struct CpuMoeActivationPlan {
    bool dormant = true;
    bool cpu_miss_enabled = false;
    bool self_calibrate = false;
    bool override_auto_devhits = false;
    double initial_pcie_frac = 0.0;
    int worker_override = 0;
    const char* reason = "resident";
};

inline CpuMoeActivationPlan plan_cpu_moe_activation(const CpuMoeActivationInput& in) noexcept {
    CpuMoeActivationPlan p{};
    const double pool_frac = cost_detail::clamp01(in.pool_frac);
    if (in.cfg.mode == CpuExpertsMode::Fixed && in.cfg.forced_threads > 0) {
        p.worker_override = in.cfg.forced_threads;
    }
    // 1. 100% resident (e.g. PRO 6000 96 GB / GB10 125 GB UMA): zero-overhead dormant path.
    if (pool_frac >= in.thr.cpu_on_pool_frac) {
        p.dormant = true;
        p.cpu_miss_enabled = false;
        p.self_calibrate = false;
        p.initial_pcie_frac = in.pcie_explicit ? cost_detail::clamp01(in.explicit_pcie_frac) : 0.0;
        p.reason = "all-resident (dormant, 0 overhead)";
        return p;
    }
    p.dormant = false;
    if (in.deterministic) {
        p.cpu_miss_enabled = !in.pcie_capable;
        p.initial_pcie_frac = in.pcie_explicit ? cost_detail::clamp01(in.explicit_pcie_frac)
                                               : (in.pcie_capable ? 1.0 : 0.0);
        p.reason = "deterministic mode";
        return p;
    }
    if (in.cfg.mode == CpuExpertsMode::Off) {
        p.cpu_miss_enabled = !in.pcie_capable;
        p.override_auto_devhits = in.auto_device_hits && !in.user_device_hits && in.pcie_capable;
        p.initial_pcie_frac = in.pcie_explicit ? cost_detail::clamp01(in.explicit_pcie_frac)
                                               : (in.pcie_capable ? 1.0 : 0.0);
        p.reason = in.pcie_capable ? "cpu_experts=off (GPU PCIe DMA)" : "cpu_experts=off (unpinned fallback)";
        return p;
    }
    if (in.pcie_explicit) {
        p.initial_pcie_frac = cost_detail::clamp01(in.explicit_pcie_frac);
        p.cpu_miss_enabled = (p.initial_pcie_frac < 0.999) || !in.pcie_capable;
        p.reason = "explicit --pcie-frac";
        return p;
    }
    if (in.user_device_hits && in.batch_slots <= 0) {
        p.cpu_miss_enabled = true;
        p.initial_pcie_frac = 0.0;
        p.reason = "explicit device_hits (GPU hits + CPU misses)";
        return p;
    }
    if (!in.pcie_capable) {
        p.cpu_miss_enabled = true;
        p.initial_pcie_frac = 0.0;
        p.reason = "concurrent CPU-miss (host experts unpinned / non-PCIe)";
        return p;
    }
    p.cpu_miss_enabled = true;
    p.self_calibrate = (in.link_gbs > 0.0);
    p.override_auto_devhits = in.auto_device_hits && !in.user_device_hits;
    const int eff_workers = (p.worker_override > 0) ? p.worker_override : std::max(1, in.cpu_workers);
    if (in.link_gbs > 0.0) {
        const double ceiling = in.discrete_gpu ? in.thr.share_ceiling : kPcieCeilingShipped;
        const double r_est = std::min(80.0, std::max(4.0, 4.5 * static_cast<double>(eff_workers)));
        p.initial_pcie_frac = std::min(ceiling, std::max(in.thr.share_floor,
                                                         pcie_share_for(in.link_gbs, r_est, ceiling, in.k_rule_on)));
    } else {
        p.initial_pcie_frac = cost_detail::clamp01(in.fallback_pcie_frac);
    }
    p.reason = "universal concurrent CPU-miss + online self-calibration";
    return p;
}

/// Online CPU-vs-PCIe miss split calibrator with stall escape and periodic DMA re-probe.
class CpuMoeMissPoolCalibrator {
public:
    void configure(const CpuMoeActivationPlan& plan, double link_gbs, double avg_blob_bytes,
                   int batch_slots, int staging_cap, bool discrete_gpu, bool k_rule_on,
                   bool force_cpu_on = false, const CpuMoePolicyThresholds& thr = {}) noexcept {
        dormant_ = plan.dormant;
        cpu_miss_enabled_ = plan.cpu_miss_enabled;
        calib_on_ = !plan.dormant && plan.self_calibrate && link_gbs > 0.0 && avg_blob_bytes > 0.0;
        discrete_ = discrete_gpu;
        k_rule_on_ = k_rule_on;
        force_cpu_on_ = force_cpu_on;
        batch_slots_ = batch_slots;
        staging_cap_ = std::max(1, staging_cap);
        link_gbs_ = link_gbs;
        blob_bytes_ = avg_blob_bytes;
        cur_pcie_frac_ = cost_detail::clamp01(plan.initial_pcie_frac);
        thr_ = thr;
        mark_ms_ = 0.0; mark_jobs_ = 0;
        acc_ms_ = 0.0; acc_jobs_ = 0; acc_rows_ = 0; acc_win_ = 0;
        updates_ = 0;
        slow_dma_streak_ = 0;
        dma_reprobe_wait_ = false;
        dma_reprobe_trial_ = false;
        reprobe_countdown_ = 0;
        reprobe_interval_ = 256;
        prev_hybrid_frac_ = cost_detail::clamp01(plan.initial_pcie_frac < 0.99 ? plan.initial_pcie_frac : 0.55);
    }

    bool dormant() const noexcept { return dormant_; }
    bool cpu_miss_enabled() const noexcept { return cpu_miss_enabled_; }
    bool calibrating() const noexcept { return calib_on_; }
    bool in_dma_reprobe_wait() const noexcept { return dma_reprobe_wait_; }
    double current_pcie_frac() const noexcept { return cur_pcie_frac_; }
    int current_pcie_num() const noexcept {
        return std::max(0, std::min(256, static_cast<int>(cur_pcie_frac_ * 256.0 + 0.5)));
    }
    int updates() const noexcept { return updates_; }

    void mark(double ms_run, int64_t jobs) noexcept {
        mark_ms_ = ms_run;
        mark_jobs_ = jobs;
    }

    void force_share(double pcie_frac) noexcept {
        calib_on_ = false;
        cur_pcie_frac_ = cost_detail::clamp01(pcie_frac);
    }

    /// Call after each decode or verify window. Returns updated pcie_frac in [0, 1] or -1.0 if unchanged.
    double on_window(double ms_run, int64_t jobs, double cur_frac,
                     double* out_tc_us = nullptr, double* out_cpu_gbs = nullptr,
                     bool* out_dma_won = nullptr, int active_batch_rows = 1) noexcept {
        if (out_dma_won != nullptr) *out_dma_won = false;
        if (!calib_on_) return -1.0;

        if (dma_reprobe_wait_) {
            mark(ms_run, jobs);
            if (--reprobe_countdown_ > 0) return -1.0;
            dma_reprobe_wait_ = false;
            dma_reprobe_trial_ = true;
            acc_ms_ = 0.0; acc_jobs_ = 0; acc_rows_ = 0; acc_win_ = 0;
            cur_pcie_frac_ = prev_hybrid_frac_;
            return std::fabs(cur_pcie_frac_ - cur_frac) < 0.025 ? -1.0 : cur_pcie_frac_;
        }

        const double d_ms = ms_run - mark_ms_;
        const int64_t d_jobs = jobs - mark_jobs_;
        mark(ms_run, jobs);
        if (d_ms >= 0.0) acc_ms_ += d_ms;
        if (d_jobs > 0) acc_jobs_ += d_jobs;
        acc_rows_ += std::max(1, active_batch_rows);
        ++acc_win_;

        const int first_win = (batch_slots_ >= 2 || active_batch_rows >= 4) ? 8 : 12;
        const int later_win = (batch_slots_ >= 2 || active_batch_rows >= 4) ? 32 : 48;
        const int need_win = dma_reprobe_trial_ ? 12 : ((updates_ == 0 || slow_dma_streak_ == 1) ? first_win : later_win);
        const bool cpu_stalling = (!dma_reprobe_trial_ && updates_ == 0 && acc_win_ >= 3 &&
                                   acc_jobs_ >= 32 && acc_ms_ >= 1500.0);
        if (!cpu_stalling) {
            if (acc_win_ < need_win) return -1.0;
            if (acc_jobs_ < (dma_reprobe_trial_ ? 64 : 240)) {
                if (dma_reprobe_trial_ && acc_win_ >= 64) {
                    dma_reprobe_trial_ = false;
                    dma_reprobe_wait_ = true;
                    reprobe_countdown_ = reprobe_interval_;
                    cur_pcie_frac_ = 1.0;
                    return std::fabs(1.0 - cur_frac) < 0.025 ? -1.0 : 1.0;
                }
                if (acc_win_ >= 2000) calib_on_ = false;
                return -1.0;
            }
        }

        const double tc_us = acc_ms_ * 1000.0 / static_cast<double>(acc_jobs_);
        const double avg_rows = static_cast<double>(acc_rows_) / static_cast<double>(std::max(1, acc_win_));
        acc_ms_ = 0.0; acc_jobs_ = 0; acc_rows_ = 0; acc_win_ = 0;
        const bool was_trial = dma_reprobe_trial_;
        dma_reprobe_trial_ = false;
        if (!was_trial) ++updates_;
        if (!(tc_us > 1.0) || !(blob_bytes_ > 0.0) || !(link_gbs_ > 0.0)) return -1.0;

        const double cpu_gbs = blob_bytes_ / (tc_us * 1e-6) / 1e9;
        const double ceiling = discrete_ ? thr_.share_ceiling : kPcieCeilingShipped;
        const bool link_beats_cpu = (link_gbs_ >= 20.0)
            ? (link_gbs_ >= thr_.fast_link_ratio * cpu_gbs && (cpu_gbs < 18.0 || link_gbs_ >= 1.35 * cpu_gbs))
            : (link_gbs_ >= 1.50 * cpu_gbs);
        const bool fast_dma_wins = discrete_ && !force_cpu_on_ &&
                                   link_gbs_ >= thr_.cpu_off_link_gbs &&
                                   avg_rows <= static_cast<double>(thr_.batch_dma_max_rows) &&
                                   link_beats_cpu;

        double next_frac = 0.0;
        if (fast_dma_wins) {
            ++slow_dma_streak_;
            if (was_trial || cpu_stalling || slow_dma_streak_ >= 2) {
                next_frac = 1.0;
                dma_reprobe_wait_ = true;
                reprobe_countdown_ = reprobe_interval_;
                if (was_trial) reprobe_interval_ = std::min(reprobe_interval_ * 2, 1024);
                if (out_dma_won != nullptr) *out_dma_won = true;
            } else {
                next_frac = std::min(ceiling, std::max(thr_.share_floor,
                                                       pcie_share_for(link_gbs_, cpu_gbs, ceiling, k_rule_on_)));
                prev_hybrid_frac_ = next_frac;
            }
        } else {
            slow_dma_streak_ = 0;
            reprobe_interval_ = 256;
            next_frac = std::min(ceiling, std::max(thr_.share_floor,
                                                   pcie_share_for(link_gbs_, cpu_gbs, ceiling, k_rule_on_)));
            prev_hybrid_frac_ = next_frac;
            if (!was_trial && updates_ >= 3) calib_on_ = false;
        }
        if (out_tc_us != nullptr) *out_tc_us = tc_us;
        if (out_cpu_gbs != nullptr) *out_cpu_gbs = cpu_gbs;
        cur_pcie_frac_ = next_frac;
        return std::fabs(next_frac - cur_frac) < 0.025 ? -1.0 : next_frac;
    }

private:
    bool dormant_ = true;
    bool cpu_miss_enabled_ = false;
    bool calib_on_ = false;
    bool discrete_ = true;
    bool k_rule_on_ = true;
    bool force_cpu_on_ = false;
    int batch_slots_ = 0;
    int staging_cap_ = 16;
    double link_gbs_ = 0.0;
    double blob_bytes_ = 0.0;
    double cur_pcie_frac_ = 0.0;
    CpuMoePolicyThresholds thr_{};
    double mark_ms_ = 0.0;
    int64_t mark_jobs_ = 0;
    double acc_ms_ = 0.0;
    int64_t acc_jobs_ = 0;
    int64_t acc_rows_ = 0;
    int acc_win_ = 0;
    int updates_ = 0;
    int slow_dma_streak_ = 0;
    bool dma_reprobe_wait_ = false;
    bool dma_reprobe_trial_ = false;
    int reprobe_countdown_ = 0;
    int reprobe_interval_ = 256;
    double prev_hybrid_frac_ = 0.55;
};

}  // namespace strata::hy4_flash
