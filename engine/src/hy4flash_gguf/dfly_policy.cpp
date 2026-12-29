// src/hy4flash_gguf/dfly_policy.cpp - the confidence-gated Dfly window. See include/strata/hy4flash_gguf/dfly_policy.hpp.
#include "strata/hy4flash_gguf/dfly_policy.hpp"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <sstream>

namespace strata::hy4_flash {

namespace {

bool parse_number(const std::string& s, double& out) {
    if (s.empty()) return false;
    char* end = nullptr;
    errno = 0;
    const double v = std::strtod(s.c_str(), &end);
    if (end != s.c_str() + s.size() || errno != 0 || !(v == v)) return false;
    out = v;
    return true;
}

}  // namespace

const char* dfly_window_name(DflyWindow w) {
    switch (w) {
    case DflyWindow::fixed: return "fixed";
    case DflyWindow::confidence: return "confidence";
    }
    return "?";
}

bool dfly_window_parse(const std::string& s, DflyWindow& out) {
    for (DflyWindow w : {DflyWindow::fixed, DflyWindow::confidence})
        if (s == dfly_window_name(w)) { out = w; return true; }
    return false;
}

void DflyWindowCosts::observe(const DflyCostConfig& c, int kv, double ms) {
    if (kv < 0 || kv > kDflyPolicySlots || !(ms > 0.0)) return;
    const double ratio = c.cost_ratio[(std::size_t) kv];
    const double norm_ms = ms / ratio;
    if (n_scale == 0) {
        scale = norm_ms;   // the first sample sets the units; every estimate scales with it alike
    } else if (norm_ms < 0.5 * scale && (n_scale <= 4 || norm_ms < 0.25 * scale)) {
        // Cold-I/O / graph-capture recovery: a dramatically faster warm sample proves an earlier
        // sample (e.g. cold SSD/9p Engram read) poisoned the baseline; snap scale down and clear
        // single-sample cold-poisoned width EMAs so no width stays permanently latched out.
        scale = (n_scale <= 4) ? norm_ms : (0.5 * scale + 0.5 * norm_ms);
        for (int j = 0; j <= kDflyPolicySlots; ++j) {
            if (n[(std::size_t) j] > 0 && n[(std::size_t) j] <= 2 &&
                ema[(std::size_t) j] > 2.0 * c.cost_ratio[(std::size_t) j] * scale) {
                ema[(std::size_t) j] = 0.0;
                n[(std::size_t) j] = 0;
            }
        }
    } else {
        const double s = std::clamp(norm_ms, c.cost_clamp_lo * scale, c.cost_clamp_hi * scale);
        scale += (s > scale ? c.cost_alpha_up : c.cost_alpha) * (s - scale);
    }
    ++n_scale;
    double& e = ema[(std::size_t) kv];
    if (n[(std::size_t) kv] == 0) {
        e = ratio * scale;   // start from the prior, then follow the samples
    } else if (ms < 0.5 * e && (n[(std::size_t) kv] <= 2 || ms < 0.25 * e)) {
        // Fast downward recovery from a cold-I/O outlier on this width.
        e = (n[(std::size_t) kv] <= 2) ? ms : (0.5 * e + 0.5 * ms);
        ++n[(std::size_t) kv];
        return;
    }
    const double v = std::clamp(ms, c.cost_clamp_lo * e, c.cost_clamp_hi * e);
    e += (v > e ? c.cost_alpha_up : c.cost_alpha) * (v - e);
    ++n[(std::size_t) kv];
}

double DflyWindowCosts::estimate(const DflyCostConfig& c, int kv) const {
    const double ratio = c.cost_ratio[(std::size_t) kv];
    const double prior = n_scale > 0 ? ratio * scale : ratio;
    if (n[(std::size_t) kv] > 0) {
        // Guard against a cold-I/O stall recorded once on an infrequently probed width: once global
        // scale has settled much lower, cap stale low-count EMAs so choose() can re-probe the width.
        if (n_scale >= 4 && n[(std::size_t) kv] <= 2 && ema[(std::size_t) kv] > 2.0 * prior) {
            return prior;
        }
        return ema[(std::size_t) kv];
    }
    return prior;
}

bool dfly_gate_config_parse(const std::string& spec, DflyGateConfig& c, std::string& err) {
    DflyGateConfig t = c;
    std::stringstream ss(spec);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (item.empty()) continue;
        const std::size_t eq = item.find('=');
        if (eq == std::string::npos) { err = "'" + item + "' is not key=value"; return false; }
        const std::string key = item.substr(0, eq), val = item.substr(eq + 1);
        if (key == "a" || key == "b") {
            std::array<double, kDflyPolicySlots>& dst = key == "a" ? t.a : t.b;
            std::stringstream vs(val);
            std::string one;
            int i = 0;
            while (std::getline(vs, one, '/')) {
                double v = 0.0;
                if (i >= kDflyPolicySlots || !parse_number(one, v) || std::fabs(v) > 100.0) {
                    err = "'" + item + "': up to " + std::to_string(kDflyPolicySlots) + " numbers, '/' between";
                    return false;
                }
                dst[(std::size_t) i++] = v;
            }
            if (i == 0) { err = "'" + item + "': no value"; return false; }
            for (; i < kDflyPolicySlots; ++i) dst[(std::size_t) i] = dst[(std::size_t) i - 1];   // last one repeats
            continue;
        }
        double v = 0.0;
        if (!parse_number(val, v)) { err = "'" + item + "': not a number"; return false; }
        if (key == "eta") {
            if (v < 0.0 || v > 1.0) { err = "eta must be in [0, 1]"; return false; }
            t.eta = v;
        } else if (key == "bias_limit") {
            if (v < 0.0 || v > 20.0) { err = "bias_limit must be in [0, 20]"; return false; }
            t.bias_limit = v;
        } else if (key == "rate_decay") {
            if (v <= 0.0 || v > 1.0) { err = "rate_decay must be in (0, 1]"; return false; }
            t.rate_decay = v;
        } else if (key == "alpha" || key == "alpha_up") {
            if (v <= 0.0 || v > 1.0) { err = key + " must be in (0, 1]"; return false; }
            (key == "alpha" ? t.costs.cost_alpha : t.costs.cost_alpha_up) = v;
        } else {
            err = "unknown key '" + key + "' (a, b, eta, bias_limit, rate_decay, alpha, alpha_up)";
            return false;
        }
    }
    c = t;
    return true;
}

DflyConfidenceGate::DflyConfidenceGate(const DflyGateConfig& c, DflyWindowCosts* verify_costs)
    : c_(c), costs_(verify_costs) {}

void DflyConfidenceGate::set_sampling_temp(float temp) noexcept {
    const float clamped = (temp > 0.0f) ? temp : 0.0f;
    sampling_temp_ = clamped;
    if (clamped > 0.0f && !sampled_inited_) {
        // W2-6: Conservative T>0 survival prior (0.85*T scaled) so online calibration converges quickly
        // without over-predicting greedy acceptance or collapsing prematurely to kv=0.
        const double t_eff = std::clamp(0.85 * static_cast<double>(clamped), 0.10, 1.50);
        bias_sampled_ = -0.35 * t_eff;
        sampled_inited_ = true;
    }
}

double DflyConfidenceGate::p(int slot, float conf) const {
    const double x = std::clamp((double) conf, 1e-6, 1.0 - 1e-6);
    const double active_bias = (sampling_temp_ > 0.0f) ? bias_sampled_ : (in_think_ ? bias_think_ : bias_answer_);
    const double slope = (sampling_temp_ > 0.0f)
        ? (c_.a[(std::size_t) slot] / (1.0 + 0.15 * std::clamp(static_cast<double>(sampling_temp_), 0.0, 2.0)))
        : c_.a[(std::size_t) slot];
    const double z = slope * std::log(x / (1.0 - x)) + c_.b[(std::size_t) slot] + active_bias;
    return 1.0 / (1.0 + std::exp(-z));
}

double DflyConfidenceGate::rate() const { return ms_ > 0.0 ? tok_ / ms_ : 0.0; }

int DflyConfidenceGate::choose(const float* conf, int k) {
    k = std::clamp(k, 0, kDflyPolicySlots);
    const double lambda = rate();
    if (k == 0 || !(lambda > 0.0)) return std::min(k, std::max(1, c_.first_round_cap));   // first round sets lambda (small probe on offload cards, T2)
    const auto cost = [&](int kv) {
        return costs_ != nullptr ? costs_->estimate(c_.costs, kv) : c_.costs.cost_ratio[(std::size_t) kv];
    };
    int best = 0;
    double tau = 1.0, s = 1.0;
    double best_value = tau - lambda * cost(0);
    for (int j = 1; j <= k; ++j) {
        s *= p(j - 1, conf[j - 1]);
        tau += s;
        const double v = tau - lambda * cost(j);
        if (v > best_value) { best = j; best_value = v; }
    }
    return best;
}

void DflyConfidenceGate::observe(const float* conf, int kv, int m, int r, double rest_ms, double round_ms) {
    const int compared = std::min(kv, m);   // slot i was compared iff row i was picked
    const bool is_sampled = (sampling_temp_ > 0.0f);
    double& active_bias = is_sampled ? bias_sampled_ : (in_think_ ? bias_think_ : bias_answer_);
    const double step_eta = is_sampled ? std::max(c_.eta, 0.15) : c_.eta;
    for (int i = 0; i < compared; ++i) {
        const double y = i < r ? 1.0 : 0.0;
        active_bias = std::clamp(active_bias + step_eta * (y - p(i, conf[i])), -c_.bias_limit, c_.bias_limit);
    }
    if (compared > 0) {
        if (is_sampled) ++sampled_updates_;
        else if (in_think_) ++think_updates_;
        else ++answer_updates_;
    }
    tok_ = c_.rate_decay * tok_ + (double) m;
    ms_ = c_.rate_decay * ms_ + round_ms;
    if (costs_ != nullptr) costs_->observe(c_.costs, kv, rest_ms);
}

}  // namespace strata::hy4_flash
