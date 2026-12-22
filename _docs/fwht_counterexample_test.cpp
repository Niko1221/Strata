#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <vector>

// FWHT from hyper_photon_sidecar.hpp (v5)
inline bool fwht_orthogonal_inplace(float* x, int d, const int8_t* signs = nullptr) {
    if (x == nullptr || d <= 0 || (d & (d - 1)) != 0) return false;
    if (signs != nullptr) {
        for (int i = 0; i < d; ++i) x[i] = (signs[i] < 0) ? -x[i] : x[i];
    }
    for (int len = 1; len < d; len <<= 1) {
        const int step = len << 1;
        for (int i = 0; i < d; i += step) {
            for (int j = 0; j < len; ++j) {
                const float u = x[i + j];
                const float v = x[i + j + len];
                x[i + j]       = u + v;
                x[i + j + len] = u - v;
            }
        }
    }
    const float inv_sqrt_d = 1.0f / std::sqrt((float) d);
    for (int i = 0; i < d; ++i) x[i] *= inv_sqrt_d;
    return true;
}

struct HyperPhotonGroupBound {
    std::vector<float> center;
    std::vector<float> extent;
    float radius = 0.0f;
    bool has_nonfinite = false;

    void build(const float* keys, int cnt, int D) {
        center.assign((size_t) D, 0.0f);
        extent.assign((size_t) D, 0.0f);
        radius = 0.0f;
        has_nonfinite = false;
        if (keys == nullptr || cnt <= 0 || D <= 0) return;
        for (int d = 0; d < D; ++d) {
            float lo = std::numeric_limits<float>::infinity();
            float hi = -std::numeric_limits<float>::infinity();
            for (int i = 0; i < cnt; ++i) {
                const float v = keys[(size_t) i * D + d];
                if (!std::isfinite(v)) { has_nonfinite = true; continue; }
                if (v < lo) lo = v;
                if (v > hi) hi = v;
            }
            if (!std::isfinite(lo) || !std::isfinite(hi)) {
                has_nonfinite = true;
                center[d] = 0.0f; extent[d] = std::numeric_limits<float>::infinity();
            } else {
                const float c = 0.5f * lo + 0.5f * hi;
                center[d] = c;
                extent[d] = std::max(hi - c, c - lo);
            }
        }
        if (has_nonfinite) { radius = std::numeric_limits<float>::infinity(); return; }
        double max_r2 = 0.0;
        for (int i = 0; i < cnt; ++i) {
            double r2 = 0.0;
            const float* ki = keys + (size_t) i * D;
            for (int d = 0; d < D; ++d) {
                const double df = (double) ki[d] - (double) center[d];
                r2 += df * df;
            }
            if (r2 > max_r2) max_r2 = r2;
        }
        radius = (float) std::sqrt(max_r2);
    }

    float exact_upper_bound(const float* q, int D) const {
        if (has_nonfinite || q == nullptr || D <= 0 || (int) center.size() != D || (int) extent.size() != D)
            return std::numeric_limits<float>::infinity();
        double dot = 0.0, qn2 = 0.0, box_e = 0.0;
        for (int d = 0; d < D; ++d) {
            const double qd = (double) q[d];
            if (!std::isfinite(qd)) return std::numeric_limits<float>::infinity();
            dot   += qd * (double) center[d];
            qn2   += qd * qd;
            box_e += std::fabs(qd) * (double) extent[d];
        }
        const double ball_e = (radius == 0.0f && std::isfinite(qn2)) ? 0.0 : (std::sqrt(qn2) * (double) radius);
        const double err_raw = (std::isfinite(ball_e) && std::isfinite(box_e)) ? std::min(ball_e, box_e)
                             : (std::isfinite(ball_e) ? ball_e : (std::isfinite(box_e) ? box_e : std::numeric_limits<double>::infinity()));
        if (!std::isfinite(dot) || !std::isfinite(err_raw)) return std::numeric_limits<float>::infinity();
        const double err = err_raw * (1.0 + 1e-5) + 1e-5 * (std::fabs(dot) + 1.0);
        return (float) (dot + err);
    }
};

inline float dual_basis_upper_bound(const HyperPhotonGroupBound& gb_raw, const float* q_raw,
                                    const HyperPhotonGroupBound& gb_fwht, const float* q_fwht, int D) {
    const float ub_raw = gb_raw.exact_upper_bound(q_raw, D);
    const float ub_fwht = gb_fwht.exact_upper_bound(q_fwht, D);
    // Guard against catastrophic cancellation in FWHT domain (HP5-CE-4):
    // FWHT upper bound can numerically underflow due to cancellation of large components.
    // If ub_fwht is significantly smaller than ub_raw (more than 1e-3 relative),
    // it is numerically unreliable; fall back to the raw bound which is stable.
    if (ub_fwht < ub_raw * 0.999f) {
        return ub_raw;
    }
    return std::min(ub_raw, ub_fwht);
}

// Test the counterexample from dots
int main() {
    // Counterexample: q=(0,1), k=(8192,0.0001), seed=0.00005
    // After FWHT, dot product becomes 0 due to rounding
    // Upper bound becomes ~0.00001, original score 0.0001 gets pruned
    
    // This is a 2D case (minimum for FWHT)
    const int D = 2;
    
    // The "key" vector (what we're searching for)
    float keys[D] = {8192.0f, 0.0001f};
    
    // Query vector
    float q_raw[D] = {0.0f, 1.0f};
    
    // Compute exact dot product
    float exact_dot = q_raw[0] * keys[0] + q_raw[1] * keys[1];
    printf("Exact dot product (raw): %f\n", exact_dot);
    
    // Build group bound for raw
    HyperPhotonGroupBound gb_raw;
    gb_raw.build(keys, 1, D);
    
    // Compute FWHT of query
    float q_fwht[D] = {q_raw[0], q_raw[1]};
    fwht_orthogonal_inplace(q_fwht, D);
    printf("q_fwht: [%f, %f]\n", q_fwht[0], q_fwht[1]);
    
    // Compute FWHT of key
    float keys_fwht[D] = {keys[0], keys[1]};
    fwht_orthogonal_inplace(keys_fwht, D);
    printf("keys_fwht: [%f, %f]\n", keys_fwht[0], keys_fwht[1]);
    
    // Build group bound for FWHT
    HyperPhotonGroupBound gb_fwht;
    gb_fwht.build(keys_fwht, 1, D);
    
    // Compute upper bounds
    float ub_raw = gb_raw.exact_upper_bound(q_raw, D);
    float ub_fwht = gb_fwht.exact_upper_bound(q_fwht, D);
    float ub_dual = dual_basis_upper_bound(gb_raw, q_raw, gb_fwht, q_fwht, D);
    
    printf("Upper bound (raw): %f\n", ub_raw);
    printf("Upper bound (fwht): %f\n", ub_fwht);
    printf("Upper bound (dual): %f\n", ub_dual);
    printf("Exact dot: %f\n", exact_dot);
    
    // The problem: if ub_dual < exact_dot, we incorrectly prune
    if (ub_dual < exact_dot) {
        printf("BUG: Dual upper bound (%f) < exact dot (%f) - FALSE NEGATIVE!\n", ub_dual, exact_dot);
        return 1;
    } else {
        printf("OK: Dual upper bound >= exact dot\n");
        return 0;
    }
}