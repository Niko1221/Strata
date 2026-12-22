// src/xing4_gguf/moe.cpp - host reference for Xing4.0's routed experts plus the shared expert.
#include "strata/xing4_gguf/moe.hpp"

#include <cmath>

namespace strata::xing4_0 {
namespace {

float silu(float v) { return v / (1.0f + std::exp(-v)); }

// One SwiGLU expert: gate/up are [n_out_ff][n_embd], down is [n_embd][n_out_ff].  `row` is x_t, `f` is the
// caller's scratch.  Adds the expert's weighted output into `acc`.
void mlp_add(const float* row, const float* gate, const float* up, const float* down, int n_embd, int n_ff,
             float weight, float* f, float* acc) {
    for (int i = 0; i < n_ff; ++i) {
        float g = 0.0f, u = 0.0f;
        const float* gr = gate + (long long) i * n_embd;
        const float* ur = up + (long long) i * n_embd;
        for (int d = 0; d < n_embd; ++d) {
            g += gr[d] * row[d];
            u += ur[d] * row[d];
        }
        f[i] = silu(g) * u;
    }
    for (int d = 0; d < n_embd; ++d) {
        const float* dr = down + (long long) d * n_ff;
        float v = 0.0f;
        for (int i = 0; i < n_ff; ++i) v += dr[i] * f[i];
        acc[d] += weight * v;
    }
}

}  // namespace

bool standard_moe(const float* x, const float* expert_gate, const float* expert_up, const float* expert_down,
                  const float* shared_gate, const float* shared_up, const float* shared_down, const int32_t* ids,
                  const float* weights, int n_tok, int n_embd, int n_ff, int n_expert, int top_k, int n_shared_ff,
                  float* out, float* scratch) {
    if (x == nullptr || expert_gate == nullptr || expert_up == nullptr || expert_down == nullptr || ids == nullptr ||
        weights == nullptr || out == nullptr || scratch == nullptr)
        return false;
    if (n_tok <= 0 || n_embd <= 0 || n_ff <= 0 || n_expert <= 0 || top_k <= 0 || top_k > n_expert ||
        n_shared_ff < 0)
        return false;
    if (n_shared_ff > 0 && (shared_gate == nullptr || shared_up == nullptr || shared_down == nullptr)) return false;

    for (long long i = 0, n = (long long) n_tok * top_k; i < n; ++i)
        if (ids[i] < 0 || ids[i] >= n_expert) return false;

    const long long expert_gate_stride = (long long) n_ff * n_embd;
    const long long expert_down_stride = (long long) n_embd * n_ff;
    for (int t = 0; t < n_tok; ++t) {
        const float* row = x + (long long) t * n_embd;
        float* acc = out + (long long) t * n_embd;
        for (int d = 0; d < n_embd; ++d) acc[d] = 0.0f;

        for (int r = 0; r < top_k; ++r) {
            const int e = ids[(long long) t * top_k + r];
            mlp_add(row, expert_gate + e * expert_gate_stride, expert_up + e * expert_gate_stride,
                    expert_down + e * expert_down_stride, n_embd, n_ff, weights[(long long) t * top_k + r],
                    scratch, acc);
        }
        // The shared expert sees the same residual row, before any routed output is added.
        if (n_shared_ff > 0) mlp_add(row, shared_gate, shared_up, shared_down, n_embd, n_shared_ff, 1.0f, scratch, acc);
    }
    return true;
}

void dense_mlp(const float* x, const float* gate, const float* up, const float* down, int n_tok, int n_embd,
               int n_ff, float* out, float* scratch) {
    if (x == nullptr || gate == nullptr || up == nullptr || down == nullptr || out == nullptr || scratch == nullptr ||
        n_tok <= 0 || n_embd <= 0 || n_ff <= 0)
        return;
    for (int t = 0; t < n_tok; ++t) {
        float* acc = out + (long long) t * n_embd;
        for (int d = 0; d < n_embd; ++d) acc[d] = 0.0f;
        mlp_add(x + (long long) t * n_embd, gate, up, down, n_embd, n_ff, 1.0f, scratch, acc);
    }
}

}  // namespace strata::xing4_0
