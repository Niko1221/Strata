// dynk: device kernels - dynamic top-k router and the variable-k accumulate (STRATA_NEMO_DYNK)
#pragma once

namespace strata::nemotron {
namespace {

// The same sigmoid gating, selection bias, top-`used` ordering and weight normalization as k_moe_topk, plus a
// mass test: when the first `keep` ranks carry at least `theta` of the top-`used` mass, the token is "light" and
// only k_eff = keep experts are computed.  The kept weights are then renormalized back to the full scale, so the
// MoE output keeps its magnitude instead of losing the dropped share.
//
// route is one int buffer the host reads with a single D2H:
//   route[0]                k_eff
//   route[1 .. used]        the expert ids, in selection order
//   route[1+used .. 2*used] the same `used` weights, as float bits (the CPU lane picks its truncation from them)
// The weights also stay in w_all for the device-side accumulate.
__global__ void k_moe_topk_dk(const float* logits_all, const float* bias, int* route, float* w_all, int n_exp,
                              int used, float wscale, int wnorm, int keep, float theta) {
    __shared__ float probs[256];
    __shared__ float sel[256];
    __shared__ float bval[256];
    __shared__ int bidx[256];
    int* idx_out = route + 1;
    float* w_out = w_all;
    const int i = threadIdx.x;
    if (i < n_exp) {
        const float l = logits_all[i];
        const float p = 1.0f / (1.0f + __expf(-l));
        probs[i] = p;
        sel[i] = p + bias[i];
    }
    __syncthreads();
    for (int k = 0; k < used; ++k) {
        float best = -1e30f;
        int bi = 0;
        if (i < n_exp && sel[i] > best) {
            best = sel[i];
            bi = i;
        }
        bval[i] = best;
        bidx[i] = bi;
        __syncthreads();
        for (int off = 128; off > 0; off >>= 1) {
            if (i < off && bval[i + off] > bval[i]) {
                bval[i] = bval[i + off];
                bidx[i] = bidx[i + off];
            }
            __syncthreads();
        }
        const int ex = bidx[0];
        if (i == 0) {
            idx_out[k] = ex;
            w_out[k] = probs[ex];
        }
        __syncthreads();
        if (i == ex) sel[i] = -1e30f;
        __syncthreads();
    }
    if (i == 0) {
        float s = 0.0f;
        for (int k = 0; k < used; ++k) s += w_out[k];
        if (wnorm) {
            if (s < 6.103515625e-5f) s = 6.103515625e-5f;
        } else {
            s = 1.0f;
        }
        for (int k = 0; k < used; ++k) w_out[k] = w_out[k] * wscale / s;
        int k_eff = used;
        const int kk = keep < used ? keep : used;
        float kept = 0.0f;
        for (int k = 0; k < kk; ++k) kept += w_out[k];
        float total = 0.0f;
        for (int k = 0; k < used; ++k) total += w_out[k];
        // the share of the top-used mass the first `keep` ranks carry, for the host histogram (STRATA_NEMOTRON_MOE_PROF)
        *reinterpret_cast<float*>(route + 1 + used * 2) = total > 0.0f ? kept / total : 1.0f;
        if (kk < used && kept >= theta * total && kept > 0.0f) {
            k_eff = kk;
            const float rs = total / kept;   // the dropped share, given back to the kept experts
            for (int k = 0; k < k_eff; ++k) w_out[k] = w_out[k] * rs;
        }
        route[0] = k_eff;
        float* wb = reinterpret_cast<float*>(route + 1 + used);
        for (int k = 0; k < used; ++k) wb[k] = w_out[k];
    }
}

// rows holds one row per active expert (the misses included) and the shared expert at shared; the fixed order
// (shared first, then the experts by ascending rank) is the one k_moe_accum uses, so k_used == used is bit-identical.
__global__ void k_moe_accum_dk(const float* rows, const float* shared, const float* w, float* x, int k_used, int e) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= e) return;
    float v = shared[i];
    for (int k = 0; k < k_used; ++k) v += w[k] * rows[(size_t)k * (size_t)e + i];
    x[i] += v;
}

}  // namespace
}  // namespace strata::nemotron
