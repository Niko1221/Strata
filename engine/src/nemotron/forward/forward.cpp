// forward: CPU reference forward for Nemotron 3.5 Lightning (nemotron_h_moe).
// src/nemotron/nemotron_forward.cpp - CPU reference forward for Nemotron 3.5 Lightning (nemotron_h_moe).
// Arithmetic follows the reference graph: RMSNorm -> {Mamba-2 | NoPE GQA attention | MoE} -> residual,
// final RMSNorm -> lm_head.  Mamba-2: z/xBC/dt split, causal conv1d (kernel 4) + SiLU, per-head scalar-decay
// scan (dA = exp(softplus(dt) * A)), y + x*D, y = silu(z) * y, grouped RMSNorm, ssm_out.
// MoE: sigmoid gating, selection bias exp_probs_b, top-6, sum-normalized weights * 2.5, ReLU^2 experts,
// shared expert (ReLU^2) added.
#include "forward/forward.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <stdexcept>
#include <string>

#include "tensor/tensor.hpp"
#include "strata/quant/types.hpp"

namespace strata::nemotron {

namespace {

inline float silu(float x) { return x / (1.0f + std::exp(-x)); }
inline float sigmoid(float x) { return 1.0f / (1.0f + std::exp(-x)); }
inline float softplus(float x) { return x > 20.0f ? x : std::log1p(std::exp(x)); }
inline float relu_sqr(float x) { return x > 0.0f ? x * x : 0.0f; }

const float* f32_data(const GgufFile& f, const TensorInfo& t) {
    if (t.type != (uint32_t)strata::quant::Type::F32)
        throw std::runtime_error("nemotron: tensor " + t.name + " expected F32, got type " + std::to_string(t.type));
    return reinterpret_cast<const float*>(f.tensor_data(t));
}

// diagnostic: dump the residual stream as raw float32 (STRATA_NEMOTRON_LAYERDUMP=DIR)
void layer_dump(const char* what, int64_t pos, const float* x, size_t n) {
    const char* dd = std::getenv("STRATA_NEMOTRON_LAYERDUMP");
    if (!dd || !*dd) return;
    char path[1024];
    std::snprintf(path, sizeof path, "%s/cpu_p%lld_%s.bin", dd, (long long)pos, what);
    FILE* fp = std::fopen(path, "wb");
    if (fp) { std::fwrite(x, sizeof(float), n, fp); std::fclose(fp); }
}

// diagnostic: MoE routing dump (STRATA_NEMOTRON_MOE_DUMP=DIR, STRATA_NEMOTRON_MOE_DUMP_LAYERS=24,27)
void moe_dump(int64_t il, int64_t pos, const float* router, const float* bias, const int* top_idx,
              const float* probs, float weight_mul, int64_t n_exp, int64_t used) {
    const char* dd = std::getenv("STRATA_NEMOTRON_MOE_DUMP");
    if (!dd || !*dd) return;
    const char* ls = std::getenv("STRATA_NEMOTRON_MOE_DUMP_LAYERS");
    if (ls && *ls) {
        bool want = false;
        for (const char* p = ls; *p;) {
            char* ep = nullptr;
            const long v = std::strtol(p, &ep, 10);
            if (ep == p) break;
            if (v == (long)il) want = true;
            p = (*ep == ',') ? ep + 1 : ep;
        }
        if (!want) return;
    }
    auto wr = [&](const char* suffix, const void* data, size_t bytes) {
        char path[1024];
        std::snprintf(path, sizeof path, "%s/cpu_l%02d_p%lld_%s.bin", dd, (int)il, (long long)pos, suffix);
        FILE* fp = std::fopen(path, "wb");
        if (fp) { std::fwrite(data, 1, bytes, fp); std::fclose(fp); }
    };
    wr("router", router, (size_t)n_exp * sizeof(float));
    wr("bias", bias, (size_t)n_exp * sizeof(float));
    int id[8];
    float w[8];
    for (int i = 0; i < (int)used; ++i) {
        id[i] = top_idx[i];
        w[i] = probs[top_idx[i]] * weight_mul;
    }
    wr("idx", id, (size_t)used * sizeof(int));
    wr("w", w, (size_t)used * sizeof(float));
}

// diagnostic: dump the router input xn and the gate weights (for the CPU-input -> GPU-gate test)
void moe_dump_in(int64_t il, int64_t pos, const float* xn, int64_t n_embd, const float* gate, int64_t n_exp) {
    const char* dd = std::getenv("STRATA_NEMOTRON_MOE_DUMP");
    if (!dd || !*dd) return;
    const char* ls = std::getenv("STRATA_NEMOTRON_MOE_DUMP_LAYERS");
    if (ls && *ls) {
        bool want = false;
        for (const char* p = ls; *p;) {
            char* ep = nullptr;
            const long v = std::strtol(p, &ep, 10);
            if (ep == p) break;
            if (v == (long)il) want = true;
            p = (*ep == ',') ? ep + 1 : ep;
        }
        if (!want) return;
    }
    char path[1024];
    std::snprintf(path, sizeof path, "%s/cpu_l%02d_p%lld_xn.bin", dd, (int)il, (long long)pos);
    FILE* fp = std::fopen(path, "wb");
    if (fp) { std::fwrite(xn, sizeof(float), (size_t)n_embd, fp); std::fclose(fp); }
    std::snprintf(path, sizeof path, "%s/cpu_l%02d_gate.bin", dd, (int)il);
    fp = std::fopen(path, "wb");
    if (fp) { std::fwrite(gate, sizeof(float), (size_t)(n_exp * n_embd), fp); std::fclose(fp); }
}

}  // namespace

void Forward::init(const Geometry& g, const Weights& w) {
    g_ = &g;
    w_ = &w;
    const int64_t e = (int64_t)g.n_embd;
    if (g.ssm_dt_rank == 0 || g.ssm_group == 0 || g.ssm_inner % g.ssm_dt_rank != 0 || g.ssm_dt_rank % g.ssm_group != 0 ||
        g.ssm_inner % g.ssm_group != 0)
        throw std::runtime_error("nemotron: inconsistent ssm geometry");
    const int64_t head_dim = (int64_t)g.ssm_inner / (int64_t)g.ssm_dt_rank;
    const int64_t conv_dim = (int64_t)g.ssm_inner + 2 * (int64_t)g.ssm_group * (int64_t)g.ssm_state;
    const int64_t ssm_state = head_dim * (int64_t)g.ssm_dt_rank * (int64_t)g.ssm_state;

    x_.assign((size_t)e, 0.0f);
    xn_.assign((size_t)e, 0.0f);
    logits_.assign((size_t)g.n_vocab, 0.0f);
    out_.assign((size_t)e, 0.0f);
    proj_.assign((size_t)(2 * (int64_t)g.ssm_inner + 2 * (int64_t)g.ssm_group * (int64_t)g.ssm_state +
                          (int64_t)g.ssm_dt_rank),
                 0.0f);
    xbc_.assign((size_t)conv_dim, 0.0f);
    y_.assign((size_t)g.ssm_inner, 0.0f);
    hff_.assign((size_t)std::max(g.expert_ff, g.shared_ff), 0.0f);
    tmp_.assign((size_t)e, 0.0f);
    q_.assign((size_t)((int64_t)g.n_head * (int64_t)g.key_len), 0.0f);
    k_.assign((size_t)((int64_t)g.n_head * (int64_t)g.key_len), 0.0f);
    v_.assign((size_t)((int64_t)g.n_head * (int64_t)g.value_len), 0.0f);
    attn_out_.assign((size_t)((int64_t)g.n_head * (int64_t)g.key_len), 0.0f);
    router_.assign((size_t)g.n_expert, 0.0f);
    probs_.assign((size_t)g.n_expert, 0.0f);
    top_idx_.assign((size_t)g.n_expert, 0);

    k_cache_.assign((size_t)g.n_trunk, {});
    v_cache_.assign((size_t)g.n_trunk, {});
    conv_state_.assign((size_t)g.n_trunk, {});
    ssm_state_.assign((size_t)g.n_trunk, {});
    for (uint64_t il = 0; il < g.n_trunk; ++il) {
        if (w.layers[(size_t)il].is_mamba) {
            conv_state_[(size_t)il].assign((size_t)((int64_t)g.ssm_conv - 1) * (size_t)conv_dim, 0.0f);
            ssm_state_[(size_t)il].assign((size_t)ssm_state, 0.0f);
        }
    }
    reset();
}

void Forward::reset() {
    pos_ = 0;
    std::fill(x_.begin(), x_.end(), 0.0f);
    for (auto& c : k_cache_) c.clear();
    for (auto& c : v_cache_) c.clear();
    for (auto& c : conv_state_) std::fill(c.begin(), c.end(), 0.0f);
    for (auto& c : ssm_state_) std::fill(c.begin(), c.end(), 0.0f);
}

void Forward::rmsnorm(const float* x, const float* w, float* y) const {
    const int64_t n = (int64_t)g_->n_embd;
    double ss = 0.0;
    for (int64_t i = 0; i < n; ++i) ss += (double)x[i] * (double)x[i];
    const float scale = 1.0f / std::sqrt((float)(ss / (double)n) + (float)g_->eps);
    for (int64_t i = 0; i < n; ++i) y[i] = x[i] * scale * w[i];
}

void Forward::mamba(int64_t il, const float* xn, float* out) {
    const GgufFile& f = *w_->file;
    const LayerWeights& lw = w_->layers[(size_t)il];
    const int64_t d_inner = (int64_t)g_->ssm_inner;
    const int64_t d_state = (int64_t)g_->ssm_state;
    const int64_t n_group = (int64_t)g_->ssm_group;
    const int64_t n_head = (int64_t)g_->ssm_dt_rank;
    const int64_t d_conv = (int64_t)g_->ssm_conv;
    const int64_t head_dim = d_inner / n_head;
    const int64_t conv_dim = d_inner + 2 * n_group * d_state;
    const int64_t d_in_proj = 2 * d_inner + 2 * n_group * d_state + n_head;
    if (d_conv < 2 || head_dim <= 0 || (int64_t)proj_.size() < d_in_proj)
        throw std::runtime_error("nemotron: bad ssm dims in layer " + std::to_string(il));

    matvec(matrix_of(f, *lw.ssm_in), xn, proj_.data());

    // conv1d over (xBC): state holds the previous d_conv-1 columns; weight is [conv_dim][d_conv] in memory
    const float* cw = f32_data(f, *lw.ssm_conv1d);
    const float* cb = f32_data(f, *lw.ssm_conv1d_b);
    float* st = conv_state_[(size_t)il].data();
    for (int64_t c = 0; c < conv_dim; ++c) {
        float acc = cb[c];
        for (int64_t k = 0; k < d_conv - 1; ++k) acc += st[k * conv_dim + c] * cw[c * d_conv + k];
        const float cur = proj_[d_inner + c];
        acc += cur * cw[c * d_conv + (d_conv - 1)];
        for (int64_t k = 0; k + 1 < d_conv - 1; ++k) st[k * conv_dim + c] = st[(k + 1) * conv_dim + c];
        st[(d_conv - 2) * conv_dim + c] = cur;
        xbc_[c] = silu(acc);
    }

    // scan
    const float* dt_b = f32_data(f, *lw.ssm_dt_b);
    const float* A = f32_data(f, *lw.ssm_a);
    const float* D = f32_data(f, *lw.ssm_d);
    float* ss = ssm_state_[(size_t)il].data();
    const int64_t heads_per_group = n_head / n_group;
    const float* dt_raw = proj_.data() + d_inner + conv_dim;
    for (int64_t h = 0; h < n_head; ++h) {
        const float dt_sp = softplus(dt_raw[h] + dt_b[h]);
        const float dA = std::exp(dt_sp * A[h]);
        const int64_t grp = h / heads_per_group;
        const float* B = xbc_.data() + d_inner + grp * d_state;
        const float* C = xbc_.data() + d_inner + n_group * d_state + grp * d_state;
        for (int64_t d = 0; d < head_dim; ++d) {
            const int64_t i = h * head_dim + d;
            const float xd = xbc_[i] * dt_sp;
            float* srow = ss + i * d_state;
            float sum = 0.0f;
            for (int64_t s = 0; s < d_state; ++s) {
                const float val = srow[s] * dA + xd * B[s];
                srow[s] = val;
                sum += val * C[s];
            }
            y_[i] = sum + xbc_[i] * D[h];
        }
    }
    for (int64_t i = 0; i < d_inner; ++i) y_[i] = silu(proj_[i]) * y_[i];

    // grouped RMSNorm (ssm_norm: [group_size, n_group])
    const float* nw = f32_data(f, *lw.ssm_norm);
    const int64_t gs = d_inner / n_group;
    for (int64_t g = 0; g < n_group; ++g) {
        double ssq = 0.0;
        for (int64_t j = 0; j < gs; ++j) {
            const float v = y_[g * gs + j];
            ssq += (double)v * (double)v;
        }
        const float inv = 1.0f / std::sqrt((float)(ssq / (double)gs) + (float)g_->eps);
        for (int64_t j = 0; j < gs; ++j) y_[g * gs + j] = y_[g * gs + j] * inv * nw[g * gs + j];
    }

    matvec(matrix_of(f, *lw.ssm_out), y_.data(), out);
}

void Forward::attn(int64_t il, const float* xn, float* out) {
    const GgufFile& f = *w_->file;
    const LayerWeights& lw = w_->layers[(size_t)il];
    const int64_t n_head = (int64_t)g_->n_head;
    const int64_t kvh = (int64_t)g_->kv_heads[(size_t)il];
    const int64_t klen = (int64_t)g_->key_len;
    const int64_t vlen = (int64_t)g_->value_len;
    const int64_t kv_dim = kvh * klen;
    if (kvh <= 0 || n_head % kvh != 0 || vlen != klen)
        throw std::runtime_error("nemotron: bad attention dims in layer " + std::to_string(il));

    {
        char nm[32];
        std::snprintf(nm, sizeof nm, "l%02d_attn_xn", (int)il);
        layer_dump(nm, pos_, xn, (size_t)g_->n_embd);
    }
    matvec(matrix_of(f, *lw.attn_q), xn, q_.data());
    matvec(matrix_of(f, *lw.attn_k), xn, k_.data());
    matvec(matrix_of(f, *lw.attn_v), xn, v_.data());
    {
        char nm[32];
        std::snprintf(nm, sizeof nm, "l%02d_attn_q", (int)il);
        layer_dump(nm, pos_, q_.data(), q_.size());
        std::snprintf(nm, sizeof nm, "l%02d_attn_k", (int)il);
        layer_dump(nm, pos_, k_.data(), k_.size());
        std::snprintf(nm, sizeof nm, "l%02d_attn_v", (int)il);
        layer_dump(nm, pos_, v_.data(), v_.size());
    }

    std::vector<float>& kc = k_cache_[(size_t)il];
    std::vector<float>& vc = v_cache_[(size_t)il];
    const int64_t t_new = (int64_t)(kc.size() / (size_t)kv_dim);  // == pos_
    kc.resize((size_t)(t_new + 1) * (size_t)kv_dim);
    vc.resize((size_t)(t_new + 1) * (size_t)kv_dim);
    std::memcpy(kc.data() + t_new * kv_dim, k_.data(), (size_t)kv_dim * sizeof(float));
    std::memcpy(vc.data() + t_new * kv_dim, v_.data(), (size_t)kv_dim * sizeof(float));
    const int64_t n_pos = t_new + 1;

    scores_.resize((size_t)n_pos);
    const float kq_scale = 1.0f / std::sqrt((float)klen);
    const int64_t heads_per_kv = n_head / kvh;
    for (int64_t h = 0; h < n_head; ++h) {
        const int64_t kv = h / heads_per_kv;
        const float* qh = q_.data() + h * klen;
        float mx = -INFINITY;
        for (int64_t t = 0; t < n_pos; ++t) {
            const float* kt = kc.data() + t * kv_dim + kv * klen;
            float s = 0.0f;
            for (int64_t d = 0; d < klen; ++d) s += qh[d] * kt[d];
            s *= kq_scale;
            scores_[(size_t)t] = s;
            if (s > mx) mx = s;
        }
        float sum = 0.0f;
        for (int64_t t = 0; t < n_pos; ++t) {
            const float e = std::exp(scores_[(size_t)t] - mx);
            scores_[(size_t)t] = e;
            sum += e;
        }
        const float inv_sum = 1.0f / sum;
        float* oh = attn_out_.data() + h * vlen;
        for (int64_t d = 0; d < vlen; ++d) oh[d] = 0.0f;
        for (int64_t t = 0; t < n_pos; ++t) {
            const float p = scores_[(size_t)t] * inv_sum;
            const float* vt = vc.data() + t * kv_dim + kv * vlen;
            for (int64_t d = 0; d < vlen; ++d) oh[d] += p * vt[d];
        }
    }
    {
        char nm[32];
        std::snprintf(nm, sizeof nm, "l%02d_attn_pv", (int)il);
        layer_dump(nm, pos_, attn_out_.data(), attn_out_.size());
    }
    matvec(matrix_of(f, *lw.attn_output), attn_out_.data(), out);
    {
        char nm[32];
        std::snprintf(nm, sizeof nm, "l%02d_attnout", (int)il);
        layer_dump(nm, pos_, out, (size_t)g_->n_embd);
    }
}

void Forward::moe(int64_t il, const float* xn, float* out) {
    const GgufFile& f = *w_->file;
    const LayerWeights& lw = w_->layers[(size_t)il];
    const int64_t e = (int64_t)g_->n_embd;
    const int64_t n_exp = (int64_t)g_->n_expert;
    const int64_t used = (int64_t)g_->n_expert_used;
    const int64_t ff = (int64_t)g_->expert_ff;

    moe_dump_in(il, pos_, xn, e, f32_data(f, *lw.ffn_gate_inp), n_exp);
    matvec(matrix_of(f, *lw.ffn_gate_inp), xn, router_.data());
    const float* bias = f32_data(f, *lw.exp_probs_b);
    for (int64_t i = 0; i < n_exp; ++i) probs_[i] = sigmoid(router_[i]);
    std::iota(top_idx_.begin(), top_idx_.end(), 0);
    std::partial_sort(top_idx_.begin(), top_idx_.begin() + used, top_idx_.end(),
                      [&](int a, int b) { return probs_[a] + bias[a] > probs_[b] + bias[b]; });

    float wsum = 0.0f;
    for (int64_t i = 0; i < used; ++i) wsum += probs_[top_idx_[(size_t)i]];
    if (g_->expert_weights_norm) wsum = std::max(wsum, 6.103515625e-5f);   // the graph's F16 clamp
    else wsum = 1.0f;
    const float wscale = (float)g_->expert_weights_scale;
    const float weight_mul = wscale / wsum;   // (w_scale != 0 && w_scale != 1 applied after the norm)
    moe_dump(il, pos_, router_.data(), bias, top_idx_.data(), probs_.data(), weight_mul, n_exp, used);

    std::fill(out, out + e, 0.0f);
    const Matrix up_exps = matrix_of(f, *lw.ffn_up_exps);
    const Matrix down_exps = matrix_of(f, *lw.ffn_down_exps);
    for (int64_t i = 0; i < used; ++i) {
        const int64_t ex = top_idx_[(size_t)i];
        const Matrix up = rows_slice(up_exps, ex * ff, ff);
        matvec(up, xn, hff_.data());
        for (int64_t j = 0; j < ff; ++j) hff_[(size_t)j] = relu_sqr(hff_[(size_t)j]);
        const Matrix dn = rows_slice(down_exps, ex * e, e);
        matvec(dn, hff_.data(), tmp_.data());
        const float w = probs_[ex] * weight_mul;
        for (int64_t j = 0; j < e; ++j) out[j] += w * tmp_[j];
    }
    // shared expert
    const int64_t sff = (int64_t)g_->shared_ff;
    matvec(matrix_of(f, *lw.ffn_up_shexp), xn, hff_.data());
    for (int64_t j = 0; j < sff; ++j) hff_[(size_t)j] = relu_sqr(hff_[(size_t)j]);
    matvec(matrix_of(f, *lw.ffn_down_shexp), hff_.data(), tmp_.data());
    {
        char nm[32];
        std::snprintf(nm, sizeof nm, "l%02d_shared", (int)il);
        layer_dump(nm, pos_, tmp_.data(), (size_t)e);
    }
    for (int64_t j = 0; j < e; ++j) out[j] += tmp_[j];
    {
        char nm[32];
        std::snprintf(nm, sizeof nm, "l%02d_moeout", (int)il);
        layer_dump(nm, pos_, out, (size_t)e);
    }
}

void Forward::step(int32_t token) {
    if (!g_ || !w_) throw std::runtime_error("nemotron: Forward::init was not called");
    if (token < 0 || (uint64_t)token >= g_->n_vocab) throw std::runtime_error("nemotron: token id out of range");
    const GgufFile& f = *w_->file;
    dequant_row_to(matrix_of(f, *w_->token_embd), token, x_.data());
    layer_dump("e", pos_, x_.data(), x_.size());

    for (uint64_t il = 0; il < g_->n_trunk; ++il) {
        const LayerWeights& lw = w_->layers[(size_t)il];
        rmsnorm(x_.data(), f32_data(f, *lw.attn_norm), xn_.data());
        if (lw.is_mamba) mamba((int64_t)il, xn_.data(), out_.data());
        else if (lw.is_attn) attn((int64_t)il, xn_.data(), out_.data());
        else if (lw.is_moe) moe((int64_t)il, xn_.data(), out_.data());
        else throw std::runtime_error("nemotron: layer " + std::to_string(il) + " is neither mamba, attn nor moe");
        for (uint64_t i = 0; i < g_->n_embd; ++i) x_[(size_t)i] += out_[(size_t)i];
        char nm[16];
        std::snprintf(nm, sizeof nm, "l%02d", (int)il);
        layer_dump(nm, pos_, x_.data(), x_.size());
    }
    rmsnorm(x_.data(), f32_data(f, *w_->output_norm), xn_.data());
    matvec(matrix_of(f, *w_->output), xn_.data(), logits_.data());
    ++pos_;
}

}  // namespace strata::nemotron
