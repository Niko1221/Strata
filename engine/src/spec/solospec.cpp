// src/spec/solospec.cpp - see include/strata/spec/solospec.hpp.
//
// The math follows the reference implementation file by file:
//   - two-pass chain:  pytorch/solospec/rollout.py (blocks(): proposal, the cumprod acceptance, the carry);
//   - one-pass tree:   serving/sglang_qwen38_onepass/head.py (OnePassScorer._scores) and
//                      serving/sglang_qwen38_onepass/qwen_onepass_runtime.py (best_first, PackedTree.build);
//   - pack:            the DF2P container layout (src/core/dflash2.cpp load()), new magic "SSPK".
// The one deviation the Strata mapping makes is documented at the top of the header and in docs/SOLOSPEC.md: where
// the reference feeds the scorer a drafter forward's own hidden states, Strata feeds it the verify window's taps.
// Everything else (features, rounding, tie-breaks, sentinel padding, shift) mirrors the reference.
#include "strata/spec/solospec.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>

namespace strata::spec {
namespace {

/// torch's float -> bfloat16 cast: round the mantissa to nearest even, keep inf and nan.
uint16_t to_bf16_bits(float v) {
    uint32_t u;
    std::memcpy(&u, &v, 4);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t) (u >> 16);   // nan: keep the top bits
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7fffu + lsb;
    return (uint16_t) (u >> 16);
}

float of_bf16_bits(uint16_t b) {
    const uint32_t u = (uint32_t) b << 16;
    float v;
    std::memcpy(&v, &u, 4);
    return v;
}

/// torch's float -> float16 decode (the f16 scales inside q8_0 blocks).
float of_f16_bits(uint16_t h) {
    const uint32_t sign = (uint32_t) (h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1fu;
    const uint32_t man = h & 0x3ffu;
    uint32_t u;
    if (exp == 0) {
        if (man == 0) {
            u = sign;
        } else {   // subnormal: man * 2^-24
            float v = (float) man * 5.9604644775390625e-8f;
            std::memcpy(&u, &v, 4);
            u |= sign;
        }
    } else if (exp == 31) {
        u = sign | 0x7f800000u | (man != 0 ? 0x00400000u : 0u);
    } else {
        u = sign | ((exp - 15 + 127) << 23) | (man << 13);
    }
    float v;
    std::memcpy(&v, &u, 4);
    return v;
}

float silu(float x) { return x / (1.0f + std::exp(-x)); }

/// F.linear(x, W): out[o] = b[o] + sum_i x[i] * W[o][i], W row-major [out][in].
void linear(const float* x, const float* w, const float* b, int n_in, int n_out, float* out) {
    for (int o = 0; o < n_out; ++o) {
        const float* row = w + (size_t) o * (size_t) n_in;
        float acc = b != nullptr ? b[o] : 0.0f;
        for (int i = 0; i < n_in; ++i) acc += x[i] * row[i];
        out[o] = acc;
    }
}

void layer_norm(const float* x, const float* gain, const float* bias, int n, float eps, float* out) {
    float mean = 0.0f;
    for (int i = 0; i < n; ++i) mean += x[i];
    mean /= (float) n;
    float var = 0.0f;
    for (int i = 0; i < n; ++i) {
        const float d = x[i] - mean;
        var += d * d;
    }
    var /= (float) n;
    const float inv = 1.0f / std::sqrt(var + eps);
    for (int i = 0; i < n; ++i) out[i] = (x[i] - mean) * inv * gain[i] + bias[i];
}

/// The reference's rms_bf16 over one row: f32 mean square, f32 rsqrt, then the bf16 round-trips of the product.
void rms_bf16_row(const float* x, int n, float eps, float* out) {
    float ms = 0.0f;
    for (int i = 0; i < n; ++i) ms += x[i] * x[i];
    ms /= (float) n;
    const float inv = solospec_bf16_round(1.0f / std::sqrt(ms + eps));
    for (int i = 0; i < n; ++i) out[i] = solospec_bf16_round(x[i]) * inv;
}

/// ranks() of head.py: the first index of `tok` inside `row` (n entries), or n when absent.
int rank_of(int32_t tok, const int32_t* row, int n) {
    for (int j = 0; j < n; ++j) {
        if (row[j] == tok) return j;
    }
    return n;
}

struct HeapEntry {
    float cost;      ///< cumulative negative log-probability along the path (smaller is better)
    int parent;      ///< the node index this candidate hangs from (insertion order)
    int rank;        ///< the candidate's rank within its row
};

/// A min-heap on (cost, parent, rank) - the reference's heapq over the same tuple.
class CostHeap {
public:
    void push(const HeapEntry& e) {
        size_t i = v_.size();
        v_.push_back(e);
        while (i > 0) {
            const size_t p = (i - 1) / 2;
            if (less(v_[i], v_[p])) {
                std::swap(v_[i], v_[p]);
                i = p;
            } else {
                break;
            }
        }
    }
    HeapEntry pop() {
        const HeapEntry top = v_.front();
        v_.front() = v_.back();
        v_.pop_back();
        size_t i = 0;
        for (;;) {
            const size_t l = 2 * i + 1;
            const size_t r = l + 1;
            size_t m = i;
            if (l < v_.size() && less(v_[l], v_[m])) m = l;
            if (r < v_.size() && less(v_[r], v_[m])) m = r;
            if (m == i) break;
            std::swap(v_[i], v_[m]);
            i = m;
        }
        return top;
    }
    bool empty() const { return v_.empty(); }

private:
    static bool less(const HeapEntry& a, const HeapEntry& b) {
        if (a.cost != b.cost) return a.cost < b.cost;
        if (a.parent != b.parent) return a.parent < b.parent;
        return a.rank < b.rank;
    }
    std::vector<HeapEntry> v_;
};

}  // namespace

float solospec_bf16_round(float v) { return of_bf16_bits(to_bf16_bits(v)); }

// ----------------------------------------------------------------------------------------------- two-pass chain

SolospecChain::SolospecChain(const SolospecConfig& cfg) : cfg_(cfg) {
    width_ = std::clamp(cfg.width, 1, SolospecConfig::kMaxWidth);
    carry_k_ = std::clamp(cfg.carry_k, 1, SolospecConfig::kMaxCarryK);
    ids_.assign((size_t) width_ * (size_t) carry_k_, cfg_.mask_token);
    weights_.assign((size_t) width_ * (size_t) carry_k_, 0.0f);
    proposal_.assign((size_t) width_, cfg_.mask_token);
    verifier_.assign((size_t) width_, cfg_.mask_token);
}

void SolospecChain::one_hot_row(int row, int32_t token) {
    float* w = weights_.data() + (size_t) row * (size_t) carry_k_;
    int32_t* id = ids_.data() + (size_t) row * (size_t) carry_k_;
    for (int k = 0; k < carry_k_; ++k) {
        id[k] = k == 0 ? token : cfg_.mask_token;
        w[k] = k == 0 ? 1.0f : 0.0f;
    }
}

void SolospecChain::begin(int32_t pending) { reset_round(pending); }

void SolospecChain::reset_round(int32_t pending) {
    pending_ = pending;
    for (int r = 0; r < width_; ++r) one_hot_row(r, cfg_.mask_token);
    one_hot_row(0, pending);
    std::fill(proposal_.begin(), proposal_.end(), cfg_.mask_token);
    std::fill(verifier_.begin(), verifier_.end(), cfg_.mask_token);
    set_proposal(0, pending);
}

void SolospecChain::set_proposal(int row, int32_t token) {
    if (row < 0 || row >= width_) return;
    proposal_[(size_t) row] = row == 0 ? pending_ : token;
}

void SolospecChain::set_verifier_row(int row, int32_t token) {
    if (row < 0 || row >= width_) return;
    verifier_[(size_t) row] = token;
}

int SolospecChain::accept(int32_t* bonus, int* count) const {
    int a = 0;
    while (a < width_ - 1 && proposal_[(size_t) a + 1] == verifier_[(size_t) a]) ++a;
    if (bonus != nullptr) *bonus = verifier_[(size_t) a];
    if (count != nullptr) *count = 1 + a;
    return a;
}

int SolospecChain::carry(int32_t bonus, int count, const int32_t* src_ids, const float* src_logits, int n_cand) {
    one_hot_row(0, bonus);
    const int carry_length = width_ - count - 1;   // the reference's carry_length (can be negative: no carry)
    int moved = 0;
    for (int m = 1; m <= carry_length && m < width_; ++m) {
        const int src = count + m - 1;   // the verifier row this carry reads (count..width-2)
        if (src < 0 || src >= width_ - 1 || src_ids == nullptr || src_logits == nullptr || n_cand <= 0) {
            one_hot_row(m, cfg_.mask_token);
            continue;
        }
        // the top carry_k of that verifier row's candidates, the mask token excluded (the reference's topk over
        // the masked logits), then softmax renormalized
        int32_t tok[SolospecConfig::kMaxCarryK];
        float lg[SolospecConfig::kMaxCarryK];
        int n = 0;
        for (int c = 0; c < n_cand; ++c) {
            if (src_ids[c] == cfg_.mask_token) continue;
            const float v = src_logits[(size_t) src * (size_t) n_cand + c];
            if (n < carry_k_) {
                int j = n++;
                while (j > 0 && lg[j - 1] < v) {   // keep lg sorted descending
                    lg[j] = lg[j - 1];
                    tok[j] = tok[j - 1];
                    --j;
                }
                lg[j] = v;
                tok[j] = src_ids[c];
            } else if (v > lg[carry_k_ - 1]) {   // replace the smallest
                int j = carry_k_ - 1;
                while (j > 0 && lg[j - 1] < v) {
                    lg[j] = lg[j - 1];
                    tok[j] = tok[j - 1];
                    --j;
                }
                lg[j] = v;
                tok[j] = src_ids[c];
            }
        }
        if (n <= 0) {
            one_hot_row(m, cfg_.mask_token);
            continue;
        }
        float mx = lg[0];
        for (int c = 1; c < n; ++c) mx = std::max(mx, lg[c]);
        float z = 0.0f;
        float w[SolospecConfig::kMaxCarryK];
        for (int c = 0; c < n; ++c) {
            w[c] = std::exp(lg[c] - mx);
            z += w[c];
        }
        float* gw = weights_.data() + (size_t) m * (size_t) carry_k_;
        int32_t* gid = ids_.data() + (size_t) m * (size_t) carry_k_;
        for (int c = 0; c < carry_k_; ++c) {
            if (c < n) {
                gid[c] = tok[c];
                gw[c] = z > 0.0f ? w[c] / z : 1.0f / (float) n;
            } else {
                gid[c] = cfg_.mask_token;
                gw[c] = 0.0f;
            }
        }
        ++moved;
    }
    for (int r = std::max(carry_length + 1, 1); r < width_; ++r) one_hot_row(r, cfg_.mask_token);
    return moved;
}

int SolospecChain::split_at_eos(const int32_t* tokens, int n, const int32_t* stop_ids, int n_stop, int32_t* terminal) {
    for (int i = 0; i < n; ++i) {
        for (int s = 0; s < n_stop; ++s) {
            if (tokens[i] == stop_ids[s]) {
                if (terminal != nullptr) *terminal = tokens[i];
                return i;
            }
        }
    }
    if (terminal != nullptr) *terminal = -1;
    return n;
}

// ----------------------------------------------------------------------------------------------- one-pass scorer

void solospec_head_scores(const SolospecConfig& cfg, const SolospecHead& head, const SolospecRows& rows, float* out) {
    const int D = cfg.depth;
    const int K = cfg.k;
    const int S = SolospecConfig::kSlots;   // K + 1
    const int R = cfg.rank;
    const int H = cfg.hidden;
    const int MH = cfg.mh;
    const int F = SolospecConfig::kFeatures;
    const int O = SolospecConfig::kMlpOut;

    // Per-depth hidden side (head.py): h = rms_bf16(hidden) * ((depth < gate_depth) & live); projected_h = LN(h Wh);
    // compressed_h = h Wm.  A row that is not live or past the gate stays zero.
    std::vector<float> h((size_t) D * (size_t) H, 0.0f);
    for (int d = 0; d < D; ++d) {
        const bool on = (rows.live == nullptr || rows.live[d] != 0) && d < cfg.gate_depth;
        if (!on) continue;
        rms_bf16_row(rows.hidden + (size_t) d * (size_t) H, H, cfg.rms_eps, h.data() + (size_t) d * (size_t) H);
    }
    std::vector<float> proj_h((size_t) D * (size_t) R, 0.0f);
    std::vector<float> comp_h((size_t) D * (size_t) MH, 0.0f);
    for (int d = 0; d < D; ++d) {
        linear(h.data() + (size_t) d * (size_t) H, head.Wh.data(), nullptr, H, R, proj_h.data() + (size_t) d * (size_t) R);
        layer_norm(proj_h.data() + (size_t) d * (size_t) R, head.ln_h.data(), head.ln_h_b.data(), R, cfg.ln_eps,
                   proj_h.data() + (size_t) d * (size_t) R);
        linear(h.data() + (size_t) d * (size_t) H, head.Wm.data(), nullptr, H, MH, comp_h.data() + (size_t) d * (size_t) MH);
    }

    // Row context features (head.py's row_features): [lp (K) | previous_lp (K) | soft_missing (1) | one-hot depth].
    const int kRowFeat = 2 * K + 1 + D;
    std::vector<float> row_feat((size_t) D * (size_t) kRowFeat, 0.0f);
    for (int d = 0; d < D; ++d) {
        const float* lp = rows.lp + (size_t) d * (size_t) K;
        float mass = 0.0f;
        for (int k = 0; k < 8 && k < K; ++k) mass += std::exp(lp[k]);   // the reference's lp[:, :8]
        float* dst = row_feat.data() + (size_t) d * (size_t) kRowFeat;
        std::memcpy(dst, lp, (size_t) K * sizeof(float));
        const float* prev = d > 0 ? rows.lp + (size_t) (d - 1) * (size_t) K : nullptr;
        for (int k = 0; k < K; ++k) dst[K + k] = prev != nullptr ? prev[k] : 0.0f;
        dst[2 * K] = std::log(std::max(1.0f - mass, 1e-7f));
        dst[2 * K + 1 + d] = 1.0f;
    }

    std::vector<float> feat(F, 0.0f);
    std::vector<float> mlp(O, 0.0f);
    std::vector<float> mlp1_out((size_t) cfg.hid, 0.0f);
    std::vector<float> mixed(R, 0.0f);
    std::vector<int32_t> prev_ids((size_t) D * (size_t) K);
    for (int d = 0; d < D; ++d) {
        // previous_ids: the seed row is the mask token with the root in slot 0, then ids[d - 1].
        if (d == 0) {
            for (int k = 0; k < K; ++k) prev_ids[(size_t) k] = k == 0 ? rows.root : cfg.mask_token;
        } else {
            std::memcpy(prev_ids.data() + (size_t) d * (size_t) K, rows.ids + (size_t) (d - 1) * (size_t) K,
                        (size_t) K * sizeof(int32_t));
        }
    }
    for (int d = 0; d < D; ++d) {
        const float* lp = rows.lp + (size_t) d * (size_t) K;
        const int32_t* ids = rows.ids + (size_t) d * (size_t) K;
        const int32_t* pv = prev_ids.data() + (size_t) d * (size_t) K;
        const float* dh = proj_h.data() + (size_t) d * (size_t) R;
        const float* ch = comp_h.data() + (size_t) d * (size_t) MH;
        for (int s = 0; s < S; ++s) {
            // slot s: parent = the previous row's candidate s; slot K: parent = the root. parents[0] = root.
            const int32_t parent = (d == 0 || s == K) ? rows.root : pv[s];
            const int pir = rank_of(parent, ids, K);   // the parent's rank in THIS row's candidates

            // features [row 72 | slot one-hot 21 | parent log-p 1 | parent rank one-hot 21 | compressed hidden 32]
            std::memcpy(feat.data(), row_feat.data() + (size_t) d * (size_t) kRowFeat, (size_t) kRowFeat * sizeof(float));
            float* slot_feat = feat.data() + kRowFeat;
            for (int j = 0; j < S; ++j) slot_feat[j] = j == s ? 1.0f : 0.0f;
            slot_feat[S] = s < K ? (d > 0 ? rows.lp[(size_t) (d - 1) * (size_t) K + s] : 0.0f) : 0.0f;
            float* one_hot_pir = slot_feat + S + 1;
            for (int j = 0; j < S; ++j) one_hot_pir[j] = j == pir ? 1.0f : 0.0f;
            std::memcpy(one_hot_pir + S, ch, (size_t) MH * sizeof(float));

            // the MLP: hid -> silu -> 22 (20 child heads | 1 none head | 1 temperature head)
            linear(feat.data(), head.mlp1_w.data(), head.mlp1_b.data(), F, cfg.hid, mlp1_out.data());
            for (int j = 0; j < cfg.hid; ++j) mlp1_out[j] = silu(mlp1_out[j]);
            linear(mlp1_out.data(), head.mlp2_w.data(), head.mlp2_b.data(), cfg.hid, O, mlp.data());

            // query = u * (g + projected_h @ M) + gh * projected_h, then the bilinear child similarity
            linear(dh, head.M.data(), nullptr, R, R, mixed.data());
            const float* u_row = rows.parent_u + ((size_t) d * (size_t) S + (size_t) s) * (size_t) R;
            const float inv_sqrt = 1.0f / std::sqrt((float) R);
            const float temp = std::exp(head.log_a[d] + mlp[K + 1]);
            const float* cchild = rows.child + ((size_t) d * (size_t) K) * (size_t) R;
            const float* cunary = rows.unary_tok + (size_t) d * (size_t) K;
            float* out_row = out + ((size_t) d * (size_t) S + (size_t) s) * (size_t) K;
            const float zn = (rows.none != nullptr ? rows.none[d] : 0.0f) + head.bn[d] + mlp[K];
            float q[SolospecConfig::kMaxRank];
            for (int r = 0; r < R; ++r) {
                q[r] = u_row[r] * (head.g[(size_t) d * (size_t) R + r] + mixed[r]) +
                       head.gh[(size_t) d * (size_t) R + r] * dh[r];
            }
            float z[SolospecConfig::kK];
            for (int k = 0; k < K; ++k) {
                const float* cv = cchild + (size_t) k * (size_t) R;
                float sim = 0.0f;
                for (int r = 0; r < R; ++r) sim += q[r] * cv[r];
                sim *= inv_sqrt;
                // cross-neighbor ranks: this candidate's rank inside the previous and the next row
                const int32_t tok = ids[k];
                const int rp = rank_of(tok, pv, K);
                const int rn = d + 1 < D ? rank_of(tok, rows.ids + (size_t) (d + 1) * (size_t) K, K) : K;
                const float cross = head.cross[rp] + head.cross[S + rn];
                z[k] = lp[k] * temp + mlp[k] + head.T[((size_t) d * (size_t) S + (size_t) s) * (size_t) K + k] +
                       cunary[k] + cross + head.eq[d] * (float) (parent == tok ? 1 : 0) + sim;
            }
            // log_softmax over the K + 1 slots (the none slot last, then dropped) - the reference's assembly
            float mx = zn;
            for (int k = 0; k < K; ++k) mx = std::max(mx, z[k]);
            float sum = std::exp(zn - mx);   // the none slot's share
            for (int k = 0; k < K; ++k) sum += std::exp(z[k] - mx);
            const float lse = mx + std::log(sum);
            for (int k = 0; k < K; ++k) out_row[k] = z[k] - lse;
        }
    }
    // valid_slots (head.py): row 0 scores only the root slot; deeper rows only the child slots.
    for (int d = 0; d < D; ++d) {
        for (int s = 0; s < S; ++s) {
            if ((d == 0) == (s == K)) continue;
            float* out_row = out + ((size_t) d * (size_t) S + (size_t) s) * (size_t) K;
            for (int k = 0; k < K; ++k) out_row[k] = -1e9f;
        }
    }
}

// -------------------------------------------------------------------------------------------------- one-pass tree

SolospecTree::SolospecTree(const SolospecConfig& cfg, const SolospecHead& head) : cfg_(cfg), head_(&head) {
    tok_.assign((size_t) cfg.depth + 1, 0);
    parent_.assign((size_t) cfg.depth + 1, -1);
    depth_.assign((size_t) cfg.depth + 1, 0);
    reach_.assign((size_t) cfg.depth + 1, 0.0f);
    draft_p_.assign((size_t) cfg.depth + 1, 0.0f);
    scores_.assign((size_t) cfg.depth * (size_t) SolospecConfig::kSlots * (size_t) cfg.k, 0.0f);
    ids_.assign((size_t) cfg.depth * (size_t) cfg.k, cfg.mask_token);
    lp_.assign((size_t) cfg.depth * (size_t) cfg.k, -60.0f);
    none_.assign((size_t) cfg.depth, -60.0f);
    hidden_.assign((size_t) cfg.depth * (size_t) cfg.hidden, 0.0f);
    live_.assign((size_t) cfg.depth, 0);
    begin(cfg.mask_token);
}

void SolospecTree::begin(int32_t root) {
    root_ = root;
    std::fill(ids_.begin(), ids_.end(), cfg_.mask_token);
    std::fill(lp_.begin(), lp_.end(), -60.0f);
    std::fill(none_.begin(), none_.end(), -60.0f);
    std::fill(hidden_.begin(), hidden_.end(), 0.0f);
    std::fill(live_.begin(), live_.end(), 0);
    live_rows_ = 0;
    n_nodes_ = 0;
    n_real_ = 0;
}

void SolospecTree::set_row(int d, const int32_t* ids_k, const float* lp_k, const float* hidden_row, int live) {
    if (d < 0 || d >= cfg_.depth) return;
    std::memcpy(ids_.data() + (size_t) d * (size_t) cfg_.k, ids_k, (size_t) cfg_.k * sizeof(int32_t));
    std::memcpy(lp_.data() + (size_t) d * (size_t) cfg_.k, lp_k, (size_t) cfg_.k * sizeof(float));
    if (hidden_row != nullptr) {
        std::memcpy(hidden_.data() + (size_t) d * (size_t) cfg_.hidden, hidden_row, (size_t) cfg_.hidden * sizeof(float));
    }
    live_[(size_t) d] = (uint8_t) (live != 0);
}

int SolospecTree::build(const SolospecRows& rows) {
    const int D = cfg_.depth;
    const int K = cfg_.k;
    const int S = SolospecConfig::kSlots;
    // the tree scores its own lattice; `rows` may override it (and always carries the gathered projection rows)
    if (rows.ids != nullptr) {
        std::memcpy(ids_.data(), rows.ids, (size_t) D * (size_t) K * sizeof(int32_t));
        std::memcpy(lp_.data(), rows.lp, (size_t) D * (size_t) K * sizeof(float));
    }
    if (rows.none != nullptr) {
        std::memcpy(none_.data(), rows.none, (size_t) D * sizeof(float));
    } else {
        for (int d = 0; d < D; ++d) {
            float mass = 0.0f;
            for (int k = 0; k < K; ++k) mass += std::exp(lp_[(size_t) d * (size_t) K + k]);
            none_[(size_t) d] = std::log(std::max(1.0f - mass, cfg_.none_floor));
        }
    }
    if (rows.hidden != nullptr) {
        std::memcpy(hidden_.data(), rows.hidden, (size_t) D * (size_t) cfg_.hidden * sizeof(float));
    }
    if (rows.live != nullptr) std::memcpy(live_.data(), rows.live, (size_t) D);
    live_rows_ = 0;
    for (int d = 0; d < D; ++d) {
        if (live_[(size_t) d] != 0) live_rows_ = d + 1;
    }
    root_ = rows.root;

    SolospecRows in;
    in.ids = ids_.data();
    in.lp = lp_.data();
    in.none = none_.data();
    in.hidden = hidden_.data();
    in.live = live_.data();
    in.root = root_;
    in.child = rows.child;
    in.parent_u = rows.parent_u;
    in.unary_tok = rows.unary_tok;
    solospec_head_scores(cfg_, *head_, in, scores_.data());

    // best_first(): a min-heap of (cumulative cost, parent node, candidate rank); ties keep the parent insertion
    // order, then the rank. The children of a node at depth `level` and slot `slot` are scores[level][slot].
    CostHeap heap;
    auto offer = [&](int parent_node, int slot, float cost) {
        const int level = depth_[(size_t) parent_node];
        if (level >= live_rows_) return;
        const float* sc = scores_.data() + ((size_t) level * (size_t) S + (size_t) slot) * (size_t) K;
        for (int rank = 0; rank < K; ++rank) heap.push({cost - sc[rank], parent_node, rank});
    };
    n_nodes_ = 1;
    tok_[0] = root_;
    parent_[0] = -1;
    depth_[0] = 0;
    reach_[0] = 1.0f;
    draft_p_[0] = 1.0f;
    offer(0, K, 0.0f);
    while (!heap.empty() && n_nodes_ <= cfg_.depth) {
        const HeapEntry e = heap.pop();
        const int level = depth_[(size_t) e.parent];
        const int node = n_nodes_++;
        tok_[node] = ids_[(size_t) level * (size_t) K + e.rank];
        parent_[node] = e.parent;
        depth_[node] = level + 1;
        reach_[node] = std::exp(-e.cost);
        draft_p_[node] = reach_[node] / reach_[(size_t) e.parent];
        offer(node, e.rank, e.cost);
    }
    n_real_ = n_nodes_;
    // an exhausted tape pads to the full budget in K-ary heap shape, all with the mask sentinel (the reference
    // builds the physical 32-row canvas this way; Strata runs only the real nodes)
    while (n_nodes_ <= cfg_.depth) {
        const int node = n_nodes_++;
        parent_[node] = (node - 1) / K;
        depth_[node] = depth_[(size_t) parent_[node]] + 1;
        tok_[node] = cfg_.mask_token;
        reach_[node] = 0.0f;
        draft_p_[node] = 0.0f;
    }
    return n_real_;
}

void SolospecTree::plan(TreePlan16& out) const {
    out.T = std::min(n_real_, TreePlan16::kMaxT);
    for (int u = 0; u < out.T; ++u) {
        out.tok[u] = tok_[(size_t) u];
        out.parent[u] = parent_[(size_t) u];
        out.depth[u] = depth_[(size_t) u];
        out.anc_mask[u] = u == 0 ? 0u
                                 : out.anc_mask[(size_t) parent_[(size_t) u]] | (1u << (unsigned) parent_[(size_t) u]);
        out.reach[u] = reach_[(size_t) u];
        out.draft_p[u] = draft_p_[(size_t) u];
    }
    out.d_draft_p = nullptr;
}

int SolospecTree::accept(const int32_t* ver_out, int32_t* bonus, int* path) const {
    int u = 0;
    int a = 0;
    if (path != nullptr) path[0] = 0;
    for (;;) {
        int match = -1;
        for (int v = u + 1; v < n_real_; ++v) {
            if (parent_[(size_t) v] == u && tok_[(size_t) v] == ver_out[u]) {
                match = v;
                break;
            }
        }
        if (match < 0) break;
        ++a;
        if (path != nullptr) path[a] = match;
        u = match;
    }
    if (bonus != nullptr) *bonus = ver_out[u];
    return a;
}

void SolospecTree::shift(int committed, int32_t bonus) {
    const int D = cfg_.depth;
    const int K = cfg_.k;
    const int H = cfg_.hidden;
    const int count = std::clamp(D - committed, 0, D);
    std::vector<int32_t> ids((size_t) D * (size_t) K, cfg_.mask_token);
    std::vector<float> lp((size_t) D * (size_t) K, -60.0f);
    std::vector<float> none((size_t) D, -60.0f);
    std::vector<float> hid((size_t) D * (size_t) H, 0.0f);
    std::vector<uint8_t> live((size_t) D, 0);
    if (count > 0) {
        std::memcpy(ids.data(), ids_.data() + (size_t) committed * (size_t) K, (size_t) count * (size_t) K * sizeof(int32_t));
        std::memcpy(lp.data(), lp_.data() + (size_t) committed * (size_t) K, (size_t) count * (size_t) K * sizeof(float));
        std::memcpy(none.data(), none_.data() + (size_t) committed, (size_t) count * sizeof(float));
        std::memcpy(hid.data(), hidden_.data() + (size_t) committed * (size_t) H, (size_t) count * (size_t) H * sizeof(float));
        std::memcpy(live.data(), live_.data() + (size_t) committed, (size_t) count);
    }
    ids_.swap(ids);
    lp_.swap(lp);
    none_.swap(none);
    hidden_.swap(hid);
    live_.swap(live);
    live_rows_ = count;
    root_ = bonus;
    n_nodes_ = 0;
    n_real_ = 0;
}

// --------------------------------------------------------------------------------------------------- row lattice

void solospec_row_lattice(const SolospecConfig& cfg, const float* logits, int32_t* ids_out, float* lp_out,
                          float* none_out) {
    const int K = cfg.k;
    // the mask token cannot be proposed: -inf before the top-k (PackedTree.build's rows[:, MASK_ID] = -inf)
    float mx = -std::numeric_limits<float>::infinity();
    for (int v = 0; v < cfg.vocab; ++v) {
        if (v != cfg.mask_token && logits[v] > mx) mx = logits[v];
    }
    double sum = 0.0;
    for (int v = 0; v < cfg.vocab; ++v) {
        if (v != cfg.mask_token) sum += std::exp((double) logits[v] - (double) mx);
    }
    const double log_z = (double) mx + std::log(sum);
    // the top K survivors: one bounded pass with a K-sized min-heap on the logit
    int32_t heap_id[SolospecConfig::kK];
    float heap_v[SolospecConfig::kK];
    int n = 0;
    for (int v = 0; v < cfg.vocab; ++v) {
        if (v == cfg.mask_token || logits[v] <= (n == K ? heap_v[0] : -std::numeric_limits<float>::infinity())) continue;
        if (n == K) {   // replace the smallest
            size_t i = 0;
            heap_id[0] = (int32_t) v;
            heap_v[0] = logits[v];
            for (;;) {   // sift down
                const size_t l = 2 * i + 1;
                const size_t r = l + 1;
                size_t m = i;
                if (l < (size_t) n && heap_v[l] < heap_v[m]) m = l;
                if (r < (size_t) n && heap_v[r] < heap_v[m]) m = r;
                if (m == i) break;
                std::swap(heap_v[i], heap_v[m]);
                std::swap(heap_id[i], heap_id[m]);
                i = m;
            }
        } else {   // push
            size_t i = n++;
            heap_id[i] = (int32_t) v;
            heap_v[i] = logits[v];
            while (i > 0) {
                const size_t p = (i - 1) / 2;
                if (heap_v[i] < heap_v[p]) {
                    std::swap(heap_v[i], heap_v[p]);
                    std::swap(heap_id[i], heap_id[p]);
                    i = p;
                } else {
                    break;
                }
            }
        }
    }
    // emit the heap in descending logit order (ties: the lower token id first, torch.topk's order)
    for (int c = 0; c < n; ++c) {
        int best = -1;
        for (int i = 0; i < n; ++i) {
            if (heap_id[i] < 0) continue;
            if (best < 0 || heap_v[i] > heap_v[best] || (heap_v[i] == heap_v[best] && heap_id[i] < heap_id[best])) best = i;
        }
        ids_out[c] = heap_id[best];
        lp_out[c] = (float) ((double) heap_v[best] - log_z);
        heap_id[best] = -1;
    }
    for (int c = n; c < K; ++c) {
        ids_out[c] = cfg.mask_token;
        lp_out[c] = -60.0f;
    }
    float mass = 0.0f;
    for (int c = 0; c < n; ++c) mass += std::exp(lp_out[c]);
    *none_out = std::log(std::max(1.0f - mass, cfg.none_floor));
}

// ---------------------------------------------------------------------------------------------------------- pack

void solospec_dequant_q8_0(const uint8_t* src, int64_t n, float* dst) {
    constexpr int64_t kBlock = 32;
    const int64_t blocks = (n + kBlock - 1) / kBlock;
    for (int64_t b = 0; b < blocks; ++b) {
        const uint8_t* codes = src + b * (kBlock + 2);
        const float scale = of_f16_bits((uint16_t) (codes[0] | (codes[1] << 8)));
        const int64_t m = std::min(kBlock, n - b * kBlock);
        for (int64_t i = 0; i < m; ++i) dst[b * kBlock + i] = ((float) codes[2 + i] - 128.0f) * scale;
    }
}

const std::string* SspkPack::cfg(const char* key) const {
    for (const auto& kv : cfg_) {
        if (kv.first == key) return &kv.second;
    }
    return nullptr;
}

int SspkPack::cfg_int(const char* key, int fallback) const {
    const std::string* v = cfg(key);
    return v != nullptr ? std::atoi(v->c_str()) : fallback;
}

float SspkPack::cfg_float(const char* key, float fallback) const {
    const std::string* v = cfg(key);
    return v != nullptr ? (float) std::atof(v->c_str()) : fallback;
}

const SspkTensor* SspkPack::tensor(const char* name) const {
    for (const auto& t : tensors_) {
        if (t.name == name) return &t;
    }
    return nullptr;
}

bool SspkPack::load(const std::string& path, std::string& err) {
    // a failed load leaves nothing behind: the index parse fills tensors_ before any data read can fail, and a
    // half-loaded pack (tensors_ set, blobs_ empty) turns later tensor()/data()/gather_* calls into out-of-bounds
    // reads. The inert default state is the only thing a false return may leave.
    if (!load_impl(path, err)) {
        tensors_.clear();
        blobs_.clear();
        cfg_.clear();
        lora_.clear();
        head_.reset();
        config = SolospecConfig{};
        lora_rank_ = 0;
        lora_alpha_ = 0;
        return false;
    }
    return true;
}

bool SspkPack::load_impl(const std::string& path, std::string& err) {
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (f == nullptr) {
        err = "solospec: cannot open " + path;
        return false;
    }
    struct Closer {
        std::FILE* f;
        ~Closer() { std::fclose(f); }
    } closer{f};
    uint32_t hdr[3];
    if (std::fread(hdr, 4, 3, f) != 3 || std::memcmp(hdr, "SSPK", 4) != 0 || hdr[1] != 1) {
        err = "solospec: " + path + " is not an SSPK v1 pack";
        return false;
    }
    std::string index(hdr[2], ' ');
    if (std::fread(index.data(), 1, hdr[2], f) != hdr[2]) {
        err = "solospec: the pack's index is cut short";
        return false;
    }
    tensors_.clear();
    cfg_.clear();
    for (size_t i = 0; i < index.size();) {
        const size_t j = index.find('\n', i);
        if (j == std::string::npos) break;
        const std::string line = index.substr(i, j - i);
        i = j + 1;
        char a[256], b[64], c[256];
        long long v1, v2, v3, v4;
        if (std::sscanf(line.c_str(), "cfg %63s %255s", b, c) == 2) {
            cfg_.emplace_back(b, c);
        } else if (std::sscanf(line.c_str(), "t %255s %63s %lld %lld %lld %lld", a, b, &v1, &v2, &v3, &v4) == 6) {
            if (v1 < 1 || v1 > (1ll << 40) || v2 < 1 || v2 > (1ll << 40) || v3 < 0 || v4 <= 0 ||
                (uint64_t) v3 + (uint64_t) v4 > (1ull << 40)) {
                err = std::string("solospec: invalid tensor dimensions or offset for ") + a;
                return false;
            }
            SspkTensor t;
            t.name = a;
            t.dtype = b;
            t.rows = v1;
            t.cols = v2;
            t.off = (uint64_t) v3;
            t.bytes = (uint64_t) v4;
            tensors_.push_back(std::move(t));
        }
    }
    // decode every tensor to f32
    blobs_.assign(tensors_.size(), {});
    const long data_off = 12 + (long) hdr[2];
    for (size_t ti = 0; ti < tensors_.size(); ++ti) {
        const SspkTensor& t = tensors_[ti];
        const int64_t n = t.rows * t.cols;
        std::vector<uint8_t> raw((size_t) t.bytes);
        if (std::fseek(f, (long) ((uint64_t) data_off + t.off), SEEK_SET) != 0 ||
            std::fread(raw.data(), 1, raw.size(), f) != raw.size()) {
            err = "solospec: " + path + " is cut short inside " + t.name;
            return false;
        }
        std::vector<float>& dst = blobs_[ti];
        dst.resize((size_t) n);
        if (t.dtype == "f32") {
            if (t.bytes != (uint64_t) n * 4) {
                err = "solospec: " + t.name + " is not a whole f32 tensor";
                return false;
            }
            std::memcpy(dst.data(), raw.data(), (size_t) n * 4);
        } else if (t.dtype == "bf16") {
            if (t.bytes != (uint64_t) n * 2) {
                err = "solospec: " + t.name + " is not a whole bf16 tensor";
                return false;
            }
            for (int64_t i = 0; i < n; ++i) {
                uint16_t h16;
                std::memcpy(&h16, raw.data() + i * 2, 2);
                dst[(size_t) i] = of_bf16_bits(h16);
            }
        } else if (t.dtype == "q8_0") {
            solospec_dequant_q8_0(raw.data(), n, dst.data());
        } else {
            err = "solospec: tensor " + t.name + " has an unsupported dtype " + t.dtype;
            return false;
        }
    }
    // config
    config.hidden = cfg_int("hidden", 0);
    config.depth = cfg_int("depth", SolospecConfig::kDepth);
    config.k = cfg_int("k", SolospecConfig::kK);
    config.rank = cfg_int("rank", 256);
    config.hid = cfg_int("hid", 512);
    config.mh = cfg_int("mh", 32);
    config.vocab = cfg_int("vocab", 0);
    config.mask_token = (int32_t) cfg_int("mask_token", -1);
    config.gate_depth = cfg_int("gate_depth", 16);
    config.none_floor = cfg_float("none_floor", 1e-7f);
    config.rms_eps = cfg_float("rms_eps", 1e-6f);
    config.ln_eps = cfg_float("ln_eps", 1e-5f);
    lora_rank_ = cfg_int("lora_rank", 0);
    lora_alpha_ = cfg_int("lora_alpha", 0);
    if (config.hidden <= 0 || config.hidden > SolospecConfig::kMaxHidden || config.depth < 1 ||
        config.depth > SolospecConfig::kDepth || config.k < 1 || config.k > SolospecConfig::kK ||
        config.rank < 1 || config.rank > SolospecConfig::kMaxRank || config.hid < 1 ||
        config.hid > SolospecConfig::kMaxHid || config.mh < 1 || config.mh > SolospecConfig::kMaxHid ||
        config.vocab <= 0 || config.mask_token < 0 || config.mask_token >= config.vocab) {
        err = "solospec: " + path + " carries an unsupported head shape (hidden/depth/k/rank/hid/mh/vocab/mask)";
        return false;
    }
    // the head, checked against the shapes the pack declares
    const int D = config.depth, K = config.k, S = SolospecConfig::kSlots, R = config.rank;
    const int H = config.hidden, MH = config.mh, HID = config.hid;
    auto need = [&](const char* name, int64_t rows, int64_t cols) -> const std::vector<float>* {
        const SspkTensor* t = tensor(name);
        if (t == nullptr || t->rows != rows || t->cols != cols) {
            err = std::string("solospec: pack tensor ") + name + " is missing or of the wrong shape";
            return nullptr;
        }
        return &data(*t);
    };
    auto take = [&](std::vector<float>& dst, const char* name, int64_t rows, int64_t cols) -> bool {
        const std::vector<float>* p = need(name, rows, cols);
        if (p == nullptr) return false;
        dst = *p;
        return true;
    };
    SolospecHead h;
    if (!take(h.T, "T", D * S, K)) return false;
    if (!take(h.log_a, "log_a", D, 1)) return false;
    if (!take(h.bn, "bn", D, 1)) return false;
    if (!take(h.eq, "eq", D, 1)) return false;
    if (!take(h.g, "g", D, R)) return false;
    if (!take(h.gh, "gh", D, R)) return false;
    if (!take(h.M, "M", R, R)) return false;
    if (!take(h.Wh, "Wh", R, H)) return false;
    if (!take(h.Wm, "Wm", MH, H)) return false;
    if (!take(h.cross, "cross", 1, 2 * S)) return false;
    if (!take(h.ln_h, "ln_h", R, 1)) return false;
    if (!take(h.ln_h_b, "ln_h_b", R, 1)) return false;
    if (!take(h.mlp1_w, "mlp1_w", HID, SolospecConfig::kFeatures)) return false;
    if (!take(h.mlp1_b, "mlp1_b", HID, 1)) return false;
    if (!take(h.mlp2_w, "mlp2_w", SolospecConfig::kMlpOut, HID)) return false;
    if (!take(h.mlp2_b, "mlp2_b", SolospecConfig::kMlpOut, 1)) return false;
    // the pre-projected vocabulary tables the scorer reads rows out of (validated once here, gathered later)
    if (need("ss_unary", config.vocab, 1) == nullptr) return false;
    if (need("ss_child", config.vocab, R) == nullptr) return false;
    if (need("ss_parent", config.vocab, R) == nullptr) return false;
    // optional side tensors (a canvas backend reads Wu/Wv/w_tok/ln_u; the scorer does not)
    if (tensor("Wu") != nullptr && !take(h.Wu, "Wu", R, H)) return false;
    if (tensor("Wv") != nullptr && !take(h.Wv, "Wv", R, H)) return false;
    if (tensor("w_tok") != nullptr && !take(h.w_tok, "w_tok", 1, H)) return false;
    if (tensor("ln_u") != nullptr && !take(h.ln_u, "ln_u", R, 1)) return false;
    head_ = std::make_unique<SolospecHead>(std::move(h));
    // the LoRA sidecar (canvas backends only): lora.<layer>.<proj>.A / .B, layers numbered from 0 until a gap
    if (lora_rank_ > 0) {
        for (int layer = 0;; ++layer) {
            bool any = false;
            for (const char* proj : {"q", "k", "v", "o"}) {
                char na[64], nb[64];
                std::snprintf(na, sizeof na, "lora.%d.%s.A", layer, proj);
                std::snprintf(nb, sizeof nb, "lora.%d.%s.B", layer, proj);
                if (tensor(na) == nullptr || tensor(nb) == nullptr) continue;
                LoraLayer l;
                l.proj = proj;
                l.layer = layer;
                if (!take(l.a, na, lora_rank_, H)) return false;
                if (!take(l.b, nb, H, lora_rank_)) return false;
                lora_.push_back(std::move(l));
                any = true;
            }
            if (!any) break;
        }
    }
    return true;
}

void SspkPack::gather_child(const int32_t* ids, int n, float* out) const {
    const SspkTensor* t = tensor("ss_child");
    if (t == nullptr || n <= 0) return;
    const std::vector<float>& src = data(*t);
    const int R = config.rank;
    for (int i = 0; i < n; ++i) {
        std::memcpy(out + (size_t) i * (size_t) R, src.data() + (size_t) ids[i] * (size_t) R, (size_t) R * sizeof(float));
    }
}

void SspkPack::gather_parent(const int32_t* ids, int n, float* out) const {
    const SspkTensor* t = tensor("ss_parent");
    if (t == nullptr || n <= 0) return;
    const std::vector<float>& src = data(*t);
    const int R = config.rank;
    for (int i = 0; i < n; ++i) {
        std::memcpy(out + (size_t) i * (size_t) R, src.data() + (size_t) ids[i] * (size_t) R, (size_t) R * sizeof(float));
    }
}

void SspkPack::gather_unary(const int32_t* ids, int n, float* out) const {
    const SspkTensor* t = tensor("ss_unary");
    if (t == nullptr || n <= 0) return;
    const std::vector<float>& src = data(*t);
    for (int i = 0; i < n; ++i) out[i] = src[(size_t) ids[i]];
}

// ----------------------------------------------------------------------------------------------------- the drafter

SolospecDrafter::SolospecDrafter() = default;
SolospecDrafter::~SolospecDrafter() = default;

SolospecHead SolospecDrafter::raw_head(int depth, int k, int rank, int hid, int mh, int hidden) {
    SolospecHead h;
    h.T.assign((size_t) depth * 21 * (size_t) k, 0.0f);
    h.log_a.assign((size_t) depth, 0.0f);
    h.bn.assign((size_t) depth, 0.0f);
    h.eq.assign((size_t) depth, 0.0f);
    h.g.assign((size_t) depth * (size_t) rank, 0.0f);
    h.gh.assign((size_t) depth * (size_t) rank, 0.0f);
    h.M.assign((size_t) rank * (size_t) rank, 0.0f);
    h.Wh.assign((size_t) rank * (size_t) hidden, 0.0f);
    h.Wm.assign((size_t) mh * (size_t) hidden, 0.0f);
    h.cross.assign(42, 0.0f);
    h.ln_h.assign((size_t) rank, 1.0f);
    h.ln_h_b.assign((size_t) rank, 0.0f);
    h.mlp1_w.assign((size_t) hid * (size_t) SolospecConfig::kFeatures, 0.0f);
    h.mlp1_b.assign((size_t) hid, 0.0f);
    h.mlp2_w.assign((size_t) SolospecConfig::kMlpOut * (size_t) hid, 0.0f);
    h.mlp2_b.assign(SolospecConfig::kMlpOut, 0.0f);
    return h;
}

bool SolospecDrafter::load(const std::string& pack_path, int depth, int32_t mask_token, std::string& err) {
    cfg_ = SolospecConfig{};
    cfg_.depth = std::clamp(depth, 1, SolospecConfig::kDepth);
    cfg_.mask_token = mask_token;
    cfg_.k = SolospecDrafter::kMaxSourceK;
    cfg_.rank = 4;
    cfg_.hid = 4;
    cfg_.mh = 2;
    cfg_.hidden = 1;
    cfg_.vocab = 1;
    cfg_.gate_depth = cfg_.depth;
    if (pack_path.empty()) {   // no pack: the raw log-p scorer (best-first over the source's own probabilities)
        head_ = std::make_unique<SolospecHead>(raw_head(cfg_.depth, cfg_.k, cfg_.rank, cfg_.hid, cfg_.mh, cfg_.hidden));
        tree_ = std::make_unique<SolospecTree>(cfg_, *head_);
        reset();
        return true;
    }
    pack_ = std::make_unique<SspkPack>();
    if (!pack_->load(pack_path, err)) {
        pack_.reset();
        head_.reset();
        tree_.reset();
        return false;   // the caller asked for this pack: a broken one is an error, not a fallback
    }
    // the pack's scorer takes over: its depth caps at the caller's, its k at the source's
    cfg_ = pack_->config;
    cfg_.depth = std::min(cfg_.depth, std::clamp(depth, 1, SolospecConfig::kDepth));
    cfg_.k = std::min(cfg_.k, SolospecDrafter::kMaxSourceK);
    cfg_.width = cfg_.depth;
    head_ = std::make_unique<SolospecHead>(pack_->head() != nullptr ? *pack_->head() : raw_head(cfg_.depth, cfg_.k, cfg_.rank, cfg_.hid, cfg_.mh, cfg_.hidden));
    tree_ = std::make_unique<SolospecTree>(cfg_, *head_);
    reset();
    return true;
}

void SolospecDrafter::set_mode(Mode m) {
    mode_ = m;
}

void SolospecDrafter::reset() {
    stats_ = SolospecStats{};
    tree_live_ = false;
    if (tree_ != nullptr) tree_->begin(cfg_.mask_token);
}

void SolospecDrafter::shift_tree(int committed, int32_t bonus) {
    if (tree_ == nullptr) return;
    tree_->shift(committed, bonus);
}

void SolospecDrafter::note_round(int proposed, int accepted, int emitted, int carried) {
    stats_.rounds += 1;
    stats_.proposed += proposed;
    stats_.accepted += accepted;
    stats_.emitted += emitted;
    stats_.carries += carried;
}

bool SolospecDrafter::draft_tree(int depth, int32_t root, const int32_t* toks, const float* ps, int k, int max_nodes,
                                 TreePlan& plan, int32_t* drafts, float* probs, int* n_drafts, std::string& err) {
    if (tree_ == nullptr || head_ == nullptr) {
        err = "solospec: the drafter is not loaded";
        return false;
    }
    const int D = std::clamp(depth, 0, cfg_.depth);
    const int K = std::clamp(k, 0, std::min(cfg_.k, kMaxSourceK));
    const int KC = cfg_.k;
    // the MTP re-drafts every depth from the anchor each round, so the lattice rebuilds (the shift bookkeeping
    // matters to the canvas port, which carries rows the source did not re-draft)
    tree_->begin(root);
    for (int d = 0; d < D; ++d) {
        std::vector<int32_t> ids((size_t) KC, cfg_.mask_token);
        std::vector<float> lp((size_t) KC, -60.0f);
        for (int c = 0; c < K; ++c) {
            ids[(size_t) c] = toks[(size_t) d * (size_t) k + (size_t) c];
            lp[(size_t) c] = std::log(std::max(ps[(size_t) d * (size_t) k + (size_t) c], 1e-9f));
        }
        tree_->set_row(d, ids.data(), lp.data(), nullptr, 1);
    }
    // the projection rows the scorer reads: gathered from the pack's tables, zeros without one
    const int S = SolospecConfig::kSlots;
    const int R = cfg_.rank;
    const size_t n_child = (size_t) D * (size_t) KC;
    const size_t n_parent = (size_t) D * (size_t) S;
    std::vector<float> child(n_child * (size_t) R, 0.0f);
    std::vector<float> parent(n_parent * (size_t) R, 0.0f);
    std::vector<float> unary(n_child, 0.0f);
    if (pack_ != nullptr && D > 0) {
        // the parent tokens: slot s of row d is the previous row's candidate s; slot K is the root; row 0 is the root
        std::vector<int32_t> parent_ids(n_parent, root);
        for (int d = 1; d < D; ++d) {
            for (int s = 0; s < S - 1; ++s) parent_ids[(size_t) d * (size_t) S + (size_t) s] =
                toks[(size_t) (d - 1) * (size_t) k + (size_t) s];
        }
        std::vector<int32_t> child_ids(n_child);
        for (int d = 0; d < D; ++d) {
            for (int c = 0; c < KC; ++c) child_ids[(size_t) d * (size_t) KC + (size_t) c] = c < K ? toks[(size_t) d * (size_t) k + (size_t) c] : cfg_.mask_token;
        }
        pack_->gather_child(child_ids.data(), (int) n_child, child.data());
        pack_->gather_parent(parent_ids.data(), (int) n_parent, parent.data());
        pack_->gather_unary(child_ids.data(), (int) n_child, unary.data());
    }
    SolospecRows rows;
    rows.root = root;
    if (D > 0) {
        rows.child = child.data();
        rows.parent_u = parent.data();
        rows.unary_tok = unary.data();
    }
    const int real = tree_->build(rows);
    stats_.tree_nodes += real;
    // the verify plan: the best-first prefix (the optimal one), clipped to the engine's window tree
    const int n = std::min(real, std::max(1, max_nodes));
    plan = TreePlan{};
    plan.T = n;
    plan.tok[0] = root;
    plan.parent[0] = -1;
    plan.depth[0] = 0;
    plan.anc_mask[0] = 0u;
    plan.reach[0] = 1.0f;
    for (int u = 1; u < n; ++u) {
        plan.tok[u] = tree_->tok(u);
        plan.parent[u] = tree_->parent(u);
        plan.depth[u] = tree_->depth(u);
        plan.anc_mask[u] = plan.anc_mask[(size_t) plan.parent[u]] | (1u << (unsigned) plan.parent[u]);
        plan.reach[u] = tree_->reach(u);
    }
    // the linear fallback echoes the source's own picks
    if (n_drafts != nullptr) *n_drafts = D;
    if (drafts != nullptr && probs != nullptr) {
        for (int d = 0; d < D; ++d) {
            drafts[d] = toks[(size_t) d * (size_t) k];
            probs[d] = ps[(size_t) d * (size_t) k];
        }
    }
    return true;
}

}  // namespace strata::spec
