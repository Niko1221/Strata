// SPDX-License-Identifier: MIT
// qwen4_xe2_w3_gdn.dp.cpp - Wave-3 Intel Arc Pro B70 Gated DeltaNet (`xe2_gdn`) decode + prefill adapter for Qwen4-35B-A3B.
#include "strata/xe2/xe2_gdn_api.hpp"
#include "strata/kernels/qwen4_xe2_w3.hpp"
#include "strata/sycl_queue.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace strata::kernels {
namespace {

using namespace strata::xe2;

struct GdnW3Context {
    sycl::queue* q = nullptr;
    sycl::queue* pf_q = nullptr;
    bool ready = false;
    int n_layers = 0;
    int hk = 0, hv = 0, dv = 0, max_t = 0;
    GdnShape shape{};

    std::vector<uint8_t*> d_states;
    uint8_t** d_states_ptr = nullptr;
    std::vector<float*> d_taps;
    std::vector<float*> d_gain;
    std::vector<const float*> d_bias;
    std::vector<const float*> d_norm_w;
    float* d_ab = nullptr;

    float* synced_ss = nullptr;
    int64_t synced_ord0 = 0;
    uint64_t synced_floats = 0;
    int64_t synced_pos = -1;
    bool decode_dirty = false;

    uint8_t* d_pf_state = nullptr;
    size_t d_pf_state_bytes = 0;
    uint8_t* d_pf_work = nullptr;
    size_t d_pf_work_bytes = 0;
    float* d_pf_out = nullptr;
    size_t d_pf_out_elems = 0;
    std::unordered_map<const float*, float*> pf_taps_cache;
    std::unordered_map<const float*, float*> pf_gain_cache;

    void release_decode() {
        if (!q) return;
        for (auto* p : d_states) if (p) sycl::free(p, *q);
        d_states.clear();
        if (d_states_ptr) { sycl::free(d_states_ptr, *q); d_states_ptr = nullptr; }
        for (auto* p : d_taps) if (p) sycl::free(p, *q);
        d_taps.clear();
        for (auto* p : d_gain) if (p) sycl::free(p, *q);
        d_gain.clear();
        d_bias.clear();
        d_norm_w.clear();
        if (d_ab) { sycl::free(d_ab, *q); d_ab = nullptr; }
        ready = false;
        n_layers = hk = hv = dv = max_t = 0;
        synced_ss = nullptr; synced_pos = -1; decode_dirty = false;
        q = nullptr;
    }

    void release_prefill() {
        if (!pf_q) return;
        if (d_pf_state) { sycl::free(d_pf_state, *pf_q); d_pf_state = nullptr; }
        if (d_pf_work) { sycl::free(d_pf_work, *pf_q); d_pf_work = nullptr; }
        if (d_pf_out) { sycl::free(d_pf_out, *pf_q); d_pf_out = nullptr; }
        for (auto& kv : pf_taps_cache) if (kv.second) sycl::free(kv.second, *pf_q);
        pf_taps_cache.clear();
        for (auto& kv : pf_gain_cache) if (kv.second) sycl::free(kv.second, *pf_q);
        pf_gain_cache.clear();
        d_pf_state_bytes = d_pf_work_bytes = d_pf_out_elems = 0;
        pf_q = nullptr;
    }

    void release() {
        release_decode();
        release_prefill();
    }
};

std::mutex g_gdn_mu;
GdnW3Context g_gdn;
std::atomic<uint64_t> g_w3_gdn_dec_hits{0};
std::atomic<uint64_t> g_w3_gdn_pf_hits{0};
std::atomic<uint64_t> g_w3_gdn_commit_hits{0};

struct GdnPackFromFlatKernel {
    const float* state_flat;
    const float* conv_flat;
    uint8_t* state_ring;
    GdnShape s;
    void operator()(sycl::nd_item<1> it) const {
        const size_t idx = it.get_global_id(0);
        const int Hv = s.Hv, Dv = s.Dv, C = s.C;
        const size_t n_state = (size_t) Hv * 128 * (size_t) Dv;
        if (idx < n_state) {
            const int h = (int) (idx / (128u * (size_t) Dv));
            const int rem = (int) (idx % (128u * (size_t) Dv));
            const int k = rem / Dv;
            const int col = rem % Dv;
            const int cb = col / 8, j = col % 8, c = k / 16, r = k % 16;
            const float v = state_flat[((size_t) k * Hv + h) * Dv + col];
            float* blk = reinterpret_cast<float*>(state_ring + gdn_block_bytes(s) * ((size_t) h * gdn_blocks(s) + cb));
            blk[(c * 8 + j) * 16 + r] = v;
        }
        if (idx < (size_t) C) {
            float* rows = reinterpret_cast<float*>(state_ring + gdn_rows_at(s));
            rows[(size_t) 29 * C + idx] = conv_flat[idx * 3 + 0];
            rows[(size_t) 30 * C + idx] = conv_flat[idx * 3 + 1];
            rows[(size_t) 31 * C + idx] = conv_flat[idx * 3 + 2];
        }
        const size_t n_cnt = (size_t) (Hv * Dv + 4095) / 4096 * 16;
        if (idx < n_cnt) {
            reinterpret_cast<uint32_t*>(state_ring + gdn_count_at(s))[idx] = 0u;
        }
    }
};

struct GdnUnpackToFlatKernel {
    const uint8_t* state_ring;
    float* state_flat;
    float* conv_flat;
    GdnShape s;
    int pos;
    void operator()(sycl::nd_item<1> it) const {
        const size_t idx = it.get_global_id(0);
        const int Hv = s.Hv, Dv = s.Dv, C = s.C;
        const size_t n_state = (size_t) Hv * 128 * (size_t) Dv;
        if (idx < n_state) {
            const int h = (int) (idx / (128u * (size_t) Dv));
            const int rem = (int) (idx % (128u * (size_t) Dv));
            const int k = rem / Dv;
            const int col = rem % Dv;
            const int cb = col / 8, j = col % 8, c = k / 16, r = k % 16;
            const float* blk = reinterpret_cast<const float*>(state_ring + gdn_block_bytes(s) * ((size_t) h * gdn_blocks(s) + cb));
            state_flat[((size_t) k * Hv + h) * Dv + col] = blk[(c * 8 + j) * 16 + r];
        }
        if (idx < (size_t) C) {
            const float* rows = reinterpret_cast<const float*>(state_ring + gdn_rows_at(s));
            const int r0 = (pos - 3) & (kGdnRing - 1);
            const int r1 = (pos - 2) & (kGdnRing - 1);
            const int r2 = (pos - 1) & (kGdnRing - 1);
            conv_flat[idx * 3 + 0] = rows[(size_t) r0 * C + idx];
            conv_flat[idx * 3 + 1] = rows[(size_t) r1 * C + idx];
            conv_flat[idx * 3 + 2] = rows[(size_t) r2 * C + idx];
        }
    }
};

struct GdnAbRawKernel {
    const float* x;
    const uint16_t* wa;
    const uint16_t* wb;
    float* ab_out;
    int n_embd;
    int Hv;
    int n_tok;
    void operator()(sycl::nd_item<1> it) const {
        const int row = (int) it.get_group(0);
        const int lane = (int) it.get_local_id(0);
        if (row >= 2 * Hv) return;
        const bool is_b = row >= Hv;
        const int r = is_b ? row - Hv : row;
        const uint16_t* w = (is_b ? wb : wa) + (size_t) r * n_embd;
        float acc[16];
        for (int t = 0; t < n_tok; ++t) acc[t] = 0.0f;
        for (int j = lane; j < n_embd; j += 32) {
            const float wf = sycl::bit_cast<float>((uint32_t) w[j] << 16);
            for (int t = 0; t < n_tok; ++t)
                acc[t] = sycl::fma(wf, x[(size_t) t * n_embd + j], acc[t]);
        }
        auto sg = it.get_sub_group();
        for (int t = 0; t < n_tok; ++t) {
            const float sum = sycl::reduce_over_group(sg, acc[t], sycl::plus<float>());
            if (lane == 0) ab_out[(size_t) t * (2 * Hv) + row] = sum;
        }
    }
};

struct GdnShiftConv1Kernel {
    uint8_t* state_ring;
    GdnShape s;
    void operator()(sycl::nd_item<1> it) const {
        const int ch = (int) it.get_global_id(0);
        if (ch >= s.C) return;
        float* rows = reinterpret_cast<float*>(state_ring + gdn_rows_at(s));
        const float r30 = rows[(size_t) 30 * s.C + ch];
        const float r31 = rows[(size_t) 31 * s.C + ch];
        const float r0  = rows[ch];
        rows[(size_t) 29 * s.C + ch] = r30;
        rows[(size_t) 30 * s.C + ch] = r31;
        rows[(size_t) 31 * s.C + ch] = r0;
    }
};

struct GdnCommitSAllKernel {
    uint8_t* const* states;
    const int32_t* commit_dev;
    GdnShape s;
    int n_layers;
    void operator()(sycl::nd_item<1> it) const {
        const int keep = commit_dev[0];
        if (keep <= 0) return;
        const int blk_id = (int) it.get_group(0);
        const int k = (int) it.get_local_id(0);
        const int blocks_per_h = gdn_blocks(s);
        const int blocks_per_l = s.Hv * blocks_per_h;
        const int gi = blk_id / blocks_per_l;
        if (gi >= n_layers) return;
        const int rem = blk_id % blocks_per_l;
        const int h = rem / blocks_per_h;
        const int cb = rem % blocks_per_h;
        const int kh = h % s.Hk;
        uint8_t* st = states[gi];
        uint8_t* blk_b = st + gdn_block_bytes(s) * ((size_t) h * blocks_per_h + cb);
        float* blk = reinterpret_cast<float*>(blk_b);
        const float* d0 = reinterpret_cast<const float*>(blk_b + 4096);
        const float* alphas = reinterpret_cast<const float*>(st + gdn_alpha_at(s)) + (size_t) h * kGdnRing;
        const float* keys = reinterpret_cast<const float*>(st + gdn_keys_at(s)) + (size_t) kh * kGdnRing * 128;
        const int c = k / 16, r = k % 16;
        float sv[8];
        for (int j = 0; j < 8; ++j) sv[j] = blk[(c * 8 + j) * 16 + r];
        for (int t = 0; t < keep; ++t) {
            const float alpha = alphas[t];
            const float kv = keys[(size_t) t * 128 + k];
            const float* dt = d0 + (size_t) t * 8;
            for (int j = 0; j < 8; ++j) sv[j] = sycl::fma(kv, dt[j], sv[j] * alpha);
        }
        for (int j = 0; j < 8; ++j) blk[(c * 8 + j) * 16 + r] = sv[j];
    }
};

struct GdnCommitConvAllKernel {
    uint8_t* const* states;
    const int32_t* commit_dev;
    GdnShape s;
    int n_layers;
    void operator()(sycl::nd_item<1> it) const {
        const int keep = commit_dev[0];
        if (keep <= 0) return;
        const size_t idx = it.get_global_id(0);
        const size_t total = (size_t) n_layers * (size_t) s.C;
        if (idx >= total) return;
        const int gi = (int) (idx / (size_t) s.C);
        const int ch = (int) (idx % (size_t) s.C);
        float* rows = reinterpret_cast<float*>(states[gi] + gdn_rows_at(s));
        const float h0 = rows[(size_t) 29 * s.C + ch];
        const float h1 = rows[(size_t) 30 * s.C + ch];
        const float h2 = rows[(size_t) 31 * s.C + ch];
        auto pick = [&](int p) -> float {
            if (p == 0) return h0;
            if (p == 1) return h1;
            if (p == 2) return h2;
            return rows[(size_t) (p - 3) * s.C + ch];
        };
        const float n0 = pick(keep + 0);
        const float n1 = pick(keep + 1);
        const float n2 = pick(keep + 2);
        rows[(size_t) 29 * s.C + ch] = n0;
        rows[(size_t) 30 * s.C + ch] = n1;
        rows[(size_t) 31 * s.C + ch] = n2;
    }
};

struct F32ToF16StridedKernel {
    const float* src;
    uint16_t* dst;
    int T;
    int D;
    int ld_y;
    void operator()(sycl::nd_item<1> it) const {
        const size_t idx = it.get_global_id(0);
        const size_t total = (size_t) T * (size_t) D;
        if (idx >= total) return;
        const int t = (int) (idx / (size_t) D);
        const int d = (int) (idx % (size_t) D);
        const sycl::half h(src[idx]);
        uint16_t bits;
        std::memcpy(&bits, &h, 2);
        dst[(size_t) t * ld_y + d] = bits;
    }
};

float* upload_taps_transposed(sycl::queue& q, const float* dev_conv_w, int C) {
    std::vector<float> hraw((size_t) C * 4);
    q.memcpy(hraw.data(), dev_conv_w, hraw.size() * 4).wait();
    std::vector<float> htaps = gdn_taps(hraw.data(), C);
    float* dt = sycl::aligned_alloc_device<float>(64, htaps.size(), q);
    if (!dt) return nullptr;
    q.memcpy(dt, htaps.data(), htaps.size() * 4).wait();
    return dt;
}

float* upload_negated_gain(sycl::queue& q, const float* dev_ssm_a, int Hv) {
    std::vector<float> ha((size_t) Hv);
    q.memcpy(ha.data(), dev_ssm_a, (size_t) Hv * 4).wait();
    for (float& v : ha) v = -v;
    float* dg = sycl::aligned_alloc_device<float>(64, (size_t) Hv, q);
    if (!dg) return nullptr;
    q.memcpy(dg, ha.data(), (size_t) Hv * 4).wait();
    return dg;
}

}  // namespace

void qwen4_xe2_w3_gdn_release_internal() noexcept {
    std::lock_guard<std::mutex> lk(g_gdn_mu);
    g_gdn.release();
}

void qwen4_xe2_w3_gdn_get_counts(uint64_t& dec_hits, uint64_t& pf_hits, uint64_t& commit_hits) noexcept {
    dec_hits = g_w3_gdn_dec_hits.load(std::memory_order_relaxed);
    pf_hits = g_w3_gdn_pf_hits.load(std::memory_order_relaxed);
    commit_hits = g_w3_gdn_commit_hits.load(std::memory_order_relaxed);
}

void qwen4_xe2_w3_gdn_invalidate() noexcept {
    std::lock_guard<std::mutex> lk(g_gdn_mu);
    g_gdn.synced_pos = -1;
    g_gdn.decode_dirty = false;
}

bool qwen4_xe2_w3_prewarm_gdn(int n_gdn_layers, int Hk, int Hv, int Dv, int max_t,
                              const Qwen4W3GdnLayerDesc* layers, void* stream) noexcept {
    if (!qwen4_xe2_w3_gdn_decode_enabled(stream)) return false;
    if (!layers || n_gdn_layers <= 0 || Hk <= 0 || Hv < Hk || (Hv % Hk) != 0 ||
        (Dv != 64 && Dv != 128 && Dv != 256) || max_t < 1 || max_t > kGdnMaxStep)
        return false;

    std::lock_guard<std::mutex> lk(g_gdn_mu);
    try {
        sycl::queue* q = strata::q_of(stream);
        if (g_gdn.ready && g_gdn.q == q && g_gdn.n_layers == n_gdn_layers &&
            g_gdn.hk == Hk && g_gdn.hv == Hv && g_gdn.dv == Dv && g_gdn.max_t >= max_t)
            return true;

        g_gdn.release_decode();
        g_gdn.q = q;
        const GdnShape s = gdn_fused(Hk, Hv, Dv, 1);
        const size_t sb = gdn_state_bytes(s);
        g_gdn.shape = s;
        g_gdn.n_layers = n_gdn_layers;
        g_gdn.hk = Hk;
        g_gdn.hv = Hv;
        g_gdn.dv = Dv;
        g_gdn.max_t = max_t;
        g_gdn.d_states.resize((size_t) n_gdn_layers, nullptr);
        g_gdn.d_taps.resize((size_t) n_gdn_layers, nullptr);
        g_gdn.d_gain.resize((size_t) n_gdn_layers, nullptr);
        g_gdn.d_bias.resize((size_t) n_gdn_layers, nullptr);
        g_gdn.d_norm_w.resize((size_t) n_gdn_layers, nullptr);

        for (int gi = 0; gi < n_gdn_layers; ++gi) {
            if (!layers[gi].conv_w || !layers[gi].ssm_a || !layers[gi].dt_bias || !layers[gi].norm_w) {
                g_gdn.release_decode();
                return false;
            }
            g_gdn.d_states[(size_t) gi] = sycl::aligned_alloc_device<uint8_t>(64, sb, *q);
            g_gdn.d_taps[(size_t) gi] = upload_taps_transposed(*q, layers[gi].conv_w, s.C);
            g_gdn.d_gain[(size_t) gi] = upload_negated_gain(*q, layers[gi].ssm_a, Hv);
            g_gdn.d_bias[(size_t) gi] = layers[gi].dt_bias;
            g_gdn.d_norm_w[(size_t) gi] = layers[gi].norm_w;
            if (!g_gdn.d_states[(size_t) gi] || !g_gdn.d_taps[(size_t) gi] || !g_gdn.d_gain[(size_t) gi]) {
                g_gdn.release_decode();
                return false;
            }
            q->memset(g_gdn.d_states[(size_t) gi], 0, sb);
        }
        g_gdn.d_states_ptr = sycl::aligned_alloc_device<uint8_t*>(64, (size_t) n_gdn_layers, *q);
        g_gdn.d_ab = sycl::aligned_alloc_device<float>(64, (size_t) max_t * (size_t) (2 * Hv), *q);
        if (!g_gdn.d_states_ptr || !g_gdn.d_ab) {
            g_gdn.release_decode();
            return false;
        }
        q->memcpy(g_gdn.d_states_ptr, g_gdn.d_states.data(), (size_t) n_gdn_layers * sizeof(uint8_t*)).wait();
        g_gdn.ready = true;
        std::fprintf(stderr, "strata xe2-w3: prewarmed 1-launch fused GDN decode for %d layers (%.1f MiB ring states)\n",
                     n_gdn_layers, (double) n_gdn_layers * (double) sb / 1048576.0);
        return true;
    } catch (...) {
        g_gdn.release_decode();
        return false;
    }
}

void qwen4_xe2_w3_gdn_ensure_synced(float* ss_gdn_state, int64_t gdn_ord0, uint64_t gdn_floats,
                                    int64_t pos0, void* stream) noexcept {
    if (!ss_gdn_state || !stream) return;
    std::lock_guard<std::mutex> lk(g_gdn_mu);
    if (!g_gdn.ready || !g_gdn.q || g_gdn.q != strata::q_of(stream)) return;
    if (g_gdn.synced_ss == ss_gdn_state && g_gdn.synced_ord0 == gdn_ord0 && g_gdn.synced_pos == pos0) return;
    try {
        sycl::queue& q = *g_gdn.q;
        const GdnShape s = g_gdn.shape;
        const size_t state_floats = (size_t) 128 * (size_t) s.Hv * (size_t) s.Dv;
        const size_t total = std::max(state_floats, (size_t) s.C);
        const size_t local = 256;
        const size_t global = ((total + local - 1) / local) * local;
        for (int gi = 0; gi < g_gdn.n_layers; ++gi) {
            const float* st_flat = ss_gdn_state + (size_t) (gi - gdn_ord0) * gdn_floats;
            const float* cv_flat = st_flat + state_floats;
            q.parallel_for(sycl::nd_range<1>(global, local),
                           GdnPackFromFlatKernel{st_flat, cv_flat, g_gdn.d_states[(size_t) gi], s});
        }
        g_gdn.synced_ss = ss_gdn_state;
        g_gdn.synced_ord0 = gdn_ord0;
        g_gdn.synced_floats = gdn_floats;
        g_gdn.synced_pos = pos0;
        g_gdn.decode_dirty = false;
    } catch (...) {
    }
}

void qwen4_xe2_w3_gdn_note_commit(int64_t new_pos) noexcept {
    std::lock_guard<std::mutex> lk(g_gdn_mu);
    if (g_gdn.ready) {
        g_gdn.synced_pos = new_pos;
        g_gdn.decode_dirty = true;
    }
}

void qwen4_xe2_w3_gdn_flush_to_flat(float* ss_gdn_state, int64_t gdn_ord0, uint64_t gdn_floats,
                                    void* stream) noexcept {
    if (!ss_gdn_state || !stream) return;
    std::lock_guard<std::mutex> lk(g_gdn_mu);
    if (!g_gdn.ready || !g_gdn.decode_dirty || !g_gdn.q || g_gdn.q != strata::q_of(stream)) return;
    if (g_gdn.synced_ss != ss_gdn_state || g_gdn.synced_ord0 != gdn_ord0) return;
    try {
        sycl::queue& q = *g_gdn.q;
        const GdnShape s = g_gdn.shape;
        const size_t state_floats = (size_t) 128 * (size_t) s.Hv * (size_t) s.Dv;
        const size_t total = std::max(state_floats, (size_t) s.C);
        const size_t local = 256;
        const size_t global = ((total + local - 1) / local) * local;
        for (int gi = 0; gi < g_gdn.n_layers; ++gi) {
            float* st_flat = ss_gdn_state + (size_t) (gi - gdn_ord0) * gdn_floats;
            float* cv_flat = st_flat + state_floats;
            q.parallel_for(sycl::nd_range<1>(global, local),
                           GdnUnpackToFlatKernel{g_gdn.d_states[(size_t) gi], st_flat, cv_flat, s, 0});
        }
        g_gdn.decode_dirty = false;
    } catch (...) {
    }
}

bool qwen4_xe2_w3_try_gdn_decode(int gdn_idx, int n_tok, int n_embd, int Hk, int Hv, int Dv,
                                 const float* xm, const uint16_t* wa_bf16, const uint16_t* wb_bf16,
                                 const float* qkv, const float* z, float eps, bool self_commit,
                                 float* y_scratch, void* xq_out, void* stream) noexcept {
    if (!qwen4_xe2_w3_gdn_decode_enabled(stream)) return false;
    if (!xm || !wa_bf16 || !wb_bf16 || !qkv || !z || !y_scratch || !xq_out) return false;
    if (n_tok < 1 || n_tok > kGdnMaxStep || ((uintptr_t) qkv & 63u) != 0) return false;

    std::lock_guard<std::mutex> lk(g_gdn_mu);
    if (!g_gdn.ready || !g_gdn.q || g_gdn.q != strata::q_of(stream)) return false;
    if (gdn_idx < 0 || gdn_idx >= g_gdn.n_layers || n_tok > g_gdn.max_t ||
        Hk != g_gdn.hk || Hv != g_gdn.hv || Dv != g_gdn.dv)
        return false;

    try {
        sycl::queue& q = *g_gdn.q;
        const GdnShape s = g_gdn.shape;

        q.parallel_for(sycl::nd_range<1>((size_t) (2 * Hv) * 32, 32),
                       GdnAbRawKernel{xm, wa_bf16, wb_bf16, g_gdn.d_ab, n_embd, Hv, n_tok});

        GdnArgs g{};
        g.s = s; g.M = n_tok; g.x = qkv; g.x_tok = s.C;
        g.w = g_gdn.d_taps[(size_t) gdn_idx];
        g.silu = true; g.unit = true; g.eps_unit = eps;
        g.q_scale = 1.0f / std::sqrt((float) kGdnKey); g.k_scale = 1.0f;
        g.a = g_gdn.d_ab; g.a_tok = 2 * Hv; g.a_head = 1;
        g.gain = g_gdn.d_gain[(size_t) gdn_idx]; g.bias = g_gdn.d_bias[(size_t) gdn_idx];
        g.b = g_gdn.d_ab + Hv; g.b_tok = 2 * Hv; g.b_head = 1; g.b_sub = 0; g.beta_scale = 1.0f;
        g.z = z; g.z_tok = Hv * Dv; g.gate_sigmoid = true; g.key_mod = true;
        g.weight = g_gdn.d_norm_w[(size_t) gdn_idx]; g.weight_head = 0; g.eps_norm = eps;
        g.out = y_scratch; g.act = static_cast<uint8_t*>(xq_out);
        g.state = g_gdn.d_states[(size_t) gdn_idx];

        GdnCursor at_fixed{0, 0};
        gdn_step<Act::Q8_0>(q, Out3::Q8_1, g, at_fixed, {}, self_commit ? 0 : 16);

        if (self_commit) {
            const size_t local = 256;
            const size_t global = (((size_t) s.C + local - 1) / local) * local;
            q.parallel_for(sycl::nd_range<1>(global, local),
                           GdnShiftConv1Kernel{g_gdn.d_states[(size_t) gdn_idx], s});
        }
        g_w3_gdn_dec_hits.fetch_add(1, std::memory_order_relaxed);
        return true;
    } catch (...) {
        return false;
    }
}

bool qwen4_xe2_w3_gdn_commit_all(const int32_t* commit_dev, void* stream) noexcept {
    if (!qwen4_xe2_w3_gdn_decode_enabled(stream) || !commit_dev) return false;
    std::lock_guard<std::mutex> lk(g_gdn_mu);
    if (!g_gdn.ready || !g_gdn.q || g_gdn.q != strata::q_of(stream)) return false;
    try {
        sycl::queue& q = *g_gdn.q;
        const GdnShape s = g_gdn.shape;
        const size_t n_blk = (size_t) g_gdn.n_layers * (size_t) s.Hv * (size_t) gdn_blocks(s);
        q.parallel_for(sycl::nd_range<1>(n_blk * 128, 128),
                       GdnCommitSAllKernel{g_gdn.d_states_ptr, commit_dev, s, g_gdn.n_layers});
        const size_t n_conv = (size_t) g_gdn.n_layers * (size_t) s.C;
        const size_t local = 256;
        const size_t global = ((n_conv + local - 1) / local) * local;
        q.parallel_for(sycl::nd_range<1>(global, local),
                       GdnCommitConvAllKernel{g_gdn.d_states_ptr, commit_dev, s, g_gdn.n_layers});
        g_w3_gdn_commit_hits.fetch_add(1, std::memory_order_relaxed);
        return true;
    } catch (...) {
        return false;
    }
}

bool qwen4_xe2_w3_try_gdn_prefill(int gdn_idx, int Hk, int Hv, int Dv, int T,
                                  float* state_flat, float* conv_flat,
                                  const float* qkv, const float* ab, const float* z,
                                  const float* conv_w, const float* dt_bias, const float* ssm_a,
                                  const float* norm_w, uint16_t* y_h, int ld_y, float eps,
                                  void* stream) noexcept {
    (void) gdn_idx;
    if (!qwen4_xe2_w3_gdn_prefill_enabled(stream)) return false;
    if (!state_flat || !conv_flat || !qkv || !ab || !z || !conv_w || !dt_bias || !ssm_a || !norm_w || !y_h)
        return false;
    if (T < 1 || Hk <= 0 || Hv < Hk || (Hv % Hk) != 0 || (Dv != 64 && Dv != 128 && Dv != 256) ||
        ((uintptr_t) qkv & 63u) != 0)
        return false;

    std::lock_guard<std::mutex> lk(g_gdn_mu);
    try {
        sycl::queue& q = *strata::q_of(stream);
        if (g_gdn.pf_q && g_gdn.pf_q != &q) g_gdn.release_prefill();
        g_gdn.pf_q = &q;

        const GdnShape s = gdn_fused(Hk, Hv, Dv, 1);
        const size_t sb = gdn_state_bytes(s);
        if (!g_gdn.d_pf_state || g_gdn.d_pf_state_bytes < sb) {
            if (g_gdn.d_pf_state) sycl::free(g_gdn.d_pf_state, q);
            g_gdn.d_pf_state = sycl::aligned_alloc_device<uint8_t>(64, sb, q);
            if (!g_gdn.d_pf_state) return false;
            g_gdn.d_pf_state_bytes = sb;
        }
        const size_t wb = std::min(gdn_work_bytes(s, T), gdn_work_bytes(s, std::min(T, 512)));
        if (!g_gdn.d_pf_work || g_gdn.d_pf_work_bytes < wb) {
            if (g_gdn.d_pf_work) sycl::free(g_gdn.d_pf_work, q);
            g_gdn.d_pf_work = sycl::aligned_alloc_device<uint8_t>(64, wb, q);
            if (!g_gdn.d_pf_work) return false;
            g_gdn.d_pf_work_bytes = wb;
        }
        const int D = Hv * Dv;
        const size_t out_elems = (size_t) T * (size_t) D;
        if (!g_gdn.d_pf_out || g_gdn.d_pf_out_elems < out_elems) {
            if (g_gdn.d_pf_out) sycl::free(g_gdn.d_pf_out, q);
            g_gdn.d_pf_out = sycl::aligned_alloc_device<float>(64, out_elems, q);
            if (!g_gdn.d_pf_out) return false;
            g_gdn.d_pf_out_elems = out_elems;
        }

        float*& dtaps = g_gdn.pf_taps_cache[conv_w];
        if (!dtaps) {
            dtaps = upload_taps_transposed(q, conv_w, s.C);
            if (!dtaps) return false;
        }
        float*& dgain = g_gdn.pf_gain_cache[ssm_a];
        if (!dgain) {
            dgain = upload_negated_gain(q, ssm_a, Hv);
            if (!dgain) return false;
        }

        const size_t state_floats = (size_t) 128 * (size_t) Hv * (size_t) Dv;
        const size_t pack_total = std::max(state_floats, (size_t) s.C);
        const size_t local = 256;
        const size_t pack_global = ((pack_total + local - 1) / local) * local;
        q.parallel_for(sycl::nd_range<1>(pack_global, local),
                       GdnPackFromFlatKernel{state_flat, conv_flat, g_gdn.d_pf_state, s});

        GdnArgs g{};
        g.s = s; g.M = T; g.x = qkv; g.x_tok = s.C; g.w = dtaps;
        g.silu = true; g.unit = true; g.eps_unit = eps;
        g.q_scale = 1.0f / std::sqrt((float) kGdnKey); g.k_scale = 1.0f;
        g.a = ab; g.a_tok = 2 * Hv; g.a_head = 1; g.gain = dgain; g.bias = dt_bias;
        g.b = ab + Hv; g.b_tok = 2 * Hv; g.b_head = 1; g.b_sub = 0; g.beta_scale = 1.0f;
        g.z = z; g.z_tok = D; g.gate_sigmoid = true; g.key_mod = true;
        g.weight = norm_w; g.weight_head = 0; g.eps_norm = eps;
        g.out = g_gdn.d_pf_out; g.state = g_gdn.d_pf_state;
        g.work = g_gdn.d_pf_work; g.work_bytes = g_gdn.d_pf_work_bytes;

        GdnCursor at{0, 0};
        gdn_prefill(q, g, at);

        q.parallel_for(sycl::nd_range<1>(pack_global, local),
                       GdnUnpackToFlatKernel{g_gdn.d_pf_state, state_flat, conv_flat, s, at.pos});

        const size_t conv_global = ((out_elems + local - 1) / local) * local;
        q.parallel_for(sycl::nd_range<1>(conv_global, local),
                       F32ToF16StridedKernel{g_gdn.d_pf_out, y_h, T, D, ld_y});
        g_w3_gdn_pf_hits.fetch_add(1, std::memory_order_relaxed);
        return true;
    } catch (...) {
        return false;
    }
}

}  // namespace strata::kernels
