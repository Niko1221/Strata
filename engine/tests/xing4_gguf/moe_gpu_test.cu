// Xing4.0's standard MoE and dense MLP on CUDA against the host reference.
//
// The routed experts are exercised with Q8_0 weights (the arithmetic every quantised projection uses) and a
// F32 router.  The comparison values are the exact dequantised weights, so the only differences left are the
// grouped launch's accumulation order and the rule-E quantisation of the SwiGLU activations.
#include "strata/xing4_gguf/own.hpp"
#include "strata/xing4_gguf/own_decode.hpp"
#include "strata/xing4_gguf/moe.hpp"
#include "strata/xing4_gguf/moe_gpu.hpp"
#include "strata/xing4_gguf/router.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace {

int g_fail = 0;

void check(bool ok, const std::string& what) {
    std::printf("  %-72s %s\n", what.c_str(), ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

double worst(const std::vector<float>& a, const std::vector<float>& b) {
    double w = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) w = std::max(w, std::fabs((double) a[i] - (double) b[i]));
    return w;
}

template <class T>
T* upload(const std::vector<T>& v) {
    T* p = nullptr;
    cudaMalloc(&p, v.size() * sizeof(T));
    cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice);
    return p;
}

struct Q8 {
    std::vector<unsigned char> bytes;  ///< [n_out][(n_in/32)*34]
    std::vector<float> deq;            ///< [n_out][n_in], exactly what a dequantising reader sees
};

/// Q8_0 in the layout the decode kernels read: d (F16) then 32 int8, per 32-value block.
Q8 quantize_q8(const std::vector<float>& src, int n_out, int n_in) {
    const int blocks = n_in / 32;
    Q8 q;
    q.bytes.assign((std::size_t) n_out * blocks * 34, 0);
    q.deq.assign(src.size(), 0.0f);
    for (int r = 0; r < n_out; ++r) {
        for (int b = 0; b < blocks; ++b) {
            const float* x = src.data() + (std::size_t) r * n_in + b * 32;
            float amax = 0.0f;
            for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(x[i]));
            const __half dh = __float2half_rn(amax / 127.0f);
            const float d = __half2float(dh);
            unsigned char* p = q.bytes.data() + ((std::size_t) r * blocks + b) * 34;
            const std::uint16_t bits = __half_as_ushort(dh);
            p[0] = (unsigned char) (bits & 0xff);
            p[1] = (unsigned char) (bits >> 8);
            for (int i = 0; i < 32; ++i) {
                const int v = d > 0.0f ? std::max(-127, std::min(127, (int) std::lrintf(x[i] / d))) : 0;
                p[2 + i] = (unsigned char) (std::uint8_t) (std::int8_t) v;
                q.deq[(std::size_t) r * n_in + b * 32 + i] = d * (float) v;
            }
        }
    }
    return q;
}

struct SlotStage {
    const unsigned char* src_gate = nullptr;
    const unsigned char* src_up = nullptr;
    const unsigned char* src_down = nullptr;
    unsigned char* dst_gate = nullptr;
    unsigned char* dst_up = nullptr;
    unsigned char* dst_down = nullptr;
    std::size_t gate_stride = 0;
    std::size_t up_stride = 0;
    std::size_t down_stride = 0;
    int n_expert = 0;
    std::vector<std::int32_t> slot;
    std::vector<std::int32_t> sent;
};

bool stage_permuted(void* raw, const std::int32_t* ids, std::int32_t* slots, int count, void* stream,
                    std::string* err) {
    auto* s = static_cast<SlotStage*>(raw);
    std::vector<unsigned char> copied((std::size_t) s->n_expert, 0);
    s->sent.assign((std::size_t) count, 0);
    const auto st = static_cast<cudaStream_t>(stream);
    for (int i = 0; i < count; ++i) {
        const int id = ids[i];
        if (id < 0 || id >= s->n_expert) {
            if (err != nullptr) *err = "stage_permuted: bad expert id";
            return false;
        }
        const int slot = s->slot[(std::size_t) id];
        if (slot < 0 || slot >= s->n_expert) {
            if (err != nullptr) *err = "stage_permuted: bad slot";
            return false;
        }
        if (copied[(std::size_t) id] == 0) {
            copied[(std::size_t) id] = 1;
            const std::size_t g = (std::size_t) slot * s->gate_stride;
            const std::size_t u = (std::size_t) slot * s->up_stride;
            const std::size_t d = (std::size_t) slot * s->down_stride;
            cudaError_t e = cudaMemcpyAsync(s->dst_gate + g, s->src_gate + (std::size_t) id * s->gate_stride,
                                            s->gate_stride, cudaMemcpyDeviceToDevice, st);
            if (e == cudaSuccess)
                e = cudaMemcpyAsync(s->dst_up + u, s->src_up + (std::size_t) id * s->up_stride, s->up_stride,
                                    cudaMemcpyDeviceToDevice, st);
            if (e == cudaSuccess)
                e = cudaMemcpyAsync(s->dst_down + d, s->src_down + (std::size_t) id * s->down_stride, s->down_stride,
                                    cudaMemcpyDeviceToDevice, st);
            if (e != cudaSuccess) {
                if (err != nullptr) *err = cudaGetErrorString(e);
                return false;
            }
        }
        slots[i] = slot;
        s->sent[(std::size_t) i] = slot;
    }
    return true;
}

std::vector<float> randn(std::mt19937& rng, std::size_t n, float scale) {
    std::normal_distribution<float> nd(0.0f, scale);
    std::vector<float> v(n);
    for (float& x : v) x = nd(rng);
    return v;
}

/// Rule E (act_format.hpp) on the host: what the decode image actually stores, element by element.
std::vector<float> rule_e(const std::vector<float>& src, int rows, int n) {
    std::vector<float> out(src.size(), 0.0f);
    for (int r = 0; r < rows; ++r) {
        for (int b = 0; b < n / 32; ++b) {
            const float* x = src.data() + (std::size_t) r * n + b * 32;
            float amax = 0.0f;
            for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(x[i]));
            const bool live = amax >= 1e-30f;
            const float id = live ? 127.0f / amax : 0.0f;
            const float d = live ? amax / 127.0f : 0.0f;
            for (int i = 0; i < 32; ++i) {
                float q = strata::xing4_0::own::round_half_away(x[i] * id);
                q = std::max(-127.0f, std::min(127.0f, q));
                out[(std::size_t) r * n + b * 32 + i] = d * q;
            }
        }
    }
    return out;
}

float dot_row(const float* w, const float* x, int n) {
    float v = 0.0f;
    for (int i = 0; i < n; ++i) v += w[i] * x[i];
    return v;
}

/// One SwiGLU expert fed from an already rule-E row and writing a rule-E activation into the next product.
void mlp_rule_e(const float* row_xq, const float* gate, const float* up, const float* down, int n_embd, int n_ff,
                float weight, float* f, std::vector<float>& fq, float* acc) {
    for (int i = 0; i < n_ff; ++i) {
        const float g = dot_row(gate + (std::size_t) i * n_embd, row_xq, n_embd);
        const float u = dot_row(up + (std::size_t) i * n_embd, row_xq, n_embd);
        f[i] = g / (1.0f + std::exp(-g)) * u;
    }
    fq = rule_e(std::vector<float>(f, f + n_ff), 1, n_ff);
    for (int d = 0; d < n_embd; ++d) acc[d] += weight * dot_row(down + (std::size_t) d * n_ff, fq.data(), n_ff);
}

void host_moe_rule_e(const float* x, const float* eg, const float* eu, const float* ed, const float* sg,
                     const float* su, const float* sd, const std::int32_t* ids, const float* weights, int n_tok,
                     int n_embd, int n_ff, int n_expert, int top_k, int n_shared_ff, std::vector<float>& out) {
    auto xq = rule_e(std::vector<float>(x, x + (std::size_t) n_tok * n_embd), n_tok, n_embd);
    out.assign((std::size_t) n_tok * n_embd, 0.0f);
    std::vector<float> f((std::size_t) std::max(n_ff, n_shared_ff)), fq;
    for (int t = 0; t < n_tok; ++t) {
        float* acc = out.data() + (std::size_t) t * n_embd;
        for (int r = 0; r < top_k; ++r) {
            const int e = ids[(std::size_t) t * top_k + r];
            mlp_rule_e(xq.data() + (std::size_t) t * n_embd, eg + (std::size_t) e * n_ff * n_embd,
                       eu + (std::size_t) e * n_ff * n_embd, ed + (std::size_t) e * n_embd * n_ff, n_embd, n_ff,
                       weights[(std::size_t) t * top_k + r], f.data(), fq, acc);
        }
        if (n_shared_ff > 0)
            mlp_rule_e(xq.data() + (std::size_t) t * n_embd, sg, su, sd, n_embd, n_shared_ff, 1.0f, f.data(), fq,
                       acc);
    }
}

void host_dense_rule_e(const float* x, const float* gate, const float* up, const float* down, int n_tok,
                       int n_embd, int n_ff, std::vector<float>& out) {
    auto xq = rule_e(std::vector<float>(x, x + (std::size_t) n_tok * n_embd), n_tok, n_embd);
    out.assign((std::size_t) n_tok * n_embd, 0.0f);
    std::vector<float> f((std::size_t) n_ff), fq;
    for (int t = 0; t < n_tok; ++t) {
        float* acc = out.data() + (std::size_t) t * n_embd;
        for (int d = 0; d < n_embd; ++d) acc[d] = 0.0f;
        mlp_rule_e(xq.data() + (std::size_t) t * n_embd, gate, up, down, n_embd, n_ff, 1.0f, f.data(), fq, acc);
    }
}

void moe_case(int n_tok, int n_embd, int n_ff, int n_expert, int top_k, int n_shared_ff) {
    std::mt19937 rng(20261217u + (unsigned) n_tok * 13u + (unsigned) n_expert);
    const int pairs = n_tok * top_k;
    std::vector<float> x = randn(rng, (std::size_t) n_tok * n_embd, 1.1f);
    std::vector<float> router_w = randn(rng, (std::size_t) n_expert * n_embd, 0.18f);
    std::vector<float> router_b = randn(rng, (std::size_t) n_expert, 0.05f);
    std::vector<float> eg = randn(rng, (std::size_t) n_expert * n_ff * n_embd, 0.12f);
    std::vector<float> eu = randn(rng, (std::size_t) n_expert * n_ff * n_embd, 0.12f);
    std::vector<float> ed = randn(rng, (std::size_t) n_expert * n_embd * n_ff, 0.12f);
    std::vector<float> sg = randn(rng, (std::size_t) n_shared_ff * n_embd, 0.12f);
    std::vector<float> su = randn(rng, (std::size_t) n_shared_ff * n_embd, 0.12f);
    std::vector<float> sd = randn(rng, (std::size_t) n_embd * n_shared_ff, 0.12f);

    // Router: host logits, ids and weights.
    std::vector<float> logits((std::size_t) n_tok * n_expert);
    for (int t = 0; t < n_tok; ++t)
        for (int e = 0; e < n_expert; ++e) {
            float v = 0.0f;
            for (int d = 0; d < n_embd; ++d) v += router_w[(std::size_t) e * n_embd + d] * x[(std::size_t) t * n_embd + d];
            logits[(std::size_t) t * n_expert + e] = v;
        }
    std::vector<std::int32_t> hids(pairs);
    std::vector<float> hw(pairs);
    if (!strata::xing4_0::router_topk_sigmoid(logits.data(), router_b.data(), n_expert, top_k, n_tok, 2.0f,
                                              hids.data(), hw.data())) {
        check(false, "the host router refused the shape");
        return;
    }

    // Host reference with the dequantised expert weights.
    const Q8 qeg = quantize_q8(eg, n_expert * n_ff, n_embd);
    const Q8 qeu = quantize_q8(eu, n_expert * n_ff, n_embd);
    const Q8 qed = quantize_q8(ed, n_expert * n_embd, n_ff);
    Q8 qsg, qsu, qsd;
    if (n_shared_ff > 0) {
        qsg = quantize_q8(sg, n_shared_ff, n_embd);
        qsu = quantize_q8(su, n_shared_ff, n_embd);
        qsd = quantize_q8(sd, n_embd, n_shared_ff);
    }
    std::vector<float> ref((std::size_t) n_tok * n_embd), scratch((std::size_t) std::max(n_ff, n_shared_ff));
    if (!strata::xing4_0::standard_moe(x.data(), qeg.deq.data(), qeu.deq.data(), qed.deq.data(),
                                       n_shared_ff > 0 ? qsg.deq.data() : nullptr,
                                       n_shared_ff > 0 ? qsu.deq.data() : nullptr,
                                       n_shared_ff > 0 ? qsd.deq.data() : nullptr, hids.data(), hw.data(), n_tok,
                                       n_embd, n_ff, n_expert, top_k, n_shared_ff, ref.data(), scratch.data())) {
        check(false, "the host MoE refused the shape");
        return;
    }
    std::vector<float> refq;
    host_moe_rule_e(x.data(), qeg.deq.data(), qeu.deq.data(), qed.deq.data(), qsg.deq.data(), qsu.deq.data(),
                    qsd.deq.data(), hids.data(), hw.data(), n_tok, n_embd, n_ff, n_expert, top_k, n_shared_ff, refq);

    strata::xing4_0::MoeGpuWeights w{};
    w.router = router_w.data();
    w.router_type = strata::xing4_0::own::kTypeF32;
    w.router_bias = router_b.data();
    w.expert_gate = qeg.bytes.data();
    w.expert_up = qeu.bytes.data();
    w.expert_down = qed.bytes.data();
    w.expert_type = strata::xing4_0::own::kTypeQ8_0;
    if (n_shared_ff > 0) {
        w.shared_gate = qsg.bytes.data();
        w.shared_up = qsu.bytes.data();
        w.shared_down = qsd.bytes.data();
        w.shared_type = strata::xing4_0::own::kTypeQ8_0;
    }

    float* dx = upload(x);
    float* drouter = upload(router_w);
    float* dbias = upload(router_b);
    void* deg = upload(qeg.bytes);
    void* deu = upload(qeu.bytes);
    void* ded = upload(qed.bytes);
    void* dsg = nullptr;
    void* dsu = nullptr;
    void* dsd = nullptr;
    if (n_shared_ff > 0) {
        dsg = upload(qsg.bytes);
        dsu = upload(qsu.bytes);
        dsd = upload(qsd.bytes);
    }
    std::int32_t* dids = nullptr;
    float* dw = nullptr;
    cudaMalloc(&dids, (std::size_t) pairs * sizeof(std::int32_t));
    cudaMalloc(&dw, (std::size_t) pairs * sizeof(float));
    float* dref = nullptr;
    cudaMalloc(&dref, (std::size_t) n_tok * n_embd * sizeof(float));
    void* dscratch = nullptr;
    cudaMalloc(&dscratch,
               strata::xing4_0::standard_moe_scratch_bytes(n_tok, n_embd, n_ff, n_expert, top_k, n_shared_ff));
    w.router = drouter;
    w.router_bias = dbias;
    w.expert_gate = deg;
    w.expert_up = deu;
    w.expert_down = ded;
    w.shared_gate = dsg;
    w.shared_up = dsu;
    w.shared_down = dsd;

    cudaStream_t stream{};
    cudaStreamCreate(&stream);
    strata::xing4_0::standard_moe(dx, w, n_tok, n_embd, n_ff, n_expert, top_k, n_shared_ff, 2.0f, dids, dw,
                                  dref, dscratch, stream);
    cudaStreamSynchronize(stream);

    std::vector<std::int32_t> gids(pairs);
    std::vector<float> gw(pairs), got((std::size_t) n_tok * n_embd);
    cudaMemcpy(gids.data(), dids, gids.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(gw.data(), dw, gw.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(got.data(), dref, got.size() * 4, cudaMemcpyDeviceToHost);

    const std::string tag = "tok=" + std::to_string(n_tok) + " d=" + std::to_string(n_embd) + " ff=" +
                            std::to_string(n_ff) + " e=" + std::to_string(n_expert) + " k=" + std::to_string(top_k);
    check(gids == hids, tag + ": router ids match");
    check(worst(gw, hw) < 2e-5, tag + ": router weights match");
    const double dworst = worst(got, refq);
    double rmax = 0.0;
    for (float v : refq) rmax = std::max(rmax, (double) std::fabs(v));
    check(dworst < 2.0e-5 * std::max(1.0, rmax), tag + ": MoE output matches the rule-E host reference (worst " +
                                                      std::to_string(dworst) + ", max |ref| " + std::to_string(rmax) + ")");
    // The pure-F32 host reference stays as a coarse sanity bound: the gap is the activation quantisation.
    const double f32worst = worst(got, ref);
    check(f32worst < 3.0e-2 * std::max(1.0, rmax), tag + ": within 3% of the unquantised F32 reference (worst " +
                                                         std::to_string(f32worst) + ")");

    // The same call through a stage that puts expert id in a permuted arena slot; the result must stay the same.
    void* dg2 = nullptr;
    void* du2 = nullptr;
    void* dd2 = nullptr;
    cudaMalloc(&dg2, qeg.bytes.size());
    cudaMalloc(&du2, qeu.bytes.size());
    cudaMalloc(&dd2, qed.bytes.size());
    SlotStage ss;
    ss.src_gate = static_cast<const unsigned char*>(deg);
    ss.src_up = static_cast<const unsigned char*>(deu);
    ss.src_down = static_cast<const unsigned char*>(ded);
    ss.dst_gate = static_cast<unsigned char*>(dg2);
    ss.dst_up = static_cast<unsigned char*>(du2);
    ss.dst_down = static_cast<unsigned char*>(dd2);
    ss.gate_stride = qeg.bytes.size() / (std::size_t) n_expert;
    ss.up_stride = qeu.bytes.size() / (std::size_t) n_expert;
    ss.down_stride = qed.bytes.size() / (std::size_t) n_expert;
    ss.n_expert = n_expert;
    ss.slot.resize((std::size_t) n_expert);
    for (int e = 0; e < n_expert; ++e) ss.slot[(std::size_t) e] = n_expert - 1 - e;
    strata::xing4_0::MoeGpuWeights w2 = w;
    w2.expert_gate = dg2;
    w2.expert_up = du2;
    w2.expert_down = dd2;
    strata::xing4_0::MoeStage stage;
    stage.fn = stage_permuted;
    stage.ctx = &ss;
    strata::xing4_0::standard_moe(dx, w2, n_tok, n_embd, n_ff, n_expert, top_k, n_shared_ff, 2.0f, dids, dw, dref,
                                  dscratch, stream, &stage);
    cudaStreamSynchronize(stream);
    std::vector<float> got2((std::size_t) n_tok * n_embd);
    std::vector<std::int32_t> gids2(pairs);
    cudaMemcpy(got2.data(), dref, got2.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(gids2.data(), dids, gids2.size() * 4, cudaMemcpyDeviceToHost);
    bool mapped = true;
    for (std::size_t i = 0; i < ss.sent.size(); ++i) mapped = mapped && ss.sent[i] == ss.slot[(std::size_t) hids[i]];
    check(mapped, tag + ": the stage maps every routed expert to its slot");
    check(gids2 == hids, tag + ": the debug ids still name experts, not cache rows");
    check(worst(got2, got) < 1.0e-6, tag + ": a permuted expert arena gives the same MoE output");
    cudaFree(dd2);
    cudaFree(du2);
    cudaFree(dg2);

    cudaFree(dscratch);
    cudaFree(dref);
    cudaFree(dw);
    cudaFree(dids);
    cudaFree(dsd);
    cudaFree(dsu);
    cudaFree(dsg);
    cudaFree(ded);
    cudaFree(deu);
    cudaFree(deg);
    cudaFree(dbias);
    cudaFree(drouter);
    cudaFree(dx);
    cudaStreamDestroy(stream);
}

void dense_case(int n_tok, int n_embd, int n_ff) {
    std::mt19937 rng(777u + (unsigned) n_tok);
    std::vector<float> x = randn(rng, (std::size_t) n_tok * n_embd, 1.0f);
    std::vector<float> gate = randn(rng, (std::size_t) n_ff * n_embd, 0.10f);
    std::vector<float> up = randn(rng, (std::size_t) n_ff * n_embd, 0.10f);
    std::vector<float> down = randn(rng, (std::size_t) n_embd * n_ff, 0.10f);
    const Q8 qg = quantize_q8(gate, n_ff, n_embd);
    const Q8 qu = quantize_q8(up, n_ff, n_embd);
    const Q8 qd = quantize_q8(down, n_embd, n_ff);
    std::vector<float> ref((std::size_t) n_tok * n_embd), scratch((std::size_t) n_ff);
    strata::xing4_0::dense_mlp(x.data(), qg.deq.data(), qu.deq.data(), qd.deq.data(), n_tok, n_embd, n_ff,
                               ref.data(), scratch.data());
    std::vector<float> refq;
    host_dense_rule_e(x.data(), qg.deq.data(), qu.deq.data(), qd.deq.data(), n_tok, n_embd, n_ff, refq);

    float* dx = upload(x);
    void* dg = upload(qg.bytes);
    void* du = upload(qu.bytes);
    void* dd = upload(qd.bytes);
    float* dout = nullptr;
    cudaMalloc(&dout, (std::size_t) n_tok * n_embd * sizeof(float));
    void* dscratch = nullptr;
    cudaMalloc(&dscratch, strata::xing4_0::dense_mlp_scratch_bytes(n_tok, n_embd, n_ff));
    cudaStream_t stream{};
    cudaStreamCreate(&stream);
    strata::xing4_0::dense_mlp(dx, dg, strata::xing4_0::own::kTypeQ8_0, du,
                               strata::xing4_0::own::kTypeQ8_0, dd, strata::xing4_0::own::kTypeQ8_0, n_tok,
                               n_embd, n_ff, dout, dscratch, stream);
    cudaStreamSynchronize(stream);
    std::vector<float> got((std::size_t) n_tok * n_embd);
    cudaMemcpy(got.data(), dout, got.size() * 4, cudaMemcpyDeviceToHost);
    const double w = worst(got, refq);
    double rmax = 0.0;
    for (float v : refq) rmax = std::max(rmax, (double) std::fabs(v));
    check(w < 2.0e-5 * std::max(1.0, rmax), "dense MLP tok=" + std::to_string(n_tok) + " d=" + std::to_string(n_embd) +
                        " ff=" + std::to_string(n_ff) + " matches rule E (worst " + std::to_string(w) + ", max |ref| " +
                        std::to_string(rmax) + ")");
    cudaFree(dscratch);
    cudaFree(dout);
    cudaFree(dd);
    cudaFree(du);
    cudaFree(dg);
    cudaFree(dx);
    cudaStreamDestroy(stream);
}

}  // namespace

int main() {
    std::printf("Xing4.0 standard MoE / dense MLP on CUDA vs the host reference\n");
    moe_case(3, 64, 64, 4, 2, 32);
    moe_case(1, 64, 64, 4, 2, 32);
    moe_case(2, 96, 32, 3, 1, 0);
    dense_case(3, 64, 64);
    dense_case(1, 32, 32);
    std::printf("%s\n", g_fail ? "FAILED" : "all ok");
    return g_fail ? 1 : 0;
}
