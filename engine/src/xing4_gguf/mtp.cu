// Xing4.0-29B-A4B's MTP draft block.  See include/strata/xing4_gguf/mtp.hpp.
#include "strata/xing4_gguf/mtp.hpp"

#include "strata/artifact/gguf_reader.hpp"
#include "strata/xing4_gguf/attention.hpp"
#include "strata/xing4_gguf/expert_cache.hpp"
#include "strata/xing4_gguf/geometry.hpp"
#include "strata/xing4_gguf/head_gpu.hpp"
#include "strata/xing4_gguf/kv_cache.hpp"
#include "strata/xing4_gguf/moe_gpu.hpp"
#include "strata/xing4_gguf/own.hpp"
#include "strata/xing4_gguf/own_decode.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#if defined(__HIP_PLATFORM_AMD__) || defined(STRATA_USE_HIP)
#include <hip/hip_runtime.h>
#else
#include <cuda_runtime.h>
#endif

namespace strata::xing4_0 {
namespace {

void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

struct DevBuf {
    void* p = nullptr;
    int type = 0;
    std::vector<int64_t> shape;
    DevBuf() = default;
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;
    DevBuf(DevBuf&& o) noexcept : p(o.p), type(o.type), shape(std::move(o.shape)) { o.p = nullptr; }
    ~DevBuf() { reset(); }
    void reset() {
        if (p != nullptr) cudaFree(p);
        p = nullptr;
    }
    template <class T>
    T* as() const { return static_cast<T*>(p); }
};

bool find(const strata::GgufModel& m, const std::string& name, const TensorInfo*& t, std::size_t& shard,
          std::string& err) {
    t = m.find(name, &shard);
    if (t == nullptr) {
        err = "MTP is missing tensor " + name;
        return false;
    }
    return true;
}

bool upload(const strata::GgufModel& m, const std::string& name, DevBuf& out, std::string& err) {
    const TensorInfo* t = nullptr;
    std::size_t shard = 0;
    if (!find(m, name, t, shard, err)) return false;
    const std::size_t bytes = (std::size_t) tensor_payload_bytes(*t);
    if (bytes == 0) {
        err = "MTP tensor " + name + " has no payload";
        return false;
    }
    void* p = nullptr;
    if (cudaMalloc(&p, bytes) != cudaSuccess) {
        err = "cannot allocate " + std::to_string(bytes >> 20) + " MiB for " + name + ": " +
              cudaGetErrorString(cudaGetLastError());
        return false;
    }
    if (cudaMemcpy(p, m.shard(shard).tensor_data(*t), bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
        cudaFree(p);
        err = "cannot upload " + name + ": " + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    out.p = p;
    out.type = (int) t->type;
    out.shape.assign(t->shape.begin(), t->shape.end());
    return true;
}

bool one_d(const DevBuf& b, int n) { return (int) b.shape.size() == 1 && (int) b.shape[0] == n; }
bool two_d(const DevBuf& b, int a, int c) { return (int) b.shape.size() == 2 && (int) b.shape[0] == a && (int) b.shape[1] == c; }
bool three_d(const DevBuf& b, int a, int c, int e) {
    return (int) b.shape.size() == 3 && (int) b.shape[0] == a && (int) b.shape[1] == c && (int) b.shape[2] == e;
}

__global__ void add_rows_k(float* __restrict__ x, const float* __restrict__ y, long long n) {
    const long long stride = (long long) gridDim.x * blockDim.x;
    for (long long i = blockIdx.x * (long long) blockDim.x + threadIdx.x; i < n; i += stride) x[i] += y[i];
}

std::size_t align16(std::size_t n) { return (n + 15u) & ~std::size_t(15u); }

}  // namespace

struct Mtp::Impl {
    Geometry g;
    const void* token_embd = nullptr;
    int token_embd_type = 0;
    const void* output = nullptr;
    int output_type = 0;

    DevBuf nextn_embed, nextn_head;
    DevBuf attn_norm, q_a, q_a_norm, q_b, kv_a, kv_a_norm, k_b, v_b, o;
    DevBuf ffn_norm, router, router_bias, shared_gate, shared_up, shared_down;
    DevBuf enorm, hnorm, eh_proj, shnorm;
    void* expert_arena = nullptr;
    ExpertArenaLayout expert_layout;
    MoeGpuWeights moe;
    std::size_t resident_bytes = 0;
    cudaStream_t stream = nullptr;

    int scratch_rows = 0;
    int scratch_kv = 0;
    DevBuf d_tokens, d_positions, d_kv_pos, d_ids, d_weights;
    DevBuf emb, seed_norm, cat, q8_cat, x, h, y;
    DevBuf proj, absorb, absorbed, attn, kqv, q8_kqv, ffn, head, embed_scratch;
    DevBuf logits;

    ~Impl() {
        for (DevBuf* b : {&nextn_embed, &nextn_head, &attn_norm, &q_a, &q_a_norm, &q_b, &kv_a, &kv_a_norm,
                          &k_b, &v_b, &o, &ffn_norm,
                          &router, &router_bias, &shared_gate, &shared_up, &shared_down, &enorm, &hnorm,
                          &eh_proj, &shnorm, &d_tokens, &d_positions, &d_kv_pos, &d_ids, &d_weights, &emb,
                          &seed_norm, &cat, &q8_cat, &x, &h, &y, &proj, &absorb, &absorbed, &attn, &kqv,
                          &q8_kqv, &ffn, &head, &embed_scratch, &logits})
            b->reset();
        if (expert_arena != nullptr) cudaFree(expert_arena);
        if (stream != nullptr) cudaStreamDestroy(stream);
    }

    void reserve(int rows, int kv_max) {
        if (rows <= scratch_rows && kv_max <= scratch_kv) return;
        const int r = std::max(rows, scratch_rows);
        const int kv = std::max(kv_max, scratch_kv);
        const int d = g.hidden_dim, nh = g.layers[g.trunk_blocks].n_heads, qkr = g.rope_dim;
        const int qk = g.qk_head_dim, nope = qk - qkr, kvl = g.kv_lora_rank;
        const int vh = g.v_head_dim;
        const int ff = g.expert_ff, ne = g.n_experts, tk = g.top_k;
        const int shared_ff = ff * g.n_shared_experts;

        auto bytes = [](DevBuf& b, std::size_t n) {
            b.reset();
            if (n != 0) check(cudaMalloc(&b.p, n), "MTP scratch");
        };
        bytes(d_tokens, (std::size_t) r * sizeof(int32_t));
        bytes(d_positions, (std::size_t) r * sizeof(int32_t));
        bytes(d_kv_pos, (std::size_t) kv * sizeof(int32_t));
        bytes(d_ids, (std::size_t) r * tk * sizeof(int32_t));
        bytes(d_weights, (std::size_t) r * tk * sizeof(float));
        bytes(emb, (std::size_t) r * d * sizeof(float));
        bytes(seed_norm, (std::size_t) r * d * sizeof(float));
        bytes(cat, (std::size_t) r * 2 * d * sizeof(float));
        bytes(q8_cat, own::act_size(2 * d, r));
        bytes(x, (std::size_t) r * d * sizeof(float));
        bytes(h, (std::size_t) r * d * sizeof(float));
        bytes(y, (std::size_t) r * d * sizeof(float));
        bytes(proj, mla_project_scratch_bytes(d, g.q_lora_rank, kvl, qk, qkr, nh, r));
        bytes(absorb, mla_absorb_scratch_bytes(nope, r, nh));
        bytes(absorbed, (std::size_t) r * nh * kvl * sizeof(float));
        bytes(attn, mla_attention_scratch_bytes(kvl, vh, nh, r, kv));
        bytes(kqv, (std::size_t) r * nh * vh * sizeof(float));
        bytes(q8_kqv, own::act_size(nh * vh, r));
        bytes(ffn, standard_moe_scratch_bytes(r, d, ff, ne, tk, shared_ff));
        bytes(head, output_head_mean_scratch_bytes(d, r));
        bytes(embed_scratch, embed_tokens_scratch_bytes(d, r));
        bytes(logits, (std::size_t) g.vocab_size * sizeof(float));
        scratch_rows = r;
        scratch_kv = kv;
    }

    bool forward(const std::vector<int32_t>& tokens, const float* seeds, KvCache& cache,
                 std::vector<float>* logits_last, float* hidden_last, std::string& err) {
        err.clear();
        try {
            const int nt = (int) tokens.size();
            const int d = g.hidden_dim, nh = g.layers[g.trunk_blocks].n_heads, qkr = g.rope_dim;
            const int qk = g.qk_head_dim, nope = qk - qkr, kvl = g.kv_lora_rank, vh = g.v_head_dim;
            const int ff = g.expert_ff, ne = g.n_experts, tk = g.top_k;
            const int shared_ff = ff * g.n_shared_experts;
            if (nt <= 0 || seeds == nullptr) {
                err = "MTP forward: an empty chunk or null seeds";
                return false;
            }
            if (cache.n_blocks < 1 || cache.kv_lora != kvl || cache.n_rot != qkr) {
                err = "MTP forward: the draft KV cache is not shaped for this model";
                return false;
            }
            if (cache.len + nt > cache.max_tokens) {
                err = "MTP forward: the draft cache holds " + std::to_string(cache.max_tokens) +
                      " positions and this call needs " + std::to_string(cache.len + nt);
                return false;
            }
            const bool dbg = std::getenv("XING4_MTP_DEBUG") != nullptr;
#define MTP_MARK(x) do { if (dbg) { std::fprintf(stderr, "mtp: %s (nt=%d len=%d)\n", x, nt, cache.len); std::fflush(stderr); } } while (0)
            MTP_MARK("reserve");
            reserve(nt, cache.max_tokens);
            const int fmt = kv_format(cache);

            std::vector<int32_t> positions((std::size_t) nt);
            for (int i = 0; i < nt; ++i) positions[(std::size_t) i] = cache.len + i;
            std::vector<int32_t> kv_pos((std::size_t) cache.max_tokens);
            for (int i = 0; i < cache.max_tokens; ++i) kv_pos[(std::size_t) i] = i;
            check(cudaMemcpyAsync(d_tokens.as<int32_t>(), tokens.data(), (std::size_t) nt * sizeof(int32_t),
                                  cudaMemcpyHostToDevice, stream), "MTP token upload");
            check(cudaMemcpyAsync(d_positions.as<int32_t>(), positions.data(), positions.size() * sizeof(int32_t),
                                  cudaMemcpyHostToDevice, stream), "MTP position upload");
            // The slot table only has to be correct before the first call; rewriting it is cheap and keeps this
            // path independent of who allocated the cache.
            check(cudaMemcpyAsync(d_kv_pos.as<int32_t>(), kv_pos.data(), kv_pos.size() * sizeof(int32_t),
                                  cudaMemcpyHostToDevice, stream), "MTP KV slot upload");

            // [e | h] after enorm / hnorm, then nextn.eh_proj.
            MTP_MARK("embed");
            // embed_tokens reads the ids on the HOST and dequantises each row; d_tokens is not its input.
            embed_tokens(token_embd, token_embd_type, tokens.data(), d, 1, nt, emb.as<float>(),
                         embed_scratch.p, stream);
            MTP_MARK("enorm/hnorm");
            own::rms_norm_weighted_wide(emb.as<float>(), enorm.as<float>(), nt, d, g.rms_norm_eps, stream);
            own::rms_norm_block(seeds, hnorm.as<float>(), seed_norm.as<float>(), nt, d, g.rms_norm_eps, stream);
            check(cudaMemcpy2DAsync(cat.as<float>(), (std::size_t) 2 * d * sizeof(float), emb.as<float>(),
                                    (std::size_t) d * sizeof(float), (std::size_t) d * sizeof(float), nt,
                                    cudaMemcpyDeviceToDevice, stream), "MTP embedding concat");
            check(cudaMemcpy2DAsync(cat.as<float>() + d, (std::size_t) 2 * d * sizeof(float),
                                    seed_norm.as<float>(), (std::size_t) d * sizeof(float),
                                    (std::size_t) d * sizeof(float), nt, cudaMemcpyDeviceToDevice, stream),
                  "MTP hidden concat");
            MTP_MARK("concat");
            own::quantize_act(cat.as<float>(), q8_cat.p, 2 * d, nt, stream);
            own::mmvq(eh_proj.type, eh_proj.p, q8_cat.p, x.as<float>(), 2 * d, d, nt, stream);

            // ---- attention (plain residual, no hyper-connections)
            MTP_MARK("attn norm");
            own::rms_norm_block(x.as<float>(), attn_norm.as<float>(), h.as<float>(), nt, d, g.rms_norm_eps, stream);
            MTP_MARK("mla_project");
            MlaProjected pj{};
            mla_project(h.as<float>(), q_a.p, q_a.type, q_a_norm.as<float>(), q_b.p, q_b.type, kv_a.p, kv_a.type,
                        kv_a_norm.as<float>(), d, g.q_lora_rank, kvl, qk, qkr, nh, nt, d_positions.as<int32_t>(),
                        g.rms_norm_eps, g.rope_theta_sparse, proj.p, pj, MatIn{}, stream);
            MTP_MARK("mla_absorb");
            mla_absorb(pj.q, k_b.p, k_b.type, qk, nope, kvl, nh, nt, absorbed.as<float>(), absorb.p, stream);
            MTP_MARK("kv append");
            if (!kv_cache_append_rows(cache.kv_cmpr[0], cache.k_pe[0], fmt, kvl, qkr, d_positions.as<int32_t>(), 0,
                                      pj.kv_cmpr, pj.k_pe, nt, err, stream))
                return false;
            const double mscale = 1.0 + 0.1 * std::log((double) g.rope_factor);
            const float kq = (float) (mscale * mscale / std::sqrt((double) qk));
            MTP_MARK("mla_attention");
            mla_attention(absorbed.as<float>(), pj.q_pe, cache.kv_cmpr[0], cache.k_pe[0], fmt, nullptr, v_b.p,
                          v_b.type, kvl, qkr, vh, nh, nt, cache.len + nt, d_positions.as<int32_t>(),
                          d_kv_pos.as<int32_t>(), 0, kq, kqv.as<float>(), attn.p, stream, cache.max_tokens);
            MTP_MARK("attn out");
            own::quantize_act(kqv.as<float>(), q8_kqv.p, nh * vh, nt, stream);
            own::mmvq(o.type, o.p, q8_kqv.p, y.as<float>(), nh * vh, d, nt, stream);
            {
                const long long n = (long long) nt * d;
                const int threads = 256;
                const unsigned blocks = (unsigned) std::min<long long>((n + threads - 1) / threads, 65535);
                add_rows_k<<<blocks, threads, 0, stream>>>(x.as<float>(), y.as<float>(), n);
            }

            // ---- MoE (plain residual)
            MTP_MARK("ffn norm");
            own::rms_norm_block(x.as<float>(), ffn_norm.as<float>(), h.as<float>(), nt, d, g.rms_norm_eps, stream);
            MTP_MARK("standard_moe");
            standard_moe(h.as<float>(), moe, nt, d, ff, ne, tk, shared_ff, g.routed_scale,
                         d_ids.as<int32_t>(), d_weights.as<float>(), y.as<float>(), ffn.p, stream, nullptr);
            {
                const long long n = (long long) nt * d;
                const int threads = 256;
                const unsigned blocks = (unsigned) std::min<long long>((n + threads - 1) / threads, 65535);
                add_rows_k<<<blocks, threads, 0, stream>>>(x.as<float>(), y.as<float>(), n);
            }

            // ---- nextn.shared_head_norm + the shared output head
            MTP_MARK("head");
            const int logits_rows = logits_last != nullptr ? 1 : 0;
            output_head_mean(x.as<float>(), shnorm.as<float>(), output, output_type, d, 1, g.vocab_size, nt,
                             g.rms_norm_eps, logits.as<float>(), logits_rows,
                             h.as<float>(), head.p, stream);
            if (hidden_last != nullptr)
                check(cudaMemcpyAsync(hidden_last, h.as<float>() + (std::size_t) (nt - 1) * d,
                                      (std::size_t) d * sizeof(float), cudaMemcpyDeviceToDevice, stream),
                      "MTP hidden export");
            if (logits_last != nullptr) {
                logits_last->resize((std::size_t) g.vocab_size);
                check(cudaMemcpyAsync(logits_last->data(), logits.p, (std::size_t) g.vocab_size * sizeof(float),
                                      cudaMemcpyDeviceToHost, stream), "MTP logits copy");
            }
            // The caller prepares the next seeds on the host's default stream; leave the draft stream idle so
            // those copies cannot race a kernel that still reads the previous seed buffer.
            check(cudaStreamSynchronize(stream), "MTP stream");
            MTP_MARK("done");
#undef MTP_MARK
            cache.len += nt;
            return true;
        } catch (const std::exception& e) {
            err = std::string("MTP forward: ") + e.what();
            return false;
        }
    }
};

Mtp::Mtp(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
Mtp::~Mtp() = default;

std::size_t Mtp::weight_bytes() const { return impl_->resident_bytes; }

std::unique_ptr<Mtp> Mtp::load(const strata::GgufModel& m, const Geometry& g, const void* token_embd,
                               int token_embd_type, const void* output, int output_type, std::string& err) {
    err.clear();
    try {
        if (g.n_mtp_blocks != 1) {
            err = "Xing4 MTP requires exactly one nextn block (the file declares " + std::to_string(g.n_mtp_blocks) + ")";
            return nullptr;
        }
        if (token_embd == nullptr || output == nullptr) {
            err = "Xing4 MTP needs the trunk embedding and output head";
            return nullptr;
        }
        auto impl = std::make_unique<Impl>();
        impl->g = g;
        impl->token_embd = token_embd;
        impl->token_embd_type = token_embd_type;
        impl->output = output;
        impl->output_type = output_type;
        const int il = g.trunk_blocks;
        const std::string b = "blk." + std::to_string(il) + ".";
        auto up = [&](const char* suffix, DevBuf& d) { return upload(m, b + suffix, d, err); };
        if (!up("attn_norm.weight", impl->attn_norm) || !up("attn_q_a.weight", impl->q_a) ||
            !up("attn_q_a_norm.weight", impl->q_a_norm) || !up("attn_q_b.weight", impl->q_b) ||
            !up("attn_kv_a_mqa.weight", impl->kv_a) || !up("attn_kv_a_norm.weight", impl->kv_a_norm) ||
            !up("attn_k_b.weight", impl->k_b) || !up("attn_v_b.weight", impl->v_b) ||
            !up("attn_output.weight", impl->o) || !up("ffn_norm.weight", impl->ffn_norm) ||
            !up("ffn_gate_inp.weight", impl->router) || !up("exp_probs_b.bias", impl->router_bias) ||
            !up("ffn_gate_shexp.weight", impl->shared_gate) || !up("ffn_up_shexp.weight", impl->shared_up) ||
            !up("ffn_down_shexp.weight", impl->shared_down) || !up("nextn.eh_proj.weight", impl->eh_proj) ||
            !up("nextn.enorm.weight", impl->enorm) || !up("nextn.hnorm.weight", impl->hnorm) ||
            !up("nextn.shared_head_norm.weight", impl->shnorm))
            return nullptr;

        const int d = g.hidden_dim, nh = g.layers[g.trunk_blocks].n_heads, qkr = g.rope_dim;
        const int qk = g.qk_head_dim, nope = qk - qkr, kvl = g.kv_lora_rank, vh = g.v_head_dim;
        const int ff = g.expert_ff, ne = g.n_experts;
        if (!one_d(impl->attn_norm, d) || !one_d(impl->ffn_norm, d) || !one_d(impl->enorm, d) ||
            !one_d(impl->hnorm, d) || !one_d(impl->shnorm, d) || !one_d(impl->q_a_norm, g.q_lora_rank) ||
            !one_d(impl->kv_a_norm, kvl) || !one_d(impl->router_bias, ne) ||
            !two_d(impl->q_a, d, g.q_lora_rank) || !two_d(impl->q_b, g.q_lora_rank, nh * qk) ||
            !two_d(impl->kv_a, d, kvl + qkr) || !two_d(impl->router, d, ne) ||
            !three_d(impl->k_b, nope, kvl, nh) || !three_d(impl->v_b, kvl, vh, nh) || !two_d(impl->o, nh * vh, d) ||
            !two_d(impl->shared_gate, d, ff) || !two_d(impl->shared_up, d, ff) ||
            !two_d(impl->shared_down, ff, d) || !two_d(impl->eh_proj, 2 * d, d)) {
            err = "Xing4 MTP: a draft-block tensor does not match the model geometry";
            return nullptr;
        }
        if (!own::mmvq_supported(impl->q_a.type) || !own::mmvq_supported(impl->q_b.type) ||
            !own::mmvq_supported(impl->kv_a.type) || !own::mmvq_supported(impl->k_b.type) ||
            !own::mmvq_supported(impl->v_b.type) || !own::mmvq_supported(impl->o.type) ||
            !own::mmvq_supported(impl->shared_gate.type) || !own::mmvq_supported(impl->shared_down.type) ||
            !own::mmvq_supported(impl->eh_proj.type)) {
            err = "Xing4 MTP: a quantised draft weight has a type this build cannot multiply";
            return nullptr;
        }
        if (impl->router.type != own::kTypeF32) {
            err = "Xing4 MTP: the draft router is not F32";
            return nullptr;
        }
        if (!one_d(impl->enorm, d)) {
            err = "Xing4 MTP: nextn.enorm has the wrong width";
            return nullptr;
        }

        // Prefer the nextn-owned embedding and output head.  The draft's logits are otherwise read through the
        // trunk's weights, which is only valid when the GGUF really does share them.  If either nextn tensor is
        // missing, keep the old fallback to the caller's trunk pointers.
        const std::string nextn_embed_name = b + "nextn.embed_tokens.weight";
        const std::string nextn_head_name = b + "nextn.shared_head_head.weight";
        const TensorInfo* nextn_embed_info = m.find(nextn_embed_name);
        const TensorInfo* nextn_head_info = m.find(nextn_head_name);
        if (nextn_embed_info != nullptr && nextn_head_info != nullptr) {
            const auto hidden_by_vocab = [&](const TensorInfo& t) {
                return t.shape.size() == 2 && (int) t.shape[0] == d && (int) t.shape[1] == g.vocab_size;
            };
            if (!hidden_by_vocab(*nextn_embed_info) || !hidden_by_vocab(*nextn_head_info)) {
                err = "Xing4 MTP: the nextn embedding or head does not match the model geometry";
                return nullptr;
            }
            if (!own::mmvq_supported((int) nextn_head_info->type)) {
                err = "Xing4 MTP: the nextn output head has a type this build cannot multiply";
                return nullptr;
            }
            if (!up("nextn.embed_tokens.weight", impl->nextn_embed) ||
                !up("nextn.shared_head_head.weight", impl->nextn_head))
                return nullptr;
            check(cudaStreamCreateWithFlags(&impl->stream, cudaStreamNonBlocking), "MTP stream");
            DevBuf dequant_probe;
            check(cudaMalloc(&dequant_probe.p, (std::size_t) d * sizeof(float)), "MTP nextn embed type probe");
            const bool embed_type_ok = own::dequant_f32(impl->nextn_embed.type, impl->nextn_embed.p, 0, 1, d,
                                                        dequant_probe.as<float>(), impl->stream);
            check(cudaStreamSynchronize(impl->stream), "MTP nextn embed type probe");
            dequant_probe.reset();
            if (!embed_type_ok) {
                err = "Xing4 MTP: the nextn embedding type cannot be dequantised";
                return nullptr;
            }
            impl->token_embd = impl->nextn_embed.p;
            impl->token_embd_type = impl->nextn_embed.type;
            impl->output = impl->nextn_head.p;
            impl->output_type = impl->nextn_head.type;
        }

        // ---- the routed experts, all resident.  The draft block is one layer, so its 64 experts are cheaper to
        // keep than to stage per draft; the trunk's own full-prompt arena is left alone.
        const TensorInfo* tg = nullptr;
        const TensorInfo* tu = nullptr;
        const TensorInfo* td = nullptr;
        std::size_t sg = 0, su = 0, sd = 0;
        if (!find(m, b + "ffn_gate_exps.weight", tg, sg, err) || !find(m, b + "ffn_up_exps.weight", tu, su, err) ||
            !find(m, b + "ffn_down_exps.weight", td, sd, err))
            return nullptr;
        const auto dims_are = [](const TensorInfo& t, int a, int b2, int c) {
            return t.shape.size() == 3 && (int) t.shape[0] == a && (int) t.shape[1] == b2 &&
                   (int) t.shape[2] == c;
        };
        if (!dims_are(*tg, d, ff, ne) || !dims_are(*tu, d, ff, ne) || !dims_are(*td, ff, d, ne) ||
            tg->type != tu->type || tg->type != td->type) {
            err = "Xing4 MTP: the draft expert tensors do not match the model geometry";
            return nullptr;
        }
        const std::size_t gate_one = own::mmvq_weight_bytes((int) tg->type, d, ff);
        const std::size_t up_one = own::mmvq_weight_bytes((int) tu->type, d, ff);
        const std::size_t down_one = own::mmvq_weight_bytes((int) td->type, ff, d);
        const std::size_t gate_bytes = (std::size_t) tensor_payload_bytes(*tg);
        const std::size_t up_bytes = (std::size_t) tensor_payload_bytes(*tu);
        const std::size_t down_bytes = (std::size_t) tensor_payload_bytes(*td);
        if (gate_bytes != gate_one * (std::size_t) ne || up_bytes != up_one * (std::size_t) ne ||
            down_bytes != down_one * (std::size_t) ne) {
            err = "Xing4 MTP: the draft expert payload is not a whole number of experts";
            return nullptr;
        }
        impl->expert_layout = expert_arena_layout(gate_one, up_one, down_one, ne);
        check(cudaMalloc(&impl->expert_arena, impl->expert_layout.arena_bytes), "MTP expert arena");
        check(cudaMemcpyAsync(impl->expert_arena, m.shard(sg).tensor_data(*tg), gate_bytes, cudaMemcpyHostToDevice,
                              nullptr), "MTP gate experts");
        check(cudaMemcpyAsync((char*) impl->expert_arena + impl->expert_layout.up_at, m.shard(su).tensor_data(*tu),
                              up_bytes, cudaMemcpyHostToDevice, nullptr), "MTP up experts");
        check(cudaMemcpyAsync((char*) impl->expert_arena + impl->expert_layout.down_at, m.shard(sd).tensor_data(*td),
                              down_bytes, cudaMemcpyHostToDevice, nullptr), "MTP down experts");
        check(cudaDeviceSynchronize(), "MTP expert upload");
        impl->moe.router = impl->router.p;
        impl->moe.router_type = impl->router.type;
        impl->moe.router_bias = impl->router_bias.as<float>();
        impl->moe.expert_gate = impl->expert_arena;
        impl->moe.expert_up = (char*) impl->expert_arena + impl->expert_layout.up_at;
        impl->moe.expert_down = (char*) impl->expert_arena + impl->expert_layout.down_at;
        impl->moe.expert_type = (int) tg->type;
        impl->moe.shared_gate = impl->shared_gate.p;
        impl->moe.shared_up = impl->shared_up.p;
        impl->moe.shared_down = impl->shared_down.p;
        impl->moe.shared_type = impl->shared_gate.type;

        if (impl->stream == nullptr)
            check(cudaStreamCreateWithFlags(&impl->stream, cudaStreamNonBlocking), "MTP stream");
        impl->resident_bytes = gate_bytes + up_bytes + down_bytes;
        for (const DevBuf* db : {&impl->attn_norm, &impl->q_a, &impl->q_a_norm, &impl->q_b, &impl->kv_a,
                                 &impl->kv_a_norm, &impl->k_b, &impl->v_b, &impl->o, &impl->ffn_norm, &impl->router,
                                 &impl->router_bias, &impl->shared_gate, &impl->shared_up, &impl->shared_down,
                                 &impl->enorm, &impl->hnorm, &impl->eh_proj, &impl->shnorm, &impl->nextn_embed,
                                 &impl->nextn_head}) {
            if (db->p == nullptr) continue;
            long long n = 1;
            for (int64_t dim : db->shape) n *= dim;
            if (db->shape.size() == 2)
                impl->resident_bytes += own::mmvq_weight_bytes(db->type, (int) db->shape[0], (int) db->shape[1]);
            else
                impl->resident_bytes += (std::size_t) n * sizeof(float);
        }
        return std::unique_ptr<Mtp>(new Mtp(std::move(impl)));
    } catch (const std::exception& e) {
        err = std::string("Xing4 MTP load: ") + e.what();
        return nullptr;
    }
}

bool Mtp::forward(const std::vector<int32_t>& tokens, const float* seeds, KvCache& cache,
                  std::vector<float>* logits_last, float* hidden_last, std::string& err) {
    return impl_->forward(tokens, seeds, cache, logits_last, hidden_last, err);
}

}  // namespace strata::xing4_0
