#include "model.hpp"
#include "strata/artifact/gguf_reader.hpp"
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace strata::minicpmo {
namespace {
namespace k = strata::kernels;
constexpr int F32 = 0, Q4K = 12, Q6K = 14;
void need(bool ok, const std::string& why) {
    if (!ok) throw std::runtime_error("MiniCPM-o 5.5: " + why);
}
struct Tensor {
    int type;
    const uint8_t* data;
    size_t bytes;
};

class Loader {
    GgufModel file;
    Memory* mem;
    sycl::queue* q;
    std::vector<uint8_t> packing;

    Tensor get(const std::string& name, std::vector<uint64_t> dims, int type = -1) const {
        size_t shard;
        const auto* t = file.find(name, &shard);
        need(t && t->shape == dims && file.in_bounds(*t, shard), "missing, truncated or wrong shape for " + name);
        need(type >= 0 ? int(t->type) == type : (t->type == Q4K || t->type == Q6K),
             "unexpected format for " + name);
        return {int(t->type), file.shard(shard).tensor_data(*t), size_t(tensor_payload_bytes(*t))};
    }

    const float* floats(const std::string& name, int n) {
        const auto t = get(name, {uint64_t(n)}, F32);
        if (!q) return nullptr;
        auto* p = mem->alloc<float>(n);
        q->memcpy(p, t.data, t.bytes);
        return p;
    }
    uint8_t* raw(const Tensor& t) {
        if (!q) return nullptr;
        auto* p = mem->alloc<uint8_t>(t.bytes);
        q->memcpy(p, t.data, t.bytes);
        return p;
    }
    Matrix matrix(const std::string& name, int in, int out, int type = -1, uint8_t* slot = nullptr) {
        auto t = get(name, {uint64_t(in), uint64_t(out)}, type);
        if (slot) q->memcpy(slot, t.data, t.bytes);
        auto* storage = slot ? slot : raw(t);
        Matrix m{storage, nullptr, t.type, in, out};
        if (q && out != Vocab) {
            const size_t n = size_t(in) * out;
            auto* p = mem->alloc<Half>(n);
            k::iq_dequant_f16(m.type, m.raw, n, reinterpret_cast<uint16_t*>(p), q);
            m.panel = p;
        }
        if (q && m.type == Q6K && in == Width) {
            pack_q6_rows(*q, storage, out);
        }
        return m;
    }
    void load_gdn(Layer& l, const std::string& b) {
        l.qkv = matrix(b + "attn_qkv.weight", Width, Channels);
        l.z = matrix(b + "attn_gate.weight", Width, StateWidth, Q4K);
        l.projection = matrix(b + "ssm_out.weight", StateWidth, Width, Q4K);
        l.norm = floats(b + "ssm_norm.weight", Head);
        l.bias = floats(b + "ssm_dt.bias", ValueHeads);
        auto a = get(b + "ssm_a", {ValueHeads}, F32);
        auto conv = get(b + "ssm_conv1d.weight", {4, Channels}, F32);
        auto alpha = get(b + "ssm_alpha.weight", {Width, ValueHeads}, Q4K);
        auto beta = get(b + "ssm_beta.weight", {Width, ValueHeads}, Q4K);
        if (!q) return;

        // The GGUF stores -exp(A_log) and channel-major taps. The Xe2 mixer
        // takes a positive gain and one contiguous plane per tap.
        auto* gain = mem->alloc<float>(ValueHeads);
        auto* taps = mem->alloc<float>(4 * Channels);
        std::array<float, ValueHeads> g;
        std::array<float, 4 * Channels> w;
        for (int h = 0; h < ValueHeads; ++h) g[h] = -reinterpret_cast<const float*>(a.data)[h];
        for (int i = 0; i < Channels; ++i)
            for (int j = 0; j < 4; ++j) w[j * Channels + i] = reinterpret_cast<const float*>(conv.data)[4 * i + j];
        q->memcpy(gain, g.data(), sizeof(g));
        q->memcpy(taps, w.data(), sizeof(w)).wait_and_throw();
        l.gain = gain;
        l.taps = taps;
        constexpr int n = Width * ValueHeads;
        auto* ab = mem->alloc<float>(2 * n);
        k::iq_dequant_f32(alpha.type, raw(alpha), n, ab, q);
        k::iq_dequant_f32(beta.type, raw(beta), n, ab + n, q);
        l.ab = ab;
    }
    void load_attention(Layer& l, const std::string& b) {
        l.qkv = matrix(b + "attn_q.weight", Width, 2 * QHeads * Dim, Q4K);
        l.k = matrix(b + "attn_k.weight", Width, KVHeads * Dim, Q4K);
        l.v = matrix(b + "attn_v.weight", Width, KVHeads * Dim);
        l.projection = matrix(b + "attn_output.weight", QHeads * Dim, Width, Q4K);
        l.norm = floats(b + "attn_q_norm.weight", Dim);
        l.key_norm = floats(b + "attn_k_norm.weight", Dim);
    }
    void load_moe(Layer& l, const std::string& b) {
        auto router = get(b + "ffn_gate_inp.weight", {Width, Experts}, F32);
        auto shared = get(b + "ffn_gate_inp_shexp.weight", {Width}, F32);
        auto gate = get(b + "ffn_gate_exps.weight", {Width, Hidden, Experts}, Q4K);
        auto up = get(b + "ffn_up_exps.weight", {Width, Hidden, Experts}, Q4K);
        auto down = get(b + "ffn_down_exps.weight", {Hidden, Width, Experts});
        need(k::native_expert_supported(gate.type, down.type, Width, Hidden), "unsupported expert pair at " + b);
        auto& layout = l.layout;
        layout = k::native_expert_layout(gate.type, down.type, Width, Hidden);
        need(layout.up_off * Experts == gate.bytes && layout.down_off == 2 * layout.up_off &&
             (layout.bytes - layout.down_off) * Experts == down.bytes && layout.bytes % 64 == 0,
             "incompatible expert slot at " + b);
        const size_t stride = layout.bytes, gu = layout.up_off, d = stride - layout.down_off;
        auto* base = q ? mem->alloc<uint8_t>(stride * (Experts + 1)) : nullptr;
        auto* slot = base ? base + stride * Experts : nullptr;
        l.shared_gate = matrix(b + "ffn_gate_shexp.weight", Width, Hidden, Q4K, slot);
        l.shared_up = matrix(b + "ffn_up_shexp.weight", Width, Hidden, Q4K, slot ? slot + gu : nullptr);
        l.shared_down = matrix(b + "ffn_down_shexp.weight", Hidden, Width, down.type, slot ? slot + 2 * gu : nullptr);
        if (!q) return;
        auto* routing = mem->alloc<float>(size_t(Experts + 1) * Width);
        q->memcpy(routing, router.data, router.bytes);
        q->memcpy(routing + Experts * Width, shared.data, shared.bytes);
        l.router = routing;

        // Slot 256 has a separate sigmoid weight. Its FP16 prefill
        // panel was expanded from GGUF before the Q6_K layout change.
        packing.resize(stride * Experts);
        for (int e = 0; e < Experts; ++e) {
            uint8_t* dst = packing.data() + stride * e;
            std::memcpy(dst, gate.data + gu * e, gu);
            std::memcpy(dst + gu, up.data + gu * e, gu);
            if (down.type == Q6K)
                pack_down(dst + 2 * gu, down.data + d * e);
            else
                std::memcpy(dst + 2 * gu, down.data + d * e, d);
        }
        q->memcpy(base, packing.data(), packing.size()).wait_and_throw();
        if (down.type == Q6K) {
            const auto raw_shared = get(b + "ffn_down_shexp.weight", {Hidden, Width}, Q6K);
            pack_down(packing.data(), raw_shared.data);
            q->memcpy(slot + 2 * gu, packing.data(), d).wait_and_throw();
        }
        l.experts = base;
    }

public:
    Loader(const std::string& path, Memory* m = nullptr, sycl::queue* queue = nullptr)
        : file(GgufModel::open(path)), mem(m), q(queue) {}
    ~Loader() { if (q) q->wait(); }
    void read(Model& m) {
        const auto& f = file.meta();
        auto meta = [&](const std::string& k) -> const MetaValue& {
            const auto* v = f.get(k);
            need(v != nullptr, "missing " + k);
            return *v;
        };
        need(meta("general.architecture").s == "qwen35moe" && meta("general.name").s == "MiniCPM-o-5_5",
             "expected OpenBMB MiniCPM-o-5_5 qwen35moe GGUF");
        const auto error = check_architecture(f);
        need(error.empty(), error);
        const std::string prefix = "qwen35moe.";
        for (auto [key, value] : std::initializer_list<std::pair<const char*, int>>{
                {"block_count", Layers}, {"embedding_length", Width}, {"context_length", MaxContext},
                {"expert_count", Experts}, {"expert_used_count", Top}, {"expert_feed_forward_length", Hidden},
                {"expert_shared_feed_forward_length", Hidden}, {"attention.head_count", QHeads},
                {"attention.head_count_kv", KVHeads}, {"attention.key_length", Dim}, {"attention.value_length", Dim},
                {"ssm.conv_kernel", 4}, {"ssm.state_size", Head}, {"ssm.group_count", KeyHeads},
                {"ssm.time_step_rank", ValueHeads}, {"ssm.inner_size", StateWidth},
                {"full_attention_interval", 4}, {"rope.dimension_count", Rot}, {"rope.freq_base", int(Theta)}})
            need(meta(prefix + key).num() == value, "unexpected " + prefix + key);
        const auto& sections = meta(prefix + "rope.dimension_sections").items;
        need(sections.size() == 4 && sections[0].u == 11 && sections[1].u == 11 && sections[2].u == 10 &&
             sections[3].u == 0, "expected 11/11/10 M-RoPE");
        need(meta(prefix + "attention.layer_norm_rms_epsilon").num() == Epsilon, "unexpected norm epsilon");
        need(meta("tokenizer.ggml.tokens").count == Vocab && meta("tokenizer.ggml.eos_token_id").u == 248046,
             "unexpected vocabulary");

        m.embedding = raw(get("token_embd.weight", {Width, Vocab}, Q4K));
        m.head = matrix("output.weight", Width, Vocab, Q6K);
        m.norm = floats("output_norm.weight", Width);
        for (int i = 0; i < Layers; ++i) {
            const std::string b = "blk." + std::to_string(i) + ".";
            auto& layer = m.layers[i];
            layer.pre = floats(b + "attn_norm.weight", Width);
            layer.post = floats(b + "post_attention_norm.weight", Width);
            if (i % 4 == 3) load_attention(layer, b);
            else load_gdn(layer, b);
            load_moe(layer, b);
        }
        if (q) q->wait_and_throw();
    }
};
} // namespace

void check_model(const std::string& path) {
    Model m;
    Loader(path).read(m);
}
void load_model(const std::string& path, Model& model, Memory& mem, sycl::queue& q) {
    Loader(path, &mem, &q).read(model);
}
} // namespace strata::minicpmo
