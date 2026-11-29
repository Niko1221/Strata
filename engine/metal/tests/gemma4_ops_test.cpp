// metal/tests/gemma4_ops_test.cpp - unit tests for the Gemma4 GGUF layout
// (src/gemma4/gemma4_layout.{h,cpp}), the gguf_lite header guards it relies on, and
// the Metal kernels the forward dispatches (kernels/gemma4.metal, gemv.metal):
// each kernel is compared against an independent CPU computation on random inputs.
//
// Layout/synthetic-file parts need no GPU; the kernel parts need a Metal device.
// Prints FAIL lines and exits 1 on failure, "ok" otherwise.
#include "gemma4/gemma4_layout.h"

#include "gguf_lite.h"
#include "mtl_rt.h"
#include "ref_quant.h"

#include <sys/mman.h>
#include <unistd.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <cmath>
#include <limits>
#include <string>
#include <vector>

namespace {

int failures = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        ++failures;
        std::printf("FAIL: %s\n", what);
    }
}

void check_msg(bool ok, const std::string& what) { check(ok, what.c_str()); }

// Full-geometry synthetic file: real 26B-A4B-IT shapes/dtypes, zero payloads until filled.
struct Synth {
    gguf::File f;
    uint8_t* base = nullptr;
    size_t total = 0;

    void add(const std::string& name, std::vector<uint64_t> shape, int type, uint64_t& off) {
        uint64_t n = 1;
        for (uint64_t d : shape) n *= d;
        const uint64_t nb = n / (uint64_t)ref::block_elems(type) * (uint64_t)ref::block_bytes(type);
        gguf::Tensor t;
        t.name = name;
        t.shape = shape;
        t.type = type;
        t.offset = off;  // data section starts at 0 here
        t.bytes = nb;
        f.tensors[name] = t;
        off += nb;
    }

    bool build() {
        f.meta_str["general.architecture"] = "gemma4";
        f.meta_num["gemma4.block_count"] = 30;
        f.meta_num["gemma4.embedding_length"] = 2816;
        f.meta_num["gemma4.feed_forward_length"] = 2112;
        f.meta_num["gemma4.expert_feed_forward_length"] = 704;
        f.meta_num["gemma4.expert_count"] = 128;
        f.meta_num["gemma4.expert_used_count"] = 8;
        // No gemma4.vocab_size key in the real file: vocab comes from the embedding.
        f.meta_num["gemma4.attention.head_count"] = 16;
        f.meta_num["gemma4.attention.key_length"] = 512;
        f.meta_num["gemma4.attention.key_length_swa"] = 256;
        f.meta_num["gemma4.attention.sliding_window"] = 1024;
        f.meta_num["gemma4.final_logit_softcapping"] = 30;
        std::vector<double> kvs(30), pat(30);
        for (uint32_t l = 0; l < 30; ++l) {
            const bool swa = (l % 6 != 5);
            kvs[l] = swa ? 8 : 2;
            pat[l] = swa ? 1 : 0;
        }
        f.meta_num_vec["gemma4.attention.head_count_kv"] = kvs;
        f.meta_num_vec["gemma4.attention.sliding_window_pattern"] = pat;
        uint64_t off = 0;
        add("token_embd.weight", {2816, 262144}, ref::Q8_0, off);
        add("output_norm.weight", {2816}, ref::F32, off);
        add("rope_freqs.weight", {256}, ref::F32, off);  // model-level, shared by full layers
        for (uint32_t l = 0; l < 30; ++l) {
            const bool swa = (l % 6 != 5);
            const uint64_t hd = swa ? 256 : 512;
            const uint64_t nkv = swa ? 8 : 2;
            const std::string b = "blk." + std::to_string(l) + ".";
            add(b + "attn_norm.weight", {2816}, ref::F32, off);
            add(b + "attn_q.weight", {2816, 16 * hd}, ref::Q8_0, off);
            add(b + "attn_q_norm.weight", {hd}, ref::F32, off);
            add(b + "attn_k.weight", {2816, nkv * hd}, ref::Q8_0, off);
            add(b + "attn_k_norm.weight", {hd}, ref::F32, off);
            if (swa) add(b + "attn_v.weight", {2816, nkv * hd}, ref::Q8_0, off);
            add(b + "attn_output.weight", {16 * hd, 2816}, ref::Q8_0, off);
            add(b + "post_attention_norm.weight", {2816}, ref::F32, off);
            add(b + "ffn_norm.weight", {2816}, ref::F32, off);
            add(b + "ffn_gate.weight", {2816, 2112}, ref::Q8_0, off);
            add(b + "ffn_up.weight", {2816, 2112}, ref::Q8_0, off);
            add(b + "ffn_down.weight", {2112, 2816}, ref::Q8_0, off);
            add(b + "post_ffw_norm.weight", {2816}, ref::F32, off);
            add(b + "pre_ffw_norm_2.weight", {2816}, ref::F32, off);
            add(b + "post_ffw_norm_1.weight", {2816}, ref::F32, off);
            add(b + "post_ffw_norm_2.weight", {2816}, ref::F32, off);
            add(b + "ffn_gate_inp.weight", {2816, 128}, ref::F32, off);
            add(b + "ffn_gate_inp.scale", {2816}, ref::F32, off);
            add(b + "ffn_down_exps.scale", {128}, ref::F32, off);
            add(b + "layer_output_scale.weight", {1}, ref::F32, off);
            add(b + "ffn_gate_up_exps.weight", {2816, 1408, 128}, ref::Q4_K, off);
            add(b + "ffn_down_exps.weight", {704, 2816, 128}, l == 29 ? ref::Q8_0 : ref::Q5_0, off);
        }
        total = (size_t)off;
        base = (uint8_t*)mmap(nullptr, total, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
        if (base == MAP_FAILED) {
            base = nullptr;
            return false;
        }
        f.map = base;
        f.map_bytes = total;
        f.file_bytes = total;
        return true;
    }

    // Expert-index markers at every gate slice start, then ref::random_blocks fills
    // (distinct fixed seeds, so adjacent experts differ) for a few test experts.
    void fill_experts() {
        for (uint32_t l = 0; l < 30; ++l) {
            const gguf::Tensor* gu =
                f.find(("blk." + std::to_string(l) + ".ffn_gate_up_exps.weight").c_str());
            const uint64_t gs = 704 * ref::row_bytes(gu->type, 2816);
            for (uint32_t e = 0; e < 128; ++e) {
                uint32_t v = e;
                std::memcpy(base + gu->offset + (uint64_t)e * 2 * gs, &v, 4);
            }
        }
        const uint32_t layers[] = {0, 5, 29};
        const uint32_t experts[] = {0, 63, 127};
        for (uint32_t l : layers) {
            const gguf::Tensor* gu =
                f.find(("blk." + std::to_string(l) + ".ffn_gate_up_exps.weight").c_str());
            const gguf::Tensor* dn =
                f.find(("blk." + std::to_string(l) + ".ffn_down_exps.weight").c_str());
            const uint64_t gs = 704 * ref::row_bytes(gu->type, 2816);
            const uint64_t ds = 2816 * ref::row_bytes(dn->type, 704);
            for (uint32_t e : experts) {
                const uint64_t g = gu->offset + (uint64_t)e * 2 * gs;
                ref::random_blocks(gu->type, base + g, 704, 2816, 1000 + l * 100 + e);
                ref::random_blocks(gu->type, base + g + gs, 704, 2816, 2000 + l * 100 + e);
                ref::random_blocks(dn->type, base + dn->offset + (uint64_t)e * ds, 2816, 704,
                                   3000 + l * 100 + e);
            }
        }
    }
};

// --- tiny crafted GGUF files for the gguf_lite header guards ---

struct Writer {
    std::vector<uint8_t> b;
    void u32(uint32_t v) {
        for (int i = 0; i < 4; ++i) {
            b.push_back((uint8_t)(v & 0xff));
            v >>= 8;
        }
    }
    void u64(uint64_t v) {
        for (int i = 0; i < 8; ++i) {
            b.push_back((uint8_t)(v & 0xff));
            v >>= 8;
        }
    }
    void str(const std::string& s) {
        u64(s.size());
        b.insert(b.end(), s.begin(), s.end());
    }
    void raw(const void* p, size_t n) {
        const uint8_t* q = (const uint8_t*)p;
        b.insert(b.end(), q, q + n);
    }
};

struct Kv {
    std::string key;
    uint32_t type;  // 4=u32, 8=string, 9=array
    std::vector<uint8_t> val;  // pre-encoded value payload
};

struct Tn {
    std::string name;
    std::vector<uint64_t> shape;
    uint32_t type;
    uint64_t off;
};

std::vector<uint8_t> scalar_u32(uint32_t v) {
    Writer w;
    w.u32(v);
    return w.b;
}

std::vector<uint8_t> str_val(const std::string& s) {
    Writer w;
    w.str(s);
    return w.b;
}

std::vector<uint8_t> arr_u32(const std::vector<uint32_t>& v) {
    Writer w;
    w.u32(4);
    w.u64(v.size());
    for (uint32_t x : v) w.u32(x);
    return w.b;
}

std::vector<uint8_t> arr_bool(const std::vector<uint8_t>& v) {
    Writer w;
    w.u32(7);
    w.u64(v.size());
    for (uint8_t x : v) w.b.push_back(x);
    return w.b;
}

std::vector<uint8_t> arr_str(const std::vector<std::string>& v) {
    Writer w;
    w.u32(8);
    w.u64(v.size());
    for (const auto& s : v) w.str(s);
    return w.b;
}

// Assembles a minimal GGUF v3 file: header, 32-byte alignment, payload.
std::vector<uint8_t> build_gguf(const std::vector<Kv>& kvs, const std::vector<Tn>& tns,
                                const std::vector<uint8_t>& payload) {
    Writer w;
    w.u32(0x46554747u);
    w.u32(3);
    w.u64(tns.size());
    w.u64(kvs.size());
    for (const auto& kv : kvs) {
        w.str(kv.key);
        w.u32(kv.type);
        w.raw(kv.val.data(), kv.val.size());
    }
    for (const auto& t : tns) {
        w.str(t.name);
        w.u32((uint32_t)t.shape.size());
        for (uint64_t d : t.shape) w.u64(d);
        w.u32(t.type);
        w.u64(t.off);
    }
    while (w.b.size() % 32) w.b.push_back(0);
    w.raw(payload.data(), payload.size());
    return w.b;
}

bool write_tmp(const std::string& path, const std::vector<uint8_t>& bytes) {
    FILE* fp = std::fopen(path.c_str(), "wb");
    if (!fp) return false;
    const size_t n = std::fwrite(bytes.data(), 1, bytes.size(), fp);
    std::fclose(fp);
    return n == bytes.size();
}

// --- Metal kernel-vs-CPU op tests (the forward's dispatch golden) ------------------
// Independent double-precision CPU references on random inputs.  These localize a
// wrong kernel before any forward wiring is debugged.

struct G4AttnBatchT {
    uint32_t T, H, Hkv, hd;
    int32_t p0;
    uint32_t swa, ring_rows, k_stride;
};
struct G4TopkT {
    uint32_t T, N, K;
};
struct GemvArgsT {
    uint32_t n_in, n_out, n_tok, row_bytes, x_stride, y_stride;
};

static double vmax_diff(const float* a, const float* b, size_t n) {
    double m = 0.0;
    for (size_t i = 0; i < n; ++i) m = std::max(m, std::fabs((double)a[i] - (double)b[i]));
    return m;
}

static int gxkind(int t) {
    switch (t) {
        case ref::Q2_0: return 1;
        case ref::Q4_K:
        case ref::Q5_K: return 2;
        case ref::Q6_K:
        case ref::Q3_K:
        case ref::Q2_K: return 3;
        default: return 0;
    }
}

static void gpu_kernel_tests();
}  // namespace

int main() {
    using namespace strata::metal_gemma4;

    Synth s;
    check(s.build(), "synthetic file builds (anon mmap)");
    if (s.base == nullptr) {
        std::printf("FAILED\n");
        return 1;
    }
    s.fill_experts();

    // --- valid geometry parses ---
    Gemma4Layout lay;
    std::string err;
    check(Gemma4Layout::parse(s.f, lay, err), "valid synthetic file parses");
    if (!err.empty()) std::printf("  err was: %s\n", err.c_str());
    check(lay.n_layers == 30, "30 layers");
    check(lay.n_embd == 2816, "hidden 2816");
    check(lay.n_vocab == 262144, "vocab 262144");
    check(lay.n_expert == 128, "128 experts");
    check(lay.top_k == 8, "top-k 8");
    check(lay.ffn_shared == 2112, "shared FFN 2112");
    check(lay.ffn_exp == 704, "routed FFN 704");
    check(lay.final_softcap == 30.0, "softcap 30");
    check(lay.token_embd != nullptr && lay.output_norm != nullptr, "model-level dense present");
    check(lay.layers.size() == 30, "30 layer entries");
    for (uint32_t l = 0; l < 30; ++l) {
        const Gemma4Layer& L = lay.layers[l];
        const bool swa = (l % 6 != 5);
        char msg[128];
        std::snprintf(msg, sizeof msg, "layer %u swa flag", l);
        check(L.is_swa == swa, msg);
        std::snprintf(msg, sizeof msg, "layer %u kv heads", l);
        check(L.n_head_kv == (swa ? 8u : 2u), msg);
        std::snprintf(msg, sizeof msg, "layer %u head dim", l);
        check(L.head_dim == (swa ? 256u : 512u), msg);
        std::snprintf(msg, sizeof msg, "layer %u rope base", l);
        check(L.rope_base == (swa ? 10000.0 : 1000000.0), msg);
        std::snprintf(msg, sizeof msg, "layer %u swa window", l);
        check(L.swa_window == (swa ? 1024u : 0u), msg);
    std::snprintf(msg, sizeof msg, "layer %u dense present", l);
    check(L.dense.attn_q != nullptr && L.dense.attn_k != nullptr &&
                L.dense.ffn_gate_inp != nullptr && L.dense.ffn_down_exps_scale != nullptr &&
                L.dense.layer_output_scale != nullptr,
            msg);
        std::snprintf(msg, sizeof msg, "layer %u attn_v %s", l, swa ? "present" : "absent");
        check((L.dense.attn_v != nullptr) == swa, msg);
    }
    check(lay.rope_freqs != nullptr, "model-level rope_freqs present");

    // --- per-expert byte layout: Q4_K gate/up, Q5_0/Q8_0 down ---
    const uint64_t kGs = 704 * 1584;        // 1,115,136
    const uint64_t kStride = 2 * kGs;       // 2,230,272
    const uint64_t kDs = 2816 * 484;        // 1,362,944 (Q5_0)
    const uint64_t kDs29 = 2816 * 748;      // 2,106,368 (Q8_0)
    const Gemma4Layer& L0 = lay.layers[0];
    const Gemma4Layer& L29 = lay.layers[29];
    check(L0.gate_bytes == kGs && L0.up_bytes == kGs, "gs == us == 1115136");
    check(L0.fused_stride == kStride, "fused stride == 2230272");
    check(L0.down_stride == kDs, "layer 0 ds == 1362944 (Q5_0)");
    check(L29.down_stride == kDs29, "layer 29 ds == 2106368 (Q8_0)");
    check(L0.slot_bytes == kStride + kDs, "layer 0 slot == 3593216");
    check(L29.slot_bytes == kStride + kDs29, "layer 29 slot == 4336640");
    check(L0.slot_bytes != L29.slot_bytes, "layer 29 slot differs from layer 0");
    std::printf("  slot bytes: layer0=%llu layer29=%llu\n", (unsigned long long)L0.slot_bytes,
            (unsigned long long)L29.slot_bytes);

    // --- fused gate/up split: expert e's gate is the first gs bytes at base+e*stride ---
    const uint32_t tl[] = {0, 5, 29};
    const uint32_t te[] = {0, 63, 127};
    for (uint32_t l : tl) {
        const Gemma4Layer& L = lay.layers[l];
        const uint64_t gs = L.gate_bytes, st = L.fused_stride, ds = L.down_stride;
        for (uint32_t e : te) {
            char msg[128];
            std::snprintf(msg, sizeof msg, "layer %u expert %u gate split", l, e);
            check(std::memcmp(s.base + L.gate_offset(e), s.base + L.gate_up->offset + e * st, gs) == 0,
                  msg);
            std::snprintf(msg, sizeof msg, "layer %u expert %u up split", l, e);
            check(std::memcmp(s.base + L.up_offset(e),
                              s.base + L.gate_up->offset + e * st + gs, gs) == 0,
                  msg);
            // Adjacent experts differ, so a stride mixup cannot read the same bytes.
            const uint32_t adj = (e == 127) ? 126 : e + 1;
            std::snprintf(msg, sizeof msg, "layer %u expert %u gate differs from expert %u", l, e,
                          adj);
            check(std::memcmp(s.base + L.gate_offset(e),
                              s.base + L.gate_up->offset + (uint64_t)adj * st, gs) != 0,
                  msg);
        }
    }
    // Expert-index markers on unfilled experts pin gross stride errors everywhere.
    {
        const Gemma4Layer& L = lay.layers[0];
        uint32_t v = 0;
        std::memcpy(&v, s.base + L.gate_offset(5), 4);
        check(v == 5, "layer 0 expert 5 marker");
        const Gemma4Layer& L29l = lay.layers[29];
        std::memcpy(&v, s.base + L29l.gate_offset(100), 4);
        check(v == 100, "layer 29 expert 100 marker");
    }

    // --- geometry validation: every mismatch fails and names its key/tensor ---
    int neg = 0;
    auto expect_fail = [&](const char* what, const char* needle) {
        Gemma4Layout out;
        std::string e2;
        const bool ok = Gemma4Layout::parse(s.f, out, e2);
        char msg[256];
        std::snprintf(msg, sizeof msg, "negative #%d (%s) rejected", neg, what);
        check(!ok, msg);
        std::snprintf(msg, sizeof msg, "negative #%d (%s) names '%s'", neg, what, needle);
        check_msg(!ok && e2.find(needle) != std::string::npos, msg);
        if (ok || e2.find(needle) == std::string::npos)
            std::printf("  err was: %s\n", e2.c_str());
        ++neg;
    };
    {  // architecture gate
        auto v = s.f.meta_str["general.architecture"];
        s.f.meta_str["general.architecture"] = "qwen3";
        expect_fail("arch", "general.architecture");
        s.f.meta_str["general.architecture"] = v;
    }
    const struct {
        const char* key;
        double bad;
    } bad_nums[] = {
        {"gemma4.block_count", 31},
        {"gemma4.embedding_length", 2817},
        {"gemma4.feed_forward_length", 2113},
        {"gemma4.expert_feed_forward_length", 705},
        {"gemma4.expert_count", 256},
        {"gemma4.expert_used_count", 4},
        // No gemma4.vocab_size key: the vocab is the embedding width (see below).
        {"gemma4.attention.head_count", 8},
        {"gemma4.attention.key_length", 256},
        {"gemma4.attention.key_length_swa", 512},
        {"gemma4.attention.sliding_window", 2048},
        {"gemma4.final_logit_softcapping", 0},
    };
    for (const auto& bn : bad_nums) {
        auto v = s.f.meta_num[bn.key];
        s.f.meta_num[bn.key] = bn.bad;
        expect_fail(bn.key, bn.key);
        s.f.meta_num[bn.key] = v;
    }
    {
        s.f.meta_num["gemma4.attention.shared_kv_layers"] = 1;
        expect_fail("shared kv", "gemma4.attention.shared_kv_layers");
        s.f.meta_num.erase("gemma4.attention.shared_kv_layers");
    }
    {
        gguf::Tensor t;
        t.name = "per_layer_token_embd.weight";
        t.shape = {2816 * 30, 262144};
        t.type = ref::Q8_0;
        t.offset = 0;
        t.bytes = 0;
        s.f.tensors[t.name] = t;
        expect_fail("per-layer embd", "per_layer_token_embd.weight");
        s.f.tensors.erase(t.name);
    }
    {  // vocab is the embedding width: a narrower token_embd is rejected
        auto t = s.f.tensors["token_embd.weight"];
        s.f.tensors["token_embd.weight"].shape = {2816, 100000};
        expect_fail("vocab width", "token_embd.weight");
        s.f.tensors["token_embd.weight"] = t;
    }
    {
        auto v = s.f.meta_num_vec["gemma4.attention.head_count_kv"];
        s.f.meta_num_vec["gemma4.attention.head_count_kv"][0] = 2;  // sliding layer wants 8
        expect_fail("kv heads", "gemma4.attention.head_count_kv");
        s.f.meta_num_vec["gemma4.attention.head_count_kv"] = v;
    }
    {
        auto v = s.f.meta_num_vec["gemma4.attention.sliding_window_pattern"];
        s.f.meta_num_vec["gemma4.attention.sliding_window_pattern"] =
            std::vector<double>(30, 0.0);  // not 5 sliding + 1 full x5
        expect_fail("swa pattern", "gemma4.attention.sliding_window_pattern");
        s.f.meta_num_vec["gemma4.attention.sliding_window_pattern"] = v;
    }
    {
        auto t = s.f.tensors["blk.5.attn_q.weight"];
        s.f.tensors.erase("blk.5.attn_q.weight");
        expect_fail("missing tensor", "blk.5.attn_q.weight");
        s.f.tensors["blk.5.attn_q.weight"] = t;
    }
    {
        auto t = s.f.tensors["blk.0.attn_k.weight"];
        s.f.tensors["blk.0.attn_k.weight"].shape = {2816, 1023};
        expect_fail("attn_k shape", "blk.0.attn_k.weight");
        s.f.tensors["blk.0.attn_k.weight"] = t;
    }
    {
        auto t = s.f.tensors["blk.0.attn_v.weight"];
        s.f.tensors.erase("blk.0.attn_v.weight");  // sliding layers require attn_v
        expect_fail("missing attn_v", "blk.0.attn_v.weight");
        s.f.tensors["blk.0.attn_v.weight"] = t;
    }
    {
        gguf::Tensor t;
        t.name = "blk.5.attn_v.weight";  // full layers must not carry attn_v
        t.shape = {2816, 1024};
        t.type = ref::Q8_0;
        t.offset = 0;
        t.bytes = 0;
        s.f.tensors[t.name] = t;
        expect_fail("full-layer attn_v", "blk.5.attn_v.weight");
        s.f.tensors.erase(t.name);
    }
    {
        auto t = s.f.tensors["blk.7.ffn_gate_up_exps.weight"];
        s.f.tensors["blk.7.ffn_gate_up_exps.weight"].shape = {2816, 1408, 64};
        expect_fail("expert count shape", "blk.7.ffn_gate_up_exps.weight");
        s.f.tensors["blk.7.ffn_gate_up_exps.weight"] = t;
    }
    {
        auto t = s.f.tensors["rope_freqs.weight"];
        s.f.tensors.erase("rope_freqs.weight");  // shared by all full layers
        expect_fail("missing rope_freqs", "rope_freqs.weight");
        s.f.tensors["rope_freqs.weight"] = t;
    }

    // --- gguf_lite header guards on tiny crafted files ---
    char dir[] = "/tmp/gemma4_ops_XXXXXX";
    check(mkdtemp(dir) != nullptr, "mkdtemp");
    auto open_tmp = [&](const char* name, const std::vector<uint8_t>& bytes, gguf::File& f) {
        const std::string path = std::string(dir) + "/" + name;
        if (!write_tmp(path, bytes)) return false;
        std::string e2;
        return f.open(path, e2);
    };
    {  // T1: numeric arrays retained, other arrays skipped without materializing
        std::vector<Kv> kvs = {
            {"general.architecture", 8, str_val("gemma4")},
            {"gemma4.block_count", 5, scalar_u32(30)},
            {"gemma4.attention.head_count_kv", 9, arr_u32({8, 8, 2})},
            {"gemma4.attention.sliding_window_pattern", 9, arr_u32({1, 1, 0})},
            {"tokenizer.ggml.tokens", 9, arr_str({"a", "bb"})},
            {"test.other", 9, arr_u32({5, 6})},
        };
        std::vector<Tn> tns = {{"t0.weight", {4}, 0, 0}};
        std::vector<uint8_t> payload(16, 0);
        gguf::File f;
        check(open_tmp("t1.gguf", build_gguf(kvs, tns, payload), f), "T1 opens");
        check(f.meta_num_vec["gemma4.attention.head_count_kv"] == std::vector<double>({8, 8, 2}),
              "T1 head_count_kv retained");
        check(f.meta_num_vec["gemma4.attention.sliding_window_pattern"] ==
                  std::vector<double>({1, 1, 0}),
              "T1 swa pattern retained");
        check(f.meta_num_vec.find("test.other") == f.meta_num_vec.end(), "T1 other array skipped");
        check(f.meta_str["general.architecture"] == "gemma4", "T1 arch string");
        check(f.meta_num["gemma4.block_count"] == 30, "T1 scalar kept");
        check(f.find("t0.weight") != nullptr && f.find("t0.weight")->bytes == 16, "T1 tensor sized");
        check(f.dropped.empty(), "T1 nothing dropped");
    }
    {  // T2: declared array length exceeds the file -> open fails, no OOB read
        Writer vw;
        vw.u32(4);
        vw.u64(1ULL << 40);
        std::vector<Kv> kvs = {
            {"general.architecture", 8, str_val("gemma4")},
            {"gemma4.attention.head_count_kv", 9, vw.b},
        };
        std::vector<Tn> tns = {{"t0.weight", {4}, 0, 0}};
        gguf::File f;
        check(!open_tmp("t2.gguf", build_gguf(kvs, tns, {0}), f), "T2 overlong array rejected");
    }
    {  // T3: unknown block type -> tensor skipped, lookup is nullptr
        std::vector<Kv> kvs = {{"general.architecture", 8, str_val("gemma4")}};
        std::vector<Tn> tns = {{"ok.weight", {4}, 0, 0}, {"weird.weight", {32}, 999, 16}};
        std::vector<uint8_t> payload(16, 0);
        gguf::File f;
        check(open_tmp("t3.gguf", build_gguf(kvs, tns, payload), f), "T3 opens");
        check(f.find("ok.weight") != nullptr, "T3 good tensor kept");
        check(f.find("weird.weight") == nullptr, "T3 unknown type is nullptr");
    }
    {  // T4: tensor offset past EOF -> skipped
        std::vector<Kv> kvs = {{"general.architecture", 8, str_val("gemma4")}};
        std::vector<Tn> tns = {{"ok.weight", {4}, 0, 0}, {"far.weight", {4}, 0, 1ULL << 40}};
        std::vector<uint8_t> payload(16, 0);
        gguf::File f;
        check(open_tmp("t4.gguf", build_gguf(kvs, tns, payload), f), "T4 opens");
        check(f.find("far.weight") == nullptr, "T4 far offset is nullptr");
        check(f.find("ok.weight") != nullptr, "T4 good tensor kept");
    }
    {  // T5: bool array for a retained key -> kept as 0/1; string array -> absent, recorded
        std::vector<Kv> kvs = {
            {"general.architecture", 8, str_val("gemma4")},
            {"gemma4.attention.head_count_kv", 9, arr_bool({1, 0})},
            {"gemma4.attention.sliding_window_pattern", 9, arr_str({"x"})},
        };
        std::vector<Tn> tns = {{"t0.weight", {4}, 0, 0}};
        gguf::File f;
        check(open_tmp("t5.gguf", build_gguf(kvs, tns, std::vector<uint8_t>(16, 0)), f),
              "T5 opens");
        check(f.meta_num_vec["gemma4.attention.head_count_kv"] == std::vector<double>({1, 0}),
              "T5 bool array kept as 0/1");
        check(f.meta_num_vec.find("gemma4.attention.sliding_window_pattern") ==
                  f.meta_num_vec.end(),
              "T5 string array absent");
        check(!f.dropped.empty(), "T5 string array recorded");
    }
    {  // T6: overflowing shape product -> tensor skipped, no crash
        std::vector<Kv> kvs = {{"general.architecture", 8, str_val("gemma4")}};
        std::vector<Tn> tns = {
            {"big.weight", {0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL}, 0, 0}};
        gguf::File f;
        check(open_tmp("t6.gguf", build_gguf(kvs, tns, {}), f), "T6 opens");
        check(f.find("big.weight") == nullptr, "T6 overflowing shape is nullptr");
    }
    {  // T7: partial block (31 Q8_0 elts) -> unsizable, skipped
        std::vector<Kv> kvs = {{"general.architecture", 8, str_val("gemma4")}};
        std::vector<Tn> tns = {{"part.weight", {31}, 8, 0}};
        gguf::File f;
        check(open_tmp("t7.gguf", build_gguf(kvs, tns, {}), f), "T7 opens");
        check(f.find("part.weight") == nullptr, "T7 partial block is nullptr");
    }
    gpu_kernel_tests();

    std::printf("\n%s\n", failures ? "FAILED" : "ok");
    return failures ? 1 : 0;
}
namespace {
static void gpu_kernel_tests() {
    mtl::Context cx;
    std::string why;
    int lib_g4 = cx.compile_try({"gemma4.metal"}, "#define NO_GGML_COMMON 1\n", false, &why);
    check(lib_g4 >= 0, "gpu: gemma4.metal compiles");
    if (lib_g4 < 0) {
        std::printf("  compile log: %s\n", why.c_str());
        return;
    }
    int lib_gmv = cx.compile_try({"quant.metal", "units.metal", "gemv.metal"},
                                 "#define GEMV_TYPES GV_SET(0) GV_SET(6) GV_SET(8) GV_SET(12)\n",
                                 false, &why);
    check(lib_gmv >= 0, "gpu: quant/units/gemv compile (F32/Q5_0/Q8_0/Q4_K)");
    if (lib_gmv < 0) {
        std::printf("  compile log: %s\n", why.c_str());
        return;
    }

    {  // g4_rms_norm vs double-precision RMSNorm (n = 2816, the model width)
        const uint32_t n = 2816;
        std::vector<float> x(n), w(n), y(n), r(n);
        ref::Rng rng(1234);
        for (uint32_t i = 0; i < n; ++i) {
            x[i] = rng.sym() * 2.0f;
            w[i] = 0.5f + rng.uni();
        }
        mtl::Buffer bx = cx.alloc(n * 4), bw = cx.alloc(n * 4), by = cx.alloc(n * 4);
        std::memcpy(bx.ptr, x.data(), n * 4);
        std::memcpy(bw.ptr, w.data(), n * 4);
        mtl::Pipeline p = cx.pipeline(lib_g4, "g4_rms_norm");
        const float eps = 1e-6f;
        mtl::Dispatch d;
        d.p = &p;
        d.args = {mtl::Arg::B(bx), mtl::Arg::B(bw), mtl::Arg::B(by), mtl::Arg::V(n),
                  mtl::Arg::V(eps)};
        d.grid[0] = 1;
        d.tg[0] = 256;
        d.tg_mem = 256 * 4;
        cx.run({d});
        std::memcpy(y.data(), by.ptr, n * 4);
        double s = 0.0;
        for (uint32_t i = 0; i < n; ++i) s += (double)x[i] * x[i];
        const double g = 1.0 / std::sqrt(s / n + 1e-6);
        for (uint32_t i = 0; i < n; ++i) r[i] = (float)((double)x[i] * g * w[i]);
        const double md = vmax_diff(y.data(), r.data(), n);
        std::printf("  rms_norm maxdiff=%.3g\n", md);
        check(md < 1e-5, "gpu: g4_rms_norm matches CPU");
    }

    {  // g4_geglu vs double-precision GELU-tanh product
        const uint32_t n = 3 * 704;
        std::vector<float> g(n), u(n), h(n), r(n);
        ref::Rng rng(77);
        for (uint32_t i = 0; i < n; ++i) {
            g[i] = rng.sym() * 3.0f;
            u[i] = rng.sym() * 2.0f;
        }
        mtl::Buffer bg = cx.alloc(n * 4), bu = cx.alloc(n * 4), bh = cx.alloc(n * 4);
        std::memcpy(bg.ptr, g.data(), n * 4);
        std::memcpy(bu.ptr, u.data(), n * 4);
        mtl::Pipeline p = cx.pipeline(lib_g4, "g4_geglu");
        mtl::Dispatch d;
        d.p = &p;
        d.args = {mtl::Arg::B(bg), mtl::Arg::B(bu), mtl::Arg::B(bh), mtl::Arg::V(n)};
        d.grid[0] = (n + 255) / 256;
        d.tg[0] = 256;
        cx.run({d});
        std::memcpy(h.data(), bh.ptr, n * 4);
        for (uint32_t i = 0; i < n; ++i) {
            const double xd = g[i];
            const double c = 0.7978845608028654 * xd * (1.0 + 0.044715 * xd * xd);
            r[i] = (float)(0.5 * xd * (1.0 + std::tanh(c)) * (double)u[i]);
        }
        const double md = vmax_diff(h.data(), r.data(), n);
        std::printf("  geglu maxdiff=%.3g\n", md);
        check(md < 1e-6, "gpu: g4_geglu matches CPU");
    }
    {  // g4_rope_neox vs the direct angle formula (full n_rot=512, sliding n_rot=256)
        auto rope_case = [&](uint32_t hd, uint32_t n_rot, float base, int pos,
                             const float* factors, const char* name, double tol) {
            std::vector<float> x(hd), y(hd), r(hd);
            ref::Rng rng(900 + (uint64_t)(pos >= 0 ? pos : -pos));
            for (uint32_t i = 0; i < hd; ++i) x[i] = rng.sym();
            mtl::Buffer bx = cx.alloc(hd * 4), by = cx.alloc(hd * 4), bf = cx.alloc(hd * 2);
            std::memcpy(bx.ptr, x.data(), hd * 4);
            if (factors) std::memcpy(bf.ptr, factors, (n_rot / 2) * 4);
            mtl::Pipeline p = cx.pipeline(lib_g4, "g4_rope_neox");
            const uint32_t has = factors ? 1u : 0u;
            const int32_t ipos = pos;
            mtl::Dispatch d;
            d.p = &p;
            d.args = {mtl::Arg::B(bx), mtl::Arg::B(by), mtl::Arg::V(hd), mtl::Arg::V(n_rot),
                      mtl::Arg::V(base), mtl::Arg::V(ipos), mtl::Arg::V(has), mtl::Arg::B(bf)};
            d.grid[0] = (hd + 255) / 256;
            d.tg[0] = 256;
            cx.run({d});
            std::memcpy(y.data(), by.ptr, hd * 4);
            const uint32_t hh = n_rot / 2;
            for (uint32_t i = 0; i < hd; ++i) r[i] = x[i];
            for (uint32_t j = 0; j < hh; ++j) {
                // Float arithmetic like the engine's CPU reference (float trig at
                // large positions differs from double trig by ~1e-4; both paths agree).
                const float ff = factors ? factors[j] : 1.0f;
                const float ang =
                    (float)pos * std::pow(base, -2.0f * (float)j / (float)n_rot) / ff;
                const float c = std::cos(ang), s = std::sin(ang);
                const float a = x[j], b = x[j + hh];
                r[j] = a * c - b * s;
                r[j + hh] = a * s + b * c;
            }
            const double md = vmax_diff(y.data(), r.data(), hd);
            std::printf("  rope %s maxdiff=%.3g\n", name, md);
            char msg[128];
            std::snprintf(msg, sizeof msg, "gpu: g4_rope_neox matches CPU (%s)", name);
            check(md < tol, msg);
        };
        std::vector<float> fac(256);
        ref::Rng rf(41);
        for (int i = 0; i < 256; ++i) fac[(size_t)i] = 0.5f + rf.uni() * 1.5f;
        // Tight at small positions (exact formula); loose at pos 2057/1030 where
        // float trig argument reduction differs between Metal and libm (~1e-4).
        rope_case(512, 512, 1000000.0f, 37, fac.data(), "full n_rot=512 pos=37", 1e-5);
        rope_case(512, 512, 1000000.0f, 2057, fac.data(), "full n_rot=512 pos=2057", 1e-3);
        rope_case(256, 256, 10000.0f, 40, nullptr, "sliding n_rot=256 pos=40", 1e-5);
        rope_case(256, 256, 10000.0f, 1030, nullptr, "sliding n_rot=256 pos=1030", 5e-4);
    }

    // Direct softmax attention over F16 KV rows (the golden both attn paths use).
    auto attn_ref = [](const float* q, float* o, uint32_t hd,
                        const std::vector<std::pair<const uint16_t*, const uint16_t*>>& rows) {
        std::vector<double> sc(rows.size());
        for (size_t s = 0; s < rows.size(); ++s) {
            double dot = 0.0;
            for (uint32_t i = 0; i < hd; ++i) dot += (double)q[i] * ref::f16_to_f32(rows[s].first[i]);
            sc[s] = dot;
        }
        double m = sc[0];
        for (size_t s = 1; s < rows.size(); ++s) m = std::max(m, sc[s]);
        double sum = 0.0;
        for (size_t s = 0; s < rows.size(); ++s) {
            sc[s] = std::exp(sc[s] - m);
            sum += sc[s];
        }
        for (uint32_t i = 0; i < hd; ++i) {
            double acc = 0.0;
            for (size_t s = 0; s < rows.size(); ++s) acc += sc[s] * ref::f16_to_f32(rows[s].second[i]);
            o[i] = (float)(acc / sum);
        }
    };

    {  // g4_attn 3-pass (max/sum/head) on a sliding ring with wraparound
        const uint32_t hd = 64, hkv = 2, H = 2, T = 2, ring_rows = 8;
        const uint32_t k_stride = hkv * hd;
        const int p0 = 10, k0 = 6;  // history 6..9 in ring, queries at 10,11
        std::vector<float> q((size_t)T * H * hd);
        ref::Rng rng(600);
        for (auto& v : q) v = rng.sym() * 0.5f;
        std::vector<uint16_t> ring((size_t)ring_rows * k_stride), vring((size_t)ring_rows * k_stride);
        std::vector<uint16_t> stg((size_t)T * k_stride), vstg((size_t)T * k_stride);
        for (int s = k0; s < p0; ++s) {
            const size_t slot = (size_t)((uint32_t)s % ring_rows) * k_stride;
            for (uint32_t i = 0; i < k_stride; ++i) {
                ring[slot + i] = ref::f32_to_f16(rng.sym());
                vring[slot + i] = ref::f32_to_f16(rng.sym());
            }
        }
        for (size_t i = 0; i < stg.size(); ++i) {
            stg[i] = ref::f32_to_f16(rng.sym());
            vstg[i] = ref::f32_to_f16(rng.sym());
        }
        mtl::Buffer bq = cx.alloc(q.size() * 4), bmx = cx.alloc(4), bsm = cx.alloc(4),
                      bo = cx.alloc((size_t)H * hd * 4);
        std::memcpy(bq.ptr, q.data(), q.size() * 4);
        mtl::Pipeline pmax = cx.pipeline(lib_g4, "g4_attn_max");
        mtl::Pipeline psum = cx.pipeline(lib_g4, "g4_attn_sum");
        mtl::Pipeline phd = cx.pipeline(lib_g4, "g4_attn_head");
        double worst = 0.0;
        const float scale = 1.0f;
        for (uint32_t t = 0; t < T; ++t) {
            for (uint32_t h = 0; h < H; ++h) {
                const uint32_t kh = h * hkv / H;
                std::vector<std::pair<const uint16_t*, const uint16_t*>> rows;
                for (int s = k0; s <= p0 + (int)t; ++s) {
                    if (s < p0) {
                        const size_t slot = (size_t)((uint32_t)s % ring_rows) * k_stride;
                        rows.emplace_back(ring.data() + slot + kh * hd, vring.data() + slot + kh * hd);
                    } else {
                        const size_t slot = (size_t)((uint32_t)(s - p0)) * k_stride;
                        rows.emplace_back(stg.data() + slot + kh * hd, vstg.data() + slot + kh * hd);
                    }
                }
                // The 3-pass kernels read one contiguous KV range; the forward feeds
                // them the visible rows concatenated (ring part, then staging part).
                std::vector<uint16_t> ck(rows.size() * hd), cv(rows.size() * hd);
                for (size_t s = 0; s < rows.size(); ++s) {
                    std::memcpy(ck.data() + s * hd, rows[s].first, hd * 2);
                    std::memcpy(cv.data() + s * hd, rows[s].second, hd * 2);
                }
                mtl::Buffer bck = cx.alloc(ck.size() * 2), bcv = cx.alloc(cv.size() * 2);
                std::memcpy(bck.ptr, ck.data(), ck.size() * 2);
                std::memcpy(bcv.ptr, cv.data(), cv.size() * 2);
                const int32_t kk0 = 0, kk1 = (int32_t)rows.size();
                const uint32_t kvst = hd;
                std::vector<float> o(hd), r(hd);
                mtl::Dispatch dmax, dsum, dhd;
                dmax.p = &pmax;
                dmax.args = {mtl::Arg::B(bq, ((size_t)t * H + h) * hd * 4), mtl::Arg::B(bck),
                             mtl::Arg::B(bmx), mtl::Arg::V(hd), mtl::Arg::V(kvst), mtl::Arg::V(kk0),
                             mtl::Arg::V(kk1), mtl::Arg::V(scale)};
                dmax.grid[0] = 1;
                dmax.tg[0] = 32;
                dsum.p = &psum;
                dsum.grid[0] = 1;
                dsum.tg[0] = 32;
                cx.run({dmax});
                // The sum pass needs the max pass's output as an inline scalar.
                dsum.args = {mtl::Arg::B(bq, ((size_t)t * H + h) * hd * 4), mtl::Arg::B(bck),
                             mtl::Arg::B(bsm), mtl::Arg::V(hd), mtl::Arg::V(kvst), mtl::Arg::V(kk0),
                             mtl::Arg::V(kk1), mtl::Arg::V(scale),
                             mtl::Arg::V(*static_cast<float*>(bmx.ptr))};
                cx.run({dsum});
                dhd.p = &phd;
                dhd.args = {mtl::Arg::B(bq, ((size_t)t * H + h) * hd * 4), mtl::Arg::B(bck),
                            mtl::Arg::B(bcv), mtl::Arg::B(bo), mtl::Arg::V(hd), mtl::Arg::V(kvst),
                            mtl::Arg::V(kk0), mtl::Arg::V(kk1), mtl::Arg::V(scale),
                            mtl::Arg::V(*static_cast<float*>(bmx.ptr)),
                            mtl::Arg::V(*static_cast<float*>(bsm.ptr))};
                dhd.grid[0] = (hd + 31) / 32;
                dhd.tg[0] = 32;
                cx.run({dhd});
                std::memcpy(o.data(), bo.ptr, hd * 4);
                attn_ref(q.data() + ((size_t)t * H + h) * hd, r.data(), hd, rows);
                worst = std::max(worst, vmax_diff(o.data(), r.data(), hd));
            }
        }
        std::printf("  attn3 sliding-ring maxdiff=%.3g\n", worst);
        check(worst < 2e-5, "gpu: g4_attn 3-pass matches CPU (sliding ring)");
    }
    {  // g4_attn_batch: full + sliding (1024-window wrap at pos >= 1024)
        auto batch_case = [&](uint32_t hd, uint32_t hkv, uint32_t H, uint32_t T, int p0,
                               uint32_t ring_rows, uint32_t swa, const char* name) {
            const uint32_t k_stride = hkv * hd;
            const int klo0 = swa ? std::max(0, p0 - 1023) : 0;
            (void)klo0;
            std::vector<float> q((size_t)T * H * hd);
            ref::Rng rng(700 + (uint64_t)p0);
            for (auto& v : q) v = rng.sym() * 0.5f;
            std::vector<uint16_t> ring((size_t)ring_rows * k_stride, 0),
                vring((size_t)ring_rows * k_stride, 0);
            for (int s = 0; s < p0; ++s) {
                const size_t slot = (size_t)((uint32_t)s % ring_rows) * k_stride;
                for (uint32_t i = 0; i < k_stride; ++i) {
                    ring[slot + i] = ref::f32_to_f16(rng.sym());
                    vring[slot + i] = ref::f32_to_f16(rng.sym());
                }
            }
            std::vector<uint16_t> stg((size_t)T * k_stride), vstg((size_t)T * k_stride);
            for (size_t i = 0; i < stg.size(); ++i) {
                stg[i] = ref::f32_to_f16(rng.sym());
                vstg[i] = ref::f32_to_f16(rng.sym());
            }
            mtl::Buffer bq = cx.alloc(q.size() * 4), bks = cx.alloc(stg.size() * 2),
                          bvs = cx.alloc(vstg.size() * 2), bkr = cx.alloc(ring.size() * 2),
                          bvr = cx.alloc(vring.size() * 2), bo = cx.alloc(q.size() * 4);
            std::memcpy(bq.ptr, q.data(), q.size() * 4);
            std::memcpy(bks.ptr, stg.data(), stg.size() * 2);
            std::memcpy(bvs.ptr, vstg.data(), vstg.size() * 2);
            std::memcpy(bkr.ptr, ring.data(), ring.size() * 2);
            std::memcpy(bvr.ptr, vring.data(), vring.size() * 2);
            mtl::Pipeline p = cx.pipeline(lib_g4, "g4_attn_batch");
            G4AttnBatchT a{T, H, hkv, hd, p0, swa, ring_rows, k_stride};
            mtl::Dispatch d;
            d.p = &p;
            d.args = {mtl::Arg::B(bq), mtl::Arg::B(bks), mtl::Arg::B(bvs), mtl::Arg::B(bkr),
                      mtl::Arg::B(bvr), mtl::Arg::B(bo), mtl::Arg::V(a)};
            d.grid[0] = T * H;
            d.tg[0] = 32;
            cx.run({d});
            std::vector<float> o(q.size());
            std::memcpy(o.data(), bo.ptr, o.size() * 4);
            double worst = 0.0;
            std::vector<float> r(hd);
            for (uint32_t t = 0; t < T; ++t) {
                const int pos = p0 + (int)t;
                const int lo = swa ? std::max(0, pos - 1023) : 0;
                for (uint32_t h = 0; h < H; ++h) {
                    const uint32_t kh = h * hkv / H;
                    std::vector<std::pair<const uint16_t*, const uint16_t*>> rows;
                    for (int s = lo; s <= pos; ++s) {
                        if (s < p0) {
                            const size_t slot = (size_t)((uint32_t)s % ring_rows) * k_stride;
                            rows.emplace_back(ring.data() + slot + kh * hd,
                                              vring.data() + slot + kh * hd);
                        } else {
                            const size_t slot = (size_t)((uint32_t)(s - p0)) * k_stride;
                            rows.emplace_back(stg.data() + slot + kh * hd, vstg.data() + slot + kh * hd);
                        }
                    }
                    attn_ref(q.data() + ((size_t)t * H + h) * hd, r.data(), hd, rows);
                    worst = std::max(
                        worst, vmax_diff(o.data() + ((size_t)t * H + h) * hd, r.data(), hd));
                }
            }
            std::printf("  attn_batch %s maxdiff=%.3g\n", name, worst);
            char msg[128];
            std::snprintf(msg, sizeof msg, "gpu: g4_attn_batch matches CPU (%s)", name);
            check(worst < 2e-5, msg);
        };
        batch_case(64, 2, 4, 3, 6, 64, 0, "full hd=64");
        batch_case(256, 8, 16, 2, 1026, 1024, 1, "sliding hd=256 wrap");
    }

    // gemv for the forward's four dtypes vs dequantize + double dot.
    auto gemv_case = [&](int type, uint32_t n_in, const char* name, double tol) {
        const uint32_t n_out = 64, T = 3;
        const size_t rb = ref::row_bytes(type, (int)n_in);
        std::vector<uint8_t> w((size_t)n_out * rb);
        ref::random_blocks(type, w.data(), (int)n_out, (int)n_in, 999, 0.02f);
        std::vector<float> x((size_t)T * n_in);
        ref::Rng rng(31337 + (uint64_t)type);
        for (auto& v : x) v = rng.sym();
        const uint32_t plane = T * n_in;
        std::vector<float> xp((size_t)4 * plane + plane / 16, 0.0f);
        std::memcpy(xp.data(), x.data(), x.size() * 4);
        mtl::Buffer bW = cx.alloc(w.size()), bx = cx.alloc(x.size() * 4),
                      bxp = cx.alloc(xp.size() * 4), by = cx.alloc((size_t)T * n_out * 4);
        std::memcpy(bW.ptr, w.data(), w.size());
        std::memcpy(bx.ptr, x.data(), x.size() * 4);
        std::memcpy(bxp.ptr, xp.data(), xp.size() * 4);
        std::vector<mtl::Dispatch> prep;
        mtl::Pipeline px;  // hoisted: prep's d.p must outlive the dispatch build
        if (gxkind(type) != 0) {
            px = cx.pipeline(lib_gmv, "xprep");
            mtl::Dispatch d;
            d.p = &px;
            d.args = {mtl::Arg::B(bx), mtl::Arg::B(bxp), mtl::Arg::V(n_in), mtl::Arg::V(T)};
            d.grid[0] = (n_in / 16 * T + 255) / 256;
            d.tg[0] = 256;
            prep.push_back(d);
        }
        const std::string fn = "gemv_" + std::to_string(type) + "_32_1_4_1";
        mtl::Pipeline pg = cx.pipeline(lib_gmv, fn, mtl::Constants().i(0, (int)T));
        mtl::require_fit(pg, 128, fn.c_str());
        GemvArgsT ga{n_in, n_out, T, (uint32_t)rb, n_in, n_out};
        mtl::Dispatch d;
        d.p = &pg;
        const uint32_t k = (uint32_t)gxkind(type);
        d.args = {mtl::Arg::B(bW), mtl::Arg::B(bxp, (size_t)4 * k * plane),
                  mtl::Arg::B(bxp, (size_t)16 * plane), mtl::Arg::B(by), mtl::Arg::V(ga)};
        d.grid[0] = (n_out + 3) / 4;
        d.tg[0] = 128;
        prep.push_back(d);
        cx.run(prep);
        std::vector<float> y((size_t)T * n_out);
        std::memcpy(y.data(), by.ptr, y.size() * 4);
        std::vector<float> tmp(n_in), r((size_t)T * n_out, 0.0f);
        double worst = 0.0;
        for (uint32_t t = 0; t < T; ++t) {
            for (uint32_t o = 0; o < n_out; ++o) {
                ref::dequant(type, w.data() + (size_t)o * rb, tmp.data(), n_in);
                double dot = 0.0;
                for (uint32_t i = 0; i < n_in; ++i) dot += (double)tmp[i] * x[(size_t)t * n_in + i];
                r[(size_t)t * n_out + o] = (float)dot;
            }
        }
        worst = vmax_diff(y.data(), r.data(), y.size());
        std::printf("  gemv %s maxdiff=%.3g\n", name, worst);
        char msg[128];
        std::snprintf(msg, sizeof msg, "gpu: gemv matches CPU (%s)", name);
        check(worst < tol, msg);
    };
    gemv_case(ref::F32, 128, "F32", 1e-4);
    gemv_case(ref::Q8_0, 128, "Q8_0", 1e-4);
    gemv_case(ref::Q5_0, 128, "Q5_0", 2e-4);
    gemv_case(ref::Q4_K, 256, "Q4_K", 5e-4);

    {  // g4_topk8: selected set equals the CPU sort's top-8, weights renormalized
        const uint32_t T = 4, N = 128, K = 8;
        std::vector<float> lg((size_t)T * N);
        ref::Rng rng(2024);
        for (auto& v : lg) v = rng.sym() * 5.0f;
        lg[3] = 20.0f;
        lg[(size_t)2 * N + 7] = 15.0f;
        mtl::Buffer bl = cx.alloc(lg.size() * 4), bi = cx.alloc((size_t)T * K * 4),
                      bw = cx.alloc((size_t)T * K * 4);
        std::memcpy(bl.ptr, lg.data(), lg.size() * 4);
        mtl::Pipeline p = cx.pipeline(lib_g4, "g4_topk8");
        G4TopkT a{T, N, K};
        mtl::Dispatch d;
        d.p = &p;
        d.args = {mtl::Arg::B(bl), mtl::Arg::B(bi), mtl::Arg::B(bw), mtl::Arg::V(a)};
        d.grid[0] = T;
        d.tg[0] = 32;
        cx.run({d});
        std::vector<int32_t> ids((size_t)T * K);
        std::vector<float> w((size_t)T * K);
        std::memcpy(ids.data(), bi.ptr, ids.size() * 4);
        std::memcpy(w.data(), bw.ptr, w.size() * 4);
        bool ok = true;
        for (uint32_t t = 0; t < T; ++t) {
            std::vector<uint32_t> order(N);
            for (uint32_t i = 0; i < N; ++i) order[i] = i;
            std::sort(order.begin(), order.end(),
                      [&](uint32_t a, uint32_t b) { return lg[(size_t)t * N + a] > lg[(size_t)t * N + b]; });
            std::vector<int> want(order.begin(), order.begin() + K);
            std::vector<int> got(ids.begin() + (size_t)t * K, ids.begin() + (size_t)(t + 1) * K);
            std::sort(want.begin(), want.end());
            std::sort(got.begin(), got.end());
            if (want != got) ok = false;
            double sum = 0.0;
            for (uint32_t j = 0; j < K; ++j) sum += w[(size_t)t * K + j];
            if (std::fabs(sum - 1.0) > 1e-6) ok = false;
            uint32_t am = 0;
            for (uint32_t j = 1; j < K; ++j)
                if (w[(size_t)t * K + j] > w[(size_t)t * K + am]) am = j;
            if (ids[(size_t)t * K + am] != (int32_t)order[0]) ok = false;
        }
        check(ok, "gpu: g4_topk8 selects the top-8 with renormalized weights");
    }

    {  // glue: cvt/copy are exact
        const uint32_t n = 1024;
        std::vector<float> x(n);
        ref::Rng rng(5150);
        for (auto& v : x) v = rng.sym() * 100.0f;
        x[0] = std::numeric_limits<float>::infinity();
        x[1] = -std::numeric_limits<float>::infinity();
        mtl::Buffer bx = cx.alloc(n * 4), bh = cx.alloc(n * 2), by = cx.alloc(n * 4);
        std::memcpy(bx.ptr, x.data(), n * 4);
        mtl::Pipeline pc = cx.pipeline(lib_g4, "g4_cvt_f16");
        mtl::Dispatch d;
        d.p = &pc;
        d.args = {mtl::Arg::B(bx), mtl::Arg::B(bh), mtl::Arg::V(n)};
        d.grid[0] = (n + 255) / 256;
        d.tg[0] = 256;
        cx.run({d});
        std::vector<uint16_t> h(n);
        std::memcpy(h.data(), bh.ptr, n * 2);
        bool ok = true;
        for (uint32_t i = 0; i < n; ++i)
            if (h[i] != ref::f32_to_f16(x[i])) ok = false;
        check(ok, "gpu: g4_cvt_f16 matches ref::f32_to_f16");
        mtl::Pipeline py = cx.pipeline(lib_g4, "g4_copy");
        mtl::Dispatch d2;
        d2.p = &py;
        d2.args = {mtl::Arg::B(bx), mtl::Arg::B(by), mtl::Arg::V(n)};
        d2.grid[0] = (n + 255) / 256;
        d2.tg[0] = 256;
        cx.run({d2});
        ok = std::memcmp(by.ptr, x.data(), n * 4) == 0;
        check(ok, "gpu: g4_copy is exact");
    }
}
}  // namespace
