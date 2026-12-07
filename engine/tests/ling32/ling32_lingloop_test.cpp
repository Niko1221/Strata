// tests/ling32/ling32_lingloop_test.cpp - CPU unit tests for LingLoop (bailingmoe3_loop):
//   1. ModelFamily architecture mapping for bailingmoe3 / bailingmoe3_loop
//   2. Cfg loop slot geometry (standard Ling-3.2-Air vs LingLoop 24L core [4..20) x 2)
//   3. S_K encoder (S4_K / S5_K / S6_K / S8_K) round-trip accuracy
//   4. Looped .strata v1.1 fixture manifest & tensor loading (Q-LoRA + loop_adapter)
//   5. Direct zero-ggml GGUF loader (bailingmoe3_loop): metadata, ssm_a log(), kv_b_proj transpose,
//      FWHT-128 + S_K routed expert transcoding orthogonality, and RankTable compatibility
#include "strata/artifact/model_family.hpp"
#include "strata/ling32/ling32_file.hpp"
#include "strata/ling32/ling32_sk.hpp"
#include "strata/ling32/ling32_tier_planner.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

using namespace strata::ling32;

namespace {

int g_fail = 0;
#define CHECK(cond, msg)                                                                        \
    do {                                                                                        \
        if (!(cond)) {                                                                          \
            std::fprintf(stderr, "FAIL (%s:%d): %s\n", __FILE__, __LINE__, msg);                \
            ++g_fail;                                                                           \
        }                                                                                       \
    } while (0)

// Minimal GGUF v3 writer for synthetic bailingmoe3_loop unit testing (no external deps).
class MiniGgufWriter {
public:
    void add_str(const std::string& k, const std::string& v) {
        append_str(kv_, k);
        append_u32(kv_, 8);  // GGUF_TYPE_STRING
        append_str(kv_, v);
        ++n_kv_;
    }
    void add_u32(const std::string& k, uint32_t v) {
        append_str(kv_, k);
        append_u32(kv_, 4);  // GGUF_TYPE_UINT32
        append_u32(kv_, v);
        ++n_kv_;
    }
    void add_f32(const std::string& k, float v) {
        append_str(kv_, k);
        append_u32(kv_, 6);  // GGUF_TYPE_FLOAT32
        uint32_t u = 0;
        std::memcpy(&u, &v, 4);
        append_u32(kv_, u);
        ++n_kv_;
    }
    void add_u32_array(const std::string& k, const std::vector<uint32_t>& vs) {
        append_str(kv_, k);
        append_u32(kv_, 9);  // GGUF_TYPE_ARRAY
        append_u32(kv_, 4);  // elem type UINT32
        append_u64(kv_, vs.size());
        for (uint32_t v : vs) append_u32(kv_, v);
        ++n_kv_;
    }
    void add_f32_tensor(const std::string& name, const std::vector<uint64_t>& shape, const std::vector<float>& data) {
        const size_t align = 32;
        while (blob_.size() % align) blob_.push_back(0);
        const uint64_t off = blob_.size();
        const size_t nbytes = data.size() * 4;
        blob_.resize(blob_.size() + nbytes);
        if (nbytes) std::memcpy(blob_.data() + off, data.data(), nbytes);
        append_str(tinfo_, name);
        append_u32(tinfo_, static_cast<uint32_t>(shape.size()));
        for (uint64_t d : shape) append_u64(tinfo_, d);
        append_u32(tinfo_, 0);  // F32
        append_u64(tinfo_, off);
        ++n_tensors_;
    }
    bool write(const std::string& path) const {
        std::vector<uint8_t> hdr;
        hdr.push_back('G'); hdr.push_back('G'); hdr.push_back('U'); hdr.push_back('F');
        append_u32(hdr, 3);  // version 3
        append_u64(hdr, n_tensors_);
        append_u64(hdr, n_kv_);
        hdr.insert(hdr.end(), kv_.begin(), kv_.end());
        hdr.insert(hdr.end(), tinfo_.begin(), tinfo_.end());
        while (hdr.size() % 32) hdr.push_back(0);
        std::ofstream f(path, std::ios::binary);
        f.write(reinterpret_cast<const char*>(hdr.data()), static_cast<std::streamsize>(hdr.size()));
        f.write(reinterpret_cast<const char*>(blob_.data()), static_cast<std::streamsize>(blob_.size()));
        return static_cast<bool>(f);
    }

private:
    static void append_u32(std::vector<uint8_t>& b, uint32_t v) {
        const size_t p = b.size();
        b.resize(p + 4);
        std::memcpy(b.data() + p, &v, 4);
    }
    static void append_u64(std::vector<uint8_t>& b, uint64_t v) {
        const size_t p = b.size();
        b.resize(p + 8);
        std::memcpy(b.data() + p, &v, 8);
    }
    static void append_str(std::vector<uint8_t>& b, const std::string& s) {
        append_u64(b, s.size());
        b.insert(b.end(), s.begin(), s.end());
    }
    uint64_t n_kv_ = 0, n_tensors_ = 0;
    std::vector<uint8_t> kv_, tinfo_, blob_;
};

std::vector<float> det_vec(size_t n, uint32_t seed, float scale = 0.05f) {
    std::vector<float> out(n);
    uint32_t s = seed;
    for (size_t i = 0; i < n; ++i) {
        s = s * 1664525u + 1013904223u;
        const float u = static_cast<float>(static_cast<int32_t>(s >> 8)) / static_cast<float>(1 << 23) - 1.0f;
        out[i] = u * scale;
    }
    return out;
}

void test_model_family_and_cfg() {
    CHECK(strata::model_family_from_arch("bailingmoe3") == strata::ModelFamily::Ling32Air, "bailingmoe3 -> Ling32Air");
    CHECK(strata::model_family_from_arch("bailingmoe3_loop") == strata::ModelFamily::Ling32Air, "bailingmoe3_loop -> Ling32Air");
    CHECK(strata::model_family_from_arch("bailing_moe_v3_loop") == strata::ModelFamily::Ling32Air, "bailing_moe_v3_loop -> Ling32Air");
    CHECK(strata::model_family_from_arch("lingloop") == strata::ModelFamily::Ling32Air, "lingloop -> Ling32Air");

    // Default Ling-3.2-Air Cfg
    Cfg air;
    CHECK(!air.is_looped(), "default Ling-3.2-Air is not looped");
    CHECK(air.n_slots() == 42, "default Ling-3.2-Air has 42 slots");
    CHECK(air.n_kda_slots() == 35 && air.n_mla_slots() == 7, "default Ling-3.2-Air 35 KDA + 7 MLA");

    // WebBrain-LingLoop-8B-A1.3B Cfg
    Cfg loop;
    loop.n_layers = 24;
    loop.first_k_dense = 1;
    loop.layer_group_size = 4;
    loop.D = 1536;
    loop.q_lora = 256;
    loop.loop_start = 4;
    loop.loop_end = 20;
    loop.loop_passes = 2;
    loop.loop_gate_rank = 64;
    CHECK(loop.is_looped(), "LingLoop is_looped()");
    CHECK(loop.loop_core_len() == 16, "LingLoop core_len == 16");
    CHECK(loop.n_slots() == 40, "LingLoop n_slots == 40");
    CHECK(loop.n_kda_slots() == 30 && loop.n_mla_slots() == 10, "LingLoop 30 KDA + 10 MLA slots");
    CHECK(loop.slot_phys(0) == 0 && loop.slot_phys(23) == 23, "pass-0 slots map to physical");
    CHECK(loop.slot_phys(24) == 4 && loop.slot_phys(39) == 19, "pass-1 slots map to [4..19]");
    CHECK(loop.slot_is_mla(3) && loop.slot_is_mla(27) && !loop.slot_is_mla(24), "pass-1 MLA slots match physical layer_group=4");
}

void test_sk_roundtrip() {
    const int K = 512;
    const auto src = det_vec(K, 4242u, 0.25f);
    // Theoretical worst-case symmetric quantisation error is 0.5 / half (plus ~1/255 sub-scale step):
    // S4_K (half=7.5): 0.0667, S5_K (half=15.5): 0.0323, S6_K (half=31.5): 0.0159, S8_K (half=127): 0.00394.
    const double tol[9] = {0, 0, 0, 0, 0.075, 0.038, 0.020, 0, 0.006};
    for (int code : {4, 5, 6, 8}) {
        std::vector<uint8_t> enc(static_cast<size_t>(K / 256) * sk_superblock_bytes(code));
        std::vector<float> dec(K);
        encode_sk_row(src.data(), code, enc.data(), K);
        strata::quant::sk::dequant_sk_row(enc.data(), static_cast<strata::quant::sk::SkCode>(code), dec.data(), K);
        double max_abs = 0.0, ref_max = 0.0;
        for (int i = 0; i < K; ++i) {
            max_abs = std::max(max_abs, std::fabs(double(src[i]) - dec[i]));
            ref_max = std::max(ref_max, std::fabs(double(src[i])));
        }
        const double rel = max_abs / std::max(1e-12, ref_max);
        CHECK(rel < tol[code], ("S" + std::to_string(code) + "_K roundtrip rel error").c_str());
    }
    // Exact zero row must decode to exact zeros without NaN
    std::vector<float> z(K, 0.0f), decz(K, 1.0f);
    for (int code : {4, 5, 6, 8}) {
        std::vector<uint8_t> enc(static_cast<size_t>(K / 256) * sk_superblock_bytes(code));
        encode_sk_row(z.data(), code, enc.data(), K);
        strata::quant::sk::dequant_sk_row(enc.data(), static_cast<strata::quant::sk::SkCode>(code), decz.data(), K);
        for (int i = 0; i < K; ++i) CHECK(decz[i] == 0.0f, "zero row decodes to 0");
    }
}

void test_loop_strata_fixture(const std::string& path) {
    Ling32File f;
    std::string err;
    CHECK(f.open(path, err, false), ("open looped .strata fixture: " + err).c_str());
    CHECK(!f.is_gguf(), "looped .strata is not GGUF");
    const Cfg& c = f.cfg();
    CHECK(c.q_lora == 256, "looped fixture q_lora == 256");
    CHECK(c.is_looped(), "looped fixture is_looped");
    CHECK(c.loop_start == 1 && c.loop_end == 5 && c.loop_passes == 2 && c.loop_gate_rank == 32, "looped fixture params");
    CHECK(c.n_slots() == 10, "looped fixture n_slots == 10");
    CHECK(f.validate_directory(err), ("looped fixture directory valid: " + err).c_str());
    for (int il = c.loop_start; il < c.loop_end; ++il) {
        const std::string lp = "model.layers." + std::to_string(il) + ".loop_adapter.";
        CHECK(f.man().find(lp + "msg_query.weight") != nullptr, "loop msg_query present");
        CHECK(f.man().find(lp + "attn_ctrl_down.weight") != nullptr, "loop attn_ctrl_down present");
        CHECK(f.man().find(lp + "ffn_ctrl_forget.weight") != nullptr, "loop ffn_ctrl_forget present");
    }
    CHECK(f.man().find("model.layers.2.attention.q_a_proj.weight") != nullptr, "MLA Q-LoRA q_a present");
    CHECK(f.man().find("model.layers.2.attention.q_a_layernorm.weight") != nullptr, "MLA Q-LoRA q_a_ln present");
    CHECK(f.man().find("model.layers.2.attention.q_b_proj.weight") != nullptr, "MLA Q-LoRA q_b present");
}

void test_gguf_loop_loader(const std::string& tmp_path) {
    // Minimal 4-layer bailingmoe3_loop GGUF:
    //   layer 0: dense KDA (prelude)
    //   layer 1: MoE KDA (core)
    //   layer 2: MoE KDA (core)
    //   layer 3: MoE MLA (coda, layer_group=4 -> layer 3 is MLA)
    //   Wait: put MLA inside the loop core too! layer_group=2 -> layers 1 (core) and 3 (coda) are MLA!
    const int NL = 4, FK = 1, LG = 2, D = 256, ID = 256, IM = 256, IS = 256, V = 64;
    const int H = 2, HD = 128, C = H * HD, QL = 256, KL = 256, NOPE = 128, ROPE = 64, VH = 128;
    const int NE = 8, TOPK = 2, NG = 2, TOPKG = 1, LS = 1, LE = 3, LP = 2, LR = 16;

    MiniGgufWriter w;
    w.add_str("general.architecture", "bailingmoe3_loop");
    w.add_u32("bailingmoe3_loop.block_count", NL);
    w.add_u32("bailingmoe3_loop.leading_dense_block_count", FK);
    w.add_u32("bailingmoe3_loop.embedding_length", D);
    w.add_u32("bailingmoe3_loop.feed_forward_length", ID);
    w.add_u32("bailingmoe3_loop.expert_feed_forward_length", IM);
    w.add_u32("bailingmoe3_loop.expert_shared_feed_forward_length", IS);
    w.add_u32("bailingmoe3_loop.vocab_size", V);
    w.add_u32("bailingmoe3_loop.attention.head_count", H);
    w.add_u32_array("bailingmoe3_loop.attention.head_count_kv", {0, H, 0, H});
    w.add_u32("bailingmoe3_loop.kda.head_dim", HD);
    w.add_u32("bailingmoe3_loop.attention.q_lora_rank", QL);
    w.add_u32("bailingmoe3_loop.attention.kv_lora_rank", KL);
    w.add_u32("bailingmoe3_loop.attention.key_length_mla", NOPE + ROPE);
    w.add_u32("bailingmoe3_loop.attention.value_length_mla", VH);
    w.add_u32("bailingmoe3_loop.rope.dimension_count", ROPE);
    w.add_f32("bailingmoe3_loop.rope.freq_base", 6000000.0f);
    w.add_f32("bailingmoe3_loop.attention.layer_norm_rms_epsilon", 1e-6f);
    w.add_u32("bailingmoe3_loop.expert_count", NE);
    w.add_u32("bailingmoe3_loop.expert_used_count", TOPK);
    w.add_u32("bailingmoe3_loop.expert_group_count", NG);
    w.add_u32("bailingmoe3_loop.expert_group_used_count", TOPKG);
    w.add_f32("bailingmoe3_loop.expert_weights_scale", 2.5f);
    w.add_u32("bailingmoe3_loop.ssm.conv_kernel", 4);
    w.add_u32("bailingmoe3_loop.loop.start", LS);
    w.add_u32("bailingmoe3_loop.loop.end", LE);
    w.add_u32("bailingmoe3_loop.loop.count", LP);
    w.add_u32("bailingmoe3_loop.loop.gate_rank", LR);
    w.add_u32("tokenizer.ggml.eos_token_id", 3);
    w.add_u32("tokenizer.ggml.padding_token_id", 0);

    w.add_f32_tensor("token_embd.weight", {D, V}, det_vec(size_t(V) * D, 1));
    w.add_f32_tensor("output.weight", {D, V}, det_vec(size_t(V) * D, 2));
    w.add_f32_tensor("output_norm.weight", {D}, std::vector<float>(D, 1.0f));

    // Keep known values for verification: ssm_a at layer 0, attn_k_b/v_b at layer 1, routed experts at layer 1
    const std::vector<float> ssm_a_ref = {1.5f, 2.75f};
    std::vector<float> kb_ref(size_t(H) * KL * NOPE), vb_ref(size_t(H) * VH * KL);
    for (int h = 0; h < H; ++h)
        for (int kl = 0; kl < KL; ++kl)
            for (int n = 0; n < NOPE; ++n)
                kb_ref[(size_t(h) * KL + kl) * NOPE + n] = float(h * 1000 + n) * 1e-4f + float(kl) * 1e-5f;
    for (int h = 0; h < H; ++h)
        for (int v = 0; v < VH; ++v)
            for (int kl = 0; kl < KL; ++kl)
                vb_ref[(size_t(h) * VH + v) * KL + kl] = float(h * 500 + v) * 1e-4f - float(kl) * 1e-5f;

    const auto gate_e1 = det_vec(size_t(NE) * IM * D, 9001, 0.08f);
    const auto up_e1 = det_vec(size_t(NE) * IM * D, 9002, 0.08f);
    const auto dn_e1 = det_vec(size_t(NE) * D * IM, 9003, 0.08f);

    for (int il = 0; il < NL; ++il) {
        const std::string b = "blk." + std::to_string(il) + ".";
        w.add_f32_tensor(b + "attn_norm.weight", {D}, std::vector<float>(D, 1.0f));
        w.add_f32_tensor(b + "ffn_norm.weight", {D}, std::vector<float>(D, 1.0f));
        if ((il + 1) % LG == 0) {
            w.add_f32_tensor(b + "attn_q_a.weight", {D, QL}, det_vec(size_t(QL) * D, 100 + il));
            w.add_f32_tensor(b + "attn_q_a_norm.weight", {QL}, std::vector<float>(QL, 1.0f));
            w.add_f32_tensor(b + "attn_q_b.weight", {QL, size_t(H) * (NOPE + ROPE)}, det_vec(size_t(H) * (NOPE + ROPE) * QL, 200 + il));
            w.add_f32_tensor(b + "attn_kv_a_mqa.weight", {D, KL + ROPE}, det_vec(size_t(KL + ROPE) * D, 300 + il));
            w.add_f32_tensor(b + "attn_kv_a_norm.weight", {KL}, std::vector<float>(KL, 1.0f));
            w.add_f32_tensor(b + "attn_k_b.weight", {NOPE, KL, H}, il == 1 ? kb_ref : det_vec(size_t(H) * KL * NOPE, 400 + il));
            w.add_f32_tensor(b + "attn_v_b.weight", {KL, VH, H}, il == 1 ? vb_ref : det_vec(size_t(H) * VH * KL, 500 + il));
            w.add_f32_tensor(b + "attn_gate.weight", {D, H}, det_vec(size_t(H) * D, 600 + il));
            w.add_f32_tensor(b + "attn_output.weight", {size_t(H) * VH, D}, det_vec(size_t(D) * H * VH, 700 + il));
        } else {
            w.add_f32_tensor(b + "attn_q.weight", {D, C}, det_vec(size_t(C) * D, 110 + il));
            w.add_f32_tensor(b + "attn_k.weight", {D, C}, det_vec(size_t(C) * D, 120 + il));
            w.add_f32_tensor(b + "attn_v.weight", {D, C}, det_vec(size_t(C) * D, 130 + il));
            w.add_f32_tensor(b + "ssm_f_a.weight", {D, C}, det_vec(size_t(C) * D, 140 + il));
            w.add_f32_tensor(b + "ssm_g_a.weight", {D, C}, det_vec(size_t(C) * D, 150 + il));
            w.add_f32_tensor(b + "attn_output.weight", {C, D}, det_vec(size_t(D) * C, 160 + il));
            w.add_f32_tensor(b + "ssm_conv1d_q.weight", {4, C}, det_vec(size_t(C) * 4, 170 + il));
            w.add_f32_tensor(b + "ssm_conv1d_k.weight", {4, C}, det_vec(size_t(C) * 4, 180 + il));
            w.add_f32_tensor(b + "ssm_conv1d_v.weight", {4, C}, det_vec(size_t(C) * 4, 190 + il));
            w.add_f32_tensor(b + "ssm_beta.weight", {D, H}, det_vec(size_t(H) * D, 210 + il));
            w.add_f32_tensor(b + "ssm_a", {H}, il == 0 ? ssm_a_ref : std::vector<float>(H, 1.0f));
            w.add_f32_tensor(b + "ssm_dt.bias", {C}, det_vec(C, 220 + il));
            w.add_f32_tensor(b + "ssm_norm.weight", {HD}, std::vector<float>(HD, 1.0f));
        }
        if (il < FK) {
            w.add_f32_tensor(b + "ffn_gate.weight", {D, ID}, det_vec(size_t(ID) * D, 310 + il));
            w.add_f32_tensor(b + "ffn_up.weight", {D, ID}, det_vec(size_t(ID) * D, 320 + il));
            w.add_f32_tensor(b + "ffn_down.weight", {ID, D}, det_vec(size_t(D) * ID, 330 + il));
        } else {
            w.add_f32_tensor(b + "ffn_gate_inp.weight", {D, NE}, det_vec(size_t(NE) * D, 410 + il));
            w.add_f32_tensor(b + "exp_probs_b.bias", {NE}, det_vec(NE, 420 + il));
            w.add_f32_tensor(b + "ffn_gate_shexp.weight", {D, IS}, det_vec(size_t(IS) * D, 430 + il));
            w.add_f32_tensor(b + "ffn_up_shexp.weight", {D, IS}, det_vec(size_t(IS) * D, 440 + il));
            w.add_f32_tensor(b + "ffn_down_shexp.weight", {IS, D}, det_vec(size_t(D) * IS, 450 + il));
            w.add_f32_tensor(b + "ffn_gate_exps.weight", {D, IM, NE}, il == 1 ? gate_e1 : det_vec(size_t(NE) * IM * D, 510 + il));
            w.add_f32_tensor(b + "ffn_up_exps.weight", {D, IM, NE}, il == 1 ? up_e1 : det_vec(size_t(NE) * IM * D, 520 + il));
            w.add_f32_tensor(b + "ffn_down_exps.weight", {IM, D, NE}, il == 1 ? dn_e1 : det_vec(size_t(NE) * D * IM, 530 + il));
        }
        if (il >= LS && il < LE) {
            w.add_f32_tensor(b + "loop_msg_query.weight", {D, 2}, det_vec(size_t(2) * D, 610 + il));
            w.add_f32_tensor(b + "loop_attn_ctrl_down.weight", {2 * D, LR}, det_vec(size_t(LR) * 2 * D, 620 + il));
            w.add_f32_tensor(b + "loop_attn_ctrl_gain.weight", {LR, D}, det_vec(size_t(D) * LR, 630 + il));
            w.add_f32_tensor(b + "loop_attn_ctrl_forget.weight", {LR, D}, det_vec(size_t(D) * LR, 640 + il));
            w.add_f32_tensor(b + "loop_ffn_ctrl_down.weight", {2 * D, LR}, det_vec(size_t(LR) * 2 * D, 650 + il));
            w.add_f32_tensor(b + "loop_ffn_ctrl_gain.weight", {LR, D}, det_vec(size_t(D) * LR, 660 + il));
            w.add_f32_tensor(b + "loop_ffn_ctrl_forget.weight", {LR, D}, det_vec(size_t(D) * LR, 670 + il));
        }
    }
    CHECK(w.write(tmp_path), "write synthetic bailingmoe3_loop GGUF");

    Ling32File f;
    std::string err;
    const bool opened = f.open(tmp_path, err, false);
    CHECK(opened, ("open synthetic GGUF: " + err).c_str());
    if (!opened) return;
    CHECK(f.is_gguf(), "synthetic file detected as GGUF");
    const Cfg& c = f.cfg();
    CHECK(c.n_layers == NL && c.D == D && c.V == V && c.q_lora == QL && c.kv_lora == KL, "GGUF core dimensions");
    CHECK(c.is_looped() && c.loop_start == LS && c.loop_end == LE && c.loop_passes == LP && c.loop_gate_rank == LR, "GGUF loop params");
    CHECK(c.n_slots() == 6 && c.n_mla_slots() == 3 && c.n_kda_slots() == 3, "GGUF looped slots (3 KDA + 3 MLA)");
    CHECK(f.validate_directory(err), ("GGUF virtual directory valid: " + err).c_str());

    // 1. Check ssm_a -> A_log log() conversion
    const TensorInfo* a_log_ti = f.man().find("model.layers.0.attention.A_log");
    CHECK(a_log_ti != nullptr, "A_log virtual tensor present");
    std::vector<float> a_log;
    CHECK(a_log_ti && f.read_float(*a_log_ti, 1, a_log, err), ("read A_log: " + err).c_str());
    for (int h = 0; h < H; ++h)
        CHECK(std::fabs(std::exp(a_log[h]) - ssm_a_ref[h]) < 1e-5f, "exp(A_log) matches ssm_a");

    // 2. Check kv_b_proj transpose & merge (BF16 [H*(nope+vh), kv_lora])
    const TensorInfo* kvb_ti = f.man().find("model.layers.1.attention.kv_b_proj.weight");
    CHECK(kvb_ti != nullptr && kvb_ti->fmt == Fmt::BF16, "kv_b_proj virtual BF16 tensor present");
    std::vector<float> kvb;
    CHECK(kvb_ti && f.read_float(*kvb_ti, 1, kvb, err), ("read kv_b_proj: " + err).c_str());
    for (int h = 0; h < H; ++h) {
        const size_t base_h = size_t(h) * (NOPE + VH) * KL;
        // Sample k_b[h][n=17][kl=29] vs kb_ref[h][kl=29][n=17]
        const float got_k = kvb[base_h + size_t(17) * KL + 29];
        const float exp_k = kb_ref[(size_t(h) * KL + 29) * NOPE + 17];
        CHECK(std::fabs(got_k - exp_k) < 1e-3f, "kv_b_proj k_b per-head transpose");
        // Sample v_b[h][v=23][kl=41] vs vb_ref[h][v=23][kl=41]
        const float got_v = kvb[base_h + size_t(NOPE + 23) * KL + 41];
        const float exp_v = vb_ref[(size_t(h) * VH + 23) * KL + 41];
        CHECK(std::fabs(got_v - exp_v) < 1e-3f, "kv_b_proj v_b placement");
    }

    // 3. Check RankTable compatibility
    RankTable rt;
    CHECK(build_rank_table(f.expert_directory().data(), f.expert_directory().size(), c.n_exp, rt, err),
          ("RankTable on GGUF virtual directory: " + err).c_str());
    CHECK(rt.total == f.section_bytes(4), "RankTable total == section_bytes(4)");

    // 4. Check FWHT-128 + S_K routed expert transcoding preserves exact inner products
    std::vector<uint8_t> sec4(static_cast<size_t>(f.section_bytes(4)));
    CHECK(f.transcode_all_experts(sec4.data(), sec4.size(), err), ("transcode_all_experts: " + err).c_str());
    const int test_eid = 3;
    const auto& entry = f.expert_directory()[0 * NE + test_eid];  // moe_layer 0 == physical layer 1
    const uint8_t* slab = sec4.data() + entry.body_offset;
    const uint16_t* sxd = reinterpret_cast<const uint16_t*>(slab);
    CHECK(sxd[0] == 0x3C00u && sxd[IM - 1] == 0x3C00u, "GGUF expert S_xd == 1.0h");
    const auto x_in = det_vec(D, 7777, 1.0f);
    std::vector<float> x_rot(D);
    fwht128_f32(x_in.data(), x_rot.data(), D);

    const size_t gu_row_bytes = static_cast<size_t>(D / 256) * sk_superblock_bytes(entry.gu_code_id);
    std::vector<float> wrow(D);
    // Gate row 5 and Up row 5
    for (int which = 0; which < 2; ++which) {
        const int r = which * IM + 5;
        strata::quant::sk::dequant_sk_row(slab + 2 * IM + static_cast<size_t>(r) * gu_row_bytes,
                                          static_cast<strata::quant::sk::SkCode>(entry.gu_code_id), wrow.data(), D);
        double dot_rot = 0.0, dot_orig = 0.0;
        const float* orig_mat = (which == 0 ? gate_e1.data() : up_e1.data()) + (static_cast<size_t>(test_eid) * IM + 5) * D;
        for (int k = 0; k < D; ++k) {
            dot_rot += double(wrow[k]) * x_rot[k];
            dot_orig += double(orig_mat[k]) * x_in[k];
        }
        CHECK(std::fabs(dot_rot - dot_orig) < 2e-2, "FWHT-128 rotated expert gate/up dot matches original");
    }
    // Down row 7
    const size_t dn_row_bytes = static_cast<size_t>(IM / 256) * sk_superblock_bytes(entry.dn_code_id);
    std::vector<float> dnrow(IM);
    strata::quant::sk::dequant_sk_row(slab + entry.dn_offset + size_t(7) * dn_row_bytes,
                                      static_cast<strata::quant::sk::SkCode>(entry.dn_code_id), dnrow.data(), IM);
    const auto a_in = det_vec(IM, 8888, 1.0f);
    std::vector<float> a_rot(IM);
    fwht128_f32(a_in.data(), a_rot.data(), IM);
    double dot_rot = 0.0, dot_orig = 0.0;
    const float* orig_dn = dn_e1.data() + (static_cast<size_t>(test_eid) * D + 7) * IM;
    for (int k = 0; k < IM; ++k) {
        dot_rot += double(dnrow[k]) * a_rot[k];
        dot_orig += double(orig_dn[k]) * a_in[k];
    }
    CHECK(std::fabs(dot_rot - dot_orig) < 2e-2, "FWHT-128 rotated expert down dot matches original");

    std::error_code ec;
    std::filesystem::remove(tmp_path, ec);
}

}  // namespace

int main(int argc, char** argv) {
    test_model_family_and_cfg();
    test_sk_roundtrip();
    if (argc >= 2 && argv[1][0] != '\0') test_loop_strata_fixture(argv[1]);
    const std::string tmp_gguf = (argc >= 3 && argv[2][0] != '\0') ? argv[2] : "ling32_lingloop_synth.gguf";
    test_gguf_loop_loader(tmp_gguf);
    if (g_fail) {
        std::fprintf(stderr, "ling32_lingloop_test: %d checks failed\n", g_fail);
        return 1;
    }
    std::printf("ling32_lingloop_test: ALL PASS\n");
    return 0;
}
