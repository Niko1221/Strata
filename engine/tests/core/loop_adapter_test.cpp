#include "strata/qwen35/loop_adapter.hpp"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

int g_fail = 0;
int g_checks = 0;

void check(bool ok, const std::string& what) {
    ++g_checks;
    std::printf("  %-88s %s\n", what.c_str(), ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

bool near_f(float a, float b, float tol = 1e-5f) { return std::fabs(a - b) <= tol; }

struct TempDir {
    fs::path path;
    TempDir() {
        path = fs::temp_directory_path() /
               ("strata-loop-adapter-test-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        fs::create_directories(path);
    }
    ~TempDir() {
        std::error_code ec;
        fs::remove_all(path, ec);
    }
};

uint16_t f32_to_bf16(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    return (uint16_t) (u >> 16);
}

uint16_t f32_to_f16_exact(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    const uint32_t sign = (u >> 16) & 0x8000u;
    if (f == 0.0f) return (uint16_t) sign;
    const int exp = (int) ((u >> 23) & 0xffu) - 127 + 15;
    if (!((u & 0x1fffu) == 0 && exp > 0 && exp < 31)) {
        std::fprintf(stderr, "f32_to_f16_exact: non-exact input %g\n", (double) f);
        std::abort();
    }
    const uint32_t man = (u >> 13) & 0x3ffu;
    return (uint16_t) (sign | ((uint32_t) exp << 10) | man);
}

struct RawStEntry {
    std::string name;
    std::string dtype;
    std::vector<int64_t> shape;
    std::vector<float> vals;
};

void write_safetensors(const fs::path& path, const std::vector<RawStEntry>& entries) {
    std::string hdr = "{\"__metadata__\":{\"format\":\"pt\"}";
    std::vector<uint8_t> payload;
    for (const auto& e : entries) {
        const size_t start = payload.size();
        for (float v : e.vals) {
            if (e.dtype == "F32") {
                uint8_t b[4];
                std::memcpy(b, &v, 4);
                payload.insert(payload.end(), b, b + 4);
            } else if (e.dtype == "BF16") {
                const uint16_t w = f32_to_bf16(v);
                payload.push_back((uint8_t) (w & 0xffu));
                payload.push_back((uint8_t) (w >> 8));
            } else {
                const uint16_t w = f32_to_f16_exact(v);
                payload.push_back((uint8_t) (w & 0xffu));
                payload.push_back((uint8_t) (w >> 8));
            }
        }
        const size_t end = payload.size();
        hdr += ",\"" + e.name + "\":{\"dtype\":\"" + e.dtype + "\",\"shape\":[";
        for (size_t i = 0; i < e.shape.size(); ++i) {
            if (i) hdr += ",";
            hdr += std::to_string(e.shape[i]);
        }
        hdr += "],\"data_offsets\":[" + std::to_string(start) + "," + std::to_string(end) + "]}";
    }
    hdr += "}";
    while (hdr.size() % 8 != 0) hdr.push_back(' ');
    const uint64_t hlen = hdr.size();
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    uint8_t hb[8];
    for (int k = 0; k < 8; ++k) hb[k] = (uint8_t) ((hlen >> (8 * k)) & 0xffu);
    f.write((const char*) hb, 8);
    f.write(hdr.data(), (std::streamsize) hdr.size());
    f.write((const char*) payload.data(), (std::streamsize) payload.size());
}

strata::core::ModelGeometry tiny_geom() {
    strata::core::ModelGeometry g;
    g.family = strata::ModelFamily::Qwen35;
    g.n_layers = 8;
    g.qsa_interval = 4;
    g.n_embd = 8;
    g.n_ff = 16;
    g.n_ff_shexp = 16;
    g.n_expert = 0;
    g.n_expert_used = 0;
    g.ssm_state_size = 4;
    g.ssm_k_heads = 2;
    g.ssm_v_heads = 6;
    g.ssm_d_conv = 4;
    g.ssm_value_dim = 24;
    g.ssm_conv_channels = 2 * 2 * 4 + 24;
    g.n_head = 4;
    g.n_head_kv = 2;
    g.head_dim = 4;
    g.hc = 0;
    g.hc_lr = 0;
    g.idx_q_heads = 0;
    g.idx_key_dim = 0;
    return g;
}

std::vector<RawStEntry> build_fixture_entries(const strata::core::ModelGeometry& g, bool zero_gates = false) {
    const int N = (int) g.n_embd;
    const int FF = (int) g.n_ff;
    const int HK = (int) g.ssm_k_heads;
    const int HV = (int) g.ssm_v_heads;
    const int D = (int) g.ssm_state_size;
    const int C = (int) g.ssm_conv_channels;
    const int H = (int) g.n_head;
    const int HKV = (int) g.n_head_kv;
    const int HD = (int) g.head_dim;
    const int Re = 4, Rm = 4, Rl = 2, NS = 7;

    std::vector<RawStEntry> es;
    auto add = [&](const std::string& name, const std::string& dt, std::vector<int64_t> sh, std::vector<float> v) {
        es.push_back({name, dt, std::move(sh), std::move(v)});
    };

    add("workspace_entry.norm_s.weight", "F32", {N}, std::vector<float>(N, 1.0f));
    add("workspace_entry.norm_a.weight", "BF16", {N}, std::vector<float>(N, 1.5f));
    add("workspace_entry.entry_a", "F16", {Re, 2 * N}, std::vector<float>(Re * 2 * N, 0.25f));
    add("workspace_entry.entry_b", "F32", {N, Re}, std::vector<float>(N * Re, 0.5f));
    add("workspace_entry.g_state_base", "F32", {N}, std::vector<float>(N, zero_gates ? 0.0f : 0.1f));
    add("workspace_entry.g_mix_base", "F32", {N}, std::vector<float>(N, zero_gates ? 0.0f : 0.2f));

    std::vector<float> gsp(NS * N, 0.0f), gsr(NS * N, 0.0f), gmp(NS * N, 0.0f), gmr(NS * N, 0.0f);
    if (!zero_gates) {
        for (int s = 0; s < NS; ++s) {
            for (int c = 0; c < N; ++c) {
                gsp[s * N + c] = (float) (s + 1) * 0.1f;
                gsr[s * N + c] = (float) (s + 1) * 0.01f;
                gmp[s * N + c] = (float) (s + 1) * 1.0f;
                gmr[s * N + c] = (float) (s + 1) * 0.1f;
            }
        }
    }
    add("workspace_entry.g_state_pass", "F32", {NS, N}, gsp);
    add("workspace_entry.g_state_rem", "F32", {NS, N}, gsr);
    add("workspace_entry.g_mix_pass", "F32", {NS, N}, gmp);
    add("workspace_entry.g_mix_rem", "F32", {NS, N}, gmr);

    for (int i = 0; i < 2; ++i) {
        const std::string mp = "core_steps." + std::to_string(i) + ".mixer.";
        add(mp + "norm.weight", "F32", {N}, std::vector<float>(N, 1.0f));
        add(mp + "mix_a", "BF16", {Rm, N}, std::vector<float>(Rm * N, 0.25f));
        add(mp + "mix_b", "F16", {N, Rm}, std::vector<float>(N * Rm, 0.5f));
        add(mp + "gamma", "F32", {N}, std::vector<float>(N, zero_gates ? 0.0f : 0.5f));
        add(mp + "delta_kappa", "F32", {N}, std::vector<float>(N, zero_gates ? 0.0f : -0.25f));
        add(mp + "gamma_pass", "F32", {NS, N}, gmp);
        add(mp + "gamma_rem", "F32", {NS, N}, gmr);
        add(mp + "dkappa_pass", "F32", {NS, N}, gsp);
        add(mp + "dkappa_rem", "F32", {NS, N}, gsr);

        const std::string lp = "core_steps." + std::to_string(i) + ".layer.";
        std::vector<float> pdelta(NS * Rl, 0.0f), rdelta(NS * Rl, 0.0f);
        if (!zero_gates) {
            for (int s = 0; s < NS; ++s) {
                for (int k = 0; k < Rl; ++k) {
                    pdelta[s * Rl + k] = (float) (s + 1) * 0.5f;
                    rdelta[s * Rl + k] = (float) (s + 1) * 0.25f;
                }
            }
        }
        if (i == 0) {
            std::vector<float> a_in(Rl * N, 1.0f);
            std::vector<float> b_ipa(HV * Rl), b_ipb(HV * Rl);
            for (int vh = 0; vh < HV; ++vh) {
                for (int k = 0; k < Rl; ++k) {
                    b_ipa[vh * Rl + k] = (float) (100 + vh) + 0.1f * (float) k;
                    b_ipb[vh * Rl + k] = (float) (200 + vh) + 0.1f * (float) k;
                }
            }
            add(lp + "linear_attn.in_proj_a.lora_a", "F32", {Rl, N}, a_in);
            add(lp + "linear_attn.in_proj_a.lora_b", "F32", {HV, Rl}, b_ipa);
            add(lp + "linear_attn.in_proj_a.pass_delta", "F32", {NS, Rl}, pdelta);
            add(lp + "linear_attn.in_proj_a.rem_delta", "F32", {NS, Rl}, rdelta);

            add(lp + "linear_attn.in_proj_b.lora_a", "F32", {Rl, N}, a_in);
            add(lp + "linear_attn.in_proj_b.lora_b", "F32", {HV, Rl}, b_ipb);
            add(lp + "linear_attn.in_proj_b.pass_delta", "F32", {NS, Rl}, pdelta);
            add(lp + "linear_attn.in_proj_b.rem_delta", "F32", {NS, Rl}, rdelta);

            std::vector<float> b_qkv(C * Rl, 0.0f);
            for (int row = 0; row < 2 * HK * D; ++row)
                for (int k = 0; k < Rl; ++k) b_qkv[row * Rl + k] = (float) (10 + row);
            for (int vh = 0; vh < HV; ++vh)
                for (int d = 0; d < D; ++d)
                    for (int k = 0; k < Rl; ++k)
                        b_qkv[(2 * HK * D + vh * D + d) * Rl + k] = (float) (300 + vh * 10 + d);
            add(lp + "linear_attn.in_proj_qkv.lora_a", "F32", {Rl, N}, a_in);
            add(lp + "linear_attn.in_proj_qkv.lora_b", "F32", {C, Rl}, b_qkv);

            std::vector<float> a_out(Rl * HV * D, 0.0f);
            for (int k = 0; k < Rl; ++k)
                for (int vh = 0; vh < HV; ++vh)
                    for (int d = 0; d < D; ++d)
                        a_out[k * (HV * D) + vh * D + d] = (float) (400 + vh * 10 + d + k);
            add(lp + "linear_attn.out_proj.lora_a", "F32", {Rl, HV * D}, a_out);
            add(lp + "linear_attn.out_proj.lora_b", "F32", {N, Rl}, std::vector<float>(N * Rl, 1.0f));
        } else {
            std::vector<float> b_q(2 * H * HD * Rl, 0.0f);
            for (int row = 0; row < 2 * H * HD; ++row)
                for (int k = 0; k < Rl; ++k) b_q[row * Rl + k] = (float) (500 + row);
            add(lp + "self_attn.q_proj.lora_a", "F32", {Rl, N}, std::vector<float>(Rl * N, 1.0f));
            add(lp + "self_attn.q_proj.lora_b", "F32", {2 * H * HD, Rl}, b_q);
            add(lp + "self_attn.k_proj.lora_a", "F32", {Rl, N}, std::vector<float>(Rl * N, 1.0f));
            add(lp + "self_attn.k_proj.lora_b", "F32", {HKV * HD, Rl}, std::vector<float>(HKV * HD * Rl, 0.5f));
        }
        add(lp + "mlp.up_proj.lora_a", "F32", {Rl, N}, std::vector<float>(Rl * N, 1.0f));
        add(lp + "mlp.up_proj.lora_b", "F32", {FF, Rl}, std::vector<float>(FF * Rl, zero_gates ? 0.0f : 0.25f));
        add(lp + "mlp.down_proj.lora_a", "F32", {Rl, FF}, std::vector<float>(Rl * FF, 1.0f));
        add(lp + "mlp.down_proj.lora_b", "F32", {N, Rl}, std::vector<float>(N * Rl, zero_gates ? 0.0f : 0.25f));
    }

    add("coda.0.linear_attn.in_proj_a.lora_a", "F32", {Rl, N}, std::vector<float>(Rl * N, 1.0f));
    std::vector<float> coda_b(HV * Rl, 0.0f);
    for (int vh = 0; vh < HV; ++vh)
        for (int k = 0; k < Rl; ++k) coda_b[vh * Rl + k] = (float) (600 + vh);
    add("coda.0.linear_attn.in_proj_a.lora_b", "F32", {HV, Rl}, coda_b);
    return es;
}

}

int main() {
    std::printf("loop_adapter_test\n");
    TempDir td;
    const strata::core::ModelGeometry g = tiny_geom();
    const fs::path ckpt = td.path / "ckpt_test.safetensors";
    const fs::path jpath = td.path / "ckpt_test.json";
    {
        std::ofstream jf(jpath);
        jf << R"({
  "version": 2,
  "loop_config": {
    "core_start": 2,
    "core_end": 4,
    "num_passes": 4,
    "mode": "gated_workspace",
    "mixer_rank": 4,
    "entry_rank": 4,
    "lora_rank": 2,
    "lora_alpha": 4.0,
    "coda_lora_rank": 2,
    "coda_lora_layers": 1,
    "per_pass_conditioning": true
  },
  "step": 200,
  "T_max": 4
})";
    }
    write_safetensors(ckpt, build_fixture_entries(g));

    {
        strata::qwen35::LoopAdapter a1;
        std::string err;
        const bool ok = strata::qwen35::load_loop_adapter(ckpt.string(), g, 1, a1, err);
        check(ok && !a1.active() && a1.workspace_entries.empty() && a1.cfg.loop_cd_omega == 0.0f,
              "T=1 loads config, validates safetensors, stays inactive with omega=0.0");
    }

    {
        strata::qwen35::LoopAdapter a5;
        std::string err;
        const bool ok = strata::qwen35::load_loop_adapter(ckpt.string(), g, 5, a5, err);
        check(ok, "T=5 load_loop_adapter succeeds" + (ok ? std::string() : ": " + err));
        check(a5.active() && a5.workspace_entries.size() == 4 && a5.cfg.effective_max_slot() == 2 &&
                  near_f(a5.cfg.loop_cd_omega, 0.15f),
              "T=5 builds 4 extra passes, T_max=4 gives effective_max_slot=2, default omega=0.15");

        check(near_f(a5.workspace_entries[0].gm_eff[0], 1.5f) && near_f(a5.workspace_entries[3].gm_eff[0], 3.3f),
              "(p_idx, rem_idx) clamped at max_slot=2 on WorkspaceEntry (1.5 and 3.3)");
        check(near_f(a5.workspace_entries[0].norm_a_w[0], 1.5f) && near_f(a5.workspace_entries[0].entry_a[0], 0.25f),
              "BF16 (norm_a.weight=1.5) and F16 (entry_a=0.25) decoded accurately");

        const int expected_hf[6] = {0, 3, 1, 4, 2, 5};
        const auto& l0 = a5.pass_loras[0][0];
        bool ipa_ok = l0.in_proj_a.present();
        bool qkv_ok = l0.in_proj_qkv.present();
        bool out_ok = l0.out_proj.present();
        for (int gvh = 0; gvh < 6; ++gvh) {
            const int hvh = expected_hf[gvh];
            ipa_ok = ipa_ok && near_f(l0.in_proj_a.b_eff[gvh * 2 + 0], (100.0f + hvh) * 4.5f);
            for (int d = 0; d < 4; ++d) {
                qkv_ok = qkv_ok && near_f(l0.in_proj_qkv.b_eff[(16 + gvh * 4 + d) * 2 + 0], (300.0f + hvh * 10 + d) * 2.0f);
                out_ok = out_ok && near_f(l0.out_proj.a[0 * 24 + gvh * 4 + d], (float) (400 + hvh * 10 + d));
            }
        }
        for (int row = 0; row < 16; ++row)
            qkv_ok = qkv_ok && near_f(l0.in_proj_qkv.b_eff[row * 2 + 0], (10.0f + row) * 2.0f);
        check(ipa_ok, "GDN in_proj_a.lora_b rows permuted HF [h_k, rep] -> GGUF [rep, h_k] with folded gate*scale");
        check(qkv_ok, "GDN in_proj_qkv.lora_b preserves Q/K rows and permutes V-head 4-row blocks");
        check(out_ok, "GDN out_proj.lora_a permutes V-head 4-col blocks");

        const auto& l1 = a5.pass_loras[0][1];
        bool q_ok = l1.q_proj.present();
        for (int row = 0; row < 32; ++row)
            q_ok = q_ok && near_f(l1.q_proj.b_eff[row * 2 + 0], (500.0f + row) * 2.0f);
        check(q_ok, "Full-attention self_attn.q_proj rows remain unpermuted");

        bool coda_ok = a5.coda_loras.size() == 1 && a5.coda_loras[0].in_proj_a.present();
        for (int gvh = 0; gvh < 6 && coda_ok; ++gvh)
            coda_ok = near_f(a5.coda_loras[0].in_proj_a.b_eff[gvh * 2 + 0], (600.0f + expected_hf[gvh]) * 2.0f);
        check(coda_ok, "Coda static LoRA folds scale without per-pass deltas and permutes GDN V-heads");
    }

    {
        const fs::path zckpt = td.path / "ckpt_zero.safetensors";
        fs::copy_file(jpath, td.path / "ckpt_zero.json", fs::copy_options::overwrite_existing);
        write_safetensors(zckpt, build_fixture_entries(g, true));
        strata::qwen35::LoopAdapter az;
        std::string err;
        const bool ok = strata::qwen35::load_loop_adapter(zckpt.string(), g, 3, az, err);
        check(ok && near_f(az.workspace_entries[0].gs_eff[0], 0.0f) && near_f(az.workspace_entries[0].gm_eff[0], 0.0f) &&
                  near_f(az.cross_pass_mixers[0][0].g_eff[0], 0.0f) && near_f(az.cross_pass_mixers[0][0].dk_eff[0], 0.0f) &&
                  near_f(az.pass_loras[0][0].up_proj.b_eff[0], 0.0f),
              "zero-initialized gates and LoRA B matrices produce exact zero effective deltas");
    }

    {
        const fs::path real_j = td.path / "ckpt_200.json";
        std::ofstream jf(real_j);
        jf << R"({
  "version": 2,
  "loop_config": {
    "core_start": 24,
    "core_end": 40,
    "num_passes": 4,
    "mode": "gated_workspace",
    "mixer_rank": 128,
    "entry_rank": 128,
    "lora_rank": 16,
    "lora_alpha": 32.0,
    "lora_targets": "routing_and_out",
    "coda_lora_rank": 16,
    "coda_lora_layers": 12,
    "per_pass_conditioning": true,
    "fp32_lora_eval": false,
    "enable_dflash_bridges": false,
    "deep_supervision": true,
    "grad_checkpoint": true,
    "max_passes": 8
  },
  "step": 200,
  "T_max": 4
})";
        jf.close();
        strata::qwen35::LoopConfig cfg;
        std::string err;
        const bool ok = strata::qwen35::load_loop_config_json(real_j.string(), cfg, err);
        check(ok && cfg.core_start == 24 && cfg.core_end == 40 && cfg.core_len() == 16 && cfg.mixer_rank == 128 &&
                  cfg.entry_rank == 128 && cfg.lora_rank == 16 && near_f(cfg.lora_alpha, 32.0f) &&
                  cfg.coda_lora_rank == 16 && cfg.coda_lora_layers == 12 && cfg.per_pass_conditioning &&
                  cfg.t_max == 4 && cfg.effective_max_slot() == 2,
              "real Looped-Qwen3.8-27B v3.1/ckpt_200.json parses all geometry and T_max=4 slot bounds");
    }

    std::printf(g_fail ? "FAILED (%d of %d)\n" : "ALL PASSED (%d checks)\n", g_fail ? g_fail : g_checks, g_checks);
    return g_fail ? 1 : 0;
}
