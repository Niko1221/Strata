#include "strata/core/expert_cache.hpp"
#include "strata/core/layout.hpp"
#include "strata/core/native_dense.hpp"
#include "strata/core/session.hpp"
#include "strata/core/weights.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/kernels/cpu/native_expert.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/kernels/lora.hpp"
#include "strata/prefill/prefill.hpp"
#include "strata/quant/types.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <set>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

int g_fail = 0;

void set_env(const char* name, const char* value) {
#if defined(_WIN32)
    _putenv_s(name, value);
#else
    setenv(name, value, 1);
#endif
}

void configure_compact_layer_major_env() {
    set_env("STRATA_LM_HIP", "1");
    set_env("STRATA_PREFILL_LAYER_MAJOR", "0");
    set_env("STRATA_PREFILL_LM_MARGIN_MIB", "0");
    set_env("STRATA_HC_Q8", "0");
    set_env("STRATA_PREFILL_MMQ", "0");
    set_env("STRATA_EXPERT_I8", "0");
    set_env("STRATA_PF_STAGED_FO", "0");
}

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "lora_lm_prefill_parity: %s: %s\n", what, cudaGetErrorString(e));
        std::exit(2);
    }
}

void check(bool ok, const std::string& what) {
    std::printf("  %-74s %s\n", what.c_str(), ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

uint16_t bf16_of(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    return (uint16_t) (u >> 16);
}

struct TempDir {
    fs::path path;
    TempDir() {
        path = fs::temp_directory_path() /
               ("strata-lora-lm-prefill-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        fs::create_directories(path);
    }
    ~TempDir() {
        std::error_code ec;
        fs::remove_all(path, ec);
    }
};

void fill_q2_0(uint8_t* dst, uint64_t elems, float scale, uint32_t seed) {
    const uint64_t nb = elems / 64;
    const uint16_t d = strata::kernels::f16_from_f32(scale);
    for (uint64_t b = 0; b < nb; ++b) {
        uint8_t* p = dst + b * 18;
        std::memcpy(p, &d, 2);
        for (int j = 0; j < 16; ++j) {
            uint8_t q = 0;
            for (int s = 0; s < 4; ++s) {
                const uint32_t h = (seed * 2654435761u + (uint32_t) b * 40503u + (uint32_t) (4 * j + s) * 97u) >> 29;
                q |= (uint8_t) ((h % 3u) << (2 * s));
            }
            p[2 + j] = q;
        }
    }
}

struct GgufMat {
    std::string name;
    uint64_t ne0 = 0, ne1 = 0;
    float scale = 0.0f;
    uint32_t seed = 0;
};

void write_q2_0_gguf(const fs::path& path, const std::vector<GgufMat>& mats) {
    std::vector<uint8_t> hdr;
    auto put = [&](const void* p, size_t n) { hdr.insert(hdr.end(), (const uint8_t*) p, (const uint8_t*) p + n); };
    auto put32 = [&](uint32_t v) { put(&v, 4); };
    auto put64 = [&](uint64_t v) { put(&v, 8); };
    auto puts = [&](const std::string& s) { put64(s.size()); put(s.data(), s.size()); };
    auto kv_u32 = [&](const std::string& k, uint32_t v) { puts(k); put32(4); put32(v); };
    put32(0x46554747u);
    put32(3);
    put64(mats.size());
    put64(7);
    puts("general.architecture");
    put32(8);
    puts("qwen4exp");
    const auto& cg = strata::core::kCompiledGeometry;
    kv_u32("qwen4exp.block_count", (uint32_t) cg.n_layers);
    kv_u32("qwen4exp.embedding_length", (uint32_t) cg.n_embd);
    kv_u32("qwen4exp.expert_count", (uint32_t) cg.n_expert);
    kv_u32("qwen4exp.expert_used_count", (uint32_t) cg.n_expert_used);
    kv_u32("qwen4exp.attention.head_count", (uint32_t) cg.n_head);
    kv_u32("qwen4exp.attention.head_count_kv", (uint32_t) cg.n_head_kv);
    std::vector<uint64_t> offs, sizes;
    uint64_t at = 0;
    for (const auto& m : mats) {
        const uint64_t bytes = (m.ne0 * m.ne1 / 64) * 18;
        puts(m.name);
        put32(2);
        put64(m.ne0);
        put64(m.ne1);
        put32(static_cast<uint32_t>(strata::quant::Type::Q2_0));
        put64(at);
        offs.push_back(at);
        sizes.push_back(bytes);
        at = (at + bytes + 31) / 32 * 32;
    }
    const uint64_t data_start = (hdr.size() + 31) / 32 * 32;
    hdr.resize((size_t) data_start, 0);
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    f.write((const char*) hdr.data(), (std::streamsize) hdr.size());
    uint64_t pos = 0;
    std::vector<uint8_t> buf, zeros(32, 0);
    for (size_t i = 0; i < mats.size(); ++i) {
        if (offs[i] > pos) {
            f.write((const char*) zeros.data(), (std::streamsize) (offs[i] - pos));
            pos = offs[i];
        }
        buf.resize((size_t) sizes[i]);
        fill_q2_0(buf.data(), mats[i].ne0 * mats[i].ne1, mats[i].scale, mats[i].seed);
        f.write((const char*) buf.data(), (std::streamsize) buf.size());
        pos += sizes[i];
    }
}

void write_fixture_pack(const fs::path& pack, const fs::path& shard, const strata::core::ModelGeometry& g,
                        const strata::kernels::cpu::NativeFmt& efmt) {
    fs::create_directories(pack);
    std::vector<uint8_t> dense;
    std::string idx_rows;
    int tensors = 0;
    uint64_t dst_pool = 0;
    auto align256 = [](uint64_t x) { return (x + 255) / 256 * 256; };

    auto add_s8_embd = [&](const std::string& name, int64_t ne0, int64_t ne1) {
        const uint64_t src_off = align256(dense.size());
        dense.resize((size_t) src_off, 0);
        const uint64_t codes_b = (uint64_t) (ne0 * ne1);
        const uint64_t scales_b = (uint64_t) ((ne0 / 32) * ne1 * 4);
        const uint64_t total_b = codes_b + scales_b;
        const size_t base = dense.size();
        dense.resize(base + (size_t) total_b);
        for (uint64_t i = 0; i < codes_b; ++i)
            dense[base + (size_t) i] = (uint8_t) (int8_t) (((i * 37 + i / 256 * 13) % 63) - 31);
        const float sc = 0.025f;
        for (uint64_t i = 0; i < scales_b / 4; ++i)
            std::memcpy(dense.data() + base + (size_t) codes_b + (size_t) (i * 4), &sc, 4);
        const uint64_t dst_off = dst_pool;
        dst_pool = align256(dst_pool + total_b);
        idx_rows += name + " 0 0 " + std::to_string(src_off) + " " + std::to_string(total_b) + " " +
                    std::to_string(dst_off) + " " + std::to_string(total_b) + " " + std::to_string(ne0) + " " +
                    std::to_string(ne1) + " 8 0 32 0 0 " + std::to_string(codes_b) + " " + std::to_string(scales_b) +
                    " 0 0 0\n";
        ++tensors;
    };

    auto add_bf16 = [&](const std::string& name, int64_t ne0, int64_t ne1, float scale, float bias, uint32_t seed) {
        const uint64_t elems = (uint64_t) ne0 * (uint64_t) (ne1 > 0 ? ne1 : 1);
        const uint64_t bytes = elems * 2;
        const uint64_t src_off = align256(dense.size());
        dense.resize((size_t) src_off, 0);
        const size_t base = dense.size();
        dense.resize(base + (size_t) bytes);
        for (uint64_t i = 0; i < elems; ++i) {
            const int v = (int) (((seed * 2654435761u + (uint32_t) i * 2246822519u) >> 24) % 65) - 32;
            const uint16_t h = bf16_of(bias + (float) v * scale);
            std::memcpy(dense.data() + base + (size_t) (i * 2), &h, 2);
        }
        const uint64_t dst_off = dst_pool;
        dst_pool = align256(dst_pool + bytes);
        idx_rows += name + " 0 4 " + std::to_string(src_off) + " " + std::to_string(bytes) + " " +
                    std::to_string(dst_off) + " " + std::to_string(bytes) + " " + std::to_string(ne0) + " " +
                    std::to_string(ne1) + " 0 0 1 0 0 0 0 0 0 0\n";
        ++tensors;
    };

    auto add_f32 = [&](const std::string& name, int64_t ne0, int64_t ne1, float scale, float bias, uint32_t seed) {
        const uint64_t elems = (uint64_t) ne0 * (uint64_t) (ne1 > 0 ? ne1 : 1);
        const uint64_t bytes = elems * 4;
        const uint64_t src_off = align256(dense.size());
        dense.resize((size_t) src_off, 0);
        const size_t base = dense.size();
        dense.resize(base + (size_t) bytes);
        for (uint64_t i = 0; i < elems; ++i) {
            const int v = (int) (((seed * 2654435761u + (uint32_t) i * 3266489917u) >> 24) % 65) - 32;
            const float f = bias + (float) v * scale;
            std::memcpy(dense.data() + base + (size_t) (i * 4), &f, 4);
        }
        const uint64_t dst_off = dst_pool;
        dst_pool = align256(dst_pool + bytes);
        idx_rows += name + " 0 2 " + std::to_string(src_off) + " " + std::to_string(bytes) + " " +
                    std::to_string(dst_off) + " " + std::to_string(bytes) + " " + std::to_string(ne0) + " " +
                    std::to_string(ne1) + " 0 0 1 0 0 0 0 0 0 0\n";
        ++tensors;
    };

    std::vector<GgufMat> mats;
    auto add_native = [&](const std::string& name, int64_t ne0, int64_t ne1, float scale, uint32_t seed) {
        idx_rows += name + " 0 0 0 0 0 0 " + std::to_string(ne0) + " " + std::to_string(ne1) +
                    " 4 0 32 0 0 0 0 0 0 0\n";
        ++tensors;
        mats.push_back({name, (uint64_t) ne0, (uint64_t) ne1, scale, seed});
    };

    add_s8_embd("token_embd.weight", g.n_embd, g.n_vocab);
    for (int64_t l = 0; l < g.n_layers; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        const uint32_t ls = (uint32_t) (l * 97 + 11);
        add_bf16(p + "hc_attn_down.weight", g.hc_dim(), g.hc_lr, 0.0004f, 0.0f, ls + 1);
        add_bf16(p + "hc_attn_up.weight", g.hc_lr, g.hc_dim(), 0.0008f, 0.0f, ls + 2);
        add_bf16(p + "hc_attn_inject.weight", g.hc_dim(), g.hc, 0.0005f, 0.0f, ls + 3);
        add_bf16(p + "hc_ffn_down.weight", g.hc_dim(), g.hc_lr, 0.0004f, 0.0f, ls + 4);
        add_bf16(p + "hc_ffn_up.weight", g.hc_lr, g.hc_dim(), 0.0008f, 0.0f, ls + 5);
        add_bf16(p + "hc_ffn_inject.weight", g.hc_dim(), g.hc, 0.0005f, 0.0f, ls + 6);
        add_bf16(p + "ffn_gate_inp.weight", g.n_embd, g.n_expert, 0.002f, 0.0f, ls + 7);
        add_bf16(p + "ffn_gate_inp_shexp.weight", g.n_embd, 0, 0.001f, 0.0f, ls + 8);
        add_f32(p + "hc_attn_norm.weight", g.hc_dim(), 0, 0.002f, 1.0f, ls + 9);
        add_f32(p + "hc_ffn_norm.weight", g.hc_dim(), 0, 0.002f, 1.0f, ls + 10);
        add_native(p + "ffn_gate_shexp.weight", g.n_embd, g.n_ff, 0.003f, ls + 11);
        add_native(p + "ffn_up_shexp.weight", g.n_embd, g.n_ff, 0.003f, ls + 12);
        add_native(p + "ffn_down_shexp.weight", g.n_ff, g.n_embd, 0.004f, ls + 13);
        if (!strata::core::is_qsa_layer(g, l)) {
            add_native(p + "attn_qkv.weight", g.n_embd, g.ssm_conv_channels, 0.003f, ls + 20);
            add_native(p + "attn_gate.weight", g.n_embd, g.ssm_value_dim, 0.003f, ls + 21);
            add_native(p + "ssm_out.weight", g.ssm_value_dim, g.n_embd, 0.003f, ls + 22);
            add_f32(p + "ssm_conv1d.weight", g.ssm_d_conv, g.ssm_conv_channels, 0.005f, 0.0f, ls + 23);
            add_bf16(p + "ssm_alpha.weight", g.n_embd, g.ssm_v_heads, 0.001f, 0.0f, ls + 24);
            add_bf16(p + "ssm_beta.weight", g.n_embd, g.ssm_v_heads, 0.001f, 0.0f, ls + 25);
            add_f32(p + "ssm_a", g.ssm_v_heads, 0, 0.0f, -0.5f, ls + 26);
            add_f32(p + "ssm_dt.bias", g.ssm_v_heads, 0, 0.0f, -1.0f, ls + 27);
            add_f32(p + "ssm_norm.weight", g.ssm_state_size, 0, 0.002f, 1.0f, ls + 28);
        } else {
            add_native(p + "attn_q.weight", g.n_embd, 2 * g.n_head * g.head_dim, 0.003f, ls + 30);
            add_native(p + "attn_k.weight", g.n_embd, g.n_head_kv * g.head_dim, 0.003f, ls + 31);
            add_native(p + "attn_v.weight", g.n_embd, g.n_head_kv * g.head_dim, 0.003f, ls + 32);
            add_native(p + "attn_output.weight", g.n_head * g.head_dim, g.n_embd, 0.003f, ls + 33);
            add_bf16(p + "indexer.q_proj.weight", g.n_embd, g.idx_q_heads * g.idx_key_dim, 0.001f, 0.0f, ls + 34);
            add_bf16(p + "indexer.k_proj.weight", g.n_embd, g.idx_key_dim, 0.001f, 0.0f, ls + 35);
            add_f32(p + "attn_q_norm.weight", g.head_dim, 0, 0.002f, 1.0f, ls + 36);
            add_f32(p + "attn_k_norm.weight", g.head_dim, 0, 0.002f, 1.0f, ls + 37);
            add_f32(p + "indexer.q_norm.weight", g.idx_key_dim, 0, 0.002f, 1.0f, ls + 38);
            add_f32(p + "indexer.k_norm.weight", g.idx_key_dim, 0, 0.002f, 1.0f, ls + 39);
        }
    }

    const std::string hdr = "# align 256 pool " + std::to_string(dst_pool) + " tensors " + std::to_string(tensors) + "\n";
    std::ofstream(pack / "index.txt", std::ios::binary) << hdr << idx_rows;
    std::ofstream(pack / "dense.bin", std::ios::binary).write((const char*) dense.data(), (std::streamsize) dense.size());
    write_q2_0_gguf(shard, mats);

    const uint64_t etotal = (uint64_t) (g.n_layers * g.n_expert) * efmt.bytes;
    const std::string q2_type = std::to_string(static_cast<int>(strata::quant::Type::Q2_0));
    std::string ne = "# strata native experts v4: (n_expert " + std::to_string(g.n_expert) + ", total " +
                     std::to_string(etotal) + ")\n";
    for (int64_t l = 0; l < g.n_layers; ++l)
        ne += std::to_string(l) + " " + q2_type + " " + q2_type + " " +
              std::to_string((uint64_t) (l * g.n_expert) * efmt.bytes) + " " + std::to_string(efmt.bytes) + " 0 0 0\n";
    std::ofstream(pack / "native_experts.txt", std::ios::binary) << ne;
}

double max_rel_diff(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size() || a.empty()) return 1e9;
    double worst = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) return 1e9;
        const double denom = std::max({1.0, (double) std::fabs(a[i]), (double) std::fabs(b[i])});
        worst = std::max(worst, (double) std::fabs(a[i] - b[i]) / denom);
    }
    return worst;
}

bool all_finite_nonzero(const std::vector<float>& v) {
    if (v.empty()) return false;
    double norm = 0.0;
    for (float x : v) {
        if (!std::isfinite(x)) return false;
        norm += (double) x * x;
    }
    return norm > 1e-6;
}

}

int main() {
    configure_compact_layer_major_env();

    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::printf("lora_lm_prefill_parity: no GPU, skipped\n");
        return 77;
    }
    ck(cudaSetDevice(0), "set device");

    strata::core::ModelGeometry g = strata::core::kCompiledGeometry;
    g.n_layers = 4;
    g.n_expert = 10;
    g.n_vocab = 256;

    std::string err;
    strata::kernels::cpu::NativeFmt efmt;
    if (!strata::kernels::cpu::native_fmt(static_cast<int>(strata::quant::Type::Q2_0),
                                          static_cast<int>(strata::quant::Type::Q2_0), g.n_embd, g.n_ff, efmt, err)) {
        std::fprintf(stderr, "native_fmt: %s\n", err.c_str());
        return 2;
    }

    TempDir tmp;
    const fs::path pack = tmp.path / "pack";
    const fs::path shard = tmp.path / "shard.gguf";
    write_fixture_pack(pack, shard, g, efmt);

    if (!strata::kernels::cpu::expert_layout_load(pack.string(), g.n_layers, g.n_expert, err)) {
        std::fprintf(stderr, "expert_layout_load: %s\n", err.c_str());
        return 2;
    }

    std::set<std::string> skip;
    const std::vector<std::string> shards{shard.string()};
    if (!strata::core::NativeDense::served_names(shards, false, skip, err)) {
        std::fprintf(stderr, "served_names: %s\n", err.c_str());
        return 2;
    }
    uint64_t pool_bytes = 0;
    if (!strata::core::WeightTable::pool_bytes(pack.string(), pool_bytes, err, &skip)) {
        std::fprintf(stderr, "pool_bytes: %s\n", err.c_str());
        return 2;
    }
    void* wt_arena = nullptr;
    ck(cudaMalloc(&wt_arena, pool_bytes ? pool_bytes : 256), "wt_arena");
    strata::core::WeightTable wt;
    strata::core::NativeDense dense;
    if (!wt.load(pack.string(), wt_arena, pool_bytes ? pool_bytes : 256, err, &skip) ||
        !dense.load(shards, wt, err, false) ||
        !strata::core::check_all(wt, g, err)) {
        std::fprintf(stderr, "weights load/check: %s\n", err.c_str());
        return 2;
    }

    const int64_t total_experts = g.n_layers * g.n_expert;
    std::vector<int64_t> slot_bytes((size_t) total_experts, (int64_t) efmt.bytes);
    strata::core::ExpertCache cache;
    if (!cache.open_sized(slot_bytes, g.n_layers, g.n_expert, err)) {
        std::fprintf(stderr, "cache.open_sized: %s\n", err.c_str());
        return 2;
    }
    std::vector<int32_t> host_res((size_t) total_experts, -1);
    std::vector<uint8_t> eblob((size_t) efmt.bytes);
    for (int64_t l = 0; l < g.n_layers; ++l) {
        for (int64_t e = 0; e < g.n_expert; ++e) {
            const int32_t slot = cache.admit(l, e);
            const uint32_t es = (uint32_t) (l * 101 + e * 17 + 3);
            fill_q2_0(eblob.data(), (uint64_t) (g.n_embd * g.n_ff), 0.004f, es);
            fill_q2_0(eblob.data() + efmt.up_off, (uint64_t) (g.n_embd * g.n_ff), 0.004f, es + 1);
            fill_q2_0(eblob.data() + efmt.down_off, (uint64_t) (g.n_ff * g.n_embd), 0.006f, es + 2);
            if (slot < 0 || !cache.fill_slot_blocking(slot, eblob.data(), err, (int64_t) efmt.bytes)) {
                std::fprintf(stderr, "cache.fill_slot: %s\n", err.c_str());
                return 2;
            }
            host_res[(size_t) (l * g.n_expert + e)] = slot;
        }
    }

    constexpr int64_t kMaxCells = 128, kChunk = 32;
    const uint64_t ss_bytes = strata::core::session_bytes(g, kMaxCells, g.n_expert_used);
    void *ss0_mem = nullptr, *ss1_mem = nullptr;
    ck(cudaMalloc(&ss0_mem, ss_bytes), "ss0_mem");
    ck(cudaMalloc(&ss1_mem, ss_bytes), "ss1_mem");
    strata::core::SessionState ss0, ss1;
    if (!strata::core::session_init(g, kMaxCells, g.n_expert_used, ss0_mem, ss0) ||
        !strata::core::session_init(g, kMaxCells, g.n_expert_used, ss1_mem, ss1)) {
        std::fprintf(stderr, "session_init failed\n");
        return 2;
    }

    cudaStream_t stream = nullptr;
    ck(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "stream");

    const uint64_t pf_bytes = strata::prefill::Prefill::bytes_needed(g, ss0, kChunk, false);
    void* pf_mem = nullptr;
    ck(cudaMalloc(&pf_mem, pf_bytes), "pf_mem");
    strata::prefill::Prefill pf;
    if (!pf.init(wt, g, ss0, nullptr, &cache, host_res.data(), kChunk, stream, err, pf_mem, pf_bytes)) {
        std::fprintf(stderr, "Prefill::init: %s\n", err.c_str());
        return 2;
    }

    std::mt19937 rng(2026);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<strata::kernels::LoraLayerHost> lora_layers((size_t) g.n_layers);
    constexpr int64_t kRank = 16;
    for (int64_t l : {0, 2, 3}) {
        auto& h = lora_layers[(size_t) l];
        h.rank = kRank;
        h.n_in = strata::core::is_qsa_layer(g, l) ? g.n_head * g.head_dim : g.ssm_value_dim;
        h.n_out = g.n_embd;
        h.a.resize((size_t) (h.rank * h.n_in));
        h.b.resize((size_t) (h.n_out * h.rank));
        for (float& v : h.a) v = nd(rng) * 0.025f;
        for (float& v : h.b) v = nd(rng) * 0.06f;
    }
    if (!strata::kernels::lora_upload(lora_layers, err)) {
        std::fprintf(stderr, "lora_upload: %s\n", err.c_str());
        return 2;
    }

    const uint64_t alloc_bytes = (pool_bytes ? pool_bytes : 256) + dense.allocated_bytes() + (uint64_t) cache.bytes() +
                                 2 * ss_bytes + pf_bytes + strata::kernels::lora_device_bytes();
    const double alloc_mib = (double) alloc_bytes / (1024.0 * 1024.0);
    std::printf("lora_lm_prefill_parity: 4 layers (3 GDN + 1 QSA), 10 experts, %.1f MiB test device allocation\n", alloc_mib);
    check(alloc_mib < 500.0, "test device allocation < 500 MiB");

    const int64_t D = g.hc_dim();
    std::vector<float> captured;
    pf.on_chunk = [&](const float* R_rows, int64_t T, int64_t, std::string&) {
        const size_t base = captured.size();
        captured.resize(base + (size_t) (T * D));
        ck(cudaMemcpy(captured.data() + base, R_rows, (size_t) (T * D) * sizeof(float), cudaMemcpyDeviceToHost), "copy R");
        return true;
    };

    const std::vector<int64_t> prompt0 = {5, 11, 23, 37, 41, 59, 73, 89, 101, 113, 131, 149, 167, 181, 199, 211};
    const std::vector<int64_t> prompt1 = {7, 19, 31, 47, 61, 79, 97, 109, 127, 151, 173, 193};

    auto run_chunk = [&](bool lora_on, const std::vector<int64_t>& toks) {
        strata::kernels::lora_set_enabled(lora_on);
        strata::core::session_zero(ss0, g, nullptr, stream);
        ck(cudaStreamSynchronize(stream), "zero ss0");
        captured.clear();
        if (!pf.run(toks.data(), (int64_t) toks.size(), 0, err)) {
            std::fprintf(stderr, "Prefill::run: %s\n", err.c_str());
            std::exit(2);
        }
        return captured;
    };

    auto run_lm = [&](bool lora_on, const std::vector<int64_t>& toks) {
        strata::kernels::lora_set_enabled(lora_on);
        strata::core::session_zero(ss0, g, nullptr, stream);
        ck(cudaStreamSynchronize(stream), "zero ss0");
        captured.clear();
        strata::prefill::Prefill::Seg seg;
        seg.tokens = toks.data();
        seg.n = (int64_t) toks.size();
        seg.pos0 = 0;
        if (!pf.run_multi({seg}, err)) {
            std::fprintf(stderr, "Prefill::run_multi: %s\n", err.c_str());
            std::exit(2);
        }
        return captured;
    };

    const uint64_t gdn_floats = (uint64_t) g.n_gdn_layers() *
                                ((uint64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size +
                                 (uint64_t) g.ssm_conv_channels * (g.ssm_d_conv - 1));
    auto read_gdn = [&](const strata::core::SessionState& s) {
        std::vector<float> out((size_t) gdn_floats);
        ck(cudaMemcpy(out.data(), s.gdn_state, out.size() * sizeof(float), cudaMemcpyDeviceToHost), "copy gdn");
        return out;
    };

    const std::vector<float> R_chunk_off = run_chunk(false, prompt0);
    const std::vector<float> R_lm_off = run_lm(false, prompt0);
    const std::vector<float> R_chunk_on = run_chunk(true, prompt0);
    const std::vector<float> R_lm_on = run_lm(true, prompt0);

    const double d_off = max_rel_diff(R_lm_off, R_chunk_off);
    const double d_effect = max_rel_diff(R_chunk_on, R_chunk_off);
    const double d_on = max_rel_diff(R_lm_on, R_chunk_on);
    const double d_lm_shift = max_rel_diff(R_lm_on, R_lm_off);

    check(all_finite_nonzero(R_chunk_off), "R_chunk_off finite and non-zero");
    {
        char buf[128];
        std::snprintf(buf, sizeof buf, "LoRA off: R_lm_off vs R_chunk_off max rel diff %.2e (< 1e-3)", d_off);
        check(d_off < 1e-3, buf);
    }
    {
        char buf[128];
        std::snprintf(buf, sizeof buf, "LoRA on (chunk-major): R_chunk_on vs R_chunk_off shift %.2e (> 1e-2)", d_effect);
        check(d_effect > 1e-2, buf);
    }
    {
        char buf[128];
        std::snprintf(buf, sizeof buf, "LoRA on (layer-major): R_lm_on vs R_chunk_on diff %.2e (< 1e-3; vs off %.2e)",
                      d_on, d_lm_shift);
        check(d_on < 1e-3, buf);
    }

    (void) run_chunk(false, prompt1);
    const std::vector<float> gdn1_chunk_off = read_gdn(ss0);
    (void) run_chunk(true, prompt1);
    const std::vector<float> gdn1_chunk_on = read_gdn(ss0);

    strata::kernels::lora_set_enabled(true);
    strata::core::session_zero(ss0, g, nullptr, stream);
    strata::core::session_zero(ss1, g, nullptr, stream);
    ck(cudaStreamSynchronize(stream), "zero ss0/ss1");
    captured.clear();
    strata::prefill::Prefill::Seg s0{prompt0.data(), (int64_t) prompt0.size(), 0, {&ss0}};
    strata::prefill::Prefill::Seg s1{prompt1.data(), (int64_t) prompt1.size(), 0, {&ss1}};
    if (!pf.run_multi({s0, s1}, err)) {
        std::fprintf(stderr, "Prefill::run_multi (2 prompts): %s\n", err.c_str());
        return 2;
    }
    const std::vector<float> R_multi0 = captured;
    const std::vector<float> gdn1_multi = read_gdn(ss1);

    const double d_m0 = max_rel_diff(R_multi0, R_chunk_on);
    const double d_g1_on = max_rel_diff(gdn1_multi, gdn1_chunk_on);
    const double d_g1_off = max_rel_diff(gdn1_multi, gdn1_chunk_off);
    {
        char buf[128];
        std::snprintf(buf, sizeof buf, "2-prompt co-read seg 0: R vs R_chunk_on diff %.2e (< 1e-3)", d_m0);
        check(d_m0 < 1e-3, buf);
    }
    {
        char buf[128];
        std::snprintf(buf, sizeof buf, "2-prompt co-read seg 1: GDN state vs on %.2e (< 1e-3; vs off %.2e)",
                      d_g1_on, d_g1_off);
        check(d_g1_on < 1e-3 && d_g1_off > 1e-3, buf);
    }

    pf.reset();
    (void) cudaFree(pf_mem);
    strata::core::session_release(ss0);
    strata::core::session_release(ss1);
    delete[] ss0.qsa_states;
    delete[] ss1.qsa_states;
    (void) cudaStreamDestroy(stream);
    (void) cudaFree(ss0_mem);
    (void) cudaFree(ss1_mem);
    cache.close();
    dense.release();
    (void) cudaFree(wt_arena);

    std::printf(g_fail ? "lora_lm_prefill_parity: %d FAILED\n" : "lora_lm_prefill_parity: all ok\n", g_fail);
    return g_fail ? 1 : 0;
}
