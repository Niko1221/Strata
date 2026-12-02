// engine/tests/loop_adapter_cuda_bench.cu
// Standalone CPU-vs-CUDA numerical parity test & real-GPU full-pass benchmark for
// Qwen3.8-Flash-Next Looped Adapter (--loop-adapter) + RH-ShinkaEvolve CUDA kernel genomes.
#include "strata/kernels/loop_adapter.hpp"
#include "strata/math/qwen38_loop_rh.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

using namespace strata::kernels;
using namespace strata::math;

#define CHECK_CUDA(call) do { \
    cudaError_t _e = (call); \
    if (_e != cudaSuccess) { \
        std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
        std::exit(1); \
    } \
} while (0)

namespace {

struct TensorDef {
    std::string name;
    std::vector<int64_t> shape;
    std::vector<float> data;
};

float det_val(uint64_t seed, size_t idx, float scale) {
    uint64_t x = seed ^ (idx * 0x9E3779B97F4A7C15ull);
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    x = x ^ (x >> 31);
    double u = (double)(x >> 11) * (1.0 / 9007199254740992.0);
    return (float)((u * 2.0 - 1.0) * scale);
}

std::vector<float> make_vec(size_t n, uint64_t seed, float scale) {
    std::vector<float> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = det_val(seed, i, scale);
    return v;
}

bool write_synthetic_checkpoint(const std::string& st_path, int n_embd, int hc, int rank, int core_start, int core_end,
                                int t_max) {
    const int hc_dim = n_embd * hc;
    const int core_len = core_end - core_start;
    std::vector<TensorDef> defs;

    auto add = [&](const std::string& name, std::vector<int64_t> shape, uint64_t seed, float scale) {
        size_t n = 1;
        for (int64_t d : shape) n *= (size_t) d;
        defs.push_back(TensorDef{name, std::move(shape), make_vec(n, seed, scale)});
    };

    // HCWorkspaceEntry
    add("workspace_entry.norm_s.weight", {hc_dim}, 101, 0.5f);
    add("workspace_entry.norm_a.weight", {hc_dim}, 102, 0.5f);
    add("workspace_entry.entry_a.weight", {rank, 2 * hc_dim}, 103, 0.02f);
    add("workspace_entry.entry_b.weight", {hc_dim, rank}, 104, 0.02f);
    add("workspace_entry.gate_s", {t_max - 1, hc_dim}, 105, 0.3f);
    add("workspace_entry.gate_m", {t_max - 1, hc_dim}, 106, 0.3f);

    // HCCrossPassMixer per core_step
    for (int s = 0; s < core_len; ++s) {
        std::string p = "cross_pass_mixers." + std::to_string(s) + ".";
        add(p + "norm.weight", {hc_dim}, 200 + s * 10 + 1, 0.5f);
        add(p + "mix_a.weight", {rank, hc_dim}, 200 + s * 10 + 2, 0.02f);
        add(p + "mix_b.weight", {hc_dim, rank}, 200 + s * 10 + 3, 0.02f);
        add(p + "gamma", {t_max - 1, hc_dim}, 200 + s * 10 + 4, 0.25f);
        add(p + "delta_kappa", {t_max - 1, hc_dim}, 200 + s * 10 + 5, 0.1f);
    }

    // Core LoRA hooks on every core layer (realistic Qwen3.8-Flash-Next dimensions, rank=32 for LoRAs)
    const int lora_r = 32;
    struct ProjShape { const char* suffix; int in_d; int out_d; };
    const ProjShape gdn_projs[] = {
        {"linear_attn.in_proj_qkv", n_embd, 6144},
        {"linear_attn.in_proj_z",   n_embd, 2048},
        {"linear_attn.in_proj_a",   n_embd, 32},
        {"linear_attn.in_proj_b",   n_embd, 32},
        {"linear_attn.out_proj",    2048,   n_embd},
    };
    const ProjShape qsa_projs[] = {
        {"self_attn.q_proj", n_embd, 4096},
        {"self_attn.k_proj", n_embd, 1024},
        {"self_attn.v_proj", n_embd, 1024},
        {"self_attn.o_proj", 4096,   n_embd},
    };
    const ProjShape moe_projs[] = {
        {"mlp.gate",                   n_embd, 256},
        {"mlp.shared_expert.gate_proj", n_embd, 1024},
        {"mlp.shared_expert.up_proj",   n_embd, 1024},
        {"mlp.shared_expert.down_proj", 1024,   n_embd},
    };

    for (int l = core_start; l < core_end; ++l) {
        const bool is_qsa = ((l % 4) == 3);
        const std::string lp = "base_model.model.model.layers." + std::to_string(l) + ".";
        auto emit = [&](const ProjShape& ps, uint64_t seed) {
            std::string base = lp + ps.suffix + ".";
            add(base + "lora_A.weight", {lora_r, ps.in_d}, seed + 1, 0.02f);
            add(base + "lora_B.weight", {ps.out_d, lora_r}, seed + 2, 0.02f);
            add(base + "pass_gate", {t_max - 1}, seed + 3, 0.5f);
        };
        if (is_qsa) {
            for (int i = 0; i < 4; ++i) emit(qsa_projs[i], 10000 + l * 100 + i * 7);
        } else {
            for (int i = 0; i < 5; ++i) emit(gdn_projs[i], 20000 + l * 100 + i * 7);
        }
        for (int i = 0; i < 4; ++i) emit(moe_projs[i], 30000 + l * 100 + i * 7);
    }

    // Build safetensors JSON header
    std::ostringstream js;
    js << "{";
    uint64_t off = 0;
    for (size_t i = 0; i < defs.size(); ++i) {
        const auto& d = defs[i];
        uint64_t nbytes = d.data.size() * sizeof(float);
        if (i > 0) js << ",";
        js << "\"" << d.name << "\":{\"dtype\":\"F32\",\"shape\":[";
        for (size_t k = 0; k < d.shape.size(); ++k) {
            if (k > 0) js << ",";
            js << d.shape[k];
        }
        js << "],\"data_offsets\":[" << off << "," << (off + nbytes) << "]}";
        off += nbytes;
    }
    js << "}";
    std::string hdr = js.str();
    while (hdr.size() % 8 != 0) hdr.push_back(' ');

    std::ofstream f(st_path, std::ios::binary);
    if (!f) return false;
    uint64_t hdr_len = hdr.size();
    f.write(reinterpret_cast<const char*>(&hdr_len), 8);
    f.write(hdr.data(), (std::streamsize) hdr.size());
    for (const auto& d : defs) {
        f.write(reinterpret_cast<const char*>(d.data.data()), (std::streamsize) (d.data.size() * sizeof(float)));
    }
    f.close();

    // Sidecar JSON
    std::string jpath = st_path;
    size_t dot = jpath.rfind(".safetensors");
    if (dot != std::string::npos) jpath.replace(dot, 12, ".json");
    std::ofstream jf(jpath);
    jf << "{\"core_start\":" << core_start << ",\"core_end\":" << core_end
       << ",\"coda_lora_layers\":0,\"t_max\":" << t_max
       << ",\"lora_alpha\":32.0,\"per_pass_conditioning\":true,\"mode\":\"gated_workspace\"}\n";
    return jf.good();
}

struct DiffStats {
    double max_abs = 0.0;
    double cosine = 1.0;
};

DiffStats compare_vecs(const std::vector<float>& a, const std::vector<float>& b) {
    double ma = 0.0, dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        double da = a[i], db = b[i];
        ma = std::max(ma, std::abs(da - db));
        dot += da * db;
        na += da * da;
        nb += db * db;
    }
    double cos = (na > 0.0 && nb > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : 1.0;
    return DiffStats{ma, cos};
}

double median_us(std::vector<double>& v) {
    std::sort(v.begin(), v.end());
    size_t n = v.size();
    return (n % 2 == 1) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

}  // namespace

int main(int argc, char** argv) {
    int device = 0;
    std::string cfg_spec;
    std::string ckpt_path = "qwen38_loop_synth.safetensors";
    int n_trials = 7;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--device" && i + 1 < argc) device = std::atoi(argv[++i]);
        else if (a == "--cfg" && i + 1 < argc) cfg_spec = argv[++i];
        else if (a == "--ckpt" && i + 1 < argc) ckpt_path = argv[++i];
        else if (a == "--trials" && i + 1 < argc) n_trials = std::atoi(argv[++i]);
    }

    CHECK_CUDA(cudaSetDevice(device));
    cudaDeviceProp prop{};
    CHECK_CUDA(cudaGetDeviceProperties(&prop, device));

    const int n_embd = 2560;
    const int hc = 4;
    const int hc_dim = n_embd * hc;
    const int rank = 128;
    const int core_start = 16;
    const int core_end = 32;
    const int t_max = 3;

    // Create synthetic checkpoint once if absent
    {
        std::ifstream chk(ckpt_path, std::ios::binary);
        if (!chk.good()) {
            if (!write_synthetic_checkpoint(ckpt_path, n_embd, hc, rank, core_start, core_end, t_max)) {
                std::fprintf(stderr, "Failed to write synthetic checkpoint %s\n", ckpt_path.c_str());
                return 1;
            }
        }
    }

    std::string summary, err;
    if (!loop_adapter_load(ckpt_path, 2, 0.15f, 48, n_embd, hc, summary, err)) {
        std::fprintf(stderr, "loop_adapter_load failed: %s\n", err.c_str());
        return 1;
    }

    const int max_tok = 32;
    const int max_io_dim = 16384;
    float *d_anchor = nullptr, *d_mprev = nullptr, *d_r = nullptr;
    float *d_x = nullptr, *d_y = nullptr, *d_y_a = nullptr, *d_y_b = nullptr;
    float *d_dt = nullptr, *d_ssma = nullptr, *d_gout = nullptr, *d_bout = nullptr;
    CHECK_CUDA(cudaMalloc(&d_anchor, (size_t) max_tok * hc_dim * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_mprev, (size_t) max_tok * hc_dim * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_r, (size_t) max_tok * hc_dim * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_x, (size_t) max_tok * max_io_dim * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_y, (size_t) max_tok * max_io_dim * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_y_a, (size_t) max_tok * 64 * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_y_b, (size_t) max_tok * 64 * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_dt, 64 * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_ssma, 64 * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_gout, (size_t) max_tok * 64 * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_bout, (size_t) max_tok * 64 * sizeof(float)));

    std::vector<float> h_anchor = make_vec((size_t) max_tok * hc_dim, 777, 0.5f);
    std::vector<float> h_mprev = make_vec((size_t) max_tok * hc_dim, 888, 0.5f);
    std::vector<float> h_x = make_vec((size_t) max_tok * max_io_dim, 999, 0.5f);
    std::vector<float> h_dt = make_vec(64, 1111, 0.5f);
    std::vector<float> h_ssma = make_vec(64, 1112, -0.5f);

    CHECK_CUDA(cudaMemcpy(d_anchor, h_anchor.data(), h_anchor.size() * 4, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_mprev, h_mprev.data(), h_mprev.size() * 4, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_x, h_x.data(), h_x.size() * 4, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_dt, h_dt.data(), h_dt.size() * 4, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_ssma, h_ssma.data(), h_ssma.size() * 4, cudaMemcpyHostToDevice));

    cudaStream_t stream = nullptr;
    CHECK_CUDA(cudaStreamCreate(&stream));

    auto run_hook = [&](int l, LoopTarget tgt, int nt, float* y_dst) {
        const LoopLoraPair* lp = loop_adapter().lora(1, l, tgt);
        if (!lp) return;
        loop_lora_add(d_x, lp->in_dim, y_dst, lp->out_dim, 1, l, tgt, nt, stream);
    };

    auto run_full_core_pass = [&](int nt) {
        loop_workspace_entry(d_anchor, d_mprev, d_r, 0, nt, stream);
        for (int s = 0; s < 16; ++s) {
            int l = core_start + s;
            loop_cross_pass_mixer(d_r, d_mprev, d_r, 0, s, nt, stream);
            if ((l % 4) == 3) {
                run_hook(l, LoopTarget::kQsaQ, nt, d_y);
                run_hook(l, LoopTarget::kQsaK, nt, d_y);
                run_hook(l, LoopTarget::kQsaV, nt, d_y);
                run_hook(l, LoopTarget::kQsaO, nt, d_y);
            } else {
                run_hook(l, LoopTarget::kGdnQkv, nt, d_y);
                run_hook(l, LoopTarget::kGdnZ, nt, d_y);
                run_hook(l, LoopTarget::kGdnA, nt, d_y_a);
                run_hook(l, LoopTarget::kGdnB, nt, d_y_b);
                loop_gdn_ab_epilogue(d_y_a, d_y_b, d_dt, d_ssma, d_gout, d_bout, 48, nt, stream);
                run_hook(l, LoopTarget::kGdnOut, nt, d_y);
            }
            run_hook(l, LoopTarget::kMoeGate, nt, d_y);
            run_hook(l, LoopTarget::kShGate, nt, d_y);
            run_hook(l, LoopTarget::kShUp, nt, d_y);
            run_hook(l, LoopTarget::kShDown, nt, d_y);
        }
        loop_cd_hidden(d_r, d_mprev, d_r, 0.15f, nt, stream);
    };

    // 1. Capture baseline reference outputs for parity check (nt=1 and nt=4)
    auto capture_outputs = [&](int nt, std::vector<float>& out_r, std::vector<float>& out_y) {
        CHECK_CUDA(cudaMemsetAsync(d_y, 0, (size_t) nt * max_io_dim * 4, stream));
        CHECK_CUDA(cudaMemsetAsync(d_y_a, 0, (size_t) nt * 64 * 4, stream));
        CHECK_CUDA(cudaMemsetAsync(d_y_b, 0, (size_t) nt * 64 * 4, stream));
        run_full_core_pass(nt);
        CHECK_CUDA(cudaStreamSynchronize(stream));
        out_r.resize((size_t) nt * hc_dim);
        out_y.resize((size_t) nt * n_embd);
        CHECK_CUDA(cudaMemcpy(out_r.data(), d_r, out_r.size() * 4, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(out_y.data(), d_y, out_y.size() * 4, cudaMemcpyDeviceToHost));
    };

    loop_adapter_set_cuda_config(LoopCudaKernelConfig::baseline());
    std::vector<float> ref_r1, ref_y1, ref_r4, ref_y4;
    capture_outputs(1, ref_r1, ref_y1);
    capture_outputs(4, ref_r4, ref_y4);

    // 2. Apply requested candidate config
    LoopCudaKernelConfig cand_cfg = cfg_spec.empty() ? LoopCudaKernelConfig{} : LoopCudaKernelConfig::from_spec(cfg_spec.c_str());
    loop_adapter_set_cuda_config(cand_cfg);

    std::vector<float> cand_r1, cand_y1, cand_r4, cand_y4;
    capture_outputs(1, cand_r1, cand_y1);
    capture_outputs(4, cand_r4, cand_y4);

    DiffStats d_r1 = compare_vecs(ref_r1, cand_r1);
    DiffStats d_y1 = compare_vecs(ref_y1, cand_y1);
    DiffStats d_r4 = compare_vecs(ref_r4, cand_r4);
    DiffStats d_y4 = compare_vecs(ref_y4, cand_y4);
    double max_abs = std::max({d_r1.max_abs, d_y1.max_abs, d_r4.max_abs, d_y4.max_abs});
    double min_cos = std::min({d_r1.cosine, d_y1.cosine, d_r4.cosine, d_y4.cosine});
    bool parity_ok = (max_abs <= 1e-4) && (min_cos >= 0.999999);

    // 3. Benchmark full 16-layer core pass (nt=1, nt=4, nt=32)
    auto bench_nt = [&](int nt, int inner_iters) {
        for (int w = 0; w < 3; ++w) run_full_core_pass(nt);
        CHECK_CUDA(cudaStreamSynchronize(stream));
        std::vector<double> samples;
        for (int t = 0; t < n_trials; ++t) {
            auto t0 = std::chrono::steady_clock::now();
            for (int k = 0; k < inner_iters; ++k) run_full_core_pass(nt);
            CHECK_CUDA(cudaStreamSynchronize(stream));
            auto t1 = std::chrono::steady_clock::now();
            samples.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count() / inner_iters);
        }
        return median_us(samples);
    };

    double us_nt1 = bench_nt(1, 10);
    double us_nt4 = bench_nt(4, 6);
    double us_nt32 = bench_nt(32, 4);

    std::printf(
        "{\"device\":%d,\"gpu\":\"%s\",\"sm\":\"%d.%d\",\"cfg\":\"%s\","
        "\"parity_ok\":%s,\"max_abs\":%.3e,\"min_cosine\":%.9f,"
        "\"pass_us_nt1\":%.2f,\"pass_us_nt4\":%.2f,\"pass_us_nt32\":%.2f}\n",
        device, prop.name, prop.major, prop.minor, cand_cfg.to_spec().c_str(),
        parity_ok ? "true" : "false", max_abs, min_cos, us_nt1, us_nt4, us_nt32);

    cudaStreamDestroy(stream);
    cudaFree(d_anchor); cudaFree(d_mprev); cudaFree(d_r);
    cudaFree(d_x); cudaFree(d_y); cudaFree(d_y_a); cudaFree(d_y_b);
    cudaFree(d_dt); cudaFree(d_ssma); cudaFree(d_gout); cudaFree(d_bout);
    loop_adapter_free();
    return parity_ok ? 0 : 2;
}
