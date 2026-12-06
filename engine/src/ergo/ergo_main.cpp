// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Strata Contributors
//
// engine/src/ergo/ergo_main.cpp - CLI entrypoint for `strata-ergo` (Amazon-FMR/Ergo 12 GB VRAM engine).

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "ergo_config.hpp"
#include "ergo_cpu_backend.hpp"
#include "ergo_mxfp4.hpp"
#include "ergo_weight_store.hpp"

#ifdef STRATA_ERGO_ENABLE_CUDA
#include "cuda/ergo_cuda_backend.hpp"
#endif

namespace {

void print_usage(const char* prog) {
    std::fprintf(stderr,
        "Usage: %s [options]\n"
        "  --plan                  Print 12 GB VRAM budget ledger (full 1.1T Ergo or --model config.json)\n"
        "  --self-test             Run built-in MXFP4, residual-gate, and 12 GB VRAM planner self-tests\n"
        "  --bench-full-scale      Allocate full 1.1T Ergo VRAM layout on GPU and verify <= budget\n"
        "  --model <dir>           Directory containing config.json + safetensors shards\n"
        "  --tokens <id,id,...>    Comma-separated input token IDs (default: 2)\n"
        "  --max-tokens <N>        Number of tokens to generate (default: 1)\n"
        "  --dump-logits <path>    Write final FP32 logits to binary file\n"
        "  --vram-budget-mib <N>   Hard VRAM cap in MiB (default: 11264 = 11.0 GiB for 12 GB GPUs)\n"
        "  --ram-budget-mib <N>    Host RAM expert LRU cache budget in MiB (default: 16384)\n"
        "  --ctx <N>               Max context length for Global NoPE KV cache (default: 32768)\n"
        "  --kv-dtype <fp8|fp16>   KV cache dtype (default: fp8)\n"
        "  --lm-head-chunk <N>     Vocab rows per LM-head stream chunk (default: 32768)\n"
        "  --dense-ffn-chunk <N>   Intermediate rows per Layer-0 dense FFN chunk (default: 8192)\n"
        "  --device <N>            CUDA device index (default: 0)\n"
        "  --devices <a,b,...>     Split the layers over several CUDA devices (budget is per device)\n"
        "  --trunk <auto|stream|resident>  Keep layer trunks in VRAM when they fit (default: auto)\n"
        "  --layers-per-device <N> Cap on layers per device in the resident layout (default: fill by VRAM)\n"
        "  --cpu-experts           Compute routed experts that are not in VRAM on the CPU from host RAM\n"
        "  --trunk-dtype <bf16|int8|mxfp4>  Resident trunk + LM head precision; int8 halves and mxfp4 (4-bit)\n"
        "                          quarters their VRAM (both lossy, default: bf16)\n"
        "  --no-split-experts      With --cpu-experts and several GPUs: keep a layer's experts on its own GPU\n"
        "  --cpu-threads <N>       Threads for --cpu-experts (default: all hardware threads)\n"
        "  --upload-per-layer <N>  With --cpu-experts: also upload N experts per layer to the GPU (default: 0)\n"
        "  --io-threads <N>        Parallel shard read threads (default: 16)\n"
        "  --no-direct-io          Read experts through the page cache instead of O_DIRECT\n"
        "  --no-host-trunk-cache   Re-read streamed trunks from disk on every token\n"
        "  (--vram-budget-mib 0 uses all free VRAM minus 512 MiB on each device)\n"
        "  --cpu                   Force CPU reference engine\n",
        prog);
}

std::vector<int> parse_tokens(const std::string& s) {
    std::vector<int> out;
    std::stringstream ss(s);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        if (!tok.empty()) out.push_back(std::atoi(tok.c_str()));
    }
    return out;
}

int run_self_test() {
    using namespace strata::ergo;

    // 1. MXFP4 round-trip dot product test
    std::vector<float> row(128), x(128);
    for (int i = 0; i < 128; ++i) {
        row[i] = std::sin(static_cast<float>(i) * 0.17f) * 3.5f;
        x[i]   = std::cos(static_cast<float>(i) * 0.23f) * 1.2f;
    }
    std::vector<uint8_t> packed(64), scales(4);
    mxfp4_quantize_row_f32(row.data(), 128, packed.data(), scales.data());
    const float dot_q = mxfp4_dot_row_f32(packed.data(), scales.data(), x.data(), 128);
    float dot_ref = 0.0f;
    for (int i = 0; i < 128; ++i) dot_ref += row[i] * x[i];
    const float rel_err = std::fabs(dot_q - dot_ref) / std::max(1e-5f, std::fabs(dot_ref));
    if (rel_err > 0.15f) {
        std::fprintf(stderr, "[FAIL] MXFP4 dot rel_err=%.4f (ref=%.4f, q=%.4f)\n", rel_err, dot_ref, dot_q);
        return 1;
    }
    std::printf("[PASS] MXFP4 quantize+dot self-test (ref=%.4f, mxfp4=%.4f, rel_err=%.4f)\n", dot_ref, dot_q, rel_err);

    // 2. Ergo residual gate math verification at w=0:
    //    sigmoid(0) = 0.5, softplus(0) = ln(2), resid_scale = sqrt(1.5) * exp(-0.5*ln(2)) = sqrt(1.5/2) = sqrt(0.75)
    float bs = 0.0f, rs = 0.0f;
    ergo_residual_gate_scales(0.0f, bs, rs);
    const float exp_rs = std::sqrt(0.75f);
    if (std::fabs(bs - 0.5f) > 1e-6f || std::fabs(rs - exp_rs) > 1e-6f) {
        std::fprintf(stderr, "[FAIL] Residual gate at w=0: bs=%.6f rs=%.6f (expected 0.5, %.6f)\n", bs, rs, exp_rs);
        return 1;
    }
    std::printf("[PASS] Ergo residual gate self-test (w=0 -> branch=%.6f, resid=%.6f)\n", bs, rs);

    // 3. Full 1.1T Ergo 12 GB & 10 GB VRAM planner verification
    ErgoConfig full_cfg{};
    if (full_cfg.num_swa_layers() != 48 || full_cfg.num_global_layers() != 16 || full_cfg.num_moe_layers() != 63) {
        std::fprintf(stderr, "[FAIL] Layer counts wrong: swa=%d global=%d moe=%d\n",
                     full_cfg.num_swa_layers(), full_cfg.num_global_layers(), full_cfg.num_moe_layers());
        return 1;
    }

    for (uint64_t budget_mib : {11264ULL, 9216ULL}) {
        ErgoRuntimeOpts o{};
        o.vram_budget_mib = budget_mib;
        o.max_seq_len = 32768;
        o.kv_dtype = KvDtype::FP8_E4M3;
        const ErgoVramPlan p = plan_ergo_vram(full_cfg, o);
        if (!p.fits || p.total_planned_bytes > p.vram_budget_bytes || p.vram_expert_cache_slots <= 0) {
            std::fprintf(stderr, "[FAIL] 1.1T Ergo plan failed for %llu MiB budget: %s\n",
                         static_cast<unsigned long long>(budget_mib), p.reason.c_str());
            return 1;
        }
        std::printf("[PASS] 1.1T Ergo VRAM plan @ %llu MiB: fixed=%.1f MiB, total=%.1f MiB, %d VRAM experts\n",
                    static_cast<unsigned long long>(budget_mib),
                    static_cast<double>(p.fixed_working_bytes) / (1024.0 * 1024.0),
                    static_cast<double>(p.total_planned_bytes) / (1024.0 * 1024.0),
                    p.vram_expert_cache_slots);
    }
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    using namespace strata::ergo;

    bool do_plan = false;
    bool do_self_test = false;
    bool do_bench = false;
    std::string model_dir;
    std::string tokens_str = "2";
    std::string dump_logits_path;
    int max_tokens = 1;
    ErgoRuntimeOpts opts{};

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto need = [&](const char* flag) -> const char* {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "Missing value for %s\n", flag);
                std::exit(2);
            }
            return argv[++i];
        };
        if (a == "--help" || a == "-h") { print_usage(argv[0]); return 0; }
        else if (a == "--plan") do_plan = true;
        else if (a == "--self-test") do_self_test = true;
        else if (a == "--bench-full-scale") do_bench = true;
        else if (a == "--model") model_dir = need("--model");
        else if (a == "--tokens") tokens_str = need("--tokens");
        else if (a == "--max-tokens") max_tokens = std::atoi(need("--max-tokens"));
        else if (a == "--dump-logits") dump_logits_path = need("--dump-logits");
        else if (a == "--vram-budget-mib") opts.vram_budget_mib = static_cast<uint64_t>(std::strtoull(need("--vram-budget-mib"), nullptr, 10));
        else if (a == "--ram-budget-mib") opts.ram_budget_mib = static_cast<uint64_t>(std::strtoull(need("--ram-budget-mib"), nullptr, 10));
        else if (a == "--ctx") opts.max_seq_len = std::atoi(need("--ctx"));
        else if (a == "--lm-head-chunk") opts.lm_head_chunk = std::atoi(need("--lm-head-chunk"));
        else if (a == "--dense-ffn-chunk") opts.dense_ffn_chunk = std::atoi(need("--dense-ffn-chunk"));
        else if (a == "--device") opts.device_id = std::atoi(need("--device"));
        else if (a == "--devices") opts.devices = parse_tokens(need("--devices"));
        else if (a == "--io-threads") opts.io_threads = std::atoi(need("--io-threads"));
        else if (a == "--layers-per-device") opts.layers_per_device = std::atoi(need("--layers-per-device"));
        else if (a == "--cpu-experts") opts.cpu_experts = 1;
        else if (a == "--no-split-experts") opts.split_experts = 0;
        else if (a == "--trunk-dtype") {
            const std::string v = need("--trunk-dtype");
            if (v == "bf16") opts.trunk_dtype = 0;
            else if (v == "int8") opts.trunk_dtype = 1;
            else if (v == "mxfp4" || v == "int4") opts.trunk_dtype = 2;
            else { std::fprintf(stderr, "--trunk-dtype must be bf16, int8 or mxfp4\n"); return 2; }
        }
        else if (a == "--cpu-threads") opts.cpu_threads = std::atoi(need("--cpu-threads"));
        else if (a == "--upload-per-layer") opts.upload_per_layer = std::atoi(need("--upload-per-layer"));
        else if (a == "--no-direct-io") opts.direct_io = false;
        else if (a == "--no-host-trunk-cache") opts.host_trunk_cache = false;
        else if (a == "--trunk") {
            const std::string v = need("--trunk");
            if (v == "auto") opts.trunk_mode = 0;
            else if (v == "stream") opts.trunk_mode = 1;
            else if (v == "resident") opts.trunk_mode = 2;
            else { std::fprintf(stderr, "Unknown --trunk: %s\n", v.c_str()); return 2; }
        }
        else if (a == "--cpu") opts.use_cpu = true;
        else if (a == "--kv-dtype") {
            const std::string v = need("--kv-dtype");
            if (v == "fp8") opts.kv_dtype = KvDtype::FP8_E4M3;
            else if (v == "fp16") opts.kv_dtype = KvDtype::FP16;
            else { std::fprintf(stderr, "Unknown --kv-dtype: %s\n", v.c_str()); return 2; }
        } else {
            std::fprintf(stderr, "Unknown argument: %s\n", a.c_str());
            print_usage(argv[0]);
            return 2;
        }
    }

    if (do_self_test) {
        return run_self_test();
    }

    ErgoConfig cfg{};
    if (!model_dir.empty()) {
        std::string err;
        if (!load_ergo_config(model_dir + "/config.json", cfg, err)) {
            std::fprintf(stderr, "Error: %s\n", err.c_str());
            return 1;
        }
    }

    if (do_plan) {
        const ErgoVramPlan p = plan_ergo_vram(cfg, opts);
        std::printf("%s", format_vram_plan(cfg, opts, p).c_str());
        return p.fits ? 0 : 1;
    }

    if (do_bench) {
#ifdef STRATA_ERGO_ENABLE_CUDA
        ErgoCudaTelemetry tel{};
        std::string report, err;
        const bool ok = ErgoCudaEngine::run_full_scale_vram_benchmark(cfg, opts, tel, report, err);
        if (!ok) {
            std::fprintf(stderr, "Benchmark failed: %s\n", err.c_str());
            return 1;
        }
        std::printf("%s", report.c_str());
        return 0;
#else
        std::fprintf(stderr, "Built without CUDA support; rebuild with -DSTRATA_ENABLE_CUDA=ON\n");
        return 1;
#endif
    }

    if (model_dir.empty()) {
        print_usage(argv[0]);
        return 1;
    }

    const ErgoVramPlan p = plan_ergo_vram(cfg, opts);
    if (opts.use_cpu) std::printf("%s", format_vram_plan(cfg, opts, p).c_str());

    ErgoWeightStore store;
    std::string err;
    store.set_direct_io(opts.direct_io && !opts.use_cpu);
    if (!store.open(model_dir, p.ram_expert_cache_slots, err)) {
        std::fprintf(stderr, "Failed to open model: %s\n", err.c_str());
        return 1;
    }

    std::vector<int> prompt = parse_tokens(tokens_str);
    if (prompt.empty()) prompt.push_back(cfg.bos_token_id);

    std::vector<float> logits;
    int pos = 0;

    std::vector<double> step_ms;
    auto timed_forward = [&](auto& engine, int tok) -> bool {
        const auto ta = std::chrono::steady_clock::now();
        const bool ok = engine.forward_token(tok, pos++, logits, err);
        step_ms.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ta).count());
        return ok;
    };
    auto run_greedy = [&](auto& engine) -> bool {
        for (size_t i = 0; i < prompt.size(); ++i) {
            if (!timed_forward(engine, prompt[i])) return false;
        }
        for (int g = 0; g < max_tokens; ++g) {
            int best = static_cast<int>(std::max_element(logits.begin(), logits.end()) - logits.begin());
            std::printf("gen[%d]: token_id=%d logit=%.6f\n", g, best, logits[best]);
            if (g + 1 < max_tokens) {
                if (!timed_forward(engine, best)) return false;
            }
        }
        return true;
    };
    auto print_steps = [&]() {
        if (step_ms.empty()) return;
        double sum = 0.0;
        std::printf("step ms:");
        for (size_t i = 0; i < step_ms.size(); ++i) {
            sum += step_ms[i];
            if (i < 12 || i + 4 >= step_ms.size()) std::printf(" %.1f", step_ms[i]);
            else if (i == 12) std::printf(" ...");
        }
        std::vector<double> sorted = step_ms;
        std::sort(sorted.begin(), sorted.end());
        const size_t tail_n = std::min<size_t>(8, step_ms.size());
        double tail = 0.0;
        for (size_t i = step_ms.size() - tail_n; i < step_ms.size(); ++i) tail += step_ms[i];
        tail /= static_cast<double>(tail_n);
        std::printf("\nsteps=%zu total=%.1f ms mean=%.1f ms median=%.1f ms (%.2f tokens/s mean); last %zu steps: %.1f ms (%.2f tokens/s)\n",
                    step_ms.size(), sum, sum / static_cast<double>(step_ms.size()), sorted[sorted.size() / 2],
                    1000.0 * static_cast<double>(step_ms.size()) / sum, tail_n, tail, 1000.0 / tail);
    };

#ifdef STRATA_ERGO_ENABLE_CUDA
    if (!opts.use_cpu) {
        ErgoCudaEngine cuda_eng;
        if (!cuda_eng.init(&store, opts, err)) {
            std::fprintf(stderr, "CUDA init failed: %s\n", err.c_str());
            return 1;
        }
        {
            const auto t = cuda_eng.telemetry();
            std::printf("Ergo CUDA layout (%d GPU%s, %d of %d layer trunks resident, LM head %s, direct I/O %s):\n%s"
                        "  Host RAM expert tier: %d slots (%s), init %.1f s\n",
                        t.n_devices, t.n_devices == 1 ? "" : "s", t.resident_layers, cfg.num_hidden_layers,
                        t.lm_head_resident ? "resident" : "streamed", store.direct_io_active() ? "on" : "off",
                        t.layout.c_str(), t.ram_expert_slots, t.ram_pinned ? "pinned" : "pageable", t.init_ms / 1000.0);
            std::fflush(stdout);
        }
        if (!run_greedy(cuda_eng)) {
            std::fprintf(stderr, "CUDA forward failed: %s\n", err.c_str());
            return 1;
        }
        print_steps();
        const auto tel = cuda_eng.telemetry();
        std::printf("Expert tiers: vram_hits=%llu ram_hits=%llu disk_reads=%llu uploaded=%.1f GiB last_step_io_wait=%.1f ms last_step_cpu_experts=%.1f ms part_reads direct=%llu buffered=%llu\n",
                    static_cast<unsigned long long>(tel.vram_cache_hits),
                    static_cast<unsigned long long>(tel.ram_cache_hits),
                    static_cast<unsigned long long>(tel.ram_cache_misses),
                    static_cast<double>(tel.expert_h2d_bytes) / (1024.0 * 1024.0 * 1024.0), tel.last_io_wait_ms, tel.last_cpu_wait_ms,
                    static_cast<unsigned long long>(store.expert_direct_reads()),
                    static_cast<unsigned long long>(store.expert_buffered_reads()));
        std::printf("CUDA telemetry: device=%s allocated=%.1f MiB measured=%.1f MiB cache_hits=%llu cache_misses=%llu step=%.2f ms\n",
                    tel.device_name.c_str(),
                    static_cast<double>(tel.vram_allocated_bytes) / (1024.0 * 1024.0),
                    static_cast<double>(tel.vram_measured_used) / (1024.0 * 1024.0),
                    static_cast<unsigned long long>(tel.vram_cache_hits),
                    static_cast<unsigned long long>(tel.vram_cache_misses),
                    tel.last_step_ms);
    } else
#endif
    {
        ErgoCpuEngine cpu_eng;
        if (!cpu_eng.init(&store, opts, err)) {
            std::fprintf(stderr, "CPU init failed: %s\n", err.c_str());
            return 1;
        }
        if (!run_greedy(cpu_eng)) {
            std::fprintf(stderr, "CPU forward failed: %s\n", err.c_str());
            return 1;
        }
    }

    if (!dump_logits_path.empty()) {
        std::ofstream out(dump_logits_path, std::ios::binary);
        if (!out) {
            std::fprintf(stderr, "Cannot write logits dump: %s\n", dump_logits_path.c_str());
            return 1;
        }
        out.write(reinterpret_cast<const char*>(logits.data()), static_cast<std::streamsize>(logits.size() * sizeof(float)));
        std::printf("Wrote %zu FP32 logits to %s\n", logits.size(), dump_logits_path.c_str());
    }
    return 0;
}
