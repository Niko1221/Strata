// mc5_main.cpp — Standalone CLI & OpenAI HTTP+SSE server for MiniCPM5-15B-A2.5B (strata-minicpm5).
#include "mc5_hip.hpp"
#include "mc5_server.hpp"

#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <sstream>
#include <string>
#include <vector>

namespace {
std::atomic<bool> g_stop{false};
void on_signal(int) { g_stop.store(true); }

std::vector<int32_t> parse_tokens_csv(const std::string& s) {
    std::vector<int32_t> out;
    std::istringstream iss(s);
    std::string tok;
    while (std::getline(iss, tok, ',')) {
        if (!tok.empty()) out.push_back((int32_t)std::strtol(tok.c_str(), nullptr, 10));
    }
    return out;
}

void print_usage() {
    std::printf(
        "strata-minicpm5 --model PATH [options]\n"
        "  --model PATH              Path to MiniCPM5 GGUF (F32/F16/BF16/Q8_0/Q4_K/Q6_K)\n"
        "  --tokens \"1,2,3\"          Run raw token IDs\n"
        "  --prompt-tokens N         Generate N synthetic prompt tokens for prefill bench\n"
        "  --chat TEXT               Run text prompt (ChatML wrapped)\n"
        "  --gen N                   Max tokens to generate (default: 64)\n"
        "  --bench                   Print prefill/decode tok/s benchmark\n"
        "  --draft PATH              Path to DSpark block drafter GGUF (alias --draft-model)\n"
        "  --draft-window N          DSpark draft window 1..7 (default: 7)\n"
        "  --draft-conf F            DSpark confidence threshold 0..1 (default: 0, off)\n"
        "  --lora PATH[:SCALE]       Attach PEFT safetensors/dir or GGUF LoRA (repeatable)\n"
        "  --show-plan               Print JSON runtime VRAM/offload plan and exit\n"
        "  --no-mmap                 Read GGUF into heap instead of POSIX mmap\n"
        "  --port PORT               Start built-in OpenAI+Strata HTTP+SSE server\n"
        "  --host HOST               Bind address (default: 127.0.0.1)\n"
        "  --served-model-name NAME  Model name reported by /v1/models\n"
        "  --api-key KEY             Require Bearer token on /v1/* endpoints\n"
        "  --no-discovery            Disable UDP LAN discovery beacon\n"
        "  --discovery-port PORT     UDP discovery probe port (default: 45678)\n"
        "  --ctx N                   Max context length (default: 2048)\n"
        "  --temp F                  Sampling temperature (0 = greedy)\n"
        "  --top-p F                 Top-p nucleus sampling\n"
        "  --top-k N                 Top-k cutoff\n"
        "  --repeat-penalty F        Repetition penalty\n"
        "  --seed N                  RNG seed (-1 = random)\n"
        "  --vram-mib N              Hard VRAM budget cap (desktop safety)\n"
        "  --vram-reserve-mib N      VRAM reserve for desktop compositor\n"
        "  --gpu-usage-limit 1..100  GPU duty-cycle limiter percent\n"
        "  --device N                HIP device index (default: 0)\n"
        "  --cpu-only                Force CPU reference backend\n");
}
}  // namespace

int main(int argc, char** argv) {
    using namespace strata::mc5;

    std::string model_path;
    std::string tokens_csv;
    std::string chat_prompt;
    int prompt_tokens_n = 0;
    int gen_n = 64;
    bool gen_set = false;
    bool bench = false;
    bool show_plan = false;
    bool use_mmap = true;
    int port = 0;
    std::string host = "127.0.0.1";
    std::string served_name = "minicpm5-15b-a2.5b";
    std::string api_key;
    if (const char* env_key = std::getenv("STRATA_API_KEY")) api_key = env_key;
    bool enable_discovery = true;
    int discovery_port = 45678;
    RunnerOptions opts;
    SamplingParams sp;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> const char* { return (i + 1 < argc) ? argv[++i] : ""; };
        if (a == "--help" || a == "-h") { print_usage(); return 0; }
        else if (a == "--model") model_path = next();
        else if (a == "--tokens") tokens_csv = next();
        else if (a == "--prompt-tokens") prompt_tokens_n = std::atoi(next());
        else if (a == "--chat") chat_prompt = next();
        else if (a == "--gen") { gen_n = std::atoi(next()); gen_set = true; }
        else if (a == "--bench") bench = true;
        else if (a == "--draft" || a == "--draft-model") opts.draft_path = next();
        else if (a == "--draft-window") opts.draft_window = std::atoi(next());
        else if (a == "--draft-conf") opts.draft_conf = (float)std::atof(next());
        else if (a == "--lora") opts.lora_paths.emplace_back(next());
        else if (a == "--show-plan") show_plan = true;
        else if (a == "--no-mmap") use_mmap = false;
        else if (a == "--port") port = std::atoi(next());
        else if (a == "--host") host = next();
        else if (a == "--served-model-name") served_name = next();
        else if (a == "--api-key") api_key = next();
        else if (a == "--no-discovery") enable_discovery = false;
        else if (a == "--discovery-port") discovery_port = std::atoi(next());
        else if (a == "--ctx") opts.max_ctx = std::atoi(next());
        else if (a == "--temp") sp.temperature = (float)std::atof(next());
        else if (a == "--top-p") sp.top_p = (float)std::atof(next());
        else if (a == "--top-k") sp.top_k = std::atoi(next());
        else if (a == "--repeat-penalty") sp.repeat_penalty = (float)std::atof(next());
        else if (a == "--seed") sp.seed = std::atoi(next());
        else if (a == "--vram-mib") opts.vram_cap_mib = (uint64_t)std::strtoull(next(), nullptr, 10);
        else if (a == "--vram-reserve-mib") opts.vram_reserve_mib = (uint64_t)std::strtoull(next(), nullptr, 10);
        else if (a == "--gpu-usage-limit") opts.gpu_usage_limit = std::atoi(next());
        else if (a == "--device") opts.device_id = std::atoi(next());
        else if (a == "--cpu-only") opts.cpu_only = true;
        else {
            std::fprintf(stderr, "strata-minicpm5: unknown option %s\n", a.c_str());
            return 2;
        }
    }

    if (model_path.empty()) {
        print_usage();
        return 2;
    }

    Mc5Model model;
    std::string err;
    if (!model.load(model_path, err, use_mmap)) {
        std::fprintf(stderr, "strata-minicpm5: load failed: %s\n", err.c_str());
        return 1;
    }

    if (show_plan) {
        const uint64_t footprint_mib = (model.total_tensor_bytes + (1024 * 1024 - 1)) / (1024 * 1024);
        const uint64_t assumed_vram_mib = opts.vram_cap_mib > 0 ? opts.vram_cap_mib : 16304;
        uint64_t ram_mib = 65536;
#if defined(__linux__)
        std::FILE* mf = std::fopen("/proc/meminfo", "r");
        if (mf) {
            char key[64];
            unsigned long long kb = 0;
            while (std::fscanf(mf, "%63s %llu %*[^\n]", key, &kb) == 2) {
                if (std::string(key) == "MemTotal:") { ram_mib = kb / 1024; break; }
            }
            std::fclose(mf);
        }
#endif
        const auto plan = strata::core::plan_minicpm5_runtime(
            assumed_vram_mib, ram_mib, footprint_mib,
            opts.vram_cap_mib, opts.vram_reserve_mib, opts.gpu_usage_limit);
        std::printf(
            "{\n"
            "  \"model\": \"%s\",\n"
            "  \"architecture\": \"minicpm5_moe\",\n"
            "  \"layers\": %d,\n"
            "  \"dense_layers\": %d,\n"
            "  \"experts\": %d,\n"
            "  \"top_k\": %d,\n"
            "  \"vocab\": %d,\n"
            "  \"tokenizer_model\": \"%s\",\n"
            "  \"merges\": %zu,\n"
            "  \"mmapped\": %s,\n"
            "  \"load_ms\": %.2f,\n"
            "  \"footprint_mib\": %llu,\n"
            "  \"vram_budget_mib\": %llu,\n"
            "  \"vram_reserve_mib\": %llu,\n"
            "  \"cpu_expert_offload\": %s,\n"
            "  \"gpu_usage_limit\": %d,\n"
            "  \"note\": \"%s\"\n"
            "}\n",
            json_mini::escape(model_path).c_str(),
            model.cfg.n_layers, model.cfg.n_dense_layers, model.cfg.n_expert, model.cfg.top_k,
            model.cfg.n_vocab, json_mini::escape(model.cfg.tokenizer_model).c_str(),
            model.merge_ranks.size(),
            model.is_mmapped ? "true" : "false", model.load_ms,
            (unsigned long long)footprint_mib,
            (unsigned long long)plan.engine_vram_budget_mib,
            (unsigned long long)plan.reserve_vram_mib,
            plan.cpu_expert_offload ? "true" : "false",
            plan.gpu_usage_limit_percent,
            json_mini::escape(plan.note).c_str());
        return 0;
    }

    Mc5Runner runner;
    if (!runner.init(model, opts, err)) {
        std::fprintf(stderr, "strata-minicpm5: init failed: %s\n", err.c_str());
        return 1;
    }

    const auto& st = runner.stats();
    std::fprintf(stderr,
                 "strata-minicpm5: backend=%s (%s) mmap=%s load=%.1fms experts=%d/%d GPU (%d CPU offload) vram=%llu/%llu MiB reserve=%llu MiB limit=%d%%",
                 st.using_hip ? st.hip_arch.c_str() : "cpu",
                 st.device_name.c_str(),
                 st.mmapped ? "on" : "off",
                 st.load_ms,
                 st.experts_on_gpu, st.experts_total, st.experts_on_cpu,
                 (unsigned long long)st.vram_used_mib,
                 (unsigned long long)st.vram_budget_mib,
                 (unsigned long long)st.vram_reserve_mib,
                 st.gpu_usage_limit);
    if (st.has_drafter) {
        std::fprintf(stderr, " dspark=on(win=%d,conf=%.2f)", st.draft_window, st.draft_conf);
    }
    if (st.lora_count > 0) {
        std::fprintf(stderr, " lora=%d(%d bound)", st.lora_count, st.lora_tensors_bound);
    }
    std::fprintf(stderr, " — %s\n", st.plan_note.c_str());

    if (port > 0) {
        std::signal(SIGINT, on_signal);
        std::signal(SIGTERM, on_signal);
        ServerConfig scfg;
        scfg.host = host;
        scfg.port = port;
        scfg.served_model_name = served_name;
        scfg.default_max_tokens = gen_set ? gen_n : 4096;
        scfg.api_key = api_key;
        scfg.enable_discovery = enable_discovery;
        scfg.discovery_port = discovery_port;
        scfg.draft_window = opts.draft_window;
        scfg.draft_conf = opts.draft_conf;
        Mc5Server server(model, runner, scfg);
        if (!server.serve(g_stop, err)) {
            std::fprintf(stderr, "strata-minicpm5: server error: %s\n", err.c_str());
            return 1;
        }
        return 0;
    }

    std::vector<int32_t> prompt_ids;
    if (!tokens_csv.empty()) prompt_ids = parse_tokens_csv(tokens_csv);
    else if (prompt_tokens_n > 0) {
        prompt_ids.reserve((size_t)prompt_tokens_n);
        if (model.cfg.bos_token_id >= 0 && model.cfg.bos_token_id < model.cfg.n_vocab) {
            prompt_ids.push_back(model.cfg.bos_token_id);
        }
        const int V = std::max(10, model.cfg.n_vocab);
        while ((int)prompt_ids.size() < prompt_tokens_n) {
            const int32_t tid = 16 + (int32_t)((prompt_ids.size() * 131 + 7) % (V - 16));
            prompt_ids.push_back(tid);
        }
    } else if (!chat_prompt.empty()) {
        prompt_ids = model.encode_text(format_chatml({{"user", chat_prompt}}, true));
    } else {
        prompt_ids = {model.cfg.bos_token_id};
    }
    if (prompt_ids.empty()) prompt_ids.push_back(0);
    if ((int)prompt_ids.size() >= opts.max_ctx) {
        std::fprintf(stderr, "strata-minicpm5: prompt length (%zu) >= max_ctx (%d); clamping or pass --ctx\n",
                     prompt_ids.size(), opts.max_ctx);
        prompt_ids.resize((size_t)std::max(1, opts.max_ctx - 1));
    }

    std::vector<float> logits;
    const auto t0 = std::chrono::steady_clock::now();
    if (!runner.forward_batch(prompt_ids.data(), (int)prompt_ids.size(), 0, logits, false, err)) {
        std::fprintf(stderr, "strata-minicpm5: prefill failed: %s\n", err.c_str());
        return 1;
    }
    const auto t1 = std::chrono::steady_clock::now();

    std::mt19937 rng(sp.seed >= 0 ? (uint32_t)sp.seed : (uint32_t)std::random_device{}());
    std::vector<int32_t> history = prompt_ids;
    int pos = (int)prompt_ids.size();
    int generated = 0;
    int spec_rounds = 0;
    int spec_drafted = 0;
    int spec_accepted = 0;

    const auto tg0 = std::chrono::steady_clock::now();
    if (runner.dspark_available() && opts.draft_window > 0 && gen_n > 0 && pos < opts.max_ctx) {
        const int V = model.cfg.n_vocab;
        int32_t next_id = sample_token(logits, history, sp, rng);
        if (!bench) {
            std::printf("%s", model.decode_token(next_id).c_str());
            std::fflush(stdout);
        }
        history.push_back(next_id);
        ++generated;

        std::vector<int32_t> draft_toks;
        std::vector<int32_t> verify_toks;
        std::vector<float> logits_all;
        std::vector<float> logits_slice(V);

        while (generated < gen_n && pos < opts.max_ctx) {
            const int avail = opts.max_ctx - pos - 1;
            const int want_w = std::min(opts.draft_window, std::min(runner.dspark_block_size(), avail));
            draft_toks.clear();
            if (want_w > 0) {
                if (!runner.dspark_draft(next_id, pos, want_w, opts.draft_conf, draft_toks, err)) {
                    std::fprintf(stderr, "\nstrata-minicpm5: dspark_draft failed: %s\n", err.c_str());
                    return 1;
                }
            }
            if (draft_toks.empty()) {
                if (!runner.forward_token(next_id, pos, logits, err)) {
                    std::fprintf(stderr, "\nstrata-minicpm5: forward failed: %s\n", err.c_str());
                    return 1;
                }
                if (!runner.dspark_update_from_last_forward(1, pos, err)) {
                    std::fprintf(stderr, "\nstrata-minicpm5: dspark_update failed: %s\n", err.c_str());
                    return 1;
                }
                ++pos;
                next_id = sample_token(logits, history, sp, rng);
                if (!bench) {
                    std::printf("%s", model.decode_token(next_id).c_str());
                    std::fflush(stdout);
                }
                history.push_back(next_id);
                ++generated;
                if (model.is_stop_token(next_id)) break;
                continue;
            }

            const int k = (int)draft_toks.size();
            verify_toks.resize((size_t)(1 + k));
            verify_toks[0] = next_id;
            for (int i = 0; i < k; ++i) verify_toks[1 + i] = draft_toks[i];

            const bool fast_greedy = (sp.temperature <= 0.0f && sp.repeat_penalty == 1.0f);
            std::vector<int32_t> greedy_ids;
            if (fast_greedy) {
                if (!runner.forward_batch_greedy_ids(verify_toks.data(), 1 + k, pos, greedy_ids, err)) {
                    std::fprintf(stderr, "\nstrata-minicpm5: verify forward_batch_greedy_ids failed: %s\n", err.c_str());
                    return 1;
                }
            } else {
                if (!runner.forward_batch(verify_toks.data(), 1 + k, pos, logits_all, true, err)) {
                    std::fprintf(stderr, "\nstrata-minicpm5: verify forward_batch failed: %s\n", err.c_str());
                    return 1;
                }
            }

            int n_accept = 0;
            int32_t bonus_tok = 0;
            bool stop_now = false;
            for (int i = 0; i <= k; ++i) {
                int32_t sampled = 0;
                if (fast_greedy) {
                    sampled = greedy_ids[static_cast<size_t>(i)];
                } else {
                    std::memcpy(logits_slice.data(), logits_all.data() + (size_t)i * V, (size_t)V * sizeof(float));
                    sampled = sample_token(logits_slice, history, sp, rng);
                }
                if (!bench) {
                    std::printf("%s", model.decode_token(sampled).c_str());
                    std::fflush(stdout);
                }
                history.push_back(sampled);
                ++generated;
                if (model.is_stop_token(sampled) || generated >= gen_n) {
                    stop_now = true;
                    bonus_tok = sampled;
                    break;
                }
                if (i < k && sampled == draft_toks[i]) {
                    ++n_accept;
                } else {
                    bonus_tok = sampled;
                    break;
                }
            }

            const int committed = 1 + n_accept;
            ++spec_rounds;
            spec_drafted += k;
            spec_accepted += n_accept;
            if (!stop_now && generated < gen_n && pos + committed < opts.max_ctx) {
                if (!runner.dspark_update_from_last_forward(committed, pos, err)) {
                    std::fprintf(stderr, "\nstrata-minicpm5: dspark_update failed: %s\n", err.c_str());
                    return 1;
                }
            }
            pos += committed;
            next_id = bonus_tok;
            if (stop_now) break;
        }
    } else {
        for (int step = 0; step < gen_n && pos < opts.max_ctx; ++step) {
            const int32_t next_id = sample_token(logits, history, sp, rng);
            if (!bench) {
                std::printf("%s", model.decode_token(next_id).c_str());
                std::fflush(stdout);
            }
            history.push_back(next_id);
            ++generated;
            if (model.is_stop_token(next_id) && step > 0) break;
            if (step + 1 < gen_n && pos + 1 < opts.max_ctx) {
                if (!runner.forward_token(next_id, pos, logits, err)) {
                    std::fprintf(stderr, "\nstrata-minicpm5: forward failed: %s\n", err.c_str());
                    return 1;
                }
                ++pos;
            }
        }
    }
    const auto tg1 = std::chrono::steady_clock::now();
    if (!bench) std::printf("\n");

    const double pp_ms = std::max(0.001, std::chrono::duration<double, std::milli>(t1 - t0).count());
    const double tg_ms = std::max(0.001, std::chrono::duration<double, std::milli>(tg1 - tg0).count());
    std::fprintf(stderr, "pp: %zu tok (%.1f tok/s) | tg: %d tok (%.1f tok/s)",
                 prompt_ids.size(), (double)prompt_ids.size() * 1000.0 / pp_ms,
                 generated, generated > 0 ? (double)generated * 1000.0 / tg_ms : 0.0);
    if (spec_rounds > 0) {
        const double avg_acc = (double)spec_accepted / (double)spec_rounds;
        const double avg_step = (double)(spec_accepted + spec_rounds) / (double)spec_rounds;
        std::fprintf(stderr, " | dspark: rounds=%d accepted=%d/%d (%.2f draft/step, %.2f tok/step)",
                     spec_rounds, spec_accepted, spec_drafted, avg_acc, avg_step);
    }
    std::fprintf(stderr, "\n");
    return 0;
}
