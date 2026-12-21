// engine/src/nemochonk/nc_main.cpp - `strata-nemochonk` native Strata CLI, benchmark runner, and --serve protocol.
#include "nc_config.hpp"
#include "nc_engine.hpp"
#include "nc_strata.hpp"
#if !defined(STRATA_USE_HIP) && __has_include(<cuda_profiler_api.h>)
#include <cuda_profiler_api.h>   // NC_PROF_LAST_TG (CUDA only)
#define NC_HAVE_CUDA_PROFILER_API 1
#endif
#include "nc_tekken.hpp"
#include "nc_image_ids.hpp"
#include "nc_http_server.hpp"
#include "nc_sampling.hpp"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <climits>
#include <cmath>
#include <condition_variable>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fstream>
#include <iostream>
#include <mutex>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>


#ifndef NEMOCHONK_VERSION
#define NEMOCHONK_VERSION "0.1.83"
#endif

using namespace strata::nemochonk;

namespace {

bool parse_i32_safe(const std::string& s, int& out) {
    if (s.empty()) return false;
    errno = 0;
    char* end = nullptr;
    long long v = std::strtoll(s.c_str(), &end, 10);
    if (end == s.c_str() || *end != '\0' || errno == ERANGE || v < INT_MIN || v > INT_MAX) return false;
    out = (int)v;
    return true;
}

bool parse_u64_safe(const std::string& s, uint64_t& out) {
    if (s.empty() || s[0] == '-') return false;
    errno = 0;
    char* end = nullptr;
    unsigned long long v = std::strtoull(s.c_str(), &end, 10);
    if (end == s.c_str() || *end != '\0' || errno == ERANGE) return false;
    out = (uint64_t)v;
    return true;
}

bool parse_f32_safe(const std::string& s, float& out) {
    if (s.empty()) return false;
    errno = 0;
    char* end = nullptr;
    float v = std::strtof(s.c_str(), &end);
    if (end == s.c_str() || *end != '\0' || errno == ERANGE || !std::isfinite(v)) return false;
    out = v;
    return true;
}

std::vector<int> parse_csv_ints(const std::string& s) {
    std::vector<int> out;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) {
        int v = 0;
        if (!item.empty() && parse_i32_safe(item, v)) out.push_back(v);
    }
    return out;
}

bool parse_csv_ints_strict(const std::string& s, std::vector<int>& out) {
    out.clear();
    if (s.empty()) return false;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (item.empty()) continue;
        int v = 0;
        if (!parse_i32_safe(item, v)) return false;
        out.push_back(v);
    }
    return !out.empty();
}

// Shared with MTP speculative sampling (nc_sampling.hpp), so both draw from exactly the same distribution.
int sample_logits(const std::vector<float>& logits, float temp, float top_p, float min_p, int top_k, std::mt19937_64& rng) {
    return nc_sample_logits(logits.data(), (int)logits.size(), NcSamplingParams{temp, top_p, min_p, top_k}, rng);
}

void print_usage() {
    std::fprintf(stderr,
        "strata-nemochonk %s - Native Strata engine for Mistral 5 NemoChonk (Nano-95B & Flash-422B)\n\n"
        "Usage:\n"
        "  strata-nemochonk --info --model DIR\n"
        "  strata-nemochonk --model DIR (--chat TEXT | --prompt TEXT | --ids 1,2,3) [--gen N] [options]\n"
        "  strata-nemochonk --model DIR --bench [--pp 512,2048,4096] [--tg 128] [--repeats 1] [options]\n"
        "  strata-nemochonk --model DIR --serve [options]\n"
        "  strata-nemochonk --model DIR --port 8080 [--host 127.0.0.1] [options]\n\n"
        "Options:\n"
        "  --model PATH           HF safetensors directory, GGUF file/dir, or .strata file (auto-detected, native Strata)\n"
        "  --tokenizer PATH       Optional explicit tekken.json / tokenizer directory (auto-discovered near --model)\n"
        "  --chat TEXT            User message formatted with Mistral v15 chat + reasoning template\n"
        "  --system TEXT          Optional system prompt for --chat\n"
        "  --reasoning EFFORT     low | high | max | none (default: low)\n"
        "  --prompt TEXT          Raw text prompt (BOS + BPE, no chat tags)\n"
        "  --ids CSV              Comma-separated token IDs\n"
        "  --gen N                Max tokens to generate (default: 128)\n"
        "  --gpus N               Number of GPUs (1 or 2, default: 1)\n"
        "  --gpu-ids CSV          Explicit CUDA device IDs (e.g. 0 or 0,1)\n"
        "  --peer-device ID       Asymmetric Peer Experts GPU (requires --gpus 1)\n"
        "  --peer-direct 0|1      Direct hardware PCIe flag signaling for --peer-device (or STRATA_PEER_DIRECT_SIGNAL=1)\n"
        "  --peer-auto 0|1        Peer-Direct: measure both host links at start and make the card on the faster link the\n"
        "                         primary when both cards are alike (default 0: the order given is used)\n"
        "  --split B              Block split index for 2-GPU pipeline (default: auto=21)\n"
        "  --ctx N                Max KV context length (default: 8192)\n"
        "  --chunk N              Prefill chunk size (default: 0 = auto 256..4096)\n"
        "  --pcie-frac F|auto     Share of cold host-RAM experts streamed over PCIe to the GPU (0..1, default 1 = all; auto = by chunk size); opens cold staging by itself on a slow link\n"
        "  --vram-experts-gb F    Cap VRAM expert cache per GPU in GiB (-1 = auto fill)\n"
        "  --vram-reserve-gb F    VRAM headroom per GPU in GiB (default: 0.375)\n"
        "  --conversation-cache-mib N  Park conversations' K/V rows in host RAM up to N MiB, so a conversation whose\n"
        "                         cache another one overwrote resumes without reading its prompt again (default: 0 = off)\n"
        "  --conversation-cache-min-tokens N  Do not park conversations shorter than N tokens (default: 0)\n"
        "  --image-cache-mib N    Keep encoded images in RAM by content up to N MiB, so pictures a conversation sends\n"
        "                         again are not encoded again (default: 2048, 0 = off)\n"
        "  --image-cache-dir PATH Also keep encoded images on disk in PATH, so they outlive a restart (default: off;\n"
        "                         strata serve passes <state>/images/<projector> with --image-cache-disk-mib)\n"
        "  --image-cache-disk-mib N  Disk cache size cap, least recently used out first (default: 4096, 0 = off)\n"
        "  --image-cache-disk-days D Remove disk entries unused for D days at start (default: 30, 0 = no age limit)\n"
        "  --mmproj-ram 0|1       Keep the projector's weights in RAM as BF16 after the first image (default: 1;\n"
        "                         0 reads and converts them again for every image, as before)\n"
        "  --elastic 0|1          Enable CUDA VMM elastic KV <-> experts VRAM borrowing (default: 0)\n"
        "  --kv-init N            Initial mapped KV tokens when --elastic 1 (default: 4096)\n"
        "  --kv bf16|q8_0|q5_0|q4_0  DSA K/V cache quantization format (default: bf16)\n"
        "  --promote N            Dynamic LRU expert promotion threshold in decode (default: 3, 0 = off)\n"
        "  --expert-profile P     Hot-expert preload profile: auto | off | PATH (default: auto)\n"
        "  --overlap 0|1          Shortcut MoE CPU/GPU overlap (default: 1)\n"
        "  --cpu-threads N        AVX2 CPU cold-expert threads (default: auto)\n"
        "  --temp F               Sampling temperature (default: 0.0 greedy; recommended: 1.0)\n"
        "  --top-p F              Top-p nucleus sampling (default: 1.0)\n"
        "  --min-p F              Min-p threshold (default: 0.005)\n"
        "  --top-k N              Top-k cutoff (default: 0 = off)\n"
        "  --seed N               RNG seed (default: 42)\n"
        "  --mtp 0|1              Enable MTP speculative head (default: 0)\n"
        "  --mtp-dir PATH         External Safetensors dir or GGUF file supplying MTP head\n"
        "  --mtp-gguf PATH        Alias for --mtp-dir when supplying an MTP GGUF file\n"
        "  --mtp-depth K          MTP draft depth 1..5 (default: 3)\n"
        "  --mtp-adaptive 0|1     Dynamically adapt MTP depth to acceptance EMA (default: 1)\n"
        "  --cuda-graph 0|1       Decode / verify (T <= 6): replay each GDP block's segment as one CUDA graph instead of\n"
        "                         ~20 kernel launches (default 0, or STRATA_NC_CUDA_GRAPH=1); a segment that cannot be\n"
        "                         captured runs as before\n"
        "  --mtp-sample 0|1       Use MTP drafts for --temp > 0 too, via exact speculative sampling (default: 1)\n"
        "  --vision-cpu 0|1       Run the Pixtral vision projector on the CPU (host fp32, multithreaded, no CUDA/VRAM)\n"
        "  --mmproj PATH          Pixtral GGUF vision projector (mmproj-q8_0.gguf)\n"
        "  --image PATH           Image file to attach to --chat (requires --mmproj)\n"
        "  --lookup N             N-gram / suffix lookup min match (0 = off, 3 = recommended)\n"
        "  --lookup-max-t N       Max suffix lookup draft tokens 1..5 (default: 5)\n"
        "  --dump-taps DIR        Dump FP32 layer taps & top-32 logits for parity verification\n"
        "  --bench                Run official pp/tg benchmark sweep\n"
        "  --pp CSV               Prefill lengths for --bench (default: 512,2048)\n"
        "  --tg N                 Decode tokens for --bench (default: 128)\n"
        "  --repeats N            Benchmark repeats (default: 1)\n"
        "  --serve                Run Strata engine line protocol (stdin/stdout)\n"
        "  --port N               Run OpenAI-compatible HTTP+SSE server on port N (Strata Web UI & bench)\n"
        "  --host ADDR            Bind address for --port server (default: 127.0.0.1)\n"
        "  --served-model-name S  Model ID advertised by /v1/models (default: basename of --model)\n"
        "  --version              Print version\n",
        NEMOCHONK_VERSION);
}

int run_info(const std::string& model_dir) {
    NcConfig cfg;
    std::string err;
    size_t n_shards = 0, n_tensors = 0;
    const bool is_strata = NcStrataFile::is_strata_path(model_dir);
    const bool is_gguf   = !is_strata && NcGgufDir::is_gguf_path(model_dir);
    std::string fmt_desc;
    if (is_strata) {
        NcStrataFile sf;
        if (!sf.open(model_dir, err)) {
            std::fprintf(stderr, "ERROR: %s\n", err.c_str());
            return 1;
        }
        int s5_n = 0;
        if (!sf.verify_section5_cpu(err, &s5_n)) {
            std::fprintf(stderr, "ERROR: %s\n", err.c_str());
            return 1;
        }
        if (!parse_nc_config_from_strata(sf, cfg, err)) {
            std::fprintf(stderr, "ERROR: %s\n", err.c_str());
            return 1;
        }
        n_shards = 1;
        n_tensors = sf.experts().size();
        fmt_desc = "Native .strata (" + sf.format_version() + ", tier=" + sf.tier() +
                   ", section5=" + std::to_string(s5_n) + " codecs PASS)";
    } else if (is_gguf) {
        NcGgufDir gguf;
        if (!gguf.open(model_dir, err) || !parse_nc_config_from_gguf(gguf, cfg, err)) {
            std::fprintf(stderr, "ERROR: %s\n", err.c_str());
            return 1;
        }
        n_shards = gguf.shard_paths().size();
        n_tensors = gguf.tensors().size();
        fmt_desc = "Native GGUF (native Strata)";
    } else {
        if (!parse_nc_config(model_dir + "/params.json", cfg, err)) {
            std::fprintf(stderr, "ERROR: %s\n", err.c_str());
            return 1;
        }
        SafetensorsDir st;
        if (!st.open(model_dir, err)) {
            std::fprintf(stderr, "ERROR: %s\n", err.c_str());
            return 1;
        }
        n_shards = st.shard_paths.size();
        n_tensors = st.tensors.size();
        fmt_desc = "Safetensors";
    }
    std::printf("architecture:       MistralLarge5 / NemoChonk\n");
    std::printf("format:             %s (%zu shard(s), %zu %s)\n",
                fmt_desc.c_str(), n_shards, n_tensors, is_strata ? "routed experts" : "tensors");
    std::printf("sublayers:          %d -> %d fused blocks (%d GDP, %d DSA, %d MoE, %d Dense)\n",
                cfg.n_sublayers, cfg.num_blocks(), cfg.num_gdp_layers, cfg.num_dsa_layers,
                cfg.num_moe_layers, cfg.num_dense_layers);
    std::printf("hidden_dim:         %d (dense_ffn=%d, vocab=%d)\n", cfg.dim, cfg.hidden_dim, cfg.vocab_size);
    std::printf("wide_residual:      %d streams (max_forget=%.3f)\n", cfg.num_residuals, cfg.wide_max_forget);
    std::printf("gdp:                heads=%d, qk_dim=%d, v_dim=%d, conv_k=%d, householder=%d\n",
                cfg.gdp_n_v_heads, cfg.gdp_qk_head_dim, cfg.gdp_v_head_dim, cfg.gdp_conv_kernel, cfg.gdp_num_householder);
    std::printf("dsa_mqa:            q_heads=%d, kv_heads=%d, head_dim=%d, NoPE, topk=%d, idx_heads=%d, idx_dim=%d\n",
                cfg.n_heads, cfg.n_kv_heads, cfg.head_dim, cfg.dsa_topk, cfg.dsa_n_heads, cfg.dsa_head_dim);
    std::printf("latent_shortcut_moe: experts=%d, topk=%d, latent=%d, inter=%d, scale=%.2f, clamp=%.1f\n",
                cfg.num_experts, cfg.num_experts_per_tok, cfg.expert_latent_dim, cfg.expert_hidden_dim,
                cfg.routed_scale, cfg.clamp_scale);
    std::printf("mtp:                %s (depth=%d, layers=%d, is_moe=%d, shortcut=%d)\n",
                cfg.has_mtp ? "present" : "none", cfg.mtp_depth, cfg.mtp_n_layers, (int)cfg.mtp_is_moe, (int)cfg.mtp_shortcut_moe);
    return 0;
}

int run_serve(NcEngine& eng, const NcEngineOpts& opts) {
    const auto& cfg = eng.config();
    const auto& pl  = eng.placement();
    const int total_gpu_experts = pl.total_vram_experts + pl.total_peer_experts;
    double total_expert_vram_gib = pl.peer_expert_vram_gib;
    for (double g : pl.expert_vram_gib) total_expert_vram_gib += g;
    const int expert_cache_mib = (int)std::llround(total_expert_vram_gib * 1024.0);
#if defined(STRATA_USE_HIP)
    const char* backend_name = "hip";
#else
    const char* backend_name = "cuda";
#endif
    std::printf("INFO engine=strata-nemochonk-serve-0 arch=nemochonk backend=%s gpus=%d blocks=%d vocab=%d chunk=%d "
                "vram_experts=%d/%d expert_slots=%d experts=%d expert_cache_mib=%d mtp=%d images=%d conversation_cache_mib=%d\n",
                backend_name, pl.num_gpus, cfg.num_blocks(), cfg.vocab_size, eng.max_chunk(),
                total_gpu_experts, pl.total_moe_experts,
                total_gpu_experts, pl.total_moe_experts, expert_cache_mib,
                (int)pl.mtp_loaded, (int)eng.has_mmproj(), eng.conversation_cache_mib());
    std::printf("READY %d stop hold\n", eng.max_ctx());
    std::fflush(stdout);

    struct ServeCmd {
        uint64_t seq = 0;
        std::string line;
    };
    struct ServeStdinQueue {
        std::mutex mu;
        std::condition_variable cv;
        std::deque<ServeCmd> cmds;
        bool eof = false;
        std::atomic<uint64_t> gen_seq{0};
        std::atomic<uint64_t> stop_seq{0};
        std::atomic<bool> stop_requested{false};
        std::atomic<bool> quit_requested{false};
    } sq;

    std::thread stdin_thread([&sq]() {
        std::string ln;
        while (std::getline(std::cin, ln)) {
            while (!ln.empty() && (ln.back() == '\r' || ln.back() == '\n')) ln.pop_back();
            if (ln.empty()) continue;
            if (ln == "STOP") {
                const uint64_t cur = sq.gen_seq.load(std::memory_order_acquire);
                sq.stop_seq.store(cur, std::memory_order_release);
                sq.stop_requested.store(true, std::memory_order_release);
                continue;
            }
            if (ln == "QUIT" || ln == "EXIT") {
                const uint64_t cur = sq.gen_seq.load(std::memory_order_acquire);
                sq.stop_seq.store(cur, std::memory_order_release);
                sq.stop_requested.store(true, std::memory_order_release);
                sq.quit_requested.store(true, std::memory_order_release);
                {
                    std::lock_guard<std::mutex> lk(sq.mu);
                    sq.cmds.push_back({0, std::move(ln)});
                }
                sq.cv.notify_one();
                break;
            }
            uint64_t seq = 0;
            if (ln.rfind("GEN ", 0) == 0) {
                seq = sq.gen_seq.fetch_add(1, std::memory_order_acq_rel) + 1;
            }
            {
                std::lock_guard<std::mutex> lk(sq.mu);
                sq.cmds.push_back({seq, std::move(ln)});
            }
            sq.cv.notify_one();
        }
        {
            std::lock_guard<std::mutex> lk(sq.mu);
            sq.eof = true;
        }
        sq.cv.notify_all();
    });

    for (;;) {
        ServeCmd cmd;
        {
            std::unique_lock<std::mutex> lk(sq.mu);
            sq.cv.wait(lk, [&]() { return !sq.cmds.empty() || sq.eof; });
            if (sq.cmds.empty()) break;
            cmd = std::move(sq.cmds.front());
            sq.cmds.pop_front();
        }

        const std::string& line = cmd.line;
        if (line.empty()) continue;
        if (line == "QUIT" || line == "EXIT") break;

        if (line.rfind("GEN ", 0) == 0) {
            const uint64_t my_seq = cmd.seq;
            sq.stop_requested.store(sq.stop_seq.load(std::memory_order_acquire) >= my_seq,
                                    std::memory_order_release);
            auto is_stopped = [&]() -> bool {
                return sq.quit_requested.load(std::memory_order_acquire) ||
                       sq.stop_seq.load(std::memory_order_acquire) >= my_seq ||
                       sq.stop_requested.load(std::memory_order_acquire);
            };

            std::istringstream iss(line.substr(4));
            std::string max_new_str;
            int max_new = 128;
            if (!(iss >> max_new_str) || !parse_i32_safe(max_new_str, max_new)) {
                std::printf("ERR invalid_max_new\n");
                std::fflush(stdout);
                continue;
            }
            if (max_new < 0) max_new = 0;

            float temp = 0.0f, top_p = 1.0f, min_p = 0.005f;
            int top_k = 0;
            int hold_n = -1, hold_id = -1;
            uint64_t seed = 0;
            bool has_seed = false;
            bool prefill_only = false;
            std::vector<std::string> image_paths;
            std::string tok_csv;
            std::string tok;
            while (iss >> tok) {
                const size_t eq = tok.find('=');
                if (eq != std::string::npos) {
                    const std::string k = tok.substr(0, eq);
                    const std::string v = tok.substr(eq + 1);
                    if (k == "temperature" || k == "temp") {
                        float fv = temp;
                        if (parse_f32_safe(v, fv)) temp = fv;
                    } else if (k == "top_p") {
                        float fv = top_p;
                        if (parse_f32_safe(v, fv)) top_p = fv;
                    } else if (k == "min_p") {
                        float fv = min_p;
                        if (parse_f32_safe(v, fv)) min_p = fv;
                    } else if (k == "top_k") {
                        int iv = top_k;
                        if (parse_i32_safe(v, iv)) top_k = iv;
                    } else if (k == "seed") {
                        uint64_t uv = 0;
                        if (parse_u64_safe(v, uv)) { seed = uv; has_seed = true; }
                    } else if (k == "prefill") {
                        int iv = 0;
                        if (parse_i32_safe(v, iv) && iv != 0) prefill_only = true;
                    } else if (k == "image") {
                        image_paths.push_back(nc_decode_serve_path(v));
                    } else if (k == "hold") {
                        nc_parse_serve_hold(v, hold_n, hold_id);
                    }
                    // Ignore unknown key=val gracefully
                } else {
                    tok_csv = tok;
                }
            }
            if (prefill_only) max_new = 0;

            std::vector<int> ids;
            if (!parse_csv_ints_strict(tok_csv, ids)) {
                std::printf("ERR empty_prompt\n");
                std::fflush(stdout);
                continue;
            }
            if ((int)ids.size() > opts.max_ctx) {
                std::printf("ERR prompt_exceeds_ctx\n");
                std::fflush(stdout);
                continue;
            }

            if (is_stopped()) {
                std::printf("DONE 0 %zu 0.00 0.00 stopped 0 0 0 0 0\n", ids.size());
                std::fflush(stdout);
                continue;
            }

            std::string err;
            std::mt19937_64 rng(has_seed ? seed : nc_random_seed());
            std::vector<float> logits;
            int next_id = 0;
            const int step_chunk = std::max(1, eng.max_chunk());
            bool prefill_err = false;
            bool stopped_prefill = false;
            int reused = 0;
            size_t effective_prompt_tokens = ids.size();
            double pp_ms = 0.0;

            bool img_vids = false;  // the image prompt ran with content ids: its checkpoints are valid
            if (!image_paths.empty()) {
                if (!eng.has_mmproj()) {
                    std::printf("ERR no_mmproj\n");
                    std::fflush(stdout);
                    continue;
                }
                std::vector<int> img_pos;
                for (size_t i = 0; i < ids.size(); ++i) {
                    if (ids[i] == TekkenTokenizer::ID_IMG) img_pos.push_back((int)i);
                }
                const bool replace_placeholders = (img_pos.size() == image_paths.size());
                if (!replace_placeholders && !img_pos.empty()) {
                    std::printf("ERR image_count_mismatch\n");
                    std::fflush(stdout);
                    continue;
                }
                int fallback_pos = std::min<int>(1, (int)ids.size());
                if (!replace_placeholders) {
                    for (int i = (int)ids.size() - 1; i >= 0; --i) {
                        if (ids[(size_t)i] == TekkenTokenizer::ID_INST) {
                            fallback_pos = i + 1;
                            break;
                        }
                    }
                }

                struct EncodedImg {
                    std::vector<uint16_t> bf16;
                    int tokens = 0;
                    uint64_t hash = 0;
                    bool hashed = false;
                };
                static NcImageCache img_cache;
                img_cache.budget = (size_t)std::max(0, opts.image_cache_mib) * 1048576u;
                int img_from_cache = 0, img_encoded = 0;
                img_cache.disk_hits = 0;
                std::vector<EncodedImg> enc_imgs(image_paths.size());
                size_t img_total_tokens = 0;
                bool img_encode_err = false;
                auto t0 = std::chrono::steady_clock::now();
                // "IMG <done> <of> <ms>": the pictures' progress before the prompt read starts (a server that does
                // not know the line ignores it; strata's shows "Encoding images done / of").
                std::printf("IMG 0 %zu 0.00\n", image_paths.size());
                std::fflush(stdout);
                for (size_t k = 0; k < image_paths.size(); ++k) {
                    if (is_stopped()) {
                        stopped_prefill = true;
                        break;
                    }
                    enc_imgs[k].hashed = nc_file_hash(image_paths[k], enc_imgs[k].hash);
                    const NcImageCache::Entry* ce = enc_imgs[k].hashed ? img_cache.get(enc_imgs[k].hash) : nullptr;
                    if (ce) {
                        enc_imgs[k].bf16 = ce->bf16;
                        enc_imgs[k].tokens = ce->tokens;
                        ++img_from_cache;
                    } else {
                        if (!eng.encode_image_file(image_paths[k], enc_imgs[k].bf16, enc_imgs[k].tokens, err)) {
                            std::printf("ERR %s\n", err.c_str());
                            std::fflush(stdout);
                            img_encode_err = true;
                            break;
                        }
                        ++img_encoded;
                        // A picture shrunk because GPU memory was short stays out of the disk cache.
                        if (enc_imgs[k].hashed)
                            img_cache.put(enc_imgs[k].hash, enc_imgs[k].bf16, enc_imgs[k].tokens, !eng.last_image_shrunk());
                    }
                    img_total_tokens += (size_t)enc_imgs[k].tokens + 1; // vision tokens + [IMG_END]
                    std::printf("IMG %zu %zu %.2f\n", k + 1, image_paths.size(),
                                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
                    std::fflush(stdout);
                }
                if (img_encode_err) continue;
                if (stopped_prefill) {
                    pp_ms = std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - t0).count();
                    std::printf("DONE 0 %zu %.2f 0.00 stopped 0 0 0 0 0\n", ids.size(), pp_ms);
                    std::fflush(stdout);
                    continue;
                }

                effective_prompt_tokens = replace_placeholders
                    ? (ids.size() - img_pos.size() + img_total_tokens)
                    : (ids.size() + img_total_tokens);
                if ((int)effective_prompt_tokens > opts.max_ctx) {
                    std::printf("ERR prompt_exceeds_ctx\n");
                    std::fflush(stdout);
                    continue;
                }

                std::fprintf(stderr, "[nc] images: %zu in %.1f s: %d from the image cache (%d of them from disk), %d encoded "
                                     "(RAM cache %zu, %.0f MiB)\n",
                             image_paths.size(),
                             std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(),
                             img_from_cache, img_cache.disk_hits, img_encoded, img_cache.map.size(),
                             (double)img_cache.bytes / 1048576.0);
                bool all_hashed = true;
                for (const auto& e : enc_imgs) all_hashed = all_hashed && e.hashed;
                // MTP and lookup drafting read the recorded ids as tokens; they keep the old path.
                const bool use_vids = all_hashed && !eng.placement().mtp_loaded && opts.lookup_min_match <= 0;
                if (use_vids) {
                    // The whole prompt as ids (text tokens, content ids for each picture), prefilled like a text
                    // prompt: the prefix is reused through pictures, with a checkpoint at the last turn boundary.
                    img_vids = true;
                    static const int kImgEndId = TekkenTokenizer::ID_IMG_END;
                    struct Seg { bool is_image; int start; int len; const uint16_t* emb; };
                    std::vector<int> vids;
                    vids.reserve(effective_prompt_tokens);
                    std::vector<Seg> segs;
                    auto add_text = [&](const int* p, int n) {
                        if (n <= 0) return;
                        segs.push_back({false, (int)vids.size(), n, nullptr});
                        vids.insert(vids.end(), p, p + n);
                    };
                    auto add_image = [&](size_t k) {
                        const auto& e = enc_imgs[k];
                        if (e.tokens > 0) {
                            segs.push_back({true, (int)vids.size(), e.tokens, e.bf16.data()});
                            for (int j = 0; j < e.tokens; ++j) vids.push_back(nc_image_id(e.hash, j, cfg.vocab_size));
                        }
                        add_text(&kImgEndId, 1);
                    };
                    if (replace_placeholders) {
                        int cur = 0;
                        for (size_t k = 0; k < image_paths.size(); ++k) {
                            add_text(ids.data() + cur, img_pos[k] - cur);
                            add_image(k);
                            cur = img_pos[k] + 1;
                        }
                        add_text(ids.data() + cur, (int)ids.size() - cur);
                    } else {
                        add_text(ids.data(), fallback_pos);
                        for (size_t k = 0; k < image_paths.size(); ++k) add_image(k);
                        add_text(ids.data() + fallback_pos, (int)ids.size() - fallback_pos);
                    }
                    const int N = (int)vids.size();
                    reused = eng.reuse_prefix(vids.data(), N, err);
                    if (reused < 0) {
                        std::printf("ERR %s\n", err.c_str());
                        std::fflush(stdout);
                        continue;
                    }
                    if (reused > 0) {
                        std::printf("RESUME %d\n", reused);
                        std::fflush(stdout);
                    }
                    const int split_pos = nc_prefix_split_pos(
                        vids.data(), N, reused, TekkenTokenizer::ID_EOS, TekkenTokenizer::ID_INST_END);
                    eng.reset_stats();
                    int pos = reused;
                    size_t si = 0;
                    while (pos < N) {
                        if (is_stopped()) {
                            stopped_prefill = true;
                            break;
                        }
                        while (segs[si].start + segs[si].len <= pos) ++si;
                        const Seg& sg = segs[si];
                        int chunk = std::min(step_chunk, sg.start + sg.len - pos);
                        if (split_pos > pos && pos + chunk > split_pos) chunk = split_pos - pos;
                        const bool is_last = (pos + chunk == N);
                        const bool want_logits = is_last && (max_new > 0) && (temp > 0.0f);
                        int* greedy_ptr = (is_last && max_new > 0) ? &next_id : nullptr;
                        const bool fwd_ok = sg.is_image
                            ? eng.forward_embeddings_bf16(sg.emb + (size_t)(pos - sg.start) * (size_t)cfg.dim, chunk,
                                                          want_logits, want_logits ? &logits : nullptr, greedy_ptr,
                                                          err, vids.data() + pos)
                            : eng.forward_tokens(vids.data() + pos, chunk, want_logits,
                                                 want_logits ? &logits : nullptr, greedy_ptr, err);
                        if (!fwd_ok) {
                            std::printf("ERR %s\n", err.c_str());
                            std::fflush(stdout);
                            prefill_err = true;
                            break;
                        }
                        pos += chunk;
                        if (split_pos > 0 && pos == split_pos && eng.cur_pos() >= 16) {
                            eng.save_prefix_checkpoint();
                        }
                        const double cur_pp_ms = std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - t0).count();
                        const double pp_tps = (cur_pp_ms > 1e-6) ? ((double)(pos - reused) * 1000.0 / cur_pp_ms) : 0.0;
                        std::printf("PP %d %zu %.2f %.2f\n", pos, effective_prompt_tokens, cur_pp_ms, pp_tps);
                        std::fflush(stdout);
                    }
                    if (prefill_err) continue;
                    pp_ms = std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - t0).count();
                } else {
                    const int first_img_pos = replace_placeholders ? img_pos[0] : fallback_pos;
                    if (first_img_pos > 0) {
                        const int reuse_lim = std::min<int>(first_img_pos + 1, (int)ids.size());
                        reused = eng.reuse_prefix(ids.data(), reuse_lim, err);
                        if (reused < 0) {
                            std::printf("ERR %s\n", err.c_str());
                            std::fflush(stdout);
                            continue;
                        }
                        if (reused > first_img_pos) {
                            eng.reset_state();
                            reused = 0;
                        }
                    } else {
                        eng.reset_state();
                        reused = 0;
                    }
                    if (reused > 0) {
                        std::printf("RESUME %d\n", reused);
                        std::fflush(stdout);
                    }

                    static const int kImgEndTok = TekkenTokenizer::ID_IMG_END;
                    struct PrefillOp {
                        bool is_image = false;
                        const int* ids_ptr = nullptr;
                        const uint16_t* emb_ptr = nullptr;
                        int len = 0;
                    };
                    std::vector<PrefillOp> ops;
                    int cur = reused;
                    if (replace_placeholders) {
                        for (size_t k = 0; k < image_paths.size(); ++k) {
                            if (img_pos[k] > cur) {
                                ops.push_back({false, ids.data() + cur, nullptr, img_pos[k] - cur});
                            }
                            if (enc_imgs[k].tokens > 0) {
                                ops.push_back({true, nullptr, enc_imgs[k].bf16.data(), enc_imgs[k].tokens});
                            }
                            ops.push_back({false, &kImgEndTok, nullptr, 1});
                            cur = img_pos[k] + 1;
                        }
                        if (cur < (int)ids.size()) {
                            ops.push_back({false, ids.data() + cur, nullptr, (int)ids.size() - cur});
                        }
                    } else {
                        if (fallback_pos > cur) {
                            ops.push_back({false, ids.data() + cur, nullptr, fallback_pos - cur});
                        }
                        for (size_t k = 0; k < image_paths.size(); ++k) {
                            if (enc_imgs[k].tokens > 0) {
                                ops.push_back({true, nullptr, enc_imgs[k].bf16.data(), enc_imgs[k].tokens});
                            }
                            ops.push_back({false, &kImgEndTok, nullptr, 1});
                        }
                        cur = fallback_pos;
                        if (cur < (int)ids.size()) {
                            ops.push_back({false, ids.data() + cur, nullptr, (int)ids.size() - cur});
                        }
                    }

                    eng.reset_stats();
                    int forwarded = 0;
                    for (size_t oi = 0; oi < ops.size(); ++oi) {
                        const auto& op = ops[oi];
                        int op_off = 0;
                        while (op_off < op.len) {
                            if (is_stopped()) {
                                stopped_prefill = true;
                                break;
                            }
                            const int chunk = std::min(op.len - op_off, step_chunk);
                            const bool is_last = (oi + 1 == ops.size()) && (op_off + chunk == op.len);
                            const bool want_logits = is_last && (max_new > 0) && (temp > 0.0f);
                            int* greedy_ptr = (is_last && max_new > 0) ? &next_id : nullptr;
                            bool fwd_ok = op.is_image
                                ? eng.forward_embeddings_bf16(op.emb_ptr + (size_t)op_off * (size_t)cfg.dim,
                                                              chunk, want_logits,
                                                              want_logits ? &logits : nullptr, greedy_ptr, err)
                                : eng.forward_tokens(op.ids_ptr + op_off, chunk, want_logits,
                                                     want_logits ? &logits : nullptr, greedy_ptr, err);
                            if (!fwd_ok) {
                                std::printf("ERR %s\n", err.c_str());
                                std::fflush(stdout);
                                prefill_err = true;
                                break;
                            }
                            op_off += chunk;
                            forwarded += chunk;
                            const double cur_pp_ms = std::chrono::duration<double, std::milli>(
                                std::chrono::steady_clock::now() - t0).count();
                            const double pp_tps = (cur_pp_ms > 1e-6) ? ((double)forwarded * 1000.0 / cur_pp_ms) : 0.0;
                            std::printf("PP %d %zu %.2f %.2f\n", reused + forwarded, effective_prompt_tokens, cur_pp_ms, pp_tps);
                            std::fflush(stdout);
                        }
                        if (prefill_err || stopped_prefill) break;
                    }
                    if (prefill_err) continue;
                    pp_ms = std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - t0).count();
                }
            } else {
                reused = eng.reuse_prefix(ids.data(), (int)ids.size(), err);
                if (reused < 0) {
                    std::printf("ERR %s\n", err.c_str());
                    std::fflush(stdout);
                    continue;
                }
                if (reused > 0) {
                    std::printf("RESUME %d\n", reused);
                    std::fflush(stdout);
                }

                const int delta = (int)ids.size() - reused;
                const int split_pos = nc_prefix_split_pos(
                    ids.data(), (int)ids.size(), reused,
                    TekkenTokenizer::ID_EOS, TekkenTokenizer::ID_INST_END);

                eng.reset_stats();
                auto t0 = std::chrono::steady_clock::now();
                int off = 0;
                while (off < delta) {
                    if (is_stopped()) {
                        stopped_prefill = true;
                        break;
                    }
                    int chunk = std::min(delta - off, step_chunk);
                    if (split_pos > reused + off && reused + off + chunk > split_pos) {
                        chunk = split_pos - (reused + off);
                    }
                    const bool is_last = (off + chunk == delta);
                    const bool want_logits = is_last && (max_new > 0) && (temp > 0.0f);
                    int* greedy_ptr = (is_last && max_new > 0) ? &next_id : nullptr;
                    if (!eng.forward_tokens(ids.data() + reused + off, chunk, want_logits,
                                            want_logits ? &logits : nullptr, greedy_ptr, err)) {
                        std::printf("ERR %s\n", err.c_str());
                        std::fflush(stdout);
                        prefill_err = true;
                        break;
                    }
                    off += chunk;
                    if (split_pos > 0 && reused + off == split_pos && eng.cur_pos() >= 16) {
                        eng.save_prefix_checkpoint();
                    }
                    const double cur_pp_ms = std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - t0).count();
                    const double pp_tps = (cur_pp_ms > 1e-6) ? ((double)off * 1000.0 / cur_pp_ms) : 0.0;
                    std::printf("PP %d %zu %.2f %.2f\n", reused + off, ids.size(), cur_pp_ms, pp_tps);
                    std::fflush(stdout);
                }
                if (prefill_err) continue;

                pp_ms = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - t0).count();
            }

            if (!stopped_prefill && (image_paths.empty() || img_vids) && eng.cur_pos() >= 16) {
                eng.save_prefix_checkpoint();
            }
            if (stopped_prefill) {
                const auto& pst = eng.stats();
                std::printf("DONE 0 %zu %.2f 0.00 stopped 0 0 %d %llu %llu\n",
                            effective_prompt_tokens, pp_ms, reused,
                            (unsigned long long)(pst.vram_expert_hits + pst.peer_expert_hits),
                            (unsigned long long)pst.total_expert_lookups);
                std::fflush(stdout);
                continue;
            }
            if (max_new == 0) {
                const auto& pst = eng.stats();
                std::printf("DONE 0 %zu %.2f 0.00 length 0 0 %d %llu %llu\n",
                            effective_prompt_tokens, pp_ms, reused,
                            (unsigned long long)(pst.vram_expert_hits + pst.peer_expert_hits),
                            (unsigned long long)pst.total_expert_lookups);
                std::fflush(stdout);
                continue;
            }
            if (temp > 0.0f) {
                next_id = sample_logits(logits, temp, top_p, min_p, top_k, rng);
            }
            const NcSamplingParams sp{temp, top_p, min_p, top_k};

            auto hold = strata::core::slot_hold_from(hold_n, hold_id, hold_n > 0 && hold_id >= 0);
            eng.reset_stats();
            int gen_cnt = 0;
            const char* finish = "length";
            bool decode_err = false;
            auto tg0 = std::chrono::steady_clock::now();
            while (gen_cnt < max_new) {
                if (is_stopped()) {
                    finish = "stopped";
                    break;
                }
                std::printf("T %d\n", next_id);
                std::fflush(stdout);
                gen_cnt++;
                strata::core::slot_hold_emitted(hold, next_id);
                if (next_id == TekkenTokenizer::ID_EOS) {
                    finish = "stop";
                    break;
                }
                if (gen_cnt >= max_new || eng.cur_pos() >= opts.max_ctx) {
                    finish = "length";
                    break;
                }
                if (strata::core::slot_hold_reached(hold, gen_cnt, max_new)) {
                    finish = "hold";
                    break;
                }
                if (is_stopped()) {
                    finish = "stopped";
                    break;
                }
                if ((pl.mtp_loaded || opts.lookup_min_match > 0) &&
                    (temp <= 0.0f || opts.mtp_sample)) {
                    const int step_max_drafts = hold.on
                        ? nc_serve_max_drafts(gen_cnt, strata::core::slot_cap(max_new, hold))
                        : -1;
                    std::vector<int> step_toks;
                    const bool step_ok = temp <= 0.0f
                        ? eng.step_mtp_greedy(next_id, opts.mtp_depth, step_toks, err, step_max_drafts)
                        : eng.step_mtp_sample(next_id, opts.mtp_depth, sp, rng, step_toks, err, step_max_drafts);
                    if (!step_ok) {
                        std::printf("ERR %s\n", err.c_str());
                        std::fflush(stdout);
                        decode_err = true;
                        break;
                    }
                    if (is_stopped()) {
                        finish = "stopped";
                        break;
                    }
                    bool stop_loop = false;
                    for (size_t si = 0; si < step_toks.size(); ++si) {
                        int tid = step_toks[si];
                        if (si + 1 < step_toks.size()) {
                            if (is_stopped()) {
                                finish = "stopped";
                                stop_loop = true;
                                break;
                            }
                            std::printf("T %d\n", tid);
                            std::fflush(stdout);
                            gen_cnt++;
                            strata::core::slot_hold_emitted(hold, tid);
                            if (tid == TekkenTokenizer::ID_EOS) {
                                finish = "stop";
                                stop_loop = true;
                                break;
                            }
                            if (gen_cnt >= max_new) {
                                finish = "length";
                                stop_loop = true;
                                break;
                            }
                            if (strata::core::slot_hold_reached(hold, gen_cnt, max_new)) {
                                finish = "hold";
                                stop_loop = true;
                                break;
                            }
                        } else {
                            next_id = tid;
                        }
                    }
                    if (stop_loop) break;
                } else {
                    if (!eng.forward_and_sample(&next_id, 1, temp, top_p, min_p, top_k, rng(), &next_id, err)) {
                        std::printf("ERR %s\n", err.c_str());
                        std::fflush(stdout);
                        decode_err = true;
                        break;
                    }
                }
            }
            if (decode_err) continue;

            const double tg_ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - tg0).count();
            if (gen_cnt > 0 && (image_paths.empty() || img_vids) && eng.cur_pos() >= 16 &&
                std::strcmp(finish, "hold") != 0 && std::strcmp(finish, "stopped") != 0) {
                eng.save_prefix_checkpoint();
            }
            const auto& st = eng.stats();
            std::printf("DONE %d %zu %.2f %.2f %s %llu %llu %d %llu %llu\n",
                        gen_cnt, effective_prompt_tokens, pp_ms, tg_ms, finish,
                        (unsigned long long)st.mtp_accepted,
                        (unsigned long long)st.mtp_drafted,
                        reused,
                        (unsigned long long)(st.vram_expert_hits + st.peer_expert_hits),
                        (unsigned long long)st.total_expert_lookups);
            std::fflush(stdout);
        }
    }

    if (stdin_thread.joinable()) stdin_thread.join();
    return 0;
}

volatile std::sig_atomic_t g_nc_http_stop = 0;
void nc_http_signal_handler(int) { g_nc_http_stop = 1; }

}  // namespace

int main(int argc, char** argv) {
    NcEngineOpts opts;
    std::string chat_msg, system_msg, prompt_txt, ids_csv, image_path;
    std::string reasoning_effort = "low";
    std::string pp_csv = "512,2048";
    int gen_n = 128;
    int bench_tg = 128;
    int bench_repeats = 1;
    bool explicit_gpu_ids = false;
    bool peer_auto = false;
    int num_gpus_flag = -1;
    float temp = 0.0f, top_p = 1.0f, min_p = 0.005f;
    int top_k = 0;
    uint64_t seed = 42;
    bool seed_explicit = false;
    bool do_info = false, do_bench = false, do_serve = false;
    NcHttpServerConfig http_cfg;
    int http_port = 0;
    std::string tokenizer_path;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto nx = [&]() -> std::string {
            if (i + 1 >= argc) { std::fprintf(stderr, "Missing value for %s\n", a.c_str()); std::exit(2); }
            return argv[++i];
        };
        if (a == "--help" || a == "-h") { print_usage(); return 0; }
        else if (a == "--version") { std::printf("strata-nemochonk %s\n", NEMOCHONK_VERSION); return 0; }
        else if (a == "--info") do_info = true;
        else if (a == "--bench") do_bench = true;
        else if (a == "--serve") do_serve = true;
        else if (a == "--port") http_port = std::atoi(nx().c_str());
        else if (a == "--host") http_cfg.host = nx();
        else if (a == "--served-model-name") http_cfg.served_model_name = nx();
        else if (a == "--model") opts.model_dir = nx();
        else if (a == "--tokenizer") tokenizer_path = nx();
        else if (a == "--chat") chat_msg = nx();
        else if (a == "--system") system_msg = nx();
        else if (a == "--reasoning") reasoning_effort = nx();
        else if (a == "--prompt") prompt_txt = nx();
        else if (a == "--ids") ids_csv = nx();
        else if (a == "--gen") gen_n = std::atoi(nx().c_str());
        else if (a == "--gpus") num_gpus_flag = std::atoi(nx().c_str());
        else if (a == "--gpu-ids") { opts.gpu_ids = parse_csv_ints(nx()); explicit_gpu_ids = true; }
        else if (a == "--peer-device") opts.peer_device = std::atoi(nx().c_str());
        else if (a == "--peer-direct") opts.peer_direct_signal = std::atoi(nx().c_str());
        else if (a == "--peer-auto") peer_auto = std::atoi(nx().c_str()) != 0;
        else if (a == "--split") opts.split_block = std::atoi(nx().c_str());
        else if (a == "--ctx") opts.max_ctx = std::atoi(nx().c_str());
        else if (a == "--chunk") opts.max_chunk = std::max(0, std::atoi(nx().c_str()));
        else if (a == "--pcie-frac") { const std::string v = nx(); if (v == "auto") opts.pcie_frac = -1.0; else { double f = std::atof(v.c_str()); opts.pcie_frac = f < 0.0 ? 0.0 : (f > 1.0 ? 1.0 : f); } }
        else if (a == "--vram-experts-gb") opts.vram_experts_cap_gib = std::atof(nx().c_str());
        else if (a == "--vram-reserve-gb") opts.vram_reserve_gib = std::atof(nx().c_str());
        else if (a == "--conversation-cache-mib") opts.conv_cache_mib = std::max(0, std::atoi(nx().c_str()));
        else if (a == "--image-cache-mib") opts.image_cache_mib = std::max(0, std::atoi(nx().c_str()));
        else if (a == "--image-cache-dir") opts.image_cache_dir = nx();
        else if (a == "--image-cache-disk-mib") opts.image_cache_disk_mib = std::max(0, std::atoi(nx().c_str()));
        else if (a == "--image-cache-disk-days") opts.image_cache_disk_days = std::max(0, std::atoi(nx().c_str()));
        else if (a == "--mmproj-ram") opts.mmproj_keep_weights = std::atoi(nx().c_str()) != 0;
        else if (a == "--vision-cpu") opts.mmproj_vision_cpu = std::atoi(nx().c_str()) != 0;
        else if (a == "--conversation-cache-min-tokens") opts.conv_cache_min_tokens = std::max(0, std::atoi(nx().c_str()));
        else if (a == "--elastic") {
            const std::string v = nx();
            opts.elastic = (v == "1" || v == "on" || v == "true");
        }
        else if (a == "--kv-init") opts.kv_init_tokens = std::max(256, std::atoi(nx().c_str()));
        else if (a == "--kv") {
            std::string v = nx();
            for (char& ch : v) ch = (char)std::tolower((unsigned char)ch);
            if (v == "bf16" || v == "f16" || v == "fp16") opts.kv_type = strata::nemochonk::NcKvType::BF16;
            else if (v == "q8_0" || v == "q8") opts.kv_type = strata::nemochonk::NcKvType::Q8_0;
            else if (v == "q5_0" || v == "q5") opts.kv_type = strata::nemochonk::NcKvType::Q5_0;
            else if (v == "q4_0" || v == "q4") opts.kv_type = strata::nemochonk::NcKvType::Q4_0;
            else {
                std::fprintf(stderr, "Unknown --kv format '%s' (expected bf16, q8_0, q5_0, or q4_0)\n", v.c_str());
                return 2;
            }
        }
        else if (a == "--promote") opts.promote_thresh = std::atoi(nx().c_str());
        else if (a == "--expert-profile") opts.expert_profile = nx();
        else if (a == "--overlap") opts.shortcut_overlap = (std::atoi(nx().c_str()) != 0);
        else if (a == "--cpu-threads") opts.cpu_threads = std::atoi(nx().c_str());
        else if (a == "--temp") temp = std::strtof(nx().c_str(), nullptr);
        else if (a == "--top-p") top_p = std::strtof(nx().c_str(), nullptr);
        else if (a == "--min-p") min_p = std::strtof(nx().c_str(), nullptr);
        else if (a == "--top-k") top_k = std::atoi(nx().c_str());
        else if (a == "--seed") { uint64_t uv = seed; if (parse_u64_safe(nx(), uv)) { seed = uv; seed_explicit = true; } }
        else if (a == "--mtp") opts.load_mtp = (std::atoi(nx().c_str()) != 0);
        else if (a == "--mtp-dir" || a == "--mtp-gguf") { opts.mtp_dir = nx(); opts.load_mtp = true; }
        else if (a == "--dflash2") { opts.dflash2_dir = nx(); }
        else if (a == "--mtp-depth") opts.mtp_depth = std::atoi(nx().c_str());
        else if (a == "--mtp-adaptive") opts.mtp_adaptive = (std::atoi(nx().c_str()) != 0);
        else if (a == "--cuda-graph") opts.cuda_graph = (std::atoi(nx().c_str()) != 0) ? 1 : 0;
        else if (a == "--mtp-sample") opts.mtp_sample = (std::atoi(nx().c_str()) != 0);
        else if (a == "--mmproj") opts.mmproj_path = nx();
        else if (a == "--image") image_path = nx();
        else if (a == "--lookup") opts.lookup_min_match = std::atoi(nx().c_str());
        else if (a == "--lookup-max-t") opts.lookup_max_t = std::atoi(nx().c_str());
        else if (a == "--dump-taps") opts.dump_taps_dir = nx();
        else if (a == "--pp") pp_csv = nx();
        else if (a == "--tg") bench_tg = std::atoi(nx().c_str());
        else if (a == "--repeats") bench_repeats = std::atoi(nx().c_str());
        else { std::fprintf(stderr, "Unknown argument: %s\n", a.c_str()); print_usage(); return 2; }
    }

    if (opts.model_dir.empty()) {
        std::fprintf(stderr, "ERROR: --model DIR is required\n");
        print_usage();
        return 2;
    }
    if (do_info) return run_info(opts.model_dir);

    if (num_gpus_flag > 0 && !explicit_gpu_ids) {
        opts.gpu_ids.clear();
        for (int g = 0; g < num_gpus_flag; ++g) opts.gpu_ids.push_back(g);
    }

    // --peer-auto (opt-in): Peer-Direct puts every dense layer, the KV cache, the LRU promotions and the per-layer
    // routing reads on the primary card, while the peer only holds a static expert tier, so the primary should be the
    // card on the faster host link (docs/NEMOCHONK.md, "Choosing the primary GPU"). Measure both links; swap the
    // cards when the peer's is clearly faster (twice in a row) and either card can hold the primary's share.
    if (peer_auto && opts.peer_device >= 0 && opts.gpu_ids.size() == 1 && opts.peer_device != opts.gpu_ids[0]) {
        const char* env_ds = std::getenv("STRATA_PEER_DIRECT_SIGNAL");
        const bool direct = opts.peer_direct_signal >= 0 ? opts.peer_direct_signal != 0
                                                         : (env_ds != nullptr && std::atoi(env_ds) != 0);
        if (!direct) {
            std::fprintf(stderr, "[nc] --peer-auto: needs Peer-Direct (--peer-direct 1); the GPU order is kept\n");
        } else {
            const int prim = opts.gpu_ids[0], peer = opts.peer_device;
            const NcHostLink lp = nc_probe_host_link(prim);
            const NcHostLink lq = nc_probe_host_link(peer);
            if (!lp.ok || !lq.ok) {
                std::fprintf(stderr, "[nc] --peer-auto: the host link measurement failed; the GPU order is kept\n");
            } else {
                std::fprintf(stderr, "[nc] --peer-auto: primary GPU %d %.1f GB/s H2D, %.0f us 4 KiB D2H | "
                             "peer GPU %d %.1f GB/s H2D, %.0f us 4 KiB D2H\n",
                             prim, lp.h2d_gbs, lp.d2h_small_us, peer, lq.h2d_gbs, lq.d2h_small_us);
                bool better = nc_peer_link_better(lp, lq);
                if (better) better = nc_peer_link_better(nc_probe_host_link(prim), nc_probe_host_link(peer));
                if (!better) {
                    std::fprintf(stderr, "[nc] --peer-auto: the primary GPU %d keeps its role\n", prim);
                } else if (!nc_peer_swap_safe(lp, lq)) {
                    std::fprintf(stderr, "[nc] --peer-auto: the peer GPU %d has the faster link but differs in SM or VRAM; "
                                 "the GPU order is kept (swap --gpu-ids / --peer-device by hand if it fits)\n", peer);
                } else {
                    opts.gpu_ids[0] = peer;
                    opts.peer_device = prim;
                    std::fprintf(stderr, "[nc] --peer-auto: GPU %d (faster host link) is now the primary, GPU %d the peer\n",
                                 peer, prim);
                }
            }
        }
    }

    // Load tokenizer when needed
    TekkenTokenizer tok;
    std::string err;
    if (!do_serve && (http_port > 0 || do_bench || !chat_msg.empty() || !prompt_txt.empty() || gen_n > 0)) {
        auto tt0 = std::chrono::steady_clock::now();
        const std::string& tok_src = tokenizer_path.empty() ? opts.model_dir : tokenizer_path;
        if (!tok.load_auto(tok_src, err)) {
            std::fprintf(stderr, "ERROR loading tokenizer: %s\n", err.c_str());
            return 1;
        }
        double ts = std::chrono::duration<double>(std::chrono::steady_clock::now() - tt0).count();
        std::fprintf(stderr, "[nc] Tekken v15 tokenizer loaded (%d vocab) in %.2fs\n", tok.vocab_size, ts);
    }

    NcEngine eng;
    if (!eng.load(opts, err)) {
        std::fprintf(stderr, "ERROR loading engine: %s\n", err.c_str());
        return 1;
    }
    if (eng.has_mmproj() && !opts.image_cache_dir.empty() && opts.image_cache_disk_mib > 0) {
        const uint64_t ident = NcImageDiskCache::identity(opts.mmproj_path, 0, 0, 0, eng.config().dim);
        const std::string line = nc_image_disk().open(opts.image_cache_dir, ident,
                                                      (size_t)opts.image_cache_disk_mib * 1048576u,
                                                      std::max(0, opts.image_cache_disk_days), eng.config().dim);
        std::fprintf(stderr, "[nc] %s\n", line.c_str());
    }

    if (do_serve) return run_serve(eng, opts);
    if (http_port > 0) {
        http_cfg.port = http_port;
        http_cfg.default_reasoning_effort = reasoning_effort;
        http_cfg.default_temp = temp;
        http_cfg.default_top_p = top_p;
        http_cfg.default_min_p = min_p;
        http_cfg.default_top_k = top_k;
        http_cfg.default_seed = seed;
        http_cfg.has_default_seed = seed_explicit;
        http_cfg.default_max_tokens = (gen_n > 128) ? gen_n : 2048;
        g_nc_http_stop = 0;
        std::signal(SIGINT, nc_http_signal_handler);
        std::signal(SIGTERM, nc_http_signal_handler);
        const int rc = run_openai_http_server(eng, tok, opts, http_cfg, sample_logits, &g_nc_http_stop);
        eng.unload();
        return rc;
    }

    // NC_KL_DUMP=OUT with NC_BENCH_PROMPT_FILE and --bench: teacher-forced decode for KL comparisons between weight
    // conversions. NC_KL_SEGS segments (default 4) spread over the file; each prefills NC_KL_PREFIX tokens (default 1024),
    // then feeds the next NC_KL_N tokens (default 256) one at a time and appends each step's FP32 logits to OUT.
    if (do_bench && std::getenv("NC_KL_DUMP") && std::getenv("NC_BENCH_PROMPT_FILE")) {
        std::ifstream f(std::getenv("NC_BENCH_PROMPT_FILE"), std::ios::binary);
        std::string text((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        const std::vector<int> all = tok.encode_plain(text);
        auto envi = [](const char* k, int d) { const char* v = std::getenv(k); return v ? std::atoi(v) : d; };
        const int segs = envi("NC_KL_SEGS", 4), pre = envi("NC_KL_PREFIX", 1024), n = envi("NC_KL_N", 256);
        const int span = pre + n;
        if ((int)all.size() < segs * span) { std::fprintf(stderr, "[kl] prompt file too short\n"); return 1; }
        FILE* out = std::fopen(std::getenv("NC_KL_DUMP"), "wb");
        if (!out) { std::fprintf(stderr, "[kl] cannot open dump\n"); return 1; }
        const int stride = ((int)all.size() - span) / std::max(1, segs - 1);
        std::vector<float> logits;
        for (int sgi = 0; sgi < segs; ++sgi) {
            const int* seg = all.data() + (size_t)sgi * stride;
            std::vector<int> pr; pr.push_back(TekkenTokenizer::ID_BOS); pr.insert(pr.end(), seg, seg + pre);
            eng.reset_state();
            if (!eng.forward_tokens(pr.data(), (int)pr.size(), false, nullptr, nullptr, err)) { std::fprintf(stderr, "[kl] %s\n", err.c_str()); return 1; }
            for (int i = 0; i < n; ++i) {
                if (!eng.forward_tokens(seg + pre + i, 1, true, &logits, nullptr, err)) { std::fprintf(stderr, "[kl] %s\n", err.c_str()); return 1; }
                std::fwrite(logits.data(), sizeof(float), logits.size(), out);
            }
            std::fprintf(stderr, "[kl] segment %d/%d done (offset %d)\n", sgi + 1, segs, sgi * stride);
        }
        std::fclose(out);
        std::fprintf(stderr, "[kl] wrote %d x %zu logits\n", segs * n, logits.size());
        return 0;
    }

    if (do_bench) {
        auto pp_lens = parse_csv_ints(pp_csv);
        std::printf("\n| Mode | GPUs | Prompt (tok) | Gen (tok) | pp (tok/s) | tg (tok/s) | VRAM Hit%% | Promotes |\n");
        std::printf("|---|---:|---:|---:|---:|---:|---:|---:|\n");

        // Build deterministic realistic English+code token sequence so MoE routing & MTP acceptance match real workloads
                std::string seed_text =
            "A hybrid Mixture-of-Experts language model combines linear-time Gated Delta Product recurrence layers "
            "with periodic DeepSeek Sparse Attention layers and latent routed experts quantized in OCP MXFP4. "
            "During inference on multi-GPU workstations, hot experts stay pinned in GPU VRAM while cold experts "
            "execute on multi-threaded AVX2 CPU cores overlapped with the mixer block. "
            "def fibonacci(n: int) -> int:\n"
            "    a, b = 0, 1\n"
            "    for _ in range(n):\n"
            "        a, b = b, a + b\n"
            "    return a\n\n";
        // NC_BENCH_PROMPT_FILE: a real, non-repeating text instead of the looped ~100-token paragraph (which keeps
        // reusing the same experts and flatters VRAM hits, prefill and MTP acceptance). Must hold >= pp tokens.
        if (const char* pf = std::getenv("NC_BENCH_PROMPT_FILE")) {
            std::ifstream f(pf, std::ios::binary);
            if (!f) { std::fprintf(stderr, "[bench] cannot read NC_BENCH_PROMPT_FILE %s\n", pf); return 1; }
            seed_text.assign(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
        }
        std::vector<int> unit = tok.encode_plain(seed_text);
        if (std::getenv("NC_BENCH_PROMPT_FILE")) std::fprintf(stderr, "[bench] prompt file: %zu tokens\n", unit.size());
        if (unit.empty()) unit = {1500, 1600, 1700, 1800};
        std::vector<int> tail = tok.encode_plain(
            "Summarize the architecture and write a concise Python implementation of binary search.");
        auto make_prompt = [&](int pp_n) {
            std::vector<int> pr;
            pr.reserve((size_t)pp_n + 64);
            pr.push_back(TekkenTokenizer::ID_BOS);
            pr.push_back(TekkenTokenizer::ID_INST);
            while ((int)pr.size() + (int)tail.size() + 1 < pp_n) {
                pr.insert(pr.end(), unit.begin(), unit.end());
            }
            pr.resize((size_t)std::max(2, pp_n - (int)tail.size() - 1));
            pr.insert(pr.end(), tail.begin(), tail.end());
            pr.push_back(TekkenTokenizer::ID_INST_END);
            if ((int)pr.size() > pp_n) pr.resize((size_t)pp_n);
            return pr;
        };

        for (int pp_n : pp_lens) {
            if (pp_n + bench_tg > opts.max_ctx) {
                std::fprintf(stderr, "[bench] skipping pp=%d + tg=%d > ctx=%d\n", pp_n, bench_tg, opts.max_ctx);
                continue;
            }
            auto cur_prompt = make_prompt(pp_n);
            for (int rep = 0; rep < bench_repeats; ++rep) {
                eng.reset_state();
                eng.reset_stats();
                int next_id = 0;
                auto t0 = std::chrono::steady_clock::now();
                if (!eng.forward_tokens(cur_prompt.data(), pp_n, false, nullptr, &next_id, err)) {
                    std::fprintf(stderr, "BENCH ERROR (pp): %s\n", err.c_str());
                    return 1;
                }
                auto t1 = std::chrono::steady_clock::now();
                double pp_s = std::chrono::duration<double>(t1 - t0).count();
                double pp_tps = (double)pp_n / pp_s;

                eng.reset_stats();
                const bool prof_tg = std::getenv("NC_PROF_LAST_TG") && rep == bench_repeats - 1;   // nsys --capture-range=cudaProfilerApi
#ifdef NC_HAVE_CUDA_PROFILER_API
                if (prof_tg) cudaProfilerStart();
#else
                (void)prof_tg;
#endif
                auto tg0 = std::chrono::steady_clock::now();
                int generated = 0;
                while (generated < bench_tg) {
                    if (next_id == TekkenTokenizer::ID_EOS) next_id = 1500 + (generated % 5000);
                    if (opts.load_mtp || !opts.dflash2_dir.empty() || opts.lookup_min_match > 0) {
                        std::vector<int> step_toks;
                        if (!eng.step_mtp_greedy(next_id, opts.mtp_depth, step_toks, err)) {
                            std::fprintf(stderr, "BENCH ERROR (mtp): %s\n", err.c_str());
                            return 1;
                        }
                        generated += (int)step_toks.size();
                        next_id = step_toks.back();
                    } else {
                        if (!eng.forward_tokens(&next_id, 1, false, nullptr, &next_id, err)) {
                            std::fprintf(stderr, "BENCH ERROR (tg): %s\n", err.c_str());
                            return 1;
                        }
                        generated++;
                    }
                }
                auto tg1 = std::chrono::steady_clock::now();
#ifdef NC_HAVE_CUDA_PROFILER_API
                if (prof_tg) cudaProfilerStop();
#endif
                double tg_s = std::chrono::duration<double>(tg1 - tg0).count();
                double tg_tps = (double)generated / tg_s;

                const auto& st = eng.stats();
                double hit_pct = st.total_expert_lookups > 0
                    ? (100.0 * (double)(st.vram_expert_hits + st.peer_expert_hits) / (double)st.total_expert_lookups) : 0.0;
                const char* mode_lbl = !opts.dflash2_dir.empty() ? "DFlash2"
                                     : (opts.load_mtp && opts.lookup_min_match > 0) ? "MTP+Lookup"
                                     : (opts.load_mtp ? "MTP" : (opts.lookup_min_match > 0 ? "Lookup" : "Base"));
                std::printf("| %s | %d | %d | %d | %.2f | %.2f | %.1f%% | %llu |\n",
                            mode_lbl,
                            eng.placement().num_gpus, pp_n, generated, pp_tps, tg_tps, hit_pct,
                            (unsigned long long)st.lru_promotions);
    if (st.mtp_steps > 0) {
        std::fprintf(stderr, "[nc] %s: accepted=%llu/%llu (%.1f%%, %.2f tok/step)\n",
                     !opts.dflash2_dir.empty() ? "DFlash2" : "MTP",
                     (unsigned long long)st.mtp_accepted, (unsigned long long)st.mtp_drafted,
                     100.0 * (double)st.mtp_accepted / std::max<double>(1.0, (double)st.mtp_drafted),
                     (double)(st.mtp_accepted + st.mtp_steps) / (double)st.mtp_steps);
    }
    if (st.lookup_steps > 0) {
        std::fprintf(stderr, "[nc] Lookup: accepted=%llu/%llu (%.1f%%, %.2f tok/step)\n",
                     (unsigned long long)st.lookup_accepted, (unsigned long long)st.lookup_drafted,
                     100.0 * (double)st.lookup_accepted / std::max<double>(1.0, (double)st.lookup_drafted),
                     (double)(st.lookup_accepted + st.lookup_steps) / (double)st.lookup_steps);
    }
    if (st.elastic_borrows > 0 || st.elastic_returns > 0) {
        std::fprintf(stderr, "[nc] Elastic VMM: borrowed=%llu chunks, returned=%llu chunks\n",
                     (unsigned long long)st.elastic_borrows, (unsigned long long)st.elastic_returns);
    }
                std::fflush(stdout);
            }
        }
        return 0;
    }

    // Build prompt token IDs
    std::vector<int> prompt_ids;
    if (!ids_csv.empty()) {
        prompt_ids = parse_csv_ints(ids_csv);
    } else if (!chat_msg.empty()) {
        prompt_ids = tok.encode_chat_v15(chat_msg, system_msg, reasoning_effort);
    } else if (!prompt_txt.empty()) {
        prompt_ids.push_back(TekkenTokenizer::ID_BOS);
        auto e = tok.encode_plain(prompt_txt);
        prompt_ids.insert(prompt_ids.end(), e.begin(), e.end());
    } else {
        std::fprintf(stderr, "ERROR: provide --chat, --prompt, --ids, --bench, or --serve\n");
        return 2;
    }

    std::fprintf(stderr, "[nc] Prompt tokens (%zu):", prompt_ids.size());
    for (size_t i = 0; i < std::min<size_t>(24, prompt_ids.size()); ++i) std::fprintf(stderr, " %d", prompt_ids[i]);
    if (prompt_ids.size() > 24) std::fprintf(stderr, " ...");
    std::fprintf(stderr, "\n");

    std::mt19937_64 rng(seed);
    std::vector<float> logits;
    int next_id = 0;
    bool need_logits = (temp > 0.0f) || !opts.dump_taps_dir.empty();

    auto t_pp0 = std::chrono::steady_clock::now();
    if (!image_path.empty()) {
        if (!eng.has_mmproj()) {
            std::fprintf(stderr, "ERROR: --image requires --mmproj PATH\n");
            return 2;
        }
        std::vector<uint16_t> img_bf16;
        int img_toks = 0;
        if (!eng.encode_image_file(image_path, img_bf16, img_toks, err)) {
            std::fprintf(stderr, "ERROR encoding image: %s\n", err.c_str());
            return 1;
        }
        // Inject image embeddings right after [INST] (or BOS if --prompt)
        int split_idx = 1;
        for (size_t i = 0; i < prompt_ids.size(); ++i) {
            if (prompt_ids[i] == TekkenTokenizer::ID_INST) { split_idx = (int)i + 1; break; }
        }
        if (!eng.forward_tokens(prompt_ids.data(), split_idx, false, nullptr, nullptr, err)) {
            std::fprintf(stderr, "ERROR in prefill prefix: %s\n", err.c_str());
            return 1;
        }
        if (!eng.forward_embeddings_bf16(img_bf16.data(), img_toks, false, nullptr, nullptr, err)) {
            std::fprintf(stderr, "ERROR in image prefill: %s\n", err.c_str());
            return 1;
        }
        const int img_end_id = 13; // [IMG_END]
        if (!eng.forward_tokens(&img_end_id, 1, false, nullptr, nullptr, err)) {
            std::fprintf(stderr, "ERROR in image_end prefill: %s\n", err.c_str());
            return 1;
        }
        if (!eng.forward_tokens(prompt_ids.data() + split_idx, (int)prompt_ids.size() - split_idx,
                                need_logits, need_logits ? &logits : nullptr, &next_id, err)) {
            std::fprintf(stderr, "ERROR in prefill suffix: %s\n", err.c_str());
            return 1;
        }
    } else if (!eng.forward_tokens(prompt_ids.data(), (int)prompt_ids.size(), need_logits,
                            need_logits ? &logits : nullptr, &next_id, err)) {
        std::fprintf(stderr, "ERROR in prefill: %s\n", err.c_str());
        return 1;
    }
    auto t_pp1 = std::chrono::steady_clock::now();
    double pp_s = std::chrono::duration<double>(t_pp1 - t_pp0).count();

    if (!opts.dump_taps_dir.empty() && !logits.empty()) {
        std::vector<std::pair<float, int>> top;
        top.reserve(logits.size());
        for (int i = 0; i < (int)logits.size(); ++i) top.push_back({logits[(size_t)i], i});
        std::partial_sort(top.begin(), top.begin() + 32, top.end(),
                          [](const auto& a, const auto& b) { return a.first > b.first; });
        std::ofstream ofs(opts.dump_taps_dir + "/logits_top32.txt");
        for (int i = 0; i < 32; ++i) {
            ofs << i << "\t" << top[(size_t)i].second << "\t" << top[(size_t)i].first
                << "\t" << tok.decode_token(top[(size_t)i].second, true) << "\n";
        }
        std::ofstream lbin(opts.dump_taps_dir + "/last_logits.bin", std::ios::binary);
        lbin.write(reinterpret_cast<const char*>(logits.data()), (std::streamsize)(logits.size() * sizeof(float)));
        std::fprintf(stderr, "[nc] Dumped parity taps + top-32 logits to %s\n", opts.dump_taps_dir.c_str());
    }

    if (temp > 0.0f) next_id = sample_logits(logits, temp, top_p, min_p, top_k, rng);

    eng.reset_stats();
    auto t_tg0 = std::chrono::steady_clock::now();
    int gen_cnt = 0;
    std::vector<int> gen_ids;
    while (gen_cnt < gen_n) {
        gen_ids.push_back(next_id);
        std::string piece = tok.decode_token(next_id, false);
        std::fwrite(piece.data(), 1, piece.size(), stdout);
        std::fflush(stdout);
        gen_cnt++;
        if (next_id == TekkenTokenizer::ID_EOS) break;
        if (gen_cnt >= gen_n) break;

        if ((opts.load_mtp || !opts.dflash2_dir.empty() || opts.lookup_min_match > 0) && (temp <= 0.0f || opts.mtp_sample)) {
            std::vector<int> step_toks;
            const bool step_ok = temp <= 0.0f
                ? eng.step_mtp_greedy(next_id, opts.mtp_depth, step_toks, err)
                : eng.step_mtp_sample(next_id, opts.mtp_depth, NcSamplingParams{temp, top_p, min_p, top_k}, rng,
                                      step_toks, err);
            if (!step_ok) {
                std::fprintf(stderr, "\nERROR in MTP decode: %s\n", err.c_str());
                return 1;
            }
            for (size_t si = 0; si + 1 < step_toks.size() && gen_cnt < gen_n; ++si) {
                int tid = step_toks[si];
                gen_ids.push_back(tid);
                std::string sp = tok.decode_token(tid, false);
                std::fwrite(sp.data(), 1, sp.size(), stdout);
                std::fflush(stdout);
                gen_cnt++;
                if (tid == TekkenTokenizer::ID_EOS) { next_id = tid; break; }
            }
            if (next_id == TekkenTokenizer::ID_EOS || gen_cnt >= gen_n) break;
            next_id = step_toks.back();
        } else {
            if (!eng.forward_and_sample(&next_id, 1, temp, top_p, min_p, top_k, rng(), &next_id, err)) {
                std::fprintf(stderr, "\nERROR in decode: %s\n", err.c_str());
                return 1;
            }
        }
    }
    auto t_tg1 = std::chrono::steady_clock::now();
    double tg_s = std::chrono::duration<double>(t_tg1 - t_tg0).count();

    const auto& st = eng.stats();
    double hit_pct = st.total_expert_lookups > 0
        ? (100.0 * (double)(st.vram_expert_hits + st.peer_expert_hits) / (double)st.total_expert_lookups) : 0.0;
    std::fprintf(stderr, "\n[nc] pp: %zu tok in %.3fs (%.2f tok/s) | tg: %d tok in %.3fs (%.2f tok/s) | VRAM expert hits: %.1f%% (%llu/%llu, promos=%llu)\n",
                 prompt_ids.size(), pp_s, (double)prompt_ids.size() / std::max(pp_s, 1e-9),
                 gen_cnt, tg_s, (double)std::max(0, gen_cnt - 1) / std::max(tg_s, 1e-9),
                 hit_pct, (unsigned long long)(st.vram_expert_hits + st.peer_expert_hits),
                 (unsigned long long)st.total_expert_lookups,
                 (unsigned long long)st.lru_promotions);
    if (st.mtp_steps > 0) {
        std::fprintf(stderr, "[nc] %s: accepted=%llu/%llu (%.1f%%, %.2f tok/step)\n",
                     !opts.dflash2_dir.empty() ? "DFlash2" : "MTP",
                     (unsigned long long)st.mtp_accepted, (unsigned long long)st.mtp_drafted,
                     100.0 * (double)st.mtp_accepted / std::max<double>(1.0, (double)st.mtp_drafted),
                     (double)(st.mtp_accepted + st.mtp_steps) / (double)st.mtp_steps);
    }
    if (st.lookup_steps > 0) {
        std::fprintf(stderr, "[nc] Lookup: accepted=%llu/%llu (%.1f%%, %.2f tok/step)\n",
                     (unsigned long long)st.lookup_accepted, (unsigned long long)st.lookup_drafted,
                     100.0 * (double)st.lookup_accepted / std::max<double>(1.0, (double)st.lookup_drafted),
                     (double)(st.lookup_accepted + st.lookup_steps) / (double)st.lookup_steps);
    }
    if (st.elastic_borrows > 0 || st.elastic_returns > 0) {
        std::fprintf(stderr, "[nc] Elastic VMM: borrowed=%llu chunks, returned=%llu chunks\n",
                     (unsigned long long)st.elastic_borrows, (unsigned long long)st.elastic_returns);
    }
    return 0;
}
