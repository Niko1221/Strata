// engine/src/universal_gguf/universal_main.cpp
// Pure-native Universal Transformer / MoE / QSA / Mamba-2 GGUF Runner CLI & --serve protocol.
// Zero llama.cpp / zero ggml runtime dependencies.

#include "universal_engine.hpp"
#include "strata/spec/julietta_draft.hpp"
#include "universal_config.hpp"
#include "universal_dflash2.hpp"
#include "universal_ple.hpp"
#include "universal_cpu.hpp"
#include "universal_cpu_isa.h"
#if defined(STRATA_HAVE_UNIVERSAL_CUDA)
#include "universal_gpu.hpp"
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <numeric>
#include <random>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#ifndef STRATA_VERSION
#define STRATA_VERSION "0.14.0"
#endif

namespace strata::universal {
namespace {

struct SamplingParams {
    float temp = 0.0f;
    float top_p = 1.0f;
    int top_k = 0;
    float min_p = 0.0f;
    float repeat_penalty = 1.0f;
    int repeat_last_n = 64;
    uint64_t seed = 42;
    std::vector<int32_t> stop_tokens;
};

int32_t sample_logits(std::vector<float>& logits, const SamplingParams& sp,
                      const std::vector<int32_t>& history, std::mt19937_64& rng) {
    const int64_t n = static_cast<int64_t>(logits.size());
    if (n <= 0) return 0;

    // Repetition penalty
    if (sp.repeat_penalty != 1.0f && sp.repeat_last_n > 0 && !history.empty()) {
        const size_t start = (history.size() > static_cast<size_t>(sp.repeat_last_n))
                                 ? (history.size() - static_cast<size_t>(sp.repeat_last_n))
                                 : 0;
        std::set<int32_t> seen(history.begin() + static_cast<ptrdiff_t>(start), history.end());
        for (int32_t id : seen) {
            if (id >= 0 && id < n) {
                float& v = logits[static_cast<size_t>(id)];
                v = (v > 0.0f) ? (v / sp.repeat_penalty) : (v * sp.repeat_penalty);
            }
        }
    }

    // Greedy argmax
    if (sp.temp <= 1e-6f) {
        int32_t best = 0;
        float best_v = logits[0];
        for (int64_t i = 1; i < n; ++i) {
            if (logits[static_cast<size_t>(i)] > best_v) {
                best_v = logits[static_cast<size_t>(i)];
                best = static_cast<int32_t>(i);
            }
        }
        return best;
    }

    // Temperature + top-k + min-p + top-p
    std::vector<std::pair<float, int32_t>> cand(static_cast<size_t>(n));
    const float inv_t = 1.0f / sp.temp;
    for (int64_t i = 0; i < n; ++i) {
        cand[static_cast<size_t>(i)] = {logits[static_cast<size_t>(i)] * inv_t, static_cast<int32_t>(i)};
    }
    int64_t keep = n;
    if (sp.top_k > 0 && sp.top_k < keep) {
        keep = sp.top_k;
        std::partial_sort(cand.begin(), cand.begin() + keep, cand.end(),
                          [](const auto& a, const auto& b) { return a.first > b.first; });
        cand.resize(static_cast<size_t>(keep));
    } else {
        std::sort(cand.begin(), cand.end(),
                  [](const auto& a, const auto& b) { return a.first > b.first; });
    }

    const float mx = cand[0].first;
    double sum = 0.0;
    for (auto& c : cand) {
        c.first = std::exp(c.first - mx);
        sum += c.first;
    }
    const float inv_sum = (sum > 0.0) ? static_cast<float>(1.0 / sum) : 0.0f;
    for (auto& c : cand) c.first *= inv_sum;

    if (sp.min_p > 0.0f) {
        const float thresh = cand[0].first * sp.min_p;
        size_t cut = 1;
        while (cut < cand.size() && cand[cut].first >= thresh) ++cut;
        cand.resize(cut);
    }
    if (sp.top_p > 0.0f && sp.top_p < 1.0f) {
        float cum = 0.0f;
        size_t cut = 0;
        for (; cut < cand.size(); ++cut) {
            cum += cand[cut].first;
            if (cum >= sp.top_p) { ++cut; break; }
        }
        if (cut < 1) cut = 1;
        if (cut < cand.size()) cand.resize(cut);
    }

    double total = 0.0;
    for (const auto& c : cand) total += c.first;
    std::uniform_real_distribution<double> dist(0.0, total);
    double r = dist(rng);
    double acc = 0.0;
    for (const auto& c : cand) {
        acc += c.first;
        if (r <= acc) return c.second;
    }
    return cand.back().second;
}

std::vector<int32_t> parse_csv_ints(const std::string& s) {
    std::vector<int32_t> out;
    size_t i = 0;
    while (i < s.size()) {
        size_t j = s.find(',', i);
        if (j == std::string::npos) j = s.size();
        if (j > i) out.push_back(std::stoi(s.substr(i, j - i)));
        i = j + 1;
    }
    return out;
}

std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (unsigned char c : s) {
        switch (c) {
        case '"':  out += "\\\""; break;
        case '\\': out += "\\\\"; break;
        case '\b': out += "\\b";  break;
        case '\f': out += "\\f";  break;
        case '\n': out += "\\n";  break;
        case '\r': out += "\\r";  break;
        case '\t': out += "\\t";  break;
        default:
            if (c < 0x20) {
                char buf[8];
                std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                out += buf;
            } else {
                out.push_back(static_cast<char>(c));
            }
        }
    }
    return out;
}

int export_tokenizer_from_gguf(const std::string& model_path, const std::string& out_dir) {
    namespace fs = std::filesystem;
    fs::create_directories(out_dir);
    const std::string first_shard = gguf_split_paths(model_path).front();
    std::set<std::string> retain = {
        "tokenizer.ggml.tokens", "tokenizer.ggml.merges", "tokenizer.ggml.token_type"
    };
    GgufFile gf(first_shard, retain, false, 262144);
    const MetaValue* toks = gf.get("tokenizer.ggml.tokens");
    const MetaValue* merges = gf.get("tokenizer.ggml.merges");
    const MetaValue* chat_tpl = gf.get("tokenizer.chat_template");
    const MetaValue* tok_model = gf.get("tokenizer.ggml.model");
    const MetaValue* bos = gf.get("tokenizer.ggml.bos_token_id");
    const MetaValue* eos = gf.get("tokenizer.ggml.eos_token_id");

    if (toks && toks->type == MetaType::ARRAY && !toks->items.empty()) {
        std::ofstream vf(fs::path(out_dir) / "vocab.json", std::ios::binary);
        vf << "{\n";
        for (size_t i = 0; i < toks->items.size(); ++i) {
            vf << "  \"" << json_escape(toks->items[i].s) << "\": " << i
               << (i + 1 < toks->items.size() ? ",\n" : "\n");
        }
        vf << "}\n";
    }
    if (merges && merges->type == MetaType::ARRAY && !merges->items.empty()) {
        std::ofstream mf(fs::path(out_dir) / "merges.txt", std::ios::binary);
        mf << "#version: 0.2\n";
        for (const auto& m : merges->items) mf << m.s << "\n";
    }
    if (chat_tpl && chat_tpl->type == MetaType::STRING && !chat_tpl->s.empty()) {
        std::ofstream cf(fs::path(out_dir) / "chat_template.jinja", std::ios::binary);
        cf << chat_tpl->s;
    }
    {
        std::ofstream tf(fs::path(out_dir) / "tokenizer_config.json", std::ios::binary);
        tf << "{\n";
        tf << "  \"model_type\": \"" << json_escape(tok_model ? tok_model->s : "gpt2") << "\",\n";
        if (bos && bos->is_num()) tf << "  \"bos_token_id\": " << static_cast<int64_t>(bos->u) << ",\n";
        if (eos && eos->is_num()) tf << "  \"eos_token_id\": " << static_cast<int64_t>(eos->u) << ",\n";
        tf << "  \"vocab_size\": " << (toks ? toks->count : 0) << "\n";
        tf << "}\n";
    }
    std::fprintf(stderr, "strata-universal: exported tokenizer metadata to %s\n", out_dir.c_str());
    return 0;
}

class RunnerBackend {
public:
    virtual ~RunnerBackend() = default;
    virtual void reset_state() = 0;
    virtual void forward_token(int32_t token_id, int64_t pos, std::vector<float>& logits_out,
                               int32_t next_token_hint = -1, bool need_logits = true) = 0;
    virtual void set_hidden_dump(const std::string&) {}
    virtual std::string summary() const = 0;
};

class CpuBackend final : public RunnerBackend {
public:
    CpuBackend(const GgufModel& m, const ModelConfig& c, int64_t ctx, int threads)
        : r_(m, c, ctx, threads) {}
    void reset_state() override { r_.reset_state(); }
    void forward_token(int32_t tok, int64_t pos, std::vector<float>& logits, int32_t, bool) override {
        r_.forward_token(tok, pos, logits);
    }
    void attach_ple(std::shared_ptr<PleSidecar> table) { r_.attach_ple(std::move(table)); }
    void set_hidden_dump(const std::string& dir) override { r_.set_hidden_dump_dir(dir); }
    std::string summary() const override { return std::string("CPU (") + strata_cpu_isa_name() + ")"; }
private:
    CpuUniversalRunner r_;
};

#if defined(STRATA_HAVE_UNIVERSAL_CUDA)
class CudaBackend final : public RunnerBackend {
public:
    CudaBackend(const GgufModel& m, const ModelConfig& c, int64_t ctx, const std::vector<int>& gpus, bool optimize_glm54)
        : r_(m, c, ctx, gpus, optimize_glm54) {}
    void reset_state() override { r_.reset_state(); }
    void forward_token(int32_t tok, int64_t pos, std::vector<float>& logits, int32_t next_token_hint, bool need_logits) override {
        r_.forward_token(tok, pos, logits, next_token_hint, need_logits);
    }
    void attach_ple(std::shared_ptr<PleSidecar> ple) { r_.attach_ple(std::move(ple)); }
    std::string summary() const override { return std::string("CUDA 13.5 (") + r_.summary() + ")"; }
private:
    GpuUniversalRunner r_;
};
#endif

void print_usage() {
    std::printf(
        "strata-universal %s — Pure-Native C11 multi-ISA + C++20 + CUDA 13.5 Universal GGUF Runner\n"
        "Supports Dense/MoE Transformers, QSA (Query-Sparse Attention), Mamba-2 (SSD), Hybrid layers,\n"
        "and all 27 GGUF quantization formats including GSQ-RCO mixed I/K-quants, MXFP4, NVFP4, TQ1_0, TQ2_0.\n\n"
        "Usage:\n"
        "  strata-universal --model FILE.gguf [--ctx N] [--gpus N | --device 0,1 | --cpu] [--threads N]\n"
        "                   [--tokens ID,ID,...] [--n MAX_NEW] [--temp T] [--top-p P] [--top-k K]\n"
        "                   [--dump-logits FILE] [--serve] [--info] [--export-tokenizer DIR] [--version]\n",
        STRATA_VERSION);
    std::printf("  --julietta-draft FILE  GLM-5.4 CUDA only, use JTD1 predictions for decode prefetch\n");
}

}  // namespace

static int run_impl(int argc, char** argv, bool optimize_glm54) {
    strata_cpu_isa_init();

    std::string model_path;
    std::string tokens_str;
    std::string dump_logits_path;
    std::string dump_hidden_dir;
    std::string export_tok_dir;
    std::string device_str;
    int64_t ctx_override = 0;
    int64_t max_new = 32;
    int n_gpus = 0;
    int n_threads = 0;
    bool force_cpu = false;
    bool serve_mode = false;
    bool info_only = false;
    std::string drafting_mode;   // dflash2 | mtp | off | auto (accepted; see --draft-model)
    std::string draft_model_path;
    std::string draft_info_path;
    std::string ngram_table_path;
    std::string julietta_path;
    SamplingParams sp;

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&](const char* flag) -> std::string {
            if (i + 1 >= argc) throw std::runtime_error(std::string("missing value for ") + flag);
            return argv[++i];
        };
        if (a == "--version") {
            std::printf("strata-universal %s (cpu-isa=%s"
#if defined(STRATA_HAVE_UNIVERSAL_CUDA)
                        ", cuda=13.5"
#endif
                        ")\n", STRATA_VERSION, strata_cpu_isa_name());
            return 0;
        } else if (a == "--help" || a == "-h") {
            print_usage();
            return 0;
        } else if (a == "--model" || a == "--native" || a == "-m") {
            model_path = next(a.c_str());
        } else if (a == "--ctx" || a == "-c") {
            ctx_override = std::stoll(next(a.c_str()));
        } else if (a == "--tokens") {
            tokens_str = next(a.c_str());
        } else if (a == "--n" || a == "-n") {
            max_new = std::stoll(next(a.c_str()));
        } else if (a == "--dump-logits") {
            dump_logits_path = next(a.c_str());
        } else if (a == "--dump-hidden") {
            dump_hidden_dir = next(a.c_str());
        } else if (a == "--export-tokenizer") {
            export_tok_dir = next(a.c_str());
        } else if (a == "--gpus") {
            const std::string v = next(a.c_str());
            if (v.find(',') != std::string::npos) {
                device_str = v;
            } else {
                n_gpus = std::stoi(v);
            }
        } else if (a == "--device") {
            device_str = next(a.c_str());
        } else if (a == "--threads" || a == "-t") {
            n_threads = std::stoi(next(a.c_str()));
        } else if (a == "--cpu") {
            force_cpu = true;
        } else if (a == "--serve") {
            serve_mode = true;
        } else if (a == "--info") {
            info_only = true;
        } else if (a == "--temp") {
            sp.temp = std::stof(next(a.c_str()));
        } else if (a == "--top-p") {
            sp.top_p = std::stof(next(a.c_str()));
        } else if (a == "--top-k") {
            sp.top_k = std::stoi(next(a.c_str()));
        } else if (a == "--min-p") {
            sp.min_p = std::stof(next(a.c_str()));
        } else if (a == "--repeat-penalty") {
            sp.repeat_penalty = std::stof(next(a.c_str()));
        } else if (a == "--seed") {
            sp.seed = std::stoull(next(a.c_str()));
        } else if (a == "--kv" || a == "--prompt-cache" || a == "--parallel" || a == "--chunk" ||
                   a == "--cache-mb" || a == "--expert-cache" || a == "--ram-keep") {
            // Accepted for compatibility with Strata server launcher flags
            (void)next(a.c_str());
        } else if (a == "--drafting" || a == "--draft") {
            // DFlash2 / MTP drafting choice (dflash2 | mtp | off | auto). The drafter
            // itself is passed with --draft-model (see docs/glm54-engine.md).
            const std::string v = next(a.c_str());
            if (v == "dflash2" || v == "mtp" || v == "off" || v == "auto") {
                drafting_mode = v;
            }
        } else if (a == "--julietta-draft") {
            julietta_path = next(a.c_str());
        } else if (a == "--draft-model") {
            draft_model_path = next(a.c_str());
        } else if (a == "--ngram-table" || a == "--ple" || a == "--engram") {
            // The n-gram (PLE / Engram) table GGUF; default-on when a sibling table exists.
            ngram_table_path = next(a.c_str());
        } else if (a == "--draft-info") {
            draft_info_path = next(a.c_str());
        } else if (a == "--deterministic" || a == "--no-mmap" || a == "--no-spec") {
            // Accepted compatibility switches
        }
    }

    if (model_path.empty()) {
        std::fprintf(stderr, "strata-universal: --model FILE.gguf is required\n");
        return 2;
    }

    try {
        if (!export_tok_dir.empty()) {
            return export_tokenizer_from_gguf(model_path, export_tok_dir);
        }

        GgufModel model = GgufModel::open(model_path);
        ModelConfig cfg = parse_universal_config(model);

        // --draft-info PACK: validate a DF2P drafter pack and print what loaded (no GPU work).
        if (!draft_info_path.empty()) {
            Df2Pack pk;
            std::string perr;
            if (!pk.open(draft_info_path, perr)) {
                std::fprintf(stderr, "strata-universal: drafter pack FAILED: %s\n", perr.c_str());
                return 1;
            }
            int64_t layers = 0, block = 0, heads = 0, kv = 0, hd = 0, inter = 0, vocab = 0, mask = -1, rank = 0, topk = 0;
            pk.cfg_int("layers", layers);
            pk.cfg_int("block", block);
            pk.cfg_int("heads", heads);
            pk.cfg_int("kv_heads", kv);
            pk.cfg_int("head_dim", hd);
            pk.cfg_int("inter", inter);
            pk.cfg_int("vocab", vocab);
            pk.cfg_int("mask_token", mask);
            pk.cfg_int("rank", rank);
            pk.cfg_int("top_k", topk);
            std::fprintf(stderr, "drafter pack OK: %s\n  layers=%lld block=%lld heads=%lld kv=%lld head_dim=%lld "
                                 "inter=%lld vocab=%lld mask=%lld rank=%lld top_k=%lld taps=%s source=%s\n",
                         draft_info_path.c_str(), (long long)layers, (long long)block, (long long)heads,
                         (long long)kv, (long long)hd, (long long)inter, (long long)vocab, (long long)mask,
                         (long long)rank, (long long)topk, pk.cfg_str("taps").c_str(),
                         pk.cfg_str("source", "?").c_str());
            size_t n = 0;
            size_t bytes = 0;
            for (int64_t l = 0; l < layers; ++l) {
                char key[64];
                std::snprintf(key, sizeof key, "layers.%lld.self_attn.q_proj.weight", (long long)l);
                if (const auto* t = pk.tensor(key)) { ++n; bytes += t->bytes; }
            }
            const auto* fc = pk.tensor("fc.weight");
            const auto* sel = pk.tensor("candidate_selector.successor_codebook");
            std::fprintf(stderr, "  layer q_projs found: %zu (%.1f MB), fc %s, selector %s\n",
                         n, double(bytes) / 1e6,
                         fc ? "ok" : "MISSING", sel ? "ok" : "MISSING");
            return 0;
        }

        // n-gram (PLE / Engram) sidecar, default ON when a table is present: explicit
        // --ngram-table wins, else a sibling *engram* / *ple* GGUF (Unsloth's DS-1214
        // Engram tables included) or the model's own per_layer_token_embd tensor.
        std::shared_ptr<PleSidecar> ple;
        {
            std::string ple_err;
            std::string table_path = ngram_table_path;
            if (table_path.empty()) {
                namespace fs = std::filesystem;
                const fs::path mp(model_path);
                const fs::path dir = mp.parent_path();
                std::string found;
                for (const auto& e : fs::directory_iterator(dir.empty() ? fs::path(".") : dir)) {
                    if (!e.is_regular_file()) continue;
                    std::string low = e.path().filename().string();
                    for (auto& ch : low) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
                    if (low.find("engram") == std::string::npos && low.find("per_layer") == std::string::npos) continue;
                    if (low.find(".gguf") == std::string::npos) continue;
                    if (low.rfind("mmproj", 0) == 0) continue;
                    found = e.path().string();
                    break;
                }
                table_path = found;
            }
            if (!table_path.empty()) {
                try {
                    auto tmodel = std::make_shared<GgufModel>(GgufModel::open(table_path));
                    ple = std::make_shared<PleSidecar>();
                    if (ple->open_with_model(*tmodel, model, cfg, ple_err) &&
                        (cfg.is_mla ? ple->fits(cfg.n_embd) : true)) {
                        ple->keep_alive(tmodel);
                        ple->set_end_tokens({cfg.eos_id});
                        std::fprintf(stderr, "strata-universal: ngram table %s (%d heads x %d, %lld rows)\n",
                                     table_path.c_str(), ple->heads(), ple->head_dim(),
                                     (long long)ple->table_rows());
                    } else {
                        if (!ple->fits(cfg.n_embd) && cfg.is_mla) {
                            std::fprintf(stderr, "strata-universal: ngram table %s has width %lld, model needs %lld; "
                                                 "running without the n-gram layer\n",
                                         table_path.c_str(), (long long)ple->inject_width(),
                                         (long long)cfg.n_embd);
                        } else {
                            std::fprintf(stderr, "strata-universal: ngram table %s unusable (%s)\n",
                                         table_path.c_str(), ple_err.c_str());
                        }
                        ple.reset();
                    }
                } catch (const std::exception& e) {
                    std::fprintf(stderr, "strata-universal: ngram table %s failed to open (%s)\n",
                                 table_path.c_str(), e.what());
                    ple.reset();
                }
            }
        }

        int64_t n_attn = 0, n_qsa = 0, n_mamba2 = 0, n_gdn = 0, n_moe = 0;
        for (const auto& ls : cfg.layers) {
            if (ls.mixer == LayerMixer::Attention) ++n_attn;
            else if (ls.mixer == LayerMixer::QSA) ++n_qsa;
            else if (ls.mixer == LayerMixer::Mamba2) ++n_mamba2;
            else if (ls.mixer == LayerMixer::GDN) ++n_gdn;
            if (ls.has_moe) ++n_moe;
        }

        if (info_only) {
            std::printf("arch: %s\nname: %s\nlayers: %lld (attn=%lld qsa=%lld mamba2=%lld gdn=%lld moe=%lld)\n"
                        "n_embd: %lld\nn_head: %lld\nn_head_kv: %lld\nhead_dim: %lld/%lld\nn_ff: %lld\n"
                        "n_vocab: %lld\nn_ctx_train: %lld\nrope_neox: %d\nrope_base: %.1f\n"
                        "cpu_isa: %s\n",
                        cfg.arch.c_str(), cfg.name.c_str(),
                        (long long)cfg.n_layers, (long long)n_attn, (long long)n_qsa,
                        (long long)n_mamba2, (long long)n_gdn, (long long)n_moe,
                        (long long)cfg.n_embd, (long long)cfg.n_head, (long long)cfg.n_head_kv,
                        (long long)cfg.head_dim_k, (long long)cfg.head_dim_v, (long long)cfg.n_ff,
                        (long long)cfg.n_vocab, (long long)cfg.n_ctx_train,
                        cfg.rope_neox ? 1 : 0, cfg.rope_freq_base, strata_cpu_isa_name());
            return 0;
        }

        int64_t ctx = (ctx_override > 0) ? ctx_override : std::min<int64_t>(cfg.n_ctx_train, 8192);
        if (ctx < 16) ctx = 16;

        std::unique_ptr<spec::JuliettaDraft> julietta;
        if (!julietta_path.empty()) {
            if (!optimize_glm54 || !cfg.is_mla || force_cpu)
                throw std::runtime_error("--julietta-draft prefetch requires the GLM-5.4 CUDA runner");
            julietta = std::make_unique<spec::JuliettaDraft>(julietta_path, model.meta(), cfg.n_vocab);
        }
        std::unique_ptr<RunnerBackend> backend;
#if defined(STRATA_HAVE_UNIVERSAL_CUDA)
        if (!force_cpu) {
            std::vector<int> gpu_ids;
            if (!device_str.empty()) {
                for (int32_t d : parse_csv_ints(device_str)) gpu_ids.push_back(d);
            } else if (n_gpus > 0) {
                for (int d = 0; d < n_gpus; ++d) gpu_ids.push_back(d);
            } else {
                gpu_ids.push_back(0);
            }
            try {
                auto cuda_backend = std::make_unique<CudaBackend>(model, cfg, ctx, gpu_ids, optimize_glm54);
                if (ple) cuda_backend->attach_ple(ple);
                backend = std::move(cuda_backend);
            } catch (const std::exception& e) {
                std::fprintf(stderr, "strata-universal: CUDA init failed (%s), falling back to CPU (%s)\n",
                             e.what(), strata_cpu_isa_name());
            }
        }
#endif
        if (!backend) {
            if (julietta) throw std::runtime_error("--julietta-draft requires an active CUDA backend");
            auto cpu = std::make_unique<CpuBackend>(model, cfg, ctx, n_threads);
            if (ple) cpu->attach_ple(ple);
            backend = std::move(cpu);
        }
        if (!dump_hidden_dir.empty()) {
            backend->set_hidden_dump(dump_hidden_dir);
        }

        std::fprintf(stderr, "strata-universal %s: arch=%s layers=%lld (attn=%lld qsa=%lld mamba2=%lld moe=%lld) "
                             "ctx=%lld backend=%s\n",
                     STRATA_VERSION, cfg.arch.c_str(), (long long)cfg.n_layers,
                     (long long)n_attn, (long long)n_qsa, (long long)n_mamba2, (long long)n_moe,
                     (long long)ctx, backend->summary().c_str());
        if (!drafting_mode.empty()) {
            if (cfg.is_mla && drafting_mode == "dflash2" && draft_model_path.empty()) {
                std::fprintf(stderr, "strata-universal: --drafting dflash2 requested; no --draft-model drafter pack given, "
                                     "running undrafted (GLM-5.4 has no published DFlash2 drafter yet)\n");
            } else if (!drafting_mode.empty() && drafting_mode != "off") {
                std::fprintf(stderr, "strata-universal: drafting=%s model=%s\n",
                             drafting_mode.c_str(), draft_model_path.c_str());
            }
        }

        // GLM has a single-token verifier. Use predictions only for SSD prefetch.
        // Sampling and all committed history are determined by the target logits.
        struct HintStats {
            int32_t pending = -1;
            size_t positions = 0, offered = 0, hits = 0;

            void observe(int32_t token) {
                if (pending >= 0) {
                    ++offered;
                    if (pending == token) ++hits;
                }
                pending = -1;
            }
            void report() const {
                std::fprintf(stderr, "julietta: positions=%zu offered=%zu hits=%zu\n", positions, offered, hits);
            }
        };
        auto predict = [&](const std::vector<int32_t>& history, HintStats& stats) {
            if (julietta) {
                ++stats.positions;
                stats.pending = julietta->predict(history.data(), history.size());
            }
            return stats.pending;
        };
        if (serve_mode) {
            std::setvbuf(stdout, nullptr, _IONBF, 0);
            std::printf("READY %lld stop\n", (long long)ctx);
            std::fflush(stdout);

            std::string line;
            while (std::getline(std::cin, line)) {
                while (!line.empty() && (line.back() == '\r' || line.back() == '\n')) line.pop_back();
                if (line.empty()) continue;
                if (line == "QUIT" || line == "EXIT") break;
                if (line == "STOP") continue;
                if (line.rfind("GEN ", 0) != 0) {
                    std::printf("ERR unknown command\n");
                    std::fflush(stdout);
                    continue;
                }

                // Parse: GEN <max_new> [key=value ...] <id,id,...>
                std::istringstream iss(line.substr(4));
                int64_t req_max = 128;
                iss >> req_max;
                SamplingParams rsp;
                rsp.temp = 0.7f;
                rsp.top_p = 0.95f;
                rsp.top_k = 40;
                if (cfg.eos_id >= 0) rsp.stop_tokens.push_back(cfg.eos_id);

                std::string tok, csv_toks;
                while (iss >> tok) {
                    const size_t eq = tok.find('=');
                    if (eq != std::string::npos) {
                        const std::string k = tok.substr(0, eq);
                        const std::string v = tok.substr(eq + 1);
                        if (k == "temp") rsp.temp = std::stof(v);
                        else if (k == "top_p") rsp.top_p = std::stof(v);
                        else if (k == "top_k") rsp.top_k = std::stoi(v);
                        else if (k == "min_p") rsp.min_p = std::stof(v);
                        else if (k == "rep" || k == "repeat_penalty") rsp.repeat_penalty = std::stof(v);
                        else if (k == "seed") rsp.seed = std::stoull(v);
                        else if (k == "stop") {
                            rsp.stop_tokens = parse_csv_ints(v);
                        }
                    } else {
                        csv_toks = tok;
                    }
                }
                std::vector<int32_t> prompt = parse_csv_ints(csv_toks);
                if (prompt.empty()) {
                    std::printf("DONE 0 0 0.0 0.0 length\n");
                    std::fflush(stdout);
                    continue;
                }
                if (static_cast<int64_t>(prompt.size()) >= ctx) {
                    prompt.resize(static_cast<size_t>(ctx - 1));
                }

                backend->reset_state();
                std::vector<float> logits;
                const auto t0 = std::chrono::steady_clock::now();
                for (size_t p = 0; p < prompt.size(); ++p) {
                    backend->forward_token(prompt[p], static_cast<int64_t>(p), logits, p + 1 < prompt.size() ? prompt[p + 1] : -1, p + 1 == prompt.size());
                    if ((p + 1) % 32 == 0 || p + 1 == prompt.size()) {
                        const double ms = std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - t0).count();
                        const double tps = (ms > 0.0) ? (static_cast<double>(p + 1) * 1000.0 / ms) : 0.0;
                        std::printf("PP %zu %zu %.1f %.1f\n", p + 1, prompt.size(), ms, tps);
                        std::fflush(stdout);
                    }
                }
                const auto t1 = std::chrono::steady_clock::now();
                const double prompt_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

                HintStats stats;
                std::mt19937_64 rng(rsp.seed);
                std::vector<int32_t> history = prompt;
                int64_t produced = 0;
                int64_t pos = static_cast<int64_t>(prompt.size());
                std::string finish = "length";

                for (int64_t step = 0; step < req_max && pos < ctx; ++step) {
                    int32_t next_id = sample_logits(logits, rsp, history, rng);
                    if (julietta) stats.observe(next_id);
                    if (std::find(rsp.stop_tokens.begin(), rsp.stop_tokens.end(), next_id) != rsp.stop_tokens.end()) {
                        finish = "stop";
                        break;
                    }
                    std::printf("T %d\n", next_id);
                    std::fflush(stdout);
                    history.push_back(next_id);
                    ++produced;
                    if (step + 1 < req_max && pos + 1 < ctx) {
                        backend->forward_token(next_id, pos, logits, predict(history, stats));
                    }
                    ++pos;
                }
                const double decode_ms = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - t1).count();
                if (julietta) stats.report();
                std::printf("DONE %lld %zu %.1f %.1f %s\n",
                            (long long)produced, prompt.size(), prompt_ms, decode_ms, finish.c_str());
                std::fflush(stdout);
            }
            return 0;
        }

        // Direct token-ID mode (--tokens ... --n ... [--dump-logits FILE])
        std::vector<int32_t> prompt = parse_csv_ints(tokens_str);
        if (prompt.empty()) {
            prompt.push_back((cfg.bos_id >= 0) ? cfg.bos_id : 1);
        }
        backend->reset_state();
        std::vector<float> logits;
        const auto t0 = std::chrono::steady_clock::now();
        for (size_t p = 0; p < prompt.size(); ++p) {
            backend->forward_token(prompt[p], static_cast<int64_t>(p), logits, p + 1 < prompt.size() ? prompt[p + 1] : -1, p + 1 == prompt.size());
        }
        const auto t1 = std::chrono::steady_clock::now();

        if (!dump_logits_path.empty()) {
            std::ofstream lf(dump_logits_path, std::ios::binary);
            if (!lf) {
                std::fprintf(stderr, "strata-universal: cannot open --dump-logits path: %s\n",
                             dump_logits_path.c_str());
                return 1;
            }
            lf.write(reinterpret_cast<const char*>(logits.data()),
                     static_cast<std::streamsize>(logits.size() * sizeof(float)));
            if (!lf) {
                std::fprintf(stderr, "strata-universal: failed writing logits to %s\n",
                             dump_logits_path.c_str());
                return 1;
            }
        }

        HintStats stats;
        std::mt19937_64 rng(sp.seed);
        std::vector<int32_t> history = prompt;
        std::vector<int32_t> generated;
        int64_t pos = static_cast<int64_t>(prompt.size());
        for (int64_t step = 0; step < max_new && pos < ctx; ++step) {
            int32_t next_id = sample_logits(logits, sp, history, rng);
            if (julietta) stats.observe(next_id);
            generated.push_back(next_id);
            history.push_back(next_id);
            if (step + 1 < max_new && pos + 1 < ctx) {
                backend->forward_token(next_id, pos, logits, predict(history, stats));
            }
            ++pos;
        }
        const auto t2 = std::chrono::steady_clock::now();
        const double pp_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        const double dec_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();

        if (julietta) stats.report();
        std::printf("gen:");
        for (int32_t id : generated) std::printf(" %d", id);
        std::printf("\n");
        std::fprintf(stderr, "strata-universal: prompt=%zu (%.1f ms) gen=%zu (%.1f ms)\n",
                     prompt.size(), pp_ms, generated.size(), dec_ms);
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "strata-universal error: %s\n", e.what());
        return 1;
    }
}

int run(int argc, char** argv) {
    return run_impl(argc, argv, false);
}

int run_glm54(int argc, char** argv) {
    return run_impl(argc, argv, true);
}

}  // namespace strata::universal
