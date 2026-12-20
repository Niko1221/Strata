// src/nemochonk/nemochonk_main.cpp - the NemoChonk (GGUF architecture `nemochonk`) reference runner.
//
// The first compute path for the family: forward.hpp's CPU forward, its tensors read from a GGUF and
// dequantized one row at a time (nothing is materialized whole: a 95B file would not fit as f32), and
// a greedy/sampling decode loop.  This is the reference, exactness-first path (like qwen35's q36ref),
// not the performance engine: one token at a time, scalar expert arithmetic.
//
// Modes:
//   --model FILE --tokens IDS[,IDS...] [--n N] [--dump-logits FILE]
//       prints the greedy continuations ("gen: id id ..."); --dump-logits writes the last step's logits.
//   --model FILE --serve [--ctx N]
//       the line protocol serve/server.py drives an engine with (the same one strata-q36 speaks):
//       READY <ctx> stop at start; then GEN <max_new> [key=value ...] <id,id,...> per request,
//       answered with PP <done> <total> <ms> <tok/s> progress, one T <id> per token, and a final
//       DONE <produced> <prompt> <prompt_ms> <decode_ms> <finish> ... line; STOP cancels.
//
// The wide residual, GDP, sparse indexer, latent shortcut MoE and attention are documented in
// forward.hpp.  MTP blocks, vision, session reuse and the batch slots are not implemented yet.

#include "strata/nemochonk/engine.hpp"
#include "strata/nemochonk/placement.hpp"

#ifdef STRATA_HAVE_NEMOCHONK_CUDA
#include "strata/nemochonk/cuda.hpp"
#endif

#include "strata/quant/dequant.hpp"
#include "strata/quant/types.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace strata::nemochonk {
namespace {

using Clock = std::chrono::steady_clock;
double ms_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

/// One GGUF shard's tensors for the forward: rows dequantized on demand into a per-Mat scratch.
class GgufWeights final : public WeightSource {
public:
    explicit GgufWeights(const GgufModel& model) : model_(model) {}

    Mat mat(const std::string& name) const override {
        size_t shard = 0;
        const TensorInfo* t = model_.find(name, &shard);
        if (t == nullptr) return {};
        if (t->shape.empty()) throw std::runtime_error("NemoChonk runner: " + name + " has no dimensions");
        int64_t cols = (int64_t) t->shape[0];
        int64_t rows = 1;
        for (size_t i = 1; i < t->shape.size(); ++i) rows *= (int64_t) t->shape[i];
        const uint8_t* base = model_.shard(shard).tensor_data(*t);
        const uint32_t type = t->type;
        const size_t row_bytes = row_bytes_of(type, cols);
        auto scratch = std::make_shared<std::vector<float>>((size_t) cols);
        Mat m;
        m.rows = rows;
        m.cols = cols;
        // the raw view: a GPU backend reads the row blocks in their GGUF form
        m.raw = base;
        m.raw_type = type;
        m.raw_row_bytes = row_bytes;
        m.row = [base, row_bytes, cols, type, scratch](int64_t r) -> const float* {
            return decode_row(type, base + (size_t) r * row_bytes, cols, scratch->data());
        };
        return m;
    }

    const float* vec(const std::string& name, int64_t n) const override {
        size_t shard = 0;
        const TensorInfo* t = model_.find(name, &shard);
        if (t == nullptr) return nullptr;
        // The real packs pad these vectors with trailing 1s ([3,1,1,1]), so accept any
        // shape whose first dimension is n and whose other dimensions are all 1.
        const bool vector_of_n = !t->shape.empty() && (int64_t) t->shape[0] == n &&
            std::all_of(t->shape.begin() + 1, t->shape.end(), [](int64_t d) { return d == 1; });
        if (!vector_of_n)
            throw std::runtime_error("NemoChonk runner: " + name + " is not a vector of " + std::to_string(n));
        auto it = vecs_.find(name);
        if (it == vecs_.end()) {
            const uint8_t* base = model_.shard(shard).tensor_data(*t);
            std::vector<float> v((size_t) n);
            // a 1-D tensor reads as one row of n values (its blocks cover n)
            decode_row(t->type, base, n, v.data());
            it = vecs_.emplace(name, std::move(v)).first;
        }
        return it->second.data();
    }

private:
    static size_t row_bytes_of(uint32_t type, int64_t cols) {
        if (type == (uint32_t) quant::Type::F32) return (size_t) cols * 4;
        if (type == (uint32_t) quant::Type::F16 || type == (uint32_t) quant::Type::BF16) return (size_t) cols * 2;
        const size_t b = quant::row_bytes((int) type, cols);
        if (b == 0)
            throw std::runtime_error("NemoChonk runner: type " + std::to_string(type) + " is unknown to this build");
        return b;
    }
    static float f16(uint16_t h) {
        const uint32_t s = (uint32_t) (h >> 15) << 31, e = (h >> 10) & 0x1f, m = h & 0x3ff;
        if (e == 0) {
            const float v = std::ldexp((float) m, -24);
            return s ? -v : v;
        }
        const uint32_t f = e == 31 ? (s | 0x7f800000u | (m << 13)) : (s | ((e + 112) << 23) | (m << 13));
        float out;
        std::memcpy(&out, &f, sizeof out);
        return out;
    }
    /// One row of `n` values from `src`, `type`'s encoding, into `dst`.
    static const float* decode_row(uint32_t type, const uint8_t* src, int64_t n, float* dst) {
        if (type == (uint32_t) quant::Type::F32) {
            std::memcpy(dst, src, (size_t) n * sizeof(float));
            return dst;
        }
        if (type == (uint32_t) quant::Type::F16) {
            for (int64_t i = 0; i < n; ++i) {
                uint16_t h;
                std::memcpy(&h, src + 2 * i, 2);
                dst[i] = f16(h);
            }
            return dst;
        }
        if (type == (uint32_t) quant::Type::BF16) {
            for (int64_t i = 0; i < n; ++i) {
                const uint16_t h = (uint16_t) (src[2 * i] | (src[2 * i + 1] << 8));
                const uint32_t f = (uint32_t) h << 16;
                std::memcpy(dst + i, &f, sizeof f);
            }
            return dst;
        }
        if (!quant::can_dequant((quant::Type) type))
            throw std::runtime_error("NemoChonk runner: type " + std::to_string(type) +
                                     " is not dequantized by this build's quant layer");
        if (!quant::dequant_row((quant::Type) type, src, dst, n))
            throw std::runtime_error("NemoChonk runner: a row of type " + std::to_string(type) + " did not dequantize");
        return dst;
    }

    const GgufModel& model_;
    mutable std::map<std::string, std::vector<float>> vecs_;
};

// ---- the sampler (the GEN key=value options serve sends) --------------------------------------
struct Sampler {
    float temperature = 0.0f;   // <= 0: greedy
    float top_p = 1.0f;
    int top_k = 0;
    float min_p = 0.0f;
    float repeat = 1.0f;
    float freq = 0.0f;
    float present = 0.0f;
    int last_n = 64;
    uint64_t seed = 0;

    bool needs_logits() const { return temperature > 0.0f; }

    int64_t pick(std::vector<float> logits, const std::vector<int32_t>& hist, std::mt19937_64& rng) const {
        const int64_t n = (int64_t) logits.size();
        if (repeat != 1.0f || freq != 0.0f || present != 0.0f) {
            const int64_t begin = std::max<int64_t>(0, (int64_t) hist.size() - last_n);
            for (int64_t i = begin; i < (int64_t) hist.size(); ++i) {
                const int32_t t = hist[(size_t) i];
                if (t < 0 || t >= n) continue;
                float& s = logits[(size_t) t];
                if (repeat != 1.0f) s = s < 0 ? s * repeat : s / repeat;
                s -= freq;
                s -= present;
            }
        }
        if (!needs_logits()) {
            int64_t best = 0;
            for (int64_t i = 1; i < n; ++i) if (logits[(size_t) i] > logits[(size_t) best]) best = i;
            return best;
        }
        std::vector<std::pair<float, int64_t>> ord((size_t) n);
        float best = -std::numeric_limits<float>::infinity();
        for (int64_t i = 0; i < n; ++i) {
            ord[(size_t) i] = {logits[(size_t) i], i};
            best = std::max(best, logits[(size_t) i]);
        }
        std::stable_sort(ord.begin(), ord.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
        double sum = 0.0;
        for (auto& o : ord) {
            o.first = std::exp((o.first - best) / temperature);
            sum += o.first;
        }
        const int k = top_k > 0 ? std::min<int>(top_k, (int) n) : (int) n;
        const float top = ord[0].first / (float) sum;
        double cum = 0.0;
        int keep = 0;
        for (int i = 0; i < k; ++i) {
            const float p = ord[(size_t) i].first / (float) sum;
            if (i > 0 && p < min_p * top) break;
            cum += p;
            ++keep;
            if (cum >= top_p) break;
        }
        std::uniform_real_distribution<double> u(0.0, cum);
        double r = u(rng);
        for (int i = 0; i < keep; ++i) {
            r -= ord[(size_t) i].first / (float) sum;
            if (r <= 0.0) return ord[(size_t) i].second;
        }
        return ord[0].second;
    }
};

/// The GEN line's key=value options (serve's Sampling fields); unknown keys are ignored, as q36 does.
Sampler parse_sampler(const std::string& token) {
    Sampler s;
    const size_t eq = token.find('=');
    if (eq == std::string::npos) return s;
    const std::string key = token.substr(0, eq);
    const char* v = token.c_str() + eq + 1;
    if (key == "temperature") s.temperature = std::strtof(v, nullptr);
    else if (key == "top_p") s.top_p = std::strtof(v, nullptr);
    else if (key == "top_k") s.top_k = std::atoi(v);
    else if (key == "min_p") s.min_p = std::strtof(v, nullptr);
    else if (key == "penalty_last_n") s.last_n = std::atoi(v);
    else if (key == "penalty_repeat") s.repeat = std::strtof(v, nullptr);
    else if (key == "penalty_freq") s.freq = std::strtof(v, nullptr);
    else if (key == "penalty_present") s.present = std::strtof(v, nullptr);
    else if (key == "seed") s.seed = std::strtoull(v, nullptr, 10);
    return s;
}

/// The ids after the key=value options: "1,2,3" (q36's parse_ids).
std::vector<int32_t> parse_ids(const char* p) {
    std::vector<int32_t> ids;
    while (*p == ' ') ++p;
    while (*p) {
        char* end = nullptr;
        const long v = std::strtol(p, &end, 10);
        if (end == p) break;
        ids.push_back((int32_t) v);
        p = end;
        if (*p == ',') ++p;
        else break;
    }
    return ids;
}

struct Serve {
    Runner& m;
    int64_t ctx;
    int64_t eos;   // -1: none
    std::atomic<bool> stop{false};
    std::mutex mu;
    std::condition_variable cv;
    std::deque<std::string> lines;
    bool eof = false;

    void emit(int32_t t) {
        std::printf("T %d\n", t);
        std::fflush(stdout);
    }

    void request(const std::string& line) {
        if (line.rfind("GEN ", 0) != 0) {
            std::printf("ERR expected: GEN <max_new> [key=value ...] <id,id,...>\n");
            std::fflush(stdout);
            return;
        }
        const char* p = line.c_str() + 4;
        char* end = nullptr;
        const long long max_new = std::strtoll(p, &end, 10);
        p = end;
        Sampler smp;
        for (;;) {
            while (*p == ' ') ++p;
            const char* st0 = p;
            while (*p && *p != ' ') ++p;
            const std::string tk(st0, (size_t) (p - st0));
            if (tk.empty() || tk.find('=') == std::string::npos) {
                p = st0;
                break;
            }
            const Sampler s = parse_sampler(tk);
            if (tk.rfind("temperature=", 0) == 0) smp.temperature = s.temperature;
            else if (tk.rfind("top_p=", 0) == 0) smp.top_p = s.top_p;
            else if (tk.rfind("top_k=", 0) == 0) smp.top_k = s.top_k;
            else if (tk.rfind("min_p=", 0) == 0) smp.min_p = s.min_p;
            else if (tk.rfind("penalty_last_n=", 0) == 0) smp.last_n = s.last_n;
            else if (tk.rfind("penalty_repeat=", 0) == 0) smp.repeat = s.repeat;
            else if (tk.rfind("penalty_freq=", 0) == 0) smp.freq = s.freq;
            else if (tk.rfind("penalty_present=", 0) == 0) smp.present = s.present;
            else if (tk.rfind("seed=", 0) == 0) smp.seed = s.seed;
            // anything else (cache_scope, ...) is accepted and has no effect yet
        }
        const std::vector<int32_t> ids = parse_ids(p);
        if (max_new < 1 || ids.empty() || (int64_t) ids.size() + max_new > ctx) {
            std::printf("ERR bad request: max_new, the ids, or prompt + max_new exceeds the context (%lld)\n",
                        (long long) ctx);
            std::fflush(stdout);
            return;
        }
        for (int32_t t : ids)
            if (t < 0 || t >= (int32_t) m.config().g.n_vocab) {
                std::printf("ERR a token id is outside the vocabulary\n");
                std::fflush(stdout);
                return;
            }
        stop.store(false);
        m.reset();   // no session reuse yet
        const auto t0 = Clock::now();
        std::vector<float> logits;
        std::string err;
        const bool greedy = smp.temperature <= 0 && smp.repeat == 1 && smp.freq == 0 && smp.present == 0 &&
                            !std::getenv("STRATA_NEMO_FULL_LOGITS");
        int64_t picked = -1;
        auto next = [&](int64_t id) {
            return greedy ? m.step_top1(id, logits, picked, err) : m.step(id, logits, err);
        };
        for (size_t i = 0; i < ids.size(); ++i) {
            if (!(i + 1 == ids.size() ? next(ids[i]) : m.prefill_step(ids[i], logits, err))) {
                std::printf("ERR %s\n", err.c_str());
                std::fflush(stdout);
                return;
            }
            const double ms = ms_since(t0);
            std::printf("PP %lld %lld %.0f %.1f\n", (long long) (i + 1), (long long) ids.size(), ms,
                        ms > 0 ? 1000.0 * (double) (i + 1) / ms : 0.0);
            std::fflush(stdout);
            if (stop.load()) break;
        }
        const double prompt_ms = ms_since(t0);
        if (stop.load()) {
            std::printf("DONE 0 %zu %.1f 0.0 cancel 0 0 0 0 0 0 0 0.0 %zu 0\n", ids.size(), prompt_ms, ids.size());
            std::fflush(stdout);
            return;
        }
        std::mt19937_64 rng(smp.seed);
        std::vector<int32_t> hist(ids.begin(), ids.end());
        long long produced = 0;
        const char* finish = "length";
        const auto d0 = Clock::now();
        for (;;) {
            const int64_t nx = greedy ? picked : smp.pick(logits, hist, rng);
            emit((int32_t) nx);
            ++produced;
            hist.push_back((int32_t) nx);
            if (eos >= 0 && nx == eos) {
                finish = "stop";
                break;
            }
            if (stop.load()) {
                finish = "cancel";
                break;
            }
            if (produced >= max_new) break;
            if (!next(nx)) {
                std::printf("ERR %s\n", err.c_str());
                std::fflush(stdout);
                return;
            }
        }
        std::printf("DONE %lld %zu %.1f %.1f %s 0 0 0 0 0 0 0 0.0 %zu 0\n", produced, ids.size(), prompt_ms,
                    ms_since(d0), finish, ids.size());
        std::fflush(stdout);
    }

    int run() {
        std::printf("READY %lld stop\n", (long long) ctx);
        std::fflush(stdout);
        std::thread reader([&] {
            std::string l;
            while (std::getline(std::cin, l)) {
                if (!l.empty() && l.back() == '\r') l.pop_back();
                if (l == "STOP") {
                    stop.store(true);
                    continue;
                }
                std::lock_guard<std::mutex> lk(mu);
                lines.push_back(l);
                cv.notify_one();
            }
            std::lock_guard<std::mutex> lk(mu);
            eof = true;
            cv.notify_one();
        });
        reader.detach();   // lives as long as the process (q36 detaches too)
        for (;;) {
            std::string line;
            {
                std::unique_lock<std::mutex> lk(mu);
                cv.wait(lk, [&] { return eof || !lines.empty(); });
                if (lines.empty()) return 0;
                line = lines.front();
                lines.pop_front();
            }
            if (line.empty()) continue;
            if (line.rfind("GEN", 0) == 0) request(line);
            else {
                std::printf("ERR expected: GEN <max_new> [key=value ...] <id,id,...>\n");
                std::fflush(stdout);
            }
        }
        return 0;
    }
};

void usage() {
    std::printf("usage: strata --model FILE.gguf --tokens IDS[,IDS...] [--n N] [--dump-logits FILE]\n"
                "       strata --model FILE.gguf --serve [--ctx N]\n"
                "  the NemoChonk (nemochonk) reference path: the prompt's ids run through the model one at a time,\n"
                "  then N tokens (default 0, greedy).  --serve speaks the engine protocol serve/server.py drives:\n"
                "  READY, then GEN <max_new> [key=value ...] <ids> answered with PP / T / DONE (STOP cancels).\n"
                "  --model may name any shard of a split model.\n"
        "  --vram-experts N, --reserve-mib M, --ram-budget M, --nvme-dir DIR place the experts by tier\n"
        "  (VRAM, pinned RAM, RAM, NVMe spill, CPU lane) for the CUDA path; --print-placement shows the table.\n"
        "  --cache-policy lru|adaptive A/B's the eviction policy (LRU is the default; LFU was slower in\n"
        "  the ESPA/LUMI measurements, so adaptive must be measured here); --prefetch reads the next\n"
        "  layer ahead (speculative: ~2% double-miss hits, shares the bandwidth).\n");
}

}  // namespace

int run(int argc, char** argv) {
    std::string model_path, dump;
    std::vector<int64_t> tokens;
    int64_t max_new = 0, ctx_flag = 0;
    bool serve_mode = false;
    int64_t vram_experts = -1, reserve_mib = -1, ram_budget_mib = -1;
    std::vector<std::string> nvme_dirs;
    bool print_placement = false;
    bool adaptive_cache = false, prefetch = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&](const char* what) -> const char* {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "strata: %s needs a value\n", what);
                std::exit(2);
            }
            return argv[++i];
        };
        if (a == "--model" || a == "--native") {
            model_path = next("--model");
        } else if (a == "--tokens") {
            const char* s = next("--tokens");
            tokens.clear();
            while (*s) {
                char* end = nullptr;
                const long long v = std::strtoll(s, &end, 10);
                if (end == s) {
                    std::fprintf(stderr, "strata: --tokens is not a comma-separated id list\n");
                    return 2;
                }
                tokens.push_back((int64_t) v);
                s = *end == ',' ? end + 1 : end;
            }
        } else if (a == "--n") {
            max_new = std::atoll(next("--n"));
        } else if (a == "--ctx") {
            ctx_flag = std::atoll(next("--ctx"));
        } else if (a == "--serve") {
            serve_mode = true;
        } else if (a == "--vram-experts") {
            vram_experts = std::atoll(next("--vram-experts"));
        } else if (a == "--reserve-mib") {
            reserve_mib = std::atoll(next("--reserve-mib"));
        } else if (a == "--ram-budget") {
            ram_budget_mib = std::atoll(next("--ram-budget"));
        } else if (a == "--nvme-dir") {
            nvme_dirs.push_back(next("--nvme-dir"));
        } else if (a == "--print-placement") {
            print_placement = true;
        } else if (a == "--cache-policy") {
            const std::string v = next("--cache-policy");
            if (v == "adaptive") {
                adaptive_cache = true;
            } else if (v != "lru") {
                std::fprintf(stderr, "strata: --cache-policy is lru or adaptive\n");
                return 2;
            }
        } else if (a == "--prefetch") {
            prefetch = true;
        } else if (a == "--dump-logits") {
            dump = next("--dump-logits");
        } else if (a == "--help" || a == "-h") {
            usage();
            return 0;
        } else if (a == "--version" || a == "-V") {
            std::printf("strata %s\n", STRATA_VERSION);
            return 0;
        } else {
            std::fprintf(stderr, "strata: unknown argument %s (--help lists them)\n", a.c_str());
            return 2;
        }
    }
    if (model_path.empty()) {
        std::fprintf(stderr, "strata: --model is required (--help)\n");
        return 2;
    }
    if (!serve_mode && !print_placement && tokens.empty()) {
        std::fprintf(stderr, "strata: --tokens is required: this runner takes token ids, not text\n");
        return 2;
    }
    try {
        const GgufModel model = GgufModel::open(model_path);
        Config cfg;
        std::string err;
        if (!config_from_gguf(model.meta(), cfg, err)) {
            std::fprintf(stderr, "strata: %s\n", err.c_str());
            return 2;
        }
        std::fprintf(stderr,
                     "strata: %s: %lld layers, hidden %lld, %lld attention / %lld GDP mixers, %lld experts "
                     "top-%lld, latent %lld\n",
                     model_family_title(cfg.g.family), (long long) cfg.g.n_layers, (long long) cfg.g.n_embd,
                     (long long) cfg.g.n_qsa_layers(), (long long) cfg.g.n_gdn_layers(), (long long) cfg.g.n_expert,
                     (long long) cfg.top_k, (long long) cfg.g.n_ff_latent);
        int64_t eos = -1, ctx = 0;
        if (const MetaValue* v = model.meta().get("tokenizer.ggml.eos_token_id")) eos = (int64_t) v->u;
        if (const MetaValue* v = model.meta().get("nemochonk.context_length")) ctx = (int64_t) v->u;
        if (ctx_flag > 0) ctx = ctx_flag;
        if (ctx <= 0) ctx = 32768;
        GgufWeights weights(model);
        // The expert placement plan (opt-in): where each expert's weights live this run.
        PlacementBudgets budgets;
        const bool placement_requested = vram_experts >= 0 || reserve_mib >= 0 || ram_budget_mib >= 0 ||
                                         !nvme_dirs.empty() || adaptive_cache || prefetch;
        PlacementPlan plan;
        if (placement_requested || print_placement) {
            std::vector<ExpertFootprint> feet;
            for (int64_t l = 0; l < cfg.g.n_layers; ++l) {
                if (((cfg.g.moe_layer_mask >> l) & 1ull) == 0) continue;
                const Mat up = weights.mat("blk." + std::to_string(l) + ".ffn_up_exps.weight");
                const Mat dn = weights.mat("blk." + std::to_string(l) + ".ffn_down_exps.weight");
                if (!up || !dn) continue;
                const int64_t per_expert = (int64_t) up.raw_row_bytes * cfg.g.n_ff +
                                           (int64_t) dn.raw_row_bytes * cfg.g.n_ff_latent;
                for (int64_t e = 0; e < cfg.g.n_expert; ++e) feet.push_back({l, e, per_expert, 0.0});
            }
            int64_t dev = 0;
            if (const char* d = std::getenv("STRATA_NEMOCHONK_CUDA_DEVICE")) dev = std::atoll(d);
#ifdef STRATA_HAVE_NEMOCHONK_CUDA
            for (const CudaDeviceMemory& dm : cuda_device_memory())
                if (dm.device == dev) {
                    const int64_t reserve = (reserve_mib >= 0 ? reserve_mib : 1024) << 20;
                    budgets.vram_bytes.push_back(std::max<int64_t>(0, dm.free_bytes - reserve));
                    std::fprintf(stderr, "strata: placement for CUDA device %d (%lld MiB free, %lld MiB reserved)\n",
                                 (int) dev, (long long) (dm.free_bytes >> 20), (long long) (reserve >> 20));
                }
#else
            (void) dev;
            std::fprintf(stderr, "strata: the placement flags need the CUDA path; this build streams nothing\n");
#endif
            if (ram_budget_mib >= 0) budgets.ram_pinned_bytes = ram_budget_mib << 20;
            for (const std::string& dir : nvme_dirs) {
                std::error_code ec;
                const auto sp = std::filesystem::space(dir, ec);
                budgets.nvme_bytes.push_back(ec ? 0 : (int64_t) sp.available);
                budgets.nvme_dirs.push_back(dir);
            }
            budgets.cpu_lane_bytes = -1;
            budgets.vram_experts = vram_experts;
            plan = plan_expert_placement(feet, budgets);
            plan.adaptive_cache = adaptive_cache;
            plan.cross_layer_prefetch = prefetch;
            PlacementCostModel cm;
            cm.adaptive_cache = adaptive_cache;
            cm.cross_layer_prefetch = prefetch;
            std::fprintf(stderr, "strata: expert placement (%lld experts):\n%s",
                         (long long) feet.size(), placement_table(plan, cm).c_str());
        }
        if (print_placement) return 0;
        std::unique_ptr<Runner> runner;
#ifdef STRATA_HAVE_NEMOCHONK_CUDA
        if (cuda_requested()) {
            const int64_t need_ctx = serve_mode ? ctx : (int64_t) tokens.size() + max_new + 2;
            runner = make_cuda_model(cfg, weights, need_ctx, err, placement_requested ? &plan : nullptr);
            if (!runner)
                std::fprintf(stderr,
                             "strata: the CUDA path is unavailable, running the CPU reference: %s\n",
                             err.c_str());
        }
#endif
        if (!runner) runner = std::make_unique<Model>(cfg, weights);
        Runner& m = *runner;
        if (serve_mode) {
            Serve s{m, ctx, eos};
            return s.run();
        }
        std::vector<float> logits;
        for (int64_t t : tokens)
            if (!m.step(t, logits, err)) {
                std::fprintf(stderr, "strata: %s\n", err.c_str());
                return 2;
            }
        std::vector<int64_t> gen;
        for (int64_t i = 0; i < max_new; ++i) {
            int64_t best = 0;
            for (int64_t v = 1; v < (int64_t) logits.size(); ++v)
                if (logits[(size_t) v] > logits[(size_t) best]) best = v;
            gen.push_back(best);
            if (i + 1 == max_new && dump.empty()) break;
            if (!m.step(best, logits, err)) {
                std::fprintf(stderr, "strata: %s\n", err.c_str());
                return 2;
            }
        }
        std::printf("gen:");
        for (int64_t t : gen) std::printf(" %lld", (long long) t);
        std::printf("\n");
        if (!dump.empty()) {
            std::ofstream out(dump, std::ios::binary | std::ios::trunc);
            if (!out) {
                std::fprintf(stderr, "strata: cannot write %s\n", dump.c_str());
                return 2;
            }
            out.write((const char*) logits.data(), (std::streamsize) (logits.size() * sizeof(float)));
        }
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "strata: %s\n", e.what());
        return 2;
    }
}

}  // namespace strata::nemochonk
