// src/muse_glimmer/muse_glimmer_main.cpp - the Muse-Glimmer 1.5 30B (GGUF architecture
// `muse-glimmer`) reference runner.
//
// forward.hpp's CPU forward, its tensors read from a GGUF and dequantized one row at a time
// (nothing is materialized whole: a 21 GB file would not fit as f32), and a greedy decode loop.
// This is the reference, exactness-first path, not a performance engine: one token at a time.
//
// Modes:
//   --model FILE --tokens IDS[,IDS...] [--n N] [--dump-logits FILE]
//       prints the greedy continuations ("gen: id id ..."); --dump-logits writes the last step's logits.
//   --model FILE --serve [--ctx N]
//       the line protocol serve/server.py drives an engine with (the same one the NemoChonk runner
//       speaks): READY <ctx> stop at start; then GEN <max_new> [key=value ...] <id,id,...> per request,
//       answered with PP <done> <total> <ms> <tok/s> progress, one T <id> per token, and a final
//       DONE <produced> <prompt> <prompt_ms> <decode_ms> <finish> ... line; STOP cancels.
//
// The sandwich attention block, the 3 sliding : 1 full pattern and the head are documented in
// forward.hpp. CUDA can batch prompt rows. Each GEN starts a fresh KV history.

#include "forward.hpp"
#include "muse_dse1.hpp"
#include "muse_engram.hpp"
#include "direct_read.hpp"
#include "muse_io_guard.hpp"
#include "muse_file_guard.hpp"
#include "muse_expert_overlay.hpp"
#include <cstdlib>
#include "muse_glimmer_cuda.hpp"
#include <filesystem>

#include "strata/quant/dequant.hpp"
#include "strata/quant/types.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fstream>
#include <future>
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

namespace strata::muse_glimmer {
namespace {

/// One GGUF shard's tensors for the forward: rows dequantized on demand into a per-Mat scratch.
class GgufWeights final : public WeightSource {
public:
    explicit GgufWeights(const GgufModel& model, bool direct = false) : model_(model) {
#ifdef _WIN32
        if (direct) {
            direct_ = std::make_shared<DirectRead>();
            std::fprintf(stderr, "Muse direct GGUF load, 4 MiB unbuffered transfer window\n");
        }
#else
        if (direct) throw std::runtime_error("Muse direct GGUF load requires Windows");
#endif
    }

#ifdef _WIN32
    const std::vector<int64_t>& attach_overlay(const core::ModelGeometry& g, const std::string& path,
                                               const MuseFileGuard& files) {
        if (!direct_ || files.shards().size() != 2)
            throw std::runtime_error("Muse expert overlay requires direct reads and both protected files");
        overlay_ = std::make_shared<expert_overlay::Overlay>(
            model_, g, path, files.shards()[0], files.shards()[1], *direct_);
        return overlay_->layers();
    }
#endif
    void finish_upload() {
#ifdef _WIN32
        if (overlay_) overlay_->finish();
        direct_.reset();
#endif
    }
    Mat mat(const std::string& name) const override {
        size_t shard = 0;
        const TensorInfo* t = model_.find(name, &shard);
        if (t == nullptr) return {};
        if (t->shape.empty()) throw std::runtime_error("Muse-Glimmer runner: " + name + " has no dimensions");
        int64_t cols = (int64_t) t->shape[0];
        int64_t rows = 1;
        for (size_t i = 1; i < t->shape.size(); ++i) rows *= (int64_t) t->shape[i];
        const uint32_t type = t->type;
        const size_t row_bytes = row_bytes_of(type, cols);
        Mat m;
        m.rows = rows;
        m.cols = cols;
        // the raw view: a GPU backend reads the row blocks in their GGUF form
        m.raw_type = type;
        m.raw_row_bytes = row_bytes;
#ifdef _WIN32
        if (auto* stack = overlay_ ? overlay_->find(name) : nullptr) {
            if (!direct_) throw std::runtime_error("Muse expert overlay upload is already closed");
            m.raw = overlay_->file().tensor_data(*stack->tensor);
            m.stream_raw = [reader = direct_, overlay = overlay_, stack]
                           (size_t at, size_t count, const Mat::Consume& sink) {
                overlay->upload(*reader, *stack, at, count, sink);
            };
            m.row = [](int64_t) -> const float* {
                throw std::runtime_error("Muse expert overlay requires a checked raw upload");
            };
            return m;
        }
        // Preserve Q8_0 blocks during VRAM uploads and host staging. Both
        // formats use the same guarded shard handle and bounded reader.
        if (direct_ && (type == 12 || type == static_cast<uint32_t>(quant::Type::Q8_0))) {
            const auto& file = model_.shard(shard);
            const auto offset = file.data_start() + t->offset;
            if (rows <= 0 || !row_bytes || offset < file.data_start() || offset > file.file_size() ||
                uint64_t(rows) > (file.file_size() - offset) / row_bytes)
                throw std::runtime_error("Invalid Muse tensor size: " + name);
            m.stream_raw = [reader = direct_, handle = file.native_file(), offset, size = size_t(rows) * row_bytes]
                           (size_t at, size_t count, const Mat::Consume& sink) {
                if (at > size || count > size - at) throw std::runtime_error("Invalid Muse upload range");
                reader->visit(handle, offset + at, count, sink);
            };
        }
#endif
        const uint8_t* base = model_.shard(shard).tensor_data(*t);
        m.raw = base;
        auto scratch = std::make_shared<std::vector<float>>((size_t) cols);
        m.row = [base, row_bytes, cols, type, scratch](int64_t r) -> const float* {
            return decode_row(type, base + (size_t) r * row_bytes, cols, scratch->data());
        };
        return m;
    }

    const float* vec(const std::string& name, int64_t n) const override {
        size_t shard = 0;
        const TensorInfo* t = model_.find(name, &shard);
        if (t == nullptr) return nullptr;
        // The real packs pad these vectors with trailing 1s ([128,1,1,1]), so accept any
        // shape whose first dimension is n and whose other dimensions are all 1.
        const bool vector_of_n = !t->shape.empty() && (int64_t) t->shape[0] == n &&
            std::all_of(t->shape.begin() + 1, t->shape.end(), [](int64_t d) { return d == 1; });
        if (!vector_of_n)
            throw std::runtime_error("Muse-Glimmer runner: " + name + " is not a vector of " + std::to_string(n));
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
            throw std::runtime_error("Muse-Glimmer runner: type " + std::to_string(type) + " is unknown to this build");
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
            throw std::runtime_error("Muse-Glimmer runner: type " + std::to_string(type) +
                                     " is not dequantized by this build's quant layer");
        if (!quant::dequant_row((quant::Type) type, src, dst, n))
            throw std::runtime_error("Muse-Glimmer runner: a row of type " + std::to_string(type) + " did not dequantize");
        return dst;
    }

#ifdef _WIN32
    std::shared_ptr<DirectRead> direct_;
    std::shared_ptr<expert_overlay::Overlay> overlay_;
#endif
    const GgufModel& model_;
    mutable std::map<std::string, std::vector<float>> vecs_;
};

using Clock = std::chrono::steady_clock;
double ms_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

// ---- the sampler (the GEN key=value options serve sends), as the NemoChonk runner has it -------------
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

/// The GEN line's key=value options; unknown keys are ignored, as the NemoChonk runner does.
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

/// The ids after the key=value options: "1,2,3" (the NemoChonk runner's parse_ids).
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

// Advance i to the last consumed prompt token. A successful final group
// produces just one distribution, or just one greedy ID when best is set.
template<class Id>
bool prefill_chunk(Runner& m, const std::vector<Id>& ids, size_t& i, std::vector<float>& scratch,
                   int64_t* best, std::string& err) {
    const auto left = ids.size() - i;
    if (left == 1)
        return best ? m.step_top1(ids[i], scratch, *best, err) : m.step(ids[i], scratch, err);
    if (i == 0 && !m.prepare_prompt(ids.size(), err)) return false;
    const bool finish = left <= Runner::kMaxPrefillRows && m.can_finish_prompt(left);
    const auto n = finish ? left : std::min({Runner::kMaxPrefillRows, m.prefill_width(), left - 1});
    if (n <= 1) return m.prefill_step(ids[i], scratch, err);
    int64_t tokens[Runner::kMaxPrefillRows];
    std::copy_n(ids.data() + i, n, tokens);
    if (!(finish ? m.finish_prompt({tokens, n}, scratch, best, err)
                 : m.prefill_many({tokens, n}, scratch, err))) return false;
    i += n - 1;
    return true;
}

/// The serve loop: the line protocol of engine/src/nemochonk/nemochonk_main.cpp (and what
/// terminal/serve/nemochonk_kind.py documents).  One request at a time on the one backend.
struct Serve {
    Runner& m;
    int64_t ctx;
    int64_t eos;   // -1: none
    std::ofstream* prompt_logits = nullptr;
    int64_t eot = -1;
    const MuseEngram* engram = nullptr;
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
                            !std::getenv("STRATA_MUSE_FULL_LOGITS");
        const char* lookup = std::getenv("STRATA_MUSE_LOOKUP");
        const char* ngram_overlap_env = std::getenv("STRATA_MUSE_NGRAM_OVERLAP");
        const bool ngram_overlap = !ngram_overlap_env || std::strcmp(ngram_overlap_env, "0") != 0;
        MuseNgramCache cache;
        std::future<void> ngram_prewarm;
        struct PrewarmJoin {
            std::future<void>& f;
            ~PrewarmJoin() {
                if (f.valid()) f.wait();
            }
        } prewarm_guard{ngram_prewarm};
        if (ngram_overlap && greedy && ids.size() >= 4 && (!lookup || std::strcmp(lookup, "0") != 0)) {
            ngram_prewarm = std::async(std::launch::async, [&cache, &ids]() {
                cache.prewarm(ids);
            });
        }
        int64_t picked = -1;
        auto next = [&](int64_t id) {
            return greedy ? m.step_top1(id, logits, picked, err) : m.step(id, logits, err);
        };
        for (size_t i = 0; i < ids.size(); ++i) {
            if (!prefill_chunk(m, ids, i, logits, greedy && !prompt_logits ? &picked : nullptr, err)) {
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
        if (prompt_logits) {
            prompt_logits->write((const char*) logits.data(), (std::streamsize)(logits.size() * sizeof(float)));
            prompt_logits->flush();
            if (!*prompt_logits) {
                std::printf("ERR failed to write prompt logits\n");
                std::fflush(stdout);
                return;
            }
        }
        std::mt19937_64 rng(smp.seed);
        std::vector<int32_t> hist(ids.begin(), ids.end());
        long long produced = 0;
        int64_t proposal[Runner::kMaxVerifySpan], predicted[Runner::kMaxVerifySpan];
        size_t pending = 0, verified = 0, calls = 0, returned = 0, attempts = 0;
        const bool neural = greedy && m.has_neural_draft();
        const bool serial = neural && m.serial_verification();
        size_t memory_offers = 0, memory_delivered = 0, extra_tiles = 0;
        size_t candidate = 0, compared = 0, matches = 0, neural_offers = 0, ngrams = 0;
        const bool fallback = neural && (!lookup || std::strcmp(lookup, "0") != 0);
        if (ngram_prewarm.valid()) ngram_prewarm.get();
        const char* finish = "length";
        const auto d0 = Clock::now();
        for (;;) {
            const int64_t nx = picked >= 0 ? picked : smp.pick(logits, hist, rng);
            // Compare against the actual greedy target ID. A mismatch only
            // discards the remaining proposal, never rewinds a streamed KV row.
            if (candidate) {
                ++compared;
                if (nx == proposal[candidate]) {
                    ++matches;
                    if (++candidate == Runner::kMaxVerifyRows) candidate = 0;
                } else candidate = 0;
            }
            emit((int32_t) nx);
            ++produced;
            hist.push_back((int32_t) nx);
            if ((eos >= 0 && nx == eos) || (eot >= 0 && nx == eot)) {
                finish = "stop";
                break;
            }
            if (stop.load()) {
                finish = "cancel";
                break;
            }
            if (produced >= max_new) break;
            if (pending < verified) {
                picked = predicted[pending++];
                continue;
            }
            size_t width = serial ? Runner::kMaxVerifyRows : (greedy ? m.verify_width() : 0);
            bool offered = false, memory_offer = false;
            if (!candidate && width >= 2 && width <= Runner::kMaxVerifyRows &&
                max_new - produced >= (serial ? 1 : 2) &&
                (serial ? width == Runner::kMaxVerifyRows && ctx > m.position()
                        : ctx - m.position() >= (int64_t)width)) {
                if (neural) {
                    ++attempts;
                    if (!m.propose(hist, {proposal,width}, offered, err)) {
                        std::printf("ERR Julietta draft: %s\n", err.c_str());
                        std::fflush(stdout);
                        return;
                    }
                    if (offered) ++neural_offers;
                }
                if (!offered && (!neural || fallback)) {
                    offered = cache.propose(hist, {proposal, width});
                    if (offered) ++ngrams;
                }
                if (!offered && !serial && engram && max_new - produced >= 3) {
                    memory_offer = engram->propose(hist, {proposal, width});
                    offered = memory_offer;
                    if (offered) ++memory_offers;
                }
            }
            if (offered && serial) {
                ++calls;
                candidate = 1;  // proposal[0] is the just-emitted anchor.
            } else if (offered) {
                // Only extend a long exact suffix match. A neural proposal
                // must agree on all eight initial rows before extension.
                if (!memory_offer && (!neural || fallback) && width == Runner::kMaxVerifyRows &&
                    max_new-produced > int64_t(width)) {
                    const size_t tiles = std::min({size_t((max_new-produced-1)/width+1),
                        size_t(ctx-m.position())/width, m.verify_capacity()/width, Runner::kMaxVerifySpan/width});
                    if (tiles > 1) {
                        const size_t pipe_min = [] {
                            const char* v = std::getenv("STRATA_MUSE_PIPELINE_MIN");
                            if (!v || !*v) return size_t(16);
                            const int n = std::atoi(v);
                            return (n >= 3 && n <= 32) ? size_t(n) : size_t(16);
                        }();
                        int64_t longer[Runner::kMaxVerifySpan];
                        if (cache.propose(hist, {longer, tiles*width}, pipe_min) &&
                            std::equal(proposal,proposal+width,longer)) {
                            extra_tiles += tiles - 1;
                            width *= tiles;
                            std::copy_n(longer,width,proposal);
                        }
                    }
                }
                if (!m.verify_history({proposal,width}, {predicted,width}, verified, logits, err) ||
                    !verified || verified > width) {
                    std::printf("ERR history verification: %s\n", err.c_str());
                    std::fflush(stdout);
                    return;
                }
                ++calls;
                // Delivery still observes EOS, EOT, STOP and max_new one ID
                // at a time. A new GEN always resets both KV caches.
                verified = std::min(verified,size_t(max_new-produced));
                returned += verified;
                if (memory_offer) memory_delivered += verified;
                picked = predicted[0];
                pending = 1;
                continue;
            }
            if (!next(nx)) {
                std::printf("ERR %s\n", err.c_str());
                std::fflush(stdout);
                return;
            }
        }
        if (attempts) std::fprintf(stderr, "Muse Julietta draft: %zu attempts, %zu accepted for verification\n",
                                    attempts,neural_offers);
        if (ngrams) std::fprintf(stderr, "Muse n-gram (%s): %zu continuations offered to target verification\n", muse_ngram_backend, ngrams);
        if (memory_offers) std::fprintf(stderr, "Muse Engram reader: %zu batches, %zu target predictions verified\n",
                                        memory_offers, memory_delivered);
        if (serial) std::fprintf(stderr, "Muse Julietta Q8_0 target: %zu checked, %zu matched, %zu rejected\n",
                                 compared, matches, compared - matches);
        if (extra_tiles) std::fprintf(stderr, "Muse pipelined verification: %zu extra eight-row tiles\n", extra_tiles);
        if (calls && !serial) std::fprintf(stderr, "Muse history verification: %zu batches, %zu predictions delivered\n",
                                calls,returned-(verified-pending));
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
        reader.detach();   // lives as long as the process (the NemoChonk runner detaches too)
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
    std::printf("usage: strata-muse-glimmer --model FILE.gguf --tokens IDS[,IDS...] [--n N] [--dump-logits FILE]\n"
                "                          [--device N | --gpus N[,M]] [--list-devices]\n"
                "                          [--qsa-index FILE|auto|off] (default: STRATA_MUSE_QSA_INDEX or adjacent muse.qsa)\n"
                "                          [--vram-budget-mib N] [--reserve-mib N] [--ram-budget-mib N]\n"
                "                          [--nvme-dir DIR] [--print-placement]\n"
                "                          [--expert-overlay PATH.gguf]\n"
                "  the Muse-Glimmer (muse-glimmer) reference path: the prompt's ids run through the model one at a\n"
                "  time, then N tokens (default 0, greedy).  --model may name any shard of a split model.\n"
                "  GPU selectors accept CUDA ordinals or PCI IDs, e.g. --gpus 0000:04:00.0,0000:01:00.0\n"
                "  --device/--gpus N runs on CUDA device N (0 first; a CUDA build only); the default is the CPU\n"
                "  reference.  --list-devices shows the CUDA devices this build sees.\n"
                "  The placement flags (opt-in) spread the weights over VRAM, host RAM and an NVMe spill file:\n"
                "  --vram-budget-mib N caps the weights' VRAM (default: the card's free memory), --reserve-mib N\n"
                "  keeps N MiB free beside them (default 1024), --ram-budget-mib N is the host RAM for the\n"
                "  streamed weights (a quarter pinned, the rest pageable) and --nvme-dir DIR holds the overflow\n"
                "  spill file.  --print-placement prints the decision table and exits without serving.\n"
                "  --expert-overlay reads selected Q8_0 MoE-4 stacks from PATH.gguf on Windows CUDA.\n"
                "  PATH.gguf.sha256 is checked during upload. A placement preview only checks metadata.\n"
                "  --trace-logits writes every teacher-forced row with --tokens, --n 0 and --dump-logits FILE\n"
                "  --julietta-draft FILE proposes greedy tokens in CUDA --serve and verifies them on the target\n"
                "  --julietta-engram FILE adds MGENGR01 proposals to batched greedy CUDA --serve\n"
                "  --engram-corr FILE applies a DSV4.1 DSE1 N-gram + mHC-Q8 GGUF/MGEC0001 corrector before LM head\n"
                "  --dsv41-shard3 FILE overrides the DSV4.1-Flash-1214 Q8_0 Engram shard3 GGUF for --engram-corr\n"
                "  --julietta-layer0 FILE uses a Q4_K top-3 projection or a Q8_0 4/4 ranking in layer 0\n"
                "  --host-map-embedding permits a direct Q4_K token table in pinned Windows RAM when VRAM is short\n"
                "     requires CUDA, direct loading and room in the pinned part of --ram-budget-mib\n"
                "  --vram-only keeps weights and hidden states on GPU after loading, requires P2P for two GPUs\n"
                "  --serve speaks the engine line protocol (READY, then GEN requests answered with PP / T / DONE;\n"
                "  STOP cancels), the same one the NemoChonk runner speaks; --ctx caps its context.\n");
}

}  // namespace

int run(int argc, char** argv) {
    std::string model_path, dump, engram_path, overlay_path;
    std::vector<int64_t> tokens;
    int64_t max_new = 0, device = -1, ctx_flag = 0;
    int second = -1;
    bool serve_mode = false, trace_logits = false;
    PlacementOptions placement;
    const char* local_vram_only = std::getenv("STRATA_MUSE_VRAM_ONLY");
    placement.vram_only = local_vram_only && std::string(local_vram_only) == "1";
    const char* map_embedding = std::getenv("STRATA_MUSE_HOST_MAP_EMBED");
    placement.host_map_embedding = map_embedding && !std::strcmp(map_embedding, "1");
    bool placement_flags = placement.vram_only || placement.host_map_embedding;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&](const char* what) -> const char* {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "strata-muse-glimmer: %s needs a value\n", what);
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
                    std::fprintf(stderr, "strata-muse-glimmer: --tokens is not a comma-separated id list\n");
                    return 2;
                }
                tokens.push_back((int64_t) v);
                s = *end == ',' ? end + 1 : end;
            }
        } else if (a == "--n") {
            max_new = std::atoll(next("--n"));
        } else if (a == "--serve") {
            serve_mode = true;
        } else if (a == "--ctx") {
            ctx_flag = std::atoll(next("--ctx"));
        } else if (a == "--trace-logits") {
            trace_logits = true;
        } else if (a == "--dump-logits") {
            dump = next("--dump-logits");
        } else if (a == "--device" || a == "--gpus" || a == "--gpu") {
            const std::string ids = next("--device");
            const auto comma = ids.find(',');
            auto index = [](const std::string& id) -> int {
#ifdef STRATA_HAVE_MUSE_GLIMMER_CUDA
                if (id.find(':') != std::string::npos) {
                    auto canonical = [](std::string bus) {
                        if (bus.size() == 16 && bus.compare(0, 4, "0000") == 0) bus.erase(0, 4);
                        for (char& c : bus) if (c >= 'A' && c <= 'F') c += 'a' - 'A';
                        return bus;
                    };
                    const std::string wanted = canonical(id);
                    int match = -1;
                    for (const auto& card : cuda_devices()) {
                        if (canonical(card.pci_bus_id) != wanted) continue;
                        if (match >= 0) return -1;  // shared BDF, e.g. MIG
                        match = card.index;
                    }
                    return match;
                }
#endif
                if (id.empty() || id.size() > 6 || id.find_first_not_of("0123456789") != std::string::npos)
                    return -1;
                return std::stoi(id);
            };
            device = index(ids.substr(0, comma));
            second = comma == std::string::npos ? -1 : index(ids.substr(comma + 1));
            if (device < 0 || (comma != std::string::npos && (a != "--gpus" || second < 0 || second == device))) {
                std::fprintf(stderr, "expected --device N or --gpus N,M with distinct CUDA indices or PCI bus IDs\n");
                return 2;
            }
        } else if (a == "--expert-overlay") {
            if (!overlay_path.empty()) {
                std::fprintf(stderr, "--expert-overlay may only be specified once\n");
                return 2;
            }
            overlay_path = next("--expert-overlay");
            if (overlay_path.empty()) return 2;
            placement_flags = true;
        } else if (a == "--julietta-engram") {
            engram_path = next("--julietta-engram");
            if (engram_path.empty()) return 2;
            placement.engram = true;
            placement_flags = true;
        } else if (a == "--engram-corr") {
            placement.engram_corr = next("--engram-corr");
            if (placement.engram_corr.empty()) return 2;
            placement_flags = true;
        } else if (a == "--dsv41-shard3") {
            placement.dsv41_shard3 = next("--dsv41-shard3");
            if (placement.dsv41_shard3.empty()) return 2;
            placement_flags = true;
        } else if (a == "--julietta-draft") {
            placement.julietta_draft = next("--julietta-draft");
            if (placement.julietta_draft.empty()) return 2;
            placement_flags = true;
        } else if (a == "--julietta-layer0") {
            placement.julietta_layer0 = next("--julietta-layer0");
            if (placement.julietta_layer0.empty()) return 2;
            placement_flags = true;
        } else if (a == "--qsa-index") {
            placement.qsa_path = next("--qsa-index");
        } else if (a == "--vram-budget-mib") {
            placement.vram_budget_mib = std::atoll(next("--vram-budget-mib"));
            placement_flags = true;
        } else if (a == "--reserve-mib") {
            placement.reserve_mib = std::atoll(next("--reserve-mib"));
            placement_flags = true;
        } else if (a == "--ram-budget-mib") {
            placement.ram_budget_mib = std::atoll(next("--ram-budget-mib"));
            placement_flags = true;
        } else if (a == "--nvme-dir") {
            placement.nvme_dir = next("--nvme-dir");
            placement_flags = true;
        } else if (a == "--host-map-embedding") {
            placement.host_map_embedding = true;
            placement_flags = true;
        } else if (a == "--vram-only") {
            placement.vram_only = true;
            placement_flags = true;
        } else if (a == "--print-placement") {
            placement.print_placement = true;
            placement_flags = true;
        } else if (a == "--list-devices") {
#ifdef STRATA_HAVE_MUSE_GLIMMER_CUDA
            const std::vector<CudaDevice> devices = cuda_devices();
            for (const CudaDevice& d : devices)
                std::printf("device %d: %s (sm_%d%d) PCI %s\n", d.index, d.name.c_str(), d.compute_major, d.compute_minor, d.pci_bus_id.c_str());
            if (devices.empty()) std::printf("no CUDA device is visible\n");
#else
            std::printf("this build has no CUDA path (the CPU reference only)\n");
#endif
            return 0;
        } else if (a == "--help" || a == "-h") {
            usage();
            return 0;
        } else if (a == "--version" || a == "-V") {
            std::printf("strata-muse-glimmer %s\n", STRATA_VERSION);
            return 0;
        } else {
            std::fprintf(stderr, "strata-muse-glimmer: unknown argument %s (--help lists them)\n", a.c_str());
            return 2;
        }
    }
    if (model_path.empty()) {
        std::fprintf(stderr, "strata-muse-glimmer: --model is required (--help)\n");
        return 2;
    }
    if (trace_logits && (dump.empty() || tokens.empty() || serve_mode || max_new || placement.print_placement)) {
        std::fprintf(stderr, "--trace-logits requires --tokens, --n 0 and --dump-logits FILE\n");
        return 2;
    }
    if (tokens.empty() && !serve_mode && !placement.print_placement) {
        std::fprintf(stderr, "strata-muse-glimmer: --tokens is required: this runner takes token ids, not text\n");
        return 2;
    }
    try {
        if ((placement.engram || !placement.julietta_draft.empty()) &&
            (!serve_mode || device < 0 || placement.print_placement)) {
            std::fprintf(stderr, "--julietta-draft requires CUDA --serve and the all-active target, as does --julietta-engram\n");
            return 2;
        }
        if (!placement.julietta_layer0.empty() && device < 0) {
            std::fprintf(stderr, "--julietta-layer0 requires CUDA execution\n");
            return 2;
        }
        if (device < 0 && !placement.qsa_path.empty() && placement.qsa_path != "off") {
            std::fprintf(stderr, "--qsa-index needs a CUDA device\n");
            return 2;
        }
        if (!overlay_path.empty()) {
#if defined(_WIN32) && defined(STRATA_HAVE_MUSE_GLIMMER_CUDA) && !defined(STRATA_USE_HIP)
            const char* load = std::getenv("STRATA_MUSE_DIRECT_LOAD");
            if ((device < 0 && !placement.print_placement) || (load && !std::strcmp(load, "0")) ||
                _wcsicmp(std::filesystem::path(overlay_path).extension().c_str(), L".gguf")) {
                std::fprintf(stderr, "--expert-overlay requires a .gguf file, direct loading and CUDA\n");
                return 2;
            }
#else
            std::fprintf(stderr, "--expert-overlay requires Windows CUDA\n");
            return 2;
#endif
        }
        if (placement.host_map_embedding) {
#if defined(_WIN32) && defined(STRATA_HAVE_MUSE_GLIMMER_CUDA) && !defined(STRATA_USE_HIP)
            const char* direct_load = std::getenv("STRATA_MUSE_DIRECT_LOAD");
            if (device < 0 || placement.vram_only || (direct_load && !std::strcmp(direct_load, "0"))) {
                std::fprintf(stderr, "--host-map-embedding needs an explicit CUDA device and direct load, excludes --vram-only\n");
                return 2;
            }
#else
            std::fprintf(stderr, "--host-map-embedding requires Windows CUDA\n");
            return 2;
#endif
        }
        if (placement.vram_only) {
            if (device < 0 || placement.ram_budget_mib > 0 || !placement.nvme_dir.empty()) {
                std::fprintf(stderr, "--vram-only requires CUDA without host staging or NVMe spill\n");
                return 2;
            }
            placement.ram_budget_mib = 0;
        }
#ifdef _WIN32
        MuseIoGuard io_guard;
        if (!io_guard) return 75;
        MuseFileGuard files, overlay_files;
        const auto paths = strata::gguf_split_paths(model_path);
        for (const auto& shard : paths) {
            if (!files.protect(shard)) {
                std::fprintf(stderr, "Muse I/O busy or inaccessible (Windows %lu). Request skipped.\n", GetLastError());
                return 75;
            }
        }
        const GgufModel model(paths, files.shards());
#else
        const GgufModel model = GgufModel::open(model_path);
#endif
        Config cfg;
        std::string err;
        if (!config_from_gguf(model.meta(), cfg, err)) {
            std::fprintf(stderr, "strata-muse-glimmer: %s\n", err.c_str());
            return 2;
        }
        std::fprintf(stderr,
                     "strata-muse-glimmer: %s: %lld layers, hidden %lld, %lld Q / %lld KV heads x %lld, FFN %lld, "
                     "window %lld (%lld full layers), vocab %lld\n",
                     model_family_title(cfg.g.family), (long long) cfg.g.n_layers, (long long) cfg.g.n_embd,
                     (long long) cfg.g.n_head, (long long) cfg.g.n_head_kv, (long long) cfg.g.head_dim,
                     (long long) cfg.g.n_ff, (long long) cfg.sliding_window, (long long) cfg.g.n_qsa_layers(),
                     (long long) cfg.g.n_vocab);
        MuseEngram memory;
        if (placement.engram) memory = MuseEngram::read(engram_path, cfg.g.n_vocab);
        if ((placement.engram || !placement.julietta_draft.empty()) && !placement.julietta_layer0.empty() &&
            cfg.g.n_ff != 4992) {
            std::fprintf(stderr, "Julietta draft and router together require the all-active Q8_0 target\n");
            return 2;
        }
        bool direct = false;
#ifdef _WIN32
        const char* choice = std::getenv("STRATA_MUSE_DIRECT_LOAD");
        direct = (device >= 0 || !overlay_path.empty()) && (!choice || std::strcmp(choice, "0") != 0);
        // The unpadded Q8_0 MoE-4 has a partial 256-value tile. Avoid
        // unbudgeted resident uploads and buffered weight reads on Windows.
        if (device >= 0 && cfg.g.n_expert == 4 && cfg.g.n_expert_used == 4 && cfg.g.n_ff % 256 != 0) {
            const TensorInfo* down = model.find("blk.0.ffn_down_exps.weight");
            if (down && down->type == static_cast<uint32_t>(quant::Type::Q8_0)) {
                if (!direct) {
                    std::fprintf(stderr, "Muse Q8_0 MoE-4 requires direct CUDA uploads on Windows\n");
                    return 2;
                }
                placement_flags = true;
            }
        }
#endif
        GgufWeights weights(model, direct);
#ifdef _WIN32
        if (!overlay_path.empty()) {
            if (!overlay_files.protect(overlay_path) || !overlay_files.protect(overlay_path + ".sha256")) {
                const DWORD error = GetLastError();
                std::fprintf(stderr, "Muse expert overlay or .sha256 busy or inaccessible (Windows %lu)\n", error);
                return error == ERROR_FILE_NOT_FOUND || error == ERROR_PATH_NOT_FOUND ? 2 : 75;
            }
            placement.overlay_layers = weights.attach_overlay(cfg.g, overlay_path, overlay_files);
            std::fprintf(stderr, "Muse expert overlay: %zu layers, %s\n", placement.overlay_layers.size(),
                         placement.print_placement ? "preview only, payload unchecked" : "checking during upload");
        }
#endif
        if (second >= 0 && placement.print_placement) {
            std::fprintf(stderr, "--print-placement requires a single device\n");
            return 2;
        }
        if (device >= 0 || placement.print_placement) {
            if (placement.qsa_path.empty() && cfg.g.n_layers == 52 && cfg.g.n_embd == 6656) {
                const char* index = std::getenv("STRATA_MUSE_QSA_INDEX");
                if (index && *index) placement.qsa_path = index;
            }
            if (placement.qsa_path == "auto") placement.qsa_path.clear();
            if (placement.qsa_path.empty()) {
                const auto sidecar = std::filesystem::path(model_path).parent_path() / "muse.qsa";
                if (std::filesystem::is_regular_file(sidecar)) placement.qsa_path = sidecar.string();
            }
            if (placement.qsa_path == "off") placement.qsa_path.clear();
        }
        if (placement.print_placement) {
#ifdef STRATA_HAVE_MUSE_GLIMMER_CUDA
            std::string terr;
            const std::string table = placement_table_for(cfg, weights, (int) (device >= 0 ? device : 0), placement, terr);
            if (table.empty()) {
                std::fprintf(stderr, "strata-muse-glimmer: %s\n", terr.c_str());
                return 2;
            }
            std::printf("%s", table.c_str());
            return 0;
#else
            std::printf("this build has no CUDA path: nothing is placed (the CPU reference keeps the model in RAM)\n");
            return 0;
#endif
        }
        std::unique_ptr<Runner> backend;
        if (device >= 0) {
#ifdef STRATA_HAVE_MUSE_GLIMMER_CUDA
            if (!placement.qsa_path.empty()) placement_flags = true;
            backend = make_cuda_model(cfg, weights, (int) device, err, placement_flags ? &placement : nullptr, second);
            if (!backend) {
                std::fprintf(stderr, "strata-muse-glimmer: CUDA device %lld is not usable: %s\n",
                             (long long) device, err.c_str());
                return 2;
            }
            if (second < 0)
                std::fprintf(stderr, "strata-muse-glimmer: running on CUDA device %lld\n", (long long) device);
#else
            std::fprintf(stderr, "strata-muse-glimmer: --device needs a CUDA build; this build has the CPU reference only\n");
            return 2;
#endif
        } else {
            backend = std::make_unique<Model>(cfg, weights);
        }
        weights.finish_upload();
        Runner& m = *backend;
        if (serve_mode) {
            int64_t ctx = ctx_flag;
            if (ctx <= 0) {
                if (const MetaValue* v = model.meta().get("muse-glimmer.context_length")) ctx = (int64_t) v->u;
            }
            if (ctx <= 0) ctx = 32768;
            int64_t eos = -1;
            if (const MetaValue* v = model.meta().get("tokenizer.ggml.eos_token_id")) eos = (int64_t) v->u;
            std::ofstream prompt_logits;
            if (!dump.empty()) {
                prompt_logits.open(dump, std::ios::binary | std::ios::trunc);
                if (!prompt_logits) {
                    std::fprintf(stderr, "cannot open prompt logits output\n");
                    return 2;
                }
            }
            Serve s{m, ctx, eos, dump.empty() ? nullptr : &prompt_logits};
            if (placement.engram) {
                if (!m.verify_width() || m.serial_verification())
                    throw std::runtime_error("Muse Engram requires the batched verifier");
                s.engram = &memory;
                std::fprintf(stderr, "Muse Engram MGENGR01: %zu keys, verified greedy only\n", memory.size());
            }
            if (const MetaValue* v = model.meta().get("tokenizer.ggml.eot_token_id")) s.eot = (int64_t) v->u;
            return s.run();
        }
        std::vector<float> logits;
        if (trace_logits) {
            // One causal pass for independent oracle comparisons. Keep the
            // last-row-only --dump-logits protocol unchanged in all other modes.
            std::ofstream out(dump, std::ios::binary | std::ios::trunc);
            out.exceptions(std::ios::failbit | std::ios::badbit);
            for (int64_t t : tokens) {
                if (!m.step(t, logits, err)) throw std::runtime_error(err);
                if (logits.size() != (size_t) cfg.g.n_vocab)
                    throw std::runtime_error("incomplete teacher-forced logits");
                out.write(reinterpret_cast<const char*>(logits.data()),
                          (std::streamsize)(logits.size()*sizeof(float)));
            }
            out.close();
            std::printf("trace: %zu rows\n", tokens.size());
            return 0;
        }
        // Match --serve's unpenalized greedy path. A requested final dump
        // still performs a full step *after* the last generated token.
        const char* compact = std::getenv("STRATA_MUSE_CLI_TOP1");
        const bool ids_only = device >= 0 && max_new > 0 && compact && !std::strcmp(compact, "1") &&
                              !std::getenv("STRATA_MUSE_FULL_LOGITS");
        int64_t picked = -1;
        for (size_t i = 0; i < tokens.size(); ++i)
            if (!prefill_chunk(m, tokens, i, logits, ids_only ? &picked : nullptr, err)) {
                std::fprintf(stderr, "strata-muse-glimmer: %s\n", err.c_str());
                return 2;
            }
        std::vector<int64_t> gen;
        for (int64_t i = 0; i < max_new; ++i) {
            int64_t best = ids_only ? picked : 0;
            if (!ids_only)
                for (int64_t v = 1; v < (int64_t) logits.size(); ++v)
                    if (logits[(size_t) v] > logits[(size_t) best]) best = v;
            gen.push_back(best);
            if (i + 1 == max_new && dump.empty()) break;
            if (!(ids_only && i + 1 < max_new ? m.step_top1(best, logits, picked, err)
                                              : m.step(best, logits, err))) {
                std::fprintf(stderr, "strata-muse-glimmer: %s\n", err.c_str());
                return 2;
            }
        }
        std::printf("gen:");
        for (int64_t t : gen) std::printf(" %lld", (long long) t);
        std::printf("\n");
        if (!dump.empty()) {
            std::ofstream out(dump, std::ios::binary | std::ios::trunc);
            if (!out) {
                std::fprintf(stderr, "strata-muse-glimmer: cannot write %s\n", dump.c_str());
                return 2;
            }
            out.write((const char*) logits.data(), (std::streamsize) (logits.size() * sizeof(float)));
            out.close();
            if (!out) throw std::runtime_error("failed to write logits");
        }
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "strata-muse-glimmer: %s\n", e.what());
        return 2;
    }
}

}  // namespace strata::muse_glimmer
