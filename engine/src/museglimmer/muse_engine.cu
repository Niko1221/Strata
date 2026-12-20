// src/museglimmer/muse_engine.cu - the Muse Glimmer 30B / 1.5-30B serve engine (strata-muse): the load and the
// exactness-checked one-token forward of muse_impl.cuh, one request at a time on the server's line protocol
// (GEN in; PP / T / DONE / ERR out, READY at start).  The K / V caches are half width, the longest common prefix of
// the previous conversation is kept (no re-prefill for the turn that follows it).  See src/museglimmer/muse_ref.cu
// for how the forward was checked against llama.cpp.
#include "strata/museglimmer/engine.hpp"

#include "muse_sampling.hpp"

#ifdef __HIPCC__
#define STRATA_MUSE_DFLASH
#include <memory>
#endif
#include "muse_impl.cuh"
#include "muse_prefix.hpp"

#include <atomic>
#include <filesystem>
#include <fstream>
#include <condition_variable>
#include <deque>
#include <iostream>
#include <mutex>
#include <random>
#include <thread>

namespace strata::museglimmer {
namespace {

/// Read stdin on its own thread so STOP can interrupt a prefill or a decode.
class Lines {
public:
    static std::shared_ptr<Lines> start() {
        auto lines = std::make_shared<Lines>();
        std::thread([lines] { lines->read(); }).detach();
        return lines;
    }
    bool next(std::string& out) {
        std::unique_lock<std::mutex> lk(m_);
        cv_.wait(lk, [this] { return !q_.empty() || eof_; });
        if (q_.empty()) return false;
        out = std::move(q_.front());
        q_.pop_front();
        return true;
    }
    bool eof() {
        std::lock_guard<std::mutex> lk(m_);
        return eof_;
    }
    /// STOP / QUIT without consuming a queued request (the engine runs one request at a time).
    bool poll_control(std::string& out) {
        std::lock_guard<std::mutex> lk(m_);
        if (q_.empty()) return false;
        if (q_.front() != "STOP" && q_.front() != "QUIT") return false;
        out = std::move(q_.front());
        q_.pop_front();
        return true;
    }

private:
    void read() {
        std::string line;
        while (std::getline(std::cin, line)) {
            while (!line.empty() && (line.back() == '\r' || line.back() == '\n')) line.pop_back();
            {
                std::lock_guard<std::mutex> lk(m_);
                q_.push_back(line);
            }
            cv_.notify_one();
            // The peer may wait for our exit with its end of stdin still open.
            // A detached reader blocked in getline can deadlock stdio teardown.
            if (line == "QUIT") return;
        }
        eof_ = true;
        cv_.notify_all();
    }
    std::mutex m_;
    std::condition_variable cv_;
    std::deque<std::string> q_;
    std::atomic<bool> eof_{false};
};

double ms_since(const std::chrono::steady_clock::time_point& t) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count();
}

/// A JSON string literal, escaped (tokens carry quotes, backslashes and control bytes).
std::string json_str(const std::string& s) {
    std::string o = "\"";
    for (const unsigned char c : s) {
        switch (c) {
        case '"': o += "\\\""; break;
        case '\\': o += "\\\\"; break;
        case '\n': o += "\\n"; break;
        case '\r': o += "\\r"; break;
        case '\t': o += "\\t"; break;
        default:
            if (c < 0x20) {
                char b[8];
                std::snprintf(b, sizeof b, "\\u%04x", c);
                o += b;
            } else {
                o += (char) c;
            }
        }
    }
    return o + "\"";
}

bool write_file(const std::string& path, const std::string& body, std::string& err) {
    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) {
        err = "cannot write " + path;
        return false;
    }
    const bool ok = std::fwrite(body.data(), 1, body.size(), f) == body.size();
    std::fclose(f);
    if (!ok) err = "short write to " + path;
    return ok;
}

/// The tokenizer facts of the pack's metadata, read whole (the shared GGUF reader samples big string arrays).
struct TokMeta {
    std::string pre, tmpl;
    std::vector<std::string> tokens, merges;
    std::vector<int64_t> types;
    int64_t bos = -1, eos = -1;
};

/// A forward-only reader over a GGUF file's metadata header.
struct Cur {
    FILE* f;
    bool bad = false;
    template <class T> T rd() {
        T v{};
        if (std::fread(&v, 1, sizeof v, f) != sizeof v) bad = true;
        return v;
    }
    std::string str() {
        const uint64_t n = rd<uint64_t>();
        if (bad || n > (1u << 26)) {
            bad = true;
            return {};
        }
        std::string s((size_t) n, '\0');
        if (n && std::fread(&s[0], 1, (size_t) n, f) != n) bad = true;
        return s;
    }
    void skip(uint64_t n) {                                   // 64-bit seek: a GGUF past 2 GiB does not fit a 32-bit long
#ifdef _WIN32
        if (_fseeki64(f, (long long) n, SEEK_CUR) != 0) bad = true;
#else
        if (::fseeko(f, (off_t) n, SEEK_CUR) != 0) bad = true;
#endif
    }
};

bool read_tokenizer_meta(const std::string& path, TokMeta& t, std::string& err) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) {
        err = "cannot open " + path;
        return false;
    }
    Cur c{f};
    char magic[4];
    if (std::fread(magic, 1, 4, f) != 4 || std::memcmp(magic, "GGUF", 4) != 0) {
        std::fclose(f);
        err = path + " is not a GGUF file";
        return false;
    }
    (void) c.rd<uint32_t>();
    (void) c.rd<uint64_t>();
    const uint64_t nkv = c.rd<uint64_t>();
    auto value_size = [](uint32_t ty) -> uint64_t {
        switch (ty) {
        case 0: case 1: case 7: return 1;
        case 2: case 3: return 2;
        case 4: case 5: case 6: return 4;
        case 10: case 11: case 12: return 8;
        default: return 0;   // string / array: walked, not skipped
        }
    };
    for (uint64_t i = 0; i < nkv && !c.bad; ++i) {
        const std::string k = c.str();
        const uint32_t ty = c.rd<uint32_t>();
        if (ty == 9) {
            const uint32_t et = c.rd<uint32_t>();
            const uint64_t n = c.rd<uint64_t>();
            const bool want_tok = k == "tokenizer.ggml.tokens", want_mrg = k == "tokenizer.ggml.merges",
                       want_ty = k == "tokenizer.ggml.token_type";
            if (want_tok || want_mrg) {
                for (uint64_t j = 0; j < n && !c.bad; ++j) {
                    std::string s = c.str();
                    if (want_tok) t.tokens.push_back(std::move(s));
                    else t.merges.push_back(std::move(s));
                }
            } else if (want_ty) {
                for (uint64_t j = 0; j < n && !c.bad; ++j) t.types.push_back((int64_t) c.rd<uint32_t>());
            } else if (et == 8) {
                for (uint64_t j = 0; j < n && !c.bad; ++j) (void) c.str();
            } else {
                c.skip(n * value_size(et));
            }
        } else if (ty == 8) {
            std::string s = c.str();
            if (k == "tokenizer.ggml.pre") t.pre = std::move(s);
            else if (k == "tokenizer.chat_template") t.tmpl = std::move(s);
        } else if (ty == 4 || ty == 5 || ty == 10 || ty == 11) {
            const int64_t v = (ty == 4) ? (int64_t) c.rd<uint32_t>() : ty == 5 ? (int64_t) c.rd<int32_t>()
                               : ty == 10                       ? (int64_t) c.rd<uint64_t>()
                                                                : c.rd<int64_t>();
            if (k == "tokenizer.ggml.bos_token_id") t.bos = v;
            else if (k == "tokenizer.ggml.eos_token_id") t.eos = v;
        } else if (value_size(ty)) {
            c.skip(value_size(ty));
        } else {
            err = "unsupported metadata value type for " + k;
            std::fclose(f);
            return false;
        }
    }
    std::fclose(f);
    if (c.bad) {
        err = "truncated metadata in " + path;
        return false;
    }
    return true;
}

/// `--export-tokenizer MODEL.gguf DIR`: the pack's own tokenizer metadata as serve reads it (vocab.json, merges.txt,
/// token_type.json, tokenizer.json, chat_template.jinja).
int export_tokenizer(const std::string& path, const std::string& dir) {
    std::string err;
    TokMeta t;
    if (!read_tokenizer_meta(path, t, err) || t.tokens.empty()) {
        std::fprintf(stderr, "strata-muse: %s\n", (err.empty() ? "no tokenizer.ggml.tokens" : err).c_str());
        return 1;
    }
    std::string vocab = "{", types = "[";
    for (size_t i = 0; i < t.tokens.size(); ++i) {
        if (i) vocab += ',';
        vocab += json_str(t.tokens[i]) + ":" + std::to_string(i);
    }
    vocab += "}";
    for (size_t i = 0; i < t.types.size(); ++i) types += (i ? "," : "") + std::to_string(t.types[i]);
    types += "]";
    std::string merges;
    for (const std::string& m : t.merges) merges += m + "\n";
    const std::string cfg = "{\n \"model\": \"gpt2\",\n \"pre\": " + json_str(t.pre.empty() ? "gpt2" : t.pre) +
                            ",\n \"vocab_size\": " + std::to_string(t.tokens.size()) +
                            ",\n \"n_merges\": " + std::to_string(t.merges.size()) +
                            ",\n \"special_ids\": {" +
                            (t.bos >= 0 ? "\"bos\":" + std::to_string(t.bos) : "") +
                            (t.bos >= 0 && t.eos >= 0 ? "," : "") +
                            (t.eos >= 0 ? "\"eos\":" + std::to_string(t.eos) : "") +
                            "},\n \"add_bos_token\": false,\n \"source\": " +
                            json_str("Muse Glimmer GGUF metadata") + "\n}\n";
    std::error_code ec;
    if (std::filesystem::exists(dir + "/vocab.json", ec)) {   // never over a tokenizer that is already there (the start only exports a missing one)
        std::printf("%s already has a tokenizer; nothing written\n", dir.c_str());
        return 0;
    }
    std::filesystem::create_directories(dir, ec);
    if (!write_file(dir + "/vocab.json", vocab, err) || !write_file(dir + "/merges.txt", merges, err) ||
        !write_file(dir + "/token_type.json", types, err) || !write_file(dir + "/tokenizer.json", cfg, err) ||
        (!t.tmpl.empty() && !write_file(dir + "/chat_template.jinja", t.tmpl, err))) {
        std::fprintf(stderr, "strata-muse: %s\n", err.c_str());
        return 1;
    }
    std::printf("wrote %s: vocab %zu, merges %zu, token types %zu, template %zu bytes\n", dir.c_str(),
                t.tokens.size(), t.merges.size(), t.types.size(), t.tmpl.size());
    return 0;
}

struct Request {
    int max_new = 1;
    Sampling smp;
    std::string images;
    bool ignore_eos = false, cache_prompt = true;
    std::vector<int32_t> ids;
};

/// `GEN <max_new> [key=value ...] <id,id,...>`: the ids are the last field; the keys in between are the server's
/// sampling settings.  A key this engine does not have is ignored, so a server with more knobs does not lose the request.
bool parse_gen(const std::string& line, Request& r, std::string& err) {
    std::vector<std::string> f;
    for (std::size_t i = 0; i < line.size();) {
        while (i < line.size() && line[i] == ' ') ++i;
        const std::size_t s = i;
        while (i < line.size() && line[i] != ' ') ++i;
        if (i > s) f.emplace_back(line.substr(s, i - s));
    }
    if (f.size() < 3) { err = "GEN needs a token count and ids"; return false; }
    if (f.front() == "GENI") {
        if (f.size() < 4) { err = "GENI needs an embeddings file"; return false; }
        r.images = f[f.size()-2];
        f.erase(f.end()-2);
    }
    r.max_new = std::atoi(f[1].c_str());
    if (r.max_new < 1) { err = "GEN max_new must be at least 1"; return false; }
    bool penalties = false;
    for (std::size_t i = 2; i + 1 < f.size(); ++i) {
        const std::size_t eq = f[i].find('=');
        if (eq == std::string::npos) continue;
        const std::string k = f[i].substr(0, eq), v = f[i].substr(eq + 1);
        if (k == "temperature") r.smp.temperature = (float) std::atof(v.c_str());
        else if (k == "top_p") r.smp.top_p = (float) std::atof(v.c_str());
        else if (k == "top_k") r.smp.top_k = std::atoi(v.c_str());
        else if (k == "min_p") r.smp.min_p = (float) std::atof(v.c_str());
        else if (k == "penalty_repeat" || k == "repeat_penalty") { r.smp.repeat = (float) std::atof(v.c_str()); penalties = true; }
        else if (k == "penalty_freq" || k == "frequency_penalty") { r.smp.freq = (float) std::atof(v.c_str()); penalties = true; }
        else if (k == "penalty_present" || k == "presence_penalty") { r.smp.present = (float) std::atof(v.c_str()); penalties = true; }
        else if (k == "penalty_last_n") r.smp.last_n = std::atoi(v.c_str());
        else if (k == "ignore_eos") r.ignore_eos = v == "1";
        else if (k == "cache_prompt") r.cache_prompt = v != "0";
        else if (k == "seed") r.smp.seed = std::strtoull(v.c_str(), nullptr, 10);
    }
    if (penalties && r.smp.last_n == 0) r.smp.last_n = 64;   // a penalty with no window counts over nothing
    r.ids.clear();
    const std::string& last = f.back();
    for (std::size_t i = 0; i < last.size();) {
        const std::size_t c = last.find(',', i);
        const std::string t = last.substr(i, c == std::string::npos ? std::string::npos : c - i);
        if (!t.empty()) {
            const long v = std::strtol(t.c_str(), nullptr, 10);
            if (v < 0 || v > 0x7fffffff) { err = "GEN has a token id outside the int32 range"; return false; }
            r.ids.push_back((std::int32_t) v);
        }
        if (c == std::string::npos) break;
        i = c + 1;
    }
    if (r.ids.empty()) { err = "GEN had no ids"; return false; }
    if (r.smp.top_p <= 0.0f) r.smp.top_p = 1.0f;
    return true;
}

// Only GENI interprets the official Muse 1.5 patch ids. Validate each
// complete run before changing any KV state. SVE1 rows use linear positions.
bool read_images(Request& r, int width, std::vector<float>& rows) {
    std::ifstream input(r.images, std::ios::binary);
    int images = 0;
    for (size_t i = 0; i < r.ids.size(); ++i) {
        if (r.ids[i] != 200092) continue;
        if (++images > 4 || !i || r.ids[i-1] != 200080) return false;
        size_t first = i;
        while (i < r.ids.size() && r.ids[i] == 200092) r.ids[i++] = -1;
        if (i == r.ids.size() || r.ids[i] != 200081 || i-first > 1024) return false;
        int32_t header[5];
        if (!input.read((char*)header, sizeof(header)) || header[0] != 0x31455653 ||
            header[1] != (int)(i-first) || header[2] != header[1] || header[3] != 1 ||
            header[4] != width) return false;
        size_t start = rows.size(), count = (i-first)*width;
        rows.resize(start + count);
        if (!input.read((char*)(rows.data()+start), count*sizeof(float))) return false;
        for (size_t j = start; j < rows.size(); ++j) if (!std::isfinite(rows[j])) return false;
    }
    return images && input.peek() == EOF && !input.bad();
}

#ifdef STRATA_MUSE_DFLASH
// Commit the anchor and only the longest draft prefix matching the target.
// forward_batch leaves the residuals for all rows in xb. Rejecting a suffix
// rewinds both rings logically. Their extra rows protect the accepted window.
struct Verify {
    int limit, proposed = 0, accepted = 0, written = 0, pending = -1;
    float* rows = nullptr;
    std::vector<float> scores;

    void init(const Model& m, int n) {
        limit = n;
        scores.resize((size_t)(limit + 1) * m.n_vocab);
        rows = dalloc(scores.size());
    }

    std::vector<int> step(const Model& m, State& s, int anchor, int remaining,
                          std::mt19937_64& rng, const Sampling& sampling = {},
                          const std::vector<int32_t>& history = {}, int eos = -1) {
        const int pos = s.pos;
        auto ids = g_dflash->propose(anchor, pos, std::min(limit, remaining - 1));
        proposed += (int)ids.size();
        ids.insert(ids.begin(), anchor);
        const int n = (int)ids.size(), vocab = (int)m.n_vocab, width = (int)m.n_embd;
        forward_batch(m, s, ids.data(), n, false);
        k_rms<<<n, kThreads>>>(s.xb, m.F("output_norm.weight"), s.hb, width, m.eps);
        gemm_rows(m.W("output.weight"), s.hb, rows, n);
        k_scale<<<(n*vocab+255)/256, 256>>>(rows, n*vocab, m.logit_scale);
        if (m.softcap > 0.f) k_softcap<<<(n*vocab+255)/256, 256>>>(rows, n*vocab, m.softcap);
        CK(cudaMemcpy(scores.data(), rows, (size_t)n*vocab*sizeof(float), cudaMemcpyDeviceToHost));
        const auto result = verify_prefix(ids, scores.data(), vocab, sampling, history, rng, eos);
        const int keep = result.keep;
        pending = result.pending;
        written = pos + n;
        g_dflash->span.end = pos + keep;
        CK(cudaMemcpy(s.logits, rows + (size_t)(keep-1)*vocab, vocab*sizeof(float), cudaMemcpyDeviceToDevice));
        s.pos = pos + keep;
        accepted += keep - 1;
        ids.resize(keep);
        return ids;
    }
} verify;
#endif

int serve(const Model& m, const State& state0, int chunk) {
    // Optional pacing for thermally constrained machines. Include cooling time
    // in reported prefill rates. Do not touch system clocks or fan controls.
    const char* duty_env = std::getenv("MUSE_PREFILL_DUTY");
    const int duty = duty_env ? std::atoi(duty_env) : 100;
    if (duty < 1 || duty > 100) {
        std::fprintf(stderr, "MUSE_PREFILL_DUTY must be 1..100 percent\n");
        return 2;
    }
#ifdef STRATA_MUSE_DFLASH
    bool sampled_dflash = false;
    if (const char* flag = std::getenv("MUSE_DFLASH_SAMPLE"))
        sampled_dflash = g_dflash && std::strcmp(flag, "1") == 0;
#endif
    State s = state0;
    std::printf("READY %d stop\n", s.ctx);
    std::fflush(stdout);
    auto in = Lines::start();
    // The token sequence whose K / V the cache holds (fed positions 0 .. s.pos-1).  The next request continues from the
    // longest common prefix, so the turn after a reply does not prefill the whole conversation again.
    std::vector<int32_t> cached;
    // All windowed layers have the same ring size; full layers have none.
    const int ring = *std::max_element(s.ring.begin(), s.ring.end());
    int oldest_swa = 0;
    const char* cache_env = std::getenv("MUSE_PREFIX_CACHE");
    const bool prefix_cache = cache_env && std::strcmp(cache_env, "1") == 0;
    std::vector<float> cached_rows;
    prefix::Checkpoints checkpoints;
    bool checkpoint = prefix_cache && ring && s.kv8;
    const size_t layer_bytes = (size_t)ring * kv8_stride((int)m.n_head_kv, (int)m.head_dim);
    size_t snapshot_bytes = 2 * layer_bytes * std::count(s.ring.begin(), s.ring.end(), ring);
    int checkpoint_ring = ring;
#ifdef STRATA_MUSE_DFLASH
    constexpr size_t draft_bytes = sizeof(__half) * df::Ring * df::KV;
    if (g_dflash) {
        // Both rings must refer to the same history. Save the physical
        // high-water mark as well as the accepted end of the draft taps.
        checkpoint &= sampled_dflash && m.swa == df::Window;
        checkpoint_ring = std::min(ring, df::Ring);
        snapshot_bytes += sizeof(DraftSpan) + 2 * df::Layers * draft_bytes;
    }
#endif
    if (snapshot_bytes > (128u << 20)) checkpoint = false;
    auto transfer = [&](uint8_t* host, bool save) {
        auto copy = [&](void* device, size_t bytes) {
            if (save) CK(cudaMemcpy(host, device, bytes, cudaMemcpyDeviceToHost));
            else CK(cudaMemcpy(device, host, bytes, cudaMemcpyHostToDevice));
            host += bytes;
        };
        for (size_t l = 0; l < s.ring.size(); ++l) {
            if (!s.ring[l]) continue;
            copy(s.kc[l], layer_bytes);
            copy(s.vc[l], layer_bytes);
        }
#ifdef STRATA_MUSE_DFLASH
        if (g_dflash) {
            if (save) std::memcpy(host, &g_dflash->span, sizeof(DraftSpan));
            else std::memcpy(&g_dflash->span, host, sizeof(DraftSpan));
            host += sizeof(DraftSpan);
            for (int l = 0; l < df::Layers; ++l) {
                copy(g_dflash->kc[l], draft_bytes);
                copy(g_dflash->vc[l], draft_bytes);
            }
        }
#endif
    };
    std::string line;
    std::vector<float> lg((size_t) m.n_vocab);
    while (in->next(line)) {
        if (line.empty()) continue;
        if (line == "QUIT") return 0;
        if (line == "STOP") continue;
        if (line.rfind("GEN ", 0) != 0 && line.rfind("GENI ", 0) != 0) {
            std::printf("ERR this engine serves GEN, GENI, STOP and QUIT only (got: %.64s)\n", line.c_str());
            std::fflush(stdout);
            continue;
        }
        Request r;
        std::string err;
        if (!parse_gen(line, r, err)) {
            std::printf("ERR %s\n", err.c_str());
            std::fflush(stdout);
            continue;
        }
        bool bad = false;
        for (int32_t id : r.ids) bad = bad || id < 0 || id >= m.n_vocab;
        if (bad) {
            std::printf("ERR token outside vocabulary\n");
            std::fflush(stdout);
            continue;
        }
        if ((int64_t) r.ids.size() + r.max_new > s.ctx) {
            std::printf("ERR the prompt and its %d new tokens need %d of %d context positions\n", r.max_new,
                        (int) r.ids.size() + r.max_new, s.ctx);
            std::fflush(stdout);
            continue;
        }

        std::vector<float> rows;
        if (!r.images.empty() && !read_images(r, (int)m.n_embd, rows)) {
            std::printf("ERR invalid Muse image records or markers\n");
            std::fflush(stdout);
            continue;
        }
        const auto cache_start = std::chrono::steady_clock::now();
        bool report_reuse = prefix_cache;
        std::size_t reuse = 0;
        if ((rows.empty() || prefix_cache) && r.cache_prompt)
            reuse = prefix::common(cached, r.ids, cached_rows, rows, (size_t)m.n_embd);
        if (reuse >= r.ids.size()) reuse = r.ids.size() - 1;   // the last prompt token must be fed to give the logits
        // A matching token prefix is insufficient after a rewind: the first
        // new query needs [reuse + 1 - swa, reuse). Rebuild if any of that
        // window has been evicted. A shorter turn cannot undo an eviction.
#ifdef STRATA_MUSE_DFLASH
        // A live draft can refill missing rows from the prompt suffix.
        // Only force checkpoint lookup when that suffix is too short.
        if (checkpoint && g_dflash)
            oldest_swa = g_dflash->span.required_oldest(oldest_swa, (int)r.ids.size(), df::Window, df::Ring);
#endif
        if (checkpoint) reuse = checkpoints.rewind(reuse, oldest_swa, m.swa, transfer);
        else if (!prefix::available(reuse, oldest_swa, m.swa)) reuse = 0;
#ifdef STRATA_MUSE_DFLASH
        if (g_dflash) {
            report_reuse |= sampled_dflash;
            reuse = g_dflash->span.rewind(sampled_dflash ? (int)reuse : 0, (int)r.ids.size(),
                                          df::Window, df::Ring);
            verify.accepted = verify.proposed = 0;
        }
#endif
        if (reuse == 0) oldest_swa = 0;
        s.pos = (int) reuse;
        cached.resize(reuse);
        checkpoints.truncate(reuse);
        const float* pixels = rows.data();
        if (!rows.empty()) pixels += prefix::skipped(r.ids, reuse, (size_t)m.n_embd);
        if (report_reuse && reuse) {
            std::printf("RESUME %zu\n", reuse);
            std::fflush(stdout);
        }
        const auto t_prompt = prefix_cache ? cache_start : std::chrono::steady_clock::now();
        double prompt_ms = 0.0;
        const char* finish = "length";
        long long produced = 0;
        bool quit = false;
        auto control = [&] {
            std::string ctl;
            bool stop = false;
            while (in->poll_control(ctl)) {
                stop = true;
                if (ctl == "QUIT") quit = true;
            }
            if (in->eof()) {   // the server closed the pipe: nothing can read the answer, so stop paying for it
                stop = true;
                quit = true;
            }
            return stop;
        };
        std::vector<int32_t> hist;   // the reply only: a penalty over the prompt would skew the first tokens
        hist.reserve((size_t) r.max_new);
        std::mt19937_64 rng(r.smp.seed);

        // the prompt, in chunks; the last row of the last chunk is the only one that pays for the output projection
        std::size_t done = reuse;
        while (done < r.ids.size()) {
            if (control()) { finish = "cancel"; break; }
            const std::size_t end = std::min(r.ids.size(), done + (std::size_t) chunk);
            const auto chunk_start = std::chrono::steady_clock::now();
            forward_batch(m, s, r.ids.data() + done, (int) (end - done), end == r.ids.size(), rows.empty() ? nullptr : &pixels);
            if (checkpoint && r.cache_prompt && r.ids.size() + r.max_new > (size_t)checkpoint_ring) {
                int oldest = std::max(oldest_swa, s.pos - ring);
#ifdef STRATA_MUSE_DFLASH
                // A snapshot must support a rewind without knowing the
                // future prompt length. Require both windows at resume.
                if (g_dflash) oldest = std::max(oldest, g_dflash->span.written - df::Ring);
#endif
                checkpoints.capture(end, oldest, checkpoint_ring, chunk,
                                    end == r.ids.size(), snapshot_bytes, transfer);
            }
            if (duty < 100 && end < r.ids.size())
                std::this_thread::sleep_for((std::chrono::steady_clock::now() - chunk_start) * (100 - duty) / duty);
            for (; done < end; ++done) cached.push_back(r.ids[done]);
            const double elapsed_ms = ms_since(t_prompt);
            std::printf("PP %zu %zu %.0f %.1f\n", done, r.ids.size(), elapsed_ms,
                        1000.0 * (double) (done - reuse) / std::max(1.0, elapsed_ms));
            std::fflush(stdout);
        }
        if (std::strcmp(finish, "cancel") != 0 && !quit) {
            int pending = -1;
            while (produced < r.max_new) {
                if (control()) { finish = "cancel"; break; }
                int id = pending;
                pending = -1;
                if (id < 0) {
                    CK(cudaMemcpy(lg.data(), s.logits, lg.size() * 4, cudaMemcpyDeviceToHost));
                    for (float v : lg)
                        if (!std::isfinite(v)) { finish = "nonfinite"; break; }
                    if (std::strcmp(finish, "nonfinite") == 0) break;
                    id = sample(lg, r.smp, hist, rng);
                }
                if (produced == 0) prompt_ms = ms_since(t_prompt);
                std::printf("T %d\n", (int) id);
                std::fflush(stdout);
                ++produced;
                hist.push_back((int32_t) id);
                if (id == m.eos && !r.ignore_eos) { finish = "stop"; break; }
#ifdef STRATA_MUSE_DFLASH
                if (g_dflash && (r.smp.temperature <= 0.f || sampled_dflash)) {
                    const auto block = verify.step(m, s, id, (int)(r.max_new-produced+1), rng, r.smp, hist,
                                                   r.ignore_eos ? -1 : (int)m.eos);
                    pending = verify.pending;
                    if (ring) oldest_swa = std::max(oldest_swa, verify.written - ring);
                    cached.push_back((int32_t)id);
                    for (size_t j = 1; j < block.size(); ++j) {
                        const int t = block[j];
                        std::printf("T %d\n", t);
                        ++produced;
                        hist.push_back(t);
                        cached.push_back(t);
                        if (t == m.eos && !r.ignore_eos) { finish = "stop"; break; }
                    }
                    std::fflush(stdout);
                    if (std::strcmp(finish, "stop") == 0) break;
                    continue;
                }
#endif
                forward(m, s, (int) id);
                cached.push_back((int32_t) id);
            }
        }
        const double total_ms = ms_since(t_prompt);
        int accepted = 0, proposed = 0;
#ifdef STRATA_MUSE_DFLASH
        if (sampled_dflash) {
            accepted = verify.accepted;
            proposed = verify.proposed;
            std::fprintf(stderr, "strata-muse: dflash proposed=%d accepted=%d reuse=%zu\n",
                         proposed, accepted, reuse);
        }
#endif
        std::printf("DONE %lld %d %.1f %.1f %s %d %d %zu\n", produced, (int) r.ids.size(), prompt_ms,
                    total_ms - prompt_ms, finish, accepted, proposed, report_reuse ? reuse : size_t{0});
        std::fflush(stdout);
        // the cache holds what was fed; a non-finite row leaves nothing a later turn may trust
        if (ring) oldest_swa = std::max(oldest_swa, s.pos - ring);
        if ((!prefix_cache && !rows.empty()) || std::strcmp(finish, "nonfinite") == 0 || quit ||
            (prefix_cache && (!r.cache_prompt || done != r.ids.size()))) {
            cached.clear();
            cached_rows.clear();
            checkpoints.truncate(0);
        } else if (prefix_cache) {
            cached_rows = std::move(rows);
        }
        if (quit) return 0;
    }
    return 0;
}

}  // namespace

int run(int argc, char** argv) {
    g_iq4rp = 1;   // the row-split IQ4_XS layout; MUSE_IQ4_SPLIT=0 turns it off
    if (const char* e = std::getenv("MUSE_IQ4_SPLIT")) g_iq4rp = *e && *e != '0';
    int tier_slots = 2;
    if (const char* e = std::getenv("MUSE_TIER_SLOTS")) tier_slots = std::atoi(e);
#ifdef STRATA_MUSE_DFLASH
    std::string assistant;
    int draft_tokens = 4;
#endif
    std::string model_path, tokens_s;
    int n_gen = 64, ctx = 8192, chunk = 512, tier_hot = -1;
    bool serve_mode = false;
    int kv_mode = 1;   // 0 f32, 1 fp16, 2 q8
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "strata-muse: %s needs a value\n", a.c_str());
                std::exit(2);
            }
            return argv[++i];
        };
        if (a == "--export-tokenizer") {
            const std::string path = next();
            const std::string dir = next();
            return export_tokenizer(path, dir);
        }
        if (a == "--model" || a == "--native") model_path = next();
#ifdef STRATA_MUSE_DFLASH
        else if (a == "--dflash") assistant = next();
        else if (a == "--draft-tokens") draft_tokens = std::atoi(next().c_str());
#endif
        else if (a == "--serve") serve_mode = true;
        else if (a == "--max-context" || a == "--ctx") ctx = std::atoi(next().c_str());
        else if (a == "--max-new") n_gen = std::atoi(next().c_str());
        else if (a == "--tokens") tokens_s = next();
        else if (a == "--ids-file") {
            std::ifstream f(next());
            if (!f) {
                std::fprintf(stderr, "strata-muse: --ids-file: cannot open the file\n");
                return 2;
            }
            std::ostringstream ss;
            ss << f.rdbuf();
            tokens_s = ss.str();
        }
        else if (a == "--tier-slots") tier_slots = std::atoi(next().c_str());
        else if (a == "--n") n_gen = std::atoi(next().c_str());
        else if (a == "--chunk" || a == "--prefill") {
            const std::string v = next();
            chunk = v == "auto" ? 512 : std::atoi(v.c_str());
        } else if (a == "--gpu") (void) next();   // applied by strata before the switch (CUDA_VISIBLE_DEVICES)
        else if (a == "--tier-hot") tier_hot = std::atoi(next().c_str());
        else if (a == "--greedy") {}              // --tokens decodes greedily here anyway
        else if (a == "--kv" || a.rfind("--kv=", 0) == 0) {
            const std::string v = a == "--kv" ? next() : a.substr(5);
            if (v == "fp32" || v == "f32") kv_mode = 0;
            else if (v == "fp16" || v == "f16" || v == "half") kv_mode = 1;
            else if (v == "q8" || v == "q8_0" || v == "int8") kv_mode = 2;
            else if (v == "q4" || v == "q4_0") kv_mode = 3;
            else {
                std::fprintf(stderr, "strata-muse: --kv takes fp32, fp16, q8 or q4 (not %s)\n", v.c_str());
                return 2;
            }
        } else if (serve_mode && a.rfind("--", 0) == 0) {
            // serve passes the config's args plus a few of its own: one this engine does not have is said and skipped
            // (with its value), not fatal
            const bool val = i + 1 < argc && std::string(argv[i + 1]).rfind("--", 0) != 0;
            std::fprintf(stderr, "strata-muse: ignoring %s%s%s (not an option of this engine)\n", a.c_str(),
                         val ? " " : "", val ? argv[i + 1] : "");
            if (val) ++i;
        } else {
            std::fprintf(stderr, "usage: strata-muse --model GGUF [--max-context 8192] [--kv fp32|fp16|q8|q4] "
                                 "[--tier-hot N] [--tier-slots N] [--chunk 512]\n"
                                 "       (--serve | --tokens IDS | --ids-file FILE) [--n 64]\n"
                                 "       --export-tokenizer GGUF DIR\n");
            return 2;
        }
    }
    if (model_path.empty()) {
        std::fprintf(stderr, "strata-muse: --model is required\n");
        return 2;
    }
    if (ctx < 256 || chunk < 1 || chunk > ctx) {
        std::fprintf(stderr, "strata-muse: bad --max-context / --chunk (chunk must be 1..max-context)\n");
        return 2;
    }
    Model m;
    std::string err;
    bool loaded = false;
    try {
        loaded = load(model_path, m, err, tier_hot, tier_slots);
    } catch (const std::exception& e) {
        err = e.what();
    }
    if (!loaded) {
        std::fprintf(stderr, "strata-muse: %s\n", err.c_str());
        return 1;
    }
    if (!serve_mode && std::getenv("MUSE_RAW")) {   // read-only walk of the weights: the bandwidth floor per tensor
        for (const char* nm : {"blk.0.ffn_gate.weight", "blk.0.ffn_up.weight", "blk.0.ffn_down.weight",
                               "blk.0.attn_q.weight", "output.weight"}) {
            if (m.W(nm).type != T_IQ4_XS) continue;
            Tensor w = m.W(nm);
            float* y = nullptr;
            CK(cudaMalloc(&y, (size_t) w.shape[1] * 4));
            for (int i = 0; i < 3; ++i) {
                cudaEvent_t a, b;
                cudaEventCreate(&a), cudaEventCreate(&b);
                cudaEventRecord(a);
                k_gemv_iq4_raw<<<((int) w.shape[1] + kGemvRows - 1) / kGemvRows, 32 * kGemvRows>>>(w.d, w.row_bytes, (int) w.shape[0], y,
                                                                                 (int) w.shape[1], g_iq4rp);
                cudaEventRecord(b), cudaEventSynchronize(b);
                if (cudaError_t e = cudaGetLastError()) std::fprintf(stderr, "muse-raw: %s\n", cudaGetErrorString(e));
                float ms = 0;
                cudaEventElapsedTime(&ms, a, b);
                std::fprintf(stderr, "muse-raw: %-22s %.1f MB in %.3f ms = %.0f GB/s\n", nm,
                             (double) w.bytes() / 1e6, ms, (double) w.bytes() / (ms * 1e6));
            }
            CK(cudaFree(y));
        }
        return 0;
    }

    size_t free_b = 0, total_b = 0;
    CK(cudaMemGetInfo(&free_b, &total_b));
    size_t kv_bytes = 0;
    for (int64_t l = 0; l < m.n_layers; ++l) {
        const bool full = !m.is_swa(l);
        const int ring = full || m.swa <= 0 ? 0 : (int) std::min<int64_t>(ctx, m.swa + chunk - 1);
        const int nv = (int) m.n_head_kv * (int) m.head_dim;
        const int bytes = kv_mode == 0 ? 4 * nv : kv_mode == 1 ? 2 * nv : kv_mode == 2 ? nv + (nv / 32) * 2 : nv / 2 + (nv / 32) * 2;
        kv_bytes += 2 * (size_t) (ring ? ring : ctx) * (size_t) bytes;
    }
    if (kv_bytes + (size_t) chunk * (512 << 10) > free_b) {
        std::fprintf(stderr,
                     "strata-muse: the model leaves %.2f GiB free and the %s K / V caches at %d positions need "
                     "%.2f GiB: lower --max-context\n",
                     (double) free_b / (1 << 30), kv_mode < 3 ? (kv_mode == 0 ? "fp32" : kv_mode == 1 ? "fp16" : "q8") : "q4", ctx,
                     (double) kv_bytes / (1 << 30));
        return 1;
    }
    State s;
    s.ctx = ctx;
    s.kv16 = kv_mode == 1;
    s.kv8 = kv_mode == 2;
    s.kv4 = kv_mode == 3;
    init_state(m, s, chunk);
#ifdef STRATA_MUSE_DFLASH
    std::unique_ptr<DFlash> draft;
    if (!assistant.empty()) {
        CK(cudaMemGetInfo(&free_b, &total_b));
        if (chunk < 16 || chunk > 65535 || draft_tokens < 1 || draft_tokens > 15 ||
            m.n_ff != df::F || free_b < (size_t(2100) << 20) + size_t(chunk)*2*df::N*sizeof(float)) {
            std::fprintf(stderr, "DFlash requires --chunk 16..65535, --draft-tokens 1..15, Muse 1.5 and 2.1 GiB free\n");
            return 2;
        }
        try {
            draft.reset(new DFlash(m, assistant));
            g_dflash = draft.get();
            verify.init(m, draft_tokens);
        } catch (const std::exception& e) {
            std::fprintf(stderr, "DFlash: %s\n", e.what());
            return 1;
        }
    }
#endif
    CK(cudaMemGetInfo(&free_b, &total_b));
    std::fprintf(stderr, "strata-muse: ready: %s K / V at %d positions, %.2f GiB free of %.2f GiB\n",
                 kv_mode < 3 ? (kv_mode == 0 ? "fp32" : kv_mode == 1 ? "fp16" : "q8") : "q4", ctx, (double) free_b / (1 << 30),
                 (double) total_b / (1 << 30));
    if (serve_mode) return serve(m, s, chunk);
    if (std::getenv("MUSE_GBENCH")) {
        std::vector<int> nts = {1, 16, 64, 256};
        std::vector<float> zero((size_t) m.n_ff, 0.02f);
        CK(cudaMemcpy(s.hb, zero.data(), (size_t) m.n_ff * 4, cudaMemcpyHostToDevice));
        for (const char* tn : {"blk.0.ffn_gate.weight", "blk.0.ffn_down.weight", "blk.0.attn_q.weight",
                               "output.weight"}) {
            const Tensor& w = m.W(tn);
            float* ydst = std::string(tn) == "output.weight" ? s.logits : s.fg;
            for (int nt : nts) {
                if (nt > (int) g_xqb_rows) continue;   // more rows than the batched scratch holds
                if (std::string(tn) == "output.weight" && nt > 1) continue;   // n_vocab rows do not fit the bench buffer
                const int it = nt == 1 ? 40 : 12;
                gemm_rows(w, s.hb, nt == 1 ? ydst : s.fgb, nt);
                CK(cudaDeviceSynchronize());
                cudaEvent_t a, b;
                cudaEventCreate(&a);
                cudaEventCreate(&b);
                cudaEventRecord(a);
                for (int i = 0; i < it; ++i) gemm_rows(w, s.hb, nt == 1 ? ydst : s.fgb, nt);
                cudaEventRecord(b);
                cudaEventSynchronize(b);
                float ms = 0;
                cudaEventElapsedTime(&ms, a, b);
                ms /= (float) it;
                const double gb = (double) w.bytes() * ((nt + kGemvT - 1) / kGemvT) / (1 << 30);
                std::fprintf(stderr, "gbn %-22s nt=%3d %7.2f ms  %6.1f GB/s weight\n", tn, nt, ms, gb / (ms / 1e3));
            }
        }
        for (const char* tn : {"blk.0.ffn_gate.weight", "blk.0.ffn_down.weight", "blk.0.attn_output.weight",
                               "blk.0.attn_q.weight"}) {
            const Tensor& w = m.W(tn);
            float* ydst = std::string(tn) == "output.weight" ? s.logits : s.fg;
            gemv_rows(w, s.hb, ydst);
            CK(cudaDeviceSynchronize());
            cudaEvent_t a, b;
            cudaEventCreate(&a);
            cudaEventCreate(&b);
            cudaEventRecord(a);
            for (int i = 0; i < 60; ++i) gemv_rows(w, s.hb, ydst);
            cudaEventRecord(b);
            cudaEventSynchronize(b);
            float ms = 0;
            cudaEventElapsedTime(&ms, a, b);
            ms /= 60.f;
            std::fprintf(stderr, "gbv %-22s %7.3f ms  %6.1f GB/s weight\n", tn, ms, (double) w.bytes() / (1 << 30) / (ms / 1e3));
        }
        return 0;
    }

    std::vector<int> ids = parse_ids(tokens_s);
    if (ids.empty()) {
        std::fprintf(stderr, "strata-muse: --tokens or --ids-file needs at least one id\n");
        return 2;
    }
    for (int id : ids)
        if (id < 0 || id >= m.n_vocab) {
            std::fprintf(stderr, "strata-muse: token %d is outside the vocabulary (%d)\n", id, (int) m.n_vocab);
            return 2;
        }
    std::vector<float> lg((size_t) m.n_vocab);
    if (n_gen < 0 || ids.size() + (size_t)n_gen > (size_t)s.ctx) {
        std::fprintf(stderr, "strata-muse: prompt and generation exceed context or invalid length\n");
        return 2;
    }
    // Optional pacing for thermally constrained machines. Include cooling time
    // in reported prefill rates. Do not touch system clocks or fan controls.
    const char* duty_env = std::getenv("MUSE_PREFILL_DUTY");
    const int duty = duty_env ? std::atoi(duty_env) : 100;
    if (duty < 1 || duty > 100) {
        std::fprintf(stderr, "MUSE_PREFILL_DUTY must be 1..100 percent\n");
        return 2;
    }
    const auto t_pp = std::chrono::steady_clock::now();
    {
        std::size_t i = 0;
        while (i < ids.size() && s.pos < s.ctx) {
            const std::size_t n = std::min(ids.size() - i, std::min((std::size_t) chunk, (std::size_t) (s.ctx - s.pos)));
            const auto start = std::chrono::steady_clock::now();
            forward_batch(m, s, ids.data() + i, (int) n, i + n == ids.size());
            if (duty < 100 && i + n < ids.size())
                std::this_thread::sleep_for((std::chrono::steady_clock::now() - start) * (100 - duty) / duty);
            i += n;
            if (std::getenv("MUSE_PROGRESS") && (i == ids.size() || i / 4096 != (i - n) / 4096))
                std::fprintf(stderr, "strata-muse: prompt %zu/%zu in %.1f s\n", i, ids.size(), ms_since(t_pp) / 1000.);
        }
    }
    CK(cudaDeviceSynchronize());
    std::printf("prefilled %zu tokens, %.2f t/s\n", ids.size(), 1000.0 * ids.size() / std::max(0.001, ms_since(t_pp)));
    std::vector<int> gen;
#ifdef STRATA_MUSE_DFLASH
    std::mt19937_64 greedy_rng;
#endif
    const auto t_dec = std::chrono::steady_clock::now();
    for (int g = 0; g < n_gen && s.pos < s.ctx; ++g) {
        CK(cudaMemcpy(lg.data(), s.logits, lg.size() * 4, cudaMemcpyDeviceToHost));
        for (float x : lg) if (!std::isfinite(x)) {
            std::fprintf(stderr, "strata-muse: nonfinite logit\n");
            return 1;
        }
        const int best = (int) (std::max_element(lg.begin(), lg.end()) - lg.begin());
#ifdef STRATA_MUSE_DFLASH
        if (g_dflash) {
            const auto block = verify.step(m, s, best, n_gen - g, greedy_rng);
            gen.insert(gen.end(), block.begin(), block.end());
            g += (int)block.size() - 1;
            continue;
        }
#endif
        gen.push_back(best);
        forward(m, s, best);
    }
    CK(cudaDeviceSynchronize());
    const double dec_ms = ms_since(t_dec);
#ifdef STRATA_MUSE_DFLASH
    if (g_dflash) std::printf("dflash proposed=%d accepted=%d\n", verify.proposed, verify.accepted);
#endif
    std::printf("gen:");
    for (int t : gen) std::printf(" %d", t);
    std::printf("\ndecoded %zu tokens, %.2f t/s\n", gen.size(), 1000.0 * (double) gen.size() / std::max(1.0, dec_ms));
    return 0;
}

}  // namespace strata::museglimmer
