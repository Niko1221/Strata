// src/museglimmer/muse_engine.cu - the Muse Glimmer 30B / 1.5-30B serve engine (strata-muse): the load and the
// exactness-checked one-token forward of muse_impl.cuh, one request at a time on the server's line protocol
// (GEN in; PP / T / DONE / ERR out, READY at start).  The K / V caches are half width, the longest common prefix of
// the previous conversation is kept (no re-prefill for the turn that follows it).  See src/museglimmer/muse_ref.cu
// for how the forward was checked against llama.cpp.
#include "strata/museglimmer/engine.hpp"

#include "strata/qwen35/sampling.hpp"

#define STRATA_MUSE_DFLASH
#include "muse_impl.cuh"
#include "../glimmer/glimmer_vision.hpp"   // the CPU mmproj encoder, shared with the glimmer subtree

#include <atomic>
#include <filesystem>
#include <condition_variable>
#include <deque>
#include <iostream>
#include <memory>
#include <mutex>
#include <random>
#include <thread>

namespace strata::museglimmer {
namespace {

using strata::qwen35::Sampling;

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
            // A detached reader blocked in getline can deadlock stdio teardown. (#55)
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
    bool ignore_eos = false, cache_prompt = true;
    std::string img;   // image_path=... on the GEN line: projected and fed before the prompt ids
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
        else if (k == "img" || k == "image_path") r.img = v;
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

// Commit the anchor and only the longest draft prefix matching the target.
// forward_batch leaves the residuals for all rows in xb. Rejecting a suffix
// rewinds both rings logically. Their extra rows protect the accepted window.
struct Verify {
    int limit, proposed = 0, accepted = 0, written = 0, pending = -1;
    float* rows = nullptr;
    std::vector<float> scores;

    void init(const Model& m, int n) {
        limit = n;
        scores.resize((size_t) (limit + 1) * m.n_vocab);
        if (rows) (void) cudaFree(rows);   // the tune sweeps re-init per arm; the old rows must not be stranded
        rows = dalloc(scores.size());
    }

    std::vector<int> step(const Model& m, State& s, int anchor, int remaining,
                          std::mt19937_64& rng, const Sampling& sampling = {},
                          const std::vector<int32_t>& history = {}, int eos = -1, int eot = -1) {
        const int pos = s.pos;
        const int budget = draft_budget(limit, remaining, s.ctx - pos);
        auto ids = g_dflash->propose(anchor, pos, budget - 1, sampling, history);
        if (std::getenv("MUSE_DFLASH_TRACE")) {
            std::fprintf(stderr, "draft anchor=%d pos=%d ids:", anchor, pos);
            for (int v : ids) std::fprintf(stderr, " %d", v);
            std::fprintf(stderr, "\n");
        }
        proposed += (int) ids.size();
        ids.insert(ids.begin(), anchor);
        const int n = (int) ids.size(), vocab = (int) m.n_vocab, width = (int) m.n_embd;
        forward_batch(m, s, ids.data(), n, false);
        k_rms<<<n, kThreads>>>(s.xb, m.F("output_norm.weight"), s.hb, width, m.eps);
        gemm_rows(m.W("output.weight"), s.hb, rows, n);
        k_scale<<<(n * vocab + 255) / 256, 256>>>(rows, n * vocab, m.logit_scale);
        if (m.softcap > 0.f) k_softcap<<<(n * vocab + 255) / 256, 256>>>(rows, n * vocab, m.softcap);
        CK(cudaMemcpy(scores.data(), rows, (size_t) n * vocab * sizeof(float), cudaMemcpyDeviceToHost));
        const auto result = verify_prefix(ids, scores.data(), vocab, sampling, history, rng, eos, eot);
        const int keep = result.keep;
        pending = result.pending;
        written = pos + n;
        g_dflash->span.end = pos + keep;
        CK(cudaMemcpy(s.logits, rows + (size_t) (keep - 1) * vocab, vocab * sizeof(float), cudaMemcpyDeviceToDevice));
        s.pos = pos + keep;
        accepted += keep - 1;
        ids.resize(keep);
        return ids;
    }
} verify;

// The encoder's matrix products ride the engine's own BF16 GEMM: weights upload once, and no second BLAS
// enters the process.
void vision_gemm_bridge(const void* w_bf16, int n_in, int n_out, const float* x, int T, float* y) {
    static std::unordered_map<const void*, const uint8_t*> uploaded;
    auto it = uploaded.find(w_bf16);
    if (it == uploaded.end()) {
        uint8_t* d = nullptr;
        if (cudaMalloc(&d, (size_t) n_in * n_out * 2) != cudaSuccess) muse_abort(__FILE__, __LINE__, "vision weight upload");
        cudaMemcpy(d, w_bf16, (size_t) n_in * n_out * 2, cudaMemcpyHostToDevice);
        it = uploaded.emplace(w_bf16, d).first;
    }
    Tensor tw;
    tw.d = it->second;
    tw.type = T_BF16;
    tw.shape = {(int64_t) n_in, (int64_t) n_out};
    tw.row_bytes = (size_t) n_in * 2;
    if (T >= 1024) { for (int t = 0; t < T; ++t) gemv_rows(tw, x + (size_t) t * n_in, y + (size_t) t * n_out); }
    else gemm_rows(tw, x, y, T);
}

// The mmproj encoder loads once when --mmproj is named, for the CLI image path and for serve's img= key alike.
std::unique_ptr<strata::glimmer::GlimmerVision> g_vision;

// The model expects its boundary tokens around a picture's rows; without them an OCR read fails even though the
// projected rows are in place. Muse 1.5's ids; MUSE_IMAGE_START/END override.
int image_boundary(const char* env, int dflt) {
    const char* e = std::getenv(env);
    int v = e && *e ? std::atoi(e) : dflt; return v >= 0 && v < 2000000 ? v : dflt;
}

// A picture seen before is answered from its projected rows: the CPU encoder is the slowest thing in the path.
std::unordered_map<uint64_t, strata::glimmer::VisionImageResult> g_vision_cache;
uint64_t fnv_file(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    uint64_t h = 0xcbf29ce484222325ull;
    char b[1 << 16];
    while (f.read(b, sizeof b) || f.gcount() > 0)
        for (std::streamsize i = 0; i < f.gcount(); ++i) h = (h ^ (uint8_t) b[i]) * 0x100000001b3ull;
    return h;
}
bool encode_cached(const std::string& path, strata::glimmer::VisionImageResult& out, std::string& err) {
    const uint64_t h = fnv_file(path);
    auto it = g_vision_cache.find(h);
    if (it != g_vision_cache.end()) { out = it->second; return true; }
    if (!g_vision->encode_image_file(path, out, err)) return false;
    if (g_vision_cache.size() >= 4) g_vision_cache.clear();
    g_vision_cache[h] = out;
    return true;
}

int serve(const Model& m, const State& state0, int chunk) {
    // Optional pacing for thermally constrained machines (#55, MUSE_PREFILL_DUTY): sleep (100-duty)/duty of
    // each prompt chunk's time between chunks. Include cooling time in reported prefill rates. Do not touch
    // system clocks or fan controls.
    const char* duty_env = std::getenv("MUSE_PREFILL_DUTY");
    const int duty = duty_env ? std::atoi(duty_env) : 100;
    if (duty < 1 || duty > 100) {
        std::fprintf(stderr, "MUSE_PREFILL_DUTY must be 1..100 percent\n");
        return 2;
    }
    bool sampled_dflash = false;
    if (const char* flag = std::getenv("MUSE_DFLASH_SAMPLE"))
        sampled_dflash = g_dflash && std::strcmp(flag, "1") == 0;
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
    std::string line;
    std::vector<float> lg((size_t) m.n_vocab);
    while (in->next(line)) {
        if (line.empty()) continue;
        if (line == "QUIT") return 0;
        if (line == "STOP") continue;
        if (line.rfind("GEN ", 0) != 0) {
            std::printf("ERR this engine serves GEN, STOP and QUIT only (got: %.64s)\n", line.c_str());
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
        int img_skip = 0;   // positions taken by the picture's rows and its boundary tokens
        if (!r.img.empty()) {
            if (!g_vision) {
                std::printf("ERR img= needs --mmproj on the engine\n");
                std::fflush(stdout);
                continue;
            }
            strata::glimmer::VisionImageResult vis;
            std::string verr;
            if (!encode_cached(r.img, vis, verr)) {
                std::printf("ERR image: %s\n", verr.c_str());
                std::fflush(stdout);
                continue;
            }
            if (vis.proj_dim != (int) m.n_embd) {
                std::printf("ERR image: mmproj width %d does not match the model\n", vis.proj_dim);
                std::fflush(stdout);
                continue;
            }
            if ((int64_t) vis.n_tokens + 2 + (int64_t) r.ids.size() + r.max_new > s.ctx) {
                std::printf("ERR image tokens and the prompt need %d of %d context positions\n",
                            (int) (vis.n_tokens + r.ids.size()) + r.max_new, s.ctx);
                std::fflush(stdout);
                continue;
            }
            // The image is the head of the sequence: every request with one starts from position zero.
            cached.clear();
            oldest_swa = 0;
            s.pos = 0;
            if (g_dflash) g_dflash->span.end = 0;
            const int32_t b0 = image_boundary("MUSE_IMAGE_START", 200080), b1 = image_boundary("MUSE_IMAGE_END", 200081);
            if (b0 < 0 || b0 >= m.n_vocab || b1 < 0 || b1 >= m.n_vocab) { std::printf("ERR image boundary token outside vocabulary\n"); continue; }
            forward_batch(m, s, &b0, 1, false);
            for (int off = 0; off < vis.n_tokens && s.pos < s.ctx; off += chunk) {
                const int n = std::min(vis.n_tokens - off, std::min(chunk, s.ctx - (int) s.pos));
                forward_batch(m, s, nullptr, n, false, vis.emb.data() + (size_t) off * vis.proj_dim);
            }
            forward_batch(m, s, &b1, 1, false);
            img_skip = (int) s.pos;   // the prompt continues after the picture; never rewinds over it
            std::printf("PP %d %zu %.0f %.1f\n", img_skip, (size_t) img_skip + r.ids.size(), 0.0, 0.0);
            std::fflush(stdout);
            if (g_dflash) g_dflash->span.end = img_skip;   // taps resume at the text prompt
            // The cache records what was fed: -1 rows for the picture (the glimmer
            // image-placeholder convention), which never match a prompt token, so a
            // later turn cannot claim a prefix that spans the image rows.
            cached.assign((size_t) img_skip, -1);
        }
        if ((int64_t) r.ids.size() + r.max_new > s.ctx) {
            std::printf("ERR the prompt and its %d new tokens need %d of %d context positions\n", r.max_new,
                        (int) r.ids.size() + r.max_new, s.ctx);
            std::fflush(stdout);
            continue;
        }

        std::size_t reuse = 0;
        if (r.cache_prompt)
            while (reuse < cached.size() && reuse < r.ids.size() && cached[reuse] == r.ids[reuse]) ++reuse;
        if (reuse >= r.ids.size()) reuse = r.ids.size() - 1;   // the last prompt token must be fed to give the logits
        // A matching token prefix is insufficient after a rewind: the first
        // new query needs [reuse + 1 - swa, reuse). Rebuild if any of that
        // window has been evicted. A shorter turn cannot undo an eviction.
        if (oldest_swa > 0 && (int64_t) reuse + 1 - m.swa < oldest_swa) reuse = 0;
        if (g_dflash) {
            // Greedy drafts always rewind for the span they wrote; sampled drafts
            // can only trust a matching physical history when reuse survives.
            // Span positions are absolute: a picture owns [0, img_skip) and is never
            // re-fed, so the rewind floor sits at the end of its rows even when the
            // text span above it is discarded wholesale.
            const int floor_pos = img_skip;
            reuse = (std::size_t) std::max(0, g_dflash->span.rewind(
                         floor_pos + (sampled_dflash ? (int) reuse : 0),
                         floor_pos + (int) r.ids.size(), df::Window, df::Ring) - floor_pos);
            if (g_dflash->span.end < floor_pos) g_dflash->span.end = floor_pos;
            if (g_dflash->span.written < floor_pos) g_dflash->span.written = floor_pos;
            verify.accepted = verify.proposed = 0;
        }
        if (reuse == 0) oldest_swa = 0;
        s.pos = (int) reuse + img_skip;
        cached.resize((size_t) reuse + (size_t) img_skip);
        if (g_dflash && reuse == 0) {
            // DFlash1's own attention history. The picture's rows enter as -1
            // placeholders (ingest substitutes the mask token) so the draft ring
            // positions line up with the target's absolute ones.
            if (img_skip > 0) {
                std::vector<int32_t> seq((size_t) img_skip, -1);
                seq.insert(seq.end(), r.ids.begin(), r.ids.end());
                g_dflash->ingest(seq, 0);
            } else {
                g_dflash->ingest(r.ids, 0);
            }
        }

        const auto t_prompt = std::chrono::steady_clock::now();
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
            forward_batch(m, s, r.ids.data() + done, (int) (end - done), end == r.ids.size());
            if (duty < 100 && end < r.ids.size())
                std::this_thread::sleep_for((std::chrono::steady_clock::now() - chunk_start) * (100 - duty) / duty);
            for (; done < end; ++done) cached.push_back(r.ids[done]);
            const double elapsed_ms = ms_since(t_prompt);
            std::printf("PP %zu %zu %.0f %.1f\n", done, r.ids.size(), elapsed_ms,
                        1000.0 * (double) (done - reuse) / std::max(1.0, elapsed_ms));
            std::fflush(stdout);
        }
        if (std::strcmp(finish, "cancel") != 0 && !quit) {
            int pending_id = -1;
            while (produced < r.max_new) {
                if (control()) { finish = "cancel"; break; }
                int id = pending_id;
                pending_id = -1;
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
                if (g_dflash && (r.smp.temperature <= 0.f || sampled_dflash)) {
                    const auto block = verify.step(m, s, id, (int) (r.max_new - produced + 1), rng, r.smp, hist,
                                                   r.ignore_eos ? -1 : (int) m.eos);
                    pending_id = verify.pending;
                    if (ring) oldest_swa = std::max(oldest_swa, verify.written - ring);
                    cached.push_back((int32_t) id);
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
                // With DFlash loaded, the verifier forwards a block through the batched kernels. Feed
                // plain tokens through the same one-row batch so speculative and plain paths decide
                // every token alike. Without a drafter there is nothing to match, and forward() keeps
                // the faster single-token GEMV path.
                if (g_dflash) forward_batch(m, s, &id, 1, true);
                else forward(m, s, id);
                cached.push_back((int32_t) id);
            }
        }
        const double total_ms = ms_since(t_prompt);
        int accepted = 0, proposed = 0;
        if (g_dflash) {
            accepted = verify.accepted;
            proposed = verify.proposed;
            std::fprintf(stderr, "strata-muse: dflash proposed=%d accepted=%d reuse=%zu\n",
                         proposed, accepted, reuse);
        }
        std::printf("DONE %lld %d %.1f %.1f %s %d %d %zu\n", produced, (int) r.ids.size(), prompt_ms,
                    total_ms - prompt_ms, finish, accepted, proposed, reuse);   // the reuse is measured independently of DFlash
        std::fflush(stdout);
        // the cache holds what was fed; a non-finite row leaves nothing a later turn may trust
        if (ring) oldest_swa = std::max(oldest_swa, s.pos - ring);
        if (std::strcmp(finish, "nonfinite") == 0 || quit) cached.clear();
        if (quit) return 0;
    }
    return 0;
}

// ------------------------------------------------------------------- --tier-hot auto (the startup calibration)
constexpr int kTuneBatch = 32;    // 12 prompt rows + a draft block of 16 (DFlash's minimum) fit in one workspace
constexpr int kTuneCtx = 512;     // 12 prompt + 24 decoded positions; a small K / V keeps the sweep cheap
constexpr double kTuneBudgetMs = 180000.0;   // the whole calibration stays under ~3 minutes

const int kCalibPrompt[] = {9707, 11, 1879, 13, 576, 6821, 13, 677, 1122, 336, 6072, 13};

/// load()'s counterpart, for the fresh load each --tier-hot auto candidate gets.
void free_model(Model& m) {
    (void) cudaDeviceSynchronize();
    for (auto& e : m.t) {
        Tensor& w = e.second;
        // a mapped host embedding (MUSE_HOST_EMBED, #55) holds both pointers into one host allocation:
        // its device pointer is only the mapped alias and is never freed on its own
        if (w.d && !w.h) (void) cudaFree((void*) w.d);
        if (w.h) (void) cudaFreeHost((void*) w.h);
    }
    m.t.clear();
    for (auto& e : m.f32)
        if (e.second) (void) cudaFree(e.second);
    m.f32.clear();
    for (int i = 0; i < Model::kSlotsMax; ++i) {
        if (m.sbuf[i]) (void) cudaFree(m.sbuf[i]);
        if (m.sready[i]) (void) cudaEventDestroy(m.sready[i]);
        if (m.sfree[i]) (void) cudaEventDestroy(m.sfree[i]);
        m.sbuf[i] = nullptr;
        m.sready[i] = m.sfree[i] = nullptr;
    }
    if (m.cstream) (void) cudaStreamDestroy(m.cstream);
    m.cstream = nullptr;
    if (g_xq) (void) cudaFree(g_xq);
    if (g_dxq) (void) cudaFree(g_dxq);
    g_xq = nullptr;
    g_dxq = nullptr;
    m.off.clear();
    m.swa_layer.clear();
    m.scratch_bytes = 0;
    m.tiered_bytes = 0;
    m.tier = MuseTier();
}

/// Frees an init_state'd calibration state and the shared scratch init_state staged into the globals (run()
/// re-inits both for real after the final load).
void free_state(State& s) {
    auto freep = [](auto*& p) {
        if (p) (void) cudaFree(p);
        p = nullptr;
    };
    freep(s.x); freep(s.h); freep(s.y); freep(s.q); freep(s.k); freep(s.v); freep(s.gate); freep(s.att);
    freep(s.fg); freep(s.fu); freep(s.fh); freep(s.logits);
    freep(s.xb); freep(s.hb); freep(s.yb); freep(s.qb); freep(s.kb); freep(s.vb); freep(s.gateb); freep(s.attb);
    freep(s.fgb); freep(s.fub); freep(s.fhb);
    freep(s.kvp_o); freep(s.kvp_m); freep(s.kvp_l);
    for (void* p : s.kc)
        if (p) (void) cudaFree(p);
    for (void* p : s.vc)
        if (p) (void) cudaFree(p);
    s.kc.clear();
    s.vc.clear();
    s.ring.clear();
    freep(g_pf_half);
    freep(g_pf_scratch);
    freep(g_xqb);
    freep(g_dxqb);
    g_pf_bytes = 0;
    g_xqb_rows = 0;
}

/// The bytes load() would leave on the GPU at this tier depth: everything but the FFN tensors of layers `tier`
/// and past (those pin to host).  Used to skip a depth that cannot fit before a CK'd cudaMalloc ends the process.
uint64_t resident_bytes(const strata::GgufModel& gm, int64_t n_layers, int tier) {
    uint64_t bytes = 0;
    for (size_t s = 0; s < gm.size(); ++s) {
        for (const strata::TensorInfo& ti : gm.shard(s).tensors()) {
            if (ti.name.rfind("blk." + std::to_string(n_layers) + ".", 0) == 0) continue;   // no MTP block in 30B
            bool one_d = true;
            for (size_t i = 1; i < ti.shape.size(); ++i)
                if (ti.shape[i] != 1) one_d = false;
            bool cold = false;
            if (!one_d && ti.name.rfind("blk.", 0) == 0 && ti.shape.size() >= 2 && ti.shape[1] > 1) {
                const size_t dot = ti.name.find('.', 4);
                if (dot != std::string::npos && ti.name.compare(dot, 5, ".ffn_") == 0 &&
                    std::atol(ti.name.c_str() + 4) >= tier)
                    cold = true;
            }
            if (!cold) bytes += strata::tensor_payload_bytes(ti);
        }
    }
    return bytes;
}

/// --tier-hot auto: time (tier depth, draft length) candidates on a short fixed prompt and keep the fastest.
/// Each candidate gets a fresh load(), a 24-token greedy calibration, then free; run() reloads with the winner
/// and serves as before.  Without --dflash the arms are decode-only (n=0); with it the draft length sweeps 2..7
/// and the winner becomes --draft-tokens.  Returns 0 ok, 2 on a printed usage error, 1 with err set.
int tier_tune(const std::string& model_path, const std::string& assistant, int tier_slots, int kv_mode, int chunk,
              int& tier_hot, int& draft_tokens, std::string& err) {
    int64_t n_layers = 0;
    std::vector<int> tiers;
    std::map<int, uint64_t> gpu_bytes;   // per tier: what would stay resident on the GPU
    try {
        const strata::GgufModel gm = strata::GgufModel::open(model_path);
        bool ok = true;
        n_layers = meta_u(gm.shard(0), "muse-glimmer.block_count", ok);
        if (!ok || n_layers <= 0) {
            err = "muse-glimmer metadata incomplete";
            return 1;
        }
        for (const int t : {52, 48, 44}) {   // the candidate depths, clamped to the pack's layer count
            const int c = (int) std::min<int64_t>(t, n_layers);
            if (std::find(tiers.begin(), tiers.end(), c) == tiers.end()) {
                tiers.push_back(c);
                gpu_bytes[c] = resident_bytes(gm, n_layers, c);
            }
        }
    } catch (const std::exception& e) {
        err = e.what();
        return 1;
    }
    const bool dflash = !assistant.empty();
    const std::vector<int> ns = dflash ? std::vector<int>{2, 3, 4, 5, 6, 7} : std::vector<int>{0};
    size_t draft_need = size_t(2100) << 20;
    if (dflash) {
        std::error_code ec;
        if (const auto dsz = std::filesystem::file_size(assistant, ec); !ec && dsz > 0)
            draft_need = dsz + (size_t(72) << 20);
    }
    Model m;
    State sc;
    Verify tv;
    std::unique_ptr<DFlash> draft;
    bool inited = false;
    int best_tier = tiers[0], best_n = ns[0], measured = 0;
    double best_tps = -1.0;
    const auto t_sweep = std::chrono::steady_clock::now();
    std::vector<float> tlg;
    auto done = [&](int rc) {   // the caller reloads into its own model and state afterwards
        if (tv.rows) (void) cudaFree(tv.rows);
        tv.rows = nullptr;
        draft.reset();
        g_dflash = nullptr;
        if (inited) free_state(sc);
        free_model(m);
        return rc;
    };
    bool stop = false;
    for (const int tier : tiers) {
        for (const int n : ns) {
            if (stop) break;
            if (measured && ms_since(t_sweep) > kTuneBudgetMs) {
                std::fprintf(stderr, "tier-tune: stopping after %d candidates at %.0f s (budget %.0f s)\n", measured,
                             ms_since(t_sweep) / 1000.0, kTuneBudgetMs / 1000.0);
                stop = true;
                break;
            }
            size_t free_b = 0, total_b = 0;
            CK(cudaMemGetInfo(&free_b, &total_b));
            // the depth must fit its resident weights, the drafter and the sweep's margin; a candidate that cannot
            // is skipped, because load()'s CK'd cudaMalloc would end the process instead of trying the next one
            const uint64_t need = gpu_bytes[tier] + (uint64_t(512) << 20) + (dflash ? (uint64_t) draft_need : 0);
            if (need > free_b) {
                std::fprintf(stderr, "tier-tune: tier=%d n=%d skipped (%.2f GiB needed, %.2f GiB free)\n", tier, n,
                             (double) need / (1 << 30), (double) free_b / (1 << 30));
                continue;
            }
            std::string lerr;
            bool ok = false;
            try {
                ok = load(model_path, m, lerr, tier, tier_slots);
            } catch (const std::exception& e) {
                lerr = e.what();
            }
            if (!ok) {
                std::fprintf(stderr, "tier-tune: tier=%d n=%d skipped (%s)\n", tier, n, lerr.c_str());
                free_model(m);   // a partial load must not carry to the next candidate
                continue;
            }
            if (!inited) {
                sc.ctx = kTuneCtx;
                sc.kv16 = kv_mode == 1;
                sc.kv8 = kv_mode == 2;
                sc.kv4 = kv_mode == 3;
                init_state(m, sc, kTuneBatch);
                inited = true;
                tlg.assign((size_t) m.n_vocab, 0.f);
                if (dflash) {   // the same preconditions the serve path checks before its own DFlash
                    CK(cudaMemGetInfo(&free_b, &total_b));
                    if (chunk < 16 || chunk > 65535 || draft_tokens < 0 || draft_tokens > 15 || m.n_ff != df::F ||
                        free_b < draft_need + size_t(chunk) * 2 * df::N * sizeof(float)) {
                        std::fprintf(stderr,
                                     "DFlash needs --chunk 16..65535, --draft-tokens 1..15, Muse 1.5 and %zu MiB free "
                                     "(drafter + workspace; %zu MiB free now)\n",
                                     draft_need >> 20, free_b >> 20);
                        return done(2);
                    }
                    try {
                        draft.reset(new DFlash(m, assistant));
                    } catch (const std::exception& e) {
                        err = e.what();
                        return done(1);
                    }
                    g_dflash = draft.get();
                }
            }
            sc.pos = 0;
            if (g_dflash) g_dflash->span.end = 0;   // each arm rewinds to position 0
            forward_batch(m, sc, kCalibPrompt, (int) (sizeof(kCalibPrompt) / sizeof(kCalibPrompt[0])), true);
            const auto t_arm = std::chrono::steady_clock::now();
            int got = 0;
            if (g_dflash) {
                tv.init(m, n);
                std::mt19937_64 tune_rng(0);
                for (int g = 0; g < 24 && sc.pos < sc.ctx; ++g) {
                    CK(cudaMemcpy(tlg.data(), sc.logits, tlg.size() * 4, cudaMemcpyDeviceToHost));
                    const int id = (int) (std::max_element(tlg.begin(), tlg.end()) - tlg.begin());
                    const auto blk = tv.step(m, sc, id, 24 - g, tune_rng);
                    got += (int) blk.size();
                    g += (int) blk.size() - 1;
                }
            } else {
                for (int g = 0; g < 24 && sc.pos < sc.ctx; ++g) {
                    CK(cudaMemcpy(tlg.data(), sc.logits, tlg.size() * 4, cudaMemcpyDeviceToHost));
                    const int id = (int) (std::max_element(tlg.begin(), tlg.end()) - tlg.begin());
                    forward(m, sc, id);
                    ++got;
                }
            }
            const double tps = 1000.0 * (double) got / std::max(1.0, ms_since(t_arm));
            std::fprintf(stderr, "tier-tune: tier=%d n=%d %.2f t/s\n", tier, n, tps);
            if (tps > best_tps) {
                best_tps = tps;
                best_tier = tier;
                best_n = n;
            }
            ++measured;
            free_model(m);   // then free: the next candidate loads fresh
        }
    }
    if (!measured) {
        err = "tier-tune: no candidate depth fits";
        return done(1);
    }
    std::fprintf(stderr, "tier-tune: chose tier=%d n=%d (%.2f t/s)\n", best_tier, best_n, best_tps);
    tier_hot = best_tier;
    if (dflash) draft_tokens = best_n;
    return done(0);
}

}  // namespace

int run(int argc, char** argv) {
    g_iq4rp = 1;   // the row-split IQ4_XS layout; MUSE_IQ4_SPLIT=0 turns it off
    if (const char* e = std::getenv("MUSE_IQ4_SPLIT")) g_iq4rp = *e && *e != '0';
    int tier_slots = 2;
    if (const char* e = std::getenv("MUSE_TIER_SLOTS")) tier_slots = std::atoi(e);
    // MUSE_PREFILL_DUTY (#55): optional pacing for thermally constrained machines, 1..100 percent.
    const char* duty_env = std::getenv("MUSE_PREFILL_DUTY");
    const int duty = duty_env ? std::atoi(duty_env) : 100;
    if (duty < 1 || duty > 100) {
        std::fprintf(stderr, "MUSE_PREFILL_DUTY must be 1..100 percent\n");
        return 2;
    }
    std::string assistant;
    int draft_tokens = 4;
    std::string model_path, tokens_s, mmproj_path, image_path;
    int n_gen = 64, ctx = 8192, chunk = 512, tier_hot = -1;
    bool tier_hot_auto = false;   // --tier-hot auto: calibrate the depth (and draft length) at startup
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
        if (a == "--") break;
        if (a == "--model" || a == "--native") model_path = next();
        else if (a.rfind("--model=", 0) == 0 && a.size() > 8) model_path = a.substr(8);
        else if (a.rfind("--native=", 0) == 0 && a.size() > 9) model_path = a.substr(9);
        else if (a == "--mmproj") mmproj_path = next();
        else if (a == "--image") image_path = next();
        else if (a == "--dflash" || a == "--draft") assistant = next();
        else if (a == "--draft-tokens") {
            const std::string v = next();
            draft_tokens = v == "auto" ? 0 : std::atoi(v.c_str());
        }
        else if (a == "--serve") serve_mode = true;
        else if (a == "--max-context" || a == "--ctx" || a == "--capacity") ctx = std::atoi(next().c_str());
        else if (a == "--max-new" || a == "--max-tokens") n_gen = std::atoi(next().c_str());
        else if (a == "--tokens" || a == "--ids") tokens_s = next();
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
        else if (a == "--gpus" || a == "--batch") {
            if (next() != "1") {
                std::fprintf(stderr, "strata-muse: %s only supports 1 on the Muse runtime\n", a.c_str());
                return 2;
            }
        }
        else if (a == "--split-layer" || a == "--elastic" || a == "--kv-init" || a == "--serve-stdio") {
            std::fprintf(stderr, "strata-muse: %s is not supported by the Muse runtime\n", a.c_str());
            return 2;
        }
        else if (a == "--tier-slots") tier_slots = std::atoi(next().c_str());
        else if (a == "--n") n_gen = std::atoi(next().c_str());
        else if (a == "--chunk" || a == "--prefill") {
            const std::string v = next();
            chunk = v == "auto" ? 512 : std::atoi(v.c_str());
        } else if (a == "--gpu") (void) next();   // applied by strata before the switch (CUDA_VISIBLE_DEVICES)
        else if (a.rfind("--gpu=", 0) == 0 && a.size() > 6) {}
        else if (a == "--tier-hot") {
            const std::string v = next();
            tier_hot_auto = v == "auto";
            tier_hot = tier_hot_auto ? -1 : std::atoi(v.c_str());
        }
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
                                 "[--tier-hot N|auto] [--tier-slots N] [--chunk 512]\n"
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
#if defined(__HIPCC__)
    // All Muse HIP runs use warp32 kernels. Refuse a wave64 device before allocating model weights.
    int device = 0;
    cudaDeviceProp props{};
    if (hipGetDevice(&device) != hipSuccess || cudaGetDeviceProperties(&props, device) != hipSuccess || props.warpSize != 32) {
        std::fprintf(stderr, "strata-muse: Muse Glimmer HIP requires a visible wave32 device\n");
        return 2;
    }
#endif
    Model m;
    std::string err;
    if (tier_hot_auto) {   // calibrate once at startup; the winner reloads below and serves as before
        const int rc = tier_tune(model_path, assistant, tier_slots, kv_mode, chunk, tier_hot, draft_tokens, err);
        if (rc == 1) std::fprintf(stderr, "strata-muse: %s\n", err.c_str());
        if (rc) return rc;
    }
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
                (void) cudaEventCreate(&a), (void) cudaEventCreate(&b);   // MUSE_RAW: best-effort timing
                (void) cudaEventRecord(a);
                k_gemv_iq4_raw<<<((int) w.shape[1] + kGemvRows - 1) / kGemvRows, 32 * kGemvRows>>>(w.d, w.row_bytes, (int) w.shape[0], y,
                                                                                 (int) w.shape[1], g_iq4rp);
                (void) cudaEventRecord(b), (void) cudaEventSynchronize(b);
                if (cudaError_t e = cudaGetLastError()) std::fprintf(stderr, "muse-raw: %s\n", cudaGetErrorString(e));
                float ms = 0;
                (void) cudaEventElapsedTime(&ms, a, b);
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
    std::unique_ptr<DFlash> draft;
    if (!assistant.empty()) {
        CK(cudaMemGetInfo(&free_b, &total_b));
        // The fit check scales with the drafter actually named: its weights plus a fixed workbook margin.
        size_t draft_need = size_t(2100) << 20;
        std::error_code ec;
        if (const auto dsz = std::filesystem::file_size(assistant, ec); !ec && dsz > 0)
            draft_need = dsz + (size_t(72) << 20);
        if (chunk < 16 || chunk > 65535 || draft_tokens < 0 || draft_tokens > 15 ||
            m.n_ff != df::F || free_b < draft_need + size_t(chunk) * 2 * df::N * sizeof(float)) {
            std::fprintf(stderr, "DFlash needs --chunk 16..65535, --draft-tokens 1..15, Muse 1.5 and %zu MiB free (drafter + workspace; %zu MiB free now)\n",
                         draft_need >> 20, free_b >> 20);
            return 2;
        }
        try {
            draft.reset(new DFlash(m, assistant));
            g_dflash = draft.get();
            verify.init(m, draft_tokens ? draft_tokens : 4);
        } catch (const std::exception& e) {
            std::fprintf(stderr, "DFlash: %s\n", e.what());
            return 1;
        }
    }
    CK(cudaMemGetInfo(&free_b, &total_b));
    std::fprintf(stderr, "strata-muse: ready: %s K / V at %d positions, %.2f GiB free of %.2f GiB\n",
                 kv_mode < 3 ? (kv_mode == 0 ? "fp32" : kv_mode == 1 ? "fp16" : "q8") : "q4", ctx, (double) free_b / (1 << 30),
                 (double) total_b / (1 << 30));
    if (draft && draft_tokens == 0) {
        // --draft-tokens auto must also tune in serve mode, before the protocol loop starts. The state is
        // rewound to position 0 after the sweep; every KV cell it wrote is overwritten by the first request.
        int best_n = 4;
        double best_tps = -1.0;
        std::vector<float> tlg((size_t) m.n_vocab);
        for (int n = 2; n <= 7; ++n) {
            verify.init(m, n);
            s.pos = 0;
            g_dflash->span.end = 0;
            forward_batch(m, s, kCalibPrompt, (int) (sizeof(kCalibPrompt) / sizeof(kCalibPrompt[0])), true);
            std::mt19937_64 tune_rng(0);
            const auto t0 = std::chrono::steady_clock::now();
            int got = 0;
            for (int g = 0; g < 24 && s.pos < s.ctx; ++g) {
                CK(cudaMemcpy(tlg.data(), s.logits, tlg.size() * 4, cudaMemcpyDeviceToHost));
                const int id = (int) (std::max_element(tlg.begin(), tlg.end()) - tlg.begin());
                const auto blk = verify.step(m, s, id, 24 - g, tune_rng);
                got += (int) blk.size();
                g += (int) blk.size() - 1;
            }
            const double ms = ms_since(t0);
            const double tps = 1000.0 * (double) got / std::max(1.0, ms);
            std::fprintf(stderr, "draft-tune: n=%d %.2f t/s\n", n, tps);
            if (tps > best_tps) { best_tps = tps; best_n = n; }
        }
        verify.init(m, best_n);
        draft_tokens = best_n;
        s.pos = 0;
        g_dflash->span.end = 0;
        std::fprintf(stderr, "draft-tune: chose n=%d (%.2f t/s)\n", best_n, best_tps);
    }
    if (serve_mode) {
        if (!mmproj_path.empty()) {   // the img= path of the protocol needs the encoder before READY
            g_vision.reset(new strata::glimmer::GlimmerVision());
            std::string verr;
            if (!g_vision->load(mmproj_path, verr)) {
                std::fprintf(stderr, "strata-muse: --mmproj: %s\n", verr.c_str());
                return 1;
            }
            g_vision->set_gemm(&vision_gemm_bridge);
            std::fprintf(stderr, "strata-muse: mmproj loaded on CPU/RAM: %s\n", mmproj_path.c_str());
        }
        return serve(m, s, chunk);
    }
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
                (void) cudaEventCreate(&a);   // MUSE_GBENCH: best-effort timing
                (void) cudaEventCreate(&b);
                (void) cudaEventRecord(a);
                for (int i = 0; i < it; ++i) gemm_rows(w, s.hb, nt == 1 ? ydst : s.fgb, nt);
                (void) cudaEventRecord(b);
                (void) cudaEventSynchronize(b);
                float ms = 0;
                (void) cudaEventElapsedTime(&ms, a, b);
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
            (void) cudaEventCreate(&a);   // MUSE_GBENCH: best-effort timing
            (void) cudaEventCreate(&b);
            (void) cudaEventRecord(a);
            for (int i = 0; i < 60; ++i) gemv_rows(w, s.hb, ydst);
            (void) cudaEventRecord(b);
            (void) cudaEventSynchronize(b);
            float ms = 0;
            (void) cudaEventElapsedTime(&ms, a, b);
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
    std::mt19937_64 rng(0);
    if (!mmproj_path.empty()) {
        g_vision.reset(new strata::glimmer::GlimmerVision());
        std::string verr;
        if (!g_vision->load(mmproj_path, verr)) {
            std::fprintf(stderr, "strata-muse: --mmproj: %s\n", verr.c_str());
            return 1;
        }
        g_vision->set_gemm(&vision_gemm_bridge);
        std::fprintf(stderr, "strata-muse: mmproj loaded on CPU/RAM: %s\n", mmproj_path.c_str());
    }
    if (!image_path.empty()) {
        if (mmproj_path.empty()) {
            std::fprintf(stderr, "strata-muse: --image needs --mmproj\n");
            return 2;
        }
        std::string verr;
        strata::glimmer::VisionImageResult res;
        if (!g_vision->encode_image_file(image_path, res, verr)) {
            std::fprintf(stderr, "strata-muse: --image: %s\n", verr.c_str());
            return 1;
        }
        if (res.proj_dim != (int) m.n_embd) {
            std::fprintf(stderr, "strata-muse: mmproj width %d does not match the model (%d)\n", res.proj_dim,
                         (int) m.n_embd);
            return 1;
        }
        const int64_t image_need = (int64_t) res.n_tokens + 2 + (int64_t) ids.size() + n_gen;
        if (image_need > s.ctx) {
            std::fprintf(stderr,
                         "strata-muse: the image rows, boundary tokens, prompt and its %d new tokens need %lld of %d context positions\n",
                         n_gen, (long long) image_need, s.ctx);
            return 2;
        }
        const int width = (int) m.n_embd;
        const int32_t b0 = image_boundary("MUSE_IMAGE_START", 200080), b1 = image_boundary("MUSE_IMAGE_END", 200081);
        forward_batch(m, s, &b0, 1, false);
        for (int off = 0; off < res.n_tokens && s.pos < s.ctx; off += chunk) {
            const int n = std::min(res.n_tokens - off, std::min(chunk, s.ctx - (int) s.pos));
            forward_batch(m, s, nullptr, n, false, res.emb.data() + (size_t) off * width);
        }
        forward_batch(m, s, &b1, 1, true);
        std::fprintf(stderr, "image tokens=%d grid=%dx%d\n", res.n_tokens, res.nx, res.ny);
    }
    {
        std::size_t i = 0;
        while (i < ids.size() && s.pos < s.ctx) {
            const std::size_t n = std::min(ids.size() - i, std::min((std::size_t) chunk, (std::size_t) (s.ctx - s.pos)));
            const auto start = std::chrono::steady_clock::now();
            forward_batch(m, s, ids.data() + i, (int) n, i + n == ids.size());
            if (duty < 100 && i + n < ids.size())
                std::this_thread::sleep_for((std::chrono::steady_clock::now() - start) * (100 - duty) / duty);
            i += n;
        }
    }
    std::vector<int> gen;
    const int eos_stop = [] { const char* e = std::getenv("MUSE_EOS"); return e && *e ? std::atoi(e) : 200001; }();
    const int eot_stop = [] { const char* e = std::getenv("MUSE_EOT"); return e && *e ? std::atoi(e) : 200008; }();
    std::mt19937_64 greedy_rng;
    const auto t_dec = std::chrono::steady_clock::now();
    for (int g = 0; g < n_gen && s.pos < s.ctx; ++g) {
        CK(cudaMemcpy(lg.data(), s.logits, lg.size() * 4, cudaMemcpyDeviceToHost));
        const int best = (int) (std::max_element(lg.begin(), lg.end()) - lg.begin());
        if (best == eos_stop || best == eot_stop) break;
        if (g_dflash) {
            const auto block = verify.step(m, s, best, n_gen - g, greedy_rng, Sampling{}, {}, eos_stop, eot_stop);
            gen.insert(gen.end(), block.begin(), block.end());
            g += (int) block.size() - 1;
            continue;
        }
        gen.push_back(best);
        forward(m, s, best);
    }
    const double dec_ms = ms_since(t_dec);
    if (g_dflash) std::printf("dflash proposed=%d accepted=%d\n", verify.proposed, verify.accepted);
    std::printf("gen:");
    for (int t : gen) std::printf(" %d", t);
    std::printf("\ndecoded %zu tokens, %.2f t/s\n", gen.size(), 1000.0 * (double) gen.size() / std::max(1.0, dec_ms));
    return 0;
}

}  // namespace strata::museglimmer
