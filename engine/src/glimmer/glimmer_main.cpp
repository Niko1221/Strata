// engine/src/glimmer/glimmer_main.cpp - CLI, --serve-stdio, and #10414 --serve runner for Muse-Glimmer 1.5 GGUF

#include "glimmer_engine.hpp"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <climits>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <iostream>
#include <limits>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace {

using namespace strata::glimmer;

// ---- #10414 line-protocol helpers (ported from engine/src/museglimmer/muse_engine.cu) ----

class Lines {
public:
    static std::shared_ptr<Lines> start() {
        auto lines = std::make_shared<Lines>();
        std::thread([lines] { lines->read(); }).detach();
        return lines;
    }
    bool next(std::string& out) {
        std::unique_lock<std::mutex> lk(m_);
        cv_.wait(lk, [this] { return !q_.empty() || eof_ || quit_seen_; });
        if (q_.empty()) return false;
        out = std::move(q_.front());
        q_.pop_front();
        return true;
    }
    bool eof() {
        std::lock_guard<std::mutex> lk(m_);
        return eof_;
    }
    bool poll_control(std::string& out) {
        std::lock_guard<std::mutex> lk(m_);
        if (q_.empty()) return false;
        if (q_.front() != "STOP") return false;
        out = std::move(q_.front());
        q_.pop_front();
        return true;
    }

private:
    void read() {
        std::string line;
        while (std::getline(std::cin, line)) {
            while (!line.empty() && (line.back() == '\r' || line.back() == '\n')) line.pop_back();
            const bool is_quit = (line == "QUIT");
            {
                std::lock_guard<std::mutex> lk(m_);
                q_.push_back(std::move(line));
                if (is_quit) quit_seen_ = true;
            }
            cv_.notify_all();
            if (is_quit) return;
        }
        {
            std::lock_guard<std::mutex> lk(m_);
            eof_ = true;
        }
        cv_.notify_all();
    }
    std::mutex m_;
    std::condition_variable cv_;
    std::deque<std::string> q_;
    bool eof_ = false;
    bool quit_seen_ = false;
};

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
                o += static_cast<char>(c);
            }
        }
    }
    return o + "\"";
}

bool write_text_file(const std::string& path, const std::string& body, std::string& err) {
    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) { err = "cannot write " + path; return false; }
    const bool ok = std::fwrite(body.data(), 1, body.size(), f) == body.size();
    std::fclose(f);
    if (!ok) err = "short write to " + path;
    return ok;
}

struct TokMeta {
    std::string pre, tmpl;
    std::vector<std::string> tokens, merges;
    std::vector<int64_t> types;
    int64_t bos = -1, eos = -1;
};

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
        if (bad || n > (1u << 26)) { bad = true; return {}; }
        std::string s(static_cast<size_t>(n), '\0');
        if (n && std::fread(&s[0], 1, static_cast<size_t>(n), f) != n) bad = true;
        return s;
    }
    void skip(uint64_t n) {
#ifdef _WIN32
        if (_fseeki64(f, static_cast<long long>(n), SEEK_CUR) != 0) bad = true;
#else
        if (::fseeko(f, static_cast<off_t>(n), SEEK_CUR) != 0) bad = true;
#endif
    }
};

bool read_tokenizer_meta(const std::string& path, TokMeta& t, std::string& err) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) { err = "cannot open " + path; return false; }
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
        default: return 0;
        }
    };
    for (uint64_t i = 0; i < nkv && !c.bad; ++i) {
        const std::string k = c.str();
        const uint32_t ty = c.rd<uint32_t>();
        if (ty == 9) {
            const uint32_t et = c.rd<uint32_t>();
            const uint64_t n = c.rd<uint64_t>();
            const bool want_tok = k == "tokenizer.ggml.tokens";
            const bool want_mrg = k == "tokenizer.ggml.merges";
            const bool want_ty  = k == "tokenizer.ggml.token_type";
            if (want_tok || want_mrg) {
                for (uint64_t j = 0; j < n && !c.bad; ++j) {
                    std::string s = c.str();
                    if (want_tok) t.tokens.push_back(std::move(s));
                    else t.merges.push_back(std::move(s));
                }
            } else if (want_ty) {
                for (uint64_t j = 0; j < n && !c.bad; ++j) t.types.push_back(static_cast<int64_t>(c.rd<uint32_t>()));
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
            const int64_t v = (ty == 4) ? static_cast<int64_t>(c.rd<uint32_t>())
                            : (ty == 5) ? static_cast<int64_t>(c.rd<int32_t>())
                            : (ty == 10) ? static_cast<int64_t>(c.rd<uint64_t>())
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
    if (c.bad) { err = "truncated metadata in " + path; return false; }
    return true;
}

int export_tokenizer(const std::string& path, const std::string& dir) {
    std::string err;
    TokMeta t;
    if (!read_tokenizer_meta(path, t, err) || t.tokens.empty()) {
        std::fprintf(stderr, "strata-glimmer: %s\n", (err.empty() ? "no tokenizer.ggml.tokens" : err).c_str());
        return 1;
    }
    std::error_code ec;
    if (std::filesystem::exists(dir + "/vocab.json", ec)) {
        std::printf("%s already has a tokenizer; nothing written\n", dir.c_str());
        return 0;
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
    std::filesystem::create_directories(dir, ec);
    if (!write_text_file(dir + "/vocab.json", vocab, err) ||
        !write_text_file(dir + "/merges.txt", merges, err) ||
        !write_text_file(dir + "/token_type.json", types, err) ||
        !write_text_file(dir + "/tokenizer.json", cfg, err) ||
        (!t.tmpl.empty() && !write_text_file(dir + "/chat_template.jinja", t.tmpl, err))) {
        std::fprintf(stderr, "strata-glimmer: %s\n", err.c_str());
        return 1;
    }
    std::printf("wrote %s: vocab %zu, merges %zu, token types %zu, template %zu bytes\n",
                dir.c_str(), t.tokens.size(), t.merges.size(), t.types.size(), t.tmpl.size());
    return 0;
}

struct ServeRequest {
    int max_new = 1;
    int pos0_override = -1;
    SampleOptions smp;
    bool ignore_eos = false;
    bool cache_prompt = true;
    std::vector<std::string> images;
    std::vector<int32_t> ids;
};

bool is_strict_json_number(const std::string& s) {
    if (s.empty()) return false;
    size_t i = 0;
    if (s[i] == '-') {
        ++i;
        if (i >= s.size()) return false;
    }
    if (s[i] == '0') {
        ++i;
    } else if (s[i] >= '1' && s[i] <= '9') {
        while (i < s.size() && s[i] >= '0' && s[i] <= '9') ++i;
    } else {
        return false;
    }
    if (i < s.size() && s[i] == '.') {
        ++i;
        if (i >= s.size() || s[i] < '0' || s[i] > '9') return false;
        while (i < s.size() && s[i] >= '0' && s[i] <= '9') ++i;
    }
    if (i < s.size() && (s[i] == 'e' || s[i] == 'E')) {
        ++i;
        if (i < s.size() && (s[i] == '+' || s[i] == '-')) ++i;
        if (i >= s.size() || s[i] < '0' || s[i] > '9') return false;
        while (i < s.size() && s[i] >= '0' && s[i] <= '9') ++i;
    }
    return i == s.size();
}

bool parse_strict_float(const std::string& s, float& out) {
    if (s.empty() || std::isspace(static_cast<unsigned char>(s[0]))) return false;
    size_t idx = (s[0] == '+' || s[0] == '-') ? 1 : 0;
    if (idx + 1 < s.size() && s[idx] == '0' && (s[idx + 1] == 'x' || s[idx + 1] == 'X')) return false;
    errno = 0;
    char* end = nullptr;
    const double d = std::strtod(s.c_str(), &end);
    if (errno != 0 || end != s.c_str() + s.size() || !std::isfinite(d)) return false;
    if (std::fabs(d) > static_cast<double>(std::numeric_limits<float>::max())) return false;
    const float f = static_cast<float>(d);
    if (!std::isfinite(f)) return false;
    out = f;
    return true;
}

bool parse_strict_int(const std::string& s, int& out) {
    if (s.empty() || std::isspace(static_cast<unsigned char>(s[0]))) return false;
    errno = 0;
    char* end = nullptr;
    const long long v = std::strtoll(s.c_str(), &end, 10);
    if (errno != 0 || end != s.c_str() + s.size()) return false;
    if (v < static_cast<long long>(INT_MIN) || v > static_cast<long long>(INT_MAX)) return false;
    out = static_cast<int>(v);
    return true;
}

bool parse_gen(const std::string& line, ServeRequest& r, std::string& err) {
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
    for (std::size_t i = 2; i + 1 < f.size(); ++i) {
        const std::size_t eq = f[i].find('=');
        if (eq == std::string::npos) continue;
        const std::string k = f[i].substr(0, eq), v = f[i].substr(eq + 1);
        if (k == "temperature") r.smp.temperature = static_cast<float>(std::atof(v.c_str()));
        else if (k == "top_p") r.smp.top_p = static_cast<float>(std::atof(v.c_str()));
        else if (k == "top_k") r.smp.top_k = std::atoi(v.c_str());
        else if (k == "min_p") r.smp.min_p = static_cast<float>(std::atof(v.c_str()));
        else if (k == "penalty_repeat") {
            float fv = 0.0f;
            if (!parse_strict_float(v, fv) || fv <= 0.0f) {
                err = "invalid penalty_repeat (must be finite and > 0)";
                return false;
            }
            r.smp.penalty_repeat = fv;
        } else if (k == "penalty_freq") {
            float fv = 0.0f;
            if (!parse_strict_float(v, fv)) {
                err = "invalid penalty_freq (must be finite)";
                return false;
            }
            r.smp.penalty_freq = fv;
        } else if (k == "penalty_present") {
            float fv = 0.0f;
            if (!parse_strict_float(v, fv)) {
                err = "invalid penalty_present (must be finite)";
                return false;
            }
            r.smp.penalty_present = fv;
        } else if (k == "penalty_last_n") {
            int iv = 0;
            if (!parse_strict_int(v, iv)) {
                err = "invalid penalty_last_n (must be an int32 integer)";
                return false;
            }
            r.smp.penalty_last_n = iv;
        } else if (k == "ignore_eos") r.ignore_eos = (v == "1");
        else if (k == "cache_prompt") r.cache_prompt = (v != "0");
        else if (k == "pos0") r.pos0_override = std::atoi(v.c_str());
        else if (k == "image" && !v.empty()) r.images.push_back(v);
        else if (k == "seed") r.smp.seed = std::strtoull(v.c_str(), nullptr, 10);
    }
    r.ids.clear();
    const std::string& last = f.back();
    for (std::size_t i = 0; i < last.size();) {
        const std::size_t c = last.find(',', i);
        const std::string t = last.substr(i, c == std::string::npos ? std::string::npos : c - i);
        if (!t.empty()) {
            const long v = std::strtol(t.c_str(), nullptr, 10);
            if (v < 0 || v > 0x7fffffff) { err = "GEN has a token id outside the int32 range"; return false; }
            r.ids.push_back(static_cast<int32_t>(v));
        }
        if (c == std::string::npos) break;
        i = c + 1;
    }
    if (r.ids.empty()) { err = "GEN had no ids"; return false; }
    if (r.smp.top_p <= 0.0f) r.smp.top_p = 1.0f;
    return true;
}

int run_serve_line_proto(GlimmerEngine& engine, int capacity) {
    const auto& cfg = engine.config();
    if (engine.has_mmproj()) {
        std::printf("INFO images=1 vision_reader=cpu\n");
    }
    std::printf("READY %d stop\n", capacity);
    std::fflush(stdout);
    auto in = Lines::start();
    std::string line;
    while (in->next(line)) {
        if (line.empty()) continue;
        if (line == "QUIT") return 0;
        if (line == "STOP") continue;
        if (line.rfind("PREFILL ", 0) == 0) {
            std::istringstream iss(line.substr(8));
            int pos0 = 0;
            std::string csv;
            if (!(iss >> pos0 >> csv) || pos0 < 0 || csv.empty()) {
                std::printf("ERR PREFILL requires <pos0> <id,id,...>\n");
                std::fflush(stdout);
                continue;
            }
            std::vector<int32_t> pids;
            for (std::size_t i = 0; i < csv.size();) {
                const std::size_t c = csv.find(',', i);
                const std::string t = csv.substr(i, c == std::string::npos ? std::string::npos : c - i);
                if (!t.empty()) pids.push_back(static_cast<int32_t>(std::strtol(t.c_str(), nullptr, 10)));
                if (c == std::string::npos) break;
                i = c + 1;
            }
            if (pids.empty()) {
                std::printf("ERR PREFILL had no ids\n");
                std::fflush(stdout);
                continue;
            }
            try {
                engine.prefill_tokens(pids.data(), static_cast<int>(pids.size()), pos0);
                std::printf("PREFILL_OK %d\n", pos0 + static_cast<int>(pids.size()));
            } catch (const CudaError&) {
                throw;
            } catch (const std::exception& e) {
                std::printf("ERR %s\n", e.what());
            }
            std::fflush(stdout);
            continue;
        }
        if (line.rfind("ENC_IMG ", 0) == 0) {
            std::istringstream iss(line.substr(8));
            int pos0 = 0;
            std::string ipath;
            if (!(iss >> pos0 >> ipath) || pos0 < 0 || ipath.empty()) {
                std::printf("ERR ENC_IMG requires <pos0> <image_path>\n");
                std::fflush(stdout);
                continue;
            }
            try {
                int n_tok = 0;
                std::string verr;
                if (!engine.encode_and_ingest_image(ipath, pos0, n_tok, verr)) {
                    std::printf("ERR %s\n", verr.c_str());
                } else {
                    std::printf("IMG_OK %d\n", n_tok);
                }
            } catch (const CudaError&) {
                throw;
            } catch (const std::exception& e) {
                std::printf("ERR %s\n", e.what());
            }
            std::fflush(stdout);
            continue;
        }
        if (line.rfind("IMG ", 0) == 0) {
            if (!engine.has_mmproj()) {
                std::printf("ERR no_mmproj\n");
                std::fflush(stdout);
                continue;
            }
            // IMG <pos0> <n_tokens> <raw_f32_path>
            std::istringstream iss(line.substr(4));
            int pos0 = 0, n_tok = 0;
            std::string fpath;
            if (!(iss >> pos0 >> n_tok >> fpath) || pos0 < 0 || n_tok <= 0) {
                std::printf("ERR IMG requires <pos0> <n_tokens> <f32_path>\n");
                std::fflush(stdout);
                continue;
            }
            const size_t n_floats = static_cast<size_t>(n_tok) * cfg.n_embd;
            FILE* f = std::fopen(fpath.c_str(), "rb");
            if (!f) {
                std::printf("ERR cannot open image embedding file\n");
                std::fflush(stdout);
                continue;
            }
            std::vector<float> buf(n_floats);
            const size_t got = std::fread(buf.data(), sizeof(float), n_floats, f);
            std::fclose(f);
            if (got != n_floats) {
                std::printf("ERR short read on image embedding file\n");
                std::fflush(stdout);
                continue;
            }
            try {
                engine.ingest_embeddings(buf.data(), n_tok, pos0);
                std::printf("IMG_OK %d\n", n_tok);
            } catch (const CudaError&) {
                throw;
            } catch (const std::exception& e) {
                std::printf("ERR %s\n", e.what());
            }
            std::fflush(stdout);
            continue;
        }
        if (line.rfind("GEN ", 0) != 0) {
            std::printf("ERR this engine serves GEN, STOP and QUIT only (got: %.64s)\n", line.c_str());
            std::fflush(stdout);
            continue;
        }
        ServeRequest r;
        std::string err;
        if (!parse_gen(line, r, err)) {
            std::printf("ERR %s\n", err.c_str());
            std::fflush(stdout);
            continue;
        }
        bool bad = false;
        for (int32_t id : r.ids) bad = bad || id < 0 || id >= cfg.vocab_size;
        if (bad) {
            std::printf("ERR token outside vocabulary\n");
            std::fflush(stdout);
            continue;
        }
        const int req_pos0 = (r.pos0_override >= 0) ? r.pos0_override : 0;
        if (static_cast<int64_t>(req_pos0) + static_cast<int64_t>(r.ids.size()) + r.max_new > capacity) {
            std::printf("ERR the prompt and its %d new tokens need %lld of %d context positions\n",
                        r.max_new,
                        static_cast<long long>(req_pos0) + static_cast<long long>(r.ids.size()) + r.max_new,
                        capacity);
            std::fflush(stdout);
            continue;
        }

        bool cancelled = false;
        long long produced = 0;
        bool hit_eos = false;
        auto control = [&]() -> bool {
            std::string ctl;
            bool stop = false;
            while (in->poll_control(ctl)) {
                stop = true;
            }
            if (stop) cancelled = true;
            return stop;
        };

        const auto t_req_start = std::chrono::steady_clock::now();
        auto req_elapsed_ms = [&]() -> double {
            return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_req_start).count();
        };
        auto emit_pp = [&](int done, int total, int cached_n) {
            const double elapsed_ms = req_elapsed_ms();
            const int worked = std::max(0, done - cached_n);
            const double tok_s = (elapsed_ms > 0.0) ? (worked * 1000.0 / elapsed_ms) : 0.0;
            std::printf("PP %d %d %.1f %.1f\n", done, total, elapsed_ms, tok_s);
            std::fflush(stdout);
        };
        auto finish_img_cancel = [&]() {
            engine.invalidate_cache();
            std::printf("DONE 0 %d %.1f 0.0 cancel 0 0 0\n",
                        static_cast<int>(r.ids.size()), req_elapsed_ms());
            std::fflush(stdout);
        };

        RunStats stats;
        std::vector<int32_t> gen_ids = r.ids;
        std::vector<int32_t> text_hist;
        const std::vector<int32_t>* pen_prompt_ptr = nullptr;
        int gen_pos0 = r.pos0_override;
        int prior_pp_done = 0;
        double prep_ms = 0.0;
        struct ReqInvalidateGuard {
            GlimmerEngine& eng;
            bool active = false;
            ~ReqInvalidateGuard() { if (active) eng.invalidate_cache(); }
            void arm() { active = true; }
            void disarm() { active = false; }
        } img_inv_guard{engine};
        try {
            if (!r.images.empty()) {
                if (!engine.has_mmproj()) {
                    std::printf("ERR no_mmproj\n");
                    std::fflush(stdout);
                    continue;
                }
                // Muse chat_template.jinja emits <|patch|> (200092) for each image part.
                // Replace each <|patch|> with <|image_start|> (200080) + projected embeddings + <|image_end|> (200081).
                constexpr int32_t kPatchId = 200092;
                constexpr int32_t kImgStartId = 200080;
                constexpr int32_t kImgEndId = 200081;
                text_hist.reserve(r.ids.size());
                for (int32_t id : r.ids) {
                    if (id != kPatchId) text_hist.push_back(id);
                }
                pen_prompt_ptr = &text_hist;
                int cur_pos = (r.pos0_override >= 0) ? r.pos0_override : 0;
                size_t img_idx = 0;
                std::vector<int32_t> seg;
                bool img_err = false;
                bool img_cancelled = false;
                for (size_t i = 0; i < r.ids.size(); ++i) {
                    if (r.ids[i] == kPatchId && img_idx < r.images.size()) {
                        seg.push_back(kImgStartId);
                        if (control()) { img_cancelled = true; break; }
                        const int seg_n = static_cast<int>(seg.size());
                        const int rem_after_seg = std::max(1, static_cast<int>(r.ids.size() - i));
                        img_inv_guard.arm();
                        engine.prefill_tokens(seg.data(), seg_n, cur_pos, [&](int cdone, int /*ctotal*/) -> bool {
                            if (control()) return false;
                            const int cur_done = prior_pp_done + cdone;
                            const int cur_total = prior_pp_done + seg_n + rem_after_seg;
                            emit_pp(cur_done, cur_total, 0);
                            return !control();
                        });
                        if (cancelled) { img_cancelled = true; break; }
                        cur_pos += seg_n;
                        prior_pp_done += seg_n;
                        seg.clear();

                        if (control()) { img_cancelled = true; break; }
                        int n_img = 0;
                        std::string verr;
                        const int rem_after_img = std::max(1, static_cast<int>(r.ids.size() - i));
                        if (!engine.encode_and_ingest_image(
                                r.images[img_idx++], cur_pos, n_img, verr,
                                [&](int cdone, int ctotal) -> bool {
                                    if (control()) return false;
                                    const int cur_done = prior_pp_done + cdone;
                                    const int cur_total = prior_pp_done + ctotal + rem_after_img;
                                    emit_pp(cur_done, cur_total, 0);
                                    return !control();
                                })) {
                            if (cancelled) {
                                img_cancelled = true;
                                break;
                            }
                            std::printf("ERR %s\n", verr.c_str());
                            std::fflush(stdout);
                            img_err = true;
                            break;
                        }
                        if (cancelled) { img_cancelled = true; break; }
                        cur_pos += n_img;
                        prior_pp_done += n_img;
                        seg.push_back(kImgEndId);
                    } else {
                        seg.push_back(r.ids[i]);
                    }
                }
                if (img_cancelled) {
                    finish_img_cancel();
                    img_inv_guard.disarm();
                    continue;
                }
                if (img_err) continue;
                if (img_idx == 0) {
                    // Fallback if caller sent image=<path> without <|patch|> placeholder: prepend image before ids.
                    if (control()) {
                        finish_img_cancel();
                        img_inv_guard.disarm();
                        continue;
                    }
                    const int rem_fallback = std::max(1, static_cast<int>(r.ids.size()) + 1);
                    const int32_t is_tok = kImgStartId;
                    img_inv_guard.arm();
                    engine.prefill_tokens(&is_tok, 1, cur_pos++);
                    prior_pp_done += 1;
                    if (control()) {
                        finish_img_cancel();
                        img_inv_guard.disarm();
                        continue;
                    }
                    emit_pp(prior_pp_done, prior_pp_done + rem_fallback, 0);
                    int n_img = 0;
                    std::string verr;
                    if (!engine.encode_and_ingest_image(
                            r.images[0], cur_pos, n_img, verr,
                            [&](int cdone, int ctotal) -> bool {
                                if (control()) return false;
                                const int cur_done = prior_pp_done + cdone;
                                const int cur_total = prior_pp_done + ctotal + rem_fallback;
                                emit_pp(cur_done, cur_total, 0);
                                return !control();
                            })) {
                        if (cancelled) {
                            finish_img_cancel();
                            img_inv_guard.disarm();
                            continue;
                        }
                        std::printf("ERR %s\n", verr.c_str());
                        std::fflush(stdout);
                        continue;
                    }
                    if (cancelled) {
                        finish_img_cancel();
                        img_inv_guard.disarm();
                        continue;
                    }
                    cur_pos += n_img;
                    prior_pp_done += n_img;
                    seg.insert(seg.begin(), kImgEndId);
                }
                gen_ids = std::move(seg);
                gen_pos0 = cur_pos;
                if (static_cast<int64_t>(gen_pos0) + static_cast<int64_t>(gen_ids.size()) + r.max_new > capacity) {
                    std::printf("ERR the prompt with image tokens and its %d new tokens need %lld of %d context positions\n",
                                r.max_new,
                                static_cast<long long>(gen_pos0) + static_cast<long long>(gen_ids.size()) + r.max_new,
                                capacity);
                    std::fflush(stdout);
                    continue;
                }
                prep_ms = req_elapsed_ms();
            }
            bool emitted_resume = false;
            engine.generate(gen_ids, r.max_new, r.smp, r.images.empty() && r.cache_prompt, stats,
                [&](const std::vector<int32_t>& delta) -> bool {
                    if (control()) return false;
                    if (!emitted_resume && stats.cached_tokens > 0) {
                        std::printf("RESUME %d\n", stats.cached_tokens);
                        emitted_resume = true;
                    }
                    for (int32_t id : delta) {
                        std::printf("T %d\n", static_cast<int>(id));
                        ++produced;
                        if (!r.ignore_eos && (id == cfg.eos_id || id == cfg.eot_id)) {
                            hit_eos = true;
                        }
                    }
                    std::fflush(stdout);
                    return !control();
                }, gen_pos0,
                [&](int done, int total, double /*elapsed_ms*/) -> bool {
                    if (control()) return false;
                    if (!emitted_resume && stats.cached_tokens > 0) {
                        std::printf("RESUME %d\n", stats.cached_tokens);
                        emitted_resume = true;
                    }
                    emit_pp(prior_pp_done + done, prior_pp_done + total, stats.cached_tokens);
                    return !control();
                }, pen_prompt_ptr);

            if (!cancelled) img_inv_guard.disarm();

            if (!emitted_resume && stats.cached_tokens > 0) {
                std::printf("RESUME %d\n", stats.cached_tokens);
                emitted_resume = true;
            }
            const char* finish = cancelled ? "cancel" : (hit_eos ? "stop" : "length");
            const double prompt_ms = !r.images.empty()
                                         ? (prep_ms + stats.pp_s * 1000.0)
                                         : (stats.pp_s * 1000.0);
            const double decode_ms = stats.decode_s * 1000.0;
            std::printf("DONE %lld %d %.1f %.1f %s %d %d %d\n",
                        produced, static_cast<int>(r.ids.size()), prompt_ms, decode_ms, finish,
                        stats.drafts_accepted, stats.drafts_offered, stats.cached_tokens);
        } catch (const CudaError&) {
            throw;
        } catch (const std::exception& e) {
            std::printf("ERR %s\n", e.what());
        }
        std::fflush(stdout);
    }
    return 0;
}

// ---- Legacy JSON --serve-stdio helpers ----

bool parse_int_array(const std::string& json, const std::string& key, std::vector<int32_t>& out) {
    out.clear();
    const size_t kpos = json.find("\"" + key + "\"");
    if (kpos == std::string::npos) return false;
    const size_t lb = json.find('[', kpos);
    const size_t rb = json.find(']', lb);
    if (lb == std::string::npos || rb == std::string::npos) return false;
    const char* p = json.c_str() + lb + 1;
    const char* end = json.c_str() + rb;
    while (p < end) {
        while (p < end && (std::isspace((unsigned char)*p) || *p == ',')) ++p;
        if (p >= end) break;
        char* next = nullptr;
        long v = std::strtol(p, &next, 10);
        if (next == p) return false;
        out.push_back(static_cast<int32_t>(v));
        p = next;
    }
    return !out.empty();
}

bool json_skip_ws(const std::string& s, size_t& i) {
    while (i < s.size() && std::isspace(static_cast<unsigned char>(s[i]))) ++i;
    return i < s.size();
}

bool json_parse_hex4(const std::string& s, size_t& i, uint32_t& out) {
    if (i + 4 > s.size()) return false;
    uint32_t v = 0;
    for (int k = 0; k < 4; ++k) {
        const char ch = s[i++];
        v <<= 4;
        if (ch >= '0' && ch <= '9') v |= static_cast<uint32_t>(ch - '0');
        else if (ch >= 'a' && ch <= 'f') v |= static_cast<uint32_t>(ch - 'a' + 10);
        else if (ch >= 'A' && ch <= 'F') v |= static_cast<uint32_t>(ch - 'A' + 10);
        else return false;
    }
    out = v;
    return true;
}

void json_append_utf8(std::string& out, uint32_t cp) {
    if (cp <= 0x7Fu) {
        out.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7FFu) {
        out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else if (cp <= 0xFFFFu) {
        out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else {
        out.push_back(static_cast<char>(0xF0u | (cp >> 18)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    }
}

bool json_parse_string(const std::string& s, size_t& i, std::string& out) {
    if (i >= s.size() || s[i] != '"') return false;
    ++i;
    out.clear();
    while (i < s.size()) {
        const char c = s[i++];
        if (c == '\\') {
            if (i >= s.size()) return false;
            const char e = s[i++];
            switch (e) {
            case '"':  out.push_back('"'); break;
            case '\\': out.push_back('\\'); break;
            case '/':  out.push_back('/'); break;
            case 'b':  out.push_back('\b'); break;
            case 'f':  out.push_back('\f'); break;
            case 'n':  out.push_back('\n'); break;
            case 'r':  out.push_back('\r'); break;
            case 't':  out.push_back('\t'); break;
            case 'u': {
                uint32_t cp = 0;
                if (!json_parse_hex4(s, i, cp)) return false;
                if (cp >= 0xD800u && cp <= 0xDBFFu) {
                    if (i + 2 > s.size() || s[i] != '\\' || s[i + 1] != 'u') return false;
                    i += 2;
                    uint32_t low = 0;
                    if (!json_parse_hex4(s, i, low) || low < 0xDC00u || low > 0xDFFFu) return false;
                    cp = 0x10000u + (((cp - 0xD800u) << 10) | (low - 0xDC00u));
                } else if (cp >= 0xDC00u && cp <= 0xDFFFu) {
                    return false;
                }
                json_append_utf8(out, cp);
                break;
            }
            default:
                return false;
            }
        } else if (c == '"') {
            return true;
        } else {
            out.push_back(c);
        }
    }
    return false;
}

bool json_skip_value(const std::string& s, size_t& i) {
    if (!json_skip_ws(s, i)) return false;
    if (s[i] == '"') {
        std::string tmp;
        return json_parse_string(s, i, tmp);
    }
    if (s[i] == '{' || s[i] == '[') {
        const char open = s[i];
        const char close = (open == '{') ? '}' : ']';
        int depth = 1;
        ++i;
        while (i < s.size() && depth > 0) {
            if (s[i] == '"') {
                std::string tmp;
                if (!json_parse_string(s, i, tmp)) return false;
            } else if (s[i] == '{' || s[i] == '[') {
                ++depth;
                ++i;
            } else if (s[i] == '}' || s[i] == ']') {
                --depth;
                ++i;
                if (depth == 0 && s[i - 1] != close) return false;
            } else {
                ++i;
            }
        }
        return depth == 0;
    }
    while (i < s.size() && s[i] != ',' && s[i] != '}' && s[i] != ']' &&
           !std::isspace(static_cast<unsigned char>(s[i]))) {
        ++i;
    }
    return true;
}

// Parse a top-level JSON object key whose value must satisfy strict JSON number grammar
// and be followed by ',' or '}'.
bool get_json_num_token(const std::string& json, const std::string& key, std::string& out, bool& bad_syntax) {
    bad_syntax = false;
    size_t i = 0;
    if (!json_skip_ws(json, i) || json[i] != '{') return false;
    ++i;
    while (json_skip_ws(json, i)) {
        if (json[i] == '}') return false;
        std::string k;
        if (!json_parse_string(json, i, k)) {
            bad_syntax = true;
            return false;
        }
        if (!json_skip_ws(json, i) || json[i] != ':') {
            bad_syntax = true;
            return false;
        }
        ++i;
        if (!json_skip_ws(json, i)) {
            bad_syntax = true;
            return false;
        }
        const size_t val_start = i;
        if (!json_skip_value(json, i)) {
            bad_syntax = true;
            return false;
        }
        const size_t val_end = i;
        if (!json_skip_ws(json, i) || (json[i] != ',' && json[i] != '}')) {
            if (k == key) {
                bad_syntax = true;
                return false;
            }
            bad_syntax = true;
            return false;
        }
        if (k == key) {
            out = json.substr(val_start, val_end - val_start);
            if (!is_strict_json_number(out)) {
                bad_syntax = true;
                return false;
            }
            return true;
        }
        if (json[i] == '}') return false;
        ++i;
    }
    return false;
}

bool get_json_num(const std::string& json, const std::string& key, double& out) {
    const size_t kpos = json.find("\"" + key + "\"");
    if (kpos == std::string::npos) return false;
    const size_t col = json.find(':', kpos + key.size() + 2);
    if (col == std::string::npos) return false;
    const char* p = json.c_str() + col + 1;
    while (*p && std::isspace((unsigned char)*p)) ++p;
    if (!*p || (*p != '-' && !std::isdigit((unsigned char)*p))) return false;
    char* end = nullptr;
    out = std::strtod(p, &end);
    return end != p;
}

bool get_json_bool(const std::string& json, const std::string& key, bool def) {
    const size_t kpos = json.find("\"" + key + "\"");
    if (kpos == std::string::npos) return def;
    const size_t col = json.find(':', kpos + key.size() + 2);
    if (col == std::string::npos) return def;
    const char* p = json.c_str() + col + 1;
    while (*p && std::isspace((unsigned char)*p)) ++p;
    if (std::strncmp(p, "true", 4) == 0) return true;
    if (std::strncmp(p, "false", 5) == 0) return false;
    return def;
}

void print_usage() {
    std::cerr << "Usage:\n"
              << "  strata-glimmer --model MODEL.gguf [--draft DRAFT.gguf] [--gpus 1|2] [--capacity N]\n"
              << "                 [--kv fp16|q8_0|q5_0|q4_0] [--elastic 0|1] [--kv-init N] [--batch N]\n"
              << "                 [--split-layer N] [--mmproj PATH] [--mmproj-ram 0|1]\n"
              << "                 [--ids 200000,1,...] [--max-tokens N] [--temp T] [--serve] [--serve-stdio]\n"
              << "  strata-glimmer --export-tokenizer MODEL.gguf DIR\n";
}

} // namespace

int main(int argc, char** argv) {
    try {
        std::string model_path;
        std::string draft_path;
        int gpus = 1;
        int capacity = 4096;
        int max_tokens = 128;
        bool serve_line_proto = false;
        bool serve_stdio = false;
        for (int i = 1; i < argc; ++i) {
            if (std::string(argv[i]) == "--serve") serve_line_proto = true;
        }
        std::vector<std::string> unknown_args;
        std::string kv_arg = "fp16";
        bool elastic = false;
        int kv_init_tokens = 4096;
        std::string mmproj_path;
        bool mmproj_keep_ram = true;
        int image_cache_mib = 512;
        std::string image_cache_dir;
        int image_cache_disk_mib = 2048;
        int image_cache_disk_days = 30;
        int split_layer = 0;
        int max_batch = 1;
        std::vector<int32_t> cli_ids;
        SampleOptions cli_opts;

        for (int i = 1; i < argc; ++i) {
            std::string a = argv[i];
            if (a == "--export-tokenizer" && i + 2 < argc) return export_tokenizer(argv[i + 1], argv[i + 2]);
            else if (a == "--model" && i + 1 < argc) model_path = argv[++i];
            else if (a == "--draft" && i + 1 < argc) draft_path = argv[++i];
            else if (a == "--gpus" && i + 1 < argc) gpus = std::stoi(argv[++i]);
            else if ((a == "--capacity" || a == "--max-context") && i + 1 < argc) capacity = std::stoi(argv[++i]);
            else if (a == "--max-tokens" && i + 1 < argc) max_tokens = std::stoi(argv[++i]);
            else if (a == "--kv" && i + 1 < argc) kv_arg = argv[++i];
            else if (a == "--elastic" && i + 1 < argc) {
                std::string v = argv[++i];
                elastic = (v == "1" || v == "on" || v == "true");
            }
            else if (a == "--kv-init" && i + 1 < argc) kv_init_tokens = std::max(256, std::stoi(argv[++i]));
            else if (a == "--mmproj" && i + 1 < argc) mmproj_path = argv[++i];
            else if (a == "--mmproj-ram" && i + 1 < argc) mmproj_keep_ram = (std::stoi(argv[++i]) != 0);
            else if (a == "--image-cache-mib" && i + 1 < argc) image_cache_mib = std::max(0, std::stoi(argv[++i]));
            else if (a == "--image-cache-dir" && i + 1 < argc) image_cache_dir = argv[++i];
            else if (a == "--image-cache-disk-mib" && i + 1 < argc) image_cache_disk_mib = std::max(0, std::stoi(argv[++i]));
            else if (a == "--image-cache-disk-days" && i + 1 < argc) image_cache_disk_days = std::max(0, std::stoi(argv[++i]));
            else if (a == "--split-layer" && i + 1 < argc) split_layer = std::max(0, std::stoi(argv[++i]));
            else if (a == "--batch" && i + 1 < argc) max_batch = std::max(1, std::min(64, std::stoi(argv[++i])));
            else if (a == "--temp" && i + 1 < argc) cli_opts.temperature = std::stof(argv[++i]);
            else if (a == "--serve") serve_line_proto = true;
            else if (a == "--serve-stdio") serve_stdio = true;
            else if (a == "--ids" && i + 1 < argc) {
                std::stringstream ss(argv[++i]);
                std::string tok;
                while (std::getline(ss, tok, ',')) {
                    if (!tok.empty()) cli_ids.push_back(std::stoi(tok));
                }
            } else if (a == "--help" || a == "-h") {
                print_usage();
                return 0;
            } else {
                if (serve_line_proto) {
                    unknown_args.push_back(a);
                } else {
                    std::cerr << "Unknown argument: " << a << "\n";
                    print_usage();
                    return 2;
                }
            }
        }
        for (const auto& ua : unknown_args) {
            std::fprintf(stderr, "[glimmer] ignoring unknown argument in --serve mode: %s\n", ua.c_str());
        }

        if (model_path.empty()) {
            print_usage();
            return 2;
        }

        KvMode kv_mode = KvMode::Fp16;
        if (kv_arg == "q8_0" || kv_arg == "q8" || kv_arg == "Q8_0" || kv_arg == "Q8") kv_mode = KvMode::Q8_0;
        else if (kv_arg == "q5_0" || kv_arg == "q5" || kv_arg == "Q5_0" || kv_arg == "Q5") kv_mode = KvMode::Q5_0;
        else if (kv_arg == "q4_0" || kv_arg == "q4" || kv_arg == "Q4_0" || kv_arg == "Q4") kv_mode = KvMode::Q4_0;
        else if (kv_arg != "fp16" && kv_arg != "f16" && kv_arg != "FP16" && kv_arg != "F16") {
            std::cerr << "Unknown --kv value: " << kv_arg << " (expected fp16, f16, q8_0, q8, q5_0, q5, q4_0, or q4)\n";
            return 2;
        }

        GlimmerEngine engine(model_path, draft_path, gpus, capacity, kv_mode, elastic, kv_init_tokens,
                             mmproj_path, mmproj_keep_ram,
                             image_cache_mib, image_cache_dir, image_cache_disk_mib, image_cache_disk_days,
                             split_layer,
                             max_batch);
        for (int d = 0; d < gpus; ++d) {
            std::fprintf(stderr, "rank %d device bytes %zu (%.2f GiB)\n",
                         d, engine.device_bytes(d), engine.device_bytes(d) / (1024.0 * 1024.0 * 1024.0));
        }

        if (serve_line_proto) {
            return run_serve_line_proto(engine, capacity);
        }

        if (serve_stdio) {
            std::cout << "{\"ready\":true,\"capacity\":" << capacity << ",\"batch\":" << max_batch << "}" << std::endl;
            std::string line;
            while (std::getline(std::cin, line)) {
                if (line.empty()) continue;
                // Continuous-batching JSON request: {"batch":[{"ids":[...],"max_tokens":128}, ...]}
                const size_t bpos = line.find("\"batch\"");
                if (bpos != std::string::npos) {
                    const size_t arr = line.find('[', bpos);
                    if (arr == std::string::npos) {
                        std::cout << "{\"error\":\"invalid batch\"}" << std::endl;
                        continue;
                    }
                    std::vector<BatchReq> reqs;
                    size_t cur = arr + 1;
                    int slot_idx = 0;
                    bool ok_b = true;
                    while (cur < line.size()) {
                        const size_t ob = line.find('{', cur);
                        if (ob == std::string::npos) break;
                        const size_t cb = line.find('}', ob);
                        if (cb == std::string::npos) { ok_b = false; break; }
                        const std::string obj = line.substr(ob, cb - ob + 1);
                        BatchReq br;
                        br.slot = slot_idx++;
                        if (!parse_int_array(obj, "ids", br.prompt_ids) || br.prompt_ids.empty()) {
                            ok_b = false;
                            break;
                        }
                        double bv = 0.0;
                        br.max_tokens = get_json_num(obj, "max_tokens", bv) ? static_cast<int>(bv) : max_tokens;
                        if (get_json_num(obj, "temperature", bv)) br.opts.temperature = static_cast<float>(bv);
                        br.reuse_prefix = get_json_bool(obj, "reuse_prefix", false);
                        reqs.push_back(std::move(br));
                        cur = cb + 1;
                    }
                    if (!ok_b || reqs.empty()) {
                        std::cout << "{\"error\":\"invalid batch items\"}" << std::endl;
                        continue;
                    }
                    try {
                        auto bres = engine.generate_batch(reqs);
                        long long total_gen = 0;
                        double wall_s = 0.0, dec_s = 0.0, pp_s = 0.0;
                        for (const auto& br : bres) {
                            total_gen += br.stats.generated_tokens;
                            wall_s = std::max(wall_s, br.stats.wall_s);
                            dec_s = std::max(dec_s, br.stats.decode_s);
                            pp_s = std::max(pp_s, br.stats.pp_s);
                        }
                        const double agg_tok_s = (dec_s > 0.0) ? (total_gen / dec_s) : 0.0;
                        std::cout << "{\"batch_results\":[";
                        for (size_t i = 0; i < bres.size(); ++i) {
                            if (i) std::cout << ",";
                            std::cout << "{\"slot\":" << bres[i].slot
                                      << ",\"ids\":[";
                            for (size_t j = 0; j < bres[i].ids.size(); ++j) {
                                if (j) std::cout << ",";
                                std::cout << bres[i].ids[j];
                            }
                            std::cout << "],\"tok_s\":" << bres[i].stats.tok_s
                                      << ",\"rounds\":" << bres[i].stats.rounds << "}";
                        }
                        std::cout << "],\"total_gen\":" << total_gen
                                  << ",\"pp_s\":" << pp_s
                                  << ",\"decode_s\":" << dec_s
                                  << ",\"wall_s\":" << wall_s
                                  << ",\"agg_tok_s\":" << agg_tok_s << "}" << std::endl;
                    } catch (const std::exception& e) {
                        std::cout << "{\"error\":\"" << e.what() << "\"}" << std::endl;
                    }
                    continue;
                }
                std::vector<int32_t> ids;
                if (!parse_int_array(line, "ids", ids)) {
                    std::cout << "{\"error\":\"invalid ids\"}" << std::endl;
                    continue;
                }
                double v = 0.0;
                int lim = max_tokens;
                if (get_json_num(line, "max_tokens", v)) lim = static_cast<int>(v);
                SampleOptions opts;
                if (get_json_num(line, "temperature", v)) opts.temperature = static_cast<float>(v);
                if (get_json_num(line, "top_k", v)) opts.top_k = static_cast<int>(v);
                if (get_json_num(line, "top_p", v)) opts.top_p = static_cast<float>(v);
                if (get_json_num(line, "min_p", v)) opts.min_p = static_cast<float>(v);
                std::string raw_tok;
                bool bad_json = false;
                const bool has_pr = get_json_num_token(line, "penalty_repeat", raw_tok, bad_json);
                if (bad_json) {
                    std::cout << "{\"error\":\"invalid penalty_repeat\"}" << std::endl;
                    continue;
                }
                if (has_pr) {
                    float fv = 0.0f;
                    if (!parse_strict_float(raw_tok, fv) || fv <= 0.0f) {
                        std::cout << "{\"error\":\"invalid penalty_repeat\"}" << std::endl;
                        continue;
                    }
                    opts.penalty_repeat = fv;
                }
                const bool has_pf = get_json_num_token(line, "penalty_freq", raw_tok, bad_json);
                if (bad_json) {
                    std::cout << "{\"error\":\"invalid penalty_freq\"}" << std::endl;
                    continue;
                }
                if (has_pf) {
                    float fv = 0.0f;
                    if (!parse_strict_float(raw_tok, fv)) {
                        std::cout << "{\"error\":\"invalid penalty_freq\"}" << std::endl;
                        continue;
                    }
                    opts.penalty_freq = fv;
                }
                const bool has_pp = get_json_num_token(line, "penalty_present", raw_tok, bad_json);
                if (bad_json) {
                    std::cout << "{\"error\":\"invalid penalty_present\"}" << std::endl;
                    continue;
                }
                if (has_pp) {
                    float fv = 0.0f;
                    if (!parse_strict_float(raw_tok, fv)) {
                        std::cout << "{\"error\":\"invalid penalty_present\"}" << std::endl;
                        continue;
                    }
                    opts.penalty_present = fv;
                }
                const bool has_pln = get_json_num_token(line, "penalty_last_n", raw_tok, bad_json);
                if (bad_json) {
                    std::cout << "{\"error\":\"invalid penalty_last_n\"}" << std::endl;
                    continue;
                }
                if (has_pln) {
                    int iv = 0;
                    if (!parse_strict_int(raw_tok, iv)) {
                        std::cout << "{\"error\":\"invalid penalty_last_n\"}" << std::endl;
                        continue;
                    }
                    opts.penalty_last_n = iv;
                }
                if (get_json_num(line, "seed", v)) opts.seed = static_cast<uint64_t>(v);
                const bool stream = get_json_bool(line, "stream", false);
                const bool feedback = get_json_bool(line, "feedback", false);
                const bool reuse = get_json_bool(line, "reuse", true);

                RunStats stats;
                auto gen = engine.generate(ids, lim, opts, reuse, stats,
                    [&](const std::vector<int32_t>& delta) -> bool {
                        if (!stream) return true;
                        std::cout << "{\"delta\":[";
                        for (size_t i = 0; i < delta.size(); ++i) {
                            if (i) std::cout << ",";
                            std::cout << delta[i];
                        }
                        std::cout << "]}" << std::endl;
                        if (feedback) {
                            std::string fb;
                            if (!std::getline(std::cin, fb) || fb == "stop") return false;
                        }
                        return true;
                    });

                std::cout << "{\"ids\":[";
                for (size_t i = 0; i < gen.size(); ++i) {
                    if (i) std::cout << ",";
                    std::cout << gen[i];
                }
                std::cout << "],\"n\":" << stats.prompt_tokens
                          << ",\"cached_tokens\":" << stats.cached_tokens
                          << ",\"setup_s\":" << stats.setup_s
                          << ",\"pp_s\":" << stats.pp_s
                          << ",\"seconds\":" << stats.decode_s
                          << ",\"rounds\":" << stats.rounds
                          << ",\"ms\":" << (stats.rounds > 0 ? stats.decode_s * 1000.0 / stats.rounds : 0.0)
                          << ",\"tok_s\":" << stats.tok_s
                          << ",\"wall_s\":" << stats.wall_s << "}" << std::endl;
            }
            return 0;
        }

        if (cli_ids.empty()) cli_ids = {engine.config().bos_id};
        RunStats stats;
        auto gen = engine.generate(cli_ids, max_tokens, cli_opts, false, stats);
        std::printf("prompt=%d generated=%d pp_s=%.4f decode_s=%.4f tok_s=%.2f wall_s=%.4f\nids:",
                    stats.prompt_tokens, stats.generated_tokens, stats.pp_s, stats.decode_s,
                    stats.tok_s, stats.wall_s);
        for (int32_t id : gen) std::printf(" %d", id);
        std::printf("\n");
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "FAIL " << e.what() << "\n";
        return 1;
    }
}
