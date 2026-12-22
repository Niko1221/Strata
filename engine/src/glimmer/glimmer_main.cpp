// engine/src/glimmer/glimmer_main.cpp - CLI, --serve-stdio, and #10414 --serve runner for Muse-Glimmer 1.5 GGUF

#include "glimmer_engine.hpp"
#include "glimmer_plan.hpp"
#include "glimmer_protocol.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <climits>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif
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
    bool next(std::string& out, bool block = true, uint64_t* out_seq = nullptr) {
        std::unique_lock<std::mutex> lk(m_);
        if (block) {
            cv_.wait(lk, [this] { return !q_.empty() || eof_ || quit_seen_; });
        }
        if (q_.empty()) return false;
        out = std::move(q_.front().text);
        if (out_seq) *out_seq = q_.front().seq;
        q_.pop_front();
        return true;
    }
    bool eof() {
        std::lock_guard<std::mutex> lk(m_);
        return eof_;
    }
    bool quit_seen() {
        std::lock_guard<std::mutex> lk(m_);
        return quit_seen_;
    }
    bool stop_requested_since(uint64_t req_seq) {
        std::lock_guard<std::mutex> lk(m_);
        return stop_ && stop_seq_ > req_seq;
    }
    bool take_stop_since(uint64_t req_seq) {
        std::lock_guard<std::mutex> lk(m_);
        if (stop_ && stop_seq_ > req_seq) {
            stop_ = false;
            return true;
        }
        return false;
    }
    void clear_stop_before(uint64_t req_seq) {
        std::lock_guard<std::mutex> lk(m_);
        if (stop_seq_ <= req_seq) stop_ = false;
    }
    bool poll_stop_since(uint64_t req_seq, std::string& out) {
        std::lock_guard<std::mutex> lk(m_);
        if (stop_ && stop_seq_ > req_seq) {
            stop_ = false;
            out = "STOP";
            return true;
        }
        return false;
    }
    void drain_bstop(std::vector<std::pair<int, uint64_t>>& out_stops) {
        std::lock_guard<std::mutex> lk(m_);
        while (!bstop_q_.empty()) {
            out_stops.push_back(bstop_q_.front());
            bstop_q_.pop_front();
        }
    }

private:
    struct Item {
        std::string text;
        uint64_t seq = 0;
    };
    void read() {
        std::string line;
        while (std::getline(std::cin, line)) {
            while (!line.empty() && (line.back() == '\r' || line.back() == '\n')) line.pop_back();
            if (line == "STOP") {
                std::lock_guard<std::mutex> lk(m_);
                stop_seq_ = ++seq_;
                stop_ = true;
                cv_.notify_all();
                continue;
            }
            if (line.rfind("BSTOP ", 0) == 0) {
                std::string arg = line.substr(6);
                while (!arg.empty() && arg.front() == ' ') arg.erase(arg.begin());
                errno = 0;
                char* end = nullptr;
                const long long v = std::strtoll(arg.c_str(), &end, 10);
                if (!arg.empty() && errno == 0 && end == arg.c_str() + arg.size() &&
                    v >= 0 && v <= INT_MAX) {
                    std::lock_guard<std::mutex> lk(m_);
                    bstop_q_.push_back({static_cast<int>(v), ++seq_});
                }
                cv_.notify_all();
                continue;
            }
            if (line.rfind("BYIELD", 0) == 0) {
                continue;
            }
            const bool is_quit = (line == "QUIT");
            {
                std::lock_guard<std::mutex> lk(m_);
                q_.push_back({std::move(line), ++seq_});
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
    std::deque<Item> q_;
    std::deque<std::pair<int, uint64_t>> bstop_q_;
    uint64_t seq_ = 0;
    uint64_t stop_seq_ = 0;
    bool stop_ = false;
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

FILE* open_binary_utf8(const std::string& path) {
#ifdef _WIN32
    const int wlen = MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, nullptr, 0);
    if (wlen <= 0) return nullptr;
    std::wstring wpath(static_cast<size_t>(wlen), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, &wpath[0], wlen);
    return _wfopen(wpath.c_str(), L"rb");
#else
    return std::fopen(path.c_str(), "rb");
#endif
}

bool read_tokenizer_meta(const std::string& path, TokMeta& t, std::string& err) {
    FILE* f = open_binary_utf8(path);
    if (!f) { err = "cannot open " + path; return false; }
    struct FileCloser { void operator()(FILE* p) const noexcept { if (p) std::fclose(p); } };
    std::unique_ptr<FILE, FileCloser> f_owner(f);
    Cur c{f};
    char magic[4];
    if (std::fread(magic, 1, 4, f) != 4 || std::memcmp(magic, "GGUF", 4) != 0) {
        err = path + " is not a GGUF file";
        return false;
    }
    const uint32_t ver = c.rd<uint32_t>();
    if (c.bad || ver != 3u) {
        err = path + " unsupported GGUF version " + std::to_string(ver) + " (expected 3)";
        return false;
    }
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
                if (et != 8) {
                    err = "metadata array '" + k + "' must have STRING elements";
                    return false;
                }
                for (uint64_t j = 0; j < n && !c.bad; ++j) {
                    std::string s = c.str();
                    if (want_tok) t.tokens.push_back(std::move(s));
                    else t.merges.push_back(std::move(s));
                }
            } else if (want_ty) {
                if (et != 4 && et != 5) {
                    err = "metadata array '" + k + "' must have U32/I32 elements";
                    return false;
                }
                for (uint64_t j = 0; j < n && !c.bad; ++j) {
                    const int64_t v = (et == 4) ? static_cast<int64_t>(c.rd<uint32_t>())
                                                : static_cast<int64_t>(c.rd<int32_t>());
                    t.types.push_back(v);
                }
            } else if (et == 8) {
                for (uint64_t j = 0; j < n && !c.bad; ++j) (void) c.str();
            } else {
                const uint64_t elem_sz = value_size(et);
                if (elem_sz == 0) {
                    err = "unsupported metadata array element type for " + k;
                    return false;
                }
                if (n > std::numeric_limits<uint64_t>::max() / elem_sz) {
                    err = "metadata array byte size overflow for " + k;
                    return false;
                }
                c.skip(n * elem_sz);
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
            return false;
        }
    }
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

bool parse_strict_u64(const std::string& s, uint64_t& out) {
    if (s.empty() || !std::isdigit(static_cast<unsigned char>(s[0]))) return false;
    errno = 0;
    char* end = nullptr;
    const unsigned long long v = std::strtoull(s.c_str(), &end, 10);
    if (errno != 0 || end != s.c_str() + s.size()) return false;
    out = static_cast<uint64_t>(v);
    return true;
}

bool parse_strict_csv_ids(const std::string& csv, std::vector<int32_t>& out, std::string& err) {
    out.clear();
    if (csv.empty()) { err = "empty token id list"; return false; }
    for (std::size_t i = 0;;) {
        const std::size_t c = csv.find(',', i);
        const std::string t = csv.substr(i, c == std::string::npos ? std::string::npos : c - i);
        int iv = 0;
        if (t.empty() || !parse_strict_int(t, iv) || iv < 0) {
            err = "invalid token id in CSV list";
            out.clear();
            return false;
        }
        out.push_back(static_cast<int32_t>(iv));
        if (c == std::string::npos) break;
        i = c + 1;
    }
    if (out.empty()) { err = "had no ids"; return false; }
    return true;
}

std::string decode_wire_path(const std::string& raw) {
    // Single-pass decode matching muse_kind/hy4_kind encode_path: %25, %20, %0A, %0D, %09.
    std::string out;
    out.reserve(raw.size());
    for (std::size_t i = 0; i < raw.size(); ++i) {
        if (raw[i] == '%' && i + 2 < raw.size()) {
            const char h1 = raw[i + 1];
            const char h2 = raw[i + 2];
            if (h1 == '2' && h2 == '5') { out.push_back('%'); i += 2; continue; }
            if (h1 == '2' && h2 == '0') { out.push_back(' '); i += 2; continue; }
            if (h1 == '0' && (h2 == 'A' || h2 == 'a')) { out.push_back('\n'); i += 2; continue; }
            if (h1 == '0' && (h2 == 'D' || h2 == 'd')) { out.push_back('\r'); i += 2; continue; }
            if (h1 == '0' && h2 == '9') { out.push_back('\t'); i += 2; continue; }
        }
        out.push_back(raw[i]);
    }
    return out;
}

bool parse_strict_bool(const std::string& s, bool& out) {
    if (s == "1" || s == "on" || s == "true") { out = true; return true; }
    if (s == "0" || s == "off" || s == "false") { out = false; return true; }
    return false;
}

bool parse_gpu_list(const std::string& list, int& out_count, std::string& out_normalized) {
    if (list.empty()) return false;
    std::vector<int> seen;
    std::string norm;
    std::size_t i = 0;
    for (;;) {
        const std::size_t comma = list.find(',', i);
        const std::string part = list.substr(i, comma == std::string::npos ? std::string::npos : comma - i);
        int dev = -1;
        if (part.empty() || !parse_strict_int(part, dev) || dev < 0) return false;
        if (std::find(seen.begin(), seen.end(), dev) != seen.end()) return false;
        seen.push_back(dev);
        if (!norm.empty()) norm.push_back(',');
        norm += std::to_string(dev);
        if (comma == std::string::npos) break;
        i = comma + 1;
    }
    if (seen.empty()) return false;
    out_count = static_cast<int>(seen.size());
    out_normalized = std::move(norm);
    return true;
}

int cli_option_arity(const std::string& a) {
    if (a == "--export-tokenizer") return 2;
    if (a == "--model" || a == "--native" || a == "--draft" ||
        a == "--tier-hot" || a == "--tier-slots" || a == "--chunk" || a == "--draft-tokens" ||
        a == "--gpus" || a == "--gpu" || a == "--capacity" || a == "--max-context" ||
        a == "--max-tokens" || a == "--kv" || a == "--elastic" || a == "--kv-init" ||
        a == "--mmproj" || a == "--mmproj-ram" || a == "--image-cache-mib" ||
        a == "--image-cache-dir" || a == "--image-cache-disk-mib" ||
        a == "--image-cache-disk-days" || a == "--split-layer" || a == "--batch" ||
        a == "--temp" || a == "--ids") {
        return 1;
    }
    return 0;
}

bool prescan_serve_flag(int argc, char** argv) {
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--") break;
        if (a == "--serve") return true;
        i += cli_option_arity(a);
    }
    return false;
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
    if (!parse_strict_int(f[1], r.max_new) || r.max_new < 1) {
        err = "GEN max_new must be an integer >= 1";
        return false;
    }
    for (std::size_t i = 2; i + 1 < f.size(); ++i) {
        const std::size_t eq = f[i].find('=');
        if (eq == std::string::npos) { err = "GEN option missing '='"; return false; }
        const std::string k = f[i].substr(0, eq), v = f[i].substr(eq + 1);
        if (k == "temperature") {
            if (!parse_strict_float(v, r.smp.temperature)) { err = "invalid temperature"; return false; }
        } else if (k == "top_p") {
            if (!parse_strict_float(v, r.smp.top_p)) { err = "invalid top_p"; return false; }
        } else if (k == "top_k") {
            if (!parse_strict_int(v, r.smp.top_k)) { err = "invalid top_k"; return false; }
        } else if (k == "min_p") {
            if (!parse_strict_float(v, r.smp.min_p)) { err = "invalid min_p"; return false; }
        } else if (k == "penalty_repeat") {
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
        } else if (k == "pen_from") {
            int iv = 0;
            if (!parse_strict_int(v, iv) || iv < 0) {
                err = "invalid pen_from (must be an int32 >= 0)";
                return false;
            }
            r.smp.pen_from = iv;
        } else if (k == "ignore_eos") r.ignore_eos = (v == "1");
        else if (k == "cache_prompt") r.cache_prompt = (v != "0");
        else if (k == "pos0") {
            if (!parse_strict_int(v, r.pos0_override) || r.pos0_override < 0) {
                err = "invalid pos0";
                return false;
            }
        } else if (k == "image" && !v.empty()) {
            if (v.find('\r') != std::string::npos || v.find('\n') != std::string::npos) {
                err = "image path must not contain raw CR/LF";
                return false;
            }
            r.images.push_back(decode_wire_path(v));
        }
        else if (k == "seed") {
            if (!parse_strict_u64(v, r.smp.seed)) { err = "invalid seed"; return false; }
        }
    }
    if (!parse_strict_csv_ids(f.back(), r.ids, err)) {
        err = "GEN: " + err;
        return false;
    }
    if (r.smp.pen_from >= 0 && static_cast<size_t>(r.smp.pen_from) > r.ids.size()) {
        err = "invalid pen_from (exceeds prompt length)";
        return false;
    }
    r.smp.ignore_eos = r.ignore_eos;
    if (r.smp.top_p <= 0.0f) r.smp.top_p = 1.0f;
    return true;
}

bool parse_bgen(const std::string& line, int& out_slot, ServeRequest& r, std::string& err) {
    const size_t sp1 = line.find(' ');
    if (sp1 == std::string::npos) { err = "BGEN: missing slot"; return false; }
    size_t i = sp1;
    while (i < line.size() && line[i] == ' ') ++i;
    const size_t s_start = i;
    while (i < line.size() && line[i] != ' ') ++i;
    if (i == s_start || !parse_strict_int(line.substr(s_start, i - s_start), out_slot)) {
        err = "BGEN: invalid slot";
        return false;
    }
    if (i >= line.size()) { err = "BGEN: missing max_new and ids"; return false; }
    return parse_gen("GEN" + line.substr(i), r, err);
}

int run_serve_line_proto(GlimmerEngine& engine, int capacity) {
    const auto& cfg = engine.config();
    const int n_slots = engine.max_batch();
    const int slot_cap = (n_slots > 1) ? engine.slot_capacity() : capacity;
    if (n_slots > 1) {
        std::printf("INFO batch_slots=%d slot_cache=1\n", n_slots);
    }
    if (engine.has_mmproj()) {
        std::printf("INFO images=1 vision_reader=cpu vision_image_size=%d vision_patch_size=%d vision_merge_size=%d\n",
                    engine.vision_image_size(), engine.vision_patch_size(), engine.vision_merge_size());
    }
    std::printf("READY %d stop\n", slot_cap);
    std::fflush(stdout);
    auto in = Lines::start();

    struct BatchSlot {
        bool active = false;
        bool stop = false;
        bool ignore_eos = false;
        uint64_t adm_seq = 0;
        int32_t x = 0;
        int pos = 0;
        long long produced = 0;
        long long max_new = 0;
        SampleOptions smp;
        std::mt19937_64 rng;
        std::vector<int32_t> pen_hist;
        std::chrono::steady_clock::time_point t0;
    };
    std::vector<BatchSlot> bslots(static_cast<size_t>(std::max(1, n_slots)));
    std::vector<uint64_t> pending_bstop_seq(static_cast<size_t>(std::max(1, n_slots)), 0);
    int n_active = 0;
    int read_windows = 1;
    if (const char* v = std::getenv("GLIMMER_READ_WINDOWS")) {
        read_windows = std::max(0, std::min(64, std::atoi(v)));
    }
    auto apply_bstop = [&]() {
        std::vector<std::pair<int, uint64_t>> stops;
        in->drain_bstop(stops);
        for (const auto& [s, sseq] : stops) {
            if (s >= 0 && s < static_cast<int>(bslots.size())) {
                if (bslots[s].active && sseq > bslots[s].adm_seq) {
                    bslots[s].stop = true;
                } else if (sseq > pending_bstop_seq[s]) {
                    pending_bstop_seq[s] = sseq;
                }
            }
        }
    };
    auto ms_since = [](std::chrono::steady_clock::time_point t0) -> double {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    };
    auto window = [&]() {
        apply_bstop();
        if (n_active == 0) return;
        // Finalize already-stopped slots before launching the next decode step.
        bool finalized_any = false;
        for (int b = 0; b < n_slots; ++b) {
            auto& sl = bslots[b];
            if (sl.active && sl.stop) {
                std::printf("BDONE %d %lld cancel %.1f\n", b, sl.produced, ms_since(sl.t0));
                sl.active = false;
                sl.stop = false;
                --n_active;
                finalized_any = true;
            }
        }
        if (n_active == 0) {
            if (finalized_any) std::fflush(stdout);
            return;
        }
        std::vector<int> act;
        std::vector<GlimmerEngine::BatchStepSlot> step_slots;
        act.reserve(static_cast<size_t>(n_active));
        step_slots.reserve(static_cast<size_t>(n_active));
        for (int b = 0; b < n_slots; ++b) {
            if (!bslots[b].active) continue;
            act.push_back(b);
            auto& sl = bslots[b];
            step_slots.push_back({b, sl.pos, sl.x, &sl.smp, &sl.rng, &sl.pen_hist});
        }
        std::vector<int32_t> next_toks;
        engine.batch_decode_step(step_slots, next_toks);
        apply_bstop();
        for (size_t k = 0; k < act.size(); ++k) {
            const int b = act[k];
            auto& sl = bslots[b];
            const int32_t y = next_toks[k];
            std::printf("BT %d %d\n", b, static_cast<int>(y));
            ++sl.produced;
            ++sl.pos;
            if (sl.smp.penalties_active()) sl.pen_hist.push_back(y);
            const bool hit_eos = !sl.ignore_eos && (y == cfg.eos_id || y == cfg.eot_id);
            const char* fin = hit_eos ? "stop"
                            : sl.stop ? "cancel"
                            : (sl.produced >= sl.max_new) ? "length"
                            : (sl.pos >= slot_cap) ? "length"
                            : nullptr;
            if (fin) {
                std::printf("BDONE %d %lld %s %.1f\n", b, sl.produced, fin, ms_since(sl.t0));
                sl.active = false;
                sl.stop = false;
                --n_active;
            } else {
                sl.x = y;
            }
        }
        std::fflush(stdout);
    };

    std::string line;
    uint64_t line_seq = 0;
    for (;;) {
        apply_bstop();
        if (!in->next(line, n_active == 0, &line_seq)) {
            if (n_active == 0) {
                if (in->eof() || in->quit_seen()) return 0;
                continue;
            }
            window();
            continue;
        }
        if (line.empty()) {
            if (n_active > 0) window();
            continue;
        }
        if (line == "QUIT") {
            // Bare QUIT preserves FIFO ordering: drain active batch slots cleanly before exit.
            while (n_active > 0) window();
            return 0;
        }
        if (line == "STOP") continue;
        if (line.rfind("BGEN ", 0) == 0) {
            int slot = -1;
            ServeRequest r;
            std::string err;
            if (!parse_bgen(line, slot, r, err)) {
                std::printf("ERR %s\n", err.c_str());
                std::fflush(stdout);
                if (n_active > 0) window();
                continue;
            }
            if (n_slots < 2 || slot < 0 || slot >= n_slots) {
                std::printf("ERR invalid batch slot %d (--batch %d)\n", slot, n_slots);
                std::fflush(stdout);
                if (n_active > 0) window();
                continue;
            }
            if (bslots[slot].active) {
                std::printf("ERR BGEN: no such free slot (--batch %d)\n", n_slots);
                std::fflush(stdout);
                if (n_active > 0) window();
                continue;
            }
            constexpr int32_t kPatchId = kMuseGlimmerDescriptor.kPatchTokenId;
            std::size_t b_placeholders = 0;
            for (int32_t id : r.ids) {
                if (id == kPatchId) ++b_placeholders;
            }
            if (const char* ph_err = image_placeholder_error(b_placeholders, r.images.size())) {
                std::printf("ERR %s\n", ph_err);
                std::fflush(stdout);
                if (n_active > 0) window();
                continue;
            }
            if (!r.images.empty()) {
                std::printf("ERR images not supported in batch slots\n");
                std::fflush(stdout);
                if (n_active > 0) window();
                continue;
            }
            if (r.pos0_override > 0) {
                std::printf("ERR pos0 override not supported in batch slots\n");
                std::fflush(stdout);
                if (n_active > 0) window();
                continue;
            }
            bool bad = false;
            for (int32_t id : r.ids) bad = bad || id < 0 || id >= cfg.vocab_size;
            if (bad) {
                std::printf("ERR token outside vocabulary\n");
                std::fflush(stdout);
                if (n_active > 0) window();
                continue;
            }
            if (static_cast<int64_t>(r.ids.size()) + r.max_new > slot_cap) {
                std::printf("ERR prompt (%zu tokens) + max_new (%d) exceeds slot capacity (%d)\n",
                            r.ids.size(), r.max_new, slot_cap);
                std::fflush(stdout);
                if (n_active > 0) window();
                continue;
            }
            in->clear_stop_before(line_seq);
            auto bgen_stopped = [&]() -> bool {
                return in->stop_requested_since(line_seq) ||
                       pending_bstop_seq[slot] > line_seq;
            };
            if (bgen_stopped()) {
                (void) in->take_stop_since(line_seq);
                if (pending_bstop_seq[slot] > line_seq) pending_bstop_seq[slot] = 0;
                emit_done16(0, r.ids.size(), 0.0, 0.0, "cancel", 0, 0, 0, 0);
                std::printf("BADM %d 0\n", slot);
                std::fflush(stdout);
                if (n_active > 0) window();
                continue;
            }
            std::mt19937_64 rng(r.smp.seed ? r.smp.seed : 42ULL);
            std::vector<int32_t> pen_hist;
            int32_t first_tok = 0;
            int reused = 0, fresh = 0, last_done = 0;
            double pp_ms = 0.0;
            bool emitted_bresume = false;
            try {
                const bool ok = engine.prefill_slot(
                    slot, r.ids, r.max_new, r.smp, r.cache_prompt,
                    rng, pen_hist, first_tok, reused, fresh, pp_ms,
                    [&](int done, int total, double elapsed_ms) -> bool {
                        last_done = done;
                        if (!emitted_bresume && reused > 0) {
                            std::printf("RESUME %d\n", reused);
                            emitted_bresume = true;
                        }
                        const int worked = std::max(0, done - reused);
                        const double tok_s = (elapsed_ms > 0.0) ? (worked * 1000.0 / elapsed_ms) : 0.0;
                        std::printf("PP %d %d %.1f %.1f\n", done, total, elapsed_ms, tok_s);
                        std::fflush(stdout);
                        apply_bstop();
                        if (n_active > 0 && done < total) {
                            for (int w = 0; w < read_windows && n_active > 0; ++w) window();
                        }
                        if (bgen_stopped() && done < total) return false;
                        return true;
                    });
                if (!ok) {
                    (void) in->take_stop_since(line_seq);
                    if (pending_bstop_seq[slot] > line_seq) pending_bstop_seq[slot] = 0;
                    const int got = std::max(0, last_done - reused);
                    emit_done16(0, r.ids.size(), pp_ms, 0.0, "cancel", 0, 0, reused, got);
                    std::printf("BADM %d 0\n", slot);
                    std::fflush(stdout);
                    if (n_active > 0) window();
                    continue;
                }
                if (!emitted_bresume && reused > 0) {
                    std::printf("RESUME %d\n", reused);
                    emitted_bresume = true;
                }
                std::printf("T %d\n", static_cast<int>(first_tok));
                const bool hit_eos = !r.ignore_eos && (first_tok == cfg.eos_id || first_tok == cfg.eot_id);
                const bool bstop_pending = (pending_bstop_seq[slot] > line_seq);
                const bool cancelled_now = in->take_stop_since(line_seq) || bstop_pending;
                if (bstop_pending) pending_bstop_seq[slot] = 0;
                const char* fin = hit_eos ? "stop" : (cancelled_now ? "cancel" : "length");
                const bool cont = !hit_eos && !cancelled_now && (r.max_new > 1) &&
                                  (static_cast<int>(r.ids.size()) < slot_cap);
                emit_done16(1, r.ids.size(), pp_ms, 0.0, cont ? "length" : fin, 0, 0, reused, fresh);
                if (cont) {
                    BatchSlot& sl = bslots[slot];
                    sl.active = true;
                    sl.stop = false;
                    sl.ignore_eos = r.ignore_eos;
                    sl.adm_seq = line_seq;
                    sl.x = first_tok;
                    sl.pos = static_cast<int>(r.ids.size());
                    sl.produced = 1;
                    sl.max_new = r.max_new;
                    sl.smp = r.smp;
                    sl.rng = rng;
                    sl.pen_hist = std::move(pen_hist);
                    sl.t0 = std::chrono::steady_clock::now();
                    ++n_active;
                }
                std::printf("BADM %d %d\n", slot, cont ? 1 : 0);
                std::fflush(stdout);
            } catch (const CudaError&) {
                throw;
            } catch (const std::exception& e) {
                std::printf("ERR %s\n", e.what());
                std::fflush(stdout);
            }
            if (n_active > 0) window();
            continue;
        }
        if (n_active > 0) {
            std::printf("ERR batch slots are active; use BGEN/BSTOP\n");
            std::fflush(stdout);
            window();
            continue;
        }
        if (line.rfind("PREFILL ", 0) == 0) {
            std::istringstream iss(line.substr(8));
            std::string pos0_s, csv, extra;
            int pos0 = 0;
            if (!(iss >> pos0_s >> csv) || (iss >> extra) ||
                !parse_strict_int(pos0_s, pos0) || pos0 < 0 || csv.empty()) {
                std::printf("ERR PREFILL requires <pos0> <id,id,...>\n");
                std::fflush(stdout);
                continue;
            }
            std::vector<int32_t> pids;
            std::string csv_err;
            if (!parse_strict_csv_ids(csv, pids, csv_err)) {
                std::printf("ERR PREFILL: %s\n", csv_err.c_str());
                std::fflush(stdout);
                continue;
            }
            bool bad_tok = false;
            for (int32_t id : pids) bad_tok = bad_tok || id < 0 || id >= cfg.vocab_size;
            if (bad_tok) {
                std::printf("ERR token outside vocabulary\n");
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
            std::string pos0_s, n_tok_s, fpath;
            int pos0 = 0, n_tok = 0;
            if (!(iss >> pos0_s >> n_tok_s >> fpath) ||
                !parse_strict_int(pos0_s, pos0) || !parse_strict_int(n_tok_s, n_tok) ||
                pos0 < 0 || n_tok <= 0 || fpath.empty()) {
                std::printf("ERR IMG requires <pos0> <n_tokens> <f32_path>\n");
                std::fflush(stdout);
                continue;
            }
            if (pos0 > capacity || n_tok > capacity - pos0) {
                std::printf("ERR IMG range exceeds context capacity\n");
                std::fflush(stdout);
                continue;
            }
            if (cfg.n_embd <= 0 ||
                static_cast<size_t>(n_tok) > std::numeric_limits<size_t>::max() / static_cast<size_t>(cfg.n_embd) ||
                static_cast<size_t>(n_tok) * static_cast<size_t>(cfg.n_embd) >
                    std::numeric_limits<size_t>::max() / sizeof(float)) {
                std::printf("ERR IMG size overflow\n");
                std::fflush(stdout);
                continue;
            }
            try {
                const size_t n_floats = static_cast<size_t>(n_tok) * static_cast<size_t>(cfg.n_embd);
                FILE* raw_f = std::fopen(fpath.c_str(), "rb");
                if (!raw_f) {
                    std::printf("ERR cannot open image embedding file\n");
                    std::fflush(stdout);
                    continue;
                }
                struct FileCloser { void operator()(FILE* p) const noexcept { if (p) std::fclose(p); } };
                std::unique_ptr<FILE, FileCloser> f_owner(raw_f);
                std::vector<float> buf(n_floats);
                const size_t got = std::fread(buf.data(), sizeof(float), n_floats, f_owner.get());
                f_owner.reset();
                if (got != n_floats) {
                    std::printf("ERR short read on image embedding file\n");
                    std::fflush(stdout);
                    continue;
                }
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

        // Validate image placeholders and framing tokens before any KV write for every request.
        constexpr int32_t kPatchId = kMuseGlimmerDescriptor.kPatchTokenId;
        constexpr int32_t kImgStartId = kMuseGlimmerDescriptor.kImageStartTokenId;
        constexpr int32_t kImgEndId = kMuseGlimmerDescriptor.kImageEndTokenId;
        std::size_t placeholders = 0;
        for (int32_t id : r.ids) {
            if (id == kPatchId) ++placeholders;
        }
        if (const char* ph_err = image_placeholder_error(placeholders, r.images.size())) {
            std::printf("ERR %s\n", ph_err);
            std::fflush(stdout);
            continue;
        }
        if (!r.images.empty()) {
            if (!engine.has_mmproj()) {
                std::printf("ERR no_mmproj\n");
                std::fflush(stdout);
                continue;
            }
            if (kImgStartId < 0 || kImgStartId >= cfg.vocab_size ||
                kImgEndId < 0 || kImgEndId >= cfg.vocab_size) {
                std::printf("ERR image framing token outside vocabulary\n");
                std::fflush(stdout);
                continue;
            }
        }

        in->clear_stop_before(line_seq);
        bool cancelled = false;
        long long produced = 0;
        bool hit_eos = false;
        int last_pp_done = 0;
        auto control = [&]() -> bool {
            if (cancelled) return true;
            std::string ctl;
            bool stop = false;
            while (in->poll_stop_since(line_seq, ctl)) {
                stop = true;
            }
            if (stop) cancelled = true;
            return cancelled;
        };

        const auto t_req_start = std::chrono::steady_clock::now();
        auto req_elapsed_ms = [&]() -> double {
            return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_req_start).count();
        };
        auto emit_pp = [&](int done, int total, int cached_n) {
            last_pp_done = done;
            const double elapsed_ms = req_elapsed_ms();
            const int worked = std::max(0, done - cached_n);
            const double tok_s = (elapsed_ms > 0.0) ? (worked * 1000.0 / elapsed_ms) : 0.0;
            std::printf("PP %d %d %.1f %.1f\n", done, total, elapsed_ms, tok_s);
            std::fflush(stdout);
        };
        auto finish_img_cancel = [&]() {
            engine.invalidate_cache();
            emit_done16(0, r.ids.size(), req_elapsed_ms(), 0.0, "cancel", 0, 0, 0, last_pp_done);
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
                // Muse chat_template.jinja emits <|patch|> (200092) for each image part.
                // Replace each <|patch|> with <|image_start|> (200080) + projected embeddings + <|image_end|> (200081).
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
            const size_t report_prompt = !r.images.empty()
                                             ? static_cast<size_t>(gen_pos0) + gen_ids.size()
                                             : r.ids.size();
            const int fresh_n = std::max(0, (cancelled ? last_pp_done : static_cast<int>(report_prompt)) - stats.cached_tokens);
            emit_done16(produced, report_prompt, prompt_ms, decode_ms, finish,
                        stats.drafts_accepted, stats.drafts_offered, stats.cached_tokens, fresh_n);
        } catch (const CudaError&) {
            throw;
        } catch (const std::exception& e) {
            std::printf("ERR %s\n", e.what());
        }
        std::fflush(stdout);
    }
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
        const char* tok_start = p;
        while (p < end && *p != ',' && !std::isspace((unsigned char)*p)) ++p;
        const std::string tok(tok_start, static_cast<size_t>(p - tok_start));
        int iv = 0;
        if (!is_strict_json_number(tok) || !parse_strict_int(tok, iv) || iv < 0) return false;
        out.push_back(static_cast<int32_t>(iv));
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
        } else if (static_cast<unsigned char>(c) < 0x20u) {
            return false;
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
        std::vector<char> stack;
        stack.push_back((s[i] == '{') ? '}' : ']');
        ++i;
        while (i < s.size() && !stack.empty()) {
            if (s[i] == '"') {
                std::string tmp;
                if (!json_parse_string(s, i, tmp)) return false;
            } else if (s[i] == '{' || s[i] == '[') {
                stack.push_back((s[i] == '{') ? '}' : ']');
                ++i;
            } else if (s[i] == '}' || s[i] == ']') {
                if (stack.back() != s[i]) return false;
                stack.pop_back();
                ++i;
            } else {
                ++i;
            }
        }
        return stack.empty();
    }
    const size_t start = i;
    while (i < s.size() && s[i] != ',' && s[i] != '}' && s[i] != ']' &&
           !std::isspace(static_cast<unsigned char>(s[i]))) {
        ++i;
    }
    if (i == start) return false;
    const std::string tok = s.substr(start, i - start);
    return tok == "true" || tok == "false" || tok == "null" || is_strict_json_number(tok);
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

// (strict JSON number parsing uses get_json_num_token + is_strict_json_number)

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
              << "  strata-glimmer --model MODEL.gguf [--draft DRAFT.gguf] [--gpus 1|2] [--gpu LIST] [--capacity N]\n"
              << "                 [--kv fp16|q8_0|q5_0|q4_0] [--elastic 0|1] [--kv-init N] [--batch N]\n"
              << "                 [--split-layer N] [--mmproj PATH] [--mmproj-ram 0|1]\n"
#ifdef STRATA_USE_HIP
              << "                 [--tier-hot N] [--tier-slots N] [--chunk N] [--draft-tokens N]\n"
#endif
              << "                 [--ids 200000,1,...] [--max-tokens N] [--temp T] [--serve] [--serve-stdio]\n"
              << "  strata-glimmer --export-tokenizer MODEL.gguf DIR\n";
}

} // namespace

namespace strata::glimmer {
int run_cli(int argc, char** argv) {
    try {
        std::string model_path;
        std::string draft_path;
        std::string gpu_list_arg;
        int gpus = 1;
        int capacity = 4096;
        int max_tokens = 128;
        bool serve_line_proto = prescan_serve_flag(argc, argv);
        bool serve_stdio = false;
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
        HipOptions hip;
        int split_layer = 0;
        int max_batch = 1;
        std::vector<int32_t> cli_ids;
        SampleOptions cli_opts;

        auto require_arg = [&](int& idx, const std::string& flag, std::string& out) -> bool {
            if (idx + 1 >= argc) {
                std::cerr << "Missing value for " << flag << "\n";
                return false;
            }
            out = argv[++idx];
            return true;
        };
        auto require_int = [&](int& idx, const std::string& flag, int min_val, int& dst) -> bool {
            std::string val;
            if (!require_arg(idx, flag, val)) return false;
            int iv = 0;
            if (!parse_strict_int(val, iv) || iv < min_val) {
                std::cerr << "Invalid " << flag << " value: " << val << "\n";
                return false;
            }
            dst = iv;
            return true;
        };
        auto require_bool = [&](int& idx, const std::string& flag, bool& dst) -> bool {
            std::string val;
            if (!require_arg(idx, flag, val)) return false;
            if (!parse_strict_bool(val, dst)) {
                std::cerr << "Invalid " << flag << " value: " << val << " (expected 1|on|true or 0|off|false)\n";
                return false;
            }
            return true;
        };

        for (int i = 1; i < argc; ++i) {
            const std::string a = argv[i];
            if (a == "--") {
                break;
            } else if (a == "--export-tokenizer") {
                if (i + 2 >= argc) {
                    std::cerr << "Missing arguments for --export-tokenizer MODEL.gguf DIR\n";
                    return 2;
                }
                return export_tokenizer(argv[i + 1], argv[i + 2]);
            }
            else if (a == "--glimmer") {}
            else if (a == "--model" || a == "--native") {
                if (!require_arg(i, a, model_path)) return 2;
            }
            else if (a.rfind("--model=", 0) == 0) model_path = a.substr(8);
            else if (a.rfind("--native=", 0) == 0) model_path = a.substr(9);
            else if (a == "--draft") {
                if (!require_arg(i, a, draft_path)) return 2;
            }
#ifdef STRATA_USE_HIP
            else if (a == "--tier-hot") {
                if (!require_int(i, a, -1, hip.hot_layers)) return 2;
            }
            else if (a == "--tier-slots") {
                if (!require_int(i, a, 1, hip.slots)) return 2;
            }
            else if (a == "--chunk") {
                if (!require_int(i, a, 1, hip.chunk)) return 2;
            }
            else if (a == "--draft-tokens") {
                if (!require_int(i, a, 1, hip.draft_tokens)) return 2;
            }
#endif
            else if (a == "--gpus") {
                if (!require_int(i, a, 1, gpus)) return 2;
            }
            else if (a == "--gpu") {
                std::string gl;
                if (!require_arg(i, a, gl)) return 2;
                if (!parse_gpu_list(gl, gpus, gpu_list_arg)) {
                    std::cerr << "Invalid --gpu list: " << gl << " (expected unique comma-separated device indices)\n";
                    return 2;
                }
            }
            else if (a.rfind("--gpu=", 0) == 0) {
                const std::string gl = a.substr(6);
                if (!parse_gpu_list(gl, gpus, gpu_list_arg)) {
                    std::cerr << "Invalid --gpu list: " << gl << " (expected unique comma-separated device indices)\n";
                    return 2;
                }
            }
            else if (a == "--capacity" || a == "--max-context") {
                if (!require_int(i, a, 1, capacity)) return 2;
            }
            else if (a == "--max-tokens") {
                if (!require_int(i, a, 0, max_tokens)) return 2;
            }
            else if (a == "--kv") {
                if (!require_arg(i, a, kv_arg)) return 2;
            }
            else if (a.rfind("--kv=", 0) == 0) kv_arg = a.substr(5);
            else if (a == "--elastic") {
                if (!require_bool(i, a, elastic)) return 2;
            }
            else if (a == "--kv-init") {
                if (!require_int(i, a, 1, kv_init_tokens)) return 2;
            }
            else if (a == "--mmproj") {
                if (!require_arg(i, a, mmproj_path)) return 2;
            }
            else if (a == "--mmproj-ram") {
                if (!require_bool(i, a, mmproj_keep_ram)) return 2;
            }
            else if (a == "--image-cache-mib") {
                if (!require_int(i, a, 0, image_cache_mib)) return 2;
            }
            else if (a == "--image-cache-dir") {
                if (!require_arg(i, a, image_cache_dir)) return 2;
            }
            else if (a == "--image-cache-disk-mib") {
                if (!require_int(i, a, 0, image_cache_disk_mib)) return 2;
            }
            else if (a == "--image-cache-disk-days") {
                if (!require_int(i, a, 0, image_cache_disk_days)) return 2;
            }
            else if (a == "--split-layer") {
                if (!require_int(i, a, 0, split_layer)) return 2;
            }
            else if (a == "--batch") {
                std::string val;
                if (!require_arg(i, a, val)) return 2;
                if (!parse_strict_int(val, max_batch)) {
                    std::cerr << "Invalid --batch value: " << val << "\n";
                    return 2;
                }
            }
            else if (a == "--temp") {
                std::string val;
                if (!require_arg(i, a, val)) return 2;
                if (!parse_strict_float(val, cli_opts.temperature)) {
                    std::cerr << "Invalid --temp value: " << val << "\n";
                    return 2;
                }
            }
            else if (a == "--serve") serve_line_proto = true;
            else if (a == "--serve-stdio") serve_stdio = true;
            else if (a == "--ids") {
                std::string csv;
                if (!require_arg(i, a, csv)) return 2;
                std::string csv_err;
                if (!parse_strict_csv_ids(csv, cli_ids, csv_err)) {
                    std::cerr << "Invalid --ids value: " << csv_err << "\n";
                    return 2;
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
        GlimmerLaunchConfig launch_cfg;
        launch_cfg.target_gguf = model_path;
        launch_cfg.draft_gguf = draft_path;
        launch_cfg.gpus = gpus;
        launch_cfg.max_context = capacity;
        launch_cfg.kv_mode = kv_mode;
        launch_cfg.elastic = elastic;
        launch_cfg.kv_init_tokens = kv_init_tokens;
        launch_cfg.mmproj_path = mmproj_path;
        launch_cfg.mmproj_keep_ram = mmproj_keep_ram;
        launch_cfg.image_cache_mib = image_cache_mib;
        launch_cfg.image_cache_dir = image_cache_dir;
        launch_cfg.image_cache_disk_mib = image_cache_disk_mib;
        launch_cfg.image_cache_disk_days = image_cache_disk_days;
        launch_cfg.split_layer = split_layer;
        launch_cfg.max_batch = max_batch;
        launch_cfg.hip = hip;

        const PlanCheck launch_chk = validate_launch_config(launch_cfg);
        if (!launch_chk) {
            std::cerr << launch_chk.reason << " (got --batch " << max_batch
                      << ", --kv " << kv_arg << ", --elastic " << (elastic ? 1 : 0) << ")\n";
            return 2;
        }

        if (!gpu_list_arg.empty()) {
#if defined(STRATA_USE_HIP) || defined(STRATA_HIP_GFX906)
            constexpr const char* kVisVar = "HIP_VISIBLE_DEVICES";
#else
            constexpr const char* kVisVar = "CUDA_VISIBLE_DEVICES";
#endif
            const char* prev = std::getenv(kVisVar);
            if (prev && *prev && gpu_list_arg != prev) {
                std::fprintf(stderr, "[glimmer] %s already set to '%s'; applying --gpu=%s\n",
                             kVisVar, prev, gpu_list_arg.c_str());
            }
#ifdef _WIN32
            _putenv_s("CUDA_DEVICE_ORDER", "PCI_BUS_ID");
            _putenv_s(kVisVar, gpu_list_arg.c_str());
#else
            setenv("CUDA_DEVICE_ORDER", "PCI_BUS_ID", 1);
            setenv(kVisVar, gpu_list_arg.c_str(), 1);
#endif
        }

        GlimmerEngine engine(launch_cfg);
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
                bool has_batch_key = false;
                size_t batch_arr_pos = 0;
                {
                    size_t i = 0;
                    if (json_skip_ws(line, i) && line[i] == '{') {
                        ++i;
                        bool first_k = true;
                        while (json_skip_ws(line, i) && line[i] != '}') {
                            if (!first_k) {
                                if (line[i] != ',') { has_batch_key = false; break; }
                                ++i;
                                if (!json_skip_ws(line, i) || line[i] == '}') { has_batch_key = false; break; }
                            }
                            first_k = false;
                            std::string k;
                            if (!json_parse_string(line, i, k) || !json_skip_ws(line, i) || line[i] != ':') {
                                has_batch_key = false; break;
                            }
                            ++i;
                            if (!json_skip_ws(line, i)) { has_batch_key = false; break; }
                            if (k == "batch") {
                                has_batch_key = true;
                                batch_arr_pos = i;
                                break;
                            }
                            if (!json_skip_value(line, i)) { has_batch_key = false; break; }
                        }
                    }
                }
                if (has_batch_key) {
                    size_t i = batch_arr_pos;
                    bool ok_b = (i < line.size() && line[i] == '[');
                    if (ok_b) ++i;
                    std::vector<BatchReq> reqs;
                    int slot_idx = 0;
                    auto parse_u64 = [](const std::string& s, uint64_t& out) -> bool {
                        if (s.empty() || !std::isdigit(static_cast<unsigned char>(s[0]))) return false;
                        errno = 0;
                        char* end = nullptr;
                        const unsigned long long v = std::strtoull(s.c_str(), &end, 10);
                        if (errno != 0 || end != s.c_str() + s.size()) return false;
                        out = static_cast<uint64_t>(v);
                        return true;
                    };
                    bool first_item = true;
                    while (ok_b && json_skip_ws(line, i) && line[i] != ']') {
                        if (!first_item) {
                            if (line[i] != ',') { ok_b = false; break; }
                            ++i;
                            if (!json_skip_ws(line, i) || line[i] == ']') { ok_b = false; break; }
                        }
                        first_item = false;
                        if (line[i] != '{') { ok_b = false; break; }
                        ++i;
                        BatchReq br;
                        br.slot = slot_idx++;
                        br.max_tokens = max_tokens;
                        br.reuse_prefix = false;
                        bool first_f = true;
                        while (ok_b && json_skip_ws(line, i) && line[i] != '}') {
                            if (!first_f) {
                                if (line[i] != ',') { ok_b = false; break; }
                                ++i;
                                if (!json_skip_ws(line, i) || line[i] == '}') { ok_b = false; break; }
                            }
                            first_f = false;
                            std::string k;
                            if (!json_parse_string(line, i, k) || !json_skip_ws(line, i) || line[i] != ':') {
                                ok_b = false; break;
                            }
                            ++i;
                            if (!json_skip_ws(line, i)) { ok_b = false; break; }
                            if (k == "ids") {
                                if (line[i] != '[') { ok_b = false; break; }
                                ++i;
                                br.prompt_ids.clear();
                                bool first_id = true;
                                while (ok_b && json_skip_ws(line, i) && line[i] != ']') {
                                    if (!first_id) {
                                        if (line[i] != ',') { ok_b = false; break; }
                                        ++i;
                                        if (!json_skip_ws(line, i) || line[i] == ']') { ok_b = false; break; }
                                    }
                                    first_id = false;
                                    const size_t vs = i;
                                    if (!json_skip_value(line, i)) { ok_b = false; break; }
                                    int idv = 0;
                                    const std::string id_tok = line.substr(vs, i - vs);
                                    if (!is_strict_json_number(id_tok) || !parse_strict_int(id_tok, idv) || idv < 0) { ok_b = false; break; }
                                    br.prompt_ids.push_back(idv);
                                }
                                if (!ok_b || i >= line.size() || line[i] != ']') { ok_b = false; break; }
                                ++i;
                            } else if (k == "reuse_prefix") {
                                const size_t vs = i;
                                if (!json_skip_value(line, i)) { ok_b = false; break; }
                                const std::string tv = line.substr(vs, i - vs);
                                if (tv == "true") br.reuse_prefix = true;
                                else if (tv == "false") br.reuse_prefix = false;
                                else { ok_b = false; break; }
                            } else if (k == "max_tokens" || k == "temperature" || k == "top_k" ||
                                       k == "top_p" || k == "min_p" || k == "penalty_repeat" ||
                                       k == "penalty_freq" || k == "penalty_present" ||
                                       k == "penalty_last_n" || k == "seed") {
                                const size_t vs = i;
                                if (!json_skip_value(line, i)) { ok_b = false; break; }
                                const std::string tv = line.substr(vs, i - vs);
                                if (!is_strict_json_number(tv)) { ok_b = false; break; }
                                if (k == "seed") {
                                    if (!parse_u64(tv, br.opts.seed)) { ok_b = false; break; }
                                } else if (k == "max_tokens") {
                                    if (!parse_strict_int(tv, br.max_tokens) || br.max_tokens < 1) { ok_b = false; break; }
                                } else if (k == "top_k") {
                                    if (!parse_strict_int(tv, br.opts.top_k)) { ok_b = false; break; }
                                } else if (k == "penalty_last_n") {
                                    if (!parse_strict_int(tv, br.opts.penalty_last_n)) { ok_b = false; break; }
                                } else if (k == "temperature") {
                                    if (!parse_strict_float(tv, br.opts.temperature)) { ok_b = false; break; }
                                } else if (k == "top_p") {
                                    if (!parse_strict_float(tv, br.opts.top_p)) { ok_b = false; break; }
                                } else if (k == "min_p") {
                                    if (!parse_strict_float(tv, br.opts.min_p)) { ok_b = false; break; }
                                } else if (k == "penalty_repeat") {
                                    if (!parse_strict_float(tv, br.opts.penalty_repeat) || br.opts.penalty_repeat <= 0.0f) { ok_b = false; break; }
                                } else if (k == "penalty_freq") {
                                    if (!parse_strict_float(tv, br.opts.penalty_freq)) { ok_b = false; break; }
                                } else if (k == "penalty_present") {
                                    if (!parse_strict_float(tv, br.opts.penalty_present)) { ok_b = false; break; }
                                }
                            } else {
                                if (!json_skip_value(line, i)) { ok_b = false; break; }
                            }
                        }
                        if (!ok_b || i >= line.size() || line[i] != '}' || br.prompt_ids.empty()) {
                            ok_b = false; break;
                        }
                        ++i;
                        reqs.push_back(std::move(br));
                    }
                    if (!ok_b || reqs.empty() || !json_skip_ws(line, i) || line[i] != ']') {
                        std::cout << "{\"error\":\"invalid batch items\"}" << std::endl;
                        continue;
                    }
                    ++i;
                    while (ok_b && json_skip_ws(line, i) && line[i] != '}') {
                        if (line[i] != ',') { ok_b = false; break; }
                        ++i;
                        std::string k;
                        if (!json_skip_ws(line, i) || line[i] == '}' ||
                            !json_parse_string(line, i, k) || !json_skip_ws(line, i) || line[i] != ':') {
                            ok_b = false; break;
                        }
                        ++i;
                        if (!json_skip_value(line, i)) { ok_b = false; break; }
                    }
                    if (!ok_b || i >= line.size() || line[i] != '}') {
                        std::cout << "{\"error\":\"invalid batch\"}" << std::endl;
                        continue;
                    }
                    ++i;
                    if (json_skip_ws(line, i)) {
                        std::cout << "{\"error\":\"invalid batch\"}" << std::endl;
                        continue;
                    }
                    try {
                        const auto tb0 = std::chrono::steady_clock::now();
                        auto bres = engine.generate_batch(reqs);
                        const double outer_wall_s = std::chrono::duration<double>(
                            std::chrono::steady_clock::now() - tb0).count();
                        const bool is_seq = (engine.max_batch() <= 1 || reqs.size() < 2);
                        long long total_gen = 0;
                        double wall_s = 0.0, dec_s = 0.0, pp_s = 0.0;
                        for (const auto& br : bres) {
                            total_gen += br.stats.generated_tokens;
                            wall_s = std::max(wall_s, br.stats.wall_s);
                            if (is_seq) {
                                dec_s += br.stats.decode_s;
                                pp_s += br.stats.pp_s;
                            } else {
                                dec_s = std::max(dec_s, br.stats.decode_s);
                                pp_s = std::max(pp_s, br.stats.pp_s);
                            }
                        }
                        if (is_seq) wall_s = outer_wall_s;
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
                    } catch (const CudaError&) {
                        throw;
                    } catch (const std::exception& e) {
                        std::cout << "{\"error\":" << json_str(e.what()) << "}" << std::endl;
                    }
                    continue;
                }
                std::vector<int32_t> ids;
                if (!parse_int_array(line, "ids", ids)) {
                    std::cout << "{\"error\":\"invalid ids\"}" << std::endl;
                    continue;
                }
                int lim = max_tokens;
                SampleOptions opts;
                std::string raw_tok;
                bool bad_json = false;
                auto read_opt_int = [&](const char* k, int& dst, bool require_pos) -> bool {
                    const bool has = get_json_num_token(line, k, raw_tok, bad_json);
                    if (bad_json) return false;
                    if (!has) return true;
                    int iv = 0;
                    if (!parse_strict_int(raw_tok, iv) || (require_pos && iv < 1)) return false;
                    dst = iv;
                    return true;
                };
                auto read_opt_float = [&](const char* k, float& dst, bool require_pos) -> bool {
                    const bool has = get_json_num_token(line, k, raw_tok, bad_json);
                    if (bad_json) return false;
                    if (!has) return true;
                    float fv = 0.0f;
                    if (!parse_strict_float(raw_tok, fv) || (require_pos && fv <= 0.0f)) return false;
                    dst = fv;
                    return true;
                };
                if (!read_opt_int("max_tokens", lim, true)) {
                    std::cout << "{\"error\":\"invalid max_tokens\"}" << std::endl;
                    continue;
                }
                if (!read_opt_float("temperature", opts.temperature, false)) {
                    std::cout << "{\"error\":\"invalid temperature\"}" << std::endl;
                    continue;
                }
                if (!read_opt_int("top_k", opts.top_k, false)) {
                    std::cout << "{\"error\":\"invalid top_k\"}" << std::endl;
                    continue;
                }
                if (!read_opt_float("top_p", opts.top_p, false)) {
                    std::cout << "{\"error\":\"invalid top_p\"}" << std::endl;
                    continue;
                }
                if (!read_opt_float("min_p", opts.min_p, false)) {
                    std::cout << "{\"error\":\"invalid min_p\"}" << std::endl;
                    continue;
                }
                if (!read_opt_float("penalty_repeat", opts.penalty_repeat, true)) {
                    std::cout << "{\"error\":\"invalid penalty_repeat\"}" << std::endl;
                    continue;
                }
                if (!read_opt_float("penalty_freq", opts.penalty_freq, false)) {
                    std::cout << "{\"error\":\"invalid penalty_freq\"}" << std::endl;
                    continue;
                }
                if (!read_opt_float("penalty_present", opts.penalty_present, false)) {
                    std::cout << "{\"error\":\"invalid penalty_present\"}" << std::endl;
                    continue;
                }
                if (!read_opt_int("penalty_last_n", opts.penalty_last_n, false)) {
                    std::cout << "{\"error\":\"invalid penalty_last_n\"}" << std::endl;
                    continue;
                }
                {
                    const bool has_seed = get_json_num_token(line, "seed", raw_tok, bad_json);
                    if (bad_json || (has_seed && !parse_strict_u64(raw_tok, opts.seed))) {
                        std::cout << "{\"error\":\"invalid seed\"}" << std::endl;
                        continue;
                    }
                }
                const bool stream = get_json_bool(line, "stream", false);
                const bool feedback = get_json_bool(line, "feedback", false);
                const bool reuse = get_json_bool(line, "reuse", true);

                try {
                    RunStats stats;
                    bool json_cancelled = false;
                    auto gen = engine.generate(ids, lim, opts, reuse, stats,
                        [&](const std::vector<int32_t>& delta) -> bool {
                            if (json_cancelled) return false;
                            if (!stream) return true;
                            std::cout << "{\"delta\":[";
                            for (size_t i = 0; i < delta.size(); ++i) {
                                if (i) std::cout << ",";
                                std::cout << delta[i];
                            }
                            std::cout << "]}" << std::endl;
                            if (feedback) {
                                std::string fb;
                                if (!std::getline(std::cin, fb) || fb == "stop") {
                                    json_cancelled = true;
                                    return false;
                                }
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
                } catch (const CudaError&) {
                    throw;
                } catch (const std::exception& e) {
                    std::cout << "{\"error\":" << json_str(e.what()) << "}" << std::endl;
                }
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
} // namespace strata::glimmer
