// mc5_server.hpp — Zero-dependency POSIX HTTP+SSE server for strata-minicpm5.
// Speaks OpenAI /v1/chat/completions (streaming & non-streaming, ChatML, <think>/[THINK] splitter),
// /v1/models, /health, /v1/info, Strata v1 /v1/telemetry & /v1/activity, optional --api-key auth,
// and a UDP LAN discovery beacon so Strust mobile automatically finds hosts on the same network.
#pragma once

#include "mc5_hip.hpp"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <deque>
#include <mutex>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace strata::mc5 {

namespace json_mini {

inline std::string escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (unsigned char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof buf, "\\u%04x", c);
                    out += buf;
                } else {
                    out.push_back((char)c);
                }
        }
    }
    return out;
}

inline void skip_ws(const std::string& s, size_t& pos) {
    while (pos < s.size() && (s[pos] == ' ' || s[pos] == '\t' || s[pos] == '\r' || s[pos] == '\n')) ++pos;
}

inline std::string unescape_at(const std::string& body, size_t& pos) {
    std::string out;
    if (pos >= body.size() || body[pos] != '"') return out;
    ++pos;
    while (pos < body.size() && body[pos] != '"') {
        if (body[pos] == '\\' && pos + 1 < body.size()) {
            ++pos;
            switch (body[pos]) {
                case '"': out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/': out.push_back('/'); break;
                case 'n': out.push_back('\n'); break;
                case 'r': out.push_back('\r'); break;
                case 't': out.push_back('\t'); break;
                case 'b': out.push_back('\b'); break;
                case 'f': out.push_back('\f'); break;
                case 'u':
                    if (pos + 4 < body.size()) {
                        const std::string hex = body.substr(pos + 1, 4);
                        char* end = nullptr;
                        unsigned long cp = std::strtoul(hex.c_str(), &end, 16);
                        if (end == hex.c_str() + 4) {
                            if (cp < 0x80) {
                                out.push_back(static_cast<char>(cp));
                            } else if (cp < 0x800) {
                                out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
                                out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
                            } else {
                                out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
                                out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
                                out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
                            }
                            pos += 4;
                        } else {
                            out.push_back('u');
                        }
                    } else {
                        out.push_back('u');
                    }
                    break;
                default: out.push_back(body[pos]); break;
            }
        } else {
            out.push_back(body[pos]);
        }
        ++pos;
    }
    if (pos < body.size() && body[pos] == '"') ++pos;
    return out;
}

inline void skip_value(const std::string& s, size_t& pos) {
    skip_ws(s, pos);
    if (pos >= s.size()) return;
    if (s[pos] == '"') {
        ++pos;
        while (pos < s.size()) {
            if (s[pos] == '\\' && pos + 1 < s.size()) {
                pos += 2;
                continue;
            }
            if (s[pos] == '"') {
                ++pos;
                return;
            }
            ++pos;
        }
        return;
    }
    if (s[pos] == '{' || s[pos] == '[') {
        int depth = 0;
        bool in_str = false;
        while (pos < s.size()) {
            const char c = s[pos++];
            if (in_str) {
                if (c == '\\' && pos < s.size()) { ++pos; continue; }
                if (c == '"') in_str = false;
            } else {
                if (c == '"') in_str = true;
                else if (c == '{' || c == '[') ++depth;
                else if (c == '}' || c == ']') {
                    --depth;
                    if (depth == 0) return;
                }
            }
        }
        return;
    }
    while (pos < s.size() && s[pos] != ',' && s[pos] != '}' && s[pos] != ']' &&
           s[pos] != ' ' && s[pos] != '\t' && s[pos] != '\r' && s[pos] != '\n') {
        ++pos;
    }
}

/// Finds the value offset for a top-level key in a JSON object (ignores nested keys & strings).
inline size_t find_key_value_pos(const std::string& obj, const std::string& key) {
    size_t pos = 0;
    skip_ws(obj, pos);
    if (pos >= obj.size() || obj[pos] != '{') return std::string::npos;
    ++pos;
    while (pos < obj.size()) {
        skip_ws(obj, pos);
        if (pos >= obj.size() || obj[pos] == '}') return std::string::npos;
        if (obj[pos] == ',') { ++pos; continue; }
        if (obj[pos] != '"') return std::string::npos;
        const std::string cur_key = unescape_at(obj, pos);
        skip_ws(obj, pos);
        if (pos >= obj.size() || obj[pos] != ':') return std::string::npos;
        ++pos;
        skip_ws(obj, pos);
        if (cur_key == key) return pos;
        skip_value(obj, pos);
    }
    return std::string::npos;
}

inline std::string get_string(const std::string& body, const std::string& key, const std::string& def = "") {
    size_t pos = find_key_value_pos(body, key);
    if (pos == std::string::npos || pos >= body.size() || body[pos] != '"') return def;
    return unescape_at(body, pos);
}

inline double get_number(const std::string& body, const std::string& key, double def) {
    size_t pos = find_key_value_pos(body, key);
    if (pos == std::string::npos || pos >= body.size()) return def;
    char* end = nullptr;
    const double v = std::strtod(body.c_str() + pos, &end);
    return end != body.c_str() + pos ? v : def;
}

inline bool get_bool(const std::string& body, const std::string& key, bool def) {
    size_t pos = find_key_value_pos(body, key);
    if (pos == std::string::npos || pos >= body.size()) return def;
    if (body.compare(pos, 4, "true") == 0) return true;
    if (body.compare(pos, 5, "false") == 0) return false;
    return def;
}

inline std::string extract_content_value(const std::string& msg_obj) {
    size_t pos = find_key_value_pos(msg_obj, "content");
    if (pos == std::string::npos || pos >= msg_obj.size()) return "";
    if (msg_obj[pos] == '"') {
        return unescape_at(msg_obj, pos);
    }
    if (msg_obj[pos] == '[') {
        std::string combined;
        ++pos;
        while (pos < msg_obj.size()) {
            skip_ws(msg_obj, pos);
            if (pos >= msg_obj.size() || msg_obj[pos] == ']') break;
            if (msg_obj[pos] == ',') { ++pos; continue; }
            if (msg_obj[pos] == '{') {
                const size_t part_start = pos;
                skip_value(msg_obj, pos);
                const std::string part = msg_obj.substr(part_start, pos - part_start);
                const std::string type = get_string(part, "type", "");
                if (type.empty() || type == "text") {
                    const std::string text = get_string(part, "text", "");
                    if (!text.empty()) {
                        combined += text;
                    }
                }
            } else {
                skip_value(msg_obj, pos);
            }
        }
        return combined;
    }
    return "";
}

inline std::vector<ChatMessage> extract_messages(const std::string& body) {
    std::vector<ChatMessage> msgs;
    size_t arr = find_key_value_pos(body, "messages");
    if (arr == std::string::npos || arr >= body.size() || body[arr] != '[') {
        msgs.push_back({"user", get_string(body, "prompt", "Hello")});
        return msgs;
    }
    size_t pos = arr + 1;
    while (pos < body.size()) {
        skip_ws(body, pos);
        if (pos >= body.size() || body[pos] == ']') break;
        if (body[pos] == ',') { ++pos; continue; }
        if (body[pos] != '{') {
            skip_value(body, pos);
            continue;
        }
        const size_t obj_start = pos;
        skip_value(body, pos);
        std::string obj = body.substr(obj_start, pos - obj_start);
        std::string role = get_string(obj, "role", "user");
        std::string content = extract_content_value(obj);
        if (!content.empty()) msgs.push_back({std::move(role), std::move(content)});
    }
    if (msgs.empty()) msgs.push_back({"user", "Hello"});
    return msgs;
}

inline std::string extract_prompt(const std::string& body) {
    return format_chatml(extract_messages(body), true);
}

}  // namespace json_mini

/// Splits streaming `<think>...</think>` and `[THINK]...[/THINK]` tags into
/// separate `(content, reasoning)` deltas, handling tags split across token boundaries.
class ThinkStreamSplitter {
public:
    struct Output {
        std::string content;
        std::string reasoning;
    };

    Output push(const std::string& piece) {
        buf_ += piece;
        return drain(false);
    }

    Output flush() {
        return drain(true);
    }

    bool in_think() const noexcept { return in_think_; }

private:
    bool in_think_ = false;
    std::string buf_;

    static size_t partial_prefix_len(const std::string& s, const char* const* tags, size_t n_tags) {
        size_t best = 0;
        for (size_t t = 0; t < n_tags; ++t) {
            const std::string_view tag(tags[t]);
            const size_t max_k = std::min(s.size(), tag.size() - 1);
            for (size_t k = 1; k <= max_k; ++k) {
                if (std::string_view(s).substr(s.size() - k) == tag.substr(0, k)) {
                    if (k > best) best = k;
                }
            }
        }
        return best;
    }

    Output drain(bool final_flush) {
        static const char* kOpenTags[] = {"<think>", "[THINK]"};
        static const char* kCloseTags[] = {"</think>", "[/THINK]"};
        Output out;

        while (!buf_.empty()) {
            const char* const* tags = in_think_ ? kCloseTags : kOpenTags;
            const size_t n_tags = 2;
            size_t hit_pos = std::string::npos;
            size_t hit_len = 0;
            for (size_t t = 0; t < n_tags; ++t) {
                size_t p = buf_.find(tags[t]);
                if (p != std::string::npos && p < hit_pos) {
                    hit_pos = p;
                    hit_len = std::strlen(tags[t]);
                }
            }
            if (hit_pos != std::string::npos) {
                if (hit_pos > 0) {
                    if (in_think_) out.reasoning += buf_.substr(0, hit_pos);
                    else out.content += buf_.substr(0, hit_pos);
                }
                buf_.erase(0, hit_pos + hit_len);
                in_think_ = !in_think_;
                continue;
            }
            if (final_flush) {
                if (in_think_) out.reasoning += buf_;
                else out.content += buf_;
                buf_.clear();
                break;
            }
            const size_t hold = partial_prefix_len(buf_, tags, n_tags);
            if (buf_.size() > hold) {
                const size_t emit_len = buf_.size() - hold;
                if (in_think_) out.reasoning += buf_.substr(0, emit_len);
                else out.content += buf_.substr(0, emit_len);
                buf_.erase(0, emit_len);
            }
            break;
        }
        return out;
    }
};

struct ServerConfig {
    std::string host = "127.0.0.1";
    int port = 8080;
    std::string served_model_name = "minicpm5-15b-a2.5b";
    int default_max_tokens = 4096;
    std::string api_key;
    bool enable_discovery = true;
    int discovery_port = 45678;
    int beacon_broadcast_port = 45679;
    int draft_window = 7;
    float draft_conf = 0.0f;
};

struct ActivityRecord {
    int seq = 0;
    std::string at;
    std::string request_id;
    std::string event;
    std::string outcome;
};

class Mc5Server {
public:
    Mc5Server(const Mc5Model& model, Mc5Runner& runner, ServerConfig cfg)
        : model_(model), runner_(runner), cfg_(std::move(cfg)) {}

    bool serve(std::atomic<bool>& stop_flag, std::string& err) {
        int srv = socket(AF_INET, SOCK_STREAM, 0);
        if (srv < 0) {
            err = "socket() failed";
            return false;
        }
        int opt = 1;
        setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));

        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port = htons((uint16_t)cfg_.port);
        if (inet_pton(AF_INET, cfg_.host.c_str(), &addr.sin_addr) <= 0) {
            addr.sin_addr.s_addr = INADDR_ANY;
        }
        if (bind(srv, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0) {
            close(srv);
            err = "bind() failed on " + cfg_.host + ":" + std::to_string(cfg_.port);
            return false;
        }
        if (listen(srv, 16) < 0) {
            close(srv);
            err = "listen() failed";
            return false;
        }

        // Short accept timeout so stop_flag terminates promptly.
        timeval tv{};
        tv.tv_sec = 0;
        tv.tv_usec = 250000;
        setsockopt(srv, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));

        std::thread discovery_thread;
        if (cfg_.enable_discovery) {
            discovery_thread = std::thread([this, &stop_flag]() { run_discovery_beacon(stop_flag); });
        }

        std::printf("strata-minicpm5 listening on http://%s:%d (model=%s, backend=%s, auth=%s, discovery=%s)\n",
                    cfg_.host.c_str(), cfg_.port, cfg_.served_model_name.c_str(),
                    runner_.stats().using_hip ? runner_.stats().hip_arch.c_str() : "cpu",
                    cfg_.api_key.empty() ? "off" : "on",
                    cfg_.enable_discovery ? "on" : "off");
        std::fflush(stdout);

        while (!stop_flag.load()) {
            sockaddr_in cli{};
            socklen_t clen = sizeof(cli);
            int fd = accept(srv, reinterpret_cast<sockaddr*>(&cli), &clen);
            if (fd < 0) continue;
            int nodelay = 1;
            setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &nodelay, sizeof(nodelay));
            handle_client(fd);
            close(fd);
        }
        close(srv);
        if (discovery_thread.joinable()) discovery_thread.join();
        return true;
    }

private:
    const Mc5Model& model_;
    Mc5Runner& runner_;
    ServerConfig cfg_;
    std::mutex mu_;
    int next_seq_ = 1;
    int req_count_ = 0;
    uint64_t total_generated_ = 0;
    uint64_t total_prompt_tokens_ = 0;
    double last_decode_tok_s_ = 0.0;
    double last_prefill_tok_s_ = 0.0;
    std::string slot_state_ = "idle";
    std::deque<ActivityRecord> activity_;

    static std::string now_iso() {
        std::time_t t = std::time(nullptr);
        char buf[32];
        std::strftime(buf, sizeof buf, "%H:%M:%S", std::gmtime(&t));
        return buf;
    }

    static std::string get_hostname_str() {
        char buf[128] = {0};
        if (gethostname(buf, sizeof(buf) - 1) == 0 && buf[0] != '\0') return buf;
        return "strust-host";
    }

    static std::string detect_lan_ip() {
        int sock = socket(AF_INET, SOCK_DGRAM, 0);
        if (sock < 0) return "127.0.0.1";
        sockaddr_in remote{};
        remote.sin_family = AF_INET;
        remote.sin_port = htons(80);
        inet_pton(AF_INET, "1.1.1.1", &remote.sin_addr);
        std::string ip = "127.0.0.1";
        if (connect(sock, reinterpret_cast<sockaddr*>(&remote), sizeof(remote)) == 0) {
            sockaddr_in local{};
            socklen_t len = sizeof(local);
            if (getsockname(sock, reinterpret_cast<sockaddr*>(&local), &len) == 0) {
                char buf[INET_ADDRSTRLEN] = {0};
                if (inet_ntop(AF_INET, &local.sin_addr, buf, sizeof(buf))) {
                    ip = buf;
                }
            }
        }
        close(sock);
        return ip;
    }

    std::string build_beacon_json() const {
        const auto& st = runner_.stats();
        const std::string ip = (cfg_.host == "0.0.0.0" || cfg_.host == "::" || cfg_.host == "127.0.0.1" || cfg_.host == "localhost")
                                   ? detect_lan_ip()
                                   : cfg_.host;
        std::ostringstream oss;
        oss << "{\"type\":\"strust-beacon\",\"version\":1"
            << ",\"url\":\"http://" << json_mini::escape(ip) << ":" << cfg_.port << "\""
            << ",\"ip\":\"" << json_mini::escape(ip) << "\""
            << ",\"port\":" << cfg_.port
            << ",\"hostname\":\"" << json_mini::escape(get_hostname_str()) << "\""
            << ",\"model\":\"" << json_mini::escape(cfg_.served_model_name) << "\""
            << ",\"backend\":\"" << json_mini::escape(st.using_hip ? st.hip_arch : "cpu") << "\""
            << ",\"device_name\":\"" << json_mini::escape(st.device_name) << "\""
            << ",\"auth_required\":" << (cfg_.api_key.empty() ? "false" : "true")
            << ",\"max_ctx\":" << runner_.max_ctx()
            << "}";
        return oss.str();
    }

    void run_discovery_beacon(std::atomic<bool>& stop_flag) {
        int sock = socket(AF_INET, SOCK_DGRAM, 0);
        if (sock < 0) return;
        int reuse = 1;
        int bcast = 1;
        setsockopt(sock, SOL_SOCKET, SO_REUSEADDR, &reuse, sizeof(reuse));
        setsockopt(sock, SOL_SOCKET, SO_BROADCAST, &bcast, sizeof(bcast));

        timeval tv{};
        tv.tv_sec = 0;
        tv.tv_usec = 500000;
        setsockopt(sock, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));

        sockaddr_in bind_addr{};
        bind_addr.sin_family = AF_INET;
        bind_addr.sin_port = htons((uint16_t)cfg_.discovery_port);
        bind_addr.sin_addr.s_addr = INADDR_ANY;
        const bool bound = (bind(sock, reinterpret_cast<sockaddr*>(&bind_addr), sizeof(bind_addr)) == 0);

        sockaddr_in bcast_addr{};
        bcast_addr.sin_family = AF_INET;
        bcast_addr.sin_port = htons((uint16_t)cfg_.beacon_broadcast_port);
        bcast_addr.sin_addr.s_addr = INADDR_BROADCAST;

        auto last_bcast = std::chrono::steady_clock::now() - std::chrono::seconds(10);
        char rx[256];
        while (!stop_flag.load()) {
            const auto now = std::chrono::steady_clock::now();
            if (std::chrono::duration_cast<std::chrono::seconds>(now - last_bcast).count() >= 3) {
                const std::string beacon = build_beacon_json();
                (void)sendto(sock, beacon.data(), beacon.size(), 0,
                             reinterpret_cast<sockaddr*>(&bcast_addr), sizeof(bcast_addr));
                last_bcast = now;
            }
            if (bound) {
                sockaddr_in sender{};
                socklen_t slen = sizeof(sender);
                ssize_t n = recvfrom(sock, rx, sizeof(rx) - 1, 0,
                                     reinterpret_cast<sockaddr*>(&sender), &slen);
                if (n > 0) {
                    rx[n] = '\0';
                    if (std::strstr(rx, "STRUST_DISCOVER") != nullptr) {
                        const std::string beacon = build_beacon_json();
                        (void)sendto(sock, beacon.data(), beacon.size(), 0,
                                     reinterpret_cast<sockaddr*>(&sender), slen);
                    }
                }
            } else {
                std::this_thread::sleep_for(std::chrono::milliseconds(500));
            }
        }
        close(sock);
    }

    void record_event(const std::string& rid, const std::string& ev, const std::string& outcome = "") {
        std::lock_guard<std::mutex> lk(mu_);
        ActivityRecord r;
        r.seq = next_seq_++;
        r.at = now_iso();
        r.request_id = rid;
        r.event = ev;
        r.outcome = outcome;
        activity_.push_back(std::move(r));
        while (activity_.size() > 64) activity_.pop_front();
    }

    static constexpr const char* kCorsHeaders =
        "Access-Control-Allow-Origin: *\r\n"
        "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
        "Access-Control-Allow-Headers: Content-Type, Authorization\r\n";

    static bool send_all(int fd, const std::string& data) {
        size_t sent = 0;
        while (sent < data.size()) {
            ssize_t n = send(fd, data.data() + sent, data.size() - sent, MSG_NOSIGNAL);
            if (n < 0 && errno == EINTR) continue;
            if (n <= 0) return false;
            sent += (size_t)n;
        }
        return true;
    }

    static void send_json(int fd, int status, const std::string& status_text, const std::string& body) {
        std::ostringstream oss;
        oss << "HTTP/1.1 " << status << " " << status_text << "\r\n"
            << "Content-Type: application/json; charset=utf-8\r\n"
            << kCorsHeaders
            << "Content-Length: " << body.size() << "\r\n"
            << "Connection: close\r\n\r\n"
            << body;
        send_all(fd, oss.str());
    }

    static std::string extract_header_value(const std::string& headers, const std::string& key_lower) {
        std::istringstream iss(headers);
        std::string line;
        while (std::getline(iss, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            const size_t colon = line.find(':');
            if (colon == std::string::npos) continue;
            std::string k = line.substr(0, colon);
            std::transform(k.begin(), k.end(), k.begin(), [](unsigned char c) { return (char)std::tolower(c); });
            if (k == key_lower) {
                std::string v = line.substr(colon + 1);
                size_t start = v.find_first_not_of(" \t");
                return start == std::string::npos ? "" : v.substr(start);
            }
        }
        return "";
    }

    bool check_auth(const std::string& headers) const {
        if (cfg_.api_key.empty()) return true;
        const std::string auth = extract_header_value(headers, "authorization");
        if (auth.rfind("Bearer ", 0) == 0) {
            return auth.substr(7) == cfg_.api_key;
        }
        return false;
    }

    static bool read_request(int fd, std::string& method, std::string& path, std::string& headers, std::string& body) {
        std::string buf;
        buf.reserve(4096);
        char tmp[4096];
        size_t header_end = std::string::npos;
        while (header_end == std::string::npos && buf.size() < 1024 * 1024) {
            ssize_t n = recv(fd, tmp, sizeof(tmp), 0);
            if (n <= 0) return false;
            buf.append(tmp, (size_t)n);
            header_end = buf.find("\r\n\r\n");
        }
        if (header_end == std::string::npos) return false;
        headers = buf.substr(0, header_end);
        body = buf.substr(header_end + 4);

        std::istringstream first(headers);
        first >> method >> path;
        const size_t q = path.find('?');
        if (q != std::string::npos) path.resize(q);

        std::string expect_val = extract_header_value(headers, "expect");
        std::transform(expect_val.begin(), expect_val.end(), expect_val.begin(),
                       [](unsigned char c) { return (char)std::tolower(c); });
        if (expect_val == "100-continue") {
            send_all(fd, "HTTP/1.1 100 Continue\r\n\r\n");
        }

        std::string te_val = extract_header_value(headers, "transfer-encoding");
        std::transform(te_val.begin(), te_val.end(), te_val.begin(),
                       [](unsigned char c) { return (char)std::tolower(c); });
        const bool is_chunked = te_val.find("chunked") != std::string::npos;
        if (is_chunked) {
            std::string decoded;
            size_t p = 0;
            bool done = false;
            while (!done && body.size() < 4 * 1024 * 1024) {
                while (true) {
                    const size_t crlf = body.find("\r\n", p);
                    if (crlf == std::string::npos) break;
                    const std::string size_line = body.substr(p, crlf - p);
                    const size_t semi = size_line.find(';');
                    const unsigned long len = std::strtoul(
                        (semi == std::string::npos ? size_line : size_line.substr(0, semi)).c_str(),
                        nullptr, 16);
                    if (len == 0) {
                        done = true;
                        break;
                    }
                    const size_t data_start = crlf + 2;
                    if (data_start + len + 2 > body.size()) break;
                    decoded.append(body, data_start, len);
                    p = data_start + len + 2;
                }
                if (done) break;
                ssize_t n = recv(fd, tmp, sizeof(tmp), 0);
                if (n < 0 && errno == EINTR) continue;
                if (n <= 0) break;
                body.append(tmp, (size_t)n);
            }
            body = std::move(decoded);
        } else {
            size_t content_length = 0;
            const std::string cl_str = extract_header_value(headers, "content-length");
            if (!cl_str.empty()) {
                content_length = (size_t)std::strtoull(cl_str.c_str(), nullptr, 10);
            }
            while (body.size() < content_length && body.size() < 4 * 1024 * 1024) {
                ssize_t n = recv(fd, tmp, sizeof(tmp), 0);
                if (n < 0 && errno == EINTR) continue;
                if (n <= 0) break;
                body.append(tmp, (size_t)n);
            }
        }
        return true;
    }

    void handle_client(int fd) {
        std::string method, path, headers, body;
        if (!read_request(fd, method, path, headers, body)) return;

        if (method == "OPTIONS") {
            std::string preflight =
                std::string("HTTP/1.1 204 No Content\r\n") +
                kCorsHeaders +
                "Connection: close\r\n\r\n";
            send_all(fd, preflight);
            return;
        }
        if (path == "/health") {
            std::ostringstream oss;
            oss << "{\"status\":\"ok\",\"model\":\"" << json_mini::escape(cfg_.served_model_name)
                << "\",\"hostname\":\"" << json_mini::escape(get_hostname_str())
                << "\",\"auth_required\":" << (cfg_.api_key.empty() ? "false" : "true") << "}";
            send_json(fd, 200, "OK", oss.str());
            return;
        }
        if (path == "/v1/info") {
            send_json(fd, 200, "OK", build_beacon_json());
            return;
        }
        if (path.rfind("/v1/", 0) == 0 && !check_auth(headers)) {
            send_json(fd, 401, "Unauthorized", "{\"error\":\"invalid or missing bearer api key\"}");
            return;
        }
        if (path == "/v1/models") {
            const int64_t created_ts = static_cast<int64_t>(std::time(nullptr));
            std::ostringstream oss;
            oss << "{\"object\":\"list\",\"data\":[{\"id\":\"" << json_mini::escape(cfg_.served_model_name)
                << "\",\"object\":\"model\",\"created\":" << created_ts
                << ",\"owned_by\":\"strust\"}]}";
            send_json(fd, 200, "OK", oss.str());
            return;
        }
        if (path == "/v1/telemetry") {
            const auto& st = runner_.stats();
            std::lock_guard<std::mutex> lk(mu_);
            const uint64_t ram_total = st.ram_total_mib * 1024ull * 1024ull;
            const uint64_t ram_used = (model_.total_tensor_bytes > (st.vram_used_mib * 1024ull * 1024ull))
                                          ? (model_.total_tensor_bytes - st.vram_used_mib * 1024ull * 1024ull)
                                          : 0;
            std::ostringstream act;
            act << "{\"last_seq\":" << (next_seq_ - 1) << ",\"events\":[";
            for (size_t i = 0; i < activity_.size(); ++i) {
                if (i > 0) act << ",";
                const auto& e = activity_[i];
                act << "{\"seq\":" << e.seq
                    << ",\"at\":\"" << json_mini::escape(e.at) << "\""
                    << ",\"request_id\":\"" << json_mini::escape(e.request_id) << "\""
                    << ",\"event\":\"" << json_mini::escape(e.event) << "\""
                    << ",\"outcome\":" << (e.outcome.empty() ? "null" : ("\"" + json_mini::escape(e.outcome) + "\""))
                    << "}";
            }
            act << "]}";

            std::ostringstream oss;
            oss << "{\"schema_version\":1,"
                << "\"model\":{\"id\":\"" << json_mini::escape(cfg_.served_model_name)
                << "\",\"name\":\"" << json_mini::escape(cfg_.served_model_name)
                << "\",\"loaded\":true,\"context\":" << runner_.max_ctx() << "},"
                << "\"work\":{\"slots_effective\":1,\"slots\":[{\"slot\":0,\"state\":\"" << slot_state_
                << "\",\"generated\":" << total_generated_ << ",\"tok_s\":" << last_decode_tok_s_
                << "}],\"requests\":[]},"
                << "\"rates\":{\"answer_tok_s\":" << last_decode_tok_s_
                << ",\"decode_tok_s\":" << last_decode_tok_s_
                << ",\"prefill_tok_s\":" << last_prefill_tok_s_ << "},"
                << "\"ram\":{\"used\":" << ram_used << ",\"total\":" << ram_total
                << ",\"used_bytes\":" << ram_used << ",\"total_bytes\":" << ram_total << "},"
                << "\"gpu\":{\"name\":\"" << json_mini::escape(st.device_name)
                << "\",\"arch\":\"" << json_mini::escape(st.using_hip ? st.hip_arch : "cpu")
                << "\",\"vram_used_mib\":" << st.vram_used_mib
                << ",\"vram_budget_mib\":" << st.vram_budget_mib
                << ",\"experts_on_gpu\":" << st.experts_on_gpu
                << ",\"experts_total\":" << st.experts_total
                << ",\"gpu_usage_limit\":" << st.gpu_usage_limit << "},"
                << "\"topology\":{\"mode\":\"" << (st.using_hip ? "single" : "cpu")
                << "\",\"gpu_count\":" << (st.using_hip ? 1 : 0) << "},"
                << "\"activity\":" << act.str() << ","
                << "\"totals\":{\"requests\":" << req_count_
                << ",\"tokens\":" << total_generated_
                << ",\"output_tokens\":" << total_generated_
                << ",\"prompt_tokens\":" << total_prompt_tokens_ << "}}";
            send_json(fd, 200, "OK", oss.str());
            return;
        }
        if (path == "/v1/activity") {
            std::lock_guard<std::mutex> lk(mu_);
            std::ostringstream oss;
            oss << "{\"last_seq\":" << (next_seq_ - 1) << ",\"events\":[";
            for (size_t i = 0; i < activity_.size(); ++i) {
                if (i > 0) oss << ",";
                const auto& e = activity_[i];
                oss << "{\"seq\":" << e.seq
                    << ",\"at\":\"" << json_mini::escape(e.at) << "\""
                    << ",\"request_id\":\"" << json_mini::escape(e.request_id) << "\""
                    << ",\"event\":\"" << json_mini::escape(e.event) << "\""
                    << ",\"outcome\":" << (e.outcome.empty() ? "null" : ("\"" + json_mini::escape(e.outcome) + "\""))
                    << "}";
            }
            oss << "]}";
            send_json(fd, 200, "OK", oss.str());
            return;
        }
        if (method == "POST" && path == "/v1/chat/completions") {
            handle_chat(fd, body);
            return;
        }
        send_json(fd, 404, "Not Found", "{\"error\":\"not found\"}");
    }

    void handle_chat(int fd, const std::string& body) {
        const std::string prompt = json_mini::extract_prompt(body);
        const bool stream = json_mini::get_bool(body, "stream", false);
        double max_tok_num = json_mini::get_number(body, "max_tokens", -1.0);
        if (max_tok_num < 0.0) {
            max_tok_num = json_mini::get_number(body, "max_completion_tokens", (double)cfg_.default_max_tokens);
        }
        int max_tokens = (int)max_tok_num;
        max_tokens = std::clamp(max_tokens, 1, std::max(1, runner_.max_ctx() - 2));

        SamplingParams sp;
        sp.temperature = (float)json_mini::get_number(body, "temperature", 0.0);
        sp.top_p = (float)json_mini::get_number(body, "top_p", 1.0);
        sp.top_k = (int)json_mini::get_number(body, "top_k", 0);
        sp.repeat_penalty = (float)json_mini::get_number(body, "repeat_penalty", 1.0);
        sp.seed = (int)json_mini::get_number(body, "seed", -1);

        int req_id_num = 0;
        {
            std::lock_guard<std::mutex> lk(mu_);
            req_id_num = ++req_count_;
            slot_state_ = "decode";
        }
        const std::string rid = "req-" + std::to_string(req_id_num);
        const std::string comp_id = "chatcmpl-" + rid;
        const int64_t created_ts = static_cast<int64_t>(std::time(nullptr));
        record_event(rid, "started");

        std::vector<int32_t> tokens = model_.encode_text(prompt);
        if ((int)tokens.size() >= runner_.max_ctx() - 1) {
            tokens.resize((size_t)runner_.max_ctx() - 2);
        }
        if (tokens.empty()) tokens.push_back(0);

        runner_.reset_kv();
        std::vector<float> logits;
        std::string err;

        const auto t_pp0 = std::chrono::steady_clock::now();
        if (!runner_.forward_batch(tokens.data(), (int)tokens.size(), 0, logits, false, err)) {
            record_event(rid, "failed", "error");
            std::lock_guard<std::mutex> lk(mu_);
            slot_state_ = "idle";
            send_json(fd, 500, "Internal Server Error",
                      "{\"error\":\"" + json_mini::escape(err) + "\"}");
            return;
        }
        const auto t_pp1 = std::chrono::steady_clock::now();
        const double pp_ms = std::max(0.001, std::chrono::duration<double, std::milli>(t_pp1 - t_pp0).count());
        const double pp_tok_s = (double)tokens.size() * 1000.0 / pp_ms;

        if (stream) {
            std::string sse_hdr =
                std::string("HTTP/1.1 200 OK\r\n"
                            "Content-Type: text/event-stream; charset=utf-8\r\n"
                            "Cache-Control: no-cache\r\n"
                            "X-Accel-Buffering: no\r\n") +
                kCorsHeaders +
                "Connection: close\r\n\r\n";
            bool ok = send_all(fd, sse_hdr);
            if (ok) {
                std::ostringstream c0;
                c0 << "data: {\"id\":\"" << comp_id << "\",\"object\":\"chat.completion.chunk\",\"created\":"
                   << created_ts << ",\"model\":\"" << json_mini::escape(cfg_.served_model_name)
                   << "\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\"},\"finish_reason\":null}]}\n\n";
                ok = send_all(fd, c0.str());
            }
            if (!ok) {
                std::lock_guard<std::mutex> lk(mu_);
                slot_state_ = "idle";
                record_event(rid, "aborted", "disconnect");
                return;
            }
        }

        std::mt19937 rng(sp.seed >= 0 ? (uint32_t)sp.seed : (uint32_t)std::random_device{}());
        std::vector<int32_t> history = tokens;
        ThinkStreamSplitter splitter;
        std::string full_content;
        std::string full_reasoning;
        int generated = 0;
        int pos = (int)tokens.size();
        bool disconnected = false;
        const auto t_tg0 = std::chrono::steady_clock::now();

        auto emit_sse_delta = [&](const std::string& content, const std::string& reasoning) -> bool {
            if (content.empty() && reasoning.empty()) return true;
            std::ostringstream ev;
            ev << "data: {\"id\":\"" << comp_id << "\",\"object\":\"chat.completion.chunk\",\"created\":"
               << created_ts << ",\"model\":\""
               << json_mini::escape(cfg_.served_model_name) << "\",\"choices\":[{\"index\":0,\"delta\":{";
            bool comma = false;
            if (!reasoning.empty()) {
                ev << "\"reasoning_content\":\"" << json_mini::escape(reasoning) << "\"";
                comma = true;
            }
            if (!content.empty()) {
                if (comma) ev << ",";
                ev << "\"content\":\"" << json_mini::escape(content) << "\"";
            }
            ev << "},\"finish_reason\":null}]}\n\n";
            return send_all(fd, ev.str());
        };

        // Buffer incomplete multi-byte UTF-8 sequences (e.g. Turkish chars / emojis split across
        // two GPT-2 BPE tokens) so every SSE JSON chunk is 100% valid UTF-8.
        std::string utf8_pending;
        auto push_utf8_piece = [&](const std::string& raw) -> bool {
            utf8_pending += raw;
            size_t valid_end = utf8_pending.size();
            // Check up to the last 3 bytes for an incomplete UTF-8 lead sequence.
            const size_t n = utf8_pending.size();
            for (size_t back = 1; back <= 3 && back <= n; ++back) {
                const uint8_t b = static_cast<uint8_t>(utf8_pending[n - back]);
                if ((b & 0x80u) == 0) break;  // ASCII ends cleanly
                if ((b & 0xC0u) == 0xC0u) {
                    const size_t expected =
                        ((b & 0xE0u) == 0xC0u) ? 2 :
                        ((b & 0xF0u) == 0xE0u) ? 3 :
                        ((b & 0xF8u) == 0xF0u) ? 4 : 1;
                    if (back < expected) {
                        valid_end = n - back;
                    }
                    break;
                }
            }
            if (valid_end == 0) return true;
            std::string ready = utf8_pending.substr(0, valid_end);
            utf8_pending.erase(0, valid_end);
            const auto delta = splitter.push(ready);
            full_content += delta.content;
            full_reasoning += delta.reasoning;
            if (stream && !emit_sse_delta(delta.content, delta.reasoning)) {
                disconnected = true;
                return false;
            }
            return true;
        };

        if (runner_.dspark_available() && cfg_.draft_window > 0 && max_tokens > 0 && pos < runner_.max_ctx()) {
            const int V = model_.cfg.n_vocab;
            int32_t next_id = sample_token(logits, history, sp, rng);
            {
                const std::string piece = model_.decode_token(next_id);
                history.push_back(next_id);
                ++generated;
                (void)push_utf8_piece(piece);
            }
            std::vector<int32_t> draft_toks;
            std::vector<int32_t> verify_toks;
            std::vector<float> logits_all;
            std::vector<float> logits_slice(V);

            while (!disconnected && generated < max_tokens && pos < runner_.max_ctx()) {
                const int avail = runner_.max_ctx() - pos - 1;
                const int want_w = std::min(cfg_.draft_window, std::min(runner_.dspark_block_size(), avail));
                draft_toks.clear();
                if (want_w > 0 && !runner_.dspark_draft(next_id, pos, want_w, cfg_.draft_conf, draft_toks, err)) {
                    break;
                }
                if (draft_toks.empty()) {
                    if (!runner_.forward_token(next_id, pos, logits, err)) break;
                    if (!runner_.dspark_update_from_last_forward(1, pos, err)) break;
                    ++pos;
                    next_id = sample_token(logits, history, sp, rng);
                    if (model_.is_stop_token(next_id)) break;
                    const std::string piece = model_.decode_token(next_id);
                    history.push_back(next_id);
                    ++generated;
                    if (!push_utf8_piece(piece)) break;
                    continue;
                }
                const int k = (int)draft_toks.size();
                verify_toks.resize((size_t)(1 + k));
                verify_toks[0] = next_id;
                for (int i = 0; i < k; ++i) verify_toks[1 + i] = draft_toks[i];
                const bool fast_greedy = (sp.temperature <= 0.0f && sp.repeat_penalty == 1.0f);
                std::vector<int32_t> greedy_ids;
                if (fast_greedy) {
                    if (!runner_.forward_batch_greedy_ids(verify_toks.data(), 1 + k, pos, greedy_ids, err)) break;
                } else {
                    if (!runner_.forward_batch(verify_toks.data(), 1 + k, pos, logits_all, true, err)) break;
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
                    if (model_.is_stop_token(sampled)) {
                        stop_now = true;
                        bonus_tok = sampled;
                        break;
                    }
                    const std::string piece = model_.decode_token(sampled);
                    history.push_back(sampled);
                    ++generated;
                    if (!push_utf8_piece(piece)) {
                        stop_now = true;
                        break;
                    }
                    if (generated >= max_tokens) {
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
                if (!stop_now && generated < max_tokens && pos + committed < runner_.max_ctx()) {
                    if (!runner_.dspark_update_from_last_forward(committed, pos, err)) break;
                }
                pos += committed;
                next_id = bonus_tok;
                if (stop_now) break;
            }
        } else {
            for (int step = 0; step < max_tokens && pos < runner_.max_ctx(); ++step) {
                const int32_t next_id = sample_token(logits, history, sp, rng);
                if (model_.is_stop_token(next_id) && step > 0) break;
                const std::string piece = model_.decode_token(next_id);
                history.push_back(next_id);
                ++generated;

                if (!push_utf8_piece(piece)) break;
                if (step + 1 < max_tokens && pos + 1 < runner_.max_ctx()) {
                    if (!runner_.forward_token(next_id, pos, logits, err)) break;
                    ++pos;
                }
            }
        }
        const auto tail_delta = splitter.flush();
        full_content += tail_delta.content;
        full_reasoning += tail_delta.reasoning;
        if (stream && !disconnected) {
            (void)emit_sse_delta(tail_delta.content, tail_delta.reasoning);
        }

        const auto t_tg1 = std::chrono::steady_clock::now();
        const double tg_ms = std::max(0.001, std::chrono::duration<double, std::milli>(t_tg1 - t_tg0).count());
        const double tg_tok_s = generated > 0 ? ((double)generated * 1000.0 / tg_ms) : 0.0;

        {
            std::lock_guard<std::mutex> lk(mu_);
            slot_state_ = "idle";
            total_generated_ += (uint64_t)generated;
            total_prompt_tokens_ += (uint64_t)tokens.size();
            last_prefill_tok_s_ = pp_tok_s;
            last_decode_tok_s_ = tg_tok_s;
        }
        record_event(rid, disconnected ? "aborted" : "completed", disconnected ? "disconnect" : "ok");

        if (stream) {
            if (!disconnected) {
                std::ostringstream tail;
                tail << "data: {\"id\":\"" << comp_id << "\",\"object\":\"chat.completion.chunk\",\"created\":"
                     << created_ts << ",\"model\":\""
                     << json_mini::escape(cfg_.served_model_name) << "\",\"choices\":[{\"index\":0,\"delta\":{},"
                     << "\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":" << tokens.size()
                     << ",\"completion_tokens\":" << generated
                     << ",\"total_tokens\":" << (tokens.size() + generated) << "}}\n\n"
                     << "data: [DONE]\n\n";
                send_all(fd, tail.str());
            }
        } else {
            std::ostringstream resp;
            resp << "{\"id\":\"" << comp_id << "\",\"object\":\"chat.completion\",\"created\":"
                 << created_ts << ",\"model\":\""
                 << json_mini::escape(cfg_.served_model_name)
                 << "\",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\""
                 << json_mini::escape(full_content) << "\"";
            if (!full_reasoning.empty()) {
                resp << ",\"reasoning_content\":\"" << json_mini::escape(full_reasoning) << "\"";
            }
            resp << "},\"finish_reason\":\"stop\"}],"
                 << "\"usage\":{\"prompt_tokens\":" << tokens.size()
                 << ",\"completion_tokens\":" << generated
                 << ",\"total_tokens\":" << (tokens.size() + generated) << "},"
                 << "\"timings\":{\"prompt_n\":" << tokens.size()
                 << ",\"prompt_per_second\":" << pp_tok_s
                 << ",\"predicted_n\":" << generated
                 << ",\"predicted_per_second\":" << tg_tok_s << "}}";
            send_json(fd, 200, "OK", resp.str());
        }
    }
};

}  // namespace strata::mc5
