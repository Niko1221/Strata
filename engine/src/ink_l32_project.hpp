#pragma once
#include <charconv>
#include <cmath>
#include <cstdio>
#include <string>
#include <string_view>

namespace strata::inkling_l32 {
struct Options {
    std::string path;
    int first = 0, last = 0;
    float scale = 0;
};
// Published once before engine construction. No request-time switches or KV imports.
inline Options options;
template<class T> inline bool number(std::string_view v, T& result) {
    if (v.empty()) return false;
    const auto end = v.data() + v.size();
    auto r = std::from_chars(v.data(), end, result);
    return r.ec == std::errc{} && r.ptr == end;
}
inline bool parse(int& argc, char** argv, bool cuda, bool ink) {
    Options o;
    bool mode = false, direct = false, unsupported = false;
    int n = 1;
    for (int i = 1; i < argc; ++i) {
        std::string_view arg(argv[i]);
        if (arg == "--control-vector-scaled") {
            if (!o.path.empty() || ++i >= argc) return false;
            std::string_view value(argv[i]);
            auto colon = value.rfind(':');
            if (!colon || colon == value.npos || !number(value.substr(colon+1), o.scale) ||
                !std::isfinite(o.scale) || o.scale == 0) return false;
            o.path = value.substr(0, colon);
        } else if (arg == "--control-vector-layer-range") {
            if (o.first || i+2 >= argc || !number(argv[++i], o.first) || !number(argv[++i], o.last) ||
                o.first < 1 || o.first > o.last) return false;
        } else if (arg == "--cvec-mode") {
            if (mode || ++i >= argc || std::string_view(argv[i]) != "project") return false;
            mode = true;
        } else {
            if (arg.starts_with("--cvec") || arg.starts_with("--control-vector")) return false;
            direct |= ink ? (arg == "--native" || arg == "--model") : (arg == "--ids" || arg == "--tokens");
            unsupported |= arg == "--serve" || arg == "--version" || arg == "--info" || arg == "--cpu" ||
                arg == "--selfcheck" || arg == "--bench" || arg == "--turbo" || arg == "--probe-cap" ||
                arg == "--vision-encode" || arg == "--export-tokenizer" || arg == "--genjobs" ||
                arg.starts_with("--conversation-cache") || arg.starts_with("--tail-") || arg.starts_with("--slot-cache");
            argv[n++] = argv[i];
        }
    }
    if (n == argc) return true;
    if (!cuda || unsupported || !direct || !mode || o.path.empty() || !o.first || !options.path.empty()) return false;
    options = o;
    argc = n;
    argv[n] = nullptr;
    return true;
}
} // namespace strata::inkling_l32
