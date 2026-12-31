// http: chat - render_chat, parse_think_opts, utf8_complete and utf8_clean definitions.
#include "http/chat.hpp"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <string>

namespace strata::nemotron {

namespace {

std::string lower_trim(const std::string& s) {
    size_t a = 0, b = s.size();
    while (a < b && (s[a] == ' ' || s[a] == '\t' || s[a] == '\n' || s[a] == '\r')) ++a;
    while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\t' || s[b - 1] == '\n' || s[b - 1] == '\r')) --b;
    std::string o = s.substr(a, b - a);
    for (char& c : o) c = (char)std::tolower((unsigned char)c);
    return o;
}

// A boolean a client may write as true/false or as the text "true"/"false"/"1"/"0" (frontend.py _flag reads the same).
bool flag_value(const JV& v, bool* out) {
    if (v.type == JV::BOOL) {
        *out = v.b;
        return true;
    }
    if (v.type == JV::NUM) {
        *out = v.num != 0.0;
        return true;
    }
    if (v.type == JV::STR) {
        const std::string s = lower_trim(v.str);
        if (s == "true" || s == "1") {
            *out = true;
            return true;
        }
        if (s == "false" || s == "0") {
            *out = false;
            return true;
        }
    }
    return false;
}

bool int_value(const JV& v, int* out) {
    if (v.type == JV::NUM) {
        *out = (int)v.num;
        return v.num == (double)*out;
    }
    if (v.type == JV::STR) {
        const std::string s = lower_trim(v.str);
        if (s.empty()) return false;
        char* end = nullptr;
        const long n = std::strtol(s.c_str(), &end, 10);
        if (end == s.c_str() || *end != '\0') return false;
        *out = (int)n;
        return n == (long)*out;
    }
    return false;
}

// The field in chat_template_kwargs when it is an object, else nullptr; a root field overrides it.
const JV* nested_or_root(const JV& req, const char* key) {
    const JV* v = nullptr;
    const JV* ctk = req.get("chat_template_kwargs");
    if (ctk && ctk->type == JV::OBJ) v = ctk->get(key);
    if (const JV* r = req.get(key)) v = r;
    return v;
}

}  // namespace

ThinkOpts parse_think_opts(const JV& req, std::string* err) {
    ThinkOpts o;
    if (err) err->clear();
    auto fail = [&](const std::string& m) {
        if (err) *err = m;
        ThinkOpts d;
        return d;
    };
    const JV* ctk = req.get("chat_template_kwargs");
    if (ctk && ctk->type != JV::OBJ && ctk->type != JV::NUL) return fail("chat_template_kwargs must be an object");
    if (const JV* et = nested_or_root(req, "enable_thinking")) {
        if (et->type != JV::NUL) {
            bool b = true;
            if (!flag_value(*et, &b)) return fail("enable_thinking must be a boolean");
            o.enable_thinking = b;
        }
    }
    if (const JV* ef = nested_or_root(req, "reasoning_effort")) {
        if (ef->type != JV::NUL) {
            if (ef->type != JV::STR) return fail("reasoning_effort must be a string");
            const std::string s = lower_trim(ef->str);
            if (s.empty() || s == "on" || s == "true") {
                // the template's default (enabled, no budget)
            } else if (s == "off" || s == "none" || s == "disabled" || s == "false" || s == "no_think") {
                o.enable_thinking = false;
            } else if (s == "low") {
                o.budget = 2048;
            } else if (s == "medium" || s == "high") {
                o.budget = 8192;
            } else if (s == "xhigh" || s == "max" || s == "maximum") {
                o.budget = 16384;
            } else {
                return fail("unknown reasoning_effort '" + ef->str + "': use off, low, high or xhigh");
            }
        }
    }
    if (const JV* bt = nested_or_root(req, "reasoning_budget_tokens")) {
        if (bt->type != JV::NUL) {
            int b = 0;
            if (!int_value(*bt, &b)) return fail("reasoning_budget_tokens must be a whole number");
            if (b < 0) return fail("reasoning_budget_tokens must be >= 0");
            o.budget = b;   // 0 = no cap; an explicit number overrides a level's preset
        }
    }
    if (!o.enable_thinking) o.budget = 0;
    return o;
}

// ---------------------------------------------------------------- chat template (ChatML, from the GGUF's chat_template)
std::string render_chat(const JV& messages, bool add_gen_prompt, bool enable_thinking) {
    std::string out;
    for (const JV& m : messages.arr) {
        const std::string role = m.s("role", "user");
        const std::string content = m.s("content", "");
        if (role == "assistant") {
            // the model's chat template (truncate_history_thinking) wraps history assistant content in an empty
            // think block and keeps only what follows the last </think> of an earlier reasoning
            std::string c = content;
            const size_t te = c.rfind("</think>");
            if (te != std::string::npos) {
                c = "<think></think>" + c.substr(te + 8);
            } else {
                const size_t ts = c.find("<think>");
                if (ts != std::string::npos) c = c.substr(0, ts);
                c = "<think></think>" + c;
            }
            out += "<|im_start|>assistant\n" + c + "<|im_end|>\n";
        } else {
            out += "<|im_start|>" + role + "\n" + content + "<|im_end|>\n";
        }
    }
    // the GGUF template's generation prompt: enable_thinking (its default) opens an empty think block, false closes it
    if (add_gen_prompt) out += enable_thinking ? "<|im_start|>assistant\n<think>\n" : "<|im_start|>assistant\n<think></think>";
    return out;
}

// Bytes of s that form complete UTF-8 sequences (a stream chunk may end mid-codepoint).
size_t utf8_complete(const std::string& s) {
    size_t i = 0;
    while (i < s.size()) {
        const unsigned char c = (unsigned char)s[i];
        size_t len = c < 0x80 ? 1 : (c >= 0xC2 && c < 0xE0 ? 2 : (c >= 0xE0 && c < 0xF0 ? 3 : (c >= 0xF0 && c < 0xF5 ? 4 : 1)));
        if (i + len > s.size()) break;
        bool ok = len > 1;
        for (size_t k = 1; k < len; ++k) ok = ok && (((unsigned char)s[i + k] & 0xC0) == 0x80);
        if (!ok) {
            ++i;   // invalid byte: pass it through
            continue;
        }
        i += len;
    }
    return i;
}

// Valid UTF-8 only: invalid bytes and truncated sequences become '?' (a byte-level token stream can carry a
// stray continuation byte where the model started a non-UTF-8 byte sequence; the JSON body must stay valid)
std::string utf8_clean(const std::string& s) {
    std::string o;
    o.reserve(s.size());
    size_t i = 0;
    while (i < s.size()) {
        const unsigned char c = (unsigned char)s[i];
        const size_t len = c < 0x80 ? 1 : (c >= 0xC2 && c < 0xE0 ? 2 : (c >= 0xE0 && c < 0xF0 ? 3 : (c >= 0xF0 && c < 0xF5 ? 4 : 0)));
        bool ok = len > 0 && i + len <= s.size();
        for (size_t k = 1; ok && k < len; ++k) ok = (((unsigned char)s[i + k] & 0xC0) == 0x80);
        if (ok) {
            o.append(s, i, len);
            i += len;
        } else {
            o += '?';
            ++i;
        }
    }
    return o;
}

}  // namespace strata::nemotron

