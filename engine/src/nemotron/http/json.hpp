// http: json - the tiny JSON value, parser and escaper used by the HTTP server.
#pragma once

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

namespace strata::nemotron {

// ---------------------------------------------------------------- tiny JSON
struct JV {
    enum Type { NUL, BOOL, NUM, STR, ARR, OBJ } type = NUL;
    bool b = false;
    double num = 0.0;
    std::string str;
    std::vector<JV> arr;
    std::vector<std::pair<std::string, JV>> obj;
    const JV* get(const char* k) const {
        for (const auto& kv : obj)
            if (kv.first == k) return &kv.second;
        return nullptr;
    }
    std::string s(const char* k, const std::string& def = "") const {
        const JV* v = get(k);
        return v && v->type == STR ? v->str : def;
    }
    double n(const char* k, double def = 0) const {
        const JV* v = get(k);
        return v && v->type == NUM ? v->num : def;
    }
    bool flag(const char* k, bool def = false) const {
        const JV* v = get(k);
        return v && v->type == BOOL ? v->b : def;
    }
};

struct JP {
    const std::string& t;
    size_t i = 0;
    explicit JP(const std::string& s) : t(s) {}
    void ws() {
        while (i < t.size() && (t[i] == ' ' || t[i] == '\t' || t[i] == '\n' || t[i] == '\r')) ++i;
    }
    bool lit(const char* l) {
        const size_t n = std::strlen(l);
        if (t.compare(i, n, l) == 0) {
            i += n;
            return true;
        }
        return false;
    }
    static void put_utf8(std::string& o, uint32_t cp) {
        if (cp < 0x80) o += (char)cp;
        else if (cp < 0x800) {
            o += (char)(0xC0 | (cp >> 6));
            o += (char)(0x80 | (cp & 0x3F));
        } else {
            o += (char)(0xE0 | (cp >> 12));
            o += (char)(0x80 | ((cp >> 6) & 0x3F));
            o += (char)(0x80 | (cp & 0x3F));
        }
    }
    std::string str() {
        std::string o;
        if (i >= t.size() || t[i] != '"') return o;
        ++i;
        while (i < t.size() && t[i] != '"') {
            const char c = t[i++];
            if (c != '\\') {
                o += c;
                continue;
            }
            if (i >= t.size()) break;
            const char e = t[i++];
            switch (e) {
                case 'n': o += '\n'; break;
                case 't': o += '\t'; break;
                case 'r': o += '\r'; break;
                case 'b': o += '\b'; break;
                case 'f': o += '\f'; break;
                case 'u': {
                    uint32_t cp = 0;
                    for (int k = 0; k < 4 && i < t.size(); ++k) {
                        const char h = t[i++];
                        cp = cp * 16 + (uint32_t)(h >= '0' && h <= '9' ? h - '0' : (h | 32) - 'a' + 10);
                    }
                    put_utf8(o, cp);
                    break;
                }
                default: o += e;
            }
        }
        if (i < t.size()) ++i;
        return o;
    }
    JV value() {
        ws();
        JV v;
        if (i >= t.size()) return v;
        const char c = t[i];
        if (c == '"') {
            v.type = JV::STR;
            v.str = str();
            return v;
        }
        if (c == '{') {
            v.type = JV::OBJ;
            ++i;
            ws();
            if (i < t.size() && t[i] == '}') {
                ++i;
                return v;
            }
            while (i < t.size()) {
                ws();
                std::string k = str();
                ws();
                if (i < t.size() && t[i] == ':') ++i;
                JV val = value();
                v.obj.emplace_back(std::move(k), std::move(val));
                ws();
                if (i < t.size() && t[i] == ',') {
                    ++i;
                    continue;
                }
                if (i < t.size() && t[i] == '}') ++i;
                break;
            }
            return v;
        }
        if (c == '[') {
            v.type = JV::ARR;
            ++i;
            ws();
            if (i < t.size() && t[i] == ']') {
                ++i;
                return v;
            }
            while (i < t.size()) {
                v.arr.push_back(value());
                ws();
                if (i < t.size() && t[i] == ',') {
                    ++i;
                    continue;
                }
                if (i < t.size() && t[i] == ']') ++i;
                break;
            }
            return v;
        }
        if (lit("true")) {
            v.type = JV::BOOL;
            v.b = true;
            return v;
        }
        if (lit("false")) {
            v.type = JV::BOOL;
            v.b = false;
            return v;
        }
        if (lit("null")) return v;
        v.type = JV::NUM;
        const size_t st = i;
        while (i < t.size() && ((t[i] >= '0' && t[i] <= '9') || t[i] == '.' || t[i] == 'e' || t[i] == 'E' || t[i] == '-' ||
                                t[i] == '+'))
            ++i;
        v.num = std::strtod(t.substr(st, i - st).c_str(), nullptr);
        if (i == st) ++i;
        return v;
    }
};

std::string jesc(const std::string& s);

}  // namespace strata::nemotron

