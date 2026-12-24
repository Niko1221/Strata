// The schema constraint of one request (see guard.hpp).  Written for Strata: the automaton follows the schema directly.
#include "strata/program/grammar/guard.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <limits>
#include <utility>

namespace strata::program::grammar {
namespace {

// ---- a minimal JSON reader (the request and the pack's tokenizer files) ----
struct Json {
    enum Type { Null, Bool, Num, Str, Arr, Obj } type = Null;
    std::string s;                                   // Str: the text; Num / Bool: as written
    std::vector<Json> a;                             // Arr
    std::vector<std::pair<std::string, Json>> o;     // Obj, in order
    const Json* get(const char* k) const {
        for (const auto& kv : o) if (kv.first == k) return &kv.second;
        return nullptr;
    }
};

void put_utf8(std::string& out, uint32_t c) {
    if (c < 0x80) out += (char) c;
    else if (c < 0x800) { out += (char) (0xC0 | (c >> 6)); out += (char) (0x80 | (c & 63)); }
    else if (c < 0x10000) { out += (char) (0xE0 | (c >> 12)); out += (char) (0x80 | ((c >> 6) & 63)); out += (char) (0x80 | (c & 63)); }
    else { out += (char) (0xF0 | (c >> 18)); out += (char) (0x80 | ((c >> 12) & 63)); out += (char) (0x80 | ((c >> 6) & 63)); out += (char) (0x80 | (c & 63)); }
}

struct Reader {
    std::string_view t;
    size_t i = 0;
    int depth = 0;
    void ws() { while (i < t.size() && (t[i] == ' ' || t[i] == '\n' || t[i] == '\r' || t[i] == '\t')) ++i; }
    bool eat(char c) { ws(); if (i < t.size() && t[i] == c) { ++i; return true; } return false; }
    bool hex4(uint32_t& v) {
        if (i + 4 > t.size()) return false;
        v = 0;
        for (int k = 0; k < 4; ++k) {
            const char c = t[i++];
            const int d = c >= '0' && c <= '9' ? c - '0' : c >= 'a' && c <= 'f' ? c - 'a' + 10 : c >= 'A' && c <= 'F' ? c - 'A' + 10 : -1;
            if (d < 0) return false;
            v = v * 16 + (uint32_t) d;
        }
        return true;
    }
    bool str(std::string& out) {
        out.clear();
        if (!eat('"')) return false;
        while (i < t.size()) {
            const char c = t[i++];
            if (c == '"') return true;
            if (c != '\\') { out += c; continue; }
            if (i >= t.size()) break;
            const char e = t[i++];
            if (e == 'n') out += '\n';
            else if (e == 't') out += '\t';
            else if (e == 'r') out += '\r';
            else if (e == 'b') out += '\b';
            else if (e == 'f') out += '\f';
            else if (e == 'u') {
                uint32_t v = 0, lo = 0;
                if (!hex4(v)) return false;
                if (v >= 0xD800 && v < 0xDC00 && i + 2 <= t.size() && t[i] == '\\' && t[i + 1] == 'u') {
                    i += 2;
                    if (!hex4(lo)) return false;
                    v = 0x10000 + ((v - 0xD800) << 10) + (lo - 0xDC00);
                }
                put_utf8(out, v);
            } else out += e;
        }
        return false;
    }
    bool value(Json& v) {
        ws();
        if (i >= t.size() || ++depth > 64) return false;
        bool ok = true;
        if (t[i] == '"') { v.type = Json::Str; ok = str(v.s); }
        else if (eat('[')) {
            v.type = Json::Arr;
            if (!eat(']')) { do { v.a.emplace_back(); ok = value(v.a.back()); } while (ok && eat(',')); ok = ok && eat(']'); }
        } else if (eat('{')) {
            v.type = Json::Obj;
            if (!eat('}')) {
                do { v.o.emplace_back(); ok = str(v.o.back().first) && eat(':') && value(v.o.back().second); } while (ok && eat(','));
                ok = ok && eat('}');
            }
        } else {
            const size_t b = i;
            while (i < t.size() && !std::strchr(",]} \n\r\t", t[i])) ++i;
            v.s = std::string(t.substr(b, i - b));
            v.type = v.s == "null" ? Json::Null : v.s == "true" || v.s == "false" ? Json::Bool : Json::Num;
            ok = !v.s.empty();
        }
        --depth;
        return ok;
    }
};

std::string quoted(const std::string& s) {
    std::string out = "\"";
    for (const char c : s) {
        if (c == '"' || c == '\\') { out += '\\'; out += c; }
        else if (c == '\n') out += "\\n";
        else if (c == '\t') out += "\\t";
        else if ((unsigned char) c < 0x20) { char b[8]; std::snprintf(b, sizeof b, "\\u%04x", c); out += b; }
        else out += c;
    }
    return out + "\"";
}

// ---- the schema, reduced to what is enforced; anything else is "any JSON value" ----
struct Node {
    enum Kind { Any, String, Integer, Number, Boolean, Nil, Array, Object, Enum } kind = Any;
    std::vector<std::string> literals;                        // Enum: JSON spellings
    std::vector<std::string> raw;                             // Enum: the strings without quotes (XML parameter values)
    std::vector<std::pair<std::string, const Node*>> props;   // Object
    std::set<std::string> required;
    bool closed = false;                                      // Object: only the declared keys
    const Node* items = nullptr;                              // Array
};

struct Function { std::string name; const Node* args; };

}  // namespace

struct Plan {
    bool tools = false, forced = false;
    std::deque<Node> nodes;
    std::vector<Function> funcs;
    const Node* root = nullptr;

    const Node* compile(const Json* s, int depth = 0) {
        nodes.emplace_back();
        Node& n = nodes.back();
        if (s == nullptr || s->type != Json::Obj || depth > 16) return &n;
        const Json* e = s->get("enum");
        const Json* c = s->get("const");
        if (c != nullptr || (e != nullptr && e->type == Json::Arr && !e->a.empty())) {
            for (size_t k = 0; k < (c ? 1 : e->a.size()); ++k) {
                const Json& v = c ? *c : e->a[k];
                if (v.type == Json::Arr || v.type == Json::Obj) return &n;   // composite members: not enforced
                n.literals.push_back(v.type == Json::Str ? quoted(v.s) : v.s);
                n.raw.push_back(v.s);
            }
            n.kind = Node::Enum;
            return &n;
        }
        const Json* t = s->get("type");
        const std::string type = t != nullptr && t->type == Json::Str ? t->s : "";
        if (type == "string") n.kind = Node::String;
        else if (type == "integer") n.kind = Node::Integer;
        else if (type == "number") n.kind = Node::Number;
        else if (type == "boolean") n.kind = Node::Boolean;
        else if (type == "null") n.kind = Node::Nil;
        else if (type == "array") { n.kind = Node::Array; n.items = compile(s->get("items"), depth + 1); }
        else if (type == "object" || (type.empty() && s->get("properties"))) {
            n.kind = Node::Object;
            const Json* p = s->get("properties");
            if (p != nullptr) for (const auto& kv : p->o) n.props.emplace_back(kv.first, compile(&kv.second, depth + 1));
            const Json* r = s->get("required");
            if (r != nullptr) for (const Json& v : r->a) n.required.insert(v.s);
            const Json* x = s->get("additionalProperties");
            const bool extra = x != nullptr && (x->type == Json::Obj || x->s == "true");
            const bool wider = s->get("patternProperties") || s->get("allOf") || s->get("anyOf") || s->get("oneOf") || s->get("$ref");
            n.closed = !extra && !wider && (!n.props.empty() || (x != nullptr && x->s == "false"));
            // a required name the schema never declares could not be written: no token would be left
            if (n.closed)
                for (auto it = n.required.begin(); it != n.required.end();) {
                    bool declared = false;
                    for (const auto& kv : n.props) declared = declared || kv.first == *it;
                    it = declared ? std::next(it) : n.required.erase(it);
                }
        }
        return &n;
    }
};

namespace {

// ---- the automaton ----
constexpr const char* kEnd = "\n</parameter>\n";
constexpr const char* kTag = "</parameter>";   // a text value ends at the tag, newlines or not
constexpr const char* kClose = "</function>\n</tool_call>";
constexpr const char* kCloseFlat = "</function></tool_call>";
constexpr const char* kCall = "<tool_call>";

struct Frame {   // one JSON value being written
    const Node* node;
    enum Phase { Value, Str, Num, Word, ObjFirst, ObjKey, Colon, ObjNext, ArrFirst, ArrNext } ph = Value;
    int sub = 0;                       // Str: 1 after a backslash, 2..5 in \uXXXX.  Num: the digit state
    bool key = false;                  // Str: an object key
    std::string buf{};                 // Word / key: what is written so far
    std::vector<std::string> words{};  // Word: the allowed spellings
    std::set<std::string> used{};      // Object: keys written
    const Node* child = nullptr;       // Object: the value schema after the key
};

constexpr int kMaxWs = 64;   // consecutive whitespace between JSON tokens: indented JSON goes well past 16
bool is_ws(char c) { return c == ' ' || c == '\n' || c == '\t' || c == '\r'; }

/// Whether buf + c begins one of the words.
bool extends(const std::vector<std::string>& words, const std::string& buf, char c) {
    for (const auto& w : words)
        if (w.size() > buf.size() && w[buf.size()] == c && w.compare(0, buf.size(), buf) == 0) return true;
    return false;
}
bool exact(const std::vector<std::string>& words, const std::string& buf) {
    return std::find(words.begin(), words.end(), buf) != words.end();
}

struct JsonMachine {
    std::deque<Node>* any = nullptr;   // the shared "any value" node lives in the plan
    std::vector<Frame> st;
    int ws = 0;                        // consecutive whitespace (capped: a constrained reply must not loop on it)

    void start(const Node* n) { st.clear(); st.push_back(Frame{n}); ws = 0; }
    bool done() const {
        if (st.empty()) return true;
        if (st.size() > 1) return false;
        const Frame& f = st.back();
        return (f.ph == Frame::Num && (f.sub == 1 || f.sub == 2 || f.sub == 4 || f.sub == 7)) || (f.ph == Frame::Word && exact(f.words, f.buf));
    }
    void pop() { st.pop_back(); }

    bool feed(char c, const Node* anyv) {
        if (st.empty()) return is_ws(c) && ++ws <= kMaxWs;
        Frame& f = st.back();
        const unsigned char u = (unsigned char) c;
        if (f.ph != Frame::Str && f.ph != Frame::Word && f.ph != Frame::Num && is_ws(c)) return ++ws <= kMaxWs;
        if (!is_ws(c)) ws = 0;
        switch (f.ph) {
        case Frame::Value: {
            const Node::Kind k = f.node->kind;
            const bool a = k == Node::Any;
            if (c == '"' && (a || k == Node::String)) { f.ph = Frame::Str; return true; }
            if (c == '{' && (a || k == Node::Object)) { f.ph = Frame::ObjFirst; return true; }
            if (c == '[' && (a || k == Node::Array)) { f.ph = Frame::ArrFirst; return true; }
            if ((c == '-' || (c >= '0' && c <= '9')) && (a || k == Node::Integer || k == Node::Number)) {
                f.ph = Frame::Num;
                f.sub = c == '-' ? 0 : c == '0' ? 1 : 2;
                return true;
            }
            f.words.clear();
            if (k == Node::Enum) f.words = f.node->literals;
            if (a || k == Node::Boolean) { f.words.push_back("true"); f.words.push_back("false"); }
            if (a || k == Node::Nil) f.words.push_back("null");
            if (!extends(f.words, "", c)) return false;
            f.ph = Frame::Word;
            f.buf = std::string(1, c);
            return true;
        }
        case Frame::Word:
            if (extends(f.words, f.buf, c)) { f.buf += c; return true; }
            if (!exact(f.words, f.buf)) return false;
            pop();
            return feed(c, anyv);
        case Frame::Str:
            if (f.sub >= 2) {
                if (!std::isxdigit(u)) return false;
                f.sub = f.sub == 5 ? 0 : f.sub + 1;
                if (f.key) f.buf += c;
                return true;
            }
            if (f.sub == 1) {
                if (!std::strchr("\"\\/bfnrtu", c) || c == '\0') return false;
                f.sub = c == 'u' ? 2 : 0;
                if (f.key) f.buf += c;
                return true;
            }
            if (c == '\\') { f.sub = 1; if (f.key) f.buf += c; return true; }
            if (u < 0x20) return false;
            if (c != '"') { if (f.key) f.buf += c; return true; }
            if (!f.key) { pop(); return true; }
            f.key = false;
            if (!f.used.insert(f.buf).second) return false;
            f.child = anyv;
            for (const auto& p : f.node->props)
                if (p.first == f.buf) f.child = p.second;
            f.ph = Frame::Colon;
            return true;
        case Frame::Num: {
            const bool d = c >= '0' && c <= '9', frac = f.node->kind != Node::Integer;
            // 0 after '-', 1 a leading 0, 2 integer digits, 3 after '.', 4 fraction digits, 5 after e, 6 after e+, 7 exponent
            int n = -1;
            if (f.sub == 0 && d) n = c == '0' ? 1 : 2;
            else if (f.sub == 2 && d) n = 2;
            else if ((f.sub == 1 || f.sub == 2) && c == '.' && frac) n = 3;
            else if ((f.sub == 3 || f.sub == 4) && d) n = 4;
            else if ((f.sub == 1 || f.sub == 2 || f.sub == 4) && (c == 'e' || c == 'E') && frac) n = 5;
            else if (f.sub == 5 && (c == '+' || c == '-')) n = 6;
            else if ((f.sub == 5 || f.sub == 6 || f.sub == 7) && d) n = 7;
            if (n >= 0) { f.sub = n; return true; }
            if (f.sub != 1 && f.sub != 2 && f.sub != 4 && f.sub != 7) return false;
            pop();
            return feed(c, anyv);
        }
        case Frame::ObjFirst:
        case Frame::ObjKey: {
            if (c == '}' && f.ph == Frame::ObjFirst) return close_object();
            if (c != '"') return false;
            if (!f.node->closed) { f.ph = Frame::Str; f.key = true; f.buf.clear(); return true; }
            f.words.clear();
            for (const auto& p : f.node->props)
                if (!f.used.count(p.first)) f.words.push_back(quoted(p.first));
            if (f.words.empty()) return false;
            f.buf = "\"";
            f.ph = Frame::Colon;
            f.sub = 1;   // the key is still being matched
            return true;
        }
        case Frame::Colon:
            if (f.sub == 1) {
                if (!extends(f.words, f.buf, c)) return false;
                f.buf += c;
                if (exact(f.words, f.buf)) {
                    for (const auto& p : f.node->props)
                        if (quoted(p.first) == f.buf) { f.used.insert(p.first); f.child = p.second; }
                    f.sub = 0;
                }
                return true;
            }
            if (c != ':') return false;
            f.ph = Frame::ObjNext;
            { const Node* ch = f.child; st.push_back(Frame{ch}); }
            return true;
        case Frame::ObjNext:
            if (c == '}') return close_object();
            if (c != ',') return false;
            if (f.node->closed && f.used.size() >= f.node->props.size()) return false;   // no key is left to write
            f.ph = Frame::ObjKey;
            return true;
        case Frame::ArrFirst:
        case Frame::ArrNext: {
            if (c == ']') { pop(); return true; }
            if (f.ph == Frame::ArrNext && c != ',') return false;
            const bool first = f.ph == Frame::ArrFirst;
            const Node* it = f.node->items != nullptr ? f.node->items : anyv;
            f.ph = Frame::ArrNext;
            st.push_back(Frame{it});
            return first ? feed(c, anyv) : true;
        }
        }
        return false;
    }
    bool close_object() {
        const Frame& f = st.back();
        for (const auto& r : f.node->required)
            if (!f.used.count(r)) return false;
        pop();
        return true;
    }
};

}  // namespace

struct State {
    enum Phase { Idle, Open, Fn, Param, Text, Value, Term, Json } ph = Idle;
    int k = 0;                        // Idle: matched bytes of <tool_call>; Text: of the value's end marker
    int calls = 0;
    std::string buf;                  // Fn / Param / Term: what is written so far
    std::vector<std::string> words;   // ... and the allowed spellings
    const Function* fn = nullptr;
    std::set<std::string> used;       // parameters written in this call
    JsonMachine json;
    bool raw_word = false;            // Value: a bare enum string (XML parameters are not quoted)
    bool newline = false;             // Param: the one newline after a text value's end tag may still come

    void expect(Phase p, std::vector<std::string> w) { ph = p; words = std::move(w); buf.clear(); }

    void offer_params() {
        std::vector<std::string> w;
        bool closable = true;
        for (const auto& p : fn->args->props) {
            if (!used.count(p.first)) w.push_back("<parameter=" + p.first + ">\n");
            if (!used.count(p.first) && fn->args->required.count(p.first)) closable = false;
        }
        if (closable) { w.push_back(kClose); w.push_back(kCloseFlat); }
        expect(Param, std::move(w));
    }
    void offer_functions(const Plan& plan, const std::string& lead) {
        std::vector<std::string> w;
        for (const auto& f : plan.funcs) w.push_back(lead + "\n<function=" + f.name + ">\n");
        expect(Fn, std::move(w));
    }
    void chosen(const Plan& plan) {
        if (ph == Fn) {
            const size_t a = buf.find("<function=") + 10;
            const std::string name = buf.substr(a, buf.size() - a - 2);
            for (const auto& f : plan.funcs) if (f.name == name) fn = &f;
            used.clear();
            offer_params();
        } else if (ph == Param) {
            if (buf == kClose || buf == kCloseFlat) { ph = Idle; k = 0; ++calls; return; }
            const std::string name = buf.substr(11, buf.size() - 13);
            used.insert(name);
            const Node* n = nullptr;
            for (const auto& p : fn->args->props) if (p.first == name) n = p.second;
            if (n->kind == Node::String || n->kind == Node::Any) { ph = Text; k = 0; return; }
            if (n->kind == Node::Enum) {
                std::vector<std::string> w;
                for (const auto& r : n->raw) w.push_back(r + kEnd);
                expect(Term, std::move(w));
                return;
            }
            json.start(n);
            ph = Value;
            raw_word = false;
        } else if (ph == Term) {
            offer_params();
        }
    }
    bool feed(const Plan& plan, char c, const Node* anyv) {
        switch (ph) {
        case Idle:
            k = c == kCall[k] ? k + 1 : c == kCall[0] ? 1 : 0;
            if (k == (int) std::strlen(kCall)) offer_functions(plan, "");
            return true;
        case Fn: case Param: case Term:
            if (ph == Param && newline) {
                newline = false;
                if (c == '\n') return true;
            }
            if (!extends(words, buf, c)) return false;
            buf += c;
            if (exact(words, buf)) chosen(plan);
            return true;
        case Text: {
            // the tag has one '<', so a mismatch restarts at most at this byte
            k = c == kTag[k] ? k + 1 : c == kTag[0] ? 1 : 0;
            if (k == (int) std::strlen(kTag)) { offer_params(); newline = true; }
            return true;
        }
        case Value:
            // Python-style booleans are accepted by the server's parser
            if (json.st.size() == 1 && json.st[0].ph == Frame::Value && json.st[0].node->kind == Node::Boolean && (c == 'T' || c == 'F')) {
                expect(Term, {std::string(c == 'T' ? "True" : "False") + kEnd});
                return feed(plan, c, anyv);
            }
            if (c == '\n' && json.done()) { expect(Term, {kEnd}); return feed(plan, c, anyv); }
            return json.feed(c, anyv);
        case Json:
            return json.feed(c, anyv);
        case Open:
            if (!extends(words, buf, c)) return false;
            buf += c;
            if (exact(words, buf)) { ph = Fn; chosen(plan); }
            return true;
        }
        return false;
    }
    bool idle() const { return ph == Idle; }
};

namespace {
const Node kAnyNode{};
bool feed_bytes(const Plan& plan, State& s, const std::string& b) {
    for (const char c : b)
        if (!s.feed(plan, c, &kAnyNode)) return false;
    return true;
}
bool may_end(const Plan& plan, const State& s) {
    if (!plan.tools) return s.json.done();
    return s.idle() && (!plan.forced || s.calls > 0);
}
}  // namespace

bool vocab_from_pack(std::string_view vocab_json, std::string_view types_json, size_t n_vocab,
                     const std::vector<int32_t>& end_ids, PackVocab& out, std::string& err) {
    Json types, vocab;
    Reader tr{types_json}, vr{vocab_json};
    if (!tr.value(types) || types.type != Json::Arr) { err = "token_type.json: not an array"; return false; }
    if (!vr.value(vocab) || vocab.type != Json::Obj) { err = "vocab.json: not an object"; return false; }
    // byte-level BPE (GPT-2's alphabet): printable bytes stand for themselves, the rest are U+0100 onwards in order
    int extra[256], n_extra = 0;
    for (int b = 0; b < 256; ++b)
        if (!((b >= 33 && b <= 126) || (b >= 161 && b <= 172) || b >= 174)) extra[n_extra++] = b;
    auto v = std::make_shared<Vocab>();
    v->bytes.resize(n_vocab);
    v->ends.insert(end_ids.begin(), end_ids.end());
    out = PackVocab{};
    for (const auto& kv : vocab.o) {
        const long id = std::strtol(kv.second.s.c_str(), nullptr, 10);
        if (id < 0 || (size_t) id >= n_vocab) continue;
        const std::string& key = kv.first;
        const int type = (size_t) id < types.a.size() ? std::atoi(types.a[(size_t) id].s.c_str()) : -1;
        const bool tag = key == "<think>" || key == "</think>" || key == "<tool_call>" || key == "</tool_call>";
        if (key == "<think>") out.think_open = (int32_t) id;
        if (key == "</think>") out.think_close = (int32_t) id;
        if (key == "<tool_call>") out.call_open = (int32_t) id;
        if (tag || type == 4) { v->bytes[(size_t) id] = key; continue; }   // literal (Qwen4 types the tags as control)
        if (type == 3 || type == 5 || type == 6) continue;
        std::string& b = v->bytes[(size_t) id];
        for (size_t i = 0; i < key.size();) {
            const unsigned char c = (unsigned char) key[i];
            const int len = c < 0x80 ? 1 : c < 0xE0 ? 2 : c < 0xF0 ? 3 : 4;
            uint32_t cp = len == 1 ? c : c & (0xFF >> (len + 1));
            for (int k = 1; k < len && i + k < key.size(); ++k) cp = (cp << 6) | (key[i + k] & 63);
            i += (size_t) len;
            if (cp < 256) b += (char) cp;
            else if (cp - 256 < (uint32_t) n_extra) b += (char) extra[cp - 256];
            else put_utf8(b, cp);
        }
    }
    out.vocab = std::move(v);
    return true;
}

Guard::Guard(PackVocab vocab) : pv_(std::move(vocab)) {}
Guard::~Guard() = default;

bool Guard::begin(const std::string& request, const int64_t* prompt, size_t n_prompt, std::string& err) {
    on_ = thinking_ = false;
    windows_ = misses_ = ns_ = 0;
    plan_ = std::make_unique<Plan>();
    st_ = std::make_unique<State>();
    Json q;
    Reader r{request};
    if (!r.value(q) || q.type != Json::Obj) { err = "not a JSON object"; return false; }
    const Json* kind = q.get("kind");
    const std::string k = kind != nullptr ? kind->s : "";
    // a call the server opened at the prompt's end (forced tool_choice, a resumed pass): only text and the <tool_call>
    // tag may stand after it, so the walk stops at any control token, a think tag or a closed call
    std::string opened;
    for (size_t i = n_prompt, seen = 0; i-- > 0 && seen < 256; ++seen) {
        const int64_t t = prompt[i];
        if (t < 0 || (size_t) t >= pv_.vocab->bytes.size() || t == pv_.think_open || t == pv_.think_close) break;
        const std::string& b = pv_.vocab->bytes[(size_t) t];
        if (b.empty() || b == "</tool_call>") break;
        if (t == pv_.call_open) {
            for (size_t j = i; j < n_prompt; ++j) opened += pv_.vocab->bytes[(size_t) prompt[j]];
            break;
        }
    }
    for (size_t i = n_prompt, seen = 0; i-- > 0 && seen < 16; ++seen) {
        if (prompt[i] == pv_.think_close) break;
        if (prompt[i] == pv_.think_open) { thinking_ = true; break; }
    }
    if (k == "json_object" || k == "json_schema") {
        static const Json object = [] { Json j; Reader x{"{\"type\":\"object\"}"}; x.value(j); return j; }();
        const Json* s = k == "json_object" ? &object : q.get("schema");
        if (s == nullptr) { err = "json_schema without a schema"; return false; }
        plan_->root = plan_->compile(s);
        st_->json.start(plan_->root);
        st_->ph = State::Json;
    } else if (k == "tools") {
        const Json* choice = q.get("tool_choice");
        std::string only;
        if (choice != nullptr && choice->s == "none") return true;
        if (choice != nullptr && choice->type == Json::Obj) {   // a named function; other objects are "auto"
            const Json* f = choice->get("function");
            const Json* n = f != nullptr ? f->get("name") : choice->get("name");
            if (n != nullptr) only = n->s;
        }
        plan_->tools = true;
        const Json* tools = q.get("tools");
        if (tools != nullptr) for (const Json& t : tools->a) {
            const Json* f = t.get("function") != nullptr ? t.get("function") : &t;
            const Json* name = f->get("name");
            if (name == nullptr || name->s.empty() || (!only.empty() && name->s != only)) continue;
            const Json* p = f->get("parameters") != nullptr ? f->get("parameters") : f->get("input_schema");
            Node* args = const_cast<Node*>(plan_->compile(p));
            args->kind = Node::Object;
            plan_->funcs.push_back({name->s, args});
        }
        if (plan_->funcs.empty()) { err = "tools: none named"; return false; }
        // a required call holds from the first token, unless the server already opened it in the prompt
        plan_->forced = opened.empty() && choice != nullptr && (!only.empty() || choice->s == "required");
        if (!opened.empty()) {
            State next = *st_;
            for (const char c : opened)
                if (!next.feed(*plan_, c, &kAnyNode)) return true;   // not a call this grammar can follow: the guard stays off
            *st_ = std::move(next);
        }
        if (plan_->forced) {
            std::vector<std::string> w;
            for (const auto& lead : {std::string(kCall), "\n" + std::string(kCall), "\n\n" + std::string(kCall)}) {
                st_->offer_functions(*plan_, lead);
                w.insert(w.end(), st_->words.begin(), st_->words.end());
            }
            st_->expect(State::Open, std::move(w));
        }
    } else {
        err = "unknown kind";
        return false;
    }
    on_ = true;
    return true;
}

bool Guard::enforcing() const { return on_ && !thinking_ && !(plan_->tools && st_->idle()); }

bool Guard::feed(int32_t token) {
    if (thinking_) {
        if (token == pv_.think_close) thinking_ = false;
        return true;
    }
    if (pv_.vocab->ends.count(token)) return may_end(*plan_, *st_);
    const bool text = token >= 0 && (size_t) token < pv_.vocab->bytes.size() && !pv_.vocab->bytes[(size_t) token].empty();
    if (!text) return plan_->tools && st_->idle();
    // a call starts at the <tool_call> token: the same letters quoted in an answer start nothing
    if (plan_->tools && st_->idle() && pv_.call_open >= 0 && token != pv_.call_open) return true;
    State next = *st_;
    if (!feed_bytes(*plan_, next, pv_.vocab->bytes[(size_t) token])) return false;
    *st_ = std::move(next);
    return true;
}

int Guard::scan(const int32_t* out, int rows) {
    const auto t0 = std::chrono::steady_clock::now();
    int miss = -1;
    for (int t = 0; t < rows; ++t)
        if (!feed(out[t])) { miss = t; break; }
    ++windows_;
    misses_ += miss >= 0;
    ns_ += std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count();
    return miss;
}

void Guard::mask_bias(const std::vector<float>& user_bias, std::vector<float>& bias) {
    const auto t0 = std::chrono::steady_clock::now();
    const size_t n = pv_.vocab->bytes.size();
    bias.assign(n, -std::numeric_limits<float>::infinity());
    const bool user = user_bias.size() == n;
    // only tokens whose first byte is possible are walked
    bool first[256];
    State probe;
    for (int c = 0; c < 256; ++c) { probe = *st_; first[c] = probe.feed(*plan_, (char) c, &kAnyNode); }
    for (size_t id = 0; id < n; ++id) {
        const std::string& b = pv_.vocab->bytes[id];
        bool ok;
        if (pv_.vocab->ends.count((int32_t) id)) ok = may_end(*plan_, *st_);
        else if (b.empty()) ok = plan_->tools && st_->idle();
        else if (!first[(unsigned char) b[0]]) ok = false;
        else if (b.size() == 1) ok = true;
        else { probe = *st_; ok = feed_bytes(*plan_, probe, b); }
        if (ok) bias[id] = user ? user_bias[id] : 0.0f;
    }
    ns_ += std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count();
}

bool Guard::take(int32_t token) {
    const auto t0 = std::chrono::steady_clock::now();
    const bool ok = feed(token);
    if (!ok) {
        std::fprintf(stderr, "strata grammar: a masked draw was refused; enforcement is off for this request\n");
        on_ = false;
    }
    ns_ += std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count();
    return ok;
}

}  // namespace strata::program::grammar
