// =============================================================================
// engine/src/nemochonk/nemochonk_grammar_mask.cpp
//
// Stage-1 JSON Schema Grammar Bitmask & Bit-Plane Pre-Filtered LM Head
// Evaluator for Strata NemoChonk.
// =============================================================================

#include "strata/nemochonk/nemochonk_grammar_mask.hpp"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>

namespace strata::nemochonk {

namespace {

enum JsonPhase : uint8_t {
    kPhaseExpectRootOpen    = 0u,
    kPhaseObjExpectKeyOrEnd = 1u,
    kPhaseObjExpectKey      = 2u,
    kPhaseObjInKey          = 3u,
    kPhaseObjExpectColon    = 4u,
    kPhaseObjExpectValue    = 5u,
    kPhaseObjAfterValue     = 6u,
    kPhaseInString          = 7u,
    kPhaseInStringEsc       = 8u,
    kPhaseInStringHex       = 9u,
    kPhaseInEnumString      = 10u,
    kPhaseInNumber          = 11u,
    kPhaseInLiteral         = 12u,
    kPhaseArrExpectElemOrEnd = 13u,
    kPhaseComplete          = 14u,
    kPhaseFailed            = 15u,
    kPhaseArrExpectElem     = 16u,
    kPhaseArrAfterElem      = 17u,
};

enum NumSubState : uint8_t {
    kNumSign      = 0u,
    kNumZero      = 1u,
    kNumIntDigits = 2u,
    kNumDot       = 3u,
    kNumFracDigits = 4u,
    kNumExpStart  = 5u,
    kNumExpSign   = 6u,
    kNumExpDigits = 7u,
};

enum LitKind : uint8_t {
    kLitTrue  = 0u,
    kLitFalse = 1u,
    kLitNull  = 2u,
};

inline constexpr uint8_t kTypeGenericAny   = 255u;
inline constexpr uint8_t kSchemaGenericObj = 255u;

inline constexpr uint8_t kFlagInGenericKey = 1u << 0;
inline constexpr uint8_t kFlagAllowFracExp = 1u << 1;

inline bool is_json_ws(uint8_t b) noexcept {
    return b == ' ' || b == '\t' || b == '\n' || b == '\r';
}

inline bool is_hex_digit(uint8_t b) noexcept {
    return (b >= '0' && b <= '9') || (b >= 'a' && b <= 'f') || (b >= 'A' && b <= 'F');
}

inline double now_us() noexcept {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double, std::micro>(clock::now().time_since_epoch()).count();
}

// -----------------------------------------------------------------------------
// Lightweight JSON Schema String Parser (`ToolDefinition::parameters_json`)
// -----------------------------------------------------------------------------
struct SJsonMember;
struct SJsonVal {
    enum Type { Null, Bool, Num, Str, Arr, Obj } type = Null;
    bool                     b = false;
    std::string              s;
    std::vector<SJsonVal>    a;
    std::vector<SJsonMember> o;

    const SJsonVal* get(std::string_view k) const noexcept;
};
struct SJsonMember {
    std::string k;
    SJsonVal    v;
};
const SJsonVal* SJsonVal::get(std::string_view k) const noexcept {
    if (type != Obj) return nullptr;
    for (const auto& m : o) {
        if (m.k == k) return &m.v;
    }
    return nullptr;
}

class SJsonParser {
public:
    SJsonParser(const char* p, size_t n) noexcept : p_(p), e_(p + n) {}

    SJsonVal parse() {
        SJsonVal v = parse_val();
        skip_ws();
        return v;
    }

private:
    const char* p_;
    const char* e_;

    void skip_ws() noexcept {
        while (p_ < e_ && is_json_ws(static_cast<uint8_t>(*p_))) ++p_;
    }

    [[noreturn]] void fail(const char* msg) {
        throw std::runtime_error(std::string("JSON schema parse error: ") + msg);
    }

    std::string parse_str() {
        if (p_ >= e_ || *p_ != '"') fail("expected '\"'");
        ++p_;
        std::string out;
        while (p_ < e_ && *p_ != '"') {
            if (*p_ == '\\') {
                ++p_;
                if (p_ >= e_) fail("unterminated escape");
                const char c = *p_++;
                switch (c) {
                    case '"':  out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/':  out.push_back('/'); break;
                    case 'b':  out.push_back('\b'); break;
                    case 'f':  out.push_back('\f'); break;
                    case 'n':  out.push_back('\n'); break;
                    case 'r':  out.push_back('\r'); break;
                    case 't':  out.push_back('\t'); break;
                    case 'u': {
                        if (e_ - p_ < 4) fail("short \\u escape");
                        uint32_t cp = static_cast<uint32_t>(
                            std::strtoul(std::string(p_, 4).c_str(), nullptr, 16)
                        );
                        p_ += 4;
                        if (cp < 0x80u) out.push_back(static_cast<char>(cp));
                        else if (cp < 0x800u) {
                            out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
                            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
                        } else {
                            out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
                            out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
                            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
                        }
                        break;
                    }
                    default: fail("invalid escape");
                }
            } else {
                out.push_back(*p_++);
            }
        }
        if (p_ >= e_ || *p_ != '"') fail("unterminated string");
        ++p_;
        return out;
    }

    SJsonVal parse_val() {
        skip_ws();
        if (p_ >= e_) fail("unexpected EOF");
        const char c = *p_;
        if (c == '{') {
            ++p_;
            SJsonVal v;
            v.type = SJsonVal::Obj;
            skip_ws();
            if (p_ < e_ && *p_ == '}') { ++p_; return v; }
            for (;;) {
                skip_ws();
                std::string k = parse_str();
                skip_ws();
                if (p_ >= e_ || *p_ != ':') fail("expected ':'");
                ++p_;
                v.o.push_back(SJsonMember{std::move(k), parse_val()});
                skip_ws();
                if (p_ < e_ && *p_ == ',') { ++p_; continue; }
                if (p_ < e_ && *p_ == '}') { ++p_; break; }
                fail("expected ',' or '}'");
            }
            return v;
        }
        if (c == '[') {
            ++p_;
            SJsonVal v;
            v.type = SJsonVal::Arr;
            skip_ws();
            if (p_ < e_ && *p_ == ']') { ++p_; return v; }
            for (;;) {
                v.a.push_back(parse_val());
                skip_ws();
                if (p_ < e_ && *p_ == ',') { ++p_; continue; }
                if (p_ < e_ && *p_ == ']') { ++p_; break; }
                fail("expected ',' or ']'");
            }
            return v;
        }
        if (c == '"') {
            SJsonVal v;
            v.type = SJsonVal::Str;
            v.s    = parse_str();
            return v;
        }
        if (c == 't' && e_ - p_ >= 4 && std::memcmp(p_, "true", 4) == 0) {
            p_ += 4; SJsonVal v; v.type = SJsonVal::Bool; v.b = true; return v;
        }
        if (c == 'f' && e_ - p_ >= 5 && std::memcmp(p_, "false", 5) == 0) {
            p_ += 5; SJsonVal v; v.type = SJsonVal::Bool; v.b = false; return v;
        }
        if (c == 'n' && e_ - p_ >= 4 && std::memcmp(p_, "null", 4) == 0) {
            p_ += 4; return SJsonVal{};
        }
        if (c == '-' || (c >= '0' && c <= '9')) {
            if (*p_ == '-') ++p_;
            while (p_ < e_ && ((*p_ >= '0' && *p_ <= '9') || *p_ == '.' ||
                               *p_ == 'e' || *p_ == 'E' || *p_ == '+' || *p_ == '-')) {
                ++p_;
            }
            SJsonVal v;
            v.type = SJsonVal::Num;
            return v;
        }
        fail("unexpected token");
    }
};

JsonPropType parse_prop_type_str(std::string_view t) noexcept {
    if (t == "number")  return JsonPropType::Number;
    if (t == "integer") return JsonPropType::Integer;
    if (t == "boolean") return JsonPropType::Boolean;
    if (t == "null")    return JsonPropType::Null;
    if (t == "array")   return JsonPropType::Array;
    if (t == "object")  return JsonPropType::Object;
    return JsonPropType::String;
}

JsonSchemaProperty build_prop_from_json(
    const std::string& name,
    const SJsonVal&    node,
    bool               is_req,
    bool               ordered
) {
    JsonSchemaProperty prop{};
    prop.name     = name;
    prop.required = is_req;

    if (const SJsonVal* en = node.get("enum")) {
        if (en->type == SJsonVal::Arr && !en->a.empty()) {
            prop.type = JsonPropType::Enum;
            for (const auto& item : en->a) {
                if (item.type == SJsonVal::Str) prop.enum_values.push_back(item.s);
            }
            if (!prop.enum_values.empty()) return prop;
        }
    }

    if (const SJsonVal* tp = node.get("type")) {
        if (tp->type == SJsonVal::Str) {
            prop.type = parse_prop_type_str(tp->s);
        }
    }

    if (prop.type == JsonPropType::Array) {
        if (const SJsonVal* items = node.get("items")) {
            if (const SJsonVal* itp = items->get("type")) {
                if (itp->type == SJsonVal::Str) {
                    prop.array_item_type = parse_prop_type_str(itp->s);
                }
            }
            if (prop.array_item_type == JsonPropType::Object) {
                if (const SJsonVal* subp = items->get("properties")) {
                    if (subp->type == SJsonVal::Obj) {
                        std::vector<std::string> req_names;
                        if (const SJsonVal* rq = items->get("required")) {
                            if (rq->type == SJsonVal::Arr) {
                                for (const auto& r : rq->a) {
                                    if (r.type == SJsonVal::Str) req_names.push_back(r.s);
                                }
                            }
                        }
                        for (const auto& m : subp->o) {
                            const bool r = std::find(req_names.begin(), req_names.end(), m.k) != req_names.end();
                            prop.nested_properties.push_back(
                                build_prop_from_json(m.k, m.v, r, ordered)
                            );
                        }
                    }
                }
            }
        }
    } else if (prop.type == JsonPropType::Object) {
        if (const SJsonVal* subp = node.get("properties")) {
            if (subp->type == SJsonVal::Obj) {
                std::vector<std::string> req_names;
                if (const SJsonVal* rq = node.get("required")) {
                    if (rq->type == SJsonVal::Arr) {
                        for (const auto& r : rq->a) {
                            if (r.type == SJsonVal::Str) req_names.push_back(r.s);
                        }
                    }
                }
                for (const auto& m : subp->o) {
                    const bool r = std::find(req_names.begin(), req_names.end(), m.k) != req_names.end();
                    prop.nested_properties.push_back(
                        build_prop_from_json(m.k, m.v, r, ordered)
                    );
                }
            }
        }
    }
    return prop;
}

} // namespace

// -----------------------------------------------------------------------------
// `JsonSchemaGrammarMask` Compilation & Vocabulary Pre-Indexing
// -----------------------------------------------------------------------------
void JsonSchemaGrammarMask::clear() noexcept {
    mode_         = GrammarMode::JsonObject;
    vocab_size_   = 0u;
    bitset_words_ = 0u;
    eos_id_       = -1;
    obj_schemas_.clear();
    enum_tries_.clear();
    token_arena_.clear();
    token_offsets_.clear();
    token_classes_.clear();
    token_flags_.clear();
    token_is_special_.clear();
    for (auto& vec : tokens_by_first_byte_) vec.clear();
    class_counts_.fill(0u);
    mask_pure_ws_.clear();
    mask_pure_string_safe_.clear();
    mask_pure_digits_.clear();
    string_edge_tokens_.clear();
    digit_mixed_tokens_.clear();
}

uint16_t JsonSchemaGrammarMask::build_enum_trie(const std::vector<std::string>& values) {
    const uint16_t idx = static_cast<uint16_t>(enum_tries_.size());
    enum_tries_.emplace_back();
    auto& trie = enum_tries_.back();
    trie.emplace_back();

    for (size_t vi = 0u; vi < values.size(); ++vi) {
        uint16_t cur = 0u;
        for (unsigned char c : values[vi]) {
            const int32_t nx = trie[cur].find_child(c);
            if (nx >= 0) {
                cur = static_cast<uint16_t>(nx);
            } else {
                const uint16_t next_id = static_cast<uint16_t>(trie.size());
                trie[cur].edges.push_back(TrieTransition{c, next_id});
                trie.emplace_back();
                cur = next_id;
            }
        }
        trie[cur].terminal_id = static_cast<int32_t>(vi);
    }
    return idx;
}

bool JsonSchemaGrammarMask::compile_object_schema(
    const JsonSchemaSpec& spec,
    uint8_t&              out_schema_idx,
    std::string*          err
) {
    if (obj_schemas_.size() >= 254u) {
        if (err) *err = "Too many nested JSON schemas (> 254)";
        return false;
    }
    if (!spec.ordered && spec.properties.size() > 32u) {
        if (err) *err = "Unordered object schema supports at most 32 properties";
        return false;
    }

    const uint8_t my_idx = static_cast<uint8_t>(obj_schemas_.size());
    obj_schemas_.emplace_back();
    out_schema_idx = my_idx;

    CompiledObjectSchema compiled{};
    compiled.ordered          = spec.ordered;
    compiled.allow_additional = spec.allow_additional_properties;
    compiled.properties.reserve(spec.properties.size());
    compiled.prop_trie.emplace_back();

    for (size_t pi = 0u; pi < spec.properties.size(); ++pi) {
        const auto& src = spec.properties[pi];
        CompiledProperty dst{};
        dst.name            = src.name;
        dst.type            = src.type;
        dst.required        = src.required;
        dst.array_item_type = src.array_item_type;

        if (src.required && pi < 32u) {
            compiled.required_mask |= (1u << pi);
        }
        if (src.type == JsonPropType::Enum) {
            if (src.enum_values.empty()) {
                if (err) *err = "Enum property '" + src.name + "' has no enum_values";
                return false;
            }
            dst.enum_trie_idx = build_enum_trie(src.enum_values);
        }
        if ((src.type == JsonPropType::Object ||
             (src.type == JsonPropType::Array && src.array_item_type == JsonPropType::Object)) &&
            !src.nested_properties.empty()) {
            JsonSchemaSpec sub_spec{};
            sub_spec.properties                  = src.nested_properties;
            sub_spec.ordered                     = spec.ordered;
            sub_spec.allow_additional_properties = spec.allow_additional_properties;
            uint8_t sub_idx = 255u;
            // Save partial compiled object and recurse cleanly
            if (!compile_object_schema(sub_spec, sub_idx, err)) return false;
            dst.nested_schema_idx = sub_idx;
        }
        compiled.properties.push_back(std::move(dst));

        // Insert property name into property trie
        uint16_t cur = 0u;
        auto mark_node = [&](uint16_t node_idx) {
            auto& nd = compiled.prop_trie[node_idx];
            if (pi < 32u) nd.prop_mask |= (1u << pi);
            nd.min_prop = std::min(nd.min_prop, static_cast<uint16_t>(pi));
            nd.max_prop = std::max(nd.max_prop, static_cast<uint16_t>(pi));
        };
        mark_node(cur);
        for (unsigned char c : src.name) {
            const int32_t nx = compiled.prop_trie[cur].find_child(c);
            if (nx >= 0) {
                cur = static_cast<uint16_t>(nx);
            } else {
                const uint16_t next_id = static_cast<uint16_t>(compiled.prop_trie.size());
                compiled.prop_trie[cur].edges.push_back(TrieTransition{c, next_id});
                compiled.prop_trie.emplace_back();
                cur = next_id;
            }
            mark_node(cur);
        }
        compiled.prop_trie[cur].terminal_id = static_cast<int32_t>(pi);
    }

    obj_schemas_[my_idx] = std::move(compiled);
    return true;
}

void JsonSchemaGrammarMask::index_vocabulary(const TekkenTokenizer& tok) {
    vocab_size_   = tok.vocab_size();
    bitset_words_ = (static_cast<size_t>(vocab_size_) + 63u) / 64u;
    eos_id_       = tok.special_ids().eos;

    token_offsets_.resize(static_cast<size_t>(vocab_size_) + 1u, 0u);
    token_classes_.assign(vocab_size_, static_cast<uint8_t>(TokenCharClass::Other));
    token_flags_.assign(vocab_size_, 0u);
    token_is_special_.assign(vocab_size_, 0u);

    mask_pure_ws_.assign(bitset_words_, 0ull);
    mask_pure_string_safe_.assign(bitset_words_, 0ull);
    mask_pure_digits_.assign(bitset_words_, 0ull);

    size_t total_bytes = 0u;
    for (uint32_t i = 0u; i < vocab_size_; ++i) {
        total_bytes += tok.token_bytes(static_cast<int32_t>(i)).size();
    }
    token_arena_.reserve(total_bytes);

    auto set_bit = [](std::vector<uint64_t>& vec, uint32_t idx) {
        vec[idx >> 6] |= (1ull << (idx & 63u));
    };

    for (uint32_t i = 0u; i < vocab_size_; ++i) {
        const std::string_view sv = tok.token_bytes(static_cast<int32_t>(i));
        token_offsets_[i] = static_cast<uint32_t>(token_arena_.size());
        token_arena_.append(sv);
        const bool is_sp = tok.is_special_token(static_cast<int32_t>(i));
        token_is_special_[i] = is_sp ? 1u : 0u;

        if (is_sp || sv.empty()) {
            ++class_counts_[static_cast<size_t>(TokenCharClass::Other)];
            continue;
        }

        const uint8_t b0 = static_cast<uint8_t>(sv[0]);
        tokens_by_first_byte_[b0].push_back(i);

        TokenCharClass cls = TokenCharClass::Other;
        if (is_json_ws(b0))                            cls = TokenCharClass::Whitespace;
        else if (b0 == '"')                            cls = TokenCharClass::Quote;
        else if (b0 == '{')                            cls = TokenCharClass::LBrace;
        else if (b0 == '}')                            cls = TokenCharClass::RBrace;
        else if (b0 == '[')                            cls = TokenCharClass::LBracket;
        else if (b0 == ']')                            cls = TokenCharClass::RBracket;
        else if (b0 == ':')                            cls = TokenCharClass::Colon;
        else if (b0 == ',')                            cls = TokenCharClass::Comma;
        else if ((b0 >= '0' && b0 <= '9') || b0 == '-') cls = TokenCharClass::DigitOrMinus;
        else if (b0 == 't' || b0 == 'f' || b0 == 'n')  cls = TokenCharClass::TrueFalseNull;
        else if ((b0 >= 'A' && b0 <= 'Z') || (b0 >= 'a' && b0 <= 'z') || b0 == '_') {
            cls = TokenCharClass::IdentAscii;
        }
        token_classes_[i] = static_cast<uint8_t>(cls);
        ++class_counts_[static_cast<size_t>(cls)];

        bool all_ws              = true;
        bool all_digits          = true;
        bool has_ctrl_pre_quote  = false;
        bool seen_quote          = false;
        bool has_q_bs            = false;
        for (unsigned char c : sv) {
            if (!is_json_ws(c)) all_ws = false;
            if (c < '0' || c > '9') all_digits = false;
            if (c == '"') { seen_quote = true; has_q_bs = true; }
            else if (c == '\\') { has_q_bs = true; }
            if (c < 0x20u && !seen_quote) has_ctrl_pre_quote = true;
        }

        if (all_ws) {
            set_bit(mask_pure_ws_, i);
        }
        if (all_digits) {
            set_bit(mask_pure_digits_, i);
        } else if (b0 >= '0' && b0 <= '9') {
            digit_mixed_tokens_.push_back(i);
        }

        // Check UTF-8 validity starting from utf8_rem = 0 inside JSON string
        bool utf8_ok       = !has_ctrl_pre_quote;
        uint8_t u_rem      = 0u;
        uint8_t u_mode     = 0u;
        for (size_t p = 0u; p < sv.size() && utf8_ok; ++p) {
            const uint8_t b = static_cast<uint8_t>(sv[p]);
            if (u_rem > 0u) {
                if ((b & 0xC0u) != 0x80u ||
                    (u_mode == 1u && b < 0xA0u) ||
                    (u_mode == 2u && b > 0x9Fu) ||
                    (u_mode == 3u && b < 0x90u) ||
                    (u_mode == 4u && b > 0x8Fu)) {
                    utf8_ok = false;
                } else {
                    u_mode = 0u;
                    --u_rem;
                }
                continue;
            }
            if (b < 0x80u) continue;
            if (b >= 0xC2u && b <= 0xDFu)      { u_rem = 1u; u_mode = 0u; }
            else if (b >= 0xE0u && b <= 0xEFu) {
                u_rem = 2u;
                u_mode = (b == 0xE0u) ? 1u : ((b == 0xEDu) ? 2u : 0u);
            } else if (b >= 0xF0u && b <= 0xF4u) {
                u_rem = 3u;
                u_mode = (b == 0xF0u) ? 3u : ((b == 0xF4u) ? 4u : 0u);
            } else {
                utf8_ok = false;
            }
        }

        if (utf8_ok && !has_q_bs && u_rem == 0u && !seen_quote) {
            set_bit(mask_pure_string_safe_, i);
        } else if (!has_ctrl_pre_quote && (b0 < 0x80u || b0 >= 0xC2u)) {
            string_edge_tokens_.push_back(i);
        }
    }
    token_offsets_[vocab_size_] = static_cast<uint32_t>(token_arena_.size());
}

bool JsonSchemaGrammarMask::compile(
    const TekkenTokenizer& tok,
    GrammarMode            mode,
    const JsonSchemaSpec&  schema,
    std::string*           err
) {
    clear();
    if (!tok.ready()) {
        if (err) *err = "TekkenTokenizer is not ready";
        return false;
    }

    mode_ = mode;
    if (mode == GrammarMode::JsonSchema) {
        uint8_t root_idx = 255u;
        if (!compile_object_schema(schema, root_idx, err)) {
            clear();
            return false;
        }
    }
    index_vocabulary(tok);
    return true;
}

bool JsonSchemaGrammarMask::compile_from_json_schema_str(
    const TekkenTokenizer& tok,
    std::string_view       json_schema,
    bool                   ordered,
    std::string*           err
) {
    try {
        const SJsonVal root = SJsonParser(json_schema.data(), json_schema.size()).parse();
        if (root.type != SJsonVal::Obj) {
            if (err) *err = "JSON schema must be an object";
            return false;
        }
        JsonSchemaSpec spec{};
        spec.ordered = ordered;
        if (const SJsonVal* addp = root.get("additionalProperties")) {
            if (addp->type == SJsonVal::Bool) spec.allow_additional_properties = addp->b;
        }
        std::vector<std::string> req_names;
        if (const SJsonVal* rq = root.get("required")) {
            if (rq->type == SJsonVal::Arr) {
                for (const auto& r : rq->a) {
                    if (r.type == SJsonVal::Str) req_names.push_back(r.s);
                }
            }
        }
        if (const SJsonVal* props = root.get("properties")) {
            if (props->type == SJsonVal::Obj) {
                for (const auto& m : props->o) {
                    const bool is_req =
                        std::find(req_names.begin(), req_names.end(), m.k) != req_names.end();
                    spec.properties.push_back(build_prop_from_json(m.k, m.v, is_req, ordered));
                }
            }
        }
        return compile(tok, GrammarMode::JsonSchema, spec, err);
    } catch (const std::exception& ex) {
        if (err) *err = ex.what();
        return false;
    }
}

JsonGrammarState JsonSchemaGrammarMask::initial_state() const noexcept {
    JsonGrammarState st{};
    st.phase       = kPhaseExpectRootOpen;
    st.active_type = kTypeGenericAny;
    st.active_sub  = (mode_ == GrammarMode::JsonSchema && !obj_schemas_.empty())
        ? 0u
        : kSchemaGenericObj;
    return st;
}

void JsonSchemaGrammarMask::refresh_object_eligibility(JsonGrammarState& st) const noexcept {
    if (st.depth == 0u) return;
    const JsonStackFrame& top = st.frames[st.depth - 1u];
    if (top.container_kind != 0u || top.schema_idx == kSchemaGenericObj ||
        top.schema_idx >= obj_schemas_.size()) {
        st.eligible_mask = UINT32_MAX;
        st.min_elig_idx  = 0u;
        st.max_elig_idx  = 255u;
        return;
    }

    const CompiledObjectSchema& sc = obj_schemas_[top.schema_idx];
    const size_t n = sc.properties.size();
    if (sc.ordered) {
        const uint8_t lo = top.next_prop_idx;
        if (lo >= n) {
            st.eligible_mask = 0u;
            st.min_elig_idx  = static_cast<uint8_t>(n);
            st.max_elig_idx  = 0u;
            return;
        }
        size_t hi = lo;
        while (hi + 1u < n && !sc.properties[hi].required) {
            ++hi;
        }
        st.min_elig_idx = lo;
        st.max_elig_idx = static_cast<uint8_t>(hi);
        uint32_t mask = 0u;
        for (size_t j = lo; j <= hi && j < 32u; ++j) {
            mask |= (1u << j);
        }
        st.eligible_mask = mask;
    } else {
        st.min_elig_idx  = 0u;
        st.max_elig_idx  = static_cast<uint8_t>(n > 0u ? n - 1u : 0u);
        uint32_t all     = (n >= 32u) ? UINT32_MAX : ((1u << n) - 1u);
        st.eligible_mask = all & (~top.present_mask);
    }
}

bool JsonSchemaGrammarMask::can_close_top_object(const JsonGrammarState& st) const noexcept {
    if (st.depth == 0u) return false;
    const JsonStackFrame& top = st.frames[st.depth - 1u];
    if (top.schema_idx == kSchemaGenericObj || top.schema_idx >= obj_schemas_.size()) {
        return true;
    }
    const CompiledObjectSchema& sc = obj_schemas_[top.schema_idx];
    if (sc.ordered) {
        for (size_t j = top.next_prop_idx; j < sc.properties.size(); ++j) {
            if (sc.properties[j].required) return false;
        }
        return true;
    }
    return (top.present_mask & sc.required_mask) == sc.required_mask;
}

bool JsonSchemaGrammarMask::can_add_another_prop(const JsonGrammarState& st) const noexcept {
    if (st.depth == 0u) return false;
    const JsonStackFrame& top = st.frames[st.depth - 1u];
    if (top.schema_idx == kSchemaGenericObj || top.schema_idx >= obj_schemas_.size()) {
        return true;
    }
    const CompiledObjectSchema& sc = obj_schemas_[top.schema_idx];
    if (sc.allow_additional) return true;
    return st.eligible_mask != 0u ||
           (sc.ordered && st.min_elig_idx <= st.max_elig_idx &&
            st.min_elig_idx < sc.properties.size());
}

bool JsonSchemaGrammarMask::enter_value_byte(JsonGrammarState& st, uint8_t b) const noexcept {
    const uint8_t t = st.active_type;
    auto can_be = [&](JsonPropType pt) -> bool {
        return t == kTypeGenericAny || t == static_cast<uint8_t>(pt);
    };

    if (b == '"') {
        if (t == static_cast<uint8_t>(JsonPropType::Enum)) {
            st.phase     = kPhaseInEnumString;
            st.trie_node = 0u;
            return true;
        }
        if (can_be(JsonPropType::String)) {
            st.phase     = kPhaseInString;
            st.sub_state = 0u;
            st.utf8_rem  = 0u;
            st.utf8_mode = 0u;
            st.flags    &= static_cast<uint8_t>(~kFlagInGenericKey);
            return true;
        }
        return false;
    }
    if (b == '{') {
        if (!can_be(JsonPropType::Object)) return false;
        if (st.depth >= JsonGrammarState::kMaxDepth) return false;
        const uint8_t sub_sc = (t == static_cast<uint8_t>(JsonPropType::Object))
            ? st.active_sub
            : kSchemaGenericObj;
        JsonStackFrame& nf = st.frames[st.depth++];
        nf.present_mask   = 0u;
        nf.container_kind = 0u;
        nf.schema_idx     = sub_sc;
        nf.next_prop_idx  = 0u;
        nf.active_prop    = 0u;
        st.phase          = kPhaseObjExpectKeyOrEnd;
        refresh_object_eligibility(st);
        return true;
    }
    if (b == '[') {
        if (!can_be(JsonPropType::Array)) return false;
        if (st.depth >= JsonGrammarState::kMaxDepth) return false;
        const uint8_t elem_type = (t == static_cast<uint8_t>(JsonPropType::Array))
            ? st.active_sub
            : kTypeGenericAny;
        uint8_t elem_schema = kSchemaGenericObj;
        if (t == static_cast<uint8_t>(JsonPropType::Array) && st.depth > 0u) {
            const JsonStackFrame& cur = st.frames[st.depth - 1u];
            if (cur.container_kind == 0u && cur.schema_idx < obj_schemas_.size() &&
                cur.active_prop < obj_schemas_[cur.schema_idx].properties.size()) {
                elem_schema = obj_schemas_[cur.schema_idx].properties[cur.active_prop].nested_schema_idx;
            }
        }
        JsonStackFrame& nf = st.frames[st.depth++];
        nf.present_mask   = 0u;
        nf.container_kind = 1u;
        nf.schema_idx     = elem_schema;
        nf.next_prop_idx  = 0u;
        nf.active_prop    = elem_type;
        st.phase          = kPhaseArrExpectElemOrEnd;
        st.active_type    = elem_type;
        st.active_sub     = elem_schema;
        return true;
    }
    if (b == '-' || (b >= '0' && b <= '9')) {
        if (!can_be(JsonPropType::Number) && !can_be(JsonPropType::Integer)) return false;
        const bool allow_frac = (t != static_cast<uint8_t>(JsonPropType::Integer));
        st.phase = kPhaseInNumber;
        if (allow_frac) st.flags |= kFlagAllowFracExp;
        else            st.flags &= static_cast<uint8_t>(~kFlagAllowFracExp);
        if (b == '-')      st.sub_state = kNumSign;
        else if (b == '0') st.sub_state = kNumZero;
        else               st.sub_state = kNumIntDigits;
        return true;
    }
    if (b == 't' || b == 'f') {
        if (!can_be(JsonPropType::Boolean)) return false;
        st.phase     = kPhaseInLiteral;
        st.sub_state = static_cast<uint8_t>(((b == 't' ? kLitTrue : kLitFalse) << 4) | 1u);
        return true;
    }
    if (b == 'n') {
        if (!can_be(JsonPropType::Null)) return false;
        st.phase     = kPhaseInLiteral;
        st.sub_state = static_cast<uint8_t>((kLitNull << 4) | 1u);
        return true;
    }
    return false;
}

bool JsonSchemaGrammarMask::finish_value_and_redispatch(
    JsonGrammarState& st,
    uint8_t           b
) const noexcept {
    if (st.depth == 0u) {
        st.phase = kPhaseComplete;
    } else if (st.frames[st.depth - 1u].container_kind == 0u) {
        st.phase = kPhaseObjAfterValue;
        refresh_object_eligibility(st);
    } else {
        st.phase = kPhaseArrAfterElem;
    }
    return step_byte_internal(st, b, true);
}

bool JsonSchemaGrammarMask::step_byte_internal(
    JsonGrammarState& st,
    uint8_t           b,
    bool              mid_token
) const noexcept {
    auto transition_after_value = [&]() {
        if (st.depth == 0u) {
            st.phase = kPhaseComplete;
        } else if (st.frames[st.depth - 1u].container_kind == 0u) {
            st.phase = kPhaseObjAfterValue;
            refresh_object_eligibility(st);
        } else {
            st.phase = kPhaseArrAfterElem;
        }
    };

    switch (st.phase) {
        case kPhaseComplete: {
            return mid_token && is_json_ws(b);
        }
        case kPhaseFailed: {
            return false;
        }
        case kPhaseExpectRootOpen: {
            if (is_json_ws(b)) return true;
            if (b != '{') return false;
            JsonStackFrame& nf = st.frames[st.depth++];
            nf.present_mask   = 0u;
            nf.container_kind = 0u;
            nf.schema_idx     = (mode_ == GrammarMode::JsonSchema && !obj_schemas_.empty())
                ? 0u
                : kSchemaGenericObj;
            nf.next_prop_idx  = 0u;
            nf.active_prop    = 0u;
            st.phase          = kPhaseObjExpectKeyOrEnd;
            refresh_object_eligibility(st);
            return true;
        }
        case kPhaseObjExpectKeyOrEnd:
        case kPhaseObjExpectKey: {
            if (is_json_ws(b)) return true;
            if (b == '}') {
                if (st.phase == kPhaseObjExpectKey) return false; // No trailing comma!
                if (!can_close_top_object(st)) return false;
                --st.depth;
                transition_after_value();
                return true;
            }
            if (b == '"') {
                const JsonStackFrame& top = st.frames[st.depth - 1u];
                if (top.schema_idx == kSchemaGenericObj || top.schema_idx >= obj_schemas_.size()) {
                    st.phase     = kPhaseInString;
                    st.sub_state = 0u;
                    st.utf8_rem  = 0u;
                    st.utf8_mode = 0u;
                    st.flags    |= kFlagInGenericKey;
                    return true;
                }
                const CompiledObjectSchema& sc = obj_schemas_[top.schema_idx];
                if (!can_add_another_prop(st)) return false;
                st.phase     = kPhaseObjInKey;
                st.trie_node = 0u;
                st.flags    &= static_cast<uint8_t>(~kFlagInGenericKey);
                if (sc.ordered && st.min_elig_idx > st.max_elig_idx && sc.allow_additional) {
                    st.phase     = kPhaseInString;
                    st.sub_state = 0u;
                    st.utf8_rem  = 0u;
                    st.utf8_mode = 0u;
                    st.flags    |= kFlagInGenericKey;
                }
                return true;
            }
            return false;
        }
        case kPhaseObjInKey: {
            JsonStackFrame& top = st.frames[st.depth - 1u];
            const CompiledObjectSchema& sc = obj_schemas_[top.schema_idx];
            const auto& nd = sc.prop_trie[st.trie_node];

            auto prop_is_eligible = [&](int32_t pi) -> bool {
                if (pi < 0 || static_cast<size_t>(pi) >= sc.properties.size()) return false;
                if (sc.ordered) {
                    return pi >= static_cast<int32_t>(st.min_elig_idx) &&
                           pi <= static_cast<int32_t>(st.max_elig_idx);
                }
                return (pi < 32) && ((st.eligible_mask & (1u << pi)) != 0u);
            };
            auto node_has_eligible = [&](uint16_t node_idx) -> bool {
                const auto& cnd = sc.prop_trie[node_idx];
                if (sc.ordered) {
                    return cnd.min_prop <= st.max_elig_idx && cnd.max_prop >= st.min_elig_idx;
                }
                return (cnd.prop_mask & st.eligible_mask) != 0u;
            };

            if (b == '"') {
                if (!prop_is_eligible(nd.terminal_id)) return false;
                const uint8_t pi = static_cast<uint8_t>(nd.terminal_id);
                top.active_prop = pi;
                if (pi < 32u) top.present_mask |= (1u << pi);
                if (sc.ordered) top.next_prop_idx = static_cast<uint8_t>(pi + 1u);
                st.phase = kPhaseObjExpectColon;
                return true;
            }

            const int32_t nx = nd.find_child(b);
            if (nx >= 0 && node_has_eligible(static_cast<uint16_t>(nx))) {
                st.trie_node = static_cast<uint16_t>(nx);
                return true;
            }
            if (sc.allow_additional && st.trie_node == 0u && can_close_top_object(st)) {
                st.phase     = kPhaseInString;
                st.sub_state = 0u;
                st.utf8_rem  = 0u;
                st.utf8_mode = 0u;
                st.flags    |= kFlagInGenericKey;
                return step_byte_internal(st, b, true);
            }
            return false;
        }
        case kPhaseObjExpectColon: {
            if (is_json_ws(b)) return true;
            if (b != ':') return false;
            const JsonStackFrame& top = st.frames[st.depth - 1u];
            if (top.schema_idx == kSchemaGenericObj || top.schema_idx >= obj_schemas_.size() ||
                (st.flags & kFlagInGenericKey) != 0u) {
                st.active_type = kTypeGenericAny;
                st.active_sub  = kSchemaGenericObj;
            } else {
                const auto& prop = obj_schemas_[top.schema_idx].properties[top.active_prop];
                st.active_type = static_cast<uint8_t>(prop.type);
                if (prop.type == JsonPropType::Enum) {
                    st.active_sub = static_cast<uint8_t>(prop.enum_trie_idx);
                } else if (prop.type == JsonPropType::Array) {
                    st.active_sub = static_cast<uint8_t>(prop.array_item_type);
                } else {
                    st.active_sub = prop.nested_schema_idx;
                }
            }
            st.flags &= static_cast<uint8_t>(~kFlagInGenericKey);
            st.phase  = kPhaseObjExpectValue;
            return true;
        }
        case kPhaseObjExpectValue: {
            if (is_json_ws(b)) return true;
            return enter_value_byte(st, b);
        }
        case kPhaseObjAfterValue: {
            if (is_json_ws(b)) return true;
            if (b == ',') {
                if (!can_add_another_prop(st)) return false;
                st.phase = kPhaseObjExpectKey;
                return true;
            }
            if (b == '}') {
                if (!can_close_top_object(st)) return false;
                --st.depth;
                transition_after_value();
                return true;
            }
            return false;
        }
        case kPhaseArrExpectElemOrEnd:
        case kPhaseArrExpectElem: {
            if (is_json_ws(b)) return true;
            if (b == ']') {
                if (st.phase == kPhaseArrExpectElem) return false; // No trailing comma!
                --st.depth;
                transition_after_value();
                return true;
            }
            const JsonStackFrame& top = st.frames[st.depth - 1u];
            st.active_type = top.active_prop;
            st.active_sub  = top.schema_idx;
            return enter_value_byte(st, b);
        }
        case kPhaseArrAfterElem: {
            if (is_json_ws(b)) return true;
            if (b == ',') {
                st.phase = kPhaseArrExpectElem;
                return true;
            }
            if (b == ']') {
                --st.depth;
                transition_after_value();
                return true;
            }
            return false;
        }
        case kPhaseInString: {
            if (st.utf8_rem > 0u) {
                if ((b & 0xC0u) != 0x80u) return false;
                if ((st.utf8_mode == 1u && b < 0xA0u) ||
                    (st.utf8_mode == 2u && b > 0x9Fu) ||
                    (st.utf8_mode == 3u && b < 0x90u) ||
                    (st.utf8_mode == 4u && b > 0x8Fu)) {
                    return false;
                }
                st.utf8_mode = 0u;
                --st.utf8_rem;
                return true;
            }
            if (b == '"') {
                if ((st.flags & kFlagInGenericKey) != 0u) {
                    st.phase = kPhaseObjExpectColon;
                } else {
                    transition_after_value();
                }
                return true;
            }
            if (b == '\\') {
                st.phase = kPhaseInStringEsc;
                return true;
            }
            if (b < 0x20u) return false;
            if (b < 0x80u) return true;
            if (b >= 0xC2u && b <= 0xDFu) {
                st.utf8_rem  = 1u;
                st.utf8_mode = 0u;
                return true;
            }
            if (b >= 0xE0u && b <= 0xEFu) {
                st.utf8_rem  = 2u;
                st.utf8_mode = (b == 0xE0u) ? 1u : ((b == 0xEDu) ? 2u : 0u);
                return true;
            }
            if (b >= 0xF0u && b <= 0xF4u) {
                st.utf8_rem  = 3u;
                st.utf8_mode = (b == 0xF0u) ? 3u : ((b == 0xF4u) ? 4u : 0u);
                return true;
            }
            return false;
        }
        case kPhaseInStringEsc: {
            if (b == '"' || b == '\\' || b == '/' || b == 'b' || b == 'f' ||
                b == 'n' || b == 'r' || b == 't') {
                st.phase = kPhaseInString;
                return true;
            }
            if (b == 'u') {
                st.phase     = kPhaseInStringHex;
                st.sub_state = 4u;
                return true;
            }
            return false;
        }
        case kPhaseInStringHex: {
            if (!is_hex_digit(b)) return false;
            if (st.sub_state <= 1u) {
                st.phase     = kPhaseInString;
                st.sub_state = 0u;
            } else {
                --st.sub_state;
            }
            return true;
        }
        case kPhaseInEnumString: {
            if (st.active_sub >= enum_tries_.size()) return false;
            const auto& trie = enum_tries_[st.active_sub];
            if (st.trie_node >= trie.size()) return false;
            const auto& nd = trie[st.trie_node];
            if (b == '"') {
                if (nd.terminal_id < 0) return false;
                transition_after_value();
                return true;
            }
            const int32_t nx = nd.find_child(b);
            if (nx < 0) return false;
            st.trie_node = static_cast<uint16_t>(nx);
            return true;
        }
        case kPhaseInNumber: {
            const bool allow_frac = (st.flags & kFlagAllowFracExp) != 0u;
            switch (st.sub_state) {
                case kNumSign:
                    if (b == '0') { st.sub_state = kNumZero; return true; }
                    if (b >= '1' && b <= '9') { st.sub_state = kNumIntDigits; return true; }
                    return false;
                case kNumZero:
                    if (allow_frac && b == '.') { st.sub_state = kNumDot; return true; }
                    if (allow_frac && (b == 'e' || b == 'E')) { st.sub_state = kNumExpStart; return true; }
                    if (b >= '0' && b <= '9') return false; // No leading zeros in JSON
                    return finish_value_and_redispatch(st, b);
                case kNumIntDigits:
                    if (b >= '0' && b <= '9') return true;
                    if (allow_frac && b == '.') { st.sub_state = kNumDot; return true; }
                    if (allow_frac && (b == 'e' || b == 'E')) { st.sub_state = kNumExpStart; return true; }
                    return finish_value_and_redispatch(st, b);
                case kNumDot:
                    if (b >= '0' && b <= '9') { st.sub_state = kNumFracDigits; return true; }
                    return false;
                case kNumFracDigits:
                    if (b >= '0' && b <= '9') return true;
                    if (b == 'e' || b == 'E') { st.sub_state = kNumExpStart; return true; }
                    return finish_value_and_redispatch(st, b);
                case kNumExpStart:
                    if (b == '+' || b == '-') { st.sub_state = kNumExpSign; return true; }
                    if (b >= '0' && b <= '9') { st.sub_state = kNumExpDigits; return true; }
                    return false;
                case kNumExpSign:
                    if (b >= '0' && b <= '9') { st.sub_state = kNumExpDigits; return true; }
                    return false;
                case kNumExpDigits:
                    if (b >= '0' && b <= '9') return true;
                    return finish_value_and_redispatch(st, b);
                default:
                    return false;
            }
        }
        case kPhaseInLiteral: {
            static constexpr const char* kLits[3] = {"true", "false", "null"};
            static constexpr uint8_t     kLens[3] = {4u, 5u, 4u};
            const uint8_t kind = (st.sub_state >> 4) & 0x03u;
            const uint8_t pos  = st.sub_state & 0x0Fu;
            if (kind > 2u || pos >= kLens[kind]) return false;
            if (b != static_cast<uint8_t>(kLits[kind][pos])) return false;
            if (pos + 1u >= kLens[kind]) {
                transition_after_value();
            } else {
                st.sub_state = static_cast<uint8_t>((kind << 4) | (pos + 1u));
            }
            return true;
        }
        default:
            return false;
    }
}

bool JsonSchemaGrammarMask::step_byte(JsonGrammarState& state, uint8_t b) const noexcept {
    if (!step_byte_internal(state, b, false)) {
        state.phase = kPhaseFailed;
        return false;
    }
    return true;
}

bool JsonSchemaGrammarMask::step_bytes(JsonGrammarState& state, std::string_view bytes) const noexcept {
    if (bytes.empty()) return !state.is_failed();
    for (size_t i = 0u; i < bytes.size(); ++i) {
        if (!step_byte_internal(state, static_cast<uint8_t>(bytes[i]), i > 0u)) {
            state.phase = kPhaseFailed;
            return false;
        }
    }
    return true;
}

bool JsonSchemaGrammarMask::step_token_internal(
    JsonGrammarState& state,
    int32_t           token_id
) const noexcept {
    if (!ready() || token_id < 0 || static_cast<uint32_t>(token_id) >= vocab_size_) {
        return false;
    }
    if (state.is_complete()) {
        return token_id == eos_id_;
    }
    if (state.is_failed() || token_is_special_[static_cast<size_t>(token_id)] != 0u) {
        return false;
    }
    const uint32_t beg = token_offsets_[static_cast<size_t>(token_id)];
    const uint32_t end = token_offsets_[static_cast<size_t>(token_id) + 1u];
    if (beg >= end) return false;
    for (uint32_t p = beg; p < end; ++p) {
        if (!step_byte_internal(state, static_cast<uint8_t>(token_arena_[p]), p > beg)) {
            return false;
        }
    }
    return true;
}

bool JsonSchemaGrammarMask::step_token(JsonGrammarState& state, int32_t token_id) const noexcept {
    if (!step_token_internal(state, token_id)) {
        state.phase = kPhaseFailed;
        return false;
    }
    return true;
}

bool JsonSchemaGrammarMask::is_token_allowed(
    const JsonGrammarState& state,
    int32_t                 token_id
) const noexcept {
    JsonGrammarState copy = state;
    return step_token_internal(copy, token_id);
}

size_t JsonSchemaGrammarMask::compute_allowed_bitset(
    const JsonGrammarState& state,
    uint64_t*               out_words,
    size_t                  num_words
) const noexcept {
    if (!ready() || out_words == nullptr || num_words < bitset_words_) return 0u;
    std::memset(out_words, 0, bitset_words_ * sizeof(uint64_t));

    if (state.is_failed()) return 0u;
    if (state.is_complete()) {
        if (eos_id_ >= 0 && static_cast<uint32_t>(eos_id_) < vocab_size_) {
            const uint32_t u = static_cast<uint32_t>(eos_id_);
            out_words[u >> 6] |= (1ull << (u & 63u));
            return 1u;
        }
        return 0u;
    }

    auto set_bit = [&](uint32_t tid) noexcept {
        out_words[tid >> 6] |= (1ull << (tid & 63u));
    };

    auto test_bucket = [&](uint8_t b) noexcept {
        const auto& bucket = tokens_by_first_byte_[b];
        for (uint32_t tid : bucket) {
            JsonGrammarState copy = state;
            if (step_token_internal(copy, static_cast<int32_t>(tid))) {
                set_bit(tid);
            }
        }
    };

    // Fast bulk bitmask path 1: Generic JSON string or generic key with utf8_rem == 0
    if ((state.phase == kPhaseInString) && state.utf8_rem == 0u) {
        for (size_t w = 0u; w < bitset_words_; ++w) {
            out_words[w] = mask_pure_string_safe_[w];
        }
        for (uint32_t tid : string_edge_tokens_) {
            JsonGrammarState copy = state;
            if (step_token_internal(copy, static_cast<int32_t>(tid))) {
                set_bit(tid);
            }
        }
    }
    // Fast bulk bitmask path 2: Continuing integer/fraction/exponent digit runs
    else if (state.phase == kPhaseInNumber &&
             (state.sub_state == kNumIntDigits ||
              state.sub_state == kNumFracDigits ||
              state.sub_state == kNumExpDigits)) {
        for (size_t w = 0u; w < bitset_words_; ++w) {
            out_words[w] = mask_pure_digits_[w];
        }
        for (uint32_t tid : digit_mixed_tokens_) {
            JsonGrammarState copy = state;
            if (step_token_internal(copy, static_cast<int32_t>(tid))) {
                set_bit(tid);
            }
        }
        static constexpr uint8_t kNumFollowBytes[] = {
            '.', 'e', 'E', ',', '}', ']', ' ', '\t', '\n', '\r'
        };
        for (uint8_t fb : kNumFollowBytes) {
            test_bucket(fb);
        }
    }
    // General fast first-byte bucket filter: 256 1-byte dry runs prune >95% of vocabulary
    else {
        for (uint32_t b = 0u; b < 256u; ++b) {
            if (tokens_by_first_byte_[b].empty()) continue;
            JsonGrammarState probe = state;
            if (step_byte_internal(probe, static_cast<uint8_t>(b), false)) {
                test_bucket(static_cast<uint8_t>(b));
            }
        }
    }

    size_t count = 0u;
    for (size_t w = 0u; w < bitset_words_; ++w) {
        count += static_cast<size_t>(std::popcount(out_words[w]));
    }
    return count;
}

size_t JsonSchemaGrammarMask::compute_allowed_bitset(
    const JsonGrammarState& state,
    std::vector<uint64_t>&  out_words
) const {
    if (!ready()) {
        out_words.clear();
        return 0u;
    }
    out_words.assign(bitset_words_, 0ull);
    return compute_allowed_bitset(state, out_words.data(), out_words.size());
}

JsonSchemaGrammarMask::TokenCharClass JsonSchemaGrammarMask::token_char_class(
    int32_t token_id
) const noexcept {
    if (token_id < 0 || static_cast<uint32_t>(token_id) >= vocab_size_) {
        return TokenCharClass::Other;
    }
    return static_cast<TokenCharClass>(token_classes_[static_cast<size_t>(token_id)]);
}

// -----------------------------------------------------------------------------
// `BitplaneGrammarEvaluator` (Stage-1 Grammar Pre-Filtered Bit-Plane Eval)
// -----------------------------------------------------------------------------
GrammarBitplaneEvalStats BitplaneGrammarEvaluator::evaluate_with_bitset(
    const ProgressiveBitplaneLmHead& head,
    const float*                     h,
    const uint64_t*                  allowed_bitset,
    size_t                           bitset_words,
    float*                           out_logits,
    std::vector<uint8_t>&            pass2_mask,
    float                            min_p,
    float                            temperature,
    BitplaneMode                     mode
) {
    GrammarBitplaneEvalStats stats{};
    if (!head.ready() || h == nullptr || allowed_bitset == nullptr || out_logits == nullptr) {
        return stats;
    }

    const double t0         = now_us();
    const size_t V          = head.vocab_size();
    const size_t K          = head.hidden_dim();
    const size_t num_groups = head.num_subgroups();
    const size_t half_k     = K / 2u;
    const size_t quarter_k  = K / 4u;
    const size_t req_words  = (V + 63u) / 64u;
    const size_t use_words  = std::min(bitset_words, req_words);

    const BitplaneMode chosen = (mode == BitplaneMode::Auto)
        ? BitplaneMode::Mode1_4b4b
        : mode;

    stats.mode_used  = chosen;
    stats.vocab_rows = V;

    const float neg_inf = -std::numeric_limits<float>::infinity();
    std::fill_n(out_logits, V, neg_inf);
    pass2_mask.assign(V, 0u);

    std::vector<float> h_sum(num_groups, 0.0f);
    std::vector<float> h_l1(num_groups, 0.0f);
    for (size_t g = 0u; g < num_groups; ++g) {
        const float* hg = h + g * kSubgroupWeights;
        float s  = 0.0f;
        float l1 = 0.0f;
        for (size_t j = 0u; j < kSubgroupWeights; ++j) {
            const float x = hg[j];
            s  += x;
            l1 += std::fabs(x);
        }
        h_sum[g] = s;
        h_l1[g]  = l1;
    }

    const float*   eff_scales = head.eff_scales_data();
    const uint8_t* plane_hi4  = head.plane_hi4_data();
    const uint8_t* plane_mid2 = head.plane_mid2_data();
    const uint8_t* plane_lo2  = head.plane_lo2_data();

    std::vector<float> y_hi(V, neg_inf);
    std::vector<float> ub(V, 0.0f);
    float lb_max = neg_inf;

    // Helper: visit ONLY tokens whose grammar bit is `1`
    auto for_each_legal = [&](auto&& fn) {
        for (size_t w = 0u; w < use_words; ++w) {
            uint64_t word = allowed_bitset[w];
            while (word != 0ull) {
                const uint32_t bit = static_cast<uint32_t>(std::countr_zero(word));
                word &= (word - 1ull);
                const size_t v = (w << 6) | bit;
                if (v >= V) break;
                fn(v);
            }
        }
    };

    // Stage 1: Compute 4b or 6b Cauchy-Schwarz upper bounds ONLY on legal tokens
    for_each_legal([&](size_t v) {
        ++stats.grammar_legal_rows;
        ++stats.stage1_evaluated_rows;

        const float*   eff_v = eff_scales + v * num_groups;
        const uint8_t* hi_v  = plane_hi4  + v * half_k;
        float acc_hi = 0.0f;
        float acc_ub = 0.0f;

        if (chosen == BitplaneMode::Mode2_6b2b) {
            const uint8_t* m2_v = plane_mid2 + v * quarter_k;
            for (size_t g = 0u; g < num_groups; ++g) {
                const float*   hg   = h + g * kSubgroupWeights;
                const uint8_t* hi_g = hi_v + g * 32u;
                const uint8_t* m2_g = m2_v + g * 16u;
                float dot_hi6 = 0.0f;
                for (size_t k = 0u; k < 16u; ++k) {
                    const uint8_t hb0 = hi_g[2u * k + 0u];
                    const uint8_t hb1 = hi_g[2u * k + 1u];
                    const uint8_t mb  = m2_g[k];
                    const int qh6_0 = ((static_cast<int>(hb0 & 0x0Fu) - 8) << 2) | static_cast<int>(mb & 0x03u);
                    const int qh6_1 = ((static_cast<int>((hb0 >> 4) & 0x0Fu) - 8) << 2) | static_cast<int>((mb >> 2) & 0x03u);
                    const int qh6_2 = ((static_cast<int>(hb1 & 0x0Fu) - 8) << 2) | static_cast<int>((mb >> 4) & 0x03u);
                    const int qh6_3 = ((static_cast<int>((hb1 >> 4) & 0x0Fu) - 8) << 2) | static_cast<int>((mb >> 6) & 0x03u);
                    dot_hi6 += static_cast<float>(qh6_0) * hg[4u * k + 0u]
                             + static_cast<float>(qh6_1) * hg[4u * k + 1u]
                             + static_cast<float>(qh6_2) * hg[4u * k + 2u]
                             + static_cast<float>(qh6_3) * hg[4u * k + 3u];
                }
                const float e_g = eff_v[g];
                acc_hi += e_g * (4.0f * dot_hi6 + 1.5f * h_sum[g]);
                acc_ub += e_g * h_l1[g];
            }
            acc_ub *= 1.5f;
        } else {
            for (size_t g = 0u; g < num_groups; ++g) {
                const float*   hg   = h + g * kSubgroupWeights;
                const uint8_t* hi_g = hi_v + g * 32u;
                float dot_hi = 0.0f;
                for (size_t j = 0u; j < 32u; ++j) {
                    const uint8_t b   = hi_g[j];
                    const float   qh0 = static_cast<float>(static_cast<int>(b & 0x0Fu) - 8);
                    const float   qh1 = static_cast<float>(static_cast<int>((b >> 4) & 0x0Fu) - 8);
                    dot_hi += qh0 * hg[2u * j + 0u] + qh1 * hg[2u * j + 1u];
                }
                const float e_g = eff_v[g];
                acc_hi += e_g * (16.0f * dot_hi + 7.5f * h_sum[g]);
                acc_ub += e_g * h_l1[g];
            }
            acc_ub *= 7.5f;
        }

        y_hi[v] = acc_hi;
        ub[v]   = acc_ub;
        lb_max  = std::max(lb_max, acc_hi - acc_ub);
    });

    stats.stage1_skipped_illegal_rows = V - stats.stage1_evaluated_rows;
    if (stats.grammar_legal_rows == 0u) {
        stats.eval_us = now_us() - t0;
        return stats;
    }

    const float log_minp_shift = (min_p <= 0.0f)
        ? neg_inf
        : ((temperature <= 1e-7f || min_p >= 1.0f) ? 0.0f : (temperature * std::log(min_p)));
    const float thresh = std::isinf(log_minp_shift) ? neg_inf : (lb_max + log_minp_shift - 1e-5f);

    // Stage 2: Exact S8_K residual ONLY on grammar-legal min_p survivors (`stage2_evaluated_illegal == 0`)
    for_each_legal([&](size_t v) {
        if (y_hi[v] + ub[v] >= thresh) {
            pass2_mask[v] = 1u;
            ++stats.stage2_evaluated_rows;

            const float*   eff_v = eff_scales + v * num_groups;
            const uint8_t* l2_v  = plane_lo2  + v * quarter_k;
            float acc_lo = 0.0f;

            if (chosen == BitplaneMode::Mode2_6b2b) {
                for (size_t g = 0u; g < num_groups; ++g) {
                    const float*   hg   = h + g * kSubgroupWeights;
                    const uint8_t* l2_g = l2_v + g * 16u;
                    float dot_lo2 = 0.0f;
                    for (size_t k = 0u; k < 16u; ++k) {
                        const uint8_t lb = l2_g[k];
                        dot_lo2 += (static_cast<float>(lb & 0x03u) - 1.5f) * hg[4u * k + 0u]
                                 + (static_cast<float>((lb >> 2) & 0x03u) - 1.5f) * hg[4u * k + 1u]
                                 + (static_cast<float>((lb >> 4) & 0x03u) - 1.5f) * hg[4u * k + 2u]
                                 + (static_cast<float>((lb >> 6) & 0x03u) - 1.5f) * hg[4u * k + 3u];
                    }
                    acc_lo += eff_v[g] * dot_lo2;
                }
            } else {
                const uint8_t* m2_v = plane_mid2 + v * quarter_k;
                for (size_t g = 0u; g < num_groups; ++g) {
                    const float*   hg   = h + g * kSubgroupWeights;
                    const uint8_t* m2_g = m2_v + g * 16u;
                    const uint8_t* l2_g = l2_v + g * 16u;
                    float dot_lo = 0.0f;
                    for (size_t k = 0u; k < 16u; ++k) {
                        const uint8_t mb = m2_g[k];
                        const uint8_t lb = l2_g[k];
                        for (size_t c = 0u; c < 4u; ++c) {
                            const uint32_t q_lo4 = (((mb >> (2u * c)) & 0x03u) << 2) |
                                                    ((lb >> (2u * c)) & 0x03u);
                            dot_lo += (static_cast<float>(q_lo4) - 7.5f) * hg[4u * k + c];
                        }
                    }
                    acc_lo += eff_v[g] * dot_lo;
                }
            }

            const float full_y = y_hi[v] + acc_lo;
            out_logits[v] = full_y;
            if (stats.legal_argmax_token < 0 || full_y > stats.legal_argmax_logit) {
                stats.legal_argmax_logit = full_y;
                stats.legal_argmax_token = static_cast<int32_t>(v);
            }
        } else {
            out_logits[v] = y_hi[v];
        }
    });

    stats.stage2_evaluated_illegal = 0u;
    stats.eval_us                  = now_us() - t0;
    stats.pass2_fraction_of_vocab  = static_cast<double>(stats.stage2_evaluated_rows) /
                                     static_cast<double>(V);
    stats.pass2_fraction_of_legal  = static_cast<double>(stats.stage2_evaluated_rows) /
                                     static_cast<double>(stats.grammar_legal_rows);
    return stats;
}

GrammarBitplaneEvalStats BitplaneGrammarEvaluator::evaluate_with_state(
    const ProgressiveBitplaneLmHead& head,
    const float*                     h,
    const JsonSchemaGrammarMask&     grammar,
    const JsonGrammarState&          state,
    float*                           out_logits,
    std::vector<uint8_t>&            pass2_mask,
    std::vector<uint64_t>&           scratch_bitset,
    float                            min_p,
    float                            temperature,
    BitplaneMode                     mode
) {
    const double t0 = now_us();
    (void)grammar.compute_allowed_bitset(state, scratch_bitset);
    const double t1 = now_us();

    GrammarBitplaneEvalStats stats = evaluate_with_bitset(
        head, h, scratch_bitset.data(), scratch_bitset.size(),
        out_logits, pass2_mask, min_p, temperature, mode
    );
    stats.bitmask_build_us = t1 - t0;
    return stats;
}

bool BitplaneGrammarEvaluator::verify_legal_argmax_parity(
    const ProgressiveBitplaneLmHead& head,
    const uint8_t*                   s8k_raw,
    const float*                     h,
    const uint64_t*                  allowed_bitset,
    size_t                           bitset_words,
    float                            min_p,
    float                            temperature,
    BitplaneMode                     mode,
    GrammarBitplaneEvalStats*        out_stats
) {
    if (!head.ready() || s8k_raw == nullptr || h == nullptr || allowed_bitset == nullptr) {
        return false;
    }

    const size_t V         = head.vocab_size();
    const size_t K         = head.hidden_dim();
    const size_t row_bytes = (K / kSuperblockWeights) * 262u;

    std::vector<float>   logits_bp(V);
    std::vector<uint8_t> pass2_mask(V);
    const GrammarBitplaneEvalStats stats = evaluate_with_bitset(
        head, h, allowed_bitset, bitset_words, logits_bp.data(), pass2_mask,
        min_p, temperature, mode
    );
    if (out_stats != nullptr) *out_stats = stats;
    if (stats.stage2_evaluated_illegal != 0u || stats.grammar_legal_rows == 0u) {
        return false;
    }

    // Exact S8_K oracle across legal tokens
    int32_t exact_argmax = -1;
    float   exact_max    = -std::numeric_limits<float>::infinity();
    std::vector<float> exact_logits(V, -std::numeric_limits<float>::infinity());
    for (size_t v = 0u; v < V; ++v) {
        const bool legal = ((v >> 6) < bitset_words) &&
                           (((allowed_bitset[v >> 6] >> (v & 63u)) & 1ull) != 0ull);
        if (!legal) {
            if (pass2_mask[v] != 0u || std::isfinite(logits_bp[v])) return false;
            continue;
        }
        const float y = s8k_row_exact_dot_fp32(s8k_raw + v * row_bytes, h, K);
        exact_logits[v] = y;
        if (exact_argmax < 0 || y > exact_max) {
            exact_max    = y;
            exact_argmax = static_cast<int32_t>(v);
        }
    }

    if (exact_argmax < 0 || exact_argmax != stats.legal_argmax_token) {
        return false;
    }

    const float log_shift = (min_p <= 0.0f)
        ? -std::numeric_limits<float>::infinity()
        : ((temperature <= 1e-7f || min_p >= 1.0f) ? 0.0f : (temperature * std::log(min_p)));
    const float cut = std::isinf(log_shift)
        ? -std::numeric_limits<float>::infinity()
        : (exact_max + log_shift);

    for (size_t v = 0u; v < V; ++v) {
        const bool legal = ((v >> 6) < bitset_words) &&
                           (((allowed_bitset[v >> 6] >> (v & 63u)) & 1ull) != 0ull);
        if (!legal) continue;
        if (exact_logits[v] >= cut) {
            if (pass2_mask[v] == 0u) return false;
            if (std::fabs(exact_logits[v] - logits_bp[v]) > 1e-3f) return false;
        }
    }
    return true;
}

} // namespace strata::nemochonk
