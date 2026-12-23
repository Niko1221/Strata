// include/strata/spec/draft_copy.hpp - opt-in causal JSON-schema & source-offset copy proposer (STRATA_DRAFT_COPY=1).
//
// Strictly default-off (0 bytes VRAM, 0 kernel edits, 0 decode/encode calls on prose and non-JSON code).
// When STRATA_DRAFT_COPY=1 and a ShadowCodec is attached to SuffixDrafter:
//   1. Lazily arms ONLY after the committed reply emits a JSON structural cue (`{"`, `":`, or `{\n[ \t]*"`).
//   2. Extracts prompt JSON Schema `"properties"` blocks, CSV tables, and comma-separated reference lists once,
//      and causally learns ordered keys, value types, indentation/colon style, and array record separators from
//      the first closed JSON object(s) in the committed reply.
//   3. Chains alternating (schema key transition -> monotonic source-offset value span -> next key / array roll)
//      and re-tokenizes against the committed tail via ShadowCodec with exact tail-prefix verification so BPE
//      merges stay 100% faithful.
//   4. Tracks online yield in an isolated SilenceTracker so non-matching JSON throttles cleanly without hurting
//      other lookup sources.
#pragma once

#include "strata/spec/suffix_drafter.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include "strata/execution/runtime_policy.hpp"
namespace strata::spec {

inline constexpr int kSourceDraftCopySchema = 6;
inline constexpr int kSourceDraftCopySource = 7;
inline constexpr int kSourceSeriesCounter = 8;

/// Parse an explicit STRATA_DRAFT_COPY value ("1" enables; nullptr, "", "0", or any other value disables).
inline bool parse_draft_copy_flag(const char* e) {
    return e && e[0] == '1' && e[1] == '\0';
}

/// Parse an explicit STRATA_DRAFT_COPY override value ("1" enables; any other non-empty value disables;
/// nullptr or "" falls back to `fallback`).
inline bool parse_draft_copy_override(const char* e, bool fallback) {
    if (e && e[0] == '1' && e[1] == '\0') return true;
    if (e && e[0] != '\0') return false;
    return fallback;
}

/// Process opt-in flag: STRATA_DRAFT_COPY=1 (default off). Explicit non-"1" (e.g. "0") overrides `fallback`.
inline bool draft_copy_env(bool fallback = false) {
    return execution::PolicyBinding::get().spec.copy.value_or(fallback);
}

/// Opt-in JSON-v2 schema/nested-object/constant-value DraftCopy upgrades (STRATA_DRAFT_COPY_JSON_V2=1, default off).
inline bool draft_copy_json_v2_env(bool fallback = false) {
    return parse_draft_copy_override(std::getenv("STRATA_DRAFT_COPY_JSON_V2"), fallback);
}

/// Parse an explicit STRATA_SPEC_SERIES_COUNTER value ("1" enables; nullptr, "", "0", or any other value disables).
inline bool parse_series_counter_flag(const char* e) {
    return e && e[0] == '1' && e[1] == '\0';
}

/// Parse an explicit STRATA_SPEC_SERIES_COUNTER override value ("1" enables; any other non-empty value disables;
/// nullptr or "" falls back to `fallback`).
inline bool parse_series_counter_override(const char* e, bool fallback) {
    if (e && e[0] == '1' && e[1] == '\0') return true;
    if (e && e[0] != '\0') return false;
    return fallback;
}

/// Process opt-in flag: STRATA_SPEC_SERIES_COUNTER=1 (default off).
inline bool spec_series_counter_env(bool fallback = false) {
    return parse_series_counter_override(std::getenv("STRATA_SPEC_SERIES_COUNTER"), fallback);
}

/// Whether a SuffixDrafter proposal may bypass the greedy first-token agreement veto (`sbuf[0] == drafts[0]`)
/// and be evaluated directly by DraftPolicy::choose(). Always false when both DraftCopy and SeriesCounter are off.
inline bool draft_copy_veto_bypass(bool dc_enabled, int source, int k) {
    if (!dc_enabled || k < 2) return false;
    return source == kSourceDraftCopySchema || source == kSourceDraftCopySource ||
           source == kSourceSeriesCounter || source == 2;
}

/// Pure causal host proposer owned lazily by SuffixDrafter when STRATA_DRAFT_COPY=1.
class DraftCopyEngine {
public:
    static constexpr size_t kMaxPromptTokens = 32768;
    static constexpr size_t kHeadPromptTokens = 4096;
    static constexpr size_t kMaxHeadBytes = 32768;
    static constexpr size_t kMaxPromptBytes = 262144;
    static constexpr size_t kMaxReplyBytes = 65536;
    static constexpr size_t kKeepReplyBytes = 32768;
    static constexpr int kMaxChainSteps = 18;
    static constexpr size_t kMaxAccumBytes = 260;

    void reset_session() {
        cue_.reset();
        silence_.reset();
        prompt_init_ = false;
        prompt_raw_.clear();
        reply_decoded_to_ = 0;
        reply_utf8_.clear();
        kv_scanned_ = 0;
        objects_.clear();
        learn_.reset();
        lex_.reset();
        csv_headers_.clear();
        csv_rows_.clear();
        key_to_csv_col_.clear();
        csv_row_cursor_ = 0;
        csv_locked_ = false;
        csv_row_done_ = false;
        csv_id_pos_ = 0;
        ref_lists_.clear();
        key_to_ref_list_.clear();
        key_prompt_anchor_.clear();
        record_start_key_.clear();
        prompt_byte_cursor_ = 0;
        last_record_anchor_pos_ = 0;
        const_field_vals_.clear();
        lex_.json_v2 = json_v2_;
    }

    void set_json_v2(bool on) {
        json_v2_ = on;
        lex_.json_v2 = on;
    }
    bool json_v2_enabled() const { return json_v2_; }

    /// Zero-alloc reply token cue scan (JSON structural cue + ASCII digit cue).
    /// Returns true once at least 4 ASCII digit tokens have been observed in the reply.
    bool scan_reply_tokens(const std::vector<int32_t>& hist, size_t prompt_len, size_t committed_len,
                           const ShadowCodec& codec) {
        if (cue_.scanned < prompt_len) cue_.scanned = prompt_len;
        const size_t lim = committed_len < hist.size() ? committed_len : hist.size();
        while (cue_.scanned < lim) {
            const int32_t tok = hist[cue_.scanned++];
            const char* data = nullptr;
            size_t len = 0;
            if (codec.piece != nullptr && codec.piece(codec.ctx, tok, &data, &len)) {
                cue_.feed_piece(data, len);
            } else if (codec.decode != nullptr) {
                std::string tmp;
                if (codec.decode(codec.ctx, &tok, 1, tmp)) cue_.feed_raw(tmp.data(), tmp.size());
            }
        }
        return cue_.digit_tokens >= 4;
    }

    bool json_armed() const { return cue_.json_armed; }
    bool is_silenced() const { return silence_.silent_for > 0; }

    void observe(int proposed, int accepted) {
        if (proposed <= 0) return;
        const bool at_boundary = !lex_.in_str &&
                                 (lex_.last_delim == '}' || lex_.last_delim == ']' ||
                                  lex_.last_delim == '{' || lex_.last_delim == ',');
        const bool nested_json = json_v2_ && lex_.stack.size() >= 2;
        silence_.observe(proposed, accepted, at_boundary, json_v2_, nested_json);
    }

    /// Auto-detect contiguous single-digit token IDs ('0'..'9') via ShadowCodec::encode("0123456789").
    /// Returns digit0 >= 0 if exact 10 contiguous tokens are produced, else -1.
    static int detect_digit0(const ShadowCodec& codec) {
        if (codec.encode == nullptr) return -1;
        std::vector<int32_t> toks;
        if (!codec.encode(codec.ctx, "0123456789", 10, toks) || toks.size() != 10 || toks[0] < 0) return -1;
        for (int i = 1; i < 10; ++i) {
            if (toks[(size_t) i] != toks[0] + i) return -1;
        }
        return (int) toks[0];
    }

    /// Propose up to `max_k` next tokens purely from committed `hist[0..committed_len)`.
    /// Writes `src_out` (`kSourceDraftCopySchema` or `kSourceDraftCopySource`) and `match_out`.
    int propose(const std::vector<int32_t>& hist, size_t prompt_len, size_t committed_len,
                const ShadowCodec& codec, int max_k, int32_t* out, int& src_out, int& match_out) {
        src_out = 0;
        match_out = 0;
        if (max_k <= 0 || out == nullptr || codec.encode == nullptr || codec.decode == nullptr) return 0;
        if (prompt_len == 0 || committed_len <= prompt_len || hist.size() < committed_len) return 0;

        (void) scan_reply_tokens(hist, prompt_len, committed_len, codec);
        if (!cue_.json_armed) return 0;
        if (silence_.is_silenced()) {
            if (reply_decoded_to_ < committed_len) {
                ensure_prompt_init(hist, prompt_len, codec);
                sync_reply(hist, prompt_len, committed_len, codec);
            }
            if (silence_.check_and_tick()) return 0;
        } else {
            ensure_prompt_init(hist, prompt_len, codec);
            sync_reply(hist, prompt_len, committed_len, codec);
        }
        if (objects_.empty() || reply_utf8_.size() < 4) return 0;

        // Clone tiny incremental JSON cursor and chain schema keys + source-offset value spans.
        JsonLexState sim_lex = lex_;
        std::string tail_view = reply_utf8_.size() > 160
            ? reply_utf8_.substr(reply_utf8_.size() - 160)
            : reply_utf8_;
        return propose_from_sim(hist, prompt_len, committed_len, codec, max_k, out, src_out, match_out,
                                sim_lex, tail_view, 0);
    }

    /// Stateless/read-only tail proposal over speculative `hist[committed_len..hist.size())`:
    /// refreshes committed state up to `committed_len` if needed, clones `lex_` over the tail,
    /// and never mutates committed `cue_`, `silence_`, `lex_`, `learn_`, or KV cursors.
    int propose_on_tail(const std::vector<int32_t>& hist, size_t prompt_len, size_t committed_len,
                        const ShadowCodec& codec, int max_k, int32_t* out, int& src_out, int& match_out) {
        src_out = 0;
        match_out = 0;
        if (max_k <= 0 || out == nullptr || codec.encode == nullptr || codec.decode == nullptr) return 0;
        if (prompt_len == 0 || committed_len <= prompt_len || hist.size() <= committed_len) return 0;

        (void) scan_reply_tokens(hist, prompt_len, committed_len, codec);
        if (!cue_.json_armed) return 0;

        ensure_prompt_init(hist, prompt_len, codec);
        sync_reply(hist, prompt_len, committed_len, codec);
        if (silence_.is_silenced()) return 0;
        if (objects_.empty() || reply_utf8_.size() < 4) return 0;

        std::string tail_delta;
        if (!codec.decode(codec.ctx, hist.data() + committed_len, hist.size() - committed_len, tail_delta)) {
            return 0;
        }

        JsonLexState sim_lex = lex_;
        size_t init_csv_delta = 0;
        for (char c : tail_delta) {
            const bool closing_row_obj = csv_locked_ && !sim_lex.in_str && c == '}' &&
                                         !sim_lex.stack.empty() &&
                                         (sim_lex.stack.back().in_array || sim_lex.stack.size() == 1);
            sim_lex.feed(c, objects_);
            if (closing_row_obj) ++init_csv_delta;
        }

        std::string tail_view = reply_utf8_.size() > 160
            ? reply_utf8_.substr(reply_utf8_.size() - 160)
            : reply_utf8_;
        tail_view.append(tail_delta);
        if (tail_view.size() > 384) tail_view.erase(0, tail_view.size() - 192);

        return propose_from_sim(hist, prompt_len, hist.size(), codec, max_k, out, src_out, match_out,
                                sim_lex, tail_view, init_csv_delta);
    }

private:
    struct CueState {
        size_t scanned = 0;
        bool json_armed = false;
        int digit_tokens = 0;
        char prev = 0;
        uint8_t brace_nl = 0;  // 0=idle, 1=saw '{', 2=saw "{\n" + optional [ \t]

        void reset() {
            scanned = 0;
            json_armed = false;
            digit_tokens = 0;
            prev = 0;
            brace_nl = 0;
        }

        void push_byte(char c) {
            if (json_armed) return;
            if ((prev == '{' && c == '"') || (prev == '"' && c == ':')) {
                json_armed = true;
                return;
            }
            if (brace_nl == 1) {
                if (c == '\n' || c == '\r') brace_nl = 2;
                else if (c == ' ' || c == '\t') brace_nl = 1;
                else if (c == '"') { json_armed = true; return; }
                else brace_nl = 0;
            } else if (brace_nl == 2) {
                if (c == '"' ) { json_armed = true; return; }
                if (c != ' ' && c != '\t' && c != '\r' && c != '\n') brace_nl = 0;
            }
            if (c == '{') brace_nl = 1;
            prev = c;
        }

        void feed_raw(const char* data, size_t len) {
            if (data == nullptr || len == 0) return;
            bool all_digits = true;
            for (size_t i = 0; i < len; ++i) {
                const char c = data[i];
                if (c < '0' || c > '9') all_digits = false;
                if (!json_armed) push_byte(c);
            }
            if (all_digits && digit_tokens < 8) ++digit_tokens;
        }

        void feed_piece(const char* data, size_t len) {
            if (data == nullptr || len == 0) return;
            bool all_digits = true;
            for (size_t i = 0; i < len; ++i) {
                const uint8_t b0 = (uint8_t) data[i];
                char decoded = (char) b0;
                if (b0 == 0xC4u && i + 1 < len) {
                    const uint8_t b1 = (uint8_t) data[i + 1];
                    if (b1 == 0xA0u) { decoded = ' '; ++i; }
                    else if (b1 == 0x8Au) { decoded = '\n'; ++i; }
                    else if (b1 == 0x89u) { decoded = '\t'; ++i; }
                    else if (b1 == 0x8Du) { decoded = '\r'; ++i; }
                }
                if (decoded < '0' || decoded > '9') all_digits = false;
                if (!json_armed) push_byte(decoded);
            }
            if (all_digits && digit_tokens < 8) ++digit_tokens;
        }
    };

    struct SilenceState {
        int win_prop = 0;
        int win_acc = 0;
        int win_n = 0;
        int consec_zero = 0;
        int silent_for = 0;
        int cooldown_len = 32;

        void reset() {
            win_prop = 0;
            win_acc = 0;
            win_n = 0;
            consec_zero = 0;
            silent_for = 0;
            cooldown_len = 32;
        }

        bool is_silenced() const { return silent_for > 0; }

        bool check_and_tick() {
            if (silent_for > 0) {
                --silent_for;
                return true;
            }
            return false;
        }

        void on_json_cue() {
            if (silent_for > 0) {
                silent_for = 0;
                consec_zero = 0;
                win_prop = win_acc = win_n = 0;
                cooldown_len = 32;
            }
        }

        void observe(int proposed, int accepted, bool boundary_transition = false,
                     bool json_v2 = false, bool nested_json = false) {
            if (accepted <= 0) {
                const int boundary_max = json_v2 ? 3 : 2;
                if (!(boundary_transition && proposed <= boundary_max)) ++consec_zero;
            } else {
                consec_zero = 0;
            }
            win_prop += proposed;
            win_acc += accepted;
            ++win_n;
            const int zero_lim = (json_v2 && nested_json) ? 4 : 3;
            if (consec_zero >= zero_lim) {
                silent_for = cooldown_len;
                cooldown_len = cooldown_len < 128 ? cooldown_len * 2 : 128;
                win_prop = win_acc = win_n = consec_zero = 0;
                return;
            }
            if (win_n >= 8) {
                if (win_prop > 0 && win_acc * 3 < win_prop && win_acc < 16) {
                    silent_for = cooldown_len;
                    cooldown_len = cooldown_len < 128 ? cooldown_len * 2 : 128;
                } else if (win_prop > 0 && win_acc * 2 >= win_prop) {
                    cooldown_len = 32;
                }
                win_prop = win_acc = win_n = 0;
            }
        }
    };

    struct SchemaField {
        std::string key;
        std::string type;
    };

    struct SchemaObject {
        std::vector<SchemaField> fields;
        std::string parent_key;
        std::string open_first_ws;     // whitespace between '{' and first '"'
        std::string close_ws;          // whitespace between last value and '}'
        std::string obj_close_reopen;  // exact substring from '}' to next '{' in an array
        bool in_array = false;
        bool from_csv = false;
        bool from_schema = false;
    };

    struct ConstFieldStat {
        std::string val;
        std::string type;
        int streak = 0;
        bool invalidated = false;
    };

    struct RefList {
        std::vector<std::string> items;
        size_t cursor = 0;
        bool locked = false;
    };

    struct LearnState {
        struct BuildObj {
            SchemaObject obj;
            std::string cur_key;
            std::string ws_after_open;
            std::string ws_before_close;
            bool saw_first_key = false;
            bool expecting_val = false;
        };
        struct Cont {
            char ch = 0;
            std::string parent_key;
        };
        std::vector<BuildObj> stk;
        std::vector<Cont> containers;
        bool in_str = false;
        bool esc = false;
        bool str_is_key = false;
        std::string str_buf;
        bool after_close = false;
        std::string sep_buf;
        SchemaObject last_closed;

        void reset() {
            stk.clear();
            containers.clear();
            in_str = false;
            esc = false;
            str_is_key = false;
            str_buf.clear();
            after_close = false;
            sep_buf.clear();
            last_closed = SchemaObject{};
        }

        void feed(char c, std::vector<SchemaObject>& objects) {
            if (in_str) {
                if (esc) { esc = false; if (str_buf.size() < 64) str_buf.push_back(c); }
                else if (c == '\\') { esc = true; if (str_buf.size() < 64) str_buf.push_back(c); }
                else if (c == '"') {
                    in_str = false;
                    if (!stk.empty() && str_is_key) stk.back().cur_key = str_buf;
                } else {
                    if (str_buf.size() < 64) str_buf.push_back(c);
                }
                return;
            }
            if (after_close) {
                if (c == '{') {
                    const bool in_arr = (!containers.empty() && containers.back().ch == '[');
                    if (in_arr && last_closed.fields.size() >= 2 && sep_buf.size() <= 20 &&
                        sep_buf.find(',') != std::string::npos) {
                        const std::string sep = sep_buf + "{";
                        for (auto& ex : objects) {
                            if (ex.fields.size() == last_closed.fields.size() &&
                                ex.fields[0].key == last_closed.fields[0].key &&
                                ex.parent_key == last_closed.parent_key) {
                                ex.in_array = true;
                                ex.obj_close_reopen = sep;
                                if (ex.open_first_ws.empty()) ex.open_first_ws = last_closed.open_first_ws;
                                if (ex.close_ws.empty()) ex.close_ws = last_closed.close_ws;
                            }
                        }
                    }
                    after_close = false;
                    sep_buf.clear();
                } else if (c == ' ' || c == '\t' || c == '\r' || c == '\n' || c == ',') {
                    if (sep_buf.size() < 24) sep_buf.push_back(c);
                } else {
                    after_close = false;
                    sep_buf.clear();
                }
            }

            if (c == ' ' || c == '\t' || c == '\r' || c == '\n') {
                if (!stk.empty()) {
                    BuildObj& bo = stk.back();
                    if (!bo.saw_first_key && bo.ws_after_open.size() < 16) bo.ws_after_open.push_back(c);
                    if (bo.ws_before_close.size() < 16) bo.ws_before_close.push_back(c);
                }
                return;
            }

            if (c == '"') {
                in_str = true;
                str_buf.clear();
                if (!stk.empty()) {
                    BuildObj& bo = stk.back();
                    bo.ws_before_close.clear();
                    if (bo.expecting_val) {
                        str_is_key = false;
                        if (!bo.cur_key.empty() && bo.obj.fields.size() < 32) {
                            bo.obj.fields.push_back({bo.cur_key, "string"});
                            bo.cur_key.clear();
                        }
                        bo.expecting_val = false;
                    } else {
                        if (!bo.saw_first_key) {
                            bo.saw_first_key = true;
                            bo.obj.open_first_ws = bo.ws_after_open;
                        }
                        str_is_key = true;
                    }
                } else {
                    str_is_key = false;
                }
                return;
            }

            if (c == '{') {
                const bool in_arr = (!containers.empty() && containers.back().ch == '[');
                std::string pkey = in_arr ? containers.back().parent_key : std::string();
                if (!stk.empty()) {
                    BuildObj& par = stk.back();
                    par.ws_before_close.clear();
                    if (par.expecting_val && !par.cur_key.empty()) {
                        if (pkey.empty()) pkey = par.cur_key;
                        if (par.obj.fields.size() < 32) par.obj.fields.push_back({par.cur_key, "object"});
                        par.cur_key.clear();
                        par.expecting_val = false;
                    }
                }
                if (stk.size() < 16) {
                    BuildObj bo;
                    bo.obj.in_array = in_arr;
                    bo.obj.parent_key = pkey;
                    stk.push_back(std::move(bo));
                }
                if (containers.size() < 32) containers.push_back({'{' , std::move(pkey)});
                return;
            }

            if (c == '}') {
                if (!containers.empty() && containers.back().ch == '{') containers.pop_back();
                if (!stk.empty()) {
                    BuildObj fin = std::move(stk.back());
                    stk.pop_back();
                    if (!stk.empty()) stk.back().ws_before_close.clear();
                    fin.obj.close_ws = fin.ws_before_close;
                    if (fin.obj.fields.size() >= 2) {
                        bool found = false;
                        for (auto& ex : objects) {
                            if (ex.fields.size() == fin.obj.fields.size() &&
                                ex.fields[0].key == fin.obj.fields[0].key &&
                                (ex.parent_key == fin.obj.parent_key || ex.parent_key.empty())) {
                                ex.in_array = ex.in_array || fin.obj.in_array;
                                if (ex.parent_key.empty()) ex.parent_key = fin.obj.parent_key;
                                if (ex.open_first_ws.empty()) ex.open_first_ws = fin.obj.open_first_ws;
                                if (ex.close_ws.empty()) ex.close_ws = fin.obj.close_ws;
                                for (size_t fi = 0; fi < fin.obj.fields.size(); ++fi) {
                                    ex.fields[fi].type = fin.obj.fields[fi].type;
                                }
                                found = true;
                                break;
                            }
                        }
                        if (!found && objects.size() < 16) objects.push_back(fin.obj);
                        last_closed = std::move(fin.obj);
                        after_close = true;
                        sep_buf = "}";
                    }
                }
                return;
            }

            if (c == '[') {
                std::string pkey;
                if (!stk.empty()) {
                    BuildObj& par = stk.back();
                    par.ws_before_close.clear();
                    if (par.expecting_val && !par.cur_key.empty()) {
                        pkey = par.cur_key;
                        if (par.obj.fields.size() < 32) par.obj.fields.push_back({par.cur_key, "array"});
                        par.cur_key.clear();
                        par.expecting_val = false;
                    }
                }
                if (containers.size() < 32) containers.push_back({'[', std::move(pkey)});
                return;
            }

            if (c == ']') {
                if (!containers.empty() && containers.back().ch == '[') containers.pop_back();
                if (!stk.empty()) stk.back().ws_before_close.clear();
                return;
            }

            if (c == ':') {
                if (!stk.empty()) {
                    stk.back().expecting_val = true;
                    stk.back().ws_before_close.clear();
                }
                return;
            }

            if (c == ',') {
                if (!stk.empty()) {
                    stk.back().expecting_val = false;
                    stk.back().ws_before_close.clear();
                }
                return;
            }

            if (!stk.empty()) {
                BuildObj& bo = stk.back();
                bo.ws_before_close.clear();
                if (bo.expecting_val && !bo.cur_key.empty()) {
                    if (bo.obj.fields.size() < 32) {
                        bo.obj.fields.push_back({bo.cur_key, (c == 't' || c == 'f') ? "boolean" : "number"});
                    }
                    bo.cur_key.clear();
                    bo.expecting_val = false;
                }
            }
        }
    };

    struct JsonLexState {
        struct Frame {
            std::string last_key;
            std::string parent_key;
            std::string field_indent;
            bool field_on_newline = false;
            bool expecting_val = false;
            bool val_started = false;
            bool val_closed = false;
            int obj_idx = -1;
            int field_idx = -1;
            bool in_array = false;
        };
        struct Cont {
            char ch = 0;
            std::string parent_key;
        };
        std::vector<Frame> stack;
        std::vector<Cont> containers;
        bool json_v2 = false;
        bool in_str = false;
        bool esc = false;
        bool str_is_key_cand = false;
        std::string cur_str;
        std::string line_ws;
        bool line_has_non_ws = false;
        char last_delim = 0;
        std::string ws_since_delim;
        bool saw_colon_space = false;
        bool saw_colon_tight = false;
        bool after_key_colon = false;
        bool saw_comma_space = false;
        bool saw_comma_tight = false;
        bool after_field_comma = false;
        char tail8[8]{};
        uint8_t tail_len = 0;

        void reset() {
            stack.clear();
            containers.clear();
            in_str = false;
            esc = false;
            str_is_key_cand = false;
            cur_str.clear();
            line_ws.clear();
            line_has_non_ws = false;
            last_delim = 0;
            ws_since_delim.clear();
            saw_colon_space = false;
            saw_colon_tight = false;
            after_key_colon = false;
            saw_comma_space = false;
            saw_comma_tight = false;
            after_field_comma = false;
            tail_len = 0;
        }

        void mark_value_closed() {
            if (!stack.empty() && stack.back().expecting_val) {
                stack.back().val_started = true;
                stack.back().val_closed = true;
            }
        }

        bool ends_with(const char* lit, size_t n) const {
            if (tail_len < n) return false;
            for (size_t i = 0; i < n; ++i) {
                if (tail8[(size_t) tail_len - n + i] != lit[i]) return false;
            }
            return true;
        }

        void feed_str(const std::string& s, const std::vector<SchemaObject>& objects) {
            for (char c : s) feed(c, objects);
        }

        void feed(char c, const std::vector<SchemaObject>& objects) {
            if (tail_len == 8) {
                for (int i = 0; i < 7; ++i) tail8[i] = tail8[i + 1];
                tail8[7] = c;
            } else {
                tail8[tail_len++] = c;
            }
            if (in_str) {
                if (esc) { esc = false; if (cur_str.size() < 64) cur_str.push_back(c); }
                else if (c == '\\') { esc = true; if (cur_str.size() < 64) cur_str.push_back(c); }
                else if (c == '"') {
                    in_str = false;
                    if (!stack.empty()) {
                        Frame& fr = stack.back();
                        if (fr.expecting_val && !fr.val_closed) fr.val_closed = true;
                        else if (str_is_key_cand) {
                            fr.last_key = cur_str;
                        }
                    }
                } else {
                    if (cur_str.size() < 64) cur_str.push_back(c);
                }
                if (c == '\n') { line_ws.clear(); line_has_non_ws = false; }
                return;
            }

            if (after_key_colon) {
                if (c == ' ') saw_colon_space = true;
                else if (c != '\t') saw_colon_tight = true;
                after_key_colon = false;
            }
            if (after_field_comma) {
                if (c == ' ') saw_comma_space = true;
                else if (c != '\n' && c != '\r' && c != '\t') saw_comma_tight = true;
                after_field_comma = false;
            }

            if (c == '\n') {
                line_ws.clear();
                line_has_non_ws = false;
                if (last_delim != 0 && ws_since_delim.size() < 24) ws_since_delim.push_back(c);
                return;
            }
            if (c == ' ' || c == '\t' || c == '\r') {
                if (!line_has_non_ws && c != '\r' && line_ws.size() < 24) line_ws.push_back(c);
                if (last_delim != 0 && ws_since_delim.size() < 24) ws_since_delim.push_back(c);
                return;
            }

            const bool at_line_start = !line_has_non_ws;
            line_has_non_ws = true;
            if (c != '{' && c != ',' && (!json_v2 || (c != '}' && c != ']'))) { last_delim = 0; ws_since_delim.clear(); }

            if (c == '"') {
                in_str = true;
                cur_str.clear();
                str_is_key_cand = (!stack.empty() && !stack.back().expecting_val);
                if (!stack.empty()) {
                    Frame& fr = stack.back();
                    if (fr.expecting_val) fr.val_started = true;
                    else if (str_is_key_cand) {
                        fr.field_on_newline = at_line_start && !line_ws.empty();
                        fr.field_indent = fr.field_on_newline ? line_ws : std::string();
                    }
                }
            } else if (c == '{') {
                const bool in_arr = (!containers.empty() && containers.back().ch == '[');
                std::string pkey = in_arr ? containers.back().parent_key : std::string();
                if (!stack.empty() && stack.back().expecting_val) {
                    stack.back().val_started = true;
                    if (pkey.empty()) pkey = stack.back().last_key;
                }
                if (stack.size() < 16) {
                    Frame nf;
                    nf.in_array = in_arr;
                    nf.parent_key = pkey;
                    stack.push_back(std::move(nf));
                }
                if (containers.size() < 32) containers.push_back({'{' , std::move(pkey)});
                last_delim = '{';
                ws_since_delim.clear();
            } else if (c == '}') {
                if (!containers.empty() && containers.back().ch == '{') containers.pop_back();
                if (!stack.empty()) stack.pop_back();
                if (!stack.empty() && stack.back().expecting_val &&
                    (!containers.empty() && containers.back().ch == '{')) {
                    stack.back().val_closed = true;
                }
                if (json_v2) { last_delim = '}'; ws_since_delim.clear(); }
            } else if (c == '[') {
                std::string pkey;
                if (!stack.empty() && stack.back().expecting_val) {
                    stack.back().val_started = true;
                    pkey = stack.back().last_key;
                }
                if (containers.size() < 32) containers.push_back({'[', std::move(pkey)});
            } else if (c == ']') {
                if (!containers.empty() && containers.back().ch == '[') containers.pop_back();
                if (!stack.empty() && stack.back().expecting_val &&
                    (!containers.empty() && containers.back().ch == '{')) {
                    stack.back().val_closed = true;
                }
                if (json_v2) { last_delim = ']'; ws_since_delim.clear(); }
            } else if (c == ':') {
                after_key_colon = true;
                if (!stack.empty()) {
                    Frame& fr = stack.back();
                    fr.expecting_val = true;
                    fr.val_started = false;
                    fr.val_closed = false;
                    fr.obj_idx = -1;
                    fr.field_idx = -1;
                    int best_oi = -1, best_fi = -1, best_score = -1;
                    for (size_t oi = 0; oi < objects.size(); ++oi) {
                        for (size_t fi = 0; fi < objects[oi].fields.size(); ++fi) {
                            if (objects[oi].fields[fi].key == fr.last_key) {
                                int sc = 1;
                                if (objects[oi].parent_key == fr.parent_key) sc += 4;
                                if (objects[oi].in_array == fr.in_array) sc += 2;
                                if (sc > best_score) {
                                    best_score = sc;
                                    best_oi = (int) oi;
                                    best_fi = (int) fi;
                                }
                                break;
                            }
                        }
                    }
                    fr.obj_idx = best_oi;
                    fr.field_idx = best_fi;
                }
            } else if (c == ',') {
                if (!stack.empty() && stack.back().expecting_val) {
                    stack.back().expecting_val = false;
                    stack.back().val_started = false;
                    stack.back().val_closed = false;
                    after_field_comma = true;
                }
                last_delim = ',';
                ws_since_delim.clear();
            } else {
                if (!stack.empty() && stack.back().expecting_val) stack.back().val_started = true;
            }
        }
    };

    static void skip_ws(std::string_view s, size_t& i) {
        while (i < s.size() && (s[i] == ' ' || s[i] == '\t' || s[i] == '\n' || s[i] == '\r')) ++i;
    }

    static bool read_json_str(std::string_view s, size_t& i, std::string& out, size_t max_len = 64) {
        skip_ws(s, i);
        if (i >= s.size() || s[i] != '"') return false;
        ++i;
        out.clear();
        while (i < s.size() && s[i] != '"') {
            char ch = 0;
            if (s[i] == '\\' && i + 1 < s.size()) {
                ch = s[i + 1];
                i += 2;
            } else {
                ch = s[i++];
            }
            if (out.size() >= max_len) return false;
            out.push_back(ch);
        }
        if (i >= s.size() || s[i] != '"') return false;
        ++i;
        return true;
    }

    static bool skip_balanced(std::string_view s, size_t& i, char open_c, char close_c, size_t& budget) {
        if (i >= s.size() || s[i] != open_c || budget == 0) return false;
        int depth = 0;
        bool in_str = false;
        while (i < s.size()) {
            if (budget == 0) return false;
            --budget;
            const char c = s[i++];
            if (in_str) {
                if (c == '\\' && i < s.size()) {
                    if (budget == 0) return false;
                    --budget;
                    ++i;
                } else if (c == '"') {
                    in_str = false;
                }
            } else {
                if (c == '"') in_str = true;
                else if (c == open_c) ++depth;
                else if (c == close_c) {
                    if (--depth == 0) return true;
                }
            }
        }
        return false;
    }

    static size_t bounded_find(const std::string& hay, std::string_view needle, size_t start, size_t max_dist) {
        if (needle.empty() || start >= hay.size()) return std::string::npos;
        const size_t avail = hay.size() - start;
        const size_t want = max_dist + needle.size();
        const size_t len = avail < want ? avail : want;
        const size_t rel = std::string_view(hay.data() + start, len).find(needle);
        return rel == std::string::npos ? std::string::npos : (start + rel);
    }

    static std::string escape_json_val(const std::string& raw) {
        std::string out;
        out.reserve(raw.size() + 4);
        for (unsigned char c : raw) {
            if (c == '"') out.append("\\\"");
            else if (c == '\\') out.append("\\\\");
            else if (c == '\n') out.append("\\n");
            else if (c == '\r') out.append("\\r");
            else if (c == '\t') out.append("\\t");
            else if (c >= 0x20u) out.push_back((char) c);
        }
        return out;
    }

    void add_object_unique(SchemaObject obj) {
        if (obj.fields.size() < 2 || objects_.size() >= 16) return;
        for (const auto& ex : objects_) {
            if (ex.fields.size() == obj.fields.size() &&
                ex.fields[0].key == obj.fields[0].key &&
                ex.fields[1].key == obj.fields[1].key &&
                ex.parent_key == obj.parent_key) {
                return;
            }
        }
        objects_.push_back(std::move(obj));
    }

    void ensure_prompt_init(const std::vector<int32_t>& hist, size_t prompt_len, const ShadowCodec& codec) {
        if (prompt_init_) return;
        prompt_init_ = true;
        const size_t n_avail = prompt_len < hist.size() ? prompt_len : hist.size();
        if (n_avail == 0 || codec.decode == nullptr) return;

        if (n_avail <= kMaxPromptTokens) {
            (void) codec.decode(codec.ctx, hist.data(), n_avail, prompt_raw_);
            if (prompt_raw_.size() > kMaxPromptBytes) {
                const size_t keep_tail = kMaxPromptBytes - kMaxHeadBytes - 1;
                std::string trimmed;
                trimmed.reserve(kMaxPromptBytes);
                trimmed.append(prompt_raw_, 0, kMaxHeadBytes);
                trimmed.push_back('\n');
                trimmed.append(prompt_raw_, prompt_raw_.size() - keep_tail, keep_tail);
                prompt_raw_ = std::move(trimmed);
            }
        } else {
            std::string head_s, tail_s;
            (void) codec.decode(codec.ctx, hist.data(), kHeadPromptTokens, head_s);
            const size_t tail_n = kMaxPromptTokens - kHeadPromptTokens;
            (void) codec.decode(codec.ctx, hist.data() + (n_avail - tail_n), tail_n, tail_s);
            if (head_s.size() > kMaxHeadBytes) head_s.resize(kMaxHeadBytes);
            const size_t max_tail = kMaxPromptBytes - head_s.size() - 1;
            if (tail_s.size() > max_tail) tail_s.erase(0, tail_s.size() - max_tail);
            prompt_raw_.reserve(head_s.size() + 1 + tail_s.size());
            prompt_raw_.append(head_s);
            prompt_raw_.push_back('\n');
            prompt_raw_.append(tail_s);
        }
        parse_prompt_tables();
        parse_prompt_schemas();
    }

    void parse_prompt_tables() {
        auto split_csv = [](const std::string& ln, bool& cells_ok) {
            cells_ok = true;
            std::vector<std::string> cols;
            size_t s = 0;
            while (s <= ln.size()) {
                if (cols.size() >= 33) { cells_ok = false; break; }
                const size_t c = ln.find(',', s);
                const size_t end = (c == std::string::npos) ? ln.size() : c;
                if (end - s > 128) { cells_ok = false; break; }
                cols.push_back(ln.substr(s, end - s));
                if (c == std::string::npos) break;
                s = c + 1;
            }
            return cols;
        };
        auto is_ident = [](const std::string& s) {
            if (s.empty() || s.size() > 32) return false;
            if (!((s[0] >= 'a' && s[0] <= 'z') || (s[0] >= 'A' && s[0] <= 'Z') || s[0] == '_')) return false;
            for (char ch : s) {
                if (!((ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z') || (ch >= '0' && ch <= '9') || ch == '_')) {
                    return false;
                }
            }
            return true;
        };

        std::vector<std::string> lines;
        lines.reserve(128);
        for (size_t pos = 0; pos < prompt_raw_.size();) {
            const size_t nl = prompt_raw_.find('\n', pos);
            size_t end = (nl == std::string::npos) ? prompt_raw_.size() : nl;
            if (end > pos && prompt_raw_[end - 1] == '\r') --end;
            lines.push_back(prompt_raw_.substr(pos, end - pos));
            pos = (nl == std::string::npos) ? prompt_raw_.size() : (nl + 1);
            if (lines.size() >= 2048) break;
        }

        for (size_t li = 0; li + 3 < lines.size(); ++li) {
            bool hdr_ok = true;
            auto hdr = split_csv(lines[li], hdr_ok);
            if (!hdr_ok || hdr.size() < 3 || hdr.size() > 32) continue;
            bool ok = true;
            for (const auto& h : hdr) if (!is_ident(h)) { ok = false; break; }
            if (!ok) continue;
            std::vector<std::vector<std::string>> rows;
            for (size_t r = li + 1; r < lines.size() && rows.size() < 512; ++r) {
                if (lines[r].empty()) break;
                bool row_ok = true;
                auto cols = split_csv(lines[r], row_ok);
                if (!row_ok || cols.size() != hdr.size()) break;
                rows.push_back(std::move(cols));
            }
            if (rows.size() >= 3) {
                csv_headers_ = std::move(hdr);
                csv_rows_ = std::move(rows);
                for (size_t ci = 0; ci < csv_headers_.size(); ++ci) key_to_csv_col_[csv_headers_[ci]] = (int) ci;
                break;
            }
        }

        for (const auto& ln : lines) {
            if (ref_lists_.size() >= 16) break;
            const size_t col = ln.find(": ");
            if (col == std::string::npos || col > 40) continue;
            const std::string body = ln.substr(col + 2);
            std::vector<std::string> items;
            size_t s = 0;
            while (s < body.size() && items.size() < 256) {
                const size_t c = body.find(", ", s);
                std::string it = (c == std::string::npos) ? body.substr(s) : body.substr(s, c - s);
                if (!it.empty() && it.size() <= 40) items.push_back(std::move(it));
                if (c == std::string::npos) break;
                s = c + 2;
            }
            if (items.size() >= 8) ref_lists_.push_back(RefList{std::move(items), 0, false});
        }
    }

    void parse_properties_block_v2(size_t& i, const std::string& parent_key, bool in_array,
                                   size_t& scan_budget, int depth) {
        if (depth > 4 || objects_.size() >= 16 || scan_budget == 0) return;
        skip_ws(prompt_raw_, i);
        if (i >= prompt_raw_.size() || prompt_raw_[i] != '{') return;
        ++i;
        SchemaObject obj;
        obj.parent_key = parent_key;
        obj.in_array = in_array;
        obj.from_schema = true;
        std::vector<std::pair<std::string, std::pair<size_t, size_t>>> nested_spans;
        while (i < prompt_raw_.size() && obj.fields.size() < 32 && scan_budget > 0) {
            skip_ws(prompt_raw_, i);
            if (i >= prompt_raw_.size() || prompt_raw_[i] == '}') { ++i; break; }
            std::string key;
            if (!read_json_str(prompt_raw_, i, key, 64)) break;
            skip_ws(prompt_raw_, i);
            if (i >= prompt_raw_.size() || prompt_raw_[i] != ':') break;
            ++i;
            skip_ws(prompt_raw_, i);
            const size_t val_start = i;
            if (i >= prompt_raw_.size() || prompt_raw_[i] != '{') break;
            if (!skip_balanced(prompt_raw_, i, '{', '}', scan_budget)) break;
            const size_t val_end = i;
            const size_t body_len = (val_end - val_start) < 64 ? (val_end - val_start) : size_t{64};
            const std::string_view body(prompt_raw_.data() + val_start, body_len);
            std::string ftype = "string";
            const size_t tp = body.find("\"type\"");
            if (tp != std::string_view::npos && tp < 48) {
                size_t ti = tp + 6;
                skip_ws(body, ti);
                if (ti < body.size() && body[ti] == ':') {
                    ++ti;
                    (void) read_json_str(body, ti, ftype, 32);
                }
            }
            if ((ftype == "object" || ftype == "array") && nested_spans.size() < 8 && val_end > val_start + 16) {
                nested_spans.push_back({key, {val_start, val_end}});
            }
            obj.fields.push_back({std::move(key), std::move(ftype)});
            skip_ws(prompt_raw_, i);
            if (i < prompt_raw_.size() && prompt_raw_[i] == ',') ++i;
        }
        add_object_unique(std::move(obj));
        for (const auto& ns : nested_spans) {
            if (objects_.size() >= 16 || scan_budget == 0) break;
            const size_t s0 = ns.second.first;
            const size_t s1 = ns.second.second;
            const std::string_view span(prompt_raw_.data() + s0, s1 - s0);
            const size_t items_rel = span.find("\"items\"");
            const size_t props_rel = span.find("\"properties\"");
            if (props_rel == std::string_view::npos) continue;
            const bool is_arr_item = (items_rel != std::string_view::npos && items_rel < props_rel);
            size_t ni = s0 + props_rel + 12;
            skip_ws(prompt_raw_, ni);
            if (ni < s1 && prompt_raw_[ni] == ':') {
                ++ni;
                parse_properties_block_v2(ni, ns.first, is_arr_item, scan_budget, depth + 1);
            }
        }
    }

    void parse_prompt_examples_v2() {
        // Bounded scan of prompt_raw_ for clean example JSON objects (strictly gated on balanced
        // objects with >= 2 fields) when no formal JSON Schema `"properties"` was present.
        const size_t scan_lim = prompt_raw_.size() < 32768 ? prompt_raw_.size() : size_t{32768};
        LearnState ex_learn;
        std::vector<SchemaObject> found;
        for (size_t i = 0; i < scan_lim && found.size() < 8; ++i) {
            ex_learn.feed(prompt_raw_[i], found);
        }
        for (auto& obj : found) {
            obj.from_schema = true;
            add_object_unique(std::move(obj));
        }
    }

    void parse_prompt_schemas() {
        size_t pos = 0;
        size_t scan_budget = prompt_raw_.size() * 2 + 1024;
        while (objects_.size() < 16 && scan_budget > 0 &&
               (pos = prompt_raw_.find("\"properties\"", pos)) != std::string::npos) {
            size_t i = pos + 12;
            skip_ws(prompt_raw_, i);
            if (i >= prompt_raw_.size() || prompt_raw_[i] != ':') { pos += 12; continue; }
            ++i;
            if (json_v2_) {
                bool arr_hint = false;
                if (pos > 0) {
                    const size_t look_back = pos > 64 ? (pos - 64) : 0;
                    const std::string_view before(prompt_raw_.data() + look_back, pos - look_back);
                    arr_hint = (before.find("\"items\"") != std::string_view::npos);
                }
                const size_t start_i = i;
                parse_properties_block_v2(i, "", arr_hint, scan_budget, 0);
                pos = (i > start_i) ? i : (pos + 12);
                continue;
            }
            skip_ws(prompt_raw_, i);
            if (i >= prompt_raw_.size() || prompt_raw_[i] != '{') { pos += 12; continue; }
            ++i;
            SchemaObject obj;
            obj.from_schema = true;
            while (i < prompt_raw_.size() && obj.fields.size() < 32 && scan_budget > 0) {
                skip_ws(prompt_raw_, i);
                if (i >= prompt_raw_.size() || prompt_raw_[i] == '}') { ++i; break; }
                std::string key;
                if (!read_json_str(prompt_raw_, i, key, 64)) break;
                skip_ws(prompt_raw_, i);
                if (i >= prompt_raw_.size() || prompt_raw_[i] != ':') break;
                ++i;
                skip_ws(prompt_raw_, i);
                const size_t val_start = i;
                if (i >= prompt_raw_.size() || prompt_raw_[i] != '{') break;
                if (!skip_balanced(prompt_raw_, i, '{', '}', scan_budget)) break;
                const size_t body_len = (i - val_start) < 64 ? (i - val_start) : size_t{64};
                const std::string_view body(prompt_raw_.data() + val_start, body_len);
                std::string ftype = "string";
                const size_t tp = body.find("\"type\"");
                if (tp != std::string_view::npos && tp < 48) {
                    size_t ti = tp + 6;
                    skip_ws(body, ti);
                    if (ti < body.size() && body[ti] == ':') {
                        ++ti;
                        (void) read_json_str(body, ti, ftype, 32);
                    }
                }
                obj.fields.push_back({std::move(key), std::move(ftype)});
                skip_ws(prompt_raw_, i);
                if (i < prompt_raw_.size() && prompt_raw_[i] == ',') ++i;
            }
            add_object_unique(std::move(obj));
            pos += 12;
        }
        if (json_v2_ && objects_.empty()) {
            parse_prompt_examples_v2();
        }
        if (csv_headers_.size() >= 3) {
            SchemaObject csv_obj;
            csv_obj.in_array = true;
            csv_obj.from_csv = true;
            for (const auto& h : csv_headers_) csv_obj.fields.push_back({h, "number"});
            add_object_unique(std::move(csv_obj));
        }
    }

    void sync_reply(const std::vector<int32_t>& hist, size_t prompt_len, size_t committed_len,
                    const ShadowCodec& codec) {
        if (reply_decoded_to_ < prompt_len) reply_decoded_to_ = prompt_len;
        if (reply_decoded_to_ < committed_len) {
            std::string delta;
            if (codec.decode(codec.ctx, hist.data() + reply_decoded_to_, committed_len - reply_decoded_to_, delta)) {
                const size_t old_sz = reply_utf8_.size();
                reply_utf8_.append(delta);
                bool saw_json_cue = false;
                for (size_t i = old_sz; i < reply_utf8_.size(); ++i) {
                    const char ch = reply_utf8_[i];
                    if (!lex_.in_str && (ch == '{' || ch == '"' || ch == ':')) saw_json_cue = true;
                    learn_.feed(ch, objects_);
                    lex_.feed(ch, objects_);
                }
                if (saw_json_cue) silence_.on_json_cue();
            }
            reply_decoded_to_ = committed_len;
        }
        update_copier_kv();
        if (csv_locked_ && !csv_row_done_ && csv_id_pos_ < reply_utf8_.size() &&
            reply_utf8_.find('}', csv_id_pos_) != std::string::npos) {
            if (csv_row_cursor_ + 1 < csv_rows_.size()) ++csv_row_cursor_;
            csv_row_done_ = true;
        }
        if (reply_utf8_.size() > kMaxReplyBytes) {
            const size_t drop = reply_utf8_.size() - kKeepReplyBytes;
            reply_utf8_.erase(0, drop);
            kv_scanned_ = kv_scanned_ > drop ? (kv_scanned_ - drop) : 0;
            csv_id_pos_ = csv_id_pos_ > drop ? (csv_id_pos_ - drop) : 0;
        }
    }

    static bool is_json_num_char(char c) {
        return (c >= '0' && c <= '9') || c == '.' || c == 'e' || c == 'E' || c == '+' || c == '-';
    }

    static bool is_json_num_delim(char c) {
        return c == ',' || c == '}' || c == ']' || c == '\n' || c == '\r' || c == '\t' || c == ' ';
    }

    void update_copier_kv() {
        size_t i = kv_scanned_;
        while (i + 5 < reply_utf8_.size()) {
            const size_t cp = reply_utf8_.find("\":", i);
            if (cp == std::string::npos) {
                kv_scanned_ = reply_utf8_.size() > 2 ? (reply_utf8_.size() - 2) : 0;
                break;
            }
            const size_t ks_floor = cp > 65 ? (cp - 65) : 0;
            size_t ks = cp;
            while (ks > ks_floor && reply_utf8_[ks - 1] != '"') --ks;
            if (ks == 0 || reply_utf8_[ks - 1] != '"' || cp == ks || cp - ks > 64) {
                i = cp + 2;
                kv_scanned_ = i;
                continue;
            }
            const std::string key = reply_utf8_.substr(ks, cp - ks);
            size_t vs = cp + 2;
            while (vs < reply_utf8_.size() && (reply_utf8_[vs] == ' ' || reply_utf8_[vs] == '\t')) ++vs;
            if (vs >= reply_utf8_.size()) {
                kv_scanned_ = ks - 1;
                break;
            }
            if (reply_utf8_[vs] == '"') {
                size_t ve = vs + 1;
                const size_t lim = (vs + 1 + 129 < reply_utf8_.size()) ? (vs + 1 + 129) : reply_utf8_.size();
                bool closed = false;
                while (ve < lim) {
                    if (reply_utf8_[ve] == '\\' && ve + 1 < reply_utf8_.size()) { ve += 2; continue; }
                    if (reply_utf8_[ve] == '"') { closed = true; break; }
                    ++ve;
                }
                if (!closed) {
                    if (ve - (vs + 1) > 128) {
                        i = ve;
                        kv_scanned_ = ve;
                        continue;
                    }
                    kv_scanned_ = ks - 1;
                    break;
                }
                if (ve > vs + 1 && ve - (vs + 1) <= 128) {
                    observe_committed_kv(key, reply_utf8_.substr(vs + 1, ve - vs - 1), ve + 1, "string");
                }
                kv_scanned_ = ve + 1;
                i = ve + 1;
            } else if ((reply_utf8_[vs] >= '0' && reply_utf8_[vs] <= '9') || reply_utf8_[vs] == '-') {
                size_t ve = vs + 1;
                while (ve < reply_utf8_.size() && (ve - vs) <= 32 && is_json_num_char(reply_utf8_[ve])) ++ve;
                if (ve < reply_utf8_.size() && is_json_num_delim(reply_utf8_[ve])) {
                    if (ve - vs <= 32) observe_committed_kv(key, reply_utf8_.substr(vs, ve - vs), ve, "number");
                    kv_scanned_ = ve;
                    i = ve;
                } else if (ve < reply_utf8_.size() || (ve - vs) > 32) {
                    kv_scanned_ = ve;
                    i = ve;
                } else {
                    kv_scanned_ = ks - 1;
                    break;
                }
            } else if (json_v2_ && (reply_utf8_[vs] == 't' || reply_utf8_[vs] == 'f' || reply_utf8_[vs] == 'n')) {
                const char* lit = (reply_utf8_[vs] == 't') ? "true" : ((reply_utf8_[vs] == 'f') ? "false" : "null");
                const size_t llen = std::strlen(lit);
                if (vs + llen < reply_utf8_.size()) {
                    if (reply_utf8_.compare(vs, llen, lit) == 0 && is_json_num_delim(reply_utf8_[vs + llen])) {
                        observe_committed_kv(key, lit, vs + llen, (reply_utf8_[vs] == 'n') ? "null" : "boolean");
                        kv_scanned_ = vs + llen;
                        i = vs + llen;
                    } else {
                        i = cp + 2;
                        kv_scanned_ = i;
                    }
                } else {
                    kv_scanned_ = ks - 1;
                    break;
                }
            } else {
                i = cp + 2;
                kv_scanned_ = i;
            }
        }
    }

    void observe_committed_kv(const std::string& key, const std::string& val, size_t val_end_pos,
                              const char* val_type = "string") {
        if (val.empty()) return;
        if (json_v2_) {
            auto it = const_field_vals_.find(key);
            if (it != const_field_vals_.end()) {
                auto& st = it->second;
                if (!st.invalidated) {
                    if (val.size() <= 48 && st.val == val && st.type == val_type) {
                        if (st.streak < 16) ++st.streak;
                    } else {
                        st.invalidated = true;
                        st.streak = 0;
                    }
                }
            } else if (val.size() <= 48 && const_field_vals_.size() < 64) {
                auto& st = const_field_vals_[key];
                st.val = val;
                st.type = val_type;
                st.streak = 1;
            }
        }
        if (!csv_rows_.empty()) {
            const auto it = key_to_csv_col_.find(key);
            if (it != key_to_csv_col_.end() && it->second == 0) {
                const size_t lim = (csv_row_cursor_ + 8 < csv_rows_.size()) ? (csv_row_cursor_ + 8) : csv_rows_.size();
                for (size_t r = csv_row_cursor_; r < lim; ++r) {
                    if (csv_rows_[r][0] == val) {
                        csv_row_cursor_ = r;
                        csv_locked_ = true;
                        csv_row_done_ = false;
                        csv_id_pos_ = val_end_pos;
                        break;
                    }
                }
            }
        }
        const auto rit = key_to_ref_list_.find(key);
        if (rit != key_to_ref_list_.end()) {
            auto& rl = ref_lists_[(size_t) rit->second];
            for (size_t k = 0; k < 4 && !rl.items.empty(); ++k) {
                const size_t idx = (rl.cursor + k) % rl.items.size();
                if (rl.items[idx] == val) {
                    rl.cursor = (idx + 1) % rl.items.size();
                    rl.locked = true;
                    break;
                }
            }
        } else {
            for (size_t li = 0; li < ref_lists_.size(); ++li) {
                auto& rl = ref_lists_[li];
                const size_t kmax = rl.items.size() < 4 ? rl.items.size() : size_t{4};
                for (size_t k = 0; k < kmax; ++k) {
                    if (rl.items[k] == val) {
                        key_to_ref_list_[key] = (int) li;
                        rl.cursor = (k + 1) % rl.items.size();
                        rl.locked = true;
                        break;
                    }
                }
            }
        }

        if (val.size() < 2 || prompt_raw_.empty()) return;
        static constexpr size_t kAnchorHorizonBytes = 4096;
        if (record_start_key_.empty()) record_start_key_ = key;
        const size_t search_from = (key == record_start_key_) ? prompt_byte_cursor_ : last_record_anchor_pos_;
        size_t p = bounded_find(prompt_raw_, val, search_from, kAnchorHorizonBytes);
        if (p == std::string::npos) {
            p = bounded_find(prompt_raw_, val, last_record_anchor_pos_, kAnchorHorizonBytes);
        }
        if (p == std::string::npos && last_record_anchor_pos_ == 0) {
            size_t doc_pos = prompt_raw_.find("Document:\n");
            if (doc_pos == std::string::npos) doc_pos = prompt_raw_.find("<|im_start|>user\n");
            if (doc_pos == std::string::npos) doc_pos = 0;
            p = prompt_raw_.find(val, doc_pos);
        }
        if (p != std::string::npos) {
            if (key == record_start_key_ || last_record_anchor_pos_ == 0) {
                last_record_anchor_pos_ = p > 12 ? (p - 12) : 0;
            }
            if (p + val.size() > prompt_byte_cursor_ && p < prompt_byte_cursor_ + kAnchorHorizonBytes) {
                prompt_byte_cursor_ = p + val.size();
            }
            if (p >= 2 && key_prompt_anchor_.find(key) == key_prompt_anchor_.end() && key_prompt_anchor_.size() < 64) {
                size_t lo = p > 18 ? (p - 18) : 0;
                for (size_t k = p; k > lo; --k) {
                    if (prompt_raw_[k - 1] == '\n') { lo = k; break; }
                }
                std::string cue = prompt_raw_.substr(lo, p - lo);
                if (cue.size() > 14) {
                    const size_t sp = cue.find(' ', cue.size() - 14);
                    if (sp != std::string::npos) cue = cue.substr(sp + 1);
                    else cue = cue.substr(cue.size() - 12);
                }
                if (cue.size() >= 2) key_prompt_anchor_[key] = std::move(cue);
            }
        }
    }

    static std::string open_val_for_type(const std::string& t) {
        if (t == "string") return "\"";
        if (t == "array") return "[";
        if (t == "object") return "{";
        return "";
    }

    bool propose_next_key_text(const JsonLexState& st, size_t csv_delta,
                               std::string& out_text, bool& rolled_new_record) const {
        rolled_new_record = false;
        if (objects_.empty() || st.in_str || st.stack.empty()) return false;
        const auto& fr = st.stack.back();
        const std::string colon = (st.saw_colon_space || !st.saw_colon_tight) ? "\": " : "\":";

        // Case 0: Just opened `{` inside an array (or under json_v2_: nested/root object) where we know the schema.
        if (fr.last_key.empty() && st.last_delim == '{' && (fr.in_array || json_v2_)) {
            const SchemaObject* picked = nullptr;
            if (fr.in_array) {
                for (const auto& obj : objects_) {
                    if (!obj.in_array || obj.fields.empty()) continue;
                    if (obj.parent_key == fr.parent_key) { picked = &obj; break; }
                    if (picked == nullptr && fr.parent_key.empty()) picked = &obj;
                }
            } else if (json_v2_) {
                if (!fr.parent_key.empty()) {
                    for (const auto& obj : objects_) {
                        if (obj.in_array || obj.fields.empty()) continue;
                        if (obj.parent_key == fr.parent_key) { picked = &obj; break; }
                    }
                } else if (st.stack.size() == 1) {
                    for (const auto& obj : objects_) {
                        if (!obj.from_schema || obj.in_array || !obj.parent_key.empty() || obj.fields.empty()) continue;
                        picked = &obj;
                        break;
                    }
                }
            }
            if (picked != nullptr) {
                const std::string& want_ws = picked->open_first_ws;
                const std::string& have_ws = st.ws_since_delim;
                if (want_ws.size() >= have_ws.size() && want_ws.compare(0, have_ws.size(), have_ws) == 0) {
                    const auto& f0 = picked->fields[0];
                    out_text = want_ws.substr(have_ws.size()) + "\"" + f0.key + colon + open_val_for_type(f0.type);
                    return true;
                }
            }
            return false;
        }

        if (fr.obj_idx < 0 || fr.field_idx < 0 || (size_t) fr.obj_idx >= objects_.size()) return false;
        const auto& obj = objects_[(size_t) fr.obj_idx];
        const auto& fields = obj.fields;
        const bool after_comma = !fr.expecting_val && !fr.last_key.empty() && st.last_delim == ',';
        const bool value_done = fr.expecting_val && fr.val_closed;
        const bool prim_done = fr.expecting_val && fr.val_started && !fr.val_closed &&
                               (st.ends_with("true", 4) || st.ends_with("false", 5) ||
                                (json_v2_ && st.ends_with("null", 4)));
        if (!after_comma && !value_done && !prim_done) return false;

        const size_t next_fi = (size_t) fr.field_idx + 1;
        if (next_fi < fields.size()) {
            const auto& nf = fields[next_fi];
            const bool tight_comma = st.saw_comma_tight && !st.saw_comma_space;
            std::string prefix;
            if (after_comma) {
                const std::string want_ws = fr.field_on_newline ? ("\n" + fr.field_indent) : (tight_comma ? "" : " ");
                const std::string& have_ws = st.ws_since_delim;
                if (want_ws.size() >= have_ws.size() && want_ws.compare(0, have_ws.size(), have_ws) == 0) {
                    prefix = want_ws.substr(have_ws.size()) + "\"";
                } else {
                    return false;
                }
            } else {
                prefix = fr.field_on_newline ? (",\n" + fr.field_indent + "\"") : (tight_comma ? ",\"" : ", \"");
            }
            out_text = prefix + nf.key + colon + open_val_for_type(nf.type);
            return true;
        }

        // Case 2: Last field of an array object just finished AND we learned its record roll separator.
        if (next_fi == fields.size() && (value_done || prim_done) && obj.in_array && !obj.obj_close_reopen.empty()) {
            if (obj.from_csv && !csv_rows_.empty() && (csv_row_cursor_ + csv_delta + 1 >= csv_rows_.size())) {
                return false;
            }
            const auto& f0 = fields[0];
            out_text = obj.close_ws + obj.obj_close_reopen + obj.open_first_ws + "\"" + f0.key + colon +
                       open_val_for_type(f0.type);
            rolled_new_record = true;
            return true;
        }
        // Case 3 (json_v2_): Last field of a nested non-array object finished -> emit `}` to pop back to parent object.
        if (json_v2_ && next_fi == fields.size() && (value_done || prim_done) && !obj.in_array && st.stack.size() >= 2) {
            std::string cws = obj.close_ws;
            if (cws.empty() && fr.field_on_newline) {
                const auto& par = st.stack[st.stack.size() - 2];
                if (par.field_on_newline) cws = "\n" + par.field_indent;
            }
            out_text = cws + "}";
            return true;
        }
        return false;
    }

    bool active_value_key(const std::string& tail, const JsonLexState& st,
                          std::string& out_key, std::string& out_type, bool& in_string_val,
                          std::string& out_prefix) const {
        out_prefix.clear();
        if (objects_.empty() || tail.size() < 5) return false;
        size_t i = tail.size();
        in_string_val = false;
        if (i > 0 && tail[i - 1] == '"') {
            in_string_val = true;
            --i;
        } else if (st.in_str && !st.stack.empty() && st.stack.back().expecting_val && !st.stack.back().val_closed) {
            // Partial string value prefix: scan back to opening quote (up to 32 bytes, no escapes).
            size_t q = i;
            size_t steps = 0;
            while (q > 0 && steps < 32 && tail[q - 1] != '"' && tail[q - 1] != '\\' && tail[q - 1] != '\n') {
                --q;
                ++steps;
            }
            if (q > 0 && tail[q - 1] == '"') {
                out_prefix = tail.substr(q, i - q);
                in_string_val = true;
                i = q - 1;
            }
        } else if (!st.in_str && !st.stack.empty() && st.stack.back().expecting_val &&
                   st.stack.back().val_started && !st.stack.back().val_closed) {
            // Partial unquoted numeric value prefix: scan back over JSON number chars (up to 24 bytes).
            size_t q = i;
            size_t steps = 0;
            while (q > 0 && steps < 24 && is_json_num_char(tail[q - 1])) {
                --q;
                ++steps;
            }
            if (q < i) {
                out_prefix = tail.substr(q, i - q);
                i = q;
            }
        }
        while (i > 0 && (tail[i - 1] == ' ' || tail[i - 1] == '\t')) --i;
        if (i < 3 || tail[i - 1] != ':' || tail[i - 2] != '"') return false;
        const size_t key_end = i - 2;
        const size_t key_floor = key_end > 65 ? (key_end - 65) : 0;
        size_t key_start = key_end;
        while (key_start > key_floor && tail[key_start - 1] != '"') --key_start;
        if (key_start == 0 || tail[key_start - 1] != '"' || key_end <= key_start) return false;
        const std::string key = tail.substr(key_start, key_end - key_start);
        const std::string pkey = st.stack.empty() ? std::string() : st.stack.back().parent_key;
        int best_oi = -1, best_fi = -1, best_sc = -1;
        for (size_t oi = 0; oi < objects_.size(); ++oi) {
            for (size_t fi = 0; fi < objects_[oi].fields.size(); ++fi) {
                if (objects_[oi].fields[fi].key == key) {
                    const int sc = (objects_[oi].parent_key == pkey) ? 2 : 1;
                    if (sc > best_sc) { best_sc = sc; best_oi = (int) oi; best_fi = (int) fi; }
                    break;
                }
            }
        }
        if (best_oi < 0) return false;
        out_key = key;
        out_type = objects_[(size_t) best_oi].fields[(size_t) best_fi].type;
        return true;
    }

    static bool format_value_suffix(const std::string& raw_cell, const std::string& ftype, bool in_string,
                                    const std::string& val_prefix, std::string& out_val_text,
                                    bool& matched_complete_num) {
        matched_complete_num = false;
        const std::string cell = (in_string || ftype == "string") ? escape_json_val(raw_cell) : raw_cell;
        if (!val_prefix.empty()) {
            if (cell.size() < val_prefix.size() || cell.compare(0, val_prefix.size(), val_prefix) != 0) return false;
            const std::string rem = cell.substr(val_prefix.size());
            if (in_string) {
                out_val_text = rem + "\"";
                return true;
            }
            out_val_text = rem;
            matched_complete_num = true;
            return true;
        }
        if (in_string) out_val_text = cell + "\"";
        else if (ftype == "string") out_val_text = "\"" + cell + "\"";
        else out_val_text = cell;
        return !out_val_text.empty();
    }

    bool propose_value_for_key(const std::string& key, const std::string& ftype, bool in_string,
                               const std::string& val_prefix, size_t csv_row_delta,
                               size_t& virt_doc_anchor, size_t& virt_doc_cur,
                               std::string& out_val_text, bool& matched_complete_num) const {
        matched_complete_num = false;
        if (!csv_rows_.empty()) {
            const auto it = key_to_csv_col_.find(key);
            if (it != key_to_csv_col_.end()) {
                const int col = it->second;
                const size_t r = csv_row_cursor_ + csv_row_delta;
                if (r < csv_rows_.size() && (size_t) col < csv_rows_[r].size()) {
                    return format_value_suffix(csv_rows_[r][(size_t) col], ftype, in_string, val_prefix,
                                               out_val_text, matched_complete_num);
                }
            }
        }
        if (csv_row_delta == 0) {
            const auto rit = key_to_ref_list_.find(key);
            if (rit != key_to_ref_list_.end()) {
                const auto& rl = ref_lists_[(size_t) rit->second];
                if (rl.locked && !rl.items.empty()) {
                    return format_value_suffix(rl.items[rl.cursor % rl.items.size()], "string", in_string, val_prefix,
                                               out_val_text, matched_complete_num);
                }
            }
        }
        const auto ait = key_prompt_anchor_.find(key);
        if (ait != key_prompt_anchor_.end() && !ait->second.empty() && !prompt_raw_.empty()) {
            const std::string& cue = ait->second;
            const size_t start_search = (key == record_start_key_) ? virt_doc_cur : virt_doc_anchor;
            if (start_search < prompt_raw_.size()) {
                const size_t cp = bounded_find(prompt_raw_, cue, start_search, 4096);
                if (cp != std::string::npos) {
                    const size_t vs = cp + cue.size();
                    size_t ve = vs;
                    if (ftype == "number" || ftype == "integer") {
                        if (ve < prompt_raw_.size() && prompt_raw_[ve] == '-') ++ve;
                        while (ve < prompt_raw_.size() && (ve - vs) <= 32 && is_json_num_char(prompt_raw_[ve])) {
                            ++ve;
                        }
                        if (ve > vs && prompt_raw_[ve - 1] == '.') --ve;
                    } else {
                        while (ve < prompt_raw_.size()) {
                            const char c = prompt_raw_[ve];
                            if (c == '\n' || c == ')' || c == '(' || c == ';') break;
                            if (c == '.' && (ve + 1 >= prompt_raw_.size() || prompt_raw_[ve + 1] == ' ' ||
                                             prompt_raw_[ve + 1] == '\n')) break;
                            if (c == ' ' && ve + 4 < prompt_raw_.size() &&
                                (prompt_raw_.compare(ve, 5, " was ") == 0 ||
                                 prompt_raw_.compare(ve, 6, " from ") == 0 ||
                                 prompt_raw_.compare(ve, 4, " at ") == 0 ||
                                 prompt_raw_.compare(ve, 3, " x") == 0)) break;
                            ++ve;
                        }
                        while (ve > vs && prompt_raw_[ve - 1] == ' ') --ve;
                    }
                    if (ve > vs && ve - vs <= 64) {
                        const std::string cell = prompt_raw_.substr(vs, ve - vs);
                        if (format_value_suffix(cell, ftype, in_string, val_prefix, out_val_text, matched_complete_num)) {
                            if (key == record_start_key_) virt_doc_anchor = cp;
                            if (ve > virt_doc_cur) virt_doc_cur = ve;
                            return true;
                        }
                    }
                }
            }
        }
        if (json_v2_) {
            const auto cit = const_field_vals_.find(key);
            if (cit != const_field_vals_.end() && !cit->second.invalidated && cit->second.streak >= 2) {
                const bool is_str_const = (cit->second.type == "string");
                if ((in_string && is_str_const) || (!in_string && !is_str_const)) {
                    if (format_value_suffix(cit->second.val, cit->second.type, in_string, val_prefix,
                                            out_val_text, matched_complete_num)) {
                        if (!in_string) matched_complete_num = true;
                        return true;
                    }
                }
            }
        }
        return false;
    }

    int propose_from_sim(const std::vector<int32_t>& hist, size_t prompt_len, size_t end_len,
                         const ShadowCodec& codec, int max_k, int32_t* out, int& src_out, int& match_out,
                         JsonLexState& sim_lex, std::string& tail_view, size_t csv_delta) const {
        std::string accum_text;
        accum_text.reserve(kMaxAccumBytes + 64);

        int dc_kind = 0;
        size_t virt_doc_anchor = last_record_anchor_pos_;
        size_t virt_doc_cur = prompt_byte_cursor_;

        for (int step = 0; step < kMaxChainSteps && accum_text.size() < kMaxAccumBytes; ++step) {
            bool progressed = false;
            std::string akey, atype, val_pref;
            bool in_str = false;
            if (active_value_key(tail_view, sim_lex, akey, atype, in_str, val_pref)) {
                std::string vtxt;
                bool matched_complete_num = false;
                if (propose_value_for_key(akey, atype, in_str, val_pref, csv_delta, virt_doc_anchor, virt_doc_cur,
                                          vtxt, matched_complete_num)) {
                    if (!vtxt.empty()) {
                        accum_text.append(vtxt);
                        tail_view.append(vtxt);
                        sim_lex.feed_str(vtxt, objects_);
                    }
                    if ((!in_str && (atype == "number" || atype == "integer" || atype == "boolean")) ||
                        matched_complete_num) {
                        sim_lex.mark_value_closed();
                    }
                    if (!vtxt.empty()) {
                        if (dc_kind == 0) dc_kind = kSourceDraftCopySource;
                        progressed = true;
                    }
                }
            }
            if (!progressed) {
                std::string ktxt;
                bool rolled = false;
                if (propose_next_key_text(sim_lex, csv_delta, ktxt, rolled)) {
                    accum_text.append(ktxt);
                    tail_view.append(ktxt);
                    sim_lex.feed_str(ktxt, objects_);
                    if (rolled) ++csv_delta;
                    if (dc_kind == 0) dc_kind = kSourceDraftCopySchema;
                    progressed = true;
                }
            }
            if (!progressed) break;
            if (tail_view.size() > 384) tail_view.erase(0, tail_view.size() - 192);
        }

        if (accum_text.empty() || dc_kind == 0) return 0;

        // Re-tokenize (end_tail + accum_text) and require exact prefix equality on the tail.
        const size_t reply_toks = end_len - prompt_len;
        const size_t try_lens[3] = {
            reply_toks < 4 ? reply_toks : size_t{4},
            reply_toks < 2 ? reply_toks : size_t{2},
            size_t{1}
        };
        std::string tail_txt;
        std::string combined;
        std::vector<int32_t> merged;
        for (int ti = 0; ti < 3; ++ti) {
            const size_t tail_toks = try_lens[ti];
            if (tail_toks == 0) continue;
            if (ti > 0 && tail_toks == try_lens[ti - 1]) continue;
            tail_txt.clear();
            if (!codec.decode(codec.ctx, hist.data() + (end_len - tail_toks), tail_toks, tail_txt)) continue;
            combined.clear();
            combined.reserve(tail_txt.size() + accum_text.size());
            combined.append(tail_txt);
            combined.append(accum_text);
            merged.clear();
            if (!codec.encode(codec.ctx, combined.data(), combined.size(), merged)) continue;
            if (merged.size() <= tail_toks) continue;
            bool prefix_ok = true;
            for (size_t j = 0; j < tail_toks; ++j) {
                if (merged[j] != hist[end_len - tail_toks + j]) {
                    prefix_ok = false;
                    break;
                }
            }
            if (!prefix_ok) continue;
            const size_t avail = merged.size() - tail_toks;
            const int dk = (int) (avail < (size_t) max_k ? avail : (size_t) max_k);
            if (dk <= 0) return 0;
            for (int j = 0; j < dk; ++j) out[j] = merged[tail_toks + (size_t) j];
            src_out = dc_kind;
            match_out = (dk >= 3) ? 20 : (dk == 2 ? 6 : 3);
            return dk;
        }
        return 0;
    }

    CueState cue_;
    SilenceState silence_;
    bool prompt_init_ = false;
    std::string prompt_raw_;
    size_t reply_decoded_to_ = 0;
    std::string reply_utf8_;
    size_t kv_scanned_ = 0;
    std::vector<SchemaObject> objects_;
    LearnState learn_;
    JsonLexState lex_;

    std::vector<std::string> csv_headers_;
    std::vector<std::vector<std::string>> csv_rows_;
    std::unordered_map<std::string, int> key_to_csv_col_;
    size_t csv_row_cursor_ = 0;
    bool csv_locked_ = false;
    bool csv_row_done_ = false;
    size_t csv_id_pos_ = 0;

    std::vector<RefList> ref_lists_;
    std::unordered_map<std::string, int> key_to_ref_list_;
    std::unordered_map<std::string, std::string> key_prompt_anchor_;
    std::string record_start_key_;
    size_t prompt_byte_cursor_ = 0;
    size_t last_record_anchor_pos_ = 0;
    bool json_v2_ = false;
    std::unordered_map<std::string, ConstFieldStat> const_field_vals_;
};

/// Pure host C++17 self-generated repeating-series and advancing-counter proposer
/// (opt-in STRATA_SPEC_SERIES_COUNTER=1; default off; strictly greedy token-exact).
///
/// Detects repeating structured records directly from committed output tokens (JSON array objects,
/// JSONL, numbered lists, CSV/TSV/markdown rows, integer progressions) without requiring any prompt
/// source rows. Supports both pure token-sequence operation (using known single-digit token IDs
/// d0..d9) and optional ShadowCodec decode/encode with exact tail-prefix and round-trip checks.
class SeriesCounterEngine {
public:
    static constexpr size_t kTailWindowTokens = 1024;
    static constexpr int kMaxPeriodUnits = 160;
    static constexpr int kMaxPeriodsBack = 10;
    static constexpr int kMaxSepGap = 4;
    static constexpr int kMaxMismatchScan = 6;
    static constexpr int kMaxCycleLen = 4;
    static constexpr int kMaxDigits = 15;
    static constexpr int64_t kMaxCounterVal = 1000000000000LL;
    static constexpr int64_t kMaxCounterDelta = 1000000LL;

    void reset_session() {
        scanned_to_ = 0;
        reply_num_tokens_ = 0;
        reply_struct_tokens_ = 0;
        last_num_pos_ = 0;
        last_struct_pos_ = 0;
        consec_zero_ = 0;
        win_prop_ = 0;
        win_acc_ = 0;
        win_n_ = 0;
        cooldown_rounds_ = 0;
        cooldown_len_ = 16;
    }

    void set_explicit_digit0(int d0) {
        if (d0 == digits_.explicit_digit0) return;
        digits_.explicit_digit0 = d0;
        if (d0 >= 0) {
            for (int d = 0; d < 10; ++d) digits_.ids[(size_t) d] = (int32_t) (d0 + d);
            digits_.single_digit_split = true;
            digits_.explicit_table = true;
        } else {
            digits_.explicit_table = false;
            digits_.codec_probed = false;
            digits_.single_digit_split = false;
            digits_.ids.fill(-1);
        }
    }

    void set_digit_tokens(const int32_t ids[10]) {
        if (ids == nullptr) {
            digits_.explicit_digit0 = -1;
            digits_.explicit_table = false;
            digits_.codec_probed = false;
            digits_.single_digit_split = false;
            digits_.ids.fill(-1);
            return;
        }
        bool all_ok = true;
        for (int d = 0; d < 10; ++d) {
            digits_.ids[(size_t) d] = ids[d];
            if (ids[d] < 0) all_ok = false;
        }
        digits_.explicit_digit0 = -1;
        digits_.explicit_table = all_ok;
        digits_.single_digit_split = all_ok;
    }

    void on_codec_changed() {
        digits_.codec_probed = false;
        if (!digits_.explicit_table) {
            digits_.single_digit_split = false;
            digits_.ids.fill(-1);
        }
    }

    bool is_silenced() const { return cooldown_rounds_ > 0; }
    int cooldown() const { return cooldown_rounds_; }

    void observe(int proposed, int accepted) {
        if (proposed <= 0) return;
        if (accepted <= 0) {
            ++consec_zero_;
            if (consec_zero_ >= 2) {
                cooldown_rounds_ = cooldown_len_;
                cooldown_len_ = (cooldown_len_ < 128) ? (cooldown_len_ * 2) : 128;
                consec_zero_ = 0;
                win_prop_ = 0;
                win_acc_ = 0;
                win_n_ = 0;
                return;
            }
        } else {
            consec_zero_ = 0;
            if (accepted * 2 >= proposed || accepted >= 4) {
                cooldown_len_ = 16;
            }
        }
        win_prop_ += proposed;
        win_acc_ += (accepted > 0 ? accepted : 0);
        ++win_n_;
        if (win_n_ >= 6) {
            if (win_prop_ > 0 && win_acc_ * 4 < win_prop_ && win_acc_ < 12) {
                cooldown_rounds_ = cooldown_len_;
                cooldown_len_ = (cooldown_len_ < 128) ? (cooldown_len_ * 2) : 128;
            }
            win_prop_ = 0;
            win_acc_ = 0;
            win_n_ = 0;
        }
    }

    /// Committed proposal over `hist[prompt_len .. committed_len)`.
    /// Updates incremental scan state and ticks miss-cooldown when silenced.
    int propose(const std::vector<int32_t>& hist, size_t prompt_len, size_t committed_len,
                const ShadowCodec* codec, int max_k, int32_t* out, int& src_out, int& match_out) {
        src_out = 0;
        match_out = 0;
        if (max_k <= 0 || out == nullptr) return 0;
        const size_t end_len = committed_len < hist.size() ? committed_len : hist.size();
        const size_t base_pos = prompt_len < end_len ? prompt_len : end_len;
        if (end_len <= base_pos + 3) return 0;

        sync_scan(hist, base_pos, end_len, codec);
        if (cooldown_rounds_ > 0) {
            --cooldown_rounds_;
            return 0;
        }
        const bool has_nums = (reply_num_tokens_ >= 2 && end_len <= last_num_pos_ + 240);
        const bool has_struct = (reply_struct_tokens_ >= 4 && end_len <= last_struct_pos_ + 240);
        if (!has_nums && !has_struct) return 0;

        if (has_nums) ensure_digits_from_pieces(codec, digits_);
        return propose_core(hist, base_pos, end_len, codec, digits_, max_k, out, src_out, match_out);
    }

    /// Stateless/read-only speculative tail proposal over `hist[prompt_len .. hist.size())`
    /// where `hist[committed_len .. hist.size())` are unverified draft tokens.
    /// Never mutates committed scan state, digit cache, or miss-cooldown counters.
    int propose_on_tail(const std::vector<int32_t>& hist, size_t prompt_len, size_t committed_len,
                        const ShadowCodec* codec, int max_k, int32_t* out, int& src_out, int& match_out) const {
        src_out = 0;
        match_out = 0;
        if (max_k <= 0 || out == nullptr || cooldown_rounds_ > 0) return 0;
        const size_t end_len = hist.size();
        const size_t base_pos = prompt_len < end_len ? prompt_len : end_len;
        if (end_len <= base_pos + 3) return 0;

        DigitTable local_digits = digits_;
        int local_nums = reply_num_tokens_;
        int local_struct = reply_struct_tokens_;
        size_t local_last_num = last_num_pos_;
        size_t local_last_struct = last_struct_pos_;
        const size_t start_scan = (scanned_to_ >= base_pos && scanned_to_ <= committed_len) ? scanned_to_ : base_pos;
        if (start_scan < end_len) {
            const size_t scan_lo = (end_len - start_scan > kTailWindowTokens) ? (end_len - kTailWindowTokens) : start_scan;
            if (scan_lo > start_scan) {
                local_nums = 0;
                local_struct = 0;
            }
            for (size_t i = scan_lo; i < end_len; ++i) {
                bool is_s = false;
                if (scan_one_token(hist[i], codec, local_digits, is_s)) {
                    ++local_nums;
                    local_last_num = i;
                }
                if (is_s) {
                    ++local_struct;
                    local_last_struct = i;
                }
            }
        }
        const bool has_nums = (local_nums >= 2 && end_len <= local_last_num + 240);
        const bool has_struct = (local_struct >= 4 && end_len <= local_last_struct + 240);
        if (!has_nums && !has_struct) return 0;

        if (has_nums) ensure_digits_from_pieces(codec, local_digits);
        return propose_core(hist, base_pos, end_len, codec, local_digits, max_k, out, src_out, match_out);
    }

private:
    struct DigitTable {
        std::array<int32_t, 10> ids = {-1, -1, -1, -1, -1, -1, -1, -1, -1, -1};
        bool single_digit_split = false;
        bool explicit_table = false;
        bool codec_probed = false;
        int explicit_digit0 = -1;

        bool all_known() const {
            for (int d = 0; d < 10; ++d) {
                if (ids[(size_t) d] < 0) return false;
            }
            return true;
        }

        int lookup_single_digit(int32_t tok) const {
            if (explicit_digit0 >= 0) {
                if (tok >= explicit_digit0 && tok < explicit_digit0 + 10) return (int) (tok - explicit_digit0);
                return -1;
            }
            for (int d = 0; d < 10; ++d) {
                if (ids[(size_t) d] == tok) return d;
            }
            return -1;
        }
    };

    struct Unit {
        bool is_num = false;
        int32_t tok = -1;
        uint32_t tok_pos = 0;
        uint16_t tok_len = 1;
        int64_t val = 0;
        uint8_t width = 0;
        bool leading_zero = false;
    };

    enum class SlotKind : uint8_t {
        Literal = 0,
        NumConst = 1,
        NumAdvance = 2,
        DecimalAdvance = 3,
        DecimalSkip = 4,
        CyclicLit = 5,
        CyclicNum = 6,
        Wildcard = 7
    };

    struct SlotPlan {
        SlotKind kind = SlotKind::Literal;
        size_t sample_unit = 0;       // index into `units` for literal / const copying
        size_t dot_sample_unit = 0;   // index into `units` for DecimalAdvance '.' token
        int64_t cur_val = 0;          // current value (or scaled integer for DecimalAdvance)
        int64_t delta = 0;            // per-record increment (or scaled increment for DecimalAdvance)
        uint8_t pad_width = 0;        // integer zero-pad width
        uint8_t frac_digits = 0;      // fixed fractional width for DecimalAdvance (1..6)
        uint8_t cycle_len = 0;        // cycle period (2..4) for CyclicLit / CyclicNum
        std::array<size_t, kMaxCycleLen> cycle_units = {};
    };

    struct CandidatePlan {
        bool valid = false;
        int period = 0;
        int gap = 0;
        int matched_literals = 0;
        int n_advancing = 0;
        int n_cyclic = 0;
        int wildcards = 0;
        int confirmed_periods = 0;
        int score = -1;
        std::string tail_rem_digits;
        std::vector<SlotPlan> slots;
    };

    static bool is_ascii_digits(const char* data, size_t len) {
        if (data == nullptr || len == 0 || len > (size_t) kMaxDigits) return false;
        for (size_t i = 0; i < len; ++i) {
            if (data[i] < '0' || data[i] > '9') return false;
        }
        return true;
    }

    static bool is_struct_piece(const char* data, size_t len) {
        if (data == nullptr || len == 0) return false;
        for (size_t i = 0; i < len; ++i) {
            const char c = data[i];
            if (c == '{' || c == '}' || c == '|' || c == '\t') return true;
            if (c == ':' && i > 0 && data[i - 1] == '"') return true;
        }
        return false;
    }

    static bool is_sep_piece(const char* data, size_t len) {
        if (data == nullptr || len == 0) return false;
        for (size_t i = 0; i < len; ++i) {
            const char c = data[i];
            if (c == ',' || c == '\n' || c == '\r' || c == '{' || c == '}' ||
                c == '|' || c == '\t' || c == ';') {
                return true;
            }
        }
        return false;
    }

    static bool tok_has_sep_char(int32_t tok, const ShadowCodec* codec) {
        if (codec == nullptr) return true;
        const char* data = nullptr;
        size_t len = 0;
        if (codec->piece != nullptr && codec->piece(codec->ctx, tok, &data, &len)) {
            return is_sep_piece(data, len);
        }
        if (codec->decode != nullptr) {
            std::string tmp;
            if (codec->decode(codec->ctx, &tok, 1, tmp)) return is_sep_piece(tmp.data(), tmp.size());
        }
        return true;
    }
    static bool tok_is_dot(int32_t tok, const ShadowCodec* codec) {
        if (codec == nullptr) return false;
        const char* data = nullptr;
        size_t len = 0;
        if (codec->piece != nullptr && codec->piece(codec->ctx, tok, &data, &len)) {
            return len == 1 && data[0] == '.';
        }
        if (codec->decode != nullptr) {
            std::string tmp;
            if (codec->decode(codec->ctx, &tok, 1, tmp)) return tmp.size() == 1 && tmp[0] == '.';
        }
        return false;
    }

    static bool scan_one_token(int32_t tok, const ShadowCodec* codec, DigitTable& dt, bool& is_struct_out) {
        is_struct_out = false;
        if (dt.lookup_single_digit(tok) >= 0) return true;
        if (codec == nullptr) return false;
        const char* data = nullptr;
        size_t len = 0;
        if (codec->piece != nullptr && codec->piece(codec->ctx, tok, &data, &len)) {
            if (is_ascii_digits(data, len)) {
                if (len == 1 && !dt.explicit_table) {
                    dt.ids[(size_t) (data[0] - '0')] = tok;
                }
                return true;
            }
            if (is_struct_piece(data, len)) is_struct_out = true;
            return false;
        }
        if (codec->decode != nullptr) {
            std::string tmp;
            if (codec->decode(codec->ctx, &tok, 1, tmp)) {
                if (is_ascii_digits(tmp.data(), tmp.size())) {
                    if (tmp.size() == 1 && !dt.explicit_table) {
                        dt.ids[(size_t) (tmp[0] - '0')] = tok;
                    }
                    return true;
                }
                if (is_struct_piece(tmp.data(), tmp.size())) is_struct_out = true;
            }
        }
        return false;
    }

    void sync_scan(const std::vector<int32_t>& hist, size_t base_pos, size_t end_len, const ShadowCodec* codec) {
        if (scanned_to_ < base_pos || scanned_to_ > end_len) {
            scanned_to_ = base_pos;
            reply_num_tokens_ = 0;
            reply_struct_tokens_ = 0;
            last_num_pos_ = base_pos;
            last_struct_pos_ = base_pos;
        }
        while (scanned_to_ < end_len) {
            bool is_s = false;
            if (scan_one_token(hist[scanned_to_], codec, digits_, is_s)) {
                ++reply_num_tokens_;
                last_num_pos_ = scanned_to_;
            }
            if (is_s) {
                ++reply_struct_tokens_;
                last_struct_pos_ = scanned_to_;
            }
            ++scanned_to_;
        }
    }

    /// Zero-alloc fast-path digit completion using codec->piece only (zero decode/encode calls).
    static void ensure_digits_from_pieces(const ShadowCodec* codec, DigitTable& dt) {
        if (codec == nullptr || dt.all_known() || codec->piece == nullptr) return;
        int obs_d = -1;
        for (int d = 0; d < 10; ++d) {
            if (dt.ids[(size_t) d] >= 0) { obs_d = d; break; }
        }
        if (obs_d >= 0 && dt.ids[(size_t) obs_d] >= obs_d) {
            const int32_t base = dt.ids[(size_t) obs_d] - obs_d;
            bool contig = true;
            for (int d = 0; d < 10; ++d) {
                const char* p = nullptr;
                size_t l = 0;
                if (!codec->piece(codec->ctx, base + d, &p, &l) || l != 1 || p[0] != (char) ('0' + d)) {
                    contig = false;
                    break;
                }
            }
            if (contig) {
                for (int d = 0; d < 10; ++d) dt.ids[(size_t) d] = base + d;
            }
        }
    }

    /// Full codec digit probe (encode/decode): called ONLY after a repeating record candidate is confirmed.
    static void ensure_digits_encode(const ShadowCodec* codec, DigitTable& dt) {
        if (codec == nullptr || dt.codec_probed) return;
        dt.codec_probed = true;
        ensure_digits_from_pieces(codec, dt);

        if (codec->encode != nullptr) {
            std::vector<int32_t> toks;
            if (codec->encode(codec->ctx, "0123456789", 10, toks) && toks.size() == 10) {
                bool ok = true;
                for (int d = 0; d < 10 && ok; ++d) {
                    if (toks[(size_t) d] < 0) { ok = false; break; }
                    if (codec->decode != nullptr) {
                        std::string dec;
                        if (!codec->decode(codec->ctx, &toks[(size_t) d], 1, dec) ||
                            dec.size() != 1 || dec[0] != (char) ('0' + d)) {
                            ok = false;
                        }
                    }
                }
                if (ok) {
                    for (int d = 0; d < 10; ++d) dt.ids[(size_t) d] = toks[(size_t) d];
                    dt.single_digit_split = true;
                    return;
                }
            }
            dt.single_digit_split = false;
            if (!dt.all_known()) {
                for (int d = 0; d < 10; ++d) {
                    if (dt.ids[(size_t) d] >= 0) continue;
                    const char ch = (char) ('0' + d);
                    toks.clear();
                    if (codec->encode(codec->ctx, &ch, 1, toks) && toks.size() == 1 && toks[0] >= 0) {
                        bool ok = true;
                        if (codec->decode != nullptr) {
                            std::string dec;
                            ok = codec->decode(codec->ctx, &toks[0], 1, dec) && dec.size() == 1 && dec[0] == ch;
                        }
                        if (ok) dt.ids[(size_t) d] = toks[0];
                    }
                }
            }
        } else if (dt.all_known()) {
            dt.single_digit_split = true;
        }
    }

    static bool parse_tok_digits(int32_t tok, const ShadowCodec* codec, const DigitTable& dt,
                                 int64_t& val_out, uint8_t& w_out, bool& first_zero_out) {
        const int d = dt.lookup_single_digit(tok);
        if (d >= 0) {
            val_out = d;
            w_out = 1;
            first_zero_out = (d == 0);
            return true;
        }
        if (codec == nullptr) return false;
        const char* data = nullptr;
        size_t len = 0;
        std::string dec_buf;
        if (codec->piece != nullptr && codec->piece(codec->ctx, tok, &data, &len)) {
            if (!is_ascii_digits(data, len)) return false;
        } else if (codec->decode != nullptr && codec->decode(codec->ctx, &tok, 1, dec_buf)) {
            if (!is_ascii_digits(dec_buf.data(), dec_buf.size())) return false;
            data = dec_buf.data();
            len = dec_buf.size();
        } else {
            return false;
        }
        int64_t v = 0;
        for (size_t i = 0; i < len; ++i) v = v * 10 + (data[i] - '0');
        val_out = v;
        w_out = (uint8_t) len;
        first_zero_out = (data[0] == '0');
        return true;
    }

    static int64_t pow10_u8(uint8_t n) {
        int64_t r = 1;
        for (uint8_t i = 0; i < n; ++i) r *= 10;
        return r;
    }

    static std::string format_num(int64_t val, uint8_t pad_width) {
        std::string s = std::to_string(val);
        if (pad_width > (uint8_t) s.size()) {
            s.insert(s.begin(), (size_t) (pad_width - (uint8_t) s.size()), '0');
        }
        return s;
    }

    static uint8_t infer_pad_width(const uint8_t* widths, const bool* lzs, int m) {
        if (m < 2) return 0;
        const int check = (m < 4) ? m : 4;
        const uint8_t w0 = widths[m - 1];
        if (w0 < 2) return 0;
        bool any_lz = false;
        for (int i = m - check; i < m; ++i) {
            if (widths[i] != w0) return 0;
            if (lzs[i]) any_lz = true;
        }
        return any_lz ? w0 : 0;
    }

    static void build_units(const std::vector<int32_t>& hist, size_t base_pos, size_t end_len,
                            const ShadowCodec* codec, const DigitTable& dt, std::vector<Unit>& units) {
        units.clear();
        size_t lo = (end_len - base_pos > kTailWindowTokens) ? (end_len - kTailWindowTokens) : base_pos;
        if (lo > base_pos) {
            int64_t tv = 0;
            uint8_t tw = 0;
            bool tz = false;
            if (parse_tok_digits(hist[lo - 1], codec, dt, tv, tw, tz)) {
                while (lo < end_len && parse_tok_digits(hist[lo], codec, dt, tv, tw, tz)) ++lo;
            }
        }
        units.reserve(end_len - lo);
        for (size_t i = lo; i < end_len;) {
            int64_t v0 = 0;
            uint8_t w0 = 0;
            bool z0 = false;
            if (!parse_tok_digits(hist[i], codec, dt, v0, w0, z0)) {
                Unit u;
                u.is_num = false;
                u.tok = hist[i];
                u.tok_pos = (uint32_t) i;
                u.tok_len = 1;
                units.push_back(u);
                ++i;
                continue;
            }
            size_t j = i + 1;
            int64_t acc = v0;
            uint8_t tot_w = w0;
            bool overflow = false;
            while (j < end_len) {
                int64_t vj = 0;
                uint8_t wj = 0;
                bool zj = false;
                if (!parse_tok_digits(hist[j], codec, dt, vj, wj, zj)) break;
                if ((int) tot_w + (int) wj > kMaxDigits) {
                    overflow = true;
                    while (j < end_len && parse_tok_digits(hist[j], codec, dt, vj, wj, zj)) ++j;
                    break;
                }
                acc *= pow10_u8(wj);
                acc += vj;
                tot_w = (uint8_t) (tot_w + wj);
                ++j;
            }
            if (overflow) {
                for (size_t k = i; k < j; ++k) {
                    Unit u;
                    u.is_num = false;
                    u.tok = hist[k];
                    u.tok_pos = (uint32_t) k;
                    u.tok_len = 1;
                    units.push_back(u);
                }
            } else {
                Unit u;
                u.is_num = true;
                u.tok = -1;
                u.tok_pos = (uint32_t) i;
                u.tok_len = (uint16_t) (j - i);
                u.val = acc;
                u.width = tot_w;
                u.leading_zero = (tot_w >= 2 && z0);
                units.push_back(u);
            }
            i = j;
        }
    }

    static bool units_compat(const Unit& a, const Unit& b) {
        if (a.is_num && b.is_num) return true;
        return !a.is_num && !b.is_num && a.tok == b.tok;
    }

    static bool fit_numeric_series(const int64_t* vals, const uint8_t* widths, const bool* lzs, int m,
                                   bool allow_2rec_unit, SlotKind& kind_out, int64_t& delta_out,
                                   uint8_t& pad_out) {
        if (m < 2) return false;
        const int64_t d_last = vals[m - 1] - vals[m - 2];
        const uint8_t pw = infer_pad_width(widths, lzs, m);

        if (d_last == 0) {
            const int check = (m < 3) ? m : 3;
            for (int i = m - check; i < m - 1; ++i) {
                if (vals[i] != vals[m - 1]) return false;
            }
            kind_out = SlotKind::NumConst;
            delta_out = 0;
            pad_out = pw;
            return true;
        }
        if (d_last > kMaxCounterDelta || d_last < -kMaxCounterDelta) return false;

        if (d_last == 1) {
            if (m >= 3) {
                if (vals[m - 2] - vals[m - 3] != 1) return false;
                kind_out = SlotKind::NumAdvance;
                delta_out = 1;
                pad_out = pw;
                return true;
            }
            if (allow_2rec_unit) {
                kind_out = SlotKind::NumAdvance;
                delta_out = 1;
                pad_out = pw;
                return true;
            }
            return false;
        }

        // General arithmetic stride (|delta| > 1 or delta < 0): require >= 3 samples (2 identical steps).
        if (m >= 3 && (vals[m - 2] - vals[m - 3] == d_last)) {
            kind_out = SlotKind::NumAdvance;
            delta_out = d_last;
            pad_out = pw;
            return true;
        }
        return false;
    }

    static bool fit_cyclic_lit(const std::vector<Unit>& units, const size_t* uidx, int m,
                               uint8_t& cycle_len_out, std::array<size_t, kMaxCycleLen>& cyc_out) {
        if (m < 4) return false;
        for (int i = 0; i < m; ++i) {
            if (units[uidx[i]].is_num) return false;
        }
        for (int C = 2; C <= kMaxCycleLen; ++C) {
            if (m < C + 2) continue;
            bool ok = true;
            for (int i = C; i < m; ++i) {
                if (units[uidx[i]].tok != units[uidx[i - C]].tok) { ok = false; break; }
            }
            if (!ok) continue;
            bool has_distinct = false;
            const int32_t t0 = units[uidx[m - C]].tok;
            for (int j = 1; j < C; ++j) {
                if (units[uidx[m - C + j]].tok != t0) { has_distinct = true; break; }
            }
            if (!has_distinct) continue;
            cycle_len_out = (uint8_t) C;
            for (int j = 0; j < C; ++j) cyc_out[(size_t) j] = uidx[m - C + j];
            return true;
        }
        return false;
    }

    static bool fit_cyclic_num(const std::vector<Unit>& units, const size_t* uidx, int m,
                               uint8_t& cycle_len_out, std::array<size_t, kMaxCycleLen>& cyc_out) {
        if (m < 4) return false;
        for (int i = 0; i < m; ++i) {
            if (!units[uidx[i]].is_num) return false;
        }
        for (int C = 2; C <= kMaxCycleLen; ++C) {
            if (m < C + 2) continue;
            bool ok = true;
            for (int i = C; i < m; ++i) {
                const Unit& a = units[uidx[i]];
                const Unit& b = units[uidx[i - C]];
                if (a.val != b.val || a.width != b.width || a.leading_zero != b.leading_zero) {
                    ok = false;
                    break;
                }
            }
            if (!ok) continue;
            bool has_distinct = false;
            const Unit& u0 = units[uidx[m - C]];
            for (int j = 1; j < C; ++j) {
                const Unit& uj = units[uidx[m - C + j]];
                if (uj.val != u0.val || uj.width != u0.width || uj.leading_zero != u0.leading_zero) {
                    has_distinct = true;
                    break;
                }
            }
            if (!has_distinct) continue;
            cycle_len_out = (uint8_t) C;
            for (int j = 0; j < C; ++j) cyc_out[(size_t) j] = uidx[m - C + j];
            return true;
        }
        return false;
    }

    static CandidatePlan evaluate_period(const std::vector<Unit>& units, int P, const ShadowCodec* codec) {
        CandidatePlan plan;
        const int U = (int) units.size();
        if (P < 2 || P > kMaxPeriodUnits || U < P + 2) return plan;

        // Fast anchor check: last unit must align at lag P (or 2*P/3*P/4*P for cyclic enum ending).
        bool tail_anchor = units_compat(units[(size_t) (U - 1)], units[(size_t) (U - 1 - P)]);
        for (int C = 2; C <= kMaxCycleLen && !tail_anchor; ++C) {
            if (U - 1 >= C * P && units_compat(units[(size_t) (U - 1)], units[(size_t) (U - 1 - C * P)])) {
                tail_anchor = true;
            }
        }
        if (!tail_anchor) return plan;

        int gap = 0;
        int mismatches = 0;
        int matched_lit = 0;
        int matched_num = 0;
        std::vector<uint8_t> raw_kind((size_t) P, 0); // 0=lit, 1=num, 2=mismatch/cyclic_cand

        // Walk backwards s = P-1 .. 0 comparing cur_idx(s) = U-P+s with prev_idx(s) = U-2*P+s.
        for (int s = P - 1; s >= 0; --s) {
            const int ci = U - P + s;
            const int pi = ci - P;
            if (pi < 0) {
                if (s + 1 > kMaxSepGap || mismatches > 0) return plan;
                for (int g = 0; g <= s; ++g) {
                    if (units[(size_t) (U - P + g)].is_num) return plan;
                    raw_kind[(size_t) g] = 0;
                }
                gap = s + 1;
                break;
            }
            const Unit& cu = units[(size_t) ci];
            const Unit& pu = units[(size_t) pi];
            if (!cu.is_num && !pu.is_num && cu.tok == pu.tok) {
                raw_kind[(size_t) s] = 0;
                ++matched_lit;
            } else if (cu.is_num && pu.is_num) {
                raw_kind[(size_t) s] = 1;
                ++matched_num;
            } else {
                // Check if this slot repeats at lag 2*P..4*P (cyclic literal) before assuming separator gap.
                bool cyclic_hint = false;
                if (!cu.is_num && !pu.is_num) {
                    for (int C = 2; C <= kMaxCycleLen; ++C) {
                        const int piC = ci - C * P;
                        if (piC >= 0 && !units[(size_t) piC].is_num && units[(size_t) piC].tok == cu.tok) {
                            cyclic_hint = true;
                            break;
                        }
                    }
                }
                bool is_sep_prefix = (!cyclic_hint && s + 1 <= kMaxSepGap && mismatches == 0);
                // Reject rotated interior wildcards (e.g. "int a = 1;\n  int b = 2;\n  int" where
                // the token immediately before s=0 matches across both records).
                if (is_sep_prefix && U - 2 * P - 1 >= 0 &&
                    units_compat(units[(size_t) (U - P - 1)], units[(size_t) (U - 2 * P - 1)])) {
                    is_sep_prefix = false;
                }
                if (is_sep_prefix) {
                    bool any_sep_char = (codec == nullptr);
                    for (int g = 0; g <= s; ++g) {
                        const int gci = U - P + g;
                        const int gpi = gci - P;
                        if (units[(size_t) gci].is_num) { is_sep_prefix = false; break; }
                        if (gpi >= 0 && units_compat(units[(size_t) gci], units[(size_t) gpi])) {
                            is_sep_prefix = false;
                            break;
                        }
                        if (!any_sep_char && tok_has_sep_char(units[(size_t) gci].tok, codec)) {
                            any_sep_char = true;
                        }
                    }
                    if (!any_sep_char) is_sep_prefix = false;
                }
                if (is_sep_prefix) {
                    for (int g = 0; g <= s; ++g) raw_kind[(size_t) g] = 0;
                    gap = s + 1;
                    break;
                }
                if (mismatches >= kMaxMismatchScan) return plan;
                if (s == P - 1 && !cyclic_hint) return plan;
                raw_kind[(size_t) s] = 2;
                ++mismatches;
            }
        }

        const int body_len = P - gap;
        if (matched_lit < 1 || body_len < 2) return plan;
        if (matched_num == 0 && mismatches == 0) return plan;
        if (gap > 0) {
            if (mismatches > 0 || body_len < 4 || body_len < 2 * gap || matched_lit < 4) return plan;
        }

        // Count additional earlier aligned periods k = 2 .. kMaxPeriodsBack-1, permitting the earliest
        // record (R0) to differ only in a <=kMaxSepGap literal array-opener prefix (e.g. "[" vs ",").
        int period_start[kMaxPeriodsBack];
        for (int k = 0; k < kMaxPeriodsBack; ++k) period_start[k] = P;
        period_start[0] = gap;
        period_start[1] = gap;
        int max_k_aligned = 1;

        for (int k = 2; k < kMaxPeriodsBack; ++k) {
            int first_ok = P;
            int first_in = P;
            int last_bad = -1;
            for (int s = gap; s < P; ++s) {
                const int idx = U - (k + 1) * P + s;
                if (idx < 0) continue;
                if (first_in == P) first_in = s;
                const Unit& u = units[(size_t) idx];
                const Unit& cu = units[(size_t) (U - P + s)];
                bool slot_ok = true;
                if (raw_kind[(size_t) s] == 0) {
                    slot_ok = (!u.is_num && u.tok == cu.tok);
                } else if (raw_kind[(size_t) s] == 1) {
                    slot_ok = u.is_num;
                }
                if (!slot_ok) last_bad = s;
                else if (first_ok == P) first_ok = s;
            }
            if (first_in == P) break;
            if (last_bad < 0) {
                period_start[k] = first_in;
                max_k_aligned = k;
            } else {
                const int sep_k = last_bad + 1;
                const int min_rem = (first_in > gap) ? 2 : 4;
                if (sep_k - first_in <= kMaxSepGap && P - sep_k >= min_rem) {
                    bool lit_sep = true;
                    for (int g = first_in; g < sep_k; ++g) {
                        if (raw_kind[(size_t) g] != 0) { lit_sep = false; break; }
                    }
                    if (lit_sep) {
                        period_start[k] = sep_k;
                        max_k_aligned = k;
                    }
                }
                break;
            }
        }

        const bool rich_2rec = (mismatches == 0 && matched_lit >= 4 && body_len >= 5);
        std::vector<SlotPlan> slots((size_t) P);
        std::vector<bool> consumed((size_t) P, false);
        int n_advancing = 0;
        int n_cyclic = 0;
        int n_confirmed3 = 0;
        int wildcards = 0;
        std::string tail_rem;

        // 1) Classify mismatch/cyclic literal slots first so confirmed cyclic enums never count as wildcards.
        for (int s = 0; s < P; ++s) {
            const int ci = U - P + s;
            slots[(size_t) s].sample_unit = (size_t) ci;
            if (s < gap || raw_kind[(size_t) s] == 0) {
                slots[(size_t) s].kind = SlotKind::Literal;
                consumed[(size_t) s] = true;
                continue;
            }
            if (raw_kind[(size_t) s] == 2) {
                size_t uidx[kMaxPeriodsBack];
                int m = 0;
                for (int k = max_k_aligned; k >= 0; --k) {
                    if (s < period_start[k]) continue;
                    const int idx = U - (k + 1) * P + s;
                    if (idx < 0) continue;
                    uidx[m++] = (size_t) idx;
                }
                uint8_t clen = 0;
                std::array<size_t, kMaxCycleLen> cyc = {};
                if (fit_cyclic_lit(units, uidx, m, clen, cyc)) {
                    slots[(size_t) s].kind = SlotKind::CyclicLit;
                    slots[(size_t) s].cycle_len = clen;
                    slots[(size_t) s].cycle_units = cyc;
                    ++n_cyclic;
                } else {
                    if (s == P - 1) return plan;
                    slots[(size_t) s].kind = SlotKind::Wildcard;
                    ++wildcards;
                }
                consumed[(size_t) s] = true;
            }
        }

        // 2) Detect fixed-precision decimal progressions across aligned (NUM, '.', NUM) triples.
        for (int s = gap; s + 2 < P; ++s) {
            if (consumed[(size_t) s] || consumed[(size_t) (s + 2)]) continue;
            if (raw_kind[(size_t) s] != 1 || raw_kind[(size_t) (s + 1)] != 0 || raw_kind[(size_t) (s + 2)] != 1) {
                continue;
            }
            const int32_t dot_tok = units[(size_t) (U - P + s + 1)].tok;
            // Exclude IP addresses (192.0.2.1) and semver (1.2.3) where the same separator repeats adjacent.
            if (s > gap && raw_kind[(size_t) (s - 1)] == 0 && units[(size_t) (U - P + s - 1)].tok == dot_tok) continue;
            if (s + 3 < P && raw_kind[(size_t) (s + 3)] == 0 && units[(size_t) (U - P + s + 3)].tok == dot_tok) continue;

            const bool confirmed_dot = tok_is_dot(dot_tok, codec);
            int64_t ivals[kMaxPeriodsBack], fvals[kMaxPeriodsBack], svals[kMaxPeriodsBack];
            uint8_t iws[kMaxPeriodsBack], fws[kMaxPeriodsBack];
            bool ilzs[kMaxPeriodsBack], flzs[kMaxPeriodsBack];
            int m = 0;
            for (int k = max_k_aligned; k >= 0; --k) {
                if (s < period_start[k]) continue;
                const int i_idx = U - (k + 1) * P + s;
                const int f_idx = i_idx + 2;
                if (i_idx < 0) continue;
                const Unit& ui = units[(size_t) i_idx];
                const Unit& uf = units[(size_t) f_idx];
                ivals[m] = ui.val;
                iws[m] = ui.width;
                ilzs[m] = ui.leading_zero;
                fvals[m] = uf.val;
                fws[m] = uf.width;
                flzs[m] = uf.leading_zero;
                ++m;
            }
            if (m < 3) continue;

            // Check if all m samples share identical fractional width F in [1..6].
            auto try_decimal = [&](int count, bool partial_tail) -> bool {
                if (count < 3) return false;
                const uint8_t F = fws[count - 1];
                if (F < 1 || F > 6) return false;
                for (int i = 0; i < count; ++i) {
                    if (fws[i] != F) return false;
                }
                const int64_t scale = pow10_u8(F);
                for (int i = 0; i < count; ++i) {
                    if (ivals[i] > kMaxCounterVal / scale) return false;
                    svals[i] = ivals[i] * scale + fvals[i];
                }
                const int64_t sd = svals[count - 1] - svals[count - 2];
                if (sd == 0 || sd > kMaxCounterDelta || sd < -kMaxCounterDelta) return false;
                if (svals[count - 2] - svals[count - 3] != sd) return false;

                // Without ShadowCodec confirming '.', require carry/wrap evidence (independent integer fit fails)
                // so CSV columns like "0,10 / 0,20 / 0,30" are never misclassified as decimals.
                if (!confirmed_dot) {
                    SlotKind tk1, tk2;
                    int64_t td1, td2;
                    uint8_t tp1, tp2;
                    const bool sep_ok = fit_numeric_series(ivals, iws, ilzs, count, false, tk1, td1, tp1) &&
                                        fit_numeric_series(fvals, fws, flzs, count, false, tk2, td2, tp2);
                    if (sep_ok) return false;
                }

                int64_t cur_scaled = svals[count - 1];
                if (partial_tail) {
                    const int64_t pred_s = svals[count - 1] + sd;
                    if (pred_s < 0 || pred_s > kMaxCounterVal) return false;
                    if (pred_s / scale != ivals[count]) return false;
                    const std::string pred_f = format_num(pred_s % scale, F);
                    const std::string have_f = format_num(fvals[count], fws[count]);
                    if (have_f.size() >= pred_f.size() || pred_f.compare(0, have_f.size(), have_f) != 0) {
                        return false;
                    }
                    tail_rem = pred_f.substr(have_f.size());
                    cur_scaled = pred_s;
                }

                slots[(size_t) s].kind = SlotKind::DecimalAdvance;
                slots[(size_t) s].cur_val = cur_scaled;
                slots[(size_t) s].delta = sd;
                slots[(size_t) s].frac_digits = F;
                slots[(size_t) s].pad_width = infer_pad_width(iws, ilzs, count);
                slots[(size_t) s].dot_sample_unit = (size_t) (U - P + s + 1);
                slots[(size_t) (s + 1)].kind = SlotKind::DecimalSkip;
                slots[(size_t) (s + 2)].kind = SlotKind::DecimalSkip;
                consumed[(size_t) s] = true;
                consumed[(size_t) (s + 1)] = true;
                consumed[(size_t) (s + 2)] = true;
                ++n_advancing;
                ++n_confirmed3;
                return true;
            };

            if (!try_decimal(m, false) && (s + 2 == P - 1) && m >= 4) {
                (void) try_decimal(m - 1, true);
            }
        }

        // 3) Classify all remaining numeric slots (constant, arithmetic advance, cyclic num, or partial tail).
        for (int s = gap; s < P; ++s) {
            if (consumed[(size_t) s]) continue;
            if (raw_kind[(size_t) s] != 1) continue;

            int64_t vals[kMaxPeriodsBack];
            uint8_t widths[kMaxPeriodsBack];
            bool lzs[kMaxPeriodsBack];
            size_t uidx[kMaxPeriodsBack];
            int m = 0;
            for (int k = max_k_aligned; k >= 0; --k) {
                if (s < period_start[k]) continue;
                const int idx = U - (k + 1) * P + s;
                if (idx < 0) continue;
                const Unit& u = units[(size_t) idx];
                vals[m] = u.val;
                widths[m] = u.width;
                lzs[m] = u.leading_zero;
                uidx[m] = (size_t) idx;
                ++m;
            }

            const bool pad_2rec = (wildcards == 0 && matched_lit >= 3 && infer_pad_width(widths, lzs, m) >= 2);
            const bool allow_2rec_unit = (rich_2rec || pad_2rec) && (P >= 4);

            SlotKind sk = SlotKind::Wildcard;
            int64_t delta = 0;
            uint8_t pw = 0;
            if (fit_numeric_series(vals, widths, lzs, m, allow_2rec_unit, sk, delta, pw)) {
                slots[(size_t) s].kind = sk;
                slots[(size_t) s].cur_val = vals[m - 1];
                slots[(size_t) s].delta = delta;
                slots[(size_t) s].pad_width = pw;
                if (sk == SlotKind::NumAdvance) {
                    ++n_advancing;
                    if (m >= 3) ++n_confirmed3;
                }
                continue;
            }

            uint8_t clen = 0;
            std::array<size_t, kMaxCycleLen> cyc = {};
            if (fit_cyclic_num(units, uidx, m, clen, cyc)) {
                slots[(size_t) s].kind = SlotKind::CyclicNum;
                slots[(size_t) s].cycle_len = clen;
                slots[(size_t) s].cycle_units = cyc;
                ++n_cyclic;
                continue;
            }

            // Partial trailing digit prefix at s == P-1 (e.g. "1" -> "10" or "0" -> "03").
            if (s == P - 1 && m >= 3) {
                const bool allow_2rec_partial = (rich_2rec || (wildcards == 0 && matched_lit >= 3 &&
                                                               infer_pad_width(widths, lzs, m - 1) >= 2));
                SlotKind psk = SlotKind::Wildcard;
                int64_t pdelta = 0;
                uint8_t ppw = 0;
                if (fit_numeric_series(vals, widths, lzs, m - 1, allow_2rec_partial, psk, pdelta, ppw)) {
                    const int64_t pred = vals[m - 2] + pdelta;
                    if (pred >= 0 && pred <= kMaxCounterVal) {
                        const std::string pred_str = format_num(pred, ppw);
                        const std::string have_str = format_num(vals[m - 1], widths[m - 1]);
                        if (have_str.size() < pred_str.size() &&
                            pred_str.compare(0, have_str.size(), have_str) == 0) {
                            tail_rem = pred_str.substr(have_str.size());
                            slots[(size_t) s].kind = psk;
                            slots[(size_t) s].cur_val = pred;
                            slots[(size_t) s].delta = pdelta;
                            slots[(size_t) s].pad_width = ppw;
                            if (psk == SlotKind::NumAdvance) {
                                ++n_advancing;
                                if (m - 1 >= 3) ++n_confirmed3;
                            }
                            continue;
                        }
                    }
                }
                return plan;
            }

            if (s == P - 1 || wildcards >= 2 || gap > 0) return plan;
            slots[(size_t) s].kind = SlotKind::Wildcard;
            ++wildcards;
        }

        // Strict final safety gates (zero false positives on prose/code).
        if (wildcards > 2) return plan;
        if (wildcards > 0) {
            if (gap > 0 || matched_lit < 8 || (body_len - wildcards) * 100 < body_len * 85) return plan;
        }
        const bool cyclic_only_ok = (n_cyclic >= 1 && wildcards == 0 && matched_lit >= 4 && max_k_aligned + 1 >= 4);
        if (n_advancing < 1 && !cyclic_only_ok) return plan;
        if (P <= 4 && (wildcards > 0 || gap > 0 || n_confirmed3 < 1)) return plan;
        if (tail_rem.empty() && slots[0].kind == SlotKind::Wildcard) return plan;

        plan.valid = true;
        plan.period = P;
        plan.gap = gap;
        plan.matched_literals = matched_lit;
        plan.n_advancing = n_advancing;
        plan.n_cyclic = n_cyclic;
        plan.wildcards = wildcards;
        plan.confirmed_periods = max_k_aligned + 1;
        plan.tail_rem_digits = std::move(tail_rem);
        plan.slots = std::move(slots);
        plan.score = (wildcards == 0 ? 100000 : 0) +
                     plan.confirmed_periods * 1000 +
                     matched_lit * 20 +
                     n_advancing * 60 +
                     n_cyclic * 40 -
                     gap * 30 -
                     P;
        return plan;
    }

    static bool emit_digits_direct(const std::string& dstr, const DigitTable& dt, int max_k, int32_t* out, int& k) {
        for (size_t i = 0; i < dstr.size(); ++i) {
            const int d = dstr[i] - '0';
            if (d < 0 || d > 9 || dt.ids[(size_t) d] < 0) return false;
        }
        for (size_t i = 0; i < dstr.size() && k < max_k; ++i) {
            out[k++] = dt.ids[(size_t) (dstr[i] - '0')];
        }
        return true;
    }

    static int emit_direct_tokens(const std::vector<int32_t>& hist, const std::vector<Unit>& units,
                                  const CandidatePlan& plan, const DigitTable& dt, int max_k, int32_t* out) {
        int k = 0;
        if (!plan.tail_rem_digits.empty()) {
            if (!emit_digits_direct(plan.tail_rem_digits, dt, max_k, out, k)) return 0;
        }

        const int P = plan.period;
        std::vector<int64_t> cur_vals((size_t) P, 0);
        for (int s = 0; s < P; ++s) cur_vals[(size_t) s] = plan.slots[(size_t) s].cur_val;

        const int max_steps = max_k * 2 + P;
        for (int step = 0; step < max_steps && k < max_k; ++step) {
            const int rep = step / P;
            const int s = step % P;
            const SlotPlan& sp = plan.slots[(size_t) s];
            if (sp.kind == SlotKind::Wildcard) break;
            if (sp.kind == SlotKind::DecimalSkip) continue;
            if (sp.kind == SlotKind::Literal || sp.kind == SlotKind::NumConst) {
                const Unit& u = units[sp.sample_unit];
                for (uint16_t t = 0; t < u.tok_len && k < max_k; ++t) {
                    out[k++] = hist[(size_t) u.tok_pos + (size_t) t];
                }
            } else if (sp.kind == SlotKind::CyclicLit || sp.kind == SlotKind::CyclicNum) {
                const size_t uid = sp.cycle_units[(size_t) (rep % (int) sp.cycle_len)];
                const Unit& u = units[uid];
                for (uint16_t t = 0; t < u.tok_len && k < max_k; ++t) {
                    out[k++] = hist[(size_t) u.tok_pos + (size_t) t];
                }
            } else if (sp.kind == SlotKind::NumAdvance) {
                const int64_t nxt = cur_vals[(size_t) s] + sp.delta;
                if (nxt < 0 || nxt > kMaxCounterVal) break;
                cur_vals[(size_t) s] = nxt;
                if (!emit_digits_direct(format_num(nxt, sp.pad_width), dt, max_k, out, k)) break;
            } else if (sp.kind == SlotKind::DecimalAdvance) {
                const int64_t nxt = cur_vals[(size_t) s] + sp.delta;
                if (nxt < 0 || nxt > kMaxCounterVal) break;
                cur_vals[(size_t) s] = nxt;
                const int64_t scale = pow10_u8(sp.frac_digits);
                const std::string istr = format_num(nxt / scale, sp.pad_width);
                const std::string fstr = format_num(nxt % scale, sp.frac_digits);
                if (!emit_digits_direct(istr, dt, max_k, out, k)) break;
                const Unit& dot_u = units[sp.dot_sample_unit];
                for (uint16_t t = 0; t < dot_u.tok_len && k < max_k; ++t) {
                    out[k++] = hist[(size_t) dot_u.tok_pos + (size_t) t];
                }
                if (k < max_k && !emit_digits_direct(fstr, dt, max_k, out, k)) break;
            }
        }
        return k;
    }

    static int emit_via_codec(const std::vector<int32_t>& hist, size_t base_pos, size_t end_len,
                              const std::vector<Unit>& units, const CandidatePlan& plan,
                              const ShadowCodec& codec, int max_k, int32_t* out) {
        if (codec.encode == nullptr || codec.decode == nullptr) return 0;

        const int P = plan.period;
        std::vector<std::string> slot_lit((size_t) P);
        std::vector<bool> slot_lit_decoded((size_t) P, false);
        std::vector<std::array<std::string, kMaxCycleLen>> cyc_lit((size_t) P);
        std::vector<std::array<bool, kMaxCycleLen>> cyc_dec((size_t) P);
        for (int s = 0; s < P; ++s) cyc_dec[(size_t) s].fill(false);

        std::vector<int64_t> cur_vals((size_t) P, 0);
        for (int s = 0; s < P; ++s) cur_vals[(size_t) s] = plan.slots[(size_t) s].cur_val;

        std::string gen_txt;
        const size_t max_bytes = ((size_t) max_k * 12 + 64 < 1536) ? ((size_t) max_k * 12 + 64) : size_t{1536};
        gen_txt.reserve(max_bytes + 32);
        gen_txt.append(plan.tail_rem_digits);

        const int max_steps = max_k * 2 + P;
        for (int step = 0; step < max_steps && gen_txt.size() < max_bytes; ++step) {
            const int rep = step / P;
            const int s = step % P;
            const SlotPlan& sp = plan.slots[(size_t) s];
            if (sp.kind == SlotKind::Wildcard) break;
            if (sp.kind == SlotKind::DecimalSkip) continue;
            if (sp.kind == SlotKind::Literal || sp.kind == SlotKind::NumConst) {
                if (!slot_lit_decoded[(size_t) s]) {
                    const Unit& u = units[sp.sample_unit];
                    if (!codec.decode(codec.ctx, hist.data() + u.tok_pos, u.tok_len, slot_lit[(size_t) s])) return 0;
                    slot_lit_decoded[(size_t) s] = true;
                }
                gen_txt.append(slot_lit[(size_t) s]);
            } else if (sp.kind == SlotKind::CyclicLit || sp.kind == SlotKind::CyclicNum) {
                const size_t ci = (size_t) (rep % (int) sp.cycle_len);
                if (!cyc_dec[(size_t) s][ci]) {
                    const Unit& u = units[sp.cycle_units[ci]];
                    if (!codec.decode(codec.ctx, hist.data() + u.tok_pos, u.tok_len, cyc_lit[(size_t) s][ci])) return 0;
                    cyc_dec[(size_t) s][ci] = true;
                }
                gen_txt.append(cyc_lit[(size_t) s][ci]);
            } else if (sp.kind == SlotKind::NumAdvance) {
                const int64_t nxt = cur_vals[(size_t) s] + sp.delta;
                if (nxt < 0 || nxt > kMaxCounterVal) break;
                cur_vals[(size_t) s] = nxt;
                gen_txt.append(format_num(nxt, sp.pad_width));
            } else if (sp.kind == SlotKind::DecimalAdvance) {
                const int64_t nxt = cur_vals[(size_t) s] + sp.delta;
                if (nxt < 0 || nxt > kMaxCounterVal) break;
                cur_vals[(size_t) s] = nxt;
                const int64_t scale = pow10_u8(sp.frac_digits);
                gen_txt.append(format_num(nxt / scale, sp.pad_width));
                gen_txt.push_back('.');
                gen_txt.append(format_num(nxt % scale, sp.frac_digits));
            }
        }
        if (gen_txt.empty()) return 0;

        const size_t reply_toks = end_len - base_pos;
        const size_t try_lens[3] = {
            reply_toks < 4 ? reply_toks : size_t{4},
            reply_toks < 2 ? reply_toks : size_t{2},
            size_t{1}
        };
        std::string tail_txt;
        std::string combined;
        std::string rt_txt;
        std::vector<int32_t> merged;
        for (int ti = 0; ti < 3; ++ti) {
            const size_t tail_toks = try_lens[ti];
            if (tail_toks == 0) continue;
            if (ti > 0 && tail_toks == try_lens[ti - 1]) continue;
            tail_txt.clear();
            if (!codec.decode(codec.ctx, hist.data() + (end_len - tail_toks), tail_toks, tail_txt)) continue;
            combined.clear();
            combined.reserve(tail_txt.size() + gen_txt.size());
            combined.append(tail_txt);
            combined.append(gen_txt);
            merged.clear();
            if (!codec.encode(codec.ctx, combined.data(), combined.size(), merged)) continue;
            if (merged.size() <= tail_toks) continue;
            bool prefix_ok = true;
            for (size_t j = 0; j < tail_toks; ++j) {
                if (merged[j] != hist[end_len - tail_toks + j]) {
                    prefix_ok = false;
                    break;
                }
            }
            if (!prefix_ok) continue;
            const size_t avail = merged.size() - tail_toks;
            const int dk = (int) (avail < (size_t) max_k ? avail : (size_t) max_k);
            if (dk <= 0) return 0;
            // Exact decode round-trip check on the emitted token prefix.
            rt_txt.clear();
            if (!codec.decode(codec.ctx, merged.data() + tail_toks, (size_t) dk, rt_txt)) continue;
            if (rt_txt.empty() || rt_txt.size() > gen_txt.size() ||
                gen_txt.compare(0, rt_txt.size(), rt_txt) != 0) {
                continue;
            }
            for (int j = 0; j < dk; ++j) out[j] = merged[tail_toks + (size_t) j];
            return dk;
        }
        return 0;
    }

    static int propose_core(const std::vector<int32_t>& hist, size_t base_pos, size_t end_len,
                            const ShadowCodec* codec, DigitTable& dt, int max_k,
                            int32_t* out, int& src_out, int& match_out) {
        std::vector<Unit> units;
        build_units(hist, base_pos, end_len, codec, dt, units);
        const int U = (int) units.size();
        if (U < 4) return 0;

        const int max_p = (U - 2 < kMaxPeriodUnits) ? (U - 2) : kMaxPeriodUnits;
        CandidatePlan best;
        int fundamental_p = 0;

        for (int P = 2; P <= max_p; ++P) {
            if (fundamental_p > 0 && (P % fundamental_p) == 0) continue;
            CandidatePlan cand = evaluate_period(units, P, codec);
            if (!cand.valid) continue;
            if (fundamental_p == 0 && cand.wildcards == 0) fundamental_p = P;
            if (!best.valid || cand.score > best.score) {
                best = std::move(cand);
            }
        }
        if (!best.valid) return 0;

        ensure_digits_encode(codec, dt);

        int k = 0;
        if (codec != nullptr && codec->encode != nullptr && codec->decode != nullptr) {
            k = emit_via_codec(hist, base_pos, end_len, units, best, *codec, max_k, out);
        }
        if (k <= 0 && (dt.single_digit_split || codec == nullptr || codec->encode == nullptr)) {
            k = emit_direct_tokens(hist, units, best, dt, max_k, out);
        }
        const int min_emit = (max_k >= 2) ? 2 : 1;
        if (k < min_emit) return 0;

        src_out = kSourceSeriesCounter;
        match_out = (k >= 12) ? 24 : ((k >= 3) ? 20 : (k == 2 ? 6 : 3));
        return k;
    }

    DigitTable digits_;
    size_t scanned_to_ = 0;
    int reply_num_tokens_ = 0;
    int reply_struct_tokens_ = 0;
    size_t last_num_pos_ = 0;
    size_t last_struct_pos_ = 0;
    int consec_zero_ = 0;
    int win_prop_ = 0;
    int win_acc_ = 0;
    int win_n_ = 0;
    int cooldown_rounds_ = 0;
    int cooldown_len_ = 16;
};

}  // namespace strata::spec
