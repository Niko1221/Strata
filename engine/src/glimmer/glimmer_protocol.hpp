#pragma once
// engine/src/glimmer/glimmer_protocol.hpp - Pure host wire protocol helpers for Muse-Glimmer:
// DONE/PP formatting, image placeholder checks, strict scalar/command parsers, single-pass
// percent-decoding, <|patch|> segment planning, CLI option arity, BatchSlotScheduler, and the
// multimodal prefix-cache helpers.
//
// Host-only C++17/C++20 header: zero GPU runtime dependencies.

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace strata::glimmer {

// Muse-Glimmer multimodal sentinel token IDs (matching v0.2.38 glimmer_main.cpp).
inline constexpr int32_t kImageStartTokenId = 200080;
inline constexpr int32_t kImageEndTokenId = 200081;
inline constexpr int32_t kImageTokenId = 200090;
inline constexpr int32_t kPatchTokenId = 200092;

// A single image may use the documented head fallback when the template has no placeholder,
// but any other count mismatch must fail before the first KV write.
inline constexpr const char* image_placeholder_error(std::size_t placeholders,
                                                     std::size_t images) noexcept {
    if (placeholders == 0 && images > 1) return "multiple images need matching placeholders";
    if (placeholders > 0 && placeholders != images) return "image placeholder count does not match images";
    return nullptr;
}

// Emit the 8-field DONE record used by v0.2.38 glimmer_main.cpp.
inline void emit_done8(long long produced, std::size_t prompt_n, double pp_ms, double dec_ms,
                       const char* finish, int drafts_acc, int drafts_off, int cached_n) {
    std::printf("DONE %lld %zu %.1f %.1f %s %d %d %d\n",
                produced, prompt_n, pp_ms, dec_ms, finish,
                drafts_acc, drafts_off, cached_n);
}

// Emit the full 16-field DONE record consumed by serve.server.StrataEngine._parse_done.
inline void emit_done16(long long produced, std::size_t prompt_n, double pp_ms, double dec_ms,
                        const char* finish, int drafts_acc, int drafts_off, int cached_n,
                        int fresh_n) {
    std::printf("DONE %lld %zu %.1f %.1f %s %d %d %d 0 0 0 0 0.0 %d 0\n",
                produced, prompt_n, pp_ms, dec_ms, finish,
                drafts_acc, drafts_off, cached_n, fresh_n);
}

inline void emit_pp(int done, int total, double elapsed_ms, double tok_s) {
    std::printf("PP %d %d %.1f %.1f\n", done, total, elapsed_ms, tok_s);
}

// ---- Strict scalar parsers ----

inline bool parse_strict_int(const std::string& s, int& out) noexcept {
    if (s.empty() || std::isspace(static_cast<unsigned char>(s[0]))) return false;
    errno = 0;
    char* end = nullptr;
    const long long v = std::strtoll(s.c_str(), &end, 10);
    if (errno != 0 || end != s.c_str() + s.size()) return false;
    if (v < static_cast<long long>(INT_MIN) || v > static_cast<long long>(INT_MAX)) return false;
    out = static_cast<int>(v);
    return true;
}

inline bool parse_strict_u64(const std::string& s, uint64_t& out) noexcept {
    if (s.empty() || !std::isdigit(static_cast<unsigned char>(s[0]))) return false;
    errno = 0;
    char* end = nullptr;
    const unsigned long long v = std::strtoull(s.c_str(), &end, 10);
    if (errno != 0 || end != s.c_str() + s.size()) return false;
    out = static_cast<uint64_t>(v);
    return true;
}

inline bool parse_strict_float(const std::string& s, float& out) noexcept {
    if (s.empty() || std::isspace(static_cast<unsigned char>(s[0]))) return false;
    const std::size_t idx = (s[0] == '+' || s[0] == '-') ? 1u : 0u;
    if (idx + 1u < s.size() && s[idx] == '0' && (s[idx + 1u] == 'x' || s[idx + 1u] == 'X')) {
        return false;
    }
    errno = 0;
    char* end = nullptr;
    const double d = std::strtod(s.c_str(), &end);
    if (errno != 0 || end != s.c_str() + s.size() || !std::isfinite(d)) return false;
    if (std::fabs(d) > static_cast<double>((std::numeric_limits<float>::max)())) return false;
    const float f = static_cast<float>(d);
    if (!std::isfinite(f)) return false;
    out = f;
    return true;
}

inline bool parse_strict_bool(const std::string& s, bool& out) noexcept {
    if (s == "1" || s == "on" || s == "true") { out = true; return true; }
    if (s == "0" || s == "off" || s == "false") { out = false; return true; }
    return false;
}

inline std::vector<std::string> split_ws(const std::string& line) {
    std::vector<std::string> f;
    for (std::size_t i = 0; i < line.size();) {
        while (i < line.size() && std::isspace(static_cast<unsigned char>(line[i]))) ++i;
        const std::size_t s = i;
        while (i < line.size() && !std::isspace(static_cast<unsigned char>(line[i]))) ++i;
        if (i > s) f.emplace_back(line.substr(s, i - s));
    }
    return f;
}

inline bool parse_strict_csv_ids(const std::string& csv, std::vector<int32_t>& out, std::string& err) {
    out.clear();
    if (csv.empty()) {
        err = "empty token id list";
        return false;
    }
    for (std::size_t i = 0;;) {
        const std::size_t c = csv.find(',', i);
        const std::string tok = csv.substr(i, c == std::string::npos ? std::string::npos : c - i);
        int iv = 0;
        if (tok.empty() || !parse_strict_int(tok, iv) || iv < 0) {
            err = "invalid token id in CSV list";
            out.clear();
            return false;
        }
        out.push_back(static_cast<int32_t>(iv));
        if (c == std::string::npos) break;
        i = c + 1u;
    }
    return true;
}

// ---- Single-pass percent decoding ----

inline constexpr int hex_nibble(char c) noexcept {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
    if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
    return -1;
}

// Strictly single-pass decode: %2520 decodes to "%20" (never double-decoded).
// Rejects truncated sequences ("%2", trailing "%"), non-hex digits ("%ZZ"), and "%00".
inline bool decode_wire_path(const std::string& raw, std::string& out, std::string& err) {
    out.clear();
    out.reserve(raw.size());
    for (std::size_t i = 0; i < raw.size(); ++i) {
        if (raw[i] == '%') {
            if (i + 2u >= raw.size()) {
                err = "truncated percent-escape in wire path";
                out.clear();
                return false;
            }
            const int hi = hex_nibble(raw[i + 1u]);
            const int lo = hex_nibble(raw[i + 2u]);
            if (hi < 0 || lo < 0) {
                err = "invalid hex digit in percent-escape";
                out.clear();
                return false;
            }
            const unsigned char byte = static_cast<unsigned char>((hi << 4) | lo);
            if (byte == 0u) {
                err = "NUL byte percent-escape not permitted in wire path";
                out.clear();
                return false;
            }
            out.push_back(static_cast<char>(byte));
            i += 2u;
        } else {
            out.push_back(raw[i]);
        }
    }
    return true;
}

// ---- Wire command structures and parsers ----

struct WireSampleOptions {
    float temperature = 0.0f;
    int top_k = 0;
    float top_p = 1.0f;
    float min_p = 0.0f;
    uint64_t seed = 0;
    float penalty_repeat = 1.0f;
    float penalty_freq = 0.0f;
    float penalty_present = 0.0f;
    int penalty_last_n = 0;
    int pen_from = -1;
    bool ignore_eos = false;

    constexpr bool penalties_active() const noexcept {
        return penalty_last_n != 0 &&
               (penalty_repeat != 1.0f || penalty_freq != 0.0f || penalty_present != 0.0f);
    }
};

struct GenCommand {
    int max_new = 1;
    int pos0_override = -1;
    WireSampleOptions smp;
    bool ignore_eos = false;
    bool cache_prompt = true;
    std::vector<std::string> images;
    std::vector<int32_t> ids;
};

struct BgenCommand {
    int slot = -1;
    GenCommand req;
};

struct PrefillCommand {
    int pos0 = 0;
    std::vector<int32_t> ids;
};

struct ImgCommand {
    int pos0 = 0;
    int n_tokens = 0;
    std::string path;
};

struct EncImgCommand {
    int pos0 = 0;
    std::string path;
};

inline bool parse_gen_command(const std::string& line, GenCommand& r, std::string& err) {
    r = GenCommand{};
    const std::vector<std::string> f = split_ws(line);
    if (f.size() < 3u || f[0] != "GEN") {
        err = "GEN needs a token count and ids";
        return false;
    }
    if (!parse_strict_int(f[1], r.max_new) || r.max_new < 1) {
        err = "GEN max_new must be an integer >= 1";
        return false;
    }
    for (std::size_t i = 2u; i + 1u < f.size(); ++i) {
        const std::size_t eq = f[i].find('=');
        if (eq == std::string::npos) {
            err = "GEN option missing '='";
            return false;
        }
        const std::string k = f[i].substr(0, eq);
        const std::string v = f[i].substr(eq + 1u);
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
        } else if (k == "ignore_eos") {
            r.ignore_eos = (v == "1");
        } else if (k == "cache_prompt") {
            r.cache_prompt = (v != "0");
        } else if (k == "pos0") {
            if (!parse_strict_int(v, r.pos0_override) || r.pos0_override < 0) {
                err = "invalid pos0";
                return false;
            }
        } else if (k == "image" && !v.empty()) {
            if (v.find('\r') != std::string::npos || v.find('\n') != std::string::npos) {
                err = "image path must not contain raw CR/LF";
                return false;
            }
            std::string decoded;
            if (!decode_wire_path(v, decoded, err)) {
                return false;
            }
            r.images.push_back(std::move(decoded));
        } else if (k == "seed") {
            if (!parse_strict_u64(v, r.smp.seed)) { err = "invalid seed"; return false; }
        }
    }
    if (!parse_strict_csv_ids(f.back(), r.ids, err)) {
        err = "GEN: " + err;
        return false;
    }
    if (r.smp.pen_from >= 0 && static_cast<std::size_t>(r.smp.pen_from) > r.ids.size()) {
        err = "invalid pen_from (exceeds prompt length)";
        return false;
    }
    r.smp.ignore_eos = r.ignore_eos;
    if (r.smp.top_p <= 0.0f) r.smp.top_p = 1.0f;
    return true;
}

inline bool parse_bgen_command(const std::string& line, BgenCommand& out, std::string& err) {
    out = BgenCommand{};
    if (line.size() < 6u || line.compare(0, 4, "BGEN") != 0 ||
        (line[4] != ' ' && line[4] != '\t')) {
        err = "BGEN: missing command prefix";
        return false;
    }
    std::size_t i = 5u;
    while (i < line.size() && (line[i] == ' ' || line[i] == '\t')) ++i;
    const std::size_t s_start = i;
    while (i < line.size() && !std::isspace(static_cast<unsigned char>(line[i]))) ++i;
    if (i == s_start || !parse_strict_int(line.substr(s_start, i - s_start), out.slot) || out.slot < 0) {
        err = "BGEN: invalid slot";
        return false;
    }
    if (i >= line.size()) {
        err = "BGEN: missing max_new and ids";
        return false;
    }
    return parse_gen_command("GEN" + line.substr(i), out.req, err);
}

inline bool parse_bstop_command(const std::string& line, int& out_slot, std::string& err) {
    out_slot = -1;
    const std::vector<std::string> toks = split_ws(line);
    if (toks.size() != 2u || toks[0] != "BSTOP" ||
        !parse_strict_int(toks[1], out_slot) || out_slot < 0) {
        err = "BSTOP requires valid <slot>";
        out_slot = -1;
        return false;
    }
    return true;
}

inline bool parse_prefill_command(const std::string& line, PrefillCommand& out, std::string& err) {
    out = PrefillCommand{};
    const std::vector<std::string> toks = split_ws(line);
    if (toks.size() != 3u || toks[0] != "PREFILL" ||
        !parse_strict_int(toks[1], out.pos0) || out.pos0 < 0) {
        err = "PREFILL requires <pos0> <id,id,...>";
        return false;
    }
    if (!parse_strict_csv_ids(toks[2], out.ids, err)) {
        err = "PREFILL: " + err;
        return false;
    }
    return true;
}

inline bool parse_img_command(const std::string& line, ImgCommand& out, std::string& err) {
    out = ImgCommand{};
    if (line.size() < 5u || line.compare(0, 3, "IMG") != 0 ||
        (line[3] != ' ' && line[3] != '\t')) {
        err = "IMG requires <pos0> <n_tokens> <f32_path>";
        return false;
    }
    if (line.find('\r') != std::string::npos || line.find('\n') != std::string::npos) {
        err = "IMG path must not contain raw CR/LF";
        return false;
    }
    const std::vector<std::string> toks = split_ws(line.substr(4));
    if (toks.size() != 3u ||
        !parse_strict_int(toks[0], out.pos0) || out.pos0 < 0 ||
        !parse_strict_int(toks[1], out.n_tokens) || out.n_tokens <= 0 ||
        toks[2].empty()) {
        err = "IMG requires <pos0> <n_tokens> <f32_path>";
        return false;
    }
    return decode_wire_path(toks[2], out.path, err);
}

inline bool parse_enc_img_command(const std::string& line, EncImgCommand& out, std::string& err) {
    out = EncImgCommand{};
    if (line.size() < 9u || line.compare(0, 7, "ENC_IMG") != 0 ||
        (line[7] != ' ' && line[7] != '\t')) {
        err = "ENC_IMG requires <pos0> <image_path>";
        return false;
    }
    if (line.find('\r') != std::string::npos || line.find('\n') != std::string::npos) {
        err = "ENC_IMG path must not contain raw CR/LF";
        return false;
    }
    const std::vector<std::string> toks = split_ws(line.substr(8));
    if (toks.size() != 2u ||
        !parse_strict_int(toks[0], out.pos0) || out.pos0 < 0 ||
        toks[1].empty()) {
        err = "ENC_IMG requires <pos0> <image_path>";
        return false;
    }
    return decode_wire_path(toks[1], out.path, err);
}

// ---- <|patch|> / <|img|> segment planner ----

enum class PatchSegmentKind : uint8_t {
    TextTokens = 0,
    Image
};

struct PatchSegment {
    PatchSegmentKind kind = PatchSegmentKind::TextTokens;
    std::vector<int32_t> tokens;
    std::size_t image_index = 0;
};

struct PatchPlan {
    std::vector<PatchSegment> segments;
    std::vector<int32_t> text_history;
    std::size_t placeholder_count = 0;
    bool used_prepend_fallback = false;
};

inline bool plan_patch_segments(const std::vector<int32_t>& ids,
                                const std::vector<std::string>& images,
                                PatchPlan& out, std::string& err,
                                int32_t patch_id = kPatchTokenId,
                                int32_t img_start_id = kImageStartTokenId,
                                int32_t img_end_id = kImageEndTokenId,
                                int32_t image_id = kImageTokenId) {
    out = PatchPlan{};
    auto is_placeholder = [=](int32_t id) noexcept {
        return id == patch_id || id == image_id;
    };
    for (int32_t id : ids) {
        if (is_placeholder(id)) ++out.placeholder_count;
    }
    if (const char* ph_err = image_placeholder_error(out.placeholder_count, images.size())) {
        err = ph_err;
        return false;
    }
    out.text_history.reserve(ids.size());
    for (int32_t id : ids) {
        if (!is_placeholder(id)) out.text_history.push_back(id);
    }

    if (images.empty()) {
        if (!ids.empty()) {
            out.segments.push_back(PatchSegment{PatchSegmentKind::TextTokens, ids, 0u});
        }
        return true;
    }

    if (out.placeholder_count == 0u) {
        // Single-image fallback when caller omits <|patch|>.
        out.used_prepend_fallback = true;
        out.segments.push_back(PatchSegment{PatchSegmentKind::TextTokens, {img_start_id}, 0u});
        out.segments.push_back(PatchSegment{PatchSegmentKind::Image, {}, 0u});
        std::vector<int32_t> tail;
        tail.reserve(ids.size() + 1u);
        tail.push_back(img_end_id);
        tail.insert(tail.end(), ids.begin(), ids.end());
        out.segments.push_back(PatchSegment{PatchSegmentKind::TextTokens, std::move(tail), 0u});
        return true;
    }

    std::vector<int32_t> cur_text;
    std::size_t img_idx = 0;
    for (std::size_t i = 0; i < ids.size(); ++i) {
        if (is_placeholder(ids[i])) {
            if (cur_text.empty() || cur_text.back() != img_start_id) {
                cur_text.push_back(img_start_id);
            }
            out.segments.push_back(PatchSegment{PatchSegmentKind::TextTokens, std::move(cur_text), 0u});
            cur_text.clear();
            out.segments.push_back(PatchSegment{PatchSegmentKind::Image, {}, img_idx++});
            if (i + 1u >= ids.size() || ids[i + 1u] != img_end_id) {
                cur_text.push_back(img_end_id);
            }
        } else {
            cur_text.push_back(ids[i]);
        }
    }
    if (!cur_text.empty()) {
        out.segments.push_back(PatchSegment{PatchSegmentKind::TextTokens, std::move(cur_text), 0u});
    }
    return true;
}

// ---- CLI option arity (covers v0.2.38 glimmer_main.cpp options) ----

inline int cli_option_arity(const std::string& a) noexcept {
    if (a == "--export-tokenizer") return 2;
    if (a == "--info" || a == "--model" || a == "--native" || a == "--draft" ||
        a == "--mmproj" || a == "--mmproj-ram" || a == "--image-cache-mib" ||
        a == "--image-cache-dir" || a == "--image-cache-disk-mib" ||
        a == "--image-cache-disk-days" || a == "--vision-mode" || a == "--kv-spill-dir" ||
        a == "--gpus" || a == "--gpu" || a == "--capacity" || a == "--ctx" ||
        a == "--max-context" || a == "--split-layer" || a == "--kv" || a == "--kv-swa" ||
        a == "--elastic" || a == "--kv-init" || a == "--parallel" || a == "--batch" ||
        a == "--prefill-chunk" || a == "--host-selector" || a == "--cpu-ffn" ||
        a == "--suffix" || a == "--draft-k" || a == "--prefill-fp8" ||
        a == "--max-tokens" || a == "--temp" || a == "--top-k" || a == "--top-p" ||
        a == "--min-p" || a == "--seed" || a == "--ids" || a == "--jobs" ||
        a == "--jobs-out" || a == "--bench-batch" ||
        a == "--tier-hot" || a == "--tier-slots" || a == "--chunk" || a == "--draft-tokens") {
        return 1;
    }
    return 0;
}

// ---- BatchSlotScheduler admission, stop, step, and eviction state machine ----

struct BatchSlotState {
    bool active = false;
    bool stop = false;
    bool ignore_eos = false;
    uint64_t adm_seq = 0;
    int32_t next_token = 0;
    int pos = 0;
    long long produced = 0;
    long long max_new = 0;
};

class BatchSlotScheduler {
public:
    BatchSlotScheduler(int num_slots, int slot_capacity)
        : num_slots_(std::max(1, num_slots)),
          slot_capacity_(std::max(1, slot_capacity)),
          slots_(static_cast<std::size_t>(std::max(1, num_slots))),
          pending_bstop_seq_(static_cast<std::size_t>(std::max(1, num_slots)), 0u) {}

    int num_slots() const noexcept { return num_slots_; }
    int slot_capacity() const noexcept { return slot_capacity_; }
    int active_count() const noexcept { return active_count_; }

    const BatchSlotState& slot_state(int slot) const {
        return slots_.at(static_cast<std::size_t>(slot));
    }

    bool valid_slot(int slot) const noexcept {
        return slot >= 0 && slot < num_slots_;
    }

    bool has_pending_stop_after(int slot, uint64_t seq) const noexcept {
        if (!valid_slot(slot)) return false;
        return pending_bstop_seq_[static_cast<std::size_t>(slot)] > seq;
    }

    bool request_stop(int slot, uint64_t stop_seq) noexcept {
        if (!valid_slot(slot)) return false;
        const std::size_t idx = static_cast<std::size_t>(slot);
        if (slots_[idx].active && stop_seq > slots_[idx].adm_seq) {
            slots_[idx].stop = true;
            return true;
        }
        if (stop_seq > pending_bstop_seq_[idx]) {
            pending_bstop_seq_[idx] = stop_seq;
        }
        return false;
    }

    // Returns true if the slot was admitted as active, false if rejected or cancelled on arrival.
    // On rejection due to invalid slot/busy/capacity, `err` is non-empty.
    // On pre-admission cancellation (`pending_bstop_seq > adm_seq`), returns false with empty `err`.
    bool admit(int slot, uint64_t adm_seq, int prompt_len, int32_t first_token,
               long long max_new, bool ignore_eos, std::string& err) {
        err.clear();
        if (!valid_slot(slot)) {
            err = "invalid batch slot";
            return false;
        }
        if (prompt_len < 0 || max_new < 1 ||
            static_cast<int64_t>(prompt_len) + max_new > slot_capacity_) {
            err = "prompt + max_new exceeds slot capacity";
            return false;
        }
        const std::size_t idx = static_cast<std::size_t>(slot);
        if (slots_[idx].active) {
            err = "batch slot is already active";
            return false;
        }
        if (pending_bstop_seq_[idx] > adm_seq) {
            pending_bstop_seq_[idx] = 0u;
            return false;
        }
        pending_bstop_seq_[idx] = 0u;
        BatchSlotState& st = slots_[idx];
        st.active = true;
        st.stop = false;
        st.ignore_eos = ignore_eos;
        st.adm_seq = adm_seq;
        st.next_token = first_token;
        st.pos = prompt_len;
        st.produced = 1;
        st.max_new = max_new;
        ++active_count_;
        return true;
    }

    void drain_stopped(std::vector<int>& out_evicted) {
        out_evicted.clear();
        for (int s = 0; s < num_slots_; ++s) {
            BatchSlotState& st = slots_[static_cast<std::size_t>(s)];
            if (st.active && st.stop) {
                st.active = false;
                st.stop = false;
                --active_count_;
                out_evicted.push_back(s);
            }
        }
    }

    void active_slots(std::vector<int>& out_slots) const {
        out_slots.clear();
        for (int s = 0; s < num_slots_; ++s) {
            if (slots_[static_cast<std::size_t>(s)].active) {
                out_slots.push_back(s);
            }
        }
    }

    // Commits a decoded token for an active slot. Sets out_finish to "stop", "cancel", "length",
    // or nullptr if the slot continues. Evicts the slot when out_finish != nullptr.
    bool commit_token(int slot, int32_t token, int32_t eos_id, int32_t eot_id,
                      const char*& out_finish) noexcept {
        out_finish = nullptr;
        if (!valid_slot(slot)) return false;
        BatchSlotState& st = slots_[static_cast<std::size_t>(slot)];
        if (!st.active) return false;
        ++st.produced;
        ++st.pos;
        const bool hit_eos = !st.ignore_eos && (token == eos_id || token == eot_id);
        if (hit_eos) {
            out_finish = "stop";
        } else if (st.stop) {
            out_finish = "cancel";
        } else if (st.produced >= st.max_new || st.pos >= slot_capacity_) {
            out_finish = "length";
        }
        if (out_finish) {
            st.active = false;
            st.stop = false;
            --active_count_;
        } else {
            st.next_token = token;
        }
        return true;
    }

private:
    int num_slots_ = 1;
    int slot_capacity_ = 1;
    int active_count_ = 0;
    std::vector<BatchSlotState> slots_;
    std::vector<uint64_t> pending_bstop_seq_;
};

// ---- Multimodal prefix cache: image identity, segment plan with KV positions, prefix matching ----

// Mix vision encoder geometry into an image's content hash so prefix identity also reflects
// preprocessing/projector configuration.
inline uint64_t mix_vision_config_hash(uint64_t content_hash, int image_size, int patch_size,
                                       int merge_size, int proj_dim) {
    uint64_t x = content_hash;
    const uint64_t cfg = (static_cast<uint64_t>(static_cast<uint32_t>(image_size)) << 32) ^
                         (static_cast<uint64_t>(static_cast<uint32_t>(patch_size)) << 16) ^
                         (static_cast<uint64_t>(static_cast<uint32_t>(merge_size)) << 8) ^
                         static_cast<uint64_t>(static_cast<uint32_t>(proj_dim));
    x ^= cfg * 0x9E3779B97F4A7C15ull;
    x ^= x >> 30; x *= 0xBF58476D1CE4E5B9ull;
    x ^= x >> 27; x *= 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}

inline std::vector<uint16_t> pack_f32_to_bf16_rne(const std::vector<float>& src) {
    std::vector<uint16_t> out(src.size());
    for (size_t i = 0; i < src.size(); ++i) {
        uint32_t bits = 0;
        std::memcpy(&bits, &src[i], sizeof(float));
        out[i] = static_cast<uint16_t>((bits + 0x7FFFu + ((bits >> 16) & 1u)) >> 16);
    }
    return out;
}

inline std::vector<float> unpack_bf16_to_f32(const std::vector<uint16_t>& src) {
    std::vector<float> out(src.size());
    for (size_t i = 0; i < src.size(); ++i) {
        const uint32_t bits = static_cast<uint32_t>(src[i]) << 16;
        std::memcpy(&out[i], &bits, sizeof(float));
    }
    return out;
}

// Read one immutable byte snapshot from disk so hashing and decoding observe identical bytes.
inline bool read_file_bytes(const std::string& path, std::vector<uint8_t>& out, std::string& err) {
    out.clear();
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) {
        err = "failed to open image: " + path;
        return false;
    }
    const std::streamoff sz = f.tellg();
    if (sz < 0) {
        err = "failed to stat image: " + path;
        return false;
    }
    if (sz == 0) {
        err = "empty image file: " + path;
        return false;
    }
    if (sz > static_cast<std::streamoff>(std::numeric_limits<int>::max())) {
        err = "image file too large: " + path;
        return false;
    }
    f.seekg(0, std::ios::beg);
    out.resize(static_cast<size_t>(sz));
    if (!f.read(reinterpret_cast<char*>(out.data()), sz)) {
        out.clear();
        err = "failed to read image: " + path;
        return false;
    }
    return true;
}

// 64-bit FNV-1a mixed with length; matches nc_bytes_hash / nc_file_hash byte-for-byte.
inline uint64_t hash_image_bytes(const uint8_t* data, size_t n) {
    uint64_t h = 1469598103934665603ull;
    for (size_t i = 0; i < n; ++i) {
        h ^= static_cast<uint64_t>(data[i]);
        h *= 1099511628211ull;
    }
    return h ^ (static_cast<uint64_t>(n) * 0x9E3779B97F4A7C15ull);
}

// Content-addressed synthetic prefix ID for vision token `j` of an image with 64-bit hash `h`.
// Strictly >= vocab_size (disjoint from all real token IDs in [0, vocab_size)) and < INT32_MAX,
// matching nc_image_id() so prefix matching sees exact image identity and patch position.
inline int32_t glimmer_image_prefix_id(uint64_t h, int j, int vocab_size) {
    uint64_t x = h ^ (static_cast<uint64_t>(j + 1) * 0x9E3779B97F4A7C15ull);
    x ^= x >> 30; x *= 0xBF58476D1CE4E5B9ull;
    x ^= x >> 27; x *= 0x94D049BB133111EBull;
    x ^= x >> 31;
    return vocab_size + static_cast<int32_t>(x & 0x3FFFFFFFull);
}

struct MultimodalSegment {
    bool is_image = false;
    int start_pos = 0;               // expanded KV position (inclusive)
    int end_pos = 0;                 // expanded KV position (exclusive)
    size_t image_idx = 0;            // index into request images when is_image == true
    std::vector<int32_t> tokens;     // text token IDs when is_image == false
};

struct MultimodalPlan {
    std::vector<MultimodalSegment> segments;
    std::vector<int32_t> expanded_ids; // text token IDs + synthetic glimmer_image_prefix_id() for image tokens
    int total_tokens = 0;
};

// Expand a multimodal request into ordered text/image KV segments plus content-addressed expanded_ids.
// Precondition: image_placeholder_error(placeholders, image_hashes.size()) == nullptr,
//               image_hashes.size() == image_token_counts.size() > 0, and every count > 0.
inline MultimodalPlan build_multimodal_plan(const std::vector<int32_t>& ids,
                                            const std::vector<uint64_t>& image_hashes,
                                            const std::vector<int>& image_token_counts,
                                            int vocab_size,
                                            int req_pos0 = 0) {
    MultimodalPlan plan;
    int64_t cur_pos = static_cast<int64_t>(req_pos0);
    size_t img_idx = 0;
    std::vector<int32_t> seg;

    auto advance_checked = [&](int64_t delta) -> int {
        if (delta < 0 || cur_pos > static_cast<int64_t>(std::numeric_limits<int>::max()) - delta) {
            throw std::overflow_error("multimodal plan position exceeds int32 range");
        }
        cur_pos += delta;
        return static_cast<int>(cur_pos);
    };

    auto flush_text = [&]() {
        if (seg.empty()) return;
        MultimodalSegment s;
        s.is_image = false;
        s.start_pos = static_cast<int>(cur_pos);
        s.end_pos = advance_checked(static_cast<int64_t>(seg.size()));
        plan.expanded_ids.insert(plan.expanded_ids.end(), seg.begin(), seg.end());
        s.tokens = std::move(seg);
        seg.clear();
        plan.segments.push_back(std::move(s));
    };

    auto emit_image = [&](size_t idx) {
        const int n_img = image_token_counts[idx];
        MultimodalSegment s;
        s.is_image = true;
        s.start_pos = static_cast<int>(cur_pos);
        s.end_pos = advance_checked(static_cast<int64_t>(n_img));
        s.image_idx = idx;
        for (int j = 0; j < n_img; ++j) {
            plan.expanded_ids.push_back(glimmer_image_prefix_id(image_hashes[idx], j, vocab_size));
        }
        plan.segments.push_back(std::move(s));
    };

    for (size_t i = 0; i < ids.size(); ++i) {
        if ((ids[i] == kPatchTokenId || ids[i] == kImageTokenId) && img_idx < image_hashes.size()) {
            if (seg.empty() || seg.back() != kImageStartTokenId) {
                seg.push_back(kImageStartTokenId);
            }
            flush_text();
            emit_image(img_idx++);
            if (i + 1 >= ids.size() || ids[i + 1] != kImageEndTokenId) {
                seg.push_back(kImageEndTokenId);
            }
        } else {
            seg.push_back(ids[i]);
        }
    }

    if (img_idx == 0 && !image_hashes.empty()) {
        // Head-fallback mode: no placeholder in prompt, prepend <|image_start|> + image + <|image_end|>.
        std::vector<int32_t> rest = std::move(seg);
        seg.clear();
        seg.push_back(kImageStartTokenId);
        flush_text();
        emit_image(0);
        seg.push_back(kImageEndTokenId);
        seg.insert(seg.end(), rest.begin(), rest.end());
    }

    flush_text();
    plan.total_tokens = static_cast<int>(plan.expanded_ids.size());
    return plan;
}

// Clamp a raw longest-common-prefix match so multimodal reuse never splits inside an image span
// and always leaves at least 1 trailing text token for generate() to compute logits on.
inline int clamp_multimodal_prefix_reuse(const MultimodalPlan& plan, int matched_tokens) {
    if (matched_tokens <= 0 || plan.total_tokens <= 1 || plan.segments.empty()) return 0;
    if (plan.segments.back().is_image) return 0;
    int reused = std::min(matched_tokens, plan.total_tokens - 1);
    for (const auto& seg : plan.segments) {
        if (seg.is_image && seg.start_pos < reused && reused < seg.end_pos) {
            reused = seg.start_pos;
            break;
        }
    }
    return std::max(0, reused);
}

// Validate a candidate reused prefix length against the live target SWA ring and DFlash-2 KV ring.
inline int validate_prefix_reuse(int cached, int total_prompt_tokens,
                                 int target_sw_win, int target_swa_ring_cap, int64_t target_swa_oldest,
                                 bool use_dflash, int draft_sw_win, int draft_block_size,
                                 int64_t draft_kv_oldest, int64_t draft_kv_valid_from) {
    if (cached <= 0) return 0;
    if (target_swa_ring_cap > 0 && target_swa_oldest > 0) {
        const int64_t earliest_target = std::max<int64_t>(
            0, static_cast<int64_t>(cached) + 1 - target_sw_win);
        if (earliest_target < target_swa_oldest) return 0;
    }
    if (use_dflash) {
        const int64_t earliest_df = (draft_sw_win > 0)
            ? std::max<int64_t>(
                  0, static_cast<int64_t>(total_prompt_tokens) + draft_block_size - draft_sw_win)
            : 0;
        const int64_t df_floor = std::max(draft_kv_oldest, draft_kv_valid_from);
        if (earliest_df < df_floor) return 0;
    }
    return cached;
}

// Longest-common-prefix match + optional boundary clamp + SWA/DFlash-2 ring validation.
inline int match_prefix_ids(const std::vector<int32_t>& cached_prompt,
                            const std::vector<int32_t>& expanded_ids,
                            bool can_reuse,
                            const std::function<int(int)>& clamp_fn,
                            int target_sw_win, int target_swa_ring_cap, int64_t target_swa_oldest,
                            bool use_dflash, int draft_sw_win, int draft_block_size,
                            int64_t draft_kv_oldest, int64_t draft_kv_valid_from) {
    const int n_prompt = static_cast<int>(expanded_ids.size());
    if (!can_reuse || cached_prompt.empty() || n_prompt <= 1) return 0;
    int cached = 0;
    const int lim = std::min(n_prompt - 1, static_cast<int>(cached_prompt.size()));
    while (cached < lim &&
           cached_prompt[static_cast<size_t>(cached)] == expanded_ids[static_cast<size_t>(cached)]) {
        ++cached;
    }
    if (cached > 0 && clamp_fn) cached = clamp_fn(cached);
    return validate_prefix_reuse(
        cached, n_prompt,
        target_sw_win, target_swa_ring_cap, target_swa_oldest,
        use_dflash, draft_sw_win, draft_block_size,
        draft_kv_oldest, draft_kv_valid_from);
}

// Validate explicit pos0 > 0 continuation against KV corruption, initialized extent, target SWA ring,
// and (when check_draft_floor is true at generate()) DFlash-2 draft KV ring bounds.
// Uses 64-bit position arithmetic so callers never overflow pos0 + T before capacity checks.
inline const char* validate_explicit_continuation(
    int64_t pos0, int64_t total_end_pos, bool kv_corrupted, int kv_valid_end,
    int target_sw_win, int target_swa_ring_cap, int64_t target_swa_oldest,
    bool use_dflash, int draft_sw_win, int draft_block_size,
    int64_t draft_kv_oldest, int64_t draft_kv_valid_from,
    bool check_draft_floor) {
    if (pos0 <= 0) return nullptr;
    if (kv_corrupted) {
        return "KV cache invalidated by previous cancellation; start from pos0=0";
    }
    if (pos0 > static_cast<int64_t>(kv_valid_end)) {
        return "Explicit pos0 exceeds initialized KV extent";
    }
    if (target_swa_ring_cap > 0 && target_swa_oldest > 0) {
        const int64_t earliest_target = std::max<int64_t>(0, pos0 + 1 - target_sw_win);
        if (earliest_target < target_swa_oldest) {
            return "Explicit pos0 needs SWA keys older than the live ring";
        }
    }
    if (check_draft_floor && use_dflash) {
        const int64_t earliest_df = (draft_sw_win > 0)
            ? std::max<int64_t>(0, total_end_pos + draft_block_size - draft_sw_win)
            : 0;
        const int64_t df_floor = std::max(draft_kv_oldest, draft_kv_valid_from);
        if (earliest_df < df_floor) {
            return "Explicit pos0 needs DFlash-2 draft keys older than the live ring";
        }
    }
    return nullptr;
}

} // namespace strata::glimmer
