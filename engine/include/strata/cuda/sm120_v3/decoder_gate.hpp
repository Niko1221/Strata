#pragma once
// decoder_gate.hpp — is a decoder right? Compares any decoder with the FP32 PyTorch reference of a real model. One header, host code, C++17, no CUDA.
//
// USE
//   strata_gate::Decoder d;                                          // a few small functions around your decoder, see struct Decoder
//   d.name = "my decoder";
//   d.reset = [&] { return dec.clear(); };
//   d.feed = [&](const std::vector<int>& tokens) { return dec.read(tokens); };
//   d.next = [&](std::vector<int>* out) { return dec.go_on(out); };
//   d.logits = [&](std::vector<float>* out) { return dec.logits(out); };
//   d.force_experts = [&](int blk, const std::vector<int>& ids, const std::vector<float>& w) { dec.force(blk, ids, w); };
//   strata_gate::Options o;
//   o.max_kl = 1e-7;                                                 // see LIMITS
//   const strata_gate::Report all = strata_gate::check_all(d, "greedy.json", "distribution folder", o);
//   const strata_gate::Report one = strata_gate::check_step(d, "step folder", o, /*force_experts=*/true);      // needs d.tensor as well
//   return all.passed && one.passed ? 0 : 1;                         // every comparison prints a line that starts with GATE
//
// WHICH CHECK SAYS WHAT
//   check_distribution   THE PROOF. KL divergence and equal top tokens over many positions, with the reference's experts forced and weighted with your own scores.
//   check_texts          Greedy texts, going on with your own tokens. Convincing, but no proof in either direction: rounding changes single tokens (see below).
//   check_all            Both, in this order, because the first result decides how a different token in the second is judged.
//   check_step           Finds the fault: one step, tensor by tensor and layer by layer. "first over the limit: layer 18" is where to look.
//
// WHY THE EXPERTS ARE FORCED. The 8th and 9th choice of a router are often almost equal, so rounding of any size swaps experts now and then. Everything behind a swap differs
//   by 1e-3 to 1e-2, and the swap stays in the caches and states of all later tokens. With forced experts only the arithmetic is left, and an error cannot hide behind swaps.
//   The capture has to come from a reference run with THE SAME experts: comparing forced experts with a capture that chose its own cost us half a day (4.0e-3 instead of
//   3.1e-4 at 6001 tokens; the reason was one swap at token 3268). qwen4_capture_same.py makes such captures and prints a control.
//
// A DIFFERENT TOKEN in a greedy text counts as rounding if the reference's two best logits there are at most `tie_gap` apart, or less than `wide_gap` AND the distribution of
//   the same decoder has passed. Otherwise it is an error. The line names both facts. Behind the first different token the two texts are different ones; the count ends there.
//
// LIMITS, measured with Qwen4-35B-A3B (IQ3_XXS) on an RTX 5090: 256 positions, forced experts. Rule: at most three times what the same rounding does to the PyTorch reference.
//   Take the floor from the reference, never from the decoder under test: a fault in it would become a part of its own limit.
//     activations, attention cache          mean KL measured     max_kl        step: worst rel_l2, max_rel_l2
//     FP32, FP32                            2.2e-9               1e-8          8.3e-5     1e-4
//     FP32, FP16 rows and index keys        3.1e-8               6e-8          5.0e-4     floor = "fp16": 3 x the value in floor.txt (1.4e-3 at 6001 tokens)
//     16 bits, FP16                         3.8e-8               1e-7          5.0e-4     the same
//     16 bits, FP32                         8.1e-9               1e-6          6.4e-4     report only (must_be_equal = false)
//     FP32, FP8 rows and index keys         3.1e-4               1e-3          5.1e-2     report only
//     8 bits, FP32                          6.1e-4               3e-3          7.5e-2     report only
//   With 8 bits never compare two decoders with each other tensor by tensor: a disturbance of 1e-7 grows to several percent within 40 layers.
//
// FILES, made on the machine that has the model, by the scripts next to the reference (tasks/23_real_models):
//   greedy.json            reference/qwen4_greedy.py: prompts, greedy tokens, gap between the two best logits at every new token
//   distribution folder    swap/qwen4_experts_export.py --logits: distribution.txt (tokens, first position, positions, vocabulary), text.i32, experts.bin, logits.f32
//   step folder            swap/qwen4_capture_same.py: index.json (names, shapes, positions), one raw file per tensor, experts.bin, floor.txt. Tensor names: qwen4_capture.py
//   They are read with checks: a missing or damaged file is an error, not a crash.
//
// NOT COVERED. check_step compares steps with one token; for several tokens per step use check_distribution with Options::group. Its own test, with a toy decoder and one
//   fault at a time: decoder_gate_checks.hpp.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <map>
#include <memory>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace strata_gate {

// ============================================================================
// The decoder under test
// ============================================================================
struct Decoder {
    std::string name;
    // Forget the text.
    std::function<bool()> reset;
    // Read these tokens behind those already read. How many go into one launch is up to the decoder.
    std::function<bool(const std::vector<int>& tokens)> feed;
    // Go on alone: append at least one token to *out. The first call behind feed() gives the token chosen behind the last one fed, the next call what follows, and so
    // on. A decoder with draft tokens may give several per call.
    std::function<bool(std::vector<int>* out)> next;
    // Logits behind the last token that was fed. Needed for `forced` and for the logits of the step.
    std::function<bool(std::vector<float>* out)> logits;
    // Optional. The tensor `name` of layer `blk` (-1: outside the layers) in the last feed(), row-major as in the capture. False: this decoder does not have it.
    std::function<bool(const std::string& name, int blk, std::vector<float>* out)> tensor;
    // Optional. Called with true before the feed() whose tensors are wanted, and with false behind it.
    std::function<void(bool on)> record;
    // Optional. Use these experts in layer `blk` for the tokens of the next feed() instead of the router's own choice: top_k ids per token, one token after the other.
    // weights: one per id, or empty: weigh the given experts with the decoder's own scores. force_experts(-1, {}, {}) ends it.
    // In a captured graph: a table int32 [layers][M][top_k] in device memory that the router kernel reads in every step; a first id below 0 means "choose yourself".
    std::function<void(int blk, const std::vector<int>& ids, const std::vector<float>& weights)> force_experts;
    // Text of the last error.
    std::function<std::string()> error;
};

struct Options {
    double tie_gap = 0.02;        // a different token counts as rounding up to this gap between the reference's two best logits
    double wide_gap = 0.2;        // the same, if the distribution with forced experts has passed
    int distribution = -1;        // result of check_distribution() for this decoder: -1 not run, 0 failed, 1 passed. check_all() fills it in
    double max_rel_l2 = 1e-3;     // step capture: limit for every tensor (an exact decoder with the reference's experts for the whole text stays below 1e-4)
    std::string floor;            // step capture, for a rounded attention cache: name of a rounding in the folder's floor.txt ("fp16"). The limit is then three times what
                                  // that rounding does to the PyTorch reference in the same step, over all compared tensors, if that is more than max_rel_l2
    int position = -1;            // step capture: which position of the folder; -1: the first one
    std::string per_layer;        // step capture: names of tensors, separated by commas, whose rel_l2 is printed for every layer
    bool own_weights = false;     // forced experts are weighted with the decoder's own scores
    double max_kl = 1e-6;         // check_distribution: limit for the mean KL divergence with forced experts
    int group = 1;                // check_distribution: tokens per feed()
    int max_new = 1 << 30;        // compare at most this many new tokens per text
    std::string only;             // names of texts, separated by commas; empty: all
    bool free = true, forced = false;
    bool must_be_equal = true;    // false: only report, for decoders with rounded activations
};

struct Report {
    bool passed = true;
    int texts = 0, equal_texts = 0, tokens = 0, equal_tokens = 0, rounding = 0, errors = 0;  // of the free runs; forced runs count in `errors` only
    int tensors = 0;
    double worst = 0;             // largest rel_l2 of the step
    double kl = 0, same_top = 0;  // check_distribution: mean KL, share of equal top tokens
};

// ============================================================================
// JSON: the part that these files need
// ============================================================================
struct Json {
    enum class Kind : unsigned char { kNull, kBool, kNumber, kText, kList, kObject } kind = Kind::kNull;
    double number = 0;  // also 0 or 1 for a bool
    std::string text;
    std::vector<Json> list;
    std::vector<std::pair<std::string, Json>> object;

    const Json* get(const std::string& key) const {
        for (const auto& m : object) {
            if (m.first == key) return &m.second;
        }
        return nullptr;
    }
    template <typename T>
    std::vector<T> numbers() const {
        std::vector<T> v;
        for (const Json& j : list) v.push_back(static_cast<T>(j.number));
        return v;
    }
};

class JsonReader {
  public:
    static bool read(const std::string& path, Json* out, std::string* error) {
        std::ifstream in(path, std::ios::binary);
        std::ostringstream all;
        all << in.rdbuf();
        if (!in) {
            *error = path + " cannot be read";
            return false;
        }
        const std::string s = all.str();
        JsonReader r(s);
        if (!r.value(out, 0) || (r.space(), r.at_ != s.size())) {
            *error = path + " is damaged near byte " + std::to_string(r.at_);
            return false;
        }
        return true;
    }

  private:
    explicit JsonReader(const std::string& s) : s_(s) {}
    void space() {
        while (at_ < s_.size() && std::strchr(" \t\r\n", s_[at_]) != nullptr && s_[at_] != '\0') ++at_;
    }
    bool take(char c) {
        space();
        if (at_ >= s_.size() || s_[at_] != c) return false;
        ++at_;
        return true;
    }
    bool word(const char* w) {
        const std::size_t n = std::strlen(w);
        if (s_.compare(at_, n, w) != 0) return false;
        at_ += n;
        return true;
    }
    bool text(std::string* out) {
        if (!take('"')) return false;
        while (at_ < s_.size() && s_[at_] != '"') {
            char c = s_[at_++];
            if (c == '\\') {
                if (at_ >= s_.size()) return false;
                c = s_[at_++];
                if (c == 'u') {  // texts are only shown, so other characters may become '?'
                    if (at_ + 4 > s_.size()) return false;
                    const long code = std::strtol(s_.substr(at_, 4).c_str(), nullptr, 16);
                    at_ += 4;
                    c = code > 0 && code < 128 ? static_cast<char>(code) : '?';
                } else {
                    c = c == 'n' ? '\n' : c == 't' ? '\t' : c == 'r' ? '\r' : c == 'b' ? '\b' : c == 'f' ? '\f' : c;
                }
            }
            out->push_back(c);
        }
        return at_ < s_.size() && s_[at_++] == '"';
    }
    bool value(Json* v, int depth) {
        space();
        if (depth > 32 || at_ >= s_.size()) return false;
        const char c = s_[at_];
        if (c == '{') {
            ++at_;
            v->kind = Json::Kind::kObject;
            if (take('}')) return true;
            do {
                std::pair<std::string, Json> m;
                space();
                if (!text(&m.first) || !take(':') || !value(&m.second, depth + 1)) return false;
                v->object.push_back(std::move(m));
            } while (take(','));
            return take('}');
        }
        if (c == '[') {
            ++at_;
            v->kind = Json::Kind::kList;
            if (take(']')) return true;
            do {
                Json e;
                if (!value(&e, depth + 1)) return false;
                v->list.push_back(std::move(e));
            } while (take(','));
            return take(']');
        }
        if (c == '"') {
            v->kind = Json::Kind::kText;
            return text(&v->text);
        }
        if (c == 't' || c == 'f') {
            v->kind = Json::Kind::kBool;
            v->number = c == 't';
            return word(c == 't' ? "true" : "false");
        }
        if (c == 'n') return word("null");
        const std::string n = s_.substr(at_, 40);
        char* end = nullptr;
        v->kind = Json::Kind::kNumber;
        v->number = std::strtod(n.c_str(), &end);
        at_ += static_cast<std::size_t>(end - n.c_str());
        return end != n.c_str();
    }
    const std::string& s_;
    std::size_t at_ = 0;
};

// ============================================================================
// Greedy texts
// ============================================================================
namespace detail {

inline std::string why(const Decoder& d) { return d.error ? d.error() : std::string("no message"); }
inline int best_of(const std::vector<float>& l) {
    if (l.empty()) return -1;
    std::size_t b = 0;
    for (std::size_t i = 1; i < l.size(); ++i) {
        if (l[i] > l[b]) b = i;
    }
    return std::isfinite(l[b]) ? static_cast<int>(b) : -1;
}
inline std::vector<int> whole(const std::vector<float>& v) {
    std::vector<int> out;
    for (float x : v) out.push_back(static_cast<int>(x));
    return out;
}
inline std::string floor_text(double rel) {
    char text[60];
    std::snprintf(text, sizeof(text), ", reference with that rounding %.1e", rel);
    return text;
}
inline bool rounding(double gap, const Options& o) { return gap <= o.tie_gap || (gap < o.wide_gap && o.distribution == 1); }
inline std::string verdict(double gap, const Options& o) {
    char size[64];
    std::snprintf(size, sizeof(size), "gap %s %.2f", gap <= o.tie_gap ? "at most" : gap < o.wide_gap ? "below" : "not below", gap <= o.tie_gap ? o.tie_gap : o.wide_gap);
    const char* const dist = o.distribution < 0 ? "not run" : o.distribution == 0 ? "FAILED" : "passed";
    return std::string(size) + ", distribution with forced experts " + dist + (rounding(gap, o) ? ": counts as rounding" : ": an error");
}
inline bool listed(const std::string& list, const std::string& name) { return list.empty() || ("," + list + ",").find("," + name + ",") != std::string::npos; }

}  // namespace detail

inline Report check_texts(const Decoder& d, const std::string& greedy_json, const Options& o = {}) {
    Report r;
    Json file;
    std::string error;
    const auto fail = [&](const std::string& text) {
        std::printf("GATE FAIL %s: %s\n", d.name.c_str(), text.c_str());
        r.passed = false;
        ++r.errors;
        return r;
    };
    if (!JsonReader::read(greedy_json, &file, &error)) return fail(error);
    const Json* prompts = file.get("prompts");
    if (prompts == nullptr || prompts->object.empty()) return fail(greedy_json + " holds no prompts");
    for (const auto& [name, t] : prompts->object) {
        if (!detail::listed(o.only, name)) continue;
        const Json *p = t.get("prompt_ids"), *g = t.get("greedy_ids"), *q = t.get("gap_to_second");
        if (p == nullptr || g == nullptr || q == nullptr || p->list.empty() || g->list.empty() || g->list.size() != q->list.size()) return fail(name + " is incomplete");
        const std::vector<int> prompt = p->numbers<int>(), want = g->numbers<int>();
        const std::vector<double> gap = q->numbers<double>();
        const std::size_t n = std::min(want.size(), static_cast<std::size_t>(o.max_new));
        ++r.texts;

        if (o.free) {
            std::vector<int> got;
            if (!d.reset() || !d.feed(prompt)) return fail(name + ": " + detail::why(d));
            while (got.size() < n) {
                const std::size_t before = got.size();
                if (!d.next(&got) || got.size() == before) return fail(name + " behind " + std::to_string(before) + " new tokens: " + detail::why(d));
                bool differs = false;
                for (std::size_t i = before; i < std::min(n, got.size()); ++i) differs = differs || got[i] != want[i];
                if (differs) break;
            }
            std::size_t same = 0;
            while (same < std::min(n, got.size()) && got[same] == want[same]) ++same;
            r.tokens += static_cast<int>(n);
            r.equal_tokens += static_cast<int>(same);
            if (same == n) {
                ++r.equal_texts;
                std::printf("GATE PASS %s, text %s: all %zu tokens equal, prompt %zu, smallest gap %.4f\n", d.name.c_str(), name.c_str(), n, prompt.size(), *std::min_element(gap.begin(), gap.begin() + static_cast<std::ptrdiff_t>(n)));
            } else {
                const bool tie = detail::rounding(gap[same], o);
                ++(tie ? r.rounding : r.errors);
                if (!tie && o.must_be_equal) r.passed = false;
                std::printf("GATE %s %s, text %s: %zu of %zu tokens equal, then %d instead of %d, gap %.4f: %s\n", tie || !o.must_be_equal ? "NOTE" : "FAIL", d.name.c_str(), name.c_str(), same, n, got[same], want[same], gap[same],
                            (detail::verdict(gap[same], o) + (tie || o.must_be_equal ? "" : " (reported only)")).c_str());
            }
        }
        if (o.forced) {
            if (!d.logits) return fail("the forced comparison needs logits()");
            std::vector<float> l;
            int same = 0, ties = 0;
            double widest = 0;
            if (!d.reset()) return fail(name + ": " + detail::why(d));
            for (std::size_t i = 0; i < n; ++i) {
                if (!d.feed(i == 0 ? prompt : std::vector<int>{want[i - 1]}) || !d.logits(&l)) return fail(name + " at new token " + std::to_string(i) + ": " + detail::why(d));
                if (detail::best_of(l) == want[i]) {
                    ++same;
                } else {
                    ties += detail::rounding(gap[i], o);
                    widest = std::max(widest, gap[i]);
                }
            }
            const int off = static_cast<int>(n) - same - ties;
            if (off > 0 && o.must_be_equal) r.passed = false, r.errors += off;
            std::printf("GATE %s %s, text %s, fed with the reference's tokens: %d of %zu choices equal, %d others at near-ties, %d at larger gaps (largest %.4f)\n", off == 0 ? "PASS" : o.must_be_equal ? "FAIL" : "NOTE", d.name.c_str(), name.c_str(), same, n, ties,
                        off, widest);
        }
        std::fflush(stdout);
    }
    if (r.texts == 0) return fail("no text was selected");
    if (o.free) std::printf("GATE %s %s: %d of %d texts equal, %d of %d tokens before the first difference, %d near-ties, %d larger differences\n", r.passed ? "PASS" : "FAIL", d.name.c_str(), r.equal_texts, r.texts, r.equal_tokens, r.tokens, r.rounding, r.errors);
    std::fflush(stdout);
    return r;
}

// ============================================================================
// One step with its tensors
// ============================================================================
// Choices of the reference for every token: int32 T, layers, top_k, then ids [T][layers][top_k], then weights in the same order.
struct Choices {
    int T = 0, layers = 0, top_k = 0;
    std::vector<std::int32_t> ids;
    std::vector<float> weights;
    bool load(const std::string& path) {
        std::ifstream in(path, std::ios::binary);
        std::int32_t head[3] = {};
        in.read(reinterpret_cast<char*>(head), sizeof(head));
        if (!in || head[0] < 1 || head[0] > 1 << 20 || head[1] < 1 || head[1] > 1000 || head[2] < 1 || head[2] > 64) return false;
        T = head[0], layers = head[1], top_k = head[2];
        const std::size_t n = static_cast<std::size_t>(T) * static_cast<std::size_t>(layers) * static_cast<std::size_t>(top_k);
        ids.resize(n);
        weights.resize(n);
        in.read(reinterpret_cast<char*>(ids.data()), static_cast<std::streamsize>(4 * n));
        in.read(reinterpret_cast<char*>(weights.data()), static_cast<std::streamsize>(4 * n));
        return static_cast<bool>(in);
    }
    // Hands the choices for the token at position t to the decoder.
    void apply(const Decoder& d, int t, bool own_weights, int tokens = 1) const {
        for (int l = 0; l < layers; ++l) {
            std::vector<int> i;
            std::vector<float> w;
            float sum = 0;
            for (int m = 0; m < tokens; ++m) {
                const std::ptrdiff_t at = (static_cast<std::ptrdiff_t>(t + m) * layers + l) * top_k;
                i.insert(i.end(), ids.begin() + at, ids.begin() + at + top_k);
                w.insert(w.end(), weights.begin() + at, weights.begin() + at + top_k);
            }
            for (float v : w) sum += v;
            if (sum > 0) d.force_experts(l, i, own_weights ? std::vector<float>() : w);  // all 0: a layer without experts
        }
    }
};

inline Report check_step(const Decoder& d, const std::string& folder, const Options& o = {}, bool force_experts = false) {
    Report r;
    Json index;
    std::string error;
    const auto fail = [&](const std::string& text) {
        std::printf("GATE FAIL %s: %s\n", d.name.c_str(), text.c_str());
        r.passed = false;
        ++r.errors;
        return r;
    };
    if (!JsonReader::read(folder + "/index.json", &index, &error)) return fail(error);
    const Json *tensors = index.get("tensors"), *texts = index.get("tokens");
    if (tensors == nullptr || texts == nullptr || !d.tensor) return fail(folder + ": no tensors or tokens, or the decoder hands out no tensors");

    struct Item { std::string name, file; int blk; std::size_t count; bool ints, flags; };
    std::vector<Item> items;
    int position = -1;
    for (const Json& t : tensors->list) {
        const Json *name = t.get("name"), *file = t.get("file"), *blk = t.get("blk"), *pos = t.get("position"), *M = t.get("M"), *shape = t.get("shape"), *type = t.get("dtype");
        if (name == nullptr || file == nullptr || blk == nullptr || pos == nullptr || M == nullptr || shape == nullptr || type == nullptr) return fail(folder + "/index.json is incomplete");
        if (M->number != 1 || (type->text != "f32" && type->text != "i32" && type->text != "u8")) continue;
        if (position < 0 && (o.position < 0 || o.position == static_cast<int>(pos->number))) position = static_cast<int>(pos->number);
        if (static_cast<int>(pos->number) != position || file->text.find("..") != std::string::npos) continue;  // one position of the folder
        double count = 1;
        for (const Json& s : shape->list) count *= s.number;
        if (count < 1 || count > 1e9) return fail(name->text + " has an impossible shape");
        items.push_back({name->text, file->text, static_cast<int>(blk->number), static_cast<std::size_t>(count), type->text == "i32", type->text == "u8"});
    }
    const Json* text = texts->get("p" + std::to_string(position));
    if (items.empty() || text == nullptr || static_cast<int>(text->list.size()) <= position) return fail(folder + " has no step with one token");
    const auto load = [&](const Item& t, std::vector<float>* v) {
        std::ifstream in(folder + "/" + t.file, std::ios::binary);
        const std::size_t size = t.flags ? 1 : 4;
        std::vector<char> raw(t.count * size + 1);
        in.read(raw.data(), static_cast<std::streamsize>(raw.size()));
        if (in.gcount() != static_cast<std::streamsize>(t.count * size)) return false;
        v->resize(t.count);
        if (t.flags) {
            for (std::size_t i = 0; i < t.count; ++i) (*v)[i] = raw[i] != 0;
        } else if (!t.ints) {
            std::memcpy(v->data(), raw.data(), t.count * 4);
        } else {
            for (std::size_t i = 0; i < t.count; ++i) {
                std::int32_t x;
                std::memcpy(&x, raw.data() + 4 * i, 4);
                (*v)[i] = static_cast<float>(x);
            }
        }
        return true;
    };

    const std::vector<int> all = text->numbers<int>();
    Choices choices;
    const bool whole = force_experts && choices.load(folder + "/experts.bin") && choices.T > position;
    if (force_experts && !d.force_experts) return fail("this decoder cannot take the reference's experts");
    if (!d.reset()) return fail(detail::why(d));
    if (whole) {  // token by token, each with the experts of the reference
        for (int t = 0; t < position; ++t) {
            choices.apply(d, t, o.own_weights);
            if (!d.feed({all[static_cast<std::size_t>(t)]})) return fail("token " + std::to_string(t) + ": " + detail::why(d));
        }
        choices.apply(d, position, o.own_weights);
    } else if (!d.feed(std::vector<int>(all.begin(), all.begin() + position))) {
        return fail("the first " + std::to_string(position) + " tokens: " + detail::why(d));
    }
    if (force_experts && !whole) {
        std::map<int, std::vector<float>> ids, weights;
        for (const Item& t : items) {
            if (t.name == "router.ids" && !load(t, &ids[t.blk])) return fail(t.file + " cannot be read");
            if (t.name == "router.weight" && !load(t, &weights[t.blk])) return fail(t.file + " cannot be read");
        }
        for (const auto& [blk, v] : ids) d.force_experts(blk, detail::whole(v), weights[blk]);
    }
    if (d.record) d.record(true);
    const bool ran = d.feed({all[static_cast<std::size_t>(position)]});
    if (d.record) d.record(false);
    if (force_experts) d.force_experts(-1, {}, {});
    if (!ran) return fail("the step: " + detail::why(d));

    std::map<std::string, double> floor;  // tensor -> what the rounding does to the reference
    if (!o.floor.empty()) {
        std::ifstream in(folder + "/floor.txt");
        std::string kind, name;
        int at = 0, M = 0, blk = 0;
        double rel = 0;
        while (in >> kind >> at >> M >> name >> rel >> blk) {
            if (kind == o.floor && at == position && M == 1) floor[name] = rel;
        }
        if (floor.empty()) return fail(folder + "/floor.txt has no floor for " + o.floor);
    }
    struct Worst { double rel = 0; int blk = 0, count = 0, first = -2; std::string all; std::vector<std::pair<int, double>> each; };
    std::map<std::string, Worst> by_name;
    std::string other_experts, other_tokens;
    std::map<int, std::vector<float>> want_ids;
    for (const Item& t : items) {
        if (t.name == "router.ids" && !load(t, &want_ids[t.blk])) return fail(t.file + " cannot be read");
    }
    for (const Item& t : items) {
        std::vector<float> want, got;
        if (!(t.name == "lm_head.out" && d.logits ? d.logits(&got) : d.tensor(t.name, t.blk, &got))) continue;
        if (!load(t, &want)) return fail(t.file + " cannot be read");
        if (got.size() != want.size()) return fail(t.name + " of layer " + std::to_string(t.blk) + ": " + std::to_string(got.size()) + " values instead of " + std::to_string(want.size()));
        if (t.flags) {  // which tokens the attention may read
            int differ = 0;
            for (std::size_t i = 0; i < want.size(); ++i) differ += (want[i] != 0) != (got[i] != 0);
            if (differ > 0) other_tokens += " " + std::to_string(t.blk) + ":" + std::to_string(differ);
            ++r.tensors;
            continue;
        }
        std::vector<float> ids;
        const std::vector<float>& order = want_ids[t.blk];
        if (!t.ints && (t.name == "router.weight" || (t.name.compare(0, 4, "exp_") == 0 && t.name != "exp_sum" && t.name != "exp_gu.in")) && !order.empty() && want.size() % order.size() == 0 && d.tensor("router.ids", t.blk, &ids) &&
            ids.size() == order.size()) {  // one row per expert: two experts of nearly the same weight can stand in the other order
            const std::size_t row = want.size() / order.size();
            const std::vector<float> as_given = got;
            for (std::size_t i = 0; i < order.size(); ++i) {
                const auto at = std::find(ids.begin(), ids.end(), order[i]);
                if (at != ids.end()) std::copy_n(as_given.begin() + (at - ids.begin()) * static_cast<std::ptrdiff_t>(row), row, got.begin() + static_cast<std::ptrdiff_t>(i * row));
            }
        }
        if (t.ints) {  // a choice: the order does not matter
            std::sort(want.begin(), want.end());
            std::sort(got.begin(), got.end());
            if (want != got) other_experts += " " + std::to_string(t.blk);
            ++r.tensors;
            continue;
        }
        double diff = 0, norm = 0;
        bool finite = true;
        for (std::size_t i = 0; i < want.size(); ++i) {
            finite = finite && std::isfinite(got[i]);
            diff += (static_cast<double>(got[i]) - want[i]) * (static_cast<double>(got[i]) - want[i]);
            norm += static_cast<double>(want[i]) * want[i];
        }
        const double rel = !finite ? 1e30 : norm > 0 ? std::sqrt(diff / norm) : std::sqrt(diff);
        Worst& w = by_name[t.name];
        ++w.count;
        ++r.tensors;
        char one[40];
        std::snprintf(one, sizeof(one), " %d:%.1e", t.blk, rel);
        w.all += one;
        if (rel >= w.rel) w.rel = rel, w.blk = t.blk;
        w.each.push_back({t.blk, rel});
        r.worst = std::max(r.worst, rel);
    }
    if (r.tensors == 0) return fail("the decoder handed out none of the tensors");
    int bad = 0;
    double limit = o.max_rel_l2;
    for (const auto& [name, w] : by_name) {
        if (floor.count(name) != 0) limit = std::max(limit, 3.0 * floor[name]);
    }
    for (auto& [name, w] : by_name) {
        for (const auto& [blk, rel] : w.each) {
            if (rel > limit && (w.first == -2 || (blk >= 0 && blk < w.first))) w.first = blk;
        }
        const bool ok = w.first == -2;
        bad += !ok;
        std::printf("GATE %s %s, step at position %d, %-14s %3d tensors, worst rel_l2 %.1e (layer %d)%s%s\n", ok ? "PASS" : o.must_be_equal ? "FAIL" : "NOTE", d.name.c_str(), position, name.c_str(), w.count, w.rel, w.blk,
                    floor.count(name) != 0 ? detail::floor_text(floor[name]).c_str() : "",
                    ok ? "" : (", first over the limit: layer " + std::to_string(w.first)).c_str());
        if (!o.per_layer.empty() && detail::listed(o.per_layer, name)) std::printf("GATE LAYERS %s, position %d, %s:%s\n", d.name.c_str(), position, name.c_str(), w.all.c_str());
    }
    if (bad > 0 && o.must_be_equal) r.passed = false, r.errors += bad;
    std::printf("GATE %s %s, step at position %d%s: %d of %zu tensors compared, worst rel_l2 %.1e, limit %.1e%s; other experts in layers:%s; other tokens selected (layer:tokens):%s\n", !r.passed ? "FAIL" : bad > 0 ? "NOTE" : "PASS", d.name.c_str(), position, whole ? " with the reference's experts for the whole text" : force_experts ? " with the reference's experts in this step" : "", r.tensors,
                items.size(), r.worst, limit, o.must_be_equal ? "" : " (reported only)", other_experts.empty() ? " none" : other_experts.c_str(), other_tokens.empty() ? " none" : other_tokens.c_str());
    std::fflush(stdout);
    return r;
}

// ============================================================================
// Distributions over a whole text
// ============================================================================
// KL(reference || decoder) and equal top tokens at P positions of a text, once with the decoder's own experts and once with the reference's experts, weighted with the
// decoder's own scores. With forced experts almost all of the deviation of rounded activations vanishes (measured by the Qwen4 reference: 16 bits 2e-8, 8 bits 1e-3), so a
// small error of a kernel cannot hide behind the near-ties of a router.
// folder: distribution.txt with T, first position, P, vocabulary; text.i32 [T]; experts.bin (Choices); logits.f32 [P][vocabulary], the reference's logits behind the
// positions first .. first + P - 1. Made by qwen4_experts_export.py --logits.
inline Report check_distribution(const Decoder& d, const std::string& folder, const Options& o = {}) {
    Report r;
    const auto fail = [&](const std::string& text) {
        std::printf("GATE FAIL %s: %s\n", d.name.c_str(), text.c_str());
        r.passed = false;
        ++r.errors;
        return r;
    };
    long long T = 0, first = 0, P = 0, V = 0;
    std::ifstream(folder + "/distribution.txt") >> T >> first >> P >> V;
    if (T < 1 || T > 1 << 20 || first < 0 || P < 1 || first + P > T || V < 2 || V > 1 << 24) return fail(folder + "/distribution.txt is missing or damaged");
    std::vector<std::int32_t> text(static_cast<std::size_t>(T));
    std::ifstream in(folder + "/text.i32", std::ios::binary);
    in.read(reinterpret_cast<char*>(text.data()), static_cast<std::streamsize>(4 * T));
    Choices choices;
    if (!in || !choices.load(folder + "/experts.bin") || choices.T < T) return fail(folder + ": the text or the experts cannot be read");
    if (!d.logits || !d.force_experts) return fail("needs logits() and force_experts()");
    const int step = std::max(1, o.group);
    for (const bool forced : {false, true}) {
        std::ifstream ref(folder + "/logits.f32", std::ios::binary);
        std::vector<float> want(static_cast<std::size_t>(V)), got;
        double sum = 0, most = 0;
        int same = 0, count = 0;
        long long at = 0;  // next position in logits.f32
        d.force_experts(-1, {}, {});
        if (!d.reset()) return fail(detail::why(d));
        for (long long t = 0; t < first + P; t += step) {
            const int n = static_cast<int>(std::min<long long>(step, first + P - t));
            if (forced) choices.apply(d, static_cast<int>(t), true, n);
            if (!d.feed(std::vector<int>(text.begin() + t, text.begin() + t + n))) return fail("position " + std::to_string(t) + ": " + detail::why(d));
            const long long last = t + n - 1;
            if (last < first) continue;
            if (last - first != at) ref.seekg((last - first) * V * 4);
            ref.read(reinterpret_cast<char*>(want.data()), static_cast<std::streamsize>(4 * V));
            at = last - first + 1;
            if (!ref || !d.logits(&got) || got.size() != want.size()) return fail("no logits for position " + std::to_string(last));
            const auto total = [](const std::vector<float>& l, double top) {
                double s = 0;
                for (float v : l) s += std::exp(v - top);
                return std::log(s) + top;
            };
            const int a = detail::best_of(want), b = detail::best_of(got);
            if (a < 0 || b < 0) return fail("logits that are not finite at position " + std::to_string(last));
            const double za = total(want, want[static_cast<std::size_t>(a)]), zb = total(got, got[static_cast<std::size_t>(b)]);
            double kl = 0;
            for (std::size_t i = 0; i < want.size(); ++i) {  // sum of p (log p - log q) - p + q: the same sum, but every term is at least 0, so that small values do not drown in rounding
                const double x = (got[i] - zb) - (want[i] - za), p = std::exp(want[i] - za);
                kl += p * (std::expm1(x) - x);
            }
            sum += kl;
            most = std::max(most, kl);
            same += a == b;
            ++count;
        }
        d.force_experts(-1, {}, {});
        const double mean = sum / std::max(count, 1);
        char limit[40];
        std::snprintf(limit, sizeof(limit), ", limit %.1e", o.max_kl);
        const bool good = !forced || mean <= o.max_kl;
        if (forced) r.kl = mean, r.same_top = static_cast<double>(same) / std::max(count, 1);
        if (!good && o.must_be_equal) r.passed = false, ++r.errors;
        std::printf("GATE %s %s, %d positions, %s: mean KL %.2e, largest %.2e, same top token %.2f%%%s\n", !forced ? "NOTE" : good ? "PASS" : o.must_be_equal ? "FAIL" : "NOTE", d.name.c_str(), count, forced ? "with the reference's experts and its own scores" : "with its own experts", mean, most,
                    100.0 * same / std::max(count, 1), forced ? limit : "");
        std::fflush(stdout);
    }
    return r;
}

// The usual test of a decoder: the distribution first, because its result decides how a differing token of the texts is judged.
inline Report check_all(const Decoder& d, const std::string& greedy_json, const std::string& distribution_folder, Options o = {}) {
    const Report q = check_distribution(d, distribution_folder, o);
    o.distribution = q.errors == 0 && q.kl <= o.max_kl ? 1 : 0;
    Report r = check_texts(d, greedy_json, o);
    r.kl = q.kl;
    r.same_top = q.same_top;
    r.errors += q.errors;
    r.passed = r.passed && q.passed;
    return r;
}

}  // namespace strata_gate
