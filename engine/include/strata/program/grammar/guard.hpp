// include/strata/program/grammar/guard.hpp - one request's schema constraint, checked on the tokens a verify window drew.
//
// A byte-level automaton built from the request itself (the declared tools, or a JSON schema): no grammar language in
// between.  Guard::scan feeds the sampled tokens in order and reports the first one the schema refuses; the caller draws
// that row again under mask_bias() and hands the new token to take().  Nothing here knows a GPU or an OS.
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <set>
#include <string>
#include <string_view>
#include <vector>

namespace strata::program::grammar {

struct Vocab {
    std::vector<std::string> bytes;   ///< token id -> its text; empty: a control or unused token
    std::set<int32_t> ends;           ///< the tokens that finish generation
};

struct PackVocab {
    std::shared_ptr<const Vocab> vocab;
    int32_t think_open = -1, think_close = -1;   ///< the thinking tags' ids, or -1
    int32_t call_open = -1;                      ///< <tool_call>'s id, or -1
};

/// `vocab_json`: tokenizer/vocab.json (byte-level BPE spelling), `types_json`: tokenizer/token_type.json.
bool vocab_from_pack(std::string_view vocab_json, std::string_view types_json, size_t n_vocab,
                     const std::vector<int32_t>& end_ids, PackVocab& out, std::string& err);

struct Plan;    // the compiled request
struct State;   // where the text stands in it

class Guard {
public:
    explicit Guard(PackVocab vocab);
    ~Guard();
    /// `request`: {"kind":"tools"|"json_schema"|"json_object", ...} (serve/grammar.py).  `prompt` ends where generation
    /// starts.  False with `err` on an unusable request; tool_choice "none" leaves the guard off.
    bool begin(const std::string& request, const int64_t* prompt, size_t n_prompt, std::string& err);
    bool on() const { return on_; }
    /// A call or a JSON reply is being held now (no open thinking block, past the call's trigger).
    bool enforcing() const;
    /// Feeds out[0..rows) and returns the first refused row, or -1; the state has advanced over the rows before it.
    int scan(const int32_t* out, int rows);
    /// bias[id] = user_bias[id] (0 without one) where the next token may be id, else -inf.
    void mask_bias(const std::vector<float>& user_bias, std::vector<float>& bias);
    /// The token drawn under mask_bias().  False (and the guard turns itself off) if it is refused after all.
    bool take(int32_t token);
    int64_t windows() const { return windows_; }
    int64_t misses() const { return misses_; }
    double ms() const { return (double) ns_ / 1e6; }

private:
    bool feed(int32_t token);
    PackVocab pv_;
    std::unique_ptr<Plan> plan_;
    std::unique_ptr<State> st_;
    bool on_ = false, thinking_ = false;
    int64_t windows_ = 0, misses_ = 0, ns_ = 0;
};

}  // namespace strata::program::grammar
