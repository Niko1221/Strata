// http: chat - ChatML rendering, thinking controls and UTF-8 sanitation for the HTTP server.
#pragma once

#include <cstddef>
#include <string>

#include "http/json.hpp"

namespace strata::nemotron {

/// Thinking controls of one /v1/chat/completions request (the model's template reads enable_thinking; its levels
/// are spelled as a token budget here, the way the Python serve spells reasoning_budget_tokens).
struct ThinkOpts {
    bool enable_thinking = true;
    int budget = 0;      ///< tokens of reasoning before the wrap-up closes <think>; 0 = no cap
};

/// Reads enable_thinking / reasoning_effort / reasoning_budget_tokens from the request root or its
/// chat_template_kwargs object.  On a bad value sets *err and returns the defaults.
ThinkOpts parse_think_opts(const JV& req, std::string* err);

std::string render_chat(const JV& messages, bool add_gen_prompt, bool enable_thinking = true);
size_t utf8_complete(const std::string& s);
std::string utf8_clean(const std::string& s);

}  // namespace strata::nemotron

