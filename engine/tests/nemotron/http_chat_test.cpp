// tests/nemotron/http_chat_test.cpp: thinking controls of the nemotron HTTP server (no GPU).
// render_chat(enable_thinking) and parse_think_opts (enable_thinking / reasoning_effort / reasoning_budget_tokens).
#include <cstdio>
#include <string>

#include "http/chat.hpp"
#include "http/json.hpp"

using namespace strata::nemotron;

namespace {

int g_fail = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        ++g_fail;
        std::printf("FAIL %s\n", what);
    }
}

JV parse(const std::string& text) {
    JP jp(text);
    return jp.value();
}

ThinkOpts opts(const std::string& body, std::string* err) {
    const JV req = parse(body);
    return parse_think_opts(req, err);
}

}  // namespace

int main() {
    // render_chat: the generation prompt follows the GGUF template's enable_thinking branch
    const JV msgs = parse(R"([{"role":"user","content":"hi"}])");
    const std::string prefix = "<|im_start|>user\nhi<|im_end|>\n";
    check(render_chat(msgs, true, true) == prefix + "<|im_start|>assistant\n<think>\n", "render on");
    check(render_chat(msgs, true, false) == prefix + "<|im_start|>assistant\n<think></think>", "render off");
    check(render_chat(msgs, false, true) == prefix, "render no generation prompt");
    check(render_chat(msgs, false, false) == prefix, "render no generation prompt (off)");

    std::string err;
    ThinkOpts o = opts(R"({"messages":[]})", &err);
    check(err.empty() && o.enable_thinking && o.budget == 0, "default");
    o = opts(R"({"chat_template_kwargs":{"enable_thinking":false}})", &err);
    check(err.empty() && !o.enable_thinking && o.budget == 0, "ctk enable_thinking false");
    o = opts(R"({"enable_thinking":"false"})", &err);
    check(err.empty() && !o.enable_thinking, "root enable_thinking string false");
    o = opts(R"({"reasoning_effort":"low"})", &err);
    check(err.empty() && o.enable_thinking && o.budget == 2048, "effort low");
    o = opts(R"({"chat_template_kwargs":{"reasoning_effort":"high"}})", &err);
    check(err.empty() && o.enable_thinking && o.budget == 8192, "effort high in ctk");
    o = opts(R"({"reasoning_effort":"medium"})", &err);
    check(err.empty() && o.budget == 8192, "effort medium -> high");
    o = opts(R"({"reasoning_effort":"xhigh"})", &err);
    check(err.empty() && o.budget == 16384, "effort xhigh");
    o = opts(R"({"reasoning_effort":"off"})", &err);
    check(err.empty() && !o.enable_thinking && o.budget == 0, "effort off");
    o = opts(R"({"reasoning_effort":"bogus"})", &err);
    check(!err.empty(), "unknown effort");
    o = opts(R"({"reasoning_effort":"low","reasoning_budget_tokens":32})", &err);
    check(err.empty() && o.enable_thinking && o.budget == 32, "budget overrides preset");
    o = opts(R"({"chat_template_kwargs":{"reasoning_effort":"xhigh","reasoning_budget_tokens":64}})", &err);
    check(err.empty() && o.budget == 64, "budget in ctk overrides preset");
    o = opts(R"({"enable_thinking":false,"reasoning_effort":"low"})", &err);
    check(err.empty() && !o.enable_thinking && o.budget == 0, "off wins over effort");
    o = opts(R"({"reasoning_budget_tokens":-1})", &err);
    check(!err.empty(), "negative budget");
    o = opts(R"({"chat_template_kwargs":"yes"})", &err);
    check(!err.empty(), "ctk not an object");
    o = opts(R"({"reasoning_budget_tokens":0})", &err);
    check(err.empty() && o.budget == 0, "budget 0 = no cap");
    o = opts(R"({"reasoning_effort":"on"})", &err);
    check(err.empty() && o.enable_thinking && o.budget == 0, "effort on = template default");

    if (g_fail == 0) std::printf("nemotron_http_chat_test: PASS\n");
    else std::printf("nemotron_http_chat_test: FAIL (%d)\n", g_fail);
    return g_fail == 0 ? 0 : 1;
}
