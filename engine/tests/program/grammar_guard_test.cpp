// grammar_guard_test - the schema constraint of a request, on a small vocabulary of single bytes plus the tags.
#include "strata/program/grammar/guard.hpp"

#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

using namespace strata::program::grammar;

static int fails = 0;
#define CHECK(x) do { if (!(x)) { std::printf("FAIL line %d: %s\n", __LINE__, #x); ++fails; } } while (0)

static PackVocab vocab() {   // ids 0..255: the bytes; 256 <tool_call> 257 </tool_call> 258 <think> 259 </think> 260 end
    auto v = std::make_shared<Vocab>();
    for (int b = 0; b < 256; ++b) v->bytes.push_back(std::string(1, (char) b));
    for (const char* t : {"<tool_call>", "</tool_call>", "<think>", "</think>", ""}) v->bytes.push_back(t);
    v->ends.insert(260);
    return PackVocab{v, 258, 259, 256};
}

/// Feeds the text (bytes, the tags as their tokens); true when all of it is allowed and, with `end`, it may finish.
static bool accepts(const std::string& request, const std::string& text, bool end = true) {
    PackVocab pv = vocab();
    Guard g(pv);
    std::string err;
    if (!g.begin(request, nullptr, 0, err)) { std::printf("begin: %s\n", err.c_str()); return false; }
    std::vector<int32_t> ids;
    for (size_t i = 0; i < text.size();) {
        size_t len = 1;
        int32_t id = (unsigned char) text[i];
        for (int32_t t = 256; t < 260; ++t)
            if (text.compare(i, pv.vocab->bytes[t].size(), pv.vocab->bytes[t]) == 0) { id = t; len = pv.vocab->bytes[t].size(); }
        ids.push_back(id);
        i += len;
    }
    if (end) ids.push_back(260);
    return g.scan(ids.data(), (int) ids.size()) < 0;
}

int main() {
    const std::string tools = R"({"kind":"tools","tool_choice":"auto","tools":[{"type":"function","function":{"name":"run","parameters":
        {"type":"object","properties":{"cmd":{"type":"string"},"n":{"type":"integer"},"bg":{"type":"boolean"},
        "level":{"enum":["low","high"]},"tags":{"type":"array","items":{"type":"string"}}},"required":["cmd"]}}}]})";
    auto call = [](const std::string& body) { return "<tool_call>\n<function=run>\n" + body + "</function>\n</tool_call>"; };
    auto par = [](const std::string& k, const std::string& v) { return "<parameter=" + k + ">\n" + v + "\n</parameter>\n"; };
    CHECK(accepts(tools, "plain text <b>, no call"));
    CHECK(accepts(tools, "ok\n" + call(par("cmd", "ls\n</x>\n\n-la"))));
    CHECK(accepts(tools, call(par("cmd", "a") + par("n", "-12") + par("bg", "True") + par("level", "high") + par("tags", "[\"a\", \"b\"]"))));
    CHECK(!accepts(tools, call("")));                                        // a required parameter is missing
    CHECK(!accepts(tools, call(par("cmd", "a") + par("cwd", "/"))));          // undeclared
    CHECK(!accepts(tools, call(par("cmd", "a") + par("cmd", "b"))));          // twice
    CHECK(!accepts(tools, call(par("cmd", "a") + par("n", "12x"))));
    CHECK(!accepts(tools, call(par("cmd", "a") + par("level", "urgent"))));
    CHECK(!accepts(tools, call(par("cmd", "a") + par("tags", "[1]"))));
    CHECK(!accepts(tools, "<tool_call>\n<function=rm>\n"));                  // unknown function
    CHECK(!accepts(tools, "<tool_call>\n<function=run>\n<parameter=cmd>\na"));   // cannot end inside a call
    CHECK(accepts(tools, call(par("cmd", "a")) + "\n" + call(par("cmd", "b"))));
    CHECK(accepts(tools, call("<parameter=cmd>\n</parameter>\n" + par("n", "1"))));   // an empty value, one newline
    CHECK(!accepts(tools, call("<parameter=cmd>\n</parameter>\n" + par("zz", "1"))));
    {   // the tag spelled in bytes, not as its token, is ordinary text
        Guard q(vocab());
        std::string e;
        CHECK(q.begin(tools, nullptr, 0, e));
        std::vector<int32_t> ids;
        for (const char c : std::string("write <tool_call>\n<function=rm> like that")) ids.push_back((unsigned char) c);
        ids.push_back(260);
        CHECK(q.scan(ids.data(), (int) ids.size()) < 0);
    }
    std::string required = tools;
    required.replace(required.find("\"auto\""), 6, "\"required\"");
    CHECK(!accepts(required, "hello", false));
    CHECK(!accepts(required, "", true));
    CHECK(accepts(required, call(par("cmd", "a"))));

    CHECK(accepts(tools, "<tool_call>\n<function=run>\n<parameter=cmd>\nls</parameter></function></tool_call>"));
    CHECK(accepts(tools, call("<parameter=cmd>\nls</parameter>" + par("n", "1"))));
    std::string object_auto = tools;
    object_auto.replace(object_auto.find("\"auto\""), 6, "{\"type\":\"auto\"}");
    CHECK(accepts(object_auto, "The answer is 4."));                          // an object that names no function forces nothing
    {   // a call the server already opened is held to the schema
        PackVocab pv = vocab();
        std::vector<int64_t> prompt = {256};
        for (const char c : std::string("\n<function=run>\n")) prompt.push_back((unsigned char) c);
        auto rest = [&](const std::string& text) {
            Guard q(pv);
            std::string e;
            if (!q.begin(required, prompt.data(), prompt.size(), e)) return false;
            std::vector<int32_t> ids;
            for (const char c : text) ids.push_back((unsigned char) c);
            ids.push_back(260);
            return q.scan(ids.data(), (int) ids.size()) < 0;
        };
        CHECK(rest("<parameter=cmd>\na\n</parameter>\n</function>\n</tool_call>"));
        CHECK(!rest("<parameter=zzz>\n"));
        CHECK(!rest("</function>\n</tool_call>"));                             // the required parameter is missing
    }
    CHECK(accepts(R"({"kind":"json_schema","schema":{"type":"object","properties":{"a":{"type":"integer"}},"additionalProperties":true}})",
                  "{\"a\":1,\"b\":2}"));
    CHECK(!accepts(R"({"kind":"json_schema","schema":{"type":"object","properties":{"a":{"type":"integer"}},"additionalProperties":true}})",
                   "{\"a\":\"x\"}"));
    CHECK(accepts(R"({"kind":"json_object"})", "{\"\\u00e9\":1,\"\\u00e8\":2}"));
    CHECK(accepts(R"({"kind":"json_object"})", "{\n" + std::string(40, ' ') + "\"a\": 1}"));
    const std::string js = R"({"kind":"json_schema","schema":{"type":"object","properties":{"a":{"enum":["banana"]},
        "n":{"type":"number"},"o":{"type":"object","properties":{"k":{"type":"null"}}}},"required":["a"],"additionalProperties":false}})";
    CHECK(accepts(js, "{\"a\": \"banana\", \"n\": -1.5e+3, \"o\": {\"k\": null}}"));
    CHECK(accepts(js, "{\"a\":\"banana\"}\n"));
    CHECK(!accepts(js, "{\"a\":\"apple\"}"));
    CHECK(!accepts(js, "{\"n\":1}"));
    CHECK(!accepts(js, "{\"a\":\"banana\",\"z\":1}"));
    CHECK(!accepts(js, "{\"a\":\"banana\",}"));
    CHECK(!accepts(js, "{\"a\":\"banana\"", true));
    CHECK(accepts(R"({"kind":"json_object"})", "{\"x\":[1,true,{\"y\":\"\\u00e9\\n\"}],\"z\":{}}"));
    CHECK(!accepts(R"({"kind":"json_object"})", "[1]"));
    CHECK(!accepts(R"({"kind":"json_object"})", "{\"x\":01}"));

    const std::string one = R"({"kind":"json_schema","schema":{"type":"object","properties":{"a":{"type":"null"}},"required":["a","ghost"]}})";
    CHECK(accepts(one, "{\"a\":null}"));                                        // an undeclared required name is not held
    CHECK(!accepts(one, "{\"a\":null,", false));                                // no key left: no comma either

    Guard g(vocab());                                                         // the mask after a miss
    std::string err;
    CHECK(g.begin(js, nullptr, 0, err));
    const int32_t open[] = {'{', '"', 'a', '"', ':', '"'};
    CHECK(g.scan(open, 6) < 0);
    std::vector<float> bias;
    g.mask_bias({}, bias);
    CHECK(bias['b'] == 0.0f && std::isinf(bias['x']) && std::isinf(bias[260]));
    CHECK(g.take('b') && g.enforcing());
    std::printf("grammar_guard_test: %d failures\n", fails);
    return fails != 0;
}
