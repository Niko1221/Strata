// Token-level tests. No tokenizer, weights, server or GPU required.
#include "strata/spec/repeated_edit.hpp"

#include <cstdio>

namespace {
using Edit = strata::spec::RepeatedEdit;
using Tokens = std::vector<int32_t>;
int errors = 0;
void check(bool ok, const char* name) {
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", name); ++errors; }
}

struct Sample {
    Tokens prompt, reply;
    void line(int tag, const Tokens& original, const Tokens& replacement) {
        Tokens prefix{90, tag, tag+1, tag+2, tag+3, tag+4, tag+5, tag+6, 40, 41, 42, 43};
        for (auto v : {&prompt, &reply}) v->insert(v->end(), prefix.begin(), prefix.end());
        prompt.insert(prompt.end(), original.begin(), original.end());
        reply.insert(reply.end(), replacement.begin(), replacement.end());
    }
    Tokens history(int trim = 0) const {
        Tokens h = prompt;
        h.insert(h.end(), reply.begin(), reply.end() - trim);
        return h;
    }
};

Sample sample(const Tokens& before, const Tokens& after, bool conflict = false) {
    Sample x;
    x.line(100, before, after);
    if (conflict) x.line(150, before, before);
    x.line(200, before, after);
    x.line(300, before, after);
    x.reply.resize(x.reply.size() - after.size());
    x.prompt.insert(x.prompt.end(), {90, 400, 401, 402, 403, 404, 405, 406, 407, 408, 409, 410, 411, 412, 413, 414});
    return x;
}

void fallback(const Sample& x, const char* name) {
    Tokens draft(16, 998);
    check(Edit(x.prompt.size()).propose(x.history(), 15, draft.data(), 8) == 0 && draft == Tokens(16, 998), name);
}
}  // namespace

int main() {
    const auto x = sample({50}, {60,61});
    auto h = x.history();
    Edit edit(x.prompt.size());
    Tokens d(16, 999);
    check(edit.propose(h, 7, d.data(), 7) == 0 && d == Tokens(16, 999), "wait for evidence of copying");
    check(edit.propose(h, 7, d.data(), 8) == 7 && d[0] == 60 && d[1] == 61 && d[2] == 90 && d[6] == 403 &&
          d[7] == 999, "two examples, substitution, literal continuation and bound");
    check(Edit(x.prompt.size()).propose(h, 100, d.data(), 0) == 15 && d.back() == 999, "wide window can skip a flank");
    check(edit.propose(h, 1, d.data(), 0) == 0 && edit.propose(h, 7, nullptr, 0) == 0, "invalid destination or cap");
    check(edit.propose(x.history(2), 7, d.data(), 8) == 7 && d[0] == 42 && d[2] == 60, "starts before replacement");
    h.reserve(h.capacity() + 10);
    h.push_back(60);
    check(edit.propose(h, 7, d.data(), 0) == 7 && d[0] == 61 && d[1] == 90, "partial replacement after reallocation");
    h.back() = 65;
    check(edit.propose(h, 7, d.data(), 0) == 0, "a different committed bridge vetoes the proposal");
    edit.observe(7, 7);
    edit.observe(6, 2);
    check(edit.windows == 2 && edit.accepted == 9 && edit.offered == 13, "count verified drafts only");
    for (int i = 0; i < 8; ++i) check(edit.propose(x.history(), 7, d.data(), 8) == 0, "cooldown");
    check(edit.propose(x.history(), 7, d.data(), 8) == 7, "recovery after cooldown");

    auto del = sample({51,52}, {});
    check(Edit(del.prompt.size()).propose(del.history(), 7, d.data(), 8) == 7 && d[0] == 90 && d[1] == 400, "deletion");
    auto ins = sample({}, {53});
    check(Edit(ins.prompt.size()).propose(ins.history(), 7, d.data(), 8) == 7 && d[0] == 53 && d[1] == 90, "insertion");
    auto one = x;
    one.reply.erase(one.reply.begin(), one.reply.begin() + 14);
    fallback(one, "a single observation is insufficient");
    auto mixed = x;
    mixed.reply[12] = 62;
    fallback(mixed, "two different edits");
    auto duplicate = x;
    duplicate.prompt.insert(duplicate.prompt.end(), x.reply.end() - 12, x.reply.end());
    fallback(duplicate, "ambiguous alignment");
    fallback(sample({50}, {60,61}, true), "unchanged occurrence contradicts the rule");
    fallback(sample({50}, {50}), "literal copy");
    fallback(sample({50}, {248044}), "control token in replacement");
    fallback(sample({-1}, {60}), "negative token in source");
    auto huge = x;
    huge.prompt.resize(131073);
    fallback(huge, "prompt outside supported range");
    check(Edit(100).propose({}, 7, d.data(), 8) == 0, "incomplete history");
    auto edge = sample({50}, {60,61});
    edge.prompt.resize(edge.prompt.size() - 16);  // the source occurrence reaches the prompt boundary
    fallback(edge, "source occurrence at prompt boundary");
    return errors ? 1 : 0;
}
