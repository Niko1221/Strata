// Unit test of the ONE `--kv auto` rule (strata/core/ink_kv_rule.hpp): FP8 wherever the backend has FP8 K/V, FP16 where it has not, K8V8 / K8V4 never by the rule,
// and the start-up line.
#include <cstdio>
#include <string>

#include "strata/core/ink_kv_rule.hpp"

using namespace strata::core;

#define CHECK(c) do { if (!(c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); return 1; } } while (0)

int main() {
    // a backend with FP8 (CUDA, HIP, SYCL, Metal in the M5 Max set): FP8, whatever the card or the slot count is (the rule has no other input)
    {
        InkKvAutoIn in;
        const InkKvAutoOut o = ink_kv_auto_rule(in);
        CHECK(o.kind == InkKvKind::FP8 && o.why == "default");
        CHECK(std::string(ink_kv_kind_name(o.kind)) == "fp8");
    }
    // a backend without FP8 (Metal outside the M5 Max set): FP16, with its own sentence
    {
        InkKvAutoIn in; in.has_fp8 = false;
        const InkKvAutoOut o = ink_kv_auto_rule(in);
        CHECK(o.kind == InkKvKind::FP16 && o.why == "FP8 K/V is not available on this backend");
        in.no_fp8_why = "Metal stores FP8 K/V only in the M5 Max fast set";
        CHECK(ink_kv_auto_rule(in).why == "Metal stores FP8 K/V only in the M5 Max fast set");
        in.no_fp8_why = nullptr;
        CHECK(ink_kv_auto_rule(in).kind == InkKvKind::FP16 && !ink_kv_auto_rule(in).why.empty());
    }
    // K8V8 and K8V4 are never the rule's answer
    for (int fp8 = 0; fp8 < 2; ++fp8) {
        InkKvAutoIn in; in.has_fp8 = fp8 != 0;
        const InkKvKind k = ink_kv_auto_rule(in).kind;
        CHECK(k != InkKvKind::K8V8 && k != InkKvKind::K8V4);
    }
    // the names are the --kv words
    CHECK(std::string(ink_kv_kind_name(InkKvKind::FP16)) == "fp16");
    CHECK(std::string(ink_kv_kind_name(InkKvKind::K8V8)) == "k8v8");
    CHECK(std::string(ink_kv_kind_name(InkKvKind::K8V4)) == "k8v4");
    // the start-up line
    {
        const InkKvAutoOut o = ink_kv_auto_rule(InkKvAutoIn());
        CHECK(ink_kv_choice_line("cuda", o.kind, false, o.why) == "[kv] cuda: K/V cache fp8 (auto: default)");
        CHECK(ink_kv_choice_line("hip", InkKvKind::K8V4, true, "") == "[kv] hip: K/V cache k8v4 (--kv given)");
        InkKvAutoIn in; in.has_fp8 = false;
        const InkKvAutoOut f = ink_kv_auto_rule(in);
        CHECK(ink_kv_choice_line("metal", f.kind, false, f.why) == "[kv] metal: K/V cache fp16 (auto: FP8 K/V is not available on this backend)");
    }
    std::printf("ink_kv_rule_test: OK\n");
    return 0;
}
