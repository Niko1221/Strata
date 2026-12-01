// The ONE K/V-cache type rule of the Inkling 2 Mini engine for `--kv auto` (the default). Every GPU backend calls it with what it can do, so the rule is stated once, is host-only and is
// unit-tested without a GPU (engine/tests/core/ink_kv_rule_test.cpp).
//
//   * FP8 (E4M3, one scale per position and head) on every card and every slot count where the backend can store FP8 K/V (CUDA, HIP, SYCL; Metal only in the M5 Max set, or with --kv fp8).
//   * FP16 where the backend cannot (Metal outside the M5 Max set).
//   * K8V8 (int8 K and V, same bytes as FP8) and K8V4 (4-bit V) are never chosen by the rule: they are opt-in (`--kv k8v8`, `--kv k8v4`, CUDA and CPU only).
//   * An explicit `--kv fp16|fp8|k8v8|k8v4` always wins (the backends do not call this function then).
// The measurements behind it: phaseA-tests/rel0224/ink-kv/RESULTS.md (teacher-forced KL against FP16 K/V 0.005, needles, quality suites, speed per card).
// One start-up line states the choice and the reason (ink_kv_choice_line).
#pragma once

#include <string>

namespace strata::core {

enum class InkKvKind { FP16 = 0, FP8 = 1, K8V8 = 2, K8V4 = 3 };

inline const char* ink_kv_kind_name(InkKvKind k) {
    switch (k) {
        case InkKvKind::FP16: return "fp16";
        case InkKvKind::FP8:  return "fp8";
        case InkKvKind::K8V8: return "k8v8";
        case InkKvKind::K8V4: return "k8v4";
    }
    return "fp16";
}

struct InkKvAutoIn {
    bool has_fp8 = true;                  // the backend can store the K/V as FP8 on this machine
    const char* no_fp8_why = "FP8 K/V is not available on this backend";   // said when it cannot
};

struct InkKvAutoOut {
    InkKvKind kind = InkKvKind::FP8;
    std::string why;                      // "default", or the sentence of a fallback
};

inline InkKvAutoOut ink_kv_auto_rule(const InkKvAutoIn& in) {
    InkKvAutoOut o;
    if (in.has_fp8) {
        o.kind = InkKvKind::FP8;
        o.why = "default";
    } else {
        o.kind = InkKvKind::FP16;
        o.why = in.no_fp8_why ? in.no_fp8_why : "FP8 K/V is not available on this backend";
    }
    return o;
}

// The one start-up line. `given` = the person passed --kv; `why` = the rule's reason (ignored when given).
inline std::string ink_kv_choice_line(const char* backend, InkKvKind kind, bool given, const std::string& why) {
    std::string s = "[kv] ";
    s += backend;
    s += ": K/V cache ";
    s += ink_kv_kind_name(kind);
    s += given ? " (--kv given)" : " (auto: " + why + ")";
    return s;
}

}  // namespace strata::core
