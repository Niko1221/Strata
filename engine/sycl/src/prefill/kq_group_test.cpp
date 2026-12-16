// Pins the selection rule of include/strata/prefill/kq_group.hpp (host only, no device): which routed-expert layers take the grouped XMX
// product on Battlemage, and how many dequantized-expert slots the prompt path carves.  Layouts: the expert types of the intake fixtures
// (terminal/tools/qwen4_intake_fixtures) and of the headers of the published GGUFs.
#include "strata/prefill/kq_group.hpp"
#include <cstdio>
#include <vector>

namespace kg = strata::prefill::kq_group;

namespace {
struct Fmt { int gu_type, d_type; int64_t n_embd; };
int fails = 0;
void expect(bool got, bool want, const char* what) {
    if (got != want) { std::fprintf(stderr, "FAIL %s: got %d want %d\n", what, (int) got, (int) want); ++fails; }
}
std::vector<Fmt> layout(std::initializer_list<std::pair<int, int>> pairs, int64_t n_embd) {
    std::vector<Fmt> v;
    for (const auto& p : pairs) v.push_back({p.first, p.second, n_embd});
    return v;
}
// Every published build Strata offers on Intel Arc (and the ones it does not, from the same repos), from the GGUF headers at the pinned
// revisions: Flash-Next (ISTA GSQ-RCO, Swift 1.5, Coder, Gyro, Unsloth 38bb39 and v3.1 d96201, incl. UD-Q2_K_XL / UD-Q3_K_XL), Qwen4
// (Unsloth UD-* incl. UD-Q2_K_XL / UD-Q3_K_XL, ISTA GSQ-RCO IQ* / Q2_K_XL, SC117, UkisAI), Ornith, and the four kquants.
struct Build { const char* repo; const char* name; int64_t n_embd; bool kquants; std::vector<std::pair<int, int>> pairs; };
const std::vector<Build>& builds() {
    static const std::vector<Build> b = {
#include "kq_group_layouts.inc"
    };
    return b;
}
}  // namespace

int main() {
    // ggml types
    constexpr int Q8_0 = 8, Q2_K = 10, Q3_K = 11, Q4_K = 12, Q5_K = 13, Q6_K = 14, IQ2_XXS = 16, IQ2_XS = 17, IQ3_XXS = 18,
                  IQ1_S = 19, IQ4_NL = 20, IQ3_S = 21, IQ2_S = 22, IQ4_XS = 23, IQ1_M = 29, Q2_0 = 42;
    // STRATA_PF_KQ_GROUP as read: unset / other = -1 (the build's default), "0" = 0, "1" = 1
    expect(kg::env_value(nullptr) == -1, true, "env: unset");
    expect(kg::env_value("") == -1, true, "env: empty");
    expect(kg::env_value("0") == 0, true, "env: 0");
    expect(kg::env_value("1") == 1, true, "env: 1");
    expect(kg::env_value("x") == -1, true, "env: other");
    // the default build of the measurement: Windows, no oneMKL (Gemm::f16 = the engine's own XMX kernel)
    const bool gate_on = kg::gate(true, true, 0, -1, true);
    expect(gate_on, true, "gate: Battlemage, SG16 built, STRATA_PF_XMX unset, switch unset, own XMX GEMM (no oneMKL)");
    expect(kg::gate(true, true, 0, 1, true), true, "gate: STRATA_PF_KQ_GROUP=1, own XMX GEMM");
    expect(kg::gate(false, true, 0, -1, true), false, "gate: not Battlemage (Alchemist and other GPUs keep their path)");
    expect(kg::gate(true, false, 0, -1, true), false, "gate: no SG16 kernels in the binary");
    expect(kg::gate(true, true, 1, -1, true), false, "gate: STRATA_PF_XMX=1 decides alone");
    expect(kg::gate(true, true, 2, -1, true), false, "gate: STRATA_PF_XMX=2 decides alone");
    expect(kg::gate(true, true, 0, 0, true), false, "gate: STRATA_PF_KQ_GROUP=0");
    // a oneMKL build (Linux by default): not measured, so off unless STRATA_PF_KQ_GROUP=1
    expect(kg::gate(true, true, 0, -1, false), false, "gate: oneMKL build, switch unset: base path");
    expect(kg::gate(true, true, 0, 0, false), false, "gate: oneMKL build, STRATA_PF_KQ_GROUP=0");
    expect(kg::gate(true, true, 0, 1, false), true, "gate: oneMKL build, STRATA_PF_KQ_GROUP=1 (opt-in)");
    expect(kg::gate(true, true, 1, 1, false), false, "gate: oneMKL build, STRATA_PF_XMX=1 decides alone");
    expect(kg::gate(false, true, 0, 1, false), false, "gate: oneMKL build, not Battlemage");
    // the macro: this test is compiled the way the build defines STRATA_SYCL_NO_ONEMKL (CTest under -DSTRATA_SYCL_NO_ONEMKL=1 or not)
#if defined(STRATA_SYCL_NO_ONEMKL)
    expect(kg::gemm_own_xmx_build(), true, "build: STRATA_SYCL_NO_ONEMKL -> own XMX GEMM");
#else
    expect(kg::gemm_own_xmx_build(), false, "build: oneMKL -> not the own XMX GEMM");
#endif
    {   // a oneMKL build's kquants pack: 2 slots and no grouped layer by default
        const bool off = kg::gate(true, true, 0, -1, false);
        expect(kg::slots(0, off, off, 16, 2) == 2, true, "oneMKL build: slots 2");
        expect(kg::grouped(off, 10, 10, 2048), false, "oneMKL build: Q2_K/Q2_K not grouped");
    }

    // Flash-Next (2560 wide): ISTA IQ3_S / Swift / Coder IQ1_M, ISTA Q2_0, Unsloth UD-IQ4_XS / UD-Q2_K_XL / UD-Q4_K_XL / Q8_0, Gyro-S: base path
    const std::vector<std::vector<Fmt>> flash_next = {
        layout({{IQ3_S, IQ4_NL}, {IQ3_XXS, Q2_0}, {IQ2_S, IQ4_NL}, {IQ4_XS, Q2_0}}, 2560),
        layout({{Q2_0, Q2_0}}, 2560),
        layout({{IQ3_S, IQ4_NL}, {IQ4_XS, Q8_0}}, 2560),
        layout({{IQ2_XS, IQ4_NL}, {IQ3_XXS, IQ4_NL}}, 2560),
        layout({{Q4_K, 7}, {Q5_K, Q8_0}}, 2560),
        layout({{Q8_0, Q8_0}}, 2560),
        layout({{145, 146}}, 2560),
    };
    for (const auto& lay : flash_next) {
        expect(kg::any_layer_in_scope(lay), false, "Flash-Next layout in scope");
        for (const auto& f : lay) expect(kg::grouped(gate_on, f.gu_type, f.d_type, f.n_embd), false, "Flash-Next layer grouped");
        expect(kg::slots(0, gate_on, gate_on && kg::any_layer_in_scope(lay), 16, 2) == 2, true, "Flash-Next slots 2");
    }
    // Qwen4 (2048 wide) builds that are not the kquants: Unsloth UD-* / Q8_0, ISTA GSQ-RCO IQ2_S / IQ3_XXS / IQ3_S / Q2_K_XL (and UkisAI's,
    // SC117's): base path.  ISTA's Q2_0 DOWN matrices are not in scope.
    const std::vector<std::vector<Fmt>> qwen4_other = {
        layout({{Q4_K, Q5_K}, {Q4_K, Q6_K}, {Q5_K, Q6_K}}, 2048),
        layout({{IQ3_XXS, IQ3_S}, {IQ4_XS, Q4_K}, {IQ3_S, IQ4_XS}, {Q4_K, Q4_K}}, 2048),
        layout({{IQ1_S, IQ2_XXS}, {IQ1_M, IQ2_XXS}, {IQ2_XXS, IQ2_XS}}, 2048),
        layout({{IQ2_S, IQ3_S}, {IQ3_S, IQ3_S}, {IQ2_XXS, IQ3_S}, {IQ2_XS, IQ3_S}, {IQ1_S, IQ2_S}}, 2048),
        layout({{IQ2_S, Q2_0}, {IQ3_XXS, Q2_0}, {IQ2_XXS, Q2_0}}, 2048),
        layout({{Q8_0, Q8_0}}, 2048),
    };
    for (const auto& lay : qwen4_other) {
        expect(kg::any_layer_in_scope(lay), false, "Qwen4 non-kquants layout in scope");
        expect(kg::slots(0, gate_on, gate_on && kg::any_layer_in_scope(lay), 16, 2) == 2, true, "Qwen4 non-kquants slots 2");
    }
    // the kquants (2048 wide): GSQ-RCO-Q3_K_XXS's mixed layout, layer by layer
    const auto q3kxxs = layout({{Q2_K, Q2_K}, {Q2_0, Q2_K}, {Q2_K, Q3_K}, {Q2_0, Q2_0}, {Q2_0, Q4_K}, {Q3_K, Q3_K}, {Q4_K, Q4_K}}, 2048);
    expect(kg::any_layer_in_scope(q3kxxs), true, "Q3_K_XXS layout in scope");
    const bool want_q3kxxs[] = {true, true, true, true, true, true, false};
    for (size_t i = 0; i < q3kxxs.size(); ++i)
        expect(kg::grouped(gate_on, q3kxxs[i].gu_type, q3kxxs[i].d_type, q3kxxs[i].n_embd), want_q3kxxs[i], "Q3_K_XXS layer grouped");
    // GSQ-RCO-Q4_K_S: only its Q2_K / Q3_K layers; the IQ4_XS / Q4_K layers keep their path (the int8 chain)
    const auto q4ks = layout({{IQ4_XS, IQ4_XS}, {IQ4_XS, Q4_K}, {Q3_K, IQ4_XS}, {Q4_K, Q4_K}, {Q2_K, IQ4_XS}, {Q3_K, Q4_K}}, 2048);
    const bool want_q4ks[] = {false, false, true, false, true, true};
    for (size_t i = 0; i < q4ks.size(); ++i)
        expect(kg::grouped(gate_on, q4ks[i].gu_type, q4ks[i].d_type, q4ks[i].n_embd), want_q4ks[i], "Q4_K_S layer grouped");
    // GSQ-RCO-Q3_K_XL: an IQ4_XS gate/up with a Q3_K down is in scope (the down), IQ4_XS / IQ4_XS is not
    expect(kg::grouped(gate_on, IQ4_XS, Q3_K, 2048), true, "Q3_K_XL IQ4_XS/Q3_K grouped");
    expect(kg::grouped(gate_on, IQ4_XS, IQ4_XS, 2048), false, "Q3_K_XL IQ4_XS/IQ4_XS grouped");
    // slots: 16 for a kquants pack with the gate on; 2 with the gate off; 16 under STRATA_PF_XMX=1 whatever the pack
    expect(kg::slots(0, gate_on, gate_on && kg::any_layer_in_scope(q3kxxs), 16, 2) == 16, true, "kquants slots 16");
    expect(kg::slots(0, false, false, 16, 2) == 2, true, "kquants, gate off: slots 2");
    expect(kg::slots(1, false, false, 16, 2) == 16, true, "STRATA_PF_XMX=1: slots 16");
    expect(kg::slots(2, false, false, 16, 2) == 2, true, "STRATA_PF_XMX=2: slots 2");
    // the gate off: no layer grouped
    for (const auto& f : q3kxxs) expect(kg::grouped(false, f.gu_type, f.d_type, f.n_embd), false, "gate off: grouped");

    // the real layouts: a build is in scope exactly when it is one of the kquants; every other build carves the 2 slots and groups no layer
    int n_kq = 0, n_other = 0;
    for (const Build& b : builds()) {
        std::vector<Fmt> lay;
        for (const auto& p : b.pairs) lay.push_back({p.first, p.second, b.n_embd});
        const bool in = kg::any_layer_in_scope(lay);
        if (in != b.kquants) std::fprintf(stderr, "FAIL %s %s: in scope %d, kquants %d\n", b.repo, b.name, (int) in, (int) b.kquants);
        expect(in, b.kquants, "real layout: in scope exactly for the kquants");
        expect(kg::slots(0, gate_on, gate_on && in, 16, 2) == (b.kquants ? 16 : 2), true, "real layout: slots");
        int grouped = 0;
        for (const Fmt& f : lay) {
            const bool g = kg::grouped(gate_on, f.gu_type, f.d_type, f.n_embd);
            grouped += g;
            if (!b.kquants && g) std::fprintf(stderr, "FAIL %s %s: layer %d/%d grouped\n", b.repo, b.name, f.gu_type, f.d_type);
            if (!b.kquants) expect(g, false, "real layout outside the kquants: a layer grouped");
            // inside the kquants: only the Q2_K / Q3_K / Q2_0-gate/up pairs; IQ4_XS / Q4_K / Q5_K-only layers keep their path
            if (b.kquants) {
                const bool want = f.gu_type == Q2_K || f.gu_type == Q3_K || f.d_type == Q2_K || f.d_type == Q3_K || f.gu_type == Q2_0;
                expect(g, want, "kquants layer");
            }
        }
        if (b.kquants) { ++n_kq; expect(grouped > 0 && grouped < (int) lay.size(), true, "kquants: some pairs grouped, some not"); }
        else ++n_other;
    }
    expect(n_kq == 4, true, "the table holds the four kquants");
    expect(n_other >= 80, true, "the table holds the other published builds");
    std::printf("kq_group_test: %d real layouts (%d kquants, %d others)\n", n_kq + n_other, n_kq, n_other);
    if (fails) { std::fprintf(stderr, "kq_group_test: %d failures\n", fails); return 1; }
    std::printf("kq_group_test: ok\n");
    return 0;
}
