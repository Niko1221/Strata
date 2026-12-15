// src/core/rdna23_match_test.cpp - which cards STRATA_RDNA23 takes (rdna23_match_props, header only, no GPU): the RX 7900 XT and the Navi 22 desktop cards (RX 6700 XT, RX 6750 XT, RX 6700), by
// name; the PCI ID only when the runtime gives no model name.  The other parts that share the PCI IDs (0x73DF: RX 6800M, RX 6850M XT;
// 0x744C: RX 7900 XTX, RX 7900 GRE) are refused.
#include "strata/core/rdna23_opt.hpp"

#include <cstdio>

static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++fails; } } while (0)

using strata::core::Rdna23Card;
using strata::core::Rdna23Props;
using strata::core::rdna23_match_props;

static Rdna23Props navi22(const char* name, uint16_t pci, int cus = 40, unsigned long long gib = 12) {
    Rdna23Props p{};
    p.integrated = 0;
    p.warpSize = 32;
    p.gcnArchName = "gfx1031";
    p.multiProcessorCount = cus;
    p.totalGlobalMem = gib << 30;
    p.name = name;
    p.pci_device_id = pci;
    return p;
}

static Rdna23Props navi31(const char* name, uint16_t pci, int cus, unsigned long long gib) {
    Rdna23Props p{};
    p.integrated = 0;
    p.warpSize = 32;
    p.gcnArchName = "gfx1100";
    p.multiProcessorCount = cus;
    p.totalGlobalMem = gib << 30;
    p.name = name;
    p.pci_device_id = pci;
    return p;
}

int main() {
    // Navi 22, PCI 0x73DF: the desktop cards (6700 XT, 6750 XT, 6700), not the laptop ones
    CHECK(rdna23_match_props(navi22("AMD Radeon RX 6700 XT", 0x73df)) == Rdna23Card::Rx6700Xt);
    CHECK(rdna23_match_props(navi22("AMD Radeon RX 6750 XT", 0x73df)) == Rdna23Card::Rx6750Xt);
    CHECK(rdna23_match_props(navi22("AMD Radeon RX 6750 XT", 0x0000)) == Rdna23Card::Rx6750Xt);   // by name, no PCI ID needed
    CHECK(rdna23_match_props(navi22("AMD Radeon RX 6800M", 0x73df)) == Rdna23Card::None);
    CHECK(rdna23_match_props(navi22("AMD Radeon RX 6850M XT", 0x73df)) == Rdna23Card::None);
    // no model name from the runtime: the PCI ID stands in (as q4lite's guard)
    CHECK(rdna23_match_props(navi22("AMD Radeon", 0x73df)) == Rdna23Card::Rx6700Xt);
    CHECK(rdna23_match_props(navi22("AMD Radeon Graphics", 0x73df)) == Rdna23Card::Rx6700Xt);
    CHECK(rdna23_match_props(navi22("", 0x73df)) == Rdna23Card::Rx6700Xt);
    CHECK(rdna23_match_props(navi22("AMD Radeon", 0x0000)) == Rdna23Card::None);
    CHECK(rdna23_match_props(navi22("AMD Radeon", 0x73ff)) == Rdna23Card::None);   // RX 6600 XT's ID
    // Navi 22 RX 6700 (non-XT): 36 CUs (ROCm reports 18), 10 GB (reported 10720641024 bytes)
    Rdna23Props r = navi22("AMD Radeon RX 6700", 0x73df, 18, 10);
    r.totalGlobalMem = 10720641024ull;
    CHECK(rdna23_match_props(r) == Rdna23Card::Rx6700);
    CHECK(rdna23_match_props(navi22("AMD Radeon RX 6700", 0x73df, 36, 10)) == Rdna23Card::Rx6700);
    CHECK(rdna23_match_props(navi22("AMD Radeon", 0x73df, 18, 10)) == Rdna23Card::Rx6700);
    CHECK(rdna23_match_props(navi22("AMD Radeon", 0x0000, 18, 10)) == Rdna23Card::None);
    CHECK(rdna23_match_props(navi22("AMD Radeon RX 6700 XT", 0x73df, 18, 10)) == Rdna23Card::None);  // an XT name with the 6700's counts
    CHECK(rdna23_match_props(navi22("AMD Radeon RX 6700", 0x73df, 40, 12)) == Rdna23Card::None);     // the XT's counts, the 6700's name
    // the three Navi 22 cards take the RX 6700 XT's defaults and paths (generate.cpp's default list, rdna23_rx6700xt()); no other value does
    CHECK(strata::core::rdna23_is_navi22(Rdna23Card::Rx6700Xt));
    CHECK(strata::core::rdna23_is_navi22(Rdna23Card::Rx6750Xt));
    CHECK(strata::core::rdna23_is_navi22(Rdna23Card::Rx6700));
    CHECK(!strata::core::rdna23_is_navi22(Rdna23Card::Rx7900Xt));
    CHECK(!strata::core::rdna23_is_navi22(Rdna23Card::None));
    CHECK(rdna23_match_props(navi22("AMD Radeon RX 6750 XT", 0x73df, 18, 10)) == Rdna23Card::None);
    // Navi 31, PCI 0x744C: only the 7900 XT
    CHECK(rdna23_match_props(navi31("AMD Radeon RX 7900 XT", 0x744c, 84, 20)) == Rdna23Card::Rx7900Xt);
    CHECK(rdna23_match_props(navi31("AMD Radeon RX 7900 XTX", 0x744c, 96, 24)) == Rdna23Card::None);
    CHECK(rdna23_match_props(navi31("AMD Radeon RX 7900 XTX", 0x744c, 84, 20)) == Rdna23Card::None);   // by name, whatever the counts
    CHECK(rdna23_match_props(navi31("AMD Radeon RX 7900 GRE", 0x744c, 80, 16)) == Rdna23Card::None);
    CHECK(rdna23_match_props(navi31("AMD Radeon RX 7900 GRE", 0x744c, 84, 20)) == Rdna23Card::None);   // by name, whatever the counts
    CHECK(rdna23_match_props(navi31("AMD Radeon", 0x744c, 84, 20)) == Rdna23Card::Rx7900Xt);
    CHECK(rdna23_match_props(navi31("AMD Radeon", 0x744c, 96, 24)) == Rdna23Card::None);       // the XTX's counts
    // integrated, wave64, other arch: never
    Rdna23Props p = navi22("AMD Radeon RX 6700 XT", 0x73df);
    p.integrated = 1;
    CHECK(rdna23_match_props(p) == Rdna23Card::None);
    p = navi31("AMD Radeon RX 7900 XT", 0x744c, 84, 20);
    p.warpSize = 64;
    CHECK(rdna23_match_props(p) == Rdna23Card::None);
    p = navi31("AMD Radeon RX 7900 XT", 0x744c, 84, 20);
    p.gcnArchName = "gfx1101";
    CHECK(rdna23_match_props(p) == Rdna23Card::None);
    p.gcnArchName = "gfx1100:sramecc-:xnack-";
    CHECK(rdna23_match_props(p) == Rdna23Card::Rx7900Xt);
    if (fails == 0) std::printf("rdna23_match_test: ok\n");
    return fails == 0 ? 0 : 1;
}
