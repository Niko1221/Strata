// src/core/rdna23_match_test.cpp - which cards STRATA_RDNA23 takes (rdna23_match_props, header only, no GPU): the RX 7900 XT and the RX 6700 XT, by
// name; the PCI ID only when the runtime gives no model name.  The other parts that share the PCI IDs (0x73DF: RX 6750 XT, RX 6800M, RX 6850M XT;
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

static Rdna23Props navi21(const char* name, uint16_t pci, int cus = 40, unsigned long long gib = 16) {
    Rdna23Props p{};
    p.integrated = 0;
    p.warpSize = 32;
    p.gcnArchName = "gfx1030";
    p.multiProcessorCount = cus;
    p.totalGlobalMem = gib << 30;
    p.name = name;
    p.pci_device_id = pci;
    return p;
}

int main() {
    // Navi 22, PCI 0x73DF: only the 6700 XT
    CHECK(rdna23_match_props(navi22("AMD Radeon RX 6700 XT", 0x73df)) == Rdna23Card::Rx6700Xt);
    CHECK(rdna23_match_props(navi22("AMD Radeon RX 6750 XT", 0x73df)) == Rdna23Card::None);
    CHECK(rdna23_match_props(navi22("AMD Radeon RX 6800M", 0x73df)) == Rdna23Card::None);
    CHECK(rdna23_match_props(navi22("AMD Radeon RX 6850M XT", 0x73df)) == Rdna23Card::None);
    // no model name from the runtime: the PCI ID stands in (as q4lite's guard)
    CHECK(rdna23_match_props(navi22("AMD Radeon", 0x73df)) == Rdna23Card::Rx6700Xt);
    CHECK(rdna23_match_props(navi22("AMD Radeon Graphics", 0x73df)) == Rdna23Card::Rx6700Xt);
    CHECK(rdna23_match_props(navi22("", 0x73df)) == Rdna23Card::Rx6700Xt);
    CHECK(rdna23_match_props(navi22("AMD Radeon", 0x0000)) == Rdna23Card::None);
    CHECK(rdna23_match_props(navi22("AMD Radeon", 0x73ff)) == Rdna23Card::None);   // RX 6600 XT's ID
    // Navi 31, PCI 0x744C: only the 7900 XT
    CHECK(rdna23_match_props(navi31("AMD Radeon RX 7900 XT", 0x744c, 84, 20)) == Rdna23Card::Rx7900Xt);
    CHECK(rdna23_match_props(navi31("AMD Radeon RX 7900 XTX", 0x744c, 96, 24)) == Rdna23Card::None);
    CHECK(rdna23_match_props(navi31("AMD Radeon RX 7900 XTX", 0x744c, 84, 20)) == Rdna23Card::None);   // by name, whatever the counts
    CHECK(rdna23_match_props(navi31("AMD Radeon RX 7900 GRE", 0x744c, 80, 16)) == Rdna23Card::None);
    CHECK(rdna23_match_props(navi31("AMD Radeon RX 7900 GRE", 0x744c, 84, 20)) == Rdna23Card::None);   // by name, whatever the counts
    CHECK(rdna23_match_props(navi31("AMD Radeon", 0x744c, 84, 20)) == Rdna23Card::Rx7900Xt);
    CHECK(rdna23_match_props(navi31("AMD Radeon", 0x744c, 96, 24)) == Rdna23Card::None);       // the XTX's counts
    // Navi 21, PCI 0x73BF: only the 6900 XT (40 WGPs as HIP counts them on Linux, or 80 CUs); it takes the RX 6700 XT's path
    CHECK(rdna23_match_props(navi21("AMD Radeon RX 6900 XT", 0x73bf)) == Rdna23Card::Rx6700Xt);
    CHECK(rdna23_match_props(navi21("AMD Radeon RX 6900 XT", 0x73bf, 80)) == Rdna23Card::Rx6700Xt);
    CHECK(rdna23_match_props(navi21("AMD Radeon RX 6800 XT", 0x73bf, 36)) == Rdna23Card::None);
    CHECK(rdna23_match_props(navi21("AMD Radeon RX 6800 XT", 0x73bf, 40)) == Rdna23Card::None);   // by name, whatever the counts
    CHECK(rdna23_match_props(navi21("AMD Radeon RX 6800", 0x73bf, 30)) == Rdna23Card::None);
    CHECK(rdna23_match_props(navi21("AMD Radeon RX 6950 XT", 0x73a5)) == Rdna23Card::None);
    CHECK(rdna23_match_props(navi21("AMD Radeon", 0x73bf)) == Rdna23Card::Rx6700Xt);              // no model name: the PCI ID and the counts
    CHECK(rdna23_match_props(navi21("AMD Radeon", 0x73bf, 36)) == Rdna23Card::None);              // the RX 6800 XT's counts
    CHECK(rdna23_match_props(navi21("AMD Radeon", 0x73bf, 30)) == Rdna23Card::None);              // the RX 6800's counts
    CHECK(rdna23_match_props(navi21("AMD Radeon", 0x73df)) == Rdna23Card::None);                  // Navi 22's ID on gfx1030
    CHECK(rdna23_match_props(navi21("AMD Radeon RX 6900 XT", 0x73bf, 40, 12)) == Rdna23Card::None);   // the wrong memory
    Rdna23Props q = navi21("AMD Radeon RX 6900 XT", 0x73bf);
    q.gcnArchName = "gfx1031";
    CHECK(rdna23_match_props(q) == Rdna23Card::None);                                             // the name on the wrong arch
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
