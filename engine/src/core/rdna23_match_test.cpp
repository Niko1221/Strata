// src/core/rdna23_match_test.cpp - which cards STRATA_RDNA23 takes (rdna23_match_props, header only, no GPU): the RX 7900 XT and RX 7900 GRE, the Navi 22 desktop cards (RX 6700 XT, RX 6750 XT, RX 6700), and
// the Navi 21 desktop cards (RX 6800 XT, RX 6900 XT, RX 6800), by name; the PCI ID only when the runtime gives no model name.  The other parts that share
// the PCI IDs (0x73DF: RX 6800M, RX 6850M XT; 0x744C: RX 7900 XTX) are refused.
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

static Rdna23Props navi21_bytes(const char* name, uint16_t pci, int cus, unsigned long long bytes) {
    Rdna23Props p{};
    p.integrated = 0;
    p.warpSize = 32;
    p.gcnArchName = "gfx1030";
    p.multiProcessorCount = cus;
    p.totalGlobalMem = bytes;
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

static Rdna23Props navi10(const char* name, uint16_t pci, int cus = 18, unsigned long long gib = 8) {
    Rdna23Props p{};
    p.integrated = 0;
    p.warpSize = 32;
    p.gcnArchName = "gfx1010";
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
    // Navi 21, PCI 0x73BF: 6800 XT (36/72), 6900 XT (40/80) and 6800 (30/60) take the RDNA2 path; 17163091968 B is what HIP reports on Windows
    const unsigned long long navi21_16g = 17163091968ull;
    CHECK(rdna23_match_props(navi21_bytes("AMD Radeon RX 6800 XT", 0x73bf, 36, navi21_16g)) == Rdna23Card::Rx6700Xt);
    CHECK(rdna23_match_props(navi21_bytes("AMD Radeon RX 6800 XT", 0x73bf, 72, navi21_16g)) == Rdna23Card::Rx6700Xt);
    CHECK(rdna23_match_props(navi21_bytes("AMD Radeon RX 6800", 0x73bf, 30, navi21_16g)) == Rdna23Card::Rx6700Xt);
    CHECK(rdna23_match_props(navi21_bytes("AMD Radeon RX 6800", 0x73bf, 60, navi21_16g)) == Rdna23Card::Rx6700Xt);
    CHECK(rdna23_match_props(navi21_bytes("AMD Radeon RX 6900 XT", 0x73bf, 40, navi21_16g)) == Rdna23Card::Rx6700Xt);
    CHECK(rdna23_match_props(navi21_bytes("AMD Radeon RX 6900 XT", 0x73bf, 36, navi21_16g)) == Rdna23Card::None);   // wrong counts for 6900 XT
    CHECK(rdna23_match_props(navi21_bytes("AMD Radeon", 0x73bf, 36, navi21_16g)) == Rdna23Card::Rx6700Xt);
    CHECK(rdna23_match_props(navi21_bytes("AMD Radeon", 0x73bf, 40, navi21_16g)) == Rdna23Card::Rx6700Xt);   // the 6900 XT's counts
    CHECK(rdna23_match_props(navi21_bytes("AMD Radeon", 0x0000, 36, navi21_16g)) == Rdna23Card::None);
    CHECK(rdna23_match_props(navi21_bytes("AMD Radeon RX 6800 XT", 0x73bf, 36, 12ull << 30)) == Rdna23Card::None);   // not its memory
    // the 6800 XT's name on another arch is not enough
    Rdna23Props q = navi21_bytes("AMD Radeon RX 6800 XT", 0x73bf, 36, navi21_16g);
    q.gcnArchName = "gfx1031";
    CHECK(rdna23_match_props(q) == Rdna23Card::None);
    q.gcnArchName = "gfx1030:xnack-";
    CHECK(rdna23_match_props(q) == Rdna23Card::Rx6700Xt);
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
    // Navi 31, PCI 0x744C: RX 7900 XT and RX 7900 GRE (#10593)
    CHECK(rdna23_match_props(navi31("AMD Radeon RX 7900 XT", 0x744c, 84, 20)) == Rdna23Card::Rx7900Xt);
    CHECK(rdna23_match_props(navi31("AMD Radeon RX 7900 XTX", 0x744c, 96, 24)) == Rdna23Card::None);
    CHECK(rdna23_match_props(navi31("AMD Radeon RX 7900 XTX", 0x744c, 84, 20)) == Rdna23Card::None);   // by name, whatever the counts
    CHECK(rdna23_match_props(navi31("AMD Radeon RX 7900 GRE", 0x744c, 80, 16)) == Rdna23Card::Rx7900Gre);
    CHECK(rdna23_match_props(navi31("AMD Radeon RX 7900 GRE", 0x744c, 40, 16)) == Rdna23Card::Rx7900Gre);
    CHECK(rdna23_match_props(navi31("AMD Radeon", 0x744c, 40, 16)) == Rdna23Card::Rx7900Gre);
    CHECK(rdna23_match_props(navi31("AMD Radeon RX 7900 GRE", 0x744c, 84, 20)) == Rdna23Card::None);   // wrong counts for GRE
    CHECK(strata::core::rdna23_is_navi31(Rdna23Card::Rx7900Xt));
    CHECK(strata::core::rdna23_is_navi31(Rdna23Card::Rx7900Gre));
    CHECK(!strata::core::rdna23_is_navi31(Rdna23Card::Rx6700Xt));
    CHECK(rdna23_match_props(navi31("AMD Radeon", 0x744c, 84, 20)) == Rdna23Card::Rx7900Xt);
    CHECK(rdna23_match_props(navi31("AMD Radeon", 0x744c, 96, 24)) == Rdna23Card::None);       // the XTX's counts
    // Navi 21, PCI 0x73BF: 6800 XT (36/72), 6900 XT (40/80) and 6800 (30/60) take the RX 6700 XT's path
    CHECK(rdna23_match_props(navi21("AMD Radeon RX 6900 XT", 0x73bf)) == Rdna23Card::Rx6700Xt);
    CHECK(rdna23_match_props(navi21("AMD Radeon RX 6900 XT", 0x73bf, 80)) == Rdna23Card::Rx6700Xt);
    CHECK(rdna23_match_props(navi21("AMD Radeon RX 6800 XT", 0x73bf, 36)) == Rdna23Card::Rx6700Xt);
    CHECK(rdna23_match_props(navi21("AMD Radeon RX 6800 XT", 0x73bf, 40)) == Rdna23Card::None);   // wrong counts for 6800 XT
    CHECK(rdna23_match_props(navi21("AMD Radeon RX 6800", 0x73bf, 30)) == Rdna23Card::Rx6700Xt);
    CHECK(rdna23_match_props(navi21("AMD Radeon RX 6950 XT", 0x73a5)) == Rdna23Card::None);
    CHECK(rdna23_match_props(navi21("AMD Radeon", 0x73bf)) == Rdna23Card::Rx6700Xt);              // no model name: the PCI ID and the counts
    CHECK(rdna23_match_props(navi21("AMD Radeon", 0x73bf, 36)) == Rdna23Card::Rx6700Xt);          // the RX 6800 XT's counts
    CHECK(rdna23_match_props(navi21("AMD Radeon", 0x73bf, 30)) == Rdna23Card::Rx6700Xt);          // the RX 6800's counts
    CHECK(rdna23_match_props(navi21("AMD Radeon", 0x73df)) == Rdna23Card::None);                  // Navi 22's ID on gfx1030
    CHECK(rdna23_match_props(navi21("AMD Radeon RX 6900 XT", 0x73bf, 40, 12)) == Rdna23Card::None);   // the wrong memory
    q = navi21("AMD Radeon RX 6900 XT", 0x73bf);
    q.gcnArchName = "gfx1031";
    CHECK(rdna23_match_props(q) == Rdna23Card::None);                                             // the name on the wrong arch
    // Navi 21 RX 6800 (non-XT): 60 CUs (30 WGPs as HIP counts them on Linux), 16 GB; only by its own name or, with a generic name, by
    // the PCI ID and its counts.  The XT's name, a laptop name, the wrong memory or the wrong arch stay refused.
    CHECK(rdna23_match_props(navi21("AMD Radeon RX 6800", 0x73bf, 60)) == Rdna23Card::Rx6700Xt);
    CHECK(rdna23_match_props(navi21("AMD Radeon RX 6800", 0x0000, 30)) == Rdna23Card::Rx6700Xt);    // by name, no PCI ID needed
    CHECK(rdna23_match_props(navi21("AMD Radeon RX 6800", 0x73bf, 36)) == Rdna23Card::None);        // the 6800 XT's counts, the 6800's name
    CHECK(rdna23_match_props(navi21("AMD Radeon RX 6800", 0x73bf, 40)) == Rdna23Card::None);        // the 6900 XT's counts, the 6800's name
    CHECK(rdna23_match_props(navi21("AMD Radeon RX 6800 XT", 0x73bf, 30)) == Rdna23Card::None);     // an XT name with the 6800's counts
    CHECK(rdna23_match_props(navi21("AMD Radeon RX 6800M", 0x73bf, 30)) == Rdna23Card::None);       // a laptop name
    CHECK(rdna23_match_props(navi21("AMD Radeon RX 6800S", 0x73bf, 30)) == Rdna23Card::None);
    CHECK(rdna23_match_props(navi21("AMD Radeon RX 6800XT", 0x73bf, 30)) == Rdna23Card::None);      // the XT without its space
    CHECK(rdna23_match_props(navi21("AMD Radeon", 0x73bf, 60)) == Rdna23Card::Rx6700Xt);            // generic name: PCI ID and counts
    CHECK(rdna23_match_props(navi21("AMD Radeon Graphics", 0x73bf, 30)) == Rdna23Card::Rx6700Xt);
    CHECK(rdna23_match_props(navi21("AMD Radeon", 0x0000, 30)) == Rdna23Card::None);                // generic name, no PCI ID
    CHECK(rdna23_match_props(navi21("AMD Radeon RX 6800", 0x73bf, 30, 12)) == Rdna23Card::None);    // the wrong memory
    q = navi21("AMD Radeon RX 6800", 0x73bf, 30);
    q.gcnArchName = "gfx1031";
    CHECK(rdna23_match_props(q) == Rdna23Card::None);                                             // the name on the wrong arch
    q.gcnArchName = "gfx1030:xnack-";
    CHECK(rdna23_match_props(q) == Rdna23Card::Rx6700Xt);                                         // arch with a feature suffix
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
    // Navi 10 (gfx1010), PCI 0x731F: desktop RX 5700 (18/36 CUs) and RX 5700 XT (20/40 CUs), 8 GB
    CHECK(rdna23_match_props(navi10("AMD Radeon RX 5700", 0x731f, 18, 8)) == Rdna23Card::Rx5700);
    CHECK(rdna23_match_props(navi10("AMD Radeon RX 5700", 0x0000, 36, 8)) == Rdna23Card::Rx5700);
    CHECK(rdna23_match_props(navi10("AMD Radeon RX 5700 XT", 0x731f, 20, 8)) == Rdna23Card::Rx5700Xt);
    CHECK(rdna23_match_props(navi10("AMD Radeon RX 5700 XT", 0x0000, 40, 8)) == Rdna23Card::Rx5700Xt);
    CHECK(rdna23_match_props(navi10("AMD Radeon", 0x731f, 18, 8)) == Rdna23Card::Rx5700);
    CHECK(rdna23_match_props(navi10("AMD Radeon Graphics", 0x731f, 20, 8)) == Rdna23Card::Rx5700Xt);
    CHECK(rdna23_match_props(navi10("", 0x731f, 18, 8)) == Rdna23Card::Rx5700);
    CHECK(rdna23_match_props(navi10("AMD Radeon", 0x0000, 18, 8)) == Rdna23Card::None);
    CHECK(rdna23_match_props(navi10("AMD Radeon RX 5700 XT", 0x731f, 18, 8)) == Rdna23Card::None);   // XT name, non-XT counts
    CHECK(rdna23_match_props(navi10("AMD Radeon RX 5700", 0x731f, 20, 8)) == Rdna23Card::None);      // non-XT name, XT counts
    CHECK(rdna23_match_props(navi10("AMD Radeon RX 5700M", 0x731f, 18, 8)) == Rdna23Card::None);     // laptop refused
    CHECK(rdna23_match_props(navi10("AMD Radeon Pro W5700", 0x731f, 18, 8)) == Rdna23Card::None);    // workstation refused
    CHECK(rdna23_match_props(navi10("AMD Radeon RX 5700", 0x731f, 18, 6)) == Rdna23Card::None);      // wrong VRAM
    Rdna23Props n10 = navi10("AMD Radeon RX 5700", 0x731f, 18, 8);
    n10.gcnArchName = "gfx1010:xnack-";
    CHECK(rdna23_match_props(n10) == Rdna23Card::Rx5700);
    n10.gcnArchName = "gfx1012";
    CHECK(rdna23_match_props(n10) == Rdna23Card::None);
    CHECK(strata::core::rdna23_is_navi10(Rdna23Card::Rx5700));
    CHECK(strata::core::rdna23_is_navi10(Rdna23Card::Rx5700Xt));
    CHECK(!strata::core::rdna23_is_navi10(Rdna23Card::Rx6700Xt));
    CHECK(!strata::core::rdna23_is_navi22(Rdna23Card::Rx5700));
    if (fails == 0) std::printf("rdna23_match_test: ok\n");
    return fails == 0 ? 0 : 1;
}
