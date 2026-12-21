// src/q4lite/q4_rdna23.hpp - Per-device Real-Card Guard and config knobs for STRATA_RDNA23 (RX 7900 XT gfx1100 & RX 6700 XT / RX 6750 XT / RX 6700 gfx1031, all Navi 22).
//
// Off by default (STRATA_RDNA23=1 enables). When off or on any other GPU, existing code paths run 100% unchanged.
#pragma once

namespace strata::q4lite::gpu {

struct Rdna23DeviceConfig {
    bool active = false;
    bool is_rdna3 = false;   // RX 7900 XT (gfx1100)
    bool is_rdna2 = false;   // RX 6700 XT / RX 6750 XT / RX 6700 (gfx1031, Navi 22)
    bool exact = false;      // STRATA_RDNA23_EXACT=1
};

// Master env switch check (does not check device properties).
bool rdna23_master_enabled();
bool rdna23_exact_enabled();

// Per-device Real-Card Guard. Caches per device ordinal; prints one-line refusal to stderr once per unsupported device if STRATA_RDNA23=1.
Rdna23DeviceConfig rdna23_check_device(int dev);

// Fine-grained sub-knobs (all default ON when rdna23_check_device(dev).active == true; set env=0 to disable individually).
bool rdna23_cpu_moe_on(int dev);     // STRATA_RDNA23_CPU_MOE
bool rdna23_hc_on(int dev);          // STRATA_RDNA23_HC
bool rdna23_mtp_on(int dev);         // STRATA_RDNA23_MTP
bool rdna23_pf_direct_on(int dev);   // STRATA_RDNA23_PF_DIRECT
bool rdna23_pf_stage_on(int dev);    // STRATA_RDNA23_PF_STAGE
bool rdna23_rdna2_pf_on(int dev);    // STRATA_RDNA23_RDNA2_PF
// MiB the staged prefill asks for (STRATA_RDNA23_PF_STAGE_MB, default 160, at least 32): q4_engine.cu takes it, q4_main.cpp adds it to the VRAM reserve
int rdna23_pf_stage_mib();

}  // namespace strata::q4lite::gpu
