// metal/kernels/expert_tap.metal - the expert tap's one kernel (STRATA_EXPERT_TAP, off by default; engine/include/strata/core/expert_tap.hpp).
// Compiled only when the setting is there, so no other kernel library changes.
//
// Every layer's router (moe_route) writes its routed expert ids to the same buffer.  This copies them into that layer's slice of a
// log buffer, so the host can see which experts each layer of the window used.  It reads ids only and writes nothing the window
// computes with.
// (the runtime puts metal_stdlib in front of every library)
kernel void expert_tap_ids(device const int* src [[buffer(0)]], device int* dst [[buffer(1)]], constant uint& n [[buffer(2)]],
                           uint gid [[thread_position_in_grid]]) {
    if (gid < n) dst[gid] = src[gid];
}
