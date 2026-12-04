// strata-inkling CUDA, hybrid placement: which lane computes the cold experts (the ones that are not on the card), decided by a short probe at the start.
//
// STRATA_INK_EXACT unset: the same few decode steps are timed with the CPU lane and with the card's own copy-in lane (the "exact" lane: the same bits as an all-resident run), once
// per lane, and the faster one is kept. The probe is noisy (the PC's own load moves the CPU lane's time by 10 to 30 %) and the old rule kept the CPU lane unless the copy-in lane was
// clearly (10 %) faster: on an RTX 5070 12 GB (Windows, SQ-10, drafter off, the published 0.2.24 packages) the probe measured the CPU lane at 9.0 to 9.5 ms and the copy-in lane at
// 8.6 ms (ratio 0.95), the old rule kept the CPU lane, and every start decoded 65-68 tok/s and 34.5 on a 4K document where the copy-in lane gives 73 and 56.4 (+11 to +64 %); with a
// busier PC the same card measured 12 against 8.6 and chose the copy-in lane. The rule below runs the probe three times, alternating the lanes (the median of each lane), and keeps the
// exact lane unless the CPU lane is clearly (10 %) faster; a tie goes to the exact lane.
//
// STRATA_INK_LANE_PROBE_OLD=1 brings the old rule back (one probe per lane, the CPU lane unless the copy-in lane is 10 % faster).
#pragma once

#include <algorithm>
#include <vector>

namespace strata::core {

/// The median of the timed probes of one lane (the middle one of an odd count, the mean of the two middle ones of an even count); 0 for no probe.
inline double ink_probe_median(std::vector<double> v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    return (n % 2) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

/// true: the cold experts are copied into the card and computed by its kernels (the exact lane); false: computed on the CPU where they are.
/// `t_cpu`, `t_card`: the probe's time per token with each lane. `old_rule`: STRATA_INK_LANE_PROBE_OLD=1.
inline bool ink_cold_lane_exact(double t_cpu, double t_card, bool old_rule) {
    if (old_rule) return t_card < 0.9 * t_cpu;
    return !(t_cpu < 0.9 * t_card);
}

}  // namespace strata::core
