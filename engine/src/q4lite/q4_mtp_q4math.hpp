// src/q4lite/q4_mtp_q4math.hpp - the per-lane term of the Q4_G64 MTP GEMV with Q8_1 activations (k_mtp_q4_gemv_q8), shared by the kernel and its CPU unit test
// (tests/q4lite/q4_mtp_q4math_test.cpp).
//
// A Q4_G64 weight nibble holds q + 8 (q in [-7, 7]).  One 64-wide group belongs to 8 lanes (lane & 7), each lane holds 8 of its weights, and the Q8_1 block
// { qs[64], d, s = d * sum(qs over all 64) } is read whole by each of the 8 lanes.  For the group:
//   sum over the 8 lanes of isum_lane = sum((q + 8) * qs) = sum(q * qs) + 8 * sum(qs)
//   dot = eff * d * sum(q * qs) = eff * (d * sum_lanes(isum_lane) - 8 * s)
// The 8 of the bias is shared by the 8 lanes: each lane subtracts 8 / 8 = 1 times s, and the warp reduction adds the 8 lane terms up to "- 8 * s" per group.
// (REVIEW-STRIX M1 read `- xb.s` as a missing factor 8; it is not: the factor sits in the lane count.  The unit test and --mtp-q4-selftest prove the sum.)
#pragma once

#include <cmath>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define STRATA_MTP_Q4_HD __host__ __device__ __forceinline__
#else
#define STRATA_MTP_Q4_HD inline
#endif

namespace strata::q4lite {

constexpr int kMtpQ4NibbleBias = 8;
constexpr int kMtpQ4LanesPerGroup = 8;

// d * isum_lane - (bias / lanes) * s, as one fma
STRATA_MTP_Q4_HD float mtp_q4_lane_dot(float xd, int isum_lane, float xs) {
    constexpr float lane_bias = static_cast<float>(kMtpQ4NibbleBias) / static_cast<float>(kMtpQ4LanesPerGroup);
#if defined(__CUDACC__) || defined(__HIPCC__)
    return fmaf(xd, static_cast<float>(isum_lane), -lane_bias * xs);
#else
    return std::fma(xd, static_cast<float>(isum_lane), -lane_bias * xs);
#endif
}

}  // namespace strata::q4lite
