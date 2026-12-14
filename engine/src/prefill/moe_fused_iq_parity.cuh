#pragma once

__device__ int g_i8_parity = 0;
__device__ int g_i8_dp4a = 0;

__device__ __forceinline__ float i8_parity_div(float a, float b) {
#if defined(__HIPCC__)
    return a / b;
#else
    return __fdiv_rn(a, b);
#endif
}

__device__ __forceinline__ float i8_parity_d_inv(float amax) {
    return amax == 0.0f ? 0.0f : i8_parity_div(127.0f, amax);
}

__device__ __forceinline__ int i8_parity_code(float xi, float d_inv, float amax) {
    return amax == 0.0f ? 0 : (int) roundf(xi * d_inv);
}

__device__ __forceinline__ float i8_parity_scale(float amax, float d_inv) {
    return amax == 0.0f ? 0.0f : i8_parity_div(1.0f, d_inv);
}
__device__ __forceinline__ int i8_parity_dot32(const uint4& w0, const uint4& w1, const uint4& a0, const uint4& a1) {
    int s = STRATA_DP4A((int) w0.x, (int) a0.x, 0);
    s = STRATA_DP4A((int) w0.y, (int) a0.y, s);
    s = STRATA_DP4A((int) w0.z, (int) a0.z, s);
    s = STRATA_DP4A((int) w0.w, (int) a0.w, s);
    s = STRATA_DP4A((int) w1.x, (int) a1.x, s);
    s = STRATA_DP4A((int) w1.y, (int) a1.y, s);
    s = STRATA_DP4A((int) w1.z, (int) a1.z, s);
    s = STRATA_DP4A((int) w1.w, (int) a1.w, s);
    return s;
}
