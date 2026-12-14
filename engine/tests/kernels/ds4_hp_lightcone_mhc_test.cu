#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>
#include "strata/dsv41/ds4_hp_lightcone_mhc.cuh"

using namespace strata::dsv41::hp;

__global__ void test_mhc_lightcone_kernel(float* out4, float* out_score, int* out_flags) {
    // 1. Normal-range bit-exact parity (mix_num = 0)
    float a0 = 123.5f, a1 = -456.25f, a2 = 32768.0f, a3 = -32768.0f;
    mhc_guard_4(a0, a1, a2, a3, 0);
    out_flags[0] = (a0 == 123.5f && a1 == -456.25f && a2 == 32768.0f && a3 == -32768.0f) ? 1 : 0;

    // 2. Soft-clamp + NaN/Inf sanitization + L2 norm cap
    float b0 = NAN, b1 = INFINITY, b2 = -INFINITY, b3 = 500000.0f;
    mhc_guard_4(b0, b1, b2, b3, 1);
    out4[0] = b0;
    out4[1] = b1;
    out4[2] = b2;
    out4[3] = b3;
    float norm = sqrtf(b0 * b0 + b1 * b1 + b2 * b2 + b3 * b3);
    out_flags[1] = (isfinite(b0) && isfinite(b1) && isfinite(b2) && isfinite(b3) && norm <= kFourLaneNormCap + 1.0f) ? 1 : 0;

    // 3. Light-Cone score guard + causal-cone pruning + 2-step fail-open auto-reset
    out_score[0] = lightcone_score_guard(NAN);
    out_score[1] = lightcone_score_guard(42.5f);
    bool pruned = lightcone_can_prune(1.0f, 0.25f, 2.0f, 2.0f);     // 1.0 + 0.5 = 1.5 < 2.0 -> prune
    bool kept = !lightcone_can_prune(1.8f, 0.25f, 2.0f, 2.0f);      // 1.8 + 0.5 = 2.3 >= 2.0 -> keep
    LightConeState st{};
    lightcone_step_guard(st, true, false);  // finite, normal -> has_prev_q = 1
    lightcone_step_guard(st, true, true);   // fail-open #1 -> streak = 1
    int s1 = st.failopen_streak;
    lightcone_step_guard(st, true, true);   // fail-open #2 -> auto-reset!
    out_flags[2] = (pruned && kept && s1 == 1 && st.has_prev_q == 0 && st.failopen_resets == 1) ? 1 : 0;
}

int main() {
    float *d_out4 = nullptr, *d_score = nullptr;
    int* d_flags = nullptr;
    cudaMalloc(&d_out4, 4 * sizeof(float));
    cudaMalloc(&d_score, 2 * sizeof(float));
    cudaMalloc(&d_flags, 3 * sizeof(int));

    test_mhc_lightcone_kernel<<<1, 1>>>(d_out4, d_score, d_flags);
    cudaError_t err = cudaDeviceSynchronize();
    if (err != cudaSuccess) {
        std::fprintf(stderr, "CUDA error: %s\n", cudaGetErrorString(err));
        return 1;
    }

    float h_out4[4] = {}, h_score[2] = {};
    int h_flags[3] = {};
    cudaMemcpy(h_out4, d_out4, sizeof(h_out4), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_score, d_score, sizeof(h_score), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_flags, d_flags, sizeof(h_flags), cudaMemcpyDeviceToHost);

    cudaFree(d_out4);
    cudaFree(d_score);
    cudaFree(d_flags);

    bool ok = (h_flags[0] == 1 && h_flags[1] == 1 && h_flags[2] == 1 &&
               isinf(h_score[0]) && h_score[0] < 0.0f && h_score[1] == 42.5f);
    std::printf("ds4_hp_lightcone_mhc_test: flags=[%d,%d,%d] out4=[%.1f,%.1f,%.1f,%.1f] -> %s\n",
                h_flags[0], h_flags[1], h_flags[2],
                h_out4[0], h_out4[1], h_out4[2], h_out4[3],
                ok ? "ALL PASS" : "FAIL");
    return ok ? 0 : 1;
}
