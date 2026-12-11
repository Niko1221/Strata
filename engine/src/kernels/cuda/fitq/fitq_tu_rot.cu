// Thin TU wrapper compiling upstream fitq_rot.cu (Copyright 2026 Morrowmake, Apache-2.0) + host launchers.
#include "fitq_rot.cu"
#include "fitq_launch.cuh"

namespace strata::kernels::fitq_detail {

void launch_rot_2048_16(int T, const uint16_t* in, int ldi, int d,
                        const uint32_t* isign, int8_t* xq, int ldq,
                        float* xamax, int* xsum, cudaStream_t s) {
    // 512 float4 = 8192 B dynamic smem for d == 2048 fast path
    tf_fitq_rot_2048_16<<<T, 128, 8192, s>>>(in, ldi, d, isign, nullptr, 0, xq, ldq, xamax, xsum);
}

}  // namespace strata::kernels::fitq_detail
