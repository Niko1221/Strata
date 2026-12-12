// Thin TU wrapper compiling upstream fitq_load.cu (Copyright 2026 Morrowmake, Apache-2.0) + host launchers.
#include "fitq_load.cu"
#include "fitq_launch.cuh"

namespace strata::kernels::fitq_detail {

void launch_repack(const uint32_t* src, int n, int k, int words, uint4* dst, cudaStream_t s) {
    const size_t total = size_t((n + 127) / 128) * size_t((k + 63) / 64) * size_t(words / 4) * 32u;
    const int blocks = static_cast<int>(std::min<size_t>((total + 255u) / 256u, 65535u));
    tf_fitq_repack<<<blocks, 256, 0, s>>>(src, n, k, words, dst);
}

void launch_repack_u8(const uint8_t* src, int n, int k, uint4* dst, cudaStream_t s) {
    const size_t total = size_t((n + 127) / 128) * size_t((k + 63) / 64) * 16u * 32u;
    const int blocks = static_cast<int>(std::min<size_t>((total + 255u) / 256u, 65535u));
    tf_fitq_repack_u8<<<blocks, 256, 0, s>>>(src, n, k, dst);
}

void launch_qplane(int code, const uint4* w, int n, int k, uint8_t* q, cudaStream_t s) {
    const int nwt = ((n + 127) / 128) * ((k + 63) / 64);
    const int warps_per_block = 256 / 32;
    const int blocks = std::min((nwt + warps_per_block - 1) / warps_per_block, 65535);
    switch (code) {
        case 0: tf_fitq_qplane_t2<<<blocks, 256, 0, s>>>(w, n, k, q); break;
        case 1: tf_fitq_qplane_t2p5<<<blocks, 256, 0, s>>>(w, n, k, q); break;
        case 2: tf_fitq_qplane_t3<<<blocks, 256, 0, s>>>(w, n, k, q); break;
        case 3: tf_fitq_qplane_t3p5<<<blocks, 256, 0, s>>>(w, n, k, q); break;
        case 4: tf_fitq_qplane_t4<<<blocks, 256, 0, s>>>(w, n, k, q); break;
        case 5: tf_fitq_qplane_t5<<<blocks, 256, 0, s>>>(w, n, k, q); break;
        case 6: tf_fitq_qplane_t6<<<blocks, 256, 0, s>>>(w, n, k, q); break;
        case 7: tf_fitq_qplane_plain8<<<blocks, 256, 0, s>>>(w, n, k, q); break;
        default: break;
    }
}

}  // namespace strata::kernels::fitq_detail
