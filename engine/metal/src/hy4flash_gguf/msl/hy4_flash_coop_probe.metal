// engine/metal/src/hy4flash_gguf/msl/hy4_flash_coop_probe.metal - runtime Metal 4 cooperative-tensor K4 layout probe.
//
// Used by probe_moe_mpp() to distinguish M5 (Apple10 Neural Accelerators with Metal 4 cooperative-tensor K4 layout)
// from M1-M4 Macs (which cleanly fall back to pure Metal 3 simdgroup_matrix hy4_flash_mm_* kernels without compiling
// MetalPerformancePrimitives into the main hy4-flash library).
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;

kernel void hy4_flash_coop_layout_16_64_32(device int* out [[buffer(0)]], ushort lane [[thread_index_in_simdgroup]]) {
    constexpr auto desc = matmul2d_descriptor(16, 64, 32, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto r = op.template get_right_input_cooperative_tensor<half, half, float>();
    for (uint16_t i = 0; i < r.get_capacity() && i < 128; ++i) {
        const auto ix = r.get_multidimensional_index(i);
        device int* o = out + (uint(lane) * 128u + uint(i)) * 4u;
        o[0] = ix[0];
        o[1] = ix[1];
        o[2] = int(r.get_capacity());
        o[3] = 0;
    }
}
#else
// Metal 3 has no matmul2d cooperative tensors: report a non-K4 layout so M1-M4 selects simdgroup_matrix.
kernel void hy4_flash_coop_layout_16_64_32(device int* out [[buffer(0)]], ushort lane [[thread_index_in_simdgroup]]) {
    for (uint i = 0; i < 128; ++i) {
        device int* o = out + (uint(lane) * 128u + i) * 4u;
        o[0] = int(i * 2u);
        o[1] = 0;
        o[2] = 4;
        o[3] = 0;
    }
}
#endif
