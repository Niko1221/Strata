// ncx_kernels.hpp - host-callable launchers of the ncx kernels (ncx_kernels.cu)
#pragma once
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace ncx {

struct ExpDesc {
    const uint8_t* base;  // device pointer to the expert slab (w1 at +0, w2 at +w2off)
    uint32_t w2off;
    uint8_t c1, c2;
    uint16_t flags;       // bit0 w1 fwht128, bit1 w2 fwht128
};

struct ExpertScratch {
    float* zp = nullptr;  // [T,768]
    float* zh = nullptr;  // [T,768]
    float* h = nullptr;   // [P,4096]
    float* a = nullptr;   // [P,4096]
    float* y = nullptr;   // [P,768]
};

void launch_decode_bf16(int code, const uint8_t* src, int rows, int cols, bool fwht, const uint8_t* e8p,
                        __nv_bfloat16* out, cudaStream_t st);
void launch_decode_f32(int code, const uint8_t* src, int rows, int cols, bool fwht, const uint8_t* e8p, float* out,
                       cudaStream_t st);
void launch_gather_embed(const __nv_bfloat16* table, const int* d_ids, int T, int H, __nv_bfloat16* out, cudaStream_t st);
void launch_routed_experts(const ExpDesc* tab, const int* d_ids, const float* d_wts, const __nv_bfloat16* z, int T,
                           int K10, float clamp_scale, const uint8_t* e8p, ExpertScratch& sc, __nv_bfloat16* z_out,
                           cudaStream_t st);

}  // namespace ncx
