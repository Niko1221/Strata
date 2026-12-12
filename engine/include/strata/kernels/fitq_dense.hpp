#pragma once
#include <cstddef>
#include <cstdint>
#include <string>

namespace strata::kernels {

struct FitqDenseTensor {
    const void* w = nullptr;        // kernel-order warp tiles (t6: 12*32*16 B/tile, plain8: 16*32*16 B/tile)
    const uint16_t* srow = nullptr; // fp16 row scales [N]
    const uint32_t* isign = nullptr;// input sign bits [K/32]
    const uint32_t* osign = nullptr;// output sign bits [N/32] (optional)
    int N = 0;                      // output rows (multiple of 128)
    int K = 0;                      // input cols (2048 or 4096)
    int code = 6;                   // 6 = t6, 7 = plain8
    int rot_in = 2048;              // 2048 or 4096
    int rot_out = 128;              // 128
    int perm_in = 0;                // 0 = None, 3 = OutCols (GDN ssm_out input head perm)
    float g = 0.0f;                 // unit / (127 * sqrt(rot_in) * sqrt(rot_out))
    float c = 127.5f;               // code centre (127.5 for t6, 128.0 for plain8)
};

// Bytes required for kernel-order tiles of [N, K] with code (6=t6, 7=plain8).
size_t fitq_dense_tile_bytes(int N, int K, int code);

// Permute 128-row output blocks of packed tiles & fp16 srow in-place/out-of-place for GDN QkvVRows (mode=1) or GateRows (mode=2).
void fitq_dense_permute_128_blocks(const void* w_src, void* w_dst,
                                   const uint16_t* srow_src, uint16_t* srow_dst,
                                   int N, int K, int code, int mode, void* stream);

// Upload raw packed t6 or plain8 host bytes + fp16 s_row -> kernel-order tiles + optional 128-row GDN perm (out_perm: 0=None, 1=QkvVRows, 2=GateRows).
bool fitq_dense_upload_and_pack(const uint8_t* h_raw, size_t raw_bytes, const uint8_t* h_srow,
                                const uint8_t* h_osign, int N, int K, int code, int out_perm,
                                void* d_tiles_out, uint16_t* d_srow_out, uint32_t* d_osign_out,
                                void* d_stage, size_t stage_bytes, void* stream, std::string& err);

// Prefill: Y[T, N] (FP32, stride ldy) = X_f16[T, K] (FP16, stride ldx) @ W^T via cuBLAS INT8 (191 TOPS) + warp FWHT-128 epilogue.
// Reuses caller's Gemm scratch (>= 32 MiB) for d_W_s8 and d_X_s8 (zero extra VRAM!).
bool fitq_dense_prefill(const FitqDenseTensor& t,
                        const uint16_t* X_f16, int64_t ldx,
                        float* Y_f32, int64_t ldy, int64_t T,
                        void* gemm_scratch, size_t scratch_bytes,
                        void* cublas_handle, void* stream,
                        std::string& err);

// Decode/Verify (T = 1..64, 100% CUDA-graph safe):
// Step A (optional explicit pre-rotation for shared sign_in between wqkv and wg):
void fitq_rot_2048_f32(int T, const float* X_f32, const uint32_t* isign, int8_t* xq, int ldq, float* xamax, int* xsum, void* stream);
void fitq_dense_rot_f32(const FitqDenseTensor& t, const float* X_f32, int T, void* stream);

// Step B: run native FITQ decode kernel (t6/plain8) -> FP32 output.
// If reuse_rot is true, skips rotation and reads the already-rotated d_dec_x_ buffer.
// slot: 0 for main stream, 1 for concurrent side stream (separate 1 MiB BF16 temp).
void fitq_dense_decode(const FitqDenseTensor& t, const float* X_f32, float* Y_f32,
                       int T, bool reuse_rot, int slot, void* stream);

// Reset prefill rotation cache (call at start of chunk or when X memory is overwritten in place).
void fitq_dense_invalidate_cache();


// Micro-probe (~2 ms) of BF16-FP32acc Tensor Core TFLOPS on the current CUDA device.
// Returns measured TFLOPS (stock sm_86 ~35, gpu-unlock sm_86 ~108), or 0.0 on failure.
double fitq_probe_sm86_bf16_tflops();

}  // namespace strata::kernels
