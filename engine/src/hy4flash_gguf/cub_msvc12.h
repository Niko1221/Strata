// Include this BEFORE any <cub/...> header (hy4-flash GPU sampler, vision kernels).
//
// MSVC + CUDA 12.8 / 12.9, device pass for sm_100 and newer (sm_120 RTX 50): every CUB header pulls in CCCL's <cuda/ptx>, and that includes
// cuda/__ptx/instructions/generated/clusterlaunchcontrol.h, whose asm statements pass `reinterpret_cast<long2*>(...)->x` for a 64-bit "l" constraint. `long` is
// 32 bits on Windows (LLP64), so nvcc stops with "asm operand type size(4) does not match type/size implied by constraint 'l'" (10 errors, nothing else of
// ours is involved). CUDA 13.0 has the fix; Linux has a 64-bit `long`.
//
// Nothing of CUB (12.9) uses that header (it only declares cuda::ptx::clusterlaunchcontrol_try_cancel and friends, which no CUB algorithm calls), and neither do we, so
// the header's include guard is set here and the file is skipped. Verified with the owner PC's MSVC 2022 + CUDA 12.9.86 (cub/cub.cuh, the device radix sort and scan,
// block_reduce) for sm_120 and sm_120a.
#pragma once
#if defined(_MSC_VER) && defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ == 12) && (__CUDACC_VER_MINOR__ >= 8)
#ifndef _CUDA_PTX_GENERATED_CLUSTERLAUNCHCONTROL_H_
#define _CUDA_PTX_GENERATED_CLUSTERLAUNCHCONTROL_H_
#endif
#endif
