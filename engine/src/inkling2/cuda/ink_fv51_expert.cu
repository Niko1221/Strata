// Experimental packed FV51 expert projection. Input and weights use the rotated basis.
// The caller supplies one expert's packed tiles and its expanded codebook.
#include "ink_fv51_codec.h"

__device__ static float round_bf16(float value) {
    return __uint_as_float(ink2::fv51::round_bf16_bits(__float_as_uint(value)));
}

template<int Rate>
__device__ static void project(const unsigned char *packed, const float *alpha,
                               const float4 *codebook, const float *input, float *output,
                               int columns) {
    constexpr int symbols_per_tile = ink2::fv51::symbols_per_tile;
    constexpr int bytes_per_tile = 18 * Rate;
    const int row = blockIdx.x;
    const float scale = alpha[row];
    const unsigned char *row_tiles = packed + row * (columns / 576) * bytes_per_tile;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    float sum = 0.0f;
    for (int symbol = threadIdx.x; symbol < columns / 4; symbol += blockDim.x) {
        const auto *tile = row_tiles + (symbol / symbols_per_tile) * bytes_per_tile;
        const float4 values = codebook[ink2::fv51::state<Rate>(tile, symbol % symbols_per_tile)];
        const float4 activation = reinterpret_cast<const float4 *>(input)[symbol];
        sum = fmaf(round_bf16(scale * values.x), activation.x, sum);
        sum = fmaf(round_bf16(scale * values.y), activation.y, sum);
        sum = fmaf(round_bf16(scale * values.z), activation.z, sum);
        sum = fmaf(round_bf16(scale * values.w), activation.w, sum);
    }

    for (int offset = 16; offset > 0; offset /= 2) {
        sum += __shfl_down_sync(0xffffffffu, sum, offset);
    }
    if (blockDim.x == 32) {
        if (lane == 0) output[row] = sum;
        return;
    }

    __shared__ float warp_sums[4];
    if (lane == 0) warp_sums[warp] = sum;
    __syncthreads();
    if (threadIdx.x == 0) {
        const float pair = warp_sums[0] + warp_sums[1];
        output[row] = blockDim.x == 64 ? pair : pair + (warp_sums[2] + warp_sums[3]);
    }
}

__device__ static void project_dispatch(const unsigned char* packed, const float* alpha,
                                        const float4* codebook, const float* input, float* output,
                                        int columns, int rate) {
    switch (rate) {
        case 4: project<4>(packed, alpha, codebook, input, output, columns); break;
        case 5: project<5>(packed, alpha, codebook, input, output, columns); break;
        case 6: project<6>(packed, alpha, codebook, input, output, columns); break;
        case 7: project<7>(packed, alpha, codebook, input, output, columns); break;
        case 8: project<8>(packed, alpha, codebook, input, output, columns); break;
    }
}

// Launch with one block per output row and 32, 64, or 128 threads. Columns must be a
// multiple of 576 and the input pointer must be float4-aligned.
extern "C" __global__ __launch_bounds__(128)
void fv51_project(const unsigned char *packed, const float *alpha, const float4 *codebook,
                  const float *input, float *output, int columns, int rate) {
    project_dispatch(packed, alpha, codebook, input, output, columns, rate);
}

struct Fv51CudaProjection {
    const unsigned char* packed;
    const float* alpha;
    const float* input;
    float* output;
    int rate;
};

// Grid Y selects a routed expert. All experts share the codebook and the
// matrix dimensions; inputs and rate may differ by expert.
extern "C" __global__ __launch_bounds__(128)
void fv51_project_routed(const Fv51CudaProjection* batch, const float4* codebook, int columns) {
    const auto& job = batch[blockIdx.y];
    project_dispatch(job.packed, job.alpha, codebook, job.input, job.output, columns, job.rate);
}
