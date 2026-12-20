// ---- the grouped dynamic 2-tap convolution over the block's rows
__global__ void conv_kernel(const float* __restrict__ x, const float* __restrict__ dyn, int dyn_stride, const float* __restrict__ base,
                            const float* __restrict__ resid, float* __restrict__ out, int rows, int H, int group) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * H) return;
    const int b = i / H, c = i % H;
    const int groups = H / group;
    float acc = 0.0f;
#pragma unroll
    for (int o = 0; o < 2; ++o) {
        // Meta pads with +0 before multiplying, including for row zero.
        const float k = base[o * H + c] + dyn[(size_t) b * dyn_stride + o * groups + c / group];
        const float v = b < o ? 0.0f : x[(size_t)(b-o)*H+c];
        const float term = __fmul_rn(k, v);
        acc = o ? __fadd_rn(acc, term) : term;
    }
    out[i] = resid ? resid[i] + acc : acc;
}
