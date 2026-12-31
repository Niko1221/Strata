// Shared staging for a 64-row Q4 Lite projection. Each 2048-column row has eight
// chunks. The row starts on a 16-byte boundary even for 98-byte IQ3_XXS chunks.
#if defined(STRATA_RTX30_CUDA) && defined(STRATA_Q4_LITE) && !defined(__HIPCC__)
namespace {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
struct PrefillGroup {
    uint2 codes;
    float scale;
    float minimum;
};

// One lane supplies four codes from each half of a 32-value group.
template<int Type>
__device__ __forceinline__ PrefillGroup prefill_group(const uint8_t* block, int group, int lane,
                                                       const uint32_t* grid) {
    if constexpr (Type == kTypeQ4_K || Type == kTypeQ5_K) {
        float scale, minimum;
        decode_k4_scale_min(block + 4, group, scale, minimum);
        constexpr int offset = Type == kTypeQ5_K ? 48 : 16;
        const auto* data = block + offset + (group / 2) * 32 + lane * 4;
        const int shift = (group & 1) * 4;
        uint32_t lo = (smem_ld32_b2(data) >> shift) & 0x0f0f0f0fu;
        uint32_t hi = (smem_ld32_b2(data + 16) >> shift) & 0x0f0f0f0fu;
        if constexpr (Type == kTypeQ5_K) {
            const auto* high_bits = block + 16 + lane * 4;
            lo |= ((smem_ld32_b2(high_bits) >> group) & 0x01010101u) << 4;
            hi |= ((smem_ld32_b2(high_bits + 16) >> group) & 0x01010101u) << 4;
        }
        return {make_uint2(lo, hi), smem_ld_fp16_b2(block) * scale, smem_ld_fp16_b2(block + 2) * minimum};
    } else if constexpr (Type == kTypeIQ4_XS) {
        const uint32_t high = *reinterpret_cast<const uint16_t*>(block + 2);
        const uint32_t low = smem_ld32_b2(block + 4);
        const int scale = int(((low >> (4 * group)) & 15u) | (((high >> (2 * group)) & 3u) << 4)) - 32;
        const uint32_t codes = smem_ld32_b2(block + 8 + group * 16 + lane * 4);
        return {iq4nl_lut8(codes), smem_ld_fp16_b2(block) * float(scale), 0.0f};
    } else if constexpr (Type == kTypeIQ4_NL) {
        const auto* data = block + group * 18;
        return {iq4nl_lut8(smem_ld32_b2(data + 2 + lane * 4)), smem_ld_fp16_b2(data), 0.0f};
    } else {
        static_assert(Type == kTypeIQ3_XXS);
        const uint32_t aux = smem_ld32_b2(block + 66 + 4 * group);
        const auto* ids = block + 2 + 8 * group + lane;
        const int shift = 4 * (lane & 1);
        const uint32_t signs = aux >> (7 * (lane / 2));
        const uint32_t lo = apply_sign_nib4(grid[ids[0]], ksigns_iq2xs[signs & 127u] >> shift);
        const uint32_t hi = apply_sign_nib4(grid[ids[4]], ksigns_iq2xs[(signs >> 14) & 127u] >> shift);
        const float scale = smem_ld_fp16_b2(block) * 0.25f * float(2 * (aux >> 28) + 1);
        return {make_uint2(lo, hi), scale, 0.0f};
    }
}

#endif

template<int Type, int Tokens>
__global__ void __launch_bounds__(256, Tokens == 64 ? 2 : 1) ada_prefill_kernel(
        const uint8_t* weights, const Q81Block* xq, float* y, int tokens, int64_t ldy, float beta) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int bytes = int(chunk_bytes_of<Type>());
    constexpr int segments = (bytes + 15) / 16;
    constexpr int tiles = Tokens / 16;
    constexpr bool affine = Type == kTypeQ4_K || Type == kTypeQ5_K;
    static_assert(bytes * 8 % 16 == 0 && segments <= 16);
    __shared__ alignas(16) uint8_t staged[64][segments * 16];
    __shared__ alignas(16) uint4 inputs[Tokens][16];
    __shared__ alignas(16) __half scales[8][Tokens];
    __shared__ alignas(16) int16_t sums[affine ? 8 : 1][Tokens];
    __shared__ uint32_t grid[grid_u32_of<Type>()];
    const int tid = int(threadIdx.x);
    const int group = (tid % 32) / 4, lane = tid % 4;
    const int row = (tid / 64) * 16 + group;
    const int row_base = int(blockIdx.y) * 64;
    const int token_base = int(blockIdx.x) * Tokens;
    const int half_tile = ((tid / 32) & 1) * (Tokens / 2);
    float acc[tiles][4] = {};
    stage_type_grid<Type>(grid, tid, 256);

#pragma unroll 1
    for (int chunk = 0; chunk < 8; ++chunk) {
        // Each half warp copies the aligned span containing one packed chunk.
        // The only non-aligned lengths are 98 and 136, with maximum offsets
        // 14 and 8. Both spans stay inside the row, including the last chunk.
        const int offset = chunk * bytes;
        const int segment = tid % 16;
        if (segment < segments) {
#pragma unroll
            for (int r = tid / 16; r < 64; r += 16) {
                const auto* src = weights + (row_base + r) * (8 * bytes) + (offset & ~15) + segment * 16;
                const unsigned dst = unsigned(__cvta_generic_to_shared(&staged[r][segment * 16]));
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(src) : "memory");
            }
        }
        asm volatile("cp.async.commit_group;" ::: "memory");

        // XOR the group index with the token lane to distribute shared loads.
        for (int index = tid; index < Tokens * 8; index += 256) {
            const int token = index / 8, b = index % 8, col = b ^ (token % 8);
            if (token_base + token >= tokens) {
                scales[b][token] = __ushort_as_half(0);
                inputs[token][col] = inputs[token][8 + col] = make_uint4(0, 0, 0, 0);
                if constexpr (affine) sums[b][token] = 0;
                continue;
            }
            const Q81Block& x = xq[(token_base + token) * 64 + chunk * 8 + b];
            scales[b][token] = __low2half(x.ds);
            const auto* words = reinterpret_cast<const uint32_t*>(x.qs);
            inputs[token][col] = make_uint4(words[0], words[1], words[2], words[3]);
            inputs[token][8 + col] = make_uint4(words[4], words[5], words[6], words[7]);
            if constexpr (affine) {
                // A signed sum of 32 bytes fits in 16 bits. Keep the FP32 correction order.
                int sum = 0;
#pragma unroll
                for (int j = 0; j < 8; ++j) sum = __dp4a(0x01010101, int(words[j]), sum);
                sums[b][token] = int16_t(sum);
            }
        }
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        const int lead = offset & 15;
#pragma unroll
        for (int b = 0; b < 8; ++b) {
            const PrefillGroup a = prefill_group<Type>(&staged[row][lead], b, lane, grid);
            const PrefillGroup c = prefill_group<Type>(&staged[row + 8][lead], b, lane, grid);
            const int col = b ^ group;
#pragma unroll
            for (int i = 0; i < tiles; ++i) {
                const int token = half_tile + i * 8;
                const uint32_t* data = reinterpret_cast<const uint32_t*>(inputs[token + group]);
                int32_t dot[4] = {};
                mma_s8_m16n8k32(dot, a.codes.x, c.codes.x, a.codes.y, c.codes.y,
                                data[4 * col + lane], data[4 * (8 + col) + lane]);
                const int t = token + 2 * lane;
                const float2 dx = __half22float2(*reinterpret_cast<const __half2*>(&scales[b][t]));
                if constexpr (affine) {
                    const short2 q = *reinterpret_cast<const short2*>(&sums[b][t]);
                    const float x0 = dx.x * float(q.x), x1 = dx.y * float(q.y);
                    acc[i][0] = fmaf(-a.minimum, x0, acc[i][0]);
                    acc[i][1] = fmaf(-a.minimum, x1, acc[i][1]);
                    acc[i][2] = fmaf(-c.minimum, x0, acc[i][2]);
                    acc[i][3] = fmaf(-c.minimum, x1, acc[i][3]);
                }
                acc[i][0] = fmaf(a.scale * dx.x, float(dot[0]), acc[i][0]);
                acc[i][1] = fmaf(a.scale * dx.y, float(dot[1]), acc[i][1]);
                acc[i][2] = fmaf(c.scale * dx.x, float(dot[2]), acc[i][2]);
                acc[i][3] = fmaf(c.scale * dx.y, float(dot[3]), acc[i][3]);
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < tiles; ++i) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int t = token_base + half_tile + i * 8 + 2 * lane + (j & 1);
            if (t < tokens) {
                float& dst = y[int64_t(t) * ldy + row_base + row + (j / 2) * 8];
                dst = beta == 0.0f ? acc[i][j] : fmaf(beta, dst, acc[i][j]);
            }
        }
    }
#endif
}

template<int Type>
void launch_ada_prefill(const uint8_t* w, const Q81Block* xq, float* y, int64_t t, int64_t n,
                        int64_t ldy, float beta, cudaStream_t stream) {
    if (t >= 128)
        ada_prefill_kernel<Type, 128><<<dim3(unsigned((t + 127) / 128), unsigned(n / 64)), 256, 0, stream>>>(
            w, xq, y, int(t), ldy, beta);
    else
        ada_prefill_kernel<Type, 64><<<dim3(unsigned((t + 63) / 64), unsigned(n / 64)), 256, 0, stream>>>(
            w, xq, y, int(t), ldy, beta);
}
}  // namespace

bool dense_i8_ada_prefill(int type, const void* weights, int64_t t, int64_t n, int64_t k) {
    static const bool enabled = [] {
        const char* v = std::getenv("STRATA_PREFILL_DENSE_I8_TC");
        return v && std::strcmp(v, "2") == 0;
    }();
    if (!enabled || k != 2048 || t < 32 || t > 512 || n < 512 || n > 12288 || n % 64 ||
        !weights || (reinterpret_cast<uintptr_t>(weights) & 15)) return false;
    if (type != kTypeQ4_K && type != kTypeQ5_K && type != kTypeIQ4_NL &&
        type != kTypeIQ4_XS && type != kTypeIQ3_XXS) return false;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return false;
    static strata::core::PerDeviceFlag<> supported;
    return supported.get(dev, [](int device) {
        cudaDeviceProp p{};
        cudaFuncAttributes attr{};
        const bool ok = cudaGetDeviceProperties(&p, device) == cudaSuccess && p.major == 8 && p.minor == 9 &&
                        p.multiProcessorCount == 66 &&
                        cudaFuncGetAttributes(&attr, ada_prefill_kernel<kTypeQ4_K, 64>) == cudaSuccess &&
                        attr.binaryVersion >= 80 && attr.ptxVersion >= 80;
        if (!ok) (void) cudaGetLastError();
        return ok;
    });
}
#endif
