// Included inside muse_impl.cuh after Tensor. Use the existing signed Q8
// activations and the original GGUF blocks, including in streamed FFNs.
#pragma once

bool muse_q4_hip_enabled(const Tensor& w) {
#ifdef __HIPCC__
    static const bool enabled = [] {
        const char* v = std::getenv("MUSE_HIP_Q4");
        return v && std::strcmp(v, "1") == 0;
    }();
    return enabled && w.type == T_Q4_K && w.shape[0] % 256 == 0;
#else
    (void) w;
    return false;
#endif
}

#ifdef __HIPCC__
// A 144-byte Q4_K block stores four pairs of 32 weights, with the even
// group in the low nibbles. The affine offset needs sum(x) for EACH group.
__device__ __forceinline__ float2 muse_q4_scale(const uint8_t* b, int j) {
    int sc, m;
    scale_min_k4(j, b + 4, sc, m);
    const __half* h = reinterpret_cast<const __half*>(b);
    return make_float2(__half2float(h[0]) * sc, __half2float(h[1]) * m);
}

// One wave per output row. Eight lanes fetch one superblock, each lane
// processing the same 16-column slice in both halves of a pair. Share
// the weight registers across short verification batches.
template<int Tokens>
__global__ void k_muse_q4_wave(const uint8_t* w, size_t stride, int ni, const int8_t* x,
                               const float* dx, float* y, int no, int nt,
                               const int16_t* xsum = nullptr) {
    const int row = blockIdx.x * 4 + threadIdx.x / 32;
    if (row >= no) return;
    const int t0 = blockIdx.y * Tokens;
    const int lane = threadIdx.x & 31;
    const int j = lane & 6, half = lane & 1, offset = 16 * half;
    float acc[Tokens] = {};
    for (int k = lane / 8; k < ni / 256; k += 4) {
        const uint8_t* b = w + (size_t) row * stride + 144 * k;
        const uint4 q = *reinterpret_cast<const uint4*>(b + 16 + 16 * j + offset);
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const float2 dm = muse_q4_scale(b, j + h);
            const unsigned mask = 0x0f0f0f0f;
            const int a = (q.x >> (4 * h)) & mask, c = (q.y >> (4 * h)) & mask;
            const int d = (q.z >> (4 * h)) & mask, e = (q.w >> (4 * h)) & mask;
#pragma unroll
            for (int t = 0; t < Tokens; ++t) {
                if (t0 + t >= nt) break;
                const size_t g = (size_t) (t0 + t) * (ni / 32) + k * 8 + j + h;
                const int4 v = *reinterpret_cast<const int4*>(x + g * 32 + offset);
                const int dot = __dp4a(a, v.x, __dp4a(c, v.y, 0)) + __dp4a(d, v.z, __dp4a(e, v.w, 0));
                // Keep each 16-element signed int16 half-sum separate through FP32 affine correction.
                // Null xsum fallback supports callers that pass only (x, dx) (e.g. unupdated graph capture).
                const int sum = xsum
                    ? static_cast<int>(xsum[g * 2 + half])
                    : (__dp4a(0x01010101, v.x, __dp4a(0x01010101, v.y, 0)) +
                       __dp4a(0x01010101, v.z, __dp4a(0x01010101, v.w, 0)));
                acc[t] += dx[g] * (dm.x * dot - dm.y * sum);
            }
        }
    }
#pragma unroll
    for (int t = 0; t < Tokens; ++t) {
        for (int s = 16; s; s >>= 1) acc[t] += __shfl_down_sync(0xffffffffu, acc[t], s);
        if (!lane && t0 + t < nt) y[(size_t) (t0 + t) * no + row] = acc[t];
    }
}

// Prompt tile: 32 rows x 32 tokens. Stage one superblock per row and
// token in LDS. Each thread computes a 2 x 4 tile. The column-major LDS
// layout gives adjacent lanes adjacent weight rows and broadcasts X.
__global__ void k_muse_q4_prompt(const uint8_t* w, size_t stride, int ni, const int8_t* x,
                                 const float* dx, const int16_t* xsum, float* y, int no, int nt) {
    __shared__ int qw[8][8][32], qx[8][8][32];
    __shared__ float2 dm[8][32], xs[8][32];
    const int id = threadIdx.x, r0 = blockIdx.x * 32, t0 = blockIdx.y * 32;
    const int slot = id / 4, pair = id & 3;
    const int r = id & 15, t = id / 16;
    float acc[2][4] = {};
    for (int k = 0; k < ni / 256; ++k) {
        // Clamp partial tiles to a real row/token. Only valid cells are stored.
        const uint8_t* b = w + (size_t) min(r0 + slot, no - 1) * stride + 144 * k;
        const uint32_t* qs = reinterpret_cast<const uint32_t*>(b + 16 + pair * 32);
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int j = 2 * pair + h;
            const size_t g = (size_t) min(t0 + slot, nt - 1) * (ni / 32) + k * 8 + j;
            const int* v = reinterpret_cast<const int*>(x + g * 32);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                qw[j][i][slot] = (qs[i] >> (4 * h)) & 0x0f0f0f0f;
                qx[j][i][slot] = v[i];
            }
            // Exact integer sum of the two signed int16 16-element halves (range [-4096, 4064]).
            const int sum = static_cast<int>(xsum[g * 2]) + static_cast<int>(xsum[g * 2 + 1]);
            dm[j][slot] = muse_q4_scale(b, j);
            xs[j][slot] = make_float2(dx[g], dx[g] * sum);
        }
        __syncthreads();
#pragma unroll 1
        for (int j = 0; j < 8; ++j) {
            int dot[2][4] = {};
#pragma unroll
            for (int i = 0; i < 8; ++i) {
#pragma unroll
                for (int a = 0; a < 2; ++a)
#pragma unroll
                    for (int u = 0; u < 4; ++u)
                        dot[a][u] = __dp4a(qw[j][i][r + 16*a], qx[j][i][t + 8*u], dot[a][u]);
            }
#pragma unroll
            for (int a = 0; a < 2; ++a) {
                const float2 coeff = dm[j][r + 16*a];
#pragma unroll
                for (int u = 0; u < 4; ++u) {
                    const float2 act = xs[j][t + 8*u];
                    acc[a][u] += coeff.x * act.x * dot[a][u] - coeff.y * act.y;
                }
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int a = 0; a < 2; ++a)
#pragma unroll
        for (int u = 0; u < 4; ++u)
            if (r0 + r + 16*a < no && t0 + t + 8*u < nt)
                y[(size_t) (t0 + t + 8*u) * no + r0 + r + 16*a] = acc[a][u];
}
#endif

void muse_q4_hip(const Tensor& w, const int8_t* x, const float* dx, const int16_t* xsum, float* y, int nt) {
#ifdef __HIPCC__
    if (!xsum) throw std::logic_error("muse_q4_hip requires precomputed 16-element activation half-sums");
    const int ni = (int) w.shape[0], no = (int) w.shape[1];
    if (nt <= 16) {
        const dim3 grid((no + 3) / 4, (nt + 3) / 4);
        if (nt == 1)
            k_muse_q4_wave<1><<<grid, 128>>>(w.d, w.row_bytes, ni, x, dx, y, no, nt, xsum);
        else
            k_muse_q4_wave<4><<<grid, 128>>>(w.d, w.row_bytes, ni, x, dx, y, no, nt, xsum);
    } else {
        const dim3 grid((no + 31) / 32, (nt + 31) / 32);
        k_muse_q4_prompt<<<grid, 128>>>(w.d, w.row_bytes, ni, x, dx, xsum, y, no, nt);
    }
    CK(cudaGetLastError());
#else
    // Unreachable: muse_q4_hip_enabled() always returns false on CUDA.
    (void) w; (void) x; (void) dx; (void) xsum; (void) y; (void) nt;
    std::abort();
#endif
}
