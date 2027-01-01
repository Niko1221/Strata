// src/kernels/cuda/hc_read_big.cuh - STRATA_HC_WIDE=3 and 4: the read of 9..32 tokens for cards with 100 units and more.  Included by hc_read.cu.
//
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Niko1221 and the Strata contributors
//
// Why: with WIDE=1 every `down` block fetches the residual and the pending write of its columns itself, 8 KB a token.  For 32 tokens that is 19 of the 24 MB
// that move from the L2 cache to the units, and no product starts before a tile of 8 tokens is complete.  Here
//   hc_norm3   one block a token: R' = R + bo * gate (written to R_out at once), x = R' * w_norm (to the scratch), rs, and the four inject products.
//   hc_down3   128 blocks: fetch only x, 4 KB a token, in column tiles of 256 that arrive in the background while the tile before is
//              multiplied.  All tokens of a block (up to 16) in one pass over the matrix rows, so each weight becomes a float once.
//   hc_mid3    one block a token: adds the sums of the 8 column chunks and makes the low-rank values.  WIDE=4 has no hc_mid3: there the 8 chunks of a row
//              group are a cluster and do it among themselves.
//   hc_up3     64 blocks of 256 threads that need half a unit each (x comes straight into registers, no pending write, no norm weights), so that they are on the
//              card, with their weights, while hc_down3 still runs.  For more than 16 tokens a warp uses each weight for two groups of 8.
// hc_down3 has a build of its own for 6, 8, 12 and 16 tokens a block, i.e. steps of 12, 16, 24 and 32 tokens compute nothing for nothing.
// The order of the sums is the one written at the top of hc_read.cu.  hc_down3 and hc_up3 may use up to 128 registers a thread.

constexpr int kDown3Fin = 2 * 8 * 32 * 4;   // two tokens a block x 8 column chunks x 32 rows
__host__ __device__ constexpr int down3_bytes(int tg) { return 3 * tg * 1024 + kDown3Fin + 32 * 1088; }
constexpr int kStU = kStQ + (kStD + HC + kStM) * 4;   // 480 bytes a token
__host__ __device__ constexpr int up3_bytes(int T) { return kUpW + T * kStU; }
static_assert(up3_bytes(32) <= 51200, "two hc_up3 blocks a unit");

__global__ void __launch_bounds__(1024, 1) hc_norm3_kernel(const HcArgs a) {
#if STRATA_HC_READ_BODY
    __shared__ float4 xs[D / 4];
    __shared__ float red[8][8], pin[HC][8], rsv[HC];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5, tok = blockIdx.x;
    // before the wait: constants.  This warp's inject product: row warp / 8, column chunk warp % 8
    float4 gn[2];
    uint2 iw[8];
#pragma unroll
    for (int m = 0; m < 2; ++m) gn[m] = __ldg(reinterpret_cast<const float4*>(a.wn) + t + 1024 * m);
    if (a.has_inj) {
        const int f = warp >> 3, kc = warp & 7;
        if (a.inj_bf) {
            const uint2* src = reinterpret_cast<const uint2*>(a.wi + (size_t) f * (D * 2) + kc * 2048) + lane;
#pragma unroll
            for (int s = 0; s < 8; ++s) iw[s] = __ldg(src + 32 * s);
        } else {
            const uint16_t* src = reinterpret_cast<const uint16_t*>(a.wi + (size_t) f * (D / 32 * 34) + kc * 1088 + (lane >> 3) * 34);
            const int sub = 1 + 2 * (lane & 7);
#pragma unroll
            for (int s = 0; s < 8; ++s) iw[s] = make_uint2(__ldg(src + 68 * s + sub) | (uint32_t) __ldg(src + 68 * s + sub + 1) << 16, __ldg(src + 68 * s));
        }
    }
    wait_then_trigger(a.trig);

    float4 r[2], b[2];
    float in[2], sp[2];
#pragma unroll
    for (int m = 0; m < 2; ++m) {
        const int col = 4 * (t + 1024 * m);
        r[m] = *reinterpret_cast<const float4*>(a.R + (long long) tok * a.sR + col);
        if (a.apply) {
            b[m] = *reinterpret_cast<const float4*>(a.bo + (long long) tok * a.sbo + (col & (N - 1)));
            in[m] = a.inj[(long long) tok * a.sinj + col / N];
        }
    }
#pragma unroll
    for (int m = 0; m < 2; ++m) {
        const int i = t + 1024 * m;
        float4 v = r[m];
        if (a.apply) {
            const float gw = 2.0f * sigmoid_f(in[m] / (float) HC);
            v.x = fmaf(b[m].x, gw, v.x); v.y = fmaf(b[m].y, gw, v.y);
            v.z = fmaf(b[m].z, gw, v.z); v.w = fmaf(b[m].w, gw, v.w);
            *reinterpret_cast<float4*>(a.R_out + (long long) tok * a.sRo + 4 * i) = v;
        }
        sp[m] = ssp4(v);
        const float4 x = make_float4(v.x * gn[m].x, v.y * gn[m].y, v.z * gn[m].z, v.w * gn[m].w);
        xs[i] = x;
        reinterpret_cast<float4*>(a.xn)[(size_t) tok * (D / 4) + i] = x;
    }
#pragma unroll
    for (int m = 0; m < 2; ++m) {   // warp sums of the squares; chunk of 1024 columns: t / 256 + 4 m
        const float v = tsum<1>(&sp[m], lane);
        if (lane == 0) red[(t >> 8) + 4 * m][warp & 7] = v;
    }
    __syncthreads();
    if (t < HC) {
        float ss = 0.0f;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            float s = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) s += red[2 * t + j][w];
            ss += s;
        }
        const float v = rms_inv(ss, a.eps);
        rsv[t] = v;
        a.rs[(long long) tok * a.srs + t] = v;
        a.mrs[(size_t) tok * HC + t] = v;
    }
    if (a.has_inj) {
        const float4* x4 = xs + (warp & 7) * 256 + lane;
        float acc = 0.0f;
#pragma unroll
        for (int s = 0; s < 8; ++s) {
            float4 w;
            if (a.inj_bf) {
                w = make_float4(__uint_as_float(iw[s].x << 16), __uint_as_float(iw[s].x & 0xffff0000u), __uint_as_float(iw[s].y << 16), __uint_as_float(iw[s].y & 0xffff0000u));
            } else {
                const uint32_t q = iw[s].x;
                const float d = half_f(iw[s].y);
                w = make_float4(d * (float) (int8_t) (q & 255u), d * (float) (int8_t) ((q >> 8) & 255u), d * (float) (int8_t) ((q >> 16) & 255u), d * (float) (int8_t) (q >> 24));
            }
            const float4 x = x4[32 * s];
            acc = fmaf(w.x, x.x, acc); acc = fmaf(w.y, x.y, acc);
            acc = fmaf(w.z, x.z, acc); acc = fmaf(w.w, x.w, acc);
        }
        const float v = tsum<1>(&acc, lane);
        if (lane == 0) pin[warp >> 3][warp & 7] = v;
        __syncthreads();
        if (t < HC) {
            float sum = 0.0f;
#pragma unroll
            for (int c = 0; c < HC; ++c) {
                float pv = 0.0f;
                pv += pin[t][2 * c]; pv += pin[t][2 * c + 1];
                sum = fmaf(rsv[c], pv, sum);
            }
            a.inj_out[(long long) tok * a.sio + t] = sum;
        }
    }
    done_trigger(a.trig);
#else
    (void) a;
#endif
}

// TG tokens a block, columns of chunk kc.  CL: the 8 chunks of a row group are a cluster, block k finishes the tokens k and k + 8 of the group.  Otherwise the
// sums go to `mixed`, which has room for exactly 8 x 256 a token and gets its real contents from hc_up3 at the end of this read.
template <int TG, bool CL>
__global__ void __launch_bounds__(512, 1) hc_down3_kernel(const HcArgs a) {
#if STRATA_HC_READ_BODY
    extern __shared__ __align__(16) uint8_t sm[];
    float4* const xs = reinterpret_cast<float4*>(sm);                       // three tiles of [token][2 steps of 128 columns]
    float* const fin = reinterpret_cast<float*>(sm + 3 * TG * 1024);
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int kc = (int) blockIdx.x & 7, rg = (int) blockIdx.x >> 3, base = (int) blockIdx.y * a.tgr, nt = min(a.tgr, a.T - base);
    uint8_t* const mine = sm + 3 * TG * 1024 + kDown3Fin + warp * 4 * 1088;
#pragma unroll
    for (int f = 0; f < 4; ++f) {
        const uint8_t* src = a.wd + (size_t) (rg * 32 + warp * 4 + f) * (D / 32 * 34) + kc * 1088;
        cp16(mine + f * 1088 + lane * 16, src + lane * 16);
        cp16(mine + f * 1088 + (lane + 32) * 16, src + (lane + 32) * 16);
        if (lane < 4) cp16(mine + f * 1088 + (lane + 64) * 16, src + (lane + 64) * 16);
    }
    cp_commit();
    if constexpr (CL) cl_arrive();   // every block of the cluster is there before one writes into another
    wait_then_trigger(a.trig);

    auto fetch = [&](int j) {   // tile j: columns 256 j .. of this chunk for all tokens of the block
        const float* src = a.xn + (size_t) base * D + kc * 1024 + j * 256;
#pragma unroll 1
        for (int i = t; i < nt * 64; i += 256) cp16(xs + (j % 3) * TG * 64 + i, src + (size_t) (i >> 6) * D + (i & 63) * 4);
        cp_commit();
    };
    fetch(0);
    fetch(1);
    fetch(2);
    float4 rs = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    const bool last = CL && warp < 2 && kc + 8 * warp < nt;   // this warp finishes a token
    if (last) rs = *reinterpret_cast<const float4*>(a.mrs + (size_t) (base + kc + 8 * warp) * HC);
    cp_wait<3>();
    __syncwarp();
#pragma unroll
    for (int f = 0; f < 4; ++f) {
        uint8_t* const r = mine + f * 1088;
        spread32(r, r + 32 * lane, r + 1024 + 2 * lane, lane);
    }
    __syncwarp();
    if constexpr (CL) cl_wait();

    float acc[4][TG];
#pragma unroll
    for (int f = 0; f < 4; ++f)
#pragma unroll
        for (int k = 0; k < TG; ++k) acc[f][k] = 0.0f;
    auto multiply = [&](int j) {
        const float4* tile = xs + (j % 3) * TG * 64 + lane;
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int s = 2 * j + h;
            float4 wv[4];
#pragma unroll
            for (int f = 0; f < 4; ++f) {
                const uint32_t q = *reinterpret_cast<const uint32_t*>(mine + f * 1088 + 128 * s + 4 * lane);
                const float d = half_f(*reinterpret_cast<const uint16_t*>(mine + f * 1088 + 1024 + 2 * (4 * s + (lane >> 3))));
                wv[f] = make_float4(d * (float) (int8_t) (q & 255u), d * (float) (int8_t) ((q >> 8) & 255u), d * (float) (int8_t) ((q >> 16) & 255u), d * (float) (int8_t) (q >> 24));
            }
#pragma unroll
            for (int k = 0; k < TG; ++k) {
                const float4 x = tile[k * 64 + 32 * h];
#pragma unroll
                for (int f = 0; f < 4; ++f) {
                    float z = acc[f][k];
                    z = fmaf(wv[f].x, x.x, z); z = fmaf(wv[f].y, x.y, z);
                    z = fmaf(wv[f].z, x.z, z); z = fmaf(wv[f].w, x.w, z);
                    acc[f][k] = z;
                }
            }
        }
    };
    cp_wait<2>();
    __syncthreads();   // tile 0 is there
    multiply(0);
    cp_wait<1>();
    __syncthreads();   // tile 1 is there and nobody reads tile 0 any more: tile 3 takes its place
    fetch(3);
    multiply(1);
    cp_wait<1>();
    __syncthreads();
    multiply(2);
    cp_wait<0>();
    __syncthreads();
    multiply(3);

    // at most 32 sums in one butterfly: all four rows, or two and two
    constexpr int RP = 4 * TG <= 32 ? 4 : 2, P = pow2_ceil(RP * TG);
#pragma unroll
    for (int f0 = 0; f0 < 4; f0 += RP) {
        float v[P];
#pragma unroll
        for (int i = 0; i < P; ++i) v[i] = i < RP * TG ? acc[f0 + i % RP][(i / RP) % TG] : 0.0f;
        const float z = tsum<P>(v, lane);
        const int i = tsum_token<P>(lane), k = i / RP;
        if (lane == tsum_lane<P>(i) && k < nt) {
            const int r = warp * 4 + f0 + i % RP;
            if constexpr (CL) *cl_at(&fin[((k >> 3) * 8 + kc) * 32 + r], (unsigned) (k & 7)) = z;
            else a.mixed[(long long) (base + k) * a.smx + kc * LR + rg * 32 + r] = z;
        }
    }
    if constexpr (CL) {
        cl_arrive();
        cl_wait();
    }
    if (last) {
        const int tok = base + kc + 8 * warp;
        const float* p = fin + warp * 256 + lane;
        const float rsv[HC] = {rs.x, rs.y, rs.z, rs.w};
        float sum = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c) {
            float pv = 0.0f;
            pv += p[2 * c * 32]; pv += p[(2 * c + 1) * 32];
            sum = fmaf(rsv[c], pv, sum);
        }
        float dx;
        const int qv = lo_quant(sum, dx);
        a.mlq[(size_t) tok * LR + rg * 32 + lane] = (int8_t) qv;
        if (lane == 0) a.mld[(size_t) tok * 8 + rg] = dx;
    }
    done_trigger(a.trig);
#else
    (void) a;
#endif
}

// one block a token
__global__ void __launch_bounds__(256) hc_mid3_kernel(const HcArgs a) {
#if STRATA_HC_READ_BODY
    wait_then_trigger(a.trig);
    const int t = threadIdx.x, lane = t & 31, tok = blockIdx.x;
    const float* const p = a.mixed + (long long) tok * a.smx + t;
    float v[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) v[j] = p[j * LR];
    const float4 r4 = *reinterpret_cast<const float4*>(a.mrs + (size_t) tok * HC);
    const float rsv[HC] = {r4.x, r4.y, r4.z, r4.w};
    float sum = 0.0f;
#pragma unroll
    for (int c = 0; c < HC; ++c) {
        float pv = 0.0f;
        pv += v[2 * c]; pv += v[2 * c + 1];
        sum = fmaf(rsv[c], pv, sum);
    }
    float dx;
    const int qv = lo_quant(sum, dx);
    a.mlq[(size_t) tok * LR + t] = (int8_t) qv;
    if (lane == 0) a.mld[(size_t) tok * 8 + (t >> 5)] = dx;
    done_trigger(a.trig);
#else
    (void) a;
#endif
}

// GR groups of 8 tokens a warp: 1 up to 16 tokens, 2 beyond.  Warp w: columns 8 (w % 4) .., groups w / 4 and w / 4 + 2.
template <int GR>
__global__ void __launch_bounds__(256, 2) hc_up3_kernel(const HcArgs a) {
#if STRATA_HC_READ_BODY
    extern __shared__ __align__(16) uint8_t sm[];
    const int T = a.T, t = threadIdx.x, lane = t & 31, warp = t >> 5, ub = blockIdx.x, d0 = ub * 32;
    uint8_t* const sq = sm + kUpW;
    float* const sd = reinterpret_cast<float*>(sq + T * kStQ);
    float* const srs = sd + T * kStD;
    float* const mix = srs + T * HC;
    // before the wait: this warp's 16 matrix rows
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int i = warp + 8 * j;
        const uint8_t* src = a.wu + (size_t) ((i >> 3) * N + d0 + (i & 7) * 4) * 272;
        uint8_t* dst = sm + i * 1088;
        cp16(dst + lane * 16, src + lane * 16);
        cp16(dst + (lane + 32) * 16, src + (lane + 32) * 16);
        if (lane < 4) cp16(dst + (lane + 64) * 16, src + (lane + 64) * 16);
    }
    cp_commit();
    wait_then_trigger(a.trig);

    const int g = lane >> 2, tig = lane & 3, col = (warp & 3) * 8 + g;
    float x[GR][2][HC];   // column `col` of the four streams, two tokens a group
#pragma unroll
    for (int q = 0; q < GR; ++q)
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int tok = ((warp >> 2) + 2 * q) * 8 + 2 * tig + j;
#pragma unroll
            for (int s = 0; s < HC; ++s) x[q][j][s] = tok < T ? a.xn[(size_t) tok * D + s * N + d0 + col] : 0.0f;
        }
    for (int i = t; i < T * 16; i += 256) cp16(sq + (i >> 4) * kStQ + (i & 15) * 16, a.mlq + (size_t) i * 16);
    if (t < T * 2) cp16(sd + (t >> 1) * kStD + (t & 1) * 4, a.mld + t * 4);
    if (t < T) cp16(srs + t * HC, a.mrs + t * HC);
    cp_commit();
    cp_wait<1>();
    __syncwarp();
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        uint8_t* const raw = sm + (warp + 8 * j) * 1088;
        uint8_t* const r = raw + (lane >> 3) * 272;
        spread32(raw, r + (lane & 7) * 32, r + 256 + 2 * (lane & 7), lane);
    }
    cp_wait<0>();
    __syncthreads();

    {
        const uint8_t* row[HC];
        uint4 dh[HC];
#pragma unroll
        for (int s = 0; s < HC; ++s) {
            row[s] = sm + (s * 32 + col) * 272;
            dh[s] = *reinterpret_cast<const uint4*>(row[s] + 256);
        }
        float lo[GR][HC][2], hi[GR][HC][2];   // a0 + a1 and a2 + a3
#pragma unroll
        for (int kh = 0; kh < 4; ++kh) {
            float cur[GR][HC][2];
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int bk = 2 * kh + j, off = bk * 32 + 4 * tig;
#pragma unroll
                for (int s = 0; s < HC; s += 2) {
                    const uint32_t a0 = *reinterpret_cast<const uint32_t*>(row[s] + off), a2 = *reinterpret_cast<const uint32_t*>(row[s] + off + 16);
                    const uint32_t a1 = *reinterpret_cast<const uint32_t*>(row[s + 1] + off), a3 = *reinterpret_cast<const uint32_t*>(row[s + 1] + off + 16);
                    const float dw0 = scale_at(dh[s], bk), dw1 = scale_at(dh[s + 1], bk);
#pragma unroll
                    for (int q = 0; q < GR; ++q) {
                        const int g0 = ((warp >> 2) + 2 * q) * 8, n = g0 + g, t0 = g0 + 2 * tig;
                        const uint32_t b0 = n < T ? *reinterpret_cast<const uint32_t*>(sq + n * kStQ + off) : 0u;
                        const uint32_t b1 = n < T ? *reinterpret_cast<const uint32_t*>(sq + n * kStQ + off + 16) : 0u;
                        const float dx0 = t0 < T ? sd[t0 * kStD + bk] : 0.0f, dx1 = t0 + 1 < T ? sd[(t0 + 1) * kStD + bk] : 0.0f;
                        int d[4] = {0, 0, 0, 0};
                        gr_mma_s8(d, a0, a1, a2, a3, b0, b1);
                        const float w00 = dw0 * dx0, w01 = dw0 * dx1, w10 = dw1 * dx0, w11 = dw1 * dx1;
                        cur[q][s][0] = fmaf(w00, (float) d[0], j == 0 ? 0.0f : cur[q][s][0]);
                        cur[q][s][1] = fmaf(w01, (float) d[1], j == 0 ? 0.0f : cur[q][s][1]);
                        cur[q][s + 1][0] = fmaf(w10, (float) d[2], j == 0 ? 0.0f : cur[q][s + 1][0]);
                        cur[q][s + 1][1] = fmaf(w11, (float) d[3], j == 0 ? 0.0f : cur[q][s + 1][1]);
                    }
                }
            }
#pragma unroll
            for (int q = 0; q < GR; ++q)
#pragma unroll
                for (int s = 0; s < HC; ++s)
#pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        if (kh == 0) lo[q][s][j] = cur[q][s][j];
                        else if (kh == 1) lo[q][s][j] = lo[q][s][j] + cur[q][s][j];
                        else if (kh == 2) hi[q][s][j] = cur[q][s][j];
                        else hi[q][s][j] = hi[q][s][j] + cur[q][s][j];
                    }
        }
#pragma unroll
        for (int q = 0; q < GR; ++q)
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int tok = ((warp >> 2) + 2 * q) * 8 + 2 * tig + j;
                if (tok < T) {
                    float sum = 0.0f;
#pragma unroll
                    for (int s = 0; s < HC; ++s) sum += __fmul_rn(x[q][j][s] * srs[tok * HC + s], sigmoid_f(lo[q][s][j] + hi[q][s][j]));   // x is R' * w_norm already
                    mix[tok * kStM + col] = sum / (float) HC;
                }
            }
    }
    __syncthreads();
    for (int tok = warp; tok < T; tok += 8) {
        const float xi = mix[tok * kStM + lane];
        a.mixed[(long long) tok * a.smx + d0 + lane] = xi;
        if (a.q8 != nullptr) q81_store(xi, reinterpret_cast<Q81Out*>(a.q8 + (long long) tok * a.sq8) + ub, lane);
    }
    done_trigger(a.trig);
#else
    (void) a;
#endif
}

bool clusters_fit(const void* kernel, dim3 grid, int threads, size_t bytes, cudaStream_t s) {   // is there a group of units that holds 8 such blocks?
    cudaLaunchAttribute at[1]{};
    at[0].id = cudaLaunchAttributeClusterDimension;
    at[0].val.clusterDim.x = 8;
    at[0].val.clusterDim.y = 1;
    at[0].val.clusterDim.z = 1;
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = grid;
    cfg.blockDim = dim3((unsigned) threads);
    cfg.dynamicSmemBytes = bytes;
    cfg.stream = s;
    cfg.attrs = at;
    cfg.numAttrs = 1;
    int n = 0;
    if (cudaOccupancyMaxActiveClusters(&n, kernel, &cfg) != cudaSuccess) { (void) cudaGetLastError(); return false; }
    return n >= 1;
}

template <int TG, int GR, bool CL>
bool launch_big(const HcArgs& h, const Card& card, cudaStream_t s) {
    constexpr int kD = down3_bytes(TG), kU = up3_bytes(32);
    static bool done_d[64] = {}, done_u[64] = {};
    const auto down = hc_down3_kernel<TG, CL>;
    const auto up = hc_up3_kernel<GR>;
    const dim3 grid(64u, 2u);
    if (kD > card.smem || kU > card.smem || !allow_smem(down, kD, done_d) || !allow_smem(up, kU, done_u)) return false;
    if (CL && !clusters_fit((const void*) down, grid, 256, (size_t) kD, s)) return false;
    if (!launch(hc_norm3_kernel, dim3((unsigned) h.T), 1024, 0, 1, s, h)) return false;
    // from here on the residual is written: no way back to the old kernels
    if (!launch(down, grid, 256, (size_t) kD, CL ? 8 : 1, s, h) || (!CL && !launch(hc_mid3_kernel, dim3((unsigned) h.T), 256, 0, 1, s, h)) ||
        !launch(up, dim3((unsigned) UP_BLOCKS), 256, (size_t) up3_bytes(h.T), 1, s, h))
        throw std::runtime_error("hc_read: a launch failed after the residual was written");
    return true;
}
// 9..32 tokens; false: nothing was launched
bool launch_big_any(HcArgs h, const FusedGrArgs* a, float* scratch, const Card& card, cudaStream_t s, bool cluster) {
    if (card.sms < 100 || h.T < 9 || h.T > 32) return false;
    for (int t = 0; t < h.T; ++t)
        if (a[t].lo == nullptr || a[t].lo != a[0].lo + (size_t) t * LR) return false;
    if (!al16(a[0].lo) || (h.apply && (!al16(h.R_out) || h.sRo % 4 != 0))) return false;
    // x fills the whole scratch; the low-rank values go where they belong, into the caller's workspace for them (76 of its 256 floats a token)
    h.xn = scratch;
    h.part = h.ssg = nullptr;
    h.mrs = a[0].lo;
    h.mld = h.mrs + (size_t) h.T * HC;
    h.mlq = reinterpret_cast<int8_t*>(h.mld + (size_t) h.T * 8);
    h.nz = 2;
    h.rounds = 1;
    h.rows = 32;
    h.nrg = 8;
    h.tgr = (h.T + 1) / 2;
    if (h.tgr <= 6) return cluster ? launch_big<6, 1, true>(h, card, s) : launch_big<6, 1, false>(h, card, s);
    if (h.tgr <= 8) return cluster ? launch_big<8, 1, true>(h, card, s) : launch_big<8, 1, false>(h, card, s);
    if (h.tgr <= 12) return cluster ? launch_big<12, 2, true>(h, card, s) : launch_big<12, 2, false>(h, card, s);
    return cluster ? launch_big<16, 2, true>(h, card, s) : launch_big<16, 2, false>(h, card, s);
}
