// gfx906_hc_dec.cuh - STRATA_GFX906_HC_DEC=1: the gfx906 BF16 hyper-connection read, two kernels with the
// weights read as 16-byte uint4 rows and the activations staged in swizzled shared memory.
//
// Included inside fused_gr.cu's anonymous namespace before launch_multi, so the geometry constants (N, HC, D, LR,
// PR), the helpers (warp_sum, sigmoidf_, unpack8, dot8u, gpu_stamp) and the norm kernels are in scope.  Built
// only on the gfx906 HIP compat build (STRATA_HIP_GFX906), for q4_lite's geometry (N 2048, HC 4, LR 256), and
// only used when STRATA_GFX906_HC_DEC=1 and the read is a BF16 one (the default gfx906 path).
//
// Why: the staged read (gr_norm_split_fast_kernel + gr_down_staged_kernel + gr_up_fast_kernel) runs 33 * (T/tg)
// down blocks; at T 1-2 the down kernel leaves most of the 60 CUs idle and the per-block weight loads are 4
// uint4 a lane per tile.  Measured (verify profile, ms/window over 30 GDN layers): down 0.84, up 0.68 for
// 4.2 MB each (~160-200 GB/s); a 4.2 MB streaming read of the same card reaches 750 GB/s with 240 blocks.
//
// The norm kernel before has already written xn = R' * w_norm * rs into m.xn and rs into a.rs[c], so:
//   g906_down_kernel<T>: grid (RG + 1, NKC) = (17, 8) = 136 blocks, 256 threads, shared xs[T][256] float4
//     (4 KB a token, swizzled).  Block (rg, kc) owns the column chunk kc * 1024 .. +1023 and 16 rows rg*16 .. +15
//     (the last rg group: the HC bf16 inject rows); a logical warp owns 2 rows, each read as 4 uint4 a lane
//     (512 bytes a warp instruction) and issued before the xs staging so the weight loads overlap the staging
//     and its barrier; the chunk partials go to g906_part[k][chunk][row].
//   g906_up_kernel: grid N / UPC = 256 blocks, 256 threads, UPC = 8 (32 rows a block, one row a group, 84
//     VGPRs, 3 blocks a CU; the 64-row block was 124 VGPRs, 2 blocks a CU, 120 slots for 128 blocks).
//     Every block builds lo[T][256] in shared memory from g906_part (swizzled float4), block 0 also writes a.lo
//     and a.inject_out; then a logical warp owns 8 of the block's 32 up rows (HC * UPC) and dots lo, and the
//     block writes mixed = mean_c gs.
// T == 1 fuses the norm into the down block (the same rs and xn bitwise), so the read is two kernels; T >= 2
// keeps the separate gr_norm_split_fast_kernel (its per-block stream reads are cheaper than repeating the norm
// in all 136 down blocks).  Every path is bitwise the same as the 1204 gfx906 read; g906::check() still
// compares the read against the plain read with the 1e-4 tolerance at startup (direct call and captured graph).

#if defined(STRATA_HIP_GFX906)

// defined right after this include (the plain read the startup check compares against)
void launch_multi(const GrMulti& m, int variant, cudaStream_t st, unsigned long long* stamp_buf, int stamp_i0, bool v70,
                  bool g906_ok);

namespace g906 {

constexpr int KC = 1024;                  // columns per down block
constexpr int NKC = D / KC;               // 8 chunks
constexpr int RB = 16;                    // down rows per block (2 a logical warp)
constexpr int RG = LR / RB;               // 16 row groups + 1 for the inject rows
constexpr int NFC4 = KC / 4;              // 256 float4 per chunk
constexpr int NQ = KC / 8 / 32;           // 4 uint4 a lane a row chunk
constexpr int UPC = 8;                    // output columns per up block (32 rows a block: 3 blocks a CU, 256 blocks)
constexpr int UB = N / UPC;               // 256 up blocks

__device__ float g906_part[kFusedGrMaxT * PR * NKC];   // chunk partials [token][row][chunk], 66.6 KB

// shared-memory float4 swizzle: logical i4 -> physical i4 ^ ((i4 >> 3) & 7), a bijection on 0..255 (xs) and
// on 0..63 (lo) that spreads a 16-lane b128 read over all 32 banks twice (the minimum for b128).
__device__ __forceinline__ int swz(int i4) { return i4 ^ ((i4 >> 3) & 7); }

bool& bad() { static bool b = false; return b; }
bool enabled() {
    static const bool on = [] { const char* v = std::getenv("STRATA_GFX906_HC_DEC"); return v != nullptr && v[0] == '1'; }();
    return on && !bad();
}
void mark_bad() { bad() = true; }

// FUSE_NORM (T == 1 only): the block computes its stream's rs and xn itself with the same elements and order as
// gr_norm_split_fast_kernel (rs and xn bitwise the same), so the separate norm kernel and its launch gap go; for
// T >= 2 the redundant per-block stream reads cost more than the norm kernel, so run_norm stays.
template <int T, bool FUSE_NORM>
__global__ void __launch_bounds__(256) g906_down_kernel(GrMulti m) {
    __shared__ __align__(16) float4 xs[T][NFC4];
    __shared__ float n_part[T][8];
    __shared__ float n_rs[T];
    const int tid = threadIdx.x, lane = tid & 31, lwarp = tid >> 5;
    const int rg = blockIdx.x, kc = blockIdx.y;
    const int col0 = kc * KC;
    const bool inj = rg == RG;
    const bool active = !(inj && (m.a[0].w_inject == nullptr || lwarp >= HC));
    const int row_a = inj ? lwarp : rg * RB + lwarp * 2;
    const int row_b = row_a + 1;
    uint4 wa[NQ], wb[NQ];
    if (active) {
        const uint16_t* base = inj ? m.a[0].w_inject : m.a[0].w_down;
        const uint4* pa = reinterpret_cast<const uint4*>(base + (size_t) row_a * D + col0);
        const uint4* pb = reinterpret_cast<const uint4*>(base + (size_t) row_b * D + col0);
#pragma unroll
        for (int q = 0; q < NQ; ++q) wa[q] = __ldg(pa + lane + 32 * q);
        if (!inj) {
#pragma unroll
            for (int q = 0; q < NQ; ++q) wb[q] = __ldg(pb + lane + 32 * q);
        }
    }
    if (!FUSE_NORM) {
        const int i4 = tid;
#pragma unroll
        for (int k = 0; k < T; ++k)
            xs[k][swz(i4)] = reinterpret_cast<const float4*>(m.xn + (size_t) k * D + col0)[i4];
        __syncthreads();
    } else {
        // the chunk's stream and half: N / KC = 2 chunks a stream
        const int c = col0 / N;
        const int sb = c * N;
        const int half = (col0 - sb) / (N / 2);
        float ss[T];
#pragma unroll
        for (int k = 0; k < T; ++k) {
            const FusedGrArgs& a = m.a[k];
            const float gw = a.apply ? 2.0f * sigmoidf_(a.inj_prev[c] / (float) HC) : 0.0f;
            const int i0 = sb + 4 * tid, i1 = i0 + 1024;
            float4 r0 = *reinterpret_cast<const float4*>(a.R + i0);
            float4 r1 = *reinterpret_cast<const float4*>(a.R + i1);
            if (a.apply) {
                const float4 b0 = *reinterpret_cast<const float4*>(a.bo_prev + 4 * tid);
                const float4 b1 = *reinterpret_cast<const float4*>(a.bo_prev + 1024 + 4 * tid);
                r0.x = fmaf(b0.x, gw, r0.x); r0.y = fmaf(b0.y, gw, r0.y);
                r0.z = fmaf(b0.z, gw, r0.z); r0.w = fmaf(b0.w, gw, r0.w);
                r1.x = fmaf(b1.x, gw, r1.x); r1.y = fmaf(b1.y, gw, r1.y);
                r1.z = fmaf(b1.z, gw, r1.z); r1.w = fmaf(b1.w, gw, r1.w);
            }
            float s = 0.0f;
            s += r0.x * r0.x + r0.y * r0.y + r0.z * r0.z + r0.w * r0.w;
            s += r1.x * r1.x + r1.y * r1.y + r1.z * r1.z + r1.w * r1.w;
            ss[k] = s;
        }
#pragma unroll
        for (int k = 0; k < T; ++k) {
            const float v = warp_sum(ss[k]);
            if (lane == 0) n_part[k][lwarp] = v;
        }
        __syncthreads();
        if (tid < T) {
            float s = 0.0f;
            for (int w = 0; w < 8; ++w) s += n_part[tid][w];
            const float rs = rsqrtf(s / (float) N + m.a[tid].eps);
            n_rs[tid] = rs;
            if (rg == 0 && half == 0) m.a[tid].rs[c] = rs;
        }
        __syncthreads();
#pragma unroll
        for (int k = 0; k < T; ++k) {
            const FusedGrArgs& a = m.a[k];
            const float rs = n_rs[k];
            const int i = sb + 4 * tid + half * KC;
            float4 r = *reinterpret_cast<const float4*>(a.R + i);
            if (a.apply) {
                const float gw = 2.0f * sigmoidf_(a.inj_prev[c] / (float) HC);
                const float4 b = *reinterpret_cast<const float4*>(a.bo_prev + 4 * tid + half * KC);
                r.x = fmaf(b.x, gw, r.x); r.y = fmaf(b.y, gw, r.y);
                r.z = fmaf(b.z, gw, r.z); r.w = fmaf(b.w, gw, r.w);
            }
            const float4 g = *reinterpret_cast<const float4*>(a.w_norm + i);
            r.x *= g.x; r.y *= g.y; r.z *= g.z; r.w *= g.w;
            xs[k][swz(tid)] = make_float4(r.x * rs, r.y * rs, r.z * rs, r.w * rs);
        }
        __syncthreads();
    }
    if (!active) return;
    const int prow_a = inj ? LR + lwarp : row_a;
    // one token at a time: the activation registers of one token (4 chunks) stay live instead of all T
#pragma unroll
    for (int k = 0; k < T; ++k) {
        float acca = 0.0f, accb = 0.0f;
#pragma unroll
        for (int q = 0; q < NQ; ++q) {
            const int i4 = 2 * (lane + 32 * q);
            const float4 x0 = xs[k][swz(i4)], x1 = xs[k][swz(i4 + 1)];
            acca += dot8u(unpack8(wa[q]), x0, x1);
            if (!inj) accb += dot8u(unpack8(wb[q]), x0, x1);
        }
        const float va = warp_sum(acca);
        if (lane == 0) g906_part[((size_t) k * PR + prow_a) * NKC + kc] = va;
        if (!inj) {
            const float vb = warp_sum(accb);
            if (lane == 0) g906_part[((size_t) k * PR + row_b) * NKC + kc] = vb;
        }
    }
}

// xor tree over the 8 lanes of a row (stages 4, 2, 1; stages 16 and 8 are own adds)
__device__ __forceinline__ float xor8(float v) {
#pragma unroll
#if defined(__HIPCC__)
    for (int o = 4; o > 0; o >>= 1) v += __shfl_xor(v, o, 64);
#else
    for (int o = 4; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
#endif
    return v;
}
// 8 lanes a row (lane j holds chunks j, j+8, j+16, j+24), one row a group (32 rows a block), 84 VGPRs, 3 blocks
// a CU: 256 blocks instead of 128 (the 64-row block was 124 VGPRs, 2 blocks a CU, 120 slots for 128 blocks: an
// 8-block second round; measured up 18.1 -> 15.5 us at T 1 on the bench, bitwise the same rows).
__global__ void __launch_bounds__(256) g906_up_kernel(GrMulti m) {
    __shared__ __align__(16) float lo[kFusedGrMaxT][LR];
    __shared__ float gs[kFusedGrMaxT][HC][UPC];
    const int t = threadIdx.x, j = t & 7, grp = t >> 3;
    const int T = m.T;
    const int db = blockIdx.x, d0 = db * UPC;
    const uint16_t* wbase = m.a[0].w_up;
    const bool apply = j < T && m.a[j < T ? j : 0].apply;
    const int b4 = 2 * j;
    const int ca = grp / UPC, dda = grp - ca * UPC, ia = ca * N + d0 + dda;
    uint4 w[4];
    {
        const uint4* w4a = reinterpret_cast<const uint4*>(wbase + (size_t) ia * LR);
#pragma unroll
        for (int q = 0; q < 4; ++q) w[q] = __ldg(w4a + j + 8 * q);
    }
    if (t < LR) {
        const int r = t, r4 = swz(r >> 2) * 4 + (r & 3);
#pragma unroll 1
        for (int k = 0; k < T; ++k) {
            const float4* pp = reinterpret_cast<const float4*>(g906_part + ((size_t) k * PR + r) * NKC);
            const float4 a = pp[0], b = pp[1];
            const float s = ((a.x + a.y) + (a.z + a.w)) + ((b.x + b.y) + (b.z + b.w));
            const float x = s * (1.0f / (float) HC);
            const float v = x / (1.0f + __expf(-x));
            reinterpret_cast<float*>(lo)[k * LR + r4] = v;
            if (db == 0) m.a[k].lo[r] = v;
        }
    }
    if (db == 0 && m.a[0].w_inject != nullptr && t < HC) {
        const int i = t;
#pragma unroll 1
        for (int k = 0; k < T; ++k) {
            const float4* pp = reinterpret_cast<const float4*>(g906_part + ((size_t) k * PR + LR + i) * NKC);
            const float4 a = pp[0], b = pp[1];
            m.a[k].inject_out[i] = ((a.x + a.y) + (a.z + a.w)) + ((b.x + b.y) + (b.z + b.w));
        }
    }
    __syncthreads();
    float mine = 0.0f;
#pragma unroll
    for (int k = 0; k < kFusedGrMaxT; ++k) {
        if (k >= T) break;
        const float4* l4 = reinterpret_cast<const float4*>(lo[k]);
        float a[4];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const float4 x0 = l4[swz(b4 + 16 * q)], x1 = l4[swz(b4 + 16 * q + 1)];
            a[q] = dot8u(unpack8(w[q]), x0, x1);
        }
        const float sa = xor8((a[0] + a[2]) + (a[1] + a[3]));
        if (j == k) mine = sa;
    }
    if (j < T) {
        const FusedGrArgs& a = m.a[j];
        float x0 = a.R[ia];
        if (apply) {
            x0 = fmaf(a.bo_prev[d0 + dda], 2.0f * sigmoidf_(a.inj_prev[ca] / (float) HC), x0);
            a.R_out[ia] = x0;
        }
        gs[j][ca][dda] = x0 * a.w_norm[ia] * a.rs[ca] * sigmoidf_(mine);
    }
    __syncthreads();
    if (t < T * UPC) {
        const int k = t / UPC, col = t - k * UPC;
        float s = 0.0f;
#pragma unroll
        for (int cc = 0; cc < HC; ++cc) s += gs[k][cc][col];
        m.a[k].mixed[d0 + col] = s * (1.0f / (float) HC);
    }
}

// The norm before the read: gr_norm_split_fast_kernel (the same xn and rs bitwise as gr_norm_split_kernel, which
// is what launch_multi runs on gfx906 because norm_fast_on() is off there, without the second global pass).
void run_norm(const GrMulti& m, cudaStream_t s) {
    gr_norm_split_fast_kernel<<<dim3((unsigned) m.T, HC), THREADS, 0, s>>>(m);
}

bool try_read(const GrMulti& m, cudaStream_t st, unsigned long long* stamp_buf, int stamp_i0) {
    if (bad() || N != 2048 || HC != 4 || LR != 256) return false;
    const FusedGrArgs& a0 = m.a[0];
    if (a0.s_down != nullptr || a0.s_up != nullptr || a0.q8_mixed != nullptr) return false;
    if (a0.w_down == nullptr || a0.w_up == nullptr) return false;
    // T == 1: the down block does the norm itself (one kernel less, the stamp is kept where it was)
    if (m.T != 1) run_norm(m, st);
    if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0, (void*) st);
    switch (m.T) {
        case 1: g906_down_kernel<1, true><<<dim3(RG + 1, NKC), 256, 0, st>>>(m); break;
        case 2: g906_down_kernel<2, false><<<dim3(RG + 1, NKC), 256, 0, st>>>(m); break;
        case 3: g906_down_kernel<3, false><<<dim3(RG + 1, NKC), 256, 0, st>>>(m); break;
        case 4: g906_down_kernel<4, false><<<dim3(RG + 1, NKC), 256, 0, st>>>(m); break;
        case 5: g906_down_kernel<5, false><<<dim3(RG + 1, NKC), 256, 0, st>>>(m); break;
        case 6: g906_down_kernel<6, false><<<dim3(RG + 1, NKC), 256, 0, st>>>(m); break;
        case 7: g906_down_kernel<7, false><<<dim3(RG + 1, NKC), 256, 0, st>>>(m); break;
        default: g906_down_kernel<8, false><<<dim3(RG + 1, NKC), 256, 0, st>>>(m); break;
    }
    if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0 + 1, (void*) st);
    g906_up_kernel<<<UB, 256, 0, st>>>(m);
    return true;
}

// Startup check (from fused_gr_check, before any graph capture): the gfx906 read against the plain read on the
// same random inputs, 1e-4 relative tolerance, 1..4 tokens, the pending write off and on, a direct call and the
// same call replayed from a captured graph.  2 = passed, 1 = could not run, 0 = disagrees (the caller marks it).
int check(int dev, std::string* why) {
    if (N != 2048 || HC != 4 || LR != 256) return 1;
    constexpr int TM = 4;
    std::mt19937 rng(20261204u);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<uint16_t> h_down((size_t) LR * D), h_up((size_t) D * LR), h_inj((size_t) HC * D);
    std::vector<float> h_norm(D), h_R((size_t) TM * D), h_bo((size_t) TM * N), h_ip((size_t) TM * HC);
    for (auto& w : h_down) w = bf16_from_f32(0.02f * nd(rng));
    for (auto& w : h_up) w = bf16_from_f32(0.05f * nd(rng));
    for (auto& w : h_inj) w = bf16_from_f32(0.02f * nd(rng));
    for (auto& w : h_norm) w = 1.0f + 0.1f * nd(rng);
    for (auto& x : h_R) x = nd(rng);
    for (auto& x : h_bo) x = 0.5f * nd(rng);
    for (auto& x : h_ip) x = 2.0f * nd(rng);
    const size_t n_set = (size_t) TM * (D + D + LR + HC + HC + N);
    const size_t bytes = h_down.size() * 2 + h_up.size() * 2 + h_inj.size() * 2 +
                         (h_norm.size() + h_R.size() + h_bo.size() + h_ip.size() + 2 * n_set) * 4 + 32 * 256;
    uint8_t* base = nullptr;
    if (cudaMalloc((void**) &base, bytes) != cudaSuccess) { cudaGetLastError(); return 1; }
    size_t off = 0;
    auto take = [&](size_t b) { void* p = base + off; off += (b + 255) / 256 * 256; return p; };
    uint16_t* d_down = (uint16_t*) take(h_down.size() * 2);
    uint16_t* d_up = (uint16_t*) take(h_up.size() * 2);
    uint16_t* d_inj = (uint16_t*) take(h_inj.size() * 2);
    float* d_norm = (float*) take(h_norm.size() * 4);
    float* d_R = (float*) take(h_R.size() * 4);
    float* d_bo = (float*) take(h_bo.size() * 4);
    float* d_ip = (float*) take(h_ip.size() * 4);
    struct Set { float *R_out, *xn, *lo, *rs, *inj, *mixed; } set[2] = {};
    for (int v = 0; v < 2; ++v) {
        Set& x = set[v];
        x.R_out = (float*) take((size_t) TM * D * 4); x.xn = (float*) take((size_t) TM * D * 4);
        x.lo = (float*) take((size_t) TM * LR * 4); x.rs = (float*) take((size_t) TM * HC * 4);
        x.inj = (float*) take((size_t) TM * HC * 4); x.mixed = (float*) take((size_t) TM * N * 4);
    }
    cudaStream_t st = nullptr;
    const bool setup = off <= bytes && cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking) == cudaSuccess &&
                       cudaMemcpyAsync(d_down, h_down.data(), h_down.size() * 2, cudaMemcpyHostToDevice, st) == cudaSuccess &&
                       cudaMemcpyAsync(d_up, h_up.data(), h_up.size() * 2, cudaMemcpyHostToDevice, st) == cudaSuccess &&
                       cudaMemcpyAsync(d_inj, h_inj.data(), h_inj.size() * 2, cudaMemcpyHostToDevice, st) == cudaSuccess &&
                       cudaMemcpyAsync(d_norm, h_norm.data(), h_norm.size() * 4, cudaMemcpyHostToDevice, st) == cudaSuccess &&
                       cudaMemcpyAsync(d_R, h_R.data(), h_R.size() * 4, cudaMemcpyHostToDevice, st) == cudaSuccess &&
                       cudaMemcpyAsync(d_bo, h_bo.data(), h_bo.size() * 4, cudaMemcpyHostToDevice, st) == cudaSuccess &&
                       cudaMemcpyAsync(d_ip, h_ip.data(), h_ip.size() * 4, cudaMemcpyHostToDevice, st) == cudaSuccess;
    int verdict = setup ? 2 : 1;
    if (!setup) *why = "setting up the check failed";
    std::vector<float> h1, h2;
    float worst = 0.0f;
    auto close = [&](const float* d1, const float* d2, size_t n, const char* what, int T, int apply, const char* how) {
        if (!setup) return false;
        h1.resize(n);
        h2.resize(n);
        if (cudaMemcpyAsync(h1.data(), d1, n * 4, cudaMemcpyDeviceToHost, st) != cudaSuccess ||
            cudaMemcpyAsync(h2.data(), d2, n * 4, cudaMemcpyDeviceToHost, st) != cudaSuccess ||
            cudaStreamSynchronize(st) != cudaSuccess) {
            *why = "reading back the check failed";
            return false;
        }
        float m = 0.0f;
        for (size_t i = 0; i < n; ++i) {
            const float r = h1[i], p = h2[i];
            if (!std::isfinite(r) || !std::isfinite(p)) {
                char buf[192];
                std::snprintf(buf, sizeof buf, "%s is not finite for %d token(s)%s at %zu (%.9g, not %.9g)%s", what, T,
                              apply ? " with the pending write" : "", i, r, p, how);
                *why = buf;
                return false;
            }
            const float diff = std::fabs(r - p);
            if (diff > m) m = diff;
            if (diff > 1e-4f * std::fmax(1.0f, std::fabs(p))) {
                char buf[192];
                std::snprintf(buf, sizeof buf, "%s differs for %d token(s)%s at %zu (%.9g, not %.9g)%s", what, T,
                              apply ? " with the pending write" : "", i, r, p, how);
                *why = buf;
                return false;
            }
        }
        if (m > worst) worst = m;
        return true;
    };
    for (int apply = 0; apply < 2 && verdict == 2; ++apply) {
        for (int T = 1; T <= TM && verdict == 2; ++T) {
            FusedGrArgs a[2][TM];
            size_t span = 0;
            for (int v = 0; v < 2; ++v) {
                span = (size_t) ((uint8_t*) (set[v].mixed + (size_t) TM * N) - (uint8_t*) set[v].R_out);
                if (cudaMemsetAsync(set[v].R_out, 0xFF, span, st) != cudaSuccess) verdict = 0;
                for (int k = 0; k < T; ++k) {
                    FusedGrArgs& x = a[v][k];
                    x.R = d_R + (size_t) k * D; x.R_out = set[v].R_out + (size_t) k * D; x.apply = apply != 0;
                    x.bo_prev = d_bo + (size_t) k * N; x.inj_prev = d_ip + (size_t) k * HC;
                    x.w_norm = d_norm; x.w_down = d_down; x.w_up = d_up; x.w_inject = d_inj; x.eps = 1e-6f;
                    x.lo = set[v].lo + (size_t) k * LR; x.rs = set[v].rs + (size_t) k * HC;
                    x.inject_out = set[v].inj + (size_t) k * HC; x.mixed = set[v].mixed + (size_t) k * N;
                }
            }
            GrMulti m0, m1;
            for (int k = 0; k < T; ++k) { m0.a[k] = a[0][k]; m1.a[k] = a[1][k]; }
            m0.xn = set[0].xn; m0.T = T;
            m1.xn = set[1].xn; m1.T = T;
            launch_multi(m0, kHcPlain, st, nullptr, 0, false, false);
            run_norm(m1, st);
            try_read(m1, st, nullptr, 0);
            if (cudaGetLastError() != cudaSuccess || cudaStreamSynchronize(st) != cudaSuccess) {
                if (verdict == 2) *why = "a kernel of the check failed";
                verdict = 0;
                break;
            }
            if (!close(set[1].lo, set[0].lo, (size_t) T * LR, "lo", T, apply, "") ||
                !close(set[1].rs, set[0].rs, (size_t) T * HC, "rs", T, apply, "") ||
                !close(set[1].inj, set[0].inj, (size_t) T * HC, "inject", T, apply, "") ||
                !close(set[1].mixed, set[0].mixed, (size_t) T * N, "mixed", T, apply, "") ||
                (apply != 0 && !close(set[1].R_out, set[0].R_out, (size_t) T * D, "R", T, apply, ""))) {
                verdict = 0;
                break;
            }
            cudaGraph_t g = nullptr;
            cudaGraphExec_t ge = nullptr;
            bool gok = cudaMemsetAsync(set[1].R_out, 0xFF, span, st) == cudaSuccess &&
                       cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal) == cudaSuccess;
            if (gok) {
                run_norm(m1, st);
                try_read(m1, st, nullptr, 0);
                gok = cudaStreamEndCapture(st, &g) == cudaSuccess;
            }
            if (gok) gok = cudaGraphInstantiate(&ge, g, 0) == cudaSuccess;
            if (gok) gok = cudaGraphLaunch(ge, st) == cudaSuccess && cudaStreamSynchronize(st) == cudaSuccess;
            if (verdict == 2 && !gok) {
                *why = "capturing the read into a graph failed";
                verdict = 0;
            }
            if (verdict == 2 &&
                (!close(set[1].lo, set[0].lo, (size_t) T * LR, "lo", T, apply, " under the captured graph") ||
                 !close(set[1].rs, set[0].rs, (size_t) T * HC, "rs", T, apply, " under the captured graph") ||
                 !close(set[1].inj, set[0].inj, (size_t) T * HC, "inject", T, apply, " under the captured graph") ||
                 !close(set[1].mixed, set[0].mixed, (size_t) T * N, "mixed", T, apply, " under the captured graph") ||
                 (apply != 0 &&
                  !close(set[1].R_out, set[0].R_out, (size_t) T * D, "R", T, apply, " under the captured graph"))))
                verdict = 0;
            if (ge != nullptr) cudaGraphExecDestroy(ge);
            if (g != nullptr) cudaGraphDestroy(g);
            cudaGetLastError();
        }
    }
    if (st != nullptr) {
        cudaStreamSynchronize(st);
        cudaStreamDestroy(st);
    }
    cudaFree(base);
    cudaGetLastError();
    if (verdict == 2)
        std::fprintf(stderr, "strata hc: CUDA%d: the gfx906 read matches the plain read (1-%d tokens, the pending write off "
                             "and on, a direct call and a captured graph; max diff %.2e)\n", dev, TM, (double) worst);
    return verdict;
}

}  // namespace g906

#endif  // STRATA_HIP_GFX906
