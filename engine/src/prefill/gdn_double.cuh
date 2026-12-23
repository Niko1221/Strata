__global__ void __launch_bounds__(128, 4) range_values(const float* __restrict__ hist, const float* __restrict__ qkv,
                                                         const float* __restrict__ w, float* __restrict__ h, int64_t T,
                                                         float eps, int64_t offset) {
    (void) eps;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int64_t by = (int64_t) (gridDim.y - 1 - blockIdx.y);
    const int64_t tb = offset + (by * 4 + warp) * CONVW_TOK;
    if (tb >= T) return;
    const int n = (int) ((tb + CONVW_TOK < T ? tb + CONVW_TOK : T) - tb);
    const int c0 = (blockIdx.x + 2 * HK) * 128 + lane * 4;
    float wr[4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float4 wi = __ldg(reinterpret_cast<const float4*>(w + (c0 + i) * 4));
        wr[i][0] = wi.x; wr[i][1] = wi.y; wr[i][2] = wi.z; wr[i][3] = wi.w;
    }
    auto input = [&](int64_t t) -> float4 {
        if (t >= 0) return *reinterpret_cast<const float4*>(qkv + t * C + c0);
        return make_float4(hist[(c0 + 0) * 3 + (int) (t + 3)], hist[(c0 + 1) * 3 + (int) (t + 3)],
                           hist[(c0 + 2) * 3 + (int) (t + 3)], hist[(c0 + 3) * 3 + (int) (t + 3)]);
    };
    float4 p0 = input(tb - 3), p1 = input(tb - 2), p2 = input(tb - 1);   // inputs t - 3, t - 2, t - 1
    const float* qkv_b = qkv + tb * C + c0;
    float* h_b = h + tb * C + c0;
#pragma unroll 1
    for (int k = 0; k < n; ++k) {
        const float4 x = *reinterpret_cast<const float4*>(qkv_b + k * C);
        const float xv[4] = {x.x, x.y, x.z, x.w}, a0[4] = {p0.x, p0.y, p0.z, p0.w}, a1[4] = {p1.x, p1.y, p1.z, p1.w},
                    a2[4] = {p2.x, p2.y, p2.z, p2.w};
        float o[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float s = a0[i] * wr[i][0] + a1[i] * wr[i][1] + a2[i] * wr[i][2] + xv[i] * wr[i][3];
            o[i] = s / (1.0f + __expf(-s));
        }
        *reinterpret_cast<float4*>(h_b + k * C) = make_float4(o[0], o[1], o[2], o[3]);
        p0 = p1; p1 = p2; p2 = x;
    }
}
template <int NTL, int NP>
constexpr size_t kGdnDoubleSmem =
    (size_t) (NP == 3 ? 4 : (NP == 2 ? 3 : 2)) * 2 * GCH * GTC_KP * sizeof(uint16_t) +
    (size_t) 2 * GCH * 36 * sizeof(float) +
    (size_t) (NP == 2 ? 6 : (NP == 1 ? 6 : 8)) * GCH * GTC_PP * sizeof(uint16_t) +
    (size_t) 2 * GCH * sizeof(float4) +
    (size_t) 4 * sizeof(float) +
    (size_t) (NP == 1 ? 0 : 2 * 3 * (GTC_CW8 / NTL)) * sizeof(float);
static_assert(kGdnDoubleSmem<4, 3> == 100464 && kGdnDoubleSmem<4, 2> == 77936,
              "gdn_double.cuh: double-stage SMEM plan");
template <int NTL = 4, int NP = 3>
__global__ void __launch_bounds__((GTC_CW8 / NTL) * 32, (NP == 1 && NTL >= 8) ? 2 : 1)
gdn_scan_double(float* __restrict__ state, const float* __restrict__ h, const uint16_t* __restrict__ tig_,
                      const float* __restrict__ teg, const float4* __restrict__ scg, const uint16_t* __restrict__ kqg,
                      const uint16_t* __restrict__ pig, float* __restrict__ oc_out, int64_t t0, int nch, int64_t T) {
    static_assert(GTC_CW8 % NTL == 0, "gdn_scan_double: tiles of whole warps");
    constexpr int NW = GTC_CW8 / NTL;
    static_assert(NW >= 2 && (NW % 2) == 0, "gdn_scan_double: paired warps for 16-column scale parity");
    constexpr int NT = NW * 32;
    constexpr int VP = 36;
    static_assert((4 * GCH * S / 8) % NT == 0 && (GCH * (S / NTL) / 4) % NT == 0 && (2 * GCH * GCH / 8) % NT == 0,
                  "gdn_scan_double: even cp.async staging");
    constexpr int kTpBuf = (NP == 2) ? 3 : 4;
    extern __shared__ __align__(16) unsigned char gtc_sm[];
    uint16_t* kh = reinterpret_cast<uint16_t*>(gtc_sm);                 // [2][GCH][GTC_KP]
    uint16_t* kl = (NP == 1) ? nullptr : (kh + 2 * GCH * GTC_KP);
    uint16_t* qh = (NP == 1) ? (kh + 2 * GCH * GTC_KP) : (kl + 2 * GCH * GTC_KP);
    uint16_t* ql = (NP == 3) ? (qh + 2 * GCH * GTC_KP) : nullptr;
    float* sv = reinterpret_cast<float*>(((NP == 3) ? ql : qh) + 2 * GCH * GTC_KP);   // [2][GCH][VP]  v (double-buffered)
    uint16_t* th = reinterpret_cast<uint16_t*>(sv + 2 * GCH * VP);          // [GCH][GTC_PP]
    uint16_t* tl = (NP == 1) ? nullptr : (th + GCH * GTC_PP);
    uint16_t* ph = (NP == 1) ? (th + GCH * GTC_PP) : (tl + GCH * GTC_PP);
    uint16_t* pl = (NP == 3) ? (ph + GCH * GTC_PP) : nullptr;
    float4* sc = reinterpret_cast<float4*>(((NP == 3) ? pl : ph) + (NP == 2 ? 4 : 5) * GCH * GTC_PP);     // [2][GCH]
    float* ste = reinterpret_cast<float*>(sc + 2 * GCH);                // [2] (+ 2 pad floats for 16-B align)
    float* smax = (NP == 1) ? nullptr : (ste + 4);                      // [2][3][NW]  warp-pair max scratch (es, ey, ed)
    const int vh = blockIdx.x / NTL, qhd = vh % HK, cb = (blockIdx.x % NTL) * (S / NTL);
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, gid = lane >> 2, tig = lane & 3;
    const size_t rs = (size_t) HV * S;
    auto stage = [&](int ch, int b, int parts) {
        const int64_t c_t0 = t0 + (int64_t) ch * GCH;
        const int n = (int) min((int64_t) GCH, T - c_t0);
        if (parts & 1) {
            const uint16_t* img = kqg + ((size_t) ch * HK + qhd) * 4 * GCH * S;
            constexpr int kPerImg = GCH * S / 8 / NT;
            constexpr int kRowStep = NT / (S / 8);
            static_assert((GCH * S / 8) % NT == 0 && (NT % (S / 8)) == 0, "gdn_scan_double: kq rows per image");
            const int m_t0 = tid / (S / 8), m_r = (tid % (S / 8)) * 8;
            if constexpr (NP == 1) {
                int n_im = 2;
                asm volatile("" : "+r"(n_im));
#pragma unroll 1
                for (int im = 0; im < n_im; ++im) {
                    uint16_t* dst_im = (im == 0 ? kh : qh) + b * GCH * GTC_KP + m_r;
                    const uint16_t* src_im = img + (size_t) (im * 2) * GCH * S + m_r;
#pragma unroll
                    for (int m = 0; m < kPerImg; ++m) {
                        const int t = m_t0 + kRowStep * m;
                        gdn_cp16(reinterpret_cast<float*>(dst_im + t * GTC_KP), reinterpret_cast<const float*>(src_im + t * S));
                    }
                }
            } else {
                int n_im = 4;
                asm volatile("" : "+r"(n_im));
#pragma unroll 1
                for (int im = 0; im < n_im; ++im) {
                    if constexpr (NP == 2) { if (im == 3) continue; }
                    uint16_t* dst_im = kh + (im * 2 + b) * GCH * GTC_KP + m_r;
                    const uint16_t* src_im = img + (size_t) im * GCH * S + m_r;
#pragma unroll
                    for (int m = 0; m < kPerImg; ++m) {
                        const int t = m_t0 + kRowStep * m;
                        gdn_cp16(reinterpret_cast<float*>(dst_im + t * GTC_KP), reinterpret_cast<const float*>(src_im + t * S));
                    }
                }
            }
            if (tid < GCH) gdn_cp16(reinterpret_cast<float*>(sc + b * GCH + tid), reinterpret_cast<const float*>(scg + ((int64_t) ch * HV + vh) * GCH + tid));
            if (tid == 0) gdn_cp4(ste + b, teg + (int64_t) ch * HV + vh);
        }
        if (parts & 1) {
#pragma unroll
            for (int m = 0; m < GCH * (S / NTL) / 4 / NT; ++m) {
                const int p = tid + NT * m, t = p / (S / NTL / 4), r = (p % (S / NTL / 4)) * 4;
                float* dst = sv + (b * GCH + t) * VP + r;
                if (t < n) gdn_cp16(dst, h + (c_t0 + t) * C + 2 * HK * S + vh * S + cb + r);
                else *reinterpret_cast<float4*>(dst) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
        }
        if (parts & 2) {
            if constexpr (NP == 1) {
#pragma unroll
                for (int m = 0; m < GCH * GCH / 8 / NT; ++m) {
                    const int pc = tid + NT * m, t = pc / (GCH / 8), i = (pc % (GCH / 8)) * 8;
                    const int64_t src = (((int64_t) ch * HV + vh) * 2 * GCH + t) * GCH + i;
                    const int dst = (kTpBuf * b * GCH + t) * GTC_PP + i;
                    gdn_cp16(reinterpret_cast<float*>(th + dst), reinterpret_cast<const float*>(tig_ + src));
                    gdn_cp16(reinterpret_cast<float*>(ph + dst), reinterpret_cast<const float*>(pig + src));
                }
            } else {
#pragma unroll
                for (int m = 0; m < 2 * GCH * GCH / 8 / NT; ++m) {
                    const int pc = tid + NT * m, im = pc / (GCH * GCH / 8), t = (pc % (GCH * GCH / 8)) / (GCH / 8), i = (pc % (GCH / 8)) * 8;
                    const int64_t src = ((((int64_t) ch * HV + vh) * 2 + im) * GCH + t) * GCH + i;
                    const int dst = (kTpBuf * b * GCH + t) * GTC_PP + i;
                    if (im == 0 || NP >= 2) gdn_cp16(reinterpret_cast<float*>((im ? tl : th) + dst), reinterpret_cast<const float*>(tig_ + src));
                    if (im == 0 || NP == 3) gdn_cp16(reinterpret_cast<float*>((im ? pl : ph) + dst), reinterpret_cast<const float*>(pig + src));
                }
            }
        }
        gdn_cp_commit();
    };
    const int c0 = 8 * warp;      // warp's 8 columns inside this tile
    const int ca = cb + c0;       // warp's 8 columns inside this value head
    // state slice S[128][8] as 8 m16n8 C-tiles: kk = rows 16*kk..16*kk+15
    float s[8][4];
#pragma unroll
    for (int kk = 0; kk < S / 16; ++kk) {
        const float* p0 = state + (size_t) (16 * kk + gid) * rs + (size_t) vh * S + ca + 2 * tig;
        const float* p1 = p0 + (size_t) 8 * rs;
        s[kk][0] = p0[0]; s[kk][1] = p0[1];
        s[kk][2] = p1[0]; s[kk][3] = p1[1];
    }
    stage(0, 0, 3);
    const float out_scale = rsqrtf((float) S);
    for (int ch = 0; ch < nch; ++ch) {
        const int b = ch & 1;
        const int64_t c_t0 = t0 + (int64_t) ch * GCH;
        const int n = (int) min((int64_t) GCH, T - c_t0);
        auto pair_max = [&](int slot, float wmax) {
            if constexpr (NP == 1) {
                (void) slot;
                return wmax;
            } else {
                float* row = smax + (b * 3 + slot) * NW;
                if (lane == 0) row[warp] = wmax;
                __syncthreads();
                return fmaxf(row[warp & ~1], row[warp | 1]);
            }
        };
        gdn_cp_wait_all();
        __syncthreads();
        if (ch + 1 < nch) stage(ch + 1, b ^ 1, 3);
        const uint16_t* bkh = kh + b * GCH * GTC_KP;
        const uint16_t* bkl = (NP == 1) ? nullptr : (kl + b * GCH * GTC_KP);
        const uint16_t* bqh = qh + b * GCH * GTC_KP;
        const uint16_t* bql = (NP == 3) ? (ql + b * GCH * GTC_KP) : nullptr;
        const float4* bsc = sc + b * GCH;
        // (a) X = K . S and QS = Q . S (pair_max matches 16-col warp max bit-for-bit)
        float m4[4] = {};
#pragma unroll
        for (int kk = 0; kk < S / 16; ++kk)
#pragma unroll
            for (int q = 0; q < 4; ++q) m4[q] = fmaxf(m4[q], fabsf(s[kk][q]));
        const float ms = fmaxf(fmaxf(m4[0], m4[1]), fmaxf(m4[2], m4[3]));
        const int es = gtc_scale_exp(pair_max(0, gtc_warp_max(ms)));
        float x[2][4] = {}, qs[2][4] = {};
        gtc_prod_state_8c<(NP == 1 ? 1 : 3), (NP == 3 ? 3 : 1)>(s, gtc_pow2(es), bkh, bkl, bqh, bql, x, qs);
        // (b) Y = beta_i (V - e'_i X), 0-conflict LDS.64 on sv[GCH][VP]
        const float eS = gtc_pow2(-(8 + es));
        float y[2][4];
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            const int t0_ = 16 * mt + gid, t1_ = t0_ + 8;
            const float4 s0 = gtc_lds128(bsc + t0_), s1 = gtc_lds128(bsc + t1_);
            const float2 v0 = *reinterpret_cast<const float2*>(sv + (b * GCH + t0_) * VP + c0 + 2 * tig);
            const float2 v1 = *reinterpret_cast<const float2*>(sv + (b * GCH + t1_) * VP + c0 + 2 * tig);
            const float e0 = s0.y * eS, e1 = s1.y * eS;
            y[mt][0] = s0.x * fmaf(-e0, x[mt][0], v0.x);
            y[mt][1] = s0.x * fmaf(-e0, x[mt][1], v0.y);
            y[mt][2] = s1.x * fmaf(-e1, x[mt][2], v1.x);
            y[mt][3] = s1.x * fmaf(-e1, x[mt][3], v1.y);
        }
        // (c) D = T . Y
        float my4[4] = {};
#pragma unroll
        for (int mt = 0; mt < 2; ++mt)
#pragma unroll
            for (int q = 0; q < 4; ++q) my4[q] = fmaxf(my4[q], fabsf(y[mt][q]));
        const int ey = gtc_scale_exp(pair_max(1, gtc_warp_max(fmaxf(fmaxf(my4[0], my4[1]), fmaxf(my4[2], my4[3])))));
        float d[2][4] = {};
        gtc_prod_dt_8c<true, (NP == 1 ? 1 : 3)>(y, gtc_pow2(ey), th + b * kTpBuf * GCH * GTC_PP,
                                                (NP == 1) ? nullptr : (tl + b * kTpBuf * GCH * GTC_PP), d);
        const float sYT = gtc_pow2(-ey) * ste[b];
#pragma unroll
        for (int mt = 0; mt < 2; ++mt)
#pragma unroll
            for (int q = 0; q < 4; ++q) d[mt][q] *= sYT;
        // (d) o = e_t QS + P . D, coalesced float2 stores (4 STG.E.64 per warp, 128-B full-line merge across 4 warps)
        float md4[4] = {};
#pragma unroll
        for (int mt = 0; mt < 2; ++mt)
#pragma unroll
            for (int q = 0; q < 4; ++q) md4[q] = fmaxf(md4[q], fabsf(d[mt][q]));
        const int ed = gtc_scale_exp(pair_max(2, gtc_warp_max(fmaxf(fmaxf(md4[0], md4[1]), fmaxf(md4[2], md4[3])))));
        const float sD = gtc_pow2(ed), sO = gtc_pow2(ed + 8), sOi = gtc_pow2(-(ed + 8)), eO = gtc_pow2(ed - es);
        float o[2][4];
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            const float e0 = gtc_lds128(bsc + 16 * mt + gid).y * eO;
            const float e1 = gtc_lds128(bsc + 16 * mt + gid + 8).y * eO;
            o[mt][0] = qs[mt][0] * e0; o[mt][1] = qs[mt][1] * e0;
            o[mt][2] = qs[mt][2] * e1; o[mt][3] = qs[mt][3] * e1;
        }
        gtc_prod_dt_8c<true, (NP == 3 ? 3 : 1)>(d, sD, ph + b * kTpBuf * GCH * GTC_PP,
                                                (NP == 3) ? (pl + b * kTpBuf * GCH * GTC_PP) : nullptr, o);
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            const int t0_ = 16 * mt + gid;
            if (t0_ < n) {
                *reinterpret_cast<float2*>(oc_out + (c_t0 - t0 + t0_) * rs + (size_t) vh * S + ca + 2 * tig) =
                    make_float2((o[mt][0] * sOi) * out_scale, (o[mt][1] * sOi) * out_scale);
            }
            const int t1_ = t0_ + 8;
            if (t1_ < n) {
                *reinterpret_cast<float2*>(oc_out + (c_t0 - t0 + t1_) * rs + (size_t) vh * S + ca + 2 * tig) =
                    make_float2((o[mt][2] * sOi) * out_scale, (o[mt][3] * sOi) * out_scale);
            }
        }
        // The wait and CTA barrier at the next iteration guard the slot.
        // (e) S = eL S0 + K^T . Dd
        const float sPre = gtc_lds128(bsc + GCH - 1).y * sO;
#pragma unroll
        for (int kk = 0; kk < S / 16; ++kk)
#pragma unroll
            for (int q = 0; q < 4; ++q) s[kk][q] *= sPre;
        float dd[2][4];
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            const float f0 = gtc_lds128(bsc + 16 * mt + gid).z * sD;
            const float f1 = gtc_lds128(bsc + 16 * mt + gid + 8).z * sD;
            dd[mt][0] = d[mt][0] * f0; dd[mt][1] = d[mt][1] * f0;
            dd[mt][2] = d[mt][2] * f1; dd[mt][3] = d[mt][3] * f1;
        }
        gtc_update_state_8c<(NP == 1 ? 1 : 3)>(s, dd, bkh, bkl);
#pragma unroll
        for (int kk = 0; kk < S / 16; ++kk)
#pragma unroll
            for (int q = 0; q < 4; ++q) s[kk][q] *= sOi;
    }
#pragma unroll
    for (int kk = 0; kk < S / 16; ++kk) {
        float* p0 = state + (size_t) (16 * kk + gid) * rs + (size_t) vh * S + ca + 2 * tig;
        float* p1 = p0 + (size_t) 8 * rs;
        p0[0] = s[kk][0]; p0[1] = s[kk][1];
        p1[0] = s[kk][2]; p1[1] = s[kk][3];
    }
}
