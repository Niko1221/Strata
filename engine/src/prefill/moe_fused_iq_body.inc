// Shared body of native_kernel / native_kernel_dm16 (included inline to avoid helper call-frame stack spills).
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
#ifdef STRATA_Q4_LITE
    // Ada's small routed tile has a 2 x 2 warp layout with two m16 tiles per warp.
    constexpr bool TR32 = NT == 128;
    constexpr int TR = tile_rows(WW, NT), WR = weight_rows(WW);
    constexpr int MW = TR32 ? 2 : WW, MT = TR32 ? 2 : 4, W_STEP = 16 * MT;
    static_assert(!TR32 || (WW == 1 && NT == 128 && !F16 && !DM16 && !scheduled && kTileRows == 64));
    static_assert(WR == MW * W_STEP && TR * MW == NT / 2, "warp mapping must cover both tile dimensions");
#else
    constexpr bool TR32 = false;
    constexpr int TR = tile_rows(WW, NT), WR = weight_rows(WW);
    constexpr int MW = WW, MT = 4, W_STEP = 64;
#endif
    static_assert(2 * WR <= NT, "every decode unit is a thread of the block");
    constexpr int WLDX = F16 ? WLDH : WLD;
    constexpr int WT_BYTES = WR * WLDX, WS_FLOATS = F16 ? 0 : WR * 4, ACT_STAGE = TR * AB;
    constexpr bool TWO_PASS = NT == 256;   // the two-pass loads (load_unit_l) only in the opt-in NT = 256 kernels
    static_assert(!(TWO_PASS && WT == T_Q5_0), "the NT = 256 kernels have no Q5_0 form");
    static_assert(!(TWO_PASS && (has_min(WT) || WT == T_Q2_K || WT == T_Q3_K || WT == T_Q8_0 || WT == T_Q6_K || is_tq(WT))), "the NT = 256 kernels have no K-quant / Q5_1 / Q8_0 / Q6_K / trellis form");
    constexpr bool SWT = sw_inst(WT, GU, WW, NT, F16) && ASTAGES_DEV == ASTAGES;   // weight staging (see sw_on)
    // (A1b) the K-quant gate/up's lean loads (kq_lean_load); a staged K-quant DOWN (Q5_K / Q6_K, K = 512) gathers the same lean words from its slot's windows (sw_q5 / sw_q6)
    constexpr bool KLEAN = (GU && (WT == T_Q4_K || WT == T_Q5_K || WT == T_Q6_K)) || (SWT && !GU && (WT == T_Q5_K || WT == T_Q6_K)) || (WT == T_Q2_K || WT == T_Q3_K);
    constexpr int RAW = KLEAN ? kq_lean_words<WT>() : raw_words(WT) > 5 ? raw_words(WT) : 5;   // the raw words of a sub-block: 5, Q5_0's 6
    constexpr int NS = (GU ? GU_ROWS_K : D_ROWS_K) / 64;   // 64-value stages along K
    constexpr int NFB = (GU ? GU_ROWS_N : D_ROWS_N) / WR;          // weight-row blocks per tile
    static_assert(GU_ROWS_N % WR == 0 && D_ROWS_N % WR == 0, "the weight rows of a product are whole work items (2 n_ff and n_embd are multiples of 64 WW)");
    constexpr int ACT_LD = NS * AB;                       // bytes per activation row: 3200 (a token), 800 (a row's H)
    constexpr int BS = block_bytes(WT);
    constexpr bool K16 = per16(WT);
    // weight staging (see sw_on): this instance's slots, its activation depth, and a ring at the end of shared memory
    constexpr int AST = SWT ? kSwAst : ASTAGES_DEV;
#ifdef STRATA_Q4_LITE
    constexpr int SW_SPB = sw_spb(WT, GU, TR32), SW_SB = sw_slot_bytes(WT, GU);
    constexpr int SW_NCH = sw_chunks(WT, GU, TR32), SW_ROW = sw_stride(WT, GU, TR32);
#else
    constexpr int SW_SPB = sw_spb(WT, GU), SW_SB = sw_slot_bytes(WT, GU), SW_NCH = sw_chunks(WT, GU), SW_ROW = 16 * SW_NCH;
#endif
    static_assert(!SWT || (NS % SW_SPB == 0 && SW_SPB >= AST - 1), "staging: whole slots a row, and deep enough for the ring (a slot is read until two stages after the next copy is issued)");
    static_assert(!SWT || smem_bytes(WT, WW, ASTAGES, NT, F16, GU) <= kSmemOptIn, "staging: the ring does not fit the shared memory a block can get");
    extern __shared__ __align__(16) uint8_t smem[];
    uint8_t* wt = smem;                                               // [2][WR][WLD] decoded int8 weights
    float* ws = (float*) (smem + 2 * WT_BYTES);                       // [2][WR][4] their scales per 16 values
    uint8_t* stages = (uint8_t*) (ws + 2 * WS_FLOATS);                // [AST][TR][AB] activations
    int* srow = (int*) (stages + AST * ACT_STAGE);                    // [TR] the activation row of each tile row
    uint8_t* sgrid = (uint8_t*) (srow + TR);                          // the codebook
    uint8_t* sraw = sgrid + grid_bytes(WT);                           // staged: [2][WR][SW_ROW] the slots' raw bytes (16-byte aligned: every size before it is a multiple of 16)

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, tig = lane & 3;
    const int wf = warp % MW, nb0 = 16 * (warp / MW);
    if constexpr (grid_bytes(WT) > 0) {
        const uint32_t* gs = (const uint32_t*) grid_src<WT>();
        for (int i = tid; i < grid_bytes(WT) / 4; i += NT) ((uint32_t*) sgrid)[i] = gs[i];
    }
    uint32_t kv[4] = {0, 0, 0, 0};
    if constexpr (WT == T_IQ4_XS || WT == T_IQ4_NL) {
#pragma unroll
        for (int k = 0; k < 16; ++k) kv[k >> 2] |= (uint32_t) (uint8_t) kvalues_iq4nl[k] << (8 * (k & 3));
    }
    if constexpr (WT == T_NVFP4) {   // the doubled E2M1 values
#pragma unroll
        for (int k = 0; k < 16; ++k) kv[k >> 2] |= (uint32_t) (uint8_t) kvalues_fp4[k] << (8 * (k & 3));
    }
    // Local weight rows: m tile i of warp wf is rows 64 wf + 16 i.. (mma rows g and g + 8: rows +g and +8+g).  For
    // gate/up a tile is 8 features, its gate rows then its up rows, so a lane holds gate and up of one feature.  The
    // fragments come by ldmatrix: lane l gives the address of row (l & 7) of matrix l >> 3 - A: {rows 0-7, rows 8-15}
    // x {bytes 0-15, 16-31} of a 32-value chunk; B: {tokens nb0 + 0-7, + 8-15} x {bytes 0-15, 16-31}.
    const int lm = lane >> 3, l8 = lane & 7;
    const int a_off = (W_STEP * wf + 8 * (lm & 1) + l8) * WLDX + 16 * (lm >> 1);
    const int b_off = (nb0 + 8 * (lm >> 1) + l8) * AB + 16 * (lm & 1);
    // this thread's decode unit (the first 2 WR threads): local weight row ur, sub-block uj of each stage
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 1200
    constexpr bool halves = scheduled && SWT && WT == T_Q6_K && !GU;
    constexpr bool rotate = scheduled && SWT && (WT == T_Q4_K || WT == T_Q5_K);
#else
    constexpr bool halves = false, rotate = false;
#endif
    static_assert(!halves || (4 * WR == NT && SW_ROW == 160));
    const bool dec = halves || tid < 2 * WR;
    const int ur = halves ? tid >> 2 : (dec ? tid >> 1 : 0);
    const int uj = halves ? ((tid >> 1) & 1) : (tid & 1);
    const int piece = tid & 1;
    // Put extra activation and raw window copies on warps without a decode unit.
    const int copy_tid = rotate ? (tid ^ (NT / 2)) : tid;
    const int t0 = tb.ts[b.e0], nwork = (tb.ts[b.e1] - t0) * NFB;
    for (int w = blockIdx.x; scheduled || w < nwork; w += gridDim.x) {
        if constexpr (scheduled) {
            __shared__ int granted;
            __syncthreads();
            if (tid == 0) granted = atomicAdd(tb.fill, 1);
            __syncthreads();
            w = granted;
            if (w >= nwork) break;
        }
        const int2 tl = tb.tiles[t0 + w / NFB];
        const int fb = w % NFB, e = tl.x;
#ifdef STRATA_Q4_LITE
        if constexpr (TR > kTileRows) {
            if ((tl.y - tb.off[e]) % TR != 0) continue;  // subsumed by an earlier tile
        }
        // group() and group_bounds() emit 64-row tiles, including a partial last tile for each nonempty expert.
        // Visit both populated halves here. Average rows per expert never bounds an individual expert.
        const int available = tb.off[e + 1] - tl.y;
        const int span = TR32 ? min(kTileRows, available) : TR;
        for (int start = 0; start < span; start += TR) {
        const int row0 = tl.y + start, nrows = min(TR, available - start);
#else
        const int row0 = tl.y;
        if ((row0 - tb.off[e]) % TR != 0) continue;              // a 64-row tile inside an earlier item's TR rows
        const int nrows = min(TR, tb.off[e + 1] - row0);
#endif
        const uint8_t* blob = b.blob[e - b.e0];
        const int rbase = fb * WR;
        // NVFP4: the expert's weight_scale_2 values, the blob's 16-byte tail {s_gate, s_up, s_down, 0} behind the down matrix (cpu::NativeFmt::tail_off = down_off + d_row n_embd), go on the
        // FP32 products: gate by s_gate and up by s_up before the SwiGLU, down by s_down as the rows are written.  Each scale stays on its own projection (NVFP4.md, "Where the global
        // scales go"); H and the int8 activations keep FP32 scales, so the ~1e-4 values never meet an FP16 range.  (The tail is read with 16-bit loads: the blob is 2-byte aligned.)
        float t_gate = 1.0f, t_up = 1.0f, t_down = 1.0f;
        if constexpr (WT == T_NVFP4) {
            const uint8_t* tl = blob + geo.down_off + geo.d_row * (size_t) D_ROWS_N;
            if constexpr (GU) { t_gate = __uint_as_float(ld32(tl)); t_up = __uint_as_float(ld32(tl + 4)); }
            else t_down = __uint_as_float(ld32(tl + 8));
        }
        // local row ur: gate/up - feature (WR / 2) fb + 8 (ur >> 4) + (ur & 7), its up row when bit 3 is set
        const uint8_t* wrow = GU ? blob + ((ur & 8) ? geo.up_off : 0) +
                                       (size_t) (fb * (WR / 2) + 8 * (ur >> 4) + (ur & 7)) * geo.gu_row
                                 : blob + geo.down_off + (size_t) (rbase + ur) * geo.d_row;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
        const bool wrow_al16 = ((uintptr_t) wrow & 15u) == 0u;
#endif
        // gate/up in Q2_0 (64-value blocks): a block per stage, as the down rows read theirs; in Q8_0 (32-value blocks, CUDA
        // STRATA_PF_FUSED_Q8GU=1): two blocks a stage, as the Q8_0 down rows read theirs
        constexpr bool GU256 = (GU || ((WT == T_Q2_K || WT == T_Q3_K || WT == T_Q4_K || WT == T_Q5_K || WT == T_Q6_K || WT == T_IQ4_XS || iq_down_format(WT)) && D_ROWS_K % 256 == 0)) && WT != T_Q2_0 && WT != T_Q8_0 && WT != T_NVFP4 && !is_tq(WT);   // (a K-quant DOWN walks its 256-value super-blocks too, when n_ff is a multiple of 256: Qwen3.6's 512)
        constexpr bool B128 = is_tq(WT);   // (CUDA, STRATA_PF_FUSED_TQ=1) 128-value blocks, gate/up and down: a block per two stages, sub-blocks 0-3
        auto unit = [&](int s) -> const uint8_t* {                  // the block of stage s's sub-block
            if (B128) return wrow + (s >> 1) * BS;
            if (GU256) return wrow + (s >> 2) * BS;
            return (WT == T_IQ4_NL || WT == T_Q5_0 || WT == T_Q5_1 || WT == T_Q8_0) ? wrow + (2 * s + uj) * BS : wrow + s * BS;   // 32-value blocks: two a stage
        };
        auto sub = [&](int s) { return B128 ? 2 * (s & 1) + uj : GU256 ? 2 * (s & 3) + uj : uj; };
        // (staging) slot j of every weight row of the item into ring slot j & 1: each row's slot is the 16-byte chunks of the aligned window around its bytes (a
        // chunk that starts past the slot's end is not copied; the others stay inside the aligned 16 bytes of a valid byte)
        auto sw_copy = [&](int j) {
            if constexpr (SWT) {
                if (j >= NS / SW_SPB) return;
                uint8_t* d = sraw + (j & 1) * (WR * SW_ROW);
                for (int c = copy_tid; c < WR * SW_NCH; c += NT) {
                    const int rr = c / SW_NCH, k = c - SW_NCH * rr;       // weight row rr of the item (the numbering of ur above)
                    const uint8_t* rp = GU ? blob + ((rr & 8) ? geo.up_off : 0) + (size_t) (fb * (WR / 2) + 8 * (rr >> 4) + (rr & 7)) * geo.gu_row
                                           : blob + geo.down_off + (size_t) (rbase + rr) * geo.d_row;
                    if constexpr (WT == T_Q6_K) {   // slot j = half n of super-block j / 2: three windows, chunks 0-4 ql (64 B), 5-7 qh (32 B), 8-9 scales + d (the bytes up to the end of d)
                        const uint8_t* bb = rp + (size_t) (j >> 1) * BS;
                        const int n = j & 1;
                        const uint8_t *a, *e;
                        int dk;
                        if (k < 5) { a = bb + 64 * n; e = a + 64; dk = k; }
                        else if (k < 8) { a = bb + 128 + 32 * n; e = a + 32; dk = k - 5; }
                        else { a = bb + 192 + 8 * n; e = bb + 210; dk = k - 8; }
                        const uint8_t* cs = (const uint8_t*) ((uintptr_t) a & ~(uintptr_t) 15) + 16 * dk;
                        if (cs < e) cp16(d + rr * SW_ROW + 16 * k, cs);
                    } else if constexpr (WT == T_Q5_K && !TR32) {   // (down) slot j = half n of super-block j / 2: chunks 0-4 qs of the two stages (64 B at 48 + 64 n), 5-7 qh (32 B at 16), 8-9 d, dmin, scales (16 B at 0)
                        const uint8_t* bb = rp + (size_t) (j >> 1) * BS;
                        const int n = j & 1;
                        const uint8_t *a, *e;
                        int dk;
                        if (k < 5) { a = bb + 48 + 64 * n; e = a + 64; dk = k; }
                        else if (k < 8) { a = bb + 16; e = a + 32; dk = k - 5; }
                        else { a = bb; e = a + 16; dk = k - 8; }
                        const uint8_t* cs = (const uint8_t*) ((uintptr_t) a & ~(uintptr_t) 15) + 16 * dk;
                        if (cs < e) cp16(d + rr * SW_ROW + 16 * k, cs);
                    } else {   // (the S1 form, unchanged)
                        const uint8_t* a = rp + (size_t) j * SW_SB;
                        const uint8_t* cs = (const uint8_t*) ((uintptr_t) a & ~(uintptr_t) 15) + 16 * k;
                        if (cs < a + SW_SB) cp16(d + rr * SW_ROW + 16 * k, cs);
                    }
                }
            }
        };
        // (staging) the shared-memory address that stands for unit(s): the same bytes at the same offset inside the window
        auto sw_unit = [&](int s) -> const uint8_t* {
            static_assert(!SWT || GU256 || sw_b32(WT), "staging: the gate/up i-quants' 256-value blocks and the 32-value-block formats (IQ4_NL, Q5_0, Q8_0) only");
            const int j = s / SW_SPB, si = s - SW_SPB * j;
            const uint8_t* p0 = sraw + (j & 1) * (WR * SW_ROW) + ur * SW_ROW + ((uintptr_t) (wrow + (size_t) j * SW_SB) & 15);
            if constexpr (GU256) return p0;
            else return p0 + (2 * si + uj) * BS;   // 32-value blocks (IQ4_NL / Q5_0 / Q8_0, gate/up or down): two a stage
        };
        // (staging, Q6_K gate/up) kq_lean_load<T_Q6_K>'s 14 words from the three gathered windows: the same bytes at the same offsets inside each window (ql: bb + 64 n + 32 (r & 1) + ..., qh:
        // bb + 128 + 32 n + 16 uj + ..., scales / d: bb + 192 + 8 n + 2 r and bb + 208), bb = the slot's super-block
        auto sw_q6 = [&](int s, uint32_t (&w)[RAW]) {
            if constexpr (SWT && WT == T_Q6_K) {
                const int j = s >> 1, n = j & 1, r = sub(s) & 3;
                const uint8_t* slot = sraw + (j & 1) * (WR * SW_ROW) + ur * SW_ROW;
                const uint8_t* bb = wrow + (size_t) (j >> 1) * BS;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
                const unsigned oa = (unsigned) ((uintptr_t) bb & 15u);
                const unsigned sh = (oa & 3u) << 3;
                if constexpr (halves) {
                    const uint8_t* p = slot + 16 * piece + (oa & ~3u);
#pragma unroll
                    for (int i = 0; i < 2; ++i) {
                        const uint32_t* src = (const uint32_t*) (p + (i ? 80 : 32 * (r & 1)));
#pragma unroll
                        for (int k = 0; k < 4; ++k) {
                            const uint32_t low = src[k];
                            w[4*i+k] = sh ? __funnelshift_r(low, src[k+1], sh) : low;
                        }
                    }
                    const uint8_t* scales = slot + 128 + ((oa + 8 * n) & 15);
                    w[8] = ld16(scales + 16 - 8 * n) | (uint32_t(scales[2*r+piece]) << 16);
                    w[9] = r;
                    return;
                }
                const uint32_t* pa32 = reinterpret_cast<const uint32_t*>(slot + 32 * (r & 1) + (oa & ~3u));
                const uint32_t* pb32 = reinterpret_cast<const uint32_t*>(slot + 80 + 16 * uj + (oa & ~3u));
                if (sh == 0u) {
#pragma unroll
                    for (int k = 0; k < 8; ++k) w[k] = pa32[k];
#pragma unroll
                    for (int k = 0; k < 4; ++k) w[8 + k] = pb32[k];
                } else {
                    uint32_t prev = pa32[0];
#pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        const uint32_t cur = pa32[k + 1];
                        w[k] = __funnelshift_r(prev, cur, sh);
                        prev = cur;
                    }
                    prev = pb32[0];
#pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        const uint32_t cur = pb32[k + 1];
                        w[8 + k] = __funnelshift_r(prev, cur, sh);
                        prev = cur;
                    }
                }
                const uint8_t* pq = slot + 128 + ((uintptr_t) (bb + 192 + 8 * n) & 15);
#else
                const uint8_t* pa = slot + ((uintptr_t) (bb + 64 * n) & 15);
                const uint8_t* pb = slot + 80 + ((uintptr_t) (bb + 128 + 32 * n) & 15);
                const uint8_t* pq = slot + 128 + ((uintptr_t) (bb + 192 + 8 * n) & 15);
#pragma unroll
                for (int k = 0; k < 8; ++k) w[k] = ld32(pa + 32 * (r & 1) + 4 * k);
#pragma unroll
                for (int k = 0; k < 4; ++k) w[8 + k] = ld32(pb + 16 * uj + 4 * k);
#endif
                w[12] = ld16(pq + 16 - 8 * n) | (ld16(pq + 2 * r) << 16);
                w[13] = (uint32_t) r;
            }
        };
        // (staging, Q5_K down) kq_lean_load<T_Q5_K>'s 10 words from the three windows: the same bytes at the same offsets inside each (qs: bb + 48 + 32 (s & 3) + 16 uj, in the slot's
        // window from bb + 48 + 64 n that is 32 (s & 1) + 16 uj; qh: bb + 16 + 16 uj; d / dmin / scales: bb, bb + 4), bb = the slot's super-block
        auto sw_q5 = [&](int s, uint32_t (&w)[RAW]) {
            if constexpr (SWT && WT == T_Q5_K) {
                const int j = s >> 1, n = j & 1, ib = sub(s);
                const uint8_t* slot = sraw + (j & 1) * (WR * SW_ROW) + ur * SW_ROW;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
                if (wrow_al16) {   // BS=176 is a multiple of 16 -> 3x LDS.128
                    const uint4 qv = *reinterpret_cast<const uint4*>(slot + 32 * (s & 1) + 16 * uj);
                    const uint4 hv = *reinterpret_cast<const uint4*>(slot + 80 + 16 * uj);
                    const uint4 dv = *reinterpret_cast<const uint4*>(slot + 128);
                    w[0] = qv.x; w[1] = qv.y; w[2] = qv.z; w[3] = qv.w;
                    kq_unpack_hdr16(dv, ib, w[4], w[5]);
                    w[6] = hv.x; w[7] = hv.y; w[8] = hv.z; w[9] = hv.w;
                    return;
                }
#endif
                const uint8_t* bb = wrow + (size_t) (j >> 1) * BS;
                const uint8_t* pq = slot + ((uintptr_t) (bb + 48 + 64 * n) & 15) + 32 * (s & 1) + 16 * uj;
                const uint8_t* ph = slot + 80 + ((uintptr_t) (bb + 16) & 15) + 16 * uj;
                const uint8_t* pd = slot + 128 + ((uintptr_t) bb & 15);
#pragma unroll
                for (int k = 0; k < 4; ++k) w[k] = ld32a(pq + 4 * k);
                w[4] = ld32a(pd);
                const uint8_t* sc = pd + 4;
                w[5] = ib < 4 ? (uint32_t) sc[ib] | ((uint32_t) sc[ib + 4] << 8)
                              : (uint32_t) sc[ib + 4] | ((uint32_t) sc[ib - 4] << 8) | ((uint32_t) sc[ib] << 16);
                w[5] |= (uint32_t) ib << 24;
#pragma unroll
                for (int k = 0; k < 4; ++k) w[6 + k] = ld32a(ph + 4 * k);
            }
        };
        auto load_sw = [&](int s, uint32_t (&w)[RAW]) {
            if constexpr (SWT) {
                if constexpr (WT == T_Q5_K && !TR32) sw_q5(s, w);
                else if constexpr (WT == T_Q6_K) sw_q6(s, w);
                else if constexpr (WT == T_Q2_K || WT == T_Q3_K) {
                    kq_lean_load<WT>(sw_unit(s), sub(s), uj, w);
                } else if constexpr ((WT == T_Q4_K && GU) || (WT == T_Q5_K && TR32)) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
                    if (wrow_al16) {   // BS=144 is a multiple of 16 -> 2x LDS.128
                        const int j = s / SW_SPB;
                        const uint8_t* p0 = sraw + (j & 1) * (WR * SW_ROW) + ur * SW_ROW;
                        kq_lean_load_al16<WT>(p0, sub(s), uj, w);
                    } else {
                        kq_lean_load<WT>(sw_unit(s), sub(s), uj, w);
                    }
#else
                    kq_lean_load<WT>(sw_unit(s), sub(s), uj, w);   // (K-quant gate/up: the lean words from the slot, as the unstaged path reads them from the block)
#endif
                } else load_unit<WT>(sw_unit(s), sub(s), w);
            }
        };
        // the weight bytes into L2 ahead of the register loads (one stage ahead only - less than a DRAM round trip):
        // gate/up PF super-blocks ahead (the row's two threads take a block's first and last line), down the whole row
        // slice at once (180 or 360 bytes a row)
        constexpr int PF = 2;
        constexpr int SBB = WT == T_Q2_0 || WT == T_NVFP4 ? 4 * BS : WT == T_Q8_0 ? 8 * BS : is_tq(WT) ? 2 * BS : BS;   // bytes per 256 values of a row
        auto prefetch_sb = [&](int sb) {
            if (dec && sb < GU_ROWS_K / 256) pf_l2(wrow + sb * SBB + (uj ? SBB - 1 : 0));
        };
        if constexpr (SWT) {   // staged: the weight bytes come by cp.async below, no L2 prefetch
        } else if (GU) {
#pragma unroll
            for (int sb = 0; sb < PF; ++sb) prefetch_sb(sb);
        } else if (dec) {
            for (size_t o = 128 * (size_t) uj; o < geo.d_row + 127; o += 256) pf_l2(wrow + min(o, geo.d_row - 1));
        }
        __syncthreads();                                          // the previous item is done with the buffers
        if (tid < TR) srow[tid] = tid < nrows ? (GU ? src[row0 + tid] : row0 + tid) : -1;
        __syncthreads();                                          // srow
        // the rows past the item's end are not loaded: a warp entirely past it skips the products, and the columns
        // of a partial one are never written (no reduction mixes columns)
// The newer ring is the existing sm_120+ path. Earlier targets require an explicit build opt-in.
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200 || (__CUDA_ARCH__ >= 800 && defined(STRATA_CUDA_IQ_CUR_SLOT)))
        auto load_act = [&](int s, int slot) {
            uint8_t* st = stages + slot * ACT_STAGE;
            for (int c = copy_tid; c < TR * 5; c += NT) {
                const int r = c / 5, q = c % 5;
                if (r < nrows) cp16(st + r * AB + q * 16, act + (size_t) srow[r] * ACT_LD + s * AB + q * 16);
            }
        };
#else
        auto load_act = [&](int s) {
            uint8_t* st = stages + (s % AST) * ACT_STAGE;
            for (int c = tid; c < TR * 5; c += NT) {
                const int r = c / 5, q = c % 5;
                if (r < nrows) cp16(st + r * AB + q * 16, act + (size_t) srow[r] * ACT_LD + s * AB + q * 16);
            }
        };
#endif
        auto put = [&](const uint32_t (&raw)[RAW], int buf) {
            if (!dec) return;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
            if constexpr (halves) {
                const int r = raw[9];
                uint32_t q[4];
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const uint32_t a = ((raw[k] >> (4*(r>>1))) & 0x0f0f0f0fu)
                                     | (((raw[4+k] >> (2*r)) & 0x03030303u) << 4);
                    q[k] = ((a | 0x80808080u) - 0x20202020u) ^ 0x80808080u;
                }
                const int part = 2 * uj + piece;
                *(uint4*)(wt + buf * WT_BYTES + ur * WLD + 16*part) = make_uint4(q[0],q[1],q[2],q[3]);
                ws[buf * WS_FLOATS + ur * 4 + part] = half_at(raw[8]) * (float)(int8_t)(raw[8] >> 16);
                return;
            }
            if constexpr (scheduled && KLEAN && !F16 && (WT == T_Q4_K || WT == T_Q5_K)) {
                // Each lane owns 16 adjacent bytes. Write both nibbles locally.
                // The two lanes still publish the original pair of scale/minimum records.
                const uint32_t h = raw[5], ib = h >> 24;
                const uint32_t sc = ib < 4 ? h & 63u : (h & 15u) | ((h >> 10) & 48u);
                const uint32_t mn = ib < 4 ? (h >> 8) & 63u : ((h >> 4) & 15u) | ((h >> 18) & 48u);
                const float scale = half_at(raw[4]) * (float) sc;
                const float minimum = -(half_at(raw[4] >> 16) * (float) mn);
                uint32_t lo[4], hi[4];
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    lo[k] = raw[k] & 0x0f0f0f0fu;
                    hi[k] = (raw[k] >> 4) & 0x0f0f0f0fu;
                    if constexpr (WT == T_Q5_K) {
                        const uint32_t upper = raw[6+k] >> (ib & 6u);
                        lo[k] |= (upper & 0x01010101u) << 4;
                        hi[k] |= (upper & 0x02020202u) << 3;
                    }
                }
                uint4* dest = (uint4*) (wt + buf * WT_BYTES + ur * WLD + 16 * uj);
                dest[0] = make_uint4(lo[0], lo[1], lo[2], lo[3]);
                dest[2] = make_uint4(hi[0], hi[1], hi[2], hi[3]);
                *(float2*) (ws + buf * WS_FLOATS + ur * 4 + 2 * uj) = make_float2(scale, minimum);
                return;
            }
#endif
            uint32_t q[8];
            float s0, s1;
            if constexpr (KLEAN) {   // load_unit's words back from the lean ones (a shuffle with the row's other thread)
                uint32_t f[raw_words(WT)];
                kq_lean_expand<WT>(raw, uj, f);
                convert<WT>(f, sgrid, kv, q, s0, s1);
            } else
            convert<WT>(raw, sgrid, kv, q, s0, s1);
            if constexpr (F16) {   // two 16-value groups of 8 half2 words (the permuted order above)
                uint4* d = (uint4*) (wt + buf * WT_BYTES + ur * WLDX + 64 * uj);
#pragma unroll
                for (int k = 0; k < 2; ++k) {
                    const __half2 sc = __float2half2_rn(k ? s1 : s0);
                    uint32_t lo[4], hi[4];
#pragma unroll
                    for (int w = 0; w < 4; ++w) i8x4_h2(q[4 * k + w], sc, lo[w], hi[w]);
                    d[2 * k] = make_uint4(lo[0], lo[1], lo[2], lo[3]);
                    d[2 * k + 1] = make_uint4(hi[0], hi[1], hi[2], hi[3]);
                }
            } else {
            uint4* d = (uint4*) (wt + buf * WT_BYTES + ur * WLD + 32 * uj);
            d[0] = make_uint4(q[0], q[1], q[2], q[3]);
            d[1] = make_uint4(q[4], q[5], q[6], q[7]);
            *(float2*) (ws + buf * WS_FLOATS + ur * 4 + 2 * uj) = make_float2(s0, s1);
            }
        };
#pragma unroll
        for (int s = 0; s < AST - 1; ++s) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200 || (__CUDA_ARCH__ >= 800 && defined(STRATA_CUDA_IQ_CUR_SLOT)))
            if (s < NS) load_act(s, s);
#else
            if (s < NS) load_act(s);
#endif
            if constexpr (SWT) { if (s < 2) sw_copy(s); }   // slots 0 and 1 go with the first two activation groups
            cp_commit();
        }
        if constexpr (SWT) {   // slot 0 in; with two-stage slots slot 1 too (its first stage, 2, is read at the end of the first iteration, before any later wait)
            if constexpr (SW_SPB == 2) cp_wait<0>(); else cp_wait<AST - 2>();
            __syncthreads();
        }
        uint32_t raw[RAW] = {};
        uint32_t pc[NP];   // stage s + 2's pieces in flight (load_unit_l)
        // (the two-pass loads exist for the NT = 256 instances' formats only: no Q5_0 instance takes them)
        auto issue = [&](int s) { if constexpr (TWO_PASS) { LdIssue l{pc, 0}; uint32_t w[5]; load_unit_l<WT>(l, unit(s), sub(s), w); } };
        auto take = [&](int s) { if constexpr (TWO_PASS) { LdTake l{pc, 0}; load_unit_l<WT>(l, unit(s), sub(s), raw); } };
        if constexpr (SWT) { if (dec) load_sw(0, raw); } else
        if constexpr (KLEAN) { if (dec) kq_lean_load<WT>(unit(0), sub(0), uj, raw); } else
        if (dec) load_unit<WT>(unit(0), sub(0), raw);
        if (dec && TWO_PASS && 2 < NS) issue(2);
        put(raw, 0);
        if constexpr (SWT) { if (dec) load_sw(1, raw); } else
        if constexpr (KLEAN) { if (dec) kq_lean_load<WT>(unit(1), sub(1), uj, raw); } else
        if (dec) load_unit<WT>(unit(1), sub(1), raw);
        // a warp whose rows are all past the tile's end only takes part in the loads
        const bool on0 = nb0 < nrows, on1 = nb0 + 8 < nrows;
        float acc[MT][2][4];
#pragma unroll
        for (int i = 0; i < MT; ++i)
#pragma unroll
            for (int n = 0; n < 2; ++n)
#pragma unroll
                for (int q = 0; q < 4; ++q) acc[i][n][q] = 0.0f;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200 || (__CUDA_ARCH__ >= 800 && defined(STRATA_CUDA_IQ_CUR_SLOT)))
        static_assert(AST == 2 || AST == 3 || AST == 4, "AST ring depth");
        int cur_slot = 0;
        for (int s = 0; s < NS; ++s) {
            const int cs = (AST == 3) ? cur_slot : (s & (AST - 1));
            const int ls = (AST == 3) ? (cs == 0 ? 2 : cs - 1) : ((s + AST - 1) & (AST - 1));
            cp_wait<AST - 2>();
            __syncthreads();
            if (s + AST - 1 < NS) load_act(s + AST - 1, ls);
            if constexpr (SWT) { if (s % SW_SPB == SW_SPB - 2) sw_copy(s / SW_SPB + 2); }   // the ring slot's last reader is behind this stage's barrier; the copy is waited for two slots on
            cp_commit();
            if (!SWT && GU && (s & 3) == 0) prefetch_sb((s >> 2) + PF);
            if (on0) {
                const uint8_t* W = wt + (s & 1) * WT_BYTES;
                const float* S = ws + (s & 1) * WS_FLOATS;
                const uint8_t* sa = stages + cs * ACT_STAGE;
                if constexpr (F16) {
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        uint32_t bq[4];                           // {n0 k 0-15, n0 16-31, n1 0-15, n1 16-31}: token nb0 + 8 n + g
                        ldsm4(bq, sa + b_off + 32 * h);
                        uint32_t bh[2][2][2];                     // [n][16-value group][b0, b1]
#pragma unroll
                        for (int n = 0; n < 2; ++n) {
                            const __half2 dxh = __float2half2_rn(*(const float*) (sa + (nb0 + 8 * n + g) * AB + 64 + 4 * h));
#pragma unroll
                            for (int k = 0; k < 2; ++k) i8x4_h2(bq[2 * n + k], dxh, bh[n][k][0], bh[n][k][1]);
                        }
#pragma unroll
                        for (int i = 0; i < MT; ++i)
#pragma unroll
                            for (int k = 0; k < 2; ++k) {
                                uint32_t a[4];
                                ldsm4(a, W + a_off + 16 * i * WLDX + 64 * h + 32 * k);
                                mma16h(acc[i][0], a, bh[0][k][0], bh[0][k][1]);
                                mma16h(acc[i][1], a, bh[1][k][0], bh[1][k][1]);
                            }
                    }
                } else
                if constexpr (WT == T_Q2_0 && T75_DEV) {
                    // Turing, Q2_0: one d per 64 values, so the stage's two halves share their weight scale - each row's dot
                    // is d (dx_0 dot_0 + dx_1 dot_1): the activation scales per half, then d once
                    float2 dx[2][2];
#pragma unroll
                    for (int n = 0; n < 2; ++n)
#pragma unroll
                        for (int cc = 0; cc < 2; ++cc) dx[n][cc] = *(const float2*) (sa + (nb0 + 8 * n + 2 * tig + cc) * AB + 64);
                    uint32_t bq0[4], bq1[4];                      // the two halves' {n0 0-15, n0 16-31, n1 0-15, n1 16-31}
                    ldsm4(bq0, sa + b_off);
                    ldsm4(bq1, sa + b_off + 32);
#pragma unroll
                    for (int i = 0; i < MT; ++i) {
                        uint32_t a0[4], a1[4];
                        ldsm4(a0, W + a_off + 16 * i * WLD);
                        ldsm4(a1, W + a_off + 16 * i * WLD + 32);
                        const float wa = S[(W_STEP * wf + 16 * i + g) * 4], wb = S[(W_STEP * wf + 16 * i + 8 + g) * 4];
#pragma unroll
                        for (int n = 0; n < 2; ++n) {
                            int d0[4], d1[4];
                            mma32(d0, a0, bq0[2 * n], bq0[2 * n + 1]);
                            mma32(d1, a1, bq1[2 * n], bq1[2 * n + 1]);
#pragma unroll
                            for (int q = 0; q < 4; ++q) {
                                const float t = fmaf(dx[n][q & 1].y, dotf(d1[q]), dx[n][q & 1].x * dotf(d0[q]));
                                acc[i][n][q] = fmaf(q < 2 ? wa : wb, t, acc[i][n][q]);
                            }
                        }
                    }
                } else
#pragma unroll 1
                for (int h = 0; h < 2; ++h) {                     // the stage's two 32-value halves
                    // Load only this half's activation scales (and code sums for has_min formats), halving live scale regs across the 4 m-tiles
                    float dxh[2][2];
                    float sxh[2][2];
#pragma unroll
                    for (int n = 0; n < 2; ++n)
#pragma unroll
                        for (int cc = 0; cc < 2; ++cc) {
                            const float d = *(const float*) (sa + (nb0 + 8 * n + 2 * tig + cc) * AB + 64 + 4 * h);
                            dxh[n][cc] = d;
                            if constexpr (has_min(WT))
                                sxh[n][cc] = d * (*(const float*) (sa + (nb0 + 8 * n + 2 * tig + cc) * AB + 72 + 4 * h));
                        }
                    uint32_t bq[4];                               // {n0 bytes 0-15, n0 16-31, n1 0-15, n1 16-31}
                    ldsm4(bq, sa + b_off + 32 * h);
                    int q2_u0[2][2], q2_u1[2][2];
                    if constexpr (WT == T_Q2_K) {
#pragma unroll
                        for (int nn = 0; nn < 2; ++nn) {
                            int t0 = __dp4a((int) bq[2 * nn], 0x01010101, 0);
                            int t1 = __dp4a((int) bq[2 * nn + 1], 0x01010101, 0);
                            t0 += __shfl_xor_sync(0xffffffffu, t0, 1);
                            t0 += __shfl_xor_sync(0xffffffffu, t0, 2);
                            t1 += __shfl_xor_sync(0xffffffffu, t1, 1);
                            t1 += __shfl_xor_sync(0xffffffffu, t1, 2);
                            q2_u0[nn][0] = __shfl_sync(0xffffffffu, t0, 8 * tig);
                            q2_u0[nn][1] = __shfl_sync(0xffffffffu, t0, 8 * tig + 4);
                            q2_u1[nn][0] = __shfl_sync(0xffffffffu, t1, 8 * tig);
                            q2_u1[nn][1] = __shfl_sync(0xffffffffu, t1, 8 * tig + 4);
                        }
                    }
#pragma unroll
                    for (int i = 0; i < MT; ++i) {
                        uint32_t a[4];                            // {rows g, g + 8} x {bytes 0-15, 16-31}
                        ldsm4(a, W + a_off + 16 * i * WLD + 32 * h);
                        const float2 swa = *(const float2*) (S + (W_STEP * wf + 16 * i + g) * 4 + 2 * h);
                        const float2 swb = *(const float2*) (S + (W_STEP * wf + 16 * i + 8 + g) * 4 + 2 * h);
                        const float wa0 = swa.x, wa1 = swa.y, wb0 = swb.x, wb1 = swb.y;
                        float da_min = 0.0f, db_min = 0.0f;
                        int ma0 = 0, ma1 = 0, mb0 = 0, mb1 = 0;
                        if constexpr (WT == T_Q2_K) {
                            const uint32_t pa = __float_as_uint(wa1), pb = __float_as_uint(wb1);
                            da_min = half_at(pa); db_min = half_at(pb);
                            ma0 = (int) ((pa >> 16) & 15u); ma1 = (int) ((pa >> 20) & 15u);
                            mb0 = (int) ((pb >> 16) & 15u); mb1 = (int) ((pb >> 20) & 15u);
                        }
#pragma unroll
                        for (int n = 0; n < 2; ++n) {
                            if constexpr (K16) {
                                // a scale per 16 weights: the two halves' dots, each times its scale, then d_x
                                int d0[4], d1[4];
                                mma16(d0, a[0], a[1], bq[2 * n]);
                                mma16(d1, a[2], a[3], bq[2 * n + 1]);
#pragma unroll
                                for (int q = 0; q < 4; ++q) {
                                    const float v = fmaf(q < 2 ? wa1 : wb1, dotf(d1[q]), (q < 2 ? wa0 : wb0) * dotf(d0[q]));
                                    acc[i][n][q] = fmaf(dxh[n][q & 1], v, acc[i][n][q]);
                                }
                            } else if constexpr (WT == T_Q2_K) {
                                int d[4];
                                mma32(d, a, bq[2 * n], bq[2 * n + 1]);
#pragma unroll
                                for (int q = 0; q < 4; ++q) {
                                    const int cc = q & 1;
                                    const int b_min = (q < 2) ? (ma0 * q2_u0[n][cc] + ma1 * q2_u1[n][cc])
                                                              : (mb0 * q2_u0[n][cc] + mb1 * q2_u1[n][cc]);
                                    const float v = (q < 2 ? wa0 : wb0) * dotf(d[q]) - (q < 2 ? da_min : db_min) * (float) b_min;
                                    acc[i][n][q] = fmaf(dxh[n][cc], v, acc[i][n][q]);
                                }
                            } else {
                                int d[4];
                                mma32(d, a, bq[2 * n], bq[2 * n + 1]);
#pragma unroll
                                for (int q = 0; q < 4; ++q) {
                                    const float p = (q < 2 ? wa0 : wb0) * (dxh[n][q & 1]);
                                    acc[i][n][q] = fmaf(p, dotf(d[q]), acc[i][n][q]);
                                    if constexpr (has_min(WT))   // w = s0 q + s1: + s1 d_x (sum of the codes), as native_w11_kernel
                                        acc[i][n][q] = fmaf(q < 2 ? wa1 : wb1, sxh[n][q & 1], acc[i][n][q]);
                                }
                            }
                        }
                    }
                }
            }
            // the next stage's weights (into the other buffer, read after the next barrier).  (Decoding them before
            // this stage's products instead was slower on the RTX 5070: a layer of 2048 / 3584 / 8192 tokens, IQ2_S
            // 5.2 / 9.5 / 17.5 ms -> 6.0 / 10.2 / 18.3.)
            if (s + 1 < NS) {
                put(raw, (s + 1) & 1);
                if (dec && s + 2 < NS) {
                    if constexpr (TWO_PASS) {
                        take(s + 2);
                        if (s + 3 < NS) issue(s + 3);
                    } else {
                        if constexpr (SWT) load_sw(s + 2, raw); else
                        if constexpr (KLEAN) kq_lean_load<WT>(unit(s + 2), sub(s + 2), uj, raw); else
                        load_unit<WT>(unit(s + 2), sub(s + 2), raw);
                    }
                }
            }
            if constexpr (AST == 3) { if (++cur_slot == 3) cur_slot = 0; }
        }
#else
        for (int s = 0; s < NS; ++s) {
            cp_wait<AST - 2>();
            __syncthreads();
            if (s + AST - 1 < NS) load_act(s + AST - 1);
            if constexpr (SWT) { if (s % SW_SPB == SW_SPB - 2) sw_copy(s / SW_SPB + 2); }   // the ring slot's last reader is behind this stage's barrier; the copy is waited for two slots on
            cp_commit();
            if (!SWT && GU && (s & 3) == 0) prefetch_sb((s >> 2) + PF);
            if (on0) {
                const uint8_t* W = wt + (s & 1) * WT_BYTES;
                const float* S = ws + (s & 1) * WS_FLOATS;
                const uint8_t* sa = stages + (s % AST) * ACT_STAGE;
                // the stage's scales: per weight row 4 (per 16 values), per routed row 2 (per 32)
                float2 dx[2][2];                                  // [n8 tile][column 2 tig + cc]
#pragma unroll
                for (int n = 0; n < 2; ++n)
#pragma unroll
                    for (int cc = 0; cc < 2; ++cc) dx[n][cc] = F16 ? float2{} : *(const float2*) (sa + (nb0 + 8 * n + 2 * tig + cc) * AB + 64);
                // (the formats with a minimum, CUDA K-quant opt-in) the activation codes' sums per 32 values, bytes 72-79
                float2 sx[2][2];
                if constexpr (has_min(WT)) {
#pragma unroll
                    for (int n = 0; n < 2; ++n)
#pragma unroll
                        for (int cc = 0; cc < 2; ++cc) {   // (A1b) d_x times the sum, once a stage: the minimum term is then one FMA
                            const float2 sm = *(const float2*) (sa + (nb0 + 8 * n + 2 * tig + cc) * AB + 72);
                            sx[n][cc] = make_float2(dx[n][cc].x * sm.x, dx[n][cc].y * sm.y);
                        }
                }
                if constexpr (F16) {
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        uint32_t bq[4];                           // {n0 k 0-15, n0 16-31, n1 0-15, n1 16-31}: token nb0 + 8 n + g
                        ldsm4(bq, sa + b_off + 32 * h);
                        uint32_t bh[2][2][2];                     // [n][16-value group][b0, b1]
#pragma unroll
                        for (int n = 0; n < 2; ++n) {
                            const __half2 dxh = __float2half2_rn(*(const float*) (sa + (nb0 + 8 * n + g) * AB + 64 + 4 * h));
#pragma unroll
                            for (int k = 0; k < 2; ++k) i8x4_h2(bq[2 * n + k], dxh, bh[n][k][0], bh[n][k][1]);
                        }
#pragma unroll
                        for (int i = 0; i < MT; ++i)
#pragma unroll
                            for (int k = 0; k < 2; ++k) {
                                uint32_t a[4];
                                ldsm4(a, W + a_off + 16 * i * WLDX + 64 * h + 32 * k);
                                mma16h(acc[i][0], a, bh[0][k][0], bh[0][k][1]);
                                if (on1) mma16h(acc[i][1], a, bh[1][k][0], bh[1][k][1]);
                            }
                    }
                } else
                if constexpr (WT == T_Q2_0 && T75_DEV) {
                    // Turing, Q2_0: one d per 64 values, so the stage's two halves share their weight scale - each row's dot
                    // is d (dx_0 dot_0 + dx_1 dot_1): the activation scales per half, then d once
                    uint32_t bq0[4], bq1[4];                      // the two halves' {n0 0-15, n0 16-31, n1 0-15, n1 16-31}
                    ldsm4(bq0, sa + b_off);
                    ldsm4(bq1, sa + b_off + 32);
#pragma unroll
                    for (int i = 0; i < MT; ++i) {
                        uint32_t a0[4], a1[4];
                        ldsm4(a0, W + a_off + 16 * i * WLD);
                        ldsm4(a1, W + a_off + 16 * i * WLD + 32);
                        const float wa = S[(W_STEP * wf + 16 * i + g) * 4], wb = S[(W_STEP * wf + 16 * i + 8 + g) * 4];
#pragma unroll
                        for (int n = 0; n < 2; ++n) {
                            if (n == 1 && !on1) break;
                            int d0[4], d1[4];
                            mma32(d0, a0, bq0[2 * n], bq0[2 * n + 1]);
                            mma32(d1, a1, bq1[2 * n], bq1[2 * n + 1]);
#pragma unroll
                            for (int q = 0; q < 4; ++q) {
                                const float t = fmaf(dx[n][q & 1].y, dotf(d1[q]), dx[n][q & 1].x * dotf(d0[q]));
                                acc[i][n][q] = fmaf(q < 2 ? wa : wb, t, acc[i][n][q]);
                            }
                        }
                    }
                } else
#pragma unroll
                for (int h = 0; h < 2; ++h) {                     // the stage's two 32-value halves
                    uint32_t bq[4];                               // {n0 bytes 0-15, n0 16-31, n1 0-15, n1 16-31}
                    ldsm4(bq, sa + b_off + 32 * h);
                    int q2_u0[2][2], q2_u1[2][2];
                    if constexpr (WT == T_Q2_K) {
#pragma unroll
                        for (int nn = 0; nn < 2; ++nn) {
                            int t0 = __dp4a((int) bq[2 * nn], 0x01010101, 0);
                            int t1 = __dp4a((int) bq[2 * nn + 1], 0x01010101, 0);
                            t0 += __shfl_xor_sync(0xffffffffu, t0, 1);
                            t0 += __shfl_xor_sync(0xffffffffu, t0, 2);
                            t1 += __shfl_xor_sync(0xffffffffu, t1, 1);
                            t1 += __shfl_xor_sync(0xffffffffu, t1, 2);
                            q2_u0[nn][0] = __shfl_sync(0xffffffffu, t0, 8 * tig);
                            q2_u0[nn][1] = __shfl_sync(0xffffffffu, t0, 8 * tig + 4);
                            q2_u1[nn][0] = __shfl_sync(0xffffffffu, t1, 8 * tig);
                            q2_u1[nn][1] = __shfl_sync(0xffffffffu, t1, 8 * tig + 4);
                        }
                    }
#pragma unroll
                    for (int i = 0; i < MT; ++i) {
                        uint32_t a[4];                            // {rows g, g + 8} x {bytes 0-15, 16-31}
                        ldsm4(a, W + a_off + 16 * i * WLD + 32 * h);
                        const float2 swa = *(const float2*) (S + (W_STEP * wf + 16 * i + g) * 4 + 2 * h);
                        const float2 swb = *(const float2*) (S + (W_STEP * wf + 16 * i + 8 + g) * 4 + 2 * h);
                        const float wa0 = swa.x, wa1 = swa.y, wb0 = swb.x, wb1 = swb.y;
                        float da_min = 0.0f, db_min = 0.0f;
                        int ma0 = 0, ma1 = 0, mb0 = 0, mb1 = 0;
                        if constexpr (WT == T_Q2_K) {
                            const uint32_t pa = __float_as_uint(wa1), pb = __float_as_uint(wb1);
                            da_min = half_at(pa); db_min = half_at(pb);
                            ma0 = (int) ((pa >> 16) & 15u); ma1 = (int) ((pa >> 20) & 15u);
                            mb0 = (int) ((pb >> 16) & 15u); mb1 = (int) ((pb >> 20) & 15u);
                        }
#pragma unroll
                        for (int n = 0; n < 2; ++n) {
                            if (n == 1 && !on1) break;
                            if constexpr (K16) {
                                // a scale per 16 weights: the two halves' dots, each times its scale, then d_x
                                int d0[4], d1[4];
                                mma16(d0, a[0], a[1], bq[2 * n]);
                                mma16(d1, a[2], a[3], bq[2 * n + 1]);
#pragma unroll
                                for (int q = 0; q < 4; ++q) {
                                    const float v = fmaf(q < 2 ? wa1 : wb1, dotf(d1[q]), (q < 2 ? wa0 : wb0) * dotf(d0[q]));
                                    acc[i][n][q] = fmaf(h ? dx[n][q & 1].y : dx[n][q & 1].x, v, acc[i][n][q]);
                                }
                            } else if constexpr (WT == T_Q2_K) {
                                int d[4];
                                mma32(d, a, bq[2 * n], bq[2 * n + 1]);
#pragma unroll
                                for (int q = 0; q < 4; ++q) {
                                    const int cc = q & 1;
                                    const int b_min = (q < 2) ? (ma0 * q2_u0[n][cc] + ma1 * q2_u1[n][cc])
                                                              : (mb0 * q2_u0[n][cc] + mb1 * q2_u1[n][cc]);
                                    const float v = (q < 2 ? wa0 : wb0) * dotf(d[q]) - (q < 2 ? da_min : db_min) * (float) b_min;
                                    acc[i][n][q] = fmaf(h ? dx[n][cc].y : dx[n][cc].x, v, acc[i][n][q]);
                                }
                            } else {
                                int d[4];
                                mma32(d, a, bq[2 * n], bq[2 * n + 1]);
#pragma unroll
                                for (int q = 0; q < 4; ++q) {
                                    const float p = (q < 2 ? wa0 : wb0) * (h ? dx[n][q & 1].y : dx[n][q & 1].x);
                                    acc[i][n][q] = fmaf(p, dotf(d[q]), acc[i][n][q]);
                                    if constexpr (has_min(WT))   // w = s0 q + s1: + s1 d_x (sum of the codes), as native_w11_kernel
                                        acc[i][n][q] = fmaf(q < 2 ? wa1 : wb1, h ? sx[n][q & 1].y : sx[n][q & 1].x, acc[i][n][q]);
                                }
                            }
                        }
                    }
                }
            }
            // the next stage's weights (into the other buffer, read after the next barrier).  (Decoding them before
            // this stage's products instead was slower on the RTX 5070: a layer of 2048 / 3584 / 8192 tokens, IQ2_S
            // 5.2 / 9.5 / 17.5 ms -> 6.0 / 10.2 / 18.3.)
            if (s + 1 < NS) {
                put(raw, (s + 1) & 1);
                if (dec && s + 2 < NS) {
                    if constexpr (TWO_PASS) {
                        take(s + 2);
                        if (s + 3 < NS) issue(s + 3);
                    } else {
                        if constexpr (SWT) load_sw(s + 2, raw); else
                        if constexpr (KLEAN) kq_lean_load<WT>(unit(s + 2), sub(s + 2), uj, raw); else
                        load_unit<WT>(unit(s + 2), sub(s + 2), raw);
                    }
                }
            }
        }
#endif
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        constexpr bool COALESCED_EP = !GU && !(WW == 2 && !SWT && has_min(WT));
#else
        constexpr bool COALESCED_EP = false;
#endif
        if constexpr (COALESCED_EP || (TR32 && GU)) __syncthreads();
#ifdef STRATA_Q4_LITE
        if constexpr (TR32 && GU) {
            // Join the two 16-feature halves before quantizing. Each Q8 block
            // needs one maximum, one scale and one code sum over all 32 features.
            constexpr int pitch = 36;
            static_assert(TR * pitch * sizeof(float) <= 2 * WT_BYTES && has_min(WT));
            float* hs = reinterpret_cast<float*>(wt);  // all decoded-weight readers have passed the barrier
            if (on0) {
#pragma unroll
                for (int n = 0; n < 2; ++n) {
                    if (n == 1 && !on1) break;
#pragma unroll
                    for (int c = 0; c < 2; ++c) {
                        const int r = nb0 + 8 * n + 2 * tig + c;
#pragma unroll
                        for (int i = 0; i < MT; ++i) {
                            const float gt = acc[i][n][c], up = acc[i][n][2 + c];
                            const float hv = gt / (1.0f + __expf(-gt)) * up;
                            hs[r * pitch + 16 * wf + 8 * i + g] = isfinite(hv) ? hv : 0.0f;
                        }
                    }
                }
            }
            __syncthreads();
            for (int r = warp; r < nrows; r += NT / 32) {
                const float h = hs[r * pitch + lane];
#if __CUDA_ARCH__ >= 800
                // Finite absolute values have the same ordering as their unsigned bit patterns.
                const float am = __uint_as_float(__reduce_max_sync(0xffffffffu, __float_as_uint(fabsf(h))));
#else
                float am = fabsf(h);
#pragma unroll
                for (int o = 16; o; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
#endif
                const float inv = am > 0.0f ? 127.0f / am : 0.0f;
                const int code = __float2int_rn(h * inv);
#if __CUDA_ARCH__ >= 800
                const int cs = __reduce_add_sync(0xffffffffu, code);
#else
                int cs = code;
#pragma unroll
                for (int o = 16; o; o >>= 1) cs += __shfl_xor_sync(0xffffffffu, cs, o);
#endif
                uint8_t* o = out + (size_t) (row0 + r) * H_ROW_BYTES + (fb >> 1) * AB;
                const int hh = fb & 1;
                o[32 * hh + lane] = (uint8_t) (int8_t) code;
                if (lane == 0) {
                    *(float*) (o + 64 + 4 * hh) = am / 127.0f;
                    *(float*) (o + 72 + 4 * hh) = (float) cs;
                }
            }
        } else
#endif
        if (on0) {
        if constexpr (GU) {
            // SwiGLU of feature (WR / 2) fb + 32 wf + 8 i + g (lane g of m tile i: rows 64 wf + 16 i + g and + 8), tile
            // rows nb0 + 8 n + 2 tig + c; H to int8 per row over the warp's 32 features (one 32-value half-block of the
            // down product's K)
            const int blk = WW * fb + wf;
#pragma unroll
            for (int n = 0; n < 2; ++n) {
                if (n == 1 && !on1) break;
#pragma unroll
                for (int c = 0; c < 2; ++c) {
                    float h[4], am = 0.0f;
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        float gt = acc[i][n][c], up = acc[i][n][2 + c];
                        if constexpr (WT == T_NVFP4) { gt *= t_gate; up *= t_up; }   // (the expert's s_gate / s_up)
                        const float hv = gt / (1.0f + __expf(-gt)) * up;
                        h[i] = isfinite(hv) ? hv : 0.0f;
                        am = fmaxf(am, fabsf(h[i]));
                    }
#pragma unroll
                    for (int o = 4; o < 32; o <<= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
                    const float inv = (am > 0.0f && isfinite(am)) ? 127.0f / am : 0.0f;
                    const int r = nb0 + 8 * n + 2 * tig + c;
                    if constexpr (is_tq(WT)) {
                        // (CUDA, STRATA_PF_FUSED_TQ=1, a Hadamard-folded down: set_down_rotation) H as FP32, n_ff values at the start of the row's
                        // own down-output row in `dm` (n_embd floats a row; the down product rewrites it only after rot_quant_h_kernel has read
                        // it): rotated and quantized there before the down product (the rotation needs the whole 128-feature block of the row)
                        if (dm != nullptr) {
                            if (r < nrows) {
#pragma unroll
                                for (int i = 0; i < 4; ++i) dm[(size_t) (row0 + r) * D_ROWS_N + (WR / 2) * fb + 32 * wf + 8 * i + g] = h[i];
                            }
                            continue;
                        }
                    }
                    if constexpr (has_min(WT) || (kKqDownGeo && WT == T_IQ4_XS)) {   // (kKqDownGeo: UD-IQ4_XS's IQ4_XS gate/up feeds a Q4_K down, which has a minimum: the sums are written behind it too)
                        // (K-quant gate/up, STRATA_PF_FUSED_KQ=1, CUDA) the down formats with a minimum (Q5_1) read the codes' sum
                        // per 32 values from the H block's spare bytes 72-79, as quant_act_nat_kernel writes them for the
                        // activations and HIP's native_w11_kernel for H: the same codes, summed over the warp's 32 features
                        int code[4], cs = 0;
#pragma unroll
                        for (int i = 0; i < 4; ++i) { code[i] = __float2int_rn(h[i] * inv); cs += code[i]; }
#pragma unroll
                        for (int o = 4; o < 32; o <<= 1) cs += __shfl_xor_sync(0xffffffffu, cs, o);
                        if (r < nrows) {
                            uint8_t* o = out + (size_t) (row0 + r) * H_ROW_BYTES + (blk >> 1) * AB;
                            const int hh = blk & 1;
#pragma unroll
                            for (int i = 0; i < 4; ++i) o[32 * hh + 8 * i + g] = (uint8_t) (int8_t) code[i];
                            if (g == 0) {
                                *(float*) (o + 64 + 4 * hh) = am / 127.0f;
                                *(float*) (o + 72 + 4 * hh) = (float) cs;
                            }
                        }
                    } else if (kKqDownGeo && has_min(geo.d_type)) {
                        // Independent stage dispatch (e.g. 42x12, 11x12): down consumer needs 32-wide activation code sums even when GU does not.
                        int code[4], cs = 0;
#pragma unroll
                        for (int i = 0; i < 4; ++i) { code[i] = __float2int_rn(h[i] * inv); cs += code[i]; }
#pragma unroll
                        for (int o = 4; o < 32; o <<= 1) cs += __shfl_xor_sync(0xffffffffu, cs, o);
                        if (r < nrows) {
                            uint8_t* o = out + (size_t) (row0 + r) * H_ROW_BYTES + (blk >> 1) * AB;
                            const int hh = blk & 1;
#pragma unroll
                            for (int i = 0; i < 4; ++i) o[32 * hh + 8 * i + g] = (uint8_t) (int8_t) code[i];
                            if (g == 0) {
                                *(float*) (o + 64 + 4 * hh) = am / 127.0f;
                                *(float*) (o + 72 + 4 * hh) = (float) cs;
                            }
                        }
                    } else
                    if (r < nrows) {
                        uint8_t* o = out + (size_t) (row0 + r) * H_ROW_BYTES + (blk >> 1) * AB;
                        const int hh = blk & 1;
#pragma unroll
                        for (int i = 0; i < 4; ++i) o[32 * hh + 8 * i + g] = (uint8_t) (int8_t) __float2int_rn(h[i] * inv);
                        if (g == 0) *(float*) (o + 64 + 4 * hh) = am / 127.0f;
                    }
                }
            }
        } else if constexpr (COALESCED_EP) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            static_assert((size_t) (NT / 32) * kDownEpBytes <= (size_t) 2 * WT_BYTES,
                          "down epilogue warp staging must fit inside wt double-buffer");
            const float scale = (WT == T_NVFP4) ? t_down : 1.0f;
#ifdef STRATA_Q4_LITE
            down_epilogue_coalesced<MW, 2, WT == T_NVFP4, DM16, MT>(smem, dm, acc, row0, nrows, rbase, scale);
#else
            down_epilogue_coalesced<WW, 2, WT == T_NVFP4, DM16>(smem, dm, acc, row0, nrows, rbase, scale);
#endif
#endif
        } else {
#pragma unroll
            for (int i = 0; i < MT; ++i)
#pragma unroll
                for (int n = 0; n < 2; ++n) {
                    if (n == 1 && !on1) break;
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        const int r = nb0 + 8 * n + 2 * tig + (q & 1);
                        if (r < nrows) {
                            float v = acc[i][n][q];
                            if constexpr (WT == T_NVFP4) v *= t_down;   // (the expert's s_down)
                            if constexpr (DM16) {
                                const __half hv = __float2half_rn(v);
                                reinterpret_cast<uint16_t*>(dm)[(size_t) (row0 + r) * kMoeEmbd + rbase + W_STEP * wf + 16 * i + 8 * (q >> 1) + g] =
                                    *reinterpret_cast<const uint16_t*>(&hv);
                            } else {
                                dm[(size_t) (row0 + r) * kMoeEmbd + rbase + W_STEP * wf + 16 * i + 8 * (q >> 1) + g] = v;
                            }
                        }
                    }
                }
        }
        }
        if constexpr (COALESCED_EP || TR32) __syncthreads();
#ifdef STRATA_Q4_LITE
        }  // next populated half of the metadata tile
#endif
    }
#endif
