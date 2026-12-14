// src/q4lite/q4_moe_i8_host.inc - host side of the int8 tensor-core grouped experts (see q4_moe_i8_dev.inc).  Included by q4_moe.cu inside the anonymous namespace of the tensor-core host code,
// after tc_split and before tc_go.  CUDA only.
#if defined(STRATA_USE_HIP)
bool tc8_available(int dev) { return grouped_tc_available(dev); }   // wave32 WMMA: gfx11 / gfx12
#else
bool tc8_available(int dev) {
    int maj = 0;
    return cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess && maj >= 8;
}
#endif

// x [n_rows][K] floats -> the int8 slices (w.xh, w.xl reused as int8 buffers: the fp16 allocation has twice the room) and the scale of every 64-group (w.xs)
bool tc8_split(GroupWork& w, const float* x, size_t n_rows, int K, int ns, cudaStream_t s) {
    const size_t elems = n_rows * static_cast<size_t>(K);
    if (elems > w.x_cap || !w.xh || !w.xl || !w.xs) {
        scratch_epoch_bump();
        cudaFree(w.xh); cudaFree(w.xl); cudaFree(w.xm); cudaFree(w.xs);
        w.xh = w.xl = w.xm = nullptr;
        w.xs = nullptr;
        const size_t cap = std::max(elems, w.x_cap);
        const bool ok = cudaMalloc(reinterpret_cast<void**>(&w.xh), cap * 2) == cudaSuccess && cudaMalloc(reinterpret_cast<void**>(&w.xl), cap * 2) == cudaSuccess &&
                        cudaMalloc(reinterpret_cast<void**>(&w.xs), cap / 64 * 4) == cudaSuccess;
        if (!ok) { cudaFree(w.xh); cudaFree(w.xl); cudaFree(w.xm); cudaFree(w.xs); w.xh = w.xl = w.xm = nullptr; w.xs = nullptr; w.x_cap = 0; return false; }
        w.x_cap = cap;
    }
    const size_t n_groups = elems / 64;
    const unsigned blocks = static_cast<unsigned>((n_groups + 7) / 8);
    if (ns >= 2) k_split_act_i8<2><<<blocks, 256, 0, s>>>(x, n_groups, reinterpret_cast<int8_t*>(w.xh), reinterpret_cast<int8_t*>(w.xl), w.xs);
    else k_split_act_i8<1><<<blocks, 256, 0, s>>>(x, n_groups, reinterpret_cast<int8_t*>(w.xh), reinterpret_cast<int8_t*>(w.xl), w.xs);
    return true;
}

template <bool DN, int NS, int TN, int C>
void tc8_run(const TcArgs& a, int min_nt = 0) {
#if defined(STRATA_USE_HIP)
    static const int use_dx = std::getenv("STRATA_Q4_PF_I8_DIRX") ? std::atoi(std::getenv("STRATA_Q4_PF_I8_DIRX")) : 1;   // 0: the LDS tile instead of the register-direct kernel
    if (use_dx) {
        const GroupWork& wd = *a.w;
        const int c_off = DN ? 9 : 0;
        if (wd.use_code_lists && wd.code_tile_e && wd.code_ntiles) {
            const int h_cnt = wd.h_code_ntiles[c_off + C];
            const int max_tiles_d = h_cnt >= 0 ? h_cnt : std::min(wd.max_tiles, a.P / TN + wd.n_exp + 1);
            if (max_tiles_d > 0) {
                const dim3 grid_d((a.rows + 127) / 128, max_tiles_d);
                static const bool r9700_dx = r9700_pf_env_sub("STRATA_R9700_Q4_PF_DIRX", true);
                auto kc = (r9700_dx && r9700_pf_on()) ? k_i8_dirx_r9700_c<C, DN, NS, TN / 16, 0> : k_i8_dirx_c<C, DN, NS, TN / 16, 0>;
                if constexpr (C == 1 || C == 7) {
                    if (lut_mode() != 0) kc = (r9700_dx && r9700_pf_on()) ? k_i8_dirx_r9700_c<C, DN, NS, TN / 16, 1> : k_i8_dirx_c<C, DN, NS, TN / 16, 1>;
                }
                kc<<<grid_d, 128, 0, a.s>>>(
                    a.sec4, a.desc, a.layer_base, a.slab_ptrs, wd.perm,
                    wd.code_tile_e + c_off * wd.code_stride, wd.code_tile_j + c_off * wd.code_stride, wd.code_stride,
                    wd.exp_start, wd.exp_cnt, wd.code_ntiles + c_off, a.top_k, a.rows, a.K, a.I,
                    reinterpret_cast<const int8_t*>(wd.xh), reinterpret_cast<const int8_t*>(wd.xl), wd.xs, a.out, e8p_dev());
            }
            return;
        }
        const int max_tiles_d = std::min(wd.max_tiles, a.P / TN + wd.n_exp + 1);
        const dim3 grid_d((a.rows + 127) / 128, max_tiles_d);
        static const bool halo_dx = halo_q4_env_sub("STRATA_HALO_Q4_DIRX", true);
        if (halo_dx && halo_q4_on()) {
            auto kh = k_i8_dirx_halo<C, DN, NS, TN / 16, 0>;
            if constexpr (C == 1 || C == 7) {
                if (lut_mode() != 0) kh = k_i8_dirx_halo<C, DN, NS, TN / 16, 1>;
            }
            kh<<<grid_d, 128, 0, a.s>>>(a.sec4, a.desc, a.layer_base, a.slab_ptrs, wd.perm, wd.tile_e, wd.tile_j, wd.exp_start, wd.exp_cnt, wd.ntiles, a.top_k, a.rows, a.K, a.I,
                                                                        reinterpret_cast<const int8_t*>(wd.xh), reinterpret_cast<const int8_t*>(wd.xl), wd.xs, a.out, e8p_dev(), min_nt);
        } else {
            auto kx = k_i8_dirx<C, DN, NS, TN / 16, 0>;
            if constexpr (C == 1 || C == 7) {
                if (lut_mode() != 0) kx = k_i8_dirx<C, DN, NS, TN / 16, 1>;
            }
            kx<<<grid_d, 128, 0, a.s>>>(a.sec4, a.desc, a.layer_base, a.slab_ptrs, wd.perm, wd.tile_e, wd.tile_j, wd.exp_start, wd.exp_cnt, wd.ntiles, a.top_k, a.rows, a.K, a.I,
                                                                   reinterpret_cast<const int8_t*>(wd.xh), reinterpret_cast<const int8_t*>(wd.xl), wd.xs, a.out, e8p_dev());
        }
        return;
    }
#else
    (void) min_nt;
#endif
#if !defined(STRATA_USE_HIP)
    if constexpr (C == 4 || ((C == 1 || C == 2 || C == 3 || C == 7) && TN == 64)) {
        int dev = 0;
        if (cudaGetDevice(&dev) == cudaSuccess && bw::pf_i8_bw_on(dev)) {
            const size_t smem16 = tc8_smem_bytes<C, Q4I8_NST, true>(NS, TN);
            auto kern16 = k_tc8<C, DN, NS, TN, Q4I8_NST, true, 0>;
            if constexpr (C == 1 || C == 7) {
                if (lut_mode() != 0) kern16 = k_tc8<C, DN, NS, TN, Q4I8_NST, true, 1>;
            }
            cudaFuncSetAttribute(kern16, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem16));
            const GroupWork& w = *a.w;
            const int max_tiles = std::min(w.max_tiles, a.P / TN + w.n_exp + 1);
            const dim3 grid((a.rows + kTcM - 1) / kTcM, max_tiles);
            kern16<<<grid, 128, smem16, a.s>>>(a.sec4, a.desc, a.layer_base, a.slab_ptrs, w.perm, w.tile_e, w.tile_j, w.exp_start, w.exp_cnt, w.ntiles, a.top_k, a.rows, a.K, a.I,
                                               reinterpret_cast<const int8_t*>(w.xh), reinterpret_cast<const int8_t*>(w.xl), w.xs, a.out, e8p_dev());
            return;
        }
    }
#endif
    const size_t smem = tc8_smem_bytes<C>(NS, TN);
    auto kern = k_tc8<C, DN, NS, TN, Q4I8_NST, false, 0>;
    if constexpr (C == 1 || C == 7) {
        if (lut_mode() != 0) kern = k_tc8<C, DN, NS, TN, Q4I8_NST, false, 1>;
    }
#if !defined(STRATA_USE_HIP)
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem));
#endif
    const GroupWork& w = *a.w;
    const int max_tiles = std::min(w.max_tiles, a.P / TN + w.n_exp + 1);
    const dim3 grid((a.rows + kTcM - 1) / kTcM, max_tiles);
    kern<<<grid, 128, smem, a.s>>>(a.sec4, a.desc, a.layer_base, a.slab_ptrs, w.perm, w.tile_e, w.tile_j, w.exp_start, w.exp_cnt, w.ntiles, a.top_k, a.rows, a.K, a.I,
                                   reinterpret_cast<const int8_t*>(w.xh), reinterpret_cast<const int8_t*>(w.xl), w.xs, a.out, e8p_dev());
    static bool said = false;
    const cudaError_t le = cudaGetLastError();
    if (le != cudaSuccess && !said) {
        said = true;
        std::fprintf(stderr, "q4lite: int8 tensor-core expert kernel (code %d, TN %d) did not launch: %s (dynamic smem %zu, grid %u x %u)\n", C, TN, cudaGetErrorString(le), smem, grid.x, grid.y);
    }
}
template <bool DN, int NS, int TN>
void tc8_codes(const TcArgs& a, int min_nt = 0) {
    if (a.mask & (1u << 1)) tc8_run<DN, NS, TN, 1>(a, min_nt);
    if (a.mask & (1u << 2)) tc8_run<DN, NS, TN, 2>(a, min_nt);
    if (a.mask & (1u << 3)) tc8_run<DN, NS, TN, 3>(a, min_nt);
    if (a.mask & (1u << 4)) tc8_run<DN, NS, TN, 4>(a, min_nt);
    if (a.mask & (1u << 5)) tc8_run<DN, NS, TN, 5>(a, min_nt);
    if (a.mask & (1u << 6)) tc8_run<DN, NS, TN, 6>(a, min_nt);
    if (a.mask & (1u << 7)) tc8_run<DN, NS, TN, 7>(a, min_nt);
    if (a.mask & (1u << 8)) tc8_run<DN, NS, TN, 8>(a, min_nt);
}
template <bool DN, int NS>
void tc8_tn(const TcArgs& a) {
    switch (a.w->tn) {
    case 64: tc8_codes<DN, NS, 64>(a); break;
    case 32: tc8_codes<DN, NS, 32>(a); break;
    default: tc8_codes<DN, NS, 16>(a); break;
    }
}
// ns: 1 or 2 int8 activation slices
bool tc8_go(bool dn, GroupWork& w, const uint8_t* sec4, const ExpertDesc* desc, int layer_base, const uint8_t* const* slab_ptrs, int P, int top_k, int D, int I, const float* x, float* out, int ns,
            unsigned mask, cudaStream_t s) {
    const int K = dn ? I : D;
    const size_t n_rows = dn ? static_cast<size_t>(P) : static_cast<size_t>(P / top_k);
#if defined(STRATA_USE_HIP)
    static const int halo_ns = halo_q4_env_sub_int("STRATA_HALO_Q4_PF_I8_NS", 1);   // FAST default: 1-slice INT8 WMMA (36/36 golden PASS; =2 restores 2-slice)
    if ((halo_ns == 1 || halo_ns == 2) && halo_q4_fast()) ns = halo_ns;
    static const int r9700_ns = r9700_pf_env_sub_int("STRATA_R9700_Q4_PF_I8_NS", 2);
    if ((r9700_ns == 1 || r9700_ns == 2) && r9700_pf_fast()) ns = r9700_ns;
    // STRATA_HALO_Q4 (fast form): hybrid bucketed MoE for sparse TN=16 batches (C64 decode & C32/C64 MTP windows):
    //   cnt in 1..7  -> k_halo_bucketed_moe_vdot4 (Wave32 v_dot4, 0 WMMA padding waste, 1 launch for all codes)
    //   cnt in 8..16 -> k_i8_dirx_halo(..., min_nt=8) (Wave32 INT8 WMMA on dense experts only)
    static const bool bucket_moe = halo_q4_env_sub("STRATA_HALO_Q4_BUCKET_MOE", true);
    static const int use_dx_b = std::getenv("STRATA_Q4_PF_I8_DIRX") ? std::atoi(std::getenv("STRATA_Q4_PF_I8_DIRX")) : 1;
    static const bool halo_dx_b = halo_q4_env_sub("STRATA_HALO_Q4_DIRX", true);
    if (bucket_moe && use_dx_b && halo_dx_b && halo_q4_fast() && w.tn == 16 && P <= 2048) {
        if (Q8Blk* q8 = halo_q8_quant(x, n_rows, K, s)) {
            if (!tc8_split(w, x, n_rows, K, ns, s)) return false;
            const int rows = dn ? D : 2 * I;
            const int max_tiles = std::min(w.max_tiles, P / 16 + w.n_exp + 1);
            const dim3 grid_v((rows + 4 * kGRB - 1) / (4 * kGRB), max_tiles);
            if (dn) (lut_mode() != 0 ? k_halo_bucketed_moe_vdot4<true, true, 1> : k_halo_bucketed_moe_vdot4<true, true, 0>)<<<grid_v, 128, 0, s>>>(sec4, desc, layer_base, slab_ptrs, w.perm, w.tile_e, w.tile_j, w.exp_start, w.exp_cnt, w.ntiles, 16, top_k, rows, K, I, q8, out, e8p_dev());
            else (lut_mode() != 0 ? k_halo_bucketed_moe_vdot4<false, true, 1> : k_halo_bucketed_moe_vdot4<false, true, 0>)<<<grid_v, 128, 0, s>>>(sec4, desc, layer_base, slab_ptrs, w.perm, w.tile_e, w.tile_j, w.exp_start, w.exp_cnt, w.ntiles, 16, top_k, rows, K, I, q8, out, e8p_dev());
            TcArgs a{&w, sec4, desc, layer_base, slab_ptrs, P, top_k, rows, K, I, out, mask, s};
            if (dn) {
                if (ns >= 2) tc8_codes<true, 2, 16>(a, 8);
                else tc8_codes<true, 1, 16>(a, 8);
            } else {
                if (ns >= 2) tc8_codes<false, 2, 16>(a, 8);
                else tc8_codes<false, 1, 16>(a, 8);
            }
            return true;
        }
    }
#endif
#if defined(STRATA_USE_HIP)
    static const bool r9700_f16_moe = r9700_pf_env_sub("STRATA_R9700_Q4_PF_F16_WMMA", true);
    if (r9700_pf_fast() && r9700_f16_moe && w.use_code_lists && w.code_tile_e && w.code_ntiles && (w.tn == 128 || w.tn == 64 || w.tn == 32)) {
        if (r9700_f16_prep(w, x, n_rows, K, s)) {
            const int rows = dn ? D : 2 * I;
            const int c_off = dn ? 9 : 0;
            auto launch_c = [&](auto cc, auto dn_t, auto nq_t) {
                constexpr int C = decltype(cc)::value;
                constexpr bool DN_B = decltype(dn_t)::value;
                constexpr int NQ_V = decltype(nq_t)::value;
                constexpr int TN_V = 2 * NQ_V * 16;
                if (!(mask & (1u << C))) return;
                const int h_cnt = w.h_code_ntiles[c_off + C];
                const int max_t = h_cnt >= 0 ? h_cnt : std::min(w.max_tiles, P / TN_V + w.n_exp + 1);
                if (max_t <= 0) return;
                const dim3 grid_f((rows + 127) / 128, max_t);
                auto kf = k_f16_dirx_r9700_c<C, DN_B, NQ_V, 0>;
                if constexpr (C == 1 || C == 7) {
                    if (lut_mode() != 0) kf = k_f16_dirx_r9700_c<C, DN_B, NQ_V, 1>;
                }
                kf<<<grid_f, 256, 0, s>>>(
                    sec4, desc, layer_base, slab_ptrs, w.perm,
                    w.code_tile_e + c_off * w.code_stride, w.code_tile_j + c_off * w.code_stride, w.code_stride,
                    w.exp_start, w.exp_cnt, w.code_ntiles + c_off, top_k, rows, K, I,
                    reinterpret_cast<const _Float16*>(w.xh), out, e8p_dev());
            };
            auto launch_all = [&](auto dn_t, auto nq_t) {
                launch_c(std::integral_constant<int, 1>(), dn_t, nq_t);
                launch_c(std::integral_constant<int, 3>(), dn_t, nq_t);
                launch_c(std::integral_constant<int, 4>(), dn_t, nq_t);
                launch_c(std::integral_constant<int, 5>(), dn_t, nq_t);
                launch_c(std::integral_constant<int, 6>(), dn_t, nq_t);
                launch_c(std::integral_constant<int, 7>(), dn_t, nq_t);
                launch_c(std::integral_constant<int, 8>(), dn_t, nq_t);
            };
            if (dn) {
                if (w.tn == 128) launch_all(std::true_type(), std::integral_constant<int, 4>());
                else if (w.tn == 64) launch_all(std::true_type(), std::integral_constant<int, 2>());
                else launch_all(std::true_type(), std::integral_constant<int, 1>());
            } else {
                if (w.tn == 128) launch_all(std::false_type(), std::integral_constant<int, 4>());
                else if (w.tn == 64) launch_all(std::false_type(), std::integral_constant<int, 2>());
                else launch_all(std::false_type(), std::integral_constant<int, 1>());
            }
            return true;
        }
    }
#endif
    if (!tc8_split(w, x, n_rows, K, ns, s)) return false;
    TcArgs a{&w, sec4, desc, layer_base, slab_ptrs, P, top_k, dn ? D : 2 * I, K, I, out, mask, s};
    if (dn) {
        if (ns >= 2) tc8_tn<true, 2>(a);
        else tc8_tn<true, 1>(a);
    } else {
        if (ns >= 2) tc8_tn<false, 2>(a);
        else tc8_tn<false, 1>(a);
    }
    return true;
}
