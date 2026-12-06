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
void tc8_run(const TcArgs& a) {
#if defined(STRATA_USE_HIP)
    static const int use_dx = std::getenv("STRATA_Q4_PF_I8_DIRX") ? std::atoi(std::getenv("STRATA_Q4_PF_I8_DIRX")) : 1;   // 0: the LDS tile instead of the register-direct kernel
    if (use_dx) {
        const GroupWork& wd = *a.w;
        const int max_tiles_d = std::min(wd.max_tiles, a.P / TN + wd.n_exp + 1);
        const dim3 grid_d((a.rows + 127) / 128, max_tiles_d);
        k_i8_dirx<C, DN, NS, TN / 16><<<grid_d, 128, 0, a.s>>>(a.sec4, a.desc, a.layer_base, a.slab_ptrs, wd.perm, wd.tile_e, wd.tile_j, wd.exp_start, wd.exp_cnt, wd.ntiles, a.top_k, a.rows, a.K, a.I,
                                                               reinterpret_cast<const int8_t*>(wd.xh), reinterpret_cast<const int8_t*>(wd.xl), wd.xs, a.out, e8p_dev());
        return;
    }
#endif
#if !defined(STRATA_USE_HIP)
    // Blackwell 2-stage cp.async + 0x4B400000 fast exact I2F for sub-byte expert codes (<= 38 KiB SMEM -> 2-3 CTAs/SM on sm_120)
    int dev_bw = 0;
    if constexpr (C != 8) {
        if (cudaGetDevice(&dev_bw) == cudaSuccess && bw::pf_i8_bw_on(dev_bw)) {
            const size_t smem2 = tc8_smem_bytes<C, 2>(NS, TN);
            auto kern2 = k_tc8<C, DN, NS, TN, 2>;
            cudaFuncSetAttribute(kern2, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem2));
            const GroupWork& w = *a.w;
            const int max_tiles = std::min(w.max_tiles, a.P / TN + w.n_exp + 1);
            const dim3 grid((a.rows + kTcM - 1) / kTcM, max_tiles);
            kern2<<<grid, 128, smem2, a.s>>>(a.sec4, a.desc, a.layer_base, a.slab_ptrs, w.perm, w.tile_e, w.tile_j, w.exp_start, w.exp_cnt, w.ntiles, a.top_k, a.rows, a.K, a.I,
                                             reinterpret_cast<const int8_t*>(w.xh), reinterpret_cast<const int8_t*>(w.xl), w.xs, a.out, e8p_dev());
            return;
        }
    }
#endif
    const size_t smem = tc8_smem_bytes<C>(NS, TN);
    auto kern = k_tc8<C, DN, NS, TN>;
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
void tc8_codes(const TcArgs& a) {
    if (a.mask & (1u << 1)) tc8_run<DN, NS, TN, 1>(a);
    if (a.mask & (1u << 3)) tc8_run<DN, NS, TN, 3>(a);
    if (a.mask & (1u << 4)) tc8_run<DN, NS, TN, 4>(a);
    if (a.mask & (1u << 5)) tc8_run<DN, NS, TN, 5>(a);
    if (a.mask & (1u << 6)) tc8_run<DN, NS, TN, 6>(a);
    if (a.mask & (1u << 7)) tc8_run<DN, NS, TN, 7>(a);
    if (a.mask & (1u << 8)) tc8_run<DN, NS, TN, 8>(a);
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
    if (!tc8_split(w, x, dn ? static_cast<size_t>(P) : static_cast<size_t>(P / top_k), K, ns, s)) return false;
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
