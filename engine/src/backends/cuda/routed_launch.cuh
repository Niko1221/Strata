#pragma once

// Include in the native expert translation unit to reuse its device symbols.
// The caller has already selected the algorithm and shape before graph capture.
namespace strata::cuda_provider {
bool launch_routed(const PreparedRoutedOp& op, const kernels::NativeExpertLayout& L,
                   const unsigned long long* ptr, const int32_t* start, const int32_t* count,
                   const int32_t* dst, const int32_t* tok, int64_t cap, int64_t entries,
                   const void* x, void* scratch, float* out, void* stream, int64_t grid) {
    using namespace strata::kernels;
    const bool is_kq = (op.gu_type == 12 || op.gu_type == 13) && (op.down_type == 13 || op.down_type == 14) &&
                       op.gu_type != op.down_type;
    const bool is_nvfp4 = op.gu_type == 40 && op.down_type == 40;
    if (cap != op.capacity || entries != cap || cap <= 0 || grid != op.grid || grid < 0 ||
        op.gu_type != L.gu_type || op.down_type != L.d_type || L.n_ff != 512 || L.n_embd != 2048 ||
        L.had_block || L.gu_nib || !ptr || !start || !count || !dst || !tok ||
        !x || !scratch || !out || !stream || (!is_kq && !is_nvfp4) ||
        (is_kq && L.tail_off != 0) || (is_nvfp4 && L.tail_off == 0)) return false;
    const auto s = static_cast<cudaStream_t>(stream);
    const auto* X = static_cast<const block_q8_1*>(x);
    const size_t stride = (size_t(entries) * L.n_ff * sizeof(float) + 255) & ~size_t(255);
    auto* hq = reinterpret_cast<block_q8_1*>(static_cast<uint8_t*>(scratch) + 3 * stride);
    const auto mark = [&](int variant) {
        dispatch::kernel(dispatch::kExpert, variant, L.gu_type, (int)L.n_embd, (int)L.n_ff, L.d_type);
    };
    mark(0);
    switch (op.path) {
    case RoutedPath::nvfp4_tc_sm120: {
#if !defined(__HIPCC__) && !defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_GPU_METAL)
        if (!is_nvfp4 || L.tail_off == 0 || op.threads != 256 || (grid && grid < cap) || op.streaming) return false;
        if (nvfp4_decode_sm120_available() &&
            nvfp4_decode_sm120_grouped(L, ptr, start, count, dst, tok, cap, entries, x, scratch, out, stream)) {
            mark(2);
            return true;
        }
        // Fallback cleanly to subwarp_m8 when TC kernel declines the shape or device.
        const dim3 gg(16, unsigned(cap)), gd(32, unsigned(cap)), nt(256);
        const size_t sg = LDS_NT * 64 * sizeof(block_q8_1), sd = LDS_NT * 16 * sizeof(block_q8_1);
        const int32_t* index = nullptr;
        launch_pdl(native_gu_fused_kernel<40, 256, false, true>, gg, nt, sg, s, ptr, start, count, tok, X, L, hq, index);
        check("routed/nvfp4_gu");
        mark(1);
        launch_pdl(native_down_lds_kernel<40, 256, false, true>, gd, nt, sd, s, ptr, start, count, dst, hq, L, out, index);
        break;
#else
        return false;
#endif
    }
    case RoutedPath::nvfp4_subwarp_m8: {
#if !defined(__HIPCC__) && !defined(__HIP_PLATFORM_AMD__)
        if (!is_nvfp4 || L.tail_off == 0 || op.threads != 256 || (grid && grid < cap) || op.streaming) return false;
        const dim3 gg(16, unsigned(cap)), gd(32, unsigned(cap)), nt(256);
        const size_t sg = LDS_NT * 64 * sizeof(block_q8_1), sd = LDS_NT * 16 * sizeof(block_q8_1);
        const int32_t* index = nullptr;
        launch_pdl(native_gu_fused_kernel<40, 256, false, true>, gg, nt, sg, s, ptr, start, count, tok, X, L, hq, index);
        check("routed/nvfp4_gu");
        mark(1);
        launch_pdl(native_down_lds_kernel<40, 256, false, true>, gd, nt, sd, s, ptr, start, count, dst, hq, L, out, index);
        break;
#else
        return false;
#endif
    }
    case RoutedPath::fused_gu_m8: {
        if (!is_kq || op.threads != 512 || (grid && grid < cap)) return false;
        if (op.streaming) return false;
        const dim3 gg(16, unsigned(cap)), gd(32, unsigned(cap)), nt(512);
        const size_t sg = LDS_NT * 64 * sizeof(block_q8_1), sd = LDS_NT * 16 * sizeof(block_q8_1);
        const int32_t* index = nullptr;
        if (op.gu_type == 12)
            launch_pdl(native_gu_fused_kernel<12,512>, gg, nt, sg, s, ptr, start, count, tok, X, L, hq, index);
        else
            launch_pdl(native_gu_fused_kernel<13,512>, gg, nt, sg, s, ptr, start, count, tok, X, L, hq, index);
        check("routed/fused");
        mark(1);
        if (op.down_type == 13)
            launch_pdl(native_down_lds_kernel<13,512>, gd, nt, sd, s, ptr, start, count, dst, hq, L, out, index);
        else
            launch_pdl(native_down_lds_kernel<14,512>, gd, nt, sd, s, ptr, start, count, dst, hq, L, out, index);
        break;
    }
    case RoutedPath::split_m0: {
        if (!is_kq || op.threads != 256) return false;
        const unsigned y = unsigned(grid && grid < cap ? grid : cap);
        const dim3 gg(128,y), gd(256,y);
        float* gate = static_cast<float*>(scratch);
        auto* up = reinterpret_cast<float*>(static_cast<uint8_t*>(scratch) + stride);
        mark(3);
        if (op.gu_type == 12)
            native_gu_kernel<12><<<gg,256,0,s>>>(ptr,start,count,tok,X,L,gate,up);
        else
            native_gu_kernel<13><<<gg,256,0,s>>>(ptr,start,count,tok,X,L,gate,up);
        check("routed/split");
        swiglu_q8_1_entries_kernel<<<unsigned(entries*2),256,0,s>>>(gate,up,start,count,512,hq);
        check("routed/swiglu");
        if (op.down_type == 13)
            native_down_kernel<13><<<gd,256,0,s>>>(ptr,start,count,dst,hq,L,out);
        else
            native_down_multi_kernel<14,true><<<gd,256,0,s>>>(ptr,start,count,dst,hq,L,out);
        break;
    }
    default: return false;
    }
    check("routed/down");
    return true;
}
} // namespace strata::cuda_provider
