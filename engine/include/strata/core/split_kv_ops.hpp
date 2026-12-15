#pragma once
#include "strata/core/layer.hpp"
#include "strata/kernels/kv_fp8.hpp"
#include "strata/kernels/kv_q4.hpp"
#include "strata/kernels/kv_q8.hpp"

namespace strata::core {

enum class KvPlane { F16, I8, F8, Q4 };
struct SplitKvPlanes {
    KvPlane k, v;
    bool rotate_k, rotate_v;
    bool hybrid() const { return k != v; }
};

inline SplitKvPlanes split_kv_planes(const QsaState& st, bool fp8 = kernels::kv_fp8_enabled()) {
    if (st.kv_hybrid) return {KvPlane::I8, KvPlane::Q4, false, true};
    const auto type = st.kv_q4 ? KvPlane::Q4 : st.kv_int8 ? (fp8 ? KvPlane::F8 : KvPlane::I8) : KvPlane::F16;
    return {type, type, st.kv_rot, st.kv_rot};
}

inline bool split_kv_format_supported(const QsaState& st) {
    return (st.kv_mode == 0 || st.kv_mode == 1) && !(st.kv_hybrid && kernels::kv_fp8_enabled());
}

// Inputs are compact rank-local rows. FP8 shares the Q8 layout and launchers.
inline void qsa_kv_append_steps(const QsaState& st, const int32_t* step, float* kcur, float* vcur,
                                int count, const kernels::QsaShapes& sh, void* cs) {
    using namespace kernels;
    const auto planes = split_kv_planes(st);
    const int stride = int(sh.n_head_kv * sh.head_dim);
    if (planes.rotate_k) fwht256_inplace_cuda(kcur, count * sh.n_head_kv, cs);
    if (planes.rotate_v) fwht256_inplace_cuda(vcur, count * sh.n_head_kv, cs);
    const bool mirror = st.host.present();
    if (planes.hybrid()) {
        const KvHostPools hk = kv_hybrid_k_half(st.host);
        const KvHostPools hv = kv_hybrid_v_half(st.host);
        kv_append_q8_steps(st.k_q, st.k_q, st.k_scale, st.k_scale, st.page_table, step, kStepCount,
                           kcur, kcur, stride, count, sh, cs, mirror ? &hk : nullptr);
        kv_append_q4_steps(st.v_q4, st.v_q4, st.page_table, step, kStepCount, count, vcur, vcur, sh, cs,
                           mirror ? &hv : nullptr);
    } else if (planes.k == KvPlane::Q4) {
        kv_append_q4_steps(st.k_q4, st.v_q4, st.page_table, step, kStepCount, count, kcur, vcur, sh, cs,
                           mirror ? &st.host : nullptr);
    } else if (planes.k != KvPlane::F16) {
        kv_append_q8_steps(st.k_q, st.v_q, st.k_scale, st.v_scale, st.page_table, step, kStepCount,
                           kcur, vcur, stride, count, sh, cs, mirror ? &st.host : nullptr);
    } else {
        kv_append_steps(st.k_pool, st.v_pool, st.page_table, step, kStepCount,
                        kcur, vcur, stride, count, sh, cs, mirror ? &st.host : nullptr);
    }
}

}  // namespace strata::core
