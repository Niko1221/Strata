// Thin TU wrapper compiling upstream fitq_moe.cu (Copyright 2026 Morrowmake, Apache-2.0) + host launchers.
#include "fitq_moe.cu"
#include "fitq_launch.cuh"

namespace strata::kernels::fitq_detail {

constexpr size_t kPre4T16SharedBytes = 21648;

void launch_moe_u1_2phase_128(tf_fitq::MoePlan p, tf_fitq::MoeSide gu, tf_fitq::MoeSide dn,
                              float* y, int ldy, ::MoeMix gu_mx, ::MoeMix dn_mx,
                              const uint16_t* x_in, const uint32_t* gu_isign,
                              const uint32_t* dn_isign, int dn_sstride,
                              int topk, int gu_sc, int dn_sc, int dn_rot_in, cudaStream_t s) {
    tf_fitq_moe_u1_2phase_128<<<128, 128, 0, s>>>(
        p, gu, dn, y, ldy, gu_mx, dn_mx, x_in, gu_isign, dn_isign, dn_sstride, topk, gu_sc, dn_sc, dn_rot_in);
}

int query_moe_u1f_max_ctas(int sms) {
    int occ = 0;
    if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, tf_fitq_moe_u1f, 256, 0) != cudaSuccess || occ <= 0) {
        (void) cudaGetLastError();
        return 0;
    }
    return occ * sms;
}

void launch_moe_u1f(int grid_ctas, tf_fitq::MoePlan p, tf_fitq::MoeSide gu, tf_fitq::MoeSide dn,
                    ::MoeMix gu_mx, ::MoeMix dn_mx, const uint16_t* x_bf16, const float* x_f32,
                    const uint32_t* gu_isign, const uint32_t* dn_isign, int dn_sstride,
                    int topk, int gu_sc, int dn_sc, int dn_rot_in, int tpp,
                    float* y, int ldy, cudaStream_t s) {
    tf_fitq_moe_u1f<<<grid_ctas, 256, 0, s>>>(
        p, gu, dn, gu_mx, dn_mx, x_bf16, x_f32, gu_isign, dn_isign, dn_sstride,
        topk, gu_sc, dn_sc, dn_rot_in, tpp, y, ldy);
}

void launch_moe_planrot_t16_fast(int rows, tf_fitq::MoePlan p, tf_fitq::MoeSide gu, tf_fitq::MoeSide dn,
                                 ::MoeMix mx_gu, ::MoeMix mx_dn, int single_gu, int single_dn,
                                 uint8_t* codes_gu, uint8_t* codes_dn, int* live_out,
                                 const uint16_t* x_bf16, const float* x_f32,
                                 const uint32_t* gu_isign, cudaStream_t s) {
    tf_fitq_moe_planrot_t16_fast<<<1 + rows, 256, 0, s>>>(
        p, gu, dn, mx_gu, mx_dn, single_gu, single_dn, codes_gu, codes_dn, live_out,
        x_bf16, x_f32, gu_isign, rows);
}

void launch_moe_selfplan_t16_fast(tf_fitq::MoePlan p, tf_fitq::MoeSide gu, tf_fitq::MoeSide dn,
                                  ::MoeMix mx_gu, ::MoeMix mx_dn,
                                  int single_gu, int single_dn,
                                  uint8_t* codes_gu, uint8_t* codes_dn, int* live_out,
                                  cudaStream_t s) {
    tf_fitq_moe_selfplan_t16_fast<<<1, 256, 0, s>>>(
        p, gu, dn, mx_gu, mx_dn, single_gu, single_dn, codes_gu, codes_dn, live_out);
}

void launch_moe_pre4_t16_rf(int grid_ctas, const tf_fitq::Seg* segs, const uint8_t* codes,
                            const int* live, int per_u, cudaStream_t s) {
    tf_fitq_moe_pre4_t16_rf<<<grid_ctas, 128, kPre4T16SharedBytes, s>>>(segs, codes, live, per_u);
}

void launch_moe_act_r256_fast(int routed_pairs, const __nv_bfloat16* H, int ldh,
                              const uint32_t* signs, const int* sidx, int sstride,
                              int8_t* xq, int ldx, float* amax_out, int* sum_out,
                              cudaStream_t s) {
    tf_fitq_moe_act_r256_fast<<<routed_pairs, 64, 0, s>>>(
        H, ldh, signs, sidx, sstride, xq, ldx, amax_out, sum_out);
}

void launch_moe_act_r512_fast(int routed_pairs, const __nv_bfloat16* H, int ldh,
                              const uint32_t* signs, const int* sidx, int sstride,
                              int8_t* xq, int ldx, float* amax_out, int* sum_out,
                              cudaStream_t s) {
    tf_fitq_moe_act_r512_fast<<<routed_pairs, 64, 0, s>>>(
        H, ldh, signs, sidx, sstride, xq, ldx, amax_out, sum_out);
}

void launch_moe_pre4_t16_out(int grid_ctas, const tf_fitq::Seg* segs, const uint8_t* codes,
                             const int* live, int per_u, float* y_f32, int ldy,
                             const int* members, const uint16_t* hdn_base, cudaStream_t s) {
    tf_fitq_moe_pre4_t16_out<<<grid_ctas, 128, kPre4T16SharedBytes, s>>>(
        segs, codes, live, per_u, y_f32, ldy, members, hdn_base);
}


void launch_moe_selfplan_seg_fast(tf_fitq::MoePlan p, tf_fitq::MoeSide gu, tf_fitq::MoeSide dn,
                                  ::MoeMix mx_gu, ::MoeMix mx_dn,
                                  int single_gu, int single_dn,
                                  uint8_t* codes_gu, uint8_t* codes_dn, int* live_out,
                                  int seg_tok, cudaStream_t s) {
    tf_fitq_moe_selfplan_seg_fast<<<1, 256, 0, s>>>(
        p, gu, dn, mx_gu, mx_dn, single_gu, single_dn, codes_gu, codes_dn, live_out, seg_tok);
}

void launch_moe_pre4_t64_rf(int grid_ctas, const tf_fitq::Seg* segs, const uint8_t* codes,
                            const int* live, int per_u, cudaStream_t s) {
    tf_fitq_moe_pre4_mix_t6_o4_rf<<<grid_ctas, 128, tf_fitq::Pre4W3::SMEM_T6, s>>>(segs, codes, live, per_u);
}

void launch_moe_pre4_t64_out(int grid_ctas, const tf_fitq::Seg* segs, const uint8_t* codes,
                             const int* live, int per_u, float* y_f32, int ldy,
                             const int* members, const uint16_t* hdn_base, cudaStream_t s) {
    tf_fitq_moe_pre4_mix_t6_o4_out<<<grid_ctas, 128, tf_fitq::Pre4W3::SMEM_T6, s>>>(
        segs, codes, live, per_u, y_f32, ldy, members, hdn_base);
}

void launch_moe_pre8_t128_rf(int grid_ctas, const tf_fitq::Seg* segs, const uint8_t* codes,
                             const int* live, int per_u, cudaStream_t s) {
    tf_fitq_moe_pre8_mix_t6_rf<<<grid_ctas, 256, tf_fitq::Pre8W3::SMEM_T6, s>>>(segs, codes, live, per_u);
}

void launch_moe_pre8_t128_out(int grid_ctas, const tf_fitq::Seg* segs, const uint8_t* codes,
                              const int* live, int per_u, float* y_f32, int ldy,
                              const int* members, const uint16_t* hdn_base, cudaStream_t s) {
    tf_fitq_moe_pre8_mix_t6_out<<<grid_ctas, 256, tf_fitq::Pre8W3::SMEM_T6, s>>>(
        segs, codes, live, per_u, y_f32, ldy, members, hdn_base);
}

}  // namespace strata::kernels::fitq_detail

