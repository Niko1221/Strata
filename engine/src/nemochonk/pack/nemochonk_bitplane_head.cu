// =============================================================================
// engine/src/nemochonk/nemochonk_bitplane_head.cu
//
// Progressive Split Bit-Plane `CODEC_S8_K` LM Head Implementation:
//   - Mode 1: Split `4-Bit + 4-Bit` Hi/Lo Cauchy-Schwarz `min_p`-Lossless Screen
//   - Mode 2: Exact `6-Bit + 2-Bit` Short-List Screen (<= 3 CTAs/SM producer cap)
//   - Row Gather Helper (`extract_exact_vocab_row_fp32`)
//   - `certify_zero_false_negatives` Oracle Verifier
//
// Compiles both under `g++ -x c++ -DNEMOCHONK_SIM_GPU=1 -std=c++20 -O3` and
// native CUDA (`nvcc`) / HIP (`hipcc`).
// =============================================================================

#include "strata/nemochonk/nemochonk_bitplane_head.hpp"
#include "strata/nemochonk/nemochonk_sim_cuda.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

#if !defined(NEMOCHONK_SIM_GPU) && (defined(__CUDACC__) || defined(__HIPCC__))
#define STRATA_NC_BITPLANE_GPU 1
#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#define sncMalloc             hipMalloc
#define sncFree               hipFree
#define sncMemcpy             hipMemcpy
#define sncMemcpyAsync        hipMemcpyAsync
#define sncMemsetAsync        hipMemsetAsync
#define sncStreamSynchronize  hipStreamSynchronize
#define sncDeviceGetAttribute hipDeviceGetAttribute
#define sncGetDevice          hipGetDevice
#define sncMemcpyH2D          hipMemcpyHostToDevice
#define sncMemcpyD2H          hipMemcpyDeviceToHost
#define sncAttrSmCount        hipDeviceAttributeMultiprocessorCount
#define sncStream_t           hipStream_t
#define sncError_t            hipError_t
#define sncSuccess            hipSuccess
#define sncGetLastError       hipGetLastError
#else
#include <cuda_runtime.h>
#define sncMalloc             cudaMalloc
#define sncFree               cudaFree
#define sncMemcpy             cudaMemcpy
#define sncMemcpyAsync        cudaMemcpyAsync
#define sncMemsetAsync        cudaMemsetAsync
#define sncStreamSynchronize  cudaStreamSynchronize
#define sncDeviceGetAttribute cudaDeviceGetAttribute
#define sncGetDevice          cudaGetDevice
#define sncMemcpyH2D          cudaMemcpyHostToDevice
#define sncMemcpyD2H          cudaMemcpyDeviceToHost
#define sncAttrSmCount        cudaDevAttrMultiProcessorCount
#define sncStream_t           cudaStream_t
#define sncError_t            cudaError_t
#define sncSuccess            cudaSuccess
#define sncGetLastError       cudaGetLastError
#endif
#else
#define STRATA_NC_BITPLANE_GPU 0
#endif

namespace strata::nemochonk {

// -----------------------------------------------------------------------------
// DeviceState PIMPL (CUDA / HIP or HostSimGpu)
// -----------------------------------------------------------------------------
struct ProgressiveBitplaneLmHead::DeviceState {
    void*    stream         = nullptr;
    bool     device_ready   = false;
    uint32_t hw_sm_count    = kDefaultSimSmCount;

#if STRATA_NC_BITPLANE_GPU
    float*   d_eff_scales   = nullptr;
    uint8_t* d_hi4          = nullptr;
    uint8_t* d_mid2         = nullptr;
    uint8_t* d_lo2          = nullptr;
    float*   d_h            = nullptr;
    float*   d_h_sum        = nullptr;
    float*   d_h_l1         = nullptr;
    float*   d_y_hi         = nullptr;
    float*   d_ub           = nullptr;
    float*   d_logits       = nullptr;
    uint8_t* d_mask         = nullptr;
    uint32_t* d_pass2_cnt   = nullptr;
    float*   d_lb_max       = nullptr;
    size_t   cap_vocab      = 0;
    size_t   cap_dim        = 0;
#endif

    void release() noexcept {
#if STRATA_NC_BITPLANE_GPU
        auto free_ptr = [](auto*& p) {
            if (p != nullptr) {
                (void)sncFree(p);
                p = nullptr;
            }
        };
        free_ptr(d_eff_scales);
        free_ptr(d_hi4);
        free_ptr(d_mid2);
        free_ptr(d_lo2);
        free_ptr(d_h);
        free_ptr(d_h_sum);
        free_ptr(d_h_l1);
        free_ptr(d_y_hi);
        free_ptr(d_ub);
        free_ptr(d_logits);
        free_ptr(d_mask);
        free_ptr(d_pass2_cnt);
        free_ptr(d_lb_max);
        cap_vocab = 0;
        cap_dim   = 0;
#endif
        device_ready = false;
    }

    ~DeviceState() { release(); }
};

#if STRATA_NC_BITPLANE_GPU
namespace {

__device__ __forceinline__ float atomicMaxFloat(float* addr, float val) {
    int* addr_as_i = reinterpret_cast<int*>(addr);
    int old = *addr_as_i;
    int assumed;
    do {
        assumed = old;
        if (__int_as_float(assumed) >= val) break;
        old = atomicCAS(addr_as_i, assumed, __float_as_int(val));
    } while (assumed != old);
    return __int_as_float(old);
}

__global__ void k_compute_h_stats(
    const float* __restrict__ h,
    size_t num_groups,
    float* __restrict__ h_sum,
    float* __restrict__ h_l1
) {
    const size_t g = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (g >= num_groups) return;
    const float* hg = h + g * kSubgroupWeights;
    float s = 0.0f;
    float l1 = 0.0f;
    for (size_t j = 0; j < kSubgroupWeights; ++j) {
        const float v = hg[j];
        s  += v;
        l1 += fabsf(v);
    }
    h_sum[g] = s;
    h_l1[g]  = l1;
}

__global__ void k_bitplane_pass1_4b4b(
    const float*   __restrict__ eff_scales,
    const uint8_t* __restrict__ q_hi4,
    const float*   __restrict__ h,
    const float*   __restrict__ h_sum,
    const float*   __restrict__ h_l1,
    size_t vocab_size,
    size_t num_groups,
    size_t half_k,
    float* __restrict__ y_hi,
    float* __restrict__ ub,
    float* __restrict__ lb_max_out
) {
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    float local_lb = -1e38f;

    for (size_t v = tid; v < vocab_size; v += stride) {
        const float*   eff_v = eff_scales + v * num_groups;
        const uint8_t* hi_v  = q_hi4 + v * half_k;
        float acc_hi = 0.0f;
        float acc_ub = 0.0f;
        for (size_t g = 0; g < num_groups; ++g) {
            const float*   hg   = h + g * kSubgroupWeights;
            const uint8_t* hi_g = hi_v + g * 32u;
            float dot_hi = 0.0f;
            for (size_t j = 0; j < 32u; ++j) {
                const uint8_t b = hi_g[j];
                const float qh0 = static_cast<float>(static_cast<int>(b & 0x0Fu) - 8);
                const float qh1 = static_cast<float>(static_cast<int>((b >> 4) & 0x0Fu) - 8);
                dot_hi += qh0 * hg[2u * j + 0u] + qh1 * hg[2u * j + 1u];
            }
            const float e_g = eff_v[g];
            acc_hi += e_g * (16.0f * dot_hi + 7.5f * h_sum[g]);
            acc_ub += e_g * h_l1[g];
        }
        acc_ub *= 7.5f;
        y_hi[v] = acc_hi;
        ub[v]   = acc_ub;
        local_lb = fmaxf(local_lb, acc_hi - acc_ub);
    }
    if (local_lb > -1e37f) {
        atomicMaxFloat(lb_max_out, local_lb);
    }
}

__global__ void k_bitplane_pass2_4b4b(
    const float*   __restrict__ eff_scales,
    const uint8_t* __restrict__ q_mid2,
    const uint8_t* __restrict__ q_lo2,
    const float*   __restrict__ h,
    const float*   __restrict__ y_hi,
    const float*   __restrict__ ub,
    const float*   __restrict__ lb_max_ptr,
    float          log_minp_shift,
    size_t         vocab_size,
    size_t         num_groups,
    size_t         quarter_k,
    float*         __restrict__ out_logits,
    uint8_t*       __restrict__ pass2_mask,
    uint32_t*      __restrict__ pass2_cnt
) {
    const float thresh = (*lb_max_ptr) + log_minp_shift - 1e-5f;
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    uint32_t local_cnt = 0u;

    for (size_t v = tid; v < vocab_size; v += stride) {
        if (y_hi[v] + ub[v] >= thresh) {
            pass2_mask[v] = 1u;
            ++local_cnt;
            const float*   eff_v = eff_scales + v * num_groups;
            const uint8_t* m2_v  = q_mid2 + v * quarter_k;
            const uint8_t* l2_v  = q_lo2  + v * quarter_k;
            float acc_lo = 0.0f;
            for (size_t g = 0; g < num_groups; ++g) {
                const float*   hg   = h + g * kSubgroupWeights;
                const uint8_t* m2_g = m2_v + g * 16u;
                const uint8_t* l2_g = l2_v + g * 16u;
                float dot_lo = 0.0f;
                for (size_t k = 0; k < 16u; ++k) {
                    const uint8_t mb = m2_g[k];
                    const uint8_t lb = l2_g[k];
                    for (size_t c = 0; c < 4u; ++c) {
                        const uint32_t q_lo4 = (((mb >> (2u * c)) & 0x03u) << 2) |
                                                ((lb >> (2u * c)) & 0x03u);
                        dot_lo += (static_cast<float>(q_lo4) - 7.5f) * hg[4u * k + c];
                    }
                }
                acc_lo += eff_v[g] * dot_lo;
            }
            out_logits[v] = y_hi[v] + acc_lo;
        } else {
            pass2_mask[v] = 0u;
            out_logits[v] = y_hi[v];
        }
    }
    if (local_cnt > 0u) {
        atomicAdd(pass2_cnt, local_cnt);
    }
}

__global__ void k_bitplane_pass1_6b2b(
    const float*   __restrict__ eff_scales,
    const uint8_t* __restrict__ q_hi4,
    const uint8_t* __restrict__ q_mid2,
    const float*   __restrict__ h,
    const float*   __restrict__ h_sum,
    const float*   __restrict__ h_l1,
    size_t vocab_size,
    size_t num_groups,
    size_t half_k,
    size_t quarter_k,
    float* __restrict__ y_hi,
    float* __restrict__ ub,
    float* __restrict__ lb_max_out
) {
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    float local_lb = -1e38f;

    for (size_t v = tid; v < vocab_size; v += stride) {
        const float*   eff_v = eff_scales + v * num_groups;
        const uint8_t* hi_v  = q_hi4  + v * half_k;
        const uint8_t* m2_v  = q_mid2 + v * quarter_k;
        float acc_hi = 0.0f;
        float acc_ub = 0.0f;
        for (size_t g = 0; g < num_groups; ++g) {
            const float*   hg   = h + g * kSubgroupWeights;
            const uint8_t* hi_g = hi_v + g * 32u;
            const uint8_t* m2_g = m2_v + g * 16u;
            float dot_hi6 = 0.0f;
            for (size_t k = 0; k < 16u; ++k) {
                const uint8_t hb0 = hi_g[2u * k + 0u];
                const uint8_t hb1 = hi_g[2u * k + 1u];
                const uint8_t mb  = m2_g[k];
                const int qh4_0 = static_cast<int>(hb0 & 0x0Fu) - 8;
                const int qh4_1 = static_cast<int>((hb0 >> 4) & 0x0Fu) - 8;
                const int qh4_2 = static_cast<int>(hb1 & 0x0Fu) - 8;
                const int qh4_3 = static_cast<int>((hb1 >> 4) & 0x0Fu) - 8;
                const int qh6_0 = (qh4_0 << 2) | static_cast<int>(mb & 0x03u);
                const int qh6_1 = (qh4_1 << 2) | static_cast<int>((mb >> 2) & 0x03u);
                const int qh6_2 = (qh4_2 << 2) | static_cast<int>((mb >> 4) & 0x03u);
                const int qh6_3 = (qh4_3 << 2) | static_cast<int>((mb >> 6) & 0x03u);
                dot_hi6 += static_cast<float>(qh6_0) * hg[4u * k + 0u]
                         + static_cast<float>(qh6_1) * hg[4u * k + 1u]
                         + static_cast<float>(qh6_2) * hg[4u * k + 2u]
                         + static_cast<float>(qh6_3) * hg[4u * k + 3u];
            }
            const float e_g = eff_v[g];
            acc_hi += e_g * (4.0f * dot_hi6 + 1.5f * h_sum[g]);
            acc_ub += e_g * h_l1[g];
        }
        acc_ub *= 1.5f;
        y_hi[v] = acc_hi;
        ub[v]   = acc_ub;
        local_lb = fmaxf(local_lb, acc_hi - acc_ub);
    }
    if (local_lb > -1e37f) {
        atomicMaxFloat(lb_max_out, local_lb);
    }
}

__global__ void k_bitplane_pass2_6b2b(
    const float*   __restrict__ eff_scales,
    const uint8_t* __restrict__ q_lo2,
    const float*   __restrict__ h,
    const float*   __restrict__ y_hi,
    const float*   __restrict__ ub,
    const float*   __restrict__ lb_max_ptr,
    float          log_minp_shift,
    size_t         vocab_size,
    size_t         num_groups,
    size_t         quarter_k,
    float*         __restrict__ out_logits,
    uint8_t*       __restrict__ pass2_mask,
    uint32_t*      __restrict__ pass2_cnt
) {
    const float thresh = (*lb_max_ptr) + log_minp_shift - 1e-5f;
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    uint32_t local_cnt = 0u;

    for (size_t v = tid; v < vocab_size; v += stride) {
        if (y_hi[v] + ub[v] >= thresh) {
            pass2_mask[v] = 1u;
            ++local_cnt;
            const float*   eff_v = eff_scales + v * num_groups;
            const uint8_t* l2_v  = q_lo2 + v * quarter_k;
            float acc_lo2 = 0.0f;
            for (size_t g = 0; g < num_groups; ++g) {
                const float*   hg   = h + g * kSubgroupWeights;
                const uint8_t* l2_g = l2_v + g * 16u;
                float dot_lo2 = 0.0f;
                for (size_t k = 0; k < 16u; ++k) {
                    const uint8_t lb = l2_g[k];
                    dot_lo2 += (static_cast<float>(lb & 0x03u) - 1.5f) * hg[4u * k + 0u]
                             + (static_cast<float>((lb >> 2) & 0x03u) - 1.5f) * hg[4u * k + 1u]
                             + (static_cast<float>((lb >> 4) & 0x03u) - 1.5f) * hg[4u * k + 2u]
                             + (static_cast<float>((lb >> 6) & 0x03u) - 1.5f) * hg[4u * k + 3u];
                }
                acc_lo2 += eff_v[g] * dot_lo2;
            }
            out_logits[v] = y_hi[v] + acc_lo2;
        } else {
            pass2_mask[v] = 0u;
            out_logits[v] = y_hi[v];
        }
    }
    if (local_cnt > 0u) {
        atomicAdd(pass2_cnt, local_cnt);
    }
}

} // namespace
#endif // STRATA_NC_BITPLANE_GPU

// -----------------------------------------------------------------------------
// ProgressiveBitplaneLmHead Lifecycle & Setup
// -----------------------------------------------------------------------------
ProgressiveBitplaneLmHead::ProgressiveBitplaneLmHead()
    : dev_(std::make_unique<DeviceState>()) {}

ProgressiveBitplaneLmHead::~ProgressiveBitplaneLmHead() = default;
ProgressiveBitplaneLmHead::ProgressiveBitplaneLmHead(ProgressiveBitplaneLmHead&&) noexcept = default;
ProgressiveBitplaneLmHead& ProgressiveBitplaneLmHead::operator=(ProgressiveBitplaneLmHead&&) noexcept = default;

void ProgressiveBitplaneLmHead::clear() noexcept {
    if (dev_) dev_->release();
    vocab_size_ = 0;
    hidden_dim_ = 0;
    num_sb_row_ = 0;
    num_groups_ = 0;
    eff_scales_.clear();
    q_hi4_packed_.clear();
    q_mid2_packed_.clear();
    q_lo2_packed_.clear();
}

void ProgressiveBitplaneLmHead::set_native_stream(void* stream) noexcept {
    if (dev_) dev_->stream = stream;
}

void ProgressiveBitplaneLmHead::set_simulated_sm_count(uint32_t sm_count) noexcept {
    sim_sm_count_ = (sm_count > 0u) ? sm_count : 1u;
    if (dev_) dev_->hw_sm_count = sim_sm_count_;
}

bool ProgressiveBitplaneLmHead::init_from_s8k_bytes(
    const uint8_t* s8k_raw,
    size_t         vocab_size,
    size_t         hidden_dim,
    bool           upload_device
) {
    clear();
    if (s8k_raw == nullptr || vocab_size == 0u || hidden_dim == 0u ||
        (hidden_dim % kSuperblockWeights) != 0u) {
        return false;
    }

    vocab_size_ = vocab_size;
    hidden_dim_ = hidden_dim;
    num_sb_row_ = hidden_dim / kSuperblockWeights;
    num_groups_ = hidden_dim / kSubgroupWeights;

    const size_t half_k    = hidden_dim_ / 2u;
    const size_t quarter_k = hidden_dim_ / 4u;

    eff_scales_.resize(vocab_size_ * num_groups_);
    q_hi4_packed_.resize(vocab_size_ * half_k);
    q_mid2_packed_.resize(vocab_size_ * quarter_k);
    q_lo2_packed_.resize(vocab_size_ * quarter_k);

    const size_t row_s8k_bytes = num_sb_row_ * 262u;
    for (size_t v = 0; v < vocab_size_; ++v) {
        const uint8_t* row_ptr = s8k_raw + v * row_s8k_bytes;
        float*         eff_dst = eff_scales_.data() + v * num_groups_;
        uint8_t*       hi4_dst = q_hi4_packed_.data() + v * half_k;
        uint8_t*       m2_dst  = q_mid2_packed_.data() + v * quarter_k;
        uint8_t*       l2_dst  = q_lo2_packed_.data() + v * quarter_k;

        for (size_t sb = 0; sb < num_sb_row_; ++sb) {
            const uint8_t* bp = row_ptr + sb * 262u;
            uint16_t d_f16 = 0u;
            std::memcpy(&d_f16, bp, sizeof(uint16_t));
            const float d_eff = bitplane_detail::fp16_to_fp32(d_f16);
            for (size_t g = 0; g < 4u; ++g) {
                eff_dst[sb * 4u + g] = d_eff * (static_cast<float>(bp[2u + g]) / 255.0f);
            }

            const int8_t* q = reinterpret_cast<const int8_t*>(bp + 6u);
            uint8_t* hi4_sb = hi4_dst + sb * 128u;
            uint8_t* m2_sb  = m2_dst  + sb * 64u;
            uint8_t* l2_sb  = l2_dst  + sb * 64u;

            for (size_t j = 0; j < 128u; ++j) {
                const int8_t  q0    = q[2u * j + 0u];
                const int8_t  q1    = q[2u * j + 1u];
                const int8_t  q0_hi = static_cast<int8_t>(q0 >> 4);
                const int8_t  q1_hi = static_cast<int8_t>(q1 >> 4);
                const uint8_t n0_hi = static_cast<uint8_t>(q0_hi + 8) & 0x0Fu;
                const uint8_t n1_hi = static_cast<uint8_t>(q1_hi + 8) & 0x0Fu;
                hi4_sb[j] = static_cast<uint8_t>(n0_hi | (n1_hi << 4));
            }

            for (size_t k = 0; k < 64u; ++k) {
                uint8_t mb = 0u;
                uint8_t lb = 0u;
                for (size_t c = 0; c < 4u; ++c) {
                    const uint8_t qu = static_cast<uint8_t>(q[4u * k + c]);
                    const uint8_t m2 = (qu >> 2) & 0x03u;
                    const uint8_t l2 = qu & 0x03u;
                    mb |= static_cast<uint8_t>(m2 << (2u * c));
                    lb |= static_cast<uint8_t>(l2 << (2u * c));
                }
                m2_sb[k] = mb;
                l2_sb[k] = lb;
            }
        }
    }

#if STRATA_NC_BITPLANE_GPU
    if (upload_device) {
        int dev_id = 0;
        int sm_cnt = static_cast<int>(kDefaultSimSmCount);
        if (sncGetDevice(&dev_id) == sncSuccess) {
            (void)sncDeviceGetAttribute(&sm_cnt, sncAttrSmCount, dev_id);
        }
        dev_->hw_sm_count = (sm_cnt > 0) ? static_cast<uint32_t>(sm_cnt) : kDefaultSimSmCount;

        bool ok =
            sncMalloc(reinterpret_cast<void**>(&dev_->d_eff_scales), eff_scales_.size() * sizeof(float)) == sncSuccess &&
            sncMalloc(reinterpret_cast<void**>(&dev_->d_hi4), q_hi4_packed_.size()) == sncSuccess &&
            sncMalloc(reinterpret_cast<void**>(&dev_->d_mid2), q_mid2_packed_.size()) == sncSuccess &&
            sncMalloc(reinterpret_cast<void**>(&dev_->d_lo2), q_lo2_packed_.size()) == sncSuccess &&
            sncMalloc(reinterpret_cast<void**>(&dev_->d_h), hidden_dim_ * sizeof(float)) == sncSuccess &&
            sncMalloc(reinterpret_cast<void**>(&dev_->d_h_sum), num_groups_ * sizeof(float)) == sncSuccess &&
            sncMalloc(reinterpret_cast<void**>(&dev_->d_h_l1), num_groups_ * sizeof(float)) == sncSuccess &&
            sncMalloc(reinterpret_cast<void**>(&dev_->d_y_hi), vocab_size_ * sizeof(float)) == sncSuccess &&
            sncMalloc(reinterpret_cast<void**>(&dev_->d_ub), vocab_size_ * sizeof(float)) == sncSuccess &&
            sncMalloc(reinterpret_cast<void**>(&dev_->d_logits), vocab_size_ * sizeof(float)) == sncSuccess &&
            sncMalloc(reinterpret_cast<void**>(&dev_->d_mask), vocab_size_ * sizeof(uint8_t)) == sncSuccess &&
            sncMalloc(reinterpret_cast<void**>(&dev_->d_pass2_cnt), sizeof(uint32_t)) == sncSuccess &&
            sncMalloc(reinterpret_cast<void**>(&dev_->d_lb_max), sizeof(float)) == sncSuccess;

        if (ok) {
            ok =
                sncMemcpy(dev_->d_eff_scales, eff_scales_.data(), eff_scales_.size() * sizeof(float), sncMemcpyH2D) == sncSuccess &&
                sncMemcpy(dev_->d_hi4, q_hi4_packed_.data(), q_hi4_packed_.size(), sncMemcpyH2D) == sncSuccess &&
                sncMemcpy(dev_->d_mid2, q_mid2_packed_.data(), q_mid2_packed_.size(), sncMemcpyH2D) == sncSuccess &&
                sncMemcpy(dev_->d_lo2, q_lo2_packed_.data(), q_lo2_packed_.size(), sncMemcpyH2D) == sncSuccess;
        }
        if (ok) {
            dev_->cap_vocab    = vocab_size_;
            dev_->cap_dim      = hidden_dim_;
            dev_->device_ready = true;
        } else {
            dev_->release();
        }
    }
#else
    (void)upload_device;
    if (dev_) dev_->hw_sm_count = sim_sm_count_;
#endif
    return true;
}

bool ProgressiveBitplaneLmHead::init_from_fp32_weights(
    const float* w_fp32,
    size_t       vocab_size,
    size_t       hidden_dim,
    bool         upload_device
) {
    if (w_fp32 == nullptr || vocab_size == 0u || hidden_dim == 0u ||
        (hidden_dim % kSuperblockWeights) != 0u) {
        return false;
    }
    const size_t row_s8k_bytes = (hidden_dim / kSuperblockWeights) * 262u;
    std::vector<uint8_t> s8k_buf(vocab_size * row_s8k_bytes);
    for (size_t v = 0; v < vocab_size; ++v) {
        pack_s8k_row_from_fp32(w_fp32 + v * hidden_dim, hidden_dim, s8k_buf.data() + v * row_s8k_bytes);
    }
    return init_from_s8k_bytes(s8k_buf.data(), vocab_size, hidden_dim, upload_device);
}

namespace {

inline float compute_log_minp_shift(float min_p, float temperature) noexcept {
    if (min_p <= 0.0f) return -std::numeric_limits<float>::infinity();
    if (temperature <= 1e-7f || min_p >= 1.0f) return 0.0f;
    return temperature * std::log(min_p);
}

inline void compute_host_h_stats(
    const float* h,
    size_t       num_groups,
    float*       h_sum,
    float*       h_l1
) noexcept {
    for (size_t g = 0; g < num_groups; ++g) {
        const float* hg = h + g * kSubgroupWeights;
        float s  = 0.0f;
        float l1 = 0.0f;
        for (size_t j = 0; j < kSubgroupWeights; ++j) {
            const float x = hg[j];
            s  += x;
            l1 += std::fabs(x);
        }
        h_sum[g] = s;
        h_l1[g]  = l1;
    }
}

} // namespace

// -----------------------------------------------------------------------------
// Mode 1: Split `4-Bit + 4-Bit` Hi/Lo Cauchy-Schwarz `min_p`-Lossless Screen
// -----------------------------------------------------------------------------
BitplaneEvalStats ProgressiveBitplaneLmHead::evaluate_mode1_4b4b(
    const float*          h,
    float*                out_logits,
    std::vector<uint8_t>& pass2_mask,
    float                 min_p,
    float                 temperature
) const {
    if (!ready() || h == nullptr || out_logits == nullptr) {
        return BitplaneEvalStats{};
    }

    pass2_mask.assign(vocab_size_, 0u);
    const float log_minp_shift = compute_log_minp_shift(min_p, temperature);
    const size_t half_k        = hidden_dim_ / 2u;
    const size_t quarter_k     = hidden_dim_ / 4u;

#if STRATA_NC_BITPLANE_GPU
    if (dev_ && dev_->device_ready) {
        sncStream_t st = reinterpret_cast<sncStream_t>(dev_->stream);
        const float neg_inf = -1e38f;
        const uint32_t zero = 0u;
        const uint32_t threads = 256u;
        const uint32_t blocks_stats = static_cast<uint32_t>((num_groups_ + threads - 1u) / threads);
        const uint32_t blocks_vocab = static_cast<uint32_t>(
            std::min<size_t>((vocab_size_ + threads - 1u) / threads, 1024u));

        (void)sncMemcpyAsync(dev_->d_h, h, hidden_dim_ * sizeof(float), sncMemcpyH2D, st);
        (void)sncMemcpyAsync(dev_->d_lb_max, &neg_inf, sizeof(float), sncMemcpyH2D, st);
        (void)sncMemcpyAsync(dev_->d_pass2_cnt, &zero, sizeof(uint32_t), sncMemcpyH2D, st);

        k_compute_h_stats<<<blocks_stats, threads, 0, st>>>(dev_->d_h, num_groups_, dev_->d_h_sum, dev_->d_h_l1);
        k_bitplane_pass1_4b4b<<<blocks_vocab, threads, 0, st>>>(
            dev_->d_eff_scales, dev_->d_hi4, dev_->d_h, dev_->d_h_sum, dev_->d_h_l1,
            vocab_size_, num_groups_, half_k, dev_->d_y_hi, dev_->d_ub, dev_->d_lb_max
        );
        k_bitplane_pass2_4b4b<<<blocks_vocab, threads, 0, st>>>(
            dev_->d_eff_scales, dev_->d_mid2, dev_->d_lo2, dev_->d_h,
            dev_->d_y_hi, dev_->d_ub, dev_->d_lb_max, log_minp_shift,
            vocab_size_, num_groups_, quarter_k, dev_->d_logits, dev_->d_mask, dev_->d_pass2_cnt
        );

        uint32_t pass2_cnt = 0u;
        (void)sncMemcpyAsync(out_logits, dev_->d_logits, vocab_size_ * sizeof(float), sncMemcpyD2H, st);
        (void)sncMemcpyAsync(pass2_mask.data(), dev_->d_mask, vocab_size_ * sizeof(uint8_t), sncMemcpyD2H, st);
        (void)sncMemcpyAsync(&pass2_cnt, dev_->d_pass2_cnt, sizeof(uint32_t), sncMemcpyD2H, st);
        const bool dev_ok = (sncStreamSynchronize(st) == sncSuccess) && (sncGetLastError() == sncSuccess);
        gpu::note_device_launch(dev_ok);  // on failure fall through to the host path

        const double frac = static_cast<double>(pass2_cnt) / static_cast<double>(vocab_size_);
        if (dev_ok) return BitplaneEvalStats{
            BitplaneMode::Mode1_4b4b,
            1u,
            vocab_size_,
            pass2_cnt,
            frac,
            4.1875 + 4.0 * frac,
            blocks_vocab,
            0u
        };
    }
#endif

    std::vector<float> h_sum(num_groups_, 0.0f);
    std::vector<float> h_l1(num_groups_, 0.0f);
    compute_host_h_stats(h, num_groups_, h_sum.data(), h_l1.data());

    std::vector<float> y_hi(vocab_size_);
    std::vector<float> ub(vocab_size_);
    float lb_max = -std::numeric_limits<float>::infinity();

    // Pass 1: Scan ONLY the 4-bit q_hi4 plane
    for (size_t v = 0; v < vocab_size_; ++v) {
        const float*   eff_v = eff_scales_.data() + v * num_groups_;
        const uint8_t* hi_v  = q_hi4_packed_.data() + v * half_k;

        float acc_hi = 0.0f;
        float acc_ub = 0.0f;
        for (size_t g = 0; g < num_groups_; ++g) {
            const float*   hg   = h + g * kSubgroupWeights;
            const uint8_t* hi_g = hi_v + g * 32u;
            float dot_hi = 0.0f;
            for (size_t j = 0; j < 32u; ++j) {
                const uint8_t b   = hi_g[j];
                const float   qh0 = static_cast<float>(static_cast<int>(b & 0x0Fu) - 8);
                const float   qh1 = static_cast<float>(static_cast<int>((b >> 4) & 0x0Fu) - 8);
                dot_hi += qh0 * hg[2u * j + 0u] + qh1 * hg[2u * j + 1u];
            }
            const float e_g = eff_v[g];
            acc_hi += e_g * (16.0f * dot_hi + 7.5f * h_sum[g]);
            acc_ub += e_g * h_l1[g];
        }
        acc_ub *= 7.5f;
        y_hi[v] = acc_hi;
        ub[v]   = acc_ub;
        lb_max  = std::max(lb_max, acc_hi - acc_ub);
    }

    const float thresh = std::isinf(log_minp_shift)
        ? -std::numeric_limits<float>::infinity()
        : (lb_max + log_minp_shift - 1e-5f);

    // Pass 2: Read 4-bit q_lo (= 4 * q_mid2 + q_lo2) ONLY on surviving rows
    size_t pass2_cnt = 0u;
    for (size_t v = 0; v < vocab_size_; ++v) {
        if (y_hi[v] + ub[v] >= thresh) {
            pass2_mask[v] = 1u;
            ++pass2_cnt;

            const float*   eff_v = eff_scales_.data() + v * num_groups_;
            const uint8_t* m2_v  = q_mid2_packed_.data() + v * quarter_k;
            const uint8_t* l2_v  = q_lo2_packed_.data()  + v * quarter_k;
            float acc_lo = 0.0f;
            for (size_t g = 0; g < num_groups_; ++g) {
                const float*   hg   = h + g * kSubgroupWeights;
                const uint8_t* m2_g = m2_v + g * 16u;
                const uint8_t* l2_g = l2_v + g * 16u;
                float dot_lo = 0.0f;
                for (size_t k = 0; k < 16u; ++k) {
                    const uint8_t mb = m2_g[k];
                    const uint8_t lb = l2_g[k];
                    for (size_t c = 0; c < 4u; ++c) {
                        const uint32_t q_lo4 = (((mb >> (2u * c)) & 0x03u) << 2) |
                                                ((lb >> (2u * c)) & 0x03u);
                        dot_lo += (static_cast<float>(q_lo4) - 7.5f) * hg[4u * k + c];
                    }
                }
                acc_lo += eff_v[g] * dot_lo;
            }
            out_logits[v] = y_hi[v] + acc_lo;
        } else {
            out_logits[v] = y_hi[v];
        }
    }

    const double frac = static_cast<double>(pass2_cnt) / static_cast<double>(vocab_size_);
    const uint32_t sim_ctas = static_cast<uint32_t>((vocab_size_ + 255u) / 256u);
    return BitplaneEvalStats{
        BitplaneMode::Mode1_4b4b,
        1u,
        vocab_size_,
        pass2_cnt,
        frac,
        4.1875 + 4.0 * frac,
        sim_ctas,
        0u
    };
}

// -----------------------------------------------------------------------------
// Mode 2: Exact `6-Bit + 2-Bit` Short-List Screen (`5x` tighter UB, <= 3 CTAs/SM)
// -----------------------------------------------------------------------------
BitplaneEvalStats ProgressiveBitplaneLmHead::evaluate_mode2_6b2b(
    const float*          h,
    float*                out_logits,
    std::vector<uint8_t>& pass2_mask,
    float                 min_p,
    float                 temperature,
    uint32_t              sm_count
) const {
    if (!ready() || h == nullptr || out_logits == nullptr) {
        return BitplaneEvalStats{};
    }

    pass2_mask.assign(vocab_size_, 0u);
    const float log_minp_shift = compute_log_minp_shift(min_p, temperature);
    const size_t half_k        = hidden_dim_ / 2u;
    const size_t quarter_k     = hidden_dim_ / 4u;

    const uint32_t eff_sm = (sm_count > 0u)
        ? sm_count
        : (dev_ ? dev_->hw_sm_count : sim_sm_count_);
    const uint32_t max_ctas = std::max(1u, eff_sm * kMaxMode2ProducerCtasPerSm);
    const uint32_t needed_ctas = static_cast<uint32_t>((vocab_size_ + 255u) / 256u);
    const uint32_t bounded_ctas = std::min(needed_ctas, max_ctas);

#if STRATA_NC_BITPLANE_GPU
    if (dev_ && dev_->device_ready) {
        sncStream_t st = reinterpret_cast<sncStream_t>(dev_->stream);
        const float neg_inf = -1e38f;
        const uint32_t zero = 0u;
        const uint32_t threads = 256u;
        const uint32_t blocks_stats = static_cast<uint32_t>((num_groups_ + threads - 1u) / threads);

        (void)sncMemcpyAsync(dev_->d_h, h, hidden_dim_ * sizeof(float), sncMemcpyH2D, st);
        (void)sncMemcpyAsync(dev_->d_lb_max, &neg_inf, sizeof(float), sncMemcpyH2D, st);
        (void)sncMemcpyAsync(dev_->d_pass2_cnt, &zero, sizeof(uint32_t), sncMemcpyH2D, st);

        k_compute_h_stats<<<blocks_stats, threads, 0, st>>>(dev_->d_h, num_groups_, dev_->d_h_sum, dev_->d_h_l1);
        // Bounded to at most 3 producer CTAs/SM (`bounded_ctas`)
        k_bitplane_pass1_6b2b<<<bounded_ctas, threads, 0, st>>>(
            dev_->d_eff_scales, dev_->d_hi4, dev_->d_mid2, dev_->d_h, dev_->d_h_sum, dev_->d_h_l1,
            vocab_size_, num_groups_, half_k, quarter_k, dev_->d_y_hi, dev_->d_ub, dev_->d_lb_max
        );
        k_bitplane_pass2_6b2b<<<bounded_ctas, threads, 0, st>>>(
            dev_->d_eff_scales, dev_->d_lo2, dev_->d_h,
            dev_->d_y_hi, dev_->d_ub, dev_->d_lb_max, log_minp_shift,
            vocab_size_, num_groups_, quarter_k, dev_->d_logits, dev_->d_mask, dev_->d_pass2_cnt
        );

        uint32_t pass2_cnt = 0u;
        (void)sncMemcpyAsync(out_logits, dev_->d_logits, vocab_size_ * sizeof(float), sncMemcpyD2H, st);
        (void)sncMemcpyAsync(pass2_mask.data(), dev_->d_mask, vocab_size_ * sizeof(uint8_t), sncMemcpyD2H, st);
        (void)sncMemcpyAsync(&pass2_cnt, dev_->d_pass2_cnt, sizeof(uint32_t), sncMemcpyD2H, st);
        const bool dev_ok = (sncStreamSynchronize(st) == sncSuccess) && (sncGetLastError() == sncSuccess);
        gpu::note_device_launch(dev_ok);  // on failure fall through to the host path

        const double frac = static_cast<double>(pass2_cnt) / static_cast<double>(vocab_size_);
        if (dev_ok) return BitplaneEvalStats{
            BitplaneMode::Mode2_6b2b,
            1u,
            vocab_size_,
            pass2_cnt,
            frac,
            6.1875 + 2.0 * frac,
            bounded_ctas,
            kMaxMode2ProducerCtasPerSm
        };
    }
#endif

    std::vector<float> h_sum(num_groups_, 0.0f);
    std::vector<float> h_l1(num_groups_, 0.0f);
    compute_host_h_stats(h, num_groups_, h_sum.data(), h_l1.data());

    std::vector<float> y_hi(vocab_size_);
    std::vector<float> ub(vocab_size_);
    float lb_max = -std::numeric_limits<float>::infinity();

    // Pass 1: Read 6-bit q_hi6 = 4 * q_hi4 + q_mid2 in [-32..+31]
    for (size_t v = 0; v < vocab_size_; ++v) {
        const float*   eff_v = eff_scales_.data() + v * num_groups_;
        const uint8_t* hi_v  = q_hi4_packed_.data()  + v * half_k;
        const uint8_t* m2_v  = q_mid2_packed_.data() + v * quarter_k;

        float acc_hi = 0.0f;
        float acc_ub = 0.0f;
        for (size_t g = 0; g < num_groups_; ++g) {
            const float*   hg   = h + g * kSubgroupWeights;
            const uint8_t* hi_g = hi_v + g * 32u;
            const uint8_t* m2_g = m2_v + g * 16u;
            float dot_hi6 = 0.0f;
            for (size_t k = 0; k < 16u; ++k) {
                const uint8_t hb0 = hi_g[2u * k + 0u];
                const uint8_t hb1 = hi_g[2u * k + 1u];
                const uint8_t mb  = m2_g[k];

                const int qh4_0 = static_cast<int>(hb0 & 0x0Fu) - 8;
                const int qh4_1 = static_cast<int>((hb0 >> 4) & 0x0Fu) - 8;
                const int qh4_2 = static_cast<int>(hb1 & 0x0Fu) - 8;
                const int qh4_3 = static_cast<int>((hb1 >> 4) & 0x0Fu) - 8;

                const int qh6_0 = (qh4_0 << 2) | static_cast<int>(mb & 0x03u);
                const int qh6_1 = (qh4_1 << 2) | static_cast<int>((mb >> 2) & 0x03u);
                const int qh6_2 = (qh4_2 << 2) | static_cast<int>((mb >> 4) & 0x03u);
                const int qh6_3 = (qh4_3 << 2) | static_cast<int>((mb >> 6) & 0x03u);

                dot_hi6 += static_cast<float>(qh6_0) * hg[4u * k + 0u]
                         + static_cast<float>(qh6_1) * hg[4u * k + 1u]
                         + static_cast<float>(qh6_2) * hg[4u * k + 2u]
                         + static_cast<float>(qh6_3) * hg[4u * k + 3u];
            }
            const float e_g = eff_v[g];
            acc_hi += e_g * (4.0f * dot_hi6 + 1.5f * h_sum[g]);
            acc_ub += e_g * h_l1[g];
        }
        acc_ub *= 1.5f;
        y_hi[v] = acc_hi;
        ub[v]   = acc_ub;
        lb_max  = std::max(lb_max, acc_hi - acc_ub);
    }

    const float thresh = std::isinf(log_minp_shift)
        ? -std::numeric_limits<float>::infinity()
        : (lb_max + log_minp_shift - 1e-5f);

    // Pass 2: Read 2-bit q_lo2 ONLY on surviving short-list rows
    size_t pass2_cnt = 0u;
    for (size_t v = 0; v < vocab_size_; ++v) {
        if (y_hi[v] + ub[v] >= thresh) {
            pass2_mask[v] = 1u;
            ++pass2_cnt;

            const float*   eff_v = eff_scales_.data() + v * num_groups_;
            const uint8_t* l2_v  = q_lo2_packed_.data() + v * quarter_k;
            float acc_lo2 = 0.0f;
            for (size_t g = 0; g < num_groups_; ++g) {
                const float*   hg   = h + g * kSubgroupWeights;
                const uint8_t* l2_g = l2_v + g * 16u;
                float dot_lo2 = 0.0f;
                for (size_t k = 0; k < 16u; ++k) {
                    const uint8_t lb = l2_g[k];
                    dot_lo2 += (static_cast<float>(lb & 0x03u) - 1.5f) * hg[4u * k + 0u]
                             + (static_cast<float>((lb >> 2) & 0x03u) - 1.5f) * hg[4u * k + 1u]
                             + (static_cast<float>((lb >> 4) & 0x03u) - 1.5f) * hg[4u * k + 2u]
                             + (static_cast<float>((lb >> 6) & 0x03u) - 1.5f) * hg[4u * k + 3u];
                }
                acc_lo2 += eff_v[g] * dot_lo2;
            }
            out_logits[v] = y_hi[v] + acc_lo2;
        } else {
            out_logits[v] = y_hi[v];
        }
    }

    const double frac = static_cast<double>(pass2_cnt) / static_cast<double>(vocab_size_);
    return BitplaneEvalStats{
        BitplaneMode::Mode2_6b2b,
        1u,
        vocab_size_,
        pass2_cnt,
        frac,
        6.1875 + 2.0 * frac,
        bounded_ctas,
        kMaxMode2ProducerCtasPerSm
    };
}

BitplaneEvalStats ProgressiveBitplaneLmHead::evaluate_two_pass_min_p(
    const float*          h,
    float*                out_logits,
    std::vector<uint8_t>& pass2_mask,
    float                 min_p,
    float                 temperature,
    BitplaneMode          mode
) const {
    if (mode == BitplaneMode::Mode2_6b2b) {
        return evaluate_mode2_6b2b(h, out_logits, pass2_mask, min_p, temperature);
    }
    return evaluate_mode1_4b4b(h, out_logits, pass2_mask, min_p, temperature);
}

BitplaneEvalStats ProgressiveBitplaneLmHead::evaluate_batch_min_p(
    const float* h_batch,
    size_t       batch_rows,
    float*       out_logits_batch,
    uint8_t*     out_pass2_mask_batch,
    float        min_p,
    float        temperature,
    BitplaneMode mode,
    uint32_t     sm_count
) const {
    if (!ready() || h_batch == nullptr || out_logits_batch == nullptr || batch_rows == 0u) {
        return BitplaneEvalStats{};
    }
    const BitplaneMode chosen = (mode == BitplaneMode::Auto)
        ? ((batch_rows >= 2u) ? BitplaneMode::Mode2_6b2b : BitplaneMode::Mode1_4b4b)
        : mode;

    std::vector<uint8_t> row_mask;
    size_t total_pass2 = 0u;
    uint32_t last_ctas = 0u;
    uint32_t last_cap  = 0u;

    for (size_t r = 0; r < batch_rows; ++r) {
        const BitplaneEvalStats st = (chosen == BitplaneMode::Mode2_6b2b)
            ? evaluate_mode2_6b2b(
                  h_batch + r * hidden_dim_,
                  out_logits_batch + r * vocab_size_,
                  row_mask,
                  min_p,
                  temperature,
                  sm_count)
            : evaluate_mode1_4b4b(
                  h_batch + r * hidden_dim_,
                  out_logits_batch + r * vocab_size_,
                  row_mask,
                  min_p,
                  temperature);
        total_pass2 += st.pass2_evaluated_rows;
        last_ctas = st.producer_ctas_launched;
        last_cap  = st.max_ctas_per_sm_applied;
        if (out_pass2_mask_batch != nullptr) {
            std::memcpy(
                out_pass2_mask_batch + r * vocab_size_,
                row_mask.data(),
                vocab_size_ * sizeof(uint8_t)
            );
        }
    }

    const double avg_frac = static_cast<double>(total_pass2) /
        static_cast<double>(batch_rows * vocab_size_);
    const double base_bpw = (chosen == BitplaneMode::Mode2_6b2b) ? 6.1875 : 4.1875;
    const double p2_bpw   = (chosen == BitplaneMode::Mode2_6b2b) ? 2.0    : 4.0;

    return BitplaneEvalStats{
        chosen,
        batch_rows,
        vocab_size_,
        total_pass2,
        avg_frac,
        base_bpw + p2_bpw * avg_frac,
        last_ctas,
        last_cap
    };
}

// -----------------------------------------------------------------------------
// Exact Row Gather Helper for `DMTP-5` Dynamic Draft Screening Head
// -----------------------------------------------------------------------------
bool ProgressiveBitplaneLmHead::extract_exact_vocab_row_fp32(
    uint32_t token_id,
    float*   dst_row
) const noexcept {
    if (!ready() || dst_row == nullptr || static_cast<size_t>(token_id) >= vocab_size_) {
        return false;
    }

    const size_t v         = static_cast<size_t>(token_id);
    const size_t half_k    = hidden_dim_ / 2u;
    const size_t quarter_k = hidden_dim_ / 4u;

    const float*   eff_v = eff_scales_.data()    + v * num_groups_;
    const uint8_t* hi_v  = q_hi4_packed_.data()  + v * half_k;
    const uint8_t* m2_v  = q_mid2_packed_.data() + v * quarter_k;
    const uint8_t* l2_v  = q_lo2_packed_.data()  + v * quarter_k;

    for (size_t g = 0; g < num_groups_; ++g) {
        const float    e_g  = eff_v[g];
        const uint8_t* hi_g = hi_v + g * 32u;
        const uint8_t* m2_g = m2_v + g * 16u;
        const uint8_t* l2_g = l2_v + g * 16u;
        float*         dst  = dst_row + g * kSubgroupWeights;

        for (size_t k = 0; k < 16u; ++k) {
            const uint8_t hb0 = hi_g[2u * k + 0u];
            const uint8_t hb1 = hi_g[2u * k + 1u];
            const uint8_t mb  = m2_g[k];
            const uint8_t lb  = l2_g[k];

            const int qh4[4] = {
                static_cast<int>(hb0 & 0x0Fu) - 8,
                static_cast<int>((hb0 >> 4) & 0x0Fu) - 8,
                static_cast<int>(hb1 & 0x0Fu) - 8,
                static_cast<int>((hb1 >> 4) & 0x0Fu) - 8,
            };
            for (size_t c = 0; c < 4u; ++c) {
                const int qm2 = static_cast<int>((mb >> (2u * c)) & 0x03u);
                const int ql2 = static_cast<int>((lb >> (2u * c)) & 0x03u);
                const int q   = (qh4[c] << 4) + (qm2 << 2) + ql2;
                dst[4u * k + c] = e_g * static_cast<float>(q);
            }
        }
    }
    return true;
}

// -----------------------------------------------------------------------------
// Oracle Verification Helper (`0` False Negatives Under `min_p`)
// -----------------------------------------------------------------------------
BitplaneCertificationReport certify_zero_false_negatives(
    const ProgressiveBitplaneLmHead& bitplane_head,
    const uint8_t*                   s8k_raw,
    const float*                     h_batch,
    size_t                           num_vecs,
    float                            min_p,
    float                            temperature,
    BitplaneMode                     mode
) {
    if (!bitplane_head.ready() || s8k_raw == nullptr || h_batch == nullptr || num_vecs == 0u) {
        return BitplaneCertificationReport{};
    }

    const BitplaneMode eff_mode = (mode == BitplaneMode::Auto) ? BitplaneMode::Mode1_4b4b : mode;
    const size_t V              = bitplane_head.vocab_size();
    const size_t K              = bitplane_head.hidden_dim();
    const size_t row_bytes      = (K / kSuperblockWeights) * 262u;

    std::vector<float>   logits_exact(V);
    std::vector<float>   logits_2pass(V);
    std::vector<uint8_t> mask(V);

    size_t total_missed   = 0u;
    size_t top1_matches   = 0u;
    double sum_pass2_frac = 0.0;
    float  max_surv_err   = 0.0f;

    const float log_shift = compute_log_minp_shift(min_p, temperature);

    for (size_t n = 0; n < num_vecs; ++n) {
        const float* hn = h_batch + n * K;

        float  true_max   = -std::numeric_limits<float>::infinity();
        size_t best_exact = 0u;
        for (size_t v = 0; v < V; ++v) {
            const float y = s8k_row_exact_dot_fp32(s8k_raw + v * row_bytes, hn, K);
            logits_exact[v] = y;
            if (y > true_max) {
                true_max   = y;
                best_exact = v;
            }
        }

        const BitplaneEvalStats st = bitplane_head.evaluate_two_pass_min_p(
            hn, logits_2pass.data(), mask, min_p, temperature, eff_mode
        );
        sum_pass2_frac += st.pass2_fraction;

        size_t best_2pass = 0u;
        float  max_2p     = -std::numeric_limits<float>::infinity();
        const float true_cut = std::isinf(log_shift)
            ? -std::numeric_limits<float>::infinity()
            : (true_max + log_shift);

        for (size_t v = 0; v < V; ++v) {
            if (logits_2pass[v] > max_2p) {
                max_2p     = logits_2pass[v];
                best_2pass = v;
            }
            const bool is_true_survivor = (logits_exact[v] >= true_cut);
            if (is_true_survivor) {
                if (mask[v] == 0u) {
                    ++total_missed;
                } else {
                    max_surv_err = std::max(
                        max_surv_err, std::fabs(logits_exact[v] - logits_2pass[v])
                    );
                }
            }
        }
        if (best_exact == best_2pass) {
            ++top1_matches;
        }
    }

    const double avg_p2 = sum_pass2_frac / static_cast<double>(num_vecs);
    return BitplaneCertificationReport{
        eff_mode,
        num_vecs,
        V,
        K,
        min_p,
        temperature,
        total_missed,
        top1_matches,
        avg_p2,
        1.0 - avg_p2,
        max_surv_err
    };
}

} // namespace strata::nemochonk
