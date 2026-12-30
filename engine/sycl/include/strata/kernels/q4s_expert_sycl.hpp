// include/strata/kernels/q4s_expert_sycl.hpp - SYCL Q4S (.strata Section 4) routed-expert kernels for Intel Arc (Alchemist / Battlemage).
//
// Reads strata::core::Q4sBlobHeader at grp_ptr[g] + 0 and the raw .strata Section 4 body at grp_ptr[g] + 256 (kQ4sHeaderBytes).
// Supports all 8 S_K superblock codes (1..8: S1.5, S2_K..S6_K, S2_E8P, S8_K) mixed within a single grouped launch,
// and both sxd_off >= 0 (flags & kQ4sFlagHasSxd) and sxd_off < 0 (MTP.strata, no S_xd divide).
#pragma once

#include <sycl/sycl.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace strata::kernels {

#ifdef STRATA_Q4S_BMG_AOT
#ifdef STRATA_Q4_LITE
#ifdef STRATA_Q4_LITE
// Only the serving trunk stores panelled experts. Draft experts and
// the source mappings retain their native Q4S headers and offsets.
bool q4s_prepare_panel_cache(sycl::queue& queue, const uint8_t* const* slots, int count);
bool q4s_panels_active();
#endif
void q4s_publish_rotated(sycl::queue& queue, const float* x, float* rotated, int rows, const int32_t* ids,
                         const int32_t* slots, float* host, int32_t* host_ids, uint32_t* sequence);
#endif
struct FusedGrArgs;
namespace q4s_hc {
// BF16 exponent packing for the verifier only. Keep the source BF16 image for wide exponent groups.
inline constexpr size_t hc_up_rows = 8192;
inline constexpr size_t hc_up_columns = 256;
inline constexpr size_t hc_up_elements = hc_up_rows * hc_up_columns;
inline constexpr size_t hc_up_lanes = 16;
inline constexpr size_t hc_exponent_group = 64;
inline constexpr size_t hc_down_exponent_group = 32;
inline constexpr size_t hc_streams = 4;
inline constexpr size_t hc_inject_elements = hc_streams * hc_up_rows;

inline constexpr size_t hc_packed_bytes(size_t elements, size_t group = hc_exponent_group) {
    return elements + elements / 2 + elements / group;
}
inline constexpr size_t hc_up_packed_bytes = hc_packed_bytes(hc_up_elements);
inline constexpr size_t hc_down_packed_bytes = hc_packed_bytes(hc_up_elements, hc_down_exponent_group);
inline constexpr size_t hc_down_inject_packed_bytes =
    hc_down_packed_bytes + hc_packed_bytes(hc_inject_elements, hc_down_exponent_group);
// Store sign/fraction bytes, paired exponent deltas, then one exponent base per 64 values.
// The up layout stripes sign/fraction words across a subgroup and uses
// delta 15 for signed zero.
// The striped down layout stores the low BF16 byte and a nibble holding the
// sign and high-exponent delta. Delta 7 encodes signed zero in this layout.
template<bool Striped>
inline bool pack_hc_weight(const uint16_t* bf16, size_t elements, uint8_t* packed, size_t* raw_groups = nullptr) {
    constexpr size_t Group = Striped ? hc_down_exponent_group : hc_exponent_group;
    constexpr unsigned Zero = Striped ? 7 : 15;
    constexpr size_t tile = Striped ? 512 : 8 * hc_up_lanes;
    if (!elements || elements % tile != 0) return false;
    auto* deltas = packed + elements;
    auto* bases = deltas + elements / 2;
    for (size_t block = 0; block < elements; block += Group) {
        unsigned low = 255, high = 0;
        for (size_t i = block; i < block + Group; ++i) {
            const unsigned exponent = (bf16[i] >> 7) & 255u;
            if (exponent == 255 || (exponent == 0 && (bf16[i] & 127u))) return false;
            if (exponent != 0) {
                const unsigned upper = Striped ? exponent / 2 : exponent;
                low = std::min(low, upper);
                high = std::max(high, upper);
            }
        }
        if (low != 255 && high - low >= Zero) {
            // 255 cannot be a finite BF16 exponent. Mark just this group
            // to read the original instead of discarding the whole layer.
            if (!raw_groups) return false;
            ++*raw_groups;
            bases[block / Group] = 255;
            continue;
        }
        bases[block / Group] = low == 255 ? 0 : low;
        for (size_t i = block; i < block + Group; ++i) {
            const unsigned value = bf16[i], exponent = (value >> 7) & 255u;
            unsigned code = exponent ? (Striped ? exponent / 2 : exponent) - low : Zero;
            unsigned low_byte = (value & 127u) | ((value >> 8) & 128u);
            size_t sign_byte, delta_byte = i / 2;
            if constexpr (Striped) {
                // A SIMD16 subgroup handles four 128-value slices. In each
                // load, put the four lanes of each slice next to each other.
                // Each stripe contains one word for every lane.
                code |= (value >> 12) & 8u;
                low_byte = value & 255u;
                const size_t chunk = i / 8, within_tile = chunk % 64;
                const size_t stripe = chunk - within_tile + (within_tile % 16 / 4) * 16;
                const size_t lane = (within_tile / 16) * 4 + within_tile % 4;
                sign_byte = stripe * 8 + (i % 8 / 4) * 64 + lane * 4 + i % 4;
                delta_byte = stripe * 4 + lane * 4 + i % 8 / 2;
            } else {
                const size_t chunk = i / 8, lane = chunk % hc_up_lanes;
                sign_byte = (chunk - lane) * 8 + (i % 8 / 4) * (4 * hc_up_lanes) + lane * 4 + i % 4;
            }
            packed[sign_byte] = low_byte;
            if (i % 2) deltas[delta_byte] |= code << 4;
            else deltas[delta_byte] = code;
        }
    }
    return true;
}
inline constexpr size_t bank_bytes = hc_down_inject_packed_bytes + hc_up_packed_bytes;

// Single-request verifier only. All rows in each input and output plane
// are contiguous. The first row supplies the base addresses and weights.
bool read(const FusedGrArgs& first, int rows, float* xn, sycl::queue* q, const uint8_t* packed = nullptr,
          bool has_raw_groups = false);
}
#endif

/// Initializes the device-side 256x8 E8P codebook table on `q`'s device/context.
/// Idempotent and thread-safe; call before SYCL command-graph capture so capture performs zero allocation or memcpy.
bool q4s_init(sycl::queue& q);
bool q4s_init(void* stream = nullptr);

/// Float32 FWHT-128 per 128-element block across `M` rows of `K` floats (`K % 128 == 0`).
/// Bit-identical to strata::q4lite::cpu::fwht128. `x` and `y` may alias.
void q4s_fwht128(const float* x, float* y, int M, int K, void* stream);

/// Scratch bytes required by `q4s_expert_grouped` / `q4s_prefill_grouped` for up to `max_entries` routed pairs:
///   gu_scratch:  max_entries * 2 * n_ff floats (256-B aligned)
///   act_scratch: max_entries * n_ff floats     (256-B aligned)
inline size_t q4s_gu_scratch_floats(int64_t max_entries, int64_t n_ff) {
    return (size_t) max_entries * (size_t) (2 * n_ff);
}
inline size_t q4s_act_scratch_floats(int64_t max_entries, int64_t n_ff) {
    return (size_t) max_entries * (size_t) n_ff;
}

/// Grouped decode/verify kernel for Q4S (.strata Section 4) experts.
///   grp_ptr[g]:   device address of group g's [Q4sBlobHeader (256 B) | Section 4 body] (0 = skip)
///   grp_start[g]: first entry index of group g; entries are [grp_start[g], grp_start[g + 1])
///   grp_count[0]: active number of groups (read on device; <= max_groups)
///   ent_dst[e]:   output row index in `out_f32` ([*, n_embd])
///   ent_tok[e]:   input token index in `xr_f32` ([*, n_embd], already FWHT-128 rotated)
/// 0-ULP bit-identical to strata::q4lite::cpu::expert_forward (with -cl-fp32-correctly-rounded-divide-sqrt).
/// 100% SYCL command-graph capturable (zero host sync, zero allocation).
void q4s_expert_grouped(const unsigned long long* grp_ptr,
                        const int32_t* grp_start,
                        const int32_t* grp_count,
                        const int32_t* ent_dst,
                        const int32_t* ent_tok,
                        int64_t max_groups,
                        int64_t max_entries,
                        const float* xr_f32,
                        float* gu_scratch,
                        float* act_scratch,
                        float* out_f32,
                        int64_t n_embd,
                        int64_t n_ff,
#ifdef STRATA_Q4_LITE
                        void* stream, bool trunk = false);
#else
                        void* stream);
#endif

/// Grouped prompt/prefill kernel for Q4S (.strata Section 4) experts.
///   grp_ptr_dev[n_groups]:     device array of pointers to each expert's [Q4sBlobHeader | body]
///   grp_start_dev[n_groups+1]: device prefix sum of entries per expert (0 .. n_entries)
///   ent_tok_dev[n_entries]:    input token index in `xr_f32` ([T, n_embd], already FWHT-128 rotated)
///   ent_dst_dev[n_entries]:    output row index in `out_f32` ([*, n_embd])
///   max_group_rows:            maximum (grp_start[g+1] - grp_start[g]) across the `n_groups` experts
/// Uses Xe2 XMX joint_matrix (8x16x16, 256-GRF, 22-bit hi+lo exact integer weights) on Battlemage/Xe2/Xe3
/// when enabled, falling back seamlessly to the 0-ULP tile-grouped SG32 float kernel (weights read once per
/// 16-entry tile) on Alchemist, small batches, or when `force_exact` / STRATA_Q4S_EXACT=1 / STRATA_Q4_ARCH_EXACT=1.
void q4s_prefill_grouped(const uint8_t* const* grp_ptr_dev,
                         const int32_t* grp_start_dev,
                         const int32_t* ent_tok_dev,
                         const int32_t* ent_dst_dev,
                         int n_groups,
                         int n_entries,
                         int max_group_rows,
                         const float* xr_f32,
                         float* gu_scratch,
                         float* act_scratch,
                         float* out_f32,
                         int64_t n_embd,
                         int64_t n_ff,
                         void* stream,
#ifdef STRATA_Q4_LITE
                         bool force_exact = false, const int32_t* tiles = nullptr, int tile_count = 0);
#else
                         bool force_exact = false);
#endif

#if defined(STRATA_Q4S_BMG_AOT) || defined(STRATA_HAS_QWEN4_GDN_C16)
// Per-layer cache offsets in 64-byte units. The prompt path checks residency
// again when the context grows and slots can be reclaimed by the KV cache.
struct Q4sResidentLayer {
    const uint8_t* cache;
    uint32_t lines[256];
};

// Existing prompt buffers. Sorted rows are contiguous within each expert.
// slots[token * 8 + rank] is the inverse map needed for ordered combine.
struct Q4sDeviceRows {
    const uint8_t** weights;  // [256]
    int32_t* offsets;         // [257]
    int32_t* tokens;          // [T * 8]
    int32_t* experts;         // [T * 8]
    int32_t* slots;           // [T * 8]
};

bool q4s_group_routes(sycl::queue& q, const Q4sResidentLayer& layer, const int32_t* ids, int tokens,
                      Q4sDeviceRows rows, void* scratch, size_t scratch_bytes, int64_t* active);

// Q4S 2048 x 512 prompt projections. Rotate the input with FWHT-128 once per token.
// Use the upper FP16 component of each scaled activation, FP32 accumulation
// and a compact FP16 output in sorted order for the rank-ordered combine.
void q4s_project_routes(sycl::queue& q, Q4sDeviceRows rows, int groups, int entries,
                        const float* input, int tokens, float* rotated, float* gate_up, float* hidden,
                        sycl::half* down);
#endif

}  // namespace strata::kernels
