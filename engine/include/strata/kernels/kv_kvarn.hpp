#pragma once

#include "strata/kernels/kv_kvarn_stream.hpp"

namespace strata::kernels {

template<int Bits>
struct alignas(16) KvarnRecord {
    static_assert(Bits >= 2 && Bits <= 8);
    // Both planes store [token][feature] codes, LSB first. K metadata
    // uses per-feature scale/zp and per-token other; V uses the reverse.
    uint8_t codes[kKvExtGroupTokens * kKvExtKvarnWidth / 8 * Bits];
    // The K and V layouts share one record ABI because both axes have the same width.
    static_assert(kKvExtGroupTokens == kKvExtKvarnWidth);
    uint16_t scale[kKvExtKvarnWidth];
    uint16_t zp[kKvExtKvarnWidth];
    uint16_t other[kKvExtGroupTokens];
};

using Kvarn4Record = KvarnRecord<4>;

template<int Bits>
constexpr bool kvarn_record_matches_abi() {
    using Record = KvarnRecord<Bits>;
    constexpr size_t payload = 2048 * Bits;
    return sizeof(Record) == payload + 768 && sizeof(Record) == kv_ext_kvarn_record_bytes(Bits) &&
           alignof(Record) == 16 && std::is_trivially_copyable_v<Record> &&
           offsetof(Record, codes) == 0 && offsetof(Record, scale) == payload &&
           offsetof(Record, zp) == payload + 256 && offsetof(Record, other) == payload + 512;
}
static_assert(kvarn_record_matches_abi<2>() && kvarn_record_matches_abi<3>() &&
              kvarn_record_matches_abi<4>() && kvarn_record_matches_abi<5>() &&
              kvarn_record_matches_abi<6>() && kvarn_record_matches_abi<7>() &&
              kvarn_record_matches_abi<8>());
static_assert(sizeof(Kvarn4Record) == kv_ext_record_bytes);

struct KvarnRecordLayout {
    uint64_t scale_offset, zp_offset, other_offset, bytes;
};

constexpr KvarnRecordLayout kvarn_record_layout(uint32_t rows, uint32_t cols, uint32_t bits) {
    if (!rows || !cols || bits < 2 || bits > 8) return {};
    // Divide into full bytes first so a valid byte count needs no overflowing bit count.
    const uint64_t elements = uint64_t{rows} * cols;
    const uint64_t payload = (elements / 8) * bits + ((elements % 8) * bits + 7) / 8;
    const uint64_t metadata = 4 * uint64_t{rows} + 2 * uint64_t{cols};
    if (payload > UINT64_MAX - metadata) return {};
    return {payload, payload + 2 * uint64_t{rows}, payload + 4 * uint64_t{rows}, payload + metadata};
}

// Tile axes are [feature][token] for keys and [token][feature] for values.
// The record buffer holds kv_ext_kvarn_record_bytes(bits) bytes. Zero iterations
// encodes the unscaled state and is useful for codec fixtures.
bool kvarn_encode_tile_cpu_fp64(const uint16_t* tile, uint32_t iterations, uint32_t bits, void* record, bool key = false);
bool kvarn_encode_tile_cpu_fp32(const uint16_t* tile, uint32_t iterations, uint32_t bits, void* record, bool key = false);
bool kvarn_decode_tile_cpu(const void* record, uint32_t bits, float* tile, bool key = false);
bool kvarn4_encode_tile_cpu_fp64(const uint16_t* tile, uint32_t iterations, Kvarn4Record& record);
bool kvarn4_encode_tile_cpu_fp32(const uint16_t* tile, uint32_t iterations, Kvarn4Record& record);
void kvarn4_decode_tile_cpu(const Kvarn4Record& record, float* tile);
void fwht256_cpu_ref(const float* source, float* target);

#if defined(STRATA_HAS_KV_EXT)
// Prepare first. Heads and head_dim describe both FP16 buffers and record planes.
// Host launches exactly the required tiles. Device launches a fixed potential grid.
// Pass the host mirror's format when using widths other than KVarN4. The kernel
// checks it against the device descriptor before touching the records.
cudaError_t kvarn_seal_eligible_host(const KvExtDesc* desc, KvExtAppend append, KvExtCurrent current,
                                    uint32_t heads, uint32_t head_dim, uint32_t tail,
                                    cudaStream_t stream, KvExtFormat format = KvExtFormat::Kvarn4);
// prepared_rows is nonzero only for a continuation of the same split window.
// The caller already sealed that prefix on this stream, in this epoch.
cudaError_t kvarn_seal_eligible_dev(const KvExtDesc* desc, const KvExtAppend* append, KvExtCurrent current,
                                   uint32_t heads, uint32_t head_dim, uint32_t max_rows,
                                   cudaStream_t stream, KvExtFormat format = KvExtFormat::Kvarn4,
                                   uint32_t prepared_rows = 0, KvarnStage stage = {});
cudaError_t kvarn_unpack_records_cuda(const void* records, uint32_t count, float* tiles,
                                     cudaStream_t stream, KvExtFormat format, bool key = false);
cudaError_t kvarn_seal_attributes(cudaFuncAttributes* attributes, uint32_t bits = 4);

template<class Launch>
cudaError_t kvarn_dispatch_bits(uint32_t bits, Launch launch) {
    switch (bits) {
        case 2: return launch(std::integral_constant<int, 2>{});
        case 3: return launch(std::integral_constant<int, 3>{});
        case 4: return launch(std::integral_constant<int, 4>{});
        case 5: return launch(std::integral_constant<int, 5>{});
        case 6: return launch(std::integral_constant<int, 6>{});
        case 7: return launch(std::integral_constant<int, 7>{});
        case 8: return launch(std::integral_constant<int, 8>{});
        default: return cudaErrorInvalidValue;
    }
}

template<class Launch>
cudaError_t kvarn_dispatch_pair(KvExtFormat format, Launch launch) {
    const auto id = static_cast<uint32_t>(format);
    const uint32_t k_bits = kv_ext_kvarn_k_bits(id), v_bits = kv_ext_kvarn_v_bits(id);
    return kvarn_dispatch_bits(k_bits, [&](auto k) {
        return kvarn_dispatch_bits(v_bits, [&](auto v) {
            if constexpr (kv_ext_kvarn_pair_compiled(k.value, v.value))
                return launch(k, v);
            return cudaErrorInvalidValue;
        });
    });
}
#endif

}  // namespace strata::kernels
