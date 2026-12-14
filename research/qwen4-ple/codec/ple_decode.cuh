#pragma once
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

// Independent of the model loader. All arrays belong to the caller and must
// stay alive for the stream/graph lifetime. Row blobs may be mapped read-only.
// Offsets and LUT use native little-endian integers. Output has no alias with
// the inputs. Every error clears all 128 output words and sets per-row status.
namespace ple {

struct Table {
    const std::uint8_t* bytes;
    const std::uint64_t* offsets;  // rows+1 entries, relative to bytes
    const std::uint16_t* lut;      // 2048 entries (width << 8 | exponent)
    std::uint64_t byte_count;
    std::uint32_t rows;
};

enum Status : unsigned {
    ok = 0, bad_id = 1, bad_offset = 2, bad_size = 4, bad_header = 8,
    bad_padding = 16, bad_code = 32, bad_tail = 64
};

namespace detail {

__device__ __forceinline__ unsigned read_le16(const std::uint8_t* p) {
    // Adjacent variable-sized rows need not be naturally aligned.
    return unsigned(p[0]) | (unsigned(p[1]) << 8);
}

struct Reader {
    const std::uint8_t* payload;
    unsigned position;   // next bit, or exclusive right edge when reversed
    unsigned unloaded;
    unsigned reversed;
    unsigned reservoir;
    unsigned available;

    __device__ __forceinline__ unsigned next(const std::uint16_t* lut, unsigned& error) {
        // At most 18 live bits. No prefix lookup can read into a neighbor.
        while (available < 11 && unloaded != 0) {
            const unsigned index = (reversed ? position - 1 : position) >> 3;
            unsigned octet = payload[index];
            const unsigned skip = (reversed ? 0u - position : position) & 7u;
            if (reversed) octet = __brev(octet) >> 24;
            const unsigned take = unloaded < 8u - skip ? unloaded : 8u - skip;
            const unsigned fragment = (octet >> (8u - skip - take)) & ((1u << take) - 1u);
            reservoir = (reservoir << take) | fragment;
            available += take;
            unloaded -= take;
            position = reversed ? position - take : position + take;
        }
        // High stale bits are masked off. Missing lookahead at the end is zero.
        const unsigned prefix = ((reservoir << 11) >> available) & 2047u;
        const unsigned entry = __ldg(lut + prefix);
        const unsigned width = entry >> 8;
        if (width == 0 || width > 11 || width > available) {
            error = bad_code;
            return 0;
        }
        available -= width;
        return entry & 255u;
    }
};

__device__ __forceinline__ void store8(std::uint16_t* dst, uint4 v) {
    if ((reinterpret_cast<std::uintptr_t>(dst) & 15u) == 0) {
        *reinterpret_cast<uint4*>(dst) = v;
    } else {
        dst[0] = std::uint16_t(v.x); dst[1] = std::uint16_t(v.x >> 16);
        dst[2] = std::uint16_t(v.y); dst[3] = std::uint16_t(v.y >> 16);
        dst[4] = std::uint16_t(v.z); dst[5] = std::uint16_t(v.z >> 16);
        dst[6] = std::uint16_t(v.w); dst[7] = std::uint16_t(v.w >> 16);
    }
}

__global__ void decode_kernel(Table table, const std::uint32_t* ids, unsigned count,
                              std::uint16_t* output, std::uint32_t* status) {
    const std::size_t r = (std::size_t(blockIdx.x) * blockDim.x + threadIdx.x) >> 2;
    if (r >= count) return; // a whole four-lane group retires together
    const unsigned lane = threadIdx.x & 3u;
    const unsigned mask = 15u << (threadIdx.x & 28u);
    const unsigned id = ids ? ids[r] : static_cast<unsigned>(r);
    std::uint16_t* dst = output + r * 128 + lane * 32;
    unsigned error = ok;
    std::uint64_t begin = 0, end = 0;
    if (id >= table.rows) {
        error = bad_id;
    } else {
        begin = table.offsets[id];
        end = table.offsets[std::size_t(id) + 1];
        if (begin > end || end > table.byte_count) error = bad_offset;
        else if (end - begin < 152 || end - begin > 256) error = bad_size;
    }
    if (!error) {
        const auto* src = table.bytes + begin;
        const unsigned size = static_cast<unsigned>(end - begin);
        const bool raw = size == 256;
        Reader bits{};
        if (!raw) {
            const unsigned width = read_le16(src + 128 + 2 * lane);
            unsigned start = 0, total = 0;
            #pragma unroll
            for (unsigned j = 0; j < 4; ++j) {
                const unsigned w = __shfl_sync(mask, width, j, 4);
                if (w < 32 || w > 352) error = bad_header;
                if (j < lane) start += w;
                total += w;
            }
            const unsigned payload_bits = (size - 136) * 8;
            if (total > payload_bits || payload_bits - total >= 8) error = bad_header;
            else if (!error && (src[size - 1] & ((1u << (payload_bits - total)) - 1u)))
                error = bad_padding;
            bits = Reader{src + 136, start + ((lane & 1u) ? width : 0u), width, lane & 1u, 0, 0};
        }

        // Each lane writes its own 32 words in four 16-byte transactions.
        #pragma unroll 1
        for (unsigned chunk = 0; chunk < 32 && !error; chunk += 8) {
            unsigned packed[4] = {};
            #pragma unroll
            for (unsigned i = 0; i < 8; ++i) {
                const unsigned col = lane * 32 + chunk + i;
                unsigned word = 0;
                if (raw) {
                    word = read_le16(src + col * 2);
                } else if (!error) {
                    const unsigned sm = src[col];
                    const unsigned exp = bits.next(table.lut, error);
                    word = ((sm & 128u) << 8) | (exp << 7) | (sm & 127u);
                }
                packed[i >> 1] |= word << (16u * (i & 1u));
            }
            store8(dst + chunk, make_uint4(packed[0], packed[1], packed[2], packed[3]));
        }
        if (!raw && !error && (bits.available || bits.unloaded)) error = bad_tail;
    }
    error |= __shfl_xor_sync(mask, error, 1, 4);
    error |= __shfl_xor_sync(mask, error, 2, 4);
    if (error != ok) {
        #pragma unroll
        for (unsigned i = 0; i < 32; i += 8)
            store8(dst + i, make_uint4(0, 0, 0, 0));
    }
    if (lane == 0) status[r] = error;
}

} // namespace detail

// ids == nullptr decodes the first count rows. A non-null device array can
// contain repeats and may be updated in-stream between graph replays.
// Output capacity: 128*count uint16_t words + count uint32_t status values.
inline cudaError_t decode(Table table, const std::uint32_t* ids, std::uint32_t count,
                          std::uint16_t* output, std::uint32_t* status, cudaStream_t stream) {
    if (!count) return cudaSuccess;
    if (!table.bytes || !table.offsets || !table.lut || !output || !status)
        return cudaErrorInvalidValue;
    constexpr unsigned threads = 128, rows_per_block = threads / 4;
    const unsigned blocks = 1u + (count - 1u) / rows_per_block;
    detail::decode_kernel<<<blocks, threads, 0, stream>>>(table, ids, count, output, status);
    return cudaGetLastError();
}

} // namespace ple
