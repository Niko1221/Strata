#pragma once
#include <sycl/sycl.hpp>
#include <cstdint>
namespace strata::prefill::bmg_direct {
struct Expert {
    const uint16_t *x;
    const uint8_t *gate, *up, *down;
    uint16_t *hidden;
    float *output;
    int rows;
};
struct Batch {
    Expert experts[16];
    int count;
};
// Return the arithmetic layout for a group of 1..32-row experts, or -1 for the expanded-weight chain.
int layout(int type, int count, int max_rows);
void gate(sycl::queue &, const Batch &, int type, int variant);
void down(sycl::queue &, const Batch &, int variant);
// All pieces use one reference row class (1..32, 33..64 or 65..128).
// Pass its row count when a descriptor spans several consecutive pieces.
void gate_qwen4(sycl::queue &, const Batch &, int reference_rows = 0);
void down_qwen4(sycl::queue &, const Batch &, int reference_rows = 0);
// The aligned 129–192-row panels use one K partition for IQ4_XS gate/up.
void gate_qwen4_wide(sycl::queue &, const Batch &);
struct Qwen4Blobs {
    const uint8_t* cache;
    uint32_t cache_lines[256];
};
struct ExpertTile { int expert, row; };
struct DeviceBatch {
    Expert* experts;
    ExpertTile* tiles;
    int* tile_count;
    int capacity, tile_rows;
    bool half_down;   // the ESIMD down product packs FP16 rows into the output buffer
};
DeviceBatch group_qwen4(sycl::queue&, const Qwen4Blobs&, size_t up_offset, size_t down_offset,
                   const int32_t* ids, const uint16_t* input, uint16_t* sorted_input,
                   uint16_t* hidden, float* output, int32_t* slots, int tokens, void* workspace, size_t workspace_bytes,
                   int64_t* resident_groups, bool half_down = false);
// Requested post-DPAS scale modes on supported builds (1 gate/up, 2 down, 3 both).
void gate_qwen4_k(sycl::queue&, const DeviceBatch&, int type);
void down_qwen4_k(sycl::queue&, const DeviceBatch&, int type);
void gate_qwen4(sycl::queue&, const DeviceBatch&);
void down_qwen4(sycl::queue&, const DeviceBatch&);

// Native Battlemage DPAS path. The same DeviceBatch is used for both projections.
void gate_qwen4_esimd(sycl::queue&, const DeviceBatch&, int type);
void down_qwen4_esimd(sycl::queue&, const DeviceBatch&, int type);
} // namespace strata::prefill::bmg_direct
