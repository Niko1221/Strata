// engine/metal/src/hy4flash_gguf/own_quant.h - the host-side block arithmetic of the hy4-flash Metal engine.
//
// Written only from phaseA-tests/hy4gguf/FORMAT-SPEC.md (sections 1-5, 7, 9, 10 and Appendix A).  It replaces main's
// metal/src/ref_quant for this engine: shape arithmetic (row bytes, block geometry), the dequantiser of one row
// (the embedding rows), the Q8_0 quantiser of the BF16 MTP head, and the half <-> float conversions.
//
// Types are the GGUF type ids.  Supported: F32 (0), F16 (1), Q8_0 (8), Q3_K (11), Q4_K (12), Q6_K (14), IQ2_XXS (16),
// BF16 (30).  F8_E4M3 (43) has geometry only (the Engram table is read by its own code).  The IQ2_XXS dequantiser
// needs the value grid, which is data (iq2xxs_grid.h, generated from the spec's grid file by tools/gen_hy4_iq2xxs_tables.py).
#pragma once

#include <cstddef>
#include <cstdint>

namespace hy4q {

enum Type : int {
    F32 = 0,
    F16 = 1,
    Q8_0 = 8,
    Q2_K = 10,
    Q3_K = 11,
    Q4_K = 12,
    Q5_K = 13,
    Q6_K = 14,
    IQ2_XXS = 16,
    IQ2_XS = 17,
    IQ3_XXS = 18,
    IQ4_NL = 20,
    IQ3_S = 21,
    IQ2_S = 22,
    IQ4_XS = 23,
    BF16 = 30,
    Q1_0 = 41,
    F8_E4M3 = 43,
};

/// Elements per block / bytes per block; 0 for a type this layer does not know.
size_t block_elems(int type);
size_t block_bytes(int type);
/// Bytes of a row of n elements; 0 when the type is unknown or n is not a whole number of blocks.
size_t try_row_bytes(int type, size_t n);
/// The same, but an unknown type or a bad n ends the process with a message (the callers have no recovery).
size_t row_bytes(int type, size_t n);
/// "q8_0", "q4_K", ...; "type<N>" for an unknown id (static storage, not thread safe for unknown ids' text only).
const char* type_name(int type);

/// True when dequant_row can decode the type in this build.
bool can_dequant(int type);
/// n values of one row to float32.  `bytes` is the row's first block, n a whole number of blocks.  Returns false (and writes
/// nothing) for a type that cannot be decoded here or a bad n; `why` (optional) receives the reason.
bool dequant_row_try(int type, const void* bytes, float* out, size_t n, const char** why = nullptr);
/// dequant_row_try that ends the process on a failure.
void dequant_row(int type, const void* bytes, float* out, size_t n);

/// FORMAT-SPEC section 7: per 32 elements amax = max|x|, d = amax / 127 (float32), id = d ? 1 / d : 0,
/// q = round-half-away-from-zero(x * id), stored with half(d) (round to nearest even).  n a multiple of 32;
/// `out` receives n / 32 * 34 bytes.
void quantize_q8_0(const float* row, size_t n, uint8_t* out);

/// IEEE binary16 <-> binary32.  f32_to_f16 rounds to nearest even, keeps subnormals, overflow gives inf, NaN stays NaN.
float f16_to_f32(uint16_t h);
uint16_t f32_to_f16(float f);
float bf16_to_f32(uint16_t b);

}  // namespace hy4q
