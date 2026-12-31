// tensor: a GGUF matrix as the Nemotron CPU reference reads it:
// src/nemotron/nemotron_tensor.hpp - a GGUF matrix as the Nemotron CPU reference reads it:
// dim 0 of the tensor is the row (n_in elements), the remaining dims flatten into n_out rows.
// Rows are dequantized on the fly with strata::quant::dequant_row (IQ4_NL, IQ4_XS, Q8_0, ...; F32 direct).
#pragma once

#include <cstdint>

#include "strata/artifact/gguf_reader.hpp"

namespace strata::nemotron {

struct Matrix {
    const uint8_t* data = nullptr;
    uint32_t type = 0;      ///< GGUF type id (strata::quant::Type)
    int64_t n_in = 0;       ///< elements per row
    int64_t n_out = 0;      ///< rows
    size_t row_bytes = 0;
};

/// Throws std::runtime_error on a quant type the host dequantizer does not handle.
Matrix matrix_of(const GgufFile& f, const TensorInfo& t);

/// y[0..n_out) = W @ x, x[0..n_in).
void matvec(const Matrix& m, const float* x, float* y);

/// dst[0..n_in) = row `row` of the matrix (dequantized).
void dequant_row_to(const Matrix& m, int64_t row, float* dst);

/// A view of `count` consecutive rows starting at `first` (expert slices of 3D expert tensors).
Matrix rows_slice(const Matrix& m, int64_t first, int64_t count);

}  // namespace strata::nemotron
