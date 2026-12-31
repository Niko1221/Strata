// tensor: row-wise dequant (host) and matvec for the Nemotron CPU reference.
// src/nemotron/nemotron_tensor.cpp - row-wise dequant (host) and matvec for the Nemotron CPU reference.
#include "tensor/tensor.hpp"

#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "strata/quant/dequant.hpp"
#include "strata/quant/types.hpp"

namespace strata::nemotron {

Matrix matrix_of(const GgufFile& f, const TensorInfo& t) {
    if (t.shape.empty()) throw std::runtime_error("nemotron: tensor " + t.name + " has no dims");
    Matrix m;
    m.data = f.tensor_data(t);
    m.type = t.type;
    m.n_in = (int64_t)t.shape[0];
    int64_t n_out = 1;
    for (size_t i = 1; i < t.shape.size(); ++i) n_out *= (int64_t)t.shape[i];
    m.n_out = n_out;
    if (t.type == 0) {
        m.row_bytes = (size_t)m.n_in * sizeof(float);
    } else {
        const auto qt = (strata::quant::Type)t.type;
        m.row_bytes = strata::quant::row_bytes(t.type, m.n_in);
        if (m.row_bytes == 0 || !strata::quant::can_dequant(qt))
            throw std::runtime_error("nemotron: quant type " + std::to_string(t.type) + " not supported by dequant_row (" +
                                     t.name + ")");
    }
    return m;
}

Matrix rows_slice(const Matrix& m, int64_t first, int64_t count) {
    if (first < 0 || count < 0 || first + count > m.n_out)
        throw std::runtime_error("nemotron: rows_slice out of range");
    Matrix s = m;
    s.data = m.data + (size_t)first * m.row_bytes;
    s.n_out = count;
    return s;
}

void dequant_row_to(const Matrix& m, int64_t row, float* dst) {
    const uint8_t* src = m.data + (size_t)row * m.row_bytes;
    if (m.type == 0) {
        std::memcpy(dst, src, (size_t)m.n_in * sizeof(float));
        return;
    }
    if (!strata::quant::dequant_row((strata::quant::Type)m.type, src, dst, m.n_in))
        throw std::runtime_error("nemotron: dequant_row failed (type " + std::to_string(m.type) + ")");
}

void matvec(const Matrix& m, const float* x, float* y) {
    if (m.type == 0) {
        for (int64_t i = 0; i < m.n_out; ++i) {
            const float* r = reinterpret_cast<const float*>(m.data + (size_t)i * m.row_bytes);
            float s = 0.0f;
            for (int64_t j = 0; j < m.n_in; ++j) s += r[j] * x[j];
            y[i] = s;
        }
        return;
    }
    std::vector<float> row((size_t)m.n_in);
    for (int64_t i = 0; i < m.n_out; ++i) {
        if (!strata::quant::dequant_row((strata::quant::Type)m.type, m.data + (size_t)i * m.row_bytes, row.data(), m.n_in))
            throw std::runtime_error("nemotron: dequant_row failed (type " + std::to_string(m.type) + ")");
        const float* r = row.data();
        float s = 0.0f;
        for (int64_t j = 0; j < m.n_in; ++j) s += r[j] * x[j];
        y[i] = s;
    }
}

}  // namespace strata::nemotron
