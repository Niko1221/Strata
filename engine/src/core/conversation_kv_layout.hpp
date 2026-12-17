#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>

namespace strata::core {
struct ModelGeometry;
struct QsaState;

namespace conversation_detail {
struct Layout {
    int format;
    int64_t cells, pooled_rows, page_size;
    size_t data, scales, pooled, value_data, value_scales;
};

bool layout(const QsaState& st, const ModelGeometry& g, int64_t upto, bool index, Layout& l, std::string& error);
bool valid(const QsaState& st, const Layout& l, int64_t upto, std::string& error);
std::array<void*, 5> pools(const QsaState& st, bool resident = false);
bool transfer(void* dst, const void* src, size_t n, std::string& error);
} // namespace conversation_detail
} // namespace strata::core
