// SPDX-License-Identifier: MIT
// Buffer only the candidate routes. The GGUF cache can promote experts every
// 16 committed tokens, so speculative verification must not step across a boundary.
#pragma once

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace hy4s {

struct GgufRouteWindow {
    static constexpr int period = 16;
    static constexpr int fanout = 16;
    static constexpr int room(uint32_t step) { return period - int(step % period); }

    void begin(int layers, int rows) {
        assert(rows > 1 && rows <= 8);
        rows_ = rows;
        ids_.resize(std::size_t(layers) * rows * fanout);
    }

    bool record(int layer, int rows, const int32_t* ids) {
        if (!rows_) return false;
        assert(rows == rows_);
        std::copy_n(ids, rows * fanout, ids_.data() + std::size_t(layer) * rows * fanout);
        return true;
    }

    template<class Emit>
    void commit(const int* path, int count, uint32_t step, Emit emit) {
        if (!rows_) return;
        assert(path && count > 0 && count <= rows_ && count <= room(step));
        for (int i = 0; i < count; ++i) {
            assert(path[i] >= 0 && path[i] < rows_);
            for (std::size_t j = 0; j < ids_.size(); j += rows_ * fanout) {
                const int layer = int(j / (rows_ * fanout));
                for (int k = 0; k < fanout; ++k) {
                    emit(layer, ids_[j + path[i] * fanout + k], step + i);
                }
            }
        }
        rows_ = 0;
    }

private:
    int rows_ = 0;
    std::vector<int32_t> ids_;
};

}  // namespace hy4s
