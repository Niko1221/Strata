#pragma once
#include <cstddef>
#include <cstdint>
#include <limits>

namespace strata::core {
// Logical rows retain their absolute position modulo the ring. Pages never
// move, including while a gather or context upload is in flight.
template<int Rows> class TapPages {
public:
    static constexpr int page = 64;
    static_assert(Rows >= page && Rows % page == 0);
    static constexpr int span(std::int64_t pos) { return page - int(pos % page); }
    int contiguous(std::int64_t pos) const { return whole_ ? Rows - int(pos % Rows) : span(pos); }
    float* row(std::int64_t pos, std::size_t width) const {
        if (pos < 0) return nullptr;
        const int offset = int(pos % Rows);
        float* base = data_[whole_ ? 0 : offset / page];
        return base ? base + width * (whole_ ? offset : offset % page) : nullptr;
    }
    template<class Allocate>
    float* reserve(std::int64_t pos, int n, std::size_t width, bool batch, Allocate allocate) {
        if (pos < 0 || !width || n <= 0 || n > Rows - pos % Rows ||
            width > std::numeric_limits<std::size_t>::max() / sizeof(float) / Rows) return nullptr;
        const bool whole = initialized_ ? whole_ : !batch;
        if (!whole && n > span(pos)) return nullptr;
        float*& p = data_[whole ? 0 : int(pos % Rows) / page];
        if (!p) {
            float* mem = allocate(std::size_t(whole ? Rows : page) * width * sizeof(float));
            if (!mem) return nullptr;
            p = mem;
            initialized_ = true;
            whole_ = whole;
        }
        return row(pos, width);
    }
    template<class Release> void clear(Release release) {
        for (auto& p : data_) if (p) { release(p); p = nullptr; }
        whole_ = initialized_ = false;
    }
#if defined(STRATA_Q4_LITE)
    template<class Allocate>
    float* reserve_indexed(std::int64_t pos, int n, std::size_t width, bool batch, Allocate allocate) {
        if (pos < 0 || !width || n <= 0 || n > Rows - pos % Rows ||
            width > std::numeric_limits<std::size_t>::max() / sizeof(float) / Rows) return nullptr;
        const bool whole = initialized_ ? whole_ : !batch;
        if (!whole && n > span(pos)) return nullptr;
        const int slot = whole ? 0 : int(pos % Rows) / page;
        float*& p = data_[slot];
        if (!p) {
            float* mem = allocate(slot, std::size_t(whole ? Rows : page) * width * sizeof(float));
            if (!mem) return nullptr;
            p = mem;
            initialized_ = true;
            whole_ = whole;
        }
        return row(pos, width);
    }
    template<class Release> void clear_indexed(Release release) {
        for (int i = 0; i < Rows / page; ++i) if (data_[i]) { release(i, data_[i]); data_[i] = nullptr; }
        whole_ = initialized_ = false;
    }
#endif
private:
    float* data_[Rows / page]{};
    bool initialized_ = false, whole_ = false;
};
}
