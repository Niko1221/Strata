#pragma once
#include "strata_dense.h"
#include "codec.hpp"
#include <cstddef>
#include <memory>
#include <stdexcept>
#include <type_traits>

namespace dense {
struct Matrix {
    int cols, rows;
    int type = -1;
    size_t stride = 0;
    uint8_t *data = nullptr;
};
template<class Fn> void dispatch(int type, Fn run) {
    switch (type) {
        case SD_F32: return run(std::integral_constant<int, SD_F32>{});
        case SD_F16: return run(std::integral_constant<int, SD_F16>{});
        case SD_BF16: return run(std::integral_constant<int, SD_BF16>{});
        case SD_Q8: return run(std::integral_constant<int, SD_Q8>{});
        case SD_PQ2: return run(std::integral_constant<int, SD_PQ2>{});
        case SD_PTQ1: return run(std::integral_constant<int, SD_PTQ1>{});
        default: throw std::runtime_error("unsupported weight type");
    }
}

// A backend owns all allocated buffers for one model. Operations on them run
// in issue order. No compressed matrix is expanded into an extra float copy.
struct Backend {
    virtual ~Backend() = default;
    virtual void *allocate(size_t n) = 0;
    virtual void upload(void *to, const void *from, size_t n) = 0;
    virtual void download(float *to, const float *from, int count) = 0;
    virtual void row(Matrix m, int index, float *y) = 0;
    virtual void project(Matrix m, const float *x, float *y, bool residual = false) = 0;
    virtual void norm(Matrix weight, const float *x, float *y, float eps, int heads = 1) = 0;
    virtual void rope(float *x, int heads, int width, int pos, float base) = 0;
    virtual void attend(sd_config cfg, const float *q, const float *k, const float *v,
                        int length, float *scores, float *out) = 0;
    virtual void remove_component(float *x, const float *u, int n, float alpha) = 0;
    virtual void swiglu(float *gate, const float *up, int n) = 0;
};
std::unique_ptr<Backend> cpu();
#if defined(SD_CUDA)
std::unique_ptr<Backend> cuda(int device, size_t required);
#endif
} // namespace dense
