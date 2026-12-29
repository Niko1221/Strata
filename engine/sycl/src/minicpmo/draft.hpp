// DSpark for the OpenBMB MiniCPM-o 5.5 VL checkpoint.
#pragma once
#include "model.hpp"
#include <memory>

namespace strata::minicpmo {
class Draft {
    struct Impl;
    std::unique_ptr<Impl> impl;

  public:
    static constexpr int MaxStep = 8;
    static constexpr int History = 8192;
    static void check(const std::string& path);
    void prompt(int n);
    Draft(sycl::queue& q, const Model& model, const std::string& path, int ctx, int chunk);
    ~Draft();
    void tap(int layer, const float* x, int rows, int offset);
    void commit(int offset, int rows);
    int propose(int32_t token, int32_t* block, int at, int limit);
};
} // namespace strata::minicpmo
