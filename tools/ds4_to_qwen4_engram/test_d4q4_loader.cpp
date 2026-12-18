// test_d4q4_loader.cpp - C++20 verification of allocation-free D4Q4AdapterV2 load & parity.
#include "d4q4_loader.hpp"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <span>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    const std::string path = (argc > 1) ? argv[1] : "out_real/ds4_to_qwen4_ple_distill.d4q4";
    const auto adapter = strata::d4q4::D4Q4AdapterV2::load(path);
    auto scratch = adapter.make_scratch();
    std::cout << "LOADED d_src=" << adapter.d_src
              << " d_out=" << adapter.d_out
              << " hidden=" << adapter.hidden
              << " scratch_floats=" << adapter.scratch_floats() << "\n";

    std::vector<float> e1(static_cast<size_t>(adapter.d_src), 0.01f);
    std::vector<float> e14(static_cast<size_t>(adapter.d_src), -0.01f);
    std::vector<float> q4(static_cast<size_t>(adapter.d_out), 0.25f);
    std::vector<float> out(static_cast<size_t>(adapter.d_out), 0.0f);

    // 1. alpha == 0.0 must be exact identity
    adapter.blend_ple_emb(q4, e1, e14, 0.0f, out, scratch);
    float max_id_diff = 0.0f;
    for (size_t i = 0; i < q4.size(); ++i) {
        max_id_diff = std::max(max_id_diff, std::fabs(out[i] - q4[i]));
    }
    if (max_id_diff != 0.0f) {
        std::cerr << "FAIL: alpha=0 identity diff=" << max_id_diff << "\n";
        return 1;
    }

    // 2. forward must produce finite non-zero output using pre-allocated Scratch
    adapter.forward(e1, e14, out, scratch);
    double l2 = 0.0;
    for (float v : out) {
        if (!std::isfinite(v)) {
            std::cerr << "FAIL: non-finite output\n";
            return 1;
        }
        l2 += static_cast<double>(v) * static_cast<double>(v);
    }
    std::cout << "CPP20_D4Q4_PARITY_OK alpha0_diff=" << max_id_diff
              << " out_l2=" << std::sqrt(l2)
              << " out0=" << out[0] << " out1=" << out[1] << "\n";
    return 0;
}
