#include <iostream>
#include <limits>
#include "strata/kernels/photon_cpu_bounds.hpp"
#include "strata/kernels/hyper_photon_spacetime.hpp"

// Emit the selected IDs and corresponding sequential scores for an independent oracle.
int main() {
    using namespace strata::kernels;
    float keys[] = {8,8,2,1,-2,-3,-5,-6};
    const float q[] = {1};
    HyperPhotonSpacetimeIndex index(1,2);
    index.build(keys,8);
    auto sample = [&] {
        auto ids = index.select_topk_exact(keys,8,q,1,2);
        for (int i: ids) {
            if (i<0 || i>=8) std::exit(2);
            std::cout << i << ' ' << photon_cpu_detail::exact_score(keys+i,q,1,1) << ' ';
        }
        std::cout << '\n';
    };
    sample();
    sample();
    keys[7]=16;
    sample();
    index.build(keys,8);
    sample();
    const float x[] = {16777216,1,-16777216}, ones[] = {1,1,1};
    std::cout << photon_cpu_detail::exact_score(x,ones,1,3) << ' '
              << photon_cpu_detail::score_error(ones,1,3,{16777216,1,16777216}) << '\n';
}
