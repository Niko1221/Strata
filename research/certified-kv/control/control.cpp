#include "strata/kernels/hp_control.hpp"
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cfloat>

int main() {
    using namespace strata::kernels;
    char memory[32];
    assert(hp_gather_workspace(memory, memory+16, 16) == 32);
    assert(hp_gather_workspace(memory, memory+17, 16) == 16);
    assert(hp_gather_workspace(memory+16, memory, 16) == 16);
    assert(hp_gather_workspace(nullptr, nullptr, 16) == 0);
    // These are direct calls to the CPU/CUDA shared operator.
    const float values[] = {-FLT_MAX, -3, -2, -1, 0, 1, 2, 3, FLT_MAX};
    for (float a : values) for (float b : values)
    for (float c : values) for (float d : values) {
        const float x[] = {a,b,c,d};
        float y[] = {a,b,c,d};
        hp_mix_four(y);
        for (int i=0;i<4;++i) {
            assert(std::isfinite(y[i]));
            assert(y[i] >= *std::min_element(x, x+4));
            assert(y[i] <= *std::max_element(x, x+4));
            if (std::max({std::fabs(a),std::fabs(b),std::fabs(c),std::fabs(d)}) <= 3)
                assert(y[i]*1024 == 1020*x[i]+a+b+c+d);
        }
    }
    for (int n=1; n<=131072; ++n) {
        int width = std::min(n, 2051);
        assert(hp_old_page(-1, n, n/4, 4) == -1);
        assert(hp_old_page(n, n, n/4, 4) == -1);
        assert(hp_old_page(n-1, n, n/4, 4) == (n%4 ? -1 : n/4-1));
        assert(hp_old_page(0, n, n/4, 4) == (n<4 ? -1 : 0));
        assert(hp_legacy_width_fits(width, 512) == (n <= 2048));
        assert(hp_legacy_width_fits(width, 513));
    }
}
