#include "gfx1201_exp.hpp"
#include "gfx1201_exp_table.hpp"

#include <hip/hip_runtime_api.h>
#include <cstdlib>
#include <cstdio>

namespace strata::kernels::cpu::gfx1201_exp {

const uint32_t* table() {
    static const auto data = []() -> std::unique_ptr<uint32_t[]> {
        const char* path = std::getenv("STRATA_GFX1201_SWIGLU_TABLE");
        if (!path || !*path)
            return nullptr;

        // The CPU worker thread has no owning HIP device. A shared table is
        // safe only if every device it could stand in for uses this ISA.
        int count = 0;
        if (hipGetDeviceCount(&count) != hipSuccess || count <= 0)
            return nullptr;
        for (int i = 0; i < count; ++i) {
            hipDeviceProp_t props{};
            if (hipGetDeviceProperties(&props, i) != hipSuccess || !supported_arch(props.gcnArchName))
                return nullptr;
        }
        auto words = load_table(path);
        if (!words)
            std::fputs("Strata: gfx1201 SwiGLU table unavailable or invalid; using CPU exp2.\n", stderr);
        return words;
    }();
    return data.get();
}

} // namespace strata::kernels::cpu::gfx1201_exp
