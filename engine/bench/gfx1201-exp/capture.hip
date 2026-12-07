// Capture synthetic FP32 inputs only. Compile for gfx1201 and run on the selected GPU.
#include <hip/hip_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string_view>
#include <vector>

enum class Capture { positive_grid, negative_grid, reference };

template<Capture mode>
__global__ void capture(uint32_t base, uint32_t* out) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if constexpr (mode == Capture::reference) {
        out[i] = __float_as_uint(__expf(-__uint_as_float(base + i)));
    } else {
        const float y = float(base + i) * (mode == Capture::positive_grid ? 0x1p-24f : -0x1p-24f);
        float value;
        asm("v_exp_f32 %0, %1" : "=v"(value) : "v"(y));
        out[i] = __float_as_uint(value);
    }
}

static void check(hipError_t rc) {
    if (rc != hipSuccess) {
        std::fprintf(stderr, "%s\n", hipGetErrorString(rc));
        std::exit(1);
    }
}

template<Capture mode>
static bool sweep(FILE* out, std::vector<uint32_t>& batch, uint32_t* device,
                  uint32_t first, uint32_t stop) {
    for (uint32_t i = first; i < stop; i += batch.size()) {
        capture<mode><<<batch.size() / 256, 256>>>(i, device);
        check(hipGetLastError());
        check(hipMemcpy(batch.data(), device, batch.size() * sizeof(uint32_t), hipMemcpyDeviceToHost));
        if (std::fwrite(batch.data(), sizeof(uint32_t), batch.size(), out) != batch.size())
            return false;
    }
    return true;
}

int main(int argc, char** argv) {
    if (argc != 3) {
        std::fprintf(stderr, "usage: capture {positive-grid|negative-grid|reference} OUTPUT\n");
        return 2;
    }
    const std::string_view mode(argv[1]);
    if (mode != "positive-grid" && mode != "negative-grid" && mode != "reference")
        return 2;
    int index;
    hipDeviceProp_t props{};
    check(hipGetDevice(&index));
    check(hipGetDeviceProperties(&props, index));
    const std::string_view arch(props.gcnArchName);
    if (arch.substr(0, arch.find(':')) != "gfx1201") {
        std::fprintf(stderr, "Capture requires gfx1201.\n");
        return 1;
    }
    std::vector<uint32_t> batch(1u << 20);
    uint32_t* device;
    check(hipMalloc(&device, batch.size() * sizeof(uint32_t)));
    FILE* output = std::fopen(argv[2], "wb");
    if (!output)
        return 1;

    bool ok;
    if (mode == "positive-grid")
        ok = sweep<Capture::positive_grid>(output, batch, device, 0, 1u << 24);
    else if (mode == "negative-grid")
        ok = sweep<Capture::negative_grid>(output, batch, device, 0, 1u << 24);
    else
        ok = sweep<Capture::reference>(output, batch, device, 0x32000000, 0x43000000) &&
             sweep<Capture::reference>(output, batch, device, 0xb2000000, 0xc3000000);
    check(hipFree(device));
    return std::fclose(output) != 0 || !ok;
}
