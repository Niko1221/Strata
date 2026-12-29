// MiniCPM-o 5.5. The language model is a qwen35moe GGUF with its own
// vocabulary, projections and position rules. Do not apply a qwen4exp layout.
#pragma once

#include "strata/kernels/iq_kernels.hpp"
#include <sycl/sycl.hpp>
#include <array>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace strata::minicpmo {

constexpr int Width = 2048, Layers = 40, Vocab = 248168;
constexpr int Experts = 256, Top = 8, Hidden = 512, Routes = Top + 1;
constexpr int QHeads = 16, KVHeads = 2, Dim = 256, Rot = 64;
constexpr int KeyHeads = 16, ValueHeads = 32, Head = 128;
constexpr int StateWidth = ValueHeads * Head, Channels = 2 * KeyHeads * Head + StateWidth;
constexpr int MaxContext = 262144;
constexpr float Epsilon = 1e-6f, Theta = 10000000.0f;

using Half = sycl::half;

class Memory {
    sycl::queue& q;
    std::vector<void*> allocations;
    size_t total = 0;

public:
    explicit Memory(sycl::queue& queue) : q(queue) {}
    Memory(const Memory&) = delete;
    Memory& operator=(const Memory&) = delete;
    ~Memory() {
        q.wait();
        for (void* p : allocations) sycl::free(p, q);
    }
    size_t bytes() const { return total; }
    template <class T> T* alloc(size_t n) {
        if (!n || n > SIZE_MAX / sizeof(T)) throw std::length_error("Invalid device allocation");
        const size_t bytes = n * sizeof(T);
        auto* p = sycl::aligned_alloc_device(128, bytes, q);
        if (!p) throw std::runtime_error("Device allocation failed at " + std::to_string(total / 1048576)
                                         + " MiB, requested " + std::to_string(bytes) + " bytes");
        allocations.push_back(p);
        total += bytes;
        return static_cast<T*>(p);
    }
};

struct Matrix {
    const uint8_t* raw = nullptr;
    const Half* panel = nullptr;
    int type = 0, in = 0, out = 0;
};

struct Layer {
    const float *pre = nullptr, *post = nullptr, *router = nullptr;
    Matrix qkv, z, k, v, projection;
    const float *ab = nullptr, *gain = nullptr, *bias = nullptr, *taps = nullptr;
    const float *norm = nullptr, *key_norm = nullptr;
    kernels::NativeExpertLayout layout{};
    const uint8_t* experts = nullptr; // 256 routed slots and one shared slot
    Matrix shared_gate, shared_up, shared_down;
    bool attention() const { return key_norm != nullptr; }
};

struct Model {
    std::array<Layer, Layers> layers;
    const uint8_t* embedding = nullptr;
    const float* norm = nullptr;
    Matrix head;
};

// Q6_K has two 210-byte blocks in a 512-wide output row. Keep both
// 208-byte payloads together, then place the two half scales for each
// channel in a separate array, one pair per channel.
inline void pack_down(uint8_t* dst, const uint8_t* src) {
    static_assert(Hidden == 512);
    for (int i = 0; i < 2 * Width; ++i) {
        std::memcpy(dst + i * 208, src + i * 210, 208);
        std::memcpy(dst + 2 * Width * 208 + 2 * i, src + i * 210 + 208, 2);
    }
}

void pack_q6_rows(sycl::queue&, uint8_t*, int);
void check_model(const std::string& path);
void load_model(const std::string& path, Model& model, Memory& mem, sycl::queue& q);
} // namespace strata::minicpmo
