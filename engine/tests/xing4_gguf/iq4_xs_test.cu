// IQ4_XS decode matvec, host dequantisation and the prompt GEMM against the same rule-E activation image.
#include "strata/xing4_gguf/own_decode.hpp"
#include "own/iq4_xs.cuh"
#include "pgemm/dense_gemm.hpp"
#include "pgemm/prompt_gemm.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <string>
#include <vector>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace {

int failures = 0;

void check(bool ok, const std::string& what) {
    std::printf("  %-78s %s\n", what.c_str(), ok ? "ok" : "FAIL");
    if (!ok) ++failures;
}

double worst(const std::vector<float>& got, const std::vector<float>& want) {
    double value = 0.0;
    for (std::size_t i = 0; i < got.size(); ++i)
        value = std::max(value, std::fabs(static_cast<double>(got[i]) - static_cast<double>(want[i])));
    return value;
}

double max_abs(const std::vector<float>& values) {
    double value = 0.0;
    for (float x : values) value = std::max(value, std::fabs(static_cast<double>(x)));
    return value;
}

void put_u16(std::vector<unsigned char>& bytes, std::size_t at, std::uint16_t value) {
    bytes[at] = static_cast<unsigned char>(value & 0xffu);
    bytes[at + 1] = static_cast<unsigned char>(value >> 8);
}

struct Iq4Matrix {
    std::vector<unsigned char> bytes;
    std::vector<float> values;
};

__global__ void lookup_equivalence_kernel(int* mismatches) {
    const int entry = blockIdx.x * blockDim.x + threadIdx.x;
    if (entry >= 65536) return;
    const std::uint32_t idx = static_cast<std::uint32_t>(entry & 0x0fu) |
                              (static_cast<std::uint32_t>((entry >> 4) & 0x0fu) << 8) |
                              (static_cast<std::uint32_t>((entry >> 8) & 0x0fu) << 16) |
                              (static_cast<std::uint32_t>((entry >> 12) & 0x0fu) << 24);
    if (strata::xing4_0::own::iq4_xs::lookup(idx) != strata::xing4_0::own::iq4_xs::lookup_fast(idx))
        atomicAdd(mismatches, 1);
}

__global__ void lookup_lut_equivalence_kernel(int* mismatches) {
    __shared__ std::uint32_t table[256];
    __shared__ int printed;
    if (threadIdx.x == 0) printed = 0;
    __syncthreads();
    for (int i = threadIdx.x; i < 256; i += blockDim.x) {
        const std::uint32_t lo = static_cast<std::uint8_t>(strata::xing4_0::own::iq4_xs::value(i & 15));
        const std::uint32_t hi = static_cast<std::uint8_t>(strata::xing4_0::own::iq4_xs::value(i >> 4));
        table[i] = lo | (hi << 8);
    }
    __syncthreads();
    const int entry = blockIdx.x * blockDim.x + threadIdx.x;
    if (entry >= 65536) return;
    const std::uint32_t idx = static_cast<std::uint32_t>(entry & 0x0fu) |
                              (static_cast<std::uint32_t>((entry >> 4) & 0x0fu) << 8) |
                              (static_cast<std::uint32_t>((entry >> 8) & 0x0fu) << 16) |
                              (static_cast<std::uint32_t>((entry >> 12) & 0x0fu) << 24);
    std::uint32_t low = 0, high = 0;
    strata::xing4_0::own::iq4_xs::lookup_lut(idx, table, low, high);
    const std::uint32_t want_low = strata::xing4_0::own::iq4_xs::lookup(idx & 0x0f0f0f0fu);
    const std::uint32_t want_high = strata::xing4_0::own::iq4_xs::lookup((idx >> 4) & 0x0f0f0f0fu);
    if (low != want_low || high != want_high) {
        if (atomicExch(&printed, 1) == 0)
            printf("LUT mismatch entry=%d idx=%08x low=%08x/%08x high=%08x/%08x\n", entry, idx, low, want_low,
                   high, want_high);
        atomicAdd(mismatches, 1);
    }
}

float decode_iq4_xs(const unsigned char* block, int element) {
    const int sub = element >> 5;
    const int within = element & 31;
    const float d = __half2float(__ushort_as_half(static_cast<unsigned short>(block[0] | (block[1] << 8))));
    const std::uint32_t scales_h = static_cast<std::uint32_t>(block[2] | (block[3] << 8));
    const int code = ((block[4 + (sub >> 1)] >> (4 * (sub & 1))) & 0x0f) |
                     (static_cast<int>((scales_h >> (2 * sub)) & 3u) << 4);
    const unsigned char packed = block[8 + 16 * sub + (within & 15)];
    const int index = within < 16 ? (packed & 0x0f) : (packed >> 4);
    return d * static_cast<float>(code - 32) * static_cast<float>(strata::xing4_0::own::iq4_xs::kValues[index]);
}

Iq4Matrix make_iq4_xs(int rows, int cols, std::uint32_t seed = 0x12345678u) {
    const int blocks = cols / 256;
    Iq4Matrix matrix;
    matrix.bytes.assign(static_cast<std::size_t>(rows) * blocks * 136, 0);
    matrix.values.assign(static_cast<std::size_t>(rows) * cols, 0.0f);
    std::uint32_t state = seed;
    auto next = [&]() {
        state = state * 1664525u + 1013904223u;
        return state;
    };
    for (int row = 0; row < rows; ++row) {
        for (int block_index = 0; block_index < blocks; ++block_index) {
            unsigned char* block = matrix.bytes.data() + (static_cast<std::size_t>(row) * blocks + block_index) * 136;
            const std::uint16_t d = __half_as_ushort(__float2half_rn(0.003f + 0.0001f * (next() & 31u)));
            put_u16(matrix.bytes, static_cast<std::size_t>(block - matrix.bytes.data()), d);
            std::uint16_t scales_h = 0;
            for (int sub = 0; sub < 8; ++sub) {
                const int code = static_cast<int>((next() >> 8) & 63u);
                if (sub % 2 == 0) block[4 + sub / 2] = static_cast<unsigned char>(code & 0x0f);
                else block[4 + sub / 2] |= static_cast<unsigned char>((code & 0x0f) << 4);
                scales_h |= static_cast<std::uint16_t>((code >> 4) << (2 * sub));
            }
            block[2] = static_cast<unsigned char>(scales_h & 0xffu);
            block[3] = static_cast<unsigned char>(scales_h >> 8);
            for (int i = 0; i < 128; ++i) block[8 + i] = static_cast<unsigned char>(next() >> 16);
            for (int element = 0; element < 256; ++element)
                matrix.values[static_cast<std::size_t>(row) * cols + block_index * 256 + element] =
                    decode_iq4_xs(block, element);
        }
    }
    return matrix;
}

}  // namespace

int main() {
    constexpr int n_in = 2048;
    constexpr int n_out = 37;
    constexpr int n_tok = 6;
    std::printf("Xing4 IQ4_XS decode / prompt GEMM on CUDA\n");

    int* device_lookup_mismatches = nullptr;
    cudaMalloc(&device_lookup_mismatches, sizeof(int));
    cudaMemset(device_lookup_mismatches, 0, sizeof(int));
    lookup_equivalence_kernel<<<256, 256>>>(device_lookup_mismatches);
    int host_lookup_mismatches = 0;
    cudaMemcpy(&host_lookup_mismatches, device_lookup_mismatches, sizeof(int), cudaMemcpyDeviceToHost);
    cudaMemset(device_lookup_mismatches, 0, sizeof(int));
    lookup_lut_equivalence_kernel<<<256, 256>>>(device_lookup_mismatches);
    int host_lut_mismatches = 0;
    cudaMemcpy(&host_lut_mismatches, device_lookup_mismatches, sizeof(int), cudaMemcpyDeviceToHost);
    cudaFree(device_lookup_mismatches);
    check(host_lookup_mismatches == 0, "fast IQ4_XS lookup matches all 65,536 nibble tuples");
    check(host_lut_mismatches == 0, "shared-LUT IQ4_XS lookup matches all 65,536 nibble tuples");

    Iq4Matrix weights = make_iq4_xs(n_out, n_in);
    std::vector<float> activation(static_cast<std::size_t>(n_tok) * n_in);
    std::uint32_t state = 0x9e3779b9u;
    for (float& value : activation) {
        state = state * 1664525u + 1013904223u;
        value = (static_cast<float>(state & 0xffffu) / 32768.0f) - 1.0f;
    }

    unsigned char* device_weights = nullptr;
    float* device_activation = nullptr;
    unsigned char* device_image = nullptr;
    float* device_dequant = nullptr;
    float* device_mmvq = nullptr;
    float* device_pgemm = nullptr;
    std::int32_t* device_bounds = nullptr;
    cudaMalloc(&device_weights, weights.bytes.size());
    cudaMalloc(&device_activation, activation.size() * sizeof(float));
    cudaMalloc(&device_image, strata::xing4_0::own::act_size(n_in, n_tok));
    cudaMalloc(&device_dequant, static_cast<std::size_t>(n_out) * n_in * sizeof(float));
    cudaMalloc(&device_mmvq, static_cast<std::size_t>(n_tok) * n_out * sizeof(float));
    cudaMalloc(&device_pgemm, static_cast<std::size_t>(n_tok) * n_out * sizeof(float));
    unsigned char* device_pgemm_image = nullptr;
    cudaMalloc(&device_pgemm_image, strata::xing4_0::pgemm::q8_bytes(n_tok, n_in));
    cudaMalloc(&device_bounds, 2 * sizeof(std::int32_t));
    cudaMemcpy(device_weights, weights.bytes.data(), weights.bytes.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(device_activation, activation.data(), activation.size() * sizeof(float), cudaMemcpyHostToDevice);
    const std::int32_t bounds[2] = {0, n_tok};
    cudaMemcpy(device_bounds, bounds, sizeof(bounds), cudaMemcpyHostToDevice);

    cudaStream_t stream{};
    cudaStreamCreate(&stream);
    strata::xing4_0::own::quantize_act(device_activation, device_image, n_in, n_tok, stream);
    const std::size_t weight_bytes = strata::xing4_0::own::mmvq_weight_bytes(
        strata::xing4_0::own::kTypeIQ4_XS, n_in, n_out);
    check(weight_bytes == weights.bytes.size(), "mmvq_weight_bytes uses 136-byte IQ4_XS blocks");

    const bool dequant_ok = strata::xing4_0::own::dequant_f32(
        strata::xing4_0::own::kTypeIQ4_XS, device_weights, 0, n_out, n_in, device_dequant, stream);
    check(dequant_ok, "own::dequant_f32 accepts IQ4_XS");
    std::vector<float> host_dequant(static_cast<std::size_t>(n_out) * n_in);
    cudaMemcpyAsync(host_dequant.data(), device_dequant, host_dequant.size() * sizeof(float),
                    cudaMemcpyDeviceToHost, stream);
    cudaStreamSynchronize(stream);
    const double dequant_worst = worst(host_dequant, weights.values);
    check(dequant_worst < 2e-6, "own::dequant_f32 matches the host IQ4_XS decode (worst " +
                                   std::to_string(dequant_worst) + ")");

    const bool dense_ok = strata::xing4_0::pgemm::dequant_f32(
        strata::xing4_0::own::kTypeIQ4_XS, device_weights, 0, n_out, n_in, device_dequant, stream);
    check(dense_ok, "dense dequant_f32 accepts IQ4_XS");

    strata::xing4_0::own::mmvq(strata::xing4_0::own::kTypeIQ4_XS, device_weights, device_image, device_mmvq,
                               n_in, n_out, n_tok, stream);
    std::vector<float> host_mmvq(static_cast<std::size_t>(n_tok) * n_out);
    cudaMemcpyAsync(host_mmvq.data(), device_mmvq, host_mmvq.size() * sizeof(float), cudaMemcpyDeviceToHost, stream);
    cudaStreamSynchronize(stream);

    std::vector<unsigned char> image(strata::xing4_0::own::act_size(n_in, n_tok));
    cudaMemcpy(image.data(), device_image, image.size(), cudaMemcpyDeviceToHost);
    const std::size_t row_bytes = strata::xing4_0::own::act_row_size(n_in);
    std::vector<float> reference(static_cast<std::size_t>(n_tok) * n_out, 0.0f);
    for (int token = 0; token < n_tok; ++token) {
        const unsigned char* row = image.data() + static_cast<std::size_t>(token) * row_bytes;
        for (int out = 0; out < n_out; ++out) {
            double sum = 0.0;
            for (int element = 0; element < n_in; ++element) {
                const int q = static_cast<std::int8_t>(row[element]);
                const float da = reinterpret_cast<const float*>(row + n_in)[element / 32];
                sum += static_cast<double>(weights.values[static_cast<std::size_t>(out) * n_in + element]) *
                       static_cast<double>(q) * static_cast<double>(da);
            }
            reference[static_cast<std::size_t>(token) * n_out + out] = static_cast<float>(sum);
        }
    }
    const double mmvq_worst = worst(host_mmvq, reference);
    check(mmvq_worst < 2e-5 * std::max(1.0, max_abs(reference)),
          "mmvq IQ4_XS matches the rule-E host reference (worst " + std::to_string(mmvq_worst) + ")");

    // The MoE decode path uses the grouped entry (one weight per selected expert) and the pair entry (gate + up).
    Iq4Matrix weights2 = make_iq4_xs(n_out, n_in, 0xabcdef01u);
    Iq4Matrix weights3 = make_iq4_xs(n_out, n_in, 0x0badf00du);
    unsigned char* device_group_weights = nullptr;
    unsigned char* device_weights2 = nullptr;
    unsigned char* device_weights3 = nullptr;
    std::int32_t* device_group_ids = nullptr;
    float* device_group = nullptr;
    float* device_pair1 = nullptr;
    float* device_pair2 = nullptr;
    cudaMalloc(&device_group_weights, 3 * weights.bytes.size());
    cudaMalloc(&device_weights2, weights.bytes.size());
    cudaMalloc(&device_weights3, weights.bytes.size());
    cudaMalloc(&device_group_ids, 3 * sizeof(std::int32_t));
    cudaMalloc(&device_group, 3 * static_cast<std::size_t>(n_out) * sizeof(float));
    cudaMalloc(&device_pair1, static_cast<std::size_t>(n_out) * sizeof(float));
    cudaMalloc(&device_pair2, static_cast<std::size_t>(n_out) * sizeof(float));
    cudaMemcpy(device_group_weights, weights.bytes.data(), weights.bytes.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(device_group_weights + weights.bytes.size(), weights2.bytes.data(), weights2.bytes.size(),
               cudaMemcpyHostToDevice);
    cudaMemcpy(device_group_weights + 2 * weights.bytes.size(), weights3.bytes.data(), weights3.bytes.size(),
               cudaMemcpyHostToDevice);
    cudaMemcpy(device_weights2, weights2.bytes.data(), weights2.bytes.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(device_weights3, weights3.bytes.data(), weights3.bytes.size(), cudaMemcpyHostToDevice);
    const std::int32_t group_ids[3] = {2, 0, 1};
    cudaMemcpy(device_group_ids, group_ids, sizeof(group_ids), cudaMemcpyHostToDevice);

    strata::xing4_0::own::mmvq_grouped(strata::xing4_0::own::kTypeIQ4_XS, device_group_weights, weights.bytes.size(),
                                       device_image, 0, device_group, n_in, n_out, 3, stream, device_group_ids);
    strata::xing4_0::own::mmvq_pair(strata::xing4_0::own::kTypeIQ4_XS, device_weights, device_weights2, device_image,
                                    device_pair1, device_pair2, n_in, n_out, 1, stream);
    std::vector<float> host_group(3 * static_cast<std::size_t>(n_out));
    std::vector<float> host_pair1(static_cast<std::size_t>(n_out));
    std::vector<float> host_pair2(static_cast<std::size_t>(n_out));
    cudaMemcpyAsync(host_group.data(), device_group, host_group.size() * sizeof(float), cudaMemcpyDeviceToHost, stream);
    cudaMemcpyAsync(host_pair1.data(), device_pair1, host_pair1.size() * sizeof(float), cudaMemcpyDeviceToHost, stream);
    cudaMemcpyAsync(host_pair2.data(), device_pair2, host_pair2.size() * sizeof(float), cudaMemcpyDeviceToHost, stream);
    cudaStreamSynchronize(stream);
    auto host_dot = [&](const Iq4Matrix& m, int out) {
        double sum = 0.0;
        const unsigned char* row = image.data();
        for (int element = 0; element < n_in; ++element) {
            const int q = static_cast<std::int8_t>(row[element]);
            const float da = reinterpret_cast<const float*>(row + n_in)[element / 32];
            sum += static_cast<double>(m.values[static_cast<std::size_t>(out) * n_in + element]) *
                   static_cast<double>(q) * static_cast<double>(da);
        }
        return static_cast<float>(sum);
    };
    const Iq4Matrix* grouped[3] = {&weights3, &weights, &weights2};
    double group_worst = 0.0;
    for (int g = 0; g < 3; ++g)
        for (int out = 0; out < n_out; ++out)
            group_worst = std::max(group_worst, std::fabs(static_cast<double>(host_group[g * n_out + out]) -
                                                          static_cast<double>(host_dot(*grouped[g], out))));
    check(group_worst < 2e-5 * std::max(1.0, max_abs(reference)),
          "grouped mmvq IQ4_XS matches the rule-E host reference (worst " + std::to_string(group_worst) + ")");
    double pair_worst = 0.0;
    for (int out = 0; out < n_out; ++out) {
        pair_worst = std::max(pair_worst, std::fabs(static_cast<double>(host_pair1[out]) -
                                                    static_cast<double>(host_dot(weights, out))));
        pair_worst = std::max(pair_worst, std::fabs(static_cast<double>(host_pair2[out]) -
                                                    static_cast<double>(host_dot(weights2, out))));
    }
    check(pair_worst < 2e-5 * std::max(1.0, max_abs(reference)),
          "paired mmvq IQ4_XS matches the rule-E host reference (worst " + std::to_string(pair_worst) + ")");
    cudaFree(device_pair2);
    cudaFree(device_pair1);
    cudaFree(device_group);
    cudaFree(device_group_ids);
    cudaFree(device_weights3);
    cudaFree(device_weights2);
    cudaFree(device_group_weights);

    strata::xing4_0::pgemm::quantize(device_activation, nullptr, device_pgemm_image,
                                     strata::xing4_0::own::kTypeIQ4_XS, n_in, n_in, n_tok, stream);

    strata::xing4_0::pgemm::Product product;
    product.w = device_weights;
    product.type = strata::xing4_0::own::kTypeIQ4_XS;
    product.w_rows = n_out;
    product.w_cols = n_in;
    product.expert_bytes = strata::xing4_0::pgemm::matrix_bytes(
        strata::xing4_0::own::kTypeIQ4_XS, 1, n_in);
    product.n = 1;
    product.xq = device_pgemm_image;
    product.bounds = device_bounds;
    product.total_rows = n_tok;
    product.max_rows = n_tok;
    product.opt_rows = n_tok;
    product.dst = device_pgemm;
    product.ld_dst = n_out;
    strata::xing4_0::pgemm::Context context;
    check(strata::xing4_0::pgemm::supported(product.type) && strata::xing4_0::pgemm::fits(product.type, n_out),
          "prompt GEMM advertises IQ4_XS support");
    const bool launched = context.run(product, stream);
    check(launched, "prompt GEMM launches IQ4_XS");
    std::vector<float> host_pgemm(static_cast<std::size_t>(n_tok) * n_out);
    cudaMemcpyAsync(host_pgemm.data(), device_pgemm, host_pgemm.size() * sizeof(float), cudaMemcpyDeviceToHost,
                    stream);
    cudaStreamSynchronize(stream);
    const double pgemm_worst = worst(host_pgemm, host_mmvq);
    check(pgemm_worst < 2e-5 * std::max(1.0, max_abs(host_mmvq)),
          "prompt GEMM IQ4_XS matches mmvq (worst " + std::to_string(pgemm_worst) + ")");

    cudaFree(device_pgemm_image);
    cudaFree(device_bounds);
    cudaFree(device_pgemm);
    cudaFree(device_mmvq);
    cudaFree(device_dequant);
    cudaFree(device_image);
    cudaFree(device_activation);
    cudaFree(device_weights);
    cudaStreamDestroy(stream);
    std::printf("%s\n", failures == 0 ? "PASS" : "FAIL");
    return failures == 0 ? 0 : 1;
}
