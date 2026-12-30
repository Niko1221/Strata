#include "../qwen4_bmg.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/native_qsa.hpp"
#include "strata/kernels/bf16_gemv.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace k = strata::kernels;

// Exercise a partial workgroup and more than one head/token. Check the FP16
// scale and input sum as well as all 32 signed codes against the two launches.
static bool check_gated_q8(sycl::queue& q, int heads, int dim, int tokens) {
    const size_t elements = size_t(heads) * dim * tokens;
    const size_t bytes = k::native_q8_1_bytes(heads * dim, tokens);
    auto* input = sycl::malloc_shared<float>(elements, q);
    auto* gate = sycl::malloc_shared<float>(2 * elements, q);
    auto* temp = sycl::malloc_device<float>(elements, q);
    auto* expected = sycl::malloc_shared<uint8_t>(bytes, q);
    auto* actual = sycl::malloc_shared<uint8_t>(bytes, q);
    for (size_t i = 0; i < elements; ++i) {
        input[i] = i < 32 ? 0.f : float(int(i * 6599 % 8191) - 4095) * 0.01f;
        gate[2 * i] = float(int(i % 29) - 14) * 0.25f;
        gate[2 * i + 1] = float(int(i % 71) - 35) * 0.125f;
    }
    k::native_qsa_gate_apply(input, gate, temp, heads * tokens, dim, &q);
    k::native_quantize_q8_1(temp, expected, heads * dim, tokens, &q);
    k::native_qsa_gate_quantize_q8_1(input, gate, actual, heads, dim, tokens, &q);
    q.wait_and_throw();
    const bool same = std::memcmp(actual, expected, bytes) == 0;
    if (!same) std::fprintf(stderr, "QSA gated Q8_1 mismatch at heads=%d width=%d rows=%d\n", heads, dim, tokens);
    sycl::free(actual, q);
    sycl::free(expected, q);
    sycl::free(temp, q);
    sycl::free(gate, q);
    sycl::free(input, q);
    return same;
}

// The 2,048-channel Qwen4 residual fits below the ESIMD dispatch
// threshold as a single row. Every row of a verify window must still
// produce the same 32 codes, scale and FP16 block sum as that row alone.
static bool check_qwen4_quant_rows(sycl::queue& q) {
    constexpr int width = 2048, rows = 8;
    const size_t stride = k::native_q8_1_bytes(width, 1);
    auto* input = sycl::malloc_shared<float>(width * rows, q);
    auto* single = sycl::malloc_shared<uint8_t>(rows * stride, q);
    auto* batch = sycl::malloc_shared<uint8_t>(rows * stride, q);
    std::mt19937 gen(418);
    std::uniform_real_distribution<float> samples(-3.f, 3.f);
    size_t different[3]{};
    for (int n = 2; n <= rows; ++n) {
        for (int i = 0; i < width * n; ++i) input[i] = samples(gen);
        // Cancellation across the last two pairs distinguishes their order.
        std::fill_n(input, 32, 0.f);
        input[0] = 64.f;
        input[1] = 0x1p-19f;
        input[2] = -64.f;
        // Include the last float below a tie as well as the exact tie.
        std::fill_n(input + 32, 32, 0.f);
        input[32] = 127.f;
        input[33] = std::nextafter(0.5f, 0.f);
        input[34] = -input[33];
        input[35] = 0.5f;
        input[36] = -0.5f;
        // Verify both divisions on values at and adjacent to half steps.
        for (int b = 64; b < width; b += 32) {
            input[b] = float(gen() % 65535 + 1) / 3777.f;
            const float d = input[b] / 127.f;
            for (int j = 1; j < 32; ++j) {
                const float x = d * (float(int(gen() % 253) - 126) - 0.5f);
                input[b + j] = j % 3 == 1 ? std::nextafter(x, 0.f) :
                             j % 3 == 2 ? std::nextafter(x, 1e9f) : x;
            }
        }
        for (int t = 0; t < n; ++t)
            k::native_quantize_q8_1(input + t * width, single + t * stride, width, 1, &q);
        k::native_quantize_q8_1(input, batch, width, n, &q);
        q.wait_and_throw();
        for (size_t i = 0; i < n * stride; ++i)
            if (batch[i] != single[i]) ++different[i % 36 < 2 ? 0 : (i % 36 < 4 ? 1 : 2)];
    }
    sycl::free(batch, q);
    sycl::free(single, q);
    sycl::free(input, q);
    if (!different[0] && !different[1] && !different[2]) return true;
    std::fprintf(stderr, "Q8_1 verify vs single mismatch (bytes): scales=%zu sums=%zu codes=%zu\n",
                 different[0], different[1], different[2]);
    return false;
}

int main() {
    auto& q = dpct::get_in_order_queue();
    if (!strata::qwen4_bmg::verify(q.get_device())) return 77;
    strata::qwen4_bmg::resident_serving.store(true, std::memory_order_relaxed);

    // An odd output width also exercises the last partially occupied workgroup.
    constexpr int width = 2048, rows = 2049, columns = 8;
    const size_t weight_bytes = k::native_mmvq_weight_bytes(8, width, rows);
    std::vector<uint8_t> gguf(weight_bytes), packed(weight_bytes);
    std::mt19937 random(91);
    for (auto& v : gguf) v = uint8_t(random());
    for (size_t offset = 0; offset < weight_bytes; offset += 34) {
        const uint16_t bits = uint16_t(0x2400u + random() % 0x1000u);
        std::memcpy(gguf.data() + offset, &bits, sizeof(bits));
    }
    // With zero integer dots and negative scales every contribution to row
    // zero is -0. The reference accumulates into +0 before reducing the row.
    for (size_t block = 0; block < size_t(width / 32); ++block) {
        const uint16_t minus_one = 0xbc00;
        std::memcpy(gguf.data() + 34 * block, &minus_one, sizeof(minus_one));
        std::memset(gguf.data() + 34 * block + 2, 0, 32);
    }
    k::native_q8_0_pack_host(gguf.data(), packed.data(), width, rows);
    auto* weights = sycl::malloc_device<uint8_t>(weight_bytes, q);
    auto* reordered = sycl::malloc_device<uint8_t>(weight_bytes, q);
    auto* x = sycl::malloc_device<float>(width * columns, q);
    auto* quantized = sycl::malloc_device<uint8_t>(k::native_q8_1_bytes(width, columns), q);
    auto* out = sycl::malloc_device<float>(rows * columns, q);
    std::vector<float> input(width * columns), expected(rows * columns), actual(rows * columns);
    for (auto& v : input) v = float(int(random() % 2049) - 1024) / 512.f;
    q.memcpy(weights, gguf.data(), weight_bytes);
    q.memcpy(reordered, packed.data(), weight_bytes);
    q.memcpy(x, input.data(), input.size() * sizeof(float));
    k::native_quantize_q8_1(x, quantized, width, columns, &q);
    bool same = check_qwen4_quant_rows(q);
    same = check_gated_q8(q, 3, 32, 1) && same;
    for (int n = 1; n <= 8; ++n) same = check_gated_q8(q, 16, 256, n) && same;
    for (int n = 1; n <= columns; ++n) {
        const size_t count = size_t(rows) * n;
        k::native_q8_0_mmvq(weights, quantized, out, width, rows, n, &q);
        q.memcpy(expected.data(), out, count * sizeof(float)).wait_and_throw();
        k::native_q8_0_packed_register(weights, reordered, width, rows);
        q.fill(out, 0.f, count);
        k::native_q8_0_mmvq(weights, quantized, out, width, rows, n, &q);
        q.memcpy(actual.data(), out, count * sizeof(float)).wait_and_throw();
        k::native_q8_0_packed_unregister(weights);
        for (size_t i = 0; i < count; ++i) {
            if (!std::isfinite(expected[i]) || std::memcmp(&actual[i], &expected[i], sizeof(float))) {
                std::fprintf(stderr, "Q8_0 packed projection mismatch at width %d, element %zu\n", n, i);
                same = false;
                break;
            }
        }
    }
    // Two independent matrices use different codes/scales and output buffers.
    // Check K/V (also shared gate/up) and the transposed shared-down shape.
    for (const auto [inner, outer] : {std::pair{2048, 512}, std::pair{512, 2048}}) {
        const size_t bytes = k::native_mmvq_weight_bytes(8, inner, outer);
        auto* second_out = sycl::malloc_device<float>(size_t(outer) * columns, q);
        std::vector<float> second_expected(size_t(outer) * columns);
        for (size_t i = 0; i < 2; ++i)
            k::native_q8_0_pack_host(gguf.data() + i * bytes, packed.data() + i * bytes, inner, outer);
        q.memcpy(reordered, packed.data(), 2 * bytes).wait_and_throw();
        for (int n = 1; n <= columns; ++n) {
            const size_t count = size_t(outer) * n;
            k::native_q8_0_mmvq(weights, quantized, out, inner, outer, n, &q);
            k::native_q8_0_mmvq(weights + bytes, quantized, second_out, inner, outer, n, &q);
            q.memcpy(expected.data(), out, count * sizeof(float));
            q.memcpy(second_expected.data(), second_out, count * sizeof(float)).wait_and_throw();
            for (size_t i = 0; i < 2; ++i)
                k::native_q8_0_packed_register(weights + i * bytes, reordered + i * bytes, inner, outer);
            q.fill(out, 0.0f, count);
            q.fill(second_out, 0.0f, count);
            if (inner == 2048) {
                if (!k::native_q8_0_packed_pair(weights, weights + bytes, quantized, out, second_out,
                                                inner, outer, n, &q)) return 1;
                q.memcpy(actual.data(), second_out, count * sizeof(float)).wait_and_throw();
                if (std::memcmp(second_expected.data(), actual.data(), count * sizeof(float))) {
                    const auto at = std::mismatch(second_expected.begin(), second_expected.begin() + count, actual.begin()).first - second_expected.begin();
                    std::fprintf(stderr, "Second Q8 projection %dx%d rows=%d first=%td ref=%a got=%a\n", inner, outer, n, at,
                        double(second_expected[at < ptrdiff_t(count) ? at : 0]), double(actual[at < ptrdiff_t(count) ? at : 0]));
                    same = false;
                }
            } else {
                k::native_q8_0_mmvq(weights, quantized, out, inner, outer, n, &q);
            }
            q.memcpy(actual.data(), out, count * sizeof(float)).wait_and_throw();
            if (std::memcmp(expected.data(), actual.data(), count * sizeof(float))) {
                const auto at = std::mismatch(expected.begin(), expected.begin() + count, actual.begin()).first - expected.begin();
                std::fprintf(stderr, "First Q8 projection %dx%d rows=%d first=%td ref=%a got=%a\n", inner, outer, n, at,
                    double(expected[at < ptrdiff_t(count) ? at : 0]), double(actual[at < ptrdiff_t(count) ? at : 0]));
                same = false;
            }
            for (size_t i = 0; i < 2; ++i) k::native_q8_0_packed_unregister(weights + i * bytes);
        }
        sycl::free(second_out, q);
    }
    // Compare both fused stages against the three existing kernels plus a
    // separate sigmoid scale. Check the hidden bytes and raw gate as well.
    constexpr int hidden = 512;
    std::vector<uint16_t> gate_weights(width);
    for (auto& v : gate_weights)
        v = uint16_t((random() & 0x8000u) | (0x3980u + random() % 0x400u));
    auto* scalar_weights = sycl::malloc_device<uint16_t>(width, q);
    auto* logits = sycl::malloc_device<float>(columns, q);
    const size_t image_bytes = k::native_q8_1_bytes(hidden, columns);
    auto* image = sycl::malloc_device<uint8_t>(image_bytes, q);
    std::vector<uint8_t> ref_image(image_bytes), got_image(image_bytes);
    std::vector<float> ref_gate(columns), got_gate(columns);
    q.memcpy(scalar_weights, gate_weights.data(), width * sizeof(uint16_t));
    k::native_q8_0_pack_host(gguf.data(), packed.data(), hidden, width);
    q.memcpy(reordered, packed.data(), k::native_mmvq_weight_bytes(8, hidden, width));
    for (int n = 1; n <= columns; ++n) {
        const size_t bytes = k::native_q8_1_bytes(hidden, n), count = size_t(n) * width;
        const float* up = x + columns * hidden;
        k::native_swiglu_quantize_q8_1(x, up, image, hidden, n, &q);
        k::native_q8_0_mmvq(weights, image, out, hidden, width, n, &q);
        k::bf16_gemv_fp32_mmvf_multi(x, width, scalar_weights, logits, 1, width, 1, n, &q);
        q.parallel_for(sycl::range<1>(count), [=](sycl::id<1> i) {
            out[i] *= 1.0f / (1.0f + sycl::native::exp(-logits[i / width]));
        });
        q.memcpy(expected.data(), out, count * sizeof(float));
        q.memcpy(ref_gate.data(), logits, n * sizeof(float));
        q.memcpy(ref_image.data(), image, bytes);
        q.fill(out, 0.f, count);
        q.fill(logits, 0.f, n);
        q.fill(image, uint8_t(0), bytes);
        k::native_q8_0_packed_register(weights, reordered, hidden, width);
        if (!k::native_qwen4_shared_down(weights, x, scalar_weights, x, up, image, logits, out, width, hidden, n, &q))
            return 1;
        q.memcpy(actual.data(), out, count * sizeof(float));
        q.memcpy(got_gate.data(), logits, n * sizeof(float));
        q.memcpy(got_image.data(), image, bytes).wait_and_throw();
        k::native_q8_0_packed_unregister(weights);
        if (std::memcmp(expected.data(), actual.data(), count * sizeof(float)) ||
            std::memcmp(ref_gate.data(), got_gate.data(), n * sizeof(float)) ||
            std::memcmp(ref_image.data(), got_image.data(), bytes)) {
            std::fprintf(stderr, "Shared expert projection mismatch at width %d\n", n);
            same = false;
        }
    }
    sycl::free(scalar_weights, q);
    sycl::free(logits, q);
    sycl::free(image, q);
    // One extra output keeps the reference on the generic SIMD32 MMVF.
    constexpr int bf16_ldx = width + 2, bf16_ldy = 520;
    std::vector<uint16_t> bf16_weights(width * 513);
    for (auto& bits : bf16_weights)
        bits = uint16_t((random() & 0x8000u) | (0x3800u + random() % 0x800u));
    std::vector<float> bf16_input(bf16_ldx * columns);
    for (float& value : bf16_input) value = float(int(random() % 2049) - 1024) / 512.f;
    auto* bf16_w = sycl::malloc_device<uint16_t>(bf16_weights.size(), q);
    auto* bf16_x = sycl::malloc_device<float>(bf16_input.size(), q);
    q.memcpy(bf16_w, bf16_weights.data(), bf16_weights.size() * sizeof(uint16_t));
    q.memcpy(bf16_x, bf16_input.data(), bf16_input.size() * sizeof(float));
    for (int n = 1; n <= columns; ++n) {
        const size_t bytes = size_t(n) * bf16_ldy * sizeof(float);
        k::bf16_gemv_fp32_mmvf_multi(bf16_x, bf16_ldx, bf16_w, out, bf16_ldy, width, 513, n, &q);
        q.memcpy(expected.data(), out, bytes);
        for (int height : {128, 256, 512}) {
            k::bf16_gemv_fp32_mmvf_multi(bf16_x, bf16_ldx, bf16_w, out, bf16_ldy, width, height, n, &q);
            q.memcpy(actual.data(), out, bytes).wait_and_throw();
            for (int token = 0; token < n; ++token) {
                const size_t at = size_t(token) * bf16_ldy;
                if (std::memcmp(expected.data() + at, actual.data() + at, height * sizeof(float))) {
                    std::fprintf(stderr, "BF16 projection mismatch at %d outputs and %d tokens\n", height, n);
                    same = false;
                    break;
                }
            }
        }
    }
    sycl::free(bf16_x, q);
    sycl::free(bf16_w, q);
    // The Q5_K verifier reuses integer input sums across rows. Compare against
    // the original single-column kernel with exactly the same quantized inputs.
    constexpr int q5_rows = 8192;
    std::vector<uint8_t> q5(k::native_mmvq_weight_bytes(13, width, q5_rows));
    for (auto& v : q5) v = uint8_t(random());
    for (size_t offset = 0; offset < q5.size(); offset += 176) {
        const uint16_t scales[] = {uint16_t(0x2400 + random() % 0x1000), uint16_t(0x2000 + random() % 0x1000)};
        std::memcpy(q5.data() + offset, scales, sizeof(scales));
    }
    auto* q5_weights = sycl::malloc_device<uint8_t>(q5.size(), q);
    auto* q5_out = sycl::malloc_device<float>(q5_rows * columns, q);
    q.memcpy(q5_weights, q5.data(), q5.size());
    expected.resize(q5_rows * columns);
    actual.resize(expected.size());
    const size_t stride = k::native_q8_1_bytes(width, 1);
    const size_t scratch_bytes = columns * 4096 * sizeof(float);
    auto* scratch = sycl::malloc_device<uint8_t>(scratch_bytes, q);
    if (k::native_qwen4_prepare_gdn_q5(quantized, scratch, 1, width, 8192, 4096, columns, &q)) return 1;
    for (int height : {4096, 8192}) {
        for (int n = 0; n < columns; ++n)
            k::native_q5_k_mmvq(q5_weights, quantized + n * stride, q5_out + n * height, width, height, 1, &q);
        q.memcpy(expected.data(), q5_out, columns * height * sizeof(float)).wait_and_throw();
        for (int n = 1; n <= columns; ++n) {
            const size_t bytes = size_t(n) * height * sizeof(float);
            k::native_q5_k_mmvq(q5_weights, quantized, q5_out, width, height, n, &q);
            q.memcpy(actual.data(), q5_out, bytes).wait_and_throw();
            if (std::memcmp(expected.data(), actual.data(), bytes)) {
                std::fprintf(stderr, "Q5_K projection mismatch at %d rows and %d columns\n", height, n);
                same = false;
            }
            if (!k::native_qwen4_prepare_gdn_q5(quantized, scratch, scratch_bytes, width, 8192, 4096, n, &q)) return 1;
            q.memset(q5_out, 0xff, bytes);
            k::native_qwen4_gdn_q5_mmvq(q5_weights, scratch, q5_out, height, n, &q);
            q.memcpy(actual.data(), q5_out, bytes).wait_and_throw();
            if (std::memcmp(expected.data(), actual.data(), bytes)) {
                std::fprintf(stderr, "Prepared GDN Q5_K mismatch at %d rows and %d columns\n", height, n);
                same = false;
            }
        }
    }
    constexpr int gate_rows = q5_rows / 2;
    const auto* q5_gate_weights = q5_weights + q5.size() / 2;
    auto* gate_out = sycl::malloc_device<float>(gate_rows * columns, q);
    std::vector<float> expected_gate(gate_rows * columns), actual_gate(expected_gate.size());
    for (int n = 0; n < columns; ++n)
        k::native_q5_k_mmvq(q5_gate_weights, quantized + n * stride, gate_out + n * gate_rows, width, gate_rows, 1, &q);
    q.memcpy(expected_gate.data(), gate_out, expected_gate.size() * sizeof(float)).wait_and_throw();
    // The last single-column reference above contains the full QKV projection.
    for (int n = 1; n <= columns; ++n) {
        const size_t qkv_bytes = size_t(n) * q5_rows * sizeof(float);
        const size_t gate_bytes = size_t(n) * gate_rows * sizeof(float);
        if (!k::native_qwen4_prepare_gdn_q5(quantized, scratch, scratch_bytes, width, q5_rows, gate_rows, n, &q)) return 1;
        q.memset(q5_out, 0xff, qkv_bytes);
        q.memset(gate_out, 0xff, gate_bytes);
        k::native_qwen4_gdn_q5_pair(q5_weights, q5_gate_weights, scratch, q5_out, gate_out, n, &q);
        q.memcpy(actual.data(), q5_out, qkv_bytes);
        q.memcpy(actual_gate.data(), gate_out, gate_bytes).wait_and_throw();
        if (std::memcmp(expected.data(), actual.data(), qkv_bytes) ||
            std::memcmp(expected_gate.data(), actual_gate.data(), gate_bytes)) {
            std::fprintf(stderr, "Paired GDN Q5_K projection mismatch at %d columns\n", n);
            same = false;
        }
    }
    sycl::free(gate_out, q);
    sycl::free(scratch, q);
    sycl::free(q5_weights, q);
    sycl::free(q5_out, q);
    sycl::free(out, q);
    sycl::free(quantized, q);
    sycl::free(x, q);
    sycl::free(reordered, q);
    sycl::free(weights, q);
    std::fprintf(stderr, "qwen4_packed_projection_parity: %s (1–8 rows, Q8, BF16 and Q5_K)\n", same ? "PASS" : "FAIL");
    return same ? 0 : 1;
}
