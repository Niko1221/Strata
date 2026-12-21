// museglimmer/tests/q4m_deq_test.cpp - CPU-only bit-exactness test for the Q4_M block reader (PR #10497 packed INT4).
//
// Q4_M is Muse Glimmer 1.5's packed INT4 format (Meta's safetensors weight_packed + weight_scale + weight_offset
// triplet, read by glimmer15 in PR #10497) as one GGUF type. This test pins the block reader that the GPU
// deq32<T_Q4_M> case runs - strata::museglimmer::q4m::deq32 in ../q4m_block.cuh - against a reference
// reimplemented from the format spec below. The two implementations must agree BIT for bit (memcmp on the
// float outputs): nibble order, the affine formula and the fp16 conversions are all load-bearing.
//
// The spec (from #10497, alesha-pro/Strata's glimmer15 backend):
//   * one block = 256 values = 128 code bytes + fp16 scale + fp16 offset (132 bytes)
//   * code byte j holds columns 2j (LOW nibble) and 2j+1 (HIGH nibble) - consecutive pairs, NOT the ggml
//     Q4_0 convention of low nibbles = first half of the group. Sources: glimmer/kernels/linear.cu unpack4/qpair
//     (value = (code + offset) * scale in FP32, fractional offsets kept) and the W4A16 loop's activation
//     indexing (nibble z of a code word pairs with column z%4 + 16*(z/4) of its 32-group), and
//     glimmer/weights/repack.cpp's inverse() which copies raw bytes whole.
//   * w[col] = (code + offset) * scale, two FP32 round-to-nearest steps: add the offset, then scale.
//
// Build and run (no CUDA, no other strata code):
//   c++ -O2 -std=c++17 -o q4m_deq_test engine/src/museglimmer/tests/q4m_deq_test.cpp && ./q4m_deq_test
#include "../q4m_block.cuh"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

// ---- the reference, reimplemented from the spec (arithmetic style, deliberately unlike q4m_block.cuh) --------

/// fp16 -> fp32 from the IEEE 754 binary16 definition, by arithmetic rather than bit packing.
float ref_h2f(uint16_t h) {
    const int e = (h >> 10) & 31;
    const int m = h & 1023;
    const float sign = (h >> 15) ? -1.0f : 1.0f;
    if (e == 0) return sign * (float) m * (1.0f / 16777216.0f);   // subnormal: m * 2^-24
    if (e == 31) return m ? (sign * (float) NAN) : (sign * (float) INFINITY);
    return sign * (float) (1024 + m) * std::ldexp(1.0f, e - 25);   // (1 + m/1024) * 2^(e-15)
}

/// The 256 values of one block, one column at a time, exactly as the spec words it.
void ref_deq_block(const uint8_t* block, float* out) {
    const float scale = ref_h2f((uint16_t) (block[128] | (block[129] << 8)));
    const float offset = ref_h2f((uint16_t) (block[130] | (block[131] << 8)));
    for (int col = 0; col < 256; ++col) {
        const uint8_t byte = block[col / 2];
        const unsigned code = (col & 1) ? (unsigned) (byte >> 4) : (unsigned) (byte & 15);
        float w = (float) code + offset;
        w = w * scale;
        out[col] = w;
    }
}

// ---- the test corpus ------------------------------------------------------------------------------------------

/// xorshift64*, deterministic so a failure is reproducible from the seed printed with it.
struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed ? seed : 0x9e3779b97f4a7c15ull) {}
    uint32_t next() {
        s ^= s >> 12;
        s ^= s << 25;
        s ^= s >> 27;
        return (uint32_t) ((s * 0x2545F4914F6CDD1Dull) >> 32);
    }
};

/// A finite fp16 pattern (no NaN / Inf payloads: a converter never writes them, and their NaN propagation is
/// not part of the format contract). Covers both signs, zero, subnormals and fractional mantissas.
uint16_t finite_half(Rng& r) {
    for (;;) {
        const uint16_t h = (uint16_t) r.next();
        if (((h >> 10) & 31) != 31) return h;
    }
}

int g_fail = 0;

void expect_same(const char* what, const float* got, const float* want, int n) {
    if (std::memcmp(got, want, (size_t) n * sizeof(float)) != 0) {
        for (int i = 0; i < n; ++i) {
            uint32_t a, b;
            std::memcpy(&a, &got[i], 4);
            std::memcpy(&b, &want[i], 4);
            if (a != b) {
                std::printf("FAIL %s: value %d differs: reader %08x (%g) vs reference %08x (%g)\n", what, i, a, got[i], b,
                            want[i]);
                break;
            }
        }
        ++g_fail;
    }
}

void test_random_blocks(uint64_t seed, int blocks) {
    Rng rng(seed);
    std::vector<uint8_t> row((size_t) blocks * 132);
    for (auto& b : row) b = (uint8_t) rng.next();
    for (int i = 0; i < blocks; ++i) {
        const uint16_t d = finite_half(rng), off = finite_half(rng);
        std::memcpy(row.data() + (size_t) i * 132 + 128, &d, 2);
        std::memcpy(row.data() + (size_t) i * 132 + 130, &off, 2);
    }
    std::vector<float> want((size_t) blocks * 256), got((size_t) blocks * 256);
    for (int i = 0; i < blocks; ++i) {
        ref_deq_block(row.data() + (size_t) i * 132, want.data() + (size_t) i * 256);
        strata::museglimmer::q4m::deq_block(row.data() + (size_t) i * 132, got.data() + (size_t) i * 256);
    }
    expect_same("random blocks", got.data(), want.data(), blocks * 256);
}

/// Hand-worked golden values: scale 1.0 (0x3c00), offset 0.5 (0x3800) -> w = code + 0.5;
/// then scale 0.5 (0x3800), offset -2.25 (0xc080) -> w = (code - 2.25) * 0.5.
void test_golden_values() {
    uint8_t block[132] = {};
    for (int j = 0; j < 128; ++j) block[j] = (uint8_t) (((4 * j + 3) % 16) * 16 + ((4 * j) % 16));   // pairs, arbitrary codes
    const uint16_t d1 = 0x3c00, o1 = 0x3800;
    std::memcpy(block + 128, &d1, 2);
    std::memcpy(block + 130, &o1, 2);
    float got[256], want[256];
    strata::museglimmer::q4m::deq_block(block, got);
    ref_deq_block(block, want);
    expect_same("golden scale 1.0 offset 0.5", got, want, 256);
    for (int col = 0; col < 256; ++col) {
        const unsigned code = (col & 1) ? (unsigned) (block[col / 2] >> 4) : (unsigned) (block[col / 2] & 15);
        const float exact = (float) code + 0.5f;
        if (got[col] != exact) {
            std::printf("FAIL golden: column %d: %g, want %g\n", col, got[col], exact);
            ++g_fail;
            break;
        }
    }
    const uint16_t d2 = 0x3800, o2 = 0xc080;
    std::memcpy(block + 128, &d2, 2);
    std::memcpy(block + 130, &o2, 2);
    strata::museglimmer::q4m::deq_block(block, got);
    ref_deq_block(block, want);
    expect_same("golden scale 0.5 offset -2.25", got, want, 256);
}

/// Column placement, spelled out: byte j = ((2j+1) & 15) << 4 | ((2j) & 15), so column c must carry code c & 15.
/// A reader that halves the group instead of pairing (ggml's Q4_0 order) fails here by construction.
void test_nibble_placement() {
    uint8_t block[132] = {};
    for (int j = 0; j < 128; ++j) block[j] = (uint8_t) ((((2 * j + 1) & 15) << 4) | ((2 * j) & 15));
    const uint16_t d = 0x3c00, o = 0;   // scale 1.0, offset 0 -> w = code
    std::memcpy(block + 128, &d, 2);
    std::memcpy(block + 130, &o, 2);
    float got[256];
    strata::museglimmer::q4m::deq_block(block, got);
    for (int col = 0; col < 256; ++col) {
        if (got[col] != (float) (col & 15)) {
            std::printf("FAIL placement: column %d carries %g, want %d (low nibble = even column)\n", col, got[col],
                        col & 15);
            ++g_fail;
            return;
        }
    }
}

/// Chunk mapping: deq32 chunk c must be columns 32c..32c+31 of the row, 16 code bytes at 16*(c & 7) of its block.
void test_chunk_mapping() {
    Rng rng(4);
    std::vector<uint8_t> row(2 * 132);
    for (auto& b : row) b = (uint8_t) rng.next();
    for (int i = 0; i < 2; ++i) {
        const uint16_t h1 = 0x3c00, h2 = 0;
        std::memcpy(row.data() + (size_t) i * 132 + 128, &h1, 2);
        std::memcpy(row.data() + (size_t) i * 132 + 130, &h2, 2);
    }
    float want[512], got[512], chunk[32];
    ref_deq_block(row.data(), want);
    ref_deq_block(row.data() + 132, want + 256);
    for (int c = 0; c < 16; ++c) {
        strata::museglimmer::q4m::deq32(row.data(), c, chunk);
        std::memcpy(got + 32 * c, chunk, sizeof chunk);
    }
    expect_same("chunk mapping", got, want, 512);
}

/// The block geometry the GGUF loader gates on (strata::block_geometry(44) / strata::quant::type_info must agree).
void test_geometry() {
    if (strata::museglimmer::q4m::kBlockElems != 256 || strata::museglimmer::q4m::kBlockBytes != 132 ||
        strata::museglimmer::q4m::kScaleAt != 128 || strata::museglimmer::q4m::kOffsetAt != 130) {
        std::printf("FAIL geometry: q4m_block.cuh constants moved\n");
        ++g_fail;
    }
}

}  // namespace

int main() {
    test_golden_values();
    test_nibble_placement();
    test_chunk_mapping();
    test_geometry();
    for (uint64_t seed : {1ull, 20261221ull, 0xdeadbeefull}) test_random_blocks(seed, 64);
    if (g_fail) {
        std::printf("q4m_deq_test: %d FAILURES\n", g_fail);
        return 1;
    }
    std::printf("q4m_deq_test: PASS (golden values, nibble placement, chunk mapping, geometry, 3x64 random blocks)\n");
    return 0;
}
