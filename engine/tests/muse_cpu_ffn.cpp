// Linux x86-64, CPU only. Run from the repository root:
// g++ -std=c++17 -O3 -mavx2 -mf16c -mfma -fopenmp engine/tests/muse_cpu_ffn.cpp -o /tmp/muse_cpu_test
// OMP_NUM_THREADS=4 /tmp/muse_cpu_test
#include "../src/museglimmer/hip/muse_cpu.cpp"

#include <cstdio>
#include <random>

using muse_cpu_q8::Block;

static void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        std::exit(1);
    }
}

// Independent scalar dequantization of each weight and activation. Avoid
// relative error near cancellation by bounding against the absolute sum.
static void check_dot(const uint8_t* w, const Block* q, int blocks) {
    double ref = 0, magnitude = 0;
    for (int k = 0; k < blocks; ++k) {
        const uint8_t* row = w + k * 144;
        const uint8_t* p = row + 4;
        for (int j = 0; j < 8; ++j) {
            const int sc = j < 4 ? p[j] % 64 : (p[j + 4] % 16) + 16 * (p[j - 4] / 64);
            const int mn = j < 4 ? p[j + 4] % 64 : (p[j + 4] / 16) + 16 * (p[j] / 64);
            for (int i = 0; i < 32; ++i) {
                const int pair = row[16 + (j / 2) * 32 + i];
                const int code = (j % 2) ? pair / 16 : pair % 16;
                const double a = double(half_at(row)) * sc * code;
                const double b = double(half_at(row + 2)) * mn;
                const double v = double(q[k].d) * q[k].q[j * 32 + i];
                ref += (a - b) * v;
                magnitude += (a + b) * std::abs(v);
            }
        }
    }
    const double diff = std::abs(muse_cpu_q8::dot(w, q, blocks) - ref);
    check(diff <= 1e-6 * magnitude + 1e-10, "Q4_K x Q8_K dot");
}

static void random_weights(uint8_t* w, int blocks, std::mt19937& rng) {
    for (int i = 0; i < blocks; ++i, w += 144) {
        const uint16_t scales[] = {uint16_t(0x0800 + rng() % 1024), uint16_t(0x1300 + rng() % 1024)};
        std::memcpy(w, scales, sizeof(scales));
        for (int j = 4; j < 144; ++j) w[j] = uint8_t(rng());
    }
}

int main() {
    std::mt19937 rng(17);
    constexpr int blocks = 64;
    uint8_t bytes[blocks * 144 + 1];
    uint8_t* w = bytes + 1;  // exercise unaligned loads
    Block q[blocks];
    for (int t = 0; t < 64; ++t) {
        random_weights(w, blocks, rng);
        for (int i = 0; i < blocks; ++i) {
            float x[256];
            for (float& a : x) a = float(int(rng() % 4097) - 2048) / 512;
            if (t < 3) {
                std::memset(w + i * 144 + 4, 255, 140);
                std::fill_n(x, 256, float(t - 1));
            }
            muse_cpu_q8::quantize(x, q[i]);
            for (int j = 0; j < 256; ++j) {
                check(std::abs(x[j] - q[i].q[j] * q[i].d) <= 0.501f * q[i].d, "activation quantization");
            }
        }
        check_dot(w, q, 1);
        check_dot(w, q, blocks);
    }

    // A NaN or infinite activation must reach the result, never a finite code.
    for (float bad : {std::nanf(""), INFINITY, -INFINITY}) {
        for (int at : {0, 131, 255}) {
            float x[256];
            std::fill_n(x, 256, 1.f);
            x[at] = bad;
            muse_cpu_q8::quantize(x, q[0]);
            check(std::isnan(muse_cpu_q8::dot(w, q, 1)), "non-finite activation in one block");
            check(std::isnan(muse_cpu_q8::dot(w, q, blocks)), "non-finite activation in a row");
        }
    }

    // Compare the complete gated FFN, including both quantization stages.
    constexpr int n = 512, ff = 1280, count = n * ff / 256;
    std::vector<uint8_t> matrices(3 * count * 144);
    random_weights(matrices.data(), 3 * count, rng);
    const auto* gate = matrices.data();
    const auto* up = gate + count * 144;
    const auto* down = up + count * 144;
    float x[n], base[n], actual[n], repeat[n];
    for (float& a : x) a = float(int(rng() % 4097) - 2048) / 1024;
    unsetenv("MUSE_CPU_FFN_Q8");
    muse_cpu_ffn(gate, up, down, x, base, n, ff);
    setenv("MUSE_CPU_FFN_Q8", "1", 1);
    muse_cpu_ffn(gate, up, down, x, actual, n, ff);
    setenv("MUSE_CPU_FFN_Q8", "0", 1);
    muse_cpu_ffn(gate, up, down, x, repeat, n, ff);
    check(!std::memcmp(base, repeat, sizeof(base)), "exact path changed after opt-out");
    double err = 0, norm = 0, energy = 0, cross = 0;
    for (int i = 0; i < n; ++i) {
        const double d = actual[i] - base[i];
        err += d * d;
        norm += double(base[i]) * base[i];
        energy += double(actual[i]) * actual[i];
        cross += double(actual[i]) * base[i];
    }
    const double relative = std::sqrt(err / norm);
    const double cosine = cross / std::sqrt(energy * norm);
    std::printf("128 scalar dot checks, FFN relative L2 %.7f, cosine %.7f\n", relative, cosine);
    check(relative > 0 && relative < 0.03 && cosine > 0.9995, "synthetic FFN quality");
}
