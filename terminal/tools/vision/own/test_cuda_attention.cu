// tools/vision/own/test_cuda_attention.cu - the fused CUDA attention (vit_attn_cuda.cuh) against a CPU reference in double precision, on synthetic data.
// strata-vision-own-attn-test: exit 0 pass, 1 fail, 77 skip (no sm75+ card, or a build without sm75+ code).
#include "vit_attn_cuda.cuh"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

using namespace strata_vit;

static float f16(uint16_t x) { return __half2float(__ushort_as_half(x)); }
static uint16_t to_f16(double x) { return __half_as_ushort(__float2half_rn((float) x)); }

int main() {
    // the Qwen towers' head size; 200 keys end in a partial key tile and a partial query tile, and the two launches split a head's blocks
    const int n = 200, heads = 2, hd = 72, width = heads * hd, split = 3;
    if (!cuda_attn::available(hd)) {
        std::printf("SKIP: needs an sm75+ card and a build with sm75+ code\n");
        return 77;
    }
    std::vector<uint16_t> q((size_t) n * width), k(q.size()), v(q.size());
    uint32_t rng = 42;
    auto sample = [&rng] { rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5; return (double) (rng & 65535) / 32768 - 1; };
    for (size_t i = 0; i < q.size(); ++i) {
        // scores of about unit size: the softmax has peaks, and its running maximum changes between key tiles
        q[i] = to_f16(3 * sample() / std::sqrt((double) hd));
        k[i] = to_f16(sample());
        v[i] = to_f16(sample());
    }

    std::vector<float> ref(q.size());
    std::vector<double> p(n);
    for (int h = 0; h < heads; ++h) {
        for (int qi = 0; qi < n; ++qi) {
            double mx = -INFINITY, sum = 0;
            for (int ki = 0; ki < n; ++ki) {
                double dot = 0;
                for (int d = 0; d < hd; ++d) dot += (double) f16(q[(size_t) qi * width + h * hd + d]) * f16(k[(size_t) ki * width + h * hd + d]);
                p[ki] = dot;
                mx = std::max(mx, p[ki]);
            }
            for (int ki = 0; ki < n; ++ki) { p[ki] = std::exp(p[ki] - mx); sum += p[ki]; }
            for (int d = 0; d < hd; ++d) {
                double dot = 0;
                for (int ki = 0; ki < n; ++ki) dot += p[ki] / sum * f16(v[(size_t) ki * width + h * hd + d]);
                ref[(size_t) qi * width + h * hd + d] = (float) dot;
            }
        }
    }

    // 64 rows more than the picture, all NaN: the kernel must leave them so
    std::vector<float> got((size_t) (n + 64) * width);
    uint16_t *dq = nullptr, *dk = nullptr, *dv = nullptr;
    float* dout = nullptr;
    const size_t bytes = q.size() * 2;
    if (cudaMalloc(&dq, bytes) != cudaSuccess || cudaMalloc(&dk, bytes) != cudaSuccess || cudaMalloc(&dv, bytes) != cudaSuccess ||
        cudaMalloc(&dout, got.size() * 4) != cudaSuccess || cudaMemcpy(dq, q.data(), bytes, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(dk, k.data(), bytes, cudaMemcpyHostToDevice) != cudaSuccess || cudaMemcpy(dv, v.data(), bytes, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemset(dout, 0xff, got.size() * 4) != cudaSuccess) {
        std::printf("FAIL: %s\n", cudaGetErrorString(cudaGetLastError()));
        return 1;
    }
    cuda_attn::launch(dq, dk, dv, dout, n, 0, split, width, hd);
    cuda_attn::launch(dq, dk, dv, dout, n, split, cuda_attn::tiles(n) * heads - split, width, hd);
    cudaMemcpy(got.data(), dout, got.size() * 4, cudaMemcpyDeviceToHost);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::printf("FAIL: %s\n", cudaGetErrorString(e));
        return 1;
    }

    bool ok = true;
    double mincos = 1, err2 = 0, ref2 = 0;
    for (int qi = 0; qi < n; ++qi) {
        double ab = 0, aa = 0, bb = 0;
        for (int c = 0; c < width; ++c) {
            const double a = ref[(size_t) qi * width + c], b = got[(size_t) qi * width + c];
            ab += a * b;
            aa += a * a;
            bb += b * b;
            err2 += (a - b) * (a - b);
        }
        ref2 += aa;
        const double cos = ab / std::sqrt(aa * bb);
        ok = ok && cos >= 0.9999;
        mincos = std::min(mincos, cos);
    }
    for (size_t i = (size_t) n * width; i < got.size(); ++i) ok = ok && std::isnan(got[i]);
    const double rel_rms = std::sqrt(err2 / ref2);
    ok = ok && rel_rms < 0.005;
    std::printf("CUDA attention: min row cosine %.9f, relative rms error %.3g: %s\n", mincos, rel_rms, ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
