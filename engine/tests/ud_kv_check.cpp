#include "strata/kernels/qsa_decode_attn.hpp"
#include "strata/kernels/qsa_prompt_attn.hpp"
#include "strata/prefill/kernels.hpp"
#include "strata/kernels/kv_q8.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <cfenv>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
using namespace strata::kernels;
static void require(bool pass, const char* reason) {
    if (!pass) {
        std::fprintf(stderr, "failure %s\n", reason);
        std::exit(1);
    }
}
static void ck(cudaError_t status) { require(status == cudaSuccess, cudaGetErrorString(status)); }
template<class T> struct Buf {
    std::vector<T> h;
    T* d{};
    explicit Buf(size_t n) : h(n) { ck(cudaMalloc(&d, n * sizeof(T))); }
    void up() { ck(cudaMemcpy(d, h.data(), sizeof(T) * h.size(), cudaMemcpyHostToDevice)); }
    void down() { ck(cudaMemcpy(h.data(), d, sizeof(T) * h.size(), cudaMemcpyDeviceToHost)); }
    ~Buf() { cudaFree(d); }
};
using Format = strata::memory::KvFormat;
static uint16_t halfbits(float x) {
    _Float16 f = static_cast<_Float16>(x);
    uint16_t v;
    std::memcpy(&v, &f, 2);
    return v;
}
static float halfvalue(uint16_t b) {
    _Float16 f;
    std::memcpy(&f, &b, 2);
    return float(f);
}
static uint16_t bf16(float x) {
    uint32_t u;
    std::memcpy(&u, &x, 4);
    const auto hi = u >> 16, lo = u & 65535u;
    return uint16_t(hi + (lo > 32768u || (lo == 32768u && (hi & 1u))));
}
static float from_bf16(uint16_t x) {
    uint32_t u = uint32_t(x) << 16;
    float v;
    std::memcpy(&v, &u, 4);
    return v;
}
static void check(Format fmt, const char* name) {
    const auto s = qsa_real_shapes();
    constexpr int n = 68, rows = 257, dim = 256, H = 16, D = 512, C = 65;
    const bool int8 = fmt == Format::Int8;
    require(s.page_size == 4 && s.head_dim == dim && s.n_head_kv == 2 && s.n_head == H, "geometry");
    Buf<float> k(n * D), v(n * D), q(rows * H * dim), out(rows * H * dim),
        scratch(rows * qsa_decode_attn_scratch_floats(C, s));
    Buf<int> table(n / 4), steps(rows * 4), ids(rows * C);
    Buf<uint16_t> kp(n * D), vp(n * D), ks(n * D / 64), vs(n * D / 64);
    Buf<int8_t> kc(n * D), vc(n * D);
    QsaAttnPools p{};
    p.storage = fmt;
    p.page_table = table.d;
    if (int8) {
        p.k_q = kc.d;
        p.v_q = vc.d;
        p.k_scale = ks.d;
        p.v_scale = vs.d;
    } else {
        p.k_pool = kp.d;
        p.v_pool = vp.d;
    }
    for (int j = 0; j < n / 4; ++j) table.h[j] = (j * 7 + 3) % 17;
    for (int t = 0; t < n; ++t) {
        steps.h[4 * t] = t;
        steps.h[4 * t + 1] = t + 1;
        steps.h[4 * t + 2] = (t + 1) / 4;
        steps.h[4 * t + 3] = std::min(t + 1, C);
    }
    table.up();
    steps.up();
    auto off = [&](int i) {
        const int t = i / D;
        return ((table.h[t / 4] * 2 + (i % D) / dim) * 4 + t % 4) * dim + i % dim;
    };
    std::vector<float> rk(n * D), rv(n * D);
    for (int i = 0; i < n * D; ++i) {
        k.h[i] = float((i * 53) % 509 - 254) / 167;
        v.h[i] = float((i * 17) % 1013 - 506) / 257;
    }
    k.h[4] = 1.00390625f;
    k.h[5] = 1.01171875f;
    v.h[6] = -0.f;
    k.h[7] = 1.00048828125f;
    k.h[8] = 1.00146484375f;
    if (int8) {
        std::fill_n(k.h.begin() + 64, 64, 0.f);
        k.h[128] = 127.f;
        k.h[129] = .5f;
        k.h[130] = 1.5f;
        k.h[131] = -2.5f;
        v.h[132] = 65504.f;
        v.h[133] = -65504.f;
    } else {
        k.h[9] = 65520.f;
        v.h[9] = -65520.f;
        k.h[10] = 0x1p-24f;
    }
    auto verify = [&](const auto& x, auto& pool, auto& codes, auto& scales, auto& ref) {
        if (int8) {
            codes.down();
            scales.down();
        } else {
            pool.down();
        }
        for (int base = 0; base < n * D; base += 64) {
            float peak = 0;
            for (int i = base; i < base + 64; ++i) peak = std::max(peak, std::abs(x.h[i]));
            const uint16_t scale = halfbits(peak / 127.f);
            if (int8) require(scales.h[off(base) / 64] == scale, "scale");
            float sf = halfvalue(scale);
            for (int i = base; i < base + 64; ++i) {
                if (int8) {
                    int c = sf > 0 ? int(std::nearbyint(x.h[i] / sf)) : 0;
                    c = std::clamp(c, -127, 127);
                    require(codes.h[off(i)] == c, "code");
                    ref[i] = c * sf;
                } else {
                    auto expected = fmt == Format::Bf16 ? bf16(x.h[i]) : halfbits(x.h[i]);
                    require(pool.h[off(i)] == expected, "pool bytes");
                    ref[i] = fmt == Format::Bf16 ? from_bf16(expected) : halfvalue(expected);
                }
            }
        }
    };
    for (int path = 0; path <= 3; ++path) {
        if (path == 3) {
            // Restore bounded data for readers. The overflow cases only exercise storage.
            for (int i = 0; i < 192; ++i) {
                k.h[i] = float((i * 53) % 509 - 254) / 167;
                v.h[i] = float((i * 17) % 1013 - 506) / 257;
            }
        }
        k.up();
        v.up();
        for (auto b : {&kp, &vp, &ks, &vs}) ck(cudaMemset(b->d, 0xad, b->h.size() * 2));
        for (auto b : {&kc, &vc}) ck(cudaMemset(b->d, 0xad, b->h.size()));
        if (path == 0 || path == 3) {
            strata::prefill::kv_append(k.d, v.d, n, 0, table.d, 4, int8 ? nullptr : kp.d, int8 ? nullptr : vp.d,
                                       int8 ? kc.d : nullptr, int8 ? vc.d : nullptr, int8 ? ks.d : nullptr,
                                       int8 ? vs.d : nullptr, nullptr, nullptr, nullptr, 0, fmt);
        } else if (path == 1) {
            if (int8) kv_append_q8_steps(kc.d, vc.d, ks.d, vs.d, table.d, steps.d, 4, k.d, v.d, D, n, s, nullptr, nullptr);
            else kv_append_steps(kp.d, vp.d, table.d, steps.d, 4, k.d, v.d, D, n, s, nullptr, nullptr, fmt);
        } else {
            for (int t = 0; t < n; ++t) {
                if (int8) kv_append_q8_step(kc.d, vc.d, ks.d, vs.d, table.d, steps.d + 4 * t, k.d + t * D, v.d + t * D, s, nullptr);
                else kv_append_step(kp.d, vp.d, table.d, steps.d + 4 * t, k.d + t * D, v.d + t * D, s, nullptr, nullptr, fmt);
            }
        }
        ck(cudaDeviceSynchronize());
        verify(k, kp, kc, ks, rk);
        verify(v, vp, vc, vs, rv);
        std::printf("%s writer=%d elements=%d exact\n", name, path, 2 * n * D);
    }
    for (int i = 0; i < rows * H * dim; ++i) q.h[i] = float((i * 13) % 37 - 18) / 32;
    q.up();
    int faults = 0;
    for (int width : {1, 7, 31, 32, 33, 63, 64, 65}) {
        for (int i = 0; i < rows; i++) {
            steps.h[i * 4] = n - 1;
            steps.h[i * 4 + 1] = n;
            steps.h[i * 4 + 2] = n / 4;
            steps.h[i * 4 + 3] = width;
            for (int j = 0; j < C; ++j) ids.h[i * C + j] = j < width ? (j * 23 + i * 7) % n : -1;
        }
        steps.up();
        ids.up();
        std::vector<double> ref(out.h.size());
        for (int i = 0; i < rows * H; ++i) {
            double den = 0;
            for (int j = 0; j < width; ++j) {
                const int t = ids.h[(i / H) * C + j], h = (i % H) / 8;
                double z = 0;
                for (int d = 0; d < dim; d++) z += double(q.h[i * dim + d]) * rk[t * D + h * dim + d];
                const double weight = std::exp(z / 16.);
                den += weight;
                for (int d = 0; d < dim; d++) ref[i * dim + d] += weight * rv[t * D + h * dim + d];
            }
            for (int d = 0; d < dim; d++) ref[i * dim + d] /= den;
        }
        for (int prompt = 0; prompt <= 1; ++prompt) {
            auto read = [&]() {
                ck(cudaMemset(out.d, 0xff, out.h.size() * sizeof(float)));
                if (prompt) require(qsa_prompt_attn_batch(q.d, p, ids.d, steps.d, C, s, out.d, rows, nullptr), "prompt launch");
                else qsa_decode_attn_batch(q.d, p, ids.d, steps.d, C, s, scratch.d, out.d, rows, nullptr);
                ck(cudaDeviceSynchronize());
                out.down();
                double err = 0;
                for (size_t i = 0; i < ref.size(); i++) {
                    require(std::isfinite(out.h[i]), "nonfinite");
                    err = std::max(err, std::abs(out.h[i] - ref[i]));
                }
                return err;
            };
            const double tol = prompt ? (int8 ? .0003 : .0001) : .00001, err = read();
            std::printf("%s prompt=%d width=%d error=%.10g\n", name, prompt, width, err);
            require(err <= tol, "reader mismatch");
            const auto good = out.h;
            auto same = [&]() { return std::memcmp(good.data(), out.h.data(), good.size() * 4) == 0; };
            if (width == 7) {
                auto fault = [&](auto& b, int i, int mask) {
                    b.h[i] ^= mask;
                    b.up();
                    read();
                    require(!same(), "missed fault");
                    b.h[i] ^= mask;
                    b.up();
                    read();
                    require(same(), "fault recovery");
                    ++faults;
                };
                if (int8) {
                    fault(ks, off(0) / 64, 0x400);
                    fault(vs, off(0) / 64, 0x400);
                } else {
                    fault(kp, off(0), 0x8000);
                    fault(vp, off(0), 0x8000);
                }
                std::swap(table.h[0], table.h[1]);
                table.up();
                read();
                require(!same(), "page corruption");
                std::swap(table.h[0], table.h[1]);
                table.up();
                read();
                require(same(), "page recovery");
                ++faults;
                steps.h[3] = 1;
                steps.up();
                read();
                require(!same(), "width corruption");
                steps.h[3] = width;
                steps.up();
                read();
                require(same(), "width recovery");
                ++faults;
            }
        }
    }
    require(faults == 8, "negative controls");
    std::printf("%s OK writers=3 readers=2 widths=8 faults=8\n", name);
}
int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    require(std::fesetround(FE_TONEAREST) == 0, "rounding");
    check(Format::Int8, "int8");
    check(Format::Fp16, "fp16");
    check(Format::Bf16, "bf16");
}
