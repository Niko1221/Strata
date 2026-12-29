// No download. Exercise the causal panel boundary, a partial decode split,
// non-text RoPE, and both GGUF expert tile sizes including odd tails.
#include "engine.hpp"
#include "strata/sycl_queue.hpp"
#ifdef STRATA_MINICPMO_TLA
#include "panels.hpp"
#endif
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <random>

namespace {
using namespace strata::minicpmo;

struct Test {
    sycl::queue& q;
    Memory arena;
    std::mt19937 random{9131};

    explicit Test(sycl::queue& queue) : q(queue), arena(q) {}

    float sample() { return float(int(random() % 2049) - 1024) / 1024.f; }

    template <class T> T* put(const std::vector<T>& values) {
        auto* p = arena.alloc<T>(values.size());
        q.memcpy(p, values.data(), values.size() * sizeof(T)).wait_and_throw();
        return p;
    }

    void gqa(int rows, int begin) {
        const int cap = begin + rows + 5;
        std::vector<float> query(rows * QHeads * Dim * 2), key(rows * KVHeads * Dim), value(key.size());
        std::vector<float> qnorm(Dim), knorm(Dim), out(rows * QHeads * Dim);
        std::vector<Position> position;
        for (int i = 0; i < rows; ++i) position.push_back({begin + i, begin + i / 7, begin + i % 7});
        for (auto* a : {&query, &key, &value, &qnorm, &knorm})
            for (float& x : *a) x = sample();
        std::vector<Half> kc(cap * KVHeads * Dim), vc(kc.size());
        for (auto* a : {&kc, &vc})
            for (auto& x : *a) x = Half(sample());

        Workspace w{};
        State s{};
        Layer l{};
        l.norm = put(qnorm);
        l.key_norm = put(knorm);
        w.qkv = put(query);
        w.keys = put(key);
        w.values = put(value);
        w.positions = put(position);
        s.keys = put(kc);
        s.values = put(vc);
        w.z = arena.alloc<float>(out.size());
        w.mix = arena.alloc<float>(out.size());
        w.input = arena.alloc<Half>(out.size());
        w.partial = arena.alloc<float>(size_t(rows) * QHeads * ((cap + 127) / 128) * (Dim + 2));
        attention(q, w, l, s, rows, begin, cap);
        q.memcpy(out.data(), w.mix, out.size() * sizeof(float)).wait_and_throw();

        using HeadVector = std::array<double, Dim>;
        auto rotate = [](const float* v, const std::vector<float>& norm, Position pos) {
            HeadVector h{};
            double square = 0;
            for (int i = 0; i < Dim; ++i) square += double(v[i]) * v[i];
            const double scale = 1 / std::sqrt(square / Dim + Epsilon);
            for (int i = 0; i < Dim; ++i) h[i] = v[i] * scale * norm[i];
            for (int i = 0; i < Rot / 2; ++i) {
                const int t = i % 3 == 1 ? pos.y : i % 3 == 2 ? pos.x : pos.t;
                const double a = t * std::pow(double(Theta), -2.0 * i / Rot);
                const double x = h[i], y = h[i + Rot / 2];
                h[i] = x * std::cos(a) - y * std::sin(a);
                h[i + Rot / 2] = x * std::sin(a) + y * std::cos(a);
            }
            return h;
        };
        for (int i = 0; i < rows; ++i) {
            for (int head = 0; head < KVHeads; ++head) {
                const int m = (i * KVHeads + head) * Dim;
                const int n = (head * cap + begin + i) * Dim;
                auto k = rotate(key.data() + m, knorm, position[i]);
                for (int j = 0; j < Dim; ++j) {
                    kc[n + j] = Half(float(k[j]));
                    vc[n + j] = Half(value[m + j]);
                }
            }
        }
        double sum = 0, err = 0, peak = 0;
        for (int i = 0; i < rows; ++i) {
            for (int head = 0; head < QHeads; ++head) {
                const int first = (i * QHeads + head) * Dim;
                const int base = (head / (QHeads / KVHeads)) * cap * Dim;
                auto x = rotate(query.data() + 2 * first, qnorm, position[i]);
                double den = 0;
                HeadVector v{};
                for (int k = 0; k <= begin + i; ++k) {
                    double dot = 0;
                    for (int j = 0; j < Dim; ++j) dot += x[j] * float(kc[base + k * Dim + j]);
                    const double a = std::exp(dot / std::sqrt(double(Dim)));
                    den += a;
                    for (int j = 0; j < Dim; ++j) v[j] += a * float(vc[base + k * Dim + j]);
                }
                for (int j = 0; j < Dim; ++j) {
                    const double ref = v[j] / den / (1 + std::exp(-double(query[2 * first + Dim + j])));
                    const double delta = out[first + j] - ref;
                    peak = std::max(peak, std::abs(delta));
                    sum += ref * ref;
                    err += delta * delta;
                }
            }
        }
        const double relative = std::sqrt(err / sum);
        std::printf("GQA rows=%d prefix=%d relL2=%.6g peak=%.6g\n", rows, begin, relative, peak);
        if (!(relative < 0.001 && peak < 0.001)) throw std::runtime_error("GQA reference mismatch");
    }

#ifdef STRATA_MINICPMO_TLA
    void panels(int tile) {
        using namespace strata::prefill::bmg_direct;
        constexpr int gu = Width * Hidden / 256 * 144;
        constexpr int d = Width * Hidden / 256 * 210;
        std::vector<uint8_t> data(2 * gu + d);
        for (auto& x : data) x = random();
        auto scale = [&](int offset, float v) {
            const Half val = v;
            std::memcpy(data.data() + offset, &val, sizeof(val));
        };
        for (int n = 0; n < 2 * gu; n += 144) {
            scale(n, sample() * .0002f);
            scale(n + 2, sample() * .0001f);
        }
        for (int n = 2 * gu; n < int(data.size()); n += 210) scale(n + 208, sample() * .00004f);
        const auto* blob = put(data);
        std::vector<ExpertTile> tiles;
        std::vector<Expert> experts;
        size_t rows = 0;
        for (int size : {1, 7, 9, 31, 32, 33, 63, 64, 65, 127}) {
            std::vector<Half> x(size * Width);
            for (auto& val : x) val = sample();
            for (int r = 0; r < size; r += tile) tiles.push_back({int(experts.size()), r});
            experts.push_back(
                {reinterpret_cast<uint16_t*>(put(x)), blob, blob + gu, blob + 2 * gu, nullptr, nullptr, size});
            rows += size;
        }
        auto* mid = arena.alloc<uint16_t>(rows * Hidden);
        auto* out = arena.alloc<float>(rows * Width);
        size_t start = 0;
        for (auto& e : experts) {
            e.hidden = mid + start * Hidden;
            e.output = out + start * Width;
            start += e.rows;
        }
        const int n = int(tiles.size());
        DeviceBatch plan{put(experts), put(tiles), put(std::vector<int>{n}), n + 1, tile};
        auto equal = [&](void* target, size_t bytes, auto control, auto candidate) {
            std::vector<uint8_t> a(bytes), b(bytes);
            q.memset(target, 0x3f, bytes);
            control(q, plan);
            q.memcpy(a.data(), target, bytes).wait_and_throw();
            q.memset(target, 0x9c, bytes);
            candidate(q, plan);
            q.memcpy(b.data(), target, bytes).wait_and_throw();
            if (a != b) throw std::runtime_error("Packed expert output mismatch");
        };
        equal(mid, rows * Hidden * 2, [](auto& q, const auto& p) { gate_qwen4_k(q, p, 12); }, gate_up);
        equal(out, rows * Width * 4, [](auto& q, const auto& p) { down_qwen4_k(q, p, 14); }, down_q6);
        std::printf("Q4_K gate/up and Q6_K down match, rows=%zu tile=%d\n", rows, tile);
    }
#endif
};
} // namespace

int main() try {
    using namespace strata;
    for (auto& dev : sycl::device::get_devices(sycl::info::device_type::gpu)) {
        if (intel_gpu_gen(dev) != IntelGpuGen::Battlemage || intel_gpu_xe3(dev)) continue;
        sycl::queue q(dev, sycl::property::queue::in_order{});
        Test(q).gqa(1, 0);
        Test(q).gqa(1, 128);
        Test(q).gqa(8, 126);
        Test(q).gqa(9, 127);
        Test(q).gqa(257, 15);
#ifdef STRATA_MINICPMO_TLA
        Test(q).panels(32);
        Test(q).panels(64);
#endif
        return 0;
    }
    return 77;
} catch (const std::exception& e) {
    std::fprintf(stderr, "MiniCPM-o parity failed: %s\n", e.what());
    return 1;
}
