// Route real Qwen4 shapes, including sparse groups, full tiles and tails. Use
// the CPU quant layer to decode the byte stream independently of the kernels.
#include "bmg_direct_experts.hpp"
#include "strata/quant/dequant.hpp"
#include "strata/sycl_queue.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {
namespace group = strata::prefill::bmg_direct;
namespace quant = strata::quant;
constexpr int dim = 2048, ff = 512, top = 8, active = 11, guard = 128;
using half = sycl::half;

struct Errors {
    double square = 0, reference = 0;
    void add(double expected, double actual) {
        square += (expected - actual) * (expected - actual);
        reference += expected * expected;
    }
    double relative() const { return std::sqrt(square / reference); }
};

struct Memory {
    sycl::queue& queue;
    std::vector<void*> pointers;
    template <class T> T* allocate(size_t count) {
        T* p = sycl::aligned_alloc_device<T>(64, count, queue);
        if (!p) throw std::bad_alloc();
        pointers.push_back(p);
        return p;
    }
    ~Memory() {
        queue.wait();
        for (auto* p : pointers)
            sycl::free(p, queue);
    }
};

bool check(sycl::queue& q, int gu, int down, int tokens, bool compact) {
    Memory mem{q, {}};
    const int rows = tokens * top;
    const size_t gstride = quant::row_bytes(gu, dim), dstride = quant::row_bytes(down, ff);
    const size_t up = gstride * ff, dout = up * 2, blob = dout + dstride * dim;
    std::mt19937 rng(913);
    std::vector<uint8_t> packed(blob * active);
    for (auto& v : packed)
        v = uint8_t(rng());
    auto put = [](uint8_t* p, float val) {
        const half h(val);
        std::memcpy(p, &h, 2);
    };
    auto* weights = mem.allocate<uint8_t>(packed.size());
    group::Qwen4Blobs blobs{weights, {}};
    for (int e = 0; e < active; ++e) {
        auto* w = packed.data() + e * blob;
        for (size_t off = 0; off < dout; off += quant::type_info(gu)->bytes) {
            put(w + off, gu == 23 ? 0.000034f : 0.00012f);
            if (gu != 23) put(w + off + 2, 0.0005f);
        }
        for (size_t off = dout; off < blob; off += quant::type_info(down)->bytes) {
            put(w + off + (down == 14 ? 208 : 0), down == 14 ? 0.000031f : 0.00012f);
            if (down != 14) put(w + off + 2, 0.0005f);
        }
        // Slot order and logical expert ID deliberately differ.
        blobs.cache_lines[e] = uint32_t((active - 1 - e) * blob / 64);
    }
    q.memcpy(weights, packed.data(), packed.size());
    std::vector<half> input(size_t(tokens) * dim);
    for (auto& x : input)
        x = half((int(rng() % 8193) - 4096) / 4096.f);
    std::vector<int32_t> ids(rows), slots(rows);
    std::array<int, active> counts{};
    for (int t = 0; t < tokens; ++t) {
        for (int i = 0; i < top; ++i) {
            int e = (i + (t % 3)) % 10;
            if (i == 0 && t == 0) e = 10;
            ids[t * top + i] = e;
            ++counts[e];
        }
    }
    auto* x = mem.allocate<uint16_t>(input.size());
    auto* order = mem.allocate<int32_t>(rows);
    auto* dest = mem.allocate<int32_t>(rows);
    auto* sorted = mem.allocate<uint16_t>(size_t(rows) * dim);
    std::vector<half> hidden(size_t(rows) * ff + guard);
    std::vector<float> output(size_t(rows) * dim + guard);
    auto* h = mem.allocate<uint16_t>(hidden.size());
    auto* y = mem.allocate<float>(output.size());
    constexpr size_t space = 128 * 1024;
    auto* scratch = mem.allocate<uint8_t>(space);
    auto* counter = mem.allocate<int64_t>(1);
    q.memcpy(x, input.data(), input.size() * 2);
    q.memcpy(order, ids.data(), rows * sizeof(int32_t));
    q.fill(h, uint16_t{0}, hidden.size());
    q.fill(y, 0.f, output.size());
    q.fill(counter, int64_t{0}, 1);
    if (group::group_qwen4(q, blobs, up, dout, order, x, sorted, h, y, dest, tokens, scratch, 1, counter).experts)
        return false;
    const auto plan = group::group_qwen4(q, blobs, up, dout, order, x, sorted, h, y, dest, tokens, scratch, space, counter, compact);
    if (!plan.experts) return false;
    group::gate_qwen4_esimd(q, plan, gu);
    group::down_qwen4_esimd(q, plan, down);
    int64_t groups = 0;
    q.memcpy(&groups, counter, sizeof(groups));
    q.memcpy(slots.data(), dest, rows * sizeof(int32_t));
    q.memcpy(hidden.data(), h, hidden.size() * 2);
    if (compact) {
        std::vector<half> packed_rows(output.size());
        q.memcpy(packed_rows.data(), y, packed_rows.size() * sizeof(half)).wait_and_throw();
        std::copy(packed_rows.begin(), packed_rows.end(), output.begin());
    } else q.memcpy(output.data(), y, output.size() * 4).wait_and_throw();
    if (groups != active) return false;
    for (int i = 0; i < guard; ++i)
        if (float(hidden[rows * ff + i]) != 0.f || output[rows * dim + i] != 0.f) return false;
    std::array<int, active> begin{};
    for (int i = 1; i < active; ++i)
        begin[i] = begin[i - 1] + counts[i - 1];
    std::vector<int> map(rows, -1);
    for (int i = 0; i < rows; ++i) {
        const int r = slots[i], e = ids[i];
        if (r < begin[e] || r >= begin[e] + counts[e] || map[r] != -1) return false;
        map[r] = i / top;
    }
    Errors gate_err, down_err;
    for (int e = 0; e < active; ++e) {
        const uint8_t* w = packed.data() + blobs.cache_lines[e] * 64;
        auto dot = [&](const uint8_t* src, int t, int k, const half* a) {
            std::array<float, dim> row;
            if (!quant::dequant_row(quant::Type(t), src, row.data(), k)) throw std::runtime_error("unsupported reference");
            double sum = 0;
            for (int j = 0; j < k; ++j)
                sum += double(float(a[j])) * float(half(row[j]));
            return sum;
        };
        for (int i = 0; i < counts[e]; ++i) {
            if (i % 32 > 1 && i % 32 != 31 && i + 1 != counts[e]) continue;
            const int r = begin[e] + i;
            const auto* v = input.data() + map[r] * dim;
            for (int j = 0; j < 16; ++j) {
                const int c = (31 * j + 7 * i) % ff, d = (127 * j + 13 * i) % dim;
                const double g = dot(w + c * gstride, gu, dim, v);
                const double u = dot(w + up + c * gstride, gu, dim, v);
                gate_err.add(float(half(float(g / (1. + std::exp(-g)) * u))), float(hidden[r * ff + c]));
                down_err.add(dot(w + dout + d * dstride, down, ff, hidden.data() + r * ff), output[r * dim + d]);
            }
        }
    }
    const bool ok = gate_err.relative() < 5e-4 && down_err.relative() < (compact ? 5e-4 : 1e-5);
    std::printf("gate=%d down=%d tokens=%d tile=%d compact=%d rel_l2=%.4g/%.4g %s\n", gu, down, tokens, plan.tile_rows, int(compact),
                gate_err.relative(), down_err.relative(), ok ? "PASS" : "FAIL");
    return ok;
}
} // namespace

int main() {
    sycl::queue q(sycl::gpu_selector_v, sycl::property::queue::in_order{});
    if (strata::intel_gpu_gen(q.get_device()) != strata::IntelGpuGen::Battlemage || strata::intel_gpu_xe3(q.get_device()))
        return 77;
    bool ok = true;
    for (int tokens : {67, 2049}) {
        for (int gate : {23, 12, 13}) {
            for (int down : {12, 13, 14}) {
                if (gate == 23 ? down == 14 : down == 12) continue;
                for (bool compact : {false, true}) ok &= check(q, gate, down, tokens, compact);
            }
        }
    }
    return ok ? 0 : 1;
}
