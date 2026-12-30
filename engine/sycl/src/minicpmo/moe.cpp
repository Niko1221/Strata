#include "engine.hpp"
#include "../kernels/cuda/qwen4_route_device.hpp"
#ifdef STRATA_MINICPMO_TLA
#include "panels.hpp"
#endif

namespace strata::minicpmo {
namespace k = strata::kernels;

void Engine::experts(const Layer& layer, int n, const float* next) {
#ifdef STRATA_MINICPMO_TLA
    const bool panels = n >= PanelRows;
#else
    constexpr bool panels = false;
#endif
    const bool short_step = n <= Draft::MaxStep;
    const bool grouped = n > 1 && short_step;
    if (short_step)
        router_inputs(q, w.h, layer.router, w.scores, w.sorted, n);
    else
        project_f32(w.h, layer.router, w.scores, n, Experts + 1);
    const auto* scores = w.scores;
    auto* ids = w.indices;
    auto* weights = w.weights;
    auto* slots = w.slots;
    auto* entries = w.entry;
    auto* ptr = w.blobs;
    auto* starts = w.starts;
    auto* count = w.groups;
    const auto* cache = layer.experts;
    const auto stride = layer.layout.bytes;

    if (grouped) {
        route_window(q, w, cache, stride, n);
    } else {
        q.parallel_for(
            sycl::nd_range<1>{size_t(n) * 32, 32}, [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
                const int row = int(it.get_group(0)), lane = int(it.get_local_linear_id());
                const float* logits = scores + (Experts + 1) * row;
                k::router_device::route_row<Experts, Top>(logits, ids + row * Top, weights + row * Routes, lane);
                sycl::group_barrier(it.get_sub_group());
                if (lane == Top) weights[row * Routes + Top] = 1.f / (1.f + sycl::exp(-logits[Experts]));
                if (panels) return;
                if (lane < Routes) {
                    const int which = lane == Top ? Experts : ids[row * Top + lane];
                    const int i = row * Routes + lane;
                    ptr[i] = reinterpret_cast<unsigned long long>(cache + stride * which);
                    starts[i] = slots[i] = i;
                    entries[i] = row;
                }
                if (row == 0 && lane == 0) *count = starts[n * Routes] = n * Routes;
            });
    }

#ifdef STRATA_MINICPMO_TLA
    if (panels) {
        // Decode and prefill read the same per-expert slots.
        namespace grouped = strata::prefill::bmg_direct;
        grouped::Qwen4Blobs table{};
        table.cache = cache;
        for (int i = 0; i < Experts; ++i) table.cache_lines[i] = uint32_t(size_t(i) * stride / 64);
        auto p = grouped::group_qwen4(q, table, layer.layout.up_off, layer.layout.down_off, ids,
            reinterpret_cast<uint16_t*>(w.input), reinterpret_cast<uint16_t*>(w.sorted),
            reinterpret_cast<uint16_t*>(w.hidden), w.parts, slots, n, w.plan, PlanBytes, w.count);
        if (!p.experts) throw std::runtime_error("MiniCPM-o expert workspace too small");
        gate_up(q, p);
        if (layer.layout.d_type == 12) grouped::down_qwen4(q, p);
        else down_q6(q, p);
        project(layer.shared_gate, n, w.gate);
        project(layer.shared_up, n, w.up);
        const auto* gate = w.gate;
        const auto* up = w.up;
        auto* input = w.input;
        q.parallel_for(sycl::range<1>(size_t(n) * Hidden), [=](sycl::id<1> i) {
            input[i] = Half(gate[i] / (1.f + sycl::exp(-gate[i])) * up[i]);
        });
        project(layer.shared_down, n, w.shared);
    } else
#endif
    {
        expert_rows(q, layer.layout.d_type == 14, ptr, starts, count, slots, entries, short_step ? nullptr : w.h,
                    w.scratch, w.sorted, w.parts, n);
    }

    const auto* parts = w.parts;
    const auto* shared = w.shared;
    auto* x = w.x;
    // Leave each route and each squared-norm sum in the original order.
    // The next block needs both the float row and its packed GEMM input.
    if (panels && next) {
        constexpr int lanes = 256;
        auto* packed = w.input;
        auto* h = w.h;
        q.parallel_for(sycl::nd_range<1>{size_t(n) * lanes, lanes}, [=](sycl::nd_item<1> it) {
            const int row = int(it.get_group(0)), lane = int(it.get_local_linear_id());
            float tmp[Width / lanes]{};
#pragma unroll
            for (int j = 0; j < Top; ++j) {
                const int src = slots[row * Top + j] * Width;
                const float factor = weights[row * Routes + j];
#pragma unroll
                for (int k = 0; k < Width / lanes; ++k) tmp[k] += factor * parts[src + k * lanes + lane];
            }
            float sum = 0;
#pragma unroll
            for (int k = 0; k < Width / lanes; ++k) {
                const int index = row * Width + k * lanes + lane;
                x[index] = tmp[k] = x[index] + (tmp[k] + weights[row * Routes + Top] * shared[index]);
                sum = sycl::fma(tmp[k], tmp[k], sum);
            }
            const float scale =
                sycl::rsqrt(sycl::reduce_over_group(it.get_group(), sum, sycl::plus<float>()) / Width + Epsilon);
#pragma unroll
            for (int k = 0; k < Width / lanes; ++k) {
                const int col = k * lanes + lane;
                const float val = tmp[k] * scale * next[col];
                h[row * Width + col] = val;
                packed[row * Width + col] = Half(val);
            }
        });
        return;
    }
    q.parallel_for(sycl::range<1>(size_t(n) * Width), [=](sycl::id<1> index) {
        const int row = int(index[0]) / Width, col = int(index[0]) % Width;
        float routed = 0;
#pragma unroll
        for (int j = 0; j < Top; ++j) {
            const int src = panels ? slots[row * Top + j] : row * Routes + j;
            routed += weights[row * Routes + j] * parts[src * Width + col];
        }
        const float extra = panels ? shared[index] : parts[(row * Routes + Top) * Width + col];
        x[index] += routed + weights[row * Routes + Top] * extra;
    });
}
} // namespace strata::minicpmo
