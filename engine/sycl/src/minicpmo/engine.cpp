#include "engine.hpp"
#include "strata/sycl_queue.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include <oneapi/mkl/blas.hpp>
#include <algorithm>
#include <cmath>
#include <limits>
#include <fstream>

namespace strata::minicpmo {
namespace k = strata::kernels;
namespace blas = oneapi::mkl::blas::column_major;
using Op = oneapi::mkl::transpose;
constexpr int MaxGroups = 256;

Engine::Engine(const std::string& path, int context, int chunk_size)
    : q(sycl::gpu_selector_v, sycl::property::queue::in_order{}), memory(q), ctx(context), chunk(chunk_size) {
    if (ctx < 2 || ctx > MaxContext || chunk < 1 || chunk > 4096 || chunk > ctx)
        throw std::invalid_argument("Expected 2..262144 context cells and 1..min(ctx,4096) chunk rows");
    const auto device = q.get_device();
    if (intel_gpu_gen(device) != IntelGpuGen::Battlemage || intel_gpu_xe3(device) ||
        !device.has(sycl::aspect::usm_device_allocations) || !device.has(sycl::aspect::fp16))
        throw std::runtime_error("MiniCPM-o needs an Intel Xe2 GPU with FP16 and device USM");
    std::fprintf(stderr, "MiniCPM-o 5.5 Q4_K_M on %s, context %d, chunk %d\n",
                 device.get_info<sycl::info::device::name>().c_str(), ctx, chunk);
    load_model(path, model, memory, q);
    const size_t rows = chunk;
#ifdef STRATA_MINICPMO_TLA
    const size_t small = std::min(chunk, PanelRows - 1);
#else
    const size_t small = rows;
#endif
    const size_t entries = std::max(rows * Top, small * Routes);
    auto values = [&](size_t size) { return memory.alloc<float>(size * rows); };
    w.x = values(Width);
    w.h = values(Width);
    w.temp = values(Width);
    w.qkv = values(Channels);
    w.z = values(StateWidth);
    w.keys = values(KVHeads * Dim);
    w.values = values(KVHeads * Dim);
    w.mix = values(StateWidth);
    w.ab = values(ValueHeads * 2);
    w.scores = values(Experts + 1);
    w.weights = values(Routes);
    w.gate = values(Hidden);
    w.up = values(Hidden);
    w.shared = values(Width);
    w.logits = memory.alloc<float>(Vocab);
    w.maxima = memory.alloc<int32_t>(MaxGroups);
    w.next = memory.alloc<int32_t>(1);
    w.input = memory.alloc<Half>(rows * StateWidth);
    w.sorted = memory.alloc<Half>(rows * Top * Width);
    w.hidden = memory.alloc<Half>(rows * Top * Hidden);
    w.activation = memory.alloc<uint8_t>(k::native_q8_1_bytes(StateWidth, chunk));
    w.scratch = memory.alloc<uint8_t>(k::native_expert_scratch_bytes(small * Routes, Hidden));
    w.plan = memory.alloc<uint8_t>(PlanBytes);
    w.count = memory.alloc<int64_t>(1);
    q.fill(w.count, int64_t(0), 1);
    w.blobs = memory.alloc<unsigned long long>(small * Routes);
    w.groups = memory.alloc<int32_t>(1);
    w.tokens = memory.alloc<int32_t>(rows);
    w.positions = memory.alloc<Position>(rows);
    w.indices = memory.alloc<int32_t>(entries);
    w.slots = memory.alloc<int32_t>(entries);
    w.entry = memory.alloc<int32_t>(entries);
    w.starts = memory.alloc<int32_t>(entries + 1);
    const int splits = (ctx + KeyTile - 1) / KeyTile;
    const size_t step_size = size_t(std::min(chunk, 8)) * QHeads * splits * (Dim + 2);
    const size_t prob_size = size_t(std::min(chunk, AttnRows)) * (QHeads / KVHeads) * ((ctx + 31) & ~31);
    // Attention completes before the routed expert projection on the same
    // in-order queue. Both can reuse the larger of their two workspaces.
    w.parts = w.partial = memory.alloc<float>(std::max({step_size, prob_size + prob_size / 2, entries * Width}));
    make_mixer();
    q.wait_and_throw();
    std::fprintf(stderr, "MiniCPM-o: %zu MiB allocated, %d GPU experts, FP16 KV, Xe2 GDN\n",
                 memory.bytes() >> 20, Layers * Experts);
}

void Engine::rms(const float* src, const float* skip, const float* weight, int rows, float* out) {
    auto* residual = w.x;
    constexpr int lanes = 256;
    q.parallel_for(sycl::nd_range<1>{size_t(rows) * lanes, lanes}, [=](sycl::nd_item<1> it) {
        const int base = int(it.get_group(0)) * Width + int(it.get_local_linear_id());
        float tmp[Width / lanes];
        float sum = 0;
#pragma unroll
        for (int i = 0; i < Width / lanes; ++i) {
            const int j = base + i * lanes;
            float f = src[j];
            if (skip) residual[j] = f = f + skip[j];
            tmp[i] = f;
            sum = sycl::fma(f, f, sum);
        }
        const float s = sycl::rsqrt(sycl::reduce_over_group(it.get_group(), sum, sycl::plus<float>()) / Width + Epsilon);
#pragma unroll
        for (int i = 0; i < Width / lanes; ++i) {
            const int j = base + i * lanes;
            out[j] = tmp[i] * s * weight[j % Width];
        }
    });
}

// Quantize one input once for all projections that share it. For prompt
// panels, retain the original GGUF codes and expand the dense weights once.
void Engine::prepare(const float* src, int n, int cols) {
    if (n <= 8) {
        k::native_quantize_q8_1(src, w.activation, cols, n, &q);
    } else {
        auto* half = w.input;
        q.parallel_for(sycl::range<1>(size_t(n) * cols), [=](sycl::id<1> i) { half[i] = Half(src[i]); });
    }
}

void Engine::project(const Matrix& m, int n, float* out) {
    if (n > 8) {
        for (int i = 0; i < n; i += DenseRows) {
            blas::gemm(q, Op::trans, Op::nontrans, m.out, std::min(n - i, DenseRows), m.in, 1.f,
                       m.panel, m.in, w.input + i * m.in, m.in, 0.f, out + i * m.out, m.out);
        }
    } else if (m.type == 12) {
        k::native_q4_k_mmvq(m.raw, w.activation, out, m.in, m.out, n, &q);
    } else {
        k::native_q6_k_mmvq(m.raw, w.activation, out, m.in, m.out, n, &q);
    }
}

// Keep the recurrence coefficients and router in FP32.
void Engine::project_f32(const float* x, const float* weight, float* out, int n, int cols) {
    if (n > 8) {
        for (int i = 0; i < n; i += DenseRows) {
            blas::gemm(q, Op::trans, Op::nontrans, cols, std::min(n - i, DenseRows), Width, 1.f,
                       weight, Width, x + i * Width, Width, 0.f, out + i * cols, cols);
        }
        return;
    }
    constexpr int wg = 128;
    q.parallel_for(sycl::nd_range<1>(size_t(n) * cols * wg, wg), [=](sycl::nd_item<1> it) {
        const int row = int(it.get_group(0));
        const float* a = x + (row / cols) * Width;
        const float* b = weight + (row % cols) * Width;
        float val = 0;
#pragma unroll
        for (int j = 0; j < Width; j += wg) {
            const int i = j + int(it.get_local_linear_id());
            val = sycl::fma(a[i], b[i], val);
        }
        val = sycl::reduce_over_group(it.get_group(), val, sycl::plus<float>());
        if (it.get_local_linear_id() == 0) out[row] = val;
    });
}

void Engine::forward(const int32_t* ids, const Position* pos, int n, bool last, const Media* media) {
    if (n <= 0 || n > chunk || n > ctx - position) throw std::out_of_range("Invalid prompt range");
    q.memcpy(w.tokens, ids, size_t(n) * sizeof(int32_t));
    q.memcpy(w.positions, pos, size_t(n) * sizeof(Position));
    k::iq_embed_rows(12, model.embedding, k::iq_row_bytes(12, Width), w.tokens, n, Width, w.x, &q);
    // Only the <unk> cells belonging to this panel are replaced. A
    // single image or audio clip can cross several prefill boundaries.
    if (media) {
        for (const auto& b : media->embeddings) {
            const int lo = std::max(position, b.start);
            const int hi = std::min(position + n, b.start + b.rows);
            if (lo < hi)
                q.memcpy(w.x + size_t(lo - position) * Width, b.data + size_t(lo - b.start) * Width,
                         size_t(hi - lo) * Width * sizeof(float));
        }
    }
    for (int i = 0; i < Layers; ++i) {
        const auto& l = model.layers[i];
        rms(w.x, nullptr, l.pre, n, w.h);
        prepare(w.h, n, Width);
        project(l.qkv, n, w.qkv);
        if (l.attention()) {
            project(l.k, n, w.keys);
            project(l.v, n, w.values);
            attention(q, w, l, state[i], n, position, ctx);
        } else {
            project(l.z, n, w.z);
            project_f32(w.h, l.ab, w.ab, n, 2 * ValueHeads);
            mix(l, state[i], n);
        }
        prepare(w.mix, n, StateWidth);
        project(l.projection, n, w.temp);
        rms(w.x, w.temp, l.post, n, w.h);
        project_f32(w.h, l.router, w.scores, n, Experts + 1);
        experts(l, n);
    }
    if (last) {
        rms(w.x + (n - 1) * Width, nullptr, model.norm, 1, w.h);
        prepare(w.h, 1, Width);
        project(model.head, 1, w.logits);
    }
    position += n;
}

int Engine::predict(FILE* dump) {
    const auto* logits = w.logits;
    auto* indices = w.maxima;
    auto* dst = w.next;
    auto stage = [=](sycl::nd_item<1> it, bool finish) {
        int answer = Vocab;
        float score = -std::numeric_limits<float>::infinity();
        const int size = finish ? MaxGroups : Vocab;
        for (int i = int(it.get_global_linear_id()); i < size; i += int(it.get_global_range(0))) {
            const int id = finish ? indices[i] : i;
            if (id < Vocab && logits[id] > score) { answer = id; score = logits[id]; }
        }
        const auto group = it.get_group();
        const float best = sycl::reduce_over_group(group, score, sycl::maximum<float>());
        const int id = sycl::reduce_over_group(group, score == best ? answer : Vocab, sycl::minimum<int>());
        if (it.get_local_linear_id() == 0) (finish ? dst : indices)[it.get_group(0)] = id;
    };
    q.parallel_for(sycl::nd_range<1>(MaxGroups * 256, 256), [=](sycl::nd_item<1> it) { stage(it, false); });
    q.parallel_for(sycl::nd_range<1>(256, 256), [=](sycl::nd_item<1> it) { stage(it, true); });
    int token;
    q.memcpy(&token, dst, sizeof(token)).wait_and_throw();
    if (token >= Vocab) throw std::runtime_error("No valid logit");
    if (dump) {
        std::vector<float> row(Vocab);
        q.memcpy(row.data(), logits, row.size() * sizeof(float)).wait_and_throw();
        if (std::fwrite(row.data(), sizeof(float), row.size(), dump) != row.size())
            throw std::runtime_error("Cannot write logits");
    }
    return token;
}

void Engine::set_encoders(const std::string& image, const std::string& sound) {
    encoders = std::make_unique<Encoders>(q, image, sound);
}

int Engine::prefill(const std::vector<int32_t>& ids, FILE* dump, const std::string& media,
                    const std::string& dump_media) {
    if (ids.empty() || ids.size() > size_t(ctx)) throw std::invalid_argument("Invalid prompt length");
    for (int32_t t : ids)
        if (t < 0 || t >= Vocab) throw std::invalid_argument("Token outside vocabulary");
    Memory request(q);
    Media batch;
    if (media.empty()) {
        batch.positions.reserve(ids.size() + 1);
        for (int i = 0; i <= int(ids.size()); ++i) batch.positions.push_back({i, i, i});
    } else {
        if (!encoders) throw std::invalid_argument("No media encoder configured");
        batch = encoders->encode(media, ids, request);
        if (!dump_media.empty()) {
            std::ofstream file(dump_media, std::ios::binary);
            for (const auto& b : batch.embeddings) {
                std::vector<float> data(size_t(b.rows) * Width);
                q.memcpy(data.data(), b.data, data.size() * sizeof(float)).wait_and_throw();
                file.write(reinterpret_cast<char*>(data.data()), data.size() * sizeof(float));
            }
            file.close();
            if (!file) throw std::runtime_error("Failed to write encoder output");
        }
    }
    next_rope = batch.positions.back().t;
    reset();
    while (position < int(ids.size())) {
        int n = std::min(chunk, int(ids.size()) - position);
        // Keep the final partial panel separate, including the short-step
        // path for prompts ending with fewer than 64 rows.
        if (n > DenseRows) n -= n % DenseRows;
        forward(ids.data() + position, batch.positions.data() + position, n,
                position + n == int(ids.size()), &batch);
    }
    return predict(dump);
}

int Engine::step(int32_t token, FILE* dump) {
    if (token < 0 || token >= Vocab) throw std::invalid_argument("Token outside vocabulary");
    Position p{next_rope, next_rope, next_rope};
    ++next_rope;
    forward(&token, &p, 1, true);
    return predict(dump);
}
} // namespace strata::minicpmo
