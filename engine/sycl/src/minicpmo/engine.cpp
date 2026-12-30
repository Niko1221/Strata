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
    if (ctx < 2 || ctx > MaxContext || chunk < 1 || chunk > 32768 || chunk > ctx)
        throw std::invalid_argument("Expected 2..262144 context cells and 1..min(ctx,32768) chunk rows");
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
    // The queue is in-order. By the time the expert results are
    // produced, the attention or recurrent projections have been consumed.
    static_assert(Channels + 2 * StateWidth == Top * Width);
    w.parts = w.qkv = memory.alloc<float>(entries * Width);
    w.z = w.qkv + rows * Channels;
    w.mix = w.z + rows * StateWidth;
    w.temp = w.qkv;
    w.keys = values(KVHeads * Dim);
    w.values = values(KVHeads * Dim);
    w.ab = values(ValueHeads * 2);
    w.scores = values(Experts + 1);
    w.weights = values(Routes);
    // Attention has consumed these before shared gate/up. The last
    // expert down consumes w.hidden before the shared result is stored.
    static_assert(Hidden == KVHeads * Dim && Top * Hidden * sizeof(Half) == Width * sizeof(float));
    w.gate = w.keys;
    w.up = w.values;
    w.logits = memory.alloc<float>(Draft::MaxStep * Vocab);
    w.maxima = memory.alloc<int32_t>(Draft::MaxStep * MaxGroups);
    w.next = memory.alloc<int32_t>(Draft::MaxStep);
    w.input = memory.alloc<Half>(rows * StateWidth);
    w.hidden = memory.alloc<Half>(rows * Top * Hidden);
    w.shared = reinterpret_cast<float*>(w.hidden);
    w.activation = memory.alloc<uint8_t>(k::native_q8_1_bytes(StateWidth, std::min(chunk, Draft::MaxStep)));
    w.scratch = memory.alloc<uint8_t>(small * Routes * Hidden * 2 * sizeof(float));
    w.plan = memory.alloc<uint8_t>(PlanBytes);
    w.count = memory.alloc<int64_t>(1);
    q.fill(w.count, int64_t(0), 1);
    w.blobs = memory.alloc<unsigned long long>(small * Routes);
    w.groups = memory.alloc<int32_t>(2);
    w.tokens = memory.alloc<int32_t>(rows);
    w.positions = memory.alloc<Position>(rows);
    w.indices = memory.alloc<int32_t>(entries);
    w.slots = memory.alloc<int32_t>(entries);
    w.entry = memory.alloc<int32_t>(entries);
    w.starts = memory.alloc<int32_t>(entries + 1);
    const int splits = (ctx + KeyTile - 1) / KeyTile;
    const size_t step_size = size_t(std::min(chunk, 8)) * QHeads * splits * (Dim + 2);
    const size_t prob_size = size_t(std::min(chunk, AttnRows)) * (QHeads / KVHeads) * ((ctx + 31) & ~31);
    // Sorting starts after attention has finished with its partials.
    w.partial = memory.alloc<float>(std::max({step_size, prob_size + prob_size / 2, rows * Top * Width / 2}));
    w.sorted = reinterpret_cast<Half*>(w.partial);
    make_mixer();
    q.wait_and_throw();
    std::fprintf(stderr, "MiniCPM-o: %zu MiB allocated, %d GPU experts, FP16 KV, Xe2 GDN\n",
                 memory.bytes() >> 20, Layers * Experts);
}

template <bool Add, bool Pack>
static void rms_rows(sycl::queue& q, const float* src, const float* skip, const float* weight, int rows, float* out,
                     float* residual, Half* packed) {
    constexpr int lanes = 256;
    q.parallel_for(
        sycl::nd_range<1>{size_t(rows) * lanes, lanes}, [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
            const int base = int(it.get_group(0)) * Width + int(it.get_local_linear_id());
            float tmp[Width / lanes], scale[Width / lanes];
            float sum = 0;
#pragma unroll
            for (int i = 0; i < Width / lanes; ++i) {
                const int j = base + i * lanes;
                float f = src[j];
                if constexpr (Add) residual[j] = f = f + skip[j];
                tmp[i] = f;
                // In small verification batches, overlap the independent
                // scale loads with the squared norm and its reduction.
                if constexpr (!Pack) scale[i] = weight[j % Width];
                sum = sycl::fma(f, f, sum);
            }
            const float s =
                sycl::rsqrt(sycl::reduce_over_group(it.get_group(), sum, sycl::plus<float>()) / Width + Epsilon);
#pragma unroll
            for (int i = 0; i < Width / lanes; ++i) {
                const int j = base + i * lanes;
                const float val = tmp[i] * s * (Pack ? weight[j % Width] : scale[i]);
                out[j] = val;
                if constexpr (Pack) packed[j] = Half(val);
            }
        });
}

void Engine::rms(const float* src, const float* skip, const float* weight, int rows, float* out) {
    if (rows <= Draft::MaxStep) {
        if (skip)
            rms_rows<true, false>(q, src, skip, weight, rows, out, w.x, nullptr);
        else
            rms_rows<false, false>(q, src, nullptr, weight, rows, out, nullptr, nullptr);
    } else {
        if (skip)
            rms_rows<true, true>(q, src, skip, weight, rows, out, w.x, w.input);
        else
            rms_rows<false, true>(q, src, nullptr, weight, rows, out, nullptr, w.input);
    }
}

// Quantize one input once for all projections that share it. For prompt
// panels, retain the original GGUF codes and expand the dense weights once.
void Engine::prepare(const float* src, int n, int cols) {
    if (n <= 8) {
        // The native quantizer switches to ESIMD at 4,096 elements.
        // Match the one-row path at every verification width.
        if (cols == Width && n > 1)
            k::quantize_q8_1_rows(src, n, Width, w.activation, &q);
        else
            k::native_quantize_q8_1(src, w.activation, cols, n, &q);
    } else {
        auto* half = w.input;
        q.parallel_for(sycl::range<1>(size_t(n) * cols), [=](sycl::id<1> i) { half[i] = Half(src[i]); });
    }
}

void Engine::project(const Matrix& m, int n, float* out) {
    if (n > 8) {
        // Amortize oneMKL dispatch for the narrow KV/shared products
        // and the output projections. Keep the 512-wide panel under
        // the GEMM kernel switch at 4K and preserve the old tail shape.
        const int tile = m.out == Hidden ? 2048 : m.out == Width ? 8192 : DenseRows;
        for (int i = 0; i < n;) {
            const int count = n - i >= tile ? tile : std::min(n - i, DenseRows);
            blas::gemm(q, Op::trans, Op::nontrans, m.out, count, m.in, 1.f, m.panel, m.in, w.input + i * m.in, m.in,
                       0.f, out + i * m.out, m.out);
            i += count;
        }
    } else {
        dense_rows(q, m, w.activation, out, n);
    }
}

// Keep the recurrence coefficients and router in FP32.
void Engine::project_f32(const float* x, const float* weight, float* out, int n, int cols) {
    for (int i = 0; i < n; i += DenseRows) {
        blas::gemm(q, Op::trans, Op::nontrans, cols, std::min(n - i, DenseRows), Width, 1.f, weight, Width,
                   x + i * Width, Width, 0.f, out + i * cols, cols);
    }
}

void Engine::forward(const int32_t* ids, const Position* pos, int n, int output_rows, const Media* media) {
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
#ifdef STRATA_MINICPMO_TLA
    const bool grouped = n >= PanelRows;
#else
    constexpr bool grouped = false;
#endif
    for (int i = 0; i < Layers; ++i) {
        const auto& l = model.layers[i];
        if (!grouped || i == 0) rms(w.x, nullptr, l.pre, n, w.h);
        if (n <= 8) {
            prepare(w.h, n, Width);
            input_rows(q, l, w, n);
        } else {
            project(l.qkv, n, w.qkv);
            if (l.attention()) {
                project(l.k, n, w.keys);
                project(l.v, n, w.values);
            } else {
                project(l.z, n, w.z);
                project_f32(w.h, l.ab, w.ab, n, 2 * ValueHeads);
            }
        }
        if (l.attention()) {
            attention(q, w, l, state[i], n, position, cache_pitch(ctx));
        } else {
            mix(l, state[i], n);
        }
        if (!l.attention() || n <= 8) prepare(w.mix, n, StateWidth);
        project(l.projection, n, w.temp);
        rms(w.x, w.temp, l.post, n, w.h);
        experts(l, n, grouped && i + 1 < Layers ? model.layers[i + 1].pre : nullptr);
        if (use_draft) draft->tap(i, w.x, n, position);
    }
    if (output_rows) {
        rms(w.x + (n - output_rows) * Width, nullptr, model.norm, output_rows, w.h);
        prepare(w.h, output_rows, Width);
        project(model.head, output_rows, w.logits);
    }
    position += n;
}

int Engine::predict(FILE* dump) {
    int32_t token;
    select(&token, 1, dump);
    return token;
}

void Engine::select(int32_t* predictions, int rows, FILE* dump) {
    const auto* logits = w.logits;
    auto* indices = w.maxima;
    auto* dst = w.next;
    auto stage = [=](sycl::nd_item<2> it, bool finish) {
        const int row = int(it.get_global_id(0));
        const auto* values = logits + row * Vocab;
        int answer = Vocab;
        float score = -std::numeric_limits<float>::infinity();
        const int size = finish ? MaxGroups : Vocab;
        for (int i = int(it.get_global_id(1)); i < size; i += int(it.get_global_range(1))) {
            const int id = finish ? indices[row * MaxGroups + i] : i;
            if (id < Vocab && values[id] > score) {
                answer = id;
                score = values[id];
            }
        }
        const auto group = it.get_group();
        const float best = sycl::reduce_over_group(group, score, sycl::maximum<float>());
        const int id = sycl::reduce_over_group(group, score == best ? answer : Vocab, sycl::minimum<int>());
        if (it.get_local_linear_id() == 0) {
            if (finish)
                dst[row] = id;
            else
                indices[row * MaxGroups + it.get_group(1)] = id;
        }
    };
    q.parallel_for(sycl::nd_range<2>({size_t(rows), MaxGroups * 256}, {1, 256}),
                   [=](sycl::nd_item<2> it) { stage(it, false); });
    q.parallel_for(sycl::nd_range<2>({size_t(rows), 256}, {1, 256}), [=](sycl::nd_item<2> it) { stage(it, true); });
    q.memcpy(predictions, dst, sizeof(int32_t) * rows).wait_and_throw();
    for (int r = 0; r < rows; ++r)
        if (predictions[r] >= Vocab) throw std::runtime_error("No valid logit");
    if (dump) {
        std::vector<float> batch(size_t(rows) * Vocab);
        q.memcpy(batch.data(), logits, batch.size() * sizeof(float)).wait_and_throw();
        if (std::fwrite(batch.data(), sizeof(float), batch.size(), dump) != batch.size())
            throw std::runtime_error("Cannot write logits");
    }
}

void Engine::window(const int32_t* ids, int n, int32_t* predictions) {
    if (!use_draft || n < 1 || n > Draft::MaxStep)
        throw std::invalid_argument("Expected a 1..8 token verification window");
    Position pos[Draft::MaxStep];
    for (int i = 0; i < n; ++i) {
        if (ids[i] < 0 || ids[i] >= Vocab) throw std::invalid_argument("Token outside vocabulary");
        const int p = next_rope + i;
        pos[i] = {p, p, p};
    }
    forward(ids, pos, n, n);
    pending = n;
    next_rope += n;
    select(predictions, n, nullptr);
}

// Attention will overwrite rejected K/V cells. Recurrent layers keep
// the pending convolution and update rows in a ring until a later fold.
void Engine::rewind(int n) {
    if (n < 0 || n > pending) throw std::logic_error("Invalid rejection count");
    if (!n) return;
    pending -= n;
    position -= n;
    next_rope -= n;
    for (auto& s : state) {
        if (!s.mixer) continue;
        if (s.pos - s.base < n) throw std::logic_error("Committed a rejected mixer row");
        s.pos -= n;
    }
}

void Engine::set_draft(const std::string& path) {
    draft = std::make_unique<Draft>(q, model, path, ctx, chunk);
}

void Engine::commit_pending() {
    if (pending) draft->commit(position - pending, pending);
    pending = 0;
}

int Engine::propose(int token, int32_t* ids, int limit) {
    return draft->propose(token, ids, position, limit);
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
    pending = 0;
    use_draft = draft && !batch.has_audio;
    if (draft && batch.has_audio) std::fprintf(stderr, "MiniCPM-o: audio request uses target-only greedy decoding\n");
    if (use_draft) draft->prompt(int(ids.size()));
    while (position < int(ids.size())) {
        int n = std::min(chunk, int(ids.size()) - position);
        // Keep the final partial panel separate, including the short-step
        // path for prompts ending with fewer than 64 rows.
        if (n > DenseRows) n -= n % DenseRows;
        forward(ids.data() + position, batch.positions.data() + position, n,
                position + n == int(ids.size()), &batch);
        if (use_draft) draft->commit(position - n, n);
    }
    if (position >= LongKeys)
        for (auto& st : state)
            if (st.keys) prepare_keys(q, st, position, cache_pitch(ctx));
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
