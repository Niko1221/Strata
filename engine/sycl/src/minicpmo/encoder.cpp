#include "encoder.hpp"
#include <oneapi/mkl/blas.hpp>
#include <algorithm>
#include <cmath>
#include <limits>

namespace strata::minicpmo {
namespace {
using Trans = oneapi::mkl::transpose;
namespace blas = oneapi::mkl::blas::column_major;
enum class Activation { linear, gelu, tanh_gelu, relu };
constexpr int Heads = 16;
constexpr int BlockSize = 128;

// Scratch is per image tile or audio clip and independent of the layer
// count. No activation from one clip is visible to the next.
struct Run {
    sycl::queue& q;
    Memory arena;
    int d;
    float *x, *tmp, *normalized, *fc, *qkv, *context, *scores;
    Half *in, *packed, *prob;

    Run(sycl::queue& queue, const Tower& t, int n, int seq, int capacity = 0)
        : q(queue), arena(q), d(t.width) {
        const size_t tokens = size_t(n) * d;
        const size_t hidden = size_t(n) * t.intermediate;
        const size_t square = size_t(seq) * (capacity ? capacity : seq) * Heads;
        x = arena.alloc<float>(tokens);
        tmp = arena.alloc<float>(tokens);
        normalized = arena.alloc<float>(tokens);
        fc = arena.alloc<float>(hidden);
        qkv = arena.alloc<float>(tokens * 3);
        context = arena.alloc<float>(tokens);
        in = arena.alloc<Half>(hidden);
        packed = arena.alloc<Half>(tokens * 3);
        scores = arena.alloc<float>(square);
        prob = arena.alloc<Half>(square);
    }

    void norm(const Norm& l, const float* a, float* y, int n) {
        q.parallel_for(sycl::nd_range<1>(size_t(n) * BlockSize, BlockSize), [=](sycl::nd_item<1> it) {
            const auto group = it.get_group();
            const int first = int(it.get_group(0)) * l.width;
            const int lane = int(it.get_local_linear_id());
            float sum = 0;
            for (int j = lane; j < l.width; j += BlockSize) sum += a[first + j];
            const float mean = sycl::reduce_over_group(group, sum, sycl::plus<float>()) / l.width;
            sum = 0;
            for (int j = lane; j < l.width; j += BlockSize) {
                const float u = a[first + j] - mean;
                sum = sycl::fma(u, u, sum);
            }
            const float r = sycl::rsqrt(sycl::reduce_over_group(group, sum, sycl::plus<float>()) / l.width + l.eps);
            for (int j = lane; j < l.width; j += BlockSize)
                y[first + j] = (a[first + j] - mean) * r * l.w[j] + l.b[j];
        });
    }

    void linear(const Linear& l, const float* a, float* y, int n,
                Activation act = Activation::linear, const float* skip = nullptr) {
        Half* panel = in;
        if (a) q.parallel_for(sycl::range<1>(size_t(n) * l.in), [=](sycl::id<1> i) { panel[i] = Half(a[i]); });
        blas::gemm(q, Trans::trans, Trans::nontrans, l.out, n, l.in, 1.f, l.w, l.in, panel, l.in, 0.f, y, l.out);
        q.parallel_for(sycl::range<1>(size_t(n) * l.out), [=](sycl::id<1> i) {
            float f = y[i] + l.b[i[0] % l.out];
            if (act == Activation::tanh_gelu)
                f *= 0.5f * (1.f + sycl::tanh(0.7978845608028654f * f * (1.f + 0.044715f * f * f)));
            else if (act == Activation::gelu) f *= 0.5f * (1.f + sycl::erf(f * 0.7071067811865475f));
            else if (act == Activation::relu) f = sycl::fmax(f, 0.f);
            y[i] = f + (skip ? skip[i] : 0.f);
        });
    }

    // Q, K and V share one projection. The batch dimension then covers
    // independent (window, head) pairs. Audio can see its current second
    // and every earlier second at 50 encoder rows per second.
    void attention(const Block& layer, float* a, int n, int seq, bool audio,
                   Half* history = nullptr, int past = 0) {
        const int channels = d;
        const int hd = channels / Heads;
        const int sets = n / seq * Heads;
        const int stride = seq * hd;
        const int length = seq + past;
        const int kv_stride = history ? 1500 * hd : stride;
        const int square = seq * length;
        const int size = n * channels;
        norm(layer.attention, a, normalized, n);
        linear(layer.qkv, normalized, qkv, n);
        auto* src = qkv;
        auto* query = packed;
        auto* key = history ? history : query + size;
        auto* value = key + kv_stride * sets;
        auto offset = [=](int i) {
            const int t = i / channels, h = (i % channels) / hd;
            return ((t / seq * Heads + h) * seq + t % seq) * hd + i % hd;
        };
        q.parallel_for(sycl::range<1>(size), [=](sycl::id<1> i) {
            const int base = int(i[0]) / channels * (3 * channels) + int(i[0]) % channels;
            const int at = offset(int(i[0]));
            query[at] = Half(src[base]);
            const int dst = history ? at / stride * kv_stride + past * hd + at % stride : at;
            key[dst] = Half(src[base + channels]);
            value[dst] = Half(src[base + 2 * channels]);
        });
        blas::gemm_batch(q, Trans::trans, Trans::nontrans, length, seq, hd, 1.f / std::sqrt(float(hd)),
                         key, hd, kv_stride, query, hd, stride, 0.f, scores, length, square, sets);
        auto* score = scores;
        auto* probability = prob;
        q.parallel_for(sycl::nd_range<1>(size_t(sets) * seq * BlockSize, BlockSize), [=](sycl::nd_item<1> it) {
            const int r = int(it.get_group(0));
            const int end = audio && !history ? sycl::min(seq, (r % seq / 50 + 1) * 50) : length;
            const int lane = int(it.get_local_linear_id());
            const int base = r * length;
            float mx = -std::numeric_limits<float>::infinity();
            for (int i = lane; i < end; i += BlockSize) mx = sycl::fmax(mx, score[base + i]);
            mx = sycl::reduce_over_group(it.get_group(), mx, sycl::maximum<float>());
            float sum = 0;
            for (int i = lane; i < end; i += BlockSize) sum += sycl::exp(score[base + i] - mx);
            const float inv = 1.f / sycl::reduce_over_group(it.get_group(), sum, sycl::plus<float>());
            for (int i = lane; i < length; i += BlockSize)
                probability[base + i] = Half(i < end ? sycl::exp(score[base + i] - mx) * inv : 0.f);
        });
        blas::gemm_batch(q, Trans::nontrans, Trans::nontrans, hd, seq, length, 1.f, value, hd, kv_stride,
                         probability, length, square, 0.f, context, hd, stride, sets);
        auto* panel = in;
        auto* attended = context;
        q.parallel_for(sycl::range<1>(size), [=](sycl::id<1> i) { panel[i] = Half(attended[offset(int(i[0]))]); });
        // Project into a distinct buffer so the residual is still readable.
        linear(layer.output, nullptr, normalized, n, Activation::linear, a);
        q.memcpy(a, normalized, size_t(size) * sizeof(float));
    }

    void block(const Block& layer, int n, bool audio, Half* history = nullptr, int past = 0) {
        attention(layer, x, n, n, audio, history, past);
        norm(layer.mlp, x, normalized, n);
        linear(layer.up, normalized, fc, n, audio ? Activation::gelu : Activation::tanh_gelu);
        linear(layer.down, fc, tmp, n, Activation::linear, x);
        std::swap(x, tmp);
    }

    void windows(const float* input, float* output, int h, int w) {
        const int channels = d;
        q.parallel_for(sycl::range<1>(size_t(h) * w * channels), [=](sycl::id<1> idx) {
            const int i = int(idx[0]) / channels, row = i / w, col = i % w;
            const int j = (row / 2 * (w / 2) + col / 2) * 4 + row % 2 * 2 + col % 2;
            output[j * channels + idx[0] % channels] = input[idx];
        });
    }

    void picture(const Tower& t, float* data, int h, int w, float* out) {
        int n = h * w;
        const int channels = d;
        linear(t.stem, data, x, n);
        auto* y = x;
        const auto* table = t.patch_pos;
        q.parallel_for(sycl::range<1>(size_t(n) * d), [=](sycl::id<1> i) {
            const int pixel = int(i[0]) / channels;
            const int pos = (pixel / w * 70 / h) * 70 + (pixel % w * 70 / w);
            y[i] += float(table[pos * channels + i[0] % channels]);
        });
        for (int i = 0; i < int(t.layers.size()); ++i) {
            block(t.layers[i], n, false);
            if (i != 6) continue;
            // Local 2x2 attention, followed by a learned merge with a mean skip.
            windows(x, tmp, h, w);
            attention(t.merger, tmp, n, 4, false);
            n /= 4;
            h /= 2;
            w /= 2;
            auto* input = tmp;
            auto* mean = x;
            q.parallel_for(sycl::range<1>(size_t(n) * d), [=](sycl::id<1> i) {
                const auto* p = input + i[0] / channels * (4 * channels) + i[0] % channels;
                mean[i] = (p[0] + p[channels] + p[2 * channels] + p[3 * channels]) * 0.25f;
            });
            norm(t.merger.mlp, tmp, normalized, n);
            linear(t.merger.up, normalized, fc, n, Activation::tanh_gelu);
            linear(t.merger.down, fc, tmp, n, Activation::linear, x);
            std::swap(x, tmp);
        }
        norm(t.final, x, normalized, n);
        windows(normalized, tmp, h, w);
        norm(t.project_norm, tmp, normalized, n / 4);
        linear(t.project, normalized, fc, n / 4, Activation::gelu);
        linear(t.project_out, fc, out, n / 4);
    }

    void speech(const Tower& t, float* data, int frames, float* out, Half* history = nullptr, int past = 0) {
        const int channels = d;
        const int n = history ? 50 : (frames + 1) / 2;
        // Strip redundant rows in the second convolution, after its input
        // windows have seen the two mel frames on either side of the unit.
        const int left = history && frames == 104 ? 2 : 0;
        auto conv = [&](Linear l, const float* src, float* dst, int stride) {
            const int count = stride == 1 ? frames : n;
            auto* panel = in;
            q.parallel_for(sycl::range<1>(size_t(count) * l.in), [=](sycl::id<1> i) {
                const int time = int(i[0]) / l.in * stride + int(i[0]) % 3 - 1 + (stride == 2 ? left : 0);
                const int col = int(i[0]) % l.in / 3;
                panel[i] = Half(time < 0 || time >= frames ? 0.f : src[time * (l.in / 3) + col]);
            });
            linear(l, nullptr, dst, count, Activation::gelu);
        };
        conv(t.stem, data, tmp, 1);
        conv(t.conv, tmp, x, 2);
        auto* a = x;
        const auto* positions = t.audio_pos + past * channels;
        q.parallel_for(sycl::range<1>(size_t(n) * channels), [=](sycl::id<1> i) { a[i] += positions[i]; });
        for (const auto& l : t.layers) {
            block(l, n, true, history, past);
            if (history) history += 2 * 1500 * channels;
        }
        norm(t.final, x, normalized, n);
        linear(t.project, normalized, fc, n, Activation::relu);
        // ceil(frames/2) * 2048 can be larger than frames * 1024. The
        // final attention is complete, so reuse its larger QKV allocation.
        linear(t.project_out, fc, qkv, n);
        auto* projected = qkv;
        q.parallel_for(sycl::range<1>(size_t(n / 5) * Width), [=](sycl::id<1> i) {
            const int start = int(i[0]) / Width * 5 * Width + int(i[0]) % Width;
            float sum = 0;
#pragma unroll
            for (int j = 0; j < 5; ++j) sum += projected[start + j * Width];
            out[i] = sum * 0.2f;
        });
    }
};
} // namespace

struct AudioStream::Impl {
    sycl::queue& q;
    Tower tower;
    Run run;
    Half* history;
    float* mel;
    int past = 0;
    bool first = true;
    Impl(sycl::queue& queue, const std::string& path)
        : q(queue), tower(&q, path, false), run(q, tower, 104, 50, 1500),
          history(run.arena.alloc<Half>(tower.layers.size() * 2 * 1500 * tower.width)),
          mel(run.arena.alloc<float>(104 * 80)) {}
};

AudioStream::AudioStream(sycl::queue& q, const std::string& path) : impl(std::make_unique<Impl>(q, path)) {}
AudioStream::~AudioStream() = default;
void AudioStream::reset() {
    impl->past = 0;
    impl->first = true;
}
void AudioStream::reference(const float* mel, int frames, float* output) {
    // Offline system audio must not advance the streaming microphone.
    impl->tower.encode(impl->q, mel, frames, 80, output);
}
int AudioStream::append(const float* mel, int frames, float* output) {
    auto& s = *impl;
    if (frames != (s.first ? 102 : 104)) throw std::invalid_argument("Wrong streaming mel frame count");
    // The reference checks the pre-crop convolution length against the
    // learned position table. Reset the Whisper cache, not the LLM or STFT.
    if (s.past + (frames + 1) / 2 >= 1500) s.past = 0;
    s.q.memcpy(s.mel, mel, size_t(frames) * 80 * sizeof(float));
    s.run.speech(s.tower, s.mel, frames, output, s.history, s.past);
    s.first = false;
    return s.past += 50;
}

void Tower::encode(sycl::queue& q, const float* data, int h, int w, float* target) const {
    const int rows = image ? h * w : h;
    const int seq = image ? rows : (rows + 1) / 2;
    Run step(q, *this, rows, seq);
    const size_t elements = size_t(rows) * (image ? 588 : 80);
    auto* x = step.arena.alloc<float>(elements);
    q.memcpy(x, data, elements * sizeof(float));
    if (image) step.picture(*this, x, h, w, target);
    else step.speech(*this, x, h, target);
    q.wait_and_throw();
}
} // namespace strata::minicpmo
