// Stream the causal HiFT decoder. The input and output spectra have
// nine bins per component. One frame advances the 24 kHz clock by 480
// samples, or 120 columns at the pitch transform's four-sample hop.
#include "flow.hpp"
#include "model.hpp"
#include "strata/artifact/gguf_reader.hpp"

#include <oneapi/mkl/blas.hpp>
#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <random>
#include <iostream>

namespace strata::minicpmo {
namespace {
using Op = oneapi::mkl::transpose;
constexpr int Bins = 80, Spec = 18;
constexpr int MaxFrames = 64 + 7; // Maximum flow panel and carried decoder input.
constexpr int Columns = 120 * MaxFrames + 1;
constexpr int Packed = MaxFrames * 40 * 11 * 256;
constexpr int Buffer = Columns * 64;

struct Conv {
    int in, out, taps, dilation, stride, past;
    const float *w, *bias, *alpha;
    float* history;
};

struct Residual {
    Conv pair[3][2];
};

struct Level {
    Conv up, source;
    Residual pitch, branches[3];
};

void check(bool ok, const std::string& why) {
    if (!ok) throw std::runtime_error("MiniCPM-o vocoder: " + why);
}

void project(sycl::queue& q, Conv layer, const float* rows, float* result, int count, const float* residual) {
    const int k = layer.taps * layer.in, out = layer.out;
    oneapi::mkl::blas::column_major::gemm(q, Op::trans, Op::nontrans, out, count, k, 1.f, layer.w, k,
                                          rows, k, 0.f, result, out);
    const auto* b = layer.bias;
    q.parallel_for(sycl::range<1>(count * out), [=](sycl::id<1> i) {
        result[i] += b[i[0] % out];
        if (residual) result[i] += residual[i];
    });
}
} // namespace

struct Vocoder::Network {
    sycl::queue& q;
    Memory memory;
    Conv pre, post;
    Conv pitch_net[5], frequency;
    std::array<float, 9> harmonics;
    float excitation_bias;
    std::array<double, 9> phase{};
    std::mt19937 random{901};
    std::vector<float> pending, excitation, last;
    // A 16-point real transform has only nine independent coefficients.
    float hann[16], cosine[16][9], sine[16][9];
    Level stages[3];
    float *mel, *pitch, *input, *windows, *base, *up, *source, *part, *middle, *extra, *sum;

    Network(sycl::queue& queue, const std::string& path) : q(queue), memory(q) {
        const auto dir = std::filesystem::path(path).parent_path().parent_path() / "token2wav-gguf";
        auto file = GgufModel::open((dir / "causal_hift.gguf").string());
        const auto* arch = file.meta().get("general.architecture");
        check(arch && arch->s == "causal_hift", "expected a causal HiFT model");
        auto alloc = [&](int n) { return memory.alloc<float>(n); };
        auto load = [&](const std::string& name, std::vector<uint64_t> dims, float* dst = nullptr) {
            size_t shard;
            const auto* t = file.find(name, &shard);
            check(t && t->type == 0 && t->shape == dims && file.in_bounds(*t, shard), "bad tensor " + name);
            auto size = tensor_payload_bytes(*t);
            if (!dst) dst = alloc(int(size / sizeof(float)));
            q.memcpy(dst, file.shard(shard).tensor_data(*t), size);
            return dst;
        };
        windows = alloc(Packed);
        auto layer = [&](const std::string& name, int in, int out, int taps, int stride = 1, int dilation = 1,
                         const std::string& nonlinearity = "") {
            int length = taps * in * out;
            check(length <= Packed, "oversized filter");
            auto* raw = load(name + ".weight", {uint64_t(taps), uint64_t(in), uint64_t(out)}, windows);
            auto* w = alloc(length);
            // The model stores time between channels. Pack each filter once
            // in time-major order so each tap reads adjacent channels.
            q.parallel_for(sycl::range<1>(length), [=](sycl::id<1> ix) {
                int i = int(ix[0]), k = i % taps, c = i / taps;
                w[((c / in) * taps + k) * in + c % in] = raw[i];
            });
            int past = stride == 1 ? (taps - 1) * dilation : stride;
            return Conv{in, out, taps, dilation, stride, past, w, load(name + ".bias", {uint64_t(out)}),
                        nonlinearity.empty() ? nullptr : load(nonlinearity + ".alpha", {uint64_t(in)}),
                        past ? alloc(past * in) : nullptr};
        };
        auto block = [&](const std::string& name, Residual& b, int d, int taps) {
            for (int i = 0; i < 3; ++i) {
                for (int k = 0; k < 2; ++k) {
                    auto suffix = std::to_string(k + 1) + "." + std::to_string(i);
                    b.pair[i][k] = layer(name + ".convs" + suffix, d, d, taps, 1, k ? 1 : 2 * i + 1,
                                         name + ".activations" + suffix);
                }
            }
        };
        try {
            for (int i = 0; i < 5; ++i)
                pitch_net[i] = layer("f0_predictor.condnet." + std::to_string(i * 2),
                                     i ? 512 : Bins, 512, i ? 3 : 4);
            frequency = {512, 1, 1, 1, 1, 0, load("f0_predictor.classifier.weight", {512, 1}),
                         load("f0_predictor.classifier.bias", {1}), nullptr, nullptr};
            q.memcpy(harmonics.data(), load("m_source.l_linear.weight", {9, 1}), sizeof(harmonics));
            q.memcpy(&excitation_bias, load("m_source.l_linear.bias", {1}), sizeof(float));
            pre = layer("conv_pre", Bins, 512, 5);
            for (int i = 0; i < 3; ++i) {
                const int d = 256 >> i, stride = i == 0 ? 15 : i == 1 ? 3 : 1;
                Level& s = stages[i];
                std::string index = std::to_string(i);
                s.up = layer("ups." + index, d * 2, d, i == 0 ? 16 : i == 1 ? 11 : 7);
                s.source = layer("source_downs." + index, Spec, d, stride == 1 ? 1 : 2 * stride, stride);
                block("source_resblocks." + index, s.pitch, d, i == 2 ? 11 : 7);
                for (int j = 0; j < 3; ++j)
                    block("resblocks." + std::to_string(3 * i + j), s.branches[j], d, 3 + j * 4);
            }
            post = layer("conv_post", 64, Spec, 7);
            q.wait_and_throw();
        } catch (...) {
            q.wait();
            throw;
        }
        for (int i = 0; i < 16; ++i) {
            const double t = i * 6.283185307179586 / 16;
            hann[i] = float(.5 - .5 * std::cos(t));
            for (int k = 0; k <= 8; ++k) {
                cosine[i][k] = float(std::cos(k * t));
                sine[i][k] = float(std::sin(k * t));
            }
        }
        mel = alloc((MaxFrames + 4) * Bins);
        pitch = alloc(Columns * Spec);
        input = alloc(Columns * 128 + 50 * 256);
        base = alloc(Buffer);
        up = alloc(Buffer);
        source = alloc(Buffer);
        part = alloc(Buffer);
        middle = alloc(Buffer);
        extra = alloc(Buffer);
        sum = alloc(Buffer);
        std::fprintf(stderr, "MiniCPM-o waveform: %zu MiB\n", memory.bytes() >> 20);
    }

    void apply(Conv l, const float* x, float* y, int count, bool first, int repeat = 1,
               float slope = 0.f, const float* skip = nullptr) {
        int past = l.past - (first && l.stride > 1 ? 1 : 0);
        int used = (count - 1) * l.stride + (l.taps - 1) * l.dilation + 1;
        int length = count * l.stride + l.past, width = l.in * l.taps;
        check(used <= length && length * l.in <= Columns * 128 + 50 * 256 &&
              count * width <= Packed && count * l.out <= Buffer, "oversized activation");
        auto *z = input, *panel = windows;
        // Store the nonlinear activation once. Each output uses several taps.
        q.parallel_for(sycl::range<1>(length * l.in), [=](sycl::id<1> ix) {
            int i = int(ix[0]), t = i / l.in - past, c = i % l.in;
            if (t < 0) {
                z[i] = first ? 0.f : l.history[i];
                return;
            }
            float f = x[t / repeat * l.in + c];
            if (l.alpha) {
                float a = l.alpha[c], v = sycl::sin(a * f);
                f += v * v / (a + 1.e-9f);
            } else if (slope && f < 0) f *= slope;
            z[i] = f;
        });
        q.parallel_for(sycl::range<2>(count, width), [=](sycl::id<2> ix) {
            int t = int(ix[0]), j = int(ix[1]), i = t * width + j;
            panel[i] = z[(t * l.stride + j / l.in * l.dilation) * l.in + j % l.in];
            if (i < l.past * l.in) l.history[i] = z[count * l.stride * l.in + i];
        });
        // For a tiny final unit the receptive field can exceed the panel.
        if (count * width < l.past * l.in)
            q.memcpy(l.history, z + count * l.stride * l.in, l.past * l.in * sizeof(float));
        project(q, l, windows, y, count, skip);
    }

    // Rotate two equally sized workspaces. No copy back after the third
    // residual pair, and the next branch can reuse the previous input.
    void residual(const Residual& b, float*& signal, int count, bool first) {
        for (const auto& pair : b.pair) {
            apply(pair[0], signal, middle, count, first);
            apply(pair[1], middle, extra, count, first, 1, 0.f, signal);
            std::swap(signal, extra);
        }
    }

    void excite(const std::vector<float>& frames, int count, bool first) {
        // Four mel frames look ahead in the waveform network. The pitch
        // model consumes the remaining frames with three-frame lookahead.
        const int offset = first ? 0 : 4;
        const int length = count - offset;
        check(length > 0 && frames.size() >= size_t(count + 3) * Bins, "short pitch input");
        q.memcpy(mel, frames.data() + offset * Bins, (length + 3) * Bins * sizeof(float));
        auto* panel = windows;
        const auto* values = mel;
        q.parallel_for(sycl::range<2>(length, 4 * Bins), [=](sycl::id<2> i) {
            panel[i[0] * 4 * Bins + i[1]] = values[i[0] * Bins + i[1]];
        });
        project(q, pitch_net[0], panel, base, length, nullptr);
        for (int j = 0; j < 5; ++j) {
            auto* y = base;
            q.parallel_for(sycl::range<1>(length * 512), [=](sycl::id<1> i) {
                if (y[i] < 0) y[i] = sycl::expm1(y[i]);
            });
            if (j != 4) {
                apply(pitch_net[j + 1], base, up, length, first);
                std::swap(base, up);
            }
        }
        project(q, frequency, base, up, length, nullptr);
        std::vector<float> f0(length);
        q.memcpy(f0.data(), up, length * sizeof(float)).wait_and_throw();
        std::normal_distribution<float> noise;
        for (auto value : f0) {
            const float hz = std::abs(value);
            const bool voiced = hz > 10;
            float mix = excitation_bias;
            for (int k = 0; k < 9; ++k) {
                phase[k] = std::fmod(phase[k] + double(hz * (k + 1) / 24000.f) * 480, 1.);
                if (voiced) mix += .1f * harmonics[k] * float(std::sin(6.283185307179586 * phase[k]));
            }
            for (int j = 0; j < 480; ++j) {
                float z = 0;
                for (float w : harmonics) z += w * noise(random);
                excitation.push_back(std::tanh(mix + (voiced ? .003f : .1f / 3) * z));
            }
        }
    }

    std::vector<float> spectrum(int cols, bool first, bool final) {
        const int length = int(excitation.size());
        const int start = first ? 8 : 0;
        check(length > 8 && cols * 4 + 12 <= length + start + (final ? 8 : 0), "short excitation");
        std::vector<float> result(cols * Spec);
        for (int c = 0; c < cols; ++c) {
            float* y = result.data() + c * Spec;
            for (int i = 0; i < 16; ++i) {
                const int t = std::abs(c * 4 + i - start);
                const float f = excitation[t < length ? t : 2 * length - 2 - t] * hann[i];
                for (int k = 0; k < 9; ++k) {
                    y[k] += f * cosine[i][k];
                    y[k + 9] -= f * sine[i][k];
                }
            }
        }
        excitation.erase(excitation.begin(), excitation.begin() + (cols * 4 - start));
        return result;
    }

    std::vector<float> synthesize(const float* spectra, int count, bool first, bool final) {
        // Center the Hann windows. Four overlap in the interior and fewer
        // at the boundaries of the first and final panels.
        const int retained = int(last.size()) / Spec;
        const int begin = first ? 0 : (retained - 1) * 4 - 480;
        const int stop = (retained + count - 1) * 4 - (final ? 0 : 480);
        check(begin >= 0 && stop >= begin, "invalid synthesis overlap");
        std::vector<float> pcm((first && !final ? 8 * 480 : 0) + stop - begin);
        auto* dst = pcm.data() + pcm.size() - (stop - begin);
        for (int frame = 0; frame < retained + count; ++frame) {
            const float* row = frame < retained ? last.data() + frame * Spec : spectra + (frame - retained) * Spec;
            float re[9], im[9];
            for (int k = 0; k < 9; ++k) {
                const float mag = std::min(100.f, std::exp(row[k])) * (k == 0 || k == 8 ? 1.f : 2.f);
                const float angle = std::sin(row[k + 9]);
                re[k] = mag * std::cos(angle);
                im[k] = mag * std::sin(angle);
            }
            for (int i = 0; i < 16; ++i) {
                const int t = frame * 4 - 8 + i;
                if (t < begin || t >= stop) continue;
                float value = 0;
                for (int k = 0; k < 9; ++k) value += re[k] * cosine[i][k] - im[k] * sine[i][k];
                dst[t - begin] += value * (hann[i] / 16.f);
            }
        }
        for (int t = begin; t < stop; ++t) {
            float& v = dst[t - begin];
            float envelope = 0;
            for (int i = t % 4; i < 16; i += 4) {
                const int frame = (t + 8 - i) / 4;
                if (frame >= 0 && frame < retained + count) envelope += hann[i] * hann[i];
            }
            v /= envelope;
            check(std::isfinite(v), "non-finite waveform");
            v = std::clamp(v, -.99f, .99f);
        }
        last.assign(spectra + std::max(0, count - 124) * Spec, spectra + count * Spec);
        return pcm;
    }

    std::vector<float> generate(const std::vector<float>& data, bool first, bool final) {
        if (first) {
            phase.fill(0);
            random.seed(901);
            pending.clear();
            excitation.clear();
            last.clear();
        }
        pending.insert(pending.end(), data.begin(), data.end());
        const int total = int(pending.size()) / Bins;
        check(total <= MaxFrames && total * Bins == int(pending.size()), "invalid waveform panel");
        if (!final && total <= 8) return {};
        first = last.empty();
        int n = total - (final ? 0 : 7);
        if (final) pending.resize((total + 4) * Bins);
        excite(pending, total - (final ? 0 : 3), first);
        const int columns = n * 120 + int(first);
        auto transform = spectrum(columns, first, final);
        q.memcpy(mel, pending.data(), (n + 4) * Bins * sizeof(float));
        q.memcpy(pitch, transform.data(), transform.size() * sizeof(float)).wait_and_throw();
        pending.erase(pending.begin(), pending.begin() + n * Bins);
        float* panel = windows;
        const float* frames = mel;
        q.parallel_for(sycl::range<2>(n, 5 * Bins), [=](sycl::id<2> i) {
            panel[i[0] * 5 * Bins + i[1]] = frames[i[0] * Bins + i[1]];
        });
        project(q, pre, windows, base, n, nullptr);
        for (int i = 0; i < 3; ++i) {
            const auto& s = stages[i];
            const int scale = i == 0 ? 8 : i == 1 ? 5 : 3;
            n *= scale;
            apply(s.up, base, up, n, first, scale, .1f);
            const bool reflect = first && i == 2;
            n += int(reflect);
            apply(s.source, pitch, source, n, first);
            residual(s.pitch, source, n, first);
            const int d = s.up.out;
            auto *a = up, *b = source, *dst = base;
            q.parallel_for(sycl::range<1>(n * d), [=](sycl::id<1> ix) {
                const int j = int(ix[0]), pos = reflect ? (j < d ? j + d : j - d) : j;
                dst[j] = a[pos] + b[j];
            });
            for (int j = 0; j < 3; ++j) {
                q.memcpy(part, base, size_t(n) * d * sizeof(float));
                residual(s.branches[j], part, n, first);
                float *r = part, *total = sum;
                q.parallel_for(sycl::range<1>(n * d), [=](sycl::id<1> ix) {
                    float f = (j ? total[ix] : 0.f) + r[ix];
                    if (j == 2) dst[ix] = f / 3.f;
                    else total[ix] = f;
                });
            }
        }
        apply(post, base, up, columns, first, 1, .01f);
        q.memcpy(transform.data(), up, transform.size() * sizeof(float)).wait_and_throw();
        return synthesize(transform.data(), columns, first, final);
    }
};

Vocoder::Vocoder(sycl::queue& q, const std::string& path) : net(std::make_unique<Network>(q, path)) {}
Vocoder::~Vocoder() = default;
std::vector<float> Vocoder::generate(const std::vector<float>& mel, bool first, bool final) {
    return net->generate(mel, first, final);
}

} // namespace strata::minicpmo
