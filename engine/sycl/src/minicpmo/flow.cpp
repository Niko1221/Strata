// The published Token2wav estimator uses a five-step flow, evaluated with
// and without the speech condition. Keep both lanes in each FP32 GEMM.
#include "flow.hpp"
#include "model.hpp"
#include "strata/artifact/gguf_reader.hpp"

#include <oneapi/mkl/blas.hpp>
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <random>
#include <iostream>
#include <limits>

namespace strata::minicpmo {
namespace {
namespace blas = oneapi::mkl::blas::column_major;
using Op = oneapi::mkl::transpose;
constexpr int D = 512, Heads = 8, HD = 64, Bins = 80, Depth = 16, Steps = 5;
constexpr int Lanes = 2, Banks = Steps * Depth, Groups = Lanes * Heads;
constexpr int Prefix = 302, History = Prefix + 100, Frames = 64;
constexpr int Conditions = Banks * 9 * D, Final = Steps * 2 * D;

struct Affine {
    const float *w, *b;
};
struct FlowLayer {
    Affine qkv, q_norm, k_norm, out, conv1, middle, conv2, up, down;
};

void ensure(bool ok, const std::string& message) {
    if (!ok) throw std::runtime_error("MiniCPM-o flow: " + message);
}

std::vector<float> read_values(size_t n) {
    std::vector<float> x(n);
    ensure(bool(std::cin.read(reinterpret_cast<char*>(x.data()), n * sizeof(float))), "incomplete condition");
    return x;
}

void project(sycl::queue& q, const float* src, const float* weights, float* dst, int n, int k, int out) {
    blas::gemm(q, Op::trans, Op::nontrans, out, n, k, 1.f, weights, k, src, k, 0.f, dst, out);
}

// The residual branch may have an adaptive gate and the next layer norm
// can either have fixed weights or a per-step scale offset and shift.
enum class Norm { Adaptive, Conv, Encoder, Embedding, Output };

void normalize(sycl::queue& q, float* x, float* out, int rows, const float* scale, const float* shift,
               const float* branch = nullptr, const float* bias = nullptr, const float* gate = nullptr,
               Norm kind = Norm::Adaptive) {
    const bool mish = kind == Norm::Conv;
    const float eps = kind == Norm::Adaptive ? 1.e-6f : kind == Norm::Encoder ? 1.e-12f : 1.e-5f;
    q.parallel_for(sycl::nd_range<1>(size_t(rows) * 128, 128), [=](sycl::nd_item<1> it) {
        const int lane = int(it.get_local_linear_id()), base = int(it.get_group(0)) * D;
        const auto group = it.get_group();
        float v[4], sum = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int col = lane + j * 128, i = base + col;
            float f = x[i];
            if (branch) {
                f += (branch[i] + bias[col]) * (gate ? gate[col] : 1.f);
                x[i] = f;
            } else if (bias) f += bias[col];
            v[j] = f;
            sum += f;
        }
        const float mean = sycl::reduce_over_group(group, sum, sycl::plus<float>()) / D;
        sum = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            v[j] -= mean;
            sum += v[j] * v[j];
        }
        const float inv = sycl::rsqrt(sycl::reduce_over_group(group, sum, sycl::plus<float>()) / D
                                     + eps);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int col = lane + j * 128;
            const float f = v[j] * inv * (scale[col] + (kind == Norm::Adaptive ? 1.f : 0.f)) + shift[col];
            out[base + col] = mish ? f * sycl::tanh(sycl::log1p(sycl::exp(f))) :
                               kind == Norm::Embedding ? f * sycl::sqrt(float(D)) : f;
        }
    });
}

void convolve(sycl::queue& q, const float* x, float* rows, float* result, float* history, int n,
              const float* weights) {
    // Each lane prepends its two previous rows. Pack the three overlapping
    // rows before updating the state, even on the last, shorter unit.
    q.parallel_for(sycl::range<1>(Lanes * n * 3 * D), [=](sycl::id<1> ix) {
        const int i = int(ix[0]), b = i / (n * 3 * D), j = i / D;
        const int t = (j / 3) % n + j % 3 - 2;
        rows[i] = t < 0 ? history[(2 * b + t + 2) * 2 * D + i % D] : x[(b * n + t) * D + i % D];
    });
    q.parallel_for(sycl::range<1>(Lanes * 2 * D), [=](sycl::id<1> ix) {
        const int i = int(ix[0]), j = i / D;
        history[j * 2 * D + i % D] = x[((j / 2 + 1) * n - 2 + j % 2) * D + i % D];
    });
    project(q, rows, weights, result, Lanes * n, 3 * D, D);
}

void softmax(sycl::queue& q, float* scores, int groups, int n, int length, const float* relative = nullptr) {
    q.parallel_for(sycl::nd_range<1>(size_t(groups * n) * 128, 128), [=](sycl::nd_item<1> it) {
        int lane = int(it.get_local_linear_id());
        auto* row = scores + it.get_group(0) * length;
        float mx = -std::numeric_limits<float>::infinity(), sum = 0;
        // Query i uses the diagonal band [n - 1 - i, n - 1 - i + length).
        const int r = int(it.get_group(0));
        const int start = r * (length + n - 1) + n - 1 - r % n;
        for (int i = lane; i < length; i += 128) {
            if (relative) row[i] = (row[i] + relative[start + i]) * .125f;
            mx = sycl::fmax(mx, row[i]);
        }
        mx = sycl::reduce_over_group(it.get_group(), mx, sycl::maximum<float>());
        for (int i = lane; i < length; i += 128) {
            row[i] = sycl::exp(row[i] - mx);
            sum += row[i];
        }
        sum = sycl::reduce_over_group(it.get_group(), sum, sycl::plus<float>());
        for (int i = lane; i < length; i += 128) row[i] /= sum;
    });
}

void attend(sycl::queue& q, const FlowLayer& l, const float* x, int n, int past, int prefix, const float* history,
            float* next, float* query, float* keys, float* scores, float* temp, float* merged) {
    const int length = past + n, keep = std::min(length, prefix + 100);
    const Affine qn = l.q_norm, kn = l.k_norm;
    const auto* bias = l.qkv.b;
    q.parallel_for(sycl::nd_range<1>(Groups * n * HD, HD), [=](sycl::nd_item<1> it) {
        const int i = int(it.get_global_linear_id()), col = i % HD;
        const int r = i / HD, g = r / n, j = (g % Heads) * HD + col;
        const int at = ((g / Heads) * n + r % n) * 3 * D + j;
        const auto group = it.get_group();
        auto normalize_head = [=](float v, Affine w) {
            v -= sycl::reduce_over_group(group, v, sycl::plus<float>()) / HD;
            const float var = sycl::reduce_over_group(group, v * v, sycl::plus<float>()) / HD;
            return v * sycl::rsqrt(var + 1.e-5f) * w.w[col] + w.b[col];
        };
        const int dest = (g * length + r % n) * 2 * HD + col;
        query[i] = normalize_head(x[at] + bias[j], qn);
        keys[dest] = normalize_head(x[at + D] + bias[j + D], kn);
        keys[dest + HD] = x[at + 2 * D] + bias[j + 2 * D];
    });
    // The estimator prepends new rows, unlike the conformer. Collect the
    // full K/V before trimming. History and next may point at the same bank.
    if (past) q.parallel_for(sycl::range<1>(Groups * past * 2 * HD), [=](sycl::id<1> ix) {
        int i = int(ix[0]), g = i / (past * 2 * HD);
        keys[i + (g + 1) * n * 2 * HD] = history[i];
    });
    q.parallel_for(sycl::range<1>(Groups * keep * 2 * HD), [=](sycl::id<1> ix) {
        int i = int(ix[0]), t = i / (2 * HD);
        next[i] = keys[i + (t / keep + (t % keep >= prefix)) * (length - keep) * 2 * HD];
    });
    blas::gemm_batch(q, Op::trans, Op::nontrans, length, n, HD, .125f,
                     keys, 2 * HD, length * 2 * HD, query, HD, n * HD, 0.f, scores, length, length * n, Groups);
    softmax(q, scores, Groups, n, length);
    blas::gemm_batch(q, Op::nontrans, Op::nontrans, HD, n, length, 1.f,
                     keys + HD, 2 * HD, length * 2 * HD, scores, length, length * n, 0.f, temp, HD, n * HD, Groups);
    q.parallel_for(sycl::range<1>(Groups * n * HD), [=](sycl::id<1> ix) {
        int i = int(ix[0]), g = i / (n * HD);
        merged[(g / Heads * n + i / HD % n) * D + (g % Heads) * HD + i % HD] = temp[i];
    });
}

// Relative attention in the two upsampling stages. Keep each voice prefix
// and the most recent 50 / 100 speech rows when the rolling history fills.
constexpr int LowerLayers = 6, EncLayers = 10, MaxKeys = History + Frames;
constexpr int MaxRelative = MaxKeys + Prefix - 1;
const float* host_weight(const GgufModel& f, const std::string& name, const std::vector<uint64_t>& shape) {
    size_t shard;
    const auto* t = f.find(name, &shard);
    ensure(t && t->type == 0 && t->shape == shape && f.in_bounds(*t, shard), "bad tensor " + name);
    return reinterpret_cast<const float*>(f.shard(shard).tensor_data(*t));
}

// Evaluate the five time embeddings once during load. The modulation
// weights can stay in the file instead of taking up device memory.
std::vector<float> timestep(const GgufModel& model, std::array<float, Steps>& dt) {
    std::vector<float> table(Conditions + Final);
    float time[Steps * D]{}, hidden[Steps * D];
    auto linear = [&](const std::string& name, int in, int out, const float* src, float* dst, bool silu) {
        const auto* w = host_weight(model, name + ".weight", {uint64_t(in), uint64_t(out)});
        const auto* b = host_weight(model, name + ".bias", {uint64_t(out)});
        for (int j = 0; j < out; ++j) {
            for (int t = 0; t < Steps; ++t) {
                float v = 0;
                for (int k = 0; k < in; ++k) v += w[j * in + k] * src[t * in + k];
                v += b[j];
                dst[t * out + j] = silu ? v / (1 + std::exp(-v)) : v;
            }
        }
    };
    float previous = 0;
    for (int j = 0; j < Steps; ++j) {
        for (int k = 0; k < 128; ++k) {
            const float angle = 1000.f * previous * std::pow(10000.f, -k / 128.f);
            time[j * 256 + k] = std::cos(angle);
            time[j * 256 + k + 128] = std::sin(angle);
        }
        const float next = 1.f - std::cos(1.57079632679f * (j + 1) / Steps);
        dt[j] = next - previous;
        previous = next;
    }
    linear("estimator.t_embedder.mlp.0", 256, D, time, hidden, true);
    linear("estimator.t_embedder.mlp.2", D, D, hidden, time, true);
    for (int i = 0; i < Depth; ++i)
        linear("estimator.blocks." + std::to_string(i) + ".adaLN_modulation.1", D, 9 * D, time,
               table.data() + i * Steps * 9 * D, false);
    linear("estimator.final_layer.adaLN_modulation.1", D, 2 * D, time, table.data() + Conditions, false);
    return table;
}

struct SpeechBlock {
    Affine pre, qkv, out, post, up, down;
    float *bias_u, *bias_v, *relative, *memory;
};

struct SpeechEncoder {
    SpeechBlock block[EncLayers]{};
    float *prompt, *bias, *embeddings, *initial, *window;
    Affine embed[2], norm[2], conv[3], output, projection, speaker;
    int recent[2]{};
    int lower = 0, prefix = Prefix;

    template<class Read, class Alloc>
    void init(sycl::queue& q, const std::filesystem::path& dir, Read read, Alloc alloc) {
        auto net = GgufModel::open((dir / "encoder.gguf").string());
        auto voice = GgufModel::open((dir / "prompt_cache.gguf").string());
        auto extra = GgufModel::open((dir / "flow_extra.gguf").string());
        std::vector<float> table(MaxRelative * D);
        for (int i = 0; i < MaxRelative; ++i) {
            for (int k = 0; k < D / 2; ++k) {
                const float t = (MaxKeys - 1 - i) * std::pow(10000.f, -2.f * k / D);
                table[i * D + 2 * k] = std::sin(t);
                table[i * D + 2 * k + 1] = std::cos(t);
            }
        }
        float *pos = alloc(MaxRelative * D), *weight = alloc(D * D);
        bias = alloc(Heads * Prefix * MaxRelative);
        auto affine = [&](const std::string& path, uint64_t out, uint64_t k = 0) {
            auto dims = k ? std::vector<uint64_t>{k, out} : std::vector<uint64_t>{out};
            return Affine{read(net, path + ".weight", dims), read(net, path + ".bias", {out})};
        };
        try {
            q.memcpy(pos, table.data(), table.size() * sizeof(float));
            embeddings = read(extra, "input_embedding.weight", {D, 6561});
            projection = {read(extra, "encoder_proj.weight", {D, Bins}), read(extra, "encoder_proj.bias", {Bins})};
            speaker = {read(extra, "spk_embed_affine_layer.weight", {192, Bins}),
                       read(extra, "spk_embed_affine_layer.bias", {Bins})};
            for (int i = 0; i < 2; ++i) {
                std::string p = i ? "up_embed.out." : "embed.out.";
                embed[i] = affine(p + "0", D, D);
                norm[i] = affine(p + "1", D);
            }
            output = affine("after_norm", D);
            const auto filter = [&](const std::string& name, uint64_t taps) {
                return Affine{read(net, name + ".weight", {taps, D, D}), read(net, name + ".bias", {D})};
            };
            conv[0] = filter("pre_lookahead_layer.conv1", 4);
            conv[1] = filter("pre_lookahead_layer.conv2", 3);
            conv[2] = filter("up_layer.conv", 5);
            initial = read(voice, "prompt_cache.conformer_cnn_cache", {D, 6, 1});
            window = alloc(6 * D);

            prompt = read(voice, "prompt_cache.conformer_att_cache", {2 * HD, Prefix, Heads, EncLayers});
            for (int i = 0; i < EncLayers; ++i) {
                auto& b = block[i];
                std::string p = (i < LowerLayers ? "encoders." + std::to_string(i)
                                                : "up_encoders." + std::to_string(i - LowerLayers)) + ".";
                const std::string attn = p + "self_attn.";
                b.pre = affine(p + "norm_mha", D);
                b.post = affine(p + "norm_ff", D);
                b.up = affine(p + "feed_forward.w_1", 4 * D, D);
                b.down = affine(p + "feed_forward.w_2", D, 4 * D);
                b.out = affine(attn + "linear_out", D, D);
                auto *w = alloc(3 * D * D), *offset = alloc(3 * D);
                for (int j = 0; j < 3; ++j) {
                    auto name = attn + "linear_" + "qkv"[j];
                    read(net, name + ".weight", {D, D}, w + j * D * D);
                    read(net, name + ".bias", {D}, offset + j * D);
                }
                b.qkv = {w, offset};
                b.bias_u = read(net, attn + "pos_bias_u", {HD, Heads});
                b.bias_v = read(net, attn + "pos_bias_v", {HD, Heads});
                // These relative positions cover every reachable length, so
                // the projection is paid once per model, not once per unit.
                b.relative = alloc(MaxRelative * D);
                read(net, attn + "linear_pos.weight", {D, D}, weight);
                project(q, pos, weight, b.relative, MaxRelative, D, D);
                b.memory = alloc(History * 2 * D);
            }
            q.wait_and_throw();
        } catch (...) {
            q.wait();
            throw;
        }
    }

    void run(sycl::queue& q, int n, bool upper, bool first, bool prime, float* x, float* h, float* tmp,
             float* rows, float* query, float* keys, float* scores) {
        const int max_frames = prime ? Prefix : Frames;
        ensure(n >= 1 && n <= (upper ? max_frames : max_frames / 2), "invalid speech encoder size");
        if (prime && !upper) prefix = n * 2;
        if (first) recent[0] = recent[1] = 0;
        if (upper) ensure(lower && lower * 2 == n, "speech encoder stages disagree");
        lower = upper ? 0 : n;
        const int limit = upper ? prefix : prefix / 2;
        const int past = prime ? 0 : recent[upper] ? recent[upper] : limit;
        const int length = past + n, keep = std::min(length, limit + (upper ? 100 : 50));
        const int span = length + n - 1;
        const int stride = recent[upper] ? past : Prefix;

        for (int i = upper ? LowerLayers : 0; i < (upper ? EncLayers : LowerLayers); ++i) {
            const auto& l = block[i];
            normalize(q, x, h, n, l.pre.w, l.pre.b, nullptr, nullptr, nullptr, Norm::Encoder);
            project(q, h, l.qkv.w, rows, n, D, 3 * D);
            const float *src = recent[upper] ? l.memory : prompt + i * Prefix * 2 * D;
            const auto *b = l.qkv.b, *u = l.bias_u, *v = l.bias_v;
            q.parallel_for(sycl::range<1>(Heads * length * HD), [=](sycl::id<1> id) {
                const int a = int(id[0]), j = (a / HD) % length, g = a / (length * HD);
                const int k = a % HD, col = g * HD + k, index = (a / HD) * 2 * HD + k;
                if (j < past) {
                    int p = (g * stride + j) * 2 * HD + k;
                    keys[index] = src[p];
                    keys[index + HD] = src[p + HD];
                } else {
                    const int at = (j - past) * 3 * D + col;
                    const int t = (g * n + j - past) * HD + k;
                    const float f = rows[at] + b[col];
                    query[t] = f + u[col];
                    query[t + n * D] = f + v[col];
                    keys[index] = rows[at + D] + b[col + D];
                    keys[index + HD] = rows[at + 2 * D] + b[col + 2 * D];
                }
            });
            // Read the full history before writing the compacted cache.
            // Both its row pitch and the offset of its tail can change.
            float* cache = prime ? prompt + i * Prefix * 2 * D : l.memory;
            q.parallel_for(sycl::range<1>(keep * 2 * D), [=](sycl::id<1> id) {
                int j = int(id[0]), r = j / (2 * HD);
                // Each head of the immutable prompt occupies the maximum
                // pitch. Regular continuation rows are tightly packed.
                const int dst = prime ? j + (r / keep) * (Prefix - keep) * 2 * HD : j;
                cache[dst] = keys[j + (r / keep + (r % keep >= limit)) * (length - keep) * 2 * HD];
            });
            blas::gemm_batch(q, Op::trans, Op::nontrans, length, n, HD, 1.f, keys, 2 * HD, length * 2 * HD,
                             query, HD, n * HD, 0.f, scores, length, length * n, Heads);
            blas::gemm_batch(q, Op::trans, Op::nontrans, span, n, HD, 1.f,
                             l.relative + (MaxKeys - length) * D, D, HD,
                             query + n * D, HD, n * HD, 0.f, bias, span, span * n, Heads);
            softmax(q, scores, Heads, n, length, bias);
            blas::gemm_batch(q, Op::nontrans, Op::nontrans, HD, n, length, 1.f, keys + HD, 2 * HD,
                             length * 2 * HD, scores, length, length * n, 0.f, query, HD, n * HD, Heads);
            q.parallel_for(sycl::range<1>(n * D), [=](sycl::id<1> id) {
                int j = int(id[0]);
                h[j] = query[((j % D / HD) * n + j / D) * HD + j % HD];
            });
            project(q, h, l.out.w, tmp, n, D, D);
            normalize(q, x, h, n, l.post.w, l.post.b, tmp, l.out.b, nullptr, Norm::Encoder);
            project(q, h, l.up.w, tmp, n, D, 4 * D);
            const auto *up = l.up.b, *down = l.down.b;
            q.parallel_for(sycl::range<1>(n * 4 * D), [=](sycl::id<1> id) {
                float f = tmp[id] + up[id[0] % (4 * D)];
                tmp[id] = f / (1 + sycl::exp(-f));
            });
            project(q, tmp, l.down.w, h, n, 4 * D, D);
            q.parallel_for(sycl::range<1>(n * D), [=](sycl::id<1> id) {
                x[id] += h[id] + down[id[0] % D];
            });
        }
        recent[upper] = prime ? 0 : keep;

    }
};

} // namespace

struct Flow::Network {
    sycl::queue& q;
    Memory memory;
    FlowLayer layers[Depth];
    SpeechEncoder encoder;
    Affine in, out;
    float *conditions, *speaker, *first_kv, *first_conv;
    std::mt19937 random{101};
    float *state, *cache, *noise, *mean, *x, *h, *temp, *rows, *query, *keys, *scores;
    int32_t* token;
    int previous = 0;
    std::array<float, Steps> dt;

    Network(sycl::queue& queue, const std::string& file) : q(queue), memory(q) {
        const auto directory = std::filesystem::path(file).parent_path().parent_path() / "token2wav-gguf";
        auto model = GgufModel::open((directory / "flow_matching.gguf").string());
        auto voice = GgufModel::open((directory / "prompt_cache.gguf").string());
        auto params = timestep(model, dt);
        token = memory.alloc<int32_t>(Prefix / 2 + 3);
        const auto alloc = [&](int n) { return memory.alloc<float>(n); };
        auto load = [&](auto& f, const std::string& name, std::vector<uint64_t> shape, float* dst = nullptr) {
            size_t shard;
            const auto* t = f.find(name, &shard);
            ensure(t && t->type == 0 && t->shape == shape && f.in_bounds(*t, shard), "bad tensor " + name);
            if (!dst) dst = alloc(int(tensor_payload_bytes(*t) / sizeof(float)));
            q.memcpy(dst, f.shard(shard).tensor_data(*t), tensor_payload_bytes(*t));
            return dst;
        };
        auto matrix = [&](const std::string& name, uint64_t m, uint64_t k = 0) {
            auto dims = k ? std::vector<uint64_t>{k, m} : std::vector<uint64_t>{m};
            return Affine{load(model, name + ".weight", dims), load(model, name + ".bias", {m})};
        };
        auto conv = [&](const std::string& name) {
            auto* data = load(model, name + ".weight", {3, D, D});
            q.parallel_for(sycl::nd_range<1>(D * 128, 128), [=](sycl::nd_item<1> it) {
                float buf[12];
                float* row = data + it.get_group(0) * (3 * D);
                int tid = int(it.get_local_id(0));
                for (int i = 0; i < 12; ++i) buf[i] = row[i * 128 + tid];
                it.barrier(sycl::access::fence_space::global_space);
                for (int i = 0; i < 12; ++i) {
                    int j = 128 * i + tid;
                    row[j % 3 * D + j / 3] = buf[i];
                }
            });
            return Affine{data, load(model, name + ".bias", {D})};
        };
        try {
            conditions = alloc(Conditions + Final + Bins);
            speaker = conditions + Conditions + Final;
            q.memcpy(conditions, params.data(), (Conditions + Final) * sizeof(float));
            in = matrix("estimator.in_proj", D, 4 * Bins);
            out = matrix("estimator.final_layer.linear", Bins, D);
            for (int i = 0; i < Depth; ++i) {
                auto& l = layers[i];
                std::string p = "estimator.blocks." + std::to_string(i) + ".";
                auto *w = alloc(3 * D * D), *b = alloc(3 * D);
                for (int j = 0; j < 3; ++j) {
                    auto name = p + "attn.to_" + "qkv"[j];
                    load(model, name + ".weight", {D, D}, w + j * D * D);
                    load(model, name + ".bias", {D}, b + j * D);
                }
                l.qkv = {w, b};
                l.q_norm = matrix(p + "attn.q_norm", HD);
                l.k_norm = matrix(p + "attn.k_norm", HD);
                l.out = matrix(p + "attn.proj", D, D);
                l.up = matrix(p + "mlp.fc1", 4 * D, D);
                l.down = matrix(p + "mlp.fc2", D, 4 * D);
                l.conv1 = conv(p + "conv.block.1");
                l.middle = matrix(p + "conv.block.3", D);
                l.conv2 = conv(p + "conv.block.6");
            }
            first_kv = load(voice, "prompt_cache.estimator_att_cache", {HD * 2, Prefix, Heads * Banks, Lanes});
            first_conv = load(voice, "prompt_cache.estimator_cnn_cache", {2 * D, 2, Banks, Lanes});
            q.wait_and_throw();
        } catch (...) {
            q.wait();
            throw;
        }
        encoder.init(q, directory, load, alloc);
        set_speaker(host_weight(voice, "prompt_cache.spk_cb", {192, 1}));
        cache = alloc(Banks * Groups * History * 2 * HD);
        state = alloc(Banks * Lanes * 2 * 2 * D);
        // The initial reference uses a single bidirectional panel. Live
        // speech still uses at most Frames new rows at a time.
        noise = alloc(Prefix * Bins * 3);
        mean = noise + Prefix * Bins;
        x = alloc(Lanes * Prefix * D);
        h = alloc(Lanes * Prefix * D);
        temp = alloc(Lanes * Prefix * 4 * D);
        rows = alloc(Lanes * Prefix * 3 * D);
        query = alloc(Groups * Prefix * HD);
        keys = alloc(Groups * MaxKeys * 2 * HD);
        scores = alloc(Groups * Prefix * MaxKeys);
        std::fprintf(stderr, "MiniCPM-o speech flow: %zu MiB\n", memory.bytes() >> 20);
    }

    void set_speaker(const float* vector) {
        float sum = 0;
        for (int j = 0; j < 192; ++j) sum += vector[j] * vector[j];
        ensure(sum > 0 && std::isfinite(sum), "invalid speaker vector");
        std::array<float, 192> unit;
        const float inv = 1.f / std::sqrt(sum);
        for (int j = 0; j < 192; ++j) unit[j] = vector[j] * inv;
        Memory arena(q);
        auto* spk = arena.alloc<float>(192);
        auto* dst = speaker;
        const auto* b = encoder.speaker.b;
        q.memcpy(spk, unit.data(), sizeof(unit));
        project(q, spk, encoder.speaker.w, dst, 1, 192, Bins);
        q.parallel_for(sycl::range<1>(Bins), [=](sycl::id<1> i) { dst[i] += b[i]; });
        q.wait_and_throw();
    }

    void reset() {
        // On disk the two guidance lanes are outermost. Interleave them by
        // (step, layer) so both lanes can share a single set of projections.
        auto *dst = state, *src = first_conv;
        q.parallel_for(sycl::range<1>(Banks * Lanes * 4 * D), [=](sycl::id<1> ix) {
            const int i = int(ix[0]), b = i / (4 * D);
            dst[i] = src[((b % Lanes) * Banks + b / Lanes) * 4 * D + i % (4 * D)];
        });
        auto *kv = cache, *init = first_kv;
        const int panel = Heads * encoder.prefix * 2 * HD;
        q.parallel_for(sycl::range<1>(Banks * Lanes * panel), [=](sycl::id<1> ix) {
            int i = int(ix[0]), b = i / panel;
            kv[b / Lanes * Groups * History * 2 * HD + (b % Lanes) * panel + i % panel]
                = init[((b % Lanes) * Banks + b / Lanes) * panel + i % panel];
        });
        previous = encoder.prefix;
    }

    void evaluate(int n, int step, const float* mel = nullptr) {
        const int m = n * Lanes;
        auto *src = mean, *z = noise, *spk = speaker, *work = temp;
        const auto* input_bias = in.b;
        auto* hidden = x;
        q.parallel_for(sycl::range<1>(m * Bins), [=](sycl::id<1> ix) {
            int i = int(ix[0]), j = i / Bins, k = i % Bins;
            float* t = work + j * 4 * Bins + k;
            t[0] = z[i % (n * Bins)];
            t[Bins] = j < n ? src[i] : 0.f;
            t[2 * Bins] = j < n ? spk[k] : 0.f;
            t[3 * Bins] = mel && j < n ? mel[i] : 0.f;
        });
        project(q, temp, in.w, x, m, 4 * Bins, D);
        q.parallel_for(sycl::range<1>(m * D), [=](sycl::id<1> i) { hidden[i] += input_bias[i[0] % D]; });
        for (int i = 0; i < Depth; ++i) {
            const auto& l = layers[i];
            const int bank = step * Depth + i;
            const float* a = conditions + (i * Steps + step) * 9 * D;
            float* kv = cache + bank * Groups * History * 2 * HD;
            float* hist = state + bank * Lanes * 4 * D;
            normalize(q, x, h, m, a + D, a);
            project(q, h, l.qkv.w, rows, m, D, 3 * D);
            attend(q, l, rows, n, previous, encoder.prefix, kv, kv, query, keys, scores, temp, h);
            project(q, h, l.out.w, temp, m, D, D);
            normalize(q, x, h, m, a + 7 * D, a + 6 * D, temp, l.out.b, a + 2 * D);
            convolve(q, h, rows, temp, hist, n, l.conv1.w);
            normalize(q, temp, h, m, l.middle.w, l.middle.b, nullptr, l.conv1.b, nullptr, Norm::Conv);
            convolve(q, h, rows, temp, hist + D, n, l.conv2.w);
            normalize(q, x, h, m, a + 4 * D, a + 3 * D, temp, l.conv2.b, a + 8 * D);
            project(q, h, l.up.w, temp, m, D, 4 * D);
            const auto *up = l.up.b, *down = l.down.b;
            q.parallel_for(sycl::range<1>(m * 4 * D), [=](sycl::id<1> k) {
                float f = work[k] + up[k[0] % (4 * D)];
                work[k] = f * .5f * (1.f + sycl::tanh(.7978845608f * (f + .044715f * f * f * f)));
            });
            project(q, temp, l.down.w, h, m, 4 * D, D);
            auto* ff = h;
            q.parallel_for(sycl::range<1>(m * D), [=](sycl::id<1> k) {
                hidden[k] += a[5 * D + k[0] % D] * (ff[k] + down[k[0] % D]);
            });
        }
        const float* final = conditions + Conditions + step * 2 * D;
        normalize(q, x, h, m, final + D, final);
        project(q, h, out.w, temp, m, D, Bins);
        const float delta = dt[step];
        const auto* bias = out.b;
        q.parallel_for(sycl::range<1>(n * Bins), [=](sycl::id<1> i) {
            float b = bias[i[0] % Bins];
            z[i] += delta * (1.7f * (work[i] + b) - .7f * (work[i[0] + n * Bins] + b));
        });
    }

    // Pack time-contiguous taps, carrying only the two lookahead or four
    // upsampling input rows needed for the next packet.
    void filter(int layer, int n, const float* input, float* dst) {
        const int taps = layer == 0 ? 4 : layer == 1 ? 3 : 5;
        const int past = layer == 0 ? 0 : taps - 1;
        const int repeat = layer == 2 ? 2 : 1;
        auto* history = encoder.window + (layer == 2 ? 2 * D : 0);
        auto* panels = rows;
        q.parallel_for(sycl::range<1>(n * D * taps), [=](sycl::id<1> ix) {
            const int i = int(ix[0]), k = i / taps % D, t = i / (D * taps) + i % taps - past;
            panels[i] = t < 0 ? history[(past + t) * D + k] : input[t / repeat * D + k];
        });
        if (past) {
            q.parallel_for(sycl::range<1>(past * D), [=](sycl::id<1> ix) {
                const int i = int(ix[0]), k = i % D, t = n - past + i / D;
                history[i] = t < 0 ? panels[k * taps + past + t] : input[t / repeat * D + k];
            });
        }
        const auto& conv = encoder.conv[layer];
        // The second lookahead convolution adds back the original embedding.
        // Its destination is x, so keep that input live until the epilogue.
        float* filtered = layer == 1 ? temp : dst;
        project(q, rows, conv.w, filtered, n, D * taps, D);
        const float *b = conv.b;
        q.parallel_for(sycl::range<1>(n * D), [=](sycl::id<1> ix) {
            const float v = filtered[ix] + b[ix[0] % D];
            dst[ix] = layer == 0 ? (v > 0 ? v : v * .01f) : layer == 1 ? v + dst[ix] : v;
        });
    }

    void embedding(const float* src, int n, int stage) {
        auto layer = encoder.embed[stage], norm = encoder.norm[stage];
        project(q, src, layer.w, temp, n, D, D);
        normalize(q, temp, x, n, norm.w, norm.b, nullptr, layer.b, nullptr, Norm::Embedding);
    }

    void encode(int count, bool first, bool last, bool prime) {
        const int n = last ? count : count - 3;
        ensure(n > 0 && n <= (prime ? Prefix : Frames) / 2, "invalid code count");
        std::vector<int32_t> ids(count);
        ensure(bool(std::cin.read(reinterpret_cast<char*>(ids.data()), count * sizeof(int32_t))), "missing codes");
        for (int id : ids) ensure(id >= 0 && id < 6561, "invalid acoustic code");
        if (prime) q.memset(encoder.window, 0, 6 * D * sizeof(float));
        else if (first) q.memcpy(encoder.window, encoder.initial, 6 * D * sizeof(float));
        auto* data = h;
        auto* index = token;
        auto* table = encoder.embeddings;
        q.memcpy(token, ids.data(), count * sizeof(int32_t));
        q.parallel_for(sycl::range<1>(count * D), [=](sycl::id<1> j) {
            data[j] = table[index[j[0] / D] * D + j[0] % D];
        });
        embedding(h, count, 0);
        if (last) q.memset(x + n * D, 0, 3 * D * sizeof(float));
        filter(0, n, x, h);
        filter(1, n, h, x);
        encoder.run(q, n, false, first, prime, x, h, temp, rows, query, keys, scores);
        filter(2, n * 2, x, h);
        embedding(h, n * 2, 1);
        encoder.run(q, n * 2, true, false, prime, x, h, temp, rows, query, keys, scores);
        if (prime) q.memcpy(encoder.initial, encoder.window, 6 * D * sizeof(float));
        auto norm = encoder.output;
        normalize(q, x, h, n * 2, norm.w, norm.b, nullptr, nullptr, nullptr, Norm::Output);
        auto layer = encoder.projection;
        auto* dst = mean;
        project(q, h, layer.w, dst, n * 2, D, Bins);
        q.parallel_for(sycl::range<1>(n * 2 * Bins), [=](sycl::id<1> ix) {
            dst[ix] += layer.b[ix[0] % Bins];
        });
        q.wait_and_throw();
    }

    void integrate(int n, const float* mel = nullptr) {
        std::vector<float> values(n * Bins);
        std::normal_distribution<float> normal;
        for (auto& value : values) value = normal(random);
        q.memcpy(noise, values.data(), values.size() * sizeof(float));
        for (int j = 0; j < Steps; ++j) evaluate(n, j, mel);
        q.wait_and_throw();
    }

    void prime(int count) {
        ensure(count >= 3 && count <= Prefix / 2, "invalid reference length");
        const int n = count * 2;
        encode(count + 3, true, false, true);
        auto data = read_values(192 + n * Bins);
        previous = 0;
        set_speaker(data.data());
        q.memset(state, 0, Banks * Lanes * 4 * D * sizeof(float));
        auto* mel = mean + Prefix * Bins;
        q.memcpy(mel, data.data() + 192, n * Bins * sizeof(float));
        random.seed(101);
        integrate(n, mel);

        // Snapshot each layer at each solver step, in the same layout as
        // the bundled cache. Every turn restores only this voice's prefix.
        auto *conv = first_conv, *history = state, *keys0 = first_kv, *keys1 = cache;
        q.parallel_for(sycl::range<1>(Banks * Lanes * 4 * D), [=](sycl::id<1> id) {
            int i = int(id[0]), bank = i / (4 * D);
            conv[((bank % Lanes) * Banks + bank / Lanes) * 4 * D + i % (4 * D)] = history[i];
        });
        const int panel = Heads * n * 2 * HD;
        q.parallel_for(sycl::range<1>(Banks * Lanes * panel), [=](sycl::id<1> id) {
            int i = int(id[0]), bank = i / panel;
            keys0[((bank % Lanes) * Banks + bank / Lanes) * panel + i % panel] =
                keys1[bank / Lanes * Groups * History * 2 * HD + (bank % Lanes) * panel + i % panel];
        });
        q.wait_and_throw();
    }

    std::vector<float> generate(int count, bool first, bool last) {
        ensure(count > 0 && count <= 32 && (first || previous), "bad speech packet");
        const int n = (last ? count : count - 3) * 2;
        encode(count, first, last, false);
        if (first) {
            reset();
            random.seed(101);
        }
        integrate(n);
        previous = std::min(encoder.prefix + 100, previous + n);
        std::vector<float> data(n * Bins);
        q.memcpy(data.data(), noise, data.size() * sizeof(float)).wait_and_throw();
        if (first) {
            const float floor = *std::min_element(data.begin(), data.end());
            std::fill_n(data.begin(), 2 * Bins, floor);
        }
        return data;
    }
};

Flow::Flow(sycl::queue& q, const std::string& path) : net(std::make_unique<Network>(q, path)) {}
Flow::~Flow() = default;
void Flow::prime(int n) { net->prime(n); }
std::vector<float> Flow::generate(int codes, bool first, bool final) { return net->generate(codes, first, final); }
} // namespace strata::minicpmo
