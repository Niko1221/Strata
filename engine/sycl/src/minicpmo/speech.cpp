// Local voice worker. The microphone and language worker must be able to
// accept a cancellation while a block of acoustic codes is being generated.
#include "model.hpp"
#include "flow.hpp"
#include "strata/artifact/gguf_reader.hpp"
#include "strata/sycl_queue.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <numeric>
#include <random>
#include <sstream>

namespace strata::minicpmo {
namespace {
constexpr int D = 768, F = 3072, Heads = 12, Head = 64, Depth = 20;
constexpr int Codes = 6562, Capacity = 4096, Panel = 26;
struct Block {
    const float *pre, *post;
    const Half *qkv, *out, *gate_up, *down;
    float *keys, *values;
};

void require(bool condition, const std::string& message) {
    if (!condition) throw std::invalid_argument("MiniCPM-o speech: " + message);
}

// One subgroup reads consecutive F16 elements of one output row. Keep the
// normalized inputs, products, residuals and cache in FP32.
template <int K>
void matvec(sycl::queue& q, const float* a, const Half* weights, float* out, int n, int count, bool add = false) {
    constexpr int lanes = 32;
    const int groups = (n * count + 3) / 4;
    q.parallel_for(sycl::nd_range<1>(size_t(groups) * 128, 128),
                   [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(lanes)]] {
        const int idx = int(it.get_global_linear_id()) / lanes;
        if (idx >= n * count) return;
        const auto sg = it.get_sub_group();
        const int lane = int(sg.get_local_linear_id());
        const auto* w = reinterpret_cast<const sycl::half8*>(weights) + idx % count * (K / 8);
        const auto* x = reinterpret_cast<const sycl::float8*>(a) + idx / count * (K / 8);
        sycl::float8 acc(0.f);
#pragma unroll
        for (int i = 0; i < K / 8; i += lanes)
            acc = sycl::fma(w[i + lane].convert<float>(), x[i + lane], acc);
        float sum = 0;
#pragma unroll
        for (int i = 0; i < 8; ++i) sum += acc[i];
        sum = sycl::reduce_over_group(sg, sum, sycl::plus<float>());
        if (!lane) out[idx] = add ? out[idx] + sum : sum;
    });
}

void rms(sycl::queue& q, const float* src, const float* scale, float* dst, int rows) {
    q.parallel_for(sycl::nd_range<1>(rows * 128, 128), [=](sycl::nd_item<1> it) {
        const int offset = int(it.get_group(0)) * D, lane = int(it.get_local_linear_id());
        float sq = 0, v[6];
#pragma unroll
        for (int i = 0; i < 6; ++i) {
            v[i] = src[offset + i * 128 + lane];
            sq = sycl::fma(v[i], v[i], sq);
        }
        const float inv = sycl::rsqrt(sycl::reduce_over_group(it.get_group(), sq, sycl::plus<float>()) / D + 1.e-6f);
#pragma unroll
        for (int i = 0; i < 6; ++i) dst[offset + i * 128 + lane] = v[i] * inv * scale[i * 128 + lane];
    });
}

void attention(sycl::queue& q, float* proj, float* output, float* k, float* v, const sycl::float2* angles,
               int base, int n) {
    // The GGUF stores each pair of rotary components next to one another.
    q.parallel_for(sycl::range<1>(size_t(n) * D / 2), [=](sycl::id<1> ix) {
        const int i = int(ix[0]), r = i / (D / 2), at = i % (D / 2);
        sycl::float2 cs = angles[(base + r) * 32 + at % 32];
        auto rotate = [=](sycl::float2 x) {
            return sycl::float2(x[0] * cs[0] - x[1] * cs[1], x[0] * cs[1] + x[1] * cs[0]);
        };
        auto* x = reinterpret_cast<sycl::float2*>(proj + r * 3 * D);
        x[at] = rotate(x[at]);
        reinterpret_cast<sycl::float2*>(k)[base * (D / 2) + i] = rotate(x[at + D / 2]);
        reinterpret_cast<sycl::float2*>(v)[base * (D / 2) + i] = x[at + D];
    });
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> prob(base + n, h);
        sycl::local_accessor<sycl::float4, 1> parts(128, h);
        h.parallel_for(sycl::nd_range<1>(size_t(n) * Heads * 128, 128),
                       [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            const int id = int(it.get_group(0)), row = id / Heads, head = id % Heads;
            const int wi = int(it.get_local_linear_id()), lane = wi % 16;
            const int length = base + row + 1;
            auto a = reinterpret_cast<const sycl::float4*>(proj + row * 3 * D + head * Head)[lane];
            float mx = -std::numeric_limits<float>::infinity();
            for (int t = wi / 16; t < length; t += 8) {
                auto key = reinterpret_cast<const sycl::float4*>(k + t * D + head * Head)[lane];
                float z = sycl::reduce_over_group(it.get_sub_group(), sycl::dot(a, key), sycl::plus<float>()) * .125f;
                if (!lane) prob[t] = z;
                mx = sycl::fmax(mx, z);
            }
            mx = sycl::reduce_over_group(it.get_group(), mx, sycl::maximum<float>());
            it.barrier(sycl::access::fence_space::local_space);
            float sum = 0;
            sycl::float4 partial(0.f);
            for (int t = wi / 16; t < length; t += 8) {
                const float weight = sycl::exp(prob[t] - mx);
                sum += weight;
                partial += weight * reinterpret_cast<const sycl::float4*>(v + t * D + head * Head)[lane];
            }
            parts[wi] = partial;
            sum = sycl::reduce_over_group(it.get_group(), lane == 0 ? sum : 0.f, sycl::plus<float>());
            it.barrier(sycl::access::fence_space::local_space);
            if (wi < 16) {
#pragma unroll
                for (int j = 1; j < 8; ++j) partial += parts[wi + j * 16];
                reinterpret_cast<sycl::float4*>(output)[id * 16 + wi] = partial / sum;
            }
        });
    });
}

struct Decoder {
    sycl::queue q{sycl::gpu_selector_v, sycl::property::queue::in_order{}};
    GgufModel file;
    Memory memory{q};
    std::array<Block, Depth> blocks;
    const Half *embedding, *head, *in_proj, *out_proj;
    const float *scale, *in_bias, *out_bias;
    const uint8_t* text;
    Half* text_rows;
    std::mt19937 random;
    sycl::float2* angles;
    float *x, *h, *qkv, *gu, *logits;
    int pos = 0;

    explicit Decoder(const std::string& path) : file(GgufModel::open(path)) {
        const auto gpu = q.get_device();
        require(intel_gpu_gen(gpu) == IntelGpuGen::Battlemage && !intel_gpu_xe3(gpu) &&
                gpu.has(sycl::aspect::fp16), "expected an Intel Xe2 GPU with FP16");
        auto projector = GgufModel::open((std::filesystem::path(path).parent_path() /
                                          "MiniCPM-o-5_5-projector-F16.gguf").string());
        const auto* tag = projector.meta().get("general.architecture");
        require(tag && tag->s == "minicpmo-projector", "wrong speech projector");
        const auto* arch = file.meta().get("general.architecture");
        require(arch && arch->s == "llama", "expected a MiniCPM-o TTS GGUF");
        auto upload = [&](const GgufModel& src, const std::string& name, std::vector<uint64_t> shape, auto* dest) {
            size_t shard;
            const auto* t = src.find(name, &shard);
            require(t && t->shape == shape && t->type == (sizeof(*dest) == 2 ? 1u : 0u) && src.in_bounds(*t, shard),
                    "missing or incorrect tensor " + name);
            q.memcpy(dest, src.shard(shard).tensor_data(*t), tensor_payload_bytes(*t));
            return dest;
        };
        auto weights = [&](const std::string& prefix, std::initializer_list<const char*> names, int rows, int cols) {
            auto* p = memory.alloc<Half>(names.size() * rows * cols);
            int i = 0;
            for (auto name : names) upload(file, prefix + name + ".weight", {uint64_t(cols), uint64_t(rows)}, p + i++ * rows * cols);
            return p;
        };
        auto norm = [&](const std::string& name) {
            auto* p = memory.alloc<float>(D);
            upload(file, name + ".weight", {D}, p);
            return p;
        };
        try {
            // Only one row per spoken token is needed. Keep the 363 MiB
            // text table mapped and upload one contiguous panel per unit.
            size_t shard;
            const auto* words = file.find("emb_text.weight", &shard);
            require(words && words->type == 1 && words->shape == std::vector<uint64_t>{D, 248144} &&
                    file.in_bounds(*words, shard), "missing or incorrect speech text embeddings");
            text = file.shard(shard).tensor_data(*words);
            text_rows = memory.alloc<Half>(Panel * D);
            in_proj = upload(projector, "linear1.weight", {Width, D}, memory.alloc<Half>(Width * D));
            out_proj = upload(projector, "linear2.weight", {D, D}, memory.alloc<Half>(D * D));
            in_bias = upload(projector, "linear1.bias", {D}, memory.alloc<float>(D));
            out_bias = upload(projector, "linear2.bias", {D}, memory.alloc<float>(D));
            embedding = weights("", {"emb_code.0"}, Codes, D);
            head = weights("", {"head_code.0"}, Codes, D);
            scale = norm("output_norm");
            int i = 0;
            for (auto& l : blocks) {
                const std::string name = "blk." + std::to_string(i++) + ".";
                l.pre = norm(name + "attn_norm");
                l.post = norm(name + "ffn_norm");
                l.qkv = weights(name, {"attn_q", "attn_k", "attn_v"}, D, D);
                l.out = weights(name, {"attn_output"}, D, D);
                l.gate_up = weights(name, {"ffn_gate", "ffn_up"}, F, D);
                l.down = weights(name, {"ffn_down"}, D, F);
                l.keys = memory.alloc<float>(Capacity * D);
                l.values = memory.alloc<float>(Capacity * D);
            }
            q.wait_and_throw();
        } catch (...) {
            q.wait();
            throw;
        }
        angles = memory.alloc<sycl::float2>(Capacity * 32);
        std::vector<sycl::float2> table(Capacity * 32);
        for (int t = 0; t < Capacity; ++t) {
            for (int i = 0; i < 32; ++i) {
                float angle = t * std::pow(10000.f, -float(i) / 32);
                table[t * 32 + i] = {std::cos(angle), std::sin(angle)};
            }
        }
        q.memcpy(angles, table.data(), table.size() * sizeof(table[0])).wait_and_throw();
        x = memory.alloc<float>(Panel * D);
        h = memory.alloc<float>(Panel * F);
        qkv = memory.alloc<float>(Panel * 3 * D);
        gu = memory.alloc<float>(Panel * 2 * F);
        logits = memory.alloc<float>(Codes);
        std::fprintf(stderr, "MiniCPM-o TTS: %zu MiB on %s\n", memory.bytes() >> 20,
                     gpu.get_info<sycl::info::device::name>().c_str());
    }

    void run(int n) {
        require(n > 0 && pos + n <= Capacity, "turn too long");
        for (const auto& b : blocks) {
            rms(q, x, b.pre, h, n);
            matvec<D>(q, h, b.qkv, qkv, n, 3 * D);
            attention(q, qkv, h, b.keys, b.values, angles, pos, n);
            matvec<D>(q, h, b.out, x, n, D, true);
            rms(q, x, b.post, h, n);
            matvec<D>(q, h, b.gate_up, gu, n, F * 2);
            auto* pairs = gu;
            auto* y = h;
            q.parallel_for(sycl::range<1>(size_t(n) * F), [=](sycl::id<1> i) {
                int j = int(i[0]) / F * 2 * F + int(i[0]) % F;
                float g = pairs[j];
                y[i] = (g / (1.f + sycl::exp(-g))) * pairs[j + F];
            });
            matvec<F>(q, h, b.down, x, n, D, true);
        }
        pos += n;
        rms(q, x + (n - 1) * D, scale, h, 1);
        matvec<D>(q, h, head, logits, 1, Codes);
    }

    // Make room for a whole unit in a long, uninterrupted answer. Rebase
    // rotary keys by the number of discarded positions. Source and target
    // halves are disjoint, so compaction needs no additional device cache.
    void make_room(int rows) {
        if (pos + rows + 25 <= Capacity) return;
        constexpr int drop = Capacity / 2;
        auto* delta = angles + drop * 32;
        for (const auto& b : blocks) {
            auto* k = reinterpret_cast<sycl::float2*>(b.keys);
            auto* v = reinterpret_cast<sycl::float2*>(b.values);
            q.parallel_for(sycl::range<1>(size_t(pos - drop) * D / 2), [=](sycl::id<1> ix) {
                const size_t i = ix[0], src = i + drop * (D / 2);
                auto a = k[src], cs = delta[i % 32];
                k[i] = sycl::float2(a[0] * cs[0] + a[1] * cs[1], a[1] * cs[0] - a[0] * cs[1]);
                v[i] = v[src];
            });
        }
        pos -= drop;
    }

    // Feed only target-confirmed rows. The final row of an utterance has
    // both the text-end marker and the speech-start marker.
    void condition(int count, bool final) {
        require(count >= 1 && count + 2 <= Panel, "invalid condition length");
        std::array<int32_t, Panel> ids;
        std::vector<float> features(count * Width);
        require(bool(std::cin.read(reinterpret_cast<char*>(ids.data()), count * sizeof(int32_t))) &&
                bool(std::cin.read(reinterpret_cast<char*>(features.data()), features.size() * sizeof(float))),
                "short speech condition");
        for (int i = 0; i < count; ++i) require(ids[i] >= 0 && ids[i] < 248144, "invalid text id");
        int n = count;
        if (final) ids[n++] = 248101;
        ids[n++] = 248100;
        make_room(n);
        std::array<Half, Panel * D> rows;
        for (int j = 0; j < n; ++j)
            std::memcpy(rows.data() + j * D, text + ids[j] * D * sizeof(Half), D * sizeof(Half));
        q.memcpy(text_rows, rows.data(), n * D * sizeof(Half));
        q.memcpy(gu, features.data(), features.size() * sizeof(float));
        matvec<Width>(q, gu, in_proj, h, count, D);
        const auto *b1 = in_bias, *b2 = out_bias;
        float *projected = h, *dst = x;
        const auto *table = text_rows;
        q.parallel_for(sycl::range<1>(count * D), [=](sycl::id<1> i) {
            projected[i] = sycl::fmax(0.f, projected[i] + b1[i[0] % D]);
        });
        matvec<D>(q, h, out_proj, x, count, D);
        q.parallel_for(sycl::nd_range<1>(n * 128, 128), [=](sycl::nd_item<1> it) {
            const int row = int(it.get_group(0)), lane = int(it.get_local_linear_id());
            float a[D / 128], total = 0;
            for (int j = 0; j < D / 128; ++j) {
                const int k = lane + 128 * j;
                a[j] = row < count ? dst[row * D + k] + b2[k] : 0.f;
                total += a[j] * a[j];
            }
            const float scale = sycl::rsqrt(sycl::fmax(1.e-24f, sycl::reduce_over_group(
                it.get_group(), total, sycl::plus<float>())));
            for (int j = 0; j < D / 128; ++j) {
                const int k = lane + j * 128;
                dst[row * D + k] = float(table[row * D + k]) + a[j] * scale;
            }
        });
        run(n);
        q.wait_and_throw();
    }

    int sample(float* scores, const std::vector<int>& recent, bool allow_end) {
        // The acoustic sampler is independent of greedy language decoding.
        for (int i = 0; i < Codes; ++i) scores[i] /= .8f;
        for (int i = std::max(0, int(recent.size()) - 16); i < int(recent.size()); ++i) {
            float& f = scores[recent[i]];
            f = f > 0 ? f / 1.05f : f * 1.05f;
        }
        std::array<int, Codes> order;
        std::iota(order.begin(), order.end(), 0);
        int count = Codes;
        const float best = *std::max_element(scores, scores + Codes);
        double sum = 0;
        for (int i = 0; i < Codes; ++i) sum += scores[i] = std::exp(scores[i] - best);
        if (!recent.empty()) {
            std::partial_sort(order.begin(), order.begin() + 20, order.end(),
                              [=](int a, int b) { return scores[a] > scores[b]; });
            count = 0;
            double covered = 0;
            do covered += scores[order[count++]];
            while (count < 3 || (count < 20 && covered < .7 * sum));
        }
        if (!allow_end) scores[Codes - 1] = 0;
        double mass = 0;
        for (int i = 0; i < count; ++i) mass += scores[order[i]];
        require(mass > 0 && std::isfinite(mass), "invalid speech scores");
        double draw = mass * std::ldexp(double(random()), -32);
        for (int i = 0; i < count; ++i)
            if ((draw -= scores[order[i]]) < 0) return order[i];
        return order[count - 1];
    }

    void generate(int n, bool first, bool final) {
        if (first) {
            pos = 0;
            random.seed(42);
        }
        require(first || pos, "missing first speech condition");
        condition(n, final);
        std::vector<int> codes;
        std::array<float, Codes> scores;
        while (codes.size() < 25) {
            q.memcpy(scores.data(), logits, sizeof(scores)).wait_and_throw();
            int id = sample(scores.data(), codes, first || final);
            if (id == Codes - 1) break;
            codes.push_back(id);
            auto* src = embedding + id * D;
            auto* dst = x;
            q.parallel_for(sycl::range<1>(D), [=](sycl::id<1> i) { dst[i] = float(src[i]); });
            run(1);
        }
        std::cout << "CODES";
        for (int code : codes) std::cout << ' ' << code;
        std::cout << std::endl;
    }

    void loop(const std::string& path) {
        Flow flow(q, path);
        Vocoder vocoder(q, path);
        std::cout << "SPEECH " << Codes << std::endl;
        for (std::string line; std::getline(std::cin, line);) {
            std::istringstream command(line);
            std::string op;
            int n, first, last;
            command >> op;
            if (op == "QUIT") break;
            require(bool(command >> n), "missing speech command length");
            if (op == "VOICE") {
                flow.prime(n);
                std::cout << "VOICE_READY" << std::endl;
                continue;
            }
            require(bool(command >> first >> last), "missing turn boundaries");
            if (op == "CODES") generate(n, first, last);
            else if (op == "SOUND") {
                const auto mel = flow.generate(n, first, last);
                auto pcm = vocoder.generate(mel, first, last);
                std::cout << "PCM " << pcm.size() << '\n';
                std::cout.write(reinterpret_cast<const char*>(pcm.data()), pcm.size() * sizeof(float)).flush();
            } else throw std::invalid_argument("unknown speech command");
        }
    }
};
} // namespace

void speech_worker(const std::string& path) {
    Decoder(path).loop(path);
}

} // namespace strata::minicpmo
