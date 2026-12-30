#include "draft.hpp"
#include "projection.hpp"
#include "score.hpp"
#include "../../../src/image/vae/safetensors_lite.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include <oneapi/mkl/blas.hpp>
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <memory>
#include <string>
#include <vector>
#include <filesystem>

namespace strata::minicpmo {
void draft_heads(sycl::queue&, const Half*, const Half*, const Half*, Half*, float*, int, int);
namespace {
constexpr int Blocks = 5, Rank = 256, Intermediate = 6144, Mask = 248142;
constexpr int KV = Dim * KVHeads, Heads = 8, Group = Heads / KVHeads;
// One known anchor and 14 mask positions, padded to two 8-row DPAS
// tiles. Score only as many proposals as can fit in a target window.
constexpr int Step = 16, QKV = Width + 2 * KV;
constexpr int Queries = Step - 1;
static_assert(Draft::MaxStep <= 8 && Draft::MaxStep <= Queries);
constexpr int Guesses = Draft::MaxStep - 1, Candidates = 2048;
constexpr int BaseWidth = Blocks * Width;
using Op = oneapi::mkl::transpose;
using oneapi::mkl::blas::column_major::gemm;
static_assert(Width == Heads * Dim);
struct Proposal {
    int ids[Step];
    float confidence[Guesses];
};

struct DraftLayer {
    const Half *pre, *post, *qnorm, *knorm;
    draft_op::Projection qkv, proj, up, down;
    Half *key, *value;
};
struct DraftModel {
    DraftLayer layers[Blocks];
    const Half *fc, *norm, *kv, *w1, *w2, *hidden;
    const Half *confidence, *bias;
};

// The official VL checkpoint is a single BF16 file. The draft uses the target
// embedding and a private low-bit copy of the vocabulary projection.
// Both --check (without a device) and the loader validate the
// companion before allocating projection buffers.
strata::image::StFile inspect(const std::string& path) {
    namespace st = strata::image;
    st::StFile file;
    if (auto err = st::st_read_header(path, file); !err.empty()) throw std::invalid_argument(err);
    const auto length = std::filesystem::file_size(path);
    if (length < file.data_start || length - file.data_start != 778470914 || file.tensors.size() != 62)
        throw std::invalid_argument("Expected MiniCPM-o 5.5 VL-only DSpark BF16 safetensors");
    std::vector<std::pair<size_t, size_t>> ranges;
    for (const auto& [key, t] : file.tensors) {
        if (t.dtype != "BF16" || t.begin % 2 || t.begin >= t.end || t.end > length - file.data_start)
            throw std::invalid_argument("Invalid DSpark tensor " + key);
        ranges.emplace_back(t.begin, t.end);
    }
    std::sort(ranges.begin(), ranges.end());
    size_t cursor = 0;
    for (auto [first, end] : ranges) {
        if (first != cursor) throw std::invalid_argument("Overlapping or incomplete DSpark data");
        cursor = end;
    }
    if (cursor != length - file.data_start) throw std::invalid_argument("Wrong DSpark data size");

    auto check = [&](const std::string& name, int rows, int cols = 0) {
        auto found = file.tensors.find(name);
        if (found == file.tensors.end()) throw std::invalid_argument("Missing DSpark tensor " + name);
        const auto& t = found->second;
        const auto shape = cols ? std::vector<int64_t>{rows, cols} : std::vector<int64_t>{rows};
        if (t.shape != shape || t.end - t.begin != size_t(rows) * std::max(cols, 1) * 2)
            throw std::invalid_argument("Wrong DSpark tensor " + name);
    };
    check("fc.weight", Width, BaseWidth);
    check("hidden_norm.weight", Width);
    check("norm.weight", Width);
    check("markov_head.markov_w1.weight", Vocab, Rank);
    check("markov_head.markov_w2.weight", Vocab, Rank);
    check("confidence_head.proj.weight", 1, Width + Rank);
    check("confidence_head.proj.bias", 1);
    for (int i = 0; i < Blocks; ++i) {
        const auto p = "layers." + std::to_string(i) + ".";
        const auto a = p + "self_attn.", b = p + "mlp.";
        check(p + "input_layernorm.weight", Width);
        check(p + "post_attention_layernorm.weight", Width);
        check(a + "q_norm.weight", Dim);
        check(a + "k_norm.weight", Dim);
        check(a + "q_proj.weight", Width, Width);
        check(a + "o_proj.weight", Width, Width);
        check(a + "k_proj.weight", KV, Width);
        check(a + "v_proj.weight", KV, Width);
        check(b + "gate_proj.weight", Intermediate, Width);
        check(b + "up_proj.weight", Intermediate, Width);
        check(b + "down_proj.weight", Width, Intermediate);
    }
    return file;
}

void load(sycl::queue& q, Memory& memory, const std::string& path, DraftModel& model) {
    namespace st = strata::image;
    auto file = inspect(path);
    std::vector<unsigned char> data;
    if (auto err = st::st_read_all(path, file, data); !err.empty()) throw std::invalid_argument(err);
    Memory staging(q);
    // The official file puts a two-byte confidence bias first.
    // This aligns the matrices for vector loads.
    auto* raw = staging.alloc<Half>(data.size() / 2 + 63) + 63;
    q.memcpy(raw, data.data(), data.size()).wait_and_throw();
    q.parallel_for(sycl::range<1>(data.size() / 2), [=](sycl::id<1> i) {
        const auto v = sycl::bit_cast<uint16_t>(raw[i]);
        raw[i] = Half(sycl::bit_cast<float>(uint32_t(v) << 16));
    });
    auto tensor = [&](const std::string& name) { return raw + file.tensors.at(name).begin / 2; };
    auto keep = [&](const std::string& key) {
        const auto& t = file.tensors.at(key);
        auto* dst = memory.alloc<Half>((t.end - t.begin) / 2);
        q.memcpy(dst, tensor(key), t.end - t.begin);
        return dst;
    };
    auto pack = [&](const Half* data, int out, int in, int extra = 0) {
        if (reinterpret_cast<uintptr_t>(data) % alignof(sycl::half4))
            throw std::invalid_argument("Unaligned DSpark projection");
        auto w = draft_op::create(memory, in, out + extra);
        draft_op::pack<true>(q, w, data, out);
        return w;
    };

    model.fc = keep("fc.weight");
    model.hidden = keep("hidden_norm.weight");
    model.norm = keep("norm.weight");
    model.w1 = keep("markov_head.markov_w1.weight");
    model.w2 = keep("markov_head.markov_w2.weight");
    model.confidence = keep("confidence_head.proj.weight");
    model.bias = keep("confidence_head.proj.bias");
    auto* projections = memory.alloc<Half>(Blocks * 2 * KV * Width);
    model.kv = projections;
    for (int i = 0; i < Blocks; ++i) {
        auto& l = model.layers[i];
        const std::string p = "layers." + std::to_string(i) + ".";
        const auto a = p + "self_attn.", b = p + "mlp.";
        l.pre = keep(p + "input_layernorm.weight");
        l.post = keep(p + "post_attention_layernorm.weight");
        l.qnorm = keep(a + "q_norm.weight");
        l.knorm = keep(a + "k_norm.weight");
        l.qkv = pack(tensor(a + "q_proj.weight"), Width, Width, 2 * KV);
        l.proj = pack(tensor(a + "o_proj.weight"), Width, Width);
        Half* kv = projections + i * 2 * KV * Width;
        q.memcpy(kv, tensor(a + "k_proj.weight"), size_t(KV) * Width * 2);
        q.memcpy(kv + KV * Width, tensor(a + "v_proj.weight"), size_t(KV) * Width * 2);
        // Append K/V in packed output-channel order. The full precision
        // copy above is still used to commit the target's accepted rows.
        static_assert(Width % 16 == 0);
        auto tail = l.qkv;
        tail.code += Width * Width / 8;
        tail.scale += Width * Width / 128;
        draft_op::pack<true>(q, tail, kv, 2 * KV);
        const auto* gate = tensor(b + "gate_proj.weight");
        const auto* up = tensor(b + "up_proj.weight");
        if (up != gate + size_t(Width) * Intermediate)
            throw std::invalid_argument("Expected adjacent gate and up in MiniCPM-o DSpark");
        l.up = pack(gate, 2 * Intermediate, Width);
        l.down = pack(tensor(b + "down_proj.weight"), Width, Intermediate);
    }
    q.wait_and_throw();
}

void project(sycl::queue& q, const Half* w, const Half* x, float* y, int k, int n, int m) {
    gemm(q, Op::trans, Op::nontrans, n, m, k, 1.f, w, k, x, k, 0.f, y, n);
}

void rms(sycl::queue& q, const float* x, const Half* w, Half* y, int m, float* res = nullptr, float* fp = nullptr) {
    q.parallel_for(sycl::nd_range<1>(size_t(m) * 256, 256), [=](sycl::nd_item<1> it) {
        const int row = int(it.get_group(0));
        const int l = int(it.get_local_id(0));
        float a[8], s = 0.f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int at = row * Width + 256 * j + l;
            float v = x[at];
            if (res) res[at] = v = v + res[at];
            a[j] = v;
            s = sycl::fma(v, v, s);
        }
        s = sycl::rsqrt(sycl::reduce_over_group(it.get_group(), s, sycl::plus<float>()) / Width + Epsilon);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int at = row * Width + j * 256 + l;
            const float v = a[j] * s * float(w[j * 256 + l]);
            if (fp)
                fp[at] = v;
            else
                y[at] = Half(v);
        }
    });
}

// Group the Q and KV heads of a proposal in one grid. Commits contain
// only KV heads and can span all five layers of the same target tap.
struct KVPlane {
    const Half* norm;
    Half *key, *value;
};
template <int Planes>
void rotary(sycl::queue& q, const float* x, std::array<KVPlane, Planes> planes, int rows, int pitch, int pos,
            DraftHistory history, const Half* qnorm = nullptr, Half* queries = nullptr) {
    constexpr bool proposal = Planes == 1;
    constexpr int num = proposal ? Heads + KVHeads : Planes * KVHeads;
    constexpr int width = proposal ? QKV : Planes * 2 * KV;
    q.parallel_for(sycl::nd_range<1>(size_t(rows) * num * 128, 128), [=](sycl::nd_item<1> it) {
        const int plane = int(it.get_group(0)) % num, t = int(it.get_group(0)) / num;
        const bool query = proposal && plane < Heads;
        if (!query && proposal && t >= Queries) return;
        const int h = query ? plane : plane % KVHeads;
        const int group = proposal ? 0 : plane / KVHeads;
        const auto& kv = planes[group];
        const Half* knorm = query ? qnorm : kv.norm;
        Half* keys = query ? queries : kv.key;
        Half* values = kv.value;
        const int offset = proposal ? (query ? 0 : Width) : group * 2 * KV;
        const int d = int(it.get_local_linear_id());
        const float* in = x + t * width + offset + h * Dim;
        const float a = in[d], b = in[d + 128];
        const float sum = sycl::reduce_over_group(it.get_group(), a * a + b * b, sycl::plus<float>());
        const float inv = sycl::rsqrt(sum / Dim + Epsilon);
        const float angle = float(history.absolute(pos + t)) * sycl::pow(Theta, -float(d) / 128.f);
        const float c = sycl::cos(angle), s = sycl::sin(angle);
        const float u = a * inv * float(knorm[d]), v = b * inv * float(knorm[d + 128]);
        // Context and proposal share a ring. Rotary positions are absolute.
        // Attention inside this block is non-causal, so a wrapped ring can
        // be read in physical order without copying surviving keys.
        const int cell = history.cell(pos + t, Queries);
        const int at = !query ? (h * pitch + cell) * Dim + d : ((h / Group * rows + t) * Group + h % Group) * Dim + d;
        keys[at] = Half(c * u - s * v);
        keys[at + 128] = Half(c * v + s * u);
        if (!query) {
            values[at] = Half(in[KV + d]);
            values[at + 128] = Half(in[KV + d + 128]);
        }
    });
}

// The transition score at t depends on the token chosen at t-1.
// Keep this small sequential stage on device. Only candidate ids and
// acceptance estimates for one window come back to the host.
void pick(sycl::queue& q, const float* base, const DraftModel& model, int* list, float* values, int* ids, int count,
          const float* hidden, float* probs) {
    const auto* cw = model.confidence;
    const auto* cb = model.bias;
    const auto* w1 = model.w1;
    const auto* w2 = model.w2;
    for (int t = 0; t < count; ++t) {
        q.parallel_for(sycl::nd_range<1>(size_t(Candidates) * 32, 32),
                       [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
                           const int c = int(it.get_group(0));
                           const auto* x = w1 + ids[t] * Rank;
                           const int token = list[t * Candidates + c];
                           const auto* y = w2 + token * Rank;
                           float dot = 0.f;
#pragma unroll
                           for (int i = 0; i < Rank; i += 32) {
                               const int d = i + int(it.get_local_id(0));
                               dot = sycl::fma(float(x[d]), float(y[d]), dot);
                           }
                           dot = sycl::reduce_over_group(it.get_sub_group(), dot, sycl::plus<float>());
                           if (!it.get_local_id(0)) values[c] = base[t * Candidates + c] + dot;
                       });
        q.parallel_for(sycl::nd_range<1>(512, 512), [=](sycl::nd_item<1> it) {
            int id = Vocab;
            float top = -std::numeric_limits<float>::infinity();
            for (int j = int(it.get_local_id(0)); j < Candidates; j += 512)
                if (values[j] > top) {
                    top = values[j];
                    id = list[t * Candidates + j];
                }
            auto g = it.get_group();
            const float best = sycl::reduce_over_group(g, top, sycl::maximum<float>());
            const int next = sycl::reduce_over_group(g, top == best ? id : Vocab, sycl::minimum<int>());
            const int lane = int(it.get_local_id(0));
            float z = 0.f;
#pragma unroll
            for (int i = 0; i < Width; i += 512) z = sycl::fma(hidden[t * Width + i + lane], float(cw[i + lane]), z);
            if (lane < Rank) z = sycl::fma(float(w1[ids[t] * Rank + lane]), float(cw[Width + lane]), z);
            z = sycl::reduce_over_group(g, z, sycl::plus<float>());
            if (!lane) {
                ids[t + 1] = next < Vocab ? next : 0;
                probs[t] = 1.f / (1.f + sycl::exp(-z - float(*cb)));
            }
        });
    }
}
} // namespace

void Draft::check(const std::string& path) {
    inspect(path);
}

struct Draft::Impl {
    sycl::queue& q;
    const Model& target;
    Memory memory;
    DraftModel model;
    draft_op::Projection scratch;
    int pitch;
    DraftHistory history;
    Half *taps, *h, *packed_q, *input;
    Proposal* proposal;
    int* candidates;
    float *x, *tmp, *kv, *hidden, *scores, *ffn, *logits, *values, *subset;
    score::Matrix head{}, hx{};

    Impl(sycl::queue& queue, const Model& base, const std::string& path, int ctx, int rows)
        : q(queue), target(base), memory(q), pitch((std::min(History, ctx) + Queries + 31) & ~31) {
        if (rows < MaxStep) throw std::invalid_argument("DSpark needs at least 8 rows");
        load(q, memory, path, model);
        for (auto& l : model.layers) {
            l.key = memory.alloc<Half>(size_t(KV) * pitch);
            l.value = memory.alloc<Half>(size_t(KV) * pitch);
        }
        taps = memory.alloc<Half>(size_t(std::min(rows, History)) * BaseWidth);
        const size_t part = std::max(Step, std::min(1024, rows));
        h = memory.alloc<Half>(part * Width);
        hidden = memory.alloc<float>(part * Width);
        kv = memory.alloc<float>(part * Blocks * 2 * KV);
        x = memory.alloc<float>(Step * Width);
        tmp = memory.alloc<float>(Step * Width);
        packed_q = memory.alloc<Half>(Step * Width);
        scores = memory.alloc<float>((History / 64 + 1) * Heads * Step * (Dim + 2));

        ffn = memory.alloc<float>(Step * 2 * Intermediate);
        input = memory.alloc<Half>(Step * Width);
        subset = memory.alloc<float>(size_t(Candidates) * Guesses);
        head = score::weights(q, memory, target.head.raw);
        hx = {memory.alloc<int>(Width * 8 / 4), memory.alloc<float>(Width * 16 / score::Group)};
        q.memset(hx.blocks, 0, Width * 8);
        q.memset(hx.d, 0, Width * 16 / score::Group * sizeof(float));
        logits = memory.alloc<float>(size_t(Vocab) * Guesses);
        proposal = memory.alloc<Proposal>(1);
        candidates = memory.alloc<int>(Guesses * Candidates);
        values = memory.alloc<float>(Candidates);
        scratch = draft_op::create(memory, Intermediate, 16, false);
        // Proposals reuse the commit scratch for QKV and the inactive
        // MLP workspace for split-K partials. The queue is in order.
        static_assert(Blocks * 2 * KV >= QKV && 2 * Intermediate >= QKV * 4);

        q.wait_and_throw();
        std::fprintf(stderr, "MiniCPM-o VL DSpark: %zu MiB, at most %d draft tokens\n", memory.bytes() >> 20, Guesses);
    }
};

Draft::Draft(sycl::queue& q, const Model& model, const std::string& path, int ctx, int chunk)
    : impl(std::make_unique<Impl>(q, model, path, ctx, chunk)) {}
Draft::~Draft() = default;

void Draft::prompt(int n) {
    impl->history = DraftHistory::prompt(n);
}
void Draft::tap(int layer, const float* src, int rows, int offset) {
    // Post-block taps from layers 3, 11, 19, 27 and 35
    if (layer % 8 != 3) return;
    const auto history = impl->history;
    const int first = history.before(offset);
    const int kept = history.before(offset + rows) - first;
    if (!kept) return;
    Half* out = impl->taps + (layer / 8) * Width;
    // All generated rows and any prompt panel inside one contiguous run
    // copy directly. No sampled-row lookup is needed for those panels.
    const auto* in = reinterpret_cast<const sycl::float4*>(src);
    auto* packed = reinterpret_cast<sycl::half4*>(out);
    impl->q.parallel_for(sycl::range<1>(size_t(kept) * Width / 4), [=](sycl::id<1> idx) {
        const int row = int(idx[0]) / (Width / 4), col = int(idx[0]) % (Width / 4);
        const int r = rows == kept ? row : history.absolute(first + row) - offset;
        packed[row * (BaseWidth / 4) + col] = in[r * (Width / 4) + col].convert<Half>();
    });
}

void Draft::commit(int offset, int rows) {
    auto& d = *impl;
    // Only the accepted prefix is committed. The target owns a separate
    // full-context cache, so suffix rejection cannot change draft history.
    const int start = d.history.before(offset);
    rows = d.history.before(offset + rows) - start;
    offset = start;
    constexpr int outputs = Blocks * 2 * KV;
    std::array<KVPlane, Blocks> planes;
    for (int i = 0; i < Blocks; i++) {
        auto& l = d.model.layers[i];
        planes[i] = {l.knorm, l.key, l.value};
    }
    for (int first = 0; first < rows; first += 1024) {
        const int m = std::min(1024, rows - first);
        project(d.q, d.model.fc, d.taps + size_t(first) * BaseWidth, d.hidden, BaseWidth, Width, m);
        rms(d.q, d.hidden, d.model.hidden, d.h, m);
        project(d.q, d.model.kv, d.h, d.kv, Width, outputs, m);
        rotary<Blocks>(d.q, d.kv, planes, m, d.pitch, offset + first, d.history);
    }
}

int Draft::propose(int32_t token, int32_t* block, int at, int limit) {
    auto& d = *impl;
    auto& q = d.q;
    if (limit < 2 || limit > MaxStep) throw std::invalid_argument("Invalid DSpark width");
    at -= d.history.removed;
    const int count = limit - 1;
    auto* ids = d.proposal->ids;
    q.parallel_for(sycl::range<1>(Step), [=](sycl::id<1> i) { ids[i] = i[0] ? Mask : token; });
    kernels::iq_embed_rows(12, d.target.embedding, kernels::iq_row_bytes(12, Width), ids, Step, Width, d.x, &q);
    auto packed = [&](draft_op::Projection w, const Half* input, float* out) {
        auto a = d.scratch;
        a.k = w.k;
        if (input) draft_op::pack<false>(q, a, input, 16);
        if (w.cols == 2 * Intermediate)
            draft_op::run<1>(q, w, a, out, nullptr);
        else
            draft_op::run<4>(q, w, a, out, d.ffn);
    };
    rms(q, d.x, d.model.layers[0].pre, d.h, Step);
    for (int i = 0; i < Blocks; ++i) {
        const auto& l = d.model.layers[i];
        packed(l.qkv, d.h, d.kv);
        rotary<1>(q, d.kv, {KVPlane{l.knorm, l.key, l.value}}, Step, d.pitch, at, d.history, l.qnorm, d.packed_q);
        draft_heads(q, d.packed_q, l.key, l.value, d.input, d.scores, std::min(at, d.history.limit()), d.pitch);
        packed(l.proj, d.input, d.tmp);
        rms(q, d.tmp, l.post, d.h, Step, d.x);
        packed(l.up, d.h, d.ffn);
        draft_op::pack_swiglu(q, d.scratch, d.ffn);
        packed(l.down, nullptr, d.tmp);
        // Consume each MLP residual in the next normalization, including
        // the final one where only the scored rows need to be written.
        if (i + 1 < Blocks) rms(q, d.tmp, d.model.layers[i + 1].pre, d.h, Step, d.x);
    }
    rms(q, d.tmp, d.model.norm, nullptr, count, d.x, d.tmp);
    score::input(q, d.tmp, d.hx, count);
    score::project(q, d.head, d.hx, d.logits, count);
    score::rerank(q, d.target.head.raw, d.logits, d.hx, d.candidates, d.subset, count, Candidates);
    pick(q, d.subset, d.model, d.candidates, d.values, ids, count, d.tmp, d.proposal->confidence);
    Proposal ret;
    q.memcpy(&ret, d.proposal, sizeof(ret)).wait_and_throw();
    std::copy_n(ret.ids, count + 1, block);
    // Conditional draft confidences give the expected accepted prefix.
    // Compare tokens per unit of work. On B70 the first row including
    // drafting costs about six incremental rows (4K and 32K profiles).
    constexpr float base_cost = 6.f;
    int best = 1;
    float length = 1.f, survival = 1.f, merit = 1.f / base_cost;
    for (int i = 0; i < count; i++) {
        survival *= ret.confidence[i];
        length += survival;
        const float value = length / (base_cost + 1.f + float(i));
        if (value > merit) {
            best = i + 2;
            merit = value;
        }
    }
    return best;
}
} // namespace strata::minicpmo
