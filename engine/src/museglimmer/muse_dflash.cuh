// Muse Glimmer 1.5 DFlash-2, included inside muse_impl.cuh's anonymous namespace.
// Algorithm reference: Francesco Moca's MIT-licensed Gufo extension,
// franzmoca/muse-glimmer-gufo-extension@ba4ba6727473771e0e7956dd0dfa69ec6d1c5caf
// (see LICENSE.gufo). This path uses GGUF, Strata projections and wave32, no WMMA.
#pragma once

namespace df {
constexpr int N = 6656, F = 19968, H = 32, HK = 8, D = 128, Q = H * D, KV = HK * D;
constexpr int Layers = 5, Vocab = 202048, Block = 16, Window = 2048, Ring = Window + Block;
constexpr int Groups = N / 16, Rank = 256, Top = 16;
constexpr float Eps = 1e-5f;

__global__ void repeat_mask(float* x) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    x[2 * N + idx] = x[N + idx % N];
}

__global__ void neox(float* a, int pos) {
    // The GGUF assistant keeps HF's split halves. Only the target uses adjacent pairs.
    const int i = threadIdx.x;
    float* p = a + (blockIdx.y * gridDim.x + blockIdx.x) * D + i;
    const float theta = (pos + (int) blockIdx.y) * powf(500000.f, -2.f * i / D);
    const float x = *p, y = p[D / 2], c = cosf(theta), s = sinf(theta);
    *p = c * x - s * y;
    p[D / 2] = s * x + c * y;
}

// All 16 queries see the SAME interval [anchor + 1 - window, anchor + 16).
// A wave computes one score at a time, then the block reduces over the interval.
__global__ void attend(const float* query, const __half* kc, const __half* vc, float* y, int pos) {
    __shared__ float scores[Ring], scratch[kThreads];
    const int row = blockIdx.y, h = blockIdx.x, head = h / (H / HK);
    const int tid = threadIdx.x, lane = tid & 31;
    // llama.cpp's SWA mask keeps keys with (pos + row) - k < Window: each block row starts its own window
    const int first = pos + row + 1 - Window;
    const int begin = first > 0 ? first : 0, len = pos + Block - begin;
    const int qoff = (row * H + h) * D;
    float values[4];
    for (int j = 0; j < 4; ++j) values[j] = query[qoff + lane + 32 * j];
    float mx = -INFINITY;
    for (int i = tid / 32; i < len; i += kThreads / 32) {
        const int off = (begin + i) % Ring * KV + head * D;
        float dot = 0;
        for (int j = 0; j < 4; ++j) dot += values[j] * __half2float(kc[off + lane + 32 * j]);
        for (int s = 16; s; s >>= 1) dot += __shfl_down_sync(0xffffffffu, dot, s);
        if (lane == 0) {
            const float score = dot * (1.f / sqrtf((float) D));
            scores[i] = score;
            mx = fmaxf(mx, score);
        }
    }
    mx = block_max(mx, scratch);
    float total = 0.f;
    for (int i = tid; i < len; i += kThreads) total += (scores[i] = expf(scores[i] - mx));
    total = block_sum(total, scratch);
    float acc = 0.f;
    for (int i = 0; i < len; ++i)
        acc += scores[i] * __half2float(vc[(begin + i) % Ring * KV + head * D + tid]);
    y[qoff + tid] = acc / total;
}

// One wave per output channel, reusing each BF16 coefficient across the full block.
__global__ void project_bf16(const uint16_t* w, const float* x, float* y, int in, int rows) {
    const int o = blockIdx.x * 4 + threadIdx.x / 32, lane = threadIdx.x & 31;
    float sums[Block] = {};
    for (int i = lane; i < in; i += 32) {
        const float a = __uint_as_float((uint32_t) w[o * in + i] << 16);
#pragma unroll
        for (int t = 0; t < Block; ++t) sums[t] += a * x[t * in + i];
    }
#pragma unroll
    for (int t = 0; t < Block; ++t) {
        float sum = sums[t];
        for (int s = 16; s; s >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, s);
        if (lane == 0) y[t * rows + o] = sum;
    }
}

__global__ void conv(const float* x, const float* base, const float* dyn, float* y, int side) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int i = idx % N, t = idx / N;
    const int a = side * 2 * N + i, b = (4 * t + 2 * side) * Groups + i / 16;
    float z = x[idx] * (base[a] + dyn[b]);
    if (t) z += x[idx - N] * (base[a + N] + dyn[b + Groups]);
    y[idx] = z;
}

// Partition the vocabulary across blocks. Copying each local top-16 to the host
// would cost a large readback. Instead run a second device-level merge.
struct Candidate { float score; int id; };
__device__ bool better(Candidate a, Candidate b) {
    return a.score > b.score || (a.score == b.score && a.id < b.id);
}
constexpr int Chunks = 32;
template<bool First>
__global__ void top16(const float* scores, const Candidate* parts, Candidate* out) {
    constexpr int Threads = 256;
    __shared__ Candidate wave[Threads];
    const int t = threadIdx.x, row = blockIdx.y;
    Candidate best[Top];
    for (int j = 0; j < Top; ++j) best[j] = {-INFINITY, Vocab};
    const int limit = First ? Vocab : Chunks * Top;
    for (int i = blockIdx.x * Threads + t; i < limit; i += gridDim.x * Threads) {
        Candidate v = First ? Candidate{scores[row * Vocab + i], i} : parts[row * Chunks * Top + i];
        if (!better(v, best[Top - 1])) continue;
#pragma unroll
        for (int j = 0; j < Top; ++j) {
            if (better(v, best[j])) {
                const Candidate tmp = best[j];
                best[j] = v;
                v = tmp;
            }
        }
    }
    int cursor = 0;
    for (int j = 0; j < Top; ++j) {
        wave[t] = best[cursor];
        __syncthreads();
        for (int step = Threads / 2; step; step >>= 1) {
            if (t < step && better(wave[t + step], wave[t])) wave[t] = wave[t + step];
            __syncthreads();
        }
        if (t == 0) out[(row * gridDim.x + blockIdx.x) * Top + j] = wave[0];
        if (wave[0].id == best[cursor].id) ++cursor;
        __syncthreads();
    }
}
} // namespace df

struct DFlash {
    const Model& target;
    strata::GgufFile file;
    std::map<std::string, Tensor> weights;
    Tensor fuse[df::Layers];
    const uint16_t *predecessor, *successor;
    std::vector<void*> allocations;
    float *context, *partial, *x, *h, *y, *dyn, *q, *k, *v, *att, *gate, *up, *ff, *logits, *condition;
    __half *kc[df::Layers], *vc[df::Layers];
    df::Candidate *parts, *top;
    std::vector<uint16_t> predecessor_host, successor_host;
    bool selector = true;   // DFlash2's selector lattice; a DFlash1 draft (no selector tensors) proposes from the lm-head logits
    int mask_id = 201818;
    int capacity;
    strata::museglimmer::DraftSpan span;
    size_t bytes = 0;

    template<class T> T* alloc(size_t n) {
        T* p = nullptr;
        CK(cudaMalloc(&p, sizeof(T) * n));
        allocations.push_back(p);
        bytes += sizeof(T) * n;
        return p;
    }
    DFlash(const DFlash&) = delete;
    DFlash& operator=(const DFlash&) = delete;
    ~DFlash() {
        for (auto p : allocations) (void) cudaFree(p);   // destructor: nothing to report to; HIP marks the type nodiscard
    }

    [[noreturn]] static void fail(const std::string& msg) {
        // muse_abort avoids the exit()-time stdio deadlock; the stdin reader thread may hold a lock.
        const std::string what = "DFlash: " + msg;
        muse_abort(__FILE__, __LINE__, what.c_str());
    }

    static std::vector<uint64_t> trim(std::vector<uint64_t> shape) {
        while (shape.size() > 1 && shape.back() == 1) shape.pop_back();
        return shape;
    }
    static bool same_shape(const std::vector<uint64_t>& a, std::vector<uint64_t> b) { return trim(a) == trim(std::move(b)); }

    const uint8_t* load(const std::string& name, int type, std::vector<uint64_t> shape, bool host = false) {
        const auto* ti = file.find(name);
        if (!ti || !same_shape(ti->shape, shape) || ti->type != (uint32_t) type)
            fail("missing or incompatible tensor " + name);
        const uint8_t* src = file.tensor_data(*ti);
        if (host) return src;
        const size_t size = strata::tensor_payload_bytes(*ti);
        auto* d = alloc<uint8_t>(size);
        CK(cudaMemcpy(d, src, size, cudaMemcpyHostToDevice));
        weights[name] = Tensor{d, nullptr, type, std::vector<int64_t>(shape.begin(), shape.end()),
                               row_bytes_of(type, shape[0])};
        return d;
    }
    // f32 -> bf16, round-to-nearest-even, with a NaN guard (a signaling NaN must not round to inf).
    // Every codebook dtype funnels through this so one value means the same bits whatever the pack holds.
    static uint16_t to_bf16(float v) {
        uint32_t bits;
        std::memcpy(&bits, &v, 4);
        if ((bits & 0x7fffffffu) > 0x7f800000u) bits = (bits & 0x80000000u) | 0x7fc00000u;
        bits += 0x7fffu + ((bits >> 16) & 1u);
        return (uint16_t) (bits >> 16);
    }

    // Q8_0 codebook blocks: fp16 scale then 32 int8 values; the selector multiplies in bf16
    static void dequant_q8_0(const uint8_t* src, uint16_t* dst, size_t count) {
        for (size_t b = 0; b < count / 32; ++b) {
            __half h;
            std::memcpy(&h, src + b * 34, 2);
            const float scale = __half2float(h);
            for (int i = 0; i < 32; ++i)
                dst[b * 32 + i] = to_bf16(scale * (float) (int8_t) src[b * 34 + 2 + i]);
        }
    }

    // the draft's own quant mix: DFlash1 exports use Q6_K where DFlash2 uses Q4_K, and both run on the same kernels
    const uint8_t* load_any(const std::string& name, std::vector<uint64_t> shape) {
        const auto* ti = file.find(name);
        if (!ti || !same_shape(ti->shape, shape)) fail("missing or incompatible tensor " + name);
        const int type = (int) ti->type;
        if ((type != T_Q2_K && type != T_Q3_K && type != T_Q4_0) && type != T_Q4_K && type != T_Q5_K && type != T_Q6_K && type != T_F16 && type != T_BF16 && type != T_Q8_0)
            fail(name + ": unsupported draft type " + ti->type_name());
        return load(name, type, shape);
    }

    const float* norm(const std::string& name) const {
        if (!weights.count(name)) fail("missing weight " + name);
        return (const float*) weights.at(name).d;
    }
    void project(const std::string& name, const float* input, float* output, int n = df::Block) const {
        const Tensor& w = weights.at(name);
        if (w.type == T_BF16 && n == df::Block) {
            const int in = (int) w.shape[0], out = (int) w.shape[1];
            df::project_bf16<<<out / 4, 128>>>((const uint16_t*) w.d, input, output, in, out);
        } else gemm_rows(w, input, output, n);
    }

    DFlash(const Model& m, const std::string& path) : target(m), file(path), capacity((int) g_xqb_rows) {
        using namespace df;
        static_assert(kThreads == D, "one thread per attention head element");
        if (capacity < Block || capacity > 65535 || m.n_embd != N || m.n_ff != F ||
            m.n_vocab != Vocab || m.n_layers != 52)
            fail("requires Muse Glimmer 1.5 30B and batch capacity 16..65535");
        const auto* arch = file.get("general.architecture");
        if (!arch || arch->s != "dflash") fail("expected dflash GGUF");
        auto expect = [&](const char* key, double expected) {
            auto* v = file.get(key);
            if (!v || !v->is_num() || v->num() != expected) fail(std::string("unsupported ") + key);
        };
        expect("dflash.block_count", Layers);
        expect("dflash.block_size", Block);
        expect("dflash.attention.head_count", H);
        expect("dflash.attention.head_count_kv", HK);
        expect("dflash.attention.sliding_window", Window);
        expect("dflash.attention.layer_norm_rms_epsilon", Eps);
        if (const auto* causal = file.get("dflash.attention.causal"); causal && causal->is_num() && causal->num() != 0)
            fail("unsupported dflash.attention.causal");   // DFlash is cache-aware non-causal; the key may simply be absent
        expect("dflash.rope.freq_base", 500000);
        selector = file.find("selector_hidden.weight") != nullptr;
        if (selector) {
            expect("dflash.conv_kernel_size", 2);
            expect("dflash.conv_group_size", 16);
            expect("dflash.selector_rank", Rank);
            expect("dflash.selector_top_k", Top);
        }
        if (const auto* mask = file.get("tokenizer.ggml.mask_token_id"); mask && mask->is_num()) mask_id = (int) mask->num();

        const auto* taps = file.get("dflash.target_layers");
        if (!file.find("fc.weight")) fail("missing fc.weight");
        if (!selector) std::fprintf(stderr, "strata-muse: DFlash-1 draft (no selector); proposals use the target lm head\n");
        const auto* swa = file.get("dflash.attention.sliding_window_pattern");
        if (!taps || taps->items.size() != Layers || !swa || swa->items.size() != Layers)
            fail("incompatible target layer or SWA pattern");
        for (int l = 0; l < Layers; ++l)
            if (taps->items[l].num() != 2 + 12 * l || !swa->items[l].num()) fail("unexpected taps or SWA");

        // Split fc into five input slices. Each slice begins on a quant block
        // boundary, so no dequantization or full-width activation scratch is needed.
        const auto* fc_ti = file.find("fc.weight");
        if (!fc_ti || !same_shape(fc_ti->shape, {N * Layers, N})) fail("missing or incompatible tensor fc.weight");
        const int fc_type = (int) fc_ti->type;
        const uint8_t* src = file.tensor_data(*fc_ti);
        const size_t stride = row_bytes_of(fc_type, N);
        std::vector<uint8_t> slice(stride * N);
        for (int l = 0; l < Layers; ++l) {
            for (int j = 0; j < N; ++j)
                std::memcpy(slice.data() + j * stride, src + (j * Layers + l) * stride, stride);
            auto* p = alloc<uint8_t>(slice.size());
            CK(cudaMemcpy(p, slice.data(), slice.size(), cudaMemcpyHostToDevice));
            fuse[l] = Tensor{p, nullptr, fc_type, {N, N}, stride};
            load_any(L(l, "attn_q.weight"), {N, Q});
            load_any(L(l, "attn_k.weight"), {N, KV});
            load_any(L(l, "attn_v.weight"), {N, KV});
            load_any(L(l, "attn_output.weight"), {Q, N});
            load_any(L(l, "ffn_gate.weight"), {N, F});
            load_any(L(l, "ffn_up.weight"), {N, F});
            load_any(L(l, "ffn_down.weight"), {F, N});
            load(L(l, "attn_q_norm.weight"), T_F32, {D});
            load(L(l, "attn_k_norm.weight"), T_F32, {D});
            for (auto prefix : {"attn_", "ffn_"}) {
                const std::string base = L(l, prefix);
                load(base + "norm.weight", T_F32, {N});
                if (selector) {
                    load(base + "conv_base", T_F32, {N, 2, 2});
                    load_any(base + "conv_proj.weight", {N, 4 * Groups});
                }
            }
            kc[l] = alloc<__half>(Ring * KV);
            vc[l] = alloc<__half>(Ring * KV);
        }
        load("output_norm.weight", T_F32, {N});
        load("enc.output_norm.weight", T_F32, {N});
        if (selector) {
            const auto* hidden = file.find("selector_hidden.weight");
            if (!hidden || !same_shape(hidden->shape, {N, Rank})) fail("missing or incompatible tensor selector_hidden.weight");
            load_any("selector_hidden.weight", {N, Rank});
            auto codebook = [&](const char* name, std::vector<uint16_t>& dst) {
                const auto* ti = file.find(name);
                if (!ti || !same_shape(ti->shape, {Rank, Vocab})) fail("missing or incompatible tensor " + std::string(name));
                dst.resize((size_t) Rank * Vocab);
                const uint8_t* src = file.tensor_data(*ti);
                if (ti->type == T_BF16) {
                    std::memcpy(dst.data(), src, dst.size() * 2);
                } else if (ti->type == T_F32) {
                    for (size_t i = 0; i < dst.size(); ++i) {
                        float v;
                        std::memcpy(&v, src + 4 * i, 4);
                        dst[i] = to_bf16(v);
                    }
                } else if (ti->type == T_Q8_0) {
                    dequant_q8_0(src, dst.data(), dst.size());   // one Q8_0 block per 32 values
                } else {
                    // any quant the tree can dequantize: the selector chain reads BF16 regardless of the pack's dtype
                    std::vector<float> f(dst.size());
                    auto qt = static_cast<strata::quant::Type>(ti->type);
                    if (!strata::quant::dequant_row(qt, src, f.data(), (int64_t) dst.size()))
                        fail(std::string(name) + ": unsupported selector codebook type " + ti->type_name());
                    for (size_t i = 0; i < dst.size(); ++i) dst[i] = to_bf16(f[i]);
                }
            };
            codebook("selector_predecessor.weight", predecessor_host);
            codebook("selector_successor.weight", successor_host);
            predecessor = predecessor_host.data();
            successor = successor_host.data();
        } else {
            predecessor = successor = nullptr;
        }
        context = alloc<float>(capacity * N);
        partial = alloc<float>(capacity * N);
        x = alloc<float>(Block * N);
        h = alloc<float>(Block * N);
        y = alloc<float>(Block * N);
        dyn = alloc<float>(Block * 4 * Groups);
        q = alloc<float>(Block * Q);
        k = alloc<float>(std::min<int>(Ring, capacity) * KV);
        v = alloc<float>(std::min<int>(Ring, capacity) * KV);
        att = alloc<float>(Block * Q);
        gate = alloc<float>(Block * F);
        up = alloc<float>(Block * F);
        ff = alloc<float>(Block * F);
        logits = alloc<float>(Block * Vocab);
        condition = alloc<float>(Block * Rank);
        parts = alloc<Candidate>(Block * Chunks * Top);
        top = alloc<Candidate>(Block * Top);
        std::fprintf(stderr, "strata-muse: DFlash-2 loaded %.1f MiB VRAM, host-mapped selector, block %d\n",
                     bytes / 1048576., Block);
    }

    void append(int l, const float* input, int pos, int n) {
        using namespace df;
        project(L(l, "attn_k.weight"), input, k, n);
        project(L(l, "attn_v.weight"), input, v, n);
        k_qk_norm_b<<<dim3(HK, n), kThreads>>>(k, norm(L(l, "attn_k_norm.weight")), D, HK, Eps);
        neox<<<dim3(HK, n), D / 2>>>(k, pos);
        k_append16_b<<<dim3(KV / 256, n), 256>>>(kc[l], vc[l], k, v, pos, HK, D, Ring);
    }

    void tap(int layer, const float* residual, int pos, int n) {
        using namespace df;
        if (!selector) return;   // DFlash1 conditions on its own attention history, not on target taps
        // GGUF names the *input* of the next layer. We see the current layer's output.
        if (layer < 1 || layer > 49 || (layer - 1) % 12) return;
        const int part = (layer - 1) / 12;
        if (n < 1 || n > capacity || pos < 0 || pos != span.end)
            fail("noncontiguous target positions or invalid batch");
        gemm_rows(fuse[part], residual, part ? partial : context, n);
        if (part) k_add<<<n * N / 256, 256>>>(context, partial, n * N);
        if (part != Layers - 1) return;
        k_rms<<<n, kThreads>>>(context, norm("enc.output_norm.weight"), context, N, Eps);
        // Keep prefill projections batched. A launch must never write two
        // positions into the same ring cell.
        for (int row = 0; row < n; row += Ring) {
            const int count = std::min<int>(Ring, n - row);
            for (int l = 0; l < Layers; ++l) append(l, context + row * N, pos + row, count);
        }
        span.end = pos + n;
        span.record(span.end);
        CK(cudaGetLastError());
    }

    static float bf16(uint16_t value) {
        uint32_t bits = (uint32_t) value << 16;
        float f;
        std::memcpy(&f, &bits, 4);
        return f;
    }

    void layers(int pos, int rows) {
        using namespace df;
        for (int l = 0; l < Layers; ++l) {
            auto enter = [&](const std::string& base) {
                if (!selector) { k_rms<<<Block, kThreads>>>(x, norm(base + "norm.weight"), y, N, Eps); return; }
                k_rms<<<Block, kThreads>>>(x, norm(base + "norm.weight"), h, N, Eps);
                project(base + "conv_proj.weight", h, dyn);
                conv<<<Block * N / 256, 256>>>(h, norm(base + "conv_base"), dyn, y, 0);
            };
            auto leave = [&](const std::string& base) {
                if (!selector) { k_add<<<Block * N / 256, 256>>>(x, h, Block * N); return; }
                conv<<<Block * N / 256, 256>>>(h, norm(base + "conv_base"), dyn, y, 1);
                k_add<<<Block * N / 256, 256>>>(x, y, Block * N);
            };
            enter(L(l, "attn_"));
            project(L(l, "attn_q.weight"), y, q);
            append(l, y, pos, rows);
            k_qk_norm_b<<<dim3(H, Block), kThreads>>>(q, norm(L(l, "attn_q_norm.weight")), D, H, Eps);
            neox<<<dim3(H, Block), D / 2>>>(q, pos);
            attend<<<dim3(H, Block), kThreads>>>(q, kc[l], vc[l], att, pos);
            project(L(l, "attn_output.weight"), att, h);
            leave(L(l, "attn_"));
            enter(L(l, "ffn_"));
            project(L(l, "ffn_gate.weight"), y, gate);
            project(L(l, "ffn_up.weight"), y, up);
            k_swiglu<<<Block * F / 256, 256>>>(gate, up, ff, Block * F);
            project(L(l, "ffn_down.weight"), ff, h);
            leave(L(l, "ffn_"));
        }
    }

    // DFlash1 conditions on its own attention history, so the prompt must pass through the block once.  Feed it in
    // blocks of Block positions, exactly the layout a proposal uses; x rows past rows are discarded rows.
    void ingest(const std::vector<int32_t>& ids, int pos0, const std::function<bool()>& cancel = nullptr) {
        if (selector) return;
        using namespace df;
        for (size_t off = 0; off < ids.size(); off += Block) {
            if (cancel && cancel()) return;
            const int rows = (int) std::min<size_t>(Block, ids.size() - off);
            for (int t = 0; t < Block; ++t) {
                // read_images rewrites image placeholders to -1, and embed(-1) would index the row before
                // token_embd.  Substitute mask_id; the target's own embeddings for those positions are not
                // visible here, so this is an approximation.
                const int32_t id = ids[off + std::min<size_t>(t, rows - 1)];
                embed(target, id < 0 ? mask_id : id, x + (size_t) t * N);
            }
            // Pass Block, not rows: attend() reads the full Block, so every ring cell must be written even
            // when this is a short final block.  The padding rows are embedded, and the first propose
            // overwrites their cells.
            layers((int) off + pos0, Block);
        }
        span.end = pos0 + (int) ids.size();
    }

    // The verifier samples every target row after the sampling penalties (verify_prefix -> sample ->
    // strata::qwen35::apply_penalties in muse_engine.cu), so both chain walks below must rank the same
    // penalized logits: a pure-greedy chain loses at the first row whose natural argmax is a recent
    // reply token, and the whole block rejects there.  penalty_window rebuilds exactly the hist
    // verify_prefix builds (muse_engine.cu:317-335): the last smp.last_n reply tokens, INCLUDING the
    // anchor and every draft already taken in this chain.  The serve loop already ends `history` with
    // the anchor it just emitted; the guard keeps it from being counted twice.
    // (needs strata/qwen35/sampling.hpp at global scope before muse_impl.cuh — muse_engine.cu has it)
    static bool penalties_on(const strata::qwen35::Sampling& smp) {
        return smp.last_n != 0 && (smp.repeat != 1.f || smp.freq != 0.f || smp.present != 0.f);
    }
    static void penalty_window(std::vector<int32_t>& hist, const strata::qwen35::Sampling& smp,
                               const std::vector<int32_t>& history, int anchor) {
        hist.clear();
        const size_t n = smp.last_n < 0 ? history.size() :
                         std::min(history.size(), (size_t) smp.last_n);
        hist.assign(history.end() - n, history.end());
        if (hist.empty() || hist.back() != anchor) hist.push_back(anchor);
    }

    std::vector<int> propose(int anchor, int pos, int requested,
                             const strata::qwen35::Sampling& smp = {},
                             const std::vector<int32_t>& history = {}) {
        using namespace df;
        if (anchor < 0 || anchor >= Vocab || pos < 0 || pos != span.end)
            fail("invalid anchor or rewind");
        const int count = std::min<int>(Block - 1, requested);
        if (count < 1) return {};
        // Rejected target suffix and old mask rows are overwritten in the ring.
        // Never shorten the mask block: attention inside the block is bidirectional.
        span.record(pos + Block);  // mask writes extend beyond the verified positions
        embed(target, anchor, x);
        embed(target, mask_id, x + N);
        repeat_mask<<<(Block - 2) * N / 256, 256>>>(x);
        layers(pos, Block);
        k_rms<<<Block, kThreads>>>(x, norm("output_norm.weight"), h, N, Eps);
        const bool pen = penalties_on(smp);
        std::vector<int32_t> hist;
        std::vector<float> penrow;
        if (pen) {
            penalty_window(hist, smp, history, anchor);
            penrow.resize((size_t) Vocab);
        }
        if (!selector) {
            // DFlash1: the draft proposes through the target's lm head, one greedy chain over the block rows.
            gemm_rows(target.W("output.weight"), h, logits, Block);
            if (target.logit_scale != 1.f) k_scale<<<Block * Vocab / 256, 256>>>(logits, Block * Vocab, target.logit_scale);
            if (target.softcap > 0.f) k_softcap<<<Block * Vocab / 256, 256>>>(logits, Block * Vocab, target.softcap);
            CK(cudaGetLastError());
            std::vector<float> rows((size_t) Block * Vocab);
            CK(cudaMemcpy(rows.data(), logits, rows.size() * sizeof(float), cudaMemcpyDeviceToHost));
            std::vector<int> ids;
            if (std::getenv("MUSE_DFLASH_TRACE")) {
                for (int t = 0; t <= count; ++t) {
                    const float* row = rows.data() + (size_t) t * Vocab;
                    int best = 0; for (int id = 1; id < Vocab; ++id) if (row[id] > row[best]) best = id;
                    std::fprintf(stderr, "  row %d top=%d score=%.3f\n", t, best, row[best]);
                }
            }
            for (int t = 1; t <= count; ++t) {
                const float* row = rows.data() + (size_t) t * Vocab;
                if (pen) {
                    penrow.assign(row, row + Vocab);
                    strata::qwen35::apply_penalties(penrow, smp, hist);   // the verifier's exact transform
                    row = penrow.data();
                }
                int best = 0;
                for (int id = 1; id < Vocab; ++id)
                    if (row[id] > row[best]) best = id;
                ids.push_back(best);
                if (pen) hist.push_back(best);   // the verifier's window grows with each accepted draft
            }
            return ids;
        }
        project("selector_hidden.weight", h, condition);
        gemm_rows(target.W("output.weight"), h + N, logits, count);
        if (target.logit_scale != 1.f) k_scale<<<(count * Vocab + 255) / 256, 256>>>(logits, count * Vocab, target.logit_scale);
        if (target.softcap > 0.f) k_softcap<<<(count * Vocab + 255) / 256, 256>>>(logits, count * Vocab, target.softcap);
        top16<true><<<dim3(Chunks, count), 256>>>(logits, nullptr, parts);
        top16<false><<<dim3(1, count), 256>>>(nullptr, parts, top);
        CK(cudaGetLastError());
        Candidate candidates[Block * Top];
        float cond[Block * Rank];
        CK(cudaMemcpy(candidates, top, count * Top * sizeof(Candidate), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(cond, condition + Rank, count * Rank * sizeof(float), cudaMemcpyDeviceToHost));
        // Walk only the greedy chain. Computing unvisited lattice edges would
        // spend extra memory bandwidth on 15 unused predecessors per position.
        std::vector<int> ids;
        for (int t = 0; t < count; ++t) {
            const uint16_t* prev = predecessor + anchor * Rank;
            if (pen) {
                // Only the Top ids are read back, so filling just those slots of the scratch row and
                // letting apply_penalties walk the window is the verifier's transform, exactly.
                for (int i = 0; i < Top; ++i) {
                    const Candidate c = candidates[t * Top + i];
                    if (c.id < 0 || c.id >= Vocab) fail("invalid draft logit");
                    penrow[(size_t) c.id] = c.score;
                }
                strata::qwen35::apply_penalties(penrow, smp, hist);
            }
            float best = -INFINITY;
            int token = -1;
            for (int i = 0; i < Top; ++i) {
                const Candidate c = candidates[t * Top + i];
                if (c.id < 0 || c.id >= Vocab) fail("invalid draft logit");
                // The penalty is the verifier's transform of the LOGIT (sample -> apply_penalties);
                // the lattice term is the selector's ranking bonus added on top, so a neutral lattice
                // ranks exactly like the penalized argmax verify_prefix checks against.
                float score = pen ? penrow[(size_t) c.id] : c.score;
                for (int r = 0; r < Rank; ++r)
                    score += cond[t * Rank + r] * bf16(prev[r]) * bf16(successor[c.id * Rank + r]);
                if (!std::isfinite(score)) fail("nonfinite selector score");
                if (score > best) {
                    best = score;
                    token = c.id;
                }
            }
            ids.push_back(token);
            if (pen) hist.push_back(token);
            anchor = token;
        }
        return ids;
    }
};

DFlash* g_dflash = nullptr;
