// Muse Glimmer 1.5 DFlash-2, included inside muse_impl.cuh's anonymous namespace.
// Algorithm reference: Francesco Moca's MIT-licensed Gufo extension,
// franzmoca/muse-glimmer-gufo-extension@ba4ba6727473771e0e7956dd0dfa69ec6d1c5caf
// (see LICENSE.gufo). This path uses GGUF, Strata projections and wave32, no WMMA.
#pragma once

namespace df {
constexpr int N = 6656, F = 19968, H = 32, HK = 8, D = 128, Q = H * D, KV = HK * D;
constexpr int Layers = 5, Vocab = 202048, Block = 16, Window = 2048, Ring = Window + Block;
constexpr int Groups = N / 16, Rank = 256, Top = 16;
constexpr int32_t MaskToken = 201818;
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

// Query row sees [pos + row + 1 - window, pos + 16).
// A wave computes one score at a time, then the block reduces over the interval.
__global__ void attend(const float* query, const __half* kc, const __half* vc, float* y, int pos) {
    __shared__ float scores[Ring], scratch[kThreads];
    const int row = blockIdx.y, h = blockIdx.x, head = h / (H / HK);
    const int tid = threadIdx.x, lane = tid & 31;
    const int begin = pos + row >= Window ? pos + row + 1 - Window : 0, len = pos + Block - begin;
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
__global__ void project_bf16(const uint16_t* w, const float* x, float* y, int rows) {
    const int o = blockIdx.x * 4 + threadIdx.x / 32, lane = threadIdx.x & 31;
    float sums[Block] = {};
    for (int i = lane; i < N; i += 32) {
        const float a = __uint_as_float((uint32_t) w[o * N + i] << 16);
#pragma unroll
        for (int t = 0; t < Block; ++t) sums[t] += a * x[t * N + i];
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
    const State& state;
    strata::GgufFile file;
    std::map<std::string, Tensor> weights;
    Tensor fuse[df::Layers];
    const uint16_t *predecessor = nullptr, *successor = nullptr;
    std::vector<DevBuf> allocations;
    float *context = nullptr, *partial = nullptr, *x = nullptr, *h = nullptr, *y = nullptr, *dyn = nullptr;
    float *q = nullptr, *k = nullptr, *v = nullptr, *att = nullptr, *gate = nullptr, *up = nullptr, *ff = nullptr;
    float *logits = nullptr, *condition = nullptr;
    __half *kc[df::Layers] = {}, *vc[df::Layers] = {};
    df::Candidate *parts = nullptr, *top = nullptr;
    int capacity = 0;
    std::vector<int> target_layers;
    strata::museglimmer::DraftSpan span;
    size_t bytes = 0;

    template<class T> T* alloc(size_t n) {
        DevBuf buf = dev_alloc_bytes(sizeof(T) * n, false);
        T* p = buf.as<T>();
        allocations.push_back(std::move(buf));
        bytes += sizeof(T) * n;
        return p;
    }
    DFlash(const DFlash&) = delete;
    DFlash& operator=(const DFlash&) = delete;
    ~DFlash() = default;

    [[noreturn]] static void fail(const std::string& msg) {
        throw std::runtime_error("strata-muse: DFlash-2: " + msg);
    }

    const uint8_t* load(const std::string& name, int type, std::vector<uint64_t> shape, bool host = false) {
        const auto* ti = file.find(name);
        if (!ti || ti->shape != shape || ti->type != (uint32_t) type)
            fail("missing or incompatible tensor " + name);
        const uint64_t file_sz = file.file_size();
        const uint64_t data_off = file.data_start();
        if (file_sz < data_off)
            fail("corrupt GGUF data offset for " + name);
        const uint64_t payload = file_sz - data_off;
        const uint64_t size = strata::tensor_payload_bytes(*ti);
        if (size == 0 || ti->offset > payload || size > payload - ti->offset)
            fail("tensor payload out of bounds for " + name);
        size_t rb = 0;
        if (shape.size() >= 2) {
            rb = row_bytes_of(type, (int64_t) shape[0]);
            if (!check_tensor_geometry(size, rb, shape))
                fail("invalid row geometry or payload size for " + name);
        }
        const uint8_t* src = file.tensor_data(*ti);
        if (host) return src;
        auto* d = alloc<uint8_t>((size_t) size);
        CK(cudaMemcpy(d, src, (size_t) size, cudaMemcpyHostToDevice));
        weights[name] = Tensor{d, nullptr, type, std::vector<int64_t>(shape.begin(), shape.end()), rb};
        return d;
    }
    const float* norm(const std::string& name) const {
        return (const float*) weights.at(name).d;
    }
    void project(const std::string& name, const float* input, float* output, int n = df::Block) const {
        const Tensor& w = weights.at(name);
        if (w.type == T_BF16 && w.shape[0] == df::N && n == df::Block) {
            const int out = (int) w.shape[1];
            df::project_bf16<<<out / 4, 128>>>((const uint16_t*) w.d, input, output, out);
            CK(cudaGetLastError());
        } else gemm_rows(state, w, input, output, n);
    }

    DFlash(const Model& m, const State& st, const std::string& path)
        : target(m), state(st), file(path), capacity((int) st.xqb_rows) {
        using namespace df;
        static_assert(kThreads == D, "one thread per attention head element");
        if (capacity < Block || capacity > 65535 || m.n_embd != N || m.n_ff != F ||
            m.n_vocab != Vocab || m.n_layers != 52 || m.n_head != H || m.head_dim != D ||
            m.n_head_kv <= 0 || m.n_head % m.n_head_kv != 0)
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
        expect("dflash.attention.causal", 0);
        expect("dflash.rope.freq_base", 500000);
        expect("dflash.conv_kernel_size", 2);
        expect("dflash.conv_group_size", 16);
        expect("dflash.selector_rank", Rank);
        expect("dflash.selector_top_k", Top);
        expect("tokenizer.ggml.mask_token_id", MaskToken);
        const auto* swa = file.get("dflash.attention.sliding_window_pattern");
        if (!swa || swa->type != strata::MetaType::ARRAY || swa->items.size() != Layers ||
            swa->count != swa->items.size())
            fail("incompatible SWA pattern");
        for (int l = 0; l < Layers; ++l)
            if (!swa->items[l].num()) fail("unexpected SWA");
        const auto* taps = file.get("dflash.target_layers");
        if (!taps) {
            target_layers = {2, 14, 26, 38, 50};
        } else {
            if (taps->type != strata::MetaType::ARRAY || taps->items.size() != Layers ||
                taps->count != taps->items.size())
                fail("incompatible dflash.target_layers array");
            target_layers.reserve(Layers);
            for (int l = 0; l < Layers; ++l) {
                int64_t val = 0;
                std::string err;
                if (!read_meta_int(taps->items[l], "dflash.target_layers", 1, m.n_layers, val, err))
                    fail(err);
                target_layers.push_back((int) val);
            }
        }
        if (target_layers.size() != Layers)
            fail("incompatible target layer count");
        for (int l = 0; l < Layers; ++l) {
            const int tl = target_layers[l];
            if (tl < 1 || tl > m.n_layers || (l > 0 && tl <= target_layers[l - 1]))
                fail("dflash.target_layers out of bounds or unsorted");
        }

        // Split fc into five input slices. Each slice begins on a Q4_K block
        // boundary, so no dequantization or full-width activation scratch is needed.
        const uint8_t* src = load("fc.weight", T_Q4_K, {N * Layers, N}, true);
        const size_t stride = row_bytes_of(T_Q4_K, N);
        std::vector<uint8_t> slice(stride * N);
        for (int l = 0; l < Layers; ++l) {
            for (int j = 0; j < N; ++j)
                std::memcpy(slice.data() + j * stride, src + (j * Layers + l) * stride, stride);
            auto* p = alloc<uint8_t>(slice.size());
            CK(cudaMemcpy(p, slice.data(), slice.size(), cudaMemcpyHostToDevice));
            fuse[l] = Tensor{p, nullptr, T_Q4_K, {N, N}, stride};
            load(L(l, "attn_q.weight"), T_Q4_K, {N, Q});
            load(L(l, "attn_k.weight"), T_Q4_K, {N, KV});
            load(L(l, "attn_v.weight"), T_Q4_K, {N, KV});
            load(L(l, "attn_output.weight"), T_Q4_K, {Q, N});
            load(L(l, "ffn_gate.weight"), T_Q4_K, {N, F});
            load(L(l, "ffn_up.weight"), T_Q4_K, {N, F});
            load(L(l, "ffn_down.weight"), T_Q4_K, {F, N});
            load(L(l, "attn_q_norm.weight"), T_F32, {D});
            load(L(l, "attn_k_norm.weight"), T_F32, {D});
            for (auto prefix : {"attn_", "ffn_"}) {
                const std::string base = L(l, prefix);
                load(base + "norm.weight", T_F32, {N});
                load(base + "conv_base", T_F32, {N, 2, 2});
                load(base + "conv_proj.weight", T_BF16, {N, 4 * Groups});
            }
            kc[l] = alloc<__half>(Ring * KV);
            vc[l] = alloc<__half>(Ring * KV);
        }
        load("output_norm.weight", T_F32, {N});
        load("enc.output_norm.weight", T_F32, {N});
        load("selector_hidden.weight", T_BF16, {N, Rank});
        predecessor = (const uint16_t*) load("selector_predecessor.weight", T_BF16, {Rank, Vocab}, true);
        successor = (const uint16_t*) load("selector_successor.weight", T_BF16, {Rank, Vocab}, true);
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
        // GGUF names the *input* of the next layer (1-based). We see the current 0-based layer's output.
        int part = -1;
        for (int i = 0; i < (int) target_layers.size(); ++i) {
            if (layer + 1 == target_layers[i]) {
                part = i;
                break;
            }
        }
        if (part < 0) return;
        if (n < 1 || n > capacity || pos < 0 || pos != span.end)
            fail("noncontiguous target positions or invalid batch");
        gemm_rows(state, fuse[part], residual, part ? partial : context, n);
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

    std::vector<int> propose(int anchor, int pos, int requested) {
        using namespace df;
        if (anchor < 0 || anchor >= Vocab || pos < 0 || pos != span.end)
            fail("invalid anchor or rewind");
        const int count = std::min<int>(Block - 1, requested);
        if (count < 1) return {};
        // Rejected target suffix and old mask rows are overwritten in the ring.
        // Never shorten the mask block: attention inside the block is bidirectional.
        span.record(pos + Block);  // mask writes extend beyond the verified positions
        embed(target, anchor, x);
        embed(target, MaskToken, x + N);
        repeat_mask<<<(Block - 2) * N / 256, 256>>>(x);
        auto enter = [&](const std::string& base) {
            k_rms<<<Block, kThreads>>>(x, norm(base + "norm.weight"), h, N, Eps);
            project(base + "conv_proj.weight", h, dyn);
            conv<<<Block * N / 256, 256>>>(h, norm(base + "conv_base"), dyn, y, 0);
        };
        auto leave = [&](const std::string& base) {
            conv<<<Block * N / 256, 256>>>(h, norm(base + "conv_base"), dyn, y, 1);
            k_add<<<Block * N / 256, 256>>>(x, y, Block * N);
        };
        for (int l = 0; l < Layers; ++l) {
            enter(L(l, "attn_"));
            project(L(l, "attn_q.weight"), y, q);
            append(l, y, pos, Block);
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
        k_rms<<<Block, kThreads>>>(x, norm("output_norm.weight"), h, N, Eps);
        project("selector_hidden.weight", h, condition);
        gemm_rows(state, target.W("output.weight"), h + N, logits, count);
        // On gfx1030, applying the target scale and softcap here slowed all four
        // code and prose cases in docs/bench-results/glimmer-hip-gfx1030-128k.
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
            float best = -INFINITY;
            int token = -1;
            for (int i = 0; i < Top; ++i) {
                const Candidate c = candidates[t * Top + i];
                if (c.id < 0 || c.id >= Vocab) return {};  // verify the target anchor alone
                float score = c.score;
                for (int r = 0; r < Rank; ++r)
                    score += cond[t * Rank + r] * bf16(prev[r]) * bf16(successor[c.id * Rank + r]);
                if (!std::isfinite(score)) return {};
                if (score > best) {
                    best = score;
                    token = c.id;
                }
            }
            ids.push_back(token);
            anchor = token;
        }
        return ids;
    }
};
