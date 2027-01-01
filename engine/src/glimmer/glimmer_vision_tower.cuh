// engine/src/glimmer/glimmer_vision_tower.cuh - the picture encoder's layers on the card, CUDA and HIP.
// Included inside vision_cuda by glimmer_vision_cuda.cu and hip/glimmer_vision_hip.cu, after their matrix and attention kernels.
// Same steps in FP32 as the per-operation path; only the first patches go to the card and only the embeddings come back.

namespace {

struct TowerBuffer {   // freed after every picture
    float* p = nullptr;
    size_t cap = 0;
    ~TowerBuffer() { if (p) (void)cudaFree(p); }
};

// y = (x - mean) / std * w + b per row; without w: x / rms (the norm after the projector). x == y is allowed.
__global__ void __launch_bounds__(256) tower_norm(const float* x, const float* w, const float* b, float* y, int H, float eps) {
    __shared__ double red[256];
    const int tid = static_cast<int>(threadIdx.x);
    const size_t row = static_cast<size_t>(blockIdx.x) * static_cast<size_t>(H);
    const auto total = [&](double v) {
        red[tid] = v;
        __syncthreads();
        for (int s = 128; s > 0; s >>= 1) {
            if (tid < s) red[tid] += red[tid + s];
            __syncthreads();
        }
        const double r = red[0];
        __syncthreads();
        return r;
    };
    double mean = 0.0;
    if (w) {
        double sum = 0.0;
        for (int i = tid; i < H; i += 256) sum += static_cast<double>(x[row + i]);
        mean = total(sum) / static_cast<double>(H);
    }
    double sq = 0.0;
    for (int i = tid; i < H; i += 256) {
        const double d = static_cast<double>(x[row + i]) - mean;
        sq += d * d;
    }
    const float inv = 1.0f / sqrtf(static_cast<float>(total(sq) / static_cast<double>(H)) + eps);
    const float m = static_cast<float>(mean);
    for (int i = tid; i < H; i += 256) y[row + i] = w ? (x[row + i] - m) * inv * w[i] + b[i] : x[row + i] * inv;
}

// y = y0 + x + bias; y0 is y itself for the residual, else nothing. gelu applies to the sum.
__global__ void tower_add(float* y, const float* x, const float* bias, bool residual, bool gelu, int N, size_t total) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total) return;
    float v = x[i] + (bias ? bias[i % static_cast<size_t>(N)] : 0.0f);
    if (gelu) v = 0.5f * v * (1.0f + erff(v * 0.70710678118654752440f));
    y[i] = residual ? y[i] + v : v;
}

// 2D RoPE in place: the first half of every head turns with the column, the second with the row. One pair per thread.
__global__ void tower_rope(float* q, const float* rcos, const float* rsin, const int* win_to_raster, int P, int H, int D, int grid_w) {
    const int quarter = D >> 2;
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= static_cast<size_t>(P) * static_cast<size_t>(H >> 1)) return;
    const int t = static_cast<int>(i / static_cast<size_t>(H >> 1));
    const int r = win_to_raster ? win_to_raster[t] : t;
    const int pair = static_cast<int>(i % static_cast<size_t>(H >> 1));
    const int in_head = pair % (2 * quarter);
    const int at = (in_head < quarter ? r % grid_w : r / grid_w) * quarter + in_head % quarter;
    float* v = q + static_cast<size_t>(t) * static_cast<size_t>(H) + 2 * pair;
    const float a = v[0], b = v[1], c = rcos[at], s = rsin[at];
    v[0] = a * c - b * s;
    v[1] = a * s + b * c;
}

// M x M patches into one token, channel outermost: y[tok][c * M * M + s]
__global__ void tower_merge(const float* x, float* y, const int* raster_to_win, int grid_w, int H, int M, size_t total) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const int width = M * M * H, nx = grid_w / M;
    const int tok = static_cast<int>(i / static_cast<size_t>(width)), col = static_cast<int>(i % static_cast<size_t>(width));
    const int s = col % (M * M);
    const int raster_row = (tok / nx * M + s / M) * grid_w + (tok % nx * M + s % M);
    const size_t row = static_cast<size_t>(raster_to_win ? raster_to_win[raster_row] : raster_row);
    y[i] = x[row * static_cast<size_t>(H) + static_cast<size_t>(col / (M * M))];
}

} // namespace

bool encode_tower(const TowerView& tw, const float* x_host, float* emb_host,
                  const std::function<const uint16_t*(const TowerMatrix&)>& host_rows,
                  const std::function<bool()>& stop) {
    const int P = tw.grid_w * tw.grid_h, H = tw.n_embd, I = tw.n_ff, D = H / tw.n_head, M = tw.merge;
    const int n_tok = P / (M * M);
    if (D > 128 || (D & 3) != 0) return false;
    std::lock_guard<std::mutex> lock(g_vis_mu);
    const int target_dev = (tw.device >= 0) ? tw.device : 0;
    (void)cudaSetDevice(target_dev);

    // Layer vectors and the RoPE table of this picture, sent once.
    std::vector<float> vecs;
    const auto put = [&](const float* v, int n) {
        const size_t at = vecs.size();
        if (v) vecs.insert(vecs.end(), v, v + n); else vecs.insert(vecs.end(), static_cast<size_t>(n), 0.0f);
        return at;
    };
    const int rope_n = std::max(tw.grid_w, tw.grid_h) * (D >> 2);
    const size_t v_cos = put(tw.rope_cos, rope_n), v_sin = put(tw.rope_sin, rope_n);
    const size_t v_post = put(tw.post_w, H);
    put(tw.post_b, H);
    const size_t v_layers = vecs.size();
    for (int l = 0; l < tw.n_layers; ++l) {
        const TowerLayer& L = tw.layers[l];
        for (const float* v : {L.ln1_w, L.ln1_b, L.ln2_w, L.ln2_b, L.q.bias, L.k.bias, L.v.bias, L.out.bias, L.down.bias}) put(v, H);
        put(L.up.bias, I);
    }

    // #11287: Group patches into contiguous 32x32 windows when grid exceeds 32 on either axis.
    constexpr int kWin = 32;
    const bool use_windows = (tw.grid_w > kWin || tw.grid_h > kWin);
    std::vector<int> win_to_raster, raster_to_win;
    std::vector<std::pair<int, int>> windows;
    std::vector<float> x_win_host;
    if (use_windows) {
        win_to_raster.reserve(static_cast<size_t>(P));
        raster_to_win.resize(static_cast<size_t>(P), 0);
        for (int wy = 0; wy < tw.grid_h; wy += kWin) {
            const int wh = std::min(kWin, tw.grid_h - wy);
            for (int wx = 0; wx < tw.grid_w; wx += kWin) {
                const int ww = std::min(kWin, tw.grid_w - wx);
                const int woff = static_cast<int>(win_to_raster.size());
                for (int dy = 0; dy < wh; ++dy) {
                    for (int dx = 0; dx < ww; ++dx) {
                        const int r = (wy + dy) * tw.grid_w + (wx + dx);
                        raster_to_win[static_cast<size_t>(r)] = static_cast<int>(win_to_raster.size());
                        win_to_raster.push_back(r);
                    }
                }
                windows.push_back({woff, wh * ww});
            }
        }
        x_win_host.resize(static_cast<size_t>(P) * static_cast<size_t>(H));
        for (int i = 0; i < P; ++i) {
            std::memcpy(x_win_host.data() + static_cast<size_t>(i) * H,
                        x_host + static_cast<size_t>(win_to_raster[static_cast<size_t>(i)]) * H,
                        static_cast<size_t>(H) * sizeof(float));
        }
    }

    // x and a hold [P, H]; w holds Q, K and V, or the wide FFN rows, or the projector's rows.
    const size_t n = static_cast<size_t>(P) * static_cast<size_t>(H);
    const size_t tok = static_cast<size_t>(n_tok);
    const size_t wide = std::max({3 * n, static_cast<size_t>(P) * static_cast<size_t>(I),
                                  tok * static_cast<size_t>(tw.mm[0].n_out + tw.mm[1].n_out + tw.mm[2].n_out)});
    TowerBuffer buf;
    const size_t largest = kTowerExpands ? static_cast<size_t>(std::max(H, I)) * static_cast<size_t>(H) : 0;
    const size_t perm_floats = use_windows ? static_cast<size_t>(2 * P) : 0;
    if (!grow_f32_buf(buf.p, buf.cap, 2 * n + wide + vecs.size() + largest + perm_floats, kStreamReserveBytes)) return false;
    float* const x = buf.p;
    float* const a = x + n;
    float* const w = a + n;
    float* const vec = w + wide;
    float* const expand = largest ? vec + vecs.size() : nullptr;
    int* const d_w2r = use_windows ? reinterpret_cast<int*>(vec + vecs.size() + largest) : nullptr;
    int* const d_r2w = use_windows ? (d_w2r + P) : nullptr;
    if (cudaMemcpy(x, use_windows ? x_win_host.data() : x_host, n * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(vec, vecs.data(), vecs.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ||
        (use_windows &&
         (cudaMemcpy(d_w2r, win_to_raster.data(), static_cast<size_t>(P) * sizeof(int), cudaMemcpyHostToDevice) != cudaSuccess ||
          cudaMemcpy(d_r2w, raster_to_win.data(), static_cast<size_t>(P) * sizeof(int), cudaMemcpyHostToDevice) != cudaSuccess))) {
        (void)cudaGetLastError();
        return false;
    }

    const auto blocks = [](size_t c) { return static_cast<unsigned>((c + 255) / 256); };
    const auto norm = [&](const float* src, size_t at, float* dst) {
        tower_norm<<<static_cast<unsigned>(P), 256>>>(src, vec + at, vec + at + H, dst, H, tw.eps);
    };
    const auto mul = [&](const TowerMatrix& m, const float* src, float* dst, int T) {
        const uint16_t* d_w = card_weight_locked(m.key, m.n_in, m.n_out, [&] { return host_rows(m); });
        if (!d_w) return false;
        return tower_multiply(d_w, T == P ? expand : nullptr, src, dst, m.n_in, m.n_out, T);
    };
    const auto add = [&](float* dst, const float* src, const float* bias, bool residual, bool gelu, int N, int T) {
        const size_t c = static_cast<size_t>(T) * static_cast<size_t>(N);
        tower_add<<<blocks(c), 256>>>(dst, src, bias, residual, gelu, N, c);
    };

    float *q = w, *k = w + n, *v = w + 2 * n;
    for (int l = 0; l < tw.n_layers; ++l) {
        if (stop()) return false;
        const TowerLayer& L = tw.layers[l];
        const size_t at = v_layers + static_cast<size_t>(l) * static_cast<size_t>(9 * H + I);
        const auto lv = [&](int i) { return vec + at + static_cast<size_t>(i) * static_cast<size_t>(H); };
        norm(x, at, a);
        if (!mul(L.q, a, q, P) || !mul(L.k, a, k, P) || !mul(L.v, a, v, P)) return false;
        add(q, q, lv(4), false, false, H, P);
        add(k, k, lv(5), false, false, H, P);
        add(v, v, lv(6), false, false, H, P);
        tower_rope<<<blocks(n / 2), 256>>>(q, vec + v_cos, vec + v_sin, d_w2r, P, H, D, tw.grid_w);
        tower_rope<<<blocks(n / 2), 256>>>(k, vec + v_cos, vec + v_sin, d_w2r, P, H, D, tw.grid_w);
        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(D));
        const bool is_global = !use_windows || (((l + 1) % 4) == 0) || (l == tw.n_layers - 1);
        if (is_global) {
            if (!tower_attention(q, k, v, a, w + 3 * n, wide - 3 * n, P, H, D, tw.n_head, attn_scale)) return false;
        } else {
            for (const auto& win : windows) {
                const size_t woff_f = static_cast<size_t>(win.first) * static_cast<size_t>(H);
                if (!tower_attention(q + woff_f, k + woff_f, v + woff_f, a + woff_f,
                                     w + 3 * n, wide - 3 * n, win.second, H, D, tw.n_head, attn_scale)) return false;
            }
        }
        if (!mul(L.out, a, w, P)) return false;
        add(x, w, lv(7), true, false, H, P);
        norm(x, at + 2 * static_cast<size_t>(H), a);
        if (!mul(L.up, a, w, P)) return false;
        add(w, w, lv(9), false, true, I, P);
        if (!mul(L.down, w, a, P)) return false;
        add(x, a, lv(8), true, false, H, P);
        if (cudaGetLastError() != cudaSuccess || cudaDeviceSynchronize() != cudaSuccess) return false;
    }

    norm(x, v_post, x);
    tower_merge<<<blocks(n), 256>>>(x, a, d_r2w, tw.grid_w, H, M, n);
    float* const h0 = w;
    float* const h1 = h0 + tok * static_cast<size_t>(tw.mm[0].n_out);
    float* const emb = h1 + tok * static_cast<size_t>(tw.mm[1].n_out);
    if (!mul(tw.mm[0], a, h0, n_tok)) return false;
    add(h0, h0, nullptr, false, true, tw.mm[0].n_out, n_tok);
    if (!mul(tw.mm[1], h0, h1, n_tok)) return false;
    add(h1, h1, nullptr, false, true, tw.mm[1].n_out, n_tok);
    if (!mul(tw.mm[2], h1, emb, n_tok)) return false;
    tower_norm<<<static_cast<unsigned>(n_tok), 256>>>(emb, nullptr, nullptr, emb, tw.mm[2].n_out, 1e-5f);
    return cudaGetLastError() == cudaSuccess &&
           cudaMemcpy(emb_host, emb, tok * static_cast<size_t>(tw.mm[2].n_out) * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess;
}
