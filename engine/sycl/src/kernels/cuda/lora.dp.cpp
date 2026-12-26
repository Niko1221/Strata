// src/kernels/cuda/lora.dp.cpp - SYCL port of src/kernels/cuda/lora.cu (see include/strata/kernels/lora.hpp).
//
// Two paths for y += B (A x), both reading the request flag on the device:
//   * small (n <= 4 * SMALL_N tokens, the decode and verify windows): h = A x, then y += B h, two kernels
//     through the layer's own h.
//   * tiled (the prompt path): h = X A^T and y += h B^T as two tiled fp32 GEMMs through a per-queue scratch.
#define DPCT_PROFILING_ENABLED
#include <sycl/sycl.hpp>
#include "strata/kprof.hpp"
#include <dpct/dpct.hpp>
#include "strata/sycl_queue.hpp"
#include "strata/kernels/lora.hpp"

#include "strata/kernels/f16_bits.hpp"

#include <algorithm>
#include <map>
#include <mutex>
#include <stdexcept>

namespace strata::kernels {
namespace {

constexpr int SMALL_N = 8;          // tokens per launch pair of the small path
constexpr int DOWN_THREADS = 256;   // A x: one work-group per row of A
constexpr int DOWN_WARPS = DOWN_THREADS / 32;
constexpr int UP_THREADS = 128;     // B h: one output per work-item
constexpr int TILE = 64, TK = 16, TILE_THREADS = 256;
constexpr int kMaxSplits = 32, kSplitBlocks = 512;   // the tiled A x: K split until about this many groups

Lora g_lora;
bool g_on_host = false;
constexpr int kDevices = 64;

struct LayerDev { float* a = nullptr; float* bt = nullptr; float* h = nullptr; };
struct Scratch { float* h = nullptr; int64_t tokens = 0; };
struct DevTables {
    std::vector<LayerDev> layers;
    int* on = nullptr;
    std::map<sycl::queue*, Scratch> scratch;   // per queue; g_scratch_mu
    bool ready() const { return on != nullptr; }
};
DevTables g_dev[kDevices];
struct LayerHost { int64_t rank = 0, n_in = 0, n_out = 0; std::vector<float> a, bt; };
std::vector<LayerHost> g_host;
std::mutex g_scratch_mu;

int cur_device() {
    int d = 0;
    try {
        d = dpct::get_current_device_id();
    } catch (...) {
        d = 0;
    }
    if (d < 0 || d >= kDevices) d = 0;
    return d;
}

void free_tables(DevTables& t, sycl::queue& q) {
    for (LayerDev& l : t.layers) {
        if (l.a) sycl::free(l.a, q);
        if (l.bt) sycl::free(l.bt, q);
        if (l.h) sycl::free(l.h, q);
    }
    if (t.on) sycl::free(t.on, q);
    for (auto& [stream, sc] : t.scratch) {
        if (sc.h) sycl::free(sc.h, q);
    }
    t = DevTables{};
}

bool upload_here(std::string& err) {
    const int dev = cur_device();
    DevTables& t = g_dev[dev];
    if (t.ready()) return true;
    sycl::queue& q = dpct::get_in_order_queue();
    const int flag = g_on_host ? 1 : 0;
    t.layers.assign(g_host.size(), LayerDev{});
    try {
        t.on = sycl::malloc_device<int>(1, q);
        if (!t.on) { err = "lora: device allocation failed"; free_tables(t, q); return false; }
        q.memcpy(t.on, &flag, sizeof(int)).wait();
        for (size_t l = 0; l < g_host.size(); ++l) {
            const LayerHost& h = g_host[l];
            if (h.rank == 0) continue;
            LayerDev& d = t.layers[l];
            d.a = sycl::malloc_device<float>(h.a.size(), q);
            d.bt = sycl::malloc_device<float>(h.bt.size(), q);
            d.h = sycl::malloc_device<float>((size_t) SMALL_N * (size_t) h.rank, q);
            if (!d.a || !d.bt || !d.h) {
                err = "lora: device allocation failed";
                free_tables(t, q);
                return false;
            }
            q.memcpy(d.a, h.a.data(), h.a.size() * sizeof(float)).wait();
            q.memcpy(d.bt, h.bt.data(), h.bt.size() * sizeof(float)).wait();
        }
    } catch (const sycl::exception& e) {
        err = std::string("lora: device allocation failed: ") + e.what();
        free_tables(t, q);
        return false;
    }
    return true;
}

inline float load_x(const float* x, int64_t i) { return x[i]; }
inline float load_x(const uint16_t* x, int64_t i) { return f32_from_f16(x[i]); }

template <typename XT, int NT>
void launch_small(const float* a, const float* bt, float* h_buf, const XT* x, int64_t ldx, float* y, int64_t ldy,
                  int rank, int n_in, int n_out, const int* on, sycl::queue& q) {
    q.submit([&](sycl::handler& cgh) {
        sycl::local_accessor<float, 1> red((size_t) NT * DOWN_WARPS, cgh);
        cgh.parallel_for(
            sycl::nd_range<1>(sycl::range<1>((size_t) rank * DOWN_THREADS), sycl::range<1>(DOWN_THREADS)),
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
                if (*on == 0) return;
                const int r = (int) it.get_group(0);
                const int tid = (int) it.get_local_id(0);
                const int lane = tid & 31;
                const int warp = tid >> 5;
                const float* ar = a + (int64_t) r * n_in;
                float p[NT];
#pragma unroll
                for (int t = 0; t < NT; ++t) p[t] = 0.0f;
#pragma unroll 4
                for (int k = tid; k < n_in; k += DOWN_THREADS) {
                    const float av = ar[k];
#pragma unroll
                    for (int t = 0; t < NT; ++t) p[t] = sycl::fma(av, load_x(x, (int64_t) t * ldx + k), p[t]);
                }
                const sycl::sub_group sg = it.get_sub_group();
#pragma unroll
                for (int t = 0; t < NT; ++t) {
                    float v = p[t];
#pragma unroll
                    for (int o = 16; o > 0; o >>= 1) v += sycl::permute_group_by_xor(sg, v, (unsigned) o);
                    if (lane == 0) red[t * DOWN_WARPS + warp] = v;
                }
                sycl::group_barrier(it.get_group());
                if (tid < NT) {
                    float v = 0.0f;
#pragma unroll
                    for (int w = 0; w < DOWN_WARPS; ++w) v += red[tid * DOWN_WARPS + w];
                    h_buf[tid * rank + r] = v;
                }
            });
    });

    const size_t up_blocks = (size_t) ((n_out + UP_THREADS - 1) / UP_THREADS);
    q.submit([&](sycl::handler& cgh) {
        sycl::local_accessor<float, 1> hs((size_t) NT * (size_t) rank, cgh);
        cgh.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(up_blocks * UP_THREADS), sycl::range<1>(UP_THREADS)),
            [=](sycl::nd_item<1> it) {
                if (*on == 0) return;
                const int tid = (int) it.get_local_id(0);
                for (int i = tid; i < NT * rank; i += UP_THREADS) hs[i] = h_buf[i];
                sycl::group_barrier(it.get_group());
                const int o = (int) it.get_group(0) * UP_THREADS + tid;
                if (o >= n_out) return;
                float acc[NT];
#pragma unroll
                for (int t = 0; t < NT; ++t) acc[t] = 0.0f;
#pragma unroll 8
                for (int r = 0; r < rank; ++r) {
                    const float bv = bt[(int64_t) r * n_out + o];
#pragma unroll
                    for (int t = 0; t < NT; ++t) acc[t] = sycl::fma(bv, hs[t * rank + r], acc[t]);
                }
#pragma unroll
                for (int t = 0; t < NT; ++t) y[(int64_t) t * ldy + o] += acc[t];
            });
    });
}

template <typename XT, bool W_NK>
void launch_tiled(const XT* X, int64_t ldx, const float* W, int64_t ldw, float* C, int64_t ldc, int T, int N, int K,
                  int kc, int64_t split_stride, int add, const int* on, int splits, sycl::queue& q) {
    const size_t gx = (size_t) ((N + TILE - 1) / TILE);
    const size_t gy = (size_t) ((T + TILE - 1) / TILE);
    const size_t gz = (size_t) splits;
    q.submit([&](sycl::handler& cgh) {
        sycl::local_accessor<float, 1> xs((size_t) TK * (TILE + 1), cgh);
        sycl::local_accessor<float, 1> ws((size_t) TK * (TILE + 1), cgh);
        cgh.parallel_for(
            sycl::nd_range<3>(sycl::range<3>(gz, gy, gx * TILE_THREADS), sycl::range<3>(1, 1, TILE_THREADS)),
            [=](sycl::nd_item<3> it) {
                if (*on == 0) return;
                const int z = (int) it.get_group(0);
                const int by = (int) it.get_group(1);
                const int bx = (int) it.get_group(2);
                const int tid = (int) it.get_local_id(2);
                const int kb = z * kc;
                const int ke = kb + kc < K ? kb + kc : K;
                float* Cz = C + (int64_t) z * split_stride;
                const int t0 = by * TILE;
                const int n0 = bx * TILE;
                const int tx = tid % 16;
                const int ty = tid / 16;
                float acc[4][4] = {};
                for (int k0 = kb; k0 < ke; k0 += TK) {
                    for (int i = tid; i < TILE * TK; i += TILE_THREADS) {
                        const int row = i / TK, kk = i % TK, k = k0 + kk;
                        const int t = t0 + row, nn = n0 + row;
                        xs[kk * (TILE + 1) + row] = (t < T && k < ke) ? load_x(X, (int64_t) t * ldx + k) : 0.0f;
                        if constexpr (W_NK) {
                            ws[kk * (TILE + 1) + row] = (nn < N && k < ke) ? W[(int64_t) nn * ldw + k] : 0.0f;
                        }
                    }
                    if constexpr (!W_NK) {
                        for (int i = tid; i < TILE * TK; i += TILE_THREADS) {
                            const int kk = i / TILE, col = i % TILE, k = k0 + kk, nn = n0 + col;
                            ws[kk * (TILE + 1) + col] = (nn < N && k < ke) ? W[(int64_t) k * ldw + nn] : 0.0f;
                        }
                    }
                    sycl::group_barrier(it.get_group());
#pragma unroll
                    for (int kk = 0; kk < TK; ++kk) {
                        float xv[4], wv[4];
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            xv[i] = xs[kk * (TILE + 1) + ty + 16 * i];
                            wv[i] = ws[kk * (TILE + 1) + tx + 16 * i];
                        }
#pragma unroll
                        for (int i = 0; i < 4; ++i)
#pragma unroll
                            for (int j = 0; j < 4; ++j) acc[i][j] = sycl::fma(xv[i], wv[j], acc[i][j]);
                    }
                    sycl::group_barrier(it.get_group());
                }
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int t = t0 + ty + 16 * i;
                    if (t >= T) continue;
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const int nn = n0 + tx + 16 * j;
                        if (nn >= N) continue;
                        float* c = Cz + (int64_t) t * ldc + nn;
                        *c = add ? *c + acc[i][j] : acc[i][j];
                    }
                }
            });
    });
}

void launch_sum(const float* part, int splits, int64_t count, float* out, const int* on, sycl::queue& q) {
    const size_t blocks = (size_t) ((count + 255) / 256);
    q.submit([&](sycl::handler& cgh) {
        cgh.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(blocks * 256), sycl::range<1>(256)),
            [=](sycl::nd_item<1> it) {
                if (*on == 0) return;
                const int64_t i = (int64_t) it.get_global_id(0);
                if (i >= count) return;
                float v = 0.0f;
                for (int z = 0; z < splits; ++z) v += part[z * count + i];
                out[i] = v;
            });
    });
}

template <typename XT>
void apply(int64_t layer, const XT* x, int64_t ldx, int64_t n, float* y, int64_t ldy, void* stream) {
    if (!g_lora.covers(layer) || n < 1) return;
    DevTables& t = g_dev[cur_device()];
    if (!t.ready()) throw std::runtime_error("lora_apply: the adapter is not on this device (lora_replicate)");
    const LayerHost& h = g_host[(size_t) layer];
    const LayerDev& d = t.layers[(size_t) layer];
    sycl::queue* q = strata::q_of(stream);
    if (ldx == 0) ldx = h.n_in;
    if (ldy == 0) ldy = h.n_out;
    if (n <= 4 * SMALL_N) {
        for (int64_t t0 = 0; t0 < n; t0 += SMALL_N) {
            const int nb = (int) std::min<int64_t>(SMALL_N, n - t0);
            const XT* xt = x + t0 * ldx;
            float* yt = y + t0 * ldy;
            const int R = (int) h.rank, I = (int) h.n_in, O = (int) h.n_out;
            switch (nb) {
            case 1: launch_small<XT, 1>(d.a, d.bt, d.h, xt, ldx, yt, ldy, R, I, O, t.on, *q); break;
            case 2: launch_small<XT, 2>(d.a, d.bt, d.h, xt, ldx, yt, ldy, R, I, O, t.on, *q); break;
            case 3: launch_small<XT, 3>(d.a, d.bt, d.h, xt, ldx, yt, ldy, R, I, O, t.on, *q); break;
            case 4: launch_small<XT, 4>(d.a, d.bt, d.h, xt, ldx, yt, ldy, R, I, O, t.on, *q); break;
            case 5: launch_small<XT, 5>(d.a, d.bt, d.h, xt, ldx, yt, ldy, R, I, O, t.on, *q); break;
            case 6: launch_small<XT, 6>(d.a, d.bt, d.h, xt, ldx, yt, ldy, R, I, O, t.on, *q); break;
            case 7: launch_small<XT, 7>(d.a, d.bt, d.h, xt, ldx, yt, ldy, R, I, O, t.on, *q); break;
            default: launch_small<XT, 8>(d.a, d.bt, d.h, xt, ldx, yt, ldy, R, I, O, t.on, *q); break;
            }
        }
    } else {
        if (!g_on_host) return;
        float* hs = nullptr;
        {
            std::lock_guard<std::mutex> lock(g_scratch_mu);
            Scratch& sc = t.scratch[q];
            if (sc.tokens < n) {
                q->wait();
                if (sc.h) sycl::free(sc.h, *q);
                sc = Scratch{};
                sc.h = sycl::malloc_device<float>((size_t) (kMaxSplits + 1) * (size_t) n * (size_t) g_lora.rank_max, *q);
                if (!sc.h) throw std::runtime_error("lora_apply: scratch allocation failed");
                sc.tokens = n;
            }
            hs = sc.h;
        }
        const int64_t tiles = ((h.rank + TILE - 1) / TILE) * ((n + TILE - 1) / TILE);
        const int64_t slabs = (h.n_in + TK - 1) / TK;
        const int splits = (int) std::max<int64_t>(
            1, std::min<int64_t>({(int64_t) kMaxSplits, (kSplitBlocks + tiles - 1) / tiles, slabs / 8}));
        const int kc = (int) (((slabs + splits - 1) / splits) * TK);
        const int64_t count = n * h.rank;
        float* hsum = hs + (int64_t) splits * count;
        launch_tiled<XT, true>(x, ldx, d.a, h.n_in, hs, h.rank, (int) n, (int) h.rank, (int) h.n_in, kc, count, 0, t.on,
                               splits, *q);
        launch_sum(hs, splits, count, hsum, t.on, *q);
        launch_tiled<float, false>(hsum, h.rank, d.bt, h.n_out, y, ldy, (int) n, (int) h.n_out, (int) h.rank,
                                   (int) h.rank, 0, 1, t.on, 1, *q);
    }
}

}  // namespace

const Lora& lora() { return g_lora; }

bool lora_upload(const std::vector<LoraLayerHost>& layers, std::string& err) {
    return lora_upload(layers, (int64_t) layers.size(), err);
}

bool lora_upload(const std::vector<LoraLayerHost>& layers, int64_t n_layers, std::string& err) {
    if (g_lora.loaded) { err = "lora: an adapter is already loaded"; return false; }
    if (n_layers < 1 || layers.size() % (size_t) n_layers != 0 ||
        layers.size() > (size_t) n_layers * (size_t) LoraTarget::kCount) {
        err = "lora: " + std::to_string(layers.size()) + " slots for " + std::to_string((long long) n_layers) + " layers";
        return false;
    }
    g_host.assign(layers.size(), LayerHost{});
    Lora l;
    l.n_layers = n_layers;
    l.adapted.assign(layers.size(), false);
    l.n_out.assign(layers.size(), 0);
    for (size_t i = 0; i < layers.size(); ++i) {
        const LoraLayerHost& src = layers[i];
        if (src.rank == 0) continue;
        if (src.rank < 0 || src.rank > kLoraMaxRank || src.n_in < 1 || src.n_out < 1 ||
            src.a.size() != (size_t) (src.rank * src.n_in) || src.b.size() != (size_t) (src.n_out * src.rank)) {
            err = "lora: bad tables for slot " + std::to_string(i);
            g_host.clear();
            return false;
        }
        LayerHost& h = g_host[i];
        h.rank = src.rank; h.n_in = src.n_in; h.n_out = src.n_out;
        h.a = src.a;
        h.bt.resize(src.b.size());
        for (int64_t o = 0; o < src.n_out; ++o)
            for (int64_t r = 0; r < src.rank; ++r) h.bt[(size_t) (r * src.n_out + o)] = src.b[(size_t) (o * src.rank + r)];
        l.adapted[i] = true;
        l.n_out[i] = src.n_out;
        l.rank_max = std::max(l.rank_max, src.rank);
    }
    if (l.rank_max == 0) { err = "lora: the adapter covers no projection"; g_host.clear(); return false; }
    g_on_host = true;
    if (!upload_here(err)) { g_host.clear(); return false; }
    l.loaded = true;
    g_lora = l;
    return true;
}

bool lora_add_rows(LoraTarget dst, LoraTarget src, const std::vector<int32_t>& rows, std::string& err) {
    if (!g_lora.covers(src)) return true;
    const int64_t ds = g_lora.slot(dst), ss = g_lora.slot(src);
    if (ds < 0 || ds >= (int64_t) g_host.size() || ds == ss) { err = "lora: no slot for the rows"; return false; }
    const LayerHost& sh = g_host[(size_t) ss];
    if (g_lora.covers(ds)) {
        if (g_host[(size_t) ds].n_out == (int64_t) rows.size()) return true;
        err = "lora: the draft head's rows differ from the first drafter's";
        return false;
    }
    LayerHost h;
    h.rank = sh.rank; h.n_in = sh.n_in; h.n_out = (int64_t) rows.size();
    h.a = sh.a;
    h.bt.resize((size_t) (h.rank * h.n_out));
    for (int64_t i = 0; i < h.n_out; ++i) {
        const int32_t row = rows[(size_t) i];
        if (row < 0 || row >= sh.n_out) {
            err = "lora: row " + std::to_string(row) + " is past the head's " + std::to_string(sh.n_out);
            return false;
        }
        for (int64_t r = 0; r < h.rank; ++r) h.bt[(size_t) (r * h.n_out + i)] = sh.bt[(size_t) (r * sh.n_out + row)];
    }
    const int prev = cur_device();
    for (int d = 0; d < kDevices; ++d) {
        DevTables& t = g_dev[d];
        if (!t.ready()) continue;
        try {
            dpct::select_device(d);
            sycl::queue& q = dpct::get_in_order_queue();
            LayerDev& ld = t.layers[(size_t) ds];
            ld.a = sycl::malloc_device<float>(h.a.size(), q);
            ld.bt = sycl::malloc_device<float>(h.bt.size(), q);
            ld.h = sycl::malloc_device<float>((size_t) SMALL_N * (size_t) h.rank, q);
            if (!ld.a || !ld.bt || !ld.h) {
                dpct::select_device(prev);
                err = "lora: device allocation failed (draft head rows)";
                return false;
            }
            q.memcpy(ld.a, h.a.data(), h.a.size() * sizeof(float)).wait();
            q.memcpy(ld.bt, h.bt.data(), h.bt.size() * sizeof(float)).wait();
        } catch (const sycl::exception& e) {
            dpct::select_device(prev);
            err = std::string("lora: device allocation failed (draft head rows): ") + e.what();
            return false;
        }
    }
    dpct::select_device(prev);
    g_host[(size_t) ds] = std::move(h);
    g_lora.adapted[(size_t) ds] = true;
    g_lora.n_out[(size_t) ds] = (int64_t) rows.size();
    return true;
}

bool lora_replicate(std::string& err) { return !g_lora.loaded || upload_here(err); }

void lora_set_enabled(bool on) {
    if (!g_lora.loaded || on == g_on_host) return;
    const int prev = cur_device();
    const int v = on ? 1 : 0;
    for (int d = 0; d < kDevices; ++d) {
        if (!g_dev[d].ready()) continue;
        dpct::select_device(d);
        dpct::get_current_device().queues_wait_and_throw();
        dpct::get_in_order_queue().memcpy(g_dev[d].on, &v, sizeof(int)).wait();
    }
    dpct::select_device(prev);
    g_on_host = on;
}

bool lora_enabled() { return g_lora.loaded && g_on_host; }

uint64_t lora_device_bytes(const std::vector<LoraLayerHost>& layers) {
    uint64_t b = sizeof(int);
    for (const LoraLayerHost& l : layers) b += (uint64_t) (l.a.size() + l.b.size() + SMALL_N * l.rank) * sizeof(float);
    return b;
}

uint64_t lora_device_bytes() {
    uint64_t b = sizeof(int);
    for (const LayerHost& l : g_host) b += (uint64_t) (l.a.size() + l.bt.size() + SMALL_N * l.rank) * sizeof(float);
    return b;
}

void lora_apply(int64_t layer, const float* x, int64_t ldx, int64_t n, float* y, int64_t ldy, void* stream) {
    apply<float>(layer, x, ldx, n, y, ldy, stream);
}

void lora_apply_f16(int64_t layer, const uint16_t* x, int64_t ldx, int64_t n, float* y, int64_t ldy, void* stream) {
    apply<uint16_t>(layer, x, ldx, n, y, ldy, stream);
}

void lora_apply_group(const LoraGroupItem* items, int count, const float* x, int64_t ldx, int64_t n, void* stream) {
    for (int i = 0; i < count; ++i) apply<float>(items[i].slot, x, ldx, n, items[i].y, items[i].ldy, stream);
}

}  // namespace strata::kernels
