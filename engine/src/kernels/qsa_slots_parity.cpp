// src/kernels/qsa_slots_parity.cpp - STRATA_QSA_SLOTS: a batch window's block scores, top-k and attention as one
// launch over rows of different slots (qsa_block_scores_slots, qsa_block_topk over the rows, qsa_decode_attn_slots)
// against one call per row, as verify.cpp makes them without the switch.  Every slot has its own indexer keys, page
// table and K/V pools (fp16, int8, q4_0 and int8-K/q4_0-V) and its own context length; scores, selected ids and the
// attention output must be bitwise identical.  Synthetic data, no model.  Run it once more with
// STRATA_ATTN_LANECELL=1 for the lane-cell kernels.  Where a launcher declines by design (STRATA_SCORES_MULTI=0, the
// pre-sm_75 attention, the gfx906 query swizzle) the engine keeps its per-row calls and the test skips (77).
#include "strata/kernels/kv_q4.hpp"
#include "strata/kernels/kv_q8.hpp"
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"
#include "strata/kernels/qsa_select.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

namespace k = strata::kernels;
namespace {

void ck(cudaError_t e) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA: %s\n", cudaGetErrorString(e));
        std::exit(2);
    }
}
template <typename T> T* up(const std::vector<T>& h) {
    T* d = nullptr;
    ck(cudaMalloc(&d, h.size() * sizeof(T)));
    ck(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice));
    return d;
}
template <typename T> std::vector<T> down(const T* d, size_t n) {
    std::vector<T> h(n);
    ck(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost));
    return h;
}
// a finite fp16 of magnitude 2^-5 .. 2^2
uint16_t rnd_half(std::mt19937& r) {
    const uint32_t x = r();
    return (uint16_t) (((x & 1u) << 15) | ((10u + (x >> 1) % 7u) << 10) | ((x >> 4) & 0x3ffu));
}

struct Slot {
    float *pooled = nullptr, *dead = nullptr;
    int32_t* page_table = nullptr;
    void* bufs[6] = {};
    k::QsaAttnPools pools;
};

Slot make_slot(int fmt, const k::QsaShapes& s, int64_t max_blocks, int64_t max_cells, std::mt19937& r) {
    Slot sl;
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> pooled((size_t) (max_blocks * s.idx_dim)), dead((size_t) s.idx_dim);
    for (auto& v : pooled) v = nd(r);
    for (auto& v : dead) v = nd(r);
    sl.pooled = up(pooled);
    sl.dead = up(dead);
    const int64_t pages = (max_cells + s.page_size - 1) / s.page_size;
    std::vector<int32_t> pt((size_t) pages);
    std::iota(pt.begin(), pt.end(), 0);
    std::shuffle(pt.begin(), pt.end(), r);
    for (int i = 0; i < 3; ++i) pt[(size_t) (r() % pages)] = -1;   // a few non-resident pages (masked cells)
    sl.page_table = up(pt);
    sl.pools.page_table = sl.page_table;
    const size_t rows = (size_t) (pages * s.n_head_kv * s.page_size), hd = (size_t) s.head_dim;
    auto halves = [&](size_t n) { std::vector<uint16_t> h(n); for (auto& v : h) v = rnd_half(r); return h; };
    auto codes = [&](size_t n) { std::vector<int8_t> h(n); for (auto& v : h) v = (int8_t) (r() & 0xff); return h; };
    auto q4 = [&](size_t n_rows) {
        std::vector<uint8_t> h(n_rows * (size_t) k::kv_q4_bytes_per_head((int) hd, k::Q4Mode::kUniform));
        k::block_q4_0* b = reinterpret_cast<k::block_q4_0*>(h.data());
        for (size_t i = 0; i < h.size() / sizeof(k::block_q4_0); ++i) {
            b[i].d = rnd_half(r);
            for (auto& q : b[i].qs) q = (uint8_t) (r() & 0xff);
        }
        return h;
    };
    if (fmt == 0) {
        sl.pools.k_pool = (const uint16_t*) (sl.bufs[0] = up(halves(rows * hd)));
        sl.pools.v_pool = (const uint16_t*) (sl.bufs[1] = up(halves(rows * hd)));
    } else if (fmt == 1 || fmt == 3) {
        sl.pools.k_q = (const int8_t*) (sl.bufs[0] = up(codes(rows * hd)));
        sl.pools.k_scale = (const uint16_t*) (sl.bufs[1] = up(halves(rows * hd / k::KV_Q8_GROUP)));
        if (fmt == 1) {
            sl.pools.v_q = (const int8_t*) (sl.bufs[2] = up(codes(rows * hd)));
            sl.pools.v_scale = (const uint16_t*) (sl.bufs[3] = up(halves(rows * hd / k::KV_Q8_GROUP)));
        } else {
            sl.pools.v_q4 = (const uint8_t*) (sl.bufs[2] = up(q4(rows)));
        }
    } else {
        sl.pools.k_q4 = (const uint8_t*) (sl.bufs[0] = up(q4(rows)));
        sl.pools.v_q4 = (const uint8_t*) (sl.bufs[1] = up(q4(rows)));
    }
    return sl;
}

void free_slot(Slot& sl) {
    ck(cudaFree(sl.pooled)); ck(cudaFree(sl.dead)); ck(cudaFree(sl.page_table));
    for (void* b : sl.bufs) if (b) ck(cudaFree(b));
}

enum Result { kPass, kFail, kSkip };

// one case: `m` rows of different slots, KV format `fmt`, contexts `ctx[i]`
Result check(int fmt, int m, const int64_t* ctx, uint32_t seed) {
    const k::QsaShapes s = k::qsa_real_shapes();
    const int64_t cap = k::qsa_selection_width(k::kTopkMaxCells, s);
    const int64_t max_cells = *std::max_element(ctx, ctx + m);
    const int64_t max_blocks = max_cells / s.idx_block + 2;
    const int64_t NH = s.n_head, HD = s.head_dim, QI = s.idx_n_head * s.idx_dim;
    const int64_t sf = (int64_t) k::qsa_decode_attn_scratch_floats(cap, s);
    std::mt19937 r(seed);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<Slot> slots;
    for (int i = 0; i < m; ++i) {
        slots.push_back(make_slot(fmt == 4 ? 1 : fmt, s, max_blocks, max_cells, r));
#if defined(STRATA_KV_FP8)
        if (fmt == 4) slots.back().pools.fp8 = true;
#endif
    }
    std::vector<float> qidx((size_t) (m * QI)), qcur((size_t) (m * NH * HD));
    for (auto& v : qidx) v = nd(r);
    for (auto& v : qcur) v = nd(r);
    std::vector<int32_t> steps((size_t) (m * k::kStepCount));
    for (int i = 0; i < m; ++i) k::qsa_step_fill(steps.data() + i * k::kStepCount, ctx[i] - 1, s);
    float* d_qidx = up(qidx);
    float* d_qcur = up(qcur);
    int32_t* d_steps = up(steps);
    float *sc[2], *scratch[2], *attn[2];
    int32_t* sel[2];
    for (int v = 0; v < 2; ++v) {
        ck(cudaMalloc(&sc[v], (size_t) (m * max_blocks) * 4));
        ck(cudaMalloc(&sel[v], (size_t) (m * cap) * 4));
        ck(cudaMalloc(&scratch[v], (size_t) (m * sf) * 4));
        ck(cudaMalloc(&attn[v], (size_t) (m * NH * HD) * 4));
        ck(cudaMemset(sc[v], 0, (size_t) (m * max_blocks) * 4));
        ck(cudaMemset(sel[v], 0, (size_t) (m * cap) * 4));
        ck(cudaMemset(attn[v], 0, (size_t) (m * NH * HD) * 4));
    }
    // 0: one call per row (verify.cpp's batch-window loop)
    for (int t = 0; t < m; ++t) {
        k::qsa_block_scores(slots[t].pooled, slots[t].dead, d_qidx + t * QI, d_steps + t * k::kStepCount, 1,
                            max_blocks, s, sc[0] + t * max_blocks, nullptr);
        k::qsa_block_topk(sc[0] + t * max_blocks, d_steps + t * k::kStepCount, 1, max_blocks, cap, s, sel[0] + t * cap,
                          nullptr);
        k::qsa_decode_attn_batch(d_qcur + t * NH * HD, slots[t].pools, sel[0] + t * cap, d_steps + t * k::kStepCount,
                                 cap, s, scratch[0] + t * sf, attn[0] + t * NH * HD, 1, nullptr);
    }
    // 1: one launch per step over the rows
    const float* pooled[k::kQsaAttnMaxSlots];
    const float* dead[k::kQsaAttnMaxSlots];
    k::QsaAttnSlotPools px;
    for (int t = 0; t < m; ++t) { pooled[t] = slots[t].pooled; dead[t] = slots[t].dead; px.p[t] = slots[t].pools; }
    // a declined launch is no failure: the engine runs the per-row calls there (STRATA_SCORES_MULTI=0, the pre-sm_75
    // attention, the gfx906 query swizzle)
    Result res = kPass;
    for (int base = 0; base < m; base += 8) {
        const int count = std::min(8, m - base);
        if (!k::qsa_block_scores_slots(pooled + base, dead + base, d_qidx + base * QI,
                                       d_steps + base * k::kStepCount, count, max_blocks, s, sc[1] + base * max_blocks, nullptr)) {
            std::puts("SKIP: qsa_block_scores_slots declined"); res = kSkip; break;
        }
    }
    if (res == kPass) {
        k::qsa_block_topk(sc[1], d_steps, m, max_blocks, cap, s, sel[1], nullptr);
        if (!k::qsa_decode_attn_slots(d_qcur, px, sel[1], d_steps, cap, s, scratch[1], attn[1], m, nullptr)) {
            std::puts("SKIP: qsa_decode_attn_slots declined (the pre-sm_75 or gfx906 query-swizzle attention); the "
                      "engine keeps the per-row calls");
            res = kSkip;
        }
    }
    ck(cudaDeviceSynchronize());
    bool ok = res == kPass;
    if (ok && m > 8 && fmt == 1) {
        const char* flag = std::getenv("STRATA_QSA_ATTN_BATCH64");
        if (flag && std::strcmp(flag, "1") == 0) {
            auto mixed = px;
            mixed.p[1].k_q4 = reinterpret_cast<const uint8_t*>(mixed.p[1].k_q);
            if (k::qsa_decode_attn_slots(d_qcur, mixed, sel[1], d_steps, cap, s, scratch[1], attn[1], m, nullptr)) {
                std::fprintf(stderr, "FAIL: mixed KV modes were not declined\n"); ok = false;
            }
        }
    }
    const auto s0 = down(sc[0], (size_t) (m * max_blocks)), s1 = down(sc[1], (size_t) (m * max_blocks));
    const auto i0 = down(sel[0], (size_t) (m * cap)), i1 = down(sel[1], (size_t) (m * cap));
    const auto a0 = down(attn[0], (size_t) (m * NH * HD)), a1 = down(attn[1], (size_t) (m * NH * HD));
    for (int t = 0; t < m && ok; ++t) {
        const int64_t nb = steps[(size_t) (t * k::kStepCount + k::kStepNBid)] + 1;
        const int64_t w = steps[(size_t) (t * k::kStepCount + k::kStepWidth)];
        const char* what = nullptr;
        if (std::memcmp(&s0[(size_t) (t * max_blocks)], &s1[(size_t) (t * max_blocks)], (size_t) nb * 4)) what = "scores";
        else if (std::memcmp(&i0[(size_t) (t * cap)], &i1[(size_t) (t * cap)], (size_t) w * 4)) what = "ids";
        else if (std::memcmp(&a0[(size_t) (t * NH * HD)], &a1[(size_t) (t * NH * HD)], (size_t) (NH * HD) * 4))
            what = "attention";
        if (what) {
            std::fprintf(stderr, "FAIL fmt=%d rows=%d row=%d ctx=%lld: %s differ\n", fmt, m, t, (long long) ctx[t], what);
            ok = false;
        }
    }
    if (ok && m > 8) {
        cudaStream_t stream; cudaGraph_t graph; cudaGraphExec_t exec;
        ck(cudaStreamCreate(&stream)); ck(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
        if (!k::qsa_decode_attn_slots(d_qcur, px, sel[1], d_steps, cap, s, scratch[1], attn[1], m, stream)) {
            std::fprintf(stderr, "FAIL: attention declined during graph capture\n"); std::exit(1);
        }
        ck(cudaStreamEndCapture(stream, &graph));
        const char* flag = std::getenv("STRATA_QSA_ATTN_BATCH64");
        const bool wide = flag && std::strcmp(flag, "1") == 0;
        size_t nodes = 0; ck(cudaGraphGetNodes(graph, nullptr, &nodes));
        const size_t expected = wide && fmt != 4 ? 2 : (size_t) (2 * ((m + 7) / 8));
        if (nodes != expected) { std::fprintf(stderr, "FAIL: expected %zu nodes, got %zu\n", expected, nodes); ok = false; }
        ck(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
        for (int i = 0; i < 10; ++i) ck(cudaGraphLaunch(exec, stream));
        ck(cudaStreamSynchronize(stream));
        const auto replay = down(attn[1], (size_t) (m * NH * HD));
        if (std::memcmp(a0.data(), replay.data(), replay.size() * sizeof(float))) {
            std::fprintf(stderr, "FAIL: captured attention replay differs\n"); ok = false;
        }
        cudaGraphExecDestroy(exec); cudaGraphDestroy(graph); cudaStreamDestroy(stream);
    }
    double mag = 0;   // the attention output is not trivially zero
    for (float v : a0) mag += std::fabs(v);
    if (ok && !(mag > 0)) { std::fprintf(stderr, "FAIL fmt=%d rows=%d: attention output is zero\n", fmt, m); ok = false; }
    if (res == kPass && !ok) res = kFail;
    for (int v = 0; v < 2; ++v) { ck(cudaFree(sc[v])); ck(cudaFree(sel[v])); ck(cudaFree(scratch[v])); ck(cudaFree(attn[v])); }
    ck(cudaFree(d_qidx)); ck(cudaFree(d_qcur)); ck(cudaFree(d_steps));
    for (auto& sl : slots) free_slot(sl);
    return res;
}

}  // namespace

int main(int argc, char** argv) {
    const bool wide = argc == 2 && std::strcmp(argv[1], "--wide64") == 0;
    const bool wide_default = argc == 2 && std::strcmp(argv[1], "--wide-default") == 0;
    if (argc > 1 && !wide && !wide_default) { std::fprintf(stderr, "usage: qsa_slots_parity [--wide64|--wide-default]\n"); return 2; }
#ifdef _WIN32
    _putenv_s("STRATA_QSA_ATTN_BATCH64", wide ? "1" : "0");
#else
    setenv("STRATA_QSA_ATTN_BATCH64", wide ? "1" : "0", 1);
#endif
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::puts("SKIP: no CUDA device");
        return 77;
    }
    if (const char* v = std::getenv("STRATA_SCORES_MULTI"); v && std::atoi(v) == 0) {
        std::puts("SKIP: STRATA_SCORES_MULTI=0 (the slots launch is off; the engine keeps the per-row calls)");
        return 77;
    }
    if (wide || wide_default) {
        std::vector<int64_t> contexts(64, 320);
        for (int m : {8, 24, 64}) {
            const Result res = check(1, m, contexts.data(), 4242u + (uint32_t)m);
            if (res != kPass) return res == kSkip ? 77 : 1;
        }
        if (wide) for (int fmt : {0, 2, 3}) {
            const Result res = check(fmt, 25, contexts.data(), 9000u + (uint32_t)fmt);
            if (res != kPass) return res == kSkip ? 77 : 1;
        }
#if defined(STRATA_KV_FP8)
        if (wide) {
            const Result res = check(4, 25, contexts.data(), 9044u);
            if (res != kPass) return res == kSkip ? 77 : 1;
        }
#endif
        std::puts("PASS: wide QSA attention matches per-row and captured replay");
        return 0;
    }
    // contexts per row: under and over the selection width (2048 cells), partial and complete indexer blocks
    const int64_t ctx[8] = {1500, 37, 9000, 2049, 32768, 300, 20001, 4096};
    int cases = 0, skipped = 0;   // the gfx906 query swizzle declines only the int8 K/V format
    for (int fmt = 0; fmt < 4; ++fmt)
        for (int m : {1, 2, 4, 8}) {
            const Result res = check(fmt, m, ctx, 1000u * (uint32_t) fmt + (uint32_t) m);
            if (res == kFail) return 1;
            ++(res == kSkip ? skipped : cases);
        }
    if (cases == 0) return 77;
    std::printf("PASS: %d cases (4 KV formats x 1/2/4/8 rows of different slots%s, %d declined): scores, ids and "
                "attention bitwise identical to one call per row\n", cases,
                std::getenv("STRATA_ATTN_LANECELL") ? ", lane-cell" : "", skipped);
    return 0;
}
