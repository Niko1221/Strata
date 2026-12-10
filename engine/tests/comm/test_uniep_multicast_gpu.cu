// tests/comm/test_uniep_multicast_gpu.cu - src/comm/uniep_kernels.cu on one or two cards: a window of top-8 routed tokens sent
// once per destination card (with the slot mask) against once per slot, expanded on the receiving card, combined in fixed
// slots: the results must be bit-identical to the per-slot send and to the CPU reference, and 0.0 apart over repeated runs
// (also through the single-stream comm -> comp cursor with any number of workers).  With two cards the sends really cross
// (cudaMemcpyPeerAsync without peer access: the driver stages them, which is safe behind a host bridge) and are timed.
// Exit 77 = no CUDA device (a stated skip).
#include "../../src/comm/uniep.hpp"
#include "../../src/comm/uniep_kernels.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

namespace u = strata::comm::uniep;
namespace ug = strata::comm::uniep::gpu;

static int g_fail = 0;
#define CHECK(c)                                                                    \
    do {                                                                            \
        if (!(c)) {                                                                 \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c);       \
            ++g_fail;                                                               \
        }                                                                           \
    } while (0)
#define CU(x)                                                                                              \
    do {                                                                                                   \
        cudaError_t e_ = (x);                                                                              \
        if (e_ != cudaSuccess) {                                                                           \
            std::fprintf(stderr, "CUDA %s:%d: %s: %s\n", __FILE__, __LINE__, #x, cudaGetErrorString(e_));  \
            std::exit(1);                                                                                  \
        }                                                                                                  \
    } while (0)

template <class T>
struct Dev {
    T* p = nullptr;
    size_t n = 0;
    int dev = 0;
    Dev() = default;
    Dev(size_t n_, int d = 0) : n(n_), dev(d) {
        int prev = 0;
        CU(cudaGetDevice(&prev));
        CU(cudaSetDevice(dev));
        CU(cudaMalloc(&p, std::max<size_t>(1, n) * sizeof(T)));
        CU(cudaSetDevice(prev));
    }
    ~Dev() {
        if (p) {
            int prev = 0;
            cudaGetDevice(&prev);
            cudaSetDevice(dev);
            cudaFree(p);
            cudaSetDevice(prev);
        }
    }
    Dev(const Dev&) = delete;
    Dev& operator=(const Dev&) = delete;
    Dev(Dev&& o) noexcept : p(o.p), n(o.n), dev(o.dev) { o.p = nullptr; }
    void up(const std::vector<T>& v) { CU(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice)); }
    std::vector<T> down() const {
        std::vector<T> v(n);
        CU(cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost));
        return v;
    }
};

static std::vector<int32_t> route_distinct(int n_tok, int k, int n_expert, std::mt19937_64& g) {
    std::vector<int32_t> ids((size_t) n_tok * k), pool((size_t) n_expert);
    std::iota(pool.begin(), pool.end(), 0);
    for (int t = 0; t < n_tok; ++t)
        for (int j = 0; j < k; ++j) {
            std::uniform_int_distribution<int> d(j, n_expert - 1);
            std::swap(pool[(size_t) j], pool[(size_t) d(g)]);
            ids[(size_t) t * k + j] = pool[(size_t) j];
        }
    return ids;
}

// CPU references (same rounding as the kernels: IEEE divide, round-half-even, fused multiply-adds)
static std::vector<uint8_t> cpu_quantize(const std::vector<float>& x, int n, int H) {
    const int nb = H / 32;
    std::vector<uint8_t> q((size_t) n * nb * 36);
    for (int r = 0; r < n; ++r)
        for (int b = 0; b < nb; ++b) {
            const float* v = x.data() + (size_t) r * H + b * 32;
            float amax = 0.0f;
            for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(v[i]));
            const float d = amax / 127.0f;
            uint8_t* o = q.data() + ((size_t) r * nb + b) * 36;
            for (int i = 0; i < 32; ++i) reinterpret_cast<int8_t*>(o)[i] = (int8_t) (d > 0.0f ? (int) std::nearbyint(v[i] / d) : 0);
            std::memcpy(o + 32, &d, 4);
        }
    return q;
}
static float cpu_q8_value(const uint8_t* row, int h) {
    const uint8_t* blk = row + (size_t) (h >> 5) * 36;
    float d;
    std::memcpy(&d, blk + 32, 4);
    return (float) reinterpret_cast<const int8_t*>(blk)[h & 31] * d;
}

static double max_diff(const std::vector<float>& a, const std::vector<float>& b) {
    double m = 0.0;
    for (size_t i = 0; i < a.size(); ++i) m = std::max(m, (double) std::fabs(a[i] - b[i]));
    return m;
}
static bool bit_equal(const std::vector<float>& a, const std::vector<float>& b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

struct Case {
    int T, H, K, E, W;
};

static void run_case(const Case& c, int n_dev) {
    std::printf("== T %d tokens, H %d, top-%d of %d experts, EP%d (%d card%s)\n", c.T, c.H, c.K, c.E, c.W, n_dev,
                n_dev > 1 ? "s" : "");
    std::mt19937_64 g(1000 + c.T + c.W);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    const int T = c.T, H = c.H, K = c.K, E = c.E, W = c.W;
    const int64_t row_bytes = u::q8_row_bytes(H);
    std::vector<float> x((size_t) T * H), w((size_t) T * K), a((size_t) E * H), b((size_t) E * H);
    for (auto& v : x) v = nd(g);
    for (auto& v : a) v = 1.0f + 0.25f * nd(g);
    for (auto& v : b) v = 0.1f * nd(g);
    for (int t = 0; t < T; ++t) {
        float s = 0.0f;
        for (int j = 0; j < K; ++j) s += (w[(size_t) t * K + j] = std::exp(nd(g)));
        for (int j = 0; j < K; ++j) w[(size_t) t * K + j] /= s;
    }
    const auto ids = route_distinct(T, K, E, g);
    const auto pl = u::Placement::blocks(E, W);
    const auto plan = u::plan_dispatch(ids.data(), T, K, pl, 0);

    CU(cudaSetDevice(0));
    cudaStream_t s;
    CU(cudaStreamCreate(&s));
    Dev<float> d_x((size_t) T * H), d_w((size_t) T * K), d_a((size_t) E * H), d_b((size_t) E * H);
    Dev<int32_t> d_ids((size_t) T * K);
    Dev<uint8_t> d_q((size_t) T * row_bytes);
    d_x.up(x); d_w.up(w); d_a.up(a); d_b.up(b); d_ids.up(ids);
    ug::quantize_q8(d_x.p, T, H, d_q.p, s);
    CU(cudaStreamSynchronize(s));
    const auto q_cpu = cpu_quantize(x, T, H);
    CHECK(d_q.down() == q_cpu);

    // CPU reference slot rows and combines
    std::vector<float> rows_ref((size_t) T * K * H);
    for (int t = 0; t < T; ++t)
        for (int j = 0; j < K; ++j) {
            const int e = ids[(size_t) t * K + j];
            for (int h = 0; h < H; ++h)
                rows_ref[((size_t) t * K + j) * H + h] =
                    std::fma(a[(size_t) e * H + h], cpu_q8_value(q_cpu.data() + (size_t) t * row_bytes, h), b[(size_t) e * H + h]);
        }
    std::vector<float> y_ref((size_t) T * H), part_ref((size_t) W * T * H), y_rank_ref((size_t) T * H);
    u::combine_fixed_slot(rows_ref.data(), w.data(), ids.data(), T, K, H, y_ref.data());
    u::rank_partials(rows_ref.data(), w.data(), ids.data(), T, K, H, pl, part_ref.data());
    u::combine_rank_order(part_ref.data(), W, T, H, y_rank_ref.data());

    // send lists per destination: dedup (the plan) and per slot (single-bit masks)
    std::vector<std::vector<int32_t>> naive_tok((size_t) W);
    std::vector<std::vector<uint16_t>> naive_mask((size_t) W);
    for (int t = 0; t < T; ++t)
        for (int j = 0; j < K; ++j) {
            const int r = pl.rank_of[(size_t) ids[(size_t) t * K + j]];
            naive_tok[(size_t) r].push_back(t);
            naive_mask[(size_t) r].push_back((uint16_t) (1u << j));
        }

    // the remote card of a 2-card run is device 1 for destination 1; every other destination is emulated on device 0
    const bool two = n_dev >= 2 && W == 2;
    auto path = [&](bool dedup, std::vector<float>* slot_out, double* send_ms, int64_t* remote_bytes) {
        Dev<float> slot0((size_t) T * K * H, 0);
        CU(cudaMemsetAsync(slot0.p, 0, slot0.n * sizeof(float), s));
        double ms = 0.0;
        int64_t rb = 0;
        for (int r = 0; r < W; ++r) {
            const auto& tk = dedup ? plan.tok[(size_t) r] : naive_tok[(size_t) r];
            const auto& mk = dedup ? plan.mask[(size_t) r] : naive_mask[(size_t) r];
            const int n = (int) tk.size();
            if (n == 0) continue;
            Dev<int32_t> d_tk((size_t) n, 0);
            Dev<uint16_t> d_mk((size_t) n, 0);
            d_tk.up(tk); d_mk.up(mk);
            Dev<uint8_t> sendbuf((size_t) n * row_bytes, 0);
            ug::gather_rows(d_q.p, d_tk.p, n, row_bytes, sendbuf.p, s);
            if (r != 0) rb += (int64_t) n * (row_bytes + 6);   // the row, its token index and mask
            if (two && r == 1) {
                // across the link: the rows (and the small token / mask lists) to card 1, expanded there, slot rows back
                Dev<uint8_t> recv((size_t) n * row_bytes, 1);
                Dev<int32_t> r_tk((size_t) n, 1), r_ids((size_t) T * K, 1);
                Dev<uint16_t> r_mk((size_t) n, 1);
                Dev<float> r_a((size_t) E * H, 1), r_b((size_t) E * H, 1), r_slot((size_t) T * K * H, 1);
                CU(cudaSetDevice(1));
                cudaStream_t s1;
                CU(cudaStreamCreate(&s1));
                CU(cudaMemcpyPeer(r_ids.p, 1, d_ids.p, 0, r_ids.n * 4));
                CU(cudaMemcpyPeer(r_a.p, 1, d_a.p, 0, r_a.n * 4));
                CU(cudaMemcpyPeer(r_b.p, 1, d_b.p, 0, r_b.n * 4));
                CU(cudaMemset(r_slot.p, 0, r_slot.n * 4));
                CU(cudaSetDevice(0));
                CU(cudaStreamSynchronize(s));
                cudaEvent_t e0, e1;
                CU(cudaEventCreate(&e0));
                CU(cudaEventCreate(&e1));
                CU(cudaEventRecord(e0, s));
                CU(cudaMemcpyPeerAsync(recv.p, 1, sendbuf.p, 0, (size_t) n * row_bytes, s));
                CU(cudaMemcpyPeerAsync(r_tk.p, 1, d_tk.p, 0, (size_t) n * 4, s));
                CU(cudaMemcpyPeerAsync(r_mk.p, 1, d_mk.p, 0, (size_t) n * 2, s));
                CU(cudaEventRecord(e1, s));
                CU(cudaEventSynchronize(e1));
                float f = 0.0f;
                CU(cudaEventElapsedTime(&f, e0, e1));
                ms += f;
                CU(cudaEventDestroy(e0));
                CU(cudaEventDestroy(e1));
                CU(cudaSetDevice(1));
                ug::expand_slots(recv.p, r_tk.p, r_mk.p, n, r_ids.p, K, H, r_a.p, r_b.p, r_slot.p, s1);
                CU(cudaStreamSynchronize(s1));
                CU(cudaStreamDestroy(s1));
                // the slots card 1 computed, back into card 0's fixed slots (the whole table here: a test, not the engine)
                std::vector<float> back = r_slot.down();
                CU(cudaSetDevice(0));
                std::vector<float> mine = slot0.down();
                for (int i = 0; i < n; ++i)
                    for (int j = 0; j < K; ++j)
                        if ((mk[(size_t) i] >> j) & 1)
                            std::memcpy(mine.data() + ((size_t) tk[(size_t) i] * K + j) * H,
                                        back.data() + ((size_t) tk[(size_t) i] * K + j) * H, (size_t) H * 4);
                slot0.up(mine);
            } else {
                ug::expand_slots(sendbuf.p, d_tk.p, d_mk.p, n, d_ids.p, K, H, d_a.p, d_b.p, slot0.p, s);
            }
        }
        CU(cudaStreamSynchronize(s));
        *slot_out = slot0.down();
        if (send_ms) *send_ms = ms;
        if (remote_bytes) *remote_bytes = rb;
    };

    std::vector<float> slot_naive, slot_dedup;
    double ms_naive = 0.0, ms_dedup = 0.0;
    int64_t rb_naive = 0, rb_dedup = 0;
    path(false, &slot_naive, &ms_naive, &rb_naive);
    path(true, &slot_dedup, &ms_dedup, &rb_dedup);
    CHECK(bit_equal(slot_naive, rows_ref));
    CHECK(bit_equal(slot_dedup, rows_ref));
    std::printf("  dispatch: copies %lld -> %lld (-%.2f%%), over the link %lld -> %lld rows (-%.2f%%), %.2f -> %.2f MiB\n",
                (long long) plan.copies_naive, (long long) plan.copies_dedup, 100.0 * plan.reduction(),
                (long long) plan.remote_naive, (long long) plan.remote_dedup, 100.0 * plan.remote_reduction(),
                rb_naive / 1048576.0, rb_dedup / 1048576.0);
    if (two)
        std::printf("  card 0 -> card 1 (driver-staged peer copies): per-slot send %.3f ms, one-per-card send %.3f ms "
                    "(%.2fx); slot rows bit-identical: %s\n",
                    ms_naive, ms_dedup, ms_dedup > 0 ? ms_naive / ms_dedup : 0.0,
                    bit_equal(slot_naive, slot_dedup) ? "yes" : "NO");

    // the combines on card 0, five repeats each
    Dev<float> d_slot((size_t) T * K * H), d_y((size_t) T * H), d_part((size_t) W * T * H);
    d_slot.up(slot_dedup);
    std::vector<float> y0, yr0, ya0;
    double rep_fixed = 0.0, rep_rank = 0.0, rep_atomic = 0.0;
    for (int rep = 0; rep < 5; ++rep) {
        ug::combine_fixed_slot(d_slot.p, d_w.p, d_ids.p, T, K, H, d_y.p, s);
        CU(cudaStreamSynchronize(s));
        auto y = d_y.down();
        // card-order combine through per-card partials expanded straight from the sent rows
        CU(cudaMemsetAsync(d_part.p, 0, d_part.n * 4, s));
        for (int r = 0; r < W; ++r) {
            const int n = (int) plan.tok[(size_t) r].size();
            if (!n) continue;
            Dev<int32_t> d_tk((size_t) n);
            Dev<uint16_t> d_mk((size_t) n);
            d_tk.up(plan.tok[(size_t) r]); d_mk.up(plan.mask[(size_t) r]);
            Dev<uint8_t> sb((size_t) n * row_bytes);
            ug::gather_rows(d_q.p, d_tk.p, n, row_bytes, sb.p, s);
            ug::expand_partial(sb.p, d_tk.p, d_mk.p, n, d_ids.p, d_w.p, K, H, d_a.p, d_b.p, d_part.p + (size_t) r * T * H, s);
            CU(cudaStreamSynchronize(s));
        }
        ug::combine_rank_order(d_part.p, W, T, H, d_y.p, s);
        CU(cudaStreamSynchronize(s));
        auto yr = d_y.down();
        CU(cudaMemsetAsync(d_y.p, 0, d_y.n * 4, s));
        ug::combine_atomic(d_slot.p, d_w.p, d_ids.p, T, K, H, d_y.p, s);
        CU(cudaStreamSynchronize(s));
        auto ya = d_y.down();
        if (rep == 0) {
            y0 = y; yr0 = yr; ya0 = ya;
            CHECK(bit_equal(y, y_ref));
            CHECK(bit_equal(yr, y_rank_ref));
        } else {
            rep_fixed = std::max(rep_fixed, max_diff(y, y0));
            rep_rank = std::max(rep_rank, max_diff(yr, yr0));
            rep_atomic = std::max(rep_atomic, max_diff(ya, ya0));
        }
    }
    std::printf("  combine, 5 repeats: fixed-slot max diff %.1e (== CPU reference: %s), card-order max diff %.1e (== CPU: %s), "
                "atomicAdd baseline max diff %.3e; card-order vs fixed-slot %.3e, atomic vs fixed-slot %.3e\n",
                rep_fixed, bit_equal(y0, y_ref) ? "yes" : "NO", rep_rank, bit_equal(yr0, y_rank_ref) ? "yes" : "NO", rep_atomic,
                max_diff(yr0, y0), max_diff(ya0, y0));
    CHECK(rep_fixed == 0.0);
    CHECK(rep_rank == 0.0);

    // the single-stream comm -> comp cursor (all cards' lists emulated on card 0, the links in its memory)
    {
        std::vector<u::DispatchPlan> plans((size_t) W);
        plans[0] = plan;
        for (int r = 1; r < W; ++r) {   // only card 0 sends in this test: the other cards' plans are empty
            plans[(size_t) r].n_rank = W;
            plans[(size_t) r].tok.assign((size_t) W, {});
            plans[(size_t) r].mask.assign((size_t) W, {});
        }
        const int tile = 32;
        const auto order = u::task_order(plans, 0, tile);
        // card 0's worker list + every receiving card's compute of what card 0 sent: sends, card 0's local tiles, then the
        // receivers' tiles in card order (the cursor runs them all; a receiver's tile waits for the send of the same rows)
        std::vector<ug::DevTask> tasks;
        std::vector<int> send_flag;   // flag index per (dst, first)
        int n_flags = 0;
        for (const auto& t : order)
            if (t.kind == u::Task::kSend) tasks.push_back({0, t.peer, t.first, t.rows, n_flags++});
        for (const auto& t : order)
            if (t.kind == u::Task::kComputeLocal) tasks.push_back({1, 0, t.first, t.rows, -1});
        {
            int f = 0;
            for (const auto& t : order)
                if (t.kind == u::Task::kSend) tasks.push_back({2, t.peer, t.first, t.rows, f++});
        }
        std::vector<Dev<uint8_t>> links;
        std::vector<Dev<int32_t>> ltok;
        std::vector<Dev<uint16_t>> lmask;
        std::vector<uint8_t*> h_link((size_t) W, nullptr);
        std::vector<int32_t*> h_ltok((size_t) W, nullptr);
        std::vector<uint16_t*> h_lmask((size_t) W, nullptr);
        for (int r = 0; r < W; ++r) {
            const size_t n = plan.tok[(size_t) r].size();
            links.emplace_back(std::max<size_t>(1, n) * row_bytes);
            ltok.emplace_back(std::max<size_t>(1, n));
            lmask.emplace_back(std::max<size_t>(1, n));
            if (n) {
                CU(cudaMemcpy(ltok.back().p, plan.tok[(size_t) r].data(), n * 4, cudaMemcpyHostToDevice));
                CU(cudaMemcpy(lmask.back().p, plan.mask[(size_t) r].data(), n * 2, cudaMemcpyHostToDevice));
            }
            h_link[(size_t) r] = links.back().p;
            h_ltok[(size_t) r] = ltok.back().p;
            h_lmask[(size_t) r] = lmask.back().p;
        }
        Dev<uint8_t*> d_link((size_t) W);
        Dev<int32_t*> d_ltok((size_t) W);
        Dev<uint16_t*> d_lmask((size_t) W);
        d_link.up(h_link); d_ltok.up(h_ltok); d_lmask.up(h_lmask);
        Dev<ug::DevTask> d_tasks(tasks.size());
        d_tasks.up(tasks);
        Dev<int> d_cursor(1), d_flags((size_t) std::max(1, n_flags));
        Dev<float> d_cslot((size_t) T * K * H);
        double rep_cursor = 0.0;
        bool cursor_ok = true;
        float ms_best = 1e30f;
        for (int nb : {1, 7, 64, 256}) {
            CU(cudaMemsetAsync(d_cursor.p, 0, 4, s));
            CU(cudaMemsetAsync(d_flags.p, 0, d_flags.n * 4, s));
            CU(cudaMemsetAsync(d_cslot.p, 0, d_cslot.n * 4, s));
            cudaEvent_t e0, e1;
            CU(cudaEventCreate(&e0)); CU(cudaEventCreate(&e1));
            CU(cudaEventRecord(e0, s));
            ug::comm_comp_run(d_tasks.p, (int) tasks.size(), d_cursor.p, d_flags.p, d_q.p, row_bytes, d_link.p, d_ltok.p,
                              d_lmask.p, d_ids.p, K, H, d_a.p, d_b.p, d_cslot.p, nb, s);
            CU(cudaEventRecord(e1, s));
            CU(cudaStreamSynchronize(s));
            float f = 0.0f;
            CU(cudaEventElapsedTime(&f, e0, e1));
            ms_best = std::min(ms_best, f);
            CU(cudaEventDestroy(e0)); CU(cudaEventDestroy(e1));
            const auto got = d_cslot.down();
            cursor_ok = cursor_ok && bit_equal(got, rows_ref);
            rep_cursor = std::max(rep_cursor, max_diff(got, rows_ref));
        }
        std::printf("  comm -> comp cursor: %zu tasks (%d sends, E0 first), workers 1 / 7 / 64 / 256: max diff vs reference "
                    "%.1e (bit-identical: %s), best %.3f ms\n",
                    tasks.size(), n_flags, rep_cursor, cursor_ok ? "yes" : "NO", ms_best);
        CHECK(cursor_ok);
    }
    CU(cudaStreamDestroy(s));
}

int main() {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev == 0) {
        std::printf("SKIPPED: test_uniep_multicast_gpu needs a CUDA device\n");
        return 77;
    }
    for (int d = 0; d < std::min(n_dev, 2); ++d) {
        cudaDeviceProp p{};
        CU(cudaGetDeviceProperties(&p, d));
        std::printf("device %d: %s (sm_%d%d, %.1f GiB)\n", d, p.name, p.major, p.minor, p.totalGlobalMem / 1073741824.0);
    }
    const Case cases[] = {
        {64, 2048, 8, 256, 2},     // a decode / verify window
        {4096, 2048, 8, 256, 2},   // a prompt chunk, EP2
        {1024, 2048, 8, 256, 4},
        {1024, 2048, 8, 256, 8},
    };
    for (const auto& c : cases) run_case(c, n_dev);
    if (g_fail) {
        std::fprintf(stderr, "test_uniep_multicast_gpu: %d check(s) failed\n", g_fail);
        return 1;
    }
    std::printf("test_uniep_multicast_gpu: all checks passed\n");
    return 0;
}
