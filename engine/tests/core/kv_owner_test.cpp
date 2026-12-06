// Per-owner elastic K/V (layer.hpp qsa_kv_owner_*): slots hold different numbers of cells, grow and shrink on their own, and a
// session's chunks move to a slot without a copy.  GPU with virtual memory needed; a second card is used when there is one.
// Skips with 77 without a card.
#include "strata/core/geometry.hpp"
#include "strata/core/layer.hpp"
#include "strata/core/layout.hpp"
#include "strata/core/vmm.hpp"

#include <cuda_runtime.h>

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <vector>

using namespace strata::core;

namespace {
int failed = 0;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #x); ++failed; } } while (0)

struct Arr { void* p; int64_t w; };
std::vector<Arr> arrays(const QsaState& st, const strata::kernels::QsaShapes& s, bool int8) {
    const int64_t scb = (s.head_dim / 64) * 2;
    if (int8) return {{st.k_q, s.head_dim}, {st.v_q, s.head_dim}, {st.k_scale, scb}, {st.v_scale, scb}};
    return {{st.k_pool, s.head_dim * 2}, {st.v_pool, s.head_dim * 2}};
}
size_t bytes_of(int64_t cells, const strata::kernels::QsaShapes& s, int64_t w) {
    return (size_t) ((cells + s.page_size - 1) / s.page_size) * (size_t) (s.n_head_kv * s.page_size * w);
}
bool fill(const QsaState& st, const strata::kernels::QsaShapes& s, bool int8, int64_t cells, uint8_t v) {
    for (const Arr& a : arrays(st, s, int8))
        if (cudaMemset(a.p, v, bytes_of(cells, s, a.w)) != cudaSuccess) return false;
    return cudaDeviceSynchronize() == cudaSuccess;
}
// every byte of the first `cells` cells of every array reads `v`
bool all_equal(const QsaState& st, const strata::kernels::QsaShapes& s, bool int8, int64_t cells, uint8_t v, int64_t from = 0) {
    for (const Arr& a : arrays(st, s, int8)) {
        const size_t lo = bytes_of(from, s, a.w);   // `from` is a whole number of pages
        std::vector<uint8_t> h(bytes_of(cells, s, a.w) - lo);
        if (cudaMemcpy(h.data(), (const uint8_t*) a.p + lo, h.size(), cudaMemcpyDeviceToHost) != cudaSuccess) return false;
        for (const uint8_t b : h)
            if (b != v) return false;
    }
    return true;
}
struct Bank {   // what the engine's chunk bank will be: counts what is given back
    int64_t given = 0;
    std::vector<VmmChunk> spare;
    void give(int, VmmChunk h) { ++given; spare.push_back(h); }
};
}  // namespace

int main() {
    if (cudaFree(nullptr) != cudaSuccess || !vmm_available()) {
        std::printf("kv_owner_test: no CUDA device with virtual memory - skipped\n");
        return 77;
    }
    int ndev = 1;
    cudaGetDeviceCount(&ndev);
    const ModelGeometry g;
    const strata::kernels::QsaShapes s = qsa_shapes(g);
    const int64_t max_cells = 262144, init = 16384;
    for (const bool int8 : {false, true}) {
        qsa_set_kv_int8(int8);
        qsa_set_kv_elastic(true, init);
        const int OWN_MAIN = 100, OWN_SLOT = 101;
        auto make = [&](int owner, int dev, QsaState& st) {
            cudaSetDevice(dev);
            void* base = nullptr;
            CHECK(cudaMalloc(&base, qsa_state_bytes(g, max_cells)) == cudaSuccess);
            qsa_kv_owner_begin(owner);
            CHECK(qsa_state_init(g, max_cells, base, st) > 0);
            qsa_kv_owner_end();
            CHECK(st.kv_elastic >= 0);
        };
        QsaState main_st, slot_st;
        make(OWN_MAIN, 0, main_st);
        make(OWN_SLOT, 0, slot_st);
        cudaSetDevice(0);
        // 1. each owner holds its own cells: the main one grows, the slot stays at its first cells
        const int64_t c_init = qsa_kv_owner_cells(OWN_SLOT);
        CHECK(c_init >= init && c_init < max_cells);
        const int64_t want = 100000;
        const int64_t need = qsa_kv_owner_need(OWN_MAIN, want);
        CHECK(need > 0);
        CHECK(qsa_kv_owner_need(OWN_MAIN, want, 0) == need && qsa_kv_owner_need(OWN_MAIN, want, 1) == 0);
        int64_t fresh = 0;
        CHECK(qsa_kv_owner_grow(OWN_MAIN, want, [&](int) { ++fresh; return (VmmChunk) 0; }));
        CHECK(fresh == need && qsa_kv_owner_need(OWN_MAIN, want) == 0);
        CHECK(qsa_kv_owner_cells(OWN_MAIN) >= want);
        CHECK(qsa_kv_owner_cells(OWN_SLOT) == c_init);   // the other owner did not move
        CHECK(qsa_kv_owner_mapped_bytes(OWN_MAIN) > qsa_kv_owner_mapped_bytes(OWN_SLOT));
        CHECK(qsa_kv_owner_bytes_per_cell(OWN_MAIN, 0) > 0 && qsa_kv_owner_bytes_per_cell(OWN_MAIN, 1) == 0);
        // 2. the handoff: the main session's first `want` cells become the slot's, no new chunk, no copy of the big part
        CHECK(fill(main_st, s, int8, want, 0xAA));
        CHECK(fill(slot_st, s, int8, c_init, 0x55));
        const uint64_t before = qsa_kv_owner_mapped_bytes(OWN_MAIN) + qsa_kv_owner_mapped_bytes(OWN_SLOT);
        Bank bank;
        const auto t0 = std::chrono::steady_clock::now();
        CHECK(qsa_kv_owner_transfer(OWN_MAIN, OWN_SLOT, want, [&](int d, VmmChunk h) { bank.give(d, h); }));
        const double xfer_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        std::printf("kv_owner_test: handoff of %lld cells (%.1f MiB moved): %.2f ms\n", (long long) want,
                    (double) qsa_kv_owner_mapped_bytes(OWN_SLOT) / 1048576.0, xfer_ms);
        const uint64_t after = qsa_kv_owner_mapped_bytes(OWN_MAIN) + qsa_kv_owner_mapped_bytes(OWN_SLOT);
        CHECK(after + (uint64_t) bank.given * vmm_granularity() == before);   // chunks moved or given back, none created
        CHECK(qsa_kv_owner_cells(OWN_SLOT) >= want);
        CHECK(all_equal(slot_st, s, int8, want, 0xAA));                       // the slot reads what the main session wrote
        CHECK(qsa_kv_owner_cells(OWN_MAIN) == c_init);                        // the main session is back to its first cells
        CHECK(all_equal(main_st, s, int8, c_init, 0x00));                     // ... and zeroed
        // 3. the slot shrinks; its chunks go back
        Bank back;
        const int64_t n_shr = qsa_kv_owner_shrink(OWN_SLOT, init, [&](int d, VmmChunk h) { back.give(d, h); });
        CHECK(n_shr > 0 && back.given == n_shr);
        CHECK(qsa_kv_owner_cells(OWN_SLOT) == c_init);
        for (const VmmChunk h : back.spare) vmm_chunk_free(h);
        for (const VmmChunk h : bank.spare) vmm_chunk_free(h);
        // 4. a regrown owner reads zeros where it had been written before (what a fresh sequence expects)
        CHECK(qsa_kv_owner_grow(OWN_SLOT, 60000, [](int) { return (VmmChunk) 0; }));
        CHECK(all_equal(slot_st, s, int8, 60000, 0x00, c_init));   // past the first cells, which keep what was copied in
        // 5. two cards: one owner with a state on each, and a transfer on the second
        if (ndev >= 2) {
            const int OWN_A = 200, OWN_B = 201;
            QsaState a0, a1, b1;
            make(OWN_A, 0, a0);
            make(OWN_A, 1, a1);
            make(OWN_B, 1, b1);
            CHECK(qsa_kv_owner_need(OWN_A, 90000, 0) > 0 && qsa_kv_owner_need(OWN_A, 90000, 1) > 0);
            std::vector<int> devs_taken;
            CHECK(qsa_kv_owner_grow(OWN_A, 90000, [&](int d) { devs_taken.push_back(d); return (VmmChunk) 0; }));
            int n0 = 0, n1 = 0;
            for (const int d : devs_taken) (d == 0 ? n0 : n1)++;
            CHECK(n0 > 0 && n1 > 0);
            CHECK(qsa_kv_owner_mapped_bytes(OWN_A, 0) > 0 && qsa_kv_owner_mapped_bytes(OWN_A, 1) > 0);
            cudaSetDevice(1);
            CHECK(fill(a1, s, int8, 90000, 0xC3));
            Bank b2;
            // owner A has pools on two cards, owner B on one: not a matching pair, refused without touching anything
            CHECK(!qsa_kv_owner_transfer(OWN_A, OWN_B, 90000, [&](int d, VmmChunk h) { b2.give(d, h); }));
            CHECK(fill(a1, s, int8, 90000, 0xC3));
            CHECK(all_equal(a1, s, int8, 90000, 0xC3));
            cudaSetDevice(0);
        }
        CHECK(cudaGetLastError() == cudaSuccess);
        std::printf("kv_owner_test: %s pass done (%lld chunks moved with no new memory, %lld given)\n", int8 ? "int8" : "fp16",
                    (long long) need, (long long) bank.given);
    }
    if (failed) { std::fprintf(stderr, "kv_owner_test: %d failed\n", failed); return 1; }
    std::printf("kv_owner_test: ok\n");
    return 0;
}
