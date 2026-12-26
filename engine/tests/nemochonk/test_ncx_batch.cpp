// Run the actual ncx scheduler against a deterministic CPU engine. A token
// advances only the sequence selected by its row. No GPU or pack is needed.
#undef NDEBUG
#include "strata/core/serve_stop_bound.hpp"
#include <atomic>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

constexpr int NCX_MAX_SLOTS = 4, VOCAB = 128;
static double now_s() { return 0; }

struct Engine {
    struct Cache { void shrink(int) {} } kv;
    int batch_slots = NCX_MAX_SLOTS, pos = 0, prefill_slot = 0, Tmax = 512, max_ctx = 1024;
    int row_slot[NCX_MAX_SLOTS]{}, row_pos[NCX_MAX_SLOTS]{}, unavailable = -1;
    float d_logits[NCX_MAX_SLOTS * VOCAB]{};
    bool batch_decode = false, decoded = false;
    std::vector<int> history[NCX_MAX_SLOTS], widths;
    int resets[NCX_MAX_SLOTS]{};

    Cache& slot_kv(int) { return kv; }
    bool ensure_kv_for(int n, int i) { return i != unavailable && n <= max_ctx; }
    void clear_slot(int i) { history[i].clear(); ++resets[i]; }
    void forward(const int* ids, int n) {
        decoded = batch_decode;
        if (batch_decode) widths.push_back(n);
        for (int r = 0; r < n; ++r) {
            const int i = batch_decode ? row_slot[r] : prefill_slot;
            assert((int)history[i].size() == (batch_decode ? row_pos[r] : pos + r));
            history[i].push_back(ids[r]);
        }
        pos += n;
    }
    void logits(int, int n) {
        for (int r = 0; r < n; ++r) {
            const auto& seq = history[decoded ? row_slot[r] : prefill_slot];
            d_logits[r * VOCAB] = (float)(seq.back() + 1);
        }
    }
    int argmax_row0(int row) const { return (int)d_logits[row * VOCAB]; }
};

static int ncx_sample_gpu_ptr(Engine&, const float* row, std::vector<float>&, float, float, float, int,
                              std::mt19937_64& rng) {
    return (int)*row + (int)(rng() % 3);
}

#include "ncx_batch.inc"

int main() {
    Engine e;
    std::vector<float> scratch;
    std::atomic<uint64_t> cancel[NCX_MAX_SLOTS]{}, stop{0};
    NcxBatch b(e, scratch, cancel);
    uint64_t seq = 0;
    auto start = [&](int i, std::vector<int> ids, int limit, strata::core::SlotHold hold = {}, float t = 0) {
        b.admit(i, ++seq, stop, ids, limit, t, 1, 0, 0, std::mt19937_64(123), hold, true);
    };
    start(0, {10, 11}, 12);
    b.step();
    start(1, {20}, 4);
    start(2, {30, 31, 32}, 6);
    start(3, {40}, 3);
    b.step();
    assert(e.widths.back() == 4 && b.slots[0].last == 14 && b.slots[2].last == 34);
    cancel[1] = seq;
    b.step();
    assert(e.widths.back() == 3 && !b.slots[1].active && !b.slots[3].active);
    assert(b.slots[2].last == 35 && b.slots[3].last == 43);
    start(1, {50}, 2);
    b.step();
    assert(b.slots[1].last == 52 && e.history[1] == std::vector<int>({50, 51}));
    start(1, {50, 51, 52, 53}, 1);
    assert(e.resets[1] == 2 && b.slots[1].last == 54);
    start(3, std::vector<int>(600, 60), 3, strata::core::slot_hold_from(2, 99, true));
    assert(e.history[3].size() == 600 && b.slots[0].emitted == 7);
    b.step();
    assert(!b.slots[3].active && b.slots[3].emitted == 2 && b.slots[3].last == 62);
    e.unavailable = 0;
    b.step();
    assert(b.running == 0);
    start(0, {90}, 3);
    assert(!b.slots[0].active && b.running == 0);
    e.unavailable = -1;
    stop = seq + 1;
    start(0, {90}, 3);
    assert(!b.slots[0].active && b.slots[0].emitted == 0);
    start(0, {1}, 3);
    assert(!b.slots[0].active && b.slots[0].last == 2);
    start(0, std::vector<int>(e.max_ctx - 1, 72), 10);
    assert(!b.slots[0].active && b.slots[0].emitted == 1);
    start(3, {60}, 4, strata::core::slot_hold_from(2, 61, true));
    for (int n = 0; n < 3; ++n) b.step();
    assert(b.running == 0 && b.slots[3].last == 64);
    start(0, {80}, 4, {}, 1);
    start(2, {80}, 4, {}, 1);
    for (int n = 1; n < 4; ++n) {
        b.step();
        assert(b.slots[0].last == b.slots[2].last);
    }
    assert(b.running == 0);
}
