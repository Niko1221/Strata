// Run the actual ncx scheduler against a deterministic CPU engine. A token
// advances only the sequence selected by its row. No GPU or pack is needed.
#undef NDEBUG
#include "strata/core/serve_stop_bound.hpp"
#include <atomic>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <functional>
#include <vector>

constexpr int NCX_MAX_SLOTS = 8, VOCAB = 128;
static double clock_s = 0;
static double now_s() { return clock_s; }

struct Engine {
    int mapped[NCX_MAX_SLOTS]{}, high_water[NCX_MAX_SLOTS]{};
    std::atomic<uint64_t>* interrupt = nullptr;
    uint64_t interrupt_seq = 0;
    int batch_slots = NCX_MAX_SLOTS, pos = 0, prefill_slot = 0, Tmax = 512, max_ctx = 1024;
    int borrowed = 0, budget = 1 << 20, pp_max = 0;
    int logit_rows = NCX_MAX_SLOTS;
    std::vector<int> prefill_widths;
    struct { uint64_t hits = 0, misses = 0; } tier;
    std::function<bool(int)> reclaim_idle;
    std::function<void()> on_decode;
    bool pp_on = false, pp_lm_on = false;
    int pp_T = 0, pp_super_T = 0, Tcap = 512;
    int row_slot[NCX_MAX_SLOTS]{}, row_pos[NCX_MAX_SLOTS]{}, unavailable = -1;
    float d_logits[NCX_MAX_SLOTS * VOCAB]{};
    bool batch_decode = false, decoded = false;
    std::vector<int> history[NCX_MAX_SLOTS], widths;
    int resets[NCX_MAX_SLOTS]{}, forwarded[NCX_MAX_SLOTS]{};
    struct SuperChunk {
        int off = 0;
        int len = 0;
        bool save_ckpt = false;
        int slot = 0;
        int pos = 0;
        bool own_pos = false;
        bool want_logits = false;
        const int* ids = nullptr;
    };

    void trim_slot(int i, int keep = 0, bool = true) { mapped[i] = std::min(mapped[i], keep); }
    bool ensure_kv_for(int n, int i) {
        if (i == unavailable || n > max_ctx) return false;
        for (;;) {
            int needed = std::max(n, mapped[i]);
            for (int j = 0; j < batch_slots; ++j) if (j != i) needed += mapped[j];
            if (needed <= budget) break;
            if (!reclaim_idle || !reclaim_idle(i)) return false;
        }
        mapped[i] = std::max(mapped[i], n);
        high_water[i] = std::max(high_water[i], mapped[i]);
        return true;
    }
    void clear_slot(int i) { history[i].clear(); ++resets[i]; }
    int pp_begin(int n, int tmax, bool allow_super = false, int force_T = 0, bool multi_slot = false) {
        if (pp_on) return pp_T;
        if (!multi_slot) assert(mapped[prefill_slot] >= pos + n);
        // Legacy mock modeled a plain window borrow (returned max(n,tmax)); keep
        // that behavior for force_T<=0 so existing admission tests stay exact.
        int T = force_T > 0 ? std::min(force_T, tmax) : std::max(n, tmax);
        if (force_T > 0 && T > n) T = n;
        if (T < 1) T = 1;
        int super_T = T;
        if (allow_super && n > T) super_T = std::min(n, 4096);
        pp_on = true;
        pp_lm_on = allow_super && super_T > T;
        pp_T = T;
        pp_super_T = super_T;
        Tcap = T;
        borrowed = std::max(T, super_T);
        return T;
    }
    void pp_end() {
        assert(pp_on);
        pp_on = false;
        pp_lm_on = false;
        pp_T = pp_super_T = 0;
        Tcap = Tmax;
        borrowed = 0;
    }
    bool prefill_super_chunks(const int* ids, const std::vector<SuperChunk>& chunks, bool want_last_logits,
                              std::vector<std::vector<uint8_t>>*, const std::function<bool(int, int)>&) {
        if (chunks.empty()) return true;
        assert(pp_on && pp_lm_on);
        int M_tot = 0;
        bool any_own = false;
        for (const auto& ch : chunks) {
            M_tot += ch.len;
            any_own = any_own || ch.own_pos;
        }
        assert(M_tot <= pp_super_T);
        if (!any_own) assert(pos + M_tot <= max_ctx);
        int row = 0;
        for (const auto& ch : chunks) {
            const int i = ch.own_pos ? ch.slot : prefill_slot;
            const int base = ch.own_pos ? ch.pos : pos + ch.off;
            const int* cids = ch.ids ? ch.ids : (ids ? ids + ch.off : nullptr);
            assert(cids != nullptr && ch.len > 0);
            assert((int)history[i].size() == base);
            assert(base + ch.len <= mapped[i]);
            for (int r = 0; r < ch.len; ++r) {
                assert((int)history[i].size() == base + r);
                history[i].push_back(cids[r]);
                ++forwarded[i];
            }
            prefill_widths.push_back(ch.len);
            if (ch.want_logits) {
                assert(row < logit_rows);
                d_logits[row * VOCAB] = (float)(cids[ch.len - 1] + 1);
                ++row;
            }
        }
        if (!any_own) pos += M_tot;
        tier.hits += M_tot;
        ++tier.misses;
        decoded = false;
        if (want_last_logits) {
            const auto& ch = chunks.back();
            const int i = ch.own_pos ? ch.slot : prefill_slot;
            const int endp = (ch.own_pos ? ch.pos : pos + ch.off) + ch.len - 1;
            d_logits[0] = (float)(history[i][(size_t)endp] + 1);
        }
        return true;
    }
    void forward(const int* ids, int n) {
        assert(n > 0 && n <= (pp_on ? borrowed : Tmax));
        assert(!batch_decode || !pp_on);
        tier.hits += n;
        ++tier.misses;
        decoded = batch_decode;
        if (batch_decode) widths.push_back(n);
        else prefill_widths.push_back(n);
        for (int r = 0; r < n; ++r) {
            const int i = batch_decode ? row_slot[r] : prefill_slot;
            assert((int)history[i].size() == (batch_decode ? row_pos[r] : pos + r));
            assert((int)history[i].size() < mapped[i]);
            ++forwarded[i];
            history[i].push_back(ids[r]);
        }
        pos += n;
        if (batch_decode && on_decode) on_decode();
        if (!batch_decode && interrupt) {
            interrupt->store(interrupt_seq);
            interrupt = nullptr;
        }
    }
    void logits(int, int n) {
        for (int r = 0; r < n; ++r) {
            const auto& seq = history[decoded ? row_slot[r] : prefill_slot];
            d_logits[r * VOCAB] = (float)(seq.back() + 1);
        }
    }
    void argmax_rows(int n, int* tokens) const {
        for (int i = 0; i < n; ++i) tokens[i] = argmax_row0(i);
    }
    int argmax_row0(int row) const { return (int)d_logits[row * VOCAB]; }
};

struct NcxCkpt {
    std::vector<int> toks, state;
};
static void ncx_ckpt_save(Engine& e, NcxCkpt& c, int i) { c.state = e.history[i]; }
static void ncx_ckpt_restore(Engine& e, const NcxCkpt& c, bool, int i) {
    e.history[i] = c.state;
    e.pos = (int)c.state.size();
}

static int ncx_sample_gpu_ptr(Engine&, const float* row, std::vector<float>&, float, float, float, int,
                              std::mt19937_64& rng) {
    return (int)*row + (int)(rng() % 3);
}

// No GPU filtering on the host. Exercise the sampler's per-row fallback.
struct NcxBatchSampler {
    void prepare(Engine&, int, float, float, float, int) {}
    int sample_row(Engine& e, int r, std::vector<float>& row, float temp, float top_p, float min_p,
                   int top_k, std::mt19937_64& rng) {
        return ncx_sample_gpu_ptr(e, e.d_logits + r * VOCAB, row, temp, top_p, min_p, top_k, rng);
    }
};

#include "ncx_batch.inc"

int main() {
    Engine e;
    std::vector<float> scratch;
    std::atomic<uint64_t> cancel[NCX_MAX_SLOTS]{}, stop{0};
    std::atomic<uint64_t> pause[NCX_MAX_SLOTS]{};
    NcxBatch b(e, scratch, cancel, pause);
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
    e.Tmax = 256;  // An engine with smaller scratch still interleaves both decode steps.
    start(3, std::vector<int>(600, 60), 3, strata::core::slot_hold_from(2, 99, true));
    assert(e.history[3].size() == 600 && b.slots[0].emitted == 7);
    e.Tmax = 512;
    b.step();
    assert(!b.slots[3].active && b.slots[3].emitted == 2 && b.slots[3].last == 62);
    e.unavailable = 0;
    b.step();
    assert(b.running == 0 && !e.mapped[0] && b.slots[0].prefix.empty());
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

    // The first chunk of an interrupted prompt must not reserve the rest. Nothing
    // from the abandoned read may be visible when another request takes the slot.
    std::vector<int> prompt(811, 66);
    prompt.back() = 42;
    e.high_water[1] = 0;
    cancel[1] = seq + 1;
    b.discard(1);
    start(1, prompt, 4);
    assert(e.high_water[1] == 0);
    e.interrupt = &cancel[1];
    e.interrupt_seq = seq + 1;
    start(1, prompt, 4);
    assert(e.high_water[1] > 0 && e.high_water[1] < (int)prompt.size());
    assert(e.mapped[1] == 0 && b.slots[1].prefix.empty() && !b.slots[1].emitted);

    // A short request can finish while the long read is parked. Disabling
    // cross-request caching must still allow this same read to continue.
    e.interrupt = &pause[1];
    e.interrupt_seq = seq + 1;
    start(1, prompt, 2);
    const int resets = e.resets[1];
    assert(!b.slots[1].emitted && e.history[1].size() < prompt.size());
    start(2, {56, 57}, 2);
    b.step();
    assert(!b.running && b.slots[2].last == 59 && e.history[1].size() < prompt.size());
    b.admit(1, ++seq, stop, prompt, 2, 0, 1, 0, 0, std::mt19937_64(123), {}, false);
    assert(e.resets[1] == resets && e.history[1] == prompt && b.slots[1].last == 43);
    b.step();
    assert(!b.running && b.slots[1].last == 44 && e.mapped[1] == 0);

    // The next chat turn omits the empty [THINK][/THINK] that disabled
    // thinking on the first request. Only the answer and new turn need a read.
    std::vector<int> chat(16, 73);
    chat.back() = 4;
    chat.insert(chat.end(), {34, 35});
    start(2, chat, 2);
    b.step();
    chat.resize(16);
    chat.insert(chat.end(), {36, 37, 2, 3, 81, 4, 34, 35});
    const int before = e.forwarded[2];
    start(2, chat, 1);
    assert(e.history[2] == chat && e.forwarded[2] - before == 8);
    chat[6] = 58;  // editing a user message invalidates the entire checkpoint
    const int edited = e.forwarded[2];
    start(2, chat, 1);
    assert(e.history[2] == chat && e.forwarded[2] - edited == (int)chat.size());
    b.discard(2);
    const int fresh = e.forwarded[2];
    start(2, chat, 1);
    assert(e.forwarded[2] - fresh == (int)chat.size());
    const int uncached = e.forwarded[2];
    b.admit(2, ++seq, stop, chat, 1, 0, 1, 0, 0, std::mt19937_64(123), {}, false);
    assert(e.forwarded[2] - uncached == (int)chat.size());
    assert(!e.mapped[2] && b.slots[2].turn.state.empty());

    // Lend prompt scratch for at most one window, including when a larger
    // workspace is offered. An active decoder needs the original scratch.
    e.max_ctx = 16384;
    b.borrow_limit = 8192;
    start(2, {67}, 4);
    std::vector<int> ledger(10000, 41);
    ledger.back() = 50;
    e.interrupt = &pause[3];
    e.interrupt_seq = seq + 1;
    start(3, ledger, 1);
    assert(e.history[3].size() == 4096 && e.mapped[3] == 4096 && !e.pp_on);
    assert(b.slots[2].last == 69 && !b.slots[3].emitted);
    start(3, ledger, 1);
    assert(e.history[3] == ledger && b.slots[3].last == 51 && !e.pp_on);
    b.step();
    assert(!b.running && b.slots[2].last == 71);
    e.interrupt = &cancel[1];
    e.interrupt_seq = seq + 1;
    start(1, ledger, 1);
    assert(!e.pp_on && e.mapped[1] == 0 && !b.slots[1].emitted);

    // Only the idle cached chat may be evicted. Its space is needed while
    // the decoder grows next to a parked read and an in-flight admission.
    for (int i = 0; i < e.batch_slots; ++i) b.discard(i);
    b.borrow_limit = 0;
    e.interrupt = &pause[0];
    e.interrupt_seq = seq + 1;
    start(0, prompt, 1);
    start(1, chat, 1);
    start(2, {88}, 3);
    e.budget = 512 + (int)chat.size() + 1 + 512;
    start(3, std::vector<int>(514, 65), 1);
    assert(b.slots[3].last == 66 && b.slots[2].last == 90);
    assert(!e.mapped[1] && b.slots[1].prefix.empty() && b.slots[1].turn.state.empty());
    assert(b.slots[0].parked && e.mapped[0] == 512);
    b.step();
    assert(!b.running && b.slots[2].last == 91);
    start(0, prompt, 1);
    assert(e.history[0] == prompt && b.slots[0].last == 43);
    assert(!e.mapped[3]);

    // Extra steps advance the decoder, never the reading slot. A slow
    // step or a cancellation during decode ends the burst early.
    e.budget = 1 << 20;
    b.decode_steps = 4;
    start(1, {70}, 32);
    start(2, prompt, 1);
    assert(b.slots[1].last == 75 && e.history[2] == prompt);
    e.on_decode = [] { clock_s += 0.020; };
    start(2, prompt, 1);
    assert(b.slots[1].last == 77 && e.history[2] == prompt);
    e.on_decode = [&] { pause[2] = seq; };
    start(2, prompt, 1);
    assert(b.slots[1].last == 78 && b.slots[2].parked && e.history[2].size() == 512);
    e.on_decode = [&] { cancel[2] = seq; };
    start(2, ledger, 1);
    assert(b.slots[1].last == 79 && !e.mapped[2] && !b.slots[2].emitted);
    e.on_decode = [&] { cancel[1] = seq; };
    start(2, prompt, 1);
    assert(!b.running && !e.mapped[1] && b.slots[1].last == 79 && e.history[2] == prompt);

    // A complete short turn fits the same forward as solo GEN. Splitting
    // inside the turn changes the reduction order and can change greedy IDs.
    e.on_decode = {};
    e.pp_max = 4096;
    NcxBatch native(e, scratch, cancel, pause);
    std::vector<int> turn(1729, 52);
    turn.insert(turn.end(), {34, 35});
    auto read = [&](const std::vector<int>& ids) {
        e.prefill_widths.clear();
        native.admit(0, ++seq, stop, ids, 1, 0, 1, 0, 0, std::mt19937_64(123), {}, true);
        assert(!e.pp_on && e.history[0] == ids);
    };
    read(turn);
    assert(e.prefill_widths == std::vector<int>({1729, 2}));
    std::vector<int> page(4094, 53);
    page.insert(page.end(), {34, 35});
    read(page);
    assert(e.prefill_widths == std::vector<int>({4094, 2}));
    read(std::vector<int>(8192, 57));
    assert(e.prefill_widths == std::vector<int>(16, 512));
    native.borrow_limit = 512;
    read(turn);
    assert(e.prefill_widths == std::vector<int>({512, 512, 512, 193, 2}));

    // Eight simultaneous decode rows across all slots (the requested maximum).
    for (int i = 0; i < e.batch_slots; ++i) b.discard(i);
    for (int i = 0; i < 8; ++i) start(i, {100 + i}, 3);
    b.step();
    assert(e.widths.back() == 8 && b.running == 8);
    for (int i = 0; i < 8; ++i) assert(b.slots[i].last == 102 + i);
    b.step();
    assert(!b.running);
    for (int i = 0; i < 8; ++i) assert(b.slots[i].last == 103 + i);
}
