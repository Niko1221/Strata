// Run the actual ncx scheduler against a deterministic CPU engine. A token
// advances only the sequence selected by its row. No GPU or pack is needed.
#undef NDEBUG
#include "strata/core/serve_stop_bound.hpp"
#include "ncx_batch_plan.hpp"
#include <atomic>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <functional>
#include <vector>

constexpr int NCX_MAX_SLOTS = ncx::max_request_slots, VOCAB = 128;
static double clock_s = 0;
static double now_s() { return clock_s; }

struct Engine {
    int mapped[NCX_MAX_SLOTS]{}, high_water[NCX_MAX_SLOTS]{};
    std::atomic<uint64_t>* interrupt = nullptr;
    uint64_t interrupt_seq = 0;
    int batch_slots = NCX_MAX_SLOTS, pos = 0, prefill_slot = 0, Tmax = 512, max_ctx = 1024;
    int borrowed = 0, budget = 1 << 20, pp_max = 0;
    std::vector<int> prefill_widths;
    struct { uint64_t hits = 0, misses = 0; } tier;
    std::function<bool(int)> reclaim_idle;
    std::function<void()> on_decode;
    bool pp_on = false;
    int row_slot[NCX_MAX_SLOTS]{}, row_pos[NCX_MAX_SLOTS]{}, unavailable = -1;
    float d_logits[NCX_MAX_SLOTS * VOCAB]{};
    bool batch_decode = false, decoded = false;
    std::vector<int> history[NCX_MAX_SLOTS], widths;
    int resets[NCX_MAX_SLOTS]{}, forwarded[NCX_MAX_SLOTS]{};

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
    int pp_begin(int n, int tmax) {
        assert(!pp_on && mapped[prefill_slot] >= pos + n);
        pp_on = true;
        return borrowed = std::max(n, tmax);
    }
    void pp_end() { assert(pp_on); pp_on = false; borrowed = 0; }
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

static void test_builder_window() {
    using namespace strata::execution;
    constexpr auto& model = strata::models::nemochonk::kDescriptor;
    constexpr int total_experts = model.moe.moe_layers * model.moe.num_experts;
    const ExecutionBudget budget{512, 30ull << 30, 29ull << 30};
    for (int n = 2; n <= NCX_MAX_SLOTS; ++n) {
        const auto result = ncx::build_bf16_plan(n, budget, {total_experts, false, 7600}, true);
        assert(result && result.plan.family == strata::models::FamilyId::nemochonk_nano);
        assert(result.plan.verification.kernel == Kernel::slot_rows);
        assert(result.plan.verification.rows == n);
        assert(result.plan.execution.sequences == n && result.plan.execution.decode_rows == n);
        assert(!result.plan.execution.split());
        assert(result.plan.runtime_policy.kv_format() == strata::memory::KvFormat::Bf16);
        assert(!result.plan.all_resident);
    }
    assert(!ncx::build_bf16_plan(2, budget, {10, false, 8}, false));
    ExecutionRequest req{};
    req.backend = Backend::cuda;
    req.sequences = 2;
    const auto caps = ncx::text_capabilities(true, true);
    req.required.mixed_step = true;
    assert(!resolve_execution(caps, req, 4));
    req.required.mixed_step = false;
    req.drafter = DrafterKind::dmtp;
    req.draft_tokens = 1;
    assert(!resolve_execution(caps, req, 4));
    // A partial placement must leave space for the allocator's minimum pool.
    for (int slots = 0; slots < 8; ++slots)
        assert(!ncx::build_bf16_plan(4, budget, {total_experts, false, slots}, true));
    assert(ncx::build_bf16_plan(4, budget, {total_experts, false, 8}, true));
    const auto whole = ncx::build_bf16_plan(2, budget, {total_experts, true, 0}, true);
    assert(whole && whole.plan.all_resident);
    // A shrinkable pool is still a pool even if all expert slots fit at startup.
    const auto pooled = ncx::build_bf16_plan(2, budget, {total_experts, false, total_experts}, true);
    assert(pooled && !pooled.plan.all_resident);
    assert(!ncx::build_bf16_plan(2, budget, {total_experts, true, 8}, true));
    assert(!ncx::build_bf16_plan(0, budget, {10, false, 8}, true));
    assert(!ncx::build_bf16_plan(5, budget, {10, false, 8}, true));
    assert(!ncx::build_bf16_plan(2, budget, {10, false, 11}, true));
    assert(ncx::build_bf16_plan(4, {3, 10, 8}, {10, false, 8}, true).error == BuildError::unsupported_execution);
    assert(ncx::build_bf16_plan(4, {4, 10, 11}, {10, false, 8}, true).error == BuildError::budget_exhausted);
}

static void test_serial_and_placement() {
    using namespace strata::execution;
    for (bool growing : {false, true}) {
        const auto serial = ncx::build_bf16_plan(1, {1, 100, 90}, {10, true, 0}, growing);
        assert(serial && serial.plan.verification.kernel == Kernel::gen);
        assert(serial.plan.execution.sequences == 1 && serial.plan.execution.decode_rows == 1);
        assert(serial.plan.all_resident);
        const auto caps = ncx::text_capabilities(false, growing);
        assert(caps.features.grow_kv == growing && !caps.features.yield_prefill);
        ExecutionRequest req{};
        req.backend = Backend::cuda;
        req.sequences = 2;
        assert(!resolve_execution(caps, req, 4));
    }
    constexpr double byte = 1.0 / (1ull << 30);
    assert(ncx::full_fits(24, 20, 4));
    assert(!ncx::full_fits(24, 20, 4 + byte));
    assert(!ncx::full_fits(20, 20, 0));  // FULL also needs the allocator's 64 MiB margin
    // Four 1 GiB contexts, 128 MiB per expert. A one-byte deficit loses the eighth slot.
    assert(ncx::pool_capacity(5 - 4, 128u << 20, 16) == 8);
    assert(ncx::pool_capacity(5 - 4 - byte, 128u << 20, 16) == 7);
    assert(ncx::pool_capacity(-1, 128u << 20, 16) == 0);
    assert(ncx::pool_capacity(5, 0, 16) == 0);
    assert(ncx::reserve_gib(0.375, 32768, 0) == 32);
    assert(ncx::reserve_gib(0.375, 0, 0) == 0);
    assert(ncx::reserve_gib(0.375, 4096, 16) == 0.375);
    assert(ncx::logits_rows(15, false, true) == 8);
    assert(ncx::logits_rows(16, false, true) == 16);
    assert(ncx::logits_rows(16, false, false) == 8);
    assert(ncx::logits_rows(512, true, true) == 128);
}

int main() {
    test_builder_window();
    test_serial_and_placement();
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

    // The fake sampler adds the same seeded offset to each row's last token.
    // Use different prompts so taking both samples from row zero is visible.
    start(0, {30}, 4, {}, 1);
    start(2, {80}, 4, {}, 1);
    for (int n = 1; n < 4; ++n) {
        b.step();
        assert(e.widths.back() == 2);
        assert(b.slots[2].last == b.slots[0].last + 50);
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
    assert(e.prefill_widths == std::vector<int>({4096, 4096}));
    // Yielding a solo long read parks cleanly at the 4K checkpoint boundary.
    e.interrupt = &pause[0];
    e.interrupt_seq = seq + 1;
    e.prefill_widths.clear();
    native.admit(0, ++seq, stop, std::vector<int>(8192, 58), 1, 0, 1, 0, 0, std::mt19937_64(123), {}, true);
    assert(!e.pp_on && native.slots[0].parked && e.history[0].size() == 4096);
    assert(e.prefill_widths == std::vector<int>({4096}));
    native.discard(0);
    // While another slot is decoding, long reads drop back to 512-row chunks.
    native.admit(1, ++seq, stop, {77}, 32, 0, 1, 0, 0, std::mt19937_64(123), {}, true);
    assert(native.running == 1);
    e.prefill_widths.clear();
    native.admit(0, ++seq, stop, std::vector<int>(8192, 59), 1, 0, 1, 0, 0, std::mt19937_64(123), {}, true);
    assert(!e.pp_on && e.history[0].size() == 8192);
    assert(e.prefill_widths == std::vector<int>(16, 512));
    native.discard(1);
    native.slots[1].active = false;
    native.running = 0;
    // Once the last active decoder finishes mid-prefill, chunks widen to the next 4K checkpoint.
    native.admit(1, ++seq, stop, {77}, 4, 0, 1, 0, 0, std::mt19937_64(123), {}, true);
    assert(native.running == 1);
    e.prefill_widths.clear();
    native.admit(0, ++seq, stop, std::vector<int>(8192, 60), 1, 0, 1, 0, 0, std::mt19937_64(123), {}, true);
    assert(!e.pp_on && native.running == 0 && e.history[0].size() == 8192);
    assert(e.prefill_widths == std::vector<int>({512, 512, 512, 2560, 4096}));
    native.borrow_limit = 512;
    read(turn);
    assert(e.prefill_widths == std::vector<int>({512, 512, 512, 193, 2}));

    // Eviction picks the least-recently-used idle cached slot, not slot 0.
    for (int i = 0; i < e.batch_slots; ++i) native.discard(i);
    native.borrow_limit = 0;
    e.budget = 1 << 20;
    std::vector<int> old0(40, 11), old1(40, 22), grow2(40, 33);
    native.admit(0, ++seq, stop, old0, 1, 0, 1, 0, 0, std::mt19937_64(123), {}, true);
    native.admit(1, ++seq, stop, old1, 1, 0, 1, 0, 0, std::mt19937_64(123), {}, true);
    // Refresh slot 0 so slot 1 becomes the LRU idle slot.
    native.admit(0, ++seq, stop, old0, 1, 0, 1, 0, 0, std::mt19937_64(123), {}, true);
    e.budget = 80;
    native.admit(2, ++seq, stop, grow2, 1, 0, 1, 0, 0, std::mt19937_64(123), {}, true);
    assert(!e.mapped[1] && native.slots[1].prefix.empty());
    assert(e.mapped[0] > 0 && native.slots[0].prefix == old0);
    assert(e.mapped[2] > 0 && native.slots[2].prefix == grow2);

    // Shared host-RAM conversation cache behind independent VRAM batch slots.
    {
        struct MockEntry {
            uint64_t id = 0;
            std::vector<int> toks;
            std::vector<NcxCkpt> ckpts;
            int prompt_len = 0;
            uint64_t used = 0;
        };
        struct MockCache {
            std::vector<MockEntry> entries;
            size_t max_entries = 8;
            uint64_t next_id = 0, clock = 0, active_restore = 0;
            int parks = 0, restores = 0, evictions = 0;
            int restore_rc_override = 0;  // non-zero forces failure (-1) or vanished (0 via force_vanish)
            bool force_vanish = false;
            std::function<void(int)> before_restore_copy;

            static bool is_prefix(const std::vector<int>& p, const std::vector<int>& full) {
                return p.size() <= full.size() && std::equal(p.begin(), p.end(), full.begin());
            }

            NcxBatch::ConvMatch find(const std::vector<int>& ids) const {
                NcxBatch::ConvMatch best;
                for (const auto& en : entries) {
                    for (const auto& c : en.ckpts) {
                        if (c.toks.size() < ids.size() && is_prefix(c.toks, ids) && (int)c.toks.size() > best.reused)
                            best = {en.id, (int)c.toks.size()};
                    }
                }
                return best;
            }

            void park(const Engine& eng, int slot, const std::vector<int>& prefix, const NcxCkpt& turn,
                      int prompt_len, uint64_t protect_id) {
                if (prefix.empty()) return;
                for (auto& en : entries) {
                    if (en.toks == prefix) {
                        en.used = ++clock;
                        return;
                    }
                }
                for (size_t k = 0; k < entries.size();) {
                    const uint64_t eid = entries[k].id;
                    const bool strict_full = entries[k].toks.size() < prefix.size() && is_prefix(entries[k].toks, prefix);
                    const bool strict_prompt = entries[k].prompt_len > 0 &&
                                               (size_t)entries[k].prompt_len < prefix.size() &&
                                               (size_t)entries[k].prompt_len <= entries[k].toks.size() &&
                                               std::equal(entries[k].toks.begin(),
                                                          entries[k].toks.begin() + entries[k].prompt_len,
                                                          prefix.begin());
                    if (eid != protect_id && eid != active_restore && (strict_full || strict_prompt))
                        entries.erase(entries.begin() + (long)k);
                    else
                        ++k;
                }
                while (entries.size() >= max_entries) {
                    size_t v = entries.size();
                    for (size_t k = 0; k < entries.size(); ++k) {
                        if (entries[k].id == protect_id || entries[k].id == active_restore) continue;
                        if (v == entries.size() || entries[k].used < entries[v].used) v = k;
                    }
                    if (v == entries.size()) return;
                    entries.erase(entries.begin() + (long)v);
                    ++evictions;
                }
                MockEntry en;
                en.id = ++next_id;
                en.toks = prefix;
                en.prompt_len = prompt_len > 0 ? prompt_len : (int)prefix.size();
                en.used = ++clock;
                assert(eng.history[slot] == prefix);
                if (!turn.toks.empty() && is_prefix(turn.toks, prefix)) en.ckpts.push_back(turn);
                NcxCkpt end_ck;
                end_ck.toks = prefix;
                end_ck.state = eng.history[slot];
                en.ckpts.push_back(std::move(end_ck));
                entries.push_back(std::move(en));
                ++parks;
            }

            int restore(Engine& eng, int slot, uint64_t match_id, int reused) {
                if (force_vanish) return 0;
                if (restore_rc_override < 0) return restore_rc_override;
                const MockEntry* found = nullptr;
                const NcxCkpt* ck = nullptr;
                for (auto& en : entries) {
                    if (en.id != match_id) continue;
                    en.used = ++clock;
                    for (const auto& c : en.ckpts) {
                        if ((int)c.toks.size() == reused) {
                            found = &en;
                            ck = &c;
                            break;
                        }
                    }
                    break;
                }
                if (!found || !ck) return 0;
                const uint64_t prev_active = active_restore;
                active_restore = match_id;
                if (before_restore_copy) before_restore_copy(slot);
                if (!eng.ensure_kv_for(reused, slot)) {
                    active_restore = prev_active;
                    return -1;
                }
                eng.history[slot] = ck->state;
                active_restore = prev_active;
                ++restores;
                return 1;
            }
        };

        Engine ce;
        ce.max_ctx = 4096;
        ce.budget = 100;
        std::vector<float> cscr;
        std::atomic<uint64_t> ccancel[NCX_MAX_SLOTS]{}, cpause[NCX_MAX_SLOTS]{}, cstop{0};
        NcxBatch cb(ce, cscr, ccancel, cpause);
        MockCache mc;
        cb.conv_find = [&](const std::vector<int>& ids) { return mc.find(ids); };
        cb.conv_park = [&](int slot, const std::vector<int>& prefix, const NcxCkpt& turn, int plen, uint64_t prot) {
            mc.park(ce, slot, prefix, turn, plen, prot);
        };
        cb.conv_restore = [&](int slot, uint64_t id, int reused) { return mc.restore(ce, slot, id, reused); };
        uint64_t cseq = 0;
        auto run = [&](int slot, const std::vector<int>& ids, int limit = 1, bool cache = true) {
            cb.admit(slot, ++cseq, cstop, ids, limit, 0, 1, 0, 0, std::mt19937_64(123), {}, cache);
        };

        // 1. BEVICT parks LRU idle slot 1 into RAM; slot 3 restores it and forwards only the new suffix.
        std::vector<int> s0(40, 10), s1(40, 20), s2(40, 30);
        s1.back() = 29;
        run(0, s0);
        run(1, s1);
        std::vector<int> s0_bump = s0;
        s0_bump.push_back(11);
        run(0, s0_bump);  // local VRAM hit bumps slot 0's LRU clock without parking
        run(2, s2);       // budget=100 evicts slot 1 into RAM (41+40+40 > 100)
        assert(ce.mapped[1] == 0 && cb.slots[1].prefix.empty() && mc.parks == 1);
        std::vector<int> s1_next = s1;
        s1_next.insert(s1_next.end(), {71, 72, 73});
        const int fwd3_before = ce.forwarded[3];
        ce.budget = 200;
        run(3, s1_next);
        assert(mc.restores == 1 && ce.history[3] == s1_next);
        assert(ce.forwarded[3] - fwd3_before == 3 && cb.slots[3].last == 74);

        // 2. Overwriting idle slot 0 with unrelated Chat B parks Chat A; Chat A restores on slot 2.
        const int parks_before_ow = mc.parks;
        std::vector<int> chat_b(25, 44);
        run(0, chat_b);
        assert(mc.parks == parks_before_ow + 1);
        std::vector<int> s0_next = s0_bump;
        s0_next.insert(s0_next.end(), {91, 92});
        const int fwd2_before = ce.forwarded[2];
        run(2, s0_next);
        assert(ce.history[2] == s0_next && ce.forwarded[2] - fwd2_before == 2 && cb.slots[2].last == 93);

        // 3. Empty-thinking [THINK][/THINK] turn checkpoint survives park & cross-slot restore.
        for (int i = 0; i < ce.batch_slots; ++i) cb.discard(i);
        mc.entries.clear();
        mc.parks = mc.restores = mc.evictions = 0;
        ce.budget = 40;
        std::vector<int> think(20, 61);
        think.back() = 4;
        think.insert(think.end(), {34, 35});
        run(0, think);
        run(1, std::vector<int>(30, 62));  // evicts slot 0 (with turn checkpoint at len 20)
        assert(cb.slots[0].prefix.empty() && mc.parks == 1 && mc.entries[0].ckpts.size() == 2);
        std::vector<int> think_next(think.begin(), think.begin() + 20);
        think_next.insert(think_next.end(), {36, 37, 2, 3, 81});
        ce.budget = 100;
        const int fwd2_t = ce.forwarded[2];
        run(2, think_next);
        assert(ce.history[2] == think_next && ce.forwarded[2] - fwd2_t == 5 && cb.slots[2].last == 82);

        // 4. Tight RAM budget (max_entries=1) protects restore target during both overwrite-park and nested reclaim_idle.
        for (int i = 0; i < ce.batch_slots; ++i) cb.discard(i);
        mc.entries.clear();
        mc.max_entries = 1;
        mc.parks = mc.restores = mc.evictions = 0;
        ce.budget = 1000;
        std::vector<int> a(20, 12), b(20, 13);
        run(0, b);
        run(0, a);  // parks b into the single RAM slot; slot 0 now holds a
        assert(mc.entries.size() == 1 && mc.entries[0].toks == b);
        std::vector<int> b_next = b;
        b_next.insert(b_next.end(), {55, 56});
        const int fwd0_b = ce.forwarded[0];
        run(0, b_next);  // parking a must NOT evict b!
        assert(ce.history[0] == b_next && ce.forwarded[0] - fwd0_b == 2 && mc.entries[0].toks == b);
        // Nested reclaim_idle during conv_restore must also protect active_restore_id.
        cb.discard(0);
        run(1, std::vector<int>(20, 14));
        const uint64_t b_id = mc.entries[0].id;
        ce.budget = 35;  // 20 (slot 1) + 20 (restore target) > 35 triggers reclaim_idle inside conv_restore
        run(2, b_next);  // reclaim_idle evicts slot 1 -> park(slot 1) must NOT drop b_id
        assert(ce.history[2] == b_next && mc.entries.size() == 1 && mc.entries[0].id == b_id);

        // 5. Local VRAM hit beats RAM when equal/longer; strictly longer RAM match parks live state first.
        for (int i = 0; i < ce.batch_slots; ++i) cb.discard(i);
        mc.entries.clear();
        mc.max_entries = 8;
        mc.parks = mc.restores = 0;
        ce.budget = 1000;
        std::vector<int> base(20, 77), longer(30, 77);
        run(0, base);
        run(1, longer);
        run(1, std::vector<int>(12, 88));  // parks `longer` (30)
        const int r_before = mc.restores;
        std::vector<int> base_plus = base;
        base_plus.push_back(99);
        run(0, base_plus);  // diverges at 20 -> local VRAM wins (20 vs 20)
        assert(mc.restores == r_before);
        std::vector<int> longer_plus = longer;
        longer_plus.push_back(42);
        const int p_before = mc.parks;
        run(0, longer_plus);  // RAM match (30) > local VRAM (20) -> parks base_plus, restores longer
        assert(mc.parks == p_before + 1 && mc.restores == r_before + 1 && ce.history[0] == longer_plus);

        // 6. Non-parkable states: cancelled read, cache=false, and yielded mid-prefill read never park.
        for (int i = 0; i < ce.batch_slots; ++i) cb.discard(i);
        mc.entries.clear();
        mc.parks = 0;
        std::vector<int> longp(800, 31);
        ce.interrupt = &ccancel[0];
        ce.interrupt_seq = cseq + 1;
        run(0, longp, 1, true);
        assert(mc.parks == 0 && !cb.slots[0].reading);
        run(0, std::vector<int>(20, 32), 1, false);
        run(0, std::vector<int>(20, 33), 1, true);  // overwriting cache=false slot must not park it
        assert(mc.parks == 0);
        cb.discard(0);
        ce.interrupt = &cpause[0];
        ce.interrupt_seq = cseq + 1;
        run(0, longp, 1, true);
        assert(cb.slots[0].parked && mc.parks == 0);
        run(1, std::vector<int>(20, 34), 1, true);
        assert(mc.parks == 0);

        // 7. Restore context_memory failure (-1) cleans target slot and preserves sibling active decoder.
        for (int i = 0; i < ce.batch_slots; ++i) cb.discard(i);
        mc.entries.clear();
        cb.running = 0;
        std::vector<int> saved_fail(25, 41);
        run(0, saved_fail);
        run(0, std::vector<int>(10, 42));  // parks saved_fail
        run(1, {50}, 8);                   // active sibling decoder
        mc.restore_rc_override = -1;
        std::vector<int> fail_next = saved_fail;
        fail_next.push_back(43);
        run(2, fail_next);
        mc.restore_rc_override = 0;
        assert(!cb.slots[2].reading && !cb.slots[2].active && ce.mapped[2] == 0);
        assert(cb.slots[1].active && cb.running == 1);
        cb.step();
        assert(cb.slots[1].last == 52);
    }
}
