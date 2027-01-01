// tests/hy4flash_gguf/dfly_policy_test.cpp - the confidence-gated Dfly window, host only (no device, no model).
#include "strata/hy4flash_gguf/dfly_policy.hpp"
#include "strata/hy4flash_gguf/serve_execution.hpp"
#include "strata/hy4flash_gguf/suffix_drafter.hpp"

#include <cmath>
#include <cstdio>
#include <new>
#include <string>
#include <vector>

namespace {

int failures = 0;
void check(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL %s\n", what);
        ++failures;
    }
}

}  // namespace

int main() {
    using namespace strata::hy4_flash;

    {
        ServeState state{};
        strata::execution::ExecutionRequest req{};
        req.backend = serve_backend();
        const auto plan = [&] { return serve_execution(state, req); };
        check(plan().decode_rows == 1, "one active serial session");
        req.sequences = 2;
        check(!plan(), "conversation snapshots are not parallel sessions");
        req.sequences = 1;
        req.required.vision = strata::execution::VisionMode::exclusive;
        check(!plan(), "missing image shard");
        state.vision_shard = "vision";
        check(bool(plan()), "exclusive image turn");
        req.required.vision = strata::execution::VisionMode::disabled;
        req.drafter = strata::execution::DrafterKind::dfly2;
        req.draft_tokens = 1;
        state.enable_suffix = true;
        check(!plan(), "warmup dropped the explicit drafter even though suffix is enabled");
        req.drafter = strata::execution::DrafterKind::mtp;
        check(!plan(), "MTP requires a loaded sidecar");

        // MX-1: truthful verify-row derivation (1 + draft_tokens) and explicit budget enforcement.
        alignas(16) unsigned char mtp_tag[16] = {};
        alignas(16) unsigned char dfly_tag[16] = {};
        state.mtp = reinterpret_cast<Mtp*>(mtp_tag);
        state.draft_tokens = 3;
        req.drafter = strata::execution::DrafterKind::mtp;
        req.draft_tokens = 3;
        const auto mtp_ok = serve_execution(state, req);
        check(mtp_ok && mtp_ok.decode_rows == 1 && mtp_ok.verify_rows == 4 &&
              mtp_ok.draft_tokens == 3 && mtp_ok.required_verify_rows() == 4,
              "loaded MTP derives truthful 1 + draft_tokens verify rows");
        check(!serve_execution(state, req, 1), "MX-1: available_verify_rows=1 rejects draft_tokens=3");
        check(!serve_execution(state, req, 3), "MX-1: available_verify_rows=3 rejects draft_tokens=3");
        check(!serve_execution(state, req, -1), "MX-1: negative verify-row budget fails closed");
        const auto mtp_exact = serve_execution(state, req, 4);
        check(mtp_exact && mtp_exact.verify_rows == 4, "MX-1: exact verify-row budget succeeds");
        req.draft_tokens = 4;
        check(!serve_execution(state, req), "MTP draft request exceeding loaded capacity fails closed");

        // Mutual exclusion: MTP and DFly cannot both be active (serve.hpp).
        state.dfly = reinterpret_cast<DflyRuntime*>(dfly_tag);
        req.draft_tokens = 3;
        check(!serve_execution(state, req), "MTP and DFly active together fails closed");

        // Loaded DFly2 and standalone suffix drafters enforce 1 + dfly_k_max verify rows.
        state.mtp = nullptr;
        const std::string dfly_path = "dfly.gguf";
        state.dfly_model = &dfly_path;
        state.dfly_k_max = 3;
        req.drafter = strata::execution::DrafterKind::dfly2;
        req.draft_tokens = 3;
        const auto dfly_ok = serve_execution(state, req);
        check(dfly_ok && dfly_ok.decode_rows == 1 && dfly_ok.verify_rows == 4 &&
              dfly_ok.required_verify_rows() == 4,
              "loaded DFly2 derives truthful 1 + dfly_k_max verify rows");
        check(!serve_execution(state, req, 3), "MX-1: DFly2 fails closed under insufficient verify rows");

        state.dfly_model = nullptr;
        state.enable_suffix = true;
        req.drafter = strata::execution::DrafterKind::suffix;
        req.draft_tokens = 3;
        const auto sfx_ok = serve_execution(state, req);
        check(sfx_ok && sfx_ok.decode_rows == 1 && sfx_ok.verify_rows == 4,
              "standalone suffix drafter derives truthful 1 + dfly_k_max verify rows");
        check(!serve_execution(state, req, 2), "MX-1: suffix drafter fails closed under insufficient verify rows");

        check(serve_backend() == strata::execution::Backend::cuda ||
              serve_backend() == strata::execution::Backend::hip,
              "hy4flash_gguf compiled backend resolves to cuda or hip");
        // Concrete KvFormat mapping + Checkpoint II reconciliation.
        check(serve_kv_format(kKvF32) == strata::memory::KvFormat::Fp32 &&
              serve_kv_format(kKvF16) == strata::memory::KvFormat::Fp16 &&
              serve_kv_format(kKvQ8) == strata::memory::KvFormat::Q8_0 &&
              serve_kv_format(kKvQ5) == strata::memory::KvFormat::Q5_0 &&
              serve_kv_format(kKvQ4) == strata::memory::KvFormat::Q4_0 &&
              serve_kv_format(kKvNvfp4) == strata::memory::KvFormat::NvFp4 &&
              serve_kv_format(kKvFp8) == strata::memory::KvFormat::Fp8,
              "hy4flash_gguf maps all 7 KV formats 1-to-1 without aliasing");
        strata::execution::AllocationSnapshot hy_alloc{};
        hy_alloc.allocated_sequences = 1;
        hy_alloc.allocated_decode_writers = 1;
        hy_alloc.allocated_verify_rows = 4;
        hy_alloc.drafter_loaded = strata::execution::DrafterKind::suffix;
        hy_alloc.drafter_max_tokens = 3;
        check(strata::execution::reconcile_allocation(sfx_ok, hy_alloc).ok(),
              "hy4flash_gguf suffix allocation reconciles cleanly");
        hy_alloc.drafter_max_tokens = 2;
        check(!strata::execution::reconcile_allocation(sfx_ok, hy_alloc).ok(),
              "hy4flash_gguf draft token shrink fails Checkpoint II");
        // AC-3: explicit requested.kv mismatch against actual cache format fails closed;
        // unset requested.kv accepts auto-selected cache format.
        // Placement-new avoids linking GPU-only KvCache::~KvCache() in this host-only test
        // (all default-constructed vector members hold zero heap allocations).
        alignas(KvCache) unsigned char fake_cache_buf[sizeof(KvCache)] = {};
        auto* fake_cache = new (fake_cache_buf) KvCache();
        fake_cache->format = kKvQ8;
        state.cache = fake_cache;
        req.kv = strata::memory::KvFormat::Fp16;
        check(!bool(serve_execution(state, req)),
              "hy4flash_gguf explicit --kv f16 rejects actual Q8_0 cache mismatch");
        req.kv = strata::memory::KvFormat::Q8_0;
        const auto kv_exact = serve_execution(state, req);
        check(bool(kv_exact) && kv_exact.kv == strata::memory::KvFormat::Q8_0,
              "hy4flash_gguf explicit --kv q8_0 matches actual Q8_0 cache");
        req.kv = std::nullopt;
        const auto kv_auto = serve_execution(state, req);
        check(bool(kv_auto) && kv_auto.kv == strata::memory::KvFormat::Q8_0,
              "hy4flash_gguf auto kv records actual Q8_0 cache");

        // 1) DFly2 and suffix loop both reject kKvF32 at runtime (dfly.cu:1595, dfly_loop.cpp:208);
        //    EngineBuilder must reject kKvF32 + DFly/suffix before READY.
        fake_cache->format = kKvF32;
        state.mtp = nullptr;
        state.dfly = reinterpret_cast<DflyRuntime*>(dfly_tag);
        state.dfly_model = &dfly_path;
        state.dfly_k_max = 3;
        req.drafter = strata::execution::DrafterKind::dfly2;
        req.draft_tokens = 3;
        req.kv = strata::memory::KvFormat::Fp32;
        check(!bool(serve_execution(state, req)),
              "hy4flash_gguf kKvF32 + DFly2 must fail closed");
        state.dfly_model = nullptr;
        state.enable_suffix = true;
        req.drafter = strata::execution::DrafterKind::suffix;
        check(!bool(serve_execution(state, req)),
              "hy4flash_gguf kKvF32 + suffix loop must fail closed");
        // 2) Drafter width above hardware/journal caps (DFly kMaxK=7, MTP=7, suffix=32) must fail closed.
        fake_cache->format = kKvQ8;
        req.kv = strata::memory::KvFormat::Q8_0;
        state.dfly_model = &dfly_path;
        state.dfly_k_max = 8;
        req.drafter = strata::execution::DrafterKind::dfly2;
        req.draft_tokens = 8;
        check(!bool(serve_execution(state, req)),
              "hy4flash_gguf DFly2 draft_tokens=8 above kMaxK=7 must fail closed");
        state.dfly_model = nullptr;
        state.dfly_k_max = 33;
        req.drafter = strata::execution::DrafterKind::suffix;
        req.draft_tokens = 33;
        check(!bool(serve_execution(state, req)),
              "hy4flash_gguf suffix draft_tokens=33 above kMaxDraftTokens=32 must fail closed");
        state.dfly = nullptr;
        state.mtp = reinterpret_cast<Mtp*>(mtp_tag);
        state.draft_tokens = 8;
        req.drafter = strata::execution::DrafterKind::mtp;
        req.draft_tokens = 8;
        check(!bool(serve_execution(state, req)),
              "hy4flash_gguf MTP draft_tokens=8 above max 7 must fail closed");
        // 3) Invalid/corrupt cache format integer must not silently alias to Fp16.
        state.mtp = nullptr;
        req.drafter = strata::execution::DrafterKind::none;
        req.draft_tokens = 0;
        fake_cache->format = 99;
        req.kv = strata::memory::KvFormat::Fp16;
        check(!bool(serve_execution(state, req)),
              "hy4flash_gguf unknown cache format=99 must fail closed instead of aliasing Fp16");
        state.cache = nullptr;
    }

    // --draft-window's names.
    {
        DflyWindow w = DflyWindow::fixed;
        check(dfly_window_parse("confidence", w) && w == DflyWindow::confidence, "confidence parses");
        check(dfly_window_parse("fixed", w) && w == DflyWindow::fixed, "fixed parses");
        check(!dfly_window_parse("history", w) && w == DflyWindow::fixed, "an unknown window is refused");
        check(std::string(dfly_window_name(DflyWindow::confidence)) == "confidence", "names round-trip");
    }

    // The cost estimate. A cost outlier (a round that captured a graph) moves it by at most alpha_up * (hi - 1).
    {
        DflyCostConfig c;
        DflyWindowCosts costs;
        for (int i = 0; i < 20; ++i) costs.observe(c, 3, 34.0);
        const double before = costs.estimate(c, 3);
        costs.observe(c, 3, 340.0);
        const double after = costs.estimate(c, 3);
        check(std::fabs(before - 34.0) < 1e-6, "a steady cost is its own estimate");
        check(after <= before * (1.0 + c.cost_alpha_up * (c.cost_clamp_hi - 1.0)) + 1e-9, "an outlier is clamped");
        // A width never run is priced from the ratio and the scale of the ones that were.
        const double k1 = costs.estimate(c, 1);
        check(k1 > 0.6 * 34.0 && k1 < 34.0, "an unmeasured width follows the measured scale");
        // Slow first samples do not price a width out: the H20 kv = 1 sequence that stuck near 27 ms with one
        // weight (its steady rounds are 22.5-23 ms) ends near the steady cost.
        DflyWindowCosts s;
        for (int i = 0; i < 10; ++i) s.observe(c, 3, 31.5);
        const double seq[] = {24.9, 24.2, 39.0, 24.9, 24.3, 23.8, 30.5, 24.9, 31.3, 22.8, 22.9, 23.1, 22.7};
        for (double v : seq) s.observe(c, 1, v);
        check(s.estimate(c, 1) < 24.0, "early slow samples do not keep a width priced high");
        // ... while a cost that really rises is followed, if slowly.
        DflyWindowCosts r;
        for (int i = 0; i < 10; ++i) r.observe(c, 2, 28.0);
        for (int i = 0; i < 100; ++i) r.observe(c, 2, 33.0);
        check(r.estimate(c, 2) > 32.5, "a lasting rise is followed");
        // Cold-I/O outlier recovery (#387): a 39.7s cold Engram stall on round 1 must not permanently
        // poison scale or latch kv=0 after warm GPU rounds arrive.
        DflyWindowCosts cold;
        cold.observe(c, 7, 39700.0);
        for (int i = 0; i < 5; ++i) cold.observe(c, 0, 11.0);
        check(cold.estimate(c, 7) < 60.0, "cold 39.7s I/O spike recovers cleanly after warm rounds");
        DflyGateConfig gc_cold;
        gc_cold.eta = 0.0;
        DflyConfidenceGate gate_cold(gc_cold, &cold);
        const float sure7[7] = {0.99f, 0.99f, 0.99f, 0.99f, 0.99f, 0.99f, 0.99f};
        gate_cold.observe(sure7, 0, 1, 0, 11.0, 11.5);
        check(gate_cold.choose(sure7, 7) == 7, "confidence gate does not latch kv=0 after cold I/O spike");
    }

    // The gate. Verify costs of the H20 model by kv (the rest of the round after the proposal).
    {
        DflyGateConfig c;
        c.eta = 0.0;
        DflyWindowCosts vc;
        DflyConfidenceGate g(c, &vc);
        const float sure[3] = {0.999f, 0.999f, 0.999f}, unsure[3] = {0.05f, 0.05f, 0.05f};
        const float mixed[3] = {0.999f, 0.05f, 0.999f};
        check(g.choose(unsure, 3) == 3, "the first round verifies everything (no rate yet)");
        const double rest[4] = {16.4, 22.8, 26.8, 31.8};
        for (int i = 0; i < 10; ++i) g.observe(sure, 3, 4, 3, rest[3], rest[3] + 3.2);   // 4 tokens a 35 ms round
        check(g.rate() > 0.1 && g.rate() < 0.12, "lambda is the request's tokens per ms");
        for (int kv = 0; kv < 3; ++kv) vc.observe(c.costs, kv, rest[kv]);
        check(g.choose(sure, 3) == 3, "sure drafts: verify all");
        check(g.choose(unsure, 3) == 0, "unsure drafts: verify none");
        check(g.choose(mixed, 3) == 1, "a doubtful second draft cuts the verify there, whatever follows");
        check(g.choose(sure, 2) <= 2 && g.choose(sure, 0) == 0, "never past the drafts");
        check(g.p(0, 0.2f) < g.p(0, 0.5f) && g.p(0, 0.5f) < g.p(0, 0.9f), "p rises with the confidence");
        // A slower request (lambda lower) verifies more of the same doubtful drafts, never less.
        DflyConfidenceGate slow(c, &vc);
        for (int i = 0; i < 10; ++i) slow.observe(sure, 3, 1, 0, rest[3], rest[3] + 3.2);   // 1 token a round
        const float half[3] = {0.6f, 0.6f, 0.6f};
        check(slow.choose(half, 3) >= g.choose(half, 3), "a lower rate makes a draft worth its rows sooner");
    }

    // The per-request bias: learned from the compared slots only.
    {
        DflyGateConfig c;
        c.eta = 0.1;
        DflyConfidenceGate g(c, nullptr);
        const float conf[3] = {0.9f, 0.9f, 0.9f};
        for (int i = 0; i < 20; ++i) g.observe(conf, 3, 1, 0, 30.0, 33.0);   // slot 1 always misses
        check(g.bias() < -0.5, "misses at high confidence lower the bias");
        check(g.bias() >= -c.bias_limit, "the bias stays inside its limit");
        DflyConfidenceGate h(c, nullptr);
        h.observe(conf, 3, 2, 1, 30.0, 33.0);   // slot 1 hit, slot 2 miss (the correction), slot 3 never compared
        DflyConfidenceGate h2(c, nullptr);
        h2.observe(conf, 2, 2, 1, 30.0, 33.0);   // the same round with the verify cut after slot 2
        check(h.bias() == h2.bias(), "a slot after the first mismatch labels nothing");
        DflyConfidenceGate one(c, nullptr);
        one.observe(conf, 3, 2, 1, 30.0, 33.0);
        one.observe(conf, 0, 1, 0, 16.0, 19.0);   // kv = 0: no slot compared, the bias does not move
        check(h.bias() == one.bias(), "a round that verified no draft labels nothing");
        DflyConfidenceGate stop(c, nullptr);
        stop.observe(conf, 3, 1, 1, 30.0, 33.0);   // slot 1 matched and was a stop token: the round ended there
        DflyConfidenceGate hit(c, nullptr);
        hit.observe(conf, 1, 2, 1, 22.0, 25.0);    // slot 1 matched, the bonus row followed
        check(stop.bias() == hit.bias() && stop.bias() > 0.0, "a stop after a match labels only that slot");
    }

    // The override string.
    {
        DflyGateConfig c;
        std::string err;
        check(dfly_gate_config_parse("a=1.5/0.5,b=-1,eta=0,rate_decay=0.8,bias_limit=1,alpha=0.1,alpha_up=0.02", c,
                                     err),
              "a gate override parses");
        check(c.a[0] == 1.5 && c.a[1] == 0.5 && c.a[7] == 0.5 && c.b[0] == -1 && c.b[5] == -1 && c.eta == 0 &&
                  c.rate_decay == 0.8 && c.bias_limit == 1 && c.costs.cost_alpha == 0.1 &&
                  c.costs.cost_alpha_up == 0.02,
              "per-slot lists fill, the last value repeats, every key lands");
        const DflyGateConfig keep = c;
        check(!dfly_gate_config_parse("a=1/2/3/4/5/6/7/8/9", c, err), "too many slots are refused");
        check(!dfly_gate_config_parse("eta=-1", c, err) && c.eta == keep.eta, "a negative eta is refused");
        check(!dfly_gate_config_parse("gain=1", c, err), "an unknown gate key is refused");
        check(!dfly_gate_config_parse("eta", c, err), "a key without a value is refused");
        check(dfly_gate_config_parse("", c, err), "an empty override changes nothing");
    }

    // Plan 3 T2: Offload verify priors & small first-round check.
    {
        DflyCostConfig off = DflyCostConfig::offload_defaults();
        check(off.cost_ratio[1] > 1.35 && off.cost_ratio[7] > 2.0, "T2 offload_defaults prices extra miss rows realistically");
        DflyGateConfig gc;
        gc.first_round_cap = 2;
        gc.costs = off;
        DflyConfidenceGate gate(gc, nullptr);
        const float sure[7] = {0.95f, 0.95f, 0.95f, 0.95f, 0.95f, 0.95f, 0.95f};
        check(gate.choose(sure, 7) == 2, "T2 first round respects small first_round_cap instead of full width 7");
    }

    // Plan 2 E2-E4: Zero-VRAM Suffix Drafter (3/6-gram, cursor lock, propose_after, prediction seed, silence tracker).
    {
        SuffixLookupDrafter sfx;
        // Build a 120-token sequence with a repeated 32-token code block.
        std::vector<int32_t> seq;
        for (int i = 0; i < 40; ++i) seq.push_back(1000 + i);
        for (int i = 0; i < 40; ++i) seq.push_back(2000 + i);
        // Now append the start of the first block (6 tokens) to trigger a 6-gram match!
        for (int i = 0; i < 6; ++i) seq.push_back(1000 + i);
        sfx.append(seq.data(), seq.size());

        int32_t out[32] = {};
        const int got = sfx.propose(32, out);
        check(got == 32, "E2/E3 suffix proposes full 32-token copy span on exact 6-gram match");
        bool exact = true;
        for (int i = 0; i < got; ++i) if (out[i] != 1006 + i) exact = false;
        check(exact, "E2/E3 suffix copy span tokens match verbatim");

        // E2 chained propose_after: pretend DFly2.1 proposed {1006, 1007, 1008}; suffix extends {1009..}!
        int32_t dfly_prefix[3] = {1006, 1007, 1008};
        int32_t chain_out[16] = {};
        int mlen = 0;
        const int cgot = sfx.propose_after(dfly_prefix, 3, 16, chain_out, &mlen);
        check(cgot == 16 && mlen >= 6, "E2 propose_after extends DFly2.1 prefix cleanly");
        bool cexact = true;
        for (int i = 0; i < cgot; ++i) if (chain_out[i] != 1009 + i) cexact = false;
        check(cexact, "E2 propose_after tokens match verbatim");

        // E4 OpenAI prediction seeding on a fresh prompt with no internal repeat.
        SuffixLookupDrafter sfx_pred;
        std::vector<int32_t> pred;
        for (int i = 0; i < 24; ++i) pred.push_back(5000 + i);
        sfx_pred.seed_prediction(pred.data(), pred.size());
        std::vector<int32_t> prompt = {99, 98, 97, 5000, 5001, 5002, 5003};
        sfx_pred.append(prompt.data(), prompt.size());
        int32_t pout[16] = {};
        const int pgot = sfx_pred.propose(16, pout);
        check(pgot == 16 && pout[0] == 5004 && pout[15] == 5019, "E4 OpenAI prediction seed yields exact 16-token copy");

        // Silence backoff tracker when no drafts are accepted (activates after 8 misses).
        for (int i = 0; i < 9; ++i) sfx_pred.observe(4, 0);
        check(sfx_pred.propose(16, pout) == 0, "E2 silence tracker suppresses proposals after repeated misses");
    }

    if (failures == 0) std::printf("dfly_policy_test: all passed (incl. T2 offload + E2-E4 suffix drafter)\n");
    return failures == 0 ? 0 : 1;
}
