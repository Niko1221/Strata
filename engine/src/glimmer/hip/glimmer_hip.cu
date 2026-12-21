// Single-device wave32 implementation of the common Glimmer engine (HIP / RDNA2).
// Ported from cobra91/Strata-DualGPU PR #60 (@aiordanescu) and adapted to this tree's
// GlimmerEngine surface: batch entry points (single slot only), cancelable on_chunk /
// on_prefill progress callbacks, RunStats.drafts_* counters and penalty history.
#include "../glimmer_engine.hpp"
#include "../glimmer_vision.hpp"
#include <thread>
#include "muse_sampling.hpp"
#include "muse_prefix.hpp"
#define STRATA_MUSE_DFLASH
#include "muse_impl.cuh"

namespace strata::glimmer {
using namespace strata::museglimmer;
using Clock = std::chrono::steady_clock;

// Commit the anchor and only the longest draft prefix matching the target.
// forward_batch leaves the residuals for all rows in xb. Rejecting a suffix
// rewinds both rings logically. Their extra rows protect the accepted window.
struct Verify {
    int limit, proposed = 0, accepted = 0, written = 0, pending = -1;
    float* rows = nullptr;
    std::vector<float> scores;

    void init(const Model& m, int n) {
        limit = n;
        scores.resize((size_t)(limit + 1) * m.n_vocab);
        rows = dalloc(scores.size());
    }

    std::vector<int> step(const Model& m, State& s, int anchor, int remaining,
                          std::mt19937_64& rng, const Sampling& sampling = {},
                          const std::vector<int32_t>& history = {}, int eos = -1) {
        const int pos = s.pos;
        auto ids = g_dflash->propose(anchor, pos, std::min(limit, remaining - 1));
        proposed += (int)ids.size();
        ids.insert(ids.begin(), anchor);
        const int n = (int)ids.size(), vocab = (int)m.n_vocab, width = (int)m.n_embd;
        forward_batch(m, s, ids.data(), n, false);
        k_rms<<<n, kThreads>>>(s.xb, m.F("output_norm.weight"), s.hb, width, m.eps);
        gemm_rows(m.W("output.weight"), s.hb, rows, n);
        k_scale<<<(n*vocab+255)/256, 256>>>(rows, n*vocab, m.logit_scale);
        if (m.softcap > 0.f) k_softcap<<<(n*vocab+255)/256, 256>>>(rows, n*vocab, m.softcap);
        CK(cudaMemcpy(scores.data(), rows, (size_t)n*vocab*sizeof(float), cudaMemcpyDeviceToHost));
        // The PR verifies the target anchor alone if a draft candidate ID or selector score is invalid.
        const auto result = verify_prefix(ids, scores.data(), vocab, sampling, history, rng, eos);
        const int keep = result.keep;
        pending = result.pending;
        written = pos + n;
        g_dflash->span.end = pos + keep;
        CK(cudaMemcpy(s.logits, rows + (size_t)(keep-1)*vocab, vocab*sizeof(float), cudaMemcpyDeviceToDevice));
        s.pos = pos + keep;
        accepted += keep - 1;
        ids.resize(keep);
        return ids;
    }
};

struct GlimmerEngine::Impl {
    Model m;
    State s;
    GlimmerConfig cfg;
    DFlashConfig dc;
    GlimmerVision vision;
    std::string projector;
    std::unique_ptr<DFlash> draft;
    Verify verify;
    size_t bytes = 0;
    std::vector<int32_t> cached;
    int oldest = 0;
    int duty = 100;

    void position(int pos, int count) {
        if (pos < 0 || count < 0 || pos > s.ctx - count || (pos && pos != s.pos))
            throw std::invalid_argument("invalid HIP prefill position or context length");
        if (!pos) {
            oldest = 0;
            if (draft) draft->span = {};
        }
        s.pos = pos;
    }

    void reset_prefix() {
        cached.clear();
        oldest = 0;
        if (draft) draft->span = {};
    }

    // Feed prompt rows (or projected image rows when `pixels` is set) in `s.batch` chunks.
    // `on_progress(done, total, ms)` returning false cancels the feed. Prefill is paced
    // between chunks with MUSE_PREFILL_DUTY (1-100, default 100) on thermal-limited cards.
    bool feed(const int32_t* ids, int count, const float* pixels = nullptr,
              const std::function<bool(int done, int total, double ms)>& on_progress = nullptr,
              int skip = 0) {
        const auto begin = Clock::now();
        const int total = count + skip;
        if (!pixels)
            for (int i = 0; i < count; ++i)
                if (ids[i] < 0 || ids[i] >= m.n_vocab) throw std::invalid_argument("invalid token ID");
        while (count) {
            int n = std::min(count, s.batch);
            const auto start = Clock::now();
            forward_batch(m, s, ids, n, count == n, pixels ? &pixels : nullptr);
            ids += n;
            count -= n;
            if (on_progress) {
                const double ms = std::chrono::duration<double, std::milli>(Clock::now() - begin).count();
                if (!on_progress(total - count, total, ms)) return false;
            }
            if (count && duty < 100)
                std::this_thread::sleep_for((Clock::now() - start) * (100 - duty) / duty);
        }
        return true;
    }
};

GlimmerEngine::GlimmerEngine(const std::string& path, const std::string& assistant,
        int gpus, int ctx, KvMode kv, bool elastic, int, const std::string& projector,
        bool, int, const std::string&, int, int, int split, int max_batch, HipOptions hip)
    : impl_(std::make_unique<Impl>()) {
    if (gpus != 1 || split || elastic || max_batch > 1 || kv == KvMode::Q5_0)
        throw std::invalid_argument("HIP requires one GPU, one batch slot, fixed KV and fp16, q8_0 or q4_0");
    if (ctx < 256 || hip.chunk < 16 || hip.chunk > 65535 || hip.draft_tokens < 1 ||
        hip.draft_tokens > 15 || hip.slots < 2 || hip.slots > Model::kSlotsMax)
        throw std::invalid_argument("invalid context, chunk, draft length or tier slots");
    auto& p = *impl_;
    auto& m = p.m;
    if (const char* duty = std::getenv("MUSE_PREFILL_DUTY")) {
        p.duty = std::atoi(duty);
        if (p.duty < 1 || p.duty > 100) throw std::invalid_argument("MUSE_PREFILL_DUTY must be 1..100");
    }
    std::string err;
    size_t before, after, total;
    CK(cudaMemGetInfo(&before, &total));
    if (!load(path, m, err, hip.hot_layers, hip.slots)) throw std::runtime_error(err);
    auto& c = p.cfg;
    c.n_layers = (int)m.n_layers;
    c.n_embd = (int)m.n_embd;
    c.n_ff = (int)m.n_ff;
    c.n_head = (int)m.n_head;
    c.n_kv = (int)m.n_head_kv;
    c.head_dim = (int)m.head_dim;
    c.vocab_size = (int)m.n_vocab;
    c.sliding_window = (int)m.swa;
    c.rms_eps = m.eps;
    c.rope_base = m.rope_base;
    c.logit_softcap = m.softcap;
    c.logit_scale = m.logit_scale;
    if (m.eos >= 0) c.eos_id = (int)m.eos;
    for (int i = 0; i < c.n_layers; ++i) c.sw_pattern.push_back(m.is_swa(i) ? 1 : 0);
    p.s.ctx = ctx;
    p.s.kv16 = kv == KvMode::Fp16;
    p.s.kv8 = kv == KvMode::Q8_0;
    p.s.kv4 = kv == KvMode::Q4_0;
    init_state(m, p.s, hip.chunk);
    if (!projector.empty()) {
        if (!p.vision.load(projector, err)) throw std::runtime_error(err);
        if (p.vision.proj_dim() != c.n_embd) throw std::runtime_error("wrong mmproj width");
        p.projector = projector;
    }
    if (!assistant.empty()) {
        p.draft = std::make_unique<DFlash>(m, assistant);
        p.verify.init(m, hip.draft_tokens);
        p.dc.enabled = true;
        p.dc.target_layers = {2, 14, 26, 38, 50};
        g_dflash = p.draft.get();
    }
    CK(cudaMemGetInfo(&after, &total));
    p.bytes = before > after ? before - after : 0;
}

GlimmerEngine::~GlimmerEngine() { g_dflash = nullptr; }
const GlimmerConfig& GlimmerEngine::config() const { return impl_->cfg; }
const DFlashConfig& GlimmerEngine::draft_config() const { return impl_->dc; }
int GlimmerEngine::max_batch() const { return 1; }
int GlimmerEngine::slot_capacity() const { return impl_->s.ctx; }
size_t GlimmerEngine::device_bytes(int dev) const { return dev == 0 ? impl_->bytes : 0; }
bool GlimmerEngine::has_mmproj() const { return impl_->vision.loaded(); }
const std::string& GlimmerEngine::mmproj_path() const { return impl_->projector; }

void GlimmerEngine::invalidate_cache() { impl_->reset_prefix(); }

void GlimmerEngine::prefill_tokens(const int32_t* ids, int n, int pos,
                                   const std::function<bool(int done, int total)>& on_chunk) {
    impl_->position(pos, n);
    impl_->cached.clear();
    if (!impl_->feed(ids, n, nullptr,
                     on_chunk ? [&](int done, int total, double) { return on_chunk(done, total); }
                              : std::function<bool(int, int, double)>())) {
        impl_->reset_prefix();
    }
}

void GlimmerEngine::ingest_embeddings(const float* rows, int n, int pos,
                                      const std::function<bool(int done, int total)>& on_chunk) {
    impl_->position(pos, n);
    impl_->cached.clear();
    std::vector<int32_t> ids((size_t)n, -1);
    if (!impl_->feed(ids.data(), n, rows,
                     on_chunk ? [&](int done, int total, double) { return on_chunk(done, total); }
                              : std::function<bool(int, int, double)>())) {
        impl_->reset_prefix();
    }
}

bool GlimmerEngine::encode_and_ingest_image(const std::string& path, int pos, int& n, std::string& err,
                                            const std::function<bool(int done, int total)>& on_chunk) {
    VisionImageResult image;
    if (!has_mmproj()) { err = "missing mmproj"; return false; }
    if (!impl_->vision.encode_image_file(path, image, err)) return false;
    if (image.proj_dim != config().n_embd || image.n_tokens <= 0 ||
        image.emb.size() != size_t(image.n_tokens) * config().n_embd) {
        err = "invalid image projection";
        return false;
    }
    try {
        impl_->position(pos, image.n_tokens);
        impl_->cached.clear();
        std::vector<int32_t> ids((size_t)image.n_tokens, -1);
        if (!impl_->feed(ids.data(), image.n_tokens, image.emb.data(),
                         on_chunk ? [&](int done, int total, double) { return on_chunk(done, total); }
                                  : std::function<bool(int, int, double)>())) {
            impl_->reset_prefix();
            err = "cancelled";
            return false;
        }
    } catch (const std::exception& e) { err = e.what(); return false; }
    n = image.n_tokens;
    return true;
}

std::vector<int32_t> GlimmerEngine::generate(const std::vector<int32_t>& ids, int limit,
        const SampleOptions& opts, bool reuse, RunStats& stats,
        const std::function<bool(const std::vector<int32_t>&)>& emit, int offset,
        const std::function<bool(int done, int total, double elapsed_ms)>& on_prefill,
        const std::vector<int32_t>* penalty_prompt_override) {
    auto& p = *impl_;
    auto& s = p.s;
    auto& m = p.m;
    const auto start = Clock::now();
    stats = {};
    if (ids.empty() || limit < 0 || limit > s.ctx || ids.size() > size_t(s.ctx - limit) ||
        offset > s.ctx - limit - int(ids.size()))
        throw std::invalid_argument("invalid prompt or context length");
    int skip = 0;
    if (offset < 0 && reuse) {
        while (skip + 1 < int(ids.size()) && skip < int(p.cached.size()) &&
               ids[(size_t)skip] == p.cached[(size_t)skip]) ++skip;
        if (!prefix::available(skip, p.oldest, (int)m.swa)) skip = 0;
        if (p.draft) skip = p.draft->span.rewind(skip, (int)ids.size(), df::Window, df::Ring);
    }
    if (skip) s.pos = skip;
    else p.position(std::max(0, offset), (int)ids.size());
    p.cached.clear();
    // The on_prefill hooks and the DONE RESUME line read cached_tokens during prefill.
    stats.cached_tokens = skip;
    stats.prompt_tokens = (int)ids.size();
    // feed() reports (done, total) over the whole prompt including the reused prefix.
    const bool fed = p.feed(ids.data() + skip, int(ids.size()) - skip, nullptr,
                            on_prefill ? [&](int done, int total, double ms) {
                                return on_prefill(done, total, ms);
                            } : std::function<bool(int, int, double)>(),
                            skip);
    if (!fed) {
        // Cancellation invalidates the prompt prefix (the guard semantics of the CUDA engine).
        p.reset_prefix();
        const auto stop = Clock::now();
        stats.pp_s = std::chrono::duration<double>(stop - start).count();
        stats.wall_s = stats.pp_s;
        return {};
    }
    CK(cudaDeviceSynchronize());
    const auto decode = Clock::now();
    stats.pp_s = std::chrono::duration<double>(decode - start).count();
    Sampling sampling;
    sampling.temperature = opts.temperature;
    sampling.top_k = opts.top_k;
    sampling.top_p = opts.top_p;
    sampling.min_p = opts.min_p;
    sampling.repeat = opts.penalty_repeat;
    sampling.freq = opts.penalty_freq;
    sampling.present = opts.penalty_present;
    sampling.last_n = opts.penalty_last_n;
    std::mt19937_64 rng(opts.seed ? opts.seed : 42ULL);
    // Penalty history mirrors the CUDA engine: STRATA_PENALTY_PROMPT=1 counts the whole
    // prompt (or the override), otherwise only the reply is penalised.
    std::vector<int32_t> hist;
    const bool pen_on = opts.penalties_active();
    if (pen_on) {
        const char* ep = std::getenv("STRATA_PENALTY_PROMPT");
        const bool counts_prompt = (ep && std::strcmp(ep, "1") == 0);
        if (counts_prompt) {
            if (penalty_prompt_override != nullptr && !penalty_prompt_override->empty())
                hist = *penalty_prompt_override;
            else
                hist = ids;
        } else if (!ids.empty()) {
            hist.push_back(ids.back());
        }
    }
    std::vector<float> logits((size_t)m.n_vocab);
    std::vector<int32_t> result;
    const int ring = *std::max_element(s.ring.begin(), s.ring.end());
    p.verify.accepted = p.verify.proposed = 0;
    int pending = -1;
    int written = s.pos;
    while (int(result.size()) < limit) {
        int id = pending;
        if (id < 0) {
            CK(cudaMemcpy(logits.data(), s.logits, logits.size()*sizeof(float), cudaMemcpyDeviceToHost));
            for (float value : logits)
                if (!std::isfinite(value)) throw std::runtime_error("nonfinite target logits");
            id = sample(logits, sampling, hist, rng);
        }
        ++stats.rounds;
        std::vector<int32_t> block;
        if (p.draft) {
            result.push_back(id);
            hist.push_back(id);
            block = p.verify.step(m, s, id, limit - int(result.size()) + 1, rng, sampling, hist,
                                  opts.ignore_eos ? -1 : p.cfg.eos_id);
            result.pop_back();
            hist.pop_back();
            pending = p.verify.pending;
            written = std::max(written, p.verify.written);
        } else {
            forward(m, s, id);
            block.push_back(id);
            written = s.pos;
        }
        auto stop = std::find_if(block.begin(), block.end(), [&](int token) {
            return !opts.ignore_eos && (token == p.cfg.eos_id || token == p.cfg.eot_id);
        });
        bool done = stop != block.end();
        if (done) block.erase(stop + 1, block.end());
        result.insert(result.end(), block.begin(), block.end());
        hist.insert(hist.end(), block.begin(), block.end());
        if ((emit && !emit(block)) || done) break;
    }
    if (ring) p.oldest = std::max(p.oldest, written - ring);
    if (reuse && offset < 0) {
        p.cached = ids;
        p.cached.insert(p.cached.end(), result.begin(), result.end());
    }
    const auto end = Clock::now();
    stats.generated_tokens = (int)result.size();
    stats.drafts_offered = p.verify.proposed;
    stats.drafts_accepted = p.verify.accepted;
    stats.decode_s = std::chrono::duration<double>(end - decode).count();
    stats.wall_s = std::chrono::duration<double>(end - start).count();
    stats.tok_s = (stats.generated_tokens > 1 && stats.decode_s > 0.0)
                      ? (stats.generated_tokens - 1) / stats.decode_s
                      : 0.0;
    return result;
}

std::vector<BatchResult> GlimmerEngine::generate_batch(const std::vector<BatchReq>& reqs) {
    // Single-slot HIP engine: run the requests one after another through generate().
    std::vector<BatchResult> out;
    out.reserve(reqs.size());
    for (const auto& r : reqs) {
        BatchResult br;
        br.slot = r.slot;
        br.ids = generate(r.prompt_ids, r.max_tokens, r.opts, r.reuse_prefix, br.stats);
        out.push_back(std::move(br));
    }
    return out;
}

bool GlimmerEngine::prefill_slot(int, const std::vector<int32_t>&, int,
                                 const SampleOptions&, bool,
                                 std::mt19937_64&, std::vector<int32_t>&,
                                 int32_t&, int&, int&, double&,
                                 const std::function<bool(int, int, double)>&,
                                 const std::vector<int32_t>*) {
    throw std::runtime_error("batch slots are not supported in the HIP engine");
}

void GlimmerEngine::batch_decode_step(const std::vector<BatchStepSlot>&, std::vector<int32_t>&) {
    throw std::runtime_error("batch slots are not supported in the HIP engine");
}

} // namespace strata::glimmer
