// Single-device wave32 implementation of the common Glimmer engine.
#include "../glimmer_engine.hpp"
#include "../glimmer_plan.hpp"
#include "../glimmer_vision.hpp"
#include <cerrno>
#include <thread>
#include "muse_sampling.hpp"
#include "muse_prefix.hpp"
#define STRATA_MUSE_DFLASH
#include "muse_impl.cuh"

namespace strata::glimmer {
using namespace strata::museglimmer;
using Clock = std::chrono::steady_clock;

static cudaError_t query_mem_info(size_t* free_b, size_t* total_b) {
#ifdef __HIP_PLATFORM_AMD__
    return hipMemGetInfo(free_b, total_b);
#else
    return cudaMemGetInfo(free_b, total_b);
#endif
}

static VerifiedPrefix verify_prefix_greedy(const std::vector<int>& ids, const GreedyRow* rows,
                                           int n_rows, int eos, int eot = -1) {
    VerifiedPrefix result;
    for (size_t i = 1; i < ids.size(); ++i) {
        if (static_cast<int>(i - 1) >= n_rows) break;
        const GreedyRow& r = rows[i - 1];
        if (r.nonfinite || r.id < 0) break;
        if (r.id != ids[i]) {
            result.pending = r.id;
            break;
        }
        ++result.keep;
        if ((eos >= 0 && r.id == eos) || (eot >= 0 && r.id == eot)) break;
    }
    return result;
}

// Commit the anchor and only the longest draft prefix matching the target.
// forward_batch leaves the residuals for all rows in xb. Rejecting a suffix
// rewinds both rings logically. Their extra rows protect the accepted window.
struct Verify {
    int limit = 0, proposed = 0, accepted = 0, written = 0, pending = -1;
    DevBuf rows_buf;
    DevBuf greedy_parts;
    DevBuf greedy_out;
    std::vector<float> scores;
    std::vector<GreedyRow> greedy_host;

    Verify() = default;
    Verify(const Verify&) = delete;
    Verify& operator=(const Verify&) = delete;
    ~Verify() = default;

    void init_greedy(int max_rows) {
        const int cap = std::max(1, max_rows);
        greedy_parts = dev_alloc_bytes(static_cast<size_t>(cap) * kGreedyChunks * sizeof(GreedyRow), false);
        greedy_out = dev_alloc_bytes(static_cast<size_t>(cap) * sizeof(GreedyRow), false);
        greedy_host.resize(static_cast<size_t>(cap));
    }

    void init(const Model& m, int n) {
        rows_buf.reset();
        limit = n;
        scores.resize((size_t)(limit + 1) * m.n_vocab);
        rows_buf = dalloc_buf(scores.size());
        init_greedy(limit + 1);
    }

    GreedyRow argmax_rows(const float* rows, int n, int vocab) {
        if (static_cast<size_t>(n) > greedy_host.size()) init_greedy(n);
        k_greedy_argmax<true><<<dim3(kGreedyChunks, n), 256>>>(
            rows, nullptr, greedy_parts.as<GreedyRow>(), vocab);
        k_greedy_argmax<false><<<dim3(1, n), 256>>>(
            nullptr, greedy_parts.as<GreedyRow>(), greedy_out.as<GreedyRow>(), kGreedyChunks);
        CK(cudaGetLastError());
        CK(cudaMemcpy(greedy_host.data(), greedy_out.as<GreedyRow>(),
                      static_cast<size_t>(n) * sizeof(GreedyRow), cudaMemcpyDeviceToHost));
        return greedy_host[0];
    }

    std::vector<int> step(const Model& m, State& s, DFlash& draft, int anchor, int remaining,
                          std::mt19937_64& rng, const Sampling& sampling = {},
                          const std::vector<int32_t>& history = {}, int eos = -1, int eot = -1) {
        const int pos = s.pos;
        auto ids = draft.propose(anchor, pos, draft_tokens_budget(limit, remaining, s.ctx - pos));
        proposed += (int)ids.size();
        ids.insert(ids.begin(), anchor);
        const int n = (int)ids.size(), vocab = (int)m.n_vocab, width = (int)m.n_embd;
        float* rows = rows_buf.as<float>();
        forward_batch(m, s, ids.data(), n, false);
        k_rms<<<n, kThreads>>>(s.xb, m.F("output_norm.weight"), s.hb, width, m.eps);
        gemm_rows(s, m.W("output.weight"), s.hb, rows, n);
        k_scale<<<(n*vocab+255)/256, 256>>>(rows, n*vocab, m.logit_scale);
        if (m.softcap > 0.f) k_softcap<<<(n*vocab+255)/256, 256>>>(rows, n*vocab, m.softcap);
        VerifiedPrefix result;
        if (!sampling.needs_logits()) {
            // Exact lossless greedy path: 12 B/row D2H (192 B at n=16) vs 4*n*vocab B.
            argmax_rows(rows, n, vocab);
            result = verify_prefix_greedy(ids, greedy_host.data(), n, eos, eot);
        } else {
            CK(cudaMemcpy(scores.data(), rows, (size_t)n*vocab*sizeof(float), cudaMemcpyDeviceToHost));
            result = verify_prefix(ids, scores.data(), vocab, sampling, history, rng, eos, eot);
        }
        const int keep = result.keep;
        pending = result.pending;
        written = pos + n;
        draft.span.end = pos + keep;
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
    Verify verify;
    std::unique_ptr<DFlash> draft;
    size_t bytes = 0;
    std::vector<int32_t> cached;
    int oldest = 0;
    int duty = 100;
    bool penalty_prompt = false;

    ~Impl() {
        s.dflash = nullptr;
    }

    void position(int pos, int count) {
        if (pos < 0 || count < 0 || pos > s.ctx - count || (pos && pos != s.pos))
            throw std::invalid_argument("invalid HIP prefill position or context length");
        if (!pos) {
            oldest = 0;
            if (draft) draft->span = {};
        }
        s.pos = pos;
    }

    int max_ring() const {
        return s.ring.empty() ? 0 : *std::max_element(s.ring.begin(), s.ring.end());
    }

    void note_written(int exclusive_end) {
        const int ring = max_ring();
        if (ring > 0 && exclusive_end > ring) oldest = std::max(oldest, exclusive_end - ring);
    }

    bool feed(const int32_t* ids, int count, const float* pixels = nullptr,
              const std::function<bool(int, int)>& progress = nullptr) {
        const int total = count;
        if (!pixels)
            for (int i = 0; i < count; ++i)
                if (ids[i] < 0 || ids[i] >= m.n_vocab) throw std::invalid_argument("invalid token ID");
        while (count) {
            int n = std::min(count, s.batch);
            const auto start = Clock::now();
            forward_batch(m, s, ids, n, count == n, pixels ? &pixels : nullptr);
            note_written(s.pos);
            ids += n;
            count -= n;
            if (progress && !progress(total - count, total)) return false;
            if (count && duty < 100)
                std::this_thread::sleep_for((Clock::now() - start) * (100 - duty) / duty);
        }
        return true;
    }
};

GlimmerEngine::GlimmerEngine(const GlimmerLaunchConfig& cfg)
    : impl_(std::make_unique<Impl>()) {
    const auto launch_chk = strata::glimmer::validate_launch_config(cfg);
    if (!launch_chk) throw std::invalid_argument(launch_chk.reason);
    const auto hip_chk = strata::glimmer::validate_hip_options(cfg.hip, cfg.max_context, Model::kSlotsMax);
    if (!hip_chk) throw std::invalid_argument(hip_chk.reason);
    if (cfg.max_batch != 1) throw std::invalid_argument("HIP requires --batch 1");
    if (cfg.gpus != 1 || cfg.split_layer || cfg.elastic || cfg.kv_mode == KvMode::Q5_0)
        throw std::invalid_argument("HIP requires one GPU, fixed KV and fp16, q8_0 or q4_0");
    if (!cfg.mmproj_keep_ram || cfg.image_cache_mib != 512 || !cfg.image_cache_dir.empty() ||
        cfg.image_cache_disk_mib != 2048 || cfg.image_cache_disk_days != 30) {
        std::fprintf(stderr, "strata-muse: HIP ignores mmproj_keep_ram and image cache options\n");
    }
    const std::string& path = cfg.target_gguf;
    const std::string& assistant = cfg.draft_gguf;
    const int ctx = cfg.max_context;
    const KvMode kv = cfg.kv_mode;
    const std::string& projector = cfg.mmproj_path;
    const HipOptions& hip = cfg.hip;
    auto& p = *impl_;
    auto& m = p.m;
    if (const char* duty = std::getenv("MUSE_PREFILL_DUTY")) {
        if (*duty == '\0') throw std::invalid_argument("MUSE_PREFILL_DUTY must be 1..100");
        char* end = nullptr;
        errno = 0;
        const long v = std::strtol(duty, &end, 10);
        if (errno != 0 || end == duty || *end != '\0' || v < 1 || v > 100)
            throw std::invalid_argument("MUSE_PREFILL_DUTY must be 1..100");
        p.duty = static_cast<int>(v);
    }
    p.penalty_prompt = strata::glimmer::penalty_counts_prompt(std::getenv("STRATA_PENALTY_PROMPT"));
    cudaDeviceProp prop{};
    CK(cudaGetDeviceProperties(&prop, 0));
    const auto dev_chk = strata::glimmer::validate_hip_device(prop.warpSize);
    if (!dev_chk) throw std::runtime_error(dev_chk.reason);
    std::string err;
    size_t before, after, total;
    CK(query_mem_info(&before, &total));
    if (!load(path, m, err, hip.hot_layers, hip.slots)) throw std::runtime_error(err);
    auto& c = p.cfg;
    c.n_layers = m.n_layers;
    c.n_embd = m.n_embd;
    c.n_ff = m.n_ff;
    c.n_head = m.n_head;
    c.n_kv = m.n_head_kv;
    c.head_dim = m.head_dim;
    c.vocab_size = m.n_vocab;
    c.sliding_window = m.swa;
    c.rms_eps = m.eps;
    c.rope_base = m.rope_base;
    c.logit_softcap = m.softcap;
    c.logit_scale = m.logit_scale;
    if (m.bos >= 0) c.bos_id = m.bos;
    if (m.eos >= 0) c.eos_id = m.eos;
    if (m.eot >= 0) c.eot_id = m.eot;
    for (int i = 0; i < c.n_layers; ++i) c.sw_pattern.push_back(m.is_swa(i));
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
        p.draft = std::make_unique<DFlash>(m, p.s, assistant);
        p.verify.init(m, hip.draft_tokens);
        p.dc.enabled = true;
        p.dc.target_layers = p.draft->target_layers;
        p.s.dflash = p.draft.get();
    }
    CK(query_mem_info(&after, &total));
    p.bytes = before > after ? before - after : 0;
}

GlimmerEngine::GlimmerEngine(const std::string& path, const std::string& assistant,
        int gpus, int ctx, KvMode kv, bool elastic, int kv_init_tokens, const std::string& projector,
        bool mmproj_keep_ram, int image_cache_mib, const std::string& image_cache_dir,
        int image_cache_disk_mib, int image_cache_disk_days, int split, int max_batch, HipOptions hip)
    : GlimmerEngine(GlimmerLaunchConfig{
          path, assistant, gpus, ctx, kv, elastic, kv_init_tokens, projector,
          mmproj_keep_ram, image_cache_mib, image_cache_dir,
          image_cache_disk_mib, image_cache_disk_days, split, max_batch, hip}) {}

GlimmerEngine::~GlimmerEngine() = default;
const GlimmerConfig& GlimmerEngine::config() const { return impl_->cfg; }
const DFlashConfig& GlimmerEngine::draft_config() const { return impl_->dc; }
size_t GlimmerEngine::device_bytes(int dev) const { return dev == 0 ? impl_->bytes : 0; }
bool GlimmerEngine::has_mmproj() const { return impl_->vision.loaded(); }
const std::string& GlimmerEngine::mmproj_path() const { return impl_->projector; }
int GlimmerEngine::vision_image_size() const { return impl_->vision.loaded() ? impl_->vision.image_size() : 0; }
int GlimmerEngine::vision_patch_size() const { return impl_->vision.loaded() ? impl_->vision.patch_size() : 0; }
int GlimmerEngine::vision_merge_size() const { return impl_->vision.loaded() ? impl_->vision.merge_size() : 0; }

int GlimmerEngine::max_batch() const { return 1; }
int GlimmerEngine::slot_capacity() const { return impl_->s.ctx; }

void GlimmerEngine::invalidate_cache() {
    impl_->cached.clear();
    impl_->position(0, 0);
}

std::vector<BatchResult> GlimmerEngine::generate_batch(const std::vector<BatchReq>& reqs) {
    // Match the CUDA single-slot fallback for JSON arrays.
    std::vector<BatchResult> results;
    for (const auto& req : reqs) {
        auto& out = results.emplace_back();
        out.slot = req.slot;
        out.ids = generate(req.prompt_ids, req.max_tokens, req.opts, req.reuse_prefix, out.stats);
    }
    return results;
}

// BGEN is rejected by the shared protocol before either multi-slot operation.
bool GlimmerEngine::prefill_slot(int, const std::vector<int32_t>&, int, const SampleOptions&, bool,
        std::mt19937_64&, std::vector<int32_t>&, int32_t&, int&, int&, double&,
        const std::function<bool(int, int, double)>&, const std::vector<int32_t>*) {
    throw std::logic_error("HIP requires --batch 1");
}

void GlimmerEngine::batch_decode_step(const std::vector<BatchStepSlot>&, std::vector<int32_t>&) {
    throw std::logic_error("HIP requires --batch 1");
}

void GlimmerEngine::prefill_tokens(const int32_t* ids, int n, int pos,
        const std::function<bool(int, int)>& on_chunk) {
    impl_->position(pos, n);
    impl_->cached.clear();
    if (!impl_->feed(ids, n, nullptr, on_chunk)) invalidate_cache();
}

bool GlimmerEngine::ingest_embeddings(const float* rows, int n, int pos,
        const std::function<bool(int, int)>& on_chunk) {
    impl_->position(pos, n);
    impl_->cached.clear();
    std::vector<int32_t> ids(n, -1);
    if (!impl_->feed(ids.data(), n, rows, on_chunk)) {
        invalidate_cache();
        return false;
    }
    return true;
}

bool GlimmerEngine::encode_and_ingest_image(const std::string& path, int pos, int& n, std::string& err,
        const std::function<bool(int, int)>& on_chunk) {
    VisionImageResult image;
    if (!has_mmproj()) { err = "missing mmproj"; return false; }
    if (!impl_->vision.encode_image_file(path, image, err)) return false;
    if (image.proj_dim != config().n_embd || image.n_tokens <= 0 ||
        image.emb.size() != size_t(image.n_tokens) * config().n_embd) {
        err = "invalid image projection";
        return false;
    }
    bool ok = false;
    try { ok = ingest_embeddings(image.emb.data(), image.n_tokens, pos, on_chunk); }
    catch (const CudaError&) { throw; }
    catch (const std::exception& e) { invalidate_cache(); err = e.what(); return false; }
    if (!ok) {
        n = 0;
        err = "cancelled";
        return false;
    }
    n = image.n_tokens;
    return true;
}

std::vector<int32_t> GlimmerEngine::generate(const std::vector<int32_t>& ids, int limit,
        const SampleOptions& opts, bool reuse, RunStats& stats,
        const std::function<bool(const std::vector<int32_t>&)>& emit, int offset,
        const std::function<bool(int, int, double)>& on_prefill,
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
               ids[skip] == p.cached[skip]) ++skip;
        if (!prefix::available(skip, p.oldest, m.swa)) skip = 0;
        if (p.draft) skip = p.draft->span.rewind(skip, ids.size(), df::Window, df::Ring);
    }
    if (skip) s.pos = skip;
    else p.position(std::max(0, offset), ids.size());
    p.cached.clear();
    stats.cached_tokens = skip;
    stats.prompt_tokens = ids.size();
    if (!p.feed(ids.data() + skip, int(ids.size()) - skip, nullptr, [&](int done, int total) {
            const double ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
            return !on_prefill || on_prefill(done + skip, total + skip, ms);
        })) {
        invalidate_cache();
        stats.wall_s = stats.pp_s = std::chrono::duration<double>(Clock::now() - start).count();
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
    std::vector<int32_t> history;
    if (opts.penalties_active()) {
        if (opts.pen_from >= 0) {
            const std::vector<int32_t>& src =
                (penalty_prompt_override != nullptr && !penalty_prompt_override->empty())
                    ? *penalty_prompt_override
                    : ids;
            if (static_cast<size_t>(opts.pen_from) > src.size()) {
                throw std::invalid_argument("pen_from exceeds prompt length");
            }
            history.assign(src.begin() + opts.pen_from, src.end());
        } else {
            if (p.penalty_prompt) {
                history = (penalty_prompt_override != nullptr && !penalty_prompt_override->empty())
                    ? *penalty_prompt_override
                    : ids;
            } else if (!ids.empty()) {
                history.push_back(ids.back());
            }
        }
    }
    std::mt19937_64 rng(opts.seed ? opts.seed : 42ULL);
    std::vector<float> logits(m.n_vocab);
    std::vector<int32_t> result;
    p.verify.accepted = p.verify.proposed = 0;
    int pending = -1;
    int written = s.pos;
    while (int(result.size()) < limit) {
        int id = pending;
        if (id < 0) {
            if (!sampling.needs_logits()) {
                const GreedyRow gr = p.verify.argmax_rows(s.logits, 1, (int)m.n_vocab);
                if (gr.nonfinite || gr.id < 0) {
                    invalidate_cache();
                    throw std::runtime_error("nonfinite target logits");
                }
                id = gr.id;
            } else {
                CK(cudaMemcpy(logits.data(), s.logits, logits.size()*sizeof(float), cudaMemcpyDeviceToHost));
                for (float value : logits)
                    if (!std::isfinite(value)) {
                        invalidate_cache();
                        throw std::runtime_error("nonfinite target logits");
                    }
                id = sample(logits, sampling, history, rng);
            }
        }
        ++stats.rounds;
        const bool anchor_stop = !opts.ignore_eos && (id == p.cfg.eos_id || id == p.cfg.eot_id);
        std::vector<int32_t> block;
        if (p.draft && !anchor_stop) {
            if (opts.penalties_active()) history.push_back(id);
            block = p.verify.step(m, s, *p.draft, id, limit - int(result.size()), rng, sampling, history,
                                  opts.ignore_eos ? -1 : p.cfg.eos_id,
                                  opts.ignore_eos ? -1 : p.cfg.eot_id);
            if (opts.penalties_active()) history.pop_back();
            pending = p.verify.pending;
            written = std::max(written, p.verify.written);
        } else {
            forward(m, s, id);
            block.push_back(id);
            pending = -1;
            written = std::max(written, s.pos);
        }
        auto stop = std::find_if(block.begin(), block.end(), [&](int token) {
            return !opts.ignore_eos && (token == p.cfg.eos_id || token == p.cfg.eot_id);
        });
        bool done = stop != block.end();
        if (done) block.erase(stop + 1, block.end());
        result.insert(result.end(), block.begin(), block.end());
        if (opts.penalties_active()) history.insert(history.end(), block.begin(), block.end());
        if ((emit && !emit(block)) || done) break;
    }
    p.note_written(written);
    if (reuse && offset < 0) {
        p.cached = ids;
        p.cached.insert(p.cached.end(), result.begin(), result.end());
    }
    const auto end = Clock::now();
    stats.generated_tokens = result.size();
    stats.drafts_offered = p.verify.proposed;
    stats.drafts_accepted = p.verify.accepted;
    stats.decode_s = std::chrono::duration<double>(end - decode).count();
    stats.wall_s = std::chrono::duration<double>(end - start).count();
    stats.tok_s = stats.decode_s > 0 ? result.size() / stats.decode_s : 0;
    return result;
}

} // namespace strata::glimmer
