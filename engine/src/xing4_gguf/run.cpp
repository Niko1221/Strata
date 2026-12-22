// Xing4.0-29B-A4B's CLI and resident `--serve` loop.
//
// WHAT THIS IS.  The forward path (`forward.cu`) loads the weights once and runs a chunk; this file is the
// decoder around it: a prompt is prefilled in chunks through the KV cache, then one token at a time is picked
// and appended.  `--serve` speaks the same line protocol the rest of Strata's engines speak:
//
//     READY <context> stop hold
//     GEN <max_new> [key=value ...] <id,id,...>
//     T <id>            (one per generated token)
//     DONE <produced> <prompt> <prompt_ms> <gen_ms> <finish> 0 0 0
//
// The serve loop keeps one conversation's KV cache and token history alive: a request whose prompt starts with
// that history skips the shared prefix and prefills only the new suffix (`cache_prompt=0` turns it off).  A
// `hold=N:ID` sampling key stops after N reasoning tokens and leaves the prefix for the next pass to reuse.
// STOP ends the running request between prompt chunks or decode steps and returns DONE ... cancel.
// Still not here: MTP/drafting beside a reused prefix, batch slots and vision.
#include "strata/xing4_gguf/engine.hpp"

#include "strata/artifact/gguf_reader.hpp"
#include "strata/xing4_gguf/kv_cache.hpp"
#include "strata/xing4_gguf/sampler.hpp"
#include "strata/xing4_gguf/gpu_sampler.hpp"
#include "strata/xing4_gguf/forward.hpp"
#include "strata/xing4_gguf/geometry.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#if defined(_WIN32)
#include <io.h>
#else
#include <cerrno>
#include <unistd.h>
#endif

#if defined(__HIP_PLATFORM_AMD__) || defined(STRATA_USE_HIP)
#include <hip/hip_runtime.h>
#else
#include <cuda_runtime.h>
#endif

namespace strata::xing4_0 {
namespace {

const char* flag_value(int argc, char** argv, const char* name) {
    for (int i = 1; i + 1 < argc; ++i)
        if (std::strcmp(argv[i], name) == 0) return argv[i + 1];
    return nullptr;
}

bool has_flag(int argc, char** argv, const char* name) {
    for (int i = 1; i < argc; ++i)
        if (std::strcmp(argv[i], name) == 0) return true;
    return false;
}

/// `--expert-cache-slots N` wins over the environment, as the loading docs promise.  A missing, zero or
/// non-numeric value means auto: the loader sizes the cache from the VRAM left after the dense weights.
LoadOptions load_options(int argc, char** argv) {
    LoadOptions opt;
    const char* v = flag_value(argc, argv, "--expert-cache-slots");
    if (v == nullptr) v = std::getenv("STRATA_XING4_EXPERT_SLOTS");
    if (v != nullptr) {
        const int slots = std::atoi(v);
        opt.expert_cache_slots = slots > 0 ? slots : 0;
    }
    const char* policy = std::getenv("STRATA_XING4_CACHE_POLICY");
    if (policy != nullptr && std::strcmp(policy, "global") == 0) opt.global_expert_cache = true;
    return opt;
}

/// `--spec N` / `STRATA_XING4_SPEC`: MTP drafts per speculative round.  0 keeps the path off.  The draft block
/// is loaded only when this is positive; the request itself falls back to one-token decode when the sampler is
/// not greedy or the remaining context cannot hold a verify window.
int spec_drafts(int argc, char** argv) {
    const char* v = flag_value(argc, argv, "--spec");
    if (v == nullptr) v = std::getenv("STRATA_XING4_SPEC");
    if (v == nullptr) return 0;
    const int n = std::atoi(v);
    return std::max(0, std::min(8, n));
}

/// STRATA_XING4_GPU_SAMPLE=1: sample on the device. The host sampler's candidate build and sort of the
/// full vocabulary costs about 20 ms a token on one core; the default stays the host path.
bool gpu_sample_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_XING4_GPU_SAMPLE");
        return v != nullptr && *v != '\0' && *v != '0';
    }();
    return on;
}

struct DevBuf {
    void* p = nullptr;
    std::size_t bytes = 0;
    ~DevBuf() {
        if (p != nullptr) cudaFree(p);
    }
    bool alloc(std::size_t n, const char* what, std::string& err) {
        if (n <= bytes) return true;
        if (p != nullptr) cudaFree(p);
        p = nullptr;
        bytes = 0;
        if (cudaMalloc(&p, n) != cudaSuccess) {
            err = std::string("cannot allocate ") + what + ": " + cudaGetErrorString(cudaGetLastError());
            return false;
        }
        bytes = n;
        return true;
    }
    template <class T>
    T* as() const { return static_cast<T*>(p); }
};

bool parse_ids(const std::string& text, std::vector<int32_t>& ids) {
    for (const char* p = text.c_str(); *p != '\0';) {
        char* end = nullptr;
        const long v = std::strtol(p, &end, 10);
        if (end == p) return false;
        ids.push_back((int32_t) v);
        p = *end == ',' ? end + 1 : end;
    }
    return !ids.empty();
}

std::vector<std::string> fields(const std::string& line) {
    std::vector<std::string> out;
    for (std::size_t i = 0; i < line.size();) {
        while (i < line.size() && line[i] == ' ') ++i;
        const std::size_t start = i;
        while (i < line.size() && line[i] != ' ') ++i;
        if (i > start) out.emplace_back(line.substr(start, i - start));
    }
    return out;
}

struct GenRequest {
    int max_new = 1;
    int hold_n = -1;
    int32_t hold_id = -1;
    xing4_0::SamplerConfig sampler;
    bool ignore_eos = false;
    bool cache_prompt = true;
    std::vector<int32_t> ids;
};

/// One resident conversation: the KV cache keeps every appended row, `history` names the rows it holds.
struct Session {
    xing4_0::KvCache cache;
    std::vector<int32_t> history;
    bool valid = false;
};

/// `GEN <max_new> [key=value ...] <id,id,...>`: the ids are the last field, as in the other engines.
bool parse_gen(const std::string& line, GenRequest& req, std::string& err) {
    const std::vector<std::string> f = fields(line);
    if (f.size() < 3) { err = "GEN needs a token count and ids"; return false; }
    req.max_new = std::atoi(f[1].c_str());
    if (req.max_new < 1) { err = "GEN max_new must be at least 1"; return false; }
    for (std::size_t i = 2; i + 1 < f.size(); ++i) {
        const std::size_t eq = f[i].find('=');
        if (eq == std::string::npos) continue;
        const std::string k = f[i].substr(0, eq), v = f[i].substr(eq + 1);
        if (k == "temperature") req.sampler.temperature = (float) std::atof(v.c_str());
        else if (k == "top_p") req.sampler.top_p = (float) std::atof(v.c_str());
        else if (k == "top_k") req.sampler.top_k = std::atoi(v.c_str());
        else if (k == "seed") req.sampler.seed = std::strtoull(v.c_str(), nullptr, 10);
        else if (k == "repeat_penalty" || k == "penalty_repeat") req.sampler.repeat_penalty = (float) std::atof(v.c_str());
        else if (k == "repeat_last" || k == "penalty_last_n") req.sampler.repeat_last = std::atoi(v.c_str());
        else if (k == "ignore_eos") req.ignore_eos = v == "1";
        else if (k == "cache_prompt") req.cache_prompt = v != "0" && v != "false";
        else if (k == "hold") {
            const std::size_t colon = v.find(':');
            if (colon != std::string::npos) {
                const std::string ns = v.substr(0, colon), ids = v.substr(colon + 1);
                char* end_n = nullptr;
                char* end_id = nullptr;
                const long n = std::strtol(ns.c_str(), &end_n, 10);
                const long id = std::strtol(ids.c_str(), &end_id, 10);
                if (!ns.empty() && !ids.empty() && *end_n == '\0' && *end_id == '\0' && n > 0 && id >= 0 &&
                    n <= std::numeric_limits<int>::max() && id <= std::numeric_limits<int32_t>::max()) {
                    req.hold_n = (int) n;
                    req.hold_id = (int32_t) id;
                }
            }
        }
        // ckpt / slot / ... belong to the main engine: ignored rather than refused.
    }
    if (req.sampler.top_p <= 0.0f) req.sampler.top_p = 1.0f;
    return parse_ids(f.back(), req.ids);
}

double ms_since(std::chrono::steady_clock::time_point t) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count();
}

/// Prefill in chunks, then decode with the host sampler.  `emit` sees every generated token before it is fed
/// back, so the serve loop can stream it.  `draft` is the MTP window (`--spec`); 0 keeps the one-token path.
/// On success `finish` is "stop" or "length"; on failure the caller gets `false` and `err`.
bool generate(Model& model, const Geometry& g, const std::vector<int32_t>& prompt, const GenRequest& req,
              Session& session, int chunk, int reserve, int draft, bool emit_progress,
              const std::function<void(int32_t)>& emit, std::string& err, std::string& finish, int& produced,
              double& prompt_ms, double& gen_ms, int& reused, const std::atomic<bool>* stop_req = nullptr) {
    const int N = g.hidden_dim;
    model.begin_request();
    xing4_0::KvCache& cache = session.cache;
    const auto stop_requested = [&] { return stop_req != nullptr && stop_req->load(std::memory_order_relaxed); };

    // Longest common prefix with the conversation the cache still holds.  At least one prompt token is always
    // recomputed: its logits are what the sampler needs, and a KV row is not a logits row.
    reused = 0;
    if (req.cache_prompt && session.valid) {
        const int cap = std::min<int>({ (int) prompt.size() - 1, (int) session.history.size(), reserve - 1 });
        while (reused < cap && prompt[(std::size_t) reused] == session.history[(std::size_t) reused]) ++reused;
    }
    cache.len = reused;
    session.valid = false;   // until this request completes, the rows are a partial new history
    if (reused > 0) {
        std::printf("RESUME %d\n", reused);
        std::fflush(stdout);
    }

    // Long prompts normally run at the configured chunk (64 tokens here), which re-uploads every expert of every
    // routed layer once per chunk.  When the model lends its global expert pool, it also picks a chunk that fits
    // the freed VRAM; the guard puts the pool back on every exit, including a failed chunk.
    int prefill_chunk = chunk;
    std::string lend_err;
    const int pending = (int) prompt.size() - reused;
    const bool lent = pending > 0 && model.begin_prefill(pending, prefill_chunk, lend_err);
    if (!lend_err.empty()) {
        err = lend_err;
        return false;
    }
    struct PrefillLend {
        Model& model;
        bool active;
        ~PrefillLend() {
            if (!active) return;
            std::string ignored;
            (void) model.end_prefill(ignored);
        }
    } lend_guard{model, lent};

    // A verify window and its seed copies need MTP; the prompt pass also fills the draft KV.  A non-greedy request
    // does not use drafts, so it neither pays for the prompt pass nor touches the draft cache.  A reused prefix
    // has no draft rows to match it, so that request stays on the one-token path.
    bool holding = req.hold_n > 0;
    const bool spec_loaded = draft > 0 && model.mtp_loaded();
    const bool spec = spec_loaded && req.sampler.greedy() && reused == 0 && !holding;
    const int D = spec ? draft : 0;
    xing4_0::KvCache draft_cache;
    DevBuf d_chunk, d_seeds, d_hlast, d_verify, d_pending, d_mtp;
    if (spec) {
        if (!xing4_0::kv_cache_init(draft_cache, 1, g.kv_lora_rank, g.rope_dim, reserve, err)) return false;
        const std::size_t rows = (std::size_t) std::max(prefill_chunk, D + 1);
        if (!d_chunk.alloc(rows * (std::size_t) N * sizeof(float), "the prefill hidden rows", err) ||
            !d_seeds.alloc(rows * (std::size_t) N * sizeof(float), "the MTP seeds", err) ||
            !d_hlast.alloc((std::size_t) N * sizeof(float), "the last hidden row", err) ||
            !d_verify.alloc(rows * (std::size_t) N * sizeof(float), "the verify hidden rows", err) ||
            !d_pending.alloc((std::size_t) N * sizeof(float), "the pending seed", err) ||
            !d_mtp.alloc((std::size_t) N * sizeof(float), "the draft seed", err))
            return false;
        cudaMemset(d_hlast.p, 0, (std::size_t) N * sizeof(float));
        cudaDeviceSynchronize();
    }

    ForwardOptions opt;
    opt.cache = &cache;
    xing4_0::Sampler sampler(req.sampler);
    // Opt-in device sampler (STRATA_XING4_GPU_SAMPLE=1). A sampled request on the 131,072-word vocabulary
    // otherwise builds, penalises and sorts the whole candidate list on one host core: about 20 ms a token,
    // half the decode rate. Greedy keeps the host path (its early return is already free). Speculative
    // decode is greedy-only, so the two never meet.
    std::unique_ptr<xing4_0::GpuSampler> gpu_sampler;
    const bool gpu_sampling = gpu_sample_enabled() && !req.sampler.greedy();
    const float* device_logits = nullptr;
    if (gpu_sampling) {
        xing4_0::SamplerConfig resolved = req.sampler;
        resolved.seed = sampler.seed();   // seed 0 resolves to the value a host run reports
        gpu_sampler = std::make_unique<xing4_0::GpuSampler>();
        gpu_sampler->configure(resolved);
        opt.device_logits_out = &device_logits;
    }
    std::vector<float> logits;
    const auto t_prompt = std::chrono::steady_clock::now();
    const int mtp_chunk = std::max(1, std::min(prefill_chunk, 64));
    for (std::size_t at = (std::size_t) reused; at < prompt.size();) {
        if (stop_requested()) {
            prompt_ms = ms_since(t_prompt);
            gen_ms = 0.0;
            produced = 0;
            finish = "cancel";
            return true;
        }
        const int n = (int) std::min<std::size_t>((std::size_t) prefill_chunk, prompt.size() - at);
        const bool last = at + (std::size_t) n == prompt.size();
        std::vector<int32_t> part(prompt.begin() + (std::ptrdiff_t) at, prompt.begin() + (std::ptrdiff_t) (at + n));
        opt.want_logits = last;
        opt.logits_last_only = true;
        opt.hidden_out = spec ? d_chunk.as<float>() : nullptr;
        const auto t_chunk = std::chrono::steady_clock::now();
        if (!model.forward(part, logits, err, opt)) return false;
        if (std::getenv("XING4_CHUNK_TIME") != nullptr)
            std::fprintf(stderr, "xing4 forward %zu..%zu: %.1f ms\n", at, at + (std::size_t) n,
                         std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_chunk).count());
        if (spec) {
            // The draft block sees each token with the trunk hidden of the position BEFORE it: hlast, then this
            // chunk's rows 0 .. n-2.  Split the pass so its attention scratch stays small.
            for (int o = 0; o < n; o += mtp_chunk) {
                const int m = std::min(mtp_chunk, n - o);
                const float* first = o == 0 ? d_hlast.as<float>() : d_chunk.as<float>() + (std::size_t) (o - 1) * N;
                if (cudaMemcpy(d_seeds.as<float>(), first, (std::size_t) N * sizeof(float),
                               cudaMemcpyDeviceToDevice) != cudaSuccess)
                    { err = "cannot build the MTP seed row"; return false; }
                if (m > 1 &&
                    cudaMemcpy(d_seeds.as<float>() + N, d_chunk.as<float>() + (std::size_t) o * N,
                               (std::size_t) (m - 1) * N * sizeof(float), cudaMemcpyDeviceToDevice) != cudaSuccess)
                    { err = "cannot build the MTP seed rows"; return false; }
                std::vector<int32_t> sub(part.begin() + o, part.begin() + o + m);
                if (!model.mtp_forward(sub, d_seeds.as<float>(), draft_cache, nullptr, nullptr, err)) return false;
            }
            if (cudaMemcpy(d_hlast.as<float>(), d_chunk.as<float>() + (std::size_t) (n - 1) * N,
                           (std::size_t) N * sizeof(float), cudaMemcpyDeviceToDevice) != cudaSuccess) {
                err = "cannot keep the last hidden row";
                return false;
            }
        }
        at += (std::size_t) n;
        if (emit_progress) {
            const double ms = ms_since(t_prompt);
            const double rate = (double) (at - (std::size_t) reused) / std::max(1e-9, ms / 1000.0);
            std::printf("PP %zu %zu %.0f %.1f\n", at, prompt.size(), ms, rate);
            std::fflush(stdout);
        }
    }
    if (lent) {
        lend_guard.active = false;
        if (!model.end_prefill(err)) return false;
    }
    prompt_ms = ms_since(t_prompt);
    if (stop_requested()) {
        gen_ms = 0.0;
        produced = 0;
        finish = "cancel";
        return true;
    }

    std::vector<int32_t> history = prompt;
    produced = 0;
    finish = "length";
    std::int64_t id = gpu_sampling ? gpu_sampler->pick(device_logits, g.vocab_size, history)
                                   : sampler.pick(logits.data(), g.vocab_size, history);
    if (id < 0) { err = "the logits row has a non-finite value"; finish = "nonfinite"; return false; }
    int held = 0;
    bool spec_alive = spec;
    std::vector<int32_t> fix;
    if (spec_alive && cudaMemcpy(d_pending.as<float>(), d_hlast.as<float>(), (std::size_t) N * sizeof(float),
                                 cudaMemcpyDeviceToDevice) != cudaSuccess) {
        err = "cannot seed the first draft";
        return false;
    }
    std::size_t rounds = 0, offered = 0, accepted = 0;
    double draft_ms = 0.0, verify_ms = 0.0;
    std::vector<int32_t> drafts((std::size_t) std::max(1, D));
    std::vector<float> mlogits, vlogits;
    const auto t_gen = std::chrono::steady_clock::now();

    for (;;) {
        if (stop_requested()) { finish = "cancel"; break; }
        ++produced;
        emit((int32_t) id);
        history.push_back((int32_t) id);
        bool stop = false;
        if (!req.ignore_eos)
            for (int32_t t : g.stop_tokens) stop = stop || t == id;
        if (stop) { finish = "stop"; break; }
        if (produced >= req.max_new) break;
        if (holding && id == (std::int64_t) req.hold_id) {
            holding = false;
        } else if (holding && ++held >= req.hold_n) {
            finish = "hold";
            break;
        }

        if (spec_alive && (std::int64_t) cache.len + D + 1 > (std::int64_t) reserve) spec_alive = false;
        if (!spec_alive) {
            if (stop_requested()) { finish = "cancel"; break; }
            std::vector<int32_t> one{(int32_t) id};
            opt.want_logits = true;
            opt.logits_last_only = true;
            opt.hidden_out = nullptr;
            if (!model.forward(one, logits, err, opt)) return false;
            id = gpu_sampling ? gpu_sampler->pick(device_logits, g.vocab_size, history)
                              : sampler.pick(logits.data(), g.vocab_size, history);
            if (id < 0) { err = "the logits row has a non-finite value"; finish = "nonfinite"; return false; }
            continue;
        }

        const int base = cache.len;
        const auto t_draft = std::chrono::steady_clock::now();
        // Repair the accepted drafts' KV with the trunk hidden that verification gave them, then append the
        // pending token.  Rejected rows are dropped here, before the next window can read them.
        if (!fix.empty() &&
            cudaMemcpy(d_seeds.as<float>(), d_verify.as<float>(), fix.size() * (std::size_t) N * sizeof(float),
                       cudaMemcpyDeviceToDevice) != cudaSuccess) {
            err = "cannot build the repair seeds";
            return false;
        }
        if (cudaMemcpy(d_seeds.as<float>() + fix.size() * (std::size_t) N, d_pending.as<float>(),
                       (std::size_t) N * sizeof(float), cudaMemcpyDeviceToDevice) != cudaSuccess) {
            err = "cannot seed the pending token";
            return false;
        }
        draft_cache.len -= (int) fix.size();
        std::vector<int32_t> base_tokens = fix;
        base_tokens.push_back((int32_t) id);
        if (!model.mtp_forward(base_tokens, d_seeds.as<float>(), draft_cache, &mlogits, d_mtp.as<float>(), err))
            return false;
        std::vector<int32_t> shist = history;
        std::int64_t picked = sampler.pick(mlogits.data(), g.vocab_size, shist);
        if (picked < 0) { err = "the draft logits row has a non-finite value"; finish = "nonfinite"; return false; }
        drafts[0] = (int32_t) picked;
        shist.push_back(drafts[0]);
        for (int d = 1; d < D; ++d) {
            std::vector<int32_t> one{drafts[(std::size_t) d - 1]};
            if (!model.mtp_forward(one, d_mtp.as<float>(), draft_cache, &mlogits, d_mtp.as<float>(), err))
                return false;
            picked = sampler.pick(mlogits.data(), g.vocab_size, shist);
            if (picked < 0) { err = "the draft logits row has a non-finite value"; finish = "nonfinite"; return false; }
            drafts[(std::size_t) d] = (int32_t) picked;
            shist.push_back(drafts[(std::size_t) d]);
        }

        draft_ms += ms_since(t_draft);
        std::vector<int32_t> window;
        window.reserve((std::size_t) D + 1);
        window.push_back((int32_t) id);
        for (int d = 0; d < D; ++d) window.push_back(drafts[(std::size_t) d]);
        if (stop_requested()) { finish = "cancel"; break; }
        opt.want_logits = true;
        opt.logits_last_only = false;
        opt.hidden_out = d_verify.as<float>();
        const auto t_verify = std::chrono::steady_clock::now();
        if (!model.forward(window, vlogits, err, opt)) return false;
        verify_ms += ms_since(t_verify);

        std::vector<int32_t> vhist = history;
        int a = 0;
        std::int64_t next = -1;
        for (int i = 0; i <= D; ++i) {
            const std::int64_t p = sampler.pick(vlogits.data() + (std::size_t) i * g.vocab_size, g.vocab_size, vhist);
            if (p < 0) { err = "a verify logits row has a non-finite value"; finish = "nonfinite"; return false; }
            if (i < D && p == drafts[(std::size_t) i]) {
                ++a;
                vhist.push_back((int32_t) p);
                continue;
            }
            next = p;
            break;
        }
        ++rounds;
        offered += (std::size_t) D;
        accepted += (std::size_t) a;

        bool ended = false;
        for (int i = 0; i < a; ++i) {
            if (stop_requested()) { finish = "cancel"; ended = true; break; }
            ++produced;
            emit(drafts[(std::size_t) i]);
            history.push_back(drafts[(std::size_t) i]);
            bool draft_stop = false;
            if (!req.ignore_eos)
                for (int32_t t : g.stop_tokens) draft_stop = draft_stop || t == drafts[(std::size_t) i];
            if (draft_stop) { finish = "stop"; ended = true; break; }
            if (produced >= req.max_new) { ended = true; break; }
        }
        if (ended) break;

        cache.len = base + a + 1;
        draft_cache.len = base + a + 1;
        fix.assign(drafts.begin(), drafts.begin() + a);
        if (cudaMemcpy(d_pending.as<float>(), d_verify.as<float>() + (std::size_t) a * N,
                       (std::size_t) N * sizeof(float), cudaMemcpyDeviceToDevice) != cudaSuccess) {
            err = "cannot keep the verified hidden row";
            return false;
        }
        id = next;
    }
    gen_ms = ms_since(t_gen);
    // The rows the cache actually holds are the only ones the next prompt may match; the last emitted token is
    // often selected but never fed back, so `cache.len` (not `history.size()`) is the authoritative length.
    if (cache.len >= 0 && (std::size_t) cache.len <= history.size()) {
        session.history.assign(history.begin(), history.begin() + cache.len);
        session.valid = true;
    }
    if (std::getenv("XING4_SPEC_STATS") != nullptr)
        std::fprintf(stderr,
                     "xing4_0 spec: D %d, %zu rounds, %zu offered, %zu accepted%s; draft %.1f ms/round, verify %.1f "
                     "ms/round\n",
                     D, rounds, offered, accepted,
                     offered == 0 ? "" : (" (" + std::to_string(100.0 * (double) accepted / (double) offered) + "% )").c_str(),
                     rounds == 0 ? 0.0 : draft_ms / (double) rounds, rounds == 0 ? 0.0 : verify_ms / (double) rounds);
    return true;
}

int serve_loop(Model& model, const Geometry& g, int reserve, int chunk, int draft) {
    Session session;
    std::string err;
    if (!xing4_0::kv_cache_init(session.cache, g.trunk_blocks, g.kv_lora_rank, g.rope_dim, reserve, err)) {
        std::printf("ERR %s\n", err.c_str());
        std::fflush(stdout);
        return 1;
    }
    struct StdinShared {
        std::atomic<bool> stop_req{false};
        std::mutex mu;
        std::condition_variable cv;
        std::deque<std::string> lines;
        bool eof = false;
    };
    const auto in_shared = std::make_shared<StdinShared>();
    std::atomic<bool>& stop_req = in_shared->stop_req;
    std::thread([in_shared] {
        // Read the descriptor directly, not std::cin: glibc's exit() flushes stdio and waits for a getline that is
        // blocked on stdin, which would hang an engine ending while the server still holds the pipe.
        std::string l, buf;
        std::size_t scanned = 0;
        char chunk[65536];
        auto getline_fd = [&](std::string& out) -> bool {
            for (;;) {
                const std::size_t nlpos = buf.find('\n', scanned);
                if (nlpos != std::string::npos) {
                    out.assign(buf, 0, nlpos);
                    buf.erase(0, nlpos + 1);
                    scanned = 0;
                    return true;
                }
                scanned = buf.size();
#if defined(_WIN32)
                const int n = _read(0, chunk, (unsigned) sizeof chunk);
#else
                const ssize_t n = ::read(0, chunk, sizeof chunk);
                if (n < 0 && errno == EINTR) continue;
#endif
                if (n <= 0) {
                    if (buf.empty()) return false;
                    out.swap(buf);
                    buf.clear();
                    scanned = 0;
                    return true;
                }
                buf.append(chunk, (std::size_t) n);
            }
        };
        while (getline_fd(l)) {
            if (!l.empty() && l.back() == '\r') l.pop_back();
            if (l.empty()) continue;
            if (l == "STOP") {
                in_shared->stop_req.store(true, std::memory_order_relaxed);
                continue;
            }
            if (l.rfind("GEN ", 0) == 0) in_shared->stop_req.store(false, std::memory_order_relaxed);
            {
                std::lock_guard<std::mutex> lock(in_shared->mu);
                in_shared->lines.push_back(std::move(l));
            }
            in_shared->cv.notify_one();
        }
        {
            std::lock_guard<std::mutex> lock(in_shared->mu);
            in_shared->eof = true;
        }
        in_shared->cv.notify_one();
    }).detach();
    auto next_line = [&](std::string& out) -> bool {
        std::unique_lock<std::mutex> lock(in_shared->mu);
        in_shared->cv.wait(lock, [&] { return !in_shared->lines.empty() || in_shared->eof; });
        if (in_shared->lines.empty()) return false;
        out = std::move(in_shared->lines.front());
        in_shared->lines.pop_front();
        return true;
    };
    std::printf("READY %d stop hold\n", reserve);
    if (gpu_sample_enabled())
        std::fprintf(stderr, "xing4_0 GPU sampler enabled (STRATA_XING4_GPU_SAMPLE): sampled requests keep "
                             "their logits and draw on the device\n");
    std::fflush(stdout);
    std::string line;
    while (next_line(line)) {
        if (line.empty()) continue;
        if (line == "QUIT") return 0;
        if (line == "STOP") continue;   // idle: the reader already set stop_req; the next GEN clears it
        if (line.rfind("GEN ", 0) != 0) {
            std::printf("ERR this engine serves GEN, STOP and QUIT only (got: %.64s)\n", line.c_str());
            std::fflush(stdout);
            continue;
        }
        GenRequest req;
        if (!parse_gen(line, req, err)) {
            std::printf("ERR %s\n", err.c_str());
            std::fflush(stdout);
            continue;
        }
        if (std::any_of(req.ids.begin(), req.ids.end(), [&](int32_t id) { return id < 0 || id >= g.vocab_size; })) {
            std::printf("ERR token outside vocabulary\n");
            std::fflush(stdout);
            continue;
        }
        if ((int) req.ids.size() + req.max_new > reserve) {
            std::printf("ERR the prompt and its %d new tokens need %d of %d context positions\n", req.max_new,
                        (int) req.ids.size() + req.max_new, reserve);
            std::fflush(stdout);
            continue;
        }
        if (req.ignore_eos) req.sampler.excluded_token = g.eos_token_id;
        std::string finish;
        int produced = 0, reused = 0;
        double prompt_ms = 0.0, gen_ms = 0.0;
        if (!generate(model, g, req.ids, req, session, chunk, reserve, draft, true,
                      [](int32_t id) { std::printf("T %d\n", (int) id); std::fflush(stdout); },
                      err, finish, produced, prompt_ms, gen_ms, reused, &stop_req)) {
            std::printf("ERR %s\n", err.c_str());
            std::fflush(stdout);
            continue;
        }
        std::printf("DONE %d %d %.1f %.1f %s 0 0 %d\n", produced, (int) req.ids.size(), prompt_ms, gen_ms,
                    finish.c_str(), reused);
        std::fflush(stdout);
    }
    return 0;
}

}  // namespace

int run(int argc, char** argv) {
    const char* path = flag_value(argc, argv, "--native");
    if (path == nullptr) path = flag_value(argc, argv, "--model");
    if (path == nullptr) {
        std::fprintf(stderr, "xing4_0: no --model / --native\n");
        return 2;
    }
    try {
        // A split model carries its metadata in the first shard, and --native may name any shard.
        const std::string first = strata::gguf_split_paths(path).front();
        const GgufFile meta(first);
        Geometry g;
        const std::string gerr = strata::xing4_0::read_geometry(meta, g, 0);
        if (!gerr.empty()) {
            std::fprintf(stderr, "xing4_0: %s: %s\n", path, gerr.c_str());
            return 2;
        }
        std::fprintf(stderr, "%s", strata::xing4_0::describe(g).c_str());

        const int draft = spec_drafts(argc, argv);
        LoadOptions load_opt = load_options(argc, argv);
        load_opt.enable_mtp = draft > 0;
        std::string err;
        std::unique_ptr<Model> model = Model::load(path, g, err, load_opt);
        if (!model) {
            std::fprintf(stderr, "xing4_0: %s\n", err.c_str());
            return 2;
        }

        const bool serving = has_flag(argc, argv, "--serve");
        int chunk = 512;
        if (const char* v = flag_value(argc, argv, "--chunk")) chunk = std::max(1, std::atoi(v));
        else if (const char* v = std::getenv("STRATA_XING4_CHUNK")) chunk = std::max(1, std::atoi(v));

        if (serving) {
            int reserve = 4096;
            if (const char* v = flag_value(argc, argv, "--context")) reserve = std::max(64, std::atoi(v));
            if (g.max_context > 0) reserve = std::min(reserve, g.max_context);
            return serve_loop(*model, g, reserve, chunk, draft);
        }

        const char* tok_arg = flag_value(argc, argv, "--tokens");
        std::string tok_file;
        if (const char* tf = flag_value(argc, argv, "--tokens-file")) {
            std::FILE* f = std::fopen(tf, "rb");
            if (f == nullptr) {
                std::fprintf(stderr, "xing4_0: --tokens-file %s: cannot open\n", tf);
                return 2;
            }
            char buf[65536];
            std::size_t n = 0;
            while ((n = std::fread(buf, 1, sizeof buf, f)) > 0) tok_file.append(buf, n);
            std::fclose(f);
            tok_arg = tok_file.c_str();
        }
        GenRequest req;
        if (tok_arg == nullptr || !parse_ids(tok_arg, req.ids)) {
            std::fprintf(stderr, "xing4_0: add --tokens a,b,c (or --tokens-file FILE)\n");
            return 2;
        }
        if (const char* v = flag_value(argc, argv, "--max-new")) req.max_new = std::max(1, std::atoi(v));
        std::string serr;
        if (!xing4_0::sampler_config_from_args(argc, argv, req.sampler, serr)) {
            std::fprintf(stderr, "xing4_0: %s\n", serr.c_str());
            return 2;
        }
        const int reserve = (int) req.ids.size() + req.max_new;
        Session session;
        if (!xing4_0::kv_cache_init(session.cache, g.trunk_blocks, g.kv_lora_rank, g.rope_dim, reserve, err)) {
            std::fprintf(stderr, "xing4_0: %s\n", err.c_str());
            return 1;
        }
        std::string finish;
        int produced = 0, reused = 0;
        double prompt_ms = 0.0, gen_ms = 0.0;
        if (!generate(*model, g, req.ids, req, session, chunk, reserve, draft, false,
                      [](int32_t id) { std::printf("T %d\n", (int) id); std::fflush(stdout); },
                      err, finish, produced, prompt_ms, gen_ms, reused)) {
            std::fprintf(stderr, "xing4_0: %s\n", err.c_str());
            return 1;
        }
        std::printf("DONE %d %d %.1f %.1f %s 0 0 0\n", produced, (int) req.ids.size(), prompt_ms, gen_ms,
                    finish.c_str());
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "xing4_0: %s\n", e.what());
        return 2;
    }
}

}  // namespace strata::xing4_0
