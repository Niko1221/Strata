// engine/src/glimmer/glimmer_main.cpp - CLI, --info, --jobs, --bench-batch, --serve (C1-C64), and --serve-stdio runner for Muse-Glimmer 1.5 GGUF

#include "glimmer_engine.hpp"
#include "glimmer_execution.hpp"
#include "glimmer_gguf.hpp"
#include "glimmer_lines.hpp"
#include "glimmer_protocol.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <climits>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace {

using namespace strata::glimmer;

#ifndef GLIMMER_VERSION
#define GLIMMER_VERSION "0.1.90"
#endif
static constexpr const char* kStrataGlimmerVersion = GLIMMER_VERSION;

static SampleOptions to_sample_options(const WireSampleOptions& w) {
    SampleOptions out;
    out.temperature = w.temperature;
    out.top_k = w.top_k;
    out.top_p = w.top_p;
    out.min_p = w.min_p;
    out.seed = w.seed;
    out.penalty_repeat = w.penalty_repeat;
    out.penalty_freq = w.penalty_freq;
    out.penalty_present = w.penalty_present;
    out.penalty_last_n = w.penalty_last_n;
    out.logprobs_k = w.logprobs_k;
    out.allowed_token_ids = w.allowed_token_ids;
    return out;
}

std::string json_str(const std::string& s) {
    std::string o = "\"";
    for (const unsigned char c : s) {
        switch (c) {
        case '"': o += "\\\""; break;
        case '\\': o += "\\\\"; break;
        case '\n': o += "\\n"; break;
        case '\r': o += "\\r"; break;
        case '\t': o += "\\t"; break;
        default:
            if (c < 0x20) {
                char b[8];
                std::snprintf(b, sizeof b, "\\u%04x", c);
                o += b;
            } else {
                o += static_cast<char>(c);
            }
        }
    }
    return o + "\"";
}

bool write_text_file(const std::string& path, const std::string& body, std::string& err) {
    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) { err = "cannot write " + path; return false; }
    const bool ok = std::fwrite(body.data(), 1, body.size(), f) == body.size();
    std::fclose(f);
    if (!ok) err = "short write to " + path;
    return ok;
}

// ---- Header-only --info & --export-tokenizer (uses glimmer_gguf.hpp, zero GPU init) ----

int print_model_info(const std::string& path, bool show_kv) {
    GgufReader r = GgufReader::open(path, /*use_mmap=*/false);
    const std::string arch = r.get_str("general.architecture", "muse-glimmer");
    const std::string p = arch + ".";
    const uint32_t layers = r.get_u32(p + "block_count", 0);
    const uint32_t hidden = r.get_u32(p + "embedding_length", 0);
    const uint32_t ffn = r.get_u32(p + "feed_forward_length", 0);
    const uint32_t heads = r.get_u32(p + "attention.head_count", 0);
    const uint32_t kv_heads = r.get_u32(p + "attention.head_count_kv", 0);
    uint32_t vocab = r.get_u32(p + "vocab_size", 0);
    if (vocab == 0) {
        if (const auto* tok_arr = r.get_meta("tokenizer.ggml.tokens");
            tok_arr && tok_arr->type == GgufValType::ARRAY) {
            vocab = static_cast<uint32_t>(tok_arr->items.size());
        } else if (const auto* emb = r.find_tensor("token_embd.weight");
                   emb && emb->dims.size() >= 2) {
            vocab = static_cast<uint32_t>(emb->dims[1]);
        }
    }
    const uint32_t ctx = r.get_u32(p + "context_length", 0);
    std::printf("arch=%s layers=%u hidden=%u ffn=%u heads=%u kv_heads=%u vocab=%u ctx=%u\n",
                arch.c_str(), layers, hidden, ffn, heads, kv_heads, vocab, ctx);

    if (show_kv) {
        struct QSum {
            size_t count = 0;
            uint64_t bytes = 0;
        };
        std::map<int, QSum> qsums;
        size_t total_tensors = 0;
        uint64_t total_bytes = 0;
        for (size_t s = 0; s < r.shard_count(); ++s) {
            for (const auto& t : r.shard(s).tensors()) {
                uint64_t b = 0;
                try {
                    b = tensor_payload_bytes(t.qtype, t.dims);
                } catch (...) {
                    b = 0;
                }
                auto& qs = qsums[t.qtype];
                qs.count += 1;
                qs.bytes += b;
                total_tensors += 1;
                total_bytes += b;
            }
        }
        std::printf("shards=%zu tensors=%zu total_gib=%.2f",
                    r.shard_count(), total_tensors,
                    static_cast<double>(total_bytes) / (1024.0 * 1024.0 * 1024.0));
        for (const auto& [qt, qs] : qsums) {
            std::printf(" %s=%zu(%.2fGiB)",
                        qtype_name(qt), qs.count,
                        static_cast<double>(qs.bytes) / (1024.0 * 1024.0 * 1024.0));
        }
        std::printf("\n");

        static const char* kKeyTensors[] = {
            "token_embd.weight",
            "output.weight",
            "blk.0.attn_q.weight",
            "blk.0.attn_k.weight",
            "blk.0.attn_v.weight",
            "blk.0.attn_gate.weight",
            "blk.0.attn_output.weight",
            "blk.0.ffn_gate.weight",
            "blk.0.ffn_up.weight",
            "blk.0.ffn_down.weight",
        };
        bool first = true;
        for (const char* name : kKeyTensors) {
            const auto* ti = r.find_tensor(name);
            if (!ti) continue;
            std::printf("%s%s=%s", first ? "key_qtypes: " : " ", name, qtype_name(ti->qtype));
            first = false;
        }
        if (!first) std::printf("\n");
    }
    return 0;
}

int export_tokenizer(const std::string& path, const std::string& dir) {
    GgufReader r = GgufReader::open(path, /*use_mmap=*/false);
    const std::vector<std::string> tokens = r.get_str_array("tokenizer.ggml.tokens");
    if (tokens.empty()) {
        std::fprintf(stderr, "strata-glimmer: no tokenizer.ggml.tokens in %s\n", path.c_str());
        return 1;
    }
    std::error_code ec;
    if (std::filesystem::exists(dir + "/vocab.json", ec)) {
        std::printf("%s already has a tokenizer; nothing written\n", dir.c_str());
        return 0;
    }
    const std::vector<std::string> merges = r.get_str_array("tokenizer.ggml.merges");
    const std::string pre = r.get_str("tokenizer.ggml.pre", "gpt2");
    const std::string tmpl = r.get_str("tokenizer.chat_template", "");
    const int64_t bos = r.has_key("tokenizer.ggml.bos_token_id")
                            ? r.get_meta("tokenizer.ggml.bos_token_id")->as_i64()
                            : -1;
    const int64_t eos = r.has_key("tokenizer.ggml.eos_token_id")
                            ? r.get_meta("tokenizer.ggml.eos_token_id")->as_i64()
                            : -1;
    std::vector<int64_t> tok_types;
    if (const auto* ty_meta = r.get_meta("tokenizer.ggml.token_type");
        ty_meta && ty_meta->type == GgufValType::ARRAY) {
        tok_types.reserve(ty_meta->items.size());
        for (const auto& item : ty_meta->items) tok_types.push_back(item.as_i64());
    }

    std::string vocab = "{", types = "[";
    for (size_t i = 0; i < tokens.size(); ++i) {
        if (i) vocab += ',';
        vocab += json_str(tokens[i]) + ":" + std::to_string(i);
    }
    vocab += "}";
    for (size_t i = 0; i < tok_types.size(); ++i) types += (i ? "," : "") + std::to_string(tok_types[i]);
    types += "]";
    std::string merges_txt;
    for (const std::string& m : merges) merges_txt += m + "\n";
    const std::string cfg = "{\n \"model\": \"gpt2\",\n \"pre\": " + json_str(pre.empty() ? "gpt2" : pre) +
                            ",\n \"vocab_size\": " + std::to_string(tokens.size()) +
                            ",\n \"n_merges\": " + std::to_string(merges.size()) +
                            ",\n \"special_ids\": {" +
                            (bos >= 0 ? "\"bos\":" + std::to_string(bos) : "") +
                            (bos >= 0 && eos >= 0 ? "," : "") +
                            (eos >= 0 ? "\"eos\":" + std::to_string(eos) : "") +
                            "},\n \"add_bos_token\": false,\n \"source\": " +
                            json_str("Muse Glimmer GGUF metadata") + "\n}\n";
    std::filesystem::create_directories(dir, ec);
    std::string err;
    if (!write_text_file(dir + "/vocab.json", vocab, err) ||
        !write_text_file(dir + "/merges.txt", merges_txt, err) ||
        !write_text_file(dir + "/token_type.json", types, err) ||
        !write_text_file(dir + "/tokenizer.json", cfg, err) ||
        (!tmpl.empty() && !write_text_file(dir + "/chat_template.jinja", tmpl, err))) {
        std::fprintf(stderr, "strata-glimmer: %s\n", err.c_str());
        return 1;
    }
    std::printf("wrote %s: vocab %zu, merges %zu, token types %zu, template %zu bytes\n",
                dir.c_str(), tokens.size(), merges.size(), tok_types.size(), tmpl.size());
    return 0;
}

// ---- Parsing helpers ----

bool is_strict_json_number(const std::string& s) {
    if (s.empty()) return false;
    size_t i = 0;
    if (s[i] == '-') {
        ++i;
        if (i >= s.size()) return false;
    }
    if (s[i] == '0') {
        ++i;
    } else if (s[i] >= '1' && s[i] <= '9') {
        while (i < s.size() && s[i] >= '0' && s[i] <= '9') ++i;
    } else {
        return false;
    }
    if (i < s.size() && s[i] == '.') {
        ++i;
        if (i >= s.size() || s[i] < '0' || s[i] > '9') return false;
        while (i < s.size() && s[i] >= '0' && s[i] <= '9') ++i;
    }
    if (i < s.size() && (s[i] == 'e' || s[i] == 'E')) {
        ++i;
        if (i < s.size() && (s[i] == '+' || s[i] == '-')) ++i;
        if (i >= s.size() || s[i] < '0' || s[i] > '9') return false;
        while (i < s.size() && s[i] >= '0' && s[i] <= '9') ++i;
    }
    return i == s.size();
}

// ---- C1..C64 line protocol (--serve) ----

struct ServeBatchSlot {
    bool active = false;
    bool ignore_eos = false;
    int max_new = 0;
    int generated = 0;
    uint64_t seq = 0;
    std::chrono::steady_clock::time_point start_tp{};
};

// ---- Request lanes (--gpus > 1 with --parallel > 1) ----
// One engine per slot on shared weights, each with its own thread: every lane reads and writes as a lone request does
// (with the drafter), and while one is on a card the others are on the next ones.  The slot protocol is the batch one.
class LanePool {
public:
    LanePool(const std::vector<GlimmerEngine*>& engines, const GlimmerConfig& cfg) : cfg_(cfg) {
        for (size_t i = 0; i < engines.size(); ++i) {
            lanes_.push_back(std::make_unique<Lane>());
            Lane* ln = lanes_.back().get();
            ln->eng = engines[i];
            ln->slot = static_cast<int>(i);
            ln->th = std::thread([this, ln] { work(*ln); });
        }
    }
    ~LanePool() {
        for (auto& ln : lanes_) {
            {
                std::lock_guard<std::mutex> lk(ln->mu);
                ln->quit = true;
                ln->cancel = true;
            }
            ln->cv.notify_all();
        }
        for (auto& ln : lanes_) ln->th.join();
    }
    int size() const { return static_cast<int>(lanes_.size()); }
    bool busy(int slot) const { return lanes_[static_cast<size_t>(slot)]->busy; }
    bool any_busy() const {
        for (const auto& ln : lanes_) if (ln->busy) return true;
        return false;
    }
    void submit(BgenCommand&& bg, uint64_t seq = 0, Lines* in = nullptr) {
        Lane& ln = *lanes_[static_cast<size_t>(bg.slot)];
        {
            std::lock_guard<std::mutex> lk(ln.mu);
            ln.cancel = false;
            ln.admitting = true;
            ln.busy = true;
            ln.seq = seq;
            ln.in = in;
            ln.job = std::move(bg);
            ln.has_job = true;
        }
        ln.cv.notify_all();
    }
    void stop(int slot) {
        if (slot >= 0 && slot < size()) lanes_[static_cast<size_t>(slot)]->cancel = true;
    }
    // STOP belongs to the prompt being read; the slots already writing are ended by BSTOP.
    void stop_admissions() {
        for (auto& ln : lanes_) if (ln->busy && ln->admitting) ln->cancel = true;
    }

private:
    struct Lane {
        GlimmerEngine* eng = nullptr;
        int slot = 0;
        std::thread th;
        std::mutex mu;
        std::condition_variable cv;
        BgenCommand job;
        uint64_t seq = 0;
        Lines* in = nullptr;
        bool has_job = false;
        bool quit = false;
        std::atomic<bool> busy{false};
        std::atomic<bool> admitting{false};
        std::atomic<bool> cancel{false};
    };

    void work(Lane& ln) {
        while (true) {
            {
                std::unique_lock<std::mutex> lk(ln.mu);
                ln.cv.wait(lk, [&] { return ln.has_job || ln.quit; });
                if (ln.quit) return;
                ln.has_job = false;
            }
            try {
                run(ln);
            } catch (const CudaError& e) {
                std::fprintf(stderr, "FAIL lane %d: %s\n", ln.slot, e.what());
                std::fflush(stderr);
                std::_Exit(1);   // as the single-request engine: a card error ends the process, the server restarts it
            }
        }
    }

    void run(Lane& ln) {
        const GenCommand& r = ln.job.req;
        const auto t0 = std::chrono::steady_clock::now();
        auto t_admit = t0;
        auto ms_since = [](std::chrono::steady_clock::time_point tp) {
            return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp).count();
        };
        auto cancelled = [&]() -> bool {
            return ln.cancel || (ln.in && ln.in->ended(ln.seq));
        };
        RunStats stats;
        int produced = 0;
        int32_t first = 0;
        bool eos = false, admitted = false, resumed = false;
        auto resume = [&] {
            if (!resumed && stats.cached_tokens > 0) std::printf("RESUME %d\n", stats.cached_tokens);
            resumed = resumed || stats.cached_tokens > 0;
        };
        auto admission = [&](const char* finish, bool goes_on) {   // (the caller holds the output lock)
            resume();
            if (produced > 0) std::printf("T %d\n", static_cast<int>(first));
            emit_done8(produced > 0 ? 1 : 0, r.ids.size(), ms_since(t0), 0.0, finish, 0, 0, stats.cached_tokens);
            std::printf("BADM %d %d\n", ln.slot, goes_on ? 1 : 0);
            std::fflush(stdout);
        };
        auto on_delta = [&](const std::vector<int32_t>& delta) -> bool {
            if (cancelled()) return false;
            std::lock_guard<std::mutex> lk(out_mu_);
            for (const int32_t id : delta) {
                if (eos) break;
                ++produced;
                eos = !r.ignore_eos && (id == cfg_.eos_id || id == cfg_.eot_id);
                if (produced == 1) {
                    first = id;
                    if (eos || r.max_new <= 1) continue;   // over with its first token: said once the lane is free
                    t_admit = std::chrono::steady_clock::now();
                    admitted = true;
                    ln.admitting = false;
                    admission("continue", true);
                } else if (admitted) {
                    std::printf("BT %d %d\n", ln.slot, static_cast<int>(id));
                }
            }
            std::fflush(stdout);
            return !cancelled();
        };
        auto on_prefill = [&](int done, int total, double /*elapsed_ms*/) -> bool {
            if (cancelled()) return false;
            const double ms = ms_since(t0);
            std::lock_guard<std::mutex> lk(out_mu_);
            resume();
            emit_pp(done, total, ms, ms > 0.0 ? std::max(0, done - stats.cached_tokens) * 1000.0 / ms : 0.0);
            std::fflush(stdout);
            return !cancelled();
        };
        std::string err;
        try {
            ln.eng->generate(r.ids, r.max_new, to_sample_options(r.smp), r.cache_prompt, stats, on_delta,
                             r.pos0_override, on_prefill, nullptr);
        } catch (const CudaError&) {
            throw;
        } catch (const std::exception& e) {
            err = e.what();
            std::fprintf(stderr, "[glimmer] lane %d: %s\n", ln.slot, err.c_str());
            try { ln.eng->invalidate_cache(); } catch (const std::exception&) {}   // nothing of the failed request is reused
        }
        const bool was_cancelled = cancelled();
        if (ln.in) ln.in->over(ln.seq);
        const double dec_ms = ms_since(t_admit);
        std::lock_guard<std::mutex> lk(out_mu_);
        ln.admitting = false;
        ln.busy = false;   // before the line that hands the slot back
        if (admitted) {
            const char* why = !err.empty() ? "error" : eos ? "stop" : was_cancelled ? "cancel" : "length";
            std::printf("BDONE %d %d %s %.1f\n", ln.slot, produced, why, dec_ms);
            std::fprintf(stderr, "[glimmer] lane %d: prompt %zu (%d kept) %.0f ms, wrote %d in %.0f ms, drafts %d/%d, %s\n",
                         ln.slot, r.ids.size(), stats.cached_tokens, stats.pp_s * 1000.0, produced, dec_ms,
                         static_cast<int>(stats.drafts_accepted), static_cast<int>(stats.drafts_offered), why);
        } else if (!err.empty()) {
            std::printf("ERR BGEN: %s\n", err.c_str());
        } else {
            admission(produced == 0 ? "cancel" : eos ? "stop" : "length", false);
        }
        std::fflush(stdout);
    }

    const GlimmerConfig& cfg_;
    std::mutex out_mu_;
    std::vector<std::unique_ptr<Lane>> lanes_;
};

int run_serve_line_proto(GlimmerEngine& engine, int capacity, int gpus, int n_slots,
                         strata::execution::Backend backend, LanePool* lanes = nullptr,
                         const strata::execution::ExecutionSchedule* builder_plan = nullptr) {
    const auto& cfg = engine.config();
    const auto& ri = engine.runtime_info();
    if (lanes) n_slots = lanes->size();
    std::vector<ServeBatchSlot> slots(static_cast<size_t>(n_slots));

    std::printf("INFO engine=%s arch=muse-glimmer backend=%s gpus=%d vocab=%d batch_slots=%d "
                "kv_global=%s kv_swa=%s mtp=%d images=%d prefix_cache=1 slot_cache_mib=%d tp=%d lanes=%d"
#if !defined(STRATA_GLIMMER_SYCL) && !defined(STRATA_GLIMMER_HIP) && !defined(STRATA_GLIMMER_METAL)
                " rid=1 logprobs=1"
#endif
                "\n",
                kStrataGlimmerVersion,
                strata::execution::backend_name(backend),
                gpus,
                cfg.vocab_size,
                n_slots,
                ri.global_kv_name.empty() ? "auto" : ri.global_kv_name.c_str(),
                ri.swa_kv_name.empty() ? "auto" : ri.swa_kv_name.c_str(),
                ri.dflash_loaded ? 1 : 0,
                engine.has_mmproj() ? 1 : 0,
                ri.slot_cache_mib,
                ri.tp_active ? 1 : 0,
                lanes ? n_slots : 0);
    std::printf("READY %d stop\n", capacity);
    std::fflush(stdout);

    auto in = Lines::start();
    std::string line;
    bool eof_seen = false;
    uint64_t seq = 0;

    auto elapsed_ms_since = [](std::chrono::steady_clock::time_point tp) -> double {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp).count();
    };

    auto cancel_slot = [&](int slot, const char* reason) {
        if (slot < 0 || slot >= n_slots) return;
        auto& st = slots[static_cast<size_t>(slot)];
        if (!st.active) return;
        engine.batch_cancel(slot);
        in->over(st.seq);
        std::printf("BDONE %d %d %s %.1f\n", slot, st.generated, reason, elapsed_ms_since(st.start_tp));
        std::fflush(stdout);
        st = ServeBatchSlot{};
    };

    auto end_told_slots = [&]() {
        for (int s = 0; s < n_slots; ++s) {
            if (slots[static_cast<size_t>(s)].active && in->ended(slots[static_cast<size_t>(s)].seq)) {
                cancel_slot(s, "cancel");
            }
        }
    };

    // One decode step of the running slots.
    auto window = [&]() -> bool {
        std::vector<BatchSlotStep> steps;
        const bool stepped = engine.batch_step(steps);
        for (const auto& step : steps) {
            if (step.slot < 0 || step.slot >= n_slots) continue;
            auto& st = slots[static_cast<size_t>(step.slot)];
            std::printf("BT %d %d\n", step.slot, static_cast<int>(step.token_id));
            st.generated = (step.generated > 0) ? step.generated : (st.generated + 1);
            const bool is_eos = !st.ignore_eos &&
                                (step.token_id == cfg.eos_id || step.token_id == cfg.eot_id);
            if (step.finished || is_eos) {
                const char* reason = is_eos ? "stop"
                                   : (!step.finish_reason.empty() ? step.finish_reason.c_str() : "length");
                if (!step.finished && is_eos) {
                    engine.batch_cancel(step.slot);
                }
                const double dms = (step.decode_ms > 0.0) ? step.decode_ms : elapsed_ms_since(st.start_tp);
                std::printf("BDONE %d %d %s %.1f\n", step.slot, st.generated, reason, dms);
                in->over(st.seq);
                st = ServeBatchSlot{};
            }
        }
        if (!steps.empty()) std::fflush(stdout);
        return stepped;
    };

    while (true) {
        end_told_slots();
        const bool batch_busy = (engine.batch_active_count() > 0);
        bool have_line = false;
        if (batch_busy) {
            have_line = in->try_next(line, seq, eof_seen);
            if (!have_line) {
                if (builder_plan && *builder_plan && !lanes) {
                    const int active_now = engine.batch_active_count();
                    strata::execution::RuntimeStepState step_state{};
                    step_state.active_sequences = active_now;
                    step_state.staged_writers = active_now;
                    step_state.step_verify_rows = active_now;
                    step_state.step_proposal_rows = 0;
                    const auto guard = strata::execution::check_runtime_step(*builder_plan, step_state);
                    if (!guard) {
                        std::fprintf(stderr, "[glimmer] EngineBuilder step guard: %s\n", guard.reason);
                        return 2;
                    }
                }
                const bool stepped = window();
                if (!stepped && engine.batch_active_count() == 0 && eof_seen) return 0;
                if (!stepped) {
                    // Safety exit if engine cannot advance while EOF was already received.
                    for (int s = 0; s < n_slots; ++s) {
                        if (slots[static_cast<size_t>(s)].active) cancel_slot(s, "cancel");
                    }
                    if (eof_seen) return 0;
                }
                continue;
            }
        } else {
            if (!in->next(line, seq)) return 0;
        }

        if (line.empty()) continue;
        if (line == "QUIT") {
            for (int s = 0; s < n_slots; ++s) {
                if (slots[static_cast<size_t>(s)].active) engine.batch_cancel(s);
            }
            return 0;
        }
        // The id goes out before anything else of the request, refusals too (#11028).
        const long long rid = Lines::request_id(line);
        const bool is_request = line.rfind("GEN ", 0) == 0 || line.rfind("BGEN ", 0) == 0;
        struct Over {
            Lines* in;
            uint64_t seq;
            ~Over() { if (in) in->over(seq); }
        } over{is_request ? in.get() : nullptr, seq};
        if (rid >= 0 && is_request) {
            int s = -1;
            if (std::sscanf(line.c_str(), "BGEN %d", &s) == 1 && s >= 0 && s < n_slots) {
                if (lanes && lanes->busy(s)) lanes->stop(s);
                else if (!lanes && slots[static_cast<size_t>(s)].active) cancel_slot(s, "cancel");
            }
            std::printf("RID %lld %d\n", rid, s);
            std::fflush(stdout);
        }
        if (line.rfind("BGEN ", 0) == 0) {
            BgenCommand bg;
            std::string err;
            if (!parse_bgen_command(line, bg, err)) {
                std::printf("ERR BGEN: %s\n", err.c_str());
                std::fflush(stdout);
                continue;
            }
            const GenCommand& r = bg.req;
            if (bg.slot < 0 || bg.slot >= n_slots) {
                std::fprintf(stderr, "[glimmer] BGEN slot %d out of range [0, %d)\n", bg.slot, n_slots);
                std::printf("ERR BGEN: slot %d out of range [0, %d)\n", bg.slot, n_slots);
                std::fflush(stdout);
                continue;
            }
            if (lanes ? lanes->busy(bg.slot) : slots[static_cast<size_t>(bg.slot)].active) {
                std::printf("ERR BGEN: slot %d busy\n", bg.slot);
                std::fflush(stdout);
                continue;
            }
            bool bad = false;
            for (int32_t id : r.ids) bad = bad || id < 0 || id >= cfg.vocab_size;
            if (bad) {
                std::printf("ERR BGEN: token outside vocabulary\n");
                std::fflush(stdout);
                continue;
            }
            if (lanes) {
                if (static_cast<int64_t>(r.ids.size()) + r.max_new > capacity) {
                    std::printf("ERR BGEN: the prompt and its %d new tokens need %lld of %d context positions\n", r.max_new,
                                static_cast<long long>(r.ids.size()) + r.max_new, capacity);
                    std::fflush(stdout);
                    continue;
                }
                over.in = nullptr;
                lanes->submit(std::move(bg), seq, in.get());
                continue;
            }
            try {
                int32_t first_tok = 0;
                bool done = false;
                double prompt_ms = 0.0;
                int reused = 0;
                std::string berr;
                const auto t_read = std::chrono::steady_clock::now();
                engine.read_hook = ReadHook{};
                int last_done = 0;
                // Between two chunks of the read: active-decode steps of running slots (E7/#11809), then control lines (#11028).
                auto on_chunk = [&](int read, int total) {
                    const double ms = elapsed_ms_since(t_read);
                    emit_pp(read, total, ms, ms > 0.0 ? read * 1000.0 / ms : 0.0);
                    std::fflush(stdout);
                    end_told_slots();
                    const int ticks = (read - last_done > 256) ? 2 : 1;
                    last_done = read;
                    for (int t = 0; t < ticks && engine.batch_active_count() > 0; ++t) window();
                    if (in->ended(seq) || in->superseded(seq)) engine.read_hook.want = 's';
                    else if (n_slots > 1 && in->yield_slot(seq) == bg.slot) engine.read_hook.want = 'y';
                };
#if !defined(STRATA_GLIMMER_HIP) && !defined(STRATA_GLIMMER_SYCL) && !defined(__APPLE__)
                const bool admitted = engine.batch_admit(
                    bg.slot, r.ids, r.max_new, to_sample_options(r.smp),
                    first_tok, done, prompt_ms, reused, berr, on_chunk, r.cache_prompt);
#else
                const bool admitted = engine.batch_admit(
                    bg.slot, r.ids, r.max_new, to_sample_options(r.smp),
                    first_tok, done, prompt_ms, reused, berr, on_chunk);
#endif
                const ReadHook read = engine.read_hook;
                engine.read_hook = ReadHook{};
                if (!admitted && read.ended) {
                    if (read.ended == 'y') std::printf("YIELDED %d %d\n", bg.slot, read.read);
                    emit_done8(0, r.ids.size(), elapsed_ms_since(t_read), 0.0, "cancel", 0, 0, reused);
                    std::printf("BADM %d 0\n", bg.slot);
                    std::fflush(stdout);
                    continue;
                }
                if (!admitted) {
                    const std::string msg = berr.empty() ? "slot rejected" : berr;
                    std::fprintf(stderr, "[glimmer] BGEN slot %d rejected: %s\n", bg.slot, msg.c_str());
                    std::printf("ERR BGEN: %s\n", msg.c_str());
                    std::fflush(stdout);
                    continue;
                }
                const bool is_eos = !r.ignore_eos && (first_tok == cfg.eos_id || first_tok == cfg.eot_id);
                const bool finished_now = (done || is_eos || r.max_new <= 1);
                if (finished_now && !done) {
                    engine.batch_cancel(bg.slot);
                }
                const char* finish_str = is_eos ? "stop" : (finished_now ? "length" : "continue");
                if (reused > 0) {
                    std::printf("RESUME %d\n", reused);
                }
                std::printf("T %d\n", static_cast<int>(first_tok));
#if !defined(STRATA_GLIMMER_SYCL) && !defined(STRATA_GLIMMER_HIP) && !defined(STRATA_GLIMMER_METAL)
                if (r.smp.logprobs_k >= 0) {
                    const std::string& lp = engine.last_lp_line();
                    if (!lp.empty()) std::printf("%s\n", lp.c_str());
                }
#endif
                emit_done8(1, r.ids.size(), prompt_ms, 0.0, finish_str, 0, 0, reused);
                if (finished_now) {
                    std::printf("BADM %d 0\n", bg.slot);
                    slots[static_cast<size_t>(bg.slot)] = ServeBatchSlot{};
                } else {
                    auto& st = slots[static_cast<size_t>(bg.slot)];
                    st.active = true;
                    st.ignore_eos = r.ignore_eos;
                    st.max_new = r.max_new;
                    st.generated = 1;
                    st.seq = seq;
                    over.in = nullptr;
                    st.start_tp = std::chrono::steady_clock::now();
                    std::printf("BADM %d 1\n", bg.slot);
                }
                std::fflush(stdout);
            } catch (const CudaError&) {
                throw;
            } catch (const std::exception& e) {
                std::fprintf(stderr, "[glimmer] BGEN slot %d error: %s\n", bg.slot, e.what());
                std::printf("ERR BGEN: %s\n", e.what());
                std::fflush(stdout);
            }
            continue;
        }
        if (lanes && lanes->any_busy()) {   // the rest runs on the first lane's engine, alone
            std::printf("ERR lanes are active; use BGEN or wait for completion\n");
            std::fflush(stdout);
            continue;
        }
        if (line.rfind("PREFILL ", 0) == 0) {
            if (engine.batch_active_count() > 0) {
                std::printf("ERR PREFILL unavailable while batch slots are active\n");
                std::fflush(stdout);
                continue;
            }
            PrefillCommand pf;
            std::string perr;
            if (!parse_prefill_command(line, pf, perr)) {
                std::printf("ERR %s\n", perr.c_str());
                std::fflush(stdout);
                continue;
            }
            try {
                engine.prefill_tokens(pf.ids.data(), static_cast<int>(pf.ids.size()), pf.pos0);
                std::printf("PREFILL_OK %d\n", pf.pos0 + static_cast<int>(pf.ids.size()));
            } catch (const CudaError&) {
                throw;
            } catch (const std::exception& e) {
                std::printf("ERR %s\n", e.what());
            }
            std::fflush(stdout);
            continue;
        }
        if (line.rfind("ENC_IMG ", 0) == 0) {
            if (engine.batch_active_count() > 0) {
                std::printf("ERR ENC_IMG unavailable while batch slots are active\n");
                std::fflush(stdout);
                continue;
            }
            EncImgCommand ec;
            std::string eerr;
            if (!parse_enc_img_command(line, ec, eerr)) {
                std::printf("ERR %s\n", eerr.c_str());
                std::fflush(stdout);
                continue;
            }
            try {
                int n_tok = 0;
                std::string verr;
                if (!engine.encode_and_ingest_image(ec.path, ec.pos0, n_tok, verr)) {
                    std::printf("ERR %s\n", verr.c_str());
                } else {
                    std::printf("IMG_OK %d\n", n_tok);
                }
            } catch (const CudaError&) {
                throw;
            } catch (const std::exception& e) {
                std::printf("ERR %s\n", e.what());
            }
            std::fflush(stdout);
            continue;
        }
        if (line.rfind("IMG ", 0) == 0) {
            if (engine.batch_active_count() > 0) {
                std::printf("ERR IMG unavailable while batch slots are active\n");
                std::fflush(stdout);
                continue;
            }
            if (!engine.has_mmproj()) {
                std::printf("ERR no_mmproj\n");
                std::fflush(stdout);
                continue;
            }
            ImgCommand ic;
            std::string ierr;
            if (!parse_img_command(line, ic, ierr)) {
                std::printf("ERR %s\n", ierr.c_str());
                std::fflush(stdout);
                continue;
            }
            if (cfg.n_embd <= 0 ||
                static_cast<size_t>(ic.n_tokens) > std::numeric_limits<size_t>::max() / static_cast<size_t>(cfg.n_embd) ||
                static_cast<size_t>(ic.n_tokens) * static_cast<size_t>(cfg.n_embd) > std::numeric_limits<size_t>::max() / sizeof(float)) {
                std::printf("ERR image embedding size overflow\n");
                std::fflush(stdout);
                continue;
            }
            const size_t n_floats = static_cast<size_t>(ic.n_tokens) * static_cast<size_t>(cfg.n_embd);
            FILE* f = std::fopen(ic.path.c_str(), "rb");
            if (!f) {
                std::printf("ERR cannot open image embedding file\n");
                std::fflush(stdout);
                continue;
            }
            std::vector<float> buf(n_floats);
            const size_t got = std::fread(buf.data(), sizeof(float), n_floats, f);
            std::fclose(f);
            if (got != n_floats) {
                std::printf("ERR short read on image embedding file\n");
                std::fflush(stdout);
                continue;
            }
            try {
                engine.ingest_embeddings(buf.data(), ic.n_tokens, ic.pos0);
                std::printf("IMG_OK %d\n", ic.n_tokens);
            } catch (const CudaError&) {
                throw;
            } catch (const std::exception& e) {
                std::printf("ERR %s\n", e.what());
            }
            std::fflush(stdout);
            continue;
        }
        if (line.rfind("GEN ", 0) != 0) {
            std::printf("ERR unknown command (expected GEN, BGEN, BSTOP, STOP, PREFILL, ENC_IMG, IMG, or QUIT; got: %.64s)\n", line.c_str());
            std::fflush(stdout);
            continue;
        }
        if (engine.batch_active_count() > 0) {
            std::printf("ERR batch slots are active; use BGEN or wait for completion\n");
            std::fflush(stdout);
            continue;
        }

        GenCommand r;
        std::string err;
        if (!parse_gen_command(line, r, err)) {
            std::printf("ERR %s\n", err.c_str());
            std::fflush(stdout);
            continue;
        }
        bool bad = false;
        for (int32_t id : r.ids) bad = bad || id < 0 || id >= cfg.vocab_size;
        if (bad) {
            std::printf("ERR token outside vocabulary\n");
            std::fflush(stdout);
            continue;
        }
        const int req_pos0 = (r.pos0_override >= 0) ? r.pos0_override : 0;
        if (static_cast<int64_t>(req_pos0) + static_cast<int64_t>(r.ids.size()) + r.max_new > capacity) {
            std::printf("ERR the prompt and its %d new tokens need %lld of %d context positions\n",
                        r.max_new,
                        static_cast<long long>(req_pos0) + static_cast<long long>(r.ids.size()) + r.max_new,
                        capacity);
            std::fflush(stdout);
            continue;
        }

        bool cancelled = false;
        long long produced = 0;
        bool hit_eos = false;
        auto control = [&]() -> bool {
            if (in->ended(seq) || in->superseded(seq)) cancelled = true;
            return cancelled;
        };

        const auto t_req_start = std::chrono::steady_clock::now();
        auto req_elapsed_ms = [&]() -> double {
            return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_req_start).count();
        };
        auto emit_pp_line = [&](int done, int total, int cached_n) {
            const double elapsed_ms = req_elapsed_ms();
            const int worked = std::max(0, done - cached_n);
            const double tok_s = (elapsed_ms > 0.0) ? (worked * 1000.0 / elapsed_ms) : 0.0;
            emit_pp(done, total, elapsed_ms, tok_s);
            std::fflush(stdout);
        };
        auto finish_img_cancel = [&]() {
            engine.invalidate_cache();
            emit_done8(0, r.ids.size(), req_elapsed_ms(), 0.0, "cancel", 0, 0, 0);
            std::fflush(stdout);
        };

        RunStats stats;
        std::vector<int32_t> gen_ids = r.ids;
        std::vector<int32_t> text_hist;
        const std::vector<int32_t>* pen_prompt_ptr = nullptr;
        int gen_pos0 = r.pos0_override;
        int prior_pp_done = 0;
        double prep_ms = 0.0;
        size_t reported_prompt_tokens = r.ids.size();
        int reported_cached_tokens = 0;
#if !defined(STRATA_GLIMMER_SYCL)
        std::vector<int32_t> mm_expanded_ids;
        const std::vector<int32_t>* cache_prefix_ptr = nullptr;
        int mm_total_tokens = 0;
        int mm_cached = 0;
#endif
        struct ReqInvalidateGuard {
            GlimmerEngine& eng;
            bool active = false;
            ~ReqInvalidateGuard() { if (active) eng.invalidate_cache(); }
            void arm() { active = true; }
            void disarm() { active = false; }
        } img_inv_guard{engine};
        try {
            if (!r.images.empty()) {
                if (!engine.has_mmproj()) {
                    std::printf("ERR no_mmproj\n");
                    std::fflush(stdout);
                    continue;
                }
                PatchPlan plan;
                std::string plan_err;
                if (!plan_patch_segments(r.ids, r.images, plan, plan_err)) {
                    std::printf("ERR %s (%zu placeholders, %zu images)\n", plan_err.c_str(),
                                plan.placeholder_count, r.images.size());
                    std::fflush(stdout);
                    continue;
                }
                text_hist = std::move(plan.text_history);
                pen_prompt_ptr = &text_hist;
#if !defined(STRATA_GLIMMER_SYCL)
                // Deduplicate and prepare all images (single-snapshot hash + canonical BF16) BEFORE mutating KV state.
                const size_t n_imgs = r.images.size();
                std::vector<PreparedImageMeta> img_meta(n_imgs);
                std::vector<std::vector<uint16_t>> img_bf16(n_imgs);
                std::vector<int> img_owner(n_imgs, -1);
                std::map<std::string, int> path_to_owner;
                bool prep_err = false;
                bool prep_cancelled = false;
                for (size_t i = 0; i < n_imgs; ++i) {
                    if (control()) { prep_cancelled = true; break; }
                    auto it = path_to_owner.find(r.images[i]);
                    if (it != path_to_owner.end()) {
                        const int own = it->second;
                        img_owner[i] = own;
                        img_meta[i] = img_meta[static_cast<size_t>(own)];
                        continue;
                    }
                    uint64_t ihash = 0;
                    int itok = 0;
                    std::string verr;
                    if (!engine.prepare_image(r.images[i], ihash, itok, &img_bf16[i], verr, control)) {
                        if (cancelled) { prep_cancelled = true; break; }
                        std::printf("ERR %s\n", verr.c_str());
                        std::fflush(stdout);
                        prep_err = true;
                        break;
                    }
                    if (cancelled) { prep_cancelled = true; break; }
                    img_owner[i] = static_cast<int>(i);
                    img_meta[i] = PreparedImageMeta{ihash, itok};
                    path_to_owner[r.images[i]] = static_cast<int>(i);
                }
                if (prep_cancelled) {
                    // Cancelled during image prep before any KV write: preserve prior cached KV!
                    emit_done8(0, r.ids.size(), req_elapsed_ms(), 0.0, "cancel", 0, 0, 0);
                    std::fflush(stdout);
                    continue;
                }
                if (prep_err) continue;

                const int base_pos0 = (r.pos0_override >= 0) ? r.pos0_override : 0;
                MultimodalPlan mm_plan;
                std::string mm_err;
                const int max_mm_tokens = capacity - base_pos0 - r.max_new;
                if (max_mm_tokens <= 0 ||
                    !build_multimodal_plan(plan, img_meta, cfg.vocab_size, max_mm_tokens, mm_plan, mm_err)) {
                    std::printf("ERR the prompt with image tokens and its %d new tokens exceed %d context positions\n",
                                r.max_new, capacity);
                    std::fflush(stdout);
                    continue;
                }
                mm_total_tokens = mm_plan.total_tokens;
                reported_prompt_tokens = static_cast<size_t>(mm_total_tokens);
                const bool can_mm_cache = (r.pos0_override < 0 && r.cache_prompt && mm_plan.tail_is_text);
                if (can_mm_cache) {
                    mm_cached = engine.prepare_cached_prefix(
                        mm_plan.expanded_ids, true,
                        [&](int m) { return clamp_multimodal_prefix_reuse(mm_plan, m); });
                }
                reported_cached_tokens = mm_cached;

                // Count remaining uses of each unique image buffer among uncached spans so buffers free promptly.
                std::vector<int> img_uses(n_imgs, 0);
                const size_t n_spans = mm_plan.spans.size();
                const size_t prefill_end = mm_plan.tail_is_text ? (n_spans - 1) : n_spans;
                for (size_t s = 0; s < prefill_end; ++s) {
                    const MultimodalSpan& sp = mm_plan.spans[s];
                    if (sp.kind == PatchSegmentKind::Image && sp.start_pos + sp.len > mm_cached) {
                        const int own = img_owner[sp.image_index];
                        if (own >= 0) ++img_uses[static_cast<size_t>(own)];
                    }
                }
                for (size_t i = 0; i < n_imgs; ++i) {
                    if (img_uses[i] == 0) { std::vector<uint16_t>().swap(img_bf16[i]); }
                }

                bool emitted_mm_resume = false;
                if (mm_cached > 0) {
                    std::printf("RESUME %d\n", mm_cached);
                    std::fflush(stdout);
                    emitted_mm_resume = true;
                }

                int cur_pos = base_pos0 + mm_cached;
                prior_pp_done = mm_cached;
                bool img_cancelled = false;
                for (size_t s = 0; s < prefill_end; ++s) {
                    const MultimodalSpan& sp = mm_plan.spans[s];
                    const int sp_end = sp.start_pos + sp.len;
                    if (sp_end <= mm_cached) continue;
                    if (control()) { img_cancelled = true; break; }
                    if (sp.kind == PatchSegmentKind::TextTokens) {
                        const PatchSegment& seg = plan.segments[sp.segment_index];
                        const int skip = std::max(0, mm_cached - sp.start_pos);
                        const int seg_n = sp.len - skip;
                        if (seg_n <= 0) continue;
                        img_inv_guard.arm();
                        engine.prefill_tokens(seg.tokens.data() + skip, seg_n, cur_pos,
                            [&](int cdone, int /*ctotal*/) -> bool {
                                if (control()) return false;
                                emit_pp_line(prior_pp_done + cdone, mm_total_tokens, mm_cached);
                                return !control();
                            });
                        if (cancelled) { img_cancelled = true; break; }
                        cur_pos += seg_n;
                        prior_pp_done += seg_n;
                    } else {
                        const int own = img_owner[sp.image_index];
                        std::vector<float> emb = unpack_bf16_to_f32(img_bf16[static_cast<size_t>(own)]);
                        if (own >= 0 && --img_uses[static_cast<size_t>(own)] <= 0) {
                            std::vector<uint16_t>().swap(img_bf16[static_cast<size_t>(own)]);
                        }
                        img_inv_guard.arm();
                        engine.ingest_embeddings(emb.data(), sp.len, cur_pos,
                            [&](int cdone, int /*ctotal*/) -> bool {
                                if (control()) return false;
                                emit_pp_line(prior_pp_done + cdone, mm_total_tokens, mm_cached);
                                return !control();
                            });
                        if (cancelled) { img_cancelled = true; break; }
                        cur_pos += sp.len;
                        prior_pp_done += sp.len;
                    }
                }
                if (img_cancelled) {
                    engine.invalidate_cache();
                    emit_done8(0, reported_prompt_tokens, req_elapsed_ms(), 0.0, "cancel", 0, 0, mm_cached);
                    std::fflush(stdout);
                    img_inv_guard.disarm();
                    continue;
                }
                if (mm_plan.tail_is_text) {
                    const MultimodalSpan& tail_sp = mm_plan.spans.back();
                    const PatchSegment& tail_seg = plan.segments[tail_sp.segment_index];
                    const int tail_skip = std::max(0, mm_cached - tail_sp.start_pos);
                    gen_ids.assign(tail_seg.tokens.begin() + tail_skip, tail_seg.tokens.end());
                    gen_pos0 = cur_pos;
                } else {
                    gen_ids.clear();
                    gen_pos0 = cur_pos;
                }
                if (r.pos0_override < 0 && mm_plan.tail_is_text) {
                    mm_expanded_ids = std::move(mm_plan.expanded_ids);
                    cache_prefix_ptr = &mm_expanded_ids;
                }
                prep_ms = req_elapsed_ms();
                (void)emitted_mm_resume;
#else
                int cur_pos = (r.pos0_override >= 0) ? r.pos0_override : 0;
                bool img_err = false;
                bool img_cancelled = false;
                const size_t n_segs = plan.segments.size();
                std::vector<int> rem_after_seg(n_segs, 1);
                int running_rem = 0;
                for (size_t s = n_segs; s > 0; --s) {
                    rem_after_seg[s - 1] = std::max(1, running_rem);
                    if (plan.segments[s - 1].kind == PatchSegmentKind::TextTokens) {
                        running_rem += static_cast<int>(plan.segments[s - 1].tokens.size());
                    }
                }
                const bool tail_is_text = (n_segs > 0 && plan.segments.back().kind == PatchSegmentKind::TextTokens);
                const size_t prefill_end = tail_is_text ? (n_segs - 1) : n_segs;
                for (size_t s = 0; s < prefill_end; ++s) {
                    const PatchSegment& seg = plan.segments[s];
                    if (control()) { img_cancelled = true; break; }
                    if (seg.kind == PatchSegmentKind::TextTokens) {
                        const int seg_n = static_cast<int>(seg.tokens.size());
                        if (seg_n <= 0) continue;
                        const int rem_after = rem_after_seg[s];
                        img_inv_guard.arm();
                        engine.prefill_tokens(seg.tokens.data(), seg_n, cur_pos,
                            [&](int cdone, int /*ctotal*/) -> bool {
                                if (control()) return false;
                                const int cur_done = prior_pp_done + cdone;
                                const int cur_total = prior_pp_done + seg_n + rem_after;
                                emit_pp_line(cur_done, cur_total, 0);
                                return !control();
                            });
                        if (cancelled) { img_cancelled = true; break; }
                        cur_pos += seg_n;
                        prior_pp_done += seg_n;
                    } else {
                        int n_img = 0;
                        std::string verr;
                        const int rem_after = rem_after_seg[s];
                        img_inv_guard.arm();
                        if (!engine.encode_and_ingest_image(
                                r.images[seg.image_index], cur_pos, n_img, verr,
                                [&](int cdone, int ctotal) -> bool {
                                    if (control()) return false;
                                    const int cur_done = prior_pp_done + cdone;
                                    const int cur_total = prior_pp_done + ctotal + rem_after;
                                    emit_pp_line(cur_done, cur_total, 0);
                                    return !control();
                                },
                                control)) {
                            if (cancelled) {
                                img_cancelled = true;
                                break;
                            }
                            std::printf("ERR %s\n", verr.c_str());
                            std::fflush(stdout);
                            img_err = true;
                            break;
                        }
                        if (cancelled) { img_cancelled = true; break; }
                        cur_pos += n_img;
                        prior_pp_done += n_img;
                    }
                }
                if (img_cancelled) {
                    finish_img_cancel();
                    img_inv_guard.disarm();
                    continue;
                }
                if (img_err) continue;
                gen_ids = tail_is_text ? std::move(plan.segments.back().tokens) : std::vector<int32_t>{};
                gen_pos0 = cur_pos;
                if (static_cast<int64_t>(gen_pos0) + static_cast<int64_t>(gen_ids.size()) + r.max_new > capacity) {
                    std::printf("ERR the prompt with image tokens and its %d new tokens need %lld of %d context positions\n",
                                r.max_new,
                                static_cast<long long>(gen_pos0) + static_cast<long long>(gen_ids.size()) + r.max_new,
                                capacity);
                    std::fflush(stdout);
                    continue;
                }
                prep_ms = req_elapsed_ms();
#endif
            }
            bool emitted_resume = (reported_cached_tokens > 0);
            auto on_delta_cb = [&](const std::vector<int32_t>& delta) -> bool {
                if (control()) return false;
                const int eff_cached = (reported_cached_tokens > 0) ? reported_cached_tokens : stats.cached_tokens;
                if (!emitted_resume && eff_cached > 0) {
                    std::printf("RESUME %d\n", eff_cached);
                    emitted_resume = true;
                }
                for (int32_t id : delta) {
                    std::printf("T %d\n", static_cast<int>(id));
#if !defined(STRATA_GLIMMER_SYCL) && !defined(STRATA_GLIMMER_HIP) && !defined(STRATA_GLIMMER_METAL)
                    if (r.smp.logprobs_k >= 0 && delta.size() == 1u) {
                        const std::string& lp = engine.last_lp_line();
                        if (!lp.empty()) std::printf("%s\n", lp.c_str());
                    }
#endif
                    ++produced;
                    if (!r.ignore_eos && (id == cfg.eos_id || id == cfg.eot_id)) {
                        hit_eos = true;
                    }
                }
                std::fflush(stdout);
                return !control();
            };
            auto on_prefill_cb = [&](int done, int total, double /*elapsed_ms*/) -> bool {
                if (control()) return false;
                const int eff_cached = (reported_cached_tokens > 0) ? reported_cached_tokens : stats.cached_tokens;
                if (!emitted_resume && eff_cached > 0) {
                    std::printf("RESUME %d\n", eff_cached);
                    emitted_resume = true;
                }
                const int pp_total = (!r.images.empty() && reported_prompt_tokens > 0)
                                         ? static_cast<int>(reported_prompt_tokens)
                                         : (prior_pp_done + total);
                emit_pp_line(prior_pp_done + done, pp_total, eff_cached);
                if (control()) return false;
                const int to = in->yield_slot(seq);
                if (to < 0 || to >= n_slots || n_slots < 2 || done >= total || !r.images.empty()) return true;
                engine.read_hook.park_slot = to;
                return false;
            };
            engine.read_hook = ReadHook{};
#if !defined(STRATA_GLIMMER_SYCL)
            if (cache_prefix_ptr != nullptr) {
                engine.generate_with_prefix_cache(
                    gen_ids, r.max_new, to_sample_options(r.smp),
                    false, stats, on_delta_cb, gen_pos0, on_prefill_cb,
                    pen_prompt_ptr, cache_prefix_ptr);
            } else {
                engine.generate(
                    gen_ids, r.max_new, to_sample_options(r.smp),
                    r.images.empty() && r.cache_prompt, stats, on_delta_cb, gen_pos0,
                    on_prefill_cb, pen_prompt_ptr);
            }
#else
            engine.generate(
                gen_ids, r.max_new, to_sample_options(r.smp),
                r.images.empty() && r.cache_prompt, stats, on_delta_cb, gen_pos0,
                on_prefill_cb, pen_prompt_ptr);
#endif
            const ReadHook read = engine.read_hook;
            engine.read_hook = ReadHook{};
            if (read.park_slot >= 0 && !cancelled) {
                std::printf("YIELDED %d %d\n", read.park_slot, read.read);
                cancelled = true;
            }

            if (!cancelled) img_inv_guard.disarm();

            const int final_cached = (reported_cached_tokens > 0) ? reported_cached_tokens : stats.cached_tokens;
            if (!emitted_resume && final_cached > 0) {
                std::printf("RESUME %d\n", final_cached);
                emitted_resume = true;
            }
            const char* finish = cancelled ? "cancel" : (hit_eos ? "stop" : "length");
            const double prompt_ms = !r.images.empty()
                                         ? (prep_ms + stats.pp_s * 1000.0)
                                         : (stats.pp_s * 1000.0);
            const double decode_ms = stats.decode_s * 1000.0;
            emit_done8(produced, reported_prompt_tokens, prompt_ms, decode_ms, finish,
                       stats.drafts_accepted, stats.drafts_offered, final_cached);
        } catch (const CudaError&) {
            throw;
        } catch (const std::exception& e) {
            std::printf("ERR %s\n", e.what());
        }
        std::fflush(stdout);
    }
}

// ---- Minimal cleanroom JSON helpers (for --serve-stdio and --jobs) ----

bool parse_int_array_opt(const std::string& json, const std::string& key, std::vector<int32_t>& out, bool allow_empty) {
    out.clear();
    const size_t kpos = json.find("\"" + key + "\"");
    if (kpos == std::string::npos) return false;
    const size_t col = json.find(':', kpos + key.size() + 2);
    if (col == std::string::npos) return false;
    const size_t lb = json.find('[', col);
    if (lb == std::string::npos) return false;
    const size_t rb = json.find(']', lb);
    if (rb == std::string::npos) return false;
    const char* p = json.c_str() + lb + 1;
    const char* end = json.c_str() + rb;
    while (p < end) {
        while (p < end && (std::isspace(static_cast<unsigned char>(*p)) || *p == ',')) ++p;
        if (p >= end) break;
        char* next = nullptr;
        long v = std::strtol(p, &next, 10);
        if (next == p) return false;
        out.push_back(static_cast<int32_t>(v));
        p = next;
    }
    return allow_empty ? true : !out.empty();
}

bool parse_int_array(const std::string& json, const std::string& key, std::vector<int32_t>& out) {
    return parse_int_array_opt(json, key, out, false);
}

bool json_skip_ws(const std::string& s, size_t& i) {
    while (i < s.size() && std::isspace(static_cast<unsigned char>(s[i]))) ++i;
    return i < s.size();
}

bool json_parse_hex4(const std::string& s, size_t& i, uint32_t& out) {
    if (i + 4 > s.size()) return false;
    uint32_t v = 0;
    for (int k = 0; k < 4; ++k) {
        const char ch = s[i++];
        v <<= 4;
        if (ch >= '0' && ch <= '9') v |= static_cast<uint32_t>(ch - '0');
        else if (ch >= 'a' && ch <= 'f') v |= static_cast<uint32_t>(ch - 'a' + 10);
        else if (ch >= 'A' && ch <= 'F') v |= static_cast<uint32_t>(ch - 'A' + 10);
        else return false;
    }
    out = v;
    return true;
}

void json_append_utf8(std::string& out, uint32_t cp) {
    if (cp <= 0x7Fu) {
        out.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7FFu) {
        out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else if (cp <= 0xFFFFu) {
        out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else {
        out.push_back(static_cast<char>(0xF0u | (cp >> 18)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    }
}

bool json_parse_string(const std::string& s, size_t& i, std::string& out) {
    if (i >= s.size() || s[i] != '"') return false;
    ++i;
    out.clear();
    while (i < s.size()) {
        const char c = s[i++];
        if (c == '\\') {
            if (i >= s.size()) return false;
            const char e = s[i++];
            switch (e) {
            case '"':  out.push_back('"'); break;
            case '\\': out.push_back('\\'); break;
            case '/':  out.push_back('/'); break;
            case 'b':  out.push_back('\b'); break;
            case 'f':  out.push_back('\f'); break;
            case 'n':  out.push_back('\n'); break;
            case 'r':  out.push_back('\r'); break;
            case 't':  out.push_back('\t'); break;
            case 'u': {
                uint32_t cp = 0;
                if (!json_parse_hex4(s, i, cp)) return false;
                if (cp >= 0xD800u && cp <= 0xDBFFu) {
                    if (i + 2 > s.size() || s[i] != '\\' || s[i + 1] != 'u') return false;
                    i += 2;
                    uint32_t low = 0;
                    if (!json_parse_hex4(s, i, low) || low < 0xDC00u || low > 0xDFFFu) return false;
                    cp = 0x10000u + (((cp - 0xD800u) << 10) | (low - 0xDC00u));
                } else if (cp >= 0xDC00u && cp <= 0xDFFFu) {
                    return false;
                }
                json_append_utf8(out, cp);
                break;
            }
            default:
                return false;
            }
        } else if (c == '"') {
            return true;
        } else {
            out.push_back(c);
        }
    }
    return false;
}

bool json_skip_value(const std::string& s, size_t& i) {
    if (!json_skip_ws(s, i)) return false;
    if (s[i] == '"') {
        std::string tmp;
        return json_parse_string(s, i, tmp);
    }
    if (s[i] == '{' || s[i] == '[') {
        const char open = s[i];
        const char close = (open == '{') ? '}' : ']';
        int depth = 1;
        ++i;
        while (i < s.size() && depth > 0) {
            if (s[i] == '"') {
                std::string tmp;
                if (!json_parse_string(s, i, tmp)) return false;
            } else if (s[i] == '{' || s[i] == '[') {
                ++depth;
                ++i;
            } else if (s[i] == '}' || s[i] == ']') {
                --depth;
                ++i;
                if (depth == 0 && s[i - 1] != close) return false;
            } else {
                ++i;
            }
        }
        return depth == 0;
    }
    while (i < s.size() && s[i] != ',' && s[i] != '}' && s[i] != ']' &&
           !std::isspace(static_cast<unsigned char>(s[i]))) {
        ++i;
    }
    return true;
}

bool get_json_num_token(const std::string& json, const std::string& key, std::string& out, bool& bad_syntax) {
    bad_syntax = false;
    size_t i = 0;
    if (!json_skip_ws(json, i) || json[i] != '{') return false;
    ++i;
    while (json_skip_ws(json, i)) {
        if (json[i] == '}') return false;
        std::string k;
        if (!json_parse_string(json, i, k)) { bad_syntax = true; return false; }
        if (!json_skip_ws(json, i) || json[i] != ':') { bad_syntax = true; return false; }
        ++i;
        if (!json_skip_ws(json, i)) { bad_syntax = true; return false; }
        const size_t val_start = i;
        if (!json_skip_value(json, i)) { bad_syntax = true; return false; }
        const size_t val_end = i;
        if (!json_skip_ws(json, i) || (json[i] != ',' && json[i] != '}')) {
            bad_syntax = true;
            return false;
        }
        if (k == key) {
            out = json.substr(val_start, val_end - val_start);
            if (!is_strict_json_number(out)) { bad_syntax = true; return false; }
            return true;
        }
        if (json[i] == '}') return false;
        ++i;
    }
    return false;
}

bool get_json_str(const std::string& json, const std::string& key, std::string& out) {
    size_t i = 0;
    if (!json_skip_ws(json, i) || json[i] != '{') return false;
    ++i;
    while (json_skip_ws(json, i)) {
        if (json[i] == '}') return false;
        std::string k;
        if (!json_parse_string(json, i, k)) return false;
        if (!json_skip_ws(json, i) || json[i] != ':') return false;
        ++i;
        if (!json_skip_ws(json, i)) return false;
        if (k == key) {
            return json_parse_string(json, i, out);
        }
        if (!json_skip_value(json, i)) return false;
        if (!json_skip_ws(json, i)) return false;
        if (json[i] == '}') return false;
        if (json[i] == ',') ++i;
        else return false;
    }
    return false;
}

bool get_json_num(const std::string& json, const std::string& key, double& out) {
    const size_t kpos = json.find("\"" + key + "\"");
    if (kpos == std::string::npos) return false;
    const size_t col = json.find(':', kpos + key.size() + 2);
    if (col == std::string::npos) return false;
    const char* p = json.c_str() + col + 1;
    while (*p && std::isspace(static_cast<unsigned char>(*p))) ++p;
    if (!*p || (*p != '-' && !std::isdigit(static_cast<unsigned char>(*p)))) return false;
    char* end = nullptr;
    out = std::strtod(p, &end);
    return end != p;
}

bool get_json_bool(const std::string& json, const std::string& key, bool def) {
    const size_t kpos = json.find("\"" + key + "\"");
    if (kpos == std::string::npos) return def;
    const size_t col = json.find(':', kpos + key.size() + 2);
    if (col == std::string::npos) return def;
    const char* p = json.c_str() + col + 1;
    while (*p && std::isspace(static_cast<unsigned char>(*p))) ++p;
    if (std::strncmp(p, "true", 4) == 0) return true;
    if (std::strncmp(p, "false", 5) == 0) return false;
    return def;
}

// ---- Golden-36 Verification Mode (--jobs / --jobs-out) ----

bool write_tf_bin(const std::filesystem::path& path, int32_t P, int32_t K,
                  const std::vector<int32_t>& ids,
                  const std::vector<float>& logits,
                  const std::vector<float>& lse,
                  std::string& err) {
    const size_t pk = static_cast<size_t>(P) * static_cast<size_t>(K);
    if (ids.size() != pk || logits.size() != pk || lse.size() != static_cast<size_t>(P)) {
        err = "teacher-forced buffer size mismatch";
        return false;
    }
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    if (!f) { err = "cannot write " + path.string(); return false; }
    f.write(reinterpret_cast<const char*>(&P), sizeof(int32_t));
    f.write(reinterpret_cast<const char*>(&K), sizeof(int32_t));
    if (pk > 0) {
        f.write(reinterpret_cast<const char*>(ids.data()), static_cast<std::streamsize>(pk * sizeof(int32_t)));
        f.write(reinterpret_cast<const char*>(logits.data()), static_cast<std::streamsize>(pk * sizeof(float)));
    }
    if (P > 0) {
        f.write(reinterpret_cast<const char*>(lse.data()), static_cast<std::streamsize>(static_cast<size_t>(P) * sizeof(float)));
    }
    if (!f) { err = "short write to " + path.string(); return false; }
    return true;
}

int run_jobs_mode(GlimmerEngine& engine, const std::string& jobs_path, const std::string& out_dir) {
    if (out_dir.empty()) {
        std::cerr << "FAIL --jobs requires --jobs-out <dir>\n";
        return 2;
    }
    std::ifstream jf(jobs_path);
    if (!jf) {
        std::cerr << "FAIL cannot open --jobs file: " << jobs_path << "\n";
        return 1;
    }
    std::error_code ec;
    std::filesystem::create_directories(out_dir, ec);
    if (ec) {
        std::cerr << "FAIL cannot create --jobs-out dir " << out_dir << ": " << ec.message() << "\n";
        return 1;
    }

    const int32_t kTopK = 64;
    SampleOptions greedy;
    greedy.temperature = 0.0f;

    int total_jobs = 0;
    int ok_jobs = 0;
    int failed_jobs = 0;
    int nan_jobs = 0;
    std::string line;

    while (std::getline(jf, line)) {
        size_t first_ns = 0;
        while (first_ns < line.size() && std::isspace(static_cast<unsigned char>(line[first_ns]))) ++first_ns;
        if (first_ns >= line.size()) continue;
        ++total_jobs;

        std::string id;
        std::vector<int32_t> prompt_ids, cont_ids;
        if (!get_json_str(line, "id", id) || id.empty() ||
            !parse_int_array(line, "prompt_ids", prompt_ids)) {
            std::fprintf(stderr, "[jobs] line %d: malformed JSON (need id and prompt_ids)\n", total_jobs);
            ++failed_jobs;
            continue;
        }
        (void)parse_int_array_opt(line, "cont_ids", cont_ids, true);
        double dv = 0.0;
        const int gen_n = get_json_num(line, "gen", dv) ? std::max(0, static_cast<int>(dv)) : 128;
        const int tf_req = get_json_num(line, "tf", dv) ? std::max(0, static_cast<int>(dv)) : 64;
        const int tf_n = std::min(tf_req, static_cast<int>(cont_ids.size()));

        bool has_nan = false;
        std::string err;
        if (tf_n > 0) {
            std::vector<int32_t> top_ids;
            std::vector<float> top_logits, lse;
            const bool tf_ok = engine.eval_teacher_forced(
                prompt_ids, cont_ids, tf_n, kTopK, top_ids, top_logits, lse);
            if (!tf_ok) {
                std::fprintf(stderr, "[jobs] %s: eval_teacher_forced failed\n", id.c_str());
                ++failed_jobs;
                continue;
            }
            for (float v : top_logits) {
                if (!std::isfinite(v)) { has_nan = true; break; }
            }
            if (!has_nan) {
                for (float v : lse) {
                    if (!std::isfinite(v)) { has_nan = true; break; }
                }
            }
            const auto tf_path = std::filesystem::path(out_dir) / (id + ".tf.bin");
            if (!write_tf_bin(tf_path, static_cast<int32_t>(tf_n), kTopK, top_ids, top_logits, lse, err)) {
                std::fprintf(stderr, "[jobs] %s: %s\n", id.c_str(), err.c_str());
                ++failed_jobs;
                continue;
            }
        }

        RunStats stats;
        std::vector<int32_t> gen_ids;
        if (gen_n > 0) {
            gen_ids = engine.generate(prompt_ids, gen_n, greedy, /*reuse_prefix=*/false, stats);
        }
        const double pp_tok_s = (stats.pp_s > 0.0) ? (static_cast<double>(stats.prompt_tokens) / stats.pp_s) : 0.0;
        const double decode_tok_s = (stats.tok_s > 0.0)
                                        ? stats.tok_s
                                        : ((stats.decode_s > 0.0)
                                               ? (static_cast<double>(stats.generated_tokens) / stats.decode_s)
                                               : 0.0);

        std::ostringstream js;
        js << "{\"id\":" << json_str(id)
           << ",\"gen_ids\":[";
        for (size_t i = 0; i < gen_ids.size(); ++i) {
            if (i) js << ',';
            js << gen_ids[i];
        }
        js << "],\"nan\":" << (has_nan ? "true" : "false")
           << ",\"decode_tok_s\":" << decode_tok_s
           << ",\"pp_tok_s\":" << pp_tok_s
           << ",\"rounds\":" << stats.rounds
           << ",\"drafts_accepted\":" << stats.drafts_accepted
           << ",\"drafts_offered\":" << stats.drafts_offered
           << "}\n";

        const auto gen_path = std::filesystem::path(out_dir) / (id + ".gen.json");
        if (!write_text_file(gen_path.string(), js.str(), err)) {
            std::fprintf(stderr, "[jobs] %s: %s\n", id.c_str(), err.c_str());
            ++failed_jobs;
            continue;
        }
        if (has_nan) ++nan_jobs;
        ++ok_jobs;
        std::printf("[jobs] %d %s tf=%d gen=%zu pp=%.1ftok/s dec=%.1ftok/s draft=%d/%d%s\n",
                    ok_jobs, id.c_str(), tf_n, gen_ids.size(), pp_tok_s, decode_tok_s,
                    stats.drafts_accepted, stats.drafts_offered, has_nan ? " NAN" : "");
        std::fflush(stdout);
    }

    std::printf("[jobs] summary: total=%d ok=%d failed=%d nan=%d out=%s\n",
                total_jobs, ok_jobs, failed_jobs, nan_jobs, out_dir.c_str());
    return (failed_jobs == 0 && nan_jobs == 0) ? 0 : 1;
}

// ---- --ids CSV or file loader ----

bool load_ids_arg(const std::string& arg, std::vector<std::vector<int32_t>>& out_prompts, std::string& err) {
    out_prompts.clear();
    std::error_code ec;
    if (std::filesystem::exists(arg, ec) && std::filesystem::is_regular_file(arg, ec)) {
        std::ifstream f(arg);
        if (!f) { err = "cannot open --ids file: " + arg; return false; }
        std::string line;
        while (std::getline(f, line)) {
            std::vector<int32_t> row;
            size_t i = 0;
            while (i < line.size()) {
                while (i < line.size() && (std::isspace(static_cast<unsigned char>(line[i])) || line[i] == ',')) ++i;
                if (i >= line.size()) break;
                char* end = nullptr;
                errno = 0;
                const long long v = std::strtoll(line.c_str() + i, &end, 10);
                if (errno != 0 || end == line.c_str() + i || v < 0 || v > 0x7fffffffLL) {
                    err = "invalid token id in --ids file: " + arg;
                    return false;
                }
                row.push_back(static_cast<int32_t>(v));
                i = static_cast<size_t>(end - line.c_str());
            }
            if (!row.empty()) out_prompts.push_back(std::move(row));
        }
        if (out_prompts.empty()) { err = "--ids file contained no token ids: " + arg; return false; }
        return true;
    }
    std::vector<int32_t> single;
    if (!parse_strict_csv_ids(arg, single, err)) {
        if (err.empty()) err = "--ids contained no token ids";
        return false;
    }
    out_prompts.push_back(std::move(single));
    return true;
}

// ---- --bench-batch C1..C64 mode ----

int run_bench_batch_mode(GlimmerEngine& engine, int C,
                         const std::vector<std::vector<int32_t>>& seed_prompts,
                         int max_tokens, const SampleOptions& smp) {
    if (C < 1 || C > 64) {
        std::cerr << "FAIL --bench-batch must be in 1..64\n";
        return 2;
    }
    std::vector<std::vector<int32_t>> prompts;
    prompts.reserve(static_cast<size_t>(C));
    if (seed_prompts.empty()) {
        prompts.assign(static_cast<size_t>(C), {engine.config().bos_id});
    } else {
        for (int i = 0; i < C; ++i) {
            prompts.push_back(seed_prompts[static_cast<size_t>(i) % seed_prompts.size()]);
        }
    }

    std::vector<std::vector<int32_t>> out_gens;
    double prefill_s = 0.0, decode_s = 0.0, agg_tok_s = 0.0, p95_step_ms = 0.0;
    const bool ok = engine.run_batch_benchmark(
        prompts, max_tokens, smp, out_gens, prefill_s, decode_s, agg_tok_s, p95_step_ms);
    if (!ok) {
        std::cerr << "FAIL run_batch_benchmark returned false for C=" << C << "\n";
        return 1;
    }
    bool all_identical = !out_gens.empty();
    for (size_t i = 1; i < out_gens.size(); ++i) {
        if (out_gens[i] != out_gens[0]) {
            all_identical = false;
            break;
        }
    }
    const double per_slot_tok_s = (C > 0) ? (agg_tok_s / static_cast<double>(C)) : 0.0;
    std::printf("{\"C\":%d,\"prefill_s\":%.6f,\"decode_s\":%.6f,\"agg_tok_s\":%.2f,"
                "\"per_slot_tok_s\":%.2f,\"p95_step_ms\":%.3f,\"all_slots_identical_to_slot0\":%s}\n",
                C, prefill_s, decode_s, agg_tok_s, per_slot_tok_s, p95_step_ms,
                all_identical ? "true" : "false");
    std::fprintf(stderr,
                 "[bench-batch] C=%d prefill=%.3fs decode=%.3fs agg=%.2f tok/s per_slot=%.2f tok/s "
                 "p95_step=%.2f ms identical_to_slot0=%s\n",
                 C, prefill_s, decode_s, agg_tok_s, per_slot_tok_s, p95_step_ms,
                 all_identical ? "YES" : "NO");
    return 0;
}

// ---- CLI enum parsers ----

bool parse_kv_mode(const std::string& v, KvMode& out, bool swa_only) {
    if (v == "auto" || v == "AUTO") { out = KvMode::Auto; return true; }
    if (v == "fp16" || v == "f16" || v == "FP16" || v == "F16") { out = KvMode::Fp16; return true; }
    if (v == "q8_0" || v == "q8" || v == "Q8_0" || v == "Q8") { out = KvMode::Q8_0; return true; }
    if (swa_only) return false;
    if (v == "q5_0" || v == "q5" || v == "Q5_0" || v == "Q5") { out = KvMode::Q5_0; return true; }
    if (v == "q4_0" || v == "q4" || v == "Q4_0" || v == "Q4") { out = KvMode::Q4_0; return true; }
    if (v == "q4_1" || v == "Q4_1") { out = KvMode::Q4_1; return true; }
    if (v == "nvfp4" || v == "NVFP4" || v == "fp4" || v == "FP4") { out = KvMode::NvFp4; return true; }
    return false;
}

std::optional<strata::memory::KvFormat> kv_mode_to_format(KvMode m) noexcept {
    using strata::memory::KvFormat;
    switch (m) {
        case KvMode::Fp16:  return KvFormat::Fp16;
        case KvMode::Q8_0:  return KvFormat::Q8_0;
        case KvMode::Q5_0:  return KvFormat::Q5_0;
        case KvMode::Q4_0:  return KvFormat::Q4_0;
        case KvMode::Q4_1:  return KvFormat::Q4_1;
        case KvMode::NvFp4: return KvFormat::NvFp4;
        default:            return std::nullopt;
    }
}

bool parse_tri_mode(const std::string& v, int& out) {
    if (v == "auto" || v == "AUTO") { out = -1; return true; }
    if (v == "0" || v == "off" || v == "false") { out = 0; return true; }
    if (v == "1" || v == "on" || v == "true") { out = 1; return true; }
    return false;
}

bool parse_vision_mode(const std::string& v, VisionDeviceMode& out) {
    if (v == "auto" || v == "AUTO") { out = VisionDeviceMode::Auto; return true; }
    if (v == "cpu" || v == "CPU") { out = VisionDeviceMode::Cpu; return true; }
    if (v == "gpu" || v == "GPU") { out = VisionDeviceMode::Gpu; return true; }
    return false;
}

void print_usage() {
    std::cerr << "Usage:\n"
              << "  strata-glimmer --version\n"
              << "  strata-glimmer --info MODEL.gguf [--kv]\n"
              << "  strata-glimmer --export-tokenizer MODEL.gguf DIR\n"
              << "  strata-glimmer --model MODEL.gguf [--draft DRAFT.gguf] [--mmproj PATH]\n"
              << "                 [--gpus N] [--tp auto|0|1] [--capacity|--ctx N] [--split-layer N] [--layer-split A,B,..]\n"
              << "                 [--slot-cache-mib N] [--vram-reserve-mib N] [--vram-gib N]\n"
              << "                 [--kv auto|fp16|q8_0|q5_0|q4_0|q4_1|nvfp4]\n"
              << "                 [--kv-swa auto|fp16|q8_0] [--elastic 0|1] [--kv-init N]\n"
              << "                 [--parallel|--batch N] [--prefill-chunk N] [--engine-builder]\n"
              << "                 [--host-selector auto|0|1] [--cpu-ffn auto|N] [--suffix auto|0|1]\n"
              << "                 [--suffix-strict 0|1]\n"
              << "                 [--draft-k 4|7|8|15] [--prefill-fp8 auto|0|1]\n"
              << "                 [--df2-selector greedy|bellman|viterbi|tree] [--df2-tau T] [--df2-adaptive 0|1]\n"
              << "                 [--df2-beta0 B] [--df2-beta-deep B] [--df2-gamma G]\n"
              << "                 [--df2-logz P] [--df2-tau-ramp R]\n"
              << "                 [--vision-mode auto|cpu|gpu] [--mmproj-ram 0|1]\n"
              << "                 [--rank1-adapter PATH] [--rank1-scale FLOAT]\n"
              << "                 [--kv-spill-dir DIR] [--fast-exp2] [--no-tc16]\n"
              << "                 [--control-vector FILE] [--control-vector-scaled FILE:SCALE[,...]]\n"
              << "                 [--control-vector-layer-range A B] [--cvec-mode add|project]\n"
              << "                 [--cvec-dir per-layer|single:L]\n"
              << "                 [--profile-ops] [--profile]\n"
              << "                 [--ids CSV_OR_FILE] [--max-tokens N] [--temp T]\n"
              << "                 [--jobs JOBS.jsonl --jobs-out DIR]\n"
              << "                 [--bench-batch C]\n"
              << "                 [--serve] [--serve-stdio]\n";
}

} // namespace

int main(int argc, char** argv) {
    try {
        bool serve_line_proto = false;
        bool serve_stdio = false;
        bool engine_builder = false;
        bool info_mode = false;
        bool info_kv = false;
        std::string info_path;
        std::string jobs_path;
        std::string jobs_out_dir;
        int bench_batch = 0;

        for (int i = 1; i < argc; ++i) {
            const std::string a = argv[i];
            if (a == "--serve") serve_line_proto = true;
            if (a == "--info") info_mode = true;
            if (a == "--kv" && info_mode && (i + 1 >= argc || argv[i + 1][0] == '-')) info_kv = true;
        }

        GlimmerEngineOptions opts;
        if (const char* sc_env = std::getenv("STRATA_GLIMMER_SLOT_CACHE_MIB"); sc_env && sc_env[0] != '\0') {
            int iv = 0;
            if (parse_strict_int(sc_env, iv) && iv >= 0) opts.slot_cache_mib = iv;
        }
        if (const char* tp_env = std::getenv("STRATA_GLIMMER_TP"); tp_env && tp_env[0] != '\0') {
            (void)parse_tri_mode(tp_env, opts.tp_mode);
        }
        int max_tokens = 128;
        std::string ids_arg;
        SampleOptions cli_opts;
        std::vector<std::string> unknown_args;

        for (int i = 1; i < argc; ++i) {
            const std::string a = argv[i];
            if (a == "--version") {
                std::printf("strata-glimmer %s (muse-glimmer)\n", kStrataGlimmerVersion);
                return 0;
            } else if (a == "--info" && i + 1 < argc) {
                info_mode = true;
                info_path = argv[++i];
            } else if (a == "--export-tokenizer" && i + 2 < argc) {
                return export_tokenizer(argv[i + 1], argv[i + 2]);
            } else if (a == "--model" && i + 1 < argc) {
                opts.target_gguf = argv[++i];
            } else if (a == "--draft" && i + 1 < argc) {
                const std::string v = argv[++i];
                if (v == "off" || v == "OFF" || v == "none" || v == "NONE" || v == "0") {
                    opts.draft_gguf.clear();
                } else {
                    opts.draft_gguf = v;
                }
            } else if (a == "--drafting" && i + 1 < argc) {
                const std::string v = argv[++i];
                if (v == "off" || v == "OFF" || v == "none" || v == "NONE" || v == "0") {
                    opts.draft_gguf.clear();
                }
            } else if (a == "--mmproj" && i + 1 < argc) {
                const std::string v = argv[++i];
                if (v == "off" || v == "OFF" || v == "none" || v == "NONE" || v == "0") {
                    opts.mmproj_path.clear();
                } else {
                    opts.mmproj_path = v;
                }
            } else if (a == "--vision" && i + 1 < argc) {
                const std::string v = argv[++i];
                if (v == "off" || v == "OFF" || v == "none" || v == "NONE" || v == "0") {
                    opts.mmproj_path.clear();
                } else if (!parse_vision_mode(v, opts.vision_mode)) {
                    std::cerr << "Unknown --vision value (expected auto, cpu, gpu, or off)\n";
                    return 2;
                }
            } else if (a == "--mmproj-ram" && i + 1 < argc) {
                opts.mmproj_keep_ram = (std::stoi(argv[++i]) != 0);
            } else if (a == "--image-cache-mib" && i + 1 < argc) {
                opts.image_cache_mib = std::max(0, std::stoi(argv[++i]));
            } else if (a == "--image-cache-dir" && i + 1 < argc) {
                opts.image_cache_dir = argv[++i];
            } else if (a == "--image-cache-disk-mib" && i + 1 < argc) {
                opts.image_cache_disk_mib = std::max(0, std::stoi(argv[++i]));
            } else if (a == "--image-cache-disk-days" && i + 1 < argc) {
                opts.image_cache_disk_days = std::max(0, std::stoi(argv[++i]));
            } else if (a == "--vision-mode" && i + 1 < argc) {
                const std::string v = argv[++i];
                if (v == "off" || v == "OFF" || v == "none" || v == "NONE") {
                    opts.mmproj_path.clear();
                } else if (!parse_vision_mode(v, opts.vision_mode)) {
                    std::cerr << "Unknown --vision-mode value (expected auto, cpu, gpu, or off)\n";
                    return 2;
                }
            } else if (a == "--kv-spill-dir" && i + 1 < argc) {
                opts.kv_spill_dir = argv[++i];
            } else if (a == "--control-vector" && i + 1 < argc) {
                opts.control_vectors.push_back({argv[++i], 1.0f});
            } else if (a == "--control-vector-scaled" && i + 1 < argc) {
                std::stringstream list(argv[++i]);
                std::string item;
                bool any = false;
                while (std::getline(list, item, ',')) {
                    const size_t colon = item.rfind(':');
                    float sc = 0.0f;
                    if (colon == std::string::npos || colon == 0 ||
                        !parse_strict_float(item.substr(colon + 1), sc)) {
                        std::cerr << "--control-vector-scaled: expected FILE:SCALE, got '"
                                  << item << "'\n";
                        return 2;
                    }
                    opts.control_vectors.push_back({item.substr(0, colon), sc});
                    any = true;
                }
                if (!any) {
                    std::cerr << "--control-vector-scaled: expected FILE:SCALE\n";
                    return 2;
                }
            } else if (a == "--control-vector-layer-range" && i + 2 < argc) {
                if (!parse_strict_int(argv[i + 1], opts.control_vector_first) ||
                    !parse_strict_int(argv[i + 2], opts.control_vector_last)) {
                    std::cerr << "--control-vector-layer-range expects two integers A B\n";
                    return 2;
                }
                i += 2;
            } else if (a == "--cvec-mode" && i + 1 < argc) {
                const std::string m = argv[++i];
                if (m == "project") opts.cvec_mode = 0;
                else if (m == "add") opts.cvec_mode = 1;
                else {
                    std::cerr << "--cvec-mode: add or project, got '" << m << "'\n";
                    return 2;
                }
            } else if (a == "--cvec-dir" && i + 1 < argc) {
                const std::string d = argv[++i];
                if (d == "per-layer") {
                    opts.control_vector_single = -1;
                } else if (d.rfind("single:", 0) == 0) {
                    int layer = -1;
                    if (!parse_strict_int(d.substr(7), layer) || layer < 0) {
                        std::cerr << "--cvec-dir: expected per-layer or single:L, got '"
                                  << d << "'\n";
                        return 2;
                    }
                    opts.control_vector_single = layer;
                } else {
                    std::cerr << "--cvec-dir: expected per-layer or single:L, got '"
                              << d << "'\n";
                    return 2;
                }
            } else if (a == "--vram-gib" && i + 1 < argc) {
                const double vg = std::stod(argv[++i]);
                if (!(vg == 0.0 || vg >= 4.0)) {
                    std::cerr << "Invalid --vram-gib value (expected 0 or >= 4.0)\n";
                    return 2;
                }
                opts.vram_gib_cap = vg;
            } else if (a == "--slot-cache-mib" && i + 1 < argc) {
                int iv = 0;
                if (!parse_strict_int(argv[++i], iv) || iv < 0) {
                    std::cerr << "Invalid --slot-cache-mib value (expected >= 0)\n";
                    return 2;
                }
                opts.slot_cache_mib = iv;
            } else if (a == "--vram-reserve-mib" && i + 1 < argc) {
                int iv = 0;
                if (!parse_strict_int(argv[++i], iv) || iv < 0 || iv > 131072) {
                    std::cerr << "Invalid --vram-reserve-mib value (expected 0..131072)\n";
                    return 2;
                }
                opts.vram_reserve_mib = iv;
            } else if (a == "--vram-reserve" && i + 1 < argc) {
                const double gib = std::stod(argv[++i]);
                if (!std::isfinite(gib) || gib < 0.0 || gib > 128.0) {
                    std::cerr << "Invalid --vram-reserve value (expected 0..128 GiB)\n";
                    return 2;
                }
                opts.vram_reserve_mib = static_cast<int>(std::llround(gib * 1024.0));
            } else if (a == "--tp" && i + 1 < argc) {
                const std::string v = argv[++i];
                if (!parse_tri_mode(v, opts.tp_mode)) {
                    std::cerr << "Unknown --tp value: " << v << " (expected auto, 0, or 1)\n";
                    return 2;
                }
            } else if (a == "--rank1-adapter" && i + 1 < argc) {
                opts.rank1_adapter_path = argv[++i];
            } else if (a == "--rank1-scale" && i + 1 < argc) {
                float fv = 1.0f;
                if (!parse_strict_float(argv[++i], fv)) {
                    std::cerr << "Invalid --rank1-scale value (expected float)\n";
                    return 2;
                }
                opts.rank1_scale = fv;
            } else if (a == "--gpus" && i + 1 < argc) {
                opts.gpus = std::stoi(argv[++i]);
            } else if ((a == "--capacity" || a == "--ctx" || a == "--max-context") && i + 1 < argc) {
                opts.max_context = std::stoi(argv[++i]);
#if GLIMMER_CUDA_ENGINE
            } else if (a == "--layer-split" && i + 1 < argc) {
                std::stringstream ss(argv[++i]);
                std::string part;
                opts.layer_counts.clear();
                while (std::getline(ss, part, ',')) opts.layer_counts.push_back(std::stoi(part));
#endif
            } else if (a == "--split-layer" && i + 1 < argc) {
                opts.split_layer = std::max(0, std::stoi(argv[++i]));
            } else if (a == "--kv") {
                if (info_mode && (i + 1 >= argc || argv[i + 1][0] == '-')) {
                    info_kv = true;
                } else if (i + 1 < argc) {
                    const std::string v = argv[++i];
                    if (!parse_kv_mode(v, opts.kv_mode, false)) {
                        std::cerr << "Unknown --kv value: " << v
                                  << " (expected auto, fp16, q8_0, q5_0, q4_0, q4_1, or nvfp4)\n";
                        return 2;
                    }
                } else {
                    std::cerr << "--kv requires a value\n";
                    return 2;
                }
            } else if (a == "--kv-swa" && i + 1 < argc) {
                const std::string v = argv[++i];
                if (!parse_kv_mode(v, opts.swa_kv_mode, true)) {
                    std::cerr << "Unknown --kv-swa value: " << v << " (expected auto, fp16, or q8_0)\n";
                    return 2;
                }
            } else if (a == "--elastic" && i + 1 < argc) {
                const std::string v = argv[++i];
                opts.elastic = (v == "1" || v == "on" || v == "true");
            } else if (a == "--kv-init" && i + 1 < argc) {
                opts.kv_init_tokens = std::max(256, std::stoi(argv[++i]));
            } else if ((a == "--parallel" || a == "--batch") && i + 1 < argc) {
                opts.parallel_slots = std::stoi(argv[++i]);
                if (opts.parallel_slots < 1 || opts.parallel_slots > 64) {
                    std::cerr << a << " must be in 1..64\n";
                    return 2;
                }
            } else if (a == "--prefill-chunk" && i + 1 < argc) {
                opts.prefill_chunk = std::max(0, std::stoi(argv[++i]));
            } else if (a == "--host-selector" && i + 1 < argc) {
                const std::string v = argv[++i];
                if (!parse_tri_mode(v, opts.host_selector)) {
                    std::cerr << "Unknown --host-selector value: " << v << " (expected auto, 0, or 1)\n";
                    return 2;
                }
            } else if (a == "--cpu-ffn" && i + 1 < argc) {
                const std::string v = argv[++i];
                if (v == "auto" || v == "AUTO") {
                    opts.cpu_ffn_groups = -1;
                } else {
                    int n = 0;
                    if (!parse_strict_int(v, n) || n < 0 || n > 78) {
                        std::cerr << "Invalid --cpu-ffn value: " << v << " (expected auto or 0..78)\n";
                        return 2;
                    }
                    opts.cpu_ffn_groups = n;
                }
            } else if (a == "--suffix" && i + 1 < argc) {
                const std::string v = argv[++i];
                if (!parse_tri_mode(v, opts.suffix_mode)) {
                    std::cerr << "Unknown --suffix value: " << v << " (expected auto, 0, or 1)\n";
                    return 2;
                }
            } else if (a == "--suffix-strict" && i + 1 < argc) {
                const int sv = std::stoi(argv[++i]);
                if (sv != 0 && sv != 1) {
                    std::cerr << "Invalid --suffix-strict value: " << sv << " (expected 0 or 1)\n";
                    return 2;
                }
                opts.suffix_strict = sv;
            } else if (a == "--draft-k" && i + 1 < argc) {
                const int dk = std::stoi(argv[++i]);
                if (dk != 4 && dk != 7 && dk != 8 && dk != 15) {
                    std::cerr << "Invalid --draft-k value: " << dk << " (expected 4, 7, 8, or 15)\n";
                    return 2;
                }
                opts.draft_offer_k = dk;
                opts.draft_offer_k_explicit = true;
            } else if (a == "--df2-selector" && i + 1 < argc) {
                const std::string v = argv[++i];
                if (v == "greedy")       opts.df2_selector = 0;
                else if (v == "bellman") opts.df2_selector = 1;
                else if (v == "viterbi") opts.df2_selector = 2;
                else if (v == "tree")    opts.df2_selector = 3;
                else {
                    std::cerr << "Invalid --df2-selector value: " << v << " (expected greedy, bellman, viterbi, or tree)\n";
                    return 2;
                }
            } else if (a == "--df2-tau" && i + 1 < argc) {
                const float tv = std::stof(argv[++i]);
                if (!(tv >= 0.1f && tv <= 10.0f)) {
                    std::cerr << "Invalid --df2-tau value: " << tv << " (expected 0.1..10.0)\n";
                    return 2;
                }
                opts.df2_tau = tv;
            } else if (a == "--df2-beta0" && i + 1 < argc) {
                const float bv = std::stof(argv[++i]);
                if (!(bv >= 0.0f && bv <= 2.0f)) {
                    std::cerr << "Invalid --df2-beta0 value: " << bv << " (expected 0.0..2.0)\n";
                    return 2;
                }
                opts.df2_beta0 = bv;
            } else if (a == "--df2-beta-deep" && i + 1 < argc) {
                const float bv = std::stof(argv[++i]);
                if (!(bv >= 0.0f && bv <= 2.0f)) {
                    std::cerr << "Invalid --df2-beta-deep value: " << bv << " (expected 0.0..2.0)\n";
                    return 2;
                }
                opts.df2_beta_deep = bv;
            } else if (a == "--df2-gamma" && i + 1 < argc) {
                const float gv = std::stof(argv[++i]);
                if (!(gv >= 0.1f && gv <= 1.0f)) {
                    std::cerr << "Invalid --df2-gamma value: " << gv << " (expected 0.1..1.0)\n";
                    return 2;
                }
                opts.df2_gamma = gv;
            } else if (a == "--df2-logz" && i + 1 < argc) {
                const float lz = std::stof(argv[++i]);
                if (!std::isfinite(lz) || !(lz >= 0.0f && lz <= 2.0f)) {
                    std::cerr << "Invalid --df2-logz value: " << lz << " (expected 0.0..2.0)\n";
                    return 2;
                }
                opts.df2_logz = lz;
            } else if (a == "--df2-tau-ramp" && i + 1 < argc) {
                const float tr = std::stof(argv[++i]);
                if (!std::isfinite(tr) || !(tr >= 0.0f && tr <= 1.0f)) {
                    std::cerr << "Invalid --df2-tau-ramp value: " << tr << " (expected 0.0..1.0)\n";
                    return 2;
                }
                opts.df2_tau_ramp = tr;
            } else if (a == "--df2-adaptive" && i + 1 < argc) {
                const int av = std::stoi(argv[++i]);
                if (av != 0 && av != 1) {
                    std::cerr << "Invalid --df2-adaptive value: " << av << " (expected 0 or 1)\n";
                    return 2;
                }
                opts.df2_adaptive = av;
            } else if (a == "--prefill-fp8" && i + 1 < argc) {
                const std::string v = argv[++i];
                if (!parse_tri_mode(v, opts.prefill_fp8)) {
                    std::cerr << "Unknown --prefill-fp8 value: " << v << " (expected auto, 0, or 1)\n";
                    return 2;
                }
            } else if (a == "--fast-exp2") {
                opts.fast_exp2 = true;
            } else if (a == "--no-tc16") {
                opts.disable_tc16 = true;
            } else if (a == "--profile-ops") {
                opts.profile_ops = true;
            } else if (a == "--profile") {
                opts.profile_rounds = true;
            } else if (a == "--max-tokens" && i + 1 < argc) {
                max_tokens = std::stoi(argv[++i]);
            } else if (a == "--temp" && i + 1 < argc) {
                cli_opts.temperature = std::stof(argv[++i]);
            } else if (a == "--top-k" && i + 1 < argc) {
                cli_opts.top_k = std::stoi(argv[++i]);
            } else if (a == "--top-p" && i + 1 < argc) {
                cli_opts.top_p = std::stof(argv[++i]);
            } else if (a == "--min-p" && i + 1 < argc) {
                cli_opts.min_p = std::stof(argv[++i]);
            } else if (a == "--seed" && i + 1 < argc) {
                cli_opts.seed = std::strtoull(argv[++i], nullptr, 10);
            } else if (a == "--ids" && i + 1 < argc) {
                ids_arg = argv[++i];
            } else if (a == "--jobs" && i + 1 < argc) {
                jobs_path = argv[++i];
            } else if (a == "--jobs-out" && i + 1 < argc) {
                jobs_out_dir = argv[++i];
            } else if (a == "--bench-batch" && i + 1 < argc) {
                bench_batch = std::stoi(argv[++i]);
                if (bench_batch < 1 || bench_batch > 64) {
                    std::cerr << "--bench-batch must be in 1..64\n";
                    return 2;
                }
            } else if (a == "--serve") {
                serve_line_proto = true;
            } else if (a == "--engine-builder") {
                engine_builder = true;
            } else if (a == "--serve-stdio") {
                serve_stdio = true;
            } else if (a == "--help" || a == "-h") {
                print_usage();
                return 0;
            } else {
                if (serve_line_proto) {
                    unknown_args.push_back(a);
                } else {
                    std::cerr << "Unknown argument: " << a << "\n";
                    print_usage();
                    return 2;
                }
            }
        }

        if (info_mode) {
            if (info_path.empty()) {
                std::cerr << "--info requires a model.gguf path\n";
                return 2;
            }
            return print_model_info(info_path, info_kv);
        }

        for (const auto& ua : unknown_args) {
            std::fprintf(stderr, "[glimmer] ignoring unknown argument in --serve mode: %s\n", ua.c_str());
        }

        if (engine_builder && (!serve_line_proto || !jobs_path.empty() || bench_batch > 0)) {
            std::cerr << "--engine-builder requires --serve\n";
            return 2;
        }
        if (opts.target_gguf.empty()) {
            print_usage();
            return 2;
        }
        if (bench_batch > 0 && opts.parallel_slots < bench_batch) {
            opts.parallel_slots = bench_batch;
        }
#if defined(STRATA_GLIMMER_SYCL) || defined(STRATA_GLIMMER_METAL)
        if (opts.slot_cache_mib > 0) {
            std::fprintf(stderr,
                         "[glimmer] note: --slot-cache-mib %d requested, but host RAM slot cache is currently "
                         "supported on NVIDIA CUDA and AMD HIP builds only; running with slot_cache_mib=0\n",
                         opts.slot_cache_mib);
        }
#endif

        std::vector<std::vector<int32_t>> seed_prompts;
        if (!ids_arg.empty()) {
            std::string perr;
            if (!load_ids_arg(ids_arg, seed_prompts, perr)) {
                std::cerr << "FAIL " << perr << "\n";
                return 2;
            }
        }

#if GLIMMER_CUDA_ENGINE
        const int n_lanes = (serve_line_proto && opts.gpus > 1) ? opts.parallel_slots : 1;
        if (n_lanes > 1) {
            opts.parallel_slots = 1;
            opts.lanes = n_lanes;
        }
#endif
        strata::execution::ExecutionSchedule preload_exec{};
        if (engine_builder) {
            if (opts.max_context < 64 || opts.max_context > 1048576) {
                std::cerr << "glimmer: EngineBuilder pre-load rejected max_context=" << opts.max_context
                          << " (expected 64..1048576)\n";
                return 2;
            }
            const auto req_kv = kv_mode_to_format(opts.kv_mode);
            preload_exec = serve_schedule(
                serve_backend(), opts.parallel_slots, opts.parallel_slots, opts.gpus,
                /*paged=*/opts.gpus == 1,
                /*vision_loaded=*/!opts.mmproj_path.empty(), /*require_vision=*/!opts.mmproj_path.empty(),
                /*dflash_loaded=*/!opts.draft_gguf.empty(), /*require_dflash=*/!opts.draft_gguf.empty(),
                opts.draft_offer_k, req_kv, req_kv);
            if (!preload_exec) {
                std::cerr << "glimmer: EngineBuilder pre-load rejected request: " << preload_exec.error << "\n";
                return 2;
            }
        }
#if !GLIMMER_CUDA_ENGINE
        if (!opts.control_vectors.empty()) {
            std::cerr << "strata-glimmer: control vectors require the CUDA backend\n";
            return 2;
        }
#endif
        GlimmerEngine engine(opts);
#if GLIMMER_CUDA_ENGINE
        std::vector<std::unique_ptr<GlimmerEngine>> more_lanes;
        try {
            for (int i = 1; i < n_lanes; ++i) more_lanes.push_back(std::make_unique<GlimmerEngine>(opts, engine));
        } catch (const CudaError& e) {   // each lane holds its own KV, ring and scratch: say what to change, not only the CUDA call
            throw std::runtime_error("not enough GPU memory for --parallel " + std::to_string(n_lanes) + " lanes (" + e.what() +
                                     "); try --prefill-chunk 1024 or a smaller --ctx");
        }
#endif
        for (int d = 0; d < opts.gpus; ++d) {
            std::fprintf(stderr, "rank %d device bytes %zu (%.2f GiB)\n",
                         d, engine.device_bytes(d), engine.device_bytes(d) / (1024.0 * 1024.0 * 1024.0));
        }

        if (!jobs_path.empty()) {
            return run_jobs_mode(engine, jobs_path, jobs_out_dir);
        }

        if (bench_batch > 0) {
            return run_bench_batch_mode(engine, bench_batch, seed_prompts, max_tokens, cli_opts);
        }

        if (serve_line_proto) {
            constexpr auto backend = serve_backend();
            int slots = std::max(1, engine.batch_slots());
            strata::execution::ExecutionSchedule planned_exec{};
            if (engine_builder) {
                const auto& ri = engine.runtime_info();
                std::string kv_lower = ri.global_kv_name;
                for (char& ch : kv_lower) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
                const auto actual_kv = strata::memory::kv_format_from_alias(kv_lower);
                const auto requested_kv = kv_mode_to_format(opts.kv_mode);
                // Compare the original request with the resources that survived loading.
                strata::execution::AllocationSnapshot alloc{};
                alloc.allocated_sequences = engine.batch_slots();
                alloc.allocated_decode_writers = engine.batch_slots();
                alloc.allocated_verify_rows = std::min(
                    kMaxSoloVerifyRows,
                    std::max(engine.batch_slots(),
                             ri.dflash_loaded ? (1 + kMaxDflashTokens) : engine.batch_slots()));
                alloc.allocated_kv = actual_kv;
                alloc.drafter_loaded = ri.dflash_loaded
                    ? strata::execution::DrafterKind::dfly2
                    : strata::execution::DrafterKind::none;
                alloc.drafter_max_tokens = ri.dflash_loaded ? kMaxDflashTokens : 0;
                alloc.vision_mode = engine.has_mmproj()
                    ? strata::execution::VisionMode::exclusive
                    : strata::execution::VisionMode::disabled;
                if (const auto rec = strata::execution::reconcile_allocation(preload_exec, alloc); !rec) {
                    std::cerr << "glimmer: EngineBuilder post-allocation check failed: " << rec.reason << "\n";
                    return 2;
                }
                planned_exec = serve_schedule(backend, opts.parallel_slots, engine.batch_slots(), opts.gpus,
                                              ri.paged_batch_active, engine.has_mmproj(), !opts.mmproj_path.empty(),
                                              ri.dflash_loaded, !opts.draft_gguf.empty(), opts.draft_offer_k,
                                              actual_kv, requested_kv);
                if (!planned_exec) {
                    std::cerr << "glimmer: EngineBuilder: " << planned_exec.error << "\n";
                    return 2;
                }
                slots = planned_exec.sequences;
                std::fprintf(stderr, "[glimmer] EngineBuilder: %d slots, %d decode rows, %d verify rows\n",
                             slots, planned_exec.decode_rows, planned_exec.verify_rows);
            }
#if GLIMMER_CUDA_ENGINE
            if (n_lanes > 1) {
                std::vector<GlimmerEngine*> all{&engine};
                for (auto& e : more_lanes) all.push_back(e.get());
                LanePool pool(all, engine.config());
                return run_serve_line_proto(engine, opts.max_context, opts.gpus, n_lanes, backend, &pool,
                                            engine_builder ? &planned_exec : nullptr);
            }
#endif
            return run_serve_line_proto(engine, opts.max_context, opts.gpus, slots, backend, nullptr,
                                        engine_builder ? &planned_exec : nullptr);
        }

        if (serve_stdio) {
            std::cout << "{\"ready\":true,\"capacity\":" << opts.max_context << "}" << std::endl;
            std::string line;
            while (std::getline(std::cin, line)) {
                if (line.empty()) continue;
                std::vector<int32_t> ids;
                if (!parse_int_array(line, "ids", ids)) {
                    std::cout << "{\"error\":\"invalid ids\"}" << std::endl;
                    continue;
                }
                double v = 0.0;
                int lim = max_tokens;
                if (get_json_num(line, "max_tokens", v)) lim = static_cast<int>(v);
                SampleOptions sopts;
                if (get_json_num(line, "temperature", v)) sopts.temperature = static_cast<float>(v);
                if (get_json_num(line, "top_k", v)) sopts.top_k = static_cast<int>(v);
                if (get_json_num(line, "top_p", v)) sopts.top_p = static_cast<float>(v);
                if (get_json_num(line, "min_p", v)) sopts.min_p = static_cast<float>(v);
                std::string raw_tok;
                bool bad_json = false;
                const bool has_pr = get_json_num_token(line, "penalty_repeat", raw_tok, bad_json);
                if (bad_json) { std::cout << "{\"error\":\"invalid penalty_repeat\"}" << std::endl; continue; }
                if (has_pr) {
                    float fv = 0.0f;
                    if (!parse_strict_float(raw_tok, fv) || fv <= 0.0f) {
                        std::cout << "{\"error\":\"invalid penalty_repeat\"}" << std::endl;
                        continue;
                    }
                    sopts.penalty_repeat = fv;
                }
                const bool has_pf = get_json_num_token(line, "penalty_freq", raw_tok, bad_json);
                if (bad_json) { std::cout << "{\"error\":\"invalid penalty_freq\"}" << std::endl; continue; }
                if (has_pf) {
                    float fv = 0.0f;
                    if (!parse_strict_float(raw_tok, fv)) {
                        std::cout << "{\"error\":\"invalid penalty_freq\"}" << std::endl;
                        continue;
                    }
                    sopts.penalty_freq = fv;
                }
                const bool has_pp = get_json_num_token(line, "penalty_present", raw_tok, bad_json);
                if (bad_json) { std::cout << "{\"error\":\"invalid penalty_present\"}" << std::endl; continue; }
                if (has_pp) {
                    float fv = 0.0f;
                    if (!parse_strict_float(raw_tok, fv)) {
                        std::cout << "{\"error\":\"invalid penalty_present\"}" << std::endl;
                        continue;
                    }
                    sopts.penalty_present = fv;
                }
                const bool has_pln = get_json_num_token(line, "penalty_last_n", raw_tok, bad_json);
                if (bad_json) { std::cout << "{\"error\":\"invalid penalty_last_n\"}" << std::endl; continue; }
                if (has_pln) {
                    int iv = 0;
                    if (!parse_strict_int(raw_tok, iv)) {
                        std::cout << "{\"error\":\"invalid penalty_last_n\"}" << std::endl;
                        continue;
                    }
                    sopts.penalty_last_n = iv;
                }
                if (get_json_num(line, "seed", v)) sopts.seed = static_cast<uint64_t>(v);
                const bool stream = get_json_bool(line, "stream", false);
                const bool feedback = get_json_bool(line, "feedback", false);
                const bool reuse = get_json_bool(line, "reuse", true);

                RunStats stats;
                auto gen = engine.generate(ids, lim, sopts, reuse, stats,
                    [&](const std::vector<int32_t>& delta) -> bool {
                        if (!stream) return true;
                        std::cout << "{\"delta\":[";
                        for (size_t i = 0; i < delta.size(); ++i) {
                            if (i) std::cout << ",";
                            std::cout << delta[i];
                        }
                        std::cout << "]}" << std::endl;
                        if (feedback) {
                            std::string fb;
                            if (!std::getline(std::cin, fb) || fb == "stop") return false;
                        }
                        return true;
                    });

                std::cout << "{\"ids\":[";
                for (size_t i = 0; i < gen.size(); ++i) {
                    if (i) std::cout << ",";
                    std::cout << gen[i];
                }
                std::cout << "],\"n\":" << stats.prompt_tokens
                          << ",\"cached_tokens\":" << stats.cached_tokens
                          << ",\"setup_s\":" << stats.setup_s
                          << ",\"pp_s\":" << stats.pp_s
                          << ",\"seconds\":" << stats.decode_s
                          << ",\"rounds\":" << stats.rounds
                          << ",\"ms\":" << (stats.rounds > 0 ? stats.decode_s * 1000.0 / stats.rounds : 0.0)
                          << ",\"tok_s\":" << stats.tok_s
                          << ",\"wall_s\":" << stats.wall_s << "}" << std::endl;
            }
            return 0;
        }

        const std::vector<int32_t> cli_ids = seed_prompts.empty()
                                                 ? std::vector<int32_t>{engine.config().bos_id}
                                                 : seed_prompts.front();
        RunStats stats;
        auto gen = engine.generate(cli_ids, max_tokens, cli_opts, false, stats);
        std::printf("prompt=%d generated=%d pp_s=%.4f decode_s=%.4f tok_s=%.2f wall_s=%.4f\nids:",
                    stats.prompt_tokens, stats.generated_tokens, stats.pp_s, stats.decode_s,
                    stats.tok_s, stats.wall_s);
        for (int32_t id : gen) std::printf(" %d", id);
        std::printf("\n");
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "FAIL " << e.what() << "\n";
        return 1;
    }
}
