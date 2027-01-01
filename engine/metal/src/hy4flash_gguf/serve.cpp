// engine/metal/src/hy4flash_gguf/serve.cpp - the hy4-flash engine path of `strata` on Metal: the resident request loop.
//
// `strata`'s family switch hands a hy_v4_flash model to strata::hy4_flash::run (include/strata/hy4flash_gguf/engine.hpp).
// On CUDA that lands in src/hy4flash_gguf/engine.cpp; here it lands on the native Metal engine beside this file.
//
// THE PROTOCOL IS NOT NEW. Its definition of record is include/strata/hy4flash_gguf/serve.hpp and its reader is
// `StrataEngine` in terminal/serve/server.py, so the grammar below is theirs:
//     out   READY <max_context>
//     in    GEN <max_new> [key=value ...] <id,id,...>
//     out   T <id>                           one a token, as it is produced
//     out   DONE <generated> <prompt_tokens> <prompt_ms> <decode_ms> <stop|length|nonfinite> <acc> <off> <reuse>
//     in    QUIT
//     out   ERR <message>
// The ids are the LAST field of a GEN line, so the keys are everything between it and max_new. An unknown key is
// ignored rather than refused: a server that sends one must not lose the request.
//
// READY does NOT advertise `stop`: honouring STOP inside a running request needs a reader that is not on the
// request's thread, and the server treats the capability as absent when the word is missing.
//
// SETUP ORDER IS LOAD-BEARING and is the same sequence main.cpp uses: open, load_dense, open_experts, the forward
// pass (its scratch), the MTP block, THEN plan_arena. The arena's size is decided from measured residency, so
// anything allocated after it overcommits by its own size. A prefill chunk also needs a slot floor in every expert
// size class, not only arena bytes.
//
// A request that produces a non-finite value ends with `nonfinite` and the process stays up: Forward distinguishes
// that from an engine failure, and the loop must not turn one into the other.
#include "strata/hy4flash_gguf/engine.hpp"

#include "dispatch.h"
#include "dfly.h"
#include "engine/sysmem.h"
#include "experts.h"
#include "forward.h"
#include "metal_convcache_3tier.h"
#include "metal_sampler.h"
#include "vis_bundle.h"
#include "vis_pos.h"
#include "vis_tower.h"
#include "model.h"
#include "mtp.h"
#include "mtl_rt.h"
#include "session_g3g4.h"
#include "strata/hy4flash_gguf/sampler.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <iostream>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace strata::hy4_flash {
namespace {

constexpr int32_t kContextMax = 1048576;   // SWA 30x528 ring buffers shrink 128K FP16 KV to 1.70 GiB
/// The trunk's `mrope_section`, [time, height, width] over the 32 rotary pairs.  The GGUF does NOT
/// carry `rope.dimension_sections` - only `rope.dimension_count = 64` - so this comes from the
/// authority's config.json, where it appears under both rope_parameters entries and must sum to
/// head_dim / 2 = 32.  The loader asserts that sum below rather than trusting the literal.
constexpr int kMropeSection[3] = {12, 10, 10};

constexpr int kPrefillChunkDefault = 4096;   ///< the Mac default; --prefill-chunk overrides it

/// X12: Read stdin on a dedicated background thread so STOP / QUIT can interrupt active prefill or decode!
class ServeLines {
public:
    static std::shared_ptr<ServeLines> start() {
        auto lines = std::make_shared<ServeLines>();
        std::thread([lines] { lines->read(); }).detach();
        return lines;
    }

    bool next(std::string& out) {
        std::unique_lock<std::mutex> lk(m_);
        cv_.wait(lk, [this] { return !q_.empty() || eof_; });
        if (q_.empty()) return false;
        out = std::move(q_.front());
        q_.pop_front();
        return true;
    }

    /// Non-blocking check for STOP or QUIT without consuming queued GEN/GENI requests.
    bool poll_control(std::string& out) {
        std::lock_guard<std::mutex> lk(m_);
        if (q_.empty()) return false;
        if (q_.front() != "STOP" && q_.front() != "QUIT") return false;
        out = std::move(q_.front());
        q_.pop_front();
        return true;
    }

    bool eof() const { return eof_.load(std::memory_order_relaxed); }

private:
    void read() {
        std::string line;
        while (std::getline(std::cin, line)) {
            while (!line.empty() && (line.back() == '\r' || line.back() == '\n')) line.pop_back();
            {
                std::lock_guard<std::mutex> lk(m_);
                q_.push_back(std::move(line));
            }
            cv_.notify_one();
        }
        eof_.store(true, std::memory_order_relaxed);
        cv_.notify_all();
    }

    std::mutex m_;
    std::condition_variable cv_;
    std::deque<std::string> q_;
    std::atomic<bool> eof_{false};
};

std::string lower_ascii(std::string s) {
    for (char& c : s) c = (char) std::tolower((unsigned char) c);
    return s;
}

const char* flag_value(int argc, char** argv, const char* flag, const char* alias = nullptr) {
    for (int i = 1; i + 1 < argc; ++i)
        if (std::strcmp(argv[i], flag) == 0 || (alias != nullptr && std::strcmp(argv[i], alias) == 0))
            return argv[i + 1];
    return nullptr;
}

bool has_flag(int argc, char** argv, const char* flag) {
    for (int i = 1; i < argc; ++i)
        if (std::strcmp(argv[i], flag) == 0) return true;
    return false;
}

struct Request {
    int max_new = 0;
    MetalSamplerConfig sampler;
    bool ignore_eos = false;
    bool preserve_reply = true;   ///< G3: preserve exact generated reply tokens across BPE re-tokenization
    bool cache_prompt = true;     ///< prefix / G4 KV reuse toggle per request
    std::vector<int32_t> ids;
    std::string bundle;           ///< a GENI line's picture file; empty for GEN
};

/// `GEN <max_new> [key=value ...] <id,id,...>`, or `GENI <max_new> [key=value ...] <file> <id,id,...>`;
/// `base` supplies what the line does not override.  The picture file is the field BEFORE the ids, which
/// is how terminal/serve/server.py writes it (`GENI {left}{keys}{pf} {embeddings}` then the ids).
bool parse_gen(const std::string& line, const MetalSamplerConfig& base, Request& out, std::string& err) {
    std::vector<std::string> f;
    for (size_t i = 0; i < line.size();) {
        while (i < line.size() && line[i] == ' ') ++i;
        const size_t s = i;
        while (i < line.size() && line[i] != ' ') ++i;
        if (i > s) f.emplace_back(line.substr(s, i - s));
    }
    if (f.size() < 3) { err = "GEN needs a token count and ids"; return false; }
    out = Request{};
    out.sampler = base;
    out.max_new = std::atoi(f[1].c_str());
    if (out.max_new < 1) { err = "GEN max_new must be at least 1"; return false; }
    const size_t keys_end = f[0] == "GENI" ? (f.size() >= 2 ? f.size() - 2 : 2) : f.size() - 1;
    for (size_t i = 2; i < keys_end; ++i) {
        const size_t eq = f[i].find('=');
        if (eq == std::string::npos) continue;
        const std::string k = f[i].substr(0, eq), v = f[i].substr(eq + 1);
        if (k == "temperature") out.sampler.temperature = (float) std::atof(v.c_str());
        else if (k == "top_p") out.sampler.top_p = (float) std::atof(v.c_str());
        else if (k == "top_k") out.sampler.top_k = std::atoi(v.c_str());
        else if (k == "min_p") out.sampler.min_p = (float) std::atof(v.c_str());
        else if (k == "repeat_penalty") out.sampler.repeat_penalty = (float) std::atof(v.c_str());
        else if (k == "repeat_last") out.sampler.repeat_last = std::atoi(v.c_str());
        else if (k == "presence_penalty") out.sampler.presence_penalty = (float) std::atof(v.c_str());
        else if (k == "frequency_penalty") out.sampler.frequency_penalty = (float) std::atof(v.c_str());
        else if (k == "seed") out.sampler.seed = std::strtoull(v.c_str(), nullptr, 10);
        else if (k == "ignore_eos") out.ignore_eos = v == "1";
        else if (k == "preserve_reply") out.preserve_reply = (v != "0");
        else if (k == "cache_prompt") out.cache_prompt = (v != "0");
    }
    if (f[0] == "GENI") {
        if (f.size() < 4) { err = "GENI needs a picture file and ids"; return false; }
        out.bundle = f[f.size() - 2];
        if (out.bundle.find('=') != std::string::npos) { err = "GENI has no picture file"; return false; }
    }
    const std::string& last = f.back();
    for (size_t i = 0; i < last.size();) {
        const size_t c = last.find(',', i);
        const std::string t = last.substr(i, c == std::string::npos ? std::string::npos : c - i);
        if (!t.empty()) out.ids.push_back((int32_t) std::strtol(t.c_str(), nullptr, 10));
        if (c == std::string::npos) break;
        i = c + 1;
    }
    if (out.ids.empty()) { err = "GEN had no ids"; return false; }
    if (out.sampler.top_p <= 0.0f) out.sampler.top_p = 1.0f;   // the server omits it rather than sending 0
    return true;
}

void say_err(const std::string& what) {
    std::printf("ERR %s\n", what.c_str());
    std::fflush(stdout);
}

// #11148 + G4 + C5 prefix helpers (SWA-ring-safe: stores G4 prefix keys where text tokens keep
// real IDs < vocab and picture positions hold synthetic content+grid+config hash IDs >= vocab).
int common_prefix_len(const std::vector<int32_t>& a, const std::vector<int32_t>& b) {
    const size_t n = std::min(a.size(), b.size());
    size_t i = 0;
    while (i < n && a[i] == b[i]) ++i;
    return (int) i;
}

bool swa_truncate_safe(int state_len, int target_len, uint32_t ring_len, int sliding_window) {
    if (target_len <= 0 || target_len > state_len) return false;
    if (ring_len == 0u || state_len <= (int) ring_len) return true;
    const int slack = (int) ring_len - sliding_window;
    return (state_len - target_len) <= slack;
}

bool keys_contain_image(const std::vector<int32_t>& keys, int prefix_len, int32_t vocab) {
    const int lim = std::min(prefix_len, (int) keys.size());
    for (int i = 0; i < lim; ++i)
        if (keys[(size_t) i] >= vocab) return true;
    return false;
}

bool residency_set_enabled() {
    static const bool on = [] {
        const char* e = std::getenv("STRATA_METAL_RESIDENCY_SET");
        return e != nullptr && *e != '\0' && std::atoi(e) != 0;
    }();
    return on;
}

}  // namespace

int run(int argc, char** argv) {
    // Before anything, and before a device exists: an environment that would change the arithmetic is refused
    // rather than honoured silently. The offline driver does the same; a second entry point that skipped it
    // would be a way in for exactly the switches this engine is frozen against.
    if (const std::string bad = strata::hy4_flash::rejected_env(); !bad.empty()) {
        std::fprintf(stderr, "strata hy4_flash: %s\n", bad.c_str());
        return 2;
    }
    const char* path = flag_value(argc, argv, "--native", "--model");
    if (path == nullptr) {
        std::fprintf(stderr, "strata hy4_flash: --native PATH names the model's first shard\n");
        return 2;
    }
    if (!has_flag(argc, argv, "--serve")) {
        // A refusal, not a half-run: the offline paths (token dumps, parity, snapshots) are strata_hy4_flash_metal's and
        // naming them is more use than running a different thing here.
        std::fprintf(stderr, "strata hy4_flash: this path serves requests; give --serve. For offline runs use "
                             "strata_hy4_flash_metal (--tokens, --greedy, --block-test, --save-prefill)\n");
        return 2;
    }
    const bool no_engram = has_flag(argc, argv, "--no-engram");
    const char* pack_flag = flag_value(argc, argv, "--pack");
    const std::string pack = pack_flag ? std::string(pack_flag) : std::string();
    int context = 4096;
    if (const char* v = flag_value(argc, argv, "--context")) context = std::atoi(v);
    if (context < 2 || context > kContextMax) {
        std::fprintf(stderr, "strata hy4_flash: --context %d is outside 2..%d\n", context, kContextMax);
        return 2;
    }

    // [F13] (#7376) Drafter selection (last-wins, case-insensitive):
    // DFly2.1 ON by default when --draft-model is provided or auto-discovered beside shard 1,
    // UNLESS --no-draft or --draft/--drafting off|none|0|false|no|disabled is passed (NEVER auto-discovers when off!).
    std::string draft_mode = "auto";
    bool explicit_draft_off = false;
    bool flag_mtp = false;
    for (int i = 1; i < argc; ++i) {
        const char* a = argv[i];
        if (std::strcmp(a, "--no-draft") == 0) {
            draft_mode = "off";
            explicit_draft_off = true;
            flag_mtp = false;
        } else if (std::strcmp(a, "--mtp") == 0) {
            draft_mode = "mtp";
            explicit_draft_off = false;
            flag_mtp = true;
        } else if ((std::strcmp(a, "--draft") == 0 || std::strcmp(a, "--drafting") == 0) && i + 1 < argc) {
            draft_mode = lower_ascii(argv[++i]);
            explicit_draft_off = (draft_mode == "off" || draft_mode == "none" || draft_mode == "0" ||
                                  draft_mode == "false" || draft_mode == "no" || draft_mode == "disabled");
            if (explicit_draft_off) flag_mtp = false;
        } else if (std::strncmp(a, "--draft=", 8) == 0) {
            draft_mode = lower_ascii(a + 8);
            explicit_draft_off = (draft_mode == "off" || draft_mode == "none" || draft_mode == "0" ||
                                  draft_mode == "false" || draft_mode == "no" || draft_mode == "disabled");
            if (explicit_draft_off) flag_mtp = false;
        } else if (std::strncmp(a, "--drafting=", 11) == 0) {
            draft_mode = lower_ascii(a + 11);
            explicit_draft_off = (draft_mode == "off" || draft_mode == "none" || draft_mode == "0" ||
                                  draft_mode == "false" || draft_mode == "no" || draft_mode == "disabled");
            if (explicit_draft_off) flag_mtp = false;
        }
    }
    const bool draft_is_off = explicit_draft_off;
    const bool draft_is_dfly = (draft_mode == "dfly" || draft_mode == "dfly2" ||
                                draft_mode == "dfly21" || draft_mode == "dfly2.1" ||
                                draft_mode == "on" || draft_mode == "1" || draft_mode == "true" ||
                                draft_mode == "yes");
    const bool draft_is_mtp = (draft_mode == "mtp");
    if (!draft_is_off && !draft_is_dfly && !draft_is_mtp && draft_mode != "auto") {
        std::fprintf(stderr,
                     "strata hy4_flash: --draft %s: expected auto, dfly, dfly2, dfly21, dfly2.1, mtp, off, or none\n",
                     draft_mode.c_str());
        return 2;
    }
    const char* draft_model_flag = flag_value(argc, argv, "--draft-model");
    std::string dfly_path;
    if (!draft_is_off && !draft_is_mtp && !flag_mtp) {
        if (draft_model_flag != nullptr) dfly_path = draft_model_flag;
        else if (draft_mode == "auto" || draft_is_dfly)
            dfly_path = strata::hy4_flash::auto_discover_dfly21(path);
    }
    const bool want_dfly = !dfly_path.empty() && !draft_is_off && !draft_is_mtp && !flag_mtp;
    const bool want_mtp = !want_dfly && !draft_is_off && (flag_mtp || draft_is_mtp);

    int draft_k = want_dfly ? 5 : (want_mtp ? 2 : 0);
    if (const char* v = flag_value(argc, argv, "--draft-tokens", "--draft-max")) draft_k = std::atoi(v);
    if (draft_is_off) draft_k = 0;
    if (draft_k < 0 || draft_k >= strata::hy4_flash::Forward::kMaxWindow) {
        std::fprintf(stderr, "strata hy4_flash: --draft-tokens %d is outside 0..%d\n", draft_k,
                     strata::hy4_flash::Forward::kMaxWindow - 1);
        return 2;
    }
    int chunk = kPrefillChunkDefault;
    if (const char* v = flag_value(argc, argv, "--prefill-chunk")) chunk = std::atoi(v);
    if (chunk < 1 || chunk > kContextMax) {
        std::fprintf(stderr, "strata hy4_flash: --prefill-chunk %d is outside 1..%d\n", chunk, kContextMax);
        return 2;
    }
    double vram_reserve_mib = -1.0;
    if (const char* v = flag_value(argc, argv, "--vram-reserve-mib")) vram_reserve_mib = std::atof(v);
    // --kv-resident is accepted and cleanly ignored on Apple Silicon unified memory (KV already lives in UMA).
    if (const char* kvr = flag_value(argc, argv, "--kv-resident")) {
        std::fprintf(stderr, "  kv resident    --kv-resident %s accepted (unified memory: full KV already resident)\n", kvr);
    }
    // [X12] Explicit stderr diagnostics for flags that differ on Metal instead of silent ignore.
    if (const char* kvf = flag_value(argc, argv, "--kv", "--kv-type")) {
        const std::string kvs = lower_ascii(kvf);
        if (kvs != "fp16" && kvs != "f16" && kvs != "auto") {
            std::fprintf(stderr,
                         "strata hy4_flash: warning: --kv %s requested, but Metal Hy4.1-Flash uses FP16 MLA KV cache "
                         "(SWA ring buffers cap 128K KV to 1.70 GiB); continuing with FP16 KV\n",
                         kvf);
        }
    }
    if (const char* parf = flag_value(argc, argv, "--parallel")) {
        const int par_n = std::atoi(parf);
        if (par_n > 1) {
            std::fprintf(stderr,
                         "strata hy4_flash: warning: --parallel %d requested, but Metal Hy4.1-Flash executes 1 active "
                         "request slot at a time (queued requests serialize safely); continuing with parallel=1\n",
                         par_n);
        }
    }

    // #11148 + C5 3-Tier Session Offload (UMA <-> Host RAM <-> NVMe SSD, default ON)
    const bool prefix_cache_on = !has_flag(argc, argv, "--no-prefix-cache");
    int conv_cache_slots = 4;
    if (const char* v = flag_value(argc, argv, "--conversation-cache-slots", "--max-ckpts"))
        conv_cache_slots = std::max(0, std::atoi(v));
    int conv_cache_min_tokens = 64;
    if (const char* v = flag_value(argc, argv, "--conversation-cache-min-tokens"))
        conv_cache_min_tokens = std::max(1, std::atoi(v));
    double conv_cache_mib = 2048.0;
    if (const char* v = flag_value(argc, argv, "--conversation-cache-mib"))
        conv_cache_mib = std::max(0.0, std::atof(v));
    std::string session_cache_dir;
    if (const char* v = flag_value(argc, argv, "--session-cache-dir")) session_cache_dir = v;
    double session_cache_max_gib = 32.0;
    if (const char* v = flag_value(argc, argv, "--session-cache-max-gib"))
        session_cache_max_gib = std::max(0.0, std::atof(v));
    int session_cache_slots = 64;
    if (const char* v = flag_value(argc, argv, "--session-cache-slots"))
        session_cache_slots = std::max(0, std::atoi(v));
    const double phys_bytes = metal_engine::sys_phys();
    const size_t conv_cache_budget =
        (size_t) std::min(conv_cache_mib * 1024.0 * 1024.0, std::max(0.0, phys_bytes * 0.15));

    // Vision mode: auto (GPU on Apple UMA >= 24 GB, CPU on < 24 GB), explicit --vision-mode cpu|gpu.
    std::string vision_mode = "auto";
    if (const char* vm = flag_value(argc, argv, "--vision-mode")) vision_mode = vm;
    if (vision_mode != "auto" && vision_mode != "gpu" && vision_mode != "cpu") {
        std::fprintf(stderr, "strata hy4_flash: --vision-mode %s is not auto|gpu|cpu\n", vision_mode.c_str());
        return 2;
    }
    const bool vision_use_gpu = (vision_mode == "gpu") || (vision_mode == "auto" && phys_bytes >= 24.0 * 1e9);
    const char* expert_mask_path = flag_value(argc, argv, "--expert-mask");
    const char* expert_stats_out = flag_value(argc, argv, "--expert-stats-out");
    strata::hy4_flash::ExpertMask exp_mask;

    SamplerConfig base_raw;
    {
        std::string err;
        if (!sampler_config_from_args(argc, argv, base_raw, err)) {
            std::fprintf(stderr, "strata hy4_flash: %s\n", err.c_str());
            return 2;
        }
    }
    MetalSamplerConfig base = MetalSamplerConfig::from_base(base_raw);
    if (const char* v = flag_value(argc, argv, "--min-p")) base.min_p = (float) std::atof(v);
    if (const char* v = flag_value(argc, argv, "--presence-penalty")) base.presence_penalty = (float) std::atof(v);
    if (const char* v = flag_value(argc, argv, "--frequency-penalty")) base.frequency_penalty = (float) std::atof(v);

    // Keep token_embd resident when DFly2.1 is active on >= 48 GB Macs so all k logit-correction slots execute
    // in a single Metal command buffer via GPU gather (eliminating k-1 host syncs & disk preads per step).
    if (want_dfly && phys_bytes >= 48.0 * 1e9 && std::getenv("HY4_FLASH_EMBD_RESIDENT") == nullptr) {
        ::setenv("HY4_FLASH_EMBD_RESIDENT", "1", 0);
    }

    mtl::Context cx;
    cx.lock_safe_math();
    strata::hy4_flash::Model m;
    const std::string engram_path =
        (!no_engram && flag_value(argc, argv, "--engram")) ? flag_value(argc, argv, "--engram") : "";
    if (const std::string err = strata::hy4_flash::open(m, path, context, want_mtp, engram_path, no_engram);
        !err.empty()) {
        std::fprintf(stderr, "strata hy4_flash: %s: %s\n", path, err.c_str());
        return 2;
    }
    // A chunk that ends inside an indexer kpool group leaves that group to be pooled by the next chunk.
    if (chunk % m.geo.idx_kpool != 0) {
        std::fprintf(stderr, "strata hy4_flash: --prefill-chunk %d is not a multiple of the indexer's kpool (%d)\n",
                     chunk, m.geo.idx_kpool);
        return 2;
    }
    std::fprintf(stderr, "strata hy4_flash: %s\n%s\n", path, strata::hy4_flash::describe(m).c_str());
    if (const std::string err = strata::hy4_flash::load_dense(m, cx); !err.empty()) {
        std::fprintf(stderr, "strata hy4_flash: %s\n", err.c_str());
        return 2;
    }
    if (const std::string err = strata::hy4_flash::open_experts(m); !err.empty()) {
        std::fprintf(stderr, "strata hy4_flash: %s\n", err.c_str());
        return 2;
    }
    strata::hy4_flash::Forward fw;
    strata::hy4_flash::Mtp mtp;
    strata::hy4_flash::Dfly21 dfly;
    // [X10] Clean Metal OOM recovery: automatically halve --prefill-chunk on OOM before failing with an actionable ERR.
    {
        std::string fw_err;
        int active_chunk = chunk;
        while (true) {
            fw_err = fw.open(m, cx, pack, strata::hy4_flash::Prefill::from_env(active_chunk));
            if (fw_err.empty()) break;
            if (strata::hy4_flash::Forward::is_oom(fw_err) && active_chunk > m.geo.idx_kpool && active_chunk >= 1024) {
                const int next_chunk = std::max(m.geo.idx_kpool, (active_chunk / 2 / m.geo.idx_kpool) * m.geo.idx_kpool);
                if (next_chunk > 0 && next_chunk < active_chunk) {
                    std::fprintf(stderr, "strata hy4_flash: %s — retrying with smaller --prefill-chunk %d\n",
                                 fw_err.c_str(), next_chunk);
                    active_chunk = next_chunk;
                    continue;
                }
            }
            break;
        }
        if (!fw_err.empty()) {
            if (strata::hy4_flash::Forward::is_oom(fw_err)) {
                say_err(fw_err + " (try lowering --context or --prefill-chunk)");
            }
            std::fprintf(stderr, "strata hy4_flash: the forward pass could not start: %s\n", fw_err.c_str());
            return 2;
        }
        chunk = active_chunk;
    }
    if (expert_mask_path != nullptr) {
        std::string merr;
        const int32_t n_ord = m.geo.n_expert_ordinals() - m.geo.n_mtp_blocks;
        if (!exp_mask.load_file(expert_mask_path, n_ord, m.geo.n_experts, m.geo.top_k, merr)) {
            std::fprintf(stderr, "strata hy4_flash: --expert-mask %s: %s\n", expert_mask_path, merr.c_str());
            return 2;
        }
        if (exp_mask.active()) {
            if (const std::string err = fw.set_expert_mask(exp_mask); !err.empty()) {
                std::fprintf(stderr, "strata hy4_flash: --expert-mask: %s\n", err.c_str());
                return 2;
            }
        }
        std::fprintf(stderr, "  expert mask    %s (%lld/%lld pruned, %lld/%lld active)\n", expert_mask_path,
                     (long long) exp_mask.masked_count(), (long long) exp_mask.total_experts(),
                     (long long) exp_mask.active_count(), (long long) exp_mask.total_experts());
    }
    if (expert_stats_out != nullptr) {
        fw.enable_expert_stats(true);
        std::fprintf(stderr, "  expert stats   recording to %s\n", expert_stats_out);
    }
    std::fprintf(stderr, "  kv cache       %.2f GiB (context %d, SWA ring %u)\n",
                 (double) fw.kv_cache_bytes() / (1024.0 * 1024.0 * 1024.0), context, fw.swa_ring_len());
    if (want_mtp)
        if (const std::string err = mtp.open(m, cx, fw.library()); !err.empty()) {
            std::fprintf(stderr, "strata hy4_flash: the MTP block could not start: %s\n", err.c_str());
            return 2;
        }
    if (want_dfly) {
        if (const std::string err = dfly.open(m, fw, cx, dfly_path); !err.empty()) {
            std::fprintf(stderr, "strata hy4_flash: DFly2.1 (%s) could not start: %s (falling back to target-only)\n",
                         dfly_path.c_str(), err.c_str());
        } else {
            std::fprintf(stderr, "  %s\n", dfly.describe().c_str());
        }
    }
    if (m.resident_uma) {
        std::fprintf(stderr,
                     "  expert supply  zero-copy ResidentUmaArena (%.2f GiB, %zu chunk(s), 0 arena copy)\n",
                     (double) m.uma_arena.mapped_bytes() / (double) (1ull << 30), m.uma_arena.n_chunks());
    } else {
        const int min_slots = 2 * m.stream.n_experts() + 64;
        const strata::hy4_flash::ArenaPlan plan = strata::hy4_flash::plan_arena(m, cx, vram_reserve_mib, min_slots);
        std::fprintf(stderr, "  %s\n", strata::hy4_flash::arena_line(plan).c_str());
        const std::string profile = pack.empty() ? std::string() : (pack + "/expert-profile.bin");
        if (const std::string err = strata::hy4_flash::make_arena(m, cx, plan, profile, min_slots); !err.empty()) {
            std::fprintf(stderr, "strata hy4_flash: %s\n", err.c_str());
            return 2;
        }
        for (int c = 0; c < m.stream.n_classes(); ++c)
            if (m.stream.class_slots(c) < 2 * m.stream.n_experts()) {
                std::fprintf(stderr, "strata hy4_flash: prefill needs %d slots in every expert size class and class %d "
                                     "has %d; raise STRATA_METAL_ARENA_GB\n",
                             2 * m.stream.n_experts(), c, m.stream.class_slots(c));
                return 2;
            }
        if (const std::string err = fw.attach_prefill(); !err.empty()) {
            std::fprintf(stderr, "strata hy4_flash: %s\n", err.c_str());
            return 2;
        }
    }

    // --vision-shard: cleanly guarded off when not provided (0 memory overhead).
    strata::hy4_flash::VisionShard vshard;
    strata::hy4_flash::VisionTower tower;
    if (const char* vs = flag_value(argc, argv, "--vision-shard")) {
        if (const std::string err =
                strata::hy4_flash::open_vision(vshard, cx, vs, path, m.geo.hidden_dim, vision_use_gpu);
            !err.empty()) {
            std::fprintf(stderr, "strata hy4_flash: --vision-shard %s: %s\n", vs, err.c_str());
            return 2;
        }
        if (const std::string err = tower.open(cx, vshard, fw.library()); !err.empty()) {
            std::fprintf(stderr, "strata hy4_flash: the vision tower could not start: %s\n", err.c_str());
            return 2;
        }
        std::fprintf(stderr, "  %s [%s]\n", strata::hy4_flash::describe_vision(vshard).c_str(),
                     vision_use_gpu ? "GPU" : "CPU 0-VRAM");
    }

    if (const char* vs = flag_value(argc, argv, "--vision-shard"); vs != nullptr) {
        const int sum = kMropeSection[0] + kMropeSection[1] + kMropeSection[2];
        if (sum * 2 != m.geo.rope_dim) {
            std::fprintf(stderr, "strata hy4_flash: mrope_section %d+%d+%d sums to %d, but this trunk's rotary "
                                 "width is %d and the authority requires the sum to be half of it\n",
                         kMropeSection[0], kMropeSection[1], kMropeSection[2], sum, m.geo.rope_dim);
            return 2;
        }
    }

    std::vector<int32_t> stop_ids = m.geo.stop_tokens;
    if (has_flag(argc, argv, "--ignore-eos")) stop_ids.clear();
    const int64_t vocab = fw.vocab();

    // G3: load lightweight token_id -> decoded byte piece table from trunk shard 1 for exact reply-token preservation.
    VocabTable g3_vocab;
    ReplyTokenLedger reply_ledger;
    const bool g3_env_on = exact_reply_tokens_env_on();
    if (g3_env_on && g3_vocab.load_from_gguf(path)) {
        std::fprintf(stderr, "  g3 exact reply ready (%d vocab pieces)\n", g3_vocab.size());
    }

    // A1.4: Opt-in macOS 15+ MTLResidencySet attached to command queue (default ON; A/B via STRATA_METAL_RESIDENCY_SET=0)
    if (residency_set_enabled()) {
        cx.enable_residency_set();
    }

    // C5 + X3 + X11: 3-tier UMA <-> Host RAM <-> NVMe SSD session cache + fast ~18 MB SWA-ring turn checkpoints
    // + persisted vision image spans + async background session write!
    struct FastSwaEntry {
        strata::hy4_flash::Forward::SwaRingCheckpoint ckpt;
        std::vector<SessionImageSpan> image_spans;
        int ring_hi = 0;  // #12174: monotonic physical SWA ring high-water mark when checkpoint was captured
    };
    constexpr size_t kMaxSwaRingCkpts = 8;
    std::vector<FastSwaEntry> swa_ckpts;
    std::vector<int32_t> live_keys;
    std::vector<SessionImageSpan> live_image_spans;
    bool live_valid = false;
    int live_ring_hi = 0;
    int32_t live_mrope_delta = 0;
    MetalConvCache3Tier conv_cache;
    if (prefix_cache_on && !want_mtp) {
        conv_cache.init(path, fw.swa_ring_len(), m.geo.sliding_window, m.geo.trunk_blocks, m.geo.hidden_dim,
                        m.geo.kv_lora_rank, m.geo.idx_key_dim, session_cache_dir, session_cache_max_gib,
                        session_cache_slots, conv_cache_budget, conv_cache_slots, conv_cache_min_tokens,
                        SessionDiskStore::kDefaultMinFreeBytes, fw.idxc_cols());
        std::fprintf(stderr, "  %s\n", conv_cache.telemetry_info_line().c_str());
    }
    auto save_swa_ckpt = [&](const std::vector<int32_t>& keys, const std::vector<SessionImageSpan>& spans,
                             int32_t mdelta) {
        if (!prefix_cache_on || want_mtp || (int) keys.size() < conv_cache_min_tokens) return;
        FastSwaEntry entry;
        if (!fw.checkpoint_save_swa_ring(entry.ckpt, (int32_t) keys.size())) return;
        entry.ckpt.keys = keys;
        entry.ckpt.mrope_delta = mdelta;
        entry.ring_hi = std::max(live_ring_hi, (int) keys.size());
        for (const auto& sp : spans) {
            if (sp.start + sp.rows <= entry.ckpt.used) entry.image_spans.push_back(sp);
        }
        // Replace existing entry of same length+keys if present, else append bounded LRU.
        for (auto it = swa_ckpts.begin(); it != swa_ckpts.end(); ++it) {
            if (it->ckpt.used == entry.ckpt.used && it->ckpt.keys == entry.ckpt.keys) {
                swa_ckpts.erase(it);
                break;
            }
        }
        while (swa_ckpts.size() >= kMaxSwaRingCkpts) swa_ckpts.erase(swa_ckpts.begin());
        swa_ckpts.push_back(std::move(entry));
    };
    auto save_ckpt_async = [&](const std::vector<int32_t>& keys, const std::vector<SessionImageSpan>& spans,
                               int32_t mdelta) {
        if (!conv_cache.on || want_mtp) return;
        conv_cache.park_async(fw, keys, /*protect_id=*/0, spans, {}, mdelta);
    };

    fw.print_active_features(dfly.ready() ? dfly.rv_candidates() : 0);
    // [X11] Emit HY-01 d capability INFO line BEFORE READY so server.py reports vision/drafter/features accurately!
    const char* active_drafter = dfly.ready() ? "dfly2.1" : (want_mtp ? "mtp" : "off");
    std::printf("INFO engine=strata-hy4-metal arch=hy4flash backend=metal layers=%d vocab=%lld chunk=%d "
                "drafter=%s images=%d vision_mode=%s resident_uma=%d "
                "hy4_flash_raw_completion=1 hy4_flash_exact_reply=1 hy4_flash_image_prefix_reuse=1\n",
                m.geo.trunk_blocks, (long long) vocab, chunk, active_drafter,
                vshard.loaded() ? 1 : 0, vision_use_gpu ? "gpu" : "cpu", m.resident_uma ? 1 : 0);
    // [X12] Background stdin reader enables mid-request STOP cancellation (`READY <ctx> stop`).
    auto lines = ServeLines::start();
    std::printf("READY %d stop\n", context);
    std::fflush(stdout);

    auto flush_stats_out = [&]() {
        conv_cache.flush_async();
        if (expert_stats_out != nullptr && fw.expert_stats_enabled()) {
            std::string serr;
            if (!fw.expert_stats().dump_to_path(expert_stats_out, serr)) {
                std::fprintf(stderr, "strata hy4_flash: failed writing --expert-stats-out %s: %s\n",
                             expert_stats_out, serr.c_str());
            } else {
                std::fprintf(stderr, "strata hy4_flash: wrote expert stats to %s (pf_tok=%llu dec_tok=%llu)\n",
                             expert_stats_out,
                             (unsigned long long) fw.expert_stats().phase(strata::hy4_flash::StatsPhase::Prefill).tokens,
                             (unsigned long long) fw.expert_stats().phase(strata::hy4_flash::StatsPhase::Decode).tokens);
            }
        }
    };

    uint64_t total_plain_nosort = 0;
    bool pending_quit = false;
    std::string line;
    while (!pending_quit) {
        if (!lines->next(line)) {
            flush_stats_out();
            return 0;
        }
        if (line.empty()) continue;
        if (line == "QUIT") {
            flush_stats_out();
            return 0;
        }
        if (line == "STOP") continue;   // idle STOP between requests is a harmless no-op
        if (line == "STATS_RESET") {
            fw.enable_expert_stats(true);
            fw.reset_expert_stats();
            std::printf("OK\n");
            std::fflush(stdout);
            continue;
        }
        if (line.rfind("STATS_DUMP ", 0) == 0) {
            const std::string spath = line.substr(11);
            std::string serr;
            if (!fw.expert_stats().dump_to_path(spath, serr)) say_err("STATS_DUMP: " + serr);
            else {
                std::printf("OK\n");
                std::fflush(stdout);
            }
            continue;
        }
        if (line.rfind("GEN ", 0) != 0 && line.rfind("GENI ", 0) != 0) {
            say_err("this engine serves GEN, GENI, STATS_RESET, STATS_DUMP and QUIT only (got: " + line.substr(0, 64) + ")");
            continue;
        }
        Request rq;
        std::string err;
        if (!parse_gen(line, base, rq, err)) { say_err(err); continue; }
        bool out_of_range = false;
        for (const int32_t id : rq.ids) out_of_range = out_of_range || id < 0 || id >= vocab;
        if (out_of_range) { say_err("token outside vocabulary"); continue; }

        std::vector<int32_t> seq = rq.ids;
        std::vector<strata::hy4_flash::BundlePicture> pics;
        std::vector<std::pair<int32_t, int32_t>> grids;
        std::vector<strata::hy4_flash::ImageSpan> isp;
        std::vector<uint64_t> img_hashes;
        std::vector<int32_t> key_ids;
        const bool has_images = !rq.bundle.empty();

        // ---- G4 step 1: read & hash pictures BEFORE prefix lookup (no ViT encode yet) ---------------
        if (has_images) {
            if (!vshard.loaded()) { say_err("this engine was started without --vision-shard"); continue; }
            if (const std::string e = strata::hy4_flash::read_bundle(pics, rq.bundle, seq.data(),
                                                                     (int64_t) seq.size(), vshard.geo);
                !e.empty()) {
                say_err(e);
                continue;
            }
            img_hashes.reserve(pics.size());
            grids.reserve(pics.size());
            for (const auto& p : pics) {
                img_hashes.push_back(hash_bundle_picture(p, vshard.geo));
                grids.emplace_back(p.h / vshard.geo.patch, p.w / vshard.geo.patch);
            }
            if (const std::string e = strata::hy4_flash::build_image_spans(isp, seq.data(), (int64_t) seq.size(),
                                                                           vshard.geo.image_token, grids,
                                                                           vshard.geo.merge);
                !e.empty()) {
                say_err(e);
                continue;
            }
            std::string kerr;
            if (!build_vision_prefix_keys(seq, isp, img_hashes, (int32_t) vocab, key_ids, kerr)) {
                say_err(kerr);
                continue;
            }
        } else {
            key_ids = seq;
        }

        // ---- G3: canonicalize re-tokenized assistant replies BEFORE prefix matching -----------------
        if (g3_env_on && rq.preserve_reply && g3_vocab.ready()) {
            int replaced_toks = 0;
            const size_t max_prompt = context > 1 ? (size_t) (context - 1) : 0u;
            const int splices = reply_ledger.canonicalize(seq, key_ids, g3_vocab, (int32_t) vocab, &replaced_toks, max_prompt);
            if (splices > 0) {
                std::fprintf(stderr, "strata hy4_flash: [g3] preserved exact reply tokens (%d span(s), %d re-tokenized tokens canonicalized)\n",
                             splices, replaced_toks);
                if (has_images) {
                    // Re-locate image spans in case an earlier reply splice shifted a subsequent picture's start index.
                    if (const std::string e = strata::hy4_flash::build_image_spans(
                            isp, seq.data(), (int64_t) seq.size(), vshard.geo.image_token, grids, vshard.geo.merge);
                        !e.empty()) {
                        say_err(e);
                        continue;
                    }
                    for (size_t k = 0; k < pics.size() && k < isp.size(); ++k) pics[k].start = isp[k].start;
                    std::string kerr;
                    if (!build_vision_prefix_keys(seq, isp, img_hashes, (int32_t) vocab, key_ids, kerr)) {
                        say_err(kerr);
                        continue;
                    }
                }
            }
        }

        if ((int) seq.size() >= context) {
            say_err("the prompt needs " + std::to_string(seq.size()) + " of " + std::to_string(context) +
                    " context positions");
            continue;
        }
        const int max_room_after_canon = context - (int) seq.size();
        if (rq.max_new > max_room_after_canon) {
            std::fprintf(stderr,
                         "strata hy4_flash: [g3] clamped max_new %d -> %d after canonicalize (prompt=%zu ctx=%d)\n",
                         rq.max_new, max_room_after_canon, seq.size(), context);
            rq.max_new = max_room_after_canon;
        }

        // Build prompt SessionImageSpan descriptors for G4 / X11 vision persistence across RAM & SSD tiers.
        std::vector<SessionImageSpan> p_spans;
        p_spans.reserve(isp.size());
        for (size_t i = 0; i < isp.size(); ++i) {
            const uint64_t ih = i < img_hashes.size() ? img_hashes[i] : 0ull;
            p_spans.push_back(SessionImageSpan{(int32_t) isp[i].start, (int32_t) isp[i].count, ih});
        }

        // ---- #11148 + G4 + X3 + C5 prefix-cache lookup:
        //      Tier-1 live UMA -> Tier-1.5 fast ~18 MB SWA-ring checkpoint (~2 ms!) -> Tier-2 RAM -> Tier-3 NVMe SSD
        int reuse = 0;
        int32_t reused_mrope_delta = 0;
        std::vector<SessionImageSpan> reused_image_spans;
        bool restored_from_tier = false;
        const bool can_reuse = prefix_cache_on && rq.cache_prompt && !want_mtp && seq.size() >= 2;
        if (can_reuse) {
            const uint32_t ring = fw.swa_ring_len();
            const int win = m.geo.sliding_window;
            int live_len = 0;
            if (live_valid && !live_keys.empty()) {
                const int raw_lcp = std::min(common_prefix_len(live_keys, key_ids), (int) seq.size() - 1);
                const int img_safe = has_images ? image_safe_prefix_spans(raw_lcp, live_image_spans, p_spans) : raw_lcp;
                const int lcp = clamp_prefix_for_images(img_safe, isp, (int) seq.size());
                // #12174: Check against monotonic physical ring high-water mark so consecutive rewinds
                // never reuse physical slots overwritten by an earlier longer turn.
                const int eff_ring_hi = std::max(live_ring_hi, (int) live_keys.size());
                if (lcp > 0 && swa_truncate_safe(eff_ring_hi, lcp, ring, win)) {
                    live_len = lcp;
                }
            }

            // [X3] Fast ~18.25 MB SWA-ring checkpoint match against live UMA sparse KV + indexer cache!
            int best_swa_idx = -1;
            int best_swa_len = live_len;
            if (live_valid && !live_keys.empty()) {
                for (int ci = (int) swa_ckpts.size() - 1; ci >= 0; --ci) {
                    const auto& c = swa_ckpts[(size_t) ci];
                    // Valid ONLY while live UMA sparse KV [0..c.used) has never been overwritten!
                    if (c.ckpt.used <= 0 || c.ckpt.used > (int) live_keys.size()) continue;
                    if (common_prefix_len(live_keys, c.ckpt.keys) < c.ckpt.used) continue;
                    const int raw_lcp = std::min(common_prefix_len(c.ckpt.keys, key_ids), (int) seq.size() - 1);
                    const int img_safe = has_images ? image_safe_prefix_spans(raw_lcp, c.image_spans, p_spans) : raw_lcp;
                    const int lcp = clamp_prefix_for_images(img_safe, isp, (int) seq.size());
                    const int ck_ring_hi = std::max(c.ring_hi, c.ckpt.used);
                    if (lcp > best_swa_len && swa_truncate_safe(ck_ring_hi, lcp, ring, win)) {
                        best_swa_len = lcp;
                        best_swa_idx = ci;
                    }
                }
            }

            const int local_best = std::max(live_len, best_swa_len);
            MetalConvCache3Tier::Pick tier_pick;
            if (conv_cache.on) {
                tier_pick = conv_cache.find_best(key_ids, p_spans, local_best);
                if (tier_pick.valid()) {
                    const int clamped = clamp_prefix_for_images(
                        std::min(tier_pick.matched_tokens, (int) seq.size() - 1), isp, (int) seq.size());
                    if (clamped <= local_best || clamped < conv_cache_min_tokens) tier_pick = {};
                    else tier_pick.matched_tokens = clamped;
                }
            }

            if (tier_pick.valid()) {
                int32_t restored_mdelta = 0;
                std::vector<SessionImageSpan> restored_spans;
                if (conv_cache.restore(fw, tier_pick, nullptr, &restored_mdelta, &restored_spans)) {
                    reuse = tier_pick.matched_tokens;
                    reused_mrope_delta = restored_mdelta;
                    reused_image_spans = std::move(restored_spans);
                    restored_from_tier = true;
                }
            } else if (best_swa_idx >= 0) {
                const auto& c = swa_ckpts[(size_t) best_swa_idx];
                if (fw.checkpoint_restore_swa_ring(c.ckpt)) {
                    if (best_swa_len < c.ckpt.used) fw.rollback_swa(best_swa_len);
                    reuse = best_swa_len;
                    live_ring_hi = std::max(c.ring_hi, c.ckpt.used);
                    reused_mrope_delta = c.ckpt.mrope_delta;
                    reused_image_spans = c.image_spans;
                }
            } else if (live_len > 0) {
                fw.rollback_swa(live_len);
                reuse = live_len;
                reused_mrope_delta = live_mrope_delta;
                reused_image_spans = live_image_spans;
            }
        }
        if (reuse == 0) {
            fw.reset();
            if (want_mtp) mtp.reset();
            swa_ckpts.clear();
            live_ring_hi = 0;
            reused_mrope_delta = 0;
            reused_image_spans.clear();
        } else if (restored_from_tier) {
            // Live UMA sparse KV was replaced from Tier-2/3 -> drop stale SWA checkpoints from prior conversation.
            swa_ckpts.clear();
            live_ring_hi = reuse;
        } else {
            // Keep only SWA checkpoints wholly contained in the untouched [0..reuse) prefix!
            swa_ckpts.erase(
                std::remove_if(swa_ckpts.begin(), swa_ckpts.end(), [&](const FastSwaEntry& e) {
                    return e.ckpt.used > reuse || common_prefix_len(e.ckpt.keys, key_ids) < e.ckpt.used;
                }),
                swa_ckpts.end());
        }
        live_valid = false;

        // Track active image spans for this request (persisted into SWA ckpts and async Tier-2/3 saves).
        std::vector<SessionImageSpan> active_image_spans;
        if (has_images) {
            active_image_spans = p_spans;
        } else if (reuse > 0 && !reused_image_spans.empty()) {
            for (const auto& sp : reused_image_spans) {
                if (sp.start + sp.rows <= reuse) active_image_spans.push_back(sp);
            }
        }

        // ---- G4 step 2: encode ONLY uncached pictures (0 ms ViT when reused), always set 3D M-RoPE --
        std::vector<float> rows;
        std::vector<strata::hy4_flash::Forward::ImageSpanRows> spans;
        std::vector<int32_t> axes;
        int32_t mrope_delta = 0;
        if (has_images) {
            const int32_t od = vshard.geo.out_hidden;
            std::string why;
            int64_t total_uncached_rows = 0;
            int encoded_pics = 0;
            for (const auto& p : pics) {
                if (p.start + p.count > (int64_t) reuse) total_uncached_rows += p.count;
            }
            rows.resize((size_t) total_uncached_rows * (size_t) od);
            int64_t at = 0;
            const double t_enc = mtl::now_s();
            for (const auto& p : pics) {
                if (p.start + p.count <= (int64_t) reuse) continue;   // G4: already in reused KV prefix!
                std::vector<float> one;
                if (const std::string e = tower.encode(cx, vshard, p.rgb.data(), p.h, p.w, one); !e.empty()) {
                    why = e;
                    break;
                }
                if ((int64_t) one.size() != p.count * (int64_t) od) {
                    why = "the tower returned " + std::to_string(one.size() / (size_t) od) +
                          " rows where the prompt holds " + std::to_string(p.count);
                    break;
                }
                std::memcpy(rows.data() + (size_t) at * (size_t) od, one.data(), one.size() * sizeof(float));
                spans.push_back({p.start, p.count, nullptr});
                at += p.count;
                ++encoded_pics;
            }
            if (!why.empty()) { say_err(why); continue; }
            at = 0;
            for (size_t i = 0; i < spans.size(); ++i) {
                spans[i].rows = rows.data() + (size_t) at * (size_t) od;
                at += spans[i].count;
            }
            if (const std::string e = strata::hy4_flash::build_mrope_positions(axes, (int64_t) seq.size(), isp,
                                                                               vshard.geo.merge);
                !e.empty()) {
                say_err(e);
                continue;
            }
            mrope_delta = (int32_t) ((int64_t) axes[(size_t) seq.size() - 1] + 1 - (int64_t) seq.size());
            fw.set_image_prompt(&spans, axes.data(), (int64_t) seq.size(), mrope_delta,
                                3 * kMropeSection[1], 3 * kMropeSection[2]);
            if (encoded_pics == 0) {
                std::fprintf(stderr, "HY4_FLASH_VISION G4 reused all %d picture(s) from KV prefix (reuse=%d mrope_delta=%d encode_s=0.000)\n",
                             (int) pics.size(), reuse, (int) mrope_delta);
            } else {
                std::fprintf(stderr, "HY4_FLASH_VISION encoded pictures=%d/%d rows=%lld cached=%d encode_s=%.3f mode=%s\n",
                             encoded_pics, (int) pics.size(), (long long) total_uncached_rows,
                             (int) pics.size() - encoded_pics, mtl::now_s() - t_enc,
                             vision_use_gpu ? "gpu" : "cpu");
            }
        } else if (reuse > 0 && reused_mrope_delta != 0 && keys_contain_image(key_ids, reuse, (int32_t) vocab)) {
            // C3: Follow-up text-only turn reusing an earlier image turn's KV prefix keeps mrope_delta alive!
            mrope_delta = reused_mrope_delta;
            fw.set_image_prompt(nullptr, nullptr, 0, mrope_delta, 3 * kMropeSection[1], 3 * kMropeSection[2]);
        }
        struct ClearImages {
            strata::hy4_flash::Forward& fw;
            ~ClearImages() { fw.set_image_prompt(nullptr, nullptr, 0, 0, 0, 0); }
        } clear_images{fw};

        // [X12] Per-request STOP / QUIT cancellation predicate checked between chunks and tokens.
        bool req_stopped = false;
        auto check_cancelled = [&]() -> bool {
            if (req_stopped) return true;
            std::string ctrl;
            while (lines->poll_control(ctrl)) {
                if (ctrl == "STOP") req_stopped = true;
                else if (ctrl == "QUIT") { req_stopped = true; pending_quit = true; }
            }
            return req_stopped;
        };

        const size_t prompt_len = seq.size();
        const std::vector<int32_t> prompt_keys = key_ids;

        const double t_start = mtl::now_s();
        strata::hy4_flash::Forward::PrefillSink sink;
        if (want_mtp) sink.hidden = [&](int pos, int n, const float* h) { mtp.set_hidden(pos + 1, n, h); };
        if (const std::string e = fw.prompt_from(seq.data(), (int) seq.size(), reuse, sink, nullptr, check_cancelled);
            !e.empty()) {
            if (strata::hy4_flash::Forward::is_cancelled(e)) {
                fw.reset();
                if (want_mtp) mtp.reset();
                swa_ckpts.clear();
                std::printf("DONE 0 %d %.1f %.1f stopped 0 0 %d\n", (int) seq.size(),
                            (mtl::now_s() - t_start) * 1e3, 0.0, reuse);
                std::fflush(stdout);
                continue;
            }
            if (strata::hy4_flash::Forward::is_nonfinite(e)) {
                std::printf("DONE 0 %d %.1f %.1f nonfinite 0 0 %d\n", (int) seq.size(),
                            (mtl::now_s() - t_start) * 1e3, 0.0, reuse);
                std::fflush(stdout);
                continue;
            }
            say_err("prefill: " + e);
            continue;
        }
        const double prompt_ms = (mtl::now_s() - t_start) * 1e3;
        // [X3] Fast ~2 ms SWA-ring-only checkpoint at prompt boundary (replaces 400-2000 ms synchronous full-state copy!).
        if (rq.cache_prompt) save_swa_ckpt(prompt_keys, active_image_spans, mrope_delta);

        int produced = 0;
        const char* finish = "length";
        const bool greedy = rq.sampler.greedy() && !rq.sampler.has_penalties();
        MetalFastSampler sampler(rq.sampler);
        const std::vector<int32_t> req_stop = rq.ignore_eos ? std::vector<int32_t>{} : stop_ids;
        const auto is_stop = [&req_stop](int32_t id) {
            for (const int32_t s : req_stop) if (s == id) return true;
            return false;
        };
        const uint64_t acc0 = dfly.ready() ? dfly.stats().accepted : (want_mtp ? mtp.stats().accepted : 0);
        const uint64_t off0 = dfly.ready() ? dfly.stats().offered : (want_mtp ? mtp.stats().offered : 0);
        const double t_decode = mtl::now_s();
        std::string decode_err;
        if (dfly.ready() && draft_k > 0) {
            decode_err = strata::hy4_flash::dfly_speculative_decode(
                fw, dfly, seq, rq.max_new, draft_k, context, rq.sampler, is_stop,
                [&](int32_t tok) {
                    ++produced;
                    std::printf("T %d\n", (int) tok);
                    std::fflush(stdout);
                },
                finish, check_cancelled);
        } else if (greedy && want_mtp && draft_k > 0) {
            bool stopped = false;
            decode_err = strata::hy4_flash::speculative_greedy(
                fw, mtp, seq, rq.max_new, draft_k, context, strata::hy4_flash::MtpProbe::none,
                [&](int32_t tok) {
                    if (stopped) return;
                    if (check_cancelled()) { stopped = true; finish = "stopped"; return; }
                    ++produced;
                    std::printf("T %d\n", (int) tok);
                    std::fflush(stdout);
                    if (is_stop(tok)) { stopped = true; finish = "stop"; return; }
                },
                [&]() { return stopped || check_cancelled(); });
            if (req_stopped && std::strcmp(finish, "stop") != 0) finish = "stopped";
        } else {
            for (int i = 0; i < rq.max_new; ++i) {
                if (check_cancelled()) { finish = "stopped"; break; }
                int32_t next;
                if (greedy) {
                    next = fw.last_token();
                } else {
                    const int64_t picked = sampler.pick(fw.last_logits(), vocab, seq);
                    next = (int32_t) picked;
                }
                if (next < 0 || next >= vocab) { finish = "nonfinite"; break; }
                seq.push_back(next);
                ++produced;
                std::printf("T %d\n", (int) next);
                std::fflush(stdout);
                if (is_stop(next)) { finish = "stop"; break; }
                if ((int32_t) seq.size() >= context) break;
                if (check_cancelled()) { finish = "stopped"; break; }
                if (const std::string e = fw.window(seq.data(), (int) seq.size() - 1, 1); !e.empty()) {
                    decode_err = e;
                    break;
                }
            }
        }
        // [X3] Capture decode_ms IMMEDIATELY after decode finishes — NEVER charge post-turn checkpoint or session save!
        const double decode_ms = (mtl::now_s() - t_decode) * 1e3;
        total_plain_nosort += sampler.nosort_hits();
        if (!decode_err.empty()) {
            if (!strata::hy4_flash::Forward::is_nonfinite(decode_err)) {
                say_err("decode: " + decode_err);
                continue;
            }
            finish = "nonfinite";
        }

        const unsigned long long acc =
            (unsigned long long) ((dfly.ready() ? dfly.stats().accepted : (want_mtp ? mtp.stats().accepted : 0)) - acc0);
        const unsigned long long off =
            (unsigned long long) ((dfly.ready() ? dfly.stats().offered : (want_mtp ? mtp.stats().offered : 0)) - off0);
        // [X3] Emit DONE immediately BEFORE post-turn checkpointing / async background session save!
        std::printf("DONE %d %d %.1f %.1f %s %llu %llu %d\n", produced, (int) prompt_len, prompt_ms, decode_ms,
                    finish, acc, off, reuse);
        std::fflush(stdout);

        if (std::strcmp(finish, "nonfinite") != 0 && fw.snapshot_used() > 0) {
            std::vector<int32_t> full_keys = prompt_keys;
            if (seq.size() > prompt_len) {
                full_keys.insert(full_keys.end(), seq.begin() + (long) prompt_len, seq.end());
            }
            live_keys.assign(full_keys.begin(),
                             full_keys.begin() + std::min<size_t>((size_t) fw.snapshot_used(), full_keys.size()));
            live_ring_hi = std::max(live_ring_hi, (int) live_keys.size());
            live_image_spans = active_image_spans;
            live_mrope_delta = mrope_delta;
            live_valid = true;
            if (rq.cache_prompt) {
                // Fast ~2 ms SWA-ring checkpoint + async background full session save (X3 + X11)!
                save_swa_ckpt(live_keys, live_image_spans, mrope_delta);
                save_ckpt_async(live_keys, live_image_spans, mrope_delta);
            }
            if (g3_env_on && rq.preserve_reply && g3_vocab.ready() && produced > 0 && seq.size() > prompt_len) {
                reply_ledger.record(prompt_keys, seq.data() + prompt_len, seq.size() - prompt_len, stop_ids, g3_vocab);
            }
        }
        const uint64_t nosort_total = total_plain_nosort + (dfly.ready() ? dfly.stats().nosort_samples : 0);
        const uint64_t dfly_k0_total = dfly.ready() ? dfly.stats().skipped_rounds : 0;
        fw.print_dispatch_stats(dfly.ready() ? dfly.stats().topn_hits : 0,
                                dfly.ready() ? dfly.stats().cand_hits : 0,
                                dfly.ready() ? dfly.stats().mla_batched_hits : 0,
                                dfly.ready() ? dfly.stats().v2_gemv16_hits : 0,
                                nosort_total, dfly_k0_total);
        if (dfly.ready()) std::fprintf(stderr, "%s\n", dfly.format_v3_stats().c_str());
        if (conv_cache.on) std::fprintf(stderr, "%s\n", conv_cache.telemetry_info_line().c_str());
    }
    flush_stats_out();
    return 0;
}

}  // namespace strata::hy4_flash
