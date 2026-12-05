// src/q4lite/q4_main.cpp - strata-q4-lite: the Qwen4-35B-A3B .strata engine.
//
//   strata-q4-lite --model Qwen4-35B-A3B-Compact.strata --ple-gguf Qwen4-35B-A3B-PLE-Q4.gguf [options] MODE
//
// MODE:
//   --ids 1,2,3 [--gen N]               greedy continuation of the token ids (prints ids)
//   --jobs jobs.jsonl --out DIR         teacher-forced golden run: one {"id","full_ids","cont_offset","rows"} per line; writes DIR/<id>.tf.bin
//                                       (int32 P, int32 K, ids[P,K], logits[P,K], lse[P]), DIR/<id>.R39.f32 (4 x 2048 streams after layer 39, last position)
//                                       and DIR/<id>.gen.json ({"nan": bool})
//   --info                              print the file's tiers / codes and exit
//   --mtp MTP.strata [--spec K] [--mtp-vocab N (draft head over the first N token ids, default 65536, 0 = all)] [--spec-eager]         speculative decoding (K drafts per round, 1..3, default 2) for --ids ... --gen N (greedy: the ids are the plain greedy ones)
//   --prompts FILE --gen N [--mtp ...]  one comma-separated id list per line: plain greedy, then (with --mtp) speculative, compared, with tok/s and the acceptance per step
// Options: --kv fp16|int8|fp8|k8v4|q4_0 (fp16) --max-tokens N (256) --max-ctx N (8192) --device N --top K (256) --capture-dir DIR --version
#include "strata/ling32/ling32_json.hpp"
#include "strata/q4lite/q4_file.hpp"

#include "q4_engine.hpp"
#include "q4_serve.hpp"
#include "q4_tier.hpp"
#include "q4_mtp.hpp"
#include "q4_elastic.hpp"
#include "strata/core/vmm.hpp"
#include "q4_kv_elastic.hpp"
#include "strata/platform/memory.hpp"
#include "strata/kernels/ngram.hpp"

#ifdef _WIN32
#include <io.h>
#else
#include <unistd.h>
#endif

#include <algorithm>
#include <chrono>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

#ifndef Q4LITE_VERSION
#define Q4LITE_VERSION "dev"
#endif

using namespace strata::q4lite;

namespace {
struct Opts {
    std::string model, ple, ids_csv, ids_file, jobs, out, capture_dir, mtp, prompts;
    float temp = 0.0f, top_p = 1.0f; int top_k = 64; uint64_t seed = 0; bool mtp_screen = false;
    int mtp_vocab = 65536;
    std::string loop_file, loop_coda = "auto";   // the owner's Loop (--loop N --loop-file PATH [--loop-coda auto|universal|compact]); auto: compact on the Compact tier, universal otherwise
    int loop_passes = 0;
#if defined(STRATA_USE_HIP)
    int gen = 0, max_tokens = 1024, max_ctx = 8192, device = 0, top = 256, spec = 2, kv_format = 0;   // HIP: 1024-token prompt chunks (R9700 Compact: 4K prefill 4.7 s at 256, 3.6 s at 1024)
#else
    int gen = 0, max_tokens = 512, max_ctx = 8192, device = 0, top = 256, spec = 2, kv_format = 0;   // q4dev: 512-token prompt chunks (was 256; with the prefill stager 512 reads ~2.3x faster on an RTX 3090)
#endif
    bool spec_host = false, spec_eager = false, info = false, version = false, capture = false, nan_check = true, profile = false;
    // --serve (q4_serve.hpp) and the flags of features that are not built yet (accepted, ignored, noted on stderr)
    bool serve = false;
    std::string eos_csv;
    std::vector<std::string> ignored;   // "--flag [value]" words that were accepted and ignored
    // the 12 GB fit (q4_tier.hpp)
    double vram_budget_gb = -1.0;       // --vram-budget GB: VRAM for the routed experts (default: what is left on the card minus the reserve)
    double expert_frac = -1.0;          // --expert-frac F: measurement, F of the expert bytes in VRAM
    uint64_t vram_reserve_mb = 512;     // --vram-reserve MB (q4dev: the free VRAM left after the serve warm-up fills the card; was 640, 1000 with MTP)
    int embed_host = -1;                // --embed-host on|off|auto
    std::string expert_order = "strp";  // --expert-order strp|id
    // Q4-ELASTIC (q4_elastic.hpp): experts in a virtual range (the card holds a prefix, the rest is pinned RAM) and KV pools that grow from the coldest experts' chunks
    int elastic = -1;                   // --elastic on|kv|off|auto (default auto: on when the driver has virtual memory; kv: only the KV pools are elastic, chunks from the driver)
    int vram_cap_mib = 0;               // --vram-cap-mib N: tests: an emulated card of N MiB (a ballast holds the rest)
    int kv_init_cells = 8192;           // --kv-init-cells N: KV cells mapped at start with --elastic
    int ring_slots = 0;                 // --ring-slots N: slots of the SSD tier's pinned ring (default 1024)
    long long ram_budget_mib = -1;      // --ram-budget-mib N: pinned RAM the expert tier may hold; the coldest experts beyond it are read from the model file (the SSD tier). -1 auto: physical RAM less 10 GiB; 0: no limit
};

// flags the app / Control pass that this build does not use yet: value = how many arguments follow (Q4-APP's table ENGINE_FILE_FLAGS and the generic server flags)
int ignored_flag_arity(const std::string& a) {
    static const struct { const char* f; int n; } tab[] = {
        {"--vision", 1}, {"--loop", 1}, {"--loop-file", 1}, {"--loop-adapter", 1}, {"--loop-passes", 1}, {"--loop-coda", 1}, {"--loop-direct-t1", 0},
        {"--spec-min-p", 1}, {"--conversation-cache-mib", 1}, {"--ple-io", 1}, {"--threads", 1}, {"--batch", 1},
        {"--logits-rows", 1}, {"--kv-init", 1}, {"--tail-role-token", 1}, {"--session-save-reclaim", 0}, {"--no-mmap", 0}, {"--ple-ram", 0}};
    for (const auto& t : tab) if (a == t.f) return t.n;
    return -1;
}

// ids separated by commas and / or whitespace
std::vector<int> parse_ids(const std::string& s) {
    std::vector<int> v;
    size_t i = 0;
    while (i < s.size()) {
        while (i < s.size() && (s[i] == ',' || s[i] == ' ' || (s[i] >= 9 && s[i] <= 13))) ++i;
        if (i >= s.size()) break;
        char* e = nullptr;
        const long x = std::strtol(s.c_str() + i, &e, 10);
        if (e == s.c_str() + i) break;
        v.push_back(static_cast<int>(x));
        i = static_cast<size_t>(e - s.c_str());
    }
    return v;
}

bool parse_args(int argc, char** argv, Opts& o) {
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> const char* { return i + 1 < argc ? argv[++i] : ""; };
        if (a == "--model" || a == "--native") o.model = next();
        else if (a == "--ple-gguf") o.ple = next();
        else if (a == "--serve") o.serve = true;
        else if (a == "--chunk") o.max_tokens = std::atoi(next());
        else if (a == "--max-context") o.max_ctx = std::atoi(next());
        else if (a == "--gpu") o.device = std::atoi(next());
        else if (a == "--eos") o.eos_csv = next();
        else if (a == "--vram-budget") o.vram_budget_gb = std::atof(next());
        else if (a == "--expert-frac") o.expert_frac = std::atof(next());
        else if (a == "--vram-reserve") o.vram_reserve_mb = static_cast<uint64_t>(std::atoll(next()));
        else if (a == "--embed-host") { const std::string v = next(); o.embed_host = v == "on" ? 1 : v == "off" ? 0 : -1; }
        else if (a == "--expert-order") o.expert_order = next();
        else if (a == "--elastic") { const std::string v = next(); o.elastic = (v == "on" || v == "1") ? 1 : (v == "kv" ? 2 : (v == "off" || v == "0") ? 0 : -1); }
        else if (a == "--vram-cap-mib") o.vram_cap_mib = std::atoi(next());
        else if (a == "--kv-init-cells") o.kv_init_cells = std::atoi(next());
        else if (a == "--ram-budget-mib") o.ram_budget_mib = std::atoll(next());
        else if (a == "--ring-slots") o.ring_slots = std::atoi(next());
        else if (a == "--ids") o.ids_csv = next();
        else if (a == "--ids-file") o.ids_file = next();
        else if (a == "--gen") o.gen = std::atoi(next());
        else if (a == "--mtp") o.mtp = next();
        else if (a == "--spec") o.spec = std::atoi(next());
        else if (a == "--spec-eager") o.spec_eager = true;
        else if (a == "--spec-host") o.spec_host = true;   // the host-accept (sampling) cycle even for temperature 0: the test of the sampling path
        else if (a == "--mtp-vocab") o.mtp_vocab = std::atoi(next());
        else if (a == "--mtp-screen") o.mtp_screen = true;
        else if (a == "--temp") o.temp = static_cast<float>(std::atof(next()));
        else if (a == "--top-p") o.top_p = static_cast<float>(std::atof(next()));
        else if (a == "--top-k") o.top_k = std::atoi(next());
        else if (a == "--seed") o.seed = static_cast<uint64_t>(std::strtoull(next(), nullptr, 10));
        else if (a == "--prompts") o.prompts = next();
        else if (a == "--jobs") o.jobs = next();
        else if (a == "--out") o.out = next();
        else if (a == "--max-tokens") o.max_tokens = std::atoi(next());
        else if (a == "--max-ctx") o.max_ctx = std::atoi(next());
        else if (a == "--device") o.device = std::atoi(next());
        else if (a == "--kv") {   // fp16 | int8 | fp8 | k8v4
            const std::string v = next();
            if (v == "fp16") o.kv_format = 0; else if (v == "int8") o.kv_format = 1; else if (v == "fp8") o.kv_format = 2; else if (v == "k8v4") o.kv_format = 3; else if (v == "q4_0" || v == "q4") o.kv_format = 4;
            else { std::fprintf(stderr, "--kv must be fp16, int8, fp8, k8v4 or q4_0\n"); return false; }
        }
        else if (a == "--top") o.top = std::atoi(next());
        else if (a == "--capture-dir") { o.capture_dir = next(); o.capture = true; }
        else if (a == "--info") o.info = true;
        else if (a == "--profile") o.profile = true;
        else if (a == "--version") o.version = true;
        else if (a == "--loop" || a == "--loop-passes") o.loop_passes = std::atoi(next());   // (--loop-passes / --loop-adapter: the names the other engines and the app use)
        else if (a == "--loop-file" || a == "--loop-adapter") o.loop_file = next();
        else if (a == "--loop-coda") o.loop_coda = next();
        else if (const int ar = ignored_flag_arity(a); ar >= 0) {
            std::string w = a;
            if (ar > 0) { w += " "; w += next(); }
            o.ignored.push_back(w);
        }
        else { std::fprintf(stderr, "strata-q4-lite: unknown option %s\n", a.c_str()); return false; }
    }
    return true;
}

void write_f32(const std::string& path, const std::vector<float>& v) {
    std::ofstream f(path, std::ios::binary);
    f.write(reinterpret_cast<const char*>(v.data()), static_cast<std::streamsize>(v.size() * sizeof(float)));
}

// top-K (descending) + logsumexp of one logits row
void topk_row(const float* lg, int V, int K, int* ids, float* vals, float& lse) {
    std::vector<int> idx(V);
    std::iota(idx.begin(), idx.end(), 0);
    std::partial_sort(idx.begin(), idx.begin() + K, idx.end(), [&](int a, int b) { return lg[a] > lg[b] || (lg[a] == lg[b] && a < b); });
    for (int k = 0; k < K; ++k) { ids[k] = idx[k]; vals[k] = lg[idx[k]]; }
    const float m = vals[0];
    double s = 0.0;
    for (int i = 0; i < V; ++i) s += std::exp(static_cast<double>(lg[i]) - m);
    lse = static_cast<float>(m + std::log(s));
}
}  // namespace

int main(int argc, char** argv) {
    Opts o;
    if (!parse_args(argc, argv, o)) return 2;
    // the MTP drafter (203 MiB weights, 254 MiB experts, 147 MiB scratch + KV) and the graphs of its verify window are allocated AFTER the experts took the card: they come out of the reserve.
    // Measured on a 12 GB RTX 3060: 640 MiB ends with "spec: window graph instantiate: out of memory", 900 MiB runs.
    // q4dev: in --serve the experts are first placed with a start floor (the reserve + 2 GiB, STRATA_Q4_START_FLOOR_MIB) that holds the drafter, every CUDA graph and
    // workspace; the serve warm-up allocates all of them, then fill_to_floor() maps experts until only the reserve is free.  Without --serve the old rule stays.
    const uint64_t final_reserve_mb = o.vram_reserve_mb;
    if (o.serve) {
        const char* sf = std::getenv("STRATA_Q4_START_FLOOR_MIB");
        // + 1536 MiB for the packed S8 copies of the dense matrices (built before the warm-up so that the decode graphs are captured with the fast kernels; q4dev: off by default - the extra copy costs more expert VRAM than it gains; STRATA_Q4_PACK=1: on)
        const bool pack = std::getenv("STRATA_Q4_PACK") && std::atoi(std::getenv("STRATA_Q4_PACK")) != 0;   // q4dev: off by default
        o.vram_reserve_mb = sf ? static_cast<uint64_t>(std::atoll(sf)) : final_reserve_mb + 2048 + (pack ? 1536 : 0);
    } else if (!o.mtp.empty() && o.vram_reserve_mb < 1000) o.vram_reserve_mb = 1000;
    if (o.version) { std::printf("strata-q4-lite %s\n", Q4LITE_VERSION); return 0; }
    if (o.model.empty()) { std::fprintf(stderr, "usage: strata-q4-lite --model FILE.strata [--ple-gguf PLE.gguf] (--ids ... | --jobs ... --out DIR | --info)\n"); return 2; }
    if (o.serve) {   // only protocol lines on stdout: keep a dup of it for them, point the process's own stdout (reports) at stderr
        std::fflush(stdout);
#ifdef _WIN32
        serve_detail::g_out = _fdopen(_dup(1), "w");
        _dup2(2, 1);
#else
        serve_detail::g_out = fdopen(dup(1), "w");
        dup2(2, 1);
#endif
    }
    if (!o.ids_file.empty()) {   // --ids-file: one argv is capped (128 KB), a 32K-token prompt does not fit --ids
        std::ifstream idf(o.ids_file);
        if (!idf) { std::fprintf(stderr, "cannot read %s\n", o.ids_file.c_str()); return 1; }
        std::stringstream buf;
        buf << idf.rdbuf();
        o.ids_csv = buf.str();
    }
    constexpr int kMaxChunk = 4096;   // native_qsa_rms_norm_rope fails above this (found on GB10 with --max-tokens 33000): prefill goes in chunks of at most 4096 tokens until ATTN fixes it
    if (o.max_tokens > kMaxChunk) {
        std::fprintf(stderr, "strata-q4-lite: note: the prefill chunk (--max-tokens / --chunk %d) is clamped to %d tokens (attention kernel limit); longer prompts are fed in several chunks\n", o.max_tokens, kMaxChunk);
        o.max_tokens = kMaxChunk;
    }
    for (const std::string& w : o.ignored)
        std::fprintf(stderr, "strata-q4-lite: note: %s is accepted and ignored (that feature is not built into this engine yet)\n", w.c_str());
    std::string err;
    Q4File f;
    if (!f.open(o.model, err)) { std::fprintf(stderr, "open: %s\n", err.c_str()); return 1; }
    const Manifest& man = f.man();
    std::printf("model %s tier %s format %s geometry %s, %zu trunk tensors\n", man.model_name.c_str(), man.tier.c_str(), man.format.c_str(), man.geometry.c_str(), man.trunk.size());
    if (o.info) {
        std::string derr;
        const bool dok = f.validate_directory(derr);
        std::printf("expert directory: %s%s\n", dok ? "ok" : "BAD: ", dok ? "" : derr.c_str());
        std::printf("%s", describe_profile(f).c_str());
        std::printf("prefill chunk limit: %d tokens (--max-tokens above it is clamped; attention kernel limit)\n", kMaxChunk);
        return dok ? 0 : 1;
    }

    // ---- staged load: the trunk, then the engine's own buffers (KV, state, scratch), then the experts into what is left of the card (the hottest ones in a VRAM pool,
    // the rest in pinned host memory read in place by the kernels), then the packed S8 copies if everything still fits (q4_tier.hpp).
    // q4dev layer split: STRATA_Q4_SPLIT "dev:end,dev:end,...,dev" = one stage per card in layer order (e.g. "1:14,0": card 1 runs layers 0..13, card 0 layers 14..39
    // with the head and the drafter); every stage loads only its layers and its experts.  Without it: one stage on --gpu.
    struct StageRt {
        int dev = 0, lb = 0, le = -1;
        GpuModel model;
        KvElastic kv;
        Q4Stage stage;
        ElasticExperts el;
        EngineOptions eo;
    };
    std::vector<std::unique_ptr<StageRt>> stages;
    {
        const char* sp = std::getenv("STRATA_Q4_SPLIT");
        std::vector<std::pair<int, int>> specs;   // (device, layer_end or -1)
        if (sp && *sp) {
            std::string sv(sp);
            size_t p0 = 0;
            while (p0 <= sv.size()) {
                const size_t c = sv.find(',', p0);
                const std::string tokn = sv.substr(p0, c == std::string::npos ? std::string::npos : c - p0);
                const size_t colon = tokn.find(':');
                specs.push_back({std::atoi(tokn.c_str()), colon == std::string::npos ? -1 : std::atoi(tokn.c_str() + colon + 1)});
                if (c == std::string::npos) break;
                p0 = c + 1;
            }
            for (size_t i = 0; i + 1 < specs.size(); ++i) if (specs[i].second <= 0) { std::fprintf(stderr, "STRATA_Q4_SPLIT: every stage but the last needs dev:end_layer\n"); return 2; }
            specs.back().second = -1;
        } else {
            specs.push_back({o.device, -1});
        }
        int lb = 0;
        for (size_t i = 0; i < specs.size(); ++i) {
            auto R = std::make_unique<StageRt>();
            R->dev = specs[i].first;
            R->lb = lb;
            R->le = specs[i].second;
            stages.push_back(std::move(R));
            lb = specs[i].second;
        }
    }
    const bool split = stages.size() > 1;
    uint64_t free0 = 0, total0 = 0;
    cudaSetDevice(stages[0]->dev);
    bool integrated = false;
    free0 = q4_free_device_bytes(stages[0]->dev, &total0, &integrated);
    const int el_mode = o.elastic >= 0 ? o.elastic : ((!integrated && strata::core::vmm_available()) ? 1 : 0);   // auto: the elastic tier wherever the driver can map virtual memory
    if (split && el_mode != 1) { std::fprintf(stderr, "a layer split needs the elastic tier (--elastic on)\n"); return 2; }
    void* ballast = nullptr;   // --vram-cap-mib: the card looks like N MiB (everything below sees the real free memory)
    if (!split && o.vram_cap_mib > 0 && free0 > (static_cast<uint64_t>(o.vram_cap_mib) << 20)) {
        const uint64_t hold = free0 - (static_cast<uint64_t>(o.vram_cap_mib) << 20);
        if (cudaMalloc(&ballast, static_cast<size_t>(hold)) != cudaSuccess) { std::fprintf(stderr, "vram cap: cannot hold %llu MiB back\n", static_cast<unsigned long long>(hold >> 20)); return 1; }
        total0 = static_cast<uint64_t>(o.vram_cap_mib) << 20;
        std::printf("vram cap: the card is held to %d MiB (ballast %llu MiB)\n", o.vram_cap_mib, static_cast<unsigned long long>(hold >> 20));
    }

    strata::kernels::PleTable ple;
    if (!o.ple.empty()) {
        strata::kernels::PleIoOptions io;
        if (!ple.open(o.ple, err, io)) { std::fprintf(stderr, "PLE open: %s\n", err.c_str()); return 1; }
        std::printf("PLE table %s: %llu rows\n", ple.format(), static_cast<unsigned long long>(ple.rows()));
    }
    EngineOptions eo;
    eo.max_tokens = o.max_tokens;
    eo.max_ctx = o.max_ctx;
    eo.kv_format = o.kv_format;
    eo.device = o.device;
    eo.capture = o.capture;
    if (o.serve) eo.logits_rows = 16;   // the serve loop asks for the last row only
    eo.profile = o.profile || std::getenv("STRATA_Q4_PROFILE") != nullptr;
    if (el_mode) eo.kv_init_cells = o.kv_init_cells;
    if (!o.loop_file.empty() && o.loop_passes == 0) o.loop_passes = 2;   // --loop-adapter FILE alone: the default 2 steps
    if (o.loop_passes >= 2) {   // the owner's Loop; CUDA graphs and MTP are off while it runs
        if (o.loop_file.empty()) { std::fprintf(stderr, "--loop %d needs --loop-file Qwen4-35B-A3B-Loop.safetensors\n", o.loop_passes); return 2; }
        std::string tier = man.tier;
        for (char& ch : tier) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
        if (!o.mtp.empty()) { std::fprintf(stderr, "q4lite: --loop: the MTP drafter is off while the Loop runs\n"); o.mtp.clear(); }
        eo.loop_passes = o.loop_passes;
        eo.loop_file = o.loop_file;
        eo.loop_coda = o.loop_coda == "auto" ? (tier.find("compact") != std::string::npos ? "compact" : "universal") : o.loop_coda;
    }
    std::vector<uint32_t> hot_order;
    std::string how = "expert id order";
    if (o.expert_order != "id" && !expert_hot_order(f, hot_order, how)) { std::fprintf(stderr, "expert order: %s\n", how.c_str()); return 1; }
    for (size_t si = 0; si < stages.size(); ++si) {
        StageRt& R = *stages[si];
        const bool first = si == 0, last = si + 1 == stages.size();
        if (cudaSetDevice(R.dev) != cudaSuccess) { std::fprintf(stderr, "stage %zu: no device %d\n", si, R.dev); return 1; }
        uint64_t tot_d = 0;
        q4_free_device_bytes(R.dev, &tot_d, nullptr);
        if (!split) tot_d = total0;
        {
            cudaDeviceProp dp{};
            cudaGetDeviceProperties(&dp, R.dev);
            if (split) std::printf("stage %zu: device %d (%s, %.1f GiB), layers %d..%s\n", si, R.dev, dp.name, tot_d / 1073741824.0, R.lb, R.le < 0 ? "end" : std::to_string(R.le - 1).c_str());
        }
        LoadOptions lo;
        lo.device = R.dev;
        lo.load_experts = false;
        lo.layer_begin = R.lb;
        lo.layer_end = R.le;
        lo.load_head = last;
        lo.load_embed = first || (last && !o.mtp.empty());   // the first stage embeds; the drafter (last stage) reads the embedding too
        lo.embed_on_host = first && (o.embed_host == 1 || (o.embed_host < 0 && tot_d < (20ull << 30)));   // 12 GB cards: the 520 MB embedding table stays in pinned host memory
        if (!R.model.load(f, lo, err)) { std::fprintf(stderr, "load (stage %zu): %s\n", si, err.c_str()); return 1; }
        R.eo = eo;
        R.eo.device = R.dev;
        R.eo.layer_begin = R.lb;
        R.eo.layer_end = R.le;
        if (el_mode) R.eo.kv_elastic = &R.kv;
        if (!R.stage.init(R.model, R.eo, o.ple.empty() ? nullptr : &ple, err)) { std::fprintf(stderr, "engine (stage %zu): %s\n", si, err.c_str()); return 1; }
        if (el_mode == 1) {
            const uint64_t freeb = q4_free_device_bytes(R.dev);
            // q4dev: the start floor holds what the serve warm-up allocates (graphs, workspaces; the drafter on the last stage); fill_to_floor takes the card down to the
            // reserve afterwards.  Packed S8 copies (the fast decode GEMVs) are made first when this stage's experts all fit beside them.
            const uint64_t lazy = (last && !o.mtp.empty() ? 2048ull : 384ull) << 20;   // measured on the split: the 3080 Ti stage (no drafter) allocates ~60 MB in the warm-up, the drafter stage ~1.6 GiB
            uint64_t floor_b = o.vram_reserve_mb * (1ull << 20);
            if (o.serve && !std::getenv("STRATA_Q4_START_FLOOR_MIB")) floor_b = (final_reserve_mb << 20) + lazy;
            {
                uint64_t stage_eb = 0;
                const int le_ = R.le < 0 ? R.model.cfg.n_layers : R.le;
                for (int il = R.lb; il < le_; ++il) for (int e = 0; e < R.model.cfg.n_exp; ++e) stage_eb += f.expert(il, e).body_bytes;
                const uint64_t pneed = R.model.packed_need();
                const bool pack_env = std::getenv("STRATA_Q4_PACK") && std::atoi(std::getenv("STRATA_Q4_PACK")) != 0;
                const bool fits = freeb > pneed + (final_reserve_mb << 20) + lazy + stage_eb;
                if (!std::getenv("STRATA_Q4_NO_PACK") && (fits || pack_env)) {
                    if (!R.model.build_packed_s8((final_reserve_mb << 20) + lazy, err)) { std::fprintf(stderr, "pack: %s\n", err.c_str()); return 1; }
                }
                std::printf("stage %zu: experts %.2f GiB, packed S8 %.2f GiB (%s), card free %.2f GiB, start floor %.0f MiB\n", si, stage_eb / 1073741824.0, R.model.packed_bytes / 1073741824.0,
                            R.model.packed_bytes ? "made" : (fits ? "no room" : "would push experts off the card"), freeb / 1073741824.0, floor_b / 1048576.0);
            }
            ElasticOptions eopt;
            eopt.floor_bytes = floor_b;
            eopt.path = o.model;
            eopt.ring_slots = o.ring_slots;
            eopt.layer_begin = R.lb;
            eopt.layer_end = R.le;
            eopt.kv_reserve_bytes = R.kv.full_bytes_total() > R.kv.mapped_bytes() ? R.kv.full_bytes_total() - R.kv.mapped_bytes() : 0;
            if (o.ram_budget_mib >= 0) eopt.ram_budget_bytes = static_cast<uint64_t>(o.ram_budget_mib) << 20;
            else {   // auto: leave 10 GiB of the physical RAM to the system, the PLE table's reads and the rest; fewer than that and nothing is held back
                const uint64_t phys = strata::platform::total_physical_memory();
                eopt.ram_budget_bytes = phys > (14ull << 30) ? phys - (10ull << 30) : 0;
            }
            if (o.vram_budget_gb >= 0.0) eopt.vram_cap_bytes = static_cast<uint64_t>(o.vram_budget_gb * 1073741824.0);
            eopt.order = hot_order;
            if (!R.el.init(f, R.model, eopt, err)) { std::fprintf(stderr, "elastic experts (stage %zu): %s\n", si, err.c_str()); return 1; }
            R.kv.set_source(&R.el);
            if (R.model.stager) R.stage.set_graphs(false);   // the SSD tier syncs the stream at every MoE layer
            std::printf("experts: %d in VRAM (%.2f GiB), %d in pinned host memory (%.2f GiB), ranked by %s; card free before %.2f GiB (elastic)\n", R.model.experts_vram, R.model.expert_vram_bytes / 1073741824.0,
                        R.model.experts_host, R.model.expert_host_bytes / 1073741824.0, how.c_str(), freeb / 1073741824.0);
            std::printf("%s\n%s\n", R.kv.report().c_str(), R.el.report().c_str());
            std::printf("%s, packed S8 copies %.2f GiB%s\n", R.model.report().c_str(), R.model.packed_bytes / 1073741824.0, R.model.h_embed ? ", embed_tokens on the host" : "");
        } else {
            GpuModel& model1 = R.model;
            const uint64_t freeb = q4_free_device_bytes(R.dev);
            const uint64_t reserve = o.vram_reserve_mb * (1ull << 20);   // CUDA graphs, driver workspace, fragmentation (and the desktop on a display card)
            ExpertPlan plan;
            plan.vram_budget = freeb > reserve ? freeb - reserve : 0;
            if (o.vram_budget_gb >= 0.0) plan.vram_budget = static_cast<uint64_t>(o.vram_budget_gb * 1073741824.0);
            plan.vram_frac = o.expert_frac;
            plan.order = hot_order;
            if (!model1.load_experts(f, plan, err)) { std::fprintf(stderr, "load experts: %s\n", err.c_str()); return 1; }
            std::printf("experts: %d in VRAM (%.2f GiB), %d in pinned host memory (%.2f GiB), ranked by %s; card free before %.2f GiB\n", model1.experts_vram, model1.expert_vram_bytes / 1073741824.0,
                        model1.experts_host, model1.expert_host_bytes / 1073741824.0, how.c_str(), freeb / 1073741824.0);
            if (!std::getenv("STRATA_Q4_NO_PACK") && model1.experts_host == 0 && !model1.build_packed_s8(reserve, err)) { std::fprintf(stderr, "pack: %s\n", err.c_str()); return 1; }
            std::printf("%s, packed S8 copies %.2f GiB%s\n", model1.report().c_str(), model1.packed_bytes / 1073741824.0, model1.h_embed ? ", embed_tokens on the host" : "");
        }
    }
    Q4Engine eng;
    {
        std::vector<Q4Stage*> sv;
        for (auto& R : stages) sv.push_back(&R->stage);
        if (!eng.set_stages(sv, err)) { std::fprintf(stderr, "engine: %s\n", err.c_str()); return 1; }
    }
    GpuModel& model = stages.back()->model;   // the last stage's (head, embedding for the drafter); the expert numbers below are summed over the stages
    cudaSetDevice(stages.back()->dev);

    const int V = model.cfg.V;
    Q4Mtp mtp;
    const bool use_mtp = !o.mtp.empty();
    if (use_mtp) {
        Q4File mf;
        if (!mf.open(o.mtp, err)) { std::fprintf(stderr, "MTP open: %s\n", err.c_str()); return 1; }
        cudaSetDevice(stages.back()->dev);   // the drafter lives with the last stage (its streams, its head)
        if (!mtp.load(mf, stages.back()->dev, err)) { std::fprintf(stderr, "MTP load: %s\n", err.c_str()); return 1; }
        if (!mtp.init(model, stages.back()->eo, eng.stream(), err)) { std::fprintf(stderr, "MTP init: %s\n", err.c_str()); return 1; }
        mtp.profile = eo.profile;
        mtp.set_head_rows(o.mtp_vocab);
        if (o.mtp_screen && !mtp.load_screen(f, err)) { std::fprintf(stderr, "MTP screen: %s\n", err.c_str()); return 1; }
        std::printf("%s\n", mtp.report().c_str());
    }
    if (o.serve) {
        ServeCfg sc;
        sc.max_ctx = o.max_ctx;
        sc.loop_passes = eo.loop_passes;
        sc.chunk = o.max_tokens;
        sc.layers = model.cfg.n_layers;
        sc.vocab = V;
        // the experts of every stage together (q4dev layer split)
        auto set_stats = [&]() {
            int ev = 0, eh = 0;
            uint64_t bv = 0, bh = 0;
            bool eh_any = false;
            for (auto& R : stages) { ev += R->model.experts_vram; eh += R->model.experts_host; bv += R->model.expert_vram_bytes; bh += R->model.expert_host_bytes; eh_any = eh_any || R->model.h_embed; }
            const int nl = std::max(1, model.cfg.n_layers);
            sc.vram_ranks = ev / nl;   // per layer on average (Mode A: all 256)
            sc.host_ranks = eh / nl;
            sc.tier = eh ? "B" : "A";
            const double share = bv + bh ? static_cast<double>(bh) / static_cast<double>(bv + bh) : 0.0;   // expected expert bytes read from pinned host memory per decoded token
            const double mean_slab = bv + bh ? static_cast<double>(bv + bh) / (static_cast<double>(nl) * model.cfg.n_exp) : 0.0;
            sc.h2d_mb_per_tok = share * model.cfg.top_k * nl * mean_slab / 1048576.0;
            char xb[200];
            std::snprintf(xb, sizeof xb, " vram_experts=%d host_experts=%d embed_host=%d stages=%zu", ev, eh, eh_any ? 1 : 0, stages.size());
            sc.extra_info = xb;
        };
        set_stats();
        if (!o.eos_csv.empty()) sc.eos = parse_ids(o.eos_csv);
        sc.model_base = o.model;
        const size_t sl = sc.model_base.find_last_of("/\\");
        if (sl != std::string::npos) sc.model_base = sc.model_base.substr(sl + 1);
        for (char& ch : sc.model_base) if (ch == ' ') ch = '_';
        if (use_mtp) { sc.mtp = &mtp; sc.spec_k = std::min(3, std::max(1, o.spec)); }
        if (el_mode == 1) {
            sc.after_warmup = [&]() {
                for (size_t si = 0; si < stages.size(); ++si) {
                    StageRt& R = *stages[si];
                    cudaSetDevice(R.dev);
                    const auto tf = std::chrono::steady_clock::now();
                    const int64_t added = R.el.fill_to_floor(final_reserve_mb << 20);
                    if (R.model.experts_host == 0) R.stage.release_stager();
                    const uint64_t fr = q4_free_device_bytes(R.dev);
                    std::fprintf(stderr, "q4dev: fill to floor %llu MiB (stage %zu, device %d): +%lld chunks (%.2f GiB) in %.1f s; experts: %d in VRAM (%.2f GiB), %d in pinned host memory (%.2f GiB); card free %.0f MiB\n%s\n",
                                 static_cast<unsigned long long>(final_reserve_mb), si, R.dev, static_cast<long long>(added), added * (R.el.granularity() / 1073741824.0),
                                 std::chrono::duration<double>(std::chrono::steady_clock::now() - tf).count(), R.model.experts_vram, R.model.expert_vram_bytes / 1073741824.0,
                                 R.model.experts_host, R.model.expert_host_bytes / 1073741824.0, fr / 1048576.0, R.el.report().c_str());
                }
                cudaSetDevice(stages.back()->dev);
                set_stats();
            };
        }
        // q4dev: exit at once.  A normal exit flushes every stdio stream, and stdin's lock is held by the reader thread blocked in getline: after a request
        // error the process hung there with the GPU memory already freed, and the server waited for it forever.
        const int rc = q4_serve(eng, sc);
        std::fflush(stdout);
        std::fflush(stderr);
        std::_Exit(rc);
    }
    if (!o.ids_csv.empty() || !o.prompts.empty()) {
        std::vector<std::vector<int>> plist;
        if (!o.ids_csv.empty()) plist.push_back(parse_ids(o.ids_csv));
        if (!o.prompts.empty()) {
            std::ifstream pf(o.prompts);
            if (!pf) { std::fprintf(stderr, "cannot read %s\n", o.prompts.c_str()); return 1; }
            std::string line;
            while (std::getline(pf, line)) {
                std::vector<int> v = parse_ids(line);
                if (!v.empty()) plist.push_back(std::move(v));
            }
        }
        int n_same = 0, n_run = 0;
        double sum_plain_ms = 0, sum_spec_ms = 0;
        long plain_toks = 0, spec_toks = 0;
        SpecStats tot;
        tot.K = o.spec;
        for (size_t pi = 0; pi < plist.size(); ++pi) {
            const std::vector<int>& ids = plist[pi];
            std::vector<int> out, sout;
            // plain greedy (device argmax, CUDA-graph decode)
            eng.reset();
            auto t0 = std::chrono::steady_clock::now();
            int cur = -1;
            size_t done = 0;
            while (done < ids.size()) {
                const int n = static_cast<int>(std::min<size_t>(o.max_tokens, ids.size() - done));
                const bool last = done + n == ids.size();
                if (!last) eng.hint_next(ids.data() + done + n, static_cast<int>(std::min<size_t>(o.max_tokens, ids.size() - done - n)));
                if (!eng.forward(ids.data() + done, n, last ? 1 : 0, nullptr, err, last ? &cur : nullptr)) { std::fprintf(stderr, "forward: %s\n", err.c_str()); return 1; }
                done += n;
            }
            const double pf = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            if (eo.profile) std::printf("prefill profile (%d-token chunks, %.0f tok/s):\n%s", o.max_tokens, ids.size() / std::max(1e-9, pf), eng.profile_report(true).c_str());
            auto t1 = std::chrono::steady_clock::now();
            for (int g = 0; g < o.gen; ++g) {
                out.push_back(cur);
                int nxt = -1;   // not &cur: forward() reads ids[] after it has written argmax_out
                if (g + 1 < o.gen && !eng.forward(&cur, 1, 1, nullptr, err, &nxt)) { std::fprintf(stderr, "forward: %s\n", err.c_str()); return 1; }
                cur = nxt;
            }
            const double dg = std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count();
            std::printf("prompt %zu (%zu tokens): prefill %.2f s; plain decode %d tokens %.2f s (%.2f tok/s)\n", pi, ids.size(), pf, o.gen, dg, (o.gen - 1) / std::max(1e-9, dg));
            if (plist.size() == 1 && !use_mtp) {
                std::printf("ids:");
                for (int t : out) std::printf(" %d", t);
                std::printf("\n");
                if (eo.profile) std::printf("decode profile:\n%s", eng.profile_report(true).c_str());
            }
            if (!use_mtp) continue;
            SpecStats st;
            if (eo.profile) eng.profile_report(true);
            auto t2 = std::chrono::steady_clock::now();
            const bool sampled = o.temp > 0.0f || o.spec_host;
            if (sampled) {
                SpecSampling sp;
                sp.temperature = o.temp; sp.top_p = o.top_p; sp.top_k = o.top_k; sp.seed = o.seed;
                if (!spec_generate_sampled(eng, mtp, ids.data(), static_cast<int>(ids.size()), o.gen, o.spec, sp, sout, st, err)) { std::fprintf(stderr, "spec: %s\n", err.c_str()); return 1; }
            } else if (!spec_generate_greedy(eng, mtp, ids.data(), static_cast<int>(ids.size()), o.gen, o.spec, sout, st, err, !o.spec_eager)) { std::fprintf(stderr, "spec: %s\n", err.c_str()); return 1; }
            const double sp = std::chrono::duration<double>(std::chrono::steady_clock::now() - t2).count() - st.total_ms / 1000.0;
            size_t first_diff = 0;
            while (first_diff < out.size() && first_diff < sout.size() && out[first_diff] == sout[first_diff]) ++first_diff;
            if (eo.profile) std::printf("MTP profile:\n%s", mtp.profile_report(true).c_str());
            if (eo.profile) std::printf("spec profile (prefill chunks + verify windows):\n%s", eng.profile_report(true).c_str());
            const bool same = out == sout;
            std::printf("  spec K=%d: %ld tokens, %ld rounds (%.2f tok/round), decode %.2f s (%.2f tok/s; verify %.1f ms/round, mtp %.1f ms/round, launch %.1f ms/round), prefill+mtp %.2f s -> %s",
                        o.spec, st.emitted, st.rounds, st.rounds ? (st.emitted - 1.0) / st.rounds : 0.0, st.total_ms / 1000.0, (st.emitted - 1) / std::max(1e-9, st.total_ms / 1000.0),
                        st.rounds ? st.verify_ms / st.rounds : 0.0, st.rounds ? st.mtp_ms / st.rounds : 0.0, st.rounds ? st.launch_ms / st.rounds : 0.0, sp, same ? "IDENTICAL" : "DIFFERENT");
            if (!same) std::printf(" (first difference at token %zu: plain %d, spec %d)", first_diff, first_diff < out.size() ? out[first_diff] : -1, first_diff < sout.size() ? sout[first_diff] : -1);
            std::printf("\n  acceptance per step:");
            for (int j = 0; j < o.spec; ++j) std::printf(" step%d %.3f (%ld/%ld)", j + 1, st.tried[j] ? double(st.accepted[j]) / st.tried[j] : 0.0, st.accepted[j], st.tried[j]);
            std::printf("\n");
            if (plist.size() == 1) {
                std::printf("ids:");
                for (int t : sout) std::printf(" %d", t);
                std::printf("\n");
            }
            ++n_run;
            n_same += same;
            sum_plain_ms += dg * 1000.0;
            plain_toks += o.gen - 1;
            sum_spec_ms += st.total_ms;
            spec_toks += st.emitted - 1;
            for (int j = 0; j < 4; ++j) { tot.accepted[j] += st.accepted[j]; tot.tried[j] += st.tried[j]; }
            tot.rounds += st.rounds;
            tot.emitted += st.emitted - 1;
            std::fflush(stdout);
        }
        if (use_mtp) {
            std::printf("SUMMARY: %d / %d prompts identical; plain %.2f tok/s, spec K=%d %.2f tok/s (x%.2f); %.2f tokens/round; acceptance per step:", n_same, n_run, plain_toks / std::max(1e-9, sum_plain_ms / 1000.0),
                        o.spec, spec_toks / std::max(1e-9, sum_spec_ms / 1000.0), (spec_toks / std::max(1e-9, sum_spec_ms)) / (plain_toks / std::max(1e-9, sum_plain_ms)),
                        tot.rounds ? double(tot.emitted) / tot.rounds : 0.0);
            for (int j = 0; j < o.spec; ++j) std::printf(" step%d %.3f", j + 1, tot.tried[j] ? double(tot.accepted[j]) / tot.tried[j] : 0.0);
            std::printf("\n");
        }
        return n_same == n_run ? 0 : 3;
    }

    if (!o.jobs.empty()) {
        std::ifstream jf(o.jobs);
        if (!jf) { std::fprintf(stderr, "cannot read %s\n", o.jobs.c_str()); return 1; }
        std::string line;
        int n_jobs = 0;
        while (std::getline(jf, line)) {
            if (line.find_first_not_of(" \t\r\n") == std::string::npos) continue;
            strata::ling32::json::JVal j = strata::ling32::json::json_parse(line);
            const std::string id = j.at("id").str();
            std::vector<int> ids;
            for (const auto& v : j.at("full_ids").a) ids.push_back(static_cast<int>(v.i()));
            const int co = static_cast<int>(j.at("cont_offset").i());
            const int rows = j.get("rows") ? static_cast<int>(j.at("rows").i()) : 160;
            const int P = static_cast<int>(ids.size());
            if (co + rows > P - 1 || rows > eo.max_tokens) { std::fprintf(stderr, "job %s: bad cont_offset / rows\n", id.c_str()); return 1; }
            const auto t0 = std::chrono::steady_clock::now();
            double fwd_ms = 0;   // engine time of the prefill chunks (without the host top-k of the logits)
            eng.reset();
            const int K = std::min(o.top, V);
            std::vector<int32_t> top_ids(static_cast<size_t>(rows) * K);
            std::vector<float> top_lg(static_cast<size_t>(rows) * K), lse(rows);
            std::vector<float> lg;
            bool nan = false;
            int a = 0;
            while (a < P - 1) {
                const int n = std::min(o.max_tokens, P - 1 - a);
                const int b = a + n;
                // rows needed inside [a, b): positions co .. co+rows-1
                const int lo_p = std::max(a, co), hi_p = std::min(b, co + rows);
                const int nl = hi_p > lo_p ? hi_p - lo_p : 0;
                if (nl && hi_p != b) { std::fprintf(stderr, "job %s: internal chunking error\n", id.c_str()); return 1; }
                if (b < P - 1) eng.hint_next(ids.data() + b, std::min(o.max_tokens, P - 1 - b));
                if (!eng.forward(ids.data() + a, n, nl, nl ? &lg : nullptr, err)) { std::fprintf(stderr, "forward: %s\n", err.c_str()); return 1; }
                fwd_ms += eng.last_forward_ms;
                for (int r = 0; r < nl; ++r) {
                    const int row = lo_p - co + r;
                    const float* l = lg.data() + static_cast<size_t>(r) * V;
                    for (int i = 0; i < V && !nan; ++i) if (!std::isfinite(l[i])) nan = true;
                    topk_row(l, V, K, top_ids.data() + static_cast<size_t>(row) * K, top_lg.data() + static_cast<size_t>(row) * K, lse[row]);
                }
                a = b;
            }
            // the last position alone (R39 streams)
            if (!eng.forward(ids.data() + (P - 1), 1, 0, nullptr, err)) { std::fprintf(stderr, "forward: %s\n", err.c_str()); return 1; }
            std::vector<float> r39;
            eng.last_streams(r39, 1, err);
            if (!o.out.empty()) {
                const std::string base = o.out + "/" + id;
                std::ofstream b(base + ".tf.bin", std::ios::binary);
                const int32_t hdr[2] = {rows, K};
                b.write(reinterpret_cast<const char*>(hdr), sizeof hdr);
                b.write(reinterpret_cast<const char*>(top_ids.data()), top_ids.size() * 4);
                b.write(reinterpret_cast<const char*>(top_lg.data()), top_lg.size() * 4);
                b.write(reinterpret_cast<const char*>(lse.data()), lse.size() * 4);
                write_f32(base + ".R39.f32", r39);
                std::ofstream g(base + ".gen.json");
                g << "{\"nan\": " << (nan ? "true" : "false") << "}\n";
            }
            const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            std::printf("job %s: %d tokens, %.1f s (%.0f tok/s), engine %.2f s (%.0f tok/s)%s\n", id.c_str(), P, s, P / std::max(1e-9, s), fwd_ms * 1e-3, P / std::max(1e-9, fwd_ms * 1e-3), nan ? " NAN" : "");
            if (eo.profile) std::printf("profile (ms per forward call, %d-token chunks):\n%s", eo.max_tokens, eng.profile_report(true).c_str());
            std::fflush(stdout);
            ++n_jobs;
        }
        std::printf("%d jobs done\n", n_jobs);
        return 0;
    }
    std::fprintf(stderr, "nothing to do: give --ids or --jobs\n");
    return 2;
}
