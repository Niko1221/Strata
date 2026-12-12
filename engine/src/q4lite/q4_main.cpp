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
#include "strata/core/q4_arch_switch.hpp"
#ifdef STRATA_RTX30_CUDA
#include "strata/core/rtx30_q4.hpp"
#endif  // STRATA_RTX30_CUDA
#include "strata/ling32/ling32_json.hpp"
#include "strata/q4lite/q4_file.hpp"

#include "q4_engine.hpp"
#include "q4_bw.hpp"
#include "q4_dflash2_bw.hpp"
#include "q4_serve.hpp"
#include "q4_tier.hpp"
#include "q4_mtp.hpp"
#include "q4_vision.hpp"
#include "q4_batch.hpp"
#include "q4_serve_batch.hpp"
#include "q4_elastic.hpp"
#include "strata/core/vmm.hpp"
#include "q4_kv_elastic.hpp"
#include "strata/platform/memory.hpp"
#include "strata/kernels/ngram.hpp"
#include "strata/spec/suffix_drafter.hpp"
#include "q4_mtp_reserve.hpp"
#include "q4_rdna23.hpp"
#include "q4_moe_cpu_rdna23.hpp"
#include "q4_specmoeoff.hpp"
#include "strata/core/rdna23_opt.hpp"
#include "strata/kernels/qsa_select.hpp"
#include "q4_halo.hpp"
#include "q4_r9700_draft.hpp"
#include "q4_r9700_pf.hpp"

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
#include <filesystem>
#include <fstream>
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
    std::string draft_kind, dflash2, draft_vocab, draft_tap, draft_fallback, lookup_sizes;
    float draft_conf = -1.0f;           // --draft-conf F (default 0.35 on sm_120 under STRATA_BW_Q4=1, else 0.0)
    int df2_tree_n = -1;                // --tree 0|1 or window width (-1 = auto 16 when bw::tree16_on else 8)
    int suffix_draft = 4;               // --suffix-draft N
    int draft_cap = 16;                 // --draft-cap N
    bool draft_cap_set = false, spec_set = false;
    float temp = 0.0f, top_p = 1.0f; int top_k = 64; uint64_t seed = 0; int mtp_screen = -1;   // -1 = auto when STRATA_Q4_ARCH=1/STRATA_Q4_SCREEN_AUTO=1, 0 = off, 1 = forced on
    int mtp_vocab = 65536;
    int lookup_cons = 0;                // --lookup-cons N: consensus lookup (needs --lookup), a single occurrence needs an N-token match
    float mtp_conf = 0.0f;              // --mtp-conf TAU: windows keep the MTP drafts while the product of the head's top-1 probabilities is >= TAU
    int mtp_tail = 0;                   // --mtp-tail T: drafter refresh of the last T kept rows only
    int lookup = 0, lookup_max_t = 16, num_digit0 = -1;   // --lookup N (suffix lookup min match, 0 = off), --lookup-max-t T, --num-draft DIGIT0 (numeric progression drafter)
    bool lookup_set = false, rdna23_selftest = false, specmoeoff_selftest = false;
    std::string loop_file, loop_coda = "auto";   // the owner's Loop (--loop N --loop-file PATH [--loop-coda auto|universal|compact]); auto: compact on the Compact tier, universal otherwise
    int loop_passes = 0;
    // pictures (q4_vision.hpp): --vision Vision.strata; the weights go to the card at the first picture (a picture that does not fit is read by the CPU encoder)
    std::string vision, vision_device = "auto", encode_image;   // --vision FILE, --vision-device auto|gpu|cpu, --encode-image PICTURE --out FILE (SVE1 record, the reader's own output: the gate against strata-vision)
    long long vision_max_pixels = 0;    // --vision-max-pixels N (the default budget is 1024 picture tokens = 1,048,576 pixels)
    double vision_idle = 0.0;           // --vision-idle S: free the card's copy after S idle seconds (0: keep)
    long long vision_reserve_mib = -1;  // --vision-reserve-mib N: VRAM kept free of experts for the picture reader (-1: its weights + one 1024-token picture)
    int vision_tower_device = -1;       // --vision-tower-device N: the tower's weights go to card N instead of the model's card (-1: as today, the --device card; the model card keeps the reserve charge)
    bool features = false;              // --features: one line of what this build can do (the Control asks before it passes --vision)
#if defined(STRATA_USE_HIP)
    int gen = 0, max_tokens = 1024, max_ctx = 8192, device = 0, top = 256, spec = 2, kv_format = 0;   // HIP: 1024-token prompt chunks (R9700 Compact: 4K prefill 4.7 s at 256, 3.6 s at 1024)
#else
    int gen = 0, max_tokens = 256, max_ctx = 8192, device = 0, top = 256, spec = 2, kv_format = 0;
#endif
    bool chunk_set = false;   // --chunk / --max-tokens given: the card-size default below does not apply
    bool spec_host = false, spec_eager = false, info = false, version = false, capture = false, nan_check = true, profile = false, qsa_lsa = false;
    // --serve (q4_serve.hpp) and the flags of features that are not built yet (accepted, ignored, noted on stderr)
    bool serve = false;
    std::string eos_csv, bench_win;
    int reps = 20;
    std::vector<std::string> ignored;   // "--flag [value]" words that were accepted and ignored
    // the 12 GB fit (q4_tier.hpp)
    double vram_budget_gb = -1.0;       // --vram-budget GB: VRAM for the routed experts (default: what is left on the card minus the reserve)
    double expert_frac = -1.0;          // --expert-frac F: measurement, F of the expert bytes in VRAM
    uint64_t vram_reserve_mb = 640;     // --vram-reserve MB
    bool vram_reserve_set = false;
    int parallel = 1;                   // --parallel N (--batch / --slots): batch slots
    long long prefill_yield_tokens = -1;   // --prefill-yield-tokens N: -1 = not given (STRATA_PREFILL_YIELD_TOKENS decides; unset = off), 0 = off
    bool par_test = false;
    bool mtp_q4_selftest = false;       // --mtp-q4-selftest: the Q4_G64 draft-head GEMV against references (random data, no model)
    int embed_host = -1;                // --embed-host on|off|auto
    std::string expert_order = "strp";  // --expert-order strp|id
    // Q4-ELASTIC (q4_elastic.hpp): experts in a virtual range (the card holds a prefix, the rest is pinned RAM) and KV pools that grow from the coldest experts' chunks
    int elastic = -1;                   // --elastic on|kv|off|auto (default auto: on when the driver has virtual memory; kv: only the KV pools are elastic, chunks from the driver)
    int vram_cap_mib = 0;               // --vram-cap-mib N: tests: an emulated card of N MiB (a ballast holds the rest)
    bool kv_init_set = false;
    int kv_init_cells = 8192;           // --kv-init-cells N: KV cells mapped at start with --elastic
    int ring_slots = 0;                 // --ring-slots N: slots of the SSD tier's pinned ring (default 1024)
    std::string ple_io = "auto";         // --ple-io auto|direct|ram|mmap: the PLE (engram) table. auto: locked in RAM when it fits the RAM left after the experts, else read from the drive; direct: always the drive; ram: always RAM
    long long test_pin_limit_mib = 0;   // --test-pin-limit-mib N: test hook, a pinned request above N MiB fails (the fail-soft shrink of the RAM tier)
    int usage_swaps = 64;               // --usage-swaps N: swaps per round of the runtime expert usage tracking (0 = off)
    std::string usage_profile = "auto"; // --usage-profile PATH|auto|off: the per-user profile of the experts the runs really used (auto: STRATA_HOME/q4lite-usage/<model file>.bin)
    long long ram_budget_mib = -1;      // --ram-budget-mib N: pinned RAM the expert tier may hold; the coldest experts beyond it are read from the model file (the SSD tier). -1 auto: physical RAM less --ram-reserve-mib (2 GiB); 0: no limit
    // E4a expert helper card (the tier's fourth home): overflow hot experts get staged copies in another card's VRAM.  Off by default:
    // single-device behavior byte-identical.  The runtime homes do not move (no cross-device peer access, ever); the staged copies and their
    // helper-card slab table are the reserve side of the split until the expert dispatch on the helper card is wired.
    int expert_helper_device = -1;      // --expert-helper-device N: the helper card's ordinal (-1: off)
    long long expert_helper_budget_mib = 0;   // --expert-helper-budget-mib N: cap of the staging in the helper card (0: auto-size from the helper card's free VRAM)
};

// flags the app / Control pass that this build does not use yet: value = how many arguments follow (Q4-APP's table ENGINE_FILE_FLAGS and the generic server flags)
int ignored_flag_arity(const std::string& a) {
    static const struct { const char* f; int n; } tab[] = {
        {"--loop", 1}, {"--loop-file", 1}, {"--loop-adapter", 1}, {"--loop-passes", 1}, {"--loop-coda", 1}, {"--loop-direct-t1", 0},
        {"--spec-min-p", 1}, {"--conversation-cache-mib", 1}, {"--threads", 1},   // (--ple-io is a real flag since strp; --batch is --parallel's alias)
        {"--draft-mtp-spec", 1}, {"--draft-rule", 1}, {"--draft-mtp-min-p", 1},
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

// The RAM the engine may pin for experts and the PLE table: the physical RAM less what the system keeps.  The owner's rule (12-04) is RAM before the drive: the reserve is 2 GiB, or what the app asks for
// with --ram-reserve-mib (20 % of the RAM when the user picks "leave room for my work"); 0 (no limit) only when the RAM is unknown.
uint64_t g_ram_reserve_mib = 2048;
uint64_t auto_ram_budget(uint64_t phys) {
    if (phys == 0) return 0;
    const uint64_t reserve = g_ram_reserve_mib << 20;
    return phys > reserve + (1ull << 30) ? phys - reserve : (1ull << 30);
}

bool parse_args(int argc, char** argv, Opts& o) {
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> const char* { return i + 1 < argc ? argv[++i] : ""; };
        if (a == "--model" || a == "--native") o.model = next();
        else if (a == "--ple-gguf") o.ple = next();
        else if (a == "--serve") o.serve = true;
        else if (a == "--chunk") { o.max_tokens = std::atoi(next()); o.chunk_set = true; }
        else if (a == "--max-context") o.max_ctx = std::atoi(next());
        else if (a == "--gpu") o.device = std::atoi(next());
        else if (a == "--eos") o.eos_csv = next();
        else if (a == "--vram-budget") o.vram_budget_gb = std::atof(next());
        else if (a == "--expert-frac") o.expert_frac = std::atof(next());
        else if (a == "--vram-reserve" || a == "--vram-reserve-mib") { o.vram_reserve_mb = static_cast<uint64_t>(std::atoll(next())); o.vram_reserve_set = true; }
        else if (a == "--embed-host") { const std::string v = next(); o.embed_host = v == "on" ? 1 : v == "off" ? 0 : -1; }
        else if (a == "--expert-order") o.expert_order = next();
        else if (a == "--elastic") { const std::string v = next(); o.elastic = (v == "on" || v == "1") ? 1 : (v == "kv" ? 2 : (v == "off" || v == "0") ? 0 : -1); }
        else if (a == "--vram-cap-mib") o.vram_cap_mib = std::atoi(next());
        else if (a == "--kv-init-cells") { o.kv_init_cells = std::atoi(next()); o.kv_init_set = true; }
        else if (a == "--ram-budget-mib") o.ram_budget_mib = std::atoll(next());
        else if (a == "--ple-io") o.ple_io = next();
        else if (a == "--usage-swaps") o.usage_swaps = std::atoi(next());
        else if (a == "--test-pin-limit-mib") o.test_pin_limit_mib = std::atoll(next());
        else if (a == "--usage-profile") o.usage_profile = next();
        else if (a == "--ram-reserve-mib") g_ram_reserve_mib = static_cast<uint64_t>(std::max<long long>(0, std::atoll(next())));
        else if (a == "--ring-slots") o.ring_slots = std::atoi(next());
        else if (a == "--expert-helper-device") o.expert_helper_device = std::atoi(next());
        else if (a == "--expert-helper-budget-mib") o.expert_helper_budget_mib = std::atoll(next());
        else if (a == "--parallel" || a == "--batch" || a == "--slots") o.parallel = std::atoi(next());   // batch slots (continuous batching); 1 = one request at a time
        else if (a == "--prefill-yield-tokens") o.prefill_yield_tokens = std::max<long long>(0, std::atoll(next()));   // --parallel: a prompt pass beside decoding slots reads at most N tokens (prefill_yield.hpp)
        else if (a == "--par-test") o.par_test = true;   // --prompts FILE --gen N --parallel P: the prompts alone, then in batch slots together: per-slot ids compared, aggregate tok/s
        else if (a == "--ids") o.ids_csv = next();
        else if (a == "--ids-file") o.ids_file = next();
        else if (a == "--gen") o.gen = std::atoi(next());
        else if (a == "--bench-window") o.bench_win = next();
        else if (a == "--reps") o.reps = std::atoi(next());
        else if (a == "--mtp") o.mtp = next();
        else if (a == "--draft") o.draft_kind = next();
        else if (a == "--draft-model" || a == "--dflash2") o.dflash2 = next();
        else if (a == "--draft-vocab" || a == "--mtp-draft-vocab") o.draft_vocab = next();
        else if (a == "--draft-fallback") o.draft_fallback = next();
        else if (a == "--draft-tap") o.draft_tap = next();
        else if (a == "--draft-conf") o.draft_conf = static_cast<float>(std::atof(next()));
        else if (a == "--draft-cap" || a == "--mtp-max-t") { o.draft_cap = std::atoi(next()); o.draft_cap_set = true; }
        else if (a == "--tree") { const int v = std::atoi(next()); o.df2_tree_n = (v <= 0) ? 8 : (v == 1 ? 16 : std::min(16, std::max(2, v))); }
        else if (a == "--suffix-draft") o.suffix_draft = std::atoi(next());
        else if (a == "--lookup-sizes") o.lookup_sizes = next();
        else if (a == "--spec") { o.spec = std::atoi(next()); o.spec_set = true; }
        else if (a == "--spec-eager") o.spec_eager = true;
        else if (a == "--spec-host") o.spec_host = true;   // the host-accept (sampling) cycle even for temperature 0: the test of the sampling path
        else if (a == "--mtp-vocab") o.mtp_vocab = std::atoi(next());
        else if (a == "--mtp-tail") o.mtp_tail = std::atoi(next());
        else if (a == "--mtp-conf") o.mtp_conf = static_cast<float>(std::atof(next()));
        else if (a == "--lookup-cons") o.lookup_cons = std::atoi(next());
        else if (a == "--lookup") { o.lookup = std::atoi(next()); o.lookup_set = true; }
        else if (a == "--lookup-max-t") o.lookup_max_t = std::atoi(next());
        else if (a == "--num-draft") o.num_digit0 = std::atoi(next());
        else if (a == "--rdna23-selftest") o.rdna23_selftest = true;
        else if (a == "--specmoeoff-selftest") o.specmoeoff_selftest = true;
        else if (a == "--mtp-screen") o.mtp_screen = 1;
        else if (a == "--no-mtp-screen") o.mtp_screen = 0;
        else if (a == "--temp") o.temp = static_cast<float>(std::atof(next()));
        else if (a == "--top-p") o.top_p = static_cast<float>(std::atof(next()));
        else if (a == "--top-k") o.top_k = std::atoi(next());
        else if (a == "--seed") o.seed = static_cast<uint64_t>(std::strtoull(next(), nullptr, 10));
        else if (a == "--prompts") o.prompts = next();
        else if (a == "--jobs") o.jobs = next();
        else if (a == "--out") o.out = next();
        else if (a == "--max-tokens") { o.max_tokens = std::atoi(next()); o.chunk_set = true; }
        else if (a == "--max-ctx") o.max_ctx = std::atoi(next());
        else if (a == "--device") o.device = std::atoi(next());
        else if (a == "--kv") {   // fp16 | int8 | fp8 | k8v4 | q4_0 | seal4 | seal2
            const std::string v = next();
            if (v == "fp16") o.kv_format = 0; else if (v == "int8") o.kv_format = 1; else if (v == "fp8") o.kv_format = 2; else if (v == "k8v4") o.kv_format = 3; else if (v == "q4_0" || v == "q4") o.kv_format = 4;
            else if (v == "seal4") o.kv_format = 5; else if (v == "seal2") o.kv_format = 6;
            else { std::fprintf(stderr, "--kv must be fp16, int8, fp8, k8v4, q4_0, seal4 or seal2\n"); return false; }
        }
        else if (a == "--top") o.top = std::atoi(next());
        else if (a == "--capture-dir") { o.capture_dir = next(); o.capture = true; }
        else if (a == "--info") o.info = true;
        else if (a == "--profile") o.profile = true;
        else if (a == "--qsa-lsa") o.qsa_lsa = true;
        else if (a == "--version") o.version = true;
        else if (a == "--features") o.features = true;
        else if (a == "--mtp-q4-selftest") o.mtp_q4_selftest = true;
        else if (a == "--vision") { const char* v = (i + 1 < argc && std::strncmp(argv[i + 1], "--", 2) != 0) ? next() : ""; o.vision = v; if (o.vision.empty()) o.ignored.push_back("--vision (no file)"); }
        else if (a == "--vision-device") o.vision_device = next();
        else if (a == "--vision-max-pixels") o.vision_max_pixels = std::atoll(next());
        else if (a == "--vision-idle") o.vision_idle = std::atof(next());
        else if (a == "--vision-reserve-mib") o.vision_reserve_mib = std::atoll(next());
        else if (a == "--vision-tower-device") o.vision_tower_device = std::atoi(next());
        else if (a == "--encode-image") o.encode_image = next();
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
// --vision FILE --encode-image PICTURE --out FILE [--vision-device gpu|cpu]: the reader alone (no model, no engine): writes strata-vision's record (int32 'SVE1', n_tokens, nx, ny, n_embd, then
// float32 [n_tokens][n_embd]) so the output can be compared with `strata-vision --mmproj` on the same picture
int encode_image_mode(const Opts& o) {
    if (o.vision.empty() || o.out.empty()) { std::fprintf(stderr, "usage: strata-q4-lite --vision Vision.strata --encode-image PICTURE --out FILE [--vision-device gpu|cpu] [--vision-max-pixels N]\n"); return 2; }
    VisionOpts vo;
    vo.file = o.vision;
    vo.backend = o.vision_device;
    vo.device = o.vision_tower_device >= 0 ? o.vision_tower_device : o.device;   // --vision-tower-device N: the reader alone runs its tower on card N (absent: today's o.device)
    vo.max_pixels = o.vision_max_pixels;
    Q4Vision v;
    std::string err;
    if (!v.init(vo, err)) { std::fprintf(stderr, "vision: %s\n", err.c_str()); return 1; }
    std::vector<float> rows;
    int gh = 0, gw = 0;
    const auto t0 = std::chrono::steady_clock::now();
    if (!v.encode_file(o.encode_image, rows, gh, gw, err)) { std::fprintf(stderr, "vision: %s\n", err.c_str()); return 1; }
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    const int32_t hdr[5] = {0x31455653, gh * gw, gw, gh, v.cfg().out_dim};   // nx = columns, ny = rows
    std::ofstream f(o.out, std::ios::binary);
    f.write(reinterpret_cast<const char*>(hdr), sizeof hdr);
    f.write(reinterpret_cast<const char*>(rows.data()), static_cast<std::streamsize>(rows.size() * sizeof(float)));
    std::printf("encoded %s: %d x %d tokens (%d), %.0f ms (%s; first call includes the weight upload)\n", o.encode_image.c_str(), gw, gh, gh * gw, ms, v.backend().c_str());
    return 0;
}
}  // namespace

int main(int argc, char** argv) {
#if !defined(STRATA_USE_HIP)
    // CUDA 12 loads a kernel's module on its first launch (lazy loading): the first prompt batches pay ~80 ms for it (4K prompt on a 4090: 0.69 s lazy, 0.61 s eager).  Eager loading moves that to the start.
    // The user's CUDA_MODULE_LOADING wins; STRATA_Q4_LAZY_MODULES=1 keeps CUDA's default.
    if (!std::getenv("CUDA_MODULE_LOADING") && !std::getenv("STRATA_Q4_LAZY_MODULES")) {
#ifdef _WIN32
        _putenv_s("CUDA_MODULE_LOADING", "EAGER");
#else
        setenv("CUDA_MODULE_LOADING", "EAGER", 0);
#endif
    }
#endif
    Opts o;
    if (!parse_args(argc, argv, o)) return 2;
    if (o.qsa_lsa) strata::kernels::qsa_ward_lsa_set(true);
    if (o.rdna23_selftest || (gpu::rdna23_master_enabled() && std::getenv("STRATA_RDNA23_SELFTEST") && std::getenv("STRATA_RDNA23_SELFTEST")[0] == '1')) {   // the variable only with STRATA_RDNA23=1 (a server with it set must not exit)
        std::string rep;
        const bool ok = cpu::rdna23_cpu_moe_selftest(rep);
        std::printf("%s\n", rep.c_str());
        return ok ? 0 : 1;
    }
    if (o.specmoeoff_selftest) {
        std::string rep;
        const bool ok = specmoeoff::specmoeoff_selftest(o.device, rep);
        std::printf("%s\n", rep.c_str());
        return ok ? 0 : 1;
    }
    // the MTP drafter (203 MiB weights, 254 MiB experts, 147 MiB scratch + KV) and the graphs of its verify window are allocated AFTER the experts took the card: they come out of the reserve.
    // Measured on a 12 GB RTX 3060: 640 MiB ends with "spec: window graph instantiate: out of memory", 900 MiB runs.
    if (!o.mtp.empty() && o.vram_reserve_mb < 1000) o.vram_reserve_mb = 1000;
    // REVIEW-NV M6b: Seal4 / Seal2 is a lossy KV codec of the NVIDIA FAST mode: only with STRATA_NV_Q4=1 (not EXACT) on a card it accepts
    if ((o.kv_format == 5 || o.kv_format == 6) && !bw::sealkv_on(o.device)) {
        std::fprintf(stderr, "--kv seal4 / seal2 needs STRATA_NV_Q4=1 (FAST mode, a build with -DQ4LITE_BW_Q4=ON) on a supported NVIDIA card; use fp16, int8, fp8, k8v4 or q4_0\n");
        return 2;
    }
    // REVIEW-NV M3: the #8211 suffix index (8 ways + the 6-gram table) only with the switch on; otherwise the 0.1.75.1 index
    strata::spec::SuffixDrafter::set_v2_default(bw::enabled(o.device));
    // the CPU side of STRATA_RDNA23 in the shared code (ngram.cpp's row dedup reads strata::core::rdna23_cpu_active) follows this card's guard, as generate.cpp does it for strata
    if (gpu::rdna23_master_enabled() && !gpu::rdna23_check_device(o.device).active) strata::core::rdna23_cpu_gate().store(false, std::memory_order_release);
    if (o.mtp.empty() && !o.vram_reserve_set && gpu::rdna23_check_device(o.device).active) {
        const uint64_t want_mb = (!o.jobs.empty() || o.capture) ? 1200 : (o.max_tokens >= 512 ? 960 : 640);
        if (o.vram_reserve_mb < want_mb) o.vram_reserve_mb = want_mb;
    }
#if defined(STRATA_USE_HIP)
    // HIP: the serve loop's speculative rounds (SpecDecoder) run on the verify-window GRAPHS, which are off by default on HIP (plain decode is faster without them while the shared expert forks a
    // second stream).  Without them window_ok() is false and every request decodes plain although the drafter is loaded (#7882: spec=mtp in INFO, no speed-up, no drafts).  With the drafter on, run
    // the graphs on one stream (the two-stream fork/join breaks hipGraph, 46 vs 129 tok/s greedy MTP on the R9700; one stream + graphs = plain decode speed).  An explicit setting wins.
    // STRATA_RDNA23 uses stream-ordered eager verify windows + concurrent 2-stream + hybrid CPU-GPU MoE, so do not force STRATA_Q4_GRAPH / STRATA_Q4_ONE_STREAM there.
    if (o.serve && !o.mtp.empty() && o.spec > 0 && !gpu::rdna23_mtp_on(o.device)) {
#ifdef _WIN32
        if (!std::getenv("STRATA_Q4_GRAPH")) _putenv_s("STRATA_Q4_GRAPH", "1");
        if (!strata::core::q4_arch_enabled() && !std::getenv("STRATA_Q4_ONE_STREAM")) _putenv_s("STRATA_Q4_ONE_STREAM", "1");
#else
        setenv("STRATA_Q4_GRAPH", "1", 0);
        if (!strata::core::q4_arch_enabled()) setenv("STRATA_Q4_ONE_STREAM", "1", 0);
#endif
    }
#endif
    if (o.version) { std::printf("strata-q4-lite %s\n", Q4LITE_VERSION); return 0; }
#if defined(STRATA_USE_HIP)
    if (o.features) { std::printf("features vision=1 mtp=1 loop=1 parallel=1 serve=1%s version=%s\n", r9700_df2_on(o.device) ? " dflash2=1" : "", Q4LITE_VERSION); return 0; }
#else
    if (o.features) { std::printf("features vision=1 mtp=1 loop=1 parallel=1 serve=1 dflash2=1 version=%s\n", Q4LITE_VERSION); return 0; }
#endif
    if (o.mtp_q4_selftest) { std::string rep; const bool ok = mtp_q4_selftest(o.device, rep); std::printf("%smtp-q4-selftest: %s\n", rep.c_str(), ok ? "PASS" : "FAIL"); return ok ? 0 : 1; }
    if (!o.encode_image.empty()) return encode_image_mode(o);
    if (o.model.empty()) { std::fprintf(stderr, "usage: strata-q4-lite --model FILE.strata [--ple-gguf PLE.gguf] (--ids ... | --jobs ... --out DIR | --info)\n"); return 2; }
    // STRATA_HALO_Q4=1 (q4_halo.hpp: off by default; only on a real Strix Halo - gfx1151, 40 CUs, integrated - anything else refuses with one line and runs the stock paths).
    // 1 = exact form (greedy ids identical to the switch off), 2 = fast form (STRATA_HALO_Q4_EXACT unset).  Every decision below that reads `halo` is the stock one when it is 0.
    const int halo = halo_q4_mode(o.device);
    const bool halo_pack = halo && halo_q4_env_sub("STRATA_HALO_Q4_PACK", false);   // keep the packed S8_K copies (A/B)
    const int r9700_pf = r9700_pf_mode(o.device);
    const bool r9700_nopack = r9700_pf != 0 && r9700_pf_env_sub("STRATA_R9700_Q4_PF_NOPACK", true);
#if defined(STRATA_USE_HIP)
    // halo: every decode step (plain decode too, not only the drafter's windows) on hipGraphs on ONE stream (the two-stream fork / join breaks hipGraph); an explicit setting wins,
    // STRATA_HALO_Q4_GRAPH=0 leaves both alone
    if ((halo && halo_q4_env_sub("STRATA_HALO_Q4_GRAPH", true)) || (r9700_draft_on(o.device) && r9700_mtp_graph_on(o.device))) {
#ifdef _WIN32
        if (!std::getenv("STRATA_Q4_GRAPH")) _putenv_s("STRATA_Q4_GRAPH", "1");
        if (!std::getenv("STRATA_Q4_ONE_STREAM")) _putenv_s("STRATA_Q4_ONE_STREAM", "1");
#else
        setenv("STRATA_Q4_GRAPH", "1", 0);
        setenv("STRATA_Q4_ONE_STREAM", "1", 0);
#endif
    }
#endif
    if (halo) std::fprintf(stderr, "strata-q4-lite: STRATA_HALO_Q4 on (%s form): one-stream decode graphs, %s, device argmax for greedy requests%s\n", halo == 1 ? "exact" : "fast",
                           halo_pack ? "packed S8_K copies kept" : "no packed S8_K copies (file-form kernels)", halo == 2 ? ", Q8_1 expert activations" : "");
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
#if !defined(STRATA_USE_HIP)
    if (!o.chunk_set) {
        // CUDA prefill chunk by card size (0.2.27): a bigger chunk is much faster (16K prompt, int8 path: 256 -> 1024 tokens = 4830 -> 6995 tok/s on a 4090, 925 -> 1223 on a 3060) but its buffers come out of the
        // experts' VRAM: on a 12 GB RTX 3060 chunk 1024 keeps 82 % of the experts resident (decode 62.4 -> 53.4 tok/s), 512 keeps 95 %.  So: >= 20 GiB cards 1024, 14..20 GiB 512, smaller cards 256.
        size_t fr = 0, tot = 0;
        if (cudaSetDevice(o.device) == cudaSuccess && cudaMemGetInfo(&fr, &tot) == cudaSuccess) {
            const double gib = static_cast<double>(tot) / (1024.0 * 1024.0 * 1024.0);
            o.max_tokens = gib >= 20.0 ? 1024 : gib >= 14.0 ? 512 : 256;
            // Multi-gen NVIDIA optimal prefill chunk (both EXACT & FAST): larger chunks give 2x-4x higher MoE weight reuse
            // (TN=64 tiles!). Prompts < 1024 tokens (incl. cmp27) remain 100% single-chunk bit-identical!
            if (bw::enabled(o.device) && o.mtp.empty() && o.parallel <= 1) {
                const auto& bwp = bw::device_profile(o.device);
                std::error_code cf_ec;
                const uint64_t mf_b = o.model.empty() ? 0 : static_cast<uint64_t>(std::filesystem::file_size(o.model, cf_ec));
                const bool full_fit_headroom = !cf_ec && mf_b > 0 && (static_cast<uint64_t>(tot) >= mf_b + (3ull << 30));
                if (gib >= 72.0) o.max_tokens = 4096;
                else if (gib >= 44.0) o.max_tokens = 2048;
                else if (gib >= 28.0 && o.max_ctx <= 131072) o.max_tokens = 2048;
                else if (bwp.cc_major >= 12 && gib >= 14.0 && o.max_ctx <= 65536 && o.jobs.empty()) o.max_tokens = 2048;
                else if (gib >= 14.0 && full_fit_headroom && o.max_ctx <= 65536 && o.jobs.empty()) o.max_tokens = 2048;
                else if (gib >= 14.0 && o.max_ctx <= 32768) o.max_tokens = 1024;
            }
        }
    }
#else
    if (halo == 2 && !o.chunk_set && halo_q4_env_sub("STRATA_HALO_Q4_CHUNK4K", true)) o.max_tokens = 4096;
#endif
    constexpr int kMaxChunk = 4096;   // native_qsa_rms_norm_rope fails above this (found on GB10 with --max-tokens 33000): prefill goes in chunks of at most 4096 tokens until ATTN fixes it
    const int eff_max_chunk = (r9700_pf != 0 && r9700_pf_env_sub("STRATA_R9700_Q4_PF_UNCLAMP", true)) ? 16384 : kMaxChunk;
    if (r9700_pf != 0 && !o.chunk_set) {
        const int pf_ch = r9700_pf_env_sub_int("STRATA_R9700_Q4_PF_CHUNK", 4096);
        if (pf_ch >= 256) o.max_tokens = std::min(pf_ch, eff_max_chunk);
    }
    if (o.max_tokens > eff_max_chunk) {
        std::fprintf(stderr, "strata-q4-lite: note: the prefill chunk (--max-tokens / --chunk %d) is clamped to %d tokens (attention kernel limit); longer prompts are fed in several chunks\n", o.max_tokens, eff_max_chunk);
        o.max_tokens = eff_max_chunk;
    }
    for (const std::string& w : o.ignored)
        std::fprintf(stderr, "strata-q4-lite: note: %s is accepted and ignored (that feature is not built into this engine yet)\n", w.c_str());
    // ---- E4a expert helper card (the tier's fourth home; off by default — this whole block is then inert and --version / --features stay GPU-free).
    // Flag validation and the budget sizing from the helper card's own free VRAM (the same q4_free_device_bytes / cudaMemGetInfo read the card-size
    // defaults use) happen before the model opens: a misconfigured helper card exits 2 without loading anything.  The device switch is scoped and
    // restores the primary card's context right after: the primary card's reserve / floor / room arithmetic never sees the helper card, and nothing
    // is allocated on the primary card differently from the flag-off run.  Auto budget: the helper card's free minus a 256 MiB floor (its own LOW
    // line); --expert-helper-budget-mib caps below that.  Staging itself happens in the tier (q4_tier.cu / q4_elastic.cu), fail-soft.
    int helper_dev = -1;
    uint64_t helper_budget = 0;
    if (o.expert_helper_device >= 0) {
        if (o.expert_helper_device == o.device) {
            std::fprintf(stderr, "strata-q4-lite: --expert-helper-device %d must differ from the primary card (--device / --gpu %d)\n", o.expert_helper_device, o.device);
            return 2;
        }
        int ndev = 0;
        if (cudaGetDeviceCount(&ndev) != cudaSuccess || o.expert_helper_device >= ndev) {
            std::fprintf(stderr, "strata-q4-lite: --expert-helper-device %d: only %d GPU(s) visible\n", o.expert_helper_device, ndev);
            return 2;
        }
        const uint64_t hfree = q4_free_device_bytes(o.expert_helper_device);   // switches the context to the helper card
        if (cudaSetDevice(o.device) != cudaSuccess) {                          // restore the primary card's context
            std::fprintf(stderr, "strata-q4-lite: expert helper: the primary card %d cannot be set back as current\n", o.device);
            return 2;
        }
        helper_dev = o.expert_helper_device;
        helper_budget = hfree > (256ull << 20) ? hfree - (256ull << 20) : 0;
        if (o.expert_helper_budget_mib > 0) helper_budget = std::min<uint64_t>(helper_budget, static_cast<uint64_t>(o.expert_helper_budget_mib) << 20);
        std::printf("expert helper: card %d enabled (free %.2f GiB): overflow experts stage on it up to %.2f GiB\n",
                    helper_dev, static_cast<double>(hfree) / 1073741824.0, static_cast<double>(helper_budget) / 1073741824.0);
    } else if (o.expert_helper_budget_mib > 0) {
        // a helper budget without a helper card: nothing consumes it — say so instead of silently dropping the option
        std::fprintf(stderr, "strata-q4-lite: note: --expert-helper-budget-mib %lld is set without --expert-helper-device: ignored\n", o.expert_helper_budget_mib);
    }
    std::string err;
    Q4File f;
    if (!f.open(o.model, err)) { std::fprintf(stderr, "open: %s\n", err.c_str()); return 1; }
    const Manifest& man = f.man();
    std::printf("model %s tier %s format %s geometry %s, %zu trunk tensors\n", man.model_name.c_str(), man.tier.c_str(), man.format.c_str(), man.geometry.c_str(), man.trunk.size());
    bool want_df2 = !o.dflash2.empty() && (o.draft_kind.empty() || o.draft_kind == "dflash2" || o.draft_kind == "auto");
    if (want_df2 && (!o.loop_file.empty() || o.loop_passes >= 2)) {
        std::fprintf(stderr, "q4lite: --loop: the DFlash2 drafter is off while the Loop runs\n");
        want_df2 = false;
    }
    if (want_df2 && o.parallel > 1) {
        std::fprintf(stderr, "strata-q4-lite: DFlash2 does not run with --parallel %d yet; falling back to %s\n",
                     o.parallel, !o.mtp.empty() ? "MTP" : "batched decode");
        want_df2 = false;
    }
    if (want_df2 && o.draft_fallback == "none" && !o.mtp.empty()) {
        o.mtp.clear();
    }
    if (!o.mtp.empty()) {   // CUDA and HIP
        // The drafter's scratch + KV, its weights and experts, the verify-window graphs and the engine's prefill workspace are allocated AFTER the experts took the card, so they come out of the VRAM reserve,
        // and the reserve of 1000 MiB above (measured with chunk 256 and a short context on a 12 GB RTX 3060) does not cover them once the chunk is 512 / 1024 or the context is 128K ("MTP init: cudaMalloc (MTP
        // scratch + KV): out of memory" on a 24 GB card with Balanced and Ultra, "window graph instantiate: out of memory" on a 12 GB one).
        // The reserve is computed from the settings chosen (q4_mtp_reserve.hpp); when the card cannot hold even that beside the trunk the ladder lowers the slots, then the chunk, then drops the drafter.
        uint64_t tot_b = 0;
        const uint64_t free_b = q4_free_device_bytes(o.device, &tot_b);
        std::error_code fec;
        const std::uintmax_t file_b = o.model.empty() ? 0 : std::filesystem::file_size(o.model, fec);
        std::string tier_lc = man.tier;
        for (char& ch : tier_lc) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
        const Q4MtpPlan plan_m = q4_mtp_plan(free_b >> 20, fec ? 0 : static_cast<uint64_t>(file_b >> 20), o.max_tokens, o.chunk_set, o.max_ctx, std::max(1, o.parallel), o.vram_reserve_mb,
                                             tier_lc.find("ultra") != std::string::npos, halo == 2 ? kHaloLazyPerTokenMib : 0.0);   // halo fast: the lazily allocated workspaces of the 4096-token chunk are part of the plan (REVIEW-STRIX M4)
        for (const std::string& n : plan_m.notes) std::fprintf(stderr, "strata-q4-lite: note: %s\n", n.c_str());
        o.max_tokens = plan_m.chunk;
        if (o.parallel > plan_m.slots) o.parallel = plan_m.slots;
        if (plan_m.drop_mtp) o.mtp.clear();
        else {
            uint64_t res = plan_m.reserve_mib;
            if (bw::mtp_q8_on(o.device)) {
                const uint64_t bw_res = q4_mtp_reserve_mib_bw(o.max_tokens, o.max_ctx, std::max(1, o.parallel), true);
                res = std::max<uint64_t>(o.vram_reserve_mb, bw_res);
            }
            o.vram_reserve_mb = res;
        }
    }
    if (want_df2 && !o.info) {
        std::error_code df_ec;
        const std::uintmax_t df_b = std::filesystem::file_size(o.dflash2, df_ec);
        const uint64_t pack_mib = (!df_ec && df_b > 0) ? static_cast<uint64_t>((df_b + (1ull << 20) - 1) >> 20) : kDflash2DefaultPackMib;
        if (o.mtp.empty()) {
            uint64_t tot_b = 0;
            const uint64_t free_b = q4_free_device_bytes(o.device, &tot_b);
            uint64_t plan_free_mib = free_b >> 20;
            if (o.vram_cap_mib > 0 && plan_free_mib > static_cast<uint64_t>(o.vram_cap_mib)) {
                plan_free_mib = static_cast<uint64_t>(o.vram_cap_mib);
            }
            std::error_code fec;
            const std::uintmax_t file_b = o.model.empty() ? 0 : std::filesystem::file_size(o.model, fec);
            const Q4Dflash2Plan plan_d = q4_dflash2_plan(plan_free_mib, fec ? 0 : static_cast<uint64_t>(file_b >> 20),
                                                         o.max_tokens, o.chunk_set, o.vram_reserve_mb, pack_mib,
                                                         halo == 2 ? kHaloLazyPerTokenMib : 0.0);
            for (const std::string& n : plan_d.notes) std::fprintf(stderr, "strata-q4-lite: note: %s\n", n.c_str());
            o.max_tokens = plan_d.chunk;
            if (plan_d.drop_df2) want_df2 = false;
            else o.vram_reserve_mb = plan_d.reserve_mib;
        } else {
            const uint64_t extra_mib = q4_dflash2_extra_mib(o.max_tokens, pack_mib);
            o.vram_reserve_mb += extra_mib;
            std::fprintf(stderr, "strata-q4-lite: note: VRAM reserve +%llu MiB for DFlash2 beside MTP (now %llu MiB)\n",
                         static_cast<unsigned long long>(extra_mib), static_cast<unsigned long long>(o.vram_reserve_mb));
        }
    }
    // STRATA_RDNA23's prefill stage buffer (q4_engine.cu ensure_pf_stage) is taken on the first prompt chunk, after the experts filled the card down to the reserve, so it
    // comes on top of the reserve computed above (the drafter's plan, or the RDNA23 bump).  An explicit --vram-reserve is the person's and is left as given.
    if (!o.vram_reserve_set && gpu::rdna23_pf_stage_on(o.device)) {
        const uint64_t st_mib = q4_rdna23_stage_reserve_mib(gpu::rdna23_pf_stage_mib());
        o.vram_reserve_mb += st_mib;
        std::fprintf(stderr, "strata-q4-lite: note: VRAM reserve +%llu MiB for the STRATA_RDNA23 prefill stage buffer (now %llu MiB)\n", static_cast<unsigned long long>(st_mib),
                     static_cast<unsigned long long>(o.vram_reserve_mb));
    }
    if (!o.vram_reserve_set && (specmoeoff::specmoeoff_on() || specmoeoff::more_prefetch_on())) {
        const uint64_t sm_mib = 64;   // double-buffered 2x24 MiB staging slab + MoRE/table scratch
        o.vram_reserve_mb += sm_mib;
        std::fprintf(stderr, "strata-q4-lite: note: VRAM reserve +%llu MiB for SpecMoEOff++ staging (now %llu MiB)\n",
                     static_cast<unsigned long long>(sm_mib), static_cast<unsigned long long>(o.vram_reserve_mb));
    }
    // ---- pictures: the file's header only (a missing / foreign / truncated file = one line, pictures off, the model runs text).  The card keeps the reader's weights + one picture free of experts.
    Q4Vision vision;
    bool vision_on = false;
    if (!o.vision.empty() && !o.info) {
        std::string verr;
        VisionOpts vo;
        // --vision-tower-device N: the tower's card.  Absent (-1) it is o.device, so every line below (the load, the reserve charge, the print) keeps today's shape.
        const int vision_tower_dev = o.vision_tower_device >= 0 ? o.vision_tower_device : o.device;
        vo.file = o.vision; vo.backend = o.vision_device; vo.idle_s = o.vision_idle; vo.device = vision_tower_dev; vo.max_pixels = o.vision_max_pixels;
        if (!o.serve) std::fprintf(stderr, "[vision] pictures are served by --serve only; outside it --vision only sets the M-RoPE table (the golden and speed runs use it to show that text does not move)\n");
        if (!vision.init(vo, verr)) std::fprintf(stderr, "[vision] pictures are off: %s\n", verr.c_str());
        else {
            vision_on = true;
            const int toks = o.vision_max_pixels > 0 ? static_cast<int>(std::min<long long>(1024, std::max<long long>(1, o.vision_max_pixels / 1024))) : 1024;
            const long long need_mib = o.vision_device == "cpu" ? 0 : (o.vision_reserve_mib >= 0 ? o.vision_reserve_mib : static_cast<long long>((Q4Vision::device_need_bytes(vision.cfg(), toks) + (1ull << 20) - 1) >> 20));
            if (vision_tower_dev == o.device) {
                o.vram_reserve_mb += static_cast<uint64_t>(need_mib);
                std::printf("vision: %s (%d blocks, out %d), %lld MiB of the card kept free for it\n", o.vision.c_str(), vision.cfg().depth, vision.cfg().out_dim, need_mib);
            } else {
                // the tower sits on the helper card: what it needs is charged there (VisionGpu loads lazily on that card at the first picture), and the model card's reserve (the room the experts are planned against) stays what it is without the flag.
                std::printf("vision: %s (%d blocks, out %d), the tower on device %d: %lld MiB needed there, the model card's reserve unchanged\n", o.vision.c_str(), vision.cfg().depth, vision.cfg().out_dim, vision_tower_dev, need_mib);
            }
        }
    }
    if (o.info) {
        std::string derr;
        const bool dok = f.validate_directory(derr);
        std::printf("expert directory: %s%s\n", dok ? "ok" : "BAD: ", dok ? "" : derr.c_str());
        std::printf("%s", describe_profile(f).c_str());
        std::printf("prefill chunk limit: %d tokens (--max-tokens above it is clamped; attention kernel limit)\n", kMaxChunk);
        return dok ? 0 : 1;
    }

    // ---- staged load: the trunk, then the engine's own buffers (KV, state, scratch), then the experts into what is left of the card (the hottest ones in a VRAM pool,
    // the rest in pinned host memory read in place by the kernels), then the packed S8 copies if everything still fits (q4_tier.hpp)
    GpuModel model;
    LoadOptions lo;
    lo.device = o.device;
    lo.load_experts = false;
    uint64_t free0 = 0, total0 = 0;
    cudaSetDevice(o.device);
    bool integrated = false;
    free0 = q4_free_device_bytes(o.device, &total0, &integrated);
    const int el_mode = o.elastic >= 0 ? o.elastic : ((!integrated && strata::core::vmm_available()) ? 1 : 0);   // auto: the elastic tier wherever the driver can map virtual memory
    void* ballast = nullptr;   // --vram-cap-mib: the card looks like N MiB (everything below sees the real free memory)
    if (o.vram_cap_mib > 0 && free0 > (static_cast<uint64_t>(o.vram_cap_mib) << 20)) {
        const uint64_t hold = free0 - (static_cast<uint64_t>(o.vram_cap_mib) << 20);
        if (cudaMalloc(&ballast, static_cast<size_t>(hold)) != cudaSuccess) { std::fprintf(stderr, "vram cap: cannot hold %llu MiB back\n", static_cast<unsigned long long>(hold >> 20)); return 1; }
        total0 = static_cast<uint64_t>(o.vram_cap_mib) << 20;
        std::printf("vram cap: the card is held to %d MiB (ballast %llu MiB)\n", o.vram_cap_mib, static_cast<unsigned long long>(hold >> 20));
    }
    bool auto_embed_host = (total0 < (20ull << 30));
    if (auto_embed_host) {
        // Keep embed_tokens on GPU on 16 GB cards when the entire model fits in VRAM with >= 1.5 GiB headroom
        // (e.g. Compact.strata on 16 GB RTX 4080/4060 Ti/5080). On 12 GB or partial-VRAM runs, embed_tokens stays
        // in pinned host memory (preserving 520 MiB VRAM for hot experts) and Q4Dflash2 reads its rows via UVA.
        std::error_code ef_ec;
        const std::uintmax_t ef_b = o.model.empty() ? 0 : std::filesystem::file_size(o.model, ef_ec);
        const uint64_t eff_free0 = (o.vram_cap_mib > 0) ? std::min(free0, total0) : free0;
        if ((want_df2 || bw::enabled(o.device)) && !ef_ec && ef_b > 0 && eff_free0 > static_cast<uint64_t>(ef_b) + (1536ull << 20)) {
            auto_embed_host = false;
        }
    }
    lo.embed_on_host = o.embed_host == 1 || (o.embed_host < 0 && auto_embed_host);   // 12 GB partial-VRAM cards: the 520 MB embedding table stays in pinned host memory (one row copy per token)
    if (!model.load(f, lo, err)) { std::fprintf(stderr, "load: %s\n", err.c_str()); return 1; }
    if (halo == 2 && halo_q4_env_sub("STRATA_HALO_Q4_PLE_SEED", false) && !model.load_ple_hot_seed(f, err)) {
        std::fprintf(stderr, "PLE hot seed: %s (continuing without GPU hot seed)\n", err.c_str());
        err.clear();
    }

    strata::kernels::PleTable ple;
    if (!o.ple.empty()) {
        strata::kernels::PleIoOptions io;
        if (const char* pm = std::getenv("STRATA_Q4_PLE_IO")) {   // test hook: ram = memory-mapped and locked in RAM, mmap = memory-mapped; default = direct SSD reads
            if (std::string(pm) == "ram") { io.mode = strata::kernels::PleIo::Mmap; io.lock = true; }
            else if (std::string(pm) == "mmap") io.mode = strata::kernels::PleIo::Mmap;
        }
        if (!ple.open(o.ple, err, io)) { std::fprintf(stderr, "PLE open: %s\n", err.c_str()); return 1; }
        std::printf("PLE table %s: %llu rows\n", ple.format(), static_cast<unsigned long long>(ple.rows()));
    }
    EngineOptions eo;
    eo.max_tokens = o.max_tokens;
    eo.max_ctx = o.max_ctx;
    eo.kv_format = o.kv_format;
    eo.device = o.device;
    eo.capture = o.capture;
    eo.warm_df2_windows = want_df2;
    if (o.serve || (o.jobs.empty() && !o.capture)) eo.logits_rows = 16;   // the serve loop and the generation modes ask for 1 row (a window: <= 16); the teacher-forced jobs keep max_tokens rows (a 256-row logits buffer is 254 MiB of VRAM)
    else if (!o.jobs.empty() && !o.capture && bw::enabled(o.device)) eo.logits_rows = std::min(o.max_tokens, 256);   // teacher-forced jobs use <= 160 rows; cap logits buffer so 2048/4096 chunks don't waste 2-4 GiB VRAM
    // --parallel N: batch slots (one per concurrent sequence); the Loop runs with one slot.  The logits buffer holds one row per slot for a batched decode step.
    int slots_asked = std::max(1, std::min(o.parallel, o.max_tokens));
    if (!o.loop_file.empty() || o.loop_passes >= 2) { if (slots_asked > 1) std::fprintf(stderr, "q4lite: --parallel %d: the Loop runs with one slot\n", slots_asked); slots_asked = 1; }
    eo.slots = slots_asked;
    if (slots_asked > 1 && eo.logits_rows < slots_asked) eo.logits_rows = std::max(16, slots_asked);
    if (bw::wide_win_on(o.device) && total0 < (28ull << 30)) {
        std::error_code wf_ec;
        const std::uintmax_t wf_b = o.model.empty() ? 0 : std::filesystem::file_size(o.model, wf_ec);
        eo.allow_wide_win = (slots_asked <= 1) && !wf_ec && (free0 > static_cast<uint64_t>(wf_b) + (1536ull << 20));
    }
    eo.profile = o.profile || std::getenv("STRATA_Q4_PROFILE") != nullptr;
    KvElastic kv_el;
    if (el_mode) { eo.kv_elastic = &kv_el; eo.kv_init_cells = (slots_asked > 1 && !o.kv_init_set) ? std::min(o.kv_init_cells, 1024) : o.kv_init_cells; }   // --parallel: 1024 cells per slot at start, the pools grow with each slot's context
    std::vector<std::unique_ptr<KvElastic>> kv_els;   // --parallel with elastic KV: one KvElastic per extra slot (its own virtual pools)
    if (el_mode && slots_asked > 1) for (int k = 1; k < slots_asked; ++k) { kv_els.emplace_back(new KvElastic); eo.kv_elastic_more.push_back(kv_els.back().get()); }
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
    Q4Engine eng;
    if (!eng.init(model, eo, o.ple.empty() ? nullptr : &ple, err)) { std::fprintf(stderr, "engine: %s\n", err.c_str()); return 1; }
    if (vision_on && !eng.enable_mm(err)) { std::fprintf(stderr, "[vision] pictures are off: %s\n", err.c_str()); vision_on = false; }   // before the first forward: the decode graphs capture the M-RoPE table's address
    std::printf("q4lite: mixers state arena %.1f MiB for %d slot(s)\n", eng.state_bytes() / 1048576.0, eng.slots());
    ElasticExperts el_experts;
    if (el_mode == 1) {
        const uint64_t freeb = q4_free_device_bytes(o.device);
        ElasticOptions eopt;
        eopt.floor_bytes = o.vram_reserve_mb * (1ull << 20);
        eopt.path = o.model;
        eopt.swaps_per_round = std::max(0, o.usage_swaps);
        eopt.test_pin_limit_bytes = o.test_pin_limit_mib > 0 ? static_cast<uint64_t>(o.test_pin_limit_mib) << 20 : 0;
        if (o.usage_profile == "auto") {
            const char* sh = std::getenv("STRATA_HOME");
            const char* hm = std::getenv("HOME");
            if (!hm) hm = std::getenv("USERPROFILE");
            std::string dir = sh && *sh ? std::string(sh) : (hm && *hm ? std::string(hm) + "/.strata" : std::string());
            std::string base = o.model;
            const size_t sl = base.find_last_of("/\\");
            if (sl != std::string::npos) base = base.substr(sl + 1);
            if (!dir.empty()) eopt.usage_path = dir + "/q4lite-usage/" + base + ".bin";
        } else if (o.usage_profile != "off") {
            eopt.usage_path = o.usage_profile;
        }
        eopt.ring_slots = o.ring_slots;
        if (helper_dev >= 0) { eopt.helper_device = helper_dev; eopt.helper_budget_bytes = helper_budget; }   // off: the new fields keep their defaults (flag-off: no new statement runs)
        eopt.kv_reserve_bytes = kv_el.full_bytes_total() > kv_el.mapped_bytes() ? kv_el.full_bytes_total() - kv_el.mapped_bytes() : 0;
        for (auto& k : kv_els) eopt.kv_reserve_bytes += k->full_bytes_total() > k->mapped_bytes() ? k->full_bytes_total() - k->mapped_bytes() : 0;   // every slot can grow to the full context
        if (o.ram_budget_mib >= 0) eopt.ram_budget_bytes = static_cast<uint64_t>(o.ram_budget_mib) << 20;
        else {   // auto: leave 10 GiB of the physical RAM to the system, the PLE table's reads and the rest; fewer than that and nothing is held back
            eopt.ram_budget_bytes = auto_ram_budget(strata::platform::total_physical_memory());
        }
        if (o.vram_budget_gb >= 0.0) eopt.vram_cap_bytes = static_cast<uint64_t>(o.vram_budget_gb * 1073741824.0);
        std::string how = "expert id order";
        if (o.expert_order != "id" && !expert_hot_order(f, eopt.order, how)) { std::fprintf(stderr, "expert order: %s\n", how.c_str()); return 1; }
        if (!el_experts.init(f, model, eopt, err)) { std::fprintf(stderr, "elastic experts: %s\n", err.c_str()); return 1; }
        kv_el.set_source(&el_experts);
        for (auto& k : kv_els) k->set_source(&el_experts);
        if (model.stager) eng.set_graphs(false);   // the SSD tier syncs the stream at every MoE layer
        std::printf("experts: %d in VRAM (%.2f GiB), %d in pinned host memory (%.2f GiB), ranked by %s; card free before %.2f GiB (elastic)\n", model.experts_vram, model.expert_vram_bytes / 1073741824.0,
                    model.experts_host, model.expert_host_bytes / 1073741824.0, how.c_str(), freeb / 1073741824.0);
        std::printf("%s\n%s\n", kv_el.report().c_str(), el_experts.report().c_str());
        const bool allow_host_pack = strata::core::q4_arch_flag("STRATA_Q4_PACK_S8");
        if (!std::getenv("STRATA_Q4_NO_PACK") && !(halo && !halo_pack) && !r9700_nopack && (allow_host_pack || model.experts_host == 0) && !model.build_packed_s8(eopt.floor_bytes, err)) { std::fprintf(stderr, "pack: %s\n", err.c_str()); return 1; }
        if (!model.build_bw_vhead(eopt.floor_bytes, err)) { std::fprintf(stderr, "bw vhead: %s\n", err.c_str()); return 1; }
        std::printf("%s, packed S8 %s %.2f GiB%s\n", model.report().c_str(), (model.packed_bytes > 0 && !model.head.p) ? "in-place" : "copies", model.packed_bytes / 1073741824.0, model.h_embed ? ", embed_tokens on the host" : "");
    } else {
        const uint64_t freeb = q4_free_device_bytes(o.device);
        const uint64_t reserve = o.vram_reserve_mb * (1ull << 20);   // CUDA graphs, driver workspace, fragmentation (and the desktop on a display card)
        ExpertPlan plan;
        plan.vram_budget = freeb > reserve ? freeb - reserve : 0;
        if (o.vram_budget_gb >= 0.0) plan.vram_budget = static_cast<uint64_t>(o.vram_budget_gb * 1073741824.0);
        plan.vram_frac = o.expert_frac;
        if (helper_dev >= 0) { plan.helper_device = helper_dev; plan.helper_budget_bytes = helper_budget; }   // off: the new fields keep their defaults
        std::string how = "expert id order";
        if (o.expert_order != "id" && !expert_hot_order(f, plan.order, how)) { std::fprintf(stderr, "expert order: %s\n", how.c_str()); return 1; }
        if (!model.load_experts(f, plan, err)) { std::fprintf(stderr, "load experts: %s\n", err.c_str()); return 1; }
        std::printf("experts: %d in VRAM (%.2f GiB), %d in pinned host memory (%.2f GiB), ranked by %s; card free before %.2f GiB\n", model.experts_vram, model.expert_vram_bytes / 1073741824.0,
                    model.experts_host, model.expert_host_bytes / 1073741824.0, how.c_str(), freeb / 1073741824.0);
        const bool allow_host_pack = strata::core::q4_arch_flag("STRATA_Q4_PACK_S8");
        if (!std::getenv("STRATA_Q4_NO_PACK") && !(halo && !halo_pack) && !r9700_nopack && (allow_host_pack || model.experts_host == 0) && !model.build_packed_s8(reserve, err)) { std::fprintf(stderr, "pack: %s\n", err.c_str()); return 1; }
        if (!model.build_bw_vhead(reserve, err)) { std::fprintf(stderr, "bw vhead: %s\n", err.c_str()); return 1; }
        std::printf("%s, packed S8 %s %.2f GiB%s\n", model.report().c_str(), (model.packed_bytes > 0 && !model.head.p) ? "in-place" : "copies", model.packed_bytes / 1073741824.0, model.h_embed ? ", embed_tokens on the host" : "");
    }

    // ---- the PLE (engram) table: RAM before the drive.  The experts took their share of the RAM budget first (they are read hundreds of times a token, the table 16 rows); when the table fits what is
    // left it is locked in RAM, otherwise its rows are read from the drive (4 KiB direct reads with a row cache).
    if (!o.ple.empty() && o.ple_io != "direct") {
        const uint64_t phys = strata::platform::total_physical_memory();
        const uint64_t cap = o.ram_budget_mib > 0 ? static_cast<uint64_t>(o.ram_budget_mib) << 20 : auto_ram_budget(phys);
        const uint64_t pinned = el_mode == 1 ? el_experts.pinned_bytes() : model.expert_host_bytes;
        const uint64_t room = cap > pinned ? cap - pinned : 0;
        const uint64_t need = ple.table_bytes();
        const bool halo_mmap_ple = halo != 0 && o.ple_io == "auto" &&
#ifdef _WIN32
                                   phys < (48ull << 30);
#else
                                   false;
#endif
        if (o.ple_io == "ram" || o.ple_io == "mmap" || halo_mmap_ple || (cap > 0 && need + (1ull << 30) <= room)) {
            strata::kernels::PleIoOptions rio;
            rio.mode = strata::kernels::PleIo::Mmap;
            rio.lock = (o.ple_io != "mmap") && !halo_mmap_ple;   // mmap / Strix Halo <48 GiB Windows RAM: unlocked mmap + PrefetchVirtualMemory (no 20 GiB VirtualLock thrash)
            ple.close();
            std::string perr;
            const bool rdna_ple_mmap = gpu::rdna23_check_device(o.device).active && !std::getenv("STRATA_RDNA23_NO_PLE_MMAP");
            if (ple.open(o.ple, perr, rio) && (ple.locked() || o.ple_io == "mmap" || rdna_ple_mmap || halo_mmap_ple)) {
                std::printf("PLE table: %s in RAM (%.1f GiB; RAM budget %.1f GiB, experts pinned %.1f GiB)\n", ple.locked() ? "locked" : "mapped", need / 1073741824.0, cap / 1073741824.0, pinned / 1073741824.0);
#ifdef STRATA_RTX30_CUDA
            } else if ((bw::enabled(o.device) || strata::core::rtx30_q4_active(o.device)) && o.ple_io != "ram") {
                // On Blackwell / RTX 30 containers with RLIMIT_MEMLOCK=0, keep OS page-cached mmap in RAM instead of O_DIRECT SSD reads (-2.7 ms/round!)
#else  // not STRATA_RTX30_CUDA: the base text
            } else if (bw::enabled(o.device) && o.ple_io != "ram") {
                // On Blackwell containers with RLIMIT_MEMLOCK=0, keep OS page-cached mmap in RAM instead of O_DIRECT SSD reads (-2.7 ms/round!)
#endif  // STRATA_RTX30_CUDA
                ple.close();
                rio.lock = false;
                if (ple.open(o.ple, perr, rio)) {
                    std::printf("PLE table: mapped in RAM (mlock unavailable; %.1f GiB; RAM budget %.1f GiB, experts pinned %.1f GiB)\n", need / 1073741824.0, cap / 1073741824.0, pinned / 1073741824.0);
                } else {
                    std::fprintf(stderr, "PLE table: mmap fallback failed (%s): reading rows from the drive\n", perr.c_str());
                    ple.close();
                    strata::kernels::PleIoOptions dio;
                    if (!ple.open(o.ple, err, dio)) { std::fprintf(stderr, "PLE open: %s\n", err.c_str()); return 1; }
                }
            } else {
                std::fprintf(stderr, "PLE table: the lock in RAM failed (%s): reading rows from the drive\n", perr.c_str());
                ple.close();
                strata::kernels::PleIoOptions dio;
                if (!ple.open(o.ple, err, dio)) { std::fprintf(stderr, "PLE open: %s\n", err.c_str()); return 1; }
            }
        } else {
            std::printf("PLE table: stays on the drive (%.1f GiB needs more than the %.1f GiB of the RAM budget left after the experts)\n", need / 1073741824.0, room / 1073741824.0);
        }
    }

    const int V = model.cfg.V;
    Q4Mtp mtp;
    const bool use_mtp = !o.mtp.empty();
    if (use_mtp) {
        Q4File mf;
        if (!mf.open(o.mtp, err)) { std::fprintf(stderr, "MTP open: %s\n", err.c_str()); return 1; }
        if (!mtp.load(mf, o.device, err)) { std::fprintf(stderr, "MTP load: %s\n", err.c_str()); return 1; }
        if (!mtp.init(model, eo, eng.stream(), err)) { std::fprintf(stderr, "MTP init: %s\n", err.c_str()); return 1; }
        mtp.profile = eo.profile;
        mtp.set_head_rows(o.mtp_vocab);
        if (o.mtp_tail > 0 && !mtp.set_tail(o.mtp_tail, err)) { std::fprintf(stderr, "MTP tail: %s\n", err.c_str()); return 1; }
        else if ((halo && o.mtp_tail == 0 && halo_q4_env_sub("STRATA_HALO_Q4_MTP_TAIL", true)) || (r9700_draft_on(o.device) && o.mtp_tail == 0)) { if (!mtp.set_tail(4, err)) { std::fprintf(stderr, "MTP tail: %s\n", err.c_str()); return 1; } }
        const bool has_screen = f.man().find2("top64k_screen_ids_i32") != nullptr && f.man().find2("dfly_screen_head_s4k") != nullptr;
        const bool no_screen_env = std::getenv("STRATA_Q4_NO_SCREEN") && std::getenv("STRATA_Q4_NO_SCREEN")[0] == '1';
#if defined(STRATA_USE_HIP)
        const bool auto_screen_dflt = false;
#else
        const bool auto_screen_dflt = (model.head.code != 8);
#endif
        const bool auto_screen = (strata::core::q4_arch_env_set("STRATA_Q4_SCREEN_AUTO")
                                     ? strata::core::q4_arch_env_on("STRATA_Q4_SCREEN_AUTO")
                                     : (strata::core::q4_arch_fast() && auto_screen_dflt)) && !no_screen_env;
        const bool want_screen = (o.mtp_screen == 1) || (o.mtp_screen < 0 && has_screen && auto_screen);
        if (want_screen) {
            if (!mtp.load_screen(f, err)) { std::fprintf(stderr, "MTP screen: %s\n", err.c_str()); return 1; }
        } else if (o.mtp_screen != 0 && halo && halo_q4_env_sub("STRATA_HALO_Q4_SCREEN", false)) {
            std::string serr;
            if (!mtp.load_screen(f, serr)) std::fprintf(stderr, "MTP screen: %s (using sub-row file-form head)\n", serr.c_str());
        }
        std::printf("%s\n", mtp.report().c_str());
    }
    Q4Dflash2 df2;
    Q4Dflash2Runner df2_runner;
    bool use_df2 = want_df2;
    int eff_df2_tree_n = (o.df2_tree_n > 0) ? o.df2_tree_n : ((bw::tree16_on(o.device) || r9700_df2_on(o.device)) ? 16 : (o.spec_set ? std::max(2, std::min(16, o.spec)) : 8));
    if (o.draft_cap_set && o.draft_cap > 0) eff_df2_tree_n = std::max(2, std::min(eff_df2_tree_n, o.draft_cap));
    const float eff_draft_conf = (o.draft_conf >= 0.0f) ? o.draft_conf : 0.35f;
    if (use_df2) {
        bool df2_ok = df2.load(o.dflash2, o.device, err);
        if (df2_ok && !o.draft_tap.empty()) df2.set_tap_style(o.draft_tap);
        if (df2_ok) df2_ok = df2.init(model, eng.stream(), err);
        if (df2_ok) df2_ok = df2_runner.init(eng, df2, err);
        if (!df2_ok) {
            std::fprintf(stderr, "strata-q4-lite: DFlash2 unavailable (%s); falling back to %s\n",
                         err.c_str(), use_mtp ? "MTP" : "plain decode");
            df2_runner.destroy();
            df2.destroy();
            use_df2 = false;
            err.clear();
        } else {
            std::printf("%s (tree_n=%d, draft_conf=%.2f)\n", df2.report().c_str(), eff_df2_tree_n, eff_draft_conf);
        }
    }
    if (!o.bench_win.empty()) {   // --bench-window N1,N2,..  [--reps R]: the cost of a graph verify window of N tokens (the greedy continuation of the first prompt, all accepted), in ms per window
        std::vector<int> ids = parse_ids(o.ids_csv);
        if (ids.empty() && !o.prompts.empty()) { std::ifstream pf(o.prompts); std::string line; if (std::getline(pf, line)) ids = parse_ids(line); }
        if (ids.empty()) { std::fprintf(stderr, "--bench-window needs --ids or --prompts\n"); return 2; }
        std::vector<int> ns = parse_ids(o.bench_win);
        const int reps = std::max(1, o.reps);
        int maxn = 2;
        for (int n : ns) maxn = std::max(maxn, n);
        const int G = (reps + 3) * maxn + 8;
        auto prefill = [&](int& cur) -> bool {
            eng.reset();
            size_t done = 0;
            while (done < ids.size()) {
                const int n = static_cast<int>(std::min<size_t>(o.max_tokens, ids.size() - done));
                const bool last = done + n == ids.size();
                if (!eng.forward(ids.data() + done, n, last ? 1 : 0, nullptr, err, last ? &cur : nullptr)) return false;
                done += n;
            }
            return true;
        };
        int cur = -1;
        if (!prefill(cur)) { std::fprintf(stderr, "bench prefill: %s\n", err.c_str()); return 1; }
        std::vector<int> g;
        g.push_back(cur);
        for (int i = 1; i < G; ++i) {
            int nxt = -1;
            if (!eng.forward(&cur, 1, 1, nullptr, err, &nxt)) { std::fprintf(stderr, "bench forward: %s\n", err.c_str()); return 1; }
            cur = nxt;
            g.push_back(cur);
        }
        {   // plain decode time of the same tokens, for the ratio
            if (!prefill(cur)) return 1;
            const auto t0 = std::chrono::steady_clock::now();
            int nxt = -1;
            for (int i = 0; i < 64; ++i) { if (!eng.forward(&cur, 1, 1, nullptr, err, &nxt)) return 1; cur = nxt; }
            std::printf("bench: plain decode step %.3f ms\n", std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / 64.0);
        }
        for (int n : ns) {
            if (n < 2 || n > 64 || !eng.window_ok(n)) { std::printf("bench: window N=%d not available\n", n); continue; }
            if (!prefill(cur)) return 1;
            size_t at = 0;   // g[at] is the token the next window starts with
            double tot = 0;
            int timed = 0, full = 0;
            for (int r = 0; r < reps + 2; ++r) {
                if (at + n >= g.size()) break;
                const auto t0 = std::chrono::steady_clock::now();
                if (!eng.spec_launch(g.data() + at, n, err)) { std::fprintf(stderr, "bench window: %s\n", err.c_str()); return 1; }
                cudaStreamSynchronize(eng.stream());
                const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                int keep = 0;
                cudaMemcpy(&keep, eng.spec_dev().keep, sizeof(int), cudaMemcpyDeviceToHost);
                eng.spec_finish(keep);
                at += static_cast<size_t>(std::max(1, keep));
                if (r >= 2) { tot += ms; ++timed; full += keep == n; }
            }
            std::printf("bench: window N=%d: %.3f ms per window over %d windows (%d fully accepted)\n", n, timed ? tot / timed : 0.0, timed, full);
        }
        return 0;
    }
    if (o.serve) {
        ServeCfg sc;
        sc.max_ctx = o.max_ctx;
        sc.loop_passes = eo.loop_passes;
        sc.chunk = o.max_tokens;
        sc.layers = model.cfg.n_layers;
        sc.vocab = V;
        sc.vram_ranks = model.experts_vram / std::max(1, model.cfg.n_layers);   // per layer on average (Mode A: all 256)
        sc.host_ranks = model.experts_host / std::max(1, model.cfg.n_layers);
        sc.tier = model.experts_host ? "B" : "A";
        {   // expected expert bytes the kernels read from pinned host memory per decoded token: top_k experts x layers x (host share) x mean slab
            const double share = model.expert_bytes ? static_cast<double>(model.expert_host_bytes) / static_cast<double>(model.expert_bytes) : 0.0;
            const double mean_slab = model.expert_bytes ? static_cast<double>(model.expert_bytes) / (static_cast<double>(model.cfg.n_layers) * model.cfg.n_exp) : 0.0;
            sc.h2d_mb_per_tok = share * model.cfg.top_k * model.cfg.n_layers * mean_slab / 1048576.0;
            char xb[160];
            std::snprintf(xb, sizeof xb, " vram_experts=%d host_experts=%d embed_host=%d", model.experts_vram, model.experts_host, model.h_embed ? 1 : 0);
            sc.extra_info = xb;
        }
        if (!o.eos_csv.empty()) sc.eos = parse_ids(o.eos_csv);
        sc.model_base = o.model;
        const size_t sl = sc.model_base.find_last_of("/\\");
        if (sl != std::string::npos) sc.model_base = sc.model_base.substr(sl + 1);
        for (char& ch : sc.model_base) if (ch == ' ') ch = '_';
        if (use_mtp) {
            sc.mtp = &mtp;
            // owner/gpu-rdna23: STRATA_RDNA23 spec-K / lookup overrides (HIP RX 7900 XT / RX 6700 XT only);
            // owner/gpu-rtxpro6000: the NVIDIA spec boost (bw::spec_boost_on). Off by default, each on its own cards.
            int eff_k = o.spec;
            if (gpu::rdna23_mtp_on(o.device)) {
                if (const char* sk = std::getenv("STRATA_RDNA23_SPEC_K"); sk && sk[0]) eff_k = std::atoi(sk);
                else if (eff_k == 2 && model.experts_host > 0) eff_k = 3;
            }
            int eff_spec = std::min(8, std::max(1, eff_k));
            float eff_tau = o.mtp_conf;
            if (bw::spec_boost_on(o.device) && eff_spec >= 2 && eff_spec < 4 && eff_tau <= 0.0f && eng.window_ok(5)) {
                eff_spec = 4;
                eff_tau = 0.25f;
            }
            sc.spec_k = eff_spec;
            sc.lookup.min_match = o.lookup;
            sc.lookup.max_t = o.lookup_max_t;
            if (gpu::rdna23_mtp_on(o.device) && !o.lookup_set) {
                const char* lk = std::getenv("STRATA_RDNA23_LOOKUP");
                if (!(lk && lk[0] == '0')) {
                    sc.lookup.min_match = (lk && lk[0]) ? std::max(1, std::atoi(lk)) : 3;
                    sc.lookup.max_t = std::min(16, std::max(sc.lookup.max_t, 9));
                    sc.lookup.warm = false;
                }
            }
            sc.lookup.digit0 = o.num_digit0;
            sc.lookup.cons_single = o.lookup_cons;
            sc.lookup.mtp_tau = eff_tau;
            if (eff_tau > 0.0f) sc.lookup.max_t = std::max(sc.lookup.max_t, sc.spec_k + 1);
        }
        if (use_df2) {
            sc.dflash2 = &df2;
            sc.df2_runner = &df2_runner;
            sc.df2_tree_n = eff_df2_tree_n;
            sc.draft_conf = eff_draft_conf;
        }
        sc.slots = eng.slots();
        // STRATA_PREFILL_YIELD_TOKENS / --prefill-yield-tokens (opt-in; off = the passes read cfg.chunk tokens, as before)
        sc.prefill_yield_tokens = strata::program::prefill_yield::tokens_setting(o.prefill_yield_tokens, std::getenv("STRATA_PREFILL_YIELD_TOKENS"), std::getenv("STRATA_Q4_ARCH"));
        sc.prefill_yield_exact = strata::program::prefill_yield::exact_setting(std::getenv("STRATA_PREFILL_YIELD_TOKENS_EXACT"));
        if (sc.prefill_yield_tokens > 0 && sc.slots > 1)
            std::fprintf(stderr, "strata-q4-lite: prefill yield: a prompt pass beside decoding slots reads %d tokens (of %d)%s\n",
                         strata::program::prefill_yield::q4_pass_tokens(sc.chunk, sc.prefill_yield_tokens, sc.prefill_yield_exact, true), sc.chunk,
                         sc.prefill_yield_exact ? " (exact: whole chunks)" : "");
        sc.n_embd = model.cfg.D;
        if (vision_on && eng.mm_enabled()) sc.vision = &vision;
        // After an "ERR ..." line the serve loop returns 1, but the reader thread of LineInput is still blocked in getline(std::cin) on the Control's open pipe and holds the stdin lock; the libc exit() that
        // follows a return from main takes that lock and never returns (glibc: the process sits in futex_wait for ever, GPU idle, no exit code).  Leave at once instead; the OS frees the card.
        const int serve_rc = sc.slots > 1 ? q4_serve_batch(eng, sc) : q4_serve(eng, sc);   // --parallel N: continuous batching (q4_serve_batch.hpp)
        if (serve_rc != 0) {
            std::fflush(stdout);
            std::fflush(stderr);
            if (serve_detail::g_out) std::fflush(serve_detail::g_out);
            std::_Exit(serve_rc);
        }
        return serve_rc;
    }
    if (o.par_test && !o.prompts.empty()) {   // --parallel P --par-test --prompts FILE --gen N: lone runs against the batch slots
        std::vector<std::vector<int>> pl;
        std::ifstream pf(o.prompts);
        std::string ln;
        while (std::getline(pf, ln)) { std::vector<int> v = parse_ids(ln); if (!v.empty()) pl.push_back(std::move(v)); }
        return par_selftest(eng, pl, o.gen, o.max_tokens);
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
            if (eo.profile) {
                const std::string pr = eng.profile_report(true);
                if (r9700_pf != 0 || std::getenv("STRATA_Q4_PROFILE") != nullptr) std::printf("prefill profile:\n%s", pr.c_str());
            }
            auto t1 = std::chrono::steady_clock::now();
            for (int g = 0; g < o.gen; ++g) {
                out.push_back(cur);
                int nxt = -1;   // not &cur: forward() reads ids[] after it has written argmax_out
                if (g + 1 < o.gen && !eng.forward(&cur, 1, 1, nullptr, err, &nxt)) { std::fprintf(stderr, "forward: %s\n", err.c_str()); return 1; }
                cur = nxt;
            }
            const double dg = std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count();
            std::printf("prompt %zu (%zu tokens): prefill %.2f s; plain decode %d tokens %.2f s (%.2f tok/s)\n", pi, ids.size(), pf, o.gen, dg, (o.gen - 1) / std::max(1e-9, dg));
            if (plist.size() == 1 && !use_mtp && !use_df2) {
                std::printf("ids:");
                for (int t : out) std::printf(" %d", t);
                std::printf("\n");
                if (eo.profile) std::printf("decode profile:\n%s", eng.profile_report(true).c_str());
            }
            if (use_df2) {
                int first_tok = -1;
                double df2_pf_ms = 0.0;
                Q4Dflash2Runner::Stats dst;
                if (eo.profile) eng.profile_report(true);
                if (!df2_runner.prefill(eng, df2, ids.data(), static_cast<int>(ids.size()), first_tok, df2_pf_ms, err)) {
                    std::fprintf(stderr, "dflash2 prefill: %s\n", err.c_str()); return 1;
                }
                const std::vector<int> no_stops;
                if (!df2_runner.decode_greedy(eng, df2, first_tok, o.gen, no_stops, eff_df2_tree_n, eff_draft_conf, sout, dst, err)) {
                    std::fprintf(stderr, "dflash2 decode: %s\n", err.c_str()); return 1;
                }
                size_t first_diff = 0;
                while (first_diff < out.size() && first_diff < sout.size() && out[first_diff] == sout[first_diff]) ++first_diff;
                const bool same = (out == sout);
                const double tps = (dst.tokens - 1) / std::max(1e-9, dst.ms_decode / 1000.0);
                const double tpr = dst.rounds ? (dst.tokens - 1.0) / dst.rounds : 0.0;
                const double ms_rd = dst.rounds ? dst.ms_decode / dst.rounds : 0.0;
                std::printf("  dflash2 N=%d: %d tokens, %d rounds (%.2f tok/round, max_acc=%d), decode %.2f s (%.2f tok/s; %.2f ms/round, cond=%d), prefill+taps %.2f s -> %s",
                            eff_df2_tree_n, dst.tokens, dst.rounds, tpr, dst.max_accept, dst.ms_decode / 1000.0, tps, ms_rd,
                            dst.used_cond_loop ? 1 : 0, df2_pf_ms / 1000.0, same ? "IDENTICAL" : "DIFFERENT");
                if (!same) std::printf(" (first difference at token %zu: plain %d, df2 %d)", first_diff, first_diff < out.size() ? out[first_diff] : -1, first_diff < sout.size() ? sout[first_diff] : -1);
                std::printf("\n");
                if (eo.profile) std::printf("dflash2 profile:\n%s", eng.profile_report(true).c_str());
                if (plist.size() == 1) {
                    std::printf("ids:");
                    for (int t : sout) std::printf(" %d", t);
                    std::printf("\n");
                }
                ++n_run;
                n_same += same;
                sum_plain_ms += dg * 1000.0;
                plain_toks += o.gen - 1;
                sum_spec_ms += dst.ms_decode;
                spec_toks += dst.tokens - 1;
                tot.rounds += dst.rounds;
                tot.emitted += dst.tokens - 1;
                std::fflush(stdout);
                continue;
            }
            if (!use_mtp) continue;
            SpecStats st;
            if (eo.profile) eng.profile_report(true);
            auto t2 = std::chrono::steady_clock::now();
            const bool sampled = o.temp > 0.0f || o.spec_host;
            if (sampled) {
                SpecSampling sp;
                sp.temperature = o.temp; sp.top_p = o.top_p; sp.top_k = o.top_k; sp.seed = o.seed;
                if (!spec_generate_sampled(eng, mtp, ids.data(), static_cast<int>(ids.size()), o.gen, o.spec, sp, sout, st, err, o.spec_host)) { std::fprintf(stderr, "spec: %s\n", err.c_str()); return 1; }
            } else if (!spec_generate_greedy(eng, mtp, ids.data(), static_cast<int>(ids.size()), o.gen, o.spec, sout, st, err, !o.spec_eager)) { std::fprintf(stderr, "spec: %s\n", err.c_str()); return 1; }
            const double sp = std::chrono::duration<double>(std::chrono::steady_clock::now() - t2).count() - st.total_ms / 1000.0;
            size_t first_diff = 0;
            while (first_diff < out.size() && first_diff < sout.size() && out[first_diff] == sout[first_diff]) ++first_diff;
            if (eo.profile) std::printf("MTP profile:\n%s", mtp.profile_report(true).c_str());
            if (eo.profile) std::printf("spec profile (prefill chunks + verify windows):\n%s", eng.profile_report(true).c_str());
            const bool same = out == sout;
            const int show_k = st.K > 0 ? st.K : o.spec;
            tot.K = std::max(tot.K, show_k);
            std::printf("  spec K=%d: %ld tokens, %ld rounds (%.2f tok/round), decode %.2f s (%.2f tok/s; verify %.1f ms/round, mtp %.1f ms/round, launch %.1f ms/round), prefill+mtp %.2f s -> %s",
                        show_k, st.emitted, st.rounds, st.rounds ? (st.emitted - 1.0) / st.rounds : 0.0, st.total_ms / 1000.0, (st.emitted - 1) / std::max(1e-9, st.total_ms / 1000.0),
                        st.rounds ? st.verify_ms / st.rounds : 0.0, st.rounds ? st.mtp_ms / st.rounds : 0.0, st.rounds ? st.launch_ms / st.rounds : 0.0, sp, same ? "IDENTICAL" : "DIFFERENT");
            if (!same) std::printf(" (first difference at token %zu: plain %d, spec %d)", first_diff, first_diff < out.size() ? out[first_diff] : -1, first_diff < sout.size() ? sout[first_diff] : -1);
            std::printf("\n  acceptance per step:");
            for (int j = 0; j < show_k; ++j) std::printf(" step%d %.3f (%ld/%ld)", j + 1, st.tried[j] ? double(st.accepted[j]) / st.tried[j] : 0.0, st.accepted[j], st.tried[j]);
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
            for (int j = 0; j < 8; ++j) { tot.accepted[j] += st.accepted[j]; tot.tried[j] += st.tried[j]; }
            tot.rounds += st.rounds;
            tot.emitted += st.emitted - 1;
            std::fflush(stdout);
        }
        if (use_df2) {
            std::printf("SUMMARY: %d / %d prompts identical; plain %.2f tok/s, dflash2 N=%d %.2f tok/s (x%.2f); %.2f tokens/round\n",
                        n_same, n_run, plain_toks / std::max(1e-9, sum_plain_ms / 1000.0),
                        eff_df2_tree_n, spec_toks / std::max(1e-9, sum_spec_ms / 1000.0),
                        (spec_toks / std::max(1e-9, sum_spec_ms)) / (plain_toks / std::max(1e-9, sum_plain_ms)),
                        tot.rounds ? double(tot.emitted) / tot.rounds : 0.0);
        } else if (use_mtp) {
            const int show_k = tot.K > 0 ? tot.K : o.spec;
            std::printf("SUMMARY: %d / %d prompts identical; plain %.2f tok/s, spec K=%d %.2f tok/s (x%.2f); %.2f tokens/round; acceptance per step:", n_same, n_run, plain_toks / std::max(1e-9, sum_plain_ms / 1000.0),
                        show_k, spec_toks / std::max(1e-9, sum_spec_ms / 1000.0), (spec_toks / std::max(1e-9, sum_spec_ms)) / (plain_toks / std::max(1e-9, sum_plain_ms)),
                        tot.rounds ? double(tot.emitted) / tot.rounds : 0.0);
            for (int j = 0; j < show_k; ++j) std::printf(" step%d %.3f", j + 1, tot.tried[j] ? double(tot.accepted[j]) / tot.tried[j] : 0.0);
            std::printf("\n");
        }
        return n_same == n_run ? 0 : 3;
    }

    if (!o.jobs.empty()) {
        std::ifstream jf(o.jobs);
        if (!jf) { std::fprintf(stderr, "cannot read %s\n", o.jobs.c_str()); return 1; }
        if (eng.slots() > 1) {   // --jobs with --parallel N: the same teacher-forced golden through the batch slots (N probes at a time: each probe's continuation is fed one token per batched decode step)
            struct JobB { std::string id; std::vector<int> ids; int co = 0, rows = 160; };
            std::vector<JobB> all;
            std::string ln;
            while (std::getline(jf, ln)) {
                if (ln.find_first_not_of(" \t\r\n") == std::string::npos) continue;
                strata::ling32::json::JVal j = strata::ling32::json::json_parse(ln);
                JobB jb;
                jb.id = j.at("id").str();
                for (const auto& v : j.at("full_ids").a) jb.ids.push_back(static_cast<int>(v.i()));
                jb.co = static_cast<int>(j.at("cont_offset").i());
                jb.rows = j.get("rows") ? static_cast<int>(j.at("rows").i()) : 160;
                if (jb.co + jb.rows > static_cast<int>(jb.ids.size()) - 1) { std::fprintf(stderr, "job %s: bad cont_offset / rows\n", jb.id.c_str()); return 1; }
                all.push_back(std::move(jb));
            }
            const int K = std::min(o.top, V), S = eng.slots();
            int n_jobs = 0;
            for (size_t g0 = 0; g0 < all.size(); g0 += S) {
                const size_t g1 = std::min(all.size(), g0 + static_cast<size_t>(S));
                const int G = static_cast<int>(g1 - g0);
                std::vector<std::vector<int32_t>> tid(G);
                std::vector<std::vector<float>> tlg(G), tlse(G);
                std::vector<char> nan(G, 0);
                int maxrows = 0;
                for (int i = 0; i < G; ++i) {
                    const JobB& jb = all[g0 + i];
                    tid[i].resize(static_cast<size_t>(jb.rows) * K);
                    tlg[i].resize(static_cast<size_t>(jb.rows) * K);
                    tlse[i].resize(jb.rows);
                    maxrows = std::max(maxrows, jb.rows);
                    eng.select_slot(i);
                    eng.reset();
                    for (int a = 0; a < jb.co;) {   // the prompt: ordinary prefill chunks
                        const int n = std::min(o.max_tokens, jb.co - a);
                        if (!eng.forward(jb.ids.data() + a, n, 0, nullptr, err)) { std::fprintf(stderr, "forward: %s\n", err.c_str()); return 1; }
                        a += n;
                    }
                }
                eng.select_slot(0);
                std::vector<int> slots_v, toks_v;
                std::vector<float> lgb;
                for (int r = 0; r < maxrows; ++r) {
                    slots_v.clear();
                    toks_v.clear();
                    for (int i = 0; i < G; ++i) if (r < all[g0 + i].rows) { slots_v.push_back(i); toks_v.push_back(all[g0 + i].ids[all[g0 + i].co + r]); }
                    if (!eng.forward_batch(slots_v.data(), toks_v.data(), static_cast<int>(slots_v.size()), &lgb, err)) { std::fprintf(stderr, "forward_batch: %s\n", err.c_str()); return 1; }
                    for (size_t q = 0; q < slots_v.size(); ++q) {
                        const int i = slots_v[q];
                        const float* l = lgb.data() + q * static_cast<size_t>(V);
                        for (int x = 0; x < V && !nan[i]; ++x) if (!std::isfinite(l[x])) nan[i] = 1;
                        topk_row(l, V, K, tid[i].data() + static_cast<size_t>(r) * K, tlg[i].data() + static_cast<size_t>(r) * K, tlse[i][r]);
                    }
                }
                for (int i = 0; i < G; ++i) {
                    const JobB& jb = all[g0 + i];
                    if (!o.out.empty()) {
                        const std::string base = o.out + "/" + jb.id;
                        std::ofstream b(base + ".tf.bin", std::ios::binary);
                        const int32_t hdr[2] = {jb.rows, K};
                        b.write(reinterpret_cast<const char*>(hdr), sizeof hdr);
                        b.write(reinterpret_cast<const char*>(tid[i].data()), tid[i].size() * 4);
                        b.write(reinterpret_cast<const char*>(tlg[i].data()), tlg[i].size() * 4);
                        b.write(reinterpret_cast<const char*>(tlse[i].data()), tlse[i].size() * 4);
                        std::ofstream gj(base + ".gen.json");
                        gj << "{\"nan\": " << (nan[i] ? "true" : "false") << "}\n";
                    }
                    ++n_jobs;
                }
                std::printf("jobs %zu..%zu done through %d batch slots\n", g0, g1 - 1, S);
                std::fflush(stdout);
            }
            std::printf("%d jobs done (batched)\n", n_jobs);
            return 0;
        }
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
