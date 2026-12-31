// cli: entry for the Nemotron 3.5 Lightning (nemotron_h_moe) backend.
// src/nemotron/nemotron_main.cpp - entry for the Nemotron 3.5 Lightning (nemotron_h_moe) backend.
// Stage 2: the CPU reference forward (token ids -> logits / greedy tokens) and the CUDA decode path (--gpu);
// the server path (chat template, streaming, tokenizer) comes after the parity gate.
#include "nemotron_engine.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <numeric>
#include <string>
#include <type_traits>
#include <vector>

#include "forward/forward.hpp"
#include "gpu/gpu.hpp"
#include "geometry/geometry.hpp"
#include "http/http.hpp"
#include "serve/serve.hpp"
#include "tokenizer/tokenizer.hpp"
#include "weights/weights.hpp"
#include "strata/artifact/gguf_reader.hpp"

namespace strata::nemotron {

namespace {

void usage() {
    std::printf(
        "strata <model.gguf> [--family-info]   Nemotron 3.5 Lightning (nemotron_h_moe)\n"
        "  --family-info             print the geometry read from the GGUF metadata and exit\n"
        "  --prompt-ids 1,2,3        run the forward over these token ids\n"
        "  --prompt-ids-file FILE    the token ids from a file (whitespace separated)\n"
        "  --max-new N               greedy tokens to generate after the prompt (default 0)\n"
        "  --eos ID                  stop greedy generation at this token id\n"
        "  --logits-out FILE         write the float32 logits after the prompt (n_vocab floats)\n"
        "  --hidden-out FILE         write the float32 trunk output (n_embd floats, before output_norm)\n"
        "  --topk K                  print the top-K logits (id: value) after the prompt\n"
        "  --tokens-out FILE         write the prompt + generated token ids to FILE\n"
        "  --timing                  print per-token wall time\n"
        "  --cuda                    use the CUDA decode path (native_mmvq + fp16 K/V cache + expert slots)\n"
        "  --max-ctx N               K/V cache capacity in tokens for --cuda (default 32768)\n"
        "  --vram-frac F             share of the free VRAM for the expert slots (default 0.93)\n"
        "  --tokenize TEXT           tokenize TEXT with the GGUF's gpt2/pixtral tokenizer and print the ids\n"
        "  --detokenize 1,2,3        print the text of these ids\n"
        "  --http PORT               serve an OpenAI-compatible HTTP API on 127.0.0.1:PORT (CUDA path, greedy)\n"
        "  --thinking-budget N       --http: default reasoning-token cap for requests that name none (0 = off)\n"
        "  --serve                   the engine stdin/stdout line protocol (READY, GEN, T, DONE; serve.server)\n");
}

std::vector<int32_t> parse_ids(const std::string& s) {
    std::vector<int32_t> out;
    size_t i = 0;
    while (i < s.size()) {
        size_t j = s.find(',', i);
        if (j == std::string::npos) j = s.size();
        const std::string part = s.substr(i, j - i);
        if (!part.empty()) out.push_back((int32_t)std::strtol(part.c_str(), nullptr, 10));
        i = j + 1;
    }
    return out;
}

std::vector<int32_t> parse_ids_file(const std::string& path) {
    std::ifstream f(path);
    if (!f) throw std::runtime_error("cannot read " + path);
    std::vector<int32_t> out;
    long v = 0;
    while (f >> v) out.push_back((int32_t)v);
    if (out.empty()) throw std::runtime_error("no token ids in " + path);
    return out;
}

void write_f32(const std::string& path, const float* data, size_t n) {
    std::ofstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot write " + path);
    f.write(reinterpret_cast<const char*>(data), (std::streamsize)(n * sizeof(float)));
}

template <class Fwd>
int run_forward(Fwd& fw, const std::vector<int32_t>& prompt, int max_new, int eos, int topk,
                const std::string& logits_out, const std::string& hidden_out, const std::string& tokens_out,
                bool timing) {
    using clk = std::chrono::steady_clock;
    const auto t0 = clk::now();
    bool split_done = false;
    if constexpr (std::is_same_v<Fwd, GpuForward>) {
        // diagnostic: split the prefill at N (prefill equivalence test A/B)
        if (const char* sa = std::getenv("STRATA_NEMOTRON_SPLIT_AT")) {
            const int nsp = std::atoi(sa);
            if (nsp > 0 && nsp < (int)prompt.size()) {
                fw.step_many(prompt.data(), nsp);
                if (std::getenv("STRATA_NEMOTRON_SPLIT_NOSNAP") == nullptr) fw.save_prefix_snapshot(prompt.data(), nsp);
                if (const char* mo = std::getenv("STRATA_NEMOTRON_LOGITS_MID")) write_f32(mo, fw.logits().data(), fw.logits().size());
                fw.step_many(prompt.data() + nsp, (int)(prompt.size() - nsp));
                split_done = true;
            }
        }
    }
    if constexpr (std::is_same_v<Fwd, GpuForward>) {
        if (!split_done) fw.prefill(prompt.data(), (int64_t)prompt.size(), timing);
        // STRATA_NEMO_VERIFY_DIAG=1: compare the verify batch logits (step_many_verify of two tokens) with the
        // two sequential step() logits from the same post-prompt state - the drafter parity probe
        if (const char* vd = std::getenv("STRATA_NEMO_VERIFY_DIAG")) {
            if (*vd) {
                const int V = (int)fw.logits().size();
                const std::vector<float> l0(fw.logits());
                const int32_t b = (int32_t)(std::max_element(l0.begin(), l0.end()) - l0.begin());
                fw.save_verify_state();
                fw.step(b);
                const std::vector<float> lb(fw.logits());
                const int32_t d = (int32_t)(std::max_element(lb.begin(), lb.end()) - lb.begin());
                fw.step(d);
                const std::vector<float> lab(fw.logits());
                fw.restore_verify_state();
                fw.save_verify_state();
                const int32_t pair[2] = {b, d};
                fw.step_many_verify(pair, 2);
                const std::vector<float>& vl = fw.verify_logits();
                auto cmp = [&](const char* tag, const float* a, const float* c) {
                    int nd = 0, ai = 0, ci = 0;
                    double md = 0.0;
                    for (int i = 0; i < V; ++i) {
                        if (a[i] != c[i]) {
                            ++nd;
                            const double e = std::fabs((double)a[i] - (double)c[i]);
                            if (e > md) md = e;
                        }
                        if (a[i] > a[ai]) ai = i;
                        if (c[i] > c[ci]) ci = i;
                    }
                    std::printf("verify-diag %s: differ %d of %d, maxabs %.3g, argmax seq=%d verify=%d\n", tag, nd, V,
                                md, ai, ci);
                };
                std::printf("verify-diag b=%d d=%d\n", b, d);
                cmp("row0", lb.data(), vl.data());
                cmp("row1", lab.data(), vl.data() + V);
                std::fflush(stdout);
                return 0;
            }
        }
    } else {
        for (size_t i = 0; !split_done && i < prompt.size();) {
            const size_t bn = std::min<size_t>(8192, prompt.size() - i);
            const auto ts = clk::now();
            fw.step_many(prompt.data() + i, (int)bn);
            if (timing) {
                const double dt = std::chrono::duration<double>(clk::now() - ts).count();
                if (bn == 1)
                    std::printf("prompt[%zu] id=%d %.2fs\n", i, prompt[i], dt);
                else
                    std::printf("prompt[%zu..%zu] %zu tok %.2fs (%.1f ms/tok)\n", i, i + bn - 1, bn, dt, dt * 1000.0 / (double)bn);
            }
            i += bn;
        }
    }
    const double total = std::chrono::duration<double>(clk::now() - t0).count();
    if (timing)
        std::printf("prompt total: %.2fs (%zu tokens, %.1f tok/s)\n", total, prompt.size(),
                    (double)prompt.size() / (total > 0.0 ? total : 1.0));
    std::fflush(stdout);
    if constexpr (std::is_same_v<Fwd, GpuForward>) {
        // the write-only batch buffers of the prefill (~3 GB at the 8192 cap) leave room for ~600 more expert
        // slots once the decode starts: the per-token step does not touch them
        if (max_new > 0) {
            fw.resize_batch(64);
            if (timing) {
                std::printf("decode slots: %llu\n", (unsigned long long)fw.slot_count());
                std::fflush(stdout);
            }
        }
    }
    const std::vector<float>& lg = fw.logits();
    if (!logits_out.empty()) write_f32(logits_out, lg.data(), lg.size());
    if (!hidden_out.empty()) write_f32(hidden_out, fw.hidden().data(), fw.hidden().size());
    if (topk > 0) {
        const int k = std::min(topk, (int)lg.size());
        std::vector<int> idx(lg.size());
        std::iota(idx.begin(), idx.end(), 0);
        std::partial_sort(idx.begin(), idx.begin() + k, idx.end(), [&](int a, int b) { return lg[a] > lg[b]; });
        std::printf("top-%d logits after the prompt:\n", k);
        for (int i = 0; i < k; ++i) std::printf("  %6d %+.4f\n", idx[i], lg[idx[i]]);
        std::fflush(stdout);
    }
    std::vector<int32_t> gen;
    // STRATA_NEMO_MTP_TEST=1: after every generated token, run the nextn (MTP) block on it and count how
    // often its draft equals the token the trunk actually picks next (accuracy check for the draft path)
    bool mtp_test = false;
    if constexpr (std::is_same_v<Fwd, GpuForward>) mtp_test = std::getenv("STRATA_NEMO_MTP_TEST") != nullptr && fw.has_nextn();
    int32_t mtp_draft = -1;
    int mtp_agree = 0, mtp_tot = 0;
    for (int step = 0; step < max_new; ++step) {
        const int32_t best = (int32_t)(std::max_element(lg.begin(), lg.end()) - lg.begin());
        if (mtp_draft >= 0) { ++mtp_tot; if (mtp_draft == best) ++mtp_agree; }
        gen.push_back(best);
        std::printf("gen[%d] id=%d\n", step, best);
        std::fflush(stdout);
        if (eos >= 0 && best == eos) break;
        if (step + 1 < max_new) {
            if constexpr (std::is_same_v<Fwd, GpuForward>) {
                if (mtp_test) mtp_draft = fw.nextn_draft(best);
            }
            const auto ts = clk::now();
            fw.step(best);
            if (step == 0) {
                if (const char* so = std::getenv("STRATA_NEMOTRON_LOGITS_STEP1")) write_f32(so, fw.logits().data(), fw.logits().size());
            }
            if (timing)
                std::printf("gen[%d] step %.2fs\n", step, std::chrono::duration<double>(clk::now() - ts).count());
        }
    }
    if (mtp_test)
        std::fprintf(stderr, "strata nemotron: MTP draft agreed %d of %d\n", mtp_agree, mtp_tot);
    if (!tokens_out.empty()) {
        std::ofstream tf(tokens_out);
        if (!tf) throw std::runtime_error("cannot write " + tokens_out);
        for (size_t i = 0; i < prompt.size(); ++i) tf << prompt[i] << (i + 1 < prompt.size() ? " " : "");
        for (int32_t t : gen) tf << " " << t;
        tf << "\n";
    }
    return 0;
}

}  // namespace

int run(int argc, char** argv) {
    std::string path;
    bool info = false;
    std::string prompt_ids_arg, prompt_file, logits_out, hidden_out, tokens_out;
    int max_new = 0, eos = -1, topk = 0;
    bool timing = false, gpu = false;
    int64_t max_ctx = 32768;
    double vram_frac = 0.98;
    std::string tokenize_text, detokenize_ids;
    int serve_port = 0;
    int thinking_budget = 0;
    bool serve_stdin = false;
    bool bench_gpu = false;
    bool have_prompt = false;
    for (int i = 1; i < argc; ++i) {
        const char* a = argv[i];
        auto next = [&](const char* what) -> std::string {
            if (i + 1 >= argc) throw std::runtime_error(std::string("missing value for ") + what);
            return argv[++i];
        };
        try {
            if (std::strcmp(a, "--family-info") == 0 || std::strcmp(a, "--info") == 0) info = true;
            else if (std::strcmp(a, "--help") == 0 || std::strcmp(a, "-h") == 0) { usage(); return 0; }
            else if (std::strcmp(a, "--model") == 0) path = next("--model");
            else if (std::strcmp(a, "--prompt-ids") == 0) { prompt_ids_arg = next("--prompt-ids"); have_prompt = true; }
            else if (std::strcmp(a, "--prompt-ids-file") == 0) { prompt_file = next("--prompt-ids-file"); have_prompt = true; }
            else if (std::strcmp(a, "--max-new") == 0) max_new = std::atoi(next("--max-new").c_str());
            else if (std::strcmp(a, "--eos") == 0) eos = std::atoi(next("--eos").c_str());
            else if (std::strcmp(a, "--topk") == 0) topk = std::atoi(next("--topk").c_str());
            else if (std::strcmp(a, "--logits-out") == 0) logits_out = next("--logits-out");
            else if (std::strcmp(a, "--hidden-out") == 0) hidden_out = next("--hidden-out");
            else if (std::strcmp(a, "--tokens-out") == 0) tokens_out = next("--tokens-out");
            else if (std::strcmp(a, "--timing") == 0) timing = true;
            else if (std::strcmp(a, "--cuda") == 0) gpu = true;
            else if (std::strcmp(a, "--max-ctx") == 0) max_ctx = std::atoll(next("--max-ctx").c_str());
            else if (std::strcmp(a, "--vram-frac") == 0) vram_frac = std::atof(next("--vram-frac").c_str());
            else if (std::strcmp(a, "--tokenize") == 0) tokenize_text = next("--tokenize");
            else if (std::strcmp(a, "--detokenize") == 0) detokenize_ids = next("--detokenize");
            else if (std::strcmp(a, "--http") == 0) serve_port = std::atoi(next("--http").c_str());
            else if (std::strcmp(a, "--thinking-budget") == 0) thinking_budget = std::atoi(next("--thinking-budget").c_str());
            else if (std::strcmp(a, "--serve") == 0) serve_stdin = true;
            else if (std::strcmp(a, "--bench-gpu") == 0) bench_gpu = true;
            else if (a[0] != '-' && path.empty()) path = a;
            else { std::fprintf(stderr, "strata nemotron_h_moe: unknown argument %s\n", a); return 2; }
        } catch (const std::exception& e) {
            std::fprintf(stderr, "strata nemotron_h_moe: %s\n", e.what());
            return 2;
        }
    }
    if (path.empty()) {
        std::fprintf(stderr, "strata nemotron_h_moe: no model path given (a Nemotron 3.5 Lightning GGUF)\n");
        return 2;
    }
    if (serve_port > 0) return run_http(path, serve_port, max_ctx, vram_frac, thinking_budget);
    try {
        const GgufFile f(path);
        const std::string err = check_architecture(f);
        if (!err.empty()) {
            std::fprintf(stderr, "strata nemotron_h_moe: %s\n", err.c_str());
            return 2;
        }
        Geometry g;
        const std::string gerr = read_geometry(f, g);
        if (!gerr.empty()) {
            std::fprintf(stderr, "strata nemotron_h_moe: %s\n", gerr.c_str());
            return 2;
        }
        if (!tokenize_text.empty() || !detokenize_ids.empty()) {
            Tokenizer tk;
            const std::string terr = tk.init(f);
            if (!terr.empty()) {
                std::fprintf(stderr, "strata nemotron_h_moe: %s\n", terr.c_str());
                return 2;
            }
            if (!tokenize_text.empty()) {
                const std::vector<int32_t> ids = tk.encode(tokenize_text);
                std::printf("ids (%zu):", ids.size());
                for (size_t i = 0; i < ids.size(); ++i) std::printf("%s%d", i ? "," : "", ids[i]);
                std::printf("\n");
            }
            if (!detokenize_ids.empty()) {
                const std::string d = tk.decode(parse_ids(detokenize_ids));
                std::printf("text: %s\n", d.c_str());
            }
            return 0;
        }
        if (!serve_stdin && !bench_gpu && (info || (!have_prompt && max_new == 0))) {
            std::fputs(summary(g).c_str(), stdout);
            if (!info) std::printf("  (stage 2: --prompt-ids runs the CPU reference forward, --cuda the CUDA decode path)\n");
            return 0;
        }
        Weights w;
        const std::string werr = bind_weights(f, g, w);
        if (!werr.empty()) {
            std::fprintf(stderr, "strata nemotron_h_moe: weights: %s\n", werr.c_str());
            return 2;
        }
        if (bench_gpu) { gpu_microbench(g, w, 100); return 0; }
        if (serve_stdin) return run_serve(f, g, w, max_ctx, vram_frac);
        std::vector<int32_t> prompt = parse_ids(prompt_ids_arg);
        if (!prompt_file.empty()) prompt = parse_ids_file(prompt_file);
        if (prompt.empty()) {
            std::fprintf(stderr, "strata nemotron_h_moe: --prompt-ids is empty\n");
            return 2;
        }
        if (gpu) {
            GpuForward gf;
            std::string gpu_err;
            // the prefill buffers follow the prompt size: short prompts leave VRAM for the expert slots
            {
                int64_t pc = (int64_t) prompt.size();
                if (pc < 1024) pc = 1024;
                if (pc > 8192) pc = 8192;
                gf.set_batch_cap((int) pc);
            }
            if (!gf.init(g, w, max_ctx, vram_frac, gpu_err)) {
                std::fprintf(stderr, "strata nemotron_h_moe: %s\n", gpu_err.c_str());
                return 2;
            }
            std::printf("%s\n", gf.vram_report().c_str());
            std::fflush(stdout);
            const int rc = run_forward(gf, prompt, max_new, eos, topk, logits_out, hidden_out, tokens_out, timing);
            std::printf("gpu stats: hits %llu misses %llu slots %llu\n", (unsigned long long)gf.hits(),
                        (unsigned long long)gf.misses(), (unsigned long long)gf.slot_count());
            return rc;
        }
        Forward fw;
        fw.init(g, w);
        return run_forward(fw, prompt, max_new, eos, topk, logits_out, hidden_out, tokens_out, timing);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "strata nemotron_h_moe: %s\n", e.what());
        std::fflush(stderr);
        return 2;
    } catch (...) {
        std::fprintf(stderr, "strata nemotron_h_moe: unknown exception\n");
        std::fflush(stderr);
        return 98;
    }
}

}  // namespace strata::nemotron
