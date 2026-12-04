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
//   --mtp MTP.strata [--spec K]         speculative decoding (K drafts per round, 1..3, default 2) for --ids ... --gen N (greedy: the ids are the plain greedy ones)
//   --prompts FILE --gen N [--mtp ...]  one comma-separated id list per line: plain greedy, then (with --mtp) speculative, compared, with tok/s and the acceptance per step
// Options: --max-tokens N (256) --max-ctx N (8192) --device N --top K (256) --capture-dir DIR --version
#include "strata/ling32/ling32_json.hpp"
#include "strata/q4lite/q4_file.hpp"

#include "q4_engine.hpp"
#include "q4_mtp.hpp"
#include "strata/kernels/ngram.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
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
    std::string model, ple, ids_csv, jobs, out, capture_dir, mtp, prompts;
    int gen = 0, max_tokens = 256, max_ctx = 8192, device = 0, top = 256, spec = 2;
    bool info = false, version = false, capture = false, nan_check = true, profile = false;
};

std::vector<int> parse_ids(const std::string& s) {
    std::vector<int> v;
    std::stringstream ss(s);
    std::string tok;
    while (std::getline(ss, tok, ',')) if (!tok.empty()) v.push_back(std::atoi(tok.c_str()));
    return v;
}

bool parse_args(int argc, char** argv, Opts& o) {
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> const char* { return i + 1 < argc ? argv[++i] : ""; };
        if (a == "--model") o.model = next();
        else if (a == "--ple-gguf") o.ple = next();
        else if (a == "--ids") o.ids_csv = next();
        else if (a == "--gen") o.gen = std::atoi(next());
        else if (a == "--mtp") o.mtp = next();
        else if (a == "--spec") o.spec = std::atoi(next());
        else if (a == "--prompts") o.prompts = next();
        else if (a == "--jobs") o.jobs = next();
        else if (a == "--out") o.out = next();
        else if (a == "--max-tokens") o.max_tokens = std::atoi(next());
        else if (a == "--max-ctx") o.max_ctx = std::atoi(next());
        else if (a == "--device") o.device = std::atoi(next());
        else if (a == "--top") o.top = std::atoi(next());
        else if (a == "--capture-dir") { o.capture_dir = next(); o.capture = true; }
        else if (a == "--info") o.info = true;
        else if (a == "--profile") o.profile = true;
        else if (a == "--version") o.version = true;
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
    if (o.version) { std::printf("strata-q4-lite %s\n", Q4LITE_VERSION); return 0; }
    if (o.model.empty()) { std::fprintf(stderr, "usage: strata-q4-lite --model FILE.strata [--ple-gguf PLE.gguf] (--ids ... | --jobs ... --out DIR | --info)\n"); return 2; }
    std::string err;
    Q4File f;
    if (!f.open(o.model, err)) { std::fprintf(stderr, "open: %s\n", err.c_str()); return 1; }
    const Manifest& man = f.man();
    std::printf("model %s tier %s format %s geometry %s, %zu trunk tensors\n", man.model_name.c_str(), man.tier.c_str(), man.format.c_str(), man.geometry.c_str(), man.trunk.size());
    if (o.info) {
        std::string derr;
        const bool dok = f.validate_directory(derr);
        std::printf("expert directory: %s%s\n", dok ? "ok" : "BAD: ", dok ? "" : derr.c_str());
        return dok ? 0 : 1;
    }

    GpuModel model;
    LoadOptions lo;
    lo.device = o.device;
    lo.reserve_bytes = 2ull << 30;
    if (!model.load(f, lo, err)) { std::fprintf(stderr, "load: %s\n", err.c_str()); return 1; }
    if (!std::getenv("STRATA_Q4_NO_PACK") && !model.build_packed_s8(1ull << 30, err)) { std::fprintf(stderr, "pack: %s\n", err.c_str()); return 1; }
    std::printf("%s, packed S8 copies %.2f GiB\n", model.report().c_str(), model.packed_bytes / 1073741824.0);

    strata::kernels::PleTable ple;
    if (!o.ple.empty()) {
        strata::kernels::PleIoOptions io;
        if (!ple.open(o.ple, err, io)) { std::fprintf(stderr, "PLE open: %s\n", err.c_str()); return 1; }
        std::printf("PLE table %s: %llu rows\n", ple.format(), static_cast<unsigned long long>(ple.rows()));
    }
    EngineOptions eo;
    eo.max_tokens = o.max_tokens;
    eo.max_ctx = o.max_ctx;
    eo.device = o.device;
    eo.capture = o.capture;
    eo.profile = o.profile || std::getenv("STRATA_Q4_PROFILE") != nullptr;
    Q4Engine eng;
    if (!eng.init(model, eo, o.ple.empty() ? nullptr : &ple, err)) { std::fprintf(stderr, "engine: %s\n", err.c_str()); return 1; }

    const int V = model.cfg.V;
    Q4Mtp mtp;
    const bool use_mtp = !o.mtp.empty();
    if (use_mtp) {
        Q4File mf;
        if (!mf.open(o.mtp, err)) { std::fprintf(stderr, "MTP open: %s\n", err.c_str()); return 1; }
        if (!mtp.load(mf, o.device, err)) { std::fprintf(stderr, "MTP load: %s\n", err.c_str()); return 1; }
        if (!mtp.init(model, eo, eng.stream(), err)) { std::fprintf(stderr, "MTP init: %s\n", err.c_str()); return 1; }
        mtp.profile = eo.profile;
        std::printf("%s\n", mtp.report().c_str());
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
                if (!eng.forward(ids.data() + done, n, last ? 1 : 0, nullptr, err, last ? &cur : nullptr)) { std::fprintf(stderr, "forward: %s\n", err.c_str()); return 1; }
                done += n;
            }
            const double pf = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            if (eo.profile) eng.profile_report(true);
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
            if (!spec_generate_greedy(eng, mtp, ids.data(), static_cast<int>(ids.size()), o.gen, o.spec, sout, st, err)) { std::fprintf(stderr, "spec: %s\n", err.c_str()); return 1; }
            const double sp = std::chrono::duration<double>(std::chrono::steady_clock::now() - t2).count() - st.total_ms / 1000.0;
            size_t first_diff = 0;
            while (first_diff < out.size() && first_diff < sout.size() && out[first_diff] == sout[first_diff]) ++first_diff;
            if (eo.profile) std::printf("MTP profile:\n%s", mtp.profile_report(true).c_str());
            if (eo.profile) std::printf("spec profile (prefill chunks + verify windows):\n%s", eng.profile_report(true).c_str());
            const bool same = out == sout;
            std::printf("  spec K=%d: %ld tokens, %ld rounds (%.2f tok/round), decode %.2f s (%.2f tok/s; verify %.1f ms/round, mtp %.1f ms/round), prefill+mtp %.2f s -> %s",
                        o.spec, st.emitted, st.rounds, st.rounds ? (st.emitted - 1.0) / st.rounds : 0.0, st.total_ms / 1000.0, (st.emitted - 1) / std::max(1e-9, st.total_ms / 1000.0),
                        st.rounds ? st.verify_ms / st.rounds : 0.0, st.rounds ? st.mtp_ms / st.rounds : 0.0, sp, same ? "IDENTICAL" : "DIFFERENT");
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
                if (!eng.forward(ids.data() + a, n, nl, nl ? &lg : nullptr, err)) { std::fprintf(stderr, "forward: %s\n", err.c_str()); return 1; }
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
            std::printf("job %s: %d tokens, %.1f s%s\n", id.c_str(), P, s, nan ? " NAN" : "");
            std::fflush(stdout);
            ++n_jobs;
        }
        std::printf("%d jobs done\n", n_jobs);
        return 0;
    }
    std::fprintf(stderr, "nothing to do: give --ids or --jobs\n");
    return 2;
}
