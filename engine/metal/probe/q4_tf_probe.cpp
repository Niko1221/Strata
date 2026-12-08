// metal/probe/q4_tf_probe.cpp - teacher-forced scoring of a token list on the Metal decode window, for the Qwen4 exactness gate
// (phaseA-tests/qwen4/ref q4_drift.py).  Needs the engine's process state only (the window, the PLE table), no server.
//
//   q4_tf_probe <model-metal.gguf> --ple <ple-shard.gguf> --cells N --out DIR --job ID:CONT_OFFSET:ROWS:IDS.txt [--job ...] [--topk K]
//
// IDS.txt is the comma separated full_ids of one probe.  The prompt tokens [0, CONT_OFFSET) go through the prompt chain (no logits);
// then the tokens [CONT_OFFSET, CONT_OFFSET + ROWS) are run in decode windows of up to 8 rows with the head on, and the logits of every row
// are written to DIR/ID.tf.bin in the Ling --jobs layout: int32 P, int32 K; int32 ids[P][K] (descending by logit); float32 logits[P][K];
// float32 lse[P] (logsumexp over the whole vocabulary).  Row j is position CONT_OFFSET + j.  This is teacher forcing by decode windows
// (the engine's own decode path), not one prefill pass; the log says so.
#include "strata/core/session.hpp"
#include "strata/core/geometry.hpp"
#include "strata/core/layer.hpp"
#include "strata/kernels/ngram.hpp"
#include "strata/artifact/gguf_reader.hpp"
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

namespace strata::metal_engine {
void set_model_shard(const char* shard1);
void* window_create();
bool window_init(void* w, const strata::core::ModelGeometry& g, strata::core::SessionState& ss, int max_t, int64_t max_cells, int64_t* n_vocab, std::string& err);
bool window_run(void* w, int T, const int32_t* tokens, int64_t pos0, bool head, int32_t* out, std::string& err);
bool window_commit(void* w, int n_keep, std::string& err);
bool window_copy_logits(void* w, int t, float* host);
void window_reset(const strata::core::SessionState* ss);
bool prompt_run(const int64_t* tokens, int64_t n, int64_t pos0, const float* const* embd_rows,
                const std::function<bool(const float*, int64_t, int64_t, std::string&)>& on_chunk, std::string& err);
}  // namespace strata::metal_engine

namespace strata::metal_engine {
void loop_adapter_set(const char* path, int passes, float cd_omega, bool collapse, float lora_scale);   // loop.inc
void loop_coda_set(const char* sel);                  // loop.inc
}  // namespace strata::metal_engine

namespace {
struct Job { std::string id; int64_t off = 0; int rows = 0; std::string path; };
}

int main(int argc, char** argv) {
    if (argc < 2) { std::fprintf(stderr, "usage: q4_tf_probe <model-metal.gguf> --ple F --cells N --out DIR --job ID:OFF:ROWS:IDS.txt ...\n"); return 2; }
    std::string ple_path, outdir = ".", loop_path, loop_coda = "universal";
    int loop_passes = 2;
    int64_t cells = 8192;
    int K = 256, bench_n = 0;
    std::vector<Job> jobs;
    for (int i = 2; i + 1 < argc; i += 2) {
        const std::string a = argv[i];
        if (a == "--ple") ple_path = argv[i + 1];
        else if (a == "--cells") cells = std::atoll(argv[i + 1]);
        else if (a == "--out") outdir = argv[i + 1];
        else if (a == "--topk") K = std::atoi(argv[i + 1]);
        else if (a == "--bench") bench_n = std::atoi(argv[i + 1]);
        else if (a == "--loop-adapter") loop_path = argv[i + 1];
        else if (a == "--loop-passes") loop_passes = std::atoi(argv[i + 1]);
        else if (a == "--loop-coda") loop_coda = argv[i + 1];
        else if (a == "--job") {
            Job j;
            std::string s = argv[i + 1];
            std::vector<std::string> p;
            std::stringstream ss(s);
            std::string t;
            while (std::getline(ss, t, ':')) p.push_back(t);
            if (p.size() != 4) { std::fprintf(stderr, "bad --job %s\n", s.c_str()); return 2; }
            j.id = p[0]; j.off = std::atoll(p[1].c_str()); j.rows = std::atoi(p[2].c_str()); j.path = p[3];
            jobs.push_back(j);
        } else { std::fprintf(stderr, "unknown argument %s\n", a.c_str()); return 2; }
    }
    setenv("STRATA_METAL_STREAM", "0", 1);
    strata::metal_engine::set_model_shard(argv[1]);
    if (!loop_path.empty()) {   // the looped core (Qwen4-35B-A3B-Loop.safetensors)
        strata::metal_engine::loop_coda_set(loop_coda.c_str());
        strata::metal_engine::loop_adapter_set(loop_path.c_str(), loop_passes, 0.0f, false, 1.0f);
    }
    strata::core::SessionState ss;
    std::string err;
    strata::kernels::PleTable table;
    static float dummy_f[16] = {};
    static uint16_t dummy_h[16] = {};
    static int32_t dummy_i[4] = {-1, -1, -1, -1};
    if (!ple_path.empty()) {
        strata::kernels::PleIoOptions pio;
        if (!table.open(ple_path, err, pio)) { std::printf("PLE table: %s\n", err.c_str()); return 5; }
        ss.ple.table = &table;
        ss.ple.consts = strata::kernels::ple_artifact_consts();
        {   // the model file's own PLE hash constants (generate.cpp does the same); Qwen4's head sizes are not Flash-Next's
            strata::GgufFile mg(argv[1]);
            strata::GgufFile mp(ple_path);
            const std::string pfx = std::string(strata::model_family_arch(strata::core::kCompiledGeometry.family)) + ".";
            auto arr = [&](const char* k, std::vector<uint64_t>& out) {
                const strata::MetaValue* v = mp.get(pfx + k);   // the PLE table's own file first
                if (v == nullptr) v = mg.get(pfx + k);
                if (v == nullptr || v->type != strata::MetaType::ARRAY) return false;
                for (const strata::MetaValue& e : v->items) out.push_back(e.u);
                return true;
            };
            std::vector<uint64_t> pm, pv, po;
            if (arr("ple.layer_multipliers", pm) && arr("ple.head_vocab_sizes", pv) && arr("ple.head_offsets", po)) {
                if (!strata::kernels::ple_consts_from_arrays(pm, pv, po, table.rows(), ss.ple.consts, err)) { std::printf("PLE constants: %s\n", err.c_str()); return 5; }
                std::printf("q4_tf_probe: PLE hash constants from the model file (head 0 vocabulary %llu)\n", (unsigned long long) pv[0]);
            } else {
                std::printf("q4_tf_probe: the model file carries no PLE hash constants: Flash-Next's defaults\n");
            }
        }
        ss.ple.hist = dummy_f; ss.ple.emb_dev = dummy_f; ss.ple.emb_host = dummy_f; ss.ple.scratch = dummy_f;
        ss.ple.token = dummy_i; ss.ple.prev = dummy_i;
        ss.ple.w.key_bf16 = dummy_h; ss.ple.w.value_bf16 = dummy_h; ss.ple.w.norm_key = dummy_f; ss.ple.w.norm_query = dummy_f;
        ss.ple.w.norm_conv = dummy_f; ss.ple.w.conv1d_f16 = dummy_h;
        std::printf("q4_tf_probe: PLE table %s open, %llu rows\n", ple_path.c_str(), (unsigned long long) table.rows());
    } else {
        std::printf("q4_tf_probe: NO PLE table (the model's n-gram block is skipped; not the real model)\n");
    }
    int64_t nv = 0;
    void* w = strata::metal_engine::window_create();
    const auto t0 = std::chrono::steady_clock::now();
    if (!strata::metal_engine::window_init(w, strata::core::kCompiledGeometry, ss, 8, cells, &nv, err)) { std::printf("init failed: %s\n", err.c_str()); return 3; }
    std::printf("q4_tf_probe: init ok, vocabulary %lld, %lld cells, %.0f ms; teacher forcing by decode windows of 8 rows (not one prefill pass)\n",
                (long long) nv, (long long) cells, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
    int64_t last_pos = 0;
    std::vector<float> lg((size_t) nv);
    std::vector<int32_t> idx((size_t) nv);
    for (const Job& j : jobs) {
        std::ifstream in(j.path);
        std::string line;
        std::getline(in, line);
        std::vector<int64_t> ids;
        {
            std::stringstream s2(line);
            std::string tok;
            while (std::getline(s2, tok, ',')) if (!tok.empty()) ids.push_back(std::atoll(tok.c_str()));
        }
        if ((int64_t) ids.size() < j.off + j.rows) { std::printf("%s: only %zu ids for offset %lld + %d rows\n", j.id.c_str(), ids.size(), (long long) j.off, j.rows); return 6; }
        if (j.off + j.rows > cells) { std::printf("%s: %lld cells needed, --cells %lld\n", j.id.c_str(), (long long) (j.off + j.rows), (long long) cells); return 6; }
        const auto t1 = std::chrono::steady_clock::now();
        strata::metal_engine::window_reset(&ss);
        ss.ple_prev[0] = ss.ple_prev[1] = -1;
        if (std::getenv("Q4_TF_WINDOW_PREFILL")) {   // the prompt through decode windows of 8 (a .strata expert source has no prompt-chain MoE yet)
            for (int64_t r0 = 0; r0 < j.off; r0 += 8) {
                const int T = (int) std::min<int64_t>(8, j.off - r0);
                int32_t win[8], out[8] = {};
                for (int t = 0; t < T; ++t) win[t] = (int32_t) ids[(size_t) (r0 + t)];
                if (!strata::metal_engine::window_run(w, T, win, r0, false, out, err) || !strata::metal_engine::window_commit(w, T, err)) { std::printf("%s: prefill window at %lld failed: %s\n", j.id.c_str(), (long long) r0, err.c_str()); return 6; }
            }
        } else if (j.off > 0 && !strata::metal_engine::prompt_run(ids.data(), j.off, 0, nullptr, nullptr, err)) { std::printf("%s: prompt failed: %s\n", j.id.c_str(), err.c_str()); return 6; }
        const double t_pre = std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count();
        std::vector<int32_t> oid((size_t) j.rows * K);
        std::vector<float> olg((size_t) j.rows * K), lse((size_t) j.rows);
        bool nan = false;
        for (int r0 = 0; r0 < j.rows; r0 += 8) {
            const int T = std::min(8, j.rows - r0);
            int32_t win[8], out[8] = {};
            for (int t = 0; t < T; ++t) win[t] = (int32_t) ids[(size_t) (j.off + r0 + t)];
            if (!strata::metal_engine::window_run(w, T, win, j.off + r0, true, out, err)) { std::printf("%s: window at row %d failed: %s\n", j.id.c_str(), r0, err.c_str()); return 7; }
            for (int t = 0; t < T; ++t) {
                if (!strata::metal_engine::window_copy_logits(w, t, lg.data())) { std::printf("%s: no logits row %d\n", j.id.c_str(), r0 + t); return 8; }
                const int r = r0 + t;
                double mx = -1e300;
                for (int64_t v = 0; v < nv; ++v) { if (!std::isfinite(lg[(size_t) v])) nan = true; mx = std::max(mx, (double) lg[(size_t) v]); }
                double sum = 0;
                for (int64_t v = 0; v < nv; ++v) sum += std::exp((double) lg[(size_t) v] - mx);
                lse[(size_t) r] = (float) (mx + std::log(sum));
                std::iota(idx.begin(), idx.end(), 0);
                std::partial_sort(idx.begin(), idx.begin() + K, idx.end(), [&](int32_t a, int32_t b) { return lg[(size_t) a] > lg[(size_t) b] || (lg[(size_t) a] == lg[(size_t) b] && a < b); });
                for (int k = 0; k < K; ++k) { oid[(size_t) r * K + k] = idx[(size_t) k]; olg[(size_t) r * K + k] = lg[(size_t) idx[(size_t) k]]; }
            }
            if (!strata::metal_engine::window_commit(w, T, err)) { std::printf("%s: commit failed: %s\n", j.id.c_str(), err.c_str()); return 9; }
        }
        last_pos = j.off + j.rows;
        std::ofstream f(outdir + "/" + j.id + ".tf.bin", std::ios::binary | std::ios::trunc);
        const int32_t P = j.rows, KK = K;
        f.write((const char*) &P, 4); f.write((const char*) &KK, 4);
        f.write((const char*) oid.data(), (std::streamsize) oid.size() * 4);
        f.write((const char*) olg.data(), (std::streamsize) olg.size() * 4);
        f.write((const char*) lse.data(), (std::streamsize) lse.size() * 4);
        std::ofstream g(outdir + "/" + j.id + ".gen.json");
        g << "{\"id\":\"" << j.id << "\",\"nan\":" << (nan ? "true" : "false") << "}\n";
        std::printf("%s: prompt %lld tokens in %.2f s, %d rows, total %.2f s, nan=%d\n", j.id.c_str(), (long long) j.off, t_pre, j.rows,
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count(), (int) nan);
        std::fflush(stdout);
    }
    if (bench_n > 0) {   // decode speed: single-token windows after the last job's context, the head on (no sampling, no host work beyond the window)
        const int64_t p0 = last_pos;
        int32_t tok = 1000, out = 0;
        std::vector<double> ms;
        for (int i = 0; i < bench_n; ++i) {
            const auto tb = std::chrono::steady_clock::now();
            if (!strata::metal_engine::window_run(w, 1, &tok, p0 + i, true, &out, err) || !strata::metal_engine::window_commit(w, 1, err)) { std::printf("bench window %d failed: %s\n", i, err.c_str()); return 10; }
            ms.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tb).count());
            tok = out;
        }
        std::sort(ms.begin(), ms.end());
        double sum = 0;
        for (double v : ms) sum += v;
        std::printf("q4_tf_probe: bench %d single-token windows at position %lld: median %.2f ms, mean %.2f ms, p90 %.2f ms -> %.1f tok/s (median)\n", bench_n, (long long) p0, ms[ms.size() / 2], sum / ms.size(), ms[(size_t) (ms.size() * 0.9)], 1000.0 / ms[ms.size() / 2]);
    }
    std::printf("q4_tf_probe: ok\n");
    return 0;
}
