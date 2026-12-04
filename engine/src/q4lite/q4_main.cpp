// src/q4lite/q4_main.cpp - strata-q4-lite: the Qwen4-35B-A3B .strata engine.
//
//   strata-q4-lite --model Qwen4-35B-A3B-Compact.strata --ple-gguf Qwen4-35B-A3B-PLE-Q4.gguf [options] MODE
//
// MODE:
//   --selfcheck                         Gate G1: verify Section 5 (S5) codec vectors on CPU + GPU (< 1e-6)
//   --ple-check [PLE2.gguf]             Gate G2: verify PLE-Q4 / PLE-Q8_0 16-row n-gram gather parity
//   --ids 1,2,3 [--gen N]               greedy continuation of the token ids (prints ids)
//   --jobs jobs.jsonl --out DIR         teacher-forced golden run (Gate G4)
//   --bench-ctx 4096,32768,65536,131072 [--bench-gen 128]   prefill & decode speed benchmark
//   --info                              print the file's tiers / codes and exit
// Options: --max-tokens N (256) --max-ctx N (8192) --device N --top K (256) --capture-dir DIR --version
#include "strata/ling32/ling32_json.hpp"
#include "strata/ling32/ling32_sk.hpp"
#include "strata/q4lite/q4_file.hpp"

#include "q4_engine.hpp"
#include "q4_moe.hpp"
#include "q4_moe_cpu.hpp"
#include "strata/kernels/ngram.hpp"

#include <cuda_runtime.h>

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
    std::string model, ple, ple2, ids_csv, jobs, out, capture_dir, bench_ctx_csv;
    int gen = 0, max_tokens = 256, max_ctx = 8192, device = 0, top = 256, bench_gen = 64;
    bool info = false, version = false, capture = false, nan_check = true, selfcheck = false, ple_check = false;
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
        else if (a == "--ple-check") {
            o.ple_check = true;
            if (i + 1 < argc && argv[i + 1][0] != '-') o.ple2 = next();
        }
        else if (a == "--selfcheck") o.selfcheck = true;
        else if (a == "--ids") o.ids_csv = next();
        else if (a == "--gen") o.gen = std::atoi(next());
        else if (a == "--jobs") o.jobs = next();
        else if (a == "--out") o.out = next();
        else if (a == "--bench-ctx") o.bench_ctx_csv = next();
        else if (a == "--bench-gen") o.bench_gen = std::atoi(next());
        else if (a == "--max-tokens") o.max_tokens = std::atoi(next());
        else if (a == "--max-ctx") o.max_ctx = std::atoi(next());
        else if (a == "--device") o.device = std::atoi(next());
        else if (a == "--top") o.top = std::atoi(next());
        else if (a == "--capture-dir") { o.capture_dir = next(); o.capture = true; }
        else if (a == "--info") o.info = true;
        else if (a == "--version") o.version = true;
        else { std::fprintf(stderr, "strata-q4-lite: unknown option %s\n", a.c_str()); return false; }
    }
    return true;
}

void write_f32(const std::string& path, const std::vector<float>& v) {
    std::ofstream f(path, std::ios::binary);
    f.write(reinterpret_cast<const char*>(v.data()), static_cast<std::streamsize>(v.size() * sizeof(float)));
}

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

// Gate G1: Section 5 (S5) codec & FWHT-128 selfcheck across CPU and GPU (codes 1..8 incl. S1.5 & S2_E8P)
int run_selfcheck(const Q4File& f, int device) {
    std::string err;
    std::vector<uint8_t> s5;
    if (!f.reader().read_section(5, s5, err)) {
        std::fprintf(stderr, "selfcheck: cannot read Section 5: %s\n", err.c_str());
        return 1;
    }
    if (s5.size() < 4) { std::fprintf(stderr, "selfcheck: Section 5 is empty\n"); return 1; }
    if (cudaSetDevice(device) != cudaSuccess || !gpu::moe_init(device)) {
        std::fprintf(stderr, "selfcheck: GPU init failed on device %d\n", device);
        return 1;
    }
    if (const TensorInfo* te8 = f.man().find("sq.e8p_tables")) {
        if (te8->bytes == 2048) {
            std::vector<uint8_t> raw_e8;
            if (f.read_tensor(*te8, 1, raw_e8, err)) gpu::moe_set_e8p_table(raw_e8.data());
        }
    }
    uint32_t jl = 0;
    std::memcpy(&jl, s5.data(), 4);
    if (4ull + jl > s5.size()) { std::fprintf(stderr, "selfcheck: Section 5 header truncated\n"); return 1; }
    const strata::ling32::json::JVal hdr = strata::ling32::json::json_parse(std::string(reinterpret_cast<const char*>(s5.data()) + 4, jl));
    const uint8_t* blob = s5.data() + 4 + jl;
    const size_t blob_len = s5.size() - 4 - jl;
    const size_t x_off = static_cast<size_t>(hdr.at("x_offset").i());
    const auto& recs = hdr.at("records").a;
    if (recs.empty()) { std::fprintf(stderr, "selfcheck: Section 5 has no records\n"); return 1; }
    const size_t n0 = static_cast<size_t>(recs[0].at("n_elems").i());
    if (x_off + n0 * 4 > blob_len) { std::fprintf(stderr, "selfcheck: x vector out of bounds\n"); return 1; }

    std::vector<float> x(n0), xh_cpu(n0), xh_gpu(n0);
    std::memcpy(x.data(), blob + x_off, n0 * 4);
    cpu::fwht128(x.data(), xh_cpu.data(), static_cast<int>(n0));

    float *d_x = nullptr, *d_xh = nullptr, *d_w = nullptr, *d_dot = nullptr;
    gpu::Q8Blk *d_xq = nullptr, *d_xhq = nullptr;
    uint8_t* d_enc = nullptr;
    cudaMalloc(&d_x, n0 * sizeof(float));
    cudaMalloc(&d_xh, n0 * sizeof(float));
    cudaMalloc(&d_w, n0 * sizeof(float));
    cudaMalloc(&d_dot, 4 * sizeof(float));
    cudaMalloc(&d_xq, (n0 / 64) * sizeof(gpu::Q8Blk));
    cudaMalloc(&d_xhq, (n0 / 64) * sizeof(gpu::Q8Blk));
    cudaMalloc(&d_enc, n0 * 2);
    cudaMemcpy(d_x, x.data(), n0 * sizeof(float), cudaMemcpyHostToDevice);
    gpu::fwht128(d_x, d_xh, 1, static_cast<int>(n0), nullptr);
    gpu::quant_q8(d_x, d_xq, 1, static_cast<int>(n0), false, nullptr);
    gpu::quant_q8(d_x, d_xhq, 1, static_cast<int>(n0), true, nullptr);
    cudaDeviceSynchronize();
    cudaMemcpy(xh_gpu.data(), d_xh, n0 * sizeof(float), cudaMemcpyDeviceToHost);

    double max_fwht_diff = 0.0;
    for (size_t i = 0; i < n0; ++i) max_fwht_diff = std::max(max_fwht_diff, static_cast<double>(std::fabs(xh_cpu[i] - xh_gpu[i])));

    bool all_ok = max_fwht_diff < 1e-6;
    double worst_rel = 0.0;
    for (const auto& r : recs) {
        const int code = static_cast<int>(r.at("code_id").i());
        const size_t n = static_cast<size_t>(r.at("n_elems").i());
        const size_t eo = static_cast<size_t>(r.at("enc_offset").i());
        const size_t eb = static_cast<size_t>(r.at("enc_bytes").i());
        const size_t dof = static_cast<size_t>(r.at("dec_f16_offset").i());
        const int sbb = sb_bytes(code);
        if (!sbb || n != n0 || (n % 256) != 0 || eb != (n / 256) * sbb) {
            std::printf("  code %d: SKIPPED (unsupported or malformed)\n", code);
            continue;
        }
        std::vector<float> w_cpu(n), w_gpu(n);
        cpu::decode_row(code, blob + eo, static_cast<int>(n), w_cpu.data());
        cudaMemcpy(d_enc, blob + eo, eb, cudaMemcpyHostToDevice);
        gpu::debug::decode_sb(code, d_enc, static_cast<int>(n / 256), d_w, nullptr);
        float dot_gpu_f = 0, dot_gpu_h = 0, dot_gpu_q8 = 0, dot_gpu_hq8 = 0;
        gpu::debug::dot_rows(code, d_enc, 1, static_cast<int>(n), d_x, nullptr, d_dot, nullptr);
        gpu::debug::dot_rows(code, d_enc, 1, static_cast<int>(n), d_xh, nullptr, d_dot + 1, nullptr);
        gpu::debug::dot_rows(code, d_enc, 1, static_cast<int>(n), nullptr, d_xq, d_dot + 2, nullptr);
        gpu::debug::dot_rows(code, d_enc, 1, static_cast<int>(n), nullptr, d_xhq, d_dot + 3, nullptr);
        cudaDeviceSynchronize();
        cudaMemcpy(w_gpu.data(), d_w, n * sizeof(float), cudaMemcpyDeviceToHost);
        float hd[4] = {};
        cudaMemcpy(hd, d_dot, sizeof hd, cudaMemcpyDeviceToHost);
        dot_gpu_f = hd[0]; dot_gpu_h = hd[1]; dot_gpu_q8 = hd[2]; dot_gpu_hq8 = hd[3];

        int ulp_bad = 0;
        double max_dec_gpu_cpu = 0.0, mag = 0.0, mag_h = 0.0;
        for (size_t i = 0; i < n; ++i) {
            uint16_t fh;
            std::memcpy(&fh, blob + dof + 2 * i, 2);
            const int d = std::abs(static_cast<int>(strata::ling32::f32_to_f16_bits(w_gpu[i])) - static_cast<int>(fh));
            if (d > 1) ++ulp_bad;
            max_dec_gpu_cpu = std::max(max_dec_gpu_cpu, static_cast<double>(std::fabs(w_gpu[i] - w_cpu[i])));
            mag += std::fabs(static_cast<double>(w_gpu[i]) * x[i]);
            mag_h += std::fabs(static_cast<double>(w_gpu[i]) * xh_cpu[i]);
        }
        const double ref_dot = r.at("dot_f32").f();
        const double ref_h = r.at("dot_fwht128").f();
        const double rel_f = std::fabs(static_cast<double>(dot_gpu_f) - ref_dot) / (mag + 1e-30);
        const double rel_h = std::fabs(static_cast<double>(dot_gpu_h) - ref_h) / (mag_h + 1e-30);
        const float cpu_q8 = [&]() {
            std::vector<cpu::Q8Block> cq(n / 64), chq(n / 64);
            cpu::quant_q8(x.data(), cq.data(), static_cast<int>(n));
            return cpu::dot_row_q8(code, blob + eo, static_cast<int>(n), cq.data());
        }();
        const double rel_q8_vs_cpu = std::fabs(static_cast<double>(dot_gpu_q8) - cpu_q8) / (mag + 1e-30);
        const double err_max = std::max({rel_f, rel_h, max_dec_gpu_cpu, rel_q8_vs_cpu});
        worst_rel = std::max(worst_rel, err_max);
        const bool ok = (ulp_bad == 0) && (rel_f < 1e-6) && (rel_h < 1e-6) && (max_dec_gpu_cpu == 0.0) && (rel_q8_vs_cpu < 1e-6);
        all_ok = all_ok && ok;
        std::printf("  S5 code %d (n=%zu): gpu_vs_cpu_dec=%.2e ulp>1=%d rel_dot=%.2e rel_fwht=%.2e q8_vs_cpu=%.2e [%s]\n",
                    code, n, max_dec_gpu_cpu, ulp_bad, rel_f, rel_h, rel_q8_vs_cpu, ok ? "PASS" : "FAIL");
    }
    cudaFree(d_x); cudaFree(d_xh); cudaFree(d_w); cudaFree(d_dot); cudaFree(d_xq); cudaFree(d_xhq); cudaFree(d_enc);
    std::printf("SELFCHECK %s: fwht_diff=%.2e worst_err=%.2e\n", all_ok ? "PASS" : "FAIL", max_fwht_diff, worst_rel);
    return all_ok ? 0 : 1;
}

// Gate G2: PLE-Q4 / PLE-Q8_0 16-row gather parity & DirectFile sanity check
int run_ple_check(const Q4Cfg& c, const std::string& p1_path, const std::string& p2_path) {
    std::string err;
    strata::kernels::PleTable t1, t2;
    strata::kernels::PleIoOptions io;
    if (!t1.open(p1_path, err, io)) { std::fprintf(stderr, "PLE1 open failed: %s\n", err.c_str()); return 1; }
    std::printf("PLE1 %s: format=%s rows=%llu\n", p1_path.c_str(), t1.format(), static_cast<unsigned long long>(t1.rows()));
    const bool has_t2 = !p2_path.empty();
    if (has_t2) {
        if (!t2.open(p2_path, err, io)) { std::fprintf(stderr, "PLE2 open failed: %s\n", err.c_str()); return 1; }
        std::printf("PLE2 %s: format=%s rows=%llu\n", p2_path.c_str(), t2.format(), static_cast<unsigned long long>(t2.rows()));
        if (t1.rows() != t2.rows()) { std::fprintf(stderr, "PLE row count mismatch!\n"); return 1; }
    }
    PleHash hash;
    hash.init(c.ngram, c.ngram_heads, c.ngram_vocab_base, c.V, c.ngram_seed, 0, c.eos_id);
    const int ids[8] = {151644, 872, 198, 3838, 374, 279, 6722, 315};
    int32_t ctx[2] = {c.eos_id, c.eos_id};
    const int nh = c.ngram_heads * (c.ngram - 1);   // 16 rows/token
    std::vector<uint32_t> rows(8 * nh);
    hash.rows(ids, 8, ctx, rows.data());
    for (uint32_t r : rows) {
        if (r >= t1.rows()) { std::fprintf(stderr, "PLE hash row %u >= table rows %llu\n", r, static_cast<unsigned long long>(t1.rows())); return 1; }
    }
    std::vector<float> e1(8 * c.ple_dim), e1_rep(8 * c.ple_dim);
    if (!t1.gather_batch(rows.data(), 8, e1.data(), err)) { std::fprintf(stderr, "PLE1 gather: %s\n", err.c_str()); return 1; }
    // Verify single-token 16-row gather matches batch gather bit-for-bit
    for (int t = 0; t < 8; ++t) {
        if (!t1.gather_batch(rows.data() + t * nh, 1, e1_rep.data() + t * c.ple_dim, err)) { std::fprintf(stderr, "PLE1 single gather: %s\n", err.c_str()); return 1; }
    }
    double max_rep = 0.0;
    bool finite_ok = true;
    for (size_t i = 0; i < e1.size(); ++i) {
        if (!std::isfinite(e1[i])) finite_ok = false;
        max_rep = std::max(max_rep, static_cast<double>(std::fabs(e1[i] - e1_rep[i])));
    }
    double cos12 = 1.0, rmse12 = 0.0;
    if (has_t2) {
        std::vector<float> e2(8 * c.ple_dim);
        if (!t2.gather_batch(rows.data(), 8, e2.data(), err)) { std::fprintf(stderr, "PLE2 gather: %s\n", err.c_str()); return 1; }
        double dot = 0, n1 = 0, n2 = 0, se = 0;
        for (size_t i = 0; i < e1.size(); ++i) {
            if (!std::isfinite(e2[i])) finite_ok = false;
            dot += static_cast<double>(e1[i]) * e2[i];
            n1 += static_cast<double>(e1[i]) * e1[i];
            n2 += static_cast<double>(e2[i]) * e2[i];
            const double d = static_cast<double>(e1[i]) - e2[i];
            se += d * d;
        }
        cos12 = dot / (std::sqrt(n1 * n2) + 1e-30);
        rmse12 = std::sqrt(se / e1.size());
    }
    const bool ok = finite_ok && max_rep == 0.0 && (!has_t2 || cos12 > 0.985);
    std::printf("PLE-CHECK %s: 16-row single_vs_batch_diff=%.2e finite=%d cos_q4_vs_q8=%.6f rmse=%.6f\n",
                ok ? "PASS" : "FAIL", max_rep, finite_ok ? 1 : 0, cos12, rmse12);
    return ok ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) {
    Opts o;
    if (!parse_args(argc, argv, o)) return 2;
    if (o.version) { std::printf("strata-q4-lite %s\n", Q4LITE_VERSION); return 0; }
    if (o.model.empty()) {
        std::fprintf(stderr, "usage: strata-q4-lite --model FILE.strata [--ple-gguf PLE.gguf] (--selfcheck | --ple-check [PLE2] | --ids ... | --jobs ... --out DIR | --bench-ctx ... | --info)\n");
        return 2;
    }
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
    if (o.selfcheck) return run_selfcheck(f, o.device);
    if (o.ple_check) {
        if (o.ple.empty()) { std::fprintf(stderr, "--ple-check requires --ple-gguf PATH\n"); return 2; }
        return run_ple_check(f.cfg(), o.ple, o.ple2);
    }

    GpuModel model;
    LoadOptions lo;
    lo.device = o.device;
    lo.reserve_bytes = 1536ull << 20;
    if (!model.load(f, lo, err)) { std::fprintf(stderr, "load: %s\n", err.c_str()); return 1; }
    std::printf("%s\n", model.report().c_str());

    strata::kernels::PleTable ple;
    if (!o.ple.empty()) {
        strata::kernels::PleIoOptions io;
        if (!ple.open(o.ple, err, io)) { std::fprintf(stderr, "PLE open: %s\n", err.c_str()); return 1; }
        std::printf("PLE table %s: %llu rows\n", ple.format(), static_cast<unsigned long long>(ple.rows()));
    }

    if (!o.bench_ctx_csv.empty()) {
        std::vector<int> ctxs = parse_ids(o.bench_ctx_csv);
        const int max_c = *std::max_element(ctxs.begin(), ctxs.end());
        EngineOptions eo;
        eo.max_tokens = o.max_tokens;
        eo.max_ctx = std::max(o.max_ctx, max_c + o.bench_gen + 64);
        eo.logits_rows = 16;
        eo.device = o.device;
        Q4Engine eng;
        if (!eng.init(model, eo, o.ple.empty() ? nullptr : &ple, err)) { std::fprintf(stderr, "engine: %s\n", err.c_str()); return 1; }
        size_t free_b = 0, total_b = 0;
        cudaMemGetInfo(&free_b, &total_b);
        std::printf("VRAM ready: %.2f / %.2f GiB used (max_ctx=%d, chunk=%d)\n",
                    (total_b - free_b) / 1073741824.0, total_b / 1073741824.0, eo.max_ctx, eo.max_tokens);

        const int V = model.cfg.V;
        // Warmup 1 chunk + 4 decode steps
        {
            std::vector<int> warm(std::min(256, o.max_tokens), 151644);
            std::vector<float> lg;
            eng.reset();
            eng.forward(warm.data(), static_cast<int>(warm.size()), 1, &lg, err);
            int tok = 198;
            for (int i = 0; i < 4; ++i) eng.forward(&tok, 1, 1, &lg, err);
        }
        for (int p_len : ctxs) {
            std::vector<int> prompt(p_len);
            for (int i = 0; i < p_len; ++i) prompt[i] = 100 + (i * 131) % 30000;
            std::vector<float> lg;
            eng.reset();
            const auto t0 = std::chrono::steady_clock::now();
            int done = 0;
            while (done < p_len) {
                const int n = std::min(o.max_tokens, p_len - done);
                const bool last = (done + n == p_len);
                if (!eng.forward(prompt.data() + done, n, last ? 1 : 0, last ? &lg : nullptr, err)) {
                    std::fprintf(stderr, "bench prefill(%d): %s\n", p_len, err.c_str());
                    return 1;
                }
                done += n;
            }
            const double pf_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            int tok = static_cast<int>(std::max_element(lg.begin(), lg.begin() + V) - lg.begin());
            // 2 unmeasured decode steps to settle caches, then o.bench_gen measured steps
            for (int w = 0; w < 2; ++w) {
                if (!eng.forward(&tok, 1, 1, &lg, err)) { std::fprintf(stderr, "bench warm: %s\n", err.c_str()); return 1; }
                tok = static_cast<int>(std::max_element(lg.begin(), lg.begin() + V) - lg.begin());
            }
            const auto t1 = std::chrono::steady_clock::now();
            for (int g = 0; g < o.bench_gen; ++g) {
                if (!eng.forward(&tok, 1, 1, &lg, err)) { std::fprintf(stderr, "bench decode: %s\n", err.c_str()); return 1; }
                tok = static_cast<int>(std::max_element(lg.begin(), lg.begin() + V) - lg.begin());
            }
            const double dec_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count();
            cudaMemGetInfo(&free_b, &total_b);
            std::printf("BENCH ctx=%d prefill_s=%.3f ppts=%.1f decode_n=%d decode_s=%.3f tps=%.2f vram_gib=%.2f\n",
                        p_len, pf_s, p_len / std::max(1e-9, pf_s), o.bench_gen, dec_s, o.bench_gen / std::max(1e-9, dec_s),
                        (total_b - free_b) / 1073741824.0);
            std::fflush(stdout);
        }
        return 0;
    }

    EngineOptions eo;
    eo.max_tokens = o.max_tokens;
    eo.max_ctx = o.max_ctx;
    eo.device = o.device;
    eo.capture = o.capture;
    Q4Engine eng;
    if (!eng.init(model, eo, o.ple.empty() ? nullptr : &ple, err)) { std::fprintf(stderr, "engine: %s\n", err.c_str()); return 1; }

    const int V = model.cfg.V;
    if (!o.ids_csv.empty()) {
        std::vector<int> ids = parse_ids(o.ids_csv), out;
        std::vector<float> lg;
        const auto t0 = std::chrono::steady_clock::now();
        size_t done = 0;
        while (done < ids.size()) {
            const int n = static_cast<int>(std::min<size_t>(o.max_tokens, ids.size() - done));
            const bool last = done + n == ids.size();
            if (!eng.forward(ids.data() + done, n, last ? 1 : 0, last ? &lg : nullptr, err)) { std::fprintf(stderr, "forward: %s\n", err.c_str()); return 1; }
            done += n;
        }
        const double pf = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::printf("prefill %zu tokens: %.2f s (%.1f tok/s)\n", ids.size(), pf, ids.size() / std::max(1e-9, pf));
        const auto t1 = std::chrono::steady_clock::now();
        for (int g = 0; g < o.gen; ++g) {
            const int tok = static_cast<int>(std::max_element(lg.begin(), lg.begin() + V) - lg.begin());
            out.push_back(tok);
            if (!eng.forward(&tok, 1, 1, &lg, err)) { std::fprintf(stderr, "forward: %s\n", err.c_str()); return 1; }
        }
        const double dg = std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count();
        std::printf("ids:");
        for (int t : out) std::printf(" %d", t);
        std::printf("\n");
        if (o.gen) std::printf("decode %d tokens: %.2f s (%.2f tok/s)\n", o.gen, dg, o.gen / std::max(1e-9, dg));
        return 0;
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
                // Ensure chunk boundary `co` isn't split across a forward call that needs logits only for [co, b)
                int n = std::min(o.max_tokens, P - 1 - a);
                if (a < co && a + n > co) n = co - a;
                if (a >= co && a < co + rows && a + n > co + rows) n = (co + rows) - a;
                const int b = a + n;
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
    std::fprintf(stderr, "nothing to do: give --selfcheck, --ple-check, --ids, --jobs, or --bench-ctx\n");
    return 2;
}
