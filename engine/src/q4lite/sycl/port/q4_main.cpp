// src/q4lite/sycl/port/q4_main.cpp - strata-q4-lite (Intel SYCL): the Qwen4-35B-A3B .strata engine
// (Gates G1, G2, G4, G5, G7, G8 + 4K..128K bench + full Control --serve + Tier A/B 8GB..32GB + MTP + Qwen4-DFlash2).
#include "strata/ling32/ling32_json.hpp"
#include "strata/ling32/ling32_sk.hpp"
#include "strata/q4lite/q4_file.hpp"

#include "q4_dflash2_sy.hpp"
#include "q4_engine.hpp"
#include "q4_loop.hpp"
#include "q4_moe.hpp"
#include "q4_moe_cpu.hpp"
#include "q4_mtp.hpp"
#include "q4_serve_sy.hpp"
#include "q4_vision.hpp"
#include "strata/kernels/ngram.hpp"

#include <cuda_runtime.h>

#ifdef _WIN32
#include <io.h>
#else
#include <unistd.h>
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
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
    std::string model, ple, ple2, ple_io = "auto", ids_csv, ids_file, jobs, out, capture_dir, bench_ctx_csv;
    std::string mtp_path, draft_kind, dflash2_path, draft_tap, loop_path, loop_coda = "auto", vision_path, vision_device = "auto";
    std::string eos_csv, expert_order = "strp";
    std::vector<std::string> image_paths, ignored;
    int gen = 0, max_tokens = 256, max_ctx = 8192, device = 0, top = 256, bench_gen = 64;
    int mtp_steps = 2, mtp_vocab = 65536, df2_k = 7, loop_passes = -1, parallel = 1;
    int embed_host = -1, vram_cap_mib = 0;
    float draft_conf = 0.0f;
    double vram_budget_gb = -1.0, expert_frac = -1.0, vision_idle = 0.0;
    long long vision_max_pixels = 0, vision_reserve_mib = -1;
    uint64_t vram_reserve_mb = 0;
    bool chunk_set = false, max_ctx_set = false, vram_reserve_set = false;
    bool serve = false, features = false, info = false, info_kv = false, version = false;
    bool capture = false, selfcheck = false, ple_check = false;
    bool act_q8 = false, mtp_check = false, vision_check = false;
};

int ignored_flag_arity(const std::string& a) {
    static const struct { const char* f; int n; } tab[] = {
        {"--elastic", 1}, {"--kv-init-cells", 1}, {"--ram-budget-mib", 1}, {"--ram-reserve-mib", 1},
        {"--usage-swaps", 1}, {"--usage-profile", 1}, {"--test-pin-limit-mib", 1}, {"--ring-slots", 1},
        {"--loop-direct-t1", 0}, {"--spec-min-p", 1}, {"--conversation-cache-mib", 1}, {"--threads", 1},
        {"--logits-rows", 1}, {"--kv-init", 1}, {"--tail-role-token", 1}, {"--session-save-reclaim", 0},
        {"--no-mmap", 0}, {"--ple-ram", 0}, {"--lookup", 1}, {"--lookup-max-t", 1}, {"--lookup-cons", 1},
        {"--num-draft", 1}, {"--spec-eager", 0}, {"--spec-host", 0}, {"--mtp-tail", 1}, {"--mtp-conf", 1},
        {"--mtp-screen", 0}, {"--tree", 1}, {"--suffix-draft", 1}, {"--lookup-sizes", 1},
        {"--draft-cap", 1}, {"--draft-vocab", 1}
    };
    for (const auto& t : tab) if (a == t.f) return t.n;
    return -1;
}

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
        else if (a == "--ple-io") o.ple_io = next();
        else if (a == "--ple-check") {
            o.ple_check = true;
            if (i + 1 < argc && argv[i + 1][0] != '-') o.ple2 = next();
        }
        else if (a == "--serve") o.serve = true;
        else if (a == "--features") o.features = true;
        else if (a == "--selfcheck") o.selfcheck = true;
        else if (a == "--ids") o.ids_csv = next();
        else if (a == "--ids-file") o.ids_file = next();
        else if (a == "--gen") o.gen = std::atoi(next());
        else if (a == "--jobs") o.jobs = next();
        else if (a == "--out") o.out = next();
        else if (a == "--bench-ctx") o.bench_ctx_csv = next();
        else if (a == "--bench-gen") o.bench_gen = std::atoi(next());
        else if (a == "--max-tokens" || a == "--chunk") { o.max_tokens = std::atoi(next()); o.chunk_set = true; }
        else if (a == "--max-ctx" || a == "--max-context") { o.max_ctx = std::atoi(next()); o.max_ctx_set = true; }
        else if (a == "--device" || a == "--gpu") o.device = std::atoi(next());
        else if (a == "--eos") o.eos_csv = next();
        else if (a == "--vram-budget") o.vram_budget_gb = std::atof(next());
        else if (a == "--expert-frac") o.expert_frac = std::atof(next());
        else if (a == "--vram-reserve" || a == "--vram-reserve-mib") { o.vram_reserve_mb = static_cast<uint64_t>(std::max<long long>(0, std::atoll(next()))); o.vram_reserve_set = true; }
        else if (a == "--vram-cap-mib") o.vram_cap_mib = std::atoi(next());
        else if (a == "--embed-host") { const std::string v = next(); o.embed_host = (v == "on" || v == "1") ? 1 : ((v == "off" || v == "0") ? 0 : -1); }
        else if (a == "--expert-order") o.expert_order = next();
        else if (a == "--parallel" || a == "--batch" || a == "--slots") o.parallel = std::atoi(next());
        else if (a == "--top") o.top = std::atoi(next());
        else if (a == "--kv") {
            if (i + 1 >= argc || std::strncmp(argv[i + 1], "--", 2) == 0) {
                o.info_kv = true;
            } else {
                const std::string kv = next();
                (void)kv;
            }
        }
        else if (a == "--act-q8") {
            if (i + 1 < argc && (std::strcmp(argv[i + 1], "0") == 0 || std::strcmp(argv[i + 1], "1") == 0)) o.act_q8 = std::atoi(next()) != 0;
            else o.act_q8 = true;
        }
        else if (a == "--mtp") o.mtp_path = next();
        else if (a == "--mtp-steps" || a == "--spec") o.mtp_steps = std::atoi(next());
        else if (a == "--mtp-vocab") o.mtp_vocab = std::atoi(next());
        else if (a == "--mtp-check" || a == "--df2-check") o.mtp_check = true;
        else if (a == "--draft") o.draft_kind = next();
        else if (a == "--draft-model" || a == "--dflash2") o.dflash2_path = next();
        else if (a == "--draft-tap") o.draft_tap = next();
        else if (a == "--draft-conf") o.draft_conf = static_cast<float>(std::atof(next()));
        else if (a == "--loop-adapter" || a == "--loop-file") o.loop_path = next();
        else if (a == "--loop-passes" || a == "--loop") o.loop_passes = std::atoi(next());
        else if (a == "--effort") {
            const std::string ef = next();
            if (ef == "off" || ef == "none" || ef == "0") o.loop_passes = 0;
            else if (ef == "max" || ef == "3") o.loop_passes = 3;
            else o.loop_passes = 2;
        }
        else if (a == "--loop-coda") o.loop_coda = next();
        else if (a == "--vision") {
            if (i + 1 < argc && std::strncmp(argv[i + 1], "--", 2) != 0) o.vision_path = next();
        }
        else if (a == "--vision-device") o.vision_device = next();
        else if (a == "--vision-max-pixels") o.vision_max_pixels = std::atoll(next());
        else if (a == "--vision-idle") o.vision_idle = std::atof(next());
        else if (a == "--vision-reserve-mib") o.vision_reserve_mib = std::atoll(next());
        else if (a == "--vision-check") o.vision_check = true;
        else if (a == "--image") o.image_paths.push_back(next());
        else if (a == "--capture-dir") { o.capture_dir = next(); o.capture = true; }
        else if (a == "--info") o.info = true;
        else if (a == "--version") o.version = true;
        else if (const int ar = ignored_flag_arity(a); ar >= 0) {
            std::string w = a;
            if (ar > 0) { w += " "; w += next(); }
            o.ignored.push_back(w);
        }
        else { std::fprintf(stderr, "strata-q4-lite: unknown option %s\n", a.c_str()); return false; }
    }
    if (o.loop_passes < 0) o.loop_passes = o.loop_path.empty() ? 0 : 2;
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
int run_selfcheck_reader(const strata::artifact::StrataFileReader& rd, const uint8_t* e8p_override, int device, const char* label) {
    std::string err;
    std::vector<uint8_t> s5;
    if (!rd.read_section(5, s5, err)) {
        std::fprintf(stderr, "selfcheck(%s): cannot read Section 5: %s\n", label, err.c_str());
        return 1;
    }
    if (s5.size() < 4) { std::fprintf(stderr, "selfcheck(%s): Section 5 is empty\n", label); return 1; }
    if (cudaSetDevice(device) != cudaSuccess || !gpu::moe_init(device)) {
        std::fprintf(stderr, "selfcheck(%s): GPU init failed on device %d\n", label, device);
        return 1;
    }
    if (e8p_override) gpu::moe_set_e8p_table(e8p_override);

    uint32_t jl = 0;
    std::memcpy(&jl, s5.data(), 4);
    if (4ull + jl > s5.size()) { std::fprintf(stderr, "selfcheck(%s): Section 5 header truncated\n", label); return 1; }
    const strata::ling32::json::JVal hdr = strata::ling32::json::json_parse(std::string(reinterpret_cast<const char*>(s5.data()) + 4, jl));
    const uint8_t* blob = s5.data() + 4 + jl;
    const size_t blob_len = s5.size() - 4 - jl;
    const size_t x_off = static_cast<size_t>(hdr.at("x_offset").i());
    const auto& recs = hdr.at("records").a;
    if (recs.empty()) { std::fprintf(stderr, "selfcheck(%s): Section 5 has no records\n", label); return 1; }
    const size_t n0 = static_cast<size_t>(recs[0].at("n_elems").i());
    if (x_off + n0 * 4 > blob_len) { std::fprintf(stderr, "selfcheck(%s): x vector out of bounds\n", label); return 1; }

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
        gpu::debug::dot_rows(code, d_enc, 1, static_cast<int>(n), d_x, nullptr, d_dot, nullptr);
        gpu::debug::dot_rows(code, d_enc, 1, static_cast<int>(n), d_xh, nullptr, d_dot + 1, nullptr);
        gpu::debug::dot_rows(code, d_enc, 1, static_cast<int>(n), nullptr, d_xq, d_dot + 2, nullptr);
        gpu::debug::dot_rows(code, d_enc, 1, static_cast<int>(n), nullptr, d_xhq, d_dot + 3, nullptr);
        cudaDeviceSynchronize();
        cudaMemcpy(w_gpu.data(), d_w, n * sizeof(float), cudaMemcpyDeviceToHost);
        float hd[4] = {};
        cudaMemcpy(hd, d_dot, sizeof hd, cudaMemcpyDeviceToHost);
        const float dot_gpu_f = hd[0], dot_gpu_h = hd[1], dot_gpu_q8 = hd[2];

        int ulp_bad = 0;
        double max_dec_gpu_cpu = 0.0, mag = 0.0, mag_h = 0.0;
        for (size_t i = 0; i < n; ++i) {
            uint16_t fh;
            std::memcpy(&fh, blob + dof + 2 * i, 2);
            const uint16_t gh = strata::ling32::f32_to_f16_bits(w_gpu[i]);
            const bool both_zero = ((gh & 0x7FFFu) == 0) && ((fh & 0x7FFFu) == 0);
            const int d = both_zero ? 0 : std::abs(static_cast<int>(gh) - static_cast<int>(fh));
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
            std::vector<cpu::Q8Block> cq(n / 64);
            cpu::quant_q8(x.data(), cq.data(), static_cast<int>(n));
            return cpu::dot_row_q8(code, blob + eo, static_cast<int>(n), cq.data());
        }();
        const double rel_q8_vs_cpu = std::fabs(static_cast<double>(dot_gpu_q8) - cpu_q8) / (mag + 1e-30);
        const double err_max = std::max({rel_f, rel_h, max_dec_gpu_cpu, rel_q8_vs_cpu});
        worst_rel = std::max(worst_rel, err_max);
        const bool ok = (ulp_bad == 0) && (rel_f < 1e-6) && (rel_h < 1e-6) && (max_dec_gpu_cpu == 0.0) && (rel_q8_vs_cpu < 1e-6);
        all_ok = all_ok && ok;
        std::printf("  [%s] S5 code %d (n=%zu): gpu_vs_cpu_dec=%.2e ulp>1=%d rel_dot=%.2e rel_fwht=%.2e q8_vs_cpu=%.2e [%s]\n",
                    label, code, n, max_dec_gpu_cpu, ulp_bad, rel_f, rel_h, rel_q8_vs_cpu, ok ? "PASS" : "FAIL");
    }
    cudaFree(d_x); cudaFree(d_xh); cudaFree(d_w); cudaFree(d_dot); cudaFree(d_xq); cudaFree(d_xhq); cudaFree(d_enc);
    std::printf("SELFCHECK(%s) %s: fwht_diff=%.2e worst_err=%.2e\n", label, all_ok ? "PASS" : "FAIL", max_fwht_diff, worst_rel);
    return all_ok ? 0 : 1;
}

int run_selfcheck(const Q4File& f, const std::string& mtp_path, int device) {
    std::string err;
    std::vector<uint8_t> raw_e8;
    const uint8_t* e8p_ptr = nullptr;
    if (const TensorInfo* te8 = f.man().find("sq.e8p_tables")) {
        if (te8->bytes == 2048 && f.read_tensor(*te8, 1, raw_e8, err)) e8p_ptr = raw_e8.data();
    }
    int rc = run_selfcheck_reader(f.reader(), e8p_ptr, device, f.man().tier.c_str());
    if (rc == 0 && !mtp_path.empty()) {
        strata::artifact::StrataFileReader mrd;
        if (!mrd.open(mtp_path, err)) { std::fprintf(stderr, "MTP open: %s\n", err.c_str()); return 1; }
        if (mrd.header().sections[5].byte_length >= 4) {
            rc = run_selfcheck_reader(mrd, e8p_ptr, device, "MTP");
        }
    }
    return rc;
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
    const int nh = c.ngram_heads * (c.ngram - 1);
    std::vector<uint32_t> rows(8 * nh);
    hash.rows(ids, 8, ctx, rows.data());
    for (uint32_t r : rows) {
        if (r >= t1.rows()) { std::fprintf(stderr, "PLE hash row %u >= table rows %llu\n", r, static_cast<unsigned long long>(t1.rows())); return 1; }
    }
    std::vector<float> e1(8 * c.ple_dim), e1_rep(8 * c.ple_dim);
    if (!t1.gather_batch(rows.data(), 8, e1.data(), err)) { std::fprintf(stderr, "PLE1 gather: %s\n", err.c_str()); return 1; }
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

// Prefill a prompt in chunks while optionally populating MTP's KV cache and/or DFlash2's block-input tap ring
bool prefill_prompt_with_drafters(Q4Engine& eng, MtpEngine* mtp, Q4Dflash2* df2,
                                  const int* ids, int P, int chunk_max,
                                  const Q4VisionSpan* spans, size_t n_spans,
                                  int& first_gen_tok, std::vector<float>& h_last_r39_save,
                                  int hcD, std::string& err) {
    int done = 0;
    float* d_prev_tail = nullptr;
    if (mtp) {
        if (cudaMalloc(reinterpret_cast<void**>(&d_prev_tail), static_cast<size_t>(hcD) * sizeof(float)) != cudaSuccess) {
            err = "cudaMalloc d_prev_tail failed";
            return false;
        }
    }
    bool ok = true;
    while (done < P) {
        const int n = std::min(chunk_max, P - done);
        const bool last = (done + n == P);
        const int pos0 = eng.pos();
        if (spans && n_spans > 0) {
            std::vector<float> lg;
            if (!eng.forward_multimodal(ids + done, n, spans, n_spans, done, last ? 1 : 0, last ? &lg : nullptr, err)) { ok = false; break; }
            if (last) first_gen_tok = static_cast<int>(std::max_element(lg.begin(), lg.end()) - lg.begin());
        } else if (last) {
            std::vector<int> t1;
            if (!eng.forward_top1(ids + done, n, t1, err)) { ok = false; break; }
            first_gen_tok = t1.back();
        } else {
            if (!eng.forward(ids + done, n, 0, nullptr, err)) { ok = false; break; }
        }

        if (df2 && (!spans || n_spans == 0) && eng.taps_dev()) {
            if (!df2->ingest_taps(eng.taps_dev(), n, pos0, eng.stream(), err)) { ok = false; break; }
        }
        if (mtp && (!spans || n_spans == 0)) {
            if (done > 0) {
                const int boundary_tok = ids[done];
                if (!mtp->prefill_kv(d_prev_tail, &boundary_tok, 1, err)) { ok = false; break; }
            }
            if (n > 1) {
                if (!mtp->prefill_kv(eng.device_last_streams(), ids + done + 1, n - 1, err)) { ok = false; break; }
            }
            cudaMemcpy(d_prev_tail, eng.device_last_streams() + static_cast<size_t>(n - 1) * hcD,
                       static_cast<size_t>(hcD) * sizeof(float), cudaMemcpyDeviceToDevice);
        }
        if (last && mtp) {
            h_last_r39_save.resize(static_cast<size_t>(hcD));
            cudaMemcpy(h_last_r39_save.data(), eng.device_last_streams() + static_cast<size_t>(n - 1) * hcD,
                       static_cast<size_t>(hcD) * sizeof(float), cudaMemcpyDeviceToHost);
        }
        done += n;
    }
    if (d_prev_tail) cudaFree(d_prev_tail);
    return ok;
}

}  // namespace

int main(int argc, char** argv) {
    Opts o;
    if (!parse_args(argc, argv, o)) return 2;
    if (o.version) { std::printf("strata-q4-lite %s\n", Q4LITE_VERSION); return 0; }
    if (o.features) {
        std::printf("features vision=1 mtp=1 loop=1 serve=1 dflash2=1 strata_tiers=1 strata_tiers version=%s\n", Q4LITE_VERSION);
        return 0;
    }
    if (o.info && o.info_kv) {
        // Control quick capability probe (`strata-q4-lite --info <model> --kv`)
        if (!o.model.empty()) {
            std::string err;
            Q4File f;
            if (!f.open(o.model, err)) { std::fprintf(stderr, "open: %s\n", err.c_str()); return 1; }
        }
        std::printf("arch=qwen4exp_q4_lite\nserve=1\nimages=1\nmtp=1\nloop=1\ndflash2=1\nstrata_tiers=1\n");
        return 0;
    }
    if (o.model.empty()) {
        std::fprintf(stderr, "usage: strata-q4-lite --model FILE.strata [--ple-gguf PLE.gguf] [--mtp MTP.strata] [--dflash2 PACK] [--loop-adapter Loop.safetensors --loop-passes 2] [--vision Vision.strata --image IMG.png] [--serve | MODE]\n");
        return 2;
    }

    if (o.serve) {
        std::fflush(stdout);
#ifdef _WIN32
        serve_detail::g_out = _fdopen(_dup(1), "w");
        _dup2(2, 1);
#else
        serve_detail::g_out = fdopen(dup(1), "w");
        dup2(2, 1);
#endif
    }

    if (!o.ids_file.empty()) {
        std::ifstream idf(o.ids_file);
        if (!idf) { std::fprintf(stderr, "cannot read %s\n", o.ids_file.c_str()); return 1; }
        std::stringstream buf;
        buf << idf.rdbuf();
        o.ids_csv = buf.str();
    }

    for (const std::string& w : o.ignored) {
        std::fprintf(stderr, "strata-q4-lite: note: %s is accepted and ignored\n", w.c_str());
    }

    std::string err;
    Q4File f;
    if (!f.open(o.model, err)) { std::fprintf(stderr, "open: %s\n", err.c_str()); return 1; }
    const Manifest& man = f.man();
    std::printf("model %s tier %s format %s geometry %s, %zu trunk tensors\n",
                man.model_name.c_str(), man.tier.c_str(), man.format.c_str(), man.geometry.c_str(), man.trunk.size());
    if (o.info) {
        std::string derr;
        const bool dok = f.validate_directory(derr);
        std::printf("expert directory: %s%s\n", dok ? "ok" : "BAD: ", dok ? "" : derr.c_str());
        GpuModel tmp_m;
        std::printf("%s", tmp_m.describe_expert_profile(f).c_str());
        return dok ? 0 : 1;
    }
    if (o.selfcheck) return run_selfcheck(f, o.mtp_path, o.device);
    if (o.ple_check) {
        if (o.ple.empty()) { std::fprintf(stderr, "--ple-check requires --ple-gguf PATH\n"); return 2; }
        return run_ple_check(f.cfg(), o.ple, o.ple2);
    }
    if (o.vision_check) {
        if (o.vision_path.empty() || o.image_paths.empty()) {
            std::fprintf(stderr, "--vision-check requires --vision PATH and --image IMG.png\n");
            return 2;
        }
        Q4Vision vis;
        if (!vis.load(o.vision_path, o.device, err)) { std::fprintf(stderr, "Vision load: %s\n", err.c_str()); return 1; }
        if (!vis.selfcheck_image(o.image_paths[0], err)) { std::fprintf(stderr, "Vision check: %s\n", err.c_str()); return 1; }
        return 0;
    }

    if (cudaSetDevice(o.device) != cudaSuccess) {
        std::fprintf(stderr, "cudaSetDevice(%d) failed\n", o.device);
        return 1;
    }
    size_t free0 = 0, total0 = 0;
    cudaMemGetInfo(&free0, &total0);
    void* ballast = nullptr;
    if (o.vram_cap_mib > 0 && free0 > (static_cast<size_t>(o.vram_cap_mib) << 20)) {
        const size_t hold = free0 - (static_cast<size_t>(o.vram_cap_mib) << 20);
        if (cudaMalloc(&ballast, hold) != cudaSuccess) {
            std::fprintf(stderr, "vram-cap-mib: failed to allocate ballast (%zu MiB)\n", hold >> 20);
            return 1;
        }
        cudaMemGetInfo(&free0, &total0);
        total0 = static_cast<size_t>(o.vram_cap_mib) << 20;
        std::printf("vram cap: device held to %d MiB (free %zu MiB)\n", o.vram_cap_mib, free0 >> 20);
    }
    struct BallastFree { void* p; ~BallastFree() { if (p) cudaFree(p); } } ballast_free{ballast};

    const double total_gib = static_cast<double>(total0) / 1073741824.0;
    if (!o.chunk_set) {
        o.max_tokens = total_gib >= 20.0 ? 1024 : (total_gib >= 14.0 ? 512 : 256);
    }
    constexpr int kMaxChunk = 4096;
    if (o.max_tokens > kMaxChunk) {
        std::fprintf(stderr, "strata-q4-lite: note: clamping --max-tokens %d to %d\n", o.max_tokens, kMaxChunk);
        o.max_tokens = kMaxChunk;
    }

    const bool want_df2 = !o.dflash2_path.empty() && (o.draft_kind.empty() || o.draft_kind == "dflash2" || o.draft_kind == "auto");
    const bool want_mtp = !o.mtp_path.empty() && !want_df2 && (o.draft_kind != "none" && o.draft_kind != "off");

    int target_max_ctx = o.max_ctx;
    if (!o.bench_ctx_csv.empty()) {
        const std::vector<int> bctxs = parse_ids(o.bench_ctx_csv);
        if (!bctxs.empty()) target_max_ctx = std::max(target_max_ctx, *std::max_element(bctxs.begin(), bctxs.end()) + o.bench_gen + 64);
    }

    const bool use_embed_host = (o.embed_host == 1) || (o.embed_host < 0 && total0 < (20ull << 30));
    const uint64_t est_trunk_b = use_embed_host ? (1800ull << 20) : (2320ull << 20);
    const uint64_t sec4_b = f.section_bytes(4);
    const uint64_t loop_b = (!o.loop_path.empty() && o.loop_passes >= 2) ? (120ull << 20) : 0;
    const uint64_t vis_b  = (!o.vision_path.empty() && o.vision_device != "cpu") ? (720ull << 20) : 0;
    const uint64_t df2_b  = want_df2 ? Q4Dflash2::estimate_vram_bytes() : 0;
    const uint64_t mtp_w_b = want_mtp ? (520ull << 20) : 0;

    auto calc_runtime_need = [&](int ctx_try) -> uint64_t {
        EngineOptions teo;
        teo.max_tokens = o.max_tokens;
        teo.max_ctx = ctx_try;
        teo.logits_rows = (o.serve || (o.jobs.empty() && !o.capture && o.bench_ctx_csv.empty())) ? 16 : o.max_tokens;
        teo.loop_passes = o.loop_passes;
        uint64_t need = Q4Engine::estimate_runtime_vram_bytes(f.cfg(), teo) + loop_b + vis_b + df2_b + mtp_w_b + (256ull << 20);
        if (want_mtp) need += MtpEngine::estimate_vram_bytes(f.cfg(), o.max_tokens, ctx_try);
        return need;
    };

    // Auto-clamp max_ctx when requested context (e.g. Control's --max-ctx 131072) exceeds card VRAM headroom
    if (!std::getenv("STRATA_Q4_FORCE_CTX")) {
        // On small cards (< 20 GiB, Tier B), keep at least ~35% of free VRAM for hot experts; on 24-32 GiB cards, ensure trunk + runtime fits in free0.
        const uint64_t min_exp_goal = (free0 < (20ull << 30))
                                      ? std::min<uint64_t>(sec4_b, static_cast<uint64_t>(free0 * 0.38))
                                      : std::min<uint64_t>(sec4_b, (2048ull << 20));
        while (target_max_ctx > 4096 && est_trunk_b + calc_runtime_need(target_max_ctx) + min_exp_goal > free0) {
            target_max_ctx = (target_max_ctx > 65536) ? 65536 :
                             (target_max_ctx > 32768) ? 32768 :
                             (target_max_ctx > 16384) ? 16384 :
                             (target_max_ctx > 8192)  ? 8192  : 4096;
        }
        if (target_max_ctx != o.max_ctx && o.bench_ctx_csv.empty()) {
            std::fprintf(stderr, "strata-q4-lite: note: clamped --max-ctx %d -> %d to fit %.2f GiB available VRAM\n",
                         o.max_ctx, target_max_ctx, free0 / 1073741824.0);
            o.max_ctx = target_max_ctx;
        }
    }
    if (!o.bench_ctx_csv.empty()) {
        const std::vector<int> bctxs = parse_ids(o.bench_ctx_csv);
        if (!bctxs.empty()) target_max_ctx = std::max(target_max_ctx, *std::max_element(bctxs.begin(), bctxs.end()) + o.bench_gen + 64);
    }

    const uint64_t auto_reserve_b = calc_runtime_need(target_max_ctx);
    const uint64_t reserve_b = o.vram_reserve_set
                               ? std::max<uint64_t>(o.vram_reserve_mb << 20, auto_reserve_b)
                               : auto_reserve_b;

    GpuModel model;
    LoadOptions lo;
    lo.device = o.device;
    lo.reserve_bytes = reserve_b;
    lo.embed_on_host = use_embed_host;
    lo.expert_order = o.expert_order;
    lo.expert_frac = o.expert_frac;
    if (o.vram_budget_gb >= 0.0) lo.vram_budget_bytes = static_cast<int64_t>(o.vram_budget_gb * 1073741824.0);
    if (!model.load(f, lo, err)) { std::fprintf(stderr, "load: %s\n", err.c_str()); return 1; }
    if (!std::getenv("STRATA_Q4_NO_PACK") && !model.build_packed_s8(reserve_b, err)) {
        std::fprintf(stderr, "pack: %s\n", err.c_str());
        return 1;
    }
    std::printf("%s, packed S8 %.2f GiB (reserve %.2f GiB)\n",
                model.report().c_str(), model.packed_bytes / 1073741824.0, reserve_b / 1073741824.0);

    strata::kernels::PleTable ple;
    if (!o.ple.empty()) {
        strata::kernels::PleIoOptions io;
        std::string pm = o.ple_io;
        if (const char* env_pm = std::getenv("STRATA_Q4_PLE_IO")) pm = env_pm;
        if (pm == "ram") { io.mode = strata::kernels::PleIo::Mmap; io.lock = true; }
        else if (pm == "mmap") { io.mode = strata::kernels::PleIo::Mmap; }
        if (!ple.open(o.ple, err, io)) { std::fprintf(stderr, "PLE open: %s\n", err.c_str()); return 1; }
        std::printf("PLE table %s: %llu rows\n", ple.format(), static_cast<unsigned long long>(ple.rows()));
    }

    LoopAdapter loop_mod;
    if (!o.loop_path.empty() && o.loop_passes >= 2) {
        if (!loop_mod.load(o.loop_path, man.tier, o.loop_coda, o.device, err)) {
            std::fprintf(stderr, "Loop load: %s\n", err.c_str());
            return 1;
        }
        std::printf("Loop adapter loaded: coda=%s passes=%d (%.1f MiB VRAM)\n",
                    loop_mod.active_coda().c_str(), o.loop_passes, loop_mod.bytes() / 1048576.0);
    }

    MtpModel mtp_mod;
    if (want_mtp) {
        if (!mtp_mod.load(o.mtp_path, o.device, err)) {
            std::fprintf(stderr, "MTP load: %s\n", err.c_str());
            return 1;
        }
        std::printf("MTP drafter loaded: trunk=%.1f MiB experts=%.1f MiB (steps=%d, vocab=%d)\n",
                    mtp_mod.trunk_bytes_ / 1048576.0, mtp_mod.sec4_bytes_ / 1048576.0, o.mtp_steps,
                    o.mtp_vocab > 0 ? o.mtp_vocab : model.cfg.V);
    }

    std::unique_ptr<Q4Dflash2> df2_mod;
    if (want_df2) {
        df2_mod.reset(new Q4Dflash2);
        if (!df2_mod->load(o.dflash2_path, o.device, err, o.draft_tap)) {
            std::fprintf(stderr, "DFlash2 load: %s\n", err.c_str());
            return 1;
        }
    }

    Q4Vision vis_mod;
    if (!o.vision_path.empty()) {
        if (!vis_mod.load(o.vision_path, o.device, err)) {
            std::fprintf(stderr, "Vision load: %s (continuing without pictures)\n", err.c_str());
            err.clear();
        } else {
            std::printf("Vision shard loaded: %dL ViT hidden=%d out=%d (%.1f MiB)\n",
                        vis_mod.cfg().depth, vis_mod.cfg().hidden, vis_mod.cfg().out_dim, vis_mod.bytes() / 1048576.0);
        }
    }

    // ---- Benchmark Mode (4K .. 128K prefill + plain & MTP / DFlash2 decode) ----
    if (!o.bench_ctx_csv.empty()) {
        std::vector<int> ctxs = parse_ids(o.bench_ctx_csv);
        EngineOptions eo;
        eo.max_tokens = o.max_tokens;
        eo.max_ctx = target_max_ctx;
        eo.logits_rows = std::max({o.max_tokens, o.mtp_steps + 2, 16});
        eo.act_q8 = o.act_q8;
        eo.device = o.device;
        eo.loop_passes = o.loop_passes;

        Q4Engine eng;
        if (!eng.init(model, eo, o.ple.empty() ? nullptr : &ple, err, loop_mod.loaded() ? &loop_mod : nullptr)) {
            std::fprintf(stderr, "engine: %s\n", err.c_str());
            return 1;
        }
        std::unique_ptr<MtpEngine> mtp_eng;
        if (mtp_mod.loaded()) {
            mtp_eng.reset(new MtpEngine);
            if (!mtp_eng->init(model, mtp_mod, o.max_tokens, eo.max_ctx, o.device, err, o.mtp_vocab)) {
                std::fprintf(stderr, "mtp engine: %s\n", err.c_str());
                return 1;
            }
        }
        if (df2_mod && df2_mod->loaded()) {
            if (!df2_mod->init(model, eng.stream(), err) || !eng.enable_taps(df2_mod->capture_layers(model.cfg.n_layers), err)) {
                std::fprintf(stderr, "dflash2 init: %s\n", err.c_str());
                return 1;
            }
            std::printf("%s\n", df2_mod->report().c_str());
        }

        size_t free_b = 0, total_b = 0;
        cudaMemGetInfo(&free_b, &total_b);
        std::printf("VRAM ready: %.2f / %.2f GiB used (max_ctx=%d, chunk=%d, act_q8=%d)\n",
                    (total_b - free_b) / 1073741824.0, total_b / 1073741824.0, eo.max_ctx, eo.max_tokens, eo.act_q8 ? 1 : 0);

        {
            std::vector<int> warm(std::min(256, o.max_tokens), 872);
            std::vector<int> t1;
            eng.reset();
            eng.forward_top1(warm.data(), static_cast<int>(warm.size()), t1, err);
            int tok = t1.back();
            for (int i = 0; i < 4; ++i) { eng.forward_top1(&tok, 1, t1, err); tok = t1[0]; }
        }

        float* d_r39_save = nullptr;
        cudaMalloc(reinterpret_cast<void**>(&d_r39_save), static_cast<size_t>(model.cfg.hcD()) * sizeof(float));

        for (int p_len : ctxs) {
            std::vector<int> prompt(static_cast<size_t>(p_len));
            for (int i = 0; i < p_len; ++i) prompt[static_cast<size_t>(i)] = 100 + (i * 131) % 30000;

            eng.reset();
            std::vector<int> t1;
            const auto t0 = std::chrono::steady_clock::now();
            int done = 0;
            while (done < p_len) {
                const int n = std::min(o.max_tokens, p_len - done);
                const bool last = (done + n == p_len);
                if (last) {
                    if (!eng.forward_top1(prompt.data() + done, n, t1, err)) { std::fprintf(stderr, "bench prefill: %s\n", err.c_str()); return 1; }
                } else {
                    if (!eng.forward(prompt.data() + done, n, 0, nullptr, err)) { std::fprintf(stderr, "bench prefill: %s\n", err.c_str()); return 1; }
                }
                done += n;
            }
            const double pf_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            int tok = t1.back();
            std::vector<int> plain_toks;
            plain_toks.push_back(tok);
            const auto t1_start = std::chrono::steady_clock::now();
            for (int g = 1; g < o.bench_gen; ++g) {
                if (!eng.forward_top1(&tok, 1, t1, err)) { std::fprintf(stderr, "bench decode: %s\n", err.c_str()); return 1; }
                tok = t1[0];
                plain_toks.push_back(tok);
            }
            const double dec_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t1_start).count();
            const double plain_tps = std::max(1, o.bench_gen - 1) / std::max(1e-9, dec_s);

            if (!mtp_eng && !(df2_mod && df2_mod->ready())) {
                cudaMemGetInfo(&free_b, &total_b);
                std::printf("BENCH ctx=%d prefill_s=%.3f ppts=%.1f decode_n=%d decode_s=%.3f tps=%.2f vram_gib=%.2f\n",
                            p_len, pf_s, p_len / std::max(1e-9, pf_s), o.bench_gen - 1, dec_s, plain_tps, (total_b - free_b) / 1073741824.0);
                std::fflush(stdout);
                continue;
            }

            if (df2_mod && df2_mod->ready()) {
                eng.reset();
                df2_mod->reset(eng.stream());
                int first_tok = 0;
                std::vector<float> dummy_r39;
                const auto dp0 = std::chrono::steady_clock::now();
                if (!prefill_prompt_with_drafters(eng, nullptr, df2_mod.get(), prompt.data(), p_len, o.max_tokens,
                                                  nullptr, 0, first_tok, dummy_r39, model.cfg.hcD(), err)) {
                    std::fprintf(stderr, "bench df2 prefill: %s\n", err.c_str());
                    return 1;
                }
                const double dpf_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - dp0).count();
                std::vector<int> df2_toks;
                Df2Stats ds{};
                const auto dd0 = std::chrono::steady_clock::now();
                if (!df2_mod->generate_greedy(eng, first_tok, o.bench_gen, o.df2_k, o.draft_conf, df2_toks, ds, err)) {
                    std::fprintf(stderr, "bench df2 decode: %s\n", err.c_str());
                    return 1;
                }
                const double ddec_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - dd0).count();
                const double df2_tps = std::max(1, o.bench_gen - 1) / std::max(1e-9, ddec_s);
                const bool exact_match = (df2_toks == plain_toks);
                const double acc_rate = ds.draft_proposed ? static_cast<double>(ds.draft_accepted) / ds.draft_proposed : 0.0;
                const double tok_per_cyc = ds.verify_cycles ? static_cast<double>(o.bench_gen - 1) / ds.verify_cycles : 0.0;
                cudaMemGetInfo(&free_b, &total_b);
                std::printf("BENCH ctx=%d prefill_ppts=%.1f df2_prefill_ppts=%.1f plain_tps=%.2f df2_tps=%.2f speedup=%.2fx acc=%.3f tok_per_verify=%.2f lossless=%s vram_gib=%.2f\n",
                            p_len, p_len / std::max(1e-9, pf_s), p_len / std::max(1e-9, dpf_s),
                            plain_tps, df2_tps, df2_tps / std::max(1e-9, plain_tps),
                            acc_rate, tok_per_cyc, exact_match ? "PASS" : "MISMATCH", (total_b - free_b) / 1073741824.0);
                std::fflush(stdout);
                continue;
            }

            eng.reset();
            mtp_eng->reset();
            int first_tok = 0;
            std::vector<float> h_last_r39;
            const auto mp0 = std::chrono::steady_clock::now();
            if (!prefill_prompt_with_drafters(eng, mtp_eng.get(), nullptr, prompt.data(), p_len, o.max_tokens,
                                              nullptr, 0, first_tok, h_last_r39, model.cfg.hcD(), err)) {
                std::fprintf(stderr, "bench mtp prefill: %s\n", err.c_str());
                return 1;
            }
            const double mpf_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - mp0).count();
            cudaMemcpy(d_r39_save, h_last_r39.data(), h_last_r39.size() * sizeof(float), cudaMemcpyHostToDevice);

            std::vector<int> mtp_toks;
            MtpStats ms{};
            const auto md0 = std::chrono::steady_clock::now();
            if (!mtp_eng->generate_greedy(eng, first_tok, d_r39_save, o.bench_gen, o.mtp_steps, mtp_toks, ms, err, prompt.data(), p_len)) {
                std::fprintf(stderr, "bench mtp decode: %s\n", err.c_str());
                return 1;
            }
            const double mdec_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - md0).count();
            const double mtp_tps = std::max(1, o.bench_gen - 1) / std::max(1e-9, mdec_s);
            const bool exact_match = (mtp_toks == plain_toks);
            const double acc1 = ms.step_proposed[0] ? static_cast<double>(ms.step_accepted[0]) / ms.step_proposed[0] : 0.0;
            const double acc2 = ms.step_proposed[1] ? static_cast<double>(ms.step_accepted[1]) / ms.step_proposed[1] : 0.0;
            const double tok_per_cyc = ms.verify_cycles ? static_cast<double>(o.bench_gen - 1) / ms.verify_cycles : 0.0;
            cudaMemGetInfo(&free_b, &total_b);
            std::printf("BENCH ctx=%d prefill_ppts=%.1f mtp_prefill_ppts=%.1f plain_tps=%.2f mtp_tps=%.2f speedup=%.2fx acc1=%.3f acc2=%.3f tok_per_verify=%.2f lossless=%s vram_gib=%.2f\n",
                        p_len, p_len / std::max(1e-9, pf_s), p_len / std::max(1e-9, mpf_s), plain_tps, mtp_tps, mtp_tps / std::max(1e-9, plain_tps),
                        acc1, acc2, tok_per_cyc, exact_match ? "PASS" : "MISMATCH", (total_b - free_b) / 1073741824.0);
            std::fflush(stdout);
        }
        cudaFree(d_r39_save);
        return 0;
    }

    // ---- Serve / Interactive / Golden Modes (--serve, --ids, --mtp-check, --jobs) ----
    EngineOptions eo;
    eo.max_tokens = o.max_tokens;
    eo.max_ctx = o.max_ctx;
    eo.logits_rows = (o.serve || (o.jobs.empty() && !o.capture)) ? 16 : o.max_tokens;
    eo.act_q8 = o.act_q8;
    eo.device = o.device;
    eo.capture = o.capture;
    eo.loop_passes = o.loop_passes;

    Q4Engine eng;
    if (!eng.init(model, eo, o.ple.empty() ? nullptr : &ple, err, loop_mod.loaded() ? &loop_mod : nullptr)) {
        std::fprintf(stderr, "engine: %s\n", err.c_str());
        return 1;
    }
    std::unique_ptr<MtpEngine> mtp_eng;
    if (mtp_mod.loaded()) {
        mtp_eng.reset(new MtpEngine);
        if (!mtp_eng->init(model, mtp_mod, o.max_tokens, eo.max_ctx, o.device, err, o.mtp_vocab)) {
            std::fprintf(stderr, "mtp engine: %s\n", err.c_str());
            return 1;
        }
    }
    if (df2_mod && df2_mod->loaded()) {
        if (!df2_mod->init(model, eng.stream(), err) || !eng.enable_taps(df2_mod->capture_layers(model.cfg.n_layers), err)) {
            std::fprintf(stderr, "dflash2 init: %s\n", err.c_str());
            return 1;
        }
        std::printf("%s\n", df2_mod->report().c_str());
    }

    if (o.serve) {
        ServeCfg sc;
        sc.max_ctx = eo.max_ctx;
        sc.chunk = eo.max_tokens;
        sc.model_base = std::filesystem::path(o.model).filename().string();
        sc.tier = model.tier_mode;
        sc.loop_passes = loop_mod.loaded() ? eo.loop_passes : 0;
        sc.layers = model.cfg.n_layers;
        sc.vocab = model.cfg.V;
        sc.hcD = model.cfg.hcD();
        if (!o.eos_csv.empty()) sc.eos = parse_ids(o.eos_csv);
        sc.vram_ranks = model.experts_vram;
        sc.host_ranks = model.experts_host;
        sc.h2d_mb_per_tok = model.est_h2d_mb_per_tok;
        sc.mtp = mtp_eng.get();
        sc.spec_k = o.mtp_steps;
        sc.dflash2 = (df2_mod && df2_mod->ready()) ? df2_mod.get() : nullptr;
        sc.df2_k = o.df2_k;
        sc.draft_conf = o.draft_conf;
        sc.vision = vis_mod.loaded() ? &vis_mod : nullptr;
        return q4_serve(eng, sc);
    }

    const int V = model.cfg.V;
    if (!o.ids_csv.empty() || !o.image_paths.empty()) {
        std::vector<int> raw_ids = parse_ids(o.ids_csv);
        std::vector<int> ids = raw_ids;
        std::vector<Q4VisionSpan> spans;
        std::vector<int32_t> mrope_tab;
        int pos_delta = 0;
        double vis_ms = 0.0;
        if (!o.image_paths.empty()) {
            if (!vis_mod.loaded()) { std::fprintf(stderr, "--image requires --vision PATH\n"); return 2; }
            if (!vis_mod.prepare_prompt(raw_ids, o.image_paths, eo.max_ctx, ids, spans, mrope_tab, pos_delta, vis_ms, err)) {
                std::fprintf(stderr, "vision prepare: %s\n", err.c_str());
                return 1;
            }
            if (!eng.set_mrope_table(mrope_tab.data(), static_cast<int>(mrope_tab.size() / 3), err)) {
                std::fprintf(stderr, "mrope table: %s\n", err.c_str());
                return 1;
            }
            std::printf("vision encoded %zu image(s) -> %zu prompt tokens (delta=%d) in %.1f ms\n",
                        o.image_paths.size(), ids.size(), pos_delta, vis_ms);
        }

        const auto t0 = std::chrono::steady_clock::now();
        int first_tok = 0;
        std::vector<float> h_last_r39;
        if (!prefill_prompt_with_drafters(eng, mtp_eng.get(), (df2_mod && df2_mod->ready()) ? df2_mod.get() : nullptr,
                                          ids.data(), static_cast<int>(ids.size()), o.max_tokens,
                                          spans.empty() ? nullptr : spans.data(), spans.size(),
                                          first_tok, h_last_r39, model.cfg.hcD(), err)) {
            std::fprintf(stderr, "prefill: %s\n", err.c_str());
            return 1;
        }
        const double pf = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::printf("prefill %zu tokens: %.3f s (%.1f tok/s)\n", ids.size(), pf, ids.size() / std::max(1e-9, pf));

        std::vector<int> out;
        MtpStats ms{};
        Df2Stats ds{};
        const auto t1 = std::chrono::steady_clock::now();
        if (o.gen > 0) {
            if (df2_mod && df2_mod->ready() && spans.empty()) {
                if (!df2_mod->generate_greedy(eng, first_tok, o.gen, o.df2_k, o.draft_conf, out, ds, err)) {
                    std::fprintf(stderr, "dflash2 generate: %s\n", err.c_str());
                    return 1;
                }
            } else if (mtp_eng && spans.empty()) {
                float* d_r39 = nullptr;
                cudaMalloc(reinterpret_cast<void**>(&d_r39), h_last_r39.size() * sizeof(float));
                cudaMemcpy(d_r39, h_last_r39.data(), h_last_r39.size() * sizeof(float), cudaMemcpyHostToDevice);
                const bool ok = mtp_eng->generate_greedy(eng, first_tok, d_r39, o.gen, o.mtp_steps, out, ms, err, ids.data(), static_cast<int>(ids.size()));
                cudaFree(d_r39);
                if (!ok) { std::fprintf(stderr, "mtp generate: %s\n", err.c_str()); return 1; }
            } else {
                int tok = first_tok;
                out.push_back(tok);
                std::vector<int> top1;
                for (int g = 1; g < o.gen; ++g) {
                    if (!eng.forward_top1(&tok, 1, top1, err)) { std::fprintf(stderr, "decode: %s\n", err.c_str()); return 1; }
                    tok = top1[0];
                    out.push_back(tok);
                }
            }
        }
        const double dg = std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count();
        std::printf("ids:");
        for (int t : out) std::printf(" %d", t);
        std::printf("\n");
        if (o.gen > 1) {
            std::printf("decode %d tokens: %.3f s (%.2f tok/s)", o.gen - 1, dg, (o.gen - 1) / std::max(1e-9, dg));
            if (df2_mod && df2_mod->ready() && ds.verify_cycles > 0) {
                std::printf(" [DFlash2 cycles=%d acc=%d/%d (%.1f%%) tok/verify=%.2f]",
                            ds.verify_cycles, ds.draft_accepted, ds.draft_proposed,
                            100.0 * ds.draft_accepted / std::max(1, ds.draft_proposed),
                            static_cast<double>(o.gen - 1) / ds.verify_cycles);
            } else if (mtp_eng && ms.verify_cycles > 0) {
                std::printf(" [MTP cycles=%d acc=%d/%d (%.1f%%) tok/verify=%.2f]",
                            ms.verify_cycles, ms.draft_accepted, ms.draft_proposed,
                            100.0 * ms.draft_accepted / std::max(1, ms.draft_proposed),
                            static_cast<double>(o.gen - 1) / ms.verify_cycles);
            }
            std::printf("\n");
        }

        if (o.mtp_check && (mtp_eng || (df2_mod && df2_mod->ready())) && o.gen > 0) {
            eng.reset();
            int p_first = 0;
            std::vector<float> dummy_r39;
            if (!prefill_prompt_with_drafters(eng, nullptr, nullptr, ids.data(), static_cast<int>(ids.size()), o.max_tokens,
                                              spans.empty() ? nullptr : spans.data(), spans.size(),
                                              p_first, dummy_r39, model.cfg.hcD(), err)) {
                std::fprintf(stderr, "spec-check plain prefill: %s\n", err.c_str());
                return 1;
            }
            std::vector<int> plain_out = {p_first};
            int tok = p_first;
            std::vector<int> top1;
            for (int g = 1; g < o.gen; ++g) {
                if (!eng.forward_top1(&tok, 1, top1, err)) { std::fprintf(stderr, "spec-check plain decode: %s\n", err.c_str()); return 1; }
                tok = top1[0];
                plain_out.push_back(tok);
            }
            const bool same = (out == plain_out);
            size_t match_n = 0;
            while (match_n < out.size() && match_n < plain_out.size() && out[match_n] == plain_out[match_n]) ++match_n;
            std::printf("SPEC-CHECK %s: %zu/%zu greedy tokens identical\n", same ? "PASS" : "FAIL", match_n, out.size());
            if (!same) return 1;
        }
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
            std::printf("job %s: %d tokens, %.2f s%s\n", id.c_str(), P, s, nan ? " NAN" : "");
            std::fflush(stdout);
            ++n_jobs;
        }
        std::printf("%d jobs done\n", n_jobs);
        return 0;
    }
    std::fprintf(stderr, "nothing to do: give --serve, --features, --selfcheck, --ple-check, --ids, --jobs, or --bench-ctx\n");
    return 2;
}
