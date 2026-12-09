// tests/q4lite/q4_attn_test.cu - runs the q4lite token mixers (q4_gdn / q4_attn) on the data written by q4_attn_ref.py gen and writes DIR/gpu/* for q4_attn_ref.py cmp.
//   q4_attn_test DIR [--no-tc] [--fp32-indexer] [--time]
// The manifest is read with a tiny scanner (the ops' "kind", "n", "keep" fields in order; the scenario name), no JSON library.
#include "../../src/q4lite/q4_attn.hpp"
#include "../../src/q4lite/q4_gdn.hpp"

#include <cuda_runtime.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>
#if defined(_WIN32)
#include <direct.h>
#define MKDIR(p) _mkdir(p)
#else
#include <sys/stat.h>
#define MKDIR(p) mkdir(p, 0755)
#endif

using namespace strata::q4lite;

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); std::exit(2); } } while (0)

static std::string DIR;
static std::vector<char> readfile(const std::string& n) {
    std::ifstream f(n, std::ios::binary);
    if (!f) { std::fprintf(stderr, "cannot open %s\n", n.c_str()); std::exit(2); }
    return std::vector<char>((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}
static float* upload(const std::string& n, size_t* count = nullptr) {
    auto b = readfile(DIR + "/" + n);
    float* d = nullptr;
    CK(cudaMalloc(&d, b.size()));
    CK(cudaMemcpy(d, b.data(), b.size(), cudaMemcpyHostToDevice));
    if (count) *count = b.size() / 4;
    return d;
}
static void writefile(const std::string& n, const void* p, size_t bytes) {
    std::ofstream f(DIR + "/gpu/" + n, std::ios::binary);
    f.write((const char*) p, (std::streamsize) bytes);
}
static void dl_write(const std::string& n, const void* dev, size_t bytes) {
    std::vector<char> h(bytes);
    CK(cudaMemcpy(h.data(), dev, bytes, cudaMemcpyDeviceToHost));
    writefile(n, h.data(), bytes);
}
struct Op { std::string kind; int n = 0, keep = 0; };

static std::vector<Op> parse_ops(const std::string& man, std::string& scenario) {
    std::vector<Op> ops;
    size_t p = man.find("\"scenario\": \"");
    scenario = man.substr(p + 13, man.find('"', p + 13) - (p + 13));
    size_t at = 0;
    while ((at = man.find("{\"kind\": \"", at)) != std::string::npos) {
        Op o;
        size_t k = at + 10;
        o.kind = man.substr(k, man.find('"', k) - k);
        size_t pn = man.find("\"n\": ", at), pk = man.find("\"keep\": ", at);
        o.n = std::atoi(man.c_str() + pn + 5);
        o.keep = std::atoi(man.c_str() + pk + 8);
        ops.push_back(o);
        at = pk;
    }
    return ops;
}

// --graph: single-token runs go through ONE captured graph of attn_decode_dev, replayed for every token with only set_pos + input copies outside it
static cudaGraphExec_t g_exec = nullptr;
static AttnDecodeDev g_dev;
static float *g_q = nullptr, *g_k = nullptr, *g_v = nullptr, *g_ix = nullptr;
static bool graph_step(const AttnShape& s, const AttnWeights& w, const AttnState& state, AttnScratch& sc, const float* q, const float* k, const float* v,
                       const float* ix, int pos, float* out, cudaStream_t st, std::string& err) {
    const size_t nq = (size_t) s.nh * 2 * s.hd, nk = (size_t) s.nkv * s.hd, nix = (size_t) s.ix_width();
    if (!g_exec) {
        CK(cudaMalloc(&g_q, nq * 4)); CK(cudaMalloc(&g_k, nk * 4)); CK(cudaMalloc(&g_v, nk * 4)); CK(cudaMalloc(&g_ix, nix * 4));
        void* dm = nullptr;
        CK(cudaMalloc(&dm, attn_decode_dev_bytes()));
        attn_decode_dev_assign(dm, g_dev);
        CK(cudaMemcpyAsync(g_q, q, nq * 4, cudaMemcpyDeviceToDevice, st)); CK(cudaMemcpyAsync(g_k, k, nk * 4, cudaMemcpyDeviceToDevice, st));
        CK(cudaMemcpyAsync(g_v, v, nk * 4, cudaMemcpyDeviceToDevice, st)); CK(cudaMemcpyAsync(g_ix, ix, nix * 4, cudaMemcpyDeviceToDevice, st));
        attn_decode_set_pos(s, g_dev, pos, st);
        if (!attn_decode_dev(s, w, state, sc, g_dev, g_q, g_k, g_v, g_ix, out, st, err)) return false;   // warm-up, eager
        CK(cudaStreamSynchronize(st));
        CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
        const bool ok = attn_decode_dev(s, w, state, sc, g_dev, g_q, g_k, g_v, g_ix, out, st, err);
        cudaGraph_t g = nullptr;
        CK(cudaStreamEndCapture(st, &g));
        if (!ok) return false;
        CK(cudaGraphInstantiate(&g_exec, g, 0));
        cudaGraphDestroy(g);
        std::printf("graph captured\n");
    }
    CK(cudaMemcpyAsync(g_q, q, nq * 4, cudaMemcpyDeviceToDevice, st)); CK(cudaMemcpyAsync(g_k, k, nk * 4, cudaMemcpyDeviceToDevice, st));
    CK(cudaMemcpyAsync(g_v, v, nk * 4, cudaMemcpyDeviceToDevice, st)); CK(cudaMemcpyAsync(g_ix, ix, nix * 4, cudaMemcpyDeviceToDevice, st));
    attn_decode_set_pos(s, g_dev, pos, st);
    CK(cudaGraphLaunch(g_exec, st));
    return true;
}

// --graphwin: verify windows through captured graphs (one verify graph and one commit graph per window size n; the accepted count goes in as a device int, the position
// through attn_win_set_pos), replayed for every window of that size
struct WinGraphs { cudaGraphExec_t v = nullptr, c = nullptr; };
static std::map<int, WinGraphs> g_wg;
static int32_t* g_keep = nullptr;
static AttnWinDev g_win;
static float *gw_q = nullptr, *gw_k = nullptr, *gw_v = nullptr, *gw_ix = nullptr;       // attention window inputs (fixed addresses)
static float *gw_qkv = nullptr, *gw_z = nullptr, *gw_a = nullptr, *gw_b = nullptr;     // GDN window inputs

static void win_set_keep(int keep, cudaStream_t st) { CK(cudaMemcpyAsync(g_keep, &keep, 4, cudaMemcpyHostToDevice, st)); CK(cudaStreamSynchronize(st)); }
template <class FV, class FC>
static bool win_graphs(int n, cudaStream_t st, FV fv, FC fc, std::string& err) {
    if (g_wg.count(n)) return true;
    // warm-up (eager): verify, then commit nothing (keep 0) so the state is as before
    win_set_keep(0, st);
    if (!fv(err) || !fc(err)) return false;
    CK(cudaStreamSynchronize(st));
    WinGraphs g;
    for (int which = 0; which < 2; ++which) {
        CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
        const bool ok = which == 0 ? fv(err) : fc(err);
        cudaGraph_t gr = nullptr;
        CK(cudaStreamEndCapture(st, &gr));
        if (!ok) return false;
        CK(cudaGraphInstantiate(which == 0 ? &g.v : &g.c, gr, 0));
        cudaGraphDestroy(gr);
    }
    g_wg[n] = g;
    std::printf("window graphs captured for n=%d\n", n);
    return true;
}

int main(int argc, char** argv) {
    if (argc < 2) { std::fprintf(stderr, "usage: q4_attn_test DIR [--no-tc] [--fp32-indexer] [--time]\n"); return 2; }
    DIR = argv[1];
    bool no_tc = false, fp32_ix = false, do_time = false, use_graph = false, use_gw = false;
    int arg_maxn = 0, arg_maxctx = 0, bigrun = 0;
    int bench_ctx = 0;
    for (int i = 2; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--no-tc")) no_tc = true;
        else if (!std::strcmp(argv[i], "--fp32-indexer")) fp32_ix = true;
        else if (!std::strcmp(argv[i], "--time")) do_time = true;
        else if (!std::strcmp(argv[i], "--graph")) use_graph = true;
        else if (!std::strcmp(argv[i], "--graphwin")) use_gw = true;
        else if (!std::strcmp(argv[i], "--maxn") && i + 1 < argc) arg_maxn = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--bigrun") && i + 1 < argc) bigrun = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--maxctx") && i + 1 < argc) arg_maxctx = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--bench") && i + 1 < argc) bench_ctx = std::atoi(argv[++i]);
    }
    MKDIR((DIR + "/gpu").c_str());
    auto mb = readfile(DIR + "/manifest.json");
    std::string scenario;
    std::vector<Op> ops = parse_ops(std::string(mb.begin(), mb.end()), scenario);
    cudaDeviceProp prop;
    CK(cudaGetDeviceProperties(&prop, 0));
    std::printf("device %s sm_%d%d, scenario %s, %zu ops\n", prop.name, prop.major, prop.minor, scenario.c_str(), ops.size());
    cudaStream_t st;
    CK(cudaStreamCreate(&st));
    std::string err;
    int bad = 0;

    if (scenario == "gdn") {
        GdnShape s;
        const int max_n = 1024;
        float* conv = upload("w.conv.f32");
        float* A_log = upload("w.A_log.f32");
        float* dt = upload("w.dt_bias.f32");
        float* norm = upload("w.norm.f32");
        float* ssm_a = nullptr;
        CK(cudaMalloc(&ssm_a, s.hv * 4));
        gdn_ssm_a_from_alog(A_log, ssm_a, s.hv, st);
        GdnWeights w{conv, ssm_a, dt, norm};
        GdnState state;
        CK(cudaMalloc(&state.S, gdn_state_bytes(s)));
        CK(cudaMalloc(&state.hist, gdn_hist_bytes(s)));
        gdn_state_reset(s, state, st);
        GdnScratch sc;
        void* sb = nullptr;
        CK(cudaMalloc(&sb, gdn_scratch_bytes(s, max_n)));
        gdn_scratch_assign(s, max_n, sb, sc);
        GdnVerifyBuf vb;
        void* vbm = nullptr;
        CK(cudaMalloc(&vbm, gdn_verify_bytes(s)));
        gdn_verify_assign(s, vbm, vb);
        float* y = nullptr;
        CK(cudaMalloc(&y, (size_t) max_n * s.val_dim() * 4));
        for (size_t i = 0; i < ops.size(); ++i) {
            const Op& o = ops[i];
            float* qkv = upload("op" + std::to_string(i) + ".qkv.f32");
            float* z = upload("op" + std::to_string(i) + ".z.f32");
            float* a = upload("op" + std::to_string(i) + ".a.f32");
            float* b = upload("op" + std::to_string(i) + ".b.f32");
            bool ok;
            if (o.kind == "run") ok = gdn_run(s, w, state, sc, qkv, z, a, b, o.n, y, st, err);
            else if (use_gw) {
                if (!g_keep) {
                    CK(cudaMalloc(&g_keep, 16));
                    CK(cudaMalloc(&gw_qkv, (size_t) 16 * s.conv_dim() * 4)); CK(cudaMalloc(&gw_z, (size_t) 16 * s.val_dim() * 4));
                    CK(cudaMalloc(&gw_a, 16 * s.hv * 4)); CK(cudaMalloc(&gw_b, 16 * s.hv * 4));
                }
                auto fv = [&](std::string& e) { return gdn_verify(s, w, state, sc, vb, gw_qkv, gw_z, gw_a, gw_b, o.n, y, st, e); };
                auto fc = [&](std::string& e) { return gdn_commit_dev(s, w, state, sc, vb, o.n, g_keep, st, e); };
                CK(cudaMemcpyAsync(gw_qkv, qkv, (size_t) o.n * s.conv_dim() * 4, cudaMemcpyDeviceToDevice, st));
                CK(cudaMemcpyAsync(gw_z, z, (size_t) o.n * s.val_dim() * 4, cudaMemcpyDeviceToDevice, st));
                CK(cudaMemcpyAsync(gw_a, a, (size_t) o.n * s.hv * 4, cudaMemcpyDeviceToDevice, st));
                CK(cudaMemcpyAsync(gw_b, b, (size_t) o.n * s.hv * 4, cudaMemcpyDeviceToDevice, st));
                ok = win_graphs(o.n, st, fv, fc, err);
                if (ok) {
                    CK(cudaGraphLaunch(g_wg[o.n].v, st));
                    win_set_keep(o.keep, st);
                    CK(cudaGraphLaunch(g_wg[o.n].c, st));
                }
            } else {
                ok = gdn_verify(s, w, state, sc, vb, qkv, z, a, b, o.n, y, st, err);
                if (ok) ok = gdn_commit(s, w, state, sc, vb, o.keep, st, err);
            }
            CK(cudaStreamSynchronize(st));
            if (!ok) { std::printf("op%zu %s n=%d FAILED: %s\n", i, o.kind.c_str(), o.n, err.c_str()); bad = 1; break; }
            dl_write("op" + std::to_string(i) + ".y.f32", y, (size_t) o.n * s.val_dim() * 4);
            cudaFree(qkv); cudaFree(z); cudaFree(a); cudaFree(b);
        }
        dl_write("final.S.f32", state.S, gdn_state_bytes(s));
        dl_write("final.hist.f32", state.hist, gdn_hist_bytes(s));
        if (do_time) {   // decode step time (state carried, N = 1), 200 steps
            float* qkv = upload("op0.qkv.f32"); float* z = upload("op0.z.f32"); float* a = upload("op0.a.f32"); float* b = upload("op0.b.f32");
            cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
            for (int rep = 0; rep < 20; ++rep) gdn_run(s, w, state, sc, qkv, z, a, b, 1, y, st, err);
            cudaEventRecord(e0, st);
            for (int rep = 0; rep < 200; ++rep) gdn_run(s, w, state, sc, qkv, z, a, b, 1, y, st, err);
            cudaEventRecord(e1, st); cudaEventSynchronize(e1);
            float ms; cudaEventElapsedTime(&ms, e0, e1);
            std::printf("TIME gdn decode step (gates + conv + step + norm, 1 layer): %.1f us\n", ms * 1000.0f / 200);
        }
    } else {
        AttnShape s;
        const int max_n = arg_maxn ? arg_maxn : 1024, max_ctx = arg_maxctx ? arg_maxctx : 8192;
        std::string e2;
        if (!attn_global_init(s, max_ctx, e2)) { std::fprintf(stderr, "%s\n", e2.c_str()); return 2; }
        float *qw = upload("w.q_norm.f32"), *kw = upload("w.k_norm.f32"), *iqw = upload("w.ix_q_ln.f32"), *ikw = upload("w.ix_k_ln.f32");
        float* gam = nullptr;
        CK(cudaMalloc(&gam, (s.hd * 2 + s.ixd * 2) * 4));
        attn_gamma_1pw(qw, gam, s.hd, st);
        attn_gamma_1pw(kw, gam + s.hd, s.hd, st);
        attn_gamma_1pw(iqw, gam + 2 * s.hd, s.ixd, st);
        attn_gamma_1pw(ikw, gam + 2 * s.hd + s.ixd, s.ixd, st);
        AttnWeights w{gam, gam + s.hd, gam + 2 * s.hd, gam + 2 * s.hd + s.ixd};
        AttnState state;
        void* stm = nullptr;
        CK(cudaMalloc(&stm, attn_state_bytes(s, max_ctx)));
        attn_state_assign(s, max_ctx, stm, state);
        attn_state_reset(s, state, st);
        AttnScratch sc;
        void* scm = nullptr;
        CK(cudaMalloc(&scm, attn_scratch_bytes(s, max_n, max_ctx)));
        attn_scratch_assign(s, max_n, max_ctx, scm, sc);
        AttnVerifyBuf vb;
        void* vbm = nullptr;
        CK(cudaMalloc(&vbm, attn_verify_bytes(s)));
        attn_verify_assign(s, vbm, vb);
        float* out = nullptr;
        CK(cudaMalloc(&out, (size_t) max_n * s.q_width() * 4));
        AttnOptions opt;
        opt.score_tc = opt.prompt_tc = !no_tc;
        opt.ix_native = !fp32_ix;
        int pos = 0;
        std::vector<float*> keepbufs;
        for (size_t i = 0; i < ops.size(); ++i) {
            const Op& o = ops[i];
            std::string p = "op" + std::to_string(i);
            float* q = upload(p + ".q.f32"); float* k = upload(p + ".k.f32"); float* v = upload(p + ".v.f32"); float* ix = upload(p + ".idx.f32");
            bool ok;
            if (o.kind == "run" && o.n == 1 && use_graph) ok = graph_step(s, w, state, sc, q, k, v, ix, pos, out, st, err);
            else if (o.kind == "run") ok = attn_run(s, w, state, sc, q, k, v, ix, o.n, pos, out, st, err, opt);
            else if (use_gw) {
                if (!g_keep) {
                    CK(cudaMalloc(&g_keep, 16));
                    void* wm = nullptr;
                    CK(cudaMalloc(&wm, attn_win_dev_bytes(s)));
                    attn_win_dev_assign(s, wm, g_win);
                    CK(cudaMalloc(&gw_q, (size_t) 16 * s.nh * 2 * s.hd * 4)); CK(cudaMalloc(&gw_k, (size_t) 16 * s.kv_width() * 4));
                    CK(cudaMalloc(&gw_v, (size_t) 16 * s.kv_width() * 4)); CK(cudaMalloc(&gw_ix, (size_t) 16 * s.ix_width() * 4));
                }
                auto fv = [&](std::string& e) { return attn_window_dev(s, w, state, sc, g_win, vb, o.n, gw_q, gw_k, gw_v, gw_ix, out, st, e); };
                auto fc = [&](std::string& e) { return attn_window_commit_dev(s, w, state, g_win, vb, o.n, g_keep, st, e); };
                CK(cudaMemcpyAsync(gw_q, q, (size_t) o.n * s.nh * 2 * s.hd * 4, cudaMemcpyDeviceToDevice, st));
                CK(cudaMemcpyAsync(gw_k, k, (size_t) o.n * s.kv_width() * 4, cudaMemcpyDeviceToDevice, st));
                CK(cudaMemcpyAsync(gw_v, v, (size_t) o.n * s.kv_width() * 4, cudaMemcpyDeviceToDevice, st));
                CK(cudaMemcpyAsync(gw_ix, ix, (size_t) o.n * s.ix_width() * 4, cudaMemcpyDeviceToDevice, st));
                attn_win_set_pos(s, g_win, pos, o.n, st);
                ok = win_graphs(o.n, st, fv, fc, err);   // warm-up + capture use the positions just set (eager verify writes the window, the keep-0 commit restores the tail)
                if (ok) {
                    attn_win_set_pos(s, g_win, pos, o.n, st);
                    CK(cudaGraphLaunch(g_wg[o.n].v, st));
                    win_set_keep(o.keep, st);
                    CK(cudaGraphLaunch(g_wg[o.n].c, st));
                }
            } else {
                ok = attn_run(s, w, state, sc, q, k, v, ix, o.n, pos, out, st, err, opt, &vb);
                if (ok) ok = attn_rollback(s, w, state, sc, vb, o.keep, st, err, opt);
            }
            CK(cudaStreamSynchronize(st));
            if (!ok) { std::printf("op%zu %s n=%d FAILED: %s\n", i, o.kind.c_str(), o.n, err.c_str()); bad = 1; break; }
            dl_write(p + ".y.f32", out, (size_t) o.n * s.q_width() * 4);
            dl_write(p + ".sel.i32", sc.sel_ids, (size_t) o.n * sc.cap * 4);
            pos += o.keep;
            cudaFree(q); cudaFree(k); cudaFree(v); cudaFree(ix);
        }
        if (do_time && !bad) {   // decode step time at the final context: re-run the last token position repeatedly
            const int ctx = pos;
            float* q = upload("op0.q.f32"); float* k = upload("op0.k.f32"); float* v = upload("op0.v.f32"); float* ix = upload("op0.idx.f32");
            cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
            for (int rep = 0; rep < 10; ++rep) attn_run(s, w, state, sc, q, k, v, ix, 1, ctx - 1, out, st, err, opt);
            cudaEventRecord(e0, st);
            for (int rep = 0; rep < 100; ++rep) attn_run(s, w, state, sc, q, k, v, ix, 1, ctx - 1, out, st, err, opt);
            cudaEventRecord(e1, st); cudaEventSynchronize(e1);
            float ms; cudaEventElapsedTime(&ms, e0, e1);
            std::printf("TIME attention decode step at ctx %d (norm+rope, kv, indexer, select, attn, gate; 1 layer): %.1f us\n", ctx, ms * 1000.0f / 100);
        }
        if (bigrun > 0 && !bad) {   // one attn_run of `bigrun` tokens (op0's inputs tiled): the long-chunk limits; checks only that it runs and the output is finite
            const int mc = (bigrun + 64 + 3) / 4 * 4;
            attn_global_init(s, mc, e2);
            void* stm2 = nullptr; void* scm2 = nullptr;
            CK(cudaMalloc(&stm2, attn_state_bytes(s, mc)));
            CK(cudaMalloc(&scm2, attn_scratch_bytes(s, bigrun, mc)));
            AttnState st2; AttnScratch sc2;
            attn_state_assign(s, mc, stm2, st2);
            attn_state_reset(s, st2, st);
            attn_scratch_assign(s, bigrun, mc, scm2, sc2);
            const int n0 = ops[0].n;
            size_t c0 = 0;
            float* q0 = upload("op0.q.f32", &c0); float* k0 = upload("op0.k.f32"); float* v0 = upload("op0.v.f32"); float* ix0 = upload("op0.idx.f32");
            float *q = nullptr, *k = nullptr, *v = nullptr, *ix = nullptr, *o2 = nullptr;
            const size_t wq = (size_t) s.nh * 2 * s.hd, wk = (size_t) s.kv_width(), wi = (size_t) s.ix_width();
            CK(cudaMalloc(&q, (size_t) bigrun * wq * 4)); CK(cudaMalloc(&k, (size_t) bigrun * wk * 4)); CK(cudaMalloc(&v, (size_t) bigrun * wk * 4));
            CK(cudaMalloc(&ix, (size_t) bigrun * wi * 4)); CK(cudaMalloc(&o2, (size_t) bigrun * s.q_width() * 4));
            for (int t = 0; t < bigrun; ++t) {
                const int r = t % n0;
                CK(cudaMemcpyAsync(q + (size_t) t * wq, q0 + (size_t) r * wq, wq * 4, cudaMemcpyDeviceToDevice, st));
                CK(cudaMemcpyAsync(k + (size_t) t * wk, k0 + (size_t) r * wk, wk * 4, cudaMemcpyDeviceToDevice, st));
                CK(cudaMemcpyAsync(v + (size_t) t * wk, v0 + (size_t) r * wk, wk * 4, cudaMemcpyDeviceToDevice, st));
                CK(cudaMemcpyAsync(ix + (size_t) t * wi, ix0 + (size_t) r * wi, wi * 4, cudaMemcpyDeviceToDevice, st));
            }
            CK(cudaStreamSynchronize(st));
            auto t0 = std::chrono::steady_clock::now();
            const bool ok = attn_run(s, w, st2, sc2, q, k, v, ix, bigrun, 0, o2, st, err, opt);
            CK(cudaStreamSynchronize(st));
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            std::vector<float> h((size_t) bigrun * s.q_width());
            CK(cudaMemcpy(h.data(), o2, h.size() * 4, cudaMemcpyDeviceToHost));
            size_t nonfinite = 0;
            for (float f : h) if (!(f == f) || f > 1e30f || f < -1e30f) ++nonfinite;
            std::printf("BIGRUN N=%d: %s %s, %.1f ms (%.0f tokens/s per layer), %zu non-finite outputs\n", bigrun, ok ? "ok" : "FAILED", ok ? "" : err.c_str(), ms, bigrun / (ms / 1000.0), nonfinite);
            if (!ok || nonfinite) bad = 1;
        }
        if (bench_ctx > 0 && !bad) {   // timing only: fill a long context with the first op's inputs repeated (random data), then time decode steps at its end
            const int mc = (bench_ctx + 64 + 3) / 4 * 4;
            attn_global_init(s, mc, e2);
            void* stm2 = nullptr; void* scm2 = nullptr;
            CK(cudaMalloc(&stm2, attn_state_bytes(s, mc)));
            CK(cudaMalloc(&scm2, attn_scratch_bytes(s, max_n, mc)));
            AttnState st2; AttnScratch sc2;
            attn_state_assign(s, mc, stm2, st2);
            attn_state_reset(s, st2, st);
            attn_scratch_assign(s, max_n, mc, scm2, sc2);
            float* q = upload("op0.q.f32"); float* k = upload("op0.k.f32"); float* v = upload("op0.v.f32"); float* ix = upload("op0.idx.f32");
            int p = 0;
            const int chunk = ops[0].n;   // op0 is a run of n tokens
            while (p + chunk <= bench_ctx) {
                if (!attn_run(s, w, st2, sc2, q, k, v, ix, chunk, p, out, st, err, opt)) { std::printf("bench fill failed: %s\n", err.c_str()); bad = 1; break; }
                p += chunk;
            }
            while (!bad && p < bench_ctx) {
                if (!attn_run(s, w, st2, sc2, q, k, v, ix, 1, p, out, st, err, opt)) { std::printf("bench fill failed: %s\n", err.c_str()); bad = 1; break; }
                ++p;
            }
            CK(cudaStreamSynchronize(st));
            if (g_exec) { cudaGraphExecDestroy(g_exec); g_exec = nullptr; }
            if (!bad) {
                cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
                for (int rep = 0; rep < 10; ++rep) (use_graph ? graph_step(s, w, st2, sc2, q, k, v, ix, bench_ctx - 1, out, st, err) : attn_run(s, w, st2, sc2, q, k, v, ix, 1, bench_ctx - 1, out, st, err, opt));
                cudaEventRecord(e0, st);
                for (int rep = 0; rep < 100; ++rep) (use_graph ? graph_step(s, w, st2, sc2, q, k, v, ix, bench_ctx - 1, out, st, err) : attn_run(s, w, st2, sc2, q, k, v, ix, 1, bench_ctx - 1, out, st, err, opt));
                cudaEventRecord(e1, st); cudaEventSynchronize(e1);
                float ms; cudaEventElapsedTime(&ms, e0, e1);
                std::printf("TIME attention decode step at ctx %d: %.1f us (1 layer; norm+rope, kv append, indexer append, scores, top-k, attention, gate)\n", bench_ctx, ms * 1000.0f / 100);
                // prefill speed of the chunk path at this context depth: one chunk of `chunk` tokens
                cudaEventRecord(e0, st);
                for (int rep = 0; rep < 5; ++rep) attn_run(s, w, st2, sc2, q, k, v, ix, chunk, bench_ctx - chunk, out, st, err, opt);
                cudaEventRecord(e1, st); cudaEventSynchronize(e1);
                cudaEventElapsedTime(&ms, e0, e1);
                std::printf("TIME attention prefill chunk of %d tokens ending at ctx %d: %.1f us per layer (%.0f tokens/s per layer)\n", chunk, bench_ctx, ms * 1000.0f / 5, chunk / (ms / 5 / 1000.0f));
            }
        }
    }
    CK(cudaStreamSynchronize(st));
    std::printf(bad ? "RUN FAILED\n" : "RUN DONE\n");
    return bad;
}
