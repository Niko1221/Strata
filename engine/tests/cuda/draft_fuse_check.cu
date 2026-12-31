// draft_fuse_check.cu - the joined kernels of the draft step (kernels/draft_fuse.hpp) against the engine's own ones, byte by byte, on random data:
// each group launched on its own and as one linked graph, 20 times.  Built against the engine's kernel library (kernel_check.sh).  Exit 0: all the same.
// The last lines are times of linked chains of both kinds (weights cold and warm), for the test block.
#include "strata/kernels/bf16_gemv.hpp"
#include "strata/kernels/draft_fuse.hpp"
#include "strata/kernels/elementwise.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/kv_q8.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/native_qsa.hpp"
#include "strata/kernels/native_rope.hpp"
#include "strata/kernels/native_router.hpp"
#include "strata/kernels/pdl.hpp"
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"
#include "strata/kernels/rope.hpp"
#include "strata/kernels/s2_expert_grouped.hpp"
#include "strata/kernels/shared_expert.hpp"
#include "strata/kernels/verify_kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <string>
#include <vector>

using namespace strata::kernels;
#define OK(e) do { cudaError_t r_ = (e); if (r_ != cudaSuccess) { std::printf("%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(r_)); std::exit(1); } } while (0)

static std::mt19937 rng(11);
static cudaStream_t S;
static bool all_same = true;
static float rnd(float a) { return a * ((float) (rng() % 200001) / 100000.0f - 1.0f); }
static uint16_t half_of(float f) { __half h = __float2half(f); uint16_t u; std::memcpy(&u, &h, 2); return u; }
template <class T> T* dev(size_t n) { T* p = nullptr; OK(cudaMalloc((void**) &p, n * sizeof(T))); OK(cudaMemset(p, 0, n * sizeof(T))); OK(cudaDeviceSynchronize()); return p; }
template <class T> T* up(const std::vector<T>& v) { T* p = dev<T>(v.size()); OK(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice)); OK(cudaDeviceSynchronize()); return p; }
static float* floats(size_t n, float a) { std::vector<float> v(n); for (float& x : v) x = rnd(a); return up(v); }
static uint16_t* bf16s(size_t n, float a) {
    std::vector<uint16_t> v(n);
    for (uint16_t& x : v) { const float f = rnd(a); uint32_t u; std::memcpy(&u, &f, 4); x = (uint16_t) (u >> 16); }
    return up(v);
}
static uint8_t* q8_0(int in, int out) {
    const size_t nb = (size_t) in / 32 * out;
    std::vector<uint8_t> h(nb * 34);
    for (size_t b = 0; b < nb; ++b) {
        const uint16_t d = half_of(0.0005f + 0.004f * (float) (rng() % 1000) / 1000.0f);
        std::memcpy(&h[b * 34], &d, 2);
        for (int i = 0; i < 32; i += 4) { const uint32_t r = rng(); std::memcpy(&h[b * 34 + 2 + i], &r, 4); }
        if (b % 97 == 0) std::memset(&h[b * 34 + 2], 0, 32);
    }
    return up(h);
}

struct Out { const void* a; const void* b; size_t bytes; const char* name; };
// old() writes the a buffers, neu() the b buffers.  Both are cleared to the same pattern first.
static void compare(const std::string& what, const std::vector<Out>& outs, const std::function<void()>& old, const std::function<void()>& neu) {
    std::string bad;
    auto clear = [&](bool second) { for (const Out& o : outs) OK(cudaMemset(const_cast<void*>(second ? o.b : o.a), 0x5a, o.bytes)); OK(cudaDeviceSynchronize()); };   // (the kernels run on a stream that does not wait for the default one)
    clear(false);
    old();
    OK(cudaStreamSynchronize(S));
    cudaGraph_t gr;
    cudaGraphExec_t ex;
    OK(cudaStreamBeginCapture(S, cudaStreamCaptureModeThreadLocal));
    pdl_scope() = pdl_supported();
    neu();
    pdl_scope() = false;
    OK(cudaStreamEndCapture(S, &gr));
    OK(cudaGraphInstantiate(&ex, gr, 0));
    for (int rep = 0; rep < 21; ++rep) {
        clear(true);
        if (rep == 0) neu();
        else OK(cudaGraphLaunch(ex, S));
        OK(cudaStreamSynchronize(S));
        for (const Out& o : outs) {
            std::vector<uint8_t> x(o.bytes), y(o.bytes);
            OK(cudaMemcpy(x.data(), o.a, o.bytes, cudaMemcpyDeviceToHost));
            OK(cudaMemcpy(y.data(), o.b, o.bytes, cudaMemcpyDeviceToHost));
            size_t n = 0;
            for (size_t i = 0; i + 4 <= o.bytes; i += 4) n += std::memcmp(&x[i], &y[i], 4) != 0;
            if (n != 0 && bad.size() < 200) bad += std::string(" ") + o.name + (rep == 0 ? " (alone): " : " (linked): ") + std::to_string(n) + " of " + std::to_string(o.bytes / 4) + " words;";
        }
        if (!bad.empty()) break;
    }
    OK(cudaGraphExecDestroy(ex));
    OK(cudaGraphDestroy(gr));
    std::printf("%-34s %s%s\n", what.c_str(), bad.empty() ? "same" : "DIFFERS", bad.c_str());
    std::fflush(stdout);
    all_same = all_same && bad.empty();
}
static double chain_us(const std::function<void(int)>& f, bool linked) {   // one launch group on the clock, in a chain of 32
    cudaGraph_t gr;
    cudaGraphExec_t ex;
    OK(cudaStreamBeginCapture(S, cudaStreamCaptureModeThreadLocal));
    pdl_scope() = linked && pdl_supported();
    for (int i = 0; i < 32; ++i) f(i);
    pdl_scope() = false;
    OK(cudaStreamEndCapture(S, &gr));
    OK(cudaGraphInstantiate(&ex, gr, 0));
    cudaEvent_t e0, e1;
    OK(cudaEventCreate(&e0));
    OK(cudaEventCreate(&e1));
    std::vector<float> ms;
    for (int r = 0; r < 15; ++r) {
        OK(cudaEventRecord(e0, S));
        OK(cudaGraphLaunch(ex, S));
        OK(cudaEventRecord(e1, S));
        OK(cudaEventSynchronize(e1));
        float m = 0;
        OK(cudaEventElapsedTime(&m, e0, e1));
        ms.push_back(m);
    }
    std::sort(ms.begin(), ms.end());
    OK(cudaEventDestroy(e0)); OK(cudaEventDestroy(e1));
    OK(cudaGraphExecDestroy(ex)); OK(cudaGraphDestroy(gr));
    return ms[ms.size() / 2] * 1000.0 / 32;
}

int main() {
    if (!draft_fuse_supported()) { std::printf("this card or build does not run the kernels\n"); return 2; }
    OK(cudaStreamCreateWithFlags(&S, cudaStreamNonBlocking));
    constexpr int N = 2048, HC = 4, NH = 16, HD = 256, TM = kDraftFuseMaxT;
    constexpr float EPS = 1e-6f;
    const QsaShapes sh = qsa_real_shapes();
    const RopeScaling rs = rope_scaling();
    if (sh.n_head != NH || sh.n_head_kv != 2 || sh.head_dim != HD) { std::printf("another geometry\n"); return 2; }

    // ---- the inputs
    constexpr int VOC = 1000;
    uint16_t* table = bf16s((size_t) VOC * N, 0.05f);
    std::vector<int32_t> tk(TM);
    for (int32_t& t : tk) t = (int32_t) (rng() % VOC);
    int32_t* tok = up(tk);
    float *g_e = floats(N, 1.5f), *g_h = floats(HC * N, 1.5f), *Rin = floats((size_t) TM * HC * N, 3.0f);
    uint8_t *w_e = q8_0(N, N), *w_h = q8_0(N, N);
    float *emb = dev<float>(TM * N), *en = dev<float>(TM * N), *hn = dev<float>(TM * HC * N), *e2 = dev<float>(TM * N), *h2 = dev<float>(TM * HC * N);
    float *Ra = dev<float>(TM * HC * N), *Rb = dev<float>(TM * HC * N);
    const size_t eb = 64 * 36, hb = 256 * 36;
    uint8_t *qe_a = dev<uint8_t>(TM * eb), *qe_b = dev<uint8_t>(TM * eb), *qh_a = dev<uint8_t>(TM * hb), *qh_b = dev<uint8_t>(TM * hb);
    int32_t *src = up(std::vector<int32_t>{5, 6, 7, 8, 9, 10, 11}), *cp_a = dev<int32_t>(8), *cp_b = dev<int32_t>(8);
    for (int T = 1; T <= TM; ++T) {
        auto old = [&] {
            const MappedCopy c{cp_a, src, 7};
            copy_from_mapped_multi(&c, 1, S);
            iq_embed_rows(30, table, N * 2, tok, T, N, emb, S);
            native_qsa_rms_norm_weighted(emb, g_e, en, N, T, EPS, S);
            native_quantize_q8_1(en, qe_a, N, T, S);
            native_qsa_rms_norm_weighted(Rin, g_h, hn, HC * N, T, EPS, S);
            native_quantize_q8_1(hn, qh_a, N, T * HC, S);
            for (int t = 0; t < T; ++t) {
                native_mmvq(8, w_e, qe_a + t * eb, e2 + t * N, N, N, 1, S);
                native_mmvq(8, w_h, qh_a + t * hb, h2 + t * HC * N, N, N, HC, S);
            }
            add_streams_broadcast(h2, e2, Ra, N, HC, T, S);
        };
        auto neu = [&] {
            DraftFront f;
            f.table = table; f.row_bytes = N * 2; f.tok = tok; f.g_emb = g_e; f.g_hid = g_h; f.R = Rin; f.xq_e = qe_b; f.xq_h = qh_b; f.n_tok = T;
            f.n_copy = 1; f.copy[0] = MappedCopy{cp_b, src, 7};
            draft_front(f, S);
            draft_in(w_e, w_h, qe_b, qh_b, Rb, T, S);
        };
        compare("inputs, T=" + std::to_string(T), {{cp_a, cp_b, 28, "copies"}, {qe_a, qe_b, T * eb, "embedding"}, {qh_a, qh_b, T * hb, "residual"}, {Ra, Rb, (size_t) T * HC * N * 4, "R"}}, old, neu);
    }

    // ---- K, V, Q, their norms and the append
    constexpr int CELLS = 32768;
    uint8_t *w_k = q8_0(N, 512), *w_v = q8_0(N, 512), *w_q = q8_0(N, 8192);
    float *g_k = floats(HD, 1.5f), *g_q = floats(HD, 1.5f);
    std::vector<int32_t> pages(CELLS / sh.page_size);
    for (size_t i = 0; i < pages.size(); ++i) pages[i] = (int32_t) i;
    int32_t* pt = up(pages);
    const size_t kvb = (size_t) CELLS * 2 * HD, ksb = (size_t) CELLS * 2 * 4;
    std::vector<int8_t> kv(kvb);
    std::vector<uint16_t> ks(ksb);
    int8_t* kq[2]; int8_t* vq[2]; uint16_t* kc[2]; uint16_t* vc[2];
    for (int8_t& x : kv) x = (int8_t) ((int) (rng() % 255) - 127);
    for (uint16_t& x : ks) x = half_of(0.002f + 0.03f * (float) (rng() % 1000) / 1000.0f);
    for (int i = 0; i < 2; ++i) { kq[i] = up(kv); kc[i] = up(ks); }
    for (int8_t& x : kv) x = (int8_t) ((int) (rng() % 255) - 127);
    for (int i = 0; i < 2; ++i) { vq[i] = up(kv); vc[i] = up(ks); }
    float *k_a = dev<float>(TM * 512), *v_a = dev<float>(TM * 512), *k_b = dev<float>(TM * 512), *v_b = dev<float>(TM * 512);
    float *qf_a = dev<float>(8192), *qf_b = dev<float>(8192), *q_a = dev<float>(NH * HD), *q_b = dev<float>(NH * HD);
    float *inj0 = floats(TM * HC, 1.0f), *ia = dev<float>(TM * HC), *ib = dev<float>(TM * HC);
    for (int T = 1; T <= TM; ++T) {
        const int a = T == 1 ? 0 : (int) (rng() % T), p = 1000 + 7 * T;
        std::vector<int32_t> pos(TM * NH), step(TM * 4);
        for (int t = 0; t < TM; ++t) {
            for (int h = 0; h < NH; ++h) pos[t * NH + h] = p + t;
            step[t * 4] = p + t; step[t * 4 + 1] = p + t + 1; step[t * 4 + 2] = (p + t + 1) / 4; step[t * 4 + 3] = p + t + 1;
        }
        int32_t *d_pos = up(pos), *d_step = up(step), *d_row = up(std::vector<int32_t>{a, 0});
        const size_t cell0 = (size_t) p * 2;   // identity pages of 4 cells: [page][head][cell in page]; the pages around are compared too
        const size_t from = (cell0 - 64) / 8 * 8, rows = 256;
        auto old = [&] {
            OK(cudaMemcpyAsync(Ra, Rin, (size_t) T * HC * N * 4, cudaMemcpyDeviceToDevice, S));
            OK(cudaMemcpyAsync(ia, inj0, (size_t) T * HC * 4, cudaMemcpyDeviceToDevice, S));
            native_mmvq(8, w_k, qe_a, k_a, N, 512, T, S);
            native_mmvq(8, w_v, qe_a, v_a, N, 512, T, S);
            for (int t = 0; t < T; ++t) native_qsa_rms_norm_rope(k_a + t * 512, HD, g_k, k_a + t * 512, 2, HD, 64, EPS, rs, d_pos + t * NH, S);
            kv_append_q8_steps(kq[0], vq[0], kc[0], vc[0], pt, d_step, 4, k_a, v_a, 512, T, sh, S, nullptr);
            copy_row_to_first(d_row, Ra, HC * N, ia, HC, emb, N, S);
            native_mmvq(8, w_q, qe_a + a * eb, qf_a, N, 8192, 1, S);
            native_qsa_rms_norm_rope(qf_a, 2 * HD, g_q, q_a, NH, HD, 64, EPS, rs, d_pos + a * NH, S);
        };
        DraftHeads h;
        h.k = k_b; h.v = v_b; h.g_k = g_k; h.q_full = qf_b; h.g_q = g_q; h.q = q_b; h.pos_kv = d_pos; h.pos_q = d_pos + a * NH; h.step = d_step;
        h.k_q = kq[1]; h.v_q = vq[1]; h.k_scale = kc[1]; h.v_scale = vc[1]; h.table = pt; h.page_size = (int) sh.page_size; h.n_tok = T; h.row = d_row; h.R = Rb; h.inj = ib;
        if (!draft_heads_rope(h, rs, 64)) { std::printf("the rope configuration is not the kernel's\n"); return 2; }
        auto neu = [&] {
            // (memcpy nodes first: the kernel behind them is an ordinary launch, the ones after it are linked)
            OK(cudaMemcpyAsync(Rb, Rin, (size_t) T * HC * N * 4, cudaMemcpyDeviceToDevice, S));
            OK(cudaMemcpyAsync(ib, inj0, (size_t) T * HC * 4, cudaMemcpyDeviceToDevice, S));
            const DraftRows m[3] = {{w_k, k_b, 512, false}, {w_v, v_b, 512, false}, {w_q, qf_b, 8192, true}};
            draft_rows(m, 3, qe_a, d_row, T, S);
            draft_heads(h, S);
        };
        compare("K, V, Q, T=" + std::to_string(T) + " row " + std::to_string(a),
                {{v_a, v_b, (size_t) T * 512 * 4, "V"}, {qf_a, qf_b, 8192 * 4, "Q"}, {q_a, q_b, NH * HD * 4, "Q rotated"}, {kq[0] + from * HD, kq[1] + from * HD, rows * HD, "K codes"},
                 {vq[0] + from * HD, vq[1] + from * HD, rows * HD, "V codes"}, {kc[0] + from * 4, kc[1] + from * 4, rows * 8, "K scales"}, {vc[0] + from * 4, vc[1] + from * 4, rows * 8, "V scales"},
                 {Ra, Rb, (size_t) T * HC * N * 4, "R"}, {ia, ib, (size_t) T * HC * 4, "injection"}}, old, neu);
        // (the appended cells were cleared to 0x5a.. together with their neighbours in both copies: the attention below reads the same in both)
    }

    // ---- the attention
    QsaAttnPools pools;
    pools.k_q = kq[0]; pools.v_q = vq[0]; pools.k_scale = kc[0]; pools.v_scale = vc[0]; pools.page_table = pt;
    std::vector<int32_t> id(CELLS);
    for (int i = 0; i < CELLS; ++i) id[(size_t) i] = i;
    int32_t* ids = up(id);
    const size_t sf = qsa_decode_attn_scratch_floats(CELLS, sh);
    float *sc_a = dev<float>(sf), *sc_b = dev<float>(sf), *attn = dev<float>(NH * HD), *attn32 = dev<float>(NH * HD);
    uint8_t *oq_a = dev<uint8_t>(128 * 36), *oq_b = dev<uint8_t>(128 * 36);
    for (int width : {1, 63, 64, 65, 700, 1500, 8191, 8193, 20000, CELLS}) {
        int32_t* st = up(std::vector<int32_t>{width - 1, width, width / 4, width});
        for (int blocks : {2, 256, 340})
            compare("attention over " + std::to_string(width) + ", " + std::to_string(blocks) + " blocks", {{oq_a, oq_b, 128 * 36, "output"}},
                    [&] {
                        qsa_decode_attn_batch(q_a, pools, ids, st, CELLS, sh, sc_a, attn, 1, S);
                        native_qsa_gate_apply(attn, qf_a, attn32, NH, HD, S);
                        native_quantize_q8_1(attn32, oq_a, NH * HD, 1, S);
                    },
                    [&] {
                        draft_attn_chunks(q_a, pools, ids, st, CELLS, (int) sh.page_size, sc_b, blocks, S);
                        draft_merge_gate_q8(sc_b, CELLS, st, qf_a, oq_b, S);
                    });
    }

    // ---- the router and its plan
    uint16_t* w_r = bf16s((size_t) 256 * N, 0.02f);
    float *lg_a = dev<float>(256), *lg_b = dev<float>(256), *wt[2] = {dev<float>(8), dev<float>(8)};
    int32_t *ex[2] = {dev<int32_t>(8), dev<int32_t>(8)}, *gs[2] = {dev<int32_t>(9), dev<int32_t>(9)}, *cn[2] = {dev<int32_t>(2), dev<int32_t>(2)}, *ds[2] = {dev<int32_t>(8), dev<int32_t>(8)},
            *tt[2] = {dev<int32_t>(8), dev<int32_t>(8)};
    unsigned long long* gp[2] = {dev<unsigned long long>(8), dev<unsigned long long>(8)};
    const uint8_t* base = (const uint8_t*) table;
    float* x = nullptr;
    for (int c = 0; c < 12; ++c) {
        x = floats(N, 0.5f + (float) c);
        for (int mode = 1; mode <= 2; ++mode)
            compare("router, case " + std::to_string(c) + ", mode " + std::to_string(mode),
                    {{ex[0], ex[1], 32, "experts"}, {wt[0], wt[1], 32, "weights"}, {gp[0], gp[1], 64, "pointers"}, {gs[0], gs[1], 36, "starts"}, {cn[0], cn[1], 8, "counts"}, {ds[0], ds[1], 32, "slots"},
                     {tt[0], tt[1], 32, "tokens"}},
                    [&] {
                        bf16_gemv_fp32_mmvf_multi(x, N, w_r, lg_a, 256, N, 256, 1, S);
                        native_router_topk_logits(lg_a, ex[0], wt[0], 1, S);
                        moe_group_resident(ex[0], 8, 8, base, 1769472, gp[0], gs[0], cn[0], ds[0], tt[0], S);
                    },
                    [&] {
                        if (mode == 2) bf16_gemv_fp32_mmvf_multi(x, N, w_r, lg_b, 256, N, 256, 1, S);
                        draft_route(mode, x, w_r, lg_b, ex[1], wt[1], base, 1769472, gp[1], gs[1], cn[1], ds[1], tt[1], S);
                    });
    }

    // ---- the shared expert
    uint8_t *w_g = q8_0(N, 512), *w_u = q8_0(N, 512), *w_d = q8_0(512, N), *sq = dev<uint8_t>(64 * 36), *hq = dev<uint8_t>(16 * 36);
    uint16_t* w_s = bf16s(N, 0.02f);
    float *scr = dev<float>(shared_expert_scratch_bytes(512) / 4 + 64), *so_a = dev<float>(N), *so_b = dev<float>(N), *ga = dev<float>(512), *ua = dev<float>(512), *gg = dev<float>(4);
    shared_expert_set_native_bf16(true);
    NativeSharedWeights nsw;
    nsw.gate_type = nsw.up_type = nsw.down_type = 8;
    nsw.gate_data = w_g; nsw.up_data = w_u; nsw.down_data = w_d; nsw.q8_1 = sq; nsw.x_q8_1 = qe_a;
    const SForm none{};
    compare("shared expert", {{so_a, so_b, N * 4, "output"}},
            [&] { shared_expert(nullptr, nullptr, nullptr, none, nullptr, nullptr, nullptr, none, nullptr, nullptr, nullptr, none, nullptr, nullptr, nullptr, w_s, scr, so_a, N, 512, 32, S, x, &nsw); },
            [&] {
                const DraftRows m[2] = {{w_g, ga, 512, false}, {w_u, ua, 512, false}};
                draft_rows(m, 2, qe_a, nullptr, 1, S);
                draft_shared_mid(ga, ua, hq, x, w_s, gg, S);
                draft_shared_down(w_d, hq, gg, so_b, S);
            });

    // ---- the choice
    int32_t *h_out = nullptr, *m_out = nullptr, *oi[2] = {dev<int32_t>(4), dev<int32_t>(4)}, *td[2] = {dev<int32_t>(1), dev<int32_t>(1)};
    float *h_pr = nullptr, *m_pr = nullptr, *op[2] = {dev<float>(4), dev<float>(4)};
    OK(cudaHostAlloc((void**) &h_out, 64, cudaHostAllocMapped)); OK(cudaHostGetDevicePointer((void**) &m_out, h_out, 0));
    OK(cudaHostAlloc((void**) &h_pr, 64, cudaHostAllocMapped)); OK(cudaHostGetDevicePointer((void**) &m_pr, h_pr, 0));
    uint8_t* ps = dev<uint8_t>(4096);
    for (int nv : {40525, 106299, 9000}) {
        std::vector<int32_t> vv((size_t) nv);
        for (int i = 0; i < nv; ++i) vv[(size_t) i] = 3 * i + 1;
        int32_t* dv = up(vv);
        float* lg = floats((size_t) nv, 14.0f);
        compare("choice of " + std::to_string(nv), {{oi[0], oi[1], 4, "token"}, {td[0], td[1], 4, "next input"}, {op[0], op[1], 4, "probability"}},
                [&] { mtp_greedy_select_prob(lg, nv, dv, nullptr, 0, nullptr, nullptr, oi[0], op[0], td[0], m_out, 0, m_pr, ps, S); },
                [&] { draft_pick(lg, nv, dv, oi[1], op[1], td[1], m_out, 1, m_pr, nullptr, S); });
        const bool host_same = h_out[0] == h_out[1] && std::memcmp(&h_pr[0], &h_pr[1], 4) == 0;
        if (!host_same) { std::printf("   the host sees another token or probability\n"); all_same = false; }
    }

    // ---- times, one group in a chain of 32, linked as in the draft graph (old: as the engine records it, not linked)
    int32_t* st = up(std::vector<int32_t>{1499, 1500, 375, 1500});
    int32_t* row0 = dev<int32_t>(2);
    std::printf("\nus per group in a chain, weights in the L2 cache:   before   joined\n");
    auto line = [&](const char* n, const std::function<void(int)>& o, const std::function<void(int)>& k) { std::printf("%-48s %8.2f %8.2f\n", n, chain_us(o, false), chain_us(k, true)); std::fflush(stdout); };
    line("both input projections and their sum", [&](int) { native_mmvq(8, w_e, qe_a, e2, N, N, 1, S); native_mmvq(8, w_h, qh_a, h2, N, N, HC, S); add_streams_broadcast(h2, e2, Ra, N, HC, 1, S); },
         [&](int) { draft_in(w_e, w_h, qe_a, qh_a, Rb, 1, S); });
    line("K, V, Q products", [&](int) { native_mmvq(8, w_k, qe_a, k_a, N, 512, 1, S); native_mmvq(8, w_v, qe_a, v_a, N, 512, 1, S); native_mmvq(8, w_q, qe_a, qf_a, N, 8192, 1, S); },
         [&](int) { const DraftRows m[3] = {{w_k, k_b, 512, false}, {w_v, v_b, 512, false}, {w_q, qf_b, 8192, true}}; draft_rows(m, 3, qe_a, row0, 1, S); });
    line("attention over 1500 cells, gate, quantizer",
         [&](int) { qsa_decode_attn_batch(q_a, pools, ids, st, CELLS, sh, sc_a, attn, 1, S); native_qsa_gate_apply(attn, qf_a, attn32, NH, HD, S); native_quantize_q8_1(attn32, oq_a, NH * HD, 1, S); },
         [&](int) { draft_attn_chunks(q_a, pools, ids, st, CELLS, (int) sh.page_size, sc_b, 256, S); draft_merge_gate_q8(sc_b, CELLS, st, qf_a, oq_b, S); });
    for (int mode = 1; mode <= 2; ++mode)
        line(mode == 1 ? "router and plan, one cluster" : "router and plan, two kernels",
             [&](int) { bf16_gemv_fp32_mmvf_multi(x, N, w_r, lg_a, 256, N, 256, 1, S); native_router_topk_logits(lg_a, ex[0], wt[0], 1, S);
                        moe_group_resident(ex[0], 8, 8, base, 1769472, gp[0], gs[0], cn[0], ds[0], tt[0], S); },
             [&](int) { if (mode == 2) bf16_gemv_fp32_mmvf_multi(x, N, w_r, lg_b, 256, N, 256, 1, S);
                        draft_route(mode, x, w_r, lg_b, ex[1], wt[1], base, 1769472, gp[1], gs[1], cn[1], ds[1], tt[1], S); });
    std::printf(all_same ? "ALL THE SAME\n" : "SOMETHING DIFFERS\n");
    return all_same ? 0 : 1;
}
