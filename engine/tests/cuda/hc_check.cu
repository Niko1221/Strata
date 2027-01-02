// tests/cuda/hc_check.cu - the hyper-connection read of hc_read.cu against the engine's own chain (fused_gr.cu): every output byte, then the time of both.
//
//   hc_check            everything            hc_check 32          only 32 tokens            hc_check 0 notime   bytes only
//
// Random weights and inputs in Qwen4-35B-A3B's shapes.  The reference is the engine's chain, called for at most 8 tokens at a time, as the engine runs it.
// 1. single reads: R_out, mixed, the q8_1 image, rs, inject_out over the whole buffers (nothing may be written behind the last token), the counters back at 0,
//    20 repeats of each new form.  Also the way the engine's own start-up check calls the read (fused_gr_q8_width_selftest): no counters, no images, R_out in
//    another buffer than R, 1 to 16 tokens one after the other;
// 2. a linked graph of 12 reads in which every read takes the residual, the result and the inject values of the one before, with late and early trigger;
// 3. the time per read in a linked graph, the weights from the cache and from memory.
// Every wait for the card has a time limit: a kernel that never ends gives HC_CHECK FAIL with its name.
// The last line starts with HC_CHECK PASS or HC_CHECK FAIL; exit code 0 or 1.
#include "strata/kernels/fused_gr.hpp"
#include "strata/kernels/hc_read.hpp"
#include "strata/kernels/pdl.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <thread>
#include <vector>

using namespace strata::kernels;

#define OK(e) do { cudaError_t r_ = (e); if (r_ != cudaSuccess) { std::printf("%s:%d %s\nHC_CHECK FAIL: CUDA error\n", __FILE__, __LINE__, cudaGetErrorString(r_)); std::exit(1); } } while (0)

namespace {
constexpr int N = 2048, HC = 4, LR = 256, D = N * HC, MAXT = 32;
constexpr size_t kDown = (size_t) LR * D / 32 * 34, kUp = kDown, kInj = (size_t) HC * D / 32 * 34, kSet = kDown + kUp + kInj + 32768;   // one set of matrices
static_assert(kInj % 16 == 0, "16-byte copies");
// (WIDE=3, 4 and FAST=4, 5 run on cards with 100 units and more; others show them as form 12 and 3)

struct Weights { uint8_t* sets; int copies; uint16_t* inj_bf; float* norm; };
struct Bufs { float *R, *R2, *mixed[2], *inj[2], *rs, *lo, *xn; uint8_t* q8; unsigned* cnt; };   // mixed[i], inj[i]: a read takes one as the pending write and fills the other
struct Host { std::vector<uint8_t> R, R2, mixed, inj, rs, q8, cnt; };
struct Form { int fast, wide, rows, nz, id; const char* name; };

cudaStream_t g_s;
// waits until everything on the stream is done, at most 20 s; then the program ends, because a card with a hanging kernel cannot be used any further
void wait_card(const std::string& what) {
    static cudaEvent_t e = nullptr;
    if (e == nullptr) OK(cudaEventCreate(&e));
    OK(cudaEventRecord(e, g_s));
    const auto t0 = std::chrono::steady_clock::now();
    for (;;) {
        const cudaError_t q = cudaEventQuery(e);
        if (q == cudaSuccess) return;
        if (q != cudaErrorNotReady) { std::printf("%s: %s\nHC_CHECK FAIL: CUDA error\n", what.c_str(), cudaGetErrorString(q)); std::fflush(stdout); std::_Exit(1); }
        const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (sec > 20.0) { std::printf("HC_CHECK FAIL: HANG, not finished after 20 s: %s\n", what.c_str()); std::fflush(stdout); std::_Exit(1); }
        if (sec > 0.01) std::this_thread::sleep_for(std::chrono::microseconds(200));
    }
}
template <typename T> T* dev(size_t n) { T* p = nullptr; OK(cudaMalloc(&p, n * sizeof(T))); return p; }
uint16_t half_of(float f) { __half h = __float2half(f); uint16_t u; std::memcpy(&u, &h, 2); return u; }

Weights make_weights(std::mt19937& rng, int copies) {
    Weights w{};
    w.copies = copies;
    std::vector<uint8_t> h(kSet);
    for (size_t b = 0; b < kSet / 34; ++b) {
        const uint16_t d = half_of(0.0002f + 0.0009f * (float) (rng() % 1000) / 1000.0f);
        std::memcpy(&h[b * 34], &d, 2);
        for (int i = 0; i < 32; i += 4) { const uint32_t r = rng(); std::memcpy(&h[b * 34 + 2 + i], &r, 4); }
        if (b % 97 == 0) std::memset(&h[b * 34 + 2], 0, 32);
    }
    w.sets = dev<uint8_t>(kSet * copies);
    for (int c = 0; c < copies; ++c) OK(cudaMemcpy(w.sets + kSet * c, h.data(), kSet, cudaMemcpyHostToDevice));
    std::normal_distribution<float> g(0.0f, 0.03f);
    std::vector<uint16_t> bf((size_t) HC * D);
    for (auto& v : bf) { const float f = g(rng); uint32_t u; std::memcpy(&u, &f, 4); v = (uint16_t) (u >> 16); }
    w.inj_bf = dev<uint16_t>(bf.size());
    OK(cudaMemcpy(w.inj_bf, bf.data(), bf.size() * 2, cudaMemcpyHostToDevice));
    std::vector<float> n(D);
    for (int i = 0; i < D; ++i) n[i] = (i % 811 == 0 ? 6.0f : 0.5f) + (float) (rng() % 1000) / 1000.0f;   // a few outliers, as in the model
    w.norm = dev<float>(D);
    OK(cudaMemcpy(w.norm, n.data(), D * 4, cudaMemcpyHostToDevice));
    return w;
}
Bufs make_bufs() {
    Bufs b{};
    b.R = dev<float>((size_t) MAXT * D); b.R2 = dev<float>((size_t) MAXT * D);
    for (int i = 0; i < 2; ++i) { b.mixed[i] = dev<float>((size_t) MAXT * N); b.inj[i] = dev<float>((size_t) MAXT * HC); }
    b.rs = dev<float>(MAXT * HC); b.lo = dev<float>(MAXT * LR); b.xn = dev<float>((size_t) MAXT * D);
    b.q8 = dev<uint8_t>((size_t) MAXT * N / 32 * 36); b.cnt = dev<unsigned>(N / 32);
    OK(cudaMemset(b.cnt, 0, N / 32 * 4));
    return b;
}
struct Input { std::vector<float> R, bo, inj; };
Input make_input(std::mt19937& rng) {
    Input in;
    std::normal_distribution<float> g(0.0f, 1.0f);
    in.R.resize((size_t) MAXT * D); in.bo.resize((size_t) MAXT * N); in.inj.resize(MAXT * HC);
    for (auto& v : in.R) v = g(rng);
    for (auto& v : in.bo) v = 0.3f * g(rng);
    for (auto& v : in.inj) v = 3.0f * g(rng);
    return in;
}
void reset(const Bufs& b, const Input& in) {
    OK(cudaMemcpy(b.R, in.R.data(), in.R.size() * 4, cudaMemcpyHostToDevice));
    OK(cudaMemcpy(b.mixed[0], in.bo.data(), in.bo.size() * 4, cudaMemcpyHostToDevice));
    OK(cudaMemcpy(b.inj[0], in.inj.data(), in.inj.size() * 4, cudaMemcpyHostToDevice));
    OK(cudaMemset(b.R2, 0xa5, (size_t) MAXT * D * 4));
    OK(cudaMemset(b.mixed[1], 0xa5, (size_t) MAXT * N * 4));
    OK(cudaMemset(b.inj[1], 0xa5, MAXT * HC * 4));
    OK(cudaMemset(b.rs, 0xa5, MAXT * HC * 4));
    OK(cudaMemset(b.q8, 0xa5, (size_t) MAXT * N / 32 * 36));
    OK(cudaStreamSynchronize(nullptr));   // (the reads run on another stream, which would not wait for these)
}
Host fetch(const Bufs& b, int out) {
    Host h;
    auto get = [](std::vector<uint8_t>& v, const void* p, size_t n) { v.resize(n); OK(cudaMemcpy(v.data(), p, n, cudaMemcpyDeviceToHost)); };
    get(h.R, b.R, (size_t) MAXT * D * 4); get(h.R2, b.R2, (size_t) MAXT * D * 4); get(h.mixed, b.mixed[out], (size_t) MAXT * N * 4); get(h.inj, b.inj[out], MAXT * HC * 4);
    get(h.rs, b.rs, MAXT * HC * 4); get(h.q8, b.q8, (size_t) MAXT * N / 32 * 36); get(h.cnt, b.cnt, N / 32 * 4);
    return h;
}
// inject: 0 none, 1 Q8_0, 2 bf16.  form == nullptr: the engine's chain, 8 tokens at a time.  False: the new read declined, or it did not write the images.
// start_up: called as the engine's start-up check does (no counters, no images, R_out apart from R).
bool read(const Weights& w, int set, const Bufs& b, int from, int T, bool apply, int inject, const Form* form, bool start_up = false) {
    const uint8_t* m = w.sets + kSet * (set % w.copies);
    FusedGrArgs a[MAXT];
    for (int t = 0; t < T; ++t) {
        FusedGrArgs& x = a[t];
        x.R = x.R_out = b.R + (size_t) t * D;
        x.apply = apply;
        x.bo_prev = b.mixed[from] + (size_t) t * N; x.inj_prev = b.inj[from] + t * HC;
        x.w_norm = w.norm; x.q8_down = m; x.q8_up = m + kDown;
        if (inject == 1) x.q8_inject = m + kDown + kUp;
        if (inject == 2) x.w_inject = w.inj_bf;
        x.lo = b.lo + t * LR; x.rs = b.rs + t * HC;
        x.inject_out = b.inj[1 - from] + t * HC; x.mixed = b.mixed[1 - from] + (size_t) t * N;
        if (start_up) x.R_out = b.R2 + (size_t) t * D;
        else { x.q8_mixed = b.q8 + (size_t) t * N / 32 * 36; x.q8_cnt = b.cnt; }
    }
    if (form != nullptr) {
        hc_read_force(form->fast, form->wide, form->rows, form->nz);
        const bool q8 = fused_gr_read_multi(a, T, b.xn, g_s);
        return q8 == !start_up && hc_read_last() != 0;
    }
    hc_read_force(0, 0, 0, 0);
    bool q8 = true;
    for (int c = 0; c < T; c += 8) q8 = fused_gr_read_multi(a + c, std::min(8, T - c), b.xn + (size_t) c * D, g_s) && q8;
    return q8 == !start_up && hc_read_last() == 0;
}
size_t diff_words(const std::vector<uint8_t>& a, const std::vector<uint8_t>& b) {
    size_t d = 0;
    for (size_t i = 0; i < a.size(); i += 4) d += std::memcmp(&a[i], &b[i], 4) != 0;
    return d;
}
std::string compare(const Host& a, const Host& b) {   // empty: the same
    std::string r;
    auto one = [&](const char* n, const std::vector<uint8_t>& x, const std::vector<uint8_t>& y) { const size_t d = diff_words(x, y); if (d) r += std::string(" ") + n + ":" + std::to_string(d); };
    one("R", a.R, b.R); one("R_out", a.R2, b.R2); one("mixed", a.mixed, b.mixed); one("inject", a.inj, b.inj); one("rs", a.rs, b.rs); one("q8", a.q8, b.q8); one("counters", a.cnt, b.cnt);
    return r;
}
// a linked graph of n reads; feed: every read takes what the one before wrote
cudaGraphExec_t record(const Weights& w, const Bufs& b, int n, int T, const Form* form, bool cold, bool& ran) {
    cudaGraph_t g;
    cudaGraphExec_t ge;
    ran = true;
    OK(cudaStreamBeginCapture(g_s, cudaStreamCaptureModeThreadLocal));
    pdl_scope() = pdl_supported();
    for (int i = 0; i < n; ++i) ran = read(w, cold ? i : 0, b, i & 1, T, true, 1, form) && ran;
    pdl_scope() = false;
    OK(cudaStreamEndCapture(g_s, &g));
    OK(cudaGraphInstantiate(&ge, g, 0));
    OK(cudaGraphDestroy(g));
    return ge;
}
double time_read(const Weights& w, const Bufs& b, int T, const Form* form, bool cold) {
    wait_card("before a timing");
    const int n = 48;
    bool ran;
    cudaGraphExec_t ge = record(w, b, n, T, form, cold, ran);
    cudaEvent_t e0, e1;
    OK(cudaEventCreate(&e0));
    OK(cudaEventCreate(&e1));
    std::vector<float> ms;
    for (int r = 0; r < 12; ++r) {
        OK(cudaEventRecord(e0, g_s));
        OK(cudaGraphLaunch(ge, g_s));
        OK(cudaEventRecord(e1, g_s));
        wait_card("timing, T " + std::to_string(T) + " " + (form != nullptr ? form->name : "engine"));
        float m = 0;
        OK(cudaEventElapsedTime(&m, e0, e1));
        ms.push_back(m);
    }
    std::sort(ms.begin(), ms.end());
    OK(cudaGraphExecDestroy(ge));
    OK(cudaEventDestroy(e0));
    OK(cudaEventDestroy(e1));
    return ran ? ms[ms.size() / 2] * 1000.0 / n : -1.0;
}
}  // namespace

int main(int argc, char** argv) {
    const int only = argc > 1 ? std::atoi(argv[1]) : 0;
    const bool timing = !(argc > 2 && std::string(argv[2]) == "notime");
    // the engine's settings for this card (nv_defaults.cpp), which a bare program does not have
    setenv("STRATA_HC_Q8_FAST", "2", 0);
    setenv("STRATA_DF_PDL", "1", 0);
    unsetenv("STRATA_HC_Q8_TC");
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count < 1) { std::printf("HC_CHECK FAIL: no CUDA card\n"); return 1; }
    OK(cudaStreamCreateWithFlags(&g_s, cudaStreamNonBlocking));
    std::mt19937 rng(11);
    const Weights w = make_weights(rng, timing ? 56 : 1);   // 56 sets: more than twice the largest cache
    const Bufs b = make_bufs();
    const Input in = make_input(rng);
    const std::vector<Form> small = {{3, 0, 32, 0, 3, "FAST=3"}, {4, 0, 32, 0, 4, "FAST=4"}, {5, 0, 32, 0, 5, "FAST=5"}};
    const std::vector<Form> large = {{0, 3, 32, 2, 13, "WIDE=3"}, {0, 4, 32, 2, 14, "WIDE=4"}, {0, 1, 32, 2, 11, "WIDE=1 split 2"}, {0, 1, 32, 1, 11, "WIDE=1 split 1"}, {0, 1, 32, 4, 11, "WIDE=1 split 4"},
                                     {0, 2, 32, 2, 12, "WIDE=2 split 2"}, {0, 2, 16, 1, 12, "WIDE=2 split 1 rows 16"}};
    int cases = 0, bad = 0, other = 0;
    std::printf("PDL %s\n", pdl_supported() ? "on" : "OFF: the linked graphs below run without early starts");
    if (!pdl_supported()) { std::printf("  (the check of the trigger order means nothing then)\n"); ++bad; }
    for (int gone = 1; gone <= 2; ++gone) {   // FAST=1 and 2 hung in the engine and were taken out: they must leave the read to the engine
        const Form f = {gone, 0, 32, 0, 0, "gone"};
        reset(b, in);
        read(w, 0, b, 0, 1, true, 1, &f, true);
        wait_card("FAST=" + std::to_string(gone));
        if (hc_read_last() != 0) { std::printf("FAST=%d still launches a form of its own\n", gone); ++bad; }
    }
    if (!only || only <= 16)   // the start-up check's calls
        for (int k = 0; k < 9; ++k) {
            std::string note;
            for (int T = 1; T <= 16; ++T) {
                if (only && T != only) continue;
                const std::vector<Form>& forms = T <= 8 ? small : large;
                const Form& f = forms[(size_t) k % forms.size()];
                reset(b, in);
                bool ran = read(w, 0, b, 0, T, true, 1, nullptr, true);
                wait_card("start-up call, T " + std::to_string(T) + " engine");
                const Host ref = fetch(b, 1);
                for (int rep = 0; rep < 5 && ran; ++rep) {
                    reset(b, in);
                    ran = read(w, 0, b, 0, T, true, 1, &f, true);
                    wait_card("start-up call, T " + std::to_string(T) + " " + f.name);
                    ++cases;
                    const std::string d = compare(ref, fetch(b, 1));
                    if (!d.empty()) { note += " T " + std::to_string(T) + " " + f.name + " DIFFERS" + d + ";"; ++bad; break; }
                }
                if (!ran) { note += " T " + std::to_string(T) + " " + f.name + " declined;"; ++bad; }
            }
            std::printf("start-up calls %d: %s\n", k + 1, note.empty() ? "same" : note.c_str());
            std::fflush(stdout);
        }
    for (int T : {1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 16, 17, 24, 31, 32}) {        if (only && T != only) continue;
        for (const Form& f : T <= 8 ? small : large) {
            std::string note;
            for (int apply = 0; apply < 2; ++apply)
                for (int inject = 0; inject < 3; ++inject) {
                    reset(b, in);
                    if (!read(w, 0, b, 0, T, apply != 0, inject, nullptr)) { note += " reference chain did not run as expected;"; ++bad; }
                    wait_card("single read, T " + std::to_string(T) + " engine");
                    const Host ref = fetch(b, 1);
                    for (int rep = 0; rep < (inject == 1 ? 20 : 2); ++rep) {
                        reset(b, in);
                        const bool ran = read(w, 0, b, 0, T, apply != 0, inject, &f);
                        const int form = hc_read_last();
                        wait_card("single read, T " + std::to_string(T) + " " + f.name);
                        ++cases;
                        if (!ran) { note += " DECLINED;"; ++bad; break; }
                        if (form != f.id && rep == 0 && apply == 0 && inject == 0) { note += " (ran as form " + std::to_string(form) + ")"; ++other; }
                        const std::string d = compare(ref, fetch(b, 1));
                        if (!d.empty()) { note += " DIFFER apply " + std::to_string(apply) + " inject " + std::to_string(inject) + d + ";"; ++bad; break; }
                    }
                }
            for (const char* trig : {"late", "early"}) {
                setenv("STRATA_HC_TRIGGER", trig, 1);
                Host h[2];
                bool ran[2];
                for (int k = 0; k < 2; ++k) {
                    cudaGraphExec_t ge = record(w, b, 12, T, k ? &f : nullptr, false, ran[k]);
                    for (int rep = 0; rep < (k ? 10 : 1); ++rep) {
                        reset(b, in);
                        OK(cudaGraphLaunch(ge, g_s));
                        wait_card("linked graph, T " + std::to_string(T) + " " + (k ? f.name : "engine") + " " + trig);
                        const Host now = fetch(b, 0);   // the 12th read fills buffer 0
                        if (rep == 0) h[k] = now;
                        ++cases;
                        if (k == 1) {
                            const std::string d = compare(h[0], now);
                            if (!d.empty()) { note += std::string(" LINKED GRAPH DIFFERS (") + trig + ")" + d + ";"; ++bad; break; }
                        }
                    }
                    OK(cudaGraphExecDestroy(ge));
                }
                if (!ran[0] || !ran[1]) { note += " a read in the graph was declined;"; ++bad; }
            }
            unsetenv("STRATA_HC_TRIGGER");
            std::printf("T %2d  %-24s %s\n", T, f.name, note.empty() ? "same" : note.c_str());
            std::fflush(stdout);
        }
        if (!timing) continue;
        const double old_l2 = time_read(w, b, T, nullptr, false), old_mem = time_read(w, b, T, nullptr, true);
        std::printf("      us per read, linked      from the cache   from memory\n      engine                       %8.2f       %8.2f\n", old_l2, old_mem);
        for (const Form& f : T <= 8 ? small : large)
            for (const char* trig : {"late", "early"}) {
                setenv("STRATA_HC_TRIGGER", trig, 1);
                const double l2 = time_read(w, b, T, &f, false), mem = time_read(w, b, T, &f, true);
                std::printf("      %-22s %-5s %8.2f (%.2fx) %6.2f (%.2fx)\n", f.name, trig, l2, old_l2 / l2, mem, old_mem / mem);
                std::fflush(stdout);
            }
        unsetenv("STRATA_HC_TRIGGER");
    }
    if (cases == 0) ++bad;
    std::printf("HC_CHECK %s: %d comparisons, %d problems, %d forms ran as another one\n", bad == 0 ? "PASS" : "FAIL", cases, bad, other);
    return bad == 0 ? 0 : 1;
}
