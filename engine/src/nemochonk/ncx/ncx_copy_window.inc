// ncx_copy_window.inc - long verify windows for answers that repeat text of the request (--copy-window N). Included by ncx_spec2.inc, CUDA only.
//
// A file with a few edits, a quote or JSON that is passed on: the next tokens are known long before they are written, but a verify window holds 7 drafts. Once
// CW_START tokens have matched the source (the client's prediction or the history), a window takes up to N drafts through the prefill kernels in one forward.
// Where the copy ends, the recurrent state goes back to the start of the window and only the GDP mixers run again, over the accepted rows, from their kept inputs:
// the KV rows and the hidden rows of those tokens are already right. A greedy token that is not the draft, or that leads the second best by less than CW_LEAD, is
// decided by an ordinary one-row step. The accepted rows themselves carry prefill arithmetic, as if that passage had been part of the prompt.
static int g_copy_window = 0;            // --copy-window: most drafts per window, 0 = off
static constexpr int CW_START = 32;      // copied tokens before the first long window
static constexpr int CW_MIN = 64;        // a window that ends early costs about as much as three verify windows of 8 rows: no shorter ones
static constexpr float CW_LEAD = 3.0f;   // logits

struct CwTop2 { float v1, v2; int id, pad; };  // best score, second best, token of the best
static constexpr int CW_SEG = 64;
__device__ __host__ __forceinline__ void cw_join(CwTop2& x, const CwTop2& y) {
    if (y.v1 > x.v1 || (y.v1 == x.v1 && y.id < x.id)) { x.v2 = x.v1 > y.v2 ? x.v1 : y.v2; x.v1 = y.v1; x.id = y.id; }
    else if (y.v1 > x.v2) x.v2 = y.v1;
}
__global__ void k_cw_top2(const float* __restrict__ lg, int vocab, CwTop2* __restrict__ out) {  // block = one of CW_SEG pieces (x) of a row (y)
    __shared__ CwTop2 s[256];
    const int seg = vocab / CW_SEG, t = threadIdx.x, first = blockIdx.x * seg;
    const float* p = lg + (size_t)blockIdx.y * vocab;
    CwTop2 b{-1e30f, -1e30f, 0x7fffffff, 0};
    for (int i = first + t; i < first + seg; i += 256) cw_join(b, {p[i], -1e30f, i, 0});
    s[t] = b;
    for (int w = 128; w > 0; w >>= 1) {
        __syncthreads();
        if (t < w) { CwTop2 x = s[t]; cw_join(x, s[t + w]); s[t] = x; }
    }
    __syncthreads();
    if (t == 0) out[blockIdx.y * CW_SEG + blockIdx.x] = s[0];
}
static_assert(VOCAB % (CW_SEG * 256) == 0, "k_cw_top2 covers whole pieces");

static void cw_setup(Engine& e) {
    if (g_copy_window < CW_MIN) { g_copy_window = 0; return; }
    if (e.peer || e.peer_pool) { std::fprintf(stderr, "[ncx] --copy-window: one GPU only, off\n"); g_copy_window = 0; return; }
    g_copy_window = std::min(g_copy_window, e.Tmax - 1);
    Engine::CopyWin& c = e.cw;
    size_t n = 0;
    for (auto& l : e.L) n += l.mixer == 1;
    const size_t in = (size_t)(g_copy_window + 1) * GDP_FUSED * 2, snap = n * ((size_t)(DQ + DK + DV) * 6 + (size_t)GDP_HEADS * GDP_V * GDP_QK * 4);
    uint8_t *d = nullptr, *h = nullptr;
    if (cudaMalloc(&d, snap + in + sizeof(CwTop2) * 8 * CW_SEG) != cudaSuccess || cudaMallocHost(&h, in * n + sizeof(CwTop2) * 8 * CW_SEG) != cudaSuccess) {
        (void)cudaGetLastError();
        if (d) cudaFree(d);
        std::fprintf(stderr, "[ncx] --copy-window: no memory for %d rows, off\n", g_copy_window + 1);
        g_copy_window = 0;
        return;
    }
    c.snap = d;
    c.stage = (bf16*)(d + snap);
    c.d_top = d + snap + in;
    for (auto& l : e.L) if (l.mixer == 1) { l.gdp.cw_in = (bf16*)h; h += in; }
    c.h_top = h;
    CK(cudaStreamCreate(&c.st));
    CK(cudaEventCreate(&c.staged));
    CK(cudaEventCreate(&c.sent));
    std::fprintf(stderr, "[ncx] copy windows: up to %d drafts (%.0f MiB VRAM, %.0f MiB pinned RAM)\n", g_copy_window, (snap + in) / 1048576.0, in * n / 1048576.0);
}

// the recurrent state of every GDP layer <-> its copy in VRAM
static void cw_state(Engine& e, bool save) {
    uint8_t* b = e.cw.snap;
    auto cp = [&](void* live, size_t n) { CK(cudaMemcpyAsync(save ? (void*)b : live, save ? live : (void*)b, n, cudaMemcpyDeviceToDevice, e.st)); b += n; };
    for (auto& l : e.L) {
        if (l.mixer != 1) continue;
        cp(l.gdp.q_conv, (size_t)DQ * 6);
        cp(l.gdp.k_conv, (size_t)DK * 6);
        cp(l.gdp.v_conv, (size_t)DV * 6);
        cp(l.gdp.ssm, (size_t)GDP_HEADS * GDP_V * GDP_QK * 4);
    }
}

// After every token: which text is being copied, and for how long. This and the start of a long window depend on the tokens only, never on where the timed verify
// windows happened to end, so the same request gets the same windows and the same answer. A newly found text starts at most at CW_START - 8: a verify window
// (up to 8 tokens) cannot run past the start of a long one unnoticed.
static void cw_follow(Spec2& S) {
    int src = -1, at = 0, L = 0;
    if (S.cfg.use_pred && !S.P.empty()) {
        if (S.pcur < 0) S.realign();
        if (S.pcur >= 0 && S.pcur < (int)S.P.size()) { src = 0; at = S.pcur; L = S.prun; }
    }
    if (src < 0 && S.cfg.use_look) {
        S.look.sync_gen(S.H, S.H.size() >= 2 ? S.H.size() - 2 : 0);
        const int end = S.look.find(S.H, L);
        if (end >= 0) { src = 1; at = end + 1; }
    }
    S.cw_run = src < 0 ? 0 : (src == S.cw_src && at == S.cw_at + 1 ? S.cw_run + 1 : std::min(L, CW_START - 8));
    S.cw_src = src;
    S.cw_at = at;
}

// copied tokens before a long window; later where copied passages of this answer have been short
static int cw_start(const Spec2& S) { return 2.0 * S.cw_toks / S.cw_ends >= CW_MIN ? CW_START : CW_MIN; }

// the drafts of the next long window -> S.cw_draft; returns the source, -1 = no long window now
static int cw_pick(Spec2& S, int budget) {
    std::vector<int>& dr = S.cw_draft;
    dr.clear();
    if (S.cw_src < 0 || S.cw_run < cw_start(S)) return -1;
    // up to 4x what has been copied so far; beyond as much again only where copied passages have been that long
    const int n = std::min({g_copy_window, budget - 1, S.e.max_ctx - S.e.pos - 2,
                            (int)std::min(4.0 * S.cw_run, std::max((double)S.cw_run, 2.0 * S.cw_toks / S.cw_ends))});
    if (n < CW_MIN) return -1;
    const std::vector<int>& from = S.cw_src == 0 ? S.P : S.H;
    for (int i = S.cw_at; i < (int)from.size() && (int)dr.size() < n && from[(size_t)i] != 2; ++i) dr.push_back(from[(size_t)i]);  // never across an end-of-answer token
    return (int)dr.size() >= CW_MIN / 2 ? S.cw_src : -1;
}

// one long window: y_cur + S.cw_draft; the counterpart of spec2_cycle
static int cw_cycle(Spec2& S, int y_cur, int src, std::vector<int>& emitted, bool& stop, const std::function<int(int)>& sampler) {
    Engine& e = S.e;
    Engine::Mtp& m = e.mtp;
    Engine::CopyWin& c = e.cw;
    const std::vector<int>& dr = S.cw_draft;
    const bool have_mtp = m.loaded && S.cfg.use_mtp;
    const int K = (int)dr.size(), pos0 = e.pos;
    const double t0 = now_s();
    std::vector<int> vt(1, y_cur);
    vt.insert(vt.end(), dr.begin(), dr.end());
    // the MTP cells follow the rows ids[0..T) that the trunk has just read (the cell of ids[0] is already there)
    auto follow = [&](const int* ids, int T) {
        if (!have_mtp) return;
        if (T > 1) mtp_kv_only(e, ids + 1, e.d_final_h, T - 1);
        CK(cudaMemcpyAsync(m.h_prev, e.d_final_h + (size_t)(T - 1) * H, (size_t)H * 2, cudaMemcpyDeviceToDevice, e.st));
    };
    if (have_mtp) {
        if (!m.anchor_ready) mtp_kv_only(e, &y_cur, m.h_prev, 1);
        m.anchor_ready = false;
    }
    cw_state(e, true);
    c.keep = true;
    e.forward(vt.data(), K + 1);
    c.keep = false;
    int acc = 0, next = -1;
    bool step = false;  // the token behind the accepted drafts needs an ordinary step
    for (int r0 = 0; r0 <= K && next < 0 && !step; r0 += 8) {
        const int n = std::min(8, K + 1 - r0);
        const CwTop2* top = (const CwTop2*)c.h_top;
        e.logits(r0, n);
        if (!sampler) {
            k_cw_top2<<<dim3(CW_SEG, n), 256, 0, e.st>>>(e.d_logits, VOCAB, (CwTop2*)c.d_top);
            CK(cudaMemcpyAsync(c.h_top, c.d_top, sizeof(CwTop2) * CW_SEG * n, cudaMemcpyDeviceToHost, e.st));
            CK(cudaStreamSynchronize(e.st));
        }
        for (int j = 0; j < n && next < 0 && !step; ++j) {
            int t;
            if (sampler) t = sampler(j);
            else {
                CwTop2 b = top[j * CW_SEG];
                for (int i = 1; i < CW_SEG; ++i) cw_join(b, top[j * CW_SEG + i]);
                t = b.id;
                step = b.v1 - b.v2 < CW_LEAD;
            }
            if (r0 + j < K && t == dr[(size_t)(r0 + j)] && !step) ++acc;
            else if (r0 + j < K && !sampler) step = true;
            else if (!step) next = t;
        }
    }
    if (acc == K && !step) follow(vt.data(), K + 1);
    else {
        const int T = step ? acc : acc + 1;  // rows that stay
        CK(cudaStreamSynchronize(c.st));     // the kept inputs have arrived
        cw_state(e, false);
        for (auto& l : e.L) {
            if (l.mixer != 1 || T == 0) continue;
            Gdp& g = l.gdp;
            CK(cudaMemcpyAsync(c.stage, g.cw_in, (size_t)T * GDP_FUSED * 2, cudaMemcpyHostToDevice, e.st));
            ncx::launch_gdp_prefill_fused(c.stage, g.q_conv, g.k_conv, g.v_conv, g.conv_w, g.A_log, g.dt_bias, g.ssm, g.o_norm, e.d_gdp_o, e.d_gdp_onorm,
                                          e.d_gdp_wy, e.gdp_wy_bytes, T, GDP_HEADS, -1e30f, EPS, e.st);
        }
        e.pos = pos0 + T;
        if (T > 0) follow(vt.data(), T);
        if (step) {
            const int* y = &vt[(size_t)acc];
            if (have_mtp && acc > 0) mtp_kv_only(e, y, m.h_prev, 1);
            e.forward(y, 1);
            e.logits(0, 1);
            next = e.argmax_row0();
            follow(y, 1);
        }
    }
    S.cw_toks = 0.9 * S.cw_toks + acc;
    S.cw_ends = 0.9 * S.cw_ends + (acc < K);
    emitted.assign(dr.begin(), dr.begin() + acc);
    emitted.push_back(next);
    stop = next == 2;
    S.st.t_verify += now_s() - t0;
    S.st.emitted += emitted.size();
    ++S.st.used[src];
    ++S.st.copy_windows;
    S.st.drafted[src] += (uint64_t)K;
    S.st.accepted[src] += (uint64_t)acc;
    for (int t : emitted) {
        S.H.push_back(t);
        S.note_token(t, false);
        S.look.note_committed(S.H, t);
        cw_follow(S);
    }
    const int nt = std::min(64, acc + 1);  // the drafter's vocabulary: the newest tokens are enough, the older ones come from the text it already has
    if (have_mtp) e.mtp_note_tokens(emitted.data() + (acc + 1 - nt), nt);
    return acc + 1;
}
