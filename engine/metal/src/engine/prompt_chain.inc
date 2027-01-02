// metal/src/engine/prompt_chain.inc (included by window.cpp) - the prompt through mac-kern's prompt kernels
// (metal/tests/prompt_chain.cpp's chain, 6f6c555b), into the decode window's own state: chunks of C rows, every
// dense matrix dequantized to fp16 and multiplied on the matrix units, the routed experts as grouped GEMMs, the GDN
// state by the parallel prompt scan, QSA K/V and indexer keys into the window's caches.  Added for the engine:
// the PLE block after layer 0 (GEMMs + msl/ple.metal), every row's final residual (the drafter's prompt rows), the
// window's history parity, RoPE table and pending fold.  No head: the last prompt token runs as a decode window.
//
// The 8-row-window prompt path stays as the fallback: STRATA_METAL_PROMPT=window, and prompts shorter than
// STRATA_METAL_PROMPT_MIN rows (default 32).  STRATA_METAL_PROMPT_CHUNK = C (default 2048).  The kernel variants
// follow prompt_chain's defaults: matrix-unit register operands where the GPU has the M5's right-input layout
// (COOP_K4, function constant 7), else the older expert and attention kernels (the M4).

namespace {
constexpr int PC_QB = G_BUD, PC_QCHUNKS = G_QCHUNKS, PC_TM = 16;
struct PcDqArgs { uint32_t n_in, n_out, row_bytes, perm; };
struct PcGemmArgs { int M, N, K, pad; };
struct PcEpiArgs { uint32_t n_tok, n_embd, hc, hc_lr; };
struct PcGdnPArgs { uint32_t n_tok, h_k, h_v, channels; float eps; uint32_t f32; };
struct PcMmPlanArgs { uint32_t n_ent, topk, n_expert, tm, n_blocks, gu_gx, dn_gx; };   // moe_mm.metal's MmPlanArgs
struct PcMmArgs { uint64_t gate_off, up_off, down_off, gu_stride, d_stride; uint32_t gu_row, d_row, n_embd, n_ff; };
// the dense tensors the converter writes in the rotated domain with qwen4exp.dense_rot (qwen4_strata_to_gguf.py ROT_NAMES)
bool pc_rotated(const std::string& name) {
    static const char* const k[] = {"attn_qkv.weight", "attn_gate.weight", "ssm_out.weight", "ssm_alpha.weight", "ssm_beta.weight", "attn_q.weight", "attn_k.weight",
                                    "attn_v.weight", "attn_output.weight", "indexer.q_proj.weight", "indexer.k_proj.weight", "ffn_gate_inp.weight",
                                    "ffn_gate_inp_shexp.weight", "ffn_gate_shexp.weight", "ffn_up_shexp.weight", "ffn_down_shexp.weight"};
    const size_t dot = name.find('.', 4);   // "blk.N."
    if (name.compare(0, 4, "blk.") != 0 || dot == std::string::npos) return false;
    const std::string tail = name.substr(dot + 1);
    for (const char* e : k)
        if (tail == e) return true;
    return false;
}
int pc_unit_of(int t) {
    return t == ref::Q2_0 || t == ref::NVFP4 || t == ref::IQ3_S || t == ref::BF16 || t == ref::F32 || t == 18 || t == 16 || t == 17 || t == 22 ? 16 : 32;
}
}  // namespace

bool Window::coop_k4() {
    if (const char* e = std::getenv("COOP_K4")) return std::atoi(e) != 0;
#if defined(STRATA_Q4_LITE)
    if (!cx_->supports_metal4()) return false;
#endif
    const int lib = cx_->compile({"mm_bench.metal"}, "#define NO_GGML_COMMON 1\n");
    mtl::Pipeline p = cx_->pipeline(lib, "coop_layout_16_64_32");
    mtl::Buffer out = cx_->alloc(4 * 3 * 32 * 128 * 4);
    mtl::Dispatch d;
    d.p = &p;
    d.args = {mtl::Arg::B(out)};
    d.tg[0] = 32;
    cx_->run({d});
    const int* o = out.as<int>();
    bool k4 = true;
    for (int l = 0; l < 32 && k4; ++l) {
        const int* q = o + l * 128 * 4;
        const int cap = q[2];
        for (int i = 0; i + 3 < cap && k4; i += 4)
            for (int j = 1; j < 4; ++j)
                if (q[(i + j) * 4] != q[i * 4] + j || q[(i + j) * 4 + 1] != q[i * 4 + 1]) { k4 = false; break; }
    }
    cx_->free(out);
    return k4;
}

bool Window::pc_setup(int C) {
    PromptBufs& b = pb_;
    if (b.C >= C) return true;
    const double t0 = now_ms();
    if (b.C == 0) {
        using namespace strata_metal;
        auto cc = [&](const MslLib& L) { return cx_->compile(L.files, L.prelude); };
        b.lib = cc(lib_prompt(kq_down_prelude(f_)));
        b.lgdn = cc(lib_prompt_gdn());
        b.lqsa = cc(lib_prompt_qsa());
        b.k4 = coop_k4();
    }
    // pc_chunk's GPU submissions complete before it returns. Only scratch buffers are replaced;
    // the window's KV, recurrent state and compiled libraries remain alive.
    for (auto& buffer : b.owned) cx_->free(buffer);
    b = PromptBufs{b.lib, b.lgdn, b.lqsa, b.k4};   // (re)allocated below for the larger chunk
    // the v3 register-operand chain covers the ordinary quant types and the pair trellis (TQP5/6/7, 147-149, whose
    // W8 shares one window between the lane's runs); the TQK trio (144-146) has the v2 kernels only
    const int egt = T("blk.0.ffn_gate_exps.weight").type;
    b.v3e = b.k4 && (egt < 144 || egt >= 147);
    b.C = C;
    const size_t MT = (size_t) C;
    const int MB = (int) max_cells_ / 4 + 2;
    // the expert GEMM tiles (prompt_chain's defaults): v3 gate/up 16,32,32,4 and down 16,64,32,2 with the M5 layout, else v2.
    // STRATA_PROMPT_GU / STRATA_PROMPT_DN = TM,TN,TK,SG override them (test tooling; TM = the plan's tile height, the same for both)
    b.gu3[0] = 16; b.gu3[1] = 32; b.gu3[2] = 32; b.gu3[3] = 4;
    b.dn3[0] = 16; b.dn3[1] = 64; b.dn3[2] = 32; b.dn3[3] = 2;
    if (const char* e = std::getenv("STRATA_PROMPT_GU")) std::sscanf(e, "%d,%d,%d,%d", &b.gu3[0], &b.gu3[1], &b.gu3[2], &b.gu3[3]);
    if (const char* e = std::getenv("STRATA_PROMPT_DN")) std::sscanf(e, "%d,%d,%d,%d", &b.dn3[0], &b.dn3[1], &b.dn3[2], &b.dn3[3]);
    if (!b.v3e) { b.gu3[0] = b.dn3[0] = PC_TM; }
    b.tm = b.gu3[0];
    if (b.v3e) {   // STRATA_PROMPT_V6=MS (default 4, 0 = off): ragged tiles, groups of MS (2..4) 16-row subtiles of one expert share the weight decode
        // the ragged-tile kernels exist for some expert types only, and an all-Q2_0 gate/up file stays on v3: the rule is prompt_v6_types.h's (tested in tests/prompt_v6_types_test.cpp)
        bool all_q6k = true;   // (all_q6k: the Q6_K-only group sizes 5..8 exist, moe_mm.metal mm_gu6 / mm_down6)
        auto v7_gu_ok = [](int t) {
            return t == ref::Q6_K || t == ref::IQ4_XS || t == ref::Q4_K || t == ref::IQ3_S || t == ref::Q3_K ||
                   t == ref::Q2_K || t == ref::Q5_K || t == ref::Q8_0 || t == ref::IQ3_XXS || t == ref::IQ2_S ||
                   t == ref::IQ2_XS || t == ref::IQ2_XXS || t == ref::IQ1_M || t == ref::Q2_0;
        };
        auto v7_dn_ok = [](int t) {
            return t == ref::Q6_K || t == ref::IQ4_XS || t == ref::Q4_K || t == ref::IQ3_S || t == ref::Q3_K ||
                   t == ref::Q2_K || t == ref::Q5_K || t == ref::Q8_0 || t == ref::Q5_0 || t == ref::Q5_1 ||
                   t == ref::IQ4_NL || t == ref::IQ3_XXS || t == ref::IQ2_S || t == ref::IQ2_XS || t == ref::IQ2_XXS || t == ref::Q2_0;
        };
        bool all_v7 = true;
        const bool types_ok = v6_prompt_types(G_NL, [&](int l) {
            const std::string bl = "blk." + std::to_string(l) + ".";
            const ExpertTypes et{T(bl + "ffn_gate_exps.weight").type, T(bl + "ffn_up_exps.weight").type, T(bl + "ffn_down_exps.weight").type};
            all_q6k = all_q6k && et.gate == ref::Q6_K && et.up == ref::Q6_K && et.down == ref::Q6_K;
            all_v7 = all_v7 && v7_gu_ok(et.gate) && v7_gu_ok(et.up) && v7_dn_ok(et.down);
            return et;
        });
        const char* e6 = std::getenv("STRATA_PROMPT_V6");
        const int ms = types_ok ? (e6 ? std::atoi(e6) : 4) : 0;   // on by default (STRATA_PROMPT_V6=0 off, 2..4 = the group size; Q6_K experts also 5, 6, 8)
        if (ms >= 2) {
            b.v6 = true; b.ms = std::min(ms, all_q6k && ms != 7 ? 8 : 4); b.tm = 16; b.gu3[0] = b.dn3[0] = 16;   // (Q6_K: 2..6 or 8)
            if (!std::getenv("STRATA_PROMPT_GU")) { b.gu3[1] = 16; b.gu3[2] = 32; b.gu3[3] = 4; }   // measured (moe_mm_parity, T 2048): the accumulators of MS subtiles x gate/up need the narrow tile
            if (!std::getenv("STRATA_PROMPT_DN")) { b.dn3[1] = 32; b.dn3[2] = 32; b.dn3[3] = 4; }
            // v7 (M5 COOP_K4): the group's MS simdgroups split its 16-row subtiles and share ONE threadgroup
            // decode of a TN x 32 weight block a k step (moe_mm.metal mm_gu7 / mm_down7; bitwise v6's outputs).
            // STRATA_PROMPT_V7=GU_TN,DN_TN (0 = off); enabled for all v7-instantiated expert types on M5!
            if (all_q6k || all_v7) {
                int vg = 32, vd = 64, vms = (C <= 1024 && !all_q6k) ? 4 : 8;
                if (e6) vms = b.ms;   // STRATA_PROMPT_V6 picks the group size, also for v7
                if (const char* e7 = std::getenv("STRATA_PROMPT_V7")) {   // "0" or "GU_TN,DN_TN" (each 0 = that side on v6)
                    int g = 0, d = 0, used = 0;
                    if (std::strcmp(e7, "0") == 0) vg = vd = 0;
                    else if (std::sscanf(e7, "%d,%d%n", &g, &d, &used) == 2 && e7[used] == 0) { vg = g; vd = d; }
                    else std::fprintf(stderr, "strata metal: STRATA_PROMPT_V7=%s ignored (want 0 or GU_TN,DN_TN)\n", e7);
                }
                auto ok7 = [&](int tn, int lo) { return tn == lo || (all_q6k && tn == 2 * lo); };
                if (vg && !ok7(vg, 32)) vg = 0;
                if (vd && !ok7(vd, 64)) vd = 0;
                const bool vms_ok = all_q6k ? (vms == 4 || vms == 6 || vms == 8) : (vms == 4 || vms == 8);
                if ((vg || vd) && vms_ok) { b.v7gu = vg; b.v7dn = vd; b.ms = vms; }
            }
        }
    } else if (!sx_on_ && cx_->supports_metal4() && !(std::getenv("STRATA_PROMPT_V6TG") && std::string(std::getenv("STRATA_PROMPT_V6TG")) == "0")) {
        // M1-M4 on Metal 4 (!k4): threadgroup-staged ragged-tile expert GEMMs (mm_gu6_tg / mm_down6_tg, MS=4 weight reuse; Metal 4 MPP only)
        auto kq_ok = [](int t) { return t == ref::Q4_K || t == ref::Q5_K || t == ref::Q6_K; };
        bool ok = true;
        for (int l = 0; l < G_NL && ok; ++l) {
            const std::string bl = "blk." + std::to_string(l) + ".";
            ok = kq_ok(T(bl + "ffn_gate_exps.weight").type) && kq_ok(T(bl + "ffn_up_exps.weight").type) && kq_ok(T(bl + "ffn_down_exps.weight").type);
        }
        if (ok) {
            b.v6 = true; b.v6tg = true; b.ms = 4; b.tm = 16;
            b.gu3[0] = 16; b.gu3[1] = 32; b.gu3[2] = 128; b.gu3[3] = 4;
            b.dn3[0] = 16; b.dn3[1] = 64; b.dn3[2] = 128; b.dn3[3] = 4;
            if (const char* e = std::getenv("STRATA_PROMPT_GU_TG")) std::sscanf(e, "%d,%d,%d", &b.gu3[1], &b.gu3[2], &b.gu3[3]);
            if (const char* e = std::getenv("STRATA_PROMPT_DN_TG")) std::sscanf(e, "%d,%d,%d", &b.dn3[1], &b.dn3[2], &b.dn3[3]);
        }
    }
    // the .strata experts on the matrix units (q4m_mm.metal): the ragged-tile plan of v6, tiles gate/up 16,32,4 and down 32,32,4 (Q4M_PF_MM=0: the pair kernels;
    // Q4M_PF_MS = the group size 2..4; Q4M_PF_GU / Q4M_PF_DN = TN,TK,SG)
    if (sx_on_ && b.k4 && !(std::getenv("Q4M_PF_MM") && std::string(std::getenv("Q4M_PF_MM")) == "0")) {
        b.sxmm = true; b.v3e = true; b.v6 = true;
        {   // hi/lo activations: on by default for Balanced (its golden KL is +9.2 % hi only, +8.1 % hi/lo; the band is +-10 %), off elsewhere (+20 % of the expert time, no gain there); Q4M_PF_HL=0/1 forces
            const auto ti = f_.meta_str.find("qwen4exp.strata_tier");
            const bool hl_def = ti != f_.meta_str.end() && ti->second == "balanced";
            b.sxhl = std::getenv("Q4M_PF_HL") ? std::atoi(std::getenv("Q4M_PF_HL")) != 0 : hl_def;
        }
        b.ms = std::getenv("Q4M_PF_MS") ? std::max(2, std::min(4, std::atoi(std::getenv("Q4M_PF_MS")))) : 4;
        b.tm = 16; b.gu3[0] = b.dn3[0] = 16;
        b.gu3[1] = 16; b.gu3[2] = 32; b.gu3[3] = 4;
        b.dn3[1] = 32; b.dn3[2] = 32; b.dn3[3] = 4;
        if (const char* e = std::getenv("Q4M_PF_GU")) std::sscanf(e, "%d,%d,%d", &b.gu3[1], &b.gu3[2], &b.gu3[3]);
        if (const char* e = std::getenv("Q4M_PF_DN")) std::sscanf(e, "%d,%d,%d", &b.dn3[1], &b.dn3[2], &b.dn3[3]);
        if (lmm_ < 0) {   // the only library of the .strata chain that holds an MPP kernel: compiled here, behind b.k4 (macOS 26, the M5 layout), never on a Mac without MPP
            const strata_metal::MslLib L = strata_metal::lib_q4m_mm();
            lmm_ = cx_->compile(L.files, L.prelude);
        }
    } else if (sx_on_) {
        // Apple M1-M4 (!b.k4): simdgroup_half8x8 matrix-unit prompt kernels in lsx_ (q4m_moe.metal, no MPP dependency).
        // Explicit Q4M_PF_SG=0/1 wins; otherwise active under STRATA_Q4_ARCH=1 (disabled in exact mode unless Q4M_PF_HL=1 / Q4M_HL=1).
        const char* hl_e = std::getenv("Q4M_PF_HL");
        if (!hl_e || !hl_e[0]) hl_e = std::getenv("Q4M_HL");
        const bool hl_explicit_on = hl_e && hl_e[0] && std::atoi(hl_e) != 0;
        if (strata::core::q4_arch_flag("Q4M_PF_SG", /*lossy=*/!hl_explicit_on)) {
            b.sxsg = true;
            const auto ti = f_.meta_str.find("qwen4exp.strata_tier");
            const bool hl_def = ti != f_.meta_str.end() && ti->second == "balanced";
            b.sxhl = (hl_e && hl_e[0]) ? (std::atoi(hl_e) != 0) : hl_def;
            b.tm = 16; b.gu3[0] = b.dn3[0] = 16;
        }
    }
    if (b.dn3[0] != b.tm) { std::fprintf(stderr, "strata metal: STRATA_PROMPT_GU/DN tile heights differ: using %d for both\n", b.tm); b.dn3[0] = b.tm; }
    b.maxrows = (int) MT * TOPK + nexp_ * b.tm;
    const int nblk_max = ((int) MT * TOPK + 1023) / 1024;
    auto alloc = [&](size_t bytes) {
        mtl::Buffer buffer = cx_->alloc(bytes);
        b.owned.push_back(buffer);
        return buffer;
    };
    auto F32 = [&](size_t n) { return alloc(4 * n); };
    auto F16 = [&](size_t n) { return alloc(2 * n); };
    b.R = F32(MT * HC * N); if (mtp_ovl_ && mtp_on_) b.R2 = F32(MT * HC * N); b.bo = F32(MT * N); b.inj[0] = F32(MT * HC); b.inj[1] = F32(MT * HC); b.xn = F32(MT * HC * N);
    b.xnh = F16(MT * HC * N); b.V = F32(MT * (LR + HC)); b.loh = F16(MT * LR); b.mixed = F32(MT * N); b.mixh = F16(MT * N);
    b.fused = gdn_fused_inputs(cx_->device_name());
    {
        auto flag_on = [](const char* name) {
            if (const char* e = std::getenv(name); e && e[0]) return std::atoi(e) != 0;
            if (const char* a = std::getenv("STRATA_Q4_ARCH"); a && a[0]) return std::atoi(a) != 0;
            return false;
        };
        b.gwy = std::getenv("Q4M_GDN_WY") != nullptr && std::atoi(std::getenv("Q4M_GDN_WY")) != 0;
        b.rot_act = rot_ && (N & 127) == 0 && (G_ZV & 127) == 0 && (G_QOUT & 127) == 0 && (NFF & 127) == 0 && flag_on("Q4S_ROT_ACT");
    }
    if (b.fused) {   // the four GDN input projections as one GEMM: [qkv | z | alpha | beta] rows of 16480 floats
        b.yf = F32(MT * G_GDNF);
        b.qkv = F32(1); b.z = F32(1); b.al = F32(1); b.be = F32(1);
    } else {
        b.qkv = F32(MT * G_CONV); b.z = F32(MT * G_ZV); b.al = F32(MT * G_HV); b.be = F32(MT * G_HV);
    }
    b.yg = F32(MT * G_ZV);
    const size_t MT32 = b.gwy ? ((MT + 31) / 32) * 32 : MT;
    b.ygh = F16(MT * G_ZV); b.gqn = F32(MT32 * G_HK * G_SS); b.gkn = F32(MT32 * G_HK * G_SS); b.gvc = F32(MT * G_ZV);
    if (b.gwy) {
        std::memset(b.gqn.ptr, 0, MT32 * G_HK * G_SS * 4);
        std::memset(b.gkn.ptr, 0, MT32 * G_HK * G_SS * 4);
        const size_t ncm = (MT + 31) / 32;
        b.gwy_U = F32((size_t) G_HV * ncm * 32 * G_SS);
        b.gwy_W = F32((size_t) G_HV * ncm * 32 * G_SS);
        b.gwy_lg = F32((size_t) G_HV * ncm * 32);
        b.gwy_M = F32((size_t) G_HV * ncm * 32 * 32);
    }
    b.ggb = F32(MT * G_HV * 2); b.gkq = F32(MT * G_HK); b.go = F32(MT * G_ZV);
    b.qfull = F32(MT * G_QFULL); b.kcur = F32(MT * G_KV); b.vcur = F32(MT * G_KV); b.iqr = F32(MT * G_IQR); b.ikr = F32(MT * G_ID);
    b.qcur = F32(MT * G_QOUT); b.qcurh = F16(MT * G_QOUT); b.qidx = F32(MT * G_IH * G_ID); b.scores = F32(MT * MB);
    b.qids = alloc(4 * MT * PC_QB); b.part = F32(MT * PC_QCHUNKS * G_QH * (G_QD + 2)); b.XQ = F32(4 * MT * G_QOUT + MT * G_QOUT / 16);
    b.xqh = F16(MT * G_QOUT);
    b.logits = F32(MT * nexp_); b.ids = alloc(4 * MT * TOPK); b.wts = F32(MT * TOPK);
    b.tk_smax = std::max(1, (MB + 4095) / 4096);   // qsa_prompt.metal TOPK_TG_MAX blocks a slice at most
    b.tkcand = alloc(4 * MT * (size_t) b.tk_smax * kTopkSlot); b.tkcnt = alloc(4 * MT * (size_t) b.tk_smax);
    b.bcnt = alloc(4 * (size_t) nblk_max * nexp_); b.boff = alloc(4 * (size_t) nblk_max * nexp_);
    b.eoff = alloc(4 * nexp_); b.tiles = alloc(8 * (size_t) (b.maxrows / b.tm + 1)); b.meta = alloc(64);
    b.stok = alloc(4 * (size_t) b.maxrows); b.sw = F32(b.maxrows); b.pos = alloc(4 * MT * TOPK);
    b.XS = F16((size_t) b.maxrows * N * (b.sxhl ? 2 : 1)); b.HS = F16((size_t) b.maxrows * NFF * (b.sxhl ? 2 : 1)); b.YE = F32((size_t) b.maxrows * N);
    if (b.sxmm || b.sxsg) b.GU = F32((size_t) b.maxrows * NFF);
    b.yr = F32(MT * N); b.gsh = F32(MT * NFF); b.ush = F32(MT * NFF); b.hh = F16(MT * NFF); b.ys = F32(MT * N); b.sgv = F32(MT);
    b.WD = F16((size_t) (LR + HC) * HC * N); b.WU = F16((size_t) HC * N * LR);
    if (b.fused) {
        b.Wcat = F16((size_t) G_GDNF * N);
        b.Wqkv = F16(1); b.Wz = F16(1); b.Wal = F16(1); b.Wbe = F16(1);
    } else {
        b.Wqkv = F16((size_t) G_CONV * N); b.Wz = F16((size_t) G_ZV * N); b.Wal = F16((size_t) G_HV * N); b.Wbe = F16((size_t) G_HV * N);
    }
    b.Wout = F16((size_t) N * G_QOUT);
    b.Wq = F16((size_t) G_QFULL * N); b.Wk = F16((size_t) G_KV * N); b.Wv = F16((size_t) G_KV * N); b.Wiq = F16((size_t) G_IQR * N);
    b.Wik = F16((size_t) G_ID * N); b.Wr = F16((size_t) nexp_ * N); b.Wsg = F16((size_t) N); b.Wshg = F16((size_t) NFF * N);
    b.Wshu = F16((size_t) NFF * N); b.Wshd = F16((size_t) N * NFF);
    // the PLE block's rows and projections
    b.pemb = F32(MT * N); b.pembh = F16(MT * N); b.pkey = F32(MT * G_HCD); b.pval = F32(MT * N); b.keyn = F32(MT * G_HCD);
    b.qn = F32(MT * G_HCD); b.gated = F32(MT * G_HCD); b.normW = F32(MT * G_HCD);
    if (had_on_) b.mixr = F32(MT * N);
    b.Wpk = F16((size_t) G_HCD * N); b.Wpv = F16((size_t) N * N);
    // b.meta's gate/up and down grids are mm_scan's to write, one layer's worth per layer, from the plan (pc_chunk):
    // the v2 tile is the layer's quant type's, so one grid for the whole chunk cannot be right (src/moe_tiles.h)
    std::fprintf(stderr, "strata metal: prompt kernels (mac-kern's prompt chain) for chunks of %d rows, %s, ready in %.0f ms\n",
                 C, b.k4 ? "matrix-unit register operands (COOP_K4)" : "the older expert / attention kernels (no M5 layout)",
                 now_ms() - t0);
    return true;
}

// STRATA_PROMPT_KPROF: the per-dispatch GPU times of one chunk (see pc_chunk).  The table (all profiled chunks summed) is
// rewritten after every chunk to the file named by the variable's value (stderr if it is not a path): the engine may leave
// without running atexit handlers.
void Window::pc_kprof(const std::vector<mtl::Dispatch>& ds, int nT, int64_t pos0) {
    static std::map<std::string, std::pair<double, int>> acc;
    double sum = 0;
    for (const auto& d : ds) {
        std::string k = d.p->name;
        if (k.rfind("gemm_f16", 0) == 0 || k.rfind("gemm_hc_up", 0) == 0) {
            for (const auto& a : d.args)
                if (a.bytes.size() == sizeof(PcGemmArgs)) {
                    PcGemmArgs g;
                    std::memcpy(&g, a.bytes.data(), sizeof g);
                    k += " M" + std::to_string(g.M) + " N" + std::to_string(g.N) + " K" + std::to_string(g.K);
                    break;
                }
        } else if (k.rfind("dq_f16", 0) == 0) {
            for (const auto& a : d.args)
                if (a.bytes.size() == sizeof(PcDqArgs)) {
                    PcDqArgs g;
                    std::memcpy(&g, a.bytes.data(), sizeof g);
                    k += " in" + std::to_string(g.n_in) + " out" + std::to_string(g.n_out);
                    break;
                }
        }
        const double s = cx_->run({d}, 1, false, false);
        sum += s;
        auto& e = acc[k];
        e.first += s;
        e.second += 1;
    }
    const double g0 = now_ms();
    static const bool graph_on = !(std::getenv("STRATA_PROMPT_GRAPH") && std::string(std::getenv("STRATA_PROMPT_GRAPH")) == "0");
    const double gg = graph_on ? cx_->run_graph(ds) : cx_->run(ds);
    const char* path = std::getenv("STRATA_PROMPT_KPROF");
    FILE* f = path != nullptr && path[0] == '/' ? std::fopen(path, "w") : stderr;
    if (f == nullptr) f = stderr;
    double tot = 0;
    std::vector<std::pair<double, std::string>> v;
    for (auto& [k, x] : acc) { tot += x.first; v.emplace_back(x.first, k); }
    std::sort(v.begin(), v.end(), [](auto& a, auto& b) { return a.first > b.first; });
    std::fprintf(f, "KPROF-TABLE total %.1f ms over all profiled chunks\n", tot * 1e3);
    for (auto& [t, k] : v) std::fprintf(f, "KPROF %9.2f ms %5.1f%% n=%-5d %s\n", t * 1e3, 100 * t / tot, acc[k].second, k.c_str());
    std::fprintf(f, "KPROF chunk pos %lld rows %d: %zu dispatches, sum of single-dispatch GPU times %.1f ms; the same chunk as one command buffer %.1f ms (GPU %.1f)\n",
                 (long long) pos0, nT, ds.size(), sum * 1e3, now_ms() - g0, gg * 1e3);
    if (f != stderr) std::fclose(f);
}

// The host rows of a chunk: the token embedding rows (dequantized from the model file; rows of an image are the caller's) and the
// PLE table rows of its tokens.  Pure CPU work on the model file: it can run beside the GPU's previous chunk.
bool Window::pc_host_rows(const int64_t* tokens, int nT, int64_t pos0, const int32_t prev_in[2], PcHost& out) {
    const double t0 = now_ms();
    out.nT = nT;
    out.pos0 = pos0;
    out.ok = true;
    out.emb.resize((size_t) nT * N);
#if defined(STRATA_Q4_LITE)
    for (int t = 0; t < nT; ++t)
        if (img_row(pos0 + t) == nullptr)
            dequant_embd_row((int32_t) tokens[t], out.emb.data() + (size_t) t * N);
#else
    const gguf::Tensor& te = T("token_embd.weight");
    const size_t rb = ref::row_bytes(te.type, N);
    for (int t = 0; t < nT; ++t)
        if (img_row(pos0 + t) == nullptr)
            ref::dequant(te.type, (const uint8_t*) W_.ptr + te.offset + (size_t) tokens[t] * rb, out.emb.data() + (size_t) t * N, N);
#endif
    out.ms_emb = now_ms() - t0;
    if (ple_on_) {
        strata::core::SessionState& ss = *ss_;
        std::vector<uint32_t> rows((size_t) nT * strata::kernels::PLE_N_HEADS);
        int32_t prev[2] = {prev_in[0], prev_in[1]};
        for (int t = 0; t < nT; ++t) {
            const int32_t tk = (int32_t) tokens[t];
            strata::kernels::ngram_rows(&tk, prev, 1, ss.ple.consts, rows.data() + (size_t) t * strata::kernels::PLE_N_HEADS);
            prev[0] = prev[1];
            prev[1] = tk;
        }
        out.ple.resize((size_t) nT * N);
        if (!ss.ple.table->gather_batch(rows.data(), (size_t) nT, out.ple.data(), out.err)) out.ok = false;
    }
    out.ms = now_ms() - t0;
    return out.ok;
}

// one chunk of nT rows at cells pos0.. (the window state is exactly at pos0 before, at pos0 + nT after).  next_tokens: the
// following chunk of the same prompt, whose host rows are computed on a thread while this chunk runs on the GPU.
bool Window::pc_chunk(const int64_t* tokens, int nT, int64_t pos0, std::string& err, const int64_t* next_tokens, int next_nT) {
    PromptBufs& b = pb_;
    strata::core::SessionState& ss = *ss_;
    const double th0 = now_ms();
    // ---- the rows: the embedding into every stream; the PLE table rows
    PcHost cur;
    bool have = false;
    if (pc_next_.valid()) {
        cur = pc_next_.get();
        have = cur.ok && cur.pos0 == pos0 && cur.nT == nT;
        if (have) b.hidden_ms += cur.ms;
    }
    if (have) { b.emb_ms += cur.ms_emb; b.ple_ms += cur.ms - cur.ms_emb; }
    if (!have) {
        const int32_t prev0[2] = {ss.ple_prev[0], ss.ple_prev[1]};
        if (!pc_host_rows(tokens, nT, pos0, prev0, cur)) { err = cur.err; return false; }
        b.emb_ms += cur.ms_emb; b.ple_ms += cur.ms - cur.ms_emb;
    }
    mrope_sync(pos0, nT);
    for (int t = 0; t < nT; ++t) {
        float* r = b.R.as<float>() + (size_t) t * HC * N;
        if (const float* img = img_row(pos0 + t)) std::memcpy(r, img, (size_t) N * 4);
        else std::memcpy(r, cur.emb.data() + (size_t) t * N, (size_t) N * 4);
        for (int c = 1; c < HC; ++c) std::memcpy(r + (size_t) c * N, r, (size_t) N * 4);
    }
    if (ple_on_) std::memcpy(b.pemb.as<float>(), cur.ple.data(), (size_t) nT * N * 4);
    b.host_ms += now_ms() - th0;
    std::vector<mtl::Dispatch> ds;
    ds.reserve(2400);
    static const bool m8_tail_enabled = [] {
        const char* env = std::getenv("STRATA_METAL_PROMPT_M8_TAIL");
        return env && std::string(env) == "1";
    }();
    const bool m8_tail = m8_tail_enabled && !b.v3e && b.tm == 16 && cx_->device_name().rfind("Apple M1", 0) == 0;
    mtl::Constants tail_constants, gu_constants;
    gu_constants.i(5, 0);
    if (m8_tail) {
        tail_constants.b(27, true);
        gu_constants.b(27, true);
    }
    nb_ = false;
    if (pend_fold_ > 0) {   // the last window's commit, first
        fold(ds, pend_fold_, 1 - hp_);
        pend_fold_ = 0;
    }
    auto P_ = [&](int l, const std::string& fn, const mtl::Constants& c = {}, const std::string& key = "") {
        return P(l, fn, c, "pc:" + (key.empty() ? fn : key));
    };
    auto D = [&](const mtl::Pipeline* p, std::vector<mtl::Arg> a, uint32_t gx, uint32_t gy, uint32_t tg, uint32_t gz = 1, bool barrier = true) {
        mtl::Dispatch d;
        d.p = p;
        d.args = std::move(a);
        d.grid[0] = gx; d.grid[1] = gy; d.grid[2] = gz;
        d.tg[0] = tg;
        d.barrier = barrier;
        mtl::require_fit(d, "prompt-chain dispatch");
        ds.push_back(std::move(d));
    };
    auto gemm = [&](const mtl::Buffer& A, const mtl::Buffer& B, const mtl::Buffer& Y, int M, int Nn, int K, bool barrier = true) {
        int tm = 64, tn = Nn <= 64 ? 32 : 64, sg = 4;
        gemm_tile(cx_->device_name(), Nn, K, tm, tn, sg);
        const std::string fn = "gemm_f16_" + std::to_string(tm) + "_" + std::to_string(tn) + "_" + std::to_string(sg);
        PcGemmArgs g{M, Nn, K, 0};
        D(P_(b.lib, fn), {mtl::Arg::B(A), mtl::Arg::B(B), mtl::Arg::B(Y), mtl::Arg::V(g)}, (Nn + tn - 1) / tn, (M + tm - 1) / tm, (uint32_t) (32 * sg), 1, barrier);
    };
    auto dq = [&](const gguf::Tensor& t, const mtl::Buffer& out, size_t out_off = 0, uint32_t perm = 0, bool barrier = true) {
        const int n_in = (int) t.shape[0], n_out = t.shape.size() > 1 ? (int) t.shape[1] : 1;
        PcDqArgs a{(uint32_t) n_in, (uint32_t) n_out, (uint32_t) ref::row_bytes(t.type, n_in), perm};
        D(P_(b.lib, "dq_f16_" + std::to_string(t.type)), {mtl::Arg::B(W_, t.offset), mtl::Arg::B(out, out_off), mtl::Arg::V(a)},
          (n_in / pc_unit_of(t.type) + 63) / 64, n_out, 64, 1, barrier);
        if (rot_ && !b.rot_act && pc_rotated(t.name)) {   // stored in the rotated domain (W H128 on K): the chunk's fp16 weights are de-rotated here, the activations stay as they are
            const uint32_t nk = (uint32_t) n_in;
            D(P_(lsx_, "q4m_unrot_f16"), {mtl::Arg::B(out, out_off), mtl::Arg::V(nk)}, (uint32_t) ((n_in / 128 + 3) / 4), (uint32_t) n_out, 128);
        }
    };
    auto rot16 = [&](const mtl::Buffer& xh, int n_cols) {
        if (!b.rot_act) return;
        const uint32_t nk = (uint32_t) n_cols;
        D(P_(lsx_, "q4m_unrot_f16"), {mtl::Arg::B(xh), mtl::Arg::V(nk)}, (uint32_t) ((n_cols / 128 + 3) / 4), (uint32_t) nT, 128);
    };
    auto act16 = [&](const mtl::Buffer& x, const mtl::Buffer& xh, size_t n) {
        const uint32_t nn = (uint32_t) n;
        D(P_(b.lib, "act_f16"), {mtl::Arg::B(x), mtl::Arg::B(xh), mtl::Arg::V(nn)}, (nn + 255) / 256, 1, 256);
    };
    int cur_inj = 0;
    auto hc_read = [&](const std::string& pre, bool apply) {
        const gguf::Tensor &tn = T(pre + "_norm.weight"), &tdn = T(pre + "_down.weight"), &tin = T(pre + "_inject.weight"),
                           &tup = T(pre + "_up.weight");
        dq(tdn, b.WD, 0, 0, true);
        dq(tin, b.WD, (size_t) 2 * LR * HC * N, 0, false);
        GrArgs a{N, HC, LR, (uint32_t) nT, apply ? 1u : 0u, eps_};
        PcEpiArgs ea{(uint32_t) nT, N, HC, LR};
        dq(tup, b.WU, 0, HC, false);
        D(P_(b.lib, "gr_norm_h"), {mtl::Arg::B(b.R), mtl::Arg::B(b.bo), mtl::Arg::B(b.inj[cur_inj]), mtl::Arg::B(W_, tn.offset),
                                  mtl::Arg::B(b.xnh), mtl::Arg::V(a)}, HC, nT, 256, 1, false);
        gemm(b.xnh, b.WD, b.V, nT, LR + HC, HC * N);
        D(P_(b.lib, "gr_epi_down"), {mtl::Arg::B(b.V), mtl::Arg::B(b.loh), mtl::Arg::B(b.inj[1 - cur_inj]), mtl::Arg::V(ea)},
          (nT * (LR + HC) + 255) / 256, 1, 256);
        PcGemmArgs g{nT, HC * N, LR, 0};
        D(P_(b.lib, "gemm_hc_up_64_64_4"), {mtl::Arg::B(b.loh), mtl::Arg::B(b.WU), mtl::Arg::B(b.xnh), mtl::Arg::B(b.mixed),
                                           mtl::Arg::B(b.mixh), mtl::Arg::V(g), mtl::Arg::V(ea)},
          HC * N / 64, (nT + 63) / 64, 128);
        rot16(b.mixh, N);
        cur_inj = 1 - cur_inj;
    };
    const int hp = hp_;
    int gi = 0, qi = 0;
#if defined(STRATA_Q4_LITE)
    if (strata::kernels::cvec().loaded() && !cvec_sync(err)) return false;
    std::vector<int> pcuts;
    bool pc_r_live = false;
#endif
    for (int l = 0; l < G_NL; ++l) {
        const std::string bl = "blk." + std::to_string(l) + ".";
#if defined(STRATA_Q4_LITE)
        hc_read(bl + "hc_attn", l > 0 && !(l == 1 && ple_on_) && !pc_r_live);
        pc_r_live = false;
#else
        hc_read(bl + "hc_attn", l > 0 && !(l == 1 && ple_on_));
#endif
        if (taps_on_ && tap_block_input_ && tap_slot_[l] >= 0) tap_block_dispatch(ds, l, b.mixed, N, tap_pro_buf(b.C + MAXT), nT);   // DFlash2 block-input
        if (l % G_QI != G_QI - 1) {
            dq(T(bl + "ssm_out.weight"), b.Wout, 0, 0, true);
            PcGdnPArgs ga{(uint32_t) nT, G_HK, G_HV, G_CONV, eps_, 0};
            if (b.fused) {
                dq(T(bl + "attn_qkv.weight"), b.Wcat, 0, 0, false);
                dq(T(bl + "attn_gate.weight"), b.Wcat, (size_t) 2 * G_CONV * N, 0, false);
                dq(T(bl + "ssm_alpha.weight"), b.Wcat, (size_t) 2 * (G_CONV + G_ZV) * N, 0, false);
                dq(T(bl + "ssm_beta.weight"), b.Wcat, (size_t) 2 * (G_CONV + G_ZV + G_HV) * N, 0, false);
                gemm(b.mixh, b.Wcat, b.yf, nT, G_GDNF, N);
                D(P_(b.lgdn, "gdn_pre", mtl::Constants().i(7, G_GDNF), "gdn_pre_f"),
                  {mtl::Arg::B(b.yf), mtl::Arg::B(ghist_[hp][(size_t) gi]), mtl::Arg::B(W_, T(bl + "ssm_conv1d.weight").offset),
                   mtl::Arg::B(b.yf, (size_t) 4 * (G_CONV + G_ZV)), mtl::Arg::B(b.yf, (size_t) 4 * (G_CONV + G_ZV + G_HV)),
                   mtl::Arg::B(W_, T(bl + "ssm_dt.bias").offset), mtl::Arg::B(W_, T(bl + "ssm_a").offset), mtl::Arg::B(b.gqn),
                   mtl::Arg::B(b.gkn), mtl::Arg::B(b.gvc), mtl::Arg::B(b.ggb), mtl::Arg::B(b.gkq),
                   mtl::Arg::B(ghist_[1 - hp][(size_t) gi]), mtl::Arg::V(ga)},
                  G_HK + G_HV / 2, nT, 256);
            } else {
                dq(T(bl + "attn_qkv.weight"), b.Wqkv, 0, 0, false);
                dq(T(bl + "attn_gate.weight"), b.Wz, 0, 0, false);
                dq(T(bl + "ssm_alpha.weight"), b.Wal, 0, 0, false);
                dq(T(bl + "ssm_beta.weight"), b.Wbe, 0, 0, false);
                gemm(b.mixh, b.Wqkv, b.qkv, nT, G_CONV, N, true);
                gemm(b.mixh, b.Wz, b.z, nT, G_ZV, N, false);
                gemm(b.mixh, b.Wal, b.al, nT, G_HV, N, false);
                gemm(b.mixh, b.Wbe, b.be, nT, G_HV, N, false);
                D(P_(b.lgdn, "gdn_pre"),
                  {mtl::Arg::B(b.qkv), mtl::Arg::B(ghist_[hp][(size_t) gi]), mtl::Arg::B(W_, T(bl + "ssm_conv1d.weight").offset),
                   mtl::Arg::B(b.al), mtl::Arg::B(b.be), mtl::Arg::B(W_, T(bl + "ssm_dt.bias").offset),
                   mtl::Arg::B(W_, T(bl + "ssm_a").offset), mtl::Arg::B(b.gqn), mtl::Arg::B(b.gkn), mtl::Arg::B(b.gvc),
                   mtl::Arg::B(b.ggb), mtl::Arg::B(b.gkq), mtl::Arg::B(ghist_[1 - hp][(size_t) gi]), mtl::Arg::V(ga)},
                  G_HK + G_HV / 2, nT, 256);
            }
            if (b.gwy && nT >= 32) {
                const uint32_t nc = (uint32_t) ((nT + 31) / 32);
                D(P_(b.lgdn, "gdn_cprep2", mtl::Constants().i(6, 0)),
                  {mtl::Arg::B(b.gqn), mtl::Arg::B(b.gkn), mtl::Arg::B(b.gvc), mtl::Arg::B(b.ggb),
                   mtl::Arg::B(b.gwy_U), mtl::Arg::B(b.gwy_W), mtl::Arg::B(b.gwy_lg), mtl::Arg::B(b.gwy_M), mtl::Arg::V(ga)},
                  G_HV, nc, 256);
                D(P_(b.lgdn, "gdn_cstate2", mtl::Constants().i(6, 0)),
                  {mtl::Arg::B(gst_[(size_t) gi]), mtl::Arg::B(b.gqn), mtl::Arg::B(b.gkn),
                   mtl::Arg::B(b.gwy_U), mtl::Arg::B(b.gwy_W), mtl::Arg::B(b.gwy_lg), mtl::Arg::B(b.gwy_M),
                   mtl::Arg::B(b.go), mtl::Arg::V(ga)},
                  G_HV * 4, 1, 128);
            } else {
                const char* gsn = gdn_scan_name(cx_->device_name(), nT);
                const uint32_t gtg = std::string(gsn).rfind("gdn_scanr_8", 0) == 0 ? 256u : 128u;
                D(P_(b.lgdn, gsn, mtl::Constants().i(6, 0)),
                  {mtl::Arg::B(gst_[(size_t) gi]), mtl::Arg::B(b.gqn), mtl::Arg::B(b.gkn), mtl::Arg::B(b.gvc), mtl::Arg::B(b.ggb),
                   mtl::Arg::B(b.gkq), mtl::Arg::B(b.go), mtl::Arg::V(ga)},
                  G_HV * 4, 1, gtg);
            }
            if (b.fused)
                D(P_(b.lgdn, "gdn_post", mtl::Constants().i(7, G_GDNF), "gdn_post_f"),
                  {mtl::Arg::B(b.go), mtl::Arg::B(b.yf, (size_t) 4 * G_CONV), mtl::Arg::B(W_, T(bl + "ssm_norm.weight").offset),
                   mtl::Arg::B(b.ygh), mtl::Arg::B(b.yg), mtl::Arg::V(ga)},
                  G_HV, nT, 128);
            else
                D(P_(b.lgdn, "gdn_post"), {mtl::Arg::B(b.go), mtl::Arg::B(b.z), mtl::Arg::B(W_, T(bl + "ssm_norm.weight").offset),
                                          mtl::Arg::B(b.ygh), mtl::Arg::B(b.yg), mtl::Arg::V(ga)},
                  G_HV, nT, 128);
            rot16(b.ygh, G_ZV);
            gemm(b.ygh, b.Wout, b.bo, nT, N, G_ZV);
            ++gi;
        } else {
            dq(T(bl + "attn_q.weight"), b.Wq, 0, 0, true);
            dq(T(bl + "attn_k.weight"), b.Wk, 0, 0, false);
            dq(T(bl + "attn_v.weight"), b.Wv, 0, 0, false);
            dq(T(bl + "indexer.q_proj.weight"), b.Wiq, 0, 0, false);
            dq(T(bl + "indexer.k_proj.weight"), b.Wik, 0, 0, false);
            dq(T(bl + "attn_output.weight"), b.Wout, 0, 0, false);
            gemm(b.mixh, b.Wq, b.qfull, nT, G_QFULL, N, true);
            gemm(b.mixh, b.Wk, b.kcur, nT, G_KV, N, false);
            gemm(b.mixh, b.Wv, b.vcur, nT, G_KV, N, false);
            gemm(b.mixh, b.Wiq, b.iqr, nT, G_IQR, N, false);
            gemm(b.mixh, b.Wik, b.ikr, nT, G_ID, N, false);
            QsaArgs a{(uint32_t) pos0, 0, (uint32_t) max_cells_, (uint32_t) nT, eps_};
            D(P_(b.lqsa, "qsa_prep", qsa_c(), qsa_k()),
              {mtl::Arg::B(b.qfull), mtl::Arg::B(b.kcur), mtl::Arg::B(b.vcur), mtl::Arg::B(b.iqr), mtl::Arg::B(b.ikr),
               mtl::Arg::B(W_, T(bl + "attn_q_norm.weight").offset), mtl::Arg::B(W_, T(bl + "attn_k_norm.weight").offset),
               mtl::Arg::B(W_, T(bl + "indexer.q_norm.weight").offset), mtl::Arg::B(W_, T(bl + "indexer.k_norm.weight").offset),
               mtl::Arg::B(cs_), mtl::Arg::B(b.qcur), mtl::Arg::B(b.qidx), mtl::Arg::B(kq_[(size_t) qi]), mtl::Arg::B(vq_[(size_t) qi]),
               mtl::Arg::B(ksc_[(size_t) qi]), mtl::Arg::B(vsc_[(size_t) qi]), mtl::Arg::B(tail_[(size_t) qi]),
               mtl::Arg::B(dead_[(size_t) qi]), mtl::Arg::B(pooled_[(size_t) qi]), mtl::Arg::V(a), mtl::Arg::B(mrope_)},
              G_QPREP, nT, 256);
            if (pos0 + nT > PC_QB) {   // some row's context is past the budget: the indexer selects
                // qsa_score_mm uses plain device-memory fp32 matmul2d (no COOP_K4 dependency; 7.6x faster on M1 Ultra too)
                D(P_(b.lqsa, "qsa_score_mm"), {mtl::Arg::B(b.qidx), mtl::Arg::B(pooled_[(size_t) qi]), mtl::Arg::B(dead_[(size_t) qi]),
                                             mtl::Arg::B(b.scores), mtl::Arg::V(a)},
                  (uint32_t) (((pos0 + nT) / 4 + 1 + 63) / 64), (nT + 15) / 16, 128);
            }
            // the selection split over the context, each slice of scores read once (qsa_prompt.metal
            // qsa_topk_part_p + qsa_topk_merge_p, bitwise qsa_topk's ids): STRATA_PROMPT_TOPK_SPLIT=0 keeps qsa_topk
            static const bool tsplit = !(std::getenv("STRATA_PROMPT_TOPK_SPLIT") && std::string(std::getenv("STRATA_PROMPT_TOPK_SPLIT")) == "0");
            if (tsplit && pos0 + nT > PC_QB) {
                struct { uint32_t nsplit, stride; } sp{(uint32_t) std::max(1, (int) (((pos0 + nT) / 4 + 1 + 4095) / 4096)),
                                                       (uint32_t) (b.tk_smax * kTopkSlot)};
                D(P_(b.lqsa, "qsa_topk_part_p"), {mtl::Arg::B(b.scores), mtl::Arg::B(b.tkcand), mtl::Arg::B(b.tkcnt), mtl::Arg::V(a), mtl::Arg::V(sp)},
                  sp.nsplit, nT, 1024);
                D(P_(b.lqsa, "qsa_topk_merge_p"), {mtl::Arg::B(b.scores), mtl::Arg::B(b.tkcand), mtl::Arg::B(b.tkcnt), mtl::Arg::B(b.qids),
                                                   mtl::Arg::V(a), mtl::Arg::V(sp)}, nT, 1, 1024);
            } else {
                D(P_(b.lqsa, "qsa_topk"), {mtl::Arg::B(b.scores), mtl::Arg::B(b.qids), mtl::Arg::V(a)}, nT, 1, 1024);
            }
            if (b.k4) {
                const uint32_t nq = (uint32_t) nT * G_QOUT;
                D(P_(b.lqsa, "qsa_q_f16"), {mtl::Arg::B(b.qcur), mtl::Arg::B(b.qcurh), mtl::Arg::V(nq)}, (nq + 255) / 256, 1, 256);
                D(P_(b.lqsa, "qsa_attn_mm", mtl::Constants().b(7, true), "qsa_attn_mm#k4"),
                  {mtl::Arg::B(b.qcurh), mtl::Arg::B(kq_[(size_t) qi]), mtl::Arg::B(vq_[(size_t) qi]), mtl::Arg::B(ksc_[(size_t) qi]),
                   mtl::Arg::B(vsc_[(size_t) qi]), mtl::Arg::B(b.qids), mtl::Arg::B(b.part), mtl::Arg::V(a)},
                  PC_QCHUNKS, G_QKV, 32, nT);
            } else if ((G_QH / G_QKV) == 8 && !(std::getenv("STRATA_PROMPT_QSA_SG") && std::string(std::getenv("STRATA_PROMPT_QSA_SG")) == "0")) {
                const uint32_t nq = (uint32_t) nT * G_QOUT;
                D(P_(b.lqsa, "qsa_q_f16"), {mtl::Arg::B(b.qcur), mtl::Arg::B(b.qcurh), mtl::Arg::V(nq)}, (nq + 255) / 256, 1, 256, 1, false);
                D(P_(b.lqsa, "qsa_attn_sg"),
                  {mtl::Arg::B(b.qcurh), mtl::Arg::B(kq_[(size_t) qi]), mtl::Arg::B(vq_[(size_t) qi]), mtl::Arg::B(ksc_[(size_t) qi]),
                   mtl::Arg::B(vsc_[(size_t) qi]), mtl::Arg::B(b.qids), mtl::Arg::B(b.part), mtl::Arg::V(a)},
                  PC_QCHUNKS, G_QKV, 128, nT);
            } else {
                D(P_(b.lqsa, "qsa_attn"), {mtl::Arg::B(b.qcur), mtl::Arg::B(kq_[(size_t) qi]), mtl::Arg::B(vq_[(size_t) qi]),
                                          mtl::Arg::B(ksc_[(size_t) qi]), mtl::Arg::B(vsc_[(size_t) qi]), mtl::Arg::B(b.qids),
                                          mtl::Arg::B(b.part), mtl::Arg::V(a)},
                  PC_QCHUNKS, G_QKV, 256, nT);
            }
            static const bool mergeh = [] { const char* e = std::getenv("STRATA_PROMPT_MERGEH"); return !(e && std::string(e) == "0"); }();
            if (mergeh) {   // the merge writes the fp16 operand directly (bitwise the same halves)
                D(P_(b.lqsa, "qsa_merge_h"), {mtl::Arg::B(b.part), mtl::Arg::B(b.qfull), mtl::Arg::B(b.xqh), mtl::Arg::V(a)}, G_QH, nT, 256);
            } else {
                D(P_(b.lqsa, "qsa_merge"), {mtl::Arg::B(b.part), mtl::Arg::B(b.qfull), mtl::Arg::B(b.XQ), mtl::Arg::V(a)}, G_QH, nT, 256);
                act16(b.XQ, b.xqh, (size_t) nT * G_QOUT);
            }
            rot16(b.xqh, G_QOUT);
            gemm(b.xqh, b.Wout, b.bo, nT, N, G_QOUT);
            ++qi;
        }
        // ---- MoE
        hc_read(bl + "hc_ffn", true);
        const gguf::Tensor &eg = T(bl + "ffn_gate_exps.weight"), &eu = T(bl + "ffn_up_exps.weight"), &ed = T(bl + "ffn_down_exps.weight");
        dq(T(bl + "ffn_gate_inp.weight"), b.Wr, 0, 0, true);
        dq(T(bl + "ffn_gate_inp_shexp.weight"), b.Wsg, 0, 0, false);
        dq(T(bl + "ffn_gate_shexp.weight"), b.Wshg, 0, 0, false);
        dq(T(bl + "ffn_up_shexp.weight"), b.Wshu, 0, 0, false);
        dq(T(bl + "ffn_down_shexp.weight"), b.Wshd, 0, 0, false);
        gemm(b.mixh, b.Wr, b.logits, nT, nexp_, N, true);
        gemm(b.mixh, b.Wshg, b.gsh, nT, NFF, N, false);
        gemm(b.mixh, b.Wshu, b.ush, nT, NFF, N, false);
        gemm(b.mixh, b.Wsg, b.sgv, nT, 1, N, false);
        const uint32_t nt = (uint32_t) nT;
        D(P_(b.lib, "route_topk"), {mtl::Arg::B(b.logits), mtl::Arg::B(b.ids), mtl::Arg::B(b.wts), mtl::Arg::V(nt), mtl::Arg::V((uint32_t) nexp_)}, (nT + 7) / 8, 1, 256, 1, true);
        const uint32_t nh = (uint32_t) nT * NFF;
        D(P_(b.lib, "swiglu_h"), {mtl::Arg::B(b.gsh), mtl::Arg::B(b.ush), mtl::Arg::B(b.hh), mtl::Arg::V(nh)}, (nh + 255) / 256, 1, 256, 1, false);
        rot16(b.hh, NFF);
#if defined(STRATA_Q4_LITE)
        if (sx_stream_) pcuts.push_back((int) ds.size());
#endif
        if (sx_on_) {
            // Qwen4 .strata routed experts for the chunk: pair kernels (q4m_moe.metal) on the router's ids / weights, the weighted sum into yr;
            // the shared expert and moe_out below are the GGUF path's
            if (sxp_rows_ < b.C) {
                sxp_rows_ = b.C;
                sxp_xr_ = cx_->alloc(4 * (size_t) b.C * N);
                sxp_gu_ = cx_->alloc(4 * (size_t) b.C * TOPK * 2 * NFF);
                sxp_act_ = cx_->alloc(4 * (size_t) b.C * TOPK * NFF);
                sxp_ye_ = cx_->alloc(4 * (size_t) b.C * TOPK * N);
                sxp_g_ = cx_->alloc(4 * (776 + (size_t) b.C * TOPK));
            }
            struct SxArgs { int32_t layer_base, topk, n_embd, n_ff, n_tok, sxd; } sa{l * nexp_, TOPK, N, NFF, nT, 1};
            const uint32_t npair = (uint32_t) nT * TOPK;
            const int nn = N;
            D(P_(lsx_, "q4m_fwht128"), {mtl::Arg::B(b.mixed), mtl::Arg::B(sxp_xr_), mtl::Arg::V(nn)}, (uint32_t) ((N / 128 + 3) / 4), (uint32_t) nT, 128);
            if (b.sxmm) {
                // the matrix-unit chunk: moe_mm.metal's plan (ragged tiles of one expert), the FWHT'd rows gathered as fp16, S_K gate/up (q4m_mm_gu),
                // the S_xd division + FWHT-128 of the activation (q4m_mm_act), S_K down (q4m_mm_dn), then mm_combine's weighted sum into yr
                const int nent = nT * TOPK, nblk = (nent + 1023) / 1024;
                PcMmPlanArgs pa{(uint32_t) nent, TOPK, (uint32_t) nexp_, (uint32_t) b.ms, (uint32_t) nblk,
                                (uint32_t) moe_grid_x(NFF, b.gu3[1], b.gu3[3]), (uint32_t) moe_grid_x(N, b.dn3[1], b.dn3[3])};
                const uint32_t nclr = (uint32_t) b.maxrows;
                D(P_(b.lib, "mm_clear"), {mtl::Arg::B(b.stok), mtl::Arg::V(nclr)}, (b.maxrows + 255) / 256, 1, 256);
                D(P_(b.lib, "mm_hist"), {mtl::Arg::B(b.ids), mtl::Arg::B(b.bcnt), mtl::Arg::V(pa)}, nblk, 1, 1024);
                D(P_(b.lib, "mm_scan6"), {mtl::Arg::B(b.bcnt), mtl::Arg::B(b.boff), mtl::Arg::B(b.eoff), mtl::Arg::B(b.tiles), mtl::Arg::B(b.meta),
                                          mtl::Arg::V(pa)}, 1, 1, nexp_);
                D(P_(b.lib, "mm_place"), {mtl::Arg::B(b.ids), mtl::Arg::B(b.wts), mtl::Arg::B(b.boff), mtl::Arg::B(b.eoff), mtl::Arg::B(b.stok),
                                          mtl::Arg::B(b.sw), mtl::Arg::B(b.pos), mtl::Arg::V(pa)}, nblk, 1, 1024);
                struct QmArgs { int32_t layer_base, n_embd, n_ff, hl; } qa{l * nexp_, N, NFF, b.sxhl ? b.maxrows : 0};
                const uint32_t ne = N;
                {
                    mtl::Dispatch g;
                    g.p = P_(lmm_, "q4m_mm_gather");
                    g.args = {mtl::Arg::B(sxp_xr_), mtl::Arg::B(b.stok), mtl::Arg::B(b.XS), mtl::Arg::V(qa)};
                    g.tg[0] = 256;
                    g.indirect = &b.meta;
                    g.ind_off = 8 * 4;
                    ds.push_back(g);
                }
                auto tl4 = [](const char* what, const int* t, int ms) { return std::string(what) + std::to_string(ms) + "_" + std::to_string(t[1]) + "_" + std::to_string(t[2]) + "_" + std::to_string(t[3]); };
                {
                    mtl::Dispatch gu;
                    const std::string fn = tl4("q4m_mm_gu_", b.gu3, b.ms);
                    gu.p = P_(lmm_, fn);
                    gu.args = {mtl::Arg::B(sx4_), mtl::Arg::B(sxd_), mtl::Arg::B(b.XS), mtl::Arg::B(b.GU), mtl::Arg::B(b.tiles), mtl::Arg::V(qa)};
                    gu.tg[0] = 32 * b.gu3[3];
                    gu.indirect = &b.meta;
                    gu.ind_off = 2 * 4;
                    ds.push_back(gu);
                }
                {
                    mtl::Dispatch ac;
                    ac.p = P_(lmm_, "q4m_mm_act");
                    ac.args = {mtl::Arg::B(b.GU), mtl::Arg::B(b.HS), mtl::Arg::V(qa)};
                    ac.tg[0] = 32 * (NFF / 128);
                    ac.indirect = &b.meta;
                    ac.ind_off = 8 * 4;
                    ds.push_back(ac);
                }
                {
                    mtl::Dispatch dn;
                    const std::string fn = tl4("q4m_mm_dn_", b.dn3, b.ms);
                    dn.p = P_(lmm_, fn);
                    dn.args = {mtl::Arg::B(sx4_), mtl::Arg::B(sxd_), mtl::Arg::B(b.HS), mtl::Arg::B(b.YE), mtl::Arg::B(b.tiles), mtl::Arg::V(qa)};
                    dn.tg[0] = 32 * b.dn3[3];
                    dn.indirect = &b.meta;
                    dn.ind_off = 5 * 4;
                    ds.push_back(dn);
                }
                const uint32_t ca[4] = {(uint32_t) nT, N, TOPK, 0};
                D(P_(b.lib, "mm_combine"), {mtl::Arg::B(b.YE), mtl::Arg::B(b.pos), mtl::Arg::B(b.sw), mtl::Arg::B(b.yr), mtl::Arg::V(ca)}, (nT * N + 255) / 256, 1, 256);
            } else if (b.sxsg) {
                // M1-M4 simdgroup_half8x8 grouped expert GEMMs (TM = 16, TN = 32, 4 simdgroups = 128 threads)
                const int nent = nT * TOPK, nblk = (nent + 1023) / 1024;
                PcMmPlanArgs pa{(uint32_t) nent, TOPK, (uint32_t) nexp_, 16u, (uint32_t) nblk, (uint32_t) ((NFF + 31) / 32), (uint32_t) ((N + 31) / 32)};
                const uint32_t nclr = (uint32_t) b.maxrows;
                D(P_(b.lib, "mm_clear"), {mtl::Arg::B(b.stok), mtl::Arg::V(nclr)}, (b.maxrows + 255) / 256, 1, 256);
                D(P_(b.lib, "mm_hist"), {mtl::Arg::B(b.ids), mtl::Arg::B(b.bcnt), mtl::Arg::V(pa)}, nblk, 1, 1024);
                D(P_(b.lib, "mm_scan"), {mtl::Arg::B(b.bcnt), mtl::Arg::B(b.boff), mtl::Arg::B(b.eoff), mtl::Arg::B(b.tiles), mtl::Arg::B(b.meta), mtl::Arg::V(pa)}, 1, 1, nexp_);
                D(P_(b.lib, "mm_place"), {mtl::Arg::B(b.ids), mtl::Arg::B(b.wts), mtl::Arg::B(b.boff), mtl::Arg::B(b.eoff), mtl::Arg::B(b.stok), mtl::Arg::B(b.sw), mtl::Arg::B(b.pos), mtl::Arg::V(pa)}, nblk, 1, 1024);
                struct QmSgArgs { int32_t layer_base, n_embd, n_ff, hl; } qa{l * nexp_, N, NFF, b.sxhl ? b.maxrows : 0};
                {
                    mtl::Dispatch g;
                    g.p = P_(lsx_, "q4m_sg_gather");
                    g.args = {mtl::Arg::B(sxp_xr_), mtl::Arg::B(b.stok), mtl::Arg::B(b.XS), mtl::Arg::V(qa)};
                    g.tg[0] = 256; g.indirect = &b.meta; g.ind_off = 8 * 4;
                    ds.push_back(g);
                }
                {
                    mtl::Dispatch gu;
                    gu.p = P_(lsx_, "q4m_sg_gu");
                    gu.args = {mtl::Arg::B(sx4_), mtl::Arg::B(sxd_), mtl::Arg::B(b.XS), mtl::Arg::B(b.GU), mtl::Arg::B(b.tiles), mtl::Arg::V(qa)};
                    gu.tg[0] = 128; gu.indirect = &b.meta; gu.ind_off = 2 * 4;
                    ds.push_back(gu);
                }
                {
                    mtl::Dispatch ac;
                    ac.p = P_(lsx_, "q4m_sg_act");
                    ac.args = {mtl::Arg::B(b.GU), mtl::Arg::B(b.HS), mtl::Arg::V(qa)};
                    ac.tg[0] = 32 * (NFF / 128); ac.indirect = &b.meta; ac.ind_off = 8 * 4;
                    ds.push_back(ac);
                }
                {
                    mtl::Dispatch dn;
                    dn.p = P_(lsx_, "q4m_sg_dn");
                    dn.args = {mtl::Arg::B(sx4_), mtl::Arg::B(sxd_), mtl::Arg::B(b.HS), mtl::Arg::B(b.YE), mtl::Arg::B(b.tiles), mtl::Arg::V(qa)};
                    dn.tg[0] = 128; dn.indirect = &b.meta; dn.ind_off = 5 * 4;
                    ds.push_back(dn);
                }
                const uint32_t ca[4] = {(uint32_t) nT, N, TOPK, 0};
                D(P_(b.lib, "mm_combine"), {mtl::Arg::B(b.YE), mtl::Arg::B(b.pos), mtl::Arg::B(b.sw), mtl::Arg::B(b.yr), mtl::Arg::V(ca)}, (nT * N + 255) / 256, 1, 256);
            } else {
            // the pairs grouped by expert: counts, offsets, order; then each expert's weights are decoded once for 8 pairs at a time
            D(P_(lsx_, "q4m_g_clear"), {mtl::Arg::B(sxp_g_)}, 4, 1, 256);
            D(P_(lsx_, "q4m_g_hist"), {mtl::Arg::B(b.ids), mtl::Arg::B(sxp_g_), mtl::Arg::V(sa)}, (npair + 255) / 256, 1, 256);
            D(P_(lsx_, "q4m_g_scan"), {mtl::Arg::B(sxp_g_)}, 1, 1, 256);
            D(P_(lsx_, "q4m_g_scatter"), {mtl::Arg::B(b.ids), mtl::Arg::B(sxp_g_), mtl::Arg::V(sa)}, (npair + 255) / 256, 1, 256);
            D(P_(lsx_, "q4m_moe_gu_t"), {mtl::Arg::B(sx4_), mtl::Arg::B(sxd_), mtl::Arg::B(sxp_g_), mtl::Arg::B(sxp_xr_), mtl::Arg::B(sxp_gu_), mtl::Arg::V(sa)},
              (uint32_t) ((2 * NFF + 3) / 4), (uint32_t) nexp_, 128);
            D(P_(lsx_, "q4m_moe_act"), {mtl::Arg::B(sx4_), mtl::Arg::B(sxd_), mtl::Arg::B(b.ids), mtl::Arg::B(sxp_gu_), mtl::Arg::B(sxp_act_), mtl::Arg::V(sa)},
              npair, 1, (uint32_t) (32 * (NFF / 128)));
            D(P_(lsx_, "q4m_moe_dn_t"), {mtl::Arg::B(sx4_), mtl::Arg::B(sxd_), mtl::Arg::B(sxp_g_), mtl::Arg::B(sxp_act_), mtl::Arg::B(sxp_ye_), mtl::Arg::V(sa)},
              (uint32_t) ((N + 3) / 4), (uint32_t) nexp_, 128);
            D(P_(lsx_, "q4m_wsum"), {mtl::Arg::B(sxp_ye_), mtl::Arg::B(b.wts), mtl::Arg::B(b.yr), mtl::Arg::V(sa)}, (uint32_t) ((nT * N + 255) / 256), 1, 256);
            }
        } else {
        const int nent = nT * TOPK, nblk = (nent + 1023) / 1024;
        // this layer's tiles and the grid x each one is dispatched over, computed together (src/moe_tiles.h)
        static const bool pc_v6m3_on = !(std::getenv("STRATA_METAL_PG_V6") && std::string(std::getenv("STRATA_METAL_PG_V6")) == "0");
        const bool use_v6m3 = pc_v6m3_on && !b.v3e && !b.v6tg && !m8_tail && (N % 64 == 0) && (NFF % 64 == 0) &&
                              gu6_m3_ok(eg.type) && dn6_m3_ok(ed.type);
        const MoeTile gu2 = gu2_tile(eg.type), dn2 = dn2_tile(ed.type);
        PcMmPlanArgs pa{(uint32_t) nent, TOPK, (uint32_t) nexp_, (uint32_t) (use_v6m3 ? 4 : (b.v6 ? b.ms : b.tm)), (uint32_t) nblk,
                        (uint32_t) (b.v7gu ? moe_grid_x(NFF, b.v7gu) : b.v3e ? moe_grid_x(NFF, b.gu3[1], b.gu3[3]) : moe_grid_x(NFF, use_v6m3 ? 32 : (b.v6tg ? b.gu3[1] : gu2.tn))),
                        (uint32_t) (b.v7dn ? moe_grid_x(N, b.v7dn) : b.v3e ? moe_grid_x(N, b.dn3[1], b.dn3[3]) : moe_grid_x(N, use_v6m3 ? 64 : (b.v6tg ? b.dn3[1] : dn2.tn)))};
        const uint32_t nclr = (uint32_t) b.maxrows;
        D(P_(b.lib, "mm_clear"), {mtl::Arg::B(b.stok), mtl::Arg::V(nclr)}, (b.maxrows + 255) / 256, 1, 256, 1, true);
        D(P_(b.lib, "mm_hist"), {mtl::Arg::B(b.ids), mtl::Arg::B(b.bcnt), mtl::Arg::V(pa)}, nblk, 1, 1024, 1, false);
        gemm(b.hh, b.Wshd, b.ys, nT, N, NFF, false);
        D(m8_tail ? P_(b.lib, "mm_scan", tail_constants, "mm_scan#m8") : P_(b.lib, (b.v6 || use_v6m3) ? "mm_scan6" : "mm_scan"),
          {mtl::Arg::B(b.bcnt), mtl::Arg::B(b.boff), mtl::Arg::B(b.eoff), mtl::Arg::B(b.tiles), mtl::Arg::B(b.meta),
                                mtl::Arg::V(pa)}, 1, 1, nexp_);
        D(P_(b.lib, "mm_place"), {mtl::Arg::B(b.ids), mtl::Arg::B(b.wts), mtl::Arg::B(b.boff), mtl::Arg::B(b.eoff), mtl::Arg::B(b.stok),
                                 mtl::Arg::B(b.sw), mtl::Arg::B(b.pos), mtl::Arg::V(pa)}, nblk, 1, 1024);
        PcMmArgs ma{eg.offset, eu.offset, ed.offset, 0, 0, (uint32_t) ref::row_bytes(eg.type, N), (uint32_t) ref::row_bytes(ed.type, NFF),
                    N, NFF};
        ma.gu_stride = (uint64_t) ma.gu_row * NFF;
        ma.d_stride = (uint64_t) ma.d_row * N;
        const size_t ebase = moe_rebase(ma.gate_off, ma.up_off, ma.down_off);
        const uint32_t ne = N;
        const bool hg = had_gu(l), hd = had_dn(l);
        if (hg) had_rows(ds, b.lib, "pc:", b.mixed, 0, b.mixr, 0, nT, N, hsx_.handle ? &hsx_ : nullptr, false);
        mtl::Dispatch g;
        g.p = P_(b.lib, "mm_gather");
        g.args = {mtl::Arg::B(hg ? b.mixr : b.mixed), mtl::Arg::B(b.stok), mtl::Arg::B(b.XS), mtl::Arg::V(ne)};
        g.tg[0] = 256;
        g.indirect = &b.meta;
        g.ind_off = 8 * 4;
        ds.push_back(g);
        auto tl3 = [](const int* t) { return std::to_string(t[0]) + "_" + std::to_string(t[1]) + "_" + std::to_string(t[2]) + "_" + std::to_string(t[3]); };
        mtl::Dispatch gu;
        if (b.v3e) {
            const std::string fn = b.v7gu ? "mm_gu7_" + std::to_string(eg.type) + "_" + std::to_string(b.ms) + "_" + std::to_string(b.v7gu)
                                 : b.v6 ? "mm_gu6_" + std::to_string(eg.type) + "_" + std::to_string(b.ms) + "_" + std::to_string(b.gu3[1]) + "_" +
                                              std::to_string(b.gu3[2]) + "_" + std::to_string(b.gu3[3])
                                        : "mm_gu3_" + std::to_string(eg.type) + "_" + tl3(b.gu3);
            gu.p = P_(b.lib, fn, mtl::Constants().b(7, true), fn + "#k4");
        } else if (b.v6tg) {
            const std::string fn = "mm_gu6_tg_" + std::to_string(eg.type) + "_" + std::to_string(b.ms) + "_" + std::to_string(b.gu3[1]) + "_" +
                                   std::to_string(b.gu3[2]) + "_" + std::to_string(b.gu3[3]);
            gu.p = P_(b.lib, fn);
        } else if (use_v6m3) {
            const std::string fn = "mm_gu6_m3_" + std::to_string(eg.type) + "_4_32_64_4";
            gu.p = P_(b.lib, fn, mtl::Constants().i(5, 0), fn + "#p0");
        } else {
            const std::string fn = "mm_gu2_" + std::to_string(eg.type) + gu2.name;
            gu.p = P_(b.lib, fn, gu_constants, fn + (m8_tail ? "#m8" : "#p0"));
        }
        gu.args = {mtl::Arg::B(W_, ebase), mtl::Arg::B(b.XS), mtl::Arg::B(b.HS), mtl::Arg::B(b.tiles), mtl::Arg::V(ma)};
        gu.tg[0] = b.v7gu ? 32 * b.ms : use_v6m3 ? 128 : (b.v3e || b.v6tg) ? 32 * b.gu3[3] : 64;
        gu.indirect = &b.meta;
        gu.ind_off = 2 * 4;
        ds.push_back(gu);
        if (hd) had_rows_ind(ds, b.lib, "pc:", b.HS, b.meta);
        mtl::Dispatch dn;
        if (b.v3e) {
            const std::string fn = b.v7dn ? "mm_down7_" + std::to_string(ed.type) + "_" + std::to_string(b.ms) + "_" + std::to_string(b.v7dn)
                                 : b.v6 ? "mm_down6_" + std::to_string(ed.type) + "_" + std::to_string(b.ms) + "_" + std::to_string(b.dn3[1]) + "_" +
                                              std::to_string(b.dn3[2]) + "_" + std::to_string(b.dn3[3])
                                        : "mm_down3_" + std::to_string(ed.type) + "_" + tl3(b.dn3);
            dn.p = P_(b.lib, fn, mtl::Constants().b(7, true), fn + "#k4");
        } else if (b.v6tg) {
            const std::string fn = "mm_down6_tg_" + std::to_string(ed.type) + "_" + std::to_string(b.ms) + "_" + std::to_string(b.dn3[1]) + "_" +
                                   std::to_string(b.dn3[2]) + "_" + std::to_string(b.dn3[3]);
            dn.p = P_(b.lib, fn);
        } else if (use_v6m3) {
            dn.p = P_(b.lib, "mm_down6_m3_" + std::to_string(ed.type) + "_4_64_64_4");
        } else {
            const std::string fn = "mm_down2_" + std::to_string(ed.type) + dn2.name;
            dn.p = m8_tail ? P_(b.lib, fn, tail_constants, fn + "#m8") : P_(b.lib, fn);
        }
        dn.args = {mtl::Arg::B(W_, ebase), mtl::Arg::B(b.HS), mtl::Arg::B(b.YE), mtl::Arg::B(b.tiles), mtl::Arg::V(ma)};
        dn.tg[0] = b.v7dn ? 32 * b.ms : use_v6m3 ? 128 : (b.v3e || b.v6tg) ? 32 * b.dn3[3] : 64;
        dn.indirect = &b.meta;
        dn.ind_off = 5 * 4;
        ds.push_back(dn);
        }
        if (!sx_on_ && (N & 3) == 0 && TOPK <= 16) {
            const uint32_t ca[4] = {(uint32_t) nT, N, TOPK, 0};
            D(P_(b.lib, "mm_combine_moe_out"),
              {mtl::Arg::B(b.YE), mtl::Arg::B(b.pos), mtl::Arg::B(b.sw), mtl::Arg::B(b.ys), mtl::Arg::B(b.sgv),
               mtl::Arg::B(b.bo), mtl::Arg::V(ca)},
              ((N >> 2) + 255) / 256, (uint32_t) nT, 256);
        } else {
            if (sx_on_) {
                gemm(b.hh, b.Wshd, b.ys, nT, N, NFF);
            } else {
                const uint32_t ca[4] = {(uint32_t) nT, N, TOPK, 0};
                D(P_(b.lib, "mm_combine"), {mtl::Arg::B(b.YE), mtl::Arg::B(b.pos), mtl::Arg::B(b.sw), mtl::Arg::B(b.yr), mtl::Arg::V(ca)},
                  (nT * N + 255) / 256, 1, 256);
            }
            const uint32_t oa[2] = {(uint32_t) nT, N};
            D(P_(b.lib, "moe_out"), {mtl::Arg::B(b.yr), mtl::Arg::B(b.ys), mtl::Arg::B(b.sgv), mtl::Arg::B(b.bo), mtl::Arg::V(oa)},
              (nT * N + 255) / 256, 1, 256);
        }
        if (taps_on_ && !tap_block_input_ && tap_slot_[l] >= 0) tap_dispatch(ds, l, b.R, b.bo, b.inj[cur_inj], tap_pro_buf(b.C + MAXT), nT);   // DFlash2
#if defined(STRATA_Q4_LITE)
        if (strata::kernels::cvec().covers(l)) {
            cvec_dispatch(ds, lib_, "", l, b.R, b.bo, b.inj[cur_inj], nT, true);
            pc_r_live = true;
        }
#endif
        if (l == 0 && ple_on_) {
            // layer 0's FFN write applied to R, then the PLE block (as the window: msl/ple.metal over nT rows)
            GrArgs a{N, HC, LR, (uint32_t) nT, 1u, eps_};
            D(P_(b.lib, "gr_norm"), {mtl::Arg::B(b.R), mtl::Arg::B(b.bo), mtl::Arg::B(b.inj[cur_inj]),
                                    mtl::Arg::B(W_, T("blk.1.hc_attn_norm.weight").offset), mtl::Arg::B(b.xn), mtl::Arg::V(a)},
              HC, nT, 256);
            act16(b.pemb, b.pembh, (size_t) nT * N);
            dq(T("blk.1.ple_key.weight"), b.Wpk);
            dq(T("blk.1.ple_value.weight"), b.Wpv);
            gemm(b.pembh, b.Wpk, b.pkey, nT, G_HCD, N);
            gemm(b.pembh, b.Wpv, b.pval, nT, N, N);
            struct PleArgs { uint32_t n_embd, hc; float eps; } pa2{N, HC, strata::kernels::NG_RMS_EPS};
            auto off = [&](const char* n) { return T(n).offset; };
            D(P(lple_, "ple_gnorm", {}, "ple_gnorm"), {mtl::Arg::B(b.pkey), mtl::Arg::B(W_, off("blk.1.ple_norm_key.weight")),
                                                       mtl::Arg::B(b.keyn), mtl::Arg::V(pa2)}, HC, nT, 256);
            D(P(lple_, "ple_gnorm", {}, "ple_gnorm"), {mtl::Arg::B(b.R), mtl::Arg::B(W_, off("blk.1.ple_norm_query.weight")),
                                                       mtl::Arg::B(b.qn), mtl::Arg::V(pa2)}, HC, nT, 256);
            D(P(lple_, "ple_gate_norm", {}, "ple_gate_norm"),
              {mtl::Arg::B(b.keyn), mtl::Arg::B(b.qn), mtl::Arg::B(b.pval), mtl::Arg::B(W_, off("blk.1.ple_norm_conv.weight")),
               mtl::Arg::B(b.gated), mtl::Arg::B(b.normW), mtl::Arg::V(pa2)}, HC, nT, 256);
            D(P(lple_, "ple_conv_add", {}, "ple_conv_add"),
              {mtl::Arg::B(pleHist_), mtl::Arg::B(b.normW), kw_arg(), mtl::Arg::B(b.gated),
               mtl::Arg::B(b.R), mtl::Arg::V(pa2)}, HC * N / 256, nT, 256);
        }
    }
    // every row's final residual (the last write applied): the drafter's prompt rows
    {
#if defined(STRATA_Q4_LITE)
        GrArgs a{N, HC, LR, (uint32_t) nT, pc_r_live ? 0u : 1u, eps_};
#else
        GrArgs a{N, HC, LR, (uint32_t) nT, 1u, eps_};
#endif
        D(P_(b.lib, "gr_norm"), {mtl::Arg::B(b.R), mtl::Arg::B(b.bo), mtl::Arg::B(b.inj[cur_inj]),
                                mtl::Arg::B(W_, T("output_hc_norm.weight").offset), mtl::Arg::B(b.xn), mtl::Arg::V(a)}, HC, nT, 256);
    }
    // STRATA_PROMPT_KPROF=1 (test tooling): every dispatch alone in its own command buffer, its GPU time kept per kernel and
    // shape, a table at exit.  The chunk then runs once more as a whole, so the GDN state is advanced twice: profiling only.
    static const bool kprof = std::getenv("STRATA_PROMPT_KPROF") != nullptr;
    if (kprof && nT >= 1024) pc_kprof(ds, nT, pos0);
    static const bool hostpipe = [] { const char* e = std::getenv("STRATA_METAL_PROMPT_HOSTPIPE"); return !(e && std::string(e) == "0"); }();
    if (hostpipe && next_tokens != nullptr && next_nT > 0 && g_embd_rows == nullptr) {
        const int32_t pv[2] = {nT >= 2 ? (int32_t) tokens[nT - 2] : ss.ple_prev[1], (int32_t) tokens[nT - 1]};
        const int64_t npos = pos0 + nT;
        pc_next_ = std::async(std::launch::async, [this, next_tokens, next_nT, npos, pv0 = pv[0], pv1 = pv[1]] {
            PcHost h;
            const int32_t pp[2] = {pv0, pv1};
            pc_host_rows(next_tokens, next_nT, npos, pp, h);
            return h;
        });
    }
    // #9574: the chunk's whole dispatch list runs in one synchronous command buffer, and the serve
    // watchdog only beats between chunks.  On Apple Silicon without the M5 layout (M1-M4) a 2048-row
    // chunk takes 50-60 s on an M4 and more on a throttled MacBook Air, so the 60 s STRATA_WATCHDOG_S
    // ended a read that was still making progress.  Give the wait a bounded allowance sized from the
    // chunk's rows (8 rows/s is far below every measured Mac rate); a real hang is still ended, after
    // the allowance.  Cleared right after, so every later step keeps the ordinary limit.
    static const bool graph_on = !(std::getenv("STRATA_PROMPT_GRAPH") && std::string(std::getenv("STRATA_PROMPT_GRAPH")) == "0");
    strata::core::progress_allow(30 + nT / 8);
#if defined(STRATA_Q4_LITE)
    double g = 0.0;
    if (sx_stream_ && !pcuts.empty()) {
        struct PcutCtx { Window* w; const int32_t* ids; int n; } pctx{this, b.ids.as<int32_t>(), nT * TOPK};
        g = cx_->run_graph_seg(ds, pcuts, [](void* u, int s) {
            auto* c = (PcutCtx*) u;
            c->w->sx_st_->ensure_layer(s, c->ids, c->n, c->w->sxd_.as<strata_metal::SxDescH>());
        }, &pctx);
    } else {
        g = graph_on ? cx_->run_graph(ds) : cx_->run(ds);
    }
#else
    const double g = graph_on ? cx_->run_graph(ds) : cx_->run(ds);
#endif
    strata::core::progress_allow(0);   // the ordinary limit again, and a beat
    b.gpu_ms += 1000.0 * g;
    hp_ = 1 - hp_;
    // the host side of the commit: the PLE history (the last 9 normalized rows) and the n-gram context
    if (ple_on_) {
        using namespace strata::kernels;
        const float* nw = b.normW.as<float>();
        float* hist = pleHist_.as<float>();
        for (int c = 0; c < NG_HC_DIM; ++c) {
            float* col = hist + (size_t) c * NG_HIST;
            float tmp[NG_HIST * 2];
            int k = 0;
            const int keep_old = std::max(0, NG_HIST - nT);
            for (int r = NG_HIST - keep_old; r < NG_HIST; ++r) tmp[k++] = col[r];
            for (int t = std::max(0, nT - NG_HIST); t < nT; ++t) tmp[k++] = nw[(size_t) t * NG_HC_DIM + c];
            for (int r = 0; r < NG_HIST; ++r) col[r] = tmp[r];
        }
    }
    for (int t = 0; t < nT; ++t) {
        ss.ple_prev[0] = ss.ple_prev[1];
        ss.ple_prev[1] = (int32_t) tokens[t];
    }
    if (taps_on_ && !tap_deliver(tap_pro_, nT, pos0, err)) return false;   // DFlash2: the prompt rows the drafter looks at
    last_T_ = 0;   // nothing to commit
    last_head_T_ = 0;
    lm_valid_ = false;
    lm_rows_ = 0;
    head_rows_ = 0;
    return true;
}

// the prompt chain's upper-bound chunk size: STRATA_METAL_PROMPT_CHUNK rows (default 1024 on <=24 GB Macs, else 2048; 64..8192)
static int prompt_chain_rows() {
    static const int C = [] {
        const char* e = std::getenv("STRATA_METAL_PROMPT_CHUNK");
        if (e) return std::max(64, std::min(8192, std::atoi(e)));
        return metal_phys_bytes() <= (24ull << 30) ? 1024 : 2048;
    }();
    return C;
}

bool Window::prompt(const int64_t* tokens, int64_t n, int64_t pos0,
                    const std::function<bool(const float*, int64_t, int64_t, std::string&)>& on_chunk, std::string& err) {
    static const bool chunk_env = std::getenv("STRATA_METAL_PROMPT_CHUNK") != nullptr;
    static const uint64_t phys = metal_phys_bytes();
    static const int C_cfg = [&] {
        const char* e = std::getenv("STRATA_METAL_PROMPT_CHUNK");
        if (e) return std::max(64, std::min(8192, std::atoi(e)));
        if (phys <= (24ull << 30)) return 1024;   // #10839 / Q4-10: save ~1.5 GB peak on <=24 GB Macs
        return (kqp_metal_on_ && m5_layout() && phys >= (64ull << 30)) ? 1024 : 2048;
    }();
    // #11473: a streaming native pack (prompt_run_rows) below 96 GB uses 1024 unless STRATA_METAL_PROMPT_CHUNK sets one
#if defined(STRATA_Q4_LITE)
    const int C = (sx_stream_ && !chunk_env) ? 512 : ((stream_ && phys < (96ull << 30) && !chunk_env) ? 1024 : C_cfg);
#else
    const int C = stream_ && phys < (96ull << 30) && !chunk_env ? 1024 : C_cfg;
#endif
    if (!pc_setup((int) std::min<int64_t>(C, std::max<int64_t>(n, 64)))) { err = "metal prompt: setup failed"; return false; }
    const double t0 = now_ms();
    pb_.gpu_ms = pb_.host_ms = pb_.mtp_ms = pb_.hidden_ms = pb_.emb_ms = pb_.ple_ms = 0;
    struct MtpJoin { Window* w; ~MtpJoin() { w->mtp_wait(); w->pc_drain(); } } mtp_join{this};   // (every way out waits for the drafter's last rows)
    for (int64_t c = 0; c < n; c += C) {
        const int nT = (int) std::min<int64_t>(C, n - c);
        if (pos0 + c + nT + 1 >= max_cells_) { err = "metal prompt: the prompt runs past the context"; return false; }
        const int next_nT = (int) std::min<int64_t>(C, n - c - nT);
        if (!pc_chunk(tokens + c, nT, pos0 + c, err, next_nT > 0 ? tokens + c + nT : nullptr, next_nT)) return false;
        if (on_chunk) {
            const double tm0 = now_ms();
            mpsrc_ = &pb_.R;   // the drafter's prompt rows are this chunk's final residuals
            const bool ok = on_chunk(nullptr, nT, pos0 + c, err);
            mpsrc_ = nullptr;
            if (mtp_async_) std::swap(pb_.R, pb_.R2);   // the drafter's rows are still reading this chunk's residuals: the next chunk writes the other
            pb_.mtp_ms += now_ms() - tm0;
            if (!ok) return false;
        }
    }
    if (std::getenv("STRATA_METAL_TRACE") || std::getenv("STRATA_METAL_PROFILE"))
        std::fprintf(stderr, "strata metal: prompt %lld tokens in %.1f ms (GPU %.1f ms, host rows %.1f ms [+%.1f ms beside the GPU; embeddings %.1f, PLE %.1f], drafter rows %.1f ms) "
                             "-> %.1f tok/s\n", (long long) n, now_ms() - t0, pb_.gpu_ms, pb_.host_ms, pb_.hidden_ms, pb_.emb_ms, pb_.ple_ms, pb_.mtp_ms,
                     1000.0 * (double) n / (now_ms() - t0));
    return true;
}

// Multi-prompt co-read (STRATA_KQP_METAL=1): packs several prompts' segments into ONE shared weight pass
// (dense/HC/MoE/PLE GEMMs run once over all nT concatenated tokens; only GDN/QSA/PLE-conv run per segment
// directly into each slot's Metal SeqSet buffers -> zero extra weight traffic, zero slot_copy!).
bool Window::pc_chunk_multi(const std::vector<MultiSeg>& chunk_segs, int nT, std::string& err) {
    PromptBufs& b = pb_;
    if (active_ != 0) activate(0);
    if (mrope_on()) { err = "prefill: multi-prompt read declined (mrope active)"; return false; }
    if (sx_on_) { err = "prefill: multi-prompt read declined (strata experts)"; return false; }
    struct Span {
        int off = 0;
        int len = 0;
        int64_t pos0 = 0;
        int set = 0;
        int hp = 0;
        strata::core::SessionState* ss = nullptr;
        const int64_t* tokens = nullptr;
    };
    std::vector<Span> spans;
    spans.reserve(chunk_segs.size());
    int off_acc = 0;
    int64_t max_pos = 0;
    for (const auto& sg : chunk_segs) {
        if (sg.set < 0 || (sg.set > 0 && sg.set >= (int) sets_.size())) {
            err = "prefill: multi-prompt read declined (unknown slot set)";
            return false;
        }
        if (sg.set > 0 && sets_[(size_t) sg.set]->pend_fold > 0) {
            err = "prefill: multi-prompt read declined (slot fold pending)";
            return false;
        }
        if (sg.pos0 + sg.n + 1 >= max_cells_) {
            err = "metal prompt_multi: prompt runs past context";
            return false;
        }
        if (sg.pos0 == 0 && sg.set > 0) zero_slot(sg.set - 1);
        Span sp;
        sp.off = off_acc;
        sp.len = (int) sg.n;
        sp.pos0 = sg.pos0;
        sp.set = sg.set;
        sp.hp = (sg.set == 0) ? hp_ : sets_[(size_t) sg.set]->hp;
        sp.ss = sg.ss;
        sp.tokens = sg.tokens;
        spans.push_back(sp);
        off_acc += sp.len;
        max_pos = std::max<int64_t>(max_pos, sg.pos0 + sg.n);
    }
    const double th0 = now_ms();
    // Host embeddings + PLE rows per segment
    for (const auto& sp : spans) {
        const int32_t prev0[2] = {sp.ss->ple_prev[0], sp.ss->ple_prev[1]};
        PcHost cur;
        if (!pc_host_rows(sp.tokens, sp.len, sp.pos0, prev0, cur)) { err = cur.err; return false; }
        for (int t = 0; t < sp.len; ++t) {
            float* r = b.R.as<float>() + (size_t) (sp.off + t) * HC * N;
            std::memcpy(r, cur.emb.data() + (size_t) t * N, (size_t) N * 4);
            for (int c = 1; c < HC; ++c) std::memcpy(r + (size_t) c * N, r, (size_t) N * 4);
        }
        if (ple_on_) {
            std::memcpy(b.pemb.as<float>() + (size_t) sp.off * N, cur.ple.data(), (size_t) sp.len * N * 4);
        }
    }
    b.host_ms += now_ms() - th0;

    std::vector<mtl::Dispatch> ds;
    ds.reserve(2400 + spans.size() * 120);
    nb_ = false;
    if (pend_fold_ > 0) {
        fold(ds, pend_fold_, 1 - hp_);
        pend_fold_ = 0;
    }
    auto P_ = [&](int l, const std::string& fn, const mtl::Constants& c = {}, const std::string& key = "") {
        return P(l, fn, c, "pc:" + (key.empty() ? fn : key));
    };
    auto D = [&](const mtl::Pipeline* p, std::vector<mtl::Arg> a, uint32_t gx, uint32_t gy, uint32_t tg, uint32_t gz = 1) {
        mtl::Dispatch d;
        d.p = p;
        d.args = std::move(a);
        d.grid[0] = gx; d.grid[1] = gy; d.grid[2] = gz;
        d.tg[0] = tg;
        mtl::require_fit(d, "prompt-multi dispatch");
        ds.push_back(std::move(d));
    };
    auto gemm = [&](const mtl::Buffer& A, const mtl::Buffer& B, const mtl::Buffer& Y, int M, int Nn, int K) {
        int tm = 64, tn = Nn <= 64 ? 32 : 64, sg = 4;
        gemm_tile(cx_->device_name(), Nn, K, tm, tn, sg);
        const std::string fn = "gemm_f16_" + std::to_string(tm) + "_" + std::to_string(tn) + "_" + std::to_string(sg);
        PcGemmArgs g{M, Nn, K, 0};
        D(P_(b.lib, fn), {mtl::Arg::B(A), mtl::Arg::B(B), mtl::Arg::B(Y), mtl::Arg::V(g)}, (Nn + tn - 1) / tn, (M + tm - 1) / tm, (uint32_t) (32 * sg));
    };
    auto dq = [&](const gguf::Tensor& t, const mtl::Buffer& out, size_t out_off = 0, uint32_t perm = 0) {
        const int n_in = (int) t.shape[0], n_out = t.shape.size() > 1 ? (int) t.shape[1] : 1;
        PcDqArgs a{(uint32_t) n_in, (uint32_t) n_out, (uint32_t) ref::row_bytes(t.type, n_in), perm};
        D(P_(b.lib, "dq_f16_" + std::to_string(t.type)), {mtl::Arg::B(W_, t.offset), mtl::Arg::B(out, out_off), mtl::Arg::V(a)},
          (n_in / pc_unit_of(t.type) + 63) / 64, n_out, 64);
        if (rot_ && !b.rot_act && pc_rotated(t.name)) {
            const uint32_t nk = (uint32_t) n_in;
            D(P_(lsx_, "q4m_unrot_f16"), {mtl::Arg::B(out, out_off), mtl::Arg::V(nk)}, (uint32_t) ((n_in / 128 + 3) / 4), (uint32_t) n_out, 128);
        }
    };
    auto rot16 = [&](const mtl::Buffer& xh, int n_cols) {
        if (!b.rot_act) return;
        const uint32_t nk = (uint32_t) n_cols;
        D(P_(lsx_, "q4m_unrot_f16"), {mtl::Arg::B(xh), mtl::Arg::V(nk)}, (uint32_t) ((n_cols / 128 + 3) / 4), (uint32_t) nT, 128);
    };
    auto act16 = [&](const mtl::Buffer& x, const mtl::Buffer& xh, size_t n) {
        const uint32_t nn = (uint32_t) n;
        D(P_(b.lib, "act_f16"), {mtl::Arg::B(x), mtl::Arg::B(xh), mtl::Arg::V(nn)}, (nn + 255) / 256, 1, 256);
    };
    // Helpers resolving live (set == 0) vs slot stash (set > 0) buffers while active_ == 0
    auto gst_of = [&](int set, int gi) -> const mtl::Buffer& { return set == 0 ? gst_[(size_t) gi] : sets_[(size_t) set]->gst[(size_t) gi]; };
    auto ghist_of = [&](int set, int p, int gi) -> const mtl::Buffer& {
        if (set == 0) return ghist_[p][(size_t) gi];
        return p == 0 ? sets_[(size_t) set]->gh0[(size_t) gi] : sets_[(size_t) set]->gh1[(size_t) gi];
    };
    auto kq_of = [&](int set, int qi) -> const mtl::Buffer& { return set == 0 ? kq_[(size_t) qi] : sets_[(size_t) set]->kq[(size_t) qi]; };
    auto vq_of = [&](int set, int qi) -> const mtl::Buffer& { return set == 0 ? vq_[(size_t) qi] : sets_[(size_t) set]->vq[(size_t) qi]; };
    auto ksc_of = [&](int set, int qi) -> const mtl::Buffer& { return set == 0 ? ksc_[(size_t) qi] : sets_[(size_t) set]->ksc[(size_t) qi]; };
    auto vsc_of = [&](int set, int qi) -> const mtl::Buffer& { return set == 0 ? vsc_[(size_t) qi] : sets_[(size_t) set]->vsc[(size_t) qi]; };
    auto tail_of = [&](int set, int qi) -> const mtl::Buffer& { return set == 0 ? tail_[(size_t) qi] : sets_[(size_t) set]->tail[(size_t) qi]; };
    auto dead_of = [&](int set, int qi) -> const mtl::Buffer& { return set == 0 ? dead_[(size_t) qi] : sets_[(size_t) set]->dead[(size_t) qi]; };
    auto pooled_of = [&](int set, int qi) -> const mtl::Buffer& { return set == 0 ? pooled_[(size_t) qi] : sets_[(size_t) set]->pooled[(size_t) qi]; };
    auto ple_of = [&](int set) -> const mtl::Buffer& { return set == 0 ? pleHist_ : sets_[(size_t) set]->pleHist; };

    const int MB = (int) max_cells_ / 4 + 2;
    int cur_inj = 0;
    auto hc_read = [&](const std::string& pre, bool apply) {
        const gguf::Tensor &tn = T(pre + "_norm.weight"), &tdn = T(pre + "_down.weight"), &tin = T(pre + "_inject.weight"),
                           &tup = T(pre + "_up.weight");
        dq(tdn, b.WD);
        dq(tin, b.WD, (size_t) 2 * LR * HC * N);
        GrArgs a{N, HC, LR, (uint32_t) nT, apply ? 1u : 0u, eps_};
        PcEpiArgs ea{(uint32_t) nT, N, HC, LR};
        dq(tup, b.WU, 0, HC);
        D(P_(b.lib, "gr_norm_h"), {mtl::Arg::B(b.R), mtl::Arg::B(b.bo), mtl::Arg::B(b.inj[cur_inj]), mtl::Arg::B(W_, tn.offset),
                                  mtl::Arg::B(b.xnh), mtl::Arg::V(a)}, HC, nT, 256);
        gemm(b.xnh, b.WD, b.V, nT, LR + HC, HC * N);
        D(P_(b.lib, "gr_epi_down"), {mtl::Arg::B(b.V), mtl::Arg::B(b.loh), mtl::Arg::B(b.inj[1 - cur_inj]), mtl::Arg::V(ea)},
          (nT * (LR + HC) + 255) / 256, 1, 256);
        PcGemmArgs g{nT, HC * N, LR, 0};
        D(P_(b.lib, "gemm_hc_up_64_64_4"), {mtl::Arg::B(b.loh), mtl::Arg::B(b.WU), mtl::Arg::B(b.xnh), mtl::Arg::B(b.mixed),
                                           mtl::Arg::B(b.mixh), mtl::Arg::V(g), mtl::Arg::V(ea)},
          HC * N / 64, (nT + 63) / 64, 128);
        rot16(b.mixh, N);
        cur_inj = 1 - cur_inj;
    };

#if defined(STRATA_Q4_LITE)
    if (strata::kernels::cvec().loaded() && !cvec_sync(err)) return false;
    bool pc_r_live = false;
#endif
    int gi = 0, qi = 0;
    for (int l = 0; l < G_NL; ++l) {
        const std::string bl = "blk." + std::to_string(l) + ".";
#if defined(STRATA_Q4_LITE)
        hc_read(bl + "hc_attn", l > 0 && !(l == 1 && ple_on_) && !pc_r_live);
        pc_r_live = false;
#else
        hc_read(bl + "hc_attn", l > 0 && !(l == 1 && ple_on_));
#endif
        if (l % G_QI != G_QI - 1) {
            dq(T(bl + "ssm_out.weight"), b.Wout);
            if (b.fused) {
                dq(T(bl + "attn_qkv.weight"), b.Wcat, 0);
                dq(T(bl + "attn_gate.weight"), b.Wcat, (size_t) 2 * G_CONV * N);
                dq(T(bl + "ssm_alpha.weight"), b.Wcat, (size_t) 2 * (G_CONV + G_ZV) * N);
                dq(T(bl + "ssm_beta.weight"), b.Wcat, (size_t) 2 * (G_CONV + G_ZV + G_HV) * N);
                gemm(b.mixh, b.Wcat, b.yf, nT, G_GDNF, N);
            } else {
                dq(T(bl + "attn_qkv.weight"), b.Wqkv);
                dq(T(bl + "attn_gate.weight"), b.Wz);
                dq(T(bl + "ssm_alpha.weight"), b.Wal);
                dq(T(bl + "ssm_beta.weight"), b.Wbe);
                gemm(b.mixh, b.Wqkv, b.qkv, nT, G_CONV, N);
                gemm(b.mixh, b.Wz, b.z, nT, G_ZV, N);
                gemm(b.mixh, b.Wal, b.al, nT, G_HV, N);
                gemm(b.mixh, b.Wbe, b.be, nT, G_HV, N);
            }
            for (const auto& sp : spans) {
                PcGdnPArgs ga{(uint32_t) sp.len, G_HK, G_HV, G_CONV, eps_, 0};
                const size_t o_gqn = (size_t) sp.off * G_HK * G_SS * 4;
                const size_t o_gvc = (size_t) sp.off * G_ZV * 4;
                const size_t o_ggb = (size_t) sp.off * G_HV * 2 * 4;
                const size_t o_gkq = (size_t) sp.off * G_HK * 4;
                const size_t o_ygh = (size_t) sp.off * G_ZV * 2;
                if (b.fused) {
                    const size_t o_yf = (size_t) sp.off * G_GDNF * 4;
                    D(P_(b.lgdn, "gdn_pre", mtl::Constants().i(7, G_GDNF), "gdn_pre_f"),
                      {mtl::Arg::B(b.yf, o_yf), mtl::Arg::B(ghist_of(sp.set, sp.hp, gi)), mtl::Arg::B(W_, T(bl + "ssm_conv1d.weight").offset),
                       mtl::Arg::B(b.yf, o_yf + (size_t) 4 * (G_CONV + G_ZV)), mtl::Arg::B(b.yf, o_yf + (size_t) 4 * (G_CONV + G_ZV + G_HV)),
                       mtl::Arg::B(W_, T(bl + "ssm_dt.bias").offset), mtl::Arg::B(W_, T(bl + "ssm_a").offset),
                       mtl::Arg::B(b.gqn, o_gqn), mtl::Arg::B(b.gkn, o_gqn), mtl::Arg::B(b.gvc, o_gvc),
                       mtl::Arg::B(b.ggb, o_ggb), mtl::Arg::B(b.gkq, o_gkq),
                       mtl::Arg::B(ghist_of(sp.set, 1 - sp.hp, gi)), mtl::Arg::V(ga)},
                      G_HK + G_HV / 2, sp.len, 256);
                } else {
                    D(P_(b.lgdn, "gdn_pre"),
                      {mtl::Arg::B(b.qkv, (size_t) sp.off * G_CONV * 4), mtl::Arg::B(ghist_of(sp.set, sp.hp, gi)),
                       mtl::Arg::B(W_, T(bl + "ssm_conv1d.weight").offset), mtl::Arg::B(b.al, (size_t) sp.off * G_HV * 4),
                       mtl::Arg::B(b.be, (size_t) sp.off * G_HV * 4), mtl::Arg::B(W_, T(bl + "ssm_dt.bias").offset),
                       mtl::Arg::B(W_, T(bl + "ssm_a").offset), mtl::Arg::B(b.gqn, o_gqn), mtl::Arg::B(b.gkn, o_gqn),
                       mtl::Arg::B(b.gvc, o_gvc), mtl::Arg::B(b.ggb, o_ggb), mtl::Arg::B(b.gkq, o_gkq),
                       mtl::Arg::B(ghist_of(sp.set, 1 - sp.hp, gi)), mtl::Arg::V(ga)},
                      G_HK + G_HV / 2, sp.len, 256);
                }
                if (b.gwy && sp.len >= 32) {
                    const uint32_t nc = (uint32_t) ((sp.len + 31) / 32);
                    D(P_(b.lgdn, "gdn_cprep2", mtl::Constants().i(6, 0)),
                      {mtl::Arg::B(b.gqn, o_gqn), mtl::Arg::B(b.gkn, o_gqn), mtl::Arg::B(b.gvc, o_gvc), mtl::Arg::B(b.ggb, o_ggb),
                       mtl::Arg::B(b.gwy_U), mtl::Arg::B(b.gwy_W), mtl::Arg::B(b.gwy_lg), mtl::Arg::B(b.gwy_M), mtl::Arg::V(ga)},
                      G_HV, nc, 256);
                    D(P_(b.lgdn, "gdn_cstate2", mtl::Constants().i(6, 0)),
                      {mtl::Arg::B(gst_of(sp.set, gi)), mtl::Arg::B(b.gqn, o_gqn), mtl::Arg::B(b.gkn, o_gqn),
                       mtl::Arg::B(b.gwy_U), mtl::Arg::B(b.gwy_W), mtl::Arg::B(b.gwy_lg), mtl::Arg::B(b.gwy_M),
                       mtl::Arg::B(b.go, o_gvc), mtl::Arg::V(ga)},
                      G_HV * 4, 1, 128);
                } else {
                    D(P_(b.lgdn, gdn_scan_name(cx_->device_name(), sp.len), mtl::Constants().i(6, 0)),
                      {mtl::Arg::B(gst_of(sp.set, gi)), mtl::Arg::B(b.gqn, o_gqn), mtl::Arg::B(b.gkn, o_gqn),
                       mtl::Arg::B(b.gvc, o_gvc), mtl::Arg::B(b.ggb, o_ggb), mtl::Arg::B(b.gkq, o_gkq),
                       mtl::Arg::B(b.go, o_gvc), mtl::Arg::V(ga)},
                      G_HV * 4, 1, 32 * 4);
                }
                if (b.fused)
                    D(P_(b.lgdn, "gdn_post", mtl::Constants().i(7, G_GDNF), "gdn_post_f"),
                      {mtl::Arg::B(b.go, o_gvc), mtl::Arg::B(b.yf, (size_t) sp.off * G_GDNF * 4 + (size_t) 4 * G_CONV),
                       mtl::Arg::B(W_, T(bl + "ssm_norm.weight").offset), mtl::Arg::B(b.ygh, o_ygh), mtl::Arg::B(b.yg, o_gvc), mtl::Arg::V(ga)},
                      G_HV, sp.len, 128);
                else
                    D(P_(b.lgdn, "gdn_post"),
                      {mtl::Arg::B(b.go, o_gvc), mtl::Arg::B(b.z, o_gvc), mtl::Arg::B(W_, T(bl + "ssm_norm.weight").offset),
                       mtl::Arg::B(b.ygh, o_ygh), mtl::Arg::B(b.yg, o_gvc), mtl::Arg::V(ga)},
                      G_HV, sp.len, 128);
            }
            rot16(b.ygh, G_ZV);
            gemm(b.ygh, b.Wout, b.bo, nT, N, G_ZV);
            ++gi;
        } else {
            dq(T(bl + "attn_q.weight"), b.Wq);
            dq(T(bl + "attn_k.weight"), b.Wk);
            dq(T(bl + "attn_v.weight"), b.Wv);
            dq(T(bl + "indexer.q_proj.weight"), b.Wiq);
            dq(T(bl + "indexer.k_proj.weight"), b.Wik);
            dq(T(bl + "attn_output.weight"), b.Wout);
            gemm(b.mixh, b.Wq, b.qfull, nT, G_QFULL, N);
            gemm(b.mixh, b.Wk, b.kcur, nT, G_KV, N);
            gemm(b.mixh, b.Wv, b.vcur, nT, G_KV, N);
            gemm(b.mixh, b.Wiq, b.iqr, nT, G_IQR, N);
            gemm(b.mixh, b.Wik, b.ikr, nT, G_ID, N);
            for (const auto& sp : spans) {
                QsaArgs a{(uint32_t) sp.pos0, 0, (uint32_t) max_cells_, (uint32_t) sp.len, eps_};
                const size_t o_qf = (size_t) sp.off * G_QFULL * 4;
                const size_t o_kv = (size_t) sp.off * G_KV * 4;
                const size_t o_iq = (size_t) sp.off * G_IQR * 4;
                const size_t o_ik = (size_t) sp.off * G_ID * 4;
                const size_t o_qc = (size_t) sp.off * G_QOUT * 4;
                const size_t o_qch = (size_t) sp.off * G_QOUT * 2;
                const size_t o_qi = (size_t) sp.off * G_IH * G_ID * 4;
                const size_t o_sc = (size_t) sp.off * (size_t) MB * 4;
                const size_t o_id = (size_t) sp.off * PC_QB * 4;
                const size_t o_pt = (size_t) sp.off * PC_QCHUNKS * G_QH * (G_QD + 2) * 4;
                D(P_(b.lqsa, "qsa_prep", qsa_c(), qsa_k()),
                  {mtl::Arg::B(b.qfull, o_qf), mtl::Arg::B(b.kcur, o_kv), mtl::Arg::B(b.vcur, o_kv), mtl::Arg::B(b.iqr, o_iq),
                   mtl::Arg::B(b.ikr, o_ik), mtl::Arg::B(W_, T(bl + "attn_q_norm.weight").offset),
                   mtl::Arg::B(W_, T(bl + "attn_k_norm.weight").offset), mtl::Arg::B(W_, T(bl + "indexer.q_norm.weight").offset),
                   mtl::Arg::B(W_, T(bl + "indexer.k_norm.weight").offset), mtl::Arg::B(cs_), mtl::Arg::B(b.qcur, o_qc),
                   mtl::Arg::B(b.qidx, o_qi), mtl::Arg::B(kq_of(sp.set, qi)), mtl::Arg::B(vq_of(sp.set, qi)),
                   mtl::Arg::B(ksc_of(sp.set, qi)), mtl::Arg::B(vsc_of(sp.set, qi)), mtl::Arg::B(tail_of(sp.set, qi)),
                   mtl::Arg::B(dead_of(sp.set, qi)), mtl::Arg::B(pooled_of(sp.set, qi)), mtl::Arg::V(a), mtl::Arg::B(mrope_)},
                  G_QPREP, sp.len, 256);
                if (sp.pos0 + sp.len > PC_QB) {
                    if (b.k4)
                        D(P_(b.lqsa, "qsa_score_mm"), {mtl::Arg::B(b.qidx, o_qi), mtl::Arg::B(pooled_of(sp.set, qi)),
                                                        mtl::Arg::B(dead_of(sp.set, qi)), mtl::Arg::B(b.scores, o_sc), mtl::Arg::V(a)},
                          (uint32_t) (((sp.pos0 + sp.len) / 4 + 1 + 63) / 64), (sp.len + 15) / 16, 128);
                    else
                        D(P_(b.lqsa, "qsa_score"), {mtl::Arg::B(b.qidx, o_qi), mtl::Arg::B(pooled_of(sp.set, qi)),
                                                    mtl::Arg::B(dead_of(sp.set, qi)), mtl::Arg::B(b.scores, o_sc), mtl::Arg::V(a)},
                          (uint32_t) (((sp.pos0 + sp.len) / 4 + 1 + 7) / 8), sp.len, 256);
                }
                D(P_(b.lqsa, "qsa_topk"), {mtl::Arg::B(b.scores, o_sc), mtl::Arg::B(b.qids, o_id), mtl::Arg::V(a)}, sp.len, 1, 1024);
                if (b.k4) {
                    const uint32_t nq = (uint32_t) sp.len * G_QOUT;
                    D(P_(b.lqsa, "qsa_q_f16"), {mtl::Arg::B(b.qcur, o_qc), mtl::Arg::B(b.qcurh, o_qch), mtl::Arg::V(nq)}, (nq + 255) / 256, 1, 256);
                    D(P_(b.lqsa, "qsa_attn_mm", mtl::Constants().b(7, true), "qsa_attn_mm#k4"),
                      {mtl::Arg::B(b.qcurh, o_qch), mtl::Arg::B(kq_of(sp.set, qi)), mtl::Arg::B(vq_of(sp.set, qi)),
                       mtl::Arg::B(ksc_of(sp.set, qi)), mtl::Arg::B(vsc_of(sp.set, qi)), mtl::Arg::B(b.qids, o_id),
                       mtl::Arg::B(b.part, o_pt), mtl::Arg::V(a)},
                      PC_QCHUNKS, G_QKV, 32, sp.len);
                } else {
                    D(P_(b.lqsa, "qsa_attn"),
                      {mtl::Arg::B(b.qcur, o_qc), mtl::Arg::B(kq_of(sp.set, qi)), mtl::Arg::B(vq_of(sp.set, qi)),
                       mtl::Arg::B(ksc_of(sp.set, qi)), mtl::Arg::B(vsc_of(sp.set, qi)), mtl::Arg::B(b.qids, o_id),
                       mtl::Arg::B(b.part, o_pt), mtl::Arg::V(a)},
                      PC_QCHUNKS, G_QKV, 256, sp.len);
                }
                D(P_(b.lqsa, "qsa_merge_h"), {mtl::Arg::B(b.part, o_pt), mtl::Arg::B(b.qfull, o_qf), mtl::Arg::B(b.xqh, o_qch), mtl::Arg::V(a)},
                  G_QH, sp.len, 256);
            }
            rot16(b.xqh, G_QOUT);
            gemm(b.xqh, b.Wout, b.bo, nT, N, G_QOUT);
            ++qi;
        }
        // ---- Shared MoE over ALL nT concatenated tokens from ALL segments!
        hc_read(bl + "hc_ffn", true);
        const gguf::Tensor &eg = T(bl + "ffn_gate_exps.weight"), &eu = T(bl + "ffn_up_exps.weight"), &ed = T(bl + "ffn_down_exps.weight");
        dq(T(bl + "ffn_gate_inp.weight"), b.Wr);
        dq(T(bl + "ffn_gate_inp_shexp.weight"), b.Wsg);
        dq(T(bl + "ffn_gate_shexp.weight"), b.Wshg);
        dq(T(bl + "ffn_up_shexp.weight"), b.Wshu);
        dq(T(bl + "ffn_down_shexp.weight"), b.Wshd);
        gemm(b.mixh, b.Wr, b.logits, nT, nexp_, N);
        const uint32_t nt = (uint32_t) nT;
        D(P_(b.lib, "route_topk"), {mtl::Arg::B(b.logits), mtl::Arg::B(b.ids), mtl::Arg::B(b.wts), mtl::Arg::V(nt), mtl::Arg::V((uint32_t) nexp_)}, (nT + 7) / 8, 1, 256);
        const int nent = nT * TOPK, nblk = (nent + 1023) / 1024;
        static const bool pc_v6m3_on = !(std::getenv("STRATA_METAL_PG_V6") && std::string(std::getenv("STRATA_METAL_PG_V6")) == "0");
        const bool use_v6m3 = pc_v6m3_on && !b.v3e && !b.v6tg && (N % 64 == 0) && (NFF % 64 == 0) &&
                              gu6_m3_ok(eg.type) && dn6_m3_ok(ed.type);
        const MoeTile gu2 = gu2_tile(eg.type), dn2 = dn2_tile(ed.type);
        PcMmPlanArgs pa{(uint32_t) nent, TOPK, (uint32_t) nexp_, (uint32_t) (use_v6m3 ? 4 : (b.v6 ? b.ms : b.tm)), (uint32_t) nblk,
                        (uint32_t) (b.v7gu ? moe_grid_x(NFF, b.v7gu) : b.v3e ? moe_grid_x(NFF, b.gu3[1], b.gu3[3]) : moe_grid_x(NFF, use_v6m3 ? 32 : (b.v6tg ? b.gu3[1] : gu2.tn))),
                        (uint32_t) (b.v7dn ? moe_grid_x(N, b.v7dn) : b.v3e ? moe_grid_x(N, b.dn3[1], b.dn3[3]) : moe_grid_x(N, use_v6m3 ? 64 : (b.v6tg ? b.dn3[1] : dn2.tn)))};
        const uint32_t nclr = (uint32_t) b.maxrows;
        D(P_(b.lib, "mm_clear"), {mtl::Arg::B(b.stok), mtl::Arg::V(nclr)}, (b.maxrows + 255) / 256, 1, 256);
        D(P_(b.lib, "mm_hist"), {mtl::Arg::B(b.ids), mtl::Arg::B(b.bcnt), mtl::Arg::V(pa)}, nblk, 1, 1024);
        D(P_(b.lib, (b.v6 || use_v6m3) ? "mm_scan6" : "mm_scan"), {mtl::Arg::B(b.bcnt), mtl::Arg::B(b.boff), mtl::Arg::B(b.eoff), mtl::Arg::B(b.tiles), mtl::Arg::B(b.meta),
                                mtl::Arg::V(pa)}, 1, 1, nexp_);
        D(P_(b.lib, "mm_place"), {mtl::Arg::B(b.ids), mtl::Arg::B(b.wts), mtl::Arg::B(b.boff), mtl::Arg::B(b.eoff), mtl::Arg::B(b.stok),
                                 mtl::Arg::B(b.sw), mtl::Arg::B(b.pos), mtl::Arg::V(pa)}, nblk, 1, 1024);
        PcMmArgs ma{eg.offset, eu.offset, ed.offset, 0, 0, (uint32_t) ref::row_bytes(eg.type, N), (uint32_t) ref::row_bytes(ed.type, NFF),
                    N, NFF};
        ma.gu_stride = (uint64_t) ma.gu_row * NFF;
        ma.d_stride = (uint64_t) ma.d_row * N;
        const size_t ebase = moe_rebase(ma.gate_off, ma.up_off, ma.down_off);
        const uint32_t ne = N;
        const bool hg = had_gu(l), hd = had_dn(l);
        if (hg) had_rows(ds, b.lib, "pc:", b.mixed, 0, b.mixr, 0, nT, N, hsx_.handle ? &hsx_ : nullptr, false);
        mtl::Dispatch g;
        g.p = P_(b.lib, "mm_gather");
        g.args = {mtl::Arg::B(hg ? b.mixr : b.mixed), mtl::Arg::B(b.stok), mtl::Arg::B(b.XS), mtl::Arg::V(ne)};
        g.tg[0] = 256;
        g.indirect = &b.meta;
        g.ind_off = 8 * 4;
        ds.push_back(g);
        auto tl3 = [](const int* t) { return std::to_string(t[0]) + "_" + std::to_string(t[1]) + "_" + std::to_string(t[2]) + "_" + std::to_string(t[3]); };
        mtl::Dispatch gu;
        if (b.v3e) {
            const std::string fn = b.v7gu ? "mm_gu7_" + std::to_string(eg.type) + "_" + std::to_string(b.ms) + "_" + std::to_string(b.v7gu)
                                 : b.v6 ? "mm_gu6_" + std::to_string(eg.type) + "_" + std::to_string(b.ms) + "_" + std::to_string(b.gu3[1]) + "_" +
                                              std::to_string(b.gu3[2]) + "_" + std::to_string(b.gu3[3])
                                        : "mm_gu3_" + std::to_string(eg.type) + "_" + tl3(b.gu3);
            gu.p = P_(b.lib, fn, mtl::Constants().b(7, true), fn + "#k4");
        } else if (b.v6tg) {
            const std::string fn = "mm_gu6_tg_" + std::to_string(eg.type) + "_" + std::to_string(b.ms) + "_" + std::to_string(b.gu3[1]) + "_" +
                                   std::to_string(b.gu3[2]) + "_" + std::to_string(b.gu3[3]);
            gu.p = P_(b.lib, fn);
        } else if (use_v6m3) {
            const std::string fn = "mm_gu6_m3_" + std::to_string(eg.type) + "_4_32_64_4";
            gu.p = P_(b.lib, fn, mtl::Constants().i(5, 0), fn + "#p0");
        } else {
            const std::string fn = "mm_gu2_" + std::to_string(eg.type) + gu2.name;
            gu.p = P_(b.lib, fn, mtl::Constants().i(5, 0), fn + "#p0");
        }
        gu.args = {mtl::Arg::B(W_, ebase), mtl::Arg::B(b.XS), mtl::Arg::B(b.HS), mtl::Arg::B(b.tiles), mtl::Arg::V(ma)};
        gu.tg[0] = b.v7gu ? 32 * b.ms : use_v6m3 ? 128 : (b.v3e || b.v6tg) ? 32 * b.gu3[3] : 64;
        gu.indirect = &b.meta;
        gu.ind_off = 2 * 4;
        ds.push_back(gu);
        if (hd) had_rows_ind(ds, b.lib, "pc:", b.HS, b.meta);
        mtl::Dispatch dn;
        if (b.v3e) {
            const std::string fn = b.v7dn ? "mm_down7_" + std::to_string(ed.type) + "_" + std::to_string(b.ms) + "_" + std::to_string(b.v7dn)
                                 : b.v6 ? "mm_down6_" + std::to_string(ed.type) + "_" + std::to_string(b.ms) + "_" + std::to_string(b.dn3[1]) + "_" +
                                              std::to_string(b.dn3[2]) + "_" + std::to_string(b.dn3[3])
                                        : "mm_down3_" + std::to_string(ed.type) + "_" + tl3(b.dn3);
            dn.p = P_(b.lib, fn, mtl::Constants().b(7, true), fn + "#k4");
        } else if (b.v6tg) {
            const std::string fn = "mm_down6_tg_" + std::to_string(ed.type) + "_" + std::to_string(b.ms) + "_" + std::to_string(b.dn3[1]) + "_" +
                                   std::to_string(b.dn3[2]) + "_" + std::to_string(b.dn3[3]);
            dn.p = P_(b.lib, fn);
        } else if (use_v6m3) {
            dn.p = P_(b.lib, "mm_down6_m3_" + std::to_string(ed.type) + "_4_64_64_4");
        } else {
            dn.p = P_(b.lib, "mm_down2_" + std::to_string(ed.type) + dn2.name);
        }
        dn.args = {mtl::Arg::B(W_, ebase), mtl::Arg::B(b.HS), mtl::Arg::B(b.YE), mtl::Arg::B(b.tiles), mtl::Arg::V(ma)};
        dn.tg[0] = b.v7dn ? 32 * b.ms : use_v6m3 ? 128 : (b.v3e || b.v6tg) ? 32 * b.dn3[3] : 64;
        dn.indirect = &b.meta;
        dn.ind_off = 5 * 4;
        ds.push_back(dn);
        gemm(b.mixh, b.Wshg, b.gsh, nT, NFF, N);
        gemm(b.mixh, b.Wshu, b.ush, nT, NFF, N);
        const uint32_t nh = (uint32_t) nT * NFF;
        D(P_(b.lib, "swiglu_h"), {mtl::Arg::B(b.gsh), mtl::Arg::B(b.ush), mtl::Arg::B(b.hh), mtl::Arg::V(nh)}, (nh + 255) / 256, 1, 256);
        rot16(b.hh, NFF);
        gemm(b.hh, b.Wshd, b.ys, nT, N, NFF);
        gemm(b.mixh, b.Wsg, b.sgv, nT, 1, N);
        if ((N & 3) == 0 && TOPK <= 16) {
            const uint32_t ca[4] = {(uint32_t) nT, N, TOPK, 0};
            D(P_(b.lib, "mm_combine_moe_out"),
              {mtl::Arg::B(b.YE), mtl::Arg::B(b.pos), mtl::Arg::B(b.sw), mtl::Arg::B(b.ys), mtl::Arg::B(b.sgv),
               mtl::Arg::B(b.bo), mtl::Arg::V(ca)},
              ((N >> 2) + 255) / 256, (uint32_t) nT, 256);
        } else {
            const uint32_t ca[4] = {(uint32_t) nT, N, TOPK, 0};
            D(P_(b.lib, "mm_combine"), {mtl::Arg::B(b.YE), mtl::Arg::B(b.pos), mtl::Arg::B(b.sw), mtl::Arg::B(b.yr), mtl::Arg::V(ca)},
              (nT * N + 255) / 256, 1, 256);
            const uint32_t oa[2] = {(uint32_t) nT, N};
            D(P_(b.lib, "moe_out"), {mtl::Arg::B(b.yr), mtl::Arg::B(b.ys), mtl::Arg::B(b.sgv), mtl::Arg::B(b.bo), mtl::Arg::V(oa)},
              (nT * N + 255) / 256, 1, 256);
        }
#if defined(STRATA_Q4_LITE)
        if (strata::kernels::cvec().covers(l)) {
            cvec_dispatch(ds, lib_, "", l, b.R, b.bo, b.inj[cur_inj], nT, true);
            pc_r_live = true;
        }
#endif
        if (l == 0 && ple_on_) {
            GrArgs a{N, HC, LR, (uint32_t) nT, 1u, eps_};
            D(P_(b.lib, "gr_norm"), {mtl::Arg::B(b.R), mtl::Arg::B(b.bo), mtl::Arg::B(b.inj[cur_inj]),
                                    mtl::Arg::B(W_, T("blk.1.hc_attn_norm.weight").offset), mtl::Arg::B(b.xn), mtl::Arg::V(a)},
              HC, nT, 256);
            act16(b.pemb, b.pembh, (size_t) nT * N);
            dq(T("blk.1.ple_key.weight"), b.Wpk);
            dq(T("blk.1.ple_value.weight"), b.Wpv);
            gemm(b.pembh, b.Wpk, b.pkey, nT, G_HCD, N);
            gemm(b.pembh, b.Wpv, b.pval, nT, N, N);
            struct PleArgs { uint32_t n_embd, hc; float eps; } pa2{N, HC, strata::kernels::NG_RMS_EPS};
            auto off = [&](const char* n) { return T(n).offset; };
            D(P(lple_, "ple_gnorm", {}, "ple_gnorm"), {mtl::Arg::B(b.pkey), mtl::Arg::B(W_, off("blk.1.ple_norm_key.weight")),
                                                       mtl::Arg::B(b.keyn), mtl::Arg::V(pa2)}, HC, nT, 256);
            D(P(lple_, "ple_gnorm", {}, "ple_gnorm"), {mtl::Arg::B(b.R), mtl::Arg::B(W_, off("blk.1.ple_norm_query.weight")),
                                                       mtl::Arg::B(b.qn), mtl::Arg::V(pa2)}, HC, nT, 256);
            D(P(lple_, "ple_gate_norm", {}, "ple_gate_norm"),
              {mtl::Arg::B(b.keyn), mtl::Arg::B(b.qn), mtl::Arg::B(b.pval), mtl::Arg::B(W_, off("blk.1.ple_norm_conv.weight")),
               mtl::Arg::B(b.gated), mtl::Arg::B(b.normW), mtl::Arg::V(pa2)}, HC, nT, 256);
            for (const auto& sp : spans) {
                const size_t o_hc = (size_t) sp.off * G_HCD * 4;
                D(P(lple_, "ple_conv_add", {}, "ple_conv_add"),
                  {mtl::Arg::B(ple_of(sp.set)), mtl::Arg::B(b.normW, o_hc), kw_arg(), mtl::Arg::B(b.gated, o_hc),
                   mtl::Arg::B(b.R, o_hc), mtl::Arg::V(pa2)}, HC * N / 256, sp.len, 256);
            }
        }
    }
    {
#if defined(STRATA_Q4_LITE)
        GrArgs a{N, HC, LR, (uint32_t) nT, pc_r_live ? 0u : 1u, eps_};
#else
        GrArgs a{N, HC, LR, (uint32_t) nT, 1u, eps_};
#endif
        D(P_(b.lib, "gr_norm"), {mtl::Arg::B(b.R), mtl::Arg::B(b.bo), mtl::Arg::B(b.inj[cur_inj]),
                                mtl::Arg::B(W_, T("output_hc_norm.weight").offset), mtl::Arg::B(b.xn), mtl::Arg::V(a)}, HC, nT, 256);
    }

    const double g = cx_->run(ds);
    b.gpu_ms += 1000.0 * g;

    for (const auto& sp : spans) {
        if (sp.set == 0) hp_ = 1 - hp_;
        else sets_[(size_t) sp.set]->hp = 1 - sets_[(size_t) sp.set]->hp;
        if (ple_on_) {
            using namespace strata::kernels;
            const float* nw = b.normW.as<float>() + (size_t) sp.off * NG_HC_DIM;
            float* hist = (sp.set == 0 ? pleHist_ : sets_[(size_t) sp.set]->pleHist).as<float>();
            for (int c = 0; c < NG_HC_DIM; ++c) {
                float* col = hist + (size_t) c * NG_HIST;
                float tmp[NG_HIST * 2];
                int k = 0;
                const int keep_old = std::max(0, NG_HIST - sp.len);
                for (int r = NG_HIST - keep_old; r < NG_HIST; ++r) tmp[k++] = col[r];
                for (int t = std::max(0, sp.len - NG_HIST); t < sp.len; ++t) tmp[k++] = nw[(size_t) t * NG_HC_DIM + c];
                for (int r = 0; r < NG_HIST; ++r) col[r] = tmp[r];
            }
        }
        for (int t = 0; t < sp.len; ++t) {
            sp.ss->ple_prev[0] = sp.ss->ple_prev[1];
            sp.ss->ple_prev[1] = (int32_t) sp.tokens[t];
        }
    }
    last_T_ = 0;
    last_head_T_ = 0;
    lm_valid_ = false;
    lm_rows_ = 0;
    head_rows_ = 0;
    return true;
}

bool Window::prompt_multi(const std::vector<MultiSeg>& segs, std::string& err) {
    static const int C = [&] {
        const char* e = std::getenv("STRATA_METAL_PROMPT_CHUNK");
        if (e) return std::max(64, std::min(8192, std::atoi(e)));
        const uint64_t phys = metal_phys_bytes();
        if (phys <= (24ull << 30)) return 1024;
        return (kqp_metal_on_ && m5_layout() && phys >= (64ull << 30)) ? 1024 : 2048;
    }();
    int64_t total = 0;
    for (const auto& sg : segs) total += sg.n;
    if (total <= 0) return true;
    if (!pc_setup((int) std::min<int64_t>(C, std::max<int64_t>(total, 64)))) {
        err = "metal prompt_multi: setup failed";
        return false;
    }
    const double t0 = now_ms();
    pb_.gpu_ms = pb_.host_ms = 0;
    // Pack segments into chunks of up to C tokens (splitting any single segment > C cleanly).
    std::vector<MultiSeg> cur;
    int cur_n = 0;
    auto flush = [&]() -> bool {
        if (cur.empty()) return true;
        const bool ok = pc_chunk_multi(cur, cur_n, err);
        cur.clear();
        cur_n = 0;
        return ok;
    };
    for (const auto& sg : segs) {
        for (int64_t off = 0; off < sg.n; ) {
            const int take = (int) std::min<int64_t>(sg.n - off, (int64_t) (C - cur_n));
            if (take <= 0) {
                if (!flush()) return false;
                continue;
            }
            MultiSeg piece = sg;
            piece.tokens = sg.tokens + off;
            piece.n = take;
            piece.pos0 = sg.pos0 + off;
            cur.push_back(piece);
            cur_n += take;
            off += take;
            if (cur_n >= C && !flush()) return false;
        }
    }
    if (!flush()) return false;
    if (std::getenv("STRATA_METAL_TRACE") || std::getenv("STRATA_METAL_PROFILE"))
        std::fprintf(stderr, "strata metal: prompt_multi %zu prompts (%lld tokens) in %.1f ms (GPU %.1f ms, host %.1f ms) -> %.1f tok/s\n",
                     segs.size(), (long long) total, now_ms() - t0, pb_.gpu_ms, pb_.host_ms, 1000.0 * (double) total / (now_ms() - t0));
    return true;
}
