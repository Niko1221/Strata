// ling32_metal_vision_gpu.hpp - the picture encoder of the Ling-3.2-Air Vision shard on the Metal GPU (kernels: ling32_vision.metal).
//
// The weights (BF16 in the file) are widened to fp16 once, on the first picture, and stay resident (about 0.83 GiB); the activations of a picture are allocated for the call and freed after it.
// Activations are fp32 between the blocks; every matrix product splits its activation operand in two fp16 numbers (hi, lo) and runs on the matrix unit (see the kernel file).
// The CPU encoder (ling32_vision.cpp) stays the reference and the fallback: VisionRun uses it when this one cannot run.
#pragma once

#include "mtl_rt.h"
#include "strata/ling32/ling32_vision.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <thread>
#include <vector>

namespace l32m_vis {

class VisionGpu {
public:
    VisionGpu(mtl::Context& cx, const std::string& file, const std::string& kernel_dir) : cx_(cx), file_(file), kdir_(kernel_dir) {}
    ~VisionGpu() { unload(); }
    bool loaded() const { return loaded_; }
    void set_prof(bool v) { prof_ = v; }
    double last_gpu_ms() const { return last_gpu_ms_; }
    double last_host_ms() const { return last_host_ms_; }

    // out = [tokens, out_dim] fp32.  ck (optional, debug): embed (after the patch embedding), blk0, blk13, blk26 (residual stream after those blocks), merged (the merger's layer norm output).
    bool encode(const strata::ling32::PreparedImage& img, std::vector<float>& out, std::string& err, strata::ling32::VisionCheckpoints* ck = nullptr) {
        using namespace strata::ling32;
        if (!ensure_loaded(err)) return false;
        const auto th0 = std::chrono::steady_clock::now();
        const VisionCfg& c = cfg_;
        const int S = img.gh * img.gw, D = c.hidden, H = c.heads, hd = c.head_dim(), F = c.ffn, PV = c.patch_vals(), gh = img.gh, gw = img.gw, M2 = c.merge;
        if (img.pix.empty() || gh % M2 || gw % M2) { err = "vision: empty or misaligned picture"; return false; }
        if (D != 1152 || H != 16 || hd != 72 || F != 4304 || PV != 1536 || c.out_dim != 2560) { err = "vision (Metal): the kernels are made for the Ling-3.2-Air tower (1152 / 16 x 72 / 4304)"; return false; }
        constexpr int QB = 256, HDP = 80, FP = 4352;
        const int Sp = (S + QB - 1) / QB * QB, T = S / (M2 * M2), Tp = (T + 63) / 64 * 64, nqb = (S + QB - 1) / QB, OD = c.out_dim;
        // memory: refuse (the caller falls back to the CPU encoder) instead of letting an allocation end the process
        const double need = (double(Sp) * (D * 4.0 + 4.0 * D + 3.0 * D * 4 + 2.0 * PV * 2 + 2.0 * 2 * D + 2.0 * 2 * FP) + 2.0 * 2 * H * double(Sp) * HDP * 2 * 1.5 + 2.0 * H * QB * double(Sp) * (4 + 2 + 2) + double(Tp) * OD * 8.0);
        const double room = double(cx_.recommended_working_set()) - double(cx_.allocated());
        if (need > room * 0.9) { err = "vision (Metal): the picture needs about " + std::to_string(int(need / 1048576)) + " MiB of GPU memory, " + std::to_string(int(room / 1048576)) + " MiB are free"; return false; }

        auto A = [&](size_t bytes) { return cx_.alloc(bytes); };
        mtl::Buffer x = A(size_t(Sp) * D * 4), hH = A(size_t(Sp) * D * 2), hL = A(size_t(Sp) * D * 2), qkv = A(size_t(Sp) * 3 * D * 4);
        mtl::Buffer pixH = A(size_t(Sp) * PV * 2), pixL = A(size_t(Sp) * PV * 2);
        mtl::Buffer qh = A(size_t(H) * Sp * HDP * 2), ql = A(size_t(H) * Sp * HDP * 2), kh = A(size_t(H) * Sp * HDP * 2), kl = A(size_t(H) * Sp * HDP * 2), vh = A(size_t(H) * HDP * Sp * 2), vl = A(size_t(H) * HDP * Sp * 2);
        mtl::Buffer sc = A(size_t(H) * QB * Sp * 4), ph = A(size_t(H) * QB * Sp * 2), pl = A(size_t(H) * QB * Sp * 2), inv = A(size_t(H) * QB * 4);
        mtl::Buffer aH = A(size_t(Sp) * D * 2), aL = A(size_t(Sp) * D * 2), mH = A(size_t(Sp) * FP * 2), mL = A(size_t(Sp) * FP * 2);
        mtl::Buffer lpH = A(size_t(Tp) * OD * 2), lpL = A(size_t(Tp) * OD * 2), outb = A(size_t(Tp) * OD * 4);
        mtl::Buffer csb, snb, prb, pcb;
        mtl::Buffer ck_embed, ck_b0, ck_b13, ck_b26;
        auto release = [&] { for (mtl::Buffer* b : {&x, &hH, &hL, &qkv, &pixH, &pixL, &qh, &ql, &kh, &kl, &vh, &vl, &sc, &ph, &pl, &inv, &aH, &aL, &mH, &mL, &lpH, &lpL, &outb, &csb, &snb, &prb, &pcb, &ck_embed, &ck_b0, &ck_b13, &ck_b26}) if (b->handle) cx_.free(*b); };

        // ---- host side: patch pixels as halves, the position grid added to the residual stream, the rope tables and the patch -> (row, column) maps
        {
            _Float16* pxh = static_cast<_Float16*>(pixH.ptr);
            _Float16* pxl = static_cast<_Float16*>(pixL.ptr);
            const float* pix = img.pix.data();
            parallel_rows(S, [&](int r) {
                for (int i = 0; i < PV; ++i) {
                    const float v = pix[size_t(r) * PV + i];
                    const _Float16 h = static_cast<_Float16>(v);
                    pxh[size_t(r) * PV + i] = h;
                    pxl[size_t(r) * PV + i] = static_cast<_Float16>(v - static_cast<float>(h));
                }
            });
            const int side = c.pos_side;
            auto lin = [&](int i, int n, double& idx, int& fl, int& ce, double& d) {
                idx = n > 1 ? i * (static_cast<double>(side - 1) / (n - 1)) : 0.0;
                fl = static_cast<int>(idx);
                ce = std::min(fl + 1, side - 1);
                d = idx - fl;
            };
            float* xp = x.as<float>();
            const int nbr = gh / M2, nbc = gw / M2;
            parallel_rows(nbr * nbc, [&](int blk) {
                const int br = blk / nbc, bc = blk % nbc;
                for (int dy = 0; dy < M2; ++dy)
                    for (int dx = 0; dx < M2; ++dx) {
                        const int row = br * M2 + dy, col = bc * M2 + dx;
                        double hi, wi, dh, dw;
                        int hf, hc, wf, wc;
                        lin(row, gh, hi, hf, hc, dh);
                        lin(col, gw, wi, wf, wc, dw);
                        const float w11 = static_cast<float>(dh * dw), w10 = static_cast<float>(dh - dh * dw), w01 = static_cast<float>(dw - dh * dw), w00 = static_cast<float>(1 - dh - (dw - dh * dw));
                        const uint16_t* p00 = &pos_[(static_cast<size_t>(hf) * side + wf) * D];
                        const uint16_t* p01 = &pos_[(static_cast<size_t>(hf) * side + wc) * D];
                        const uint16_t* p10 = &pos_[(static_cast<size_t>(hc) * side + wf) * D];
                        const uint16_t* p11 = &pos_[(static_cast<size_t>(hc) * side + wc) * D];
                        float* o = xp + ((static_cast<size_t>(br) * nbc + bc) * M2 * M2 + static_cast<size_t>(dy) * M2 + dx) * D;
                        for (int i = 0; i < D; ++i) o[i] = bf16f(p00[i]) * w00 + bf16f(p01[i]) * w01 + bf16f(p10[i]) * w10 + bf16f(p11[i]) * w11;
                    }
            });
            const int half = hd / 2, nf = half / 2;
            const int np = std::max(gh, gw);
            csb = A(size_t(np) * nf * 4);
            snb = A(size_t(np) * nf * 4);
            prb = A(size_t(S) * 4);
            pcb = A(size_t(S) * 4);
            for (int p = 0; p < np; ++p)
                for (int f = 0; f < nf; ++f) {
                    const double iv = 1.0 / std::pow(10000.0, static_cast<double>(2 * f) / half);
                    csb.as<float>()[size_t(p) * nf + f] = static_cast<float>(std::cos(p * iv));
                    snb.as<float>()[size_t(p) * nf + f] = static_cast<float>(std::sin(p * iv));
                }
            for (int br = 0; br < gh / M2; ++br)
                for (int bc = 0; bc < gw / M2; ++bc)
                    for (int dy = 0; dy < M2; ++dy)
                        for (int dx = 0; dx < M2; ++dx) {
                            const size_t i = ((static_cast<size_t>(br) * (gw / M2) + bc) * M2 + dy) * M2 + dx;
                            prb.as<int>()[i] = br * M2 + dy;
                            pcb.as<int>()[i] = bc * M2 + dx;
                        }
        }
        if (ck) {
            ck_embed = A(size_t(S) * D * 4); ck_b0 = A(size_t(S) * D * 4); ck_b13 = A(size_t(S) * D * 4); ck_b26 = A(size_t(S) * D * 4);
        }

        // ---- the tape
        std::vector<mtl::Dispatch> tp;
        auto B = [](const mtl::Buffer& b, size_t off = 0) { return mtl::Arg::B(b, off); };
        auto I = [](int v) { return mtl::Arg::V<int>(v); };
        auto add = [&](const mtl::Pipeline& p, std::vector<mtl::Arg> args, uint32_t gx, uint32_t gy, uint32_t gz, uint32_t tgx) {
            mtl::Dispatch d;
            d.p = &p;
            d.args = std::move(args);
            d.grid[0] = gx; d.grid[1] = gy; d.grid[2] = gz;
            d.tg[0] = tgx;
            tp.push_back(std::move(d));
        };
        // C / residual / GELU outputs of X . W^T: mode 0 store, 1 add to Cf, 2 / 3 GELU into halves
        auto gemm = [&](int mode, const mtl::Buffer& xh, const mtl::Buffer& xl, const mtl::Buffer& W, const mtl::Buffer& bias, const mtl::Buffer& Cf, const mtl::Buffer& Oh, const mtl::Buffer& Ol, int K, int N, int M, int ldo) {
            add(P("vit_gemm_64_64_" + std::to_string(mode)), {B(xh), B(xl), B(W), B(bias), B(Cf), B(Oh), B(Ol), I(K), I(N), I(M), I(ldo)}, (N + 63) / 64, (M + 63) / 64, 1, 128);
        };
        const float eps = c.eps;
        auto ln = [&](const mtl::Buffer& w, const mtl::Buffer& b, int rows) { add(P("vit_ln"), {B(x), B(w), B(b), B(hH), B(hL), mtl::Arg::V<float>(eps)}, rows, 1, 1, 256); };
        auto copy = [&](const mtl::Buffer& dst) { add(P("vit_copy"), {B(x), B(dst), I(S * D)}, (S * D + 255) / 256, 1, 1, 256); };
        const mtl::Buffer dummy = hH;   // an output the mode ignores
        gemm(1, pixH, pixL, patch_w_, patch_b_, x, dummy, dummy, PV, D, S, D);   // x holds the position grid: x += pixels . W^T + b
        if (ck) copy(ck_embed);
        const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
        for (int il = 0; il < c.depth; ++il) {
            const Blk& b = blk_[size_t(il)];
            ln(b.n1w, b.n1b, S);
            gemm(0, hH, hL, b.qkv_w, b.qkv_b, qkv, dummy, dummy, D, 3 * D, S, 3 * D);
            add(P("vit_qkv_prep"), {B(qkv), B(csb), B(snb), B(prb), B(pcb), B(qh), B(ql), B(kh), B(kl), B(vh), B(vl), I(Sp)}, S, 1, 1, 128);
            for (int qb = 0; qb < nqb; ++qb) {
                const int q0 = qb * QB;
                add(P("vit_qk_64_64"), {B(qh), B(ql), B(kh), B(kl), B(sc), I(Sp), I(q0), I(QB)}, Sp / 64, QB / 64, H, 128);
                add(P("vit_softmax"), {B(sc), B(ph), B(pl), B(inv), I(Sp), I(S), I(QB), mtl::Arg::V<float>(scale)}, QB, H, 1, 256);
                add(P("vit_pv_64_80"), {B(ph), B(pl), B(vh), B(vl), B(inv), B(aH), B(aL), I(Sp), I(S), I(q0), I(QB)}, 1, QB / 64, H, 128);
            }
            gemm(1, aH, aL, b.proj_w, b.proj_b, x, dummy, dummy, D, D, S, D);
            ln(b.n2w, b.n2b, S);
            gemm(2, hH, hL, b.fc1_w, b.fc1_b, dummy, mH, mL, D, F, S, FP);
            gemm(1, mH, mL, b.fc2_w, b.fc2_b, x, dummy, dummy, FP, D, S, D);
            if (ck) { if (il == 0) copy(ck_b0); if (il == 13) copy(ck_b13); if (il == 26) copy(ck_b26); }
        }
        ln(merger_w_, merger_b_, S);
        gemm(3, hH, hL, lp0_w_, lp0_b_, dummy, lpH, lpL, 4 * D, OD, T, OD);   // [S, 1152] viewed as [T, 4608]
        gemm(0, lpH, lpL, lp2_w_, lp2_b_, outb, dummy, dummy, OD, OD, T, OD);
        last_host_ms_ = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - th0).count();

        last_gpu_ms_ = cx_.run_graph(tp) * 1000.0;
        if (prof_) {   // GPU time per kernel: the dispatches of one kernel alone (their inputs are whatever the buffers hold now; the times are what counts)
            std::map<std::string, std::vector<mtl::Dispatch>> by;
            for (const auto& d : tp) by[d.p->name].push_back(d);
            for (auto& kv : by) {
                double best = 1e9;
                for (int r = 0; r < 2; ++r) best = std::min(best, cx_.run_graph(kv.second));
                std::fprintf(stderr, "[vision prof] %-18s %5zu dispatches %8.1f ms\n", kv.first.c_str(), kv.second.size(), best * 1000.0);
            }
        }
        out.assign(outb.as<float>(), outb.as<float>() + size_t(T) * OD);
        if (ck) {
            ck->embed.assign(ck_embed.as<float>(), ck_embed.as<float>() + size_t(S) * D);
            ck->blk0.assign(ck_b0.as<float>(), ck_b0.as<float>() + size_t(S) * D);
            ck->blk13.assign(ck_b13.as<float>(), ck_b13.as<float>() + size_t(S) * D);
            ck->blk26.assign(ck_b26.as<float>(), ck_b26.as<float>() + size_t(S) * D);
            ck->merged.resize(size_t(S) * D);
            const _Float16* mh = static_cast<const _Float16*>(hH.ptr);
            const _Float16* ml = static_cast<const _Float16*>(hL.ptr);
            for (size_t i = 0; i < ck->merged.size(); ++i) ck->merged[i] = static_cast<float>(mh[i]) + static_cast<float>(ml[i]);
        }
        release();
        return true;
    }

    // the weights on the GPU and every pipeline made (a server does this before it says READY: the first picture then pays nothing for it)
    bool preload(std::string& err) {
        if (!ensure_loaded(err)) return false;
        for (const char* n : {"vit_ln", "vit_qkv_prep", "vit_qk_64_64", "vit_softmax", "vit_pv_64_80", "vit_copy", "vit_gemm_64_64_0", "vit_gemm_64_64_1", "vit_gemm_64_64_2", "vit_gemm_64_64_3"}) P(n);
        return true;
    }

    void unload() {
        if (!loaded_) return;
        for (Blk& b : blk_) for (mtl::Buffer* p : {&b.n1w, &b.n1b, &b.n2w, &b.n2b, &b.qkv_b, &b.proj_b, &b.fc1_b, &b.fc2_b, &b.qkv_w, &b.proj_w, &b.fc1_w, &b.fc2_w}) if (p->handle) cx_.free(*p);
        for (mtl::Buffer* p : {&patch_w_, &patch_b_, &merger_w_, &merger_b_, &lp0_w_, &lp0_b_, &lp2_w_, &lp2_b_}) if (p->handle) cx_.free(*p);
        blk_.clear();
        pos_.clear();
        loaded_ = false;
    }

private:
    struct Blk {
        mtl::Buffer n1w, n1b, n2w, n2b, qkv_b, proj_b, fc1_b, fc2_b;   // fp32 (fc1_b padded to 4352)
        mtl::Buffer qkv_w, proj_w, fc1_w, fc2_w;                        // fp16 [N][K]; fc1: N padded to 4352 rows, fc2: K padded to 4352 columns (zeros)
    };

    static float bf16f(uint16_t v) {
        const uint32_t u = static_cast<uint32_t>(v) << 16;
        float f;
        std::memcpy(&f, &u, 4);
        return f;
    }
    template <class F>
    static void parallel_rows(int n, F&& fn) {
        const int nt = static_cast<int>(std::max(1u, std::min(16u, std::thread::hardware_concurrency())));
        std::vector<std::thread> th;
        for (int t = 0; t < nt; ++t)
            th.emplace_back([&, t] { for (int i = t; i < n; i += nt) fn(i); });
        for (auto& x : th) x.join();
    }
    const mtl::Pipeline& P(const std::string& name) {
        auto it = pipes_.find(name);
        if (it == pipes_.end()) it = pipes_.emplace(name, cx_.pipeline(lib_, name)).first;
        return it->second;
    }
    // fp32 vector -> buffer
    mtl::Buffer fbuf(const std::vector<float>& v, size_t pad_to = 0) {
        mtl::Buffer b = cx_.alloc(std::max(v.size(), pad_to) * 4);
        std::memcpy(b.ptr, v.data(), v.size() * 4);
        return b;
    }
    // BF16 [rows][cols] -> fp16 buffer [rows_pad][cols_pad] (zero padding)
    mtl::Buffer wbuf(const std::vector<uint16_t>& w, int rows, int cols, int rows_pad, int cols_pad) {
        mtl::Buffer b = cx_.alloc(size_t(rows_pad) * cols_pad * 2);
        _Float16* d = static_cast<_Float16*>(b.ptr);
        parallel_rows(rows, [&](int r) {
            for (int k = 0; k < cols; ++k) d[size_t(r) * cols_pad + k] = static_cast<_Float16>(bf16f(w[size_t(r) * cols + k]));
        });
        return b;
    }
    bool ensure_loaded(std::string& err) {
        using namespace strata::ling32;
        if (loaded_) return true;
        const auto t0 = std::chrono::steady_clock::now();
        VisionWeights W;
        if (!W.load(file_, err)) return false;
        cfg_ = W.c;
        const VisionCfg& c = cfg_;
        if (c.hidden != 1152 || c.heads != 16 || c.ffn != 4304 || c.head_dim() != 72 || c.out_dim != 2560) { err = "vision (Metal): the kernels are made for the Ling-3.2-Air tower"; return false; }
        if (lib_ < 0) {
            cx_.kernel_dir = kdir_;
            cx_.ggml_common_path.clear();
            std::string prelude = "#define VIT_D " + std::to_string(c.hidden) + "\n#define VIT_H " + std::to_string(c.heads) + "\n#define VIT_HD " + std::to_string(c.head_dim()) +
                                        "\n#define VIT_HDP 80\n#define VIT_NF " + std::to_string(c.head_dim() / 4) + "\n";
            if (const char* t = std::getenv("L32_VIT_TERMS"))   // experiments: products per attention matmul, "QK PV" (2 or 3 each)
                prelude += std::string("#define VIT_QK_TERMS ") + t[0] + "\n#define VIT_PV_TERMS " + (t[0] && t[1] ? t[1] : '3') + "\n";
            std::string why;
            lib_ = cx_.compile_try({"ling32_vision.metal"}, prelude, false, &why);
            if (lib_ < 0) { err = "vision (Metal): the kernels do not compile: " + why; return false; }
        }
        const int D = c.hidden, F = c.ffn, FP = 4352;
        patch_w_ = wbuf(W.patch_w, D, c.patch_vals(), D, c.patch_vals());
        patch_b_ = fbuf(W.patch_b);
        merger_w_ = fbuf(W.merger_w);
        merger_b_ = fbuf(W.merger_b);
        lp0_w_ = wbuf(W.lp0_w, c.out_dim, c.merged_dim(), c.out_dim, c.merged_dim());
        lp0_b_ = fbuf(W.lp0_b);
        lp2_w_ = wbuf(W.lp2_w, c.out_dim, c.out_dim, c.out_dim, c.out_dim);
        lp2_b_ = fbuf(W.lp2_b);
        pos_ = W.pos;
        blk_.assign(size_t(c.depth), Blk{});
        for (int i = 0; i < c.depth; ++i) {
            const VisionBlock& s = W.blk[size_t(i)];
            Blk& b = blk_[size_t(i)];
            b.n1w = fbuf(s.n1w); b.n1b = fbuf(s.n1b); b.n2w = fbuf(s.n2w); b.n2b = fbuf(s.n2b);
            b.qkv_b = fbuf(s.qkv_b); b.proj_b = fbuf(s.proj_b); b.fc1_b = fbuf(s.fc1_b, FP); b.fc2_b = fbuf(s.fc2_b);
            b.qkv_w = wbuf(s.qkv_w, 3 * D, D, 3 * D, D);
            b.proj_w = wbuf(s.proj_w, D, D, D, D);
            b.fc1_w = wbuf(s.fc1_w, F, D, FP, D);
            b.fc2_w = wbuf(s.fc2_w, D, F, D, FP);
        }
        loaded_ = true;
        std::fprintf(stderr, "[vision] Metal encoder: weights on the GPU in %.2f s\n", std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
        return true;
    }

    mtl::Context& cx_;
    std::string file_, kdir_;
    int lib_ = -1;
    bool loaded_ = false, prof_ = false;
    double last_gpu_ms_ = 0, last_host_ms_ = 0;
    strata::ling32::VisionCfg cfg_;
    std::map<std::string, mtl::Pipeline> pipes_;
    std::vector<Blk> blk_;
    std::vector<uint16_t> pos_;
    mtl::Buffer patch_w_, patch_b_, merger_w_, merger_b_, lp0_w_, lp0_b_, lp2_w_, lp2_b_;
};

}  // namespace l32m_vis
