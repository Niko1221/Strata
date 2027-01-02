// src/core/dflash2_parity.cpp - the engine's DFlash2 drafter against the torch port, on a synthetic case (GPU, no model).
//
//     dflash2_parity <pack> <case.bin> [rounds]
//
// case.bin comes from tools/dflash2/mk_parity_case.py: n_ctx random tap rows, an anchor, a random Q8_0 head over a draft-vocabulary subset, the
// target embedding rows of the anchor and the mask token, and the torch answer (tokens, probabilities, the 8 final normalized rows).  The engine's
// drafter reads the same pack (Q8_0 weights, Q8_1 activations), so the rows agree to quantization noise, not bitwise: the test checks the rows'
// cosine similarity, the walk's tokens and the time of a round.
#include "strata/core/dflash2.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>
#include <string>
#include <vector>

using strata::core::Dflash2Drafter;

static int run_batch_slots_test(const char* pack_path, int rounds) {
    std::string err;
    Dflash2Drafter parent;
    if (!parent.load(pack_path, 0, err)) { std::fprintf(stderr, "load: %s\n", err.c_str()); return 1; }
    const int N = parent.n_embd();
    const int n_taps = parent.n_taps();
    const int tap_n = n_taps * N;
    const int vp = 4096;  // Q4_0 synthetic draft head (multiple of 16)
    const size_t q4_row_bytes = (size_t) (N / 32) * 18u;

    std::mt19937 rng(20261216);
    std::uniform_real_distribution<float> dist(-0.25f, 0.25f);
    std::vector<float> h_emb((size_t) 2 * N);
    for (float& x : h_emb) x = dist(rng);
    std::vector<int32_t> dvocab(vp);
    for (int i = 0; i < vp; ++i) dvocab[i] = 100 + i;
    std::vector<uint8_t> h_head((size_t) vp * q4_row_bytes);
    for (size_t r = 0; r < (size_t) vp; ++r) {
        for (int b = 0; b < N / 32; ++b) {
            uint8_t* blk = h_head.data() + r * q4_row_bytes + (size_t) b * 18u;
            uint16_t d16 = 0x2c00u; // fp16 0.0625
            std::memcpy(blk, &d16, 2);
            for (int k = 0; k < 16; ++k) blk[2 + k] = (uint8_t) (rng() & 0xffu);
        }
    }
    float* d_emb = nullptr;
    uint8_t* d_head = nullptr;
    cudaMalloc((void**) &d_emb, h_emb.size() * sizeof(float));
    cudaMalloc((void**) &d_head, h_head.size());
    cudaMemcpy(d_emb, h_emb.data(), h_emb.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_head, h_head.data(), h_head.size(), cudaMemcpyHostToDevice);

    auto embed = [=](const int32_t*, int n, float* out, cudaStream_t cs) {
        for (int i = 0; i < n; ++i) {
            const float* src = d_emb + ((i % 8) == 0 ? 0 : N);
            cudaMemcpyAsync(out + (size_t) i * N, src, (size_t) N * sizeof(float), cudaMemcpyDeviceToDevice, cs);
        }
    };
    if (!parent.bind_raw(embed, d_head, 2 /* Q4_0 */, vp, dvocab, err)) {
        std::fprintf(stderr, "bind_raw: %s\n", err.c_str());
        return 1;
    }

    constexpr int kS = 8;
    constexpr int kPre = 24;
    std::vector<std::unique_ptr<Dflash2Drafter>> ref_slots(kS), bat_slots(kS);
    std::vector<float*> d_pre(kS, nullptr), d_step(kS, nullptr);
    const int step_n[kS] = {1, 2, 3, 4, 1, 2, 3, 4};
    const int32_t anchors[kS] = {101, 202, 303, 404, 505, 606, 707, 808};

    for (int s = 0; s < kS; ++s) {
        ref_slots[s] = std::make_unique<Dflash2Drafter>();
        bat_slots[s] = std::make_unique<Dflash2Drafter>();
        if (!ref_slots[s]->clone_alloc(parent, err) || !ref_slots[s]->clone_bind(parent, err) ||
            !bat_slots[s]->clone_alloc(parent, err) || !bat_slots[s]->clone_bind(parent, err)) {
            std::fprintf(stderr, "clone slot %d: %s\n", s, err.c_str());
            return 1;
        }
        std::vector<float> pre_taps((size_t) kPre * tap_n);
        for (float& x : pre_taps) x = dist(rng);
        std::vector<float> st_taps((size_t) step_n[s] * tap_n);
        for (float& x : st_taps) x = dist(rng);
        cudaMalloc((void**) &d_pre[s], pre_taps.size() * sizeof(float));
        cudaMalloc((void**) &d_step[s], st_taps.size() * sizeof(float));
        cudaMemcpy(d_pre[s], pre_taps.data(), pre_taps.size() * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_step[s], st_taps.data(), st_taps.size() * sizeof(float), cudaMemcpyHostToDevice);
        if (!ref_slots[s]->context(d_pre[s], kPre, 0, err) || !bat_slots[s]->context(d_pre[s], kPre, 0, err)) {
            std::fprintf(stderr, "pre context slot %d: %s\n", s, err.c_str());
            return 1;
        }
        // Copy step taps into each ref slot's landing buffer so graph capture matches serve.cpp
        cudaMemcpy(ref_slots[s]->landing(), d_step[s], st_taps.size() * sizeof(float), cudaMemcpyDeviceToDevice);
        if (!ref_slots[s]->prepare(ref_slots[s]->landing(), err)) {
            std::fprintf(stderr, "prepare ref slot %d: %s\n", s, err.c_str());
            return 1;
        }
    }

    int failures = 0;
    for (int nd : {3, 7}) {
        for (int s = 0; s < kS; ++s) ref_slots[s]->set_max_drafts(nd);
        for (int S : {2, 4, 8}) {
            std::array<std::array<int32_t, 7>, kS> ref_tok{}, bat_tok{};
            std::array<std::array<float, 7>, kS> ref_pr{}, bat_pr{};
            for (int s = 0; s < S; ++s) {
                if (!ref_slots[s]->draft(ref_slots[s]->landing(), step_n[s], kPre, anchors[s],
                                         ref_tok[s].data(), ref_pr[s].data(), err)) {
                    std::fprintf(stderr, "ref draft s=%d: %s\n", s, err.c_str());
                    return 1;
                }
            }
            std::vector<Dflash2Drafter::BatchSlotItem> items((size_t) S);
            for (int s = 0; s < S; ++s) {
                items[s].slot = bat_slots[s].get();
                items[s].taps_dev = d_step[s];
                items[s].n_new = step_n[s];
                items[s].pos0 = kPre;
                items[s].anchor = anchors[s];
                items[s].out_drafts = bat_tok[s].data();
                items[s].out_probs = bat_pr[s].data();
            }
            if (!parent.draft_slots(items.data(), S, nd, err)) {
                std::fprintf(stderr, "draft_slots S=%d nd=%d: %s\n", S, nd, err.c_str());
                return 1;
            }
            int tok_eq = 0, tok_tot = S * nd;
            float max_dp = 0.0f;
            for (int s = 0; s < S; ++s) {
                for (int j = 0; j < nd; ++j) {
                    if (ref_tok[s][j] == bat_tok[s][j]) ++tok_eq;
                    max_dp = std::max(max_dp, std::fabs(ref_pr[s][j] - bat_pr[s][j]));
                }
            }
            // Timing comparison at S slots, nd drafts
            cudaDeviceSynchronize();
            const auto t0 = std::chrono::steady_clock::now();
            for (int r = 0; r < rounds; ++r) {
                for (int s = 0; s < S; ++s)
                    if (!ref_slots[s]->draft_launch(ref_slots[s]->landing(), step_n[s], kPre, anchors[s], err)) return 1;
                for (int s = 0; s < S; ++s)
                    if (!ref_slots[s]->draft_finish(ref_tok[s].data(), ref_pr[s].data(), err)) return 1;
            }
            const double serial_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / rounds;
            cudaDeviceSynchronize();
            const auto t1 = std::chrono::steady_clock::now();
            for (int r = 0; r < rounds; ++r) {
                if (!parent.draft_slots(items.data(), S, nd, err)) return 1;
            }
            const double batched_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count() / rounds;
            std::printf("batch_slots S=%d nd=%d: tok_eq=%d/%d max_dprob=%.5f | serial=%.3f ms  batched=%.3f ms  speedup=%.2fx\n",
                        S, nd, tok_eq, tok_tot, max_dp, serial_ms, batched_ms, serial_ms / std::max(batched_ms, 1e-6));
            if (tok_eq < tok_tot - 1 || max_dp > 0.05f) {
                std::printf("  WARNING/FAIL mismatch (expected high agreement; printing first diffs):\n");
                for (int s = 0; s < S; ++s)
                    for (int j = 0; j < nd; ++j)
                        if (ref_tok[s][j] != bat_tok[s][j])
                            std::printf("    s=%d j=%d ref=%d(%.4f) bat=%d(%.4f)\n", s, j, ref_tok[s][j], ref_pr[s][j], bat_tok[s][j], bat_pr[s][j]);
                if (tok_eq < (tok_tot * 3) / 4) ++failures;
            }
        }
    }
    for (int s = 0; s < kS; ++s) { cudaFree(d_pre[s]); cudaFree(d_step[s]); }
    cudaFree(d_emb);
    cudaFree(d_head);
    std::printf(failures ? "dflash2_parity --batch-slots: FAIL (%d)\n" : "dflash2_parity --batch-slots: PASS\n", failures);
    return failures ? 1 : 0;
}

int main(int argc, char** argv) {
    if (argc >= 3 && std::string(argv[1]) == "--batch-slots") {
        return run_batch_slots_test(argv[2], argc > 3 ? std::atoi(argv[3]) : 20);
    }
    if (argc < 3) { std::fprintf(stderr, "usage: dflash2_parity <pack> <case.bin> [rounds] | --batch-slots <pack> [rounds]\n"); return 2; }
    const int rounds = argc > 3 ? std::atoi(argv[3]) : 20;
    std::FILE* f = std::fopen(argv[2], "rb");
    if (!f) { std::fprintf(stderr, "cannot open %s\n", argv[2]); return 2; }
    int32_t hdr[4];
    if (std::fread(hdr, 4, 4, f) != 4) return 2;
    const int n_ctx = hdr[0], anchor = hdr[1], vp = hdr[2];
    const int H = 2560, tapn = 5 * H;
    std::vector<float> taps((size_t) n_ctx * tapn), emb(2 * H), fn_ref(8 * H);
    std::vector<int32_t> dvocab(vp), tok_ref(7);
    std::vector<float> prob_ref(7);
    const size_t row_bytes = (size_t) (H / 32) * 34;
    std::vector<uint8_t> head((size_t) vp * row_bytes);
    bool ok = std::fread(taps.data(), 4, taps.size(), f) == taps.size() && std::fread(emb.data(), 4, emb.size(), f) == emb.size() &&
              std::fread(dvocab.data(), 4, dvocab.size(), f) == dvocab.size() && std::fread(head.data(), 1, head.size(), f) == head.size() &&
              std::fread(tok_ref.data(), 4, 7, f) == 7 && std::fread(prob_ref.data(), 4, 7, f) == 7 && std::fread(fn_ref.data(), 4, fn_ref.size(), f) == fn_ref.size();
    std::fclose(f);
    if (!ok) { std::fprintf(stderr, "case file is cut short\n"); return 2; }

    std::string err;
    Dflash2Drafter d;
    if (!d.load(argv[1], 0, err)) { std::fprintf(stderr, "load: %s\n", err.c_str()); return 1; }
    float *d_taps = nullptr, *d_emb = nullptr;
    uint8_t* d_head = nullptr;
    cudaMalloc((void**) &d_taps, taps.size() * 4);
    cudaMalloc((void**) &d_emb, emb.size() * 4);
    cudaMalloc((void**) &d_head, head.size());
    cudaMemcpy(d_taps, taps.data(), taps.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_emb, emb.data(), emb.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_head, head.data(), head.size(), cudaMemcpyHostToDevice);
    auto embed = [&](const int32_t*, int n, float* out, cudaStream_t cs) {
        cudaMemcpyAsync(out, d_emb, (size_t) H * 4, cudaMemcpyDeviceToDevice, cs);
        for (int i = 1; i < n; ++i) cudaMemcpyAsync(out + (size_t) i * H, d_emb + H, (size_t) H * 4, cudaMemcpyDeviceToDevice, cs);
    };
    if (!d.bind_raw(embed, d_head, 8, vp, dvocab, err)) { std::fprintf(stderr, "bind: %s\n", err.c_str()); return 1; }
    std::printf("drafter VRAM %.0f MiB\n", (double) d.vram_bytes() / 1048576.0);

    // the context but the last row, then one draft round that adds the last row
    if (!d.context(d_taps, n_ctx - 1, 0, err)) { std::fprintf(stderr, "context: %s\n", err.c_str()); return 1; }
    int32_t drafts[7];
    float probs[7];
    const float* last = d_taps + (size_t) (n_ctx - 1) * tapn;
    if (!d.draft(last, 1, n_ctx - 1, anchor, drafts, probs, err)) { std::fprintf(stderr, "draft: %s\n", err.c_str()); return 1; }
    std::vector<float> rows;
    d.debug_rows(rows, err);
    int bad = 0;
    double min_cos = 1.0;
    for (int r = 0; r < 8; ++r) {
        double dot = 0, na = 0, nb = 0;
        for (int c = 0; c < H; ++c) {
            const double a = rows[(size_t) r * H + c], b = fn_ref[(size_t) r * H + c];
            dot += a * b; na += a * a; nb += b * b;
        }
        const double cs = dot / std::sqrt(na * nb + 1e-30);
        min_cos = std::min(min_cos, cs);
        std::printf("row %d: cos %.5f  norm ratio %.4f\n", r, cs, std::sqrt(na / (nb + 1e-30)));
    }
    int same = 0;
    for (int i = 0; i < 7; ++i) {
        same += drafts[i] == tok_ref[i];
        std::printf("draft %d: engine %d (p %.3f)  torch %d (p %.3f)\n", i, drafts[i], probs[i], tok_ref[i], prob_ref[i]);
    }
    if (min_cos < 0.98) { std::printf("FAIL: a final row's cosine similarity %.4f is below 0.98\n", min_cos); ++bad; }
    // timing: the same round again (the graph replays; the ring rewrites the same slot)
    cudaDeviceSynchronize();
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < rounds; ++i)
        if (!d.draft(last, 1, n_ctx - 1, anchor, drafts, probs, err)) { std::fprintf(stderr, "draft: %s\n", err.c_str()); return 1; }
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / rounds;
    std::printf("tokens equal %d of 7; %.3f ms per round (1 context row + the block), GPU %.3f ms\n", same, ms, d.rounds > 0 ? d.ms_gpu / (double) d.rounds : 0.0);
    std::printf(bad ? "dflash2_parity: FAIL\n" : "dflash2_parity: ok\n");
    return bad ? 1 : 0;
}
