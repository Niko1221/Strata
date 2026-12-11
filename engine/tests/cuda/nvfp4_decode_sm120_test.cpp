// tests/cuda/nvfp4_decode_sm120_test.cpp - Parity & benchmark for Blackwell sm_120a hardware NVFP4 grouped decode.
//
// MIT License
// Copyright (c) 2026 Niko1221 and the Strata contributors
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/nvfp4_decode_sm120.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
#include <cuda_fp16.h>

namespace {

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

void run_case(int n_groups, int entries_per_group, bool bench) {
    using namespace strata::kernels;
    constexpr int kN = 2560;
    constexpr int kFF = 640;
    constexpr int kTypeNVFP4 = 40;
    const NativeExpertLayout L = native_expert_layout(kTypeNVFP4, kTypeNVFP4, kN, kFF);
    const int total_entries = n_groups * entries_per_group;
    const int n_tok = std::max(1, entries_per_group);

    std::mt19937 rng(42 + n_groups * 7 + entries_per_group);
    std::uniform_int_distribution<int> byte_dist(0, 255);
    std::uniform_int_distribution<int> sc_dist(16, 80); // valid non-NaN UE4M3 scales
    std::uniform_real_distribution<float> fdist(-1.0f, 1.0f);

    std::vector<uint8_t> h_blobs((size_t) n_groups * L.bytes);
    for (int g = 0; g < n_groups; ++g) {
        uint8_t* bp = h_blobs.data() + (size_t) g * L.bytes;
        const size_t nblk = L.tail_off / 36;
        for (size_t b = 0; b < nblk; ++b) {
            for (int i = 0; i < 4; ++i) bp[b * 36 + i] = (uint8_t) sc_dist(rng);
            for (int i = 4; i < 36; ++i) bp[b * 36 + i] = (uint8_t) byte_dist(rng);
        }
        float* tail = reinterpret_cast<float*>(bp + L.tail_off);
        tail[0] = 0.015f;
        tail[1] = 0.018f;
        tail[2] = (1 + g % 4) * 0.00005f;
        tail[3] = 0.0f;
    }

    std::vector<float> h_x((size_t) n_tok * kN);
    for (float& v : h_x) v = fdist(rng);

    std::vector<int32_t> h_grp_start(n_groups + 1);
    std::vector<int32_t> h_ent_dst(total_entries);
    std::vector<int32_t> h_ent_tok(total_entries);
    for (int g = 0; g < n_groups; ++g) {
        h_grp_start[g] = g * entries_per_group;
        for (int j = 0; j < entries_per_group; ++j) {
            const int idx = g * entries_per_group + j;
            h_ent_dst[idx] = idx;
            h_ent_tok[idx] = j % n_tok;
        }
    }
    h_grp_start[n_groups] = total_entries;

    uint8_t* d_blobs = nullptr;
    unsigned long long* d_grp_ptr = nullptr;
    int32_t *d_grp_start = nullptr, *d_n_groups = nullptr, *d_ent_dst = nullptr, *d_ent_tok = nullptr;
    float *d_x = nullptr, *d_out_ref = nullptr, *d_out_new = nullptr;
    void *d_xq = nullptr, *d_scratch = nullptr;

    ck(cudaMalloc(&d_blobs, h_blobs.size()), "malloc blobs");
    ck(cudaMemcpy(d_blobs, h_blobs.data(), h_blobs.size(), cudaMemcpyHostToDevice), "h2d blobs");

    std::vector<unsigned long long> h_grp_ptr(n_groups);
    for (int g = 0; g < n_groups; ++g) h_grp_ptr[g] = (unsigned long long) (d_blobs + (size_t) g * L.bytes);

    ck(cudaMalloc(&d_grp_ptr, (size_t) n_groups * sizeof(unsigned long long)), "malloc ptr");
    ck(cudaMalloc(&d_grp_start, (size_t) (n_groups + 1) * sizeof(int32_t)), "malloc start");
    ck(cudaMalloc(&d_n_groups, sizeof(int32_t)), "malloc ng");
    ck(cudaMalloc(&d_ent_dst, (size_t) total_entries * sizeof(int32_t)), "malloc dst");
    ck(cudaMalloc(&d_ent_tok, (size_t) total_entries * sizeof(int32_t)), "malloc tok");
    ck(cudaMalloc(&d_x, h_x.size() * sizeof(float)), "malloc x");
    ck(cudaMalloc(&d_xq, (size_t) n_tok * (kN / 32) * 36), "malloc xq");
    const size_t fa = ((size_t) total_entries * kFF * sizeof(float) + 255) & ~(size_t) 255;
    const size_t scr_bytes = 3 * fa + (size_t) total_entries * (kFF / 32) * 36 + 4096;
    ck(cudaMalloc(&d_scratch, scr_bytes), "malloc scratch");
    ck(cudaMalloc(&d_out_ref, (size_t) total_entries * kN * sizeof(float)), "malloc ref");
    ck(cudaMalloc(&d_out_new, (size_t) total_entries * kN * sizeof(float)), "malloc new");

    ck(cudaMemcpy(d_grp_ptr, h_grp_ptr.data(), (size_t) n_groups * sizeof(unsigned long long), cudaMemcpyHostToDevice), "h2d ptr");
    ck(cudaMemcpy(d_grp_start, h_grp_start.data(), (size_t) (n_groups + 1) * sizeof(int32_t), cudaMemcpyHostToDevice), "h2d start");
    ck(cudaMemcpy(d_n_groups, &n_groups, sizeof(int32_t), cudaMemcpyHostToDevice), "h2d ng");
    ck(cudaMemcpy(d_ent_dst, h_ent_dst.data(), (size_t) total_entries * sizeof(int32_t), cudaMemcpyHostToDevice), "h2d dst");
    ck(cudaMemcpy(d_ent_tok, h_ent_tok.data(), (size_t) total_entries * sizeof(int32_t), cudaMemcpyHostToDevice), "h2d tok");
    ck(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d x");

    cudaStream_t st = nullptr;
    ck(cudaStreamCreate(&st), "stream");

    for (int t0 = 0; t0 < n_tok; t0 += 4) {
        const int nt = std::min(4, n_tok - t0);
        native_quantize_q8_1(d_x + (size_t) t0 * kN, (uint8_t*) d_xq + (size_t) t0 * (kN / 32) * 36, kN, nt, st);
    }

    // Compare against the mode 0 DP4A result using identical blobs and activations.
    void* hq_ptr = (uint8_t*) d_scratch + 3 * fa;
    ck(cudaMemsetAsync(d_out_new, 0xff, (size_t) total_entries * kN * sizeof(float), st), "poison tensor core output");
    nvfp4_decode_sm120_set_override(1);
    if (!nvfp4_decode_sm120_grouped(L, d_grp_ptr, d_grp_start, d_n_groups, d_ent_dst, d_ent_tok,
                                    n_groups, total_entries, d_xq, hq_ptr, d_out_new, st)) {
        std::fprintf(stderr, "nvfp4_decode_sm120_grouped returned false\n");
        std::exit(1);
    }
    nvfp4_decode_sm120_set_override(0);
    native_expert_set_mode(0, 0);
    ck(cudaMemsetAsync(d_out_ref, 0xff, (size_t) total_entries * kN * sizeof(float), st), "poison reference output");
    native_expert_grouped(L, d_grp_ptr, d_grp_start, d_n_groups, d_ent_dst, d_ent_tok,
                          n_groups, total_entries, d_xq, d_scratch, d_out_ref, st);
    nvfp4_decode_sm120_set_override(1);
    ck(cudaStreamSynchronize(st), "sync");

    std::vector<float> h_ref((size_t) total_entries * kN), h_new((size_t) total_entries * kN);
    ck(cudaMemcpy(h_ref.data(), d_out_ref, h_ref.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h ref");
    ck(cudaMemcpy(h_new.data(), d_out_new, h_new.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h new");

    auto check = [&](const char* path, double rel_tol) {
        double num = 0.0, den = 0.0, max_abs = 0.0;
        for (size_t i = 0; i < h_ref.size(); ++i) {
            const double d = (double) h_new[i] - (double) h_ref[i];
            num += d * d;
            den += (double) h_ref[i] * (double) h_ref[i];
            max_abs = std::max(max_abs, std::abs(d));
        }
        const double rel_rms = den > 0.0 ? std::sqrt(num / den) : 0.0;
        const bool ok = den > 0.0 && std::isfinite(rel_rms) && rel_rms < rel_tol;
        std::printf("  NVFP4 %s G=%2d E/G=%2d: rel_rms=%.6f max_abs=%.6f %s\n",
                    path, n_groups, entries_per_group, rel_rms, max_abs, ok ? "OK" : "FAIL");
        if (!ok) std::exit(1);
    };
    check("sm120 tensor core", 5e-3);

    // Both grouped layouts route the 640-column down projection to the 8-lane kernel.
    nvfp4_decode_sm120_set_override(0);
    for (int mode : {8, 7}) {
        native_expert_set_mode(mode, 0);
        const int poison = mode == 7 ? 0x7f : 0xff;
        ck(cudaMemsetAsync(d_out_new, poison, h_new.size() * sizeof(float), st), "poison grouped output");
        native_expert_grouped(L, d_grp_ptr, d_grp_start, d_n_groups, d_ent_dst, d_ent_tok,
                              n_groups, total_entries, d_xq, d_scratch, d_out_new, st);
        ck(cudaStreamSynchronize(st), "grouped sync");
        ck(cudaMemcpy(h_new.data(), d_out_new, h_new.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h grouped");
        check(mode == 7 ? "grouped mode 7" : "grouped mode 8", 1e-5);
    }
    native_expert_set_mode(-1, 0);

    if (bench) {
        cudaEvent_t a, b;
        ck(cudaEventCreate(&a), "ev a");
        ck(cudaEventCreate(&b), "ev b");
        const int iters = 40;
        nvfp4_decode_sm120_set_override(0);
        for (int i = 0; i < 5; ++i)
            native_expert_grouped(L, d_grp_ptr, d_grp_start, d_n_groups, d_ent_dst, d_ent_tok,
                                  n_groups, total_entries, d_xq, d_scratch, d_out_ref, st);
        ck(cudaEventRecord(a, st), "rec a");
        for (int i = 0; i < iters; ++i)
            native_expert_grouped(L, d_grp_ptr, d_grp_start, d_n_groups, d_ent_dst, d_ent_tok,
                                  n_groups, total_entries, d_xq, d_scratch, d_out_ref, st);
        ck(cudaEventRecord(b, st), "rec b");
        ck(cudaEventSynchronize(b), "sync b");
        float ms_ref = 0.0f;
        ck(cudaEventElapsedTime(&ms_ref, a, b), "elap ref");
        ms_ref /= iters;

        nvfp4_decode_sm120_set_override(1);

        for (int i = 0; i < 5; ++i)
            nvfp4_decode_sm120_grouped(L, d_grp_ptr, d_grp_start, d_n_groups, d_ent_dst, d_ent_tok,
                                       n_groups, total_entries, d_xq, hq_ptr, d_out_new, st);
        ck(cudaEventRecord(a, st), "rec a2");
        for (int i = 0; i < iters; ++i)
            nvfp4_decode_sm120_grouped(L, d_grp_ptr, d_grp_start, d_n_groups, d_ent_dst, d_ent_tok,
                                       n_groups, total_entries, d_xq, hq_ptr, d_out_new, st);
        ck(cudaEventRecord(b, st), "rec b2");
        ck(cudaEventSynchronize(b), "sync b2");
        float ms_new = 0.0f;
        ck(cudaEventElapsedTime(&ms_new, a, b), "elap new");
        ms_new /= iters;
        std::printf("  BENCH NVFP4 G=%2d E/G=%2d: ref=%.3f ms  sm120_hw=%.3f ms  speedup=%.2fx\n",
                    n_groups, entries_per_group, ms_ref, ms_new, ms_ref / ms_new);
        cudaEventDestroy(a);
        cudaEventDestroy(b);
    }

    cudaStreamDestroy(st);
    cudaFree(d_blobs); cudaFree(d_grp_ptr); cudaFree(d_grp_start); cudaFree(d_n_groups);
    cudaFree(d_ent_dst); cudaFree(d_ent_tok); cudaFree(d_x); cudaFree(d_xq);
    cudaFree(d_scratch); cudaFree(d_out_ref); cudaFree(d_out_new);
}

void fill_valid_quant_bytes(int ty, uint8_t* dst, size_t n_rows, size_t cols, std::mt19937& rng) {
    auto put_h = [](uint8_t* p, float v) {
        const uint16_t h = __half_as_ushort(__float2half_rn(v));
        p[0] = (uint8_t) (h & 0xFFu); p[1] = (uint8_t) (h >> 8);
    };
    const size_t row_b = strata::kernels::iq_row_bytes(ty, (int64_t) cols);
    for (size_t r = 0; r < n_rows; ++r) {
        uint8_t* row = dst + r * row_b;
        if (ty == 40) {
            const size_t nb = cols / 64;
            for (size_t b = 0; b < nb; ++b) {
                for (int i = 0; i < 4; ++i) row[b * 36 + i] = (uint8_t) (24 + (rng() % 48));
                for (int i = 4; i < 36; ++i) row[b * 36 + i] = (uint8_t) (rng() & 0xFFu);
            }
        } else if (ty == 8) {
            const size_t nb = cols / 32;
            for (size_t b = 0; b < nb; ++b) {
                put_h(row + b * 34, 0.005f + 0.005f * ((float) (rng() & 255) / 255.0f));
                for (int i = 2; i < 34; ++i) row[b * 34 + i] = (uint8_t) (int8_t) ((int) (rng() % 255) - 127);
            }
        } else if (ty == 20) {
            const size_t nb = cols / 32;
            for (size_t b = 0; b < nb; ++b) {
                put_h(row + b * 18, 0.004f + 0.004f * ((float) (rng() & 255) / 255.0f));
                for (int i = 2; i < 18; ++i) row[b * 18 + i] = (uint8_t) (rng() & 0xFFu);
            }
        } else if (ty == 42) {
            const size_t nb = cols / 64;
            for (size_t b = 0; b < nb; ++b) {
                put_h(row + b * 18, 0.01f + 0.01f * ((float) (rng() & 255) / 255.0f));
                for (int i = 2; i < 18; ++i) row[b * 18 + i] = (uint8_t) (rng() & 0xFFu);
            }
        } else if (ty == 10) {
            const size_t nb = cols / 256;
            for (size_t b = 0; b < nb; ++b) {
                uint8_t* bp = row + b * 84;
                for (int i = 0; i < 80; ++i) bp[i] = (uint8_t) (rng() & 0xFFu);
                put_h(bp + 80, 0.005f + 0.005f * ((float) (rng() & 255) / 255.0f));
                put_h(bp + 82, 0.004f + 0.004f * ((float) (rng() & 255) / 255.0f));
            }
        } else if (ty == 11) {
            const size_t nb = cols / 256;
            for (size_t b = 0; b < nb; ++b) {
                uint8_t* bp = row + b * 110;
                for (int i = 0; i < 108; ++i) bp[i] = (uint8_t) (rng() & 0xFFu);
                put_h(bp + 108, 0.004f + 0.004f * ((float) (rng() & 255) / 255.0f));
            }
        } else if (ty == 12 || ty == 13) {
            const size_t bs = ty == 12 ? 144u : 176u;
            const size_t nb = cols / 256;
            for (size_t b = 0; b < nb; ++b) {
                uint8_t* bp = row + b * bs;
                put_h(bp + 0, 0.004f + 0.004f * ((float) (rng() & 255) / 255.0f));
                put_h(bp + 2, 0.003f + 0.003f * ((float) (rng() & 255) / 255.0f));
                for (size_t i = 4; i < bs; ++i) bp[i] = (uint8_t) (rng() & 0xFFu);
            }
        } else if (ty == 14) {
            const size_t nb = cols / 256;
            for (size_t b = 0; b < nb; ++b) {
                uint8_t* bp = row + b * 210;
                for (int i = 0; i < 192; ++i) bp[i] = (uint8_t) (rng() & 0xFFu);
                for (int i = 192; i < 208; ++i) bp[i] = (uint8_t) (int8_t) ((int) (rng() % 63) - 31);
                put_h(bp + 208, 0.003f + 0.004f * ((float) (rng() & 255) / 255.0f));
            }
        } else if (ty == 18 || ty == 21 || ty == 23) {
            const size_t bs = ty == 18 ? 98u : ty == 21 ? 110u : 136u;
            const size_t nb = cols / 256;
            for (size_t b = 0; b < nb; ++b) {
                uint8_t* bp = row + b * bs;
                put_h(bp + 0, 0.003f + 0.003f * ((float) (rng() & 255) / 255.0f));
                for (size_t i = 2; i < bs; ++i) bp[i] = (uint8_t) (rng() & 0xFFu);
            }
        } else if (ty == 29) {
            const size_t nb = cols / 256;
            for (size_t b = 0; b < nb; ++b) {
                uint8_t* bp = row + b * 56;
                for (int i = 0; i < 48; ++i) bp[i] = (uint8_t) (rng() & 0xFFu);
                const uint16_t dh = __half_as_ushort(__float2half_rn(0.01f));
                for (int k = 0; k < 4; ++k) {
                    const uint16_t sc = (uint16_t) ((rng() & 0x0FFFu) | (((dh >> (4 * k)) & 0xFu) << 12));
                    bp[48 + 2 * k] = (uint8_t) (sc & 0xFFu);
                    bp[48 + 2 * k + 1] = (uint8_t) (sc >> 8);
                }
            }
        }
    }
}

void run_grouped_pair_case(const char* label, int gu_type, int d_type, int n_embd, int n_ff,
                           int n_groups, int epg, size_t blob_shift, int had_block,
                           float sg, float su, float sd, bool bench) {
    using namespace strata::kernels;
    if (!native_expert_supported(gu_type, d_type, n_embd, n_ff)) {
        std::printf("  %-24s SKIP (not compiled in)\n", label);
        return;
    }
    NativeExpertLayout L = native_expert_layout(gu_type, d_type, n_embd, n_ff);
    L.had_block = had_block;
    const int total_entries = n_groups * epg;
    const int n_tok = std::max(1, epg);
    const size_t stride = ((L.bytes + blob_shift + 63) / 64) * 64;

    std::mt19937 rng(7000u + (unsigned) gu_type * 31u + (unsigned) d_type * 13u + (unsigned) had_block);
    std::uniform_real_distribution<float> fdist(-1.0f, 1.0f);

    std::vector<uint8_t> h_blobs((size_t) n_groups * stride, 0);
    for (int g = 0; g < n_groups; ++g) {
        uint8_t* bp = h_blobs.data() + (size_t) g * stride + blob_shift;
        fill_valid_quant_bytes(gu_type, bp, (size_t) n_ff, (size_t) n_embd, rng);
        fill_valid_quant_bytes(gu_type, bp + L.up_off, (size_t) n_ff, (size_t) n_embd, rng);
        fill_valid_quant_bytes(d_type, bp + L.down_off, (size_t) n_embd, (size_t) n_ff, rng);
        if (L.tail_off) {
            const float tail[4] = {sg, su, sd, 0.0f};
            std::memcpy(bp + L.tail_off, tail, 16);
        }
    }

    std::vector<float> h_x((size_t) n_tok * n_embd);
    for (float& v : h_x) v = fdist(rng);

    std::vector<int32_t> h_grp_start(n_groups + 1), h_ent_dst(total_entries), h_ent_tok(total_entries);
    for (int g = 0; g < n_groups; ++g) {
        h_grp_start[g] = g * epg;
        for (int j = 0; j < epg; ++j) {
            const int idx = g * epg + j;
            h_ent_dst[idx] = idx;
            h_ent_tok[idx] = j % n_tok;
        }
    }
    h_grp_start[n_groups] = total_entries;

    uint8_t* d_blobs = nullptr;
    unsigned long long* d_grp_ptr = nullptr;
    int32_t *d_grp_start = nullptr, *d_n_groups = nullptr, *d_ent_dst = nullptr, *d_ent_tok = nullptr;
    float *d_x = nullptr, *d_out0 = nullptr, *d_out8 = nullptr;
    void *d_xq = nullptr, *d_scratch = nullptr;
    ck(cudaMalloc(&d_blobs, h_blobs.size()), "malloc blobs");
    ck(cudaMemcpy(d_blobs, h_blobs.data(), h_blobs.size(), cudaMemcpyHostToDevice), "h2d blobs");
    std::vector<unsigned long long> h_grp_ptr(n_groups);
    for (int g = 0; g < n_groups; ++g) h_grp_ptr[g] = (unsigned long long) (d_blobs + (size_t) g * stride + blob_shift);

    ck(cudaMalloc(&d_grp_ptr, (size_t) n_groups * sizeof(unsigned long long)), "malloc ptr");
    ck(cudaMalloc(&d_grp_start, (size_t) (n_groups + 1) * sizeof(int32_t)), "malloc start");
    ck(cudaMalloc(&d_n_groups, sizeof(int32_t)), "malloc ng");
    ck(cudaMalloc(&d_ent_dst, (size_t) total_entries * sizeof(int32_t)), "malloc dst");
    ck(cudaMalloc(&d_ent_tok, (size_t) total_entries * sizeof(int32_t)), "malloc tok");
    ck(cudaMalloc(&d_x, h_x.size() * sizeof(float)), "malloc x");
    ck(cudaMalloc(&d_xq, (size_t) n_tok * (n_embd / 32) * 36), "malloc xq");
    ck(cudaMalloc(&d_scratch, native_expert_scratch_bytes(total_entries, n_ff) + 4096), "malloc scratch");
    ck(cudaMalloc(&d_out0, (size_t) total_entries * n_embd * sizeof(float)), "malloc out0");
    ck(cudaMalloc(&d_out8, (size_t) total_entries * n_embd * sizeof(float)), "malloc out8");

    ck(cudaMemcpy(d_grp_ptr, h_grp_ptr.data(), (size_t) n_groups * 8, cudaMemcpyHostToDevice), "h2d ptr");
    ck(cudaMemcpy(d_grp_start, h_grp_start.data(), (size_t) (n_groups + 1) * 4, cudaMemcpyHostToDevice), "h2d start");
    ck(cudaMemcpy(d_n_groups, &n_groups, 4, cudaMemcpyHostToDevice), "h2d ng");
    ck(cudaMemcpy(d_ent_dst, h_ent_dst.data(), (size_t) total_entries * 4, cudaMemcpyHostToDevice), "h2d dst");
    ck(cudaMemcpy(d_ent_tok, h_ent_tok.data(), (size_t) total_entries * 4, cudaMemcpyHostToDevice), "h2d tok");
    ck(cudaMemcpy(d_x, h_x.data(), h_x.size() * 4, cudaMemcpyHostToDevice), "h2d x");

    cudaStream_t st = nullptr;
    ck(cudaStreamCreate(&st), "stream");
    quantize_q8_1_rows(d_x, n_tok, n_embd, d_xq, st);

    nvfp4_decode_sm120_set_override(0);
    native_expert_set_mode(0, 0);
    ck(cudaMemsetAsync(d_out0, 0xff, (size_t) total_entries * n_embd * 4, st), "poison 0");
    native_expert_grouped(L, d_grp_ptr, d_grp_start, d_n_groups, d_ent_dst, d_ent_tok, n_groups, total_entries, d_xq, d_scratch, d_out0, st);

    native_expert_set_mode(8, 0);
    ck(cudaMemsetAsync(d_out8, 0x7f, (size_t) total_entries * n_embd * 4, st), "poison 8");
    native_expert_grouped(L, d_grp_ptr, d_grp_start, d_n_groups, d_ent_dst, d_ent_tok, n_groups, total_entries, d_xq, d_scratch, d_out8, st);
    ck(cudaStreamSynchronize(st), "sync");

    std::vector<float> h0((size_t) total_entries * n_embd), h8((size_t) total_entries * n_embd);
    ck(cudaMemcpy(h0.data(), d_out0, h0.size() * 4, cudaMemcpyDeviceToHost), "d2h 0");
    ck(cudaMemcpy(h8.data(), d_out8, h8.size() * 4, cudaMemcpyDeviceToHost), "d2h 8");

    double num = 0.0, den = 0.0;
    size_t nonfinite = 0, bit_diff = 0;
    for (size_t i = 0; i < h0.size(); ++i) {
        if (!std::isfinite(h0[i]) || !std::isfinite(h8[i])) ++nonfinite;
        if (std::memcmp(&h0[i], &h8[i], 4) != 0) ++bit_diff;
        const double d = (double) h8[i] - (double) h0[i];
        num += d * d;
        den += (double) h0[i] * (double) h0[i];
    }
    const double rel = den > 0.0 ? std::sqrt(num / den) : 0.0;
    const bool exact_qwen = gu_type == 40 && d_type == 40 && n_embd == 2048 && n_ff == 512;
    const bool ok = nonfinite == 0 && den > 0.0 && std::isfinite(rel) && rel < 1e-5 && (!exact_qwen || bit_diff == 0);
    if (!bench) {
        std::printf("  %-24s G=%2d E/G=%d shift=%zu had=%d: rel=%.2e bitdiff=%zu nonfin=%zu %s\n",
                    label, n_groups, epg, blob_shift, had_block, rel, bit_diff, nonfinite, ok ? "OK" : "FAIL");
    } else {
        cudaEvent_t a, b;
        ck(cudaEventCreate(&a), "a"); ck(cudaEventCreate(&b), "b");
        auto time_mp = [&](int mode, int phase) -> float {
            native_expert_set_mode(mode, phase);
            for (int i = 0; i < 5; ++i)
                native_expert_grouped(L, d_grp_ptr, d_grp_start, d_n_groups, d_ent_dst, d_ent_tok, n_groups, total_entries, d_xq, d_scratch, d_out8, st);
            ck(cudaEventRecord(a, st), "ra");
            constexpr int IT = 40;
            for (int i = 0; i < IT; ++i)
                native_expert_grouped(L, d_grp_ptr, d_grp_start, d_n_groups, d_ent_dst, d_ent_tok, n_groups, total_entries, d_xq, d_scratch, d_out8, st);
            ck(cudaEventRecord(b, st), "rb");
            ck(cudaEventSynchronize(b), "sb");
            float ms = 0.0f; ck(cudaEventElapsedTime(&ms, a, b), "el");
            return ms / IT * 1000.0f;
        };
        const float full0 = time_mp(0, 0), full8 = time_mp(8, 0);
        const float down0 = time_mp(0, 2), down8 = time_mp(8, 2);
        std::printf("  %-24s rel=%.1e | full m0=%6.1fus m8=%6.1fus (%.2fx) | down m0=%5.1fus m8=%5.1fus (%.2fx) %s\n",
                    label, rel, full0, full8, full0 / full8, down0, down8, down0 / down8, ok ? "OK" : "FAIL");
        cudaEventDestroy(a); cudaEventDestroy(b);
    }
    native_expert_set_mode(-1, 0);
    cudaStreamDestroy(st);
    cudaFree(d_blobs); cudaFree(d_grp_ptr); cudaFree(d_grp_start); cudaFree(d_n_groups);
    cudaFree(d_ent_dst); cudaFree(d_ent_tok); cudaFree(d_x); cudaFree(d_xq);
    cudaFree(d_scratch); cudaFree(d_out0); cudaFree(d_out8);
    if (!ok) std::exit(1);
}

double e4m3_to_f64_host(uint8_t v) {
    if ((v & 0x7Fu) == 0u || (v & 0x7Fu) == 0x7Fu) return 0.0;
    const int s = (v >> 7) & 1;
    const int exp = (v >> 3) & 0x0F;
    const int man = v & 0x07;
    const double mag = (exp == 0) ? std::ldexp((double) man, -9) : std::ldexp((double) (8 + man), exp - 10);
    return s ? -mag : mag;
}

double e2m1_to_f64_host(int code) {
    static constexpr double kE2M1[16] = {
        0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
        -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0
    };
    return kE2M1[code & 15];
}

uint8_t encode_ue4m3_host(float x, double& decoded) {
    if (!(x > 0.0f)) {
        decoded = 0.0;
        return 0;
    }
    const double xc = std::min<double>((double) x, 448.0);
    int best_code = 0;
    double best_val = 0.0;
    double best_dist = xc;
    for (int c = 1; c <= 0x7E; ++c) {
        const double v = e4m3_to_f64_host((uint8_t) c);
        const double dist = std::abs(xc - v);
        if (dist < best_dist || (dist == best_dist && (c & 1) == 0)) {
            best_dist = dist;
            best_code = c;
            best_val = v;
        }
    }
    decoded = best_val;
    return (uint8_t) best_code;
}

double quantize_e2m1_host(double x) {
    const double ax = std::min(std::abs(x), 6.0);
    double q = 0.0;
    if (ax <= 0.25) q = 0.0;
    else if (ax < 0.75) q = 0.5;
    else if (ax <= 1.25) q = 1.0;
    else if (ax < 1.75) q = 1.5;
    else if (ax <= 2.5) q = 2.0;
    else if (ax < 3.5) q = 3.0;
    else if (ax <= 5.0) q = 4.0;
    else q = 6.0;
    return (x < 0.0) ? -q : q;
}

void quantize_nvfp4_64_host(const double* src, double* dst, int n) {
    for (int b0 = 0; b0 < n; b0 += 64) {
        double am64 = 0.0;
        for (int k = 0; k < 64; ++k) am64 = std::max(am64, std::abs(src[b0 + k]));
        const float g_blk = (am64 > 0.0) ? (float) (am64 * (1.0 / (6.0 * 448.0))) : 0.0f;
        for (int s = 0; s < 4; ++s) {
            double am_sub = 0.0;
            for (int k = 0; k < 16; ++k) am_sub = std::max(am_sub, std::abs(src[b0 + 16 * s + k]));
            double s_sub = 0.0;
            const float ratio = (g_blk > 0.0f) ? (float) (am_sub / ((double) g_blk * 6.0)) : 0.0f;
            (void) encode_ue4m3_host(ratio, s_sub);
            const double denom = (double) g_blk * s_sub;
            const double inv = (denom > 0.0) ? (1.0 / denom) : 0.0;
            for (int k = 0; k < 16; ++k) {
                dst[b0 + 16 * s + k] = denom * quantize_e2m1_host(src[b0 + 16 * s + k] * inv);
            }
        }
    }
}

void dequant_nvfp4_row_host(const uint8_t* row, int k_len, double* dst) {
    const int nb = k_len / 64;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* p = row + (size_t) b * 36u;
        for (int s = 0; s < 4; ++s) {
            const double ds = e4m3_to_f64_host(p[s]);
            for (int j = 0; j < 8; ++j) {
                const uint8_t q = p[4 + s * 8 + j];
                dst[b * 64 + s * 16 + j]     = ds * e2m1_to_f64_host(q & 0x0F);
                dst[b * 64 + s * 16 + 8 + j] = ds * e2m1_to_f64_host(q >> 4);
            }
        }
    }
}

std::vector<int> build_zipf_group_counts(int total_entries) {
    // Explicit counts spanning 1..32+ and crossing the cnt=12/13 Hot/Cold boundary.
    static constexpr int kPattern[] = {32, 24, 19, 17, 16, 12, 9, 8, 7, 6, 5, 5, 4, 4, 3, 3, 2, 2, 1, 1};
    std::vector<int> counts;
    int rem = total_entries;
    size_t idx = 0;
    while (rem > 0) {
        int c = kPattern[idx % (sizeof(kPattern) / sizeof(kPattern[0]))];
        if (c > rem) c = rem;
        counts.push_back(c);
        rem -= c;
        ++idx;
    }
    return counts;
}

void run_mxf4_tier2_case(const char* label, int n_embd, int n_ff, int n_tok, int k_top,
                         size_t blob_shift, bool test_graph) {
    using namespace strata::kernels;
    constexpr int kTypeNVFP4 = 40;
    const NativeExpertLayout L = native_expert_layout(kTypeNVFP4, kTypeNVFP4, n_embd, n_ff);
    const int total_entries = n_tok * k_top;
    const std::vector<int> counts = build_zipf_group_counts(total_entries);
    const int n_groups = (int) counts.size();
    const size_t stride = ((L.bytes + blob_shift + 63u) / 64u) * 64u;

    std::mt19937 rng(9100u + (unsigned) n_embd * 3u + (unsigned) n_tok * 11u + (unsigned) blob_shift);
    std::uniform_int_distribution<int> byte_dist(0, 255);
    std::uniform_int_distribution<int> sc_dist(24, 72);
    std::uniform_real_distribution<float> fdist(-1.0f, 1.0f);

    std::vector<uint8_t> h_blobs((size_t) n_groups * stride, 0);
    for (int g = 0; g < n_groups; ++g) {
        uint8_t* bp = h_blobs.data() + (size_t) g * stride + blob_shift;
        const size_t nblk = L.tail_off / 36u;
        for (size_t b = 0; b < nblk; ++b) {
            for (int i = 0; i < 4; ++i) bp[b * 36 + i] = (uint8_t) sc_dist(rng);
            for (int i = 4; i < 36; ++i) bp[b * 36 + i] = (uint8_t) byte_dist(rng);
        }
        const float tail[4] = {0.015f, 0.018f, (1 + (g % 4)) * 0.0002f, 0.0f};
        std::memcpy(bp + L.tail_off, tail, 16);
    }

    const int zero_tok = n_tok - 1;
    std::vector<float> h_x((size_t) n_tok * n_embd);
    for (int t = 0; t < n_tok; ++t) {
        for (int c = 0; c < n_embd; ++c) {
            h_x[(size_t) t * n_embd + c] = (t == zero_tok) ? 0.0f : fdist(rng);
        }
    }

    std::vector<int32_t> h_grp_start(n_groups + 1);
    std::vector<int32_t> h_ent_dst(total_entries);
    std::vector<int32_t> h_ent_tok(total_entries);
    std::vector<uint8_t> h_entry_is_hot(total_entries, 0);
    std::vector<uint8_t> h_entry_is_zero(total_entries, 0);
    int cur = 0;
    int first_cold_idx = -1;
    for (int g = 0; g < n_groups; ++g) {
        h_grp_start[g] = cur;
        const int cnt = counts[g];
        if (cnt <= strata::kernels::kTcHotMaxCnt && first_cold_idx < 0) first_cold_idx = cur;
        for (int j = 0; j < cnt; ++j) {
            const int idx = cur + j;
            // Co-prime stride (7 vs power-of-2 total_entries) creates a non-trivial scatter permutation.
            h_ent_dst[idx] = (idx * 7 + 3) % total_entries;
            const bool make_zero = (g == 0 && j == cnt - 1) || (idx == first_cold_idx);
            const int tok = make_zero ? zero_tok : ((idx * 5 + g) % std::max(1, n_tok - 1));
            h_ent_tok[idx] = tok;
            h_entry_is_hot[idx] = (cnt >= strata::kernels::kTcHotMinCnt) ? 1u : 0u;
            h_entry_is_zero[idx] = (tok == zero_tok) ? 1u : 0u;
        }
        cur += cnt;
    }
    h_grp_start[n_groups] = cur;

    uint8_t* d_blobs = nullptr;
    unsigned long long* d_grp_ptr = nullptr;
    int32_t *d_grp_start = nullptr, *d_n_groups = nullptr, *d_ent_dst = nullptr, *d_ent_tok = nullptr;
    float *d_x = nullptr, *d_out_w4a8 = nullptr, *d_out_tc = nullptr, *d_out_grp = nullptr;
    void *d_xq = nullptr, *d_scratch = nullptr;

    ck(cudaMalloc(&d_blobs, h_blobs.size()), "t2 malloc blobs");
    ck(cudaMemcpy(d_blobs, h_blobs.data(), h_blobs.size(), cudaMemcpyHostToDevice), "t2 h2d blobs");
    std::vector<unsigned long long> h_grp_ptr(n_groups);
    for (int g = 0; g < n_groups; ++g) h_grp_ptr[g] = (unsigned long long) (d_blobs + (size_t) g * stride + blob_shift);

    ck(cudaMalloc(&d_grp_ptr, (size_t) n_groups * sizeof(unsigned long long)), "t2 malloc ptr");
    ck(cudaMalloc(&d_grp_start, (size_t) (n_groups + 1) * sizeof(int32_t)), "t2 malloc start");
    ck(cudaMalloc(&d_n_groups, sizeof(int32_t)), "t2 malloc ng");
    ck(cudaMalloc(&d_ent_dst, (size_t) total_entries * sizeof(int32_t)), "t2 malloc dst");
    ck(cudaMalloc(&d_ent_tok, (size_t) total_entries * sizeof(int32_t)), "t2 malloc tok");
    ck(cudaMalloc(&d_x, h_x.size() * sizeof(float)), "t2 malloc x");
    const size_t xq_bytes = (size_t) n_tok * (size_t) (n_embd / 32) * 36u;
    ck(cudaMalloc(&d_xq, xq_bytes), "t2 malloc xq");
    ck(cudaMalloc(&d_scratch, native_expert_scratch_bytes(total_entries, n_ff) + 4096u), "t2 malloc scratch");
    ck(cudaMalloc(&d_out_w4a8, (size_t) total_entries * n_embd * sizeof(float)), "t2 malloc w4a8");
    ck(cudaMalloc(&d_out_tc, (size_t) total_entries * n_embd * sizeof(float)), "t2 malloc tc");
    ck(cudaMalloc(&d_out_grp, (size_t) total_entries * n_embd * sizeof(float)), "t2 malloc grp");

    ck(cudaMemcpy(d_grp_ptr, h_grp_ptr.data(), (size_t) n_groups * sizeof(unsigned long long), cudaMemcpyHostToDevice), "t2 h2d ptr");
    ck(cudaMemcpy(d_grp_start, h_grp_start.data(), (size_t) (n_groups + 1) * sizeof(int32_t), cudaMemcpyHostToDevice), "t2 h2d start");
    ck(cudaMemcpy(d_n_groups, &n_groups, sizeof(int32_t), cudaMemcpyHostToDevice), "t2 h2d ng");
    ck(cudaMemcpy(d_ent_dst, h_ent_dst.data(), (size_t) total_entries * sizeof(int32_t), cudaMemcpyHostToDevice), "t2 h2d dst");
    ck(cudaMemcpy(d_ent_tok, h_ent_tok.data(), (size_t) total_entries * sizeof(int32_t), cudaMemcpyHostToDevice), "t2 h2d tok");
    ck(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice), "t2 h2d x");

    cudaStream_t st = nullptr;
    ck(cudaStreamCreate(&st), "t2 stream");
    quantize_q8_1_rows(d_x, n_tok, n_embd, d_xq, st);
    ck(cudaStreamSynchronize(st), "t2 q8 sync");

    // Copy quantized Q8_1 inputs to host so the FP64 mathematical model sees the exact Q8_1 tensor.
    std::vector<uint8_t> h_xq(xq_bytes);
    ck(cudaMemcpy(h_xq.data(), d_xq, xq_bytes, cudaMemcpyDeviceToHost), "t2 d2h xq");
    std::vector<double> h_x_deq((size_t) n_tok * n_embd);
    std::vector<double> h_x_fp4((size_t) n_tok * n_embd);
    const int xb = n_embd / 32;
    for (int t = 0; t < n_tok; ++t) {
        for (int b = 0; b < xb; ++b) {
            const uint8_t* blk = h_xq.data() + ((size_t) t * xb + b) * 36u;
            uint16_t d_bits = 0;
            std::memcpy(&d_bits, blk, 2);
            const double d_q8 = (double) __half2float(__ushort_as_half(d_bits));
            const int8_t* qs = reinterpret_cast<const int8_t*>(blk + 4);
            for (int i = 0; i < 32; ++i) {
                h_x_deq[(size_t) t * n_embd + b * 32 + i] = d_q8 * (double) qs[i];
            }
        }
        quantize_nvfp4_64_host(&h_x_deq[(size_t) t * n_embd], &h_x_fp4[(size_t) t * n_embd], n_embd);
    }

    // Build host FP64 references: exact FP32-like W4A8/FP64 reference AND exact W4A4-FP64 model.
    std::vector<double> ref_fp64((size_t) total_entries * n_embd, 0.0);
    std::vector<double> ref_w4a4((size_t) total_entries * n_embd, 0.0);
    std::vector<double> w_row((size_t) std::max(n_embd, n_ff));
    std::vector<double> g_vec(n_ff), u_vec(n_ff), h_vec(n_ff), h_q4(n_ff);
    for (int g = 0; g < n_groups; ++g) {
        const uint8_t* bp = h_blobs.data() + (size_t) g * stride + blob_shift;
        float tail[4] = {};
        std::memcpy(tail, bp + L.tail_off, 16);
        const double sg = tail[0], su = tail[1], sd = tail[2];
        for (int idx = h_grp_start[g]; idx < h_grp_start[g + 1]; ++idx) {
            const int tok = h_ent_tok[idx];
            const int dst = h_ent_dst[idx];
            const double* x_f = &h_x_deq[(size_t) tok * n_embd];
            const double* x_4 = &h_x_fp4[(size_t) tok * n_embd];

            for (int r = 0; r < n_ff; ++r) {
                dequant_nvfp4_row_host(bp + (size_t) r * L.gu_row, n_embd, w_row.data());
                double gf = 0.0, g4 = 0.0;
                for (int c = 0; c < n_embd; ++c) { gf += w_row[c] * x_f[c]; g4 += w_row[c] * x_4[c]; }
                dequant_nvfp4_row_host(bp + L.up_off + (size_t) r * L.gu_row, n_embd, w_row.data());
                double uf = 0.0, u4 = 0.0;
                for (int c = 0; c < n_embd; ++c) { uf += w_row[c] * x_f[c]; u4 += w_row[c] * x_4[c]; }
                const double gfs = gf * sg, ufs = uf * su;
                const double g4s = g4 * sg, u4s = u4 * su;
                g_vec[r] = (gfs / (1.0 + std::exp(-gfs))) * ufs;
                h_vec[r] = (g4s / (1.0 + std::exp(-g4s))) * u4s;
            }
            quantize_nvfp4_64_host(h_vec.data(), h_q4.data(), n_ff);
            for (int r = 0; r < n_embd; ++r) {
                dequant_nvfp4_row_host(bp + L.down_off + (size_t) r * L.d_row, n_ff, w_row.data());
                double df = 0.0, d4 = 0.0;
                for (int c = 0; c < n_ff; ++c) { df += w_row[c] * g_vec[c]; d4 += w_row[c] * h_q4[c]; }
                ref_fp64[(size_t) dst * n_embd + r] = df * sd;
                ref_w4a4[(size_t) dst * n_embd + r] = d4 * sd;
            }
        }
    }

    // Mode 0 / Mode 8 W4A8 baseline for cold entries check.
    nvfp4_decode_sm120_set_override(0);
    if (nvfp4_decode_sm120_mode() != 0) {
        std::fprintf(stderr, "nvfp4_decode_sm120_mode() expected 0\n");
        std::exit(1);
    }
    native_expert_set_mode(8, 0);
    ck(cudaMemsetAsync(d_out_w4a8, 0xff, (size_t) total_entries * n_embd * sizeof(float), st), "t2 poison w4a8");
    native_expert_grouped(L, d_grp_ptr, d_grp_start, d_n_groups, d_ent_dst, d_ent_tok,
                          n_groups, total_entries, d_xq, d_scratch, d_out_w4a8, st);
    ck(cudaStreamSynchronize(st), "t2 w4a8 sync");
    std::vector<float> h_w4a8((size_t) total_entries * n_embd);
    ck(cudaMemcpy(h_w4a8.data(), d_out_w4a8, h_w4a8.size() * sizeof(float), cudaMemcpyDeviceToHost), "t2 d2h w4a8");

    auto eval_w4a4 = [&](const char* tag, const std::vector<float>& got, bool check_cold_as_w4a8) {
        double num_q4 = 0.0, den_q4 = 0.0;
        double num_fp32 = 0.0, den_fp32 = 0.0;
        double num_cold = 0.0, den_cold = 0.0;
        size_t nonfin = 0, zero_bad = 0;
        for (int idx = 0; idx < total_entries; ++idx) {
            const int dst = h_ent_dst[idx];
            const bool is_hot = h_entry_is_hot[idx] != 0;
            const bool is_zero = h_entry_is_zero[idx] != 0;
            for (int c = 0; c < n_embd; ++c) {
                const size_t pos = (size_t) dst * n_embd + c;
                const float g = got[pos];
                if (!std::isfinite(g)) ++nonfin;
                if (is_zero) {
                    uint32_t bits = 0;
                    std::memcpy(&bits, &g, 4);
                    if (bits != 0u) ++zero_bad;
                }
                const double rf = ref_fp64[pos];
                const double rq = ref_w4a4[pos];
                num_fp32 += ((double) g - rf) * ((double) g - rf);
                den_fp32 += rf * rf;
                if (!check_cold_as_w4a8 || is_hot) {
                    num_q4 += ((double) g - rq) * ((double) g - rq);
                    den_q4 += rq * rq;
                } else {
                    const double rw = (double) h_w4a8[pos];
                    num_cold += ((double) g - rw) * ((double) g - rw);
                    den_cold += rw * rw;
                }
            }
        }
        const double rel_q4 = den_q4 > 0.0 ? std::sqrt(num_q4 / den_q4) : 0.0;
        const double rel_fp32 = den_fp32 > 0.0 ? std::sqrt(num_fp32 / den_fp32) : 0.0;
        const double rel_cold = den_cold > 0.0 ? std::sqrt(num_cold / den_cold) : 0.0;
        const bool ok = nonfin == 0 && zero_bad == 0 && den_q4 > 0.0 && std::isfinite(rel_q4) && rel_q4 < 0.015 &&
                        (!check_cold_as_w4a8 || (std::isfinite(rel_cold) && rel_cold < 1e-5));
        std::printf("  TIER2 %-24s (%s): rel_rms_q4=%.5f rel_rms_vs_fp32=%.5f cold_w4a8=%.2e zero_bad=%zu %s\n",
                    label, tag, rel_q4, rel_fp32, rel_cold, zero_bad, ok ? "OK" : "FAIL");
        if (!ok) std::exit(1);
    };

    const size_t fa = ((size_t) total_entries * n_ff * sizeof(float) + 255u) & ~(size_t) 255u;
    void* hq_ptr = (uint8_t*) d_scratch + 3 * fa;
    std::vector<float> h_tc((size_t) total_entries * n_embd);
    std::vector<float> h_grp((size_t) total_entries * n_embd);

    for (int ov : {3, 2}) {
        nvfp4_decode_sm120_set_override(ov);
        if (nvfp4_decode_sm120_mode() != ov) {
            std::fprintf(stderr, "nvfp4_decode_sm120_mode() expected %d got %d\n", ov, nvfp4_decode_sm120_mode());
            std::exit(1);
        }
        ck(cudaMemsetAsync(d_out_tc, 0xff, h_tc.size() * sizeof(float), st), "t2 poison tc");
        native_expert_grouped(L, d_grp_ptr, d_grp_start, d_n_groups, d_ent_dst, d_ent_tok,
                              n_groups, total_entries, d_xq, d_scratch, d_out_tc, st);
        ck(cudaStreamSynchronize(st), "t2 tc sync");
        ck(cudaMemcpy(h_tc.data(), d_out_tc, h_tc.size() * sizeof(float), cudaMemcpyDeviceToHost), "t2 d2h tc");
        eval_w4a4(ov == 3 ? "ov=3 All-TC" : "ov=2 Hot/Cold", h_tc, ov == 2);

        // Legacy nvfp4_decode_sm120_grouped has no allow_hot_cold: mode 2 must refuse instead of
        // silently escalating to full W4A4; mode 3 keeps the All-TC trailing-slack path.
        ck(cudaMemsetAsync(d_out_grp, 0xff, h_grp.size() * sizeof(float), st), "t2 poison grp");
        const bool grp_ok = nvfp4_decode_sm120_grouped(L, d_grp_ptr, d_grp_start, d_n_groups, d_ent_dst,
                                                       d_ent_tok, n_groups, total_entries, d_xq, hq_ptr,
                                                       d_out_grp, st);
        if (ov == 2) {
            if (grp_ok) {
                std::fprintf(stderr, "nvfp4_decode_sm120_grouped must refuse mode 2 without allow_hot_cold\n");
                std::exit(1);
            }
            std::printf("  TIER2 %-24s (ov=2 legacy refuse): OK\n", label);
        } else {
            if (!grp_ok) {
                std::fprintf(stderr, "nvfp4_decode_sm120_grouped failed at override=%d\n", ov);
                std::exit(1);
            }
            ck(cudaStreamSynchronize(st), "t2 grp sync");
            ck(cudaMemcpy(h_grp.data(), d_out_grp, h_grp.size() * sizeof(float), cudaMemcpyDeviceToHost), "t2 d2h grp");
            eval_w4a4("ov=3 grouped_api", h_grp, false);
        }

        if (test_graph) {
            cudaGraph_t graph = nullptr;
            cudaGraphExec_t exec = nullptr;
            ck(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal), "t2 graph begin");
            native_expert_grouped(L, d_grp_ptr, d_grp_start, d_n_groups, d_ent_dst, d_ent_tok,
                                  n_groups, total_entries, d_xq, d_scratch, d_out_grp, st);
            ck(cudaStreamEndCapture(st, &graph), "t2 graph end");
            ck(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0), "t2 graph inst");
            ck(cudaMemsetAsync(d_out_grp, 0x7f, h_grp.size() * sizeof(float), st), "t2 poison graph");
            ck(cudaGraphLaunch(exec, st), "t2 graph launch");
            ck(cudaStreamSynchronize(st), "t2 graph sync");
            ck(cudaMemcpy(h_grp.data(), d_out_grp, h_grp.size() * sizeof(float), cudaMemcpyDeviceToHost), "t2 d2h graph");
            if (std::memcmp(h_grp.data(), h_tc.data(), h_tc.size() * sizeof(float)) != 0) {
                std::fprintf(stderr, "  TIER2 %s ov=%d CUDA Graph replay mismatch!\n", label, ov);
                std::exit(1);
            }
            cudaGraphExecDestroy(exec);
            cudaGraphDestroy(graph);
            std::printf("  TIER2 %-24s (ov=%d graph replay): OK\n", label, ov);
        }
    }

    nvfp4_decode_sm120_set_override(-1);
    native_expert_set_mode(-1, 0);
    cudaStreamDestroy(st);
    cudaFree(d_blobs); cudaFree(d_grp_ptr); cudaFree(d_grp_start); cudaFree(d_n_groups);
    cudaFree(d_ent_dst); cudaFree(d_ent_tok); cudaFree(d_x); cudaFree(d_xq);
    cudaFree(d_scratch); cudaFree(d_out_w4a8); cudaFree(d_out_tc); cudaFree(d_out_grp);
}

void bench_q4_lite_w4a4(const char* label, int n_tok, int k_top) {
    using namespace strata::kernels;
    constexpr int kN = 2048;
    constexpr int kFF = 512;
    constexpr int kTypeNVFP4 = 40;
    const NativeExpertLayout L = native_expert_layout(kTypeNVFP4, kTypeNVFP4, kN, kFF);
    const int total_entries = n_tok * k_top;
    const std::vector<int> counts = build_zipf_group_counts(total_entries);
    const int n_groups = (int) counts.size();

    std::mt19937 rng(777u + (unsigned) n_tok);
    std::uniform_int_distribution<int> byte_dist(0, 255);
    std::uniform_int_distribution<int> sc_dist(24, 72);
    std::uniform_real_distribution<float> fdist(-1.0f, 1.0f);

    std::vector<uint8_t> h_blobs((size_t) n_groups * L.bytes);
    for (int g = 0; g < n_groups; ++g) {
        uint8_t* bp = h_blobs.data() + (size_t) g * L.bytes;
        const size_t nblk = L.tail_off / 36u;
        for (size_t b = 0; b < nblk; ++b) {
            for (int i = 0; i < 4; ++i) bp[b * 36 + i] = (uint8_t) sc_dist(rng);
            for (int i = 4; i < 36; ++i) bp[b * 36 + i] = (uint8_t) byte_dist(rng);
        }
        const float tail[4] = {0.015f, 0.018f, 0.0002f, 0.0f};
        std::memcpy(bp + L.tail_off, tail, 16);
    }
    std::vector<float> h_x((size_t) n_tok * kN);
    for (float& v : h_x) v = fdist(rng);

    std::vector<int32_t> h_grp_start(n_groups + 1), h_ent_dst(total_entries), h_ent_tok(total_entries);
    int cur = 0;
    for (int g = 0; g < n_groups; ++g) {
        h_grp_start[g] = cur;
        for (int j = 0; j < counts[g]; ++j) {
            const int idx = cur + j;
            h_ent_dst[idx] = idx;
            h_ent_tok[idx] = (idx * 5 + g) % n_tok;
        }
        cur += counts[g];
    }
    h_grp_start[n_groups] = cur;

    uint8_t* d_blobs = nullptr;
    unsigned long long* d_grp_ptr = nullptr;
    int32_t *d_grp_start = nullptr, *d_n_groups = nullptr, *d_ent_dst = nullptr, *d_ent_tok = nullptr;
    float *d_x = nullptr, *d_out = nullptr;
    void *d_xq = nullptr, *d_scratch = nullptr;
    ck(cudaMalloc(&d_blobs, h_blobs.size()), "b malloc blobs");
    ck(cudaMemcpy(d_blobs, h_blobs.data(), h_blobs.size(), cudaMemcpyHostToDevice), "b h2d blobs");
    std::vector<unsigned long long> h_grp_ptr(n_groups);
    for (int g = 0; g < n_groups; ++g) h_grp_ptr[g] = (unsigned long long) (d_blobs + (size_t) g * L.bytes);
    ck(cudaMalloc(&d_grp_ptr, (size_t) n_groups * sizeof(unsigned long long)), "b malloc ptr");
    ck(cudaMalloc(&d_grp_start, (size_t) (n_groups + 1) * sizeof(int32_t)), "b malloc start");
    ck(cudaMalloc(&d_n_groups, sizeof(int32_t)), "b malloc ng");
    ck(cudaMalloc(&d_ent_dst, (size_t) total_entries * sizeof(int32_t)), "b malloc dst");
    ck(cudaMalloc(&d_ent_tok, (size_t) total_entries * sizeof(int32_t)), "b malloc tok");
    ck(cudaMalloc(&d_x, h_x.size() * sizeof(float)), "b malloc x");
    ck(cudaMalloc(&d_xq, (size_t) n_tok * (kN / 32) * 36u), "b malloc xq");
    ck(cudaMalloc(&d_scratch, native_expert_scratch_bytes(total_entries, kFF) + 4096u), "b malloc scratch");
    ck(cudaMalloc(&d_out, (size_t) total_entries * kN * sizeof(float)), "b malloc out");

    ck(cudaMemcpy(d_grp_ptr, h_grp_ptr.data(), (size_t) n_groups * sizeof(unsigned long long), cudaMemcpyHostToDevice), "b h2d ptr");
    ck(cudaMemcpy(d_grp_start, h_grp_start.data(), (size_t) (n_groups + 1) * sizeof(int32_t), cudaMemcpyHostToDevice), "b h2d start");
    ck(cudaMemcpy(d_n_groups, &n_groups, sizeof(int32_t), cudaMemcpyHostToDevice), "b h2d ng");
    ck(cudaMemcpy(d_ent_dst, h_ent_dst.data(), (size_t) total_entries * sizeof(int32_t), cudaMemcpyHostToDevice), "b h2d dst");
    ck(cudaMemcpy(d_ent_tok, h_ent_tok.data(), (size_t) total_entries * sizeof(int32_t), cudaMemcpyHostToDevice), "b h2d tok");
    ck(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice), "b h2d x");

    cudaStream_t st = nullptr;
    ck(cudaStreamCreate(&st), "b stream");
    quantize_q8_1_rows(d_x, n_tok, kN, d_xq, st);

    cudaEvent_t a, b;
    ck(cudaEventCreate(&a), "b ev a");
    ck(cudaEventCreate(&b), "b ev b");
    native_expert_set_mode(8, 0);
    auto time_ov = [&](int ov) -> float {
        nvfp4_decode_sm120_set_override(ov);
        for (int i = 0; i < 5; ++i)
            native_expert_grouped(L, d_grp_ptr, d_grp_start, d_n_groups, d_ent_dst, d_ent_tok,
                                  n_groups, total_entries, d_xq, d_scratch, d_out, st);
        ck(cudaEventRecord(a, st), "b rec a");
        constexpr int IT = 40;
        for (int i = 0; i < IT; ++i)
            native_expert_grouped(L, d_grp_ptr, d_grp_start, d_n_groups, d_ent_dst, d_ent_tok,
                                  n_groups, total_entries, d_xq, d_scratch, d_out, st);
        ck(cudaEventRecord(b, st), "b rec b");
        ck(cudaEventSynchronize(b), "b sync b");
        float ms = 0.0f;
        ck(cudaEventElapsedTime(&ms, a, b), "b elap");
        return ms / IT * 1000.0f;
    };
    const float us_w4a8 = time_ov(0);
    const float us_int8 = time_ov(1);
    const float us_hc   = time_ov(2);
    const float us_all  = time_ov(3);
    std::printf("  BENCH q4_lite %s (T=%d K=%d E=%d): W4A8=%.1fus  INT8_TC=%.1fus (%.2fx)  MXF4_HC=%.1fus (%.2fx)  MXF4_ALL=%.1fus (%.2fx)\n",
                label, n_tok, k_top, total_entries, us_w4a8,
                us_int8, us_w4a8 / us_int8, us_hc, us_w4a8 / us_hc, us_all, us_w4a8 / us_all);

    nvfp4_decode_sm120_set_override(-1);
    native_expert_set_mode(-1, 0);
    cudaEventDestroy(a); cudaEventDestroy(b);
    cudaStreamDestroy(st);
    cudaFree(d_blobs); cudaFree(d_grp_ptr); cudaFree(d_grp_start); cudaFree(d_n_groups);
    cudaFree(d_ent_dst); cudaFree(d_ent_tok); cudaFree(d_x); cudaFree(d_xq);
    cudaFree(d_scratch); cudaFree(d_out);
}

}  // namespace

int main(int argc, char** argv) {
    bool bench = false;
    for (int i = 1; i < argc; ++i)
        if (std::strcmp(argv[i], "--bench") == 0) bench = true;
    strata::kernels::nvfp4_decode_sm120_set_override(1);
    if (!strata::kernels::nvfp4_decode_sm120_available()) {
        std::printf("nvfp4_decode_sm120_test: skipping (requires Blackwell sm_120a/sm_121a)\n");
        return 77;
    }
    run_case(10, 1, bench);
    run_case(24, 2, bench);
    run_case(24, 3, bench);
    run_case(32, 4, bench);
    run_case(32, 8, bench);

    // NVFP4 Mission 1 edge cases: s=0.003f, mixed gu/d with unaligned tail (2B shift), Hadamard-folded NVFP4
    run_grouped_pair_case("NVFP4 s=0.003", 40, 40, 2560, 640, 16, 2, 0, 0, 0.003f, 0.003f, 0.003f, false);
    run_grouped_pair_case("NVFP4 had=64", 40, 40, 2560, 640, 16, 2, 0, 64, 0.003f, 0.003f, 0.003f, false);
    run_grouped_pair_case("MIX Q8_0/NVFP4 sh=2", 8, 40, 2560, 640, 16, 2, 2, 0, 99.0f, 99.0f, 0.003f, false);
    run_grouped_pair_case("MIX NVFP4/Q8_0 sh=2", 40, 8, 2560, 640, 16, 2, 2, 0, 0.003f, 0.003f, 99.0f, false);
    run_grouped_pair_case("MIX NVFP4/IQ4_NL sh=2", 40, 20, 2560, 640, 16, 2, 2, 0, 0.003f, 0.003f, 99.0f, false);

    // Unsloth Mission 2 parity & A/B timing (mode 0 vs mode 8, full & down-only)
    run_grouped_pair_case("Q8_0/Q8_0 ff640", 8, 8, 2560, 640, 24, 2, 0, 0, 1.f, 1.f, 1.f, bench);
    run_grouped_pair_case("Q4_K/Q4_K ff512", 12, 12, 2560, 512, 24, 2, 0, 0, 1.f, 1.f, 1.f, bench);
    run_grouped_pair_case("Q5_K/Q5_K ff512", 13, 13, 2560, 512, 24, 2, 0, 0, 1.f, 1.f, 1.f, bench);
    run_grouped_pair_case("Q6_K/Q6_K ff512", 14, 14, 2560, 512, 24, 2, 0, 0, 1.f, 1.f, 1.f, bench);
    run_grouped_pair_case("IQ4_XS/IQ4_XS ff512", 23, 23, 2560, 512, 24, 2, 0, 0, 1.f, 1.f, 1.f, bench);
    run_grouped_pair_case("IQ3_XXS/IQ3_XXS ff512", 18, 18, 2560, 512, 24, 2, 0, 0, 1.f, 1.f, 1.f, bench);
    run_grouped_pair_case("IQ3_S/IQ3_S ff512", 21, 21, 2560, 512, 24, 2, 0, 0, 1.f, 1.f, 1.f, bench);
    run_grouped_pair_case("IQ4_NL/IQ4_NL ff640", 20, 20, 2560, 640, 24, 2, 0, 0, 1.f, 1.f, 1.f, bench);
    run_grouped_pair_case("Q3_K/Q8_0 ff640", 11, 8, 2560, 640, 24, 2, 0, 0, 1.f, 1.f, 1.f, bench);
    run_grouped_pair_case("Q2_K/Q8_0 ff640", 10, 8, 2560, 640, 24, 2, 0, 0, 1.f, 1.f, 1.f, bench);
    run_grouped_pair_case("IQ1_M/IQ4_NL ff640", 29, 20, 2560, 640, 24, 2, 0, 0, 1.f, 1.f, 1.f, bench);
    run_grouped_pair_case("Q2_0/Q2_0 ff640", 42, 42, 2560, 640, 24, 2, 0, 0, 1.f, 1.f, 1.f, bench);
    run_grouped_pair_case("NVFP4/NVFP4 ff640", 40, 40, 2560, 640, 24, 2, 0, 0, 0.003f, 0.003f, 0.003f, bench);
    // The 512-wide NVFP4 paths and their opt-outs must preserve every output bit.
    for (int n : {1, 2, 3, 4, 5, 8, 9, 16})
        run_grouped_pair_case("NVFP4 2048/512", 40, 40, 2048, 512, 2, n, 0, 0, 0.003f, 0.003f, 0.003f, bench);

    // Tier-2 native mxf4nvf4 W4A4 oracle & CUDA Graph capture/replay (q4_lite 2048/512 + 2560/640)
    run_mxf4_tier2_case("q4_lite B=32 sh=0", 2048, 512, 32, 8, 0, true);
    run_mxf4_tier2_case("q4_lite B=32 sh=2", 2048, 512, 32, 8, 2, false);
    run_mxf4_tier2_case("q4_lite W64 sh=0", 2048, 512, 64, 8, 0, true);
    run_mxf4_tier2_case("2560/640 B=32 sh=2", 2560, 640, 32, 8, 2, true);
    if (bench) {
        bench_q4_lite_w4a4("B=32", 32, 8);
        bench_q4_lite_w4a4("W64", 64, 8);
    }

    std::printf("nvfp4_decode_sm120_test: ok\n");
    return 0;
}
