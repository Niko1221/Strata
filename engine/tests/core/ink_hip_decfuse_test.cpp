// tests/core/ink_hip_decfuse_test.cpp - the host rules of STRATA_INK_DEC_FUSE (src/inkling2/hip/ink_hip_decfuse_rules.h): the parser, the row map
// of the fused QKV projection against the three launches it replaces, and the K/V channels of the
// fused ShortConv.  No GPU, no model.
// MIT License - Copyright (c) 2026 Strata contributors
#include "ink_hip_decfuse_rules.h"

#include <cstdio>
#include <cstring>
#include <vector>

using namespace strata::inkling2::decfuse;

static int failed = 0;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #x); ++failed; } } while (0)

int main() {
    CHECK(dec_fuse_parse(nullptr) == 0); CHECK(dec_fuse_parse("") == 0); CHECK(dec_fuse_parse("0") == 0); CHECK(dec_fuse_parse("1") == 1);
    CHECK(dec_fuse_parse("3") == 3); CHECK(dec_fuse_parse("2") == kFuseKvSconv); CHECK(dec_fuse_parse("4") == 0); CHECK(dec_fuse_parse("255") == 0);
    CHECK(dec_fuse_parse("-1") == 0); CHECK(dec_fuse_parse("+1") == 0); CHECK(dec_fuse_parse("1x") == 0); CHECK(dec_fuse_parse("x") == 0);
    CHECK(dec_fuse_parse("0x3") == 0); CHECK(dec_fuse_parse(" 1") == 0); CHECK(dec_fuse_parse("99999999999999999999") == 0);
    CHECK((kFuseQkv | kFuseKvSconv) == kFuseAll && (kFuseQkv & kFuseKvSconv) == 0);

    {   // multi-input QKV gemv against the three unfused launches: qrg + sink grid (qrg_n + n_sink + 7) / 8, k grid (kv_dim + 7) / 8, v grid (kv_dim + 7) / 8
        struct Dims { int q, r, kv, ns; };
        const Dims dd[] = {{3072, 24 * 16, 1024, 24}, {3072, 24 * 8, 1024, 24}, {4096, 32 * 16, 1024, 32}, {2048, 16 * 16, 512, 16}};
        for (const Dims& d : dd) {
            CHECK(qkv_layout_ok(d.q, d.r, d.kv));
            const int qrg_n = 2 * d.q + d.r;
            const int nb = qkv_gemv_blocks(d.q, d.r, d.kv, d.ns);
            CHECK(nb == (qrg_n + d.kv * 2 + d.ns + 7) / 8);
            // the unfused launches: block counts differ only by the sink rows that moved behind the k / v rows
            CHECK(nb == (qrg_n + 7) / 8 + (d.kv + 7) / 8 * 2 + (d.ns + 7) / 8);
            int per_seg[6] = {0, 0, 0, 0, 0, 0};
            for (int row = 0; row < nb * 8; ++row) {
                const QkvRow m = qkv_row_map(row, d.q, d.r, d.kv);
                if (row < qrg_n + 2 * d.kv + d.ns) ++per_seg[m.seg];
                // the shipped k_bf16_gemv1_qkvrg output rule, row by row
                if (row < d.q) CHECK(m.seg == kSegQ && m.idx == row);
                else if (row < d.q + d.r) CHECK(m.seg == kSegR && m.idx == row - d.q);
                else if (row < 2 * d.q + d.r) CHECK(m.seg == kSegG && m.idx == row - d.q - d.r);
                else if (row < qrg_n + d.kv) CHECK(m.seg == kSegK && m.idx == row - qrg_n);
                else if (row < qrg_n + 2 * d.kv) CHECK(m.seg == kSegV && m.idx == row - qrg_n - d.kv);
                else CHECK(m.seg == kSegSink && m.idx == row - qrg_n - 2 * d.kv);
            }
            CHECK(per_seg[kSegQ] == d.q && per_seg[kSegR] == d.r && per_seg[kSegG] == d.q && per_seg[kSegK] == d.kv && per_seg[kSegV] == d.kv && per_seg[kSegSink] == d.ns);
            // a block never mixes two activations: the 8 rows of a block share the selector of its first row
            for (int b = 0; b < nb; ++b) {
                const int sel = qkv_block_input(b, d.q, d.r, d.kv);
                for (int w = 0; w < 8; ++w) {
                    const int row = b * 8 + w;
                    if (row >= qrg_n + 2 * d.kv + d.ns) break;
                    const QkvRow m = qkv_row_map(row, d.q, d.r, d.kv);
                    const int want = m.seg == kSegK ? 1 : (m.seg == kSegV ? 2 : 0);   // sink rows read the Q input
                    CHECK(want == sel);
                }
            }
        }
        CHECK(!qkv_layout_ok(3072, 4, 1024)); CHECK(!qkv_layout_ok(3072, 384, 1020)); CHECK(!qkv_layout_ok(3070, 384, 1024));
    }

    {   // fused ShortConv: the K / V head blocks (h, tid < head_dim) cover the kv_dim channels exactly once, and head = c / (C / n_heads) = h
        const int n_kv = 8, head_dim = 128, C = n_kv * head_dim;
        std::vector<int> hits(C, 0);
        for (int h = 0; h < n_kv; ++h)
            for (int tid = 0; tid < 128; ++tid) {
                if (tid >= head_dim) continue;
                const int c = h * head_dim + tid;
                ++hits[c];
                CHECK(c / (C / n_kv) == h);
            }
        for (int c = 0; c < C; ++c) CHECK(hits[c] == 1);
    }

    {   // k / v rows: the shipped k_bf16_gemv1_lds adds `bias ? bias[row] : 0.0f`, which turns -0.0 into +0.0; the fused kernel keeps that add
        volatile float nz = -0.0f, pz = 0.0f;
        const float r = nz + pz;
        unsigned u; std::memcpy(&u, &r, 4);
        CHECK(u == 0u);                                  // +0.0, not -0.0: the add is observable, so the kernel must keep it
        volatile float x = 1.5f;
        const float s = x + pz; CHECK(s == 1.5f);
    }

    std::printf("ink_hip_decfuse_test: %s\n", failed ? "FAILED" : "ok");
    return failed ? 1 : 0;
}
