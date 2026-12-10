// raw_buffer_test.cpp - host test of the descriptor packing in include/strata/kernels/raw_buffer.hpp .
// The device loads are the probe's job (a benchmark script, box run); this checks the four words.
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "strata/kernels/raw_buffer.hpp"

int main() {
    using namespace strata::kernels::rawbuf;
    int fail = 0;
    auto check = [&](bool c, const char* what) { if (!c) { std::printf("FAIL %s\n", what); ++fail; } };
    const Rsrc r = make_rsrc(0x00007f12'3456'7890ull, 1234567u);
    check(r.w[0] == 0x34567890u, "base low word");
    check(r.w[1] == 0x00007f12u, "base high word, stride 0 in bits 31:16");
    check(r.w[2] == 1234567u, "size in bytes");
    check(r.w[3] == kGfx11Word3, "flags word");
    const Rsrc big = make_rsrc(0xffff'ffff'ffff'ffffull, 4u, kGfx10Word3);   // bits above 47 never leak into the stride field
    check(big.w[1] == 0xffffu && big.w[0] == 0xffffffffu && big.w[3] == kGfx10Word3, "base bits above 47 are dropped");
    check(kAuxSlc == 2 && kAuxGlc == 1 && kAuxDlc == 4, "cache policy bits");
    // sub-dword reads (the RDNA GEMV kernels' byte / 16-bit fields): the dword chosen by rb_dword_start, shifted, equals the byte / 16-bit value at off for
    // every offset of every block stride the kernels use (210 Q6_K, 144 Q4_K, 176 Q5_K, 136 IQ4_XS, 110 IQ3_S: blocks 2-byte aligned).  Host model of the
    // descriptor range check: the row buffer is EXACTLY nsb * bb bytes and the descriptor is make_rsrc(base, nsb * bb): a load [start, start + 4) must satisfy
    // start >= 0 and start + 4 <= the descriptor size; the first version allowed "row + 4 pad bytes", which are not memory (the last row of an allocation read
    // 2 bytes past it: illegal memory access in the --time microbench, 2026-12-06)
    std::mt19937 rng(7);
    for (int bb : {210, 144, 176, 136, 110}) {
        for (int nsb : {1, 3}) {
            std::vector<uint8_t> row((size_t) nsb * bb);   // exact size, no pad
            for (auto& v : row) v = (uint8_t) rng();
            const uint32_t desc_size = make_rsrc(0x1000, (uint32_t) row.size()).w[2];
            bool ok = true, inside = true;
            for (int sb = 0; sb < nsb; ++sb)
                for (int off = 0; off < bb; ++off) {
                    const int st = rb_dword_start(off, bb);
                    const int d0 = sb * bb + st;   // the dword's first byte: soffset + voffset
                    inside = inside && st >= 0 && st <= off && off - st <= 3 && d0 >= 0 && (uint32_t) d0 + 4 <= desc_size && (st & 1) == 0;
                    if (!inside) break;
                    uint32_t dw;
                    std::memcpy(&dw, row.data() + d0, 4);   // little endian host (a read past the exact buffer is caught by the check above)
                    ok = ok && rb_byte_of(dw, off, st) == row[(size_t) sb * bb + off];
                    if ((off & 1) == 0 && off + 1 < bb) {
                        uint16_t h;
                        std::memcpy(&h, row.data() + (size_t) sb * bb + off, 2);
                        ok = ok && rb_u16_of(dw, off, st) == h;
                    }
                }
            check(ok, "sub-dword field read equals the byte / 16-bit value");
            check(inside, "every sub-dword load lies inside the block (descriptor size = the row's bytes, no pad)");
        }
    }
    // the kernel's own sub-dword fields at the block tail: Q6_K d at 208 (block 210), IQ3_S scale byte at 109 (block 110) were the faulting reads
    check(rb_dword_start(208, 210) == 206 && rb_dword_start(109, 110) == 106 && rb_dword_start(207, 210) == 204, "tail fields of 210 / 110 blocks pulled back");
    check(rb_dword_start(4, 144) == 4 && rb_dword_start(140, 144) == 140 && rb_dword_start(135, 136) == 132, "4-multiple blocks unchanged");
    // every u32 field the kernels read at a constant or lane-derived offset ends inside its block (kernels' own dwords, no shift): Q6_K ql/qh/sc, IQ4_XS qs
    {
        bool in6 = true, in4 = true;
        for (int lane = 0; lane < 32; ++lane) {
            const int n = lane >> 4, qd = (lane >> 2) & 3, l = (lane & 3) * 8;
            in6 = in6 && n * 64 + (qd & 1) * 32 + l + 4 + 4 <= 210 && 128 + n * 32 + l + 4 + 4 <= 210;
            const int l0 = (lane & 3) * 8, j = lane >> 2;
            in4 = in4 && 8 + 16 * j + (l0 & 15) + 4 + 4 <= 136;
        }
        check(in6 && in4, "u32 loads of Q6_K / IQ4_XS stay inside the block");
    }
    if (fail) return 1;
    std::printf("raw_buffer_test: PASS\n");
    return 0;
}
