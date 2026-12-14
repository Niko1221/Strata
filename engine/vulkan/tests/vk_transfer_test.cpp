// engine/vulkan/tests/vk_transfer_test.cpp - Context::transfer round trips on
// alloc_device buffers: write -> copy -> zero -> read, with ranges that cross a
// 128 MiB host-mirror piece. Run it again with STRATA_VK_VRAM_RESERVE_MIB set
// above the card's VRAM to force the chunked host mirror.
// Exit 0 = every byte matches.
#include "../src/vk_rt.h"

#include <cstdio>
#include <vector>

int main() {
    vk::Context ctx;
    const size_t n = 200ull << 20;
    vk::Buffer a = ctx.alloc_device(n);
    vk::Buffer b = ctx.alloc_device(n);
    std::fprintf(stderr, "device: %s, buffers: %s\n", ctx.device_name().c_str(),
                 a.ptr ? "mapped" : (a.chunks && !a.chunks->empty()) ? "host mirror" : "VRAM");

    const size_t at = (128ull << 20) - 4096, len = 3 * 4096;
    std::vector<uint8_t> src(len), got(len), head(64, 0xff);
    for (size_t i = 0; i < len; ++i) src[i] = (uint8_t)(i * 131 + 7);
    ctx.reserve_transfer(4096);  // smaller than len, so the write also takes the per-call stage
    ctx.transfer({vk::Context::write(a, at, src.data(), len)});
    // Separate calls: the zero range sits inside the copy destination, and ops
    // in one transfer() call must not overlap (the contract in vk_rt.h).
    ctx.transfer({vk::Context::copy(b, at + 8, a, at, len)});
    ctx.transfer({vk::Context::zero(b, at + 8 + 4096, 4096)});
    ctx.transfer({vk::Context::read(b, at + 8, got.data(), len),
                  vk::Context::read(b, 0, head.data(), head.size())});

    int bad = 0;
    for (size_t i = 0; i < len; ++i) {
        const uint8_t want = (i >= 4096 && i < 8192) ? 0 : src[i];
        if (got[i] != want && ++bad < 5)
            std::fprintf(stderr, "mismatch at %zu: %u != %u\n", i, got[i], want);
    }
    for (size_t i = 0; i < head.size(); ++i)
        if (head[i] != 0 && ++bad < 5) std::fprintf(stderr, "untouched byte %zu = %u, want 0\n", i, head[i]);
    // vram_only never falls back: UMA returns an empty buffer at once; a dGPU hands out VRAM until it is
    // full, then returns an empty buffer instead of a host mirror or an abort.
    std::vector<vk::Buffer> vram;
    for (int k = 0; k < 256; ++k) {
        vk::Buffer v = ctx.alloc_device(1ull << 30, /*vram_only=*/true);
        if (!v.handle) break;
        if (v.ptr || (v.chunks && !v.chunks->empty()) || a.ptr) {
            std::fprintf(stderr, "vram_only returned a host buffer\n");
            ++bad;
        }
        vram.push_back(v);
    }
    if (vram.size() == 256) {
        std::fprintf(stderr, "vram_only never refused\n");
        ++bad;
    }
    std::fprintf(stderr, "vram_only: %zu GiB before refusal\n", vram.size());
    for (auto& v : vram) ctx.free(v);
    if (bad) {
        std::fprintf(stderr, "FAIL: %d mismatches\n", bad);
        return 1;
    }

    // Large staging: a write bigger than the reserved stage forces the
    // per-call own_stage alloc + host copy through stage_rw. On a stack where
    // the staging alloc falls to the piece grid (eGPU GTT cap), this also
    // exercises the chunked-pieces copy path (wB4 review).
    {
        const size_t big = 96ull << 20;
        std::vector<uint8_t> wbuf(big), rbuf(big);
        for (size_t i = 0; i < big; ++i) wbuf[i] = (uint8_t)(i * 61 + 3);
        ctx.transfer({vk::Context::write(a, 4096, wbuf.data(), big)});
        ctx.transfer({vk::Context::read(a, 4096, rbuf.data(), big)});
        int bbad = 0;
        for (size_t i = 0; i < big; ++i)
            if (rbuf[i] != wbuf[i] && ++bbad < 5)
                std::fprintf(stderr, "stage mismatch at %zu: %u != %u\n", i, rbuf[i], wbuf[i]);
        if (bbad) {
            std::fprintf(stderr, "FAIL: %d staged mismatches\n", bbad);
            return 1;
        }
    }
    std::fprintf(stderr, "ok\n");
    return 0;
}
