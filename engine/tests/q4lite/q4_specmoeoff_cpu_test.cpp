// engine/tests/q4lite/q4_specmoeoff_cpu_test.cpp - the SpecMoEOff++ CPU expert pool (q4_moe_cpu.cpp) without a GPU: every SIMD tier this CPU
// and this build have (AVX-512, AVX2 + FMA + F16C, NEON) against the pool's scalar tier, bit for bit, across the 8 S_K codes (1..8) for the
// up/gate and the down matrices, float and Q8 activations.  The pool picks min(requested, detected); a tier the build or the CPU lacks is
// reported and skipped.  Exit 1 if any tier differs, or (STRATA_TEST_WANT_ISA=avx2|avx512|neon) if the wanted tier is not available.
#include "q4_codec.hpp"
#include "q4_moe_cpu.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using namespace strata::q4lite;

int main() {
    const int D = 2048, I = 512, top_k = 8, n_exp = 8, N = 5, P = N * top_k;
    std::mt19937 rng(12345);
    std::uniform_int_distribution<int> byte_dist(0, 255);
    std::uniform_real_distribution<float> f_dist(-1.25f, 1.25f);

    std::vector<std::vector<uint8_t>> slab_bufs(n_exp);
    std::vector<cpu::ExpertSlab> slabs(n_exp);
    for (int e = 0; e < n_exp; ++e) {
        const int gc = e + 1, dc = ((e + 3) & 7) + 1;
        const size_t sx = static_cast<size_t>(I) * 2;
        const size_t gu_b = static_cast<size_t>(2 * I) * (D / 256) * sb_bytes(gc);
        const size_t dn_b = static_cast<size_t>(D) * (I / 256) * sb_bytes(dc);
        const size_t dn_off = (sx + gu_b + 255u) & ~size_t(255);
        const size_t body_b = (dn_off + dn_b + 255u) & ~size_t(255);
        std::vector<uint8_t>& b = slab_bufs[e];
        b.resize(body_b);
        for (uint8_t& v : b) v = static_cast<uint8_t>(byte_dist(rng));
        for (int i = 0; i < I; ++i) {   // S_xd: finite fp16
            const uint16_t h = 0x3800u + static_cast<uint16_t>((i * 19 + e * 29) & 0x07FFu);
            b[2 * i] = static_cast<uint8_t>(h & 0xFFu);
            b[2 * i + 1] = static_cast<uint8_t>(h >> 8);
        }
        auto fix_sbs = [&](size_t off, int rows, int cols, int code) {   // finite superblock scales, valid S1.5 bytes
            const int sbb = sb_bytes(code), nsb = cols / 256;
            for (int r = 0; r < rows; ++r)
                for (int sb = 0; sb < nsb; ++sb) {
                    uint8_t* blk = b.data() + off + (static_cast<size_t>(r) * nsb + sb) * sbb;
                    const uint16_t h = 0x3400u + static_cast<uint16_t>((r + sb * 11 + e * 17) & 0x03FFu);
                    blk[0] = static_cast<uint8_t>(h & 0xFFu);
                    blk[1] = static_cast<uint8_t>(h >> 8);
                    if (code == 1)
                        for (int k = 0; k < 52; ++k) blk[6 + k] = static_cast<uint8_t>(byte_dist(rng) % 243);
                }
        };
        fix_sbs(sx, 2 * I, D, gc);
        fix_sbs(dn_off, D, I, dc);
        slabs[e] = cpu::ExpertSlab{b.data(), gc, dc, static_cast<uint32_t>(dn_off)};
    }
    std::vector<float> xr(static_cast<size_t>(N) * D);
    for (float& v : xr) v = f_dist(rng);
    std::vector<int> ridx(P);
    for (int t = 0; t < N; ++t)
        for (int k = 0; k < top_k; ++k) ridx[t * top_k + k] = (t * 3 + k) % n_exp;

    auto run = [&](cpu::CpuMoeIsa want, bool q8, std::vector<float>& ye, cpu::CpuMoeIsa& got) {
        cpu::SpecMoeCpuPool pool;
        if (!pool.init(N, top_k, D, I, nullptr, 2, want)) return -1;
        got = pool.active_isa();
        ye.assign(static_cast<size_t>(P) * D, 0.0f);
        std::vector<int> missed(P);
        const int nm = pool.run_layer(slabs.data(), n_exp, ridx.data(), N, top_k, D, I, xr.data(), ye.data(), missed.data(), nullptr, 0.0f, false, q8);
        pool.destroy();
        return nm;
    };

    const cpu::CpuMoeIsa detected = cpu::detect_cpu_moe_isa();
    std::printf("q4_specmoeoff_cpu_test: detected tier %s\n", cpu::cpu_moe_isa_name(detected));
    bool ok = true;
    bool want_seen = false;
    const char* want_env = std::getenv("STRATA_TEST_WANT_ISA");
    const std::string want = want_env ? want_env : "";
    for (int q = 0; q < 2; ++q) {
        const bool q8 = q == 1;
        std::vector<float> ref;
        cpu::CpuMoeIsa got_ref;
        const int nm_ref = run(cpu::CpuMoeIsa::Scalar, q8, ref, got_ref);
        if (nm_ref != P || got_ref != cpu::CpuMoeIsa::Scalar) {
            std::printf("FAIL scalar run (%s): %d of %d pairs, tier %s\n", q8 ? "q8" : "float", nm_ref, P, cpu::cpu_moe_isa_name(got_ref));
            return 1;
        }
        for (cpu::CpuMoeIsa isa : {cpu::CpuMoeIsa::Avx512, cpu::CpuMoeIsa::Avx2, cpu::CpuMoeIsa::Neon}) {
            // the pool runs min(requested, detected); NEON and the x86 tiers are different machines, not a ladder
            const bool here = isa == cpu::CpuMoeIsa::Neon ? detected == cpu::CpuMoeIsa::Neon
                                                          : (detected != cpu::CpuMoeIsa::Neon && static_cast<int>(isa) <= static_cast<int>(detected));
            if (!here) {
                std::printf("skip %-14s (%s): not available here (this CPU / build: %s)\n", cpu::cpu_moe_isa_name(isa), q8 ? "q8" : "float", cpu::cpu_moe_isa_name(detected));
                continue;
            }
            std::vector<float> ye;
            cpu::CpuMoeIsa got;
            const int nm = run(isa, q8, ye, got);
            if (got != isa) {
                std::printf("skip %-14s (%s): not available here (pool runs %s)\n", cpu::cpu_moe_isa_name(isa), q8 ? "q8" : "float", cpu::cpu_moe_isa_name(got));
                continue;
            }
            size_t diff = 0, first = 0;
            for (size_t i = 0; i < ye.size(); ++i) {
                uint32_t a, b;
                std::memcpy(&a, &ye[i], 4);
                std::memcpy(&b, &ref[i], 4);
                if (a != b && diff++ == 0) first = i;
            }
            const bool pass = nm == P && diff == 0;
            ok = ok && pass;
            if ((want == "avx512" && isa == cpu::CpuMoeIsa::Avx512) || (want == "avx2" && isa == cpu::CpuMoeIsa::Avx2) ||
                (want == "neon" && isa == cpu::CpuMoeIsa::Neon))
                want_seen = true;
            if (pass) std::printf("PASS %-14s (%s): %zu floats, 0 ULP vs scalar, codes 1..8\n", cpu::cpu_moe_isa_name(isa), q8 ? "q8" : "float", ye.size());
            else
                std::printf("FAIL %-14s (%s): %d of %d pairs, %zu of %zu floats differ (first %zu: %.9g vs %.9g)\n", cpu::cpu_moe_isa_name(isa), q8 ? "q8" : "float",
                            nm, P, diff, ye.size(), first, diff ? ye[first] : 0.0f, diff ? ref[first] : 0.0f);
        }
    }
    if (!want.empty() && !want_seen) {
        std::printf("FAIL the wanted tier %s did not run\n", want.c_str());
        ok = false;
    }
    std::printf("q4_specmoeoff_cpu_test: %s\n", ok ? "ALL PASS" : "FAILED");
    return ok ? 0 : 1;
}
