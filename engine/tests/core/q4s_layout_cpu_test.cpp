// tests/core/q4s_layout_cpu_test.cpp - CPU-only unit test for Qwen4-35B-A3B One-Engine Q4S support:
//   1. native_experts.txt v6 `sk` parsing (no hadamard.txt required, per-expert blob_bytes/blob_offset,
//      layer-max blob_bytes(layer), q4s_meta_of, sxd_off = 0 and sxd_off = -1) + v5 hadamard.txt non-regression.
//   2. Q4sBlobHeader + 2-part BlobPart assembly invariants (256-B header at offset 0 + raw slab body at +256).
//   3. NativeFmt(kNativeTypeQ4s) + native_quant_act (FWHT-128) + ExpertPool::run_split_multi_native 0-ULP
//      bit-exact parity against q4_moe_cpu.cpp::expert_forward across all 8 S_K codes (1..8), multi-token
//      (nt = 1, 3, 7), multi-thread, both sxd_off = 0 and sxd_off = -1, and both zero-copy (j.q4s != nullptr)
//      and header-prefixed (j.q4s == nullptr) job modes.
#include "strata/core/q4s_header.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/kernels/cpu/native_expert.hpp"
#include "strata/kernels/cpu/pool.hpp"

#include "q4_moe_cpu.hpp"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <vector>

namespace {

namespace cpu = strata::kernels::cpu;
namespace q4c = strata::q4lite::cpu;
namespace core = strata::core;

static_assert(cpu::kNativeActBytes >= (size_t) cpu::H * sizeof(float),
              "kNativeActBytes must hold float32 FWHT-128 activations for Q4S");
static_assert(cpu::kNativeHBytes >= (size_t) cpu::FF * sizeof(float),
              "kNativeHBytes must hold float32 FWHT-128 intermediate activations for Q4S");

struct TempDir {
    std::filesystem::path path;
    explicit TempDir(const char* tag) {
        const auto now = std::chrono::steady_clock::now().time_since_epoch().count();
        path = std::filesystem::temp_directory_path() /
               ("strata_" + std::string(tag) + "_" + std::to_string((long long) now));
        std::filesystem::create_directories(path);
    }
    ~TempDir() {
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
    }
};

// Encode a positive normal float in [2^-14, 65504] to IEEE-754 fp16 (nearest, round-to-even).
uint16_t float_to_half_pos(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    const uint32_t sign = (u >> 16) & 0x8000u;
    const int exp = (int) ((u >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = u & 0x7FFFFFu;
    if (exp <= 0) return (uint16_t) sign;
    if (exp >= 31) return (uint16_t) (sign | 0x7BFFu);
    const uint32_t round_bit = 1u << 12;
    mant += round_bit - 1u + ((mant >> 13) & 1u);
    if (mant & 0x800000u) return (uint16_t) (sign | (uint32_t) ((exp + 1) << 10));
    return (uint16_t) (sign | (uint32_t) (exp << 10) | (mant >> 13));
}

// Fill a synthetic Q4S Section 4 slab body with valid fp16 scales and random payloads.
struct SyntheticSlab {
    std::vector<uint8_t> body;
    core::Q4sExpertMeta meta{};
    core::Q4sBlobHeader hdr{};
    std::vector<uint8_t> prefixed;  // [256-B Q4sBlobHeader | body]
};

SyntheticSlab make_synthetic_slab(int gu_code, int dn_code, int D, int I, bool has_sxd,
                                  uint32_t layer, uint32_t expert, std::mt19937& rng) {
    SyntheticSlab out;
    const uint32_t gu_off = has_sxd ? (uint32_t) (2 * I) : 0u;
    const uint32_t gu_sb = (uint32_t) ((size_t) (2 * I) * (size_t) D / 256);
    const uint32_t dn_sb = (uint32_t) ((size_t) D * (size_t) I / 256);
    const uint32_t gu_sbb = (uint32_t) strata::q4lite::sb_bytes(gu_code);
    const uint32_t dn_sbb = (uint32_t) strata::q4lite::sb_bytes(dn_code);
    const uint32_t dn_off = gu_off + gu_sb * gu_sbb;
    const uint32_t raw_bytes = dn_off + dn_sb * dn_sbb;
    // Pad up to 256-byte alignment (mirrors real 16 KiB padded Section 4 slabs, kept compact for fast tests).
    const uint32_t body_bytes = (raw_bytes + 255u) & ~255u;

    out.body.assign(body_bytes, 0u);
    std::uniform_real_distribution<float> sxd_dist(0.5f, 3.0f);
    std::uniform_real_distribution<float> scale_dist(0.02f, 0.35f);
    std::uniform_int_distribution<int> byte_dist(0, 255);
    std::uniform_int_distribution<int> u_dist(1, 255);

    if (has_sxd) {
        for (int r = 0; r < I; ++r) {
            const uint16_t h = float_to_half_pos(sxd_dist(rng));
            out.body[(size_t) 2 * r] = (uint8_t) (h & 0xFFu);
            out.body[(size_t) 2 * r + 1] = (uint8_t) (h >> 8);
        }
    }

    auto fill_matrix = [&](uint32_t off, uint32_t nsb, uint32_t sbb, int code) {
        for (uint32_t sb = 0; sb < nsb; ++sb) {
            uint8_t* blk = out.body.data() + off + (size_t) sb * sbb;
            const uint16_t dh = float_to_half_pos(scale_dist(rng));
            blk[0] = (uint8_t) (dh & 0xFFu);
            blk[1] = (uint8_t) (dh >> 8);
            blk[2] = (uint8_t) u_dist(rng);
            blk[3] = (uint8_t) u_dist(rng);
            blk[4] = (uint8_t) u_dist(rng);
            blk[5] = (uint8_t) u_dist(rng);
            for (uint32_t b = 6; b < sbb; ++b)
                blk[b] = (uint8_t) (code == 1 ? (byte_dist(rng) % 243) : byte_dist(rng));
        }
    };
    fill_matrix(gu_off, gu_sb, gu_sbb, gu_code);
    fill_matrix(dn_off, dn_sb, dn_sbb, dn_code);

    out.meta.gu_code = (uint8_t) gu_code;
    out.meta.dn_code = (uint8_t) dn_code;
    out.meta.flags = has_sxd ? core::kQ4sFlagHasSxd : 0u;
    out.meta.dn_off = dn_off;
    out.meta.body_bytes = body_bytes;
    out.meta.sxd_off = has_sxd ? 0 : -1;
    out.meta.gu_off = gu_off;

    out.hdr = core::make_q4s_blob_header(out.meta, layer, expert);

    out.prefixed.resize(core::kQ4sHeaderBytes + body_bytes, 0u);
    std::memcpy(out.prefixed.data(), &out.hdr, sizeof(out.hdr));
    std::memcpy(out.prefixed.data() + core::kQ4sHeaderBytes, out.body.data(), body_bytes);
    return out;
}

// Reference forward for both has_sxd == true (calls q4_moe_cpu.cpp::expert_forward directly)
// and has_sxd == false (sxd_off == -1, no / S_xd divide, matching MTP.strata).
void reference_q4s_forward(const SyntheticSlab& slab, int D, int I, const float* x_rot, float* ye) {
    if (slab.meta.sxd_off >= 0) {
        q4c::ExpertSlab e{};
        e.body = slab.body.data();
        e.gu_code = slab.meta.gu_code;
        e.dn_code = slab.meta.dn_code;
        e.dn_off = slab.meta.dn_off;
        q4c::expert_forward(e, D, I, x_rot, /*lim=*/0.0f, /*post_silu=*/false, /*q8=*/false, ye);
        return;
    }
    const int gu_sbb = strata::q4lite::sb_bytes(slab.meta.gu_code);
    const int dn_sbb = strata::q4lite::sb_bytes(slab.meta.dn_code);
    const size_t gu_row_bytes = (size_t) (D / 256) * (size_t) gu_sbb;
    const size_t dn_row_bytes = (size_t) (I / 256) * (size_t) dn_sbb;
    const uint8_t* w_gu = slab.body.data() + slab.meta.gu_off;
    const uint8_t* w_dn = slab.body.data() + slab.meta.dn_off;
    std::vector<float> act((size_t) I);
    for (int r = 0; r < I; ++r) {
        const float g = q4c::dot_row(slab.meta.gu_code, w_gu + (size_t) r * gu_row_bytes, D, x_rot);
        const float u = q4c::dot_row(slab.meta.gu_code, w_gu + (size_t) (I + r) * gu_row_bytes, D, x_rot);
        act[(size_t) r] = strata::q4lite::q4_swiglu(g, u, 0.0f, 0);
    }
    q4c::fwht128(act.data(), act.data(), I);
    for (int r = 0; r < D; ++r) {
        ye[r] = q4c::dot_row(slab.meta.dn_code, w_dn + (size_t) r * dn_row_bytes, I, act.data());
    }
}

bool check_0ulp(const char* label, const float* got, const float* ref, int n) {
    for (int i = 0; i < n; ++i) {
        uint32_t bg = 0, br = 0;
        std::memcpy(&bg, got + i, 4);
        std::memcpy(&br, ref + i, 4);
        if (bg != br) {
            std::fprintf(stderr, "FAIL %s: index %d got %.9g (0x%08x) != ref %.9g (0x%08x)\n",
                         label, i, got[i], bg, ref[i], br);
            return false;
        }
    }
    return true;
}

bool test_layout_v6_and_v5() {
    // 1a. Verify v5 without hadamard.txt still FAILS (non-regression of line 610 fix).
    {
        TempDir dir("q4s_v5_neg");
        cpu::NativeFmt f8{};
        std::string ferr;
        if (!cpu::native_fmt(8, 8, cpu::H, cpu::FF, f8, ferr)) {
            std::fprintf(stderr, "FAIL test_layout_v6_and_v5: native_fmt(Q8_0) failed: %s\n", ferr.c_str());
            return false;
        }
        std::ofstream f(dir.path / "native_experts.txt");
        f << "# strata native experts v5 (n_expert 4)\n";
        f << "0 8 8 0 " << f8.bytes << "\n";
        f.close();
        std::string err;
        const bool ok = cpu::expert_layout_load(dir.path.string(), 1, 4, err);
        if (ok) {
            std::fprintf(stderr, "FAIL test_layout_v6_and_v5: v5 pack without hadamard.txt unexpectedly succeeded\n");
            return false;
        }
        if (err.find("hadamard.txt") == std::string::npos) {
            std::fprintf(stderr, "FAIL test_layout_v6_and_v5: v5 error missing 'hadamard.txt': %s\n", err.c_str());
            return false;
        }
    }

    // 1a'. A v6 header without any `sk` line (CRLF line ends too) is refused, as an engine without Q4S refuses v6.
    {
        TempDir dir("q4s_v6_nosk");
        cpu::NativeFmt f8{};
        std::string ferr;
        if (!cpu::native_fmt(8, 8, cpu::H, cpu::FF, f8, ferr)) {
            std::fprintf(stderr, "FAIL test_layout_v6_and_v5: native_fmt(Q8_0) failed: %s\n", ferr.c_str());
            return false;
        }
        std::ofstream f(dir.path / "native_experts.txt", std::ios::binary);
        f << "# strata native experts v6 (n_expert 4)\r\n";
        f << "0 8 8 0 " << f8.bytes << "\r\n";
        f.close();
        std::ofstream(dir.path / "hadamard.txt").close();
        std::string err;
        if (cpu::expert_layout_load(dir.path.string(), 1, 4, err) || err.find("v6") == std::string::npos) {
            std::fprintf(stderr, "FAIL test_layout_v6_and_v5: a v6 pack without sk lines was not refused (%s)\n", err.c_str());
            return false;
        }
    }

    // 1b. Verify v6 `sk` parsing without hadamard.txt.
    const bool geom_ok = (cpu::H % 256) == 0 && (cpu::FF % 256) == 0;
    {
        TempDir dir("q4s_v6_ok");
        const int64_t n_layers = 2, n_expert = 4;
        std::vector<core::Q4sExpertMeta> want((size_t) (n_layers * n_expert));
        {
            std::ofstream f(dir.path / "native_experts.txt");
            f << "# strata native experts v6 (n_expert 4)\n";
            for (int64_t l = 0; l < n_layers; ++l) {
                for (int64_t e = 0; e < n_expert; ++e) {
                    const int idx = (int) (l * n_expert + e);
                    const int gc = (idx % 8) + 1;
                    const int dc = ((idx + 3) % 8) + 1;
                    // Vary sxd_off: e==0 omitted (defaults to 0), e==1 explicit 0, e==2 explicit -1, e==3 explicit 0
                    const int32_t sxd_off = (e == 2) ? -1 : 0;
                    const uint32_t gu_off = (sxd_off >= 0) ? (uint32_t) (2 * cpu::FF) : 0u;
                    const uint32_t gu_sb = (uint32_t) ((size_t) (2 * cpu::FF) * (size_t) cpu::H / 256);
                    const uint32_t dn_sb = (uint32_t) ((size_t) cpu::H * (size_t) cpu::FF / 256);
                    const uint32_t dn_off = gu_off + gu_sb * (uint32_t) strata::q4lite::sb_bytes(gc);
                    const uint32_t raw = dn_off + dn_sb * (uint32_t) strata::q4lite::sb_bytes(dc);
                    const uint32_t body_bytes = ((raw + 16383u) / 16384u) * 16384u;

                    want[(size_t) idx].gu_code = (uint8_t) gc;
                    want[(size_t) idx].dn_code = (uint8_t) dc;
                    want[(size_t) idx].flags = (sxd_off >= 0) ? core::kQ4sFlagHasSxd : 0u;
                    want[(size_t) idx].dn_off = dn_off;
                    want[(size_t) idx].body_bytes = body_bytes;
                    want[(size_t) idx].sxd_off = sxd_off;
                    want[(size_t) idx].gu_off = gu_off;

                    if (e == 0) {
                        f << "sk " << l << " " << e << " " << gc << " " << dc << " " << dn_off << " " << body_bytes << "\n";
                    } else {
                        f << "sk " << l << " " << e << " " << gc << " " << dc << " " << dn_off << " " << body_bytes
                          << " " << sxd_off << "\n";
                    }
                }
            }
        }
        std::string err;
        const bool ok = cpu::expert_layout_load(dir.path.string(), n_layers, n_expert, err);
        if (!geom_ok) {
            if (ok) {
                std::fprintf(stderr, "FAIL test_layout_v6: expected rejection for non-256-aligned geometry H=%d FF=%d\n",
                             cpu::H, cpu::FF);
                return false;
            }
            if (err.find("hadamard.txt") != std::string::npos) {
                std::fprintf(stderr, "FAIL test_layout_v6: v6 falsely demanded hadamard.txt: %s\n", err.c_str());
                return false;
            }
            std::printf("test_layout_v6: geometry H=%d FF=%d rejected cleanly (%s)\n", cpu::H, cpu::FF, err.c_str());
            return true;
        }
        if (!ok) {
            std::fprintf(stderr, "FAIL test_layout_v6: expert_layout_load failed: %s\n", err.c_str());
            return false;
        }
        const cpu::ExpertLayout& L = cpu::expert_layout();
        if (!L.sk || !L.native || L.version != 6 || L.n_layers != n_layers || L.n_expert != n_expert) {
            std::fprintf(stderr, "FAIL test_layout_v6: header fields mismatch (sk=%d native=%d ver=%d)\n",
                         (int) L.sk, (int) L.native, L.version);
            return false;
        }
        uint64_t expected_total = 0;
        uint64_t expected_max_blob = 0;
        for (int64_t l = 0; l < n_layers; ++l) {
            uint64_t layer_max = 0;
            if (L.fmt[(size_t) l].gu_type != core::kNativeTypeQ4s || L.fmt[(size_t) l].d_type != core::kNativeTypeQ4s) {
                std::fprintf(stderr, "FAIL test_layout_v6: layer %lld fmt types not kNativeTypeQ4s\n", (long long) l);
                return false;
            }
            for (int64_t e = 0; e < n_expert; ++e) {
                const size_t idx = (size_t) (l * n_expert + e);
                const auto* m = L.q4s_meta_of(l, e);
                if (m == nullptr || m->gu_code != want[idx].gu_code || m->dn_code != want[idx].dn_code ||
                    m->dn_off != want[idx].dn_off || m->body_bytes != want[idx].body_bytes ||
                    m->sxd_off != want[idx].sxd_off || m->gu_off != want[idx].gu_off ||
                    m->flags != want[idx].flags) {
                    std::fprintf(stderr, "FAIL test_layout_v6: meta mismatch at (%lld, %lld)\n", (long long) l, (long long) e);
                    return false;
                }
                const uint64_t eb = core::kQ4sHeaderBytes + want[idx].body_bytes;
                if (L.blob_bytes(l, e) != eb) {
                    std::fprintf(stderr, "FAIL test_layout_v6: blob_bytes(%lld,%lld) got %llu want %llu\n",
                                 (long long) l, (long long) e, (unsigned long long) L.blob_bytes(l, e), (unsigned long long) eb);
                    return false;
                }
                if (L.blob_offset(l, e) != expected_total) {
                    std::fprintf(stderr, "FAIL test_layout_v6: blob_offset(%lld,%lld) mismatch\n", (long long) l, (long long) e);
                    return false;
                }
                expected_total += eb;
                if (eb > layer_max) layer_max = eb;
            }
            if (L.blob_bytes(l) != layer_max) {
                std::fprintf(stderr, "FAIL test_layout_v6: layer-max blob_bytes(%lld) got %llu want %llu\n",
                             (long long) l, (unsigned long long) L.blob_bytes(l), (unsigned long long) layer_max);
                return false;
            }
            if (layer_max > expected_max_blob) expected_max_blob = layer_max;
        }
        if (L.total != expected_total || L.max_blob != expected_max_blob) {
            std::fprintf(stderr, "FAIL test_layout_v6: total/max_blob mismatch\n");
            return false;
        }
    }

    // 1c. Incomplete v6 pack (missing one expert) must fail cleanly.
    {
        TempDir dir("q4s_v6_incomplete");
        {
            std::ofstream f(dir.path / "native_experts.txt");
            f << "# strata native experts v6 (n_expert 2)\n";
            f << "sk 0 0 4 4 1024 4096 0\n";
            // (0, 1) intentionally omitted
        }
        std::string err;
        if (cpu::expert_layout_load(dir.path.string(), 1, 2, err)) {
            std::fprintf(stderr, "FAIL test_layout_v6: incomplete v6 pack unexpectedly succeeded\n");
            return false;
        }
    }
    return true;
}

bool test_header_and_blob_parts() {
    std::mt19937 rng(20261209u);
    for (int sxd_case = 0; sxd_case < 2; ++sxd_case) {
        const bool has_sxd = (sxd_case == 0);
        const SyntheticSlab slab = make_synthetic_slab(4, 6, 512, 256, has_sxd, 7u, 19u, rng);
        if (slab.hdr.magic != core::kQ4sBlobMagic || slab.hdr.gu_code != 4 || slab.hdr.dn_code != 6 ||
            slab.hdr.dn_off != slab.meta.dn_off || slab.hdr.body_bytes != slab.meta.body_bytes ||
            slab.hdr.layer != 7u || slab.hdr.expert != 19u) {
            std::fprintf(stderr, "FAIL test_header_and_blob_parts: header field mismatch\n");
            return false;
        }
        if (has_sxd && ((slab.hdr.flags & core::kQ4sFlagHasSxd) == 0 || slab.hdr.sxd_off != 0 || slab.hdr.gu_off != 512u)) {
            std::fprintf(stderr, "FAIL test_header_and_blob_parts: sxd_off=0 flags/gu_off mismatch\n");
            return false;
        }
        if (!has_sxd && ((slab.hdr.flags & core::kQ4sFlagHasSxd) != 0 || slab.hdr.sxd_off != -1 || slab.hdr.gu_off != 0u)) {
            std::fprintf(stderr, "FAIL test_header_and_blob_parts: sxd_off=-1 flags/gu_off mismatch\n");
            return false;
        }
        // Simulate 2-part BlobPart assembly: Part 0 = 256-B header at offset 0, Part 1 = body at offset 256.
        struct Part { const uint8_t* ptr; size_t at; size_t n; };
        const Part parts[2] = {
            {reinterpret_cast<const uint8_t*>(&slab.hdr), 0u, core::kQ4sHeaderBytes},
            {slab.body.data(), core::kQ4sHeaderBytes, slab.body.size()},
        };
        std::vector<uint8_t> assembled(core::kQ4sHeaderBytes + slab.body.size(), 0xAAu);
        for (const Part& p : parts) std::memcpy(assembled.data() + p.at, p.ptr, p.n);
        if (assembled != slab.prefixed) {
            std::fprintf(stderr, "FAIL test_header_and_blob_parts: 2-part assembly != contiguous prefixed blob\n");
            return false;
        }
    }
    return true;
}

bool test_pool_q4s_parity() {
    std::mt19937 rng(0x51345331u);
    std::uniform_real_distribution<float> x_dist(-2.5f, 2.5f);

    // 3a. Verify native_quant_act matches q4lite::cpu::fwht128 bit-for-bit.
    {
        cpu::NativeFmt fmt{};
        std::string ferr;
        if (!cpu::native_fmt(core::kNativeTypeQ4s, core::kNativeTypeQ4s, 512, 256, fmt, ferr)) {
            std::fprintf(stderr, "FAIL test_pool_q4s_parity: native_fmt(Q4S, 512, 256) failed: %s\n", ferr.c_str());
            return false;
        }
        if (fmt.act_bytes != 512u * sizeof(float) || fmt.h_bytes != 256u * sizeof(float)) {
            std::fprintf(stderr, "FAIL test_pool_q4s_parity: unexpected act_bytes/h_bytes\n");
            return false;
        }
        std::vector<float> x(512), got(512), ref(512);
        for (float& v : x) v = x_dist(rng);
        cpu::native_quant_act(fmt, x.data(), got.data());
        q4c::fwht128(x.data(), ref.data(), 512);
        if (!check_0ulp("native_quant_act(Q4S)", got.data(), ref.data(), 512)) return false;
    }

    // Build a 4-worker pool (exercises multi-threaded row slicing & dep/two-phase barriers).
    cpu::ExpertPool pool(4, /*skip_first=*/false);

    // 3b. Exhaustive 8-code sweep (codes 1..8), both sxd_off = 0 and sxd_off = -1,
    //     across nt = 1, 3, 7, testing both zero-copy (j.q4s != nullptr) and prefixed (j.q4s == nullptr).
    const int D = 512, I = 256;
    cpu::NativeFmt fmt{};
    std::string ferr;
    if (!cpu::native_fmt(core::kNativeTypeQ4s, core::kNativeTypeQ4s, D, I, fmt, ferr)) {
        std::fprintf(stderr, "FAIL test_pool_q4s_parity: native_fmt(512, 256) failed: %s\n", ferr.c_str());
        return false;
    }

    const int nts[] = {1, 3, 7};
    for (int nt : nts) {
        std::vector<std::vector<float>> x_raw((size_t) nt, std::vector<float>((size_t) D));
        std::vector<std::vector<float>> x_rot((size_t) nt, std::vector<float>((size_t) D));
        for (int t = 0; t < nt; ++t) {
            for (float& v : x_raw[(size_t) t]) v = x_dist(rng);
            cpu::native_quant_act(fmt, x_raw[(size_t) t].data(), x_rot[(size_t) t].data());
        }

        for (int sxd_case = 0; sxd_case < 2; ++sxd_case) {
            const bool has_sxd = (sxd_case == 0);
            // 8 experts covering all 8 gu_code and all 8 dn_code values in one multi-expert batch.
            std::vector<SyntheticSlab> slabs(8);
            std::vector<cpu::ExpertJobMulti> jobs(8);
            std::vector<std::vector<float>> outs((size_t) (8 * nt), std::vector<float>((size_t) D, -999.0f));
            for (int e = 0; e < 8; ++e) {
                const int gc = e + 1;
                const int dc = (sxd_case == 0) ? gc : ((e + 3) % 8) + 1;
                slabs[(size_t) e] = make_synthetic_slab(gc, dc, D, I, has_sxd, 0u, (uint32_t) e, rng);
                const bool zero_copy = ((e & 1) == 0);
                jobs[(size_t) e].blob = zero_copy ? slabs[(size_t) e].body.data() : slabs[(size_t) e].prefixed.data();
                jobs[(size_t) e].q4s = zero_copy ? &slabs[(size_t) e].hdr : nullptr;
                jobs[(size_t) e].nt = nt;
                for (int t = 0; t < nt; ++t) {
                    jobs[(size_t) e].nact[t] = x_rot[(size_t) t].data();
                    jobs[(size_t) e].out[t] = outs[(size_t) (e * nt + t)].data();
                }
            }
            pool.run_split_multi_native(fmt, jobs.data(), 8);

            std::vector<float> ref((size_t) D);
            for (int e = 0; e < 8; ++e) {
                for (int t = 0; t < nt; ++t) {
                    reference_q4s_forward(slabs[(size_t) e], D, I, x_rot[(size_t) t].data(), ref.data());
                    char label[128];
                    std::snprintf(label, sizeof label, "D=%d I=%d nt=%d sxd=%d code=%d/%d zc=%d tok=%d",
                                  D, I, nt, has_sxd ? 0 : -1,
                                  (int) slabs[(size_t) e].meta.gu_code,
                                  (int) slabs[(size_t) e].meta.dn_code,
                                  (e & 1) == 0 ? 1 : 0, t);
                    if (!check_0ulp(label, outs[(size_t) (e * nt + t)].data(), ref.data(), D)) return false;
                }
            }
        }
    }

    // 3c. Full Qwen4-35B-A3B dimensions (D=2048, I=512) when supported by compiled geometry.
    if (cpu::H >= 2048 && cpu::FF >= 512) {
        const int Dq = 2048, Iq = 512, nt = 5;
        cpu::NativeFmt fq{};
        std::string ferrq;
        if (!cpu::native_fmt(core::kNativeTypeQ4s, core::kNativeTypeQ4s, Dq, Iq, fq, ferrq)) {
            std::fprintf(stderr, "FAIL test_pool_q4s_parity: native_fmt(2048, 512) failed: %s\n", ferrq.c_str());
            return false;
        }
        std::vector<std::vector<float>> x_raw((size_t) nt, std::vector<float>((size_t) Dq));
        std::vector<std::vector<float>> x_rot((size_t) nt, std::vector<float>((size_t) Dq));
        for (int t = 0; t < nt; ++t) {
            for (float& v : x_raw[(size_t) t]) v = x_dist(rng);
            cpu::native_quant_act(fq, x_raw[(size_t) t].data(), x_rot[(size_t) t].data());
        }
        const int pairs[4][3] = {
            {4, 4, 1},  // Balanced S4_K + sxd_off=0 (zero-copy)
            {7, 8, 1},  // Ultra E8P / S8_K + sxd_off=0 (prefixed)
            {2, 3, 0},  // Compact S2_K / S3_K + sxd_off=-1 (zero-copy)
            {5, 6, 0},  // S5_K / S6_K + sxd_off=-1 (prefixed)
        };
        std::vector<SyntheticSlab> slabs(4);
        std::vector<cpu::ExpertJobMulti> jobs(4);
        std::vector<std::vector<float>> outs((size_t) (4 * nt), std::vector<float>((size_t) Dq, -999.0f));
        for (int e = 0; e < 4; ++e) {
            slabs[(size_t) e] = make_synthetic_slab(pairs[e][0], pairs[e][1], Dq, Iq, pairs[e][2] != 0, 12u, (uint32_t) e, rng);
            const bool zero_copy = ((e & 1) == 0);
            jobs[(size_t) e].blob = zero_copy ? slabs[(size_t) e].body.data() : slabs[(size_t) e].prefixed.data();
            jobs[(size_t) e].q4s = zero_copy ? &slabs[(size_t) e].hdr : nullptr;
            jobs[(size_t) e].nt = nt;
            for (int t = 0; t < nt; ++t) {
                jobs[(size_t) e].nact[t] = x_rot[(size_t) t].data();
                jobs[(size_t) e].out[t] = outs[(size_t) (e * nt + t)].data();
            }
        }
        pool.run_split_multi_native(fq, jobs.data(), 4);

        std::vector<float> ref((size_t) Dq);
        for (int e = 0; e < 4; ++e) {
            for (int t = 0; t < nt; ++t) {
                reference_q4s_forward(slabs[(size_t) e], Dq, Iq, x_rot[(size_t) t].data(), ref.data());
                char label[128];
                std::snprintf(label, sizeof label, "Qwen4 D=2048 I=512 code=%d/%d sxd=%d tok=%d",
                              pairs[e][0], pairs[e][1], pairs[e][2] ? 0 : -1, t);
                if (!check_0ulp(label, outs[(size_t) (e * nt + t)].data(), ref.data(), Dq)) return false;
            }
        }
    }
    return true;
}

}  // namespace

int main() {
    if (!test_layout_v6_and_v5()) return 1;
    if (!test_header_and_blob_parts()) return 1;
    if (!test_pool_q4s_parity()) return 1;
    std::printf("PASS q4s_layout_cpu_test (H=%d, FF=%d, kNativeActBytes=%zu, kNativeHBytes=%zu, all 8 S_K codes 0-ULP, Q4S CPU ISA %s)\n",
                cpu::H, cpu::FF, cpu::kNativeActBytes, cpu::kNativeHBytes, cpu::q4s_cpu_isa_name());
    return 0;
}
