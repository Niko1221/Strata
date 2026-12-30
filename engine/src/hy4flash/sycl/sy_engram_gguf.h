// SPDX-License-Identifier: MIT
// sy_engram_gguf.h - Deterministic Async Engram SSD Prefetcher & FP8 E4M3 Kernels for Hy4.1-Flash GGUF Shard 2
// on Intel Arc SYCL (Windows FILE_FLAG_OVERLAPPED & Linux pread):
//   * Strict full SHA-256 verification locking Hy4.1 Shard 2 (653156720fd560fe...) and rejecting the exact-same-size
//     Hy4.0 Shard 2 trap (ecd6a0ecd7f258b1...) with a fast (size, mtime) verification stamp sidecar.
//   * Direct GGUF Shard-2 F8_E4M3(43) reader (per_layer_token_embd.weight, 96 B/row):
//       - Auto-pins Shard 2 in host RAM ONLY when host available RAM >= 192 GiB.
//       - Otherwise NVMe/SSD + 4 KiB page-coalesced reads + 256K-row LRU cache.
//   * Deterministic 2-token chunk carry (prev2[2]) with save_carry() / restore_carry() for speculative rewind.
//   * Priority layer ordering (1 -> 11 -> 21 -> 31) and generation-counter cancel on rewind / STOP.
//   * Exact OCP FP8 E4M3FN device decode + RMSNorm96 (kEngramEps = 1.1920929e-7f) + fused [T][5][3072] engram_apply_gguf.
#pragma once
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <future>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#include "strata/artifact/gguf_reader.hpp"
#include "sy_common.h"
#include "sy_gguf_loader.h"
#include "sy_gguf_tables.hpp"
#include "sy_kernels.h"

namespace hy4s {

static constexpr const char* kHy41Shard2Sha256 = "653156720fd560fea0f2c9b9cd5d25bef4b6946008d8624709e88bd3ad693ae3";
static constexpr const char* kHy40Shard2TrapSha256 = "ecd6a0ecd7f258b1ee9211bf566261ae33efc1743ad40f58cb5004cf7b051839";
static constexpr uint64_t kHy41Shard2ExpectedBytes = 63360616128ull;
static constexpr float kEngramEps = 1.1920929e-7f;          // FLT_EPSILON: lookup_per_head_norms & unified_rmsnorm (value)
static constexpr float kEngramKeyQueryEps = 0.0078125f;     // 2^-7 (BF16 eps): norm_key & norm_query per Transformers PR #50903 / SGLang
static constexpr int32_t kEngramImagePadTok = 120120;
static constexpr int32_t kEngramVideoPadTok = 120124;

// -----------------------------------------------------------------------------
// Cleanroom FIPS 180-4 SHA-256 Implementation (zero external crypto dependency)
// -----------------------------------------------------------------------------
namespace sha256_impl {

struct Ctx {
    uint32_t h[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u
    };
    uint64_t total_bits = 0;
    uint8_t buf[64] = {};
    size_t buf_len = 0;
};

inline uint32_t rotr32(uint32_t x, uint32_t n) { return (x >> n) | (x << (32u - n)); }

inline void compress(Ctx& c, const uint8_t blk[64]) {
    static constexpr uint32_t K[64] = {
        0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
        0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
        0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
        0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
        0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
        0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
        0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
        0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
    };
    uint32_t w[64];
    for (int i = 0; i < 16; ++i) {
        w[i] = (static_cast<uint32_t>(blk[4 * i]) << 24) |
               (static_cast<uint32_t>(blk[4 * i + 1]) << 16) |
               (static_cast<uint32_t>(blk[4 * i + 2]) << 8) |
               static_cast<uint32_t>(blk[4 * i + 3]);
    }
    for (int i = 16; i < 64; ++i) {
        const uint32_t s0 = rotr32(w[i - 15], 7) ^ rotr32(w[i - 15], 18) ^ (w[i - 15] >> 3);
        const uint32_t s1 = rotr32(w[i - 2], 17) ^ rotr32(w[i - 2], 19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = c.h[0], b = c.h[1], cc = c.h[2], d = c.h[3];
    uint32_t e = c.h[4], f = c.h[5], g = c.h[6], hh = c.h[7];
    for (int i = 0; i < 64; ++i) {
        const uint32_t S1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
        const uint32_t ch = (e & f) ^ ((~e) & g);
        const uint32_t t1 = hh + S1 + ch + K[i] + w[i];
        const uint32_t S0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
        const uint32_t maj = (a & b) ^ (a & cc) ^ (b & cc);
        const uint32_t t2 = S0 + maj;
        hh = g; g = f; f = e; e = d + t1;
        d = cc; cc = b; b = a; a = t1 + t2;
    }
    c.h[0] += a; c.h[1] += b; c.h[2] += cc; c.h[3] += d;
    c.h[4] += e; c.h[5] += f; c.h[6] += g; c.h[7] += hh;
}

inline void update(Ctx& c, const uint8_t* data, size_t len) {
    c.total_bits += static_cast<uint64_t>(len) * 8ull;
    size_t pos = 0;
    if (c.buf_len > 0) {
        const size_t take = std::min(64 - c.buf_len, len);
        std::memcpy(c.buf + c.buf_len, data, take);
        c.buf_len += take;
        pos += take;
        if (c.buf_len == 64) {
            compress(c, c.buf);
            c.buf_len = 0;
        }
    }
    while (pos + 64 <= len) {
        compress(c, data + pos);
        pos += 64;
    }
    if (pos < len) {
        c.buf_len = len - pos;
        std::memcpy(c.buf, data + pos, c.buf_len);
    }
}

inline std::string finish_hex(Ctx& c) {
    uint8_t pad[128] = {};
    pad[0] = 0x80u;
    const size_t rem = c.buf_len;
    const size_t pad_len = (rem < 56) ? (56 - rem) : (120 - rem);
    const uint64_t bits = c.total_bits;
    update(c, pad, pad_len);
    uint8_t len_be[8];
    for (int i = 0; i < 8; ++i) len_be[i] = static_cast<uint8_t>((bits >> (56 - 8 * i)) & 0xFFu);
    update(c, len_be, 8);
    static const char* hex = "0123456789abcdef";
    std::string out(64, '0');
    for (int i = 0; i < 8; ++i) {
        for (int j = 0; j < 8; ++j) {
            out[static_cast<size_t>(i * 8 + j)] = hex[(c.h[i] >> (28 - 4 * j)) & 0xFu];
        }
    }
    return out;
}

inline std::string hash_bytes_hex(const uint8_t* data, size_t len) {
    Ctx c;
    update(c, data, len);
    return finish_hex(c);
}

inline bool hash_file_hex(const std::string& path, std::string& hex_out, std::string& err) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) {
        err = "cannot open file for SHA-256 verification: " + path;
        return false;
    }
    Ctx c;
    std::vector<uint8_t> buf(8u << 20);  // 8 MiB streaming buffer
    for (;;) {
        const size_t n = std::fread(buf.data(), 1, buf.size(), f);
        if (n > 0) update(c, buf.data(), n);
        if (n < buf.size()) {
            if (std::ferror(f)) {
                std::fclose(f);
                err = "I/O error while hashing " + path;
                return false;
            }
            break;
        }
    }
    std::fclose(f);
    hex_out = finish_hex(c);
    return true;
}

}  // namespace sha256_impl

// Verify Shard 2 integrity against Hy4.1 SHA-256 (and explicitly reject the same-size Hy4.0 trap!).
// Uses a tiny sidecar stamp `<shard2>.hy41.sha256.ok` keyed by (file_size, mtime_sec) to skip re-reading 63 GB on repeat runs.
inline bool verify_hy41_shard2_sha256(const std::string& shard2_path, std::string& err) {
    std::error_code ec;
    const uint64_t fsz = std::filesystem::file_size(shard2_path, ec);
    if (ec || fsz == 0) {
        err = "cannot stat Shard 2: " + shard2_path;
        return false;
    }
    const auto ftime = std::filesystem::last_write_time(shard2_path, ec);
    const int64_t mtime_ticks = ec ? 0 : static_cast<int64_t>(ftime.time_since_epoch().count());

    // Optional bypass strictly for unit/synthetic tests (never set in production)
    const char* skip_env = std::getenv("HY4S_SKIP_SHARD2_SHA");
    if (skip_env && skip_env[0] == '1') return true;

    // Check fast verification stamp sidecar
    const std::string stamp_path = shard2_path + ".hy41.sha256.ok";
    {
        std::ifstream sf(stamp_path);
        std::string saved_sha;
        uint64_t saved_sz = 0;
        int64_t saved_mt = 0;
        if (sf >> saved_sha >> saved_sz >> saved_mt) {
            if (saved_sha == kHy41Shard2Sha256 && saved_sz == fsz && saved_mt == mtime_ticks) {
                return true;
            }
        }
    }

    fprintf(stderr, "[engram-gguf] verifying full SHA-256 of Shard 2 (%.2f GiB, one-time check)...\n",
            static_cast<double>(fsz) / 1073741824.0);
    std::string digest;
    if (!sha256_impl::hash_file_hex(shard2_path, digest, err)) return false;

    if (digest == kHy40Shard2TrapSha256) {
        err = "WRONG ENGRAM SHARD 2 DETECTED: this file is Hy4.0 Shard 2 (SHA-256 " + digest +
              "), which has the exact same 63,360,616,128-byte size as Hy4.1 Shard 2 but incompatible weights! "
              "Please supply AngelSlim/Hy4.1-flash-GGUF Shard 2 (expected SHA-256 " +
              std::string(kHy41Shard2Sha256) + ").";
        return false;
    }
    if (digest != kHy41Shard2Sha256) {
        err = "Engram Shard 2 SHA-256 mismatch: got " + digest + ", expected Hy4.1 " +
              std::string(kHy41Shard2Sha256) + " (file may be corrupted or mismatched)";
        return false;
    }

    // Write verification stamp (best-effort; read-only media is fine)
    if (std::ofstream wf(stamp_path); wf.good()) {
        wf << digest << " " << fsz << " " << mtime_ticks << "\n";
    }
    fprintf(stderr, "[engram-gguf] Shard 2 SHA-256 verified OK (%s)\n", digest.c_str());
    return true;
}

// -----------------------------------------------------------------------------
// Exact OCP FP8 E4M3FN Decode & Hy4.1 Engram Device Kernels
// -----------------------------------------------------------------------------
inline float fp8_e4m3_to_f32_dev(uint8_t b) {
    const uint32_t sign = (static_cast<uint32_t>(b) & 0x80u) << 24;
    const uint32_t exp  = (static_cast<uint32_t>(b) >> 3) & 0x0Fu;
    const uint32_t man  = static_cast<uint32_t>(b) & 0x07u;
    if (exp == 0u) {
        if (man == 0u) return sycl::bit_cast<float>(sign);
        // Subnormal: (-1)^s * 2^(-6) * (man / 8) = man * 2^(-9)
        const float mag = static_cast<float>(man) * (1.0f / 512.0f);
        return (sign != 0u) ? -mag : mag;
    }
    if (exp == 15u && man == 7u) return 0.0f;  // OCP E4M3FN NaN -> safe 0
    const uint32_t fexp = (exp + 120u) << 23;  // 127 - 7 = 120
    const uint32_t fman = man << 20;
    return sycl::bit_cast<float>(sign | fexp | fman);
}

inline size_t engram_table_row_bytes(uint32_t gtype) {
    switch (gtype) {
        case 43u: return 96u;   // F8_E4M3 (96 x 1 B)
        case 30u: return 192u;  // BF16 (96 x 2 B)
        case 20u: return 54u;   // IQ4_NL (3 x 18 B)
        case 8u:  return 102u;  // Q8_0 (3 x 34 B)
        case 1u:  return 192u;  // F16 (96 x 2 B)
        case 0u:  return 384u;  // F32 (96 x 4 B)
        default:  return 0u;
    }
}

inline const char* engram_table_type_name(uint32_t gtype) {
    switch (gtype) {
        case 43u: return "F8_E4M3";
        case 30u: return "BF16";
        case 20u: return "IQ4_NL";
        case 8u:  return "Q8_0";
        case 1u:  return "F16";
        case 0u:  return "F32";
        default:  return "UNKNOWN";
    }
}

// Decode [T][16][row_bytes] Engram rows (F8_E4M3(43), BF16(30), IQ4_NL(20), Q8_0(8), F16(1), F32(0))
// -> RMSNorm96 (kEngramEps) * lookup_norm[16][96] * valid[T][16] -> half[T][1536]
template <uint32_t GTYPE>
inline void k_engram_rows_gguf_t(const uint8_t* raw, const float* lnw /*[16][96]*/,
                                 const uint8_t* valid /*[T][16]*/, half* r, int T,
                                 const int8_t* iq4nl) {
    constexpr size_t RB = (GTYPE == 43u) ? 96u
                        : (GTYPE == 30u) ? 192u
                        : (GTYPE == 20u) ? 54u
                        : (GTYPE == 8u)  ? 102u
                        : (GTYPE == 1u)  ? 192u
                                         : 384u;
    Q().parallel_for(NR(T, 512), [=](sycl::nd_item<1> it) REQD_SG32 {
        const int t = static_cast<int>(it.get_group(0));
        const int c = static_cast<int>(it.get_local_id(0)) >> 5;     // 0..15
        const int lane = static_cast<int>(it.get_local_id(0)) & 31;  // 0..31
        const uint8_t* row = raw + (static_cast<size_t>(t) * 16 + c) * RB;
        float v[3], ss = 0.0f;
#pragma unroll
        for (int j = 0; j < 3; ++j) {
            const int k = lane + 32 * j;
            if constexpr (GTYPE == 43u) {
                v[j] = fp8_e4m3_to_f32_dev(row[k]);
            } else if constexpr (GTYPE == 30u) {
                v[j] = sycl::bit_cast<float>(static_cast<uint32_t>(ld16(row + 2 * k)) << 16);
            } else if constexpr (GTYPE == 20u) {
                const uint8_t* blk = row + static_cast<size_t>(j) * 18;
                const float d = h2f_bits(ld16(blk));
                const uint32_t nib = (lane < 16) ? (blk[2 + lane] & 15u) : (blk[2 + lane - 16] >> 4);
                v[j] = d * static_cast<float>(iq4nl[nib]);
            } else if constexpr (GTYPE == 8u) {
                const uint8_t* blk = row + static_cast<size_t>(j) * 34;
                const float d = h2f_bits(ld16(blk));
                v[j] = d * static_cast<float>(static_cast<int8_t>(blk[2 + lane]));
            } else if constexpr (GTYPE == 1u) {
                v[j] = h2f_bits(ld16(row + 2 * k));
            } else {
                v[j] = reinterpret_cast<const float*>(row)[k];
            }
            ss += v[j] * v[j];
        }
        ss = sg_sum(it, ss);
        const float inv = sycl::rsqrt(ss / 96.0f + kEngramEps);
        const float vm = valid[static_cast<size_t>(t) * 16 + c] ? 1.0f : 0.0f;
#pragma unroll
        for (int j = 0; j < 3; ++j) {
            const int idx = c * 96 + lane + 32 * j;
            r[static_cast<size_t>(t) * 1536 + idx] = static_cast<half>(v[j] * inv * lnw[idx] * vm);
        }
    });
}

inline void engram_rows_fp8(const uint8_t* raw_fp8, const float* lnw /*[16][96]*/,
                            const uint8_t* valid /*[T][16]*/, half* r, int T) {
    k_engram_rows_gguf_t<43u>(raw_fp8, lnw, valid, r, T, nullptr);
}

inline void engram_rows_gguf(uint32_t table_type, const uint8_t* raw, const float* lnw /*[16][96]*/,
                             const uint8_t* valid /*[T][16]*/, half* r, int T) {
    switch (table_type) {
        case 43u: k_engram_rows_gguf_t<43u>(raw, lnw, valid, r, T, nullptr); break;
        case 30u: k_engram_rows_gguf_t<30u>(raw, lnw, valid, r, T, nullptr); break;
        case 20u: k_engram_rows_gguf_t<20u>(raw, lnw, valid, r, T, gguf_dev_tables(Q()).kvalues_iq4nl); break;
        case 8u:  k_engram_rows_gguf_t<8u>(raw, lnw, valid, r, T, nullptr); break;
        case 1u:  k_engram_rows_gguf_t<1u>(raw, lnw, valid, r, T, nullptr); break;
        case 0u:  k_engram_rows_gguf_t<0u>(raw, lnw, valid, r, T, nullptr); break;
        default:
            std::fprintf(stderr, "engram_rows_gguf: unsupported table_type %u\n", table_type);
            std::abort();
    }
}

// GGUF Engram apply: fused `engram_kv.weight` outputs layout [T][5][3072] (slices 0..3 = keys, slice 4 = value)!
// Uses kEngramKeyQueryEps (0.0078125 = 2^-7) for norm_key/norm_query and kEngramEps (1.1920929e-7) for unified value norm.
inline void engram_apply_gguf(float* x, const float* kv /*[T][5][3072]*/,
                              const float* kvb /*[5][3072]*/, const float* egate /*[4][3072]*/,
                              const float* pre_gamma /*[3072]*/, const float* hcs /*[4][3072]*/,
                              const uint8_t* valid /*[T][16]*/, int T) {
    static const float s_kq_eps = [] {
        const char* e = std::getenv("HY4S_ENGRAM_KQ_EPS");
        return (e && e[0]) ? static_cast<float>(std::atof(e)) : kEngramKeyQueryEps;
    }();
    const float kq_eps = s_kq_eps;
    Q().parallel_for(NR(static_cast<size_t>(T) * 4, 256), [=](sycl::nd_item<1> it) REQD_SG32 {
        float* sh = lmem<float, 32>(it);
        const int g = static_cast<int>(it.get_group(0));
        const int t = g >> 2, j = g & 3, tid = static_cast<int>(it.get_local_id(0));
        float* xs = x + (static_cast<size_t>(t) * NHC + j) * HID;
        const float* key = kv + (static_cast<size_t>(t) * 5 + j) * HID;
        const float* val = kv + (static_cast<size_t>(t) * 5 + 4) * HID;
        float sx = 0.0f, sk = 0.0f, sv = 0.0f;
        for (int d = tid; d < HID; d += 256) {
            const float a = xs[d];
            const float k = key[d] + kvb[j * HID + d];
            const float v = val[d] + kvb[4 * HID + d];
            sx += a * a;
            sk += k * k;
            sv += v * v;
        }
        sx = wg_sum(it, sx, sh);
        sk = wg_sum(it, sk, sh);
        sv = wg_sum(it, sv, sh);
        const float xi = sycl::rsqrt(sx / HID + kq_eps);
        const float ki = sycl::rsqrt(sk / HID + kq_eps);
        const float vi = sycl::rsqrt(sv / HID + kEngramEps);
        float dot = 0.0f;
        for (int d = tid; d < HID; d += 256) {
            const float a = xs[d];
            const float k = key[d] + kvb[j * HID + d];
            dot += (a * xi) * (k * ki) * egate[j * HID + d];
        }
        dot = wg_sum(it, dot, sh) / sycl::sqrt(static_cast<float>(HID));
        const float mag = sycl::sqrt(sycl::fmax(sycl::fabs(dot), 1e-6f));
        const float gate = sigmoidf_(dot < 0.0f ? -mag : mag);
        int anyv = 0;
        for (int c = 0; c < 16; ++c) anyv |= valid[static_cast<size_t>(t) * 16 + c] ? 1 : 0;
        const float anyf = anyv ? 1.0f : 0.0f;
        for (int d = tid; d < HID; d += 256) {
            const float v = val[d] + kvb[4 * HID + d];
            xs[d] += (v * vi * pre_gamma[d]) * (gate + hcs[j * HID + d]) * anyf;
        }
    });
}

// -----------------------------------------------------------------------------
// Exact Hy4.1 Engram Hash (with 2-token chunk carry + Tree-8 support)
// -----------------------------------------------------------------------------
struct EngramCarry {
    int32_t prev2[2] = {-1, -1};  // [pos - 2, pos - 1]
    int32_t pos = 0;
};

inline int64_t engram_map_tok(const GgufEngramMeta& m, int32_t tok) {
    if (tok < 0) return -1;
    if (m.token_map.empty()) return static_cast<int64_t>(tok);
    if (static_cast<size_t>(tok) >= m.token_map.size()) return -1;
    return static_cast<int64_t>(m.token_map[static_cast<size_t>(tok)]);
}

inline void engram_hash_gguf(const GgufEngramMeta& m, int mo, const int32_t* tok_all,
                             int p0, int T, const EngramCarry* carry,
                             uint64_t* ids_out /*[T][16]*/, uint8_t* valid_out /*[T][16]*/) {
    const int64_t pad_mapped = engram_map_tok(m, m.pad_token);
    const uint64_t pad = static_cast<uint64_t>(pad_mapped >= 0 ? pad_mapped : m.pad_token);
    const uint64_t* mul = m.layer_multipliers.data() + static_cast<size_t>(mo) * m.ngram_size;
    const uint64_t* off = m.head_offsets.data() + static_cast<size_t>(mo) * 16;
    const uint64_t* pri = m.head_vocab_sizes.data() + static_cast<size_t>(mo) * 16;

    auto fetch_prev = [&](int abs_pos) -> int32_t {
        if (abs_pos < 0) return -1;
        if (carry && carry->pos == p0 && abs_pos < p0) {
            const int back = p0 - abs_pos;
            if (back == 1) return carry->prev2[1];
            if (back == 2) return carry->prev2[0];
        }
        return tok_all[abs_pos];
    };

    for (int t = 0; t < T; ++t) {
        const int abs_p = p0 + t;
        const int32_t raw_tok = tok_all[abs_p];
        const int64_t c0 = engram_map_tok(m, raw_tok);
        const bool dead = (c0 < 0);
        // Official Hy4.1 ple_mask: visual pad tokens (120120/120124) and ple_pad (120002) zero engram_output
        // while REMAINING in the n-gram shift history (`fetch_prev`) for the following 1-2 text tokens!
        const bool ple_masked = dead || (raw_tok == kEngramImagePadTok) || (raw_tok == kEngramVideoPadTok) || (raw_tok == m.pad_token);
        uint64_t toks[4] = {};
        toks[0] = dead ? pad : static_cast<uint64_t>(c0);
        for (int s = 1; s < m.ngram_size && s < 4; ++s) {
            const int32_t pt = fetch_prev(abs_p - s);
            const int64_t cs = engram_map_tok(m, pt);
            toks[s] = (cs < 0) ? pad : static_cast<uint64_t>(cs);
        }
        uint64_t rolling = toks[0] * mul[0];
        for (int o = 1; o < m.ngram_size; ++o) {
            rolling ^= toks[o] * mul[o];
            for (int h = 0; h < m.heads_per_ngram; ++h) {
                const int col = (o - 1) * m.heads_per_ngram + h;
                ids_out[static_cast<size_t>(t) * 16 + col] = (rolling % pri[col]) + off[col];
                valid_out[static_cast<size_t>(t) * 16 + col] = ple_masked ? 0u : 1u;
            }
        }
    }
}

inline void engram_hash_gguf_tree(const GgufEngramMeta& m, int mo, const int32_t* tok_all,
                                  int p0, const int32_t* tree_tok, const int8_t* tree_parent, int M,
                                  const EngramCarry* carry,
                                  uint64_t* ids_out /*[M][16]*/, uint8_t* valid_out /*[M][16]*/) {
    const int64_t pad_mapped = engram_map_tok(m, m.pad_token);
    const uint64_t pad = static_cast<uint64_t>(pad_mapped >= 0 ? pad_mapped : m.pad_token);
    const uint64_t* mul = m.layer_multipliers.data() + static_cast<size_t>(mo) * m.ngram_size;
    const uint64_t* off = m.head_offsets.data() + static_cast<size_t>(mo) * 16;
    const uint64_t* pri = m.head_vocab_sizes.data() + static_cast<size_t>(mo) * 16;

    auto fetch_hist = [&](int abs_pos) -> int32_t {
        if (abs_pos < 0) return -1;
        if (carry && carry->pos == p0 && abs_pos < p0) {
            const int back = p0 - abs_pos;
            if (back == 1) return carry->prev2[1];
            if (back == 2) return carry->prev2[0];
        }
        return tok_all[abs_pos];
    };

    for (int t = 0; t < M; ++t) {
        const int32_t raw_tok = tree_tok[t];
        const int64_t c0 = engram_map_tok(m, raw_tok);
        const bool dead = (c0 < 0);
        const bool ple_masked = dead || (raw_tok == kEngramImagePadTok) || (raw_tok == kEngramVideoPadTok) || (raw_tok == m.pad_token);
        uint64_t toks[4] = {};
        toks[0] = dead ? pad : static_cast<uint64_t>(c0);
        int cur = t;
        int hist_back = 0;
        for (int s = 1; s < m.ngram_size && s < 4; ++s) {
            int32_t pt = -1;
            if (cur >= 0) {
                const int par = static_cast<int>(tree_parent[cur]);
                if (par >= 0) {
                    pt = tree_tok[par];
                    cur = par;
                } else {
                    cur = -1;
                    hist_back = 1;
                    pt = fetch_hist(p0 - hist_back);
                }
            } else {
                ++hist_back;
                pt = fetch_hist(p0 - hist_back);
            }
            const int64_t cs = engram_map_tok(m, pt);
            toks[s] = (cs < 0) ? pad : static_cast<uint64_t>(cs);
        }
        uint64_t rolling = toks[0] * mul[0];
        for (int o = 1; o < m.ngram_size; ++o) {
            rolling ^= toks[o] * mul[o];
            for (int h = 0; h < m.heads_per_ngram; ++h) {
                const int col = (o - 1) * m.heads_per_ngram + h;
                ids_out[static_cast<size_t>(t) * 16 + col] = (rolling % pri[col]) + off[col];
                valid_out[static_cast<size_t>(t) * 16 + col] = ple_masked ? 0u : 1u;
            }
        }
    }
}

// -----------------------------------------------------------------------------
// Deterministic Async FP8 E4M3 Shard-2 Prefetcher (Windows OVERLAPPED / Linux pread)
// -----------------------------------------------------------------------------
struct GgufEngramStats {
    uint64_t lookups = 0;
    uint64_t ram_hits = 0;
    uint64_t lru_hits = 0;
    uint64_t page_reads = 0;
    uint64_t bytes_read = 0;
    uint64_t qd64_batches = 0;
    double io_seconds = 0.0;
};

class GgufEngramPrefetcher {
public:
    static constexpr size_t kRowBytes = 96;
    static constexpr size_t kLruSlots = 262144;  // 256K-row direct-mapped cache
    static constexpr uint64_t kRamPinMinAvailBytes = 192ull << 30;  // Only auto-pin full table at >= 192 GiB RAM!

    GgufEngramPrefetcher() = default;
    ~GgufEngramPrefetcher() { close(); }

    bool open(const std::string& shard2_path, const GgufEngramMeta& meta, std::string& err) {
        close();
        meta_ = meta;
        if (!meta_.valid) {
            err = "GGUF Engram metadata incomplete in trunk GGUF";
            return false;
        }

        try {
            strata::GgufFile gf2(shard2_path);
            const auto* te = gf2.find("per_layer_token_embd.weight");
            if (!te) {
                err = "Engram GGUF missing tensor 'per_layer_token_embd.weight'";
                return false;
            }
            const size_t rb = engram_table_row_bytes(te->type);
            if (rb == 0u) {
                err = "Engram per_layer_token_embd.weight has unsupported GGUF type " + std::to_string(te->type) +
                      " (expected F8_E4M3(43), BF16(30), IQ4_NL(20), Q8_0(8), F16(1), or F32(0))";
                return false;
            }
            table_type_ = te->type;
            row_bytes_ = rb;
            data_offset_ = gf2.data_start() + te->offset;
            total_rows_ = (te->shape.size() >= 2) ? te->shape[1] : meta_.total_rows;
        } catch (const std::exception& e) {
            err = std::string("Engram GGUF header parse failed: ") + e.what();
            return false;
        }

        // Strict full SHA-256 verification for 63.36 GB AngelSlim F8_E4M3 Shard 2 (rejects exact-same-size Hy4.0 trap!)
        std::error_code ec;
        const uint64_t fsz = std::filesystem::file_size(shard2_path, ec);
        file_size_ = ec ? (data_offset_ + total_rows_ * row_bytes_) : fsz;
        if (table_type_ == 43u && !ec && fsz == kHy41Shard2ExpectedBytes) {
            if (!verify_hy41_shard2_sha256(shard2_path, err)) return false;
        }

        // Check if host has sufficient free RAM -> auto-pin table in RAM; otherwise SSD + 256K LRU
        const uint64_t total_b = total_rows_ * row_bytes_;
        bool pin_ram = false;
        if (const char* env_pin = std::getenv("HY4S_ENGRAM_RAM")) {
            pin_ram = (env_pin[0] == '1');
        } else {
            const uint64_t min_avail = std::max<uint64_t>(kRamPinMinAvailBytes, total_b + (32ull << 30));
            pin_ram = (host_avail_ram_bytes() >= min_avail);
        }

        if (pin_ram) {
            FILE* f = std::fopen(shard2_path.c_str(), "rb");
            if (f) {
                try {
                    ram_table_.resize(static_cast<size_t>(total_b));
#ifdef _WIN32
                    _fseeki64(f, static_cast<long long>(data_offset_), SEEK_SET);
#else
                    fseeko(f, static_cast<off_t>(data_offset_), SEEK_SET);
#endif
                    const size_t rd = std::fread(ram_table_.data(), 1, ram_table_.size(), f);
                    std::fclose(f);
                    if (rd == ram_table_.size()) {
                        ram_pinned_ = true;
                        fprintf(stderr, "[engram-gguf] pinned %s table in RAM (%.2f GiB, %llu rows, %zu B/row)\n",
                                engram_table_type_name(table_type_),
                                static_cast<double>(total_b) / 1073741824.0,
                                static_cast<unsigned long long>(total_rows_), row_bytes_);
                    } else {
                        ram_table_.clear();
                    }
                } catch (...) {
                    std::fclose(f);
                    ram_table_.clear();
                }
            }
        }

        if (!ram_pinned_) {
#ifdef _WIN32
            hfile_ = CreateFileA(shard2_path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
                                 OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL | FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS,
                                 nullptr);
            if (hfile_ == INVALID_HANDLE_VALUE) {
                err = "CreateFileA(FILE_FLAG_OVERLAPPED) failed for " + shard2_path;
                return false;
            }
            for (size_t i = 0; i < kAsyncQd; ++i) {
                ov_events_[i] = CreateEventA(nullptr, TRUE, FALSE, nullptr);
            }
#else
            fd_ = ::open(shard2_path.c_str(), O_RDONLY);
            if (fd_ < 0) {
                err = "open() failed for " + shard2_path;
                return false;
            }
#endif
            lru_keys_.assign(kLruSlots, ~0ull);
            lru_vals_.resize(kLruSlots * row_bytes_);
            fprintf(stderr, "[engram-gguf] SSD async prefetcher ready (%s, data_start=%llu, %llu rows, %zu B/row, 256K-row LRU)\n",
                    engram_table_type_name(table_type_),
                    static_cast<unsigned long long>(data_offset_),
                    static_cast<unsigned long long>(total_rows_), row_bytes_);
        }

        open_ = true;
        reset_carry();
        return true;
    }

    void close() {
        cancel_all();
#ifdef _WIN32
        for (size_t i = 0; i < kAsyncQd; ++i) {
            if (ov_events_[i]) { CloseHandle(ov_events_[i]); ov_events_[i] = nullptr; }
        }
        if (hfile_ != INVALID_HANDLE_VALUE) { CloseHandle(hfile_); hfile_ = INVALID_HANDLE_VALUE; }
#else
        if (fd_ >= 0) { ::close(fd_); fd_ = -1; }
#endif
        ram_table_.clear();
        lru_keys_.clear();
        lru_vals_.clear();
        ram_pinned_ = false;
        open_ = false;
        table_type_ = 43u;
        row_bytes_ = kRowBytes;
    }

    bool ready() const { return open_; }
    uint32_t table_type() const { return table_type_; }
    size_t row_bytes() const { return row_bytes_; }
    const GgufEngramMeta& meta() const { return meta_; }
    const GgufEngramStats& stats() const { return stats_; }

    // 2-token chunk carry state (for clean chunk boundaries & speculative rewind)
    void reset_carry() { carry_ = EngramCarry{}; }
    EngramCarry save_carry() const { return carry_; }
    void restore_carry(const EngramCarry& c) {
        cancel_all();
        carry_ = c;
    }
    void advance_carry(const int32_t* tok_all, int new_pos) {
        carry_.pos = new_pos;
        carry_.prev2[1] = (new_pos >= 1) ? tok_all[new_pos - 1] : -1;
        carry_.prev2[0] = (new_pos >= 2) ? tok_all[new_pos - 2] : -1;
    }
    void cancel_all() {
        gen_.fetch_add(1, std::memory_order_acq_rel);
    }

    // Fetch raw Engram rows for a set of row IDs with 4 KiB page coalescing + 256K direct-mapped LRU cache.
    bool fetch_rows(const uint64_t* ids, size_t n, uint8_t* out_raw, std::string& err, uint64_t gen_expected = 0) {
        if (!open_) { err = "engram prefetcher not open"; return false; }
        const size_t rb = row_bytes_;
        stats_.lookups += n;
        if (ram_pinned_) {
            stats_.ram_hits += n;
            for (size_t i = 0; i < n; ++i) {
                const uint64_t r = ids[i] < total_rows_ ? ids[i] : 0ull;
                std::memcpy(out_raw + i * rb, ram_table_.data() + r * rb, rb);
            }
            return true;
        }

        const double t0 = std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
        struct Miss {
            uint64_t row;
            uint64_t byte_off;
            size_t out_idx;
        };
        std::vector<Miss> misses;
        misses.reserve(n);
        {
            std::lock_guard<std::mutex> lk(lru_mu_);
            for (size_t i = 0; i < n; ++i) {
                const uint64_t r = ids[i] < total_rows_ ? ids[i] : 0ull;
                const size_t slot = static_cast<size_t>((r * 0x9E3779B97F4A7C15ull) >> 46) & (kLruSlots - 1);
                if (lru_keys_[slot] == r) {
                    std::memcpy(out_raw + i * rb, lru_vals_.data() + slot * rb, rb);
                    ++stats_.lru_hits;
                } else {
                    misses.push_back({r, data_offset_ + r * rb, i});
                }
            }
        }
        if (misses.empty()) return true;

        // Sort misses by disk offset and coalesce into 4 KiB aligned page spans (up to 64 KiB each)
        std::sort(misses.begin(), misses.end(), [](const Miss& a, const Miss& b) { return a.byte_off < b.byte_off; });
        struct Span {
            uint64_t off;
            size_t len;
            size_t first_m;
            size_t last_m;
        };
        std::vector<Span> spans;
        spans.reserve(misses.size());
        constexpr uint64_t kPage = 4096ull;
        constexpr size_t kMaxSpan = 65536u;
        for (size_t i = 0; i < misses.size(); ++i) {
            const uint64_t p_lo = misses[i].byte_off & ~(kPage - 1);
            uint64_t p_hi = (misses[i].byte_off + rb + kPage - 1) & ~(kPage - 1);
            if (file_size_ > 0 && p_hi > file_size_) p_hi = file_size_;
            if (!spans.empty() && p_lo <= spans.back().off + spans.back().len &&
                (p_hi - spans.back().off) <= kMaxSpan) {
                spans.back().len = static_cast<size_t>(std::max<uint64_t>(spans.back().off + spans.back().len, p_hi) - spans.back().off);
                spans.back().last_m = i;
            } else {
                spans.push_back({p_lo, static_cast<size_t>(p_hi - p_lo), i, i});
            }
        }

        // Execute coalesced page reads with high queue-depth (QD=64 Windows OVERLAPPED / parallel Linux pread)
        // so NVMe saturates 200K+ IOPS instead of stalling at QD=1 (~8K IOPS)!
        const size_t n_spans = spans.size();
#ifdef _WIN32
        if (n_spans > 1 && ov_events_[0] != nullptr) {
            std::lock_guard<std::mutex> io_lk(io_mu_);
            const size_t qd = std::min<size_t>(kAsyncQd, n_spans);
            std::vector<std::vector<uint8_t>> bufs(qd, std::vector<uint8_t>(kMaxSpan));
            std::vector<OVERLAPPED> ovs(qd);
            std::vector<size_t> slot_span(qd, ~size_t(0));
            std::vector<HANDLE> active_ev;
            std::vector<size_t> active_slot;
            active_ev.reserve(qd);
            active_slot.reserve(qd);

            size_t next_sp = 0;
            size_t inflight = 0;
            bool cancelled = false;
            bool io_err = false;
            ++stats_.qd64_batches;

            auto retire_slot = [&](size_t sl) -> bool {
                const size_t si = slot_span[sl];
                slot_span[sl] = ~size_t(0);
                const auto& sp = spans[si];
                DWORD got = 0;
                if (!GetOverlappedResult(hfile_, &ovs[sl], &got, TRUE) || got < sp.len) {
                    err = "OVERLAPPED ReadFile failed on Engram table at offset " + std::to_string(sp.off);
                    io_err = true;
                    return false;
                }
                ++stats_.page_reads;
                stats_.bytes_read += sp.len;
                std::lock_guard<std::mutex> lk(lru_mu_);
                for (size_t m = sp.first_m; m <= sp.last_m; ++m) {
                    const size_t rel = static_cast<size_t>(misses[m].byte_off - sp.off);
                    const uint8_t* src = bufs[sl].data() + rel;
                    std::memcpy(out_raw + misses[m].out_idx * rb, src, rb);
                    const uint64_t r = misses[m].row;
                    const size_t lslot = static_cast<size_t>((r * 0x9E3779B97F4A7C15ull) >> 46) & (kLruSlots - 1);
                    lru_keys_[lslot] = r;
                    std::memcpy(lru_vals_.data() + lslot * rb, src, rb);
                }
                return true;
            };

            auto submit_slot = [&](size_t sl, size_t si) -> bool {
                const auto& sp = spans[si];
                std::memset(&ovs[sl], 0, sizeof(OVERLAPPED));
                ovs[sl].Offset = static_cast<DWORD>(sp.off & 0xFFFFFFFFull);
                ovs[sl].OffsetHigh = static_cast<DWORD>(sp.off >> 32);
                ovs[sl].hEvent = ov_events_[sl];
                ResetEvent(ov_events_[sl]);
                DWORD got = 0;
                BOOL ok = ReadFile(hfile_, bufs[sl].data(), static_cast<DWORD>(sp.len), &got, &ovs[sl]);
                if (ok) {
                    // Completed synchronously (e.g. OS page cache hit!) — retire immediately!
                    slot_span[sl] = si;
                    ++stats_.page_reads;
                    stats_.bytes_read += sp.len;
                    std::lock_guard<std::mutex> lk(lru_mu_);
                    for (size_t m = sp.first_m; m <= sp.last_m; ++m) {
                        const size_t rel = static_cast<size_t>(misses[m].byte_off - sp.off);
                        const uint8_t* src = bufs[sl].data() + rel;
                        std::memcpy(out_raw + misses[m].out_idx * rb, src, rb);
                        const uint64_t r = misses[m].row;
                        const size_t lslot = static_cast<size_t>((r * 0x9E3779B97F4A7C15ull) >> 46) & (kLruSlots - 1);
                        lru_keys_[lslot] = r;
                        std::memcpy(lru_vals_.data() + lslot * rb, src, rb);
                    }
                    slot_span[sl] = ~size_t(0);
                    return true;
                }
                if (GetLastError() != ERROR_IO_PENDING) {
                    err = "OVERLAPPED ReadFile submit failed on Engram table at offset " + std::to_string(sp.off);
                    io_err = true;
                    return false;
                }
                slot_span[sl] = si;
                ++inflight;
                return true;
            };

            while ((next_sp < n_spans && !cancelled && !io_err) || inflight > 0) {
                while (next_sp < n_spans && inflight < qd && !cancelled && !io_err) {
                    if (gen_expected != 0 && gen_.load(std::memory_order_acquire) != gen_expected) {
                        cancelled = true;
                        break;
                    }
                    size_t free_sl = qd;
                    for (size_t sl = 0; sl < qd; ++sl) {
                        if (slot_span[sl] == ~size_t(0)) { free_sl = sl; break; }
                    }
                    if (free_sl == qd) break;
                    if (!submit_slot(free_sl, next_sp++)) break;
                }
                if (inflight == 0) break;

                active_ev.clear();
                active_slot.clear();
                for (size_t sl = 0; sl < qd; ++sl) {
                    if (slot_span[sl] != ~size_t(0)) {
                        active_ev.push_back(ov_events_[sl]);
                        active_slot.push_back(sl);
                    }
                }
                const DWORD n_wait = static_cast<DWORD>(std::min<size_t>(active_ev.size(), MAXIMUM_WAIT_OBJECTS));
                DWORD wr = WaitForMultipleObjects(n_wait, active_ev.data(), FALSE, INFINITE);
                if (wr >= WAIT_OBJECT_0 && wr < WAIT_OBJECT_0 + n_wait) {
                    // Drain ALL currently signaled slots in one sweep!
                    for (size_t k = 0; k < active_slot.size(); ++k) {
                        const size_t sl = active_slot[k];
                        if (k == static_cast<size_t>(wr - WAIT_OBJECT_0) ||
                            WaitForSingleObject(ov_events_[sl], 0) == WAIT_OBJECT_0) {
                            --inflight;
                            if (!cancelled && !io_err) {
                                retire_slot(sl);
                            } else {
                                DWORD dummy = 0;
                                GetOverlappedResult(hfile_, &ovs[sl], &dummy, TRUE);
                                slot_span[sl] = ~size_t(0);
                            }
                        }
                    }
                } else {
                    err = "WaitForMultipleObjects failed on Engram table";
                    io_err = true;
                    break;
                }
            }
            if (io_err) {
                // Drain any remaining pending overlapped ops before buffers go out of scope!
                for (size_t sl = 0; sl < qd; ++sl) {
                    if (slot_span[sl] != ~size_t(0)) {
                        DWORD dummy = 0;
                        GetOverlappedResult(hfile_, &ovs[sl], &dummy, TRUE);
                    }
                }
                return false;
            }
            stats_.io_seconds += std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count() - t0;
            return true;
        }
#else
        if (n_spans >= 32) {
            const size_t n_thr = std::min<size_t>(16, (n_spans + 7) / 8);
            std::atomic<size_t> next_i{0};
            std::atomic<bool> failed{false};
            std::mutex err_mu;
            ++stats_.qd64_batches;
            auto worker = [&]() {
                std::vector<uint8_t> page_buf(kMaxSpan);
                for (;;) {
                    if (failed.load(std::memory_order_relaxed)) break;
                    if (gen_expected != 0 && gen_.load(std::memory_order_acquire) != gen_expected) break;
                    const size_t si = next_i.fetch_add(1, std::memory_order_relaxed);
                    if (si >= n_spans) break;
                    const auto& sp = spans[si];
                    std::string lerr;
                    if (!read_at_os(sp.off, page_buf.data(), sp.len, lerr)) {
                        std::lock_guard<std::mutex> elk(err_mu);
                        if (!failed.exchange(true)) err = lerr;
                        break;
                    }
                    for (size_t m = sp.first_m; m <= sp.last_m; ++m) {
                        const size_t rel = static_cast<size_t>(misses[m].byte_off - sp.off);
                        std::memcpy(out_raw + misses[m].out_idx * rb, page_buf.data() + rel, rb);
                    }
                }
            };
            std::vector<std::thread> threads;
            threads.reserve(n_thr);
            for (size_t t = 0; t < n_thr; ++t) threads.emplace_back(worker);
            for (auto& th : threads) th.join();
            if (failed.load()) return false;
            if (gen_expected == 0 || gen_.load(std::memory_order_acquire) == gen_expected) {
                std::lock_guard<std::mutex> lk(lru_mu_);
                for (const auto& sp : spans) {
                    ++stats_.page_reads;
                    stats_.bytes_read += sp.len;
                    for (size_t m = sp.first_m; m <= sp.last_m; ++m) {
                        const uint64_t r = misses[m].row;
                        const size_t lslot = static_cast<size_t>((r * 0x9E3779B97F4A7C15ull) >> 46) & (kLruSlots - 1);
                        lru_keys_[lslot] = r;
                        std::memcpy(lru_vals_.data() + lslot * rb, out_raw + misses[m].out_idx * rb, rb);
                    }
                }
            }
            stats_.io_seconds += std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count() - t0;
            return true;
        }
#endif
        std::vector<uint8_t> page_buf(kMaxSpan);
        for (const auto& sp : spans) {
            if (gen_expected != 0 && gen_.load(std::memory_order_acquire) != gen_expected) {
                return true;  // cancelled by rewind / STOP
            }
            if (!read_at_os(sp.off, page_buf.data(), sp.len, err)) return false;
            ++stats_.page_reads;
            stats_.bytes_read += sp.len;
            std::lock_guard<std::mutex> lk(lru_mu_);
            for (size_t m = sp.first_m; m <= sp.last_m; ++m) {
                const size_t rel = static_cast<size_t>(misses[m].byte_off - sp.off);
                const uint8_t* src = page_buf.data() + rel;
                std::memcpy(out_raw + misses[m].out_idx * rb, src, rb);
                const uint64_t r = misses[m].row;
                const size_t slot = static_cast<size_t>((r * 0x9E3779B97F4A7C15ull) >> 46) & (kLruSlots - 1);
                lru_keys_[slot] = r;
                std::memcpy(lru_vals_.data() + slot * rb, src, rb);
            }
        }
        stats_.io_seconds += std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count() - t0;
        return true;
    }

    uint64_t current_gen() const { return gen_.load(std::memory_order_acquire); }

private:
    static uint64_t host_avail_ram_bytes() {
#ifdef _WIN32
        MEMORYSTATUSEX ms{};
        ms.dwLength = sizeof(ms);
        if (GlobalMemoryStatusEx(&ms)) return static_cast<uint64_t>(ms.ullAvailPhys);
        return 0;
#else
        FILE* f = std::fopen("/proc/meminfo", "r");
        if (!f) return 0;
        char ln[256];
        uint64_t kb = 0;
        while (std::fgets(ln, sizeof(ln), f)) {
            unsigned long long v = 0;
            if (std::sscanf(ln, "MemAvailable: %llu kB", &v) == 1) { kb = v; break; }
        }
        std::fclose(f);
        return kb * 1024ull;
#endif
    }

    bool read_at_os(uint64_t off, uint8_t* dst, size_t len, std::string& err) {
#ifdef _WIN32
        OVERLAPPED ov{};
        ov.Offset = static_cast<DWORD>(off & 0xFFFFFFFFull);
        ov.OffsetHigh = static_cast<DWORD>(off >> 32);
        ov.hEvent = CreateEventA(nullptr, TRUE, FALSE, nullptr);
        if (!ov.hEvent) { err = "CreateEventA failed"; return false; }
        DWORD got = 0;
        BOOL ok = ReadFile(hfile_, dst, static_cast<DWORD>(len), &got, &ov);
        if (!ok) {
            if (GetLastError() == ERROR_IO_PENDING) {
                ok = GetOverlappedResult(hfile_, &ov, &got, TRUE);
            }
        }
        CloseHandle(ov.hEvent);
        if (!ok || got < len) {
            err = "OVERLAPPED ReadFile failed on Engram table at offset " + std::to_string(off);
            return false;
        }
        return true;
#else
        size_t done = 0;
        while (done < len) {
            const ssize_t r = ::pread(fd_, dst + done, len - done, static_cast<off_t>(off + done));
            if (r <= 0) {
                err = "pread failed on Engram table at offset " + std::to_string(off + done);
                return false;
            }
            done += static_cast<size_t>(r);
        }
        return true;
#endif
    }

    GgufEngramMeta meta_;
    uint32_t table_type_ = 43u;
    size_t row_bytes_ = kRowBytes;
    uint64_t data_offset_ = 0;
    uint64_t total_rows_ = 0;
    uint64_t file_size_ = 0;
    bool open_ = false;
    bool ram_pinned_ = false;
    std::vector<uint8_t> ram_table_;
    std::vector<uint64_t> lru_keys_;
    std::vector<uint8_t> lru_vals_;
    std::mutex lru_mu_;
    std::mutex io_mu_;
    EngramCarry carry_;
    std::atomic<uint64_t> gen_{1};
    GgufEngramStats stats_;
#ifdef _WIN32
    static constexpr size_t kAsyncQd = 64;
    HANDLE hfile_ = INVALID_HANDLE_VALUE;
    HANDLE ov_events_[kAsyncQd] = {};
#else
    int fd_ = -1;
#endif
};

}  // namespace hy4s
