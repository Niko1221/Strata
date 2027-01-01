#include "ncx_pack.hpp"
#include "ncx_gguf_prior.hpp"
#include "ncx_mxsq.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <functional>
#include <thread>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#include "zstd.h"

namespace ncx {

// ------------------------------- JSON -------------------------------
namespace {
struct P {
    const char* s;
    const char* e;
    std::string err;
    void ws() { while (s < e && (*s == ' ' || *s == '\n' || *s == '\r' || *s == '\t')) ++s; }
    bool fail(const char* m) { if (err.empty()) err = m; return false; }
    bool lit(const char* w) {
        size_t n = std::strlen(w);
        if ((size_t)(e - s) >= n && std::memcmp(s, w, n) == 0) { s += n; return true; }
        return false;
    }
    bool str(std::string& out) {
        if (s >= e || *s != '"') return fail("string expected");
        ++s;
        out.clear();
        while (s < e && *s != '"') {
            if (*s == '\\') {
                ++s;
                if (s >= e) return fail("bad escape");
                switch (*s) {
                    case 'n': out += '\n'; break;
                    case 't': out += '\t'; break;
                    case 'r': out += '\r'; break;
                    case 'b': out += '\b'; break;
                    case 'f': out += '\f'; break;
                    case '/': out += '/'; break;
                    case '\\': out += '\\'; break;
                    case '"': out += '"'; break;
                    case 'u': {
                        if (e - s < 5) return fail("bad \\u");
                        unsigned cp = (unsigned)std::strtoul(std::string(s + 1, 4).c_str(), nullptr, 16);
                        s += 4;
                        if (cp < 0x80) out += (char)cp;
                        else if (cp < 0x800) { out += (char)(0xC0 | (cp >> 6)); out += (char)(0x80 | (cp & 63)); }
                        else { out += (char)(0xE0 | (cp >> 12)); out += (char)(0x80 | ((cp >> 6) & 63)); out += (char)(0x80 | (cp & 63)); }
                        break;
                    }
                    default: out += *s;
                }
                ++s;
            } else out += *s++;
        }
        if (s >= e) return fail("unterminated string");
        ++s;
        return true;
    }
    bool val(Json& j) {
        ws();
        if (s >= e) return fail("eof");
        char c = *s;
        if (c == '{') {
            ++s; j.type = Json::Obj;
            ws();
            if (s < e && *s == '}') { ++s; return true; }
            while (true) {
                ws();
                std::string k;
                if (!str(k)) return false;
                ws();
                if (s >= e || *s != ':') return fail("':' expected");
                ++s;
                Json v;
                if (!val(v)) return false;
                j.obj.emplace_back(std::move(k), std::move(v));
                ws();
                if (s < e && *s == ',') { ++s; continue; }
                if (s < e && *s == '}') { ++s; return true; }
                return fail("',' or '}' expected");
            }
        }
        if (c == '[') {
            ++s; j.type = Json::Arr;
            ws();
            if (s < e && *s == ']') { ++s; return true; }
            while (true) {
                Json v;
                if (!val(v)) return false;
                j.arr.push_back(std::move(v));
                ws();
                if (s < e && *s == ',') { ++s; continue; }
                if (s < e && *s == ']') { ++s; return true; }
                return fail("',' or ']' expected");
            }
        }
        if (c == '"') { j.type = Json::Str; return str(j.str); }
        if (lit("true")) { j.type = Json::Bool; j.b = true; return true; }
        if (lit("false")) { j.type = Json::Bool; j.b = false; return true; }
        if (lit("null")) { j.type = Json::Null; return true; }
        if (lit("NaN")) { j.type = Json::Num; j.num = 0; return true; }
        if (lit("Infinity")) { j.type = Json::Num; j.num = 1e300; return true; }
        if (lit("-Infinity")) { j.type = Json::Num; j.num = -1e300; return true; }
        char* endp = nullptr;
        double d = std::strtod(s, &endp);
        if (endp == s) return fail("number expected");
        s = endp;
        j.type = Json::Num; j.num = d;
        return true;
    }
};
}  // namespace

bool json_parse(const char* s, size_t n, Json& out, std::string& err) {
    P p{s, s + n, {}};
    out = Json();
    if (!p.val(out)) { err = "json: " + p.err; return false; }
    return true;
}

int code_from_name(const std::string& n) {
    if (n == "S2_K") return C_S2_K;
    if (n == "S3_K") return C_S3_K;
    if (n == "S4_K") return C_S4_K;
    if (n == "S5_K") return C_S5_K;
    if (n == "S6_K") return C_S6_K;
    if (n == "S2_E8P") return C_S2_E8P;
    if (n == "S8_K") return C_S8_K;
    if (n == "MXFP4") return C_MXFP4;
    if (n == "BF16") return C_BF16;
    if (n == "F32") return C_F32;
    if (n == "I32") return C_I32;
    if (n == "I16") return C_I16;
    if (n == "U16") return C_U16;
    if (n == "U8") return C_U8;
    if (n == "IQ1_S") return C_IQ1_S;
    if (n == "IQ1_M") return C_IQ1_M;
    if (n == "IQ2_XXS") return C_IQ2_XXS;
    if (n == "IQ2_XS") return C_IQ2_XS;
    if (n == "IQ2_S") return C_IQ2_S;
    if (n == "IQ3_XXS") return C_IQ3_XXS;
    if (n == "IQ3_S") return C_IQ3_S;
    if (n == "IQ4_XS") return C_IQ4_XS;
    if (n == "Q4_K") return C_Q4_K;
    if (n == "Q8_0") return C_Q8_0;
    return 0;
}

uint64_t matrix_bytes(int code, uint64_t rows, uint64_t cols) {
    const uint64_t n = rows * cols;
    switch (code) {
        case C_S2_K: case C_S2_E8P: return n / 256 * 70;
        case C_S3_K: return n / 256 * 102;
        case C_S4_K: return n / 256 * 134;
        case C_S5_K: return n / 256 * 166;
        case C_S6_K: return n / 256 * 198;
        case C_S8_K: return n / 256 * 262;
        case C_MXFP4: return n / 2 + n / 32;
        case C_BF16: case C_I16: case C_U16: return n * 2;
        case C_F32: case C_I32: return n * 4;
        case C_U8: return n;
        case C_IQ1_S:   return n / 256 * 50;
        case C_IQ1_M:   return n / 256 * 56;
        case C_IQ2_XXS: return n / 256 * 66;
        case C_IQ2_XS:  return n / 256 * 74;
        case C_IQ2_S:   return n / 256 * 82;
        case C_IQ3_XXS: return n / 256 * 98;
        case C_IQ3_S:   return n / 256 * 110;
        case C_IQ4_XS:  return n / 256 * 136;
        case C_Q4_K:    return n / 256 * 144;
        case C_Q8_0:    return n / 32 * 34;
#if defined(STRATA_USE_HIP)
        case C_R4_IQ3S:
        case C_R4_IQ3XXS:
        case C_R4_IQ2_32:
        case C_R4_IQ2_16:
        case C_R4_IQ1_16:
        case C_R4_IQ1_32: return n / 256 * 144;
#else
        case C_R4_IQ3S_32: case C_R4_IQ3XXS_32: case C_R4_IQ2_32:
        case C_R4_IQ1_32:  case C_R4_IQ2_16:    case C_R4_IQ1_16:
            return n / 256 * 144;
#endif
        default: return 0;
    }
}

static uint64_t rd64(const uint8_t* p) { uint64_t v; std::memcpy(&v, p, 8); return v; }
static uint32_t rd32(const uint8_t* p) { uint32_t v; std::memcpy(&v, p, 4); return v; }
static uint16_t rd16(const uint8_t* p) { uint16_t v; std::memcpy(&v, p, 2); return v; }

#if defined(_WIN32)
// P27 Windows parallel multi-handle reader: calling ReadFile concurrently on a single synchronous HANDLE
// serializes inside the NT kernel file-object lock. Acquire an exclusive HANDLE per reader thread from
// Pack::win_pool (opened with FILE_FLAG_SEQUENTIAL_SCAN) and return it on exit.
static bool win_pread_handle(HANDLE hf, void* dst, uint64_t off, uint64_t n) {
    uint8_t* d = (uint8_t*)dst;
    while (n > 0) {
        const DWORD want = (DWORD)std::min<uint64_t>(n, 1ull << 30);
        OVERLAPPED ov = {};
        ov.Offset = (DWORD)(off & 0xFFFFFFFFull);
        ov.OffsetHigh = (DWORD)(off >> 32);
        DWORD got = 0;
        if (!::ReadFile(hf, d, want, &got, &ov) || got == 0) return false;
        d += got;
        off += got;
        n -= got;
    }
    return true;
}

struct WinHandleLease {
    const Pack* p;
    HANDLE hf = INVALID_HANDLE_VALUE;
    bool owned = false;
    explicit WinHandleLease(const Pack* pack) : p(pack) {
        {
            std::lock_guard<std::mutex> lk(p->win_pool_mu);
            if (!p->win_pool.empty()) {
                hf = (HANDLE)p->win_pool.back();
                p->win_pool.pop_back();
                owned = true;
                return;
            }
        }
        HANDLE h = ::CreateFileA(p->path.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr,
                                 OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL | FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
        if (h != INVALID_HANDLE_VALUE) {
            hf = h;
            owned = true;
        } else {
            hf = (HANDLE)p->win_file;
            owned = false;
        }
    }
    ~WinHandleLease() {
        if (owned && hf != INVALID_HANDLE_VALUE) {
            std::lock_guard<std::mutex> lk(p->win_pool_mu);
            p->win_pool.push_back((void*)hf);
        }
    }
};

bool Pack::pread_all(void* dst, uint64_t off, uint64_t n) const {
    for (size_t i = parts.size(); i-- > 0;) {
        if (off >= parts[i].base) return win_pread_handle((HANDLE)parts[i].win_file, dst, off - parts[i].base, n);
    }
    WinHandleLease lease(this);
    return win_pread_handle(lease.hf, dst, off, n);
}
static void* anon_alloc(uint64_t n) { return ::VirtualAlloc(nullptr, (SIZE_T)n, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE); }
static void anon_free(void* p, uint64_t) { if (p) ::VirtualFree(p, 0, MEM_RELEASE); }
#else
static void* anon_alloc(uint64_t n) {
    void* m = mmap(nullptr, (size_t)n, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    return m == MAP_FAILED ? nullptr : m;
}
static void anon_free(void* p, uint64_t n) { if (p) munmap(p, (size_t)n); }
bool Pack::pread_all(void* dst, uint64_t off, uint64_t n) const {
    uint8_t* d = (uint8_t*)dst;
    int f = fd;
    for (size_t i = parts.size(); i-- > 0;) if (off >= parts[i].base) { f = parts[i].fd; off -= parts[i].base; break; }
    while (n > 0) {
        ssize_t r = ::pread(f, d, (size_t)std::min<uint64_t>(n, 1ull << 30), (off_t)off);
        if (r <= 0) return false;
        d += r;
        off += (uint64_t)r;
        n -= (uint64_t)r;
    }
    return true;
}
#endif

// GGUF MXFP4 block (17 B, 32 weights): scale byte, then byte j = weight j (low nibble) and weight j + 16 (high nibble).
// Pack layout: weights 2j / 2j + 1 in byte j of the nibble plane, all scale bytes after the plane.
static void mxfp4_blocks_to_planes(const uint8_t* src, size_t n_blocks, uint8_t* dst) {
    uint8_t* scales = dst + n_blocks * 16;
    for (size_t b = 0; b < n_blocks; ++b) {
        const uint8_t* p = src + b * 17 + 1;
        uint8_t* q = dst + b * 16;
        scales[b] = p[-1];
        for (int j = 0; j < 8; ++j) {
            q[j] = (uint8_t)((p[2 * j] & 0x0F) | (p[2 * j + 1] << 4));
            q[j + 8] = (uint8_t)((p[2 * j] >> 4) | (p[2 * j + 1] & 0xF0));
        }
    }
}

static constexpr uint32_t MXSQ_NIB = 4096u * 768u / 2u;

// squeeze decisions of one pack file and mode (<pack>.mxsq<mode>): the startup scan reads ~1.7 MB per expert, the cache 12 B
namespace {
struct MxsqHdr {
    char magic[8];
    uint64_t size, mtime_ns, n;
    uint32_t mode, ver;
};
struct MxsqRec {
    uint32_t bytes, w2off;
    uint8_t c1, c2, sq, pad;
};
}  // namespace

bool Pack::squeeze_mx(int threads, int mode, std::string& err) {
    if (is_gguf || experts.empty()) return true;
    const auto t0 = std::chrono::steady_clock::now();
#if defined(__linux__)
    const std::string cpath = path + ".mxsq" + std::to_string(mode);
    struct stat pst {};
    MxsqHdr want{};
    const bool cacheable = fstat(fd, &pst) == 0;
    if (cacheable) {
        std::memcpy(want.magic, "NCXMXSQ1", 8);
        want.size = (uint64_t)pst.st_size;
        want.mtime_ns = (uint64_t)pst.st_mtim.tv_sec * 1000000000ull + (uint64_t)pst.st_mtim.tv_nsec;
        want.n = experts.size();
        want.mode = (uint32_t)mode;
        want.ver = 1;
        if (FILE* f = std::fopen(cpath.c_str(), "rb")) {
            MxsqHdr h{};
            std::vector<MxsqRec> rec(experts.size());
            const bool got = std::fread(&h, sizeof h, 1, f) == 1 && std::memcmp(&h, &want, sizeof h) == 0 &&
                             std::fread(rec.data(), sizeof(MxsqRec), rec.size(), f) == rec.size();
            std::fclose(f);
            if (got) {
                uint64_t before = 0, after = 0, n_sq = 0;
                for (size_t i = 0; i < experts.size(); ++i) {
                    Expert& x = experts[i];
                    const MxsqRec& r = rec[i];
                    before += x.bytes;
                    if (r.sq) {
                        x.fbytes = x.bytes;
                        x.fw2off = x.w2off;
                        x.sq = r.sq;
                        x.c1 = r.c1;
                        x.c2 = r.c2;
                        x.w2off = r.w2off;
                        x.bytes = r.bytes;
                        x.w1_raw_bytes = r.w2off;
                        x.w2_raw_bytes = r.bytes - r.w2off;
                        n_sq += (r.sq & 1) + (r.sq >> 1);
                    }
                    after += x.bytes;
                }
                mx_squeezed = n_sq > 0;
                std::fprintf(stderr, "[ncx] MXFP4 scale squeeze (mode %d, from %s): %llu matrices, experts %.2f -> %.2f GiB\n", mode, cpath.c_str(),
                             (unsigned long long)n_sq, before / 1073741824.0, after / 1073741824.0);
                return true;
            }
        }
    }
#endif
    std::atomic<size_t> next{0};
    std::atomic<bool> ok{true};
    std::atomic<uint64_t> n_mx{0}, n_sq{0}, before{0}, after{0}, n_dead{0}, n_dexp{0};
    std::vector<std::thread> th;
    for (int t = 0; t < std::max(1, threads); ++t)
        th.emplace_back([&]() {
            std::vector<uint8_t> s(4096 * 24), w1buf, w2nib;
            uint64_t bm[64];
            for (;;) {
                const size_t i = next.fetch_add(1);
                if (i >= experts.size() || !ok.load()) break;
                Expert& x = experts[i];
                before += x.bytes;
                if (x.bytes == 0 || (x.c1 != C_MXFP4 && x.c2 != C_MXFP4)) { after += x.bytes; continue; }
                uint32_t w1b = x.w2off, w2b = x.bytes - x.w2off;
                uint8_t sq = 0, c1n = 0, c2n = 0;
                const bool v3 = mode == 4 || mode == 5, dmode = mode == 3 || mode == 5;
                auto mx_size = [&](const uint8_t* sc, int R, int K, uint8_t* code) {
                    uint32_t n2, n3;
                    if (v3 && mxs3_plan(sc, R, K, &n2, &n3)) {
                        *code = (uint8_t)C_MXFP4_SQ3;
                        return mxs3_bytes((uint32_t)R, (uint32_t)K, n2, n3);
                    }
                    const uint32_t nw = mxsq_count_wide(sc, R, K);
                    *code = (uint8_t)C_MXFP4_SQ;
                    return mxsq_scale_bytes((uint32_t)R, (uint32_t)K, nw);
                };
                bool dead = false;
                if (dmode && x.c1 == C_MXFP4 && x.c2 == C_MXFP4) {
                    w2nib.resize(MXSQ_NIB);
                    if (!pread_all(w2nib.data(), x.off + x.w2off, MXSQ_NIB)) { ok = false; break; }
                    const int nl = mxd_live_map(w2nib.data(), bm);
                    if (nl < 4096) {
                        w1buf.resize(x.w2off);
                        if (!pread_all(w1buf.data(), x.off, x.w2off)) { ok = false; break; }
                        std::vector<uint8_t> lsc;
                        mxd_gather_scales(w1buf.data(), bm, lsc);
                        uint8_t cc;
                        const uint32_t b = MXD_MAP + (uint32_t)nl * 384u + mx_size(lsc.data(), nl, 768, &cc);
                        if (b < w1b) {
                            ++n_mx;
                            w1b = b;
                            sq |= 1;
                            c1n = cc == C_MXFP4_SQ3 ? (uint8_t)C_MXFP4_SQD3 : (uint8_t)C_MXFP4_SQD;
                            dead = true;
                            n_dead += (uint64_t)(4096 - nl);
                            ++n_dexp;
                        }
                    }
                }
                if (x.c1 == C_MXFP4 && !dead) {
                    ++n_mx;
                    if (!pread_all(s.data(), x.off + MXSQ_NIB, 4096 * 24)) { ok = false; break; }
                    uint8_t cc;
                    const uint32_t b = MXSQ_NIB + mx_size(s.data(), 4096, 768, &cc);
                    if (b < w1b) { w1b = b; sq |= 1; c1n = cc; }
                }
                if (x.c2 == C_MXFP4) {
                    ++n_mx;
                    if (!pread_all(s.data(), x.off + x.w2off + MXSQ_NIB, 768 * 128)) { ok = false; break; }
                    uint8_t cc;
                    const uint32_t b = MXSQ_NIB + mx_size(s.data(), 768, 4096, &cc);
                    if (b < w2b) { w2b = b; sq |= 2; c2n = cc; }
                }
                if (sq) {
                    n_sq += (sq & 1) + (sq >> 1);
                    x.fbytes = x.bytes;
                    x.fw2off = x.w2off;
                    x.sq = sq;
                    if (sq & 1) x.c1 = c1n;
                    if (sq & 2) x.c2 = c2n;
                    x.w2off = w1b;
                    x.bytes = w1b + w2b;
                    x.w1_raw_bytes = w1b;
                    x.w2_raw_bytes = w2b;
                }
                after += x.bytes;
            }
        });
    for (auto& t : th) t.join();
    if (!ok) { err = "expert scale read failed"; return false; }
    mx_squeezed = n_sq > 0;
#if defined(__linux__)
    if (cacheable) {
        std::vector<MxsqRec> rec(experts.size());
        for (size_t i = 0; i < experts.size(); ++i) rec[i] = MxsqRec{experts[i].bytes, experts[i].w2off, experts[i].c1, experts[i].c2, experts[i].sq, 0};
        const std::string tmp = cpath + ".tmp";
        if (FILE* f = std::fopen(tmp.c_str(), "wb")) {
            const bool w = std::fwrite(&want, sizeof want, 1, f) == 1 && std::fwrite(rec.data(), sizeof(MxsqRec), rec.size(), f) == rec.size();
            if (std::fclose(f) == 0 && w) std::rename(tmp.c_str(), cpath.c_str());
            else std::remove(tmp.c_str());
        }
    }
#endif
    std::fprintf(stderr, "[ncx] MXFP4 scale squeeze: %llu of %llu matrices, experts %.2f -> %.2f GiB (%.1fs)\n", (unsigned long long)n_sq.load(),
                 (unsigned long long)n_mx.load(), before.load() / 1073741824.0, after.load() / 1073741824.0,
                 std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    if (mode == 3 || mode == 5)
        std::fprintf(stderr, "[ncx] dead neurons (all-zero w2 column) dropped from w1: %llu in %llu experts\n", (unsigned long long)n_dead.load(), (unsigned long long)n_dexp.load());
    return true;
}

bool Pack::pread_expert(const Expert& x, void* dst) const {
    if (x.sq) {
        thread_local std::vector<uint8_t> raw;
        raw.resize(x.fbytes);
        if (!pread_all(raw.data(), x.off, x.fbytes)) return false;
        uint8_t* d = (uint8_t*)dst;
        if (x.c1 == C_MXFP4_SQD || x.c1 == C_MXFP4_SQD3) {
            uint64_t bm[64];
            mxd_live_map(raw.data() + x.fw2off, bm);
            if (mxd_pack_w1(raw.data(), bm, d, x.c1 == C_MXFP4_SQD3) != x.w2off) return false;
        } else if (x.c1 == C_MXFP4_SQ3) {
            std::memcpy(d, raw.data(), MXSQ_NIB);
            if (MXSQ_NIB + mxs3_pack(raw.data() + MXSQ_NIB, 4096, 768, d + MXSQ_NIB) != x.w2off) return false;
        } else if (x.sq & 1) {
            std::memcpy(d, raw.data(), MXSQ_NIB);
            const uint32_t nw = mxsq_pack(raw.data() + MXSQ_NIB, 4096, 768, d + MXSQ_NIB);
            if (MXSQ_NIB + mxsq_scale_bytes(4096, 768, nw) != x.w2off) return false;
        } else {
            std::memcpy(d, raw.data(), x.fw2off);
        }
        uint8_t* d2 = d + x.w2off;
        const uint8_t* r2 = raw.data() + x.fw2off;
        if (x.c2 == C_MXFP4_SQ3) {
            std::memcpy(d2, r2, MXSQ_NIB);
            if (x.w2off + MXSQ_NIB + mxs3_pack(r2 + MXSQ_NIB, 768, 4096, d2 + MXSQ_NIB) != x.bytes) return false;
        } else if (x.sq & 2) {
            std::memcpy(d2, r2, MXSQ_NIB);
            const uint32_t nw = mxsq_pack(r2 + MXSQ_NIB, 768, 4096, d2 + MXSQ_NIB);
            if (x.w2off + MXSQ_NIB + mxsq_scale_bytes(768, 4096, nw) != x.bytes) return false;
        } else {
            std::memcpy(d2, r2, x.fbytes - x.fw2off);
        }
        return true;
    }
#if defined(_WIN32)
    if (!is_gguf) {
        WinHandleLease lease(this);
        return win_pread_handle(lease.hf, dst, x.off, x.bytes);
    }
    uint8_t* d = (uint8_t*)dst;
    if (mx_blocks || gguf_kind == GGUF_MTP) {  // MXFP4 as 17-byte GGUF blocks -> nibble plane + scale plane (lossless)
        std::vector<uint8_t> raw(std::max(x.w1_raw_bytes, x.w2_raw_bytes));
        if (!pread_all(raw.data(), x.off, x.w1_raw_bytes)) return false;
        mxfp4_blocks_to_planes(raw.data(), x.w1_raw_bytes / 17, d);
        if (!pread_all(raw.data(), x.w2_file_off, x.w2_raw_bytes)) return false;
        mxfp4_blocks_to_planes(raw.data(), x.w2_raw_bytes / 17, d + x.w2off);
    } else {
        if (!pread_all(d, x.off, x.w1_raw_bytes)) return false;
        if (!pread_all(d + x.w2off, x.w2_file_off, x.w2_raw_bytes)) return false;
    }
    if (x.w2off > x.w1_raw_bytes) std::memset(d + x.w1_raw_bytes, 0, x.w2off - x.w1_raw_bytes);
    const uint32_t tail = x.w2off + x.w2_raw_bytes;
    if (x.bytes > tail) std::memset(d + tail, 0, x.bytes - tail);
    return true;
#else
    if (!is_gguf) return pread_all(dst, x.off, x.bytes);
    uint8_t* d = (uint8_t*)dst;
    if (mx_blocks || gguf_kind == GGUF_MTP) {  // MXFP4 as 17-byte GGUF blocks -> nibble plane + scale plane (lossless)
        std::vector<uint8_t> raw(std::max(x.w1_raw_bytes, x.w2_raw_bytes));
        if (!pread_all(raw.data(), x.off, x.w1_raw_bytes)) return false;
        mxfp4_blocks_to_planes(raw.data(), x.w1_raw_bytes / 17, d);
        if (!pread_all(raw.data(), x.w2_file_off, x.w2_raw_bytes)) return false;
        mxfp4_blocks_to_planes(raw.data(), x.w2_raw_bytes / 17, d + x.w2off);
    } else {
        if (!pread_all(d, x.off, x.w1_raw_bytes)) return false;
        if (!pread_all(d + x.w2off, x.w2_file_off, x.w2_raw_bytes)) return false;
    }
    if (x.w2off > x.w1_raw_bytes) std::memset(d + x.w1_raw_bytes, 0, x.w2off - x.w1_raw_bytes);
    const uint32_t tail = x.w2off + x.w2_raw_bytes;
    if (x.bytes > tail) std::memset(d + tail, 0, x.bytes - tail);
    return true;
#endif
}

bool Pack::pread_experts_batch(const std::vector<int>& ids, uint8_t* base, const std::vector<int64_t>& offsets) const {
    if (ids.empty()) return true;
    // MXFP4 GGUFs require 17-byte block->plane repacking and split GGUFs span multiple files;
    // route those through parallel pread_expert() rather than single-file raw O_DIRECT spans.
    if (is_gguf && (mx_blocks || gguf_kind == GGUF_MTP || !parts.empty())) {
        std::atomic<size_t> next_id{0};
        std::atomic<bool> ok{true};
        const int nth = (int)std::min<size_t>(8, ids.size());
        std::vector<std::thread> th;
        th.reserve((size_t)nth);
        for (int t = 0; t < nth; ++t) {
            th.emplace_back([&]() {
                while (ok.load(std::memory_order_relaxed)) {
                    const size_t i = next_id.fetch_add(1, std::memory_order_relaxed);
                    if (i >= ids.size()) break;
                    const int g = ids[i];
                    if (!pread_expert(experts[(size_t)g], base + offsets[(size_t)g])) {
                        ok.store(false, std::memory_order_relaxed);
                        break;
                    }
                }
            });
        }
        for (auto& x : th) x.join();
        return ok.load();
    }
    struct Span {
        uint64_t off;
        uint32_t len;
        uint8_t* dst;
    };
    std::vector<Span> spans;
    spans.reserve(ids.size() * (is_gguf ? 2u : 1u));
    for (int g : ids) {
        const Expert& x = experts[(size_t)g];
        uint8_t* d = base + offsets[(size_t)g];
        if (!is_gguf) {
            if (x.bytes > 0) spans.push_back({x.off, x.bytes, d});
        } else {
            if (x.w1_raw_bytes > 0) spans.push_back({x.off, x.w1_raw_bytes, d});
            if (x.w2off > x.w1_raw_bytes) std::memset(d + x.w1_raw_bytes, 0, x.w2off - x.w1_raw_bytes);
            if (x.w2_raw_bytes > 0) spans.push_back({x.w2_file_off, x.w2_raw_bytes, d + x.w2off});
            const uint32_t tail = x.w2off + x.w2_raw_bytes;
            if (x.bytes > tail) std::memset(d + tail, 0, x.bytes - tail);
        }
    }
    std::sort(spans.begin(), spans.end(), [](const Span& a, const Span& b) { return a.off < b.off; });

#if !defined(_WIN32) && defined(O_DIRECT)
    const bool try_direct = !std::getenv("NCX_NO_ODIRECT") && !path.empty();
    int dfd = try_direct ? ::open(path.c_str(), O_RDONLY | O_DIRECT) : -1;
    if (dfd >= 0) {
        constexpr uint64_t ALIGN = 4096;
        constexpr uint64_t MAX_RUN = 4ull << 20;
        constexpr uint64_t MAX_GAP = 65536;
        struct Run { size_t s0, s1; uint64_t f0, f1; };
        std::vector<Run> runs;
        runs.reserve(spans.size() / 4 + 16);
        for (size_t i = 0; i < spans.size(); ) {
            const uint64_t f0 = spans[i].off & ~(ALIGN - 1);
            uint64_t f1 = spans[i].off + spans[i].len;
            size_t j = i + 1;
            while (j < spans.size()) {
                const uint64_t nf1 = std::max(f1, spans[j].off + spans[j].len);
                if (spans[j].off > f1 + MAX_GAP) break;
                if (((nf1 + ALIGN - 1) & ~(ALIGN - 1)) - f0 > MAX_RUN) break;
                f1 = nf1;
                ++j;
            }
            runs.push_back({i, j, f0, f1});
            i = j;
        }
        std::atomic<size_t> next_run{0};
        std::atomic<bool> ok{true};
        const int nth = (int)std::min<size_t>(4, runs.size());
        std::vector<std::thread> th;
        th.reserve((size_t)nth);
        for (int t = 0; t < nth; ++t) {
            th.emplace_back([&]() {
                void* raw_buf = nullptr;
                const size_t buf_cap = (size_t)MAX_RUN + (size_t)ALIGN * 2;
                if (::posix_memalign(&raw_buf, (size_t)ALIGN, buf_cap) != 0 || !raw_buf) {
                    ok.store(false, std::memory_order_relaxed);
                    return;
                }
                uint8_t* buf = static_cast<uint8_t*>(raw_buf);
                while (ok.load(std::memory_order_relaxed)) {
                    const size_t ri = next_run.fetch_add(1, std::memory_order_relaxed);
                    if (ri >= runs.size()) break;
                    const Run& r = runs[ri];
                    const uint64_t want = ((r.f1 + ALIGN - 1) & ~(ALIGN - 1)) - r.f0;
                    const uint64_t need = r.f1 - r.f0;
                    uint64_t got = 0;
                    while (got < need) {
                        const uint64_t rem = want - got;
                        const ssize_t n = ::pread(dfd, buf + got, (size_t)rem, (off_t)(r.f0 + got));
                        if (n <= 0) { ok.store(false, std::memory_order_relaxed); break; }
                        got += (uint64_t)n;
                    }
                    if (!ok.load(std::memory_order_relaxed)) break;
                    for (size_t k = r.s0; k < r.s1; ++k) {
                        const Span& sp = spans[k];
                        std::memcpy(sp.dst, buf + (sp.off - r.f0), sp.len);
                    }
                }
                std::free(raw_buf);
            });
        }
        for (auto& x : th) x.join();
        ::close(dfd);
        if (ok.load()) return true;
        // Fall through to buffered pread if O_DIRECT failed (e.g. filesystem alignment quirk)
    }
#endif
    std::atomic<size_t> next_sp{0};
    std::atomic<bool> ok{true};
    const int nth = (int)std::min<size_t>(8, spans.size());
    std::vector<std::thread> th;
    th.reserve((size_t)nth);
    for (int t = 0; t < nth; ++t) {
        th.emplace_back([&]() {
            while (ok.load(std::memory_order_relaxed)) {
                const size_t i = next_sp.fetch_add(1, std::memory_order_relaxed);
                if (i >= spans.size()) break;
                if (!pread_all(spans[i].dst, spans[i].off, spans[i].len)) {
                    ok.store(false, std::memory_order_relaxed);
                    break;
                }
            }
        });
    }
    for (auto& x : th) x.join();
    return ok.load();
}

bool Pack::read_sec1(std::string& err, int threads) {
    if (is_gguf) return true;
    if (sec1buf) return true;
    void* m = anon_alloc(sec_len[1]);
    if (m == nullptr) { err = "cannot allocate Section 1 buffer"; return false; }
    const uint64_t CH = 64ull << 20;
    std::vector<std::thread> th;
    std::atomic<uint64_t> next{0};
    std::atomic<bool> ok{true};
    for (int t = 0; t < threads; ++t)
        th.emplace_back([&]() {
            while (true) {
                const uint64_t o = next.fetch_add(CH);
                if (o >= sec_len[1]) break;
                const uint64_t n = std::min<uint64_t>(CH, sec_len[1] - o);
                if (!pread_all((uint8_t*)m + o, sec_off[1] + o, n)) ok = false;
            }
        });
    for (auto& x : th) x.join();
    if (!ok) { anon_free(m, sec_len[1]); err = "Section 1 read failed"; return false; }
#if !defined(_WIN32) && defined(POSIX_FADV_DONTNEED)
    if (fd >= 0 && sec_len[1] > 0) (void)::posix_fadvise(fd, (off_t)sec_off[1], (off_t)sec_len[1], POSIX_FADV_DONTNEED);
#endif
    sec1buf = (uint8_t*)m;
    return true;
}

void Pack::release_sec1() {
    if (sec1buf) anon_free(sec1buf, sec_len[1]);
    sec1buf = nullptr;
}

void Pack::close() {
    release_sec1();
    synth_bufs.clear();
    is_gguf = false;
    gguf_kind = GGUF_MODEL;
    mx_blocks = false;
    for (Part& p : parts) {
#if defined(_WIN32)
        if (p.map) ::UnmapViewOfFile(p.map);
        if (p.win_map) ::CloseHandle((HANDLE)p.win_map);
        if (p.win_file) ::CloseHandle((HANDLE)p.win_file);
#else
        if (p.map) munmap((void*)p.map, p.size);
        if (p.fd >= 0) ::close(p.fd);
#endif
    }
    parts.clear();
#if defined(_WIN32)
    {
        std::lock_guard<std::mutex> lk(win_pool_mu);
        for (void* h : win_pool) if (h) ::CloseHandle((HANDLE)h);
        win_pool.clear();
    }
    if (map) ::UnmapViewOfFile(map);
    map = nullptr;
    if (win_map) ::CloseHandle((HANDLE)win_map);
    win_map = nullptr;
    if (win_file) ::CloseHandle((HANDLE)win_file);
    win_file = nullptr;
#else
    if (map) munmap((void*)map, size);
    map = nullptr;
    if (fd >= 0) ::close(fd);
    fd = -1;
#endif
}

// one more file of a split .gguf; on failure close() releases what was opened
bool Pack::open_part(const std::string& p, uint64_t base, std::string& err) {
    parts.emplace_back();
    Part& q = parts.back();
    q.base = base;
#if defined(_WIN32)
    HANDLE hf = ::CreateFileA(p.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_EXISTING,
                              FILE_ATTRIBUTE_NORMAL | FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
    LARGE_INTEGER li;
    if (hf == INVALID_HANDLE_VALUE) { err = "cannot open " + p; return false; }
    q.win_file = hf;
    if (!::GetFileSizeEx(hf, &li)) { err = "stat failed: " + p; return false; }
    q.size = (uint64_t)li.QuadPart;
    q.win_map = ::CreateFileMappingA(hf, nullptr, PAGE_READONLY, 0, 0, nullptr);
    if (q.win_map) q.map = (const uint8_t*)::MapViewOfFile((HANDLE)q.win_map, FILE_MAP_READ, 0, 0, 0);
#else
    q.fd = ::open(p.c_str(), O_RDONLY);
    struct stat sb;
    if (q.fd < 0) { err = "cannot open " + p; return false; }
    if (fstat(q.fd, &sb) != 0) { err = "stat failed: " + p; return false; }
    q.size = (uint64_t)sb.st_size;
    void* m = mmap(nullptr, q.size, PROT_READ, MAP_SHARED, q.fd, 0);
    if (m != MAP_FAILED) q.map = (const uint8_t*)m;
#endif
    if (!q.map) { err = "cannot map " + p; return false; }
    if (q.size < 32 || std::memcmp(q.map, "GGUF", 4) != 0) { err = "not a .gguf file: " + p; return false; }
    return true;
}

bool Pack::open(const std::string& p, std::string& err) {
    close();
    path = p;
#if defined(_WIN32)
    HANDLE hf = ::CreateFileA(p.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_EXISTING,
                              FILE_ATTRIBUTE_NORMAL | FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
    if (hf == INVALID_HANDLE_VALUE) { err = "cannot open " + p; return false; }
    win_file = hf;
    LARGE_INTEGER li;
    if (!::GetFileSizeEx(hf, &li)) { err = "stat failed"; return false; }
    size = (uint64_t)li.QuadPart;
    HANDLE hm = ::CreateFileMappingA(hf, nullptr, PAGE_READONLY, 0, 0, nullptr);
    if (hm == nullptr) { err = "CreateFileMapping failed"; return false; }
    win_map = hm;
    void* m = ::MapViewOfFile(hm, FILE_MAP_READ, 0, 0, 0);
    if (m == nullptr) { err = "MapViewOfFile failed"; return false; }
    map = (const uint8_t*)m;
#else
    fd = ::open(p.c_str(), O_RDONLY);
    if (fd < 0) { err = "cannot open " + p; return false; }
    struct stat st;
    if (fstat(fd, &st) != 0) { err = "stat failed"; return false; }
    size = (uint64_t)st.st_size;
    void* m = mmap(nullptr, size, PROT_READ, MAP_SHARED, fd, 0);
    if (m == MAP_FAILED) { err = "mmap failed"; return false; }
    map = (const uint8_t*)m;
#if defined(POSIX_FADV_SEQUENTIAL)
    posix_fadvise(fd, 0, 0, POSIX_FADV_SEQUENTIAL);
#elif defined(F_RDAHEAD)
    (void)fcntl(fd, F_RDAHEAD, 1);
#endif
#endif
    if (size >= 32 && std::memcmp(map, "GGUF", 4) == 0) {
        return open_gguf(err);
    }
    if (size < 16384 || std::memcmp(map, "STRATA\0\1", 8) != 0) { err = "not a .strata or .gguf file"; return false; }
    profile = rd16(map + 12);
    const int nsec = rd16(map + 14);
    if (nsec != 6 || rd64(map + 0x10) >= 4096) { err = "unexpected section table (nsec=" + std::to_string(nsec) + ")"; return false; }
    for (int i = 0; i < 6; ++i) {
        const uint8_t* e = map + 0x20 + 64 * i;
        sec_off[i] = rd64(e);
        sec_len[i] = rd64(e + 8);
        if (sec_off[i] + sec_len[i] > size) { err = "section " + std::to_string(i) + " beyond end of file"; return false; }
    }
    // Section 0: zstd manifest (+ skippable padding frame)
    {
        const uint8_t* s0 = map + sec_off[0];
        size_t csz = ZSTD_findFrameCompressedSize(s0, (size_t)sec_len[0]);
        if (ZSTD_isError(csz)) { err = "zstd frame size error"; return false; }
        unsigned long long dsz = ZSTD_getFrameContentSize(s0, csz);
        std::string out;
        if (dsz == ZSTD_CONTENTSIZE_UNKNOWN || dsz == ZSTD_CONTENTSIZE_ERROR) dsz = 64ull << 20;
        out.resize((size_t)dsz);
        size_t r = ZSTD_decompress(&out[0], out.size(), s0, csz);
        if (ZSTD_isError(r)) { err = std::string("zstd: ") + ZSTD_getErrorName(r); return false; }
        out.resize(r);
        manifest_text = std::move(out);
        if (!json_parse(manifest_text.data(), manifest_text.size(), manifest, err)) return false;
    }
    if (const Json* a = manifest.get("all_megatron_layer_ids")) for (auto& v : a->arr) layer_ids.push_back((int)v.i64());
    if (const Json* a = manifest.get("moe_layer_ids")) for (auto& v : a->arr) moe_ids.push_back((int)v.i64());
    if (const Json* a = manifest.get("num_experts_per_layer")) n_experts = (int)a->i64();
    else if (const Json* a2 = manifest.get("num_experts")) n_experts = (int)a2->i64();  // DMTP5 pack
    if (moe_ids.empty() && n_experts > 0 && sec_len[3] > 0) moe_ids.push_back(0);  // single MTP MoE block
    // Section 1 trunk tensors
    if (const Json* tt = manifest.get("trunk_tensors")) {
        for (auto& j : tt->arr) {
            Tensor t;
            if (const Json* v = j.get("name")) t.name = v->str;
            if (const Json* v = j.get("format")) t.fmt = v->str;
            t.code = code_from_name(t.fmt);
            if (const Json* v = j.get("shape")) for (auto& d : v->arr) t.shape.push_back(d.i64());
            if (const Json* v = j.get("offset")) t.off = sec_off[1] + (uint64_t)v->i64();
            if (const Json* v = j.get("bytes")) t.bytes = (uint64_t)v->i64();
            if (const Json* v = j.get("fwht128")) t.fwht = v->b;
            if (t.off + t.bytes > size) { err = "tensor " + t.name + " beyond end of file"; return false; }
            index[t.name] = (int)tensors.size();
            tensors.push_back(std::move(t));
        }
    }
    if (const Tensor* e8 = find("sq.e8p_tables")) {
        if (e8->bytes == sizeof(e8p)) { std::memcpy(e8p, map + e8->off, sizeof(e8p)); have_e8p = true; }
    }
    // Section 3 expert directory (32 B records) - only when the pack has routed experts
    if (n_experts > 0 && !moe_ids.empty() && sec_len[3] > 0) {
        const size_t n = moe_ids.size() * (size_t)n_experts;
        if (sec_len[3] < n * 32) { err = "expert directory too small"; return false; }
        experts.resize(n);
        for (size_t i = 0; i < n; ++i) {
            const uint8_t* r = map + sec_off[3] + i * 32;
            Expert& x = experts[i];
            x.c1 = r[2]; x.c2 = r[3];
            x.flags = rd16(r + 6);
            x.off = sec_off[4] + rd64(r + 8);
            x.bytes = rd32(r + 0x10);
            x.w2off = rd32(r + 0x14);
            x.w2_file_off = x.off + x.w2off;
            x.w1_raw_bytes = x.w2off;
            x.w2_raw_bytes = x.bytes - x.w2off;
            x.lid = rd32(r + 0x18);
            uint32_t pb = rd32(r + 0x1C);
            std::memcpy(&x.p_hit, &pb, 4);
            if (x.off + x.bytes > sec_off[4] + sec_len[4]) { err = "expert slab beyond Section 4"; return false; }
        }
    }
    // nc-vast: the routing prior used for the residency order is the Section 2 blob `strp_prior_f32` (float32 [moe layers x experts],
    // listed in the manifest's section2_preknowing / section2_layout / section2_tensors); Section 3 bytes 0x18..0x1F are byte lengths,
    // not a probability. A bare float32[experts] Section 2 is the DMTP5 pack's prior.
    if (!experts.empty() && sec_len[2] > 0) {
        const uint64_t need = (uint64_t)experts.size() * 4;
        const Json* s2 = manifest.get("section2_preknowing");
        if (!s2) s2 = manifest.get("section2_layout");
        if (!s2) s2 = manifest.get("section2_tensors");
        bool done = false;
        auto try_blob = [&](const Json& item, const std::string& name) {
            if (name != "strp_prior_f32") return;
            const Json* of = item.get("offset");
            const Json* by = item.get("bytes");
            const uint64_t o = of ? (uint64_t)of->i64() : 0, nb = by ? (uint64_t)by->i64() : 0;
            if (nb != need || o + nb > sec_len[2]) return;
            for (size_t i = 0; i < experts.size(); ++i) {
                uint32_t pb = rd32(map + sec_off[2] + o + i * 4);
                std::memcpy(&experts[i].p_hit, &pb, 4);
            }
            done = true;
        };
        if (s2) {
            if (s2->type == Json::Arr) {
                for (auto& item : s2->arr) if (const Json* nm = item.get("name")) try_blob(item, nm->str);
            } else if (s2->type == Json::Obj) {
                for (auto& kv : s2->obj) try_blob(kv.second, kv.first);
            }
        } else if (sec_len[2] >= need && n_experts > 0 && moe_ids.size() == 1) {
            for (size_t i = 0; i < experts.size(); ++i) {
                uint32_t pb = rd32(map + sec_off[2] + i * 4);
                std::memcpy(&experts[i].p_hit, &pb, 4);
            }
            done = true;
        }
        std::fprintf(stderr, "[ncx] routing prior: %s\n", done ? "Section 2 strp_prior_f32" : "NOT FOUND (Section 3 aux field, unreliable)");
    }
    // Section 5: u32 json_len + json + blob
    if (sec_len[5] > 4) {
        const uint8_t* s5p = map + sec_off[5];
        uint32_t jl = rd32(s5p);
        if (jl > 0 && jl < sec_len[5]) {
            Json h;
            std::string e2;
            if (json_parse((const char*)s5p + 4, jl, h, e2)) {
                s5_blob = s5p + 4 + jl;
                if (const Json* x = h.get("x_offset")) s5_x_off = (uint64_t)x->i64();
                if (const Json* rs = h.get("records")) {
                    for (auto& r : rs->arr) {
                        S5Record s;
                        if (const Json* v = r.get("code")) s.code = v->str;
                        if (const Json* v = r.get("code_id")) s.code_id = (int)v->i64();
                        if (const Json* v = r.get("n_elems")) s.n_elems = (int)v->i64();
                        if (const Json* v = r.get("enc_offset")) s.enc_off = (uint64_t)v->i64();
                        if (const Json* v = r.get("enc_bytes")) s.enc_bytes = (uint64_t)v->i64();
                        if (const Json* v = r.get("dec_f16_offset")) s.dec_off = (uint64_t)v->i64();
                        if (const Json* v = r.get("dot_f32")) s.dot_f32 = v->num;
                        if (const Json* v = r.get("dot_fwht128")) s.dot_fwht = v->num;
                        s5.push_back(s);
                    }
                }
            }
        }
    }
    return true;
}

static int gguf_type_to_ncx_code(uint32_t gt) {
    switch (gt) {
        case 0:  return C_F32;
        case 8:  return C_Q8_0;
        case 12: return C_Q4_K;
        case 16: return C_IQ2_XXS;
        case 17: return C_IQ2_XS;
        case 18: return C_IQ3_XXS;
        case 19: return C_IQ1_S;
        case 21: return C_IQ3_S;
        case 22: return C_IQ2_S;
        case 23: return C_IQ4_XS;
        case 29: return C_IQ1_M;
        case 30: return C_BF16;
        default: return 0;
    }
}

static const char* ncx_code_name(int c) {
    switch (c) {
        case C_F32: return "F32";
        case C_BF16: return "BF16";
        case C_Q8_0: return "Q8_0";
        case C_Q4_K: return "Q4_K";
        case C_IQ1_S: return "IQ1_S";
        case C_IQ1_M: return "IQ1_M";
        case C_IQ2_XXS: return "IQ2_XXS";
        case C_IQ2_XS: return "IQ2_XS";
        case C_IQ2_S: return "IQ2_S";
        case C_IQ3_XXS: return "IQ3_XXS";
        case C_IQ3_S: return "IQ3_S";
        case C_IQ4_XS: return "IQ4_XS";
        default: return "UNKNOWN";
    }
}

// ---- companion files (mtp-*.gguf, mmproj-*.gguf): weight conversion on the CPU at load ----
static float half_f32(uint16_t h) {
    const uint32_t s = (uint32_t)(h & 0x8000u) << 16, e = (h >> 10) & 31u, m = h & 1023u;
    if (e == 0) return (s ? -1.f : 1.f) * std::ldexp((float)m, -24);
    const uint32_t u = s | ((e == 31 ? 255u : e + 112u) << 23) | (m << 13);
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
// smallest half >= v, for 0 < v < 65504
static uint16_t half_at_least(float v) {
    int e = 0;
    std::frexp(v, &e);                          // v in [2^(e-1), 2^e)
    const int shift = std::max(e - 11, -24);    // spacing of halves around v
    const int m = (int)std::ceil(std::ldexp(v, -shift));
    return (uint16_t)(((shift + 24) << 10) + m);  // a mantissa overflow carries into the exponent
}
static uint16_t f32_bf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return (uint16_t)((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);  // to nearest, ties to even
}
// n weights (a multiple of 32 for Q8_0) as float
static bool companion_to_f32(int code, const uint8_t* src, size_t n, float* out) {
    if (code == C_F32) { std::memcpy(out, src, n * 4); return true; }
    if (code == C_BF16) {
        for (size_t i = 0; i < n; ++i) {
            const uint32_t u = (uint32_t)rd16(src + 2 * i) << 16;
            std::memcpy(out + i, &u, 4);
        }
        return true;
    }
    if (code == C_Q8_0) {
        for (size_t b = 0; b < n / 32; ++b) {
            const uint8_t* p = src + b * 34;
            const float d = half_f32(rd16(p));
            for (int i = 0; i < 32; ++i) out[b * 32 + i] = d * (float)(int8_t)p[2 + i];
        }
        return true;
    }
    return false;
}
// 256 weights -> one S8_K superblock (262 B): half D, 4 x u8 group scale (of 255), 256 x int8; no FWHT
static void encode_s8k(const float* w, uint8_t* out) {
    float s[4], top = 0.f;
    for (int g = 0; g < 4; ++g) {
        float am = 0.f;
        for (int i = 0; i < 64; ++i) am = std::max(am, std::fabs(w[g * 64 + i]));
        s[g] = am / 127.f;
        top = std::max(top, s[g]);
    }
    std::memset(out, 0, 262);
    if (!(top > 0.f)) return;
    const uint16_t dh = half_at_least(top);
    const float d = half_f32(dh);
    std::memcpy(out, &dh, 2);
    for (int g = 0; g < 4; ++g) {
        if (!(s[g] > 0.f)) continue;
        const int p = std::min(255, std::max(1, (int)std::ceil(s[g] / d * 255.f)));
        out[2 + g] = (uint8_t)p;
        const float inv = 255.f / (d * (float)p);
        for (int i = 0; i < 64; ++i) {
            const long q = std::lrintf(w[g * 64 + i] * inv);
            out[6 + g * 64 + i] = (uint8_t)(int8_t)std::min(127L, std::max(-127L, q));
        }
    }
}

bool Pack::open_gguf(std::string& err) {
    is_gguf = true;
    uint64_t pos = 0;
    const uint8_t* fm = map;         // the file being parsed (a split model has several)
    uint64_t fsize = size, fbase = 0;
    auto need = [&](uint64_t n) -> bool {
        if (pos + n > fsize) { err = "gguf truncated"; return false; }
        return true;
    };
    auto r32 = [&](uint32_t& out) -> bool { if (!need(4)) return false; out = rd32(fm + pos); pos += 4; return true; };
    auto r64 = [&](uint64_t& out) -> bool { if (!need(8)) return false; out = rd64(fm + pos); pos += 8; return true; };
    auto rstr = [&](std::string& out) -> bool {
        uint64_t len = 0;
        if (!r64(len) || !need(len)) return false;
        out.assign(reinterpret_cast<const char*>(fm + pos), (size_t)len);
        pos += len;
        return true;
    };
    std::function<bool(uint32_t)> skip_val = [&](uint32_t vt) -> bool {
        switch (vt) {
            case 0: case 1: case 7: return need(1) && ((pos += 1), true);
            case 2: case 3: return need(2) && ((pos += 2), true);
            case 4: case 5: case 6: return need(4) && ((pos += 4), true);
            case 10: case 11: case 12: return need(8) && ((pos += 8), true);
            case 8: { uint64_t len = 0; if (!r64(len) || !need(len)) return false; pos += len; return true; }
            case 9: {
                uint32_t et = 0; uint64_t cnt = 0;
                if (!r32(et) || !r64(cnt)) return false;
                if (et == 0 || et == 1 || et == 7) { if (!need(cnt)) return false; pos += cnt; return true; }
                if (et == 2 || et == 3) { if (!need(cnt * 2)) return false; pos += cnt * 2; return true; }
                if (et == 4 || et == 5 || et == 6) { if (!need(cnt * 4)) return false; pos += cnt * 4; return true; }
                if (et == 10 || et == 11 || et == 12) { if (!need(cnt * 8)) return false; pos += cnt * 8; return true; }
                for (uint64_t i = 0; i < cnt; ++i) if (!skip_val(et)) return false;
                return true;
            }
            default: err = "gguf unknown kv type " + std::to_string(vt); return false;
        }
    };

    struct RawT {
        std::string name;
        std::vector<uint64_t> dims;
        uint32_t gtype = 0;
        int code = 0;
        uint64_t off = 0, end = 0;  // global offset; end of the file that holds it
        uint64_t bytes = 0;
    };
    std::vector<RawT> raws;
    std::unordered_map<std::string, int> rmap;
    int n_blocks = 40;
    uint32_t split_no = 0, split_count = 1;
    n_experts = 512;
    std::string arch, projector;
    auto parse_file = [&]() -> bool {
        pos = 4;  // past "GGUF"
        uint32_t ver = 0;
        uint64_t ntens = 0, nkv = 0, alignment = 32;
        if (!r32(ver) || !r64(ntens) || !r64(nkv)) return false;
        if (ver != 2 && ver != 3) { err = "unsupported gguf version " + std::to_string(ver); return false; }
        for (uint64_t i = 0; i < nkv; ++i) {
            std::string k;
            uint32_t vt = 0;
            if (!rstr(k) || !r32(vt)) return false;
            if (k == "general.architecture" && vt == 8) { if (!rstr(arch)) return false; continue; }
            if (k == "clip.projector_type" && vt == 8) { if (!rstr(projector)) return false; continue; }
            if ((k == "split.no" || k == "split.count") && vt == 2) {
                if (!need(2)) return false;
                (k == "split.no" ? split_no : split_count) = rd16(fm + pos);
                pos += 2;
                continue;
            }
            if (k == "general.alignment" && (vt == 4 || vt == 5)) { uint32_t v = 0; if (!r32(v)) return false; if (v) alignment = v; continue; }
            if (k == "nemochonk.block_count" && (vt == 4 || vt == 5)) { uint32_t v = 0; if (!r32(v)) return false; n_blocks = (int)v; continue; }
            if (k == "nemochonk.expert_count" && (vt == 4 || vt == 5)) { uint32_t v = 0; if (!r32(v)) return false; n_experts = (int)v; continue; }
            if (!skip_val(vt)) return false;
        }
        const size_t first = raws.size();
        for (uint64_t i = 0; i < ntens; ++i) {
            RawT t;
            uint32_t nd = 0;
            if (!rstr(t.name) || !r32(nd) || !need((uint64_t)nd * 8)) return false;
            t.dims.resize(nd);
            for (uint32_t d = 0; d < nd; ++d) if (!r64(t.dims[d])) return false;
            while (t.dims.size() > 1 && t.dims.back() == 1) t.dims.pop_back();  // some writers pad every tensor to 4 dimensions
            if (!r32(t.gtype) || !r64(t.off)) return false;
            t.code = gguf_type_to_ncx_code(t.gtype);
            rmap[t.name] = (int)raws.size();
            raws.push_back(std::move(t));
        }
        const uint64_t data_start = ((pos + alignment - 1) / alignment) * alignment;
        for (size_t i = first; i < raws.size(); ++i) {
            raws[i].off += fbase + data_start;
            raws[i].end = fbase + fsize;
        }
        return true;
    };
    if (!parse_file()) return false;
    if (split_no != 0) { err = "this is file " + std::to_string(split_no + 1) + " of a split model: give the first one (-00001-of-...)"; return false; }
    if (arch == "clip") {
        if (projector != "pixtral") { err = "mmproj gguf: projector type '" + projector + "' is not pixtral"; return false; }
        gguf_kind = GGUF_VISION;
    } else if (arch != "nemochonk") { err = "gguf general.architecture is not nemochonk (got '" + arch + "')"; return false; }
    if (split_count > 1) {
        char tail[40];
        std::snprintf(tail, sizeof tail, "-00001-of-%05u.gguf", split_count);
        const size_t tl = std::strlen(tail);
        if (path.size() <= tl || path.compare(path.size() - tl, tl, tail) != 0) { err = "a split model's first file must end in " + std::string(tail); return false; }
        const std::string stem = path.substr(0, path.size() - tl), arch0 = arch;
        const uint32_t count = split_count;
        for (uint32_t k = 1; k < count; ++k) {
            std::snprintf(tail, sizeof tail, "-%05u-of-%05u.gguf", k + 1, count);
            const uint64_t base = fbase + fsize;
            if (!open_part(stem + tail, base, err)) return false;
            fm = parts.back().map;
            fsize = parts.back().size;
            fbase = base;
            if (!parse_file()) return false;
            if (split_no != k || split_count != count) { err = stem + tail + " does not belong to this split model"; return false; }
        }
        arch = arch0;
    }
    // a draft-layer file: the last block is the MTP block and the model's own first block is not there
    const std::string mtp_bp = "blk." + std::to_string(n_blocks - 1) + ".";
    if (gguf_kind == GGUF_MODEL && rmap.count(mtp_bp + "nextn.eh_proj.weight") && !rmap.count("blk.0.attn_norm.weight")) gguf_kind = GGUF_MTP;
    {  // MXFP4 experts: all of them or none (a layer runs either on the IQ kernels or on the MXFP4 ones)
        size_t mx = 0, ex = 0;
        for (const auto& t : raws)
            if (t.name.find("_exps.weight") != std::string::npos) { ++ex; mx += t.gtype == 39; }
        if (mx != 0 && mx != ex) { err = "unsupported gguf: MXFP4 experts mixed with other types (" + std::to_string(mx) + " of " + std::to_string(ex) + " tensors)"; return false; }
        mx_blocks = mx != 0;
    }
    for (auto& t : raws) {
        if (t.gtype == 39 && (gguf_kind == GGUF_MTP || (mx_blocks && t.name.find("_exps.weight") != std::string::npos))) t.code = C_MXFP4;
        if (t.code == 0) {
            err = "unsupported gguf dtype " + std::to_string(t.gtype) + " for " + t.name +
                  " (accepted GGUF dtypes: F32, BF16, Q8_0, Q4_K, IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_XS, MXFP4; "
                  "use official GSQ-RCO IQ GGUFs, MXFP4 GGUFs, or .strata Ultra/Compact packs)";
            return false;
        }
        uint64_t cols = t.dims.empty() ? 1 : t.dims[0];
        uint64_t rows = 1;
        for (size_t d = 1; d < t.dims.size(); ++d) rows *= t.dims[d];
        t.bytes = matrix_bytes(t.code, rows, cols);
        if (t.off + t.bytes > t.end) { err = "gguf tensor " + t.name + " exceeds file size"; return false; }
    }

    auto find_raw = [&](const std::string& n) -> const RawT* {
        auto it = rmap.find(n);
        return it == rmap.end() ? nullptr : &raws[(size_t)it->second];
    };
    auto add_alias = [&](const std::string& dst_name, const RawT* r) {
        if (!r) return;
        Tensor t;
        t.name = dst_name;
        t.code = r->code;
        t.fmt = ncx_code_name(r->code);
        t.off = r->off;
        t.bytes = r->bytes;
        t.fwht = false;
        t.synth_idx = -1;
        // GGUF dims are [cols, rows, ...]; ncx Tensor::shape is [rows, cols]
        if (r->dims.size() >= 2) t.shape = {(int64_t)r->dims[1], (int64_t)r->dims[0]};
        else if (r->dims.size() == 1) t.shape = {(int64_t)r->dims[0]};
        index[t.name] = (int)tensors.size();
        tensors.push_back(std::move(t));
    };
    auto add_synth = [&](const std::string& dst_name, int code, std::vector<int64_t> shape, std::vector<uint8_t> data) {
        Tensor t;
        t.name = dst_name;
        t.code = code;
        t.fmt = ncx_code_name(code);
        t.shape = std::move(shape);
        t.bytes = data.size();
        t.fwht = false;
        t.synth_idx = (int)synth_bufs.size();
        synth_bufs.push_back(std::move(data));
        index[t.name] = (int)tensors.size();
        tensors.push_back(std::move(t));
    };
    auto add_hc_mix_diag = [&](const std::string& dst_name, const RawT* r) -> bool {
        if (!r || r->code != C_F32 || r->bytes < 36) { err = "bad hc_mix tensor for " + dst_name; return false; }
        std::vector<uint8_t> buf(12);
        const float* m = reinterpret_cast<const float*>(at(r->off));
        float d3[3] = {m[0], m[4], m[8]};
        std::memcpy(buf.data(), d3, 12);
        add_synth(dst_name, C_F32, {3}, std::move(buf));
        return true;
    };
    // Permute rows [n_hh=3, H=24, D] -> [H=24, n_hh=3, D] without touching block interiors
    auto add_hh_permuted = [&](const std::string& dst_name, const RawT* r, int H_heads, int n_hh, int D_per) -> bool {
        if (!r || r->dims.size() < 2) { err = "missing/bad GDP tensor for " + dst_name; return false; }
        const uint64_t cols = r->dims[0];
        const uint64_t rows = r->dims[1];
        if (rows != (uint64_t)(H_heads * n_hh * D_per)) { err = "unexpected GDP rows in " + r->name; return false; }
        const size_t rb = (size_t)matrix_bytes(r->code, 1, cols);
        std::vector<uint8_t> buf((size_t)rows * rb);
        const uint8_t* src = at(r->off);
        for (int h = 0; h < H_heads; ++h) {
            for (int hh = 0; hh < n_hh; ++hh) {
                const size_t src_row0 = (size_t)(hh * H_heads + h) * (size_t)D_per;
                const size_t dst_row0 = (size_t)(h * n_hh + hh) * (size_t)D_per;
                std::memcpy(buf.data() + dst_row0 * rb, src + src_row0 * rb, (size_t)D_per * rb);
            }
        }
        add_synth(dst_name, r->code, {(int64_t)rows, (int64_t)cols}, std::move(buf));
        return true;
    };

    if (gguf_kind != GGUF_MODEL) {
        // Every tensor of the companion under its .strata name, in the format its loader takes.  Conversions run on worker threads at the end.
        struct Conv { const RawT* r; size_t buf; int code; const float* col_scale; };
        std::vector<Conv> convs;
        auto want = [&](const std::string& name, uint64_t rows, uint64_t cols) -> const RawT* {
            const RawT* r = find_raw(name);
            if (!r) { if (err.empty()) err = "companion gguf: missing tensor " + name; return nullptr; }
            uint64_t n = 1;
            for (uint64_t d : r->dims) n *= d;
            const uint64_t c0 = r->dims.empty() ? 0 : r->dims[0];
            if (n != rows * cols || (r->dims.size() == 2 && c0 != cols)) {
                if (err.empty()) err = "companion gguf: tensor " + name + " has an unexpected shape";
                return nullptr;
            }
            return r;
        };
        auto put = [&](const std::string& dst, const std::string& src, int code, uint64_t rows, uint64_t cols, const float* col_scale = nullptr) {
            const RawT* r = want(src, rows, cols);
            if (!r) return;
            if (r->code != C_F32 && r->code != C_BF16 && r->code != C_Q8_0) {
                if (err.empty()) err = "companion gguf: tensor " + src + " has unsupported type " + std::to_string(r->gtype);
                return;
            }
            if (r->code == code && !col_scale) {
                add_alias(dst, r);
                tensors.back().shape = rows == 1 ? std::vector<int64_t>{(int64_t)cols} : std::vector<int64_t>{(int64_t)rows, (int64_t)cols};
                return;
            }
            if ((r->code == C_Q8_0 && cols % 32) || (code == C_S8_K && cols % 256)) {
                if (err.empty()) err = "companion gguf: tensor " + src + " cannot be converted (row length " + std::to_string(cols) + ")";
                return;
            }
            convs.push_back({r, synth_bufs.size(), code, col_scale});
            add_synth(dst, code, {(int64_t)rows, (int64_t)cols}, std::vector<uint8_t>((size_t)matrix_bytes(code, rows, cols)));
            tensors.back().fmt = code == C_S8_K ? "S8_K" : ncx_code_name(code);
        };
        std::vector<float> routed_norm;
        layer_ids.clear();
        moe_ids.clear();
        if (gguf_kind == GGUF_VISION) {
            constexpr uint64_t D = 2048, FF = 6144, O = 3072;
            n_experts = 0;
            put("vision_encoder.patch_conv.weight", "v.patch_embd.weight", C_BF16, D, 588);
            put("vision_encoder.ln_pre.weight", "v.pre_ln.weight", C_F32, 1, D);
            for (int l = 0; l < 30; ++l) {
                const std::string s = "v.blk." + std::to_string(l) + ".", d = "vision_encoder.transformer.layers." + std::to_string(l) + ".";
                put(d + "attention_norm.weight", s + "ln1.weight", C_F32, 1, D);
                put(d + "ffn_norm.weight", s + "ln2.weight", C_F32, 1, D);
                put(d + "attention.wq.weight", s + "attn_q.weight", C_S8_K, D, D);
                put(d + "attention.wk.weight", s + "attn_k.weight", C_S8_K, D, D);
                put(d + "attention.wv.weight", s + "attn_v.weight", C_S8_K, D, D);
                put(d + "attention.wo.weight", s + "attn_out.weight", C_S8_K, D, D);
                put(d + "feed_forward.w1.weight", s + "ffn_gate.weight", C_S8_K, FF, D);
                put(d + "feed_forward.w2.weight", s + "ffn_down.weight", C_S8_K, D, FF);
                put(d + "feed_forward.w3.weight", s + "ffn_up.weight", C_S8_K, FF, D);
            }
            put("pre_mm_projector_norm.weight", "mm.input_norm.weight", C_F32, 1, D);
            put("patch_merger.merging_layer.weight", "mm.patch_merger.weight", C_BF16, D, 4 * D);
            put("vision_language_adapter.w_in.weight", "mm.1.weight", C_BF16, O, D);
            put("vision_language_adapter.w_out.weight", "mm.2.weight", C_BF16, O, O);
        } else {
            constexpr uint64_t H = 3072, A = 4096, I = 4096, LT = 768, HD = 256;
            const std::string& s = mtp_bp;
            const std::string d = "mtp_layers.0.";
            put("mtp_norm_e.weight", s + "nextn.enorm.weight", C_F32, 1, H);
            put("mtp_norm_h.weight", s + "nextn.hnorm.weight", C_F32, 1, H);
            put("mtp_norm.weight", s + "nextn.shared_head_norm.weight", C_F32, 1, H);
            put("mtp_linear.weight", s + "nextn.eh_proj.weight", C_S8_K, H, 2 * H);
            put(d + "attention_norm.weight", s + "attn_norm.weight", C_F32, 1, H);
            put(d + "attention.wq.weight", s + "attn_q.weight", C_S8_K, A, H);
            put(d + "attention.wk.weight", s + "attn_k.weight", C_BF16, HD, H);
            put(d + "attention.wv.weight", s + "attn_v.weight", C_BF16, HD, H);
            put(d + "attention.wo.weight", s + "attn_output.weight", C_S8_K, H, A);
            put(d + "ffn_norm.weight", s + "ffn_norm.weight", C_F32, 1, H);
            put(d + "shortcut_moe_pre_norm.weight", s + "ffn_pre_exp_norm.weight", C_F32, 1, H);
            put(d + "gate.weight", s + "ffn_gate_inp.weight", C_F32, (uint64_t)n_experts, H);
            put(d + "router_biases", s + "exp_probs_b.bias", C_F32, 1, (uint64_t)n_experts);
            put(d + "routed_expert_down_proj.weight", s + "ffn_latent_down.weight", C_BF16, LT, H);
            // the draft step normalises the routed output without a weight: that weight is folded into the columns of the up projection
            if (const RawT* rn = find_raw(s + "ffn_routed_norm.weight")) {
                if (rn->code != C_F32 || rn->bytes != LT * 4) { err = "companion gguf: bad " + rn->name; return false; }
                routed_norm.resize(LT);
                std::memcpy(routed_norm.data(), map + rn->off, LT * 4);
            }
            put(d + "routed_expert_up_proj.weight", s + "ffn_latent_up.weight", C_BF16, H, LT, routed_norm.empty() ? nullptr : routed_norm.data());
            put(d + "shared_experts.w1.weight", s + "ffn_up_shexp.weight", C_S8_K, I, H);
            put(d + "shared_experts.w2.weight", s + "ffn_down_shexp.weight", C_S8_K, H, I);
            const RawT* eu = want(s + "ffn_up_exps.weight", (uint64_t)n_experts * I, LT);
            const RawT* ed = want(s + "ffn_down_exps.weight", (uint64_t)n_experts * LT, I);
            if (eu && ed && (eu->code != C_MXFP4 || ed->code != C_MXFP4) && err.empty()) err = "companion gguf: the draft layer's experts are not MXFP4";
            if (!err.empty()) return false;
            moe_ids.push_back(0);
            const uint32_t raw = (uint32_t)matrix_bytes(C_MXFP4, I, LT), w2off = (raw + 63u) & ~63u;
            for (int e = 0; e < n_experts; ++e) {
                Expert x;
                x.c1 = x.c2 = (uint8_t)C_MXFP4;
                x.off = eu->off + (uint64_t)e * raw;
                x.w2_file_off = ed->off + (uint64_t)e * raw;
                x.w1_raw_bytes = x.w2_raw_bytes = raw;
                x.w2off = w2off;
                x.bytes = 2 * w2off;
                x.p_hit = 1.0f / (float)n_experts;  // the file has no routing prior
                experts.push_back(x);
            }
            sec_len[4] = (uint64_t)n_experts * 2 * w2off;
        }
        if (!err.empty()) return false;
        std::atomic<size_t> next{0};
        std::vector<std::thread> workers;
        const size_t nw = std::min<size_t>(convs.size(), std::max(1u, std::min(16u, std::thread::hardware_concurrency())));
        for (size_t w = 0; w < nw; ++w)
            workers.emplace_back([&]() {
                std::vector<float> row;
                for (size_t i; (i = next.fetch_add(1)) < convs.size();) {
                    const Conv& cv = convs[i];
                    std::vector<uint8_t>& out = synth_bufs[cv.buf];
                    uint64_t n = 1;
                    for (uint64_t dm : cv.r->dims) n *= dm;
                    const size_t cols = cv.r->dims.size() == 2 ? (size_t)cv.r->dims[0] : (size_t)n;
                    const size_t rows = (size_t)n / cols, in_row = (size_t)matrix_bytes(cv.r->code, 1, cols);
                    row.resize(cols);
                    for (size_t r = 0; r < rows; ++r) {
                        companion_to_f32(cv.r->code, map + cv.r->off + r * in_row, cols, row.data());
                        if (cv.col_scale) for (size_t k = 0; k < cols; ++k) row[k] *= cv.col_scale[k];
                        if (cv.code == C_S8_K) {
                            for (size_t b = 0; b < cols / 256; ++b) encode_s8k(row.data() + b * 256, out.data() + (r * (cols / 256) + b) * 262);
                        } else {
                            uint16_t* o = reinterpret_cast<uint16_t*>(out.data()) + r * cols;
                            for (size_t k = 0; k < cols; ++k) o[k] = f32_bf16(row[k]);
                        }
                    }
                }
            });
        for (auto& t : workers) t.join();
        std::fprintf(stderr, "[ncx] GGUF opened: %s (%zu tensors)\n", gguf_kind == GGUF_MTP ? "MTP draft layer" : "vision projector", tensors.size());
        return true;
    }

    // Global tensors
    add_alias("tok_embeddings.weight", find_raw("token_embd.weight"));
    add_alias("output.weight", find_raw("output.weight"));
    add_alias("norm.weight", find_raw("output_norm.weight"));
    add_alias("wide_residual_readout.read_logit", find_raw("hc_head_read.weight"));

    sec_len[4] = 0;
    for (int b = 0; b < n_blocks; ++b) {
        const std::string bp = "blk." + std::to_string(b) + ".";
        const std::string lp = "layers." + std::to_string(b) + ".";
        layer_ids.push_back(b);

        if (const RawT* an = find_raw(bp + "attn_norm.weight")) {
            add_alias(lp + "attention_norm.weight", an);
            add_alias(lp + "attention_connection.reader.read_logit", find_raw(bp + "hc_attn_read.weight"));
            add_alias(lp + "attention_connection.writer.write_logit", find_raw(bp + "hc_attn_write.weight"));
            if (!add_hc_mix_diag(lp + "attention_connection.writer.discount.retention_logit", find_raw(bp + "hc_attn_mix.weight"))) return false;

            if (const RawT* sa = find_raw(bp + "ssm_a.weight")) {
                // GDP block: convert neg_exp_a -> A_log, permute K/V/beta/conv1d from [3, 24, D] -> [24, 3, D]
                if (sa->code != C_F32 || sa->bytes != 24 * 4) { err = "bad ssm_a in " + bp; return false; }
                std::vector<uint8_t> alog_buf(24 * 4);
                const float* saf = reinterpret_cast<const float*>(at(sa->off));
                float* alf = reinterpret_cast<float*>(alog_buf.data());
                for (int h = 0; h < 24; ++h) alf[h] = (saf[h] < 0.0f) ? std::log(-saf[h]) : saf[h];
                add_synth(lp + "attention.decay.A_log", C_F32, {24}, std::move(alog_buf));
                add_alias(lp + "attention.decay.dt_bias", find_raw(bp + "ssm_dt.bias"));
                add_alias(lp + "attention.o_norm.weight", find_raw(bp + "ssm_norm.weight"));
                add_alias(lp + "attention.wo.weight", find_raw(bp + "attn_output.weight"));
                // Permute conv1d [16896, 4] F32: Q(3072) untouched, K(3*24*128)->(24*3*128), V(3*24*64)->(24*3*64)
                const RawT* cv = find_raw(bp + "ssm_conv1d.weight");
                if (!cv || cv->code != C_F32 || cv->bytes != 16896ull * 4 * 4) { err = "bad ssm_conv1d in " + bp; return false; }
                std::vector<uint8_t> cv_buf(cv->bytes);
                const uint8_t* cvs = at(cv->off);
                constexpr size_t cv_rb = 16;  // 4 x float32
                std::memcpy(cv_buf.data(), cvs, 3072 * cv_rb);
                for (int h = 0; h < 24; ++h) {
                    for (int hh = 0; hh < 3; ++hh) {
                        std::memcpy(cv_buf.data() + (3072 + (h * 3 + hh) * 128) * cv_rb,
                                    cvs + (3072 + (hh * 24 + h) * 128) * cv_rb, 128 * cv_rb);
                        std::memcpy(cv_buf.data() + (12288 + (h * 3 + hh) * 64) * cv_rb,
                                    cvs + (12288 + (hh * 24 + h) * 64) * cv_rb, 64 * cv_rb);
                    }
                }
                add_synth(lp + "attention.w_conv1d.weight", C_F32, {16896, 4}, std::move(cv_buf));
                add_alias(lp + "attention.wq.weight", find_raw(bp + "attn_q.weight"));
                if (!add_hh_permuted(lp + "attention.wk.weight", find_raw(bp + "attn_k.weight"), 24, 3, 128)) return false;
                if (!add_hh_permuted(lp + "attention.wv.weight", find_raw(bp + "attn_v.weight"), 24, 3, 64)) return false;
                add_alias(lp + "attention.wgate.weight", find_raw(bp + "attn_gate.weight"));
                add_alias(lp + "attention.wdecay.weight", find_raw(bp + "ssm_alpha.weight"));
                if (!add_hh_permuted(lp + "attention.wbeta.weight", find_raw(bp + "ssm_beta.weight"), 24, 3, 1)) return false;
            } else {
                // DSA block
                add_alias(lp + "attention.wq.weight", find_raw(bp + "attn_q.weight"));
                add_alias(lp + "attention.wk.weight", find_raw(bp + "attn_k.weight"));
                add_alias(lp + "attention.wv.weight", find_raw(bp + "attn_v.weight"));
                add_alias(lp + "attention.wo.weight", find_raw(bp + "attn_output.weight"));
                add_alias(lp + "attention.indexer.q_input_norm.weight", find_raw(bp + "indexer.q_norm.weight"));
                add_alias(lp + "attention.indexer.q_input_norm.bias", find_raw(bp + "indexer.q_norm.bias"));
                add_alias(lp + "attention.indexer.wq_b.weight", find_raw(bp + "indexer.attn_q_b.weight"));
                add_alias(lp + "attention.indexer.wk.weight", find_raw(bp + "indexer.attn_k.weight"));
                add_alias(lp + "attention.indexer.k_norm.weight", find_raw(bp + "indexer.k_norm.weight"));
                add_alias(lp + "attention.indexer.k_norm.bias", find_raw(bp + "indexer.k_norm.bias"));
                add_alias(lp + "attention.indexer.weights_proj.weight", find_raw(bp + "indexer.proj.weight"));
            }
        }

        if (const RawT* fn = find_raw(bp + "ffn_norm.weight")) {
            add_alias(lp + "ffn_norm.weight", fn);
            add_alias(lp + "ffn_connection.reader.read_logit", find_raw(bp + "hc_ffn_read.weight"));
            add_alias(lp + "ffn_connection.writer.write_logit", find_raw(bp + "hc_ffn_write.weight"));
            if (!add_hc_mix_diag(lp + "ffn_connection.writer.discount.retention_logit", find_raw(bp + "hc_ffn_mix.weight"))) return false;

            if (const RawT* du = find_raw(bp + "ffn_up.weight")) {
                add_alias(lp + "ffn.ffn.w1.weight", du);
                add_alias(lp + "ffn.ffn.w2.weight", find_raw(bp + "ffn_down.weight"));
            } else if (const RawT* eu = find_raw(bp + "ffn_up_exps.weight")) {
                const RawT* ed = find_raw(bp + "ffn_down_exps.weight");
                if (!ed) { err = "missing ffn_down_exps in " + bp; return false; }
                moe_ids.push_back(b);
                add_alias(lp + "shortcut_moe_reader.read_logit", find_raw(bp + "hc_moe_read.weight"));
                add_alias(lp + "shortcut_moe_pre_norm.weight", find_raw(bp + "ffn_pre_exp_norm.weight"));
                add_alias(lp + "gate.weight", find_raw(bp + "ffn_gate_inp.weight"));
                add_alias(lp + "router_biases", find_raw(bp + "exp_probs_b.bias"));
                add_alias(lp + "routed_expert_down_proj.weight", find_raw(bp + "ffn_latent_down.weight"));
                add_alias(lp + "routed_expert_up_proj.weight", find_raw(bp + "ffn_latent_up.weight"));
                if (const RawT* rn = find_raw(bp + "ffn_routed_norm.weight"))
                    add_alias(lp + "routed_expert_norm.weight", rn);
                add_alias(lp + "shared_experts.w1.weight", find_raw(bp + "ffn_up_shexp.weight"));
                add_alias(lp + "shared_experts.w2.weight", find_raw(bp + "ffn_down_shexp.weight"));

                const uint32_t w1_raw = (uint32_t)matrix_bytes(eu->code, 4096, 768);
                const uint32_t w2_raw = (uint32_t)matrix_bytes(ed->code, 768, 4096);
                const uint32_t w2off  = (w1_raw + 63u) & ~63u;
                const uint32_t sb_tot = w2off + ((w2_raw + 63u) & ~63u);
                for (int e = 0; e < n_experts; ++e) {
                    Expert x;
                    x.c1 = (uint8_t)eu->code;
                    x.c2 = (uint8_t)ed->code;
                    x.flags = 0;
                    x.off = eu->off + (uint64_t)e * (uint64_t)w1_raw;
                    x.w2_file_off = ed->off + (uint64_t)e * (uint64_t)w2_raw;
                    x.w1_raw_bytes = w1_raw;
                    x.w2_raw_bytes = w2_raw;
                    x.w2off = w2off;
                    x.bytes = sb_tot;
                    x.lid = (uint32_t)b;
                    x.p_hit = 1.0f / (float)n_experts;
                    experts.push_back(x);
                    sec_len[4] += sb_tot;
                }
            }
        }
    }
    bool used_strata_prior = false;
    if (n_blocks == 40 && moe_ids.size() == (size_t)kNemoChonkPriorLayers &&
        n_experts == kNemoChonkPriorExperts &&
        experts.size() == (size_t)(kNemoChonkPriorLayers * kNemoChonkPriorExperts)) {
        for (int l = 0; l < kNemoChonkPriorLayers; ++l) {
            for (int e = 0; e < kNemoChonkPriorExperts; ++e) {
                experts[(size_t)l * (size_t)kNemoChonkPriorExperts + (size_t)e].p_hit = nemochonk_gguf_prior(l, e);
            }
        }
        used_strata_prior = true;
    }
    std::fprintf(stderr, "[ncx] GGUF opened: %d blocks (%zu MoE x %d experts = %.2f GiB packed experts%s, %zu file(s), routing prior: %s)\n",
                 n_blocks, moe_ids.size(), n_experts, sec_len[4] / 1073741824.0, mx_blocks ? ", MXFP4" : "", parts.size() + 1,
                 used_strata_prior ? "Strata 28x512" : "uniform fallback");
    return true;
}

}  // namespace ncx
