// tests/bridge/test_q4_cache_bridge.cpp - Strata Cache Bridge (include/strata/bridge/q4_cache_bridge.hpp):
// container round trip and corruption refusal, `.strata` vs GGUF head pairing, RoPE invariance to 2^20, identity
// bridge, GDN 30 -> 36 / 32 -> 48 transfer timing (CPU, and CUDA when built with it), synthetic needle retention of
// the predicted indexer keys, L0 token-id recovery, and segment-wise multi-turn idempotence.
//
//   test_q4_cache_bridge                     run every test (exit 0 only when all pass)
//   test_q4_cache_bridge --write-golden P    write the golden container the Python exporter must reproduce byte for byte
//   test_q4_cache_bridge --load P            load and validate a container (prints a one-line summary; exit 1 on refusal)
#include "strata/bridge/q4_cache_bridge.hpp"

#if defined(STRATA_BRIDGE_HAVE_CUDA)
#include <cuda_runtime.h>
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <map>
#include <numeric>
#include <string>
#include <thread>
#include <vector>

using namespace strata::bridge;

namespace {

int g_pass = 0, g_fail = 0;
void report(bool ok, const std::string& name, const std::string& detail) {
    std::printf("[%s] %s: %s\n", ok ? "PASS" : "FAIL", name.c_str(), detail.c_str());
    std::fflush(stdout);
    (ok ? g_pass : g_fail)++;
}
std::string fmt(const char* f, ...) {
    char buf[1024];
    va_list ap;
    va_start(ap, f);
    std::vsnprintf(buf, sizeof buf, f, ap);
    va_end(ap);
    return buf;
}

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed) {}
    uint64_t next() {
        s += 0x9E3779B97F4A7C15ull;
        uint64_t z = s;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31);
    }
    double uni() { return static_cast<double>(next() >> 11) * (1.0 / 9007199254740992.0); }
    double gauss() {
        double u1 = uni();
        if (u1 < 1e-300) u1 = 1e-300;
        return std::sqrt(-2.0 * std::log(u1)) * std::cos(6.283185307179586 * uni());
    }
    float g() { return static_cast<float>(gauss()); }
};

double now_ms() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

float max_abs_diff(const float* a, const float* b, size_t n) {
    float m = 0;
    for (size_t i = 0; i < n; ++i) m = std::max(m, std::fabs(a[i] - b[i]));
    return m;
}
bool bit_equal(const float* a, const float* b, size_t n) { return std::memcmp(a, b, n * sizeof(float)) == 0; }

enum class Fill { Zero, Identity, Random };

bool ends_with(const std::string& s, const char* suf) {
    const size_t n = std::strlen(suf);
    return s.size() >= n && s.compare(s.size() - n, n, suf) == 0;
}

/// A bridge file for (src, dst) with every tensor init() expects, filled as asked.
BridgeFile make_bridge(const HybridGeometry& src, const HybridGeometry& dst, uint32_t nu, uint32_t token_dim, Fill qsa, Fill gdn,
                       uint64_t seed, double gdn_scale = 1.0) {
    BridgeFile f;
    f.src = src;
    f.dst = dst;
    f.nu = nu;
    f.token_dim = token_dim;
    f.src_model = "test-src";
    f.dst_model = "test-dst";
    Rng r(seed);
    for (auto& [name, shape] : expected_bridge_tensors(f)) {
        BridgeTensor t;
        t.name = name;
        t.shape = shape;
        t.data.assign(static_cast<size_t>(t.numel()), 0.0f);
        const bool mat = ends_with(name, ".wk") || ends_with(name, ".wv") || ends_with(name, ".ixp");
        const bool bil = ends_with(name, ".a") || ends_with(name, ".b");
        if (mat) {
            const uint64_t out = shape[0], in = shape[1];
            if (qsa == Fill::Identity)
                for (uint64_t o = 0; o < std::min(out, in); ++o) t.data[o * in + o] = 1.0f;
            else if (qsa == Fill::Random)
                for (auto& x : t.data) x = static_cast<float>(r.gauss() / std::sqrt(static_cast<double>(in)));
        } else if (bil) {
            const uint64_t vt = shape[1], vs = shape[2], rows = shape[3], cols = shape[4];
            const size_t blk = static_cast<size_t>(rows * cols);
            for (uint64_t qh = 0; qh < shape[0]; ++qh)
                for (uint64_t u = 0; u < vt; ++u)
                    for (uint64_t v = 0; v < vs; ++v) {
                        float* p = t.data.data() + ((qh * vt + u) * vs + v) * blk;
                        if (gdn == Fill::Identity && u == v)
                            for (uint64_t i = 0; i < std::min(rows, cols); ++i) p[i * cols + i] = 1.0f;
                        else if (gdn == Fill::Random)
                            for (size_t i = 0; i < blk; ++i) p[i] = static_cast<float>(gdn_scale * r.gauss() / std::sqrt(static_cast<double>(cols)));
                    }
        }
        f.tensors.push_back(std::move(t));
    }
    return f;
}

HybridGeometry tiny_geometry(uint32_t n_gdn, uint32_t n_qsa, uint32_t hv) {
    HybridGeometry g;
    g.n_layers = n_gdn + n_qsa;
    g.n_gdn = n_gdn;
    g.n_qsa = n_qsa;
    g.gdn_hk = 2;
    g.gdn_hv = hv;
    g.gdn_dk = 4;
    g.gdn_dv = 4;
    g.conv_channels = 2 * 2 * 4 + hv * 4;
    g.qsa_kv_heads = 1;
    g.qsa_head_dim = 8;
    g.rope_dims = 4;
    g.idx_dim = 4;
    g.d_embed = 6;
    g.vocab = 10;
    g.ple_hist = 0;
    g.rope_theta = 1e4;
    return g;
}

/// The golden container: tiny geometries, deterministic values exact in BF16, both dtypes, the L0 codebook.  The Python
/// exporter (terminal/tools/q4_bridge_train.py, golden_bridge()) writes the same bytes.
BridgeFile make_golden() {
    BridgeFile f;
    f.src = tiny_geometry(6, 2, 4);
    f.dst = tiny_geometry(9, 3, 6);
    f.nu = 2;
    f.replay_tail = 12;
    f.token_dim = 6;
    f.flags = kBridgeFlagL0Codebook;
    f.l0_dim = 3;
    f.src_model = "golden-src";
    f.dst_model = "golden-dst";
    uint64_t ti = 0;
    for (auto& [name, shape] : expected_bridge_tensors(f)) {
        BridgeTensor t;
        t.name = name;
        t.shape = shape;
        t.dtype = (ends_with(name, ".wk") || ends_with(name, ".wv")) ? BridgeDType::BF16 : BridgeDType::F32;
        t.data.resize(static_cast<size_t>(t.numel()));
        for (uint64_t i = 0; i < t.numel(); ++i) t.data[i] = static_cast<float>(static_cast<int64_t>((i * 7 + ti * 13) % 61) - 30) * 0.125f;
        f.tensors.push_back(std::move(t));
        ++ti;
    }
    return f;
}

void refresh_crc(std::vector<uint8_t>& b) {
    const uint32_t n = b[20] | b[21] << 8 | b[22] << 16 | static_cast<uint32_t>(b[23]) << 24;
    for (int i = 0; i < 4; ++i) b[BridgeHeaderLayout::header_crc + i] = 0;
    uint32_t c = crc32(b.data(), kBridgeHeaderBytes);
    c = crc32_update(c, b.data() + kBridgeHeaderBytes, static_cast<size_t>(kBridgeEntryBytes) * n);
    for (int i = 0; i < 4; ++i) b[BridgeHeaderLayout::header_crc + i] = static_cast<uint8_t>(c >> (8 * i));
}
void put_u64_at(std::vector<uint8_t>& b, size_t off, uint64_t v) {
    for (int i = 0; i < 8; ++i) b[off + i] = static_cast<uint8_t>(v >> (8 * i));
}

// ---- 1. container ----------------------------------------------------------------------------------------------------
void test_container() {
    std::string err;
    const BridgeFile f = make_golden();
    std::vector<uint8_t> bytes;
    bool ok = serialize_bridge(f, bytes, &err);
    BridgeFile g;
    ok = ok && parse_bridge(bytes.data(), bytes.size(), g, &err);
    bool same = ok && g.src == f.src && g.dst == f.dst && g.nu == f.nu && g.token_dim == f.token_dim && g.flags == f.flags &&
                g.l0_dim == f.l0_dim && g.src_model == f.src_model && g.dst_model == f.dst_model && g.tensors.size() == f.tensors.size();
    size_t bf16_n = 0;
    for (size_t i = 0; same && i < f.tensors.size(); ++i) {
        const auto &a = f.tensors[i], &b = g.tensors[i];
        same = a.name == b.name && a.shape == b.shape && a.dtype == b.dtype && a.data.size() == b.data.size();
        for (size_t k = 0; same && k < a.data.size(); ++k) {
            const float want = a.dtype == BridgeDType::BF16 ? bf16_to_f32(f32_to_bf16(a.data[k])) : a.data[k];
            same = std::memcmp(&want, &b.data[k], 4) == 0;
        }
        bf16_n += a.dtype == BridgeDType::BF16;
    }
    // 64-byte alignment of every payload
    const uint64_t data_off = bytes[32] | static_cast<uint64_t>(bytes[33]) << 8 | static_cast<uint64_t>(bytes[34]) << 16;
    bool aligned = data_off % 64 == 0;
    for (size_t i = 0; i < f.tensors.size(); ++i) {
        const uint8_t* e = bytes.data() + kBridgeHeaderBytes + kBridgeEntryBytes * i + BridgeEntryLayout::offset;
        uint64_t off = 0;
        for (int k = 0; k < 8; ++k) off |= static_cast<uint64_t>(e[k]) << (8 * k);
        aligned = aligned && off % 64 == 0;
    }
    // file round trip
    const std::string path = "test_q4_cache_bridge_tmp.strata-bridge";
    BridgeFile h;
    const bool file_ok = write_bridge_file(path, f, &err) && load_bridge_file(path, h, &err) && h.tensors.size() == f.tensors.size();
    std::remove(path.c_str());
    CacheBridge br;
    const bool init_ok = br.init(g, &err);
    // the golden file is pinned: terminal/tools/q4_bridge_train.py asserts the same size and CRC
    const bool golden = bytes.size() == 24312 && crc32(bytes.data(), bytes.size()) == 0x3DC0A15Fu;
    report(ok && same && aligned && file_ok && init_ok && golden, "container round trip",
           fmt("%zu tensors (%zu BF16), %zu bytes, payloads 64-aligned=%d, file write/load=%d, init=%d, crc32(file)=%08x %s", f.tensors.size(),
               bf16_n, bytes.size(), aligned, file_ok, init_ok, crc32(bytes.data(), bytes.size()), err.c_str()));

    // corruption refusal: every case must be refused with a reason
    struct Case {
        const char* name;
        std::vector<uint8_t> b;
    };
    std::vector<Case> cases;
    auto add = [&](const char* name, std::vector<uint8_t> b) { cases.push_back({name, std::move(b)}); };
    add("truncated by 1 byte", std::vector<uint8_t>(bytes.begin(), bytes.end() - 1));
    add("truncated to half", std::vector<uint8_t>(bytes.begin(), bytes.begin() + bytes.size() / 2));
    add("truncated inside header", std::vector<uint8_t>(bytes.begin(), bytes.begin() + 300));
    add("empty", {});
    {
        auto b = bytes;
        b.push_back(0);
        add("trailing byte", b);
    }
    {
        auto b = bytes;
        b[0] = 'X';
        add("bad magic", b);
    }
    {
        auto b = bytes;
        b[8] = 2;
        add("newer version", b);
    }
    {
        auto b = bytes;
        b.back() ^= 0x01;
        add("payload bit flip", b);
    }
    {
        auto b = bytes;
        b[BridgeHeaderLayout::src_model] ^= 0x20;
        add("header bit flip", b);
    }
    {
        auto b = bytes;
        b[kBridgeHeaderBytes + BridgeEntryLayout::shape] ^= 0x01;
        add("index bit flip", b);
    }
    {
        auto b = bytes;
        put_u64_at(b, kBridgeHeaderBytes + kBridgeEntryBytes + BridgeEntryLayout::offset, 8);
        refresh_crc(b);
        add("misaligned payload (crc refreshed)", b);
    }
    {
        auto b = bytes;
        put_u64_at(b, kBridgeHeaderBytes + BridgeEntryLayout::nbytes, 12);
        refresh_crc(b);
        add("nbytes disagrees with shape (crc refreshed)", b);
    }
    {
        auto b = bytes;
        put_u64_at(b, kBridgeHeaderBytes + BridgeEntryLayout::offset, (bytes.size() / 64 + 1) * 64);
        refresh_crc(b);
        add("payload past the end (crc refreshed)", b);
    }
    {
        auto b = bytes;
        std::memcpy(b.data() + kBridgeHeaderBytes + kBridgeEntryBytes, b.data() + kBridgeHeaderBytes, 64);
        refresh_crc(b);
        add("duplicate name (crc refreshed)", b);
    }
    int refused = 0;
    std::string reasons;
    for (const auto& c : cases) {
        BridgeFile x;
        std::string why;
        const bool parsed = parse_bridge(c.b.data(), c.b.size(), x, &why);
        refused += !parsed && !why.empty();
        if (parsed) reasons += std::string(" ACCEPTED:") + c.name;
        else if (c.name == cases.front().name || std::strstr(c.name, "crc refreshed")) reasons += std::string(" [") + c.name + ": " + why + "]";
    }
    report(refused == static_cast<int>(cases.size()), "container corruption refusal",
           fmt("%d/%zu corrupt files refused%s", refused, cases.size(), reasons.c_str()));

    // semantic refusal by CacheBridge::init
    int sem = 0, sem_n = 0;
    auto expect_refuse = [&](BridgeFile x) {
        ++sem_n;
        CacheBridge b;
        std::string why;
        sem += !b.init(std::move(x), &why);
    };
    {
        BridgeFile x = g;
        x.tensors[0].shape[1] += 1;
        x.tensors[0].data.resize(static_cast<size_t>(x.tensors[0].numel()));
        expect_refuse(x);
    }
    {
        BridgeFile x = g;
        x.tensors.pop_back();
        expect_refuse(x);
    }
    {
        BridgeFile x = g;
        x.dst.n_layers += 1;
        expect_refuse(x);
    }
    {
        BridgeFile x = g;
        x.token_dim = 5;
        expect_refuse(x);
    }
    {
        BridgeFile x = g;
        x.dst.gdn_hk = 3;
        x.dst.gdn_hv = 9;
        expect_refuse(x);
    }
    {
        BridgeFile x = g;
        x.tensors[1].data[0] = std::nanf("");
        expect_refuse(x);
    }
    report(sem == sem_n, "bridge semantic refusal", fmt("%d/%d mismatched bridges refused (shape, missing tensor, geometry, token_dim, key heads, NaN)", sem, sem_n));
}

// ---- 2. RoPE ---------------------------------------------------------------------------------------------------------
void test_rope() {
    const int64_t positions[] = {0, 8191, 131071, 1048575};
    Rng r(7);
    const RopeConfig rc{256, 64, 1e7, RopeAngleMode::Float64};
    std::string detail;
    bool ok = true;
    for (int64_t p : positions) {
        std::vector<float> x(512), y;
        for (auto& v : x) v = r.g();
        y = x;
        rope_apply_f32(rc, p, y.data(), 2, false);
        const float moved = max_abs_diff(x.data(), y.data(), 512);
        rope_apply_f32(rc, p, y.data(), 2, true);
        const float e32 = max_abs_diff(x.data(), y.data(), 512);
        std::vector<double> d(x.begin(), x.begin() + 64), cs(33), sn(33);
        rope_cos_sin(rc, p, cs.data(), sn.data());
        rope_apply(rc, cs.data(), sn.data(), d.data(), false);
        rope_apply(rc, cs.data(), sn.data(), d.data(), true);
        double e64 = 0;
        for (int i = 0; i < 64; ++i) e64 = std::max(e64, std::fabs(d[i] - x[i]));
        // the default engine kernels' float angle vs the float64 angle at this position (pair 0 is the fastest)
        RopeConfig rf = rc;
        rf.mode = RopeAngleMode::EngineFloat32;
        std::vector<double> cf(33), sf(33);
        rope_cos_sin(rf, p, cf.data(), sf.data());
        double ang = 0;
        for (int i = 0; i < 32; ++i) ang = std::max(ang, std::fabs(std::atan2(sf[i] * cs[i] - cf[i] * sn[i], cf[i] * cs[i] + sf[i] * sn[i])));
        ok = ok && e32 <= 1e-5f && e64 <= 1e-12 && (p == 0 || moved > 1e-3f);
        detail += fmt(" pos %lld: f32-storage err %.3g, f64 err %.3g, |f32-engine angle - f64 angle| max %.3g rad;", static_cast<long long>(p), e32, e64, ang);
    }
    report(ok, "RoPE un-rotate/re-rotate invariance (64 of 256 dims, theta 1e7)", detail);
}

// ---- 3. head pairing conventions + depth matching -----------------------------------------------------------------------
void test_pairing_rules() {
    bool ok = true;
    for (uint32_t hv : {32u, 48u}) {
        const uint32_t hk = 16, vpk = hv / hk;
        for (uint32_t vh = 0; vh < hv; ++vh) {
            // strata/kernels/gdn_pairing.hpp: grouped head / (h_v / h_k), tiled head % h_k
            ok = ok && gdn_key_head(GdnPairing::Grouped, hk, vpk, vh) == vh / (hv / hk);
            ok = ok && gdn_key_head(GdnPairing::Tiled, hk, vpk, vh) == vh % hk;
            for (GdnPairing p : {GdnPairing::Grouped, GdnPairing::Tiled})
                ok = ok && gdn_physical_head(p, hk, vpk, gdn_key_head(p, hk, vpk, vh), gdn_sub_head(p, hk, vpk, vh)) == vh;
        }
    }
    std::string d;
    for (uint32_t l = 0; l < 12; ++l) {
        const auto s = depth_matched_layers(l, 12, 10, 2);
        d += fmt("%u:{%u,%u} ", l, s[0], s[1]);
        ok = ok && s.size() == 2 && s[0] != s[1] && (s[0] < 10 && s[1] < 10);
    }
    for (uint32_t l = 0; l < 10; ++l) ok = ok && depth_matched_layers(l, 10, 10, 2)[0] == l;
    std::string gd;
    for (uint32_t l : {0u, 1u, 17u, 34u, 35u}) gd += fmt("%u->%u ", l, depth_matched_layers(l, 36, 30, 1)[0]);
    report(ok, "pairing rules + depth matching", "qwen4 10->flash 12 QSA sources " + d + "| GDN 36<-30: " + gd);
}

// ---- 4. identity bridge ------------------------------------------------------------------------------------------------
void embed_hash(int32_t id, float* out, uint32_t n) {
    Rng r(0xE0000000ull + static_cast<uint64_t>(id));
    for (uint32_t i = 0; i < n; ++i) out[i] = r.g();
}

void test_identity() {
    std::string err;
    const HybridGeometry g = geometry_qwen4_35b_a3b();
    CacheBridge br;
    if (!br.init(make_bridge(g, g, 2, g.d_embed, Fill::Identity, Fill::Identity, 1), &err)) {
        report(false, "identity bridge", "init: " + err);
        return;
    }
    const int64_t T = 64;
    const uint32_t kv = g.kv_width();
    Rng r(11);
    std::vector<std::vector<float>> sk(g.n_qsa), sv(g.n_qsa), dk(g.n_qsa), dv(g.n_qsa);
    std::vector<QsaLayerConstView> src(g.n_qsa);
    std::vector<QsaLayerView> dst(g.n_qsa);
    for (uint32_t l = 0; l < g.n_qsa; ++l) {
        sk[l].resize(T * kv);
        sv[l].resize(T * kv);
        for (auto& x : sk[l]) x = r.g();
        for (auto& x : sv[l]) x = r.g();
        dk[l].assign(T * kv, -1.0f);
        dv[l].assign(T * kv, -1.0f);
        src[l] = {sk[l].data(), sv[l].data(), kv};
        dst[l] = {dk[l].data(), dv[l].data(), kv};
    }
    std::vector<int32_t> ids(T);
    for (auto& id : ids) id = static_cast<int32_t>(r.next() % g.vocab);
    const EmbedFn embed = [&](int32_t id, float* out) { embed_hash(id, out, g.d_embed); };
    std::vector<float> ix(static_cast<size_t>(g.n_qsa) * T * g.idx_dim);
    std::string detail;
    bool ok = true;
    for (int64_t pos_base : {int64_t(0), int64_t(1048575 - (T - 1))}) {
        TranslateOptions opt;
        opt.pos_base = pos_base;
        const double t0 = now_ms();
        ok = ok && br.translate_qsa(src.data(), dst.data(), 0, T, ids.data(), embed, ix.data(), opt, &err);
        const double ms = now_ms() - t0;
        float mk = 0, mv = 0, mi = 0;
        const RopeConfig rc{g.qsa_head_dim, g.rope_dims, g.rope_theta, RopeAngleMode::Float64};
        for (uint32_t l = 0; l < g.n_qsa; ++l) {
            mk = std::max(mk, max_abs_diff(sk[l].data(), dk[l].data(), T * kv));
            mv = std::max(mv, max_abs_diff(sv[l].data(), dv[l].data(), T * kv));
            for (int64_t t = 0; t < T; ++t) {   // P = [I 0]: raw indexer key = first 128 channels of unrot(K)
                std::vector<double> h(sk[l].begin() + t * kv, sk[l].begin() + t * kv + g.qsa_head_dim), cs(33), sn(33);
                rope_cos_sin(rc, pos_base + t, cs.data(), sn.data());
                rope_apply(rc, cs.data(), sn.data(), h.data(), true);
                for (uint32_t i = 0; i < g.idx_dim; ++i)
                    mi = std::max(mi, std::fabs(static_cast<float>(h[i]) - ix[(static_cast<size_t>(l) * T + t) * g.idx_dim + i]));
            }
        }
        ok = ok && mk == 0.0f && mv == 0.0f && mi == 0.0f;
        detail += fmt(" positions %lld..%lld: max|dK| %.3g max|dV| %.3g max|d ix_raw| %.3g (%.1f ms, 10 layers x %lld tok, in=%u);",
                      static_cast<long long>(pos_base), static_cast<long long>(pos_base + T - 1), mk, mv, mi, ms, static_cast<long long>(T),
                      2 * kv + g.d_embed);
    }
    // GDN: A = B = I
    const size_t per = static_cast<size_t>(g.gdn_dk) * g.gdn_hv * g.gdn_dv;
    std::vector<float> ss(per * g.n_gdn), ds(per * g.n_gdn, -1.0f);
    for (auto& x : ss) x = r.g();
    std::vector<const float*> sp(g.n_gdn);
    std::vector<float*> dp(g.n_gdn);
    for (uint32_t l = 0; l < g.n_gdn; ++l) {
        sp[l] = ss.data() + l * per;
        dp[l] = ds.data() + l * per;
    }
    ok = ok && br.translate_gdn(sp.data(), {}, dp.data(), {}, {}, &err);
    const float mg = max_abs_diff(ss.data(), ds.data(), ss.size());
    // into the GGUF layout and back
    std::vector<float> dt(per * g.n_gdn), back(per);
    for (uint32_t l = 0; l < g.n_gdn; ++l) dp[l] = dt.data() + l * per;
    const GdnCacheLayout gguf{GdnPairing::Tiled, GdnStateOrder::HeadRowCol};
    ok = ok && br.translate_gdn(sp.data(), {}, dp.data(), gguf, {}, &err);
    float mg2 = 0;
    for (uint32_t l = 0; l < g.n_gdn; ++l) {
        gdn_relayout_state(g, dp[l], gguf, back.data(), {});
        mg2 = std::max(mg2, max_abs_diff(sp[l], back.data(), per));
    }
    ok = ok && mg == 0.0f && mg2 == 0.0f;
    detail += fmt(" GDN 30 layers x 32 heads: max|dS| %.3g (same layout), %.3g (via GGUF tiled/head-major)", mg, mg2);
    report(ok, "identity bridge reproduces the source exactly", detail + (ok ? "" : " " + err));
}

// ---- 5. head-pairing equivalence + GDN timing (Qwen4-35B-A3B -> Qwen3.8-Flash-Next) -------------------------------------
void test_gdn_transfer() {
    std::string err;
    const HybridGeometry S = geometry_qwen4_35b_a3b(), D = geometry_qwen38_flash_next();
    CacheBridge br;
    BridgeFile bf = make_bridge(S, D, 2, 0, Fill::Zero, Fill::Random, 3);
    const double tb = now_ms();
    if (!br.init(std::move(bf), &err)) {
        report(false, "GDN transfer", "init: " + err);
        return;
    }
    const double init_ms = now_ms() - tb;
    const size_t ps = static_cast<size_t>(S.gdn_dk) * S.gdn_hv * S.gdn_dv, pd = static_cast<size_t>(D.gdn_dk) * D.gdn_hv * D.gdn_dv;
    Rng r(5);
    std::vector<float> logical(ps * S.n_gdn);
    for (auto& x : logical) x = r.g();
    const GdnCacheLayout L1{GdnPairing::Grouped, GdnStateOrder::RowHeadCol}, L2{GdnPairing::Tiled, GdnStateOrder::RowHeadCol},
        L3{GdnPairing::Tiled, GdnStateOrder::HeadRowCol}, L4{GdnPairing::Grouped, GdnStateOrder::HeadRowCol};
    auto relay = [&](GdnCacheLayout to) {
        std::vector<float> o(logical.size());
        for (uint32_t l = 0; l < S.n_gdn; ++l) gdn_relayout_state(S, logical.data() + l * ps, L1, o.data() + l * ps, to);
        return o;
    };
    auto run = [&](const std::vector<float>& src, GdnCacheLayout sl, GdnCacheLayout dl, std::vector<float>& out, int threads) {
        out.assign(pd * D.n_gdn, 0.0f);
        std::vector<const float*> sp(S.n_gdn);
        std::vector<float*> dp(D.n_gdn);
        for (uint32_t l = 0; l < S.n_gdn; ++l) sp[l] = src.data() + l * ps;
        for (uint32_t l = 0; l < D.n_gdn; ++l) dp[l] = out.data() + l * pd;
        TranslateOptions opt;
        opt.n_threads = threads;
        const double t0 = now_ms();
        const bool ok = br.translate_gdn(sp.data(), sl, dp.data(), dl, opt, &err);
        return ok ? now_ms() - t0 : -1.0;
    };
    std::vector<float> o1, o2, o3, o4, o5, back(pd);
    const std::vector<float> s2 = relay(L2), s3 = relay(L3), s4 = relay(L4);
    bool ok = run(logical, L1, L1, o1, 0) >= 0 && run(s2, L2, L1, o2, 0) >= 0 && run(s3, L3, L1, o3, 0) >= 0 && run(s4, L4, L1, o4, 0) >= 0 &&
              run(logical, L1, L3, o5, 0) >= 0;
    float m5 = 0;
    for (uint32_t l = 0; ok && l < D.n_gdn; ++l) {
        gdn_relayout_state(D, o5.data() + l * pd, L3, back.data(), L1);
        m5 = std::max(m5, max_abs_diff(o1.data() + l * pd, back.data(), pd));
    }
    const float m2 = max_abs_diff(o1.data(), o2.data(), o1.size()), m3 = max_abs_diff(o1.data(), o3.data(), o1.size()),
                m4 = max_abs_diff(o1.data(), o4.data(), o1.size());
    ok = ok && m2 == 0.0f && m3 == 0.0f && m4 == 0.0f && m5 == 0.0f;
    report(ok, ".strata grouped vs GGUF tiled head pairing -> identical translation",
           fmt("same logical state in 4 source layouts (grouped/tiled x row-head-col/head-row-col): max diff vs grouped %.3g %.3g %.3g; "
               "GGUF-layout target re-laid to grouped: %.3g %s",
               m2, m3, m4, m5, err.c_str()));

    // CPU timing: all threads, and one thread
    std::vector<double> ts;
    for (int i = 0; i < 3; ++i) ts.push_back(run(logical, L1, L1, o2, 0));
    const double one = run(logical, L1, L1, o3, 1);
    std::sort(ts.begin(), ts.end());
    const double gflop = 2.0 * 2.0 * 128.0 * 128.0 * 128.0 * D.n_gdn * D.gdn_hk * D.vpk() * S.vpk() / 1e9;
    double mx = 0;
    for (float x : o1) mx = std::max(mx, static_cast<double>(std::fabs(x)));
    report(ts[0] > 0 && bit_equal(o1.data(), o2.data(), o1.size()), "GDN O(1) transfer 30->36 layers, 32->48 heads (CPU)",
           fmt("%u threads: best %.1f ms, median %.1f ms; 1 thread %.1f ms; %.1f GFLOP (dense A,B: %u GEMM pairs 128^3); init/validate %.0f ms; "
               "state %.1f MiB -> %.1f MiB",
               static_cast<unsigned>(std::max(1u, std::thread::hardware_concurrency())), ts[0], ts[1], one, gflop,
               D.n_gdn * D.gdn_hk * D.vpk() * S.vpk(), init_ms, ps * S.n_gdn * 4.0 / 1048576.0, pd * D.n_gdn * 4.0 / 1048576.0));

#if defined(STRATA_BRIDGE_HAVE_CUDA)
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev == 0) {
        std::printf("[SKIP] GDN transfer (CUDA): no CUDA device\n");
        return;
    }
    cudaDeviceProp prop{};
    cudaGetDeviceProperties(&prop, 0);
    GdnDeviceBridge* dev = gdn_device_create(br, &err);
    if (!dev) {
        report(false, "GDN transfer (CUDA)", err);
        return;
    }
    float *d_s1 = nullptr, *d_s3 = nullptr, *d_o = nullptr;
    cudaMalloc(&d_s1, logical.size() * 4);
    cudaMalloc(&d_s3, logical.size() * 4);
    cudaMalloc(&d_o, pd * D.n_gdn * 4);
    cudaMemcpy(d_s1, logical.data(), logical.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_s3, s3.data(), s3.size() * 4, cudaMemcpyHostToDevice);
    std::vector<const float*> sp1(S.n_gdn), sp3(S.n_gdn);
    std::vector<float*> dpp(D.n_gdn);
    for (uint32_t l = 0; l < S.n_gdn; ++l) {
        sp1[l] = d_s1 + l * ps;
        sp3[l] = d_s3 + l * ps;
    }
    for (uint32_t l = 0; l < D.n_gdn; ++l) dpp[l] = d_o + l * pd;
    bool gok = gdn_device_translate(dev, sp1.data(), L1, dpp.data(), L1, nullptr, &err);
    gok = gok && cudaDeviceSynchronize() == cudaSuccess;
    std::vector<float> g1(pd * D.n_gdn), g3(pd * D.n_gdn);
    cudaMemcpy(g1.data(), d_o, g1.size() * 4, cudaMemcpyDeviceToHost);
    gok = gok && gdn_device_translate(dev, sp3.data(), L3, dpp.data(), L1, nullptr, &err) && cudaDeviceSynchronize() == cudaSuccess;
    cudaMemcpy(g3.data(), d_o, g3.size() * 4, cudaMemcpyDeviceToHost);
    const float gd = max_abs_diff(g1.data(), o1.data(), g1.size());
    const bool gpair = bit_equal(g1.data(), g3.data(), g1.size());
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    const int iters = 20;
    cudaEventRecord(e0);
    for (int i = 0; i < iters; ++i) gok = gok && gdn_device_translate(dev, sp1.data(), L1, dpp.data(), L1, nullptr, &err);
    cudaEventRecord(e1);
    cudaEventSynchronize(e1);
    float gms = 0;
    cudaEventElapsedTime(&gms, e0, e1);
    gms /= iters;
    report(gok && gpair && gd <= 1e-4 * mx, "GDN O(1) transfer 30->36 layers, 32->48 heads (CUDA)",
           fmt("%s (sm_%d%d): %.3f ms per full-state transfer (avg of %d, FP32 batched GEMM, %.0f GFLOP/s); max|GPU-CPU| %.3g (max|S'| %.3g); "
               "tiled source on GPU bit-identical to grouped: %d %s",
               prop.name, prop.major, prop.minor, gms, iters, gflop / (gms / 1000.0), gd, mx, gpair, err.c_str()));
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    cudaFree(d_s1);
    cudaFree(d_s3);
    cudaFree(d_o);
    gdn_device_destroy(dev);
#else
    std::printf("[SKIP] GDN transfer (CUDA): built without STRATA_BRIDGE_HAVE_CUDA\n");
#endif
}

// ---- 6. synthetic needle retention -----------------------------------------------------------------------------------
// Ridge: solve (X^T X + lam I) W = X^T Y for centred X, Y (n x d, n x k); returns W (d x k) and bias (k).
bool ridge(const std::vector<double>& X, const std::vector<double>& Y, size_t n, size_t d, size_t k, double lam, std::vector<double>& W,
           std::vector<double>& bias) {
    std::vector<double> mx(d, 0), my(k, 0);
    for (size_t i = 0; i < n; ++i) {
        for (size_t j = 0; j < d; ++j) mx[j] += X[i * d + j];
        for (size_t j = 0; j < k; ++j) my[j] += Y[i * k + j];
    }
    for (auto& v : mx) v /= static_cast<double>(n);
    for (auto& v : my) v /= static_cast<double>(n);
    std::vector<double> G(d * d, 0), R(d * k, 0), xc(d);
    for (size_t i = 0; i < n; ++i) {
        for (size_t j = 0; j < d; ++j) xc[j] = X[i * d + j] - mx[j];
        for (size_t a = 0; a < d; ++a) {
            const double xa = xc[a];
            double* g = &G[a * d];
            for (size_t b = a; b < d; ++b) g[b] += xa * xc[b];
            for (size_t j = 0; j < k; ++j) R[a * k + j] += xa * (Y[i * k + j] - my[j]);
        }
    }
    for (size_t a = 0; a < d; ++a) {
        for (size_t b = 0; b < a; ++b) G[a * d + b] = G[b * d + a];
        G[a * d + a] += lam;
    }
    // Cholesky G = L L^T
    for (size_t j = 0; j < d; ++j) {
        double s = G[j * d + j];
        for (size_t p = 0; p < j; ++p) s -= G[j * d + p] * G[j * d + p];
        if (s <= 0) return false;
        const double ljj = std::sqrt(s);
        G[j * d + j] = ljj;
        for (size_t i = j + 1; i < d; ++i) {
            double t = G[i * d + j];
            for (size_t p = 0; p < j; ++p) t -= G[i * d + p] * G[j * d + p];
            G[i * d + j] = t / ljj;
        }
    }
    W.assign(d * k, 0);
    for (size_t c = 0; c < k; ++c) {
        std::vector<double> z(d);
        for (size_t i = 0; i < d; ++i) {
            double t = R[i * k + c];
            for (size_t p = 0; p < i; ++p) t -= G[i * d + p] * z[p];
            z[i] = t / G[i * d + i];
        }
        for (size_t ii = d; ii-- > 0;) {
            double t = z[ii];
            for (size_t p = ii + 1; p < d; ++p) t -= G[p * d + ii] * W[p * k + c];
            W[ii * k + c] = t / G[ii * d + ii];
        }
    }
    bias.assign(k, 0);
    for (size_t c = 0; c < k; ++c) {
        double t = my[c];
        for (size_t j = 0; j < d; ++j) t -= mx[j] * W[j * k + c];
        bias[c] = t;
    }
    return true;
}

void test_needle() {
    std::string err;
    // the Qwen4-35B-A3B -> Qwen3.8-Flash-Next QSA stacks (10 -> 12 layers, 2 x 256 K/V, 128-d indexer, 64-d RoPE at
    // theta 1e7); the token embedding is shortened to 64 dims and the vocabulary to 4096 to keep the fit small
    HybridGeometry S = geometry_qwen4_35b_a3b(), D = geometry_qwen38_flash_next();
    for (HybridGeometry* g : {&S, &D}) {
        g->n_layers = g->n_qsa;
        g->n_gdn = 0;
        g->d_embed = 64;
        g->vocab = 4096;
    }
    const uint32_t kvS = S.kv_width(), kvT = D.kv_width(), tok = 64, ix = D.idx_dim, nq = D.n_qsa, ns = S.n_qsa;
    const uint32_t in = 2 * kvS + tok, pin = kvT + tok;
    BridgeFile f = make_bridge(S, D, 2, tok, Fill::Random, Fill::Zero, 21);   // W^K, W^V: the planted (ideal) K/V map
    Rng r(99);
    std::vector<float> E(static_cast<size_t>(S.vocab) * tok);
    for (auto& x : E) x = r.g();
    const EmbedFn embed = [&](int32_t id, float* out) { std::memcpy(out, &E[static_cast<size_t>(id) * tok], tok * 4); };
    // planted world: source unrot K_s = M_s e(id) + 0.5 n;  target K_T = W [K_s1 || K_s2 || e] + 0.3 n (not predictable);
    // target raw indexer key = P_true [K_T || e] + c_true
    std::vector<std::vector<float>> M(ns), Ptrue(nq), ctrue(nq), gamma(nq);
    for (auto& m : M) {
        m.resize(static_cast<size_t>(kvS) * tok);
        for (auto& x : m) x = static_cast<float>(r.gauss() / 8.0);
    }
    for (uint32_t l = 0; l < nq; ++l) {
        Ptrue[l].resize(static_cast<size_t>(ix) * pin);
        for (auto& x : Ptrue[l]) x = static_cast<float>(r.gauss() / std::sqrt(static_cast<double>(pin)));
        ctrue[l].resize(ix);
        for (auto& x : ctrue[l]) x = static_cast<float>(0.1 * r.gauss());
        gamma[l].resize(ix);
        for (auto& x : gamma[l]) x = static_cast<float>(1.0 + 0.1 * r.gauss());
    }
    const RopeConfig rs{S.qsa_head_dim, S.rope_dims, S.rope_theta, RopeAngleMode::Float64};
    const RopeConfig rd{D.qsa_head_dim, D.rope_dims, D.rope_theta, RopeAngleMode::Float64};
    struct Seq {
        int64_t T;
        std::vector<int32_t> ids;
        std::vector<std::vector<float>> sk, sv, tk_unrot, raw;   // source K/V (rotated), target K unrot, native raw idx
    };
    auto make_seq = [&](int64_t T, int64_t needle_block, uint64_t seed) {
        Rng q(seed);
        Seq s;
        s.T = T;
        s.ids.resize(T);
        for (int64_t t = 0; t < T; ++t) s.ids[t] = static_cast<int32_t>(q.next() % (S.vocab - 8));
        if (needle_block >= 0)
            for (int j = 0; j < 4; ++j) s.ids[needle_block * 4 + j] = static_cast<int32_t>(S.vocab - 8 + j);   // rare needle tokens
        s.sk.assign(ns, std::vector<float>(T * kvS));
        s.sv.assign(ns, std::vector<float>(T * kvS));
        std::vector<std::vector<double>> ku(ns, std::vector<double>(T * kvS));
        for (uint32_t l = 0; l < ns; ++l)
            for (int64_t t = 0; t < T; ++t) {
                const float* e = &E[static_cast<size_t>(s.ids[t]) * tok];
                std::vector<double> h(kvS), cs(33), sn(33);
                for (uint32_t i = 0; i < kvS; ++i) {
                    double a = 0.5 * q.gauss();
                    for (uint32_t j = 0; j < tok; ++j) a += M[l][static_cast<size_t>(i) * tok + j] * e[j];
                    h[i] = a;
                    ku[l][t * kvS + i] = a;
                    s.sv[l][t * kvS + i] = q.g();
                }
                rope_cos_sin(rs, t, cs.data(), sn.data());
                for (uint32_t hh = 0; hh < S.qsa_kv_heads; ++hh) rope_apply(rs, cs.data(), sn.data(), h.data() + hh * S.qsa_head_dim, false);
                for (uint32_t i = 0; i < kvS; ++i) s.sk[l][t * kvS + i] = static_cast<float>(h[i]);
            }
        s.tk_unrot.assign(nq, std::vector<float>(T * kvT));
        s.raw.assign(nq, std::vector<float>(T * ix));
        for (uint32_t l = 0; l < nq; ++l) {
            const auto src = depth_matched_layers(l, nq, ns, 2);
            const float* W = f.find(qsa_tensor_name(l, "wk"))->data.data();
            for (int64_t t = 0; t < T; ++t) {
                const float* e = &E[static_cast<size_t>(s.ids[t]) * tok];
                std::vector<double> x(in), kt(kvT);
                for (uint32_t i = 0; i < kvS; ++i) {
                    x[i] = ku[src[0]][t * kvS + i];
                    x[kvS + i] = ku[src[1]][t * kvS + i];
                }
                for (uint32_t j = 0; j < tok; ++j) x[2 * kvS + j] = e[j];
                for (uint32_t o = 0; o < kvT; ++o) {
                    double a = 0.3 * q.gauss();
                    for (uint32_t i = 0; i < in; ++i) a += static_cast<double>(W[static_cast<size_t>(o) * in + i]) * x[i];
                    kt[o] = a;
                    s.tk_unrot[l][t * kvT + o] = static_cast<float>(a);
                }
                for (uint32_t o = 0; o < ix; ++o) {
                    double a = ctrue[l][o];
                    for (uint32_t i = 0; i < kvT; ++i) a += static_cast<double>(Ptrue[l][static_cast<size_t>(o) * pin + i]) * kt[i];
                    for (uint32_t j = 0; j < tok; ++j) a += static_cast<double>(Ptrue[l][static_cast<size_t>(o) * pin + kvT + j]) * e[j];
                    s.raw[l][t * ix + o] = static_cast<float>(a);
                }
            }
        }
        return s;
    };
    auto translate = [&](CacheBridge& br, const Seq& s, std::vector<std::vector<float>>& dk, std::vector<float>* raw) {
        std::vector<std::vector<float>> dv(nq, std::vector<float>(s.T * kvT));
        dk.assign(nq, std::vector<float>(s.T * kvT));
        std::vector<QsaLayerConstView> sv(ns);
        std::vector<QsaLayerView> dvw(nq);
        for (uint32_t l = 0; l < ns; ++l) sv[l] = {s.sk[l].data(), s.sv[l].data(), kvS};
        for (uint32_t l = 0; l < nq; ++l) dvw[l] = {dk[l].data(), dv[l].data(), kvT};
        if (raw) raw->assign(static_cast<size_t>(nq) * s.T * ix, 0.0f);
        return br.translate_qsa(sv.data(), dvw.data(), 0, s.T, s.ids.data(), embed, raw ? raw->data() : nullptr, {}, &err);
    };
    const double t_start = now_ms();
    // calibration: fit P_l, c_l by ridge on the translated (un-rotated) K of a needle-free sequence
    const int64_t Tc = 2048;
    const Seq cal = make_seq(Tc, -1, 1234);
    CacheBridge br0;
    if (!br0.init(f, &err)) {
        report(false, "needle retention", err);
        return;
    }
    std::vector<std::vector<float>> dk;
    if (!translate(br0, cal, dk, nullptr)) {
        report(false, "needle retention", err);
        return;
    }
    std::vector<double> fit_err(nq, 0);
    std::vector<std::thread> pool;
    bool fit_ok = true;
    for (uint32_t l = 0; l < nq; ++l)
        pool.emplace_back([&, l] {
            std::vector<double> X(static_cast<size_t>(Tc) * pin), Y(static_cast<size_t>(Tc) * ix), W, b;
            for (int64_t t = 0; t < Tc; ++t) {
                std::vector<double> h(dk[l].begin() + t * kvT, dk[l].begin() + (t + 1) * kvT), cs(33), sn(33);
                rope_cos_sin(rd, t, cs.data(), sn.data());
                for (uint32_t hh = 0; hh < D.qsa_kv_heads; ++hh) rope_apply(rd, cs.data(), sn.data(), h.data() + hh * D.qsa_head_dim, true);
                for (uint32_t i = 0; i < kvT; ++i) X[t * pin + i] = h[i];
                for (uint32_t j = 0; j < tok; ++j) X[t * pin + kvT + j] = E[static_cast<size_t>(cal.ids[t]) * tok + j];
                for (uint32_t o = 0; o < ix; ++o) Y[t * ix + o] = cal.raw[l][t * ix + o];
            }
            if (!ridge(X, Y, Tc, pin, ix, 1.0, W, b)) {
                fit_ok = false;
                return;
            }
            BridgeTensor* P = f.find(qsa_tensor_name(l, "ixp"));
            BridgeTensor* C = f.find(qsa_tensor_name(l, "ixc"));
            for (uint32_t o = 0; o < ix; ++o) {
                for (uint32_t i = 0; i < pin; ++i) P->data[static_cast<size_t>(o) * pin + i] = static_cast<float>(W[static_cast<size_t>(i) * ix + o]);
                C->data[o] = static_cast<float>(b[o]);
            }
        });
    for (auto& t : pool) t.join();
    // through the container, as a deployed bridge would arrive
    std::vector<uint8_t> bytes;
    BridgeFile g;
    CacheBridge br;
    if (!fit_ok || !serialize_bridge(f, bytes, &err) || !parse_bridge(bytes.data(), bytes.size(), g, &err) || !br.init(std::move(g), &err)) {
        report(false, "needle retention", "fit/serialize: " + err);
        return;
    }
    const double fit_ms = now_ms() - t_start;
    // evaluation: a needle block in the middle of an 8192-token context
    const int64_t T = 8192, nb = T / 4, needle = 1311;
    const Seq ev = make_seq(T, needle, 777);
    std::vector<float> raw;
    if (!translate(br, ev, dk, &raw)) {
        report(false, "needle retention", err);
        return;
    }
    double rel_err = 0, rel_n = 0;
    for (uint32_t l = 0; l < nq; ++l)
        for (int64_t t = 0; t < T; ++t)
            for (uint32_t o = 0; o < ix; ++o) {
                const double d = raw[(static_cast<size_t>(l) * T + t) * ix + o] - ev.raw[l][t * ix + o];
                rel_err += d * d;
                rel_n += static_cast<double>(ev.raw[l][t * ix + o]) * ev.raw[l][t * ix + o];
            }
    // queries: per (layer, step) the native pooled needle key plus noise of eta times its RMS per channel; block scores
    // q . pooled_b over the 2048 blocks; retained when the needle block is in the top k
    const int n_steps = 64;
    const int ks[] = {512, 64};   // 512 blocks = the engine's 2048-cell selection budget (idx_top_k)
    const double etas[] = {2.0, 4.0};
    std::map<std::pair<int, int>, std::pair<int, int>> kept;   // (k, eta idx) -> (native, predicted)
    int pairs = 0;
    for (uint32_t l = 0; l < nq; ++l) {
        IxPooledBuilder nat, pre;
        nat.reset(D, gamma[l], 0, T, RopeAngleMode::Float64, &err);
        pre.reset(D, gamma[l], 0, T, RopeAngleMode::Float64, &err);
        nat.append(ev.raw[l].data(), 0, T, &err);
        pre.append(raw.data() + static_cast<size_t>(l) * T * ix, 0, T, &err);
        const float* nk = nat.pooled().data() + static_cast<size_t>(needle) * ix;
        Rng q(4242 + l);
        for (int st = 0; st < n_steps; ++st) {
            ++pairs;
            std::vector<double> noise(ix);
            for (auto& v : noise) v = q.gauss();
            for (int ei = 0; ei < 2; ++ei) {
                std::vector<double> qv(ix);
                for (uint32_t i = 0; i < ix; ++i) qv[i] = nk[i] + etas[ei] * noise[i];
                for (const IxPooledBuilder* b : {&nat, &pre}) {
                    std::vector<double> sc(nb);
                    for (int64_t bb = 0; bb < nb; ++bb) {
                        double s = 0;
                        const float* kp = b->pooled().data() + static_cast<size_t>(bb) * ix;
                        for (uint32_t i = 0; i < ix; ++i) s += qv[i] * kp[i];
                        sc[bb] = s;
                    }
                    int64_t rank = 0;
                    for (int64_t bb = 0; bb < nb; ++bb) rank += sc[bb] > sc[needle];
                    for (int k : ks) {
                        auto& kp = kept[{k, ei}];
                        (b == &nat ? kp.first : kp.second) += rank < k;
                    }
                }
            }
        }
    }
    std::string detail = fmt("fit P_l by ridge on %lld calibration tokens (translated K, 12 layers, %.1f s incl. synthesis); raw-key rel. error "
                             "%.3f; %d (layer, step) pairs, needle block %lld of %lld:",
                             static_cast<long long>(Tc), fit_ms / 1000.0, std::sqrt(rel_err / rel_n), pairs, static_cast<long long>(needle),
                             static_cast<long long>(nb));
    double main_pred = 0;
    for (int k : ks)
        for (int ei = 0; ei < 2; ++ei) {
            const auto kp = kept[{k, ei}];
            const double pn = 100.0 * kp.first / pairs, pp = 100.0 * kp.second / pairs;
            if (k == 512 && ei == 0) main_pred = pp;
            detail += fmt(" [top-%d blocks, query noise %.0fx: native %.2f%%, predicted %.2f%%]", k, etas[ei], pn, pp);
        }
    report(main_pred >= 99.6, "synthetic needle retention of predicted indexer keys (target >= 99.6% at top-512, noise 2x)", detail);
}

// ---- 7. L0 token-id recovery + multi-turn segments --------------------------------------------------------------------
void test_multiturn() {
    std::string err;
    HybridGeometry S = tiny_geometry(6, 2, 4), D = tiny_geometry(9, 3, 6);
    for (HybridGeometry* g : {&S, &D}) {
        g->qsa_head_dim = 32;
        g->rope_dims = 8;
        g->idx_dim = 16;
        g->d_embed = 8;
        g->vocab = 64;
        g->gdn_dk = g->gdn_dv = 8;
        g->conv_channels = 2 * g->gdn_hk * 8 + g->gdn_hv * 8;
        g->ple_hist = 9;
    }
    BridgeFile f = make_bridge(S, D, 2, 8, Fill::Random, Fill::Random, 31);
    // L0 codebook: source layer-0 unrot K = Mtok e(id) + small noise; codebook row v = proj Mtok e(v)
    f.flags |= kBridgeFlagL0Codebook;
    f.l0_dim = 16;
    Rng r(17);
    const uint32_t kvS = S.kv_width(), kvT = D.kv_width(), tok = 8;
    std::vector<float> E(64 * tok), Mt(static_cast<size_t>(kvS) * tok), proj(16 * kvS);
    for (auto& x : E) x = r.g();
    for (auto& x : Mt) x = r.g();
    for (auto& x : proj) x = static_cast<float>(r.gauss() / std::sqrt(static_cast<double>(kvS)));
    BridgeTensor P{"l0.proj", BridgeDType::F32, {16, kvS}, proj}, C{"l0.codebook", BridgeDType::F32, {64, 16}, std::vector<float>(64 * 16)};
    for (uint32_t v = 0; v < 64; ++v) {
        std::vector<double> k(kvS);
        for (uint32_t i = 0; i < kvS; ++i)
            for (uint32_t j = 0; j < tok; ++j) k[i] += Mt[i * tok + j] * E[v * tok + j];
        for (uint32_t o = 0; o < 16; ++o) {
            double a = 0;
            for (uint32_t i = 0; i < kvS; ++i) a += proj[o * kvS + i] * k[i];
            C.data[v * 16 + o] = static_cast<float>(a);
        }
    }
    f.tensors.push_back(P);
    f.tensors.push_back(C);
    CacheBridge br;
    if (!br.init(f, &err)) {
        report(false, "multi-turn", "init: " + err);
        return;
    }
    const EmbedFn embed = [&](int32_t id, float* out) { std::memcpy(out, &E[static_cast<size_t>(id) * tok], tok * 4); };
    const int64_t Tmax = 400;
    std::vector<int32_t> ids(Tmax);
    for (auto& id : ids) id = static_cast<int32_t>(r.next() % 64);
    // source caches (model A = 1); layer 0's K carries the token identity
    std::vector<std::vector<float>> sk(S.n_qsa, std::vector<float>(Tmax * kvS)), sv = sk;
    const RopeConfig rs{S.qsa_head_dim, S.rope_dims, S.rope_theta, RopeAngleMode::Float64};
    for (uint32_t l = 0; l < S.n_qsa; ++l)
        for (int64_t t = 0; t < Tmax; ++t) {
            for (uint32_t i = 0; i < kvS; ++i) {
                double a = 0.01 * r.gauss();
                if (l == 0)
                    for (uint32_t j = 0; j < tok; ++j) a += Mt[i * tok + j] * E[ids[t] * tok + j];
                else
                    a = r.gauss();
                sk[l][t * kvS + i] = static_cast<float>(a);
                sv[l][t * kvS + i] = r.g();
            }
            rope_apply_f32(rs, t, &sk[l][t * kvS], S.qsa_kv_heads, false);
        }
    std::vector<int32_t> rec(Tmax);
    const bool rok = br.recover_token_ids({sk[0].data(), sv[0].data(), kvS}, 0, Tmax, rec.data(), {}, &err);
    int hit = 0;
    for (int64_t t = 0; t < Tmax; ++t) hit += rec[t] == ids[t];
    report(rok && hit == Tmax, "L0 codebook token-id recovery", fmt("%d/%lld = %.2f%% top-1 (64-token synthetic vocabulary, layer-0 noise 0.01)", hit,
                                                                     static_cast<long long>(Tmax), 100.0 * hit / Tmax));

    const size_t gs = static_cast<size_t>(S.gdn_dk) * S.gdn_hv * S.gdn_dv, gd = static_cast<size_t>(D.gdn_dk) * D.gdn_hv * D.gdn_dv;
    std::vector<float> sg(gs * S.n_gdn);
    for (auto& x : sg) x = r.g();
    const float sentinel = 12345.0f;
    std::vector<std::vector<float>> dk(D.n_qsa, std::vector<float>(Tmax * kvT, sentinel)), dv = dk;
    std::vector<float> dg(gd * D.n_gdn, sentinel);
    std::vector<QsaLayerConstView> srcv(S.n_qsa);
    std::vector<QsaLayerView> dstv(D.n_qsa);
    for (uint32_t l = 0; l < S.n_qsa; ++l) srcv[l] = {sk[l].data(), sv[l].data(), kvS};
    for (uint32_t l = 0; l < D.n_qsa; ++l) dstv[l] = {dk[l].data(), dv[l].data(), kvT};
    std::vector<const float*> sgp(S.n_gdn);
    std::vector<float*> dgp(D.n_gdn);
    for (uint32_t l = 0; l < S.n_gdn; ++l) sgp[l] = sg.data() + l * gs;
    for (uint32_t l = 0; l < D.n_gdn; ++l) dgp[l] = dg.data() + l * gd;
    std::vector<IxPooledBuilder> ixb(D.n_qsa);
    std::vector<float> gam(D.idx_dim, 1.0f);
    for (auto& b : ixb) b.reset(D, gam, 0, Tmax, RopeAngleMode::Float64, &err);
    TurnCaches tc;
    tc.src_qsa = srcv.data();
    tc.dst_qsa = dstv.data();
    tc.ix = ixb.data();
    tc.src_gdn = sgp.data();
    tc.dst_gdn = dgp.data();
    const uint64_t A = 1, B = 2;
    SegmentTable table;
    std::string log;
    bool ok = true;
    auto turn = [&](const char* what, int64_t want_tokens, bool want_gdn) {
        TurnStats st;
        const bool t_ok = translate_turn(br, table, B, tc, ids.data(), embed, {}, &st, &err);
        ok = ok && t_ok && st.tokens_translated == want_tokens && st.gdn_translated == want_gdn;
        log += fmt(" %s: %lld tok/%d seg/gdn=%d;", what, static_cast<long long>(st.tokens_translated), st.segments_translated, st.gdn_translated);
    };
    auto snapshot = [&]() {
        std::vector<float> s;
        for (auto& v : dk) s.insert(s.end(), v.begin(), v.end());
        for (auto& v : dv) s.insert(s.end(), v.begin(), v.end());
        for (auto& b : ixb) s.insert(s.end(), b.pooled().begin(), b.pooled().end());
        s.insert(s.end(), dg.begin(), dg.end());
        return s;
    };
    ok = ok && table.append(0, 100, A, &err);
    turn("turn 1 (A:[0,100))", 100, true);
    const auto snap1 = snapshot();
    // the untouched rows past the translated range kept their sentinel
    for (auto& v : dk) ok = ok && v[100 * kvT] == sentinel && v[Tmax * kvT - 1] == sentinel;
    ok = ok && table.append(100, 150, A, &err);
    std::vector<std::vector<float>> prev_rows(D.n_qsa);
    for (uint32_t l = 0; l < D.n_qsa; ++l) prev_rows[l].assign(dk[l].begin(), dk[l].begin() + 100 * kvT);
    turn("turn 2 (A:[100,150))", 50, true);
    for (uint32_t l = 0; l < D.n_qsa; ++l) ok = ok && bit_equal(prev_rows[l].data(), dk[l].data(), 100 * kvT);
    const auto snap2 = snapshot();
    turn("repeat", 0, false);
    const bool idem = snapshot() == snap2;
    ok = ok && idem;
    // the target's own native turn: nothing to translate
    ok = ok && table.append(150, 170, B, &err);
    std::vector<float> native_raw(static_cast<size_t>(20) * D.idx_dim);
    for (auto& x : native_raw) x = r.g();
    for (auto& b : ixb) ok = ok && b.append(native_raw.data(), 150, 20, &err);
    const auto snap3 = snapshot();
    turn("native target turn (B:[150,170))", 0, false);
    ok = ok && snapshot() == snap3;
    ok = ok && table.append(170, 200, A, &err);
    turn("turn 4 (A:[170,200))", 30, true);
    ok = ok && table.segments().size() == 1 && table.segments()[0].origin == B && table.end() == 200;
    // segment-wise == one-shot for the translated rows and the pooled keys of [0, 150)
    std::vector<std::vector<float>> ok_k(D.n_qsa, std::vector<float>(Tmax * kvT)), ok_v = ok_k;
    std::vector<QsaLayerView> onev(D.n_qsa);
    for (uint32_t l = 0; l < D.n_qsa; ++l) onev[l] = {ok_k[l].data(), ok_v[l].data(), kvT};
    std::vector<float> raw1(static_cast<size_t>(D.n_qsa) * 150 * D.idx_dim);
    ok = ok && br.translate_qsa(srcv.data(), onev.data(), 0, 150, ids.data(), embed, raw1.data(), {}, &err);
    bool same = true;
    for (uint32_t l = 0; l < D.n_qsa; ++l) {
        same = same && bit_equal(ok_k[l].data(), dk[l].data(), 150 * kvT) && bit_equal(ok_v[l].data(), dv[l].data(), 150 * kvT);
        IxPooledBuilder one;
        one.reset(D, gam, 0, Tmax, RopeAngleMode::Float64, &err);
        one.append(raw1.data() + static_cast<size_t>(l) * 150 * D.idx_dim, 0, 150, &err);
        same = same && bit_equal(one.pooled().data(), ixb[l].pooled().data(), (150 / 4) * D.idx_dim);
    }
    ok = ok && same && snap1 != snap2;
    // ids recovered through L0 translate identically to the true ids
    std::vector<std::vector<float>> rk(D.n_qsa, std::vector<float>(Tmax * kvT)), rv = rk;
    std::vector<QsaLayerView> rvw(D.n_qsa);
    for (uint32_t l = 0; l < D.n_qsa; ++l) rvw[l] = {rk[l].data(), rv[l].data(), kvT};
    ok = ok && br.translate_qsa(srcv.data(), rvw.data(), 0, 150, rec.data(), embed, nullptr, {}, &err);
    bool same_rec = true;
    for (uint32_t l = 0; l < D.n_qsa; ++l) same_rec = same_rec && bit_equal(rk[l].data(), ok_k[l].data(), 150 * kvT);
    // plan_handoff: the 12-token template tail, never fewer than the 9-step PLE history
    const HandoffPlan p1 = br.plan_handoff(1000), p2 = br.plan_handoff(5), p3 = br.plan_handoff(1000, 2);
    const bool plan_ok = p1.translate_end == 988 && p1.replay_count == 12 && p2.translate_end == 0 && p2.replay_count == 5 && p3.replay_count == 9;
    report(ok && same_rec && plan_ok, "segment-wise multi-turn idempotence",
           log + fmt(" earlier rows bit-identical after later turns=1, repeat no-op=%d, segment-wise == one-shot (K,V,ix_pooled)=%d, "
                     "L0-recovered ids translate identically=%d, plan_handoff(1000)={translate %lld, replay %lld}, (1000, tail 2) replays %lld %s",
                     idem, same, same_rec, static_cast<long long>(p1.translate_end), static_cast<long long>(p1.replay_count),
                     static_cast<long long>(p3.replay_count), err.c_str()));
}

// ---- 8. the pooled-indexer builder against a direct formula ------------------------------------------------------------
void test_ix_builder() {
    std::string err;
    const HybridGeometry D = geometry_qwen38_flash_next();
    Rng r(3);
    const int64_t T = 4096 + 3;
    const int32_t pos_base = 8192;
    std::vector<float> raw(T * 128), gam(128);
    for (auto& x : raw) x = r.g();
    for (auto& x : gam) x = static_cast<float>(1.0 + 0.1 * r.gauss());
    IxPooledBuilder a, b;
    bool ok = a.reset(D, gam, pos_base, T, RopeAngleMode::Float64, &err) && b.reset(D, gam, pos_base, T, RopeAngleMode::Float64, &err);
    ok = ok && a.append(raw.data(), 0, T, &err);
    // chunked appends with odd boundaries give the same state
    int64_t p = 0;
    for (int64_t n : {1, 2, 5, 7, 1000, 3088}) {
        ok = ok && b.append(raw.data() + p * 128, p, std::min<int64_t>(n, T - p), &err);
        p += std::min<int64_t>(n, T - p);
    }
    ok = ok && p == T && a.pooled() == b.pooled() && a.tail() == b.tail() && a.dead() == b.dead();
    // block 37 by the formula: mean of 4 F16-rounded keys, RMS norm, gamma, RoPE at pos_base + 4 * 37
    const int64_t blk = 37;
    std::vector<double> m(128);
    double sq = 0;
    for (int i = 0; i < 128; ++i) {
        float s = 0;
        for (int j = 0; j < 4; ++j) s += f16_round(raw[(blk * 4 + j) * 128 + i]);
        m[i] = 0.25f * s;
        sq += m[i] * m[i];
    }
    const double sc = 1.0 / std::sqrt(sq / 128 + D.norm_eps);
    std::vector<double> v(128), cs(33), sn(33);
    for (int i = 0; i < 128; ++i) v[i] = sc * m[i] * gam[i];
    const RopeConfig rc{128, 64, 1e7, RopeAngleMode::Float64};
    rope_cos_sin(rc, pos_base + 4 * blk, cs.data(), sn.data());
    rope_apply(rc, cs.data(), sn.data(), v.data(), false);
    double e = 0;
    for (int i = 0; i < 128; ++i) e = std::max(e, std::fabs(v[i] - a.pooled()[blk * 128 + i]));
    const bool spare = std::memcmp(a.pooled().data() + (T / 4) * 128, a.dead().data(), 128 * 4) == 0;
    ok = ok && e < 1e-5 && spare && a.block_pos() == pos_base + 4 * (T / 4 - 1);
    report(ok, "ix_pooled builder (mean4 -> RMSNorm(gamma) -> RoPE64, spare, chunking)",
           fmt("chunked == one-shot, block 37 vs formula max err %.3g, spare after last block=%d, block_pos=%d %s", e, spare, a.block_pos(), err.c_str()));
}

int write_golden(const char* path) {
    std::string err;
    if (!write_bridge_file(path, make_golden(), &err)) {
        std::fprintf(stderr, "write failed: %s\n", err.c_str());
        return 1;
    }
    std::vector<uint8_t> b;
    serialize_bridge(make_golden(), b, &err);
    std::printf("wrote %s (%zu bytes, crc32 %08x)\n", path, b.size(), crc32(b.data(), b.size()));
    return 0;
}

int load_file(const char* path) {
    std::string err;
    BridgeFile f;
    if (!load_bridge_file(path, f, &err)) {
        std::printf("REFUSED %s\n", err.c_str());
        return 1;
    }
    CacheBridge br;
    if (!br.init(f, &err)) {
        std::printf("REFUSED (semantic) %s\n", err.c_str());
        return 1;
    }
    double sum = 0;
    for (const auto& t : f.tensors)
        for (float x : t.data) sum += x;
    std::printf("OK %s -> %s, %zu tensors, src L=%u (gdn %u, qsa %u), dst L=%u (gdn %u, qsa %u), nu=%u, token_dim=%u, flags=%u, sum=%.6f\n",
                f.src_model.c_str(), f.dst_model.c_str(), f.tensors.size(), f.src.n_layers, f.src.n_gdn, f.src.n_qsa, f.dst.n_layers, f.dst.n_gdn,
                f.dst.n_qsa, f.nu, f.token_dim, f.flags, sum);
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc == 3 && std::strcmp(argv[1], "--write-golden") == 0) return write_golden(argv[2]);
    if (argc == 3 && std::strcmp(argv[1], "--load") == 0) return load_file(argv[2]);
    const double t0 = now_ms();
    test_container();
    test_rope();
    test_pairing_rules();
    test_ix_builder();
    test_identity();
    test_gdn_transfer();
    test_needle();
    test_multiturn();
    std::printf("%d passed, %d failed (%.1f s)\n", g_pass, g_fail, (now_ms() - t0) / 1000.0);
    return g_fail ? 1 : 0;
}
