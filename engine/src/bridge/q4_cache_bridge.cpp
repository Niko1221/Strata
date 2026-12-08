// src/bridge/q4_cache_bridge.cpp - the `.strata-bridge` container and the CPU reference of Strata Cache Bridge
// (include/strata/bridge/q4_cache_bridge.hpp has the method and the conventions).
#include "strata/bridge/q4_cache_bridge.hpp"

#include <algorithm>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <memory>
#include <set>
#include <thread>
#include <utility>

namespace strata::bridge {
namespace {

bool fail(std::string* err, std::string msg) {
    if (err) *err = std::move(msg);
    return false;
}

// ---- little-endian byte access -------------------------------------------------------------------------------------
void put_u32(uint8_t* p, uint32_t v) {
    for (int i = 0; i < 4; ++i) p[i] = static_cast<uint8_t>(v >> (8 * i));
}
void put_u64(uint8_t* p, uint64_t v) {
    for (int i = 0; i < 8; ++i) p[i] = static_cast<uint8_t>(v >> (8 * i));
}
void put_f64(uint8_t* p, double v) { put_u64(p, std::bit_cast<uint64_t>(v)); }
uint32_t get_u32(const uint8_t* p) {
    uint32_t v = 0;
    for (int i = 0; i < 4; ++i) v |= static_cast<uint32_t>(p[i]) << (8 * i);
    return v;
}
uint64_t get_u64(const uint8_t* p) {
    uint64_t v = 0;
    for (int i = 0; i < 8; ++i) v |= static_cast<uint64_t>(p[i]) << (8 * i);
    return v;
}
double get_f64(const uint8_t* p) { return std::bit_cast<double>(get_u64(p)); }

uint64_t align_up(uint64_t x, uint64_t a) { return (x + a - 1) / a * a; }
size_t bounded_len(const char* p, size_t cap) {
    size_t n = 0;
    while (n < cap && p[n]) ++n;
    return n;
}

// ---- CRC-32, slicing by 8 ------------------------------------------------------------------------------------------
struct CrcTables {
    uint32_t t[8][256];
    CrcTables() {
        for (uint32_t i = 0; i < 256; ++i) {
            uint32_t c = i;
            for (int k = 0; k < 8; ++k) c = (c & 1u) ? 0xEDB88320u ^ (c >> 1) : c >> 1;
            t[0][i] = c;
        }
        for (uint32_t i = 0; i < 256; ++i)
            for (int s = 1; s < 8; ++s) t[s][i] = (t[s - 1][i] >> 8) ^ t[0][t[s - 1][i] & 0xFFu];
    }
};
const CrcTables& crc_tables() {
    static const CrcTables tables;
    return tables;
}

// ---- geometry record -----------------------------------------------------------------------------------------------
void put_geometry(uint8_t* p, const HybridGeometry& g) {
    using L = GeometryRecordLayout;
    std::memset(p, 0, L::bytes);
    put_u32(p + L::n_layers, g.n_layers);
    put_u32(p + L::n_gdn, g.n_gdn);
    put_u32(p + L::n_qsa, g.n_qsa);
    put_u32(p + L::gdn_hk, g.gdn_hk);
    put_u32(p + L::gdn_hv, g.gdn_hv);
    put_u32(p + L::gdn_dk, g.gdn_dk);
    put_u32(p + L::gdn_dv, g.gdn_dv);
    put_u32(p + L::conv_channels, g.conv_channels);
    put_u32(p + L::conv_hist, g.conv_hist);
    put_u32(p + L::qsa_kv_heads, g.qsa_kv_heads);
    put_u32(p + L::qsa_head_dim, g.qsa_head_dim);
    put_u32(p + L::rope_dims, g.rope_dims);
    put_u32(p + L::idx_dim, g.idx_dim);
    put_u32(p + L::idx_block, g.idx_block);
    put_u32(p + L::d_embed, g.d_embed);
    put_u32(p + L::vocab, g.vocab);
    put_u32(p + L::ple_hist, g.ple_hist);
    put_u32(p + L::qsa_interval, g.qsa_interval);
    put_f64(p + L::rope_theta, g.rope_theta);
    put_f64(p + L::norm_eps, g.norm_eps);
}
HybridGeometry get_geometry(const uint8_t* p) {
    using L = GeometryRecordLayout;
    HybridGeometry g;
    g.n_layers = get_u32(p + L::n_layers);
    g.n_gdn = get_u32(p + L::n_gdn);
    g.n_qsa = get_u32(p + L::n_qsa);
    g.gdn_hk = get_u32(p + L::gdn_hk);
    g.gdn_hv = get_u32(p + L::gdn_hv);
    g.gdn_dk = get_u32(p + L::gdn_dk);
    g.gdn_dv = get_u32(p + L::gdn_dv);
    g.conv_channels = get_u32(p + L::conv_channels);
    g.conv_hist = get_u32(p + L::conv_hist);
    g.qsa_kv_heads = get_u32(p + L::qsa_kv_heads);
    g.qsa_head_dim = get_u32(p + L::qsa_head_dim);
    g.rope_dims = get_u32(p + L::rope_dims);
    g.idx_dim = get_u32(p + L::idx_dim);
    g.idx_block = get_u32(p + L::idx_block);
    g.d_embed = get_u32(p + L::d_embed);
    g.vocab = get_u32(p + L::vocab);
    g.ple_hist = get_u32(p + L::ple_hist);
    g.qsa_interval = get_u32(p + L::qsa_interval);
    g.rope_theta = get_f64(p + L::rope_theta);
    g.norm_eps = get_f64(p + L::norm_eps);
    return g;
}
bool all_zero(const uint8_t* p, size_t n) {
    for (size_t i = 0; i < n; ++i)
        if (p[i]) return false;
    return true;
}

// ---- threads -------------------------------------------------------------------------------------------------------
int resolve_threads(int n) {
    if (n > 0) return n;
    const unsigned hc = std::thread::hardware_concurrency();
    return hc ? static_cast<int>(hc) : 1;
}
template <class F>
void parallel_for(int64_t n, int threads, F&& fn) {
    threads = static_cast<int>(std::min<int64_t>(resolve_threads(threads), std::max<int64_t>(n, 1)));
    if (threads <= 1) {
        for (int64_t i = 0; i < n; ++i) fn(i, 0);
        return;
    }
    std::atomic<int64_t> next{0};
    auto body = [&](int w) {
        for (;;) {
            const int64_t i = next.fetch_add(1);
            if (i >= n) break;
            fn(i, w);
        }
    };
    std::vector<std::thread> pool;
    pool.reserve(static_cast<size_t>(threads - 1));
    for (int w = 1; w < threads; ++w) pool.emplace_back(body, w);
    body(0);
    for (auto& t : pool) t.join();
}

// ---- small dense kernels -------------------------------------------------------------------------------------------
double dot_fd(const float* w, const double* x, size_t n) {
    double a0 = 0, a1 = 0, a2 = 0, a3 = 0;
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        a0 += static_cast<double>(w[i]) * x[i];
        a1 += static_cast<double>(w[i + 1]) * x[i + 1];
        a2 += static_cast<double>(w[i + 2]) * x[i + 2];
        a3 += static_cast<double>(w[i + 3]) * x[i + 3];
    }
    for (; i < n; ++i) a0 += static_cast<double>(w[i]) * x[i];
    return (a0 + a1) + (a2 + a3);
}

// C[M][N] += A[M][K] * B[K][N] (row strides lda, ldb, ldc)
void gemm_acc(const float* A, size_t lda, const float* B, size_t ldb, float* C, size_t ldc, uint32_t M, uint32_t N,
              uint32_t K) {
    for (uint32_t i = 0; i < M; ++i) {
        float* c = C + i * ldc;
        const float* a = A + i * lda;
        for (uint32_t k = 0; k < K; ++k) {
            const float aik = a[k];
            if (aik == 0.0f) continue;
            const float* b = B + k * ldb;
            for (uint32_t j = 0; j < N; ++j) c[j] += aik * b[j];
        }
    }
}

}  // namespace

// ==== geometry =========================================================================================================

HybridGeometry geometry_qwen4_35b_a3b() {
    HybridGeometry g;
    g.n_layers = 40;
    g.n_gdn = 30;
    g.n_qsa = 10;
    g.gdn_hk = 16;
    g.gdn_hv = 32;
    g.conv_channels = 2 * 16 * 128 + 32 * 128;   // 8192
    g.d_embed = 2048;
    return g;
}
HybridGeometry geometry_qwen38_flash_next() {
    HybridGeometry g;
    g.n_layers = 48;
    g.n_gdn = 36;
    g.n_qsa = 12;
    g.gdn_hk = 16;
    g.gdn_hv = 48;
    g.conv_channels = 2 * 16 * 128 + 48 * 128;   // 10240
    g.d_embed = 2560;
    return g;
}
HybridGeometry geometry_qwen36_35b_a3b() {
    HybridGeometry g = geometry_qwen4_35b_a3b();
    g.idx_dim = 0;      // qwen35moe: dense attention, no indexer
    g.ple_hist = 0;     // no PLE
    return g;
}

bool geometry_valid(const HybridGeometry& g, std::string* why) {
    if (g.n_gdn + g.n_qsa != g.n_layers) return fail(why, "n_gdn + n_qsa != n_layers");
    if (g.n_layers == 0) return fail(why, "n_layers is 0");
    if (g.n_gdn) {
        if (!g.gdn_hk || !g.gdn_hv || g.gdn_hv % g.gdn_hk) return fail(why, "gdn_hv must be a positive multiple of gdn_hk");
        if (!g.gdn_dk || !g.gdn_dv) return fail(why, "gdn_dk / gdn_dv must be positive");
        if (static_cast<uint64_t>(g.conv_channels) != 2ull * g.gdn_hk * g.gdn_dk + 1ull * g.gdn_hv * g.gdn_dv)
            return fail(why, "conv_channels != 2 * hk * dk + hv * dv");
    }
    if (g.n_qsa) {
        if (!g.qsa_kv_heads || !g.qsa_head_dim) return fail(why, "qsa_kv_heads / qsa_head_dim must be positive");
        if (g.rope_dims % 2 || g.rope_dims > g.qsa_head_dim) return fail(why, "rope_dims must be even and <= qsa_head_dim");
        if (g.idx_dim) {
            if (g.rope_dims > g.idx_dim) return fail(why, "rope_dims > idx_dim");
            if (!g.idx_block) return fail(why, "idx_block is 0");
        }
    }
    if (!(g.rope_theta > 1.0) || !std::isfinite(g.rope_theta)) return fail(why, "rope_theta must be finite and > 1");
    if (!(g.norm_eps > 0.0) || !std::isfinite(g.norm_eps)) return fail(why, "norm_eps must be finite and > 0");
    if (!g.vocab) return fail(why, "vocab is 0");
    return true;
}

// ==== container ========================================================================================================

uint64_t BridgeTensor::numel() const {
    uint64_t n = 1;
    for (uint64_t d : shape) n *= d;
    return shape.empty() ? 0 : n;
}
const BridgeTensor* BridgeFile::find(const std::string& name) const {
    for (const auto& t : tensors)
        if (t.name == name) return &t;
    return nullptr;
}
BridgeTensor* BridgeFile::find(const std::string& name) {
    for (auto& t : tensors)
        if (t.name == name) return &t;
    return nullptr;
}

uint32_t crc32_update(uint32_t crc, const void* data, size_t n) {
    const auto& T = crc_tables().t;
    const uint8_t* p = static_cast<const uint8_t*>(data);
    uint32_t c = ~crc;
    while (n >= 8) {
        const uint32_t lo = c ^ (static_cast<uint32_t>(p[0]) | static_cast<uint32_t>(p[1]) << 8 |
                                 static_cast<uint32_t>(p[2]) << 16 | static_cast<uint32_t>(p[3]) << 24);
        c = T[7][lo & 0xFF] ^ T[6][(lo >> 8) & 0xFF] ^ T[5][(lo >> 16) & 0xFF] ^ T[4][lo >> 24] ^ T[3][p[4]] ^
            T[2][p[5]] ^ T[1][p[6]] ^ T[0][p[7]];
        p += 8;
        n -= 8;
    }
    while (n--) c = T[0][(c ^ *p++) & 0xFF] ^ (c >> 8);
    return ~c;
}

uint16_t f32_to_bf16(float f) {
    const uint32_t u = std::bit_cast<uint32_t>(f);
    const uint32_t rounding = ((u >> 16) & 1u) + 0x7FFFu;
    return static_cast<uint16_t>((u + rounding) >> 16);
}
float bf16_to_f32(uint16_t h) { return std::bit_cast<float>(static_cast<uint32_t>(h) << 16); }

bool serialize_bridge(const BridgeFile& f, std::vector<uint8_t>& out, std::string* err) {
    using H = BridgeHeaderLayout;
    using E = BridgeEntryLayout;
    if (f.src_model.size() >= kBridgeModelIdBytes || f.dst_model.size() >= kBridgeModelIdBytes)
        return fail(err, "model id longer than 63 bytes");
    if (f.tensors.size() > kBridgeMaxTensors) return fail(err, "too many tensors");
    const uint64_t n = f.tensors.size();
    const uint64_t data_offset = align_up(kBridgeHeaderBytes + kBridgeEntryBytes * n, kBridgeAlign);
    std::vector<uint64_t> offs(n), sizes(n);
    uint64_t cursor = 0;
    std::set<std::string> names;
    for (uint64_t i = 0; i < n; ++i) {
        const BridgeTensor& t = f.tensors[i];
        if (t.name.empty() || t.name.size() >= kBridgeNameBytes) return fail(err, "tensor name empty or >= 64 bytes: " + t.name);
        if (!names.insert(t.name).second) return fail(err, "duplicate tensor " + t.name);
        if (t.shape.empty() || t.shape.size() > kBridgeMaxDims) return fail(err, "tensor " + t.name + ": ndim must be 1..6");
        for (uint64_t d : t.shape)
            if (!d) return fail(err, "tensor " + t.name + ": zero dimension");
        if (t.data.size() != t.numel()) return fail(err, "tensor " + t.name + ": data size disagrees with shape");
        if (t.dtype != BridgeDType::F32 && t.dtype != BridgeDType::BF16) return fail(err, "tensor " + t.name + ": bad dtype");
        cursor = align_up(cursor, kBridgeAlign);
        offs[i] = cursor;
        sizes[i] = t.numel() * dtype_bytes(t.dtype);
        cursor += sizes[i];
    }
    const uint64_t file_bytes = data_offset + cursor;
    if (file_bytes > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) return fail(err, "file too large");
    out.assign(static_cast<size_t>(file_bytes), 0);
    uint8_t* h = out.data();
    std::memcpy(h + H::magic, kBridgeMagic, 8);
    put_u32(h + H::version, f.version);
    put_u32(h + H::header_bytes, kBridgeHeaderBytes);
    put_u32(h + H::entry_bytes, kBridgeEntryBytes);
    put_u32(h + H::n_tensors, static_cast<uint32_t>(n));
    put_u64(h + H::index_offset, kBridgeHeaderBytes);
    put_u64(h + H::data_offset, data_offset);
    put_u64(h + H::file_bytes, file_bytes);
    put_u32(h + H::flags, f.flags);
    put_u32(h + H::nu, f.nu);
    put_u32(h + H::replay_tail, f.replay_tail);
    std::memcpy(h + H::src_model, f.src_model.data(), f.src_model.size());
    std::memcpy(h + H::dst_model, f.dst_model.data(), f.dst_model.size());
    put_geometry(h + H::src_geometry, f.src);
    put_geometry(h + H::dst_geometry, f.dst);
    put_u32(h + H::alignment, kBridgeAlign);
    put_u32(h + H::token_dim, f.token_dim);
    put_u32(h + H::l0_dim, f.l0_dim);
    for (uint64_t i = 0; i < n; ++i) {
        const BridgeTensor& t = f.tensors[i];
        uint8_t* e = h + kBridgeHeaderBytes + kBridgeEntryBytes * i;
        std::memcpy(e + E::name, t.name.data(), t.name.size());
        put_u32(e + E::dtype, static_cast<uint32_t>(t.dtype));
        put_u32(e + E::ndim, static_cast<uint32_t>(t.shape.size()));
        for (size_t d = 0; d < t.shape.size(); ++d) put_u64(e + E::shape + 8 * d, t.shape[d]);
        put_u64(e + E::offset, offs[i]);
        put_u64(e + E::nbytes, sizes[i]);
        uint8_t* p = h + data_offset + offs[i];
        const size_t cnt = t.data.size();
        if (t.dtype == BridgeDType::F32) {
            for (size_t k = 0; k < cnt; ++k) put_u32(p + 4 * k, std::bit_cast<uint32_t>(t.data[k]));
        } else {
            for (size_t k = 0; k < cnt; ++k) {
                const uint16_t b = f32_to_bf16(t.data[k]);
                p[2 * k] = static_cast<uint8_t>(b);
                p[2 * k + 1] = static_cast<uint8_t>(b >> 8);
            }
        }
        put_u32(e + E::crc, crc32(p, static_cast<size_t>(sizes[i])));
    }
    uint32_t c = crc32(h, kBridgeHeaderBytes);   // header_crc is still zero here
    c = crc32_update(c, h + kBridgeHeaderBytes, static_cast<size_t>(kBridgeEntryBytes * n));
    put_u32(h + H::header_crc, c);
    return true;
}

bool parse_bridge(const uint8_t* bytes, size_t n, BridgeFile& out, std::string* err) {
    using H = BridgeHeaderLayout;
    using E = BridgeEntryLayout;
    if (!bytes || n < kBridgeHeaderBytes) return fail(err, "truncated: shorter than the 512-byte header");
    if (std::memcmp(bytes + H::magic, kBridgeMagic, 8) != 0) return fail(err, "not a .strata-bridge file (bad magic)");
    const uint32_t version = get_u32(bytes + H::version);
    if (version == 0) return fail(err, "bad version 0");
    if (version > kBridgeVersion)
        return fail(err, "version " + std::to_string(version) + " is newer than this reader (" + std::to_string(kBridgeVersion) + ")");
    if (get_u32(bytes + H::header_bytes) != kBridgeHeaderBytes) return fail(err, "header_bytes != 512");
    if (get_u32(bytes + H::entry_bytes) != kBridgeEntryBytes) return fail(err, "entry_bytes != 160");
    if (get_u32(bytes + H::alignment) != kBridgeAlign) return fail(err, "alignment != 64");
    const uint64_t nt = get_u32(bytes + H::n_tensors);
    if (nt > kBridgeMaxTensors) return fail(err, "n_tensors too large");
    const uint64_t index_offset = get_u64(bytes + H::index_offset);
    const uint64_t data_offset = get_u64(bytes + H::data_offset);
    const uint64_t file_bytes = get_u64(bytes + H::file_bytes);
    if (file_bytes != n)
        return fail(err, (n < file_bytes ? "truncated: file has " : "size mismatch: file has ") + std::to_string(n) +
                             " bytes, header says " + std::to_string(file_bytes));
    if (index_offset != kBridgeHeaderBytes) return fail(err, "index_offset != 512");
    const uint64_t index_end = index_offset + kBridgeEntryBytes * nt;
    if (data_offset < index_end || data_offset % kBridgeAlign || data_offset > file_bytes)
        return fail(err, "data_offset out of range or not 64-aligned");
    if (!all_zero(bytes + 460, kBridgeHeaderBytes - 460)) return fail(err, "reserved header bytes are not zero");
    for (const size_t g : {H::src_geometry, H::dst_geometry})
        if (!all_zero(bytes + g + 88, GeometryRecordLayout::bytes - 88)) return fail(err, "reserved geometry bytes are not zero");
    // header checksum
    std::vector<uint8_t> head(bytes, bytes + kBridgeHeaderBytes);
    put_u32(head.data() + H::header_crc, 0);
    uint32_t c = crc32(head.data(), kBridgeHeaderBytes);
    c = crc32_update(c, bytes + index_offset, static_cast<size_t>(kBridgeEntryBytes * nt));
    if (c != get_u32(bytes + H::header_crc)) return fail(err, "header checksum mismatch (corrupt header or index)");

    auto read_id = [&](size_t off, std::string& s) {
        const char* p = reinterpret_cast<const char*>(bytes + off);
        const size_t len = bounded_len(p, kBridgeModelIdBytes);
        if (len == kBridgeModelIdBytes) return false;
        s.assign(p, len);
        return all_zero(bytes + off + len, kBridgeModelIdBytes - len);
    };
    BridgeFile f;
    f.version = version;
    f.flags = get_u32(bytes + H::flags);
    f.nu = get_u32(bytes + H::nu);
    f.replay_tail = get_u32(bytes + H::replay_tail);
    f.token_dim = get_u32(bytes + H::token_dim);
    f.l0_dim = get_u32(bytes + H::l0_dim);
    if (!read_id(H::src_model, f.src_model) || !read_id(H::dst_model, f.dst_model)) return fail(err, "model id not NUL-terminated");
    f.src = get_geometry(bytes + H::src_geometry);
    f.dst = get_geometry(bytes + H::dst_geometry);

    std::set<std::string> names;
    std::vector<std::pair<uint64_t, uint64_t>> spans;
    f.tensors.resize(static_cast<size_t>(nt));
    const uint64_t data_bytes = file_bytes - data_offset;
    for (uint64_t i = 0; i < nt; ++i) {
        const uint8_t* e = bytes + index_offset + kBridgeEntryBytes * i;
        BridgeTensor& t = f.tensors[static_cast<size_t>(i)];
        const char* nm = reinterpret_cast<const char*>(e + E::name);
        const size_t len = bounded_len(nm, kBridgeNameBytes);
        if (len == 0 || len == kBridgeNameBytes || !all_zero(e + E::name + len, kBridgeNameBytes - len))
            return fail(err, "entry " + std::to_string(i) + ": bad name");
        t.name.assign(nm, len);
        if (!names.insert(t.name).second) return fail(err, "duplicate tensor " + t.name);
        const uint32_t dt = get_u32(e + E::dtype);
        if (dt > 1) return fail(err, t.name + ": unknown dtype " + std::to_string(dt));
        t.dtype = static_cast<BridgeDType>(dt);
        const uint32_t nd = get_u32(e + E::ndim);
        if (nd < 1 || nd > kBridgeMaxDims) return fail(err, t.name + ": ndim must be 1..6");
        uint64_t numel = 1;
        for (uint32_t d = 0; d < kBridgeMaxDims; ++d) {
            const uint64_t v = get_u64(e + E::shape + 8 * d);
            if (d < nd) {
                if (!v || numel > (std::numeric_limits<uint64_t>::max() / 8) / v) return fail(err, t.name + ": bad dimension");
                numel *= v;
                t.shape.push_back(v);
            } else if (v) {
                return fail(err, t.name + ": nonzero dimension past ndim");
            }
        }
        const uint64_t off = get_u64(e + E::offset), nb = get_u64(e + E::nbytes);
        if (nb != numel * dtype_bytes(t.dtype)) return fail(err, t.name + ": nbytes disagrees with dtype and shape");
        if (off % kBridgeAlign) return fail(err, t.name + ": payload not 64-aligned");
        if (off > data_bytes || nb > data_bytes - off) return fail(err, t.name + ": payload outside the file (truncated?)");
        if (!all_zero(e + 140, kBridgeEntryBytes - 140)) return fail(err, t.name + ": reserved entry bytes are not zero");
        const uint8_t* p = bytes + data_offset + off;
        if (crc32(p, static_cast<size_t>(nb)) != get_u32(e + E::crc)) return fail(err, t.name + ": payload checksum mismatch");
        spans.emplace_back(off, off + nb);
        t.data.resize(static_cast<size_t>(numel));
        if (t.dtype == BridgeDType::F32) {
            for (size_t k = 0; k < t.data.size(); ++k) t.data[k] = std::bit_cast<float>(get_u32(p + 4 * k));
        } else {
            for (size_t k = 0; k < t.data.size(); ++k)
                t.data[k] = bf16_to_f32(static_cast<uint16_t>(p[2 * k] | (static_cast<uint16_t>(p[2 * k + 1]) << 8)));
        }
    }
    std::sort(spans.begin(), spans.end());
    for (size_t i = 1; i < spans.size(); ++i)
        if (spans[i].first < spans[i - 1].second) return fail(err, "tensor payloads overlap");
    out = std::move(f);
    return true;
}

bool write_bridge_file(const std::string& path, const BridgeFile& f, std::string* err) {
    std::vector<uint8_t> bytes;
    if (!serialize_bridge(f, bytes, err)) return false;
    const std::string tmp = path + ".tmp";
    {
        std::ofstream os(tmp, std::ios::binary | std::ios::trunc);
        if (!os) return fail(err, "cannot create " + tmp);
        os.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
        if (!os) return fail(err, "write failed: " + tmp);
    }
    std::remove(path.c_str());
    if (std::rename(tmp.c_str(), path.c_str()) != 0) return fail(err, "cannot rename " + tmp + " to " + path);
    return true;
}

bool load_bridge_file(const std::string& path, BridgeFile& out, std::string* err) {
    std::ifstream is(path, std::ios::binary | std::ios::ate);
    if (!is) return fail(err, "cannot open " + path);
    const std::streamoff size = is.tellg();
    if (size < 0) return fail(err, "cannot size " + path);
    std::vector<uint8_t> bytes(static_cast<size_t>(size));
    is.seekg(0);
    if (size && !is.read(reinterpret_cast<char*>(bytes.data()), size)) return fail(err, "read failed: " + path);
    return parse_bridge(bytes.data(), bytes.size(), out, err);
}

// ==== GDN layouts ======================================================================================================

GdnHeadView gdn_head_view(const HybridGeometry& g, GdnStateOrder order, uint32_t vh) {
    if (order == GdnStateOrder::RowHeadCol) return {static_cast<size_t>(vh) * g.gdn_dv, static_cast<size_t>(g.gdn_hv) * g.gdn_dv};
    return {static_cast<size_t>(vh) * g.gdn_dk * g.gdn_dv, g.gdn_dv};
}

void gdn_relayout_state(const HybridGeometry& g, const float* src, GdnCacheLayout from, float* dst, GdnCacheLayout to) {
    const uint32_t hk = g.gdn_hk, vpk = g.vpk();
    for (uint32_t vh = 0; vh < g.gdn_hv; ++vh) {
        const uint32_t qh = gdn_key_head(from.pairing, hk, vpk, vh), v = gdn_sub_head(from.pairing, hk, vpk, vh);
        const uint32_t oh = gdn_physical_head(to.pairing, hk, vpk, qh, v);
        const GdnHeadView a = gdn_head_view(g, from.order, vh), b = gdn_head_view(g, to.order, oh);
        for (uint32_t r = 0; r < g.gdn_dk; ++r)
            std::memcpy(dst + b.offset + r * b.row_stride, src + a.offset + r * a.row_stride, sizeof(float) * g.gdn_dv);
    }
}

void gdn_relayout_hist(const HybridGeometry& g, const float* src, GdnPairing from, float* dst, GdnPairing to) {
    const size_t qk = static_cast<size_t>(2) * g.gdn_hk * g.gdn_dk * g.conv_hist;
    std::memcpy(dst, src, qk * sizeof(float));
    const size_t per_head = static_cast<size_t>(g.gdn_dv) * g.conv_hist;
    const uint32_t hk = g.gdn_hk, vpk = g.vpk();
    for (uint32_t vh = 0; vh < g.gdn_hv; ++vh) {
        const uint32_t oh = gdn_physical_head(to, hk, vpk, gdn_key_head(from, hk, vpk, vh), gdn_sub_head(from, hk, vpk, vh));
        std::memcpy(dst + qk + oh * per_head, src + qk + vh * per_head, per_head * sizeof(float));
    }
}

// ==== depth matching ===================================================================================================

std::vector<uint32_t> depth_matched_layers(uint32_t l, uint32_t n_dst, uint32_t n_src, uint32_t nu) {
    std::vector<uint32_t> out;
    if (!n_dst || !n_src || !nu) return out;
    nu = std::min(nu, n_src);
    double x = static_cast<double>(l + 1) * static_cast<double>(n_src) / static_cast<double>(n_dst) - 1.0;
    x = std::clamp(x, 0.0, static_cast<double>(n_src - 1));
    std::vector<uint32_t> idx(n_src);
    for (uint32_t s = 0; s < n_src; ++s) idx[s] = s;
    std::stable_sort(idx.begin(), idx.end(), [x](uint32_t a, uint32_t b) {
        return std::fabs(static_cast<double>(a) - x) < std::fabs(static_cast<double>(b) - x);
    });
    out.assign(idx.begin(), idx.begin() + nu);
    return out;
}

// ==== RoPE =============================================================================================================

void rope_cos_sin(const RopeConfig& r, int64_t pos, double* c, double* s) {
    const uint32_t half = r.rope_dims / 2;
    if (r.mode == RopeAngleMode::Float64) {
        for (uint32_t i = 0; i < half; ++i) {
            const double inv = std::pow(r.theta, -2.0 * static_cast<double>(i) / static_cast<double>(r.rope_dims));
            const double a = static_cast<double>(pos) * inv;
            c[i] = std::cos(a);
            s[i] = std::sin(a);
        }
    } else {
        const float ts = std::pow(static_cast<float>(r.theta), -2.0f / static_cast<float>(r.rope_dims));
        for (uint32_t i = 0; i < half; ++i) {
            const float a = static_cast<float>(pos) * std::pow(ts, static_cast<float>(i));
            c[i] = static_cast<double>(std::cos(a));
            s[i] = static_cast<double>(std::sin(a));
        }
    }
}

void rope_apply(const RopeConfig& r, const double* cs, const double* sn, double* h, bool inverse) {
    const uint32_t half = r.rope_dims / 2;
    for (uint32_t i = 0; i < half; ++i) {
        const double a = h[i], z = h[i + half], c = cs[i], s = inverse ? -sn[i] : sn[i];
        h[i] = a * c - z * s;
        h[i + half] = a * s + z * c;
    }
}

void rope_apply_f32(const RopeConfig& r, int64_t pos, float* heads, uint32_t n_heads, bool inverse) {
    std::vector<double> cs(r.rope_dims / 2 + 1), sn(r.rope_dims / 2 + 1), tmp(r.rope_dims);
    rope_cos_sin(r, pos, cs.data(), sn.data());
    for (uint32_t h = 0; h < n_heads; ++h) {
        float* p = heads + static_cast<size_t>(h) * r.head_dim;
        for (uint32_t i = 0; i < r.rope_dims; ++i) tmp[i] = p[i];
        rope_apply(r, cs.data(), sn.data(), tmp.data(), inverse);
        for (uint32_t i = 0; i < r.rope_dims; ++i) p[i] = static_cast<float>(tmp[i]);
    }
}

// ==== indexer pooling ==================================================================================================

float f16_round(float x) {
    const uint32_t u = std::bit_cast<uint32_t>(x);
    const uint32_t sign = u & 0x80000000u, ax = u & 0x7FFFFFFFu;
    if (ax >= 0x7F800000u) return x;                                   // inf / nan
    if (ax >= 0x477FF000u) return sign ? -std::numeric_limits<float>::infinity() : std::numeric_limits<float>::infinity();
    float r;
    if (ax < 0x38800000u) {                                            // below 2^-14: half subnormal, quantum 2^-24
        const float a = std::bit_cast<float>(ax);
        r = std::nearbyint(a * 16777216.0f) / 16777216.0f;
    } else {
        const uint32_t lsb = (ax >> 13) & 1u;
        r = std::bit_cast<float>((ax + 0xFFFu + lsb) & ~0x1FFFu);
    }
    return sign ? -r : r;
}

bool IxPooledBuilder::reset(const HybridGeometry& g, std::vector<float> gamma, int32_t pos_base, int64_t max_cells,
                            RopeAngleMode mode, std::string* err) {
    if (!g.idx_dim) return fail(err, "geometry has no indexer");
    if (gamma.size() != g.idx_dim) return fail(err, "gamma must have idx_dim entries");
    if (max_cells <= 0) return fail(err, "max_cells must be positive");
    if (pos_base < 0 || pos_base % static_cast<int32_t>(g.idx_block)) return fail(err, "pos_base must be >= 0 and a multiple of idx_block");
    dim_ = g.idx_dim;
    block_ = g.idx_block;
    rope_ = RopeConfig{g.idx_dim, g.rope_dims, g.rope_theta, mode};
    eps_ = g.norm_eps;
    pos_base_ = pos_base;
    max_cells_ = max_cells;
    cells_ = 0;
    block_pos_ = 0;
    gamma_ = std::move(gamma);
    tail_.assign(static_cast<size_t>(block_ - 1) * dim_, 0.0f);
    dead_.assign(dim_, 0.0f);
    pooled_.assign(static_cast<size_t>(max_cells / block_ + 1) * dim_, 0.0f);
    return true;
}

bool IxPooledBuilder::seed(int64_t cells, const float* tail, const float* dead, const float* pooled_prefix, std::string* err) {
    if (!dim_) return fail(err, "builder not reset");
    if (cells < 0 || cells > max_cells_) return fail(err, "seed: cells out of range");
    cells_ = cells;
    const int64_t done = cells / block_;
    if (tail) std::memcpy(tail_.data(), tail, tail_.size() * sizeof(float));
    if (dead) std::memcpy(dead_.data(), dead, dim_ * sizeof(float));
    if (pooled_prefix && done) std::memcpy(pooled_.data(), pooled_prefix, static_cast<size_t>(done) * dim_ * sizeof(float));
    std::memcpy(pooled_.data() + static_cast<size_t>(done) * dim_, dead_.data(), dim_ * sizeof(float));
    if (done) block_pos_ = pos_base_ + static_cast<int32_t>(block_) * static_cast<int32_t>(done - 1);
    return true;
}

bool IxPooledBuilder::append(const float* raw, int64_t p0, int64_t n, std::string* err) {
    if (!dim_) return fail(err, "builder not reset");
    if (p0 != cells_) return fail(err, "append at cell " + std::to_string(p0) + " but the builder holds " + std::to_string(cells_));
    if (n < 0 || p0 + n > max_cells_) return fail(err, "append past max_cells");
    std::vector<float> inc(dim_), mean(dim_), vals(dim_);
    std::vector<double> cs(rope_.rope_dims / 2 + 1), sn(rope_.rope_dims / 2 + 1), rot(rope_.rope_dims);
    const uint32_t R = block_;
    for (int64_t i = 0; i < n; ++i) {
        const int64_t pos = p0 + i;
        const uint32_t slot = static_cast<uint32_t>(pos % R);
        const float* r = raw + static_cast<size_t>(i) * dim_;
        for (uint32_t d = 0; d < dim_; ++d) {
            inc[d] = f16_round(r[d]);
            if (slot < R - 1) tail_[slot * dim_ + d] = inc[d];
        }
        if (pos == 0 || slot == R - 1) {
            double sq = 0;
            for (uint32_t d = 0; d < dim_; ++d) {
                float sum = pos == 0 ? inc[d] : tail_[d];
                for (uint32_t j = 1; j < R; ++j) sum += (pos == 0 || j == R - 1) ? inc[d] : tail_[j * dim_ + d];
                mean[d] = sum * (1.0f / static_cast<float>(R));   // 0.25f * sum for the engine's 4-cell blocks
                sq += static_cast<double>(mean[d]) * mean[d];
            }
            const float scale = 1.0f / std::sqrt(static_cast<float>(sq / dim_ + eps_));
            for (uint32_t d = 0; d < dim_; ++d) vals[d] = scale * mean[d] * gamma_[d];
            const int64_t b = pos / R;
            const int32_t rope_pos = pos == 0 ? 0 : pos_base_ + static_cast<int32_t>(R * b);
            rope_cos_sin(rope_, rope_pos, cs.data(), sn.data());
            for (uint32_t d = 0; d < rope_.rope_dims; ++d) rot[d] = vals[d];
            rope_apply(rope_, cs.data(), sn.data(), rot.data(), false);
            for (uint32_t d = 0; d < rope_.rope_dims; ++d) vals[d] = static_cast<float>(rot[d]);
            float* out = pooled_.data() + static_cast<size_t>(b) * dim_;
            std::memcpy(out, vals.data(), dim_ * sizeof(float));
            if (pos == 0) std::memcpy(dead_.data(), vals.data(), dim_ * sizeof(float));
            else {
                std::memcpy(out + dim_, dead_.data(), dim_ * sizeof(float));
                block_pos_ = rope_pos;
            }
        }
    }
    cells_ = p0 + n;
    return true;
}

// ==== bridge ===========================================================================================================

std::string qsa_tensor_name(uint32_t layer, const char* what) { return "qsa." + std::to_string(layer) + "." + what; }
std::string gdn_tensor_name(uint32_t layer, const char* what) { return "gdn." + std::to_string(layer) + "." + what; }

std::vector<std::pair<std::string, std::vector<uint64_t>>> expected_bridge_tensors(const BridgeFile& f) {
    std::vector<std::pair<std::string, std::vector<uint64_t>>> v;
    const HybridGeometry &S = f.src, &D = f.dst;
    const uint64_t kvS = S.kv_width(), kvT = D.kv_width(), tok = f.token_dim;
    for (uint32_t l = 0; l < D.n_qsa; ++l) {
        const uint64_t in = static_cast<uint64_t>(f.nu) * kvS + tok;
        v.push_back({qsa_tensor_name(l, "wk"), {kvT, in}});
        v.push_back({qsa_tensor_name(l, "bk"), {kvT}});
        v.push_back({qsa_tensor_name(l, "wv"), {kvT, in}});
        v.push_back({qsa_tensor_name(l, "bv"), {kvT}});
        if (D.idx_dim) {
            v.push_back({qsa_tensor_name(l, "ixp"), {D.idx_dim, kvT + tok}});
            v.push_back({qsa_tensor_name(l, "ixc"), {D.idx_dim}});
        }
    }
    for (uint32_t l = 0; l < D.n_gdn; ++l) {
        v.push_back({gdn_tensor_name(l, "a"), {D.gdn_hk, D.vpk(), S.vpk(), D.gdn_dk, S.gdn_dk}});
        v.push_back({gdn_tensor_name(l, "b"), {D.gdn_hk, D.vpk(), S.vpk(), S.gdn_dv, D.gdn_dv}});
    }
    if (f.flags & kBridgeFlagL0Codebook) {
        v.push_back({"l0.proj", {f.l0_dim, kvS}});
        v.push_back({"l0.codebook", {D.vocab, f.l0_dim}});
    }
    return v;
}

bool CacheBridge::load(const std::string& path, std::string* err) {
    BridgeFile f;
    if (!load_bridge_file(path, f, err)) return false;
    return init(std::move(f), err);
}

bool CacheBridge::init(BridgeFile file, std::string* err) {
    std::string why;
    if (!geometry_valid(file.src, &why)) return fail(err, "source geometry: " + why);
    if (!geometry_valid(file.dst, &why)) return fail(err, "target geometry: " + why);
    const HybridGeometry &S = file.src, &D = file.dst;
    if (D.n_qsa && !S.n_qsa) return fail(err, "target has QSA layers, source has none");
    if (D.n_gdn && !S.n_gdn) return fail(err, "target has GDN layers, source has none");
    if (D.n_gdn && S.gdn_hk != D.gdn_hk) return fail(err, "GDN key head counts differ (the map is per key head)");
    if (D.n_qsa && (file.nu < 1 || file.nu > S.n_qsa)) return fail(err, "nu must be in [1, source n_qsa]");
    if (file.token_dim && file.token_dim != D.d_embed) return fail(err, "token_dim must be 0 or the target d_embed");
    if ((file.flags & kBridgeFlagL0Codebook) && (!file.l0_dim || !S.n_qsa)) return fail(err, "L0 codebook flag without l0_dim");
    if (file.flags & ~kBridgeFlagL0Codebook) return fail(err, "unknown header flags");
    const auto want = expected_bridge_tensors(file);
    std::set<std::string> known;
    for (const auto& [name, shape] : want) {
        known.insert(name);
        const BridgeTensor* t = file.find(name);
        if (!t) return fail(err, "missing tensor " + name);
        if (t->shape != shape) {
            std::string s;
            for (uint64_t d : shape) s += (s.empty() ? "" : "x") + std::to_string(d);
            return fail(err, "tensor " + name + " has the wrong shape (want " + s + ")");
        }
        for (float x : t->data)
            if (!std::isfinite(x)) return fail(err, "tensor " + name + " holds a non-finite value");
    }
    for (const auto& t : file.tensors)
        if (!known.count(t.name)) return fail(err, "unexpected tensor " + t.name);

    file_ = std::move(file);
    qsa_src_.assign(D.n_qsa, {});
    wk_.assign(D.n_qsa, nullptr);
    bk_ = wv_ = bv_ = ixp_ = ixc_ = wk_;
    for (uint32_t l = 0; l < file_.dst.n_qsa; ++l) {
        qsa_src_[l] = depth_matched_layers(l, file_.dst.n_qsa, file_.src.n_qsa, file_.nu);
        wk_[l] = file_.find(qsa_tensor_name(l, "wk"));
        bk_[l] = file_.find(qsa_tensor_name(l, "bk"));
        wv_[l] = file_.find(qsa_tensor_name(l, "wv"));
        bv_[l] = file_.find(qsa_tensor_name(l, "bv"));
        if (file_.dst.idx_dim) {
            ixp_[l] = file_.find(qsa_tensor_name(l, "ixp"));
            ixc_[l] = file_.find(qsa_tensor_name(l, "ixc"));
        }
    }
    const HybridGeometry &S2 = file_.src, &D2 = file_.dst;
    gdn_src_.assign(D2.n_gdn, 0);
    gdn_a_.assign(D2.n_gdn, nullptr);
    gdn_b_.assign(D2.n_gdn, nullptr);
    const uint32_t vt = D2.vpk(), vs = S2.vpk();
    gdn_live_.assign(static_cast<size_t>(D2.n_gdn) * D2.gdn_hk * vt * vs, 1);
    for (uint32_t l = 0; l < D2.n_gdn; ++l) {
        gdn_src_[l] = depth_matched_layers(l, D2.n_gdn, S2.n_gdn, 1)[0];
        gdn_a_[l] = file_.find(gdn_tensor_name(l, "a"))->data.data();
        gdn_b_[l] = file_.find(gdn_tensor_name(l, "b"))->data.data();
        const size_t na = static_cast<size_t>(D2.gdn_dk) * S2.gdn_dk, nb = static_cast<size_t>(S2.gdn_dv) * D2.gdn_dv;
        for (uint32_t blk = 0; blk < D2.gdn_hk * vt * vs; ++blk) {
            const float* a = gdn_a_[l] + blk * na;
            const float* b = gdn_b_[l] + blk * nb;
            const bool za = std::all_of(a, a + na, [](float x) { return x == 0.0f; });
            const bool zb = std::all_of(b, b + nb, [](float x) { return x == 0.0f; });
            gdn_live_[static_cast<size_t>(l) * D2.gdn_hk * vt * vs + blk] = !(za || zb);
        }
    }
    l0_proj_ = l0_codebook_ = nullptr;
    l0_norm2_.clear();
    if (file_.flags & kBridgeFlagL0Codebook) {
        l0_proj_ = file_.find("l0.proj");
        l0_codebook_ = file_.find("l0.codebook");
        l0_norm2_.resize(D2.vocab);
        for (uint32_t v = 0; v < D2.vocab; ++v) {
            const float* c = l0_codebook_->data.data() + static_cast<size_t>(v) * file_.l0_dim;
            double s = 0;
            for (uint32_t i = 0; i < file_.l0_dim; ++i) s += static_cast<double>(c[i]) * c[i];
            l0_norm2_[v] = static_cast<float>(s);
        }
    }
    return true;
}

bool CacheBridge::gdn_block_live(uint32_t l, uint32_t qh, uint32_t u, uint32_t v) const {
    const uint32_t vt = file_.dst.vpk(), vs = file_.src.vpk();
    return gdn_live_[((static_cast<size_t>(l) * file_.dst.gdn_hk + qh) * vt + u) * vs + v] != 0;
}

HandoffPlan CacheBridge::plan_handoff(int64_t n_tokens, int64_t n_tail) const {
    int64_t tail = n_tail < 0 ? static_cast<int64_t>(file_.replay_tail) : n_tail;
    tail = std::max<int64_t>({tail, file_.dst.conv_hist, file_.dst.ple_hist});
    HandoffPlan p;
    p.replay_count = std::min<int64_t>(tail, std::max<int64_t>(n_tokens, 0));
    p.translate_end = std::max<int64_t>(n_tokens, 0) - p.replay_count;
    p.replay_begin = p.translate_end;
    return p;
}

bool CacheBridge::translate_qsa(const QsaLayerConstView* src, const QsaLayerView* dst, int64_t t0, int64_t t1,
                                const int32_t* token_ids, const EmbedFn& embed, float* ix_raw, const TranslateOptions& opt,
                                std::string* err) const {
    const HybridGeometry &S = file_.src, &D = file_.dst;
    if (!D.n_qsa) return true;
    if (t0 < 0 || t1 < t0) return fail(err, "bad token range");
    if (!src || !dst) return fail(err, "null layer views");
    const uint32_t kvS = S.kv_width(), kvT = D.kv_width(), tok = file_.token_dim;
    for (uint32_t s = 0; s < S.n_qsa; ++s)
        if (!src[s].k || !src[s].v || src[s].stride < static_cast<int64_t>(kvS)) return fail(err, "bad source QSA view");
    for (uint32_t l = 0; l < D.n_qsa; ++l)
        if (!dst[l].k || !dst[l].v || dst[l].stride < static_cast<int64_t>(kvT)) return fail(err, "bad target QSA view");
    if (tok && (!token_ids || !embed)) return fail(err, "this bridge needs token ids and the target embedding (or recover_token_ids)");
    if (ix_raw && !D.idx_dim) return fail(err, "target has no indexer");
    const int64_t nT = t1 - t0;
    if (!nT) return true;

    const RopeConfig rs{S.qsa_head_dim, S.rope_dims, S.rope_theta, opt.src_rope};
    const RopeConfig rd{D.qsa_head_dim, D.rope_dims, D.rope_theta, opt.dst_rope};
    constexpr int64_t kTile = 16, kChunk = 1024;
    const int threads = resolve_threads(opt.n_threads);
    struct Scratch {
        std::vector<double> kun, vin, yk, yv, cs, sn, rcs, rsn;
    };
    std::vector<Scratch> scratch(static_cast<size_t>(threads));
    for (auto& sc : scratch) {
        sc.kun.resize(static_cast<size_t>(S.n_qsa) * kTile * kvS);
        sc.vin.resize(static_cast<size_t>(S.n_qsa) * kTile * kvS);
        sc.yk.resize(static_cast<size_t>(kTile) * kvT);
        sc.yv.resize(static_cast<size_t>(kTile) * kvT);
        sc.cs.resize(static_cast<size_t>(kTile) * (rs.rope_dims / 2 + 1));
        sc.sn.resize(sc.cs.size());
        sc.rcs.resize(static_cast<size_t>(kTile) * (rd.rope_dims / 2 + 1));
        sc.rsn.resize(sc.rcs.size());
    }
    std::vector<double> emb;
    std::vector<float> erow(tok);
    const uint32_t ix = D.idx_dim;
    for (int64_t c0 = t0; c0 < t1; c0 += kChunk) {
        const int64_t c1 = std::min(t1, c0 + kChunk);
        if (tok) {
            emb.assign(static_cast<size_t>(c1 - c0) * tok, 0.0);
            for (int64_t t = c0; t < c1; ++t) {
                embed(token_ids[t], erow.data());
                for (uint32_t i = 0; i < tok; ++i) emb[static_cast<size_t>(t - c0) * tok + i] = erow[i];
            }
        }
        const int64_t n_tiles = (c1 - c0 + kTile - 1) / kTile;
        parallel_for(n_tiles, threads, [&](int64_t tile, int w) {
            Scratch& sc = scratch[static_cast<size_t>(w)];
            const int64_t a = c0 + tile * kTile, b = std::min(c1, a + kTile), nt = b - a;
            const size_t hs = rs.rope_dims / 2 + 1, hd = rd.rope_dims / 2 + 1;
            for (int64_t j = 0; j < nt; ++j) {
                rope_cos_sin(rs, opt.pos_base + a + j, &sc.cs[j * hs], &sc.sn[j * hs]);
                rope_cos_sin(rd, opt.pos_base + a + j, &sc.rcs[j * hd], &sc.rsn[j * hd]);
            }
            // every source layer, un-rotated, in double
            for (uint32_t s = 0; s < S.n_qsa; ++s)
                for (int64_t j = 0; j < nt; ++j) {
                    const float* kr = src[s].k + (a + j) * src[s].stride;
                    const float* vr = src[s].v + (a + j) * src[s].stride;
                    double* ku = &sc.kun[(static_cast<size_t>(s) * kTile + j) * kvS];
                    double* vu = &sc.vin[(static_cast<size_t>(s) * kTile + j) * kvS];
                    for (uint32_t i = 0; i < kvS; ++i) {
                        ku[i] = kr[i];
                        vu[i] = vr[i];
                    }
                    for (uint32_t h = 0; h < S.qsa_kv_heads; ++h)
                        rope_apply(rs, &sc.cs[j * hs], &sc.sn[j * hs], ku + static_cast<size_t>(h) * S.qsa_head_dim, true);
                }
            for (uint32_t l = 0; l < D.n_qsa; ++l) {
                const auto& srcs = qsa_src_[l];
                const uint32_t in = file_.nu * kvS + tok;
                const float* WK = wk_[l]->data.data();
                const float* WV = wv_[l]->data.data();
                const float* BK = bk_[l]->data.data();
                const float* BV = bv_[l]->data.data();
                for (uint32_t o = 0; o < kvT; ++o) {
                    const float* wk = WK + static_cast<size_t>(o) * in;
                    const float* wv = WV + static_cast<size_t>(o) * in;
                    for (int64_t j = 0; j < nt; ++j) {
                        double ak = BK[o], av = BV[o];
                        for (uint32_t q = 0; q < srcs.size(); ++q) {
                            ak += dot_fd(wk + q * kvS, &sc.kun[(static_cast<size_t>(srcs[q]) * kTile + j) * kvS], kvS);
                            av += dot_fd(wv + q * kvS, &sc.vin[(static_cast<size_t>(srcs[q]) * kTile + j) * kvS], kvS);
                        }
                        if (tok) {
                            const double* e = &emb[static_cast<size_t>(a + j - c0) * tok];
                            ak += dot_fd(wk + file_.nu * kvS, e, tok);
                            av += dot_fd(wv + file_.nu * kvS, e, tok);
                        }
                        sc.yk[j * kvT + o] = ak;
                        sc.yv[j * kvT + o] = av;
                    }
                }
                if (ix_raw) {
                    const float* P = ixp_[l]->data.data();
                    const float* C = ixc_[l]->data.data();
                    for (int64_t j = 0; j < nt; ++j) {
                        float* out = ix_raw + (static_cast<size_t>(l) * nT + (a + j - t0)) * ix;
                        for (uint32_t o = 0; o < ix; ++o) {
                            const float* p = P + static_cast<size_t>(o) * (kvT + tok);
                            double acc = C[o] + dot_fd(p, &sc.yk[j * kvT], kvT);
                            if (tok) acc += dot_fd(p + kvT, &emb[static_cast<size_t>(a + j - c0) * tok], tok);
                            out[o] = static_cast<float>(acc);
                        }
                    }
                }
                for (int64_t j = 0; j < nt; ++j) {
                    double* yk = &sc.yk[j * kvT];
                    for (uint32_t h = 0; h < D.qsa_kv_heads; ++h)
                        rope_apply(rd, &sc.rcs[j * hd], &sc.rsn[j * hd], yk + static_cast<size_t>(h) * D.qsa_head_dim, false);
                    float* ko = dst[l].k + (a + j) * dst[l].stride;
                    float* vo = dst[l].v + (a + j) * dst[l].stride;
                    for (uint32_t i = 0; i < kvT; ++i) {
                        ko[i] = static_cast<float>(yk[i]);
                        vo[i] = static_cast<float>(sc.yv[j * kvT + i]);
                    }
                }
            }
        });
    }
    return true;
}

bool CacheBridge::recover_token_ids(const QsaLayerConstView& src0, int64_t t0, int64_t t1, int32_t* ids_out,
                                    const TranslateOptions& opt, std::string* err) const {
    if (!l0_proj_ || !l0_codebook_) return fail(err, "this bridge has no L0 codebook");
    if (!src0.k || src0.stride < static_cast<int64_t>(file_.src.kv_width()) || !ids_out || t1 < t0 || t0 < 0)
        return fail(err, "bad arguments");
    const HybridGeometry& S = file_.src;
    const RopeConfig rs{S.qsa_head_dim, S.rope_dims, S.rope_theta, opt.src_rope};
    const uint32_t kv = S.kv_width(), dl = file_.l0_dim, V = file_.dst.vocab;
    parallel_for(t1 - t0, opt.n_threads, [&](int64_t i, int) {
        const int64_t t = t0 + i;
        std::vector<double> ku(kv), cs(rs.rope_dims / 2 + 1), sn(rs.rope_dims / 2 + 1);
        std::vector<float> z(dl);
        rope_cos_sin(rs, opt.pos_base + t, cs.data(), sn.data());
        const float* kr = src0.k + t * src0.stride;
        for (uint32_t k = 0; k < kv; ++k) ku[k] = kr[k];
        for (uint32_t h = 0; h < S.qsa_kv_heads; ++h) rope_apply(rs, cs.data(), sn.data(), ku.data() + static_cast<size_t>(h) * S.qsa_head_dim, true);
        for (uint32_t o = 0; o < dl; ++o) z[o] = static_cast<float>(dot_fd(l0_proj_->data.data() + static_cast<size_t>(o) * kv, ku.data(), kv));
        int32_t best = 0;
        float best_d = std::numeric_limits<float>::infinity();
        for (uint32_t v = 0; v < V; ++v) {
            const float* c = l0_codebook_->data.data() + static_cast<size_t>(v) * dl;
            float d = 0;
            for (uint32_t k = 0; k < dl; ++k) d += z[k] * c[k];
            d = l0_norm2_[v] - 2.0f * d;
            if (d < best_d) {
                best_d = d;
                best = static_cast<int32_t>(v);
            }
        }
        ids_out[i] = best;
    });
    return true;
}

bool CacheBridge::translate_gdn(const float* const* src_states, GdnCacheLayout sl, float* const* dst_states, GdnCacheLayout dl,
                                const TranslateOptions& opt, std::string* err) const {
    const HybridGeometry &S = file_.src, &D = file_.dst;
    if (!D.n_gdn) return true;
    if (!src_states || !dst_states) return fail(err, "null GDN state arrays");
    for (uint32_t s = 0; s < S.n_gdn; ++s)
        if (!src_states[s]) return fail(err, "null source GDN state " + std::to_string(s));
    for (uint32_t l = 0; l < D.n_gdn; ++l)
        if (!dst_states[l]) return fail(err, "null target GDN state " + std::to_string(l));
    const uint32_t hk = D.gdn_hk, vt = D.vpk(), vs = S.vpk();
    const uint32_t dkS = S.gdn_dk, dvS = S.gdn_dv, dkT = D.gdn_dk, dvT = D.gdn_dv;
    const int threads = resolve_threads(opt.n_threads);
    struct Scratch {
        std::vector<float> sv, tmp, out;
    };
    std::vector<Scratch> scratch(static_cast<size_t>(threads));
    for (auto& sc : scratch) {
        sc.sv.resize(static_cast<size_t>(dkS) * dvS);
        sc.tmp.resize(static_cast<size_t>(dkT) * dvS);
        sc.out.resize(static_cast<size_t>(dkT) * dvT);
    }
    const size_t na = static_cast<size_t>(dkT) * dkS, nb = static_cast<size_t>(dvS) * dvT;
    const int64_t n_tasks = static_cast<int64_t>(D.n_gdn) * hk * vt;
    parallel_for(n_tasks, threads, [&](int64_t task, int w) {
        Scratch& sc = scratch[static_cast<size_t>(w)];
        const uint32_t u = static_cast<uint32_t>(task % vt);
        const uint32_t qh = static_cast<uint32_t>((task / vt) % hk);
        const uint32_t l = static_cast<uint32_t>(task / (static_cast<int64_t>(vt) * hk));
        const float* srcS = src_states[gdn_src_[l]];
        std::fill(sc.out.begin(), sc.out.end(), 0.0f);
        for (uint32_t v = 0; v < vs; ++v) {
            if (!gdn_block_live(l, qh, u, v)) continue;
            const GdnHeadView hv = gdn_head_view(S, sl.order, gdn_physical_head(sl.pairing, hk, vs, qh, v));
            const size_t blk = (static_cast<size_t>(qh) * vt + u) * vs + v;
            std::fill(sc.tmp.begin(), sc.tmp.end(), 0.0f);
            gemm_acc(gdn_a_[l] + blk * na, dkS, srcS + hv.offset, hv.row_stride, sc.tmp.data(), dvS, dkT, dvS, dkS);
            gemm_acc(sc.tmp.data(), dvS, gdn_b_[l] + blk * nb, dvT, sc.out.data(), dvT, dkT, dvT, dvS);
        }
        const GdnHeadView ov = gdn_head_view(D, dl.order, gdn_physical_head(dl.pairing, hk, vt, qh, u));
        float* o = dst_states[l];
        for (uint32_t r = 0; r < dkT; ++r) std::memcpy(o + ov.offset + r * ov.row_stride, sc.out.data() + static_cast<size_t>(r) * dvT, dvT * sizeof(float));
    });
    return true;
}

// ==== segments =========================================================================================================

bool SegmentTable::append(int64_t begin, int64_t end_, uint64_t origin, std::string* err) {
    if (begin != end()) return fail(err, "segment must start at " + std::to_string(end()));
    if (end_ <= begin) return fail(err, "empty segment");
    if (!segs_.empty() && segs_.back().origin == origin) segs_.back().end = end_;
    else segs_.push_back({begin, end_, origin});
    return true;
}

std::vector<Segment> SegmentTable::pending(uint64_t target) const {
    std::vector<Segment> out;
    for (const auto& s : segs_)
        if (s.origin != target) out.push_back(s);
    return out;
}

void SegmentTable::retag(int64_t begin, int64_t end_, uint64_t target) {
    std::vector<Segment> out;
    auto push = [&out](Segment s) {
        if (s.end <= s.begin) return;
        if (!out.empty() && out.back().origin == s.origin && out.back().end == s.begin) out.back().end = s.end;
        else out.push_back(s);
    };
    for (const auto& s : segs_) {
        if (s.end <= begin || s.begin >= end_) {
            push(s);
            continue;
        }
        push({s.begin, std::max(s.begin, std::min(s.end, begin)), s.origin});
        push({std::max(s.begin, begin), std::min(s.end, end_), target});
        push({std::min(s.end, std::max(s.begin, end_)), s.end, s.origin});
    }
    segs_ = std::move(out);
}

bool translate_turn(const CacheBridge& bridge, SegmentTable& table, uint64_t target_id, const TurnCaches& c,
                    const int32_t* token_ids, const EmbedFn& embed, const TranslateOptions& opt, TurnStats* stats,
                    std::string* err) {
    TurnStats st;
    const auto pend = table.pending(target_id);
    const HybridGeometry& D = bridge.dst();
    constexpr int64_t kStep = 4096;
    std::vector<float> raw;
    for (const auto& seg : pend) {
        if (c.ix)
            for (uint32_t l = 0; l < D.n_qsa; ++l)
                if (c.ix[l].cells() != seg.begin)
                    return fail(err, "indexer builder of layer " + std::to_string(l) + " holds " + std::to_string(c.ix[l].cells()) +
                                         " cells, the pending segment starts at " + std::to_string(seg.begin));
        for (int64_t a = seg.begin; a < seg.end; a += kStep) {
            const int64_t b = std::min(seg.end, a + kStep);
            if (c.ix) raw.assign(static_cast<size_t>(D.n_qsa) * (b - a) * D.idx_dim, 0.0f);
            if (D.n_qsa && !bridge.translate_qsa(c.src_qsa, c.dst_qsa, a, b, token_ids, embed, c.ix ? raw.data() : nullptr, opt, err))
                return false;
            if (c.ix)
                for (uint32_t l = 0; l < D.n_qsa; ++l)
                    if (!c.ix[l].append(raw.data() + static_cast<size_t>(l) * (b - a) * D.idx_dim, a, b - a, err)) return false;
        }
        table.retag(seg.begin, seg.end, target_id);
        st.tokens_translated += seg.end - seg.begin;
        ++st.segments_translated;
    }
    if (!pend.empty() && c.src_gdn && c.dst_gdn) {
        if (!bridge.translate_gdn(c.src_gdn, c.src_gdn_layout, c.dst_gdn, c.dst_gdn_layout, opt, err)) return false;
        st.gdn_translated = true;
    }
    if (stats) *stats = st;
    return true;
}

#if !defined(STRATA_BRIDGE_HAVE_CUDA)
GdnDeviceBridge* gdn_device_create(const CacheBridge&, std::string* err) {
    fail(err, "strata_bridge was built without CUDA");
    return nullptr;
}
void gdn_device_destroy(GdnDeviceBridge*) {}
bool gdn_device_translate(GdnDeviceBridge*, const float* const*, GdnCacheLayout, float* const*, GdnCacheLayout, void*,
                          std::string* err) {
    return fail(err, "strata_bridge was built without CUDA");
}
#endif

}  // namespace strata::bridge
