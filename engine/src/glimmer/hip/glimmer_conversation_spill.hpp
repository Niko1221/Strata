#pragma once
// engine/src/glimmer/hip/glimmer_conversation_spill.hpp
// HIP-only disk persistence of the solo conversation KV cache (--conversation-spill-dir /
// --conversation-spill-persist): written on a graceful shutdown, read back at start.
//
// The verification discipline is the Qwen3.8-Flash-Next (main engine) one, reused here:
//   - identity = sampled model fingerprint (first/last MiB, role-tagged) + config fingerprint
//     built with SessionIdentityBuilder (strata/core/conversation_file.hpp);
//   - 64-byte header: magic, version, header_size, model, config, payload size, reserved,
//     header_hash = session_hash64(first 56 bytes, seed 0);
//   - the header and identity are checked BEFORE any payload byte is parsed;
//   - payload is parsed with bounded counts against the expected geometry, and its
//     SessionHasher digest is checked against the trailer before the snapshot is handed out;
//   - the write is atomic: an exclusive temporary file beside the destination, fsync, then
//     rename, so a failed write leaves the previous file untouched.
// A file that fails any check is garbage or belongs to another model/settings: the caller
// deletes it at start (adopt_locked in conversation_spill.hpp does the same for its .session
// files).  The payload format is glimmer-specific (global + SWA layers, row_bytes by KV
// mode); it is not a SavedConversation session file.
//
// HIP only: this header is included only by hip/glimmer_hip_engine.cu.

#include "strata/core/conversation_file.hpp"

#include <bit>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <random>
#include <string>
#include <system_error>
#include <vector>

#ifndef _WIN32
#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>
#endif

static_assert(std::endian::native == std::endian::little,
              "glimmer conversation-spill files are little-endian only");

namespace strata::glimmer::spill {

namespace detail {
constexpr char kMagic[8] = {'G', 'L', 'I', 'M', 'K', 'V', 'S', '\x01'};
constexpr char kEnd[8] = {'G', 'L', 'I', 'M', 'K', 'V', 'E', '\x01'};
constexpr uint32_t kVersion = 1;
constexpr size_t kHeader = 64, kTrailer = 16;

inline void put_pod(std::string& b, const uint64_t v) { b.append(reinterpret_cast<const char*>(&v), 8); }
inline void put_pod(std::string& b, const int64_t v) { b.append(reinterpret_cast<const char*>(&v), 8); }
inline void put_pod(std::string& b, const uint32_t v) { b.append(reinterpret_cast<const char*>(&v), 4); }

inline std::string temp_name(const std::string& leaf) {
    std::random_device rd;
    uint64_t r = (uint64_t(rd()) << 32) ^ uint64_t(rd());
    r ^= (uint64_t) std::chrono::steady_clock::now().time_since_epoch().count();
#ifndef _WIN32
    r ^= (uint64_t) ::getpid();
#else
    r ^= (uint64_t) _getpid();
#endif
    char hex[17];
    std::snprintf(hex, sizeof hex, "%016llx", (unsigned long long) r);
    return "." + leaf + "." + hex + ".tmp";
}

inline bool write_all_fd(int fd, const void* data, size_t n) {
    const uint8_t* p = static_cast<const uint8_t*>(data);
    while (n > 0) {
        const ssize_t w = ::write(fd, p, n);
        if (w <= 0) return false;
        p += (size_t) w;
        n -= (size_t) w;
    }
    return true;
}
}  // namespace detail

/// The geometry a saved snapshot must match: resolved KV modes, window/ring caps and
/// row bytes (the bytes a layer's K/V row holds), plus the per-layer SWA pattern.
struct Geometry {
    int64_t n_layers = 0;
    int64_t n_kv = 0;
    int64_t head_dim = 0;
    int64_t max_ctx = 0;
    int64_t global_mode = 0;   // KvMode value
    int64_t swa_mode = 0;      // KvMode value
    int64_t sw_win = 0;
    int64_t ring_cap = 0;
    uint64_t global_row_bytes = 0;
    uint64_t swa_row_bytes = 0;
    std::vector<int> sw_pattern;  // size n_layers: 0 = global layer, nonzero = SWA layer
};

struct Layer {
    uint8_t kind = 0;        // 0 = global, 1 = SWA
    uint64_t rows = 0;       // global: token_count; SWA: min(token_count, ring_cap)
    std::vector<uint8_t> k;
    std::vector<uint8_t> v;
};

struct Snapshot {
    Geometry geo;
    uint64_t token_count = 0;
    std::vector<int32_t> tokens;
    int64_t swa_oldest = 0;  // earliest position in the saved SWA window
    std::vector<Layer> layers;
};

inline bool validate_snapshot(const Snapshot& s, std::string& error) {
    const Geometry& g = s.geo;
    if (g.n_layers <= 0 || g.n_kv <= 0 || g.head_dim <= 0 || g.max_ctx <= 0 ||
        (size_t) g.n_layers != g.sw_pattern.size() ||
        g.global_row_bytes == 0 || g.swa_row_bytes == 0 || g.ring_cap <= 0 ||
        s.token_count == 0 || s.token_count > (uint64_t) g.max_ctx ||
        s.tokens.size() != (size_t) s.token_count ||
        s.layers.size() != (size_t) g.n_layers ||
        s.swa_oldest < 0 || s.swa_oldest > (int64_t) s.token_count) {
        error = "glimmer spill: snapshot geometry out of bounds";
        return false;
    }
    const uint64_t swa_rows = std::min<uint64_t>(s.token_count, (uint64_t) g.ring_cap);
    if ((uint64_t) s.swa_oldest != s.token_count - swa_rows) {
        error = "glimmer spill: SWA oldest does not match the saved window";
        return false;
    }
    for (size_t i = 0; i < s.layers.size(); ++i) {
        const Layer& l = s.layers[i];
        const bool want_swa = g.sw_pattern[i] != 0;
        const uint64_t want_rows = want_swa ? swa_rows : s.token_count;
        const uint64_t want_bytes = want_rows * (want_swa ? g.swa_row_bytes : g.global_row_bytes);
        if ((l.kind != 0) != want_swa || l.rows != want_rows ||
            l.k.size() != (size_t) want_bytes || l.v.size() != (size_t) want_bytes) {
            error = "glimmer spill: layer " + std::to_string(i) + " shape does not match the geometry";
            return false;
        }
    }
    return true;
}

inline uint64_t payload_bytes_of(const Snapshot& s) {
    uint64_t n = 12 * 8 + (uint64_t) s.tokens.size() * sizeof(int32_t);
    for (const auto& l : s.layers) n += 1 + 8 + (uint64_t) l.k.size() + (uint64_t) l.v.size();
    return n;
}

// ---- identity (reuses the main engine's primitives) ----

inline bool model_fingerprint(const std::vector<core::SessionModelFile>& files,
                             uint64_t& fingerprint, std::string& error) {
    return core::session_model_fingerprint(files, fingerprint, error);
}

inline uint64_t config_fingerprint(const std::string& engine_version, const Geometry& g) {
    core::SessionIdentityBuilder b(0x474C494D434F4647ull);  // "GLIMCF G" seed marker
    b.str("engine", engine_version);
    b.str("backend", "hip");
    b.i64("global_kv", g.global_mode);
    b.i64("swa_kv", g.swa_mode);
    b.i64("max_context", g.max_ctx);
    b.i64("n_layers", g.n_layers);
    b.i64("n_kv", g.n_kv);
    b.i64("head_dim", g.head_dim);
    b.i64("sw_win", g.sw_win);
    // ring_cap is capacity, not identity: the planner picks it from free VRAM, so a
    // restart may legitimately choose a larger ring.  Restore accepts a saved ring
    // that fits in the current one (read_file); the fingerprint must not punish it.
    b.u64("global_row_bytes", g.global_row_bytes);
    b.u64("swa_row_bytes", g.swa_row_bytes);
    b.u64("sw_pattern", (uint64_t) g.sw_pattern.size());
    for (int p : g.sw_pattern) b.i64("sw", (int64_t) p);
    return b.digest();
}

// ---- fp-<16 hex> stable folder (mirrors conversation_spill.hpp's persist_name) ----

inline std::string persist_name(uint64_t fingerprint) {
    char b[32];
    std::snprintf(b, sizeof b, "fp-%016llx", (unsigned long long) fingerprint);
    return b;
}

inline bool is_persist_name(const std::string& n) {
    if (n.size() != 19 || n.compare(0, 3, "fp-") != 0) return false;
    for (size_t i = 3; i < n.size(); ++i)
        if (!((n[i] >= '0' && n[i] <= '9') || (n[i] >= 'a' && n[i] <= 'f'))) return false;
    return true;
}

#ifndef _WIN32
inline int try_lock_folder(const std::filesystem::path& dir) {
    const std::filesystem::path p = dir / ".lock";
    const int fd = ::open(p.c_str(), O_RDWR | O_CREAT | O_CLOEXEC | O_NOFOLLOW, 0600);
    if (fd < 0) return -1;
    if (::flock(fd, LOCK_EX | LOCK_NB) != 0) { ::close(fd); return -1; }
    return fd;
}
inline void unlock_folder(int fd) { if (fd >= 0) ::close(fd); }
#else
inline int try_lock_folder(const std::filesystem::path&) { return -1; }  // no flock on Windows: proceed without a lock
inline void unlock_folder(int) {}
#endif

/// Removes the unheld `fp-<hex>` folders under `root` other than `keep` (a live engine's
/// lock refuses, so its folder stays).  Returns how many went.
inline size_t clean_dead_fp_folders(const std::filesystem::path& root, const std::string& keep) {
#ifdef _WIN32
    (void) root; (void) keep;
    return 0;
#else
    size_t n = 0;
    std::error_code ec;
    for (std::filesystem::directory_iterator it(root, ec), end; !ec && it != end; it.increment(ec)) {
        const std::filesystem::path p = it->path();
        std::error_code e2;
        if (it->is_symlink(e2) || !it->is_directory(e2) || !is_persist_name(p.filename().string()) ||
            p.filename().string() == keep) continue;
        const int fd = try_lock_folder(p);
        if (fd < 0) continue;  // held by a live engine, or cannot be checked: kept
        unlock_folder(fd);
        std::filesystem::remove_all(p, e2);
        if (!e2) ++n;
    }
    return n;
#endif
}

// ---- write (atomic, header first, payload hashed as written) ----

inline bool write_file(const std::string& path, const Snapshot& snap,
                       const core::SessionFileIdentity& id, std::string& error) {
    if (!validate_snapshot(snap, error)) return false;
    const uint64_t payload = payload_bytes_of(snap);
    const std::filesystem::path dest(path);
    const std::filesystem::path dir = dest.parent_path().empty() ? std::filesystem::path(".") : dest.parent_path();
    const std::string tmp_name = detail::temp_name(dest.filename().string());
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    if (ec || !std::filesystem::is_directory(dir, ec)) {
        error = "glimmer spill: folder " + dir.string() + " cannot be used";
        return false;
    }
    uint8_t h[detail::kHeader];
    std::memset(h, 0, detail::kHeader);
    std::memcpy(h, detail::kMagic, 8);
    const uint32_t version = detail::kVersion;
    const uint32_t hsize = detail::kHeader;
    std::memcpy(h + 8, &version, 4);
    std::memcpy(h + 12, &hsize, 4);
    std::memcpy(h + 16, &id.model, 8);
    std::memcpy(h + 24, &id.config, 8);
    std::memcpy(h + 32, &payload, 8);
    const uint64_t hh = core::session_hash64(h, 56, 0);
    std::memcpy(h + 56, &hh, 8);

    auto fail_tmp = [&](const std::string& msg) {
        error = msg;
        std::error_code e2;
        std::filesystem::remove(dir / tmp_name, e2);
        return false;
    };

#ifdef _WIN32
    std::ofstream f(dir / tmp_name, std::ios::binary | std::ios::trunc);
    if (!f) return fail_tmp("glimmer spill: cannot create " + (dir / tmp_name).string());
    auto put = [&](const void* data, size_t n) {
        f.write(reinterpret_cast<const char*>(data), (std::streamsize) n);
        return (bool) f;
    };
    core::SessionHasher hasher(0);
    auto put_hash = [&](const void* data, size_t n) {
        hasher.update(data, n);
        return put(data, n);
    };
    if (!put(h, detail::kHeader)) return fail_tmp("glimmer spill: header write failed");
    const Geometry& g = snap.geo;
    if (!put_hash(&g.n_layers, 8) || !put_hash(&g.n_kv, 8) || !put_hash(&g.head_dim, 8) ||
        !put_hash(&g.max_ctx, 8) || !put_hash(&g.global_mode, 8) || !put_hash(&g.swa_mode, 8) ||
        !put_hash(&g.sw_win, 8) || !put_hash(&g.ring_cap, 8) ||
        !put_hash(&g.global_row_bytes, 8) || !put_hash(&g.swa_row_bytes, 8) ||
        !put_hash(&snap.swa_oldest, 8) || !put_hash(&snap.token_count, 8)) return fail_tmp("glimmer spill: geometry write failed");
    if (!put_hash(snap.tokens.data(), snap.tokens.size() * sizeof(int32_t))) return fail_tmp("glimmer spill: token write failed");
    for (const auto& l : snap.layers) {
        if (!put_hash(&l.kind, 1) || !put_hash(&l.rows, 8) ||
            !put_hash(l.k.data(), l.k.size()) || !put_hash(l.v.data(), l.v.size()))
            return fail_tmp("glimmer spill: layer write failed");
    }
    const uint64_t ph = hasher.digest();
    if (!put(&ph, 8) || !put(detail::kEnd, 8)) return fail_tmp("glimmer spill: trailer write failed");
    f.flush();
    if (!f) return fail_tmp("glimmer spill: flush failed");
    f.close();
    if (std::filesystem::rename(dir / tmp_name, dest, ec)) return fail_tmp("glimmer spill: rename failed");
    return true;
#else
    const int fd = ::open((dir / tmp_name).c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC | O_NOFOLLOW, 0600);
    if (fd < 0) return fail_tmp("glimmer spill: cannot create " + (dir / tmp_name).string());
    auto put = [&](const void* data, size_t n) { return detail::write_all_fd(fd, data, n); };
    core::SessionHasher hasher(0);
    auto put_hash = [&](const void* data, size_t n) {
        hasher.update(data, n);
        return put(data, n);
    };
    bool ok = put(h, detail::kHeader);
    const Geometry& g = snap.geo;
    ok = ok && put_hash(&g.n_layers, 8) && put_hash(&g.n_kv, 8) && put_hash(&g.head_dim, 8) &&
         put_hash(&g.max_ctx, 8) && put_hash(&g.global_mode, 8) && put_hash(&g.swa_mode, 8) &&
         put_hash(&g.sw_win, 8) && put_hash(&g.ring_cap, 8) &&
         put_hash(&g.global_row_bytes, 8) && put_hash(&g.swa_row_bytes, 8) &&
         put_hash(&snap.swa_oldest, 8) && put_hash(&snap.token_count, 8);
    ok = ok && put_hash(snap.tokens.data(), snap.tokens.size() * sizeof(int32_t));
    for (const auto& l : snap.layers) {
        ok = ok && put_hash(&l.kind, 1) && put_hash(&l.rows, 8) &&
             put_hash(l.k.data(), l.k.size()) && put_hash(l.v.data(), l.v.size());
        if (!ok) break;
    }
    if (ok) {
        const uint64_t ph = hasher.digest();
        ok = put(&ph, 8) && put(detail::kEnd, 8);
    }
    if (ok && ::fsync(fd) != 0) ok = false;
    ::close(fd);
    if (!ok) return fail_tmp("glimmer spill: write failed");
    if (::rename((dir / tmp_name).c_str(), dest.c_str()) != 0) return fail_tmp("glimmer spill: rename failed");
    return true;
#endif
}

// ---- read (fail-closed: header + identity before payload, bounded parse, payload hash) ----

inline bool read_file(const std::string& path, const core::SessionFileIdentity& id,
                      const Geometry& expect, Snapshot& out, std::string& error) {
    std::error_code ec;
    if (std::filesystem::is_symlink(path, ec) || !std::filesystem::is_regular_file(path, ec)) {
        error = "glimmer spill: not a regular file";
        return false;
    }
    const uint64_t size = std::filesystem::file_size(path, ec);
    if (ec || size < detail::kHeader + detail::kTrailer) {
        error = "glimmer spill: size below the minimum";
        return false;
    }
    std::FILE* fp = std::fopen(path.c_str(), "rb");
    if (!fp) { error = "glimmer spill: cannot open"; return false; }
    struct Guard { std::FILE* f; ~Guard() { if (f) std::fclose(f); } };
    Guard guard{fp};
    uint8_t h[detail::kHeader];
    if (std::fread(h, 1, detail::kHeader, fp) != detail::kHeader) {
        error = "glimmer spill: header read error";
        return false;
    }
    uint32_t version = 0, hsize = 0;
    uint64_t model = 0, config = 0, payload = 0, r0 = 0, r1 = 0, hh = 0;
    std::memcpy(&version, h + 8, 4); std::memcpy(&hsize, h + 12, 4);
    std::memcpy(&model, h + 16, 8); std::memcpy(&config, h + 24, 8);
    std::memcpy(&payload, h + 32, 8); std::memcpy(&r0, h + 40, 8);
    std::memcpy(&r1, h + 48, 8); std::memcpy(&hh, h + 56, 8);
    if (std::memcmp(h, detail::kMagic, 8) != 0) {
        error = "glimmer spill: not a glimmer spill file (magic)";
        return false;
    }
    if (hh != core::session_hash64(h, 56, 0)) {
        error = "glimmer spill: header checksum mismatch";
        return false;
    }
    if (version != detail::kVersion || hsize != detail::kHeader || r0 || r1) {
        error = "glimmer spill: invalid header fields";
        return false;
    }
    if (model != id.model) {
        error = "glimmer spill: saved with another model (model fingerprint differs)";
        return false;
    }
    if (config != id.config) {
        error = "glimmer spill: saved with another engine configuration (config fingerprint differs)";
        return false;
    }
    if (payload != size - detail::kHeader - detail::kTrailer) {
        error = "glimmer spill: size does not match the header";
        return false;
    }
    // Bounded sequential parse: every count is checked against the bytes left
    // in the payload before its array is allocated.
    core::SessionHasher hasher(0);
    uint64_t left = payload;
    auto read_pod = [&](void* dst, size_t n) -> bool {
        if (n > left) return false;
        if (std::fread(dst, 1, n, fp) != n) return false;
        hasher.update(dst, n);
        left -= n;
        return true;
    };
    Snapshot parsed;
    parsed.geo = expect;
    uint64_t n_layers = 0, n_kv = 0, head_dim = 0, max_ctx = 0, global_mode = 0, swa_mode = 0,
             sw_win = 0, ring_cap = 0, global_rb = 0, swa_rb = 0, swa_oldest = 0, token_count = 0;
    if (!read_pod(&n_layers, 8) || !read_pod(&n_kv, 8) || !read_pod(&head_dim, 8) ||
        !read_pod(&max_ctx, 8) || !read_pod(&global_mode, 8) || !read_pod(&swa_mode, 8) ||
        !read_pod(&sw_win, 8) || !read_pod(&ring_cap, 8) || !read_pod(&global_rb, 8) ||
        !read_pod(&swa_rb, 8) || !read_pod(&swa_oldest, 8) || !read_pod(&token_count, 8)) {
        error = "glimmer spill: truncated geometry";
        return false;
    }
    if (n_layers != (uint64_t) expect.n_layers || n_kv != (uint64_t) expect.n_kv ||
        head_dim != (uint64_t) expect.head_dim || max_ctx != (uint64_t) expect.max_ctx ||
        global_mode != (uint64_t) expect.global_mode || swa_mode != (uint64_t) expect.swa_mode ||
        sw_win != (uint64_t) expect.sw_win ||
        global_rb != expect.global_row_bytes || swa_rb != expect.swa_row_bytes ||
        ring_cap == 0 || ring_cap > (uint64_t) expect.ring_cap) {
        // ring_cap: the saved ring must fit in the current ring (capacity, not identity).
        error = "glimmer spill: saved geometry does not match this engine";
        return false;
    }
    parsed.geo.ring_cap = (int64_t) ring_cap;  // validate_snapshot checks rows against the saved ring
    if (token_count == 0 || token_count > (uint64_t) expect.max_ctx ||
        token_count > left / sizeof(int32_t)) {
        error = "glimmer spill: token count out of bounds";
        return false;
    }
    parsed.token_count = token_count;
    parsed.swa_oldest = (int64_t) swa_oldest;
    parsed.tokens.resize((size_t) token_count);
    if (!read_pod(parsed.tokens.data(), parsed.tokens.size() * sizeof(int32_t))) {
        error = "glimmer spill: truncated tokens";
        return false;
    }
    const uint64_t swa_rows = std::min<uint64_t>(token_count, ring_cap);  // the saved ring's window
    if (ring_cap == 0 || swa_oldest != token_count - swa_rows) {
        error = "glimmer spill: SWA oldest does not match the saved window";
        return false;
    }
    parsed.layers.reserve((size_t) expect.n_layers);
    for (int64_t li = 0; li < expect.n_layers; ++li) {
        const bool want_swa = expect.sw_pattern[(size_t) li] != 0;
        const uint64_t want_rows = want_swa ? swa_rows : token_count;
        const uint64_t want_bytes = want_rows * (want_swa ? expect.swa_row_bytes : expect.global_row_bytes);
        if (want_bytes > left / 2) {
            error = "glimmer spill: layer " + std::to_string(li) + " exceeds the payload";
            return false;
        }
        Layer layer;
        uint8_t kind = 0;
        uint64_t rows = 0;
        if (!read_pod(&kind, 1) || !read_pod(&rows, 8) ||
            (kind != 0) != want_swa || rows != want_rows) {
            error = "glimmer spill: layer " + std::to_string(li) + " shape does not match the geometry";
            return false;
        }
        layer.kind = kind;
        layer.rows = rows;
        layer.k.resize((size_t) want_bytes);
        layer.v.resize((size_t) want_bytes);
        if (!read_pod(layer.k.data(), layer.k.size()) || !read_pod(layer.v.data(), layer.v.size())) {
            error = "glimmer spill: truncated layer " + std::to_string(li);
            return false;
        }
        parsed.layers.push_back(std::move(layer));
    }
    if (left != 0) {
        error = "glimmer spill: payload has unparsed bytes";
        return false;
    }
    uint8_t t[detail::kTrailer];
    if (std::fread(t, 1, detail::kTrailer, fp) != detail::kTrailer) {
        error = "glimmer spill: trailer read error";
        return false;
    }
    uint64_t ph = 0;
    std::memcpy(&ph, t, 8);
    if (ph != hasher.digest()) {
        error = "glimmer spill: payload checksum mismatch";
        return false;
    }
    if (std::memcmp(t + 8, detail::kEnd, 8) != 0) {
        error = "glimmer spill: bad end marker";
        return false;
    }
    if (!validate_snapshot(parsed, error)) return false;
    out = std::move(parsed);
    return true;
}

// ---- header peek (no payload parse): pin the planner's KV-mode choice before allocation ----
// The KV modes the planner picks depend on free VRAM, so a restart may pick different
// ones than the run that saved the file.  When --conversation-spill-persist is set and a
// file exists, its header's modes are pinned as the explicit choice instead of Auto.
// Only magic/version/header checksum + geometry plausibility are checked here; the full
// verify happens later in read_file (and a bad file is deleted there, never restored).
inline bool peek_header(const std::string& path, Geometry& geo, std::string& error) {
    std::error_code ec;
    if (!std::filesystem::is_regular_file(path, ec)) {
        error = "glimmer spill: no saved file to peek";
        return false;
    }
    std::FILE* fp = std::fopen(path.c_str(), "rb");
    if (!fp) { error = "glimmer spill: cannot open for peek"; return false; }
    struct Guard { std::FILE* f; ~Guard() { if (f) std::fclose(f); } };
    Guard guard{fp};
    uint8_t h[detail::kHeader];
    if (std::fread(h, 1, detail::kHeader, fp) != detail::kHeader) {
        error = "glimmer spill: header read error (peek)";
        return false;
    }
    uint32_t version = 0, hsize = 0;
    uint64_t r0 = 0, r1 = 0, hh = 0;
    std::memcpy(&version, h + 8, 4); std::memcpy(&hsize, h + 12, 4);
    std::memcpy(&r0, h + 40, 8); std::memcpy(&r1, h + 48, 8); std::memcpy(&hh, h + 56, 8);
    if (std::memcmp(h, detail::kMagic, 8) != 0 || version != detail::kVersion ||
        hsize != detail::kHeader || r0 || r1 || hh != core::session_hash64(h, 56, 0)) {
        error = "glimmer spill: header invalid (peek)";
        return false;
    }
    uint64_t f[12];
    if (std::fread(f, 8, 12, fp) != 12) {
        error = "glimmer spill: truncated geometry (peek)";
        return false;
    }
    if (f[0] == 0 || f[1] == 0 || f[2] == 0 || f[3] == 0 || f[4] > 5 || f[5] > 5 ||
        f[6] == 0 || f[7] == 0 || f[8] == 0 || f[9] == 0) {
        error = "glimmer spill: implausible geometry (peek)";
        return false;
    }
    geo = Geometry{};
    geo.n_layers = (int64_t) f[0]; geo.n_kv = (int64_t) f[1]; geo.head_dim = (int64_t) f[2];
    geo.max_ctx = (int64_t) f[3]; geo.global_mode = (int64_t) f[4]; geo.swa_mode = (int64_t) f[5];
    geo.sw_win = (int64_t) f[6]; geo.ring_cap = (int64_t) f[7];
    geo.global_row_bytes = f[8]; geo.swa_row_bytes = f[9];
    return true;
}

}  // namespace strata::glimmer::spill
