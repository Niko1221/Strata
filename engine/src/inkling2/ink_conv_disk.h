// ink_conv_disk.h - the disk layer of the Inkling conversation cache (0.2.25 item 1), GPU-free and backend-free.
//
// One file per parked conversation: a header that says what the bytes mean (an identity string the backend builds: model files, engine build, K/V type and layout, window),
// the token ids of the prefix the state belongs to, the pictures inside it (ink_pic_reuse.h), and the opaque payload the backend exported (ParkedState).  A file whose identity
// differs from the running engine's, whose hash does not match, or that is cut short is refused and removed: the turn then reads its prompt cold.  The total size is capped
// (--conversation-cache-gb): the least recently used files go first.  Writes go to a temporary name and are renamed, so a crash leaves no half file under a real name.
// The hash detects accidental damage (a 64-bit word-mix hash, NOT cryptographic): restore only files this engine wrote.
#pragma once

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <thread>
#include <vector>
#if !defined(_WIN32)
#include <cerrno>
#include <fcntl.h>
#include <unistd.h>
#endif

#include "ink_pic_reuse.h"

namespace ink2 {

inline uint64_t conv_hash64(const void* data, size_t n, uint64_t seed = 0x9E3779B97F4A7C15ull) {
    const uint8_t* p = static_cast<const uint8_t*>(data);
    uint64_t h = seed ^ (n * 0xC2B2AE3D27D4EB4Full);
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        uint64_t w;
        std::memcpy(&w, p + i, 8);
        h ^= w * 0x9E3779B185EBCA87ull;
        h = (h << 31) | (h >> 33);
        h *= 0xC2B2AE3D27D4EB4Full;
    }
    uint64_t t = 0;
    for (size_t k = 0; i + k < n; ++k) t |= static_cast<uint64_t>(p[i + k]) << (8 * k);
    h ^= t * 0x165667B19E3779F9ull;
    h ^= h >> 29; h *= 0xBF58476D1CE4E5B9ull; h ^= h >> 32;
    return h;
}

class ConvDisk {
public:
    struct Entry {
        std::filesystem::path path;
        std::vector<int32_t> tokens;
        std::vector<PicSpan> pics;
        uint64_t bytes = 0;      // size of the file
        uint64_t stamp = 0;      // last use: larger = newer
    };

    /// Opens (creates) the folder, reads the headers of the files in it, deletes the files of another identity, the damaged ones and leftover temporary files.
    bool open(const std::string& dir, uint64_t cap_bytes, const std::string& identity, std::string& err) {
        namespace fs = std::filesystem;
        entries_.clear();
        dir_ = dir;
        cap_ = cap_bytes;
        identity_ = identity;
        id_hash_ = conv_hash64(identity.data(), identity.size());
        std::error_code ec;
        fs::create_directories(dir, ec);
        if (ec || !fs::is_directory(dir, ec)) { err = "cannot use the conversation cache folder " + dir; return false; }
        for (const auto& de : fs::directory_iterator(dir, ec)) {
            if (!de.is_regular_file(ec)) continue;
            const std::string name = de.path().filename().string();
            if (name.size() > 4 && name.substr(name.size() - 4) == ".tmp" && name.rfind("conv-", 0) == 0) { fs::remove(de.path(), ec); continue; }
            if (name.rfind("conv-", 0) != 0 || name.size() < 9 || name.substr(name.size() - 4) != ".inc") continue;   // never touch a file that is not ours
            Entry e;
            if (!read_header(de.path(), e, nullptr)) { fs::remove(de.path(), ec); ++dropped_; continue; }
            e.path = de.path();
            e.bytes = static_cast<uint64_t>(fs::file_size(de.path(), ec));
            e.stamp = static_cast<uint64_t>(fs::last_write_time(de.path(), ec).time_since_epoch().count());
            entries_.push_back(std::move(e));
        }
        std::sort(entries_.begin(), entries_.end(), [](const Entry& a, const Entry& b) { return a.stamp < b.stamp; });
        for (size_t i = 0; i < entries_.size(); ++i) entries_[i].stamp = ++clock_;
        evict_to(cap_);
        return true;
    }

    uint64_t total_bytes() const { uint64_t t = 0; for (const auto& e : entries_) t += e.bytes; return t; }
    size_t count() const { return entries_.size(); }
    size_t dropped() const { return dropped_; }
    uint64_t cap() const { return cap_; }

    struct SavePlan {
        bool ok = false;
        std::filesystem::path final_path;
        std::filesystem::path tmp_path;
        std::string identity;
        uint64_t id_hash = 0;
        uint64_t need = 0;
    };

    /// Phase 1 (caller-synchronized): check cap, make room for `need`, and return file paths for an unlocked write.
    SavePlan prepare_save(const std::vector<int32_t>& tokens, const std::vector<PicSpan>& pics, size_t payload_bytes, std::string& err) {
        namespace fs = std::filesystem;
        SavePlan plan;
        plan.need = header_bytes(tokens.size(), pics.size()) + payload_bytes;
        if (plan.need > cap_) { err = "the conversation (" + std::to_string(plan.need >> 20) + " MiB) is larger than the cache cap (" + std::to_string(cap_ >> 20) + " MiB)"; return plan; }
        const uint64_t key = conv_hash64(tokens.data(), tokens.size() * sizeof(int32_t), id_hash_);
        char name[64];
        std::snprintf(name, sizeof name, "conv-%016llx.inc", static_cast<unsigned long long>(key));
        plan.final_path = fs::path(dir_) / name;
        plan.tmp_path = fs::path(dir_) / (std::string(name) + ".tmp");
        plan.identity = identity_;
        plan.id_hash = id_hash_;
        make_room(plan.need, plan.final_path, tokens, pics);
        plan.ok = true;
        return plan;
    }

    /// Phase 2 (UNLOCKED): write header + payload via 4 MiB aligned O_DIRECT / F_NOCACHE (with DONTNEED fallback) and atomically rename.
    static bool write_planned_unlocked(const SavePlan& plan, const std::vector<int32_t>& tokens, const std::vector<PicSpan>& pics,
                                       const void* payload, size_t payload_bytes, std::string& err) {
        namespace fs = std::filesystem;
        if (!plan.ok) return false;
        std::vector<uint8_t> hdr;
        build_header_bytes(plan.identity, plan.id_hash, tokens, pics, payload, payload_bytes, hdr);
        std::error_code ec;
        if (!write_file_direct_or_buffered(plan.tmp_path, hdr.data(), hdr.size(), payload, payload_bytes)) {
            fs::remove(plan.tmp_path, ec);
            err = "write failed (disk full?)";
            return false;
        }
        fs::rename(plan.tmp_path, plan.final_path, ec);
        if (ec) { fs::remove(plan.tmp_path, ec); err = "cannot rename the cache file"; return false; }
        return true;
    }

    /// Phase 3 (caller-synchronized): register published file, supersede shorter turns of the same chat, and enforce cap.
    void commit_save(const SavePlan& plan, const std::vector<int32_t>& tokens, const std::vector<PicSpan>& pics) {
        namespace fs = std::filesystem;
        std::error_code ec;
        for (size_t i = 0; i < entries_.size(); ++i) if (entries_[i].path == plan.final_path) { entries_.erase(entries_.begin() + static_cast<long>(i)); break; }
        Entry e;
        e.path = plan.final_path; e.tokens = tokens; e.pics = pics;
        e.bytes = static_cast<uint64_t>(fs::file_size(plan.final_path, ec));
        if (ec) e.bytes = plan.need;
        e.stamp = ++clock_;
        written_ += e.bytes;
        entries_.push_back(std::move(e));
        for (size_t i = entries_.size() - 1; i-- > 0;) {
            const Entry& o = entries_[i];
            if (o.tokens.size() >= tokens.size() || !std::equal(o.tokens.begin(), o.tokens.end(), tokens.begin())) continue;
            const int n = static_cast<int>(o.tokens.size());
            if (!pics_match(o.pics, n, pics) || !pics_match(pics, n, o.pics)) continue;
            std::filesystem::remove(o.path, ec);
            entries_.erase(entries_.begin() + static_cast<long>(i));
            ++superseded_;
        }
        evict_to(cap_);
    }

    /// Writes one conversation. False (nothing written) when the file alone would not fit the cap. An older file with the same prefix is replaced.
    bool save(const std::vector<int32_t>& tokens, const std::vector<PicSpan>& pics, const void* payload, size_t payload_bytes, std::string& err) {
        SavePlan plan = prepare_save(tokens, pics, payload_bytes, err);
        if (!plan.ok || !write_planned_unlocked(plan, tokens, pics, payload, payload_bytes, err)) return false;
        commit_save(plan, tokens, pics);
        return true;
    }

    /// The longest stored conversation whose tokens are a prefix of `ids` (shorter than ids) and whose pictures match the request's. Returns its payload and prefix length.
    /// A file that fails its checks is removed and the next best is tried.
    /// Is a file for exactly this conversation (these tokens, these pictures) already stored? A hit counts as a use (the file is the newest).
    bool has(const std::vector<int32_t>& tokens, const std::vector<PicSpan>& pics) {
        for (Entry& e : entries_) {
            if (e.tokens != tokens || !pics_match(e.pics, static_cast<int>(tokens.size()), pics) || !pics_match(pics, static_cast<int>(tokens.size()), e.pics)) continue;
            e.stamp = ++clock_;
            return true;
        }
        return false;
    }

    /// Is this conversation already stored, as its own file or as a prefix of a longer file of the same chat (same pictures)? Then writing it would add nothing: a request that
    /// continues it is served by the longer file, which is the newest turn. A hit counts as a use of that file.
    bool covered(const std::vector<int32_t>& tokens, const std::vector<PicSpan>& pics) {
        const int n = static_cast<int>(tokens.size());
        for (Entry& e : entries_) {
            if (e.tokens.size() < tokens.size() || !std::equal(tokens.begin(), tokens.end(), e.tokens.begin())) continue;
            if (!pics_match(e.pics, n, pics) || !pics_match(pics, n, e.pics)) continue;
            e.stamp = ++clock_;
            return true;
        }
        return false;
    }

    /// `min_prefix`: only conversations longer than this are considered (the caller already has that much from memory).
    bool load_best(const std::vector<int32_t>& ids, const std::vector<PicSpan>& pics, std::vector<uint8_t>& payload, int& n_prefix, std::string& note, int min_prefix = 0) {
        namespace fs = std::filesystem;
        for (;;) {
            int best = -1;
            for (size_t i = 0; i < entries_.size(); ++i) {
                const Entry& e = entries_[i];
                const size_t n = e.tokens.size();
                if (n == 0 || n >= ids.size() || static_cast<int>(n) <= min_prefix) continue;
                if (best >= 0 && n <= entries_[static_cast<size_t>(best)].tokens.size()) continue;
                if (!std::equal(e.tokens.begin(), e.tokens.end(), ids.begin())) continue;
                if (!pics_match(e.pics, static_cast<int>(n), pics)) continue;
                best = static_cast<int>(i);
            }
            if (best < 0) return false;
            Entry& e = entries_[static_cast<size_t>(best)];
            Entry chk;
            std::vector<uint8_t> pl;
            if (!read_header(e.path, chk, &pl)) {
                note = "dropped a damaged conversation file " + e.path.filename().string();
                std::error_code ec; fs::remove(e.path, ec); entries_.erase(entries_.begin() + best); ++dropped_;
                continue;
            }
            payload = std::move(pl);
            n_prefix = static_cast<int>(e.tokens.size());
            e.stamp = ++clock_;
            std::error_code ec;
            fs::last_write_time(e.path, fs::file_time_type::clock::now(), ec);   // the next start sees it as recently used
            return true;
        }
    }

private:
    static constexpr char kMagic[8] = {'I', 'N', 'K', 'C', 'O', 'N', 'V', '1'};
    static constexpr size_t kDirectAlign = 4096;
    static constexpr size_t kDirectBufBytes = 4u << 20;
    static constexpr size_t kDirectMinBytes = 64u << 10;

    uint64_t header_bytes(size_t n_tok, size_t n_pic) const {
        return 8 + 4 + 8 + 4 + identity_.size() + 4 + n_tok * 4 + 4 + n_pic * (4 + 4 + 32) + 8 + 8;
    }
    static void set_nocache(FILE* f, std::vector<char>& iobuf) {
#if defined(__APPLE__) && defined(F_NOCACHE)
        const int fd = ::fileno(f);
        if (fd >= 0) (void)::fcntl(fd, F_NOCACHE, 1);
        constexpr size_t kIoBufBytes = 64u << 10;
        iobuf.resize(kIoBufBytes);
        (void)std::setvbuf(f, iobuf.data(), _IOFBF, iobuf.size());
#else
        (void)f; (void)iobuf;
#endif
    }
    static void drop_cache(FILE* f, bool flush_written) {
#if defined(__linux__) && defined(POSIX_FADV_DONTNEED)
        if (std::fflush(f) != 0) return;
        const int fd = ::fileno(f);
        if (fd < 0) return;
        if (flush_written) (void)::fdatasync(fd);
        (void)::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
#else
        (void)f; (void)flush_written;
#endif
    }
    static bool get(FILE* f, void* p, size_t n) { return std::fread(p, 1, n, f) == n; }

    static void append_bytes(std::vector<uint8_t>& dst, const void* p, size_t n) {
        if (n == 0) return;
        const auto* b = static_cast<const uint8_t*>(p);
        dst.insert(dst.end(), b, b + n);
    }

    static void build_header_bytes(const std::string& identity, uint64_t id_hash,
                                   const std::vector<int32_t>& tokens, const std::vector<PicSpan>& pics,
                                   const void* payload, size_t payload_bytes, std::vector<uint8_t>& out) {
        out.clear();
        out.reserve(8 + 4 + 8 + 4 + identity.size() + 4 + tokens.size() * 4 + 4 + pics.size() * 40 + 16);
        const uint32_t ver = 1, idlen = static_cast<uint32_t>(identity.size()), nt = static_cast<uint32_t>(tokens.size()), np = static_cast<uint32_t>(pics.size());
        const uint64_t plen = payload_bytes, phash = conv_hash64(payload, payload_bytes, id_hash);
        append_bytes(out, kMagic, 8); append_bytes(out, &ver, 4); append_bytes(out, &id_hash, 8);
        append_bytes(out, &idlen, 4); append_bytes(out, identity.data(), identity.size());
        append_bytes(out, &nt, 4); append_bytes(out, tokens.data(), tokens.size() * 4); append_bytes(out, &np, 4);
        for (const PicSpan& s : pics) {
            const int32_t a = s.start, b = s.rows;
            append_bytes(out, &a, 4); append_bytes(out, &b, 4); append_bytes(out, s.digest.data(), 32);
        }
        append_bytes(out, &plen, 8); append_bytes(out, &phash, 8);
    }

    static bool write_file_direct_or_buffered(const std::filesystem::path& path, const void* hdr, size_t hdr_n,
                                              const void* payload, size_t payload_n) {
#if defined(__linux__) && defined(O_DIRECT)
        const size_t total = hdr_n + payload_n;
        if (total >= kDirectMinBytes) {
            const int fd = ::open(path.string().c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
            if (fd < 0) return false;
            auto write_all_fd = [&](const uint8_t* p, size_t n) -> bool {
                size_t done = 0;
                while (done < n) {
                    const ssize_t w = ::write(fd, p + done, n - done);
                    if (w < 0) { if (errno == EINTR) continue; return false; }
                    if (w == 0) return false;
                    done += static_cast<size_t>(w);
                }
                return true;
            };
            void* raw = nullptr;
            const int fl = ::fcntl(fd, F_GETFL, 0);
            bool direct = (fl >= 0 && ::posix_memalign(&raw, kDirectAlign, kDirectBufBytes) == 0 && raw != nullptr &&
                           ::fcntl(fd, F_SETFL, fl | O_DIRECT) == 0);
            if (direct) {
                auto* buf = static_cast<uint8_t*>(raw);
                size_t used = 0;
                bool ok = true;
                auto feed = [&](const uint8_t* src, size_t n) {
                    size_t off = 0;
                    while (ok && off < n) {
                        const size_t cp = std::min(kDirectBufBytes - used, n - off);
                        std::memcpy(buf + used, src + off, cp);
                        used += cp; off += cp;
                        if (used == kDirectBufBytes) {
                            if (!write_all_fd(buf, kDirectBufBytes)) {
                                if (errno == EINVAL && ::fcntl(fd, F_SETFL, fl & ~O_DIRECT) == 0) {
                                    direct = false;
                                    ok = write_all_fd(buf, kDirectBufBytes);
                                } else {
                                    ok = false;
                                }
                            }
                            used = 0;
                        }
                    }
                };
                feed(static_cast<const uint8_t*>(hdr), hdr_n);
                if (payload_n > 0) feed(static_cast<const uint8_t*>(payload), payload_n);
                if (ok && used > 0) {
                    const size_t aligned = used & ~(kDirectAlign - 1);
                    if (aligned > 0) {
                        if (!write_all_fd(buf, aligned)) {
                            if (direct && errno == EINVAL && ::fcntl(fd, F_SETFL, fl & ~O_DIRECT) == 0) {
                                direct = false;
                                ok = write_all_fd(buf, aligned);
                            } else {
                                ok = false;
                            }
                        }
                    }
                    const size_t tail = used - aligned;
                    if (ok && tail > 0) {
                        if (direct) ok = (::fcntl(fd, F_SETFL, fl & ~O_DIRECT) == 0);
                        ok = ok && write_all_fd(buf + aligned, tail);
                    }
                }
                std::free(raw);
#if defined(POSIX_FADV_DONTNEED)
                if (ok) {
                    (void)::fdatasync(fd);
                    (void)::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
                }
#endif
                ok = (::close(fd) == 0) && ok;
                return ok;
            }
            if (raw) std::free(raw);
            bool ok = write_all_fd(static_cast<const uint8_t*>(hdr), hdr_n) &&
                      (payload_n == 0 || write_all_fd(static_cast<const uint8_t*>(payload), payload_n));
#if defined(POSIX_FADV_DONTNEED)
            if (ok) {
                (void)::fdatasync(fd);
                (void)::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
            }
#endif
            ok = (::close(fd) == 0) && ok;
            return ok;
        }
#endif
        std::vector<char> iobuf;
        FILE* f = std::fopen(path.string().c_str(), "wb");
        if (!f) return false;
        set_nocache(f, iobuf);
        bool ok = (hdr_n == 0 || std::fwrite(hdr, 1, hdr_n, f) == hdr_n) &&
                  (payload_n == 0 || std::fwrite(payload, 1, payload_n, f) == payload_n);
        if (ok) drop_cache(f, true);
        return (std::fclose(f) == 0) && ok;
    }

    static bool read_payload_direct_or_buffered(const std::filesystem::path& p, uint64_t hdr_off,
                                                FILE* fallback_f, uint8_t* dst, size_t plen) {
        if (plen == 0) return true;
#if defined(__linux__) && defined(O_DIRECT)
        if (plen >= kDirectMinBytes) {
            const int fd = ::open(p.string().c_str(), O_RDONLY | O_CLOEXEC | O_DIRECT);
            if (fd >= 0) {
                const int n_thr = (plen >= (16u << 20)) ? 4 : 1;
                std::atomic<bool> all_ok{true};
                auto worker = [&](int tid) {
                    const uint64_t seg_beg = hdr_off + (uint64_t(plen) * uint64_t(tid)) / uint64_t(n_thr);
                    const uint64_t seg_end = hdr_off + (uint64_t(plen) * uint64_t(tid + 1)) / uint64_t(n_thr);
                    if (seg_beg >= seg_end) return;
                    void* raw = nullptr;
                    if (::posix_memalign(&raw, kDirectAlign, kDirectBufBytes) != 0 || raw == nullptr) {
                        all_ok.store(false, std::memory_order_relaxed);
                        return;
                    }
                    auto* buf = static_cast<uint8_t*>(raw);
                    uint64_t cur = seg_beg & ~static_cast<uint64_t>(kDirectAlign - 1);
                    size_t copied = static_cast<size_t>(seg_beg - hdr_off);
                    const size_t target_end = static_cast<size_t>(seg_end - hdr_off);
                    while (cur < seg_end && all_ok.load(std::memory_order_relaxed)) {
                        const uint64_t rem = seg_end - cur;
                        const size_t want = std::min<size_t>(kDirectBufBytes, ((static_cast<size_t>(rem) + kDirectAlign - 1) & ~(kDirectAlign - 1)));
                        const ssize_t r = ::pread(fd, buf, want, static_cast<off_t>(cur));
                        if (r < 0) { if (errno == EINTR) continue; all_ok.store(false, std::memory_order_relaxed); break; }
                        if (r == 0) { all_ok.store(false, std::memory_order_relaxed); break; }
                        const uint64_t r_end = cur + static_cast<uint64_t>(r);
                        const uint64_t take_beg = std::max(cur, seg_beg);
                        const uint64_t take_end = std::min(r_end, seg_end);
                        if (take_end > take_beg) {
                            const size_t n = static_cast<size_t>(take_end - take_beg);
                            std::memcpy(dst + copied, buf + static_cast<size_t>(take_beg - cur), n);
                            copied += n;
                        }
                        cur = r_end;
                    }
                    std::free(raw);
                    if (copied != target_end) all_ok.store(false, std::memory_order_relaxed);
                };
                if (n_thr == 1) {
                    worker(0);
                } else {
                    std::vector<std::thread> ts;
                    ts.reserve(static_cast<size_t>(n_thr - 1));
                    for (int t = 1; t < n_thr; ++t) ts.emplace_back(worker, t);
                    worker(0);
                    for (auto& th : ts) th.join();
                }
                ::close(fd);
                if (all_ok.load(std::memory_order_relaxed)) return true;
            }
        }
#endif
        const bool ok = get(fallback_f, dst, plen);
#if defined(__linux__) && defined(POSIX_FADV_DONTNEED)
        if (ok && plen >= kDirectMinBytes) {
            (void)::posix_fadvise(::fileno(fallback_f), static_cast<off_t>(hdr_off), static_cast<off_t>(plen), POSIX_FADV_DONTNEED);
        }
#endif
        return ok;
    }

    /// Reads and checks one file: identity, structure, and with `payload` also the length and hash of the payload. False = refuse (foreign identity counts).
    bool read_header(const std::filesystem::path& p, Entry& e, std::vector<uint8_t>* payload) const {
        std::vector<char> iobuf;   // outlives `closer` (destroyed after fclose)
        FILE* f = std::fopen(p.string().c_str(), "rb");
        if (!f) return false;
        if (payload != nullptr) set_nocache(f, iobuf);
        struct Close {
            FILE* f;
            bool drop;
            ~Close() {
                if (drop) drop_cache(f, false);
                std::fclose(f);
            }
        } closer{f, payload != nullptr};
        char magic[8];
        uint32_t ver = 0, idlen = 0, nt = 0, np = 0;
        uint64_t idh = 0, plen = 0, phash = 0;
        if (!get(f, magic, 8) || std::memcmp(magic, kMagic, 8) != 0 || !get(f, &ver, 4) || ver != 1 || !get(f, &idh, 8) || idh != id_hash_ || !get(f, &idlen, 4) || idlen != identity_.size()) return false;
        std::string idb(idlen, '\0');
        if (idlen && !get(f, &idb[0], idlen)) return false;
        if (idb != identity_) return false;
        if (!get(f, &nt, 4) || nt == 0 || nt > (1u << 26)) return false;
        e.tokens.assign(nt, 0);
        if (!get(f, e.tokens.data(), static_cast<size_t>(nt) * 4) || !get(f, &np, 4) || np > 4096) return false;
        e.pics.assign(np, PicSpan{});
        for (uint32_t i = 0; i < np; ++i) {
            int32_t a = 0, b = 0;
            if (!get(f, &a, 4) || !get(f, &b, 4) || !get(f, e.pics[i].digest.data(), 32)) return false;
            e.pics[i].start = a; e.pics[i].rows = b;
        }
        if (!get(f, &plen, 8) || !get(f, &phash, 8)) return false;
        std::error_code ec;
        const uint64_t fsz = static_cast<uint64_t>(std::filesystem::file_size(p, ec));
        const uint64_t hdr = header_bytes(nt, np);
        if (ec || fsz != hdr + plen) return false;                         // cut short or padded
        if (payload) {
            payload->resize(static_cast<size_t>(plen));
            if (plen && !read_payload_direct_or_buffered(p, hdr, f, payload->data(), static_cast<size_t>(plen))) return false;
            if (conv_hash64(payload->data(), payload->size(), id_hash_) != phash) return false;
        }
        return true;
    }

    /// Frees room for a file of "need" bytes: the file of the same key is replaced (not counted), then files this conversation supersedes (their tokens are a strict prefix of it,
    /// same pictures: the chat's earlier turns), then the least recently used.
    void make_room(uint64_t need, const std::filesystem::path& final_path, const std::vector<int32_t>& tokens, const std::vector<PicSpan>& pics) {
        std::error_code ec;
        auto total_without = [&]() { uint64_t t = 0; for (const auto& e : entries_) if (e.path != final_path) t += e.bytes; return t; };
        while (total_without() + need > cap_) {
            size_t victim = entries_.size();
            for (size_t i = 0; i < entries_.size(); ++i) {
                const Entry& e = entries_[i];
                if (e.path == final_path || e.tokens.size() >= tokens.size()) continue;
                if (!std::equal(e.tokens.begin(), e.tokens.end(), tokens.begin())) continue;
                const int n = static_cast<int>(e.tokens.size());
                if (pics_match(e.pics, n, pics) && pics_match(pics, n, e.pics)) { victim = i; break; }
            }
            if (victim == entries_.size()) {
                for (size_t i = 0; i < entries_.size(); ++i)
                    if (entries_[i].path != final_path && (victim == entries_.size() || entries_[i].stamp < entries_[victim].stamp)) victim = i;
            }
            if (victim == entries_.size()) break;
            std::filesystem::remove(entries_[victim].path, ec);
            entries_.erase(entries_.begin() + static_cast<long>(victim));
            ++evicted_;
        }
    }

    void evict_to(uint64_t cap) {
        std::error_code ec;
        while (!entries_.empty() && total_bytes() > cap) {
            size_t oldest = 0;
            for (size_t i = 1; i < entries_.size(); ++i) if (entries_[i].stamp < entries_[oldest].stamp) oldest = i;
            std::filesystem::remove(entries_[oldest].path, ec);
            entries_.erase(entries_.begin() + static_cast<long>(oldest));
            ++evicted_;
        }
    }

public:
    size_t evicted() const { return evicted_; }
    /// Files removed because a longer turn of the same chat was written.
    size_t superseded() const { return superseded_; }
    /// Bytes written by save() since the object was made (the serve loop's shutdown pass stops after one cap's worth).
    uint64_t written_bytes() const { return written_; }

private:
    std::string dir_, identity_;
    uint64_t cap_ = 0, id_hash_ = 0, clock_ = 0, written_ = 0;
    size_t superseded_ = 0;
    size_t dropped_ = 0, evicted_ = 0;
    std::vector<Entry> entries_;
};

}  // namespace ink2
