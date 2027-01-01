#pragma once
// include/strata/core/conversation_spill.hpp - the SSD tier of the conversation cache (phase P2 of the admission design,
// RESULTS-ENG-1116.md): where a parked conversation is written when RAM refuses it, and how much may go there.
//
// Ownership: every engine process writes into a folder of its own, `<root>/<pid>-<16 hex nonce>`, and holds a lock on
// `<that folder>/.lock` for its whole life (POSIX flock on an open file; Windows: the file opened with no sharing).  At start a
// process removes the folders under `<root>` whose lock nobody holds - and nothing else: only folders named exactly that way,
// never a link, never a file of the root, never another process's live folder.  Two engines on one data folder therefore
// never delete or overwrite each other's files (#6034 wiped every .conv file of a shared folder at start), and a crashed
// engine's files go at the next start.  The files themselves are session files (conversation_file.hpp: a temporary name,
// then a rename; bounded reads), so an entry exists only once it is complete.
//
// Budget: min(32 GiB, 25% of the free space), never below the free-space floor; a write reserves its estimate first and
// the reservation counts until the write ends (temporary files included).
//
// Sharing (--conversation-spill-peer): the replicas of one model on one host each keep their own folder and read the
// others' as well.  A peer folder is opened without its lock, nothing in it is written, evicted or deleted, and its
// entries are listed read-only beside this process's own, so a conversation one replica parked is restored by any of
// them.  A peer's serial carries the folder's number in its high bits, so two folders never collide on a serial.

#include "strata/core/conversation_cache.hpp"
#include "strata/core/conversation_file.hpp"

#include <algorithm>
#include <chrono>
#include <atomic>
#include <condition_variable>
#include <cstring>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <new>
#include <optional>
#include <thread>
#include <unordered_map>
#include <utility>
#include <cstdio>
#include <filesystem>
#include <random>
#include <string>
#include <system_error>
#include <vector>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <process.h>
#else
#include <fcntl.h>
#include <sys/file.h>
#include <unistd.h>
#if defined(__linux__)
#include <sys/resource.h>
#include <sys/syscall.h>
#endif
#endif

namespace strata::core {

/// The SSD tier's size: min(32 GiB, 25% of `free_bytes`), and never more than what keeps `floor_bytes` free.
inline uint64_t spill_default_budget(uint64_t free_bytes, uint64_t floor_bytes) {
    if (free_bytes <= floor_bytes) return 0;
    uint64_t b = free_bytes / 4;
    if (b > (uint64_t(32) << 30)) b = uint64_t(32) << 30;
    if (b > free_bytes - floor_bytes) b = free_bytes - floor_bytes;
    return b;
}

/// The smallest SSD tier worth opening: under it the tier stays off ("the disk is full").
inline constexpr uint64_t kSpillMinCap = uint64_t(64) << 20;

/// The SSD tier's cap at start from `free_bytes`: `--conversation-spill-mib` (`flag_mib` > 0) or the default, above the floor.
inline uint64_t spill_start_cap(uint64_t free_bytes, int64_t flag_mib, uint64_t floor_bytes) {
    if (flag_mib > 0)
        return std::min<uint64_t>((uint64_t) flag_mib << 20, free_bytes > floor_bytes ? free_bytes - floor_bytes : 0);
    return spill_default_budget(free_bytes, floor_bytes);
}

/// What the tier holds and has promised: `used` (written entries) + `reserved` (writes in flight) never pass `cap`.
struct SpillBudget {
    uint64_t cap = 0, used = 0, reserved = 0;
    bool reserve(uint64_t n) {
        if (n > cap || used + reserved > cap - n) return false;
        reserved += n;
        return true;
    }
    /// A write ended: its reservation goes; `written` bytes stay (0 when it failed).  A file larger than its reservation is
    /// the caller's to remove when used would pass the cap (fits_after).
    void finish(uint64_t reserved_n, uint64_t written) {
        reserved -= reserved_n < reserved ? reserved_n : reserved;
        used += written;
    }
    bool over() const { return used + reserved > cap; }
    void drop(uint64_t n) { used -= n < used ? n : used; }
};

namespace spill_detail {
inline bool is_namespace_name(const std::string& n) {
    const size_t dash = n.find('-');
    if (dash == std::string::npos || dash == 0 || n.size() != dash + 17) return false;
    for (size_t i = 0; i < dash; ++i) if (n[i] < '0' || n[i] > '9') return false;
    for (size_t i = dash + 1; i < n.size(); ++i)
        if (!((n[i] >= '0' && n[i] <= '9') || (n[i] >= 'a' && n[i] <= 'f'))) return false;
    return true;
}
/// `fp-<16 hex>`: the stable folder of one model fingerprint (--conversation-spill-persist)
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
#if defined(_WIN32)
using LockHandle = HANDLE;
inline LockHandle no_lock() { return INVALID_HANDLE_VALUE; }
inline LockHandle try_lock(const std::filesystem::path& p) {
    return CreateFileW(p.wstring().c_str(), GENERIC_READ | GENERIC_WRITE, 0, nullptr, OPEN_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
}
inline void unlock(LockHandle h) { if (h != INVALID_HANDLE_VALUE) CloseHandle(h); }
inline unsigned long own_pid() { return (unsigned long) _getpid(); }
#else
using LockHandle = int;
inline LockHandle no_lock() { return -1; }
inline LockHandle try_lock(const std::filesystem::path& p) {
    const int fd = ::open(p.c_str(), O_RDWR | O_CREAT | O_CLOEXEC | O_NOFOLLOW, 0600);
    if (fd < 0) return -1;
    if (::flock(fd, LOCK_EX | LOCK_NB) != 0) { ::close(fd); return -1; }
    return fd;
}
inline void unlock(LockHandle fd) { if (fd >= 0) ::close(fd); }
inline unsigned long own_pid() { return (unsigned long) ::getpid(); }
#endif
/// The calling thread gives way (the SSD tier's background writer, P2 step 2c): on Linux nice +10 and the lowest best-effort I/O
/// level (not the idle class, which a steady stream of expert reads could starve - and a starved writer would hold the serve loop
/// at its next push); on Windows a below-normal thread priority; elsewhere nothing.  Best effort: a refusal changes nothing.
inline void lower_thread_priority() {
#if defined(_WIN32)
    (void) SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
#elif defined(__linux__)
    const long tid = ::syscall(SYS_gettid);
    (void) ::setpriority(PRIO_PROCESS, (id_t) tid, 10);
    constexpr int kWhoProcess = 1, kClassBestEffort = 2, kLowest = 7, kClassShift = 13;
    (void) ::syscall(SYS_ioprio_set, kWhoProcess, (int) tid, (kClassBestEffort << kClassShift) | kLowest);
#endif
}
}  // namespace spill_detail

/// Whether a conversation is worth writing to the SSD tier: reading it back (and writing it first) must cost less than reading its
/// prompt again.  A parked image has a fixed-size running state (about 236 MB on Qwen3.8-Flash-Next) whatever its length, so a short
/// conversation is cheaper to re-read than to round-trip through the disk, and a long one is not (l620, RTX PRO 5000: a 51-token
/// conversation re-read in about 220 ms against 120 ms written + 220 ms read back; an 8K one 1.6 s against about 0.5 s).  The speeds
/// are this engine's own, measured as it runs (moving averages; defaults until the first measurement: 2 tokens per ms - a mid-range
/// card's prompt speed - and 1 GB/s each way).  The prompt speed is learned only from passes of at least kMinTokens fresh tokens, so
/// a request's fixed costs do not make re-reading look slow.
struct SpillCost {
    static constexpr int64_t kMinTokens = 512;
    static constexpr double kAlpha = 0.3, kMargin = 1.25;
    double reread_tokens_per_ms = 2.0;
    double write_bytes_per_ms = 1.0e6, read_bytes_per_ms = 1.0e6;
    static void blend(double& avg, double sample) {
        if (sample > 0.0 && sample < 1e300) avg = avg * (1.0 - kAlpha) + sample * kAlpha;
    }
    void saw_prompt(int64_t tokens, double ms) { if (tokens >= kMinTokens && ms > 0.0) blend(reread_tokens_per_ms, (double) tokens / ms); }
    void saw_write(uint64_t bytes, double ms) { if (bytes > 0 && ms > 0.0) blend(write_bytes_per_ms, (double) bytes / ms); }
    void saw_read(uint64_t bytes, double ms) { if (bytes > 0 && ms > 0.0) blend(read_bytes_per_ms, (double) bytes / ms); }
    double reread_ms(int64_t tokens) const { return tokens > 0 ? (double) tokens / reread_tokens_per_ms : 0.0; }
    double round_trip_ms(uint64_t bytes) const { return (double) bytes / write_bytes_per_ms + (double) bytes / read_bytes_per_ms; }
    double threshold_ms(uint64_t bytes) const { return kMargin * round_trip_ms(bytes); }
    bool worth(int64_t tokens, uint64_t bytes) const { return reread_ms(tokens) > threshold_ms(bytes); }
};

/// This process's spill folder.  open() makes `<root>`, cleans the dead folders and takes its own; the destructor gives the
/// lock back and removes its own folder (an orderly end; after a crash the next start's clean_dead does it).
class SpillNamespace {
public:
    SpillNamespace() = default;
    SpillNamespace(const SpillNamespace&) = delete;
    SpillNamespace& operator=(const SpillNamespace&) = delete;
    ~SpillNamespace() { close(); }

    /// `persist_fp`: the model fingerprint whose stable folder `<root>/fp-<hex>` is taken instead of a per-process one (it and its
    /// files outlive the process).  The folders of other fingerprints nobody holds are removed; when the stable folder is held by a
    /// live engine, this one falls back to its own per-process folder (persistent() false).
    bool open(const std::filesystem::path& root, std::string& error, size_t* cleaned = nullptr,
              const uint64_t* persist_fp = nullptr) {
        close();
        std::error_code ec;
        std::filesystem::create_directories(root, ec);
        if (ec || !std::filesystem::is_directory(root, ec) || std::filesystem::is_symlink(root, ec)) {
            error = "spill folder " + root.string() + " cannot be used" + (ec ? ": " + ec.message() : std::string());
            return false;
        }
        const std::string keep = persist_fp ? spill_detail::persist_name(*persist_fp) : std::string();
        const size_t n = clean_dead(root, persist_fp != nullptr, keep);
        if (cleaned) *cleaned = n;
        if (persist_fp) {
            const std::filesystem::path pdir = root / keep;
            std::error_code e3;
            if (!std::filesystem::is_symlink(pdir, e3) && (std::filesystem::is_directory(pdir, e3) || std::filesystem::create_directory(pdir, e3))) {
                const spill_detail::LockHandle h = spill_detail::try_lock(pdir / ".lock");
                if (h != spill_detail::no_lock()) {
                    lock_ = h;
                    root_ = root;
                    dir_ = pdir;
                    persistent_ = true;
                    return true;
                }
            }
        }
        std::random_device rd;
        char name[64];
        std::snprintf(name, sizeof name, "%lu-%08x%08x", spill_detail::own_pid(), (unsigned) rd(), (unsigned) rd());
        const std::filesystem::path dir = root / name;
        if (!std::filesystem::create_directory(dir, ec) || ec) {
            error = "spill folder " + dir.string() + " cannot be made" + (ec ? ": " + ec.message() : std::string());
            return false;
        }
        lock_ = spill_detail::try_lock(dir / ".lock");
        if (lock_ == spill_detail::no_lock()) {
            std::filesystem::remove_all(dir, ec);
            error = "spill folder " + dir.string() + ": its lock cannot be taken";
            return false;
        }
        root_ = root;
        dir_ = dir;
        return true;
    }
    /// Opens the stable folder of `persist_fp` under `root` for READING only: its owner keeps writing it, so no lock is taken,
    /// no folder is made and nothing is cleaned.  This is how the other replicas' tiers are read (--conversation-spill-peer).
    bool open_readonly(const std::filesystem::path& root, std::string& error, const uint64_t* persist_fp) {
        close();
        if (!persist_fp) { error = "a shared spill folder needs the model's fingerprint"; return false; }
        std::error_code ec;
        const std::filesystem::path pdir = root / spill_detail::persist_name(*persist_fp);
        if (std::filesystem::is_symlink(pdir, ec) || !std::filesystem::is_directory(pdir, ec)) {
            error = "spill folder " + pdir.string() + " is not there";
            return false;
        }
        root_ = root;
        dir_ = pdir;
        persistent_ = true;
        readonly_ = true;
        return true;
    }
    void close() {
        if (dir_.empty()) return;
        spill_detail::unlock(lock_);
        lock_ = spill_detail::no_lock();
        if (!persistent_) {
            std::error_code ec;
            std::filesystem::remove_all(dir_, ec);
        }
        persistent_ = false;
        readonly_ = false;
        dir_.clear();
    }
    bool persistent() const { return persistent_; }
    bool readonly() const { return readonly_; }
    bool is_open() const { return !dir_.empty(); }
    const std::filesystem::path& dir() const { return dir_; }
    /// the file of parked conversation `serial` (a session file; written to a temporary name first by session_file_write)
    std::filesystem::path file_for(uint64_t serial) const {
        return dir_ / ("conv-" + std::to_string(serial) + ".session");
    }

    /// Removes the folders under `root` that are named like a namespace, are real folders (not links) and whose lock can be
    /// taken - no process holds them.  Returns how many went.  Everything else under `root` is left alone.
    /// With `persist`, the unheld `fp-<hex>` folders other than `keep` go too (another model's spilled conversations).
    static size_t clean_dead(const std::filesystem::path& root, bool persist = false, const std::string& keep = {}) {
        size_t n = 0;
        std::error_code ec;
        for (std::filesystem::directory_iterator it(root, ec), end; !ec && it != end; it.increment(ec)) {
            const std::filesystem::path p = it->path();
            std::error_code e2;
            if (it->is_symlink(e2) || !it->is_directory(e2) || !(spill_detail::is_namespace_name(p.filename().string()) ||
                (persist && spill_detail::is_persist_name(p.filename().string()) && p.filename().string() != keep))) continue;
            const spill_detail::LockHandle h = spill_detail::try_lock(p / ".lock");
            if (h == spill_detail::no_lock()) continue;   // a live engine holds it (or it cannot be checked): kept
            spill_detail::unlock(h);
            std::filesystem::remove_all(p, e2);
            if (!e2) ++n;
        }
        return n;
    }

private:
    std::filesystem::path root_, dir_;
    spill_detail::LockHandle lock_ = spill_detail::no_lock();
    bool persistent_ = false;
    bool readonly_ = false;   // a peer's folder: opened to be read, never locked, cleaned or removed
};

/// The SSD tier's entries: parked conversations written as session files into this process's namespace, oldest first.
/// What stays in RAM per entry is only what matching needs: the token ids and picture keys of its live state and of each
/// checkpoint (no running state, no K/V).  put() deletes the oldest entries when the budget needs the room, and never
/// leaves a partial file behind; take() reads an entry back under the caller's read limits and removes it either way (a
/// file that does not read back is not tried again).
/// Thread-safe (P2 step 2c: a background writer puts while the serve loop matches and takes): the entry list and the budget are
/// under one lock, a file is written and read outside it, and an entry is reached by its serial (an index can shift when the
/// writer drops the oldest).  An entry is listed only once its file is complete.
class ConversationSpill {
public:
    struct Entry {
        uint64_t serial = 0;
        std::filesystem::path file;
        uint64_t bytes = 0;
        bool cvec = false;
#ifdef STRATA_WITH_LOOP
        uint64_t loop_key = 0;
#endif
        uint64_t used = 0;                               // last use (written, matched-and-read): the least recently used goes first
#if defined(STRATA_Q4_LITE)
        uint32_t leaving = 0;                            // the writes in flight that replace it: it goes once one has committed
#endif
        bool peer = false;                               // parked by another replica: read-only here (never evicted, never deleted)
        ConversationCheckpoint live;                     // ids and images only
        std::vector<ConversationCheckpoint> checkpoints;   // ids and images only
    };

    /// `persist`: the tier lives in the stable folder of persist->model and keeps its entries across restarts: those of the files
    /// whose identity is `*persist` (model and config) are adopted (`*adopted` counts them, oldest use first), any other file of
    /// that folder is deleted.  The folders of other fingerprints go.  Reads leave the entries in place; a per-process folder
    /// (persist null, or the stable one held by another engine) behaves as before.
    /// `size` (persistent only): the cap from the on-disk bytes (session and index files) of the entries adopted from this
    /// tier's own folder (validated, before any peer is listed).  Those files already lower the disk's free space, so a cap
    /// taken from free space alone would shrink at every restart and drop valid entries.  A result under kSpillMinCap removes
    /// nothing and leaves the tier off (cap 0).  Without `size`, `cap` stands.  What exceeds the cap goes, oldest first.
    bool open(const std::filesystem::path& root, uint64_t cap, std::string& error, size_t* cleaned = nullptr,
              const SessionFileIdentity* persist = nullptr, size_t* adopted = nullptr,
              const std::vector<std::filesystem::path>& peers = {}, const std::function<uint64_t(uint64_t)>& size = {}) {
        std::lock_guard<std::mutex> lk(mu_);
        entries_.clear();
        peers_.clear();
        budget_ = SpillBudget{cap, 0, 0};
        tick_ = 0;
        next_serial_ = 1;
#if defined(STRATA_Q4_LITE)
        guarded_ = 0;
#endif
        if (adopted) *adopted = 0;
        const bool ok = ns_.open(root, error, cleaned, persist ? &persist->model : nullptr);
        if (ok && ns_.persistent()) {
            const size_t n = adopt_locked(*persist, ns_.dir(), false, 0, size ? &size : nullptr);
            if (adopted) *adopted = n;
        }
        if (ok && persist) {   // the other replicas' folders: read-only, listed beside our own entries
            peer_id_ = *persist;
            for (const auto& p : peers) peers_.push_back(Peer{p, nullptr});
            for (size_t k = 0; k < peers_.size(); ++k) {
                std::string why;
                auto pn = std::make_unique<SpillNamespace>();
                if (!pn->open_readonly(peers_[k].path, why, &persist->model)) {
                    std::fprintf(stderr, "strata serve: conversation cache: the shared spill folder %s is not read yet (%s)\n",
                                 peers_[k].path.string().c_str(), why.c_str());
                    continue;
                }
                peers_[k].ns = std::move(pn);
                adopt_locked(*persist, peers_[k].ns->dir(), true, peer_prefix(k));
            }
        }
        last_peer_scan_ = std::chrono::steady_clock::now();
        return ok;
    }
    bool persistent() const { std::lock_guard<std::mutex> lk(mu_); return ns_.persistent(); }
    bool enabled() const { std::lock_guard<std::mutex> lk(mu_); return enabled_locked(); }
    size_t size() const { std::lock_guard<std::mutex> lk(mu_); return entries_.size(); }
    /// how many other replicas' folders are being read
    size_t peer_folders() const {
        std::lock_guard<std::mutex> lk(mu_);
        size_t n = 0;
        for (const auto& p : peers_) if (p.ns) ++n;
        return n;
    }
    uint64_t bytes() const { std::lock_guard<std::mutex> lk(mu_); return budget_.used; }
    SpillBudget budget() const { std::lock_guard<std::mutex> lk(mu_); return budget_; }
    Entry entry(size_t i) const { std::lock_guard<std::mutex> lk(mu_); return entries_.at(i); }
    /// the entry `serial` (a copy), if it is still listed
    std::optional<Entry> find(uint64_t serial) const {
        std::lock_guard<std::mutex> lk(mu_);
        const size_t i = index_locked(serial);
        return i == SIZE_MAX ? std::nullopt : std::optional<Entry>(entries_[i]);
    }
#if defined(STRATA_Q4_LITE)
    bool holds(uint64_t serial) const { std::lock_guard<std::mutex> lk(mu_); return index_locked(serial) != SIZE_MAX; }
#endif
    std::filesystem::path dir() const { std::lock_guard<std::mutex> lk(mu_); return ns_.dir(); }

    /// Writes `image` as an entry (its serial in `*serial_out`).  False (with `error`) when the tier is off, the image is larger
    /// than the whole tier, or the write failed; nothing of this call is then left on the disk.  The file is written outside the
    /// lock, under a budget reserved for it.
#if defined(STRATA_Q4_LITE)
    /// what matching an image takes
    struct States {
        const std::vector<int32_t>& ids;
        const std::vector<ConversationImageKey>& imgs;
        const std::vector<ConversationCheckpoint>& checkpoints;
        bool cvec;
        uint64_t loop_key;   // (0 without STRATA_WITH_LOOP)
    };
    static States states(const SavedConversation& s) {
#ifdef STRATA_WITH_LOOP
        return {s.live.ids, s.live.imgs, s.checkpoints, s.cvec, s.loop_key};
#else
        return {s.live.ids, s.live.imgs, s.checkpoints, s.cvec, 0};
#endif
    }
    /// Whether put() would now take an image of `bytes`; evicts nothing.
    bool can_put(const States& image, uint64_t bytes, std::string& error,
                 const SessionWriteOptions& write_opts = {}, uint64_t keep = 0) const {
        std::lock_guard<std::mutex> lk(mu_);
        std::vector<char> go;
        uint64_t beside = 0;
        return plan_locked(image, bytes + kFileTables, go, error, write_opts, nullptr, keep, &beside);
    }
    /// tests: answers the tier's own question how much of its disk is free (false: that cannot be read)
    std::function<bool(uint64_t& available)> tier_disk_probe;

    bool put(const SavedConversation& image, const SessionFileIdentity& id, std::string& error,
             uint64_t* serial_out = nullptr, const SessionWriteOptions& write_opts = {},
             SessionError* kind = nullptr, uint64_t keep = 0) {
        const uint64_t need = (uint64_t) image.bytes() + kFileTables;
        return put_with(image, need, [&](const std::string& path, size_t& written, std::string& e,
                                         const SessionWriteOptions& o, SessionStatus* st) {
            return session_file_write(path, image, id, written, e, o, st);
        }, id, error, serial_out, write_opts, kind, keep);
    }

    /// Q4-73 (#8357 / #12412 / #9521): stream an entry directly from VRAM / pinned KV pool (`kv`) without making
    /// a full host-RAM copy of the K/V (`meta.kv` must be empty). File bytes are identical to `put()`.
    bool put_sources(const SavedConversation& meta, const std::vector<SessionKvSource>& kv, const SessionFileIdentity& id,
                     std::string& error, uint64_t* serial_out = nullptr, const SessionWriteOptions& write_opts = {},
                     SessionError* kind = nullptr, uint64_t keep = 0) {
        if (kind) *kind = SessionError::none;
        if (!meta.kv.empty()) { error = "put_sources: the K/V comes from the sources, not from meta"; return false; }
        uint64_t need = (uint64_t) meta.bytes() + kFileTables;
        for (const auto& s : kv)
            for (const size_t n : s.sizes) need += (uint64_t) n + 64;
        return put_with(meta, need, [&](const std::string& path, size_t& written, std::string& e,
                                        const SessionWriteOptions& o, SessionStatus* st) {
            return session_file_write(path, meta, kv, id, written, e, o, st);
        }, id, error, serial_out, write_opts, kind, keep);
    }

    /// Protect entry `serial` from eviction / supersession while a restore is making room to read it back (0 clears).
    void guard(uint64_t serial) { std::lock_guard<std::mutex> lk(mu_); guarded_ = serial; }

private:
    template <class WriteFn>
    bool put_with(const SavedConversation& image, uint64_t need, WriteFn&& write_fn,
                  const SessionFileIdentity& id, std::string& error,
                  uint64_t* serial_out, const SessionWriteOptions& write_opts,
                  SessionError* kind, uint64_t keep) {
        if (kind) *kind = SessionError::none;
        const States st_img = states(image);
        uint64_t beside = 0;
        uint64_t serial = 0;
        std::filesystem::path f;
        Pending pending{*this};   // (before the lock: it takes the lock itself when it ends)
        {
            std::lock_guard<std::mutex> lk(mu_);
            std::vector<char> go;
            if (!plan_locked(st_img, need, go, error, write_opts, kind, keep, &beside)) return false;
            f = ns_.file_for(next_serial_);
            pending.file = f;
            pending.marked.reserve(go.size());
            for (size_t i = go.size(); i-- > 0;) {
                if (go[i] == kReplaced) { ++entries_[i].leaving; pending.marked.push_back(entries_[i].serial); }
                else if (go[i] == kEvicted) drop_locked(i);
            }
            budget_.reserved += need;   // (not reserve(): what is leaving may pass the cap)
            pending.reserved = need;
            serial = next_serial_++;
        }
        size_t written = 0;
        SessionWriteOptions o = write_opts;
        if (o.min_free_bytes) o.min_free_bytes += beside;
        SessionStatus st;
        if (!write_fn(f.string(), written, error, o, &st)) {
            if (kind) *kind = st.error;
            return false;
        }
        Entry e;
#ifdef STRATA_WITH_LOOP
        e.serial = serial; e.file = f; e.bytes = written; e.cvec = image.cvec; e.loop_key = image.loop_key;
#else
        e.serial = serial; e.file = f; e.bytes = written; e.cvec = image.cvec;
#endif
        e.live = stub(image.live);
        for (const auto& c : image.checkpoints) e.checkpoints.push_back(stub(c));
        std::lock_guard<std::mutex> lk(mu_);
        if (ns_.persistent() && !meta_write(f, e, id)) {
            error = "the entry's index file could not be written";
            if (kind) *kind = SessionError::io;
            return false;
        }
        entries_.reserve(entries_.size() + 1);   // (nothing throws from here until it is listed)
        budget_.finish(need, written);
        e.used = ++tick_;
        entries_.push_back(std::move(e));
        pending.listed = true;
        // the same conversation grown: an entry whose tokens are a prefix of this one's is served by this one in full
        for (size_t i = entries_.size() - 1; i-- > 0;)   // (all but the new one, the last)
            if ((keep == 0 || entries_[i].serial != keep) &&
                (guarded_ == 0 || entries_[i].serial != guarded_) &&
                superseded_by(entries_[i], st_img)) drop_locked(i);
        while (budget_.used + budget_.reserved > budget_.cap + leaving_locked()) {   // (a file larger than its estimate)
            const size_t victim = lru_locked({}, keep);
            if (victim == SIZE_MAX || victim + 1 == entries_.size()) break;   // (never the new one)
            drop_locked(victim);
        }
        if (serial_out) *serial_out = serial;
        return true;
    }

public:
#else
    bool put(const SavedConversation& image, const SessionFileIdentity& id, std::string& error,
             uint64_t* serial_out = nullptr, const SessionWriteOptions& write_opts = {}) {
        const uint64_t need = (uint64_t) image.bytes() + (uint64_t(1) << 20);   // the payload and the file's own tables
        uint64_t serial = 0;
        std::filesystem::path f;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (!enabled_locked()) { error = "the SSD tier is off"; return false; }
            if (need > budget_.cap) { error = "larger than the whole SSD tier"; return false; }
            while (!budget_.reserve(need)) {
                size_t victim = SIZE_MAX;   // an entry this one extends goes first (it would go anyway), then the least recently used
                for (size_t i = 0; i < entries_.size() && victim == SIZE_MAX; ++i)
                    if (superseded_by(entries_[i], image)) victim = i;
                if (victim == SIZE_MAX) victim = lru_locked();
                if (victim == SIZE_MAX) { error = "no room in the SSD tier"; return false; }
                drop_locked(victim);
            }
            serial = next_serial_++;
            f = ns_.file_for(serial);
        }
        size_t written = 0;
        const bool ok = session_file_write(f.string(), image, id, written, error, write_opts);
        if (!ok) {
            std::error_code ec;
            std::filesystem::remove(f, ec);
        }
        Entry e;
        if (ok) {
#ifdef STRATA_WITH_LOOP
            e.serial = serial; e.file = f; e.bytes = written; e.cvec = image.cvec; e.loop_key = image.loop_key;
#else
            e.serial = serial; e.file = f; e.bytes = written; e.cvec = image.cvec;
#endif
            e.live = stub(image.live);
            for (const auto& c : image.checkpoints) e.checkpoints.push_back(stub(c));
        }
        std::lock_guard<std::mutex> lk(mu_);
        budget_.finish(need, ok ? written : 0);
        if (ok && ns_.persistent() && !meta_write(f, e, id)) {
            std::error_code ec;
            std::filesystem::remove(f, ec);
            budget_.drop(written);
            error = "the entry's index file could not be written";
            return false;
        }
        if (!ok) return false;
        e.used = ++tick_;
        // the same conversation grown: an entry whose tokens are a prefix of this one's is served by this one in full
        for (size_t i = entries_.size(); i-- > 0;)
            if (superseded_by(entries_[i], image)) drop_locked(i);
        entries_.push_back(std::move(e));
        while (budget_.over() && entries_.size() > 1) {   // (a file larger than its estimate)
            const size_t victim = lru_locked();
            if (victim == SIZE_MAX) break;
            drop_locked(victim);
        }
        if (serial_out) *serial_out = serial;
        return true;
    }
#endif

    /// The entry and the prefix it gives `prompt`, by the RAM cache's rule (ConversationCache::best): its live state or a
    /// checkpoint, same pictures, same steering; ties prefer the newest.  Reach it by `serial` (find / take_serial).
    template <class Token>
#ifdef STRATA_WITH_LOOP
    ConversationCache::Match best(const std::vector<Token>& prompt, const std::vector<ConversationImageKey>& images,
                                  bool cvec, uint64_t loop_key = 0) {
#else
    ConversationCache::Match best(const std::vector<Token>& prompt, const std::vector<ConversationImageKey>& images, bool cvec) {
#endif
        std::lock_guard<std::mutex> lk(mu_);
        ConversationCache::Match m = best_locked(prompt, images, cvec
#ifdef STRATA_WITH_LOOP
                                                 , loop_key
#endif
                                                 );
        if (m.tokens == 0 && !peers_.empty() && peers_stale_locked()) {
            refresh_peers_locked();   // (a replica may have parked a conversation since the last look)
            m = best_locked(prompt, images, cvec
#ifdef STRATA_WITH_LOOP
                            , loop_key
#endif
                            );
        }
        return m;
    }

    /// Reads entry `serial` back into `out` (bounded by `limits`, the identity checked) and removes the entry on success
    /// (unless persistent or peer). False: `out` is unchanged. Both persistent and default temporary tiers keep an entry
    /// that was refused only for RAM (`*ram_short`: limits.admit said no, or an allocation failed): the file stays intact
    /// and reads back once RAM allows (Q4-73 / #8357).
    bool take_serial(uint64_t serial, const SessionFileIdentity& id, const SessionReadLimits& limits, SavedConversation& out,
                     std::string& error, bool* ram_short = nullptr) {
        if (ram_short) *ram_short = false;
        std::filesystem::path f;
        bool peer = false, keep_after_ok = false;
        {
            std::lock_guard<std::mutex> lk(mu_);
            const size_t i = index_locked(serial);
            if (i == SIZE_MAX) { error = "no such SSD entry"; return false; }
            f = entries_[i].file;
            peer = entries_[i].peer;
            keep_after_ok = peer || ns_.persistent();
            entries_[i].used = ++tick_;
            if (!peer && ns_.persistent()) {   // kept: a restart finds it again; the next spill that extends it replaces it
                std::error_code ec;
                std::filesystem::last_write_time(meta_path(f), std::filesystem::file_time_type::clock::now(), ec);
            }
        }
        SavedConversation image;
        size_t read = 0;
        SessionStatus st;
        bool ok = false;
        try {
            ok = session_file_read(f.string(), id, image, read, error, limits, &st);
        } catch (const std::bad_alloc&) {
            st.error = SessionError::memory;
            error = "not enough RAM to read it";
        }
        const bool short_of_ram = !ok && st.error == SessionError::memory;
        if (ram_short) *ram_short = short_of_ram;
        if (ok) {
            if (!keep_after_ok) {
                std::lock_guard<std::mutex> lk(mu_);
                const size_t i = index_locked(serial);
                if (i != SIZE_MAX) drop_locked(i);
            }
            out = std::move(image);
        } else if (!short_of_ram) {
            std::lock_guard<std::mutex> lk(mu_);
            const size_t i = index_locked(serial);
            if (i != SIZE_MAX) {
                if (entries_[i].peer) entries_.erase(entries_.begin() + (std::ptrdiff_t) i);   // (another replica's file stays)
                else drop_locked(i);   // (a file that does not read back is not tried again; one refused for RAM is)
            }
        }
        return ok;
    }
    bool take(size_t i, const SessionFileIdentity& id, const SessionReadLimits& limits, SavedConversation& out, std::string& error) {
        uint64_t serial = 0;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (i >= entries_.size()) { error = "no such SSD entry"; return false; }
            serial = entries_[i].serial;
        }
        return take_serial(serial, id, limits, out, error);
    }

    void drop(size_t i) { std::lock_guard<std::mutex> lk(mu_); drop_locked(i); }
    /// Drops entry `serial` and its file; false when it was not listed.
    bool drop_serial(uint64_t serial) {
        std::lock_guard<std::mutex> lk(mu_);
        const size_t i = index_locked(serial);
        if (i == SIZE_MAX) return false;
        drop_locked(i);
        return true;
    }
    /// A snapshot of the same conversation is being parked, grown past these tokens: deletes the entries (file and index file)
    /// whose live tokens are a prefix of `image_live` (same steering and pictures) - they would never be read again.  Returns the
    /// token counts of the deleted entries.
#ifdef STRATA_WITH_LOOP
    std::vector<size_t> drop_superseded(const std::vector<int32_t>& ids, const std::vector<ConversationImageKey>& imgs,
                                        bool cvec, uint64_t loop_key = 0, const std::vector<ConversationCheckpoint>& checks = {},
                                        uint64_t keep_serial = 0) {
#else
    std::vector<size_t> drop_superseded(const std::vector<int32_t>& ids, const std::vector<ConversationImageKey>& imgs, bool cvec,
                                        const std::vector<ConversationCheckpoint>& checks = {}, uint64_t keep_serial = 0) {
#endif
        std::lock_guard<std::mutex> lk(mu_);
        if (entries_.empty()) return {};
        std::vector<size_t> out;
        for (size_t i = entries_.size(); i-- > 0;)
#if defined(STRATA_Q4_LITE)
            if ((keep_serial != 0 && entries_[i].serial == keep_serial) ||
                (guarded_ != 0 && entries_[i].serial == guarded_)) continue;
#else
            if (keep_serial != 0 && entries_[i].serial == keep_serial) continue;
#endif
            else
#ifdef STRATA_WITH_LOOP
            if (!(ns_.persistent() && same_live(entries_[i], ids, imgs, cvec, loop_key)) &&
                superseded_by(entries_[i], ids, imgs, cvec, loop_key, checks)) { out.push_back(entries_[i].live.ids.size()); drop_locked(i); }
#else
            if (!(ns_.persistent() && same_live(entries_[i], ids, imgs, cvec)) &&
                superseded_by(entries_[i], ids, imgs, cvec, checks)) { out.push_back(entries_[i].live.ids.size()); drop_locked(i); }
#endif
        return out;
    }
    /// Drops every entry and keeps the tier open (#879: after non-finite logits no parked conversation is kept).  Returns how many.
    size_t clear() {
        std::lock_guard<std::mutex> lk(mu_);
        const size_t n = entries_.size();
        while (!entries_.empty()) drop_locked(entries_.size() - 1);
        return n;
    }
    /// Read-only, before a start: the on-disk bytes (session and index files) of the valid entries in the stable folder of
    /// `persist` under `root`, as open() would adopt them.  Nothing is removed or created but the folder's lock file; 0 when
    /// the folder is missing or another engine holds it (its files are not this tier's).
    static uint64_t retained_bytes(const std::filesystem::path& root, const SessionFileIdentity& persist) {
        namespace fs = std::filesystem;
        const fs::path dir = root / spill_detail::persist_name(persist.model);
        std::error_code ec;
        if (fs::is_symlink(dir, ec) || !fs::is_directory(dir, ec)) return 0;
        const spill_detail::LockHandle h = spill_detail::try_lock(dir / ".lock");
        if (h == spill_detail::no_lock()) return 0;
        ConversationSpill probe;
        uint64_t b = 0;
        {
            std::lock_guard<std::mutex> lk(probe.mu_);
            probe.adopt_locked(persist, dir, true);   // the peer listing: validated the same way, nothing removed
            b = probe.disk_bytes_locked(true);
            probe.entries_.clear();
        }
        spill_detail::unlock(h);
        return b;
    }
    void close() {
        std::lock_guard<std::mutex> lk(mu_);
#if defined(STRATA_Q4_LITE)
        guarded_ = 0;
#endif
        if (!ns_.persistent()) while (!entries_.empty()) drop_locked(entries_.size() - 1);   // (a stable folder keeps its entries)
        entries_.clear();
        peers_.clear();
        ns_.close();
    }

private:
    uint64_t disk_bytes_locked(bool peers = false) const {   // the session and index files of the own (or peer) entries
        uint64_t b = 0;
        for (const auto& e : entries_) {
            if (e.peer != peers) continue;
            std::error_code ec;
            const uint64_t meta = std::filesystem::file_size(std::filesystem::path(e.file).replace_extension(".meta"), ec);
            b += e.bytes + (ec ? 0 : meta);
        }
        return b;
    }
    bool enabled_locked() const { return ns_.is_open() && budget_.cap > 0; }
    size_t index_locked(uint64_t serial) const {
        for (size_t i = 0; i < entries_.size(); ++i)
            if (entries_[i].serial == serial) return i;
        return SIZE_MAX;
    }
    bool persistent_now() const { std::lock_guard<std::mutex> lk(mu_); return ns_.persistent(); }
    /// `conv-<serial>.session` / `.meta`: the serial in a file name (false for anything else)
    static bool serial_of(const std::filesystem::path& p, uint64_t& out) {
        const std::string n = p.stem().string();
        if (n.size() < 6 || n.compare(0, 5, "conv-") != 0) return false;
        out = 0;
        for (size_t i = 5; i < n.size(); ++i) { if (n[i] < '0' || n[i] > '9') return false; out = out * 10 + (uint64_t)(n[i] - '0'); }
        return true;
    }
    /// a peer folder's serials live above ours: folder k's serial s is `((k + 1) << 32) | s`
    static uint64_t peer_prefix(size_t k) { return (uint64_t)(k + 1) << 32; }
    bool peers_stale_locked() const {
        return std::chrono::steady_clock::now() - last_peer_scan_ >= std::chrono::milliseconds(2000);
    }
    /// Re-reads the peer folders (mu_ held, at most every two seconds on a miss): a folder that appeared is opened, the entries
    /// another replica parked since the last look are listed, and the ones whose file went are forgotten.  Nothing in a peer's
    /// folder is written, evicted or deleted.
    void refresh_peers_locked() {
        last_peer_scan_ = std::chrono::steady_clock::now();
        for (size_t k = 0; k < peers_.size(); ++k) {
            if (!peers_[k].ns) {
                std::string why;
                auto pn = std::make_unique<SpillNamespace>();
                if (!pn->open_readonly(peers_[k].path, why, &peer_id_.model)) continue;
                peers_[k].ns = std::move(pn);
            }
            const std::filesystem::path dir = peers_[k].ns->dir();
            const uint64_t prefix = peer_prefix(k);
            std::error_code ec;
            std::vector<uint64_t> there;
            for (std::filesystem::directory_iterator it(dir, ec), end; !ec && it != end; it.increment(ec)) {
                if (it->path().extension() != ".meta") continue;
                uint64_t serial = 0;
                if (serial_of(it->path(), serial)) there.push_back(prefix | serial);
            }
            for (size_t i = entries_.size(); i-- > 0;) {   // (the other replica evicted them)
                if (!entries_[i].peer || (entries_[i].serial >> 32) != (uint64_t)(k + 1)) continue;
                if (std::find(there.begin(), there.end(), entries_[i].serial) == there.end())
                    entries_.erase(entries_.begin() + (std::ptrdiff_t) i);
            }
            adopt_locked(peer_id_, dir, true, prefix);   // (lists what is new; a listed serial is skipped)
        }
    }
    template <class Token>
#ifdef STRATA_WITH_LOOP
    ConversationCache::Match best_locked(const std::vector<Token>& prompt, const std::vector<ConversationImageKey>& images,
                                         bool cvec, uint64_t loop_key = 0) const {
#else
    ConversationCache::Match best_locked(const std::vector<Token>& prompt, const std::vector<ConversationImageKey>& images,
                                         bool cvec) const {
#endif
        ConversationCache::Match m;
        for (size_t i = entries_.size(); i-- > 0;) {
            const Entry& e = entries_[i];
#ifdef STRATA_WITH_LOOP
            if (e.cvec != cvec || e.loop_key != loop_key) continue;
#else
            if (e.cvec != cvec) continue;
#endif
            auto consider = [&](const ConversationCheckpoint& c, bool live) {
                const int64_t n = conversation_prefix(c, prompt, images);
                if (n > m.tokens) m = {i, n, live, e.serial};
            };
            consider(e.live, true);
            for (const auto& c : e.checkpoints) consider(c, false);
        }
        return m;
    }
    static std::filesystem::path meta_path(std::filesystem::path f) { return f.replace_extension(".meta"); }
    /// the least recently used entry this process wrote (SIZE_MAX: none - a peer's entries are never evicted here)
#if defined(STRATA_Q4_LITE)
    size_t lru_locked(const std::vector<char>& go = {}, uint64_t keep = 0) const {
        size_t b = SIZE_MAX;
        for (size_t i = 0; i < entries_.size(); ++i) {
            const Entry& e = entries_[i];
            if (e.peer || e.leaving || (keep != 0 && e.serial == keep) ||
                (guarded_ != 0 && e.serial == guarded_) || (!go.empty() && go[i])) continue;
            if (b == SIZE_MAX || e.used < entries_[b].used) b = i;
        }
        return b;
    }
#else
    size_t lru_locked() const {
        size_t b = SIZE_MAX;
        for (size_t i = 0; i < entries_.size(); ++i) {
            if (entries_[i].peer) continue;
            if (b == SIZE_MAX || entries_[i].used < entries_[b].used) b = i;
        }
        return b;
    }
#endif
    /// `e` holds the exact same live snapshot (same length, tokens, pictures, steering, and loop key): not extended (#11200).
    static bool same_live(const Entry& e, const std::vector<int32_t>& ids,
                          const std::vector<ConversationImageKey>& imgs, bool cvec
#ifdef STRATA_WITH_LOOP
                          , uint64_t loop_key
#endif
                          ) {
        return e.cvec == cvec
#ifdef STRATA_WITH_LOOP
               && e.loop_key == loop_key
#endif
               && e.live.ids == ids && e.live.imgs == imgs;
    }
#if defined(STRATA_Q4_LITE)
    /// put()'s promises while its file is written: whichever way it ends without the entry listed, an exception too, the file and
    /// its reservation go.  Its marks on the entries it replaces go in every case.
    struct Pending {
        ConversationSpill& tier;
        std::filesystem::path file{};
        uint64_t reserved = 0;
        std::vector<uint64_t> marked{};
        bool listed = false;
        ~Pending() {
            const bool undo = reserved != 0 && !listed;
            if (undo) {
                std::error_code ec;
                std::filesystem::remove(file, ec);
                std::filesystem::remove(meta_path(file), ec);
            }
            std::lock_guard<std::mutex> lk(tier.mu_);
            if (undo) tier.budget_.finish(reserved, 0);
            for (const uint64_t serial : marked) {
                const size_t i = tier.index_locked(serial);
                if (i != SIZE_MAX) --tier.entries_[i].leaving;
            }
        }
    };
    uint64_t leaving_locked() const {
        uint64_t n = 0;
        for (const auto& e : entries_) if (e.leaving) n += e.bytes;
        return n;
    }
    static constexpr uint64_t kFileTables = uint64_t(1) << 20;
    enum : char { kStays = 0, kEvicted, kReplaced };
    std::optional<uint64_t> disk_free() const {
        uint64_t n = 0;
        if (tier_disk_probe) return tier_disk_probe(n) ? std::optional<uint64_t>(n) : std::nullopt;
        std::error_code ec;
        const auto s = std::filesystem::space(ns_.dir(), ec);
        return ec ? std::nullopt : std::optional<uint64_t>(s.available);
    }
    /// Combined #11822 (disk-min preflight + keep) and #11823 (keep replaced entries until commit unless disk needs their room).
    bool plan_locked(const States& image, uint64_t need, std::vector<char>& go, std::string& error,
                     const SessionWriteOptions& write_opts = {}, SessionError* kind = nullptr,
                     uint64_t keep = 0, uint64_t* beside_out = nullptr) const {
        if (!enabled_locked()) { error = "the SSD tier is off"; return false; }
        if (need > budget_.cap) { error = "larger than the whole SSD tier"; return false; }
        go.assign(entries_.size(), kStays);
        uint64_t replaced = 0, freed = 0;
        for (size_t i = 0; i < entries_.size(); ++i) {
            if (entries_[i].peer) continue;
            if ((keep == 0 || entries_[i].serial != keep) &&
                (guarded_ == 0 || entries_[i].serial != guarded_) &&
                superseded_by(entries_[i], image)) go[i] = kReplaced;
            if (go[i] == kReplaced || entries_[i].leaving) replaced += entries_[i].bytes;
        }
        while (budget_.used - replaced - freed + budget_.reserved > budget_.cap - need) {
            const size_t victim = lru_locked(go, keep);
            if (victim == SIZE_MAX) { error = "no room in the SSD tier"; return false; }
            go[victim] = kEvicted;
            freed += entries_[victim].bytes;
        }
        const uint64_t beside = index_bytes(image) + budget_.reserved;
        if (beside_out) *beside_out = beside;
        const uint64_t want = need + beside;
        if (write_opts.min_free_bytes) {
            SessionError why = SessionError::none;
            uint64_t avail = 0;
            while (!session_space_ok(ns_.file_for(next_serial_).string(), want, write_opts, error, &why, &avail, freed)) {
                size_t victim = SIZE_MAX;
                if (why == SessionError::storage) {
                    // Try evicting non-replaced LRU entries first; then convert replaced entries to evicted if disk needs them.
                    victim = lru_locked(go, keep);
                    if (victim == SIZE_MAX) {
                        for (size_t i = 0; i < go.size(); ++i) {
                            if (go[i] == kReplaced && !entries_[i].leaving) { victim = i; break; }
                        }
                    }
                }
                if (victim == SIZE_MAX) {
                    auto mib = [](uint64_t n) { return std::to_string(n >> 20) + " MiB"; };
                    if (why == SessionError::storage)
                        error = "not enough disk space (" + mib(want) + " with the writes in flight plus a reserve of " + mib(write_opts.min_free_bytes) +
                                " needed, " + mib(avail) + " free and " + mib(freed) + " in entries that could go)";
                    if (kind) *kind = why;
                    return false;
                }
                go[victim] = kEvicted;
                freed += entries_[victim].bytes;
            }
            return true;
        }
        // No min_free_bytes floor: still check whether replaced entries must go before the write so the disk can hold it.
        const std::optional<uint64_t> have = disk_free();
        uint64_t first = 0;
        for (size_t i = 0; i < go.size(); ++i) if (go[i] == kReplaced && !entries_[i].leaving) first += entries_[i].bytes;
        if (!have || *have + freed + first < want) return true;
        for (size_t i = 0; i < go.size() && *have + freed < want; ++i)
            if (go[i] == kReplaced && !entries_[i].leaving) {
                go[i] = kEvicted;
                freed += entries_[i].bytes;
            }
        return true;
    }
    static uint64_t index_bytes(const States& image) {
        auto one = [](const auto& ids, const auto& imgs) { return 16 + ids.size() * sizeof(int32_t) + imgs.size() * 16; };
        uint64_t n = 64 + one(image.ids, image.imgs);
        for (const auto& c : image.checkpoints) n += one(c.ids, c.imgs);
        return n;
    }
    static bool superseded_by(const Entry& e, const States& image) {
#ifdef STRATA_WITH_LOOP
        return superseded_by(e, image.ids, image.imgs, image.cvec, image.loop_key, image.checkpoints);
#else
        return superseded_by(e, image.ids, image.imgs, image.cvec, image.checkpoints);
#endif
    }
#endif
    /// `e` is a prefix (equal or shorter) of `ids`, same steering and pictures: the newer snapshot serves every resume `e` could
    static bool superseded_by(const Entry& e, const std::vector<int32_t>& ids,
                              const std::vector<ConversationImageKey>& imgs, bool cvec,
#ifdef STRATA_WITH_LOOP
                              uint64_t loop_key,
#endif
                              const std::vector<ConversationCheckpoint>& checks) {
        const size_t n = e.live.ids.size();
#ifdef STRATA_WITH_LOOP
        if (n != 0 && e.cvec == cvec && e.loop_key == loop_key &&
            conversation_rewritten_tail_held(e, ids, imgs, checks))
            return true;   // the same conversation, its tail re-rendered by the client
        if (n == 0 || e.cvec != cvec || e.loop_key != loop_key || n > ids.size() ||
#else
        if (n != 0 && e.cvec == cvec && conversation_rewritten_tail_held(e, ids, imgs, checks))
            return true;   // the same conversation, its tail re-rendered by the client
        if (n == 0 || e.cvec != cvec || n > ids.size() ||
#endif
            !std::equal(e.live.ids.begin(), e.live.ids.end(), ids.begin())) return false;
        for (const auto& k : e.live.imgs) {   // its pictures are the first ones of the image's
            bool found = false;
            for (const auto& m : imgs) if (m == k) { found = true; break; }
            if (!found) return false;
        }
        size_t within = 0;
        for (const auto& m : imgs) if (m.start < (int64_t) n) ++within;
        return within == e.live.imgs.size();
    }
    static bool superseded_by(const Entry& e, const SavedConversation& image) {
#ifdef STRATA_WITH_LOOP
        return superseded_by(e, image.live.ids, image.live.imgs, image.cvec, image.loop_key, image.checkpoints);
#else
        return superseded_by(e, image.live.ids, image.live.imgs, image.cvec, image.checkpoints);
#endif
    }
    // The index file beside a persistent entry (`conv-N.meta`): what matching needs, so a restart adopts the entry without reading
    // its session file.  Written after the session file is complete, by a temporary name and a rename.
    template <class T> static void put_pod(std::string& b, const T& v) { b.append((const char*) &v, sizeof v); }
    static void put_ckpt(std::string& b, const ConversationCheckpoint& c) {
        put_pod(b, (uint64_t) c.ids.size());
        b.append((const char*) c.ids.data(), c.ids.size() * sizeof(int32_t));
        put_pod(b, (uint64_t) c.imgs.size());
        for (const auto& k : c.imgs) { put_pod(b, k.start); put_pod(b, k.hash); }
    }
    static bool meta_write(const std::filesystem::path& f, const Entry& e, const SessionFileIdentity& id) {
#ifdef STRATA_WITH_LOOP
        std::string b = e.loop_key != 0 ? "SPM2" : "SPM1";
#else
        std::string b = "SPM1";
#endif
        put_pod(b, id.model); put_pod(b, id.config);
#ifdef STRATA_WITH_LOOP
        put_pod(b, (uint8_t) e.cvec);
        if (e.loop_key != 0) put_pod(b, e.loop_key);
        put_pod(b, e.bytes);
#else
        put_pod(b, (uint8_t) e.cvec); put_pod(b, e.bytes);
#endif
        put_ckpt(b, e.live);
        put_pod(b, (uint64_t) e.checkpoints.size());
        for (const auto& c : e.checkpoints) put_ckpt(b, c);
        const std::filesystem::path m = meta_path(f);
        std::filesystem::path t = m;
        t += ".tmp";
        {
            std::FILE* fp = std::fopen(t.string().c_str(), "wb");
            if (!fp) return false;
            const bool ok = std::fwrite(b.data(), 1, b.size(), fp) == b.size();
            if (std::fclose(fp) != 0 || !ok) { std::error_code ec; std::filesystem::remove(t, ec); return false; }
        }
        std::error_code ec;
        std::filesystem::rename(t, m, ec);
        if (ec) { std::filesystem::remove(t, ec); return false; }
        return true;
    }
    struct Rd {
        const std::string& b; size_t at = 0; bool bad = false;
        template <class T> T pod() { T v{}; if (bad || at + sizeof v > b.size()) { bad = true; return v; } std::memcpy(&v, b.data() + at, sizeof v); at += sizeof v; return v; }
    };
    static bool get_ckpt(Rd& r, ConversationCheckpoint& c, uint64_t file_bytes) {
        const uint64_t n = r.pod<uint64_t>();
        if (r.bad || n > file_bytes || r.at + n * sizeof(int32_t) > r.b.size()) return false;
        c.ids.resize((size_t) n);
        std::memcpy(c.ids.data(), r.b.data() + r.at, (size_t) n * sizeof(int32_t));
        r.at += (size_t) n * sizeof(int32_t);
        const uint64_t m = r.pod<uint64_t>();
        if (r.bad || m > r.b.size()) return false;
        for (uint64_t i = 0; i < m; ++i) { ConversationImageKey k; k.start = r.pod<int64_t>(); k.hash = r.pod<uint64_t>(); c.imgs.push_back(k); }
        return !r.bad;
    }
    /// Lists the entries a previous run left in the stable folder (mu_ held): a session file whose index file reads back, whose size
    /// is the one written and whose identity is `id` is adopted, oldest use (the index file's time) first; everything else in the
    /// folder - another identity, a half-written or orphaned file - is deleted.
    /// Lists the entries `dir` holds (mu_ held): a session file whose index file reads back, whose size is the one written and
    /// whose identity is `id` is adopted, oldest use (the index file's time) first.  `peer`: another replica's folder - nothing
    /// is deleted there, and each serial is prefixed with the folder's number so two folders may hold the same serial.
    size_t adopt_locked(const SessionFileIdentity& id, const std::filesystem::path& dir, bool peer = false, uint64_t prefix = 0,
                        const std::function<uint64_t(uint64_t)>* size = nullptr) {
        namespace fs = std::filesystem;
        struct Found { Entry e; fs::file_time_type t; };
        std::vector<Found> found;
        std::error_code ec;
        std::vector<fs::path> all;
        for (fs::directory_iterator it(dir, ec), end; !ec && it != end; it.increment(ec)) all.push_back(it->path());
        std::vector<uint64_t> seen;
        for (const auto& p : all) {
            if (p.extension() != ".meta") continue;
            uint64_t serial = 0;
            std::error_code e2;
            const fs::path sess = fs::path(p).replace_extension(".session");
            bool good = serial_of(p, serial) && fs::is_regular_file(sess, e2) && fs::is_regular_file(p, e2);
            Found f;
            if (good) {
                std::string b;
                if (std::FILE* fp = std::fopen(p.string().c_str(), "rb")) {
                    char buf[65536];
                    size_t n;
                    while ((n = std::fread(buf, 1, sizeof buf, fp)) > 0) { b.append(buf, n); if (b.size() > (size_t(1) << 28)) break; }
                    std::fclose(fp);
                } else good = false;
                Rd r{b};
#ifdef STRATA_WITH_LOOP
                const bool is_v2 = b.size() >= 4 && b.compare(0, 4, "SPM2") == 0;
                good = good && (is_v2 || (b.size() >= 4 && b.compare(0, 4, "SPM1") == 0));
#else
                good = good && b.compare(0, 4, "SPM1") == 0;
#endif
                if (good) {
                    r.at = 4;
                    const uint64_t model = r.pod<uint64_t>(), config = r.pod<uint64_t>();
                    f.e.cvec = r.pod<uint8_t>() != 0;
#ifdef STRATA_WITH_LOOP
                    f.e.loop_key = is_v2 ? r.pod<uint64_t>() : 0;
#endif
                    f.e.bytes = r.pod<uint64_t>();
                    good = !r.bad && model == id.model && config == id.config && fs::file_size(sess, e2) == f.e.bytes && !e2 &&
                           get_ckpt(r, f.e.live, f.e.bytes);
                    const uint64_t nc = good ? r.pod<uint64_t>() : 0;
                    for (uint64_t i = 0; good && i < nc; ++i) { ConversationCheckpoint c; good = get_ckpt(r, c, f.e.bytes); if (good) f.e.checkpoints.push_back(std::move(c)); }
                    good = good && !r.bad;
                }
                if (good) { f.e.serial = serial; f.e.file = sess; f.t = fs::last_write_time(p, e2); good = !e2; }
            }
            if (good) { seen.push_back(serial); found.push_back(std::move(f)); }
            else if (!peer) { fs::remove(p, e2); fs::remove(sess, e2); }
        }
        if (!peer) {
            for (const auto& p : all) {   // whatever is not an adopted entry's file (a .session without index, a leftover temporary)
                if (p.filename() == ".lock") continue;
                uint64_t serial = 0;
                const bool listed = (p.extension() == ".meta" || p.extension() == ".session") && serial_of(p, serial) &&
                                    std::find(seen.begin(), seen.end(), serial) != seen.end();
                if (!listed) { std::error_code e2; fs::remove_all(p, e2); }
            }
        }
        std::sort(found.begin(), found.end(), [](const Found& a, const Found& b) { return a.t != b.t ? a.t < b.t : a.e.serial < b.e.serial; });
        for (auto& f : found) {
            f.e.serial = prefix | f.e.serial;
            if (peer && index_locked(f.e.serial) != SIZE_MAX) continue;   // (listed by an earlier look)
            f.e.peer = peer;
            f.e.used = ++tick_;
            if (!peer) {
                if (f.e.serial >= next_serial_) next_serial_ = f.e.serial + 1;
                budget_.used += f.e.bytes;
            }
            entries_.push_back(std::move(f.e));
        }
        if (size && !peer) {   // (this folder's own adopted entries only)
            budget_.cap = (*size)(disk_bytes_locked());
            if (budget_.cap < kSpillMinCap) { budget_.cap = 0; return entries_.size(); }   // under the minimum: nothing removed
        }
        while (budget_.over() && entries_.size() > 1) {   // (the cap is now smaller than what was kept)
            const size_t victim = lru_locked();
            if (victim == SIZE_MAX) break;
            drop_locked(victim);
        }
        return entries_.size();
    }
    void drop_locked(size_t i) {
        if (entries_.at(i).peer) {   // another replica's file: only forgotten here, never deleted
            entries_.erase(entries_.begin() + (std::ptrdiff_t) i);
            return;
        }
        std::error_code ec;
        std::filesystem::remove(meta_path(entries_.at(i).file), ec);
        std::filesystem::remove(entries_.at(i).file, ec);
        budget_.drop(entries_[i].bytes);
        entries_.erase(entries_.begin() + (std::ptrdiff_t) i);
    }
    static ConversationCheckpoint stub(const ConversationCheckpoint& c) {
        ConversationCheckpoint s;
        s.ids = c.ids;
        s.imgs = c.imgs;
        return s;
    }
    mutable std::mutex mu_;
    SpillNamespace ns_;
    /// another replica's SSD tier folder (read-only) and where it lives
    struct Peer { std::filesystem::path path; std::unique_ptr<SpillNamespace> ns; };
    std::vector<Peer> peers_;
    SessionFileIdentity peer_id_{};                     // the identity peer folders are read with
    std::chrono::steady_clock::time_point last_peer_scan_{};
    SpillBudget budget_;
    std::vector<Entry> entries_;
    uint64_t next_serial_ = 1, tick_ = 0;
#if defined(STRATA_Q4_LITE)
    uint64_t guarded_ = 0;   // entry protected while restore makes room to read it back
#endif
};

/// The best prefix a parked image gives `prompt`, by the RAM cache's rule (its live state or a checkpoint, same pictures, same
/// steering): for the images the background writer still holds in RAM.  {tokens, live}; tokens 0 = none.
template <class Token>
std::pair<int64_t, bool> conversation_image_prefix(const SavedConversation& s, const std::vector<Token>& prompt,
#ifdef STRATA_WITH_LOOP
                                                   const std::vector<ConversationImageKey>& images, bool cvec,
                                                   uint64_t loop_key = 0) {
#else
                                                   const std::vector<ConversationImageKey>& images, bool cvec) {
#endif
    std::pair<int64_t, bool> m{0, false};
#ifdef STRATA_WITH_LOOP
    if (s.cvec != cvec || s.loop_key != loop_key) return m;
#else
    if (s.cvec != cvec) return m;
#endif
    const int64_t l = conversation_prefix(s.live, prompt, images);
    if (l > m.first) m = {l, true};
    for (const auto& c : s.checkpoints) {
        const int64_t n = conversation_prefix(c, prompt, images);
        if (n > m.first) m = {n, false};
    }
    return m;
}

/// P2 step 2c: writes parked conversations to the SSD tier on its own thread, so a request's park does not wait for the disk.
/// At most one image is being written and one is queued (more with push_now()).  push() waits for queue space.  Completed
/// images (including failed writes) also stay in RAM until the caller collects them with take_done(), even after wait_idle().
/// Count all three groups with for_each_held() when sizing memory.  The caller owns the cache's allocators and frees or reuses the
/// returned images.  `write` runs on the writer thread and returns the SSD serial (0: failed).
template <class Item>
class BackgroundWriter {
public:
    struct Done {
        Item item;
        uint64_t serial = 0;   // its SSD entry; 0: the write failed (the image is all there is)
    };
    /// `on_start`: runs first on the writer thread (the serve loop lowers its priority there: spill_detail::lower_thread_priority)
    explicit BackgroundWriter(std::function<uint64_t(const Item&)> write, std::function<void()> on_start = {})
        : write_(std::move(write)), on_start_(std::move(on_start)), th_([this] { if (on_start_) on_start_(); run(); }) {}
    BackgroundWriter(const BackgroundWriter&) = delete;
    BackgroundWriter& operator=(const BackgroundWriter&) = delete;
    /// what is queued is not written (the namespace goes with the process); a write in flight finishes first
    ~BackgroundWriter() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
            queue_.clear();
        }
        cv_.notify_all();
        th_.join();
    }
    void push(Item&& it) {
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait(lk, [&] { return queue_.empty() || stop_; });
        if (stop_) return;
        queue_.push_back(std::move(it));
        cv_.notify_all();
    }
    /// the queue has room: push() returns at once
    bool can_push() const { std::lock_guard<std::mutex> lk(mu_); return queue_.empty() || stop_; }
    /// STRATA_SPILL_NOWAIT_MIB: push() without its wait, behind whatever is queued.  The caller bounds what is held (for_each_held).
    void push_now(Item&& it) {
        std::lock_guard<std::mutex> lk(mu_);
        if (stop_) return;
        queue_.push_back(std::move(it));
        cv_.notify_all();
    }
    /// STRATA_SPILL_NOWAIT_MIB: takes the image with the highest `score` (above 0) back; empty: none.  A written or a queued one comes
    /// at once, whatever is being written.  For the one in flight the write is asked to stop (`write` polls cancelling()) and the
    /// caller waits until it has let go of the image; serial 0, unless the write was complete by then.
    template <class F>
    std::vector<Done> take_best(F score) {
        std::unique_lock<std::mutex> lk(mu_);
        std::vector<Done> out;
        int64_t best = 0;
        size_t d = SIZE_MAX, q = SIZE_MAX;
        for (size_t i = 0; i < done_.size(); ++i)
            if (const int64_t s = score(done_[i].item); s > best) { best = s; d = i; }
        for (size_t i = 0; i < queue_.size(); ++i)
            if (const int64_t s = score(queue_[i]); s > best) { best = s; d = SIZE_MAX; q = i; }
        if (inflight_ && score(*inflight_) > best) {
            d = done_.size();   // (only this thread takes from done_, so the image comes back in this place)
            q = SIZE_MAX;
            cancel_.store(true, std::memory_order_release);
            cv_.wait(lk, [&] { return done_.size() > d; });
        }
        if (q != SIZE_MAX) {
            out.push_back(Done{std::move(queue_[q]), 0});
            queue_.erase(queue_.begin() + (std::ptrdiff_t) q);
            cv_.notify_all();
        } else if (d != SIZE_MAX) {
            out.push_back(std::move(done_[d]));
            done_.erase(done_.begin() + (std::ptrdiff_t) d);
        }
        return out;
    }
    /// read by `write` on the writer thread: the image is wanted back, so the write can stop
    bool cancelling() const { return cancel_.load(std::memory_order_acquire); }
    void wait_idle() {
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait(lk, [&] { return (queue_.empty() && !busy_) || stop_; });
    }
    /// Waits until the queue is drained and no write is in flight, or `deadline` passes.
    /// Returns true only when idle before `deadline`.
    bool wait_idle_until(std::chrono::steady_clock::time_point deadline) {
        std::unique_lock<std::mutex> lk(mu_);
        return cv_.wait_until(lk, deadline, [&] { return (queue_.empty() && !busy_) || stop_; }) &&
               queue_.empty() && !busy_;
    }
    bool idle() const { std::lock_guard<std::mutex> lk(mu_); return queue_.empty() && !busy_; }
    /// #9664: until a written image is ready to hand back (take_done) or nothing is left to write.  True: one is ready (already
    /// done ones count, so it returns at once); false: the writer is idle (or stopping) with none - waiting gives nothing back.
    bool wait_done() {
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait(lk, [&] { return !done_.empty() || (queue_.empty() && !busy_) || stop_; });
        return !done_.empty();
    }
    /// the written ones, to free or reuse on this thread
    std::vector<Done> take_done() {
        std::lock_guard<std::mutex> lk(mu_);
        std::vector<Done> out;
        out.swap(done_);
        return out;
    }
    /// the queued ones (not the one in flight) back, unwritten - #879 clears them with the cache
    std::vector<Item> take_queued() {
        std::lock_guard<std::mutex> lk(mu_);
        std::vector<Item> out;
        for (auto& q : queue_) out.push_back(std::move(q));
        queue_.clear();
        cv_.notify_all();
        return out;
    }
    /// f(const Item&) over every image not yet handed back - queued, in flight, written - under the lock (the writer only
    /// reads an image in flight, so reading it here as well is safe)
    template <class F>
    void for_each_held(F f) const {
        std::lock_guard<std::mutex> lk(mu_);
        for (const auto& q : queue_) f(q);
        if (inflight_) f(*inflight_);
        for (const auto& d : done_) f(d.item);
    }

private:
    void run() {
        std::unique_lock<std::mutex> lk(mu_);
        for (;;) {
            cv_.wait(lk, [&] { return stop_ || !queue_.empty(); });
            if (stop_) return;
            inflight_.emplace(std::move(queue_.front()));
            queue_.pop_front();
            busy_ = true;
            cv_.notify_all();   // (a push waiting for room)
            lk.unlock();
            uint64_t serial = 0;
            try { serial = write_(*inflight_); } catch (...) { serial = 0; }
            lk.lock();
            done_.push_back(Done{std::move(*inflight_), serial});
            inflight_.reset();
            busy_ = false;
            cancel_.store(false, std::memory_order_release);   // (it was for this write)
            cv_.notify_all();
        }
    }
    std::function<uint64_t(const Item&)> write_;
    std::function<void()> on_start_;
    mutable std::mutex mu_;
    std::condition_variable cv_;
    std::deque<Item> queue_;
    std::optional<Item> inflight_;
    std::vector<Done> done_;
    bool busy_ = false, stop_ = false;
    std::atomic<bool> cancel_{false};
    std::thread th_;   // (last: it starts once the rest exists)
};

#if defined(STRATA_Q4_LITE)
/// What the idle and stop writers of a persistent tier did, by conversation state (`key`: the same tokens, pictures and
/// adapters), so one pass over the parked conversations writes each at most once.  An entry gone from the tier was pushed out
/// for room (a read leaves it there): writing it again would push out the next one, without end when the tier is smaller than
/// the parked set.  So it is not written again until the conversation changes.  `rewrite`: except the live conversation, whose
/// entry the pass itself never pushes out (put's `keep`).  The serve loop's thread only.
class SpillWriteGuard {
public:
    explicit SpillWriteGuard(std::function<bool(uint64_t serial)> on_tier) : on_tier_(std::move(on_tier)) {}
    uint64_t held(uint64_t key, bool rewrite = false) {
        const auto it = done_.find(key);
        if (it == done_.end()) return 0;
        if (on_tier_(it->second)) return it->second;
        done_.erase(it);
        if (!rewrite) skip_[key] = kForGood;
        return 0;
    }
    bool skip(uint64_t key, bool rewrite = false) {
        if (held(key, rewrite) != 0) return true;
        const auto it = skip_.find(key);
        return it != skip_.end() && (it->second == kForGood || it->second == period_);
    }
    void written(uint64_t key, uint64_t serial) { done_[key] = serial; skip_.erase(key); }
    void refused(uint64_t key, SessionError why) {
        skip_[key] = why == SessionError::storage || why == SessionError::io ? period_ : kForGood;
    }
    void next_period() { ++period_; }
    void clear() { done_.clear(); skip_.clear(); }

private:
    static constexpr uint64_t kForGood = UINT64_MAX;
    std::function<bool(uint64_t)> on_tier_;
    std::unordered_map<uint64_t, uint64_t> done_;
    std::unordered_map<uint64_t, uint64_t> skip_;
    uint64_t period_ = 0;
};
#endif

/// The SSD tier's start (generate.cpp and its test): the cap from `avail` free bytes (spill_start_cap), off under kSpillMinCap.
/// A persistent tier counts its own retained files as free space (they are disk it already has): the minimum is checked
/// with them read-only before anything is opened, and again on what open() adopted; under it nothing is removed and the
/// tier stays off.  Another replica's folder is never counted.  Returns the cap (0: off, `why` says why).
inline uint64_t spill_start(ConversationSpill& spill, const std::filesystem::path& root, uint64_t avail, int64_t flag_mib,
                            uint64_t floor_bytes, const SessionFileIdentity* persist, std::string& why,
                            size_t* cleaned = nullptr, size_t* adopted = nullptr) {
    const uint64_t cap = spill_start_cap(avail, flag_mib, floor_bytes);
    const uint64_t retained = persist ? ConversationSpill::retained_bytes(root, *persist) : 0;
    if (spill_start_cap(avail + retained, flag_mib, floor_bytes) < kSpillMinCap) {
        why = retained ? "the disk is full (also counting the " + std::to_string(retained >> 20) + " MiB the tier holds)"
                       : "the disk is full";
        return 0;
    }
    const std::function<uint64_t(uint64_t)> own = [&](uint64_t b) { return spill_start_cap(avail + b, flag_mib, floor_bytes); };
    if (!spill.open(root, cap, why, cleaned, persist, adopted, {}, persist ? own : std::function<uint64_t(uint64_t)>{})) return 0;
    const uint64_t got = spill.budget().cap;
    if (got < kSpillMinCap) {   // (a folder held by another engine, or files changed since the look: its files stay)
        spill.close();
        why = "the disk is full";
        return 0;
    }
    return got;
}

}  // namespace strata::core
