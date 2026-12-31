#pragma once
// include/strata/core/snapshot_store.hpp - the SSD tier of the conversation cache (phase P2 of the admission design,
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

#include "strata/core/snapshot_index.hpp"
#include "strata/core/snapshot_publish.hpp"

#include <algorithm>
#include <chrono>
#include <cerrno>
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
#include <type_traits>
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
#include <sys/stat.h>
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
// Create cache directories owner-only at creation time. Never chmod an
// existing directory: it may have been supplied by the caller.
inline bool make_directory(const std::filesystem::path& dir, std::error_code& ec) {
#if defined(_WIN32)
    return std::filesystem::create_directory(dir, ec);
#else
    if (::mkdir(dir.c_str(), 0700) == 0) { ec.clear(); return true; }
    ec = std::error_code(errno, std::generic_category());
    return false;
#endif
}
inline bool ensure_directory(const std::filesystem::path& dir, std::error_code& ec) {
    if (make_directory(dir, ec)) return true;
    if (ec == std::errc::no_such_file_or_directory && dir.has_parent_path() && dir.parent_path() != dir) {
        if (!ensure_directory(dir.parent_path(), ec)) return false;
        if (make_directory(dir, ec)) return true;
    }
    return (!ec || ec == std::errc::file_exists) && std::filesystem::is_directory(dir, ec);
}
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
        if (!spill_detail::ensure_directory(root, ec) || std::filesystem::is_symlink(root, ec) || ec) {
            error = "spill folder " + snapshot_utf8(root) + " cannot be used" + (ec ? ": " + ec.message() : std::string());
            return false;
        }
        const std::string keep = persist_fp ? spill_detail::persist_name(*persist_fp) : std::string();
        const size_t n = clean_dead(root, persist_fp != nullptr, keep);
        if (cleaned) *cleaned = n;
        if (persist_fp) {
            const std::filesystem::path pdir = root / keep;
            std::error_code e3;
            if (spill_detail::ensure_directory(pdir, e3) && !std::filesystem::is_symlink(pdir, e3) && !e3) {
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
        if (!spill_detail::make_directory(dir, ec)) {
            error = "spill folder " + snapshot_utf8(dir) + " cannot be made" + (ec ? ": " + ec.message() : std::string());
            return false;
        }
        lock_ = spill_detail::try_lock(dir / ".lock");
        if (lock_ == spill_detail::no_lock()) {
            std::filesystem::remove_all(dir, ec);
            error = "spill folder " + snapshot_utf8(dir) + ": its lock cannot be taken";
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
            error = "spill folder " + snapshot_utf8(pdir) + " is not there";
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
            if (it->is_symlink(e2) || !it->is_directory(e2) || !(spill_detail::is_namespace_name(snapshot_utf8(p.filename())) ||
                (persist && spill_detail::is_persist_name(snapshot_utf8(p.filename())) && snapshot_utf8(p.filename()) != keep))) continue;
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

/// Provider contract: an owning Image; ReadLimits and WriteOptions; a stable
/// format_id; exact encoded_bytes, resident_bytes, index and matches; and
/// read/write with identity checks and atomic publication. Only index metadata
/// stays resident. No device handles or tensor layouts cross this boundary.
/// Payload I/O runs outside the lock. The writer can evict while a read is in
/// flight, so recheck the serial and payload before returning the image.
/// Persistent reads retain valid entries; transient reads consume them.
template<class Provider>
class SnapshotStore {
public:
    using Image = typename Provider::Image;
    using Limits = typename Provider::ReadLimits;
    using Options = typename Provider::WriteOptions;
    // Entries own their index even when the provider exposes a view into the image.
    using Index = std::remove_cvref_t<decltype(Provider::index(std::declval<const Image&>()))>;
    struct Entry : Index {
        uint64_t serial = 0;
        std::filesystem::path file;
        uint64_t bytes = 0, index_bytes = 0;
        uint64_t used = 0;
        bool compatible = true; // Alternate cuts consume quota but cannot satisfy a lookup.
        size_t readers = 0;
        size_t leaving = 0;  // native writes holding a replacement until commit
        bool exact_boundaries = Provider::format_id != 0;
        bool peer = false;  // read-only, never charged here
    };
    // The request identity is not part of the persistent cache key. It
    // guards the interval from reading the file through the device fence.
    struct Request {
        int slot;
        uint64_t sequence, generation;
        bool operator==(const Request&) const = default;
    };
    class ReadLease {
        friend class SnapshotStore;
        Request who_;
        SnapshotStore* store_ = nullptr;
        uint64_t serial_ = 0, epoch_ = 0;
        bool finish(bool used, bool invalid) {
            if (!store_) return false;
            auto* store = store_;
            store_ = nullptr;
            return store->release(serial_, epoch_, used, invalid);
        }
    public:
        explicit ReadLease(Request who) : who_(who) {}
        ReadLease(const ReadLease&) = delete;
        ReadLease& operator=(const ReadLease&) = delete;
        ~ReadLease() { cancel(); }
        bool current(Request now) const {
            if (!store_ || who_ != now) return false;
            std::lock_guard<std::mutex> lk(store_->mu_);
            return store_->epoch_ == epoch_;
        }
        // Success is consumed once. A late acknowledgement is a cancellation.
        bool commit(Request now) {
            if (!current(now)) { cancel(); return false; }
            return finish(true, false);
        }
        void cancel() { finish(false, false); }
        void discard() { finish(false, true); }
    };

    /// `persist`: the tier lives in the stable folder of persist->model and keeps its entries across restarts: those of the files
    /// whose identity is `*persist` (model and config) are adopted (`*adopted` counts them, oldest use first), any other cut of
    /// the same layout family still counts towards the cap.  The folders of other fingerprints go.  Reads leave the entries in place; a per-process folder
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
        ++epoch_;
        pending_unlinks_.clear();
        budget_ = SpillBudget{cap, 0, 0};
        tick_ = 0;
        next_serial_ = 1;
        guarded_ = 0;
        if (adopted) *adopted = 0;
        // Namespace zero preserves existing fp-*/ paths. Foreign codecs
        // get independent cleanup domains even under the same cache root.
        const auto folder = namespace_root(root);
        const bool ok = ns_.open(folder, error, cleaned, persist ? &persist->model : nullptr);
        identity_ = ok && persist ? std::optional<SessionFileIdentity>(*persist) : std::nullopt;
        if (ok && ns_.persistent()) {
            const auto n = adopt_locked(*persist, ns_.dir(), false, 0, size ? &size : nullptr);
            if (!n) {
                error = "cannot account for the SSD folder";
                entries_.clear();
                ns_.close();
                return false;
            }
            if (adopted) *adopted = *n;
        }
        if (ok && persist) {   // the other replicas' folders: read-only, listed beside our own entries
            peer_id_ = *persist;
            for (const auto& p : peers) peers_.push_back(Peer{namespace_root(p), nullptr});
            for (size_t k = 0; k < peers_.size(); ++k) {
                std::string why;
                auto pn = std::make_unique<SpillNamespace>();
                if (!pn->open_readonly(peers_[k].path, why, &persist->model)) {
                    std::fprintf(stderr, "strata serve: conversation cache: the shared spill folder %s is not read yet (%s)\n",
                                 snapshot_utf8(peers_[k].path).c_str(), why.c_str());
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
    size_t evicted() const { std::lock_guard<std::mutex> lk(mu_); return evicted_; }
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
    /// Check membership without copying token or image vectors.
    bool contains_serial(uint64_t serial) const {
        std::lock_guard<std::mutex> lk(mu_);
        return index_locked(serial) != SIZE_MAX;
    }
    /// the entry `serial` (a copy), if it is still listed
    std::optional<Entry> find(uint64_t serial) const {
        std::lock_guard<std::mutex> lk(mu_);
        const size_t i = index_locked(serial);
        return i == SIZE_MAX ? std::nullopt : std::optional<Entry>(entries_[i]);
    }
    std::filesystem::path dir() const { std::lock_guard<std::mutex> lk(mu_); return ns_.dir(); }

    /// Writes `image` as an entry (its serial in `*serial_out`).  False (with `error`) when the tier is off, the image is larger
    /// than the tier, or publication failed. The write runs outside the lock under a reservation.
    /// A failed cleanup stays charged until a later write can remove the file.
    bool put(const Image& image, const SessionFileIdentity& id, std::string& error, uint64_t* serial_out = nullptr,
             const Options& options = {}) {
        return put_with(image, id, error, serial_out, Provider::encoded_bytes(image, options),
                        [&](const Entry& e, uint64_t& need) { return reserve_locked(e, need, &error); },
                        [&](const std::string& path, size_t& written, SessionStatus& status) {
                            return Provider::write(path, image, id, written, error, options, &status);
                        });
    }

protected:
    // Admission runs under the store lock. The native streaming path shares
    // the same serial, ownership, rollback, index and cancellation checks.
    template<class Reserve, class Write>
    bool put_with(const Image& image, const SessionFileIdentity& id, std::string& error, uint64_t* serial_out,
                  uint64_t payload, Reserve reserve, Write write, uint64_t keep = 0, SessionError* kind = nullptr) {
        if (payload == UINT64_MAX) { error = "invalid snapshot size or sources"; return false; }
        Entry e;
        static_cast<Index&>(e) = Provider::index(image);
        uint64_t index_bytes = 0, need = 0;
        uint64_t serial = 0, epoch = 0;
        std::filesystem::path f;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (!enabled_locked()) { error = "the SSD tier is off"; return false; }
            if (!accepts(id)) { error = "snapshot identity mismatch"; return false; }
            if (payload > budget_.cap) { error = "larger than the whole SSD tier"; return false; }
            if (next_serial_ == UINT64_MAX) { error = "snapshot serial exhausted"; return false; }
            if (ns_.persistent()) {
                index_bytes = 4 + 8 + 8 + 1 + 8 + 8;
                if (id.layout_family) index_bytes += 8;
                if (e.loop_key) index_bytes += 8;
                const auto count = [&](const auto& c) {
                    index_bytes += 16 + 4 * c.ids.size() + 16 * c.imgs.size();
                };
                count(e.live);
                for (const auto& c : e.checkpoints) count(c);
            }
            if (index_bytes > budget_.cap - payload) {
                error = "larger than the whole SSD tier";
                return false;
            }
            // Reserve the file and index up front; evict unpinned entries (superseded first, then LRU)
            // when needed to stay within the hard cap (which includes in-flight reservations).
            need = payload + index_bytes;
            if (!ns_.persistent()) {
                const uint64_t resident = Provider::resident_bytes(image);
                if (resident > UINT64_MAX - (1u << 20)) { error = "size overflow"; return false; }
                need = std::max(need, resident + (1u << 20));
            }
            if (need > budget_.cap) { error = "larger than the whole SSD tier"; return false; }
            f = ns_.file_for(next_serial_);
            for (auto it = pending_unlinks_.begin(); it != pending_unlinks_.end();) {
                if (!it->remove()) { ++it; continue; }
                budget_.drop(it->charge);
                it = pending_unlinks_.erase(it);
            }
            e.serial = next_serial_;
            e.file = f;
            e.bytes = payload;
            e.index_bytes = index_bytes;
            if (!reserve(e, need)) return false;
            serial = next_serial_++;
            epoch = epoch_;
        }
        size_t written = 0;
        bool ok = false;
        SessionStatus status;
        try {
            const auto path = snapshot_utf8(f);
            ok = write(path, written, status);
            if (ok && written != payload) {
                ok = false;
                error = "provider size differs from reservation";
            }
            if (ok) {
                e.exact_boundaries |= id.layout_family != 0;
                e.serial = serial;
                e.bytes = written;
            }
        } catch (...) {
            std::lock_guard<std::mutex> lk(mu_);
            rollback_locked(f, need, status, e);
            throw;
        }
        std::lock_guard<std::mutex> lk(mu_);
        try {
            if (ok && epoch != epoch_) {
                ok = false;
                error = "snapshot write cancelled";
            }
            if (ok && entries_.size() == entries_.capacity()) entries_.reserve(2 * entries_.size() + 1);
            if (ok && ns_.persistent() && !meta_write(f, e, id, status)) {
                ok = false;
                error = "the entry's index file could not be written";
            }
        } catch (...) {
            rollback_locked(f, need, status, e);
            throw;
        }
        if (!ok) {
            if (kind) *kind = status.error == SessionError::none ? SessionError::io : status.error;
            rollback_locked(f, need, status, e);
            return false;
        }
        budget_.finish(need, written + index_bytes);
        e.used = ++tick_;
        // the same conversation grown: an entry whose tokens are a prefix of this one's is served by this one in full
        for (size_t i = entries_.size(); i-- > 0;)
            if (entries_[i].serial != keep && entries_[i].serial != guarded_ && superseded_by(entries_[i], e))
                drop_locked(i);
        entries_.push_back(std::move(e));
        // A native replacement can still be held by another writer. Its
        // planner accounts for those bytes until that writer completes.
        if (budget_.over() && std::none_of(entries_.begin(), entries_.end(), [](const Entry& entry) { return entry.leaving; }))
            while (budget_.over() && entries_.size() > 1) if (!evict_locked(serial, nullptr, 0, keep)) break;
        if (serial_out) *serial_out = serial;
        return true;
    }

public:
    /// The entry and the prefix it gives `prompt`, by the RAM cache's rule (ConversationCache::best): its live state or a
    /// checkpoint, same pictures, same steering; ties prefer the newest.  Reach it by `serial` (find / take_serial).
    template <class Token>
    SnapshotMatch best(const std::vector<Token>& prompt, const std::vector<ConversationImageKey>& images,
                       bool cvec, uint64_t loop_key = 0) {
        std::lock_guard<std::mutex> lk(mu_);
        SnapshotMatch m = best_locked(prompt, images, cvec, loop_key);
        if (m.tokens == 0 && !peers_.empty() && peers_stale_locked()) {
            refresh_peers_locked();   // (a replica may have parked a conversation since the last look)
            m = best_locked(prompt, images, cvec, loop_key);
        }
        return m;
    }

    // A ring or pooled cache can serve a range of positions, not just the tip of an
    // indexed prefix. Ask the codec while holding the index stable. Return
    // only the winning serial and boundary, never a reference into entries_.
    template<class Select>
    SnapshotMatch best_range(Select select) const {
        std::lock_guard<std::mutex> lk(mu_);
        SnapshotMatch best;
        for (size_t i = entries_.size(); i-- > 0;) {
            const Entry& e = entries_[i];
            if (!e.compatible || e.readers) continue;
            const auto [tokens, live] = select(static_cast<const SnapshotIndex&>(e));
            if (tokens > best.tokens) best = {i, tokens, live, e.serial};
        }
        return best;
    }

    /// One reader can borrow an entry while the producer publishes a new one.
    /// Drain reads and the writer before open/close. Clear can race a pending
    /// transfer: the epoch prevents publication and borrowed files drain last.
    bool take_serial(uint64_t serial, const SessionFileIdentity& id, const Limits& limits, Image& out,
                     std::string& error, ReadLease* lease = nullptr, bool* ram_short = nullptr) {
        if (ram_short) *ram_short = false;
        std::filesystem::path f;
        bool keep;
        if (lease && lease->store_) { error = "snapshot lease is in use"; return false; }
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (!accepts(id)) { error = "snapshot identity mismatch"; return false; }
            const size_t i = index_locked(serial);
            if (i == SIZE_MAX || !entries_[i].compatible || entries_[i].readers) {
                error = "SSD entry unavailable";
                return false;
            }
            f = entries_[i].file;
            ++entries_[i].readers;
            keep = entries_[i].peer || ns_.persistent();
        }
        Image image;
        size_t read = 0;
        SessionStatus status;
        bool ok = false;
        try {
            const auto path = snapshot_utf8(f);
            ok = Provider::read(path, id, image, read, error, limits, &status);
        } catch (const std::bad_alloc&) {
            status.error = SessionError::memory;
            error = "not enough RAM to read it";
        } catch (...) {
            std::lock_guard<std::mutex> lk(mu_);
            const size_t i = index_locked(serial);
            if (i != SIZE_MAX) {
                --entries_[i].readers;
                if (!entries_[i].readers && !entries_[i].compatible) drop_locked(i);
            }
            throw;
        }
        {
            std::lock_guard<std::mutex> lk(mu_);
            const size_t i = index_locked(serial);
            if (i == SIZE_MAX || entries_[i].file != f) {
                error = "snapshot retired during read";
                return false;
            }
            auto& entry = entries_[i];
            // The mutex now protects the entry. Return the I/O pin before
            // calling the provider: even metadata validation can throw.
            --entry.readers;
            if (!entry.compatible) {
                if (!entry.readers) drop_locked(i);
                error = "snapshot read cancelled";
                return false;
            }
            // A sidecar is only a lookup hint. Never restore an image with
            // different tokens, checkpoint boundaries or image identifiers.
            if (ok && (read != entry.bytes || !Provider::matches(image, entry))) {
                error = "snapshot metadata does not match payload";
                status.error = SessionError::invalid;
                ok = false;
            }
            const bool short_of_ram = !ok && status.error == SessionError::memory;
            if (ram_short) *ram_short = short_of_ram;
            if (ok && lease) {
                ++entry.readers;
                lease->store_ = this;
                lease->serial_ = serial;
                lease->epoch_ = epoch_;
            } else if (!short_of_ram) {
                // RAM pressure leaves even a temporary entry available for a later retry.
                if (!keep || (!ok && status.error == SessionError::invalid)) drop_locked(i);
                else if (ok) touch_locked(entry);
            }
        }
        if (ok) out = std::move(image);
        return ok;
    }
    bool take(size_t i, const SessionFileIdentity& id, const Limits& limits, Image& out, std::string& error) {
        uint64_t serial = 0;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (i >= entries_.size()) { error = "no such SSD entry"; return false; }
            serial = entries_[i].serial;
        }
        return take_serial(serial, id, limits, out, error);
    }

    void drop(size_t i) { std::lock_guard<std::mutex> lk(mu_); if (!entries_.at(i).readers) drop_locked(i); }
    /// False if the entry is unavailable or its files could not be removed.
    bool drop_serial(uint64_t serial) {
        std::lock_guard<std::mutex> lk(mu_);
        const size_t i = index_locked(serial);
        if (i == SIZE_MAX || entries_[i].readers) return false;
        return drop_locked(i);
    }
    /// A snapshot of the same conversation is being parked, grown past these tokens: deletes the entries (file and index file)
    /// whose live tokens are a prefix of `image_live` (same steering and pictures) - they would never be read again.  Returns the
    /// token counts of the deleted entries.
    template<class Checkpoint = SnapshotPrefix>
    std::vector<size_t> drop_superseded(const std::vector<int32_t>& ids, const std::vector<ConversationImageKey>& imgs,
                                        bool cvec, uint64_t loop_key = 0, const std::vector<Checkpoint>& checks = {},
                                        uint64_t keep_serial = 0) {
        std::lock_guard<std::mutex> lk(mu_);
        if (entries_.empty()) return {};
        std::vector<size_t> out;
        for (size_t i = entries_.size(); i-- > 0;)
            if (entries_[i].serial != keep_serial && entries_[i].serial != guarded_ &&
                !(ns_.persistent() && same_live(entries_[i], ids, imgs, cvec, loop_key)) &&
                superseded_by(entries_[i], ids, imgs, cvec, loop_key, checks)) { out.push_back(entries_[i].live.ids.size()); drop_locked(i); }
        return out;
    }
    /// Drops every entry and keeps the tier open (#879: after non-finite logits no parked conversation is kept).  Returns how many.
    size_t clear() {
        std::lock_guard<std::mutex> lk(mu_);
        ++epoch_;
        const size_t n = entries_.size();
        for (size_t i = n; i-- > 0;) {
            if (entries_[i].readers) entries_[i].compatible = false;
            else drop_locked(i);
        }
        return n;
    }
    /// Read-only, before a start: the on-disk bytes (session and index files) of the valid entries in the stable folder of
    /// `persist` under `root`, as open() would adopt them.  Nothing is removed or created but the folder's lock file; 0 when
    /// the folder is missing or another engine holds it (its files are not this tier's).
    static uint64_t retained_bytes(const std::filesystem::path& root, const SessionFileIdentity& persist) {
        namespace fs = std::filesystem;
        const fs::path dir = namespace_root(root) / spill_detail::persist_name(persist.model);
        std::error_code ec;
        if (fs::is_symlink(dir, ec) || !fs::is_directory(dir, ec)) return 0;
        const spill_detail::LockHandle h = spill_detail::try_lock(dir / ".lock");
        if (h == spill_detail::no_lock()) return 0;
        SnapshotStore probe;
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
        ++epoch_;
        if (!ns_.persistent()) while (!entries_.empty()) drop_locked(entries_.size() - 1);   // (a stable folder keeps its entries)
        entries_.clear();
        peers_.clear();
        ns_.close();
    }

protected:
    bool available_locked(const Entry& e, std::string* error) {
        // Don't sacrifice an LRU entry for a publication that is already
        // impossible. This preflight does not replace exclusive creation.
        const auto free_name = [](const std::filesystem::path& p) {
            std::error_code ec;
            return std::filesystem::symlink_status(p, ec).type() == std::filesystem::file_type::not_found &&
                   (!ec || ec == std::errc::no_such_file_or_directory);
        };
        const auto free_pair = [&](std::filesystem::path file) {
            return free_name(file) && free_name(file += ".tmp");
        };
        if (!free_pair(e.file) || (ns_.persistent() && !free_pair(meta_path(e.file)))) {
            if (next_serial_ == e.serial) ++next_serial_;
            if (error) *error = "cannot create the conversation file: occupied publication path";
            return false;
        }
        return true;
    }
    bool reserve_locked(const Entry& e, uint64_t bytes, std::string* error = nullptr) {
        if (budget_.reserve(bytes)) return true;
        if (!available_locked(e, error)) return false;
        while (!budget_.reserve(bytes)) {
            if (!evict_locked(0, &e, bytes)) {
                if (error) *error = "no room in the SSD tier";
                return false;
            }
        }
        return true;
    }
    uint64_t disk_bytes_locked(bool peers = false) const {   // the session and index files of the own (or peer) entries
        uint64_t b = 0;
        for (const auto& e : entries_) {
            if (e.peer != peers) continue;
            std::error_code ec;
            const uint64_t meta = std::filesystem::file_size(meta_path(e.file), ec);
            b += e.bytes + (ec ? 0 : meta);
        }
        return b;
    }
    void touch_locked(Entry& e) {
        e.used = ++tick_;
        if (e.peer) return;
        std::error_code ec;
        std::filesystem::last_write_time(meta_path(e.file), std::filesystem::file_time_type::clock::now(), ec);
    }
    bool release(uint64_t serial, uint64_t epoch, bool used, bool invalid) {
        std::lock_guard<std::mutex> lk(mu_);
        const size_t i = index_locked(serial);
        if (i == SIZE_MAX || !entries_[i].readers) return false;
        --entries_[i].readers;
        if (epoch != epoch_) {
            if (!entries_[i].readers && !entries_[i].compatible) drop_locked(i);
            return false;
        }
        if (invalid || (used && !entries_[i].peer && !ns_.persistent())) {
            if (!entries_[i].readers) drop_locked(i);
            else entries_[i].compatible = false;
        } else if (used) touch_locked(entries_[i]);
        return used;
    }
    bool enabled_locked() const { return ns_.is_open() && budget_.cap > 0; }
    size_t index_locked(uint64_t serial) const {
        for (size_t i = 0; i < entries_.size(); ++i)
            if (entries_[i].serial == serial) return i;
        return SIZE_MAX;
    }
    /// `conv-<serial>.session` / `.meta`: the serial in a file name (false for anything else)
    static bool serial_of(const std::filesystem::path& p, uint64_t& out) {
        const std::string n = snapshot_utf8(p.stem());
        if (n.size() < 6 || n.compare(0, 5, "conv-") != 0 || n[5] == '0') return false;
        out = 0;
        for (size_t i = 5; i < n.size(); ++i) {
            if (n[i] < '0' || n[i] > '9') return false;
            const auto digit = uint64_t(n[i] - '0');
            if (out > (UINT64_MAX - digit) / 10) return false;
            out = out * 10 + digit;
        }
        return true;
    }
    // An interrupted publication can leave an exclusive name behind
    // without a manifest. Skip its serial before evicting to make room.
    // This is only for files we already tried and failed to remove.
    static bool pending_serial(const std::filesystem::path& p, uint64_t& out) {
        if (serial_of(p, out)) return true;
        // put() never assigns UINT64_MAX to a new publication.
        if (p.extension() == ".tmp") {
            const auto target = p.stem();
            if (target.extension() == ".session" || target.extension() == ".meta")
                return serial_of(target, out) && out != UINT64_MAX;
        }
        return false;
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
                if (entries_[i].readers || !entries_[i].peer || (entries_[i].serial >> 32) != (uint64_t)(k + 1)) continue;
                if (std::find(there.begin(), there.end(), entries_[i].serial) == there.end())
                    entries_.erase(entries_.begin() + (std::ptrdiff_t) i);
            }
            adopt_locked(peer_id_, dir, true, prefix);   // (lists what is new; a listed serial is skipped)
        }
    }
    template <class Token>
    SnapshotMatch best_locked(const std::vector<Token>& prompt, const std::vector<ConversationImageKey>& images,
                                         bool cvec, uint64_t loop_key = 0) const {
        SnapshotMatch m;
        for (size_t i = entries_.size(); i-- > 0;) {
            const Entry& e = entries_[i];
            if (!e.compatible) continue;
            if (e.cvec != cvec || e.loop_key != loop_key) continue;
            auto consider = [&](const SnapshotPrefix& c, bool live) {
                const int64_t n = conversation_prefix(c, prompt, images);
                if (n > m.tokens) m = {i, n, live, e.serial};
            };
            consider(e.live, true);
            for (const auto& c : e.checkpoints) consider(c, false);
        }
        return m;
    }
    static std::filesystem::path meta_path(std::filesystem::path f) { return f.replace_extension(".meta"); }
    bool evict_locked(uint64_t keep = 0, const SnapshotIndex* incoming = nullptr, uint64_t need = 0, uint64_t held = 0) {
        size_t lru = SIZE_MAX, replaced = SIZE_MAX;
        uint64_t fixed = budget_.used;  // includes files still awaiting unlink
        for (size_t i = 0; i < entries_.size(); ++i) {
            const auto& entry = entries_[i];
            if (entry.peer || entry.readers || entry.leaving || entry.serial == guarded_ ||
                entry.serial == keep || entry.serial == held) continue;
            fixed -= entry.bytes + entry.index_bytes;
            if (incoming && replaced == SIZE_MAX && superseded_by(entry, *incoming)) replaced = i;
            if (lru == SIZE_MAX || entry.used < entries_[lru].used) lru = i;
        }
        // If even evicting every candidate cannot make room, leave them all intact.
        if (need > budget_.cap || fixed > budget_.cap - need ||
            budget_.reserved > budget_.cap - need - fixed) return false;
        const size_t victim = replaced == SIZE_MAX ? lru : replaced;
        if (victim == SIZE_MAX) return false;
        const auto bytes = entries_[victim].bytes + entries_[victim].index_bytes;
        if (!drop_locked(victim, /*quota=*/true)) return false;
        std::fprintf(stderr, "strata tier: evict reason=quota bytes=%llu\n", (unsigned long long)bytes);
        ++evicted_;
        return true;
    }
    /// `e` holds the exact same live snapshot (same length, tokens, pictures, steering, and loop key): not extended (#11200).
    static bool same_live(const Entry& e, const std::vector<int32_t>& ids,
                          const std::vector<ConversationImageKey>& imgs, bool cvec, uint64_t loop_key) {
        return e.cvec == cvec
               && e.loop_key == loop_key
               && e.live.ids == ids && e.live.imgs == imgs;
    }
    /// `e` is a prefix (equal or shorter) of `ids`, same steering and pictures: the newer snapshot serves every resume `e` could
    template<class Checkpoint>
    static bool superseded_by(const Entry& e, const std::vector<int32_t>& ids,
                              const std::vector<ConversationImageKey>& imgs, bool cvec,
                              uint64_t loop_key,
                              const std::vector<Checkpoint>& checks) {
        if (e.peer || !e.compatible || e.readers) return false;
        const size_t n = e.live.ids.size();
        if (!e.exact_boundaries && n != 0 && e.cvec == cvec && e.loop_key == loop_key &&
            [&] {
                if constexpr (requires { Provider::rewritten_tail_held(e, ids, imgs, checks); })
                    return Provider::rewritten_tail_held(e, ids, imgs, checks);
                else
                    return snapshot_rewritten_tail_held(e, ids, imgs, checks);
            }()) return true;   // the same conversation, its tail re-rendered by the client
        if (n == 0 || e.cvec != cvec || e.loop_key != loop_key || n > ids.size() ||
            !std::equal(e.live.ids.begin(), e.live.ids.end(), ids.begin())) return false;
        // A longer token prefix cannot reconstruct an old recurrent state.
        if (e.exact_boundaries || !e.checkpoints.empty()) {
            const auto covers = [&](const SnapshotPrefix& old) {
                const auto same = [&](const Checkpoint& now) {
                    return old.ids == now.ids && old.imgs == now.imgs;
                };
                return (old.ids == ids && old.imgs == imgs) || std::any_of(checks.begin(), checks.end(), same);
            };
            if (!std::all_of(e.checkpoints.begin(), e.checkpoints.end(), covers)) return false;
            if (e.exact_boundaries) return covers(e.live);
        }
        for (const auto& k : e.live.imgs) {   // its pictures are the first ones of the image's
            bool found = false;
            for (const auto& m : imgs) if (m == k) { found = true; break; }
            if (!found) return false;
        }
        size_t within = 0;
        for (const auto& m : imgs) if (m.start < (int64_t) n) ++within;
        return within == e.live.imgs.size();
    }
    static bool superseded_by(const Entry& e, const SnapshotIndex& image) {
        return superseded_by(e, image.live.ids, image.live.imgs, image.cvec, image.loop_key, image.checkpoints);
    }
    // The index file beside a persistent entry (`conv-N.meta`): what matching needs, so a restart adopts the entry without reading
    // its session file.  Written after the session file is complete, by a temporary name and a rename.
    template <class T> static void put_pod(std::string& b, const T& v) { b.append((const char*) &v, sizeof v); }
    static void put_ckpt(std::string& b, const SnapshotPrefix& c) {
        put_pod(b, (uint64_t) c.ids.size());
        if (!c.ids.empty()) b.append((const char*) c.ids.data(), c.ids.size() * sizeof(int32_t));
        put_pod(b, (uint64_t) c.imgs.size());
        for (const auto& k : c.imgs) { put_pod(b, k.start); put_pod(b, k.hash); }
    }
    bool meta_write(const std::filesystem::path& f, const Entry& e, const SessionFileIdentity& id,
                    SessionStatus& status) {
        // Legacy readers accept trailing bytes, including a layout family.
        // Give split sidecars their own magic even if a config hash collides.
        std::string b = id.layout_family ? (e.loop_key ? "SPS2" : "SPS1")
                                         : (e.loop_key ? "SPM2" : "SPM1");
        // The reservation already includes the exact sidecar size. Avoid holding
        // two growing buffers as well as the live index for a long conversation.
        b.reserve(e.index_bytes);
        put_pod(b, id.model); put_pod(b, id.config);
        put_pod(b, (uint8_t) e.cvec);
        if (e.loop_key != 0) put_pod(b, e.loop_key);
        put_pod(b, e.bytes);
        put_ckpt(b, e.live);
        put_pod(b, (uint64_t) e.checkpoints.size());
        for (const auto& c : e.checkpoints) put_ckpt(b, c);
        if (id.layout_family) put_pod(b, id.layout_family);
        if (b.size() != e.index_bytes) return false;
        SnapshotPublication txn(meta_path(f), status, true);
        auto* file = txn.open();
        return file && std::fwrite(b.data(), 1, b.size(), file) == b.size() && txn.commit();
    }
    struct Rd {
        const std::string& b; size_t at = 0; bool bad = false;
        template <class T> T pod() { T v{}; if (bad || at + sizeof v > b.size()) { bad = true; return v; } std::memcpy(&v, b.data() + at, sizeof v); at += sizeof v; return v; }
    };
    static bool get_ckpt(Rd& r, SnapshotPrefix& c) {
        const uint64_t n = r.template pod<uint64_t>();
        // The payload may be compressed. Bound counts by the index itself.
        if (r.bad || n > (r.b.size() - r.at) / sizeof(int32_t)) return false;
        c.ids.resize((size_t) n);
        if (n) std::memcpy(c.ids.data(), r.b.data() + r.at, (size_t) n * sizeof(int32_t));
        r.at += (size_t) n * sizeof(int32_t);
        const uint64_t m = r.template pod<uint64_t>();
        if (r.bad || m > (r.b.size() - r.at) / 16) return false;
        for (uint64_t i = 0; i < m; ++i) { ConversationImageKey k; k.start = r.template pod<int64_t>(); k.hash = r.template pod<uint64_t>(); c.imgs.push_back(k); }
        return !r.bad;
    }
    /// List validated entries, oldest first. Never modify a peer directory.
    std::optional<size_t> adopt_locked(const SessionFileIdentity& id, const std::filesystem::path& dir, bool peer = false, uint64_t prefix = 0,
                                       const std::function<uint64_t(uint64_t)>* size = nullptr) {
        namespace fs = std::filesystem;
        struct Found { Entry e; fs::file_time_type t; };
        std::vector<Found> found;
        std::error_code ec;
        std::vector<fs::path> all;
        for (fs::directory_iterator it(dir, ec), end; !ec && it != end; it.increment(ec)) all.push_back(it->path());
        if (ec) return std::nullopt;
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
#if defined(_WIN32)
                auto* fp = _wfopen(p.c_str(), L"rb");
#else
                auto* fp = std::fopen(p.c_str(), "rb");
#endif
                // Do not run orphan cleanup without a complete inventory.
                if (!fp) return std::nullopt;
                std::unique_ptr<std::FILE, decltype(&std::fclose)> file(fp, &std::fclose);
                char buf[65536];
                size_t n;
                while ((n = std::fread(buf, 1, sizeof buf, fp)) > 0) { b.append(buf, n); if (b.size() > (size_t(1) << 28)) break; }
                if (std::ferror(fp)) return std::nullopt;
                file.reset();
                Rd r{b};
                const bool is_v2 = b.compare(0, 4, id.layout_family ? "SPS2" : "SPM2") == 0;
                good = good && (is_v2 || b.compare(0, 4, id.layout_family ? "SPS1" : "SPM1") == 0);
                if (good) {
                    r.at = 4;
                    const uint64_t model = r.template pod<uint64_t>(), config = r.template pod<uint64_t>();
                    f.e.cvec = r.template pod<uint8_t>() != 0;
                    f.e.loop_key = is_v2 ? r.template pod<uint64_t>() : 0;
                    f.e.bytes = r.template pod<uint64_t>();
                    f.e.index_bytes = b.size();
                    good = !r.bad && model == id.model && get_ckpt(r, f.e.live);
                    const uint64_t nc = good ? r.template pod<uint64_t>() : 0;
                    good = good && !r.bad && nc <= (b.size() - r.at) / 16;
                    for (uint64_t i = 0; good && i < nc; ++i) {
                        SnapshotPrefix c;
                        good = get_ckpt(r, c);
                        if (good) f.e.checkpoints.push_back(std::move(c));
                    }
                    const uint64_t family = id.layout_family ? r.template pod<uint64_t>() : 0;
                    good = good && fs::file_size(sess, e2) == f.e.bytes && !e2;
                    f.e.compatible = config == id.config;
                    f.e.exact_boundaries |= family != 0;
                    good = good && !r.bad && r.at == b.size() && family == id.layout_family &&
                           (f.e.compatible || family != 0);
                }
                if (good) { f.e.serial = serial; f.e.file = sess; f.t = fs::last_write_time(p, e2); good = !e2; }
            }
            if (e2 && e2 != std::errc::no_such_file_or_directory) return std::nullopt;
            if (good) {
                seen.push_back(serial);
                found.push_back(std::move(f));
            }
            else if (!peer) { fs::remove(p, e2); fs::remove(sess, e2); }
        }
        if (!peer) for (const auto& p : all) {   // whatever is not an adopted entry's file (a .session without index, a leftover temporary)
            if (p.filename() == ".lock") continue;
            uint64_t serial = 0;
            const bool listed = (p.extension() == ".meta" || p.extension() == ".session") && serial_of(p, serial) &&
                                std::find(seen.begin(), seen.end(), serial) != seen.end();
            if (listed) continue;
            fs::remove_all(p, ec);
            if (!ec) continue;
            // An orphan still occupies disk. Don't reuse its name while a
            // remove is outstanding, and never follow a link to count it.
            if (!fs::is_regular_file(fs::symlink_status(p, ec))) return std::nullopt;
            const auto bytes = fs::file_size(p, ec);
            // With dynamic sizing, the initial cap excludes the retained
            // files. Charge this orphan now but test fit after sizing.
            if (ec || bytes > (size ? UINT64_MAX : budget_.cap) - budget_.used) return std::nullopt;
            pending_unlinks_.push_back({p, bytes});
            budget_.used += bytes;
        }
        std::sort(found.begin(), found.end(), [](const Found& a, const Found& b) { return a.t != b.t ? a.t < b.t : a.e.serial < b.e.serial; });
        for (auto& f : found) {
            f.e.serial = prefix | f.e.serial;
            if (peer && index_locked(f.e.serial) != SIZE_MAX) continue;   // (listed by an earlier look)
            f.e.peer = peer;
            f.e.used = ++tick_;
            if (peer) { entries_.push_back(std::move(f.e)); continue; }
            if (f.e.serial >= next_serial_) {
                if (f.e.serial == UINT64_MAX) return std::nullopt;
                next_serial_ = f.e.serial + 1;
            }
            budget_.used += f.e.bytes + f.e.index_bytes;
            entries_.push_back(std::move(f.e));
        }
        if (peer) return entries_.size();
        if (size && !peer) {   // (this folder's own adopted entries only)
            budget_.cap = (*size)(disk_bytes_locked());
            if (budget_.cap < kSpillMinCap) { budget_.cap = 0; return entries_.size(); }   // under the minimum: nothing removed
        }
        for (const auto& u : pending_unlinks_) {
            uint64_t serial = 0;
            if (pending_serial(u.file, serial) && serial >= next_serial_) {
                if (serial == UINT64_MAX) return std::nullopt;
                next_serial_ = serial + 1;
            }
        }
        while (budget_.over() && !entries_.empty()) if (!evict_locked()) break;
        if (budget_.over()) return std::nullopt;
        return (size_t) std::count_if(entries_.begin(), entries_.end(), [](const Entry& e) { return e.compatible; });
    }
    // The lookup must disappear even when the disk is temporarily read-only.
    // Retry only these names, while still holding this namespace's lock.
    bool unlink_locked(const std::filesystem::path& file, uint64_t charge) {
        std::error_code ec;
        std::filesystem::remove(file, ec);
        if (ec) return false;
        budget_.drop(charge);  // also covers an already missing file
        return true;
    }
    bool retire_locked(const std::filesystem::path& file, uint64_t charge) {
        if (unlink_locked(file, charge)) return true;
        if (charge) pending_unlinks_.push_back({file, charge});
        return false;
    }
    bool drop_locked(size_t i, bool quota = false) {
        const Entry& e = entries_.at(i);
        if (e.peer) {
            entries_.erase(entries_.begin() + (std::ptrdiff_t) i);
            return true;
        }
        // A quota eviction is optional. Until we remove the name that makes
        // this snapshot visible, a read-only directory must leave it usable.
        // Explicit invalidation, in contrast, must always hide a bad entry.
        const bool indexed = ns_.persistent();
        const auto remove_visible = [&](const auto& path, uint64_t charge) {
            return quota ? unlink_locked(path, charge) : retire_locked(path, charge);
        };
        const bool visible = indexed ? remove_visible(meta_path(e.file), e.index_bytes)
                                     : remove_visible(e.file, e.bytes);
        if (quota && !visible) return false;
        // A detached payload may still be busy. Charge and retry it, but
        // allow the next LRU victim to satisfy the outstanding reservation.
        const bool data = !indexed || retire_locked(e.file, e.bytes);
        entries_.erase(entries_.begin() + (std::ptrdiff_t) i);
        return quota || (visible && data);
    }
    static std::filesystem::path namespace_root(const std::filesystem::path& root) {
        return Provider::format_id == 0 ? root : root / ("format-" + std::to_string(Provider::format_id));
    }
    std::optional<SessionFileIdentity> identity_;
    bool accepts(const SessionFileIdentity& id) const {
        return !identity_ || (identity_->model == id.model && identity_->config == id.config &&
                              identity_->layout_family == id.layout_family && identity_->stage_arch == id.stage_arch);
    }
    // The linkat fallback can leave two names for one allocation. Keep the
    // charge until both are gone, and never retry a name already removed.
    struct PendingUnlink {
        std::filesystem::path file;
        uint64_t charge;
        std::filesystem::path alias{};
        bool remove() {
            std::error_code a, b;
            std::filesystem::remove(file, a);
            if (alias.empty()) return !a;
            std::filesystem::remove(alias, b);
            if (!a && b) file = std::move(alias);
            if (!a || !b) alias.clear();
            return !a && !b;
        }
    };
    void discard_locked(const std::filesystem::path& path, uint64_t limit, const std::filesystem::path& alias = {}) {
        PendingUnlink u{path, limit, alias};
        if (u.remove()) return;
        std::error_code ec;
        if (limit && std::filesystem::is_regular_file(std::filesystem::symlink_status(u.file, ec))) {
            const auto size = std::filesystem::file_size(u.file, ec);
            if (!ec) u.charge = size;
        }
        budget_.used += u.charge;
        pending_unlinks_.push_back(std::move(u));
    }
    void rollback_locked(const std::filesystem::path& f, uint64_t need, const SessionStatus& status, const Entry& e) {
        budget_.finish(need, 0);
        // The data and sidecar have independent publication points. On a
        // name collision neither the existing file nor its temp is ours.
        std::filesystem::path data_temp, index_temp;
        if (!status.unremoved_temp.empty()) {
            const auto temp = f.parent_path() / snapshot_path(status.unremoved_temp).filename();
            if (temp.stem() == meta_path(f).filename()) index_temp = temp;
            else data_temp = temp;
        }
        if (status.sidecar_published) discard_locked(meta_path(f), e.index_bytes, index_temp);
        else if (!index_temp.empty()) discard_locked(index_temp, e.index_bytes);
        if (status.published) discard_locked(f, e.bytes, data_temp);
        else if (!data_temp.empty()) discard_locked(data_temp, e.bytes);
    }
    mutable std::mutex mu_;
    size_t evicted_ = 0;
    SpillNamespace ns_;
    /// another replica's SSD tier folder (read-only) and where it lives
    struct Peer { std::filesystem::path path; std::unique_ptr<SpillNamespace> ns; };
    std::vector<Peer> peers_;
    SessionFileIdentity peer_id_{};                     // the identity peer folders are read with
    std::chrono::steady_clock::time_point last_peer_scan_{};
    SpillBudget budget_;
    std::vector<PendingUnlink> pending_unlinks_;
    std::vector<Entry> entries_;
    uint64_t next_serial_ = 1, tick_ = 0, epoch_ = 0;
    uint64_t guarded_ = 0;
};

/// P2 step 2c: writes parked conversations to the SSD tier on its own thread, so a request's park does not wait for the disk.
/// At most one image is being written and one is queued.  push() waits for queue space.  Completed images (including
/// failed writes) also stay in RAM until the caller collects them with take_done(), even after wait_idle().  Count all
/// three groups with for_each_held() when sizing memory.  The caller owns the cache's allocators and frees or reuses the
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
    std::thread th_;   // (last: it starts once the rest exists)
};

/// The SSD tier's start (generate.cpp and its test): the cap from `avail` free bytes (spill_start_cap), off under kSpillMinCap.
/// A persistent tier counts its own retained files as free space (they are disk it already has): the minimum is checked
/// with them read-only before anything is opened, and again on what open() adopted; under it nothing is removed and the
/// tier stays off.  Another replica's folder is never counted.  Returns the cap (0: off, `why` says why).
template<class Provider>
uint64_t spill_start(SnapshotStore<Provider>& spill, const std::filesystem::path& root, uint64_t avail, int64_t flag_mib,
                            uint64_t floor_bytes, const SessionFileIdentity* persist, std::string& why,
                            size_t* cleaned = nullptr, size_t* adopted = nullptr) {
    const uint64_t cap = spill_start_cap(avail, flag_mib, floor_bytes);
    const uint64_t retained = persist ? SnapshotStore<Provider>::retained_bytes(root, *persist) : 0;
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
