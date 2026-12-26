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
#include <utility>
#include <cstdio>
#include <filesystem>
#include <random>
#include <string>
#include <system_error>
#include <vector>

#include "strata/core/spill_storage.hpp"

namespace strata::core {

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
    std::filesystem::path dir() const { std::lock_guard<std::mutex> lk(mu_); return ns_.dir(); }

    /// Writes `image` as an entry (its serial in `*serial_out`).  False (with `error`) when the tier is off, the image is larger
    /// than the whole tier, or the write failed; nothing of this call is then left on the disk.  The file is written outside the
    /// lock, under a budget reserved for it.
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

    /// Reads entry `serial` back into `out` (bounded by `limits`, the identity checked) and removes the entry.  False: `out` is
    /// unchanged and the entry is gone (or was not there).  The file is read outside the lock: the entry leaves the list first.
    /// A persistent tier keeps an entry that was refused only for RAM (`*ram_short`: limits.admit said no, or an allocation
    /// failed): the file is intact and reads back once RAM allows.
    bool take_serial(uint64_t serial, const SessionFileIdentity& id, const SessionReadLimits& limits, SavedConversation& out,
                     std::string& error, bool* ram_short = nullptr) {
        if (ram_short) *ram_short = false;
        std::filesystem::path f;
        bool peer = false, keep = false;
        {
            std::lock_guard<std::mutex> lk(mu_);
            const size_t i = index_locked(serial);
            if (i == SIZE_MAX) { error = "no such SSD entry"; return false; }
            f = entries_[i].file;
            peer = entries_[i].peer;
            keep = peer || ns_.persistent();
            entries_[i].used = ++tick_;
            if (!peer) {   // kept: a restart finds it again; the next spill that extends it replaces it
                std::error_code ec;
                std::filesystem::last_write_time(meta_path(f), std::filesystem::file_time_type::clock::now(), ec);
            }
            if (!keep) {
                budget_.drop(entries_[i].bytes);
                entries_.erase(entries_.begin() + (std::ptrdiff_t) i);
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
        if (!keep) {
            std::error_code ec;
            std::filesystem::remove(f, ec);
        } else if (!ok && !short_of_ram) {
            std::lock_guard<std::mutex> lk(mu_);
            const size_t i = index_locked(serial);
            if (i != SIZE_MAX) {
                if (entries_[i].peer) entries_.erase(entries_.begin() + (std::ptrdiff_t) i);   // (another replica's file stays)
                else drop_locked(i);   // (a file that does not read back is not tried again; one refused for RAM is)
            }
        }
        if (ok) out = std::move(image);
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
                                        bool cvec, uint64_t loop_key = 0, const std::vector<ConversationCheckpoint>& checks = {}) {
#else
    std::vector<size_t> drop_superseded(const std::vector<int32_t>& ids, const std::vector<ConversationImageKey>& imgs, bool cvec,
                                        const std::vector<ConversationCheckpoint>& checks = {}) {
#endif
        std::lock_guard<std::mutex> lk(mu_);
        if (entries_.empty()) return {};
        std::vector<size_t> out;
        for (size_t i = entries_.size(); i-- > 0;)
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
    size_t lru_locked() const {
        size_t b = SIZE_MAX;
        for (size_t i = 0; i < entries_.size(); ++i) {
            if (entries_[i].peer) continue;
            if (b == SIZE_MAX || entries_[i].used < entries_[b].used) b = i;
        }
        return b;
    }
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
/// At most one image is written at a time and one waits behind it (push() blocks past that): what the writer holds in RAM is at
/// most two images over the RAM tier's budget, and the physical-RAM gate sees it (it is still allocated).  A written image is not
/// freed on the writer thread: it is handed back (take_done) to be freed - or reused, it is still in RAM - on the caller's
/// thread, the one that owns the cache's allocators.  `write` runs on the writer thread and returns the SSD serial (0: failed).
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
