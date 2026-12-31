#pragma once

#include "strata/core/unified_cache.hpp"
#include "strata/core/host_ram_budget.hpp"
#include "strata/core/session_cache_options.hpp"
#include "strata/core/session_snapshots.hpp"
#include <chrono>
#include <cstdio>
#include <map>
#include <vector>
#include <stdexcept>

namespace strata::core {

// Session policy above the opaque store. The backend supplies a copyable
// descriptor, the valid prefix length, and the operations on its live state.
template<class Descriptor, class Request>
class UnifiedSessionCache {
    static_assert(std::is_copy_constructible_v<Descriptor>);
public:
    using Tokens = std::vector<int32_t>;
    // Borrowed only for the duration of a synchronous call. Null means the
    // live state is invalid. The SSD worker never invokes backend callbacks.
    struct View {
        const Tokens* ids;
        Descriptor state;
        size_t matched = 0;
        // The payload is a file mapping: call settle_mapping after each finished part.
        bool mapped = false;
    };
    // IDs are always compared in full. Extra words distinguish entries with
    // equal IDs. The disk tag only partitions the persistent index.
    struct Key {
        SessionLayout words;
        uint64_t disk_tag = 0;
        void append(uint64_t word) {
            words.push_back(word);
            disk_tag = (disk_tag ^ word) * 1099511628211ull;
        }
        bool operator==(const Key&) const = default;
    };
    struct Size {
        size_t payload;
        size_t metadata = 0;
        SessionLayout layout{};
    };
    struct Callbacks {
        std::function<Key(View)> key;
        std::function<size_t(View, const Request&)> match;
        std::function<Size(View)> size;
        std::function<bool(View, uint8_t*)> capture;
        std::function<void(View, const uint8_t*)> restore;
        std::function<bool(View, View)> supersedes;
        // Optional for RAM and transient storage. Rebuild the searchable
        // descriptor before any device restore is attempted.
        std::function<bool(SessionArchive&, const Tokens&, Descriptor&)> archive;
        // Optional minimal descriptor for restoring the payload without archive.
        decltype(archive) recovery;
        size_t slots = 0;
        size_t minimum_gain = 0; // zero inherits the parking minimum
    };

private:
    // Map nodes stay stable for the lifetime of all stored descriptors.
    using Registry = std::map<std::string, Callbacks>;
    using Type = typename Registry::value_type;
    Registry types_;
    static void validate(const Callbacks& cb) {
        if (!cb.key || !cb.match || !cb.size || !cb.capture || !cb.restore)
            throw std::invalid_argument("Incomplete cache callbacks");
    }
    static uint64_t disk_tag(const Type& type, View view) {
        auto tag = type.second.key(view).disk_tag;
        if (type.first == "session") return tag;
        for (unsigned char ch : type.first) tag = (tag ^ ch) * 1099511628211ull;
        return tag;
    }
    const Type& lookup(const std::string& name) const {
        auto it = types_.find(name);
        if (it == types_.end()) throw std::invalid_argument("Unregistered cache type: " + name);
        return *it;
    }
    size_t minimum(const Type& type) const { return type.first == "session" ? minimum_ : 1; }
    struct Index {
        Tokens ids;
        Descriptor state;
        const Type* type = nullptr;
    };
    using Store = UnifiedCache<Index>;
    using Clock = std::chrono::steady_clock;
    // Backing handles in the store borrow the writer until teardown.
    std::unique_ptr<SessionSnapshots> snapshots_;
    Store store_;
    SessionImage image(const Index& index, size_t metadata, size_t bytes,
                       std::shared_ptr<const uint8_t[]> data = {}) const {
        const View view{&index.ids, index.state};
        const auto& cb = index.type->second;
        SessionImage result{index.ids, cb.size(view).layout, std::move(data), bytes};
        if (index.type->first != "session") result.type = index.type->first;
        if (persistent() || !result.type.empty()) result.variant = disk_tag(*index.type, view);
        if (persistent()) {
            result.metadata = metadata;
            result.encode = [codec=cb.archive, fallback=cb.recovery, state=index.state](SessionArchive& ar, const Tokens& ids) mutable {
                if (!fallback) return codec(ar, ids, state);
                auto backup = ar;
                const auto end = ar.end_position();
                return codec(ar, ids, state) && backup.recovery(end, [&](SessionArchive& stream) {
                    return fallback(stream, ids, state);
                });
            };
        }
        return result;
    }
    void prepare() {
        if (snapshots_) {
            snapshots_->drain();
            store_.refresh();
        }
    }
    uint64_t serial_ = 0;
    size_t minimum_;
    bool spill_policy_ = false;
    void report(const char* action, size_t count, Clock::time_point start) const {
        const double ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
        std::fprintf(stderr, "[cache] conversation cache: %s %zu tokens in %.1f ms; parked=%zu bytes=%zu evictions=%zu\n",
                     action, count, ms, store_.size(), store_.resident(), store_.evictions());
    }

public:
    UnifiedSessionCache(size_t ram, size_t minimum, Callbacks callbacks,
                        typename Store::Admission admit = {})
        : store_(ram, std::move(admit)), minimum_(minimum) {
        register_type("session", std::move(callbacks));
    }

    using Identity = SessionFileIdentity;

    UnifiedSessionCache(const SessionCacheOptions& options, SessionFileIdentity identity,
                        Callbacks callbacks, size_t minimum = 1024,
                        HostRamBudget (*probe)() = probe_host_ram_budget)
        : UnifiedSessionCache(size_t(options.conversation_cache_mib) << 20, minimum, std::move(callbacks),
              [probe, floor=uint64_t(options.conversation_cache_min_free_mib) << 20](size_t n) {
                  const auto free_bytes = probe().usable_budget_bytes;
                  return free_bytes >= floor && free_bytes - floor >= n;
              }) {
        options.validate_cache_options();
        const bool requested = options.use_spill();
        if (options.conversation_cache_dir.empty() || !options.conversation_cache_mib ||
            (requested && options.conversation_spill_mib == 0)) return;
        if (options.conversation_spill_persist && !lookup("session").second.archive)
            throw std::invalid_argument("Persistent sessions need a descriptor codec");
        snapshots_ = std::make_unique<SessionSnapshots>(identity);
        std::string error;
        auto cap = options.conversation_spill_mib;
        if (cap < 0 && options.conversation_cache_disk_mib) cap = options.conversation_cache_disk_mib;
        if (options.conversation_spill_persist && !identity.model)
            std::fprintf(stderr, "strata serve: conversation cache: cannot fingerprint model, using temporary storage\n");
        const bool opened = requested
            ? snapshots_->start(options.conversation_cache_dir, cap, uint64_t(options.session_min_free_mib) << 20,
                                options.conversation_spill_persist && identity.model, error)
            : snapshots_->open(options.conversation_cache_dir, size_t(options.conversation_cache_disk_mib) << 20, error);
        if (!opened) {
            std::fprintf(stderr, "strata serve: conversation cache: no SSD tier: %s\n", error.c_str());
            snapshots_.reset();
            return;
        }
        spill_policy_ = requested;
        if (spill_policy_) store_.on_spill([this](const typename Store::Handle& h, const char* why) {
            return snapshots_->publish<typename Store::Backing>(
                image(*h.index, h.metadata, h.size, h.data), {}, 0, why);
        }, [probe, floor=uint64_t(std::min(512, options.conversation_cache_min_free_mib)) << 20](size_t n) {
            auto available = probe().usable_budget_bytes;
            return available >= floor && available - floor >= n;
        });
        else store_.on_capture([this](const typename Store::Handle& h) {
            return snapshots_->publish<typename Store::Backing>(
                image(*h.index, h.metadata, h.size, h.data));
        });
        if (persistent()) adopt(lookup("session"));
        snapshots_->announce(store_.size());
    }

    void register_type(std::string name, Callbacks callbacks) {
        validate(callbacks);
        if (name.empty() || types_.count(name)) throw std::invalid_argument("Invalid or duplicate cache type");
        if (persistent() && !callbacks.archive) throw std::invalid_argument("Persistent types need a descriptor codec");
        prepare();
        auto it = types_.emplace(std::move(name), std::move(callbacks)).first;
        if (persistent()) adopt(*it);
    }

private:
    void adopt(const Type& type) {
        const auto& cb = type.second;
        const std::string name = type.first == "session" ? "" : type.first;
        snapshots_->adopt(name, [&](SessionImage& saved, SessionArchive& ar, uint64_t hash,
                                    uint64_t serial, uint64_t file_bytes) {
            if (saved.ids.size() < minimum(type)) return;
            // Older session archives did not charge a registry pointer.
            const size_t base = sizeof(Index) + saved.ids.size() * sizeof(int32_t);
            if (saved.metadata < base - sizeof(const Type*)) return;
            store_.put_external(++serial_, std::max(saved.metadata, base), saved.payload_len,
                                [&](Index& entry) -> typename Store::Backing {
                entry.type = &type;
                entry.ids = saved.ids;
                auto backup = ar;
                const auto end = ar.end_position();
                if (!cb.archive(ar, entry.ids, entry.state) || ar.checksum() != hash) {
                    entry.state = Descriptor{};
                    if (!cb.recovery || !backup.recovery(end, [&](SessionArchive& stream) {
                        return cb.recovery(stream, entry.ids, entry.state);
                    })) return {};
                }
                View view{&entry.ids, entry.state};
                auto size = cb.size(view);
                if (size.payload != saved.payload_len || disk_tag(type, view) != saved.variant) return {};
                saved.layout = std::move(size.layout);
                if (SessionImageProvider::encoded_bytes(saved) != file_bytes) return {};
                return snapshots_->publish<typename Store::Backing>(std::move(saved), {}, serial);
            });
        });
    }
    void trim(const Type& type) {
        if (spill_policy_) store_.trim_slots(type.second.slots, [&](const Index& e) { return e.type == &type; });
    }
public:
    void saw_prompt(size_t tokens, double ms) { if (snapshots_) snapshots_->saw_prompt(tokens, ms); }
    // The serving thread owns the device. Checkpoint only between requests.
    bool idle(View live) {
        if (!persistent()) return false;
        try { return save(lookup("session"), live, "idle") || store_.spill_one("idle"); }
        catch (const std::bad_alloc&) { return false; }
    }
    void stop(View live) {
        if (!persistent()) return;
        const auto deadline = Clock::now() + std::chrono::seconds(12);
        try {
            save(lookup("session"), live, "stop");
            while (Clock::now() < deadline && store_.spill_one("stop")) {}
        } catch (const std::bad_alloc&) {
            std::fprintf(stderr, "strata serve: conversation cache: allocation failed at stop\n");
        }
    }
    bool persistent() const { return snapshots_ && snapshots_->persistent(); }
    size_t size() const { return store_.size(); }
    size_t resident() const { return store_.resident(); }
    size_t evictions() const { return store_.evictions(); }
    void clear() { prepare(); store_.clear(); if (persistent()) snapshots_->clear(); }
    template<class Fn> void visit(Fn fn) const {
        store_.visit([&](uint64_t, const Index& e) { return e.type->first != "session" || fn(View{&e.ids, e.state}); });
    }
    bool contains(View view) const { return contains(lookup("session"), view); }
    bool put(View view) { return put("session", view); }
    bool put(const std::string& name, View view) { return save(lookup(name), view, nullptr); }

private:
    bool contains(const Type& type, View view) const {
        if (!view.ids) return false;
        const auto key = type.second.key(view);
        bool found = false;
        store_.visit([&](uint64_t, const Index& entry) {
            found = entry.type == &type && entry.ids == *view.ids && key == type.second.key({&entry.ids, entry.state});
            return !found;
        });
        return found;
    }

    // Check identity before measuring or copying a potentially large payload.
    bool save(const Type& type, View view, const char* reason) {
        const auto& cb = type.second;
        prepare();
        if (!view.ids) return false;
        const auto& ids = *view.ids;
        if (ids.empty() || ids.size() < minimum(type)) return false;
        if (contains(type, view)) return false;
        const auto start = Clock::now();
        const auto size = cb.size(view);
        const size_t payload = size.payload;
        const size_t base = sizeof(Index) + ids.size() * sizeof(int32_t) +
                            (type.first == "session" ? 0 : sizeof(uint64_t) + type.first.size());
        if (size.metadata > SIZE_MAX - base) return false;
        const size_t metadata = base + size.metadata;
        bool denied = false;
        auto capture = [&](Index& entry, uint8_t* dst) {
            entry.type = &type;
            entry.ids = ids;
            entry.state = view.state;
            return cb.capture(view, dst);
        };
        ++serial_;
        const bool direct = bool(snapshots_);
        bool saved = !reason && store_.put(serial_, metadata, payload, capture, direct ? &denied : nullptr);
        if ((denied || reason) && direct) {
            saved = store_.put_external(serial_, metadata, payload, [&](Index& entry) {
                entry.type = &type;
                entry.ids = ids;
                entry.state = view.state;
                return snapshots_->publish<typename Store::Backing>(
                    image(entry, metadata, payload),
                    [&](uint8_t* dst, SessionLayout& layout) {
                        if (!cb.capture({view.ids, view.state, view.matched, true}, dst)) return false;
                        // Capture can finalize descriptor coordinates.
                        layout = cb.size({&entry.ids, entry.state}).layout;
                        return true;
                    }, 0, reason ? reason : (spill_policy_ ? "direct" : nullptr));
            });
        }
        if (saved && (cb.slots || cb.supersedes)) {
            // Visit in MRU order. A selection pins both buffers even if its
            // mapping leaves the index during a one-slot swap.
            std::vector<uint64_t> remove;
            size_t kept = 0;
            store_.visit([&](uint64_t key, const Index& old) {
                if (old.type != &type) return true;
                if ((key != serial_ && cb.supersedes &&
                     cb.supersedes(view, {&old.ids, old.state})) ||
                    (!spill_policy_ && cb.slots && kept >= cb.slots)) remove.push_back(key);
                else ++kept;
                return true;
            });
            for (auto key : remove) store_.erase(key);
            trim(type);
        }
        if (saved && !reason) report(denied ? "parked directly on SSD" : "parked", ids.size(), start);
        return saved;
    }

public:
    // Pin the chosen state while the backend validates the rest of the request
    // (e.g. image placeholders). Dropping a selection cancels the swap.
    class Selection {
        friend class UnifiedSessionCache;
        typename Store::Handle next_;
        const UnifiedSessionCache* owner_ = nullptr;
        const Type* type_ = nullptr;
        uint64_t key_ = 0;
        bool park_ = false;
        size_t matched_ = 0;
    public:
        Selection() = default;
        Selection(Selection&&) = default;
        Selection& operator=(Selection&&) = default;
        explicit operator bool() const { return bool(next_); }
        size_t matched() const { return matched_; }
        const Descriptor& state() const { return next_.index->state; }
    };

    Selection select(const Request& request, View live) {
        return select(lookup("session"), request, live);
    }
private:
    Selection select(const Type& type, const Request& request, View live) {
        prepare();
        const auto& cb = type.second;
        Selection result;
        result.owner_ = this;
        result.type_ = &type;
        const size_t current = live.ids ? cb.match(live, request) : 0;
        result.park_ = live.ids && current * 2 < live.ids->size();
        result.matched_ = current;
        store_.visit([&](uint64_t key, const Index& entry) {
            if (entry.type != &type) return true;
            const size_t n = cb.match({&entry.ids, entry.state}, request);
            if (n > entry.ids.size()) return true;
            if (n > result.matched_ && n - current >= (cb.minimum_gain ? cb.minimum_gain : minimum(type))) {
                result.matched_ = n;
                result.key_ = key;
            }
            return true;
        });
        if (result.key_) {
            if (snapshots_) snapshots_->matched(result.matched_);
            result.next_ = store_.get(result.key_);
            if (!result.next_) result.matched_ = current;
        }
        return result;
    }

public:
    bool commit(Selection selection, View live, bool keep = false) {
        if (selection.owner_ != this) return false;
        const auto& type = *selection.type_;
        const auto& cb = type.second;
        if (!selection) {
            if (selection.park_) save(type, live, nullptr);
            return false;
        }
        const auto start = Clock::now();
        const auto& next = selection.next_;
        // Keep the incoming mapping visible to admission while it is pinned.
        if (live.ids) save(type, live, nullptr);
        const auto& index = *next.index;
        cb.restore({&index.ids, index.state, selection.matched_, next.mapped}, next.data.get());
        trim(type);
        if (!keep && !persistent() && selection.matched_ * 2 >= index.ids.size()) store_.erase(selection.key_);
        report("restored", selection.matched_, start);
        return true;
    }

    bool get(const std::string& name, const Request& request) {
        return commit(select(lookup(name), request, {}), {}, true);
    }
    bool get(const Request& request, View live) { return commit(select(request, live), live); }
};
} // namespace strata::core
