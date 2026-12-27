#pragma once

#include "strata/core/unified_cache.hpp"
#include "strata/core/host_ram_budget.hpp"
#include "strata/core/session_cache_options.hpp"
#include "strata/core/session_snapshots.hpp"
#include <chrono>
#include <cstdio>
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
    };
    struct Callbacks {
        std::function<View()> live;
        std::function<size_t(View, const Request&)> match;
        std::function<size_t(View)> measure;
        std::function<bool(View, uint8_t*)> capture;
        std::function<void(View, const uint8_t*)> restore;
        // Dynamic descriptor storage and identity beyond the token sequence.
        std::function<size_t(View)> metadata;
        std::function<bool(View, View)> same;
        std::function<bool(View, View)> supersedes;
        size_t slots = 0;
        size_t minimum_gain = 0; // zero inherits the parking minimum
    };

private:
    const Callbacks callbacks_;
    struct Index {
        Tokens ids;
        Descriptor state;
    };
    using Store = UnifiedCache<Index>;
    using Clock = std::chrono::steady_clock;
    // Backing handles in the store borrow the writer until teardown.
    std::unique_ptr<SessionSnapshots> snapshots_;
    Store store_;
    void prepare() {
        if (snapshots_) {
            snapshots_->drain();
            store_.refresh();
        }
    }
    uint64_t serial_ = 0;
    size_t minimum_;
    void report(const char* action, size_t count, Clock::time_point start) const {
        const double ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
        std::fprintf(stderr, "[cache] conversation cache: %s %zu tokens in %.1f ms; parked=%zu bytes=%zu evictions=%zu\n",
                     action, count, ms, store_.size(), store_.resident(), store_.evictions());
    }

public:
    UnifiedSessionCache(size_t ram, size_t minimum, Callbacks callbacks,
                        typename Store::Admission admit = {})
        : callbacks_(std::move(callbacks)), store_(ram, std::move(admit)), minimum_(minimum) {
        if (!callbacks_.live || !callbacks_.match || !callbacks_.measure ||
            !callbacks_.capture || !callbacks_.restore)
            throw std::invalid_argument("Incomplete session cache callbacks");
    }

    using Identity = SessionFileIdentity;
    using Layout = std::function<SessionLayout(const Descriptor&)>;

    UnifiedSessionCache(const SessionCacheOptions& options, SessionFileIdentity identity,
                        Callbacks callbacks, Layout layout,
                        HostRamBudget (*probe)() = probe_host_ram_budget, size_t minimum = 1024)
        : UnifiedSessionCache(size_t(options.conversation_cache_mib) << 20, minimum, std::move(callbacks),
              [probe, floor=uint64_t(options.conversation_cache_min_free_mib) << 20](size_t n) {
                  const auto free_bytes = probe().usable_budget_bytes;
                  return free_bytes >= floor && free_bytes - floor >= n;
              }) {
        options.validate_cache_options();
        if (!options.conversation_cache_disk_mib) return;
        snapshots_ = std::make_unique<SessionSnapshots>(identity);
        std::string error;
        if (!snapshots_->open(options.conversation_cache_dir, size_t(options.conversation_cache_disk_mib) << 20, error)) {
            std::fprintf(stderr, "[cache] SSD cache disabled: %s\n", error.c_str());
            snapshots_.reset();
            return;
        }
        store_.on_capture([snapshots=snapshots_.get(), layout=std::move(layout)](const typename Store::Handle& h) {
            return snapshots->publish<typename Store::Backing>(
                {h.index->ids, layout(h.index->state), h.data, h.size});
        });
    }
    size_t size() const { return store_.size(); }
    size_t resident() const { return store_.resident(); }
    size_t evictions() const { return store_.evictions(); }
    void clear() { prepare(); store_.clear(); }
    template<class Fn> void visit(Fn fn) const {
        store_.visit([&](uint64_t, const Index& e) { return fn(View{&e.ids, e.state}); });
    }
    bool contains(View view) const {
        bool found = false;
        store_.visit([&](uint64_t, const Index& entry) {
            found = entry.ids == *view.ids && (!callbacks_.same ||
                callbacks_.same(view, {&entry.ids, entry.state}));
            return !found;
        });
        return found;
    }

    // Delay sizing and capture until after the cheap checks. An image request
    // can reach both the match and prefill hooks for the same live snapshot.
    bool park() {
        prepare();
        const auto view = callbacks_.live();
        if (!view.ids) return false;
        const auto& ids = *view.ids;
        if (ids.empty() || ids.size() < minimum_) return false;
        if (contains(view)) return false;
        const auto start = Clock::now();
        const auto payload = callbacks_.measure(view);
        const size_t metadata = sizeof(Index) + ids.size() * sizeof(int32_t) +
            (callbacks_.metadata ? callbacks_.metadata(view) : 0);
        const bool saved = store_.put(++serial_, metadata, payload, [&](Index& entry, uint8_t* dst) {
            entry.ids = ids;
            entry.state = view.state;
            return callbacks_.capture(view, dst);
        });
        if (saved && (callbacks_.slots || callbacks_.supersedes)) {
            // Visit in MRU order. A selection pins both buffers even if its
            // mapping leaves the index during a one-slot swap.
            std::vector<uint64_t> remove;
            size_t kept = 0;
            store_.visit([&](uint64_t key, const Index& old) {
                if ((key != serial_ && callbacks_.supersedes &&
                     callbacks_.supersedes(view, {&old.ids, old.state})) ||
                    (callbacks_.slots && kept >= callbacks_.slots)) remove.push_back(key);
                else ++kept;
                return true;
            });
            for (auto key : remove) store_.erase(key);
        }
        if (saved) report("parked", ids.size(), start);
        return saved;
    }

    // Pin the chosen state while the backend validates the rest of the request
    // (e.g. image placeholders). Dropping a selection cancels the swap.
    class Selection {
        friend class UnifiedSessionCache;
        typename Store::Handle next_;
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

    Selection select(const Request& request) {
        prepare();
        Selection result;
        const auto live = callbacks_.live();
        const size_t current = live.ids ? callbacks_.match(live, request) : 0;
        result.park_ = live.ids && current * 2 < live.ids->size();
        result.matched_ = current;
        store_.visit([&](uint64_t key, const Index& entry) {
            const size_t n = callbacks_.match({&entry.ids, entry.state}, request);
            if (n > result.matched_ && n - current >= (callbacks_.minimum_gain ? callbacks_.minimum_gain : minimum_)) {
                result.matched_ = n;
                result.key_ = key;
            }
            return true;
        });
        if (result.key_) {
            result.next_ = store_.get(result.key_);
            if (!result.next_) result.matched_ = current;
        }
        return result;
    }

    bool commit(Selection selection, bool keep = false) {
        if (!selection) {
            if (selection.park_) park();
            return false;
        }
        const auto start = Clock::now();
        const auto& next = selection.next_;
        // Keep the incoming mapping visible to admission while it is pinned.
        park();
        const auto& index = *next.index;
        callbacks_.restore({&index.ids, index.state, selection.matched_}, next.data.get());
        if (!keep && selection.matched_ * 2 >= index.ids.size()) store_.erase(selection.key_);
        report("restored", selection.matched_, start);
        return true;
    }

    bool resume(const Request& request) { return commit(select(request)); }
};
} // namespace strata::core
