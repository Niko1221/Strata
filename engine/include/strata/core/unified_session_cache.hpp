#pragma once

#include "strata/core/unified_cache.hpp"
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
    };

private:
    const Callbacks callbacks_;
    struct Index {
        Tokens ids;
        Descriptor state;
    };
    using Store = UnifiedCache<Index>;
    using Clock = std::chrono::steady_clock;
    Store store_;
    uint64_t serial_ = 0;
    size_t minimum_;
    bool persistent_ = false;

    void report(const char* action, size_t count, Clock::time_point start) const {
        const double ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
        std::fprintf(stderr, "[cache] conversation cache: %s %zu tokens in %.1f ms; parked=%zu bytes=%zu evictions=%zu\n",
                     action, count, ms, store_.size(), store_.resident(), store_.evictions());
    }

public:
    UnifiedSessionCache(size_t ram, size_t minimum, Callbacks callbacks,
                        typename Store::Admission admit = {},
                        const std::filesystem::path& directory = {}, size_t disk = 0)
        : callbacks_(std::move(callbacks)), store_(ram, std::move(admit)), minimum_(minimum) {
        if (!callbacks_.live || !callbacks_.match || !callbacks_.measure ||
            !callbacks_.capture || !callbacks_.restore)
            throw std::invalid_argument("Incomplete session cache callbacks");
        if (disk && !directory.empty()) {
            std::string error;
            if (!store_.enable_disk(directory, disk, error))
                std::fprintf(stderr, "[cache] SSD cache disabled: %s\n", error.c_str());
        }
    }

    using Backing = typename Store::Backing;
    void configure(size_t slots, size_t disk, bool persistent, std::function<Backing(View)> codec,
                   typename Store::Admission temporary = {}) {
        persistent_ = persistent;
        store_.configure(slots, disk, [codec=std::move(codec)](const Index& e) {
            return codec({&e.ids, e.state});
        }, persistent && disk ? std::move(temporary) : typename Store::Admission{});
    }

    void saw_prompt(int64_t tokens, double ms) { store_.cost().saw_prompt(tokens, ms); }

    size_t size() const { return store_.size(); }
    size_t resident() const { return store_.resident(); }
    size_t disk_bytes() const { return store_.disk_bytes(); }
    size_t evictions() const { return store_.evictions(); }
    void flush() { store_.flush(); }
    void clear() { store_.clear(); }
    template<class Fn> void visit(Fn fn) const {
        store_.visit([&](uint64_t, const Index& e) { return fn(View{&e.ids, e.state}); });
    }
    template<class Fn> bool reclaim(Fn eligible) {
        return store_.reclaim([&](const Index& e) { return eligible(View{&e.ids, e.state}); });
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

    bool adopt(View view, size_t payload, Backing backing) {
        if (!view.ids || contains(view)) return false;
        const size_t metadata = sizeof(Index) + view.ids->size() * sizeof(int32_t) +
            (callbacks_.metadata ? callbacks_.metadata(view) : 0);
        return store_.adopt(++serial_, metadata, payload, {*view.ids, view.state}, std::move(backing));
    }

    // Delay sizing and capture until after the cheap checks. An image request
    // can reach both the match and prefill hooks for the same live snapshot.
    bool park(bool persist_live = false) {
        const auto view = callbacks_.live();
        if (!view.ids) return false;
        const auto& ids = *view.ids;
        if (ids.empty() || ids.size() < minimum_) return false;
        if (contains(view)) return false;
        const auto start = Clock::now();
        const auto payload = callbacks_.measure(view);
        const size_t metadata = sizeof(Index) + ids.size() * sizeof(int32_t) +
            (callbacks_.metadata ? callbacks_.metadata(view) : 0);
        if (persist_live && (!persistent_ || payload > SIZE_MAX - metadata ||
            !store_.cost().worth(ids.size(), metadata + payload))) return false;
        const bool saved = store_.put(++serial_, metadata, payload, [&](Index& entry, uint8_t* dst) {
            entry.ids = ids;
            entry.state = view.state;
            return callbacks_.capture(view, dst);
        }, persist_live);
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
        Selection result;
        const auto live = callbacks_.live();
        const size_t current = live.ids ? callbacks_.match(live, request) : 0;
        result.park_ = live.ids && current * 2 < live.ids->size();
        result.matched_ = current;
        store_.visit([&](uint64_t key, const Index& entry) {
            const size_t n = callbacks_.match({&entry.ids, entry.state}, request);
            if (n > result.matched_ && n - current >= minimum_) {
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
        if (!keep && !persistent_ && selection.matched_ * 2 >= index.ids.size()) store_.erase(selection.key_);
        else store_.finish_swap(selection.key_);
        report("restored", selection.matched_, start);
        return true;
    }

    bool resume(const Request& request) { return commit(select(request)); }
};
} // namespace strata::core
