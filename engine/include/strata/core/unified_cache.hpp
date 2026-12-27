#pragma once

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <functional>
#include <list>
#include <memory>
#include <type_traits>

namespace strata::core {

// Single owner thread, as in the serve loop. Handles may be released on any thread.
// Index is backend metadata. Only the backend knows how to interpret the bytes.
template<class Index>
class UnifiedCache {
public:
    using Key = uint64_t;
    using Admission = std::function<bool(size_t)>;
    // Optional external copy. Its owner decides which snapshots still exist.
    struct Backing {
        std::function<bool()> available;
        std::function<bool(uint8_t*, size_t)> load;
        std::function<void()> release;
    };
    struct Handle {
        std::shared_ptr<const Index> index;
        std::shared_ptr<const uint8_t[]> data;
        size_t size = 0;
        explicit operator bool() const { return bool(data); }
    };

    explicit UnifiedCache(size_t ram, Admission admit = {})
        : limit_(ram), admit_(std::move(admit)) {}
    UnifiedCache(const UnifiedCache&) = delete;
    UnifiedCache& operator=(const UnifiedCache&) = delete;

    using Publish = std::function<Backing(const Handle&)>;
    void on_capture(Publish publish) { publish_ = std::move(publish); }

    // Called after the owner completes publication, before prefix selection.
    void refresh() {
        for (auto i = entries_.begin(); i != entries_.end();) {
            if (i->backing.available && !i->backing.available()) {
                i->backing = {};
                if (!i->value.data) {
                    i = entries_.erase(i);
                    ++evictions_;
                    continue;
                }
            }
            ++i;
        }
    }
    size_t resident() const { return used_->load(); }
    size_t size() const { return entries_.size(); }
    size_t evictions() const { return evictions_; }

    void clear() {
        for (auto& e : entries_) release(e);
        entries_.clear();
    }

    // No reentry from callbacks. Scan newest first without reading any SSD payload.
    template<class Visit> void visit(Visit fn) const {
        for (const auto& e : entries_) if (!fn(e.key, *e.value.index)) break;
    }

    // Charge metadata (including its dynamic allocations) and payload before capture.
    // A failed replacement leaves the old mapping intact.
    template<class Capture>
    bool put(Key key, size_t metadata, size_t bytes, Capture capture) {
        if (!bytes || metadata < sizeof(Index) || metadata > limit_ ||
            bytes > limit_ - metadata || !make_room(metadata + bytes, key)) return false;
        auto index = allocate<Index>(metadata);
        auto data = allocate<uint8_t[]>(bytes);
        if (!index || !data || !capture(*index, data.get())) return false;
        std::list<Entry> pending;
        pending.push_front({key, {std::move(index), std::move(data), bytes}, metadata});
        erase(key);
        entries_.splice(entries_.begin(), pending);
        auto& entry = entries_.front();
        if (publish_) entry.backing = publish_(entry.value);
        return true;
    }

    Handle get(Key key) {
        auto it = find(key);
        if (it == entries_.end()) return {};
        auto& value = it->value;
        if (!value.data) {
            if (!make_room(value.size, key)) return {};
            auto data = allocate<uint8_t[]>(value.size);
            if (!data) return {};
            if (!it->backing.load || !it->backing.load(data.get(), value.size)) {
                erase(key);
                return {};
            }
            it->backing = {}; // transient external copy consumed
            value.data = std::move(data);
        }
        entries_.splice(entries_.begin(), entries_, it);
        return value;
    }

    void erase(Key key) {
        auto it = find(key);
        if (it != entries_.end()) {
            release(*it);
            entries_.erase(it);
        }
    }

private:
    struct Entry {
        Key key;
        Handle value;
        size_t metadata;
        Backing backing{};
    };
    size_t limit_, evictions_ = 0;
    Publish publish_;
    Admission admit_;
    std::shared_ptr<std::atomic<size_t>> used_ = std::make_shared<std::atomic<size_t>>(0);
    std::list<Entry> entries_;
    template<class T> std::shared_ptr<T> allocate(size_t bytes) {
        using Element = std::remove_extent_t<T>;
        Element* p;
        if constexpr (std::is_array_v<T>) p = new (std::nothrow) Element[bytes];
        else p = new (std::nothrow) Element();
        if (!p) return {};
        *used_ += bytes;
        return std::shared_ptr<T>(p, [used = used_, bytes](Element* ptr) {
            if constexpr (std::is_array_v<T>) delete[] ptr;
            else delete ptr;
            *used -= bytes;
        });
    }
    auto find(Key key) {
        return std::find_if(entries_.begin(), entries_.end(), [key](const Entry& e){ return e.key == key; });
    }
    // Glimmer #11421: LRU, with the incoming restore charged until its
    // handle dies (eed02329c). The physical RAM probe already sees it.
    bool make_room(size_t need, Key protect) {
        size_t reclaimable = 0;
        for (const auto& e : entries_) {
            if (e.key != protect && e.value.index.use_count() == 1 && e.value.data.use_count() <= 1)
                reclaimable += e.metadata + (e.value.data ? e.value.size : 0);
        }
        if (resident() - reclaimable > limit_ - need) return false;
        while (resident() > limit_ - need || (admit_ && !admit_(need))) {
            auto victim = entries_.end();
            // Demote backed objects before dropping the oldest metadata.
            for (auto i = entries_.end(); i != entries_.begin();) {
                --i;
                if (i->key == protect || i->value.index.use_count() > 1 || i->value.data.use_count() > 1) continue;
                if (victim == entries_.end()) victim = i;
                if (i->value.data) { victim = i; break; }
            }
            if (victim == entries_.end()) return false;
            if (victim->value.data && victim->backing.load) victim->value.data.reset();
            else {
                release(*victim);
                entries_.erase(victim);
                ++evictions_;
            }
        }
        return true;
    }
    static void release(Entry& e) {
        if (e.backing.release) e.backing.release();
    }
};
} // namespace strata::core
