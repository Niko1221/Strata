#pragma once

#include "strata/core/spill_common.hpp"
#include <atomic>
#include <chrono>
#include <fstream>
#include <functional>
#include <future>
#include <memory>
#include <type_traits>
#include <list>

namespace strata::core {

// Single owner thread, as in the serve loop. Handles may be released on any thread.
// Index is backend metadata. Only the backend knows how to interpret the bytes.
template<class Index>
class UnifiedCache {
public:
    using Key = uint64_t;
    using Admission = std::function<bool(size_t)>;
    // Optional backend codec for existing snapshot formats. Only write runs
    // on the worker. Read-only peer files have no remove callback.
    struct Backing {
        size_t bytes = 0;
        std::function<bool(const uint8_t*)> write;
        std::function<bool(uint8_t*)> read;
        std::function<bool()> remove;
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

    bool enable_disk(const std::filesystem::path& root, size_t bytes, std::string& error) {
        if (!bytes || disk_limit_ || !space_.open(root, error)) return false;
        disk_limit_ = bytes;
        return true;
    }
    void configure(size_t slots, size_t disk, std::function<Backing(const Index&)> codec,
                   Admission temporary = {}) {
        temporary_ = disk && codec ? std::move(temporary) : Admission{};
        slots_ = slots;
        disk_limit_ = disk;
        codec_ = std::move(codec);
    }

    // Register a validated index without reading its payload.
    bool adopt(Key key, size_t metadata, size_t bytes, Index index, Backing backing) {
        if (!backing.read || !bytes || metadata < sizeof(Index) || metadata > limit_ ||
            (!temporary_ && bytes > limit_ - metadata) || backing.bytes > disk_limit_ - disk_used_ ||
            metadata > limit_ - resident() || find(key) != entries_.end()) return false;
        auto saved = allocate<Index>(metadata);
        if (!saved) return false;
        *saved = std::move(index);
        entries_.push_back({key, {std::move(saved), {}, bytes}, metadata, std::move(backing)});
        disk_used_ += entries_.back().backing.bytes;
        return true;
    }
    size_t resident() const { return used_->load(); }
    size_t disk_bytes() const { return disk_used_; }
    size_t size() const { return entries_.size(); }
    size_t evictions() const { return evictions_; }

    void clear() {
        flush();
        for (auto& e : entries_) unlink_file(e);
        entries_.clear();
    }

    // Reclaim one resident payload for an engine-side allocation. A valid
    // backing keeps the index searchable even after its RAM is returned.
    template<class Eligible> bool reclaim(Eligible eligible) {
        flush();
        for (auto it = entries_.end(); it != entries_.begin();) {
            --it;
            if (it->value.data.use_count() != 1 || it->value.index.use_count() != 1 ||
                !eligible(*it->value.index)) continue;
            if (it->backing.read) it->value.data.reset();
            else { unlink_file(*it); entries_.erase(it); ++evictions_; }
            return true;
        }
        return false;
    }

    // No reentry from callbacks. Scan newest first without reading any SSD payload.
    template<class Visit> void visit(Visit fn) const {
        for (const auto& e : entries_) if (!fn(e.key, *e.value.index)) break;
    }

    // Charge metadata (including its dynamic allocations) and payload before capture.
    // A failed replacement leaves the old mapping intact.
    template<class Capture>
    bool put(Key key, size_t metadata, size_t bytes, Capture capture, bool force_disk = false) {
        flush();
        if (!bytes || metadata < sizeof(Index) || metadata > limit_ || bytes > SIZE_MAX - metadata) return false;
        const size_t need = metadata + bytes;
        const bool direct = force_disk || need > limit_ ||
            (temporary_ && admit_ && !admit_(need)) || !make_room(need, key);
        // Only the index stays resident. Never replace a live key before a
        // successful write, or evict unrelated RAM slots for staging.
        if (direct && (!temporary_ || bytes > disk_limit_ || find(key) != entries_.end() ||
                       !temporary_(need) || !make_room(metadata, key, true))) return false;
        auto index = allocate<Index>(metadata);
        auto data = allocate<uint8_t[]>(bytes);
        if (!index || !data || !capture(*index, data.get())) return false;
        std::list<Entry> pending;
        pending.push_front({key, {std::move(index), std::move(data), bytes}, metadata});
        if (direct) {
            auto& e = pending.front();
            backup(e);
            flush();
            if (!e.backing.read) return false;
            e.value.data.reset();
            entries_.splice(entries_.begin(), pending);
            return true;
        }
        erase(key);
        entries_.splice(entries_.begin(), pending);
        backup(entries_.front());
        return true;
    }

    Handle get(Key key) {
        auto it = find(key);
        if (it == entries_.end()) return {};
        auto& value = it->value;
        if (!value.data) {
            flush();
            const bool transient = value.size > limit_ - it->metadata ||
                (temporary_ && admit_ && !admit_(value.size)) || !make_room(value.size, key);
            if (transient && (!temporary_ || !temporary_(value.size))) return {};
            // A transient restore belongs to the caller only. The index pins
            // its mapping while the outgoing session is parked.
            auto data = transient ? std::shared_ptr<uint8_t[]>(new (std::nothrow) uint8_t[value.size])
                                  : allocate<uint8_t[]>(value.size);
            if (!data) return {};
            const auto start = Clock::now();
            if (!it->backing.read || !it->backing.read(data.get())) {
                erase(key);
                return {};
            }
            cost_.saw_read(value.size, elapsed(start));
            if (transient) {
                entries_.splice(entries_.begin(), entries_, it);
                return {value.index, std::move(data), value.size};
            }
            value.data = std::move(data);
        }
        entries_.splice(entries_.begin(), entries_, it);
        return value;
    }

    // During a swap the incoming handle is charged but does not take an
    // outgoing slot. Drop its resident copy if the swap filled the last slot.
    void finish_swap(Key key) {
        if (!slots_) return;
        const auto it = find(key);
        if (it == entries_.end() || !it->value.data) return;
        size_t n = 0;
        for (const auto& e : entries_) if (e.value.data) ++n;
        if (n <= slots_) return;
        if (it->backing.read) it->value.data.reset();
        else erase(key);
    }

    void erase(Key key) {
        flush();
        auto it = find(key);
        if (it != entries_.end()) {
            unlink_file(*it);
            entries_.erase(it);
        }
    }

    // One outstanding backup. Drain before changing the index or reclaiming RAM.
    void flush() {
        if (!writer_.valid()) return;
        auto& e = *writing_;
        try {
            const auto ms = writer_.get();
            if (ms < 0) unlink_file(e);
            else cost_.saw_write(e.value.size, ms);
        } catch (...) {
            unlink_file(e); // RAM remains usable after a failed write
        }
        writing_ = nullptr;
    }

    SpillCost& cost() { return cost_; }

private:
    using Clock = std::chrono::steady_clock;
    static double elapsed(Clock::time_point start) {
        return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
    }
    SpillCost cost_;
    struct Entry {
        Key key;
        Handle value;
        size_t metadata;
        Backing backing{};
    };
    size_t limit_, disk_limit_ = 0, disk_used_ = 0, evictions_ = 0;
    size_t slots_ = 0;
    std::function<Backing(const Index&)> codec_;
    Admission admit_, temporary_;
    std::shared_ptr<std::atomic<size_t>> used_ = std::make_shared<std::atomic<size_t>>(0);
    SpillNamespace space_;
    std::list<Entry> entries_;
    Entry* writing_ = nullptr;
    std::future<double> writer_; // joins before entries and namespace are destroyed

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
    bool make_room(size_t need, Key protect, bool index_only = false) {
        // A restore can pin the only payload that would make this put fit.
        // Preserve unrelated SSD entries when eviction cannot possibly help.
        if (resident() > limit_ - need) {
            size_t pinned = 0;
            for (const auto& e : entries_) {
                if (e.key == protect || e.value.index.use_count() > 1 || e.value.data.use_count() > 1)
                    pinned += e.metadata + (e.value.data ? e.value.size : 0);
            }
            if (pinned > limit_ - need) return false;
        }
        auto slots_full = [&] {
            if (index_only || !slots_) return false;
            size_t n = 0;
            for (const auto& e : entries_)
                if (e.key != protect && e.value.data && e.value.data.use_count() == 1) ++n;
            return n >= slots_;
        };
        while (resident() > limit_ - need || slots_full() || (!index_only && admit_ && !admit_(need))) {
            auto victim = entries_.end();
            // Demote backed objects before dropping the oldest metadata.
            for (auto i = entries_.end(); i != entries_.begin();) {
                --i;
                if (i->key == protect || i->value.index.use_count() > 1 || i->value.data.use_count() > 1) continue;
                if (victim == entries_.end()) victim = i;
                if (i->value.data) { victim = i; break; }
            }
            if (victim == entries_.end()) return false;
            if (victim->value.data && victim->backing.read) victim->value.data.reset();
            else {
                unlink_file(*victim);
                entries_.erase(victim);
                ++evictions_;
            }
        }
        return true;
    }
    static uint64_t checksum(const uint8_t* p, size_t n) {
        uint64_t sum = 14695981039346656037ull;
        for (size_t i = 0; i < n; ++i) sum = (sum ^ p[i]) * 1099511628211ull;
        return sum;
    }
    void unlink_file(Entry& e) {
        auto& b = e.backing;
        if (!b.remove || b.remove()) disk_used_ -= b.bytes;
        b = {};
    }
    Backing raw_file(const Entry& e) {
        const auto file = space_.dir() / (std::to_string(e.key) + ".blob");
        const size_t n = e.value.size;
        auto sum = std::make_shared<uint64_t>(0);
        return {n, [file, n, sum](const uint8_t* data) {
            std::ofstream out(file, std::ios::binary);
            out.write(reinterpret_cast<const char*>(data), n);
            out.close();
            *sum = checksum(data, n);
            return bool(out);
        }, [file, n, sum](uint8_t* data) {
            std::ifstream in(file, std::ios::binary);
            return in.read(reinterpret_cast<char*>(data), n) && in.peek() == EOF &&
                   checksum(data, n) == *sum;
        }, [file] {
            std::error_code ec;
            std::filesystem::remove(file, ec);
            return !ec;
        }};
    }
    void backup(Entry& e) {
        if (!disk_limit_) return;
        auto b = codec_ ? codec_(*e.value.index) : raw_file(e);
        if (!b.write || !b.read || !b.bytes || b.bytes > disk_limit_) return;
        for (auto i = entries_.end(); disk_used_ > disk_limit_ - b.bytes && i != entries_.begin();) {
            --i;
            if (!i->backing.bytes || i->value.index.use_count() > 1 || i->value.data.use_count() > 1) continue;
            unlink_file(*i);
            if (!i->value.data) { i = entries_.erase(i); ++evictions_; }
        }
        if (disk_used_ > disk_limit_ - b.bytes) return;
        disk_used_ += b.bytes;
        e.backing = std::move(b);
        writing_ = &e;
        try {
            writer_ = std::async(std::launch::async, [write=e.backing.write, data=e.value.data] {
                spill_detail::lower_thread_priority();
                const auto start = Clock::now();
                return write(data.get()) ? elapsed(start) : -1.0;
            });
        } catch (...) {
            unlink_file(e);
            writing_ = nullptr;
        }
    }
};
} // namespace strata::core
