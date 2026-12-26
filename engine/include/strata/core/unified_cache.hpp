#pragma once

#include "strata/core/spill_storage.hpp" // Qwen's locked, process-local SpillNamespace
#include <atomic>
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
    size_t resident() const { return used_->load(); }
    size_t disk_bytes() const { return disk_used_; }
    size_t size() const { return entries_.size(); }
    size_t evictions() const { return evictions_; }

    // No reentry from callbacks. Scan newest first without reading any SSD payload.
    template<class Visit> void visit(Visit fn) const {
        for (const auto& e : entries_) if (!fn(e.key, *e.value.index)) break;
    }

    // Charge metadata (including its dynamic allocations) and payload before capture.
    // A failed replacement leaves the old mapping intact.
    template<class Capture>
    bool put(Key key, size_t metadata, size_t bytes, Capture capture) {
        flush();
        if (!bytes || metadata < sizeof(Index) || metadata > limit_ || bytes > limit_ - metadata ||
            !make_room(metadata + bytes, key)) return false;
        auto index = allocate<Index>(metadata);
        auto data = allocate<uint8_t[]>(bytes);
        if (!index || !data || !capture(*index, data.get())) return false;
        std::list<Entry> pending;
        pending.push_front({key, {std::move(index), std::move(data), bytes}});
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
            if (!make_room(value.size, key)) return {};
            auto data = allocate<uint8_t[]>(value.size);
            if (!data) return {};
            std::ifstream in(it->file, std::ios::binary);
            if (!in.read(reinterpret_cast<char*>(data.get()), value.size) ||
                in.peek() != EOF || checksum(data.get(), value.size) != it->sum) {
                in.close();
                erase(key);
                return {};
            }
            value.data = std::move(data);
        }
        entries_.splice(entries_.begin(), entries_, it);
        return value;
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
            e.sum = writer_.get();
        } catch (...) {
            unlink_file(e); // RAM remains usable after a failed write
        }
        writing_ = nullptr;
    }

private:
    struct Entry {
        Key key;
        Handle value;
        std::filesystem::path file{};
        uint64_t sum = 0;
    };
    size_t limit_, disk_limit_ = 0, disk_used_ = 0, evictions_ = 0;
    Admission admit_;
    std::shared_ptr<std::atomic<size_t>> used_ = std::make_shared<std::atomic<size_t>>(0);
    SpillNamespace space_;
    std::list<Entry> entries_;
    Entry* writing_ = nullptr;
    std::future<uint64_t> writer_; // joins before entries and namespace are destroyed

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
    bool make_room(size_t need, Key protect) {
        while (resident() > limit_ - need || (admit_ && !admit_(need))) {
            auto victim = entries_.end();
            // Demote backed objects before dropping the oldest metadata.
            for (auto i = entries_.end(); i != entries_.begin();) {
                --i;
                if (i->key == protect || i->value.data.use_count() > 1) continue;
                if (victim == entries_.end()) victim = i;
                if (i->value.data) { victim = i; break; }
            }
            if (victim == entries_.end()) return false;
            if (victim->value.data && !victim->file.empty()) victim->value.data.reset();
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
        if (e.file.empty()) return;
        std::error_code ec;
        std::filesystem::remove(e.file, ec);
        if (!ec) disk_used_ -= e.value.size;
        e.file.clear();
    }
    void backup(Entry& e) {
        const size_t n = e.value.size;
        if (n > disk_limit_) return;
        for (auto i = entries_.end(); disk_used_ > disk_limit_ - n && i != entries_.begin();) {
            --i;
            if (i->file.empty()) continue;
            unlink_file(*i);
            if (!i->value.data) { i = entries_.erase(i); ++evictions_; }
        }
        if (disk_used_ > disk_limit_ - n) return;
        e.file = space_.dir() / (std::to_string(e.key) + ".blob");
        disk_used_ += n;
        writing_ = &e;
        try {
            writer_ = std::async(std::launch::async, [file=e.file, data=e.value.data, n] {
                spill_detail::lower_thread_priority();
                std::ofstream out;
                out.exceptions(std::ios::failbit | std::ios::badbit);
                out.open(file, std::ios::binary);
                out.write(reinterpret_cast<const char*>(data.get()), n);
                out.close();
                return checksum(data.get(), n);
            });
        } catch (...) {
            unlink_file(e);
            writing_ = nullptr;
        }
    }
};
} // namespace strata::core
