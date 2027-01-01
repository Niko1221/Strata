// engine/src/glimmer/glimmer_lines.hpp - the --serve line reader: requests in order, control lines at once (no GPU, tested by glimmer_protocol_tests)
#pragma once

#include "glimmer_protocol.hpp"

#include <algorithm>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <iostream>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace strata::glimmer {

/// STOP, BSTOP <slot> and BYIELD <slot> are never queued: they act on the request whose line came before them (STOP: the latest one;
/// BSTOP: the slot's latest BGEN; BYIELD: the latest request, when it reads solo or into that slot) and are dropped when that one is
/// over. So none of them can reach, or be answered to, another client's request. Only without ids a BGEN that is refused gives its
/// slot back to the one still running there, for a caller that knows its requests by their slot alone.
class Lines {
public:
    static std::shared_ptr<Lines> start() {
        auto lines = std::make_shared<Lines>();
        std::thread([lines] { lines->read(); }).detach();
        return lines;
    }
    bool next(std::string& out, uint64_t& seq) {
        std::unique_lock<std::mutex> lk(m_);
        cv_.wait(lk, [this] { return !q_.empty() || eof_ || quit_seen_; });
        return pop(out, seq);
    }
    bool try_next(std::string& out, uint64_t& seq, bool& out_eof) {
        std::lock_guard<std::mutex> lk(m_);
        out_eof = q_.empty() && (eof_ || quit_seen_);
        return pop(out, seq);
    }
    /// The request was told to stop.
    bool ended(uint64_t seq) {
        std::lock_guard<std::mutex> lk(m_);
        return ended_.count(seq) != 0;
    }
    /// A newer request with an id came while this one still held the control lines: its owner is gone.
    bool superseded(uint64_t seq) {
        std::lock_guard<std::mutex> lk(m_);
        return newest_with_id_ > seq;
    }
    int yield_slot(uint64_t seq) {
        std::lock_guard<std::mutex> lk(m_);
        const auto it = yield_.find(seq);
        return it == yield_.end() ? -1 : it->second;
    }
    void over(uint64_t seq) {
        std::lock_guard<std::mutex> lk(m_);
        live_.erase(seq);
        ended_.erase(seq);
        yield_.erase(seq);
        for (auto& s : slot_open_) {
            auto& v = s.second.open;
            v.erase(std::remove(v.begin(), v.end(), seq), v.end());
        }
    }
    void take(const std::string& line) {
        std::lock_guard<std::mutex> lk(m_);
        int slot = -1;
        if (line == "STOP") {
            if (live_.count(last_)) ended_.insert(last_);
        } else if (std::sscanf(line.c_str(), "BSTOP %d", &slot) == 1) {
            const auto it = slot_open_.find(slot);
            if (it != slot_open_.end() && !it->second.open.empty()) ended_.insert(it->second.open.back());
        } else if (is_byield_command(line)) {   // never queued: it is not a request, and gets no answer of its own (#11186)
            if (std::sscanf(line.c_str(), "BYIELD %d", &slot) == 1 && slot >= 0 && live_.count(last_) && (last_slot_ < 0 || last_slot_ == slot)) {
                yield_[last_] = slot;
            }
        } else {
            const bool solo = line.rfind("GEN ", 0) == 0;
            const bool batch = std::sscanf(line.c_str(), "BGEN %d", &slot) == 1;
            const uint64_t seq = ++seq_;
            if (solo || batch) {
                last_ = seq;
                last_slot_ = solo ? -1 : slot;
                live_.insert(seq);
                const bool with_id = request_id(line) >= 0;
                if (with_id) newest_with_id_ = seq;
                if (batch) {
                    SlotOpen& s = slot_open_[slot];
                    if (with_id || s.with_id) s.open.clear();
                    s.with_id = with_id;
                    s.open.push_back(seq);
                }
            }
            if (line == "QUIT") quit_seen_ = true;
            q_.emplace_back(line, seq);
        }
        cv_.notify_all();
    }
    /// The `rid=` of a request line, -1 without one.
    static long long request_id(const std::string& line) {
        const size_t at = line.find(" rid=");
        return at == std::string::npos ? -1 : std::strtoll(line.c_str() + at + 5, nullptr, 10);
    }

private:
    bool pop(std::string& out, uint64_t& seq) {
        if (q_.empty()) return false;
        out = std::move(q_.front().first);
        seq = q_.front().second;
        q_.pop_front();
        return true;
    }
    void read() {
        std::string line;
        while (std::getline(std::cin, line)) {
            while (!line.empty() && (line.back() == '\r' || line.back() == '\n')) line.pop_back();
            take(line);
            if (line == "QUIT") return;
        }
        {
            std::lock_guard<std::mutex> lk(m_);
            eof_ = true;
        }
        cv_.notify_all();
    }
    std::mutex m_;
    std::condition_variable cv_;
    std::deque<std::pair<std::string, uint64_t>> q_;
    std::set<uint64_t> live_, ended_;
    std::map<uint64_t, int> yield_;
    struct SlotOpen {
        std::vector<uint64_t> open;   // the slot's requests that are not over, oldest first; BSTOP acts on the last one
        bool with_id = false;
    };
    std::map<int, SlotOpen> slot_open_;
    uint64_t seq_ = 0, last_ = 0, newest_with_id_ = 0;
    int last_slot_ = -1;
    bool eof_ = false;
    bool quit_seen_ = false;
};

} // namespace strata::glimmer
