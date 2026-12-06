#pragma once

// A single ordered reader. It owns at most depth requests and uses the same
// slabs with or without io_uring. The parser supplies the buffers and their
// CUDA reuse fence.
#ifdef __linux__
#include <algorithm>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <mutex>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <linux/stat.h>
#ifdef STRATA_SESSION_URING
#include <liburing.h>
#endif

namespace strata::core {
class ConversationReadAhead {
public:
    ConversationReadAhead(int fd, uint64_t size, SessionReadTarget& target)
        : fd_(fd), size_(size), target_(target) {
        const char* backend = std::getenv("STRATA_SESSION_READ");
#ifdef STATX_DIOALIGN
        struct statx geometry{};
        const char* buffered = std::getenv("STRATA_SESSION_BUFFERED");
        if ((!buffered || buffered[0] != '1') &&
            ::statx(fd_, "", AT_EMPTY_PATH, STATX_DIOALIGN, &geometry) == 0 &&
            (geometry.stx_mask & STATX_DIOALIGN) && geometry.stx_dio_mem_align &&
            geometry.stx_dio_offset_align && block_size % geometry.stx_dio_offset_align == 0 &&
            std::all_of(target_.blocks.begin(), target_.blocks.begin() + target_.depth, [&](const void* p) {
                return (uintptr_t) p % geometry.stx_dio_mem_align == 0;
            })) {
            direct_ = ::open(("/proc/self/fd/" + std::to_string(fd_)).c_str(), O_RDONLY | O_CLOEXEC | O_DIRECT);
        }
#endif
#ifdef STRATA_SESSION_URING
        if ((!backend || std::strcmp(backend, "pread") != 0) &&
            io_uring_queue_init((unsigned) target_.depth, &ring_, 0) == 0) ring_ready_ = ring_active_ = true;
#else
        (void) backend;
#endif
        try {
            if (!ring_active_) start_worker();
            target_.backend = ring_active_ ? "io_uring" : "worker pread";
            target_.backend += direct_ >= 0 ? " direct" : " buffered";
            for (size_t block = 0; block < target_.depth; ++block) submit(block);
        } catch (...) {
            close();
            throw;
        }
    }
    ~ConversationReadAhead() { close(); }
    ConversationReadAhead(const ConversationReadAhead&) = delete;
    ConversationReadAhead& operator=(const ConversationReadAhead&) = delete;

    bool next(const uint8_t*& data, size_t& bytes, size_t& block, SessionError& kind, std::string& error) {
        const auto start = std::chrono::steady_clock::now();
        if (read_) {
            if (target_.recycle && !target_.recycle(current_)) {
                kind = SessionError::io;
                error = "staging DMA failed";
                return false;
            }
            submit(current_);
            current_ = (current_ + 1) % target_.depth;
        }
        auto& slot = slots_[current_];
        if (!slot.bytes) {
            kind = SessionError::invalid;
            error = "unexpected end of snapshot";
            return false;
        }
        int result = wait(current_);
        if (result < 0 && slot.ring && !slot.pending) {
            // A failed direct or ring transfer can reuse the same bounded slab.
            // The buffered descriptor is independent of the pending direct I/O.
            result = pread_exact(fd_, target_.blocks[current_], slot.bytes, slot.offset);
            if (!buffered_retry_) {
                target_.backend += " with buffered pread retry";
                buffered_retry_ = true;
            }
        }
        target_.wait_us += (uint64_t) std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::steady_clock::now() - start).count();
        if (result != (int) slot.bytes) {
            kind = result == -ENOMEM ? SessionError::memory : result < 0 ? SessionError::io : SessionError::invalid;
            error = result < 0 ? std::strerror(-result) : "truncated snapshot";
            return false;
        }
        data = target_.blocks[current_];
        bytes = slot.bytes;
        block = current_;
        read_ = true;
        return true;
    }

private:
    static constexpr size_t block_size = SessionReadTarget::block_bytes;
    struct Slot {
        uint64_t offset = 0;
        size_t bytes = 0;
        int result = 0;
        bool pending = false, done = false, ring = false;
    };

    static int pread_exact(int fd, uint8_t* ptr, size_t bytes, uint64_t offset) {
        size_t done = 0;
        while (done < bytes) {
            const ssize_t n = ::pread(fd, ptr + done, bytes - done, (off_t) (offset + done));
            if (n < 0 && errno == EINTR) continue;
            if (n < 0) return -errno;
            if (n == 0) break;
            done += (size_t) n;
        }
        return (int) done;
    }
    int source(const Slot& slot) const {
        return direct_ >= 0 && slot.bytes == block_size ? direct_ : fd_;
    }
    void start_worker() {
        if (!worker_.joinable()) worker_ = std::thread([this] {
            std::unique_lock<std::mutex> lock(mu_);
            for (;;) {
                cv_.wait(lock, [&] { return stopped_ || queued_ != 0; });
                if (stopped_) return;
                size_t i = 0;
                while ((queued_ & (1u << i)) == 0) ++i;
                queued_ &= ~(1u << i);
                auto& slot = slots_[i];
                lock.unlock();
                const int fd = source(slot);
                int n = pread_exact(fd, target_.blocks[i], slot.bytes, slot.offset);
                if (n < 0 && fd != fd_) n = pread_exact(fd_, target_.blocks[i], slot.bytes, slot.offset);
                lock.lock();
                slot.result = n;
                slot.done = true;
                cv_.notify_all();
            }
        });
    }
    void submit(size_t i) {
        auto& slot = slots_[i];
        slot = {submitted_, (size_t) std::min<uint64_t>(block_size, size_ - submitted_)};
        if (!slot.bytes) return;
        submitted_ += slot.bytes;
#ifdef STRATA_SESSION_URING
        if (ring_active_) {
            io_uring_sqe* sqe = io_uring_get_sqe(&ring_);
            if (sqe) {
                io_uring_prep_read(sqe, source(slot), target_.blocks[i], (unsigned) slot.bytes, slot.offset);
                io_uring_sqe_set_data64(sqe, i);
                int submitted;
                do { submitted = io_uring_submit(&ring_); } while (submitted == -EINTR);
                if (submitted == 1) {
                    slot.ring = slot.pending = true;
                    return;
                }
                // A submission whose state is uncertain must never share its
                // buffer with a second read in this restore.
                slot.result = submitted < 0 ? submitted : -EIO;
                slot.done = true;
                ring_active_ = false;
                return;
            }
            ring_active_ = false;
        }
#endif
        start_worker();
        std::lock_guard<std::mutex> lock(mu_);
        queued_ |= 1u << i;
        cv_.notify_one();
    }
    int wait(size_t i) {
        auto& slot = slots_[i];
#ifdef STRATA_SESSION_URING
        if (slot.ring) {
            while (!slot.done) {
                io_uring_cqe* event = nullptr;
                const int status = io_uring_wait_cqe(&ring_, &event);
                if (status == -EINTR) continue;
                if (status < 0) return status;
                auto& completed = slots_[io_uring_cqe_get_data64(event)];
                completed.result = event->res;
                completed.done = true;
                completed.pending = false;
                io_uring_cqe_seen(&ring_, event);
            }
            if (slot.result >= 0 && slot.result != (int) slot.bytes && source(slot) != fd_) return -EINVAL;
            return slot.result;
        }
#endif
        std::unique_lock<std::mutex> lock(mu_);
        cv_.wait(lock, [&] { return slot.done; });
        return slot.result;
    }
    void close() {
#ifdef STRATA_SESSION_URING
        if (ring_ready_) {
            for (size_t i = 0; i < target_.depth; ++i) if (slots_[i].pending) (void) wait(i);
            io_uring_queue_exit(&ring_);
        }
#endif
        if (worker_.joinable()) {
            {
                std::lock_guard<std::mutex> lock(mu_);
                stopped_ = true;
            }
            cv_.notify_all();
            worker_.join();
        }
        if (direct_ >= 0) ::close(direct_);
    }
    int fd_, direct_ = -1;
    uint64_t size_, submitted_ = 0;
    SessionReadTarget& target_;
    std::array<Slot, SessionReadTarget::max_blocks> slots_{};
    std::thread worker_;
    std::mutex mu_;
    std::condition_variable cv_;
    unsigned queued_ = 0;
    size_t current_ = 0;
    bool read_ = false, stopped_ = false, ring_ready_ = false, ring_active_ = false, buffered_retry_ = false;
#ifdef STRATA_SESSION_URING
    io_uring ring_{};
#endif
};
} // namespace strata::core
#endif
