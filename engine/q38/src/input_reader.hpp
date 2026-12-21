#pragma once

#include "protocol.hpp"
#include <functional>
#include <thread>
#ifdef _WIN32
#include <windows.h>
#else
#include <cerrno>
#include <poll.h>
#include <sys/eventfd.h>
#include <system_error>
#include <unistd.h>
#endif

// Owns the reader thread, not the input or protocol. This thread is the
// sole stdin consumer. The hooks let CPU tests force a stop just before a read.
class Q38InputReader {
public:
#ifdef _WIN32
    using Input = HANDLE;
    using CancelStatus = DWORD;
    static Input standard_input() noexcept { return GetStdHandle(STD_INPUT_HANDLE); }
#else
    using Input = int;
    using CancelStatus = int;
    static Input standard_input() noexcept { return STDIN_FILENO; }
#endif
    struct Hooks {
        std::function<void()> before_read;
        std::function<void(CancelStatus)> after_cancel;
    };

    Q38InputReader(Input input, Q38Protocol& state, Hooks hooks = {})
        : input_(input), state_(state), hooks_(std::move(hooks)),
          reader_([this] { read(); }) {}
    Q38InputReader(const Q38InputReader&) = delete;
    Q38InputReader& operator=(const Q38InputReader&) = delete;
    ~Q38InputReader() { stop_and_join(); }

    void stop_and_join() noexcept {
        if (!reader_.joinable()) return;
        stopping_.store(true);
#ifdef _WIN32
        // Cancellation only affects an outstanding read. Keep cancelling until
        // the thread actually exits: a read begun after ERROR_NOT_FOUND must
        // also be cancelled. The stop flag prevents any subsequent read.
        for (;;) {
            const DWORD waited = WaitForSingleObject(reader_.native_handle(), 0);
            if (waited == WAIT_OBJECT_0) break;
            if (waited != WAIT_TIMEOUT) std::terminate();
            const DWORD error = CancelSynchronousIo(reader_.native_handle())
                ? ERROR_SUCCESS : GetLastError();
            if (error != ERROR_SUCCESS && error != ERROR_NOT_FOUND) std::terminate();
            if (hooks_.after_cancel) hooks_.after_cancel(error);
            const DWORD done = WaitForSingleObject(reader_.native_handle(), 10);
            if (done == WAIT_OBJECT_0) break;
            if (done != WAIT_TIMEOUT) std::terminate();
        }
#else
        // A wakeup remains readable even if submitted just before poll().
        // Never close stdin or mutate flags shared with its caller.
        int rc;
        do { rc = eventfd_write(wake_.fd, 1); } while (rc < 0 && errno == EINTR);
        if (rc < 0 && errno != EAGAIN) std::terminate();
        if (hooks_.after_cancel) hooks_.after_cancel(0);
#endif
        reader_.join();
    }

private:
#ifndef _WIN32
    struct Wake {
        int fd = eventfd(0, EFD_CLOEXEC | EFD_NONBLOCK);
        Wake() {
            if (fd < 0) throw std::system_error(errno, std::generic_category(), "Q38 input eventfd");
        }
        ~Wake() { ::close(fd); }
    };
#endif
    size_t read_chunk(char* buffer, size_t capacity) {
#ifdef _WIN32
        DWORD count = 0;
        if (!ReadFile(input_, buffer, static_cast<DWORD>(capacity), &count, nullptr)) return 0;
        return count;
#else
        if (input_ < 0) return 0;
        pollfd fds[] = {{input_, POLLIN, 0}, {wake_.fd, POLLIN, 0}};
        for (;;) {
            const int ready = ::poll(fds, 2, -1);
            if (ready < 0 && errno == EINTR) continue;
            if (ready < 0 || fds[1].revents || stopping_.load()) return 0;
            // A closed writer can leave complete commands queued in the pipe.
            if (!(fds[0].revents & (POLLIN | POLLHUP))) return 0;
            const auto count = ::read(input_, buffer, capacity);
            if (count < 0 && (errno == EINTR || errno == EAGAIN)) continue;
            return count > 0 ? static_cast<size_t>(count) : 0;
        }
#endif
    }

    void read() {
        std::string line;
        bool overflow = false;
        char buffer[4096];
        while (!stopping_.load()) {
            if (hooks_.before_read) hooks_.before_read();
            const size_t count = read_chunk(buffer, sizeof(buffer));
            if (!count) break;
            for (size_t i = 0; i < count && !stopping_.load(); ++i) {
                const char c = buffer[i];
                if (c == '\n') {
                    if (!overflow) {
                        if (!line.empty() && line.back() == '\r') line.pop_back();
                        state_.submit(line);
                    } else state_.submit("INVALID_LINE_TOO_LONG");
                    line.clear();
                    overflow = false;
                } else if (!overflow) {
                    if (line.size() >= 4 * 1024 * 1024) { line.clear(); overflow = true; }
                    else line += c;
                }
            }
        }
        state_.end_input();
    }

    Input input_;
    Q38Protocol& state_;
    Hooks hooks_;
    std::atomic<bool> stopping_{false};
#ifndef _WIN32
    Wake wake_;
#endif
    std::thread reader_;
};
