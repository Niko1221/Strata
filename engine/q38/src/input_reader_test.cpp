#include "input_reader.hpp"
#include <cstdio>
#include <cstdlib>
#ifndef _WIN32
#include <chrono>
#include <fcntl.h>
#endif

static void require(bool value, const char* message) {
    if (!value) { std::fprintf(stderr, "FAIL %s\n", message); std::exit(1); }
}
#ifdef _WIN32
struct Event {
    HANDLE handle = CreateEventW(nullptr, TRUE, FALSE, nullptr);
    Event() { require(handle != nullptr, "create event"); }
    ~Event() { CloseHandle(handle); }
    void set() { require(SetEvent(handle) != FALSE, "set event"); }
    void wait() { require(WaitForSingleObject(handle, 3000) == WAIT_OBJECT_0, "bounded event wait"); }
};
struct Pipe {
    HANDLE input = nullptr, writer = nullptr;
    Pipe() { require(CreatePipe(&input, &writer, nullptr, 0) != FALSE, "create pipe"); }
    ~Pipe() { CloseHandle(input); if (writer) CloseHandle(writer); }
    void send(const std::string& text) {
        DWORD written = 0;
        require(WriteFile(writer, text.data(), DWORD(text.size()), &written, nullptr)
                && written == text.size(), "write pipe");
    }
    void eof() { CloseHandle(writer); writer = nullptr; }
};

#else
struct Event {
    std::mutex mutex;
    std::condition_variable changed;
    bool signalled = false;
    void set() {
        std::lock_guard<std::mutex> lock(mutex);
        signalled = true;
        changed.notify_all();
    }
    void wait() {
        std::unique_lock<std::mutex> lock(mutex);
        require(changed.wait_for(lock, std::chrono::seconds(3), [this]{ return signalled; }),
                "bounded event wait");
    }
};
struct Pipe {
    int input = -1, writer = -1;
    Pipe() {
        int fds[2];
        require(::pipe(fds) == 0, "create pipe");
        input = fds[0];
        writer = fds[1];
    }
    ~Pipe() { ::close(input); if (writer >= 0) ::close(writer); }
    void send(const std::string& text) {
        size_t offset = 0;
        while (offset < text.size()) {
            const auto n = ::write(writer, text.data() + offset, text.size() - offset);
            if (n < 0 && errno == EINTR) continue;
            require(n > 0, "write pipe");
            offset += static_cast<size_t>(n);
        }
    }
    void eof() { ::close(writer); writer = -1; }
};
#endif

// Force the exact lost-cancellation interleaving, with the writer held open.
// QUIT has been delivered before the next read; fatal/main-stop has no input.
static void pre_read_gap(bool quit) {
    Pipe pipe;
    Q38Protocol state;
    Event boundary, resume;
    std::atomic<unsigned> reads{0}, missed{0}, cancelled{0};
    Q38InputReader reader(pipe.input, state, {
        [&] {
            if (++reads == (quit ? 2u : 1u)) { boundary.set(); resume.wait(); }
        },
        [&](Q38InputReader::CancelStatus error) {
#ifdef _WIN32
            if (error == ERROR_NOT_FOUND) { ++missed; resume.set(); }
            else ++cancelled;
#else
            require(error == 0, "eventfd stop");
            ++cancelled;
            resume.set();
#endif
        }
    });
    if (quit) {
        pipe.send("QUIT\r\n");
        Q38Protocol::Event ev{};
        require(state.next(ev) && ev.line == "QUIT", "QUIT delivery");
    }
    boundary.wait();
    reader.stop_and_join();
    require(state.input_ended(), "reader ended with writer open");
#ifdef _WIN32
    require(missed > 0 && cancelled > 0, "missed cancellation followed by actual pending-read cancellation");
    DWORD flags = 0;
    require(GetHandleInformation(pipe.writer, &flags) != FALSE, "stdin writer remains open");
    std::printf("PASS %s pre-read gap: missed=%u cancelled=%u writer=open\n",
                quit ? "QUIT" : "fatal/main-stop", missed.load(), cancelled.load());
#else
    require(missed == 0 && cancelled == 1, "eventfd wakeup survives pre-poll gap");
    require(::fcntl(pipe.writer, F_GETFD) >= 0 && ::fcntl(pipe.input, F_GETFD) >= 0, "caller retains both descriptors");
    std::puts("PASS pre-poll cancellation with writer open");
#endif
}

static void eof() {
    Pipe pipe;
    Q38Protocol state;
    Q38InputReader reader(pipe.input, state);
    pipe.send("unterminated");
    pipe.eof();
    Q38Protocol::Event ev{};
    require(!state.next(ev), "EOF discards incomplete line");
    reader.stop_and_join();
    require(state.input_ended(), "EOF reader ended");
    std::puts("PASS EOF");
}

static void stop_reset() {
    Pipe pipe;
    Q38Protocol state;
    Event after_stop;
    std::atomic<unsigned> reads{0};
    Q38InputReader reader(pipe.input, state, {
        [&] { if (++reads == 3) after_stop.set(); }, {}
    });
    pipe.send("GEN 1 42\r\n");
    Q38Protocol::Event ev{};
    require(state.next(ev) && ev.line == "GEN 1 42", "GEN/CRLF framing");
    pipe.send("STOP\n");
    after_stop.wait();
    require(state.stop_flag().load(), "STOP cancels active request");
    state.finish([](bool cancelled) { require(cancelled, "cancelled reply"); });
    pipe.send("GEN 1 43\n");
    require(state.next(ev) && ev.line == "GEN 1 43" && !state.stop_flag().load(), "next GEN resets cancellation");
    state.finish([](bool cancelled) { require(!cancelled, "normal reply"); });
    pipe.send("QUIT\n");
    require(state.next(ev) && ev.line == "QUIT", "normal QUIT");
    reader.stop_and_join();
    std::puts("PASS STOP/GEN reset and QUIT with writer open");
}

static void unwind() {
    Pipe pipe;
    Q38Protocol state;
    try {
        Q38InputReader reader(pipe.input, state);
        throw 1;
    } catch (int) {}
    require(state.input_ended(), "exception unwinding joins reader");
    std::puts("PASS exceptional main exit with writer open");
}

int main() {
    pre_read_gap(true);
    pre_read_gap(false);
    eof();
    stop_reset();
    unwind();
    std::puts("PASS 5 production input-reader cases; no CUDA/model required");
}
