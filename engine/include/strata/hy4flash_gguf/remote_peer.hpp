#pragma once
// Cleanroom Cross-Process IPC (X2) & Remote-PC TCP (X3) Peer Expert RPC Protocol for Hy4.1-Flash.
//
// Enables:
//   - Plan 3 X2: delegating expert compute to an out-of-process worker (e.g. a CUDA 12.9 sm_61
//     Tesla P40 24 GB worker alongside a CUDA 12.8 sm_120 RTX 5090 main process) over local IPC
//     (Linux AF_UNIX socket / Windows Named Pipe `\\.\pipe\...`).
//   - Plan 3 X3: delegating expert compute to a second PC over a direct TCP link (`tcp://host:port`)
//     with TCP_NODELAY, built-in 6 KB/43 KB ping-pong RTT probe (Plan 3 X3 median <= 0.25 ms gate),
//     and graceful fallback to local CPU on disconnect or timeout.
//
// Zero extra CMake library dependencies: uses POSIX sockets on Linux and dynamically binds
// ws2_32.dll via LoadLibraryA on Windows.

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <mutex>
#include <string>
#include <vector>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <arpa/inet.h>
#include <cerrno>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <sys/un.h>
#include <unistd.h>
#endif

namespace strata::hy4_flash {

enum class PeerRpcOpcode : uint32_t {
    Ping    = 1,   ///< 6 KB out -> 43 KB back latency probe (Plan 3 X3)
    Compute = 2,   ///< Compute N experts for one layer: [header][ids[N]][input[dim]] -> [resp][outputs[N*dim]]
    Query   = 3,   ///< Query which (block, expert) keys the remote worker holds resident
    Shutdown = 4,
};

struct PeerRpcHeader {
    uint32_t magic = 0x50345948u; // "HY4P"
    uint32_t version = 1;
    uint32_t opcode = 0;
    int32_t  block = 0;
    uint32_t count = 0;           ///< number of experts (Compute) or payload marker
    uint32_t dim = 0;             ///< expert_dim (1536)
    uint32_t payload_bytes = 0;   ///< bytes following this header
    uint32_t status = 0;          ///< 0 = ok, nonzero = error
};
static_assert(sizeof(PeerRpcHeader) == 32, "PeerRpcHeader must be 32 bytes");

struct PeerEndpoint {
    bool is_ipc = false;          ///< true = ipc:// (AF_UNIX / Named Pipe), false = tcp://
    std::string host;             ///< IPC path or TCP host
    uint16_t port = 0;            ///< TCP port

    static bool parse(const std::string& spec, PeerEndpoint& out) {
        if (spec.rfind("ipc://", 0) == 0) {
            out.is_ipc = true;
            out.host = spec.substr(6);
            out.port = 0;
            return !out.host.empty();
        }
        if (spec.rfind("tcp://", 0) == 0) {
            const std::string rest = spec.substr(6);
            const std::size_t colon = rest.rfind(':');
            if (colon == std::string::npos || colon == 0 || colon + 1 >= rest.size()) return false;
            out.is_ipc = false;
            out.host = rest.substr(0, colon);
            const long p = std::strtol(rest.substr(colon + 1).c_str(), nullptr, 10);
            if (p <= 0 || p > 65535) return false;
            out.port = static_cast<uint16_t>(p);
            return true;
        }
        return false;
    }
};

namespace detail {

#ifdef _WIN32
// Dynamic ws2_32 loader so Windows builds require zero CMake target_link_libraries edits.
struct WinSockApi {
    using SocketT = uintptr_t;
    static constexpr SocketT kInvalidSocket = ~SocketT(0);
    struct SockAddrIn {
        short sin_family;
        uint16_t sin_port;
        uint32_t sin_addr;
        char sin_zero[8];
    };
    struct WsaData {
        uint16_t wVersion;
        uint16_t wHighVersion;
        char szDescription[257];
        char szSystemStatus[129];
        unsigned short iMaxSockets;
        unsigned short iMaxUdpDg;
        char* lpVendorInfo;
    };
    HMODULE dll = nullptr;
    int (WINAPI* WSAStartup)(uint16_t, WsaData*) = nullptr;
    SocketT (WINAPI* socket)(int, int, int) = nullptr;
    int (WINAPI* connect)(SocketT, const void*, int) = nullptr;
    int (WINAPI* bind)(SocketT, const void*, int) = nullptr;
    int (WINAPI* listen)(SocketT, int) = nullptr;
    SocketT (WINAPI* accept)(SocketT, void*, int*) = nullptr;
    int (WINAPI* send)(SocketT, const char*, int, int) = nullptr;
    int (WINAPI* recv)(SocketT, char*, int, int) = nullptr;
    int (WINAPI* setsockopt)(SocketT, int, int, const char*, int) = nullptr;
    int (WINAPI* closesocket)(SocketT) = nullptr;
    uint16_t (WINAPI* htons)(uint16_t) = nullptr;
    uint32_t (WINAPI* inet_addr)(const char*) = nullptr;

    static WinSockApi& get() {
        static WinSockApi api;
        return api;
    }
    bool ready() const noexcept { return dll != nullptr && socket != nullptr; }

private:
    WinSockApi() {
        dll = LoadLibraryA("ws2_32.dll");
        if (!dll) return;
        auto load = [&](auto& fn, const char* name) {
            fn = reinterpret_cast<std::remove_reference_t<decltype(fn)>>(GetProcAddress(dll, name));
        };
        load(WSAStartup, "WSAStartup");
        load(socket, "socket");
        load(connect, "connect");
        load(bind, "bind");
        load(listen, "listen");
        load(accept, "accept");
        load(send, "send");
        load(recv, "recv");
        load(setsockopt, "setsockopt");
        load(closesocket, "closesocket");
        load(htons, "htons");
        load(inet_addr, "inet_addr");
        if (WSAStartup) {
            WsaData wd{};
            (void) WSAStartup(0x0202, &wd);
        }
    }
};
#endif

class PeerStream {
public:
    PeerStream() = default;
    ~PeerStream() { close(); }
    PeerStream(const PeerStream&) = delete;
    PeerStream& operator=(const PeerStream&) = delete;
    PeerStream(PeerStream&& o) noexcept { move_from(std::move(o)); }
    PeerStream& operator=(PeerStream&& o) noexcept {
        if (this != &o) { close(); move_from(std::move(o)); }
        return *this;
    }

#ifdef _WIN32
    void adopt_pipe(HANDLE h) noexcept { close(); h_pipe_ = h; is_pipe_ = true; }
    void adopt_socket(WinSockApi::SocketT s) noexcept { close(); sock_ = s; is_pipe_ = false; }
    bool valid() const noexcept { return is_pipe_ ? (h_pipe_ != INVALID_HANDLE_VALUE) : (sock_ != WinSockApi::kInvalidSocket); }
#else
    void adopt_fd(int fd) noexcept { close(); fd_ = fd; }
    bool valid() const noexcept { return fd_ >= 0; }
#endif

    void close() noexcept {
#ifdef _WIN32
        if (is_pipe_) {
            if (h_pipe_ != INVALID_HANDLE_VALUE) { CloseHandle(h_pipe_); h_pipe_ = INVALID_HANDLE_VALUE; }
        } else if (sock_ != WinSockApi::kInvalidSocket) {
            auto& ws = WinSockApi::get();
            if (ws.closesocket) ws.closesocket(sock_);
            sock_ = WinSockApi::kInvalidSocket;
        }
#else
        if (fd_ >= 0) { ::close(fd_); fd_ = -1; }
#endif
    }

    bool write_all(const void* buf, std::size_t n) const noexcept {
        if (!valid()) return false;
        const auto* p = static_cast<const char*>(buf);
        std::size_t done = 0;
        while (done < n) {
#ifdef _WIN32
            if (is_pipe_) {
                DWORD wrote = 0;
                if (!WriteFile(h_pipe_, p + done, static_cast<DWORD>(n - done), &wrote, nullptr) || wrote == 0)
                    return false;
                done += wrote;
            } else {
                const int sent = WinSockApi::get().send(sock_, p + done, static_cast<int>(n - done), 0);
                if (sent <= 0) return false;
                done += static_cast<std::size_t>(sent);
            }
#else
            const ssize_t sent = ::send(fd_, p + done, n - done, MSG_NOSIGNAL);
            if (sent < 0 && errno == EINTR) continue;
            if (sent <= 0) return false;
            done += static_cast<std::size_t>(sent);
#endif
        }
        return true;
    }

    bool read_all(void* buf, std::size_t n) const noexcept {
        if (!valid()) return false;
        auto* p = static_cast<char*>(buf);
        std::size_t done = 0;
        while (done < n) {
#ifdef _WIN32
            if (is_pipe_) {
                DWORD got = 0;
                if (!ReadFile(h_pipe_, p + done, static_cast<DWORD>(n - done), &got, nullptr) || got == 0)
                    return false;
                done += got;
            } else {
                const int got = WinSockApi::get().recv(sock_, p + done, static_cast<int>(n - done), 0);
                if (got <= 0) return false;
                done += static_cast<std::size_t>(got);
            }
#else
            const ssize_t got = ::recv(fd_, p + done, n - done, 0);
            if (got < 0 && errno == EINTR) continue;
            if (got <= 0) return false;
            done += static_cast<std::size_t>(got);
#endif
        }
        return true;
    }

private:
    void move_from(PeerStream&& o) noexcept {
#ifdef _WIN32
        h_pipe_ = o.h_pipe_; sock_ = o.sock_; is_pipe_ = o.is_pipe_;
        o.h_pipe_ = INVALID_HANDLE_VALUE; o.sock_ = WinSockApi::kInvalidSocket;
#else
        fd_ = o.fd_; o.fd_ = -1;
#endif
    }
#ifdef _WIN32
    HANDLE h_pipe_ = INVALID_HANDLE_VALUE;
    WinSockApi::SocketT sock_ = WinSockApi::kInvalidSocket;
    bool is_pipe_ = false;
#else
    int fd_ = -1;
#endif
};

} // namespace detail

/// Client connector for Plan 3 X2 (local IPC) & X3 (remote TCP) peer expert workers.
class RemotePeerClient {
public:
    bool connect(const std::string& spec, std::string& err, int timeout_ms = 2000) {
        disconnect();
        PeerEndpoint ep{};
        if (!PeerEndpoint::parse(spec, ep)) {
            err = "remote_peer: invalid endpoint '" + spec + "' (use ipc://path or tcp://host:port)";
            return false;
        }
        ep_ = ep;
#ifdef _WIN32
        if (ep.is_ipc) {
            const std::string pname = (ep.host.rfind("\\\\.\\pipe\\", 0) == 0)
                                          ? ep.host
                                          : ("\\\\.\\pipe\\" + ep.host);
            if (!WaitNamedPipeA(pname.c_str(), static_cast<DWORD>(timeout_ms))) {
                err = "remote_peer(Win IPC): pipe unavailable: " + pname;
                return false;
            }
            HANDLE h = CreateFileA(pname.c_str(), GENERIC_READ | GENERIC_WRITE, 0, nullptr, OPEN_EXISTING, 0, nullptr);
            if (h == INVALID_HANDLE_VALUE) {
                err = "remote_peer(Win IPC): CreateFileA failed on " + pname;
                return false;
            }
            stream_.adopt_pipe(h);
            return true;
        }
        auto& ws = detail::WinSockApi::get();
        if (!ws.ready()) { err = "remote_peer: ws2_32.dll unavailable"; return false; }
        const auto s = ws.socket(2 /*AF_INET*/, 1 /*SOCK_STREAM*/, 6 /*IPPROTO_TCP*/);
        if (s == detail::WinSockApi::kInvalidSocket) { err = "remote_peer: socket() failed"; return false; }
        int one = 1;
        ws.setsockopt(s, 6 /*IPPROTO_TCP*/, 1 /*TCP_NODELAY*/, reinterpret_cast<const char*>(&one), sizeof(one));
        DWORD tv = static_cast<DWORD>(timeout_ms);
        ws.setsockopt(s, 0xFFFF /*SOL_SOCKET*/, 0x1006 /*SO_RCVTIMEO*/, reinterpret_cast<const char*>(&tv), sizeof(tv));
        ws.setsockopt(s, 0xFFFF /*SOL_SOCKET*/, 0x1005 /*SO_SNDTIMEO*/, reinterpret_cast<const char*>(&tv), sizeof(tv));
        detail::WinSockApi::SockAddrIn addr{};
        addr.sin_family = 2;
        addr.sin_port = ws.htons(ep.port);
        addr.sin_addr = ws.inet_addr(ep.host == "localhost" ? "127.0.0.1" : ep.host.c_str());
        if (ws.connect(s, &addr, sizeof(addr)) != 0) {
            ws.closesocket(s);
            err = "remote_peer(Win TCP): connect failed to " + ep.host + ":" + std::to_string(ep.port);
            return false;
        }
        stream_.adopt_socket(s);
        return true;
#else
        if (ep.is_ipc) {
            const int fd = ::socket(AF_UNIX, SOCK_STREAM, 0);
            if (fd < 0) { err = "remote_peer(IPC): socket() failed"; return false; }
            struct timeval tv{timeout_ms / 1000, (timeout_ms % 1000) * 1000};
            ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
            ::setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
            struct sockaddr_un addr{};
            addr.sun_family = AF_UNIX;
            std::strncpy(addr.sun_path, ep.host.c_str(), sizeof(addr.sun_path) - 1);
            if (::connect(fd, reinterpret_cast<struct sockaddr*>(&addr), sizeof(addr)) != 0) {
                ::close(fd);
                err = "remote_peer(IPC): connect failed to " + ep.host;
                return false;
            }
            stream_.adopt_fd(fd);
            return true;
        }
        const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
        if (fd < 0) { err = "remote_peer(TCP): socket() failed"; return false; }
        int one = 1;
        ::setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
        struct timeval tv{timeout_ms / 1000, (timeout_ms % 1000) * 1000};
        ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
        ::setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
        struct sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port = htons(ep.port);
        const std::string ip = (ep.host == "localhost") ? "127.0.0.1" : ep.host;
        if (::inet_pton(AF_INET, ip.c_str(), &addr.sin_addr) != 1) {
            ::close(fd);
            err = "remote_peer(TCP): invalid IPv4 address " + ep.host;
            return false;
        }
        if (::connect(fd, reinterpret_cast<struct sockaddr*>(&addr), sizeof(addr)) != 0) {
            ::close(fd);
            err = "remote_peer(TCP): connect failed to " + ep.host + ":" + std::to_string(ep.port);
            return false;
        }
        stream_.adopt_fd(fd);
        return true;
#endif
    }

    void disconnect() noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        stream_.close();
        healthy_.store(false, std::memory_order_release);
    }

    bool connected() const noexcept { return stream_.valid() && healthy_.load(std::memory_order_acquire); }

    /// Plan 3 X3 latency gate probe: 6 KB out and 43 KB back (median RTT in ms).
    bool probe_rtt_ms(int iters, double& median_ms_out, std::size_t out_bytes = 6144,
                      std::size_t back_bytes = 44032) {
        std::lock_guard<std::mutex> lk(mu_);
        if (!stream_.valid()) return false;
        std::vector<uint8_t> send_buf(out_bytes, 0x5Au);
        std::vector<uint8_t> recv_buf(back_bytes);
        std::vector<double> samples;
        samples.reserve(static_cast<std::size_t>(std::max(1, iters)));
        for (int i = 0; i < std::max(1, iters); ++i) {
            PeerRpcHeader req{};
            req.opcode = static_cast<uint32_t>(PeerRpcOpcode::Ping);
            req.count = static_cast<uint32_t>(back_bytes);
            req.payload_bytes = static_cast<uint32_t>(out_bytes);
            const auto t0 = std::chrono::steady_clock::now();
            if (!stream_.write_all(&req, sizeof(req)) || !stream_.write_all(send_buf.data(), out_bytes)) {
                healthy_.store(false, std::memory_order_release);
                return false;
            }
            PeerRpcHeader resp{};
            if (!stream_.read_all(&resp, sizeof(resp)) || resp.magic != 0x50345948u || resp.status != 0 ||
                resp.payload_bytes != back_bytes || !stream_.read_all(recv_buf.data(), back_bytes)) {
                healthy_.store(false, std::memory_order_release);
                return false;
            }
            const double ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t0).count();
            samples.push_back(ms);
        }
        std::sort(samples.begin(), samples.end());
        median_ms_out = samples[samples.size() / 2];
        healthy_.store(true, std::memory_order_release);
        return true;
    }

    /// Delegate `count` experts of `block` to the remote/IPC peer worker.
    /// Sends 6 KB `input[dim]` + `ids[count]`; receives `outputs[count * dim]`.
    bool compute_experts(int block, const int32_t* ids, int count, int dim,
                         const float* input, float* outputs) {
        std::lock_guard<std::mutex> lk(mu_);
        if (!stream_.valid() || count <= 0 || dim <= 0) return false;
        PeerRpcHeader req{};
        req.opcode = static_cast<uint32_t>(PeerRpcOpcode::Compute);
        req.block = block;
        req.count = static_cast<uint32_t>(count);
        req.dim = static_cast<uint32_t>(dim);
        req.payload_bytes = static_cast<uint32_t>(count * sizeof(int32_t) + dim * sizeof(float));

        const std::size_t out_bytes = static_cast<std::size_t>(count) * static_cast<std::size_t>(dim) * sizeof(float);
        if (!stream_.write_all(&req, sizeof(req)) ||
            !stream_.write_all(ids, static_cast<std::size_t>(count) * sizeof(int32_t)) ||
            !stream_.write_all(input, static_cast<std::size_t>(dim) * sizeof(float))) {
            healthy_.store(false, std::memory_order_release);
            return false;
        }
        PeerRpcHeader resp{};
        if (!stream_.read_all(&resp, sizeof(resp)) || resp.magic != 0x50345948u || resp.status != 0 ||
            resp.payload_bytes != out_bytes || !stream_.read_all(outputs, out_bytes)) {
            healthy_.store(false, std::memory_order_release);
            return false;
        }
        return true;
    }

    void send_shutdown() {
        std::lock_guard<std::mutex> lk(mu_);
        if (!stream_.valid()) return;
        PeerRpcHeader req{};
        req.opcode = static_cast<uint32_t>(PeerRpcOpcode::Shutdown);
        (void) stream_.write_all(&req, sizeof(req));
        stream_.close();
        healthy_.store(false, std::memory_order_release);
    }

    void mark_healthy() noexcept { healthy_.store(stream_.valid(), std::memory_order_release); }

private:
    PeerEndpoint ep_{};
    detail::PeerStream stream_;
    std::mutex mu_;
    std::atomic<bool> healthy_{true};
};

/// Server loop for Plan 3 X2 (IPC) & X3 (TCP) peer worker processes.
/// Accepts one client at a time and serves Ping + Compute callbacks cleanly until Shutdown or stop_flag.
class RemotePeerServer {
public:
    using ComputeFn = std::function<bool(int block, const int32_t* ids, int count, int dim,
                                         const float* input, float* outputs)>;

    bool listen_and_serve(const std::string& spec, const ComputeFn& compute_fn,
                          std::atomic<bool>* stop_flag, std::string& err,
                          std::atomic<bool>* ready_flag = nullptr) {
        PeerEndpoint ep{};
        if (!PeerEndpoint::parse(spec, ep)) {
            err = "remote_peer_server: invalid endpoint " + spec;
            return false;
        }
#ifdef _WIN32
        if (ep.is_ipc) {
            const std::string pname = (ep.host.rfind("\\\\.\\pipe\\", 0) == 0)
                                          ? ep.host
                                          : ("\\\\.\\pipe\\" + ep.host);
            HANDLE h = CreateNamedPipeA(pname.c_str(), PIPE_ACCESS_DUPLEX,
                                        PIPE_TYPE_BYTE | PIPE_READMODE_BYTE | PIPE_WAIT,
                                        1, 262144, 262144, 0, nullptr);
            if (h == INVALID_HANDLE_VALUE) { err = "remote_peer_server: CreateNamedPipeA failed"; return false; }
            if (ready_flag) ready_flag->store(true, std::memory_order_release);
            if (!ConnectNamedPipe(h, nullptr) && GetLastError() != ERROR_PIPE_CONNECTED) {
                CloseHandle(h);
                err = "remote_peer_server: ConnectNamedPipe failed";
                return false;
            }
            detail::PeerStream client;
            client.adopt_pipe(h);
            return serve_client(client, compute_fn, stop_flag);
        }
        auto& ws = detail::WinSockApi::get();
        if (!ws.ready()) { err = "remote_peer_server: ws2_32 unavailable"; return false; }
        const auto ls = ws.socket(2, 1, 6);
        if (ls == detail::WinSockApi::kInvalidSocket) { err = "remote_peer_server: socket() failed"; return false; }
        int one = 1;
        ws.setsockopt(ls, 0xFFFF, 0x0004 /*SO_REUSEADDR*/, reinterpret_cast<const char*>(&one), sizeof(one));
        detail::WinSockApi::SockAddrIn addr{};
        addr.sin_family = 2;
        addr.sin_port = ws.htons(ep.port);
        addr.sin_addr = (ep.host == "0.0.0.0") ? 0u : ws.inet_addr(ep.host == "localhost" ? "127.0.0.1" : ep.host.c_str());
        if (ws.bind(ls, &addr, sizeof(addr)) != 0 || ws.listen(ls, 4) != 0) {
            ws.closesocket(ls);
            err = "remote_peer_server: bind/listen failed";
            return false;
        }
        if (ready_flag) ready_flag->store(true, std::memory_order_release);
        const auto cs = ws.accept(ls, nullptr, nullptr);
        ws.closesocket(ls);
        if (cs == detail::WinSockApi::kInvalidSocket) { err = "remote_peer_server: accept failed"; return false; }
        ws.setsockopt(cs, 6, 1, reinterpret_cast<const char*>(&one), sizeof(one));
        detail::PeerStream client;
        client.adopt_socket(cs);
        return serve_client(client, compute_fn, stop_flag);
#else
        int lfd = -1;
        if (ep.is_ipc) {
            ::unlink(ep.host.c_str());
            lfd = ::socket(AF_UNIX, SOCK_STREAM, 0);
            if (lfd < 0) { err = "remote_peer_server(IPC): socket failed"; return false; }
            struct sockaddr_un addr{};
            addr.sun_family = AF_UNIX;
            std::strncpy(addr.sun_path, ep.host.c_str(), sizeof(addr.sun_path) - 1);
            if (::bind(lfd, reinterpret_cast<struct sockaddr*>(&addr), sizeof(addr)) != 0 || ::listen(lfd, 4) != 0) {
                ::close(lfd);
                err = "remote_peer_server(IPC): bind/listen failed on " + ep.host;
                return false;
            }
        } else {
            lfd = ::socket(AF_INET, SOCK_STREAM, 0);
            if (lfd < 0) { err = "remote_peer_server(TCP): socket failed"; return false; }
            int one = 1;
            ::setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
            struct sockaddr_in addr{};
            addr.sin_family = AF_INET;
            addr.sin_port = htons(ep.port);
            if (ep.host == "0.0.0.0") addr.sin_addr.s_addr = INADDR_ANY;
            else ::inet_pton(AF_INET, ep.host == "localhost" ? "127.0.0.1" : ep.host.c_str(), &addr.sin_addr);
            if (::bind(lfd, reinterpret_cast<struct sockaddr*>(&addr), sizeof(addr)) != 0 || ::listen(lfd, 4) != 0) {
                ::close(lfd);
                err = "remote_peer_server(TCP): bind/listen failed";
                return false;
            }
        }
        if (ready_flag) ready_flag->store(true, std::memory_order_release);
        const int cfd = ::accept(lfd, nullptr, nullptr);
        ::close(lfd);
        if (ep.is_ipc) ::unlink(ep.host.c_str());
        if (cfd < 0) { err = "remote_peer_server: accept failed"; return false; }
        if (!ep.is_ipc) {
            int one = 1;
            ::setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
        }
        detail::PeerStream client;
        client.adopt_fd(cfd);
        return serve_client(client, compute_fn, stop_flag);
#endif
    }

private:
    static bool serve_client(detail::PeerStream& client, const ComputeFn& compute_fn, std::atomic<bool>* stop_flag) {
        std::vector<uint8_t> in_buf, out_buf;
        while (!stop_flag || !stop_flag->load(std::memory_order_acquire)) {
            PeerRpcHeader req{};
            if (!client.read_all(&req, sizeof(req))) return true;
            if (req.magic != 0x50345948u) return false;
            const auto op = static_cast<PeerRpcOpcode>(req.opcode);
            if (op == PeerRpcOpcode::Shutdown) return true;
            if (req.payload_bytes > (16u << 20)) return false;
            in_buf.resize(req.payload_bytes);
            if (req.payload_bytes > 0 && !client.read_all(in_buf.data(), req.payload_bytes)) return false;

            PeerRpcHeader resp{};
            resp.opcode = req.opcode;
            resp.block = req.block;
            resp.count = req.count;
            resp.dim = req.dim;
            if (op == PeerRpcOpcode::Ping) {
                const std::size_t back = std::min<std::size_t>(req.count, 1u << 20);
                out_buf.assign(back, 0xA5u);
                resp.payload_bytes = static_cast<uint32_t>(back);
                resp.status = 0;
                if (!client.write_all(&resp, sizeof(resp)) || !client.write_all(out_buf.data(), back)) return false;
            } else if (op == PeerRpcOpcode::Compute) {
                const std::size_t id_bytes = static_cast<std::size_t>(req.count) * sizeof(int32_t);
                const std::size_t x_bytes = static_cast<std::size_t>(req.dim) * sizeof(float);
                if (req.payload_bytes != id_bytes + x_bytes || !compute_fn) {
                    resp.status = 1;
                    resp.payload_bytes = 0;
                    if (!client.write_all(&resp, sizeof(resp))) return false;
                    continue;
                }
                const std::size_t y_bytes = static_cast<std::size_t>(req.count) * x_bytes;
                out_buf.resize(y_bytes);
                const bool ok = compute_fn(
                    req.block,
                    reinterpret_cast<const int32_t*>(in_buf.data()),
                    static_cast<int>(req.count),
                    static_cast<int>(req.dim),
                    reinterpret_cast<const float*>(in_buf.data() + id_bytes),
                    reinterpret_cast<float*>(out_buf.data()));
                resp.status = ok ? 0 : 2;
                resp.payload_bytes = ok ? static_cast<uint32_t>(y_bytes) : 0;
                if (!client.write_all(&resp, sizeof(resp))) return false;
                if (ok && y_bytes > 0 && !client.write_all(out_buf.data(), y_bytes)) return false;
            } else {
                resp.status = 3;
                resp.payload_bytes = 0;
                if (!client.write_all(&resp, sizeof(resp))) return false;
            }
        }
        return true;
    }
};

} // namespace strata::hy4_flash
