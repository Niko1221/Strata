// CUDA/NCCL port of ../hip/rccl.h. Load NCCL dynamically, create one
// communicator per participating device, and check the two-card prompt sum
// before use. Shared RCCL/NCCL ABI types and policy stay in ../hip/rccl_dl.hpp.
#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <chrono>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "../hip/rccl_dl.hpp"

namespace fnx {

inline std::string cuda_nccl_line(std::string line) {
    auto identifier = [](char c) {
        return c == '_' || (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9');
    };
    for (size_t at = 0; (at = line.find("RCCL", at)) != std::string::npos; at += 4)
        if ((at == 0 || !identifier(line[at - 1])) && (at + 4 == line.size() || !identifier(line[at + 4])))
            line.replace(at, 4, "NCCL");
    return line;
}

namespace rccl_detail {
// The host prompt ring rounds the first sender's part, adds the other
// unrounded part, then rounds the result. Rounding both inputs for an FP16
// AllReduce, or neither for FP32, changes that arithmetic. Carry FP32 over
// NCCL while keeping precisely the host ring's FP16 rounding boundaries.
static __global__ void k_host_round(float *x, int rows, int cols, int card, bool finish, unsigned *bad) {
    const size_t n = (size_t) rows * cols;
    for (size_t e = (size_t) blockIdx.x * blockDim.x + threadIdx.x; e < n; e += (size_t) gridDim.x * blockDim.x) {
        const float v = x[e];
        const int first = e / cols < (size_t) (rows / 2) ? 0 : 1;
        if (finish || first == card) {
            if (!(fabsf(v) <= 65504.f)) atomicOr(bad, 2u);
            x[e] = __half2float(__float2half_rn(v));
        }
    }
}
} // namespace rccl_detail

inline void cuda_nccl_host_round(float *x, int rows, int cols, int card, bool finish, unsigned *bad, cudaStream_t stream) {
    const size_t n = (size_t) rows * cols;
    const int blocks = n < 256 * 256 ? (int) ((n + 255) / 256) : 256;
    rccl_detail::k_host_round<<<blocks, 256, 0, stream>>>(x, rows, cols, card, finish, bad);
    const auto r = cudaGetLastError();
    if (r != cudaSuccess) throw std::runtime_error(std::string("NCCL host rounding: ") + cudaGetErrorString(r));
}

// The versioned 2.14 configuration ABI contains only `blocking`. Newer NCCL
// libraries accept this size/version prefix; no NCCL SDK is needed at build
// time.
struct NcclConfig214 {
    size_t size = sizeof(NcclConfig214);
    unsigned magic = 0xcafebeef, version = 21400;
    int blocking = 0;
};
struct NcclUniqueId {
    char bytes[128];
};
constexpr int NCCL_IN_PROGRESS = 7;

struct RcclState {
    RcclApi api;
    int (*GetUniqueId)(NcclUniqueId *) = nullptr;
    int (*InitRank)(void **, int, NcclUniqueId, int, NcclConfig214 *) = nullptr;
    int (*AsyncError)(void *, int *) = nullptr;
    int (*Abort)(void *) = nullptr;
    std::vector<void *> comm;
    using Clock = std::chrono::steady_clock;
    void abort() {
        for (void *&c : comm) {
            if (c && Abort)
                Abort(c);
            c = nullptr;
        }
    }
    ~RcclState() { abort(); } // cancel pending work before any buffer cleanup
    bool wait(Clock::time_point deadline, std::string &why) {
        for (;;) {
            bool pending = false;
            for (void *c : comm) {
                int state = RCCL_SUCCESS;
                const int r = c ? AsyncError(c, &state) : 3;
                if (r != RCCL_SUCCESS || (state != RCCL_SUCCESS && state != NCCL_IN_PROGRESS)) {
                    why = std::string("NCCL asynchronous error: ") + api.ErrorString(r ? r : state);
                    return false;
                }
                pending |= state == NCCL_IN_PROGRESS;
            }
            if (!pending)
                return true;
            if (Clock::now() >= deadline) {
                why = "NCCL operation did not finish before the timeout";
                return false;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
    }
};

// Always close the thread-local group, including when a rank's submission
// throws. Nonblocking communicators make GroupEnd return while submission is
// pending.
struct NcclGroup {
    RcclState &state;
    bool active = false;
    explicit NcclGroup(RcclState &s) : state(s) {
        const int r = state.api.GroupStart();
        if (r != RCCL_SUCCESS)
            throw std::runtime_error(state.api.ErrorString(r));
        active = true;
    }
    NcclGroup(const NcclGroup &) = delete;
    NcclGroup &operator=(const NcclGroup &) = delete;
    void finish(RcclState::Clock::time_point deadline) {
        active = false;
        const int r = state.api.GroupEnd();
        std::string why;
        if ((r != RCCL_SUCCESS && r != NCCL_IN_PROGRESS) || !state.wait(deadline, why)) {
            state.abort();
            throw std::runtime_error(why.empty() ? state.api.ErrorString(r) : why);
        }
    }
    ~NcclGroup() {
        if (active) {
            state.api.GroupEnd();
            state.abort();
        }
    }
};

namespace rccl_detail {
static __global__ void k_fill32(float *p, int n, int card) {
    for (int e = blockIdx.x * blockDim.x + threadIdx.x; e < n; e += gridDim.x * blockDim.x)
        p[e] = (float) ((e % 128) - 64) * .125f + (card + 1) * .0003f;
}
static __global__ void k_check32(const float *p, int n, unsigned *bad) {
    unsigned b = 0;
    for (int e = blockIdx.x * blockDim.x + threadIdx.x; e < n; e += gridDim.x * blockDim.x) {
        const float base = (float) ((e % 128) - 64) * .125f;
        const float a = base + .0003f, c = base + .0006f;
        const float first = e < n / 2 ? a : c, second = e < n / 2 ? c : a;
        const float expected = __half2float(__float2half_rn(__half2float(__float2half_rn(first)) + second));
        b += p[e] != expected;
    }
    if (b)
        atomicAdd(bad, b);
}
} // namespace rccl_detail

// devs: the cards' device ordinals. On success st holds the communicators; why
// is the library path (or the reason for the failure).
inline bool rccl_open(const std::vector<int> &devs, std::shared_ptr<RcclState> &st, std::string &why,
                      std::chrono::milliseconds timeout = std::chrono::seconds(30)) {
    if (devs.size() != 2) {
        why = "CUDA prompt NCCL requires exactly two cards";
        return false;
    }
    auto s = std::make_shared<RcclState>();
    if (!rccl_load(s->api, "libnccl.so.2", why))
        return false;
    const std::string lib = why;
    auto sym = [&](const char *name, auto &fn) {
        fn = reinterpret_cast<std::remove_reference_t<decltype(fn)>>(dlsym(s->api.handle, name));
        if (fn)
            return true;
        why = lib + " has no " + name + " (nonblocking NCCL 2.14 or later is required)";
        return false;
    };
    if (!sym("ncclGetUniqueId", s->GetUniqueId) || !sym("ncclCommInitRankConfig", s->InitRank) ||
        !sym("ncclCommGetAsyncError", s->AsyncError) || !sym("ncclCommAbort", s->Abort))
        return false;
    const int n = (int)devs.size();
    s->comm.assign((size_t)n, nullptr);
    const auto deadline = RcclState::Clock::now() + timeout;
    const int cnt = 1 << 18;
    std::vector<float *> buf((size_t)n, nullptr);
    std::vector<unsigned *> bad((size_t)n, nullptr);
    std::vector<cudaStream_t> str((size_t)n, nullptr);
    auto cleanup = [&] {
        for (int i = 0; i < n; ++i) {
            cudaSetDevice(devs[(size_t)i]);
            if (buf[(size_t)i])
                cudaFree(buf[(size_t)i]);
            if (bad[(size_t)i])
                cudaFree(bad[(size_t)i]);
            if (str[(size_t)i])
                cudaStreamDestroy(str[(size_t)i]);
        }
    };
    auto nc = [&](int r) {
        if (r != RCCL_SUCCESS && r != NCCL_IN_PROGRESS)
            throw std::runtime_error(s->api.ErrorString(r));
    };
    auto cu = [&](cudaError_t r) {
        if (r != cudaSuccess)
            throw std::runtime_error(cudaGetErrorString(r));
    };
    try {
        NcclUniqueId id{};
        nc(s->GetUniqueId(&id));
        // GetUniqueId also loads NCCL's configuration files. A blocking override
        // would defeat the deadline even though the per-comm config says zero.
        const char* blocking = std::getenv("NCCL_COMM_BLOCKING");
        if (blocking && std::strtol(blocking, nullptr, 0) == 1)
            throw std::runtime_error("NCCL_COMM_BLOCKING=1 prevents bounded startup; using host exchange");
        {
            NcclGroup group(*s);
            for (int i = 0; i < n; ++i) {
                cu(cudaSetDevice(devs[(size_t)i]));
                NcclConfig214 config;
                nc(s->InitRank(&s->comm[(size_t)i], n, id, i, &config));
            }
            group.finish(deadline);
        }
        for (int i = 0; i < n; ++i) {
            cu(cudaSetDevice(devs[(size_t)i]));
            cu(cudaMalloc((void **)&buf[(size_t)i], (size_t)cnt * 4));
            cu(cudaMalloc((void **)&bad[(size_t)i], 4));
            cu(cudaStreamCreateWithFlags(&str[(size_t)i], cudaStreamNonBlocking));
            cu(cudaMemsetAsync(bad[(size_t)i], 0, 4, str[(size_t)i]));
            rccl_detail::k_fill32<<<256, 256, 0, str[(size_t)i]>>>(buf[(size_t)i], cnt, i);
            cu(cudaGetLastError());
            cuda_nccl_host_round(buf[(size_t)i], 2, cnt / 2, i, false, bad[(size_t)i], str[(size_t)i]);
        }
        {
            NcclGroup group(*s);
            for (int i = 0; i < n; ++i) {
                cu(cudaSetDevice(devs[(size_t)i]));
                nc(s->api.AllReduce(buf[(size_t)i], buf[(size_t)i], (size_t)cnt, RCCL_FLOAT32, RCCL_SUM,
                                    s->comm[(size_t)i], (void *)str[(size_t)i]));
            }
            group.finish(deadline);
        }
        for (int i = 0; i < n; ++i) {
            cu(cudaSetDevice(devs[(size_t)i]));
            cuda_nccl_host_round(buf[(size_t)i], 2, cnt / 2, i, true, bad[(size_t)i], str[(size_t)i]);
            rccl_detail::k_check32<<<256, 256, 0, str[(size_t)i]>>>(buf[(size_t)i], cnt, bad[(size_t)i]);
            cu(cudaGetLastError());
        }
        for (;;) {
            if (!s->wait(deadline, why))
                throw std::runtime_error(why);
            bool pending = false;
            for (int i = 0; i < n; ++i) {
                cu(cudaSetDevice(devs[(size_t)i]));
                const auto r = cudaStreamQuery(str[(size_t)i]);
                if (r == cudaErrorNotReady)
                    pending = true;
                else
                    cu(r);
            }
            if (!pending)
                break;
            if (RcclState::Clock::now() >= deadline)
                throw std::runtime_error("NCCL self-test timed out");
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        unsigned total = 0;
        for (int i = 0; i < n; ++i) {
            cu(cudaSetDevice(devs[(size_t)i]));
            unsigned b = 0;
            cu(cudaMemcpy(&b, bad[(size_t)i], 4, cudaMemcpyDeviceToHost));
            total += b;
        }
        if (total)
            throw std::runtime_error("NCCL self-test sum was wrong in " + std::to_string(total) + " values");
    } catch (const std::exception &e) {
        why = e.what();
        s->abort(); // abort every rank before cudaFree can wait for unfinished work
        cleanup();
        cudaGetLastError();
        return false;
    }
    cleanup();
    st = s;
    why = lib;
    return true;
}

} // namespace fnx
