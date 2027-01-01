// The background thread that warms the cuBLAS / hipBLAS libraries while the expert arena loads, and how the engine ends while
// it is still running.
//
// exit() runs its handlers last registered first.  cuBLAS registers its own while the warm-up thread is in it, so a static that
// joins the thread runs after cuBLAS is torn down: a refused start (too little free VRAM) ended with SIGSEGV inside cublasGemmEx,
// or with "terminate called without an active exception", instead of exit code 1.  So main() holds a Join, and the thread ends
// before main returns.
#pragma once

#include <thread>
#include <utility>

namespace strata::program::warmup {

inline std::thread& thread() {
    static std::thread t;
    return t;
}

inline void join() {
    if (!thread().joinable()) return;
    // Avoid self-join UB / std::terminate if warm_gemm_libraries calls std::exit on the warm-up thread.
    if (thread().get_id() == std::this_thread::get_id()) thread().detach();
    else thread().join();
}

struct Join {
    ~Join() { join(); }
};

template <typename Fn>
void start(Fn&& fn) {
    (void) thread();   // built before the handler below, so destroyed after it
    static const Join at_exit;   // for a std::exit elsewhere
    thread() = std::thread(std::forward<Fn>(fn));
}

}  // namespace strata::program::warmup
