// A return from main while the GEMM warm-up thread is still running (strata/program/warmup_thread.hpp).  The test runs itself as a
// child, where a stand-in for cuBLAS registers its teardown with atexit while the thread is in it, as cuBLAS does.  The child
// returns 1 from main, as a refused start does: the exit code must be 1, and the thread must not find the library torn down.
// No GPU, no model.
#include "strata/program/warmup_thread.hpp"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <thread>

#if !defined(_WIN32)
#include <sys/wait.h>
#include <unistd.h>

namespace {
std::atomic<bool> library_up{false};

void warm() {
    std::atexit([] { library_up = false; });
    library_up = true;
    std::this_thread::sleep_for(std::chrono::milliseconds(200));
    if (!library_up) ::_exit(42);   // where cublasGemmEx crashed
}

int child() {
    strata::program::warmup::Join join;
    strata::program::warmup::start(warm);
    while (!library_up) std::this_thread::yield();
    return 1;
}
}  // namespace
#endif

int main(int argc, char** argv) {
#if defined(_WIN32)
    (void) argc; (void) argv;
    std::puts("warmup_thread_test: the child run is POSIX-only here; skipped");
    return 77;
#else
    if (argc == 2) return child();
    const int st = std::system(("'" + std::string(argv[0]) + "' child").c_str());
    const int code = WIFEXITED(st) ? WEXITSTATUS(st) : -1;
    std::printf("warmup_thread_test: exit code %d, expected 1\n", code);
    return code == 1 ? 0 : 1;
#endif
}
