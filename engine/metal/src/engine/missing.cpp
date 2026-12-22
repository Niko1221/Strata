// metal/src/engine/missing.cpp - what a kernel entry point that has no Metal implementation yet does when called.
//
// Default: say which one and stop (exit code 86), so a run never continues on outputs nobody wrote.
// STRATA_METAL_STUBS=log: say it once per entry point and return (outputs untouched) - for listing which entry points a
// code path reaches, never for answers.
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <set>
#include <string>

namespace strata::metal_engine {

void missing(const char* name) {
    static const bool log_only = [] {
        const char* v = std::getenv("STRATA_METAL_STUBS");
        return v != nullptr && std::string(v) == "log";
    }();
    if (!log_only) {
        std::fprintf(stderr, "strata metal: %s has no Metal implementation yet\n", name);
        std::fflush(stderr);
        std::_Exit(86);
    }
    static std::mutex mu;
    static std::set<std::string> seen;
    std::lock_guard<std::mutex> lk(mu);
    if (seen.insert(name).second) std::fprintf(stderr, "strata metal: STUB %s\n", name);
}

}  // namespace strata::metal_engine

// ---- Metal control vector (ESP / llama.cpp cvec) host state + shared unified-memory on/off flag
#include "strata/kernels/cvec.hpp"
#include <atomic>
#include <cstring>
#include <vector>
namespace strata::metal_engine {
struct MetalCvecHost {
    std::mutex mu;
    strata::kernels::Cvec meta{};
    std::vector<float> dir_host;
    std::vector<float> s_host;
    std::vector<float> s_scaled;
    float scale_host = 0.0f;
    int on_host = 0;
    int* on_gpu = nullptr;
    float* s_gpu = nullptr;
    uint64_t gen = 0;
};
MetalCvecHost& metal_cvec_host() {
    static MetalCvecHost h;
    return h;
}
void metal_cvec_bind(int* on_gpu_ptr, float* s_gpu_ptr) {
    auto& h = metal_cvec_host();
    std::lock_guard<std::mutex> lk(h.mu);
    h.on_gpu = on_gpu_ptr;
    h.s_gpu = s_gpu_ptr;
    if (h.on_gpu) *h.on_gpu = h.on_host;
    if (h.s_gpu && !h.s_scaled.empty()) std::memcpy(h.s_gpu, h.s_scaled.data(), h.s_scaled.size() * sizeof(float));
}
uint64_t metal_cvec_gen() {
    auto& h = metal_cvec_host();
    std::lock_guard<std::mutex> lk(h.mu);
    return h.gen;
}
void metal_cvec_copy_tables(std::vector<float>& dir, std::vector<float>& s, int& on) {
    auto& h = metal_cvec_host();
    std::lock_guard<std::mutex> lk(h.mu);
    dir = h.dir_host;
    s = h.s_scaled;
    on = h.on_host;
}
}  // namespace strata::metal_engine

namespace strata::kernels {
const Cvec& cvec() {
    return strata::metal_engine::metal_cvec_host().meta;
}
bool cvec_upload(const std::vector<float>& dir, const std::vector<float>& s, int mode, int first, int last,
                 int64_t n_embd, int64_t hc, std::string& err) {
    if (n_embd < 1 || n_embd > 4096) { err = "control vector: unsupported n_embd"; return false; }
    if (s.empty() || dir.size() != s.size() * (size_t) n_embd) { err = "control vector: bad table sizes"; return false; }
    auto& h = strata::metal_engine::metal_cvec_host();
    std::lock_guard<std::mutex> lk(h.mu);
    h.dir_host = dir;
    h.s_host = s;
    h.s_scaled = s;
    h.scale_host = 1.0f;
    h.on_host = 1;
    if (h.on_gpu) *h.on_gpu = 1;
    if (h.s_gpu) std::memcpy(h.s_gpu, h.s_scaled.data(), h.s_scaled.size() * sizeof(float));
    h.meta.dir = h.dir_host.data();
    h.meta.s = h.s_scaled.data();
    h.meta.on = &h.on_host;
    h.meta.mode = mode;
    h.meta.first = first;
    h.meta.last = last;
    h.meta.n_embd = n_embd;
    h.meta.hc = hc;
    h.meta.steered.assign(s.size(), false);
    for (size_t l = 0; l < s.size(); ++l) h.meta.steered[l] = s[l] != 0.0f;
    ++h.gen;
    return true;
}
bool cvec_replicate(std::string&) { return true; }
void cvec_set_scale(float scale) {
    auto& h = strata::metal_engine::metal_cvec_host();
    std::lock_guard<std::mutex> lk(h.mu);
    if (!h.meta.loaded()) return;
    if (scale < 0.0f) scale = 0.0f;
    if (scale > 1.0f) scale = 1.0f;
    if (scale == h.scale_host) return;
    h.scale_host = scale;
    const int v = scale > 0.0f ? 1 : 0;
    h.on_host = v;
    h.s_scaled.resize(h.s_host.size());
    for (size_t i = 0; i < h.s_host.size(); ++i) h.s_scaled[i] = h.s_host[i] * scale;
    if (h.on_gpu) *h.on_gpu = v;
    if (h.s_gpu && v != 0) std::memcpy(h.s_gpu, h.s_scaled.data(), h.s_scaled.size() * sizeof(float));
}
float cvec_scale() {
    auto& h = strata::metal_engine::metal_cvec_host();
    std::lock_guard<std::mutex> lk(h.mu);
    return h.meta.loaded() ? h.scale_host : 0.0f;
}
void cvec_set_enabled(bool on) { cvec_set_scale(on ? 1.0f : 0.0f); }
bool cvec_enabled() {
    auto& h = strata::metal_engine::metal_cvec_host();
    std::lock_guard<std::mutex> lk(h.mu);
    return h.meta.loaded() && h.scale_host > 0.0f;
}
bool cvec_tables(const float** dir, const float** s, const int** on) {
    auto& h = strata::metal_engine::metal_cvec_host();
    std::lock_guard<std::mutex> lk(h.mu);
    if (!h.meta.loaded()) return false;
    *dir = h.dir_host.data();
    *s = h.s_scaled.data();
    *on = &h.on_host;
    return true;
}
void cvec_apply(float*, int64_t, int64_t, int64_t, const float*, int64_t, const float*, int64_t, bool, void*) {
    // Dispatched directly inside Metal Window::layer / Window::prompt_chunk
}
}  // namespace strata::kernels

// an uncaught exception or abort on the Metal build prints where it came from (macOS gives no core dump by default and
// lldb needs a debugging permission a user's session may not have)
#include <csignal>
#include <signal.h>
#include <execinfo.h>
#include <exception>
#include <unistd.h>
#include <dirent.h>
#include <sys/resource.h>
#include <mach/mach.h>
namespace {
[[noreturn]] void metal_terminate() {
    void* fr[64];
    const int n = backtrace(fr, 64);
    const char msg[] = "strata metal: terminate - the call stack:\n";
    (void) !write(2, msg, sizeof msg - 1);
    backtrace_symbols_fd(fr, n, 2);
    std::abort();
}
const bool g_terminate_set = (std::set_terminate(metal_terminate), true);
// a crash (SIGSEGV / SIGBUS) prints its call stack too: macOS keeps no report for a command-line process by default
void metal_crash(int sig, siginfo_t* si, void*) {
    void* fr[64];
    const int n = backtrace(fr, 64);
    char msg[160];
    const int m = std::snprintf(msg, sizeof msg, "strata metal: crashed (signal %d at address %p) - the call stack:\n", sig,
                                si ? si->si_addr : nullptr);
    (void) !write(2, msg, (size_t) m);
    backtrace_symbols_fd(fr, n, 2);
    {   // what the process held when it crashed (a crash inside the system's Metal compiler has no other clue): descriptors against the limit, memory
        struct rlimit rl {};
        getrlimit(RLIMIT_NOFILE, &rl);
        int fds = 0;
        if (DIR* d = opendir("/dev/fd")) {
            while (readdir(d) != nullptr) ++fds;
            closedir(d);
        }
        task_vm_info_data_t ti;
        mach_msg_type_number_t cnt = TASK_VM_INFO_COUNT;
        const bool ok = task_info(mach_task_self(), TASK_VM_INFO, (task_info_t) &ti, &cnt) == KERN_SUCCESS;
        char m2[256];
        const int k = std::snprintf(m2, sizeof m2, "strata metal: open descriptors %d (limit %llu / %llu), virtual %.1f GB, footprint %.2f GB, resident %.2f GB\n", fds,
                                    (unsigned long long) rl.rlim_cur, (unsigned long long) rl.rlim_max, ok ? ti.virtual_size / 1e9 : -1.0,
                                    ok ? ti.phys_footprint / 1e9 : -1.0, ok ? ti.resident_size / 1e9 : -1.0);
        (void) !write(2, m2, (size_t) k);
    }
    signal(sig, SIG_DFL);
    raise(sig);
}
bool set_crash() {
    struct sigaction sa {};
    sa.sa_sigaction = metal_crash;
    sa.sa_flags = SA_SIGINFO;
    sigaction(SIGSEGV, &sa, nullptr);
    sigaction(SIGBUS, &sa, nullptr);
    return true;
}
const bool g_crash_set = set_crash();
}  // namespace
