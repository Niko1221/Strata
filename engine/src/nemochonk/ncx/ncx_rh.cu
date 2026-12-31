// ncx_rh.cu - cross-process expert helper for ncx (see ncx_rh.hpp / ncx_rh_shm.hpp). Built into both the CUDA and the HIP ncx.
#include "ncx_rh.hpp"

#if defined(_WIN32)
// POSIX shared memory only for now: the Windows builds keep linking and report the mode as unavailable
#include <cstdio>
#include <cstdlib>
namespace ncx {
namespace rh {
void* shm_create(const std::string&, uint64_t, std::string& err) { err = "not available on Windows"; return nullptr; }
void* shm_open_existing(const std::string&, uint64_t&, std::string& err) { err = "not available on Windows"; return nullptr; }
void shm_close(void*, uint64_t) {}
void shm_remove(const std::string&) {}
}  // namespace rh
RhLead::~RhLead() {}
bool RhLead::open(const std::string&, const Pack&, int, int, std::string& err, bool&) { err = "the cross-process expert helper is not available on Windows"; return false; }
bool RhLead::start(const std::vector<uint8_t>&, float, std::string& err) { err = "not available on Windows"; return false; }
void RhLead::begin_token(int) {}
void RhLead::dispatch(int, const int32_t*, const float*, const __nv_bfloat16*, cudaStream_t) {}
void RhLead::finish(int, const int32_t*, const float*, const float*, const uint8_t*, __nv_bfloat16*, cudaStream_t) {}
void RhLead::check_alive() {}
void RhLead::fail(const char*) { std::_Exit(7); }
void RhLead::watch() {}
int rh_serve_main(const std::string&, const std::string&, int, int) { std::fprintf(stderr, "--rhelper-serve is not available on Windows\n"); return 1; }
}  // namespace ncx
#else

#include <errno.h>
#include <fcntl.h>
#include <poll.h>
#include <signal.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

#include "ncx_arch.hpp"
#include "ncx_sys_sync.cuh"

namespace ncx {

namespace rh {

void* shm_create(const std::string& name, uint64_t bytes, std::string& err) {
    const std::string n = "/" + name;
    shm_unlink(n.c_str());
    const int fd = shm_open(n.c_str(), O_CREAT | O_EXCL | O_RDWR, 0600);
    if (fd < 0) { err = "shm_open(" + n + "): " + std::strerror(errno); return nullptr; }
    if (ftruncate(fd, (off_t)bytes) != 0) { err = "ftruncate(" + n + "): " + std::strerror(errno); ::close(fd); shm_unlink(n.c_str()); return nullptr; }
    void* p = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    ::close(fd);
    if (p == MAP_FAILED) { err = "mmap(" + n + "): " + std::strerror(errno); shm_unlink(n.c_str()); return nullptr; }
    std::memset(p, 0, bytes);
    return p;
}

void* shm_open_existing(const std::string& name, uint64_t& bytes, std::string& err) {
    const std::string n = "/" + name;
    const int fd = shm_open(n.c_str(), O_RDWR, 0);
    if (fd < 0) { err = "shm_open(" + n + "): " + std::strerror(errno) + " (is the helper running?)"; return nullptr; }
    struct stat sb;
    if (fstat(fd, &sb) != 0 || sb.st_size < (off_t)sizeof(Hdr)) { err = "shm " + n + ": bad size"; ::close(fd); return nullptr; }
    bytes = (uint64_t)sb.st_size;
    void* p = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    ::close(fd);
    if (p == MAP_FAILED) { err = "mmap(" + n + "): " + std::strerror(errno); return nullptr; }
    return p;
}

void shm_close(void* p, uint64_t bytes) {
    if (p) munmap(p, bytes);
}

void shm_remove(const std::string& name) { shm_unlink(("/" + name).c_str()); }

}  // namespace rh

namespace {

using bf16 = __nv_bfloat16;

#define RCK(x)                                                                                                  \
    do {                                                                                                        \
        cudaError_t e_ = (x);                                                                                   \
        if (e_ != cudaSuccess) {                                                                                \
            std::fprintf(stderr, "[ncx-rh] GPU error %s at %s:%d: %s\n", #x, __FILE__, __LINE__, cudaGetErrorString(e_)); \
            std::fflush(stderr);                                                                                \
            std::_Exit(7); /* not exit(): with kernels waiting on the other process its clean-up does not end */ \
        }                                                                                                       \
    } while (0)
// the same in the engine: the client gets the reason, and the server starts the engine again, as for a lost helper
#define LCK(x)                                                                                                  \
    do {                                                                                                        \
        cudaError_t e_ = (x);                                                                                   \
        if (e_ != cudaSuccess) {                                                                                \
            std::fprintf(stderr, "[ncx-rh] GPU error %s at %s:%d: %s\n", #x, __FILE__, __LINE__, cudaGetErrorString(e_)); \
            fail("the expert helper hand-off failed (GPU error)");                                              \
        }                                                                                                       \
    } while (0)

double now_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

bool pid_alive(int pid) { return pid > 0 && (kill(pid, 0) == 0 || errno != ESRCH); }

// ---- kernels ------------------------------------------------------------------------------------------------------------

// spin until *flag >= want (wrap-safe); false on quit / dead / timeout (a timeout marks the block dead with `code`)
__device__ bool rh_wait(const uint32_t* flag, uint32_t want, const uint32_t* quit, uint32_t* dead, uint32_t code, unsigned long long tmo) {
    if ((int32_t)(sys_load_acquire_u32(flag) - want) >= 0) return true;
    const unsigned long long t0 = sys_ticks();
    unsigned it = 0;
    while ((int32_t)(sys_load_acquire_u32(flag) - want) < 0) {
        if ((++it & 255u) == 0) {
            if (sys_load_acquire_u32(quit) != 0 || sys_load_acquire_u32(dead) != 0) return false;
            if (sys_ticks() - t0 > tmo) { sys_store_release_u32(dead, code); return false; }
        }
    }
    return true;
}

// lead, T <= 8: publish ids, weights and latent of this layer call straight into the shared block, then in_flag
__global__ void k_rh_send(uint32_t* in_flag, const uint32_t* c0, int32_t* h_ids, float* h_wts, uint32_t* h_lat, const int32_t* __restrict__ ids,
                          const float* __restrict__ wts, const uint32_t* __restrict__ lat, int T) {
    volatile int32_t* mi = h_ids;
    volatile float* mw = h_wts;
    volatile uint32_t* ml = h_lat;
    for (int i = threadIdx.x; i < T * rh::kTopK; i += blockDim.x) { mi[i] = ids[i]; mw[i] = wts[i]; }
    for (int i = threadIdx.x; i < T * (rh::kLat / 2); i += blockDim.x) ml[i] = lat[i];
    __syncthreads();
    if (threadIdx.x == 0) {
        sys_fence();
        sys_store_release_u32(in_flag, *c0 + 1);
    }
}

// lead, T > 8: the inputs were copied by DMA (stream-ordered before this kernel): publish in_flag
__global__ void k_rh_post(uint32_t* in_flag, const uint32_t* c0) {
    sys_fence();
    sys_store_release_u32(in_flag, *c0 + 1);
}

// wait until flag >= *c + 1 (one thread)
__global__ void k_rh_wait(const uint32_t* flag, const uint32_t* c, const uint32_t* quit, uint32_t* dead, uint32_t code, unsigned long long tmo) {
    rh_wait(flag, *c + 1, quit, dead, code, tmo);
    sys_fence();
}

// lead: (optionally wait for the helper, then) combine this card's pairs in k order with the helper's contribution:
// ps = the helper's weighted partial sum per row, added after this card's own pairs
// blockDim must be 256 (768 = 3 x 256 columns per thread)
__global__ void __launch_bounds__(256) k_rh_combine(const uint32_t* hflag, const uint32_t* c0, const uint32_t* quit, uint32_t* dead, unsigned long long tmo,
                                                    const float* __restrict__ y0, const float* ps, const int32_t* __restrict__ ids,
                                                    const float* __restrict__ wts, const uint8_t* __restrict__ own1, bf16* __restrict__ out) {
    if (hflag) {
        if (threadIdx.x == 0) {
            rh_wait(hflag, *c0 + 1, quit, dead, rh::DEAD_LEAD_TIMEOUT, tmo);
            sys_fence();
        }
        __syncthreads();
    }
    const int t = blockIdx.x;
    float pv[3];
    const volatile float* vp = ps + (size_t)t * rh::kLat;
#pragma unroll
    for (int u = 0; u < 3; ++u) pv[u] = vp[threadIdx.x + u * 256];
#pragma unroll
    for (int u = 0; u < 3; ++u) {
        const int j = threadIdx.x + u * 256;
        float acc = 0.f;
        for (int k = 0; k < rh::kTopK; ++k) {
            const size_t p = (size_t)t * rh::kTopK + k;
            const float w = wts[p];
            if (w == 0.f) continue;
            if (!own1[ids[p]]) acc = fmaf(y0[p * rh::kLat + j], w, acc);
        }
        out[(size_t)t * rh::kLat + j] = __float2bfloat16_rn(acc + pv[u]);
    }
}

__global__ void k_rh_inc(uint32_t* c) { *c += 1; }

// helper, T <= 8: wait for this call's inputs and copy them to device buffers
__global__ void k_rh_recv(const uint32_t* in_flag, const uint32_t* c1, const uint32_t* quit, uint32_t* dead, unsigned long long tmo, const int32_t* h_ids,
                          const float* h_wts, const uint32_t* h_lat, int32_t* ids, float* wts, uint32_t* lat, int T) {
    __shared__ int ok;
    if (threadIdx.x == 0) {
        ok = rh_wait(in_flag, *c1 + 1, quit, dead, rh::DEAD_HELPER_TIMEOUT, tmo) ? 1 : 0;
        sys_fence();
    }
    __syncthreads();
    const volatile int32_t* mi = h_ids;
    const volatile float* mw = h_wts;
    const volatile uint32_t* ml = h_lat;
    for (int i = threadIdx.x; i < T * rh::kTopK; i += blockDim.x) {
        int32_t v = ok ? mi[i] : 0;
        if (v < 0 || v >= 512) v = 0;
        ids[i] = v;
        wts[i] = ok ? mw[i] : 0.f;
    }
    for (int i = threadIdx.x; i < T * (rh::kLat / 2); i += blockDim.x) lat[i] = ok ? ml[i] : 0u;
}

// helper: weighted sum of the pairs this card owns, one row per token (out may be the shared block)
__global__ void __launch_bounds__(256) k_rh_psum(const ExpDesc* __restrict__ tab, const int32_t* __restrict__ ids, const float* __restrict__ wts,
                                                 const float* __restrict__ y, float* out) {
    const int t = blockIdx.x;
    volatile float* vo = out + (size_t)t * rh::kLat;
#pragma unroll
    for (int u = 0; u < 3; ++u) {
        const int j = threadIdx.x + u * 256;
        float acc = 0.f;
        for (int k = 0; k < rh::kTopK; ++k) {
            const size_t p = (size_t)t * rh::kTopK + k;
            const float w = wts[p];
            if (w == 0.f || tab[ids[p]].base == nullptr) continue;
            acc = fmaf(y[p * rh::kLat + j], w, acc);
        }
        vo[j] = acc;
    }
}

// helper: publish out_flag for this call and advance the call counter
__global__ void k_rh_signal(uint32_t* out_flag, uint32_t* c1) {
    sys_fence();
    const uint32_t w = *c1 + 1;
    sys_store_release_u32(out_flag, w);
    *c1 = w;
}

}  // namespace

// =========================================================================================================================
// lead side
// =========================================================================================================================
RhLead::~RhLead() {
    watch_stop_ = true;
    if (watch_.joinable()) watch_.join();
    if (hdr_) {
        rh::hstore(hdr_->quit, 1);
        if (registered_) cudaHostUnregister(base_);
        rh::shm_close(base_, bytes_);
    }
    if (d_c0_) cudaFree(d_c0_);
    if (d_ps_) cudaFree(d_ps_);
}

bool RhLead::open(const std::string& name, const Pack& pack, int tmax, int want_rows, std::string& err, bool& starting) {
    name_ = name;
    starting = false;
    if (pack.is_gguf) { err = "the expert helper needs a .strata pack, not a GGUF file"; return false; }
    base_ = rh::shm_open_existing(name, bytes_, err);
    if (!base_) { starting = true; return false; }
    hdr_ = (rh::Hdr*)base_;
    if (hdr_->magic == 0) { err = "the helper is still starting"; starting = true; return false; }
    if (hdr_->magic != rh::kMagic || hdr_->version != rh::kVersion || hdr_->total_bytes != bytes_) { err = "helper block " + name + ": bad magic / version / size"; return false; }
    if (hdr_->n_moe != (uint32_t)pack.moe_ids.size() || hdr_->n_exp != (uint32_t)pack.n_experts || hdr_->pack_size != pack.size || hdr_->sec4_len != pack.sec_len[4]) {
        err = "the helper serves another pack";
        return false;
    }
    if ((uint32_t)tmax > hdr_->max_T) { err = "the helper accepts " + std::to_string(hdr_->max_T) + " rows per forward, the engine uses " + std::to_string(tmax) + " (--rh-max-t on the helper)"; return false; }
    helper_pid_ = (int)hdr_->helper_pid;
    const double t0 = now_s();
    for (;;) {
        if (!pid_alive(helper_pid_)) { err = "helper process " + std::to_string(helper_pid_) + " is gone"; return false; }
        const uint32_t s = rh::hload(hdr_->helper_state);
        if (s == rh::ST_IDLE) break;
        // a working helper is idle again moments after its last engine ended; one that hangs must not hold up the start
        if (now_s() - t0 > (s == rh::ST_LOADING ? 120 : 3)) { err = "the helper does not become idle (state " + std::to_string(s) + ")"; return false; }
        usleep(20000);
    }
    tmax_ = std::min(std::max(tmax, want_rows), (int)hdr_->max_T);
    cudaError_t e = cudaHostRegister(base_, bytes_, cudaHostRegisterPortable | cudaHostRegisterMapped);
    if (e != cudaSuccess) { err = std::string("cudaHostRegister of the helper block: ") + cudaGetErrorString(e); cudaGetLastError(); return false; }
    registered_ = true;
    void* dp = nullptr;
    e = cudaHostGetDevicePointer(&dp, base_, 0);
    if (e != cudaSuccess || !dp) { err = std::string("cudaHostGetDevicePointer: ") + cudaGetErrorString(e); cudaGetLastError(); return false; }
    dbase_ = (uint8_t*)dp;
    dhdr_ = (rh::Hdr*)dp;
    if (cudaMalloc(&d_c0_, 4) != cudaSuccess || cudaMemset(d_c0_, 0, 4) != cudaSuccess) { err = "cudaMalloc (counter)"; return false; }
    if (cudaMalloc(&d_ps_, (size_t)std::max(tmax_, 1) * rh::kLat * 4) != cudaSuccess) { err = "cudaMalloc (partial sums)"; return false; }
    return true;
}

bool RhLead::start(const std::vector<uint8_t>& owner, float clamp, std::string& err) {
    const size_t n = (size_t)hdr_->n_moe * hdr_->n_exp;
    if (owner.size() != n) { err = "owner mask size"; return false; }
    uint8_t* mask = (uint8_t*)base_ + hdr_->off_mask;
    for (size_t g = 0; g < n; ++g) mask[g] = owner[g] == 1 ? 1 : 0;
    const uint32_t tmo_ms = 30000u;  // the helper's wait for this engine (its host may be busy between layers)
    const uint32_t lead_ms = 5000u;  // this engine's wait for one layer of the helper (milliseconds when it works)
    tmo_ticks_ = (unsigned long long)lead_ms * sys_ticks_per_ms(0);
    hdr_->lead_pid = (uint32_t)getpid();
    hdr_->lead_tmax = (uint32_t)tmax_;
    hdr_->clamp = clamp;
    hdr_->timeout_ms = tmo_ms;
    rh::hstore(hdr_->in_flag, 0);
    rh::hstore(hdr_->out_flag, 0);
    rh::hstore(hdr_->ring_head, 0);
    rh::hstore(hdr_->ring_tail, 0);
    rh::hstore(hdr_->dead, 0);
    rh::hstore(hdr_->quit, 0);
    ring_head_ = 0;
    session_ = rh::hload(hdr_->lead_ready) + 1;
    if (session_ == 0) session_ = 1;
    if (session_ == rh::hload(hdr_->helper_ready)) ++session_;
    rh::hstore(hdr_->lead_ready, session_);
    const double t0 = now_s();
    for (;;) {
        if (rh::hload(hdr_->helper_ready) == session_) break;
        if (rh::hload(hdr_->helper_state) == rh::ST_FAILED) { err = std::string("helper: ") + hdr_->helper_err; return false; }
        if (!pid_alive(helper_pid_)) { err = "the helper process exited while loading"; return false; }
        if (now_s() - t0 > 900) { err = "the helper did not finish loading in 900 s"; return false; }
        usleep(20000);
    }
    watch_ = std::thread([this]() { watch(); });
    return true;
}

void RhLead::fail(const char* reason) {
    static std::atomic_flag once = ATOMIC_FLAG_INIT;
    if (once.test_and_set()) for (;;) usleep(100000);  // the other thread is ending the process
    const uint32_t d = rh::hload(hdr_->dead);
    char why[160];
    if (reason) std::snprintf(why, sizeof why, "%s", reason);
    else if (d == rh::DEAD_LEAD_TIMEOUT) std::snprintf(why, sizeof why, "the expert helper did not answer in time");
    else if (d == rh::DEAD_HELPER_TIMEOUT) std::snprintf(why, sizeof why, "the expert helper timed out waiting for this engine");
    else if (d == rh::DEAD_HELPER_ERROR) std::snprintf(why, sizeof why, "the expert helper failed");
    else std::snprintf(why, sizeof why, "the expert helper (process %d) is gone", helper_pid_);
    std::fprintf(stderr, "[ncx] rhelper: %s; stopping (the server restarts the engine)\n", why);
    std::fflush(stderr);
    std::printf("ERR %s\n", why);  // the reason the client reads
    std::fflush(stdout);
    std::_Exit(7);
}

void RhLead::check_alive() {
    if (rh::hload(hdr_->dead) == rh::DEAD_NONE && pid_alive(helper_pid_)) return;
    fail();
}

void RhLead::watch() {
    const int fd = (int)syscall(SYS_pidfd_open, (pid_t)helper_pid_, 0);  // readable when the process has ended, also while nobody has collected it
    double dead_t0 = 0;
    while (!watch_stop_) {
        bool gone;
        if (fd >= 0) { pollfd p{fd, POLLIN, 0}; gone = poll(&p, 1, 200) > 0; }
        else { usleep(200000); gone = !pid_alive(helper_pid_); }
        if (!gone && !watch_stop_ && rh::hload(hdr_->dead) != rh::DEAD_NONE) {  // the helper gave up but its process lives: the engine thread sees it at its next check;
            if (dead_t0 == 0) dead_t0 = now_s();                               // an engine that stands still somewhere else is ended here
            else if (now_s() - dead_t0 > 10) fail();
        }
        if (!gone || watch_stop_) continue;
        uint32_t none = rh::DEAD_NONE;  // releases the kernels that wait for the helper; what they then compute is caught by check_result
        __atomic_compare_exchange_n(&hdr_->dead.v, &none, (uint32_t)rh::DEAD_HELPER_GONE, false, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE);
        for (int i = 0; i < 100 && !watch_stop_; ++i) usleep(10000);  // the engine thread ends the process at its next check; an idle engine is ended here
        if (!watch_stop_) fail();
    }
    if (fd >= 0) close(fd);
}

void RhLead::begin_token(int T) {
    check_alive();
    if (T > tmax_) {
        char why[160];
        std::snprintf(why, sizeof why, "the expert helper takes %d rows per forward, this one has %d", tmax_, T);
        fail(why);
    }
    while ((uint32_t)(ring_head_ - rh::hload(hdr_->ring_tail)) >= (uint32_t)rh::kRing) {
        check_alive();
        std::this_thread::yield();
    }
    hdr_->ring[ring_head_ % rh::kRing] = T;
    ++ring_head_;
    rh::hstore(hdr_->ring_head, ring_head_);
}

void RhLead::dispatch(int T, const int32_t* d_ids, const float* d_wts, const bf16* d_lat, cudaStream_t st) {
    uint32_t* in_flag = rh::dev_flag(dhdr_, &rh::Hdr::in_flag);
    if (T <= rh::kDirectT) {
        k_rh_send<<<1, 256, 0, st>>>(in_flag, d_c0_, (int32_t*)(dbase_ + hdr_->off_ids), (float*)(dbase_ + hdr_->off_wts), (uint32_t*)(dbase_ + hdr_->off_lat),
                                     d_ids, d_wts, (const uint32_t*)d_lat, T);
        return;
    }
    uint8_t* hb = (uint8_t*)base_;
    LCK(cudaMemcpyAsync(hb + hdr_->off_ids, d_ids, (size_t)T * rh::kTopK * 4, cudaMemcpyDeviceToHost, st));
    LCK(cudaMemcpyAsync(hb + hdr_->off_wts, d_wts, (size_t)T * rh::kTopK * 4, cudaMemcpyDeviceToHost, st));
    LCK(cudaMemcpyAsync(hb + hdr_->off_lat, d_lat, (size_t)T * rh::kLat * 2, cudaMemcpyDeviceToHost, st));
    k_rh_post<<<1, 1, 0, st>>>(in_flag, d_c0_);
}

void RhLead::finish(int T, const int32_t* d_ids, const float* d_wts, const float* d_y0, const uint8_t* d_own1, bf16* d_out, cudaStream_t st) {
    uint32_t* out_flag = rh::dev_flag(dhdr_, &rh::Hdr::out_flag);
    uint32_t* quit = rh::dev_flag(dhdr_, &rh::Hdr::quit);
    uint32_t* dead = rh::dev_flag(dhdr_, &rh::Hdr::dead);
    if (T <= rh::kDirectT) {
        const float* ps = (const float*)(dbase_ + hdr_->off_ps);
        k_rh_combine<<<T, 256, 0, st>>>(out_flag, d_c0_, quit, dead, tmo_ticks_, d_y0, ps, d_ids, d_wts, d_own1, d_out);
    } else {
        k_rh_wait<<<1, 1, 0, st>>>(out_flag, d_c0_, quit, dead, rh::DEAD_LEAD_TIMEOUT, tmo_ticks_);
        LCK(cudaMemcpyAsync(d_ps_, (uint8_t*)base_ + hdr_->off_ps, (size_t)T * rh::kLat * 4, cudaMemcpyHostToDevice, st));
        k_rh_combine<<<T, 256, 0, st>>>(nullptr, d_c0_, quit, dead, tmo_ticks_, d_y0, d_ps_, d_ids, d_wts, d_own1, d_out);
    }
    k_rh_inc<<<1, 1, 0, st>>>(d_c0_);
}

// =========================================================================================================================
// helper side
// =========================================================================================================================
namespace {

std::string g_rh_name;
void rh_on_signal(int sig) {
    if (!g_rh_name.empty()) rh::shm_remove(g_rh_name);
    signal(sig, SIG_DFL);
    raise(sig);
}

struct HelperShard {
    uint8_t* d_sec = nullptr;
    ExpDesc* d_tab = nullptr;
    uint64_t bytes = 0;
    uint32_t n = 0;
    std::vector<uint8_t> mask;
    void release() {
        if (d_sec) cudaFree(d_sec);
        if (d_tab) cudaFree(d_tab);
        d_sec = nullptr;
        d_tab = nullptr;
        bytes = 0;
        n = 0;
        mask.clear();
    }
};

// upload the experts with mask[g] == 1 into one device buffer (256-byte aligned slabs) and build the descriptor table
bool helper_upload(const Pack& pack, const std::vector<uint8_t>& mask, HelperShard& out, std::string& err) {
    const size_t total = pack.experts.size();
    auto fix_flags = [&](const Expert& x) {  // same fix as PeerExperts::upload / Engine::setup_experts: MXFP4 slabs are not rotated
        uint16_t fl = x.flags;
        if (x.c1 == C_MXFP4) fl &= (uint16_t)~1u;
        if (x.c2 == C_MXFP4) fl &= (uint16_t)~2u;
        return fl;
    };
    std::vector<int64_t> loff(total, -1);
    uint64_t bytes = 0;
    uint32_t n = 0;
    for (size_t g = 0; g < total; ++g) {
        if (!mask[g]) continue;
        loff[g] = (int64_t)bytes;
        bytes += (pack.experts[g].bytes + 255u) & ~255u;
        ++n;
    }
    uint8_t* d_sec = nullptr;
    if (cudaMalloc(&d_sec, std::max<uint64_t>(bytes, 256)) != cudaSuccess) {
        cudaGetLastError();
        char b[160];
        std::snprintf(b, sizeof b, "cannot allocate %.2f GiB of expert slabs", bytes / 1073741824.0);
        err = b;
        return false;
    }
    struct Blk { size_t first, last; uint64_t lo, hi; };
    std::vector<Blk> blks;
    {
        size_t first = 0, lastg = 0;
        bool open = false;
        uint64_t lo = 0;
        for (size_t g = 0; g < total; ++g) {
            if (!mask[g]) continue;
            if (!open) { first = g; lo = (uint64_t)loff[g]; open = true; }
            lastg = g;
            const uint64_t end = (uint64_t)loff[g] + pack.experts[g].bytes;
            if (end - lo >= (64ull << 20)) { blks.push_back({first, g, lo, end}); open = false; }
        }
        if (open) blks.push_back({first, lastg, lo, (uint64_t)loff[lastg] + pack.experts[lastg].bytes});
    }
    std::atomic<size_t> next{0};
    std::atomic<bool> failed{false};
    std::vector<std::thread> th;
    int dev = 0;
    cudaGetDevice(&dev);
    for (int t = 0; t < 6; ++t)
        th.emplace_back([&]() {
            cudaSetDevice(dev);
            const size_t HB = 192ull << 20;
            uint8_t* hb = nullptr;
            cudaStream_t s = nullptr;
            if (cudaMallocHost(&hb, HB) != cudaSuccess || cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking) != cudaSuccess) { failed = true; return; }
            while (!failed) {
                const size_t i = next.fetch_add(1);
                if (i >= blks.size()) break;
                const Blk& b = blks[i];
                if (b.hi - b.lo > HB) { failed = true; break; }
                for (size_t g = b.first; g <= b.last && !failed; ++g) {
                    if (!mask[g]) continue;
                    if (!pack.pread_all(hb + ((uint64_t)loff[g] - b.lo), pack.experts[g].off, pack.experts[g].bytes)) failed = true;
                }
                if (failed) break;
                if (cudaMemcpyAsync(d_sec + b.lo, hb, b.hi - b.lo, cudaMemcpyHostToDevice, s) != cudaSuccess || cudaStreamSynchronize(s) != cudaSuccess) failed = true;
            }
            cudaStreamDestroy(s);
            cudaFreeHost(hb);
        });
    for (auto& x : th) x.join();
    if (failed) { cudaFree(d_sec); err = "expert upload failed (read or copy error)"; return false; }
    std::vector<ExpDesc> tab(total, ExpDesc{nullptr, 0, 0, 0, 0});
    for (size_t g = 0; g < total; ++g) {
        if (!mask[g]) continue;
        const Expert& x = pack.experts[g];
        tab[g] = ExpDesc{d_sec + loff[g], x.w2off, x.c1, x.c2, fix_flags(x)};
    }
    ExpDesc* d_tab = nullptr;
    if (cudaMalloc(&d_tab, total * sizeof(ExpDesc)) != cudaSuccess || cudaMemcpy(d_tab, tab.data(), total * sizeof(ExpDesc), cudaMemcpyHostToDevice) != cudaSuccess) {
        cudaGetLastError();
        cudaFree(d_sec);
        err = "cannot allocate the descriptor table";
        return false;
    }
    out.d_sec = d_sec;
    out.d_tab = d_tab;
    out.bytes = bytes;
    out.n = n;
    out.mask = mask;
    return true;
}

}  // namespace

int rh_serve_main(const std::string& model, const std::string& name, int max_T, int chunk) {
    if (model.empty() || name.empty()) { std::fprintf(stderr, "usage: ncx --rhelper-serve NAME --model PACK [--rh-max-t N] [--rh-chunk N]\n"); return 1; }
    if (max_T < rh::kDirectT) max_T = 4096;
#if defined(STRATA_USE_HIP)
    {
        const char* sp = std::getenv("NCX_SPIN");
        if (sp == nullptr || sp[0] != '0') (void)hipSetDeviceFlags(hipDeviceScheduleSpin);
    }
#endif
    const double t_start = now_s();
    Pack pack;
    std::string err;
    if (!pack.open(model, err)) { std::fprintf(stderr, "[ncx-rh] %s\n", err.c_str()); return 1; }
    if (pack.is_gguf) { std::fprintf(stderr, "[ncx-rh] the expert helper needs a .strata pack, not a GGUF file\n"); return 1; }
    const int n_moe = (int)pack.moe_ids.size(), n_exp = pack.n_experts;
    if (n_moe <= 0 || n_exp != 512 || pack.experts.size() != (size_t)n_moe * n_exp) { std::fprintf(stderr, "[ncx-rh] unexpected expert directory\n"); return 1; }
    RCK(cudaSetDevice(0));
    ArchInfo arch;
    if (!detect_arch(0, arch)) { std::fprintf(stderr, "[ncx-rh] no GPU\n"); return 1; }
    ArchConfig acfg = arch_table(arch.cls);
    arch_vram_rules(acfg, arch);
    arch_apply_env(acfg);
    set_expert_shapes(acfg.w1_rows_per_warp, acfg.w2_passes, acfg.expert_int8 ? 1 : 0);
    g_expert_i8 = acfg.expert_i8;
    set_grouped_dp4a(arch.sm >= 61 ? acfg.grouped_dp4a : 0);
    set_grouped_prefill(acfg.grouped_prefill);
    set_bw_experts(acfg.bw_experts);
    set_grouped_f16(acfg.grouped_f16);
    set_grouped_i8(acfg.grouped_i8);
    arch_print(arch, acfg);
    const bool use_graph = acfg.graphs;
    // rows of a prompt chunk computed at a time: the pairs are grouped by expert, so larger pieces make larger (faster) groups and need more buffers
    const int CH = std::min(std::max(chunk, rh::kDirectT), max_T);

    // ---- device buffers ----
    cudaStream_t s = nullptr;
    RCK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    uint8_t* d_e8p = nullptr;
    RCK(cudaMalloc(&d_e8p, 2048));
    RCK(cudaMemcpy(d_e8p, pack.e8p, 2048, cudaMemcpyHostToDevice));
    int32_t* d_ids = nullptr;
    float* d_wts = nullptr;
    bf16* d_lat = nullptr;
    float* d_ps = nullptr;
    uint32_t* d_c1 = nullptr;
    RCK(cudaMalloc(&d_ids, (size_t)max_T * rh::kTopK * 4));
    RCK(cudaMalloc(&d_wts, (size_t)max_T * rh::kTopK * 4));
    RCK(cudaMalloc(&d_lat, (size_t)max_T * rh::kLat * 2));
    RCK(cudaMalloc(&d_ps, (size_t)max_T * rh::kLat * 4));
    RCK(cudaMalloc(&d_c1, 4));
    ExpertScratch xs;
    RCK(cudaMalloc(&xs.zp, (size_t)CH * rh::kLat * 4));
    RCK(cudaMalloc(&xs.zh, (size_t)CH * rh::kLat * 4));
    RCK(cudaMalloc(&xs.h, (size_t)CH * rh::kTopK * 4096 * 4));
    xs.a = xs.h;
    RCK(cudaMalloc(&xs.y, (size_t)CH * rh::kTopK * rh::kLat * 4));
    RCK(cudaMalloc(&xs.aq, (size_t)CH * rh::kTopK * 8192));
    RCK(cudaMalloc(&xs.as, (size_t)CH * rh::kTopK * 32 * 4));

    size_t fb = 0, tb = 0;
    RCK(cudaMemGetInfo(&fb, &tb));
    const size_t reserve = (640ull << 20) + (size_t)std::max(0, CH - 512) * (256ull << 10);  // runtime + grouped-kernel work buffers
    const uint64_t helper_free = fb > reserve ? fb - reserve : 0;

    // ---- shared block ----
    const rh::Layout L = rh::layout((uint32_t)n_moe, (uint32_t)n_exp, (uint32_t)max_T);
    void* base = rh::shm_create(name, L.total, err);
    if (!base) { std::fprintf(stderr, "[ncx-rh] %s\n", err.c_str()); return 1; }
    g_rh_name = name;
    signal(SIGTERM, rh_on_signal);
    signal(SIGINT, rh_on_signal);
    signal(SIGHUP, rh_on_signal);
    rh::Hdr* hdr = (rh::Hdr*)base;
    hdr->magic = rh::kMagic;
    hdr->version = rh::kVersion;
    hdr->total_bytes = L.total;
    hdr->n_moe = (uint32_t)n_moe;
    hdr->n_exp = (uint32_t)n_exp;
    hdr->max_T = (uint32_t)max_T;
    hdr->helper_pid = (uint32_t)getpid();
    hdr->pack_size = pack.size;
    hdr->sec4_len = pack.sec_len[4];
    hdr->helper_free = helper_free;
    std::snprintf(hdr->helper_dev, sizeof hdr->helper_dev, "%s", arch.name.c_str());
    hdr->off_ids = L.off_ids;
    hdr->off_wts = L.off_wts;
    hdr->off_lat = L.off_lat;
    hdr->off_ps = L.off_ps;
    hdr->off_mask = L.off_mask;
    {
        cudaError_t e = cudaHostRegister(base, L.total, cudaHostRegisterPortable | cudaHostRegisterMapped);
        if (e != cudaSuccess) { std::fprintf(stderr, "[ncx-rh] host register of the shared block: %s\n", cudaGetErrorString(e)); rh::shm_remove(name); return 1; }
    }
    uint8_t* dbase = nullptr;
    RCK(cudaHostGetDevicePointer((void**)&dbase, base, 0));
    rh::Hdr* dhdr = (rh::Hdr*)dbase;
    uint32_t* f_in = rh::dev_flag(dhdr, &rh::Hdr::in_flag);
    uint32_t* f_out = rh::dev_flag(dhdr, &rh::Hdr::out_flag);
    uint32_t* f_quit = rh::dev_flag(dhdr, &rh::Hdr::quit);
    uint32_t* f_dead = rh::dev_flag(dhdr, &rh::Hdr::dead);
    const int32_t* h_ids_d = (const int32_t*)(dbase + L.off_ids);
    const float* h_wts_d = (const float*)(dbase + L.off_wts);
    const uint32_t* h_lat_d = (const uint32_t*)(dbase + L.off_lat);
    float* h_ps_d = (float*)(dbase + L.off_ps);
    uint8_t* hb = (uint8_t*)base;
    rh::hstore(hdr->helper_state, rh::ST_IDLE);
    std::fprintf(stderr, "[ncx-rh] helper %s on %s: block /dev/shm/%s (%.1f MiB, up to %d rows per forward, chunk %d), %.2f GiB VRAM offered for experts, graphs %s; ready in %.1fs\n",
                 name.c_str(), arch.name.c_str(), name.c_str(), L.total / 1048576.0, max_T, CH, helper_free / 1073741824.0, use_graph ? "on" : "off", now_s() - t_start);
    std::fflush(stderr);

    HelperShard shard;
    uint32_t served = rh::hload(hdr->lead_ready);
    for (;;) {
        // ---- wait for a lead ----
        while (rh::hload(hdr->lead_ready) == served) usleep(2000);
        const uint32_t sess = rh::hload(hdr->lead_ready);
        rh::hstore(hdr->helper_state, rh::ST_LOADING);
        const int lead_pid = (int)hdr->lead_pid;
        const float clamp = hdr->clamp;
        const unsigned long long tmo = (unsigned long long)std::max<uint32_t>(hdr->timeout_ms, 100u) * sys_ticks_per_ms(0);
        std::vector<uint8_t> mask(hb + L.off_mask, hb + L.off_mask + (size_t)n_moe * n_exp);
        const double tl = now_s();
        if (mask != shard.mask) {
            shard.release();
            if (!helper_upload(pack, mask, shard, err)) {
                std::snprintf(hdr->helper_err, sizeof hdr->helper_err, "%s", err.c_str());
                std::fprintf(stderr, "[ncx-rh] session %u: %s\n", sess, err.c_str());
                rh::hstore(hdr->helper_state, rh::ST_FAILED);
                served = sess;
                while (rh::hload(hdr->lead_ready) == served && pid_alive(lead_pid)) usleep(20000);
                rh::hstore(hdr->helper_state, rh::ST_IDLE);
                continue;
            }
        }
        hdr->helper_shard_bytes = shard.bytes;
        hdr->helper_experts = shard.n;
        hdr->helper_load_s = (float)(now_s() - tl);
        RCK(cudaMemset(d_c1, 0, 4));
        RCK(cudaDeviceSynchronize());
        cudaGraphExec_t ge[rh::kDirectT + 1] = {};
        int seen[rh::kDirectT + 1] = {};
        size_t fb2 = 0, tb2 = 0;
        cudaMemGetInfo(&fb2, &tb2);
        std::fprintf(stderr, "[ncx-rh] session %u: lead pid %d, %u experts (%.2f GiB) in %.1fs, VRAM free %.2f GiB\n", sess, lead_pid, shard.n,
                     shard.bytes / 1073741824.0, now_s() - tl, fb2 / 1073741824.0);
        std::fflush(stderr);
        rh::hstore(hdr->helper_ready, sess);
        rh::hstore(hdr->helper_state, rh::ST_SERVING);

        const ExpDesc* tab = shard.d_tab;
        auto enqueue = [&](int T) {
            for (int slot = 0; slot < n_moe; ++slot) {
                const ExpDesc* tl_ = tab + (size_t)slot * n_exp;
                if (T <= rh::kDirectT) {
                    k_rh_recv<<<1, 256, 0, s>>>(f_in, d_c1, f_quit, f_dead, tmo, h_ids_d, h_wts_d, h_lat_d, d_ids, d_wts, (uint32_t*)d_lat, T);
                    set_expert_rows(T);
                    launch_expert_prep(d_lat, T, xs, s);
                    launch_expert_pairs(tl_, d_ids, nullptr, T * rh::kTopK, rh::kTopK, clamp, d_e8p, xs, s);
                    k_rh_psum<<<T, 256, 0, s>>>(tl_, d_ids, d_wts, xs.y, h_ps_d);
                } else {
                    k_rh_wait<<<1, 1, 0, s>>>(f_in, d_c1, f_quit, f_dead, rh::DEAD_HELPER_TIMEOUT, tmo);
                    RCK(cudaMemcpyAsync(d_ids, hb + L.off_ids, (size_t)T * rh::kTopK * 4, cudaMemcpyHostToDevice, s));
                    RCK(cudaMemcpyAsync(d_wts, hb + L.off_wts, (size_t)T * rh::kTopK * 4, cudaMemcpyHostToDevice, s));
                    RCK(cudaMemcpyAsync(d_lat, hb + L.off_lat, (size_t)T * rh::kLat * 2, cudaMemcpyHostToDevice, s));
                    for (int r0 = 0; r0 < T; r0 += CH) {
                        const int n = std::min(CH, T - r0);
                        set_expert_rows(n);
                        launch_expert_prep(d_lat + (size_t)r0 * rh::kLat, n, xs, s);
                        launch_expert_pairs(tl_, d_ids + (size_t)r0 * rh::kTopK, nullptr, n * rh::kTopK, rh::kTopK, clamp, d_e8p, xs, s);
                        k_rh_psum<<<n, 256, 0, s>>>(tl_, d_ids + (size_t)r0 * rh::kTopK, d_wts + (size_t)r0 * rh::kTopK, xs.y, d_ps + (size_t)r0 * rh::kLat);
                    }
                    RCK(cudaMemcpyAsync(hb + L.off_ps, d_ps, (size_t)T * rh::kLat * 4, cudaMemcpyDeviceToHost, s));
                }
                k_rh_signal<<<1, 1, 0, s>>>(f_out, d_c1);
            }
        };

        // ---- serve the session ----
        uint32_t tail = 0;
        double idle_t0 = now_s(), last_check = 0;
        long n_fwd = 0;
        bool stop = false;
        while (!stop) {
            const uint32_t head = rh::hload(hdr->ring_head);
            if (head != tail) {
                const int T = hdr->ring[tail % rh::kRing];
                ++tail;
                rh::hstore(hdr->ring_tail, tail);
                if (T <= 0 || T > max_T) {
                    std::fprintf(stderr, "[ncx-rh] bad forward size %d\n", T);
                    rh::hstore(hdr->dead, rh::DEAD_HELPER_ERROR);
                    break;
                }
                ++n_fwd;
                if (T <= rh::kDirectT && use_graph && seen[T] > 0) {
                    if (!ge[T]) {
                        cudaGraph_t gr = nullptr;
                        RCK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
                        enqueue(T);
                        RCK(cudaStreamEndCapture(s, &gr));
                        RCK(cudaGraphInstantiate(&ge[T], gr, 0));
                        RCK(cudaGraphDestroy(gr));
                    }
                    RCK(cudaGraphLaunch(ge[T], s));
                } else {
                    enqueue(T);
                    if (T <= rh::kDirectT) ++seen[T];
                }
                idle_t0 = now_s();
                continue;
            }
            const double t = now_s();
            if (t - last_check > 0.002) {
                last_check = t;
                if (rh::hload(hdr->quit) != 0 || rh::hload(hdr->dead) != 0 || !pid_alive(lead_pid) || rh::hload(hdr->lead_ready) != sess) stop = true;
                cudaError_t e = cudaStreamQuery(s);
                if (e != cudaSuccess && e != cudaErrorNotReady) {
                    std::fprintf(stderr, "[ncx-rh] GPU error: %s\n", cudaGetErrorString(e));
                    rh::hstore(hdr->dead, rh::DEAD_HELPER_ERROR);
                    std::_Exit(7);
                }
            }
            if (t - idle_t0 > 0.05) usleep(50);
        }
        // ---- end of session: release spinning kernels, drain, back to idle ----
        const uint32_t dead = rh::hload(hdr->dead);
        rh::hstore(hdr->quit, 1);
        RCK(cudaStreamSynchronize(s));
        for (auto& g : ge) if (g) cudaGraphExecDestroy(g);
        std::fprintf(stderr, "[ncx-rh] session %u ended after %ld forwards (%s)\n", sess, n_fwd,
                     dead == rh::DEAD_LEAD_TIMEOUT ? "the lead timed out waiting" : dead == rh::DEAD_HELPER_TIMEOUT ? "timed out waiting for the lead" : dead ? "error" : "lead finished");
        std::fflush(stderr);
        served = sess;
        rh::hstore(hdr->helper_state, rh::ST_IDLE);
    }
    return 0;
}

}  // namespace ncx
#endif  // !_WIN32
