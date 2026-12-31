#pragma once
// =============================================================================
// ncsy_cpu_moe.hpp - Concurrent CPU miss-compute pool for NemoChonk SYCL engine.
// Computes routed MoE experts (W1 [4096x768] -> ReLU2 -> [FWHT128] -> W2 [768x4096])
// on host CPU threads asynchronously while the Intel GPU executes mixer, shared expert,
// and VRAM-resident routed experts. Portable across Windows and Linux (x86_64 AVX2 +
// scalar fallback).
// =============================================================================
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <thread>
#include <vector>

namespace ncsy {

// A packed CPU worker consumes the GPU's SOA-16 weights directly. The
// caller checks both projections before converting the pinned slab.
using CpuSoaDot = void (*)(const uint8_t*, int, int, int, const float*, float*, const uint8_t*);
CpuSoaDot cpu_soa16_kernel(int code);

struct CpuMoeJob {
    const uint8_t* slab = nullptr;
    const uint8_t* w2_ptr = nullptr; // optional W2 address for split GGUF or SOA-16
    uint32_t w2_off = 0;
    uint8_t w1_code = 0;
    uint8_t w2_code = 0;
    uint8_t rot1 = 0;
    uint8_t rot2 = 0;
    const float* x_raw = nullptr;   // [768] unrotated latent input
    const float* x_rot = nullptr;   // [768] FWHT128-rotated latent input
    float* out = nullptr;           // [768] output buffer
    CpuSoaDot soa1 = nullptr, soa2 = nullptr;
};

struct CpuMoeTables {
    alignas(32) float e8p_mag[256][8];
    alignas(32) uint32_t sign8[256][8];
    alignas(32) float s3_lo[256][4];
    alignas(32) float s3_hi[256][8];
    float mx_one[256];
    float mx_half[256];
    float div255[256];
    uint8_t e8p_raw[2048];
    bool built = false;

    void build(const uint8_t* e8p);
};

// Runtime ISA dispatch (defined in ncsy_cpu_moe_avx2.cpp)
bool cpu_supports_avx2();
void cpu_fwht128_buf(float* x, int nblocks);
void cpu_post128_relu2_fwht(float* h, bool do_fwht);
void cpu_rows_dot_avx2(const CpuMoeTables& T, int code, const uint8_t* base, int rows, int K,
                       int r0, int nrows, const float* x, float* out, const int* nz8, int nnz8,
                       const uint8_t* nz32 = nullptr);
void cpu_rows_dot_scalar(const CpuMoeTables& T, int code, const uint8_t* base, int rows, int K,
                         int r0, int nrows, const float* x, float* out, const int* nz8, int nnz8,
                         const uint8_t* nz32 = nullptr);

// Persistent low-latency CPU expert pool with async submit() + wait() for GPU overlap.
class CpuMoePool {
public:
    static constexpr int W1_N = 4096, W1_K = 768;
    static constexpr int W2_N = 768,  W2_K = 4096;
    static constexpr int P1_BLK = 128;              // 128 rows = 1 FWHT block -> 32 items/job
    static constexpr int P1_ITEMS = W1_N / P1_BLK;  // 32
    static constexpr int P2_BLK = 16;               // 16 rows -> 48 items/job
    static constexpr int P2_ITEMS = W2_N / P2_BLK;  // 48

    CpuMoeTables T;
    bool use_avx2 = false;
    int nthreads = 1;

    explicit CpuMoePool(const uint8_t* e8p_table, int threads = 0);
    ~CpuMoePool();

    CpuMoePool(const CpuMoePool&) = delete;
    CpuMoePool& operator=(const CpuMoePool&) = delete;

    // Launch `n` independent expert jobs asynchronously on worker threads.
    // `jobs` and the buffers they point to must remain valid until wait() returns.
    void submit(const CpuMoeJob* jobs, int n);

    // Help drain any remaining work items and wait until all submitted jobs finish.
    static constexpr int MAX_JOBS = 32;

    void wait();

    bool busy() const { return active_batch_.load(std::memory_order_acquire); }

private:
    static constexpr int64_t CLOSED = -(1LL << 40);

    std::vector<std::thread> workers_;
    std::mutex wake_mu_;
    std::condition_variable wake_cv_;
    alignas(64) std::atomic<int64_t> ctr_{CLOSED};
    alignas(64) std::atomic<uint32_t> wake_gen_{0};
    alignas(64) std::atomic<int> done_items_{0};
    alignas(64) std::atomic<bool> active_batch_{false};
    std::atomic<bool> stop_{false};

    const CpuMoeJob* jobs_ = nullptr;
    int njobs_ = 0;
    int total_items_ = 0;
    int p1_total_ = 0;

    // Per-job intermediate hidden buffer [njobs][4096], sparse non-zero 8-group list [njobs][512], and 32-group bitmap [njobs][128]
    std::vector<float> h_buf_;
    std::vector<int> nz8_buf_;
    std::vector<uint8_t> nz32_buf_;
    std::atomic<int> nnz8_[MAX_JOBS];
    std::atomic<int> p1_left_[MAX_JOBS];
    std::atomic<int> p1_done_jobs_{0};

    void worker_loop(int tid);
    void run_item(int item);
    void drain_items();
};

}  // namespace ncsy
