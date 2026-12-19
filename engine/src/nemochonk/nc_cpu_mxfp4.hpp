// engine/src/nemochonk/nc_cpu_mxfp4.hpp - Runtime-dispatched AVX2+FMA / ARM64 NEON / scalar MXFP4 + K-quant + Strata S_K CPU expert engine.
#pragma once

#include "nc_gguf.hpp"
#include "strata/quant/sk_codecs.hpp"

#include <chrono>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <thread>
#include <vector>

namespace strata::nemochonk {

enum class ExpertFmt : uint8_t {
    MXFP4 = 0, // Official OCP MXFP4 (E2M1 nibbles + UE8M0/32w scales)
    S4_K  = 1, // Strata S4_K (134 B / 256w, fwht64)
    S3_K  = 2, // Strata S3_K (102 B / 256w, fwht64)
    S2_K         = 3, // Strata S2_K (70  B / 256w, fwht64)
    KQUANT       = 4, // Native GGUF K-quant / Q8_0 (see w1_qtype / w2_qtype)
    STRATA_MIXED = 5, // Native .strata v3.1 per-expert mixed codec (w1_code/w2_code in {9=MXFP4, 3=S3_K, 7=S2_E8P} + fwht128)
};

// 40-byte CPU activation Q8_1 block (32 signed int8 quants + float scale d + exact float sum s = d * sum(qs))
struct NcCpuActQ8_1 {
    float d;
    float s;
    int8_t qs[32];
};

// Maximum token batch for one CPU expert job. Non-K-quant paths use groups of up to 8 tokens; the K-quant
// kernels loop over up to 32 tokens per decoded weight tile (used when the AVX-512 tier is active).
constexpr int NC_KQUANT_MAX_GROUP = 32;

// A grouped CPU expert job: ONE expert evaluated across `count` tokens in one pass over weight bytes!
// `count` is 1..8 for MXFP4/S_K/STRATA_MIXED, 1..NC_KQUANT_MAX_GROUP for K-quant groups.
struct CpuExpertGroup {
    ExpertFmt fmt = ExpertFmt::MXFP4;
    NcQuantType w1_qtype = NcQuantType::MXFP4_OCP;
    NcQuantType w2_qtype = NcQuantType::MXFP4_OCP;
    const uint8_t* w1_packed = nullptr;  // MXFP4 w1, K-quant w1, or S_K w1 bytes
    const uint8_t* w1_scale  = nullptr;  // MXFP4 w1 UE8M0 scales (null for K-quant / S_K)
    const uint8_t* w2_packed = nullptr;  // MXFP4 w2, K-quant w2, or S_K w2 bytes
    const uint8_t* w2_scale  = nullptr;  // MXFP4 w2 UE8M0 scales (null for K-quant / S_K)
    const uint8_t* e8p_table = nullptr;  // 256x8 E8P codebook for STRATA_MIXED S2_E8P
    uint8_t w1_code = 9;                 // STRATA_MIXED: 9=MXFP4, 3=S3_K, 7=S2_E8P
    uint8_t w2_code = 9;                 // STRATA_MIXED: 9=MXFP4, 3=S3_K, 7=S2_E8P
    int count = 0;                       // 1..8 tokens, or up to NC_KQUANT_MAX_GROUP for K-quant
    int token_idx[NC_KQUANT_MAX_GROUP] = {};
    float weight[NC_KQUANT_MAX_GROUP]  = {};
};

// Backwards-compatible single-token task helper (used by unit tests)
struct CpuExpertTask {
    const uint8_t* w1_packed = nullptr;
    const uint8_t* w1_scale  = nullptr;
    const uint8_t* w2_packed = nullptr;
    const uint8_t* w2_scale  = nullptr;
    const float*   latent_in = nullptr;
    float          weight    = 1.0f;
    int            token_idx = 0;
};

// Active CPU ISA name ("avx512-vnni", "avx2-fma", "neon", or "scalar")
const char* active_mxfp4_cpu_isa() noexcept;
bool nc_cpu_has_avx2() noexcept;
bool nc_cpu_has_avx512() noexcept;

// Logical CPUs this process may run on: its affinity mask on Linux (a container cpuset, taskset, numactl),
// std::thread::hardware_concurrency() elsewhere. Always >= 1.
int nc_usable_cpu_count();
// Default CpuMxfp4Pool size when --cpu-threads is not given. The pool's workers spin while they wait for work,
// so this must not oversubscribe the CPUs counted by nc_usable_cpu_count(). Always >= 1.
int nc_auto_cpu_threads();

// Runtime-dispatched K-quant CPU activation quantizer & dot products (used by CpuMxfp4Pool & unit tests)
void nc_quant_f32_to_q8_1_cpu(const float* x, NcCpuActQ8_1* out, int K) noexcept;
void nc_f32_to_bf16_cpu(const float* src, uint16_t* dst, size_t n) noexcept;
float nc_kquant_dot_q8_1_cpu(NcQuantType qt, const uint8_t* row, const NcCpuActQ8_1* act, int K) noexcept;
void nc_kquant_row_multi_tok_cpu(NcQuantType qt, const uint8_t* row,
                                 const NcCpuActQ8_1* const* act_ptrs, int cnt, int K, float* out_m) noexcept;
// Explicit ISA selection for parity tests and benchmarking: 0 = scalar, 1 = AVX2+FMA, 2 = fastest supported tier
// (AVX-512 VNNI only for Q6_K, AVX2 for the other K-quants), 3 = force AVX-512 VNNI for every K-quant.
// Supports up to NC_KQUANT_MAX_GROUP tokens. Falls back to the best supported tier at or below `isa` when a tier
// is unavailable on this CPU/build.
void nc_kquant_row_multi_tok_cpu_isa(int isa, NcQuantType qt, const uint8_t* row,
                                     const NcCpuActQ8_1* const* act_ptrs, int cnt, int K, float* out_m) noexcept;

// STRATA_NC_NUMA_ROWS: two pools (one per socket) share each decode job by rows: part 0 takes the lower w1 rows and the
// upper w2 rows, part 1 the others (crossed so each expert is 2 VMAs). Pool `part` computes its half of
// every expert's w1 rows into the shared intermediate, both meet at a barrier, then each computes its half of the w2
// output rows straight into the common output. Each node holds the matching half of every expert's rows.
struct NcRowSplit {
    std::vector<float> inter;               // shared intermediate (tokens x inter_dim), sized by the owner
    struct alignas(64) Slot { std::atomic<uint64_t> v{0}; };
    Slot p0_done[2];                        // per part (own cache line): count of row jobs whose w1 phase is done
};

class CpuMxfp4Pool {
public:
    explicit CpuMxfp4Pool(int num_threads = 0);
    // STRATA_NC_NUMA_SPLIT: one thread per listed CPU, each pinned to it (thread 0 = the async coordinator).
    explicit CpuMxfp4Pool(const std::vector<int>& cpus);
    ~CpuMxfp4Pool();

    CpuMxfp4Pool(const CpuMxfp4Pool&) = delete;
    CpuMxfp4Pool& operator=(const CpuMxfp4Pool&) = delete;

    int num_threads() const { return num_threads_; }

    // Fast grouped execution (1..8 tokens per expert read): supports MXFP4 + K-quants + S4_K + S3_K + S2_K!
    void run_groups(const CpuExpertGroup* groups, int n_groups,
                    const float* latent_in_all, float* out_accum, int n_tokens,
                    int latent_dim, int inter_dim, float clamp_scale);

    // Zero-syscall async dispatch on persistent coordinator thread
    // signal (optional, STRATA_NC_CPU_SIGNAL): host-mapped flag set to signal_val once out_accum is complete, so a GPU
    // stream can wait on it without the host in the loop. With a signal the groups are copied (the caller may free them).
    void start_groups_async(const CpuExpertGroup* groups, int n_groups,
                            const float* latent_in_all, float* out_accum, int n_tokens,
                            int latent_dim, int inter_dim, float clamp_scale,
                            volatile uint32_t* signal = nullptr, uint32_t signal_val = 0,
                            CpuMxfp4Pool* partner = nullptr, const float* partner_out = nullptr,
                            bool rows = false);
    void set_row_split(NcRowSplit* rs, int part) { rs_ = rs; rs_part_ = part; }
    // partner (STRATA_NC_NUMA_SPLIT): a pool on the other node already started on the rest of the groups; this job
    // waits for it, adds its partner_out into out_accum, then signals. n_groups may then be 0.
    void wait_groups_async();

    // Single-task convenience wrapper (unit tests)
    void run_tasks(const CpuExpertTask* tasks, int n_tasks,
                   float* out_accum, int n_tokens,
                   int latent_dim, int inter_dim, float clamp_scale);

private:
    void worker_loop(int tid);
    void async_loop();
    void run_single_range(int tid);

    int num_threads_ = 1;
    bool use_avx2_ = false;
    bool use_avx512_ = false;
    std::vector<std::thread> workers_;
    std::atomic<bool> stop_{false};
    std::atomic<uint64_t> epoch_{0};
    std::atomic<int> done_count_{0};
    std::atomic<int> sleeping_workers_{0};
    std::mutex worker_mu_;
    std::condition_variable worker_cv_;

    const CpuExpertGroup* cur_groups_ = nullptr;
    int cur_n_groups_ = 0;
    const float* cur_latent_all_ = nullptr;
    float* cur_out_ = nullptr;
    int cur_n_tokens_ = 0;
    int cur_latent_dim_ = 768;
    int cur_inter_dim_ = 4096;
    float cur_clamp_ = 16.0f;

    // Pre-transformed activation caches
    bool has_sk_groups_ = false;
    bool has_kq_groups_ = false;
    bool has_strata_groups_ = false;
    int  cur_total_group_toks_ = 0;
    std::vector<strata::quant::sk::BlockQ8_1_G64> sk_x_q8_;
    std::vector<strata::quant::sk::BlockQ8_1_G64> strata_x_q8_;
    std::vector<NcCpuActQ8_1> kq_x_q8_;
    std::vector<NcCpuActQ8_1> kq_inter_q8_;
    std::vector<int> grp_inter_off_;
    std::vector<float> inter_buf_;
    std::vector<float> tls_out_;
    std::atomic<int> phase_{0};
    std::atomic<int> next_work_{0};

    // Persistent async coordinator thread for GPU/CPU overlap
    std::thread async_thread_;
    std::atomic<uint64_t> async_epoch_{0};
    std::atomic<bool> async_done_{true};
    volatile uint32_t* async_signal_ = nullptr;
    uint32_t async_signal_val_ = 0;
    std::vector<CpuExpertGroup> async_groups_copy_;
    CpuMxfp4Pool* async_partner_ = nullptr;
    bool async_rows_ = false, cur_rows_req_ = false;
    NcRowSplit* rs_ = nullptr;
    int rs_part_ = 0;
    uint64_t rs_count_ = 0;
    int cur_w1_lo_ = 0, cur_w1_hi_ = 0, cur_w2_lo_ = 0, cur_w2_hi_ = 0;
    float* cur_inter_ = nullptr;
    const float* async_partner_out_ = nullptr;
    std::vector<int> pin_cpus_;
    // NC_PROF_THREADS: per-thread entry / exit time of each phase, relative to the phase start (decode jobs).
    bool prof_thr_ = false;
    std::chrono::steady_clock::time_point phase_t0_{};
    std::vector<double> thr_in_us_, thr_out_us_;
    double thr_acc_[2][5] = {};   // per phase: mean in, max in, mean out, min out, max out
    long thr_jobs_ = 0;
    void pin_self(int tid);
    std::atomic<int> async_sleeping_{0};
    std::mutex async_mu_;
    std::condition_variable async_cv_;
    const CpuExpertGroup* async_groups_ = nullptr;
    int async_n_groups_ = 0;
    const float* async_latent_all_ = nullptr;
    float* async_out_ = nullptr;
    int async_n_tokens_ = 0;
    int async_latent_dim_ = 768;
    int async_inter_dim_ = 4096;
    float async_clamp_ = 16.0f;
    std::chrono::steady_clock::time_point async_t_start_{};
};

// Runtime-dispatched single-row MXFP4 dot product (AVX2+FMA -> ARM64 NEON -> scalar)
float mxfp4_dot_f32_avx2(const uint8_t* packed_row, const uint8_t* scale_row,
                         const float* x, int K) noexcept;

// Internal AVX2+FMA hooks (compiled in nc_cpu_mxfp4_avx2.cpp, called only when nc_cpu_has_avx2())
#if defined(NC_HAVE_AVX2_TU)
float nc_mxfp4_dot_f32_avx2_impl(const uint8_t* packed_row, const uint8_t* scale_row,
                                 const float* x, int K) noexcept;
void nc_mxfp4_gemv_4rows_avx2_impl(const uint8_t* packed_base, size_t packed_stride,
                                   const uint8_t* scale_base,  size_t scale_stride,
                                   const float* x, int K, float out4[4]) noexcept;
void nc_mxfp4_row_multi_tok_avx2_impl(const uint8_t* packed_row, const uint8_t* scale_row,
                                      const float* const* x_ptrs, int cnt, int K, float* out_m) noexcept;

void nc_quant_f32_to_q8_1_avx2_impl(const float* x, NcCpuActQ8_1* out, int K) noexcept;
void nc_q4k_row_multi_tok_avx2_impl(const uint8_t* row, const NcCpuActQ8_1* const* act_ptrs,
                                    int cnt, int K, float* out_m) noexcept;
void nc_q6k_row_multi_tok_avx2_impl(const uint8_t* row, const NcCpuActQ8_1* const* act_ptrs,
                                    int cnt, int K, float* out_m) noexcept;
void nc_q5k_row_multi_tok_avx2_impl(const uint8_t* row, const NcCpuActQ8_1* const* act_ptrs,
                                    int cnt, int K, float* out_m) noexcept;
float nc_s2_e8p_dot_q8_1_avx2_impl(const uint8_t* raw, const uint8_t* e8p_tab,
                                   const strata::quant::sk::BlockQ8_1_G64* x, size_t n) noexcept;
void nc_s2_e8p_gemm_q8_1_avx2_impl(const uint8_t* weights, const uint8_t* e8p_tab,
                                   const strata::quant::sk::BlockQ8_1_G64* xs,
                                   float* out, size_t nrows, size_t ncols, size_t cnt) noexcept;
void nc_q3k_row_multi_tok_avx2_impl(const uint8_t* row, const NcCpuActQ8_1* const* act_ptrs,
                                    int cnt, int K, float* out_m) noexcept;
void nc_q8_0_row_multi_tok_avx2_impl(const uint8_t* row, const NcCpuActQ8_1* const* act_ptrs,
                                     int cnt, int K, float* out_m) noexcept;
void nc_iq2xxs_row_multi_tok_avx2_impl(const uint8_t* row, const NcCpuActQ8_1* const* act_ptrs,
                                       int cnt, int K, float* out_m) noexcept;
void nc_iq2xs_row_multi_tok_avx2_impl(const uint8_t* row, const NcCpuActQ8_1* const* act_ptrs,
                                      int cnt, int K, float* out_m) noexcept;
void nc_iq3xxs_row_multi_tok_avx2_impl(const uint8_t* row, const NcCpuActQ8_1* const* act_ptrs,
                                       int cnt, int K, float* out_m) noexcept;
void nc_mxfp4blk_row_multi_tok_avx2_impl(const uint8_t* row, const NcCpuActQ8_1* const* act_ptrs,
                                         int cnt, int K, float* out_m) noexcept;
void nc_f32_to_bf16_avx2_impl(const float* src, uint16_t* dst, size_t n) noexcept;
#endif

// Internal AVX-512 VNNI hooks (compiled in nc_cpu_mxfp4_avx512.cpp, called only when nc_cpu_has_avx512())
#if defined(NC_HAVE_AVX512_TU)
void nc_q4k_row_multi_tok_avx512_impl(const uint8_t* row, const NcCpuActQ8_1* const* act_ptrs,
                                      int cnt, int K, float* out_m) noexcept;
void nc_q6k_row_multi_tok_avx512_impl(const uint8_t* row, const NcCpuActQ8_1* const* act_ptrs,
                                      int cnt, int K, float* out_m) noexcept;
void nc_q5k_row_multi_tok_avx512_impl(const uint8_t* row, const NcCpuActQ8_1* const* act_ptrs,
                                      int cnt, int K, float* out_m) noexcept;
void nc_q3k_row_multi_tok_avx512_impl(const uint8_t* row, const NcCpuActQ8_1* const* act_ptrs,
                                      int cnt, int K, float* out_m) noexcept;
void nc_mxfp4blk_row_multi_tok_avx512_impl(const uint8_t* row, const NcCpuActQ8_1* const* act_ptrs,
    int cnt, int K, float* out_m) noexcept;
void nc_q8_0_row_multi_tok_avx512_impl(const uint8_t* row, const NcCpuActQ8_1* const* act_ptrs,
                                       int cnt, int K, float* out_m) noexcept;
float nc_mxfp4_dot_f32_avx512_impl(const uint8_t* packed_row, const uint8_t* scale_row,
                                   const float* x, int K) noexcept;
void nc_mxfp4_gemv_4rows_avx512_impl(const uint8_t* packed_base, size_t packed_stride,
                                     const uint8_t* scale_base,  size_t scale_stride,
                                     const float* x, int K, float out4[4]) noexcept;
void nc_mxfp4_row_multi_tok_avx512_impl(const uint8_t* packed_row, const uint8_t* scale_row,
                                        const float* const* x_ptrs, int cnt, int K, float* out_m) noexcept;
#endif

}  // namespace strata::nemochonk
