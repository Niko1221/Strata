#pragma once

#include <hip/hip_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <string>
#include <vector>
#include <unordered_map>
#include <fstream>
#include <thread>
#include <mutex>
#include <condition_variable>
#include <atomic>
#include <chrono>

#if defined(__linux__) && __has_include(<hrx/hrx_runtime.h>) && __has_include(<hrx/hrx_amdxdna.h>)
#define STRATA_HAS_HRX_HEADERS 1
#include <dlfcn.h>
#include <hrx/hrx_runtime.h>
#include <hrx/hrx_amdxdna.h>
#else
#define STRATA_HAS_HRX_HEADERS 0
#endif

namespace strata::inkling2::hip {

struct NpuMoeTileMeta; // defined in ink_hip_strixhalo_prefill.hip.h

class InkNpuHrx {
public:
    static constexpr int kTileM = 256;   // Unified M=256 tile for BOTH qkvrg (3x256=768) & MoE W13 (0 PDI switches!)
    static constexpr int kTileN = 512;
    static constexpr int kTileK = 2304;
    static constexpr int kMoeBatchTiles = 8;   // Pipeline pack_A(batch k+1) while NPU runs batch k!
    static constexpr int kMaxLayerTiles = 128; // Persistent zero-copy bA_bo_ & bC_bo_ capacity per layer

    InkNpuHrx() = default;
    ~InkNpuHrx() { shutdown(); }

    InkNpuHrx(const InkNpuHrx&) = delete;
    InkNpuHrx& operator=(const InkNpuHrx&) = delete;

    bool ready() const { return ready_; }
    bool w4a8_mode() const { return w4a8_mode_; }
    int moe_npu_experts() const { return ready_ ? moe_npu_exp_ : 0; }

    int choose_npu_rows(int M) const {
        if (!ready_ || w4a8_mode_ || split_frac_ <= 0.0 || M < 1280) return 0;
        if (override_m_ > 0) {
            int r = (override_m_ / kTileM) * kTileM;
            return (r > 0 && r < M) ? r : 0;
        }
        int chunks = (int)std::floor((double)M * split_frac_ / (double)kTileM + 0.5);
        if (chunks < 1) chunks = 1;
        int m_npu = chunks * kTileM;
        if (m_npu >= M) m_npu = ((M - 1) / kTileM) * kTileM;
        return m_npu;
    }

    bool init() {
#if !STRATA_HAS_HRX_HEADERS
        return false;
#else
        const char* ev = std::getenv("STRATA_INK_NPU");
        if (!ev || ev[0] != '1') return false;

        if (const char* ew = std::getenv("STRATA_INK_NPU_W4A8"); ew && ew[0] == '1') {
            w4a8_mode_ = true;
            tile_n_ = 1024;
            split_frac_ = 0.0; // W4A8 mode targets MoE W13; keep dense qkvrg on GPU at full INT8 precision
        }
        if (!w4a8_mode_) {
            if (const char* ef = std::getenv("STRATA_INK_NPU_FRAC"); ef && *ef) {
                double f = std::atof(ef);
                if (f >= 0.0 && f < 0.85) split_frac_ = f;
            }
            if (const char* em = std::getenv("STRATA_INK_NPU_M"); em && *em) {
                override_m_ = std::atoi(em);
            }
        }
        if (const char* eme = std::getenv("STRATA_INK_NPU_MOE_EXP"); eme && *eme) {
            moe_npu_exp_ = std::atoi(eme);
        }
        if (const char* ep = std::getenv("STRATA_INK_NPU_PROF"); ep && ep[0] == '1') {
            prof_ = true;
        }

        std::string dir;
        if (const char* ed = std::getenv("STRATA_INK_NPU_DIR"); ed && *ed) {
            dir = ed;
        } else if (const char* home = std::getenv("HOME"); home && *home) {
            dir = std::string(home) + "/tmp/ink-npu/gemm";
        } else {
            dir = "./npu_kernels";
        }

        const char* xcl_name  = w4a8_mode_ ? "/gemm_w4a8_m256_n1024_k2304.xclbin" : "/gemm_bf16_32x128_m256_k2304.xclbin";
        const char* inst_name = w4a8_mode_ ? "/insts_w4a8_m256_n1024_k2304.bin"   : "/insts_bf16_32x128_m256_k2304.bin";
        auto x2304 = read_file(dir + xcl_name);
        auto i2304 = read_file(dir + inst_name);
        if (x2304.empty() || i2304.empty()) {
            std::fprintf(stderr, "[ink-npu] %s / %s not found in %s; NPU offload disabled\n", xcl_name, inst_name, dir.c_str());
            return false;
        }

        dl_ = dlopen("libhrx.so.0", RTLD_LAZY | RTLD_LOCAL);
        if (!dl_) dl_ = dlopen("libhrx.so", RTLD_LAZY | RTLD_LOCAL);
        if (!dl_) {
            std::fprintf(stderr, "[ink-npu] libhrx.so not found; NPU offload disabled\n");
            return false;
        }

        auto load_sym = [&](auto& fn, const char* name) -> bool {
            fn = reinterpret_cast<std::decay_t<decltype(fn)>>(dlsym(dl_, name));
            if (!fn) {
                std::fprintf(stderr, "[ink-npu] missing symbol %s in libhrx.so\n", name);
                return false;
            }
            return true;
        };

        if (!load_sym(fn_init_, "hrx_gpu_initialize") ||
            !load_sym(fn_shutdown_, "hrx_gpu_shutdown") ||
            !load_sym(fn_dev_get_, "hrx_gpu_device_get") ||
            !load_sym(fn_stream_create_, "hrx_stream_create") ||
            !load_sym(fn_stream_release_, "hrx_stream_release") ||
            !load_sym(fn_stream_dispatch_, "hrx_stream_dispatch") ||
            !load_sym(fn_stream_sync_, "hrx_stream_synchronize") ||
            !load_sym(fn_buf_alloc_, "hrx_buffer_allocate") ||
            !load_sym(fn_buf_release_, "hrx_buffer_release") ||
            !load_sym(fn_buf_map_, "hrx_buffer_map") ||
            !load_sym(fn_buf_unmap_, "hrx_buffer_unmap") ||
            !load_sym(fn_exe_create_, "hrx_amdxdna_executable_create") ||
            !load_sym(fn_exe_release_, "hrx_executable_release") ||
            !load_sym(fn_status_str_, "hrx_status_to_string") ||
            !load_sym(fn_status_ign_, "hrx_status_ignore")) {
            shutdown();
            return false;
        }

        setenv("HRX_GPU_DRIVER", "amdxdna", 1);
        if (!ok(fn_init_(0), "hrx_gpu_initialize") ||
            !ok(fn_dev_get_(0, &dev_), "hrx_gpu_device_get") ||
            !ok(fn_stream_create_(dev_, 0, &nstream_), "hrx_stream_create")) {
            shutdown();
            return false;
        }
        hrx_inited_ = true;

        {
            hrx_const_byte_span_t xspan = { x2304.data(), x2304.size() };
            hrx_amdxdna_executable_run_t r = hrx_amdxdna_executable_run_default();
            r.transaction = { i2304.data(), i2304.size() };
            hrx_amdxdna_executable_entry_point_t ep = hrx_amdxdna_executable_entry_point_default();
            ep.name = w4a8_mode_ ? hrx_string_view_t{ "w4a8", 4 } : hrx_string_view_t{ "gemm_bf16", 9 };
            ep.context_mode = HRX_AMDXDNA_CONTEXT_MODE_CREATE;
            ep.xclbin_ordinal = 0;
            ep.pdi_ordinal = 0;
            ep.runs = &r;
            ep.run_count = 1;
            hrx_amdxdna_executable_create_params_t p = hrx_amdxdna_executable_create_params_default();
            p.xclbins = &xspan;
            p.xclbin_count = 1;
            p.entry_points = &ep;
            p.entry_point_count = 1;
            if (!ok(fn_exe_create_(dev_, &p, &exe_k2304_), "hrx_amdxdna_executable_create")) {
                shutdown();
                return false;
            }
        }

        // Zero-copy persistent A BO & C BO: CPU packs directly into pA_bo_, NPU writes directly into bC_bo_,
        // and GPU reads d_c_bo_gpu_ directly via hipHostRegister (ZERO memcpy, ZERO hipMemcpyAsync)!
        const size_t szA = (size_t)kTileM * kTileK;
        const size_t szB = w4a8_mode_ ? ((size_t)kTileK * tile_n_ / 2) : ((size_t)kTileK * tile_n_);
        const size_t szC = (size_t)kTileM * tile_n_ * sizeof(uint16_t);
        const int max_chunks_per_tile = w4a8_mode_ ? 3 : 5;
        bA_bytes_ = szA * kMaxLayerTiles;
        bC_bytes_ = szC * kMaxLayerTiles * max_chunks_per_tile;
        const auto mty = HRX_MEMORY_TYPE_HOST_LOCAL | HRX_MEMORY_TYPE_DEVICE_VISIBLE;
        const auto usg = HRX_BUFFER_USAGE_DEFAULT | HRX_BUFFER_USAGE_MAPPING_SCOPED;

        if (!ok(fn_buf_alloc_(nstream_, bA_bytes_, mty, usg, &bA_bo_), "alloc bA_bo") ||
            !ok(fn_buf_alloc_(nstream_, bC_bytes_, mty, usg, &bC_bo_), "alloc bC_bo") ||
            !ok(fn_buf_alloc_(nstream_, szB, mty, usg, &bB_warm_), "alloc bB_warm")) {
            shutdown();
            return false;
        }
        if (!ok(fn_buf_map_(bC_bo_, HRX_MAP_READ | HRX_MAP_WRITE, 0, bC_bytes_, &pC_bo_), "map bC_bo")) {
            shutdown();
            return false;
        }
        if (hipHostRegister(pC_bo_, bC_bytes_, hipHostRegisterDefault) != hipSuccess ||
            hipHostGetDevicePointer(reinterpret_cast<void**>(&d_c_bo_gpu_), pC_bo_, 0) != hipSuccess) {
            std::fprintf(stderr, "[ink-npu] hipHostRegister(bC_bo) failed; NPU offload disabled\n");
            shutdown();
            return false;
        }
        c_bo_registered_ = true;

        if (w4a8_mode_) {
            if (!ok(fn_buf_map_(bA_bo_, HRX_MAP_READ | HRX_MAP_WRITE, 0, bA_bytes_, &pA_bo_), "map bA_bo") ||
                hipHostRegister(pA_bo_, bA_bytes_, hipHostRegisterDefault) != hipSuccess ||
                hipHostGetDevicePointer(reinterpret_cast<void**>(&d_a_bo_gpu_), pA_bo_, 0) != hipSuccess) {
                std::fprintf(stderr, "[ink-npu] hipHostRegister(bA_bo) failed; NPU offload disabled\n");
                shutdown();
                return false;
            }
            a_bo_registered_ = true;
        }

        // 1-dispatch warmup so call=1 has zero cold-start latency
        {
            hrx_dispatch_config_t cfg = { {1, 1, 1}, {1, 1, 1}, 0 };
            hrx_buffer_ref_t binds[3] = { { bA_bo_, 0, szA }, { bB_warm_, 0, szB }, { bC_bo_, 0, szC } };
            if (!ok(fn_stream_dispatch_(nstream_, exe_k2304_, 0, &cfg, nullptr, 0, binds, 3, 0), "warmup dispatch") ||
                !ok(fn_stream_sync_(nstream_), "warmup sync")) {
                shutdown();
                return false;
            }
        }

        if (hipEventCreateWithFlags(&ev_quant_, hipEventDisableTiming) != hipSuccess) {
            shutdown();
            return false;
        }

        h_xq_cap_   = (size_t)4096 * kTileK;
        h_btk_cap_  = 65536;
        if (hipHostMalloc(&h_xq_, h_xq_cap_, hipHostMallocDefault) != hipSuccess ||
            hipHostMalloc(&h_moe_off_, 256 * sizeof(int32_t), hipHostMallocDefault) != hipSuccess ||
            hipHostMalloc(&h_moe_btk_, h_btk_cap_ * sizeof(int32_t), hipHostMallocDefault) != hipSuccess ||
            hipHostMalloc(&h_moe_meta_, kMaxLayerTiles * 16, hipHostMallocDefault) != hipSuccess ||
            hipHostGetDevicePointer(&d_moe_meta_gpu_, h_moe_meta_, 0) != hipSuccess ||
            hipHostMalloc(&h_n_tiles_, sizeof(int32_t), hipHostMallocDefault) != hipSuccess ||
            hipHostGetDevicePointer(reinterpret_cast<void**>(&d_n_tiles_gpu_), h_n_tiles_, 0) != hipSuccess) {
            shutdown();
            return false;
        }

        worker_stop_ = false;
        worker_ = std::thread([this] { worker_loop(); });
        ready_ = true;
        std::fprintf(stderr, "[ink-npu] XDNA2 NPU zero-copy M=256 enabled (mode=%s, qkvrg_frac=%.2f, moe_exp=%d, dir=%s)\n",
                     w4a8_mode_ ? "w4a8_n1024" : "int8_n512", split_frac_, moe_npu_exp_, dir.c_str());
        return true;
#endif
    }

    void prepack_weight(const int8_t* W_q8_dev, const float* W_sc_dev, int N, int K) {
#if STRATA_HAS_HRX_HEADERS
        if (!ready_ || split_frac_ <= 0.0 || K != kTileK || N < 2048) return;
        (void)get_or_pack_weight(W_q8_dev, W_sc_dev, N, K);
#else
        (void)W_q8_dev; (void)W_sc_dev; (void)N; (void)K;
#endif
    }

    void init_moe_storage(int n_phys, int n_npu_exp, int N_w13) {
#if STRATA_HAS_HRX_HEADERS
        if (!ready_ || n_npu_exp <= 0) return;
        moe_n_phys_ = n_phys;
        moe_n_exp_  = n_npu_exp;
        moe_n_w13_  = N_w13;
        moe_n_chunks_ = (N_w13 + tile_n_ - 1) / tile_n_; // 3 for W4A8 N=1024, 5 for INT8 N=512
        moe_layer_bos_.assign((size_t)n_phys, nullptr);
        d_moe_wsc_.assign((size_t)n_phys, nullptr);
        const size_t chunk_bytes = w4a8_mode_ ? ((size_t)kTileK * tile_n_ / 2) : ((size_t)kTileK * tile_n_);
        const size_t layer_bytes = (size_t)n_npu_exp * moe_n_chunks_ * chunk_bytes;
        const auto mty = HRX_MEMORY_TYPE_HOST_LOCAL | HRX_MEMORY_TYPE_DEVICE_VISIBLE;
        const auto usg = HRX_BUFFER_USAGE_DEFAULT | HRX_BUFFER_USAGE_MAPPING_SCOPED;
        bool all_ok = true;
        for (int il = 0; il < n_phys; ++il) {
            if (!ok(fn_buf_alloc_(nstream_, layer_bytes, mty, usg, &moe_layer_bos_[il]), "alloc moe_layer_bo")) {
                all_ok = false;
                break;
            }
            if (hipMalloc(&d_moe_wsc_[il], (size_t)n_npu_exp * N_w13 * sizeof(float)) != hipSuccess) {
                all_ok = false;
                break;
            }
        }
        moe_alloc_ok_ = all_ok;
#else
        (void)n_phys; (void)n_npu_exp; (void)N_w13;
#endif
    }

    void prepack_moe_expert(int il, int local_e, const int8_t* W_q8_dev, const float* W_sc_dev, int N, int K) {
#if STRATA_HAS_HRX_HEADERS
        if (!ready_ || !moe_alloc_ok_ || il < 0 || il >= moe_n_phys_ || local_e < 0 || local_e >= moe_n_exp_) return;
        if (K != kTileK || N != moe_n_w13_ || !moe_layer_bos_[il]) return;
        (void)hipMemcpy(d_moe_wsc_[il] + (size_t)local_e * N, W_sc_dev, (size_t)N * sizeof(float), hipMemcpyDeviceToDevice);

        std::vector<int8_t> hW((size_t)N * K);
        if (hipMemcpy(hW.data(), W_q8_dev, hW.size(), hipMemcpyDeviceToHost) != hipSuccess) return;

        const size_t chunk_bytes = w4a8_mode_ ? ((size_t)kTileK * tile_n_ / 2) : ((size_t)kTileK * tile_n_);
        const size_t exp_bytes = (size_t)moe_n_chunks_ * chunk_bytes;
        const size_t exp_off = (size_t)local_e * exp_bytes;
        void* pB = nullptr;
        if (!ok(fn_buf_map_(moe_layer_bos_[il], HRX_MAP_WRITE, exp_off, exp_bytes, &pB), "map moe_layer_bo")) return;
        for (int nc = 0; nc < moe_n_chunks_; ++nc) {
            if (w4a8_mode_) {
                pack_B_64x256_i4_chunk(hW.data(), reinterpret_cast<uint8_t*>(pB) + (size_t)nc * chunk_bytes, N, nc * tile_n_, K);
            } else {
                pack_B_chunk(hW.data(), reinterpret_cast<int8_t*>(pB) + (size_t)nc * chunk_bytes, N, nc * tile_n_, K, 0, kTileK);
            }
        }
        (void)fn_buf_unmap_(moe_layer_bos_[il]);
        moe_ready_ = true;
#else
        (void)il; (void)local_e; (void)W_q8_dev; (void)W_sc_dev; (void)N; (void)K;
#endif
    }

    bool moe_ready() const {
#if STRATA_HAS_HRX_HEADERS
        return ready_ && moe_alloc_ok_ && moe_ready_ && moe_n_exp_ > 0;
#else
        return false;
#endif
    }

    int8_t* a_bo_dev_ptr() const {
#if STRATA_HAS_HRX_HEADERS
        return d_a_bo_gpu_;
#else
        return nullptr;
#endif
    }
    const uint16_t* c_pk_dev_ptr() const {
#if STRATA_HAS_HRX_HEADERS
        return d_c_bo_gpu_;
#else
        return nullptr;
#endif
    }
    const NpuMoeTileMeta* moe_meta_dev_ptr() const {
#if STRATA_HAS_HRX_HEADERS
        return reinterpret_cast<const NpuMoeTileMeta*>(d_moe_meta_gpu_);
#else
        return nullptr;
#endif
    }
    NpuMoeTileMeta* moe_meta_mut_dev_ptr() const {
#if STRATA_HAS_HRX_HEADERS
        return reinterpret_cast<NpuMoeTileMeta*>(d_moe_meta_gpu_);
#else
        return nullptr;
#endif
    }
    int32_t* moe_ntiles_dev_ptr() const {
#if STRATA_HAS_HRX_HEADERS
        return d_n_tiles_gpu_;
#else
        return nullptr;
#endif
    }
    const float* moe_wsc_dev_ptr(int il) const {
#if STRATA_HAS_HRX_HEADERS
        return (il >= 0 && il < (int)d_moe_wsc_.size()) ? d_moe_wsc_[il] : nullptr;
#else
        (void)il; return nullptr;
#endif
    }
    int last_k_halves() const { return 1; }

    bool start_async(
        hipStream_t gpu_stream,
        const int8_t* W_q8_dev, const float* W_sc_dev,
        const int8_t* X_q8_dev, const float* /*X_d_dev*/,
        int m_gpu, int m_npu, int N, int K) {
#if !STRATA_HAS_HRX_HEADERS
        (void)gpu_stream; (void)W_q8_dev; (void)W_sc_dev; (void)X_q8_dev;
        (void)m_gpu; (void)m_npu; (void)N; (void)K;
        return false;
#else
        if (!ready_ || split_frac_ <= 0.0 || m_npu <= 0 || (m_npu % kTileM) != 0) return false;
        if (N < 2048 || K != kTileK) return false;

        const int m_tiles = m_npu / kTileM;
        const int n_chunks = (N + kTileN - 1) / kTileN;
        if (m_tiles * n_chunks > kMaxLayerTiles * 5) return false;
        ensure_host_capacity((size_t)m_npu * K, 0);

        const PackedWeight* pw = get_or_pack_weight(W_q8_dev, W_sc_dev, N, K);
        if (!pw || !pw->bo) return false;

        (void)hipMemcpyAsync(h_xq_, X_q8_dev + (size_t)m_gpu * K, (size_t)m_npu * K,
                             hipMemcpyDeviceToHost, gpu_stream);
        (void)hipEventRecord(ev_quant_, gpu_stream);
        (void)hipEventQuery(ev_quant_);

        {
            std::lock_guard<std::mutex> lk(mu_);
            job_.is_moe = false;
            job_.pw = pw;
            job_.m_npu = m_npu;
            job_.N = N; job_.K = K;
            job_active_ = true;
        }
        cv_.notify_one();
        return true;
#endif
    }

    void wait_and_upload(hipStream_t /*gpu_stream*/, int /*m_npu*/, int /*N*/) {
#if STRATA_HAS_HRX_HEADERS
        if (!ready_) return;
        std::unique_lock<std::mutex> lk(mu_);
        cv_done_.wait(lk, [&] { return !job_active_; });
#endif
    }

    bool start_moe_w13_async(
        hipStream_t gpu_stream,
        int il, int e_gpu, int n_experts,
        const int8_t* X_q8_dev, const int32_t* d_off, const int32_t* d_btk,
        int B, int tot_pairs) {
#if !STRATA_HAS_HRX_HEADERS
        (void)gpu_stream; (void)il; (void)e_gpu; (void)n_experts;
        (void)X_q8_dev; (void)d_off; (void)d_btk; (void)B; (void)tot_pairs;
        return false;
#else
        if (!moe_ready() || il < 0 || il >= moe_n_phys_ || !moe_layer_bos_[il]) return false;
        if (n_experts - e_gpu != moe_n_exp_) return false;

        ensure_host_capacity((size_t)B * kTileK, (size_t)tot_pairs);

        (void)hipMemcpyAsync(h_moe_off_, d_off, (size_t)(n_experts + 1) * sizeof(int32_t), hipMemcpyDeviceToHost, gpu_stream);
        (void)hipMemcpyAsync(h_moe_btk_, d_btk, (size_t)tot_pairs * sizeof(int32_t), hipMemcpyDeviceToHost, gpu_stream);
        (void)hipMemcpyAsync(h_xq_, X_q8_dev, (size_t)B * kTileK, hipMemcpyDeviceToHost, gpu_stream);
        (void)hipEventRecord(ev_quant_, gpu_stream);
        (void)hipEventQuery(ev_quant_);

        {
            std::lock_guard<std::mutex> lk(mu_);
            job_.is_moe = true;
            job_.gpu_packed = false;
            job_.il = il;
            job_.e_gpu = e_gpu;
            job_.n_experts = n_experts;
            job_.B = B;
            job_.K = kTileK;
            job_active_ = true;
        }
        cv_.notify_one();
        return true;
#endif
    }

    bool start_moe_w13_gpu_packed_async(hipStream_t gpu_stream, int il, int e_gpu, int n_experts) {
#if !STRATA_HAS_HRX_HEADERS
        (void)gpu_stream; (void)il; (void)e_gpu; (void)n_experts;
        return false;
#else
        if (!moe_ready() || !a_bo_registered_ || il < 0 || il >= moe_n_phys_ || !moe_layer_bos_[il]) return false;
        if (n_experts - e_gpu != moe_n_exp_) return false;
        (void)hipEventRecord(ev_quant_, gpu_stream);
        (void)hipEventQuery(ev_quant_);
        {
            std::lock_guard<std::mutex> lk(mu_);
            job_.is_moe = true;
            job_.gpu_packed = true;
            job_.il = il;
            job_.e_gpu = e_gpu;
            job_.n_experts = n_experts;
            job_.B = 0;
            job_.K = kTileK;
            job_active_ = true;
        }
        cv_.notify_one();
        return true;
#endif
    }

    int wait_and_upload_moe(hipStream_t /*gpu_stream*/) {
#if STRATA_HAS_HRX_HEADERS
        if (!ready_) return 0;
        {
            std::unique_lock<std::mutex> lk(mu_);
            cv_done_.wait(lk, [&] { return !job_active_; });
        }
        return last_moe_tiles_;
#else
        return 0;
#endif
    }

    void shutdown() {
#if STRATA_HAS_HRX_HEADERS
        if (prof_ && (prof_calls_ > 0 || prof_moe_calls_ > 0)) {
            std::fprintf(stderr,
                "[ink-npu-prof] dense_calls=%d (wait=%.1fms pack=%.1fms npu=%.1fms cpy=%.1fms) | moe_calls=%d tiles=%d (wait=%.1fms pack=%.1fms npu=%.1fms cpy=%.1fms)\n",
                prof_calls_, prof_wait_ms_, prof_pack_a_ms_, prof_npu_ms_, prof_copy_c_ms_,
                prof_moe_calls_, prof_moe_tiles_, prof_moe_wait_ms_, prof_moe_pack_ms_, prof_moe_npu_ms_, prof_moe_cpy_ms_);
        }
        if (worker_.joinable()) {
            {
                std::lock_guard<std::mutex> lk(mu_);
                worker_stop_ = true;
            }
            cv_.notify_all();
            worker_.join();
        }
        ready_ = false;
        moe_ready_ = false;
        if (h_xq_)           { (void)hipHostFree(h_xq_);       h_xq_ = nullptr; }
        if (h_moe_off_)      { (void)hipHostFree(h_moe_off_);  h_moe_off_ = nullptr; }
        if (h_moe_btk_)      { (void)hipHostFree(h_moe_btk_);  h_moe_btk_ = nullptr; }
        if (h_moe_meta_)     { (void)hipHostFree(h_moe_meta_); h_moe_meta_ = nullptr; }
        if (h_n_tiles_)      { (void)hipHostFree(h_n_tiles_);  h_n_tiles_ = nullptr; }
        d_moe_meta_gpu_ = nullptr;
        d_n_tiles_gpu_ = nullptr;
        for (auto& p : d_moe_wsc_) { if (p) { (void)hipFree(p); p = nullptr; } }
        d_moe_wsc_.clear();
        if (ev_quant_)       { (void)hipEventDestroy(ev_quant_); ev_quant_ = nullptr; }

        for (auto& kv : packed_w_) { if (kv.second.bo) { fn_buf_release_(kv.second.bo); kv.second.bo = nullptr; } }
        packed_w_.clear();
        for (auto& bo : moe_layer_bos_) { if (bo) { fn_buf_release_(bo); bo = nullptr; } }
        moe_layer_bos_.clear();
        if (a_bo_registered_ && pA_bo_) { (void)hipHostUnregister(pA_bo_); a_bo_registered_ = false; }
        if (c_bo_registered_ && pC_bo_) { (void)hipHostUnregister(pC_bo_); c_bo_registered_ = false; }
        d_a_bo_gpu_ = nullptr;
        d_c_bo_gpu_ = nullptr;
        if (pA_bo_ && bA_bo_) { (void)fn_buf_unmap_(bA_bo_); pA_bo_ = nullptr; }
        if (pC_bo_ && bC_bo_) { (void)fn_buf_unmap_(bC_bo_); pC_bo_ = nullptr; }
        if (bA_bo_)   { fn_buf_release_(bA_bo_);   bA_bo_ = nullptr; }
        if (bC_bo_)   { fn_buf_release_(bC_bo_);   bC_bo_ = nullptr; }
        if (bB_warm_) { fn_buf_release_(bB_warm_); bB_warm_ = nullptr; }
        if (exe_k2304_) { fn_exe_release_(exe_k2304_); exe_k2304_ = nullptr; }
        if (nstream_) { fn_stream_release_(nstream_); nstream_ = nullptr; }
        if (hrx_inited_) { fn_shutdown_(); hrx_inited_ = false; }
        if (dl_) { dlclose(dl_); dl_ = nullptr; }
#endif
    }

private:
#if STRATA_HAS_HRX_HEADERS
    struct PackedWeight {
        int N = 0, K = 0, n_chunks = 0;
        hrx_buffer_t bo = nullptr; // 1 consolidated BO holding all n_chunks!
    };

    struct Job {
        bool is_moe = false;
        bool gpu_packed = false;
        const PackedWeight* pw = nullptr;
        int m_npu = 0, N = 0, K = 0;
        int il = 0, e_gpu = 0, n_experts = 0, B = 0;
    };

    static std::vector<uint8_t> read_file(const std::string& path) {
        std::ifstream f(path, std::ios::binary | std::ios::ate);
        if (!f) return {};
        size_t sz = (size_t)f.tellg();
        f.seekg(0);
        std::vector<uint8_t> buf(sz);
        f.read(reinterpret_cast<char*>(buf.data()), (std::streamsize)sz);
        return buf;
    }

    bool ok(hrx_status_t st, const char* what) {
        if (!st) return true;
        char* msg = nullptr; size_t len = 0;
        if (fn_status_str_) fn_status_str_(st, &msg, &len);
        std::fprintf(stderr, "[ink-npu] HRX error at %s: %s\n", what, msg ? msg : "unknown");
        if (msg) std::free(msg);
        if (fn_status_ign_) fn_status_ign_(st);
        return false;
    }

    void ensure_host_capacity(size_t xq_n, size_t btk_n) {
        if (xq_n > h_xq_cap_) {
            (void)hipHostFree(h_xq_);
            h_xq_cap_ = xq_n;
            (void)hipHostMalloc(&h_xq_, h_xq_cap_, hipHostMallocDefault);
        }
        if (btk_n > h_btk_cap_) {
            (void)hipHostFree(h_moe_btk_);
            h_btk_cap_ = btk_n;
            (void)hipHostMalloc(&h_moe_btk_, h_btk_cap_ * sizeof(int32_t), hipHostMallocDefault);
        }
    }

    static void pack_A_32x64_contig(const int8_t* src, int8_t* dst, int K_stride) {
        constexpr int Mt = kTileM / 128; // 2
        constexpr int Kt = kTileK / 64;  // 36
        for (int r = 0; r < 4; ++r) {
            for (int mt = 0; mt < Mt; ++mt) {
                for (int kt = 0; kt < Kt; ++kt) {
                    for (int m8 = 0; m8 < 4; ++m8) {
                        const int m_base = mt * 128 + r * 32 + m8 * 8;
                        for (int k8 = 0; k8 < 8; ++k8) {
                            int8_t* out = dst + (((((size_t)r * Mt + mt) * Kt + kt) * 4 + m8) * 8 + k8) * 64;
                            const int k_base = kt * 64 + k8 * 8;
                            for (int mr = 0; mr < 8; ++mr) {
                                std::memcpy(out + mr * 8, src + (size_t)(m_base + mr) * K_stride + k_base, 8);
                            }
                        }
                    }
                }
            }
        }
    }

    static void pack_A_32x64_gather(const int8_t* src, const int32_t* btk, int valid_rows, int8_t* dst) {
        constexpr int Mt = kTileM / 128; // 2
        constexpr int Kt = kTileK / 64;  // 36
        for (int r = 0; r < 4; ++r) {
            for (int mt = 0; mt < Mt; ++mt) {
                const int m_r0 = mt * 128 + r * 32;
                for (int kt = 0; kt < Kt; ++kt) {
                    for (int m8 = 0; m8 < 4; ++m8) {
                        const int m_base = m_r0 + m8 * 8;
                        if (m_base >= valid_rows) {
                            int8_t* out = dst + ((((size_t)r * Mt + mt) * Kt + kt) * 4 + m8) * 8 * 64;
                            std::memset(out, 0, 8 * 64);
                            continue;
                        }
                        const int8_t* row_ptrs[8];
                        for (int mr = 0; mr < 8; ++mr) {
                            const int mi = m_base + mr;
                            row_ptrs[mr] = (mi < valid_rows) ? (src + (size_t)btk[mi] * kTileK) : nullptr;
                        }
                        for (int k8 = 0; k8 < 8; ++k8) {
                            int8_t* out = dst + (((((size_t)r * Mt + mt) * Kt + kt) * 4 + m8) * 8 + k8) * 64;
                            const int k_base = kt * 64 + k8 * 8;
                            for (int mr = 0; mr < 8; ++mr) {
                                if (row_ptrs[mr]) std::memcpy(out + mr * 8, row_ptrs[mr] + k_base, 8);
                                else std::memset(out + mr * 8, 0, 8);
                            }
                        }
                    }
                }
            }
        }
    }

    static void pack_A_16x64_gather(const int8_t* src, const int32_t* btk, int valid_rows, int8_t* dst) {
        constexpr int Mt = kTileM / 64; // 4
        constexpr int Kt = kTileK / 64; // 36
        for (int r = 0; r < 4; ++r) {
            for (int mt = 0; mt < Mt; ++mt) {
                const int m_r0 = mt * 64 + r * 16;
                for (int kt = 0; kt < Kt; ++kt) {
                    for (int m4 = 0; m4 < 4; ++m4) {
                        const int m_base = m_r0 + m4 * 4;
                        if (m_base >= valid_rows) {
                            int8_t* out = dst + ((((size_t)r * Mt + mt) * Kt + kt) * 4 + m4) * 4 * 64;
                            std::memset(out, 0, 4 * 64);
                            continue;
                        }
                        const int8_t* row_ptrs[4];
                        for (int mr = 0; mr < 4; ++mr) {
                            const int mi = m_base + mr;
                            row_ptrs[mr] = (mi < valid_rows) ? (src + (size_t)btk[mi] * kTileK) : nullptr;
                        }
                        for (int k16 = 0; k16 < 4; ++k16) {
                            int8_t* out = dst + (((((size_t)r * Mt + mt) * Kt + kt) * 4 + m4) * 4 + k16) * 64;
                            const int k_base = kt * 64 + k16 * 16;
                            for (int mr = 0; mr < 4; ++mr) {
                                if (row_ptrs[mr]) std::memcpy(out + mr * 16, row_ptrs[mr] + k_base, 16);
                                else std::memset(out + mr * 16, 0, 16);
                            }
                        }
                    }
                }
            }
        }
    }

    static void pack_B_64x256_i4_chunk(const int8_t* W_q4, uint8_t* dst, int N, int n_off, int K) {
        const int Kt = K / 64;
        for (int c = 0; c < 4; ++c) {
            for (int kt = 0; kt < Kt; ++kt) {
                for (int k16 = 0; k16 < 4; ++k16) {
                    const int k_base = kt * 64 + k16 * 16;
                    for (int n16 = 0; n16 < 16; ++n16) {
                        uint8_t* out = dst + (((((size_t)c * Kt + kt) * 4 + k16) * 16 + n16) * 128);
                        const int n_base = n_off + c * 256 + n16 * 16;
                        for (int kr = 0; kr < 16; ++kr) {
                            const int gk = k_base + kr;
                            for (int nc = 0; nc < 16; nc += 2) {
                                const int gn0 = n_base + nc;
                                const int gn1 = gn0 + 1;
                                const int8_t v0 = (gn0 < N) ? W_q4[(size_t)gn0 * K + gk] : 0;
                                const int8_t v1 = (gn1 < N) ? W_q4[(size_t)gn1 * K + gk] : 0;
                                out[kr * 8 + (nc >> 1)] = (uint8_t)((v0 & 0xF) | ((v1 & 0xF) << 4));
                            }
                        }
                    }
                }
            }
        }
    }

    static void pack_B_chunk(const int8_t* W, int8_t* dst, int N, int n_off, int K_stride, int k_off, int K_chunk) {
        const int Kt = K_chunk / 64;
        for (int c = 0; c < 4; ++c) {
            for (int kt = 0; kt < Kt; ++kt) {
                for (int k8 = 0; k8 < 8; ++k8) {
                    const int k_base = k_off + kt * 64 + k8 * 8;
                    for (int n8 = 0; n8 < 16; ++n8) {
                        int8_t* out = dst + (((((size_t)c * Kt + kt) * 8 + k8) * 16 + n8) * 64);
                        const int n_base = n_off + c * 128 + n8 * 8;
                        for (int kr = 0; kr < 8; ++kr) {
                            const int gk = k_base + kr;
                            for (int nc = 0; nc < 8; ++nc) {
                                const int gn = n_base + nc;
                                out[kr * 8 + nc] = (gn < N && gk < K_stride) ? W[(size_t)gn * K_stride + gk] : 0;
                            }
                        }
                    }
                }
            }
        }
    }

    const PackedWeight* get_or_pack_weight(const int8_t* W_q8_dev, const float* /*W_sc_dev*/, int N, int K) {
        const uint64_t key = reinterpret_cast<uint64_t>(W_q8_dev) ^ ((uint64_t)N << 1) ^ ((uint64_t)K << 17);
        auto it = packed_w_.find(key);
        if (it != packed_w_.end()) return &it->second;

        std::vector<int8_t> hW((size_t)N * K);
        if (hipMemcpy(hW.data(), W_q8_dev, hW.size(), hipMemcpyDeviceToHost) != hipSuccess) return nullptr;

        PackedWeight pw;
        pw.N = N; pw.K = K;
        pw.n_chunks = (N + kTileN - 1) / kTileN;
        const size_t chunk_bytes = (size_t)kTileK * kTileN;
        const size_t tot_bytes = (size_t)pw.n_chunks * chunk_bytes;
        const auto mty = HRX_MEMORY_TYPE_HOST_LOCAL | HRX_MEMORY_TYPE_DEVICE_VISIBLE;
        const auto usg = HRX_BUFFER_USAGE_DEFAULT | HRX_BUFFER_USAGE_MAPPING_SCOPED;
        if (!ok(fn_buf_alloc_(nstream_, tot_bytes, mty, usg, &pw.bo), "alloc dense pw.bo")) return nullptr;
        void* pB = nullptr;
        if (!ok(fn_buf_map_(pw.bo, HRX_MAP_WRITE, 0, tot_bytes, &pB), "map dense pw.bo")) return nullptr;
        for (int nc = 0; nc < pw.n_chunks; ++nc) {
            pack_B_chunk(hW.data(), reinterpret_cast<int8_t*>(pB) + (size_t)nc * chunk_bytes, N, nc * kTileN, K, 0, kTileK);
        }
        (void)fn_buf_unmap_(pw.bo);
        auto res = packed_w_.emplace(key, std::move(pw));
        return &res.first->second;
    }

    void run_dense_job(const Job& j) {
        using clk = std::chrono::steady_clock;
        auto dt_ms = [](clk::time_point a, clk::time_point b) {
            return std::chrono::duration<double, std::milli>(b - a).count();
        };
        auto t0 = clk::now();
        (void)hipEventSynchronize(ev_quant_);
        auto t1 = clk::now();
        if (prof_) { prof_wait_ms_ += dt_ms(t0, t1); prof_calls_++; }

        const PackedWeight& pw = *j.pw;
        const size_t szA = (size_t)kTileM * kTileK;
        const size_t szB = (size_t)kTileK * kTileN;
        const size_t szC = (size_t)kTileM * kTileN * sizeof(uint16_t);
        hrx_dispatch_config_t cfg = { {1, 1, 1}, {1, 1, 1}, 0 };

        const int m_tiles = j.m_npu / kTileM;
        auto ta0 = clk::now();
        {
            void* pA = nullptr;
            if (ok(fn_buf_map_(bA_bo_, HRX_MAP_WRITE, 0, (size_t)m_tiles * szA, &pA), "map dense bA")) {
                for (int mt = 0; mt < m_tiles; ++mt) {
                    pack_A_32x64_contig(h_xq_ + (size_t)(mt * kTileM) * j.K,
                                        reinterpret_cast<int8_t*>(pA) + (size_t)mt * szA, j.K);
                }
                (void)fn_buf_unmap_(bA_bo_);
            }
        }
        if (prof_) prof_pack_a_ms_ += dt_ms(ta0, clk::now());

        auto tn0 = clk::now();
        int slot = 0;
        for (int mt = 0; mt < m_tiles; ++mt) {
            for (int nc = 0; nc < pw.n_chunks; ++nc) {
                hrx_buffer_ref_t cb[3] = {
                    { bA_bo_, (size_t)mt * szA, szA },
                    { pw.bo,  (size_t)nc * szB, szB },
                    { bC_bo_, (size_t)slot * szC, szC },
                };
                (void)ok(fn_stream_dispatch_(nstream_, exe_k2304_, 0, &cfg, nullptr, 0, cb, 3, 0), "dense dispatch");
                ++slot;
            }
        }
        (void)ok(fn_stream_sync_(nstream_), "dense sync");
        if (prof_) prof_npu_ms_ += dt_ms(tn0, clk::now());
    }

    void run_moe_job(const Job& j) {
        using clk = std::chrono::steady_clock;
        auto dt_ms = [](clk::time_point a, clk::time_point b) {
            return std::chrono::duration<double, std::milli>(b - a).count();
        };
        auto t0 = clk::now();
        (void)hipEventSynchronize(ev_quant_);
        auto t1 = clk::now();
        if (prof_) { prof_moe_wait_ms_ += dt_ms(t0, t1); prof_moe_calls_++; }

        struct MetaPod { int32_t local_exp, bucket_beg, valid_rows, pad; };
        MetaPod* meta = reinterpret_cast<MetaPod*>(h_moe_meta_);
        int n_tiles = 0;
        if (j.gpu_packed) {
            n_tiles = *h_n_tiles_;
        } else {
            for (int e = j.e_gpu; e < j.n_experts; ++e) {
                const int beg = h_moe_off_[e];
                const int end = h_moe_off_[e + 1];
                for (int off = beg; off < end; off += kTileM) {
                    if (n_tiles >= kMaxLayerTiles) break;
                    meta[n_tiles++] = { e - j.e_gpu, off, std::min(kTileM, end - off), 0 };
                }
            }
        }
        last_moe_tiles_ = n_tiles;
        if (prof_) prof_moe_tiles_ += n_tiles;
        if (n_tiles == 0) return;

        const size_t szA = (size_t)kTileM * kTileK;
        const size_t szB = w4a8_mode_ ? ((size_t)kTileK * tile_n_ / 2) : ((size_t)kTileK * tile_n_);
        const size_t szC = (size_t)kTileM * tile_n_ * sizeof(uint16_t);
        hrx_dispatch_config_t cfg = { {1, 1, 1}, {1, 1, 1}, 0 };
        hrx_buffer_t layer_bo = moe_layer_bos_[j.il];

        if (j.gpu_packed) {
            // 100% GPU-packed zero-copy bA_bo_ -> NPU -> zero-copy bC_bo_: ZERO CPU copies, ZERO map/unmap!
            auto tn0 = clk::now();
            for (int ti = 0; ti < n_tiles; ++ti) {
                const auto& m = meta[ti];
                const size_t exp_off = (size_t)m.local_exp * moe_n_chunks_ * szB;
                for (int nc = 0; nc < moe_n_chunks_; ++nc) {
                    const size_t c_slot = (size_t)ti * moe_n_chunks_ + nc;
                    hrx_buffer_ref_t cb[3] = {
                        { bA_bo_,   (size_t)ti * szA, szA },
                        { layer_bo, exp_off + (size_t)nc * szB, szB },
                        { bC_bo_,   c_slot * szC, szC },
                    };
                    (void)ok(fn_stream_dispatch_(nstream_, exe_k2304_, 0, &cfg, nullptr, 0, cb, 3, 0), "moe dispatch");
                }
            }
            (void)ok(fn_stream_sync_(nstream_), "moe sync");
            if (prof_) prof_moe_npu_ms_ += dt_ms(tn0, clk::now());
            return;
        }

        // Pipeline: map+pack+unmap batch b0..b0+bn-1 into bA_bo_ (flushes CPU cache) and dispatch immediately!
        // NPU runs batch k while CPU packs batch k+1; output goes straight into zero-copy bC_bo_!
        for (int b0 = 0; b0 < n_tiles; b0 += kMoeBatchTiles) {
            const int bn = std::min(kMoeBatchTiles, n_tiles - b0);
            auto tp0 = clk::now();
            {
                void* pA = nullptr;
                if (ok(fn_buf_map_(bA_bo_, HRX_MAP_WRITE, (size_t)b0 * szA, (size_t)bn * szA, &pA), "map moe bA")) {
                    for (int bi = 0; bi < bn; ++bi) {
                        const auto& m = meta[b0 + bi];
                        if (w4a8_mode_) {
                            pack_A_16x64_gather(h_xq_, h_moe_btk_ + m.bucket_beg, m.valid_rows,
                                                reinterpret_cast<int8_t*>(pA) + (size_t)bi * szA);
                        } else {
                            pack_A_32x64_gather(h_xq_, h_moe_btk_ + m.bucket_beg, m.valid_rows,
                                                reinterpret_cast<int8_t*>(pA) + (size_t)bi * szA);
                        }
                    }
                    (void)fn_buf_unmap_(bA_bo_);
                }
            }
            if (prof_) prof_moe_pack_ms_ += dt_ms(tp0, clk::now());

            for (int bi = 0; bi < bn; ++bi) {
                const int ti = b0 + bi;
                const auto& m = meta[ti];
                const size_t exp_off = (size_t)m.local_exp * moe_n_chunks_ * szB;
                for (int nc = 0; nc < moe_n_chunks_; ++nc) {
                    const size_t c_slot = (size_t)ti * moe_n_chunks_ + nc;
                    hrx_buffer_ref_t cb[3] = {
                        { bA_bo_,   (size_t)ti * szA, szA },
                        { layer_bo, exp_off + (size_t)nc * szB, szB },
                        { bC_bo_,   c_slot * szC, szC },
                    };
                    (void)ok(fn_stream_dispatch_(nstream_, exe_k2304_, 0, &cfg, nullptr, 0, cb, 3, 0), "moe dispatch");
                }
            }
        }
        auto tn0 = clk::now();
        (void)ok(fn_stream_sync_(nstream_), "moe sync");
        if (prof_) prof_moe_npu_ms_ += dt_ms(tn0, clk::now());
    }

    void worker_loop() {
        while (true) {
            Job j;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [&] { return worker_stop_ || job_active_; });
                if (worker_stop_) break;
                j = job_;
            }
            if (j.is_moe) run_moe_job(j);
            else          run_dense_job(j);
            {
                std::lock_guard<std::mutex> lk(mu_);
                job_active_ = false;
            }
            cv_done_.notify_one();
        }
    }

    bool ready_ = false;
    bool w4a8_mode_ = false;
    int tile_n_ = kTileN;
    bool hrx_inited_ = false;
    bool moe_alloc_ok_ = false;
    bool moe_ready_ = false;
    bool prof_ = false;
    double split_frac_ = 0.1875;
    int override_m_ = 0;
    int moe_npu_exp_ = 24;

    int prof_calls_ = 0, prof_moe_calls_ = 0, prof_moe_tiles_ = 0;
    double prof_wait_ms_ = 0, prof_pack_a_ms_ = 0, prof_npu_ms_ = 0, prof_copy_c_ms_ = 0;
    double prof_moe_wait_ms_ = 0, prof_moe_pack_ms_ = 0, prof_moe_npu_ms_ = 0, prof_moe_cpy_ms_ = 0;

    void* dl_ = nullptr;
    hrx_status_t (*fn_init_)(uint64_t) = nullptr;
    void (*fn_shutdown_)(void) = nullptr;
    hrx_status_t (*fn_dev_get_)(uint32_t, hrx_device_t*) = nullptr;
    hrx_status_t (*fn_stream_create_)(hrx_device_t, uint64_t, hrx_stream_t*) = nullptr;
    void (*fn_stream_release_)(hrx_stream_t) = nullptr;
    hrx_status_t (*fn_stream_dispatch_)(hrx_stream_t, hrx_executable_t, uint32_t, const hrx_dispatch_config_t*, const void*, size_t, const hrx_buffer_ref_t*, size_t, uint64_t) = nullptr;
    hrx_status_t (*fn_stream_sync_)(hrx_stream_t) = nullptr;
    hrx_status_t (*fn_buf_alloc_)(hrx_stream_t, size_t, hrx_memory_type_t, hrx_buffer_usage_t, hrx_buffer_t*) = nullptr;
    void (*fn_buf_release_)(hrx_buffer_t) = nullptr;
    hrx_status_t (*fn_buf_map_)(hrx_buffer_t, hrx_map_flags_t, size_t, size_t, void**) = nullptr;
    hrx_status_t (*fn_buf_unmap_)(hrx_buffer_t) = nullptr;
    hrx_status_t (*fn_exe_create_)(hrx_device_t, const hrx_amdxdna_executable_create_params_t*, hrx_executable_t*) = nullptr;
    void (*fn_exe_release_)(hrx_executable_t) = nullptr;
    void (*fn_status_str_)(hrx_status_t, char**, size_t*) = nullptr;
    void (*fn_status_ign_)(hrx_status_t) = nullptr;

    hrx_device_t dev_ = nullptr;
    hrx_stream_t nstream_ = nullptr;
    hrx_executable_t exe_k2304_ = nullptr;
    hrx_buffer_t bB_warm_ = nullptr;
    hrx_buffer_t bA_bo_ = nullptr;
    hrx_buffer_t bC_bo_ = nullptr;
    void*        pA_bo_ = nullptr;
    void*        pC_bo_ = nullptr;
    size_t       bA_bytes_ = 0, bC_bytes_ = 0;
    int8_t*      d_a_bo_gpu_ = nullptr;
    uint16_t*    d_c_bo_gpu_ = nullptr;
    bool         a_bo_registered_ = false;
    bool         c_bo_registered_ = false;

    hipEvent_t ev_quant_ = nullptr;
    int8_t*   h_xq_ = nullptr;
    int32_t*  h_moe_off_ = nullptr;
    int32_t*  h_moe_btk_ = nullptr;
    void*     h_moe_meta_ = nullptr;
    void*     d_moe_meta_gpu_ = nullptr;
    int32_t*  h_n_tiles_ = nullptr;
    int32_t*  d_n_tiles_gpu_ = nullptr;
    size_t    h_xq_cap_ = 0, h_btk_cap_ = 0;

    std::unordered_map<uint64_t, PackedWeight> packed_w_;

    int moe_n_phys_ = 0, moe_n_exp_ = 0, moe_n_w13_ = 0, moe_n_chunks_ = 0;
    int last_moe_tiles_ = 0;
    std::vector<hrx_buffer_t> moe_layer_bos_;
    std::vector<float*> d_moe_wsc_;

    std::thread worker_;
    std::mutex mu_;
    std::condition_variable cv_;
    std::condition_variable cv_done_;
    bool worker_stop_ = false;
    bool job_active_ = false;
    Job job_;
#endif
};

} // namespace strata::inkling2::hip
