// src/ling32/ling32_vision_gpu.hpp - the Ling-3.2-Air picture encoder on a GPU (float32 kernels, BF16 weights widened in the load; no tensor cores, no TF32: the output matches the
// float64 reference to ~1e-5, the same class of error as the CPU encoder).
//
// Memory behaviour: the weights (about 830 MiB) go to the device on the first encode() and stay there until the encoder has been idle for `idle_seconds` (default 120 s): a
// background thread then frees them (and calls the optional on_unload hook).  The activations of one picture are allocated per call and freed at its end.  The host copy used for
// the upload is released right after it (peak host memory during the upload is the file's tensors, ~830 MiB).
#pragma once

#include "strata/ling32/ling32_vision.hpp"

#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace strata::ling32 {

struct VisionGpuStats {
    double upload_ms = 0, encode_ms = 0;
    uint64_t weight_bytes = 0, scratch_bytes = 0;
    bool uploaded_now = false;
};

class VisionGpu {
public:
    VisionGpu(const std::string& vision_file, int device, double idle_seconds = 120.0);
    ~VisionGpu();
    VisionGpu(const VisionGpu&) = delete;
    VisionGpu& operator=(const VisionGpu&) = delete;

    bool encode(const PreparedImage& img, std::vector<float>& out, std::string& err, VisionCheckpoints* ck = nullptr, VisionGpuStats* st = nullptr);
    void unload();                       // frees the device weights now
    bool loaded() const;
    uint64_t device_bytes() const;       // device memory held between calls (the weights)
    void set_idle_seconds(double s);     // 0 = never unload
    void set_on_unload(std::function<void()> f) { on_unload_ = std::move(f); }
    int unload_count() const { return unloads_; }
    const VisionCfg& cfg() const { return cfg_; }

private:
    struct Dev;                          // device pointers
    bool load_locked(std::string& err);
    void unload_locked();
    void idle_loop();

    std::string file_;
    int device_ = 0;
    double idle_ = 120.0;
    VisionCfg cfg_;
    Dev* d_ = nullptr;
    mutable std::mutex mu_;
    std::condition_variable cv_;
    std::thread th_;
    bool stop_ = false, busy_ = false;
    std::chrono::steady_clock::time_point last_use_;
    std::function<void()> on_unload_;
    int unloads_ = 0;
};

// total device memory of `device` (0 on error): the caller's backend choice (vision_default_backend)
uint64_t vision_gpu_total_bytes(int device);

}  // namespace strata::ling32
