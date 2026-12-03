// src/ling32/sycl/ling32_sy_core.cpp - globals of the kernel layer and the host-side methods of SpecState (ling32_spec.cu holds kernels and host code in one file; the SYCL build takes only the host half).
#include "ling32_sy.hpp"
#include "../ling32_spec.hpp"
#include "../ling32_vision_gpu.hpp"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <string>

namespace strata::ling32::gpu {
int g_w2_nt = 0;    // AMD WMMA tile knobs: no meaning on SYCL, kept so that shared code links
int g_w2_etn = 0;
int g_w2_pack = -1;   // AMD trunk GEMM packed-weight switch: no meaning on SYCL, kept so that shared code links
int g_tc_min_n = 0;
int g_tc_mode = 0;
int g_kda_chunk_force = 0;
int g_alflb_ref = 0;
}  // namespace strata::ling32::gpu

namespace strata::ling32 {
namespace {
constexpr int kMaxB = 16;
bool cu(cudaError_t e, const char* what, std::string& err) {
    if (e == cudaSuccess) return true;
    err = std::string(what) + " failed: " + cudaGetErrorString(e);
    cudaGetLastError();
    return false;
}
}  // namespace

bool SpecState::init(const GpuModel&, const SpecParams& p, cudaStream_t st, std::string& err) {
    destroy();
    st_ = st;
    params = p;
    B_ = std::max(1, std::min(p.block, kMaxB));
    params.block = B_;
    if (p.temp > 0.0f && (p.top_k < 1 || p.top_k > 64)) { err = "MTP sampling needs 1 <= top_k <= 64"; return false; }
    bool ok = cu(cudaMalloc(reinterpret_cast<void**>(&d_st_), sizeof(SpecDevState)), "cudaMalloc", err) && cu(cudaMalloc(reinterpret_cast<void**>(&d_cfg_), sizeof(SpecCfgDev)), "cudaMalloc", err) &&
              cu(cudaMalloc(reinterpret_cast<void**>(&q_tok_), size_t(B_) * 64 * sizeof(int)), "cudaMalloc", err) && cu(cudaMalloc(reinterpret_cast<void**>(&q_p_), size_t(B_) * 64 * sizeof(float)), "cudaMalloc", err) &&
              cu(cudaMalloc(reinterpret_cast<void**>(&q_n_), size_t(B_) * sizeof(int)), "cudaMalloc", err);
    if (!ok) return false;
    SpecCfgDev hc{};
    hc.temp = p.temp; hc.top_p = p.top_p; hc.top_k = p.top_k; hc.block = B_; hc.seed = p.seed;
    SpecDevState hs;
    std::memset(&hs, 0, sizeof hs);
    if (!cu(cudaMemcpy(d_cfg_, &hc, sizeof hc, cudaMemcpyHostToDevice), "cudaMemcpy", err) || !cu(cudaMemcpy(d_st_, &hs, sizeof hs, cudaMemcpyHostToDevice), "cudaMemcpy", err)) return false;
    cudaMemset(q_n_, 0, size_t(B_) * sizeof(int));
    cudaMemset(q_p_, 0, size_t(B_) * 64 * sizeof(float));
    cudaMemset(q_tok_, 0, size_t(B_) * 64 * sizeof(int));
    return true;
}

void SpecState::destroy() {
    auto f2 = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
    f2(d_st_); f2(d_cfg_); f2(q_tok_); f2(q_p_); f2(q_n_);
}

void SpecState::reset() {
    SpecDevState* st = d_st_;
    strata::sy::queue_of(st_).single_task([=] { st->nacc = 0; st->hrow = 0; st->grow = 0; st->dnext = 0; });
}
void SpecState::set_sampling(float temp, float top_p, int top_k, uint64_t seed) {
    params.temp = temp;
    params.top_p = top_p;
    params.top_k = top_k;
    params.seed = seed;
    SpecCfgDev hc{};
    hc.temp = temp; hc.top_p = top_p; hc.top_k = top_k; hc.block = params.block; hc.seed = seed;
    cudaMemcpy(d_cfg_, &hc, sizeof hc, cudaMemcpyHostToDevice);   // blocking: nothing of the previous cycle is in flight when a request starts
    const unsigned long long zero = 0;
    cudaMemcpy(&d_st_->ctr, &zero, sizeof zero, cudaMemcpyHostToDevice);   // the Philox stream of a request restarts
}
void SpecState::set_nacc(int nacc, int hrow, int grow) {
    SpecDevState* st = d_st_;
    strata::sy::queue_of(st_).single_task([=] { st->nacc = nacc; st->hrow = hrow; st->grow = grow; });
}
}  // namespace strata::ling32

// ---- picture encoder on the GPU: not ported (the CPU encoder serves pictures; vision_gpu_total_bytes = 0 makes the backend choice pick it)
namespace strata::ling32 {
struct VisionGpu::Dev {};
VisionGpu::VisionGpu(const std::string& vision_file, int device, double idle_seconds) : file_(vision_file), device_(device), idle_(idle_seconds) {}
VisionGpu::~VisionGpu() {}
bool VisionGpu::encode(const PreparedImage&, std::vector<float>&, std::string& err, VisionCheckpoints*, VisionGpuStats*) {
    err = "the picture encoder on the GPU is not available in the SYCL build (use the CPU encoder)";
    return false;
}
void VisionGpu::unload() {}
bool VisionGpu::loaded() const { return false; }
uint64_t VisionGpu::device_bytes() const { return 0; }
void VisionGpu::set_idle_seconds(double s) { idle_ = s; }
uint64_t vision_gpu_total_bytes(int) { return 0; }
}  // namespace strata::ling32
