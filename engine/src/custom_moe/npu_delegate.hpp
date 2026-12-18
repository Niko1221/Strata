// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Strata Contributors
//
// engine/src/custom_moe/npu_delegate.hpp - Dynamic NPU delegate interface for Hybrid NPU + 3-tier
// VRAM/RAM/SSD MoE + LoRA execution in `strata-custom-moe`.
//
// Core engine binaries stay free of hard vendor SDK link dependencies: at runtime, `--npu-provider`
// dynamically loads `strata_npu_<provider>.dll/.so/.dylib` (OpenVINO, XDNA/VitisAI, QNN, CoreML)
// and delegates dense trunk / attention / prefill / dense-LoRA projections to the NPU while
// `MoeColdStore` streams sparse routed experts across RAM and NVMe SSD.

#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#endif

namespace strata::custom_moe {

/// C ABI exported by external vendor NPU delegate shared libraries (`strata_npu_<provider>`).
extern "C" {
struct StrataNpuApiV1 {
    uint32_t abi_version;  ///< must be 1
    const char* (*provider_name)(void);
    int (*dense_matvec_f32)(void* handle, const char* tensor_name,
                            const float* w, const float* x, uint32_t in_dim,
                            float* y, uint32_t out_dim);
    void (*destroy)(void* handle);
};
using StrataNpuInitFn = int (*)(StrataNpuApiV1* out_api, void** out_handle);
}

struct NpuOffloadPolicy {
    bool dense   = true;
    bool prefill = true;
    bool lora    = true;

    static NpuOffloadPolicy parse(const std::string& csv) {
        NpuOffloadPolicy p{false, false, false};
        if (csv.empty()) return {true, true, true};
        size_t pos = 0;
        while (pos < csv.size()) {
            size_t next = csv.find(',', pos);
            std::string tok = (next == std::string::npos) ? csv.substr(pos) : csv.substr(pos, next - pos);
            if (tok == "dense")   p.dense = true;
            if (tok == "prefill") p.prefill = true;
            if (tok == "lora")    p.lora = true;
            if (next == std::string::npos) break;
            pos = next + 1;
        }
        return p;
    }
};

class NpuDelegate {
public:
    virtual ~NpuDelegate() = default;
    virtual std::string provider_name() const = 0;
    virtual bool dense_matvec_f32(const std::string& tensor_name,
                                  const float* w, const float* x, uint32_t in_dim,
                                  float* y, uint32_t out_dim) = 0;
};

/// Dynamic-library NPU delegate loader (`strata_npu_<provider>.dll` / `libstrata_npu_<provider>.so`).
class DynamicNpuDelegate final : public NpuDelegate {
public:
    ~DynamicNpuDelegate() override { close(); }

    bool load(const std::string& provider, std::string& err) {
        close();
        provider_ = provider;
#ifdef _WIN32
        const std::string lib_name = "strata_npu_" + provider + ".dll";
        lib_ = LoadLibraryA(lib_name.c_str());
        if (!lib_) {
            err = "NPU delegate library not found: " + lib_name;
            return false;
        }
        auto init_fn = reinterpret_cast<StrataNpuInitFn>(GetProcAddress(lib_, "strata_npu_init_v1"));
#else
        const std::string lib_name = "libstrata_npu_" + provider + ".so";
        lib_ = dlopen(lib_name.c_str(), RTLD_LAZY);
        if (!lib_) {
            err = "NPU delegate library not found: " + lib_name;
            return false;
        }
        auto init_fn = reinterpret_cast<StrataNpuInitFn>(dlsym(lib_, "strata_npu_init_v1"));
#endif
        if (!init_fn) {
            close();
            err = "NPU delegate missing symbol strata_npu_init_v1";
            return false;
        }
        if (init_fn(&api_, &handle_) != 0 || api_.abi_version != 1) {
            close();
            err = "NPU delegate init failed or incompatible ABI version";
            return false;
        }
        return true;
    }

    void close() {
        if (handle_ && api_.destroy) {
            api_.destroy(handle_);
        }
        handle_ = nullptr;
        api_ = {};
#ifdef _WIN32
        if (lib_) { FreeLibrary(lib_); lib_ = nullptr; }
#else
        if (lib_) { dlclose(lib_); lib_ = nullptr; }
#endif
    }

    std::string provider_name() const override {
        return (api_.provider_name && api_.provider_name()) ? std::string(api_.provider_name()) : provider_;
    }

    bool dense_matvec_f32(const std::string& tensor_name,
                          const float* w, const float* x, uint32_t in_dim,
                          float* y, uint32_t out_dim) override {
        if (!api_.dense_matvec_f32) return false;
        return api_.dense_matvec_f32(handle_, tensor_name.c_str(), w, x, in_dim, y, out_dim) == 0;
    }

private:
    std::string provider_;
    StrataNpuApiV1 api_{};
    void* handle_ = nullptr;
#ifdef _WIN32
    HMODULE lib_ = nullptr;
#else
    void* lib_ = nullptr;
#endif
};

/// Deterministic CPU reference NPU delegate for unit testing Hybrid NPU + 3-tier SSD + LoRA dispatch.
class StubNpuDelegate final : public NpuDelegate {
public:
    explicit StubNpuDelegate(std::string name = "stub_npu") : name_(std::move(name)) {}

    std::string provider_name() const override { return name_; }

    bool dense_matvec_f32(const std::string& /*tensor_name*/,
                          const float* w, const float* x, uint32_t in_dim,
                          float* y, uint32_t out_dim) override {
        ++calls_;
        for (uint32_t o = 0; o < out_dim; ++o) {
            const float* row = w + static_cast<size_t>(o) * in_dim;
            float acc = 0.0f;
            for (uint32_t i = 0; i < in_dim; ++i) acc += row[i] * x[i];
            y[o] = acc;
        }
        return true;
    }

    uint64_t calls() const noexcept { return calls_; }

private:
    std::string name_;
    uint64_t calls_ = 0;
};

}  // namespace strata::custom_moe
