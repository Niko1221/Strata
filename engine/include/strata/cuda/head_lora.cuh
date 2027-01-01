// Output-only GGUF LoRA. Share read-only weights across requests on one CUDA stream.
#pragma once
#include <array>
#include <cmath>
#include <cstdio>
#include <limits>
#include <memory>
#include <sstream>
#include <string>
#include <vector>
#include <cuda_runtime.h>
#include <cublas_v2.h>

namespace strata::cuda {

class HeadLoRA {
    static constexpr int max_rank = 64, max_files = 8;
    struct Free { void operator()(float* p) const { cudaFree(p); } };
    using Buffer = std::unique_ptr<float, Free>;
    static Buffer allocate(size_t n) {
        float* p = nullptr;
        return Buffer(cudaMalloc(&p, n * sizeof(float)) == cudaSuccess ? p : nullptr);
    }
    struct Adapter { int rank; float gain; Buffer a, b; };
    std::vector<Adapter> adapters;
    int width = 0, vocab = 0, capacity = 0;
    Buffer input, tmp;

    template<class Reader>
    bool load_one(const std::string& path, const char* arch) {
        Reader file;
        std::string err;
        if (!file.open(path, err)) { std::fprintf(stderr, "%s\n", err.c_str()); return false; }
        auto is = [&](const char* key, const char* value) {
            auto m = file.get_meta(key);
            return m && m->str == value;
        };
        const auto *a = file.find("output.weight.lora_a"), *b = file.find("output.weight.lora_b");
        const auto* alpha = file.get_meta("adapter.lora.alpha");
        if (!is("general.architecture", arch) || !is("general.type", "adapter") || !is("adapter.type", "lora") ||
            !alpha || alpha->type != 6 || !(alpha->f64 > 0 && alpha->f64 <= std::numeric_limits<float>::max() / 2) ||
            file.tensors().size() != 2 || !a || !b || a->gguf_type > 1 || b->gguf_type > 1 ||
            a->dims.size() != 2 || b->dims.size() != 2 || a->dims[0] != width || b->dims[1] != vocab ||
            a->dims[1] < 1 || a->dims[1] > max_rank || a->dims[1] != b->dims[0]) return false;
        const int rank = int(a->dims[1]);
        auto upload = [&](const char* name) -> Buffer {
            std::vector<float> w;
            if (!file.read_tensor_f32(name, w, err)) return {};
            for (float x : w) if (!std::isfinite(x)) return {};
            auto gpu = allocate(w.size());
            if (!gpu || cudaMemcpy(gpu.get(), w.data(), w.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) return {};
            return gpu;
        };
        adapters.push_back({rank, float(alpha->f64 / rank), upload("output.weight.lora_a"), upload("output.weight.lora_b")});
        return adapters.back().a && adapters.back().b;
    }

public:
    size_t size() const { return adapters.size(); }

    // The launcher groups repeated flags by name. Mixing forms could renumber IDs.
    struct Files {
        std::vector<std::string> paths;
        bool listed = false;

        bool append(const std::string& value, bool plural) {
            if (listed || (plural && !paths.empty())) return false;
            if (!plural) {
                if (paths.size() >= max_files || value.empty() || value.rfind("--", 0) == 0) return false;
                paths.push_back(value);  // keep literal commas in a single filename
                return true;
            }
            Files list;
            std::istringstream csv(value);
            std::string path;
            while (std::getline(csv, path, ',')) {
                path.erase(0, path.find_first_not_of(" \t"));
                path.erase(path.find_last_not_of(" \t") + 1);
                if (!list.append(path, false)) return false;
            }
            if (value.empty() || value.back() == ',') return false;
            paths.swap(list.paths);
            listed = true;
            return true;
        }
    };

    template<class Reader>
    bool load(const std::vector<std::string>& paths, const char* arch, int hidden, int tokens, int rows, bool need_input) {
        if (size() || paths.size() > max_files || hidden < 1 || tokens < 1 || rows < 1) return false;
        if (paths.empty()) return true;
        width = hidden;
        vocab = tokens;
        capacity = rows;
        for (const auto& file : paths) {
            if (!load_one<Reader>(file, arch)) {
                std::fprintf(stderr, "Unable to load output LoRA %s\n", file.c_str());
                adapters.clear();
                return false;
            }
        }
        if (need_input) input = allocate(size_t(rows) * width);
        tmp = allocate(size_t(rows) * max_rank);
        if (tmp && (!need_input || input)) return true;
        adapters.clear();
        return false;
    }

    // One selection per request (or slot). Never store scales in shared adapter weights.
    struct Selection {
        std::array<float, max_files> scales{};
        bool active = false;
    };

    bool select(const std::string& value, Selection& out) const {
        Selection next;
        std::istringstream scales(value);
        for (size_t i = 0; i < size(); ++i) {
            if (i && scales.get() != ',') return false;
            float& s = next.scales[i];
            if (!(scales >> s) || !(s >= 0 && s <= 2)) return false;
            next.active |= s != 0;
        }
        if (!size() || scales.peek() != EOF) return false;
        out = next;
        return true;
    }

    // Engines with FP32 hidden rows can pass them directly. Others convert into this buffer.
    float* input_buffer(int rows) const { return rows > 0 && rows <= capacity ? input.get() : nullptr; }

    bool apply(const Selection& choice, const float* hidden, int n, float* logits, cublasHandle_t cb) const {
        if (!choice.active) return true;
        if (!hidden || !logits || n < 1 || n > capacity) return false;
        for (size_t i = 0; i < size(); ++i) {
            if (!choice.scales[i]) continue;
            const auto& l = adapters[i];
            const float one = 1, zero = 0, gain = choice.scales[i] * l.gain;
            const int r = l.rank;
            // GGUF stores the innermost dimension first. tmp = A h, logits += gain B tmp.
            if (cublasSgemm(cb, CUBLAS_OP_T, CUBLAS_OP_N, r, n, width, &one, l.a.get(), width,
                            hidden, width, &zero, tmp.get(), r) != CUBLAS_STATUS_SUCCESS ||
                cublasSgemm(cb, CUBLAS_OP_T, CUBLAS_OP_N, vocab, n, r, &gain, l.b.get(), r,
                            tmp.get(), r, &one, logits, vocab) != CUBLAS_STATUS_SUCCESS) return false;
        }
        return true;
    }
};

} // namespace strata::cuda
