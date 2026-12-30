#pragma once
// dfly21_load.cuh — loads the weights of the DFly2.1 drafter onto the current card, from the file that hy41_export.py writes on a model box.
//
//   dfly21::Loader file("dfly21.bin");
//   if (!file.load(&d.w, embedding)) ...  file.error says why. embedding: the main model's table on this card, BF16 [120832][3072], or nullptr: then it comes from the file too
//
// The file: for one array after the other its length in bytes, int64, and the data. First four int32: vocabulary, listed tokens, id of the mask token, layers. The matrices are in
// Q4_0 already, kv_b_proj in BF16. Behind the weights come the embedding table and the texts of real_run.cu, which can go on reading with take().
// About 650 MB of device memory without the embedding table. Synchronous. Call release() on the same card, or let the process end.

#include "dfly21_sm120.cuh"

#include <cstdio>
#include <string>
#include <vector>

namespace strata::cuda::sm120_v3::dfly21 {

struct Loader {
    std::FILE* file;
    std::string error;
    std::vector<void*> owned;
    std::size_t device_bytes = 0;

    explicit Loader(const char* path) : file(std::fopen(path, "rb")) {
        if (file == nullptr) error = std::string("cannot open ") + path;
    }
    ~Loader() {
        if (file != nullptr) std::fclose(file);
    }
    Loader(const Loader&) = delete;
    Loader& operator=(const Loader&) = delete;

    // The next array, which must have `count` elements. Empty after an error.
    template <typename T>
    std::vector<T> take(std::size_t count) {
        std::vector<T> v;
        long long bytes = 0;
        if (!error.empty()) return v;
        if (std::fread(&bytes, 8, 1, file) != 1 || bytes != static_cast<long long>(count * sizeof(T))) {
            error = "an array of " + std::to_string(bytes) + " bytes where " + std::to_string(count * sizeof(T)) + " were expected";
            return v;
        }
        v.resize(count);
        if (std::fread(v.data(), 1, static_cast<std::size_t>(bytes), file) != static_cast<std::size_t>(bytes)) {
            error = "the file ends too early";
            v.clear();
        }
        return v;
    }
    template <typename T>
    const T* upload(const std::vector<T>& v) {
        void* p = nullptr;
        if (!error.empty()) return nullptr;
        cudaError_t e = cudaMalloc(&p, v.size() * sizeof(T));
        if (e == cudaSuccess) {
            owned.push_back(p);
            device_bytes += v.size() * sizeof(T);
            e = cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice);
        }
        if (e != cudaSuccess) error = cudaGetErrorString(e);
        return static_cast<const T*>(p);
    }
    const std::uint8_t* raw(std::size_t bytes) { return upload(take<std::uint8_t>(bytes)); }
    const std::uint8_t* matrix(int N, int K) { return raw(static_cast<std::size_t>(N) * K / 32 * 18); }
    const float* floats(int n) { return upload(take<float>(n)); }

    bool load(Weights* w, const std::uint8_t* embedding) {
        const std::vector<std::int32_t> head = take<std::int32_t>(4);
        if (error.empty() && (head[3] != kLayers || head[1] % 256 != 0 || head[1] > head[0])) error = "not the weights of this drafter";
        if (!error.empty()) return false;
        *w = Weights{};
        w->path = Path::k4Bit;
        w->listed = head[1], w->mask_id = head[2], w->layers = head[3];
        for (Layer& l : w->layer) {
            l.first = matrix(kFirst, kDim);
            l.q_b = matrix(kValues, kQuery);
            l.o = matrix(kDim, kValues);
            l.gate_up = matrix(2 * kFfn, kDim);
            l.down = matrix(kDim, kFfn);
            l.k_b = raw(std::size_t{2} * kHeads * att::kLatent * att::kNope);
            l.v_b = raw(std::size_t{2} * kHeads * att::kLatent * att::kValueDim);
            for (const float** p : {&l.norm_attn, &l.norm_ffn, &l.norm_post}) *p = floats(kDim);
            l.norm_q = floats(kQuery);
            l.norm_c = floats(att::kLatent);
            l.sink = floats(kHeads);
        }
        w->fusion = matrix(kDim, 2 * kDim);
        w->head = matrix(w->listed, kDim);
        w->net_h = matrix(kNet, kDim);
        w->net_e = matrix(kNet, kDim);
        w->net_down = matrix(kLow, kDim);
        const std::vector<std::uint8_t> blocks = take<std::uint8_t>(static_cast<std::size_t>(w->listed) * 4 * 18);
        if (!error.empty()) return false;
        std::vector<std::uint8_t> codes(static_cast<std::size_t>(w->listed) * 64);
        std::vector<__half> scales(static_cast<std::size_t>(w->listed) * 4);
        split_low(blocks.data(), w->listed, codes.data(), scales.data());
        w->low_codes = upload(codes);
        w->low_scale = upload(scales);
        for (const float** p : {&w->norm_e, &w->norm_h, &w->fuse[0], &w->fuse[1], &w->fuse[2], &w->norm_final, &w->norm_net_h, &w->norm_net_e}) *p = floats(kDim);
        const std::vector<float> slot = take<float>(7);
        if (!error.empty()) return false;
        for (int k = 0; k < kMostDrafts; ++k) w->slot_scale[k] = slot[k];
        const std::size_t table = std::size_t{2} * head[0] * kDim;
        if (embedding == nullptr) {
            w->embedding = raw(table);
        } else {
            w->embedding = embedding;
            if (std::fseek(file, static_cast<long>(table + 8), SEEK_CUR) != 0) error = "the file ends too early";
        }
        std::vector<att::u64> freq(att::kRope / 2);
        att::rope_table(1e7, freq.data());
        w->freq = upload(freq);
        return error.empty();
    }
    void release() {
        for (void* p : owned) cudaFree(p);
        owned.clear();
    }
};

}  // namespace strata::cuda::sm120_v3::dfly21
