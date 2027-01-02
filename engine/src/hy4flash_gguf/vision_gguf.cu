// CUDA + CPU-fallback image encoder for the hy4-flash mmproj GGUF.
// Defaults to CPU (0 VRAM) on discrete GPUs < 22 GiB and GPU on >= 24 GiB / UMA (GB10),
// with explicit --vision-mode cpu|gpu override.
#include "strata/hy4flash_gguf/vision.hpp"
#include "strata/hy4flash_gguf/arch_tuning.hpp"
#include "strata/artifact/gguf_reader.hpp"
#include "strata/core/vision_layer_stream.hpp"
#include <cublas_v2.h>
#include <math_constants.h>
#include "vision_kernels.cuh"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <list>
#include <map>
#include <mutex>
#include <stdexcept>

namespace strata::hy4_flash {

const char* vision_mode_name(VisionMode m) {
    switch (m) {
        case VisionMode::Auto: return "auto";
        case VisionMode::Cpu:  return "cpu";
        case VisionMode::Gpu:  return "gpu";
    }
    return "auto";
}

bool parse_vision_mode(const char* s, VisionMode& out) {
    if (!s) return false;
    if (std::strcmp(s, "auto") == 0) { out = VisionMode::Auto; return true; }
    if (std::strcmp(s, "cpu") == 0)  { out = VisionMode::Cpu;  return true; }
    if (std::strcmp(s, "gpu") == 0)  { out = VisionMode::Gpu;  return true; }
    return false;
}

VisionMode resolve_vision_mode(VisionMode requested) {
    if (requested != VisionMode::Auto) return requested;
    const ArchTuning at = detect_arch_tuning();
    if (!at.unified_memory && at.vram_gib <= 0.0) {
        return VisionMode::Cpu;
    }
    if (!at.unified_memory && at.vision_gpu_min_vram_gib > 0.0 && at.vram_gib < at.vision_gpu_min_vram_gib) {
        return VisionMode::Cpu;
    }
    return VisionMode::Gpu;
}

namespace {
using namespace vision;

void check(cudaError_t status) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string("hy4-flash vision CUDA: ") + cudaGetErrorString(status));
}
void check(cublasStatus_t status) {
    if (status != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error("hy4-flash vision cuBLAS status " + std::to_string(status));
}

template <class T> struct Buffer {
    T* ptr = nullptr;
    explicit Buffer(size_t n = 0) {
        if (n)
            check(cudaMalloc(&ptr, n * sizeof(T)));
    }
    ~Buffer() {
        if (ptr)
            cudaFree(ptr);
    }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    void upload(const T* src, size_t n) { check(cudaMemcpy(ptr, src, n * sizeof(T), cudaMemcpyHostToDevice)); }
};

struct Blas {
    cublasHandle_t handle;
    Blas() { check(cublasCreate(&handle)); }
    ~Blas() { cublasDestroy(handle); }
};

int blocks(int size) { return (size + threads - 1) / threads; }

__global__ void q8_0_to_half(const unsigned char* src, __half* dst, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int blk = i >> 5;
    int off = i & 31;
    const unsigned char* p = src + size_t(blk) * 34;
    unsigned short dh = static_cast<unsigned short>(p[0] | (unsigned(p[1]) << 8));
    float d = __half2float(__ushort_as_half(dh));
    int8_t q = static_cast<int8_t>(p[2 + off]);
    dst[i] = __float2half_rn(d * static_cast<float>(q));
}

__global__ void f16_to_float(const __half* src, float* dst, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __half2float(src[i]);
}

__global__ void bf16_u16_to_float(const uint16_t* src, float* dst, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __uint_as_float(static_cast<uint32_t>(src[i]) << 16);
}

// A probe validates each operand's shape, storage and file extent before starting CUDA.
struct Weights {
    GgufFile file;
    float epsilon;
    std::map<std::string, std::unique_ptr<Buffer<float>>> vectors;
    std::map<std::string, std::unique_ptr<Buffer<__half>>> matrices;

    explicit Weights(const std::string& path, bool load) : file(path) {
        auto meta = [&](const std::string& key) -> const MetaValue& {
            auto v = file.get(key);
            if (!v)
                throw std::runtime_error("mmproj missing metadata: " + key);
            return *v;
        };
        if (meta("general.architecture").s != "clip" || meta("clip.projector_type").s != "hy_v4_flash")
            throw std::runtime_error("hy4-flash requires a hy_v4_flash mmproj GGUF");
        for (auto [key, value] : std::map<std::string, int>{{"patch_size", 16},
                                                            {"image_size", 2048},
                                                            {"embedding_length", hidden},
                                                            {"block_count", layers},
                                                            {"attention.head_count", heads},
                                                            {"feed_forward_length", ffn},
                                                            {"projection_dim", output},
                                                            {"spatial_merge_size", 2},
                                                            {"image_min_pixels", 4096},
                                                            {"image_max_pixels", 4194304}}) {
            if (meta("clip.vision." + key).num() != value)
                throw std::runtime_error("unsupported hy4-flash mmproj " + key);
        }
        for (auto key : {"clip.vision.image_mean", "clip.vision.image_std"}) {
            const auto& v = meta(key);
            if (v.count != 3 ||
                !std::all_of(v.items.begin(), v.items.end(), [](auto& i) { return i.num() == 0.5; }))
                throw std::runtime_error("unsupported hy4-flash mmproj image normalization");
        }
        epsilon = meta("clip.vision.attention.layer_norm_epsilon").num();
        if (!(epsilon > 0 && std::isfinite(epsilon)) || !meta("clip.use_gelu").u)
            throw std::runtime_error("unsupported hy4-flash mmproj normalization or activation");

        auto tensor = [&](const std::string& name, std::vector<uint64_t> dims, bool matrix = false) {
            auto t = file.find(name);
            auto shape_match = [&]() {
                if (!t) return false;
                auto s = t->shape;
                while (s.size() > dims.size() && s.back() == 1) s.pop_back();
                return s == dims;
            };
            const int n = t ? static_cast<int>(t->elements()) : 0;
            const bool type_ok = t && (t->type == 0 || t->type == 1 || t->type == 30 ||
                                       (matrix && t->type == 8 && (n % 32 == 0)));
            if (!shape_match() || !type_ok)
                throw std::runtime_error("missing or incompatible mmproj tensor: " + name);
            size_t bytes = t->type == 0 ? size_t(n) * 4
                         : t->type == 8 ? size_t(n / 32) * 34
                                        : size_t(n) * 2;
            auto start = file.data_start(), size = file.file_size();
            if (start > size || t->offset > size - start || bytes > size - start - t->offset)
                throw std::runtime_error("truncated mmproj tensor: " + name);
            if (!load)
                return;
            auto src = file.tensor_data(*t);
            uint8_t* hdst = cur_host_dst;
            if (!matrix) {
                if (hdst && t->type == 0) {
                    std::memcpy(hdst, src, size_t(n) * 4);
                    return;
                }
                auto dst = std::make_unique<Buffer<float>>(n);
                if (t->type == 0) {
                    dst->upload(reinterpret_cast<const float*>(src), n);
                } else {
                    Buffer<unsigned char> raw(bytes);
                    raw.upload(src, bytes);
                    if (t->type == 1)
                        f16_to_float<<<blocks(n), threads>>>(reinterpret_cast<const __half*>(raw.ptr), dst->ptr, n);
                    else
                        bf16_u16_to_float<<<blocks(n), threads>>>(reinterpret_cast<const uint16_t*>(raw.ptr), dst->ptr, n);
                    check(cudaGetLastError());
                }
                if (hdst) { check(cudaMemcpy(hdst, dst->ptr, size_t(n) * 4, cudaMemcpyDeviceToHost)); return; }
                vectors.emplace(name, std::move(dst));
            } else {
                if (hdst && t->type == 1) {
                    std::memcpy(hdst, src, size_t(n) * 2);
                    return;
                }
                auto dst = std::make_unique<Buffer<__half>>(n);
                if (t->type == 1)
                    dst->upload(reinterpret_cast<const __half*>(src), n);
                else {
                    Buffer<unsigned char> raw(bytes);
                    raw.upload(src, bytes);
                    if (t->type == 0)
                        as_half<<<blocks(n), threads>>>(reinterpret_cast<const float*>(raw.ptr), dst->ptr, n);
                    else if (t->type == 8)
                        q8_0_to_half<<<blocks(n), threads>>>(raw.ptr, dst->ptr, n);
                    else
                        bf16_u16_to_half<<<blocks(n), threads>>>(reinterpret_cast<const uint16_t*>(raw.ptr), dst->ptr,
                                                                 n);
                    check(cudaGetLastError());
                }
                if (hdst) { check(cudaMemcpy(hdst, dst->ptr, size_t(n) * 2, cudaMemcpyDeviceToHost)); return; }
                matrices.emplace(name, std::move(dst));
            }
        };
        tensor("v.patch_embd.weight", {16, 16, 3, hidden}, true);
        tensor("v.patch_embd.bias", {hidden});
        tensor("v.position_embd.weight", {hidden, edge * edge});
        uint64_t lbytes = 0;
        auto reg_off = [&](const char* k, size_t b) { loff[k] = static_cast<size_t>(lbytes); lbytes += (b + 255u) & ~uint64_t(255u); };
        for (auto nm : {"ln1.weight", "ln1.bias", "ln2.weight", "ln2.bias"}) reg_off(nm, size_t(hidden) * 4);
        for (auto nm : {"attn_q", "attn_k", "attn_v", "attn_out", "ffn_up", "ffn_down"}) {
            const size_t in = !strcmp(nm, "ffn_down") ? ffn : hidden, out = !strcmp(nm, "ffn_up") ? ffn : hidden;
            reg_off((std::string(nm) + ".weight").c_str(), in * out * 2);
            reg_off((std::string(nm) + ".bias").c_str(), out * 4);
        }
        const bool use_stream = load && strata::core::vision_should_stream(lbytes * static_cast<uint64_t>(layers), layers);
        if (use_stream) {
            std::string serr;
            if (!vstream.init_owned(layers, lbytes, serr)) throw std::runtime_error(serr);
        }
        for (int i = 0; i < layers; ++i) {
            auto prefix = "v.blk." + std::to_string(i) + ".";
            uint8_t* hbase = use_stream ? vstream.host_layer(i) : nullptr;
            for (auto name : {"ln1", "ln2"}) {
                cur_host_dst = hbase ? hbase + loff[std::string(name) + ".weight"] : nullptr;
                tensor(prefix + name + ".weight", {hidden});
                cur_host_dst = hbase ? hbase + loff[std::string(name) + ".bias"] : nullptr;
                tensor(prefix + name + ".bias", {hidden});
            }
            for (auto name : {"attn_q", "attn_k", "attn_v", "attn_out", "ffn_up", "ffn_down"}) {
                uint64_t in = !strcmp(name, "ffn_down") ? ffn : hidden;
                uint64_t out = !strcmp(name, "ffn_up") ? ffn : hidden;
                cur_host_dst = hbase ? hbase + loff[std::string(name) + ".weight"] : nullptr;
                tensor(prefix + name + ".weight", {in, out}, true);
                cur_host_dst = hbase ? hbase + loff[std::string(name) + ".bias"] : nullptr;
                tensor(prefix + name + ".bias", {out});
            }
        }
        cur_host_dst = nullptr;
        tensor("mm.pre_norm.weight", {hidden});
        tensor("mm.0.weight", {2, 2, hidden, 4 * hidden}, true);
        tensor("mm.0.bias", {4 * hidden});
        tensor("mm.2.weight", {1, 1, 4 * hidden, output}, true);
        tensor("mm.2.bias", {output});
        tensor("v.image_newline", {output});
    }
    uint8_t* cur_host_dst = nullptr;
    std::map<std::string, size_t> loff;
    mutable strata::core::VisionLayerStream vstream;
    const float* vec(const std::string& name) const { return vectors.at(name)->ptr; }
};

struct Encoder {
    const Weights& w;
    Blas blas;

    void linear_ptr(const __half* wt, const float* bias, const __half* x, float* y, int rows, int in, int out,
                    cudaStream_t s, Activation activation = Activation::linear, bool residual = false) {
        const float one = 1, beta = residual ? 1.f : 0.f;
        check(cublasGemmEx(blas.handle, CUBLAS_OP_T, CUBLAS_OP_N, out, rows, in, &one,
                           wt, CUDA_R_16F, in, x, CUDA_R_16F, in, &beta, y,
                           CUDA_R_32F, out, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
        epilogue<<<blocks(rows * out), threads, 0, s>>>(y, bias, rows * out, out, activation);
    }

    void linear(const std::string& name, const __half* x, float* y, int rows, int in, int out,
                Activation activation = Activation::linear, bool residual = false, cudaStream_t s = nullptr) {
        linear_ptr(w.matrices.at(name + ".weight")->ptr, w.vec(name + ".bias"), x, y, rows, in, out, s, activation, residual);
    }

    void attention(const float* q, const float* k, const float* v, float* result, int n, float* scores, cudaStream_t s = nullptr) {
        constexpr int head_dim = hidden / heads;
        const float scale = 1.f / std::sqrt(float(head_dim)), zero = 0, one = 1;
        // Tile the query axis so even a 2048x2048 image needs O(patches) scratch.
        for (int offset = 0; offset < n; offset += 64) {
            int queries = std::min(64, n - offset);
            int stride = queries * n;
            check(cublasSgemmStridedBatched(blas.handle, CUBLAS_OP_T, CUBLAS_OP_N, n, queries, head_dim, &scale, k,
                                            hidden, head_dim, q + offset * hidden, hidden, head_dim, &zero, scores,
                                            n, stride, heads));
            softmax<<<queries * heads, threads, 0, s>>>(scores, n);
            check(cublasSgemmStridedBatched(blas.handle, CUBLAS_OP_N, CUBLAS_OP_N, head_dim, queries, n, &one, v,
                                            hidden, head_dim, scores, n, stride, &zero, result + offset * hidden,
                                            hidden, head_dim, heads));
        }
    }

    void image(const std::vector<unsigned char>& rgb, int width, int height, float* result) {
        int gw = width / 16, gh = height / 16, n = gw * gh, rows = n / 4;
        cudaStream_t cs = nullptr;
        if (w.vstream.active()) {
            check(cudaStreamCreateWithFlags(&cs, cudaStreamNonBlocking));
            check(cublasSetStream(blas.handle, cs));
        }
        struct StreamGuard {
            cublasHandle_t h;
            cudaStream_t s;
            ~StreamGuard() { if (s) { (void)cudaStreamSynchronize(s); (void)cublasSetStream(h, nullptr); (void)cudaStreamDestroy(s); } }
        } sg{blas.handle, cs};
        Buffer<float> x(n * hidden);
        Buffer<__half> input(n * ffn);
        {
            Buffer<unsigned char> pixels(rgb.size());
            pixels.upload(rgb.data(), rgb.size());
            patchify<<<n, threads, 0, cs>>>(pixels.ptr, input.ptr, width);
            linear("v.patch_embd", input.ptr, x.ptr, n, 768, hidden, Activation::linear, false, cs);
            add_position<<<n, threads, 0, cs>>>(x.ptr, w.vec("v.position_embd.weight"), gh, gw);
        }
        {
            Buffer<float> q(n * hidden), k(n * hidden), v(n * hidden), work(n * ffn);
            Buffer<float> scores(size_t(heads) * std::min(n, 64) * n);
            auto run_layer = [&](int i, uint8_t* sp) {
                auto p = "v.blk." + std::to_string(i) + ".";
                auto vf = [&](const char* kname) -> const float* {
                    return sp ? reinterpret_cast<const float*>(sp + w.loff.at(kname)) : w.vec(p + kname);
                };
                auto wm = [&](const char* kname) -> const __half* {
                    return sp ? reinterpret_cast<const __half*>(sp + w.loff.at(kname)) : w.matrices.at(p + kname)->ptr;
                };
                normalize<<<n, threads, 0, cs>>>(x.ptr, vf("ln1.weight"), vf("ln1.bias"), input.ptr, w.epsilon, gw);
                linear_ptr(wm("attn_q.weight"), vf("attn_q.bias"), input.ptr, q.ptr, n, hidden, hidden, cs);
                linear_ptr(wm("attn_k.weight"), vf("attn_k.bias"), input.ptr, k.ptr, n, hidden, hidden, cs);
                linear_ptr(wm("attn_v.weight"), vf("attn_v.bias"), input.ptr, v.ptr, n, hidden, hidden, cs);
                attention(q.ptr, k.ptr, v.ptr, work.ptr, n, scores.ptr, cs);
                as_half<<<blocks(n * hidden), threads, 0, cs>>>(work.ptr, input.ptr, n * hidden);
                linear_ptr(wm("attn_out.weight"), vf("attn_out.bias"), input.ptr, x.ptr, n, hidden, hidden, cs, Activation::linear, true);
                normalize<<<n, threads, 0, cs>>>(x.ptr, vf("ln2.weight"), vf("ln2.bias"), input.ptr, w.epsilon, gw);
                linear_ptr(wm("ffn_up.weight"), vf("ffn_up.bias"), input.ptr, work.ptr, n, hidden, ffn, cs, Activation::gelu_tanh);
                as_half<<<blocks(n * ffn), threads, 0, cs>>>(work.ptr, input.ptr, n * ffn);
                linear_ptr(wm("ffn_down.weight"), vf("ffn_down.bias"), input.ptr, x.ptr, n, ffn, hidden, cs, Activation::linear, true);
            };
            if (w.vstream.active()) {
                std::string serr;
                if (!w.vstream.for_each_layer(cs, [&](int i, uint8_t* sp, cudaStream_t) { run_layer(i, sp); return true; }, serr))
                    throw std::runtime_error(serr);
            } else {
                for (int i = 0; i < layers; ++i) run_layer(i, nullptr);
            }
        }
        normalize<<<n, threads, 0, cs>>>(x.ptr, w.vec("mm.pre_norm.weight"), nullptr, input.ptr, w.epsilon, gw);
        Buffer<float> intermediate(rows * 4 * hidden), projected(rows * output);
        linear("mm.0", input.ptr, intermediate.ptr, rows, 4 * hidden, 4 * hidden, Activation::gelu_erf, false, cs);
        as_half<<<blocks(n * hidden), threads, 0, cs>>>(intermediate.ptr, input.ptr, n * hidden);
        linear("mm.2", input.ptr, projected.ptr, rows, 4 * hidden, output, Activation::linear, false, cs);
        add_newlines<<<rows + gh / 2, threads, 0, cs>>>(projected.ptr, w.vec("v.image_newline"), result, gw / 2);
        check(cudaGetLastError());
        check(cudaStreamSynchronize(cs));
    }
};

struct Picture {
    int start, width, height;
    std::vector<unsigned char> rgb;
    uint64_t content_hash = 0;
    int rows() const { return height / 32 * (width / 32 + 1); }
};

// Plan 2 G4: NemoChonk-style ImgEmbEntry content-hash LRU cache so repeated images across
// multi-turn vision chats skip ViT encoding completely (0 ms) and carry verified span hashes.
uint64_t hash_image_content(const std::string& shard, int width, int height,
                            const std::vector<unsigned char>& rgb) noexcept {
    uint64_t h = 14695981039346656037ULL;
    auto mix = [&](const void* data, std::size_t n) {
        const auto* p = static_cast<const unsigned char*>(data);
        for (std::size_t i = 0; i < n; ++i) {
            h ^= static_cast<uint64_t>(p[i]);
            h *= 1099511628211ULL;
        }
    };
    mix(shard.data(), shard.size());
    mix(&width, sizeof(width));
    mix(&height, sizeof(height));
    mix(rgb.data(), rgb.size());
    return h;
}

struct ImgEmbEntry {
    uint64_t hash = 0;
    int width = 0;
    int height = 0;
    int rows = 0;
    std::vector<float> embeddings;  // [rows * output] host F32
};

class ImgEmbCache {
public:
    static constexpr std::size_t kMaxEntries = 16;

    bool lookup(uint64_t hash, int width, int height, int rows, std::vector<float>& out) {
        std::lock_guard<std::mutex> lk(mu_);
        for (auto it = entries_.begin(); it != entries_.end(); ++it) {
            if (it->hash == hash && it->width == width && it->height == height && it->rows == rows) {
                out = it->embeddings;
                entries_.splice(entries_.end(), entries_, it);
                return true;
            }
        }
        return false;
    }

    void insert(uint64_t hash, int width, int height, int rows, std::vector<float> emb) {
        std::lock_guard<std::mutex> lk(mu_);
        for (auto it = entries_.begin(); it != entries_.end(); ++it) {
            if (it->hash == hash && it->width == width && it->height == height && it->rows == rows) {
                it->embeddings = std::move(emb);
                entries_.splice(entries_.end(), entries_, it);
                return;
            }
        }
        while (entries_.size() >= kMaxEntries) entries_.pop_front();
        entries_.push_back(ImgEmbEntry{hash, width, height, rows, std::move(emb)});
    }

private:
    std::mutex mu_;
    std::list<ImgEmbEntry> entries_;
};

ImgEmbCache& img_emb_cache() {
    static ImgEmbCache c;
    return c;
}

template <class T> T read(std::istream& in) {
    T value;
    if (!in.read(reinterpret_cast<char*>(&value), sizeof(value)))
        throw std::runtime_error("truncated picture bundle");
    return value;
}

std::vector<Picture> pictures(const std::string& path, const std::vector<int32_t>& ids) {
    std::ifstream in(path, std::ios::binary);
    char magic[4];
    if (!in.read(magic, 4) || std::memcmp(magic, "DSI1", 4))
        throw std::runtime_error("invalid picture bundle");
    int count = read<int32_t>(in), end = 0, total = 0;
    if (count < 1 || size_t(count) > ids.size())
        throw std::runtime_error("invalid picture count");
    std::vector<Picture> result;
    for (int i = 0; i < count; ++i) {
        auto start = read<int64_t>(in);
        int width = read<int32_t>(in), height = read<int32_t>(in);
        if (start < end || start >= int64_t(ids.size()) || width < 32 || height < 32 || width % 32 ||
            height % 32 || int64_t(width) * height > 4194304)
            throw std::runtime_error("invalid picture dimensions or position");
        Picture p{int(start), width, height, {}};
        if (start + p.rows() >= int64_t(ids.size()))
            throw std::runtime_error("image span exceeds prompt");
        end = p.start + p.rows();
        if (!std::all_of(ids.begin() + start, ids.begin() + end, [](int id) { return id == 120120; }))
            throw std::runtime_error("invalid image placeholder span");
        total += p.rows();
        p.rgb.resize(size_t(width) * height * 3);
        if (!in.read(reinterpret_cast<char*>(p.rgb.data()), p.rgb.size()))
            throw std::runtime_error("truncated picture pixels");
        result.push_back(std::move(p));
    }
    if (std::count(ids.begin(), ids.end(), 120120) != total || in.peek() != std::char_traits<char>::eof())
        throw std::runtime_error("picture bundle and prompt disagree");
    return result;
}

struct PicturePrompt final : VisionPrompt {
    Buffer<float> rows;
    Buffer<int> axes, indices;
    PicturePrompt(int n, int row_count) : rows(size_t(row_count) * output), axes(3 * size_t(n)), indices(n) {}
    void embed(float* state, int base, int count, void* stream) override {
        count = std::min(count, rope.length - base);
        if (count > 0)
            embed_rows<<<count, threads, 0, static_cast<cudaStream_t>(stream)>>>(state, rows.ptr,
                                                                                 indices.ptr + base);
    }
};

} // namespace

bool probe_vision(const std::string& path, std::string& error) {
    try {
        Weights weights(path, false);
        return true;
    } catch (const std::exception& e) {
        error = e.what();
        return false;
    }
}

std::unique_ptr<VisionPrompt> encode_pictures(const std::string& shard, const std::string& path,
                                              const std::vector<int32_t>& ids, std::string& error,
                                              VisionMode mode, const VisionLendHooks& lend) {
    try {
        auto images = pictures(path, ids);
        int total = 0, n = static_cast<int>(ids.size());
        for (auto& image : images) {
            image.content_hash = hash_image_content(shard, image.width, image.height, image.rgb);
            total += image.rows();
        }
        auto result = std::make_unique<PicturePrompt>(n, total);
        result->image_hashes.reserve(images.size());
        for (const auto& image : images) {
            result->image_hashes.push_back(ImageSpanHash{image.start, image.rows(), image.content_hash});
        }
        std::vector<int> axes(size_t(n) * 3), indices(n, -1);
        result->image_mask.assign(n, 0);
        auto begin = std::chrono::steady_clock::now();
        VisionMode resolved = resolve_vision_mode(mode);

        // Plan 2 G4: check ImgEmbEntry LRU cache per image; only encode cache misses!
        std::vector<float> all_host_rows(size_t(total) * output, 0.0f);
        std::vector<std::size_t> miss_indices;
        std::vector<int> img_row_off(images.size(), 0);
        int cur_off = 0, cache_hits = 0;
        for (std::size_t idx = 0; idx < images.size(); ++idx) {
            img_row_off[idx] = cur_off;
            const auto& p = images[idx];
            std::vector<float> cached_emb;
            if (img_emb_cache().lookup(p.content_hash, p.width, p.height, p.rows(), cached_emb) &&
                cached_emb.size() == size_t(p.rows()) * output) {
                std::memcpy(all_host_rows.data() + size_t(cur_off) * output,
                            cached_emb.data(), cached_emb.size() * sizeof(float));
                ++cache_hits;
            } else {
                miss_indices.push_back(idx);
            }
            cur_off += p.rows();
        }

        auto run_cpu_misses = [&]() -> bool {
            std::vector<CpuPictureInput> cpu_imgs;
            cpu_imgs.reserve(miss_indices.size());
            for (std::size_t idx : miss_indices) {
                const auto& p = images[idx];
                cpu_imgs.push_back(CpuPictureInput{p.width, p.height, p.rgb.data()});
            }
            std::vector<float> miss_rows;
            if (!encode_pictures_cpu(shard, cpu_imgs, miss_rows, error)) {
                return false;
            }
            std::size_t src_row = 0;
            for (std::size_t idx : miss_indices) {
                const auto& p = images[idx];
                const std::size_t elems = size_t(p.rows()) * output;
                std::vector<float> one(miss_rows.begin() + (long)(src_row * output),
                                       miss_rows.begin() + (long)(src_row * output + elems));
                std::memcpy(all_host_rows.data() + size_t(img_row_off[idx]) * output,
                            one.data(), elems * sizeof(float));
                img_emb_cache().insert(p.content_hash, p.width, p.height, p.rows(), std::move(one));
                src_row += size_t(p.rows());
            }
            return true;
        };

        if (!miss_indices.empty()) {
            if (resolved == VisionMode::Cpu) {
                if (!run_cpu_misses()) return nullptr;
            } else {
                bool borrowed = false;
                auto restore_now = [&]() {
                    if (borrowed && lend.restore) {
                        lend.restore();
                        borrowed = false;
                    }
                };
                size_t free_b = 0, tot_b = 0;
                if (lend.borrow && cudaMemGetInfo(&free_b, &tot_b) == cudaSuccess) {
                    const size_t want_b = 1152ull << 20;
                    if (free_b < want_b) {
                        borrowed = lend.borrow(want_b - free_b);
                    }
                }
                bool gpu_ok = false;
                std::string gpu_err;
                try {
                    {
                        Weights weights(shard, true);
                        Encoder encoder{weights, {}};
                        for (std::size_t idx : miss_indices) {
                            const auto& p = images[idx];
                            const std::size_t elems = size_t(p.rows()) * output;
                            Buffer<float> tmp(elems);
                            encoder.image(p.rgb, p.width, p.height, tmp.ptr);
                            std::vector<float> one(elems);
                            check(cudaMemcpy(one.data(), tmp.ptr, elems * sizeof(float), cudaMemcpyDeviceToHost));
                            std::memcpy(all_host_rows.data() + size_t(img_row_off[idx]) * output,
                                        one.data(), elems * sizeof(float));
                            img_emb_cache().insert(p.content_hash, p.width, p.height, p.rows(), std::move(one));
                        }
                    }  // Weights + Encoder destroyed here: 0 MiB idle Vision VRAM before restore/return!
                    gpu_ok = true;
                } catch (const std::exception& ge) {
                    (void)cudaGetLastError();
                    gpu_err = ge.what();
                }
                restore_now();
                if (!gpu_ok) {
                    const bool is_oom = gpu_err.find("out of memory") != std::string::npos ||
                                        gpu_err.find("MemoryAllocation") != std::string::npos;
                    if (is_oom && mode == VisionMode::Auto) {
                        std::fprintf(stderr, "HY4_FLASH_VISION gpu_oom (%s) -> falling back to CPU vision (0 VRAM)\n",
                                     gpu_err.c_str());
                        resolved = VisionMode::Cpu;
                        if (!run_cpu_misses()) return nullptr;
                    } else {
                        error = gpu_err;
                        return nullptr;
                    }
                }
            }
        }
        result->rows.upload(all_host_rows.data(), all_host_rows.size());

        int i = 0, pos = 0, row = 0;
        auto text_until = [&](int end) {
            for (; i < end; ++i, ++pos)
                axes[i] = axes[n + i] = axes[2 * n + i] = pos;
        };
        for (const auto& p : images) {
            text_until(p.start);
            int cols = p.width / 32 + 1;
            for (int j = 0; j < p.rows(); ++j, ++i, ++row) {
                axes[i] = pos;
                axes[n + i] = pos + j / cols;
                axes[2 * n + i] = pos + j % cols;
                indices[i] = row;
                result->image_mask[i] = 1;
            }
            pos += std::max(cols, p.height / 32);
        }
        text_until(n);
        result->axes.upload(axes.data(), axes.size());
        result->indices.upload(indices.data(), indices.size());
        result->rope = {result->axes.ptr, n, pos - n};
        double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count();
        std::fprintf(stderr, "HY4_FLASH_VISION encoded pictures=%zu rows=%d cache_hits=%d encode_s=%.3f format=gguf backend=%s\n",
                     images.size(), total, cache_hits, elapsed, vision_mode_name(resolved));
        return result;
    } catch (const std::exception& e) {
        error = e.what();
        return nullptr;
    }
}
} // namespace strata::hy4_flash
