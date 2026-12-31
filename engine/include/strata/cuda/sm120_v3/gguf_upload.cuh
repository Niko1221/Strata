#pragma once
// gguf_upload.cuh — brings tensors of a GGUF file to the GPU in the layout that the kernels of the header pack read.
//
//   gguf::Uploader up;   up.init(16ull << 30);                                  // one block of device memory for all weights, and pinned buffers
//   gguf::Matrix qkv;    up.matrix({m.find("blk.0.attn_qkv_gate.weight")}, &qkv);
//   gguf::Experts gu;    up.experts({m.find("blk.0.ffn_gate_exps.weight"), m.find("blk.0.ffn_up_exps.weight")}, &gu);     // gate rows, then up rows
//   up.finish();                                                                // the bytes have arrived; before the first launch
//   g.dense = qkv.data;   or   g.experts = {gu.ptr, ids, 8};
// Every call returns false on failure; error() says why.
//
// WHAT THE KERNELS NEED, BY FORMAT. The bytes of the file can be used as they are in every format that the pack reads:
//   Q4_0, Q4_K, Q6_K, Q8_0, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_XS, BF16, F32
//                     rows of whole blocks without padding, fields in the order of the file. Nothing is converted
//   gate and up       two tensors in the file, one matrix per expert for the kernels. Their pieces are interleaved on the way through the pinned buffer,
//                     which every byte passes anyway, so this costs no extra pass
//   Q5_K, IQ1_S, IQ1_M, Q1_0, Q2_K, Q3_K, IQ4_NL, NVFP4   no kernel in the pack: refused, unless the caller has a kernel of its own and says so with
//                     accept(type), or asks for expand()
//   expand()          decodes a tensor of any type to FP32 with a decoder of the caller: large, slow to load, and only meant to be right
// A matrix starts at a multiple of 256 bytes, and the memory behind it is readable, as the kernels demand. K has to be a multiple of 256.
#include "gguf_loader.hpp"
#include "weight_format.hpp"

#include <functional>
#include <thread>

namespace strata::gguf {

using cuda::sm120_v3::WeightFormat;

// The pack's name for the type of a tensor. False: the pack has no kernel that reads it.
inline bool weight_format(const Tensor& t, WeightFormat* out) {
    switch (t.type_id) {
        case 0: *out = WeightFormat::F32; return true;
        case 2: *out = WeightFormat::Q4_0; return true;
        case 8: *out = WeightFormat::Q8_0; return true;
        case 12: *out = WeightFormat::Q4_K; return true;
        case 14: *out = WeightFormat::Q6_K; return true;
        case 16: *out = WeightFormat::IQ2_XXS; return true;
        case 17: *out = WeightFormat::IQ2_XS; return true;
        case 18: *out = WeightFormat::IQ3_XXS; return true;
        case 21: *out = WeightFormat::IQ3_S; return true;
        case 22: *out = WeightFormat::IQ2_S; return true;
        case 23: *out = WeightFormat::IQ4_XS; return true;
        case 30: *out = WeightFormat::BF16; return true;
        default: return false;
    }
}

struct Matrix {
    const std::uint8_t* data = nullptr;       // device
    WeightFormat format = WeightFormat::F32;  // the pack's name; without meaning for a type allowed with accept()
    std::uint32_t type_id = 0;                // the file's number; 0 (F32) after expand()
    int N = 0, K = 0;
    std::size_t bytes = 0;
};
struct Experts {
    const std::uint8_t* const* ptr = nullptr;  // device, [count]: address of every expert's matrix; null for one that was not uploaded
    WeightFormat format = WeightFormat::F32;   // as in Matrix
    std::uint32_t type_id = 0;
    int N = 0, K = 0, count = 0;
    std::size_t bytes = 0;                     // of one expert
};

using Tensors = std::vector<const Tensor*>;  // stacked: the rows of the first, then those of the next
// Decodes whole rows of a tensor to FP32.
using Decoder = std::function<bool(const Tensor& t, const std::uint8_t* rows, std::uint64_t weights, float* out)>;

class Uploader {
  public:
    Uploader() = default;
    Uploader(const Uploader&) = delete;
    Uploader& operator=(const Uploader&) = delete;
    ~Uploader() { release(); }

    const std::string& error() const { return error_; }
    std::size_t used() const { return used_; }
    // The caller has a kernel for this type of tensor that reads the bytes of the file.
    void accept(std::uint32_t type_id) { accepted_.push_back(type_id); }

    // device_bytes: room for all weights together. threads: for the copy from the mapped file into the pinned buffers.
    bool init(std::size_t device_bytes, int threads = 8, std::size_t buffer_bytes = std::size_t{32} << 20) {
        release();
        threads_ = threads < 1 ? 1 : threads;
        buffer_bytes_ = buffer_bytes;
        capacity_ = device_bytes;
        if (!ok(cudaMalloc(&base_, device_bytes), "device memory for the weights") || !ok(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking), "stream")) return false;
        for (Buffer& b : buffers_) {
            if (!ok(cudaHostAlloc(&b.host, buffer_bytes, cudaHostAllocWriteCombined), "pinned memory") || !ok(cudaEventCreate(&b.done), "event")) return false;
        }
        return true;
    }

    void release() {
        if (stream_ != nullptr) cudaStreamSynchronize(stream_);
        for (Buffer& b : buffers_) {
            if (b.host != nullptr) cudaFreeHost(b.host);
            if (b.done != nullptr) cudaEventDestroy(b.done);
            b = Buffer();
        }
        if (stream_ != nullptr) cudaStreamDestroy(stream_);
        if (base_ != nullptr) cudaFree(base_);
        stream_ = nullptr;
        base_ = nullptr;
        capacity_ = used_ = filled_ = 0;
        current_ = 0;
        failed_ = false;
    }

    // Forgets all matrices, so that the memory can be used again. Nothing may still read them.
    bool clear() {
        const bool good = finish();
        used_ = 0;
        return good;
    }

    // One dense matrix, or matrix `index` of tensors with several.
    bool matrix(const Tensors& parts, Matrix* out, std::uint64_t index = 0) {
        Matrix m;
        std::uint64_t count = 0;
        if (!shape(parts, &m.format, &m.N, &m.K, &count, &m.bytes)) return false;
        if (index >= count) return refuse(parts[0]->name + " has only " + std::to_string(count) + " matrices");
        std::uint8_t* at = place(m.bytes);
        if (at == nullptr) return false;
        m.data = at;
        m.type_id = parts[0]->type_id;
        for (const Tensor* t : parts) {
            if (!write(at, t->matrix(index), t->matrix_bytes())) return false;
            at += t->matrix_bytes();
        }
        *out = m;
        return true;
    }

    // All experts, or only those in `wanted`.
    bool experts(const Tensors& parts, Experts* out, const std::vector<int>& wanted = {}) {
        Experts e;
        std::uint64_t count = 0;
        if (!shape(parts, &e.format, &e.N, &e.K, &count, &e.bytes)) return false;
        e.type_id = parts[0]->type_id;
        return each_expert(parts, count, wanted, &e, out, [&](std::uint8_t* at, std::uint64_t i) {
            for (const Tensor* t : parts) {
                if (!write(at, t->matrix(i), t->matrix_bytes())) return false;
                at += t->matrix_bytes();
            }
            return true;
        });
    }

    // The same for types without a kernel: FP32, 32 bits per weight.
    bool expand(const Tensors& parts, const Decoder& decode, Matrix* out, std::uint64_t index = 0) {
        Matrix m;
        std::uint64_t count = 0;
        if (!expanded_shape(parts, &m.N, &m.K, &count, &m.bytes)) return false;
        if (index >= count) return refuse(parts[0]->name + " has only " + std::to_string(count) + " matrices");
        std::uint8_t* at = place(m.bytes);
        if (at == nullptr || !write_expanded(parts, decode, at, index)) return false;
        m.data = at;
        *out = m;
        return true;
    }
    bool expand_experts(const Tensors& parts, const Decoder& decode, Experts* out, const std::vector<int>& wanted = {}) {
        Experts e;
        std::uint64_t count = 0;
        if (!expanded_shape(parts, &e.N, &e.K, &count, &e.bytes)) return false;
        return each_expert(parts, count, wanted, &e, out, [&](std::uint8_t* at, std::uint64_t i) { return write_expanded(parts, decode, at, i); });
    }

    // Any host bytes, for example norms, to a place of their own.
    bool bytes(const void* data, std::size_t size, const std::uint8_t** out) {
        std::uint8_t* at = place(size);
        if (at == nullptr || !write(at, static_cast<const std::uint8_t*>(data), size)) return false;
        *out = at;
        return true;
    }

    // Everything handed over so far is on the device when this returns true.
    bool finish() { return !failed_ && flush() && ok(cudaStreamSynchronize(stream_), "copy to the device"); }

  private:
    struct Buffer {
        std::uint8_t* host = nullptr;
        cudaEvent_t done = nullptr;
    };

    bool refuse(const std::string& why) {
        error_ = why;
        return false;
    }
    bool ok(cudaError_t e, const char* what) {
        if (e == cudaSuccess) return true;
        failed_ = true;
        return refuse(std::string(what) + ": " + cudaGetErrorString(e));
    }

    // Shape of the stacked matrices: every part needs the same row length and the same number of matrices.
    bool stack(const Tensors& parts, int* N, int* K, std::uint64_t* count) {
        if (parts.empty()) return refuse("no tensor given");
        std::uint64_t rows = 0;
        for (const Tensor* t : parts) {
            if (t == nullptr) return refuse("a tensor is missing in the file");
            if (t->data == nullptr) return refuse(t->name + ": unknown type " + std::to_string(t->type_id));
            if (t->K() != parts[0]->K() || t->matrices() != parts[0]->matrices()) return refuse(t->name + " and " + parts[0]->name + " have different shapes");
            rows += t->N();
        }
        if (parts[0]->K() % 256 != 0 || parts[0]->K() > (1u << 24) || rows > (1u << 24)) return refuse(parts[0]->name + ": no kernel takes this shape (rows of " + std::to_string(parts[0]->K()) + " values)");
        *N = static_cast<int>(rows);
        *K = static_cast<int>(parts[0]->K());
        *count = parts[0]->matrices();
        return true;
    }
    bool shape(const Tensors& parts, WeightFormat* format, int* N, int* K, std::uint64_t* count, std::size_t* one) {
        if (!stack(parts, N, K, count)) return false;
        *one = 0;
        for (const Tensor* t : parts) {
            if (t->type_id != parts[0]->type_id) return refuse(t->name + " and " + parts[0]->name + " have different types and cannot be one matrix");
            if (!weight_format(*t, format) && std::find(accepted_.begin(), accepted_.end(), t->type_id) == accepted_.end()) return refuse(t->name + ": the pack has no kernel for " + t->info->name);
            *one += static_cast<std::size_t>(t->matrix_bytes());
        }
        return true;
    }
    bool expanded_shape(const Tensors& parts, int* N, int* K, std::uint64_t* count, std::size_t* one) {
        if (!stack(parts, N, K, count)) return false;
        *one = static_cast<std::size_t>(*N) * static_cast<std::size_t>(*K) * sizeof(float);
        return true;
    }

    template <class Write>
    bool each_expert(const Tensors& parts, std::uint64_t count, const std::vector<int>& wanted, Experts* e, Experts* out, const Write& write_one) {
        if (count > (1u << 16)) return refuse(parts[0]->name + ": too many experts");
        std::vector<const std::uint8_t*> table(static_cast<std::size_t>(count), nullptr);
        const std::size_t n = wanted.empty() ? table.size() : wanted.size();
        for (std::size_t i = 0; i < n; ++i) {
            const int id = wanted.empty() ? static_cast<int>(i) : wanted[i];
            if (id < 0 || static_cast<std::uint64_t>(id) >= count) return refuse(parts[0]->name + " has no expert " + std::to_string(id));
            if (table[static_cast<std::size_t>(id)] != nullptr) continue;
            std::uint8_t* at = place(e->bytes);
            if (at == nullptr || !write_one(at, static_cast<std::uint64_t>(id))) return false;
            table[static_cast<std::size_t>(id)] = at;
        }
        const std::uint8_t* list = nullptr;
        if (!bytes(table.data(), table.size() * sizeof(table[0]), &list)) return false;
        e->ptr = reinterpret_cast<const std::uint8_t* const*>(list);
        e->count = static_cast<int>(count);
        *out = *e;
        return true;
    }

    std::uint8_t* place(std::size_t size) {
        const std::size_t start = (used_ + 255) & ~std::size_t{255};
        if (failed_) return nullptr;
        if (size > capacity_ || start > capacity_ - size) {
            refuse("the device memory given to init() is too small: " + std::to_string(capacity_ >> 20) + " MiB");
            return nullptr;
        }
        used_ = start + size;
        return base_ + start;
    }

    // Collects pieces for one stretch of device memory in a pinned buffer and sends it when it is full or when the next piece belongs elsewhere.
    bool write(std::uint8_t* to, const std::uint8_t* from, std::size_t size) {
        while (size > 0) {
            if (filled_ > 0 && to != target_ + filled_ && !flush()) return false;
            if (filled_ == 0) {
                if (!ok(cudaEventSynchronize(buffers_[current_].done), "copy to the device")) return false;
                target_ = to;
            }
            const std::size_t n = std::min(size, buffer_bytes_ - filled_);
            copy(buffers_[current_].host + filled_, from, n);
            filled_ += n;
            to += n;
            from += n;
            size -= n;
            if (filled_ == buffer_bytes_ && !flush()) return false;
        }
        return !failed_;
    }
    bool write_expanded(const Tensors& parts, const Decoder& decode, std::uint8_t* at, std::uint64_t index) {
        for (const Tensor* t : parts) {
            const std::uint64_t K = t->K(), rows = t->N(), step = std::max<std::uint64_t>(1, (std::uint64_t{4} << 20) / K);
            std::vector<float> w;
            for (std::uint64_t r = 0; r < rows; r += step) {
                const std::uint64_t n = std::min(step, rows - r);
                w.resize(static_cast<std::size_t>(n * K));
                std::vector<std::thread> pool;
                std::vector<char> good(static_cast<std::size_t>(threads_), 1);
                for (int i = 0; i < threads_; ++i) {
                    pool.emplace_back([&, i] {
                        const std::uint64_t a = n * static_cast<std::uint64_t>(i) / static_cast<std::uint64_t>(threads_), b = n * static_cast<std::uint64_t>(i + 1) / static_cast<std::uint64_t>(threads_);
                        if (b > a) good[static_cast<std::size_t>(i)] = decode(*t, t->matrix(index) + (r + a) * t->row_bytes(), (b - a) * K, w.data() + a * K);
                    });
                }
                for (std::thread& p : pool) p.join();
                if (std::find(good.begin(), good.end(), 0) != good.end()) return refuse(t->name + ": the decoder does not know " + t->info->name);
                if (!write(at, reinterpret_cast<const std::uint8_t*>(w.data()), w.size() * sizeof(float))) return false;
                at += w.size() * sizeof(float);
            }
        }
        return true;
    }
    void copy(std::uint8_t* to, const std::uint8_t* from, std::size_t size) const {
        const std::size_t least = std::size_t{1} << 20;  // smaller pieces are not worth a thread
        const int n = static_cast<int>(std::min<std::size_t>(static_cast<std::size_t>(threads_), size / least));
        if (n <= 1) {
            std::memcpy(to, from, size);
            return;
        }
        std::vector<std::thread> pool;
        for (int i = 0; i < n; ++i) {
            const std::size_t a = size / static_cast<std::size_t>(n) * static_cast<std::size_t>(i), b = i + 1 == n ? size : size / static_cast<std::size_t>(n) * static_cast<std::size_t>(i + 1);
            pool.emplace_back([=] { std::memcpy(to + a, from + a, b - a); });
        }
        for (std::thread& p : pool) p.join();
    }
    bool flush() {
        if (filled_ == 0) return true;
        Buffer& b = buffers_[current_];
        const bool sent = ok(cudaMemcpyAsync(target_, b.host, filled_, cudaMemcpyHostToDevice, stream_), "copy to the device") && ok(cudaEventRecord(b.done, stream_), "copy to the device");
        filled_ = 0;
        current_ = (current_ + 1) % 3;
        return sent;
    }

    std::string error_;
    std::vector<std::uint32_t> accepted_;
    std::uint8_t *base_ = nullptr, *target_ = nullptr;
    std::size_t capacity_ = 0, used_ = 0, buffer_bytes_ = 0, filled_ = 0;
    Buffer buffers_[3];
    int current_ = 0, threads_ = 1;
    bool failed_ = false;
    cudaStream_t stream_ = nullptr;
};

}  // namespace strata::gguf
