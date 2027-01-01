// ncx_pack.hpp - self-contained reader for NemoChonk .strata v3.1 packs (header, Section 0 manifest,
// Section 1 trunk tensors, Section 3 expert directory, Section 4 slabs, Section 5 golden vectors).
// Written against the REAL packs (nc-cuda lane): tensor names, formats and the Section 5 layout come
// from the shipped Compact pack, not from the docs.
#pragma once
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace ncx {

// ---- tiny JSON value (enough for the manifest, Section 5 header and prompt files) ----
struct Json {
    enum Type { Null, Bool, Num, Str, Arr, Obj } type = Null;
    bool b = false;
    double num = 0;
    std::string str;
    std::vector<Json> arr;
    std::vector<std::pair<std::string, Json>> obj;
    const Json* get(const std::string& k) const;  // defined after the struct: libstdc++ 14 needs Json complete to iterate vector<pair<string, Json>>
    int64_t i64() const { return (int64_t)num; }
    Json();
    ~Json();
    Json(const Json&);
    Json(Json&&) noexcept;
    Json& operator=(const Json&);
    Json& operator=(Json&&) noexcept;
};
inline Json::Json() = default;
inline Json::~Json() = default;
inline Json::Json(const Json&) = default;
inline Json::Json(Json&&) noexcept = default;
inline Json& Json::operator=(const Json&) = default;
inline Json& Json::operator=(Json&&) noexcept = default;
inline const Json* Json::get(const std::string& k) const {
    for (auto& kv : obj) if (kv.first == k) return &kv.second;
    return nullptr;
}
bool json_parse(const char* s, size_t n, Json& out, std::string& err);

enum Code : int {
    C_S2_K = 2, C_S3_K = 3, C_S4_K = 4, C_S5_K = 5, C_S6_K = 6, C_S2_E8P = 7, C_S8_K = 8, C_MXFP4 = 9, C_MXFP4_SQ = 10, C_MXFP4_SQD = 12, C_MXFP4_SQ3 = 13, C_MXFP4_SQD3 = 14,
    C_BF16 = 16, C_F32 = 17, C_I32 = 18, C_I16 = 19, C_U16 = 20, C_U8 = 21,
    C_IQ1_S = 31, C_IQ1_M = 32, C_IQ2_XXS = 33, C_IQ2_XS = 34, C_IQ2_S = 35,
    C_IQ3_XXS = 36, C_IQ3_S = 37, C_IQ4_XS = 38, C_Q4_K = 39, C_Q8_0 = 40,
#if defined(STRATA_USE_HIP)
    C_R4_IQ3S = 41, C_R4_IQ3XXS = 42, C_R4_IQ2_32 = 43, C_R4_IQ2_16 = 44, C_R4_IQ1_16 = 45, C_R4_IQ1_32 = 46
#else
    C_R4_IQ3S_32 = 41, C_R4_IQ3XXS_32 = 42, C_R4_IQ2_32 = 43,
    C_R4_IQ1_32 = 44, C_R4_IQ2_16 = 45, C_R4_IQ1_16 = 46
#endif
};
#if defined(STRATA_USE_HIP)
inline bool code_is_gguf_iq(int code) { return code >= C_IQ1_S && code <= C_R4_IQ1_32; }
#else
inline bool code_is_r4(int code) { return code >= C_R4_IQ3S_32 && code <= C_R4_IQ1_16; }
inline bool code_is_gguf_iq(int code) { return code >= C_IQ1_S && code <= C_R4_IQ1_16; }
inline int r4_code_for(int code) {
    switch (code) {
        case C_IQ3_S:   return C_R4_IQ3S_32;
        case C_IQ3_XXS: return C_R4_IQ3XXS_32;
        case C_IQ2_XXS: return C_R4_IQ2_32;
        case C_IQ2_XS:  return C_R4_IQ2_16;
        case C_IQ2_S:   return C_R4_IQ2_16;
        case C_IQ1_S:   return C_R4_IQ1_32;
        case C_IQ1_M:   return C_R4_IQ1_16;
        default:        return 0;
    }
}
#endif
int code_from_name(const std::string& n);
// bytes of one [rows, cols] matrix in this codec (0 for unknown)
uint64_t matrix_bytes(int code, uint64_t rows, uint64_t cols);

struct Tensor {
    std::string name, fmt;
    int code = 0;
    std::vector<int64_t> shape;
    uint64_t off = 0;    // absolute file offset
    uint64_t bytes = 0;
    bool fwht = false;
    int synth_idx = -1;  // >= 0: lives in Pack::synth_bufs[synth_idx] (GGUF load-time permuted/derived tensors)
    int64_t rows() const { return shape.size() >= 2 ? shape[0] : 1; }
    int64_t cols() const { return shape.empty() ? 0 : shape.back(); }
    int64_t numel() const { int64_t n = 1; for (auto s : shape) n *= s; return n; }
};

struct Expert {
    uint8_t c1 = 0, c2 = 0;   // codec of w1 [4096,768] and w2 [768,4096]
    uint16_t flags = 0;       // bit0 w1 fwht128, bit1 w2 fwht128
    uint64_t off = 0;         // absolute file offset of w1 (or combined slab for .strata)
    uint64_t w2_file_off = 0; // absolute file offset of w2 (for .strata: off + w2off; for .gguf: ffn_down_exps slice)
    uint32_t bytes = 0, w2off = 0, lid = 0;
    uint32_t w1_raw_bytes = 0, w2_raw_bytes = 0;
    float p_hit = 0;
    uint8_t sq = 0;
    uint32_t fbytes = 0, fw2off = 0;
};

struct S5Record {
    std::string code;
    int code_id = 0;
    int n_elems = 0;
    uint64_t enc_off = 0, enc_bytes = 0, dec_off = 0;
    double dot_f32 = 0, dot_fwht = 0;
};

struct Pack {
    std::string path;
    const uint8_t* map = nullptr;
    uint64_t size = 0;
    int fd = -1;
    void* win_file = nullptr;  // Windows: primary file HANDLE and mapping HANDLE (unused on POSIX)
    void* win_map = nullptr;
    mutable std::mutex win_pool_mu;         // P27: per-thread exclusive Windows read HANDLE pool
    mutable std::vector<void*> win_pool;    // eliminates NT synchronous file-object lock contention across reader threads
    uint16_t profile = 0;
    uint64_t sec_off[6] = {}, sec_len[6] = {};
    std::string manifest_text;
    Json manifest;
    std::vector<Tensor> tensors;
    std::unordered_map<std::string, int> index;
    std::vector<int> layer_ids, moe_ids;
    int n_experts = 0;
    std::vector<Expert> experts;  // moe_slot * n_experts + e
    uint8_t e8p[256 * 8] = {};
    bool have_e8p = false;
    std::vector<S5Record> s5;
    const uint8_t* s5_blob = nullptr;  // base of the Section 5 binary blob
    uint64_t s5_x_off = 0;
    bool mx_squeezed = false;

    bool open(const std::string& p, std::string& err);
    bool squeeze_mx(int threads, int mode, std::string& err);
    void close();
    ~Pack() { close(); }
    const Tensor* find(const std::string& name) const {
        auto it = index.find(name);
        return it == index.end() ? nullptr : &tensors[(size_t)it->second];
    }
    // Section 1 is read once, sequentially, into RAM (read_sec1) instead of being faulted in page by page
    uint8_t* sec1buf = nullptr;
    bool is_gguf = false;
    // What a .gguf file holds: the model itself, or one of its two companion files (standard companion layout: mtp-*.gguf, mmproj-*.gguf).
    // A companion is presented under the tensor names of the DMTP5 / Vision .strata packs, so both loaders read either file.
    enum GgufKind : uint8_t { GGUF_MODEL = 0, GGUF_MTP = 1, GGUF_VISION = 2 };
    GgufKind gguf_kind = GGUF_MODEL;
    bool mx_blocks = false;  // .gguf whose experts are all MXFP4 (Unsloth UD-Q4_K_XL): stored as 17-byte blocks, pread_expert gives the pack's plane layout
    bool iq_experts() const { return is_gguf && !mx_blocks; }  // experts for the IQ kernels; MXFP4 experts run on the .strata kernels
    // Files 2..N of a split .gguf.  Offsets are global: file k starts at `base`, the sum of the sizes before it (file 1: 0).
    struct Part { const uint8_t* map = nullptr; uint64_t base = 0, size = 0; int fd = -1; void* win_file = nullptr; void* win_map = nullptr; };
    std::vector<Part> parts;
    const uint8_t* at(uint64_t off) const {
        for (size_t i = parts.size(); i-- > 0;) if (off >= parts[i].base) return parts[i].map + (off - parts[i].base);
        return map + off;
    }
    std::vector<std::vector<uint8_t>> synth_bufs;
    const uint8_t* ptr(const Tensor& t) const {
        if (t.synth_idx >= 0) return synth_bufs[(size_t)t.synth_idx].data();
        if (sec1buf && t.off >= sec_off[1] && t.off + t.bytes <= sec_off[1] + sec_len[1]) return sec1buf + (t.off - sec_off[1]);
        return at(t.off);
    }
    bool read_sec1(std::string& err, int threads = 4);
    void release_sec1();
    // read [off, off+n) of the file with pread (sequential/large requests, no page-fault storm)
    bool pread_all(void* dst, uint64_t off, uint64_t n) const;
    // read one expert slab (contiguous for .strata; separate w1 + w2 slices packed into [0, w2off) + [w2off, bytes) for .gguf)
    bool pread_expert(const Expert& x, void* dst) const;
    // batch-read many experts into base + offsets[g] using file-offset sorted spans + O_DIRECT on Linux (zero page-cache thrash)
    bool pread_experts_batch(const std::vector<int>& ids, uint8_t* base, const std::vector<int64_t>& offsets) const;
    const Expert& expert(int moe_slot, int e) const { return experts[(size_t)moe_slot * (size_t)n_experts + (size_t)e]; }
    bool open_gguf(std::string& err);
    void release_synth() { std::vector<std::vector<uint8_t>>().swap(synth_bufs); }  // after the last ptr() of a companion file
    bool open_part(const std::string& p, uint64_t base, std::string& err);
};

}  // namespace ncx
