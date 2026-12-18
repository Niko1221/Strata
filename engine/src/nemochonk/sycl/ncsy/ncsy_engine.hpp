#pragma once
// =============================================================================
// ncsy_engine.hpp - NemoChonk-Nano-95B-A7B forward pass on Intel SYCL (Arc / Battlemage), from .strata v3.1 packs.
// Trunk weights live in VRAM; routed experts are VRAM-resident when they fit (hottest first by the pack's p_hit),
// the rest are streamed from the memory-mapped pack (page cache / SSD) into scratch slots on a miss.
// =============================================================================
#include "ncsy_kernels.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace ncsy {

inline double now_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

inline int code_of(const std::string& f) {
    if (f == "S8_K") return C_S8K;
    if (f == "S6_K") return C_S6K;
    if (f == "S5_K") return C_S5K;
    if (f == "S4_K") return C_S4K;
    if (f == "S3_K") return C_S3K;
    if (f == "S2_K") return C_S2K;
    if (f == "S2_E8P") return C_E8P;
    if (f == "MXFP4") return C_MXFP4;
    if (f == "BF16") return C_BF16;
    if (f == "F32") return C_F32;
    if (f == "U8") return 21;
    return -1;
}

struct Tensor {
    std::string name;
    int code = -1, rows = 0, cols = 0;
    uint64_t off = 0, bytes = 0;  // off: relative to section 1 start
    bool fwht = false;
    const uint8_t* host = nullptr;
    uint8_t* dev = nullptr;
};

struct ExpertEntry {  // 32 B, same as StrataExpertEntryV11
    uint16_t expert_id;
    uint8_t w1_code, w2_code;
    uint16_t cluster, flags;
    uint64_t body_off;
    uint32_t body_bytes, w2_off, aux0, aux1;
};
static_assert(sizeof(ExpertEntry) == 32);

struct MappedFile {
    const uint8_t* p = nullptr;
    uint64_t size = 0;
#ifdef _WIN32
    HANDLE hf = INVALID_HANDLE_VALUE, hm = nullptr;
#endif
    bool open(const std::string& path) {
#ifdef _WIN32
        hf = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL | FILE_FLAG_RANDOM_ACCESS, nullptr);
        if (hf == INVALID_HANDLE_VALUE) return false;
        LARGE_INTEGER sz;
        GetFileSizeEx(hf, &sz);
        size = static_cast<uint64_t>(sz.QuadPart);
        hm = CreateFileMappingA(hf, nullptr, PAGE_READONLY, 0, 0, nullptr);
        if (!hm) return false;
        p = static_cast<const uint8_t*>(MapViewOfFile(hm, FILE_MAP_READ, 0, 0, 0));
        return p != nullptr;
#else
        int fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) return false;
        struct stat st;
        fstat(fd, &st);
        size = static_cast<uint64_t>(st.st_size);
        void* m = mmap(nullptr, size, PROT_READ, MAP_SHARED, fd, 0);
        if (m == MAP_FAILED) return false;
        p = static_cast<const uint8_t*>(m);
        return true;
#endif
    }
};

struct Opts {
    std::string pack, idx;
    int max_ctx = 32768;
    int chunk = 1024;
    double reserve_gib = 2.0;     // VRAM kept free for activations, KV and the driver
    double pool_gib = -1;         // expert pool cap (-1: all that fits)
    bool prof = false;
};

struct Prof {
    std::map<std::string, double> t;
    std::map<std::string, long> n;
};

class Engine {
public:
    sycl::queue q;
    Opts o;
    MappedFile mf;
    uint64_t sec[6][2]{};
    std::vector<int> lids, moe_lids;
    std::unordered_map<std::string, Tensor> tens;
    std::vector<ExpertEntry> ents;  // [28*512]
    const uint8_t* sec4 = nullptr;
    uint8_t* e8p = nullptr;
    int D = 3072, V = 262144;
    Prof prof;

    // expert residency
    std::vector<uint8_t*> exp_dev;  // per (slot*512+e): device pointer or null
    static constexpr int kScratch = 16;
    uint8_t* scratch[kScratch] = {};
    size_t scratch_bytes = 0;
    int scratch_next = 0;
    bool uniform_flags = false;
    MultiItem *items_d = nullptr, *items_h = nullptr;
    float *xin10 = nullptr, *h10 = nullptr;
    long n_hit = 0, n_miss = 0;
    size_t pool_bytes = 0, trunk_bytes = 0;
    int n_resident = 0;

    // state
    int past = 0;
    std::vector<float*> gdp_S, gdp_prev;
    std::vector<float*> kc, vc, ikc;  // per DSA layer (index by order of appearance)
    std::unordered_map<int, int> gdp_idx, dsa_idx;

    // activation buffers
    int CH = 1024;
    float *qin, *qi, *wi, *scores;
    float *st_a, *st_b, *st_m, *xa, *xb, *xt, *proj, *co, *qn, *kn, *beta, *decay, *gout, *gu, *qd, *ikr, *ato, *glog, *wts, *zin, *eo, *zr, *zn, *ur, *us, *um, *uf, *hbuf, *xin, *obuf, *emb, *hfin, *logits;
    int32_t *ids_d, *idx_d, *rows_d, *pos_d, *am_d, *sel_d;

    Engine() : q(sycl::gpu_selector_v, sycl::property_list{sycl::property::queue::in_order()}) {}

    template <class T>
    T* dalloc(size_t n) {
        void* p = sycl::malloc_device(n * sizeof(T), q);
        if (!p) throw std::runtime_error("device allocation failed (" + std::to_string(n * sizeof(T) / 1048576) + " MiB)");
        return static_cast<T*>(p);
    }

    double free_gib() {
        try {
            if (q.get_device().has(sycl::aspect::ext_intel_free_memory))
                return q.get_device().get_info<sycl::ext::intel::info::device::free_memory>() / 1073741824.0;
        } catch (...) {}
        return -1;
    }

    const Tensor& T(const std::string& n) const {
        auto it = tens.find(n);
        if (it == tens.end()) throw std::runtime_error("missing tensor " + n);
        return it->second;
    }
    bool has(const std::string& n) const { return tens.count(n) != 0; }

    float hostf(const std::string& n, int i) const { return reinterpret_cast<const float*>(T(n).host)[i]; }

    void load(const Opts& op);
    void alloc_state();
    void reset();
    // returns logits of the last `nlog` positions (host, [nlog][V]) when out != nullptr
    void forward(const int32_t* ids, int n, std::vector<float>* out, int nlog);
    int32_t next_token_greedy();  // argmax of the last logits row (device)
    int32_t next_token_greedy_from(const float* l) const {
        int b = 0;
        for (int i = 1; i < V; ++i) if (l[i] > l[b]) b = i;
        return b;
    }
    void prefill_chunk(const int32_t* ids, int n, bool want_logits, int nlog);
    std::function<void(const float* logits, int pos0, int nrows)> all_cb;  // when set, forward() returns the logits of every position through it

    uint8_t* expert_slab(int slot, int e, const ExpertEntry*& en, int scratch_slot = -1);
    void sync() { q.wait(); }

    void run_block(int bi, int T, int pos0);
    void gdp_layer(int lid, int T);
    void dsa_layer(int lid, int T);
    void moe_layer(int lid, int T);
    void dense_ffn(int lid, int T);

    float* cur;  // state buffer currently holding the residual streams
    float* alt;
    long long dev_ops = 0;
    void tick(const char* name, double t0) {
        if (!o.prof) return;
        q.wait();
        const double dt = now_s() - t0;
        prof.t[name] += dt;
        prof.n[name] += 1;
    }
};

}  // namespace ncsy
