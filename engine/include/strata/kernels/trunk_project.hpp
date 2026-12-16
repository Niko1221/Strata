#pragma once
#include "strata/artifact/gguf_reader.hpp"
#include <charconv>
#include <cstdlib>
#include <cerrno>
#if !defined(STRATA_USE_HIP) && !defined(STRATA_PROJECT_CPU_ONLY)
#include <cuda_runtime.h>
#endif

namespace strata::trunk_project {
// A single CLI invocation owns its directions until all graph/session objects die.
struct Session;
inline thread_local Session* active = nullptr;
struct Session {
    int first = 1, last = 0, width = 0;
    float scale = 0;
    std::string path;
    std::vector<float> host;
    float* device = nullptr;
    Session() = default;
    Session(const Session&) = delete;
    Session& operator=(const Session&) = delete;
    ~Session() {
        if (active == this) active = nullptr;
#if !defined(STRATA_USE_HIP) && !defined(STRATA_PROJECT_CPU_ONLY)
        if (device) cudaFree(device);
#endif
    }
    static bool positive(const std::string& s, int& n) {
        auto r = std::from_chars(s.data(), s.data()+s.size(), n);
        return r.ec == std::errc{} && r.ptr == s.data()+s.size() && n > 0;
    }
    static bool fail(const char* why) {
        std::fprintf(stderr, "control-vector: %s\n", why);
        return false;
    }
    // Compact a private argv copy; never change the dispatcher's arguments.
    std::vector<char*> args;
    bool parse(int& argc, char**& argv) {
        if (active) return fail("nested session unsupported");
        bool range = false, mode = false;
        args.push_back(argv[0]);
        for (int i=1; i<argc; ++i) {
            std::string a(argv[i]);
            if (a == "--control-vector-scaled") {
                if (!path.empty() || ++i >= argc) return fail("expected one FILE:SCALE");
                std::string v(argv[i]);
                auto p = v.rfind(':');
                if (!p || p == std::string::npos || p+1 == v.size()) return fail("expected FILE:SCALE");
                path = v.substr(0,p);
                char* end = nullptr;
                errno = 0;
                scale = std::strtof(v.c_str()+p+1, &end);
                if (errno || *end || !std::isfinite(scale)) return fail("invalid scale");
            } else if (a == "--control-vector-layer-range") {
                if (range || i+2 >= argc || !positive(argv[++i],first) || !positive(argv[++i],last) || last<first)
                    return fail("expected 1-based inclusive START END");
                range = true;
            } else if (a == "--cvec-mode") {
                if (mode || ++i >= argc || std::strcmp(argv[i],"project")) return fail("only project supported");
                mode = true;
            } else if (!a.rfind("--control-vector",0) || !a.rfind("--cvec",0)) return fail("unsupported option");
            else args.push_back(argv[i]);
        }
        if (path.empty()) return !(range || mode) || fail("missing FILE:SCALE");
        argc = static_cast<int>(args.size());
        args.push_back(nullptr);
        argv = args.data();
        return true;
    }
    bool load(int n, int layers, bool gpu) try {
        if (path.empty()) return true;
        if (!last) last = layers;
        if (n <= 0 || last > layers || first > last || active) return fail("invalid trunk range or session");
        width = n;
        GgufFile f(path);
        const auto* arch = f.get("general.architecture");
        if (!arch || arch->s != "controlvector") return fail("expected controlvector GGUF");
        std::vector<bool> seen(last-first+1);
        host.resize(seen.size()*size_t(n));
        const size_t bytes = size_t(n)*sizeof(float);
        for (const auto& t : f.tensors()) {
            if (t.name.rfind("direction.",0)) continue;
            int l = 0;
            if (!positive(t.name.substr(10),l)) return fail("invalid direction index");
            if (l < first || l > last) continue;
            auto row = l-first;
            if (seen[row] || t.type != 0 || t.shape.size()!=1 || t.shape[0]!=uint64_t(n) ||
                f.data_start()>f.file_size() || t.offset>f.file_size()-f.data_start() ||
                bytes>f.file_size()-f.data_start()-t.offset) return fail("bad direction tensor");
            seen[row] = true;
            float* v = host.data()+size_t(row)*n;
            std::memcpy(v, f.tensor_data(t), bytes);
            double norm = 0;
            for (int j=0; j<n; ++j) norm += double(v[j])*v[j];
            if (!(norm>0) || !std::isfinite(norm)) return fail("invalid direction norm");
            norm = std::sqrt(norm);
            for (int j=0; j<n; ++j) v[j] = float(v[j]/norm);
        }
        for (bool present : seen) if (!present) return fail("missing direction in range");
        if (gpu) {
#if defined(STRATA_USE_HIP) || defined(STRATA_PROJECT_CPU_ONLY)
            return fail("CUDA required");
#else
            size_t size = host.size()*sizeof(float);
            if (cudaMalloc(&device,size)!=cudaSuccess || cudaMemcpy(device,host.data(),size,cudaMemcpyHostToDevice)!=cudaSuccess)
                return fail("CUDA direction upload failed");
#endif
        }
        active = this;
        return true;
    } catch (const std::exception& ex) { return fail(ex.what()); }
    bool covers(int il) const { return scale != 0 && il >= first-1 && il < last; }
    size_t offset(int il) const { return size_t(il+1-first)*width; }
};
inline void cpu(int il, float* x) {
    auto* s = active;
    if (!s || !s->covers(il)) return;
    const float* v = s->host.data()+s->offset(il);
    double dot = 0;
    for (int j=0;j<s->width;++j) dot += double(x[j])*v[j];
    for (int j=0;j<s->width;++j) x[j] -= float(s->scale*dot*v[j]);
}
#ifdef __CUDACC__
static __global__ void project_rows(float* x, const float* v, int n, float scale) {
    __shared__ float sums[256];
    const int t = threadIdx.x;
    x += size_t(blockIdx.x)*n;
    float dot = 0;
    for (int j=t;j<n;j+=256) dot += x[j]*v[j];
    sums[t] = dot;
    __syncthreads();
    for (int d=128;d;d/=2) {
        if (t<d) sums[t] += sums[t+d];
        __syncthreads();
    }
    for (int j=t;j<n;j+=256) x[j] -= scale*sums[0]*v[j];
}
inline bool gpu(int il, float* x, int rows, cudaStream_t stream) {
    auto* s = active;
    if (!s || !s->covers(il)) return false;
    project_rows<<<rows,256,0,stream>>>(x,s->device+s->offset(il),s->width,s->scale);
    return true;
}
#endif
} // namespace strata::trunk_project
