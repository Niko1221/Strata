// Compare grouped append with serial slot appends, including mapped host KV and missing pages.
#include "strata/kernels/kv_q8.hpp"
#include "strata/kernels/native_qsa_indexer.hpp"
#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace k = strata::kernels;
static void ck(cudaError_t e) { if (e != cudaSuccess) { std::fprintf(stderr, "%s\n", cudaGetErrorString(e)); std::exit(2); } }
template<class T> T* managed(size_t n) { T* p; ck(cudaMallocManaged(&p, n * sizeof(T))); std::memset(p, 0, n * sizeof(T)); return p; }
template<class T> struct Mapped {
    T *host, *dev;
    explicit Mapped(size_t n) { ck(cudaHostAlloc(&host, n * sizeof(T), cudaHostAllocMapped)); ck(cudaHostGetDevicePointer(&dev, host, 0)); std::memset(host, 0, n * sizeof(T)); }
};
struct Slot {
    int8_t *kq, *vq;
    uint16_t *ks, *vs;
    int32_t* table;
    k::QsaIndexerBuffers idx;
    Mapped<int8_t> hk, hv;
    Mapped<uint16_t> hks, hvs;
    Slot(size_t qn, size_t sn) : hk(qn), hv(qn), hks(sn), hvs(sn) {
        kq = managed<int8_t>(qn); vq = managed<int8_t>(qn); ks = managed<uint16_t>(sn); vs = managed<uint16_t>(sn);
        table = managed<int32_t>(4); table[0] = 2; table[1] = -1; table[2] = 0; table[3] = 3;
        idx = {managed<float>(3 * 128), managed<float>(128), managed<float>(5 * 128), managed<int32_t>(1)};
    }
    k::KvHostPools host() const { k::KvHostPools p; p.k_q = hk.dev; p.v_q = hv.dev; p.k_scale = hks.dev; p.v_scale = hvs.dev; return p; }
};
static bool same(const void* a, const void* b, size_t n) { return std::memcmp(a, b, n) == 0; }
static bool compare(const Slot& a, const Slot& b, size_t qn, size_t sn, bool mirror) {
    return same(a.kq,b.kq,qn) && same(a.vq,b.vq,qn) && same(a.ks,b.ks,sn*2) && same(a.vs,b.vs,sn*2) &&
        (!mirror || (same(a.hk.host,b.hk.host,qn) && same(a.hv.host,b.hv.host,qn) &&
                     same(a.hks.host,b.hks.host,sn*2) && same(a.hvs.host,b.hvs.host,sn*2))) &&
        same(a.idx.tail,b.idx.tail,3*128*4) && same(a.idx.dead,b.idx.dead,128*4) &&
        same(a.idx.pooled,b.idx.pooled,5*128*4) && same(a.idx.block_pos,b.idx.block_pos,4);
}
int main() {
    const k::QsaShapes s = k::qsa_real_shapes();
    const int width = int(s.n_head_kv * s.head_dim), ngroups = int(s.head_dim / k::KV_Q8_GROUP);
    const size_t qn = 16 * s.n_head_kv * s.head_dim, sn = 16 * s.n_head_kv * ngroups;
    cudaStream_t stream; ck(cudaStreamCreate(&stream));
    for (int scenario = 0; scenario < 2; ++scenario) {
        const int mixed[] = {4, 3, 5, 1, 3};
        const int count = scenario == 0 ? 16 : 5;
        Slot* ref[16]; Slot* got[16];
        for (int i = 0; i < count; ++i) { ref[i] = new Slot(qn, sn); got[i] = new Slot(qn, sn); }
        float* kc = managed<float>(16 * width); float* vc = managed<float>(16 * width);
        float* raw = managed<float>(16 * 128); float* gamma = managed<float>(128);
        int32_t* step = managed<int32_t>(16 * k::kStepCount);
        for (int i = 0; i < 128; ++i) gamma[i] = 0.8f + i * 0.001f;
        for (int round = 0; round < 3; ++round) {
            for (int row = 0; row < 16; ++row) {
                for (int x = 0; x < width; ++x) { kc[row*width+x] = std::sin(float(row*width+x+round)*0.017f); vc[row*width+x] = std::cos(float(row*width+x+round)*0.019f); }
                for (int x = 0; x < 128; ++x) raw[row*128+x] = std::sin(float(row*128+x+round)*0.023f);
            }
            int row0 = 0;
            for (int i = 0; i < count; ++i) {
                const int n = scenario == 0 ? 1 : mixed[i];
                for (int j = 0; j < n; ++j) step[(row0+j)*k::kStepCount+k::kStepPos] = round*n+j;
                row0 += n;
            }
            k::KvAppendQ8Groups kg{}; k::QsaIndexerAppendGroups ig{};
            int first = 0;
            for (int i = 0; i < count; ++i) {
                const int n = scenario == 0 ? 1 : mixed[i];
                const bool mirror = (i % 2) != 0;
                auto rh = ref[i]->host();
                for (int j = 0; j < n; ++j) {
                    const int row = first + j;
                    k::kv_append_q8_step(ref[i]->kq, ref[i]->vq, ref[i]->ks, ref[i]->vs, ref[i]->table,
                        step + row*k::kStepCount, kc+row*width, vc+row*width, s, stream, mirror ? &rh : nullptr);
                    k::native_qsa_indexer_append(raw+row*128, step+row*k::kStepCount, 0, gamma, 1e-6f,
                                                  ref[i]->idx, s, 16, k::RopeScaling{}, stream);
                }
                auto& g = kg.group[kg.ng++];
                g.k_q=got[i]->kq; g.v_q=got[i]->vq; g.k_scale=got[i]->ks; g.v_scale=got[i]->vs; g.page_table=got[i]->table;
                g.host=mirror ? got[i]->host() : k::KvHostPools{}; g.first=first; g.ntok=n;
                auto& x = ig.group[ig.ng++]; x.buffers=got[i]->idx; x.max_cells=16; x.first=first; x.ntok=n;
                first += n;
            }
            cudaGraph_t graph = nullptr; cudaGraphExec_t exec = nullptr;
            if (round == 2) { ck(cudaStreamSynchronize(stream)); ck(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal)); }
            k::kv_append_q8_groups(kg, step, k::kStepCount, kc, vc, width, 16, s, stream);
            k::native_qsa_indexer_append_groups(raw, step, k::kStepCount, gamma, 1e-6f, ig, s, k::RopeScaling{}, stream);
            if (round == 2) {
                ck(cudaStreamEndCapture(stream, &graph));
                ck(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
                ck(cudaGraphLaunch(exec, stream));
            }
            ck(cudaStreamSynchronize(stream));
            if (exec) ck(cudaGraphExecDestroy(exec));
            if (graph) ck(cudaGraphDestroy(graph));
            for (int i = 0; i < count; ++i) if (!compare(*ref[i], *got[i], qn, sn, (i % 2) != 0)) {
                std::fprintf(stderr, "mismatch scenario=%d round=%d slot=%d\n", scenario, round, i); return 1;
            }
        }
    }
    std::puts("qsa_append_groups_parity OK");
}
