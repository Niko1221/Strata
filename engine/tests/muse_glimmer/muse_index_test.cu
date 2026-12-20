// Standalone CUDA parity test against the CPU reference.
#include "muse_index.hpp"
#include "muse_index.cuh"
#include "muse_graph.cuh"
#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <random>

using namespace strata::muse_glimmer;
#define CHECK(call) do { auto e = (call); if (e != cudaSuccess) { \
    std::fprintf(stderr, "%d %s\n", __LINE__, cudaGetErrorString(e)); return 2; } } while (0)

int main(int argc, char** argv) {
    CHECK(cudaSetDevice(argc > 1 ? std::atoi(argv[1]) : 0));
    constexpr int n = 4101;
    float *q, *keys, *norms;
    uint64_t* ranks;
    uint8_t* mask;
    CHECK(cudaMalloc(&q, 640*sizeof(float)));
    CHECK(cudaMalloc(&keys, (n/4+1)*128*sizeof(float)));
    CHECK(cudaMalloc(&norms, 256*sizeof(float)));
    CHECK(cudaMalloc(&ranks, (n/4+1)*sizeof(uint64_t)));
    CHECK(cudaMalloc(&mask, n/4+1));
    std::mt19937 rng(538);
    std::uniform_real_distribution<float> dist(-1.f,1.f);
    MuseIndex ref;
    for (auto& x : ref.qnorm) x = dist(rng);
    for (auto& x : ref.knorm) x = dist(rng);
    CHECK(cudaMemcpy(norms,ref.qnorm.data(),512,cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(norms+128,ref.knorm.data(),512,cudaMemcpyHostToDevice));
    // Generate the same early keys with scalar, grouped and graph calls.
    // Poison all pages between requests to catch partial-page reuse.
    {
        constexpr int pages = 513, steps = 4 * pages, cols = 128;
        std::vector<float> input(steps * cols), expected(pages * cols), got(pages * cols);
        std::mt19937 gen(411);
        for (float& x : input) x = dist(gen);
        float* group;
        int *cursor, device;
        CHECK(cudaGetDevice(&device));
        CHECK(cudaMalloc(&cursor, sizeof(int)));
        CHECK(cudaMalloc(&group, 8 * cols * sizeof(float)));
        CHECK(cudaMemset(q, 0, 640 * sizeof(float)));
        for (int at = 0; at < steps; ++at) {
            CHECK(cudaMemcpy(q+512, input.data()+at*cols, cols*sizeof(float), cudaMemcpyHostToDevice));
            muse_index_update<<<1, 5>>>(q, keys, norms, at, 1e-6f);
        }
        CHECK(cudaMemcpy(expected.data(), keys, expected.size()*sizeof(float), cudaMemcpyDeviceToHost));
        MuseGraphs graphs;
        for (int first = 1; first <= 8; ++first) {
            CHECK(cudaMemset(keys, 0xff, pages * cols * sizeof(float)));
            for (int start = 0; start < steps - 1;) {
                const int rows = std::min(steps - 1 - start, start ? 8 : first);
                CHECK(cudaMemcpy(group, input.data()+start*cols, rows*cols*sizeof(float), cudaMemcpyHostToDevice));
                if (rows == 8) {
                    muse_graph_position<<<1, 1>>>(cursor, start);
                    if (!graphs.submit(device, 0, [&](cudaStream_t stream) {
                        muse_index_append_keys<<<3, 128, 0, stream>>>(group, keys, norms, 0, 8, 1e-6f, cursor);
                    })) return 6;
                } else {
                    muse_index_append_keys<<<(rows + 6)/4, 128>>>(group, keys, norms, start, rows, 1e-6f, nullptr);
                }
                start += rows;
            }
            // Close the partial page at the first position where QSA prunes.
            CHECK(cudaMemcpy(q+512, input.data()+(steps-1)*cols, cols*sizeof(float), cudaMemcpyHostToDevice));
            muse_index_update<<<1, 5>>>(q, keys, norms, steps-1, 1e-6f);
            CHECK(cudaMemcpy(got.data(), keys, got.size()*sizeof(float), cudaMemcpyDeviceToHost));
            if (std::memcmp(expected.data(), got.data(), got.size()*sizeof(float))) {
                std::fprintf(stderr, "QSA keys differ at initial batch %d\n", first);
                return 7;
            }
        }
        graphs.clear();
        CHECK(cudaFree(group));
        CHECK(cudaFree(cursor));
        std::printf("QSA graph keys byte-identical for widths 1-8 including position 2051\n");
    }
    MuseCone* cone;
    float* scores;
    CHECK(cudaMalloc(&cone,sizeof(MuseCone)));
    CHECK(cudaMalloc(&scores,(n/4+1)*sizeof(float)));
    int checks = 0;
    for (bool tie : {false,true}) {
        ref.reset();
        CHECK(cudaMemset(cone,0,sizeof(MuseCone)));
        for (int pos=0;pos<n;++pos) {
            float x[640];
            for (auto& v : x) v = tie ? 0.f : dist(rng);
            CHECK(cudaMemcpy(q,x,sizeof x,cudaMemcpyHostToDevice));
            muse_index_update<<<1,5>>>(q,keys,norms,pos,1e-6f);
            const int pages=(pos+1)/4;
            if (ref.select(x,pos,1e-6f) != (pages > 512)) return 3;
            if (pages <= 512 || (pos > 2056 && pos%157 && pos != n-1)) continue;
            muse_index_scores<<<(pages+127)/128,128>>>(q,keys,ranks,pages);
            muse_index_mask<<<1,256>>>(ranks,mask,pages);
            std::vector<uint8_t> got(pages+1);
            CHECK(cudaMemcpy(got.data(),mask,got.size(),cudaMemcpyDeviceToHost));
            if (got != ref.mask) { std::fprintf(stderr,"mask differs at %d\n",pos); return 1; }
            // Repeat an identical query to exercise real exclusions. The next
            // query tests recovery of skipped scores and a growing page set.
            for (int repeat=0; repeat<2; ++repeat) {
                muse_cone_prepare<<<1,1>>>(cone,q,keys,pages);
                muse_index_scores<<<(pages+127)/128,128>>>(q,keys,ranks,pages,cone,scores);
                muse_index_mask<<<1,256>>>(ranks,mask,pages,cone);
                CHECK(cudaMemcpy(got.data(),mask,got.size(),cudaMemcpyDeviceToHost));
                if (got != ref.mask) return 4;
            }
            ++checks;
        }
        MuseCone state;
        CHECK(cudaMemcpy(&state,cone,sizeof(state),cudaMemcpyDeviceToHost));
        std::printf("cone skipped %u scores\n",state.skipped);
        if (tie != (state.skipped==0)) return 5;
    }
    std::printf("%d masks matched including ties, open pages and reset\n",checks);
    return 0;
}
