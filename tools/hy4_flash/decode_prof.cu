// One launch family of the own decode matvec for profiling (Nsight Compute) and sanitizer runs.
// usage: decode_prof TYPE K N_OUT NCOLS [MODE] [REPS]
//   TYPE: 8 | 12 | 14 (GGUF ids);  MODE: mmvq (default) | window | wpair | grouped | gpair | multi
//   window / wpair / grouped / gpair use 16 experts (n_group = 16 * NCOLS entries, runs of NCOLS), multi uses 8 groups.
#include "strata/hy4flash_gguf/own_decode.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace own = strata::hy4_flash::own;

static void ck(cudaError_t e) { if (e != cudaSuccess) { std::fprintf(stderr, "CUDA: %s\n", cudaGetErrorString(e)); std::exit(1); } }

int main(int argc, char** argv) {
    if (argc < 5) { std::fprintf(stderr, "usage: decode_prof TYPE K N_OUT NCOLS [MODE] [REPS]\n"); return 2; }
    const int type = std::atoi(argv[1]), K = std::atoi(argv[2]), n_out = std::atoi(argv[3]), ncols = std::atoi(argv[4]);
    const std::string mode = argc > 5 ? argv[5] : "mmvq";
    const int reps = argc > 6 ? std::atoi(argv[6]) : 3;
    cudaStream_t s;
    ck(cudaStreamCreate(&s));
    const int slots = 64;
    const bool grouped = mode != "mmvq";
    const size_t stride = own::mmvq_weight_bytes(type, K, n_out);
    const size_t wb = grouped ? stride * slots : stride;
    void *w, *w2, *img, *x, *y, *y2, *idx;
    ck(cudaMalloc(&w, wb)); ck(cudaMalloc(&w2, wb));
    std::mt19937 r(5);
    {
        std::vector<uint8_t> h(std::min<size_t>(wb, 1 << 24));
        for (auto& b : h) b = (uint8_t) r();
        const int blk = type == 8 ? 34 : type == 12 ? 144 : 210;
        for (size_t i = 0; i + blk <= h.size(); i += blk) {
            const uint16_t d = 0x1800;
            if (type == 14) std::memcpy(&h[i + 208], &d, 2); else { std::memcpy(&h[i], &d, 2); if (type == 12) std::memcpy(&h[i + 2], &d, 2); }
        }
        for (size_t off = 0; off < wb; off += h.size()) {
            const size_t c = std::min(h.size(), wb - off);
            ck(cudaMemcpy((char*) w + off, h.data(), c, cudaMemcpyHostToDevice));
            ck(cudaMemcpy((char*) w2 + off, h.data(), c, cudaMemcpyHostToDevice));
        }
    }
    const int entries = grouped ? (mode == "multi" ? 8 : 16 * ncols) : 1;
    const int cols_in_img = mode == "multi" ? 8 * ncols : (grouped ? entries : ncols);
    ck(cudaMalloc(&x, (size_t) K * cols_in_img * 4));
    ck(cudaMalloc(&img, own::act_size(K, cols_in_img)));
    ck(cudaMalloc(&y, (size_t) n_out * cols_in_img * 4));
    ck(cudaMalloc(&y2, (size_t) n_out * cols_in_img * 4));
    ck(cudaMalloc(&idx, entries * 4));
    {
        std::vector<float> hx((size_t) K * cols_in_img);
        std::normal_distribution<float> nd;
        for (auto& v : hx) v = nd(r);
        ck(cudaMemcpy(x, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice));
        std::vector<int32_t> ids(entries);
        std::vector<int> pick(slots);
        for (int i = 0; i < slots; ++i) pick[i] = i;
        std::shuffle(pick.begin(), pick.end(), r);
        std::vector<int> e16(pick.begin(), pick.begin() + 16);
        std::sort(e16.begin(), e16.end());
        for (int e = 0; e < entries; ++e) ids[e] = mode == "multi" ? e : e16[e / ncols];
        ck(cudaMemcpy(idx, ids.data(), entries * 4, cudaMemcpyHostToDevice));
    }
    own::quantize_act((float*) x, img, K, cols_in_img, s);
    const size_t col = own::act_size(K, 1);
    for (int i = 0; i < reps; ++i) {
        if (mode == "mmvq") own::mmvq(type, w, img, (float*) y, K, n_out, ncols, s);
        else if (mode == "window") own::mmvq_window(type, w, stride, img, col, (float*) y, K, n_out, entries, s, (int32_t*) idx);
        else if (mode == "wpair") own::mmvq_window_pair(type, w, stride, w2, stride, img, col, (float*) y, (float*) y2, K, n_out, entries, (int32_t*) idx, ncols, s);
        else if (mode == "grouped") own::mmvq_grouped_context(type, w, stride, img, col, (float*) y, K, n_out, entries, s, (int32_t*) idx, 1);
        else if (mode == "gpair") own::mmvq_grouped_pair(type, w, stride, w2, stride, img, col, (float*) y, (float*) y2, K, n_out, entries, s, (int32_t*) idx, 1);
        else if (mode == "multi") own::mmvq_grouped_multi(type, w, stride, img, col * ncols, (float*) y, K, n_out, 8, ncols, s, (int32_t*) idx);
        else { std::fprintf(stderr, "unknown mode\n"); return 2; }
    }
    ck(cudaStreamSynchronize(s));
    ck(cudaGetLastError());
    std::printf("decode_prof %s type %d K %d n_out %d ncols %d done\n", mode.c_str(), type, K, n_out, ncols);
    return 0;
}
