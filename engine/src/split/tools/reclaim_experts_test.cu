#include <cuda_runtime.h>
#include "cuda/reclaim_experts.cuh"
#include <cstdio>

namespace {
struct Tables {
    int owner[3], slot[4], hand, count;
    unsigned char ref[3];
    char weights[16];
    const char* gu[4];
    const char* dn[4];
    const char* host_gu[4];
    const char* host_dn[4];
    char* extra[2];
};

bool run(int card) {
    Tables* t = nullptr;
    if (cudaSetDevice(card) != cudaSuccess || cudaMallocManaged(&t, sizeof(Tables)) != cudaSuccess) return false;
    fnx::ExpertCache ec{};
    ec.n_slots = 1;
    ec.owner = t->owner;
    ec.slot_of = t->slot;
    ec.hand = &t->hand;
    ec.extra_count = &t->count;
    ec.ref = t->ref;
    ec.ep_gu = t->gu;
    ec.ep_dn = t->dn;
    ec.host_gu = t->host_gu;
    ec.host_dn = t->host_dn;
    ec.extra_slots = t->extra;
    bool ok = true;
    // Repeat on the same tables. Each borrowed slot is occupied once and empty once.
    for (int occupied = 1; occupied <= 2 && ok; ++occupied) {
        t->owner[0] = 0;
        t->slot[0] = 0;
        t->slot[1] = occupied;
        t->slot[2] = 5;  // fixed hot expert
        t->slot[3] = -1;
        t->ref[0] = 1;
        t->hand = occupied;
        t->count = 2;
        for (int i = 0; i < 4; ++i) {
            t->gu[i] = t->weights + i;
            t->dn[i] = t->weights + 4 + i;
            t->host_gu[i] = t->weights + 8 + i;
            t->host_dn[i] = t->weights + 12 + i;
        }
        for (int s = 1; s <= 2; ++s) {
            t->owner[s] = s == occupied ? 1 : -1;
            t->ref[s] = 1;
            t->extra[s - 1] = t->weights;
        }
        fnx::reclaim_expert_slots<<<1, 32>>>(ec, 2);
        ok = cudaDeviceSynchronize() == cudaSuccess && t->count == 0 && t->hand == 0 &&
             t->owner[0] == 0 && t->ref[0] == 1 && t->slot[0] == 0 && t->slot[2] == 5 && t->slot[3] == -1 &&
             t->slot[1] == -1 && t->gu[1] == t->host_gu[1] && t->dn[1] == t->host_dn[1];
        for (int s = 1; s <= 2 && ok; ++s) ok = t->owner[s] == -1 && !t->ref[s] && !t->extra[s - 1];
        for (int i : {0, 2, 3}) ok = ok && t->gu[i] == t->weights + i && t->dn[i] == t->weights + 4 + i;
    }
    return cudaFree(t) == cudaSuccess && ok;
}
}  // namespace

int main() {
    int n = 0;
    const auto err = cudaGetDeviceCount(&n);
    if (err == cudaErrorNoDevice || err == cudaErrorInsufficientDriver || (err == cudaSuccess && !n)) return 77;
    if (err != cudaSuccess) return 1;
    for (int c = 0; c < n; ++c) {
        if (!run(c)) {
            std::fprintf(stderr, "expert slot reclamation failed on card %d\n", c);
            return 1;
        }
    }
    return 0;
}
