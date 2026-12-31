#pragma once

#include <cuda_runtime_api.h>
#include <algorithm>
#include <array>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace strata::core::live {

inline void check(cudaError_t rc) {
    if (rc != cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc));
}

// The Policy's expert ceiling. A model with more experts needs the arrays parameterized (nemotron reads
// n_expert from the GGUF's nemotron_h_moe.expert_count - the wiring step checks it; plan 2026-12-20 risk (b)).
constexpr int kLiveMaxExperts = 512;

// One host dispatch thread owns both maps. In split-fast the router D2H
// barrier retires all earlier reads before an old slot can become scratch.
struct Policy {
    std::array<unsigned,kLiveMaxExperts> prompt{}, heat{};
    std::array<uint64_t,kLiveMaxExperts> last{};
    uint64_t rows = 0;
    int spare = -1, pending = -1;

    void observe(const int* ids, int n, int tokens, bool prefill) {
        if (prefill) {
            for (int i=0; i<n; ++i) ++prompt[ids[i]];
            return;
        }
        if (rows/128 != (rows+tokens)/128)
            for (auto& h : heat) h >>= 1;
        rows += tokens;
        for (int i=0; i<n; ++i) {
            ++heat[ids[i]];
            last[ids[i]] = rows;
        }
    }

    // Retain some decode history when a new, possibly repetitive prompt
    // arrives. Ties preserve the calibrated order (evict the tail first).
    unsigned warm_score(int e) const { return prompt[e] + 2*heat[e]; }
    void rank(std::vector<int>& cold, std::vector<int>& victims) const {
        victims.erase(std::remove(victims.begin(),victims.end(),-1),victims.end());
        std::reverse(victims.begin(),victims.end());
        std::stable_sort(cold.begin(),cold.end(),[&](int a,int b){return warm_score(a)>warm_score(b);});
        std::stable_sort(victims.begin(),victims.end(),[&](int a,int b){return warm_score(a)<warm_score(b);});
    }

    int choose(const int* misses, int count) const {
        if (!count || pending>=0) return -1;
        int best = misses[0];
        for (int i=1;i<count;i++) if (heat[misses[i]]>heat[best]) best=misses[i];
        return heat[best]>=2 ? best : -1;
    }

    int victim(const std::vector<int>& slots, int cand) const {
        int old=-1;
        for (auto it=slots.rbegin();it!=slots.rend();++it) {
            int e=*it;
            if (e<0 || last[e]==rows) continue;
            if (old<0 || heat[e]<heat[old] || (heat[e]==heat[old] && last[e]<last[old]))
                old=e;
        }
        return old>=0 && heat[cand]>heat[old] ? old : -1;
    }

    void submit(int e, void* dst, const void* src, size_t bytes, cudaStream_t copy, cudaEvent_t ready) {
        check(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, copy));
        check(cudaEventRecord(ready,copy));
        pending=e;
    }

    // Not ready means keep using the previous mapping, including CPU misses.
    // A staged prefill can have admitted the candidate in the meantime.
    bool poll(cudaEvent_t ready, std::vector<int>& map, std::vector<int>& slots) {
        if (pending<0) return false;
        auto status=cudaEventQuery(ready);
        if (status==cudaErrorNotReady) return false;
        check(status);
        int e=pending;
        pending=-1;
        if (map[e]>=0) return false;
        int old=victim(slots,e);
        if (old<0) return false;
        int next=map[old];
        slots[next]=-1;
        map[old]=-1;
        slots[spare]=e;
        map[e]=spare;
        spare=next;
        return true;
    }
};

// Called on the compute stream after resident and slab reads and before
// recording slab reuse. No transfer from the host or post-PP warm pass.
inline void warm(void* dst, const void* src, size_t bytes, cudaStream_t compute,
                 int old, int e, std::vector<int>& map, std::vector<int>& slots) {
    check(cudaMemcpyAsync(dst,src,bytes,cudaMemcpyDeviceToDevice,compute));
    slots[map[old]]=e;
    map[e]=map[old];
    map[old]=-1;
}

// Spread copy opportunities over the entire model instead of always filling
// the budget with early layers. Empty opportunities carry forward this step.
struct Round {
    int limit=0, left=0, visit=0, offset=0;
    void begin(int budget) {
        limit=left=budget;
        visit=0;
        offset=(offset+1)%28;
    }
    bool eligible() {
        int i=visit++;
        return left>0 && i*limit + offset >= (limit-left+1)*28 - limit;
    }
};

} // namespace strata::core::live