// Synthetic tests of the production CUDA calls. No model or serving process.
// Run twice per device, once each with STRATA_HP_RESIDUAL=0 and =1.
#include "strata/kernels/hp_control.hpp"
#include "strata/kernels/kv_stream.hpp"
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <set>
#include <vector>

namespace k = strata::kernels;
using Byte = unsigned char;
constexpr int bytes = 4224;  // 2 heads x 4 cells x 2 arrays x (256 codes + 8 scale bytes)
constexpr int lengths[] = {2048, 2048, 64, 64};
constexpr Byte untouched = 255, appended = 254;

static void need(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "control_cuda: %s\n", what);
        std::exit(1);
    }
}
static void ck(cudaError_t status) { need(status == cudaSuccess, cudaGetErrorString(status)); }

template<class T> struct Device {
    T* p = nullptr;
    explicit Device(int n) { ck(cudaMalloc(&p, n * sizeof(T))); }
    Device(const Device&) = delete;
    ~Device() { cudaFree(p); }
    void put(const std::vector<T>& v) { ck(cudaMemcpy(p, v.data(), v.size()*sizeof(T), cudaMemcpyHostToDevice)); }
    std::vector<T> get(int n) const {
        std::vector<T> v(n);
        ck(cudaMemcpy(v.data(), p, n*sizeof(T), cudaMemcpyDeviceToHost));
        return v;
    }
};

template<class Pools> static void bind_pools(Pools& p, Byte* base, int pages) {
    p.k_q = reinterpret_cast<int8_t*>(base);
    p.v_q = reinterpret_cast<int8_t*>(base + 2048*pages);
    p.k_scale = reinterpret_cast<uint16_t*>(base + 4096*pages);
    p.v_scale = reinterpret_cast<uint16_t*>(base + 4160*pages);
}

struct Host {
    Byte* data = nullptr;
    k::KvHostPools gpu{};
    explicit Host(int pages) {
        ck(cudaHostAlloc(reinterpret_cast<void**>(&data), pages*bytes, cudaHostAllocMapped));
        for (int i=0; i<pages*bytes; ++i) data[i] = Byte((i*31 + i/256) % 241);
        void* mapped = nullptr;
        ck(cudaHostGetDevicePointer(&mapped, data, 0));
        bind_pools(gpu, static_cast<Byte*>(mapped), pages);
    }
    ~Host() { cudaFreeHost(data); }
};

// A cell belongs to each head separately: [page][head][cell][component].
// Neither a complete boundary page nor one contiguous prefix is the oracle.
static int changed(const std::vector<Byte>& prev, const std::vector<Byte>& now,
                   const std::vector<Byte>& expected, const char* phase) {
    int n = 0;
    for (size_t i=0; i<now.size(); ++i) {
        if (now[i] != expected[i]) {
            std::fprintf(stderr, "%s byte %zu got %u expected %u\n", phase, i,
                         unsigned(now[i]), unsigned(expected[i]));
            std::exit(1);
        }
        n += prev[i] != now[i];
    }
    return n;
}

struct StageCounts { int boundary = 0, selected = 0; };

static StageCounts stage(const k::QsaShapes& s) {
    constexpr int pages=10, old=8, cap=8, rows=5;
    Host host(pages);
    Device<Byte> device(pages*bytes);
    Device<int32_t> table(pages), ids(rows*cap), steps(rows*k::kStepCount), marks(old+1);
    std::vector<int32_t> identity(pages);
    std::iota(identity.begin(), identity.end(), 0);
    table.put(identity);
    k::QsaAttnPools pool{};
    bind_pools(pool, device.p, pages);
    pool.page_table = table.p;
    StageCounts result;
    for (int tail=0; tail<4; ++tail) {
        const int prefix = 4*old + tail;
        // 20 is a valid old ID in padding only. Page 5 must stay untouched.
        const std::vector<std::vector<int>> query = {
            {0,1,4,4,7,prefix}, {4,5,11,31,prefix+1}, {0,0,9,11,prefix+2},
            {3,5,30,prefix+3}, {1,2,4,prefix+4}
        };
        std::vector<int32_t> id(rows*cap,20), step(rows*k::kStepCount);
        for (int q=0; q<rows; ++q) {
            std::copy(query[q].begin(), query[q].end(), id.begin()+q*cap);
            int32_t* row = step.data() + q*k::kStepCount;
            row[k::kStepPos] = prefix+q;
            row[k::kStepNKv] = prefix+q+1;
            row[k::kStepNBid] = (prefix+q+1)/4;
            row[k::kStepWidth] = int(query[q].size());
        }
        ids.put(id);
        steps.put(step);
        marks.put(std::vector<int32_t>(old+1, 7));
        const std::vector<int32_t> union_marks{1,1,1,0,0,0,0,1,7};  // final guard
        std::vector<Byte> initial(pages*bytes, untouched), expected = initial;
        int base = 0;
        for (int len : lengths) {
            const int unit = len/8;
            for (int h=0; h<2; ++h) for (int cell=0; cell<4; ++cell) {
                const int offset = base + old*len + (4*h+cell)*unit;
                if (cell < tail) std::copy_n(host.data+offset, unit, expected.data()+offset);
                else {
                    std::fill_n(initial.data()+offset, unit, appended);
                    std::fill_n(expected.data()+offset, unit, appended);
                }
            }
            std::fill_n(initial.data()+base+(old+1)*len, len, appended);
            std::fill_n(expected.data()+base+(old+1)*len, len, appended);
            base += pages*len;
        }
        device.put(initial);
        k::hp_stage_boundary(pool, host.gpu, k::kKvInt8, prefix, s, nullptr);
        const auto boundary = device.get(pages*bytes);
        const int copied = changed(initial, boundary, expected, "boundary");
        need(copied == tail*1056, "boundary payload");
        result.boundary += copied;

        k::hp_stage_selected(pool, host.gpu, k::kKvInt8, prefix, s, ids.p, steps.p,
                             rows, cap, reinterpret_cast<float*>(marks.p), old, nullptr);
        need(marks.get(old+1) == union_marks, "selected union or guard");
        base = 0;
        for (int len : lengths) {
            for (int b : {0,1,2,7}) {
                const int offset = base + b*len;
                std::copy_n(host.data+offset, len, expected.data()+offset);
            }
            base += pages*len;
        }
        const int selected = changed(boundary, device.get(pages*bytes), expected, "selected");
        need(selected == 4*bytes, "selected payload");
        result.selected += selected;
    }
    return result;
}

// First two calls overlap. The third fills all 1024 slots, forcing eviction
// of exactly three old pages and protecting the sole current hit (page 3).
static int resolve(const k::QsaShapes& s) {
    constexpr int blocks=1032, slots=1024;
    Host host(blocks);
    Device<Byte> device(slots*bytes);
    ck(cudaMemset(device.p, untouched, slots*bytes));
    Device<int32_t> page(blocks), owner(slots), stamp(slots), ref(slots), ctl(k::kKvCtlInts),
                    misses(slots), targets(slots), ids(slots), step(k::kStepCount);
    k::KvStreamMap map{page.p,owner.p,stamp.p,ref.p,ctl.p,misses.p,targets.p,blocks,slots};
    k::QsaAttnPools pool{};
    bind_pools(pool, device.p, slots);
    pool.page_table = page.p;
    k::kv_stream_reset(map, nullptr);
    int total = 0;
    for (int pass=0; pass<3; ++pass) {
        std::vector<int32_t> id;
        std::set<int32_t> want;
        if (pass == 0) { id = {0,1,4,8}; want = {0,1,2}; }
        if (pass == 1) { id = {4,5,8,12,15}; want = {3}; }
        if (pass == 2) {
            for (int b=3; b<slots+3; ++b) id.push_back(4*b);
            for (int b=4; b<slots+3; ++b) want.insert(b);
        }
        ids.put(id);
        step.put({4*blocks-1,4*blocks,blocks,int(id.size())});
        k::kv_stream_resolve(map, pool, host.gpu, k::kKvInt8, ids.p, step.p, 1, slots, s, nullptr);
        ck(cudaDeviceSynchronize());
        total += int(want.size());
        const auto counters = k::kv_stream_counters(map);
        need(!counters.overflow && counters.calls == uint64_t(pass+1) &&
             counters.misses == uint64_t(total), "resolver counters");
        const auto actual = misses.get(int(want.size()));
        need(std::set<int32_t>(actual.begin(),actual.end()) == want, "miss IDs");
        const auto tab = page.get(blocks), inv = owner.get(slots);
        for (int b=0; b<blocks; ++b) {
            const bool resident = pass == 2 ? (b>=3 && b<slots+3) : b<pass+3;
            need(resident ? (tab[b]>=0 && tab[b]<slots && inv[tab[b]]==b) : tab[b]==-1,
                 "wrong page owner or eviction");
        }
        const auto copied = device.get(slots*bytes);
        int src=0, dst=0;
        for (int len : lengths) {
            for (int j=0; j<slots; ++j) {
                const int b = inv[j];
                const Byte* out = copied.data()+dst+j*len;
                if (b == -1) need(std::all_of(out,out+len,[](Byte v){return v==untouched;}), "unused slot");
                else need(b>=0 && b<blocks && tab[b]==j &&
                          std::memcmp(out,host.data+src+b*len,len)==0, "slot data");
            }
            src += blocks*len;
            dst += slots*len;
        }
    }
    return total;
}

constexpr int dim=2048, tokens=5, elements=4*dim*tokens;
static int residual(bool enabled) {
    // Small integers keep the exact matrix product and its /1024 representable.
    std::vector<float> in(elements), expected(elements);
    for (int i=0; i<elements; ++i) in[i] = float((i*37 + i/211)%1021 - 510);
    for (int t=0; t<tokens; ++t) for (int i=0; i<dim; ++i) {
        for (int j=0; j<4; ++j) {
            int sum = 0;
            for (int h=0; h<4; ++h)
                sum += (h==j ? 1021 : 1) * int(in[(4*t+h)*dim+i]);
            const int at = (4*t+j)*dim+i;
            expected[at] = enabled ? float(sum)/1024.f : in[at];
        }
    }
    Device<float> d(elements);
    d.put(in);
    k::hp_residual_mix(d.p,dim,4,tokens,nullptr);
    const auto out=d.get(elements);
    need(std::memcmp(out.data(),expected.data(),elements*sizeof(float))==0, "residual bits");
    int n=0;
    for (int i=0; i<elements; ++i) n += in[i]!=out[i];
    need((n>0)==enabled, "residual switch ineffective");
    return n;
}

int main(int argc, char** argv) {
    const char* arg = argc==2 ? argv[1] :
        (argc==3 && std::strcmp(argv[1],"--device")==0 ? argv[2] : nullptr);
    need(arg && *arg && std::strspn(arg,"0123456789")==std::strlen(arg), "expected --device N");
    const long index=std::strtol(arg,nullptr,10);
    const char* env=std::getenv("STRATA_HP_RESIDUAL");
    need(env && (!std::strcmp(env,"0") || !std::strcmp(env,"1")), "set STRATA_HP_RESIDUAL to 0 or 1");
    const bool enabled = *env=='1';
    need(enabled==k::hp_residual_enabled(), "residual setting");
    int count=0;
    ck(cudaGetDeviceCount(&count));
    need(index>=0 && index<count, "device index");
    ck(cudaSetDevice(int(index)));
    cudaDeviceProp prop{};
    ck(cudaGetDeviceProperties(&prop,int(index)));
    const auto s = k::qsa_real_shapes();
    need(s.page_size==4 && s.n_head_kv==2 && s.head_dim==256 &&
         k::kv_block_bytes(s,k::kKvInt8)==bytes, "INT8 page geometry");
    const auto transfer=stage(s);
    const int misses=resolve(s);
    const int changes=residual(enabled);
    ck(cudaDeviceSynchronize());
    std::printf("{\"status\":\"PASS\",\"scope\":\"synthetic_direct_cuda\",\"device\":%ld,"
                "\"cc\":\"%d.%d\",\"int8_page_bytes\":4224,\"prefix_remainders\":[0,1,2,3],"
                "\"rows_per_case\":5,\"selected_pages_per_case\":4,"
                "\"boundary_changed_bytes\":%d,\"boundary_expected_bytes\":6336,"
                "\"selected_changed_bytes\":%d,\"selected_expected_bytes\":67584,"
                "\"resolver_calls\":3,\"resolver_misses\":%d,\"resolver_evictions\":3,"
                "\"residual_enabled\":%s,\"residual_elements\":%d,\"residual_changed\":%d,"
                "\"residual_bit_mismatches\":0}\n",index,prop.major,prop.minor,
                transfer.boundary,transfer.selected,misses,enabled ? "true" : "false",elements,changes);
}
