// nc_vmm_probe: does this HIP runtime (Windows / Linux) support the virtual memory management API (hipMemAddressReserve, hipMemCreate, hipMemMap...)?
// That is what an elastic KV pool (grow / shrink in 2 MiB granules) needs. Second part: do kernels and copies behave on mapped memory exactly as on hipMalloc memory?
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdint>
#include <vector>

__global__ void k_fill(uint32_t* p, size_t n, uint32_t seed) {
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) p[i] = (uint32_t)(i * 2654435761u) ^ seed;
}
__global__ void k_sum(const uint32_t* p, size_t n, unsigned long long* out) {
    unsigned long long s = 0;
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) s += p[i];
    atomicAdd(out, s);
}

static unsigned long long sum_dev(const uint32_t* p, size_t n) {
    unsigned long long* d = nullptr;
    hipMalloc(&d, 8);
    hipMemset(d, 0, 8);
    k_sum<<<256, 256>>>(p, n, d);
    unsigned long long h = 0;
    hipMemcpy(&h, d, 8, hipMemcpyDeviceToHost);
    hipFree(d);
    return h;
}

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    int dev = 0;
    hipSetDevice(dev);
    int vmm = -1;
    hipError_t e = hipDeviceGetAttribute(&vmm, hipDeviceAttributeVirtualMemoryManagementSupported, dev);
    std::printf("hipDeviceAttributeVirtualMemoryManagementSupported: %d (err %d %s)\n", vmm, (int)e, hipGetErrorString(e));
    hipMemAllocationProp prop = {};
    prop.type = hipMemAllocationTypePinned;
    prop.location.type = hipMemLocationTypeDevice;
    prop.location.id = dev;
    size_t gran = 0;
    e = hipMemGetAllocationGranularity(&gran, &prop, hipMemAllocationGranularityMinimum);
    std::printf("granularity: %zu bytes (err %d %s)\n", gran, (int)e, hipGetErrorString(e));
    if (e != hipSuccess || gran == 0) return 1;
    const size_t chunk = 2u << 20, nchunks = 8, total = chunk * nchunks;
    void* base = nullptr;
    e = hipMemAddressReserve(&base, total, 0, nullptr, 0);
    std::printf("reserve %zu bytes: err %d %s base %p\n", total, (int)e, hipGetErrorString(e), base);
    if (e != hipSuccess) return 2;
    std::vector<hipMemGenericAllocationHandle_t> hs(nchunks);
    for (size_t i = 0; i < nchunks; ++i) {
        e = hipMemCreate(&hs[i], chunk, &prop, 0);
        if (e == hipSuccess) e = hipMemMap((char*)base + i * chunk, chunk, 0, hs[i], 0);
        hipMemAccessDesc acc = {};
        acc.location = prop.location;
        acc.flags = hipMemAccessFlagsProtReadWrite;
        if (e == hipSuccess) e = hipMemSetAccess((char*)base + i * chunk, chunk, &acc, 1);
        if (e != hipSuccess) { std::printf("chunk %zu: err %d %s\n", i, (int)e, hipGetErrorString(e)); return 3; }
    }
    std::printf("mapped %zu chunks\n", nchunks);
    const size_t n = total / 4;
    uint32_t* v = (uint32_t*)base;
    uint32_t* m = nullptr;
    hipMalloc(&m, total);
    k_fill<<<512, 256>>>(v, n, 7u);
    k_fill<<<512, 256>>>(m, n, 7u);
    hipDeviceSynchronize();
    const unsigned long long sv = sum_dev(v, n), sm = sum_dev(m, n);
    std::printf("kernel fill+sum: vmm %llu, hipMalloc %llu -> %s\n", sv, sm, sv == sm ? "EQUAL" : "DIFFERENT");
    // host round trip
    std::vector<uint32_t> hv(n), hm(n);
    hipMemcpy(hv.data(), v, total, hipMemcpyDeviceToHost);
    hipMemcpy(hm.data(), m, total, hipMemcpyDeviceToHost);
    size_t bad = 0;
    for (size_t i = 0; i < n; ++i) bad += hv[i] != hm[i];
    std::printf("host readback differences: %zu\n", bad);
    // D2D memcpy into the mapped range from the plain buffer, then compare
    hipMemset(v, 0, total);
    hipMemcpy(v, m, total, hipMemcpyDeviceToDevice);
    std::printf("D2D copy into vmm then sum: %s\n", sum_dev(v, n) == sm ? "EQUAL" : "DIFFERENT");
    // on a non-blocking stream, as the engine does
    hipStream_t st;
    hipStreamCreateWithFlags(&st, hipStreamNonBlocking);
    k_fill<<<512, 256, 0, st>>>(v, n, 99u);
    k_fill<<<512, 256, 0, st>>>(m, n, 99u);
    hipStreamSynchronize(st);
    std::printf("non-blocking stream fill: %s\n", sum_dev(v, n) == sum_dev(m, n) ? "EQUAL" : "DIFFERENT");
    // unmap + remap one chunk: contents and a new fill
    hipMemUnmap((char*)base + 3 * chunk, chunk);
    hipMemRelease(hs[3]);
    e = hipMemCreate(&hs[3], chunk, &prop, 0);
    if (e == hipSuccess) e = hipMemMap((char*)base + 3 * chunk, chunk, 0, hs[3], 0);
    hipMemAccessDesc acc = {};
    acc.location = prop.location;
    acc.flags = hipMemAccessFlagsProtReadWrite;
    if (e == hipSuccess) e = hipMemSetAccess((char*)base + 3 * chunk, chunk, &acc, 1);
    std::printf("remap chunk 3: err %d %s\n", (int)e, hipGetErrorString(e));
    k_fill<<<512, 256, 0, st>>>(v, n, 5u);
    k_fill<<<512, 256, 0, st>>>(m, n, 5u);
    hipStreamSynchronize(st);
    std::printf("fill after remap: %s\n", sum_dev(v, n) == sum_dev(m, n) ? "EQUAL" : "DIFFERENT");
    for (size_t i = 0; i < nchunks; ++i) { hipMemUnmap((char*)base + i * chunk, chunk); hipMemRelease(hs[i]); }
    hipMemAddressFree(base, total);
    hipFree(m);
    std::printf("VMM probe done\n");
    return 0;
}
