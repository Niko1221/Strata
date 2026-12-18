// nc_vmm_probe: does this HIP runtime (Windows / Linux) support the virtual memory management API (hipMemAddressReserve, hipMemCreate, hipMemMap...)?
// That is what an elastic KV pool (grow / shrink in 2 MiB granules) needs.
#include <hip/hip_runtime.h>
#include <cstdio>

int main() {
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
    void* base = nullptr;
    const size_t total = gran * 8;
    e = hipMemAddressReserve(&base, total, 0, nullptr, 0);
    std::printf("reserve %zu bytes: err %d %s base %p\n", total, (int)e, hipGetErrorString(e), base);
    if (e != hipSuccess) return 2;
    hipMemGenericAllocationHandle_t h = nullptr;
    e = hipMemCreate(&h, gran, &prop, 0);
    std::printf("create: err %d %s\n", (int)e, hipGetErrorString(e));
    if (e != hipSuccess) return 3;
    e = hipMemMap(base, gran, 0, h, 0);
    std::printf("map: err %d %s\n", (int)e, hipGetErrorString(e));
    hipMemAccessDesc acc = {};
    acc.location = prop.location;
    acc.flags = hipMemAccessFlagsProtReadWrite;
    e = hipMemSetAccess(base, gran, &acc, 1);
    std::printf("setaccess: err %d %s\n", (int)e, hipGetErrorString(e));
    e = hipMemset(base, 0x5a, gran);
    std::printf("memset on mapped granule: err %d %s\n", (int)e, hipGetErrorString(e));
    e = hipMemUnmap(base, gran);
    std::printf("unmap: err %d %s\n", (int)e, hipGetErrorString(e));
    hipMemRelease(h);
    hipMemAddressFree(base, total);
    std::printf("VMM probe done\n");
    return 0;
}
