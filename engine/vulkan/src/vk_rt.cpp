// engine/vulkan/src/vk_rt.cpp - Vulkan runtime face (see vk_rt.h and
// docs/PORT_PLAN.md). Phase 1: device + memory + compile + tape executor.
// Mirrors mtl_rt.cpp's structure so the two stay reviewable side by side.

#include "vk_rt.h"

#include <vulkan/vulkan.h>

#include <unistd.h>

#include <algorithm>
#include <chrono>
#if defined(__GLIBC__)
#include <execinfo.h>
#endif
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <unordered_map>
#include <unordered_set>

// Runtime GLSL->SPIR-V. Preferred: shaderc (libshaderc_combined). Fallback in
// Phase 1: precompiled .spv next to the .comp (build-time glslang step), which
// compile() loads when STRATA_VK_RUNTIME_GLSL=off or shaderc is absent.
#ifdef STRATA_VK_SHADERC
#include <shaderc/shaderc.hpp>
#endif

namespace vk {

namespace {

[[noreturn]] void fatal(const char* what, const std::string& why) {
    std::fprintf(stderr, "strata-vk: %s: %s\n", what, why.c_str());
    std::fflush(stderr);
    std::abort();
}

void vk_check(VkResult r, const char* what) {
    if (r != VK_SUCCESS) fatal(what, "VkResult " + std::to_string((int)r));
}

}  // namespace

static void init_spill_pool(auto& i);  // defined after the memory-type pickers

struct BufferImpl {
    VkBuffer buf = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    // alloc_device chunk-halving: a buffer spread over several allocations
    // bound at sequential offsets (mem == chunks[0]; the rest live here).
    std::vector<VkDeviceMemory> extra_mems;
    void* mapped = nullptr;         // persistent map (host-visible+coherent on UMA)
    bool imported = false;          // wrap() of host pages, not owned memory
    VkDeviceSize size = 0;
    VkDeviceSize alloc_size = 0;    // vkAllocateMemory size (req.size, >= size)
    uint32_t mem_type = UINT32_MAX; // memory type index for owned+imported mem
    bool pool_sub = false;          // mem is the shared spill pool: never freed here
    std::vector<BufferImpl*> subs;  // chunked wrap > maxStorageBufferRange
};

struct PipelineImpl {
    VkPipeline pipe = VK_NULL_HANDLE;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkDescriptorSetLayout dset_layout = VK_NULL_HANDLE;
    // Ascending (binding, descriptor_count) pairs declared by the shader.
    std::vector<std::pair<uint32_t, uint32_t>> bindings;
    // Bindings the shader may write (block not marked NonWritable).
    std::unordered_set<uint32_t> writable;
};

struct LibraryImpl {
    struct Mod { VkShaderModule mod; std::vector<uint32_t> spv; };
    // one VkShaderModule per entry point in the source set (+ SPIR-V for
    // descriptor reflection at pipeline build).
    std::unordered_map<std::string, Mod> mods;
};

struct Context::Impl {
    VkInstance inst = VK_NULL_HANDLE;
    VkPhysicalDevice phys = VK_NULL_HANDLE;
    VkDevice dev = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    uint32_t qfamily = 0;
    VkCommandPool pool = VK_NULL_HANDLE;
    VkPhysicalDeviceProperties props{};
    VkPhysicalDeviceMemoryProperties mem_props{};
    std::vector<VkDeviceSize> heap_budget;  // VK_EXT_memory_budget (or heap size)
    std::vector<VkDeviceSize> heap_used;    // our live allocations per heap
    std::vector<VkDeviceSize> heap_reserve; // placement headroom kept off the heap
                                            // (RADV reports DEVICE_LOCAL heap size
                                            // above physically usable VRAM; the
                                            // runner reserves KV + scratch so the
                                            // weights stream cannot over-commit)
    VkDeviceSize max_storage_range = 0;
    bool coopmat = false;
    uint32_t host_visible_type = UINT32_MAX;   // preferred memory type index
    uint32_t device_local_host_visible_type = UINT32_MAX;
    uint64_t host_import_align = 0;  // minImportedHostPointerAlignment (0 = ext absent)
    uint32_t subgroup_size = 0;      // device native subgroup size
    uint32_t req_subgroup_size = 0;  // pin to 32 when the device can select (EXT/core-1.3)
    bool sg_size_control = false;    // subgroupSizeControl feature enabled on device
    bool full_subgroups = false;     // computeFullSubgroups feature enabled on device
    PFN_vkGetMemoryHostPointerPropertiesEXT get_mem_host_ptr_props = nullptr;
    bool host_import_broken = false;  // a host-pointer import returned
                                      // VK_ERROR_INVALID_EXTERNAL_HANDLE: skip
                                      // the fallback instead of retrying it
                                      // (RADV GFX1201, docs/BAR_GTT_EGPU.md)

    std::vector<LibraryImpl> libs;
    std::unordered_map<size_t, PipelineImpl> pipe_cache;
    std::vector<BufferImpl*> bufs;
    std::vector<BufferImpl*> spill_pools;  // init-time HOST_VISIBLE pools the
                                           // alloc_device mirror sub-allocates
                                           // from mid-stream (fresh GTT BOs fail
                                           // inside a loaded process)
    std::vector<VkDeviceSize> spill_used;
    // Descriptor sets cached by (set layout, bound buffer ranges): a decode step rebinds the same buffers every
    // token, so after the first token run_graph allocates and writes no set. Sets are never rewritten, so one set
    // can sit in several command buffers. free() drops the cache: a freed VkBuffer handle value can come back.
    std::unordered_map<std::string, VkDescriptorSet> dset_cache;
    std::vector<VkDescriptorPool> dset_pools;
    size_t dset_pool_at = 0;      // pool the next set comes from
    uint32_t dset_pool_left = 0;  // sets left in dset_pools[dset_pool_at]
    int tapes_in_flight = 0;      // submitted, not yet waited
    uint64_t bind_epoch = 0;      // bumped by every descriptor-cache drop; stales recorded tapes
};

static constexpr uint32_t kSetsPerPool = 1024, kDescsPerSet = 128, kMaxCachedSets = 16 * kSetsPerPool;

static void drop_dset_cache(auto& i) {
    i.dset_cache.clear();
    ++i.bind_epoch;
    for (VkDescriptorPool dp : i.dset_pools) vkResetDescriptorPool(i.dev, dp, 0);
    i.dset_pool_at = 0;
    i.dset_pool_left = i.dset_pools.empty() ? 0 : kSetsPerPool;
}

static VkDescriptorSet alloc_cached_set(auto& i, VkDescriptorSetLayout layout) {
    if (!i.dset_pool_left) {
        if (!i.dset_pools.empty() && i.dset_pool_at + 1 < i.dset_pools.size()) {
            ++i.dset_pool_at;
        } else {
            VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, kSetsPerPool * kDescsPerSet};
            VkDescriptorPoolCreateInfo dpi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
            dpi.maxSets = kSetsPerPool;
            dpi.poolSizeCount = 1;
            dpi.pPoolSizes = &ps;
            VkDescriptorPool dp;
            vk_check(vkCreateDescriptorPool(i.dev, &dpi, nullptr, &dp), "vkCreateDescriptorPool");
            i.dset_pools.push_back(dp);
            i.dset_pool_at = i.dset_pools.size() - 1;
        }
        i.dset_pool_left = kSetsPerPool;
    }
    VkDescriptorSetAllocateInfo dai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    dai.descriptorPool = i.dset_pools[i.dset_pool_at];
    dai.descriptorSetCount = 1;
    dai.pSetLayouts = &layout;
    VkDescriptorSet s;
    vk_check(vkAllocateDescriptorSets(i.dev, &dai, &s), "vkAllocateDescriptorSets");
    --i.dset_pool_left;
    return s;
}

Context::Context() : impl_(new Impl) {
    Impl& i = *impl_;
    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.pApplicationName = "strata";
    app.apiVersion = VK_API_VERSION_1_2;

    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ici.pApplicationInfo = &app;
    vk_check(vkCreateInstance(&ici, nullptr, &i.inst), "vkCreateInstance");

    uint32_t n_phys = 0;
    vkEnumeratePhysicalDevices(i.inst, &n_phys, nullptr);
    if (!n_phys) fatal("vkEnumeratePhysicalDevices", "no Vulkan devices");
    std::vector<VkPhysicalDevice> phys(n_phys);
    vkEnumeratePhysicalDevices(i.inst, &n_phys, phys.data());
    // Prefer a GPU-type device; on Apple Silicon Linux this picks the asahi
    // driver. STRATA_VK_DEVICE=<index> overrides for multi-GPU boxes.
    int want = -1;
    if (const char* e = std::getenv("STRATA_VK_DEVICE")) want = std::atoi(e);
    i.phys = phys[0];
    if (want >= 0) {
        i.phys = phys[want < (int)phys.size() ? want : 0];
    } else {
        // Prefer a discrete GPU over an integrated one: on multi-ICD boxes
        // (eGPU + asahi/aurora) enumeration order would otherwise bind the
        // integrated device and run the whole model on it.
        for (VkPhysicalDeviceType t :
             {VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU,
              VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU}) {
            bool got = false;
            for (size_t pi = 0; pi < phys.size(); ++pi) {
                VkPhysicalDeviceProperties pr;
                vkGetPhysicalDeviceProperties(phys[pi], &pr);
                if (pr.deviceType == t) {
                    i.phys = phys[pi];
                    got = true;
                    break;
                }
            }
            if (got) break;
        }
    }
    vkGetPhysicalDeviceProperties(i.phys, &i.props);
    fprintf(stderr, "strata-vk: device %s (type %d)\n", i.props.deviceName,
            (int)i.props.deviceType);
    vkGetPhysicalDeviceMemoryProperties(i.phys, &i.mem_props);
    i.max_storage_range = i.props.limits.maxStorageBufferRange;

    // Memory type pick: DEVICE_LOCAL|HOST_VISIBLE first (true UMA zero-copy),
    // then plain HOST_VISIBLE|HOST_COHERENT.
    for (uint32_t t = 0; t < i.mem_props.memoryTypeCount; ++t) {
        VkMemoryPropertyFlags f = i.mem_props.memoryTypes[t].propertyFlags;
        if ((f & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) &&
            (f & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) &&
            i.device_local_host_visible_type == UINT32_MAX)
            i.device_local_host_visible_type = t;
        if ((f & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) &&
            (f & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) &&
            i.host_visible_type == UINT32_MAX)
            i.host_visible_type = t;
    }
    if (i.host_visible_type == UINT32_MAX)
        fatal("memory", "no HOST_VISIBLE|HOST_COHERENT memory type");

    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    qci.queueFamilyIndex = 0;  // refined below
    qci.queueCount = 1;
    qci.pQueuePriorities = &prio;

    uint32_t n_qf = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(i.phys, &n_qf, nullptr);
    std::vector<VkQueueFamilyProperties> qf(n_qf);
    vkGetPhysicalDeviceQueueFamilyProperties(i.phys, &n_qf, qf.data());
    for (uint32_t q = 0; q < n_qf; ++q)
        if (qf[q].queueFlags & VK_QUEUE_COMPUTE_BIT) { i.qfamily = q; break; }
    qci.queueFamilyIndex = i.qfamily;

    const char* dev_exts[] = {
#ifdef VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME
        VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME,
#elif defined(VK_NV_COOPERATIVE_MATRIX_EXTENSION_NAME)
        VK_NV_COOPERATIVE_MATRIX_EXTENSION_NAME,
#endif
        VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME,
        VK_KHR_8BIT_STORAGE_EXTENSION_NAME,
        VK_KHR_16BIT_STORAGE_EXTENSION_NAME,
        "VK_EXT_subgroup_size_control",
#ifdef VK_EXT_MEMORY_BUDGET_EXTENSION_NAME
        VK_EXT_MEMORY_BUDGET_EXTENSION_NAME,
#endif
    };
    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    std::vector<const char*> have_exts;
    bool budget_ext = false;
    {
        uint32_t n_ext = 0;
        vkEnumerateDeviceExtensionProperties(i.phys, nullptr, &n_ext, nullptr);
        std::vector<VkExtensionProperties> ep(n_ext);
        vkEnumerateDeviceExtensionProperties(i.phys, nullptr, &n_ext, ep.data());
        for (const char* want : dev_exts) {
            bool ok = false;
            for (auto& e : ep) ok = ok || (std::strcmp(e.extensionName, want) == 0);
            if (ok) have_exts.push_back(want);
        }
#ifdef VK_EXT_MEMORY_BUDGET_EXTENSION_NAME
        for (const char* h : have_exts)
            if (std::strcmp(h, VK_EXT_MEMORY_BUDGET_EXTENSION_NAME) == 0)
                budget_ext = true;
#endif
        dci.enabledExtensionCount = (uint32_t)have_exts.size();
        dci.ppEnabledExtensionNames = have_exts.data();
    }
    // Feature chain: coopmat + 8/16-bit storage + float16/int8 shader types.
    // All queried then tolerated-absent (fallback create below drops the chain).
    VkPhysicalDeviceFeatures2 f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
    VkPhysicalDeviceVulkan11Features f11{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES};
    VkPhysicalDeviceVulkan12Features f12{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
    f2.pNext = &f11;
    f11.pNext = &f12;
#ifdef VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME
    VkPhysicalDeviceCooperativeMatrixFeaturesKHR cm{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR};
    f12.pNext = &cm;
#elif defined(VK_NV_COOPERATIVE_MATRIX_EXTENSION_NAME)
    VkPhysicalDeviceCooperativeMatrixFeaturesNV cm{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_NV};
    f12.pNext = &cm;
#endif
    // requiredSubgroupSize (the pin below) is valid only with this feature enabled.
    VkPhysicalDeviceSubgroupSizeControlFeaturesEXT sscf{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES_EXT};
    bool ssc_ext = false;
    for (const char* h : have_exts) ssc_ext = ssc_ext || std::strcmp(h, "VK_EXT_subgroup_size_control") == 0;
    if (ssc_ext) { sscf.pNext = f2.pNext; f2.pNext = &sscf; }
    vkGetPhysicalDeviceFeatures2(i.phys, &f2);
    // The chain now holds every feature the device offers and is enabled as is
    // (8/16-bit storage, float16/int8, descriptor indexing for the sec4[4]
    // expert-chunk array, coopmat). robustBufferAccess depends on the driver:
    // Borealis bounds-checks every buffer load in the shader (M1 Max decode
    // 13.9 -> 20.3 tok/s, prefill 43 -> 78 tok/s with it off), while ANV checks
    // in hardware and runs slower with it off (B60 decode 144 -> 112 tok/s).
    // So it is turned off on Borealis only. STRATA_VK_ROBUST=0 turns it off on
    // any driver; STRATA_VK_ROBUST=1 keeps whatever the device offers.
    {
        VkPhysicalDeviceDriverProperties drv{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES};
        VkPhysicalDeviceProperties2 dp2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
        dp2.pNext = &drv;
        vkGetPhysicalDeviceProperties2(i.phys, &dp2);
        const char* robust = std::getenv("STRATA_VK_ROBUST");
        const bool off = robust && robust[0] ? robust[0] == '0'
                                             : std::strstr(drv.driverName, "Borealis") != nullptr;
        if (off) f2.features.robustBufferAccess = VK_FALSE;
        fprintf(stderr, "strata-vk: driver %s, robustBufferAccess=%u\n", drv.driverName,
                (unsigned)f2.features.robustBufferAccess);
    }
    dci.pNext = &f2;
    VkResult dr = vkCreateDevice(i.phys, &dci, nullptr, &i.dev);
    if (dr != VK_SUCCESS) {
        // Retry without the optional extensions (baseline path).
        dci.enabledExtensionCount = 0;
        dci.pNext = nullptr;
        vk_check(vkCreateDevice(i.phys, &dci, nullptr, &i.dev), "vkCreateDevice");
    } else {
#if defined(VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME) || \
    defined(VK_NV_COOPERATIVE_MATRIX_EXTENSION_NAME)
        i.coopmat = cm.cooperativeMatrix == VK_TRUE;
#endif
        VkPhysicalDeviceExternalMemoryHostPropertiesEXT emh{
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_MEMORY_HOST_PROPERTIES_EXT};
        VkPhysicalDeviceProperties2 p2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
        p2.pNext = &emh;
        vkGetPhysicalDeviceProperties2(i.phys, &p2);
        i.host_import_align = emh.minImportedHostPointerAlignment;
        i.get_mem_host_ptr_props = (PFN_vkGetMemoryHostPointerPropertiesEXT)
            vkGetDeviceProcAddr(i.dev, "vkGetMemoryHostPointerPropertiesEXT");
        i.sg_size_control = sscf.subgroupSizeControl == VK_TRUE;
        i.full_subgroups = sscf.computeFullSubgroups == VK_TRUE;
        fprintf(stderr, "strata-vk: subgroupSizeControl=%u fullSubgroups=%u (env STRATA_VK_W32)\n",
                (unsigned)i.sg_size_control, (unsigned)i.full_subgroups);
    }
    i.heap_budget.assign(i.mem_props.memoryHeapCount, 0);
    i.heap_used.assign(i.mem_props.memoryHeapCount, 0);
    i.heap_reserve.assign(i.mem_props.memoryHeapCount, 0);
    for (uint32_t h = 0; h < i.mem_props.memoryHeapCount; ++h)
        i.heap_budget[h] = i.mem_props.memoryHeaps[h].size;
    // Discrete GPUs: the weights stream may over-commit DEVICE_LOCAL — the
    // kernel (TTM) spills silently and the model loads (measured: 17.1 GB
    // counter, load complete). Reserving placement headroom instead forced
    // every dl-wrap chunk past the boundary where RADV refuses NEW BOs inside
    // a loaded process (VK_ERROR_UNKNOWN for VRAM and GTT, any size, docs/
    // BAR_GTT_EGPU.md). Default: no placement reserve. The host-side KV spill
    // comes from the init-time spill pool below. STRATA_VK_VRAM_RESERVE_MIB
    // overrides (bytes on pure-DEVICE_LOCAL heaps; 0 disables — default).
    {
        if (const char* e = std::getenv("STRATA_VK_VRAM_RESERVE_MIB")) {
            unsigned long long env_mib = std::strtoull(e, nullptr, 10);
            if (env_mib) {
                for (uint32_t h = 0; h < i.mem_props.memoryHeapCount; ++h) {
                    bool pure_dl = false;
                    for (uint32_t t = 0; t < i.mem_props.memoryTypeCount; ++t)
                        if (i.mem_props.memoryTypes[t].heapIndex == h)
                            pure_dl = pure_dl ||
                                ((i.mem_props.memoryTypes[t].propertyFlags &
                                  VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) &&
                                 !(i.mem_props.memoryTypes[t].propertyFlags &
                                   VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT));
                    if (pure_dl) i.heap_reserve[h] = (VkDeviceSize)env_mib << 20;
                }
            }
        }
    }
    init_spill_pool(i);
#ifdef VK_EXT_MEMORY_BUDGET_EXTENSION_NAME
    if (dr == VK_SUCCESS && budget_ext) {
        VkPhysicalDeviceMemoryBudgetPropertiesEXT bp{
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT};
        VkPhysicalDeviceMemoryProperties2 mp2{
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2};
        mp2.pNext = &bp;
        vkGetPhysicalDeviceMemoryProperties2(i.phys, &mp2);
        for (uint32_t h = 0; h < i.mem_props.memoryHeapCount; ++h)
            if (bp.heapBudget[h] && bp.heapBudget[h] < i.heap_budget[h])
                i.heap_budget[h] = bp.heapBudget[h];
    }
#endif
    // Kernels use fixed 32-lane groups (sg32_* xor trees, LocalInvocationIndex
    // math), so any subgroup size >= 32 is correct and the driver picks its
    // native size (RADV wave64). Pin to 32 when the driver could go smaller
    // (minSubgroupSize < 32, e.g. ANV SIMD8/16) or when STRATA_VK_W32=1 asks
    // for the old pinned behavior (VK_EXT_subgroup_size_control, core 1.3).
    {
        VkPhysicalDeviceSubgroupSizeControlProperties ssc{
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES};
        VkPhysicalDeviceSubgroupProperties sg{
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES};
        VkPhysicalDeviceProperties2 p2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
        sg.pNext = &ssc;
        p2.pNext = &sg;
        vkGetPhysicalDeviceProperties2(i.phys, &p2);
        i.subgroup_size = sg.subgroupSize;
        // Pin to 32 whenever the driver could pick a smaller subgroup: the
        // sg32_* xor trees in ink_common.glsl are wrong below 32 lanes (ANV's
        // SIMD8/16). min >= 32 means native selection is safe (RADV wave64).
        const bool want32 =
            (std::getenv("STRATA_VK_W32") && std::getenv("STRATA_VK_W32")[0] == char(49)) ||
            ssc.minSubgroupSize < 32;
        if (want32 && dr == VK_SUCCESS && sscf.subgroupSizeControl &&
            ssc.minSubgroupSize <= 32 && ssc.maxSubgroupSize >= 32)
            i.req_subgroup_size = 32;
    }
    vkGetDeviceQueue(i.dev, i.qfamily, 0, &i.queue);
    VkCommandPoolCreateInfo pci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    pci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    pci.queueFamilyIndex = i.qfamily;
    vk_check(vkCreateCommandPool(i.dev, &pci, nullptr, &i.pool), "vkCreateCommandPool");
}

Context::~Context() {
    if (!impl_) return;
    if (impl_->dev) {
        vkDeviceWaitIdle(impl_->dev);
        for (auto& kv : impl_->pipe_cache) {
            vkDestroyPipeline(impl_->dev, kv.second.pipe, nullptr);
            vkDestroyPipelineLayout(impl_->dev, kv.second.layout, nullptr);
            vkDestroyDescriptorSetLayout(impl_->dev, kv.second.dset_layout, nullptr);
        }
        for (auto& l : impl_->libs)
            for (auto& kv : l.mods) vkDestroyShaderModule(impl_->dev, kv.second.mod, nullptr);
        for (VkDescriptorPool dp : impl_->dset_pools) vkDestroyDescriptorPool(impl_->dev, dp, nullptr);
        for (auto* b : impl_->bufs) {
            vkDestroyBuffer(impl_->dev, b->buf, nullptr);
            if (b->mem && !b->pool_sub) vkFreeMemory(impl_->dev, b->mem, nullptr);
            for (auto m : b->extra_mems)
                if (m) vkFreeMemory(impl_->dev, m, nullptr);
            delete b;
        }
        if (impl_->spill_pools.size()) {
            for (auto* p : impl_->spill_pools) {
                if (p->buf) vkDestroyBuffer(impl_->dev, p->buf, nullptr);
                if (p->mem) vkFreeMemory(impl_->dev, p->mem, nullptr);
                delete p;
            }
        }
        if (impl_->pool) vkDestroyCommandPool(impl_->dev, impl_->pool, nullptr);
        vkDestroyDevice(impl_->dev, nullptr);
    }
    if (impl_->inst) vkDestroyInstance(impl_->inst, nullptr);
    delete impl_;
}

std::string Context::device_name() const { return impl_->props.deviceName; }
bool Context::has_cooperative_matrix() const { return impl_->coopmat; }
int Context::gpu_core_count() const { return 0; }  // vendor-specific; fill per-device
uint64_t Context::physical_memory_bytes() const {
    return (uint64_t)sysconf(_SC_PHYS_PAGES) * sysconf(_SC_PAGESIZE);
}
uint64_t Context::recommended_working_set() const {
    uint64_t total = 0;
    for (uint32_t h = 0; h < impl_->mem_props.memoryHeapCount; ++h)
        total = std::max(total, (uint64_t)impl_->mem_props.memoryHeaps[h].size);
    return total;
}
uint64_t Context::max_buffer_length() const { return impl_->max_storage_range; }

bool Context::has_family_apple(int) const {
    return impl_->props.deviceName &&
           std::strstr(impl_->props.deviceName, "Apple") != nullptr;
}

bool Context::supports_vulkan4() const { return impl_->coopmat; }

// A discrete GPU has unmappable VRAM (DEVICE_LOCAL without HOST_VISIBLE); UMA stacks do not.
static bool has_pure_device_local(const auto& i) {
    for (uint32_t t = 0; t < i.mem_props.memoryTypeCount; ++t) {
        const VkMemoryPropertyFlags f = i.mem_props.memoryTypes[t].propertyFlags;
        if ((f & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) && !(f & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT))
            return true;
    }
    return false;
}

uint64_t Context::vram_free() const {
    const Impl& i = *impl_;
    if (!has_pure_device_local(i)) return 0;
    uint64_t best = 0;
    for (uint32_t t = 0; t < i.mem_props.memoryTypeCount; ++t) {
        const VkMemoryPropertyFlags f = i.mem_props.memoryTypes[t].propertyFlags;
        if (!(f & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) || (f & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT)) continue;
        const uint32_t h = i.mem_props.memoryTypes[t].heapIndex;
        const uint64_t b = (h < i.heap_budget.size() && i.heap_budget[h]) ? i.heap_budget[h] : i.mem_props.memoryHeaps[h].size;
        const uint64_t u = (h < i.heap_used.size()) ? i.heap_used[h] : 0;
        const uint64_t r = (h < i.heap_reserve.size()) ? i.heap_reserve[h] : 0;
        if (b > u + r) best = std::max(best, b - u - r);
    }
    return best;
}

// A memory type whose heap cannot hold  bytes is never the right pick: on small-BAR
// dGPUs the DEVICE_LOCAL|HOST_VISIBLE heap is a few hundred MiB of aperture, not UMA.
// Gate on the driver-reported heap budget (VK_EXT_memory_budget where present) minus
// our live allocations on that heap, not the raw heap size.
static uint32_t pick_mem_type(auto& i, uint32_t type_bits, VkDeviceSize need) {
    auto avail = [&](uint32_t t) -> VkDeviceSize {
        uint32_t h = i.mem_props.memoryTypes[t].heapIndex;
        VkDeviceSize b = (h < i.heap_budget.size() && i.heap_budget[h])
                             ? i.heap_budget[h]
                             : i.mem_props.memoryHeaps[h].size;
        VkDeviceSize u = (h < i.heap_used.size()) ? i.heap_used[h] : 0;
        VkDeviceSize r = (h < i.heap_reserve.size()) ? i.heap_reserve[h] : 0;
        VkDeviceSize a = b > u ? b - u : 0;
        return a > r ? a - r : 0;
    };
    auto allowed = [&](uint32_t t) {
        return t != UINT32_MAX && ((type_bits >> t) & 1u) && avail(t) >= need;
    };
    for (uint32_t t : {i.device_local_host_visible_type, i.host_visible_type})
        if (allowed(t)) return t;
    uint32_t best = UINT32_MAX;
    for (uint32_t t = 0; t < i.mem_props.memoryTypeCount; ++t) {
        VkMemoryPropertyFlags f = i.mem_props.memoryTypes[t].propertyFlags;
        if (!allowed(t) || !(f & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) ||
            !(f & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT))
            continue;
        if (best == UINT32_MAX || avail(t) > avail(best)) best = t;
    }
    return best;
}

// Pick a DEVICE_LOCAL memory type whose heap budget fits . Prefers pure
// DEVICE_LOCAL (unmappable VRAM) over DEVICE_LOCAL|HOST_VISIBLE apertures.
static uint32_t pick_dl_mem_type(auto& i, uint32_t type_bits, VkDeviceSize need) {
    uint32_t best = UINT32_MAX;
    bool best_pure = false;
    VkDeviceSize best_av = 0;
    for (uint32_t t = 0; t < i.mem_props.memoryTypeCount; ++t) {
        if (!((type_bits >> t) & 1u)) continue;
        VkMemoryPropertyFlags f = i.mem_props.memoryTypes[t].propertyFlags;
        if (!(f & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)) continue;
        uint32_t h = i.mem_props.memoryTypes[t].heapIndex;
        VkDeviceSize b = (h < i.heap_budget.size() && i.heap_budget[h])
                             ? i.heap_budget[h]
                             : i.mem_props.memoryHeaps[h].size;
        VkDeviceSize u = (h < i.heap_used.size()) ? i.heap_used[h] : 0;
        VkDeviceSize r = (h < i.heap_reserve.size()) ? i.heap_reserve[h] : 0;
        VkDeviceSize a = b > u ? b - u : 0;
        a = a > r ? a - r : 0;
        if (a < need) continue;
        bool pure = !(f & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT);
        if (best == UINT32_MAX || (pure && !best_pure) ||
            (pure == best_pure && a > best_av)) {
            best = t; best_pure = pure; best_av = a;
        }
    }
    return best;
}

// One HOST_VISIBLE allocation made while the process is young — RADV refuses
// fresh GTT BOs once the weights stream is underway (VK_ERROR_UNKNOWN), so
// the alloc_device host mirror sub-allocates from this pool instead of
// allocating mid-stream. STRATA_VK_SPILL_POOL_MIB sizes it (default 4000,
// capped to half the smallest host-visible heap, 0 on the NVIDIA proprietary
// driver, 0 disables); discrete GPUs only (UMA stacks have no pure
// DEVICE_LOCAL heap and never spill).
static void init_spill_pool(auto& i) {
    i.heap_used.assign(i.mem_props.memoryHeapCount, 0);
    unsigned long long pool_mib = 4000;  // under the 4 GiB maxStorageBufferRange
    bool pool_env = std::getenv("STRATA_VK_SPILL_POOL_MIB") != nullptr;
    if (pool_env) {
        const char* e = std::getenv("STRATA_VK_SPILL_POOL_MIB");
        pool_mib = std::strtoull(e, nullptr, 10);
    } else {
        // NVIDIA: once host-visible allocations reach the driver's refusal, every
        // later allocation in the process fails, VRAM included, even after the
        // pool is freed (RTX 5060 Ti, 615.78.08). The mirror allocates on demand.
        VkPhysicalDeviceDriverProperties drv{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES};
        VkPhysicalDeviceProperties2 dp2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
        dp2.pNext = &drv;
        vkGetPhysicalDeviceProperties2(i.phys, &dp2);
        if (drv.driverID == VK_DRIVER_ID_NVIDIA_PROPRIETARY) pool_mib = 0;
    }
    const bool has_pure_dl = has_pure_device_local(i);
    std::fprintf(stderr, "strata-vk: spill pool init mib=%llu pure_dl=%d maxbuf=%llu\n",
                 pool_mib, (int)has_pure_dl, (unsigned long long)i.max_storage_range);
    std::fflush(stderr);
    if (!has_pure_dl || !pool_mib) return;
    // The driver grants one process only a slice of the host-visible heap
    // (measured: NVIDIA GeForce grants ~1 GiB and refuses the rest with
    // VK_ERROR_OUT_OF_DEVICE_MEMORY, starving the weight staging that
    // follows), so the default pool is capped to half the smallest
    // host-visible heap; an explicit STRATA_VK_SPILL_POOL_MIB wins as is.
    if (!pool_env) {
        VkDeviceSize min_host = ~0ull;
        for (uint32_t t = 0; t < i.mem_props.memoryTypeCount; ++t) {
            VkMemoryPropertyFlags f = i.mem_props.memoryTypes[t].propertyFlags;
            if (!(f & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT)) continue;
            uint32_t h = i.mem_props.memoryTypes[t].heapIndex;
            if (h < i.mem_props.memoryHeapCount)
                min_host = std::min(min_host, i.mem_props.memoryHeaps[h].size);
        }
        if (min_host != ~0ull) {
            unsigned long long cap_mib = (unsigned long long)(min_host >> 20) / 2;
            if (pool_mib > cap_mib) {
                std::fprintf(stderr,
                             "strata-vk: spill pool capped %llu -> %llu MiB"
                             " (smallest host-visible heap %llu MiB)\n",
                             pool_mib, cap_mib, (unsigned long long)(min_host >> 20));
                std::fflush(stderr);
                pool_mib = cap_mib;
                if (!pool_mib) return;
            }
        }
    }
    // The kernel refuses single GTT allocations over ~1.5-2 GiB on this stack,
    // so the pool is a list of 512 MiB allocations made while the process is
    // young; the mirror binds each piece into whichever pool has room.
    const VkDeviceSize pool_unit = 512ull << 20;
    const unsigned n_units =
        (unsigned)(((pool_mib << 20) + pool_unit - 1) / pool_unit);
    for (unsigned u = 0; u < n_units; ++u) {
        BufferImpl* p = new BufferImpl;
        p->size = pool_unit;
        VkBufferCreateInfo pbu{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        pbu.size = p->size;
        pbu.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                    VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT |
                    VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                    VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        pbu.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        if (vkCreateBuffer(i.dev, &pbu, nullptr, &p->buf) != VK_SUCCESS) {
            std::fprintf(stderr, "strata-vk: spill pool unit %u vkCreateBuffer failed\n", u);
            std::fflush(stderr);
            delete p;
            continue;
        }
        VkMemoryRequirements preq;
        vkGetBufferMemoryRequirements(i.dev, p->buf, &preq);
        uint32_t pt = pick_mem_type(i, preq.memoryTypeBits, preq.size);
        if (pt == UINT32_MAX) {
            std::fprintf(stderr, "strata-vk: spill pool unit %u no memory type\n", u);
            std::fflush(stderr);
            vkDestroyBuffer(i.dev, p->buf, nullptr);
            delete p;
            continue;
        }
        VkMemoryAllocateInfo pmai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        pmai.allocationSize = preq.size;
        pmai.memoryTypeIndex = pt;
        VkResult pr = vkAllocateMemory(i.dev, &pmai, nullptr, &p->mem);
        if (pr == VK_SUCCESS)
            pr = vkBindBufferMemory(i.dev, p->buf, p->mem, 0);
        if (pr != VK_SUCCESS) {
            std::fprintf(stderr,
                         "strata-vk: spill pool unit %u alloc/bind -> %d;"
                         " stopping the pool, keeping the budget for staging\n",
                         u, (int)pr);
            std::fflush(stderr);
            if (p->mem) vkFreeMemory(i.dev, p->mem, nullptr);
            vkDestroyBuffer(i.dev, p->buf, nullptr);
            delete p;
            break;
        }
        p->alloc_size = preq.size;
        p->mem_type = pt;
        i.spill_pools.push_back(p);
        i.spill_used.push_back(0);
        uint32_t ph = i.mem_props.memoryTypes[pt].heapIndex;
        if (ph < i.heap_used.size()) i.heap_used[ph] += preq.size;
        std::fprintf(stderr, "strata-vk: spill pool unit %u ready (%llu MiB, heap %u)\n",
                     u, (unsigned long long)(preq.size >> 20), ph);
        std::fflush(stderr);
    }
    if (i.spill_pools.empty())
        std::fprintf(stderr, "strata-vk: spill pool unavailable at every size\n");
    std::fflush(stderr);
}

// STRATA_VK_TIME_GRAPH=1: per-dispatch GPU timestamp attribution, totaled by
// pipeline name over the process and printed at exit. Timestamp queries land
// around each dispatch in run_graph; the fence wait already covers readback.
static std::unordered_map<std::string, double> g_dispatch_ns;
static std::unordered_map<std::string, uint64_t> g_dispatch_n;
static bool g_time_graph_reg = false;
static void dump_dispatch_times() {
    if (g_dispatch_ns.empty()) return;
    std::vector<std::pair<std::string, double>> rows(g_dispatch_ns.begin(),
                                                     g_dispatch_ns.end());
    std::sort(rows.begin(), rows.end(),
              [](const auto& a, const auto& b) { return a.second > b.second; });
    double tot = 0;
    for (auto& r : rows) tot += r.second;
    std::fprintf(stderr,
                 "strata-vk: dispatch GPU time by kernel (total %.1f ms):\n",
                 tot / 1e6);
    for (size_t r = 0; r < rows.size() && r < 30; ++r)
        std::fprintf(stderr, "  %8.1f ms %5.1f%%  n=%-7llu %s\n",
                     rows[r].second / 1e6, 100.0 * rows[r].second / tot,
                     (unsigned long long)g_dispatch_n[rows[r].first],
                     rows[r].first.c_str());
}

Buffer Context::alloc(size_t bytes) {
    DrainBudget drain;
    return alloc(bytes, drain);
}

Buffer Context::alloc(size_t bytes, DrainBudget& drain) {
    Impl& i = *impl_;
    BufferImpl* b = new BufferImpl;
    VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bci.size = bytes;
    bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT |
                VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    vk_check(vkCreateBuffer(i.dev, &bci, nullptr, &b->buf), "vkCreateBuffer");
    b->size = bytes;
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(i.dev, b->buf, &req);
    uint32_t type = UINT32_MAX;
    VkResult ar = VK_ERROR_OUT_OF_DEVICE_MEMORY;
    for (uint32_t tries = 0; tries < i.mem_props.memoryTypeCount; ++tries) {
        type = pick_mem_type(i, req.memoryTypeBits, req.size);
        if (type == UINT32_MAX) break;
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        mai.allocationSize = req.size;
        mai.memoryTypeIndex = type;
        ar = vkAllocateMemory(i.dev, &mai, nullptr, &b->mem);
        if (ar == VK_SUCCESS) break;
        // driver refused: treat that heap as full for subsequent picks, but only
        // when the heap genuinely lacks room — a per-allocation cap (a TB4 eGPU's
        // ~512 MiB GTT limit) rejects big buffers even with heaps of room, and
        // poisoning the budget here would break every smaller pick after it
        uint32_t h = i.mem_props.memoryTypes[type].heapIndex;
        if (h < i.heap_budget.size() &&
            req.size > i.heap_budget[h] - i.heap_used[h])
            i.heap_budget[h] = i.heap_used[h];
    }
    if ((type == UINT32_MAX || ar != VK_SUCCESS) && !i.host_import_broken &&
        i.get_mem_host_ptr_props &&
        bytes > (32ull << 20)) {
        if (b->buf) { vkDestroyBuffer(i.dev, b->buf, nullptr); b->buf = VK_NULL_HANDLE; }
        delete b;
        b = nullptr;
        // Small-BO-cap fallback (ANV small-BAR ~800MiB single-BO limit): back the
        // buffer with a contiguous host region and import <=cap-sized chunks.
        // .ptr stays contiguous for callers; bindings resolve through chunks[].
        const uint64_t aln = i.host_import_align ? i.host_import_align : 4096;
        void* base = nullptr;
        if (posix_memalign(&base, (size_t)aln, bytes) == 0 && base) {
            std::memset(base, 0, bytes);
            // Cap discovery: start at min(512 MiB, max_storage_range). A driver
            // whose per-allocation cap sits below that (RADV on a TB4 eGPU
            // rejects >512 MiB GTT placements once alignment slop is counted)
            // halves the chunk down to a 64 MiB floor and retries, instead of
            // giving up on import entirely.
            const uint64_t cap0 = std::min<uint64_t>(
                512ull << 20, i.max_storage_range ? i.max_storage_range : ~0ull);
            for (uint64_t cap = cap0 & ~(aln - 1); cap >= (64ull << 20);
                 cap = (cap >> 1) & ~(aln - 1)) {
                const uint64_t n_chunks = (bytes + cap - 1) / cap;
                BufferImpl* top = new BufferImpl;
                top->size = bytes;
                top->mapped = base;  // host-owned; free() releases it when mem==null
                Buffer r2; r2.handle = top; r2.ptr = base; r2.bytes = bytes;
                r2.chunks = std::make_shared<std::vector<void*>>();
                r2.stride = cap;
                bool ok = true;
                for (uint64_t c = 0; c < n_chunks && ok; ++c) {
                    const uint64_t coff = c * cap;
                    const uint64_t clen = std::min<uint64_t>(bytes - coff, cap);
                    uint8_t* cp = (uint8_t*)base + coff;
                    VkMemoryHostPointerPropertiesEXT hp{
                        VK_STRUCTURE_TYPE_MEMORY_HOST_POINTER_PROPERTIES_EXT};
                    VkResult pr = i.get_mem_host_ptr_props(
                        i.dev, VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT,
                        cp, &hp);
                    if (pr != VK_SUCCESS || !hp.memoryTypeBits) {
                        std::fprintf(stderr, "strata-vk: import-alloc ptrprops=%d mtb=0x%x c=%llu\n",
                                     (int)pr, (unsigned)hp.memoryTypeBits, (unsigned long long)c);
                        ok = false; break;
                    }
                    int32_t mti = (int32_t)pick_mem_type(i, hp.memoryTypeBits, clen);
                    if (mti < 0) {
                        std::fprintf(stderr, "strata-vk: import-alloc no type mtb=0x%x clen=%llu cap=%llu\n",
                                     (unsigned)hp.memoryTypeBits, (unsigned long long)clen,
                                     (unsigned long long)cap);
                        ok = false; break;
                    }
                    BufferImpl* cb = new BufferImpl;
                    cb->size = clen;
                    cb->imported = true;
                    VkExternalMemoryBufferCreateInfo emb{
                        VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO};
                    emb.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT;
                    VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
                    bci.pNext = &emb;
                    bci.size = clen;
                    bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                                VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT;
                    if (vkCreateBuffer(i.dev, &bci, nullptr, &cb->buf) != VK_SUCCESS) {
                        delete cb; ok = false; break;
                    }
                    VkImportMemoryHostPointerInfoEXT imp{
                        VK_STRUCTURE_TYPE_IMPORT_MEMORY_HOST_POINTER_INFO_EXT};
                    imp.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT;
                    imp.pHostPointer = cp;
                    VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
                    mai.pNext = &imp;
                    mai.allocationSize = clen;
                    mai.memoryTypeIndex = (uint32_t)mti;
                    VkResult ir2 = vkAllocateMemory(i.dev, &mai, nullptr, &cb->mem);
                    if (ir2 != VK_SUCCESS ||
                        vkBindBufferMemory(i.dev, cb->buf, cb->mem, 0) != VK_SUCCESS) {
                        if (ir2 == VK_ERROR_INVALID_EXTERNAL_HANDLE)
                            i.host_import_broken = true;  // every later import
                                                          // would fail the same
                                                          // way (RADV GFX1201)
                        std::fprintf(stderr, "strata-vk: import-alloc c=%llu clen=%llu cap=%llu type=%d -> %d\n",
                                     (unsigned long long)c, (unsigned long long)clen,
                                     (unsigned long long)cap, (int)mti, (int)ir2);
                        vkDestroyBuffer(i.dev, cb->buf, nullptr);
                        delete cb; ok = false; break;
                    }
                    cb->mapped = cp;
                    cb->alloc_size = clen;
                    cb->mem_type = (uint32_t)mti;
                    {
                        uint32_t h = i.mem_props.memoryTypes[mti].heapIndex;
                        if (h < i.heap_used.size()) i.heap_used[h] += clen;
                    }
                    top->subs.push_back(cb);
                    impl_->bufs.push_back(cb);
                    r2.chunks->push_back(cb);
                }
                if (ok && r2.chunks->size() == (size_t)n_chunks) {
                    std::fprintf(stderr, "strata-vk: import-alloc %llu bytes in %llu chunks of %llu ok\n",
                                 (unsigned long long)bytes, (unsigned long long)n_chunks,
                                 (unsigned long long)cap);
                    std::fflush(stderr);
                    allocated_ += bytes;
                    return r2;
                }
                // partial or failed attempt: drop the chunks and halve the cap
                for (BufferImpl* sb : top->subs) {
                    if (sb->buf) vkDestroyBuffer(i.dev, sb->buf, nullptr);
                    if (sb->mem) vkFreeMemory(i.dev, sb->mem, nullptr);
                    if (sb->mem_type != UINT32_MAX) {
                        uint32_t h = i.mem_props.memoryTypes[sb->mem_type].heapIndex;
                        if (h < i.heap_used.size())
                            i.heap_used[h] =
                                (i.heap_used[h] > sb->alloc_size) ? i.heap_used[h] - sb->alloc_size : 0;
                    }
                    auto it = std::find(i.bufs.begin(), i.bufs.end(), sb);
                    if (it != i.bufs.end()) i.bufs.erase(it);
                    delete sb;
                }
                delete top;
            }
            ::free(base);
        }
    }
    if (type == UINT32_MAX || ar != VK_SUCCESS) {
        std::fprintf(stderr, "strata-vk: alloc %llu bytes failed: mtb=0x%x types:",
                     (unsigned long long)req.size, (unsigned)req.memoryTypeBits);
        for (uint32_t t = 0; t < i.mem_props.memoryTypeCount; ++t)
            std::fprintf(stderr, " t%u{h%u,f=0x%x}", t,
                         (unsigned)i.mem_props.memoryTypes[t].heapIndex,
                         (unsigned)i.mem_props.memoryTypes[t].propertyFlags);
        std::fprintf(stderr, "\n");
        // Over-limit HOST_VISIBLE request: single BOs over about 2 GiB cannot
        // place in GTT on this stack (kernel per-BO cap, RADV GFX1201) and
        // host import is broken, so serve the bytes as mapped pieces bound
        // whole - the same chunks[] resolution the import grid produces, but
        // with per-piece memory instead of a shared host region. Host access
        // is per-piece through chunks[]; ->ptr stays null.
        const VkDeviceSize hw_cap = std::min<VkDeviceSize>(
            1536ull << 20, i.max_storage_range ? (VkDeviceSize)i.max_storage_range : ~(VkDeviceSize)0);
        // A dead process's GTT residency releases through TTM over tens of
        // seconds (a multi-GiB aborted load takes minutes). The piece grid is
        // the last resort: hold each piece open on the shared drain budget
        // while the kernel drains instead of failing the tier at once. The
        // budget is threaded through every recursive alloc() retry, so the
        // whole call tree waits out one window, not one per level.
        for (unsigned tier = 0; hw_cap >= (8ull << 20); ++tier) {
            // Tiered: earlier sections' GTT-backed overflow chunks consume the
            // host-visible heap, so a failing tier retries the whole grid on a
            // smaller piece (the budget is re-read per tier - a refusal in one
            // tier does not poison the next).
            const VkDeviceSize piece_cap = std::min<VkDeviceSize>(
                hw_cap >> (tier > 0 ? 1u * tier : 0u), hw_cap);
            if (piece_cap < (8ull << 20)) break;
            for (uint32_t hb = 0; hb < i.heap_budget.size() &&
                 hb < i.mem_props.memoryHeapCount; ++hb)
                i.heap_budget[hb] = i.mem_props.memoryHeaps[hb].size;
            const uint64_t n_pieces =
                (uint64_t)((bytes + piece_cap - 1) / piece_cap);
            BufferImpl* top = new BufferImpl;
            top->size = bytes;
            top->mapped = nullptr;
            Buffer r2;
            r2.handle = top;
            r2.ptr = nullptr;
            r2.bytes = bytes;
            r2.chunks = std::make_shared<std::vector<void*>>();
            r2.stride = (size_t)piece_cap;
            bool pieces_ok = true;
            for (uint64_t pc = 0; pc < n_pieces && pieces_ok; ++pc) {
                const uint64_t poff = pc * (uint64_t)piece_cap;
                const uint64_t plen =
                    std::min<uint64_t>(bytes - poff, (uint64_t)piece_cap);
                BufferImpl* pb = new BufferImpl;
                pb->size = plen;
                VkBufferCreateInfo pbi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
                pbi.size = plen;
                pbi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                            VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT |
                            VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                            VK_BUFFER_USAGE_TRANSFER_DST_BIT;
                pbi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
                if (vkCreateBuffer(i.dev, &pbi, nullptr, &pb->buf) != VK_SUCCESS) {
                    delete pb;
                    pieces_ok = false;
                    break;
                }
                VkMemoryRequirements preq;
                vkGetBufferMemoryRequirements(i.dev, pb->buf, &preq);
                uint32_t pt = UINT32_MAX;
                bool pbound_ = false;
                for (;;) {
                    pt = pick_mem_type(i, preq.memoryTypeBits, preq.size);
                    if (pt != UINT32_MAX) {
                        VkMemoryAllocateInfo pmai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
                        pmai.allocationSize = preq.size;
                        pmai.memoryTypeIndex = pt;
                        VkResult par =
                            vkAllocateMemory(i.dev, &pmai, nullptr, &pb->mem);
                        if (par == VK_SUCCESS)
                            par = vkBindBufferMemory(i.dev, pb->buf, pb->mem, 0);
                        if (par == VK_SUCCESS &&
                            vkMapMemory(i.dev, pb->mem, 0, plen, 0,
                                        &pb->mapped) == VK_SUCCESS) {
                            pb->alloc_size = preq.size;
                            pb->mem_type = pt;
                            uint32_t ph = i.mem_props.memoryTypes[pt].heapIndex;
                            if (ph < i.heap_used.size())
                                i.heap_used[ph] += preq.size;
                            pbound_ = true;
                            break;
                        }
                        if (pb->mem) {
                            vkFreeMemory(i.dev, pb->mem, nullptr);
                            pb->mem = VK_NULL_HANDLE;
                        }
                    }
                    drain.refuse();
                    if (drain.expired())
                        break;
                    std::fprintf(stderr,
                                 "strata-vk: piece %llu/%llu (%llu MiB): GTT"
                                 " busy, drain-waiting\n",
                                 (unsigned long long)(pc + 1),
                                 (unsigned long long)n_pieces,
                                 (unsigned long long)(plen >> 20));
                    std::fflush(stderr);
                    sleep(4);
                    for (uint32_t hb_ = 0;
                         hb_ < i.heap_budget.size() &&
                         hb_ < i.mem_props.memoryHeapCount; ++hb_)
                        i.heap_budget[hb_] =
                            i.mem_props.memoryHeaps[hb_].size;
                }
                if (!pbound_)
                    pieces_ok = false;
                if (!pieces_ok) {
                    if (pb->mem) vkFreeMemory(i.dev, pb->mem, nullptr);
                    vkDestroyBuffer(i.dev, pb->buf, nullptr);
                    delete pb;
                    break;
                }
                std::memset(pb->mapped, 0, plen);
                top->subs.push_back(pb);
                impl_->bufs.push_back(pb);
                r2.chunks->push_back(pb);
            }
            if (pieces_ok && r2.chunks->size() == (size_t)n_pieces) {
                // Committed progress only: a kept tier clears the drain
                // window. Rolled-back tiers above never touch it, so the
                // 120 s budget bounds the whole call tree.
                drain.progress();
                allocated_ += bytes;
                std::fprintf(stderr,
                             "strata-vk: alloc %llu bytes as %llu mapped pieces of %llu MiB\n",
                             (unsigned long long)bytes, (unsigned long long)n_pieces,
                             (unsigned long long)(piece_cap >> 20));
                std::fflush(stderr);
                return r2;
            }
            // this tier failed: the caps loop halves the piece size and
            // rebuilds (partial pieces were already cleaned up above)
            for (BufferImpl* sb : top->subs) {
                if (sb->buf) vkDestroyBuffer(i.dev, sb->buf, nullptr);
                if (sb->mem) vkFreeMemory(i.dev, sb->mem, nullptr);
                if (sb->mem_type != UINT32_MAX) {
                    uint32_t h = i.mem_props.memoryTypes[sb->mem_type].heapIndex;
                    if (h < i.heap_used.size())
                        i.heap_used[h] =
                            (i.heap_used[h] > sb->alloc_size)
                                ? i.heap_used[h] - sb->alloc_size
                                : 0;
                }
                auto it = std::find(i.bufs.begin(), i.bufs.end(), sb);
                if (it != i.bufs.end()) i.bufs.erase(it);
                delete sb;
            }
            delete top;
            std::fprintf(stderr,
                         "strata-vk: piece tier %u (piece %llu MiB) refused, pieces %zu/%llu\n",
                         tier,
                         (unsigned long long)(piece_cap >> 20),
                         r2.chunks ? r2.chunks->size() : (size_t)0,
                         (unsigned long long)n_pieces);

        // Telemetry (w7S): live heap state on every host-side tier failure.
        {
            std::fprintf(stderr, "strata-vk: heaps at refusal:");
            for (uint32_t hb_ = 0; hb_ < i.mem_props.memoryHeapCount; ++hb_) {
                uint32_t fl_ = 0;
                for (uint32_t mt_ = 0; mt_ < i.mem_props.memoryTypeCount; ++mt_)
                    if (i.mem_props.memoryTypes[mt_].heapIndex == hb_)
                        fl_ |= i.mem_props.memoryTypes[mt_].propertyFlags;
                std::fprintf(stderr,
                             " heap%u used=%llu budget=%llu flags=0x%x",
                             hb_,
                             hb_ < i.heap_used.size()
                                 ? (unsigned long long)i.heap_used[hb_] : 0ull,
                             hb_ < i.heap_budget.size()
                                 ? (unsigned long long)i.heap_budget[hb_] : 0ull,
                             fl_);
            }
            std::fprintf(stderr, "\n");
            std::fflush(stderr);
        }
        }
        // GTT pressure from a just-exited process drains within seconds; a
        // multi-GiB HOST_VISIBLE placement (a weights mirror) is worth a
        // bounded wait instead of aborting the whole load. Observed on RADV
        // GFX1201: the request arrived while the previous bench process's GTT
        // pages were still draining, 2 of 8 runs aborted.
        if (bytes >= (512ull << 20)) {
            static thread_local int depth = 0;
            drain.refuse();
            if (depth < 10 && !drain.expired()) {
                ++depth;
                std::fprintf(stderr,
                             "strata-vk: alloc %llu bytes: host-visible heap busy,"
                             " retrying after a 4 s drain (%d/10)\n",
                             (unsigned long long)bytes, depth);
#if defined(__GLIBC__)
                if (depth == 1) {
                    void* frames[16];
                    const int n = backtrace(frames, 16);
                    std::fflush(stderr);
                    backtrace_symbols_fd(frames, n, STDERR_FILENO);
                }
#endif
                std::fflush(stderr);
                // One refusal poisons the heap budget to heap_used; a drain
                // only helps if the next attempt sees the real room again.
                for (uint32_t hb = 0; hb < i.heap_budget.size() &&
                     hb < i.mem_props.memoryHeapCount; ++hb)
                    i.heap_budget[hb] = i.mem_props.memoryHeaps[hb].size;
                sleep(4);
                Buffer r = alloc(bytes, drain);
                --depth;
                return r;
            }
        }
        fatal("memory", "no HOST_VISIBLE|HOST_COHERENT memory type with a big enough heap");
    }
    vk_check(vkBindBufferMemory(i.dev, b->buf, b->mem, 0), "vkBindBufferMemory");
    b->alloc_size = req.size;
    b->mem_type = type;
    {
        uint32_t h = i.mem_props.memoryTypes[type].heapIndex;
        if (h < i.heap_used.size()) i.heap_used[h] += req.size;
    }
    vk_check(vkMapMemory(i.dev, b->mem, 0, bytes, 0, &b->mapped), "vkMapMemory");
    std::memset(b->mapped, 0, bytes);  // alloc() zeroes, matching Metal shared storage
    i.bufs.push_back(b);
    allocated_ += bytes;
    Buffer r; r.handle = b; r.ptr = b->mapped; r.bytes = bytes;
    return r;
}

// DEVICE_LOCAL buffer for GPU-only data (KV, scratch, workspace). Zeroed via
// vkCmdFillBuffer on the device queue; .ptr is null — callers must not touch it.
// On UMA-only devices (no pure DEVICE_LOCAL heap) falls back to alloc().
// vram_only: no fallback; returns an empty Buffer (null handle) on UMA or when VRAM is full.
Buffer Context::alloc_device(size_t bytes, bool vram_only) {
    Impl& i = *impl_;
    if (!has_pure_device_local(i)) return vram_only ? Buffer{} : alloc(bytes);

    BufferImpl* b = new BufferImpl;
    b->size = bytes;
    VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bci.size = bytes;
    bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT |
                VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    const auto oom = [](VkResult r) { return r == VK_ERROR_OUT_OF_HOST_MEMORY || r == VK_ERROR_OUT_OF_DEVICE_MEMORY; };
    const VkResult cr = vkCreateBuffer(i.dev, &bci, nullptr, &b->buf);
    if (vram_only && oom(cr)) {
        delete b;
        return Buffer{};
    }
    vk_check(cr, "alloc_device vkCreateBuffer");
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(i.dev, b->buf, &req);
    uint32_t type = UINT32_MAX;
    VkResult ar = VK_ERROR_OUT_OF_DEVICE_MEMORY;
    for (uint32_t tries = 0; tries < i.mem_props.memoryTypeCount; ++tries) {
        type = pick_dl_mem_type(i, req.memoryTypeBits, req.size);
        if (type == UINT32_MAX) break;
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        mai.allocationSize = req.size;
        mai.memoryTypeIndex = type;
        ar = vkAllocateMemory(i.dev, &mai, nullptr, &b->mem);
        if (ar == VK_SUCCESS) break;
        // poison only on true exhaustion; a per-allocation cap rejection must
        // not blind every later pick to the heap's real headroom
        uint32_t hidx = i.mem_props.memoryTypes[type].heapIndex;
        if (hidx < i.heap_budget.size() &&
            req.size > i.heap_budget[hidx] - i.heap_used[hidx])
            i.heap_budget[hidx] = i.heap_used[hidx];
    }
    if ((type == UINT32_MAX || ar != VK_SUCCESS) && vram_only) {
        vkDestroyBuffer(i.dev, b->buf, nullptr);
        delete b;
        return Buffer{};
    }
    if (type == UINT32_MAX || ar != VK_SUCCESS) {
        // VRAM exhausted: mirror in host memory (GPU reads via the GGTT sysmem
        // window). Fresh GTT allocations fail inside a loaded process (RADV,
        // docs/BAR_GTT_EGPU.md), so the mirror sub-allocates from the
        // init-time spill pool; non-sparse VkBuffers cannot legally multi-bind
        // disjoint memory, so each pool piece is its own VkBuffer resolved
        // through chunks[].
        vkDestroyBuffer(i.dev, b->buf, nullptr);
        delete b;
        std::fprintf(stderr, "strata-vk: alloc_device %llu -> sysmem mirror\n",
                     (unsigned long long)bytes);
        std::fflush(stderr);
        BufferImpl* top = new BufferImpl;
        top->size = bytes;
        Buffer r;
        r.handle = top;
        r.ptr = nullptr;
        r.bytes = bytes;
        r.chunks = std::make_shared<std::vector<void*>>();
        const VkDeviceSize piece = std::min<VkDeviceSize>(bytes, 128ull << 20);
        r.stride = piece;
        std::vector<BufferImpl*> subs;
        bool ok = true;
        for (VkDeviceSize off = 0; off < bytes && ok; off += piece) {
            const VkDeviceSize plen = std::min<VkDeviceSize>(bytes - off, piece);
            BufferImpl* cb = new BufferImpl;
            cb->size = plen;
            VkBufferCreateInfo cbu{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
            cbu.size = plen;
            cbu.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                        VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT |
                        VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                        VK_BUFFER_USAGE_TRANSFER_DST_BIT;
            cbu.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
            if (vkCreateBuffer(i.dev, &cbu, nullptr, &cb->buf) != VK_SUCCESS) {
                delete cb;
                ok = false;
                break;
            }
            VkMemoryRequirements creq;
            vkGetBufferMemoryRequirements(i.dev, cb->buf, &creq);
            const VkDeviceSize aligned = creq.alignment ? creq.alignment : 1;
            bool pool_ok = false;
            if (!i.spill_pools.empty()) {
                for (size_t pi = 0; pi < i.spill_pools.size() && !pool_ok; ++pi) {
                    const VkDeviceSize aligned_used =
                        (i.spill_used[pi] + aligned - 1) / aligned * aligned;
                    if (aligned_used + creq.size > i.spill_pools[pi]->alloc_size) continue;
                    cb->mem = i.spill_pools[pi]->mem;
                    cb->pool_sub = true;
                    cb->alloc_size = plen;
                    cb->mem_type = i.spill_pools[pi]->mem_type;
                    if (vkBindBufferMemory(i.dev, cb->buf, cb->mem, aligned_used) != VK_SUCCESS) {
                        vkDestroyBuffer(i.dev, cb->buf, nullptr);
                        delete cb;
                        ok = false;
                        break;
                    }
                    i.spill_used[pi] = aligned_used + creq.size;
                    subs.push_back(cb);
                    pool_ok = true;
                }
                if (pool_ok) continue;
            }
            VkMemoryAllocateInfo cmai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
            cmai.allocationSize = creq.size;
            cmai.memoryTypeIndex = pick_mem_type(i, creq.memoryTypeBits, creq.size);
            if (cmai.memoryTypeIndex == UINT32_MAX) {
                vkDestroyBuffer(i.dev, cb->buf, nullptr);
                delete cb;
                ok = false;
                break;
            }
            if (vkAllocateMemory(i.dev, &cmai, nullptr, &cb->mem) != VK_SUCCESS ||
                vkBindBufferMemory(i.dev, cb->buf, cb->mem, 0) != VK_SUCCESS) {
                vkDestroyBuffer(i.dev, cb->buf, nullptr);
                delete cb;
                ok = false;
                break;
            }
            cb->alloc_size = creq.size;
            cb->mem_type = cmai.memoryTypeIndex;
            {
                uint32_t ch = i.mem_props.memoryTypes[cmai.memoryTypeIndex].heapIndex;
                if (ch < i.heap_used.size()) i.heap_used[ch] += creq.size;
            }
            subs.push_back(cb);
        }
        if (ok) {
            // zero via GPU fill so the alloc_device contract holds
            VkCommandBufferAllocateInfo cai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
            cai.commandPool = i.pool;
            cai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
            cai.commandBufferCount = 1;
            VkCommandBuffer zcb;
            vk_check(vkAllocateCommandBuffers(i.dev, &cai, &zcb), "mirror zero cb");
            VkCommandBufferBeginInfo zbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
            zbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
            vk_check(vkBeginCommandBuffer(zcb, &zbi), "mirror zero begin");
            for (auto* cb : subs)
                vkCmdFillBuffer(zcb, cb->buf, 0, VK_WHOLE_SIZE, 0);
            vk_check(vkEndCommandBuffer(zcb), "mirror zero end");
            VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
            VkFence zf;
            vk_check(vkCreateFence(i.dev, &fci, nullptr, &zf), "mirror zero fence");
            VkSubmitInfo zsi{VK_STRUCTURE_TYPE_SUBMIT_INFO};
            zsi.commandBufferCount = 1;
            zsi.pCommandBuffers = &zcb;
            vk_check(vkQueueSubmit(i.queue, 1, &zsi, zf), "mirror zero submit");
            vk_check(vkWaitForFences(i.dev, 1, &zf, VK_TRUE, UINT64_MAX), "mirror zero wait");
            vkDestroyFence(i.dev, zf, nullptr);
            vkFreeCommandBuffers(i.dev, i.pool, 1, &zcb);
            for (auto* cb : subs) {
                top->subs.push_back(cb);
                impl_->bufs.push_back(cb);
                r.chunks->push_back(cb);
            }
            std::fprintf(stderr,
                         "strata-vk: alloc_device %llu bytes -> host mirror in %llu pieces\n",
                         (unsigned long long)bytes, (unsigned long long)subs.size());
            std::fflush(stderr);
            return r;
        }
        for (auto* cb : subs) {
            if (cb->buf) vkDestroyBuffer(i.dev, cb->buf, nullptr);
            if (cb->mem) vkFreeMemory(i.dev, cb->mem, nullptr);
            if (cb->mem_type != UINT32_MAX) {
                uint32_t ch = i.mem_props.memoryTypes[cb->mem_type].heapIndex;
                if (ch < i.heap_used.size())
                    i.heap_used[ch] =
                        (i.heap_used[ch] > cb->alloc_size) ? i.heap_used[ch] - cb->alloc_size : 0;
            }
            auto it = std::find(i.bufs.begin(), i.bufs.end(), cb);
            if (it != i.bufs.end()) i.bufs.erase(it);
            delete cb;
        }
        delete top;
        fatal("memory", "device-local heap exhausted and host mirror refused");
    }
    const VkResult br = vkBindBufferMemory(i.dev, b->buf, b->mem, 0);
    if (vram_only && oom(br)) {
        vkFreeMemory(i.dev, b->mem, nullptr);
        vkDestroyBuffer(i.dev, b->buf, nullptr);
        delete b;
        return Buffer{};
    }
    vk_check(br, "alloc_device bind");
    b->alloc_size = req.size;
    b->mem_type = type;
    {
        uint32_t hidx = i.mem_props.memoryTypes[type].heapIndex;
        if (hidx < i.heap_used.size()) i.heap_used[hidx] += req.size;
    }
    // zero via GPU fill (buffer is unmappable)
    {
        VkCommandBufferAllocateInfo cai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        cai.commandPool = i.pool;
        cai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        cai.commandBufferCount = 1;
        VkCommandBuffer cb;
        vk_check(vkAllocateCommandBuffers(i.dev, &cai, &cb), "alloc_device cb");
        VkCommandBufferBeginInfo cbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        cbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        vk_check(vkBeginCommandBuffer(cb, &cbi), "alloc_device begin");
        vkCmdFillBuffer(cb, b->buf, 0, VK_WHOLE_SIZE, 0);
        vk_check(vkEndCommandBuffer(cb), "alloc_device end");
        VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        VkFence f;
        vk_check(vkCreateFence(i.dev, &fci, nullptr, &f), "alloc_device fence");
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cb;
        vk_check(vkQueueSubmit(i.queue, 1, &si, f), "alloc_device submit");
        vk_check(vkWaitForFences(i.dev, 1, &f, VK_TRUE, UINT64_MAX), "alloc_device wait");
        vkDestroyFence(i.dev, f, nullptr);
        vkFreeCommandBuffers(i.dev, i.pool, 1, &cb);
    }
    i.bufs.push_back(b);
    allocated_ += bytes;
    std::fprintf(stderr, "strata-vk: alloc_device %llu bytes -> heap %u (h0 used=%llu)\n",
                 (unsigned long long)bytes,
                 i.mem_props.memoryTypes[type].heapIndex,
                 (unsigned long long)i.heap_used[i.mem_props.memoryTypes[type].heapIndex]);
    std::fflush(stderr);
    Buffer r; r.handle = b; r.ptr = nullptr; r.bytes = bytes;
    return r;
}

Buffer Context::wrap(void* page_aligned, size_t bytes) { return wrap(page_aligned, bytes, 0); }

Buffer Context::wrap(void* page_aligned, size_t bytes, size_t max_span) {
    Impl& i = *impl_;
    Buffer r;
    const uint64_t pg = i.host_import_align;
    const uint64_t need_align = pg ? pg : 4096;
    const bool aligned = ((uintptr_t)page_aligned % need_align) == 0;
    // On small-BAR dGPUs the host-import path device-losts ANV (latching the
    // device dead), so prefer the DEVICE_LOCAL staged upload whenever a pure
    // DEVICE_LOCAL heap exists and the wrap is big enough to matter.
    const bool dl_first = has_pure_device_local(i) && bytes >= (64ull << 20);
    if (aligned && i.get_mem_host_ptr_props && !i.host_import_broken && !dl_first) {
        // VK_EXT_external_memory_host zero-copy import.
        const uint64_t span = (max_span && (size_t)max_span < bytes) ? (size_t)max_span : bytes;
        const uint64_t hw = i.max_storage_range ? i.max_storage_range : ~0ull;
        const uint64_t cap = std::min<uint64_t>(span, hw);
        const uint64_t ovlp = std::min<uint64_t>(cap / 4, 256ull << 20);  // Metal-style chunk overlap
        const uint64_t n_chunks = (bytes + cap - 1) / cap;
        BufferImpl* top = new BufferImpl;
        top->size = bytes;
        r.handle = top; r.ptr = page_aligned; r.bytes = bytes;
        r.chunks = std::make_shared<std::vector<void*>>();
        r.stride = cap;
        for (uint64_t c = 0; c < n_chunks; ++c) {
            const uint64_t coff = c * cap;
            const uint64_t clen = std::min<uint64_t>(bytes - coff, cap + (c + 1 < n_chunks ? ovlp : 0));
            uint8_t* cp = (uint8_t*)page_aligned + coff;
            VkMemoryHostPointerPropertiesEXT hp{VK_STRUCTURE_TYPE_MEMORY_HOST_POINTER_PROPERTIES_EXT};
            VkResult hr = i.get_mem_host_ptr_props(
                i.dev, VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT, cp, &hp);
            if (hr != VK_SUCCESS || !hp.memoryTypeBits) {
                std::fprintf(stderr, "strata-vk: wrap(): host-ptr props hr=%d mtb=0x%x\n",
                             (int)hr, (unsigned)hp.memoryTypeBits);
                delete top; goto staged;
            }
            int32_t mti = (int32_t)pick_mem_type(i, hp.memoryTypeBits, clen);
            if (mti < 0) {
                std::fprintf(stderr, "strata-vk: wrap(): host-import mtb=0x%x clen=%llu -> no fitting type\n",
                             (unsigned)hp.memoryTypeBits, (unsigned long long)clen);
                delete top; goto staged;
            }
            BufferImpl* b = new BufferImpl;
            b->size = clen;
            b->imported = true;
            VkExternalMemoryBufferCreateInfo emb{VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO};
            emb.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT;
            VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
            bci.pNext = &emb;
            bci.size = clen;
            bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT;
            if (vkCreateBuffer(i.dev, &bci, nullptr, &b->buf) != VK_SUCCESS) {
                std::fprintf(stderr, "strata-vk: wrap(): import vkCreateBuffer failed clen=%llu\n",
                             (unsigned long long)clen);
                delete b; delete top; goto staged;
            }
            VkImportMemoryHostPointerInfoEXT imp{VK_STRUCTURE_TYPE_IMPORT_MEMORY_HOST_POINTER_INFO_EXT};
            imp.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT;
            imp.pHostPointer = cp;
            VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
            mai.pNext = &imp;
            mai.allocationSize = clen;
            mai.memoryTypeIndex = (uint32_t)mti;
            VkResult ir = vkAllocateMemory(i.dev, &mai, nullptr, &b->mem);
            if (ir != VK_SUCCESS ||
                vkBindBufferMemory(i.dev, b->buf, b->mem, 0) != VK_SUCCESS) {
                std::fprintf(stderr, "strata-vk: wrap(): import alloc clen=%llu type=%u -> %d\n",
                             (unsigned long long)clen, (unsigned)mti, (int)ir);
                vkDestroyBuffer(i.dev, b->buf, nullptr);
                delete b; delete top; goto staged;
            }
            b->mapped = cp;
            b->alloc_size = clen;
            b->mem_type = (uint32_t)mti;
            {
                uint32_t h = i.mem_props.memoryTypes[mti].heapIndex;
                if (h < i.heap_used.size()) i.heap_used[h] += clen;
            }
            top->subs.push_back(b);
            impl_->bufs.push_back(b);
            r.chunks->push_back(b);
        }
        return r;
    }
staged:
    {
        static bool warned = false;
        if (!warned) {
            std::fprintf(stderr,
                         "strata-vk: wrap(): host-import unavailable (aligned=%d fn=%p align=%llu); staging via alloc\n",
                         (int)aligned, (void*)i.get_mem_host_ptr_props,
                         (unsigned long long)pg);
            warned = true;
        }
        // dGPU path: model sections are write-once. Keep the section in VRAM
        // and upload it through a small HOST_VISIBLE staging buffer instead of
        // mirroring the whole thing in system memory. A binding covers one
        // chunk only, so a tensor that runs past its chunk's end reads zeros
        // there (robustBufferAccess): the first attempt is the whole section
        // as one buffer whenever the device can bind it (the BF16 unembed is
        // 922 MB; a 512 MiB grid cut it and zeroed vocab ids >= 80837 on an
        // RTX 5060 Ti). The chunk cap then retries smaller when a chunk no
        // longer fits the VRAM watermark near the reserve boundary; a smaller
        // grid keeps every chunk a single legal allocation (non-sparse
        // buffers cannot multi-bind disjoint memory).
        if (dl_first) {
            const uint64_t span =
                (max_span && (size_t)max_span < bytes) ? (size_t)max_span : bytes;
            const uint64_t hw = i.max_storage_range ? i.max_storage_range : ~0ull;
            const uint64_t caps[5] = {
                span == bytes && bytes <= hw ? bytes : 0,
                std::min<uint64_t>({span, hw, 512ull << 20}),
                std::min<uint64_t>({128ull << 20, hw}),
                std::min<uint64_t>({64ull << 20, hw}),
                std::min<uint64_t>({32ull << 20, hw}),
            };
            for (unsigned cap_i = 0; cap_i < 5; ++cap_i) {
            const uint64_t cap = caps[cap_i];
            if (cap < (8ull << 20) || (cap_i == 1 && cap == caps[0])) continue;
            const uint64_t ovlp = std::min<uint64_t>(16ull << 20, cap / 8);  // straddle overlap
            const uint64_t n_chunks = (bytes + cap - 1) / cap;
            BufferImpl* top = new BufferImpl;
            top->size = bytes;
            r.handle = top; r.ptr = page_aligned; r.bytes = bytes;
            r.chunks = std::make_shared<std::vector<void*>>();
            r.stride = cap;

            const VkDeviceSize stage = std::min<VkDeviceSize>(64ull << 20, (VkDeviceSize)cap);
            Buffer staging{};
            VkCommandBuffer ucb = VK_NULL_HANDLE;
            VkFence ufence = VK_NULL_HANDLE;
            auto cleanup_up = [&]() {
                if (ucb) vkFreeCommandBuffers(i.dev, i.pool, 1, &ucb);
                if (ufence) vkDestroyFence(i.dev, ufence, nullptr);
                if (staging.handle) free(staging);
            };
            bool ok = true;
            bool retry_smaller = false;
            // The byte offset where DEVICE_LOCAL ran out: every chunk at or
            // past it places in the HOST_VISIBLE heap, in this grid and in
            // any smaller retry, so the VRAM overflow lands in GTT on
            // purpose instead of tripping the whole-section mirror (a
            // >2 GiB single GTT BO that cannot place on this stack).
            uint64_t host_from_off = ~0ull;
            for (uint64_t c = 0; c < n_chunks && ok; ++c) {
                const uint64_t coff = c * cap;
                const uint64_t clen = std::min<uint64_t>(
                    bytes - coff, cap + (c + 1 < n_chunks ? ovlp : 0));
                uint8_t* cp = (uint8_t*)page_aligned + coff;
                std::fprintf(stderr, "strata-vk: dl-wrap chunk %llu/%llu clen=%llu\n",
                             (unsigned long long)c, (unsigned long long)n_chunks,
                             (unsigned long long)clen);
                std::fflush(stderr);
                BufferImpl* b = new BufferImpl;
                b->size = clen;
                VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
                bci.size = clen;
                bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                            VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT |
                            VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                            VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
                bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
                if (vkCreateBuffer(i.dev, &bci, nullptr, &b->buf) != VK_SUCCESS) {
                    delete b; ok = false; retry_smaller = cap_i == 0; break;
                }
                VkMemoryRequirements req;
                vkGetBufferMemoryRequirements(i.dev, b->buf, &req);
                uint32_t t = (host_from_off != ~0ull && coff >= host_from_off)
                    ? UINT32_MAX
                    : pick_dl_mem_type(i, req.memoryTypeBits, req.size);
                if (t == UINT32_MAX) {
                    if (cap_i == 0) {
                        // The whole section does not fit the VRAM left: use the
                        // chunk grid, which places only its overflow on the host.
                        vkDestroyBuffer(i.dev, b->buf, nullptr);
                        delete b;
                        retry_smaller = true;
                        break;
                    }
                    // Reserve boundary: the remaining VRAM watermark cannot
                    // take another DEVICE_LOCAL chunk. Place this chunk in the
                    // HOST_VISIBLE heap instead: still one legal allocation,
                    // host mapped and filled by a plain copy (no staging
                    // upload). The old path retried the grid smaller and then
                    // fell back to a whole-section host mirror, which on this
                    // stack is impossible (>2 GiB single GTT BO, RADV
                    // GFX1201) and aborted the load 2 runs in 8.
                    if (host_from_off == ~0ull) host_from_off = coff;
                    t = pick_mem_type(i, req.memoryTypeBits, req.size);
                    if (t == UINT32_MAX) {
                        // GTT full for this piece too: shrink the grid; the
                        // marker keeps the overflow on the host side.
                        retry_smaller = true;
                        break;
                    }
                    VkMemoryAllocateInfo hmai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
                    hmai.allocationSize = req.size;
                    hmai.memoryTypeIndex = t;
                    // Transient GTT pressure (a just-exited process's host
                    // pages still draining, or spill-pool units releasing)
                    // refuses a big HOST_VISIBLE piece for seconds at a time;
                    // the boundary chunk is the whole section's lifeline, so
                    // drain-retry like Context::alloc does before giving up.
                    VkResult har = VK_ERROR_OUT_OF_DEVICE_MEMORY;
                    bool bound_ = false;
                    for (int drain_ = 0; drain_ < 30 && !bound_; ++drain_) {
                        if (drain_ > 0) {
                            std::fprintf(stderr,
                                         "strata-vk: dl-wrap host chunk %llu bytes:"
                                         " GTT busy, drain retry %d/30\n",
                                         (unsigned long long)req.size, drain_);
                            std::fflush(stderr);
                            sleep(4);
                            for (uint32_t hb_ = 0;
                                 hb_ < i.heap_budget.size() &&
                                 hb_ < i.mem_props.memoryHeapCount; ++hb_)
                                i.heap_budget[hb_] =
                                    i.mem_props.memoryHeaps[hb_].size;
                        }
                        har = vkAllocateMemory(i.dev, &hmai, nullptr, &b->mem);
                        if (har == VK_SUCCESS &&
                            vkBindBufferMemory(i.dev, b->buf, b->mem, 0) ==
                                VK_SUCCESS) {
                            bound_ = true;
                            break;
                        }
                        if (b->mem) {
                            vkFreeMemory(i.dev, b->mem, nullptr);
                            b->mem = VK_NULL_HANDLE;
                        }
                    }
                    if (!bound_) {
                        std::fprintf(stderr,
                                     "strata-vk: dl-wrap chunk host placement FAILED ar=%d type=%u req=%llu\n",
                                     (int)har, t, (unsigned long long)req.size);

        // Telemetry (w7S): live heap state on every host-side tier failure.
        {
            std::fprintf(stderr, "strata-vk: heaps at refusal:");
            for (uint32_t hb_ = 0; hb_ < i.mem_props.memoryHeapCount; ++hb_) {
                uint32_t fl_ = 0;
                for (uint32_t mt_ = 0; mt_ < i.mem_props.memoryTypeCount; ++mt_)
                    if (i.mem_props.memoryTypes[mt_].heapIndex == hb_)
                        fl_ |= i.mem_props.memoryTypes[mt_].propertyFlags;
                std::fprintf(stderr,
                             " heap%u used=%llu budget=%llu flags=0x%x",
                             hb_,
                             hb_ < i.heap_used.size()
                                 ? (unsigned long long)i.heap_used[hb_] : 0ull,
                             hb_ < i.heap_budget.size()
                                 ? (unsigned long long)i.heap_budget[hb_] : 0ull,
                             fl_);
            }
            std::fprintf(stderr, "\n");
            std::fflush(stderr);
        }
                        std::fflush(stderr);
                        if (b->mem) vkFreeMemory(i.dev, b->mem, nullptr);
                        vkDestroyBuffer(i.dev, b->buf, nullptr);
                        delete b;
                        ok = false;
                        break;
                    }
                    b->alloc_size = req.size;
                    b->mem_type = t;
                    {
                        uint32_t h = i.mem_props.memoryTypes[t].heapIndex;
                        if (h < i.heap_used.size()) i.heap_used[h] += req.size;
                    }
                    vk_check(vkMapMemory(i.dev, b->mem, 0, clen, 0, &b->mapped),
                             "vkMapMemory");
                    std::memcpy(b->mapped, cp, clen);
                    top->subs.push_back(b);
                    impl_->bufs.push_back(b);
                    r.chunks->push_back(b);
                    continue;
                } else {
                    VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
                    mai.allocationSize = req.size;
                    mai.memoryTypeIndex = t;
                    VkResult ar = vkAllocateMemory(i.dev, &mai, nullptr, &b->mem);
                    if ((ar != VK_SUCCESS ||
                        vkBindBufferMemory(i.dev, b->buf, b->mem, 0) != VK_SUCCESS)) {
                        uint32_t hh = (t != UINT32_MAX) ? i.mem_props.memoryTypes[t].heapIndex : 999u;
                        std::fprintf(stderr,
                                     "strata-vk: dl-wrap chunk alloc FAILED ar=%d type=%u heap=%u used=%llu budget=%llu req=%llu\n",
                                     (int)ar, t, hh,
                                     (unsigned long long)(hh < i.heap_used.size() ? i.heap_used[hh] : 0),
                                     (unsigned long long)(hh < i.heap_budget.size() ? i.heap_budget[hh] : 0),
                                     (unsigned long long)req.size);
                        std::fflush(stderr);
                        if (b->mem) {
                            vkFreeMemory(i.dev, b->mem, nullptr);
                            // alloc succeeded but bind failed: release clears
                            // ownership so the HOST fallback below cannot
                            // re-free this handle (wB4 review).
                            b->mem = VK_NULL_HANDLE;
                        }
                        if (cap_i == 0) {   // as above: the chunk grid, never a whole-Section host buffer
                            vkDestroyBuffer(i.dev, b->buf, nullptr);
                            delete b;
                            retry_smaller = true;
                            break;
                        }
                        if (host_from_off == ~0ull) host_from_off = coff;
                        // Reserve boundary reached mid-grid: place this chunk
                        // in the HOST_VISIBLE heap instead of failing the
                        // section; a GTT refusal here shrinks the grid with
                        // the marker kept.
                        uint32_t ht = pick_mem_type(i, req.memoryTypeBits, req.size);
                        if (ht != UINT32_MAX) {
                            VkMemoryAllocateInfo hmai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
                            hmai.allocationSize = req.size;
                            hmai.memoryTypeIndex = ht;
                            if (vkAllocateMemory(i.dev, &hmai, nullptr, &b->mem) == VK_SUCCESS &&
                                vkBindBufferMemory(i.dev, b->buf, b->mem, 0) == VK_SUCCESS) {
                                b->alloc_size = req.size;
                                b->mem_type = ht;
                                uint32_t h2 = i.mem_props.memoryTypes[ht].heapIndex;
                                if (h2 < i.heap_used.size()) i.heap_used[h2] += req.size;
                                vk_check(vkMapMemory(i.dev, b->mem, 0, clen, 0, &b->mapped),
                                         "vkMapMemory");
                                std::memcpy(b->mapped, cp, clen);
                                top->subs.push_back(b);
                                impl_->bufs.push_back(b);
                                r.chunks->push_back(b);
                                continue;
                            }
                        }
                        std::fprintf(stderr,
                                     "strata-vk: dl-wrap host fallback exhausted req=%llu\n",
                                     (unsigned long long)req.size);

        // Telemetry (w7S): live heap state on every host-side tier failure.
        {
            std::fprintf(stderr, "strata-vk: heaps at refusal:");
            for (uint32_t hb_ = 0; hb_ < i.mem_props.memoryHeapCount; ++hb_) {
                uint32_t fl_ = 0;
                for (uint32_t mt_ = 0; mt_ < i.mem_props.memoryTypeCount; ++mt_)
                    if (i.mem_props.memoryTypes[mt_].heapIndex == hb_)
                        fl_ |= i.mem_props.memoryTypes[mt_].propertyFlags;
                std::fprintf(stderr,
                             " heap%u used=%llu budget=%llu flags=0x%x",
                             hb_,
                             hb_ < i.heap_used.size()
                                 ? (unsigned long long)i.heap_used[hb_] : 0ull,
                             hb_ < i.heap_budget.size()
                                 ? (unsigned long long)i.heap_budget[hb_] : 0ull,
                             fl_);
            }
            std::fprintf(stderr, "\n");
            std::fflush(stderr);
        }
                        if (b->mem) {
                            vkFreeMemory(i.dev, b->mem, nullptr);
                            b->mem = VK_NULL_HANDLE;
                        }
                        vkDestroyBuffer(i.dev, b->buf, nullptr);
                        delete b;
                        retry_smaller = true;
                        break;
                    }
                    b->alloc_size = req.size;
                    b->mem_type = t;
                    {
                        uint32_t h = i.mem_props.memoryTypes[t].heapIndex;
                        if (h < i.heap_used.size()) i.heap_used[h] += req.size;
                    }
                }
                if (!staging.handle) {
                    staging = alloc((size_t)std::min<VkDeviceSize>(stage, clen));
                    VkCommandBufferAllocateInfo cai{
                        VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
                    cai.commandPool = i.pool;
                    cai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
                    cai.commandBufferCount = 1;
                    vk_check(vkAllocateCommandBuffers(i.dev, &cai, &ucb),
                             "vkAllocateCommandBuffers");
                    VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
                    vk_check(vkCreateFence(i.dev, &fci, nullptr, &ufence),
                             "vkCreateFence");
                }
                BufferImpl* st = (BufferImpl*)staging.handle;
                std::fprintf(stderr, "strata-vk: dl-wrap chunk %llu type=%u staged, uploading\n",
                             (unsigned long long)c, t);
                std::fflush(stderr);
                for (VkDeviceSize off = 0; off < clen; off += st->size) {
                    VkDeviceSize n =
                        std::min<VkDeviceSize>((VkDeviceSize)st->size, clen - off);
                    std::memcpy(st->mapped, cp + off, n);
                    VkCommandBufferBeginInfo bi2{
                        VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
                    bi2.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
                    vk_check(vkBeginCommandBuffer(ucb, &bi2), "vkBeginCommandBuffer");
                    VkBufferCopy reg{0, off, n};
                    vkCmdCopyBuffer(ucb, st->buf, b->buf, 1, &reg);
                    vk_check(vkEndCommandBuffer(ucb), "vkEndCommandBuffer");
                    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
                    si.commandBufferCount = 1;
                    si.pCommandBuffers = &ucb;
                    vk_check(vkQueueSubmit(i.queue, 1, &si, ufence), "vkQueueSubmit");
                    vk_check(vkWaitForFences(i.dev, 1, &ufence, VK_TRUE, UINT64_MAX),
                             "vkWaitForFences");
                    vk_check(vkResetFences(i.dev, 1, &ufence), "vkResetFences");
                    vk_check(vkResetCommandBuffer(ucb, 0), "vkResetCommandBuffer");
                }
                top->subs.push_back(b);
                impl_->bufs.push_back(b);
                r.chunks->push_back(b);
            }
            cleanup_up();
            if (ok && r.chunks && r.chunks->size() == (size_t)n_chunks) return r;
            // partial failure: drop what was made; a boundary retry goes one
            // cap smaller, anything else falls back to sysmem staging
            for (BufferImpl* sb : top->subs) {
                if (sb->buf) vkDestroyBuffer(i.dev, sb->buf, nullptr);
                if (sb->mem) vkFreeMemory(i.dev, sb->mem, nullptr);
                for (auto em : sb->extra_mems)
                    if (em) vkFreeMemory(i.dev, em, nullptr);
                if (sb->mem_type != UINT32_MAX) {
                    uint32_t h = i.mem_props.memoryTypes[sb->mem_type].heapIndex;
                    if (h < i.heap_used.size())
                        i.heap_used[h] =
                            (i.heap_used[h] > sb->alloc_size)
                                ? i.heap_used[h] - sb->alloc_size
                                : 0;
                }
                auto it = std::find(i.bufs.begin(), i.bufs.end(), sb);
                if (it != i.bufs.end()) i.bufs.erase(it);
                delete sb;
            }
            delete top;
            r = Buffer{};
            if (!retry_smaller) break;
            }  // cap retry loop
        }
        Buffer a = alloc(bytes);
        if (a.ptr == nullptr && a.chunks && !a.chunks->empty()) {
            // Piece-grid result: no contiguous ptr. Fill each mapped piece
            // from its slice of the source mapping.
            uint64_t off = 0;
            for (void* piece : *a.chunks) {
                auto* pb = (BufferImpl*)piece;
                const uint64_t take =
                    std::min<uint64_t>(pb->size, bytes - off);
                std::memcpy(pb->mapped, (const uint8_t*)page_aligned + off, take);
                off += take;
            }
            return a;
        }
        std::memcpy(a.ptr, page_aligned, bytes);
        return a;
    }
}

Buffer Context::wrap_ranges(void* page_aligned,
                            const std::vector<std::pair<size_t, size_t>>& ranges) {
    // Same staged fallback: concatenate the ranges into one buffer. The
    // bindings stay relative to the original base pointer — callers bind by
    // offset, so Phase 2 will keep per-range buffers sharing the wrap's base
    // addressing once host-import lands.
    size_t total = 0;
    for (auto& r : ranges) total += r.second - r.first;
    Buffer b = alloc(total ? total : 4096);
    uint8_t* dst = (uint8_t*)b.ptr;
    size_t at = 0;
    for (auto& r : ranges) {
        std::memcpy(dst + at, (const uint8_t*)page_aligned + r.first, r.second - r.first);
        at += r.second - r.first;
    }
    return b;
}

size_t Buffer::span_at(size_t off) const {
    const BufferImpl* b = (const BufferImpl*)handle;
    size_t local = off;
    if (chunks && !chunks->empty()) {   // the chunk run_graph's resolve() binds for this offset
        size_t idx = stride ? off / stride : 0;
        if (idx >= chunks->size()) idx = chunks->size() - 1;
        b = (const BufferImpl*)(*chunks)[idx];
        local = off - idx * stride;
    }
    return b && b->size > local ? b->size - local : 0;
}

void Context::free(Buffer& b) {
    if (!b.handle) return;
    Impl& i = *impl_;
    if (i.tapes_in_flight) fatal("free", "a submitted tape has not been waited");
    drop_dset_cache(i);
    BufferImpl* bi = (BufferImpl*)b.handle;
    for (BufferImpl* sub : bi->subs) {
        if (sub->buf) vkDestroyBuffer(i.dev, sub->buf, nullptr);
        if (sub->mem) vkFreeMemory(i.dev, sub->mem, nullptr);
        if (sub->mem_type != UINT32_MAX) {
            uint32_t h = i.mem_props.memoryTypes[sub->mem_type].heapIndex;
            if (h < i.heap_used.size())
                i.heap_used[h] =
                    (i.heap_used[h] > sub->alloc_size) ? i.heap_used[h] - sub->alloc_size : 0;
        }
        auto sit = std::find(i.bufs.begin(), i.bufs.end(), sub);
        if (sit != i.bufs.end()) i.bufs.erase(sit);
        delete sub;
    }
    bi->subs.clear();
    if (bi->buf) vkDestroyBuffer(i.dev, bi->buf, nullptr);
    if (bi->mem && !bi->pool_sub) vkFreeMemory(i.dev, bi->mem, nullptr);
    else if (bi->mapped && !bi->subs.empty()) ::free(bi->mapped);
    for (auto m : bi->extra_mems)
        if (m) vkFreeMemory(i.dev, m, nullptr);
    bi->extra_mems.clear();
    if (bi->mem_type != UINT32_MAX && !bi->pool_sub) {
        uint32_t h = i.mem_props.memoryTypes[bi->mem_type].heapIndex;
        if (h < i.heap_used.size())
            i.heap_used[h] =
                (i.heap_used[h] > bi->alloc_size) ? i.heap_used[h] - bi->alloc_size : 0;
    }
    allocated_ -= b.bytes;
    auto it = std::find(i.bufs.begin(), i.bufs.end(), bi);
    if (it != i.bufs.end()) i.bufs.erase(it);
    delete bi;
    b.handle = nullptr; b.ptr = nullptr; b.bytes = 0;
}

void Context::transfer(const std::vector<Transfer>& ops) {
    Impl& i = *impl_;
    std::vector<const Transfer*> gpu;
    size_t staged = 0;
    for (const Transfer& t : ops) {
        uint8_t* d = t.dst ? (uint8_t*)t.dst->ptr : nullptr;
        const uint8_t* s = t.src ? (const uint8_t*)t.src->ptr : nullptr;
        if ((t.dst && !d) || (t.src && !s)) {
            gpu.push_back(&t);
            if (t.kind == Transfer::Read || t.kind == Transfer::Write) staged += t.n;
            continue;
        }
        switch (t.kind) {
            case Transfer::Zero: std::memset(d + t.dst_off, 0, t.n); break;
            case Transfer::Copy: std::memcpy(d + t.dst_off, s + t.src_off, t.n); break;
            case Transfer::Read: std::memcpy(t.host_dst, s + t.src_off, t.n); break;
            case Transfer::Write: std::memcpy(d + t.dst_off, t.host_src, t.n); break;
        }
    }
    if (gpu.empty()) return;

    const bool own_stage = staged > xfer_stage_.bytes;
    Buffer stage = own_stage ? alloc(staged) : xfer_stage_;
    // Chunked buffers (host mirror, split wrap) are one VkBuffer per piece; walk
    // [off, off+n) piece by piece with the same index rule as run_graph's resolve.
    auto piece = [](const Buffer* b, size_t off, VkBuffer& vb, VkDeviceSize& local) -> size_t {
        const BufferImpl* bi = (const BufferImpl*)b->handle;
        local = off;
        if (b->chunks && !b->chunks->empty()) {
            size_t idx = b->stride ? off / b->stride : 0;
            if (idx >= b->chunks->size()) idx = b->chunks->size() - 1;
            bi = (const BufferImpl*)(*b->chunks)[idx];
            local = off - idx * b->stride;
        }
        vb = bi->buf;
        return bi->size > local ? (size_t)(bi->size - local) : 0;
    };
    // The stage can come back as chunked mapped pieces (ptr == nullptr) when
    // the staging alloc fell to the piece grid: copy host data through each
    // piece's own mapping with the same index rule as `piece` (wB4 review).
    auto stage_rw = [&](bool to_stage, size_t at, const void* host, size_t n) {
        size_t done = 0;
        while (done < n) {
            uint8_t* base;
            size_t avail = n - done;
            if (stage.ptr) {
                base = (uint8_t*)stage.ptr + at + done;
            } else {
                size_t idx = stage.stride ? (at + done) / stage.stride : 0;
                BufferImpl* pi = (BufferImpl*)(*stage.chunks)[idx];
                size_t local = (at + done) - idx * stage.stride;
                base = (uint8_t*)pi->mapped + local;
                avail = std::min(avail, (size_t)pi->size - local);
            }
            if (to_stage)
                std::memcpy(base, (const uint8_t*)host + done, avail);
            else
                std::memcpy((uint8_t*)host + done, base, avail);
            done += avail;
        }
    };

    VkCommandBuffer cb;
    VkCommandBufferAllocateInfo cai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    cai.commandPool = i.pool;
    cai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cai.commandBufferCount = 1;
    vk_check(vkAllocateCommandBuffers(i.dev, &cai, &cb), "transfer cb");
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vk_check(vkBeginCommandBuffer(cb, &bi), "transfer begin");
    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    mb.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
    vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0,
                         1, &mb, 0, nullptr, 0, nullptr);
    // src == nullptr zero-fills dst
    auto emit = [&](const Buffer* dst, size_t doff, const Buffer* src, size_t soff, size_t n) {
        while (n) {
            VkBuffer db, sbuf = VK_NULL_HANDLE;
            VkDeviceSize dl, sl = 0;
            size_t take = std::min(n, piece(dst, doff, db, dl));
            if (src) take = std::min(take, piece(src, soff, sbuf, sl));
            if (!take) fatal("transfer", "range runs past the end of a buffer");
            if (src) {
                VkBufferCopy r{sl, dl, take};
                vkCmdCopyBuffer(cb, sbuf, db, 1, &r);
            } else {
                if ((dl | take) & 3) fatal("transfer", "zero needs 4-byte alignment");
                vkCmdFillBuffer(cb, db, dl, take, 0);
            }
            n -= take; doff += take; soff += take;
        }
    };
    size_t at = 0;
    for (const Transfer* t : gpu) {
        switch (t->kind) {
            case Transfer::Zero: emit(t->dst, t->dst_off, nullptr, 0, t->n); break;
            case Transfer::Copy: emit(t->dst, t->dst_off, t->src, t->src_off, t->n); break;
            case Transfer::Write:
                stage_rw(true, at, t->host_src, t->n);
                emit(t->dst, t->dst_off, &stage, at, t->n);
                at += t->n;
                break;
            case Transfer::Read:
                emit(&stage, at, t->src, t->src_off, t->n);
                at += t->n;
                break;
        }
    }
    mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT | VK_ACCESS_HOST_READ_BIT;
    vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT,
                         VK_PIPELINE_STAGE_ALL_COMMANDS_BIT | VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &mb, 0,
                         nullptr, 0, nullptr);
    vk_check(vkEndCommandBuffer(cb), "transfer end");
    VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    VkFence f;
    vk_check(vkCreateFence(i.dev, &fci, nullptr, &f), "transfer fence");
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cb;
    vk_check(vkQueueSubmit(i.queue, 1, &si, f), "transfer submit");
    vk_check(vkWaitForFences(i.dev, 1, &f, VK_TRUE, UINT64_MAX), "transfer wait");
    vkDestroyFence(i.dev, f, nullptr);
    vkFreeCommandBuffers(i.dev, i.pool, 1, &cb);
    at = 0;
    for (const Transfer* t : gpu) {
        if (t->kind == Transfer::Read) stage_rw(false, at, t->host_dst, t->n);
        if (t->kind == Transfer::Read || t->kind == Transfer::Write) at += t->n;
    }
    if (own_stage) free(stage);
}

void Context::reserve_transfer(size_t bytes) {
    // UMA: alloc_device buffers are mapped, so transfer() never stages
    if (bytes <= xfer_stage_.bytes || !has_pure_device_local(*impl_)) return;
    free(xfer_stage_);
    xfer_stage_ = alloc(bytes);
}

int Context::compile(const std::vector<std::string>& files, const std::string& prelude,
                     bool fast_math) {
    std::string why;
    int r = compile_try(files, prelude, fast_math, &why);
    if (r < 0) fatal("compile", why);
    return r;
}

int Context::compile_try(const std::vector<std::string>& files, const std::string& prelude,
                         bool fast_math, std::string* why) {
#ifdef STRATA_VK_SHADERC
    Impl& i = *impl_;
    shaderc::Compiler cc;
    shaderc::CompileOptions opts;
    opts.SetTargetEnvironment(shaderc_target_env_vulkan,
                              shaderc_env_version_vulkan_1_2);
    opts.SetTargetSpirv(shaderc_spirv_version_1_3);
    opts.SetOptimizationLevel(fast_math ? shaderc_optimization_level_performance
                                        : shaderc_optimization_level_zero);
    LibraryImpl lib;
    for (auto& f : files) {
        std::string path = f;
        if (path.rfind('/', 0) != 0 && !kernel_dir.empty()) path = kernel_dir + "/" + f;
        const std::string body = read_file(path);
        if (body.empty()) { *why = path + ": cannot read shader source"; return -1; }
        std::string src = prelude + body;
        auto res = cc.CompileGlslToSpv(src, shaderc_compute_shader, path.c_str(), opts);
        if (res.GetCompilationStatus() != shaderc_compilation_status_success) {
            *why = path + ": " + res.GetErrorMessage();
            return -1;
        }
        std::vector<uint32_t> spv(res.cbegin(), res.cend());
        VkShaderModuleCreateInfo smi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        smi.codeSize = spv.size() * 4;
        smi.pCode = spv.data();
        VkShaderModule m;
        if (vkCreateShaderModule(i.dev, &smi, nullptr, &m) != VK_SUCCESS) {
            *why = path + ": vkCreateShaderModule failed";
            return -1;
        }
        // entry name = filename stem; multi-entry .comp files need one module
        // each (vkShaderModule covers all entry points in one SPIR-V anyway).
        std::string stem = f.substr(f.find_last_of('/') + 1);
        stem = stem.substr(0, stem.find_last_of('.'));
        lib.mods[stem] = {m, std::move(spv)};
    }
    impl_->libs.push_back(std::move(lib));
    return (int)impl_->libs.size() - 1;
#else
    // No shaderc: load precompiled .spv next to each .comp (build-time
    // glslang step produces <stem>.spv).
    LibraryImpl lib;
    for (auto& f : files) {
        std::string path = f;
        if (path.rfind('/', 0) != 0 && !kernel_dir.empty()) path = kernel_dir + "/" + f;
        std::string spvp = path;
        const auto dot = spvp.find_last_of('.');
        if (dot != std::string::npos) spvp = spvp.substr(0, dot) + ".spv";
        const std::string raw = read_file(spvp);
        if (raw.size() < 20 || raw.size() % 4) { *why = spvp + ": missing/bad .spv"; return -1; }
        std::vector<uint32_t> spv(raw.size() / 4);
        std::memcpy(spv.data(), raw.data(), raw.size());
        VkShaderModuleCreateInfo smi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        smi.codeSize = spv.size() * 4;
        smi.pCode = spv.data();
        VkShaderModule m;
        if (vkCreateShaderModule(impl_->dev, &smi, nullptr, &m) != VK_SUCCESS) {
            *why = spvp + ": vkCreateShaderModule failed";
            return -1;
        }
        std::string stem = f.substr(f.find_last_of('/') + 1);
        stem = stem.substr(0, stem.find_last_of('.'));
        lib.mods[stem] = {m, std::move(spv)};
    }
    impl_->libs.push_back(std::move(lib));
    return (int)impl_->libs.size() - 1;
#endif
}

int Context::compile_cat(const std::vector<std::string>& files, const std::string& prelude,
                         bool fast_math) {
#ifdef STRATA_VK_SHADERC
    Impl& i = *impl_;
    shaderc::Compiler cc;
    shaderc::CompileOptions opts;
    opts.SetTargetEnvironment(shaderc_target_env_vulkan,
                              shaderc_env_version_vulkan_1_2);
    opts.SetTargetSpirv(shaderc_spirv_version_1_3);
    opts.SetOptimizationLevel(fast_math ? shaderc_optimization_level_performance
                                        : shaderc_optimization_level_zero);
    std::string src = prelude;
    std::string last;
    for (auto& f : files) {
        std::string path = f;
        if (path.rfind('/', 0) != 0 && !kernel_dir.empty()) path = kernel_dir + "/" + f;
        const std::string body = read_file(path);
        if (body.empty()) fatal("compile_cat", path + ": cannot read shader source");
        src += body;
        last = f;
    }
    auto res = cc.CompileGlslToSpv(src, shaderc_compute_shader, last.c_str(), opts);
    if (res.GetCompilationStatus() != shaderc_compilation_status_success) {
        fatal("compile_cat", last + ": " + std::string(res.GetErrorMessage().c_str()));
        return -1;
    }
    std::vector<uint32_t> spv(res.cbegin(), res.cend());
    VkShaderModuleCreateInfo smi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    smi.codeSize = spv.size() * 4;
    smi.pCode = spv.data();
    VkShaderModule m;
    if (vkCreateShaderModule(i.dev, &smi, nullptr, &m) != VK_SUCCESS) {
        fatal("compile_cat", last + ": vkCreateShaderModule failed");
        return -1;
    }
    LibraryImpl lib;
    std::string stem = last.substr(last.find_last_of('/') + 1);
    stem = stem.substr(0, stem.find_last_of('.'));
    lib.mods[stem] = {m, std::move(spv)};
    impl_->libs.push_back(std::move(lib));
    return (int)impl_->libs.size() - 1;
#else
    (void)prelude; (void)fast_math;
    if (files.empty()) return -1;
    std::string last = files.back();
    std::string path = last;
    if (path.rfind('/', 0) != 0 && !kernel_dir.empty()) path = kernel_dir + "/" + last;
    std::string spvp = path;
    const auto dot = spvp.find_last_of('.');
    if (dot != std::string::npos) spvp = spvp.substr(0, dot) + ".spv";
    const std::string raw = read_file(spvp);
    if (raw.size() < 20 || raw.size() % 4)
        fatal("compile_cat", spvp + ": missing/bad .spv (no shaderc)");
    std::vector<uint32_t> spv(raw.size() / 4);
    std::memcpy(spv.data(), raw.data(), raw.size());
    VkShaderModuleCreateInfo smi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    smi.codeSize = spv.size() * 4;
    smi.pCode = spv.data();
    VkShaderModule m;
    vk_check(vkCreateShaderModule(impl_->dev, &smi, nullptr, &m), "vkCreateShaderModule");
    LibraryImpl lib;
    std::string stem = last.substr(last.find_last_of('/') + 1);
    stem = stem.substr(0, stem.find_last_of('.'));
    lib.mods[stem] = {m, std::move(spv)};
    impl_->libs.push_back(std::move(lib));
    return (int)impl_->libs.size() - 1;
#endif
}

Pipeline Context::pipeline(int lib, const std::string& fn, const Constants& c) {
    // Cache key: lib id + name + constant values (each is a 4-byte word).
    size_t h = std::hash<std::string>{}(fn) ^ ((size_t)lib << 32);
    for (auto& e : c.vals) h = h * 131 + std::hash<uint32_t>{}(e.index ^ e.v);
    auto it = impl_->pipe_cache.find(h);
    if (it != impl_->pipe_cache.end()) {
        Pipeline p; p.handle = &it->second; p.name = fn;
        p.max_threads = impl_->props.limits.maxComputeWorkGroupInvocations;
        return p;
    }
    Pipeline p = pipeline_uncached(lib, fn, c);
    if (!p.handle) return p;  // unbuilt lib or unported kernel: null handle, uncacheable
    impl_->pipe_cache[h] = *(PipelineImpl*)p.handle;
    p.handle = &impl_->pipe_cache[h];
    return p;
}

// Scan SPIR-V for StorageBuffer OpVariable declarations and return their
// (binding, array_size) pairs in ascending binding order. Covers
// non-arrayed buffers (count 1) and arrays of buffer blocks (sec4[4]).
static void reflect_bindings(
    const std::vector<uint32_t>& w,
    std::vector<std::pair<uint32_t, uint32_t>>& out,
    std::unordered_set<uint32_t>& writable) {
    enum { OpTypePointer = 32, OpTypeArray = 28, OpConstant = 43,
           OpVariable = 59, OpDecorate = 71, OpMemberDecorate = 72 };
    enum { StorageBuffer = 12, NonWritable = 24 };
    std::unordered_map<uint32_t, uint32_t> binding_of, type_ptr_tgt, arr_len_id,
        const_val, var_type;
    std::unordered_set<uint32_t> nw_any;  // NonWritable vars or block types
    out.clear();
    for (size_t i = 5; i < w.size();) {
        const uint32_t op = w[i] & 0xFFFF, n = w[i] >> 16;
        if (n == 0) break;
        if (op == OpDecorate && n >= 4 && w[i + 2] == 33) {  // Binding
            binding_of[w[i + 1]] = w[i + 3];
        } else if (op == OpDecorate && n >= 4 && w[i + 2] == NonWritable) {
            nw_any.insert(w[i + 1]);
        } else if (op == OpMemberDecorate && n >= 5 && w[i + 2] == 0 &&
                   w[i + 3] == NonWritable) {  // readonly block: member 0
            nw_any.insert(w[i + 1]);
        } else if (op == OpVariable && n >= 4 && w[i + 3] == StorageBuffer) {
            var_type[w[i + 2]] = w[i + 1];
        } else if (op == OpTypePointer && n >= 4) {
            type_ptr_tgt[w[i + 1]] = w[i + 3];
        } else if (op == OpTypeArray && n >= 4) {
            arr_len_id[w[i + 1]] = w[i + 3];
        } else if (op == OpConstant && n >= 4) {
            const_val[w[i + 2]] = w[i + 3];
        }
        i += n;
    }
    for (auto& kv : var_type) {
        auto b = binding_of.find(kv.first);
        if (b == binding_of.end()) continue;
        uint32_t count = 1;
        bool rw = !nw_any.count(kv.first);
        auto pt = type_ptr_tgt.find(kv.second);
        if (pt != type_ptr_tgt.end()) {
            rw = rw && !nw_any.count(pt->second);
            auto al = arr_len_id.find(pt->second);
            if (al != arr_len_id.end()) {
                auto cv = const_val.find(al->second);
                if (cv != const_val.end()) count = cv->second;
            }
        }
        out.push_back({b->second, count});
        if (rw) writable.insert(b->second);
    }
    // Aliased views (same binding, different block type) merge to one entry.
    std::sort(out.begin(), out.end());
    std::vector<std::pair<uint32_t, uint32_t>> ded;
    for (auto& e : out) {
        if (!ded.empty() && ded.back().first == e.first)
            ded.back().second = std::max(ded.back().second, e.second);
        else ded.push_back(e);
    }
    out.swap(ded);
}


Pipeline Context::pipeline_uncached(int lib, const std::string& fn, const Constants& c) {
    Impl& i = *impl_;
    if (lib < 0 || lib >= (int)i.libs.size()) {
        Pipeline p; p.name = fn; return p;  // unbuilt optional lib (dspark/mpp/vision)
    }
    auto mit = i.libs[lib].mods.find(fn);
    if (mit == i.libs[lib].mods.end()) {
        // Unported kernel: return a null pipeline. The runner aliases misses
        // to generic equivalents; dispatching one is a fatal port bug.
        Pipeline p;
        p.name = fn;
        return p;
    }
    VkShaderModule mod = mit->second.mod;

    PipelineImpl* p = new PipelineImpl;  // owned by pipe_cache copy; Phase 1 leaks on uncached reuse
    // Descriptor layout from SPIR-V reflection: exactly the storage-buffer
    // bindings the shader declares, with their array sizes.
    reflect_bindings(mit->second.spv, p->bindings, p->writable);
    std::vector<VkDescriptorSetLayoutBinding> lbs;
    for (auto& bc : p->bindings) {
        VkDescriptorSetLayoutBinding lb{};
        lb.binding = bc.first;
        lb.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        lb.descriptorCount = bc.second;
        lb.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        lbs.push_back(lb);
    }
    VkDescriptorSetLayoutCreateInfo dli{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    dli.bindingCount = (uint32_t)lbs.size();
    dli.pBindings = lbs.data();
    vk_check(vkCreateDescriptorSetLayout(i.dev, &dli, nullptr, &p->dset_layout),
             "vkCreateDescriptorSetLayout");
    VkPushConstantRange pc{VK_SHADER_STAGE_COMPUTE_BIT, 0, 128};
    VkPipelineLayoutCreateInfo pli{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    pli.setLayoutCount = 1;
    pli.pSetLayouts = &p->dset_layout;
    pli.pushConstantRangeCount = 1;
    pli.pPushConstantRanges = &pc;
    vk_check(vkCreatePipelineLayout(i.dev, &pli, nullptr, &p->layout), "vkCreatePipelineLayout");

    // Spec constants: every entry is one 4-byte word (bool callers use .u()).
    std::vector<VkSpecializationMapEntry> maps;
    std::vector<uint32_t> spec_data;
    for (auto& e : c.vals) {
        maps.push_back({(uint32_t)e.index, (uint32_t)(spec_data.size() * 4), 4});
        spec_data.push_back(e.v);
    }
    VkSpecializationInfo spec{};
    if (!maps.empty()) {
        spec.mapEntryCount = maps.size();
        spec.pMapEntries = maps.data();
        spec.dataSize = spec_data.size() * 4;
        spec.pData = spec_data.data();
    }
    VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    ci.stage = VkPipelineShaderStageCreateInfo{
        VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
    ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    ci.stage.module = mod;
    ci.stage.pName = "main";
    ci.stage.pSpecializationInfo = maps.empty() ? nullptr : &spec;
    VkPipelineShaderStageRequiredSubgroupSizeCreateInfo rsz{
        VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO};
    rsz.requiredSubgroupSize = i.req_subgroup_size;
    if (i.req_subgroup_size) {
        ci.stage.pNext = &rsz;
        if (i.full_subgroups)
            ci.stage.flags |= VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT;
    }
    ci.layout = p->layout;
    vk_check(vkCreateComputePipelines(i.dev, VK_NULL_HANDLE, 1, &ci, nullptr, &p->pipe),
             "vkCreateComputePipelines");
    Pipeline r; r.handle = p; r.name = fn;
    r.max_threads = i.props.limits.maxComputeWorkGroupInvocations;
    r.simd_width = i.req_subgroup_size ? i.req_subgroup_size
                                       : (impl_->subgroup_size ? impl_->subgroup_size : 32);
    return r;
}

void require_fit(const Pipeline& p, uint32_t threads, const char* where) {
    if (p.max_threads && threads > p.max_threads)
        fatal(where, "dispatch asks for " + std::to_string(threads) +
                         " threads; pipeline max is " + std::to_string(p.max_threads));
}

double Context::run(const std::vector<Dispatch>& ds, int reps, bool, bool barrier_between) {
    double t = 0;
    for (int r = 0; r < reps; ++r) {
        std::vector<Dispatch> rep = ds;
        if (barrier_between) for (auto& d : rep) d.barrier = true;
        t += run_graph(rep);
    }
    return t;
}

double Context::run_graph(const std::vector<Dispatch>& ds, size_t count) {
    Recorded r = record_graph(ds, count);
    submit(r);
    return wait(r);
}

Context::Recorded Context::record_graph(const std::vector<Dispatch>& ds, size_t count) {
    Impl& i = *impl_;
    if (count == (size_t)-1 || count > ds.size()) count = ds.size();
    Recorded rec;
    if (!count) return rec;

    VkCommandBuffer cb;
    VkCommandBufferAllocateInfo cai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    cai.commandPool = i.pool;
    cai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cai.commandBufferCount = 1;
    vk_check(vkAllocateCommandBuffers(i.dev, &cai, &cb), "vkAllocateCommandBuffers");
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(cb, &bi);

    // STRATA_VK_TIME_GRAPH: one TOP_OF_PIPE stamp before the first dispatch
    // plus a COMPUTE_SHADER stamp after each; durations attribute to the
    // pipeline name after the fence.
    const bool time_graph = std::getenv("STRATA_VK_TIME_GRAPH") != nullptr;
    VkQueryPool qpool = VK_NULL_HANDLE;
    if (time_graph) {
        VkQueryPoolCreateInfo qpi{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
        qpi.queryType = VK_QUERY_TYPE_TIMESTAMP;
        qpi.queryCount = (uint32_t)count + 1;
        vk_check(vkCreateQueryPool(i.dev, &qpi, nullptr, &qpool), "query pool");
        vkCmdResetQueryPool(cb, qpool, 0, qpi.queryCount);
        if (!g_time_graph_reg) {
            g_time_graph_reg = true;
            std::atexit(dump_dispatch_times);
        }
    }

    // A long run of distinct bindings; never while another tape holds sets from these pools.
    if (i.dset_cache.size() >= kMaxCachedSets && !i.tapes_in_flight) drop_dset_cache(i);
    static const bool dbg = getenv("VK_RT_DEBUG") != nullptr, filltest = getenv("VK_RT_FILLTEST") != nullptr;
    // Per-dispatch scratch, reused across dispatches so a tape allocates nothing per dispatch.
    std::vector<VkWriteDescriptorSet> wrs;
    std::vector<VkDescriptorBufferInfo> infos;
    std::vector<size_t> wr_info_base;
    std::vector<char> seen;
    std::string key;
    // Barrier policy: 0 = none (debug), 1 = only true RAW/WAR/WAW hazards
    // (tracked by writable-binding reflection), 2 = every flagged dispatch
    // (original behavior; STRATA_VK_BAR_ALL=1).
    static const int bar_mode = std::getenv("STRATA_VK_NO_BARRIER") ? 0
        : (std::getenv("STRATA_VK_BAR_ALL") ? 2 : 1);
    static const bool bar_stat = std::getenv("STRATA_VK_BAR_STAT") != nullptr;
    static long bar_kept = 0, bar_skip = 0;
    // VkBuffers read / written since the last emitted barrier on this tape.
    std::unordered_set<VkBuffer> pend_r, pend_w, rset, wset;

    for (size_t k = 0; k < count; ++k) {
        const Dispatch& d = ds[k];
        if (!d.p || !d.p->handle)
            fatal("run_graph", "dispatch of unbound pipeline: " +
                              (d.p ? d.p->name : std::string("(null)")));
        require_fit(d);
        PipelineImpl* p = (PipelineImpl*)d.p->handle;
        rset.clear();
        wset.clear();
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p->pipe);

        // Buffer args (in arg order) fill the shader's declared bindings in
        // ascending order; Arg::bind pins a specific binding instead. Inline
        // Arg::V bytes accumulate into the push-constant block.
        VkDescriptorSet dset = VK_NULL_HANDLE;
        uint8_t pc_bytes[128]; size_t pc_len = 0;
        wrs.clear();
        infos.clear();
        // pBufferInfo pointers are patched in after the fill loop (infos can
        // reallocate; sec4[64] alone outgrows the old reserve(64)).
        wr_info_base.clear();
        size_t next_decl = 0;  // next declared binding slot (ascending)
        // Chunked wrap (>maxStorageBufferRange): pick the sub-buffer owning
        // the byte offset, rebase locally, clamp range to the sub-buffer tail.
        auto resolve = [](const Buffer* b, size_t off,
                          const BufferImpl*& impl, VkDeviceSize& local) {
            impl = (const BufferImpl*)b->handle;
            local = off;
            if (b->chunks && !b->chunks->empty()) {
                size_t idx = b->stride ? off / b->stride : 0;
                if (idx >= b->chunks->size()) idx = b->chunks->size() - 1;
                impl = (const BufferImpl*)(*b->chunks)[idx];
                local = (VkDeviceSize)(off - idx * b->stride);
            }
        };
        for (const Arg& a : d.args) {
            if (!a.buf) {  // inline bytes -> push constants
                if (pc_len + a.bytes.size() > sizeof(pc_bytes))
                    fatal("run_graph", "push-constant overflow (>128B)");
                std::memcpy(pc_bytes + pc_len, a.bytes.data(), a.bytes.size());
                pc_len += a.bytes.size();
                continue;
            }
            uint32_t binding;
            if (a.bind >= 0) {
                binding = (uint32_t)a.bind;
            } else {
                if (next_decl >= p->bindings.size())
                    fatal("run_graph", "more buffer args than declared bindings: " +
                          (d.p ? d.p->name : std::string("?")) +
                          " declared=" + std::to_string(p->bindings.size()));
                binding = p->bindings[next_decl].first;
            }
            size_t di = SIZE_MAX;
            for (size_t q = 0; q < p->bindings.size(); ++q)
                if (p->bindings[q].first == binding) { di = q; break; }
            if (di == SIZE_MAX)
                fatal("run_graph", "arg pins undeclared binding " + std::to_string(binding));
            next_decl = std::max(next_decl, di + 1);  // pinned args consume too
            const uint32_t want = p->bindings[di].second;
            const uint32_t base = (uint32_t)infos.size();
            const bool bwr = p->writable.count(binding) != 0;
            for (uint32_t e = 0; e < want; ++e) {
                // BArr callers pass a contiguous Buffer array (extra[] kept for
                // ABI-shaped callers); element e binds bs[e] so arrays larger
                // than 4 work (sec4 flattens ~25 dl-wrap pieces).
                const Buffer* src = (e <= (uint32_t)(a.n_bufs - 1))
                    ? a.buf + e : a.buf;
                const BufferImpl* bi;
                VkDeviceSize local;
                resolve(src, a.off, bi, local);
                (bwr ? wset : rset).insert(bi->buf);
                VkDescriptorBufferInfo dbi{bi->buf, local,
                    (bi->size > local) ? (bi->size - local) : 1};
                infos.push_back(dbi);
            }
            VkWriteDescriptorSet wr{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
            wr.dstBinding = binding;
            wr.dstArrayElement = 0;
            wr.descriptorCount = want;
            wr.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            wr.pBufferInfo = nullptr;
            wrs.push_back(wr);
            wr_info_base.push_back(base);
        }
        for (size_t q = 0; q < wrs.size(); ++q)
            wrs[q].pBufferInfo = infos.data() + wr_info_base[q];
        size_t n_written = 0;
        seen.assign(p->bindings.size(), 0);
        for (auto& w : wrs)
            for (size_t q = 0; q < p->bindings.size(); ++q)
                if (p->bindings[q].first == w.dstBinding && !seen[q]) {
                    seen[q] = 1; ++n_written; break;
                }
        if (n_written < p->bindings.size())
            fatal("run_graph", "under-filled descriptors: " +
                  (d.p ? d.p->name : std::string("?")) + " declared=" +
                  std::to_string(p->bindings.size()) + " written=" +
                  std::to_string(n_written));
        if (!wrs.empty()) {
            if (infos.size() > kDescsPerSet)
                fatal("run_graph", "descriptor set over " + std::to_string(kDescsPerSet) + " buffers: " + d.p->name);
            key.assign((const char*)&p->dset_layout, sizeof(p->dset_layout));
            for (size_t q = 0; q < wrs.size(); ++q) {
                key.append((const char*)&wrs[q].dstBinding, sizeof(uint32_t));
                key.append((const char*)&wrs[q].descriptorCount, sizeof(uint32_t));
            }
            key.append((const char*)infos.data(), infos.size() * sizeof(VkDescriptorBufferInfo));
            auto [it, fresh] = i.dset_cache.try_emplace(key, VK_NULL_HANDLE);
            if (fresh) {
                it->second = alloc_cached_set(i, p->dset_layout);
                for (auto& w : wrs) w.dstSet = it->second;
                vkUpdateDescriptorSets(i.dev, (uint32_t)wrs.size(), wrs.data(), 0, nullptr);
            }
            dset = it->second;
            vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p->layout, 0, 1,
                                    &dset, 0, nullptr);
        }
        if (dbg)
            fprintf(stderr, "[run_graph] k=%zu writes=%zu pc_len=%zu dset=%p pipe=%p\n",
                    k, wrs.size(), pc_len, (void*)dset, (void*)p->pipe);
        if (pc_len)
            vkCmdPushConstants(cb, p->layout, VK_SHADER_STAGE_COMPUTE_BIT, 0,
                               (uint32_t)pc_len, pc_bytes);

        if (filltest) {
            for (const Arg& a : d.args)
                if (a.buf) {
                    const BufferImpl* bi = (const BufferImpl*)a.buf->handle;
                    vkCmdFillBuffer(cb, bi->buf, 0, 16, 0xDEADBEEF);
                }
        }
        // Emit a barrier only on a true hazard: this dispatch writes a buffer
        // pending-read or -written (RAW/WAW), or reads one pending-written
        // (WAR), since the last emitted barrier on this tape. pend_* tracks
        // every dispatch (flagged or not); d.barrier stays the runner's gate.
        if (d.indirect)
            rset.insert(((BufferImpl*)d.indirect->handle)->buf);
        if (d.barrier && k && bar_mode != 0) {
            bool hazard = bar_mode == 2 || d.indirect != nullptr;
            if (!hazard) {
                for (VkBuffer b : wset)
                    if (pend_r.count(b) || pend_w.count(b)) { hazard = true; break; }
                if (!hazard)
                    for (VkBuffer b : rset)
                        if (pend_w.count(b)) { hazard = true; break; }
            }
            if (hazard) {
                static const bool buf_bar = !std::getenv("STRATA_VK_NO_BUF_BAR");
                VkAccessFlags dst_acc = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
                VkPipelineStageFlags dst_stg = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
                if (d.indirect) {
                    dst_acc |= VK_ACCESS_INDIRECT_COMMAND_READ_BIT;
                    dst_stg |= VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT;
                }
                // Buffers the emitted barrier actually covers. The barrier's
                // execution dependency orders ALL prior commands (pend_r is
                // consumed), but visibility extends only to the emitted
                // scope, so uncovered writes must stay pending.
                VkBufferMemoryBarrier vbs[32];
                uint32_t nv = 0;
                bool emitted_all = false;
                if (buf_bar && !d.indirect) {
                    // Per-buffer barriers on exactly the hazardous buffers;
                    // more than the inline cap -> one global barrier instead.
                    for (VkBuffer b : wset)
                        if (pend_r.count(b) || pend_w.count(b)) {
                            if (nv == 32) { emitted_all = true; break; }
                            auto& vb = vbs[nv++];
                            vb = VkBufferMemoryBarrier{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER};
                            vb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
                            vb.dstAccessMask = dst_acc;
                            vb.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                            vb.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                            vb.buffer = b;
                            vb.offset = 0;
                            vb.size = VK_WHOLE_SIZE;
                        }
                    if (!emitted_all)
                        for (VkBuffer b : rset)
                            if (pend_w.count(b)) {
                                if (nv == 32) { emitted_all = true; break; }
                                auto& vb = vbs[nv++];
                                vb = VkBufferMemoryBarrier{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER};
                                vb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
                                vb.dstAccessMask = dst_acc;
                                vb.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                                vb.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                                vb.buffer = b;
                                vb.offset = 0;
                                vb.size = VK_WHOLE_SIZE;
                            }
                }
                // Indirect dispatches always take the global barrier: an
                // earlier scoped emit may have already made the args buffer
                // visible for shader reads and dropped it from pend_w
                // (nv==0), which would lose INDIRECT_COMMAND_READ visibility.
                if (!buf_bar || emitted_all || d.indirect) {
                    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
                    mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
                    mb.dstAccessMask = dst_acc;
                    vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                         dst_stg, 0, 1, &mb, 0, nullptr, 0, nullptr);
                    emitted_all = true;
                } else {
                    vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                         dst_stg, 0, 0, nullptr, nv, vbs, 0, nullptr);
                }
                ++bar_kept;
                pend_r.clear();
                if (emitted_all)
                    pend_w.clear();
                else
                    for (uint32_t j = 0; j < nv; ++j) pend_w.erase(vbs[j].buffer);
            } else {
                ++bar_skip;
            }
        }
        if (bar_mode != 0) {
            pend_r.insert(rset.begin(), rset.end());
            pend_w.insert(wset.begin(), wset.end());
        }
        if (time_graph && k == 0)
            vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, qpool, 0);
        if (d.indirect)
            vkCmdDispatchIndirect(cb, ((BufferImpl*)d.indirect->handle)->buf, d.ind_off);
        else
            vkCmdDispatch(cb, d.grid[0], d.grid[1], d.grid[2]);
        // COMPUTE_SHADER stamp after each dispatch: waits for this dispatch to
        // drain, so durations attribute to real work even without barriers
        // (TOP_OF_PIPE stamps fire at command processing and under-count).
        if (time_graph)
            vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, qpool,
                                (uint32_t)k + 1);
        if (d.host_sync) {
            // Host reads this dispatch's writes after the tape fence: a
            // COMPUTE->HOST edge is required for write visibility (mirrors
            // the transfer path's trailing TRANSFER->HOST barrier).
            std::vector<VkBufferMemoryBarrier> vbs;
            for (VkBuffer b : wset)
                vbs.push_back({VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER, nullptr,
                               VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_HOST_READ_BIT,
                               VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
                               b, 0, VK_WHOLE_SIZE});
            if (!vbs.empty())
                vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                     VK_PIPELINE_STAGE_HOST_BIT, 0,
                                     0, nullptr, (uint32_t)vbs.size(), vbs.data(), 0, nullptr);
        }
    }
    if (bar_stat) {
        fprintf(stderr, "[bar] tape: kept=%ld skipped=%ld\n", bar_kept, bar_skip);
        bar_kept = bar_skip = 0;
    }
    vkEndCommandBuffer(cb);
    rec.cb = cb;
    rec.qpool = qpool;
    if (time_graph)
        for (size_t k = 0; k < count; ++k) rec.names.push_back(ds[k].p ? ds[k].p->name : std::string("(null)"));
    rec.epoch = i.bind_epoch;
    return rec;
}

bool Context::fresh(const Recorded& r) const { return r.cb && r.epoch == impl_->bind_epoch; }

void Context::submit(Recorded& r) {
    if (!r.cb) return;
    if (!fresh(r)) fatal("submit", "tape is stale: a buffer was freed after it was recorded");
    Impl& i = *impl_;
    VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    VkFence fence;
    vk_check(vkCreateFence(i.dev, &fci, nullptr, &fence), "vkCreateFence");
    VkCommandBuffer cb = (VkCommandBuffer)r.cb;
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cb;
    r.t_submit = now_s();
    vk_check(vkQueueSubmit(i.queue, 1, &si, fence), "vkQueueSubmit");
    r.fence = fence;
    ++i.tapes_in_flight;
}

double Context::wait(Recorded& r) {
    if (!r.cb) return 0;
    Impl& i = *impl_;
    VkFence fence = (VkFence)r.fence;
    vkWaitForFences(i.dev, 1, &fence, VK_TRUE, UINT64_MAX);
    --i.tapes_in_flight;
    const double gpu = now_s() - r.t_submit;  // wall-time stand-in until timestamp queries land
    if (r.qpool) {
        VkQueryPool qpool = (VkQueryPool)r.qpool;
        std::vector<uint64_t> ts(r.names.size() + 1, 0);
        vkGetQueryPoolResults(i.dev, qpool, 0, (uint32_t)ts.size(),
                              ts.size() * sizeof(uint64_t), ts.data(),
                              sizeof(uint64_t), VK_QUERY_RESULT_64_BIT);
        const double period = i.props.limits.timestampPeriod;
        for (size_t k = 0; k < r.names.size(); ++k) {
            g_dispatch_ns[r.names[k]] += (double)(ts[k + 1] - ts[k]) * period;
            g_dispatch_n[r.names[k]] += 1;
        }
    }
    vkDestroyFence(i.dev, fence, nullptr);
    r.fence = nullptr;
    discard(r);
    return gpu;
}

void Context::discard(Recorded& r) {
    if (!r.cb) return;
    Impl& i = *impl_;
    if (r.fence) fatal("discard", "tape was submitted; wait() it instead");
    if (r.qpool) vkDestroyQueryPool(i.dev, (VkQueryPool)r.qpool, nullptr);
    VkCommandBuffer cb = (VkCommandBuffer)r.cb;
    vkFreeCommandBuffers(i.dev, i.pool, 1, &cb);
    r = Recorded{};
}

double Context::run_graph_flat(const FlatDispatch* ds, size_t count) {
    std::vector<Dispatch> up(count);
    for (size_t k = 0; k < count; ++k) {
        up[k].p = ds[k].p;
        for (uint8_t a = 0; a < ds[k].n_args; ++a) {
            Arg x;
            if (ds[k].args[a].buf) {
                x.buf = ds[k].args[a].buf; x.off = ds[k].args[a].off;
                x.bind = ds[k].args[a].bind; x.n_bufs = ds[k].args[a].n_bufs;
                for (int e = 0; e < 3; ++e) x.extra[e] = ds[k].args[a].extra[e];
            }
            else { x.bytes.assign(ds[k].args[a].val, ds[k].args[a].val + ds[k].args[a].val_len); }
            up[k].args.push_back(std::move(x));
        }
        std::memcpy(up[k].grid, ds[k].grid, 12);
        std::memcpy(up[k].tg, ds[k].tg, 12);
        up[k].tg_mem = ds[k].tg_mem;
        up[k].indirect = ds[k].indirect;
        up[k].ind_off = ds[k].ind_off;
        up[k].barrier = ds[k].barrier;
    }
    return run_graph(up);
}

double Context::run_graph_seg(const std::vector<Dispatch>& ds, const std::vector<int>& cuts,
                              void (*at_cut)(void*, int), void* user) {
    // Phase 1: split submits — correct, if slightly more syscall overhead than
    // Metal's in-buffer shared-event wait. At each cut, run [prev, cut), wait,
    // run at_cut, continue.
    size_t prev = 0;
    double gpu = 0;
    for (size_t s = 0; s <= cuts.size(); ++s) {
        size_t end = s < cuts.size() ? (size_t)cuts[s] : ds.size();
        if (end > prev) gpu += run_graph(std::vector<Dispatch>(ds.begin() + prev, ds.begin() + end));
        if (s < cuts.size() && at_cut) at_cut(user, (int)s);
        prev = end;
    }
    return gpu;
}

double Context::run_graph_seg(const std::vector<Dispatch>& ds, const std::vector<int>& cuts,
                              const std::vector<int>&, void (*at_cut)(void*, int), void* user) {
    return run_graph_seg(ds, cuts, at_cut, user);
}

void* Context::run_graph_async(const std::vector<Dispatch>& ds) {
    // Second queue not yet allocated; serial fallback keeps semantics.
    run_graph(ds);
    return nullptr;
}
double Context::wait_async(void*) { return 0; }
void* Context::mark() { return nullptr; }
void Context::wait_mark(void*) {}
void Context::drop_mark(void*) {}
void Context::split_runs() {}
void Context::flush_runs() {}

double Context::run_wall(const std::vector<Dispatch>& ds, int reps, double* gpu_seconds) {
    double t0 = now_s();
    double g = run(ds, reps);
    if (gpu_seconds) *gpu_seconds = g;
    return now_s() - t0;
}

double Context::run_icb(const std::vector<Dispatch>& ds, int reps, bool barrier_between) {
    return run(ds, reps, false, barrier_between);  // re-recorded; DGC ext is a Phase-3 opt
}

void Context::warm(const std::vector<Dispatch>& ds, double seconds) {
    double end = now_s() + seconds;
    while (now_s() < end) run_graph(ds);
}

void Context::lock_safe_math() {
    if (const char* v = deterministic_env_violation())
        fatal("safe math", std::string("environment sets ") + v);
    safe_math_locked_ = true;
}

std::string Context::set_seg_fill(int) { return "vk: seg filler not implemented (Phase 3+)"; }
int Context::seg_fill_mode() const { return 0; }

double now_s() {
    return std::chrono::duration<double>(
               std::chrono::steady_clock::now().time_since_epoch()).count();
}

std::string read_file(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    std::ostringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

const char* deterministic_env_violation() {
    if (const char* e = std::getenv("STRATA_VK_MATH"); e && !std::strcmp(e, "fast"))
        return "STRATA_VK_MATH=fast";
    if (const char* e = std::getenv("STRATA_VK_F16"); e && !std::strcmp(e, "1"))
        return "STRATA_VK_F16=1";
    return nullptr;
}

}  // namespace vk
