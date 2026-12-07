// engine/vulkan/src/vk_rt.cpp - Vulkan runtime face (see vk_rt.h and
// docs/PORT_PLAN.md). Phase 1: device + memory + compile + tape executor.
// Mirrors mtl_rt.cpp's structure so the two stay reviewable side by side.

#include "vk_rt.h"

#include <vulkan/vulkan.h>

#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <unordered_map>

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

struct BufferImpl {
    VkBuffer buf = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    void* mapped = nullptr;         // persistent map (host-visible+coherent on UMA)
    bool imported = false;          // wrap() of host pages, not owned memory
    VkDeviceSize size = 0;
    std::vector<BufferImpl*> subs;  // chunked wrap > maxStorageBufferRange
};

struct PipelineImpl {
    VkPipeline pipe = VK_NULL_HANDLE;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkDescriptorSetLayout dset_layout = VK_NULL_HANDLE;
    // Ascending (binding, descriptor_count) pairs declared by the shader.
    std::vector<std::pair<uint32_t, uint32_t>> bindings;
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
    VkDeviceSize max_storage_range = 0;
    bool coopmat = false;
    uint32_t host_visible_type = UINT32_MAX;   // preferred memory type index
    uint32_t device_local_host_visible_type = UINT32_MAX;
    uint64_t host_import_align = 0;  // minImportedHostPointerAlignment (0 = ext absent)
    uint32_t subgroup_size = 0;      // device native subgroup size
    uint32_t req_subgroup_size = 0;  // pin to 32 when the device can select (EXT/core-1.3)
    PFN_vkGetMemoryHostPointerPropertiesEXT get_mem_host_ptr_props = nullptr;

    std::vector<LibraryImpl> libs;
    std::unordered_map<size_t, PipelineImpl> pipe_cache;
    std::vector<BufferImpl*> bufs;
};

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
    for (size_t pi = 0; pi < phys.size(); ++pi) {
        if (want >= 0) { i.phys = phys[want < (int)phys.size() ? want : 0]; break; }
        VkPhysicalDeviceProperties pr;
        vkGetPhysicalDeviceProperties(phys[pi], &pr);
        if (pr.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU ||
            pr.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU)
            { i.phys = phys[pi]; break; }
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
    };
    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    std::vector<const char*> have_exts;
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
    vkGetPhysicalDeviceFeatures2(i.phys, &f2);
    // keep only what the device actually offers
    f12.storageBuffer8BitAccess &= VK_TRUE;
    f12.uniformAndStorageBuffer8BitAccess &= VK_TRUE;
    f11.storageBuffer16BitAccess &= VK_TRUE;
    f12.shaderFloat16 &= VK_TRUE;
    f12.shaderInt8 &= VK_TRUE;
    // sec4[4] expert-chunk array is indexed by a divergent chunk_idx.
    f12.descriptorIndexing &= VK_TRUE;
    f12.shaderStorageBufferArrayNonUniformIndexing &= VK_TRUE;
    f12.runtimeDescriptorArray &= VK_TRUE;
    f2.features.shaderInt16 &= VK_TRUE;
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
    }
    // Kernels are Metal-faithful: simd_width 32 semantics everywhere. Devices
    // that can select a subgroup size (VK_EXT_subgroup_size_control, core in
    // 1.3) get it pinned; fixed-32 devices (asahi) match natively.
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
        if (ssc.minSubgroupSize <= 32 && ssc.maxSubgroupSize >= 32)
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
        for (auto* b : impl_->bufs) {
            vkDestroyBuffer(impl_->dev, b->buf, nullptr);
            if (b->mem) vkFreeMemory(impl_->dev, b->mem, nullptr);
            delete b;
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

Buffer Context::alloc(size_t bytes) {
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
    uint32_t type = i.device_local_host_visible_type != UINT32_MAX
                        ? i.device_local_host_visible_type
                        : i.host_visible_type;
    if (!(req.memoryTypeBits & (1u << type))) type = i.host_visible_type;
    VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    mai.allocationSize = req.size;
    mai.memoryTypeIndex = type;
    vk_check(vkAllocateMemory(i.dev, &mai, nullptr, &b->mem), "vkAllocateMemory");
    vk_check(vkBindBufferMemory(i.dev, b->buf, b->mem, 0), "vkBindBufferMemory");
    vk_check(vkMapMemory(i.dev, b->mem, 0, bytes, 0, &b->mapped), "vkMapMemory");
    std::memset(b->mapped, 0, bytes);  // alloc() zeroes, matching Metal shared storage
    i.bufs.push_back(b);
    allocated_ += bytes;
    Buffer r; r.handle = b; r.ptr = b->mapped; r.bytes = bytes;
    return r;
}

Buffer Context::wrap(void* page_aligned, size_t bytes) { return wrap(page_aligned, bytes, 0); }

Buffer Context::wrap(void* page_aligned, size_t bytes, size_t max_span) {
    Impl& i = *impl_;
    Buffer r;
    const uint64_t pg = i.host_import_align;
    const uint64_t need_align = pg ? pg : 4096;
    const bool aligned = ((uintptr_t)page_aligned % need_align) == 0;
    if (aligned && i.get_mem_host_ptr_props) {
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
            int32_t mti = -1;
            for (uint32_t t = 0; t < 32; ++t)
                if ((hp.memoryTypeBits >> t) & 1u) {
                    if ((int32_t)t == (int32_t)i.device_local_host_visible_type) { mti = t; break; }
                    if (mti < 0) mti = (int32_t)t;
                    if ((int32_t)t == (int32_t)i.host_visible_type) { mti = t; break; }
                }
            if (mti < 0) { delete top; goto staged; }
            BufferImpl* b = new BufferImpl;
            b->size = clen;
            b->imported = true;
            VkExternalMemoryBufferCreateInfo emb{VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO};
            emb.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT;
            VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
            bci.pNext = &emb;
            bci.size = clen;
            bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT;
            if (vkCreateBuffer(i.dev, &bci, nullptr, &b->buf) != VK_SUCCESS) { delete b; delete top; goto staged; }
            VkImportMemoryHostPointerInfoEXT imp{VK_STRUCTURE_TYPE_IMPORT_MEMORY_HOST_POINTER_INFO_EXT};
            imp.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT;
            imp.pHostPointer = cp;
            VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
            mai.pNext = &imp;
            mai.allocationSize = clen;
            mai.memoryTypeIndex = (uint32_t)mti;
            if (vkAllocateMemory(i.dev, &mai, nullptr, &b->mem) != VK_SUCCESS ||
                vkBindBufferMemory(i.dev, b->buf, b->mem, 0) != VK_SUCCESS) {
                vkDestroyBuffer(i.dev, b->buf, nullptr);
                delete b; delete top; goto staged;
            }
            b->mapped = cp;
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
        Buffer a = alloc(bytes);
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

void Context::free(Buffer& b) {
    if (!b.handle) return;
    Impl& i = *impl_;
    BufferImpl* bi = (BufferImpl*)b.handle;
    vkDestroyBuffer(i.dev, bi->buf, nullptr);
    if (bi->mem) vkFreeMemory(i.dev, bi->mem, nullptr);
    allocated_ -= b.bytes;
    auto it = std::find(i.bufs.begin(), i.bufs.end(), bi);
    if (it != i.bufs.end()) i.bufs.erase(it);
    delete bi;
    b.handle = nullptr; b.ptr = nullptr; b.bytes = 0;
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
    opts.SetTargetSpirv(shaderc_spirv_version_1_3);
    opts.SetOptimizationLevel(fast_math ? shaderc_optimization_level_performance
                                        : shaderc_optimization_level_zero);
    LibraryImpl lib;
    for (auto& f : files) {
        std::string path = f;
        if (path.rfind('/', 0) != 0 && !kernel_dir.empty()) path = kernel_dir + "/" + f;
        std::string src = prelude + read_file(path);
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
    opts.SetTargetSpirv(shaderc_spirv_version_1_3);
    opts.SetOptimizationLevel(fast_math ? shaderc_optimization_level_performance
                                        : shaderc_optimization_level_zero);
    std::string src = prelude;
    std::string last;
    for (auto& f : files) {
        std::string path = f;
        if (path.rfind('/', 0) != 0 && !kernel_dir.empty()) path = kernel_dir + "/" + f;
        src += read_file(path);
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
static std::vector<std::pair<uint32_t, uint32_t>> reflect_bindings(
    const std::vector<uint32_t>& w) {
    enum { OpTypePointer = 32, OpTypeArray = 28, OpConstant = 43,
           OpVariable = 59, OpDecorate = 71 };
    enum { StorageBuffer = 12 };
    std::unordered_map<uint32_t, uint32_t> binding_of, type_ptr_tgt, arr_len_id,
        const_val, var_type;
    std::vector<std::pair<uint32_t, uint32_t>> out;
    for (size_t i = 5; i < w.size();) {
        const uint32_t op = w[i] & 0xFFFF, n = w[i] >> 16;
        if (n == 0) break;
        if (op == OpDecorate && n >= 4 && w[i + 2] == 33) {  // Binding
            binding_of[w[i + 1]] = w[i + 3];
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
        auto pt = type_ptr_tgt.find(kv.second);
        if (pt != type_ptr_tgt.end()) {
            auto al = arr_len_id.find(pt->second);
            if (al != arr_len_id.end()) {
                auto cv = const_val.find(al->second);
                if (cv != const_val.end()) count = cv->second;
            }
        }
        out.push_back({b->second, count});
    }
    // Aliased views (same binding, different block type) merge to one entry.
    std::sort(out.begin(), out.end());
    std::vector<std::pair<uint32_t, uint32_t>> ded;
    for (auto& e : out) {
        if (!ded.empty() && ded.back().first == e.first)
            ded.back().second = std::max(ded.back().second, e.second);
        else ded.push_back(e);
    }
    return ded;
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
    p->bindings = reflect_bindings(mit->second.spv);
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
    if (i.req_subgroup_size) ci.stage.pNext = &rsz;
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
    Impl& i = *impl_;
    if (count == (size_t)-1 || count > ds.size()) count = ds.size();
    if (!count) return 0;

    VkCommandBuffer cb;
    VkCommandBufferAllocateInfo cai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    cai.commandPool = i.pool;
    cai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cai.commandBufferCount = 1;
    vk_check(vkAllocateCommandBuffers(i.dev, &cai, &cb), "vkAllocateCommandBuffers");
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(cb, &bi);

    // Descriptor pool sized for this tape: one set per dispatch, up to
    // 4 descriptors per declared binding (sec4[4] chunk select).
    VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, (uint32_t)count * 64};
    VkDescriptorPoolCreateInfo dpi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    dpi.maxSets = (uint32_t)count;
    dpi.poolSizeCount = 1;
    dpi.pPoolSizes = &ps;
    VkDescriptorPool dpool;
    vk_check(vkCreateDescriptorPool(i.dev, &dpi, nullptr, &dpool), "vkCreateDescriptorPool");

    for (size_t k = 0; k < count; ++k) {
        const Dispatch& d = ds[k];
        if (!d.p || !d.p->handle)
            fatal("run_graph", "dispatch of unbound pipeline: " +
                              (d.p ? d.p->name : std::string("(null)")));
        require_fit(d);
        PipelineImpl* p = (PipelineImpl*)d.p->handle;
        if (d.barrier && k) {
            VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
            mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
            mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT |
                               VK_ACCESS_INDIRECT_COMMAND_READ_BIT;
            vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT |
                                     VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT,
                                 0, 1, &mb, 0, nullptr, 0, nullptr);
        }
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p->pipe);

        // Buffer args (in arg order) fill the shader's declared bindings in
        // ascending order; Arg::bind pins a specific binding instead. Inline
        // Arg::V bytes accumulate into the push-constant block.
        VkDescriptorSet dset = VK_NULL_HANDLE;
        uint8_t pc_bytes[128]; size_t pc_len = 0;
        if (!p->bindings.empty()) {
            VkDescriptorSetAllocateInfo dai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
            dai.descriptorPool = dpool;
            dai.descriptorSetCount = 1;
            dai.pSetLayouts = &p->dset_layout;
            vk_check(vkAllocateDescriptorSets(i.dev, &dai, &dset), "vkAllocateDescriptorSets");
        }
        std::vector<VkWriteDescriptorSet> wrs;
        std::vector<VkDescriptorBufferInfo> infos;
        infos.reserve(64);  // keep pointer-stable for wrs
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
            for (uint32_t e = 0; e < want; ++e) {
                const Buffer* src = (e == 0) ? a.buf
                    : (e <= (uint32_t)(a.n_bufs - 1) ? a.extra[e - 1] : a.buf);
                const BufferImpl* bi;
                VkDeviceSize local;
                resolve(src, a.off, bi, local);
                VkDescriptorBufferInfo dbi{bi->buf, local,
                    (bi->size > local) ? (bi->size - local) : 1};
                infos.push_back(dbi);
            }
            VkWriteDescriptorSet wr{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
            wr.dstSet = dset;
            wr.dstBinding = binding;
            wr.dstArrayElement = 0;
            wr.descriptorCount = want;
            wr.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            wr.pBufferInfo = &infos[base];
            wrs.push_back(wr);
        }
        size_t n_written = 0;
        {
            std::vector<char> seen(p->bindings.size(), 0);
            for (auto& w : wrs)
                for (size_t q = 0; q < p->bindings.size(); ++q)
                    if (p->bindings[q].first == w.dstBinding && !seen[q]) {
                        seen[q] = 1; ++n_written; break;
                    }
        }
        if (n_written < p->bindings.size())
            fatal("run_graph", "under-filled descriptors: " +
                  (d.p ? d.p->name : std::string("?")) + " declared=" +
                  std::to_string(p->bindings.size()) + " written=" +
                  std::to_string(n_written));
        if (!wrs.empty())
            vkUpdateDescriptorSets(i.dev, (uint32_t)wrs.size(), wrs.data(), 0, nullptr);
        if (dset)
            vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p->layout, 0, 1,
                                    &dset, 0, nullptr);
        if (getenv("VK_RT_DEBUG"))
            fprintf(stderr, "[run_graph] k=%zu writes=%zu pc_len=%zu dset=%p pipe=%p\n",
                    k, wrs.size(), pc_len, (void*)dset, (void*)p->pipe);
        if (pc_len)
            vkCmdPushConstants(cb, p->layout, VK_SHADER_STAGE_COMPUTE_BIT, 0,
                               (uint32_t)pc_len, pc_bytes);

        if (getenv("VK_RT_FILLTEST")) {
            for (const Arg& a : d.args)
                if (a.buf) {
                    const BufferImpl* bi = (const BufferImpl*)a.buf->handle;
                    vkCmdFillBuffer(cb, bi->buf, 0, 16, 0xDEADBEEF);
                }
        }
        if (d.indirect)
            vkCmdDispatchIndirect(cb, ((BufferImpl*)d.indirect->handle)->buf, d.ind_off);
        else
            vkCmdDispatch(cb, d.grid[0], d.grid[1], d.grid[2]);
    }
    vkEndCommandBuffer(cb);

    VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    VkFence fence;
    vkCreateFence(i.dev, &fci, nullptr, &fence);
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cb;
    double t0 = now_s();
    vkQueueSubmit(i.queue, 1, &si, fence);
    vkWaitForFences(i.dev, 1, &fence, VK_TRUE, UINT64_MAX);
    double gpu = now_s() - t0;  // wall-time stand-in until timestamp queries land
    vkDestroyFence(i.dev, fence, nullptr);
    vkFreeCommandBuffers(i.dev, i.pool, 1, &cb);
    vkDestroyDescriptorPool(i.dev, dpool, nullptr);
    return gpu;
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
