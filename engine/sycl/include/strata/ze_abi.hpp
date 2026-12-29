// include/strata/ze_abi.hpp - Dynamic Level Zero C ABI loader for Windows & Linux SYCL.
//
// Provides Level Zero Core types and runtime-resolved entry points (`ze_loader.dll` on Windows,
// `libze_loader.so.1` on Linux) for:
//   1. Hardware Copy Engine (`bcs0`) immediate command lists (`copy_queue.cpp`),
//   2. Uncached host doorbell memory (`ZE_HOST_MEM_ALLOC_FLAG_BIAS_UNCACHED`, `sycl_queue.hpp`),
//   3. Level Zero Virtual Memory Management (`zeVirtualMemReserve` / `zePhysicalMemCreate` / `zeVirtualMemMap`, `vmm.cpp`),
//   4. Expert-parallel cross-context IPC device memory (`zeMemAllocDevice` / `zeMemGetIpcHandle` / `zeMemOpenIpcHandle`, `ep_mem.hpp`),
// with zero compile-time dependency on an external Level Zero SDK and zero direct PE/ELF link imports.
#pragma once

#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/backend/level_zero.hpp>

#if defined(__has_include)
#if __has_include(<level_zero/ze_api.h>)
#include <level_zero/ze_api.h>
#define STRATA_ZE_SDK_HEADER 1
#endif
#endif

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#define STRATA_ZE_CALL __cdecl
#else
#include <dlfcn.h>
#define STRATA_ZE_CALL
#endif

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

#include "strata/ze_loader_select.hpp"

#ifndef STRATA_ZE_SDK_HEADER
extern "C" {

typedef struct _ze_context_handle_t* ze_context_handle_t;
typedef struct _ze_device_handle_t* ze_device_handle_t;
typedef struct _ze_command_list_handle_t* ze_command_list_handle_t;
typedef struct _ze_event_handle_t* ze_event_handle_t;
typedef struct _ze_physical_mem_handle_t* ze_physical_mem_handle_t;

typedef int32_t ze_result_t;
enum {
    ZE_RESULT_SUCCESS = 0,
    ZE_RESULT_ERROR_OUT_OF_HOST_MEMORY = 0x70000001,
    ZE_RESULT_ERROR_OUT_OF_DEVICE_MEMORY = 0x70000002,
    ZE_RESULT_ERROR_UNSUPPORTED_FEATURE = 0x78000003,
};

typedef uint32_t ze_structure_type_t;
enum {
    ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC = 0x0000000f,
    ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC = 0x00000013,
    ZE_STRUCTURE_TYPE_HOST_MEM_ALLOC_DESC = 0x00000014,
    ZE_STRUCTURE_TYPE_PHYSICAL_MEM_DESC = 0x00000017,
    ZE_STRUCTURE_TYPE_COMMAND_QUEUE_GROUP_PROPERTIES = 0x00020006,
};

typedef uint32_t ze_command_queue_group_property_flags_t;
enum {
    ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COMPUTE = (1u << 0),
    ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COPY = (1u << 1),
};

typedef struct _ze_command_queue_group_properties_t {
    ze_structure_type_t stype;
    void* pNext;
    ze_command_queue_group_property_flags_t flags;
    size_t maxMemoryFillPatternSize;
    uint32_t numQueues;
} ze_command_queue_group_properties_t;

typedef uint32_t ze_command_queue_flags_t;
enum {
    ZE_COMMAND_QUEUE_FLAG_EXPLICIT_ONLY = (1u << 0),
    ZE_COMMAND_QUEUE_FLAG_IN_ORDER = (1u << 1),
};

typedef int32_t ze_command_queue_mode_t;
enum {
    ZE_COMMAND_QUEUE_MODE_DEFAULT = 0,
    ZE_COMMAND_QUEUE_MODE_SYNCHRONOUS = 1,
    ZE_COMMAND_QUEUE_MODE_ASYNCHRONOUS = 2,
};

typedef int32_t ze_command_queue_priority_t;
enum {
    ZE_COMMAND_QUEUE_PRIORITY_NORMAL = 0,
    ZE_COMMAND_QUEUE_PRIORITY_PRIORITY_LOW = 1,
    ZE_COMMAND_QUEUE_PRIORITY_PRIORITY_HIGH = 2,
};

typedef struct _ze_command_queue_desc_t {
    ze_structure_type_t stype;
    const void* pNext;
    uint32_t ordinal;
    uint32_t index;
    ze_command_queue_flags_t flags;
    ze_command_queue_mode_t mode;
    ze_command_queue_priority_t priority;
} ze_command_queue_desc_t;

typedef uint32_t ze_device_mem_alloc_flags_t;
enum {
    ZE_DEVICE_MEM_ALLOC_FLAG_BIAS_CACHED = (1u << 0),
    ZE_DEVICE_MEM_ALLOC_FLAG_BIAS_UNCACHED = (1u << 1),
};

typedef struct _ze_device_mem_alloc_desc_t {
    ze_structure_type_t stype;
    const void* pNext;
    ze_device_mem_alloc_flags_t flags;
    uint32_t ordinal;
} ze_device_mem_alloc_desc_t;

typedef uint32_t ze_host_mem_alloc_flags_t;
enum {
    ZE_HOST_MEM_ALLOC_FLAG_BIAS_CACHED = (1u << 0),
    ZE_HOST_MEM_ALLOC_FLAG_BIAS_UNCACHED = (1u << 1),
    ZE_HOST_MEM_ALLOC_FLAG_BIAS_WRITE_COMBINED = (1u << 2),
};

typedef struct _ze_host_mem_alloc_desc_t {
    ze_structure_type_t stype;
    const void* pNext;
    ze_host_mem_alloc_flags_t flags;
} ze_host_mem_alloc_desc_t;

#ifndef ZE_MAX_IPC_HANDLE_SIZE
#define ZE_MAX_IPC_HANDLE_SIZE 64
#endif

typedef struct _ze_ipc_mem_handle_t {
    char data[ZE_MAX_IPC_HANDLE_SIZE];
} ze_ipc_mem_handle_t;

typedef uint32_t ze_ipc_memory_flags_t;
enum {
    ZE_IPC_MEMORY_FLAG_BIAS_CACHED = (1u << 0),
    ZE_IPC_MEMORY_FLAG_BIAS_UNCACHED = (1u << 1),
};

typedef uint32_t ze_physical_mem_flags_t;
typedef struct _ze_physical_mem_desc_t {
    ze_structure_type_t stype;
    const void* pNext;
    ze_physical_mem_flags_t flags;
    size_t size;
} ze_physical_mem_desc_t;

typedef int32_t ze_memory_access_attribute_t;
enum {
    ZE_MEMORY_ACCESS_ATTRIBUTE_NONE = 0,
    ZE_MEMORY_ACCESS_ATTRIBUTE_READWRITE = 1,
    ZE_MEMORY_ACCESS_ATTRIBUTE_READONLY = 2,
};

}  // extern "C"
#endif  // STRATA_ZE_SDK_HEADER

namespace strata::ze {

struct Api {
    bool loaded = false;
    bool ambiguous = false;
    std::string loader_path;

    // Copy engine / queue group discovery & direct immediate copy (#6162)
    ze_result_t (STRATA_ZE_CALL *deviceGetCommandQueueGroupProperties)(
        ze_device_handle_t, uint32_t*, ze_command_queue_group_properties_t*) = nullptr;
    ze_result_t (STRATA_ZE_CALL *commandListCreateImmediate)(
        ze_context_handle_t, ze_device_handle_t, const ze_command_queue_desc_t*, ze_command_list_handle_t*) = nullptr;
    ze_result_t (STRATA_ZE_CALL *commandListAppendMemoryCopy)(
        ze_command_list_handle_t, void*, const void*, size_t, ze_event_handle_t, uint32_t, ze_event_handle_t*) = nullptr;
    ze_result_t (STRATA_ZE_CALL *commandListHostSynchronize)(
        ze_command_list_handle_t, uint64_t) = nullptr;

    // Uncached host memory & cross-context IPC device memory
    ze_result_t (STRATA_ZE_CALL *memAllocDevice)(
        ze_context_handle_t, const ze_device_mem_alloc_desc_t*, size_t, size_t, ze_device_handle_t, void**) = nullptr;
    ze_result_t (STRATA_ZE_CALL *memAllocHost)(
        ze_context_handle_t, const ze_host_mem_alloc_desc_t*, size_t, size_t, void**) = nullptr;
    ze_result_t (STRATA_ZE_CALL *memFree)(
        ze_context_handle_t, void*) = nullptr;
    ze_result_t (STRATA_ZE_CALL *memGetIpcHandle)(
        ze_context_handle_t, const void*, ze_ipc_mem_handle_t*) = nullptr;
    ze_result_t (STRATA_ZE_CALL *memOpenIpcHandle)(
        ze_context_handle_t, ze_device_handle_t, ze_ipc_mem_handle_t, ze_ipc_memory_flags_t, void**) = nullptr;
    ze_result_t (STRATA_ZE_CALL *memCloseIpcHandle)(
        ze_context_handle_t, const void*) = nullptr;

    // Level Zero Core Virtual Memory Management
    ze_result_t (STRATA_ZE_CALL *virtualMemQueryPageSize)(
        ze_context_handle_t, ze_device_handle_t, size_t, size_t*) = nullptr;
    ze_result_t (STRATA_ZE_CALL *virtualMemReserve)(
        ze_context_handle_t, const void*, size_t, void**) = nullptr;
    ze_result_t (STRATA_ZE_CALL *virtualMemFree)(
        ze_context_handle_t, const void*, size_t) = nullptr;
    ze_result_t (STRATA_ZE_CALL *physicalMemCreate)(
        ze_context_handle_t, ze_device_handle_t, ze_physical_mem_desc_t*, ze_physical_mem_handle_t*) = nullptr;
    ze_result_t (STRATA_ZE_CALL *physicalMemDestroy)(
        ze_context_handle_t, ze_physical_mem_handle_t) = nullptr;
    ze_result_t (STRATA_ZE_CALL *virtualMemMap)(
        ze_context_handle_t, const void*, size_t, ze_physical_mem_handle_t, size_t, ze_memory_access_attribute_t) = nullptr;
    ze_result_t (STRATA_ZE_CALL *virtualMemUnmap)(
        ze_context_handle_t, const void*, size_t) = nullptr;
    ze_result_t (STRATA_ZE_CALL *virtualMemSetAccessAttribute)(
        ze_context_handle_t, const void*, size_t, ze_memory_access_attribute_t) = nullptr;
};

inline const Api& api() {
    static Api& a = *new Api();
    static std::once_flag once;
    std::call_once(once, [] {
#if defined(_WIN32)
        // #9001 / #9053 (Q4-23): resolve the Level Zero loader the SYCL runtime initialized rather than
        // blindly opening System32's ze_loader.dll. Prefer HKLM\...\LevelZeroLoaderPath (matching
        // xe_telemetry_win.py:31), then an already-loaded module; if multiple distinct ze_loader.dll
        // copies are loaded and ambiguous, disable direct L0 calls cleanly and log every loaded path.
        std::vector<HMODULE> loaded_mods;
        std::vector<std::string> loaded_paths;
        windows_enumerate_ze_loaders(loaded_mods, loaded_paths);
        const std::string reg_val = windows_l0_loader_registry_path();
        const std::string reg_dll = join_registry_loader_path(reg_val);
        const bool reg_exists = windows_file_exists(reg_dll);
        const LoaderSelection sel = select_windows_loader(loaded_paths, reg_val, reg_exists);
        HMODULE h = nullptr;
        if (sel.action == LoaderAction::Ambiguous) {
            a.ambiguous = true;
            std::string paths;
            for (const std::string& p : sel.distinct_loaded) paths += (paths.empty() ? "" : ", ") + p;
            std::fprintf(stderr,
                         "strata: WARNING: multiple ze_loader.dll modules loaded (%s; LevelZeroLoaderPath=%s) — "
                         "disabling direct Level Zero calls to avoid dual-loader crash\n",
                         paths.c_str(), reg_val.empty() ? "(unset)" : reg_val.c_str());
            return;
        } else if (sel.action == LoaderAction::UseLoaded) {
            h = loaded_mods[sel.loaded_index];
            a.loader_path = sel.resolved_path;
        } else if (sel.action == LoaderAction::LoadPath) {
            h = LoadLibraryA(sel.resolved_path.c_str());
            if (h) a.loader_path = sel.resolved_path;
        } else {
            h = LoadLibraryA("ze_loader.dll");
            if (h) {
                char buf[MAX_PATH] = {};
                if (GetModuleFileNameA(h, buf, MAX_PATH) > 0) a.loader_path = buf;
            }
        }
        if (!h) return;
        auto sym = [&](const char* n) -> void* { return reinterpret_cast<void*>(GetProcAddress(h, n)); };
#else
        void* h = dlopen("libze_loader.so.1", RTLD_NOW | RTLD_NOLOAD);
        if (!h) h = dlopen("libze_loader.so.1", RTLD_NOW);
        if (!h) return;
        auto sym = [&](const char* n) -> void* { return dlsym(h, n); };
#endif
        a.deviceGetCommandQueueGroupProperties =
            reinterpret_cast<decltype(a.deviceGetCommandQueueGroupProperties)>(sym("zeDeviceGetCommandQueueGroupProperties"));
        a.commandListCreateImmediate =
            reinterpret_cast<decltype(a.commandListCreateImmediate)>(sym("zeCommandListCreateImmediate"));
        a.commandListAppendMemoryCopy =
            reinterpret_cast<decltype(a.commandListAppendMemoryCopy)>(sym("zeCommandListAppendMemoryCopy"));
        a.commandListHostSynchronize =
            reinterpret_cast<decltype(a.commandListHostSynchronize)>(sym("zeCommandListHostSynchronize"));
        a.memAllocDevice =
            reinterpret_cast<decltype(a.memAllocDevice)>(sym("zeMemAllocDevice"));
        a.memAllocHost =
            reinterpret_cast<decltype(a.memAllocHost)>(sym("zeMemAllocHost"));
        a.memFree =
            reinterpret_cast<decltype(a.memFree)>(sym("zeMemFree"));
        a.memGetIpcHandle =
            reinterpret_cast<decltype(a.memGetIpcHandle)>(sym("zeMemGetIpcHandle"));
        a.memOpenIpcHandle =
            reinterpret_cast<decltype(a.memOpenIpcHandle)>(sym("zeMemOpenIpcHandle"));
        a.memCloseIpcHandle =
            reinterpret_cast<decltype(a.memCloseIpcHandle)>(sym("zeMemCloseIpcHandle"));
        a.virtualMemQueryPageSize =
            reinterpret_cast<decltype(a.virtualMemQueryPageSize)>(sym("zeVirtualMemQueryPageSize"));
        a.virtualMemReserve =
            reinterpret_cast<decltype(a.virtualMemReserve)>(sym("zeVirtualMemReserve"));
        a.virtualMemFree =
            reinterpret_cast<decltype(a.virtualMemFree)>(sym("zeVirtualMemFree"));
        a.physicalMemCreate =
            reinterpret_cast<decltype(a.physicalMemCreate)>(sym("zePhysicalMemCreate"));
        a.physicalMemDestroy =
            reinterpret_cast<decltype(a.physicalMemDestroy)>(sym("zePhysicalMemDestroy"));
        a.virtualMemMap =
            reinterpret_cast<decltype(a.virtualMemMap)>(sym("zeVirtualMemMap"));
        a.virtualMemUnmap =
            reinterpret_cast<decltype(a.virtualMemUnmap)>(sym("zeVirtualMemUnmap"));
        a.virtualMemSetAccessAttribute =
            reinterpret_cast<decltype(a.virtualMemSetAccessAttribute)>(sym("zeVirtualMemSetAccessAttribute"));
        a.loaded = (a.memAllocHost != nullptr && a.memFree != nullptr);
    });
    return a;
}

}  // namespace strata::ze
