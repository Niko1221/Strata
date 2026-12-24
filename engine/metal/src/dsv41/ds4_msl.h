// The dsv41 engine's own kernels: src/engine/msl in the source tree, metal/engine-msl beside the executable in a package.
#pragma once

#include "resource_path.h"

#include <filesystem>
#include <string>

namespace strata::dsv41::metal_host {

// The runtime resolves relative paths inside metal/kernels. Engine shaders live in a separate directory.
inline std::string engine_msl(const char* name) {
    const char* env = "STRATA_METAL_ENGINE_KERNELS";
    const char* value = std::getenv(env);
    const auto dir = strata_metal::resource(value && *value ? env : nullptr, "engine-msl", STRATA_METAL_ENGINE_KERNELS_DEFAULT);
    return (std::filesystem::absolute(dir) / name).string();
}

}  // namespace strata::dsv41::metal_host
