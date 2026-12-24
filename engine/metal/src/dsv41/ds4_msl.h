// The dsv41 engine's own kernels: src/engine/msl in the source tree, metal/engine-msl beside the executable in a package.
#pragma once

#include "resource_path.h"

#include <string>

namespace strata::dsv41::metal_host {

inline std::string engine_msl(const char* file) {
    return strata_metal::resource("STRATA_METAL_ENGINE_KERNELS", "engine-msl", STRATA_METAL_ENGINE_KERNELS_DEFAULT) + "/" + file;
}

}  // namespace strata::dsv41::metal_host
