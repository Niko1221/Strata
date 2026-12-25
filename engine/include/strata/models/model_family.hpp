#pragma once

// Unified constexpr registry of Strata model family descriptors.
// Does not modify existing runtime dispatch paths or strata::ModelFamily.

#include "strata/models/hy4/descriptor.hpp"
#include "strata/models/inkling2/descriptor.hpp"
#include "strata/models/ling32/descriptor.hpp"
#include "strata/models/nemochonk/descriptor.hpp"
#include "strata/models/qwen4/descriptor.hpp"
#include "strata/models/types.hpp"

#include <array>
#include <string_view>

namespace strata::models {

inline constexpr std::array<ModelFamilyDescriptor, 5> kAllFamilies{{
    qwen4::kDescriptor,
    nemochonk::kDescriptor,
    ling32::kDescriptor,
    hy4::kDescriptor,
    inkling2::kDescriptor,
}};

constexpr const std::array<ModelFamilyDescriptor, 5>& all_families() noexcept {
    return kAllFamilies;
}

constexpr const ModelFamilyDescriptor* find_family(FamilyId id) noexcept {
    for (const auto& desc : kAllFamilies) {
        if (desc.id == id) return &desc;
    }
    return nullptr;
}

constexpr const ModelFamilyDescriptor* find_family(std::string_view arch) noexcept {
    for (const auto& desc : kAllFamilies) {
        if (desc.arch_key == arch) return &desc;
    }
    if (arch == qwen4::kCompatArchKey || arch == qwen4::kPackDir) {
        return find_family(FamilyId::qwen4_moe);
    }
    if (arch == "bailing_moe_v3_vl" || arch == "bailing_moe_v3_vision" || arch == "ling_3_2_air") {
        return find_family(FamilyId::ling32_air);
    }
    if (arch == "inkling2" || arch == "inkling2_loop_text") {
        return find_family(FamilyId::inkling2_loop);
    }
    if (arch == "hy4flash") {
        return find_family(FamilyId::hy4_flash);
    }
    if (arch == "nemochonk") {
        return find_family(FamilyId::nemochonk_nano);
    }
    return nullptr;
}

} // namespace strata::models
