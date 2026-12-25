#include "strata/models/model_family.hpp"

#include <cstdio>
#include <cstdlib>

using namespace strata::models;

#define CHECK(expr)                                                                            \
    do {                                                                                       \
        if (!(expr)) {                                                                         \
            std::fprintf(stderr, "model_family_registry_test line %d failed: %s\n", __LINE__,  \
                         #expr);                                                               \
            std::exit(1);                                                                      \
        }                                                                                      \
    } while (false)

// Compile-time guarantees for constexpr lookup and validity.
static_assert(all_families().size() == 5);
static_assert(find_family(FamilyId::qwen4_moe) != nullptr);
static_assert(find_family(FamilyId::qwen4_moe)->valid());
static_assert(find_family("qwen4exp")->id == FamilyId::qwen4_moe);
static_assert(find_family("q4_lite")->id == FamilyId::qwen4_moe);
static_assert(find_family(FamilyId::nemochonk_nano)->moe.num_experts == 512);
static_assert(find_family(FamilyId::nemochonk_nano)->moe.top_k == 10);
static_assert(find_family(FamilyId::nemochonk_nano)->num_residual_streams == 3);
static_assert(find_family(FamilyId::ling32_air)->recurrence == RecurrenceKind::kda);
static_assert(find_family("bailing_moe_v3_vl")->id == FamilyId::ling32_air);
static_assert(find_family(FamilyId::hy4_flash)->has_ple_or_engram);
static_assert(find_family(FamilyId::inkling2_loop)->virtual_visits == 48);
static_assert(find_family(FamilyId::unknown) == nullptr);
static_assert(find_family("does_not_exist") == nullptr);

int main() {
    const auto& families = all_families();
    CHECK(families.size() == 5);

    // Every registered descriptor must be valid and have a unique FamilyId and arch_key.
    for (std::size_t i = 0; i < families.size(); ++i) {
        const auto& a = families[i];
        CHECK(a.valid());
        CHECK(!family_id_name(a.id).empty());
        CHECK(!recurrence_name(a.recurrence).empty());
        CHECK(!attention_name(a.attention).empty());
        CHECK(find_family(a.id) == &a);
        CHECK(find_family(a.arch_key) == &a);
        for (std::size_t j = i + 1; j < families.size(); ++j) {
            CHECK(a.id != families[j].id);
            CHECK(a.arch_key != families[j].arch_key);
        }
    }

    // Spot-check grounded architectural traits per family.
    const auto* q4 = find_family(FamilyId::qwen4_moe);
    CHECK(q4->recurrence == RecurrenceKind::gdn);
    CHECK(q4->attention == AttentionKind::qsa_indexer);
    CHECK(q4->moe.num_experts == 256 && q4->moe.top_k == 8);
    CHECK(q4->has_ple_or_engram);
    CHECK(q4->supports_nvfp4);
    CHECK(q4->alt_container_format == "gguf-pack");

    const auto* nc = find_family(FamilyId::nemochonk_nano);
    CHECK(nc->recurrence == RecurrenceKind::gdp_p3);
    CHECK(nc->attention == AttentionKind::nope_dsa_mqa);
    CHECK(nc->moe.num_experts == 512 && nc->moe.top_k == 10);
    CHECK(nc->has_wide_residual && nc->num_residual_streams == 3);
    CHECK(nc->tensors.tokenizer_kind == "tekken");

    const auto* l32 = find_family(FamilyId::ling32_air);
    CHECK(l32->recurrence == RecurrenceKind::kda);
    CHECK(l32->attention == AttentionKind::absorbed_mla);
    CHECK(l32->moe.num_layers == 42 && l32->moe.moe_layers == 40);

    const auto* hy4 = find_family(FamilyId::hy4_flash);
    CHECK(hy4->attention == AttentionKind::hybrid_mla_sliding);
    CHECK(hy4->moe.num_experts == 512 && hy4->moe.top_k == 16);
    CHECK(hy4->has_ple_or_engram);

    const auto* ink = find_family(FamilyId::inkling2_loop);
    CHECK(ink->recurrence == RecurrenceKind::short_conv_4tap);
    CHECK(ink->attention == AttentionKind::swa_rel_global);
    CHECK(ink->moe.num_layers == 24 && ink->virtual_visits == 48);
    CHECK(ink->supports_nvfp4);
    CHECK(!nc->supports_nvfp4 && !l32->supports_nvfp4 && !hy4->supports_nvfp4);

    std::printf("model_family_registry_test passed (%zu families)\n", families.size());
    return 0;
}
