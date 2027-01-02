// Emulate a Windows header included after the C++ standard library.
#include <algorithm>
#include <string_view>

// Simulate Win32 aliases at the declaration and use sites. Each header must restore its caller's alias.
#define PROVIDER_TEST_STRINGIFY_IMPL(x) #x
#define PROVIDER_TEST_STRINGIFY(x) PROVIDER_TEST_STRINGIFY_IMPL(x)
#define DeviceCapabilities DeviceCapabilitiesA
#include "strata/execution/capabilities.hpp"
static_assert(std::string_view{PROVIDER_TEST_STRINGIFY(DeviceCapabilities)} == "DeviceCapabilitiesA");
#undef DeviceCapabilities

#define DeviceCapabilities DeviceCapabilitiesW
#ifndef min
#define min(a, b) failed_macro_expansion
#endif
#include "../src/backends/cuda/provider.hpp"
#undef min
static_assert(std::string_view{PROVIDER_TEST_STRINGIFY(DeviceCapabilities)} == "DeviceCapabilitiesW");
#undef DeviceCapabilities
#undef PROVIDER_TEST_STRINGIFY
#undef PROVIDER_TEST_STRINGIFY_IMPL

#include "../src/backends/cuda/startup.hpp"
#include "../src/backends/cuda/prepared_moe.hpp"
#include "../src/backends/cuda/schedule_scope.hpp"
#include "strata/core/layer_ar_plan.hpp"
#include <cstdio>
#include <cstdlib>
#include <type_traits>

using namespace strata::execution;
using namespace strata::operations;
using namespace strata::cuda_provider;

#define CHECK(expr) do { if (!(expr)) { std::fprintf(stderr, "line %d failed: %s\n", __LINE__, #expr); std::exit(1); } } while (false)

int main() {
    CHECK(strata::parse_emulated_cc(nullptr) == 0);
    CHECK(strata::parse_emulated_cc("120") == 0);
    CHECK(strata::parse_emulated_cc("121") == 121);
    CHECK(strata::parse_emulated_cc("86") == 86);
    CHECK(strata::parse_emulated_cc("62") == 0);
    static_assert(std::is_same_v<decltype(Profile::device), DeviceCapabilities>);
    static_assert(std::is_trivially_copyable_v<DeviceCapabilities>);
    static_assert(std::is_trivially_copyable_v<ProviderPolicy>);
    static_assert(std::is_trivially_copyable_v<MoEBlockDesc>);
    static_assert(!std::is_assignable_v<DeviceCapabilities&, DeviceCapabilities>);
    const DeviceLimits limits{170, 48, 102400, 101376, 96ull << 20, 32ull << 30, 1024};
    const DeviceCapabilities rtx{Backend::cuda, 120, limits, false};
    const DeviceCapabilities gb{Backend::cuda, 121, {48, 48, 102400, 101376, 0, 0, 1024}, true};
    const DeviceCapabilities small{Backend::cuda, 120, {79, 48, 102400, 101376, 0, 0, 1024}, false};
    const DeviceCapabilities edge{Backend::cuda, 120, {80, 48, 102400, 101376, 0, 0, 1024}, false};
    const auto blackwell = snapshot(rtx, {});
    const auto spark = snapshot(gb, {});
    CHECK(spark.device.unified_memory && spark.tuning == Tuning::sm121);
    CHECK(blackwell.tuning == Tuning::sm120_large);
    CHECK(snapshot(small, {}).tuning == Tuning::sm120_small);
    CHECK(snapshot(edge, {}).tuning == Tuning::sm120_large);
    for (auto b : {Backend::cpu, Backend::hip, Backend::sycl, Backend::metal}) {
        const auto other = snapshot({b, 120, limits, false}, {});
        CHECK(other.tuning == Tuning::unsupported);
        CHECK(!accepts(other, {13000, Image::family120f, true}));
        CHECK(!accepts(other, {13000, Image::portable, true}));
    }
    for (int cc : {52, 60, 61, 70, 75, 80, 86, 89, 90, 100, 103, 110, 120, 121}) {
        const auto p = snapshot({Backend::cuda, cc, limits, false}, {});
        CHECK(p.tuning != Tuning::unsupported);
        CHECK(p.dp4a == (cc >= 61));
        CHECK(accepts(p, {13000, Image::family120f, true}) == (cc == 120 || cc == 121));
        CHECK(accepts(p, {13000, Image::specific120a, true}) == (cc == 120));
        CHECK(accepts(p, {13000, Image::specific121a, true}) == (cc == 121));
    }
    CHECK(snapshot({Backend::cuda, 80, limits, false}, {}).tuning !=
          snapshot({Backend::cuda, 86, limits, false}, {}).tuning);
    const DeviceCapabilities turing{Backend::cuda, 75, limits, false};
    const auto startup = parse_startup("120", nullptr, nullptr, nullptr, "v1", nullptr);
    CHECK(startup.compatibility.emulate == 0 && startup.compatibility.volta_forever);
    CHECK(startup.for_device(8, Tier::device).expert_mode == 8);
    CHECK(startup.for_device(0, Tier::device).expert_mode == 0);
    const auto forced = parse_startup("61", "0", "0", "libvolta_forever.so", "v1", "1");
    CHECK(!forced.compatibility.volta_forever && forced.compatibility.emulate == 61);
    CHECK(forced.for_device(8, Tier::device).expert_mode == 0 && forced.for_device(8, Tier::device).explicit_mode);
    CHECK(snapshot({Backend::cuda, 85, limits, false}, startup.compatibility).hardware_code == 85);
    const auto vf = snapshot(turing, startup.compatibility);
    CHECK(vf.tuning == Tuning::volta_proxy && vf.device.reported_code == 75 && vf.hardware_code == 70);
    CHECK(vf.dp4a && !vf.turing_mma && vf.graph_threads == 512 && vf.lazy_by_default);
    CHECK(snapshot(turing, {}).turing_mma && snapshot(turing, {}).graph_threads == 1024);
    CHECK(snapshot(turing, {true, 86}).graph_threads == 512);
    CHECK(!snapshot(turing, {true, 86}).turing_mma);
    const auto invalid = snapshot(rtx, {false, 62});
    CHECK(invalid.tuning == Tuning::unsupported && !invalid.dp4a && !invalid.turing_mma);
    const auto lowered = snapshot(rtx, {false, 60});
    CHECK(!lowered.dp4a && !accepts(lowered, {13000, Image::specific120a, true}));
    CHECK(!accepts(snapshot(turing, {false, 121}), {13000, Image::specific121a, true}));
    CHECK(!accepts(blackwell, {12090, Image::specific120a, true}));
    CHECK(!accepts(blackwell, {13000, Image::absent, true}));
    CHECK(!accepts(blackwell, {13000, Image::family120f, false}));
    CHECK(!ple_default(blackwell, 12080) && ple_default(blackwell, 12090));
    CHECK(ple_default(snapshot({Backend::hip, 120, limits, false}, {}), 12080));
    CHECK(!ple_default(snapshot(rtx, {false, 86}), 12080));

    for (const char* input : {"", "auto", " 8", "8 ", "3x", "-1", "+1", "9", "922337203685477580799"}) {
        const auto cfg = parse_startup(nullptr, input, nullptr, nullptr, nullptr, nullptr).for_device(8, Tier::device);
        CHECK(!cfg.explicit_mode && cfg.expert_mode == 8);
    }
    CHECK(parse_expert_mode("0") == 0 && parse_expert_mode("8") == 8);

    constexpr std::uint64_t gb_bytes = 1ull << 30;
    auto ada = limits;
    ada.processors = 128;
    ada.memory_bytes = 24 * gb_bytes;
    const DeviceCapabilities stock_ada{Backend::cuda, 89, ada, false};
    ada.memory_bytes *= 2;
    const DeviceCapabilities mod_ada{Backend::cuda, 89, ada, false};
    CHECK(stock_ada.allocatable(23 * gb_bytes, gb_bytes) == 22 * gb_bytes);
    CHECK(mod_ada.allocatable(47 * gb_bytes, gb_bytes) == 46 * gb_bytes);
    CHECK(mod_ada.allocatable(16 * gb_bytes, gb_bytes) == 15 * gb_bytes);
    CHECK(mod_ada.allocatable(49 * gb_bytes, gb_bytes) == 47 * gb_bytes);
    CHECK(mod_ada.allocatable(4, 9) == 0);
    CHECK(snapshot(stock_ada, {}).tuning == snapshot(mod_ada, {}).tuning);
    CHECK(snapshot(stock_ada, {}).shared_per_block == snapshot(mod_ada, {}).shared_per_block);
    CHECK(!accepts(snapshot(mod_ada, {}), {13000, Image::family120f, true}));
    CHECK(!accepts(snapshot(turing, {false, 86}), {13000, Image::portable, true}));
    CHECK(!accepts(snapshot(rtx, {false, 121}), {13000, Image::family120f, true}));
    CHECK(!accepts(snapshot(gb, {false, 121}), {13000, Image::family120f, true}));
    CHECK(snapshot(rtx, {false, 80}).shared_per_block == 101376);

    const auto policy = resolve_policy({-1, 8, Tier::device});
    const auto family = resolve_policy({-1, 8, Tier::family});
    const auto common = resolve_policy({-1, 8, Tier::portable});
    const MoEBlockDesc op{16, {8, 2048, 512}, 12, 13, 256, {true, true, 8, 8, 8},
                          true, {Quality::bitwise, 17, {Backend::cuda, Placement::all_gpu, 1}}};
    CHECK(op.max_active_groups() == 128);
    auto big = op;
    big.rows = 2147483647;
    CHECK(big.max_active_groups() == 256);
    big.num_experts = 4;
    CHECK(big.max_active_groups() == 0);
    const Variant baseline{{1, 101}, {13000, Image::portable, true}, Tier::portable, 8, 256, 1024, 4096,
                            Combine::rank_order, 32, 12, 13, op.geometry, false, 52};
    auto alt = baseline;
    alt.id.implementation = 2;
    alt.tier = Tier::family;
    alt.image.target = Image::family120f;
    alt.requires_all_resident = true;
    auto make = [&](Profile profile, ProviderPolicy p) {
        return Provider(profile, p, 13000, 8, false, true);
    };
    const auto provider = make(blackwell, policy);
    const auto candidate = [&](const Variant& v) { return provider.assess_candidate(op, v, 4096); };
    CHECK(candidate(baseline) == Reason::unqualified);
    CHECK(candidate(alt) == Reason::unqualified);
    CHECK(make(blackwell, common).assess_candidate(op, alt, 4096) == Reason::policy);
    CHECK(make(blackwell, family).assess_candidate(op, alt, 4096) == Reason::unqualified);
    CHECK(make(blackwell, resolve_policy({0, 8, Tier::device})).assess_candidate(op, alt, 4096) == Reason::policy);
    CHECK(provider.assess_candidate(op, alt, 4095) == Reason::workspace);
    auto device = alt;
    device.image.target = Image::specific120a;
    device.tier = Tier::device;
    CHECK(make(blackwell, family).assess_candidate(op, device, 4096) == Reason::policy);
    device.image.target = Image::portable;
    CHECK(make(blackwell, family).assess_candidate(op, device, 4096) == Reason::policy);
    auto hybrid = op;
    hybrid.all_resident = false;
    CHECK(provider.assess_candidate(hybrid, alt, 4096) == Reason::placement);
    CHECK(provider.assess_candidate(hybrid, baseline, 4096) == Reason::unqualified);
    auto greedy = op;
    greedy.contract.quality = Quality::unchecked;
    CHECK(provider.assess_candidate(greedy, alt, 4096) == Reason::unqualified);
    auto other = baseline;
    other.geometry = {4, 4096, 1536};
    CHECK(candidate(other) == Reason::unsupported);
    auto desc = op;
    desc.geometry = other.geometry;
    CHECK(provider.assess_candidate(desc, other, 4096) == Reason::unqualified);
    auto bad = alt;
    bad.combine = Combine::unordered;
    CHECK(candidate(bad) == Reason::combine_order);
    bad = baseline;
    bad.threads = 1024;
    CHECK(make(vf,policy).assess_candidate(op, bad, 4096) == Reason::launch);
    const auto sm75 = make(snapshot(rtx, {false, 75}),policy);
    bad.shared_per_block = 70 * 1024;
    CHECK(sm75.assess_candidate(op, bad, 4096) == Reason::launch);
    bad.shared_per_block = 64 * 1024;
    CHECK(sm75.assess_candidate(op, bad, 4096) == Reason::unqualified);
    bad.min_isa = 80;
    CHECK(sm75.assess_candidate(op, bad, 4096) == Reason::unsupported);
    for (int field=0; field<2; ++field) {
        auto unknown = limits;
        if (field == 0) unknown.graph_threads = 0;
        else unknown.shared_per_block = 0;
        CHECK(make(snapshot({Backend::cuda,120,unknown,false},{}),policy).assess_candidate(op,alt,4096) == Reason::launch);
    }
    const Qualification coverage{key(blackwell,op,alt), (1ULL << 15) | (1ULL << 23)};
    CHECK(coverage.covers(key(blackwell,op,alt)));
    auto changed = op;
    changed.rows = 24;
    CHECK(coverage.covers(key(blackwell,changed,alt)));
    for (int gap : {0, 17, 18, 32, 65}) {
        changed.rows = gap;
        CHECK(!coverage.covers(key(blackwell,changed,alt)));
    }
    CHECK(!coverage.covers(key(blackwell,hybrid,alt)));
    CHECK(!coverage.covers(key(blackwell,greedy,alt)));
    CHECK(!coverage.covers(key(blackwell,op,device)));
    CHECK(!coverage.covers(key(blackwell,op,baseline)));
    for (int field=0; field<13; ++field) {
        auto k = alt;
        changed = op;
        switch (field) {
        case 0: changed.contract.reference++; break;
        case 1: changed.gate_up_type++; break;
        case 2: changed.down_type++; break;
        case 3: changed.num_experts++; break;
        case 4: changed.geometry.routes++; break;
        case 5: changed.geometry.hidden++; break;
        case 6: changed.shared.gated_combine = false; break;
        case 7: changed.shared.up_type++; break;
        case 8: changed.shared = {false,false,-1,-1,-1}; break;
        case 9: k.id.build++; break;
        case 10: k.id.implementation++; break;
        case 11: k.image.compiled_cudart++; break;
        case 12: k.threads *= 2; break;
        }
        CHECK(!coverage.covers(key(blackwell,changed,k)));
    }
    CHECK(provider.gated(op,true).reason == Reason::unsupported);
    changed = op;
    changed.contract.reference = 0;
    const auto selection = provider.gated(changed,true);
    CHECK(selection.kernel == GatedKernel::vector4);
    auto forged = baseline;
    forged.id = selection.id;
    forged.threads = 128;
    CHECK(provider.assess_candidate(changed,forged,4096) == Reason::unqualified);
    CHECK(provider.gated(changed,false).kernel == GatedKernel::scalar);
    changed.all_resident = false;
    CHECK(provider.gated(changed,true).reason == Reason::unsupported);
    changed.contract = NumericalContract::stock(Backend::cuda, false);
    CHECK(provider.gated(changed,true).reason == Reason::placement);
    // Expert placement depends on the layer, including nonzero stage offsets.
    const int32_t slots[]{-1,-1, 0,1, 2,-1, 3,4};
    const auto placement = strata::core::build_layer_ar_schedule(true, slots, 1, 4, 2);
    CHECK(placement.active && placement.resident_count == 2);
    CHECK(placement.resident(false,1) && !placement.resident(false,2) && placement.resident(false,3));
    CHECK(!placement.resident(false,0) && placement.resident(true,2));
    const auto card = [](int cc, ExpertDefaults choices = {}) {
        return resolve_experts(cc,cc,choices,Tier::portable);
    };
    CHECK(card(60).expert_mode == 8 && card(61).expert_mode == 8);
    CHECK(card(70).expert_mode == 0 && card(75).expert_mode == 4);
    CHECK(card(120).expert_mode == 0 && card(121).expert_mode == 8);
    ExpertDefaults cfg{};
    cfg.table = 8;
    auto auto8 = card(120,cfg);
    CHECK(auto8.expert_mode == 8 && !auto8.explicit_mode);
    cfg.requested = 0;
    CHECK(card(120,cfg).expert_mode == 0 && card(120,cfg).explicit_mode);
    cfg.requested = -1;
    cfg.malformed = true;
    CHECK(!predict_route(card(120,cfg),120,64,0,-1).supported);
    CHECK(predict_route(auto8,120,64,4,-1).gate == 0);
    CHECK(predict_route(auto8,120,64,0,-1).gate == 8);
    CHECK(predict_route(auto8,120,4,4,-1).gate == 8);
    CHECK(predict_route(auto8,120,3,4,-1).gate == 8);
    CHECK(predict_route(auto8,120,64,0,4).gate == 4);
    CHECK(predict_route(auto8,120,64,4,4).gate == 0);
    CHECK(!predict_route(auto8,120,0,0,-1).supported);
    CHECK(!predict_route(auto8,120,8,-1,-1).supported);
    CHECK(predict_route(card(75),75,30,0,-1).down == 4);
    CHECK(predict_route(card(75),75,31,0,-1).down == 0);
    CHECK(predict_route(card(75),75,31,0,4).down == 4);
    cfg = {};
    cfg.requested = 4;
    CHECK(predict_route(card(75,cfg),75,31,0,-1).down == 4);
    cfg = {};
    cfg.volta = true;
    CHECK(card(70,cfg).expert_mode == 8);
    cfg = {};
    cfg.turing = false;
    CHECK(card(75,cfg).expert_mode == 0);
    CHECK(resolve_experts(120,75,{},Tier::portable).expert_mode == 4);
    CHECK(resolve_experts(120,60,{},Tier::portable).expert_mode == 0);

    // Exercise prepared_moe, dense, paired_q8, and schedule_scope seam headers on CPU.
    MoEBlockDesc prepared_op = op;
    prepared_op.contract = NumericalContract::stock(Backend::cuda, true);
    const auto prepared = prepare_moe(provider, prepared_op, true);
    CHECK(prepared.decision.reason == Reason::eligible && prepared.decision.kernel == GatedKernel::vector4);
    CHECK(prepared.resident_route.claimed() && prepared.resident_route.path == RoutedPath::fused_gu_m8);
    alignas(16) float buf_a[4]{}, buf_b[4]{}, buf_c[4]{}, buf_d[4]{}, buf_e[4]{};
    int dummy_stream = 0;
    BoundMoEBlock bound{};
    CHECK(bound.begin(prepared, 0, 0, prepared_op, {buf_a, buf_b, buf_c, buf_d, buf_e, &dummy_stream}));
    CHECK(!bound.begin(prepared, 0, 0, prepared_op, {buf_a, buf_b, buf_c, buf_d, buf_e, &dummy_stream}));
    CHECK(bound.finish(0, 0, [](GatedKernel k, const MoEBlockDesc&, const CombineBindings&) { return k; }));
    CHECK(!bound.finish(0, 0, [](GatedKernel k, const MoEBlockDesc&, const CombineBindings&) { return k; }));

    const DenseDevice dev{13000, 120, 120, 170, false, true};
    CHECK(dev.qualify() == DenseReason::selected);
    CHECK(prepare_gr(dev, 16, 2048, 4, 256, false, false, true, false).reason == DenseReason::selected);
    CHECK(prepare_gr(dev, 24, 2048, 4, 256, false, false, true, false).reason == DenseReason::shape);
    CHECK(prepare_gr(dev, 24, 2048, 4, 256, false, false, true, true).reason == DenseReason::selected);
    const auto sel = prepare_selector(dev, {true, false, false, false, 1024, 256, 64, 4096, 4096, 1ull << 20, 4096, 4096});
    CHECK(sel.reason == DenseReason::selected && sel.rows == selector_rows && sel.offset == 4096);
    CHECK(paired_shape(2048, 32, 8192, 4096, 0) && !paired_shape(2048, 16, 8192, 4096, 0));
    CHECK(qualify_paired(true, 32, 120, 170, 13000, 1, 65536));
    CHECK(!qualify_paired(true, 16, 120, 170, 13000, 1, 65536));
    CHECK(supports_whole_q6(120, 120));
    CHECK(!supports_whole_q6(120, 89));
    CHECK(!supports_whole_q6(120, 0));
    CHECK(!supports_whole_q6(90, 120));
    const auto fast = qualify_schedule({false, false, true, true, true}, {120, 170, 13000, true, false, false, 101376});
    CHECK(fast.routed_queue && fast.gdn_inline && fast.int8_staged && fast.any());
    CHECK(!qualify_schedule(fast, {120, 170, 13000, false, false, false, 101376}).any());
    CHECK(!qualify_schedule(fast, {120, 170, 13000, true, true, false, 101376}).any());
    CHECK(!qualify_schedule(fast, {90, 170, 13000, true, false, false, 101376}).any());
    const auto alias = qualify_schedule({false, true, true, true, true}, {120, 170, 13000, true, false, true, 101376});
    CHECK(alias.gdn_inline && alias.gdn_inline_double_stage);
    {
        ScheduleScope outer(fast);
        { ScheduleScope inner({}); CHECK(!active_schedule.any()); }
        CHECK(active_schedule.int8_staged);
    }
    const auto sched = qualify_schedule({true, true}, {120, 170, 13000, true, false, false, 101376});
    CHECK(sched.routed_whole_stage && sched.gdn_inline_double_stage && sched.any());
    CHECK(!active_schedule.any());
    {
        ScheduleScope scope(sched);
        CHECK(active_schedule.routed_whole_stage && active_schedule.gdn_inline_double_stage);
    }
    CHECK(!active_schedule.any());

    // Qwen4 NVFP4 (40, 40) routed dispatch: mode 8 non-strided uses sub-warp direct path; mode 0 / strided decline.
    {
        const auto nv_policy_m8 = resolve_policy({8, 8, Tier::device});
        const auto nv_policy_m0 = resolve_policy({0, 8, Tier::device});
        const MoEBlockDesc nv_op{16, {8, 2048, 512}, 40, 40, 256, {true, true, 8, 8, 8},
                                 true, NumericalContract::stock(Backend::cuda, true)};
        const auto nv_m8 = make(blackwell, nv_policy_m8).prepare_routed({nv_op, 128, 0, true});
        CHECK(nv_m8.path == RoutedPath::nvfp4_subwarp_m8);
        CHECK(nv_m8.threads == 256 && nv_m8.claimed() && nv_m8.direct() && !nv_m8.streaming);
        const auto nv_strided = make(blackwell, nv_policy_m8).prepare_routed({nv_op, 128, 64, true});
        CHECK(nv_strided.path == RoutedPath::legacy_passthrough && !nv_strided.claimed() && !nv_strided.direct());
        const auto nv_m0 = make(blackwell, nv_policy_m0).prepare_routed({nv_op, 128, 0, true});
        CHECK(nv_m0.path == RoutedPath::legacy_passthrough && !nv_m0.claimed() && !nv_m0.direct());
    }

    std::puts("MoE provider eligibility checks passed");
}
