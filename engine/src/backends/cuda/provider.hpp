#pragma once

// Windows maps this name to an ANSI or Unicode print API.
#pragma push_macro("DeviceCapabilities")
#undef DeviceCapabilities

// Preserve the caller's Windows macros without exposing them to standard headers.
#pragma push_macro("min")
#pragma push_macro("max")
#undef min
#undef max
#include "strata/backends/provider.hpp"
#include "strata/operations/moe_block.hpp"
#include "strata/operations/prepared_prefill.hpp"
#include "strata/operations/prefill_schedule.hpp"
#include <string_view>
#include <cmath>
#include <array>
#include <optional>
#pragma pop_macro("max")
#pragma pop_macro("min")

#include "paired_q8.hpp"
namespace strata::cuda_provider {
constexpr bool qualify_paired(bool request,int rows,int cc,int sms,int toolkit,
                              int devices,std::size_t optin) noexcept {
    return request && rows>=17 && rows<=32 && cc==120 && sms==170 && toolkit==13000 &&
           devices==1 && optin>=65536;
}

struct ScheduleLimits {
    int cc, sms, toolkit;
    bool single, emulated, gdn_alias;
    std::size_t shared;
};
constexpr operations::PrefillSchedule qualify_schedule(operations::PrefillSchedule r, ScheduleLimits d) noexcept {
    if(!d.single || d.emulated || d.cc<120 || d.sms<160 || d.toolkit<13000) return {};
    r.routed_whole_stage &= d.shared>=101376;
    r.gdn_inline_double_stage &= d.shared>=100464;
    return r;
}

enum class Tuning {
    unsupported, maxwell, sm60, sm61, volta, volta_proxy, turing, sm80, sm86, ada,
    hopper, blackwell_10, sm120_small, sm120_large, sm121
};

struct Compatibility {
    bool volta_forever;
    int emulate; // Parsed once by the startup adapter.
};

struct Profile {
    execution::DeviceCapabilities device;
    int hardware_code, policy_code, graph_threads;
    Tuning tuning;
    bool dp4a, turing_mma, lazy_by_default;
    bool emulated;
    std::size_t shared_per_block;
};

constexpr Tuning tuning_for(int cc, int processors) noexcept {
    switch (cc) {
    case 52: return Tuning::maxwell;
    case 60: return Tuning::sm60;
    case 61: return Tuning::sm61;
    case 70: return Tuning::volta;
    case 75: return Tuning::turing;
    case 80: return Tuning::sm80;
    case 86: return Tuning::sm86;
    case 89: return Tuning::ada;
    case 90: return Tuning::hopper;
    case 100:
    case 103:
    case 110: return Tuning::blackwell_10;
    case 120: return processors <= 0 ? Tuning::unsupported :
                     processors < 80 ? Tuning::sm120_small : Tuning::sm120_large;
    case 121: return Tuning::sm121;
    default: return Tuning::unsupported;
    }
}

// Match the engine's opt-in block caps. The device query supplies the real
// limit. Emulation can constrain it but can never increase it.
constexpr std::size_t block_limit(int cc) noexcept {
    switch (cc) {
    case 60: case 61: return 49152;
    case 70: return 98304;
    case 75: return 65536;
    case 80: return 166912;
    default: return 101376;
    }
}

constexpr Profile snapshot(const execution::DeviceCapabilities& d, Compatibility c) noexcept {
    if (d.backend != execution::Backend::cuda)
        return {d, 0, 0, 0, Tuning::unsupported, false, false, false, false, 0};
    const bool proxy = c.volta_forever && (d.reported_code == 70 || d.reported_code == 75);
    const int hw = proxy ? 70 : d.reported_code;
    const int policy = c.emulate ? c.emulate : hw;
    const int threads = proxy && d.limits().graph_threads > 512 ? 512 : d.limits().graph_threads;
    const bool known = tuning_for(hw, d.limits().processors) != Tuning::unsupported;
    // GB10 simulation on 12.0 is a policy test only. Neither 12.0a nor
    // family-specific code is allowed under any emulated profile.
    const bool upward = policy > hw && !(hw == 120 && policy == 121);
    const auto tuning = !known || upward ? Tuning::unsupported :
        proxy && policy == 70 ? Tuning::volta_proxy : tuning_for(policy, d.limits().processors);
    // The policy may narrow physical eligibility. It cannot authorize a new ISA.
    const bool valid = tuning != Tuning::unsupported;
    return {d, hw, policy, threads, tuning, valid && hw >= 61 && policy >= 61,
            valid && hw >= 75 && policy >= 75, proxy, c.emulate != 0,
            (std::min)(d.limits().shared_per_block, c.emulate || proxy ? block_limit(policy)
                                                                    : d.limits().shared_per_block)};
}

// Describe a single implementation's linked image. A successful device query,
// another operation in the same archive, or the compiler version alone is insufficient.
enum class Image { absent, portable, specific120a, specific121a, family120f };
struct CodeImage {
    int compiled_cudart;
    Image target;
    bool compatible; // Backend confirmed a loadable image for this device.
};

constexpr bool accepts(const Profile& p, CodeImage image) noexcept {
    if (p.device.backend != execution::Backend::cuda || p.tuning == Tuning::unsupported ||
        !image.compatible || image.compiled_cudart <= 0) return false;
    if (image.target == Image::portable) return true;
    // This provider's optional Blackwell library is built with CUDA 13+.
    if (image.compiled_cudart < 13000 || p.emulated) return false;
    if (p.hardware_code == 120) return image.target == Image::specific120a || image.target == Image::family120f;
    if (p.hardware_code == 121) return image.target == Image::specific121a || image.target == Image::family120f;
    return false;
}

constexpr bool ple_default(const Profile& p, int cudart) noexcept {
    const bool affected = p.device.backend == execution::Backend::cuda &&
                          (p.hardware_code == 120 || p.policy_code == 120);
    return !(affected && cudart >= 12080 && cudart < 12090);
}

// The tuning scope is independent of the emitted instruction set.
enum class Tier { portable, family, device };
struct PolicyInputs {
    int mode_override, default_mode;
    Tier ceiling;
};
struct ProviderPolicy {
    int expert_mode;
    bool explicit_mode;
    Tier ceiling;
    bool table_mode = false;
    bool malformed = false;
};
constexpr ProviderPolicy resolve_policy(PolicyInputs in) noexcept {
    return {in.mode_override >= 0 ? in.mode_override : in.default_mode, in.mode_override >= 0, in.ceiling};
}

// Resolved startup switches. An absent tuning table still has a CUDA default.
struct ExpertDefaults {
    int requested = -1, table = -1, nt512 = -1;
    bool legacy_routes = false;
    bool nvfp4_dec_sm120 = false;
    bool malformed = false;
    bool p100 = true, p40 = true, volta = false, turing = true, gb10 = true;
};

constexpr ProviderPolicy resolve_experts(int reported, int policy, ExpertDefaults d, Tier ceiling) noexcept {
    const bool table = d.table >= 0 && d.requested < 0 && !d.malformed;
    const bool use8 = (reported == 60 && d.p100) || (reported == 61 && d.p40) ||
                      (reported >= 70 && reported < 75 && d.volta) || (policy == 121 && d.gb10);
    const int intrinsic = use8 ? 8 : policy == 75 && d.turing ? 4 : 0;
    return {d.requested >= 0 ? d.requested : table ? d.table : intrinsic,
            d.requested >= 0, ceiling, table, d.malformed};
}

struct RoutePrediction {
    int gate, down;
    bool supported;
};

// A call may stride over multiple groups. The down projection has a separate
// Turing exception only for its implicit default. No live counts enter the plan.
constexpr RoutePrediction predict_route(ProviderPolicy p, int policy_code, std::int64_t capacity,
                                        std::int64_t grid, int bench) noexcept {
    if (capacity <= 0 || grid < 0 || bench < -1 || bench > 8 || p.malformed ||
        p.expert_mode < 0 || p.expert_mode > 8) return {-1, -1, false};
    const bool strided = grid > 0 && grid < capacity;
    const int gate = strided ? 0 : bench >= 0 ? bench : p.expert_mode;
    const bool down0 = gate == 4 && policy_code == 75 && capacity > 30 &&
                       bench < 0 && !p.explicit_mode && !p.table_mode;
    return {gate, down0 ? 0 : gate, true};
}

struct CudaExecutionConfig {
    execution::DeviceCapabilities device;
    Compatibility compatibility;
    ExpertDefaults settings;
    bool homogeneous;
    int toolkit, routes;
    bool nv8211, wide;
    Tier ceiling;
};

enum class RoutedPath { legacy_passthrough, fused_gu_m8, split_m0, split_m4, turing_m4_d0, nvfp4_subwarp_m8, nvfp4_tc_sm120 };
struct RoutedCall {
    const operations::MoEBlockDesc& op;
    std::int64_t capacity, grid;
    bool vram;
    constexpr bool strided() const noexcept { return grid > 0 && grid < capacity; }
};
struct PreparedRoutedOp {
    RoutedPath path = RoutedPath::legacy_passthrough;
    int gate = -1, down = -1, threads = 0;
    int gu_type = -1, down_type = -1;
    std::int64_t capacity = 0, grid = 0;
    bool streaming=false;
    bool claimed() const noexcept { return path != RoutedPath::legacy_passthrough; }
    bool direct() const noexcept {
        return (path == RoutedPath::fused_gu_m8 && threads == 512) ||
               (path == RoutedPath::split_m0 && threads == 256) ||
               (path == RoutedPath::nvfp4_subwarp_m8 && threads == 256) ||
               (path == RoutedPath::nvfp4_tc_sm120 && threads == 256);
    }
};

struct KernelId {
    std::uint64_t implementation, build;
    constexpr bool operator==(KernelId id) const noexcept {
        return implementation == id.implementation && build == id.build;
    }
};

struct Variant {
    KernelId id;
    CodeImage image;
    Tier tier;
    int expert_mode, threads;
    std::size_t shared_per_block, workspace;
    operations::Combine combine;
    int max_rows, gate_up_type, down_type;
    operations::Geometry geometry;
    bool requires_all_resident;
    int min_isa;
};

// Construct from the trusted implementation table, never from a candidate flag.
// A reference is bound to the stock variant for this exact request profile.
struct SelectionKey {
    operations::MoEBlockDesc op;
    KernelId id;
    Image image;
    int toolkit, hardware, policy, expert_mode, threads;
    Tier tier;
    Tuning tuning;
    bool emulated;
    operations::Combine combine;
    constexpr bool operator==(const SelectionKey& r) const noexcept {
        return op == r.op && id == r.id && image == r.image && toolkit == r.toolkit &&
               hardware == r.hardware && policy == r.policy && expert_mode == r.expert_mode &&
               threads == r.threads && tier == r.tier && tuning == r.tuning && emulated == r.emulated && combine == r.combine;
    }
};
constexpr SelectionKey key(const Profile& p, const operations::MoEBlockDesc& op, const Variant& k) noexcept {
    return {op, k.id, k.image.target, k.image.compiled_cudart, p.hardware_code, p.policy_code,
            k.expert_mode, k.threads, k.tier, p.tuning, p.emulated, k.combine};
}

enum class Reason { eligible, unsupported, policy, placement, workspace, launch, combine_order, unqualified };

// A coverage record certifies only the tested row counts, even when rows
// share an implementation. Other fields, including the build, must match.
struct Qualification {
    static constexpr execution::ProjectionQualification projection{16};
    SelectionKey profile;
    std::uint64_t verified_rows; // bit 0 = one row
    constexpr bool covers(SelectionKey candidate) const noexcept {
        const int rows = candidate.op.rows;
        if (rows < 1 || rows > 64 || !(verified_rows & (std::uint64_t{1} << (rows - 1)))) return false;
        candidate.op.rows = profile.op.rows;
        return profile == candidate && profile.op.contract.reference != 0 &&
               profile.op.contract.accepts(execution::Backend::cuda, profile.op.all_resident);
    }
};

enum class GatedKernel { none, scalar, vector4 };
struct Decision {
    Reason reason;
    GatedKernel kernel;
    KernelId id;
};

class Provider {
    Profile profile_;
    ProviderPolicy policy_;
    int toolkit_;
    int routes_;
    bool vector_default_, wide_, nt512_, legacy_routes_, nvfp4_dec_sm120_;
    // Only these two already-linked reference implementations may run
    // without a qualification. No public API accepts a stock key.
    struct Reference {
        GatedKernel kernel;
        KernelId id;
        int threads;
    };
    inline static constexpr Reference scalar{GatedKernel::scalar, {1, 1}, 256};
    inline static constexpr Reference vector4{GatedKernel::vector4, {2, 1}, 128};

    // Isolated stage evidence, valid solely for these six captured T16 cases.
    // The driver still compares all committed scores before timing. This is
    // deliberately a separate binary, not a production qualification.
    inline static constexpr KernelId stream_id{3, 0xd4db4a5556f7a340ull};
    inline static constexpr execution::NumericalContract stage{
        execution::Quality::bitwise, 0xd56eaf357e2acdf7ull, {execution::Backend::cuda,execution::Placement::all_gpu,0x0165214156e4e88bull}};
    inline static constexpr std::array<Qualification,3> qualifications{{
        {{{16,{8,2048,512},12,13,256,{true,true,8,8,8},true,stage},stream_id,Image::portable,
          13000,120,120,8,512,Tier::device,Tuning::sm120_large,false,operations::Combine::rank_order},1ull<<15},
        {{{16,{8,2048,512},12,14,256,{true,true,8,8,8},true,stage},stream_id,Image::portable,
          13000,120,120,8,512,Tier::device,Tuning::sm120_large,false,operations::Combine::rank_order},1ull<<15},
        {{{16,{8,2048,512},13,14,256,{true,true,8,8,8},true,stage},stream_id,Image::portable,
          13000,120,120,8,512,Tier::device,Tuning::sm120_large,false,operations::Combine::rank_order},1ull<<15}
    }};
    bool stream_eligible(operations::MoEBlockDesc op) const noexcept {
        if (op.rows!=16 || profile_.device.limits().processors!=170 ||
            profile_.device.unified_memory || profile_.emulated || !op.all_resident) return false;
        op.contract=stage;
        const Variant k{stream_id,{13000,Image::portable,true},Tier::device,
            8,512,10240,0,operations::Combine::rank_order,16,op.gate_up_type,op.down_type,
            {8,2048,512},true,120};
        return assess_candidate(op,k,0)==Reason::eligible;
    }
    Reason assess(const operations::MoEBlockDesc& op, const Variant& k,
                       std::size_t available, const Reference* ref) const noexcept {
        const auto& p = profile_;
        const auto& policy = policy_;
        if (!accepts(p, k.image) || !k.id.implementation || !k.id.build ||
            k.min_isa <= 0 || k.min_isa > p.hardware_code || k.min_isa > p.policy_code ||
            !op.max_active_groups() || op.rows > k.max_rows || !op.shared.valid() ||
            !(op.geometry == k.geometry) || op.gate_up_type < 0 || op.down_type < 0 ||
            op.gate_up_type != k.gate_up_type || op.down_type != k.down_type ||
            (op.contract.quality != execution::Quality::bitwise && op.contract.quality != execution::Quality::unchecked))
            return Reason::unsupported;
        if (k.requires_all_resident && !op.all_resident) return Reason::placement;
        const Tier required = k.image.target == Image::portable ? Tier::portable :
                              k.image.target == Image::family120f ? Tier::family : Tier::device;
        if (k.expert_mode < -1 || k.expert_mode > 8 || k.tier < required || k.tier > policy.ceiling ||
            (policy.explicit_mode && k.expert_mode != policy.expert_mode)) return Reason::policy;
        if (k.workspace > available) return Reason::workspace;
        const auto& limits = p.device.limits();
        if (limits.processors <= 0 || limits.warps_per_processor <= 0 ||
            k.threads <= 0 || k.threads > p.graph_threads ||
            !p.shared_per_block || k.shared_per_block > p.shared_per_block ||
            !limits.shared_per_processor || k.shared_per_block > limits.shared_per_processor)
            return Reason::launch;
        if (op.contract.quality == execution::Quality::bitwise && k.combine != operations::Combine::rank_order)
            return Reason::combine_order;
        if (k.image.compiled_cudart != toolkit_) return Reason::unsupported;
        if (ref && k.id == ref->id && k.threads == ref->threads && k.tier == Tier::portable &&
            k.image.target == Image::portable && k.expert_mode == policy.expert_mode)
            return Reason::eligible;
        if (policy.malformed || k.expert_mode < 0 || !op.contract.reference ||
            !op.contract.accepts(profile_.device.backend, op.all_resident)) return Reason::unqualified;
        const auto candidate = key(profile_, op, k);
        for (const auto& entry : qualifications)
            if (entry.covers(candidate)) return Reason::eligible;
        return Reason::unqualified;
    }
public:
    // Parse prepared-prefill profile names only at the provider boundary. Exact
    // configurations never pass through this native-only entry point.
    static std::optional<operations::PreparedPrefill> prepare_prefill(
        execution::Backend backend,int cc,bool native,memory::KvFormat kv,std::string_view choice,
        std::string_view dispatch,execution::BoundedDrift gate,
        const std::vector<operations::LayerScales>& scales) {
        using E=operations::ExpertPrecision;
        using R=operations::LayerRange;
        using D=operations::Projection;
        if(!gate.valid() || backend!=execution::Backend::cuda || (cc!=120 && cc!=121) ||
           !native || !memory::valid_format(kv) || kv==memory::KvFormat::Fp16 ||
           scales.empty() || scales.size()>INT32_MAX)return {};
        for(const auto& s:scales)
            if(!(s.gate>0 && s.down>0 && std::isfinite(s.gate) && std::isfinite(s.down)))return {};
        operations::PreparedPrefill p;
        p.kv=kv;
        p.contract=gate;
        p.scales=scales;
        p.experts=E::W4A4;
        auto upper=[&]{p.range=R::Upper;p.protect=8192;};
        if(choice=="ref" || choice=="single" || choice=="shared" || choice=="dense"){
            p.experts=E::W4A8;
            if(choice=="single")p.prompt=operations::PromptMath::Single;
            if(choice=="shared")p.projection=D::Shared;
            if(choice=="dense")p.projection=D::All;
        } else if(choice=="stack")p.projection=D::All;
        else if(choice=="interior")p.range=R::Interior;
        else if(choice=="middle")p.range=R::Middle;
        else if(choice=="sparse")p.range=R::Sparse;
        else if(choice=="limited")p.range=R::Limited;
        else if(choice=="upper")upper();
        else if(choice=="older" || choice=="prior" || choice=="protected" ||
                choice=="asym" || choice=="combo" || choice=="cal" || choice=="full"){
            if(choice=="older" || choice=="prior" || choice=="protected")p.protect=8192;
            if(choice=="asym" || choice=="combo" || choice=="prior" || choice=="protected")p.experts=E::W4A4Down8;
            p.calibrated=choice=="cal" || choice=="combo" || choice=="protected";
        } else if(choice=="row8" || choice=="wide8" || choice=="prior8"){
            if(kv!=memory::KvFormat::Int8)return {};
            upper();
            p.projection=choice=="row8"?D::Row8:choice=="wide8"?D::Wide8:D::Prior8;
        } else if(choice.substr(0,7)=="prior8-"){
            upper();
            p.projection=D::Prior8;
            p.roles.mask=0;
            for(char c:choice.substr(7)){
                const auto i=std::string_view("sguqza").find(c);
                if(i==choice.npos || (p.roles.mask&(1u<<i)))return {};
                p.roles.mask|=1u<<i;
            }
        } else return {};
        if(dispatch!=(p.fp4()?"w4a4":"w4a8"))return {};
        const int n=p.layers();
        p.end=p.fp4()?n:0;
        switch(p.range){
        case R::All:break;
        case R::Upper:p.first=n/2;break;
        case R::Interior:p.first=1;p.end=n-1;break;
        case R::Middle:p.first=n/4;p.end=n-p.first;break;
        case R::Sparse:p.first=n/2-n/10;p.end=n/2+n/10;break;
        case R::Limited:p.first=n/2-n/20;p.end=n/2+n/20;break;
        }
        if(!p.valid())return {};
        return p;
    }
    constexpr Provider(Profile profile, ProviderPolicy policy, int toolkit, int routes, bool vector_default, bool wide, bool nt512 = false, bool legacy_routes = false, bool nvfp4_dec_sm120 = false)
        : profile_(profile), policy_(policy), toolkit_(toolkit), routes_(routes),
          vector_default_(vector_default), wide_(wide), nt512_(nt512), legacy_routes_(legacy_routes), nvfp4_dec_sm120_(nvfp4_dec_sm120) {}
    const Profile& profile() const noexcept { return profile_; }
    ProviderPolicy policy() const noexcept { return policy_; }
    PreparedRoutedOp prepare_routed(const RoutedCall& call, int bench = -1) const noexcept {
        const auto& op = call.op;
        const auto& shape = op.geometry;
        const bool is_kq = (op.gate_up_type == 12 && (op.down_type == 13 || op.down_type == 14)) ||
                           (op.gate_up_type == 13 && op.down_type == 14);
        const bool is_nvfp4 = op.gate_up_type == 40 && op.down_type == 40;
        if (legacy_routes_ || profile_.tuning == Tuning::unsupported ||
            !op.contract.accepts(profile_.device.backend, op.all_resident) ||
            op.contract.quality != execution::Quality::bitwise || op.contract.reference || !op.max_active_groups() ||
            !op.shared.valid() || shape.routes != 8 || shape.hidden != 2048 || shape.intermediate != 512 ||
            call.capacity != std::int64_t(op.rows) * shape.routes || (op.all_resident && !call.vram) ||
            (!is_kq && !is_nvfp4)) return {};
        const auto mode = predict_route(policy_, profile_.policy_code, call.capacity, call.grid, bench);
        if (!mode.supported) return {};
        if (is_nvfp4) {
            if (mode.gate != 8 || call.strided() || 256 > profile_.graph_threads) return {};
            const auto nv_path = (nvfp4_dec_sm120_ && op.rows >= 2)
                ? RoutedPath::nvfp4_tc_sm120
                : RoutedPath::nvfp4_subwarp_m8;
            return {nv_path, 8, 8, 256, 40, 40, call.capacity, call.grid, false};
        }
        RoutedPath path = RoutedPath::legacy_passthrough;
        if (mode.gate == 8) path = RoutedPath::fused_gu_m8;
        if (mode.gate == 0) path = RoutedPath::split_m0;
        if (mode.gate == 4) path = mode.down == 0 ? RoutedPath::turing_m4_d0 : RoutedPath::split_m4;
        const int threads = mode.gate == 8 && nt512_ ? 512 : 256;
        if (threads > profile_.graph_threads) return {};
        return {path, mode.gate, mode.down, threads, op.gate_up_type, op.down_type, call.capacity, call.grid,
            path==RoutedPath::fused_gu_m8 && threads==512 && !call.grid && call.vram && stream_eligible(op)};
    }
    bool wide() const noexcept { return wide_; }
    bool vector_default() const noexcept { return vector_default_; }

    // A supplied variant is always a candidate, even when it copies a stock ID.
    Reason assess_candidate(const operations::MoEBlockDesc& op, const Variant& k,
                            std::size_t available) const noexcept {
        return assess(op, k, available, nullptr);
    }

    // This leaf consumes the reference's FP32 parts. Routed-expert selection
    // remains external. An unpinned expert mode is inherited without changing it.
    Decision gated(const operations::MoEBlockDesc& op, bool aligned) const noexcept {
        if (!op.contract.accepts(profile_.device.backend, op.all_resident) || !op.shared.gated_combine || op.geometry.routes > 15 || op.contract.reference != 0)
            return {Reason::unsupported, GatedKernel::none, {}};
        const bool use4 = op.geometry.routes == routes_ && !(op.geometry.hidden & 3) &&
                          aligned && (vector_default_ || (wide_ && op.rows > 8));
        const auto& impl = use4 ? vector4 : scalar;
        const Variant stock{impl.id, {toolkit_, Image::portable, true}, Tier::portable,
            policy_.expert_mode, impl.threads, 0, 0, operations::Combine::rank_order,
            64, op.gate_up_type, op.down_type, op.geometry, true, 52};
        const Reason status = assess(op, stock, 0, &impl);
        return status == Reason::eligible ? Decision{status, impl.kernel, impl.id}
                                          : Decision{status, GatedKernel::none, {}};
    }
};

// Inputs are values captured by the caller. No access to CUDA or process state.
inline std::optional<Provider> make_cuda_provider(const CudaExecutionConfig& cfg) noexcept {
    const auto profile = snapshot(cfg.device, cfg.compatibility);
    auto knobs = cfg.settings;
    if (profile.tuning == Tuning::unsupported || cfg.toolkit <= 0 || cfg.routes <= 0 ||
        knobs.malformed || knobs.requested < -1 || knobs.requested > 8 ||
        knobs.table < -1 || knobs.table > 8 || knobs.nt512 < -1 || knobs.nt512 > 1) return std::nullopt;
    if (!cfg.homogeneous) knobs.table = -1;
    const int reported = cfg.device.reported_code;
    const auto policy = resolve_experts(reported, profile.policy_code, knobs, cfg.ceiling);
    const bool nt512 = knobs.nt512 >= 0 ? knobs.nt512 != 0 : (reported == 120 || reported == 89);
    return Provider(profile, policy, cfg.toolkit, cfg.routes, cfg.nv8211, cfg.wide, nt512, knobs.legacy_routes, knobs.nvfp4_dec_sm120);
}

// Non-breaking conformance adapters from cuda_provider types to the backend-neutral
// strata::backends contract. Existing cuda_provider APIs and defaults are unchanged.
constexpr backends::OptimizationTier to_optimization_tier(Tier tier) noexcept {
    switch (tier) {
    case Tier::portable: return backends::OptimizationTier::portable;
    case Tier::family:   return backends::OptimizationTier::family;
    case Tier::device:   return backends::OptimizationTier::device;
    }
    return backends::OptimizationTier::portable;
}

constexpr backends::BackendProfile to_backend_profile(const Profile& p,
                                                      std::string_view arch_name = {}) noexcept {
    const bool ready = p.device.backend == execution::Backend::cuda &&
                       p.tuning != Tuning::unsupported &&
                       p.device.limits().processors > 0 &&
                       p.device.limits().memory_bytes > 0;
    const bool portable_only = !ready || p.emulated ||
                               p.tuning == Tuning::maxwell ||
                               p.tuning == Tuning::sm60 ||
                               p.tuning == Tuning::sm61 ||
                               p.tuning == Tuning::volta ||
                               p.tuning == Tuning::volta_proxy;
    const bool device_tuned = !portable_only &&
                              (p.tuning == Tuning::sm120_large ||
                               p.tuning == Tuning::sm120_small ||
                               p.tuning == Tuning::sm121 ||
                               p.tuning == Tuning::ada);
    const auto max_tier = portable_only ? backends::OptimizationTier::portable
                        : device_tuned  ? backends::OptimizationTier::device
                                        : backends::OptimizationTier::family;
    const bool bw_mxf4 = ready && !p.emulated && (p.hardware_code == 120 || p.hardware_code == 121);
    const bool sm80_plus = ready && p.hardware_code >= 80 && p.policy_code >= 80;
    const bool dp4a_ready = ready && p.dp4a;
    const backends::Nvfp4Capabilities nvfp4{dp4a_ready, sm80_plus, bw_mxf4, false, bw_mxf4};
    return {
        p.device,
        arch_name,
        p.hardware_code,
        p.policy_code,
        p.graph_threads,
        p.shared_per_block,
        p.emulated,
        max_tier,
        nvfp4,
    };
}

constexpr backends::ProviderContract to_provider_contract(const Profile& p,
                                                          std::string_view arch_name = {}) noexcept {
    const auto bp = to_backend_profile(p, arch_name);
    const bool ready = p.device.backend == execution::Backend::cuda &&
                       p.tuning != Tuning::unsupported &&
                       p.device.limits().processors > 0 &&
                       p.device.limits().memory_bytes > 0;
    const bool hybrid_ok = ready && !p.device.unified_memory;
    const bool sm12x_device = ready && !p.emulated &&
                              (p.tuning == Tuning::sm120_large ||
                               p.tuning == Tuning::sm120_small ||
                               p.tuning == Tuning::sm121);
    const auto fam_cap = bp.max_tier == backends::OptimizationTier::portable
                             ? backends::OptimizationTier::portable
                             : backends::OptimizationTier::family;
    const auto proj_tier = (ready && p.turing_mma && !p.emulated)
                               ? bp.max_tier
                               : backends::OptimizationTier::portable;
    const auto attn_tier = sm12x_device
                               ? backends::OptimizationTier::device
                               : (ready && p.turing_mma && !p.emulated ? fam_cap
                                                                       : backends::OptimizationTier::portable);
    const auto rec_tier = sm12x_device ? backends::OptimizationTier::device : fam_cap;
    const auto head_tier = sm12x_device ? backends::OptimizationTier::device : fam_cap;
    const auto norm_tier = sm12x_device ? backends::OptimizationTier::device : backends::OptimizationTier::portable;
    const auto quality = ready ? execution::Quality::bitwise : execution::Quality::unchecked;
    const std::array<backends::OperationSupport, backends::kOperationCount> ops{{
        {backends::OperationKind::moe,        ready, bp.max_tier, quality, hybrid_ok},
        {backends::OperationKind::projection, ready, proj_tier,   quality, hybrid_ok},
        {backends::OperationKind::recurrence, ready, rec_tier,    quality, hybrid_ok},
        {backends::OperationKind::attention,  ready, attn_tier,   quality, hybrid_ok},
        {backends::OperationKind::lm_head,    ready, head_tier,   quality, hybrid_ok},
        {backends::OperationKind::norms_rope, ready, norm_tier,   quality, hybrid_ok},
    }};
    return {backends::BackendKind::cuda, bp, ops};
}
} // namespace strata::cuda_provider

#pragma pop_macro("DeviceCapabilities")
