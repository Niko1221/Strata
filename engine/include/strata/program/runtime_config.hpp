#pragma once

#pragma push_macro("min")
#undef min
#pragma push_macro("max")
#undef max

#include "strata/execution/runtime_policy.hpp"
#include "strata/spec/window_rule.hpp"
#include "strata/prefill/routed_stream.hpp"
#include "strata/kernels/e12_decode_contract.hpp"
#include <atomic>
#include <cstdint>
#include <map>
#include <initializer_list>
#include <string>
#include <utility>
#include <mutex>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string_view>
#include <memory>
#if defined(__APPLE__)
#include <crt_externs.h>
#elif !defined(_WIN32)
#include <unistd.h>
#endif
namespace strata::program {
class RuntimeConfig {
    using Settings = std::map<std::string, std::string, std::less<>>;
    Settings values_;

    // Late defaults are visible only to legacy readers. Keep returned strings
    // alive for the lifetime of their owner, including across lease teardown.
    mutable Settings legacy_defaults_;
    inline static std::mutex binding_mutex_;
    inline static const RuntimeConfig* bound_ = nullptr;
    // Monotonic epoch bumped on every Lease enter/exit and set_default() write
    // so hot-loop readers (such as batch_window_planner) can cache lock-free.
    inline static std::atomic<std::uint64_t> lease_epoch_{1};
    static bool tracked(std::string_view k){
        return (k.size() >= 7 && k.substr(0, 7) == "STRATA_") || k=="CUDA_LAUNCH_BLOCKING" ||
               k=="HIP_VISIBLE_DEVICES" || k=="ROCR_VISIBLE_DEVICES" || k=="CUDA_VISIBLE_DEVICES" ||
               k=="DEBUG_HIP_DYNAMIC_QUEUES" || k=="GPU_MAX_HW_QUEUES" ||
               k=="GPU_PINNED_MIN_XFER_SIZE";
    }
    const char* lookup(const char* name) const {
        if(!name || !*name)return nullptr;
        auto it=values_.find(name);
        return it==values_.end()?nullptr:it->second.c_str();
    }
public:
    using Defaults = std::initializer_list<std::pair<std::string_view, std::string_view>>;
    explicit RuntimeConfig(char* const* settings, Defaults defaults = {}) {
        for(auto e=settings;e && *e;++e){
            std::string_view full(*e);
            const auto pos=full.find('=');
            if(pos!=full.npos && tracked(full.substr(0,pos)))
                values_.emplace(std::string(full.substr(0,pos)),std::string(full.substr(pos+1)));
        }
        for (const auto& [key, value] : defaults)
            if (tracked(key)) values_.emplace(key, value);
    }
    RuntimeConfig(const RuntimeConfig&) = delete;
    RuntimeConfig& operator=(const RuntimeConfig&) = delete;

    std::optional<execution::RuntimePolicy> resolve(int width,const memory::Placement& facts,
              execution::ProjectionQualification qualification,int64_t block,int64_t fixed_chunk=0,
              std::optional<operations::PreparedPrefill> prepared={}) const {
        execution::RuntimePolicy p;
        bool malformed=false;
        auto flag=[&](const char* name,bool d=false){
            const char* v=lookup(name);
            if(!v)return d;
            if(!std::strcmp(v,"1"))return true;
            if(!std::strcmp(v,"0"))return false;
            malformed=true;return false;
        };
        auto number=[&](const char* name, bool count=false)->std::optional<int>{
            const char* v=lookup(name);
            if(count && v && (!*v || (v[0]=='0' && v[1]) || std::strspn(v,"0123456789")!=std::strlen(v)))
                malformed=true;
            if(!v || !*v)return {};
            char* tail=nullptr;
            long n=std::strtol(v,&tail,10);
            if(*tail || n<-1000000 || n>1000000)malformed=true;
            return static_cast<int>(n);
        };
        const auto dense=lookup("STRATA_DENSE_I8_TC");
        p.dense_off=dense && !std::strcmp(dense,"0");
        if(!qualification.accepts(width,p.dense_off) || block<=0)return {};
        p.paired_q8=flag("STRATA_PAIRED_Q8_W32") && p.dense_off && width==32 && !lookup("STRATA_EMULATE_CC");
        p.memory.kv=facts.kv;
        p.prepared.kv=facts.kv;
        if(prepared) p.prepared=std::move(*prepared);
        if(p.prepared.exact() && lookup("STRATA_NATIVE_STUDY"))return {};
        if(facts.kv==memory::KvFormat::Bf16 &&
           (lookup("STRATA_PROMPT_ATTN_OLD") || !flag("STRATA_QSA_PA_V3")))return {};
        p.memory.queue_start=flag("STRATA_QUEUE_START");
        p.memory.total_slots=facts.total_slots;
        p.memory.reference_slots=number("STRATA_EXPERT_REFERENCE_SLOTS", true).value_or(0);
        p.memory.verify_uploads=lookup("STRATA_QUEUE_START") && lookup("STRATA_BGEN_LOGITS");
        p.memory.partial_loan=flag("STRATA_PREFILL_TAIL_LOAN",facts.can_lend());
        p.selector.rows=flag("STRATA_QSA_ROWS");
        p.selector.cluster=flag("STRATA_QSA_CLUSTER",true);
        p.selector.old=lookup("STRATA_TOPK_OLD")!=nullptr;
        p.selector.capacity_guard=lookup("STRATA_TOPK_CAPACITY_GUARD")!=nullptr;
        p.selector.any_card=flag("STRATA_TOPK_ACTIVE_ANY");
        p.selector.min_blocks=number("STRATA_TOPK_REG_MIN_BLOCKS").value_or(-1);
        p.selector.thread=number("STRATA_SCORES_THREAD").value_or(-1);
        p.selector.log_thread=lookup("STRATA_SCORES_THREAD_TRACE")!=nullptr;
        p.selector.early_exit=flag("STRATA_QSA_EARLY_EXIT",true);
        p.selector.sample=number("STRATA_TOPK_SAMPLE").value_or(-1);
        p.selector.split=number("STRATA_TOPK_SPLIT").value_or(-1);
        auto truthy=[&](const char* k){
            const char* v=lookup(k);
            return v && *v && !std::strchr("0fFnN",*v);
        };
        const char* scan=lookup("STRATA_QSA_LSA_SCAN");
        p.selector.lsa=scan && *scan ? truthy("STRATA_QSA_LSA_SCAN"):
            (truthy("STRATA_Q4_ARCH") || truthy("STRATA_Q4_ARCH_EXACT"));
        p.selector.halve=number("STRATA_SCORES_HALVE").value_or(-1);
        p.selector.multi=flag("STRATA_SCORES_MULTI",true);
        p.selector.stream=flag("STRATA_TOPK_STREAM",true);
        if(auto n=number("STRATA_TOPK_WIDE_V2"))p.selector.wide_threshold=*n==0?-1:*n>1?*n:4096;
        if(lookup("STRATA_TOPK_512"))p.selector.block512=flag("STRATA_TOPK_512");
        const char* defaults=lookup("STRATA_DEFAULTS");
        p.selector.sm70_perf=flag("STRATA_SM70_PERF",true) && (!defaults || std::strcmp(defaults,"026"));
        p.selector.sm75_perf=flag("STRATA_SM75_PERF",true);
        p.selector.e12=kernels::e12_decode::parse_e12_mode_env(lookup("STRATA_E12_DECODE")) !=
                       kernels::e12_decode::kE12ModeOff;
        p.schedule = {flag("STRATA_PF_ROUTED_WHOLE_STAGE"), flag("STRATA_PF_GDN_DOUBLE_STAGE"),
                      flag("STRATA_PF_ROUTED_QUEUE"), flag("STRATA_PF_GDN_INLINE"), flag("STRATA_PF_INT8_STAGED")};
        p.prefill.legacy_selector=lookup("STRATA_SELECT_OLD")!=nullptr;
        p.prefill.routed=prefill::routed_stream::enabled_from(lookup("STRATA_PREFILL_ROUTED_STREAM"));
        p.prefill.depth=number("STRATA_PREFILL_ROUTED_STREAM_DEPTH").value_or(16);
        p.admission.block=block;
        p.admission.allow_clone=p.admission.aligned(fixed_chunk) && !lookup("STRATA_ADMISSION_NO_CLONE");
        auto& s=p.spec;
        s.lookup_skip=number("STRATA_DF2_LOOKUP_SKIP");
        s.shadow_skip=number("STRATA_DF2_SHADOW_SKIP");
        if(lookup("STRATA_DRAFT_COPY"))s.copy=flag("STRATA_DRAFT_COPY");
        s.confidence=spec::parse_mtp_tau(lookup("STRATA_MTP_CONF_TAU"));
        s.stochastic=spec::parse_mtp_tau(lookup("STRATA_MTP_STOCH_TAU"));
        if(auto list=lookup("STRATA_DRAFT_PROPOSERS"))s.proposers=list;
        s.counts=flag("STRATA_DRAFT_COUNTS");
        const int planner=number("STRATA_BATCH_WINDOW_PLANNER").value_or(0);
        if (planner<0 || planner>2) malformed=true;
        const auto quality=p.prepared.exact() ? execution::Quality::bitwise : execution::Quality::bounded_drift;
        if(malformed || !p.valid(quality,width,facts,fixed_chunk))return {};
        return p;
    }
    static RuntimeConfig snapshot(Defaults defaults = {}) {
#if defined(__APPLE__)
        auto env=*_NSGetEnviron();
#elif defined(_WIN32)
        auto env=_environ;
#else
        auto env=::environ;
#endif
        return RuntimeConfig(env, defaults);
    }
    class Lease {
        bool installed = false;
    public:
        explicit Lease(const RuntimeConfig& cfg) {
            std::lock_guard<std::mutex> lock(binding_mutex_);
            if (!bound_) {
                bound_ = &cfg;
                installed = true;
                lease_epoch_.fetch_add(1, std::memory_order_release);
            }
        }
        Lease(const RuntimeConfig&&)=delete;
        Lease(const Lease&)=delete;
        Lease& operator=(const Lease&)=delete;
        ~Lease() {
            if (installed) {
                std::lock_guard<std::mutex> lock(binding_mutex_);
                bound_ = nullptr;
                lease_epoch_.fetch_add(1, std::memory_order_release);
            }
        }
        explicit operator bool() const noexcept {return installed;}
    };
    const char* get(const char* name) const { return lookup(name); }
    static std::uint64_t epoch() noexcept {
        return lease_epoch_.load(std::memory_order_acquire);
    }
    static const char* value(const char* name) {
        if (!name || !*name) return nullptr;
        std::lock_guard<std::mutex> lock(binding_mutex_);
        if (!bound_) return std::getenv(name);
        if (const char* explicit_value = bound_->lookup(name)) return explicit_value;
        const auto it = bound_->legacy_defaults_.find(name);
        return it == bound_->legacy_defaults_.end() ? nullptr : it->second.c_str();
    }
    static void set_default(const char* key,const char* val) {
        if (!key || !val || !tracked(key)) return;
        std::lock_guard<std::mutex> lock(binding_mutex_);
        if (bound_ && !bound_->lookup(key)) {
            if (bound_->legacy_defaults_.emplace(key, val).second) {
                lease_epoch_.fetch_add(1, std::memory_order_release);
            }
        }
    }
};
} // namespace strata::program

#pragma pop_macro("max")
#pragma pop_macro("min")
