#include "strata/program/runtime_config.hpp"
#include "strata/execution/engine_builder.hpp"
#include "strata/program/batch_window_planner.hpp"
#include "strata/spec/draft_adapter.hpp"
#include <cassert>
#include <random>
#include <vector>
#include <thread>
static void check_snapshots() {
    using C = strata::program::RuntimeConfig;
    char gpu[] = "HIP_VISIBLE_DEVICES=2,1", empty[] = "STRATA_DRAFT_PROPOSERS=";
    char* env[] = {gpu, empty, nullptr};
    C first(env, {{"HIP_VISIBLE_DEVICES", "4"}, {"STRATA_QSA_ROWS", "1"},
                  {"STRATA_DRAFT_PROPOSERS", "record"}, {"UNRELATED", "ignored"}});
    C second(nullptr, {{"HIP_VISIBLE_DEVICES", "0"}, {"STRATA_QSA_ROWS", "0"}});
    gpu[sizeof("HIP_VISIBLE_DEVICES=") - 1] = '3';
    const char* visible = first.get("HIP_VISIBLE_DEVICES");
    assert(visible && std::string_view(visible) == "2,1");
    assert(!first.get("UNRELATED") && first.get("STRATA_DRAFT_PROPOSERS") && !*first.get("STRATA_DRAFT_PROPOSERS"));
    const char* late = nullptr;
    const strata::memory::Placement facts{false, false, true, false, false, 64, 1, 64};
    {
        C::Lease owner(first), denied(second);
        assert(owner && !denied);
        C::set_default("STRATA_QUEUE_START", "1");
        late = C::value("STRATA_QUEUE_START");
        assert(late && !first.get("STRATA_QUEUE_START"));

        std::thread other([&] {
            const auto policy = second.resolve(16, facts, {16}, 64);
            assert(policy && !policy->selector.rows && !policy->memory.queue_start);
            assert(C::value("STRATA_QUEUE_START") == late);
        });
        const auto policy = first.resolve(16, facts, {16}, 64);
        assert(policy && policy->selector.rows && !policy->memory.queue_start);
        other.join();
    }
    C::Lease next(second);
    assert(next && !C::value("STRATA_QUEUE_START"));
    assert(std::string_view(late) == "1");
    const char* rebound = C::value("HIP_VISIBLE_DEVICES");
    assert(rebound && std::string_view(rebound) == "0");
}

static void check_lease_epoch_transitions() {
    using C = strata::program::RuntimeConfig;
    const std::uint64_t ep0 = C::epoch();
    assert(ep0 >= 1);
    C cfg1(nullptr, {{"STRATA_BATCH_WINDOW_PLANNER", "1"}});
    C cfg2(nullptr, {{"STRATA_BATCH_WINDOW_PLANNER", "2"}});
    std::uint64_t ep_in = 0;
    {
        C::Lease lease(cfg1);
        assert(lease);
        ep_in = C::epoch();
        assert(ep_in > ep0);

        // Denied concurrent lease must not advance epoch.
        C::Lease denied(cfg2);
        assert(!denied);
        assert(C::epoch() == ep_in);

        // Setting an already-present key or untracked key must not advance epoch.
        C::set_default("STRATA_BATCH_WINDOW_PLANNER", "0");
        assert(C::epoch() == ep_in);
        C::set_default("UNRELATED_KEY", "1");
        assert(C::epoch() == ep_in);

        // First new tracked default advances epoch; duplicate write does not.
        C::set_default("STRATA_BATCH_WINDOW_CAP", "24");
        const std::uint64_t ep_def = C::epoch();
        assert(ep_def > ep_in);
        C::set_default("STRATA_BATCH_WINDOW_CAP", "16");
        assert(C::epoch() == ep_def);
        assert(std::string_view(C::value("STRATA_BATCH_WINDOW_CAP")) == "24");

        // Worker thread observes the updated epoch and lease default.
        std::thread worker([&] {
            assert(C::epoch() == ep_def);
            assert(std::string_view(C::value("STRATA_BATCH_WINDOW_CAP")) == "24");
        });
        worker.join();
    }
    const std::uint64_t ep_out = C::epoch();
    assert(ep_out > ep_in + 1);
}

static void check_planner_lease_isolation() {
    using C = strata::program::RuntimeConfig;
    namespace bwp = strata::program::batch_window_planner;
    C mode1(nullptr, {{"STRATA_BATCH_WINDOW_PLANNER", "1"}, {"STRATA_BATCH_WINDOW_CAP", "16"}});
    C mode2(nullptr, {{"STRATA_BATCH_WINDOW_PLANNER", "2"}, {"STRATA_BATCH_WINDOW_CAP", "24"}});
    C mode0(nullptr, {{"STRATA_BATCH_WINDOW_PLANNER", "0"}, {"STRATA_BATCH_WINDOW_CAP", "24"}});
    {
        C::Lease lease(mode1);
        assert(lease);
        assert(bwp::planner_mode() == 1);
        assert(bwp::planner_enabled());
        assert(bwp::planner_strict_0ulp());
        assert(bwp::configured_window_cap(32) == 16);
    }
    {
        C::Lease lease(mode2);
        assert(lease);
        assert(bwp::planner_mode() == 2);
        assert(bwp::planner_enabled());
        assert(!bwp::planner_strict_0ulp());
        assert(bwp::configured_window_cap(32) == 24);
    }
    {
        C::Lease lease(mode0);
        assert(lease);
        assert(bwp::planner_mode() == 0);
        assert(!bwp::planner_enabled());
        assert(!bwp::planner_strict_0ulp());
        assert(bwp::configured_window_cap(32) == 0);
    }
    // Explicit RuntimeConfig snapshot overloads and stateless resolvers (no build macro dependency).
    assert(bwp::planner_mode(mode1) == 1);
    assert(bwp::configured_window_cap(mode1, 32) == 16);
    assert(bwp::planner_mode(mode2) == 2);
    assert(bwp::configured_window_cap(mode2, 32) == 24);
    assert(bwp::planner_mode(mode0, 2) == 0);
    assert(bwp::resolve_planner_mode(nullptr, 2) == 2);
    assert(bwp::resolve_planner_mode("", 2) == 2);
    assert(bwp::resolve_planner_mode("0", 2) == 0);
    assert(bwp::resolve_planner_mode("1", 2) == 1);
    assert(bwp::resolve_planner_mode(nullptr, 99) == 0);
    assert(bwp::resolve_window_cap("16", 32, 1) == 16);
    assert(bwp::resolve_window_cap("16", 32, 0) == 0);

    // 05-snapshot-defaults reconciliation: an empty setting uses the same compiled
    // default as an absent setting across BOTH live lease and snapshot overloads.
    C empty_cfg(nullptr, {{"STRATA_BATCH_WINDOW_PLANNER", ""}, {"STRATA_BATCH_WINDOW_CAP", "24"}});
    {
        C::Lease lease(empty_cfg);
        assert(lease);
#ifdef STRATA_Q4_LITE
        assert(bwp::planner_mode() == 2 && bwp::configured_window_cap(32) == 24);
#else
        assert(bwp::planner_mode() == 0 && bwp::configured_window_cap(32) == 0);
#endif
        assert(bwp::planner_mode(empty_cfg) == bwp::planner_mode());
        assert(bwp::configured_window_cap(empty_cfg, 32) == bwp::configured_window_cap(32));
    }

    // Model startup policy can set a lease-scoped default and preserve compiled geometry defaults.
    C unset_cfg(nullptr);
    {
        C::Lease lease(unset_cfg);
        assert(lease);
        assert(bwp::planner_mode() == strata::program::kBuildPolicyDefaults.default_planner_mode);
        assert(bwp::planner_mode(unset_cfg) == bwp::planner_mode());
        assert(bwp::planner_mode(unset_cfg, 0) == 0);
        assert(bwp::planner_mode(0) == 0);
        assert(bwp::planner_mode(2) == 2);
        const std::uint64_t ep_before = C::epoch();
        C::set_default("STRATA_BATCH_WINDOW_PLANNER", "1");
        assert(C::epoch() > ep_before);
        assert(bwp::planner_mode() == 1);
        assert(bwp::planner_strict_0ulp());
        std::thread worker([&] {
            assert(bwp::planner_mode() == 1);
            assert(bwp::planner_enabled());
        });
        worker.join();
    }

    // 04-typed-kv-test invariant: concrete packed KV formats resolve cleanly through
    // RuntimeConfig::resolve() without collapsing to Fp16 or Int8.
    for (const char* kv_name : {"q4_0", "k8v4", "fp8", "q8_0", "f16x2"}) {
        const auto fmt = strata::memory::kv_format(kv_name);
        assert(fmt.has_value());
        const strata::memory::Placement pfacts{false, false, true, false, false, 64, 1, 64, *fmt};
        const auto pol = C(nullptr).resolve(16, pfacts, {16}, 64);
        assert(pol.has_value() && pol->kv_format() == *fmt);
    }
}

static void check_builder_matrix() {
    using namespace strata;
    using namespace strata::execution;
    const memory::Placement facts{false, false, true, false, false, 64, 1, 64};
    // Cross policy parsing with independently varying slot, row and memory limits.
    int cases = 0, accepted = 0;
    for (const int depth : {-1, 0, 1, 16, 256}) {
        const auto text = std::to_string(depth);
        program::RuntimeConfig config(nullptr, {{"STRATA_PREFILL_ROUTED_STREAM_DEPTH", text}});
        for (int rows = 0; rows < 10; ++rows) for (int slots = 1; slots <= 10; ++slots) {
            for (int available = 0; available < 8; ++available) for (int reserve = 0; reserve < 5; ++reserve) {
                ++cases;
                const auto policy = config.resolve(16, facts, {16}, 64, 256);
                assert(bool(policy) == (depth > 0));
                if (!policy) continue;
                ExecutionContract contract{};
                contract.numerical = NumericalContract::stock(Backend::cpu, true);
                contract.evidence_required = EvidenceKind::bitwise_parity;
                contract.acceptance.max_slots = slots;
                contract.acceptance.indexed_slots = true;
                contract.acceptance.fixed_chunk = 256;
                SchedulerConfig cfg{};
                cfg.placement_facts = facts;
                cfg.memory_policy = policy->memory;
                cfg.prepared = policy->prepared;
                cfg.prefill = policy->prefill;
                cfg.admission = policy->admission;
                cfg.backend_caps = {Backend::cpu, 8, 6, true, true, 16};
                cfg.budget = {rows, uint64_t(available), uint64_t(reserve)};
                const auto result = EngineBuilder{}.with_contract(contract).with_scheduler(cfg).build();
                assert(result.ok() == (rows > 0 && slots <= 6 && reserve <= available));
                if (result) {
                    ++accepted;
                    assert(result.plan.verification.rows == (std::min)(8, rows));
                    assert(result.plan.runtime_policy.prefill.depth == depth);
                }
            }
        }
    }
    assert(cases == 20000 && accepted == 3 * 9 * 6 * 30);
    std::printf("RuntimeConfig and EngineBuilder: %d cases, %d accepted\n", cases, accepted);
}

int main() {
    check_snapshots();
    check_lease_epoch_transitions();
    check_planner_lease_isolation();
    check_builder_matrix();
    using namespace strata;
    using C=program::RuntimeConfig;
    char dense[]="STRATA_DENSE_I8_TC=0", stream[]="STRATA_PREFILL_ROUTED_STREAM_DEPTH=16", queue[]="STRATA_QUEUE_START=1";
    char* good[]={dense,stream,queue,nullptr};
    C cfg(good);
    memory::Placement facts{false,false,true,false,false,10240,1,10240};
    auto policy=cfg.resolve(32,facts,{16},64,1536);
    using Quality=execution::Quality;
    assert(policy && policy->dense_off && policy->memory.queue_start && policy->prefill.depth==16);
    {
        auto bf = facts;
        bf.kv = memory::KvFormat::Bf16;
        char v3[] = "STRATA_QSA_PA_V3=1", disabled[] = "STRATA_QSA_PA_V3=0";
        char legacy[] = "STRATA_PROMPT_ATTN_OLD=1";
        char* prompt[] = {dense, v3, nullptr, nullptr};
        assert(!cfg.resolve(32, bf, {16}, 64));
        assert(C(prompt).resolve(32, bf, {16}, 64));
        prompt[1] = disabled;
        assert(!C(prompt).resolve(32, bf, {16}, 64));
        prompt[1] = v3;
        prompt[2] = legacy;
        assert(!C(prompt).resolve(32, bf, {16}, 64));
    }
    assert(!policy->schedule.any());
    assert(policy->memory.reference_slots == 0);
    {
        auto batch = facts;
        batch.batch = 8;
        batch.slots = -1;  // the final automatic placement is checked at startup
        auto resolve = [&](const char* text) {
            std::string option = std::string("STRATA_EXPERT_REFERENCE_SLOTS=") + text;
            char* args[] = {dense, option.data(), nullptr};
            return C(args).resolve(32, batch, {16}, 64);
        };
        for (auto value : {"", "00", " 1", "2 ", "+2", "-1", "0x10", "2x", "10240", "9999999999999999999999"})
            assert(!resolve(value));
        const auto active = resolve("3000");
        assert(active && active->memory.reference_slots == 3000);
        batch.peer = true;
        assert(!resolve("3000"));
        batch.peer = false;
        batch.batch = 1;
        assert(!resolve("3000"));
        const auto off = resolve("0");
        assert(off && !off->memory.reference_slots);
    }
    {
        const char* names[] = {"STRATA_PF_ROUTED_QUEUE", "STRATA_PF_GDN_INLINE", "STRATA_PF_INT8_STAGED"};
        for (int i = 0; i < 3; ++i) {
            for (const char* value : {"0", "1", "invalid"}) {
                std::string option = std::string(names[i]) + "=" + value;
                char* args[] = {dense, option.data(), nullptr};
                const auto r = C(args).resolve(32, facts, {16}, 64);
                if (std::strcmp(value, "invalid") == 0) {
                    assert(!r);
                    continue;
                }
                const bool on = *value == '1';
                assert(r && r->schedule.any() == on);
                assert(r->schedule.routed_queue == (i == 0 && on));
                assert(r->schedule.gdn_inline == (i == 1 && on));
                assert(r->schedule.int8_staged == (i == 2 && on));
                assert(!r->schedule.routed_whole_stage && !r->schedule.gdn_inline_double_stage);
            }
        }
    }
    assert(C(nullptr).resolve(16,facts,{16},64) && !C(nullptr).resolve(32,facts,{16},64));
    assert(C(nullptr).resolve(64,facts,{64},64) && C(nullptr).resolve(128,facts,{128},64));
    char bad[]="STRATA_DENSE_I8_TC=1";good[0]=bad;
    assert(!C(good).resolve(32,facts,{16},64) && cfg.resolve(32,facts,{16},64));
    {
        char paired[]="STRATA_PAIRED_Q8_W32=1", sched_r[]="STRATA_PF_ROUTED_WHOLE_STAGE=1", sched_g[]="STRATA_PF_GDN_DOUBLE_STAGE=1";
        char* full[]={dense,paired,sched_r,sched_g,nullptr};
        C full_cfg(full);
        const auto p32=full_cfg.resolve(32,facts,{16},64);
        const auto p64=full_cfg.resolve(64,facts,{64},64);
        assert(p32 && p32->paired_q8 && p32->schedule.routed_whole_stage && p32->schedule.gdn_inline_double_stage);
        assert(p64 && !p64->paired_q8);
        C::Lease lease(full_cfg);
        assert(lease);
        assert(std::strcmp(C::value("STRATA_DENSE_I8_TC"),"0")==0);
        C::set_default("STRATA_DENSE_I8_TC","1");
        assert(std::strcmp(C::value("STRATA_DENSE_I8_TC"),"0")==0);
        assert(C::value("STRATA_SLOT_COPY_DIRECT")==nullptr);
        C::set_default("STRATA_SLOT_COPY_DIRECT","1");
        assert(C::value("STRATA_SLOT_COPY_DIRECT")!=nullptr && std::strcmp(C::value("STRATA_SLOT_COPY_DIRECT"),"1")==0);
    }
    for(auto option:{"STRATA_DRAFT_PROPOSERS=maybe","STRATA_BATCH_WINDOW_PLANNER=3","STRATA_QSA_ROWS=11","STRATA_PREFILL_ROUTED_STREAM_DEPTH=257"}) {
        std::string s(option);char* args[]={dense,s.data(),nullptr};assert(!C(args).resolve(32,facts,{16},64));
    }
    {
        char p2[]="STRATA_BATCH_WINDOW_PLANNER=2";
        char* args[]={dense,p2,nullptr};
        assert(C(args).resolve(32,facts,{16},64).has_value());
    }
    using Binding=execution::PolicyBinding;
    assert(!cfg.resolve(32,facts,{16},64)->admission.allow_clone);
    assert(!policy->valid(Quality::bitwise,32,facts,0));
    char no70[]="STRATA_SM70_PERF=0", no75[]="STRATA_SM75_PERF=0", e12[]="STRATA_E12_DECODE=2";
    char* alternate[]={dense,no70,no75,e12,nullptr};
    const auto other=C(alternate).resolve(32,facts,{16},64);
    assert(other && other->selector.e12 && !policy->selector.e12);
    for(int repeat=0; repeat<1000; ++repeat) {
        const bool first=repeat%2==0;
        const auto& op=first ? policy->selector : other->selector;
        Binding::Scope shadow(first ? *other : *policy);
        assert(op.active_bound(70,70)==first && !op.active_bound(120,120));
        assert(op.active_bound(75,75));
        assert(op.score_defaults(70)==first && op.score_defaults(75)==first);
        assert(!op.score_defaults(120) && op.e12!=Binding::get().selector.e12);
    }
    assert(!Binding::current());
    auto wrong=*policy;
    wrong.admission.allow_new_cut=true;
    assert(!wrong.valid(Quality::bitwise,32,facts,1536));
    wrong=*policy;wrong.spec.confidence=-1;
    assert(!wrong.valid(Quality::bitwise,32,facts,1536));
    wrong=*policy;wrong.prefill.depth=0;
    assert(!wrong.valid(Quality::bitwise,32,facts,1536));
    for(int bit=0;bit<7;++bit){
        auto v=facts;
        if(bit==0)v.multiple=true;
        if(bit==1)v.peer=true;
        if(bit==2)v.alias=true;
        if(bit==3)v.native=false;
        if(bit==4)v.nibble=true;
        if(bit==5)v.slots--;
        if(bit==6)v.batch=8;
        assert(!policy->valid(Quality::bitwise,32,v,1536));
        if(bit!=2 && bit!=6)assert(!cfg.resolve(32,v,{16},64));
    }
    wrong=*policy;wrong.selector.rows=true;
    for(int i=0;i<4;++i) {
        Binding::Process lease(*policy), conflict(wrong);
        assert(lease && !conflict);
        {
            Binding::Scope one(wrong);
            assert(Binding::get().selector.rows);
            std::thread child([&]{assert(!Binding::get().selector.rows);});
            child.join();
            {Binding::Scope two(*policy);assert(!Binding::get().selector.rows);}
            assert(Binding::get().selector.rows);
        }
        assert(!Binding::get().selector.rows);
    }
    Binding::Scope owned(*policy);
    policy.reset();
    const auto& p=execution::PolicyBinding::get();
    assert(p.memory.queued_upload(true,true,false,false,10240,10240));
    assert(!p.memory.queued_upload(true,true,false,false,10240,10239));
    assert(p.selector.reg7(false,0,4,4,4,1024,1024,7*256,256));
    assert(!p.selector.reg7(false,0,4,4,4,1024,1024,7*256+1,256));
    assert(!p.selector.reg7(false,0,5,4,4,1024,1024,1024,256));
    struct Row {int64_t size;};
    std::mt19937 rng(35);
    int allow=0;
    for(int i=0;i<20000;++i){
        int match=64*(1+rng()%63), ask=rng()%2?match:0, resolved=rng()%2?match:match*2;
        int start=rng()%4?0:1,n=match+int(rng()%3);
        std::vector<Row> others(2+rng()%30,{match+17});
        if(i%9==0)others.back().size=match+1;
        auto result=p.admission.reusable(match,ask,resolved,start,n,64,others);
        bool ok=match>=256 && match==ask && match==resolved && !start && n>match+1 && i%9;
        assert(result==(ok?match:0));allow+=ok;
        int m=rng()%33,cap=rng()%65;
        int expected=!cap?m:std::min(m,std::max(8,cap));
        assert((scheduler::WindowBudget{m,cap}.limit()==expected));
        assert(program::batch_window_planner::effective_window_cap(m,cap)==expected);
    }
    assert(allow>100);
    assert(p.prefill.additional(8192,8100,4096,0)==92);
    assert(memory::plan({32, 4*memory::MiB, 4*memory::MiB},2048,2048,4096,16,1<<20).bytes==0);
    std::vector<std::vector<int>> mixed(8,std::vector<int>(1440,3));
    mixed[0][0]=2;
    for(int i=1;i<8;++i)mixed[i][769]=i;
    assert(p.admission.split(mixed,768) && !p.admission.split(mixed,704));
    std::printf("policy, upload, selector, budget and 20,000 admission cases passed (%d clones)\n",allow);
}
